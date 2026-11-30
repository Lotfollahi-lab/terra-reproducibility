#!/usr/bin/env python
"""
Precompute, once per corpus, what every evaluation job
(analysis/inference/test_model_checkpoint.py) otherwise computes at start-up:
the rows of each benchmark dataset's batches (an evaluation split) and, for
compact corpora, the lengths of these cells in the layouts the models read.

Why: an evaluation job finds the rows of its batches from the cell id of
every corpus row (TERRA prepare_dataset with data.test_batch_ids: about
50-110 min cold on the 112.6M rows of hst_corpus_110m at TERRA aecc023), and
then derives the lengths of the selection, which for more than 100,000 cells
reads every row of the corpus (another 40-90 min cold). TERRA's start-up
speed-ups cut both to minutes; neither depends on the model. With these
files, test_model_checkpoint.py gives TERRA data.precomputed_test_split and
data.precomputed_test_n_nonzero_tokens instead, and the job reads only the
rows it evaluates. The rows and lengths are the same, so the embeddings and
metrics are too.

What: ONE pass over the cell ids of the corpus, its arrow files in parallel
(--workers processes), finds the rows of every batch of the evaluated
datasets (EVAL_DATASETS, as in test_model_checkpoint.py) with TERRA's batch-id
rule (_batch_ids_from_cell_ids: the batch of cell id '<a>_<b>_...' is
'<a>_<b>'), matched as exact strings. It writes, in --output_folder_path, per
dataset:
  <corpus name>_precomputed_split_eval_<dataset>.pkl
      TERRA's save_precomputed_split of the rows, ascending (the order of the
      test set of data.test_batch_ids), with its identity record (the
      corpus's number of rows and the cell ids of 1000 of its rows), so TERRA
      refuses it for another tokenization of the data
  <corpus name>_n_nonzero_tokens_eval_<dataset>_<layout>.pkl   (compact only)
      pickled array.array('i'), one entry per cell of the split in its order:
      the cell's gene tokens in the layout <neighbours>x<genes> (TERRA's
      layout_n_nonzero_tokens, as save_layout_n_nonzero_tokens.py writes the
      training lists; a row's lengths depend only on that row)
  a .json record next to each pickle: the corpus (name, rows, sha256 of its
      tokenizer record and state.json), the batches and their cell counts,
      the sha256 of the selected cell ids, the layout, counts, provenance.
      The split's record is written last, so that the files of a dataset
      whose writing did not finish are never used.
Padded corpora get the splits only: the cell dataset reads the stored
n_nonzero_tokens of the selected rows, which is cheap.

Checks before anything is written (exit 1 otherwise): every batch has cells;
the rows read back through the corpus hold the cells the scan found, in
order, of the dataset's batches and in the found numbers; each lengths list
passes TERRA's check_n_nonzero_tokens (what infer() runs on a given list).
Existing outputs are kept unless --overwrite; --dry_run checks everything and
writes nothing.

test_model_checkpoint.py (--eval_files auto, the default) finds the files by
content: the corpus (name, hashes of its tokenizer record and state.json),
the set of batch ids and the model's layout, in <D>/tokenizer for a corpus
<D>/gold/cell-graph-tokenizer/<cohort>/<name>.dataset (else
--eval_files_folder_path). Needs only TERRA's save_precomputed_split and the
compact-storage helpers; reading the files needs TERRA with
data.precomputed_test_split / data.precomputed_test_n_nonzero_tokens.

usage (farm22 CPU node, TERRA venv): see save_eval_splits.lsf
"""
import argparse
import array
import collections
import contextlib
import datetime
import hashlib
import json
import logging
import multiprocessing as mp
import os
import pickle
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from save_layout_n_nonzero_tokens import (  # noqa: E402
    FORMAT as LENGTHS_FORMAT, git_head, layout_kwargs, parse_layout, sha256,
    write_atomic)

logger = logging.getLogger('save_eval_splits')

SPLIT_RECORD_FORMAT = 'terra_eval_split_v1'
# The datasets that test_model_checkpoint.py evaluates and their batches, in
# its order (its dataset_name and test_batch_ids of each block)
EVAL_DATASETS = {
    'xhs49-1b_1p': ['49_batch0'],
    'xhs1000-39b_1p': ['1000_batch11', '1000_batch19', '1000_batch32'],
    'xhk1007-41b_1p': ['1007_batch1', '1007_batch14'],
    'xhb1002-75b_3p': ['1002_batch3', '1002_batch15', '1002_batch27'],
    'chl59-8b_1p': ['59_batch0', '59_batch6', '59_batch7', '59_batch4',
                    '59_batch1', '59_batch5'],
    'chr78-11b_1p': ['78_batch3', '78_batch10', '78_batch1', '78_batch0',
                     '78_batch2', '78_batch6', '78_batch7', '78_batch9',
                     '78_batch8', '78_batch4', '78_batch5'],
}
# The layouts the model configs read of the 16 x 512 corpus
DEFAULT_LAYOUTS = ('16x512', '16x256', '10x512', '10x256', '6x256')
# Environment of the scanning processes: the parallelism comes from the
# processes (read-ahead threads of TERRA's start-up passes, and OpenMP,
# Arrow and BLAS threads in each process would oversubscribe the node)
WORKER_ENV = {'TERRA_PREFETCH_THREADS': '0', 'OMP_NUM_THREADS': '1',
              'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
BATCH_ID_RULE = ('terra.datasets.utils._batch_ids_from_cell_ids, exact '
                 'string match')


class Failure(Exception):
    """A reason to stop before (or instead of) writing."""


def _init_worker():
    os.environ.update(WORKER_ENV)


def _segment_flags(table, n_seg_full, stride):
    """
    Per row of a compact table: no full n_neighs + 1 segments; counted one by
    one by TERRA's layout_n_nonzero_tokens (it rebuilds the padded row: other
    segment lengths than the stride, or stored entries other than the gene
    tokens), as save_layout_n_nonzero_tokens.py counts them.
    """
    import pyarrow.compute as pc

    seg = table.column('segment_lengths')
    n_seg = np.asarray(pc.list_value_length(seg).to_numpy(
        zero_copy_only=False), dtype=np.int64)
    values = np.asarray(pc.list_flatten(seg).to_numpy(zero_copy_only=False),
                        dtype=np.int64)
    n = len(n_seg)
    stored = np.bincount(np.repeat(np.arange(n), n_seg), weights=values,
                         minlength=n).astype(np.int64)
    nnz = np.asarray(table.column('n_nonzero_tokens').to_numpy(),
                     dtype=np.int64)
    mis = np.asarray(table.column('model_input_size').to_numpy(),
                     dtype=np.int64)
    not_full = n_seg != n_seg_full
    not_exact = (not_full | (mis // np.maximum(n_seg, 1) != stride)
                 | (stored != nnz))
    return not_full, not_exact


def scan_file(task):
    """
    The rows of one arrow file of the corpus whose batch id (TERRA's
    _batch_ids_from_cell_ids of the cell id) is a key of `batch_of`, matched
    as exact strings, per dataset with their cell ids; the cells per batch;
    for compact corpora the lengths of these rows in each layout (TERRA's
    layout_n_nonzero_tokens of the file: a row's lengths depend only on the
    row) and their segment statistics.
    """
    index, path, batch_of, layouts, n_seg_full, stride = task
    import datasets
    from terra.datasets.utils import _batch_ids_from_cell_ids

    t0 = time.time()
    ds = datasets.Dataset.from_file(path)
    table = getattr(ds.data, 'table', ds.data)
    ids = table.column('cell_id').to_pylist()
    res = {'index': index, 'path': path, 'n_rows': len(ids), 'rows': {},
           'cell_ids': {}, 'batch_counts': {}, 'batch_ids': [],
           'max_batch_id_len': 0, 'lengths': {}, 'rows_not_full': {},
           'rows_not_exact': {}, 'batches_ok': None}
    if n_seg_full is not None:
        # the condition of TERRA's segment length from the tokenizer record
        # (compact._segment_length_without_scan); Arrow metadata only
        res['batches_ok'] = all(
            c.offset == 0 and not c.null_count
            and len(c.values) == n_seg_full * len(c)
            for c in table.column('segment_lengths').chunks)
    if ids:
        # as prepare_dataset: the cell ids as a numpy array of strings
        batch_ids = _batch_ids_from_cell_ids(np.asarray(ids, dtype='U'))
        uniq, inverse, counts = np.unique(batch_ids, return_inverse=True,
                                          return_counts=True)
        uniq = [str(u) for u in uniq]
        res['batch_ids'] = uniq
        res['max_batch_id_len'] = max(len(u) for u in uniq)
        # Exact string equality (a dict lookup): the requested ids are never
        # cast to the width of the batch ids' string dtype
        of = [batch_of.get(u) for u in uniq]
        for u, n, d in zip(uniq, counts, of):
            if d is not None:
                res['batch_counts'][u] = int(n)
        inverse = np.asarray(inverse).reshape(-1)
        for d in sorted({d for d in of if d is not None}):
            hit = np.array([x == d for x in of], dtype=bool)
            local = np.nonzero(hit[inverse])[0].astype(np.int64)
            res['rows'][d] = local
            res['cell_ids'][d] = [ids[i] for i in local]
    if layouts and res['rows']:
        from terra.datasets.compact import layout_n_nonzero_tokens
        for layout in layouts:
            full = np.asarray(layout_n_nonzero_tokens(
                ds, **layout_kwargs(layout)), dtype=np.int32)
            for d, local in res['rows'].items():
                res['lengths'].setdefault(d, {})[layout['name']] = full[local]
        not_full, not_exact = _segment_flags(table, n_seg_full, stride)
        for d, local in res['rows'].items():
            res['rows_not_full'][d] = int(not_full[local].sum())
            res['rows_not_exact'][d] = int(not_exact[local].sum())
    res['seconds'] = time.time() - t0
    return res


@contextlib.contextmanager
def scanner(workers):
    """`map` over the files: in this process for one worker, else in a pool
    of spawned processes started with WORKER_ENV (results unordered)."""
    if workers <= 1:
        yield map
        return
    saved = {key: os.environ.get(key) for key in WORKER_ENV}
    os.environ.update(WORKER_ENV)
    try:
        pool = mp.get_context('spawn').Pool(workers, initializer=_init_worker)
    finally:
        # this process keeps its settings (e.g. TERRA's read-ahead)
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    with pool:
        yield pool.imap_unordered


def _similar_batches(batch, batch_ids):
    """The corpus's batch ids of the dataset id of `batch`, sorted."""
    prefix = batch.split('_')[0] + '_'
    found = sorted(b for b in batch_ids if b.startswith(prefix))
    return found[:30] + (['...'] if len(found) > 30 else [])


def _n_ranges(rows):
    return 0 if len(rows) == 0 else 1 + int(np.count_nonzero(np.diff(rows)
                                                             != 1))


def _sha256_lines(lines):
    return hashlib.sha256('\n'.join(lines).encode('utf-8')).hexdigest()


def _write_json(path, obj):
    write_atomic(path, lambda f: f.write(
        (json.dumps(obj, indent=2) + '\n').encode()))


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tokenized_data_folder_path', required=True,
                   help='The corpus (.dataset folder).')
    p.add_argument('--output_folder_path', required=True,
                   help='Where to write (the lsf passes <D>/tokenizer, the '
                        'folder test_model_checkpoint.py searches).')
    p.add_argument('--datasets', nargs='+', default=None,
                   metavar='NAME',
                   help='Datasets of EVAL_DATASETS (default: all, '
                        f"{' '.join(EVAL_DATASETS)}).")
    p.add_argument('--layouts', nargs='+', default=list(DEFAULT_LAYOUTS),
                   metavar='NxG',
                   help='<neighbours>x<genes> layouts of the lengths lists '
                        f"(default: {' '.join(DEFAULT_LAYOUTS)}); ignored for "
                        'padded corpora.')
    p.add_argument('--workers', type=int, default=32,
                   help='Processes scanning the arrow files (default 32; 1 '
                        'scans in this process).')
    p.add_argument('--overwrite', action='store_true',
                   help='Replace existing outputs (each file atomically).')
    p.add_argument('--dry_run', action='store_true',
                   help='Run every step and check, write nothing; log what '
                        'would be written.')
    return p.parse_args(argv)


def run(args, command):
    import datasets
    from terra.datasets.compact import check_n_nonzero_tokens, is_compact
    from terra.datasets.utils import (PRECOMPUTED_SPLIT_FORMAT,
                                      _batch_ids_from_cell_ids,
                                      load_precomputed_split,
                                      save_precomputed_split)
    from terra.tokenizers.params import (TOKENIZER_PARAMS_FILE,
                                         read_tokenizer_params)

    corpus = os.path.abspath(args.tokenized_data_folder_path.rstrip('/'))
    name = os.path.basename(corpus).removesuffix('.dataset')
    out_dir = os.path.abspath(args.output_folder_path)
    if not os.path.isdir(corpus):
        raise Failure(f"the corpus '{corpus}' is not a folder.")
    if args.workers < 1:
        raise Failure(f'--workers {args.workers}: use 1 or more.')

    # ---- the datasets and their batches
    names = list(args.datasets or EVAL_DATASETS)
    unknown = [d for d in names if d not in EVAL_DATASETS]
    if unknown:
        raise Failure(f'unknown datasets {unknown}; EVAL_DATASETS has '
                      f'{list(EVAL_DATASETS)}.')
    if len(set(names)) != len(names):
        raise Failure('--datasets lists a dataset twice.')
    batch_of = {}
    for d in names:
        for b in EVAL_DATASETS[d]:
            if b in batch_of:
                raise Failure(f"batch {b!r} is listed under {batch_of[b]} and "
                              f'{d}.')
            batch_of[b] = d

    # ---- the corpus's storage format and layout, from its tokenizer record
    record = read_tokenizer_params(corpus)
    n_neighs = model_input_size = stride = None
    if record is None:
        storage_format = 'padded'
        logger.warning(f"'{corpus}' has no {TOKENIZER_PARAMS_FILE}: treated "
                       'as a padded corpus (splits only).')
    else:
        storage_format = record.get('storage_format', 'padded')
        n_neighs = record.get('n_neighs')
        model_input_size = record.get('model_input_size')
        if n_neighs and model_input_size:
            stride = int(model_input_size / (int(n_neighs) + 1))
    layouts = []
    if storage_format == 'compact':
        if (record.get('tokenizer') != 'CellGraphTokenizer' or not n_neighs
                or not model_input_size):
            raise Failure(
                f"'{corpus}' is compact, but its record has no k-NN layout "
                f"(tokenizer {record.get('tokenizer')!r}, n_neighs "
                f'{n_neighs!r}, model_input_size {model_input_size!r}), so '
                'the lengths layouts cannot be read from it.')
        try:
            layouts = [parse_layout(t, int(n_neighs), stride)
                       for t in args.layouts]
        except ValueError as e:
            raise Failure(str(e)) from None
        if len({layout['name'] for layout in layouts}) != len(layouts):
            raise Failure('--layouts lists a layout twice.')
        logger.info(f'compact corpus {corpus}: {n_neighs} neighbours, '
                    f'{stride} genes per segment; layouts '
                    f"{[layout['name'] for layout in layouts]}")
    elif storage_format == 'padded':
        logger.info(f'padded corpus {corpus}: splits only (the cell dataset '
                    'reads the stored n_nonzero_tokens of the selected rows); '
                    '--layouts is ignored')
    else:
        raise Failure(f'unknown storage_format {storage_format!r} in the '
                      f"record of '{corpus}'.")
    n_seg_full = int(n_neighs) + 1 if layouts else None

    # ---- outputs; nothing is read before the overwrite guard
    outputs = {}
    for d in names:
        split = os.path.join(out_dir, f'{name}_precomputed_split_eval_{d}.pkl')
        outputs[d] = {'split': split, 'lengths': {
            layout['name']: os.path.join(
                out_dir, f"{name}_n_nonzero_tokens_eval_{d}_"
                         f"{layout['name']}.pkl") for layout in layouts}}
    paths = [p for d in names for base in
             [outputs[d]['split'], *outputs[d]['lengths'].values()]
             for p in (base, base + '.json')]
    if not os.path.isdir(out_dir):
        raise Failure(f"--output_folder_path '{out_dir}' is not a folder.")
    if not args.dry_run and not os.access(out_dir, os.W_OK):
        raise Failure(f"--output_folder_path '{out_dir}' is not writable.")
    existing = [p for p in paths if os.path.lexists(p)]
    if existing and not args.overwrite:
        raise Failure('outputs exist (--overwrite replaces them):\n  '
                      + '\n  '.join(existing))

    # ---- the corpus
    t0 = time.time()
    ds = datasets.load_from_disk(corpus)
    if is_compact(ds) != (storage_format == 'compact'):
        raise Failure(
            f"the columns of '{corpus}' are those of the "
            f"{'compact' if is_compact(ds) else 'padded'} format, its record "
            f'says {storage_format!r}.')
    if 'cell_id' not in ds.column_names:
        raise Failure(f"'{corpus}' has no cell_id column.")
    files = [f['filename'] for f in ds.cache_files]
    if not files:
        raise Failure(f"'{corpus}' is not memory-mapped from arrow files.")
    logger.info(f'{len(ds):,} rows in {len(files):,} files '
                f'({time.time() - t0:.0f} s)')

    # ---- one pass over the cell ids, the files in parallel
    t0 = time.time()
    tasks = [(i, f, batch_of, layouts, n_seg_full, stride)
             for i, f in enumerate(files)]
    results = [None] * len(files)
    step = max(1, len(files) // 40)
    done = rows_done = matched = 0
    with scanner(args.workers) as imap:
        for res in imap(scan_file, tasks):
            results[res['index']] = res
            done += 1
            rows_done += res['n_rows']
            matched += sum(len(r) for r in res['rows'].values())
            if done % step == 0 or done == len(files):
                elapsed = time.time() - t0
                logger.info(f'{done:,}/{len(files):,} files, {rows_done:,} '
                            f'rows, {matched:,} evaluation cells, '
                            f'{elapsed:.0f} s elapsed, '
                            f'~{elapsed / done * (len(files) - done):.0f} s '
                            'left')
    per_file = np.array([r['seconds'] for r in results])
    logger.info(f'cell ids scanned in {time.time() - t0:.0f} s with '
                f'{args.workers} workers (per file: median '
                f'{np.median(per_file):.1f} s, max {per_file.max():.1f} s)')

    # ---- assemble in corpus row order (files in the order of the corpus)
    offsets = np.cumsum([0] + [r['n_rows'] for r in results])
    if int(offsets[-1]) != len(ds):
        raise Failure(f'the files hold {int(offsets[-1]):,} rows, the corpus '
                      f'{len(ds):,}.')
    all_batch_ids = set().union(*(r['batch_ids'] for r in results))
    longest = max(r['max_batch_id_len'] for r in results)
    batches_ok = (all(r['batches_ok'] for r in results) if layouts
                  else None)
    found = {}
    for d in names:
        parts = [(int(offsets[i]), r) for i, r in enumerate(results)
                 if d in r['rows']]
        rows = (np.concatenate([o + r['rows'][d] for o, r in parts])
                if parts else np.zeros(0, dtype=np.int64))
        counts = collections.Counter()
        for r in results:
            for b, n in r['batch_counts'].items():
                if batch_of[b] == d:
                    counts[b] += n
        found[d] = {
            'rows': rows,
            'cell_ids': [c for _, r in parts for c in r['cell_ids'][d]],
            'counts': {b: int(counts.get(b, 0)) for b in EVAL_DATASETS[d]},
            'lengths': {layout['name']: (np.concatenate(
                [r['lengths'][d][layout['name']] for _, r in parts])
                if parts else np.zeros(0, dtype=np.int32))
                for layout in layouts},
            'rows_not_full': (sum(r['rows_not_full'][d] for _, r in parts)
                              if layouts else None),
            'rows_not_exact': (sum(r['rows_not_exact'][d] for _, r in parts)
                               if layouts else None),
        }

    # ---- checks; any failure stops before anything is written
    problems = []
    for d in names:
        for b in EVAL_DATASETS[d]:
            if found[d]['counts'][b] == 0:
                note = ''
                if len(b) > longest:
                    note = (f'; it is longer than every batch id of the '
                            f'corpus ({longest} characters), so '
                            "prepare_dataset's numpy path would cut it to "
                            f'{b[:longest]!r}')
                problems.append(
                    f'{d}: no cells of batch {b!r} (batch ids of its dataset '
                    f'in the corpus: {_similar_batches(b, all_batch_ids)})'
                    + note)
    if problems:
        raise Failure('batches without cells:\n  ' + '\n  '.join(problems))
    t0 = time.time()
    selections = {}
    for d in names:
        f = found[d]
        rows = f['rows']
        if (len(rows) == 0 or rows[0] < 0 or rows[-1] >= len(ds)
                or np.any(np.diff(rows) <= 0)):
            raise Failure(f'{d}: the rows are not strictly increasing within '
                          'the corpus.')
        if len(rows) != sum(f['counts'].values()):
            raise Failure(f"{d}: {len(rows):,} rows, but {f['counts']} cells "
                          'per batch.')
        # The rows read back through the corpus, as TERRA will select them
        sel = ds.select(rows.tolist())
        cell_ids = list(sel.select_columns(['cell_id'])[:]['cell_id'])
        if cell_ids != f['cell_ids']:
            first = next((i for i, (a, b) in enumerate(
                zip(cell_ids, f['cell_ids'])) if a != b),
                min(len(cell_ids), len(f['cell_ids'])))
            raise Failure(f'{d}: the corpus rows do not hold the cells the '
                          f'scan found ({len(cell_ids):,} and '
                          f"{len(f['cell_ids']):,} cells, first difference "
                          f'at position {first}).')
        batch_ids = _batch_ids_from_cell_ids(np.asarray(cell_ids, dtype='U'))
        counts = collections.Counter(str(b) for b in batch_ids)
        expected = {b: n for b, n in f['counts'].items() if n}
        if dict(counts) != expected:
            raise Failure(f'{d}: the selected cells are of the batches '
                          f'{dict(counts)}, expected {expected}.')
        f['cell_ids_sha256'] = _sha256_lines(cell_ids)
        for layout in layouts:
            lengths = array.array('i', f['lengths'][layout['name']].tolist())
            try:
                # the check infer() and train() run on a given list
                check_n_nonzero_tokens(lengths, sel, **layout_kwargs(layout))
            except ValueError as e:
                raise Failure(f"{d}, layout {layout['name']}: {e}") from None
        selections[d] = sel
        logger.info(f"{d}: {len(rows):,} cells, {f['counts']}, "
                    f'{_n_ranges(rows)} row ranges '
                    f'{int(rows[0])}-{int(rows[-1])}; checked')
    logger.info(f'selections checked in {time.time() - t0:.0f} s')

    # ---- write; per dataset the split's record last
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec='seconds')
    provenance = {
        'created': now, 'host': platform.node(),
        'lsf_job_id': os.environ.get('LSB_JOBID'),
        'terra_commit': git_head(os.path.dirname(
            sys.modules['terra'].__file__)),
        'script_commit': git_head(os.path.dirname(os.path.abspath(__file__))),
    }
    corpus_info = {
        'tokenized_data_folder_path': corpus, 'name': name,
        'n_rows': len(ds), 'n_files': len(files),
        'storage_format': storage_format, 'n_neighs': n_neighs,
        'model_input_size': model_input_size, 'segment_length': stride,
        'record_sha256': (sha256(os.path.join(corpus, TOKENIZER_PARAMS_FILE))
                          if record is not None else None),
        'state_sha256': sha256(os.path.join(corpus, 'state.json')),
        'fingerprint': getattr(ds, '_fingerprint', None),
    }
    summary = []
    for d in names:
        f, out = found[d], outputs[d]
        rows = f['rows']
        split_path = out['split']
        lengths_text = ', '.join(
            f"{k} (mean {v.mean():.1f}, max {int(v.max())})"
            for k, v in f['lengths'].items()) or 'none (padded corpus)'
        summary.append(f"{d}: {len(rows):,} cells {f['counts']}; lengths "
                       f'{lengths_text}\n    {split_path}')
        if args.dry_run:
            logger.info(f'[dry run] would write {split_path} (+ .json, '
                        f'{len(rows):,} rows) and '
                        f"{len(out['lengths'])} lengths lists: "
                        f"{list(out['lengths'].values())}")
            continue
        t0 = time.time()
        split_json = split_path + '.json'
        if os.path.lexists(split_json):
            # (--overwrite) the dataset's files are complete only once its
            # new record is written
            os.remove(split_json)
        tmp = f'{split_path}.tmp-{os.getpid()}'
        try:
            save_precomputed_split(ds, rows.tolist(), tmp)
            os.replace(tmp, split_path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        split_sha256 = sha256(split_path)
        # read back as TERRA reads it (identity record against the corpus)
        back = load_precomputed_split(split_path, ds)
        if len(back) != len(rows) or any(
                int(a) != int(b) for a, b in zip(back, rows.tolist())):
            raise Failure(f"{d}: '{split_path}' does not read back as the "
                          'written rows.')
        base = {
            'format': LENGTHS_FORMAT,
            'tokenized_data_folder_path': corpus,
            'corpus_n_rows': len(ds),
            'corpus_record_sha256': corpus_info['record_sha256'],
            'precomputed_split': split_path,
            'split': f'eval_{d}',
            'split_size_bytes': os.path.getsize(split_path),
            'rows_without_full_segments': f['rows_not_full'],
            'rows_counted_one_by_one': f['rows_not_exact'],
            'stride_from_record_applies': batches_ok,
            **provenance,
            'dataset': d,
            'batch_ids': list(EVAL_DATASETS[d]),
            'split_sha256': split_sha256,
        }
        for layout in layouts:
            key = layout['name']
            lengths = f['lengths'][key]
            out_list = array.array('i')
            if out_list.itemsize != 4:
                raise Failure(f"array.array('i') has {out_list.itemsize} "
                              'bytes per item here.')
            out_list.frombytes(lengths.astype(np.int32).tobytes())
            path = out['lengths'][key]
            write_atomic(path, lambda fh: pickle.dump(
                out_list, fh, protocol=pickle.HIGHEST_PROTOCOL))
            _write_json(path + '.json', dict(
                base, layout=dict(layout_kwargs(layout), name=key,
                                  n_neighs=layout['n_segments'] - 1),
                n_cells=len(lengths), sum=int(lengths.sum(dtype=np.int64)),
                mean=float(lengths.mean()), min=int(lengths.min()),
                max=int(lengths.max())))
        _write_json(split_json, {
            'format': SPLIT_RECORD_FORMAT,
            'dataset': d,
            'batch_ids': list(EVAL_DATASETS[d]),
            'batch_counts': f['counts'],
            'n_rows': len(rows),
            'first_row': int(rows[0]), 'last_row': int(rows[-1]),
            'n_row_ranges': _n_ranges(rows),
            'cell_ids_sha256': f['cell_ids_sha256'],
            'split_file': os.path.basename(split_path),
            'split_sha256': split_sha256,
            'split_format': PRECOMPUTED_SPLIT_FORMAT,
            'batch_id_rule': BATCH_ID_RULE,
            'corpus': corpus_info,
            'rows_without_full_segments': f['rows_not_full'],
            'rows_counted_one_by_one': f['rows_not_exact'],
            'lengths': {k: os.path.basename(p)
                        for k, p in out['lengths'].items()},
            **provenance,
            'command': command,
        })
        logger.info(f'{d}: wrote {split_path} (+ .json) and '
                    f"{len(out['lengths'])} lengths lists "
                    f'({time.time() - t0:.0f} s)')
    print(('\n[dry run: nothing written]\n' if args.dry_run else '\n')
          + 'Evaluation splits:\n  ' + '\n  '.join(summary))
    print(f'\ntest_model_checkpoint.py uses them automatically '
          '(--eval_files auto) when they are in <D>/tokenizer of the corpus '
          f'path <D>/gold/cell-graph-tokenizer/<cohort>/{name}.dataset, '
          f"else pass --eval_files_folder_path {out_dir}.")
    return found


def main(argv=None):
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s')
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    try:
        run(args, [os.path.basename(__file__)] + argv)
    except Failure as e:
        logger.error(str(e))
        sys.exit(1)


if __name__ == '__main__':
    main()
