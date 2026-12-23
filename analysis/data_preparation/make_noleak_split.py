#!/usr/bin/env python
"""
Leak-free copy of the October-2025 training split of the 2025 hst_corpus_110m
corpus (knn_10, 2816 tokens), for a retrain of TERRA-96M without the training
sections that hold copies or re-imagings of test sections.

Why this split: the released TERRA-96M (run 01112025_081731_614) trained on
the October-2025 split (`<NAME>_precomputed_split_train_old.pkl`, 96,048,116
rows; its checkpoints record world_size 32 x batch_size 144 and 20,843
optimizer steps per epoch, which only this row count gives). The January-2026
pickles (`..._train.pkl`) were made on a rebuild of the corpus whose section
order differs from today's corpus folder, so they must not be used with it.

Inputs, all positional on the corpus C (bare pickled lists of row numbers):
  <NAME>_precomputed_split_{train,validation,test}_old.pkl
  <NAME>_n_nonzero_tokens_train_old.pkl  (one length per train-list entry)

What the script checks before it writes anything:
  1. The three October lists partition C's rows (disjoint, together every
     row) and the train list is strictly increasing.
  2. Sections are the batch ids '<dataset>_<batch>' of C's cell ids (TERRA's
     _batch_ids_from_cell_ids), found in one sequential pass over the
     cell_id column. Each list holds whole sections only, and no section is
     in two lists.
  3. Every section to exclude is a training section of the October split; with
     --expect SECTION=ROWS its row count must match, and with
     --expect_removed N the total must match.
  4. The lengths list has one entry per train-list entry.
The new split is the October train list without the rows of the excluded
sections, in the October order; its lengths list is the October lengths list
at the kept positions.

Outputs (in --out_dir, default the tokenizer folder; never overwritten):
  <NAME>_precomputed_split_<TAG>.pkl       TERRA's save_precomputed_split
      record (format terra_precomputed_split_v1): the corpus's row count and
      the cell ids of 1,000 evenly spaced rows, so training refuses the split
      on any other build of the corpus, and excluded_batch_ids = the October
      held-out sections plus the excluded sections.
  <NAME>_n_nonzero_tokens_<TAG>.pkl        bare list of ints, as the October list.
  <NAME>_precomputed_split_<TAG>.pkl.json  record: inputs and outputs with
      sha256, counts per excluded section, rows, steps per epoch at the
      released (32 x 144) and the retrain (16 x 288) layout, code commits.
After writing, the split is read back with TERRA's load_precomputed_split
(which runs the identity check) and both outputs are compared with what was
meant to be written.

--dry_run runs every check and prints the summary, but writes nothing.

Run on a compute node (about 10-20 GB of memory), with TERRA importable:
  PYTHONPATH=$TERRA_SRC python make_noleak_split.py [--dry_run]
"""
import argparse
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np

NAME = 'hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_10'
D = '/lustre/scratch126/cellgen/lotfollahi/DATASETS'
DEFAULT_CORPUS = f'{D}/gold/cell-graph-tokenizer/hst_corpus_110m/{NAME}.dataset'
DEFAULT_TOK = f'{D}/tokenizer'
# Copies or re-imagings of skin test sections (LEAK_IMPACT_2026-12-22.md,
# section 1) and the four STARmap sections (held out from no 2025 list).
DEFAULT_EXCLUDE = ['1011_batch12', '1011_batch13', '1000_batch9',
                   '1011_batch19', '75_batch0', '75_batch1', '75_batch2',
                   '75_batch3']
DEFAULT_TAG = 'train_oct2025_noleak'
SPLITS = ('train', 'validation', 'test')
LAYOUTS = ((32, 144), (16, 288))  # (world size, batch per GPU)


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def sha256_file(path, bufsize=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(bufsize), b''):
            h.update(block)
    return h.hexdigest()


def git_commit(path):
    try:
        return subprocess.check_output(
            ['git', '-C', path, 'rev-parse', 'HEAD'], text=True,
            stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def steps_per_epoch(n_rows, world_size, batch_size):
    """Optimizer steps per epoch of TERRA's training loop for n_rows: the
    length-grouped sampler pads to ceil(n / world) rows per rank and the
    loader drops the last incomplete batch."""
    per_rank = -(-n_rows // world_size)
    return per_rank // batch_size


def load_int_list(path):
    with open(path, 'rb') as f:
        obj = pickle.load(f)
    if isinstance(obj, dict):
        raise ValueError(f"'{path}' is a split record, not a bare list.")
    arr = np.asarray(obj, dtype=np.int64)
    del obj
    if arr.ndim != 1:
        raise ValueError(f"'{path}' is not a flat list.")
    return arr


def section_blocks(ds, batch_ids_of):
    """Run-length blocks of the batch ids of all rows of ds, in row order:
    (starts, stops, names), with names[i] the batch id of rows
    starts[i]:stops[i]. One sequential pass over the cell_id column."""
    if ds._indices is not None:
        raise ValueError('The corpus must be read without an indices mapping.')
    col = ds.data.column('cell_id')
    starts, stops, names = [], [], []
    offset = 0
    for chunk in col.chunks:
        n = len(chunk)
        if n == 0:
            continue
        if chunk.null_count:
            raise ValueError('cell_id holds nulls.')
        b = batch_ids_of(np.asarray(chunk.to_numpy(zero_copy_only=False),
                                    dtype='U'))
        change = np.flatnonzero(b[1:] != b[:-1]) + 1
        bounds = np.concatenate(([0], change, [n]))
        for s, e in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
            name = str(b[s])
            if names and names[-1] == name and stops[-1] == offset + s:
                stops[-1] = offset + e
            else:
                starts.append(offset + s)
                stops.append(offset + e)
                names.append(name)
        offset += n
    return (np.asarray(starts, dtype=np.int64),
            np.asarray(stops, dtype=np.int64), names)


def codes_of_rows(rows, starts, block_code):
    pos = np.searchsorted(starts, rows, side='right') - 1
    return block_code[pos]


def parse_expect(items):
    out = {}
    for it in items or []:
        sec, _, n = it.partition('=')
        if not sec or not n.isdigit():
            raise ValueError(f"--expect wants SECTION=ROWS, got '{it}'.")
        out[sec] = int(n)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--corpus', default=DEFAULT_CORPUS)
    p.add_argument('--tokenizer_dir', default=DEFAULT_TOK)
    p.add_argument('--name', default=NAME)
    p.add_argument('--exclude', nargs='+', default=DEFAULT_EXCLUDE)
    p.add_argument('--expect', nargs='*', default=[],
                   help='SECTION=ROWS checks for excluded sections.')
    p.add_argument('--expect_removed', type=int, default=None)
    p.add_argument('--expect_train_rows', type=int, default=96048116,
                   help='Rows of the October train list (0 = no check).')
    p.add_argument('--tag', default=DEFAULT_TAG)
    p.add_argument('--out_dir', default=None,
                   help='Output folder (default: --tokenizer_dir).')
    p.add_argument('--dry_run', action='store_true')
    a = p.parse_args(argv)

    from datasets import load_from_disk
    from terra.datasets.utils import (_batch_ids_from_cell_ids,
                                      load_precomputed_split,
                                      save_precomputed_split)
    import terra

    out_dir = a.out_dir or a.tokenizer_dir
    old = {s: os.path.join(a.tokenizer_dir,
                           f'{a.name}_precomputed_split_{s}_old.pkl')
           for s in SPLITS}
    old_len = os.path.join(a.tokenizer_dir,
                           f'{a.name}_n_nonzero_tokens_train_old.pkl')
    out_split = os.path.join(out_dir, f'{a.name}_precomputed_split_{a.tag}.pkl')
    out_len = os.path.join(out_dir, f'{a.name}_n_nonzero_tokens_{a.tag}.pkl')
    out_json = out_split + '.json'
    for path in list(old.values()) + [old_len, a.corpus]:
        if not os.path.exists(path):
            sys.exit(f'Missing input: {path}')
    if not a.dry_run:
        for path in (out_split, out_len, out_json):
            if os.path.exists(path):
                sys.exit(f'Refusing to overwrite {path}')
        if not os.path.isdir(out_dir):
            sys.exit(f'No output folder {out_dir}')
    exclude = sorted(set(a.exclude))
    if len(exclude) != len(a.exclude):
        sys.exit('--exclude lists a section twice.')
    expect = parse_expect(a.expect)
    unknown = sorted(set(expect) - set(exclude))
    if unknown:
        sys.exit(f'--expect names sections that are not excluded: {unknown}')

    t0 = time.time()
    log(f'corpus {a.corpus}')
    ds = load_from_disk(a.corpus)
    n_rows = len(ds)
    log(f'corpus rows {n_rows:,}; columns {ds.column_names}')

    log('section map: one pass over the cell ids')
    starts, stops, names = section_blocks(ds, _batch_ids_from_cell_ids)
    if not (starts[0] == 0 and stops[-1] == n_rows
            and np.array_equal(starts[1:], stops[:-1])):
        sys.exit('The section blocks do not tile the corpus rows.')
    sections = sorted(set(names))
    code = {s: i for i, s in enumerate(sections)}
    block_code = np.asarray([code[s] for s in names], dtype=np.int64)
    section_rows = np.bincount(block_code, weights=stops - starts,
                               minlength=len(sections)).astype(np.int64)
    blocks_per_section = np.bincount(block_code, minlength=len(sections))
    multi = [sections[i] for i in np.flatnonzero(blocks_per_section > 1)]
    log(f'{len(sections)} sections in {len(names)} blocks; sections in more '
        f'than one block: {multi if multi else "none"}')

    lists = {}
    for s in SPLITS:
        lists[s] = load_int_list(old[s])
        log(f'October {s}: {len(lists[s]):,} rows')
    if a.expect_train_rows and len(lists['train']) != a.expect_train_rows:
        sys.exit(f"The October train list has {len(lists['train']):,} rows, "
                 f'expected {a.expect_train_rows:,}.')
    total = sum(len(v) for v in lists.values())
    if total != n_rows:
        sys.exit(f'The October lists hold {total:,} rows, the corpus {n_rows:,}.')
    owner = np.zeros(n_rows, dtype=np.int8)
    for k, s in enumerate(SPLITS, start=1):
        arr = lists[s]
        if arr.min() < 0 or arr.max() >= n_rows:
            sys.exit(f'October {s} holds rows outside the corpus.')
        if (owner[arr] != 0).any():
            sys.exit(f'October {s} shares rows with another list or repeats rows.')
        owner[arr] = k
    if (owner == 0).any():
        sys.exit('The October lists leave corpus rows out.')
    del owner
    if not (np.diff(lists['train']) > 0).all():
        sys.exit('The October train list is not strictly increasing.')
    log('the October lists partition the corpus; train is strictly increasing')

    counts, split_sections = {}, {}
    for s in SPLITS:
        c = codes_of_rows(lists[s], starts, block_code)
        if s == 'train':
            train_codes = c
        cnt = np.bincount(c, minlength=len(sections))
        present = cnt > 0
        partial = [sections[i] for i in np.flatnonzero(
            present & (cnt != section_rows))]
        if partial:
            sys.exit(f'October {s} holds part of sections {partial[:10]}')
        counts[s] = cnt
        split_sections[s] = {sections[i] for i in np.flatnonzero(present)}
        log(f'October {s}: {len(split_sections[s])} whole sections')
    for i, s1 in enumerate(SPLITS):
        for s2 in SPLITS[i + 1:]:
            both = split_sections[s1] & split_sections[s2]
            if both:
                sys.exit(f'Sections in both {s1} and {s2}: {sorted(both)[:10]}')
    heldout = split_sections['validation'] | split_sections['test']

    missing = [s for s in exclude if s not in code]
    if missing:
        sys.exit(f'Sections to exclude are not in the corpus: {missing}')
    not_train = [s for s in exclude if s not in split_sections['train']]
    if not_train:
        sys.exit(f'Sections to exclude are not October training sections: '
                 f'{not_train}')
    removed = {s: int(counts['train'][code[s]]) for s in exclude}
    for s, n in expect.items():
        if removed[s] != n:
            sys.exit(f'{s} has {removed[s]:,} training rows, expected {n:,}.')
    n_removed = sum(removed.values())
    if a.expect_removed is not None and n_removed != a.expect_removed:
        sys.exit(f'{n_removed:,} rows to remove, expected {a.expect_removed:,}.')
    excl_codes = np.asarray([code[s] for s in exclude], dtype=np.int64)
    keep = ~np.isin(train_codes, excl_codes)
    if int((~keep).sum()) != n_removed:
        sys.exit('Internal error: the kept mask disagrees with the counts.')
    new_idx = lists['train'][keep]
    log(f'remove {n_removed:,} rows of {len(exclude)} sections; keep '
        f'{len(new_idx):,} rows of {len(split_sections["train"]) - len(exclude)} '
        'sections')

    lengths_old = load_int_list(old_len)
    if len(lengths_old) != len(lists['train']):
        sys.exit(f'The October lengths list has {len(lengths_old):,} entries, '
                 f"the train list {len(lists['train']):,}.")
    if lengths_old.min() < 0 or lengths_old.max() > 2816:
        sys.exit('The October lengths list holds values outside 0..2816.')
    new_len = lengths_old[keep]
    log(f'lengths: mean {new_len.mean():.1f} (October list {lengths_old.mean():.1f})')

    steps = {f'{w}x{b}': {'october_train': steps_per_epoch(len(lists['train']), w, b),
                          'new_split': steps_per_epoch(len(new_idx), w, b)}
             for w, b in LAYOUTS}
    terra_dir = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(terra.__file__))))
    summary = {
        'format': 'terra96m_noleak_split_record_v1',
        'name': a.name,
        'tag': a.tag,
        'corpus': os.path.realpath(a.corpus),
        'corpus_rows': n_rows,
        'corpus_sections': len(sections),
        'sections_in_more_than_one_block': multi,
        'october_rows': {s: int(len(lists[s])) for s in SPLITS},
        'october_sections': {s: len(split_sections[s]) for s in SPLITS},
        'excluded_sections': removed,
        'removed_rows': n_removed,
        'rows': int(len(new_idx)),
        'sections': len(split_sections['train']) - len(exclude),
        'excluded_batch_ids_in_record': len(heldout) + len(exclude),
        'steps_per_epoch': steps,
        'lengths_mean': float(new_len.mean()),
        'inputs': {os.path.basename(p_): None for p_ in list(old.values()) + [old_len]},
        'outputs': {},
        'terra_src': terra_dir,
        'terra_commit': git_commit(terra_dir),
        'repro_commit': (open(os.environ['REPRO_COMMIT_FILE']).read().strip()
                         if os.environ.get('REPRO_COMMIT_FILE') else None),
        'script': os.path.abspath(__file__),
        'dry_run': a.dry_run,
    }
    log('sha256 of the inputs')
    for p_ in list(old.values()) + [old_len]:
        summary['inputs'][os.path.basename(p_)] = sha256_file(p_)
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ('inputs',)}, indent=1), flush=True)

    if a.dry_run:
        log(f'DRY RUN: nothing written ({time.time() - t0:.0f} s)')
        print('DRY RUN OK', flush=True)
        return 0

    log(f'write {out_split}')
    save_precomputed_split(ds, new_idx.tolist(), out_split,
                           excluded_batch_ids=sorted(heldout | set(exclude)))
    log(f'write {out_len}')
    with open(out_len, 'wb') as f:
        pickle.dump(new_len.tolist(), f, protocol=pickle.HIGHEST_PROTOCOL)

    log('read back (TERRA identity check) and compare')
    back = np.asarray(load_precomputed_split(out_split, ds), dtype=np.int64)
    if not np.array_equal(back, new_idx):
        sys.exit('The written split differs from the kept rows.')
    with open(out_split, 'rb') as f:
        rec = pickle.load(f)
    if sorted(rec['excluded_batch_ids']) != sorted(heldout | set(exclude)):
        sys.exit('The written record lists other excluded batch ids.')
    if not np.array_equal(load_int_list(out_len), new_len):
        sys.exit('The written lengths list differs.')
    for p_ in (out_split, out_len):
        summary['outputs'][os.path.basename(p_)] = sha256_file(p_)
    with open(out_json, 'w') as f:
        json.dump(summary, f, indent=1)
    log(f'wrote {out_json} ({time.time() - t0:.0f} s)')
    print('WRITE OK', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
