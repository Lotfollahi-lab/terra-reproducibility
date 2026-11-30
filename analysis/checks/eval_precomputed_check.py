#!/usr/bin/env python
"""
Real-data check of the precomputed evaluation inputs: evaluates one
checkpoint of a run with analysis/inference/test_model_checkpoint.py twice
per benchmark dataset, with the precomputed evaluation split and lengths list
(--eval_files require) and without them (--eval_files off, the rows found
from the cell id of every corpus row and the lengths derived from the rows),
and compares the results.

Each evaluation runs in its own scratch copy of the run folder,
<output>/<k>_<mode>/<cohort>/<run>, which holds only links to the run's
params.yaml and checkpoint: the run folder's cached adata and outputs are
never read or written (the check also confirms that the run folder's own
outputs of these datasets did not change). The runs go one after the other
in this job, on the same GPU, k-means on 2 threads (reruns identical); the
precomputed run of a dataset goes first, so its timings are not helped by the
other run's reads.

Checks per dataset (FAIL stops nothing; every check is reported):
  selection   both runs evaluated the same cells: number, batches and the
              sha256 of their cell ids in order (from each run's
              <ep>_<dataset>_test_set.json), also against the split's record;
              each run took the path of its mode
  lengths     (compact corpora) the precomputed list, entry by entry, equals
              the lengths TERRA's cell dataset derives for these rows without
              a list (layout_n_nonzero_tokens with the layout infer() gives
              the cell dataset); padded corpora read the stored
              n_nonzero_tokens of the same rows, no list
  embeddings  obs_names (order), obs and every embedding of the AnnData
              (obsm *_emb_layer_*, spatial), bit for bit
  kmeans      the k-means records (k, clusters, inertia, iterations, ...) and
              the NMI / ARI of each clustering, exactly
  run folder  the run folder's own outputs of these datasets are unchanged
Reported, not judged: UMAP coordinates, neighbour graphs and the cosine
similarity tables (scanpy's neighbour search and UMAP need not be bitwise
reproducible between runs).

Prints the checks, the timings of both paths (test-set selection, infer(),
k-means, wall time of each run) and 'RESULT: PASS' or 'RESULT: FAIL';
writes report.json to the output folder. Exit code 0 PASS, 1 FAIL, 2 the
check could not run.

The evaluations import TERRA as this process does (PYTHONPATH): with a TERRA
without data.precomputed_test_split, the precomputed run fails (require).
Farm: eval_precomputed_check.lsf (tiger, inference queue, 1 GPU).

  python eval_precomputed_check.py --run_folder_path <run> \
      --read_checkpoint terra-ep0_1.pth.tar --output_folder_path <new folder>
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import logging
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
INFERENCE = REPO / 'analysis' / 'inference'
SCRIPT = INFERENCE / 'test_model_checkpoint.py'
sys.path.insert(0, str(INFERENCE))
import eval_utils  # noqa: E402

REPORT_FORMAT = 'terra_eval_precomputed_check_v1'
# The datasets of test_model_checkpoint.py (its dataset names), whose block
# --include_<name before the first '-'> runs
DATASETS = ('xhs49-1b_1p', 'xhs1000-39b_1p', 'xhk1007-41b_1p',
            'xhb1002-75b_3p', 'chl59-8b_1p', 'chr78-11b_1p')
# xhs49: one batch (a contiguous slice of the corpus); xhs1000: three
# batches (a selection through an indices mapping), the smallest dataset
DEFAULT_DATASETS = ('xhs49-1b_1p', 'xhs1000-39b_1p')
MODES = ('require', 'off', 'auto')
# The path each mode must take
MODE_PATHS = {'require': 'precomputed_split', 'off': 'cell_ids'}
# obsm keys compared bit for bit: the embeddings and the coordinates
EXACT_OBSM = re.compile(r'(^|_)emb_layer_\d+$|^spatial$')
# Fields of the k-means records that must be equal (not 'seconds')
KMEANS_FIELDS = ('method', 'emb_key', 'use_rep', 'obs_col', 'n_cells',
                 'n_features', 'input_dtype', 'n_labels', 'k', 'n_clusters',
                 'n_init', 'random_state', 'init', 'algorithm', 'max_iter',
                 'tol', 'inertia', 'n_iter', 'threads', 'deterministic',
                 'cluster_key', 'sklearn_version')
INFERENCE_LINE = re.compile(r'Inference took (.+?) for ([\d,]+) cells '
                            r'\(([\d,.]+) cells/s\)')

logger = logging.getLogger('eval_precomputed_check')


class SetupError(Exception):
    """The check cannot run (exit code 2)."""


def dataset_name(name):
    """The full dataset name for a full or short one (xhs49)."""
    for d in DATASETS:
        if name in (d, d.split('-')[0]):
            return d
    raise SetupError(f'unknown dataset {name!r}; use one of {DATASETS} (or '
                     'the part before the first -).')


def include_flag(dataset):
    return f"--include_{dataset.split('-')[0]}"


def epoch_tag(read_checkpoint):
    """The prefix of test_model_checkpoint.py's output files for a
    checkpoint ('terra-ep0_1.pth.tar' -> 'ep0_1')."""
    return read_checkpoint.split('-')[1].split('.')[0]


def arm_folders(output, arms, cohort, run_name):
    """(artifacts folder, scratch run folder) of each run: <output>/<k>_<mode>
    and <output>/<k>_<mode>/<cohort>/<run_name>."""
    out = []
    for k, mode in enumerate(arms, 1):
        artifacts = Path(output) / f'{k}_{mode}'
        out.append((artifacts, artifacts / cohort / run_name))
    return out


def make_scratch_run_folder(run_folder, scratch, read_checkpoint):
    """A run folder with links to the run's params.yaml and checkpoint."""
    scratch.mkdir(parents=True)
    for name in ('params.yaml', read_checkpoint):
        (scratch / name).symlink_to(Path(run_folder) / name)


def run_folder_snapshot(run_folder, tag, datasets):
    """
    Size and modification time of the files of the run folder that
    test_model_checkpoint.py writes for these datasets and checkpoint (its
    adata, records, metrics and figures), to confirm that the check left
    them alone.
    """
    run_folder = Path(run_folder)
    snapshot = {}
    for d in datasets:
        patterns = [f'adata_{tag}_{d}.h5ad', f'{tag}_{d}_*',
                    f'figures/{tag}_{d}*', f'figures/show{tag}_{d}*']
        for pattern in patterns:
            for path in glob.glob(os.path.join(glob.escape(str(run_folder)),
                                               pattern)):
                try:
                    st = os.stat(path)
                except OSError:
                    continue
                snapshot[os.path.relpath(path, run_folder)] = [
                    st.st_size, st.st_mtime_ns]
    return snapshot


def run_evaluation(args, mode, artifacts, dataset, log_path):
    """test_model_checkpoint.py for one dataset in the scratch run folder;
    returns (exit code, wall seconds)."""
    cmd = [args.python, str(args.script),
           '--artifacts_folder_path', str(artifacts),
           '--cohort_name', args.cohort_name,
           '--load_timestamp', Path(args.run_folder_path).name,
           '--read_checkpoint', args.read_checkpoint,
           '--datasets_path', args.datasets_path,
           '--overwrite_tokenized_data_folder_path',
           args.overwrite_tokenized_data_folder_path,
           '--eval_files', mode,
           '--eval_files_folder_path', args.eval_files_folder_path,
           '--clustering', 'kmeans',
           '--kmeans_threads', str(args.kmeans_threads),
           '--batch_size', str(args.batch_size),
           '--aws_run' if args.aws_run else '--no-aws_run',
           include_flag(dataset)]
    env = dict(os.environ, PYTHONUNBUFFERED='1')
    t0 = time.time()
    with open(log_path, 'w') as log:
        log.write('$ ' + ' '.join(cmd) + '\n')
        log.flush()
        code = subprocess.run(cmd, cwd=str(Path(args.script).parent),
                              env=env, stdout=log,
                              stderr=subprocess.STDOUT).returncode
    return code, time.time() - t0


def _tail(path, n=40):
    try:
        with open(path, errors='replace') as f:
            lines = f.read().splitlines()
    except OSError:
        return ''
    return '\n'.join(lines[-n:])


def _read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


class Report:
    def __init__(self):
        self.checks = []

    def add(self, dataset, check, status, detail=''):
        self.checks.append({'dataset': dataset, 'check': check,
                            'status': status, 'detail': detail})
        print(f'[{status}] {dataset} {check}: {detail}', flush=True)

    @property
    def passed(self):
        return bool(self.checks) and not any(
            c['status'] == 'FAIL' for c in self.checks)


def compare_test_sets(report, dataset, arms, records):
    """The selected cells of every run against the first run's and the
    split's record; the path each run took."""
    ok = True
    for (k, mode), record in zip(enumerate(arms, 1), records):
        expected = MODE_PATHS.get(mode)
        if expected and record['path'] != expected:
            ok = False
            report.add(dataset, 'selection', 'FAIL',
                       f"run {k} (--eval_files {mode}) took the path "
                       f"{record['path']!r}, expected {expected!r}")
    keys = ('n_cells', 'batch_counts', 'cell_ids_sha256')
    ref = {key: records[0][key] for key in keys}
    for k, record in enumerate(records[1:], 2):
        got = {key: record[key] for key in keys}
        if got != ref:
            ok = False
            report.add(dataset, 'selection', 'FAIL',
                       f'run {k} selected other cells than run 1: '
                       f'{_differences(ref, got)}')
        if record['tokenized_data_folder_path'] != records[0][
                'tokenized_data_folder_path']:
            ok = False
            report.add(dataset, 'selection', 'FAIL',
                       f"run {k} read the corpus "
                       f"'{record['tokenized_data_folder_path']}', run 1 "
                       f"'{records[0]['tokenized_data_folder_path']}'")
    for k, record in enumerate(records, 1):
        split = record.get('split_record')
        if split and (split.get('n_rows') != ref['n_cells']
                      or split.get('cell_ids_sha256')
                      != ref['cell_ids_sha256']):
            ok = False
            report.add(dataset, 'selection', 'FAIL',
                       f"the split record of run {k} ({split.get('n_rows')} "
                       f"rows) does not hold the cells of run 1")
    if ok:
        paths = ', '.join(f"run {k} {r['path']}"
                          for k, r in enumerate(records, 1))
        report.add(dataset, 'selection', 'PASS',
                   f"{ref['n_cells']:,} cells {ref['batch_counts']}, cell ids "
                   f"sha256 {ref['cell_ids_sha256'][:16]}... in every run "
                   f'({paths})')


def _differences(a, b):
    return '; '.join(f'{k}: {a[k]!r} vs {b[k]!r}' for k in a if a[k] != b[k])


def todays_lengths(record, data_config):
    """
    The lengths TERRA's cell dataset derives without a list for the rows of
    the run's split (CellBaseDataset for compact data: layout_n_nonzero_tokens
    with seq_len_cell, n_segments = int((seq_len_cell + seq_len_neighborhood)
    / seq_len_cell), tokenized_seq_len_cell and truncate_neighbors from
    infer()'s _truncation_settings), with the summary of these rows.
    """
    import datasets
    from terra.datasets.compact import layout_n_nonzero_tokens
    from terra.datasets.utils import load_precomputed_split
    from terra.inference.embed import _truncation_settings

    ds = datasets.load_from_disk(record['tokenized_data_folder_path'])
    selection = ds.select(load_precomputed_split(record['split_path'], ds))
    summary = eval_utils.selection_summary(selection)
    truncate_neighbors, tokenized = _truncation_settings(selection,
                                                         data_config)
    seq_len_cell = data_config['seq_len_cell']
    n_segments = int((seq_len_cell + data_config['seq_len_neighborhood'])
                     / seq_len_cell)
    layout = {'seq_len_cell': seq_len_cell, 'n_segments': n_segments,
              'tokenized_seq_len_cell': tokenized or seq_len_cell,
              'truncate_neighbors': truncate_neighbors}
    lengths = np.asarray(layout_n_nonzero_tokens(selection, **layout),
                         dtype=np.int64)
    return summary, layout, lengths


def compare_lengths(report, dataset, arms, records, params_path):
    import pickle

    used = [(k, r) for k, r in enumerate(records, 1)
            if r['path'] == 'precomputed_split']
    if not used:
        report.add(dataset, 'lengths', 'SKIP', 'no run used a precomputed '
                   'split')
        return
    if records[0]['storage_format'] == 'padded':
        report.add(dataset, 'lengths', 'INFO', 'padded corpus: no lengths '
                   'list; every run reads the stored n_nonzero_tokens of the '
                   'same rows')
        return
    from terra.utils.config import create_params_from_YAML_wandb_config

    data_config = create_params_from_YAML_wandb_config(
        str(params_path), logging.getLogger('params'))['data']
    for k, record in used:
        if not record.get('lengths_path'):
            report.add(dataset, 'lengths', 'FAIL',
                       f'run {k} used the split of a compact corpus without '
                       f"a lengths list ({'; '.join(record.get('notes') or [])})")
            continue
        t0 = time.time()
        summary, layout, lengths = todays_lengths(record, data_config)
        with open(record['lengths_path'], 'rb') as f:
            given = np.asarray(pickle.load(f), dtype=np.int64)
        seconds = time.time() - t0
        problems = []
        if summary['cell_ids_sha256'] != record['cell_ids_sha256']:
            problems.append('the rows of the split are not the cells run '
                            f'{k} evaluated')
        if given.shape != lengths.shape:
            problems.append(f"the list has {given.size:,} entries, the "
                            f"selection {lengths.size:,} rows")
        elif not np.array_equal(given, lengths):
            diff = np.nonzero(given != lengths)[0]
            problems.append(
                f'{diff.size:,} of {lengths.size:,} entries differ (first at '
                f'{int(diff[0])}: list {int(given[diff[0]])}, derived '
                f'{int(lengths[diff[0]])})')
        if problems:
            report.add(dataset, 'lengths', 'FAIL',
                       f"{record['lengths_path']}: " + '; '.join(problems))
        else:
            report.add(dataset, 'lengths', 'PASS',
                       f"{lengths.size:,} entries of "
                       f"{os.path.basename(record['lengths_path'])} equal "
                       f'the derived lengths in layout {layout} (mean '
                       f'{lengths.mean():.1f}; derived in {seconds:.0f} s)')


def _array_difference(a, b):
    """'' if a and b (arrays, data frames or sparse matrices) are bitwise
    equal, else a description. Sparse matrices are never densified."""
    if hasattr(a, 'tocsr') or hasattr(b, 'tocsr'):
        if not (hasattr(a, 'tocsr') and hasattr(b, 'tocsr')):
            return 'sparse in one run only'
        a, b = a.tocsr(), b.tocsr()
        if a.shape != b.shape or a.dtype != b.dtype:
            return f'{a.dtype}{a.shape} vs {b.dtype}{b.shape}'
        a.sort_indices()
        b.sort_indices()
        if all(np.ascontiguousarray(x).tobytes()
               == np.ascontiguousarray(y).tobytes()
               for x, y in ((a.indptr, b.indptr), (a.indices, b.indices),
                            (a.data, b.data))):
            return ''
        delta = abs(a - b)
        return (f'{(a != b).nnz:,} entries differ (max abs difference '
                f'{delta.max() if delta.nnz else 0:.3g})')
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return f'{a.dtype}{a.shape} vs {b.dtype}{b.shape}'
    if np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes():
        return ''
    if a.dtype.kind in 'fc':
        with np.errstate(invalid='ignore'):
            delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
        rows = (int(np.count_nonzero(np.any(delta.reshape(len(a), -1) != 0,
                                            axis=1)))
                if a.ndim and len(a) else 0)
        return (f'max abs difference {np.nanmax(delta):.3g}, {rows:,} of '
                f'{len(a):,} rows differ')
    return f'{int(np.count_nonzero(a != b)):,} entries differ'


def compare_adatas(report, dataset, paths):
    """obs_names, obs, X and the exact obsm keys of every run against run 1
    (FAIL); the other obsm and obsp keys (INFO)."""
    import anndata as ad
    import pandas as pd

    adatas = [ad.read_h5ad(p) for p in paths]
    ref = adatas[0]
    ok = True
    info = []
    for k, other in enumerate(adatas[1:], 2):
        problems = []
        if list(other.obs_names) != list(ref.obs_names):
            problems.append(f'obs_names differ ({other.n_obs:,} and '
                            f'{ref.n_obs:,} cells)')
        else:
            try:
                pd.testing.assert_frame_equal(other.obs, ref.obs,
                                              check_exact=True)
            except AssertionError as e:
                problems.append('obs differ: ' + ' '.join(str(e).split())[:300])
        if (ref.X is None) != (other.X is None):
            problems.append('X is set in one run only')
        elif ref.X is not None:
            d = _array_difference(ref.X, other.X)
            if d:
                problems.append(f'X: {d}')
        exact = sorted(key for key in ref.obsm if EXACT_OBSM.search(key))
        if sorted(k2 for k2 in other.obsm if EXACT_OBSM.search(k2)) != exact:
            problems.append(f'embeddings {sorted(other.obsm)} vs '
                            f'{sorted(ref.obsm)}')
        elif not problems:
            for key in exact:
                d = _array_difference(ref.obsm[key], other.obsm[key])
                if d:
                    problems.append(f'obsm {key}: {d}')
        if not exact:
            problems.append('no embeddings (obsm *_emb_layer_*) to compare')
        if problems:
            ok = False
            report.add(dataset, 'embeddings', 'FAIL',
                       f'run {k} vs run 1: ' + '; '.join(problems)
                       + ' (if only the values differ, check whether two '
                       'runs of the same path agree on this GPU: '
                       "--arms off off)")
        for key in sorted(set(ref.obsm) - set(exact)):
            if key in other.obsm and not problems:
                d = _array_difference(ref.obsm[key], other.obsm[key])
                info.append(f"run {k} obsm {key}: {d or 'equal'}")
        for key in sorted(ref.obsp):
            if key in other.obsp and not problems:
                d = _array_difference(ref.obsp[key], other.obsp[key])
                info.append(f"run {k} obsp {key}: {d or 'equal'}")
    if ok:
        keys = sorted(key for key in ref.obsm if EXACT_OBSM.search(key))
        report.add(dataset, 'embeddings', 'PASS',
                   f'{ref.n_obs:,} cells (same obs_names and obs) and obsm '
                   f'{keys} bit for bit equal in every run')
    if info:
        report.add(dataset, 'umap/graphs', 'INFO', '; '.join(info))


def compare_kmeans(report, dataset, arms, folders, tag):
    """The k-means records and metrics of every run against run 1."""
    import pandas as pd

    def records(folder):
        found = {}
        for path in sorted(glob.glob(os.path.join(
                glob.escape(str(folder)), f'{tag}_{dataset}_*_emb_kmeans.json'))):
            found[os.path.basename(path)] = _read_json(path)
        return found

    def metrics(folder, key):
        """The metrics file's text (compared exactly: pandas writes the
        shortest repr of each float) and its values (round trip)."""
        path = Path(folder) / f'{tag}_{dataset}_{key}_metrics.csv'
        if not path.is_file():
            return None, None
        table = pd.read_csv(path, float_precision='round_trip')
        return path.read_text(), dict(zip(table['metric'],
                                          table['value'].astype(float)))

    ref = records(folders[0])
    if not ref:
        report.add(dataset, 'kmeans', 'FAIL', 'run 1 wrote no k-means record')
        return
    ok = True
    summary = []
    for name, record in ref.items():
        key = record['cluster_key']
        ref_text, ref_metrics = metrics(folders[0], key)
        summary.append(f"{key}: k {record['k']}, inertia {record['inertia']}, "
                       f"{record['n_iter']} iterations, {ref_metrics}")
        for k, folder in enumerate(folders[1:], 2):
            other = records(folder).get(name)
            if other is None:
                ok = False
                report.add(dataset, 'kmeans', 'FAIL',
                           f'run {k} wrote no {name}')
                continue
            a = {f: record.get(f) for f in KMEANS_FIELDS}
            b = {f: other.get(f) for f in KMEANS_FIELDS}
            if a != b:
                ok = False
                report.add(dataset, 'kmeans', 'FAIL',
                           f'{name}, run {k} vs run 1: {_differences(a, b)}')
            other_text, other_metrics = metrics(folder, key)
            if ref_text is None or other_text != ref_text:
                ok = False
                report.add(dataset, 'kmeans', 'FAIL',
                           f'metrics of {key}: run 1 {ref_metrics}, run {k} '
                           f'{other_metrics}')
    if ok:
        report.add(dataset, 'kmeans', 'PASS',
                   '; '.join(summary) + ' - equal in every run')


def compare_similarity(report, dataset, folders, tag):
    """The cosine similarity tables (INFO)."""
    texts = []
    for folder in folders:
        found = {}
        for path in sorted(glob.glob(os.path.join(
                glob.escape(str(folder)), f'{tag}_{dataset}_avg_*_cos_sim.csv'))):
            with open(path) as f:
                found[os.path.basename(path)] = f.read()
        texts.append(found)
    if not texts[0]:
        return
    same = all(t == texts[0] for t in texts[1:])
    report.add(dataset, 'cos_sim', 'INFO',
               f"{sorted(texts[0])}: {'equal' if same else 'differ'} in every "
               'run')


def timings(dataset, arms, records, walls, logs):
    rows = []
    for (k, mode), record, wall, log in zip(enumerate(arms, 1), records,
                                            walls, logs):
        loop = None
        try:
            with open(log, errors='replace') as f:
                found = INFERENCE_LINE.findall(f.read())
            if found:
                loop = found[-1][0]
        except OSError:
            pass
        rows.append({
            'dataset': dataset, 'run': k, 'mode': mode,
            'path': record.get('path') if record else None,
            'seconds_selection': record.get('seconds_selection')
            if record else None,
            'seconds_infer': record.get('seconds_inference')
            if record else None,
            'inference_loop': loop,
            'seconds_kmeans': record.get('seconds_kmeans') if record else None,
            'seconds_wall': round(wall, 1) if wall is not None else None})
    return rows


def _kmeans_seconds(folder, tag, dataset):
    total = 0.0
    for path in glob.glob(os.path.join(glob.escape(str(folder)),
                                       f'{tag}_{dataset}_*_emb_kmeans.json')):
        record = _read_json(path) or {}
        total += float(record.get('seconds') or 0)
    return round(total, 1)


def _fmt(seconds):
    if seconds is None:
        return '-'
    return f'{seconds:,.1f} s' if seconds < 10 else f'{seconds:,.0f} s'


def print_timings(rows):
    print('\nTimings (selection = finding the test set; infer() includes the '
          "cell dataset's lengths, the inference loop and the metadata):")
    header = (f"{'dataset':<16}{'run':<12}{'path':<19}{'selection':>11}"
              f"{'infer()':>11}{'loop':>14}{'k-means':>10}{'wall':>11}")
    print(header)
    for r in rows:
        print(f"{r['dataset']:<16}{str(r['run']) + ' ' + r['mode']:<12}"
              f"{str(r['path']):<19}{_fmt(r['seconds_selection']):>11}"
              f"{_fmt(r['seconds_infer']):>11}{str(r['inference_loop'] or '-'):>14}"
              f"{_fmt(r['seconds_kmeans']):>10}{_fmt(r['seconds_wall']):>11}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run_folder_path', required=True,
                   help='The run folder (params.yaml and the checkpoint), '
                        'e.g. <artifacts>/hst_corpus_110m/<timestamp>; only '
                        'read.')
    p.add_argument('--read_checkpoint', required=True,
                   help='Checkpoint file in the run folder, e.g. '
                        'terra-ep0_1.pth.tar.')
    p.add_argument('--output_folder_path', required=True,
                   help='New (or empty) scratch folder for the evaluations '
                        'and report.json.')
    p.add_argument('--cohort_name', default='hst_corpus_110m',
                   help='Cohort of the run (test_model_checkpoint.py '
                        '--cohort_name).')
    p.add_argument('--datasets', nargs='+', default=list(DEFAULT_DATASETS),
                   metavar='NAME',
                   help='Benchmark datasets (default: '
                        f"{' '.join(DEFAULT_DATASETS)}).")
    p.add_argument('--arms', nargs='+', default=['require', 'off'],
                   choices=MODES,
                   help='--eval_files of the runs compared, in order (default: '
                        'require off; "off off" checks whether two runs of '
                        "today's path agree bit for bit).")
    p.add_argument('--datasets_path', default='/nfs/team361/sb75/DATASETS',
                   help='test_model_checkpoint.py --datasets_path (default as '
                        'test_model_checkpoint_epochs.lsf).')
    p.add_argument('--overwrite_tokenized_data_folder_path', default='',
                   help="test_model_checkpoint.py's option (default empty: the "
                        "corpus of the run's params.yaml).")
    p.add_argument('--eval_files_folder_path', default='',
                   help="test_model_checkpoint.py's option (default: "
                        '<D>/tokenizer of the corpus).')
    p.add_argument('--aws_run', action=argparse.BooleanOptionalAction,
                   default=True,
                   help="test_model_checkpoint.py's --aws_run (default on, as "
                        'there).')
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--kmeans_threads', type=int, default=2,
                   help='k-means threads (2: reruns identical).')
    p.add_argument('--script', default=str(SCRIPT),
                   help='test_model_checkpoint.py to run (default: the one of '
                        'this checkout).')
    p.add_argument('--python', default=sys.executable,
                   help='Python of the evaluations (default: this one).')
    p.add_argument('--compare_only', action='store_true',
                   help='Do not evaluate: compare the runs already in the '
                        'output folder (e.g. after the job ran out of time '
                        'while comparing).')
    args = p.parse_args(argv)
    if len(args.arms) < 2:
        p.error('--arms needs at least two runs to compare.')
    if args.kmeans_threads < 1 or args.batch_size < 1:
        p.error('--kmeans_threads and --batch_size must be at least 1.')
    return args


def setup(args):
    run_folder = Path(os.path.abspath(args.run_folder_path.rstrip('/')))
    if not (run_folder / 'params.yaml').is_file():
        raise SetupError(f"'{run_folder}' has no params.yaml.")
    if '-' not in args.read_checkpoint:
        raise SetupError(f"--read_checkpoint '{args.read_checkpoint}': "
                         'test_model_checkpoint.py names its outputs after '
                         "the part after '-' (terra-ep0_1.pth.tar).")
    if not (run_folder / args.read_checkpoint).is_file():
        raise SetupError(f"'{run_folder}' has no checkpoint "
                         f"'{args.read_checkpoint}'.")
    if not Path(args.script).is_file():
        raise SetupError(f"no test_model_checkpoint.py at '{args.script}'.")
    args.run_folder_path = str(run_folder)
    args.datasets = [dataset_name(d) for d in args.datasets]
    if len(set(args.datasets)) != len(args.datasets):
        raise SetupError('--datasets lists a dataset twice.')
    output = Path(os.path.abspath(args.output_folder_path))
    args.output_folder_path = str(output)
    folders = arm_folders(output, args.arms, args.cohort_name,
                          run_folder.name)
    if args.compare_only:
        missing = [str(s) for _, s in folders if not s.is_dir()]
        if missing:
            raise SetupError('--compare_only: no runs in '
                             + ', '.join(missing))
        return run_folder, folders
    if output.exists() and any(output.iterdir()):
        raise SetupError(f"the output folder '{output}' is not empty (use a "
                         'new one, or --compare_only to compare its runs).')
    real = os.path.realpath(run_folder)
    for _, scratch in folders:
        if os.path.realpath(scratch).startswith(real + os.sep):
            raise SetupError('the output folder is inside the run folder.')
    output.mkdir(parents=True, exist_ok=True)
    for _, scratch in folders:
        make_scratch_run_folder(run_folder, scratch, args.read_checkpoint)
    return run_folder, folders


def _environment():
    info = {'host': platform.node(), 'python': platform.python_version(),
            'lsf_job_id': os.environ.get('LSB_JOBID'),
            'created': datetime.datetime.now(datetime.timezone.utc).isoformat(
                timespec='seconds')}
    try:
        import terra
        info['terra'] = os.path.dirname(os.path.abspath(terra.__file__))
        info['terra_reads_eval_inputs'] = eval_utils.terra_reads_eval_inputs()
    except ImportError as e:
        info['terra'] = f'not importable: {e}'
    try:
        info['gpus'] = subprocess.run(
            ['nvidia-smi', '-L'], capture_output=True, text=True,
            timeout=30).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        info['gpus'] = []
    return info


def main(argv=None):
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(name)s: '
                               '%(message)s')
    args = parse_args(argv)
    environment = _environment()
    if ('require' in args.arms and not args.compare_only
            and environment.get('terra_reads_eval_inputs') is False):
        print(f"ERROR: the TERRA in use ({environment.get('terra')}) does not "
              f'read data.{eval_utils.SPLIT_KEY}: the --eval_files require '
              'runs would fail. Put a TERRA with it first on PYTHONPATH '
              '(eval_precomputed_check.lsf: TERRA_REF).', file=sys.stderr)
        return 2
    try:
        run_folder, folders = setup(args)
    except SetupError as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return 2
    tag = epoch_tag(args.read_checkpoint)
    print(f"Check of the precomputed evaluation inputs: run {run_folder}, "
          f"checkpoint {args.read_checkpoint}, datasets {args.datasets}, runs "
          f"{[f'{k} {m}' for k, m in enumerate(args.arms, 1)]}, output "
          f"{args.output_folder_path}\nTERRA: {environment.get('terra')} "
          f"(reads the evaluation inputs: "
          f"{environment.get('terra_reads_eval_inputs')}); GPUs: "
          f"{environment.get('gpus')}", flush=True)
    before = run_folder_snapshot(run_folder, tag, args.datasets)

    report = Report()
    timing_rows = []
    for dataset in args.datasets:
        walls, logs = [], []
        failed = []
        for (k, mode), (artifacts, scratch) in zip(enumerate(args.arms, 1),
                                                    folders):
            log = scratch.parent.parent / f'{dataset}.log'
            logs.append(log)
            if args.compare_only or failed:
                # (after a failed run, the dataset's other runs are skipped)
                walls.append(None)
                continue
            print(f'{datetime.datetime.now():%H:%M:%S} {dataset}: run {k} '
                  f'(--eval_files {mode}) -> {log}', flush=True)
            code, wall = run_evaluation(args, mode, artifacts, dataset, log)
            walls.append(wall)
            print(f'{datetime.datetime.now():%H:%M:%S} {dataset}: run {k} '
                  f'exit code {code} after {wall:,.0f} s', flush=True)
            if code != 0:
                failed.append(k)
                report.add(dataset, f'run {k} ({mode})', 'FAIL',
                           f'test_model_checkpoint.py exit code {code}; last '
                           f'lines of {log}:\n{_tail(log)}')
        records = [_read_json(s / f'{tag}_{dataset}_test_set.json')
                   for _, s in folders]
        for record, (_, scratch) in zip(records, folders):
            if record is not None:
                record['seconds_kmeans'] = _kmeans_seconds(scratch, tag,
                                                           dataset)
        timing_rows += timings(dataset, args.arms, records, walls, logs)
        if failed or any(r is None for r in records):
            if not failed:
                report.add(dataset, 'records', 'FAIL', 'a run wrote no '
                           f'{tag}_{dataset}_test_set.json (a '
                           'test_model_checkpoint.py without it?)')
            continue
        compare_test_sets(report, dataset, args.arms, records)
        try:
            compare_lengths(report, dataset, args.arms, records,
                            run_folder / 'params.yaml')
        except Exception as e:  # report it, go on with the other checks
            report.add(dataset, 'lengths', 'FAIL',
                       f'{type(e).__name__}: {e}')
        adatas = [s / f'adata_{tag}_{dataset}.h5ad' for _, s in folders]
        if all(p.is_file() for p in adatas):
            compare_adatas(report, dataset, adatas)
        else:
            report.add(dataset, 'embeddings', 'FAIL', 'missing '
                       + ', '.join(str(p) for p in adatas if not p.is_file()))
        compare_kmeans(report, dataset, args.arms,
                       [s for _, s in folders], tag)
        compare_similarity(report, dataset, [s for _, s in folders], tag)

    after = run_folder_snapshot(run_folder, tag, args.datasets)
    if before == after:
        report.add('all', 'run folder', 'PASS',
                   f"{len(before)} existing outputs of these datasets in "
                   f'{run_folder} unchanged; nothing new written there')
    else:
        changed = sorted(set(before) ^ set(after)
                         | {k for k in before if after.get(k) != before[k]})
        report.add('all', 'run folder', 'FAIL',
                   f'outputs in {run_folder} changed during the check '
                   f'(another job evaluating this checkpoint?): {changed[:20]}')

    print_timings(timing_rows)
    result = 'PASS' if report.passed else 'FAIL'
    out = {
        'format': REPORT_FORMAT, 'result': result,
        'run_folder_path': str(run_folder),
        'read_checkpoint': args.read_checkpoint,
        'datasets': args.datasets, 'arms': args.arms,
        'output_folder_path': args.output_folder_path,
        'command': [os.path.basename(__file__)] + list(
            sys.argv[1:] if argv is None else argv),
        'environment': environment,
        'checks': report.checks, 'timings': timing_rows,
    }
    eval_utils.write_json(os.path.join(args.output_folder_path,
                                       'report.json'), out)
    n_fail = sum(c['status'] == 'FAIL' for c in report.checks)
    print(f"\nReport: {os.path.join(args.output_folder_path, 'report.json')}"
          f'\nRESULT: {result}' + (f' ({n_fail} failed checks)' if n_fail
                                   else ''), flush=True)
    return 0 if result == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
