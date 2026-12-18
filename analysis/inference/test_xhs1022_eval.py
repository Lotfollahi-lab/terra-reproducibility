"""
Offline tests of the ablation evaluation set xhs1022: test_model_checkpoint.py --include_xhs1022 (its main() with
stand-ins for TERRA and the model), eval_utils.score_niches / leiden_k_grid / check_eval_tokenization (also of datasets
tokenized with the statistics of other files) and the checks of the evaluated data (other tokenized data, metadata
folder, checkpoint, cached inputs), summarize_xhs1022_ablation.py, submit_xhs1022_ablation_eval.py with stand-ins for
bsub and bjobs (also the file statistics of a mini-corpus row's datasets), and DATASET_FLAGS / EXTRA_FLAGS / RAW_DATA /
ARTIFACTS_FOLDER of test_model_checkpoint_epochs.lsf. Needs numpy, pandas, anndata, scikit-learn, scanpy, matplotlib
and pyyaml (no torch or GPU); the real-Leiden check runs only if scanpy's leiden backend is installed, and the checks
against TERRA's reconcile_tokenizer_params and collect_adata_from_folder only if TERRA imports (e.g.
PYTHONPATH=<TERRA export>/src).

Usage: python test_xhs1022_eval.py [--scratch DIR]   (a new temporary folder is made inside DIR; nothing is deleted)
"""

import argparse
import ast
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_utils  # noqa: E402

N_PASS = 0


def check(condition, message):
    global N_PASS
    if not condition:
        raise AssertionError(f'FAIL {message}')
    N_PASS += 1
    print(f'PASS {message}')


def raises(function, exception, text=''):
    try:
        function()
    except exception as error:
        return text in str(error)
    return False


def synthetic_adata(batches_cells, n_labels=3, seed=0):
    """Cells of the given batches (batch -> cells), labels 0..n_labels-1 with well separated embeddings."""
    rng = np.random.default_rng(seed)
    batches, labels = [], []
    for batch, n in batches_cells.items():
        batches += [str(batch)] * n
        labels += list(rng.integers(0, n_labels, n))
    labels = np.array(labels)
    centers = rng.normal(size=(n_labels, 16)) * 10
    embedding = centers[labels] + rng.normal(size=(len(labels), 16)) * 0.1
    obs = pd.DataFrame({'batch': batches, 'niche_type': [f'niche{label}' for label in labels]},
                       index=[f'1022_batch{batch}_{i}' for i, batch in enumerate(batches)])
    adata = ad.AnnData(X=np.zeros((len(labels), 1), dtype=np.float32), obs=obs)
    adata.obsm['neighborhood_emb_layer_3'] = embedding.astype(np.float32)
    return adata


def test_constants():
    ids = eval_utils.XHS1022_BATCH_IDS
    numbers = [int(batch_id.split('batch')[1]) for batch_id in ids]
    check(len(ids) == 36 and len(set(ids)) == 36 and all(batch_id.startswith('1022_batch') for batch_id in ids),
          '36 distinct xhs1022 batch ids')
    check(numbers == list(range(0, 20)) + list(range(22, 38)),
          'psoriasis 0-19 and eczema 22-37; not the training batches 20/21 nor the unlabelled 38-54')
    check(eval_utils.XHS1022_GROUPS == {'psoriasis': tuple(range(20)), 'eczema': tuple(range(22, 38))}
          and eval_utils.XHS1022_NICHE_KEY == 'niche_type' and eval_utils.XHS1022_DATASET_NAME == 'xhs1022-55b_1p'
          and eval_utils.LEIDEN_K_GRID == (3, 5, 10, 15, 20) and eval_utils.LEIDEN_K_GRID_STEP == 0.01,
          'groups, label key, dataset name and the Leiden k grid')


def test_score_niches():
    adata = synthetic_adata({0: 120, 1: 90, 22: 150, 23: 60})
    groups = {'psoriasis': (0, 1, 2), 'eczema': (22, 23)}
    scores = eval_utils.score_niches(adata, 'neighborhood', use_rep='neighborhood_emb_layer_3',
                                     obs_col='niche_type', method='kmeans', groups=groups,
                                     kmeans_n_init=2, kmeans_random_state=0, kmeans_threads=1)
    check([score['scope'] for score in scores] == ['all', 'psoriasis', 'eczema'], 'scopes all, then each group')
    check([score['n_cells'] for score in scores] == [420, 210, 210], 'cells per scope')
    check(all(score['n_labels'] == 3 and score['cluster_key'] == 'neighborhood_emb_kmeans_k3' for score in scores),
          'k-means with as many clusters as labels in each scope')
    check(all(score['NMI'] > 0.99 and score['ARI'] > 0.99 for score in scores),
          'separable niches score NMI and ARI near 1 in every scope')
    check(all(isinstance(score['clustering'], dict) and 'leiden_k_grid' not in score for score in scores),
          'a clustering record per scope; no k grid unless asked')

    # Each group is clustered on its own cells (the stub sees the subsets), labels compared per scope
    seen = []

    def stub(subset, emb_key, use_rep, obs_col, method, **kwargs):
        seen.append((subset.n_obs, sorted(set(subset.obs['batch']))))
        subset.obs['stub'] = subset.obs[obs_col].astype(str)
        return 'stub', {'method': method}

    scores = eval_utils.score_niches(adata, 'neighborhood', use_rep='neighborhood_emb_layer_3',
                                     obs_col='niche_type', method='kmeans', groups=groups, cluster=stub)
    check(seen == [(420, ['0', '1', '22', '23']), (210, ['0', '1']), (210, ['22', '23'])],
          'every group is clustered on its own cells')
    check(all(score['NMI'] == 1.0 and score['ARI'] == 1.0 for score in scores), 'metrics compare labels per scope')
    check(raises(lambda: eval_utils.score_niches(adata, 'neighborhood', use_rep='neighborhood_emb_layer_3',
                                                 obs_col='niche_type', groups={'healthy': (20, 21)}, cluster=stub),
                 ValueError, 'No evaluated cell'), 'a group without cells is refused')

    # Leiden: each group gets the graph of its own cells, not the all-cells graph cut to the group (view input,
    # as run_inference returns it)
    import scanpy as sc
    view = synthetic_adata({0: 120, 1: 90, 22: 150, 23: 60, 40: 30})
    view = view[view.obs['batch'] != '40']
    graphs = []

    def graph_stub(subset, emb_key, use_rep, obs_col, method, **kwargs):
        graphs.append((subset.n_obs, subset.obsp[f'{emb_key}_connectivities'].copy(),
                       subset.obsm[use_rep].copy()))
        subset.obs['stub'] = subset.obs[obs_col].astype(str)
        return 'stub', {'method': method}

    eval_utils.score_niches(view, 'neighborhood', use_rep='neighborhood_emb_layer_3', obs_col='niche_type',
                            method='leiden', groups=groups, cluster=graph_stub)
    same = []
    for n_obs, graph, embedding in graphs[1:]:
        own = ad.AnnData(X=np.zeros((n_obs, 1), dtype=np.float32), obsm={'rep': embedding})
        sc.pp.neighbors(own, n_neighbors=15, use_rep='rep', key_added='g')
        same.append(abs(own.obsp['g_connectivities'] - graph).max() < 1e-6)
    check(len(graphs) == 3 and all(same), 'Leiden: each group is clustered on a graph of its own cells')


K_GRID_LEIDEN = eval_utils._k_grid_leiden


def dying_k_grid_leiden(resolution):
    """A worker of the parallel k-grid scan that dies at resolution 0.05."""
    if resolution == 0.05:
        os._exit(3)
    return K_GRID_LEIDEN(resolution)


def dying_early_k_grid_leiden(resolution):
    """A worker of the parallel k-grid scan that dies at resolution 0.02."""
    if resolution == 0.02:
        os._exit(3)
    return K_GRID_LEIDEN(resolution)


class DelayedFirstWait:
    """multiprocessing.connection.wait whose first call starts 1 s late, so that the scan reads the first worker's
    clustering and the second worker's death in the same round."""

    def __init__(self):
        import multiprocessing.connection
        self.wait = multiprocessing.connection.wait
        self.calls = 0

    def __call__(self, object_list, timeout=None):
        self.calls += 1
        if self.calls == 1:
            time.sleep(1)
        return self.wait(object_list, timeout)


def failing_k_grid_leiden(resolution):
    """A worker of the parallel k-grid scan whose Leiden call fails at resolution 0.05."""
    if resolution == 0.05:
        raise RuntimeError('stand-in failure at 0.05')
    return K_GRID_LEIDEN(resolution)


def hanging_k_grid_leiden(resolution):
    """A worker of the parallel k-grid scan that hangs, without using CPU time, at resolution 0.05."""
    if resolution == 0.05:
        time.sleep(600)
    return K_GRID_LEIDEN(resolution)


def pausing_k_grid_leiden(resolution):
    """A worker of the parallel k-grid scan that takes 3 s more at resolution 0.05."""
    if resolution == 0.05:
        time.sleep(3)
    return K_GRID_LEIDEN(resolution)


class SuspendedReadings:
    """Workers' CPU seconds of a job suspended between its first two readings (LSF bstop): the second comes 2 s
    later and shows no progress, the later ones do."""

    def __init__(self):
        self.calls = 0

    def __call__(self, processes):
        self.calls += 1
        if self.calls == 2:
            time.sleep(2)
            return 1.0
        return float(self.calls)


def test_leiden_k_grid():
    adata = synthetic_adata({0: 60, 22: 60})
    # Scripted numbers of clusters per resolution: 5 and 20 are jumped over
    counts = {0.01: 2, 0.02: 2, 0.03: 3, 0.04: 4, 0.05: 6, 0.06: 6, 0.07: 10, 0.08: 12, 0.09: 15}
    calls = []

    def stub_leiden(data, resolution, key):
        calls.append(resolution)
        n = counts.get(resolution, 21)
        data.obs[key] = pd.Categorical([str(i % n) for i in range(data.n_obs)])

    record = eval_utils.leiden_k_grid(adata, 'neighborhood', 'niche_type', leiden=stub_leiden, stop_after=10)
    per_k = {entry['k']: entry for entry in record['per_k']}
    check([per_k[k]['resolution'] for k in (3, 10, 15)] == [0.03, 0.07, 0.09],
          'each k at the lowest resolution of the 0.01 scan that gives exactly k clusters')
    check(per_k[5]['resolution'] is None and per_k[20]['resolution'] is None
          and {entry['n_clusters'] for entry in per_k[5]['closest']} <= {4, 6},
          'a k the counts jump over is reported unmatched, with the closest counts tried')
    check(record['n_matched'] == 3 and calls == [round(0.01 * i, 6) for i in range(1, 20)]
          and record['n_calls'] == 19, 'the scan stops after 10 resolutions above the largest k')
    check(abs(record['NMI_mean'] - np.mean([per_k[k]['NMI'] for k in (3, 10, 15)])) < 1e-12
          and abs(record['ARI_mean'] - np.mean([per_k[k]['ARI'] for k in (3, 10, 15)])) < 1e-12,
          'the means are over the matched k')
    check(all(f'neighborhood_emb_leiden_k{k}' in adata.obs for k in (3, 10, 15))
          and 'neighborhood_emb_leiden_kgrid_scan' not in adata.obs, 'matched clusterings kept, scan column removed')
    counts.update({0.05: 5, 0.10: 20})
    calls.clear()
    record = eval_utils.leiden_k_grid(adata, 'neighborhood', 'niche_type', leiden=stub_leiden)
    check(record['n_matched'] == 5 and record['n_calls'] == 10 and calls[-1] == 0.10,
          'the scan stops once every k is matched')
    check(raises(lambda: eval_utils.leiden_k_grid(adata, 'neighborhood', 'niche_type', k_grid=(1, 5),
                                                  leiden=stub_leiden), ValueError, 'at least 2'),
          'a k below 2 is refused')

    # Through score_niches: one record per scope, on each scope's own graph
    adata = synthetic_adata({0: 60, 1: 60, 22: 60, 23: 60})
    scores = eval_utils.score_niches(adata, 'neighborhood', use_rep='neighborhood_emb_layer_3',
                                     obs_col='niche_type', method='kmeans',
                                     groups={'psoriasis': (0, 1), 'eczema': (22, 23)}, k_grid=(3, 5),
                                     k_grid_kwargs={'leiden': stub_leiden}, kmeans_n_init=2, kmeans_threads=1)
    check(all(score['leiden_k_grid']['k_grid'] == [3, 5] for score in scores)
          and all('neighborhood_connectivities' in adata.obsp for _ in [0]),
          'score_niches adds the k-grid record to every scope (the graph is built when missing)')

    # The real scanpy call, when its Leiden backend is installed
    import scanpy as sc
    adata = synthetic_adata({0: 150, 22: 150}, n_labels=5)
    sc.pp.neighbors(adata, n_neighbors=15, use_rep='neighborhood_emb_layer_3', key_added='neighborhood')
    try:
        record = eval_utils.leiden_k_grid(adata, 'neighborhood', 'niche_type', k_grid=(3, 5), max_resolution=1.0)
    except ImportError as error:
        print(f'SKIP real Leiden ({error})')
        return
    check(record['n_calls'] >= 1 and all(entry['resolution'] is None or entry['NMI'] is not None
                                         for entry in record['per_k']),
          f"real scanpy Leiden scan: {record['n_matched']} of 2 k matched in {record['n_calls']} calls")

    # The parallel scan: the record and the kept clusterings of the sequential scan (real scanpy Leiden), also when
    # a worker dies, fails or hangs, or the workers cannot be started, and the scan goes on in this process
    # (an unstructured embedding, so that the number of clusters grows with the resolution)
    import multiprocessing
    import multiprocessing.connection
    import warnings
    rng = np.random.default_rng(5)
    adata = ad.AnnData(obs=pd.DataFrame({'niche_type': rng.integers(0, 6, 800).astype(str)},
                                        index=[f'cell{i}' for i in range(800)]))
    adata.obsm['neighborhood_emb_layer_3'] = rng.normal(size=(800, 8)).astype(np.float32)
    sc.pp.neighbors(adata, n_neighbors=15, use_rep='neighborhood_emb_layer_3', key_added='neighborhood')
    own_cpu = eval_utils._cpu_seconds([multiprocessing.current_process()])
    check(own_cpu is None or own_cpu > 0, f'CPU seconds of a process from /proc ({own_cpu}; None without /proc)')

    def no_workers(n_workers):
        raise BlockingIOError(11, 'Resource temporarily unavailable')

    # Without /proc (macOS) the stand-in reads the workers' CPU time as constant
    hanging = {'_k_grid_leiden': hanging_k_grid_leiden,
               **({} if own_cpu is not None else {'_cpu_seconds': lambda processes: 1.0})}
    cases = [('sequential', {}, {}), ('parallel', {'n_jobs': 3}, {}),
             ('dying worker', {'n_jobs': 2}, {'_k_grid_leiden': dying_k_grid_leiden}),
             ('failing worker', {'n_jobs': 2}, {'_k_grid_leiden': failing_k_grid_leiden}),
             ('hanging worker', {'n_jobs': 2, 'stall_timeout': 1, 'poll': 0.2}, hanging),
             ('suspended job', {'n_jobs': 2, 'stall_timeout': 1, 'poll': 0.2},
              {'_k_grid_leiden': pausing_k_grid_leiden, '_cpu_seconds': SuspendedReadings()}),
             ('death read with a clustering', {'n_jobs': 2},
              {'_k_grid_leiden': dying_early_k_grid_leiden, (multiprocessing.connection, 'wait'): DelayedFirstWait()}),
             ('workers not started', {'n_jobs': 2}, {'_start_k_grid_workers': no_workers})]
    runs = {}
    for name, options, patches in cases:
        data = adata.copy()
        # Patched attributes: of eval_utils, or (module, name)
        targets = {key if isinstance(key, tuple) else (eval_utils, key): value for key, value in patches.items()}
        saved = {target: getattr(*target) for target in targets}
        for (owner, attribute), value in targets.items():
            setattr(owner, attribute, value)
        start = time.time()
        try:
            record = eval_utils.leiden_k_grid(data, 'neighborhood', 'niche_type', max_resolution=3.0, **options)
        finally:
            for (owner, attribute), value in saved.items():
                setattr(owner, attribute, value)
        runs[name] = (data, record, time.time() - start, multiprocessing.active_children())

    def comparable(record):
        return {key: value for key, value in record.items()
                if key not in ('seconds', 'n_jobs', 'in_process_from', 'fallback_reason')}

    first = runs['sequential'][1]
    keys = [entry['cluster_key'] for entry in first['per_k'] if entry['cluster_key']]
    check(first['n_matched'] >= 3 and len(keys) == first['n_matched'],
          f"the scan of the unstructured embedding matches {first['n_matched']} of 5 k")
    check(first['n_jobs'] == 1 and first['in_process_from'] is None and first['fallback_reason'] is None,
          'sequential scan by default')
    # name: (n_jobs, test of in_process_from (the first resolution clustered in this process), text of the reason)
    expected = {'parallel': (3, lambda value: value is None, None),
                'dying worker': (2, lambda value: value is not None and value <= 0.05, 'ended'),
                'failing worker': (2, lambda value: value is not None and value <= 0.05,
                                   'RuntimeError: stand-in failure at 0.05'),
                'hanging worker': (2, lambda value: value == 0.05, 'used no CPU time for 1 s'),
                'suspended job': (2, lambda value: value is None, None),
                # 0.01 comes from the worker that finished it, so the first clustered here is 0.02
                'death read with a clustering': (2, lambda value: value == 0.02, 'ended'),
                'workers not started': (2, lambda value: value == 0.01, 'could not be started')}
    for name, (n_jobs, first_here, reason) in expected.items():
        data, record, seconds, children = runs[name]
        same = (comparable(record) == comparable(first)
                and all((data.obs[key].astype(str) == runs['sequential'][0].obs[key].astype(str)).all()
                        for key in keys)
                and 'neighborhood_emb_leiden_kgrid_scan' not in data.obs)
        fallback = (first_here(record['in_process_from'])
                    and (record['fallback_reason'] is None if reason is None
                         else reason in (record['fallback_reason'] or '')))
        check(same and record['n_jobs'] == n_jobs and fallback and not children and seconds < 120,
              f"{name}: the record and clusterings of the sequential scan ({first['n_matched']} k matched in "
              f"{first['n_calls']} calls), in this process from {record['in_process_from']}, no worker left "
              f"({seconds:.1f} s)")
    check(eval_utils._K_GRID_GRAPH is None, 'worker graph freed')

    # The workers do not repeat scanpy's warning about its future default Leiden backend (shown as by default)
    with warnings.catch_warnings(), tempfile.TemporaryFile(mode='w+') as captured:
        warnings.resetwarnings()
        warnings.simplefilter('default')
        sys.stderr.flush()
        saved_stderr = os.dup(2)
        os.dup2(captured.fileno(), 2)
        try:
            record = eval_utils.leiden_k_grid(adata.copy(), 'neighborhood', 'niche_type', max_resolution=0.1,
                                              n_jobs=2)
        finally:
            sys.stderr.flush()
            os.dup2(saved_stderr, 2)
            os.close(saved_stderr)
        captured.seek(0)
        output = captured.read()
    check(record['n_calls'] >= 1 and eval_utils._LEIDEN_BACKEND_WARNING not in output,
          "the workers do not print scanpy's Leiden backend warning")
    check(raises(lambda: eval_utils.leiden_k_grid(adata, 'neighborhood', 'niche_type', n_jobs=0), ValueError,
                 'n_jobs'), 'n_jobs below 1 is refused')


SUBMIT_SCRIPT = 'submit_xhs1022_ablation_eval.py'
MINI = 'hst_corpus_110m_train_sub0p1pct_knn10'
EVAL = 'xhs1022_heldout36'
SECTIONS = [f'1022_batch{batch}' for batch in list(range(0, 20)) + list(range(22, 38))]
# The note of summarize_xhs1022_ablation.py under the tables (followed by ': <flagged variants>')
PER_FILE_NOTE = ("per-file statistics: training = mini-corpus file (no file_statistics in the training dataset's "
                 'ablation_provenance.json), evaluation = full section; compare with care')


def error_text(function) -> str:
    """The message of the exception `function` raises ('' without one)."""
    try:
        function()
    except Exception as error:  # noqa: BLE001 (the tests compare messages)
        return str(error)
    return ''


def write_manifest(root: Path, rows):
    columns = ['index', 'run_id', 'run_name', 'variant', 'category', 'label', 'replicate', 'seed', 'code_version',
               'config_file_path', 'run_folder_path', 'eval_folder_path', 'source']
    lines = ['\t'.join(columns)]
    for index, (variant, category, label, replicate, source) in enumerate(rows, start=1):
        run_id = f'{variant}_rep{replicate}_abcdef{index:02d}'
        values = {'index': index, 'run_id': run_id, 'run_name': f'{variant}_rep{replicate}', 'variant': variant,
                  'category': category, 'label': label, 'replicate': replicate, 'seed': 1000 * replicate,
                  'code_version': 'terra x', 'config_file_path': root / 'configs' / f'{run_id}.yaml',
                  'run_folder_path': root / 'runs' / run_id, 'eval_folder_path': root / 'eval' / run_id,
                  'source': source}
        lines.append('\t'.join(str(values[column]) for column in columns))
    (root / 'manifest.tsv').write_text('\n'.join(lines) + '\n')
    return [dict(zip(columns, line.split('\t'))) for line in lines[1:]]


def write_scores(run_folder: Path, values, clustering='kmeans', legacy=False, trained=True, k_grid=None,
                 data=None, n_cells=100, checkpoint=None, matched=(3, 5), mtime=None) -> Path:
    """values: scope -> (NMI, ARI); k_grid: scope -> (NMI, ARI) of the grid 3, 5: the scores are these minus 0.01 at
    k 3 and plus 0.01 at k 5, at the k `matched`, and the means are over those (as eval_utils.leiden_k_grid; the means
    over both k are the given values); data: the record's data paths; checkpoint: the record's checkpoint
    (eval_utils.checkpoint_identity); mtime: the file's modification time."""
    run_folder.mkdir(parents=True, exist_ok=True)
    if trained:
        (run_folder / 'training_complete').write_text('trained\n')
    scores = []
    for scope, (nmi, ari) in values.items():
        score = {'scope': scope, 'n_cells': n_cells, 'n_labels': 20, 'cluster_key': 'neighborhood_emb_kmeans_k20',
                 'NMI': nmi, 'ARI': ari}
        if k_grid:
            grid_nmi, grid_ari = k_grid[scope]
            per_k = [{'k': k, 'resolution': 0.01 * k if k in matched else None,
                      'NMI': grid_nmi + offset if k in matched else None,
                      'ARI': grid_ari + offset if k in matched else None} for k, offset in ((3, -0.01), (5, 0.01))]
            found = [entry for entry in per_k if entry['resolution'] is not None]
            score['leiden_k_grid'] = {
                'k_grid': [3, 5], 'n_matched': len(found),
                'NMI_mean': sum(entry['NMI'] for entry in found) / len(found) if found else None,
                'ARI_mean': sum(entry['ARI'] for entry in found) / len(found) if found else None, 'per_k': per_k}
        scores.append(score)
    name = (f'ep299_xhs1022-55b_1p_niche_scores.json' if legacy
            else f'ep299_xhs1022-55b_1p_niche_scores_{clustering}.json')
    path = run_folder / name
    path.write_text(json.dumps({'dataset': 'xhs1022-55b_1p', 'clustering': clustering,
                                **({'checkpoint': checkpoint} if checkpoint else {}),
                                'metatokens': {'special_tokens': ['batch'], 'special_token_pad_ratio': 0.0,
                                               'padded_at_inference': True},
                                **({'data': data} if data else {}),
                                'scores': scores}))
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def write_params(run_folder: Path, tokenized, epochs=300, **data):
    import yaml
    run_folder.mkdir(parents=True, exist_ok=True)
    (run_folder / 'params.yaml').write_text(yaml.safe_dump({'data': {'tokenized_data_folder_path': str(tokenized),
                                                                     **data},
                                                            'state': {'write_tag': 'terra'},
                                                            'optimization': {'epochs': epochs}}))


def run_summary(artifact: Path, *extra):
    return subprocess.run([sys.executable, str(HERE / 'summarize_xhs1022_ablation.py'), '--artifact_folder_path',
                           str(artifact), *extra], capture_output=True, text=True)


def test_summarize(root: Path):
    artifact = root / 'artifacts' / 'campaign'
    artifact.mkdir(parents=True)
    rows = write_manifest(artifact, [('base', 'base', 'Base', 1, 'corpus'),            # 1 legacy file name
                                     ('03_mask', 'masking_ratio', '0.3', 1, 'corpus'),  # 2
                                     ('08_mask', 'masking_ratio', '0.8', 1, 'corpus'),  # 3 leiden scores only
                                     ('base', 'base', 'Base', 2, 'corpus'),             # 4
                                     ('03_mask', 'masking_ratio', '0.3', 2, 'corpus'),  # 5
                                     ('no_metatk', 'metatoken', 'None', 1, 'corpus'),   # 6 not trained
                                     ('04_mask', 'masking_ratio', '0.4', 1, 'corpus'),  # 7 scored, not trained
                                     ('mean', 'normalization_full', 'Mean', 1, 'minicorpus'),   # 8 trained
                                     ('mean', 'normalization_full', 'Mean', 2, 'minicorpus'),   # 9 scored
                                     ('seurat', 'normalization_full', 'Seurat', 1, 'minicorpus'),  # 10 per-file stats
                                     ('05_mask', 'masking_ratio', '0.5', 1, 'corpus'),  # 11 older checkpoint
                                     ('05_mask', 'masking_ratio', '0.5', 2, 'corpus'),  # 12 last checkpoint
                                     ('mean', 'normalization_full', 'Mean', 3, 'minicorpus')])  # 13 other data
    folder = {int(row['index']): Path(row['run_folder_path']) for row in rows}
    gold = '/D/gold/cell-graph-tokenizer'

    def mini_paths(tokenization):
        return f'{gold}/{MINI}/{MINI}_{tokenization}.dataset', f'{gold}/{EVAL}/{EVAL}_{tokenization}.dataset'

    three = {'all': (0.30, 0.10), 'psoriasis': (0.31, 0.11), 'eczema': (0.29, 0.09)}
    write_scores(folder[1], {'all': (0.50, 0.30), 'psoriasis': (0.55, 0.35), 'eczema': (0.45, 0.25)}, legacy=True)
    write_scores(folder[4], {'all': (0.54, 0.34), 'psoriasis': (0.57, 0.37), 'eczema': (0.47, 0.27)},
                 k_grid={'all': (0.40, 0.20), 'psoriasis': (0.41, 0.21), 'eczema': (0.42, 0.22)})
    write_scores(folder[2], {'all': (0.60, 0.40), 'psoriasis': (0.61, 0.41), 'eczema': (0.59, 0.39)},
                 k_grid={'all': (0.45, 0.25), 'psoriasis': (0.46, 0.26), 'eczema': (0.47, 0.27)})
    write_scores(folder[5], {'all': (0.66, 0.44), 'psoriasis': (0.67, 0.45), 'eczema': (0.65, 0.43)})
    write_scores(folder[3], {'all': (0.9, 0.9)}, clustering='leiden')
    write_scores(folder[7], {'all': (0.7, 0.5)}, trained=False)
    folder[8].mkdir(parents=True)
    (folder[8] / 'training_complete').write_text('trained\n')
    trained_x, eval_x = mini_paths('x')
    mini_data = {'tokenized_data_folder_path': eval_x, 'trained_tokenized_data_folder_path': trained_x,
                 'raw_data_folder_path': f'/D/silver/{EVAL}'}
    write_params(folder[9], trained_x, rank_gene_norm_method='mean')
    write_scores(folder[9], three, data=mini_data)
    trained_seurat, eval_seurat = mini_paths('seurat')
    write_params(folder[10], trained_seurat, rank_gene_norm_method='seurat_v3', count_gene_norm_method='seurat_v3')
    write_scores(folder[10], three, data={'tokenized_data_folder_path': eval_seurat})
    # 11: the checkpoint changed after the scores; 12: the scores of the last checkpoint (a corpus run with a
    # Pearson-residual key: per-file statistics are flagged for mini-corpus runs only)
    for index in (11, 12):
        write_params(folder[index], f'{gold}/hst_corpus_110m/hst_corpus_110m_x.dataset',
                     count_count_norm_method='analytic_pearson_residuals')
        (folder[index] / 'terra-latest.pth.tar').write_bytes(b'last checkpoint')
    current = eval_utils.checkpoint_identity(folder[12] / 'terra-latest.pth.tar')
    write_scores(folder[11], three, checkpoint=dict(eval_utils.checkpoint_identity(folder[11] / 'terra-latest.pth.tar'),
                                                    bytes=3))
    grid12 = {'all': (0.43, 0.23), 'psoriasis': (0.44, 0.24), 'eczema': (0.45, 0.25)}
    scores12 = {'all': (0.58, 0.38), 'psoriasis': (0.59, 0.39), 'eczema': (0.57, 0.37)}
    write_scores(folder[12], scores12, k_grid=grid12, checkpoint=current)
    write_params(folder[13], trained_x)
    write_scores(folder[13], three, data={'tokenized_data_folder_path': f'{gold}/{EVAL}/{EVAL}_other.dataset'})
    result = run_summary(artifact)
    check(result.returncode == 0, f'the summary runs ({result.stderr.strip()[-300:]})')
    output = artifact / 'eval_xhs1022'
    runs = pd.read_csv(output / 'runs.tsv', sep='\t')
    variants = pd.read_csv(output / 'variants.tsv', sep='\t')
    status = pd.read_csv(output / 'status.tsv', sep='\t')
    check(len(runs) == 21 and set(runs['variant']) == {'base', '03_mask', 'mean', 'seurat', '05_mask'},
          'seven current k-means runs x three scopes (the legacy file is read; leiden scores, unfinished runs and '
          'scores of an older checkpoint or other data are not)')
    mini = runs[runs['variant'] == 'mean']
    check(set(mini['tokenized_data_folder_path']) == {eval_x}
          and runs[runs['variant'] == 'base']['tokenized_data_folder_path'].isna().all(),
          "runs.tsv names the tokenized dataset a run's cells were read from (empty in older records)")
    check({'NMI_k3', 'ARI_k5', 'NMI_kgrid', 'ARI_kgrid', 'kgrid_n_matched', 'k_grid', 'kgrid_matched'}
          <= set(runs.columns) and runs['NMI_kgrid'].notna().sum() == 9
          and set(runs[runs['NMI_kgrid'].notna()]['kgrid_matched']) == {'3,5'},
          'k-grid means, the grid, the matched k and per-k scores in runs.tsv (where recorded)')
    flagged = runs.groupby('index')['per_file_statistics'].first().to_dict()
    check(flagged == {1: False, 2: False, 4: False, 5: False, 9: False, 10: True, 12: False},
          'per_file_statistics: mini-corpus runs normalized with Seurat v3 / Pearson residuals whose training dataset '
          'has no file_statistics (row 10: no provenance file) only (not a corpus run with such a key)')
    state = dict(zip(status['index'], status['state']))
    check(state == {1: 'evaluated (no k-grid, legacy file name)', 2: 'evaluated', 3: 'trained, not evaluated',
                    4: 'evaluated', 5: 'evaluated', 6: 'not trained', 7: 'evaluated before training finished',
                    8: 'trained, not evaluated', 9: 'evaluated', 10: 'evaluated',
                    11: 'evaluated on an older checkpoint or other data', 12: 'evaluated',
                    13: 'evaluated on an older checkpoint or other data'},
          'the state of every manifest row (mini-corpus rows as corpus rows)')
    detail = dict(zip(status['index'], status['detail'].fillna('')))
    check(f"scored with a checkpoint of 3 bytes from {current['mtime']}" in detail[11]
          and f'scored on the tokenized data {gold}/{EVAL}/{EVAL}_other.dataset, not on {eval_x}' in detail[13],
          "status.tsv: why a run's scores are not current (another checkpoint, another evaluation dataset)")
    base_all = variants[(variants['variant'] == 'base') & (variants['scope'] == 'all')].iloc[0]
    check(base_all['n'] == 2 and abs(base_all['NMI_mean'] - 0.52) < 1e-9
          and abs(base_all['NMI_sd'] - np.std([0.50, 0.54], ddof=1)) < 1e-9 and base_all['NMI_paired_diff'] == 0
          and base_all['NMI_kgrid_n'] == 1 and base_all['kgrid_n_matched_min'] == 2,
          'base: n, mean, sd and a zero paired difference; k grid of one run, its matched k')
    mask_all = variants[(variants['variant'] == '03_mask') & (variants['scope'] == 'all')].iloc[0]
    check(mask_all['NMI_n_pairs'] == 2 and abs(mask_all['NMI_paired_diff'] - 0.11) < 1e-9
          and abs(mask_all['NMI_paired_sd'] - np.std([0.10, 0.12], ddof=1)) < 1e-9
          and abs(mask_all['NMI_diff_to_base'] - (0.63 - 0.52)) < 1e-9,
          'differences to the base paired by replicate (and unpaired)')
    check(mask_all['NMI_kgrid_n_pairs'] == 0 and np.isnan(mask_all['NMI_kgrid_paired_diff'])
          and abs(mask_all['NMI_kgrid_diff_to_base'] - (0.45 - 0.40)) < 1e-9,
          'k grid: no pair when the replicates differ; unpaired difference of the means')
    check(list(variants[variants['scope'] == 'all']['variant']) == ['base', '03_mask', 'mean', 'seurat', '05_mask'],
          'variants in the manifest order, base first, scope all first')
    mask05 = variants[(variants['variant'] == '05_mask') & (variants['scope'] == 'all')].iloc[0]
    check(mask05['n'] == 1 and abs(mask05['NMI_mean'] - 0.58) < 1e-9 and variants['kgrid_n_matched_min'].isna().any(),
          'a run scored with an older checkpoint is left out of the tables; variants without a k grid have no '
          'kgrid_n_matched_min')
    check('trained, not evaluated: row 3 08_mask_rep1' in result.stdout
          and 'evaluated before training finished (scores of an unfinished checkpoint): row 7' in result.stdout
          and 'Leiden k-grid, mean over the matched k' in result.stdout and 'k-means, k = number' in result.stdout
          and 'each k-grid difference over the k both runs matched' in result.stdout,
          'pending rows, unfinished scores and both metric blocks are printed (k grid: shared-k differences)')
    mask05 = variants[(variants['variant'] == '05_mask') & (variants['scope'] == 'all')].iloc[0]
    check(mask05['NMI_kgrid_n_pairs'] == 1 and abs(mask05['NMI_kgrid_paired_diff'] - 0.03) < 1e-9
          and abs(mask05['ARI_kgrid_diff_to_base'] - 0.03) < 1e-9 and mask05['kgrid_shared_k'] == '2:3,5'
          and mask05['kgrid_pairs_no_shared_k'] == 0 and mask05['kgrid_cross_pairs_no_shared_k'] == 0,
          'k grid: replicate 2 paired with the base over the k both runs matched (kgrid_shared_k)')
    check('trained, not evaluated: row 8 mean_rep1' in result.stdout and 'not evaluable' not in result.stdout,
          'trained mini-corpus rows are listed as pending (they are scored on xhs1022 tokenized as they were)')
    check('evaluated (no k-grid, legacy file name; in the k-means tables only): row 1 base_rep1' in result.stdout
          and 'evaluated on an older checkpoint or other data (left out of the tables): row 11 05_mask_rep1'
          in result.stdout and 'row 13 mean_rep3' in result.stdout,
          'legacy scores and scores of an older checkpoint or other data are printed')
    tables, _, rest = result.stdout.partition('Rows per category:')
    check(f'{PER_FILE_NOTE}: seurat' in tables,
          'a note under the tables names the variants normalized with per-file statistics')
    check('WARNING' not in result.stdout, 'no warning when every run was scored on the same cells and k')
    # A k-grid mean over fewer k than the others
    write_scores(folder[12], scores12, k_grid=grid12, checkpoint=current, matched=(3,))
    result = run_summary(artifact)
    variants = pd.read_csv(output / 'variants.tsv', sep='\t')
    mask05 = variants[(variants['variant'] == '05_mask') & (variants['scope'] == 'all')].iloc[0]
    check(result.returncode == 0 and 'WARNING scope all: the Leiden k-grid means of the runs are over different k '
          '(k grid 3,5, 1 matched (3): 1 runs; k grid 3,5, 2 matched (3,5): 2 runs)' in result.stdout
          and mask05['kgrid_n_matched_min'] == 1,
          'runs whose k-grid means average other k are reported; variants.tsv gives the fewest matched k')
    check('are not comparable between variants (the k-means NMI / ARI columns are)' in result.stdout
          and 'kgrid_pairs_no_shared_k for the paired differences, kgrid_cross_pairs_no_shared_k for diff_to_base'
          in result.stdout,
          'k-grid warning: the k-means columns are comparable; the counts of the pairs left out are named')
    check(abs(mask05['NMI_kgrid_mean'] - 0.42) < 1e-9 and abs(mask05['NMI_kgrid_paired_diff'] - 0.03) < 1e-9
          and abs(mask05['NMI_kgrid_diff_to_base'] - 0.03) < 1e-9 and abs(mask05['ARI_kgrid_paired_diff'] - 0.03) < 1e-9
          and mask05['kgrid_shared_k'] == '2:3' and 'kgrid_shared_k' in result.stdout,
          'k grid: a run that matched fewer k is compared with the base over the k both matched (0.42 - 0.39 at k 3, '
          'not 0.42 - 0.40 of the means)')
    # No k in common: base replicate 2 matched k 5 only, 05_mask replicate 2 k 3 only
    write_scores(folder[4], {'all': (0.54, 0.34), 'psoriasis': (0.57, 0.37), 'eczema': (0.47, 0.27)},
                 k_grid={'all': (0.40, 0.20), 'psoriasis': (0.41, 0.21), 'eczema': (0.42, 0.22)}, matched=(5,))
    result = run_summary(artifact)
    variants = pd.read_csv(output / 'variants.tsv', sep='\t')
    mask05 = variants[(variants['variant'] == '05_mask') & (variants['scope'] == 'all')].iloc[0]
    mask03 = variants[(variants['variant'] == '03_mask') & (variants['scope'] == 'all')].iloc[0]
    check(result.returncode == 0 and mask05['NMI_kgrid_n_pairs'] == 0 and np.isnan(mask05['NMI_kgrid_paired_diff'])
          and np.isnan(mask05['NMI_kgrid_diff_to_base']) and mask05['kgrid_pairs_no_shared_k'] == 1
          and pd.isna(mask05['kgrid_shared_k']) and mask05['NMI_kgrid_n'] == 1,
          'k grid: two runs that matched no k in common are no pair (counted in kgrid_pairs_no_shared_k)')
    check(abs(mask03['NMI_kgrid_diff_to_base'] - (0.46 - 0.41)) < 1e-9 and mask03['kgrid_pairs_no_shared_k'] == 0
          and mask03['NMI_kgrid_n_pairs'] == 0 and mask03['kgrid_cross_pairs_no_shared_k'] == 0
          and mask05['kgrid_cross_pairs_no_shared_k'] == 1,
          'k grid: the unpaired difference over the pairs of a variant and a base run with a shared k, each over its '
          'shared k (kgrid_cross_pairs_no_shared_k counts the others)')
    write_scores(folder[4], {'all': (0.54, 0.34), 'psoriasis': (0.57, 0.37), 'eczema': (0.47, 0.27)},
                 k_grid={'all': (0.40, 0.20), 'psoriasis': (0.41, 0.21), 'eczema': (0.42, 0.22)})
    write_scores(folder[12], scores12, k_grid=grid12, checkpoint=current)
    write_scores(folder[9], three, data=mini_data, n_cells=98)
    result = run_summary(artifact)
    check(result.returncode == 0 and 'WARNING scope all: the runs were scored on different numbers of cells '
          '(98 cells: 1 runs (minicorpus); 100 cells: 6 runs (corpus, minicorpus))' in result.stdout,
          'a run scored on other cells than the others is reported')
    result = run_summary(artifact, '--eval_dataset_name', 'other_name')
    status = pd.read_csv(output / 'status.tsv', sep='\t')
    check(result.returncode == 0 and dict(zip(status['index'], status['state']))[9]
          == 'evaluated on an older checkpoint or other data',
          '--eval_dataset_name: mini-corpus scores of another evaluation dataset are not current')
    result = run_summary(artifact, '--categories', 'metatoken')
    check(result.returncode == 0 and '03_mask' not in result.stdout.split('Rows per category:')[0]
          and 'not trained: row 6 no_metatk_rep1' in result.stdout,
          '--categories filters the tables and lists the rows not trained of those categories')
    result = run_summary(artifact, '--clustering', 'leiden')
    check(result.returncode == 0 and pd.read_csv(output / 'runs.tsv', sep='\t')['run_id'].tolist()
          == ['08_mask_rep1_abcdef03'], '--clustering leiden reads only the leiden scores')


def test_summarize_shared_k(root: Path):
    """k-grid differences to the base when the runs of each replicate share a matched k but two runs of other
    replicates do not; a variant and replicate listed twice."""
    artifact = root / 'artifacts' / 'shared_k'
    artifact.mkdir(parents=True)
    rows = write_manifest(artifact, [('base', 'base', 'Base', 1, 'corpus'), ('base', 'base', 'Base', 2, 'corpus'),
                                     ('03_mask', 'masking_ratio', '0.3', 1, 'corpus'),
                                     ('03_mask', 'masking_ratio', '0.3', 2, 'corpus')])
    folder = {int(row['index']): Path(row['run_folder_path']) for row in rows}
    # write_scores: the scores at k 3 and 5 are the k-grid value minus and plus 0.01
    for index, grid, matched in ((1, 0.40, (3,)), (2, 0.42, (3, 5)), (3, 0.50, (3, 5)), (4, 0.46, (5,))):
        write_scores(folder[index], {'all': (0.5, 0.3)}, k_grid={'all': (grid, grid - 0.2)}, matched=matched)
    result = run_summary(artifact)
    check(result.returncode == 0, f'the summary runs ({result.stderr.strip()[-300:]})')
    variants = pd.read_csv(artifact / 'eval_xhs1022' / 'variants.tsv', sep='\t')
    mask = variants[variants['variant'] == '03_mask'].iloc[0]
    base = variants[variants['variant'] == 'base'].iloc[0]
    # Replicate 1 over k 3 (0.49 - 0.39), replicate 2 over k 5 (0.47 - 0.43); unpaired also 03_mask rep 1 with base
    # rep 2 over k 3 and 5 (0.08); 03_mask rep 2 (k 5) and base rep 1 (k 3) share no k
    check(mask['NMI_kgrid_n_pairs'] == 2 and abs(mask['NMI_kgrid_paired_diff'] - 0.07) < 1e-9
          and mask['kgrid_shared_k'] == '1:3|2:5' and mask['kgrid_pairs_no_shared_k'] == 0
          and abs(mask['NMI_kgrid_diff_to_base'] - (0.10 + 0.08 + 0.04) / 3) < 1e-9
          and mask['kgrid_cross_pairs_no_shared_k'] == 1,
          'k grid: the unpaired difference leaves out a pair of runs of other replicates without a shared k and '
          'counts it (kgrid_cross_pairs_no_shared_k), while every replicate is paired')
    check(base['kgrid_cross_pairs_no_shared_k'] == 0 and abs(base['NMI_kgrid_diff_to_base']) < 1e-12
          and abs(base['NMI_kgrid_paired_diff']) < 1e-12,
          'k grid: the base differs from itself by zero (pairs of its runs in both orders)')
    # The same runs scored with --clustering leiden: NMI / ARI are not k-means scores
    for index, grid, matched in ((1, 0.40, (3,)), (2, 0.42, (3, 5)), (3, 0.50, (3, 5)), (4, 0.46, (5,))):
        write_scores(folder[index], {'all': (0.5, 0.3)}, clustering='leiden', k_grid={'all': (grid, grid - 0.2)},
                     matched=matched)
    result = run_summary(artifact, '--clustering', 'leiden')
    check(result.returncode == 0
          and 'WARNING scope all: the Leiden k-grid means of the runs are over different k' in result.stdout
          and 'k-means NMI / ARI' not in result.stdout,
          'k-grid warning with --clustering leiden: the NMI / ARI columns are not called k-means columns')
    duplicated = root / 'artifacts' / 'duplicated'
    duplicated.mkdir(parents=True)
    rows = write_manifest(duplicated, [('base', 'base', 'Base', 1, 'corpus'),
                                       ('03_mask', 'masking_ratio', '0.3', 1, 'corpus'),
                                       ('03_mask', 'masking_ratio', '0.3', 1, 'corpus')])
    for row in rows:
        write_scores(Path(row['run_folder_path']), {'all': (0.5, 0.3)}, k_grid={'all': (0.4, 0.2)})
    result = run_summary(duplicated)
    check(result.returncode != 0 and 'more than one evaluated run per variant, scope and replicate' in result.stderr
          and '03_mask_rep1_abcdef02' in result.stderr and '03_mask_rep1_abcdef03' in result.stderr
          and not (duplicated / 'eval_xhs1022' / 'variants.tsv').exists(),
          'a variant and replicate listed twice is refused (as by the figures), before any table is written')


def test_summarize_file_statistics(root: Path):
    """per_file_statistics of runs.tsv and the note under the tables: a mini-corpus run normalized with Seurat v3 or
    Pearson residuals is flagged only while the ablation_provenance.json of its training dataset (params.yaml
    data.tokenized_data_folder_path) has no file_statistics entry; corpus runs never."""
    root = root / 'summarize_file_statistics'
    artifact = root / 'artifacts' / 'campaign'
    artifact.mkdir(parents=True)
    rows = write_manifest(artifact, [
        ('base', 'base', 'Base', 1, 'corpus'),                                                      # 1
        ('05_mask', 'masking_ratio', '0.5', 1, 'corpus'),                                           # 2 Pearson key
        ('seurat', 'normalization_full', 'Seurat v3', 1, 'minicorpus'),                             # 3 file statistics
        ('seurat', 'normalization_full', 'Seurat v3', 2, 'minicorpus'),                             # 4 file statistics
        ('pearson_residuals', 'normalization_full', 'Pearson Residuals', 1, 'minicorpus'),          # 5 no entry
        ('no_norm_pearson_residuals_rank', 'normalization_unnormalized_counts', 'Pearson Residuals', 1,
         'minicorpus'),                                                                             # 6 empty entry
        ('seurat_no_norm_rank', 'normalization_unnormalized_ranks', 'Seurat v3', 1, 'minicorpus'),  # 7 no provenance
        ('mean', 'normalization_full', 'Mean', 1, 'minicorpus')])                                   # 8 mean norm
    folder = {int(row['index']): Path(row['run_folder_path']) for row in rows}
    gold = root / 'DATASETS' / 'gold' / 'cell-graph-tokenizer'
    corpus = gold / 'hst_corpus_110m' / 'hst_corpus_110m_x.dataset'
    entry = {'folder': str(root / 'DATASETS' / 'statistics' / MINI), 'record_sha256': 'a' * 64}
    provenance = {'code_version': 'terra 3a620d7', 'norm_factor_md5': 'nf'}

    def trained(name):
        return gold / MINI / f'{MINI}_{name}.dataset'

    def write_provenance(dataset, content):
        dataset.mkdir(parents=True, exist_ok=True)
        path = dataset / 'ablation_provenance.json'
        path.write_text(content if isinstance(content, str) else json.dumps(content))
        return path

    write_provenance(corpus, provenance)  # no file_statistics: never read for corpus runs
    write_provenance(trained('seurat'), dict(provenance, file_statistics=entry))
    pearson = write_provenance(trained('pearson_residuals'), provenance)
    write_provenance(trained('no_norm_pearson_residuals_rank'), dict(provenance, file_statistics={}))
    write_provenance(trained('mean'), provenance)
    norms = {2: {'count_count_norm_method': 'analytic_pearson_residuals'},
             3: {'rank_gene_norm_method': 'seurat_v3', 'count_gene_norm_method': 'seurat_v3'},
             5: {'rank_count_norm_method': 'analytic_pearson_residuals',
                 'count_count_norm_method': 'analytic_pearson_residuals'},
             6: {'rank_count_norm_method': 'analytic_pearson_residuals'}, 7: {'count_gene_norm_method': 'seurat_v3'},
             8: {'rank_gene_norm_method': 'mean'}}
    norms[4] = norms[3]
    three = {'all': (0.30, 0.10), 'psoriasis': (0.31, 0.11), 'eczema': (0.29, 0.09)}
    for index, row in enumerate(rows, start=1):
        if row['source'] == 'corpus':
            write_params(folder[index], corpus, **norms.get(index, {}))
            write_scores(folder[index], three)
        else:
            write_params(folder[index], trained(row['variant']), **norms[index])
            write_scores(folder[index], three, data={'tokenized_data_folder_path':
                                                     str(gold / EVAL / f"{EVAL}_{row['variant']}.dataset")})

    def summary(*extra):
        """The flag of every run, the note line under the tables ('' without one), the result."""
        result = run_summary(artifact, *extra)
        if result.returncode != 0:
            return None, '', result
        runs = pd.read_csv(artifact / 'eval_xhs1022' / 'runs.tsv', sep='\t')
        tables = result.stdout.partition('Rows per category:')[0]
        note = next((line for line in tables.splitlines() if line.startswith('per-file statistics')), '')
        return runs.groupby('index')['per_file_statistics'].first().to_dict(), note, result

    flags, note, result = summary()
    check(result.returncode == 0 and flags == {1: False, 2: False, 3: False, 4: False, 5: True, 6: True, 7: True,
                                               8: False},
          'per_file_statistics: a Seurat / Pearson mini-corpus run is flagged when its training dataset has no '
          'file_statistics (none, empty, no provenance file), not with one; corpus and mean runs never '
          f'({flags or result.stderr.strip()[-300:]})')
    status = pd.read_csv(artifact / 'eval_xhs1022' / 'status.tsv', sep='\t')
    check(set(status['state']) == {'evaluated'} and len(status) == 8, 'the flag does not change the state of a row')
    check(note == f'{PER_FILE_NOTE}: pearson_residuals, no_norm_pearson_residuals_rank, seurat_no_norm_rank',
          f'the note names exactly the flagged variants, not those trained with file statistics ({note!r})')
    _, note, result = summary('--categories', 'normalization_full')
    check(result.returncode == 0 and note == f'{PER_FILE_NOTE}: pearson_residuals',
          '--categories: the note names the flagged variants of the selected categories')
    pearson.write_text('{"code_version": ')
    _, _, result = summary()
    check(result.returncode != 0 and 'ERROR' in result.stderr and str(pearson) in result.stderr,
          'a training provenance that is not readable JSON stops the summary, naming the file')
    pearson.write_text('[]')
    _, _, result = summary()
    check(result.returncode != 0 and f'{pearson} holds no JSON object' in result.stderr,
          'a training provenance that holds no JSON object stops the summary, naming the file')
    # The datasets are tokenized again with the statistics of the full source files
    write_provenance(trained('pearson_residuals'), dict(provenance, file_statistics=entry))
    write_provenance(trained('no_norm_pearson_residuals_rank'), dict(provenance, file_statistics=None))
    write_provenance(trained('seurat_no_norm_rank'), dict(provenance, file_statistics=entry))
    flags, note, result = summary()
    check(result.returncode == 0 and [index for index, flag in flags.items() if flag] == [6]
          and note == f'{PER_FILE_NOTE}: no_norm_pearson_residuals_rank',
          'a file_statistics entry of null still flags the run; the others are no longer flagged')
    write_provenance(trained('no_norm_pearson_residuals_rank'), dict(provenance, file_statistics=entry))
    flags, note, result = summary()
    check(result.returncode == 0 and not any(flags.values()) and 'per-file statistics' not in result.stdout,
          'every Seurat / Pearson training dataset with file statistics: no run flagged, no note')


class _Logger:
    def __init__(self):
        self.messages = []

    def info(self, message):
        self.messages.append(message)

    warning = info


NORM_KEYS = ('rank_cell_norm_method', 'rank_gene_norm_method', 'rank_count_norm_method', 'count_cell_norm_method',
             'count_gene_norm_method', 'count_count_norm_method')


def tokenization_case(root: Path):
    """A data config of a run and a tokenizer record of its evaluation dataset that matches it."""
    dataset = root / 'gold' / 'cell-graph-tokenizer' / 'xhs1022_heldout36' / 'xhs1022_heldout36_x.dataset'
    dataset.mkdir(parents=True)
    factors = root / 'norm_factors.csv'
    factors.write_text('gene_id,mean,tie_break_mean\nENSG1,1.0,2.0\n')
    norms = dict(zip(NORM_KEYS, ['None', 'mean', 'None', 'None', 'None', 'shifted_log']))
    config = {'tokenizer_type': 'cell_graph', **norms, 'norm_factor_file_path': str(factors),
              'pf_targets_file_path': None, 'stable_rank_ties': True, 'rank_tie_break_norm_factor': 'tie_break_mean',
              'model_input_size': 2816, 'n_neighs': 10, 'seq_len_cell': 256, 'tokenized_seq_len_cell': 256,
              'n_segments': 11, 'seq_len_neighborhood': 2560, 'truncate_neighbors': False,
              'tokenized_data_folder_path': str(dataset)}
    record = {'tokenizer': 'CellGraphTokenizer', 'terra_version': 'x', 'model_input_size': 2816, 'n_neighs': 10,
              'include_zero_expr_genes': False, 'include_special_tokens': True, 'special_tokens': None, **norms,
              'stable_rank_ties': True, 'rank_tie_break_norm_factor': 'tie_break_mean',
              'zero_expr_from_raw_counts': False, 'gcrd_basis_target_read_depth': 151.1754621380761,
              'gcrd_target_read_depth_per_gene': 0.04705053555567159, 'seurat_loess_span': 0.3,
              'eliminate_stored_zeros': True, 'pad_empty_neighbors': False, 'aggregate_own_neighbors': False,
              'pf_targets_file_path': None, 'pf_targets_sha256': None, 'uses_pf_targets': False,
              'norm_factor_file_path': str(factors),
              'norm_factor_sha256': hashlib.sha256(factors.read_bytes()).hexdigest(), 'uses_norm_factors': True,
              'token_dictionary_sha256': None}
    (dataset / eval_utils.TOKENIZER_PARAMS_FILE).write_text(json.dumps(record))
    return config, record, dataset


def test_check_eval_tokenization(root: Path):
    root = root / 'eval_tokenization'
    config, record, dataset = tokenization_case(root)
    trained = root / 'gold' / 'cell-graph-tokenizer' / MINI / f'{MINI}_x.dataset'
    trained.mkdir(parents=True)
    trained_record_file = trained / eval_utils.TOKENIZER_PARAMS_FILE
    logger = _Logger()
    seen = {}

    def reconcile_stub(data_config):
        seen['config'] = data_config
        data_config['added_by_reconcile'] = True

    def read_stub(path):
        return eval_utils._read_json(Path(path) / eval_utils.TOKENIZER_PARAMS_FILE)

    def checked(data_config, trained_path=None, reconcile=reconcile_stub):
        return eval_utils.check_eval_tokenization(data_config, logger, trained_path, read_record=read_stub,
                                                  reconcile=reconcile)

    original = copy.deepcopy(config)
    returned = checked(config)
    check(returned == record and seen['config'] is not config and seen['config']['added_by_reconcile']
          and config == original and any('tokenized as the run' in message for message in logger.messages),
          "check_eval_tokenization: TERRA's check gets a copy of the run's data config; the config is unchanged")
    check(any("training data 'None' have no tokenizer record" in message for message in logger.messages),
          "without the training data's record only the run's data config is compared (with a warning)")
    without = dict(config, tokenized_data_folder_path=str(root / 'no_record.dataset'))
    text = error_text(lambda: checked(without, str(trained)))
    check('has no tokenizer record' in text and str(root / 'no_record.dataset') in text and str(trained) in text,
          'a dataset without a tokenizer record is refused (both datasets named)')

    def mismatch_stub(data_config):
        raise ValueError('rank_tie_break_norm_factor: config None, dataset tie_break_mean')

    text = error_text(lambda: checked(config, str(trained), reconcile=mismatch_stub))
    check('rank_tie_break_norm_factor: config None' in text and str(dataset) in text and str(trained) in text,
          "TERRA's mismatch error reaches the caller, with both datasets named")
    # The training dataset's record: equal apart from file paths and the TERRA version
    trained_record = dict(record, terra_version='y', norm_factor_file_path='/elsewhere/norm_factors.csv')
    trained_record_file.write_text(json.dumps(trained_record))
    logger.messages.clear()
    checked(config, str(trained))
    check(any("and the training data's record" in message for message in logger.messages),
          "records that differ only in file paths and terra_version are accepted")
    for key, value in [('token_dictionary_sha256', 'other'), ('model_input_size', 1408),
                       ('tokenizer', 'CellNeighborhoodTokenizer'), ('n_neighs', 5)]:
        trained_record_file.write_text(json.dumps(dict(trained_record, **{key: value})))
        text = error_text(lambda: checked(config, str(trained)))
        check(f"differ in ['{key}']" in text and str(dataset) in text and str(trained) in text,
              f"a training dataset whose record has another {key} is refused (both datasets named)")
    trained_record_file.write_text(json.dumps(dict(trained_record, storage_format='compact')))
    text = error_text(lambda: checked(config, str(trained)))
    check("differ in ['storage_format']" in text and "evaluation '<absent>', training 'compact'" in text,
          'a key that only one record has is a difference')
    differences = eval_utils.tokenizer_record_differences
    check(differences({'a': 1, 'x_file_path': 'p', 'terra_version': '1'},
                      {'a': 1, 'x_file_path': 'q', 'terra_version': '2'}) == {}
          and differences({'a': 1}, {'a': 2, 'b': None}) == {'a': (1, 2), 'b': ('<absent>', None)},
          'tokenizer_record_differences: every key but file paths and terra_version')
    # The statistics of other files (TERRA's file_statistics_folder_path): each dataset has its own folder and record,
    # so only whether a record has them is compared
    statistics = {'file_statistics_folder_path': '/DATA/silver/mini_file_statistics',
                  'file_statistics_record_sha256': 'a' * 64}
    eval_statistics = {'file_statistics_folder_path': '/DATA/silver/xhs1022_heldout36_file_statistics',
                       'file_statistics_record_sha256': 'b' * 64}
    check(differences({'a': 1, **eval_statistics}, {'a': 1, **statistics}) == {}
          and differences({'a': 1}, {'a': 1, **statistics}) == {
              'file_statistics_folder_path': ('<absent>', '<present>'),
              'file_statistics_record_sha256': ('<absent>', '<present>')}
          and differences({'a': 2, **statistics}, {'a': 1}) == {
              'a': (2, 1), 'file_statistics_folder_path': ('<present>', '<absent>'),
              'file_statistics_record_sha256': ('<present>', '<absent>')},
          'tokenizer_record_differences: the file statistics folder and record are compared by presence only')
    (dataset / eval_utils.TOKENIZER_PARAMS_FILE).write_text(json.dumps(dict(record, **eval_statistics)))
    trained_record_file.write_text(json.dumps(dict(trained_record, **statistics)))
    logger.messages.clear()
    returned = checked(config, str(trained))
    check(returned == dict(record, **eval_statistics) and any("and the training data's record" in message
                                                              for message in logger.messages),
          'an evaluation dataset and a training dataset with file statistics of their own folders are accepted')
    trained_record_file.write_text(json.dumps(trained_record))
    text = error_text(lambda: checked(config, str(trained)))
    check("differ in ['file_statistics_folder_path', 'file_statistics_record_sha256']" in text
          and str(dataset) in text and str(trained) in text,
          'an evaluation dataset with file statistics is refused for a training dataset without them')
    (dataset / eval_utils.TOKENIZER_PARAMS_FILE).write_text(json.dumps(record))
    trained_record_file.write_text(json.dumps(dict(trained_record, **statistics)))
    check("differ in ['file_statistics_folder_path', 'file_statistics_record_sha256']"
          in error_text(lambda: checked(config, str(trained))),
          'an evaluation dataset without file statistics is refused for a training dataset with them')
    trained_record_file.write_text(json.dumps(trained_record))
    try:
        from terra.tokenizers import params as terra_params  # noqa: F401
    except Exception as error:  # TERRA (or one of its imports) is not installed here
        print(f"SKIP the check against TERRA's reconcile_tokenizer_params ({type(error).__name__}: {error})")
        return
    returned = eval_utils.check_eval_tokenization(config, logger)
    check(returned['rank_tie_break_norm_factor'] == 'tie_break_mean' and config == original,
          "TERRA's reconcile_tokenizer_params accepts a dataset tokenized as the run's data (config unchanged)")
    returned = eval_utils.check_eval_tokenization(config, logger, str(trained))
    check(returned == record and config == original,
          "TERRA: the training dataset's record agrees (another factor path with the same contents)")
    for key, value, text in [('rank_tie_break_norm_factor', None, 'rank_tie_break_norm_factor'),
                             ('rank_gene_norm_method', 'None', 'rank_gene_norm_method'),
                             ('n_segments', 12, 'n_segments')]:
        check(raises(lambda: eval_utils.check_eval_tokenization(dict(config, **{key: value}), logger, str(trained)),
                     ValueError, text), f"TERRA refuses another {key} than the dataset's")
    other_factors = root / 'other_norm_factors.csv'
    other_factors.write_text('gene_id,mean,tie_break_mean\nENSG1,1.5,2.0\n')
    check(raises(lambda: eval_utils.check_eval_tokenization(dict(config, norm_factor_file_path=str(other_factors)),
                                                            logger), ValueError, 'norm_factor_file_path'),
          "TERRA refuses a dataset tokenized with other norm factors than the run's")
    trained_record_file.write_text(json.dumps(dict(trained_record, token_dictionary_sha256='other')))
    check(raises(lambda: eval_utils.check_eval_tokenization(config, logger, str(trained)), ValueError,
                 "differ in ['token_dictionary_sha256']"),
          'TERRA: a dataset tokenized with another token dictionary than the training data is refused')
    (dataset / eval_utils.TOKENIZER_PARAMS_FILE).write_text(json.dumps(dict(record, **eval_statistics)))
    trained_record_file.write_text(json.dumps(dict(trained_record, **statistics)))
    returned = eval_utils.check_eval_tokenization(config, logger, str(trained))
    check(returned == dict(record, **eval_statistics) and config == original,
          "TERRA: reconcile_tokenizer_params accepts records with the statistics of other files; with the training "
          "dataset's, of another folder, the records agree (config unchanged)")
    (dataset / eval_utils.TOKENIZER_PARAMS_FILE).write_text(json.dumps(record))
    trained_record_file.write_text(json.dumps(trained_record))


def write_h5ad(path: Path, section: str, n: int = 3):
    obs = pd.DataFrame({'cell_id': [f'{section}_{i}' for i in range(n)]}, index=[f'{section}_{i}' for i in range(n)])
    ad.AnnData(X=np.zeros((n, 2), dtype=np.float32), obs=obs).write_h5ad(path)


def test_eval_helpers(root: Path):
    root = root / 'eval_helpers'
    other = eval_utils.evaluates_other_tokenized_data
    check(not other('', '/D/t', '/D/t') and not other(None, '/D/x', '/D/t'),
          'without --overwrite_tokenized_data_folder_path: the training data (also after an --aws_run rewrite)')
    check(other('/D/e', '/D/e', '/D/t') and other('/D/e/', '/D/e', '/D/t') and other('/D/e', '/D/e', None),
          'an override in use that is not the training path is other data (trailing / ignored; unknown training)')
    check(not other('/D/t/', '/D/t/', '/D/t') and not other('/D/e', '/D/t', '/D/t'),
          'an override equal to the training path, or not applied (--no-aws_run), is the training data')

    # The metadata folder, walked as TERRA's collect_adata_from_folder walks it
    silver = root / 'silver'
    links = silver / EVAL
    links.mkdir(parents=True)
    files = root / 'files'
    files.mkdir()
    for section in ('1022_batch0', '1022_batch22'):
        write_h5ad(files / f'{section}.h5ad', section)
        os.symlink(files / f'{section}.h5ad', links / f'{section}.h5ad')
    mini = silver / MINI
    mini.mkdir()
    write_h5ad(mini / '1022_batch20.h5ad', '1022_batch20')
    corpus = silver / 'hst_corpus_110m'
    corpus.mkdir()
    for name, section in (('xhs1022-1-55b_1p', '1022_batch1'), ('xhs49-55b', '49_batch0')):
        (root / 'datasets' / name).mkdir(parents=True)
        write_h5ad(root / 'datasets' / name / 'part_1.h5ad', section)
        os.symlink(root / 'datasets' / name, corpus / name)
    found = eval_utils.raw_data_h5ad
    check(found(links, ['1022']) == str(links / '1022_batch0.h5ad'), 'the links folder of the evaluation set is read')
    check(found(f'{links}/', ['1022']) is None,
          "a trailing '/' hides the folder's own files, as from TERRA (test_model_checkpoint.py strips it)")
    check(found(mini, ['1022']) is None, "a mini-corpus run's own metadata folder holds no file of xhs1022 for TERRA")
    check(found(corpus, ['1022']) == str(corpus / 'xhs1022-1-55b_1p' / 'part_1.h5ad')
          and found(corpus, ['59']) is None, 'linked dataset folders are followed and chosen by their name')
    check(found(root / 'missing', ['1022']) is None and found('', ['1022']) is None, 'no folder: no file')
    text = error_text(lambda: eval_utils.check_raw_data_folder(mini, ['1022']))
    check(f"'{mini}'" in text and 'holds no .h5ad file' in text, 'check_raw_data_folder names the folder it refuses')
    try:
        from terra.utils.embedding import collect_adata_from_folder
    except Exception as error:  # TERRA (or one of its imports) is not installed here
        print(f"SKIP the check against TERRA's collect_adata_from_folder ({type(error).__name__}: {error})")
    else:
        agree = []
        for folder, ids in [(links, ['1022']), (f'{links}/', ['1022']), (mini, ['1022']), (corpus, ['1022']),
                            (corpus, ['59']), (corpus, ['49'])]:
            try:
                n_cells = collect_adata_from_folder(str(folder), dataset_ids=ids, obs_cols=[]).n_obs
            except ValueError:  # 'No objects to concatenate'
                n_cells = 0
            agree.append((n_cells > 0) == (found(folder, ids) is not None))
        check(all(agree), f"raw_data_h5ad finds a file exactly where TERRA's collect_adata_from_folder reads cells "
                          f'({agree})')

    # The checkpoint a link resolves to
    run = root / 'run'
    run.mkdir()
    (run / 'terra-latest.pth.tar').write_bytes(b'12345')
    os.symlink('terra-latest.pth.tar', run / 'terra-ep299.pth.tar')
    identity = eval_utils.checkpoint_identity(run / 'terra-ep299.pth.tar')
    stat = os.stat(run / 'terra-latest.pth.tar')
    check(identity == {'path': os.path.realpath(run / 'terra-latest.pth.tar'), 'bytes': 5,
                       'mtime': datetime.fromtimestamp(stat.st_mtime).isoformat(timespec='seconds'),
                       'mtime_epoch': int(stat.st_mtime)}
          and eval_utils.checkpoint_identity(run / 'missing.pth.tar') is None,
          'checkpoint_identity: the file a link resolves to, its size and mtime (local and epoch); None without it')
    same = eval_utils.same_checkpoint
    legacy = {key: value for key, value in identity.items() if key != 'mtime_epoch'}
    check(same(identity, dict(identity, path='/elsewhere')) and not same(identity, dict(identity, bytes=6))
          and not same(identity, dict(identity, mtime_epoch=identity['mtime_epoch'] + 3600))
          and not same(identity, None) and not same(identity, {}),
          'same_checkpoint compares size and mtime, not the path')
    check(same(identity, dict(identity, mtime='2000-01-01T00:00:00')) and same(legacy, identity)
          and not same(legacy, dict(identity, mtime='2000-01-01T00:00:00')),
          'same_checkpoint: seconds since the epoch decide when both records have them (another time zone gives '
          'another local time); records without them compare the local time')

    # The inputs of a cached inference result
    inputs = eval_utils.cache_inputs('/D/e.dataset', identity)
    problem = eval_utils.cached_inputs_problem
    check(problem({}, '/D/e.dataset', identity) is None,
          'a cached result without recorded inputs is reused (as before)')
    check(problem(inputs, '/D/e.dataset/', identity) is None and problem(inputs, '/D/e.dataset', None) is None,
          'the same tokenized dataset and checkpoint (or no checkpoint to compare): reused')
    check("'/D/t.dataset'" in (problem(inputs, '/D/t.dataset', identity) or '')
          and 'checkpoint of 5 bytes' in (problem(inputs, '/D/e.dataset', dict(identity, bytes=7)) or ''),
          'another tokenized dataset or checkpoint: recomputed (with the reason)')
    cached = ad.AnnData(X=np.zeros((2, 1), dtype=np.float32))
    cached.uns.update(inputs)
    cached.write_h5ad(root / 'cache.h5ad')
    loaded = ad.read_h5ad(root / 'cache.h5ad')
    check(problem(loaded.uns, '/D/e.dataset', identity) is None
          and problem(loaded.uns, '/D/t.dataset', identity) is not None
          and problem(loaded.uns, '/D/e.dataset', dict(identity, mtime='2000-01-01T00:00:00',
                                                         mtime_epoch=946684800)) is not None,
          'the recorded inputs survive the h5ad cache')


# Variables of test_model_checkpoint_epochs.lsf the stand-in bsub records
JOB_VARIABLES = ('COHORT_NAME', 'LOAD_TIMESTAMP', 'WRITE_TAG', 'EPOCHS', 'DATASET_FLAGS', 'EVAL_FILES', 'CLUSTERING',
                 'TERRA_SRC', 'TOKENIZED_DATA', 'RAW_DATA', 'ARTIFACTS_FOLDER', 'TERRA_REF', 'TRAINING_GENES',
                 'EVAL_FILES_FOLDER', 'KMEANS_THREADS', 'LEIDEN_MAX_ITERATIONS', 'LEIDEN_K_GRID_JOBS', 'EXTRA_FLAGS')


def fake_lsf(root: Path) -> dict:
    """Stand-ins for bsub (numbers the jobs from 123; records its arguments, folder, job number, job settings
    (<unset> for a variable not in its environment) and script; queues the job for bjobs) and bjobs (prints the queued
    jobs; FAKE_BJOBS_FAIL makes it fail)."""
    bin_folder = root / 'bin'
    bin_folder.mkdir(parents=True)
    (bin_folder / 'bsub').write_text(
        '#!/bin/bash\n'
        'n=$(( $(cat "$FAKE_LSF_COUNTER" 2>/dev/null || echo 122) + 1 )); echo "$n" > "$FAKE_LSF_COUNTER"\n'
        '{ echo "ARGS=$*"; echo "PWD=$(pwd)"; echo "JOB=$n"; '
        'for v in ' + ' '.join(JOB_VARIABLES) + '; do '
        'if [ -n "${!v+x}" ]; then echo "$v=${!v}"; else echo "$v=<unset>"; fi; done; '
        'echo "STDIN=$(head -1)"; echo "--"; } >> "$FAKE_LSF_LOG"\n'
        'echo "$2 PEND" >> "$FAKE_BJOBS"\n'
        'echo "Job <$n> is submitted to queue <inference>."\n')
    (bin_folder / 'bjobs').write_text(
        '#!/bin/bash\n'
        'if [ -n "$FAKE_BJOBS_FAIL" ]; then echo "LSF is down" >&2; exit 1; fi\n'
        'if [ -s "$FAKE_BJOBS" ]; then cat "$FAKE_BJOBS"; else echo "No unfinished job found" >&2; exit 255; fi\n')
    for name in ('bsub', 'bjobs'):
        (bin_folder / name).chmod(0o755)
    return {**os.environ, 'PATH': f"{bin_folder}:{os.environ['PATH']}", 'FAKE_LSF_LOG': str(root / 'lsf.log'),
            'FAKE_BJOBS': str(root / 'bjobs.txt'), 'FAKE_LSF_COUNTER': str(root / 'job_counter')}


def submitted_jobs(root: Path) -> list[dict]:
    log = root / 'lsf.log'
    if not log.is_file():
        return []
    jobs = []
    for block in log.read_text().split('--\n'):
        if block.strip():
            jobs.append(dict(line.split('=', 1) for line in block.strip().splitlines()))
    return jobs


def write_run(folder: Path, tokenized: Path, trained=True, epochs=300):
    write_params(folder, tokenized, epochs=epochs)
    if trained:
        (folder / 'training_complete').write_text('trained\n')
        (folder / 'terra-latest.pth.tar').write_bytes(b'checkpoint')


def write_dataset(path: Path, provenance: dict, record=True):
    path.mkdir(parents=True)
    (path / 'ablation_provenance.json').write_text(json.dumps(provenance))
    if record:
        (path / 'terra_tokenizer_params.json').write_text('{}')


def build_campaign(root: Path, specs) -> SimpleNamespace:
    """A campaign for the driver: stand-ins for bsub and bjobs; the corpus; the mini-corpus tokenizations mean (its
    evaluation dataset is complete), seurat (not tokenized for xhs1022 yet) and pf (tokenized with other norm factors);
    the silver links of the 36 sections (100 cells each in their record); the manifest of `specs` (variant, category,
    label, replicate, source); a TERRA export."""
    env = fake_lsf(root)
    data = root / 'DATASETS'
    gold = data / 'gold' / 'cell-graph-tokenizer'
    provenance = {'code_version': 'terra 3a620d7', 'token_dictionary_md5': 'td', 'norm_factor_md5': 'nf',
                  'gcrd_constants': [151.1754621380761, 0.04705053555567159]}
    tokenized, eval_paths = {}, {}
    for name, norm in [('mean', 'None_mean_None_None_None_shifted_log'),
                       ('seurat', 'None_None_seurat_v3_None_None_log1p'), ('pf', 'None_None_pflog1ppf_x')]:
        tokenized[name] = gold / MINI / f'{MINI}_32_{norm}_knn_10_2816_tiesbytie_break_mean.dataset'
        eval_paths[name] = gold / EVAL / f'{EVAL}_32_{norm}_knn_10_2816_tiesbytie_break_mean.dataset'
        write_dataset(tokenized[name], {**provenance, 'tokenization': {'norm': norm},
                                        'silver_file_md5s': {'part_1.h5ad': 'x'}})
    write_dataset(eval_paths['mean'], {**provenance, 'tokenization': {'norm': 'None_mean_None_None_None_shifted_log'},
                                       'silver_file_md5s': {f'{section}.h5ad': 'y' for section in SECTIONS}})
    write_dataset(eval_paths['pf'], {**provenance, 'norm_factor_md5': 'other', 'tokenization': {'norm':
                                     'None_None_pflog1ppf_x'},
                                     'silver_file_md5s': {f'{section}.h5ad': 'y' for section in SECTIONS}})
    silver = data / 'silver' / EVAL
    silver.mkdir(parents=True)
    (silver / 'xhs1022_eval_silver.json').write_text(json.dumps({'sections': {section: {'n_cells': 100}
                                                                              for section in SECTIONS}}))
    artifacts = root / 'artifacts'
    artifact = artifacts / 'campaign'
    artifact.mkdir(parents=True)
    rows = write_manifest(artifact, specs)
    terra_src = root / 'terra_src'
    (terra_src / 'terra').mkdir(parents=True)
    (terra_src / 'terra' / '__init__.py').write_text('')
    (root / 'bjobs.txt').write_text('')
    return SimpleNamespace(root=root, env=env, corpus=gold / 'hst_corpus_110m' / 'hst_corpus_110m_32_None_x.dataset',
                           tokenized=tokenized, eval_paths=eval_paths, silver=silver, artifacts=artifacts,
                           artifact=artifact, rows=rows, terra_src=terra_src,
                           folder={int(row['index']): Path(row['run_folder_path']) for row in rows},
                           run_id={int(row['index']): row['run_id'] for row in rows})


def run_driver(campaign, *extra, environment=None, cwd=None, terra_src=None, artifacts_root=None):
    """The driver on the campaign (terra_src '' leaves --terra_src out)."""
    command = [sys.executable, str(HERE / SUBMIT_SCRIPT), '--artifact_folder_path', str(campaign.artifact),
               '--artifacts_root', str(campaign.artifacts if artifacts_root is None else artifacts_root)]
    terra_src = str(campaign.terra_src) if terra_src is None else terra_src
    if terra_src:
        command += ['--terra_src', terra_src]
    return subprocess.run(command + list(extra), capture_output=True, text=True, env=environment or campaign.env,
                          cwd=cwd)


def row_texts(output: str) -> dict:
    """Row number -> the state text of the row's line in the driver's output."""
    found = {}
    for line in output.splitlines():
        parts = line.split()
        if parts and parts[0].isdigit() and len(parts) >= 5:
            found[int(parts[0])] = ' '.join(parts[4:])
    return found


def row_states(output: str) -> dict:
    return {index: text.split(':')[0] for index, text in row_texts(output).items()}


def log_file(run_id: str, job: str, suffix: str = 'err') -> str:
    return os.path.normpath(HERE / f'../../logs/inference/test_model_checkpoint/xhs1022_{run_id}_{job}.{suffix}')


def test_submit(root: Path):
    c = build_campaign(root / 'submit', [
        ('base', 'base', 'Base', 1, 'corpus'),                        # 1 to submit
        ('base', 'base', 'Base', 2, 'corpus'),                        # 2 scored (a record without checkpoint)
        ('03_mask', 'masking_ratio', '0.3', 1, 'corpus'),             # 3 queued (RUN)
        ('03_mask', 'masking_ratio', '0.3', 2, 'corpus'),             # 4 not trained
        ('mean', 'normalization_full', 'Mean', 1, 'minicorpus'),      # 5 to submit
        ('seurat', 'normalization_full', 'Seurat', 1, 'minicorpus'),  # 6 no evaluation data
        ('pf', 'normalization_full', 'PF', 1, 'minicorpus'),          # 7 other norm factors
        ('05_mask', 'masking_ratio', '0.5', 1, 'corpus'),             # 8 UNKWN
        ('05_mask', 'masking_ratio', '0.5', 2, 'corpus'),             # 9 PROV
        ('06_mask', 'masking_ratio', '0.6', 1, 'corpus'),             # 10 ZOMBI
        ('06_mask', 'masking_ratio', '0.6', 2, 'corpus'),             # 11 scored with an older checkpoint
        ('07_mask', 'masking_ratio', '0.7', 1, 'corpus'),             # 12 scored with the last checkpoint
        ('07_mask', 'masking_ratio', '0.7', 2, 'corpus'),             # 13 the legacy file name only
        ('mean', 'normalization_full', 'Mean', 2, 'minicorpus'),      # 14 scored on other data
        ('mean', 'normalization_full', 'Mean', 3, 'minicorpus')])     # 15 scored on its evaluation data
    source_data = {5: c.tokenized['mean'], 6: c.tokenized['seurat'], 7: c.tokenized['pf'], 14: c.tokenized['mean'],
                   15: c.tokenized['mean']}
    for index in c.folder:
        write_run(c.folder[index], source_data.get(index, c.corpus), trained=index != 4)
    past = time.time() - 3600
    last = {index: eval_utils.checkpoint_identity(c.folder[index] / 'terra-latest.pth.tar') for index in (11, 12, 15)}
    write_scores(c.folder[2], {'all': (0.5, 0.3)}, mtime=past)
    write_scores(c.folder[11], {'all': (0.5, 0.3)}, checkpoint=dict(last[11], bytes=3), mtime=past)
    write_scores(c.folder[12], {'all': (0.5, 0.3)}, checkpoint=last[12], mtime=past)
    write_scores(c.folder[13], {'all': (0.5, 0.3)}, legacy=True, mtime=past)
    write_scores(c.folder[14], {'all': (0.5, 0.3)}, data={'tokenized_data_folder_path': str(c.eval_paths['pf'])},
                 mtime=past)
    write_scores(c.folder[15], {'all': (0.5, 0.3)}, checkpoint=last[15],
                 data={'tokenized_data_folder_path': str(c.eval_paths['mean'])}, mtime=past)
    still_queued = (f'xhs1022_{c.run_id[3]}[1] RUN\nxhs1022_other[1] DONE\nxhs1022_{c.run_id[8]}[1] UNKWN\n'
                    f'xhs1022_{c.run_id[9]}[1] PROV\nxhs1022_{c.run_id[10]}[1] ZOMBI\n')
    (c.root / 'bjobs.txt').write_text(still_queued)
    result = run_driver(c, '--dry_run')
    states = row_states(result.stdout)
    check(result.returncode == 0 and states == {
        1: 'to submit', 2: 'evaluated', 3: 'queued or running', 4: 'not trained', 5: 'to submit',
        6: 'waiting for evaluation data', 7: 'waiting for evaluation data', 8: 'queued or running',
        9: 'queued or running', 10: 'queued or running', 11: 'stale scores', 12: 'evaluated',
        13: 'evaluated without k-grid (legacy file name)', 14: 'stale scores', 15: 'evaluated'},
        f'submit --dry_run: the state of every row ({result.stderr.strip()[-300:]})')
    check(all(states[index] == 'queued or running' for index in (8, 9, 10)),
          'jobs in UNKWN, PROV or ZOMBI count as queued (as submit_corpus_ablation_array.sh)')
    texts = row_texts(result.stdout)
    check(f"scored with a checkpoint of 3 bytes from {last[11]['mtime']}" in texts[11]
          and f"scored on the tokenized data {c.eval_paths['pf']}, not on {c.eval_paths['mean']}" in texts[14]
          and texts[13].endswith('legacy file name): to submit'),
          'stale scores name the older checkpoint or the other tokenized data; legacy scores are to submit')
    check(f"no {c.eval_paths['seurat']}" in result.stdout and 'norm_factor_md5' in result.stdout
          and 'not tokenized as the training data' in result.stdout,
          'mini-corpus rows wait for their evaluation dataset, and one tokenized otherwise is not used')
    check(not submitted_jobs(c.root) and not (c.folder[1] / 'terra-ep299.pth.tar').exists()
          and not list(c.root.glob('artifacts/campaign/runs/*/xhs1022_*_submitted.json')),
          '--dry_run submits, links and records nothing')
    result = run_driver(c, '--select', '1', '--artifacts_root', str(c.root / 'elsewhere'), '--dry_run')
    check(result.returncode != 0 and 'is not below --artifacts_root' in result.stderr,
          'a run folder outside the artifacts root is refused')
    result = run_driver(c, '--max_submit', '1')
    jobs = submitted_jobs(c.root)
    check(result.returncode == 0 and len(jobs) == 1 and jobs[0]['LOAD_TIMESTAMP'] == c.run_id[1]
          and 'not submitted: --max_submit 1' in result.stdout, '--max_submit caps the jobs of one call')
    logs = f'../../logs/inference/test_model_checkpoint/xhs1022_{c.run_id[1]}_%J'
    check(jobs[0]['ARGS'] == f'-J xhs1022_{c.run_id[1]}[1] -o {logs}.out -e {logs}.err'
          and jobs[0]['PWD'] == str(HERE) and jobs[0]['STDIN'] == '#!/bin/bash'
          and jobs[0]['COHORT_NAME'] == 'campaign/runs' and jobs[0]['EPOCHS'] == '299'
          and jobs[0]['WRITE_TAG'] == 'terra' and jobs[0]['DATASET_FLAGS'] == '--include_xhs1022'
          and jobs[0]['EVAL_FILES'] == 'auto' and jobs[0]['CLUSTERING'] == 'kmeans'
          and jobs[0]['TERRA_SRC'] == str(c.terra_src) and jobs[0]['TOKENIZED_DATA'] == ''
          and jobs[0]['RAW_DATA'] == '' and jobs[0]['ARTIFACTS_FOLDER'] == str(c.artifacts),
          'a corpus row: job name, logs named with the run id, folder, job script and settings (its own tokenized '
          'data and metadata; the artifacts root)')
    link = c.folder[1] / 'terra-ep299.pth.tar'
    check(link.is_symlink() and os.readlink(link) == 'terra-latest.pth.tar', 'the epoch link to the last checkpoint')
    record = json.loads((c.folder[1] / 'xhs1022_ep299_kmeans_submitted.json').read_text())
    check(record['job_id'] == jobs[0]['JOB'] == '123' and record['job_name'] == f'xhs1022_{c.run_id[1]}'
          and record['stdout_log'] == log_file(c.run_id[1], '123', 'out')
          and record['stderr_log'] == log_file(c.run_id[1], '123')
          and set(record['env']) == set(JOB_VARIABLES)
          and all(record['env'][key] == jobs[0][key] for key in JOB_VARIABLES)
          and record['epoch'] == 299 and record['clustering'] == 'kmeans'
          and abs(record['submitted_epoch_seconds'] - time.time()) < 300,
          'the submission record: job id, logs, time and the settings the job got')
    result = run_driver(c)
    jobs = submitted_jobs(c.root)
    by_run = {job['LOAD_TIMESTAMP']: job for job in jobs[1:]}
    check(result.returncode == 0 and len(jobs) == 5 and set(by_run) == {c.run_id[index] for index in (5, 11, 13, 14)}
          and row_states(result.stdout)[1] == 'queued or running' and 'submitted: 4' in result.stdout,
          'stale, legacy and mini-corpus rows are submitted; the queued job of row 1 is not submitted again')
    check(by_run[c.run_id[5]]['TOKENIZED_DATA'] == str(c.eval_paths['mean'])
          and by_run[c.run_id[5]]['RAW_DATA'] == str(c.silver)
          and by_run[c.run_id[14]]['TOKENIZED_DATA'] == str(c.eval_paths['mean']),
          'a mini-corpus row reads xhs1022 tokenized with its tokenization and the silver links')
    job_of = {index: by_run[c.run_id[index]]['JOB'] for index in (5, 11, 13, 14)}
    # The jobs end (bjobs lists only the jobs of rows 3, 8, 9 and 10). Row 1 wrote its scores; row 11's job wrote
    # scores, but its checkpoint changed after that; rows 5, 13 and 14 wrote none (13 and 14 keep their older files):
    # failed
    (c.root / 'bjobs.txt').write_text(still_queued)
    later = time.time() + 60
    write_scores(c.folder[1], {'all': (0.5, 0.3)},
                 checkpoint=eval_utils.checkpoint_identity(c.folder[1] / 'terra-latest.pth.tar'), mtime=later)
    write_scores(c.folder[11], {'all': (0.5, 0.3)}, checkpoint=dict(last[11], bytes=4), mtime=later)
    result = run_driver(c, '--dry_run')
    states, texts = row_states(result.stdout), row_texts(result.stdout)
    check(result.returncode == 0 and states[1] == 'evaluated' and states[11] == 'stale scores'
          and all(texts[index].startswith(f'failed (job {job_of[index]}, log ') for index in (5, 13, 14)),
          'a submitted row whose job ended without scores has failed; scores written after the submission count '
          '(current, or stale on a newer checkpoint)')
    check(f'failed (job {job_of[5]}, log {log_file(c.run_id[5], job_of[5])}): submitted again only with '
          '--resubmit_failed' == texts[5], 'a failed row names its job and log')
    result = run_driver(c)
    jobs = submitted_jobs(c.root)
    check(result.returncode == 0 and len(jobs) == 6 and jobs[-1]['LOAD_TIMESTAMP'] == c.run_id[11]
          and 'failed: 3' in result.stdout,
          'failed rows are not submitted again without --resubmit_failed (the stale row is)')
    (c.root / 'bjobs.txt').write_text(still_queued)
    result = run_driver(c, '--resubmit_failed', '--select', '5,13,14')
    jobs = submitted_jobs(c.root)
    check(result.returncode == 0 and {job['LOAD_TIMESTAMP'] for job in jobs[6:]}
          == {c.run_id[index] for index in (5, 13, 14)} and len(jobs) == 9
          and json.loads((c.folder[5] / 'xhs1022_ep299_kmeans_submitted.json').read_text())['job_id']
          == jobs[6]['JOB'], '--resubmit_failed submits the failed rows again (and records the new jobs)')
    result = run_driver(c, '--select', 'masking_ratio,5', '--dry_run')
    check(result.returncode == 0 and set(row_states(result.stdout)) == {3, 4, 5, 8, 9, 10, 11, 12, 13},
          '--select by category and row number')
    result = run_driver(c, '--select', 'no_such_variant', '--dry_run')
    check(result.returncode != 0 and 'no_such_variant' in result.stderr, '--select refuses unknown names')
    result = run_driver(c, '--dry_run', environment={**c.env, 'FAKE_BJOBS_FAIL': '1'})
    check(result.returncode != 0 and 'bjobs failed' in result.stderr and 'LSF is down' in result.stderr,
          'a failing bjobs stops the submission')
    write_run(c.folder[4], c.corpus, epochs=200)
    result = run_driver(c, '--select', '4', '--dry_run')
    check(result.returncode != 0 and 'trained for 200 epochs' in result.stderr,
          'a run whose last checkpoint is not --epoch is refused')
    result = run_driver(c, '--select', '6', terra_src='')
    check(result.returncode != 0 and '--terra_src' in result.stderr, 'submitting needs --terra_src')


def test_submit_file_statistics(root: Path):
    """A mini-corpus row's evaluation dataset must have file statistics (the file_statistics entry of its
    ablation_provenance.json) exactly if the run's training dataset has; their folders and records differ."""
    c = build_campaign(root / 'submit_file_statistics', [('mean', 'normalization_full', 'Mean', 1, 'minicorpus')])
    write_run(c.folder[1], c.tokenized['mean'], trained=True)
    trained_file = c.tokenized['mean'] / 'ablation_provenance.json'
    eval_file = c.eval_paths['mean'] / 'ablation_provenance.json'
    trained, evaluation = json.loads(trained_file.read_text()), json.loads(eval_file.read_text())
    entries = {'trained': {'folder_path': '/DATA/silver/mini_file_statistics', 'record_sha256': 'a' * 64,
                           'n_files': 417},
               'eval': {'folder_path': '/DATA/silver/xhs1022_heldout36_file_statistics', 'record_sha256': 'b' * 64,
                        'n_files': 36}}
    outcomes = {}
    for label, (train_entry, eval_entry) in {'neither': (None, None), 'both': (entries['trained'], entries['eval']),
                                             'training only': (entries['trained'], None),
                                             'evaluation only': (None, entries['eval']),
                                             'empty training entry': ({}, entries['eval'])}.items():
        for path, provenance, entry in [(trained_file, trained, train_entry), (eval_file, evaluation, eval_entry)]:
            path.write_text(json.dumps(provenance if entry is None else dict(provenance, file_statistics=entry)))
        result = run_driver(c, '--dry_run')
        outcomes[label] = (result.returncode, row_texts(result.stdout).get(1, ''))
    check(all(status == 0 for status, _ in outcomes.values())
          and outcomes['neither'][1].startswith('to submit') and outcomes['both'][1].startswith('to submit'),
          'a mini-corpus row is submitted when both datasets have file statistics (of their own folders) or neither')
    check(outcomes['training only'][1].startswith('waiting for evaluation data')
          and 'was tokenized without file statistics' in outcomes['training only'][1]
          and outcomes['evaluation only'][1].startswith('waiting for evaluation data')
          and 'was tokenized with file statistics' in outcomes['evaluation only'][1]
          and 'was tokenized with file statistics' in outcomes['empty training entry'][1],
          f"a row waits while only one of the datasets has file statistics ({outcomes['training only'][1][:160]})")


def test_submit_environment(root: Path):
    c = build_campaign(root / 'submit_environment', [('base', 'base', 'Base', 1, 'corpus'),
                                                     ('mean', 'normalization_full', 'Mean', 1, 'minicorpus'),
                                                     ('base', 'base', 'Base', 2, 'corpus')])
    for index, tokenized in ((1, c.corpus), (2, c.tokenized['mean']), (3, c.corpus)):
        write_run(c.folder[index], tokenized)
    pinned = {'TERRA_REF': '', 'TRAINING_GENES': 'auto', 'EVAL_FILES_FOLDER': '', 'KMEANS_THREADS': '2',
              'LEIDEN_MAX_ITERATIONS': '50', 'LEIDEN_K_GRID_JOBS': '10', 'EXTRA_FLAGS': ''}
    shell = {**c.env, 'TERRA_REF': 'f' * 40, 'TRAINING_GENES': 'none', 'EVAL_FILES_FOLDER': '/elsewhere',
             'KMEANS_THREADS': '8', 'LEIDEN_MAX_ITERATIONS': '3', 'LEIDEN_K_GRID_JOBS': '1',
             'EXTRA_FLAGS': '--cache_adata',
             'ARTIFACTS_FOLDER': '/elsewhere', 'TOKENIZED_DATA': '/elsewhere', 'RAW_DATA': '/elsewhere',
             'CLUSTERING': 'leiden', 'EPOCHS': '7', 'TERRA_SRC': '/elsewhere'}
    result = run_driver(c, '--dry_run', environment=shell)
    settings = next((line for line in result.stdout.splitlines() if line.startswith('Job settings of every row: ')),
                    '')
    ok = (result.returncode == 0 and f'TERRA_SRC={c.terra_src} ARTIFACTS_FOLDER={c.artifacts}' in settings
          and "TERRA_REF='' TRAINING_GENES=auto EVAL_FILES_FOLDER='' KMEANS_THREADS=2 LEIDEN_MAX_ITERATIONS=50 "
              "LEIDEN_K_GRID_JOBS=10 EXTRA_FLAGS=''" in settings and 'EPOCHS=299' in settings and 'CLUSTERING=kmeans' in settings)
    check(ok, '--dry_run prints the settings every job gets' + ('' if ok else f' ({settings or result.stderr})'))
    result = run_driver(c, '--select', '1', environment=shell)
    job = submitted_jobs(c.root)[-1]
    expected = {**pinned, 'ARTIFACTS_FOLDER': str(c.artifacts), 'TOKENIZED_DATA': '', 'RAW_DATA': '',
                'CLUSTERING': 'kmeans', 'EPOCHS': '299', 'TERRA_SRC': str(c.terra_src)}
    check(result.returncode == 0 and {key: job[key] for key in expected} == expected,
          'no job setting comes from the submitting shell (TERRA_REF, TRAINING_GENES, EVAL_FILES_FOLDER, '
          'KMEANS_THREADS, LEIDEN_MAX_ITERATIONS, LEIDEN_K_GRID_JOBS, EXTRA_FLAGS, ...)')
    result = run_driver(c, '--select', '2', '--extra_flags=--cache_adata', cwd=c.root, terra_src='terra_src',
                        artifacts_root='artifacts')
    job = submitted_jobs(c.root)[-1]
    check(result.returncode == 0 and job['LOAD_TIMESTAMP'] == c.run_id[2] and job['TERRA_SRC'] == str(c.terra_src)
          and job['ARTIFACTS_FOLDER'] == str(c.artifacts) and job['COHORT_NAME'] == 'campaign/runs'
          and job['EXTRA_FLAGS'] == '--cache_adata',
          'relative --terra_src and --artifacts_root are made absolute (the jobs run in analysis/inference); '
          '--extra_flags reaches EXTRA_FLAGS')
    result = run_driver(c, '--select', '3', cwd=c.terra_src, terra_src='')
    check(result.returncode != 0 and '--terra_src is empty' in result.stderr and len(submitted_jobs(c.root)) == 2,
          'an empty --terra_src is refused, also from a folder that holds a terra package')
    result = run_driver(c, '--select', '3', '--dry_run', terra_src='')
    check(result.returncode == 0 and "TERRA_SRC=''" in result.stdout and '(--terra_src is empty' in result.stdout,
          '--dry_run shows an empty --terra_src')


def test_submit_cell_counts(root: Path):
    c = build_campaign(root / 'submit_cell_counts', [('base', 'base', 'Base', 1, 'corpus'),
                                                     ('base', 'base', 'Base', 2, 'corpus'),
                                                     ('mean', 'normalization_full', 'Mean', 1, 'minicorpus')])
    for index, tokenized in ((1, c.corpus), (2, c.corpus), (3, c.tokenized['mean'])):
        write_run(c.folder[index], tokenized)
    result = run_driver(c, '--dry_run')
    check(result.returncode == 0 and row_states(result.stdout)[3] == 'to submit'
          and '(no corpus row has a test set record ep299_xhs1022-55b_1p_test_set.json yet' in result.stdout,
          'without a test set record of a corpus row the cells are not compared, and the dry run says so')

    def write_test_set(folder, counts, tokenized=c.corpus):
        (folder / 'ep299_xhs1022-55b_1p_test_set.json').write_text(json.dumps(
            {'batch_counts': counts, 'tokenized_data_folder_path': str(tokenized)}))

    counts = {section: 100 for section in SECTIONS}
    write_test_set(c.folder[1], dict(counts, **{'1022_batch3': 1}), tokenized='/elsewhere/other.dataset')
    write_test_set(c.folder[2], counts)
    result = run_driver(c, '--dry_run')
    check(result.returncode == 0 and row_states(result.stdout)[3] == 'to submit'
          and f"(cells of the evaluation sections compared with the corpus rows of "
              f"{c.folder[2] / 'ep299_xhs1022-55b_1p_test_set.json'})" in result.stdout,
          "the reference is the first corpus test set read from the run's training data; the same cells: to submit")
    write_test_set(c.folder[2], dict(counts, **{'1022_batch3': 99}))
    result = run_driver(c, '--dry_run')
    text = row_texts(result.stdout)[3]
    check(row_states(result.stdout)[3] == 'waiting for evaluation data' and '1 linked sections hold other cells' in text
          and '1022_batch3 100 (corpus 99)' in text,
          'other cells in a linked section than the corpus rows of the section: the row waits, naming the section')
    del counts['1022_batch37']
    write_test_set(c.folder[2], counts)
    result = run_driver(c, '--dry_run')
    check('1022_batch37 100 (corpus 0)' in row_texts(result.stdout)[3], 'a section the corpus test set lacks differs')


def test_scripts(root: Path):
    for name in ['test_model_checkpoint.py', 'eval_utils.py', 'summarize_xhs1022_ablation.py',
                 'test_xhs1022_eval.py', 'submit_xhs1022_ablation_eval.py']:
        ast.parse((HERE / name).read_text(), feature_version=(3, 10))
    check(True, 'Python 3.10 grammar of the changed files')
    source = (HERE / 'test_model_checkpoint.py').read_text()
    tree = ast.parse(source)
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module == 'eval_utils'
                for alias in node.names}
    check({'XHS1022_BATCH_IDS', 'XHS1022_DATASET_NAME', 'XHS1022_GROUPS', 'XHS1022_NICHE_KEY', 'score_niches',
           'check_eval_tokenization', 'check_raw_data_folder', 'evaluates_other_tokenized_data',
           'checkpoint_identity', 'cache_inputs', 'cached_inputs_problem'} <= imported,
          'the script imports the xhs1022 names from eval_utils')
    raw = source.index("params['data']['raw_data_folder_path'] = args.overwrite_raw_data_folder_path.rstrip('/')")
    other = source.index('evaluates_other_data = evaluates_other_tokenized_data(\n'
                         '        args.overwrite_tokenized_data_folder_path,')
    check(source.index('if args.aws_run:') < other < raw < source.index("check_layout(params['data'], logger)"),
          'other tokenized data are recognized after the --aws_run overrides; the metadata folder is replaced '
          "(without a trailing '/') whether or not --aws_run is given, before the layout check")
    function = source[source.index('    def run_inference('):source.index('    def compute_embedding_similarity(')]
    check('reuse_cache=True):' in function
          and function.index('if not reuse_cache:') < function.index('cached_inputs_problem(')
          < function.index('adata = infer(') < function.index('adata.uns.update(cache_inputs(')
          < function.index('adata.write(adata_file_path)'),
          'run_inference: a cached result is reused (by default) when its recorded inputs are this evaluation\'s; '
          'they are recorded before the result is cached')
    block = source[source.index('if args.include_xhs1022:'):]
    check(block.index('if evaluates_other_data:') < block.index('check_eval_tokenization(params')
          < block.index('check_raw_data_folder(') < block.index('adata = run_inference(')
          and "check_eval_tokenization(params['data'], logger,\n                                    "
              'trained_tokenized_data_folder_path)' in block
          and 'reuse_cache=not evaluates_other_data)' in block
          and 'trained_tokenized_data_folder_path=trained_tokenized_data_folder_path' in block
          and "checkpoint=checkpoint_identity(f'{folder_path}/{args.read_checkpoint}')" in block,
          'xhs1022 from other tokenized data is checked against the training data, and the metadata folder, before '
          'inference, without a cached result; the scores record names both datasets and the checkpoint')
    flat = source.replace('"', "'")
    check("'--include_xhs1022'" in flat and "'--cache_adata'" in flat and "'--leiden_k_grid'" in flat
          and "'--overwrite_raw_data_folder_path'" in flat
          and 'write_to_disk=args.cache_adata' in source and '_niche_scores_{args.clustering}.json' in source
          and 'leiden_kgrid_metrics.csv' in source and 'k_grid=k_grid' in source,
          'the options, the adata switch, the per-method scores record and the k-grid outputs')
    check('if len(test_dataset) == 0:' in source and 'no row of the test batches' in source,
          'a run without rows of the test batches stops before the model is loaded')
    lsf = HERE / 'test_model_checkpoint_epochs.lsf'
    check(subprocess.run(['bash', '-n', str(lsf)]).returncode == 0, 'bash -n of the job script')
    lines = lsf.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('read -ra DATASETS'))
    end = next(i for i, line in enumerate(lines) if line.startswith('read -ra EXTRA'))
    block = '\n'.join(lines[start:end + 1])
    script = root / 'datasets_block.sh'
    script.write_text(block + '\necho "${#DATASETS[@]} ${DATASETS[0]} ${DATASETS[${#DATASETS[@]}-1]} | '
                      '${#EXTRA[@]} ${EXTRA[@]+"${EXTRA[@]}"}"\n')
    for env, expected in [({}, '6 --include_xhs49 --include_chr78 | 0'),
                          ({'DATASET_FLAGS': '--include_xhs1022'}, '1 --include_xhs1022 --include_xhs1022 | 0'),
                          ({'DATASET_FLAGS': '--include_xhs1022', 'EXTRA_FLAGS': '--cache_adata'},
                           '1 --include_xhs1022 --include_xhs1022 | 1 --cache_adata')]:
        result = subprocess.run(['bash', str(script)], capture_output=True, text=True, env={'PATH': '/usr/bin:/bin',
                                                                                            **env})
        check(result.returncode == 0 and result.stdout.strip() == expected, f'job script with {env}: '
              f'{result.stdout.strip()}')
    result = subprocess.run(['bash', str(script)], capture_output=True, text=True,
                            env={'PATH': '/usr/bin:/bin', 'DATASET_FLAGS': '--include_xhs1022 --cache_adata'})
    check(result.returncode == 2 and 'EXTRA_FLAGS' in result.stderr,
          'DATASET_FLAGS refuses words that are not --include_ flags')
    text = lsf.read_text()
    check('${EXTRA[@]+"${EXTRA[@]}"}' in text, 'EXTRA_FLAGS reach the command of every element')
    check('RAW_DATA=${RAW_DATA:-}' in text and '--overwrite_raw_data_folder_path "$RAW_DATA"' in text,
          'RAW_DATA reaches the command (empty: the run\'s metadata folder)')
    check('LEIDEN_K_GRID_JOBS=${LEIDEN_K_GRID_JOBS:-10}' in text
          and '--leiden_k_grid_jobs "$LEIDEN_K_GRID_JOBS"' in text
          and "k_grid_kwargs={'n_jobs': args.leiden_k_grid_jobs}" in source,
          'LEIDEN_K_GRID_JOBS reaches the command (default 10) and the k-grid scan of every scope')
    check('ARTIFACTS_FOLDER=${ARTIFACTS_FOLDER:-/nfs/team361/sb75/terra-reproducibility/artifacts}' in text
          and '--artifacts_folder_path "$ARTIFACTS_FOLDER"' in text,
          "ARTIFACTS_FOLDER reaches the command (default: test_model_checkpoint.py's)")


# The token dictionary test_model_checkpoint.main() reads (a stand-in replaces it in the stubbed run)
TOKEN_DICT_PATH = '/nfs/team361/sb75/DATASETS/tokenizer/token_dictionary_homo_sapiens.pkl'
# test_model_checkpoint.py's options for an --include_xhs1022 evaluation in the stubbed run
MAIN_DEFAULTS = {'load_timestamp': '', 'read_checkpoint': 'terra-ep299.pth.tar', 'aws_run': True,
                 'cohort_name': 'campaign/runs', 'artifacts_folder_path': '', 'datasets_path': '/D',
                 'include_xhs49': False, 'include_xhs1000': False, 'include_xhk1007': False,
                 'include_xhb1002': False, 'include_chl59': False, 'include_chr78': False, 'include_xhs1022': True,
                 'leiden_k_grid': '', 'cache_adata': False, 'batch_size': 128, 'eval_files': 'off',
                 'eval_files_folder_path': '', 'clustering': 'kmeans', 'kmeans_n_init': 1, 'kmeans_random_state': 0,
                 'kmeans_threads': 1, 'leiden_max_iterations': 50, 'leiden_k_grid_jobs': 1, 'training_genes': 'auto',
                 'overwrite_raw_data_folder_path': '', 'overwrite_tokenized_data_folder_path': ''}


def stubbed_main(spec_file: str):
    """
    Runs test_model_checkpoint.main() for each case of a spec (a fresh process: python test_xhs1022_eval.py
    --stubbed_main <spec>), with stand-ins for TERRA (reconcile_tokenizer_params, infer(), ...), the test set and
    the modules the xhs1022 block does not use (torch, squidpy, ...), and writes what the stand-ins saw, the error,
    the scores record and the inputs of a cached result per case to the spec's output file.
    """
    import types

    spec = json.loads(Path(spec_file).read_text())
    current = {}

    def module(name, **attributes):
        stub = types.ModuleType(name)
        stub.__dict__.update(attributes)
        sys.modules[name] = stub
        return stub

    def read_record(path):
        file = Path(path) / eval_utils.TOKENIZER_PARAMS_FILE
        return json.loads(file.read_text()) if file.is_file() else None

    def reconcile(data_config):
        current['calls'].append(['reconcile', data_config.get('tokenized_data_folder_path')])

    def infer(params, test_dataset, **kwargs):
        current['calls'].append(['infer', params['data']['tokenized_data_folder_path'],
                                 params['data'].get('raw_data_folder_path')])
        rng = np.random.default_rng(0)
        cells = [(batch, i) for batch in (0, 1, 22, 23) for i in range(30)]
        labels = np.array([i % 3 for _, i in cells])
        obs = pd.DataFrame({'niche_type': [f'niche{label}' for label in labels]},
                           index=[f'1022_batch{batch}_{i}' for batch, i in cells])
        adata = ad.AnnData(X=np.zeros((len(cells), 1), dtype=np.float32), obs=obs)
        adata.obsm['neighborhood_emb_layer_3'] = (np.eye(3)[labels] * 10
                                                  + rng.normal(size=(len(cells), 3)) * 0.1).astype(np.float32)
        return adata

    def prepare(prepare_dataset, params, mode, folder, logger, label, record=None):
        current['calls'].append(['prepare', params['data']['tokenized_data_folder_path']])
        record.update(n_cells=120, path='cell_ids', seconds_selection=0.0,
                      tokenized_data_folder_path=params['data']['tokenized_data_folder_path'])
        return [0] * 120

    import importlib.util
    if importlib.util.find_spec('torch') is None:
        # Libraries that find 'torch' among the modules look up its Tensor class (scipy's array API check)
        module('torch', Tensor=type('Tensor', (), {}), __version__='0')
    for name in ('scib_metrics', 'squidpy', 'seaborn', 'analysis_utils'):
        module(name)
    module('datasets', concatenate_datasets=None, load_from_disk=None)
    module('terra', __path__=[], __file__=str(Path(spec_file).parent / 'terra' / '__init__.py'))
    for name in ('terra.utils', 'terra.tokenizers'):
        module(name, __path__=[])
    module('terra.inference', infer=infer, get_average_gene_embed=None, get_gene_embed=None)
    module('terra.datasets', prepare_dataset=None)
    module('terra.tokenizers.params', read_tokenizer_params=read_record, reconcile_tokenizer_params=reconcile)
    module('terra.utils.config',
           create_params_from_YAML_wandb_config=lambda path, logger: copy.deepcopy(current['case']['params']))
    module('terra.utils.distributed', init_distributed=None)
    module('terra.utils.embedding', collect_adata_from_folder=None)
    module('terra.utils.evaluation', clustering_metrics=None, classification_metrics=None)
    if importlib.util.find_spec('umap') is None:
        # scanpy's default connectivities need umap-learn; without it the k-grid cases use gauss connectivities
        import scanpy as sc
        neighbors = sc.pp.neighbors
        sc.pp.neighbors = lambda *args, **kwargs: neighbors(*args, **{'method': 'gauss', **kwargs})
    import test_model_checkpoint as tmc

    tmc.prepare_eval_dataset = prepare
    builtin_open = open
    tmc.open = lambda path, *args, **kwargs: builtin_open(spec['token_dict'] if str(path) == TOKEN_DICT_PATH
                                                          else path, *args, **kwargs)
    seen = {}
    for name, case in spec['cases']:
        current.update(case=case, calls=[])
        args = argparse.Namespace(**{**MAIN_DEFAULTS, **case['args']})
        run_folder = Path(args.artifacts_folder_path) / args.cohort_name / args.load_timestamp
        if case.get('write_checkpoint'):
            (run_folder / 'terra-latest.pth.tar').write_text(case['write_checkpoint'])
        scores_file = run_folder / 'ep299_xhs1022-55b_1p_niche_scores_kmeans.json'
        if scores_file.exists():
            scores_file.unlink()
        try:
            tmc.main(args)
            error = None
        except Exception as exception:  # noqa: BLE001 (reported to the test)
            error = f'{type(exception).__name__}: {exception}'
        cache_file = run_folder / 'adata_ep299_xhs1022-55b_1p.h5ad'
        cache = None
        if cache_file.exists():
            uns = ad.read_h5ad(cache_file).uns
            cache = {key: (dict(uns[key]) if hasattr(uns[key], 'keys') else str(uns[key]))
                     for key in (eval_utils.CACHE_DATA_UNS_KEY, eval_utils.CACHE_CHECKPOINT_UNS_KEY) if key in uns}
            cache = json.loads(json.dumps(cache, default=lambda value: value.item()))
        seen[name] = {'calls': current['calls'], 'error': error, 'cache': cache,
                      'record': json.loads(scores_file.read_text()) if scores_file.exists() else None}
    Path(spec['output']).write_text(json.dumps(seen))


def test_stubbed_main(root: Path):
    import pickle

    root = root / 'stubbed_main'
    source = (HERE / 'test_model_checkpoint.py').read_text()
    options = set(re.findall(r"add_argument\(\s*['\"]--([a-z0-9_]+)['\"]", source))
    check(options == set(MAIN_DEFAULTS), f'the stubbed run gives every option of test_model_checkpoint.py '
                                         f'({sorted(options ^ set(MAIN_DEFAULTS))})')
    data = root / 'DATASETS'
    gold = data / 'gold' / 'cell-graph-tokenizer'
    mini_dataset = gold / MINI / f'{MINI}_x.dataset'
    eval_dataset = gold / EVAL / f'{EVAL}_x.dataset'
    eval_other = gold / EVAL / f'{EVAL}_other.dataset'
    corpus_dataset = gold / 'hst_corpus_110m' / 'hst_corpus_110m_x.dataset'
    record = {'tokenizer': 'CellGraphTokenizer', 'terra_version': 'x', 'model_input_size': 704, 'n_neighs': 10,
              'rank_gene_norm_method': 'mean', 'norm_factor_file_path': '/D/a.csv', 'norm_factor_sha256': 'nf',
              'token_dictionary_sha256': 'td'}
    for path, content in ((mini_dataset, dict(record, terra_version='y', norm_factor_file_path='/D/b.csv')),
                          (eval_dataset, record), (eval_other, dict(record, token_dictionary_sha256='other')),
                          (corpus_dataset, None)):
        path.mkdir(parents=True)
        if content is not None:
            (path / eval_utils.TOKENIZER_PARAMS_FILE).write_text(json.dumps(content))
    mini_silver, eval_silver = data / 'silver' / MINI, data / 'silver' / EVAL
    corpus_silver = data / 'silver' / 'hst_corpus_110m'
    for folder in (mini_silver, eval_silver, corpus_silver / 'xhs1022-55b_1p'):
        folder.mkdir(parents=True)
    (mini_silver / '1022_batch20.h5ad').write_text('')
    (eval_silver / '1022_batch0.h5ad').write_text('')
    (corpus_silver / 'xhs1022-55b_1p' / 'part_1.h5ad').write_text('')
    artifacts = root / 'artifacts'
    runs = artifacts / 'campaign' / 'runs'
    for run in ('mean_rep1', 'base_rep1'):
        (runs / run).mkdir(parents=True)
        (runs / run / 'terra-latest.pth.tar').write_text('checkpoint')
        os.symlink('terra-latest.pth.tar', runs / run / 'terra-ep299.pth.tar')
    token_dict = root / 'token_dictionary.pkl'
    with open(token_dict, 'wb') as file:
        pickle.dump({'<pad>': 0, '<mask>': 1, 'cls_1': 2, 'spv_1022_batch0': 3, 'ENSG1': 4}, file)
    layout = {'tokenizer_type': 'cell_graph', 'n_neighs': 10, 'model_input_size': 704, 'seq_len_cell': 64,
              'n_segments': 11, 'seq_len_neighborhood': 640, 'token_dict_folder_path': '/D/token_dictionary.pkl'}
    common = {'meta': {'enc_depth': 3, 'special_tokens': None}, 'mask': {'special_token_pad_ratio': 0.0},
              'state': {'write_tag': 'terra'}, 'optimization': {'epochs': 300}}
    mini_params = {**common, 'data': {**layout, 'tokenized_data_folder_path': str(mini_dataset),
                                      'raw_data_folder_path': str(mini_silver)}}
    corpus_params = {**common, 'data': {**layout, 'tokenized_data_folder_path': str(corpus_dataset),
                                        'raw_data_folder_path': str(corpus_silver)}}
    mini_args = {'artifacts_folder_path': str(artifacts), 'load_timestamp': 'mean_rep1',
                 'overwrite_tokenized_data_folder_path': str(eval_dataset),
                 'overwrite_raw_data_folder_path': f'{eval_silver}/'}
    corpus_args = {'artifacts_folder_path': str(artifacts), 'load_timestamp': 'base_rep1'}
    cases = [['mini', {'params': mini_params, 'args': mini_args}],
             ['mini_without_raw_data', {'params': mini_params,
                                        'args': dict(mini_args, overwrite_raw_data_folder_path='')}],
             ['mini_other_dictionary', {'params': mini_params,
                                        'args': dict(mini_args, overwrite_tokenized_data_folder_path=str(eval_other))}],
             ['mini_without_aws_run', {'params': mini_params, 'args': dict(mini_args, aws_run=False)}],
             ['corpus', {'params': corpus_params, 'args': corpus_args}],
             ['corpus_kgrid', {'params': corpus_params,
                               'args': dict(corpus_args, leiden_k_grid='3,5', leiden_k_grid_jobs=2)}],
             ['corpus_kgrid_sequential', {'params': corpus_params,
                                          'args': dict(corpus_args, leiden_k_grid='3,5', leiden_k_grid_jobs=1)}],
             ['corpus_cache', {'params': corpus_params, 'args': dict(corpus_args, cache_adata=True)}],
             ['corpus_cache_reused', {'params': corpus_params, 'args': dict(corpus_args, cache_adata=True)}],
             ['corpus_cache_new_checkpoint', {'params': corpus_params, 'args': dict(corpus_args, cache_adata=True),
                                              'write_checkpoint': 'a newer checkpoint'}],
             ['mini_cache', {'params': mini_params, 'args': dict(mini_args, cache_adata=True)}],
             ['mini_cache_not_reused', {'params': mini_params, 'args': dict(mini_args, cache_adata=True)}]]
    spec_file = root / 'spec.json'
    spec_file.write_text(json.dumps({'cases': cases, 'token_dict': str(token_dict),
                                     'output': str(root / 'seen.json')}))
    result = subprocess.run([sys.executable, str(HERE / 'test_xhs1022_eval.py'), '--stubbed_main', str(spec_file)],
                            cwd=HERE, capture_output=True, text=True,
                            env={**os.environ, 'MPLBACKEND': 'Agg', 'PYTHONDONTWRITEBYTECODE': '1'})
    ok = result.returncode == 0 and (root / 'seen.json').is_file()
    check(ok, 'the stubbed main() runs' + ('' if ok else f' ({result.stderr.strip()[-1500:]})'))
    seen = json.loads((root / 'seen.json').read_text())
    mini, eval_path, silver = str(mini_dataset), str(eval_dataset), str(eval_silver)
    case = seen['mini']
    ok = case['error'] is None and case['calls'] == [['reconcile', eval_path], ['prepare', eval_path],
                                                     ['infer', eval_path, silver]]
    check(ok, "main(), mini-corpus run: TOKENIZED_DATA is checked against the training data before inference and "
              "read; RAW_DATA reaches infer() without its trailing '/'"
              + ('' if ok else f" ({case['error'] or case['calls']})"))
    scores = case['record'] or {}
    check(scores.get('data') == {'tokenized_data_folder_path': eval_path, 'trained_tokenized_data_folder_path': mini,
                                 'raw_data_folder_path': silver}
          and scores.get('checkpoint') == eval_utils.checkpoint_identity(runs / 'mean_rep1' / 'terra-ep299.pth.tar')
          and [score['scope'] for score in scores.get('scores', [])] == ['all', 'psoriasis', 'eczema'],
          'the scores record names the evaluated and the training data, the metadata folder and the checkpoint')
    case = seen['mini_without_raw_data']
    check(case['calls'] == [['reconcile', eval_path]] and 'holds no .h5ad file' in (case['error'] or '')
          and f"'{mini_silver}'" in case['error'] and case['record'] is None,
          'without RAW_DATA the run\'s own metadata folder is refused before inference')
    case = seen['mini_other_dictionary']
    check(case['calls'] == [['reconcile', str(eval_other)]]
          and "differ in ['token_dictionary_sha256']" in (case['error'] or '')
          and str(eval_other) in case['error'] and mini in case['error'],
          "an evaluation dataset whose record differs from the training data's is refused before inference")
    case = seen['mini_without_aws_run']
    check(case['error'] is None and case['calls'] == [['prepare', mini], ['infer', mini, silver]],
          'an override that is not applied (--no-aws_run) is not checked: the training data are read')
    case = seen['corpus']
    check(case['error'] is None and case['calls'] == [['prepare', str(corpus_dataset)],
                                                      ['infer', str(corpus_dataset), str(corpus_silver)]]
          and (case['record'] or {}).get('data', {}).get('tokenized_data_folder_path') == str(corpus_dataset),
          'a corpus run reads its training data, unchecked, and its own metadata folder')
    parallel, sequential = seen['corpus_kgrid'], seen['corpus_kgrid_sequential']

    def k_grid_records(case):
        return [{key: value for key, value in score.get('leiden_k_grid', {}).items()
                 if key not in ('seconds', 'n_jobs')} for score in (case['record'] or {}).get('scores', [])]

    def k_grid_jobs(case):
        return [score.get('leiden_k_grid', {}).get('n_jobs') for score in (case['record'] or {}).get('scores', [])]

    ok = (parallel['error'] is None and sequential['error'] is None and k_grid_jobs(parallel) == [2, 2, 2]
          and k_grid_jobs(sequential) == [1, 1, 1] and k_grid_records(parallel) == k_grid_records(sequential)
          and all(record['k_grid'] == [3, 5] for record in k_grid_records(parallel)))
    check(ok, 'main() with --leiden_k_grid: --leiden_k_grid_jobs reaches the scan of every scope, which gives the '
              'records of the sequential scan'
              + ('' if ok else f" ({parallel['error'] or sequential['error'] or k_grid_jobs(parallel)})"))
    check(seen['corpus_cache']['calls'][-1][0] == 'infer' and seen['corpus_cache']['cache']
          == {'tokenized_data_folder_path': str(corpus_dataset),
              'checkpoint': (seen['corpus_cache']['record'] or {}).get('checkpoint')},
          'a cached result records its tokenized dataset and checkpoint')
    check(seen['corpus_cache_reused']['error'] is None and seen['corpus_cache_reused']['calls'] == []
          and seen['corpus_cache_reused']['record'] is not None,
          'a cached result of the same inputs is reused (no inference)')
    check(seen['corpus_cache_new_checkpoint']['calls'][-1][0] == 'infer'
          and seen['corpus_cache_new_checkpoint']['cache']['checkpoint']['bytes'] == len('a newer checkpoint'),
          'a cached result of another checkpoint is recomputed')
    check(seen['mini_cache']['calls'][-1][0] == 'infer' and seen['mini_cache_not_reused']['calls']
          == [['reconcile', eval_path], ['prepare', eval_path], ['infer', eval_path, silver]],
          'a cached result is not reused when the evaluated tokenized data are not the training data')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scratch', default=None,
                        help='Folder in which a new temporary folder is made (default: the system temporary folder).')
    parser.add_argument('--stubbed_main', default=None, help=argparse.SUPPRESS)
    cli = parser.parse_args()
    if cli.stubbed_main:
        stubbed_main(cli.stubbed_main)
        return
    if cli.scratch:
        Path(cli.scratch).mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix='test_xhs1022_eval_', dir=cli.scratch)).resolve()
    test_constants()
    test_score_niches()
    test_leiden_k_grid()
    test_summarize(root)
    test_summarize_shared_k(root)
    test_summarize_file_statistics(root)
    test_check_eval_tokenization(root)
    test_eval_helpers(root)
    test_submit(root)
    test_submit_file_statistics(root)
    test_submit_environment(root)
    test_submit_cell_counts(root)
    test_scripts(root)
    test_stubbed_main(root)
    print(f'\nAll {N_PASS} checks passed.')


if __name__ == '__main__':
    main()
