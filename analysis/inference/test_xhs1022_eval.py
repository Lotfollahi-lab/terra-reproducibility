"""
Offline tests of the ablation evaluation set xhs1022 (test_model_checkpoint.py --include_xhs1022,
eval_utils.score_niches / leiden_k_grid / check_eval_tokenization, summarize_xhs1022_ablation.py,
submit_xhs1022_ablation_eval.py with stand-ins for bsub and bjobs, DATASET_FLAGS / EXTRA_FLAGS / RAW_DATA of
test_model_checkpoint_epochs.lsf). Needs numpy, pandas, anndata, scikit-learn, scanpy and pyyaml (no torch or GPU);
the real-Leiden check runs only if scanpy's leiden backend is installed, and the check against TERRA's
reconcile_tokenizer_params only if `import terra.tokenizers.params` works (e.g. PYTHONPATH=<TERRA export>/src).

Usage: python test_xhs1022_eval.py [--scratch DIR]   (a new temporary folder is made inside DIR; nothing is deleted)
"""

import argparse
import ast
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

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
                 data=None, n_cells=100):
    """values: scope -> (NMI, ARI); k_grid: scope -> (NMI mean, ARI mean); data: the record's data paths."""
    run_folder.mkdir(parents=True, exist_ok=True)
    if trained:
        (run_folder / 'training_complete').write_text('trained\n')
    scores = []
    for scope, (nmi, ari) in values.items():
        score = {'scope': scope, 'n_cells': n_cells, 'n_labels': 20, 'cluster_key': 'neighborhood_emb_kmeans_k20',
                 'NMI': nmi, 'ARI': ari}
        if k_grid:
            grid_nmi, grid_ari = k_grid[scope]
            score['leiden_k_grid'] = {'k_grid': [3, 5], 'n_matched': 2, 'NMI_mean': grid_nmi, 'ARI_mean': grid_ari,
                                      'per_k': [{'k': 3, 'resolution': 0.02, 'NMI': grid_nmi - 0.01,
                                                 'ARI': grid_ari - 0.01},
                                                {'k': 5, 'resolution': 0.05, 'NMI': grid_nmi + 0.01,
                                                 'ARI': grid_ari + 0.01}]}
        scores.append(score)
    name = (f'ep299_xhs1022-55b_1p_niche_scores.json' if legacy
            else f'ep299_xhs1022-55b_1p_niche_scores_{clustering}.json')
    (run_folder / name).write_text(json.dumps({'dataset': 'xhs1022-55b_1p', 'clustering': clustering,
                                               'metatokens': {'special_tokens': ['batch'],
                                                              'special_token_pad_ratio': 0.0,
                                                              'padded_at_inference': True},
                                               **({'data': data} if data else {}),
                                               'scores': scores}))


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
                                     ('mean', 'normalization_full', 'Mean', 2, 'minicorpus')])  # 9 scored
    folder = {int(row['index']): Path(row['run_folder_path']) for row in rows}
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
    write_scores(folder[9], {'all': (0.30, 0.10), 'psoriasis': (0.31, 0.11), 'eczema': (0.29, 0.09)},
                 data={'tokenized_data_folder_path': '/D/gold/t/xhs1022_heldout36/xhs1022_heldout36_x.dataset',
                       'trained_tokenized_data_folder_path': '/D/gold/t/mini/mini_x.dataset',
                       'raw_data_folder_path': '/D/silver/xhs1022_heldout36'})
    result = subprocess.run([sys.executable, str(HERE / 'summarize_xhs1022_ablation.py'), '--artifact_folder_path',
                             str(artifact)], capture_output=True, text=True)
    check(result.returncode == 0, f'the summary runs ({result.stderr.strip()[-300:]})')
    output = artifact / 'eval_xhs1022'
    runs = pd.read_csv(output / 'runs.tsv', sep='\t')
    variants = pd.read_csv(output / 'variants.tsv', sep='\t')
    status = pd.read_csv(output / 'status.tsv', sep='\t')
    check(len(runs) == 15 and set(runs['run_id'].str.split('_rep').str[0]) == {'base', '03_mask', 'mean'},
          'five finished k-means runs x three scopes (one mini-corpus run); the legacy file is read, leiden scores '
          'and unfinished runs are not')
    mini = runs[runs['variant'] == 'mean']
    check(set(mini['tokenized_data_folder_path']) == {'/D/gold/t/xhs1022_heldout36/xhs1022_heldout36_x.dataset'}
          and runs[runs['variant'] == 'base']['tokenized_data_folder_path'].isna().all(),
          "runs.tsv names the tokenized dataset a run's cells were read from (empty in older records)")
    check({'NMI_k3', 'ARI_k5', 'NMI_kgrid', 'ARI_kgrid', 'kgrid_n_matched'} <= set(runs.columns)
          and runs['NMI_kgrid'].notna().sum() == 6, 'k-grid means and per-k scores in runs.tsv (where recorded)')
    state = dict(zip(status['index'], status['state']))
    check(state == {1: 'evaluated', 2: 'evaluated', 3: 'trained, not evaluated', 4: 'evaluated', 5: 'evaluated',
                    6: 'not trained', 7: 'evaluated before training finished', 8: 'trained, not evaluated',
                    9: 'evaluated'},
          'the state of every manifest row (mini-corpus rows as corpus rows)')
    base_all = variants[(variants['variant'] == 'base') & (variants['scope'] == 'all')].iloc[0]
    check(base_all['n'] == 2 and abs(base_all['NMI_mean'] - 0.52) < 1e-9
          and abs(base_all['NMI_sd'] - np.std([0.50, 0.54], ddof=1)) < 1e-9 and base_all['NMI_paired_diff'] == 0
          and base_all['NMI_kgrid_n'] == 1, 'base: n, mean, sd and a zero paired difference; k grid of one run')
    mask_all = variants[(variants['variant'] == '03_mask') & (variants['scope'] == 'all')].iloc[0]
    check(mask_all['NMI_n_pairs'] == 2 and abs(mask_all['NMI_paired_diff'] - 0.11) < 1e-9
          and abs(mask_all['NMI_paired_sd'] - np.std([0.10, 0.12], ddof=1)) < 1e-9
          and abs(mask_all['NMI_diff_to_base'] - (0.63 - 0.52)) < 1e-9,
          'differences to the base paired by replicate (and unpaired)')
    check(mask_all['NMI_kgrid_n_pairs'] == 0 and np.isnan(mask_all['NMI_kgrid_paired_diff'])
          and abs(mask_all['NMI_kgrid_diff_to_base'] - (0.45 - 0.40)) < 1e-9,
          'k grid: no pair when the replicates differ; unpaired difference of the means')
    check(list(variants[variants['scope'] == 'all']['variant']) == ['base', '03_mask', 'mean'],
          'variants in the manifest order, base first, scope all first')
    check('trained, not evaluated: row 3 08_mask_rep1' in result.stdout
          and 'evaluated before training finished (scores of an unfinished checkpoint): row 7' in result.stdout
          and 'Leiden k-grid, mean over k' in result.stdout and 'k-means, k = number' in result.stdout,
          'pending rows, unfinished scores and both metric blocks are printed')
    check('trained, not evaluated: row 8 mean_rep1' in result.stdout and 'not evaluable' not in result.stdout,
          'trained mini-corpus rows are listed as pending (they are scored on xhs1022 tokenized as they were)')
    check('WARNING' not in result.stdout, 'no warning when every run was scored on the same cells')
    write_scores(folder[9], {'all': (0.30, 0.10), 'psoriasis': (0.31, 0.11), 'eczema': (0.29, 0.09)}, n_cells=98)
    result = subprocess.run([sys.executable, str(HERE / 'summarize_xhs1022_ablation.py'), '--artifact_folder_path',
                             str(artifact)], capture_output=True, text=True)
    check(result.returncode == 0 and 'WARNING scope all: the runs were scored on different numbers of cells '
          '(98 cells: 1 runs (minicorpus); 100 cells: 4 runs (corpus))' in result.stdout,
          'a run scored on other cells than the others is reported')
    result = subprocess.run([sys.executable, str(HERE / 'summarize_xhs1022_ablation.py'), '--artifact_folder_path',
                             str(artifact), '--categories', 'metatoken'], capture_output=True, text=True)
    check(result.returncode == 0 and '03_mask' not in result.stdout.split('Rows per category:')[0]
          and 'not trained: row 6 no_metatk_rep1' in result.stdout,
          '--categories filters the tables and lists the rows not trained of those categories')
    result = subprocess.run([sys.executable, str(HERE / 'summarize_xhs1022_ablation.py'), '--artifact_folder_path',
                             str(artifact), '--clustering', 'leiden'], capture_output=True, text=True)
    check(result.returncode == 0 and pd.read_csv(output / 'runs.tsv', sep='\t')['run_id'].tolist()
          == ['08_mask_rep1_abcdef03'], '--clustering leiden reads only the leiden scores')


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
    logger = _Logger()
    seen = {}

    def reconcile_stub(data_config):
        seen['config'] = data_config
        data_config['added_by_reconcile'] = True

    def read_stub(path):
        return eval_utils._read_json(Path(path) / eval_utils.TOKENIZER_PARAMS_FILE)

    original = copy.deepcopy(config)
    returned = eval_utils.check_eval_tokenization(config, logger, read_record=read_stub, reconcile=reconcile_stub)
    check(returned == record and seen['config'] is not config and seen['config']['added_by_reconcile']
          and config == original and any('tokenized as the run' in message for message in logger.messages),
          "check_eval_tokenization: TERRA's check gets a copy of the run's data config; the config is unchanged")
    without = dict(config, tokenized_data_folder_path=str(root / 'no_record.dataset'))
    check(raises(lambda: eval_utils.check_eval_tokenization(without, logger, read_record=read_stub,
                                                            reconcile=reconcile_stub),
                 ValueError, 'has no tokenizer record'), 'a dataset without a tokenizer record is refused')

    def mismatch_stub(data_config):
        raise ValueError('rank_tie_break_norm_factor: config None, dataset tie_break_mean')

    check(raises(lambda: eval_utils.check_eval_tokenization(config, logger, read_record=read_stub,
                                                            reconcile=mismatch_stub),
                 ValueError, 'rank_tie_break_norm_factor'), "TERRA's mismatch error reaches the caller")
    try:
        from terra.tokenizers import params as terra_params  # noqa: F401
    except Exception as error:  # TERRA (or one of its imports) is not installed here
        print(f"SKIP the check against TERRA's reconcile_tokenizer_params ({type(error).__name__}: {error})")
        return
    returned = eval_utils.check_eval_tokenization(config, logger)
    check(returned['rank_tie_break_norm_factor'] == 'tie_break_mean' and config == original,
          "TERRA's reconcile_tokenizer_params accepts a dataset tokenized as the run's data (config unchanged)")
    for key, value, text in [('rank_tie_break_norm_factor', None, 'rank_tie_break_norm_factor'),
                             ('rank_gene_norm_method', 'None', 'rank_gene_norm_method'),
                             ('n_segments', 12, 'n_segments')]:
        check(raises(lambda: eval_utils.check_eval_tokenization(dict(config, **{key: value}), logger),
                     ValueError, text), f"TERRA refuses another {key} than the dataset's")
    other_factors = root / 'other_norm_factors.csv'
    other_factors.write_text('gene_id,mean,tie_break_mean\nENSG1,1.5,2.0\n')
    check(raises(lambda: eval_utils.check_eval_tokenization(dict(config, norm_factor_file_path=str(other_factors)),
                                                            logger), ValueError, 'norm_factor_file_path'),
          "TERRA refuses a dataset tokenized with other norm factors than the run's")


SUBMIT_SCRIPT = 'submit_xhs1022_ablation_eval.py'
MINI = 'hst_corpus_110m_train_sub0p1pct_knn10'
EVAL = 'xhs1022_heldout36'
SECTIONS = [f'1022_batch{batch}' for batch in list(range(0, 20)) + list(range(22, 38))]


def fake_lsf(root: Path) -> dict:
    """Stand-ins for bsub (records its arguments, folder, job settings and script; queues the job for bjobs) and
    bjobs (prints the queued jobs; FAKE_BJOBS_FAIL makes it fail)."""
    bin_folder = root / 'bin'
    bin_folder.mkdir(parents=True)
    (bin_folder / 'bsub').write_text(
        '#!/bin/bash\n'
        '{ echo "ARGS=$*"; echo "PWD=$(pwd)"; '
        'for v in COHORT_NAME LOAD_TIMESTAMP WRITE_TAG EPOCHS DATASET_FLAGS EVAL_FILES CLUSTERING TERRA_SRC '
        'TOKENIZED_DATA RAW_DATA; do echo "$v=${!v}"; done; echo "STDIN=$(head -1)"; echo "--"; } >> "$FAKE_LSF_LOG"\n'
        'echo "$2 PEND" >> "$FAKE_BJOBS"\n'
        'echo "Job <123> is submitted to queue <inference>."\n')
    (bin_folder / 'bjobs').write_text(
        '#!/bin/bash\n'
        'if [ -n "$FAKE_BJOBS_FAIL" ]; then echo "LSF is down" >&2; exit 1; fi\n'
        'if [ -s "$FAKE_BJOBS" ]; then cat "$FAKE_BJOBS"; else echo "No unfinished job found" >&2; exit 255; fi\n')
    for name in ('bsub', 'bjobs'):
        (bin_folder / name).chmod(0o755)
    return {**os.environ, 'PATH': f"{bin_folder}:{os.environ['PATH']}", 'FAKE_LSF_LOG': str(root / 'lsf.log'),
            'FAKE_BJOBS': str(root / 'bjobs.txt')}


def submitted_jobs(root: Path) -> list[dict]:
    log = root / 'lsf.log'
    if not log.is_file():
        return []
    jobs = []
    for block in log.read_text().split('--\n'):
        if block.strip():
            jobs.append(dict(line.split('=', 1) for line in block.strip().splitlines()))
    return jobs


def write_run(folder: Path, tokenized: Path, trained=True, epochs=300, scored=False):
    folder.mkdir(parents=True, exist_ok=True)
    import yaml
    (folder / 'params.yaml').write_text(yaml.safe_dump({'data': {'tokenized_data_folder_path': str(tokenized)},
                                                        'state': {'write_tag': 'terra'},
                                                        'optimization': {'epochs': epochs}}))
    if trained:
        (folder / 'training_complete').write_text('trained\n')
        (folder / 'terra-latest.pth.tar').write_bytes(b'checkpoint')
    if scored:
        (folder / 'ep299_xhs1022-55b_1p_niche_scores_kmeans.json').write_text('{}')


def write_dataset(path: Path, provenance: dict, record=True):
    path.mkdir(parents=True)
    (path / 'ablation_provenance.json').write_text(json.dumps(provenance))
    if record:
        (path / 'terra_tokenizer_params.json').write_text('{}')


def test_submit(root: Path):
    root = root / 'submit'
    env = fake_lsf(root)
    data = root / 'DATASETS'
    gold = data / 'gold' / 'cell-graph-tokenizer'
    corpus = gold / 'hst_corpus_110m' / 'hst_corpus_110m_32_None_x_16_8704.dataset'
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
    (silver / 'xhs1022_eval_silver.json').write_text(json.dumps({'sections': {section: {} for section in SECTIONS}}))
    artifacts = root / 'artifacts'
    artifact = artifacts / 'campaign'
    artifact.mkdir(parents=True)
    rows = write_manifest(artifact, [('base', 'base', 'Base', 1, 'corpus'),                 # 1 to submit
                                     ('base', 'base', 'Base', 2, 'corpus'),                 # 2 scored
                                     ('03_mask', 'masking_ratio', '0.3', 1, 'corpus'),      # 3 queued
                                     ('03_mask', 'masking_ratio', '0.3', 2, 'corpus'),      # 4 not trained
                                     ('mean', 'normalization_full', 'Mean', 1, 'minicorpus'),   # 5 to submit
                                     ('seurat', 'normalization_full', 'Seurat', 1, 'minicorpus'),  # 6 no eval data
                                     ('pf', 'normalization_full', 'PF', 1, 'minicorpus')])  # 7 other factors
    folder = {int(row['index']): Path(row['run_folder_path']) for row in rows}
    run_id = {int(row['index']): row['run_id'] for row in rows}
    for index, tokenized_path, kwargs in [(1, corpus, {}), (2, corpus, {'scored': True}), (3, corpus, {}),
                                          (4, corpus, {'trained': False}), (5, tokenized['mean'], {}),
                                          (6, tokenized['seurat'], {}), (7, tokenized['pf'], {})]:
        write_run(folder[index], tokenized_path, **kwargs)
    (root / 'bjobs.txt').write_text(f'xhs1022_{run_id[3]}[1] RUN\nxhs1022_other[1] DONE\n')
    terra_src = root / 'terra_src'
    (terra_src / 'terra').mkdir(parents=True)
    (terra_src / 'terra' / '__init__.py').write_text('')

    def run(*extra, environment=None):
        return subprocess.run([sys.executable, str(HERE / SUBMIT_SCRIPT), '--artifact_folder_path', str(artifact),
                               '--artifacts_root', str(artifacts), '--terra_src', str(terra_src), *extra],
                              capture_output=True, text=True, env=environment or env)

    def states(output):
        found = {}
        for line in output.splitlines():
            parts = line.split()
            if parts and parts[0].isdigit() and len(parts) >= 5:
                found[int(parts[0])] = ' '.join(parts[4:]).split(':')[0]
        return found

    result = run('--dry_run')
    check(result.returncode == 0 and states(result.stdout) == {
        1: 'to submit', 2: 'evaluated', 3: 'queued or running', 4: 'not trained', 5: 'to submit',
        6: 'waiting for evaluation data', 7: 'waiting for evaluation data'},
        f'submit --dry_run: the state of every row ({result.stderr.strip()[-300:]})')
    check(f'no {eval_paths["seurat"]}' in result.stdout and "norm_factor_md5" in result.stdout
          and 'not tokenized as the training data' in result.stdout,
          'mini-corpus rows wait for their evaluation dataset, and one tokenized otherwise is not used')
    check(not submitted_jobs(root) and not (folder[1] / 'terra-ep299.pth.tar').exists(),
          '--dry_run submits and links nothing')
    result = run('--max_submit', '1')
    jobs = submitted_jobs(root)
    check(result.returncode == 0 and len(jobs) == 1 and jobs[0]['LOAD_TIMESTAMP'] == run_id[1]
          and 'not submitted: --max_submit 1' in result.stdout, '--max_submit caps the jobs of one call')
    check(jobs[0]['ARGS'] == f'-J xhs1022_{run_id[1]}[1]' and jobs[0]['PWD'] == str(HERE)
          and jobs[0]['STDIN'] == '#!/bin/bash' and jobs[0]['COHORT_NAME'] == 'campaign/runs'
          and jobs[0]['EPOCHS'] == '299' and jobs[0]['WRITE_TAG'] == 'terra'
          and jobs[0]['DATASET_FLAGS'] == '--include_xhs1022' and jobs[0]['EVAL_FILES'] == 'auto'
          and jobs[0]['CLUSTERING'] == 'kmeans' and jobs[0]['TERRA_SRC'] == str(terra_src)
          and jobs[0]['TOKENIZED_DATA'] == '' and jobs[0]['RAW_DATA'] == '',
          'a corpus row: job name, folder, job script and settings (its own tokenized data and metadata)')
    link = folder[1] / 'terra-ep299.pth.tar'
    check(link.is_symlink() and os.readlink(link) == 'terra-latest.pth.tar', 'the epoch link to the last checkpoint')
    result = run()
    jobs = submitted_jobs(root)
    check(result.returncode == 0 and len(jobs) == 2 and jobs[1]['LOAD_TIMESTAMP'] == run_id[5]
          and jobs[1]['TOKENIZED_DATA'] == str(eval_paths['mean']) and jobs[1]['RAW_DATA'] == str(silver)
          and states(result.stdout)[1] == 'queued or running',
          'a mini-corpus row reads xhs1022 tokenized with its tokenization and the silver links; the queued job '
          'of row 1 is not submitted again')
    result = run('--select', 'masking_ratio,5', '--dry_run')
    check(result.returncode == 0 and set(states(result.stdout)) == {3, 4, 5}, '--select by category and row number')
    result = run('--select', 'no_such_variant', '--dry_run')
    check(result.returncode != 0 and 'no_such_variant' in result.stderr, '--select refuses unknown names')
    result = run('--dry_run', environment={**env, 'FAKE_BJOBS_FAIL': '1'})
    check(result.returncode != 0 and 'bjobs failed' in result.stderr and 'LSF is down' in result.stderr,
          'a failing bjobs stops the submission')
    write_run(folder[4], corpus, epochs=200)
    result = run('--select', '4', '--dry_run')
    check(result.returncode != 0 and 'trained for 200 epochs' in result.stderr,
          'a run whose last checkpoint is not --epoch is refused')
    (root / 'bjobs.txt').write_text('')  # row 1's job ended without scores: it is to submit again
    result = run('--select', '1', '--artifacts_root', str(root / 'elsewhere'), '--dry_run')
    check(result.returncode != 0 and 'is not below --artifacts_root' in result.stderr,
          'a run folder outside the artifacts root is refused')
    result = subprocess.run([sys.executable, str(HERE / SUBMIT_SCRIPT), '--artifact_folder_path', str(artifact),
                             '--artifacts_root', str(artifacts), '--select', '6'], capture_output=True, text=True,
                            env=env)
    check(result.returncode != 0 and '--terra_src' in result.stderr, 'submitting needs --terra_src')


def test_scripts(root: Path):
    for name in ['test_model_checkpoint.py', 'eval_utils.py', 'summarize_xhs1022_ablation.py',
                 'test_xhs1022_eval.py', 'submit_xhs1022_ablation_eval.py']:
        ast.parse((HERE / name).read_text(), feature_version=(3, 10))
    check(True, 'Python 3.10 grammar of the changed files')
    source = (HERE / 'test_model_checkpoint.py').read_text()
    tree = ast.parse(source)
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module == 'eval_utils'
                for alias in node.names}
    check({'XHS1022_BATCH_IDS', 'XHS1022_DATASET_NAME', 'XHS1022_GROUPS', 'XHS1022_NICHE_KEY',
           'score_niches', 'check_eval_tokenization'} <= imported, 'the script imports the xhs1022 names from eval_utils')
    raw = source.index("params['data']['raw_data_folder_path'] = args.overwrite_raw_data_folder_path")
    check(source.index('if args.aws_run:') < raw < source.index("check_layout(params['data'], logger)"),
          'the metadata folder is replaced whether or not --aws_run is given, before the layout check')
    block = source[source.index('if args.include_xhs1022:'):]
    check(block.index('check_eval_tokenization(params') < block.index('adata = run_inference(')
          and "!= str(trained_tokenized_data_folder_path).rstrip('/')" in block
          and 'trained_tokenized_data_folder_path=trained_tokenized_data_folder_path' in block,
          'xhs1022 from another tokenized dataset than the training data is checked before inference; the scores '
          'record names both')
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
    check('${EXTRA[@]+"${EXTRA[@]}"}' in lsf.read_text(), 'EXTRA_FLAGS reach the command of every element')
    text = lsf.read_text()
    check('RAW_DATA=${RAW_DATA:-}' in text and '--overwrite_raw_data_folder_path "$RAW_DATA"' in text,
          'RAW_DATA reaches the command (empty: the run\'s metadata folder)')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scratch', default=None,
                        help='Folder in which a new temporary folder is made (default: the system temporary folder).')
    cli = parser.parse_args()
    if cli.scratch:
        Path(cli.scratch).mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix='test_xhs1022_eval_', dir=cli.scratch)).resolve()
    test_constants()
    test_score_niches()
    test_leiden_k_grid()
    test_summarize(root)
    test_check_eval_tokenization(root)
    test_submit(root)
    test_scripts(root)
    print(f'\nAll {N_PASS} checks passed.')


if __name__ == '__main__':
    main()
