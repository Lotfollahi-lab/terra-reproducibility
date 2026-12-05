"""
Offline tests of the ablation evaluation set xhs1022 (test_model_checkpoint.py --include_xhs1022,
eval_utils.score_niches / leiden_k_grid, summarize_xhs1022_ablation.py, DATASET_FLAGS / EXTRA_FLAGS of
test_model_checkpoint_epochs.lsf). Needs numpy, pandas, anndata, scikit-learn and scanpy (no TERRA, torch or GPU);
the real-Leiden check runs only if scanpy's leiden backend is installed.

Usage: python test_xhs1022_eval.py [--scratch DIR]   (a new temporary folder is made inside DIR; nothing is deleted)
"""

import argparse
import ast
import json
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


def write_scores(run_folder: Path, values, clustering='kmeans', legacy=False, trained=True, k_grid=None):
    """values: scope -> (NMI, ARI); k_grid: scope -> (NMI mean, ARI mean)."""
    run_folder.mkdir(parents=True, exist_ok=True)
    if trained:
        (run_folder / 'training_complete').write_text('trained\n')
    scores = []
    for scope, (nmi, ari) in values.items():
        score = {'scope': scope, 'n_cells': 100, 'n_labels': 20, 'cluster_key': 'neighborhood_emb_kmeans_k20',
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
                                     ('mean', 'normalization_full', 'Mean', 1, 'minicorpus')])  # 8 trained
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
    result = subprocess.run([sys.executable, str(HERE / 'summarize_xhs1022_ablation.py'), '--artifact_folder_path',
                             str(artifact)], capture_output=True, text=True)
    check(result.returncode == 0, f'the summary runs ({result.stderr.strip()[-300:]})')
    output = artifact / 'eval_xhs1022'
    runs = pd.read_csv(output / 'runs.tsv', sep='\t')
    variants = pd.read_csv(output / 'variants.tsv', sep='\t')
    status = pd.read_csv(output / 'status.tsv', sep='\t')
    check(len(runs) == 12 and set(runs['run_id'].str.split('_rep').str[0]) == {'base', '03_mask'},
          'four finished k-means runs x three scopes; the legacy file is read, leiden scores and unfinished runs '
          'are not')
    check({'NMI_k3', 'ARI_k5', 'NMI_kgrid', 'ARI_kgrid', 'kgrid_n_matched'} <= set(runs.columns)
          and runs['NMI_kgrid'].notna().sum() == 6, 'k-grid means and per-k scores in runs.tsv (where recorded)')
    state = dict(zip(status['index'], status['state']))
    check(state == {1: 'evaluated', 2: 'evaluated', 3: 'trained, not evaluated', 4: 'evaluated', 5: 'evaluated',
                    6: 'not trained', 7: 'evaluated before training finished', 8: 'not evaluable (mini-corpus)'},
          'the state of every manifest row')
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
    check(list(variants[variants['scope'] == 'all']['variant']) == ['base', '03_mask'],
          'variants in the manifest order, base first, scope all first')
    check('trained, not evaluated: row 3 08_mask_rep1' in result.stdout
          and 'evaluated before training finished (scores of an unfinished checkpoint): row 7' in result.stdout
          and 'Leiden k-grid, mean over k' in result.stdout and 'k-means, k = number' in result.stdout,
          'pending rows, unfinished scores and both metric blocks are printed')
    check('row 8' not in result.stdout.split('Rows per category:')[1].split('\n', 2)[-1]
          or 'trained, not evaluated: row 8' not in result.stdout, 'mini-corpus rows are not listed as pending')
    result = subprocess.run([sys.executable, str(HERE / 'summarize_xhs1022_ablation.py'), '--artifact_folder_path',
                             str(artifact), '--categories', 'metatoken'], capture_output=True, text=True)
    check(result.returncode == 0 and '03_mask' not in result.stdout.split('Rows per category:')[0]
          and 'not trained: row 6 no_metatk_rep1' in result.stdout,
          '--categories filters the tables and lists the rows not trained of those categories')
    result = subprocess.run([sys.executable, str(HERE / 'summarize_xhs1022_ablation.py'), '--artifact_folder_path',
                             str(artifact), '--clustering', 'leiden'], capture_output=True, text=True)
    check(result.returncode == 0 and pd.read_csv(output / 'runs.tsv', sep='\t')['run_id'].tolist()
          == ['08_mask_rep1_abcdef03'], '--clustering leiden reads only the leiden scores')


def test_scripts(root: Path):
    for name in ['test_model_checkpoint.py', 'eval_utils.py', 'summarize_xhs1022_ablation.py',
                 'test_xhs1022_eval.py']:
        ast.parse((HERE / name).read_text(), feature_version=(3, 10))
    check(True, 'Python 3.10 grammar of the changed files')
    source = (HERE / 'test_model_checkpoint.py').read_text()
    tree = ast.parse(source)
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module == 'eval_utils'
                for alias in node.names}
    check({'XHS1022_BATCH_IDS', 'XHS1022_DATASET_NAME', 'XHS1022_GROUPS', 'XHS1022_NICHE_KEY',
           'score_niches'} <= imported, 'the script imports the xhs1022 names from eval_utils')
    flat = source.replace('"', "'")
    check("'--include_xhs1022'" in flat and "'--cache_adata'" in flat and "'--leiden_k_grid'" in flat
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
    test_scripts(root)
    print(f'\nAll {N_PASS} checks passed.')


if __name__ == '__main__':
    main()
