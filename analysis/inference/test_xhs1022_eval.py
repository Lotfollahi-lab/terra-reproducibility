"""
Offline tests of the ablation evaluation set xhs1022 (test_model_checkpoint.py --include_xhs1022,
eval_utils.score_niches, summarize_xhs1022_ablation.py, DATASET_FLAGS of test_model_checkpoint_epochs.lsf). Needs
numpy, pandas, anndata and scikit-learn (no TERRA, torch or GPU).

Usage: python test_xhs1022_eval.py [--scratch DIR]
"""

import argparse
import ast
import json
import shutil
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
          and eval_utils.XHS1022_NICHE_KEY == 'niche_type' and eval_utils.XHS1022_DATASET_NAME == 'xhs1022-55b_1p',
          'groups, label key and dataset name')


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
    check(all(isinstance(score['clustering'], dict) for score in scores), 'a clustering record per scope')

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


def write_manifest(root: Path, rows):
    columns = ['index', 'run_id', 'run_name', 'variant', 'category', 'label', 'replicate', 'seed', 'code_version',
               'config_file_path', 'run_folder_path', 'eval_folder_path', 'source']
    lines = ['\t'.join(columns)]
    for index, (variant, category, label, replicate) in enumerate(rows, start=1):
        run_id = f'{variant}_rep{replicate}_abcdef{index:02d}'
        values = {'index': index, 'run_id': run_id, 'run_name': f'{variant}_rep{replicate}', 'variant': variant,
                  'category': category, 'label': label, 'replicate': replicate, 'seed': 1000 * replicate,
                  'code_version': 'terra x', 'config_file_path': root / 'configs' / f'{run_id}.yaml',
                  'run_folder_path': root / 'runs' / run_id, 'eval_folder_path': root / 'eval' / run_id,
                  'source': 'corpus'}
        lines.append('\t'.join(str(values[column]) for column in columns))
    (root / 'manifest.tsv').write_text('\n'.join(lines) + '\n')
    return [dict(zip(columns, line.split('\t'))) for line in lines[1:]]


def write_scores(run_folder: Path, values):
    """values: scope -> (NMI, ARI)."""
    run_folder.mkdir(parents=True, exist_ok=True)
    (run_folder / 'training_complete').write_text('trained\n')
    scores = [{'scope': scope, 'n_cells': 100, 'n_labels': 20, 'cluster_key': 'neighborhood_emb_kmeans_k20',
               'NMI': nmi, 'ARI': ari} for scope, (nmi, ari) in values.items()]
    (run_folder / 'ep299_xhs1022-55b_1p_niche_scores.json').write_text(json.dumps(
        {'dataset': 'xhs1022-55b_1p', 'clustering': 'kmeans', 'scores': scores}))


def test_summarize(root: Path):
    artifact = root / 'artifacts' / 'campaign'
    artifact.mkdir(parents=True)
    rows = write_manifest(artifact, [('base', 'base', 'Base', 1), ('03_mask', 'masking_ratio', '0.3', 1),
                                     ('08_mask', 'masking_ratio', '0.8', 1), ('base', 'base', 'Base', 2),
                                     ('03_mask', 'masking_ratio', '0.3', 2), ('no_metatk', 'metatoken', 'None', 1)])
    write_scores(Path(rows[0]['run_folder_path']), {'all': (0.50, 0.30), 'psoriasis': (0.55, 0.35),
                                                    'eczema': (0.45, 0.25)})
    write_scores(Path(rows[3]['run_folder_path']), {'all': (0.54, 0.34), 'psoriasis': (0.57, 0.37),
                                                    'eczema': (0.47, 0.27)})
    write_scores(Path(rows[1]['run_folder_path']), {'all': (0.60, 0.40), 'psoriasis': (0.61, 0.41),
                                                    'eczema': (0.59, 0.39)})
    Path(rows[2]['run_folder_path']).mkdir(parents=True)  # trained, not evaluated
    (Path(rows[2]['run_folder_path']) / 'training_complete').write_text('trained\n')
    result = subprocess.run([sys.executable, str(HERE / 'summarize_xhs1022_ablation.py'), '--artifact_folder_path',
                             str(artifact)], capture_output=True, text=True)
    check(result.returncode == 0, f'the summary runs ({result.stderr.strip()[-300:]})')
    output = artifact / 'eval_xhs1022'
    runs = pd.read_csv(output / 'runs.tsv', sep='\t')
    variants = pd.read_csv(output / 'variants.tsv', sep='\t')
    status = pd.read_csv(output / 'status.tsv', sep='\t')
    check(len(runs) == 9 and set(runs['scope']) == {'all', 'psoriasis', 'eczema'}, 'three scopes per evaluated run')
    base_all = variants[(variants['variant'] == 'base') & (variants['scope'] == 'all')].iloc[0]
    check(base_all['n'] == 2 and abs(base_all['NMI_mean'] - 0.52) < 1e-9
          and abs(base_all['NMI_sd'] - np.std([0.50, 0.54], ddof=1)) < 1e-9 and base_all['NMI_diff_to_base'] == 0,
          'base: n, mean, sd over replicates and a zero difference')
    mask_eczema = variants[(variants['variant'] == '03_mask') & (variants['scope'] == 'eczema')].iloc[0]
    check(mask_eczema['n'] == 1 and np.isnan(mask_eczema['ARI_sd'])
          and abs(mask_eczema['ARI_diff_to_base'] - (0.39 - 0.26)) < 1e-9,
          'a variant with one replicate: no sd, difference to the base mean of the same scope')
    check(list(variants[variants['scope'] == 'all']['variant']) == ['base', '03_mask'],
          'variants in the manifest order, base first, scope all first')
    check(status['state'].value_counts().to_dict() == {'evaluated': 3, 'trained, not evaluated': 1,
                                                        'not trained': 2}, 'state of every manifest row')
    check('trained, not evaluated: row 3 08_mask_rep1' in result.stdout and 'Rows: evaluated: 3' in result.stdout,
          'rows that are not evaluated are printed')
    result = subprocess.run([sys.executable, str(HERE / 'summarize_xhs1022_ablation.py'), '--artifact_folder_path',
                             str(artifact), '--categories', 'metatoken'], capture_output=True, text=True)
    check(result.returncode == 0 and '03_mask' not in result.stdout and 'base' in result.stdout,
          '--categories filters the printed tables (the base stays)')


def test_scripts():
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
    check("'--include_xhs1022'" in source.replace('"', "'") and "'--cache_adata'" in source.replace('"', "'")
          and 'write_to_disk=args.cache_adata' in source and '_niche_scores.json' in source,
          'the option, the adata switch and the scores record')
    lsf = HERE / 'test_model_checkpoint_epochs.lsf'
    check(subprocess.run(['bash', '-n', str(lsf)]).returncode == 0, 'bash -n of the job script')
    line = next(line for line in lsf.read_text().splitlines() if line.startswith('read -ra DATASETS'))
    for flags, expected in [('', '6 --include_xhs49 --include_chr78'), ('--include_xhs1022', '1 --include_xhs1022 '
                                                                                            '--include_xhs1022')]:
        out = subprocess.run(['bash', '-c', f'DATASET_FLAGS="{flags}"; {line}; echo "${{#DATASETS[@]}} '
                              '${DATASETS[0]} ${DATASETS[${#DATASETS[@]}-1]}"'],
                             capture_output=True, text=True).stdout.strip()
        check(out == expected, f'DATASET_FLAGS={flags!r}: {out}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scratch', default=None)
    cli = parser.parse_args()
    root = Path(cli.scratch or tempfile.mkdtemp(prefix='test_xhs1022_eval_')).resolve()
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    test_constants()
    test_score_niches()
    test_summarize(root)
    test_scripts()
    print(f'\nAll {N_PASS} checks passed.')


if __name__ == '__main__':
    main()
