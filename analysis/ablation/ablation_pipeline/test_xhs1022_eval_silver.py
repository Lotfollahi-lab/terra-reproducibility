"""
Offline tests of prepare_xhs1022_eval_silver.py and datasets/xhs1022_eval_minicorpus.env: synthetic xhs1022 silver
files in two dataset folders (wanted, training and unlabelled batches), the mini-corpus plan derived from
ablation_plan.yaml and a factor file with every column it reads. Needs numpy, pandas, anndata, h5py and pyyaml.

Usage: python test_xhs1022_eval_silver.py [--scratch DIR]   (a new temporary folder is made inside DIR)
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_minicorpus import needed_factor_columns  # noqa: E402
from corpus_ablation_utils import minicorpus_plan  # noqa: E402
from ablation_utils import load_plan  # noqa: E402

N_PASS = 0
GENES = [f'ENSG{i:011d}' for i in range(1, 7)]


def check(condition, message):
    global N_PASS
    if not condition:
        raise AssertionError(f'FAIL {message}')
    N_PASS += 1
    print(f'PASS {message}')


def write_section(path: Path, batch: int, n_cells: int, labelled: bool = True, seed: int = 0):
    rng = np.random.default_rng(seed + batch)
    filter_pass = np.ones(n_cells, dtype=int)
    filter_pass[:2] = 0  # two cells the tokenizer drops (unlabelled, which must not matter)
    labels = np.array([f'niche{label}' for label in rng.integers(0, 3, n_cells)], dtype=object)
    labels[:2] = None
    if not labelled:
        labels[:] = None
    obs = pd.DataFrame({'cell_id': [f'1022_batch{batch}_{i}' for i in range(n_cells)], 'filter_pass': filter_pass,
                        'niche_type': pd.Categorical(labels, categories=['niche0', 'niche1', 'niche2'])},
                       index=[str(i) for i in range(n_cells)])
    var = pd.DataFrame({'ensembl_id': GENES}, index=GENES)
    adata = ad.AnnData(X=sp.csr_matrix(rng.poisson(2.0, size=(n_cells, len(GENES))).astype(np.float32)),
                       obs=obs, var=var, uns={'dataset_id': '1022', 'batch': f'batch{batch}'},
                       obsm={'spatial': rng.normal(size=(n_cells, 2))})
    path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(path)


def setup(root: Path):
    data = root / 'DATASETS'
    for folder, batch, n_cells, labelled in [('xhs1022-1-55b_1p', 0, 20, True), ('xhs1022-1-55b_1p', 1, 15, True),
                                             ('xhs1022-2-55b_1p', 20, 12, True), ('xhs1022-2-55b_1p', 22, 25, True),
                                             ('xhs1022-3-55b_1p', 38, 10, False)]:
        write_section(data / 'silver' / folder / f'part_{batch}.h5ad', batch, n_cells, labelled)
    with open(HERE / 'ablation_plan.yaml') as file:
        plan = minicorpus_plan(yaml.safe_load(file))
    plan_path = root / 'minicorpus_plan.yaml'
    plan_path.write_text(yaml.safe_dump(plan, sort_keys=False))
    tokenizations, _ = load_plan(plan_path)
    columns = needed_factor_columns(tokenizations)
    factors = pd.DataFrame({'gene_id': GENES, 'n_nonzero_cells': [100] * len(GENES),
                            **{column: [1.5] * len(GENES) for column in columns}})
    factor_path = root / 'norm_factors.csv'
    factors.to_csv(factor_path, index=False)
    return data, plan_path, factor_path, columns


def run(data, plan_path, factor_path, *extra):
    return subprocess.run([sys.executable, str(HERE / 'prepare_xhs1022_eval_silver.py'), '--data_directory_path',
                           str(data), '--plan_file_path', str(plan_path), '--norm_factor_file_path', str(factor_path),
                           *extra], capture_output=True, text=True, cwd=HERE)


def test_prepare(root: Path):
    data, plan_path, factor_path, columns = setup(root)
    check(len(columns) >= 5 and 'tie_break_mean' in columns and 'mean' in columns,
          f'the mini-corpus plan reads {len(columns)} factor columns, incl. mean and tie_break_mean')
    result = run(data, plan_path, factor_path, '--batches', '0,1,22')
    check(result.returncode == 0, f'three sections are linked ({result.stderr.strip()[-300:]})')
    folder = data / 'silver' / 'xhs1022_heldout36'
    links = sorted(path.name for path in folder.glob('*.h5ad'))
    check(links == ['1022_batch0.h5ad', '1022_batch1.h5ad', '1022_batch22.h5ad']
          and all((folder / name).is_symlink() for name in links), 'one link per section, named by section')
    check((folder / '1022_batch22.h5ad').resolve() == (data / 'silver' / 'xhs1022-2-55b_1p' / 'part_22.h5ad').resolve(),
          'links point at the corpus silver files')
    record = json.loads((folder / 'xhs1022_eval_silver.json').read_text())
    check(record['n_sections'] == 3 and record['n_cells'] == 18 + 13 + 23
          and record['sections']['1022_batch0']['n_labelled'] == 18 and record['factor_columns_checked'] == columns,
          'record: sections, the cells that pass the filter (all labelled), the factor columns')
    result = run(data, plan_path, factor_path, '--batches', '0,1,22')
    check(result.returncode == 0 and 'is complete' in result.stdout, 'a complete folder is only reported')

    result = run(data, plan_path, factor_path, '--batches', '0,1,22,23', '--overwrite')
    check(result.returncode != 0 and "1022_batch23" in result.stderr, 'a missing section is refused')
    result = run(data, plan_path, factor_path, '--batches', '0,38', '--overwrite')
    check(result.returncode != 0 and 'without a niche_type label' in result.stderr, 'unlabelled cells are refused')
    factors = pd.read_csv(factor_path)
    factors.loc[2, 'mean'] = np.nan
    bad_path = root / 'norm_factors_bad.csv'
    factors.to_csv(bad_path, index=False)
    result = run(data, plan_path, bad_path, '--batches', '0,1,22', '--overwrite')
    check(result.returncode != 0 and 'NaN values' in result.stderr and GENES[2] in result.stderr,
          'a probed gene without a finite positive factor is refused')
    check(sorted(path.name for path in folder.glob('*.h5ad')) == links,
          'refused runs leave the folder as it was (checks before writing)')
    (folder / 'xhs1022_eval_silver.json').unlink()
    result = run(data, plan_path, factor_path, '--batches', '0,1,22')
    check(result.returncode != 0 and 'incomplete run' in result.stderr, 'an incomplete folder needs --overwrite')
    result = run(data, plan_path, factor_path, '--batches', '0,1,22', '--overwrite')
    check(result.returncode == 0 and (folder / 'xhs1022_eval_silver.json').is_file(), '--overwrite rebuilds it')


def test_env(root: Path):
    env = HERE / 'datasets' / 'xhs1022_eval_minicorpus.env'
    check(subprocess.run(['bash', '-n', str(env)]).returncode == 0, 'bash -n of the env file')
    out = subprocess.run(['bash', '-c', 'set -euo pipefail; cd "$1" && source datasets/xhs1022_eval_minicorpus.env && '
                          'echo "$EXPERIMENT_TAG|$DATASET_NAME|$EVAL_GENE_SET|$PLAN_FILE_PATH|$NORM_FACTOR_FILE_PATH|'
                          '$GCRD_CONSTANTS|$CODE_PATH|$ARTIFACT_FOLDER_PATH"', 'bash', str(HERE)],
                         capture_output=True, text=True)
    values = out.stdout.strip().split('|')
    check(out.returncode == 0 and values[:3] == ['corpus0p1xhs1022mini', 'xhs1022_heldout36', 'all_genes'],
          'the env file sources cleanly under set -euo pipefail before the folder exists')
    check(values[3].endswith('/corpus0p1_ablation/minicorpus/minicorpus_plan.yaml')
          and values[4].endswith('/tokenizer/hst_corpus_110m_train_sub0p1pct_knn10_norm_factors.csv')
          and values[5] == '151.1754621380761 0.04705053555567159'
          and values[6] == '/nfs/team361/sb75/terra_corpus_ablation' and values[7].endswith('/eval_xhs1022/tokenization'),
          "the mini-corpus's plan, factor copy, gcrd constants and pinned code; its own artifact folder")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scratch', default=None)
    cli = parser.parse_args()
    if cli.scratch:
        Path(cli.scratch).mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix='test_xhs1022_eval_silver_', dir=cli.scratch)).resolve()
    test_prepare(root)
    test_env(root)
    print(f'\nAll {N_PASS} checks passed.')


if __name__ == '__main__':
    main()
