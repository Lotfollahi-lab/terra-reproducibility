"""
Offline tests of prepare_xhs1022_eval_silver.py and datasets/xhs1022_eval_minicorpus.env: synthetic xhs1022 silver
files in three dataset folders (wanted, training and unlabelled batches; sections whose kept cells store zeros in X,
with CSR and with CSC storage; a dense X; a kept cell without a gene of the token dictionary; a section in two silver
files; a gene with counts in a few cells), the mini-corpus plan derived from ablation_plan.yaml, a factor file with
every column it reads, the token dictionary, the mini-corpus build record and test set records of a scored corpus row.
Also checks the commands of FARM_minicorpus.md: one line each, and the exports hold what is run from them.
Needs numpy, scipy, pandas, anndata, h5py, pyyaml and bash.

Usage: python test_xhs1022_eval_silver.py [--scratch DIR]   (a new temporary folder is made inside DIR)
"""

import argparse
import ast
import hashlib
import json
import pickle
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import anndata as ad
import h5py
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
GENES = [f'ENSG{i:011d}' for i in range(1, 7)]  # genes of the token dictionary with counts in every section
FILLED_GENE = 'ENSG00000000007'  # a gene of the token dictionary with counts only where a section puts them
OTHER_GENE = 'ENSG00000099999'  # probed, but not in the token dictionary
VAR_GENES = GENES + [FILLED_GENE, OTHER_GENE]
FILLED_COLUMN = VAR_GENES.index(FILLED_GENE)
MINICORPUS_NAME = 'hst_corpus_110m_train_sub0p1pct_knn10'
EVAL_NAME = 'xhs1022_heldout36'
# Sections with explicit zeros stored in their kept cells: (cell, gene column) pairs (cell 1 of every section, which
# the filter drops, stores one more)
STORED_ZEROS = {2: ((3, FILLED_COLUMN), (4, FILLED_COLUMN), (7, FILLED_COLUMN)),
                3: ((2, FILLED_COLUMN), (5, FILLED_COLUMN))}
# Commands of FARM_minicorpus.md: every one starts with RUNBOOK_PREFIX, and an export is 'E=<folder> && mkdir -p $E
# && git archive <ref> <paths> | tar -x -C $E'. The scoring scripts run from the export of SCORING_REF.
RUNBOOK_PREFIX = 'cd /nfs/team361/sb75/terra-reproducibility && git fetch origin'
RUNBOOK_EXPORT = re.compile(r'E=(\S+) && mkdir -p \$E && git archive (\S+) ([^|]+?) \| tar -x -C \$E ')
SCORING_REF = 'origin/review/xhs1022-eval'
SCORING_SCRIPTS = re.compile(r'\b(submit_xhs1022_ablation_eval|summarize_xhs1022_ablation|test_model_checkpoint)\.py\b')
IMPORT_CHECK = 'test_model_checkpoint.py --help'


def check(condition, message):
    global N_PASS
    if not condition:
        raise AssertionError(f'FAIL {message}')
    N_PASS += 1
    print(f'PASS {message}')


def write_section(path: Path, batch: int, n_cells: int, labelled: bool = True, filled_cells=(),
                  no_vocabulary_cells=(), csc: bool = False, dense: bool = False, extras: bool = False):
    """
    A synthetic xhs1022 silver file. Cells 0 and 1 fail the filter (unlabelled; cell 0 has no counts and cell 1 stores
    a zero, which must not matter); counts in GENES (at least one per cell) and OTHER_GENE; FILLED_GENE counts in
    `filled_cells`; `no_vocabulary_cells` count only OTHER_GENE; the zeros of STORED_ZEROS[batch] are stored in X
    (CSR, CSC with `csc`; a dense X with `dense` stores none).
    """
    rng = np.random.default_rng(batch)
    filter_pass = np.ones(n_cells, dtype=int)
    filter_pass[:2] = 0
    labels = np.array([f'niche{label}' for label in rng.integers(0, 3, n_cells)], dtype=object)
    labels[:2] = None
    if not labelled:
        labels[:] = None
    obs = pd.DataFrame({'cell_id': [f'1022_batch{batch}_{i}' for i in range(n_cells)], 'filter_pass': filter_pass,
                        'niche_type': pd.Categorical(labels, categories=['niche0', 'niche1', 'niche2'])},
                       index=[str(i) for i in range(n_cells)])
    counts = np.zeros((n_cells, len(VAR_GENES)), dtype=np.float32)
    counts[:, :len(GENES)] = rng.poisson(2.0, size=(n_cells, len(GENES)))
    counts[:, 0] += 1
    counts[:, VAR_GENES.index(OTHER_GENE)] = rng.poisson(1.0, n_cells)
    counts[list(filled_cells), FILLED_COLUMN] = 3
    for cell in no_vocabulary_cells:
        counts[cell] = 0
        counts[cell, VAR_GENES.index(OTHER_GENE)] = 2
    counts[0] = 0
    zeros = [(1, FILLED_COLUMN), *STORED_ZEROS.get(batch, ())]
    assert all(counts[cell, column] == 0 for cell, column in zeros)
    rows, columns = np.nonzero(counts)
    x = sp.csr_matrix((np.concatenate([counts[rows, columns], np.zeros(len(zeros), dtype=np.float32)]),
                       (np.concatenate([rows, [cell for cell, _ in zeros]]),
                        np.concatenate([columns, [column for _, column in zeros]]))), shape=counts.shape)
    x.sum_duplicates()
    var = pd.DataFrame({'ensembl_id': VAR_GENES}, index=VAR_GENES)
    uns = {'dataset_id': '1022', 'batch': f'batch{batch}'}
    obsm = {'spatial': rng.normal(size=(n_cells, 2))}
    adata = ad.AnnData(X=x.toarray() if dense else (x.tocsc() if csc else x), obs=obs, var=var, uns=uns, obsm=obsm)
    if extras:  # elements the tokenizer does not read: kept in uns/obsm, left out of copies (layers, obsp)
        adata.uns['condition'] = {'note': 'synthetic'}
        adata.obsm['X_extra'] = rng.normal(size=(n_cells, 3))
        adata.layers['counts'] = x.copy()
        adata.obsp['spatial_connectivities'] = sp.identity(n_cells, format='csr')
    path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(path)


def stored_zeros_in_file(path: Path) -> int:
    with h5py.File(path, 'r') as file:
        return int(np.count_nonzero(file['X']['data'][:] == 0))


def factor_table(columns: list, n_nonzero_cells: dict | None = None) -> pd.DataFrame:
    n_nonzero_cells = n_nonzero_cells or {}
    return pd.DataFrame({'gene_id': VAR_GENES,
                         'n_nonzero_cells': [n_nonzero_cells.get(gene, 100) for gene in VAR_GENES],
                         **{column: [1.5] * len(VAR_GENES) for column in columns}})


def write_build_record(paths: dict, factor_path: Path, filled: dict | None = None):
    """The mini-corpus build record (minicorpus_provenance.json) as build_minicorpus.py writes its factor entries."""
    folder = paths['data'] / 'silver' / MINICORPUS_NAME
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'minicorpus_provenance.json').write_text(json.dumps({
        'format': 'terra_minicorpus_v1', 'minicorpus_name': MINICORPUS_NAME,
        'norm_factors': {'copy': str(factor_path), 'copy_sha256': hashlib.sha256(factor_path.read_bytes()).hexdigest(),
                         'filled_value': 1.0 if filled else None, 'filled': filled or {}}}))


def write_test_set(path: Path, batch_counts: dict) -> Path:
    """A test set record of test_model_checkpoint.py (the fields this script reads)."""
    path.write_text(json.dumps({'format': 'terra_eval_test_set_v1', 'dataset': 'xhs1022-55b_1p',
                                'n_cells': sum(batch_counts.values()), 'batch_counts': batch_counts}))
    return path


def setup(root: Path):
    data = root / 'DATASETS'
    silver = data / 'silver'
    for folder, name, batch, n_cells, options in [
            ('xhs1022-1-55b_1p', 'part_0', 0, 20, {}),
            ('xhs1022-1-55b_1p', 'part_1', 1, 15, {'filled_cells': (4, 9)}),
            ('xhs1022-1-55b_1p', 'part_2', 2, 18, {'extras': True}),
            ('xhs1022-3-55b_1p', 'part_3', 3, 16, {'csc': True}),
            ('xhs1022-3-55b_1p', 'part_4', 4, 12, {'no_vocabulary_cells': (5,)}),
            ('xhs1022-3-55b_1p', 'part_6', 6, 14, {'dense': True}),
            ('xhs1022-1-55b_1p', 'part_5', 5, 10, {}),  # one section in two silver files
            ('xhs1022-2-55b_1p', 'part_5b', 5, 11, {}),
            ('xhs1022-2-55b_1p', 'part_20', 20, 12, {}),
            ('xhs1022-2-55b_1p', 'part_22', 22, 25, {}),
            ('xhs1022-3-55b_1p', 'part_38', 38, 10, {'labelled': False}),
            # The unsplit dataset folder (bronze-to-silver output) next to the corpus parts: not read by default
            ('xhs1022-55b_1p', 'adata_batch0', 0, 20, {})]:
        write_section(silver / folder / f'{name}.h5ad', batch, n_cells, **options)
    with open(HERE / 'ablation_plan.yaml') as file:
        plan = minicorpus_plan(yaml.safe_load(file))
    plan_path = root / 'minicorpus_plan.yaml'
    plan_path.write_text(yaml.safe_dump(plan, sort_keys=False))
    tokenizations, _ = load_plan(plan_path)
    columns = needed_factor_columns(tokenizations)
    factor_path = root / 'norm_factors.csv'
    factor_table(columns).to_csv(factor_path, index=False)
    token_dictionary_path = data / 'tokenizer' / 'token_dictionary_homo_sapiens.pkl'
    token_dictionary_path.parent.mkdir(parents=True)
    token_dictionary_path.write_bytes(pickle.dumps({'<pad>': 0, '<mask>': 1, '<cls>': 2, 'spt_batch': 3,
                                                    **{gene: 4 + i for i, gene in enumerate(GENES + [FILLED_GENE])}}))
    paths = {'data': data, 'plan': plan_path, 'factors': factor_path, 'token_dictionary': token_dictionary_path}
    write_build_record(paths, factor_path)
    return paths, columns


def run(paths: dict, *extra, factors: Path | None = None):
    return subprocess.run([sys.executable, str(HERE / 'prepare_xhs1022_eval_silver.py'), '--data_directory_path',
                           str(paths['data']), '--plan_file_path', str(paths['plan']), '--norm_factor_file_path',
                           str(factors or paths['factors']), '--token_dictionary_file_path',
                           str(paths['token_dictionary']), '--minicorpus_name', MINICORPUS_NAME, *extra],
                          capture_output=True, text=True, cwd=HERE)


def test_prepare(root: Path) -> dict:
    paths, columns = setup(root)
    data = paths['data']
    silver = data / 'silver'
    folder = silver / EVAL_NAME
    record_path = folder / 'xhs1022_eval_silver.json'
    check(len(columns) >= 5 and 'tie_break_mean' in columns and 'mean' in columns,
          f'the mini-corpus plan reads {len(columns)} factor columns, incl. mean and tie_break_mean')
    check(stored_zeros_in_file(silver / 'xhs1022-1-55b_1p' / 'part_0.h5ad') == 1
          and stored_zeros_in_file(silver / 'xhs1022-1-55b_1p' / 'part_2.h5ad') == 4
          and stored_zeros_in_file(silver / 'xhs1022-3-55b_1p' / 'part_3.h5ad') == 3,
          'synthetic sections store zeros in X (CSR and CSC), one of them in a cell the filter drops')

    result = run(paths, '--batches', '0,1,22')
    check(result.returncode == 0, f'three sections are linked ({result.stderr.strip()[-300:]})')
    check(json.loads(record_path.read_text())['sections']['1022_batch0']['file'].endswith(
              'xhs1022-1-55b_1p/part_0.h5ad'),
          'the default --folder_glob reads the corpus part folders, not the unsplit folder xhs1022-55b_1p')
    links = sorted(path.name for path in folder.glob('*.h5ad'))
    check(links == ['1022_batch0.h5ad', '1022_batch1.h5ad', '1022_batch22.h5ad']
          and all((folder / name).is_symlink() for name in links), 'one link per section, named by section')
    check((folder / '1022_batch22.h5ad').resolve() == (silver / 'xhs1022-2-55b_1p' / 'part_22.h5ad').resolve(),
          'links point at the corpus silver files')
    record = json.loads(record_path.read_text())
    check(record['n_sections'] == 3 and record['n_cells'] == 18 + 13 + 23
          and record['sections']['1022_batch0']['n_labelled'] == 18 and record['factor_columns_checked'] == columns,
          'record: sections, the cells that pass the filter (all labelled), the factor columns')
    sections = record['sections'].values()
    check(record['format'] == 'terra_xhs1022_eval_silver_v2' and record['n_links'] == 3 and record['n_copies'] == 0
          and all(section['mode'] == 'link' and section['n_stored_zeros_removed'] == 0
                  and section['n_cells_without_vocabulary_gene'] == 0 and section['n_filled_gene_cells'] == 0
                  for section in sections)
          and record['filled_genes'] == [] and record['reference_test_set'] is None
          and record['token_dictionary_file_path'] == str(paths['token_dictionary'].resolve())
          and record['minicorpus_provenance_file_path'].endswith(f'{MINICORPUS_NAME}/minicorpus_provenance.json'),
          "record: links only (the zero stored in a cell the filter drops does not count), no cell without a "
          "vocabulary gene, no filled genes, the token dictionary and the mini-corpus build record")
    result = run(paths, '--batches', '0,1,22')
    check(result.returncode == 0 and 'is complete' in result.stdout, 'a complete folder is only reported')

    # Refusals, all before anything is written
    result = run(paths, '--batches', '0,1,22,23', '--overwrite')
    check(result.returncode != 0 and "1022_batch23" in result.stderr, 'a missing section is refused')
    result = run(paths, '--batches', '0,38', '--overwrite')
    check(result.returncode != 0 and 'without a niche_type label' in result.stderr, 'unlabelled cells are refused')
    result = run(paths, '--batches', '0,5', '--overwrite')
    check(result.returncode != 0 and 'sections in several files' in result.stderr and '1022_batch5' in result.stderr,
          'a section in two silver files is refused')
    result = run(paths, '--batches', '0,4', '--overwrite')
    check(result.returncode != 0 and 'no detected gene of the token dictionary' in result.stderr
          and "'1022_batch4': 1" in result.stderr,
          'a kept cell with counts only in a gene outside the token dictionary is refused')
    bad_counts = {'1022_batch0': 18, '1022_batch1': 12, '1022_batch22': 23}
    result_count = run(paths, '--batches', '0,1,22', '--overwrite', '--reference_test_set_file_path',
                       str(write_test_set(root / 'test_set_bad_count.json', bad_counts)))
    result_section = run(paths, '--batches', '0,1,22', '--overwrite', '--reference_test_set_file_path',
                         str(write_test_set(root / 'test_set_bad_section.json',
                                            {'1022_batch0': 18, '1022_batch1': 13, '1022_batch22': 23,
                                             '1022_batch2': 16})))
    check(result_count.returncode != 0 and 'differ from the cells of the reference test set' in result_count.stderr
          and '1022_batch1: 13 here, 12 there' in result_count.stderr
          and result_section.returncode != 0 and '1022_batch2: none here, 16 there' in result_section.stderr,
          'a reference test set with other cells in a section, or another section, is refused')
    factors = pd.read_csv(paths['factors'])
    factors.loc[2, 'mean'] = np.nan
    bad_path = root / 'norm_factors_bad.csv'
    factors.to_csv(bad_path, index=False)
    result = run(paths, '--batches', '0,1,22', '--overwrite', factors=bad_path)
    check(result.returncode != 0 and 'is not the factor copy the mini-corpus was tokenized with' in result.stderr,
          'a factor file other than the copy of the mini-corpus build record (sha256) is refused')
    write_build_record(paths, bad_path)
    result = run(paths, '--batches', '0,1,22', '--overwrite', factors=bad_path)
    check(result.returncode != 0 and 'NaN values' in result.stderr and GENES[2] in result.stderr,
          'a probed gene without a finite positive factor is refused')
    write_build_record(paths, paths['factors'])
    result = run(paths, '--batches', '0,1,22', '--overwrite', '--minicorpus_name', 'other_minicorpus')
    check(result.returncode != 0 and 'No mini-corpus build record' in result.stderr,
          'a mini-corpus without a build record is refused')
    result = subprocess.run([sys.executable, str(HERE / 'prepare_xhs1022_eval_silver.py'), '--data_directory_path',
                             str(data), '--plan_file_path', str(paths['plan']), '--norm_factor_file_path',
                             str(paths['factors']), '--minicorpus_name', MINICORPUS_NAME],
                            capture_output=True, text=True, cwd=HERE)
    check(result.returncode == 2 and '--token_dictionary_file_path' in result.stderr,
          'the token dictionary is a required argument')
    check(sorted(path.name for path in folder.glob('*.h5ad')) == links
          and json.loads(record_path.read_text()) == record,
          'refused runs leave the folder as it was (checks before writing)')

    record_path.unlink()
    result = run(paths, '--batches', '0,1,22')
    check(result.returncode != 0 and 'incomplete run' in result.stderr, 'an incomplete folder needs --overwrite')
    result = run(paths, '--batches', '0,1,22', '--overwrite')
    check(result.returncode == 0 and record_path.is_file(), '--overwrite rebuilds it')
    old_record = {**json.loads(record_path.read_text()), 'format': 'terra_xhs1022_eval_silver_v1'}
    record_path.write_text(json.dumps(old_record))
    result = run(paths, '--batches', '0,1,22')
    check(result.returncode != 0 and 'older version of this script' in result.stderr,
          'a folder of an older version of this script (without the checks of X) needs --overwrite')

    # Stored zeros in kept cells: cleaned copies (CSR and CSC sources); X read in blocks of 5 stored entries (one row)
    good_counts = {'1022_batch0': 18, '1022_batch1': 13, '1022_batch2': 16, '1022_batch3': 14, '1022_batch6': 12,
                   '1022_batch22': 23}
    reference_path = write_test_set(root / 'test_set.json', good_counts)
    result = run(paths, '--batches', '0-3,6,22', '--overwrite', '--chunk_entries', '5',
                 '--reference_test_set_file_path', str(reference_path))
    check(result.returncode == 0 and 'cells agree' in result.stdout
          and '1022_batch2: wrote a cleaned copy (3 stored zeros removed).' in result.stdout,
          f'six sections, two of them with stored zeros in kept cells, one with a dense X '
          f'({result.stderr.strip()[-300:]})')
    copies = {'1022_batch2': silver / 'xhs1022-1-55b_1p' / 'part_2.h5ad',
              '1022_batch3': silver / 'xhs1022-3-55b_1p' / 'part_3.h5ad'}
    check(all((folder / f'{section}.h5ad').is_file() and not (folder / f'{section}.h5ad').is_symlink()
              for section in copies)
          and all((folder / f'{section}.h5ad').is_symlink()
                  for section in ['1022_batch0', '1022_batch1', '1022_batch6', '1022_batch22'])
          and not list(folder.glob('.*.tmp')),
          'sections whose kept cells store zeros get a copy (no temporary file left), the others a link')
    record = json.loads(record_path.read_text())
    sections = record['sections']
    check(record['n_copies'] == 2 and record['n_links'] == 4 and record['n_stored_zeros_removed'] == 5
          and [sections[s]['mode'] for s in good_counts] == ['link', 'link', 'copy', 'copy', 'link', 'link']
          and [sections[s]['n_stored_zeros_removed'] for s in good_counts] == [0, 0, 3, 2, 0, 0]
          and [sections[s]['n_cells'] for s in good_counts] == list(good_counts.values())
          and sections['1022_batch2']['not_copied'] == ['layers', 'obsp']
          and sections['1022_batch3']['not_copied'] == []
          and sections['1022_batch2']['file'] == str(copies['1022_batch2'].resolve())
          and record['reference_test_set'] == {'file': str(reference_path.resolve()), 'n_cells': 96},
          'record: mode, stored zeros removed (kept cells only, counted in blocks; none in a dense X), cells, '
          'elements not copied, the reference test set')
    x_ok = other_ok = True
    for section, source_path in copies.items():
        source, copy = ad.read_h5ad(source_path), ad.read_h5ad(folder / f'{section}.h5ad')
        kept = np.flatnonzero(source.obs['filter_pass'].to_numpy() == 1)
        x = copy.X
        x_ok &= (sp.issparse(x) and x.format == 'csr' and x.has_canonical_format
                 and int(np.count_nonzero(x.data == 0)) == 0 and x.shape == (len(kept), len(VAR_GENES))
                 and np.array_equal(x.toarray(), sp.csr_matrix(source.X)[kept].toarray()))
        other_ok &= (copy.obs_names.tolist() == source.obs_names[kept].tolist()
                     and copy.obs.columns.tolist() == source.obs.columns.tolist()
                     and all(copy.obs[column].astype(str).tolist() == source.obs[column].iloc[kept].astype(str).tolist()
                             for column in source.obs.columns)
                     and copy.var.equals(source.var)
                     and copy.uns['dataset_id'] == '1022' and copy.uns['batch'] == source.uns['batch']
                     and sorted(copy.uns) == sorted(source.uns) and sorted(copy.obsm) == sorted(source.obsm)
                     and all(np.allclose(np.asarray(copy.obsm[key]), np.asarray(source.obsm[key])[kept])
                             for key in source.obsm)
                     and len(copy.layers) == 0 and len(copy.obsp) == 0)
        if section == '1022_batch2':
            other_ok &= copy.uns['condition']['note'] == 'synthetic' and len(source.layers) == 1
    check(x_ok, 'copies: X is canonical CSR without stored zeros and equals the kept cells of the source (CSR and CSC)')
    check(other_ok, 'copies: obs, var, uns and obsm of the kept cells as in the source; layers and obsp left out')

    # Genes whose factors were filled in the copy: reported, not refused
    write_build_record(paths, paths['factors'], filled={'mean': [FILLED_GENE], 'tie_break_mean': [FILLED_GENE]})
    result = run(paths, '--batches', '0,1,22', '--overwrite')
    record = json.loads(record_path.read_text()) if record_path.is_file() else {}
    sections = record.get('sections', {})
    check(result.returncode == 0 and 'WARNING' in result.stdout and FILLED_GENE in result.stdout
          and record['filled_genes'] == [FILLED_GENE] and record['n_filled_gene_cells'] == 2
          and [sections[s]['n_filled_gene_cells'] for s in ['1022_batch0', '1022_batch1', '1022_batch22']] == [0, 2, 0]
          and sections['1022_batch1']['filled_genes_with_counts'] == [FILLED_GENE],
          'counts in a gene whose factors the build record lists as filled: warned and recorded, not refused')
    factor_path = root / 'norm_factors_never_detected.csv'
    factor_table(columns, n_nonzero_cells={FILLED_GENE: 0}).to_csv(factor_path, index=False)
    write_build_record(paths, factor_path)
    result = run(paths, '--batches', '0,1,2,22', '--overwrite', '--chunk_entries', '20', factors=factor_path)
    record = json.loads(record_path.read_text()) if record_path.is_file() else {}
    sections = record.get('sections', {})
    check(result.returncode == 0 and 'WARNING' in result.stdout and record['filled_genes'] == [FILLED_GENE]
          and [sections[s]['n_filled_gene_cells'] for s in ['1022_batch0', '1022_batch1', '1022_batch2',
                                                             '1022_batch22']] == [0, 2, 0, 0]
          and sections['1022_batch2']['n_stored_zeros_removed'] == 3,
          'counts in a gene never detected in the training cells (n_nonzero_cells 0) are recorded too; zeros stored '
          'in that gene are not counts (X read in blocks of several rows)')
    write_build_record(paths, paths['factors'])
    return paths


def test_env(root: Path, paths: dict):
    env = HERE / 'datasets' / 'xhs1022_eval_minicorpus.env'
    check(subprocess.run(['bash', '-n', str(env)]).returncode == 0, 'bash -n of the env file')
    out = subprocess.run(['bash', '-c', 'set -euo pipefail; cd "$1" && source datasets/xhs1022_eval_minicorpus.env && '
                          'echo "$EXPERIMENT_TAG|$DATASET_NAME|$EVAL_GENE_SET|$PLAN_FILE_PATH|$NORM_FACTOR_FILE_PATH|'
                          '$GCRD_CONSTANTS|$CODE_PATH|$ARTIFACT_FOLDER_PATH|$MINICORPUS_NAME|'
                          '$TOKEN_DICTIONARY_FILE_PATH|$SILVER_FILE_PATHS"', 'bash', str(HERE)],
                         capture_output=True, text=True)
    values = out.stdout.strip().split('|')
    check(out.returncode == 0 and values[:3] == ['corpus0p1xhs1022mini', 'xhs1022_heldout36', 'all_genes'],
          'the env file sources cleanly under set -euo pipefail before the folder exists')
    check(values[3].endswith('/corpus0p1_ablation/minicorpus/minicorpus_plan.yaml')
          and values[4].endswith('/tokenizer/hst_corpus_110m_train_sub0p1pct_knn10_norm_factors.csv')
          and values[5] == '151.1754621380761 0.04705053555567159'
          and values[6] == '/nfs/team361/sb75/terra_corpus_ablation'
          and values[7].endswith('/eval_xhs1022/tokenization')
          and values[8] == MINICORPUS_NAME and values[9].endswith('/tokenizer/token_dictionary_homo_sapiens.pkl'),
          "the mini-corpus's plan, factor copy, gcrd constants, token dictionary, name and pinned code; its own "
          "artifact folder")
    # The env files with DATA_DIRECTORY_PATH set to the test data: silver files only once the record exists
    datasets = root / 'env_copy' / 'datasets'
    datasets.mkdir(parents=True)
    env_text = (HERE / 'datasets' / 'minicorpus_sub0p1pct.env').read_text()
    (datasets / 'minicorpus_sub0p1pct.env').write_text(
        re.sub(r'^DATA_DIRECTORY_PATH=.*$', f'DATA_DIRECTORY_PATH="{paths["data"]}"', env_text, flags=re.M))
    (datasets / 'xhs1022_eval_minicorpus.env').write_text(env.read_text())
    folder = paths['data'] / 'silver' / EVAL_NAME

    def silver_file_paths():
        out = subprocess.run(['bash', '-c', 'set -euo pipefail; cd "$1" && source datasets/xhs1022_eval_minicorpus.env'
                              ' && echo "$SILVER_FILE_PATHS"', 'bash', str(datasets.parent)],
                             capture_output=True, text=True, check=True)
        return sorted(out.stdout.split())  # (the order of `sort` depends on the locale)

    with_record = silver_file_paths()
    (folder / 'xhs1022_eval_silver.json').rename(folder / 'record.moved')
    without_record = silver_file_paths()
    (folder / 'record.moved').rename(folder / 'xhs1022_eval_silver.json')
    check(with_record == sorted(str(path) for path in folder.glob('*.h5ad')) and len(with_record) == 4
          and without_record == [],
          "SILVER_FILE_PATHS: the folder's links and copies once its record exists, empty before "
          "(submit_tokenization.sh refuses)")
    for name in ['prepare_xhs1022_eval_silver.py', 'test_xhs1022_eval_silver.py']:
        ast.parse((HERE / name).read_text(), feature_version=(3, 10))
    check(True, 'Python 3.10 syntax of prepare_xhs1022_eval_silver.py and this test')


def runbook_blocks(text: str) -> list:
    """The lines of every ```bash block of a runbook."""
    blocks, block = [], None
    for line in text.splitlines():
        if block is None:
            if line.strip() == '```bash':
                block = []
        elif line.strip() == '```':
            blocks.append(block)
            block = None
        else:
            block.append(line)
    return blocks


def runbook_exports(lines: list) -> dict:
    """Export folder -> (ref, archived paths) of the export commands among `lines`."""
    return {match.group(1): (match.group(2), match.group(3).split())
            for line in lines for match in RUNBOOK_EXPORT.finditer(line)}


def runbook_problems(text: str) -> list:
    """
    What in the commands of a runbook's text breaks these rules: a command is one line with single spaces (a paste
    into the user's terminal collapses runs of spaces), starts with RUNBOOK_PREFIX and passes bash -n; a folder a
    command cds into inside an export folder was archived there; an export of analysis/inference also holds utils
    (test_model_checkpoint.py and other scripts there import analysis_utils from ../../utils); the scoring scripts
    run from the analysis/inference of the one export of SCORING_REF, and a command checks the jobs' imports there
    before the first command that submits them.
    """
    problems, lines = [], []
    for block in runbook_blocks(text):
        if len(block) != 1:
            problems.append(f'a command of {len(block)} lines: {block[0][:80] if block else ""}')
            continue
        line = block[0]
        lines.append(line)
        if not line.startswith(RUNBOOK_PREFIX + ' && '):
            problems.append(f'does not start with "{RUNBOOK_PREFIX} && ": {line[:80]}')
        if '  ' in line or '\t' in line:
            problems.append(f'runs of spaces or tabs: {line[:80]}')
        if subprocess.run(['bash', '-n', '-c', line], capture_output=True).returncode != 0:
            problems.append(f'bash -n fails: {line[:80]}')
    exports = runbook_exports(lines)
    for line in lines:
        for export, (ref, paths) in exports.items():
            for sub in re.findall(rf'\bcd {re.escape(export)}/(\S+)', line):
                if not any(sub == path or sub.startswith(path + '/') for path in paths):
                    problems.append(f'cd into {export}/{sub}, which the export of {ref} does not hold')
    for ref, paths in exports.values():
        if 'analysis/inference' in paths and 'utils' not in paths:
            problems.append(f'the export of {ref} holds analysis/inference without utils (test_model_checkpoint.py '
                            'imports analysis_utils from ../../utils)')
    scoring_exports = [export for export, (ref, _) in exports.items() if ref == SCORING_REF]
    if len(scoring_exports) != 1:
        return problems + [f'{len(scoring_exports)} exports of {SCORING_REF}']
    folder = f'{scoring_exports[0]}/analysis/inference'
    scoring = [index for index, line in enumerate(lines) if SCORING_SCRIPTS.search(line)]
    problems += [f'not run from {folder}: {lines[index][:80]}' for index in scoring
                 if f'&& cd {folder} && ' not in lines[index]]
    checks = [index for index in scoring if IMPORT_CHECK in lines[index]]
    submits = [index for index in scoring if 'submit_xhs1022_ablation_eval.py' in lines[index]]
    if not checks:
        problems.append(f"no command checks the jobs' imports ({IMPORT_CHECK}) in {folder}")
    elif not submits or checks[0] > submits[0]:
        problems.append("the jobs' imports are checked only after the first command that submits them")
    return problems


def test_runbook():
    text = (HERE / 'FARM_minicorpus.md').read_text()
    lines = [block[0] for block in runbook_blocks(text) if len(block) == 1]
    exports = runbook_exports(lines)
    problems = runbook_problems(text)
    check(not problems and len(lines) >= 20
          and sorted(ref for ref, _ in exports.values()) == ['origin/review/minicorpus', SCORING_REF],
          f'FARM_minicorpus.md: its {len(lines)} commands are one line each with single spaces, start with '
          f'"{RUNBOOK_PREFIX}" and pass bash -n; they cd only into exported folders; the {SCORING_REF} export holds '
          "analysis/inference and utils, and the jobs' imports are checked before they are submitted"
          + (f' (problems: {problems[:3]}; exports: {exports})' if problems or len(exports) != 2 else ''))
    # The same checks find each fault in a copy of the runbook that has it
    import_line = next(line for line in lines if IMPORT_CHECK in line)
    dry_run_line = next(line for line in lines if 'submit_xhs1022_ablation_eval.py' in line)
    swapped = text.replace(import_line, '@IMPORT@').replace(dry_run_line, import_line).replace('@IMPORT@', dry_run_line)
    faults = {
        'the scoring export of analysis/inference without utils':
            (text.replace(f'git archive {SCORING_REF} analysis/inference utils |',
                          f'git archive {SCORING_REF} analysis/inference |'), 'without utils'),
        'no import check': (text.replace(f'```bash\n{import_line}\n```\n', ''), "no command checks the jobs' imports"),
        'the import check after the dry run': (swapped, 'checked only after'),
        'a cd into a folder the export does not hold':
            (text.replace('/xhs1022_eval/analysis/inference && /nfs', '/xhs1022_eval/analysis/checks && /nfs', 1),
             'does not hold'),
        'a run of two spaces': (text.replace(' && git fetch origin && E=', ' && git fetch origin &&  E=', 1),
                                'runs of spaces'),
        'a command over two lines': (text.replace(' > /dev/null && echo', '\n> /dev/null && echo', 1),
                                     'a command of 2 lines'),
        'a command without the cd/fetch prefix': (text.replace(f'{RUNBOOK_PREFIX} && E=', 'E=', 1),
                                                  'does not start with'),
    }
    missed = [name for name, (mutated, expected) in faults.items()
              if mutated == text or not any(expected in problem for problem in runbook_problems(mutated))]
    check(not missed, f"the runbook checks find each of: {'; '.join(faults)}"
          + (f' (missed: {missed})' if missed else ''))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scratch', default=None)
    cli = parser.parse_args()
    if cli.scratch:
        Path(cli.scratch).mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix='test_xhs1022_eval_silver_', dir=cli.scratch)).resolve()
    paths = test_prepare(root)
    test_env(root, paths)
    test_runbook()
    print(f'\nAll {N_PASS} checks passed.')


if __name__ == '__main__':
    main()
