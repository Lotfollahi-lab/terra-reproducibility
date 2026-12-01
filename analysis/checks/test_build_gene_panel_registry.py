"""
Tests of analysis/data_preparation/build_gene_panel_registry.py on the
synthetic silver tree of gene_panel_registry_fixture.py, built once per session
with the TERRA this process imports. The script runs in a subprocess with the
same TERRA first on PYTHONPATH. Needs TERRA with terra.tokenizers.gene_panels
(skipped otherwise); on the farm, run from a git-archive export of
terra-reproducibility with run_terra_tests.lsf (see its header):

    PYTHONPATH=<TERRA>/src python -m pytest -q analysis/checks/test_build_gene_panel_registry.py
"""

import json
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
REPRO = HERE.parent.parent
SCRIPT = REPRO / 'analysis' / 'data_preparation' / 'build_gene_panel_registry.py'

sys.path.insert(0, str(HERE))
from gene_panel_registry_fixture import FOLDERS, SETS, build  # noqa: E402

gene_panels = pytest.importorskip('terra.tokenizers.gene_panels')
# The TERRA of this process, first on the PYTHONPATH of the script's runs
TERRA_SRC = os.pathsep.join(
    [str(Path(gene_panels.__file__).resolve().parents[2])]
    + [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p])

V_SPV_MAX = 125      # fixture dictionary: spv values 102..125
N_PANELS = 8
HELDOUT = "VAL_BATCH_IDS = ['8_b0']\nTEST_BATCH_IDS = ['7_b1', '99_b9']\n"


@pytest.fixture(scope='session')
def fx_base(tmp_path_factory):
    """The fixture tree, built once per session."""
    return build(tmp_path_factory.mktemp('gene_panel_registry_fx') / 'fx')


@pytest.fixture
def fx(tmp_path, fx_base):
    """A copy of the fixture tree and a script folder with a test held-out
    list."""
    root = tmp_path / 'fx'
    shutil.copytree(fx_base, root, symlinks=True,
                    ignore=shutil.ignore_patterns('cache', 'gold'))
    scripts = tmp_path / 'scripts'
    scripts.mkdir()
    shutil.copy(SCRIPT, scripts / SCRIPT.name)
    (scripts / 'heldout_batch_ids.py').write_text(HELDOUT)
    return root, scripts, tmp_path / 'out' / 'gene_panel_registry_fx.json'


def run(fx, *extra, names=None, output=None, script=None,
        terra_src=TERRA_SRC):
    root, scripts, registry = fx
    args = [sys.executable, str(script or scripts / SCRIPT.name),
            '--cohort_name', 'fx',
            '--cohort_dataset_names_file_path', str(names or root / 'names.txt'),
            '--data_directory_path', str(root),
            '--token_dictionary_file_path',
            str(root / 'tokenizer' / 'token_dictionary.pkl'),
            '--output_file_path', str(output or registry), *extra]
    env = dict(os.environ, PYTHONPATH=terra_src)
    return subprocess.run(args, capture_output=True, text=True, env=env)


def outputs(registry: Path) -> dict:
    stem = str(registry.with_suffix(''))
    return {'registry': registry, 'report': Path(f'{stem}_report.md'),
            'batches': Path(f'{stem}_batches.tsv'),
            'pairs': Path(f'{stem}_pairs.tsv')}


def panel_sets(registry: dict) -> set:
    """Each panel as the frozenset of the fixture set names of its batches."""
    batch_set = {f"{d}_{b}": s for files in FOLDERS.values()
                 for _, d, b, s, _, _ in files}
    return {frozenset(batch_set[k] for k in p['batches'])
            for p in registry['panels']}


def check_ok(result):
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


# T-F1 -------------------------------------------------------------------------

def test_registry_equals_build_registry(fx):
    root, _, registry_path = fx
    result = run(fx)
    check_ok(result)
    for path in outputs(registry_path).values():
        assert path.exists(), path
    registry = json.loads(registry_path.read_text())
    assert registry['format'] == 'terra_gene_panel_registry_v1'
    assert panel_sets(registry) == {
        frozenset({'A', 'A+'}), frozenset({'B'}), frozenset({'C'}),
        frozenset({"C'"}), frozenset({'E1', 'E2'}), frozenset({'Y', 'Z'}),
        frozenset({'X'}), frozenset({'D', 'D55'})}
    scheme = registry['value_scheme']
    assert scheme['base'] == V_SPV_MAX + 1
    assert scheme['n_panels'] == N_PANELS
    assert [p['value'] for p in registry['panels']] == list(
        range(V_SPV_MAX + 1, V_SPV_MAX + 1 + N_PANELS))
    assert scheme['min_n_special_values'] == V_SPV_MAX + N_PANELS - 1
    prov = registry['provenance']
    assert prov['n_files'] == 13
    assert prov['script'] == ('analysis/data_preparation/'
                              'build_gene_panel_registry.py')

    # the same registry from TERRA's build_registry on the files read with
    # anndata (the script only adds the I/O)
    with open(root / 'tokenizer' / 'token_dictionary.pkl', 'rb') as f:
        token_dict = pickle.load(f)
    vocabulary = gene_panels.vocabulary_gene_ids(token_dict)
    batches = []
    for folder in FOLDERS:
        for file in sorted((root / 'silver' / folder).glob('**/*.h5ad')):
            adata = ad.read_h5ad(file)
            ids = adata.var['ensembl_id'].to_numpy()
            in_vocab = [i for i in ids if i in vocabulary]
            batches.append(gene_panels.BatchGenes(
                batch_key=f"{adata.uns['dataset_id']}_{adata.uns['batch']}",
                dataset=folder, file=str(file),
                gene_ids=tuple(gene_panels.tokenizable_gene_ids(
                    ids, vocabulary)),
                n_var_rows=adata.n_vars, n_cells=adata.n_obs,
                assay=str(adata.uns['assay']), tissue=str(adata.uns['tissue']),
                n_duplicate_ids=len(in_vocab) - len(set(in_vocab))))
    direct = gene_panels.build_registry(
        batches, token_dict, cohort='fx', jaccard_threshold='0.99',
        linkage='complete',
        token_dictionary_file_path=str(
            root / 'tokenizer' / 'token_dictionary.pkl'),
        provenance=registry['provenance']).registry
    assert json.loads(json.dumps(direct)) == registry
    # TERRA loads it
    loaded = gene_panels.GenePanelRegistry.load(str(registry_path), token_dict)
    assert loaded.n_panels == N_PANELS


# T-F2 -------------------------------------------------------------------------

def test_x_is_never_read(fx):
    root = fx[0]
    with h5py.File(root / 'silver' / 'fx7-2b_1p' / '7_b0.h5ad', 'r+') as f:
        del f['X']
    result = run(fx, '--dry_run')
    check_ok(result)
    assert '# Gene panel registry of fx' in result.stdout


# T-F3 -------------------------------------------------------------------------

def test_dry_run_overwrite_guard_and_overwrite(fx, tmp_path):
    registry_path = fx[2]
    result = run(fx, '--dry_run')
    check_ok(result)
    assert '## 11. Usage' in result.stdout
    assert 'Dry run: nothing was written.' in result.stdout
    assert not registry_path.parent.exists()

    check_ok(run(fx))
    first = {k: p.read_bytes() for k, p in outputs(registry_path).items()}
    # refused before any input is read: the names file does not exist
    result = run(fx, names=tmp_path / 'missing_names.txt')
    assert result.returncode != 0
    assert 'FileExistsError' in result.stderr
    assert 'missing_names' not in result.stderr
    assert {k: p.read_bytes() for k, p in outputs(
        registry_path).items()} == first

    check_ok(run(fx, '--overwrite'))
    second = json.loads(registry_path.read_text())
    first_registry = json.loads(first['registry'])
    for registry in (second, first_registry):
        registry['provenance'].pop('created_utc')
        registry['provenance'].pop('command')
    assert second == first_registry
    assert not list(registry_path.parent.glob('*.tmp'))


def test_unwritable_output_folder(fx, tmp_path):
    locked = tmp_path / 'locked'
    locked.mkdir()
    locked.chmod(0o500)
    try:
        result = run(fx, output=locked / 'sub' / 'registry.json',
                     names=tmp_path / 'missing_names.txt')
    finally:
        locked.chmod(0o700)
    assert result.returncode != 0
    assert 'PermissionError' in result.stderr


def test_missing_and_empty_folders(fx):
    root = fx[0]
    (root / 'silver' / 'fx_empty-1b_1p' / 'sub').mkdir(parents=True)
    names = root / 'names_bad.txt'
    names.write_text('\n'.join(list(FOLDERS) + ['fx_missing-1b_1p',
                                                'fx_empty-1b_1p']) + '\n')
    result = run(fx, names=names)
    assert result.returncode == 1
    assert 'missing silver folder' in result.stdout
    assert 'fx_missing-1b_1p' in result.stdout
    assert 'no .h5ad file in' in result.stdout and 'fx_empty' in result.stdout
    assert not fx[2].parent.exists()


# T-F4 -------------------------------------------------------------------------

def test_repeated_batch_key_same_gene_set_is_reported(fx):
    root = fx[0]
    copy = root / 'silver' / 'fx7copy-1b_1p'
    copy.mkdir()
    shutil.copy(root / 'silver' / 'fx7-2b_1p' / '7_b0.h5ad', copy / 'x.h5ad')
    names = root / 'names_copy.txt'
    names.write_text('\n'.join(list(FOLDERS) + ['fx7copy-1b_1p']) + '\n')
    result = run(fx, '--dry_run', names=names)
    check_ok(result)
    assert 'Repeated batch keys with one gene set (1): 7_b0' in result.stdout


def test_repeated_batch_key_two_gene_sets_is_an_error(fx):
    root = fx[0]
    other = root / 'silver' / 'fx7other-1b_1p'
    other.mkdir()
    adata = ad.read_h5ad(root / 'silver' / 'fx8-1b_1p' / '8_b0.h5ad')
    adata.uns['dataset_id'] = 7
    adata.write_h5ad(other / '7_b0.h5ad')
    names = root / 'names_other.txt'
    names.write_text('\n'.join(list(FOLDERS) + ['fx7other-1b_1p']) + '\n')
    result = run(fx, names=names)
    assert result.returncode == 1
    assert ('Batch key 7_b0 has 2 different gene sets in 2 files: '
            'fx7-2b_1p/7_b0.h5ad (100 genes, ') in result.stdout
    assert ('Jaccard index of the gene sets: 100 vs 100 genes: 0/200 = 0.0000 '
            '(below the threshold 0.99)') in result.stdout
    assert 'nothing was written' in result.stdout
    assert not fx[2].parent.exists()
    # the report of the other files is printed; it leaves out both files of
    # 7_b0 (7_b1 keeps panel A)
    assert '## Errors (nothing was written)' in result.stdout
    assert '## 11. Usage' in result.stdout
    assert '| Files | 12 |' in result.stdout
    assert '| Batch keys | 12 |' in result.stdout


def test_unreadable_file_is_an_error_with_report(fx):
    root = fx[0]
    (root / 'silver' / 'fx8-1b_1p' / 'broken.h5ad').write_bytes(b'not hdf5')
    result = run(fx, '--dry_run')
    assert result.returncode == 1
    assert 'fx8-1b_1p/broken.h5ad: cannot be read' in result.stdout
    assert '| Files | 13 |' in result.stdout
    assert '1 errors; nothing was written.' in result.stdout


# T-F5 -------------------------------------------------------------------------

def test_corpus_check_passes(fx):
    root = fx[0]
    result = run(fx, '--tokenized_data_folder_path',
                 str(root / 'corpus.dataset'))
    check_ok(result)
    report = outputs(fx[2])['report'].read_text()
    assert '- Rows: 604; batch values: 13.' in report
    assert ('Stored gene_panel values equal the size rule of the silver '
            'files.') in report


def test_corpus_check_padded_storage(fx):
    result = run(fx, '--dry_run', '--tokenized_data_folder_path',
                 str(fx[0] / 'corpus_padded.dataset'))
    check_ok(result)
    assert '- Rows: 604; batch values: 13.' in result.stdout
    assert ('Stored gene_panel values equal the size rule of the silver '
            'files.') in result.stdout


@pytest.mark.parametrize('name,message', [
    ('corpus_nobatch',
     'batch value 0 (tokenized without batch values): 54 rows'),
    ('corpus_nospecial',
     'The corpus has no batch_value / gene_panel_value column'),
])
def test_corpus_without_batch_or_special_values(fx, name, message):
    result = run(fx, '--tokenized_data_folder_path',
                 str(fx[0] / f'{name}.dataset'))
    assert result.returncode == 1
    assert message in result.stdout
    assert not fx[2].parent.exists()


def test_terra_without_gene_panels(fx, tmp_path):
    # A TERRA without the gene panel registry first on PYTHONPATH
    old = tmp_path / 'old_terra'
    (old / 'terra' / 'tokenizers').mkdir(parents=True)
    (old / 'terra' / '__init__.py').write_text('')
    (old / 'terra' / 'tokenizers' / '__init__.py').write_text('')
    result = run(fx, terra_src=os.pathsep.join([str(old), TERRA_SRC]))
    assert result.returncode == 1
    assert 'needs TERRA with terra.tokenizers.gene_panels' in result.stderr
    assert 'origin/review/gene-panel-training-genes' in result.stderr
    assert 'TERRA_REF' in result.stderr
    assert not fx[2].parent.exists()


def test_corpus_with_a_batch_outside_the_silver_tree(fx):
    root = fx[0]
    result = run(fx, '--tokenized_data_folder_path',
                 str(root / 'corpus_extra.dataset'))
    assert result.returncode == 1
    assert 'have no registry panel (training refuses them): 15_b0: 47 rows' \
        in result.stdout
    assert not fx[2].parent.exists()


def test_corpus_check_finds_a_changed_silver_file(fx):
    root = fx[0]
    path = root / 'silver' / 'fx8-1b_1p' / '8_b0.h5ad'
    adata = ad.read_h5ad(path)
    extra = ad.AnnData(
        X=np.zeros((adata.n_obs, 3), dtype=np.int64),
        var=pd.DataFrame({'ensembl_id': ['ENSG00000777771', 'ENSG00000777772',
                                         'ENSG00000777773']},
                         index=['x1', 'x2', 'x3']),
        obs=adata.obs[[]])
    changed = ad.concat([adata, extra], axis=1, merge='first',
                        uns_merge='first')
    changed.obsm['spatial'] = adata.obsm['spatial']
    changed.write_h5ad(path)
    result = run(fx, '--tokenized_data_folder_path',
                 str(root / 'corpus.dataset'))
    check_ok(result)
    report = outputs(fx[2])['report'].read_text()
    assert ('8_b0: stored gene_panel values 107 (54 rows), size rule of the '
            'silver files 0.') in report


def test_corpus_tokenized_with_another_dictionary(fx):
    root = fx[0]
    record_path = root / 'corpus.dataset' / 'terra_tokenizer_params.json'
    record = json.loads(record_path.read_text())
    record['token_dictionary_sha256'] = '0' * 64
    record_path.write_text(json.dumps(record))
    result = run(fx, '--tokenized_data_folder_path',
                 str(root / 'corpus.dataset'))
    assert result.returncode == 1
    assert 'tokenized with another token dictionary' in result.stdout


# T-F6 -------------------------------------------------------------------------

def test_report_sections(fx):
    check_ok(run(fx))
    paths = outputs(fx[2])
    report = paths['report'].read_text()
    registry = json.loads(paths['registry'].read_text())
    for section in ('## 1. Inputs', '## 2. Summary', '## 3. Panels',
                    '## 4. Merges', '## 5. Not merged', '## 6. Legacy',
                    '## 7. Folder names', '## 8. Panels by split',
                    '## 9. Data checks', '## 10. Corpus check',
                    '## 11. Usage'):
        assert section in report, section
    for panel in registry['panels']:
        assert f"| {panel['value']} | {panel['id']} |" in report
    assert '| Panels | 8 |' in report
    assert '| Merges | 3 |' in report
    assert len(registry['merges']) == 3
    assert '| Panels with single linkage (comparison) | 7 |' in report
    assert 'data.n_special_values >= 132' in report
    assert 'n_special_values: 132' in report

    pairs = pd.read_csv(paths['pairs'], sep='\t')
    sha = {name: gene_panels.gene_list_sha256(tuple(sorted(set(genes))))
           for name, genes in SETS.items() if name != 'D55'}

    def pair(a, b):
        rows = pairs[((pairs.sha_a == sha[a]) & (pairs.sha_b == sha[b]))
                     | ((pairs.sha_a == sha[b]) & (pairs.sha_b == sha[a]))]
        assert len(rows) == 1, (a, b)
        return rows.iloc[0]

    near = pair('C', "C'")
    assert (near.intersection, near.union, bool(near.merged)) == (98, 100, False)
    assert near.reason == 'below threshold'
    blocked = pair('X', 'Y')
    assert (blocked.intersection, blocked.union) == (100, 101)
    assert not blocked.merged
    assert blocked.reason.startswith('blocked by complete linkage')
    assert f"{sha['X'][:12]} - {sha['Z'][:12]}" in blocked.reason \
        or f"{sha['Z'][:12]} - {sha['X'][:12]}" in blocked.reason
    assert '100/102' in blocked.reason
    assert pair('E1', 'E2').merged and pair('A', 'A+').merged
    assert pair('Y', 'Z').merged
    assert not pair('X', 'Z').merged

    batches = pd.read_csv(paths['batches'], sep='\t').set_index('batch_key')
    assert len(batches) == 13
    # TERRA's legacy audit: 'split' = a panel under several legacy values
    # (rows outside the vocabulary, merged sets of other sizes, padding)
    expected_status = {
        '7_b0': 'collision+split', '7_b1': 'collision+split',
        '9_b0': 'padding+split', '8_b0': 'collision', '10_b0': 'collision',
        '11_b0': 'collision', '12_b0': 'collision+split',
        '12_b1': 'collision+split', '13_b0': 'collision',
        '13_b1': 'padding+split', '13_b2': 'split', '14_b0': 'split',
        '14_b1': 'split'}
    assert batches['legacy_status'].to_dict() == expected_status
    assert batches.loc['14_b1', 'n_duplicate_ids'] == 1
    assert batches.loc['14_b1', 'n_var_rows'] == 55
    assert batches.loc['14_b1', 'n_vocab_genes'] == 50
    assert batches.loc['7_b0', 'legacy_value'] == 107
    assert batches.loc['10_b0', 'legacy_value'] == 108
    assert batches.loc['8_b0', 'batch_value'] == 114
    # one panel value per panel; 9_b0 (A+) carries A's value
    assert batches.loc['9_b0', 'panel_value'] == \
        batches.loc['7_b0', 'panel_value']
    assert batches.loc['10_b0', 'panel_value'] != \
        batches.loc['11_b0', 'panel_value']
    assert batches.loc['7_b0', 'panel_value'] != \
        batches.loc['8_b0', 'panel_value']

    # collisions: size 100 -> panels A, B, E, X; size 99 -> C, C', E
    panel_id = batches['panel_id']
    collisions = report.split('### Collisions')[1].split('### Padding')[0]
    row_107 = [line for line in collisions.splitlines()
               if line.startswith('| 107 |')][0]
    for key in ('7_b0', '8_b0', '12_b1', '13_b0'):
        assert panel_id[key] in row_107
    row_108 = [line for line in collisions.splitlines()
               if line.startswith('| 108 |')][0]
    for key in ('10_b0', '11_b0', '12_b0'):
        assert panel_id[key] in row_108
    padding = report.split('### Padding')[1].split('### Splits')[0]
    assert '| 9_b0 |' in padding and '| 13_b1 |' in padding
    splits = report.split('### Splits')[1].split('## 7.')[0]
    d_row = [line for line in splits.splitlines()
             if line.startswith(f"| {panel_id['14_b0']} |")][0]
    assert '110: 14_b0 (50 rows); 111: 14_b1 (55 rows)' in d_row
    a_row = [line for line in splits.splitlines()
             if line.startswith(f"| {panel_id['7_b0']} |")][0]
    assert '0: 9_b0 (101 rows); 107: 7_b0 (100 rows), 7_b1 (100 rows)' in a_row
    assert panel_id['8_b0'] not in splits
    folders = report.split('## 7. Folder names')[1].split('## 8.')[0]
    assert '| fx12-2b_2p | 2 | 1 |' in folders
    assert 'fx13-3b_2p' not in folders


# T-F7 -------------------------------------------------------------------------

def test_panels_by_split(fx):
    check_ok(run(fx))
    paths = outputs(fx[2])
    report = paths['report'].read_text()
    batches = pd.read_csv(paths['batches'], sep='\t').set_index('batch_key')
    assert batches.loc['8_b0', 'split'] == 'val'
    assert batches.loc['7_b1', 'split'] == 'test'
    assert batches.loc['7_b0', 'split'] == 'train'
    section = report.split('## 8. Panels by split')[1].split('## 9.')[0]
    assert '1 held-out ids match no batch: 99_b9' in section
    assert 'Panels only in held-out batches (1)' in section
    b_id, a_id = batches.loc['8_b0', 'panel_id'], batches.loc['7_b0', 'panel_id']
    only = section.split('Panels only in held-out batches')[1].split('|')[0]
    assert b_id in only and a_id not in only
    a_row = [line for line in section.splitlines() if f'| {a_id} |' in line][0]
    # A: 7_b0 and 9_b0 in training (40 + 40 cells), 7_b1 held out (47 cells)
    assert a_row.endswith('| 2 | 80 | 1 | 47 |')


def test_provenance_in_place(tmp_path, fx_base):
    """Run from the repository: script commit and the real held-out list."""
    root = tmp_path / 'fx'
    shutil.copytree(fx_base, root, ignore=shutil.ignore_patterns(
        'cache', 'gold'))
    registry_path = tmp_path / 'out' / 'registry.json'
    result = run((root, None, registry_path), script=SCRIPT)
    check_ok(result)
    prov = json.loads(registry_path.read_text())['provenance']
    record = REPRO / 'REPRO_COMMIT'
    if not (REPRO / '.git').exists() and record.is_file():
        # a git-archive export with its commit recorded (the farm runs)
        assert prov['script_commit'] == record.read_text().split()[0]
        assert prov['script_dirty'] is None
    else:
        head = subprocess.run(['git', '-C', str(REPRO), 'rev-parse', 'HEAD'],
                              capture_output=True, text=True).stdout.strip()
        if head:
            assert prov['script_commit'] == head
            assert isinstance(prov['script_dirty'], bool)
        else:  # an export without a record
            assert prov['script_commit'] is None
    report = outputs(registry_path)['report'].read_text()
    assert 'held-out ids match no batch' in report


def test_provenance_of_exports(tmp_path, fx_base):
    """
    Run from `git archive` exports (no .git), as on the farm: the commits
    come from REPRO_COMMIT at the top of the terra-reproducibility export and
    TERRA_COMMIT next to the src folder of the TERRA export.
    """
    root = tmp_path / 'fx'
    shutil.copytree(fx_base, root, ignore=shutil.ignore_patterns(
        'cache', 'gold'))
    export = tmp_path / 'repro_export'
    scripts = export / 'analysis' / 'data_preparation'
    scripts.mkdir(parents=True)
    shutil.copy(SCRIPT, scripts / SCRIPT.name)
    (scripts / 'heldout_batch_ids.py').write_text(HELDOUT)
    (export / 'REPRO_COMMIT').write_text('a' * 40 + '\n')
    terra_export = tmp_path / 'terra_export'
    shutil.copytree(Path(gene_panels.__file__).resolve().parents[2],
                    terra_export / 'src',
                    ignore=shutil.ignore_patterns('__pycache__'))
    (terra_export / 'TERRA_COMMIT').write_text('b' * 40 + '\n')
    terra_src = os.pathsep.join(
        [str(terra_export / 'src')]
        + [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep)
           if p])
    imported = subprocess.run(
        [sys.executable, '-c', 'import terra; print(terra.__file__)'],
        capture_output=True, text=True,
        env=dict(os.environ, PYTHONPATH=terra_src)).stdout.strip()
    registry_path = tmp_path / 'out' / 'registry.json'
    result = run((root, scripts, registry_path), terra_src=terra_src)
    check_ok(result)
    prov = json.loads(registry_path.read_text())['provenance']
    assert prov['script_commit'] == 'a' * 40
    assert prov['script_dirty'] is None
    if Path(imported).resolve().is_relative_to(terra_export.resolve()):
        assert prov['terra_commit'] == 'b' * 40
    report = outputs(registry_path)['report'].read_text()
    assert f"Script commit {'a' * 40}" in report


def test_scan_corpus_in_blocks(fx, monkeypatch):
    """Blocks that cut through Arrow chunks give the same counts."""
    import importlib
    monkeypatch.syspath_prepend(str(fx[1]))
    module = importlib.import_module('build_gene_panel_registry')
    whole = module.scan_corpus(str(fx[0] / 'corpus.dataset'))
    monkeypatch.setattr(module, 'CORPUS_BLOCK_ROWS', 37)
    blocks = module.scan_corpus(str(fx[0] / 'corpus.dataset'))
    assert whole['pairs'] == blocks['pairs']
    assert sum(whole['pairs'].values()) == whole['n_rows'] == 604
    padded = module.scan_corpus(str(fx[0] / 'corpus_padded.dataset'))
    assert padded['pairs'] == whole['pairs']
