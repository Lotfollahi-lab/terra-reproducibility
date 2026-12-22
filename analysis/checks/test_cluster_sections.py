"""
Tests of analysis/data_preparation/cluster_sections.py (Leiden clusters of the cells of every training section,
for the cluster-stratified training subset, rebuttal/cluster_strat_2026-12-20/DESIGN.md) and of its job script
cluster_sections.lsf, on synthetic silver files in the corpus's layout (obs cell_id '<dataset>_<batch>_<i>', uns
dataset_id and batch, var ensembl_id, obsm spatial, raw integer counts in CSR X) with planted cell types:

  1000_batch1   2,400 cells x 300 genes (5 without counts): five types, one rare (30 cells, 1.25 %), and a
                low-count group (150 cells of the largest type at a tenth of the library size); more genes than
                --n_top_genes (120), so highly variable genes are selected; an obs index other than the cell ids
  1000_batch11  30 cells (fewer than 50): one cluster
  47_batch0     two files in two dataset folders, as on the farm (xho47-S1-1b_1p and xho47-S2-1b_1p), each in a
                subfolder (360 + 340 cells, 150 genes, the second file's genes in reversed order): clustered
                together, genes aligned by ensembl_id
  78_batch3     500 cells x 40 genes (fewer than 50: 39 components), int32 X, obs filter_pass 0 for 25 cells
  78_batch9     a held-out section in a corpus folder, not in the composition (not planned)
  9_batch0      (its own plan) 9,000 cells x 300 genes, five types, one rare (100 cells): scanpy's kNN search of
                8,192 cells or more (pynndescent), the path of nearly every training section

What is checked:
- plan: plan.tsv (columns, tiers, task indices largest first, files ';'-joined in path order, n_vars of the two
  files' genes), tasks_small.txt / tasks_large.txt, plan.json (format, inputs with sha256, outputs with sha256,
  the two-file section, the unplanned section, provenance); refusals with nothing written: an existing plan
  (and --overwrite), a cell count other than the files' (the count ignoring filter_pass), a section without a
  file, a missing dataset folder, a composition without N_parent.
- run: via --sections and via --tier/--task_index (and the job script); the json fields of the contract; npz
  arrays and dtypes; id64 = subsample_train_split.id64_many of the cell ids (passing cells only, both files);
  total counts and detected genes recomputed from the planted counts; per-cluster and section medians;
  clusters relabelled by decreasing size (ties by label, unit test); the rare type recovered as its own cluster;
  the planted types of the two-file section recovered across its files (gene alignment); one cluster below 50
  cells; the CPU and BLAS recorded; determinism (another process writes identical npz bytes); the pynndescent
  path (a spy counts its calls, n_jobs = --threads; the getnnz shim) with the planted types recovered and
  identical npz bytes from two processes at --threads 2; done sections skipped, --overwrite redoes
  them; an invalid result (npz other than its json's sha256) is redone without --overwrite; refusals: no plan,
  task index out of range, unknown sections, conflicting selections, an edited plan.tsv, silver files changed
  after the plan, duplicate cell ids, cell ids of another section, id64 collisions (unit test); the getnnz shim.
- status: before, during and after the clustering (counts, missing and failed sections, their array elements
  per tier as LSF index lists and bsub commands with each tier's options, exit 3 without a manifest), the
  manifest's content, an npz other than its json's sha256, mixed settings (a reworded recipe text is not), the
  CPUs of the done sections; the labels read back by cluster_stratified_split.py's own readers (when that
  script is present).

  local:   cd <repro> && python -m pytest analysis/checks/test_cluster_sections.py -q -p no:cacheprovider
           (TERRA is not needed; scanpy, leidenalg, igraph and pynndescent are)
  farm22:  as test_subsample_train_split.py: run_terra_tests.lsf with
           PYTEST_ARGS="-q -p no:cacheprovider $PWD/test_cluster_sections.py"
Clustering runs are CLI subprocesses with --threads 1 (byte-identical results need the same thread settings),
the 9,000-cell section's with --threads 2; about 80 s on a laptop (half of it pynndescent's compilation).
"""

import hashlib
import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

for _name in ('anndata', 'h5py', 'pandas', 'scipy', 'scanpy', 'leidenalg', 'igraph', 'pynndescent'):
    pytest.importorskip(_name)

import anndata as ad  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DATA_PREPARATION = REPO / 'analysis' / 'data_preparation'
SCRIPT = DATA_PREPARATION / 'cluster_sections.py'
JOB = DATA_PREPARATION / 'cluster_sections.lsf'
SPLIT_SCRIPT = DATA_PREPARATION / 'cluster_stratified_split.py'


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cs = _load('cluster_sections', SCRIPT)
sts = cs._sts()    # subsample_train_split, as the script imports it

RUN_OPTIONS = ('--n_top_genes', '120')
N_TOP_GENES = 120
LARGE_THRESHOLD = 1000
# the composition's sections (the baseline's quotas n are not read by the plan)
COMPOSITION = {'1000_batch1': 2400, '1000_batch11': 30, '47_batch0': 700, '78_batch3': 475}
SECTIONS = list(COMPOSITION)
SMALL = ['47_batch0', '78_batch3', '1000_batch11']    # by decreasing size
LARGE = ['1000_batch1']
DATASETS = ['xds1000', 'xds47-S1', 'xds47-S2', 'xds78']
FILES_47 = ('xds47-S1/outs/47_batch0_part1.h5ad', 'xds47-S2/outs/47_batch0_part2.h5ad')    # in path order
RARE_TYPE = 4
CONTRACT_JSON_KEYS = {
    'format', 'section', 'files', 'n_cells', 'n_vars', 'n_genes_detected', 'n_genes_used', 'hvg', 'n_comps',
    'n_neighbors', 'resolution', 'n_iterations', 'seed', 'n_clusters', 'clusters', 'median_total_counts',
    'median_n_genes', 'npz_sha256', 'seconds', 'versions', 'code_commit', 'created', 'host', 'lsf_job_id'}
ENV_KEYS = tuple(cs.THREAD_VARIABLES) + ('HDF5_USE_FILE_LOCKING',)


# ---------------------------------------------------------------------------
# Synthetic silver files
# ---------------------------------------------------------------------------

def _planted_counts(rng, n_genes, type_sizes, markers=10, boost=30.0, library=300.0, zero_genes=(), n_low=0):
    """
    Raw counts (int64, cells x genes, cells in random order) of cells of planted types: Poisson around a shared
    gene profile, each type `boost` x higher on `markers` genes of its own; `zero_genes` without counts. `n_low`
    cells (counted as type 0) are low-quality cells: a tenth of the library size, from the shared profile with 5
    ambient genes (no type's markers) 20 x higher, as in damaged or empty cells, so that they form a cluster of
    their own (12 of 12 seeds tried). Returns (counts, types, is_low).
    """
    types = np.repeat(np.arange(len(type_sizes)), type_sizes)
    rng.shuffle(types)
    allowed = np.setdiff1d(np.arange(n_genes), np.asarray(zero_genes, dtype=np.int64))
    picked = rng.choice(allowed, size=len(type_sizes) * markers + 5, replace=False)
    marker_genes = picked[:len(type_sizes) * markers].reshape(len(type_sizes), markers)
    base = rng.gamma(2.0, 1.0, n_genes)
    base[list(zero_genes)] = 0.0
    profiles = np.tile(base, (len(type_sizes), 1))
    for t, genes in enumerate(marker_genes):
        profiles[t, genes] *= boost
    profiles /= profiles.sum(axis=1, keepdims=True)
    ambient = base.copy()
    ambient[picked[len(type_sizes) * markers:]] *= 20.0
    library = rng.lognormal(np.log(library), 0.25, len(types))
    is_low = np.zeros(len(types), dtype=bool)
    is_low[np.flatnonzero(types == 0)[:n_low]] = True
    library[is_low] /= 10.0
    cell_profiles = profiles[types]
    cell_profiles[is_low] = ambient / ambient.sum()
    counts = rng.poisson(library[:, None] * cell_profiles).astype(np.int64)
    empty = np.flatnonzero(counts.sum(axis=1) == 0)    # silver keeps cells with genes only
    counts[empty, allowed[0]] = 1
    return counts, types, is_low


def _write_silver(path, dataset_id, batch, counts, cell_ids, gene_ids, rng, dtype=np.float32, obs_columns=None):
    """A silver-style h5ad: CSR raw counts, obs cell_id (index: other names), var ensembl_id, obsm spatial, uns
    dataset_id and batch."""
    obs = pd.DataFrame({'cell_id': list(cell_ids)}, index=[f'obs{i}' for i in range(len(cell_ids))])
    for key, values in (obs_columns or {}).items():
        obs[key] = values
    var = pd.DataFrame({'ensembl_id': list(gene_ids)}, index=[f'SYMBOL{g[4:]}' for g in gene_ids])
    adata = ad.AnnData(X=sp.csr_matrix(counts.astype(dtype)), obs=obs, var=var)
    adata.obsm['spatial'] = rng.uniform(0, 5000, size=(len(cell_ids), 2))
    adata.uns['dataset_id'] = dataset_id
    adata.uns['batch'] = batch
    path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(path)


def _gene_ids(n):
    return [f'ENSG{j:011d}' for j in range(n)]


def build_silver(silver):
    """The synthetic silver folders; returns per planned section the truth: its passing cells in plan order (cell
    ids, planted type, low-count flag, file index) and their raw counts in the first file's gene order."""
    rng = np.random.default_rng(20261220)
    truth = {}

    # 1000_batch1: five types (a rare one), a low-count group, 5 genes without counts, float32 X
    counts, types, low = _planted_counts(rng, 300, [1050, 720, 360, 240, 30], zero_genes=(3, 77, 150, 222, 299),
                                         n_low=150)
    ids = [f'1000_batch1_{i}' for i in range(len(types))]
    _write_silver(silver / 'xds1000' / '1000_batch1.h5ad', '1000', 'batch1', counts, ids, _gene_ids(300), rng)
    truth['1000_batch1'] = {'ids': ids, 'types': types, 'low': low, 'file': np.zeros(len(ids), int),
                            'counts': counts}

    # 1000_batch11: 30 cells, one cluster
    counts, types, low = _planted_counts(rng, 300, [20, 10])
    ids = [f'1000_batch11_{i}' for i in range(len(types))]
    _write_silver(silver / 'xds1000' / '1000_batch11.h5ad', '1000', 'batch11', counts, ids, _gene_ids(300), rng)
    truth['1000_batch11'] = {'ids': ids, 'types': types, 'low': low, 'file': np.zeros(len(ids), int),
                             'counts': counts}

    # 47_batch0: two files in two dataset folders (in subfolders), the second file's genes in reversed order
    counts, types, low = _planted_counts(rng, 150, [350, 210, 140])
    ids = [f'47_batch0_{i}' for i in range(len(types))]
    genes = _gene_ids(150)
    _write_silver(silver / FILES_47[0], '47', 'batch0', counts[:360], ids[:360], genes, rng)
    _write_silver(silver / FILES_47[1], '47', 'batch0', counts[360:, ::-1], ids[360:], genes[::-1], rng)
    truth['47_batch0'] = {'ids': ids, 'types': types, 'low': low,
                          'file': np.repeat([0, 1], [360, 340]), 'counts': counts}

    # 78_batch3: 40 genes, int32 X, filter_pass 0 for 25 cells
    counts, types, low = _planted_counts(rng, 40, [250, 150, 100], markers=6)
    ids = [f'78_batch3_{i}' for i in range(len(types))]
    passing = np.ones(len(ids), dtype=np.int64)
    passing[rng.choice(len(ids), 25, replace=False)] = 0
    _write_silver(silver / 'xds78' / '78_batch3.h5ad', '78', 'batch3', counts, ids, _gene_ids(40), rng,
                  dtype=np.int32, obs_columns={'filter_pass': passing})
    keep = passing == 1
    truth['78_batch3'] = {'ids': [i for i, k in zip(ids, keep) if k], 'types': types[keep], 'low': low[keep],
                          'file': np.zeros(int(keep.sum()), int), 'counts': counts[keep]}

    # 78_batch9: held out (not in the composition)
    counts, _, _ = _planted_counts(rng, 40, [40], markers=6)
    _write_silver(silver / 'xds78' / '78_batch9.h5ad', '78', 'batch9', counts,
                  [f'78_batch9_{i}' for i in range(40)], _gene_ids(40), rng)
    return truth


def write_composition(path, sizes):
    """A composition table as subsample_train_split.py writes it (a comment line, then the header)."""
    lines = ['# toy_precomputed_split_train_sub1pct.pkl: train_sub1pct', 'section\tdataset_id\tN_parent\tn']
    lines += [f"{s}\t{s.split('_')[0]}\t{n}\t{max(1, n // 100)}" for s, n in sizes.items()]
    path.write_text('\n'.join(lines) + '\n')


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _main(*argv):
    """cluster_sections.main in this process (plan, status, refusals); restores the environment variables it
    sets."""
    saved = {k: os.environ.get(k) for k in ENV_KEYS}
    try:
        return cs.main([str(a) for a in argv])
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _env(**extra):
    """The environment of a subprocess: without the LSF variables of a job the tests may run in."""
    env = {k: v for k, v in os.environ.items() if not k.startswith('LSB_')}
    env.update({k: str(v) for k, v in extra.items()})
    return env


def _cli(*argv):
    """cluster_sections.py in a new process; returns the completed process."""
    return subprocess.run([sys.executable, str(SCRIPT), *[str(a) for a in argv]], capture_output=True, text=True,
                          env=_env(), timeout=900)


def _run_cli(labels, *selection):
    result = _cli('run', '--labels_folder_path', labels, *selection, '--threads', 1, *RUN_OPTIONS)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    return result


def _copy(src, dst):
    shutil.copytree(src, dst)
    return dst


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _record(labels, section):
    return json.loads((Path(labels) / 'sections' / f'{section}.json').read_text())


def _arrays(labels, section):
    with np.load(Path(labels) / 'sections' / f'{section}.npz', allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _aligned_truth(truth, section):
    """The section's truth in the npz's order (cells by ascending id64)."""
    t = truth[section]
    ids64 = sts.id64_many(t['ids'])
    order = np.argsort(ids64)
    return {'id64': ids64[order], 'types': t['types'][order], 'low': t['low'][order], 'file': t['file'][order],
            'counts': t['counts'][order]}


def _status(labels, capsys):
    capsys.readouterr()
    code = _main('status', '--labels_folder_path', labels)
    return code, capsys.readouterr().out


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def toy(tmp_path_factory):
    """The silver folders, the dataset names, the composition and a plan of them (large tier: > 1,000 cells)."""
    root = tmp_path_factory.mktemp('cluster_sections')
    truth = build_silver(root / 'silver')
    (root / 'names.txt').write_text('\n'.join(DATASETS) + '\n')
    write_composition(root / 'composition.tsv', COMPOSITION)
    labels = root / 'labels'
    code = _main('plan', '--composition_file_path', root / 'composition.tsv',
                 '--silver_directory_path', root / 'silver',
                 '--corpus_dataset_names_file_path', root / 'names.txt',
                 '--labels_folder_path', labels, '--large_threshold', LARGE_THRESHOLD)
    assert code == 0
    return {'root': root, 'silver': root / 'silver', 'names': root / 'names.txt',
            'composition': root / 'composition.tsv', 'labels': labels, 'truth': truth}


def _plan_args(toy, labels, composition=None, names=None):
    return ('plan', '--composition_file_path', composition or toy['composition'],
            '--silver_directory_path', toy['silver'],
            '--corpus_dataset_names_file_path', names or toy['names'],
            '--labels_folder_path', labels, '--large_threshold', LARGE_THRESHOLD)


@pytest.fixture(scope='module')
def clustered(toy, tmp_path_factory):
    """Every planned section clustered by one run (--sections) in a new process."""
    labels = _copy(toy['labels'], tmp_path_factory.mktemp('run1') / 'labels')
    result = _run_cli(labels, '--sections', *SECTIONS)
    return {'labels': labels, 'log': result.stdout + result.stderr}


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------

def test_plan_outputs(toy):
    labels, silver = toy['labels'], toy['silver']
    lines = (labels / 'plan.tsv').read_text().split('\n')
    assert lines[0].split('\t') == ['task_index', 'section', 'n_parent', 'n_vars', 'tier', 'files']
    assert lines[-1] == ''
    rows = [dict(zip(lines[0].split('\t'), line.split('\t'))) for line in lines[1:-1]]
    files = {
        '1000_batch1': [silver / 'xds1000' / '1000_batch1.h5ad'],
        '1000_batch11': [silver / 'xds1000' / '1000_batch11.h5ad'],
        '47_batch0': [silver / name for name in FILES_47],
        '78_batch3': [silver / 'xds78' / '78_batch3.h5ad']}
    n_vars = {'1000_batch1': 300, '1000_batch11': 300, '47_batch0': 150, '78_batch3': 40}
    expected = [(k, s, 'small') for k, s in enumerate(SMALL, 1)] + [(k, s, 'large') for k, s in enumerate(LARGE, 1)]
    assert [(int(r['task_index']), r['section'], r['tier']) for r in rows] == expected
    for r in rows:
        s = r['section']
        assert int(r['n_parent']) == COMPOSITION[s] and int(r['n_vars']) == n_vars[s]
        assert r['files'] == ';'.join(str(p.resolve()) for p in files[s])
        assert all(os.path.isabs(p) for p in r['files'].split(';'))
    assert (labels / 'tasks_small.txt').read_text() == ''.join(f'{s}\n' for s in SMALL)
    assert (labels / 'tasks_large.txt').read_text() == ''.join(f'{s}\n' for s in LARGE)
    assert (labels / 'sections').is_dir() and not (labels / 'manifest.json').exists()

    plan = json.loads((labels / 'plan.json').read_text())
    assert {'format', 'inputs', 'settings', 'created', 'code_commit', 'versions'} <= set(plan)
    assert plan['format'] == 'terra_cluster_sections_plan_v1'
    inputs = plan['inputs']
    assert inputs['composition_sha256'] == _sha256(toy['composition'])
    assert inputs['corpus_dataset_names_sha256'] == _sha256(toy['names'])
    assert (inputs['n_datasets'], inputs['n_silver_files'], inputs['n_silver_sections']) == (4, 6, 5)
    assert plan['settings']['large_threshold'] == LARGE_THRESHOLD
    assert (plan['n_sections'], plan['n_cells']) == (4, sum(COMPOSITION.values()))
    assert plan['tiers'] == {'small': {'n_sections': 3, 'n_cells': 1205, 'max_cells': 700},
                             'large': {'n_sections': 1, 'n_cells': 2400, 'max_cells': 2400}}
    assert plan['multi_file_sections']['47_batch0']['genes'] == 'reordered'
    assert list(plan['multi_file_sections']) == ['47_batch0']
    assert plan['silver_sections_not_planned'] == {'n': 1, 'sections': ['78_batch9']}
    assert plan['outputs'] == {name: _sha256(labels / name)
                               for name in ('plan.tsv', 'tasks_small.txt', 'tasks_large.txt')}
    assert plan['versions']['scanpy'] and plan['versions']['leidenalg']
    # the plan reads back as written
    read = cs.read_plan(str(labels))
    assert list(read['rows']) == SMALL + LARGE and read['tasks'] == {'small': SMALL, 'large': LARGE}


def test_plan_refusals(toy, tmp_path, caplog):
    """Refused plans write nothing (an existing plan is kept); --overwrite replaces a plan."""
    caplog.set_level(logging.ERROR, logger='cluster_sections')

    def refused(labels, match, **kwargs):
        caplog.clear()
        assert _main(*_plan_args(toy, labels, **kwargs)) == 1
        assert match in caplog.text, caplog.text

    # an existing plan, kept; --overwrite replaces it
    labels = _copy(toy['labels'], tmp_path / 'existing')
    before = {p.name: _sha256(p) for p in labels.iterdir() if p.is_file()}
    refused(labels, 'a plan exists (--overwrite replaces it)')
    assert {p.name: _sha256(p) for p in labels.iterdir() if p.is_file()} == before
    assert _main(*_plan_args(toy, labels), '--overwrite') == 0
    for name in ('plan.tsv', 'tasks_small.txt', 'tasks_large.txt'):
        assert _sha256(labels / name) == before[name]

    # cells that ignore filter_pass: 500 cells of 78_batch3 are in its file, 475 pass
    composition = tmp_path / 'mismatch.tsv'
    write_composition(composition, {**COMPOSITION, '78_batch3': 500})
    refused(tmp_path / 'mismatch', 'other cell counts', composition=composition)
    assert '78_batch3: N_parent 500, its files hold 475 cells' in caplog.text
    assert not (tmp_path / 'mismatch' / 'plan.json').exists() and not (tmp_path / 'mismatch' / 'plan.tsv').exists()

    # a section without a silver file
    composition = tmp_path / 'missing_section.tsv'
    write_composition(composition, {**COMPOSITION, '1000_batch7': 12})
    refused(tmp_path / 'missing_section', 'sections of the composition have no silver file', composition=composition)
    assert '1000_batch7' in caplog.text and not (tmp_path / 'missing_section' / 'plan.json').exists()

    # a corpus dataset without a silver folder
    names = tmp_path / 'names.txt'
    names.write_text('\n'.join(DATASETS + ['xds999']) + '\n')
    refused(tmp_path / 'missing_folder', 'have no folder', names=names)
    assert 'xds999' in caplog.text and not (tmp_path / 'missing_folder' / 'plan.json').exists()

    # not a composition table
    composition = tmp_path / 'no_columns.tsv'
    composition.write_text('# comment\nsection\tn\n1000_batch1\t24\n')
    refused(tmp_path / 'no_columns', "has no columns ['N_parent']", composition=composition)


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

def test_run_outputs_and_contract(toy, clustered):
    labels, truth = clustered['labels'], toy['truth']
    plan = cs.read_plan(str(labels))
    for section in SECTIONS:
        record, arrays = _record(labels, section), _arrays(labels, section)
        t = _aligned_truth(truth, section)
        n = len(t['id64'])
        assert CONTRACT_JSON_KEYS <= set(record), CONTRACT_JSON_KEYS - set(record)
        assert record['format'] == 'terra_cluster_sections_v1' and record['section'] == section
        assert record['files'] == plan['rows'][section]['files'] and record['n_cells'] == n == COMPOSITION[section]
        assert record['npz_sha256'] == _sha256(labels / 'sections' / f'{section}.npz')
        assert (record['resolution'], record['n_iterations'], record['seed']) == (1.0, 2, 0)
        assert record['settings']['n_top_genes'] == N_TOP_GENES and record['threads'] == 1
        # the CPU and BLAS the labels depend on (outside the settings, which status compares)
        assert set(record['platform']) == {'machine', 'cpu_model', 'numpy_cpu_features', 'threadpools'}
        assert record['platform']['cpu_model'] and set(record['platform']['numpy_cpu_features']) == {
            'AVX2', 'AVX512F', 'AVX512_SKX'}
        assert isinstance(record['platform']['threadpools'], list) and all(    # (macOS's Accelerate is not listed)
            set(p) == {'user_api', 'internal_api', 'version', 'architecture', 'threading_layer', 'num_threads'}
            for p in record['platform']['threadpools'])
        assert 'platform' not in record['settings']
        # the npz: the contract's arrays and dtypes, keyed by the id64 of the cell ids
        assert list(arrays) == ['id64', 'cluster', 'total_counts', 'n_genes']
        assert [arrays[k].dtype.str for k in arrays] == ['<u8', '<i4', '<f8', '<i4']
        assert all(a.shape == (n,) for a in arrays.values())
        assert np.array_equal(arrays['id64'], np.sort(sts.id64_many(truth[section]['ids'])))
        assert np.array_equal(arrays['id64'], t['id64']) and np.all(np.diff(arrays['id64']) > 0)
        # QC per cell, from the planted raw counts
        assert np.array_equal(arrays['total_counts'], t['counts'].sum(axis=1).astype(np.float64))
        assert np.array_equal(arrays['n_genes'], (t['counts'] > 0).sum(axis=1))
        # clusters 0..K-1 by decreasing size, with their QC medians
        cluster, k = arrays['cluster'], record['n_clusters']
        sizes = np.bincount(cluster, minlength=k)
        assert cluster.min() == 0 and cluster.max() == k - 1 == len(record['clusters']) - 1
        assert [c['size'] for c in record['clusters']] == sizes.tolist()
        assert all(a >= b for a, b in zip(sizes, sizes[1:]))
        for c, entry in enumerate(record['clusters']):
            assert set(entry) == {'cluster', 'size', 'median_total_counts', 'median_n_genes'}
            member = cluster == c
            assert entry['cluster'] == c
            assert entry['median_total_counts'] == float(np.median(arrays['total_counts'][member]))
            assert entry['median_n_genes'] == float(np.median(arrays['n_genes'][member]))
        assert record['median_total_counts'] == float(np.median(arrays['total_counts']))
        assert record['median_n_genes'] == float(np.median(arrays['n_genes']))

    # what each section exercised
    r = _record(labels, '1000_batch1')
    assert (r['n_vars'], r['n_genes_detected'], r['hvg'], r['n_comps'], r['n_neighbors']) == (300, 295, True, 50, 15)
    assert N_TOP_GENES <= r['n_genes_used'] < 295 and r['clustering'] == 'leiden' and r['counts_integer']
    r = _record(labels, '78_batch3')
    assert (r['n_vars'], r['n_genes_detected'], r['n_genes_used'], r['hvg'], r['n_comps']) == (40, 40, 40, False, 39)
    assert r['n_clusters'] >= 3 and r['counts_integer']
    r = _record(labels, '47_batch0')
    assert (r['n_vars'], r['hvg'], r['genes_of_files']) == (150, True, 'reordered') and len(r['files']) == 2
    r = _record(labels, '1000_batch11')
    assert (r['n_clusters'], r['clustering'], r['n_comps'], r['n_neighbors']) == (1, 'single_cluster', 0, 0)
    assert r['single_cluster_reason'] == 'fewer than 50 cells'
    assert not _arrays(labels, '1000_batch11')['cluster'].any()
    # progress on stdout: cells, genes, timings, clusters
    log = clustered['log']
    for text in ('[1/4] 1000_batch1', '2,400 cells, 295 of 300 genes with counts', 'HVG (seurat)', 'PCA 50 comps',
                 'neighbours k=15', 'Leiden', 'one cluster: fewer than 50 cells', 'run: 4 section(s) done'):
        assert text in log, text


def test_planted_types_recovered(toy, clustered):
    """The rare type (30 of 2,400 cells) is its own cluster; the types of the two-file section are recovered
    across its files (their genes aligned by id); the low-count group's cluster has a low median total count."""
    labels, truth = clustered['labels'], toy['truth']
    t, arrays = _aligned_truth(truth, '1000_batch1'), _arrays(labels, '1000_batch1')
    cluster = arrays['cluster']
    rare = t['types'] == RARE_TYPE
    best = np.bincount(cluster[rare]).argmax()
    assert (cluster[rare] == best).mean() >= 0.9                  # the rare cells are together
    assert rare[cluster == best].mean() >= 0.9                    # and (mostly) alone
    assert (cluster == best).sum() <= 40 and best >= 4            # one of the smallest clusters
    for planted in range(RARE_TYPE):                              # the common types are recovered too
        member = (t['types'] == planted) & ~t['low']
        assert np.bincount(cluster[member]).max() / member.sum() >= 0.9
    record = _record(labels, '1000_batch1')                       # the low-count cells' own cluster: its
    low_cluster = np.bincount(cluster[t['low']]).argmax()         # medians mark it as low quality
    assert (cluster[t['low']] == low_cluster).mean() >= 0.5 and t['low'][cluster == low_cluster].mean() >= 0.9
    assert record['clusters'][low_cluster]['median_total_counts'] < 0.5 * record['median_total_counts']
    assert record['clusters'][low_cluster]['median_n_genes'] < 0.5 * record['median_n_genes']

    t, cluster = _aligned_truth(truth, '47_batch0'), _arrays(labels, '47_batch0')['cluster']
    for planted in range(3):
        member = t['types'] == planted
        best = np.bincount(cluster[member]).argmax()
        for f in (0, 1):                                          # both files' cells of the type share it
            in_file = member & (t['file'] == f)
            assert (cluster[in_file] == best).mean() >= 0.9
        assert (t['types'][cluster == best] == planted).mean() >= 0.9


# A section past scanpy's exact kNN search (below 8,192 cells for euclidean data): 9,000 cells, a rare type of 100
LARGE_SECTION_TYPES = [4000, 2500, 1500, 900, 100]
# cluster_sections.py run in a process whose pynndescent transformer counts its fit_transform calls (with its
# n_jobs); the thread variables are set first, as main() sets them before numpy loads
SPY = '''
import os
import sys
for key in {variables!r}:
    os.environ[key] = sys.argv[1]
import pynndescent
calls = []
real = pynndescent.PyNNDescentTransformer.fit_transform


def fit_transform(self, *args, **kwargs):
    calls.append(self.n_jobs)
    return real(self, *args, **kwargs)


pynndescent.PyNNDescentTransformer.fit_transform = fit_transform
sys.path.insert(0, {folder!r})
import cluster_sections
code = cluster_sections.main(sys.argv[2:])
print('pynndescent fit_transform calls (n_jobs):', calls, flush=True)
sys.exit(code)
'''


def test_knn_path_of_8192_cells_or_more(tmp_path):
    """A section of 9,000 cells takes scanpy's kNN search of 8,192 cells or more, the path of all but about 12 of
    the 416 training sections of hst_corpus_110m (the other sections of these tests take the exact search):
    pynndescent's transformer with n_jobs = --threads (counted by a spy), then scanpy's getnnz call on its result
    (the shim, where the result is a scipy sparse array). The planted types are recovered (every cluster mostly
    one type, the rare type, 1.1 %, a cluster of its own), and two processes with the same --threads (2) write
    identical npz bytes."""
    rng = np.random.default_rng(8192)
    counts, types, _ = _planted_counts(rng, 300, LARGE_SECTION_TYPES)
    ids = [f'9_batch0_{i}' for i in range(len(types))]
    _write_silver(tmp_path / 'silver' / 'xds9' / '9_batch0.h5ad', '9', 'batch0', counts, ids, _gene_ids(300), rng)
    (tmp_path / 'names.txt').write_text('xds9\n')
    write_composition(tmp_path / 'composition.tsv', {'9_batch0': len(ids)})
    planned = tmp_path / 'planned'
    assert _main('plan', '--composition_file_path', tmp_path / 'composition.tsv',
                 '--silver_directory_path', tmp_path / 'silver', '--corpus_dataset_names_file_path',
                 tmp_path / 'names.txt', '--labels_folder_path', planned) == 0
    first, second = _copy(planned, tmp_path / 'first'), _copy(planned, tmp_path / 'second')
    spy = tmp_path / 'spy.py'
    spy.write_text(SPY.format(variables=tuple(cs.THREAD_VARIABLES), folder=str(DATA_PREPARATION)))
    argv = ['run', '--sections', '9_batch0', '--threads', '2', *RUN_OPTIONS]
    result = subprocess.run([sys.executable, str(spy), '2', *argv, '--labels_folder_path', str(first)],
                            capture_output=True, text=True, env=_env(), timeout=900)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    assert 'pynndescent fit_transform calls (n_jobs): [2]' in result.stdout, result.stdout[-2000:]
    result = _cli(*argv, '--labels_folder_path', second)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    npz = [folder / 'sections' / '9_batch0.npz' for folder in (first, second)]
    assert npz[0].read_bytes() == npz[1].read_bytes()
    record = _record(first, '9_batch0')
    assert record['n_cells'] == 9000 >= 8192 and record['threads'] == 2
    assert (record['clustering'], record['n_neighbors'], record['n_comps']) == ('leiden', 15, 50)
    cluster = _arrays(first, '9_batch0')['cluster']
    planted = types[np.argsort(sts.id64_many(ids))]                # in the npz's order (ascending id64)
    for c in range(record['n_clusters']):
        member = cluster == c
        assert np.bincount(planted[member]).max() >= 0.9 * member.sum(), (c, np.bincount(planted[member]))
    rare = planted == len(LARGE_SECTION_TYPES) - 1
    best = np.bincount(cluster[rare]).argmax()
    assert (cluster[rare] == best).mean() >= 0.9 and (planted[cluster == best] == planted[rare][0]).mean() >= 0.9


def test_relabel_by_size():
    """Labels 0..K-1 by decreasing size, ties by the original label as a number (2 < 5 < 12)."""
    labels = np.array([5, 5, 2, 2, 9, 9, 9, 1, 12, 12], dtype=np.int64)
    out = cs.relabel_by_size(labels)
    assert out.dtype == np.int32
    assert out.tolist() == [2, 2, 1, 1, 0, 0, 0, 4, 3, 3]
    assert cs.relabel_by_size(np.zeros(4, dtype=np.int64)).tolist() == [0, 0, 0, 0]


def _stand_in_venv(folder):
    """A VENV for the job script: bin/activate puts bin/ first on PATH, where bin/python runs this interpreter."""
    (folder / 'bin').mkdir(parents=True)
    (folder / 'bin' / 'activate').write_text(f'export PATH="{folder / "bin"}:$PATH"\n')
    (folder / 'bin' / 'python').write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    (folder / 'bin' / 'python').chmod(0o755)
    return folder


def _job(timeout=900, **env):
    """The job script (bash, from its folder, as bsub runs it) with these environment variables."""
    return subprocess.run(['bash', str(JOB)], cwd=DATA_PREPARATION, capture_output=True, text=True, timeout=timeout,
                          env=_env(**env))


def test_tier_task_index_job_script_and_determinism(toy, clustered, tmp_path):
    """Array elements cluster line K of their tier's task list: --tier large --task_index 1, and the job script
    as element 1 of the small tier. Both run in other processes with the same threads as the --sections run,
    and write the same npz bytes; the other sections stay missing."""
    labels = _copy(toy['labels'], tmp_path / 'labels')
    result = _run_cli(labels, '--tier', 'large', '--task_index', 1)
    assert '[1/1] 1000_batch1' in result.stdout
    job = _job(LABELS=labels, TIER='small', VENV=_stand_in_venv(tmp_path / 'venv'), LSB_JOBINDEX=1,
               LSB_DJOB_NUMPROC=1, EXTRA=' '.join(RUN_OPTIONS))
    assert job.returncode == 0, job.stdout[-4000:] + job.stderr[-4000:]
    assert 'tier small, task 1, 1 threads' in job.stdout and '[1/1] 47_batch0' in job.stdout
    assert _record(labels, '47_batch0')['command'][-6:] == ['--task_index', '1', '--threads', '1',
                                                           '--n_top_genes', '120']
    for section in SECTIONS:
        npz = labels / 'sections' / f'{section}.npz'
        if section in ('1000_batch1', '47_batch0'):
            assert npz.read_bytes() == (clustered['labels'] / 'sections' / f'{section}.npz').read_bytes(), section
            first, second = _record(labels, section), _record(clustered['labels'], section)
            assert first['npz_sha256'] == second['npz_sha256'] and first['clusters'] == second['clusters']
        else:
            assert not npz.exists() and not npz.with_suffix('.json').exists()


def test_job_script_refusals(toy, tmp_path):
    """The job script's #BSUB settings; it refuses a missing LABELS or plan, another TIER and a non-array job
    (exit 2, before the environment is loaded)."""
    assert subprocess.run(['bash', '-n', str(JOB)]).returncode == 0
    bsub = [line.split('#', 2)[1].strip() for line in JOB.read_text().splitlines() if line.startswith('#BSUB')]
    for option in ('BSUB -G team361', 'BSUB -q normal', 'BSUB -n 4', 'BSUB -M 48G',
                   'BSUB -R "select[mem>48G] rusage[mem=48G] span[hosts=1]"', 'BSUB -W 6:00',
                   'BSUB -o ../../logs/data_preparation/cluster_sections/cluster_sections_%J_%I.out',
                   'BSUB -e ../../logs/data_preparation/cluster_sections/cluster_sections_%J_%I.err'):
        assert option in bsub, option
    text = JOB.read_text()
    assert '-n 8 -M 64G -R "select[mem>64G] rusage[mem=64G] span[hosts=1]" -W 12:00' in text
    assert cs.TIER_BSUB_OPTIONS['large'] in text and 'mkdir -p ../../logs/data_preparation/cluster_sections' in text
    assert 'REPRO_COMMIT' in text and 'cluster_sections.py status' in text and 'cluster_sections.py plan' in text

    def refused(match, **env):
        job = _job(timeout=60, VENV=tmp_path / 'no_venv', **env)
        assert job.returncode == 2 and match in job.stderr, job.stderr

    refused('set LABELS')
    refused('holds no plan.json', LABELS=tmp_path)
    refused("TIER='medium'", LABELS=toy['labels'], TIER='medium', LSB_JOBINDEX=1)
    refused('not an array element', LABELS=toy['labels'])


def test_skip_and_overwrite(clustered, tmp_path, caplog):
    """A done section is skipped (its files untouched); --overwrite redoes it (same npz)."""
    caplog.set_level(logging.INFO, logger='cluster_sections')
    labels = _copy(clustered['labels'], tmp_path / 'labels')
    files = {p.name: p.read_bytes() for p in (labels / 'sections').iterdir()}
    assert _main('run', '--labels_folder_path', labels, '--sections', *SECTIONS, '--threads', 1,
                 *RUN_OPTIONS) == 0
    assert {p.name: p.read_bytes() for p in (labels / 'sections').iterdir()} == files
    assert caplog.text.count('done; skipped (--overwrite redoes it)') == 4

    caplog.clear()
    assert _main('run', '--labels_folder_path', labels, '--sections', '1000_batch11', '--threads', 1,
                 '--overwrite', *RUN_OPTIONS) == 0
    assert 'replacing the earlier result of 1000_batch11' in caplog.text
    record = _record(labels, '1000_batch11')
    assert '--overwrite' in record['command']
    assert (labels / 'sections' / '1000_batch11.npz').read_bytes() == files['1000_batch11.npz']
    assert (labels / 'sections' / '1000_batch11.json').read_bytes() != files['1000_batch11.json']


def test_run_refusals(toy, tmp_path, caplog):
    caplog.set_level(logging.ERROR, logger='cluster_sections')
    labels = _copy(toy['labels'], tmp_path / 'labels')

    def refused(match, *args, folder=labels):
        caplog.clear()
        assert _main('run', '--labels_folder_path', folder, *args, '--threads', 1) == 1
        assert match in caplog.text, caplog.text

    refused('no plan', '--sections', '78_batch3', folder=tmp_path)
    refused('tasks_small.txt lists 3 sections', '--tier', 'small', '--task_index', 4)
    refused('tasks_large.txt lists 1 sections', '--tier', 'large', '--task_index', 0)
    refused('sections not in the plan', '--sections', '78_batch9')
    refused('not both', '--sections', '78_batch3', '--tier', 'small', '--task_index', 1)
    refused('give --sections, or --tier and --task_index', '--tier', 'small')
    refused('--n_top_genes: use 2 or more', '--sections', '78_batch3', '--n_top_genes', 1)
    with open(labels / 'plan.tsv', 'a') as fh:
        fh.write('\n')
    refused('not the file plan.json records', '--sections', '78_batch3')
    assert not any((labels / 'sections').iterdir())


def test_silver_changes_and_cell_id_problems(tmp_path, caplog):
    """Sections whose files changed after the plan, with a repeated cell id, or a cell id of another section
    fail (a .failed file, exit 1; the other sections still run); status reports them as failed."""
    caplog.set_level(logging.INFO, logger='cluster_sections')
    rng = np.random.default_rng(5)
    silver = tmp_path / 'silver'
    sizes = {'5_batch0': 60, '5_batch1': 30, '5_batch2': 20, '5_batch3': 20}
    for section, n in sizes.items():
        counts, _, _ = _planted_counts(rng, 30, [n], markers=5)
        ids = [f'{section}_{i}' for i in range(n)]
        if section == '5_batch1':
            ids[7] = ids[3]                           # a repeated cell id
        if section == '5_batch2':
            ids[0] = '5_batch20_0'                    # a cell of another section (a prefix pair)
        _write_silver(silver / 'xds5' / f'{section}.h5ad', '5', section.split('_')[1], counts, ids, _gene_ids(30),
                      rng)
    (tmp_path / 'names.txt').write_text('xds5\n')
    write_composition(tmp_path / 'composition.tsv', sizes)
    labels = tmp_path / 'labels'
    assert _main('plan', '--composition_file_path', tmp_path / 'composition.tsv', '--silver_directory_path', silver,
                 '--corpus_dataset_names_file_path', tmp_path / 'names.txt', '--labels_folder_path', labels) == 0
    # 5_batch0 loses a cell after the plan
    counts, _, _ = _planted_counts(rng, 30, [59], markers=5)
    _write_silver(silver / 'xds5' / '5_batch0.h5ad', '5', 'batch0', counts, [f'5_batch0_{i}' for i in range(59)],
                  _gene_ids(30), rng)
    caplog.clear()
    assert _main('run', '--labels_folder_path', labels, '--sections', *sizes, '--threads', 1) == 1
    failed = {s: json.loads((labels / 'sections' / f'{s}.failed').read_text())['error']
              for s in sizes if (labels / 'sections' / f'{s}.failed').exists()}
    assert set(failed) == {'5_batch0', '5_batch1', '5_batch2'}
    assert 'its files hold 59 cells, plan.tsv 60' in failed['5_batch0'] and 'plan again' in failed['5_batch0']
    assert 'occur more than once' in failed['5_batch1'] and '5_batch1_3' in failed['5_batch1']
    assert 'not of the section' in failed['5_batch2'] and '5_batch20_0' in failed['5_batch2']
    assert (labels / 'sections' / '5_batch3.json').exists()            # the other section ran
    assert '3 of 4 sections failed' in caplog.text
    assert not (labels / 'sections' / '5_batch0.json').exists()


def test_cell_id64_checks(monkeypatch):
    values = np.asarray(['7_batch2_0', '7_batch2_1', '7_batch2_x'], dtype=object)
    assert np.array_equal(cs.cell_id64('7_batch2', values), sts.id64_many(values.tolist()))
    with pytest.raises(cs.Failure, match='occur more than once'):
        cs.cell_id64('7_batch2', np.asarray(['7_batch2_0', '7_batch2_0'], dtype=object))
    with pytest.raises(cs.Failure, match='not of the section'):
        cs.cell_id64('7_batch2', np.asarray(['7_batch2_0', '7_batch21_0'], dtype=object))
    with pytest.raises(cs.Failure, match='not strings'):
        cs.cell_id64('7_batch2', np.asarray(['7_batch2_0', None], dtype=object))
    # patch the module the script imports when it runs: another test file in the same session (e.g.
    # test_cluster_stratified_split.py) may have registered its own copy of subsample_train_split since `sts`
    monkeypatch.setattr(cs._sts(), 'id64_many', lambda texts: np.asarray([5, 9, 5], dtype=np.uint64))
    with pytest.raises(cs.Failure, match='id64 values are shared by different cell ids'):
        cs.cell_id64('7_batch2', values)


def test_shared_genes():
    a, b = ['g1', 'g2', 'g3'], ['g3', 'g1', 'g2']
    assert cs.shared_genes([a, a], 's', ['x', 'y']) == (a, 'identical')
    assert cs.shared_genes([a, b], 's', ['x', 'y']) == (a, 'reordered')
    assert cs.shared_genes([a, ['g2', 'g4', 'g1']], 's', ['x', 'y']) == (['g1', 'g2'], 'shared')
    with pytest.raises(cs.Failure, match='no gene in common'):
        cs.shared_genes([a, ['g7']], 's', ['x', 'y'])
    with pytest.raises(cs.Failure, match='repeats gene ids'):
        cs.shared_genes([a, ['g1', 'g1', 'g2']], 's', ['x', 'y'])


def test_getnnz_shim():
    """The shim gives scipy's sparse arrays (which have no getnnz in scipy 1.15, the farm's, and 1.17) the getnnz
    of the sparse matrices, and changes nothing where they have it."""
    had = {name: hasattr(getattr(sp, name), 'getnnz') for name in ('csr_array', 'csc_array', 'coo_array')
           if hasattr(sp, name)}
    original = {name: getattr(sp, name).getnnz for name, has in had.items() if has}
    added = cs._add_getnnz_to_sparse_arrays()
    assert set(added) <= {name for name, has in had.items() if not has}
    assert {name: getattr(sp, name).getnnz for name in original} == original    # untouched where present
    matrix = sp.random(30, 20, density=0.2, format='csr', random_state=0)
    for name in had:
        array = getattr(sp, name)(matrix)
        assert array.getnnz() == matrix.getnnz()
        for axis in (0, 1):
            assert np.array_equal(array.getnnz(axis=axis), matrix.getnnz(axis=axis))
    assert cs._add_getnnz_to_sparse_arrays() == []


# ---------------------------------------------------------------------------
# status and the manifest
# ---------------------------------------------------------------------------

def test_status_and_manifest(toy, clustered, tmp_path, capsys, caplog):
    # before the clustering
    code, out = _status(toy['labels'], capsys)
    assert code == 3 and 'done: 0, missing: 4, failed: 0' in out
    assert 'missing (4): 47_batch0 78_batch3 1000_batch1 1000_batch11' in out and 'no manifest' in out
    assert 'array elements to (re)submit: small [1-3]; large [1]\n' in out
    assert 'resubmit only elements that bjobs no longer lists' in out
    labels = toy['labels']
    assert f'  mkdir -p ../../logs/data_preparation/cluster_sections && LABELS={labels} TIER=small bsub -J "cluster_sections_small[1-3]" < cluster_sections.lsf\n' in out
    assert (f'  mkdir -p ../../logs/data_preparation/cluster_sections && LABELS={labels} TIER=large bsub -J "cluster_sections_large[1]" -n 8 -M 64G -R "select[mem>64G] '
            'rusage[mem=64G] span[hosts=1]" -W 12:00 < cluster_sections.lsf\n') in out
    assert not (toy['labels'] / 'manifest.json').exists()

    # one section not done: element 2 of the small tier
    labels = _copy(clustered['labels'], tmp_path / 'labels')
    (labels / 'sections' / '78_batch3.json').unlink()
    code, out = _status(labels, capsys)
    assert code == 3 and 'done: 3, missing: 1, failed: 0' in out and 'missing (1): 78_batch3' in out
    assert 'array elements to (re)submit: small [2]\n' in out
    assert f'  mkdir -p ../../logs/data_preparation/cluster_sections && LABELS={labels} TIER=small bsub -J "cluster_sections_small[2]" < cluster_sections.lsf\n' in out
    assert 'TIER=large' not in out
    assert not (labels / 'manifest.json').exists()

    # complete
    labels = _copy(clustered['labels'], tmp_path / 'complete')
    code, out = _status(labels, capsys)
    assert code == 0 and 'done: 4, missing: 0, failed: 0' in out and 'complete: wrote' in out
    assert 'missing (' not in out and 'array elements' not in out
    assert '1 sections are one cluster (fewer than 50 cells: 1)' in out
    assert 'threads of the done sections: 1 (4 sections)' in out
    cpu = _record(labels, '1000_batch1')['platform']['cpu_model']
    assert f'CPUs of the done sections: {cpu} (4 sections)' in out
    manifest = json.loads((labels / 'manifest.json').read_text())
    assert manifest['format'] == 'terra_cluster_sections_manifest_v1'
    assert (manifest['n_sections'], manifest['n_cells']) == (4, sum(COMPOSITION.values()))
    assert manifest['settings'] == _record(labels, '1000_batch1')['settings']
    assert manifest['settings']['n_top_genes'] == N_TOP_GENES
    assert list(manifest['sections']) == ['47_batch0', '78_batch3', '1000_batch1', '1000_batch11']
    for section, entry in manifest['sections'].items():
        record = _record(labels, section)
        assert entry == {'n_cells': record['n_cells'], 'n_clusters': record['n_clusters'],
                         'npz_sha256': _sha256(labels / 'sections' / f'{section}.npz')}
    text = (labels / 'manifest.json').read_text()
    code, out = _status(labels, capsys)                       # unchanged sections: the same manifest
    assert code == 0 and 'is up to date' in out and (labels / 'manifest.json').read_text() == text

    # the recipe text reworded in one section (a later commit's wording; the same parameters and npz): the same
    # settings for run and status, a manifest
    reworded = _copy(labels, tmp_path / 'reworded')
    path = reworded / 'sections' / '1000_batch11.json'
    record = json.loads(path.read_text())
    record['settings']['recipe'] += '; kNN: pynndescent for 8,192 cells or more'
    path.write_text(json.dumps(record, indent=2))
    (reworded / 'manifest.json').unlink()
    caplog.set_level(logging.INFO, logger='cluster_sections')
    caplog.clear()
    assert _main('run', '--labels_folder_path', reworded, '--sections', '1000_batch11', '--threads', 1,
                 *RUN_OPTIONS) == 0
    assert '1000_batch11: done; skipped' in caplog.text and 'other settings' not in caplog.text
    code, out = _status(reworded, capsys)
    assert code == 0 and 'mixed settings' not in out and (reworded / 'manifest.json').exists()

    # mixed settings: one section redone with another resolution
    mixed = _copy(labels, tmp_path / 'mixed')
    assert _main('run', '--labels_folder_path', mixed, '--sections', '1000_batch11', '--threads', 1, '--overwrite',
                 '--resolution', '0.5', *RUN_OPTIONS) == 0
    assert not (mixed / 'manifest.json').exists()             # a written section removes the manifest
    code, out = _status(mixed, capsys)
    assert code == 3 and 'mixed settings' in out and not (mixed / 'manifest.json').exists()
    assert '"resolution": 0.5' in out and '"recipe"' not in out


def test_lsf_index_list():
    """Task indices as LSF array index lists (status prints them for resubmission)."""
    assert cs.lsf_index_list([7, 1, 2, 3]) == '1-3,7'
    assert cs.lsf_index_list(iter([5])) == '5' and cs.lsf_index_list([]) == ''
    assert cs.lsf_index_list([1, 3, 5, 3]) == '1,3,5'
    assert cs.lsf_index_list([2, 3, 4, 5, 9, 10, 12]) == '2-5,9-10,12'


def test_sha256_check_and_redo(clustered, tmp_path, capsys, caplog):
    """An npz other than its json's sha256 makes the section failed (status exit 3, the manifest removed); a run
    without --overwrite redoes it."""
    labels = _copy(clustered['labels'], tmp_path / 'labels')
    assert _status(labels, capsys)[0] == 0 and (labels / 'manifest.json').exists()
    npz = labels / 'sections' / '1000_batch11.npz'
    original = npz.read_bytes()
    arrays = _arrays(labels, '1000_batch11')
    arrays['total_counts'] = arrays['total_counts'] + 1.0     # a valid npz, other bytes
    npz.write_bytes(cs.npz_bytes(arrays))
    code, out = _status(labels, capsys)
    assert code == 3 and 'done: 3, missing: 0, failed: 1' in out
    assert "failed: 1000_batch11: its npz's sha256 is not the json's npz_sha256" in out
    assert 'array elements to (re)submit: small [3]\n' in out
    assert f'  mkdir -p ../../logs/data_preparation/cluster_sections && LABELS={labels} TIER=small bsub -J "cluster_sections_small[3]" < cluster_sections.lsf\n' in out
    assert 'removed the stale' in out and not (labels / 'manifest.json').exists()

    caplog.set_level(logging.INFO, logger='cluster_sections')
    assert _main('run', '--labels_folder_path', labels, '--sections', '1000_batch11', '--threads', 1,
                 *RUN_OPTIONS) == 0
    assert 'its result is invalid' in caplog.text
    assert npz.read_bytes() == original
    assert _status(labels, capsys)[0] == 0

    # an npz that is not one, and a json that names other files
    npz.write_bytes(b'not an npz')
    record = _record(labels, '1000_batch11')
    record['npz_sha256'] = _sha256(npz)
    (labels / 'sections' / '1000_batch11.json').write_text(json.dumps(record))
    code, out = _status(labels, capsys)
    assert code == 3 and 'its npz cannot be read' in out
    record['files'] = ['/elsewhere.h5ad']
    (labels / 'sections' / '1000_batch11.json').write_text(json.dumps(record))
    code, out = _status(labels, capsys)
    assert code == 3 and "its files are not the plan's" in out


def test_labels_read_by_the_subset_builder(clustered, tmp_path, capsys):
    """The other side of the contract: cluster_stratified_split.py's readers accept the manifest and every
    section's json and npz, without median warnings."""
    if not SPLIT_SCRIPT.is_file():
        pytest.skip('cluster_stratified_split.py is not in this checkout')
    css = _load('cluster_stratified_split_reader', SPLIT_SCRIPT)
    if not (hasattr(css, 'read_manifest') and hasattr(css, 'read_section_labels')):
        pytest.skip('cluster_stratified_split.py has no read_manifest / read_section_labels')
    labels = _copy(clustered['labels'], tmp_path / 'labels')
    assert _status(labels, capsys)[0] == 0
    manifest, digest = css.read_manifest(str(labels))
    assert digest == _sha256(labels / 'manifest.json') and sorted(manifest['sections']) == sorted(SECTIONS)
    for section, entry in manifest['sections'].items():
        read = css.read_section_labels(str(labels), section, entry)
        assert read['warnings'] == []
        assert np.array_equal(read['id64'], _arrays(labels, section)['id64'])
        assert np.array_equal(read['cluster'], _arrays(labels, section)['cluster'])
