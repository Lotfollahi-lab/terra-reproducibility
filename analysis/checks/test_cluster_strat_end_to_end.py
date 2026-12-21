"""
End-to-end test of the cluster-stratified training subset, from silver files to the data path of TERRA's train()
(rebuttal/cluster_strat_2026-12-20/DESIGN.md), every step by the scripts and job scripts the farm runs:

  synthetic silver files with planted cell types
  -> TERRA's tokenizer (compact storage, all five metatokens, as in
     test_subsample_train_split.py's test_special_values_of_terra_tokenized_corpus): a corpus of 6 tokenized
     files in 3 arrow files, one section in two runs of rows with a held-out section between them
  -> the parent split (save_precomputed_split, the held-out batch id excluded) and its lengths lists of the
     layouts 3x16 and 2x8 (save_layout_n_nonzero_tokens.py)
  -> the baseline subset, 25 % (subsample_train_split.py)
  -> cluster_sections.py plan; run, every array element of both tiers through cluster_sections.lsf (the
     elements of a tier at the same time); status (exit 3 before the large tier, then 0 with manifest.json)
  -> cluster_stratified_split.py, a dry run, then the real run
  -> checks/check_cluster_split.py
  -> TERRA's prepare_dataset in train mode with a minimal config naming the new split and its lengths list,
     train()'s check of the list and the cell dataset train() builds, for both layouts.

The data: 60 genes (those of TERRA's tiny test model); types A, B, C and a rare type R, each with 8 marker genes
at 30 x a shared profile, and a low-count group L (a fifteenth of the library size, on an ambient profile; most
of its cells have fewer than 8 genes, so the lengths of both layouts vary):
  ds1_b0   800 cells: A 360, B 200, C 140, L 70, R 30   the large tier (--large_threshold 600)
  ds2_b0   460 cells: A 220, B 150, C 70, R 20          two files in two dataset folders (250 + 210 cells,
                                                         the second file's genes reversed)
  ds2_b1   300 cells: A 170, B 110, R 20
  ds3_b0    40 cells: A 25, B 15                        fewer than 50 cells: one cluster
  ds1_b1   120 cells: A 60, B 40, R 20                  held out: not in the parent split, not planned

What is checked:
- the corpus holds exactly the silver cells; the plan's tiers and task lists (largest first), the two-file
  section's files in path order, the held-out section not planned; status before and after the large tier; the
  labels (id64 of the corpus cell ids, the npz the json and manifest name); the rare type and the low-count group
  recovered as clusters of their own (the planted truth);
- the subset: the baseline's total and per-section counts (by independent parsing of the corpus cell ids at its
  rows), only rows of the parent, no held-out row; the rare type's share of the index cells rises against the
  baseline (in total and in every section that has it); the low-count cluster is flagged low quality and keeps
  its proportional share; coupled with the baseline (within every cluster one subset holds the other, the
  one-cluster section has exactly the baseline's rows); the dry run selects the same rows and writes nothing;
  check_cluster_split.py passes (the cells of the subset and the baseline recomputed from the label files);
- TERRA: prepare_dataset (the split's record passes the held-out check), train()'s _check_n_nonzero_lengths,
  init_cell_dataset as train() calls it (it runs check_n_nonzero_tokens on compact data), check_n_nonzero_tokens
  on every row, the lists equal TERRA's lengths at the rows and every index cell the cell dataset returns holds
  as many gene tokens as its list entry; the baseline's list, as long as the new one, is refused for the new
  split; make_test_run_configs.py accepts the lists.

  local:   PYTHONPATH=<terra>/src python -m pytest analysis/checks/test_cluster_strat_end_to_end.py -q -p no:cacheprovider
  farm22:  as test_subsample_train_split.py: run_terra_tests.lsf with
           PYTEST_ARGS="-q -p no:cacheprovider $PWD/test_cluster_strat_end_to_end.py"
Needs TERRA's tests folder (the tiny model fixture), bash, scanpy, leidenalg, igraph and pynndescent; about 35 s
on a laptop.
"""

import collections
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import logging
import os
import pickle
import shutil
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

datasets = pytest.importorskip('datasets')
terra = pytest.importorskip('terra')
for _name in ('anndata', 'h5py', 'pandas', 'scipy', 'scanpy', 'leidenalg', 'igraph', 'pynndescent'):
    pytest.importorskip(_name)

import anndata as ad  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from terra.datasets import prepare_dataset  # noqa: E402
from terra.datasets.cell_datasets import init_cell_dataset  # noqa: E402
from terra.datasets.compact import (check_n_nonzero_tokens,  # noqa: E402
                                    layout_n_nonzero_tokens)
from terra.datasets.utils import save_precomputed_split  # noqa: E402
from terra.tokenizers.params import TOKENIZER_PARAMS_FILE  # noqa: E402
from terra.training.train import _check_n_nonzero_lengths  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CHECKS = REPO / 'analysis' / 'checks'
DATA_PREPARATION = REPO / 'analysis' / 'data_preparation'
CS_SCRIPT = DATA_PREPARATION / 'cluster_sections.py'
CS_JOB = DATA_PREPARATION / 'cluster_sections.lsf'
CSS_SCRIPT = DATA_PREPARATION / 'cluster_stratified_split.py'
CHECKER = DATA_PREPARATION / 'checks' / 'check_cluster_split.py'


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# The subsample tests' helpers: their module loads subsample_train_split.py (which the clustering and split
# scripts import) and TERRA's tiny model fixture
tsts = _load('test_subsample_train_split_for_cs_end_to_end', CHECKS / 'test_subsample_train_split.py')
sts = tsts.sts
slnt = tsts.slnt
css = _load('cluster_stratified_split_end_to_end', CSS_SCRIPT)
assert css.sts is sts
cs = _load('cluster_sections_end_to_end', CS_SCRIPT)

if tsts.TINY_CONFTEST.is_file():
    tiny = tsts.tiny  # the fixture

pytestmark = pytest.mark.skipif(not tsts.TINY_CONFTEST.is_file(),
                                reason='no TERRA tests folder (the tiny model fixture)')


@pytest.fixture(scope='module', autouse=True)
def _this_modules_scripts():
    """While this module's tests run, subsample_train_split resolves to the module the split script and the
    clustering script use: other test modules of the same pytest session load it again under its name (worker
    processes could only be given functions that pickle by that name)."""
    with pytest.MonkeyPatch.context() as m:
        m.setitem(sys.modules, 'subsample_train_split', sts)
        yield

NAME = 'cs_e2e_compact_knn_3'
BASELINE = 'train_sub25pct'
SPLIT = 'train_sub25pct_cs_a0p5'
LAYOUTS = ['3x16', '2x8']
HELDOUT = ['ds1_b1']
LARGE_THRESHOLD = 600
TYPES = ('A', 'B', 'C', 'R')
RARE, LOW = 'R', 'L'
# planted cells per type and section (L: the low-count group)
SECTIONS = {
    'ds1_b0': {'A': 360, 'B': 200, 'C': 140, 'L': 70, 'R': 30},
    'ds2_b0': {'A': 220, 'B': 150, 'C': 70, 'R': 20},
    'ds2_b1': {'A': 170, 'B': 110, 'R': 20},
    'ds3_b0': {'A': 25, 'B': 15},
    'ds1_b1': {'A': 60, 'B': 40, 'R': 20},
}
TRAINING = ['ds1_b0', 'ds2_b0', 'ds2_b1', 'ds3_b0']
# silver files in corpus row order: path below the silver root, section, its cells [start, stop), genes reversed
FILES = [
    ('xds1/ds1_b0.h5ad', 'ds1_b0', 0, 800, False),
    ('xds2-S1/outs/ds2_b0_part1.h5ad', 'ds2_b0', 0, 250, False),
    ('xds1/ds1_b1.h5ad', 'ds1_b1', 0, 120, False),
    ('xds3/ds3_b0.h5ad', 'ds3_b0', 0, 40, False),
    ('xds2-S2/outs/ds2_b0_part2.h5ad', 'ds2_b0', 250, 460, True),
    ('xds2/ds2_b1.h5ad', 'ds2_b1', 0, 300, False),
]
DATASET_FOLDERS = ['xds1', 'xds2-S1', 'xds2-S2', 'xds2', 'xds3']
# batch special values the tiny model's token dictionary lacks (appended: the others keep their values)
NEW_SPECIAL_VALUES = ['spv_ds2_b0', 'spv_ds2_b1', 'spv_ds3_b0']
ENV_KEYS = tuple(cs.THREAD_VARIABLES) + ('HDF5_USE_FILE_LOCKING',)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _section_of(cell_id):
    """The section (TERRA's batch id) of a cell id, parsed independently of the scripts."""
    fields = cell_id.split('_')
    return f'{fields[0]}_{fields[1]}'


def _snapshot(*folders):
    """Every file below the folders (path -> sha256)."""
    return {str(p): _sha256(p) for folder in folders for p in sorted(Path(folder).rglob('*')) if p.is_file()}


def _env(**extra):
    """The environment of a subprocess: without the LSF variables of a job the tests may run in."""
    env = {k: v for k, v in os.environ.items() if not k.startswith('LSB_')}
    env.update({k: str(v) for k, v in extra.items()})
    return env


def _main(*argv):
    """cluster_sections.main in this process (plan, status); returns (exit code, stdout); restores the
    environment variables it sets."""
    saved = {k: os.environ.get(k) for k in ENV_KEYS}
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            code = cs.main([str(a) for a in argv])
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return code, out.getvalue()


def _stand_in_venv(folder):
    """A VENV for the job script: bin/activate puts bin/ first on PATH, where bin/python runs this interpreter."""
    (folder / 'bin').mkdir(parents=True)
    (folder / 'bin' / 'activate').write_text(f'export PATH="{folder / "bin"}:$PATH"\n')
    (folder / 'bin' / 'python').write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    (folder / 'bin' / 'python').chmod(0o755)
    return folder


def _array(labels, tier, n_elements, venv, logs):
    """The LSF array of a tier: cluster_sections.lsf as elements 1..n (LSB_JOBINDEX), one slot each, all at the
    same time, from the script's folder as bsub runs it; returns their logs."""
    running = []
    for k in range(1, n_elements + 1):
        log = logs / f'cluster_sections_{tier}_{k}.out'
        with open(log, 'w') as fh:
            running.append((k, log, subprocess.Popen(
                ['bash', str(CS_JOB)], cwd=DATA_PREPARATION, stdout=fh, stderr=subprocess.STDOUT,
                env=_env(LABELS=labels, TIER=tier, VENV=venv, LSB_JOBINDEX=k, LSB_DJOB_NUMPROC=1))))
    texts = []
    for k, log, process in running:
        code = process.wait(timeout=900)
        text = log.read_text()
        assert code == 0, f'{tier}[{k}] exited {code}:\n{text[-4000:]}'
        texts.append(text)
    return texts


# ---------------------------------------------------------------------------
# Synthetic silver files and the corpus
# ---------------------------------------------------------------------------

def _profiles(rng, n_genes):
    """Expression profiles (summing to 1) of the planted types (8 marker genes each at 30 x a shared gamma(2, 1)
    profile) and of the low-count group (the shared profile with 5 other genes 20 x higher, as in damaged or
    empty cells)."""
    base = rng.gamma(2.0, 1.0, n_genes)
    genes = rng.permutation(n_genes)
    profiles = {}
    for k, t in enumerate(TYPES):
        p = base.copy()
        p[genes[8 * k:8 * k + 8]] *= 30.0
        profiles[t] = p / p.sum()
    ambient = base.copy()
    ambient[genes[8 * len(TYPES):8 * len(TYPES) + 5]] *= 20.0
    profiles[LOW] = ambient / ambient.sum()
    return profiles


def _section_counts(rng, profiles, sizes):
    """Raw counts (cells x genes) of a section's planted cells in random order, and their types: Poisson around
    the type's profile times a log-normal library size (median 150 counts, sigma 0.6; a fifteenth for L); every
    cell has a count."""
    types = np.repeat(list(sizes), list(sizes.values()))
    rng.shuffle(types)
    library = rng.lognormal(np.log(150.0), 0.6, len(types))
    library[types == LOW] /= 15.0
    counts = rng.poisson(library[:, None] * np.stack([profiles[t] for t in types]))
    counts[counts.sum(axis=1) == 0, 0] = 1
    return counts, types


def _write_silver(path, section, counts, cell_ids, symbols, ensembl, uns, rng, reverse_genes):
    """A silver-style h5ad: CSR raw counts (float32), obs cell_id (index: other names), var index gene symbols
    with ensembl_id, obsm spatial, uns dataset_id, batch, assay, species and tissue."""
    order = np.arange(len(symbols))[::-1] if reverse_genes else np.arange(len(symbols))
    obs = pd.DataFrame({'cell_id': list(cell_ids)}, index=[f'obs{i}' for i in range(len(cell_ids))])
    var = pd.DataFrame({'ensembl_id': [ensembl[g] for g in order]}, index=[symbols[g] for g in order])
    adata = ad.AnnData(X=sp.csr_matrix(counts[:, order].astype(np.float32)), obs=obs, var=var)
    adata.obsm['spatial'] = rng.uniform(0, 1000, size=(len(cell_ids), 2))
    dataset_id, batch = section.split('_')
    adata.uns.update(dataset_id=dataset_id, batch=batch, **uns)
    path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(path)


def _tokenize(path, bundle, cache):
    """A silver file harmonized and tokenized by TERRA for the model in `bundle`, with compact storage and all
    special values (inference tokenization, as the corpus build tokenizes)."""
    from terra import harmonize_adata, tokenize_adata
    from terra.tokenizers import cell_tokenizers

    class Compact(cell_tokenizers.CellGraphTokenizer):
        def __init__(self, **kwargs):
            super().__init__(storage_format='compact', **kwargs)
    adata = ad.read_h5ad(path)
    harmonized = harmonize_adata(adata, gene_mapping_dict_file_path=str(bundle / 'ensembl_dictionary.pkl'),
                                 min_genes_per_cell=0, min_cells_per_gene=0)
    assert harmonized.n_obs == adata.n_obs and harmonized.n_vars == adata.n_vars
    with pytest.MonkeyPatch.context() as m:
        m.setattr(cell_tokenizers, 'CellGraphTokenizer', Compact)
        return tokenize_adata(harmonized, model_folder_path=str(bundle), cache_directory_path=str(cache), nproc=1,
                              processing_mode='sequential', include_special_tokens=True).with_format(None)


@pytest.fixture(scope='module')
def e2e(tiny, tmp_path_factory):
    """Runs the chain once (see the module docstring); returns its folders, results and the planted truth."""
    root = tmp_path_factory.mktemp('cs_e2e')
    silver, labels, logs = root / 'silver', root / 'labels', root / 'logs'
    gold = root / 'DATASETS' / 'gold' / 'cell-graph-tokenizer' / 'toy'
    tok = root / 'DATASETS' / 'tokenizer'
    for folder in (gold, tok, logs):
        folder.mkdir(parents=True)

    # the tiny model, with the batch special values of the new sections
    config = copy.deepcopy(tiny.configs['112M'])
    config['meta']['special_tokens'] = ['batch', 'gene_panel', 'assay', 'species', 'tissue']
    bundle = tiny.bundle('cs_e2e_all_metatokens', config)
    token_dict = pickle.loads((bundle / 'token_dictionary.pkl').read_bytes())
    for key in NEW_SPECIAL_VALUES:
        token_dict[key] = len(token_dict)
    (bundle / 'token_dictionary.pkl').write_bytes(pickle.dumps(token_dict))
    shutil.copy(bundle / 'token_dictionary.pkl', tok / sts.DEFAULT_TOKEN_DICTIONARY)
    mapping = pickle.loads((bundle / 'ensembl_dictionary.pkl').read_bytes())
    symbols = list(mapping)
    ensembl = [mapping[s] for s in symbols]
    uns = {k: tiny.uns[k] for k in ('assay', 'species', 'tissue')}

    # silver files with planted types
    rng = np.random.default_rng(20261221)
    profiles = _profiles(rng, len(symbols))
    cells = {}
    truth = {}
    for section, sizes in SECTIONS.items():
        counts, types = _section_counts(rng, profiles, sizes)
        ids = [f'{section}_c{i}' for i in range(len(types))]
        cells[section] = (counts, ids)
        truth.update(zip(ids, types.tolist()))
    for rel, section, start, stop, reverse in FILES:
        counts, ids = cells[section]
        _write_silver(silver / rel, section, counts[start:stop], ids[start:stop], symbols, ensembl, uns, rng,
                      reverse)

    # the corpus: the files tokenized one by one, in FILES order, saved in 3 arrow files
    parts = [_tokenize(silver / rel, bundle, root / f'cache_{k}') for k, (rel, *_) in enumerate(FILES)]
    corpus = gold / f'{NAME}.dataset'
    datasets.concatenate_datasets(parts).save_to_disk(str(corpus), num_shards=3)
    data_config = config['data']
    (corpus / TOKENIZER_PARAMS_FILE).write_text(json.dumps({
        'tokenizer': 'CellGraphTokenizer', 'storage_format': 'compact',
        'model_input_size': data_config['model_input_size'], 'n_neighs': data_config['n_neighs'],
        'token_dictionary_sha256': _sha256(bundle / 'token_dictionary.pkl')}))
    ds = datasets.load_from_disk(str(corpus))
    cell_ids = list(ds['cell_id'])
    assert cell_ids == [i for _, section, a, b, _ in FILES for i in cells[section][1][a:b]]

    # the parent split (the held-out section excluded) and its lengths lists
    parent_rows = [r for r, c in enumerate(cell_ids) if _section_of(c) not in HELDOUT]
    save_precomputed_split(ds, parent_rows, str(tok / f'{NAME}_precomputed_split_train.pkl'),
                           excluded_batch_ids=list(HELDOUT))
    slnt.main(Namespace(tokenized_data_folder_path=str(corpus), tokenizer_folder_path=str(tok), split='train',
                        precomputed_split=None, layouts=list(LAYOUTS), output_folder_path=None, workers=1,
                        overwrite=False))

    # the baseline subset
    baseline = tsts._run({'corpus': corpus, 'tok': tok}, None, fractions=['0.25'], layouts=list(LAYOUTS))
    assert baseline['batch_mismatches'] == [] and baseline['sections'] == TRAINING

    # clustering: plan, the small tier's array, status (incomplete), the large tier's array, status
    names = root / 'corpus_dataset_names.txt'
    names.write_text('\n'.join(DATASET_FOLDERS) + '\n')
    composition = tok / f'{NAME}_subsample_{BASELINE}_composition.tsv'
    plan_code, plan_out = _main('plan', '--composition_file_path', composition, '--silver_directory_path', silver,
                                '--corpus_dataset_names_file_path', names, '--labels_folder_path', labels,
                                '--large_threshold', LARGE_THRESHOLD)
    assert plan_code == 0, plan_out
    venv = _stand_in_venv(root / 'venv')
    small_logs = _array(labels, 'small', 3, venv, logs)
    status_small = _main('status', '--labels_folder_path', labels)
    large_logs = _array(labels, 'large', 1, venv, logs)
    status = _main('status', '--labels_folder_path', labels)

    # the subset: a dry run, then the real run
    argv = ['--tokenized_data_folder_path', str(corpus), '--tokenizer_folder_path', str(tok),
            '--labels_folder_path', str(labels), '--baseline_split', BASELINE, '--layouts', *LAYOUTS,
            '--workers', '1']
    before = _snapshot(tok, labels)
    dry = css.run(css.parse_args(argv + ['--dry_run']), ['cluster_stratified_split.py', *argv, '--dry_run'])
    after_dry_run = _snapshot(tok, labels)
    split = css.run(css.parse_args(argv), ['cluster_stratified_split.py', *argv])
    check = subprocess.run([sys.executable, str(CHECKER), '--tokenizer_folder_path', str(tok), '--name', NAME,
                            '--labels_folder_path', str(labels)],
                           capture_output=True, text=True, env=_env(), timeout=600)
    return {'root': root, 'silver': silver, 'labels': labels, 'corpus': corpus, 'tok': tok,
            'config': config, 'cell_ids': cell_ids, 'parent_rows': parent_rows, 'truth': truth,
            'baseline': baseline, 'base_rows': baseline['fractions'][BASELINE]['rows'].tolist(),
            'plan_out': plan_out, 'small_logs': small_logs, 'large_logs': large_logs,
            'status_small': status_small, 'status': status, 'before': before, 'after_dry_run': after_dry_run,
            'dry': dry, 'split': split, 'rows': split['rows'].tolist(), 'check': check}


def _labels(e2e, section):
    """cell id -> cluster of a section, from its npz (keyed by id64 of the cell id)."""
    with np.load(e2e['labels'] / 'sections' / f'{section}.npz') as npz:
        by_id64 = dict(zip(npz['id64'].tolist(), npz['cluster'].tolist()))
    ids = [c for c in e2e['cell_ids'] if _section_of(c) == section]
    return {c: by_id64[sts.id64(c)] for c in ids}


def _counts(e2e, rows, key):
    """Counter of key(cell id) over the cells at the corpus rows."""
    return collections.Counter(key(e2e['cell_ids'][r]) for r in rows)


def _table(path):
    return tsts._read_tsv(path)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_plan_status_and_labels(e2e):
    """The plan maps the composition's sections to their silver files (tiers, task lists largest first, the
    two-file section in path order, the held-out section not planned); status is incomplete (exit 3, the large
    element to resubmit) until the large tier ran, then writes the manifest; each label file holds the id64 of
    the section's corpus cell ids, with the sha256 its json and the manifest name; the rare type and the
    low-count group are clusters of their own."""
    labels = e2e['labels']
    plan = {r['section']: r for r in _table(labels / 'plan.tsv')}
    assert list(plan) == ['ds2_b0', 'ds2_b1', 'ds3_b0', 'ds1_b0']
    assert (labels / 'tasks_small.txt').read_text().split() == ['ds2_b0', 'ds2_b1', 'ds3_b0']
    assert (labels / 'tasks_large.txt').read_text().split() == ['ds1_b0']
    assert [(plan[s]['tier'], plan[s]['task_index']) for s in plan] == [
        ('small', '1'), ('small', '2'), ('small', '3'), ('large', '1')]
    assert plan['ds2_b0']['files'].split(';') == [str(e2e['silver'] / 'xds2-S1/outs/ds2_b0_part1.h5ad'),
                                                  str(e2e['silver'] / 'xds2-S2/outs/ds2_b0_part2.h5ad')]
    for section in TRAINING:
        assert int(plan[section]['n_parent']) == sum(SECTIONS[section].values())
        assert plan[section]['n_vars'] == '60'
    plan_json = json.loads((labels / 'plan.json').read_text())
    assert plan_json['silver_sections_not_planned'] == {'n': 1, 'sections': ['ds1_b1']}
    assert plan_json['multi_file_sections']['ds2_b0']['genes'] == 'reordered'

    for k, (section, text) in enumerate(zip(['ds2_b0', 'ds2_b1', 'ds3_b0'], e2e['small_logs']), 1):
        assert f'tier small, task {k}, 1 threads' in text and f'[1/1] {section}' in text
    assert 'tier large, task 1, 1 threads' in e2e['large_logs'][0] and '[1/1] ds1_b0' in e2e['large_logs'][0]
    code, out = e2e['status_small']
    assert code == 3 and 'done: 3, missing: 1, failed: 0' in out and 'missing (1): ds1_b0' in out
    assert 'large [1]' in out
    code, out = e2e['status']
    assert code == 0 and 'done: 4, missing: 0, failed: 0' in out

    manifest = json.loads((labels / 'manifest.json').read_text())
    assert manifest['format'] == 'terra_cluster_sections_manifest_v1'
    assert manifest['n_sections'] == 4 and manifest['n_cells'] == len(e2e['parent_rows']) == 1600
    assert list(manifest['sections']) == TRAINING
    for section in TRAINING:
        record = json.loads((labels / 'sections' / f'{section}.json').read_text())
        npz_path = labels / 'sections' / f'{section}.npz'
        assert record['npz_sha256'] == _sha256(npz_path) == manifest['sections'][section]['npz_sha256']
        with np.load(npz_path) as npz:
            assert npz['id64'].tolist() == sorted(sts.id64(c) for c in e2e['cell_ids'] if _section_of(c) == section)
            assert npz['cluster'].dtype == np.int32
        assert record['n_clusters'] == manifest['sections'][section]['n_clusters']
        assert record['threads'] == 1
    assert json.loads((labels / 'sections' / 'ds2_b0.json').read_text())['genes_of_files'] == 'reordered'
    single = json.loads((labels / 'sections' / 'ds3_b0.json').read_text())
    assert single['clustering'] == 'single_cluster' and single['n_clusters'] == 1

    # the planted rare type and low-count group: one cluster each, of (almost) only them
    for section, planted in [(s, RARE) for s in TRAINING if RARE in SECTIONS[s]] + [('ds1_b0', LOW)]:
        cluster = _labels(e2e, section)
        members = [c for c in cluster if e2e['truth'][c] == planted]
        main = collections.Counter(cluster[c] for c in members).most_common(1)[0][0]
        in_main = [c for c in cluster if cluster[c] == main]
        assert sum(cluster[c] == main for c in members) >= 0.9 * len(members), (section, planted)
        assert sum(e2e['truth'][c] == planted for c in in_main) >= 0.9 * len(in_main), (section, planted)


def test_subset_counts_rare_share_low_quality_and_coupling(e2e):
    """The subset has the baseline's total and per-section counts (the corpus cell ids at its rows, parsed
    independently), only parent rows and no held-out row; the rare type's share of the index cells rises against
    the baseline, in total and in every section that has it; the low-count cluster (and only it) is low quality
    and gets its proportional share; within every cluster one subset holds the other (coupled draws), and the
    one-cluster section has exactly the baseline's rows."""
    rows, base = e2e['rows'], e2e['base_rows']
    assert rows == sorted(set(rows)) and len(rows) == len(base) == 400
    assert set(rows) <= set(e2e['parent_rows'])
    new_sections = _counts(e2e, rows, _section_of)
    assert new_sections == _counts(e2e, base, _section_of)
    assert dict(new_sections) == {'ds1_b0': 200, 'ds2_b0': 115, 'ds2_b1': 75, 'ds3_b0': 10}
    assert not set(new_sections) & set(HELDOUT)

    def planted(c):
        return (_section_of(c), e2e['truth'][c])
    new, old = _counts(e2e, rows, planted), _counts(e2e, base, planted)
    for section in TRAINING:
        if RARE in SECTIONS[section]:
            assert new[(section, RARE)] > old[(section, RARE)], (section, new, old)
    new_rare = sum(v for (s, t), v in new.items() if t == RARE)
    old_rare = sum(v for (s, t), v in old.items() if t == RARE)
    assert new_rare >= 1.5 * old_rare, (new_rare, old_rare)

    clusters = _table(e2e['tok'] / f'{NAME}_clusterstrat_{SPLIT}_clusters.tsv')
    sections = {r['section']: r for r in _table(e2e['tok'] / f'{NAME}_clusterstrat_{SPLIT}_sections.tsv')}
    low = [r for r in clusters if r['low_quality'] == 'true']
    assert [r['section'] for r in low] == ['ds1_b0']
    lq = low[0]
    ds1 = _labels(e2e, 'ds1_b0')
    lq_cells = [c for c in ds1 if ds1[c] == int(lq['cluster'])]
    assert sum(e2e['truth'][c] == LOW for c in lq_cells) >= 0.9 * len(lq_cells)
    q, n_s, size = int(sections['ds1_b0']['Q']), int(sections['ds1_b0']['N_parent']), int(lq['size'])
    assert int(sections['ds1_b0']['N_F']) == size and int(lq['n']) == int(sections['ds1_b0']['n_F'])
    assert int(lq['n']) == (2 * q * size + n_s) // (2 * n_s)    # floor(Q N_F / N_s + 1/2)
    assert sum(ds1.get(e2e['cell_ids'][r]) == int(lq['cluster']) for r in rows) == int(lq['n'])

    summary = e2e['split']['summary']
    assert e2e['split']['coupled'] is True and summary['overlap']['coupled'] is True
    for section in TRAINING:
        cluster = _labels(e2e, section)
        for c in set(cluster.values()):
            a = {r for r in rows if cluster.get(e2e['cell_ids'][r]) == c}
            b = {r for r in base if cluster.get(e2e['cell_ids'][r]) == c}
            assert a <= b or b <= a, (section, c)
    assert [r for r in rows if _section_of(e2e['cell_ids'][r]) == 'ds3_b0'] == \
        [r for r in base if _section_of(e2e['cell_ids'][r]) == 'ds3_b0']


def test_dry_run_and_checker(e2e):
    """The dry run selects the rows of the real run and writes nothing (tokenizer and labels folders unchanged);
    the real run writes the split, its record, the tables, the summary and the lists; check_cluster_split.py
    passes on them, with the cells of the subset and of the baseline recomputed from the label files (their
    cell_set_sha256, computed by the jobs from the corpus cell ids)."""
    assert e2e['after_dry_run'] == e2e['before']
    assert 'record' not in e2e['dry'] and 'record' in e2e['split']
    assert e2e['dry']['rows'].tolist() == e2e['rows']
    assert e2e['dry']['split'] == e2e['split']['split'] == SPLIT
    written = set(_snapshot(e2e['tok'])) - set(e2e['before'])
    paths = e2e['split']['paths']
    assert written == {paths['split'], paths['record'], paths['sections'], paths['clusters'], paths['summary'],
                       *paths['lengths'].values(), *[f'{p}.json' for p in paths['lengths'].values()]}
    check = e2e['check']
    assert check.returncode == 0, check.stdout[-6000:] + check.stderr[-3000:]
    lines = check.stdout.strip().splitlines()
    assert lines[-1] == 'RESULT: PASS' and not any(line.startswith('FAIL') for line in lines)
    for text in (f'PASS {SPLIT}: the cells of every cluster, recomputed from the label files',
                 f"PASS {SPLIT}: {BASELINE}'s cells, recomputed from the label files",
                 f"PASS {SPLIT}: the clusters table's n_baseline and n_overlap = those recounted",
                 f'PASS {SPLIT}: label files: every section in the manifest'):
        assert [line for line in lines if line.startswith(text)], text


def test_terra_reads_the_subset_as_train_does(e2e, caplog):
    """For each layout, a minimal training config naming the new split and its lengths list: prepare_dataset in
    train mode returns the subset's rows (the split's record passes the held-out check), train()'s
    _check_n_nonzero_lengths and the cell dataset it builds (init_cell_dataset, which checks the list with
    check_n_nonzero_tokens) accept the list, which equals TERRA's lengths at the rows; every index cell the cell
    dataset returns holds as many gene tokens as its list entry; the baseline's list (as long) is refused for the
    new split; make_test_run_configs.py accepts the list."""
    rows = e2e['rows']
    paths = e2e['split']['paths']
    data_config = e2e['config']['data']
    n_neighs = data_config['n_neighs']
    stride = data_config['model_input_size'] // (n_neighs + 1)
    token_dict = pickle.loads((e2e['tok'] / sts.DEFAULT_TOKEN_DICTIONARY).read_bytes())
    corpus = datasets.load_from_disk(str(e2e['corpus']))
    for text in LAYOUTS:
        layout = slnt.parse_layout(text, n_neighs, stride)
        kwargs = slnt.layout_kwargs(layout)
        data = {'tokenized_data_folder_path': str(e2e['corpus']),
                'precomputed_split': paths['split'],
                'precomputed_n_nonzero_tokens': paths['lengths'][text],
                'val_batch_ids': [], 'test_batch_ids': list(HELDOUT),
                'tokenizer_type': 'cell_graph',
                'seq_len_cell': layout['seq_len_cell'],
                'seq_len_neighborhood': layout['seq_len_cell'] * (layout['n_segments'] - 1),
                'tokenized_seq_len_cell': layout['tokenized_seq_len_cell'],
                'truncate_neighbors': layout['truncate_neighbors'],
                'sampling_strategy': None, 'sep_gene_tokens_neb': False, 'nz_spc': True}
        args = {'data': data, 'meta': {'cell_pos_enc': 'coord', 'gt_type': 'combined', 'special_tokens': []}}
        caplog.clear()
        with caplog.at_level(logging.INFO):
            train, val, test = prepare_dataset(args, train_mode=True)
        assert val is None and test is None
        assert 'records that it excludes the test and validation batches' in caplog.text
        assert train._indices.column('indices').to_pylist() == rows
        assert 'cell_id' not in train.column_names
        with open(data['precomputed_n_nonzero_tokens'], 'rb') as fh:
            lengths = pickle.load(fh)
        _check_n_nonzero_lengths([lengths], [train], data['precomputed_n_nonzero_tokens'])
        cell_dataset = init_cell_dataset(
            tokenizer_type=data['tokenizer_type'], dataset=train, vocab_size=len(token_dict),
            seq_len_cell=data['seq_len_cell'], seq_len_neighborhood=data['seq_len_neighborhood'],
            gt_type=args['meta']['gt_type'], cell_pos_enc=args['meta']['cell_pos_enc'],
            special_tokens=args['meta']['special_tokens'], sampling_strategy=data['sampling_strategy'],
            n_nonzero_tokens_list=lengths, include_cell_id=False, sep_gene_tokens_neb=data['sep_gene_tokens_neb'],
            nz_spc=data['nz_spc'], truncate_neighbors=data['truncate_neighbors'],
            tokenized_seq_len_cell=data['tokenized_seq_len_cell'])
        assert len(cell_dataset) == len(rows) and list(cell_dataset.n_nz_tokens) == list(lengths)
        check_n_nonzero_tokens(lengths, train, n_check=len(rows), **kwargs)
        assert list(lengths) == layout_n_nonzero_tokens(corpus.select(rows), **kwargs).tolist()
        # what train() reads per index cell: as many gene tokens (not <pad>) as the list gives
        assert [int((cell_dataset[k]['tokens'] != 0).sum()) for k in range(len(rows))] == list(lengths)
        # the baseline's list has as many entries: only the check of its values refuses it
        with open(e2e['tok'] / f'{NAME}_n_nonzero_tokens_{BASELINE}_{text}.pkl', 'rb') as fh:
            base_lengths = pickle.load(fh)
        assert len(base_lengths) == len(lengths) and list(base_lengths) != list(lengths)
        _check_n_nonzero_lengths([base_lengths], [train], 'baseline list')
        with pytest.raises(ValueError, match='does not hold the lengths'):
            init_cell_dataset(
                tokenizer_type='cell_graph', dataset=train, vocab_size=len(token_dict),
                seq_len_cell=data['seq_len_cell'], seq_len_neighborhood=data['seq_len_neighborhood'],
                gt_type='combined', cell_pos_enc='coord', special_tokens=[], n_nonzero_tokens_list=base_lengths,
                truncate_neighbors=data['truncate_neighbors'], tokenized_seq_len_cell=data['tokenized_seq_len_cell'])
        assert tsts.generator.check_lengths_list(paths['lengths'][text], data)['n_cells'] == len(rows)
