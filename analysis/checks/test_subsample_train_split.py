"""
Tests of analysis/data_preparation/subsample_train_split.py (section-
stratified, nested subsets of a corpus's training split), on hand-built
compact corpora in the layout of hst_corpus_110m (6 x 16 stored entries per
row instead of 17 x 512, 3 arrow files, sections of 1 to 284 cells, held-out
batch ids that are prefixes of training ones, the special-value columns and
a token dictionary), with the parent's lengths lists written by
save_layout_n_nonzero_tokens.py, and on a corpus tokenized by TERRA for its
tiny test model.

- Keys and quotas: the hash against golden values (and TERRA's SplitMix64
  constants where TERRA has them); the Webster allocation equals a
  seat-by-seat brute force for every total, with exact totals, bounds, unit
  steps (nesting), the seeded tie order, tempered weights and floors; totals,
  names and refused fractions; labels, Kish's design effect, the exposure
  bound.
- The job: the files, their records and TERRA reading them
  (load_precomputed_split, prepare_dataset in train mode with the held-out
  check passed by the record; refused on a re-sharded corpus); exact totals,
  per-section counts and no held-out row by independent parsing; nesting
  within and across calls, f = 1 gives the parent; byte-identical outputs
  with 1 and 3 worker processes and with the results in reversed order; the
  same cells after a rebuild of the corpus in another row order; the lengths
  lists equal TERRA's and are accepted by make_test_run_configs.py and
  validate_split.py; composition, annotations, exposure and token columns;
  the overwrite guard (before the corpus is read), the dry run and the
  refusals; --seed, --min_per_section and the seeded tie order end to end
  (and the tie order pinned); faults injected into every write (each leaves
  its fraction without a record), damaged parent lists stopping the job
  before the scan, the scan's timeout on a dead process; the job script;
  checks/check_subsample_split.py on the outputs and on changed copies.

  local:   PYTHONPATH=<terra>/src python -m pytest analysis/checks/test_subsample_train_split.py -q
  farm22:  analysis/checks/run_terra_tests.lsf runs pytest in an export of
           TERRA_REF (f025864e, the TERRA the subsets run with), so give
           this file by its absolute path ($PWD below). From an export $R
           of the branch under review (so that the checkout stays on its
           branch), with an export $B of a28925fb as the byte-identity
           baseline: an export has no .git for `git show`, so
           SUBSAMPLE_BASELINE names $B's subsample_train_split.py, and
           REQUIRE_BASELINE=1 makes the five a28925fb tests fail, not skip,
           if it is missing (bsub passes both to the job):
    cd /nfs/team361/sb75/terra && git fetch origin && cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && R=/nfs/team361/sb75/retok_checks/review_corpus_screen/repro_$(git rev-parse --short=8 origin/review/corpus-screen) && if [ ! -d "$R/analysis" ]; then mkdir -p "$R" && git archive origin/review/corpus-screen analysis/checks analysis/model_training analysis/data_preparation analysis/inference utils | tar -x -C "$R" && git rev-parse origin/review/corpus-screen > "$R/REPRO_COMMIT"; fi && B=/nfs/team361/sb75/retok_checks/review_corpus_subsample/repro_a28925fb && if [ ! -d "$B/analysis" ]; then mkdir -p "$B" && git archive a28925fb analysis/checks analysis/model_training analysis/data_preparation analysis/inference utils | tar -x -C "$B" && git rev-parse a28925fb > "$B/REPRO_COMMIT"; fi && cd "$R/analysis/checks" && mkdir -p ../../logs/checks/run_terra_tests && TERRA_REF=f025864e SUBSAMPLE_BASELINE=$B/analysis/data_preparation/subsample_train_split.py REQUIRE_BASELINE=1 PYTEST_ARGS="-q -p no:cacheprovider $PWD/test_subsample_train_split.py" bsub < run_terra_tests.lsf
"""

import array
import contextlib
import copy
import decimal
import hashlib
import importlib.util
import json
import logging
import math
import os
import pickle
import random
import shutil
import subprocess
import sys
import time
from argparse import Namespace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

datasets = pytest.importorskip('datasets')
terra = pytest.importorskip('terra')

from terra.datasets import prepare_dataset  # noqa: E402
from terra.datasets.compact import (check_n_nonzero_tokens,  # noqa: E402
                                    layout_n_nonzero_tokens)
from terra.datasets.utils import (load_precomputed_split,  # noqa: E402
                                  save_precomputed_split)
from terra.tokenizers.params import TOKENIZER_PARAMS_FILE  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DATA_PREPARATION = REPO / 'analysis' / 'data_preparation'
SCRIPT = DATA_PREPARATION / 'subsample_train_split.py'
CHECKER = DATA_PREPARATION / 'checks' / 'check_subsample_split.py'
GENERATOR = REPO / 'analysis' / 'model_training' / 'make_test_run_configs.py'
TINY_CONFTEST = (Path(terra.__file__).resolve().parents[2] / 'tests'
                 / 'test_inference' / 'conftest.py')


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sts = _load('subsample_train_split', SCRIPT)
slnt = sys.modules['save_layout_n_nonzero_tokens']   # imported by the script
generator = _load('make_test_run_configs_module', GENERATOR)

# The corpus's rows, as runs of a section's cells in row order (1007_batch5
# in two runs). 1002_batch1 (held out) is a prefix of 1002_batch15 (trained);
# 1000_batch7 / 1000_batch70 are another prefix pair; sections of 1, 2 and 3
# cells; 78_batch3 and 1007_batch5 have the same size; 1000_batch11 (95) and
# 1000_batch19 (45) tie at 10 %; 78_batch3 and 1007_batch2 cross the file
# boundaries of 3 files.
ROW_RUNS = [('23_batch0', 157), ('1002_batch1', 40), ('1002_batch15', 64),
            ('1002_batch3', 90), ('1000_batch7', 3), ('1000_batch70', 1),
            ('78_batch3', 130), ('49_batch0', 60), ('1007_batch2', 284),
            ('1007_batch5', 70), ('59_batch1', 2), ('1007_batch5', 60),
            ('1000_batch11', 95), ('1000_batch19', 45)]
VAL = ['49_batch0']
TEST = ['1002_batch1', '1002_batch3']
# Per section: assay, species, tissue, gene panel size (None: no token, the
# value is 0, i.e. padding)
ANNOTATION = {
    '23_batch0': ('xenium', 'human', 'lung', 300),
    '1002_batch1': ('xenium', 'human', 'lung', 300),
    '1002_batch15': ('xenium', 'human', 'lung', 300),
    '1002_batch3': ('xenium', 'human', 'lung', 300),
    '1000_batch7': ('merscope', 'human', 'skin', 1000),
    '1000_batch70': ('merscope', 'human', 'skin', 1000),
    '78_batch3': ('cosmx', 'human', 'brain', None),
    '49_batch0': ('xenium', 'human', 'skin', 300),
    '1007_batch2': ('xenium', 'mouse', 'brain', 1000),
    '1007_batch5': ('xenium', 'mouse', 'brain', 1000),
    '59_batch1': ('cosmx', 'human', 'lung', 1000),
    '1000_batch11': ('merscope', 'human', 'skin', 1000),
    '1000_batch19': ('merscope', 'human', 'skin', 1000),
}
N_NEIGHS, STRIDE, LO, N_GENES = 5, 16, 107, 500
N_SEG = N_NEIGHS + 1
# Toy equivalents of the layouts of the 16 x 512 corpus (6 x 16 here)
LAYOUTS = ['5x16', '3x8', '2x8']
FRACTIONS = ['0.05', '0.25']
NAME = 'toy_compact_knn_5_96'
PROVENANCE = {'created', 'host', 'lsf_job_id', 'command', 'terra_commit',
              'script_commit', 'precomputed_split', 'versions'}


def _batch_id(cell_id):
    """The batch id of a cell id, parsed independently of the script."""
    fields = cell_id.split('_')
    return f'{fields[0]}_{fields[1]}'


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_token_dict():
    """Pad, 3 cls tokens, genes, then the spv_ tokens (sections, assays,
    species, tissues, panel sizes), as the corpus dictionaries order them."""
    token_dict = {'<pad>': 0}
    for i in range(3):
        token_dict[f'cls_{i}'] = len(token_dict)
    while len(token_dict) < LO:
        token_dict[f'reserved_{len(token_dict)}'] = len(token_dict)
    for g in range(N_GENES):
        token_dict[f'ENSG{g + 1:011d}'] = len(token_dict)
    names = sorted({s for s, _ in ROW_RUNS}) + [
        'xenium', 'merscope', 'cosmx', 'human', 'mouse', 'lung', 'skin',
        'brain', 'gene_panel300', 'gene_panel1000']
    for n in names:
        token_dict[f'spv_{n}'] = len(token_dict)
    return token_dict


TOKEN_DICT = make_token_dict()
SUBTRACT = (min(v for k, v in TOKEN_DICT.items() if k.startswith('spv_'))
            - 2 - 3)


def _value(name):
    return TOKEN_DICT[f'spv_{name}'] - SUBTRACT


def canonical_rows(runs=ROW_RUNS, seed=7, plant=None):
    """The corpus's columns in canonical row order; `plant` maps a section to
    the section whose batch value its rows carry instead."""
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ('gene_tokens', 'gene_expr', 'segment_lengths',
                            'model_input_size', 'n_nonzero_tokens',
                            'rel_x_coord', 'rel_y_coord', 'cell_id',
                            'batch_value', 'gene_panel_value', 'assay_value',
                            'species_value', 'tissue_value')}
    next_index = {}
    for section, n_cells in runs:
        assay, species, tissue, panel = ANNOTATION[section]
        genes_of_panel = LO + rng.choice(N_GENES, int(rng.integers(60, 400)),
                                         replace=False)
        for _ in range(n_cells):
            i = next_index.get(section, 0)
            next_index[section] = i + 1
            toks, vals, lens = [], [], []
            for s in range(N_SEG):
                u = rng.random()
                if s > 0 and u < 0.05:
                    # an all-padding neighbour (pad_empty_neighbors)
                    n = 0
                elif u < 0.2:
                    n = int(rng.integers(20, 41))
                elif u < 0.35:
                    n = int(rng.integers(1, 7))
                else:
                    n = int(rng.integers(6, 16))
                genes = rng.choice(genes_of_panel, n, replace=False)
                counts = 1 + rng.geometric(0.4, n)
                order = np.lexsort((genes, -counts))
                toks.append(genes[order][:STRIDE].astype(np.int16))
                vals.append(np.log1p(counts[order][:STRIDE].astype(
                    np.float32)))
                lens.append(min(n, STRIDE))
            cols['gene_tokens'].append(np.concatenate(toks))
            cols['gene_expr'].append(np.concatenate(vals))
            cols['segment_lengths'].append(np.asarray(lens, dtype=np.int16))
            cols['model_input_size'].append(N_SEG * STRIDE)
            cols['n_nonzero_tokens'].append(int(sum(lens)))
            cols['rel_x_coord'].append(rng.normal(size=N_SEG).astype(
                np.float32))
            cols['rel_y_coord'].append(rng.normal(size=N_SEG).astype(
                np.float32))
            cols['cell_id'].append(f'{section}_{i}')
            batch = (plant or {}).get(section, section)
            cols['batch_value'].append([_value(batch)])
            cols['gene_panel_value'].append(
                [_value(f'gene_panel{panel}') if panel else 0])
            cols['assay_value'].append([_value(assay)])
            cols['species_value'].append([_value(species)])
            cols['tissue_value'].append([_value(tissue)])
    return cols


FEATURES = None


def _features():
    from datasets import Features, Sequence, Value
    return Features({
        'gene_tokens': Sequence(Value('int16')),
        'gene_expr': Sequence(Value('float32')),
        'segment_lengths': Sequence(Value('int16')),
        'model_input_size': Value('int32'),
        'n_nonzero_tokens': Value('int32'),
        'rel_x_coord': Sequence(Value('float32')),
        'rel_y_coord': Sequence(Value('float32')),
        'cell_id': Value('string'),
        'batch_value': Sequence(Value('int32')),
        'gene_panel_value': Sequence(Value('int32')),
        'assay_value': Sequence(Value('int32')),
        'species_value': Sequence(Value('int32')),
        'tissue_value': Sequence(Value('int32'))})


def build_corpus(root, n_shards=3, permutation_seed=None, plant=None,
                 record=None, layouts=LAYOUTS, excluded=VAL + TEST,
                 parent_rows=None, parent_epochs=False, name=NAME):
    """
    A compact corpus at <root>/DATASETS/gold/cell-graph-tokenizer/toy/
    <name>.dataset (rows in canonical order, or permuted with
    `permutation_seed`), its tokenizer record, the token dictionary, the
    parent split (TERRA's save_precomputed_split of the rows outside the
    excluded batches, or `parent_rows`) and its lengths lists
    (save_layout_n_nonzero_tokens.py) in <root>/DATASETS/tokenizer.
    """
    root = Path(root)
    gold = root / 'DATASETS' / 'gold' / 'cell-graph-tokenizer' / 'toy'
    tok = root / 'DATASETS' / 'tokenizer'
    gold.mkdir(parents=True, exist_ok=True)
    tok.mkdir(parents=True, exist_ok=True)
    cols = canonical_rows(plant=plant)
    if permutation_seed is not None:
        perm = np.random.default_rng(permutation_seed).permutation(
            len(cols['cell_id']))
        cols = {k: [v[i] for i in perm] for k, v in cols.items()}
    path = gold / f'{name}.dataset'
    ds = datasets.Dataset.from_dict(cols, features=_features())
    ds.save_to_disk(str(path), num_shards=n_shards)
    dict_path = tok / sts.DEFAULT_TOKEN_DICTIONARY
    with open(dict_path, 'wb') as f:
        pickle.dump(TOKEN_DICT, f)
    rec = {'tokenizer': 'CellGraphTokenizer', 'storage_format': 'compact',
           'model_input_size': N_SEG * STRIDE, 'n_neighs': N_NEIGHS,
           'include_special_tokens': True, 'special_tokens': None,
           'token_dictionary_sha256': _sha256(dict_path)}
    rec.update(record or {})
    (path / TOKENIZER_PARAMS_FILE).write_text(json.dumps(rec, indent=2))
    corpus = datasets.load_from_disk(str(path))
    assert len(corpus.cache_files) == n_shards
    if parent_rows is None:
        parent_rows = [i for i, c in enumerate(corpus['cell_id'])
                       if _batch_id(c) not in set(excluded or [])]
    indices = [list(parent_rows), list(parent_rows)] if parent_epochs \
        else list(parent_rows)
    parent = tok / f'{name}_precomputed_split_train.pkl'
    save_precomputed_split(corpus, indices, str(parent),
                           excluded_batch_ids=excluded)
    if layouts:
        slnt.main(Namespace(
            tokenized_data_folder_path=str(path),
            tokenizer_folder_path=str(tok), split='train',
            precomputed_split=None, layouts=list(layouts),
            output_folder_path=None, workers=2, overwrite=False))
    return {'root': root, 'corpus': path, 'tok': tok, 'parent': parent,
            'name': name}


def _run(toy, out=None, *extra, fractions=FRACTIONS, workers=1,
         layouts=LAYOUTS):
    argv = ['--tokenized_data_folder_path', str(toy['corpus']),
            '--tokenizer_folder_path', str(toy['tok']),
            '--fractions', *fractions, '--workers', str(workers), *extra]
    if out is not None:
        argv += ['--output_folder_path', str(out)]
    if layouts is not None:
        argv += ['--layouts', *layouts]
    return sts.run(sts.parse_args(argv), ['subsample_train_split.py', *argv])


def _paths(folder, split, layouts=LAYOUTS, name=NAME):
    folder = Path(folder)
    split_path = folder / f'{name}_precomputed_split_{split}.pkl'
    return {'split': split_path,
            'record': Path(f'{split_path}.json'),
            'lengths': {k: folder / f'{name}_n_nonzero_tokens_{split}_{k}.pkl'
                        for k in layouts},
            'composition': (folder
                            / f'{name}_subsample_{split}_composition.tsv'),
            'summary': folder / f'{name}_subsample_{split}_summary.json'}


def _read_tsv(path):
    # split at '\n' only, as the job writes and reads it back
    with open(path, encoding='utf-8', newline='') as fh:
        lines = [line for line in fh.read().split('\n')
                 if line and not line.startswith('#')]
    header = lines[0].split('\t')
    return [dict(zip(header, line.split('\t'))) for line in lines[1:]]


def _cell_ids(corpus_path):
    return list(datasets.load_from_disk(str(corpus_path))['cell_id'])


def _without(record, keys=PROVENANCE):
    return {k: v for k, v in record.items() if k not in keys}


def brute_quotas(sizes, weights, floors, total, tie_rank):
    """Seat by seat, exact thresholds (2k + 1) / (2 W), ties by rank."""
    n = list(floors)
    for _ in range(total - sum(floors)):
        s = min((s for s in range(len(sizes)) if n[s] < sizes[s]),
                key=lambda s: (Fraction(2 * n[s] + 1, 2 * weights[s]),
                               tie_rank[s]))
        n[s] += 1
    return n


@pytest.fixture(scope='module')
def toy(tmp_path_factory):
    return build_corpus(tmp_path_factory.mktemp('subsample_toy'))


@pytest.fixture(scope='module')
def written(toy, tmp_path_factory):
    """The job's outputs (FRACTIONS) next to a copy of the parent's files."""
    out = tmp_path_factory.mktemp('subsample_written')
    for p in toy['tok'].iterdir():
        shutil.copy(p, out / p.name)
    result = _run(toy, out)
    return {'out': out, 'result': result}


def _parent_sizes(cell_ids, excluded=VAL + TEST):
    """The parent's sections (in the script's order) and their sizes."""
    counts = {}
    for c in cell_ids:
        b = _batch_id(c)
        if b not in excluded:
            counts[b] = counts.get(b, 0) + 1
    sections = sorted(counts, key=sts.natural_key)
    return sections, [counts[s] for s in sections]


# ------------------------------------------------------------ keys, quotas

def test_hash_golden_values_and_terra_constants():
    rng = np.random.default_rng(0)
    z = rng.integers(0, 2 ** 63, size=10_000, dtype=np.int64).astype(
        np.uint64)
    z ^= rng.integers(0, 2, size=z.size).astype(np.uint64) << np.uint64(63)
    assert [int(x) for x in sts.mix64(z)] == [sts.mix64_int(int(x))
                                               for x in z]
    assert [int(x) for x in sts.mix64(z, 0x1234)] == [
        sts.mix64_int(int(x) ^ 0x1234) for x in z]
    # id64: personalized blake2b-64, little endian
    expected = int.from_bytes(hashlib.blake2b(
        b'1000_batch11_0', digest_size=8, person=b'terra-subsample').digest(),
        'little')
    assert sts.id64('1000_batch11_0') == expected == 0xdad90d494b89515a
    ids = sts.id64_many(['1000_batch11_0', '78_batch3_5'])
    assert ids.dtype == np.uint64 and int(ids[0]) == expected
    assert [hex(int(k)) for k in sts.row_keys(ids, 0)] == [
        '0x37767687314dee3', '0x6a5a1c8a0aa648f3']
    assert [hex(int(k)) for k in sts.row_keys(ids, 1)] == [
        '0x7accdb2c78e2e86', '0x3a42b6e3a8cce047']
    assert sts.seed_key(0) == 0x2ab7a91b2cb4d2df
    assert sts.tie_key('1000_batch11', 0) == 0x3e67fbce4a7196cd
    assert sts.tie_key('1000_batch11', 1) == 0xda1096217a6dd752
    assert sts.KEY_VERSION == 'blake2b64-splitmix64-v1'
    assert sts.ALLOCATION_VERSION == 'webster-floor-cap-v1'
    try:
        from terra.datasets import panel_subsampling as ps
    except ImportError:
        return  # a TERRA without gene-panel subsampling (feat)
    assert (sts.MIX1, sts.MIX2, sts.MASK64) == (ps.MIX1, ps.MIX2, ps.MASK64)
    assert all(sts.mix64_int(int(x)) == ps.mix64_int(int(x)) for x in z[:500])


@pytest.mark.parametrize('seed', range(40))
def test_allocation_equals_brute_force(seed):
    rng = random.Random(seed)
    n_sec = 3 + seed % 8
    sizes = [rng.randint(1, 14) for _ in range(n_sec)]
    for i in range(0, n_sec, 3):      # equal sizes: ties
        sizes[i] = sizes[0]
    weights = (sizes if seed % 3 else sts.section_weights(sizes, '0.5'))
    m = seed % 3
    floors = [min(m, n) for n in sizes]
    tie_rank = list(range(n_sec))
    rng.shuffle(tie_rank)
    previous = None
    for total in range(sum(floors), sum(sizes) + 1):
        quotas, info = sts.webster(sizes, weights, floors, total, tie_rank)
        assert quotas == brute_quotas(sizes, weights, floors, total, tie_rank)
        assert sum(quotas) == total
        assert all(lo <= q <= n for lo, q, n in zip(floors, quotas, sizes))
        if previous is not None:
            # house monotone: one seat more per step (nesting)
            steps = [b - a for a, b in zip(previous, quotas)]
            assert sorted(steps) == [0] * (n_sec - 1) + [1]
            assert info['lambda'] == Fraction(
                2 * previous[steps.index(1)] + 1, 2 * weights[steps.index(1)])
        previous = quotas


def test_allocation_properties():
    sizes = [100, 50, 50, 30, 3, 1]
    floors = [min(1, n) for n in sizes]
    rank = list(range(6))
    # 50 and 30 tie at 10 % (5 and 3 exact; 15 rounds at 1/2 at 0.1 * 50 = 5)
    q, info = sts.webster(sizes, sizes, floors, 24, rank)
    assert sum(q) == 24 and q[-1] == 1 and q[-2] == 1
    # the tie order decides the seat between tied sections, and changes with
    # the seed's order
    sizes = [10, 10, 10]
    a, info = sts.webster(sizes, sizes, [0] * 3, 1, [0, 1, 2])
    b, _ = sts.webster(sizes, sizes, [0] * 3, 1, [2, 0, 1])
    assert a == [1, 0, 0] and b == [0, 1, 0]
    assert info['tied'] == [0, 1, 2] and info['tie_in'] == [0]
    assert sts.quota_labels(sizes, sizes, [0] * 3, a, info) == [
        'tie-in', 'tie-out', 'tie-out']
    sections = [f'1000_batch{i}' for i in range(20)]
    orders = {seed: sorted(range(20), key=lambda s: (
        sts.tie_key(sections[s], seed), sections[s])) for seed in range(3)}
    assert len({tuple(o) for o in orders.values()}) == 3
    # alpha = 1 is proportional (ties included); alpha = 0 equal quotas,
    # capped (the seats a small section cannot take go to the others)
    sizes = [400, 250, 90, 35, 10, 5, 2, 1]
    floors = [1] * len(sizes)
    rank = list(range(len(sizes)))
    for total in range(len(sizes), sum(sizes) + 1, 7):
        assert (sts.webster(sizes, sts.section_weights(sizes, '1'), floors,
                            total, rank)[0]
                == sts.webster(sizes, sizes, floors, total, rank)[0])
    q, _ = sts.webster(sizes, sts.section_weights(sizes, '0'), floors, 60,
                       rank)
    # 7.5 each: the sections of 1, 2, 5 and 10 cells are taken whole, the
    # other four share 42 seats (10.5 each: a tie, two seats in tie order)
    assert sum(q) == 60 and q[4:] == [10, 5, 2, 1]
    assert q[:4] == [11, 11, 10, 10]
    with pytest.raises(ValueError, match='outside'):
        sts.webster(sizes, sizes, floors, len(sizes) - 1, rank)


def test_targets_names_and_refused_fractions():
    p = sts.parse_fraction
    assert sts.target_total(p('0.01'), 96_031_937) == 960_319
    assert sts.target_total(p('0.1'), 96_031_937) == 9_603_194
    assert sts.target_total(p('1'), 96_031_937) == 96_031_937
    assert sts.target_total(p('0.5'), 3) == 2     # 1.5 rounds up
    tags = {t: sts.fraction_tag(p(t)) for t in
            ('0.01', '0.1', '0.005', '1', '0.125', '0.10')}
    assert tags == {'0.01': '1pct', '0.1': '10pct', '0.005': '0p5pct',
                    '1': '100pct', '0.125': '12p5pct', '0.10': '10pct'}
    name = sts.subset_split_name
    assert name('train', p('0.1'), None, 1, 0) == 'train_sub10pct'
    assert name('train', p('0.01'), p('0.5'), 1, 0) == 'train_sub1pct_a0p5'
    assert name('train', p('0.1'), None, 0, 3) == 'train_sub10pct_min0_seed3'
    for bad in ('0', '1.5', 'abc', '1/3', 'nan', '-0.1', 'inf'):
        with pytest.raises(sts.Failure, match='fraction'):
            p(bad)

    def settings(*argv):
        return sts._settings(sts.parse_args(
            ['--tokenized_data_folder_path', 'x', '--tokenizer_folder_path',
             'y', *argv]))
    fractions, alpha = settings('--fractions', '0.1', '0.01')
    assert [f['split'] for f in fractions] == ['train_sub1pct',
                                               'train_sub10pct']
    assert alpha is None
    fractions, alpha = settings('--allocation', 'tempered')
    assert str(alpha) == '0.5'
    assert fractions[0]['split'] == 'train_sub1pct_a0p5'
    for argv, match in ((('--fractions', '0.1', '0.10'), 'twice'),
                        (('--alpha', '0.5'), 'tempered'),
                        (('--allocation', 'tempered', '--alpha', '2'),
                         'alpha'),
                        (('--seed', '-1'), 'seed'),
                        (('--min_per_section', '-1'), 'min_per_section'),
                        (('--split', 'eval_x'), 'evaluation'),
                        (('--split', '../x'), 'split'),
                        (('--workers', '0'), 'workers')):
        with pytest.raises(sts.Failure, match=match):
            settings(*argv)


def test_labels_deff_and_exposure():
    sizes, floors = [1000, 200, 4, 1], [1, 1, 1, 1]
    quotas, info = sts.webster(sizes, sizes, floors, 121, [0, 1, 2, 3])
    # the floors take two seats; the 20th seat of the 200 cells (threshold
    # 19.5 / 200) comes before the 100th of the 1000 (99.5 / 1000)
    assert quotas == [99, 20, 1, 1]
    assert info['lambda'] == Fraction(197, 2000)
    assert sts.quota_labels(sizes, sizes, floors, quotas, info) == [
        'proportional', 'proportional', 'floor', 'whole']
    deff = sts.kish_deff(sizes, quotas)
    expected = 121 * (1000 ** 2 / 99 + 200 ** 2 / 20 + 16 + 1) / 1205 ** 2
    assert deff == pytest.approx(expected)
    # 1 when the cell or one of its k neighbours must be selected
    assert sts.exposure([5, 5], [3, 0], 4) == [1.0, 0.0]
    for n_s, q, k in ((50_000, 500, 10), (50_000, 5_000, 16), (40, 7, 6),
                      (12, 3, 16)):
        k_s = min(k, n_s - 1)
        exact = 1 - math.comb(n_s - k_s - 1, q) / math.comb(n_s, q)
        assert sts.exposure([n_s], [q], k)[0] == pytest.approx(exact)
    f = 0.01
    assert sts.exposure([1_000_000], [10_000], 10)[0] == pytest.approx(
        1 - (1 - f) ** 11, abs=1e-3)


def test_natural_order():
    names = ['78_batch3', '1000_batch2', '1000_batch11', '1000_batch1', '7_a',
             'x_a1', 'x_a', 'unknown', '300', '1000', 'value:17', 'value:5']
    assert sorted(names, key=sts.natural_key) == [
        '7_a', '78_batch3', '300', '1000', '1000_batch1', '1000_batch2',
        '1000_batch11', 'unknown', 'value:5', 'value:17', 'x_a', 'x_a1']


# ---------------------------------------------------------------- the job

def test_outputs_records_and_terra(toy, written, caplog):
    out, result = written['out'], written['result']
    corpus = datasets.load_from_disk(str(toy['corpus']))
    parent_raw = pickle.loads(toy['parent'].read_bytes())
    for split in ('train_sub5pct', 'train_sub25pct'):
        paths = _paths(out, split)
        for p in (paths['split'], paths['record'], paths['composition'],
                  paths['summary'], *paths['lengths'].values()):
            assert p.is_file(), p
        info = result['fractions'][split]
        rows = info['rows']
        # TERRA's format, the corpus's identity record and the parent's
        # excluded batch ids
        raw = pickle.loads(paths['split'].read_bytes())
        assert raw['format'] == 'terra_precomputed_split_v1'
        for key in ('n_rows', 'identity_positions', 'identity_cell_ids',
                    'excluded_batch_ids'):
            assert raw[key] == parent_raw[key], key
        assert raw['indices'] == rows.tolist()
        assert isinstance(raw['indices'], list)
        assert load_precomputed_split(str(paths['split']), corpus) == \
            rows.tolist()
        # train()'s data path: the record passes the held-out check
        args = {'data': {'tokenized_data_folder_path': str(toy['corpus']),
                         'precomputed_split': str(paths['split']),
                         'val_batch_ids': VAL, 'test_batch_ids': TEST},
                'meta': {'cell_pos_enc': 'coord'}}
        caplog.clear()
        with caplog.at_level(logging.INFO):
            train, val, test = prepare_dataset(args, train_mode=True)
        assert val is None and test is None
        assert train._indices.column('indices').to_pylist() == rows.tolist()
        assert 'records that it excludes the test and validation batches' \
            in caplog.text
        record = json.loads(paths['record'].read_text())
        assert record['format'] == 'terra_subsample_split_v1'
        assert record['split'] == split
        assert record['split_file'] == paths['split'].name
        assert record['split_sha256'] == _sha256(paths['split'])
        assert record['split_size_bytes'] == paths['split'].stat().st_size
        assert record['n_rows'] == len(rows) == info['total']
        assert (record['first_row'], record['last_row']) == (rows[0], rows[-1])
        assert record['rows_sha256'] == hashlib.sha256(
            rows.astype('<i8').tobytes()).hexdigest()
        ids = sorted(sts.id64(corpus['cell_id'][r]) for r in rows.tolist())
        assert record['cell_set_sha256'] == hashlib.sha256(
            np.array(ids, dtype='<u8').tobytes()).hexdigest()
        assert record['parent']['sha256'] == _sha256(toy['parent'])
        assert record['parent']['excluded_batch_ids'] == sorted(VAL + TEST)
        assert record['corpus']['n_rows'] == len(corpus)
        assert record['corpus']['n_files'] == 3
        assert record['corpus']['record_sha256'] == _sha256(
            toy['corpus'] / TOKENIZER_PARAMS_FILE)
        sampling = record['sampling']
        assert sampling['T'] == info['total']
        assert sampling['key_version'] == sts.KEY_VERSION
        assert sampling['allocation']['version'] == sts.ALLOCATION_VERSION
        assert sampling['duplicate_keys'] == 0
        assert record['results']['lengths'] == {
            k: p.name for k, p in paths['lengths'].items()}
        assert record['results']['annotations_source'] == 'token_dictionary'
        for key in ('created', 'host', 'lsf_job_id', 'terra_commit',
                    'script_commit', 'command'):
            assert key in record
    # Another tokenization of the cells (re-sharded and reordered): refused
    other = build_corpus(toy['root'] / 'other', n_shards=4,
                         permutation_seed=3, layouts=[])
    with pytest.raises(ValueError, match='another tokenization'):
        load_precomputed_split(str(_paths(out, 'train_sub5pct')['split']),
                               datasets.load_from_disk(str(other['corpus'])))


def test_exact_totals_and_heldout_exclusion(toy, written):
    result = written['result']
    cell_ids = _cell_ids(toy['corpus'])
    sections, sizes = _parent_sizes(cell_ids)
    assert result['sections'] == sections and result['sizes'] == sizes
    parent = set(load_precomputed_split(
        str(toy['parent']), datasets.load_from_disk(str(toy['corpus']))))
    tie_keys = [sts.tie_key(s, 0) for s in sections]
    order = sorted(range(len(sections)), key=lambda s: (tie_keys[s],
                                                        sections[s]))
    tie_rank = [order.index(s) for s in range(len(sections))]
    for split, fraction in (('train_sub5pct', '0.05'),
                            ('train_sub25pct', '0.25')):
        rows = result['fractions'][split]['rows'].tolist()
        total = math.floor(Fraction(fraction) * sum(sizes) + Fraction(1, 2))
        assert len(rows) == total
        assert rows == sorted(set(rows)) and set(rows) <= parent
        selected = [_batch_id(cell_ids[r]) for r in rows]
        assert not set(selected) & set(VAL + TEST)
        counts = [selected.count(s) for s in sections]
        assert counts == brute_quotas(sizes, sizes, [1] * len(sizes), total,
                                      tie_rank)
        assert all(counts)
        # within a section, the cells with the smallest keys
        for s in sections:
            cells = [c for c in cell_ids if _batch_id(c) == s]
            keys = sts.row_keys(sts.id64_many(cells), 0)
            chosen = {cells[i] for i in np.argsort(keys, kind='stable')[
                :counts[sections.index(s)]]}
            assert chosen == {cell_ids[r] for r in rows
                              if _batch_id(cell_ids[r]) == s}


def test_nesting_within_and_across_calls(toy, written, tmp_path):
    result = written['result']
    small = set(result['fractions']['train_sub5pct']['rows'].tolist())
    large = set(result['fractions']['train_sub25pct']['rows'].tolist())
    assert small < large
    record = json.loads(_paths(written['out'], 'train_sub5pct')[
        'record'].read_text())
    assert record['nesting']['nested_in'] == [
        {'split': 'train_sub25pct', 'checked': True}]
    # Each fraction alone, in reversed order and later with another fraction
    # in between: the same files
    for name, fractions in (('alone', ['0.25']), ('reversed',
                                                  ['0.25', '0.05']),
                            ('between', ['0.1'])):
        out = tmp_path / name
        out.mkdir()
        _run(toy, out, fractions=fractions)
        for f in fractions:
            split = f"train_sub{sts.fraction_tag(sts.parse_fraction(f))}"
            if split == 'train_sub10pct':
                rows = set(pickle.loads(_paths(out, split)['split']
                                        .read_bytes())['indices'])
                assert small <= rows <= large
                continue
            a, b = _paths(written['out'], split), _paths(out, split)
            for key in ('split', 'composition', 'summary'):
                assert a[key].read_bytes() == b[key].read_bytes(), key
            for k in LAYOUTS:
                assert (a['lengths'][k].read_bytes()
                        == b['lengths'][k].read_bytes())
    # f = 1: the parent's rows and lists
    out = tmp_path / 'all'
    out.mkdir()
    res = _run(toy, out, fractions=['1'])
    paths = _paths(out, 'train_sub100pct')
    corpus = datasets.load_from_disk(str(toy['corpus']))
    parent_rows = load_precomputed_split(str(toy['parent']), corpus)
    assert res['fractions']['train_sub100pct']['rows'].tolist() == parent_rows
    for k in LAYOUTS:
        parent_list = toy['tok'] / f'{NAME}_n_nonzero_tokens_train_{k}.pkl'
        assert list(pickle.loads(paths['lengths'][k].read_bytes())) == list(
            pickle.loads(parent_list.read_bytes()))
    assert set(_read_tsv(paths['composition'])[0]) >= {'rule'}
    assert {r['rule'] for r in _read_tsv(paths['composition'])} == {'whole'}


def test_determinism_across_workers_and_result_order(toy, written, tmp_path,
                                                     monkeypatch):
    out3 = tmp_path / 'w3'
    out3.mkdir()
    _run(toy, out3, workers=3)
    outr = tmp_path / 'reversed'
    outr.mkdir()

    @contextlib.contextmanager
    def reversed_scanner(workers):
        yield lambda f, tasks: reversed([f(t) for t in tasks])
    monkeypatch.setattr(sts, 'scanner', reversed_scanner)
    _run(toy, outr)
    names = sorted(p.name for p in out3.iterdir())
    assert names == sorted(p.name for p in outr.iterdir())
    for name in names:
        a = written['out'] / name
        for b in (out3 / name, outr / name):
            if name.endswith('.pkl.json'):
                ja, jb = (json.loads(p.read_text()) for p in (a, b))
                assert _without(ja) == _without(jb), name
            else:
                assert a.read_bytes() == b.read_bytes(), name


def test_cell_keys_survive_a_rebuild(toy, written, tmp_path):
    """The same cells in another row order and sharding: the same cells are
    selected (cell_set_sha256), at other rows (rows_sha256)."""
    other = build_corpus(tmp_path / 'rebuilt', n_shards=4,
                         permutation_seed=11)
    out = tmp_path / 'out'
    out.mkdir()
    res = _run(other, out)
    ids_a = _cell_ids(toy['corpus'])
    ids_b = _cell_ids(other['corpus'])
    for split in ('train_sub5pct', 'train_sub25pct'):
        a = json.loads(_paths(written['out'], split)['record'].read_text())
        b = json.loads(_paths(out, split)['record'].read_text())
        assert a['cell_set_sha256'] == b['cell_set_sha256']
        assert a['rows_sha256'] != b['rows_sha256']
        assert a['sampling']['quotas_sha256'] == b['sampling']['quotas_sha256']
        cells_a = {ids_a[r] for r in
                   written['result']['fractions'][split]['rows'].tolist()}
        cells_b = {ids_b[r] for r in res['fractions'][split]['rows'].tolist()}
        assert cells_a == cells_b


def test_lengths_lists(toy, written):
    out, result = written['out'], written['result']
    corpus = datasets.load_from_disk(str(toy['corpus']))
    for split in ('train_sub5pct', 'train_sub25pct'):
        paths = _paths(out, split)
        rows = result['fractions'][split]['rows'].tolist()
        selected = corpus.select(rows)
        for text in LAYOUTS:
            layout = slnt.parse_layout(text, N_NEIGHS, STRIDE)
            lengths = pickle.loads(paths['lengths'][text].read_bytes())
            assert isinstance(lengths, array.array)
            assert lengths.typecode == 'i'
            derived = layout_n_nonzero_tokens(selected,
                                              **slnt.layout_kwargs(layout))
            assert list(lengths) == derived.tolist()
            check_n_nonzero_tokens(lengths, selected,
                                   **slnt.layout_kwargs(layout))
            record = json.loads(Path(f"{paths['lengths'][text]}.json")
                                .read_text())
            parent_record = json.loads(Path(
                f"{toy['tok']}/{NAME}_n_nonzero_tokens_train_{text}.pkl.json")
                .read_text())
            assert record['format'] == 'terra_layout_n_nonzero_tokens_v1'
            assert record['precomputed_split'] == str(paths['split'])
            assert record['split'] == split
            assert record['split_size_bytes'] == paths['split'].stat().st_size
            assert record['split_sha256'] == _sha256(paths['split'])
            assert record['n_cells'] == len(rows)
            assert record['sum'] == int(derived.sum())
            assert record['layout'] == parent_record['layout']
            for key in ('tokenized_data_folder_path', 'corpus_n_rows',
                        'corpus_record_sha256', 'rows_without_full_segments',
                        'rows_counted_one_by_one',
                        'stride_from_record_applies'):
                assert record[key] == parent_record[key], key
            assert record['derived_from']['sha256'] == _sha256(
                f"{toy['tok']}/{NAME}_n_nonzero_tokens_train_{text}.pkl")
            assert record['subsample']['record'] == paths['record'].name
            # make_test_run_configs.py: the list fits the subset split, not
            # the parent split
            data = {'tokenized_data_folder_path': str(toy['corpus']),
                    'precomputed_split': str(paths['split']),
                    'seq_len_cell': layout['seq_len_cell'],
                    'seq_len_neighborhood': layout['seq_len_cell']
                    * (layout['n_segments'] - 1),
                    'tokenized_seq_len_cell': STRIDE}
            assert generator.check_lengths_list(
                str(paths['lengths'][text]), data)['n_cells'] == len(rows)
            with pytest.raises(SystemExit):
                generator.check_lengths_list(
                    str(paths['lengths'][text]),
                    dict(data, precomputed_split=str(toy['parent'])))


def _validate_split(corpus_path, folder):
    """validate_split.py --splits full on the corpus and `folder`."""
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(
        [str(Path(terra.__file__).resolve().parents[1])]
        + [p for p in [env.get('PYTHONPATH')] if p])
    return subprocess.run(
        [sys.executable,
         str(DATA_PREPARATION / 'checks' / 'validate_split.py'),
         '--tokenized_data_folder_path', str(corpus_path),
         '--tokenizer_folder_path', str(folder), '--splits', 'full',
         '--no_n_nonzero_lists'],
        env=env, capture_output=True, text=True, timeout=600)


def test_validate_split_accepts_the_subsets(toy, written, tmp_path):
    """validate_split.py's stale check: the subset splits fit the dataset,
    their lists fit their splits, the tables are not read as pickles; a list
    whose split was rewritten since is reported."""
    folder = tmp_path / 'tokenizer'
    shutil.copytree(written['out'], folder)
    corpus = datasets.load_from_disk(str(toy['corpus']))
    save_precomputed_split(corpus, list(range(len(corpus))),
                           str(folder / f'{NAME}_precomputed_split_full.pkl'))
    result = _validate_split(toy['corpus'], folder)
    assert result.returncode == 0, (result.stdout[-4000:]
                                    + result.stderr[-3000:])
    stale = [line for line in result.stdout.splitlines()
             if '] stale:' in line]
    assert not [line for line in stale if line.startswith('[FAIL]')
                or line.startswith('[WARN]')], stale
    fits = '[INFO] stale: extra per-layout n_nonzero list fits its split'
    assert sum(line.startswith(fits) for line in stale) == 3 * len(LAYOUTS)
    assert sum(line.startswith('[INFO] stale: extra split file fits this '
                               'dataset') for line in stale) == 3
    # the 5 % split rewritten with other rows (same number): its lists no
    # longer fit (split_sha256)
    split = folder / f'{NAME}_precomputed_split_train_sub5pct.pkl'
    rows = pickle.loads(split.read_bytes())['indices']
    parent = load_precomputed_split(str(toy['parent']), corpus)
    swap = next(r for r in parent if r not in set(rows))
    save_precomputed_split(corpus, sorted(rows[1:] + [swap]), str(split),
                           excluded_batch_ids=VAL + TEST)
    result = _validate_split(toy['corpus'], folder)
    assert result.returncode == 1
    # (validate_split.py repeats its FAIL lines in its summary)
    failed = sorted({line for line in result.stdout.splitlines()
                     if line.startswith('[FAIL] stale: per-layout')})
    assert len(failed) == len(LAYOUTS), failed
    assert all('train_sub5pct' in line and 'split_sha256' in line
               for line in failed)


def test_composition_summary_and_annotations(toy, written):
    out, result = written['out'], written['result']
    cell_ids = _cell_ids(toy['corpus'])
    sections, sizes = _parent_sizes(cell_ids)
    for split, f in (('train_sub5pct', 0.05), ('train_sub25pct', 0.25)):
        paths = _paths(out, split)
        assert paths['composition'].read_text().startswith(
            f'# {paths["record"].name}: {split}, ')
        table = _read_tsv(paths['composition'])
        assert [r['section'] for r in table] == sections
        assert [int(r['N_parent']) for r in table] == sizes
        rows = result['fractions'][split]['rows'].tolist()
        selected = [_batch_id(cell_ids[r]) for r in rows]
        assert [int(r['n']) for r in table] == [selected.count(s)
                                                for s in sections]
        by = {r['section']: r for r in table}
        assert by['1000_batch70']['rule'] == 'whole'
        assert by['59_batch1']['rule'] in ('floor', 'proportional')
        if f == 0.05:
            assert by['59_batch1']['rule'] == 'floor'
            assert by['1000_batch7']['rule'] == 'floor'
        for s, r in by.items():
            assay, species, tissue, panel = ANNOTATION[s]
            assert (r['assay'], r['species'], r['tissue']) == (
                assay, species, tissue)
            assert r['panel_size'] == (str(panel) if panel else 'unknown')
            assert r['batch_value_ok'] == 'true'
            assert r['dataset_id'] == s.split('_')[0]
            n_s, q = int(r['N_parent']), int(r['n'])
            assert float(r['n_over_N']) == pytest.approx(q / n_s, abs=1e-6)
            assert float(r['design_weight']) == pytest.approx(n_s / q,
                                                              abs=1e-4)
            for k in (5, 3, 2):
                k_s = min(k, n_s - 1)
                expected = 1 - math.comb(n_s - k_s - 1, q) / math.comb(n_s, q)
                assert float(r[f'exposure_k{k}']) == pytest.approx(
                    expected, abs=1e-4)
        assert int(by['1007_batch5']['n_row_ranges']) == 2
        assert int(by['23_batch0']['first_row']) == 0
        for text in LAYOUTS:
            lengths = pickle.loads(paths['lengths'][text].read_bytes())
            assert sum(int(r[f'tokens_{text}']) for r in table) == sum(lengths)
        summary = json.loads(paths['summary'].read_text())
        assert summary['format'] == 'terra_subsample_summary_v1'
        assert summary['T'] == len(rows) and summary['N'] == sum(sizes)
        assert summary['annotations_source'] == 'token_dictionary'
        assays = {g['value']: g for g in summary['groups']['assay']}
        assert set(assays) == {'xenium', 'merscope', 'cosmx'}
        assert sum(g['n'] for g in assays.values()) == len(rows)
        assert sum(g['N_parent'] for g in assays.values()) == sum(sizes)
        panels = {g['value'] for g in summary['groups']['panel_size']}
        assert panels == {'300', '1000', 'unknown'}
        for k, e in summary['exposure'].items():
            assert e['simple_bound'] == pytest.approx(
                1 - (1 - f) ** (e['neighbours'] + 1), abs=1e-6)
            assert 0 < e['exposed_share_bound'] <= 1
        for text in LAYOUTS:
            t = summary['tokens'][text]
            assert t['subset_sum'] == sum(int(r[f'tokens_{text}'])
                                          for r in table)
    assert result['batch_mismatches'] == []


def test_planted_batch_mismatch_and_raw_values(tmp_path, caplog):
    toy = build_corpus(tmp_path / 'plant', layouts=[],
                       plant={'1000_batch19': '1000_batch11'})
    out = tmp_path / 'out'
    out.mkdir()
    with caplog.at_level(logging.WARNING):
        result = _run(toy, out, '--no_lengths', layouts=None)
    assert result['batch_mismatches'] == [('1000_batch19', '1000_batch11')]
    assert 'whose batch value is not their batch id' in caplog.text
    assert not list(out.glob('*_n_nonzero_tokens_*'))
    # Another token dictionary than the corpus's: raw values, with a warning
    other = tmp_path / 'other_dictionary.pkl'
    with open(other, 'wb') as f:
        pickle.dump(dict(TOKEN_DICT, extra=10 ** 6), f)
    out2 = tmp_path / 'out2'
    out2.mkdir()
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        result = _run(toy, out2, '--no_lengths', '--token_dictionary',
                      str(other), layouts=None)
    assert result['annotations_source'] == 'raw_values'
    assert 'is not the one the corpus was tokenized with' in caplog.text
    assert result['annotations']['23_batch0']['assay'] == \
        f"value:{_value('xenium')}"


def test_section_table(toy, tmp_path):
    table = tmp_path / 'stats.csv'
    lines = ['dataset_id,batch,assay,condition,n_cells']
    # a tab, a '#', and a vertical tab (a line break to str.splitlines, not
    # to the job's TSV reader nor to pandas)
    conditions = {'59_batch1': '"early\tstage"', '1000_batch11': 'tumour #2',
                  '78_batch3': 'late\x0bstage'}
    for s in {s for s, _ in ROW_RUNS}:
        d, b = s.split('_')
        condition = conditions.get(s, 'healthy')
        lines.append(f'{d},{b},{ANNOTATION[s][0]},{condition},1')
    lines.append('1000,batch7,merscope,tumour,2')       # two rows: mixed
    lines.append('999,batch0,xenium,healthy,5')        # no parent rows
    table.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    out = tmp_path / 'out'
    out.mkdir()
    _run(toy, out, '--section_table', str(table), '--section_table_columns',
         'condition', fractions=['0.25'])
    composition = _paths(out, 'train_sub25pct')['composition']
    rows = {r['section']: r for r in _read_tsv(composition)}
    assert rows['1000_batch7']['table_condition'] == 'mixed'
    assert rows['23_batch0']['table_condition'] == 'healthy'
    # a tab in a value would shift the table's columns
    assert rows['59_batch1']['table_condition'] == 'early stage'
    assert rows['59_batch1']['N_parent'] == '2'
    assert rows['1000_batch11']['table_condition'] == 'tumour #2'
    assert rows['78_batch3']['table_condition'] == 'late\x0bstage'
    assert 'table_n_cells' not in rows['23_batch0']
    summary = json.loads(_paths(out, 'train_sub25pct')['summary'].read_text())
    assert {g['value'] for g in summary['groups']['table_condition']} == {
        'healthy', 'mixed', 'early stage', 'tumour #2', 'late\x0bstage'}
    # the reader the docstring recommends keeps every row and cell
    pd = pytest.importorskip('pandas')
    frame = pd.read_csv(composition, sep='\t', skiprows=1, quoting=3)
    assert list(frame['section']) == list(rows)
    assert [int(n) for n in frame['N_parent']] == [
        int(r['N_parent']) for r in rows.values()]
    by = dict(zip(frame['section'], frame['table_condition']))
    assert by['1000_batch11'] == 'tumour #2'
    assert by['78_batch3'] == 'late\x0bstage'
    with pytest.raises(sts.Failure, match='no columns'):
        _run(toy, tmp_path, '--section_table', str(table),
             '--section_table_columns', 'nope', '--dry_run')


def test_tempered_allocation(toy, tmp_path):
    out = tmp_path / 'out'
    out.mkdir()
    res = _run(toy, out, '--allocation', 'tempered', '--alpha', '0.5',
               fractions=['0.05'])
    info = res['fractions']['train_sub5pct_a0p5']
    sections, sizes = res['sections'], res['sizes']
    proportional = sts.webster(sizes, sizes, [1] * len(sizes), info['total'],
                               list(range(len(sizes))))[0]
    small = [i for i, n in enumerate(sizes) if n < 100]
    assert sum(info['quotas'][i] for i in small) > sum(
        proportional[i] for i in small)
    record = json.loads(_paths(out, 'train_sub5pct_a0p5')['record']
                        .read_text())
    allocation = record['sampling']['allocation']
    assert allocation['method'] == 'tempered' and allocation['alpha'] == '0.5'
    assert allocation['weight_scale_bits'] == 20
    table = _read_tsv(_paths(out, 'train_sub5pct_a0p5')['composition'])
    assert [int(r['weight']) for r in table] == sts.section_weights(sizes,
                                                                    '0.5')


def test_guard_dry_run_and_overwrite(toy, tmp_path, monkeypatch, caplog):
    out = tmp_path / 'out'
    out.mkdir()
    with caplog.at_level(logging.INFO):
        res = _run(toy, out, '--dry_run')
    assert not list(out.iterdir())
    assert '[dry run] would write' in caplog.text
    assert res['fractions']['train_sub5pct']['total'] == 46
    _run(toy, out, layouts=['3x8'])
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert len(before) == 2 * 6
    # without --overwrite: refused before the corpus is read
    real = datasets.load_from_disk

    def no_read(*args, **kwargs):
        raise RuntimeError('the corpus was read')
    monkeypatch.setattr(datasets, 'load_from_disk', no_read)
    with pytest.raises(sts.Failure, match='outputs exist'):
        _run(toy, out, layouts=['3x8'])
    monkeypatch.setattr(datasets, 'load_from_disk', real)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    # --overwrite: the same files (no temporary files left)
    _run(toy, out, '--overwrite', layouts=['3x8'])
    after = {p.name: p.read_bytes() for p in out.iterdir()}
    assert sorted(after) == sorted(before)
    assert all(after[k] == before[k] for k in after
               if not k.endswith('.pkl.json'))


def test_read_back_catches_bad_writes(toy, tmp_path, monkeypatch):
    """Files that do not read back as written stop the job before the
    fraction's record is written (the fraction stays incomplete)."""
    import terra.datasets.utils as terra_utils
    # a lengths list written with one wrong entry
    out = tmp_path / 'bad_list'
    out.mkdir()
    real_int_list = sts._int_list

    def off_by_one(values):
        out_list = real_int_list(values)
        out_list[0] += 1
        return out_list
    monkeypatch.setattr(sts, '_int_list', off_by_one)
    with pytest.raises(sts.Failure, match='does not read back as the '
                                          'written lengths'):
        _run(toy, out, layouts=['3x8'])
    monkeypatch.setattr(sts, '_int_list', real_int_list)
    paths = _paths(out, 'train_sub5pct', layouts=['3x8'])
    assert paths['split'].is_file() and not paths['record'].exists()
    # a split file written without its last row
    out = tmp_path / 'bad_split'
    out.mkdir()
    real_save = terra_utils.save_precomputed_split

    def short_save(dataset, indices, file_path, **kwargs):
        real_save(dataset, indices[:-1], file_path, **kwargs)
    monkeypatch.setattr(terra_utils, 'save_precomputed_split', short_save)
    with pytest.raises(sts.Failure, match='does not read back as the '
                                          'written rows'):
        _run(toy, out, layouts=['3x8'])
    assert not _paths(out, 'train_sub5pct')['record'].exists()
    # a composition table that lost a row
    monkeypatch.setattr(terra_utils, 'save_precomputed_split', real_save)
    out = tmp_path / 'bad_table'
    out.mkdir()
    real_write_atomic = sts.write_atomic

    def drop_last_line(path, write):
        if not str(path).endswith('_composition.tsv'):
            return real_write_atomic(path, write)

        def shorter(fh):
            import io
            buffer = io.BytesIO()
            write(buffer)
            fh.write(b''.join(buffer.getvalue().splitlines(True)[:-1]))
        return real_write_atomic(path, shorter)
    monkeypatch.setattr(sts, 'write_atomic', drop_last_line)
    with pytest.raises(sts.Failure, match='does not read back as the '
                                          'sections'):
        _run(toy, out, layouts=['3x8'])
    assert not _paths(out, 'train_sub5pct')['record'].exists()


# ---------------------------------------- the options and the tie order

def _seeded_ranks(sections, seed):
    """The tie rank of each section under `seed` (the job's tie order)."""
    order = sorted(range(len(sections)),
                   key=lambda s: (sts.tie_key(sections[s], seed), sections[s]))
    rank = [0] * len(sections)
    for r, s in enumerate(order):
        rank[s] = r
    return rank


@pytest.mark.parametrize('extra, seed, m, fractions', [
    (('--seed', '1'), 1, 1, ('0.05', '0.5')),
    (('--min_per_section', '0'), 0, 0, ('0.05',)),
    (('--min_per_section', '5'), 0, 5, ('0.25', '0.5')),
    ((), 0, 1, ('0.5',)),            # T = 456: the seeded tie order decides
])
def test_options_end_to_end(toy, tmp_path, extra, seed, m, fractions):
    """--seed and --min_per_section reach the keys, the floors and the tie
    order: the cells per section equal the seat-by-seat allocation with
    floors min(m, N_s) and the seed's tie order, and within a section the
    cells with the smallest keys of that seed are taken."""
    res = _run(toy, tmp_path, *extra, fractions=list(fractions),
               layouts=['3x8'])
    cell_ids = _cell_ids(toy['corpus'])
    sections, sizes = _parent_sizes(cell_ids)
    rank = _seeded_ranks(sections, seed)
    floors = [min(m, n) for n in sizes]
    for split, f in res['fractions'].items():
        rows = f['rows'].tolist()
        selected = [_batch_id(cell_ids[r]) for r in rows]
        counts = [selected.count(s) for s in sections]
        assert counts == brute_quotas(sizes, sizes, floors, f['total'],
                                      rank), split
        for s, q in zip(sections, counts):
            cells = [c for c in cell_ids if _batch_id(c) == s]
            keys = sts.row_keys(sts.id64_many(cells), seed)
            chosen = {cells[i] for i in np.argsort(keys, kind='stable')[:q]}
            assert chosen == {cell_ids[r] for r in rows
                              if _batch_id(cell_ids[r]) == s}, (split, s)


def test_tie_order_golden(toy, tmp_path):
    """The quotas where the seeded tie order decides (50 % of the toy: 4
    sections tie for 2 seats), pinned: change ALLOCATION_VERSION together
    with these values."""
    res = _run(toy, tmp_path, fractions=['0.5'], layouts=['3x8'])
    f = res['fractions']['train_sub50pct']
    assert len(f['info']['tied']) == 4
    assert [res['sections'][s] for s in f['info']['tie_in']] == [
        '1000_batch7', '1000_batch11']
    record = json.loads(_paths(tmp_path, 'train_sub50pct', layouts=['3x8'])
                        ['record'].read_text())
    assert record['sampling']['quotas_sha256'] == (
        'a8e2014a78be72c2be10488fc3ed9eecf09456a76b71c6d1b828a0abaa9c21db')
    assert record['sampling']['allocation']['tie_in_sections'] == [
        '1000_batch7', '1000_batch11']


def test_tempered_weights_are_exact():
    """N ** alpha * 2**20, rounded half to even from a 60-digit decimal
    power: exact for perfect powers, the correctly rounded value where a
    float pow is an ulp off (alpha 0.9), and the float values at alpha 0.5
    (the default), where no weight lies within an ulp of a half."""
    assert sts.section_weights([16, 1, 1_000_000], '0.5') == [
        4 << 20, 1 << 20, 1000 << 20]
    assert sts.section_weights([27, 8], '1') == [27 << 20, 8 << 20]
    assert sts.section_weights([5, 7], decimal.Decimal('0')) == [
        1 << 20, 1 << 20]
    context = decimal.Context(prec=120)
    for n, alpha in ((1116105, '0.9'), (844236, '0.9'), (3885, '0.5'),
                     (1617614, '0.75')):
        exact = context.multiply(
            context.power(decimal.Decimal(n), decimal.Decimal(alpha)),
            decimal.Decimal(1 << 20))
        assert sts.section_weights([n], alpha) == [int(
            exact.to_integral_value(rounding=decimal.ROUND_HALF_EVEN))]
    # the float formula rounds this one up (float('0.9') is not 0.9; the
    # double and both its neighbours round to ...066, so on any platform)
    assert sts.section_weights([1116105], '0.9') == [290759867065]
    assert round(math.pow(1116105, 0.9) * (1 << 20)) == 290759867066
    # alpha 0.5: these sizes lie at least 1.3e-4 from a half, far beyond an
    # ulp, so the float formula gives the same weights on any platform
    rng = random.Random(1)
    sizes = [rng.randint(1, 2_000_000) for _ in range(2000)]
    assert sts.section_weights(sizes, '0.5') == [
        max(1, round(math.pow(n, 0.5) * (1 << 20))) for n in sizes]


# ------------------------------------------------- faults in the writes

T_SMALL, T_LARGE = 46, 228     # 5 % and 25 % of the toy's 911 parent rows


def _complete(folder, split, total, layouts=('3x8',)):
    """A fraction is complete when its record names its split file."""
    paths = _paths(folder, split, layouts=list(layouts))
    if not paths['record'].is_file():
        return False
    record = json.loads(paths['record'].read_text())
    return (record['split_sha256'] == _sha256(paths['split'])
            and record['n_rows'] == total)


def _save_without_excluded_ids(real):
    def save(dataset, indices, file_path, **kwargs):
        if len(indices) == T_LARGE:
            kwargs.pop('excluded_batch_ids', None)
        return real(dataset, indices, file_path, **kwargs)
    return save


def _save_truncated(real):
    def save(dataset, indices, file_path, **kwargs):
        real(dataset, indices, file_path, **kwargs)
        if len(indices) == T_LARGE:
            with open(file_path, 'r+b') as fh:
                fh.truncate(os.path.getsize(file_path) // 2)
    return save


def _list_wrong_everywhere(real):
    """Wrong lengths in memory and in the file alike: only TERRA's check
    against the corpus can see them."""
    def int_list(values):
        if len(values) == T_LARGE:
            values[0] += 1
        return real(values)
    return int_list


def _list_wrong_in_file(real):
    def int_list(values):
        out = real(values)
        if len(values) == T_LARGE:
            out[0] += 1
        return out
    return int_list


def _json_changed(suffix, change):
    def make(real):
        def write_json(path, obj):
            if str(path).endswith(suffix):
                obj = dict(obj)
                change(obj)
            return real(path, obj)
        return write_json
    return make


def _plus_one(key):
    def change(obj):
        obj[key] += 1
    return change


def _zero_split_sha(obj):
    obj['split_sha256'] = '0' * 64


WRITE_FAULTS = {
    # case: (what is patched, the wrapper, the error expected)
    'split_without_excluded_ids': (
        'save', _save_without_excluded_ids,
        "its excluded_batch_ids are not the parent split's"),
    'split_truncated': ('save', _save_truncated, 'read back: '),
    'list_wrong_in_memory_and_file': (
        'int_list', _list_wrong_everywhere,
        'does not hold the lengths of the layout'),
    'list_record_n_cells': ('json', _json_changed(
        '_train_sub25pct_3x8.pkl.json', _plus_one('n_cells')), 'n_cells'),
    'list_record_split_sha256': ('json', _json_changed(
        '_train_sub25pct_3x8.pkl.json', _zero_split_sha),
        'split_sha256 / split_size_bytes are not those of the split file'),
    'summary_total': ('json', _json_changed(
        '_subsample_train_sub25pct_summary.json', _plus_one('T')),
        'does not read back as the summary of train_sub25pct'),
    'subset_record_split_sha256': ('json', _json_changed(
        '_precomputed_split_train_sub25pct.pkl.json', _zero_split_sha),
        'does not read back as the record of the split file'),
    'overwrite_then_list_fault': (
        'int_list', _list_wrong_in_file,
        'does not read back as the written lengths'),
}


@pytest.mark.parametrize('case', sorted(WRITE_FAULTS))
def test_write_faults_leave_the_fraction_incomplete(toy, tmp_path,
                                                    monkeypatch, case):
    """A fault in any write of the 25 % fraction stops the job with an error
    (not a traceback), leaves that fraction without a record (incomplete;
    with --overwrite the previous run's record is removed first), the 5 %
    fraction complete and no temporary file."""
    import terra.datasets.utils as terra_utils
    target, make, match = WRITE_FAULTS[case]
    out = tmp_path / 'out'
    out.mkdir()
    overwrite = case.startswith('overwrite')
    if overwrite:
        _run(toy, out, layouts=['3x8'])
        assert _complete(out, 'train_sub25pct', T_LARGE)
    owner, name = {'save': (terra_utils, 'save_precomputed_split'),
                   'int_list': (sts, '_int_list'),
                   'json': (sts, '_write_json')}[target]
    monkeypatch.setattr(owner, name, make(getattr(owner, name)))
    with pytest.raises(sts.Failure, match=match):
        _run(toy, out, *(['--overwrite'] if overwrite else []),
             layouts=['3x8'])
    assert _complete(out, 'train_sub5pct', T_SMALL)
    assert not _paths(out, 'train_sub25pct', layouts=['3x8'])[
        'record'].exists()
    assert not [p.name for p in out.iterdir() if '.tmp-' in p.name]


# ------------------------------------- the parent's files, before the scan

def test_damaged_parent_files_stop_the_job_before_the_scan(tmp_path,
                                                          monkeypatch,
                                                          caplog):
    """A parent list that cannot be read, or that has another length,
    another sum than its record or other lengths at the checked rows, and a
    parent split that cannot be read stop the job before the cell ids are
    scanned, with an error (not a traceback), each from its own check; a
    list record that names another corpus record only warns."""
    bad = build_corpus(tmp_path / 'lists', layouts=['3x8'])
    list_path = Path(f"{bad['tok']}/{NAME}_n_nonzero_tokens_train_3x8.pkl")
    good = list_path.read_bytes()
    real_scan = sts.scan_file

    def no_scan(task):
        raise AssertionError('the corpus was scanned')
    monkeypatch.setattr(sts, 'scan_file', no_scan)
    # truncated
    list_path.write_bytes(good[:len(good) // 2])
    _refused(bad, tmp_path, 'cannot be unpickled', layouts=['3x8'])
    # one entry short: the length check (its record: n_cells)
    lengths = pickle.loads(good)
    n = len(lengths)
    list_path.write_bytes(pickle.dumps(lengths[:-1]))
    _refused(bad, tmp_path, rf'has {n - 1:,} entries \(record: n_cells {n}\)',
             layouts=['3x8'])
    # one entry too many, with the sum of the record and the right lengths
    # at every checked row: only the length check sees it
    longer = array.array('i', lengths)
    longer.append(0)
    list_path.write_bytes(pickle.dumps(longer))
    _refused(bad, tmp_path, rf'has {n + 1:,} entries \(record: n_cells {n}\)',
             layouts=['3x8'])
    # one entry changed: the sum of the record
    changed = array.array('i', lengths)
    changed[-1] += 1
    list_path.write_bytes(pickle.dumps(changed))
    _refused(bad, tmp_path, 'its entries sum to', layouts=['3x8'])
    # two different entries swapped: same length and sum, other lengths at
    # checked rows (every row of the toy's 911 is checked)
    swapped = array.array('i', lengths)
    j = next(i for i in range(1, len(swapped)) if swapped[i] != swapped[0])
    swapped[0], swapped[j] = swapped[j], swapped[0]
    list_path.write_bytes(pickle.dumps(swapped))
    _refused(bad, tmp_path, 'does not hold the lengths of the layout',
             layouts=['3x8'])
    # a parent split that cannot be read (no lists, whose records name the
    # split's sha256)
    split_bytes = bad['parent'].read_bytes()
    bad['parent'].write_bytes(split_bytes[:len(split_bytes) // 2])
    _refused(bad, tmp_path, 'cannot be read', '--no_lengths', layouts=None)
    bad['parent'].write_bytes(split_bytes)
    # the list as made, its record naming another corpus record: a warning
    list_path.write_bytes(good)
    record_path = Path(f'{list_path}.json')
    record = json.loads(record_path.read_text())
    record['corpus_record_sha256'] = 'f' * 64
    record_path.write_text(json.dumps(record))
    monkeypatch.setattr(sts, 'scan_file', real_scan)
    out = tmp_path / 'warned'
    out.mkdir()
    with caplog.at_level(logging.WARNING):
        res = _run(bad, out, layouts=['3x8'])
    assert f'name another {TOKENIZER_PARAMS_FILE}' in caplog.text
    assert res['fractions']['train_sub25pct']['total'] == T_LARGE
    assert _complete(out, 'train_sub25pct', T_LARGE)


def test_dry_run_warns_when_it_could_not_write(toy, tmp_path, caplog):
    if not hasattr(os, 'geteuid') or os.geteuid() == 0:
        pytest.skip('root writes to read-only folders')
    locked = tmp_path / 'locked'
    locked.mkdir()
    locked.chmod(0o555)
    try:
        with caplog.at_level(logging.WARNING):
            _run(toy, locked, '--dry_run', layouts=['3x8'])
        assert 'is not writable: the run without --dry_run would stop' \
            in caplog.text
        assert not list(locked.iterdir())
    finally:
        locked.chmod(0o755)


def test_scan_stops_when_a_process_dies(monkeypatch):
    """A Pool never returns the result of a task whose process died: the
    scan stops after SCAN_RESULT_TIMEOUT seconds instead of waiting for the
    job's walltime."""
    monkeypatch.setattr(sts, 'SCAN_RESULT_TIMEOUT', 20)
    with sts.scanner(2) as imap:
        assert sorted(imap(abs, [-3, 1, -2])) == [1, 2, 3]
    t0 = time.time()
    with pytest.raises(sts.Failure, match='no scan result for 20 s'):
        with sts.scanner(2) as imap:
            for _ in imap(os._exit, [3]):
                pass
    assert time.time() - t0 < 120


# ------------------------------------- checks/check_subsample_split.py

def _check_subsets(folder, *extra):
    return subprocess.run(
        [sys.executable, str(CHECKER), '--tokenizer_folder_path', str(folder),
         '--name', NAME, *extra], capture_output=True, text=True, timeout=300)


def test_check_subsample_split(written, tmp_path):
    """The independent check passes the job's outputs, and fails a list
    entry, a quota of the table and a split changed after the job; without
    --no_heldout_file it holds the parent to heldout_batch_ids.py."""
    folder = tmp_path / 'tok'
    shutil.copytree(written['out'], folder)
    result = _check_subsets(folder, '--no_heldout_file')
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr
    lines = result.stdout.splitlines()
    assert lines[-1] == 'RESULT: PASS'
    assert lines[0] == "subsets: ['train_sub25pct', 'train_sub5pct']"
    assert sum(line.startswith('PASS ') for line in lines) == 38
    assert 'PASS train_sub5pct is nested in train_sub25pct (rows and ' \
        'quotas)' in lines
    # the toy's held-out ids are not those of heldout_batch_ids.py, which
    # holds some of the toy's training sections (1000_batch11, ...)
    result = _check_subsets(folder)
    assert result.returncode == 1
    failed = [line for line in result.stdout.splitlines()
              if line.startswith('FAIL')]
    assert failed[0] == ('FAIL train: excludes exactly the 219 held-out '
                         'batch ids of heldout_batch_ids.py')
    assert [line.split(':')[0] for line in failed[1:]] == [
        'FAIL train_sub25pct', 'FAIL train_sub5pct']
    assert all('none held out' in line for line in failed[1:])

    def failures(change):
        copy_folder = tmp_path / f'changed_{len(list(tmp_path.iterdir()))}'
        shutil.copytree(written['out'], copy_folder)
        change(copy_folder)
        result = _check_subsets(copy_folder, '--no_heldout_file')
        assert result.returncode == 1, result.stdout[-3000:]
        return [line for line in result.stdout.splitlines()
                if line.startswith('FAIL')]

    def list_entry(folder):
        path = folder / f'{NAME}_n_nonzero_tokens_train_sub25pct_3x8.pkl'
        lengths = pickle.loads(path.read_bytes())
        lengths[0] += 1
        path.write_bytes(pickle.dumps(lengths))
    failed = failures(list_entry)
    assert 'FAIL train_sub25pct 3x8: the list is the parent list at the ' \
        'subset rows' in failed

    def quota(folder):
        path = _paths(folder, 'train_sub5pct')['composition']
        lines = path.read_text().split('\n')
        header = lines[1].split('\t')
        row = lines[2].split('\t')
        n = header.index('n')
        row[n] = str(int(row[n]) + 1)
        lines[2] = '\t'.join(row)
        path.write_text('\n'.join(lines))
    failed = failures(quota)
    assert 'FAIL train_sub5pct: quotas_sha256 of the record, recomputed ' \
        'from the table' in failed

    def split_row(folder):
        # a 5 % row replaced by a parent row outside the 25 % subset
        path = _paths(folder, 'train_sub5pct')['split']
        split = pickle.loads(path.read_bytes())
        large = set(pickle.loads(_paths(folder, 'train_sub25pct')['split']
                                 .read_bytes())['indices'])
        parent = pickle.loads((folder / f'{NAME}_precomputed_split_train.pkl')
                              .read_bytes())['indices']
        outside = next(r for r in parent if r not in large)
        split['indices'] = sorted(split['indices'][1:] + [outside])
        path.write_bytes(pickle.dumps(split))
    failed = failures(split_row)
    assert 'FAIL train_sub5pct is nested in train_sub25pct (rows and ' \
        'quotas)' in failed
    assert 'FAIL train_sub5pct: the subset record names this split file ' \
        '(sha256, size, rows)' in failed

    def row_outside_parent(folder):
        # a 5 % row replaced by a corpus row outside the train split
        path = _paths(folder, 'train_sub5pct')['split']
        split = pickle.loads(path.read_bytes())
        parent = set(pickle.loads(
            (folder / f'{NAME}_precomputed_split_train.pkl').read_bytes())[
                'indices'])
        outside = next(r for r in range(len(parent) + 1) if r not in parent)
        split['indices'] = sorted(split['indices'][1:] + [outside])
        path.write_bytes(pickle.dumps(split))
    failed = failures(row_outside_parent)
    assert 'FAIL train_sub5pct: rows strictly ascending, all rows of train' \
        in failed
    assert 'FAIL train_sub5pct 3x8: the list is the parent list at the ' \
        'subset rows' in failed
    assert not [line for line in failed if 'cannot be checked' in line]

    # a split file that cannot be read: a FAIL line, the other subset is
    # still checked
    folder = tmp_path / 'truncated'
    shutil.copytree(written['out'], folder)
    path = _paths(folder, 'train_sub25pct')['split']
    path.write_bytes(path.read_bytes()[:100])
    result = _check_subsets(folder, '--no_heldout_file')
    assert result.returncode == 1, result.stdout[-3000:] + result.stderr
    lines = result.stdout.splitlines()
    assert [line.split(' (')[0] for line in lines
            if line.startswith('FAIL')] == [
        'FAIL train_sub25pct: its files cannot be checked']
    assert 'PASS train_sub5pct: rows_sha256 of the record' in lines
    assert lines[-1].startswith('RESULT: FAIL (1)')


def _refused(toy, tmp_path, match, *extra, **kwargs):
    out = tmp_path / f'refused_{len(list(tmp_path.iterdir()))}'
    out.mkdir()
    with pytest.raises(sts.Failure, match=match):
        _run(toy, out, *extra, **kwargs)
    assert not list(out.iterdir())


def test_refusals(toy, tmp_path):
    corpus = datasets.load_from_disk(str(toy['corpus']))
    cell_ids = list(corpus['cell_id'])
    train = [i for i, c in enumerate(cell_ids)
             if _batch_id(c) not in VAL + TEST]
    heldout_row = next(i for i, c in enumerate(cell_ids)
                       if _batch_id(c) == '1002_batch1')
    # The parent split: no excluded ids, epoch lists, a held-out row, a
    # missing row (its lists would not fit it either: --no_lengths)
    for case, kwargs, match in (
            ('no_excluded', {'excluded': None}, 'records no excluded'),
            ('epochs', {'parent_epochs': True}, 'per epoch'),
            ('heldout', {'parent_rows': sorted(train + [heldout_row])},
             r'1 of its rows are in excluded batches'),
            ('missing', {'parent_rows': train[1:]},
             r'1 rows of other batches are missing')):
        bad = build_corpus(tmp_path / case, layouts=[], **kwargs)
        _refused(bad, tmp_path, match, '--no_lengths', layouts=None)
    # A parent list: of another split, another split size, wrong length, a
    # layout without a list
    for case, change, match in (
            ('other_split', {'precomputed_split': '/x/other.pkl'}, 'split'),
            ('other_size', {'split_size_bytes': 1}, 'split_size_bytes'),
            ('other_layout', {'layout': {'seq_len_cell': 4}}, 'layout')):
        bad = build_corpus(tmp_path / case, layouts=['3x8'])
        record_path = Path(f"{bad['tok']}/{NAME}_n_nonzero_tokens_train_3x8"
                           '.pkl.json')
        record = json.loads(record_path.read_text())
        record.update(change)
        record_path.write_text(json.dumps(record))
        _refused(bad, tmp_path, match, layouts=['3x8'])
    bad = build_corpus(tmp_path / 'short_list', layouts=['3x8'])
    list_path = Path(f"{bad['tok']}/{NAME}_n_nonzero_tokens_train_3x8.pkl")
    lengths = pickle.loads(list_path.read_bytes())
    list_path.write_bytes(pickle.dumps(lengths[:-1]))
    _refused(bad, tmp_path, 'entries', layouts=['3x8'])
    _refused(toy, tmp_path, r"no lengths list \(\+ \.json\) of the layouts "
             r"\['4x8'\]", layouts=['4x8', '3x8'])
    # the corpus's record and columns disagree on the storage format
    bad = build_corpus(tmp_path / 'padded_record', layouts=[],
                       record={'storage_format': 'padded'})
    _refused(bad, tmp_path, 'those of the compact format', layouts=None)
    # fewer cells than the minimum per section takes
    _refused(toy, tmp_path, 'fewer than the 10 that the minimum',
             fractions=['0.01'])
    # an output folder that is not writable
    if hasattr(os, 'geteuid') and os.geteuid() != 0:
        locked = tmp_path / 'locked'
        locked.mkdir()
        locked.chmod(0o555)
        try:
            with pytest.raises(sts.Failure, match='not writable'):
                _run(toy, locked)
        finally:
            locked.chmod(0o755)


def test_python_310_and_lsf():
    import ast
    for path in (SCRIPT, CHECKER):
        ast.parse(path.read_text(), feature_version=(3, 10))
    lsf = DATA_PREPARATION / 'subsample_train_split.lsf'
    subprocess.run(['bash', '-n', str(lsf)], check=True)
    text = lsf.read_text()
    for line in ('#BSUB -G team361', '#BSUB -q normal', '#BSUB -n 32',
                 '#BSUB -M 64G', 'span[hosts=1]',
                 '../../logs/data_preparation/subsample_train_split/'
                 'subsample_train_split_%J.out',
                 'mkdir -p ../../logs/data_preparation/subsample_train_split',
                 '--workers "${LSB_DJOB_NUMPROC:-32}"',
                 'python subsample_train_split.py'):
        assert line in text, line
    # every option the job script passes (outside its comments) exists
    options = set(sts.parse_args(['--tokenized_data_folder_path', 'x',
                                  '--tokenizer_folder_path', 'y']).__dict__)
    import re
    code = '\n'.join(line for line in text.splitlines()
                     if not line.lstrip().startswith('#'))
    passed = set(re.findall(r'--([a-z_]+)', code))
    assert passed >= {'tokenized_data_folder_path', 'tokenizer_folder_path',
                      'output_folder_path', 'fractions', 'layouts', 'workers',
                      'seed', 'min_per_section', 'allocation', 'alpha',
                      'section_table', 'section_table_columns', 'overwrite',
                      'dry_run'}
    assert passed <= options, passed - options


# ------------------------------------------ a corpus tokenized by TERRA

if TINY_CONFTEST.is_file():
    _tiny_conftest = _load('terra_tiny_conftest_subsample', TINY_CONFTEST)
    tiny = _tiny_conftest.tiny  # the fixture


@pytest.mark.skipif(not TINY_CONFTEST.is_file(),
                    reason='no TERRA tests folder (the tiny model fixture)')
def test_special_values_of_terra_tokenized_corpus(tiny, tmp_path):
    """The special values TERRA's tokenizer writes decode to the AnnData's
    assay, species, tissue, panel size and batch (a model that reads all
    five metatokens, so that inference tokenization writes all of them, as
    the corpus build's tokenizer defaults do)."""
    from terra import harmonize_adata, tokenize_adata
    from terra.tokenizers import cell_tokenizers

    class Compact(cell_tokenizers.CellGraphTokenizer):
        def __init__(self, **kwargs):
            super().__init__(storage_format='compact', **kwargs)
    config = copy.deepcopy(tiny.configs['112M'])
    config['meta']['special_tokens'] = ['batch', 'gene_panel', 'assay',
                                        'species', 'tissue']
    bundle = tiny.bundle('all_metatokens', config)
    parts = []
    for k, (batch, n_cells) in enumerate((('b0', 30), ('b1', 20))):
        adata = tiny.adata(n_cells=n_cells, seed=k,
                           uns=dict(tiny.uns, batch=batch))
        ids = [f'ds1_{batch}_c{i}' for i in range(n_cells)]
        adata.obs_names = ids
        adata.obs['cell_id'] = ids
        harmonized = harmonize_adata(
            adata,
            gene_mapping_dict_file_path=str(bundle / 'ensembl_dictionary.pkl'),
            min_genes_per_cell=0, min_cells_per_gene=0)
        with pytest.MonkeyPatch.context() as m:
            m.setattr(cell_tokenizers, 'CellGraphTokenizer', Compact)
            parts.append(tokenize_adata(
                harmonized, model_folder_path=str(bundle),
                cache_directory_path=str(tmp_path / f'cache_{batch}'),
                nproc=1, processing_mode='sequential',
                include_special_tokens=True).with_format(None))
    root = tmp_path / 'DATASETS'
    gold = root / 'gold' / 'cell-graph-tokenizer' / 'toy'
    tok = root / 'tokenizer'
    gold.mkdir(parents=True)
    tok.mkdir()
    path = gold / 'tiny_compact_knn_3.dataset'
    datasets.concatenate_datasets(parts).save_to_disk(str(path), num_shards=2)
    config = tiny.configs['112M']['data']
    shutil.copy(bundle / 'token_dictionary.pkl',
                tok / sts.DEFAULT_TOKEN_DICTIONARY)
    (path / TOKENIZER_PARAMS_FILE).write_text(json.dumps({
        'tokenizer': 'CellGraphTokenizer', 'storage_format': 'compact',
        'model_input_size': config['model_input_size'],
        'n_neighs': config['n_neighs'],
        'token_dictionary_sha256': _sha256(bundle / 'token_dictionary.pkl')}))
    corpus = datasets.load_from_disk(str(path))
    for col in ('batch_value', 'assay_value', 'gene_panel_value'):
        assert col in corpus.column_names
    save_precomputed_split(
        corpus, [i for i, c in enumerate(corpus['cell_id'])
                 if c.startswith('ds1_b0_')],
        str(tok / 'tiny_compact_knn_3_precomputed_split_train.pkl'),
        excluded_batch_ids=['ds1_b1'])
    stride = config['model_input_size'] // (config['n_neighs'] + 1)
    slnt.main(Namespace(
        tokenized_data_folder_path=str(path), tokenizer_folder_path=str(tok),
        split='train', precomputed_split=None,
        layouts=[f"{config['n_neighs']}x{stride}", '2x8'],
        output_folder_path=None, workers=1, overwrite=False))
    toy = {'corpus': path, 'tok': tok}
    result = _run(toy, None, fractions=['0.5'],
                  layouts=[f"{config['n_neighs']}x{stride}", '2x8'])
    assert result['sections'] == ['ds1_b0'] and result['sizes'] == [30]
    assert result['annotations_source'] == 'token_dictionary'
    assert result['batch_mismatches'] == []
    ann = result['annotations']['ds1_b0']
    assert (ann['assay'], ann['species'], ann['tissue']) == (
        tiny.uns['assay'], tiny.uns['species'], tiny.uns['tissue'])
    assert ann['panel_size'] == str(_tiny_conftest.N_GENES)
    assert ann['batch_value_ok'] is True
    assert len(result['fractions']['train_sub50pct']['rows']) == 15


# ==========================================================================
# Screened populations and size-matched subsets: --exclude_sections,
# --population_tag, --totals, --match_records (corpus screen spec, sections
# B and E.3). The toy's decisions screen out 59_batch1 and 1007_batch2:
# N_pop = 911 - 2 - 284 = 625.
# ==========================================================================

import collections  # noqa: E402

BASELINE_COMMIT = 'a28925fb'
SCREEN = DATA_PREPARATION / 'screen_corpus_sections.py'
DECISION_HEADER = ('section', 'dataset_id', 'split', 'cells', 'decision',
                   'reason', 'source')
DECISIONS = [
    ('23_batch0', '23', 'train', 157, 'keep', '', 'rule'),
    ('49_batch0', '49', 'validation', 60, 'held_out', '', 'rule'),
    ('59_batch1', '59', 'train', 2, 'exclude', 'coordinates_nonfinite:0.5',
     'rule'),
    ('78_batch3', '78', 'train', 130, 'keep', '', 'rule'),
    ('1000_batch7', '1000', 'train', 3, 'keep', '', 'rule'),
    ('1000_batch11', '1000', 'train', 95, 'keep', '', 'rule'),
    ('1000_batch19', '1000', 'train', 45, 'keep', '', 'rule'),
    ('1000_batch70', '1000', 'train', 1, 'keep',
     'reviewed 2026-12-18: one cell, map clean', 'manual'),
    ('1002_batch1', '1002', 'test', 40, 'held_out', '', 'rule'),
    ('1002_batch3', '1002', 'test', 90, 'held_out', '', 'rule'),
    ('1002_batch15', '1002', 'train', 64, 'keep', '', 'rule'),
    ('1007_batch2', '1007', 'train', 284, 'exclude',
     'outlier_dataset:tx_median,genes_median', 'rule'),
    ('1007_batch5', '1007', 'train', 130, 'keep', '', 'rule'),
]
SCREENED_OUT = ['59_batch1', '1007_batch2']
N_POP = 625
# The subsets of the E.3 call in T order (fractions 0.05 and 0.25 of 625;
# the totals of the unscreened 5 % and 25 % records), their quotas over the
# 10 parent sections in natural order and their lambdas (spec E.3)
QC_SPLITS = {'train_qc_sub5pct': 31, 'train_qc_n46': 46,
             'train_qc_sub25pct': 156, 'train_qc_n228': 228}
QC_FRACTIONS = {'train_qc_sub5pct': '0.05', 'train_qc_sub25pct': '0.25'}
QC_MATCHED = {'train_qc_n46': 'train_sub5pct',
              'train_qc_n228': 'train_sub25pct'}
E3_QUOTAS = {31: [7, 0, 6, 1, 5, 2, 1, 3, 0, 6],
             46: [11, 0, 9, 1, 7, 3, 1, 5, 0, 9],
             156: [39, 0, 32, 1, 24, 11, 1, 16, 0, 32],
             228: [57, 0, 48, 1, 35, 16, 1, 23, 0, 47]}
E3_LAMBDA = {31: Fraction(9, 190), 46: Fraction(9, 128),
             156: Fraction(47, 190), 228: Fraction(19, 52)}
E3_TIE_RANKS = [3, 4, 0, 1, 5, 2, 6, 7]
UNSCREENED_N46 = [7, 1, 6, 1, 5, 2, 1, 3, 14, 6]
# record fields that name the script's commit or the time of the run
RUN_FIELDS = {'created', 'script_commit'}


def _decisions_text(rows=DECISIONS, header=DECISION_HEADER, end='\n'):
    lines = ['\t'.join(header)] + ['\t'.join(str(v) for v in row)
                                   for row in rows]
    return ''.join(line + end for line in lines)


def _write_decisions(path, rows=DECISIONS, **kwargs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_decisions_text(rows, **kwargs).encode('utf-8'))
    return path


def _changed(rows, which, remove=False, **values):
    """The decision rows with the row of section `which` changed (column
    name = new value) or removed."""
    out = []
    for row in rows:
        if row[0] == which:
            if remove:
                continue
            row = tuple(values.get(c, v) for c, v in zip(DECISION_HEADER,
                                                         row))
        out.append(row)
    return out


def _argv(toy, out, *extra, fractions=FRACTIONS, workers=1, layouts=LAYOUTS):
    """The arguments _run passes; fractions None gives no --fractions."""
    argv = ['--tokenized_data_folder_path', str(toy['corpus']),
            '--tokenizer_folder_path', str(toy['tok'])]
    if fractions is not None:
        argv += ['--fractions', *fractions]
    argv += ['--workers', str(workers), *extra]
    if out is not None:
        argv += ['--output_folder_path', str(out)]
    if layouts is not None:
        argv += ['--layouts', *layouts]
    return argv


def _run_with(module, toy, out, *extra, **kwargs):
    argv = _argv(toy, out, *extra, **kwargs)
    return module.run(module.parse_args(argv),
                      ['subsample_train_split.py', *argv])


def _refuses(toy, tmp_path, match, *extra, **kwargs):
    """A Failure matching `match`, with nothing written."""
    out = tmp_path / f'refused_{len(list(tmp_path.iterdir()))}'
    out.mkdir()
    with pytest.raises(sts.Failure, match=match):
        _run_with(sts, toy, out, *extra, **kwargs)
    assert not list(out.iterdir())


def _quotas_of(folder, split, sections):
    table = _read_tsv(_paths(folder, split)['composition'])
    assert [r['section'] for r in table] == sections
    return [int(r['n']) for r in table]


@pytest.fixture(scope='module')
def screened(toy, written, tmp_path_factory):
    """The E.3 call next to the written outputs (the unscreened 5 % and
    25 % subsets): --exclude_sections with the toy's decisions, FRACTIONS
    and --match_records of the unscreened records."""
    out = tmp_path_factory.mktemp('subsample_screened')
    for p in written['out'].iterdir():
        shutil.copy(p, out / p.name)
    decisions = _write_decisions(tmp_path_factory.mktemp('screen')
                                 / 'decisions.tsv')
    records = [_paths(out, s)['record'] for s in ('train_sub5pct',
                                                  'train_sub25pct')]
    result = _run(toy, out, '--exclude_sections', str(decisions),
                  '--match_records', *[str(r) for r in records])
    return {'out': out, 'result': result, 'decisions': decisions,
            'records': records}


# ------------------------------------- 1. byte identity with a28925fb

# a28925fb's files under analysis/data_preparation that the baseline runs
# need (the script, its imports and the checker)
BASELINE_FILES = ('subsample_train_split.py', 'save_layout_n_nonzero_tokens.py',
                  'heldout_batch_ids.py', 'checks/check_subsample_split.py')


def _baseline_path(tmp_path, relative):
    """a28925fb's analysis/data_preparation/<relative>: next to
    SUBSAMPLE_BASELINE (the path of its subsample_train_split.py, e.g. in a
    `git archive` export of a28925fb), else `git show` from this repository
    into tmp_path/baseline (with the script's imports). Skips the test if
    neither is available; fails instead with REQUIRE_BASELINE=1."""
    given = os.environ.get('SUBSAMPLE_BASELINE')
    folder = Path(given).parent if given else tmp_path / 'baseline'
    if not given and not folder.is_dir():
        (folder / 'checks').mkdir(parents=True)
        for base in BASELINE_FILES:
            try:
                text = subprocess.run(
                    ['git', '-C', str(REPO), 'show',
                     f'{BASELINE_COMMIT}:analysis/data_preparation/{base}'],
                    capture_output=True, check=True, timeout=120).stdout
            except (OSError, subprocess.SubprocessError):
                break
            (folder / base).write_bytes(text)
    path = folder / relative
    if not path.is_file():
        message = (f'no {BASELINE_COMMIT} baseline {relative}: set '
                   'SUBSAMPLE_BASELINE to its subsample_train_split.py (in an '
                   'export of the commit), or run in a clone')
        if os.environ.get('REQUIRE_BASELINE') == '1':
            pytest.fail(message)
        pytest.skip(message)
    return path


def _baseline_module(tmp_path):
    """a28925fb's subsample_train_split.py, loaded as
    subsample_train_split_a28925fb. Its import of
    save_layout_n_nonzero_tokens resolves to the module already loaded
    (neither branch changes it)."""
    path = _baseline_path(tmp_path, 'subsample_train_split.py')
    saved = list(sys.path)
    try:
        return _load('subsample_train_split_a28925fb', path)
    finally:
        sys.path[:] = saved   # the module put its folder first


@pytest.mark.parametrize('extra, fractions', [
    ((), FRACTIONS),
    (('--min_per_section', '0', '--seed', '3'), FRACTIONS),
    (('--allocation', 'tempered', '--alpha', '0.5'), FRACTIONS),
    (('--min_per_section', '0'), None),    # the default fractions
], ids=['default', 'min0_seed3', 'tempered', 'default_fractions'])
def test_byte_identical_to_a28925fb(toy, tmp_path, extra, fractions):
    """Without the new options every output equals a28925fb's: the job of
    a28925fb and this one run with the same arguments into the same folder
    (one after the other); split and list pickles, composition tables and
    summaries are byte-identical, and the records (subset and lists) differ
    at most in the fields that name the script's commit or the time
    (RUN_FIELDS), with their keys in the same order."""
    baseline = _baseline_module(tmp_path)
    out = tmp_path / 'out'
    out.mkdir()
    _run_with(baseline, toy, out, *extra, fractions=fractions)
    base_out = tmp_path / 'out_a28925fb'
    out.rename(base_out)
    out.mkdir()
    _run_with(sts, toy, out, *extra, fractions=fractions)
    names = sorted(p.name for p in out.iterdir())
    assert names == sorted(p.name for p in base_out.iterdir())
    assert sum(n.endswith('_composition.tsv') for n in names) == 2
    assert sum(n.endswith('.pkl.json') for n in names) == 2 * (
        1 + len(LAYOUTS))
    import re
    # a record's top-level line of a field in RUN_FIELDS (indent=2 JSON)
    run_line = re.compile(r'^  "(%s)": .*$' % '|'.join(sorted(RUN_FIELDS)),
                          re.M)
    differing = set()
    for n in names:
        old, new = (base_out / n).read_bytes(), (out / n).read_bytes()
        if not n.endswith('.pkl.json'):
            assert old == new, n
            continue
        # the records: byte-identical once the RUN_FIELDS lines are masked
        assert run_line.sub(r'  "\1": ...', old.decode()) == \
            run_line.sub(r'  "\1": ...', new.decode()), n
        old, new = json.loads(old), json.loads(new)
        keys = {k for k in set(old) | set(new) if old.get(k) != new.get(k)}
        assert keys <= RUN_FIELDS, (n, keys)
        assert list(old) == list(new), n
        differing |= keys
    # the fields that differ: none, or those naming the commit or the time
    assert differing <= RUN_FIELDS, differing


def test_checker_output_identical_to_a28925fb(written, screened, tmp_path):
    """B.8's contract: on a folder of old subsets only, the checker prints
    what a28925fb's checker prints, line for line; on the folder with the
    screened subsets as well, a28925fb's checker (which does not discover
    them) still prints the same."""
    old_checker = _baseline_path(tmp_path,
                                 'checks/check_subsample_split.py')

    def check(checker, folder):
        result = subprocess.run(
            [sys.executable, str(checker), '--tokenizer_folder_path',
             str(folder), '--name', NAME, '--no_heldout_file'],
            capture_output=True, text=True, timeout=300)
        assert result.returncode == 0, result.stdout[-3000:] + result.stderr
        return result.stdout
    expected = check(old_checker, written['out'])
    assert expected.splitlines()[0] == \
        "subsets: ['train_sub25pct', 'train_sub5pct']"
    assert check(CHECKER, written['out']) == expected
    assert check(old_checker, screened['out']) == expected


# --------------------------------------------------- 2. names and tags

def test_screened_and_totals_names_and_refused_tags():
    p = sts.parse_fraction
    name = sts.subset_split_name
    # positional calls: today's names
    assert name('train', p('0.1'), None, 1, 0) == 'train_sub10pct'
    assert name('train', p('0.01'), p('0.5'), 1, 0) == 'train_sub1pct_a0p5'
    assert name('train', p('0.1'), None, 0, 3) == 'train_sub10pct_min0_seed3'
    assert name('train', p('0.1'), None, 1, 0, tag='qc') == \
        'train_qc_sub10pct'
    assert name('train', None, None, 1, 0, total=5_000_000) == \
        'train_n5000000'
    assert name('train', None, None, 1, 0, tag='qc', total=9_603_194) == \
        'train_qc_n9603194'
    assert name('train', None, p('0.5'), 0, 3, tag='qc', total=46) == \
        'train_qc_n46_a0p5_min0_seed3'
    for kwargs in ({'total': 5}, {}):
        fraction = p('0.1') if kwargs else None
        with pytest.raises(ValueError, match='exactly one'):
            name('train', fraction, None, 1, 0, **kwargs)

    def args(*argv):
        return sts.parse_args(['--tokenized_data_folder_path', 'x',
                               '--tokenizer_folder_path', 'y', *argv])

    def splits(*argv):
        fractions, _ = sts._settings(args(*argv))
        return [f['split'] for f in fractions]
    assert splits('--exclude_sections', 'd.tsv') == ['train_qc_sub1pct',
                                                      'train_qc_sub10pct']
    assert splits('--exclude_sections', 'd.tsv', '--population_tag', 'qc2',
                  '--fractions', '0.1') == ['train_qc2_sub10pct']
    # totals alone: no default fractions; with --fractions: both
    assert splits('--totals', '46') == []
    assert splits('--match_records', 'r.json') == []
    assert splits('--totals', '46', '--fractions', '0.1') == \
        ['train_sub10pct']
    # an old Namespace (no new attributes) still works
    old = Namespace(**{k: v for k, v in vars(args()).items()
                       if k not in ('exclude_sections', 'population_tag',
                                    'totals', 'match_records',
                                    'allow_cell_count_mismatch')})
    old.fractions = ['0.1']
    assert [f['split'] for f in sts._settings(old)[0]] == ['train_sub10pct']
    for tag in ('Sub', 'sub1', 'n12', 'a' * 17, 'QC'):
        with pytest.raises(sts.Failure, match='--population_tag'):
            splits('--exclude_sections', 'd.tsv', '--population_tag', tag)
    assert splits('--exclude_sections', 'd.tsv', '--population_tag',
                  'a' * 16) == [f"train_{'a' * 16}_sub1pct",
                                f"train_{'a' * 16}_sub10pct"]
    with pytest.raises(sts.Failure, match='together with --exclude_sections'):
        splits('--population_tag', 'qc')
    with pytest.raises(sts.Failure, match='allow_cell_count_mismatch'):
        splits('--allow_cell_count_mismatch')
    # the totals requests
    totals = sts._total_requests(args('--totals', '228', '46'), None, None)
    assert [(t['split'], t['total'], t['source'], t['matched'])
            for t in totals] == [('train_n228', 228, 'totals', None),
                                 ('train_n46', 46, 'totals', None)]
    assert sts._total_requests(args('--totals', '46', '--seed', '3'), 'qc',
                               None)[0]['split'] == 'train_qc_n46_seed3'
    for argv, match in ((('--totals', '0'), "--totals '0'"),
                        (('--totals', '4.5'), "--totals '4.5'"),
                        (('--totals', '-3'), "--totals '-3'"),
                        (('--totals', '46', '46'), 'listed twice')):
        with pytest.raises(sts.Failure, match=match):
            sts._total_requests(args(*argv), None, None)


# --------------------------------------------- 3. the decisions reader

def test_read_decisions(tmp_path, caplog):
    path = _write_decisions(tmp_path / 'decisions.tsv')
    d = sts.read_decisions(str(path))
    assert d['path'] == os.path.abspath(path)
    assert d['sha256'] == _sha256(path)
    assert d['size_bytes'] == path.stat().st_size
    assert list(d['rows']) == [r[0] for r in DECISIONS]
    row = d['rows']['1007_batch2']
    assert (row['cells'], row['decision'], row['split'], row['source']) == (
        284, 'exclude', 'train', 'rule')
    assert d['rows']['1000_batch70']['reason'] == \
        'reviewed 2026-12-18: one cell, map clean'
    assert d['warnings'] == []

    def rows_of(decisions):
        return {s: {k: v for k, v in r.items() if k != 'line'}
                for s, r in decisions['rows'].items()}
    # accepted: \r\n line ends, extra columns, empty lines
    crlf = tmp_path / 'crlf.tsv'
    crlf.write_bytes(_decisions_text(end='\r\n').encode())
    assert rows_of(sts.read_decisions(str(crlf))) == rows_of(d)
    extra = _write_decisions(
        tmp_path / 'extra.tsv', [r + ('x',) for r in DECISIONS],
        header=DECISION_HEADER + ('note',))
    assert rows_of(sts.read_decisions(str(extra))) == rows_of(d)
    blank = tmp_path / 'blank.tsv'
    blank.write_text(_decisions_text().replace('\n', '\n\n', 3))
    assert rows_of(sts.read_decisions(str(blank))) == rows_of(d)
    # warned: a dataset_id that is not the section's prefix
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        w = sts.read_decisions(str(_write_decisions(
            tmp_path / 'dataset_id.tsv',
            _changed(DECISIONS, '78_batch3', dataset_id='77'))))
    assert w['warnings'] == ["78_batch3: dataset_id '77', the section's "
                             "prefix is '78'"]
    assert 'whose dataset_id is not the prefix' in caplog.text
    # refused, each with its message
    review = _changed(_changed(DECISIONS, '23_batch0', decision='review',
                               reason='dead_area:tile:0.3'),
                      '1000_batch11', decision='review',
                      reason='low_vs_bin:tx_median')
    cases = {
        'comment': ('# a comment\n' + _decisions_text(),
                    'comment lines are not part of the decisions format'),
        'missing_column': (_decisions_text(
            [r[:-1] for r in DECISIONS], header=DECISION_HEADER[:-1]),
            r"missing columns \['source'\]"),
        'short_line': (_decisions_text() + '2000_batch0\t2000\ttrain\t5\n',
                       '4 fields, the header has 7'),
        'decision': (_decisions_text(_changed(DECISIONS, '78_batch3',
                                              decision='drop')),
                     "decision 'drop'"),
        'review': (_decisions_text(review),
                   r'still hold review rows(.|\n)*23_batch0: '
                   r'dead_area:tile:0.3\n  1000_batch11: '
                   r'low_vs_bin:tx_median'),
        'duplicated': (_decisions_text(DECISIONS + [DECISIONS[3]]),
                       r'duplicated sections(.|\n)*78_batch3 \(lines 5, 15\)'),
        'keep_test': (_decisions_text(_changed(DECISIONS, '78_batch3',
                                               split='test')),
                      'keep/exclude rows of sections whose split is not '
                      'train'),
        'heldout_train': (_decisions_text(_changed(DECISIONS, '49_batch0',
                                                   split='train')),
                          'held_out rows whose split is train'),
        'cells': (_decisions_text(_changed(DECISIONS, '78_batch3',
                                           cells='12a')),
                  "cells '12a'"),
        'source': (_decisions_text(_changed(DECISIONS, '78_batch3',
                                            source='auto')),
                   "source 'auto'"),
        'section_spaces': (_decisions_text(_changed(DECISIONS, '78_batch3',
                                                    section=' 78_batch3')),
                           'surrounding spaces'),
        'empty': ('', 'is empty'),
    }
    for case, (text, match) in cases.items():
        bad = tmp_path / f'{case}.tsv'
        bad.write_text(text)
        with pytest.raises(sts.Failure, match=match):
            sts.read_decisions(str(bad))
    latin = tmp_path / 'latin1.tsv'
    latin.write_bytes(_decisions_text().encode() + 'caf\xe9'.encode('latin-1'))
    with pytest.raises(sts.Failure, match='is not UTF-8 text'):
        sts.read_decisions(str(latin))
    with pytest.raises(sts.Failure, match='No such file'):
        sts.read_decisions(str(tmp_path / 'absent.tsv'))


# ------------------------------------------- 4. applying the decisions

def test_apply_decisions(toy, written, tmp_path, caplog):
    sections, sizes = _parent_sizes(_cell_ids(toy['corpus']))
    corpus = dict(zip(sections, sizes))
    corpus.update({'49_batch0': 60, '1002_batch1': 40, '1002_batch3': 90})
    excluded = sorted(VAL + TEST)

    def apply(rows, allow=False):
        path = _write_decisions(
            tmp_path / f'd_{len(list(tmp_path.iterdir()))}.tsv', rows)
        return sts.apply_decisions(sts.read_decisions(str(path)), sections,
                                   sizes, corpus, excluded, allow)
    mask, info = apply(DECISIONS)
    assert mask.dtype == bool
    assert mask.tolist() == [s not in SCREENED_OUT for s in sections]
    assert info['excluded'] == SCREENED_OUT
    assert info['kept'] == [s for s in sections if s not in SCREENED_OUT]
    assert info['cell_count_mismatches'] == []
    assert info['heldout_cell_count_mismatches'] == []
    all_exclude = [r[:4] + ('exclude',) + r[5:] if r[4] == 'keep' else r
                   for r in DECISIONS]
    for rows, match in (
            (_changed(DECISIONS, '78_batch3', remove=True),
             r'has no row for 1 sections(.|\n)*78_batch3'),
            (DECISIONS + [('2000_batch0', '2000', 'train', 5, 'keep', '',
                           'rule')],
             'decision rows for sections the parent split does not hold'),
            (DECISIONS + [('2000_batch0', '2000', 'test', 5, 'held_out', '',
                           'rule')],
             'not an excluded batch id of the parent split'),
            (_changed(DECISIONS, '78_batch3', decision='held_out',
                      split='test'),
             'held_out rows for sections of the parent split'),
            (all_exclude, 'keeps no section'),
            (_changed(DECISIONS, '78_batch3', cells=131),
             r"cells are not the section's rows in the corpus(.|\n)*"
             r'78_batch3: cells 131, corpus rows 130')):
        with pytest.raises(sts.Failure, match=match):
            apply(rows)
    mask, info = apply(_changed(DECISIONS, '78_batch3', cells=131),
                       allow=True)
    assert info['cell_count_mismatches'] == [
        {'section': '78_batch3', 'cells': 131, 'parent_rows': 130}]
    # warnings only: a held_out row with other cells; nothing excluded
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        mask, info = apply(_changed(DECISIONS, '49_batch0', cells=61))
    assert info['heldout_cell_count_mismatches'] == [
        {'section': '49_batch0', 'cells': 61, 'corpus_rows': 60}]
    assert 'held_out rows whose cells are not their corpus rows' in \
        caplog.text
    all_keep = [r[:4] + ('keep', '', 'rule') if r[4] == 'exclude' else r
                for r in DECISIONS]
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        mask, info = apply(all_keep)
    assert mask.all() and 'the decisions exclude no section' in caplog.text
    # End to end: decisions that keep every section give today's quotas and
    # rows (only the names differ)
    out = tmp_path / 'all_keep'
    out.mkdir()
    keep_path = _write_decisions(tmp_path / 'all_keep.tsv', all_keep)
    result = _run(toy, out, '--exclude_sections', str(keep_path),
                  layouts=['3x8'])
    for split in ('train_sub5pct', 'train_sub25pct'):
        qc = split.replace('train_', 'train_qc_')
        assert result['fractions'][qc]['rows'].tolist() == \
            written['result']['fractions'][split]['rows'].tolist()
        assert _quotas_of(out, qc, sections) == _quotas_of(
            written['out'], split, sections)
    # a cells mismatch: refused, or recorded with --allow_cell_count_mismatch
    mismatch = _write_decisions(tmp_path / 'mismatch.tsv', _changed(
        DECISIONS, '78_batch3', cells=131))
    _refuses(toy, tmp_path, "cells are not the section's rows",
             '--exclude_sections', str(mismatch), layouts=['3x8'])
    out = tmp_path / 'allowed'
    out.mkdir()
    _run(toy, out, '--exclude_sections', str(mismatch),
         '--allow_cell_count_mismatch', fractions=['0.25'], layouts=['3x8'])
    record = json.loads(_paths(out, 'train_qc_sub25pct')['record']
                        .read_text())
    assert record['screen']['cell_count_mismatches'] == [
        {'section': '78_batch3', 'cells': 131, 'parent_rows': 130}]
    assert record['screen']['allow_cell_count_mismatch'] is True


def test_apply_decisions_compares_the_cells_of_exclude_rows(toy, tmp_path):
    """Mutation review tm-20 (B04): the cells of an exclude row are compared
    with the section's parent rows as those of a keep row are (a stale
    decisions file whose exclude rows disagree with the corpus is
    refused, or recorded with allow_mismatch)."""
    sections, sizes = _parent_sizes(_cell_ids(toy['corpus']))
    parent = dict(zip(sections, sizes))
    corpus = dict(parent)
    corpus.update({'49_batch0': 60, '1002_batch1': 40, '1002_batch3': 90})
    path = _write_decisions(tmp_path / 'exclude_cells.tsv', _changed(
        DECISIONS, '59_batch1', cells=parent['59_batch1'] + 1))
    with pytest.raises(sts.Failure,
                       match=r"1 keep/exclude rows whose cells are not the "
                             r"section's rows in the corpus(.|\n)*"
                             r'59_batch1: cells 3, corpus rows 2'):
        sts.apply_decisions(sts.read_decisions(str(path)), sections, sizes,
                            corpus, sorted(VAL + TEST), False)
    _, info = sts.apply_decisions(sts.read_decisions(str(path)), sections,
                                  sizes, corpus, sorted(VAL + TEST), True)
    assert info['cell_count_mismatches'] == [
        {'section': '59_batch1', 'cells': 3, 'parent_rows': 2}]


# ------------------------------------------------ 5. the screened run

def test_screened_run(toy, written, screened):
    """The E.3 call: E.3's quotas (recounted from the rows' cell ids and by
    brute force over the kept sections with dense tie ranks), no row of a
    screened-out section, the four subsets nested in T order, the
    composition rows, every screened summary field recomputed from the
    table and the toy, the records, the lists and run()'s population."""
    out, result = screened['out'], screened['result']
    decisions = screened['decisions']
    cell_ids = _cell_ids(toy['corpus'])
    sections, sizes = _parent_sizes(cell_ids)
    kept = [s for s in sections if s not in SCREENED_OUT]
    kept_sizes = [sizes[sections.index(s)] for s in kept]
    assert sum(kept_sizes) == N_POP and sum(sizes) == 911
    tie_keys = {s: sts.tie_key(s, 0) for s in sections}
    order = sorted(kept, key=lambda s: (tie_keys[s], s))
    tie_rank = [order.index(s) for s in kept]
    assert tie_rank == E3_TIE_RANKS
    assert list(result['fractions']) == list(QC_SPLITS)
    assert result['population'] == {
        'kept': kept, 'excluded': SCREENED_OUT, 'N_pop': N_POP,
        'decisions_sha256': _sha256(decisions)}
    parent_rows = pickle.loads(toy['parent'].read_bytes())['indices']
    parent_lists = {k: list(pickle.loads(
        (toy['tok'] / f'{NAME}_n_nonzero_tokens_train_{k}.pkl').read_bytes()))
        for k in LAYOUTS}
    in_pop = [_batch_id(cell_ids[r]) not in SCREENED_OUT for r in parent_rows]
    decision_rows = {r[0]: r for r in DECISIONS}
    unscreened = {r['section']: r for r in _read_tsv(
        _paths(written['out'], 'train_sub5pct')['composition'])}
    names = list(QC_SPLITS)
    previous = None
    for split, total in QC_SPLITS.items():
        fraction = QC_FRACTIONS.get(split)
        f = Fraction(fraction) if fraction else Fraction(total, N_POP)
        paths = _paths(out, split)
        rows = result['fractions'][split]['rows'].tolist()
        assert len(rows) == total and rows == sorted(set(rows))
        selected = [_batch_id(cell_ids[r]) for r in rows]
        counts = [selected.count(s) for s in sections]
        assert counts == E3_QUOTAS[total], split
        assert [counts[sections.index(s)] for s in kept] == brute_quotas(
            kept_sizes, kept_sizes, [1] * len(kept), total, tie_rank)
        assert not set(selected) & set(SCREENED_OUT + VAL + TEST)
        if previous is not None:
            assert set(previous) <= set(rows)
        previous = rows
        # within a section, the cells with the smallest keys
        for s in ('23_batch0', '1007_batch5'):
            cells = [c for c in cell_ids if _batch_id(c) == s]
            keys = sts.row_keys(sts.id64_many(cells), 0)
            chosen = {cells[i] for i in np.argsort(keys, kind='stable')[
                :counts[sections.index(s)]]}
            assert chosen == {cell_ids[r] for r in rows
                              if _batch_id(cell_ids[r]) == s}

        # ---- the composition table
        first = paths['composition'].read_text().split('\n')[0]
        count = (f'{total}' if fraction else
                 f'{total} rows (matched to {QC_MATCHED[split]})')
        assert first == (
            f"# {paths['record'].name}: {split}, {count} of the 625 rows of "
            f'the screened population (911 rows of {NAME}_precomputed_split_'
            'train.pkl, 2 sections screened out by decisions.tsv)')
        table = _read_tsv(paths['composition'])
        assert list(table[0])[-3:] == ['decision', 'decision_reason',
                                       'decision_source']
        assert [r['section'] for r in table] == sections
        assert [int(r['n']) for r in table] == E3_QUOTAS[total]
        by = {r['section']: r for r in table}
        lam = E3_LAMBDA[total]
        for s, r in by.items():
            d = decision_rows[s]
            assert (r['decision'], r['decision_reason'],
                    r['decision_source']) == (d[4], d[5], d[6])
            assert (r['first_row'], r['n_row_ranges']) == (
                unscreened[s]['first_row'], unscreened[s]['n_row_ranges'])
            n_s = int(r['N_parent'])
            if s in SCREENED_OUT:
                assert (r['n'], r['n_over_N'], r['ideal'], r['weight'],
                        r['webster_quotient'], r['rule'],
                        r['design_weight']) == (
                    '0', '0.000000', '0.000', '0', '', 'excluded', '')
                assert all(r[f'tokens_{k}'] == '0' for k in LAYOUTS)
                assert all(r[f'exposure_k{k}'] == '0.0000'
                           for k in (5, 3, 2))
                continue
            assert float(r['ideal']) == pytest.approx(float(f * n_s),
                                                      abs=5e-4)
            assert int(r['weight']) == n_s
            assert float(r['webster_quotient']) == pytest.approx(
                float(lam * n_s), abs=5e-5)
        assert by['1000_batch70']['rule'] == 'whole'
        if total in (31, 46):
            assert by['1000_batch7']['rule'] == 'floor'
        if total == 228:
            assert (by['78_batch3']['rule'], by['1007_batch5']['rule']) == (
                'tie-in', 'tie-out')

        # ---- the summary, every screened field recomputed (C44)
        summary = json.loads(paths['summary'].read_text())
        assert (summary['split'], summary['T'], summary['N'],
                summary['N_parent'], summary['n_sections'],
                summary['n_sections_parent'],
                summary['n_sections_excluded']) == (
            split, total, N_POP, 911, 8, 10, 2)
        assert summary['screen'] == {
            'decisions_file': os.path.abspath(decisions),
            'decisions_sha256': _sha256(decisions), 'population_tag': 'qc'}
        if fraction:
            assert (summary['fraction'], summary['fraction_exact']) == (
                fraction, f'{f.numerator}/{f.denominator}')
            assert 'total' not in summary and 'total_source' not in summary
        else:
            assert summary['fraction'] is None
            assert summary['fraction_exact'] is None
            assert (summary['total'], summary['total_source']) == (
                total, 'match_records')
        assert summary['lambda'] == f'{lam.numerator}/{lam.denominator}'
        kq = [(n, q) for s, n, q in zip(sections, sizes, E3_QUOTAS[total])
              if s not in SCREENED_OUT]
        covered = [(n, q) for n, q in kq if q]
        deff = total * sum(n * n / q for n, q in covered) / sum(
            n for n, _ in covered) ** 2
        assert summary['kish_deff'] == pytest.approx(deff)
        assert summary['max_abs_n_minus_fN'] == pytest.approx(
            float(max(abs(q - f * n) for n, q in kq)), abs=1e-6)
        assert summary['sections_covered_share'] == pytest.approx(
            sum(n for n, _ in covered) / N_POP, abs=1e-6)
        assert summary['rules'] == dict(sorted(collections.Counter(
            r['rule'] for r in table).items()))
        assert summary['tied_sections'] == (2 if total == 228 else 0)
        assert summary['tie_in_sections'] == (1 if total == 228 else 0)
        for k in (5, 3, 2):
            exposed = 0.0
            for n, q in kq:
                k_s = min(k, n - 1)
                exposed += n * (1 - math.comb(n - k_s - 1, q)
                                / math.comb(n, q))
            e = summary['exposure'][f'k{k}']
            assert e['neighbours'] == k
            assert e['exposed_share_bound'] == pytest.approx(
                exposed / N_POP, abs=2e-6)
            assert e['exposed_share_bound_of_parent'] == pytest.approx(
                exposed / 911, abs=2e-6)
            assert e['context_only_share_bound'] == pytest.approx(
                (exposed - total) / N_POP, abs=2e-6)
            assert e['expected_exposed_cells_bound'] == round(exposed)
            assert e['simple_bound'] == pytest.approx(
                1 - (1 - float(f)) ** (k + 1), abs=1e-6)
        for k in LAYOUTS:
            t = summary['tokens'][k]
            sub = list(pickle.loads(paths['lengths'][k].read_bytes()))
            pop = [v for v, ok in zip(parent_lists[k], in_pop) if ok]
            assert t['subset_sum'] == sum(sub) == sum(
                int(r[f'tokens_{k}']) for r in table)
            assert t['parent_sum'] == sum(parent_lists[k])
            assert t['population_sum'] == sum(pop)
            assert t['population_mean'] == pytest.approx(
                sum(pop) / len(pop), abs=1e-4)
            assert t['ratio'] == pytest.approx(sum(sub) / sum(pop), abs=1e-6)
            assert t['ratio_parent'] == pytest.approx(
                sum(sub) / sum(parent_lists[k]), abs=1e-6)
            assert t['subset_mean'] == pytest.approx(sum(sub) / len(sub),
                                                     abs=1e-4)
        for column in ('assay', 'dataset_id', 'tissue'):
            expected = {}
            for r in table:
                g = expected.setdefault(r[column], collections.Counter())
                g['N_parent'] += int(r['N_parent'])
                g['n'] += int(r['n'])
                if r['decision'] == 'keep':
                    g['n_sections'] += 1
                    g['N_population'] += int(r['N_parent'])
                else:
                    g['n_sections_excluded'] += 1
            groups = {g['value']: g for g in summary['groups'][column]}
            assert set(groups) == set(expected)
            for value, g in groups.items():
                e = expected[value]
                assert [g[k] for k in ('n_sections', 'n_sections_excluded',
                                       'N_parent', 'N_population', 'n')] == [
                    e[k] for k in ('n_sections', 'n_sections_excluded',
                                   'N_parent', 'N_population', 'n')]
                share_pop = e['N_population'] / N_POP
                share_sub = e['n'] / total
                assert g['share_population'] == pytest.approx(share_pop,
                                                              abs=1e-6)
                assert g['share_parent'] == pytest.approx(
                    e['N_parent'] / 911, abs=1e-6)
                assert g['share_subset'] == pytest.approx(share_sub,
                                                          abs=1e-6)
                if share_pop:
                    assert g['ratio'] == pytest.approx(share_sub / share_pop,
                                                       abs=1e-4)
                else:   # dataset 59: screened out entirely
                    assert value == '59' and g['ratio'] is None
                assert g['ratio_parent'] == pytest.approx(
                    share_sub / (e['N_parent'] / 911), abs=1e-4)

        # ---- the subset record
        record = json.loads(paths['record'].read_text())
        sampling = record['sampling']
        assert (sampling['T'], sampling['N']) == (total, N_POP)
        assert sampling['allocation']['lambda'] == \
            f'{lam.numerator}/{lam.denominator}'
        if total == 228:
            assert sampling['allocation']['tied_sections'] == [
                '78_batch3', '1007_batch5']
            assert sampling['allocation']['tie_in_sections'] == ['78_batch3']
        if fraction:
            assert sampling['fraction'] == fraction
            assert 'total_source' not in sampling
        else:
            matched_path = screened['records'][names.index(split) // 2]
            matched = json.loads(matched_path.read_text())
            assert sampling['fraction'] is None
            assert sampling['fraction_exact'] is None
            assert (sampling['total'], sampling['total_source']) == (
                total, 'match_records')
            assert sampling['matched_record'] == {
                'path': os.path.abspath(matched_path),
                'sha256': _sha256(matched_path),
                'split': QC_MATCHED[split], 'n_rows': total,
                'terra_commit': matched['terra_commit'], 'warnings': []}
        screen = record['screen']
        assert screen == {
            'decisions_file': os.path.abspath(decisions),
            'decisions_sha256': _sha256(decisions),
            'decisions_size_bytes': decisions.stat().st_size,
            'population_tag': 'qc',
            'n_sections_parent': 10, 'n_sections_kept': 8,
            'n_sections_excluded': 2,
            'n_rows_parent': 911, 'n_rows_kept': 625, 'n_rows_excluded': 286,
            'excluded_sections': [
                {'section': '59_batch1', 'cells': 2,
                 'reason': 'coordinates_nonfinite:0.5', 'source': 'rule'},
                {'section': '1007_batch2', 'cells': 284,
                 'reason': 'outlier_dataset:tx_median,genes_median',
                 'source': 'rule'}],
            'excluded_sections_sha256': hashlib.sha256(
                b'59_batch1\n1007_batch2\n').hexdigest(),
            'n_held_out_sections': 3,
            'cell_count_mismatches': [], 'allow_cell_count_mismatch': False}
        assert record['parent']['excluded_batch_ids'] == [
            '1002_batch1', '1002_batch3', '49_batch0']
        raw = pickle.loads(paths['split'].read_bytes())
        assert raw['excluded_batch_ids'] == ['1002_batch1', '1002_batch3',
                                             '49_batch0']
        i = names.index(split)
        assert [c['split'] for c in record['nesting']['contains']] == \
            names[:i]
        assert [c['split'] for c in record['nesting']['nested_in']] == \
            names[i + 1:]
        assert record['results']['kish_deff'] == summary['kish_deff']
        # ---- the lists: the subsample block
        for k in LAYOUTS:
            list_record = json.loads(Path(f"{paths['lengths'][k]}.json")
                                     .read_text())
            block = list_record['subsample']
            assert block['population_tag'] == 'qc'
            assert block['decisions_sha256'] == _sha256(decisions)
            assert block['total'] == (None if fraction else total)
            assert block['fraction'] == fraction
            assert block['record'] == paths['record'].name


# --------------------------------------- 6. totals and match records

def test_totals_and_match_records(toy, written, screened, tmp_path, caplog):
    sections, _ = _parent_sizes(_cell_ids(toy['corpus']))
    decisions = str(screened['decisions'])
    rec5, rec25 = (str(p) for p in screened['records'])
    # --totals 46 228 gives the outputs of --match_records, apart from the
    # fields that name the source
    out = tmp_path / 'totals'
    out.mkdir()
    _run(toy, out, '--exclude_sections', decisions, '--totals', '46', '228')
    for split in QC_SPLITS:
        a, b = _paths(screened['out'], split), _paths(out, split)
        assert a['split'].read_bytes() == b['split'].read_bytes()
        for k in LAYOUTS:
            assert a['lengths'][k].read_bytes() == \
                b['lengths'][k].read_bytes()
            assert _without(json.loads(Path(f"{a['lengths'][k]}.json")
                                       .read_text())) == \
                _without(json.loads(Path(f"{b['lengths'][k]}.json")
                                    .read_text()))
        table_a = a['composition'].read_text().split('\n')
        table_b = b['composition'].read_text().split('\n')
        sum_a = json.loads(a['summary'].read_text())
        sum_b = json.loads(b['summary'].read_text())
        rec_a = _without(json.loads(a['record'].read_text()))
        rec_b = _without(json.loads(b['record'].read_text()))
        if split in QC_MATCHED:
            assert table_a[0].replace(f'matched to {QC_MATCHED[split]}',
                                      'given with --totals') == table_b[0]
            table_a, table_b = table_a[1:], table_b[1:]
            assert (sum_a.pop('total_source'), sum_b.pop('total_source')) \
                == ('match_records', 'totals')
            assert (rec_a['sampling'].pop('total_source'),
                    rec_b['sampling'].pop('total_source')) == (
                'match_records', 'totals')
            assert rec_a['sampling'].pop('matched_record')['split'] == \
                QC_MATCHED[split]
            assert rec_b['sampling'].pop('matched_record') is None
        assert table_a == table_b
        assert sum_a == sum_b
        assert rec_a == rec_b
    # without --exclude_sections, --totals 46 alone: train_n46 with today's
    # unscreened quotas (and rows: the 5 % subset has 46 rows)
    out = tmp_path / 'unscreened'
    out.mkdir()
    result = _run_with(sts, toy, out, '--totals', '46', fractions=None)
    assert list(result['fractions']) == ['train_n46']
    assert result['population']['N_pop'] == 911
    assert result['population']['excluded'] == []
    assert _quotas_of(out, 'train_n46', sections) == UNSCREENED_N46
    assert result['fractions']['train_n46']['rows'].tolist() == \
        written['result']['fractions']['train_sub5pct']['rows'].tolist()
    paths = _paths(out, 'train_n46')
    assert paths['composition'].read_text().split('\n')[0] == (
        f"# {paths['record'].name}: train_n46, 46 rows (given with --totals) "
        f'of the 911 rows of {NAME}_precomputed_split_train.pkl')
    assert 'decision' not in _read_tsv(paths['composition'])[0]
    summary = json.loads(paths['summary'].read_text())
    assert (summary['fraction'], summary['total'], summary['total_source'],
            summary['N']) == (None, 46, 'totals', 911)
    assert 'screen' not in summary and 'N_parent' not in summary
    record = json.loads(paths['record'].read_text())
    assert 'screen' not in record
    assert (record['sampling']['N'], record['sampling']['matched_record']) \
        == (911, None)
    block = json.loads(Path(f"{paths['lengths']['3x8']}.json").read_text())[
        'subsample']
    assert (block['fraction'], block['population_tag'],
            block['decisions_sha256'], block['total']) == (None, None, None,
                                                           46)
    # refused
    other_parent = tmp_path / 'other_parent.pkl.json'
    rec = json.loads(Path(rec5).read_text())
    rec['parent']['sha256'] = '0' * 64
    other_parent.write_text(json.dumps(rec))
    _refuses(toy, tmp_path, r'is not a subset record of this corpus and '
             r'parent split:\n  parent sha256 000000000000',
             '--exclude_sections', decisions, '--match_records',
             str(other_parent))
    not_json = tmp_path / 'not_json.pkl.json'
    not_json.write_text('{')
    _refuses(toy, tmp_path, 'Expecting', '--match_records', str(not_json),
             fractions=None)
    _refuses(toy, tmp_path, 'a total is listed twice', '--totals', '46', '46',
             fractions=None)
    _refuses(toy, tmp_path, 'a total is listed twice', '--totals', '46',
             '--match_records', rec5, fractions=None)
    _refuses(toy, tmp_path, 'identical subsets: train_qc_sub5pct and '
             'train_qc_n31 both have 31 rows', '--exclude_sections',
             decisions, '--totals', '31', fractions=['0.05'])
    _refuses(toy, tmp_path, "--totals '0'", '--totals', '0', fractions=None)
    _refuses(toy, tmp_path, 'more than the 625 rows of the screened '
             'population', '--exclude_sections', decisions, '--totals', '626',
             fractions=None)
    _refuses(toy, tmp_path, 'more than the 911 rows of the parent split',
             '--totals', '912', fractions=None)
    _refuses(toy, tmp_path, 'fewer than the 8 cells that the minimum of 1 per '
             'section takes from the 8 sections', '--exclude_sections',
             decisions, '--totals', '7', fractions=None)
    # an output of the run that is one of its inputs
    folder = tmp_path / 'replace'
    shutil.copytree(screened['out'], folder)
    with pytest.raises(sts.Failure, match='would replace its inputs'):
        _run_with(sts, toy, folder, '--exclude_sections', decisions,
                  '--match_records',
                  str(_paths(folder, 'train_qc_n46')['record']),
                  '--overwrite', fractions=None)
    # warnings, recorded in the record, the run going on: a matched record
    # with another corpus record_sha256 (C35) and another TERRA commit (C25)
    edited = tmp_path / 'edited.pkl.json'
    rec = json.loads(Path(rec5).read_text())
    rec['corpus']['record_sha256'] = 'f' * 64
    rec['terra_commit'] = 'abc1234'
    edited.write_text(json.dumps(rec))
    out = tmp_path / 'warned'
    out.mkdir()
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _run_with(sts, toy, out, '--exclude_sections', decisions,
                  '--match_records', str(edited), fractions=None,
                  layouts=['3x8'])
    record = json.loads(_paths(out, 'train_qc_n46')['record'].read_text())
    warnings = record['sampling']['matched_record']['warnings']
    assert len(warnings) == 2
    assert warnings[0].startswith('its corpus record_sha256 ffffffffffff...')
    assert warnings[1] == (
        f"the matched subset was made with TERRA abc1234, this run uses "
        f"{record['terra_commit']}: set TERRA_SRC to the same export")
    assert record['sampling']['matched_record']['terra_commit'] == 'abc1234'
    assert all(w in caplog.text for w in warnings)


def test_match_record_size_and_population_floors(toy, screened, tmp_path):
    """Mutation review tm-20 (B07, B08): a match record whose n_rows is not
    its sampling T is refused; a total between the floors of the screened
    population (8 sections) and those of the parent (10) is sampled, one
    row per kept section and one more."""
    sections, _ = _parent_sizes(_cell_ids(toy['corpus']))
    decisions = str(screened['decisions'])
    rec = json.loads(Path(screened['records'][0]).read_text())
    T = rec['sampling']['T']
    rec['n_rows'] = T + 1
    edited = tmp_path / 'n_rows_not_T.pkl.json'
    edited.write_text(json.dumps(rec))
    _refuses(toy, tmp_path, f'n_rows {T + 1} is not its sampling T {T}',
             '--exclude_sections', decisions, '--match_records', str(edited),
             fractions=None)
    out = tmp_path / 'total_9'
    out.mkdir()
    _run_with(sts, toy, out, '--exclude_sections', decisions, '--totals', '9',
              fractions=None, layouts=['3x8'])
    quotas = _quotas_of(out, 'train_qc_n9', sections)
    assert sum(quotas) == 9
    assert all((q == 0) if s in SCREENED_OUT else q >= 1
               for s, q in zip(sections, quotas))


# ------------------------------------ 7. TERRA reads the screened splits

def test_terra_accepts_screened_splits(toy, screened, caplog):
    corpus = datasets.load_from_disk(str(toy['corpus']))
    for split in QC_SPLITS:
        paths = _paths(screened['out'], split)
        rows = screened['result']['fractions'][split]['rows'].tolist()
        assert load_precomputed_split(str(paths['split']), corpus) == rows
        args = {'data': {'tokenized_data_folder_path': str(toy['corpus']),
                         'precomputed_split': str(paths['split']),
                         'val_batch_ids': VAL, 'test_batch_ids': TEST},
                'meta': {'cell_pos_enc': 'coord'}}
        caplog.clear()
        with caplog.at_level(logging.INFO):
            train, val, test = prepare_dataset(args, train_mode=True)
        assert val is None and test is None
        assert train._indices.column('indices').to_pylist() == rows
        assert 'records that it excludes the test and validation batches' \
            in caplog.text


# -------------------------------- 8. validate_split.py on the folder

def test_validate_split_accepts_screened_subsets(toy, screened, tmp_path):
    folder = tmp_path / 'tokenizer'
    shutil.copytree(screened['out'], folder)
    corpus = datasets.load_from_disk(str(toy['corpus']))
    save_precomputed_split(corpus, list(range(len(corpus))),
                           str(folder / f'{NAME}_precomputed_split_full.pkl'))
    result = _validate_split(toy['corpus'], folder)
    assert result.returncode == 0, (result.stdout[-4000:]
                                    + result.stderr[-3000:])
    stale = [line for line in result.stdout.splitlines()
             if '] stale:' in line]
    assert not [line for line in stale if line.startswith('[FAIL]')
                or line.startswith('[WARN]')], stale
    fits = '[INFO] stale: extra per-layout n_nonzero list fits its split'
    # the lists of the parent and of the 6 subsets; the parent split and the
    # 6 subset splits
    assert sum(line.startswith(fits) for line in stale) == 7 * len(LAYOUTS)
    assert sum(line.startswith('[INFO] stale: extra split file fits this '
                               'dataset') for line in stale) == 7


# ------------------------------------------------------- 9. the checker

def test_check_screened_subsets(toy, written, screened, tmp_path,
                                monkeypatch):
    folder = tmp_path / 'tok'
    shutil.copytree(screened['out'], folder)
    old = _check_subsets(written['out'], '--no_heldout_file')
    assert old.returncode == 0, old.stdout[-3000:] + old.stderr
    result = _check_subsets(folder, '--no_heldout_file')
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr
    lines = result.stdout.splitlines()
    assert lines[-1] == 'RESULT: PASS'
    assert lines[0] == ("subsets: ['train_qc_n228', 'train_qc_n46', "
                        "'train_qc_sub25pct', 'train_qc_sub5pct', "
                        "'train_sub25pct', 'train_sub5pct']")

    def of_old_subsets(text):
        return [line for line in text.splitlines() if line.startswith(
            ('PASS train_sub', 'FAIL train_sub', 'INFO train_sub'))]
    # every line of the old subsets as on the old-only folder
    assert of_old_subsets(result.stdout) == of_old_subsets(old.stdout)
    # 17 lines per old subset and their nesting line
    assert len(of_old_subsets(old.stdout)) == 2 * 17 + 1
    assert [line for line in lines if 'is nested in train_qc' in line] == [
        'PASS train_qc_sub5pct is nested in train_qc_n46 (rows and quotas)',
        'PASS train_qc_n46 is nested in train_qc_sub25pct (rows and quotas)',
        'PASS train_qc_sub25pct is nested in train_qc_n228 (rows and '
        'quotas)']
    for split, total in QC_SPLITS.items():
        fraction = QC_FRACTIONS.get(split)
        if fraction:
            f = Fraction(fraction)
            assert (f'PASS {split}: {total:,} rows = floor(f N + 1/2), f = '
                    f'{f}, N = 625 (screened population)') in lines
        else:
            assert (f'PASS {split}: {total:,} rows = the requested total '
                    '(match_records)') in lines
            assert (f'PASS {split}: matched record {NAME}_precomputed_split_'
                    f'{QC_MATCHED[split]}.pkl.json holds {total:,} rows '
                    '(sha256)') in lines
        for text in (
                'composition table, 10 sections (2 screened out), none held '
                'out; N_parent sums to train N, n to T; screened out: n = 0, '
                'rule excluded; kept: min(m, N) <= n <= N',
                'summary (split, T, N = screened population, N_parent)',
                'decisions file decisions.tsv has the recorded sha256',
                'screened-out sections = the exclude rows of the decisions (2 '
                'sections, 286 parent rows)',
                'population N = 625 = sum of N_parent of kept sections = '
                'summary N = record sampling.N'):
            assert f'PASS {split}: {text}' in lines, text
    assert not [line for line in lines if line.startswith('INFO train_qc')
                and 'lengths lists' not in line]

    # discovery (C36): a record of another format and a subset of another
    # split are not subsets of train
    decoys = tmp_path / 'decoys'
    shutil.copytree(screened['out'], decoys)
    rec = json.loads(_paths(decoys, 'train_qc_sub5pct')['record'].read_text())
    decoy = dict(rec, format='another_format_v1', split='train_decoy')
    (decoys / f'{NAME}_precomputed_split_train_decoy.pkl.json').write_text(
        json.dumps(decoy))
    nested = dict(rec, split='train_qc_sub25pct_sub5pct',
                  parent=dict(rec['parent'], split='train_qc_sub25pct'))
    (decoys / f'{NAME}_precomputed_split_train_qc_sub25pct_sub5pct.pkl.json'
     ).write_text(json.dumps(nested))
    result = _check_subsets(decoys, '--no_heldout_file')
    assert result.returncode == 0, result.stdout[-3000:]
    assert result.stdout.splitlines()[0] == lines[0]

    # INFO lines: an absent matched record; another TERRA commit
    info = tmp_path / 'info'
    shutil.copytree(screened['out'], info)
    for split, change in (
            ('train_qc_n46', {'path': str(tmp_path / 'absent' / 'gone.json')}),
            ('train_qc_n228', {'terra_commit': 'abc1234'})):
        path = _paths(info, split)['record']
        rec = json.loads(path.read_text())
        rec['sampling']['matched_record'].update(change)
        path.write_text(json.dumps(rec))
    result = _check_subsets(info, '--no_heldout_file')
    assert result.returncode == 0, result.stdout[-3000:]
    info_lines = result.stdout.splitlines()
    assert 'INFO train_qc_n46: matched record not found, not checked' in \
        info_lines
    assert (f"INFO train_qc_n228: TERRA commit {rec['terra_commit']} differs "
            "from the matched record's abc1234") in info_lines

    # --corpus_path: one recount line per subset, old ones included
    result = _check_subsets(folder, '--no_heldout_file', '--corpus_path',
                            str(toy['corpus']))
    assert result.returncode == 0, result.stdout[-3000:]
    recount = [line for line in result.stdout.splitlines()
               if 'rows recounted from the corpus cell ids' in line]
    assert recount == [
        f'PASS {s}: rows recounted from the corpus cell ids: n per section = '
        'the table, no row of a screened-out or held-out section'
        for s in ['train_qc_n228', 'train_qc_n46', 'train_qc_sub25pct',
                  'train_qc_sub5pct', 'train_sub25pct', 'train_sub5pct']]
    # ... from one pass: each arrow file opened once, in the corpus's order
    import pyarrow as pa
    checker = _load('check_subsample_split_module', CHECKER)
    opened = []
    real_map = pa.memory_map

    def memory_map(path, *args, **kwargs):
        opened.append(os.path.basename(path))
        return real_map(path, *args, **kwargs)
    monkeypatch.setattr(pa, 'memory_map', memory_map)
    rows = {s: np.sort(screened['result']['fractions'][s]['rows'])
            for s in QC_SPLITS}
    counts, found, n_rows = checker.corpus_batch_counts(str(toy['corpus']),
                                                        rows)
    monkeypatch.undo()
    corpus = datasets.load_from_disk(str(toy['corpus']))
    assert opened == [os.path.basename(f['filename'])
                      for f in corpus.cache_files]
    assert n_rows == len(corpus)
    sections, _ = _parent_sizes(_cell_ids(toy['corpus']))
    for split, total in QC_SPLITS.items():
        assert found[split] == total
        assert [counts[split].get(s, 0) for s in sections] == \
            E3_QUOTAS[total]
    with pytest.raises(SystemExit) as stop:
        monkeypatch.setattr(sys, 'argv', [
            'check', '--tokenizer_folder_path', str(folder), '--name', NAME,
            '--corpus_path', str(tmp_path)])
        checker.main()
    assert stop.value.code == 2

    # planted failures
    def failures(change, *extra):
        copy_folder = tmp_path / f'changed_{len(list(tmp_path.iterdir()))}'
        shutil.copytree(screened['out'], copy_folder)
        change(copy_folder)
        result = _check_subsets(copy_folder, '--no_heldout_file', *extra)
        assert result.returncode == 1, result.stdout[-3000:]
        return [line for line in result.stdout.splitlines()
                if line.startswith('FAIL')]
    # the decisions file edited after the run
    edited = tmp_path / 'edited' / 'decisions.tsv'
    edited.parent.mkdir()
    edited.write_text(_decisions_text().replace('map clean', 'map ok'))
    failed = failures(lambda folder: None, '--decisions', str(edited))
    assert failed == [f'FAIL {s}: decisions file decisions.tsv has the '
                      'recorded sha256' for s in sorted(QC_SPLITS)]

    def excluded_n(folder):
        path = _paths(folder, 'train_qc_sub5pct')['composition']
        lines = path.read_text().split('\n')
        header = lines[1].split('\t')
        i = next(k for k, line in enumerate(lines)
                 if line.startswith('59_batch1\t'))
        row = lines[i].split('\t')
        row[header.index('n')] = '1'
        lines[i] = '\t'.join(row)
        path.write_text('\n'.join(lines))
    failed = failures(excluded_n)
    assert ('FAIL train_qc_sub5pct: composition table, 10 sections (2 '
            'screened out), none held out; N_parent sums to train N, n to T; '
            'screened out: n = 0, rule excluded; kept: min(m, N) <= n <= N'
            ) in failed
    assert 'FAIL train_qc_sub5pct: quotas_sha256 of the record, recomputed ' \
        'from the table' in failed

    def total_edited(folder):
        path = _paths(folder, 'train_qc_n46')['record']
        rec = json.loads(path.read_text())
        rec['sampling']['total'] = 47
        path.write_text(json.dumps(rec))
    assert failures(total_edited) == [
        'FAIL train_qc_n46: 46 rows = the requested total (match_records)']

    cell_ids = _cell_ids(toy['corpus'])
    screened_row = next(i for i, c in enumerate(cell_ids)
                        if _batch_id(c) == '1007_batch2')

    def swapped(folder):
        path = _paths(folder, 'train_qc_sub5pct')['split']
        split = pickle.loads(path.read_bytes())
        split['indices'] = sorted(split['indices'][1:] + [screened_row])
        path.write_bytes(pickle.dumps(split))
    failed = failures(swapped)
    for text in ('rows_sha256 of the record',
                 'the subset record names this split file (sha256, size, '
                 'rows)'):
        assert f'FAIL train_qc_sub5pct: {text}' in failed
    assert 'FAIL train_qc_sub5pct is nested in train_qc_n46 (rows and ' \
        'quotas)' in failed
    assert not [line for line in failed if 'recounted' in line]
    failed = failures(swapped, '--corpus_path', str(toy['corpus']))
    assert ('FAIL train_qc_sub5pct: rows recounted from the corpus cell ids: '
            'n per section = the table, no row of a screened-out or held-out '
            'section') in failed
    assert not [line for line in failed if 'recounted' in line
                and 'train_qc_sub5pct' not in line]


def _checker_lines(source, tmp_path, change, *extra):
    """The checker (--no_heldout_file) on a copy of `source` changed by
    change(folder): its result, its FAIL lines and all its lines."""
    folder = tmp_path / f'changed_{len(list(tmp_path.iterdir()))}'
    shutil.copytree(source, folder)
    change(folder)
    result = _check_subsets(folder, '--no_heldout_file', *extra)
    lines = result.stdout.splitlines()
    return result, [ln for ln in lines if ln.startswith('FAIL')], lines


def _shift_n_parent(folder, split, shift):
    """Shift N_parent of sections in the composition table of `split`
    (section -> shift) and keep every other file of the job consistent with
    the table: the record (quotas_sha256, sampling.N, screen.n_rows_kept /
    n_rows_excluded, the cells of screen.excluded_sections) and the summary
    N. Only the decisions' cells still give the true section sizes."""
    comp = _paths(folder, split)['composition']
    lines = comp.read_text(encoding='utf-8').split('\n')
    header = lines[1].split('\t')
    i_s, i_n, i_q, i_d = (header.index(c) for c in
                          ('section', 'N_parent', 'n', 'decision'))
    for k in range(2, len(lines)):
        f = lines[k].split('\t')
        if lines[k] and f[i_s] in shift:
            f[i_n] = str(int(f[i_n]) + shift[f[i_s]])
            lines[k] = '\t'.join(f)
    comp.write_text('\n'.join(lines), encoding='utf-8')
    rows = [line.split('\t') for line in lines[2:] if line]
    keep = sum(int(r[i_n]) for r in rows if r[i_d] == 'keep')
    out = sum(int(r[i_n]) for r in rows if r[i_d] == 'exclude')
    rec_path = _paths(folder, split)['record']
    rec = json.loads(rec_path.read_text())
    rec['sampling']['quotas_sha256'] = hashlib.sha256(''.join(
        f'{r[i_s]}\t{r[i_n]}\t{r[i_q]}\n' for r in rows).encode()).hexdigest()
    rec['sampling']['N'] = keep
    rec['screen']['n_rows_kept'], rec['screen']['n_rows_excluded'] = keep, out
    for e in rec['screen']['excluded_sections']:
        e['cells'] = next(int(r[i_n]) for r in rows if r[i_s] == e['section'])
    rec_path.write_text(json.dumps(rec, indent=2) + '\n')
    summary_path = _paths(folder, split)['summary']
    summary = json.loads(summary_path.read_text())
    summary['N'] = keep
    summary_path.write_text(json.dumps(summary, indent=2) + '\n')


def test_checker_compares_n_parent_with_the_decisions(toy, screened,
                                                      tmp_path):
    """Fix round L10 (sampler-checker-1): N_parent of every keep and exclude
    row must be the cells of the decisions file, the screen's own count, so
    that the screened N does not rest on the job's tables alone; mismatches
    that the record lists (--allow_cell_count_mismatch) are exempt only if
    they name both counts, and an INFO line lists them."""
    line = ('N_parent of every keep and exclude row = its cells in the '
            'decisions (recorded mismatches: {})')
    result = _check_subsets(screened['out'], '--no_heldout_file')
    assert result.returncode == 0, result.stdout[-3000:]
    lines = result.stdout.splitlines()
    for split in QC_SPLITS:
        assert f'PASS {split}: {line.format(0)}' in lines
    assert sum(line.format(0) in ln for ln in lines) == len(QC_SPLITS)
    # 3 parent rows moved from a kept to a screened-out section, every file
    # of the job made consistent with the table: T = floor(622 / 4 + 1/2)
    # is still 156, and only the decisions' cells (157 / 284) disagree
    result, failed, lines = _checker_lines(
        screened['out'], tmp_path, lambda folder: _shift_n_parent(
            folder, 'train_qc_sub25pct', {'23_batch0': -3,
                                          '1007_batch2': +3}))
    assert result.returncode == 1, result.stdout[-3000:]
    assert failed == [
        f'FAIL train_qc_sub25pct: {line.format(0)}; differ: 23_batch0 '
        '(cells 157, N_parent 154), 1007_batch2 (cells 284, N_parent 287)']
    assert ('PASS train_qc_sub25pct: 156 rows = floor(f N + 1/2), f = 1/4, '
            'N = 622 (screened population)') in lines
    assert ('PASS train_qc_sub25pct: population N = 622 = sum of N_parent '
            'of kept sections = summary N = record sampling.N') in lines
    # a totals subset (no T to anchor N at all): 40 rows moved
    result, failed, _ = _checker_lines(
        screened['out'], tmp_path, lambda folder: _shift_n_parent(
            folder, 'train_qc_n46', {'23_batch0': -40, '1007_batch2': +40}))
    assert failed == [
        f'FAIL train_qc_n46: {line.format(0)}; differ: 23_batch0 (cells 157, '
        'N_parent 117), 1007_batch2 (cells 284, N_parent 324)']
    # a run with --allow_cell_count_mismatch: the mismatch it records is
    # exempt and listed in an INFO line
    folder = tmp_path / 'allowed'
    folder.mkdir()
    for p in toy['tok'].iterdir():
        shutil.copy(p, folder / p.name)
    mismatch = _write_decisions(tmp_path / 'mismatch' / 'decisions.tsv',
                                _changed(DECISIONS, '78_batch3', cells=131))
    _run(toy, folder, '--exclude_sections', str(mismatch),
         '--allow_cell_count_mismatch', fractions=['0.25'], layouts=['3x8'])
    result = _check_subsets(folder, '--no_heldout_file')
    assert result.returncode == 0, result.stdout[-3000:]
    lines = result.stdout.splitlines()
    assert f'PASS train_qc_sub25pct: {line.format(1)}' in lines
    assert ('INFO train_qc_sub25pct: cell count mismatches recorded by the '
            'job (--allow_cell_count_mismatch; the cells of the decisions '
            'against N_parent): 78_batch3 (cells 131, N_parent 130)') in lines

    def screen_edit(edit):
        def change(copy_folder):
            path = _paths(copy_folder, 'train_qc_sub25pct')['record']
            rec = json.loads(path.read_text())
            edit(rec['screen'])
            path.write_text(json.dumps(rec, indent=2) + '\n')
        return change
    # ... not recorded; recorded with other cells; recorded although the
    # job was not allowed to go on
    for edit, detail in (
            (lambda screen: screen.update(cell_count_mismatches=[]),
             f'{line.format(0)}; differ: 78_batch3 (cells 131, N_parent '
             '130)'),
            (lambda screen: screen['cell_count_mismatches'][0].update(
                cells=132),
             f'{line.format(0)}; differ: 78_batch3 (cells 131, N_parent '
             '130); recorded mismatches that do not name the cells and '
             'N_parent of a differing section: 78_batch3'),
            (lambda screen: screen.update(allow_cell_count_mismatch=False),
             f'{line.format(1)}; mismatches recorded without '
             'allow_cell_count_mismatch')):
        result, failed, _ = _checker_lines(folder, tmp_path,
                                           screen_edit(edit))
        assert failed == [f'FAIL train_qc_sub25pct: {detail}'], failed
    # a recorded mismatch for a section whose counts agree
    _, failed, _ = _checker_lines(screened['out'], tmp_path, screen_edit(
        lambda screen: screen.update(
            cell_count_mismatches=[{'section': '23_batch0', 'cells': 157,
                                    'parent_rows': 157}],
            allow_cell_count_mismatch=True)))
    assert failed == [
        f'FAIL train_qc_sub25pct: {line.format(0)}; recorded mismatches that '
        'do not name the cells and N_parent of a differing section: '
        '23_batch0']
    # a decisions file without the cells column, its sha256 recorded for
    # every screened subset: only the new line fails, once per subset
    no_cells = _write_decisions(
        tmp_path / 'no_cells' / 'decisions.tsv',
        [tuple(v for c, v in zip(DECISION_HEADER, row) if c != 'cells')
         for row in DECISIONS],
        header=tuple(c for c in DECISION_HEADER if c != 'cells'))
    digest = hashlib.sha256(no_cells.read_bytes()).hexdigest()

    def new_sha(copy_folder):
        for split in QC_SPLITS:
            for key in ('record', 'summary'):
                path = _paths(copy_folder, split)[key]
                data = json.loads(path.read_text())
                data['screen']['decisions_sha256'] = digest
                path.write_text(json.dumps(data))
    _, failed, _ = _checker_lines(screened['out'], tmp_path, new_sha,
                                  '--decisions', str(no_cells))
    assert failed == [
        f'FAIL {s}: {line.format(0)}; the decisions file has no cells column, '
        'or a row without a cells field' for s in sorted(QC_SPLITS)], failed
    # no decisions file at all
    _, failed, _ = _checker_lines(screened['out'], tmp_path, lambda _: None,
                                  '--decisions', str(tmp_path / 'absent.tsv'))
    assert [ln for ln in failed if line.format(0) in ln] == [
        f'FAIL {s}: {line.format(0)}; no decisions file'
        for s in sorted(QC_SPLITS)], failed


def test_recorded_mismatch_must_name_the_n_parent(toy, tmp_path):
    """Review rv-mut-9 (N59; L10): a mismatch recorded by
    --allow_cell_count_mismatch is exempt only if it names the N_parent of
    the table too; the record's parent_rows edited from 130 to 129 is a FAIL
    line like an edited cells field (the verifier's test, renamed from
    test_rvkill_l10_recorded_mismatch_must_name_n_parent)."""
    line = ('N_parent of every keep and exclude row = its cells in the '
            'decisions (recorded mismatches: {})')
    folder = tmp_path / 'allowed'
    folder.mkdir()
    for p in toy['tok'].iterdir():
        shutil.copy(p, folder / p.name)
    mismatch = _write_decisions(tmp_path / 'mismatch' / 'decisions.tsv',
                                _changed(DECISIONS, '78_batch3', cells=131))
    _run(toy, folder, '--exclude_sections', str(mismatch),
         '--allow_cell_count_mismatch', fractions=['0.25'], layouts=['3x8'])
    result = _check_subsets(folder, '--no_heldout_file')
    assert result.returncode == 0, result.stdout[-3000:]

    def change(copy_folder):
        path = _paths(copy_folder, 'train_qc_sub25pct')['record']
        rec = json.loads(path.read_text())
        assert rec['screen']['cell_count_mismatches'][0]['parent_rows'] == 130
        rec['screen']['cell_count_mismatches'][0].update(parent_rows=129)
        path.write_text(json.dumps(rec, indent=2) + '\n')
    result, failed, _ = _checker_lines(folder, tmp_path, change)
    assert failed == [
        f'FAIL train_qc_sub25pct: {line.format(0)}; differ: 78_batch3 '
        '(cells 131, N_parent 130); recorded mismatches that do not name '
        'the cells and N_parent of a differing section: 78_batch3'], failed


def test_checker_reports_unreadable_records(written, tmp_path):
    """Fix round L11 (sampler-checker-2): a subset record that cannot be
    read while the checker finds the subsets is one FAIL line (no
    traceback), every other subset is still checked, and the check exits 1;
    so it does when that record is the only one."""
    good = _check_subsets(written['out'], '--no_heldout_file')
    assert good.returncode == 0, good.stdout[-3000:]
    good_lines = good.stdout.splitlines()

    def checked(name, text):
        folder = tmp_path / f'unreadable_{len(list(tmp_path.iterdir()))}'
        shutil.copytree(written['out'], folder)
        (folder / f'{NAME}_precomputed_split_{name}.pkl.json').write_text(
            text)
        result = _check_subsets(folder, '--no_heldout_file')
        assert 'Traceback' not in result.stderr, result.stderr[-3000:]
        lines = result.stdout.splitlines()
        assert lines[0] == good_lines[0]
        assert [ln for ln in lines if ln.startswith(('PASS', 'INFO'))] == [
            ln for ln in good_lines if ln.startswith(('PASS', 'INFO'))]
        return result, [ln for ln in lines if ln.startswith('FAIL')]
    # records of subsets by name (the old rule) and of the job's format
    for name, text, error in (
            ('train_sub99pct', '{"format": "terra_subsample_split_v1", '
             '"split": "', 'JSONDecodeError: Unterminated string starting '
             'at: line 1 column 49 (char 48)'),
            ('train_sub99pct', '', 'JSONDecodeError: Expecting value: line '
             '1 column 1 (char 0)'),
            ('train_sub99pct', '[]', 'not a JSON object but a list'),
            ('train_sub99pct', '{"parent": "train"}',
             'its parent is not a JSON object'),
            ('train_qc99', '{"format": "terra_subsample_split_v1", '
             '"parent": ["train"]}', 'its parent is not a JSON object'),
            ('train_qc99', '{"split": ', 'JSONDecodeError: Expecting value: '
             'line 1 column 11 (char 10)')):
        result, failed = checked(name, text)
        assert result.returncode == 1
        assert failed == [f'FAIL {NAME}_precomputed_split_{name}.pkl.json: '
                          f'a record that cannot be read ({error})'], failed
        assert result.stdout.splitlines()[-1].startswith('RESULT: FAIL (1)')
    # a readable record of another kind under the new rule is no subset
    for text in ('[]', '{"format": "another_format_v1", "parent": 5}'):
        result, failed = checked('train_qc99', text)
        assert result.returncode == 0 and not failed, result.stdout[-3000:]
    # the only record of the folder cannot be read: FAIL, not "no subset"
    folder = tmp_path / 'only_unreadable'
    shutil.copytree(written['out'], folder)
    for split in ('train_sub5pct', 'train_sub25pct'):
        _paths(folder, split)['record'].unlink()
    bad = folder / f'{NAME}_precomputed_split_train_sub99pct.pkl.json'
    bad.write_text('{')
    result = _check_subsets(folder, '--no_heldout_file')
    assert result.returncode == 1, result.stdout[-3000:] + result.stderr
    assert 'Traceback' not in result.stderr, result.stderr[-3000:]
    lines = result.stdout.splitlines()
    fail = (f'{bad.name}: a record that cannot be read (JSONDecodeError: '
            'Expecting property name enclosed in double quotes: line 1 '
            'column 2 (char 1))')
    assert lines[:2] == ['subsets: []', f'FAIL {fail}']
    assert lines[-1] == f'RESULT: FAIL (1): {fail}'
    # no subset record at all: still a bad argument (exit 2)
    bad.unlink()
    result = _check_subsets(folder, '--no_heldout_file')
    assert result.returncode == 2
    assert result.stdout.startswith('ERROR: no subset of ')


def test_checker_fails_rows_of_a_screened_out_section(toy, screened,
                                                      tmp_path):
    """Mutation review tm-16 (C06, C11, C12): one row of a kept section of
    train_qc_sub5pct replaced by a row of the screened-out 59_batch1, and
    the composition table changed to match (59_batch1 n = 1, the kept
    section n - 1). T, the per-section recount and min(m, N) <= n still
    hold, so the composition line fails only through 'screened out: n = 0'
    and the recount only through 'no row of a screened-out section'."""
    cell_ids = _cell_ids(toy['corpus'])

    def plant(folder):
        paths = _paths(folder, 'train_qc_sub5pct')
        lines = paths['composition'].read_text().split('\n')
        header = lines[1].split('\t')
        col_n, col_d = header.index('n'), header.index('decision')
        k = next(j for j, line in enumerate(lines[2:], 2)
                 if line and line.split('\t')[col_d] == 'keep'
                 and int(line.split('\t')[col_n]) >= 2)
        i = next(j for j, line in enumerate(lines)
                 if line.startswith('59_batch1\t'))
        for j, delta in ((k, -1), (i, 1)):
            row = lines[j].split('\t')
            row[col_n] = str(int(row[col_n]) + delta)
            lines[j] = '\t'.join(row)
        paths['composition'].write_text('\n'.join(lines))
        kept = lines[k].split('\t')[0]
        split = pickle.loads(paths['split'].read_bytes())
        drop = next(r for r in split['indices']
                    if _batch_id(cell_ids[r]) == kept)
        add = next(r for r, c in enumerate(cell_ids)
                   if _batch_id(c) == '59_batch1')
        split['indices'] = sorted([r for r in split['indices'] if r != drop]
                                  + [add])
        paths['split'].write_bytes(pickle.dumps(split))
    result, failed, _ = _checker_lines(screened['out'], tmp_path, plant,
                                       '--corpus_path', str(toy['corpus']))
    assert result.returncode == 1, result.stdout[-3000:]
    assert ('FAIL train_qc_sub5pct: composition table, 10 sections (2 '
            'screened out), none held out; N_parent sums to train N, n to T; '
            'screened out: n = 0, rule excluded; kept: min(m, N) <= n <= N'
            ) in failed, failed
    assert ('FAIL train_qc_sub5pct: rows recounted from the corpus cell ids: '
            'n per section = the table, no row of a screened-out or held-out '
            'section') in failed, failed


def test_check_screen_cross_checks(screened, tmp_path):
    """Mutation review tm-21 (C10, C08, C05): one changed copy per
    cross-check of check_screen; each fails through the clause the mutant
    drops."""
    screened_line = ('FAIL train_qc_sub5pct: screened-out sections = the '
                     'exclude rows of the decisions (2 sections, 286 parent '
                     'rows)')

    def record_edit(edit):
        def change(folder):
            path = _paths(folder, 'train_qc_sub5pct')['record']
            rec = json.loads(path.read_text())
            edit(rec)
            path.write_text(json.dumps(rec))
        return change
    # C10: the record's excluded list in another order (same set, same
    # cells, same sha256 of the table's list)
    _, failed, _ = _checker_lines(screened['out'], tmp_path, record_edit(
        lambda rec: rec['screen'].update(
            excluded_sections=rec['screen']['excluded_sections'][::-1])))
    assert screened_line in failed, failed
    # C08: the record's n_rows_kept off by one
    _, failed, _ = _checker_lines(screened['out'], tmp_path, record_edit(
        lambda rec: rec['screen'].update(
            n_rows_kept=rec['screen']['n_rows_kept'] + 1)))
    assert ('FAIL train_qc_sub5pct: population N = 625 = sum of N_parent of '
            'kept sections = summary N = record sampling.N') in failed, failed
    # C05: a decisions file with a third exclude row (a held-out section),
    # its sha256 recorded in the record and the summary of train_qc_sub5pct
    edited = tmp_path / 'c05' / 'decisions.tsv'
    _write_decisions(edited, _changed(DECISIONS, '49_batch0',
                                      decision='exclude'))
    digest = hashlib.sha256(edited.read_bytes()).hexdigest()

    def new_sha(folder):
        paths = _paths(folder, 'train_qc_sub5pct')
        for key in ('record', 'summary'):
            data = json.loads(paths[key].read_text())
            data['screen']['decisions_sha256'] = digest
            paths[key].write_text(json.dumps(data))
    _, failed, lines = _checker_lines(screened['out'], tmp_path, new_sha,
                                      '--decisions', str(edited))
    assert ('PASS train_qc_sub5pct: decisions file decisions.tsv has the '
            'recorded sha256') in lines
    assert screened_line in failed, failed
    # (L10: the exclude row of a section outside the table is reported, and
    # does not stop the other lines)
    assert ('FAIL train_qc_sub5pct: N_parent of every keep and exclude row '
            '= its cells in the decisions (recorded mismatches: 0); differ: '
            '49_batch0 (cells 60, N_parent none)') in failed, failed


# ------------------------------------------------------- 10. faults

def test_decisions_changed_while_the_job_runs(toy, tmp_path, monkeypatch):
    """The decisions file changed between the start and the first subset
    record: a Failure, and that subset has no record (incomplete)."""
    decisions = _write_decisions(tmp_path / 'decisions.tsv')
    out = tmp_path / 'out'
    out.mkdir()
    real = sts._write_json
    changed = []

    def write_json(path, obj):
        # the summary of the first subset is written just before its record
        if not changed and str(path).endswith('_summary.json'):
            with open(decisions, 'a') as fh:
                fh.write('\n')
            changed.append(path)
        return real(path, obj)
    monkeypatch.setattr(sts, '_write_json', write_json)
    with pytest.raises(sts.Failure, match='train_qc_sub5pct is left without '
                       'its record'):
        _run(toy, out, '--exclude_sections', str(decisions), layouts=['3x8'])
    assert changed
    paths = _paths(out, 'train_qc_sub5pct', layouts=['3x8'])
    assert paths['split'].is_file() and not paths['record'].exists()
    assert not _paths(out, 'train_qc_sub25pct', layouts=['3x8'])[
        'record'].exists()


# --------------------------------------------------------- 11. the LSF

def test_lsf_passes_the_screening_settings(tmp_path):
    """The job script's command line (C38): unchanged without settings, then
    with FRACTIONS="" and TOTALS, and with the screening settings (a fake
    python that logs its arguments, a no-op activate)."""
    lsf = DATA_PREPARATION / 'subsample_train_split.lsf'
    subprocess.run(['bash', '-n', str(lsf)], check=True)
    venv = tmp_path / 'venv'
    (venv / 'bin').mkdir(parents=True)
    (venv / 'bin' / 'activate').write_text('')
    fake = tmp_path / 'fakebin'
    fake.mkdir()
    log = tmp_path / 'argv.log'
    python = fake / 'python'
    python.write_text(
        '#!/bin/sh\n'
        f'for a in "$@"; do printf \'%s\\t\' "$a"; done >> "{log}"\n'
        f'printf \'\\n\' >> "{log}"\n'
        'if [ "$1" = "-c" ]; then echo /x/terra/__init__.py; fi\n')
    python.chmod(0o755)

    def command(**settings):
        env = {'PATH': os.pathsep.join([str(fake), '/usr/bin', '/bin']),
               'HOME': str(tmp_path), 'VENV': str(venv), 'CORPUS': '/c',
               'TOK': '/t', 'OUT': '/o', **settings}
        subprocess.run(['bash', str(lsf)], cwd=str(DATA_PREPARATION),
                       env=env, check=True, capture_output=True, text=True,
                       timeout=60)
        return log.read_text().splitlines()[-1].split('\t')[:-1]
    base = ['subsample_train_split.py', '--tokenized_data_folder_path', '/c',
            '--tokenizer_folder_path', '/t', '--output_folder_path', '/o',
            '--fractions', '0.01', '0.1', '--layouts', '16x512', '16x256',
            '10x512', '10x256', '6x256', '--workers', '32', '--seed', '0',
            '--min_per_section', '1']
    assert command() == base
    no_fractions = base[:7] + base[10:]
    assert command(FRACTIONS='', TOTALS='46 228') == no_fractions + [
        '--totals', '46', '228']
    assert command(EXCLUDE_SECTIONS='/d.tsv',
                   MATCH_RECORDS='/r1.json /r2.json',
                   ALLOW_CELL_COUNT_MISMATCH='1') == base + [
        '--exclude_sections', '/d.tsv', '--match_records', '/r1.json',
        '/r2.json', '--allow_cell_count_mismatch']
    assert command(POPULATION_TAG='qc2', FRACTIONS='0.2') == (
        base[:7] + ['--fractions', '0.2'] + base[10:]
        + ['--population_tag', 'qc2'])
    # every option it passes exists
    options = set(vars(sts.parse_args(['--tokenized_data_folder_path', 'x',
                                       '--tokenizer_folder_path', 'y'])))
    import re
    code = '\n'.join(line for line in lsf.read_text().splitlines()
                     if not line.lstrip().startswith('#'))
    passed = set(re.findall(r'--([a-z_]+)', code))
    assert passed >= {'exclude_sections', 'population_tag', 'totals',
                      'match_records', 'allow_cell_count_mismatch'}
    assert passed <= options, passed - options


# ---------------------------------- 12. the screen and the sampler joined

def _write_h5ad(path, cell_ids, counts, gene_ids, symbols, xy, uns):
    """A minimal silver .h5ad written with h5py (anndata's encoding): X a
    canonical int64 CSR matrix with int32 indices, obs and var as groups of
    1-d string datasets (obs: cell_id; var: ensembl_id, index = symbols),
    obsm/spatial float32 (n, 2) and string scalars in uns. `counts` is one
    (columns, values) pair per cell."""
    import h5py
    text = h5py.string_dtype('utf-8')

    def encode(node, kind, version):
        node.attrs['encoding-type'] = kind
        node.attrs['encoding-version'] = version
    indptr = np.zeros(len(cell_ids) + 1, dtype=np.int64)
    indices, data = [], []
    for i, (cols, vals) in enumerate(counts):
        order = np.argsort(cols)
        indices.append(np.asarray(cols)[order])
        data.append(np.asarray(vals)[order])
        indptr[i + 1] = indptr[i] + len(cols)
    with h5py.File(path, 'w') as f:
        encode(f, 'anndata', '0.1.0')
        X = f.create_group('X')
        encode(X, 'csr_matrix', '0.1.0')
        X.attrs['shape'] = np.array([len(cell_ids), len(gene_ids)],
                                    dtype=np.int64)
        X.create_dataset('data', data=np.concatenate(data).astype(np.int64))
        X.create_dataset('indices',
                         data=np.concatenate(indices).astype(np.int32))
        X.create_dataset('indptr', data=indptr.astype(np.int32))
        for name, index, column, values in (
                ('obs', cell_ids, 'cell_id', cell_ids),
                ('var', symbols, 'ensembl_id', gene_ids)):
            frame = f.create_group(name)
            encode(frame, 'dataframe', '0.2.0')
            frame.attrs['_index'] = '_index'
            frame.attrs.create('column-order', np.array([column],
                                                        dtype=object),
                               dtype=text)
            for key, strings in (('_index', index), (column, values)):
                d = frame.create_dataset(key, data=np.array(strings,
                                                            dtype=object),
                                         dtype=text)
                encode(d, 'string-array', '0.2.0')
        for name in ('obsm', 'uns', 'layers', 'obsp', 'varm', 'varp'):
            encode(f.create_group(name), 'dict', '0.1.0')
        d = f['obsm'].create_dataset('spatial',
                                     data=np.asarray(xy, dtype=np.float32))
        encode(d, 'array', '0.2.0')
        for key, value in uns.items():
            d = f['uns'].create_dataset(key, data=value, dtype=text)
            encode(d, 'string', '0.2.0')


@pytest.mark.skipif(not SCREEN.is_file(),
                    reason='screen_corpus_sections.py is not in this branch')
def test_screen_decisions_drive_the_sampler(toy, written, tmp_path):
    """screen_corpus_sections.py measure and decide on silver files of the
    toy's sections and cells, then the sampler on the decisions.tsv it
    writes: E.3's quotas. The first decide pass excludes 59_batch1 (one of
    its 2 cells has no coordinates) and writes no decisions.tsv; with the
    overrides (exclude 1007_batch2, keep every review row) the composition
    guard holds it back until its six groups are signed off."""
    pytest.importorskip('h5py')
    import zlib
    root = tmp_path / 'silver'
    counts_of = collections.Counter()
    for section, n_cells in ROW_RUNS:
        counts_of[section] += n_cells
    gene_ids = [f'ENSG{g + 1:011d}' for g in range(100)]
    symbols = [f'GENE{g + 1}' for g in range(100)]
    folders = {}
    audit = [('section', 'folder', 'root', 'path', 'split', 'verdict',
              'cells')]
    split_of = {s: 'validation' for s in VAL}
    split_of.update({s: 'test' for s in TEST})
    for section in sorted(counts_of, key=sts.natural_key):
        dataset_id, batch = section.split('_')
        folder = f'xfx{dataset_id}'
        folders.setdefault(folder, []).append(section)
        (root / folder).mkdir(parents=True, exist_ok=True)
        n = counts_of[section]
        counts, xy = [], []
        for i in range(n):
            rng = np.random.default_rng([zlib.crc32(section.encode()), i])
            cols = rng.choice(100, 60, replace=False)
            vals = np.full(60, 3, dtype=np.int64)
            vals[rng.choice(60, 20, replace=False)] = 4     # 200 per cell
            counts.append((cols, vals))
            xy.append((100.0 + 10 * (i % 20), 100.0 + 10 * (i // 20)))
        if section == '59_batch1':
            xy[0] = (np.nan, np.nan)
        path = root / folder / f'{section}.h5ad'
        _write_h5ad(path, [f'{section}_{i}' for i in range(n)], counts,
                    gene_ids, symbols, xy,
                    {'dataset_id': dataset_id, 'batch': batch,
                     'assay': 'xenium', 'tissue': 'skin', 'species': 'human',
                     'condition': 'healthy'})
        nonfinite = 1 if section == '59_batch1' else 0
        audit.append((section, folder, str(root), str(path),
                      split_of.get(section, 'train'), 'clean',
                      str(n - nonfinite)))
    names = tmp_path / 'names.txt'
    names.write_text(''.join(f'{f}\n' for f in folders))
    heldout = tmp_path / 'heldout.py'
    heldout.write_text(f'VAL_BATCH_IDS = {VAL!r}\nTEST_BATCH_IDS = {TEST!r}\n')
    token_dict = tmp_path / 'token_dictionary.pkl'
    token_dict.write_bytes(pickle.dumps(TOKEN_DICT))
    audit_tsv = tmp_path / 'audit.tsv'
    audit_tsv.write_text(''.join('\t'.join(row) + '\n' for row in audit))
    screen_dir = tmp_path / 'screen'

    def screen(*argv):
        result = subprocess.run([sys.executable, '-B', str(SCREEN), *argv],
                                capture_output=True, text=True, timeout=900)
        assert result.returncode == 0, (result.stdout[-3000:]
                                        + result.stderr[-3000:])
        return result
    screen('measure', '--out_dir', str(screen_dir), '--token_dict',
           str(token_dict), '--dataset_names', str(names), '--silver_roots',
           str(root), '--heldout', str(heldout))
    composition = _paths(written['out'], 'train_sub5pct')['composition']
    decide = ['decide', '--screen_dir', str(screen_dir), '--overlay_tsv',
              str(audit_tsv), '--corpus_sections', str(composition),
              '--no_plots']
    prefix = screen_dir / 'decide' / 'corpus_screen'
    final = Path(f'{prefix}_decisions.tsv')
    proposed = Path(f'{prefix}_decisions_proposed.tsv')

    def rows_of(path):
        lines = path.read_text().split('\n')
        assert lines[0].split('\t') == list(DECISION_HEADER)
        return {line.split('\t')[0]: line.split('\t')
                for line in lines[1:] if line}
    screen(*decide)
    assert not final.exists()
    rows = rows_of(proposed)
    assert rows['59_batch1'][4:] == ['exclude', 'coordinates_nonfinite:0.5',
                                     'rule']
    assert {s for s, r in rows.items() if r[4] == 'held_out'} == set(
        VAL + TEST)
    # (1007_batch2 gets its own exclude row: one row per section)
    review = [s for s, r in rows.items() if r[4] == 'review'
              and s != '1007_batch2']
    overrides = tmp_path / 'overrides.tsv'
    overrides.write_text(
        'section\tdecision\treason\n'
        '1007_batch2\texclude\ttoy: screened out as in the worked example\n'
        + ''.join(f'{s}\tkeep\ttoy: reviewed, kept\n' for s in review))
    result = screen(*decide, '--overrides', str(overrides), '--overwrite')
    assert not final.exists()
    assert 'DECISIONS NOT WRITTEN:' in result.stdout
    # the guard triggers exactly these groups (A.4.9: 286 / 911 = 31 % of
    # the xenium / skin / healthy cells, all of dataset 59, 69 % of 1007,
    # 31 % of every gene's coverage); the report prints their tokens
    sign_off = ['assay=xenium', 'tissue=skin', 'condition=healthy',
                'dataset=59', 'dataset=1007', 'gene=coverage']
    summary = json.loads(Path(f'{prefix}_summary.json').read_text())
    assert sorted(summary['guard']['triggered']) == sorted(sign_off)
    assert summary['decisions_written'] is False
    assert [r for r in summary['not_written_because']
            if 'guard' in r] and len(summary['not_written_because']) == 1
    report = Path(f'{prefix}_report.txt').read_text()
    assert all(token in report for token in sign_off), report[-3000:]
    screen(*decide, '--overrides', str(overrides), '--overwrite',
           '--guard_sign_off', *sign_off)
    assert final.is_file()
    assert json.loads(Path(f'{prefix}_summary.json').read_text())[
        'decisions_written'] is True
    rows = rows_of(final)
    assert {s for s, r in rows.items() if r[4] == 'exclude'} == set(
        SCREENED_OUT)
    assert rows['1007_batch2'][4:] == [
        'exclude', 'toy: screened out as in the worked example', 'manual']
    assert not [s for s, r in rows.items() if r[4] == 'review']
    # the sampler reads it: E.3's quotas
    out = tmp_path / 'sampled'
    out.mkdir()
    result = _run(toy, out, '--exclude_sections', str(final),
                  '--match_records', *[str(_paths(written['out'], s)['record'])
                                       for s in ('train_sub5pct',
                                                 'train_sub25pct')],
                  layouts=['3x8'])
    for split, total in QC_SPLITS.items():
        assert _quotas_of(out, split, result['sections']) == E3_QUOTAS[total]
