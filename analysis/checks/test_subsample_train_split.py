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
           TERRA_REF, so give this file by its absolute path ($PWD below).
           From an export of the branch under review (so that the checkout
           stays on its branch):
    cd /nfs/team361/sb75/terra && git fetch origin && cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && R=/nfs/team361/sb75/retok_checks/review_corpus_subsample/repro_$(git rev-parse --short=8 origin/review/corpus-subsample) && if [ ! -d "$R/analysis" ]; then mkdir -p "$R" && git archive origin/review/corpus-subsample analysis/checks analysis/model_training analysis/data_preparation analysis/inference utils | tar -x -C "$R" && git rev-parse origin/review/corpus-subsample > "$R/REPRO_COMMIT"; fi && cd "$R/analysis/checks" && mkdir -p ../../logs/checks/run_terra_tests && PYTEST_ARGS="-q -p no:cacheprovider $PWD/test_subsample_train_split.py" bsub < run_terra_tests.lsf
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
