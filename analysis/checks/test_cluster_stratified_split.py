"""
Tests of analysis/data_preparation/cluster_stratified_split.py (a subset of
the training split with the per-section counts of a baseline subset, spread
over expression clusters with weights N_c ** alpha) and of
analysis/data_preparation/checks/check_cluster_split.py, on the toy compact
corpus of test_subsample_train_split.py (its build_corpus: 3 arrow files, 10
training sections of 1 to 284 cells, held-out batch ids that are prefixes of
training ones, the parent's lengths lists of save_layout_n_nonzero_tokens.py)
with baselines made by subsample_train_split.py (5 % and 25 %) and cluster
labels written directly in the clustering job's format (manifest.json,
sections/<section>.npz + .json), without clustering.

- The allocation: equal to an independent seat-by-seat brute force (exact
  Fractions) for random sections, quotas, low-quality flags, alpha and
  max_boost (caps binding and dropped); its properties (one cluster, alpha 1
  and 0, the low-quality share, the boost of rare and common clusters); the
  names, settings, refused values and the pinned tie keys.
- The job: the files, their records and TERRA reading them (prepare_dataset
  in train mode, check_n_nonzero_tokens, make_test_run_configs.py); the total
  and the per-section counts are the baseline's (by independent parsing of
  the cell ids), no held-out row; within a cluster the cells with the
  smallest keys; a section of one cluster keeps exactly the baseline's rows
  and every cluster is nested with the baseline (coupling); rare clusters
  gain and big ones lose share; low-quality clusters keep their
  proportional share; caps bind (max_boost 1.5) and are dropped when they
  cannot hold the quota (max_boost 0.5); alpha 0 with seed 1 (ties at the
  last seat decided by the seeded tie order, other keys than the baseline's:
  not coupled); byte-identical outputs with 1 and 2 worker processes;
  --overwrite, the overwrite guard (before the corpus is read) and --dry_run
  (no file written or changed in the output, tokenizer or labels folder);
  refusals (labels missing a section, a cell-id set that is not the
  section's, sha256 mismatches, json medians that are not the npz's, no
  manifest, a baseline with rows outside the parent, a baseline record of
  another file, a coupling the baseline's record promises but its rows
  break, labels given to other rows than their cells); the job script (a
  dry run through bash); check_cluster_split.py on the outputs (alpha 0.5,
  alpha 0 with ties, binding and dropped caps, the 5 % baseline) and on
  tampered copies (a clusters table, a cap, a lengths list, labels
  re-clustered after the split, the cell sets of the records) and on the
  outputs of a job with a regression (labels given to other rows, json
  medians taken unchecked).

  local:   PYTHONPATH=<terra>/src python -m pytest analysis/checks/test_cluster_stratified_split.py -q
  farm22:  analysis/checks/run_terra_tests.lsf with PYTEST_ARGS="-q -p no:cacheprovider $PWD/test_cluster_stratified_split.py"
           (as test_subsample_train_split.py)
"""

import array
import ast
import decimal
import hashlib
import heapq
import importlib.util
import json
import logging
import pickle
import random
import re
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

datasets = pytest.importorskip('datasets')
terra = pytest.importorskip('terra')

from terra.datasets import prepare_dataset  # noqa: E402
from terra.datasets.compact import (check_n_nonzero_tokens,  # noqa: E402
                                    layout_n_nonzero_tokens)
from terra.datasets.utils import save_precomputed_split  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CHECKS = REPO / 'analysis' / 'checks'
DATA_PREPARATION = REPO / 'analysis' / 'data_preparation'
SCRIPT = DATA_PREPARATION / 'cluster_stratified_split.py'
CHECKER = DATA_PREPARATION / 'checks' / 'check_cluster_split.py'
LSF = DATA_PREPARATION / 'cluster_stratified_split.lsf'


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# The toy corpus and the baselines come from the subsample tests (their
# module loads subsample_train_split.py, which the job then imports)
tsts = _load('test_subsample_train_split_for_clusterstrat',
             CHECKS / 'test_subsample_train_split.py')
sts = tsts.sts
css = _load('cluster_stratified_split', SCRIPT)
assert css.sts is sts


@pytest.fixture(scope='module', autouse=True)
def _this_modules_scripts():
    """While this module's tests run, the module names resolve to the objects
    the job uses: other test modules of the same pytest session (e.g.
    test_subsample_train_split.py, collected after this one) load
    subsample_train_split.py again under its name, and the scan's worker
    processes (--workers 2) can only be given functions that pickle by that
    name."""
    with pytest.MonkeyPatch.context() as m:
        m.setitem(sys.modules, 'subsample_train_split', sts)
        m.setitem(sys.modules, 'cluster_stratified_split', css)
        yield


NAME = tsts.NAME
LAYOUTS = tsts.LAYOUTS
HELDOUT = tsts.VAL + tsts.TEST
BASELINE = 'train_sub25pct'
SPLIT = 'train_sub25pct_cs_a0p5'
# Cluster sizes of the multi-cluster parent sections (largest first, as the
# clustering job relabels them); the other parent sections (1000_batch7,
# 1000_batch70, 59_batch1 and 1000_batch19, fewer than 50 cells) have one
# cluster, 1002_batch15 (64 cells) too. 1007_batch2 has two clusters below
# 1 % of its 284 cells.
CLUSTERS = {
    '23_batch0': [100, 40, 12, 5],
    '78_batch3': [90, 30, 10],
    '1007_batch2': [200, 60, 20, 2, 2],
    '1007_batch5': [70, 50, 10],
    '1000_batch11': [80, 15],
}
# Low-quality clusters: few detected genes, or low total counts
LOW_QUALITY = {('23_batch0', 2): 'genes', ('1007_batch5', 1): 'counts'}
SINGLE = ['1002_batch15', '1000_batch7', '1000_batch70', '59_batch1',
          '1000_batch19']


# ------------------------------------------------------------------ labels

def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sections_of(cell_ids, excluded=HELDOUT):
    by = {}
    for c in cell_ids:
        b = tsts._batch_id(c)
        if b not in excluded:
            by.setdefault(b, []).append(c)
    return by


def _write_section(folder, section, ids, label, total_counts, n_genes,
                   **change):
    """sections/<section>.npz and .json in the clustering job's format;
    returns the manifest entry."""
    npz = folder / 'sections' / f'{section}.npz'
    np.savez(npz, id64=ids, cluster=label.astype(np.int32),
             total_counts=total_counts.astype(np.float64),
             n_genes=n_genes.astype(np.int32))
    k = int(label.max()) + 1
    info = {
        'format': 'terra_cluster_sections_v1', 'section': section,
        'files': [f'/silver/{section}.h5ad'], 'n_cells': len(ids),
        'n_vars': 500, 'n_genes_detected': 480, 'n_genes_used': 480,
        'hvg': False, 'n_comps': min(50, len(ids) - 1),
        'n_neighbors': min(15, len(ids) - 1), 'resolution': 1.0,
        'n_iterations': 2, 'seed': 0, 'n_clusters': k,
        'clusters': [{'cluster': c, 'size': int((label == c).sum()),
                      'median_total_counts': float(np.median(
                          total_counts[label == c])),
                      'median_n_genes': float(np.median(
                          n_genes[label == c]))} for c in range(k)],
        'median_total_counts': float(np.median(total_counts)),
        'median_n_genes': float(np.median(n_genes)),
        'npz_sha256': _sha256(npz), 'seconds': 0.01,
        'versions': {'scanpy': '1.11.5'}, 'code_commit': None,
        'created': '2026-12-20T00:00:00+00:00', 'host': 'test',
        'lsf_job_id': None}
    info.update(change)
    (folder / 'sections' / f'{section}.json').write_text(
        json.dumps(info, indent=2))
    return {'n_cells': info['n_cells'], 'n_clusters': info['n_clusters'],
            'npz_sha256': info['npz_sha256']}


def write_labels(folder, cell_ids, clusters=CLUSTERS, low=LOW_QUALITY,
                 seed=0):
    """A labels folder of the parent sections in the clustering job's format
    (manifest.json, plan.json, sections/<section>.npz + .json): each cell's
    cluster by a seeded shuffle of the given sizes, QC values with low
    genes or counts in the low-quality clusters."""
    folder = Path(folder)
    (folder / 'sections').mkdir(parents=True)
    rng = np.random.default_rng(seed)
    entries = {}
    for section, cells in sorted(_sections_of(cell_ids).items(),
                                 key=lambda kv: sts.natural_key(kv[0])):
        sizes = clusters.get(section, [len(cells)])
        assert sum(sizes) == len(cells), section
        ids = np.sort(sts.id64_many(cells))
        label = np.repeat(np.arange(len(sizes)), sizes)
        rng.shuffle(label)
        total_counts = rng.integers(200, 400, len(cells)).astype(np.float64)
        n_genes = rng.integers(50, 100, len(cells))
        for (s, c), kind in low.items():
            if s == section:
                m = label == c
                if kind == 'genes':
                    n_genes[m] = rng.integers(10, 16, int(m.sum()))
                else:
                    total_counts[m] = rng.integers(20, 40, int(m.sum()))
        entries[section] = _write_section(folder, section, ids, label,
                                          total_counts, n_genes)
    write_manifest(folder, entries)
    (folder / 'plan.json').write_text(json.dumps({
        'format': 'terra_cluster_sections_plan_v1', 'settings': {}}))
    return folder


def write_manifest(folder, entries):
    (Path(folder) / 'manifest.json').write_text(json.dumps({
        'format': 'terra_cluster_sections_manifest_v1',
        'n_sections': len(entries),
        'n_cells': sum(e['n_cells'] for e in entries.values()),
        'settings': {'resolution': 1.0, 'n_top_genes': 2000},
        'sections': entries}, indent=2))


def read_labels(folder, section):
    with np.load(Path(folder) / 'sections' / f'{section}.npz') as z:
        arrays = {k: z[k] for k in z.files}
    info = json.loads((Path(folder) / 'sections' / f'{section}.json')
                      .read_text())
    return arrays, info


def rewrite_section(folder, section, change_arrays=None, **change_json):
    """Rewrite one section's npz (changed by `change_arrays`) and json
    consistently (sha256 in the json and the manifest), unless the change
    says otherwise."""
    folder = Path(folder)
    arrays, info = read_labels(folder, section)
    if change_arrays:
        change_arrays(arrays)
    entry = _write_section(folder, section, arrays['id64'],
                           arrays['cluster'], arrays['total_counts'],
                           arrays['n_genes'], **change_json)
    manifest = json.loads((folder / 'manifest.json').read_text())
    manifest['sections'][section] = entry
    write_manifest(folder, manifest['sections'])


# ------------------------------------------------- an independent reference

def ref_weight(n, alpha):
    context = decimal.Context(prec=60, rounding=decimal.ROUND_HALF_EVEN)
    w = context.multiply(context.power(decimal.Decimal(n),
                                       decimal.Decimal(str(alpha))),
                         decimal.Decimal(1 << 20))
    return max(1, int(w.to_integral_value(rounding=decimal.ROUND_HALF_EVEN)))


def ref_seats(caps, weights, seats, ranks):
    """Seat by seat: the next seat goes to the smallest (2 n + 1) / (2 W),
    ties by rank, among the clusters below their cap."""
    n = [0] * len(caps)
    heap = [(Fraction(1, 2 * w), r, i)
            for i, (w, r, c) in enumerate(zip(weights, ranks, caps)) if c]
    heapq.heapify(heap)
    for _ in range(seats):
        _, r, i = heapq.heappop(heap)
        n[i] += 1
        if n[i] < caps[i]:
            heapq.heappush(heap, (Fraction(2 * n[i] + 1, 2 * weights[i]), r,
                                  i))
    return n


def ref_allocation(quota, sizes, low, alpha, max_boost, ranks):
    """DESIGN.md's allocation, written independently: (n, caps_dropped)."""
    total = sum(sizes)
    F = [c for c in range(len(sizes)) if low[c]]
    B = [c for c in range(len(sizes)) if not low[c]]
    n_f_cells = sum(sizes[c] for c in F)
    x = Fraction(quota * n_f_cells, total) + Fraction(1, 2)
    n_f = min(n_f_cells, x.numerator // x.denominator)
    n = [0] * len(sizes)
    for c, v in zip(F, ref_seats([sizes[c] for c in F],
                                 [sizes[c] for c in F], n_f,
                                 [ranks[c] for c in F])):
        n[c] = v
    caps = []
    for c in B:
        y = Fraction(str(max_boost)) * quota * sizes[c] / total
        caps.append(min(sizes[c], -((-y.numerator) // y.denominator)))
    dropped = sum(caps) < quota - n_f
    if dropped:
        caps = [sizes[c] for c in B]
    for c, v in zip(B, ref_seats(caps, [ref_weight(sizes[c], alpha)
                                        for c in B], quota - n_f,
                                 [ranks[c] for c in B])):
        n[c] = v
    return n, dropped


# ------------------------------------------------------------- fixtures

@pytest.fixture(scope='module')
def toy(tmp_path_factory):
    """The subsample tests' toy corpus, its baselines (5 % and 25 %, with
    records and composition tables, next to the parent's files) and
    labels."""
    root = tmp_path_factory.mktemp('clusterstrat_toy')
    toy = tsts.build_corpus(root)
    tsts._run(toy, None, fractions=['0.05', '0.25'])
    toy['cell_ids'] = tsts._cell_ids(toy['corpus'])
    toy['labels'] = write_labels(root / 'labels', toy['cell_ids'])
    return toy


def _run(toy, out, *extra, baseline=BASELINE, workers=1, layouts=LAYOUTS,
         labels=None, tok=None):
    argv = ['--tokenized_data_folder_path', str(toy['corpus']),
            '--tokenizer_folder_path', str(tok or toy['tok']),
            '--labels_folder_path', str(labels or toy['labels']),
            '--baseline_split', baseline, '--workers', str(workers),
            '--layouts', *layouts, *extra]
    if out is not None:
        argv += ['--output_folder_path', str(out)]
    return css.run(css.parse_args(argv),
                   ['cluster_stratified_split.py', *argv])


def _copy_tok(toy, folder):
    """A copy of the tokenizer folder (the parent and the baselines)."""
    shutil.copytree(toy['tok'], folder)
    return folder


def _paths(folder, split=SPLIT, layouts=LAYOUTS):
    folder = Path(folder)
    split_path = folder / f'{NAME}_precomputed_split_{split}.pkl'
    return {'split': split_path, 'record': Path(f'{split_path}.json'),
            'lengths': {k: folder / f'{NAME}_n_nonzero_tokens_{split}_{k}.pkl'
                        for k in layouts},
            'sections': folder / f'{NAME}_clusterstrat_{split}_sections.tsv',
            'clusters': folder / f'{NAME}_clusterstrat_{split}_clusters.tsv',
            'summary': folder / f'{NAME}_clusterstrat_{split}_summary.json'}


@pytest.fixture(scope='module')
def written(toy, tmp_path_factory):
    """The job's outputs (train_sub25pct_cs_a0p5) in a copy of the
    tokenizer folder."""
    out = _copy_tok(toy, tmp_path_factory.mktemp('clusterstrat') / 'tok')
    result = _run(toy, out)
    return {'out': out, 'result': result}


def _read_tsv(path):
    with open(path, encoding='utf-8', newline='') as fh:
        lines = [line for line in fh.read().split('\n') if line]
    header = lines[0].split('\t')
    return [dict(zip(header, line.split('\t'))) for line in lines[1:]]


def _split_rows(path):
    return pickle.loads(Path(path).read_bytes())['indices']


def _section_cells(cell_ids, rows):
    out = {}
    for r in rows:
        out.setdefault(tsts._batch_id(cell_ids[r]), set()).add(cell_ids[r])
    return out


def _clusters_of(toy, section, labels=None):
    """{cell id: cluster} of a section's labels."""
    arrays, _ = read_labels(labels or toy['labels'], section)
    cells = _sections_of(toy['cell_ids'])[section]
    by_id = {int(i): c for i, c in zip(sts.id64_many(cells), cells)}
    return {by_id[int(i)]: int(c) for i, c in zip(arrays['id64'],
                                                  arrays['cluster'])}


# ------------------------------------------------------------ allocation

def test_names_settings_and_refused_values():
    d = decimal.Decimal
    name = css.cluster_split_name
    assert name('train_sub1pct', d('0.5'), d('10'), d('0.5'), 0) == \
        'train_sub1pct_cs_a0p5'
    assert name('train_sub1pct', d('0.50'), d('10.0'), d('0.5'), 0) == \
        'train_sub1pct_cs_a0p5'
    assert name('train_sub1pct', d('0'), d('1.5'), d('0.25'), 3) == \
        'train_sub1pct_cs_a0_b1p5_lq0p25_seed3'

    def settings(*argv):
        return css._settings(css.parse_args(
            ['--tokenized_data_folder_path', 'x', '--tokenizer_folder_path',
             'y', '--labels_folder_path', 'z', *argv]))
    cfg = settings()
    assert cfg['split'] == 'train_sub1pct_cs_a0p5'
    assert (cfg['alpha'], cfg['max_boost'], cfg['low_quality_ratio']) == (
        d('0.5'), d('10'), d('0.5'))
    assert settings('--alpha', '1', '--seed', '1')['split'] == \
        'train_sub1pct_cs_a1_seed1'
    for argv, match in ((('--alpha', '1.5'), 'alpha'),
                        (('--alpha', 'nan'), 'alpha'),
                        (('--max_boost', '0'), 'max_boost'),
                        (('--max_boost', '-1'), 'max_boost'),
                        (('--low_quality_ratio', '2'), 'low_quality_ratio'),
                        (('--seed', '-1'), 'seed'),
                        (('--baseline_split', 'train'), 'parent'),
                        (('--baseline_split', '../x'), 'baseline_split'),
                        (('--workers', '0'), 'workers')):
        with pytest.raises(sts.Failure, match=match):
            settings(*argv)


@pytest.mark.parametrize('seed', range(60))
def test_allocation_equals_brute_force(seed):
    """allocate_section equals the independent seat-by-seat reference for
    random sections (ties of equal sizes included), quotas from 0 to N,
    low-quality flags, alpha in {0, 0.5, 1, 0.3} and max_boost in {10, 1.5,
    1, 0.5}: with max_boost < 1 the caps are dropped where they cannot hold
    the quota."""
    rng = random.Random(seed)
    k = 1 + seed % 7
    sizes = sorted((rng.randint(1, 40) for _ in range(k)), reverse=True)
    if k > 2:
        sizes[-1] = sizes[-2]       # equal sizes: ties
    low = [rng.random() < 0.3 for _ in range(k)]
    alpha = ['0.5', '0', '1', '0.3'][seed % 4]
    max_boost = ['10', '1.5', '1', '0.5'][(seed // 4) % 4]
    ranks = list(range(k))
    rng.shuffle(ranks)
    dropped_seen = False
    for quota in range(0, sum(sizes) + 1):
        a = css.allocate_section(quota, sizes, low, decimal.Decimal(alpha),
                                 decimal.Decimal(max_boost), ranks)
        n, dropped = ref_allocation(quota, sizes, low, alpha, max_boost,
                                    ranks)
        assert a['n'] == n, (quota, sizes, low)
        assert a['caps_dropped'] == dropped
        assert sum(a['n']) == quota
        assert all(0 <= v <= s for v, s in zip(a['n'], sizes))
        if decimal.Decimal(max_boost) >= 1:
            assert not dropped    # the caps always hold the quota
        dropped_seen |= dropped
        n_f_cells = sum(s for s, f in zip(sizes, low) if f)
        assert a['N_F'] == n_f_cells
        assert sum(v for v, f in zip(a['n'], low) if f) == a['n_F'] == min(
            n_f_cells, int(Fraction(quota * n_f_cells, sum(sizes))
                           + Fraction(1, 2)))
    if max_boost == '0.5' and k > 1:
        assert dropped_seen


def test_allocation_properties():
    d = decimal.Decimal
    rank = list(range(20))
    # one cluster: the quota
    assert css.allocate_section(7, [30], [False], d('0.5'), d('10'),
                                [0])['n'] == [7]
    # DESIGN.md: 20 clusters, one of 0.5 % and one of 40 % of 100,000
    # cells, Q = 1,000: about 3.6 x and 0.4 x their proportional shares
    sizes = [40000, 3305, 3305] + [3305] * 16 + [500]
    sizes[1] += 100000 - sum(sizes)
    a = css.allocate_section(1000, sizes, [False] * 20, d('0.5'), d('10'),
                             rank)
    assert 0.35 < a['n'][0] / 400 < 0.5 and 3 < a['n'][-1] / 5 < 4.5
    assert a['rules'][0] == 'divisor' and not a['caps_dropped']
    # alpha 1: proportional (Webster), alpha 0: equal, at most N_c
    a = css.allocate_section(100, [600, 300, 100], [False] * 3, d('1'),
                             d('10'), [0, 1, 2])
    assert a['n'] == [60, 30, 10]
    a = css.allocate_section(100, [600, 300, 100, 5], [False] * 4, d('0'),
                             d('100'), [0, 1, 2, 3])
    assert a['n'][3] == 5 and a['rules'][3] == 'whole'
    assert sorted(a['n'][:3]) == [31, 32, 32]
    # a low-quality cluster keeps its proportional share (rounded half up)
    a = css.allocate_section(10, [60, 25, 15], [False, True, False], d('0'),
                             d('10'), [0, 1, 2])
    assert a['n'][1] == 3 and a['n_F'] == 3 and a['N_F'] == 25
    assert a['caps'][1] is None and a['weights'][1] == 25
    # caps: at most max_boost x the proportional share (ceil)
    a = css.allocate_section(20, [900, 90, 10], [False] * 3, d('0.5'),
                             d('1.5'), [0, 1, 2])
    assert a['caps'] == [27, 3, 1] and a['n'][1:] == [3, 1]
    assert a['rules'][1:] == ['cap', 'cap'] and not a['caps_dropped']
    # caps that cannot hold the quota are dropped
    a = css.allocate_section(20, [900, 90, 10], [False] * 3, d('0.5'),
                             d('0.5'), [0, 1, 2])
    assert a['caps'] == [9, 1, 1] and a['caps_dropped']
    assert a['n'] == css.allocate_section(20, [900, 90, 10], [False] * 3,
                                          d('0.5'), d('100'), [0, 1, 2])['n']
    # the tie order decides between equal clusters
    a = css.allocate_section(1, [5, 5], [False] * 2, d('0.5'), d('10'),
                             [1, 0])
    assert a['n'] == [0, 1] and a['rules'] == ['tie-out', 'tie-in']
    with pytest.raises(ValueError):
        css.allocate_section(11, [5, 5], [False] * 2, d('0.5'), d('10'),
                             [0, 1])


def test_low_quality_rule_is_exact():
    clusters = [{'median_n_genes': 25.0, 'median_total_counts': 100.0},
                {'median_n_genes': 24.5, 'median_total_counts': 100.0},
                {'median_n_genes': 60, 'median_total_counts': 49.999},
                {'median_n_genes': 60, 'median_total_counts': 50}]
    section = {'median_n_genes': 50, 'median_total_counts': 100.0}
    assert css.low_quality_clusters(clusters, section,
                                    decimal.Decimal('0.5')) == [
        False, True, True, False]
    # 0.1 is not a binary fraction: 0.1 x 30 = 3 exactly, so 3.0 is not
    # below it (a float product would be 3.0000000000000004)
    assert css.low_quality_clusters(
        [{'median_n_genes': 3.0, 'median_total_counts': 1e9}],
        {'median_n_genes': 30, 'median_total_counts': 1.0},
        decimal.Decimal('0.1')) == [False]
    # ratio 0: no guard
    assert css.low_quality_clusters(clusters, section,
                                    decimal.Decimal('0')) == [False] * 4


def test_tie_keys_pinned():
    """The cluster tie order, pinned: change ALLOCATION_VERSION together
    with these values."""
    assert css.ALLOCATION_VERSION == 'cluster-webster-v1'
    assert css.KEY_VERSION == sts.KEY_VERSION == 'blake2b64-splitmix64-v1'
    expected = sts.mix64_int(sts.id64('1007_batch2|3') ^ sts.mix64_int(
        sts.seed_key(0) ^ 0x9E3779B97F4A7C15))
    assert css.cluster_tie_key('1007_batch2', 3, 0) == expected
    assert hex(css.cluster_tie_key('1007_batch2', 3, 0)) == PINNED_TIE_KEY
    assert css.cluster_tie_ranks('1007_batch2', 5, 0) == PINNED_TIE_RANKS
    orders = {tuple(css.cluster_tie_ranks('23_batch0', 12, seed))
              for seed in range(4)}
    assert len(orders) == 4


PINNED_TIE_KEY = '0xec13435893fdcb3e'
PINNED_TIE_RANKS = [1, 0, 4, 3, 2]


# ---------------------------------------------------------------- the job

def test_outputs_records_and_terra(toy, written, caplog):
    """The files, their records, and TERRA reading them: prepare_dataset in
    train mode (the record passes the held-out check), the lists equal
    TERRA's lengths and pass check_n_nonzero_tokens, make_test_run_configs.py
    accepts them."""
    out, result = written['out'], written['result']
    paths = _paths(out)
    for p in (paths['split'], paths['record'], paths['sections'],
              paths['clusters'], paths['summary'],
              *paths['lengths'].values(),
              *[Path(f'{p}.json') for p in paths['lengths'].values()]):
        assert p.is_file(), p
    rows = result['rows'].tolist()
    corpus = datasets.load_from_disk(str(toy['corpus']))
    parent_raw = pickle.loads(toy['parent'].read_bytes())
    raw = pickle.loads(paths['split'].read_bytes())
    assert raw['format'] == 'terra_precomputed_split_v1'
    for key in ('n_rows', 'identity_positions', 'identity_cell_ids',
                'excluded_batch_ids'):
        assert raw[key] == parent_raw[key], key
    assert raw['indices'] == rows and isinstance(raw['indices'], list)
    args = {'data': {'tokenized_data_folder_path': str(toy['corpus']),
                     'precomputed_split': str(paths['split']),
                     'val_batch_ids': tsts.VAL, 'test_batch_ids': tsts.TEST},
            'meta': {'cell_pos_enc': 'coord'}}
    caplog.clear()
    with caplog.at_level(logging.INFO):
        train, val, test = prepare_dataset(args, train_mode=True)
    assert val is None and test is None
    assert train._indices.column('indices').to_pylist() == rows
    assert 'records that it excludes the test and validation batches' \
        in caplog.text
    selected = corpus.select(rows)
    for text in LAYOUTS:
        layout = tsts.slnt.parse_layout(text, tsts.N_NEIGHS, tsts.STRIDE)
        kwargs = tsts.slnt.layout_kwargs(layout)
        lengths = pickle.loads(paths['lengths'][text].read_bytes())
        assert isinstance(lengths, array.array) and lengths.typecode == 'i'
        assert list(lengths) == layout_n_nonzero_tokens(selected,
                                                        **kwargs).tolist()
        check_n_nonzero_tokens(lengths, selected, **kwargs)
        rec = json.loads(Path(f"{paths['lengths'][text]}.json").read_text())
        assert rec['format'] == 'terra_layout_n_nonzero_tokens_v1'
        assert rec['precomputed_split'] == str(paths['split'])
        assert rec['split'] == SPLIT
        assert rec['split_sha256'] == _sha256(paths['split'])
        assert rec['split_size_bytes'] == paths['split'].stat().st_size
        assert rec['n_cells'] == len(rows) and rec['sum'] == sum(lengths)
        assert rec['derived_from']['sha256'] == _sha256(
            toy['tok'] / f'{NAME}_n_nonzero_tokens_train_{text}.pkl')
        assert rec['clusterstrat']['record'] == paths['record'].name
        assert 'subsample' not in rec
        data = {'tokenized_data_folder_path': str(toy['corpus']),
                'precomputed_split': str(paths['split']),
                'seq_len_cell': layout['seq_len_cell'],
                'seq_len_neighborhood': layout['seq_len_cell']
                * (layout['n_segments'] - 1),
                'tokenized_seq_len_cell': tsts.STRIDE}
        assert tsts.generator.check_lengths_list(
            str(paths['lengths'][text]), data)['n_cells'] == len(rows)
    record = json.loads(paths['record'].read_text())
    assert record['format'] == 'terra_cluster_strat_split_v1'
    assert record['split'] == SPLIT and record['n_rows'] == len(rows) == 228
    assert record['split_sha256'] == _sha256(paths['split'])
    assert record['rows_sha256'] == hashlib.sha256(
        np.asarray(rows, dtype='<i8').tobytes()).hexdigest()
    ids = sorted(sts.id64(toy['cell_ids'][r]) for r in rows)
    assert record['cell_set_sha256'] == hashlib.sha256(
        np.array(ids, dtype='<u8').tobytes()).hexdigest()
    settings = record['settings']
    assert (settings['alpha'], settings['max_boost'],
            settings['low_quality_ratio'], settings['seed']) == (
        '0.5', '10', '0.5', 0)
    assert settings['allocation_version'] == 'cluster-webster-v1'
    assert settings['key_version'] == sts.KEY_VERSION
    inputs = record['inputs']
    assert inputs['parent']['sha256'] == _sha256(toy['parent'])
    assert inputs['parent']['excluded_batch_ids'] == sorted(HELDOUT)
    assert inputs['baseline']['sha256'] == _sha256(
        toy['tok'] / f'{NAME}_precomputed_split_{BASELINE}.pkl')
    assert inputs['baseline']['record']['seed'] == 0
    assert inputs['labels']['manifest_sha256'] == _sha256(
        toy['labels'] / 'manifest.json')
    assert inputs['labels']['n_clusters'] == sum(
        len(CLUSTERS.get(s, [0])) for s in _sections_of(toy['cell_ids']))
    for key in ('split', 'sections_table', 'clusters_table', 'summary'):
        entry = record['outputs'][key]
        assert entry['sha256'] == _sha256(out / entry['file']), key
    for text, entry in record['outputs']['lengths'].items():
        assert entry['sha256'] == _sha256(out / entry['file'])
        assert entry['record_sha256'] == _sha256(out / entry['record_file'])
    for key in ('created', 'host', 'lsf_job_id', 'terra_commit',
                'script_commit', 'command', 'versions'):
        assert key in record['provenance']
    summary = json.loads(paths['summary'].read_text())
    assert summary['format'] == 'terra_cluster_strat_summary_v1'
    assert summary['n_rows'] == 228 and summary['n_sections'] == 10
    for text in LAYOUTS:
        lengths = pickle.loads(paths['lengths'][text].read_bytes())
        assert summary['tokens'][text]['new_sum'] == sum(lengths)


def test_total_and_section_counts_are_the_baseline_s(toy, written):
    """By independent parsing of the cell ids: the total and every
    section's count are the baseline's (and its composition table's), every
    parent section is present, no held-out row, rows unique and ascending
    within the parent."""
    rows = written['result']['rows'].tolist()
    base = _split_rows(toy['tok'] / f'{NAME}_precomputed_split_{BASELINE}.pkl')
    parent = set(_split_rows(toy['parent']))
    assert len(rows) == len(base) == 228
    assert rows == sorted(set(rows)) and set(rows) <= parent
    new_sec = _section_cells(toy['cell_ids'], rows)
    base_sec = _section_cells(toy['cell_ids'], base)
    counts = {s: len(v) for s, v in new_sec.items()}
    assert counts == {s: len(v) for s, v in base_sec.items()}
    assert set(counts) == set(_sections_of(toy['cell_ids']))
    assert not set(counts) & set(HELDOUT)
    composition = tsts._read_tsv(
        toy['tok'] / f'{NAME}_subsample_{BASELINE}_composition.tsv')
    assert {r['section']: int(r['n']) for r in composition} == counts
    table = _read_tsv(_paths(written['out'])['sections'])
    assert {r['section']: int(r['Q']) for r in table} == counts
    # the row ranges of the table hold the section's parent rows
    cell_ids = toy['cell_ids']
    for r in table:
        spans = [tuple(map(int, x.split(':'))) for x in
                 r['row_ranges'].split(';')]
        held = [i for a, b in spans for i in range(a, b)]
        assert held == sorted(i for i in parent if tsts._batch_id(
            cell_ids[i]) == r['section'])
        assert int(r['n_row_ranges']) == len(spans)
    assert {r['section']: r['n_row_ranges'] for r in table}[
        '1007_batch5'] == '2'


def test_smallest_keys_within_clusters_and_coupling(toy, written):
    """Within every cluster the cells with the smallest keys of the seed;
    the baseline's cells of a cluster are a prefix of the same order, so the
    two subsets are nested per cluster and a section of one cluster keeps
    exactly the baseline's rows."""
    result = written['result']
    rows = result['rows'].tolist()
    base = _split_rows(toy['tok'] / f'{NAME}_precomputed_split_{BASELINE}.pkl')
    new_sec = _section_cells(toy['cell_ids'], rows)
    base_sec = _section_cells(toy['cell_ids'], base)
    table = {(r['section'], int(r['cluster'])): r
             for r in _read_tsv(_paths(written['out'])['clusters'])}
    for section, cells in _sections_of(toy['cell_ids']).items():
        cluster_of = _clusters_of(toy, section)
        keys = dict(zip(cells, (int(k) for k in sts.row_keys(
            sts.id64_many(cells), 0))))
        assert len(set(keys.values())) == len(cells)
        for c in sorted(set(cluster_of.values())):
            order = [x for _, x in sorted((keys[x], x) for x in cells
                                          if cluster_of[x] == c)]
            new_c = {x for x in new_sec[section] if cluster_of[x] == c}
            base_c = {x for x in base_sec[section] if cluster_of[x] == c}
            row = table[(section, c)]
            assert new_c == set(order[:int(row['n'])]), (section, c)
            assert base_c == set(order[:len(base_c)]), (section, c)
            assert int(row['n_baseline']) == len(base_c)
            assert int(row['n_overlap']) == len(new_c & base_c) == min(
                len(new_c), len(base_c))
            assert int(row['size']) == len(order)
        if section in SINGLE:
            assert new_sec[section] == base_sec[section]
    summary = result['summary']
    assert summary['overlap']['coupled'] is True
    assert summary['overlap']['coupling_expected'] is True
    assert summary['single_cluster_sections'] == {'n': 5,
                                                  'rows_equal_baseline': 5}
    assert summary['overlap']['rows'] == len(set(rows) & set(base))


def test_rare_clusters_gain_and_low_quality_keep_their_share(written):
    """Rare clusters gain share and the largest lose it (alpha 0.5); the
    planted low-quality clusters are found and keep their proportional
    share."""
    out = written['out']
    sections = {r['section']: r for r in _read_tsv(_paths(out)['sections'])}
    by_section = {}
    for r in _read_tsv(_paths(out)['clusters']):
        by_section.setdefault(r['section'], []).append(r)
    for section, clusters in by_section.items():
        q, n_s = int(sections[section]['Q']), int(sections[section][
            'N_parent'])
        assert [int(r['size']) for r in clusters] == CLUSTERS.get(
            section, [n_s])
        low = [r for r in clusters if r['low_quality'] == 'true']
        other = [r for r in clusters if r['low_quality'] == 'false']
        assert {int(r['cluster']) for r in low} == {
            c for s, c in LOW_QUALITY if s == section}
        if low:
            n_f_cells = sum(int(r['size']) for r in low)
            x = Fraction(q * n_f_cells, n_s) + Fraction(1, 2)
            assert sum(int(r['n']) for r in low) == int(sections[section][
                'n_F']) == x.numerator // x.denominator
            assert all(r['cap'] == '' for r in low)
        for r in clusters:
            assert float(r['proportional']) == pytest.approx(
                q * int(r['size']) / n_s, abs=1e-6)
        if len(other) > 1:
            big, small = other[0], other[-1]
            assert int(big['n']) < Fraction(q * int(big['size']), n_s)
            assert int(small['n']) > Fraction(q * int(small['size']), n_s)
            assert float(big['boost']) < 1 < float(small['boost'])
    assert [r['rule'] for r in by_section['1007_batch2'][-2:]] == [
        'whole', 'whole']
    summary = written['result']['summary']
    rare = summary['rare_clusters']
    assert rare['n_clusters'] == 2
    assert rare['new_share'] == pytest.approx(4 / 228, abs=1e-6)
    assert rare['new_share'] > rare['baseline_share']
    low = summary['low_quality']
    assert (low['n_clusters'], low['n_sections']) == (2, 2)
    q = summary['boost_quantiles']
    assert q['all_clusters']['q00'] < 1 < q['all_clusters']['q100']
    assert summary['caps']['sections_caps_dropped'] == []


def _check_passes(folder, split):
    """check_cluster_split.py passes the subset in the folder, with the
    allocation recomputed seat by seat; returns its lines."""
    result = _check(folder)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr
    lines = result.stdout.splitlines()
    assert lines[-1] == 'RESULT: PASS'
    assert (f'PASS {split}: allocation recomputed from the labels and the '
            'settings (exact, seat by seat) = the clusters table') in lines
    return lines


def test_caps_bind_and_are_dropped_when_infeasible(toy, written, tmp_path):
    """max_boost 1.5: clusters stop at their caps (fewer cells than without
    caps, which never bind at 25 % with max_boost 10); max_boost 0.5: where
    the caps cannot hold the quota they are dropped, and those sections get
    the uncapped allocation; the totals stay the baseline's. The 5 %
    baseline with the default max_boost has caps below the cluster sizes,
    as the 1 % baseline on the farm. check_cluster_split.py passes all
    three (its caps, capped seats and dropped caps) and fails a clusters
    table with a capped cluster's cap changed."""
    default = {(r['section'], int(r['cluster'])): r
               for r in _read_tsv(_paths(written['out'])['clusters'])}
    assert not [r for r in default.values() if r['rule'] == 'cap']
    out = _copy_tok(toy, tmp_path / 'b1p5')
    res = _run(toy, out, '--max_boost', '1.5')
    split = 'train_sub25pct_cs_a0p5_b1p5'
    assert res['split'] == split
    capped = {(r['section'], int(r['cluster'])): r
              for r in _read_tsv(_paths(out, split)['clusters'])}
    binding = [k for k, r in capped.items() if r['rule'] == 'cap']
    assert len(binding) >= 3
    for k in binding:
        assert int(capped[k]['n']) == int(capped[k]['cap']) < int(
            default[k]['n'])
    for r in capped.values():
        if r['low_quality'] == 'false':
            assert int(r['n']) <= int(r['cap'])
    assert res['summary']['caps']['n_clusters_at_cap'] == len(binding)
    assert res['summary']['caps']['sections_caps_dropped'] == []
    assert res['quotas'] == written['result']['quotas']
    _check_passes(out, split)
    # a capped cluster's cap changed in the clusters table: the check's own
    # caps differ
    tampered = tmp_path / 'b1p5_cap'
    shutil.copytree(out, tampered)
    path = _paths(tampered, split)['clusters']
    lines = path.read_text().split('\n')
    header = lines[0].split('\t')
    rows = [line.split('\t') for line in lines[1:] if line]
    i = next(i for i, r in enumerate(rows)
             if r[header.index('rule')] == 'cap')
    rows[i][header.index('cap')] = str(int(rows[i][header.index('cap')]) + 1)
    path.write_text('\n'.join(['\t'.join(header)]
                              + ['\t'.join(r) for r in rows]) + '\n')
    result = _check(tampered)
    assert result.returncode == 1, result.stdout[-3000:] + result.stderr
    assert [line for line in result.stdout.splitlines() if line.startswith(
        f'FAIL {split}: allocation recomputed') and f"'{rows[i][0]} (clusters "
        f"[{rows[i][header.index('cluster')]}])'" in line], \
        result.stdout[-3000:]
    out = _copy_tok(toy, tmp_path / 'b0p5')
    res = _run(toy, out, '--max_boost', '0.5')
    split = 'train_sub25pct_cs_a0p5_b0p5'
    sections = {r['section']: r
                for r in _read_tsv(_paths(out, split)['sections'])}
    dropped = [s for s, r in sections.items() if r['caps_dropped'] == 'true']
    kept = [s for s, r in sections.items() if r['caps_dropped'] == 'false']
    assert dropped and kept
    assert sorted(kept) == sorted(['1000_batch7', '1000_batch70',
                                   '59_batch1'])   # Q = 1: ceil holds it
    record = json.loads(_paths(out, split)['record'].read_text())
    assert record['results']['sections_caps_dropped'] == dropped
    for r in _read_tsv(_paths(out, split)['clusters']):
        if r['section'] in dropped:
            assert r['n'] == default[(r['section'], int(r['cluster']))]['n']
        elif r['low_quality'] == 'false':
            assert int(r['n']) <= int(r['cap'])
    assert len(res['rows']) == 228
    assert res['quotas'] == written['result']['quotas']
    _check_passes(out, split)
    # the 5 % baseline, default max_boost: caps below the cluster sizes
    out = _copy_tok(toy, tmp_path / 'b5pct')
    res = _run(toy, out, baseline='train_sub5pct')
    split = 'train_sub5pct_cs_a0p5'
    assert res['split'] == split
    clusters = _read_tsv(_paths(out, split)['clusters'])
    below = [r for r in clusters if r['cap'] and int(r['cap']) < int(
        r['size'])]
    assert len(below) >= 5
    assert [r for r in below if r['rule'] == 'cap']
    _check_passes(out, split)


def test_alpha0_seed1_ties_and_check(toy, tmp_path, caplog):
    """alpha 0 (equal weights: clusters tie at the last seat of a section)
    with seed 1 (other keys than the baseline's seed 0: not coupled, a
    warning): the per-section counts are the baseline's, the cells of a
    cluster are the smallest keys of seed 1, the seeded tie order decides
    seats (the reverse order gives another allocation in some section), and
    the independent check, with its own tie order, passes."""
    out = _copy_tok(toy, tmp_path / 'tok')
    with caplog.at_level(logging.WARNING):
        res = _run(toy, out, '--alpha', '0', '--seed', '1')
    split = 'train_sub25pct_cs_a0_seed1'
    assert res['split'] == split
    assert 'the subsets are not coupled' in caplog.text
    assert res['summary']['overlap']['coupling_expected'] is False
    composition = tsts._read_tsv(
        toy['tok'] / f'{NAME}_subsample_{BASELINE}_composition.tsv')
    assert res['quotas'] == [int(r['n']) for r in composition]
    sections = {r['section']: r for r in _read_tsv(_paths(out, split)[
        'sections'])}
    by_section = {}
    for r in _read_tsv(_paths(out, split)['clusters']):
        by_section.setdefault(r['section'], []).append(r)
    decided_by_ties = []
    for section, rows in by_section.items():
        q = int(sections[section]['Q'])
        sizes = [int(r['size']) for r in rows]
        low = [r['low_quality'] == 'true' for r in rows]
        ranks = css.cluster_tie_ranks(section, len(rows), 1)
        n, _ = ref_allocation(q, sizes, low, '0', '10', ranks)
        assert [int(r['n']) for r in rows] == n, section
        reverse = [len(rows) - 1 - r for r in ranks]
        if ref_allocation(q, sizes, low, '0', '10', reverse)[0] != n:
            decided_by_ties.append(section)
    assert decided_by_ties
    rows = res['rows'].tolist()
    new_sec = _section_cells(toy['cell_ids'], rows)
    for section, cells in _sections_of(toy['cell_ids']).items():
        cluster_of = _clusters_of(toy, section)
        keys = dict(zip(cells, (int(k) for k in sts.row_keys(
            sts.id64_many(cells), 1))))
        for r in by_section[section]:
            c = int(r['cluster'])
            order = [x for _, x in sorted((keys[x], x) for x in cells
                                          if cluster_of[x] == c)]
            assert {x for x in new_sec[section] if cluster_of[x] == c} == \
                set(order[:int(r['n'])]), (section, c)
    result = _check(out)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr
    assert result.stdout.splitlines()[-1] == 'RESULT: PASS'
    assert f'PASS {split}: allocation recomputed from the labels and the ' \
        'settings (exact, seat by seat) = the clusters table' in \
        result.stdout.splitlines()


def test_determinism_across_workers(toy, written, tmp_path):
    """The same files with 2 scanning processes (records and list records
    up to provenance and paths)."""
    out = _copy_tok(toy, tmp_path / 'w2')
    _run(toy, out, workers=2)
    a, b = _paths(written['out']), _paths(out)
    for key in ('split', 'sections', 'clusters', 'summary'):
        assert a[key].read_bytes() == b[key].read_bytes(), key
    volatile = {'created', 'host', 'lsf_job_id', 'precomputed_split',
                'provenance', 'outputs'}
    for k in LAYOUTS:
        assert a['lengths'][k].read_bytes() == b['lengths'][k].read_bytes()
        ra, rb = (json.loads(Path(f"{p['lengths'][k]}.json").read_text())
                  for p in (a, b))
        assert {x: v for x, v in ra.items() if x not in volatile} == {
            x: v for x, v in rb.items() if x not in volatile}
    ra, rb = (json.loads(p['record'].read_text()) for p in (a, b))
    assert {x: v for x, v in ra.items() if x not in volatile} == {
        x: v for x, v in rb.items() if x not in volatile}


def _snapshot(*folders):
    """Every file below the folders: its path and bytes."""
    return {str(p): p.read_bytes() for folder in folders
            for p in sorted(Path(folder).rglob('*')) if p.is_file()}


def test_guard_dry_run_and_overwrite(toy, tmp_path, monkeypatch, caplog):
    """--dry_run runs every step and check and writes nothing: not into the
    output folder, nor (the default output folder) the tokenizer folder,
    nor the labels folder. Existing outputs are refused without --overwrite
    before the corpus is read, and --overwrite writes the same files."""
    tok = _copy_tok(toy, tmp_path / 'tok_dry')
    before = _snapshot(tok, toy['labels'])
    with caplog.at_level(logging.INFO):
        res = _run(toy, None, '--dry_run', tok=tok)
    assert _snapshot(tok, toy['labels']) == before
    assert '[dry run] would write' in caplog.text
    assert f"{tok / f'{NAME}_precomputed_split_{SPLIT}.pkl'}" in caplog.text
    assert len(res['rows']) == 228 and 'record' not in res
    assert res['quotas'] == [
        int(r['n']) for r in tsts._read_tsv(
            toy['tok'] / f'{NAME}_subsample_{BASELINE}_composition.tsv')]
    out = tmp_path / 'out'
    out.mkdir()
    res = _run(toy, out, '--dry_run')
    assert not list(out.iterdir())
    _run(toy, out, layouts=['3x8'])
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert len(before) == 7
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


def _refused(toy, tmp_path, match, *extra, **kwargs):
    out = tmp_path / f'refused_{len(list(tmp_path.iterdir()))}'
    out.mkdir()
    with pytest.raises(sts.Failure, match=match):
        _run(toy, out, *extra, **kwargs)
    assert not list(out.iterdir())


def _labels_copy(toy, tmp_path, name):
    folder = tmp_path / name
    shutil.copytree(toy['labels'], folder)
    return folder


def _reordered(arrays, ids):
    order = np.argsort(ids)
    arrays['id64'] = ids[order]
    for key in ('cluster', 'total_counts', 'n_genes'):
        arrays[key] = arrays[key][order]


def _swap_medians(labels, section, a, b):
    """Two clusters' medians swapped in a section's json (its npz, the
    sha256 and the manifest unchanged)."""
    path = Path(labels) / 'sections' / f'{section}.json'
    info = json.loads(path.read_text())
    first, second = info['clusters'][a], info['clusters'][b]
    for key in ('median_total_counts', 'median_n_genes'):
        first[key], second[key] = second[key], first[key]
    path.write_text(json.dumps(info, indent=2))


def _labels_of_other_rows(monkeypatch, section='23_batch0'):
    """The job reads one section's labels reversed (its cluster sizes kept),
    as a job that gives the labels to other rows than their cells would:
    every count, the coupling (it holds for any partition of a section) and
    the tables stay consistent."""
    real = css.read_section_labels

    def reversed_labels(labels_dir, name, entry):
        out = real(labels_dir, name, entry)
        if name == section:
            out = dict(out, cluster=out['cluster'][::-1].copy())
        return out
    monkeypatch.setattr(css, 'read_section_labels', reversed_labels)


def test_refused_labels(toy, tmp_path):
    """Labels without a manifest, without a parent section, with a section
    not done, with cell ids that are not the section's parent cells, or with
    files whose sha256 is not the recorded one: refused, nothing written."""
    labels = _labels_copy(toy, tmp_path, 'no_manifest')
    (labels / 'manifest.json').unlink()
    _refused(toy, tmp_path, 'no manifest.json', labels=labels)
    # a parent section missing from the labels
    labels = _labels_copy(toy, tmp_path, 'missing_section')
    manifest = json.loads((labels / 'manifest.json').read_text())
    del manifest['sections']['78_batch3']
    write_manifest(labels, manifest['sections'])
    for suffix in ('.npz', '.json'):
        (labels / 'sections' / f'78_batch3{suffix}').unlink()
    _refused(toy, tmp_path, r"the labels have no section \['78_batch3'\]",
             labels=labels)
    # a section of the manifest without its json
    labels = _labels_copy(toy, tmp_path, 'not_done')
    (labels / 'sections' / '1000_batch11.json').unlink()
    _refused(toy, tmp_path, r'1000_batch11: no sections/1000_batch11.json',
             labels=labels)
    # a cell of another section instead of one of the section's
    labels = _labels_copy(toy, tmp_path, 'other_cell')

    def swap(arrays):
        ids = arrays['id64'].copy()
        ids[0] = np.uint64(sts.id64('23_batch0_0'))
        _reordered(arrays, ids)
    rewrite_section(labels, '1007_batch2', swap)
    _refused(toy, tmp_path, r"1007_batch2: the labels' cell ids are not the "
             r"section's parent cells: 284 labelled cells, 284 parent rows, "
             r'283 in common', labels=labels)
    # a cell missing
    labels = _labels_copy(toy, tmp_path, 'missing_cell')

    def drop(arrays):
        for key in arrays:
            arrays[key] = arrays[key][1:]
    rewrite_section(labels, '78_batch3', drop)
    _refused(toy, tmp_path, r'78_batch3: the labels.* 129 labelled cells, '
             r'130 parent rows, 129 in common', labels=labels)
    # the npz changed after its json (the cluster sizes kept)
    labels = _labels_copy(toy, tmp_path, 'npz_changed')
    arrays, _ = read_labels(labels, '1000_batch11')
    arrays['cluster'] = arrays['cluster'][::-1].copy()
    np.savez(labels / 'sections' / '1000_batch11.npz', **arrays)
    _refused(toy, tmp_path, r'1000_batch11: sha256 mismatch: '
             r'sections/1000_batch11.npz has [0-9a-f]{16}\.\.\., its json '
             'records', labels=labels)
    # the manifest names another npz than the json (both consistent)
    labels = _labels_copy(toy, tmp_path, 'manifest_sha')
    manifest = json.loads((labels / 'manifest.json').read_text())
    manifest['sections']['23_batch0']['npz_sha256'] = '0' * 64
    write_manifest(labels, manifest['sections'])
    _refused(toy, tmp_path, r'23_batch0: sha256 mismatch: .* the manifest '
             'records 0000', labels=labels)
    # a json that does not fit the contract (cluster sizes of another npz)
    labels = _labels_copy(toy, tmp_path, 'json_sizes')
    arrays, info = read_labels(labels, '1000_batch11')
    info['clusters'][0]['size'] += 1
    info['clusters'][1]['size'] -= 1
    (labels / 'sections' / '1000_batch11.json').write_text(json.dumps(info))
    _refused(toy, tmp_path, r'1000_batch11: the cluster sizes of '
             r'sections/1000_batch11.npz \[80, 15\] are not those of its json '
             r'\[81, 14\]', labels=labels)
    # json medians that are not those of the npz (two clusters' swapped:
    # the low-quality flags would follow the json)
    labels = _labels_copy(toy, tmp_path, 'swapped_medians')
    _swap_medians(labels, '23_batch0', 2, 3)
    _refused(toy, tmp_path, r'23_batch0: the medians of sections/23_batch0'
             r'\.json are not those of its npz .*cluster 2 median_',
             labels=labels)
    # several problems are reported together
    labels = _labels_copy(toy, tmp_path, 'two')
    (labels / 'sections' / '1000_batch11.json').unlink()
    (labels / 'sections' / '23_batch0.npz').unlink()
    _refused(toy, tmp_path, r'(?s)2 sections whose labels do not fit.*'
             r'23_batch0: no sections/23_batch0.npz.*1000_batch11',
             labels=labels)


def test_labels_given_to_other_rows_are_refused(toy, tmp_path, monkeypatch):
    """The job looks up the clusters of the rows it reads back by cell id in
    the label files, read again: labels given to other rows than their
    cells' (one section's labels reversed, its cluster sizes kept, so every
    count, the coupling and the tables hold) are refused, nothing written."""
    _labels_of_other_rows(monkeypatch)
    out = tmp_path / 'out'
    out.mkdir()
    with pytest.raises(sts.Failure, match='rows read back are not in the '
                       'cluster their cell id has in the label files') as e:
        _run(toy, out)
    listed = re.findall(r'row \d+ \((\w+)\): cluster \d+, the label file '
                        r'\d+', str(e.value))
    assert listed and set(listed) == {'23_batch0'}, str(e.value)
    assert not list(out.iterdir())


def test_refused_baselines(toy, tmp_path):
    """A baseline with a row outside the parent, a baseline record that
    names another file, and a baseline whose record promises the coupled
    keys (seed 0) while its rows are not the smallest keys of a cluster:
    refused. Without a record, the coupling is measured only."""
    corpus = datasets.load_from_disk(str(toy['corpus']))
    base_name = f'{NAME}_precomputed_split_{BASELINE}.pkl'
    base = _split_rows(toy['tok'] / base_name)
    parent = _split_rows(toy['parent'])
    cell_ids = toy['cell_ids']
    tok = _copy_tok(toy, tmp_path / 'tok_outside')
    heldout_row = next(i for i, c in enumerate(cell_ids)
                       if tsts._batch_id(c) == '1002_batch1')
    save_precomputed_split(corpus, sorted(base + [heldout_row]),
                           str(tok / base_name), excluded_batch_ids=HELDOUT)
    (tok / f'{base_name}.json').unlink()
    _refused(toy, tmp_path, r'is not a subset of the parent split: 1 of its '
             r'229 rows are not in train', tok=tok)
    # a record of another baseline file
    tok = _copy_tok(toy, tmp_path / 'tok_stale')
    other = next(r for r in parent if r not in set(base))
    save_precomputed_split(corpus, sorted(base[1:] + [other]),
                           str(tok / base_name), excluded_batch_ids=HELDOUT)
    _refused(toy, tmp_path, 'does not name the baseline split file', tok=tok)
    # one baseline cell of 1007_batch2 swapped for an unselected cell of
    # the section: the per-section counts hold, the coupling does not
    tok = _copy_tok(toy, tmp_path / 'tok_uncoupled')
    in_section = [r for r in parent
                  if tsts._batch_id(cell_ids[r]) == '1007_batch2']
    chosen = [r for r in base if r in set(in_section)]
    keys = {r: int(sts.row_keys(sts.id64_many([cell_ids[r]]), 0)[0])
            for r in in_section}
    last = max(chosen, key=keys.get)
    outside = max((r for r in in_section if r not in set(chosen)),
                  key=keys.get)
    swapped = sorted(set(base) - {last} | {outside})
    save_precomputed_split(corpus, swapped, str(tok / base_name),
                           excluded_batch_ids=HELDOUT)
    record_path = tok / f'{base_name}.json'
    record = json.loads(record_path.read_text())
    record['split_sha256'] = _sha256(tok / base_name)
    record_path.write_text(json.dumps(record))
    _refused(toy, tmp_path, 'the baseline is not, within every cluster, the '
             'cells with the smallest keys', tok=tok)
    # without its record: measured, not refused
    record_path.unlink()
    out = tmp_path / 'measured'
    out.mkdir()
    res = _run(toy, out, tok=tok, layouts=['3x8'])
    assert res['coupled'] is False
    assert res['summary']['overlap']['coupling_expected'] is None
    assert len(res['rows']) == 228


def test_refused_inputs(toy, tmp_path):
    """Missing inputs and values: refused before anything is written."""
    _refused(toy, tmp_path, 'baseline split .* does not exist',
             baseline='train_sub7pct')
    _refused(toy, tmp_path, r"no lengths list \(\+ \.json\) of the layouts "
             r"\['4x8'\]", layouts=['4x8'])
    _refused(toy, tmp_path, 'not a folder', labels=tmp_path / 'nowhere')
    _refused(toy, tmp_path, 'max_boost', '--max_boost', '0')


def test_validate_split_accepts_the_outputs(toy, written, tmp_path):
    """validate_split.py's stale check: the new split fits the corpus and
    its lists fit it; the tables are not read as pickles."""
    folder = tmp_path / 'tokenizer'
    shutil.copytree(written['out'], folder)
    corpus = datasets.load_from_disk(str(toy['corpus']))
    save_precomputed_split(corpus, list(range(len(corpus))),
                           str(folder / f'{NAME}_precomputed_split_full.pkl'))
    result = tsts._validate_split(toy['corpus'], folder)
    assert result.returncode == 0, (result.stdout[-4000:]
                                    + result.stderr[-3000:])
    stale = [line for line in result.stdout.splitlines()
             if '] stale:' in line and SPLIT in line]
    assert sum(line.startswith('[INFO] stale: extra per-layout n_nonzero '
                               'list fits its split') for line in stale) == \
        len(LAYOUTS)
    assert sum(line.startswith('[INFO] stale: extra split file fits this '
                               'dataset') for line in stale) == 1


# ------------------------------------- checks/check_cluster_split.py

def _check(folder, *extra):
    return subprocess.run(
        [sys.executable, str(CHECKER), '--tokenizer_folder_path', str(folder),
         '--name', NAME, *extra], capture_output=True, text=True,
        timeout=600)


ALLOCATION_CHECK = (f'{SPLIT}: allocation recomputed from the labels and the '
                    'settings (exact, seat by seat) = the clusters table')
CELLS_CHECK = (f'{SPLIT}: the cells of every cluster, recomputed from the '
               'label files (its n smallest keys of seed 0), are the '
               "subset's (cell_set_sha256 of the record)")
BASELINE_CELLS_CHECK = (
    f"{SPLIT}: {BASELINE}'s cells, recomputed from the label files (the Q "
    'smallest keys of each section, seed 0), are those of its record '
    "(cell_set_sha256; the record the subset's record names, of the split "
    'file as it is now)')
BASELINE_COUNTS_CHECK = (f"{SPLIT}: the clusters table's n_baseline and "
                         'n_overlap = those recounted per cluster from these '
                         'cells')
LABEL_FILES_CHECK = (f'{SPLIT}: label files: every section in the manifest, '
                     'npz sha256 = json = manifest, npz cluster sizes = json, '
                     'cells = N_parent, id64 ascending, json medians = npz, '
                     'sections_sha256 of the record')


def _check_failures(folder):
    """The FAIL lines of check_cluster_split.py on a folder (it must fail)."""
    result = _check(folder)
    assert result.returncode == 1, result.stdout[-3000:] + result.stderr
    lines = result.stdout.splitlines()
    assert lines[-1].startswith('RESULT: FAIL')
    return [line for line in lines if line.startswith('FAIL')]


def test_check_cluster_split(toy, written, tmp_path):
    """The independent check passes the job's outputs, and fails a clusters
    table with one cell moved between two clusters, a lengths list with one
    entry changed, and labels re-clustered after the split was made."""
    folder = tmp_path / 'tok'
    shutil.copytree(written['out'], folder)
    result = _check(folder)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr
    lines = result.stdout.splitlines()
    assert lines[-1] == 'RESULT: PASS'
    assert not [line for line in lines if line.startswith('FAIL')]
    assert sum(line.startswith('PASS ') for line in lines) >= 15
    for text in (ALLOCATION_CHECK, CELLS_CHECK, BASELINE_CELLS_CHECK,
                 BASELINE_COUNTS_CHECK, LABEL_FILES_CHECK):
        assert f'PASS {text}' in lines, text
    assert sum(line.startswith(f'PASS {SPLIT} ') for line in lines) == \
        3 * len(LAYOUTS)      # per list: values, record, tokens
    # the subset named on the command line: the same checks
    named = _check(folder, '--splits', SPLIT)
    assert named.returncode == 0 and named.stdout.splitlines()[1:] == \
        lines[1:]

    def failures(change, *extra):
        copy_folder = tmp_path / f'changed_{len(list(tmp_path.iterdir()))}'
        shutil.copytree(written['out'], copy_folder)
        change(copy_folder)
        result = _check(copy_folder, *extra)
        assert result.returncode == 1, result.stdout[-3000:] + result.stderr
        assert result.stdout.splitlines()[-1].startswith('RESULT: FAIL')
        return [line for line in result.stdout.splitlines()
                if line.startswith('FAIL')]

    # one cell moved between the first two clusters of 78_batch3 (the
    # section's total kept)
    def cluster_table(folder):
        path = _paths(folder)['clusters']
        lines = path.read_text().split('\n')
        header = lines[0].split('\t')
        n = header.index('n')
        rows = [line.split('\t') for line in lines[1:] if line]
        a = next(i for i, r in enumerate(rows) if r[0] == '78_batch3')
        rows[a][n] = str(int(rows[a][n]) + 1)
        rows[a + 1][n] = str(int(rows[a + 1][n]) - 1)
        path.write_text('\n'.join(['\t'.join(header)]
                                  + ['\t'.join(r) for r in rows]) + '\n')
    failed = failures(cluster_table)
    assert f"FAIL {ALLOCATION_CHECK}: ['78_batch3 (clusters [0, 1])']" in \
        failed, failed
    assert any(line.startswith(f'FAIL {SPLIT}: output files have the sha256 '
                               'of the record') for line in failed), failed

    # one entry of a lengths list changed
    def list_entry(folder):
        path = _paths(folder)['lengths']['3x8']
        lengths = pickle.loads(path.read_bytes())
        lengths[0] += 1
        path.write_bytes(pickle.dumps(lengths))
    failed = failures(list_entry)
    assert f'FAIL {SPLIT} 3x8: the list is the parent list at the subset ' \
        'rows' in failed, failed
    assert not [line for line in failed if '2x8' in line or
                ALLOCATION_CHECK in line], failed

    # labels re-clustered after the split: one cell of 1000_batch11 moved
    # to its other cluster (label files consistent, a new manifest)
    labels = tmp_path / 'labels_changed'
    shutil.copytree(toy['labels'], labels)

    def move_one(arrays):
        arrays['cluster'][np.flatnonzero(arrays['cluster'] == 0)[0]] = 1
    rewrite_section(labels, '1000_batch11', move_one)
    failed = failures(lambda folder: None, '--labels_folder_path',
                      str(labels))
    assert any(line.startswith(f'FAIL {SPLIT}: the record names the labels '
                               'manifest as it is now') for line in failed)
    assert any(line.startswith(f'FAIL {SPLIT}: label files:')
               for line in failed), failed
    assert any(line.startswith(f'FAIL {ALLOCATION_CHECK}')
               and '1000_batch11' in line for line in failed), failed


def test_check_recomputes_the_cells(toy, written, tmp_path, monkeypatch):
    """check_cluster_split.py recomputes the cells from the label files
    alone (keys of the id64 and the seed). It fails the outputs of a job that
    gave one section's labels to other rows than their cells (and has no
    read-back of the clusters of its own), whose counts, coupling,
    allocation, tables and lists are all consistent: the subset's cells and
    the clusters table's baseline counts of that section are not those of
    the label files, the baseline's cells are. It fails a record with
    another cell_set_sha256, and a baseline record with another one."""
    _labels_of_other_rows(monkeypatch)
    monkeypatch.setattr(css, 'check_clusters_read_back', lambda *args: None)
    out = _copy_tok(toy, tmp_path / 'other_rows')
    _run(toy, out)
    failed = _check_failures(out)
    assert failed == [f'FAIL {CELLS_CHECK}', f'FAIL {BASELINE_COUNTS_CHECK} '
                      "(not: ['23_batch0'])"], failed
    # another cell set in the subset's record
    folder = tmp_path / 'cell_set'
    shutil.copytree(written['out'], folder)
    record = json.loads(_paths(folder)['record'].read_text())
    record['cell_set_sha256'] = '0' * 64
    _paths(folder)['record'].write_text(json.dumps(record))
    assert _check_failures(folder) == [f'FAIL {CELLS_CHECK}']
    # another cell set in the baseline's record
    folder = tmp_path / 'baseline_cell_set'
    shutil.copytree(written['out'], folder)
    path = folder / f'{NAME}_precomputed_split_{BASELINE}.pkl.json'
    record = json.loads(path.read_text())
    record['cell_set_sha256'] = '0' * 64
    path.write_text(json.dumps(record))
    # the subset's record names the changed record, so only the recomputed baseline cells can fail
    sub = _paths(folder)['record']
    rec = json.loads(sub.read_text())
    rec['inputs']['baseline']['record']['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    sub.write_text(json.dumps(rec))
    assert _check_failures(folder) == [f'FAIL {BASELINE_CELLS_CHECK}']


def test_check_recomputes_the_medians(toy, tmp_path, monkeypatch):
    """check_cluster_split.py recomputes the json medians from the npz: a
    job that took a json whose medians are not its npz's (two clusters'
    swapped; the job's own median check off) flips the low-quality flags,
    and the check fails its label files, though the allocation follows
    those jsons."""
    labels = _labels_copy(toy, tmp_path, 'swapped_medians')
    _swap_medians(labels, '23_batch0', 2, 3)
    monkeypatch.setattr(css, '_close', lambda a, b, rtol=None: True)
    out = _copy_tok(toy, tmp_path / 'tok')
    _run(toy, out, labels=labels)
    flags = {int(r['cluster']): r['low_quality']
             for r in _read_tsv(_paths(out)['clusters'])
             if r['section'] == '23_batch0'}
    assert (flags[2], flags[3]) == ('false', 'true')
    assert _check_failures(out) == [
        f'FAIL {LABEL_FILES_CHECK} (not: [\'23_batch0: the json medians are '
        "not those of the npz'])"]


# ---------------------------------------------------- the job script

def test_python_310_and_lsf(toy, tmp_path):
    """Both scripts and this test parse as Python 3.10 (the farm's); the job
    script has the farm22 settings, passes only options the job has, and
    runs the job (dry run: its output folder stays empty) with the settings
    of its environment variables."""
    for path in (SCRIPT, CHECKER, Path(__file__)):
        ast.parse(path.read_text(), feature_version=(3, 10))
    subprocess.run(['bash', '-n', str(LSF)], check=True)
    text = LSF.read_text()
    for line in ('#BSUB -G team361', '#BSUB -q normal', '#BSUB -n 32',
                 '#BSUB -M 96G', 'select[mem>96G] rusage[mem=96G] '
                 'span[hosts=1]', '#BSUB -W 4:00',
                 '../../logs/data_preparation/cluster_stratified_split/'
                 'cluster_stratified_split_%J.out',
                 'mkdir -p ../../logs/data_preparation/'
                 'cluster_stratified_split',
                 '--workers "${LSB_DJOB_NUMPROC:-32}"',
                 'python cluster_stratified_split.py'):
        assert line in text, line
    options = set(vars(css.parse_args(['--tokenized_data_folder_path', 'x',
                                       '--tokenizer_folder_path', 'y',
                                       '--labels_folder_path', 'z'])))
    code = '\n'.join(line for line in text.splitlines()
                     if not line.lstrip().startswith('#'))
    passed = set(re.findall(r'--([a-z_]+)', code))
    assert passed == options - {'help'}, passed ^ options
    for var in ('CORPUS', 'TOK', 'OUT', 'LABELS', 'PARENT', 'BASELINE',
                'ALPHA', 'MAX_BOOST', 'LOW_QUALITY_RATIO', 'SEED', 'LAYOUTS',
                'OVERWRITE', 'DRY_RUN', 'TERRA_SRC', 'VENV'):
        assert re.search(r'\$\{?' + var + r'\b', code), var
    # run it (bash, from its folder) with a stand-in venv: a dry run (HOME
    # apart from the output folder: libraries may cache there)
    venv = tmp_path / 'venv'
    (venv / 'bin').mkdir(parents=True)
    (venv / 'bin' / 'activate').write_text(
        f'export PATH="{Path(sys.executable).parent}:$PATH"\n')
    home, out = tmp_path / 'home', tmp_path / 'out'
    home.mkdir()
    out.mkdir()
    terra_src = Path(terra.__file__).resolve().parents[1]
    env = {'PATH': '/usr/bin:/bin', 'HOME': str(home),
           'CORPUS': str(toy['corpus']), 'TOK': str(toy['tok']),
           'OUT': str(out), 'LABELS': str(toy['labels']),
           'BASELINE': BASELINE, 'MAX_BOOST': '1.5', 'LAYOUTS': '3x8 2x8',
           'DRY_RUN': '1', 'TERRA_SRC': str(terra_src), 'VENV': str(venv),
           'LSB_DJOB_NUMPROC': '1'}
    result = subprocess.run(['bash', str(LSF)], cwd=DATA_PREPARATION,
                            env=env, capture_output=True, text=True,
                            timeout=600)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[
        -3000:]
    assert '[dry run: nothing written]' in result.stdout
    assert 'train_sub25pct_cs_a0p5_b1p5: 228 rows in 10 sections' in \
        result.stdout
    assert f'TERRA imported from {terra_src}' in result.stdout
    assert not list(out.iterdir())
    # a TERRA_SRC without TERRA
    result = subprocess.run(['bash', str(LSF)], cwd=DATA_PREPARATION,
                            env=dict(env, TERRA_SRC=str(tmp_path)),
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 2 and 'holds no terra package' in \
        result.stderr
