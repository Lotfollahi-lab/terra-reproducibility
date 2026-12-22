"""
Tests of analysis/data_preparation/screen_corpus_sections.py (the corpus quality screen: measure, decide), on
synthetic silver files written with h5py by screen_synthetic_silver.py (fixture R: 86 sections built so that every
rule of decide fires once and the other sections stay keep; fixture D: duplicates across sections; six files with
every X and obs layout for exact metrics) and on 53 real rows of the overlay audit (screen_overlay_audit_fixture.py).

- The keys: golden hash values, count codes, vectorized against Python ints.
- measure: every shard column and per-cell array against a dense numpy reference, the hash blocks against a
  pure-Python-int hash, tiny block sizes give identical shards, empty rows and files without entries in every X
  layout and block size, categorical code -1 of a legacy compound obs, nullable strings, the area column names,
  enumeration (names files, roots, symlinks, subfolders, missing folders, --datasets), every usage error, the
  overwrite guard, section ids and their fallbacks (a file whose X fails included).
- decide: the 86 pinned decisions of fixture R and the 29 of fixture D (reasons included), the 19 pinned section
  pairs, near copies, the overlay audit mapping and refusals (synthetic and real rows), TERRA's panel rule,
  determinism over shard counts and names-file order, shard integrity, failed files, overrides, the composition
  guard, the final-file conditions, --corpus_sections, robust statistics on hand-computed vectors, the report's
  sections against the tables, plots (outlines, legend and tick labels as drawn; their absence without
  matplotlib), Python 3.10 grammar and the LSF scripts (run by bash with a stand-in python: DATASETS refused in an
  array element, DECIDE_ARGS passed on).
- Opt-in: SCREEN_STRESS_DIR=<folder> measures a 1,617,614 x 5,000 file with 400 entries per cell (about 8 GB,
  removed afterwards) in a subprocess; SCREEN_REAL_AUDIT_TSV=<the per-file TSV of audit job 33170> checks the full
  real audit table (set but unreadable: the test fails, it never skips).

Run:
  local:   cd <terra-reproducibility> && PYTHONPATH=<terra>/src python -m pytest analysis/checks/test_screen_corpus_sections.py -q -p no:cacheprovider
  farm22:  from an export $R of review/corpus-screen (git archive), with run_terra_tests.lsf (pytest in an export of
           TERRA_REF; test 9 compares with TERRA's gene panel registry):
    cd /nfs/team361/sb75/terra && git fetch origin && cd "$R/analysis/checks" && mkdir -p ../../logs/checks/run_terra_tests && TERRA_REF=f025864e SCREEN_REAL_AUDIT_TSV=/nfs/team361/sb75/review_exports/corpus_overlay_audit/out/corpus_overlay_audit_33170_sections.tsv PYTEST_ARGS="-q -p no:cacheprovider $PWD/test_screen_corpus_sections.py" bsub < run_terra_tests.lsf
  stress (optional):
    cd "$R/analysis/checks" && mkdir -p <folder> && TERRA_REF=f025864e SCREEN_STRESS_DIR=<folder> PYTEST_ARGS="-q -p no:cacheprovider $PWD/test_screen_corpus_sections.py -k stress" bsub < run_terra_tests.lsf
"""

import argparse
import ast
import builtins
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA_PREPARATION = REPO / 'analysis' / 'data_preparation'
SCRIPT = DATA_PREPARATION / 'screen_corpus_sections.py'
MEASURE_LSF = DATA_PREPARATION / 'screen_corpus_sections_measure.lsf'
DECIDE_LSF = DATA_PREPARATION / 'screen_corpus_sections_decide.lsf'
SILVER_MODULE = HERE / 'screen_synthetic_silver.py'
AUDIT_MODULE = HERE / 'screen_overlay_audit_fixture.py'


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


scs = _load('screen_corpus_sections_under_test', SCRIPT)
sss = _load('screen_synthetic_silver', SILVER_MODULE)
audit_rows_fixture = _load('screen_overlay_audit_fixture', AUDIT_MODULE)

M64 = (1 << 64) - 1
NAN = float('nan')


# ------------------------------------------------------------------------------------------------------ helpers
def run_cli(argv):
    """scs.main in this process: (exit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = scs.main([str(a) for a in argv])
    return code, out.getvalue(), err.getvalue()


def measure_cmd(fx, out, *extra, names=None, roots=None):
    cmd = ['measure', '--out_dir', out, '--token_dict', fx['token_dict'], '--dataset_names',
           *(names or fx['names_files']), '--silver_roots', *(roots or fx['roots']), '--heldout', fx['heldout']]
    return cmd + list(extra)


def measure_r(fx, out, *extra, **kw):
    return measure_cmd(fx, out, '--tile_spacings', '5', *extra, **kw)


def decide_cmd(screen, prefix, *extra, audit=None):
    cmd = ['decide', '--screen_dir', screen, '--out_prefix', prefix]
    cmd += ['--overlay_tsv', audit] if audit else ['--no_overlay_audit']
    return cmd + list(extra)


def read_tsv(path):
    with open(path, newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh, delimiter='\t', quoting=csv.QUOTE_NONE))


def outputs(prefix, name):
    return Path(f'{prefix}_{name}')


def by_section(rows):
    return OrderedDict((r['section'], r) for r in rows)


def g6(v):
    return format(float(v), '.6g')


def is_nan(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def assert_value(name, got, want, rel=1e-12):
    if isinstance(want, bool) or isinstance(got, bool):
        assert got is want or got == want, (name, got, want)
    elif isinstance(want, str) or want is None:
        assert (got or '') == (want or ''), (name, got, want)
    elif isinstance(want, (int, np.integer)) and not isinstance(want, bool):
        assert not is_nan(got) and int(got) == int(want) and float(got) == float(want), (name, got, want)
    else:
        want = float(want)
        if math.isnan(want):
            assert is_nan(got), (name, got, want)
        else:
            assert not is_nan(got), (name, got, want)
            got = float(got)
            assert abs(got - want) <= rel * max(abs(want), 1e-300) or got == want, (name, got, want)


def copy_tree_links(src, dst):
    """A copy of a silver tree whose files are hard links (never modified in place)."""
    shutil.copytree(src, dst, copy_function=os.link)


def py_mix64(z):
    z &= M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def py_gene_key(gene):
    return int.from_bytes(hashlib.blake2b(gene.encode('utf-8'), digest_size=8, person=b'terra-screen-g').digest(),
                          'little')


def py_count_code(x):
    x = float(x)
    assert math.isfinite(x) and x > 0
    if x == math.floor(x) and x < 2.0 ** 63:
        return int(x)
    return struct.unpack('<Q', struct.pack('<d', x))[0] | (1 << 63)


def py_cell_hash(pairs):
    """A.3.6 by Python ints: pairs of (gene id, count); duplicated genes each contribute an entry."""
    total = 0
    for gene, x in pairs:
        total += py_mix64(py_gene_key(gene) ^ py_mix64(py_count_code(x) ^ 0x9E3779B97F4A7C15))
    return py_mix64((total % (1 << 64)) ^ 0xC2B2AE3D27D4EB4F)


def write_names(path, names, header='# names\n'):
    Path(path).write_text(header + '\n'.join(names) + '\n')
    return str(path)


def write_composition(path, rows):
    with open(path, 'w') as fh:
        fh.write('# composition written by the test\n')
        fh.write('section\tN_parent\tn\n')
        for section, n in rows:
            fh.write(f'{section}\t{n}\t0\n')
    return str(path)


def training_cells(fx):
    """section -> kept cells of every training section of a fixture description (all files)."""
    return OrderedDict((s, int(d['kept'].sum())) for s, d in fx['sections'].items() if d['split'] == 'train')


# ------------------------------------------------------------------------------------------------------ fixtures
@pytest.fixture(scope='module')
def fx_r(tmp_path_factory):
    """Fixture R, measured as one shard and decided once with its audit (no overrides, no plots)."""
    base = tmp_path_factory.mktemp('fixture_r')
    fx = sss.build_fixture_r(base / 'data')
    screen = base / 'screen1'
    code, so, se = run_cli(measure_r(fx, screen, '--shard', '0', '--n_shards', '1'))
    assert code == 0, se
    prefix = base / 'decide1' / 'corpus_screen'
    code, so, se = run_cli(decide_cmd(screen, prefix, '--no_plots', audit=fx['audit_tsv']))
    assert code == 0, se
    return SimpleNamespace(fx=fx, base=base, screen=screen, prefix=prefix, stdout=so, stderr=se)


@pytest.fixture(scope='module')
def fx_r3(fx_r):
    """Fixture R measured as three shards."""
    screen = fx_r.base / 'screen3'
    for i in range(3):
        code, so, se = run_cli(measure_r(fx_r.fx, screen, '--shard', i, '--n_shards', 3))
        assert code == 0, se
    return screen


# Fixture D's decide options wherever its duplicate results are pinned. --floor_share_exclude none keeps its
# decisions and pairs as at 8470eb28, so 9110_batch0 (floor share 0.7475) still exercises the few-eligible guard
# (FIX_SPEC N1 (1)); test_floor_share_exclusion_of_fixture_d decides it at the default threshold (N1 (2)).
D_ARGS = ('--max_sections_per_hash', 4, '--floor_share_exclude', 'none')


@pytest.fixture(scope='module')
def fx_d(tmp_path_factory):
    """Fixture D, measured and decided with D_ARGS (--max_sections_per_hash 4, --floor_share_exclude none) and an
    all-clean audit."""
    base = tmp_path_factory.mktemp('fixture_d')
    fx = sss.build_fixture_d(base / 'data')
    screen = base / 'screen'
    code, so, se = run_cli(measure_cmd(fx, screen, '--shard', '0', '--n_shards', '1'))
    assert code == 0, se
    prefix = base / 'decide' / 'corpus_screen'
    code, so, se = run_cli(decide_cmd(screen, prefix, '--no_plots', *D_ARGS, audit=fx['audit_tsv']))
    assert code == 0, se
    return SimpleNamespace(fx=fx, base=base, screen=screen, prefix=prefix, stdout=so, stderr=se)


T2_SETTINGS = argparse.Namespace(hash_min_transcripts=20.0, tile_spacings=5.0, tile_min_cells=3,
                                 dead_tile_factor=0.25, downsample=50000, seed=0, heldout_split={})


@pytest.fixture(scope='module')
def t2(tmp_path_factory):
    """The six exact-metric files: layout -> (path, folder_info, description)."""
    base = tmp_path_factory.mktemp('test2')
    out = OrderedDict()
    for k, layout in enumerate(sss.TEST2_LAYOUTS):
        path = base / 'xft9500' / f'xft9500_batch{k}.h5ad'
        spec = sss.build_test2_file(path, layout)
        info = {'folder': 'xft9500', 'dataset_id': '9500', 'root': str(base), 'file': path.name, 'file_index': k}
        out[layout] = (path, info, spec)
    return out


# ------------------------------------------------------------------------------------------------------ 1. keys
def test_golden_values_and_count_codes():
    assert (scs.PERSON_GENE, scs.PERSON_SECTION) == (b'terra-screen-g', b'terra-screen-s')
    assert (scs.STREAM_COUNT, scs.STREAM_CELL, scs.STREAM_SAMPLE) == (
        0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)
    assert scs.HASH_VERSION == 'blake2b64-splitmix64-cellhash-v1'
    assert scs.METRICS_VERSION == 'screen-metrics-v3'       # FIX_SPEC L: L1-L4 and L12 can change measured values
    assert scs.gene_key('ENSG00000141510') == 0x8078474771beef56 == py_gene_key('ENSG00000141510')
    assert scs.count_code(3) == 3
    assert scs.count_code(2.5) == 0xc004000000000000
    for bad in (-1, 0, float('nan'), float('inf')):
        with pytest.raises(ValueError):
            scs.count_code(bad)
    cell = {'ENSG00000141510': 3, 'ENSG00000012048': 1, 'ENSG00000139618': 2.5}
    assert scs.cell_hash_int(cell) == 0xcac961f9254fd46b == py_cell_hash(cell.items())
    assert py_cell_hash(reversed(list(cell.items()))) == 0xcac961f9254fd46b
    assert scs.section_key('1011_batch12') == 0xc37d4b811f10936a
    rows = np.arange(3, dtype=np.uint64)
    assert scs.sample_keys(rows, '1011_batch12', 0).tolist() == [
        0x67896961922f41e2, 0x41c313898da8970c, 0x3043cc763d4e7f93]
    assert scs.sample_keys(rows, '1011_batch12', 1).tolist() == [
        0x7dc97b7c2788eabf, 0xb1de2476f794cb57, 0xff444288a6da14da]
    # vectorized mix64 against Python ints
    rng = np.random.default_rng(7)
    z = rng.integers(0, 2 ** 63, 10_000, dtype=np.uint64) * np.uint64(2) + rng.integers(0, 2, 10_000, np.uint64)
    got = scs.mix64(z)
    assert got.dtype == np.uint64
    assert got.tolist() == [py_mix64(int(v)) for v in z.tolist()]
    assert scs.mix64(z, xor=12345).tolist() == [scs.mix64_int(int(v) ^ 12345) for v in z.tolist()]
    # count codes: vectorized against scalar, including large and non-integral values
    values = np.concatenate([rng.integers(1, 10_000, 9_000).astype(np.float64), rng.uniform(0.01, 100, 990),
                             [2.0 ** 53 + 2, 2.0 ** 63, 0.1, 1e300, 0.5, 1.0, 2.0 ** 62, 3.75, 1e-300, 2.0 ** 64]])
    codes = scs.count_codes(values)
    assert codes.dtype == np.uint64
    assert codes.tolist() == [scs.count_code(v) for v in values.tolist()] == [py_count_code(v) for v in values]
    with pytest.raises(ValueError):
        scs.count_codes(np.array([1.0, 0.0]))
    # order and float32 / float64 storage do not change a cell hash
    f32 = {g: float(np.float32(x)) for g, x in cell.items()}
    assert scs.cell_hash_int(f32) == 0xcac961f9254fd46b
    assert scs.count_codes(np.array([2.5], np.float32)).tolist() == [0xc004000000000000]


# ---------------------------------------------------------------------------------------------------- 2. exact metrics
def _spacing_bruteforce(points):
    if len(points) < 2:
        return NAN
    d = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(axis=1)))


def _holes(cells):
    occupied = set(cells)
    if not occupied:
        return 0
    xs, ys = [c[0] for c in occupied], [c[1] for c in occupied]
    n = 0
    for x in range(min(xs), max(xs) + 1):
        for y in range(min(ys), max(ys) + 1):
            if (x, y) not in occupied and all(((x + dx, y + dy) in occupied)
                                              for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                n += 1
    return n


def _unit_stats(groups, tx_median, min_cells, factor):
    """Per unit (tile or FOV): cells and np.median tx; the statistics of A.3.4."""
    keys = sorted(groups)
    cells = np.array([len(groups[k]) for k in keys], dtype=np.int64)
    med = np.array([np.median(groups[k]) for k in keys], dtype=np.float64)
    evaluated = cells >= min_cells
    dead = evaluated & (med < factor * tx_median)
    share = float(cells[dead].sum() / cells[evaluated].sum()) if evaluated.any() else NAN
    ratio = float(np.median(cells[dead] / np.median(cells[evaluated]))) if dead.any() else NAN
    return keys, cells, med, int(evaluated.sum()), int(dead.sum()), share, ratio


def t2_reference(spec, vocab, settings):
    """Every A.3.4 metric of a test-2 file from its dense matrix and obs, written from the definitions."""
    X, kept, xy, ids, symbols = spec['X'], spec['kept'], spec['xy'], spec['ids'], spec['symbols']
    layout, obs = spec['layout'], spec['obs']
    n, p = X.shape
    with np.errstate(invalid='ignore'):
        if spec['x_layout'] == 'dense':
            stored = X[X != 0]
        else:
            stored = np.asarray(spec['stored']['data'], dtype=np.float64)
        fin_s = np.isfinite(stored)
        ref = OrderedDict()
        ref['n_obs'], ref['cells'], ref['filter_pass_column'] = n, int(kept.sum()), True
        ref['x_format'] = {'csc': 'csc', 'dense': 'dense'}.get(layout, 'csr')
        ref['x_dtype'] = ('int64' if layout in sss.TEST2_INTEGER else 'float32' if layout == 'csr_float32'
                          else 'float64')
        ref['x_entries'] = int(np.count_nonzero(stored != 0))
        ref['x_noncanonical'] = layout == 'csr_noncanonical'
        ref['x_stored_zeros'] = int(np.count_nonzero(stored == 0))
        ref['x_negative'] = int(np.count_nonzero(stored < 0))
        ref['x_nonfinite'] = int(np.count_nonzero(~fin_s))
        ref['x_noninteger'] = int(np.count_nonzero(fin_s & (stored != np.floor(np.where(fin_s, stored, 0)))))
        ref['x_noninteger_share'] = ref['x_noninteger'] / ref['x_entries']
        # per cell
        fin = np.isfinite(X)
        tx = np.where(fin, X, 0).sum(axis=1)
        tx[(~fin).any(axis=1)] = np.nan
        posall = fin & (X > 0)
        vocab_col = np.array([isinstance(g, str) and g in vocab for g in ids])
        pos = posall & vocab_col[None, :]
        cell = OrderedDict(tx=tx, g_all=posall.sum(axis=1), g=pos.sum(axis=1), vtx=np.where(pos, X, 0).sum(axis=1),
                           s=(pos & (X == 1)).sum(axis=1), kept=kept)
        cell['h'] = np.array([py_cell_hash((ids[c], X[i, c]) for c in np.flatnonzero(pos[i])) for i in range(n)],
                             dtype=np.uint64)
    # genes
    vocab_ids = sorted({g for g, v in zip(ids, vocab_col) if v})
    seen, dup = set(), 0
    for g in ids:
        if isinstance(g, str):
            dup += g in seen
            seen.add(g)
    ref['panel_genes'] = p
    ref['vocab_panel_genes'] = len(vocab_ids)
    ref['duplicate_ensembl_columns'] = dup
    ref['missing_ensembl_columns'] = sum(1 for g in ids if not isinstance(g, str))
    ref['vocab_gene_set_sha256'] = hashlib.sha256('\n'.join(vocab_ids).encode('utf-8')).hexdigest()
    gene_total = np.where(posall & kept[:, None], X, 0).sum(axis=0)
    ref['panel_detected_share'] = np.count_nonzero(gene_total > 0) / p
    txk, gk = tx[kept], cell['g'][kept]
    fin_tx = np.isfinite(txk)
    txf = txk[fin_tx]
    ref['vocab_tx_share'] = cell['vtx'][kept][fin_tx].sum() / txf.sum()
    ref['tx_p10'], ref['tx_median'], ref['tx_p90'] = np.quantile(txf, [0.1, 0.5, 0.9])
    ref['tx_mean'] = txf.mean()
    ref['genes_p10'], ref['genes_median'], ref['genes_p90'] = np.quantile(gk, [0.1, 0.5, 0.9])
    ref['genes_mean'] = gk.mean()
    ref['lt10_share'] = np.mean(gk < 10)
    ref['floor_share'] = np.mean((gk >= 10) & (gk <= 19))
    ref['singleton_share'] = cell['s'][kept].sum() / gk.sum()
    totals, first_symbol = OrderedDict(), {}
    for c in np.flatnonzero(vocab_col):
        totals[ids[c]] = totals.get(ids[c], 0.0) + gene_total[c]
        first_symbol.setdefault(ids[c], symbols[c])
    order = sorted(totals, key=lambda g: (-totals[g], g))
    total = sum(totals.values())
    ref['top1_share'] = totals[order[0]] / total
    ref['top10_share'] = sum(totals[g] for g in order[:10]) / total
    ref['top_genes'] = ','.join(f'{g}/{first_symbol[g]}/{g6(totals[g] / total)}' for g in order[:3])
    ref['tx_per_100_panel_genes'] = 100 * ref['tx_median'] / len(vocab_ids)
    # coordinates and tiles
    ref['coordinates'], ref['spatial_dims'] = 'ok', 2
    xk = xy[kept]
    fxy = np.isfinite(xk).all(axis=1)
    pts = xk[fxy]
    uniq = np.array(sorted({(float(a), float(b)) for a, b in pts}))
    ref['nonfinite_cells'] = int((~fxy).sum())
    ref['zero_xy_cells'] = int(((xk[:, 0] == 0) & (xk[:, 1] == 0)).sum())
    ref['duplicated_xy_cells'] = len(pts) - len(uniq)
    ref['distinct_positions'] = len(uniq)
    ref['degenerate'] = len(uniq) < min(len(pts), max(3, math.ceil(0.05 * len(pts))))
    ref['x_min'], ref['x_max'] = pts[:, 0].min(), pts[:, 0].max()
    ref['y_min'], ref['y_max'] = pts[:, 1].min(), pts[:, 1].max()
    ref['spacing'] = _spacing_bruteforce(uniq)
    size = settings.tile_spacings * ref['spacing']
    ref['tile_size'] = size
    use = fxy & fin_tx
    tiles = {}
    for (x, y), t in zip(xk[use], txk[use]):
        key = (int(math.floor((x - ref['x_min']) / size)), int(math.floor((y - ref['y_min']) / size)))
        tiles.setdefault(key, []).append(t)
    keys, cells, med, n_eval, n_dead, share, ratio = _unit_stats(tiles, ref['tx_median'], settings.tile_min_cells,
                                                                 settings.dead_tile_factor)
    ref['tiles'], ref['tiles_evaluated'], ref['dead_tiles'] = len(keys), n_eval, n_dead
    ref['dead_tile_cell_share'], ref['dead_cell_ratio'] = share, ratio
    ref['interior_holes'] = _holes(keys)
    tile_ref = (keys, cells, med, tiles)
    # FOVs (labels as strings; kept cells with finite tx)
    fov_codes = obs['fov']
    labels = [fov_codes.categories[c] if c >= 0 else None for c in fov_codes.codes]
    fovs = {}
    for i in np.flatnonzero(kept & np.isfinite(tx)):
        if labels[i] is not None:
            fovs.setdefault(labels[i], []).append(tx[i])
    fkeys, fcells, fmed, f_eval, f_dead, f_share, _ = _unit_stats(fovs, ref['tx_median'], settings.tile_min_cells,
                                                                  settings.dead_tile_factor)
    ref['fov_column'], ref['fovs'], ref['fovs_evaluated'], ref['low_fovs'] = 'fov', len(fkeys), f_eval, f_dead
    ref['low_fov_cell_share'] = f_share
    ints = [int(k) for k in fkeys]
    ref['fov_missing_ids'] = max(ints) - min(ints) + 1 - len(set(ints))
    ref['fov_qc_column'], ref['fov_qc_values'], ref['cosmx_id_gap_share'] = '', '', NAN
    # provider transcripts and alignment
    tc = obs['transcript_counts']
    prov = np.array([float(tc.categories[c]) if tc.categories[c] != 'n/a' else np.nan for c in tc.codes])
    pk = prov[kept]
    ref['provider_tx_column'] = 'transcript_counts'
    ref['provider_tx_coverage'] = np.mean(np.isfinite(pk))
    okp = np.isfinite(pk) & (pk > 0) & fin_tx
    ref['provider_tx_ratio'] = np.median(txk[okp] / pk[okp])
    both = np.isfinite(pk) & fin_tx
    assert both.sum() >= 100
    a, b = txk[both], pk[both]
    ref['provider_exceed_share'] = np.mean(a > b * (1 + 1e-9) + 1e-9)
    from scipy.stats import rankdata
    ref['provider_spearman'] = np.corrcoef(rankdata(a), rankdata(b))[0, 1]
    ng = np.asarray(obs['n_genes'], dtype=np.float64)[kept]
    ref['n_genes_below_share'] = np.mean(ng < cell['g_all'][kept])
    orig = np.asarray(obs['original_cell_id'], dtype=object)
    index = np.asarray(spec['obs_index'], dtype=object)
    ref['original_id_match_share'] = np.mean((orig == index)[kept])
    ref['neg_control_columns'] = ref['other_control_columns'] = ref['control_denominator'] = ''
    for c in ('ctl_cells', 'ctl_tx_sum', 'ctl_neg_sum', 'ctl_other_sum', 'neg_control_share', 'other_control_share'):
        ref[c] = NAN
    # area
    area = np.asarray(obs['cell_area'], dtype=np.float64)
    ar = area[kept]
    fa = np.isfinite(ar)
    af = ar[fa]
    ref['area_column'] = 'cell_area'
    ref['area_coverage'] = np.mean(fa)
    ref['area_median'] = np.median(af[af > 0])
    ref['area_tiny_share'] = np.mean(af < 0.25 * ref['area_median'])
    ref['area_huge_share'] = np.mean(af > 4 * ref['area_median'])
    ref['area_nonpositive_share'] = np.mean(af <= 0)
    okd = fin_tx & fa & (np.where(fa, ar, 0) > 0)
    ref['area_cells'] = int(okd.sum())
    ref['area_tx_sum'] = txk[okd].sum()
    ref['area_sum'] = ar[okd].sum()
    ref['tx_per_area'] = ref['area_tx_sum'] / ref['area_sum']
    ref['density_median'] = np.median(txk[okd] / ar[okd])
    nuc = np.asarray(obs['nucleus_area'], dtype=np.float64)
    okn = kept & np.isfinite(nuc) & np.isfinite(area) & (np.where(np.isfinite(area), area, 0) > 0)
    ref['nucleus_cell_area_ratio'] = np.median(nuc[okn] / area[okn])
    ref['segmentation_methods'] = ''
    # hashes
    eligible = kept & (cell['vtx'] >= settings.hash_min_transcripts)
    hu, hm = np.unique(cell['h'][eligible], return_counts=True)
    ref['hash_eligible'], ref['hash_unique'] = int(eligible.sum()), len(hu)
    ref['hash_repeats'] = int(eligible.sum()) - len(hu)
    seen, same = set(), 0
    for i in np.flatnonzero(eligible & np.isfinite(xy).all(axis=1)):
        key = (int(cell['h'][i]), float(xy[i, 0]), float(xy[i, 1]))
        same += key in seen
        seen.add(key)
    ref['hash_repeats_same_xy'] = same
    ref['chance_rate'] = (ref['hash_repeats'] - same) / ref['hash_eligible']
    ref['downsample_cells'] = int(fxy.sum())
    notes = {'provider_column_nonnumeric:transcript_counts'}
    if layout == 'csr':
        notes.add('read_failed:uns_tissue')
    if layout == 'csr_noncanonical':
        notes.update({'x_noncanonical', f"x_stored_zeros:{ref['x_stored_zeros']}"})
    return ref, cell, (hu.astype(np.uint64), hm), notes, tile_ref


def test_exact_metrics_against_dense_reference(t2):
    vocab = frozenset(sss.test2_vocab())
    saw_even_tile = False
    for k, (layout, (path, info, spec)) in enumerate(t2.items()):
        result = scs.measure_file(str(path), info, vocab, T2_SETTINGS)
        row, arrays = result['row'], result['arrays']
        assert row['status'] == 'ok', (layout, row['error'])
        ref, cell, (hu, hm), notes, (tkeys, tcells, tmed, tiles) = t2_reference(spec, vocab, T2_SETTINGS)
        # identity
        assert (row['section'], row['section_source'], row['section_note']) == (f'9500_batch{k}', 'cell_id', '')
        assert (row['dataset_id'], row['split'], row['folder'], row['file'], row['file_index']) == (
            '9500', 'train', 'xft9500', path.name, k)
        assert (row['uns_dataset_id'], row['uns_batch'], row['species'], row['condition']) == (
            '9500', f'batch{k}', 'human', 'healthy')
        assert row['assay'] == 'xenium'
        assert row['tissue'] == ('' if layout == 'csr' else 'skin')
        for name, want in ref.items():
            assert_value(f'{layout}:{name}', row[name], want)
        assert set(filter(None, row['notes'].split(';'))) == notes, (layout, row['notes'])
        covered = set(ref) | {'section', 'section_source', 'section_note', 'dataset_id', 'folder',
                              'folder_dataset_id', 'file', 'file_index', 'root', 'split', 'status', 'error',
                              'uns_dataset_id', 'uns_batch', 'assay', 'tissue', 'species', 'condition', 'seconds',
                              'max_rss_mb', 'notes'}
        assert covered == set(scs.SHARD_COLUMNS), set(scs.SHARD_COLUMNS) - covered
        # per-cell arrays, element by element
        for name in ('tx', 'g_all', 'g', 'vtx', 's', 'kept'):
            np.testing.assert_array_equal(arrays[name], cell[name], err_msg=f'{layout}:{name}')
        assert arrays['h'].dtype == np.uint64
        # hashes of the cells with pos entries; cells without any have the hash of an empty sum
        np.testing.assert_array_equal(arrays['h'], cell['h'], err_msg=f'{layout}:h')
        block = arrays['block']
        assert block['hashes'].dtype == np.uint64
        assert block['hashes'].tolist() == hu.tolist()
        assert block['hash_mult'].tolist() == hm.tolist()
        # tiles as saved, and the histograms
        assert list(zip(block['tile_ix'].tolist(), block['tile_iy'].tolist())) == tkeys
        assert block['tile_cells'].tolist() == tcells.tolist()
        np.testing.assert_array_equal(block['tile_median_tx'], tmed)
        for q, col in ((0.1, 'tx_p10'), (0.5, 'tx_median'), (0.9, 'tx_p90')):
            assert_value(col, scs.hist_quantile(block['txh_values'], block['txh_counts'], q), row[col])
        for q, col in ((0.1, 'genes_p10'), (0.5, 'genes_median'), (0.9, 'genes_p90')):
            assert_value(col, scs.hist_quantile(block['gh_values'], block['gh_counts'], q), row[col])
        # a tile with an even number of cells whose two middle tx differ (the median of an even run)
        for values in tiles.values():
            t = sorted(values)
            if len(t) % 2 == 0 and t[len(t) // 2 - 1] != t[len(t) // 2]:
                saw_even_tile = True
    assert saw_even_tile
    # hist_quantile equals np.quantile on random samples
    rng = np.random.default_rng(3)
    for _ in range(300):
        v = rng.integers(0, 30, rng.integers(1, 60)).astype(float)
        u, c = np.unique(v, return_counts=True)
        for q in (0.0, 0.1, 0.37, 0.5, 0.9, 1.0):
            assert math.isclose(scs.hist_quantile(u, c, q), float(np.quantile(v, q)), rel_tol=0, abs_tol=1e-12)


# ------------------------------------------------------------------------------------------------------ 3. tiny blocks
def _shard_files(screen):
    shards = Path(screen) / 'shards'
    tsvs = sorted(shards.glob('*_sections.tsv'))
    npzs = sorted(shards.glob('*.npz'))
    assert len(tsvs) == len(npzs) == 1
    return tsvs[0], npzs[0]


def _tsv_without_timing(path):
    rows = read_tsv(path)
    for r in rows:
        r.pop('seconds')
        r.pop('max_rss_mb')
    return rows


def test_tiny_blocks_give_identical_results(fx_r, t2, tmp_path, monkeypatch):
    vocab = frozenset(sss.test2_vocab())
    default = {layout: scs.measure_file(str(path), info, vocab, T2_SETTINGS) for layout, (path, info, _) in t2.items()}
    monkeypatch.setattr(scs, 'NNZ_BLOCK', 7)
    monkeypatch.setattr(scs, 'DENSE_BLOCK_VALUES', 1)
    monkeypatch.setattr(scs, 'ID_CHUNK', 5)
    for layout, (path, info, _) in t2.items():
        tiny = scs.measure_file(str(path), info, vocab, T2_SETTINGS)
        a, b = default[layout], tiny
        for c in scs.SHARD_COLUMNS:
            if c in scs.TIMING_COLUMNS:
                continue
            va, vb = a['row'][c], b['row'][c]
            assert (is_nan(va) and is_nan(vb)) or va == vb, (layout, c, va, vb)
        for name in ('tx', 'g_all', 'g', 'vtx', 's', 'h', 'kept'):
            np.testing.assert_array_equal(a['arrays'][name], b['arrays'][name])
        for name, arr in a['arrays']['block'].items():
            if isinstance(arr, np.ndarray):
                np.testing.assert_array_equal(arr, b['arrays']['block'][name], err_msg=f'{layout}:{name}')
    # every fixture R row is longer than a block; 9001_batch3's rows (non-canonical) straddle block edges
    for s, d in fx_r.fx['sections'].items():
        nnz = np.count_nonzero(d['X'], axis=1)
        assert nnz.min() > 7, s
    screen = tmp_path / 'tiny'
    code, so, se = run_cli(measure_r(fx_r.fx, screen, '--shard', '0', '--n_shards', '1'))
    assert code == 0, se
    record = json.loads((screen / 'shards' / 'shard000of001.json').read_text())
    assert record['run_settings']['nnz_block'] == 7 and record['run_settings']['dense_block_values'] == 1
    t_default, n_default = _shard_files(fx_r.screen)
    t_tiny, n_tiny = _shard_files(screen)
    assert _tsv_without_timing(t_default) == _tsv_without_timing(t_tiny)
    with np.load(n_default) as za, np.load(n_tiny) as zb:
        assert sorted(za.files) == sorted(zb.files)
        for name in za.files:
            np.testing.assert_array_equal(za[name], zb[name], err_msg=name)
            assert za[name].dtype == zb[name].dtype


# ------------------------------------------------------------------- 3b. readers and empty blocks (FIX_SPEC L1-L4, L12)
RD_P = 12
RD_IDS = sss.panel_ids(96, 10) + sss.panel_ids(96, 2, prefix='ENSG8')    # 10 vocabulary ids, then 2 outside it
RD_VOCAB = frozenset(sss.panel_ids(96, 10))
RD_SETTINGS = argparse.Namespace(hash_min_transcripts=2.0, tile_spacings=5.0, tile_min_cells=3, dead_tile_factor=0.25,
                                 downsample=50000, seed=0, heldout_split={})


def _reader_file(path, X, obs=None, k=0, uns_batch=None, ensembl_ids=None, x_layout='csr', obs_layout='group'):
    """A small silver file of dataset 9600 (cell ids 9600_batch<k>_<i> unless `obs` is given; uns batch<k> unless
    uns_batch) and its folder_info."""
    n = X.shape[0]
    obs = OrderedDict(cell_id=[f'9600_batch{k}_{i}' for i in range(n)]) if obs is None else obs
    sss.write_h5ad(str(path), X, RD_IDS if ensembl_ids is None else ensembl_ids, obs=obs,
                   spatial=np.c_[np.arange(n) % 5, np.arange(n) // 5].astype(float),
                   uns={'dataset_id': '9600', 'batch': uns_batch or f'batch{k}', 'assay': 'xenium'},
                   x_layout=x_layout, obs_layout=obs_layout)
    return {'folder': path.parent.name, 'dataset_id': '9600', 'root': str(path.parent.parent), 'file': path.name,
            'file_index': k}


def _measure_quiet(path, info):
    with contextlib.redirect_stderr(io.StringIO()):        # a failed file prints its traceback
        return scs.measure_file(str(path), info, RD_VOCAB, RD_SETTINGS)


def _cells_reference(X, ids, vocab):
    """tx, g_all, g, vtx, s and h of every row of a dense integer matrix (A.3.3); h by Python ints."""
    posall = X > 0
    pos = posall & np.array([g in vocab for g in ids])[None, :]
    return OrderedDict(
        tx=X.sum(axis=1).astype(np.float64), g_all=posall.sum(axis=1), g=pos.sum(axis=1),
        vtx=np.where(pos, X, 0).sum(axis=1).astype(np.float64), s=(pos & (X == 1)).sum(axis=1),
        h=np.array([py_cell_hash((ids[c], X[i, c]) for c in np.flatnonzero(pos[i])) for i in range(len(X))],
                   dtype=np.uint64))


def _assert_same_row(a, b, skip=(), where=''):
    """Two shard rows hold the same values (NaN equals NaN), timing and `skip` columns aside."""
    for c in scs.SHARD_COLUMNS:
        if c in scs.TIMING_COLUMNS or c in skip:
            continue
        assert (is_nan(a[c]) and is_nan(b[c])) or a[c] == b[c], (where, c, a[c], b[c])


def _empty_rows_matrix():
    """Rows 0, 2-3 and 7-9 are empty: first, right after rows longer than a block of 3 (rows 1, 4 and 6) and at the
    end. Entries in the non-vocabulary columns 10 and 11, and singleton counts."""
    X = np.zeros((10, RD_P), dtype=np.int64)
    X[1, :6] = [1, 2, 1, 3, 1, 2]
    X[4, :7] = 2
    X[4, 10] = 5
    X[5, 0] = 1
    X[6, [3, 5, 7, 9, 11]] = [1, 1, 4, 1, 2]
    return X


@pytest.mark.parametrize('nnz_block,dense_values', [(1, 1), (3, 2 * RD_P), (7, 1), (4_000_000, 4_000_000)])
def test_empty_rows_and_blocks_without_entries(tmp_path, monkeypatch, nnz_block, dense_values):
    """FIX_SPEC L1 (measure-reader-1 = measure-metrics-1): a row block without stored entries no longer fails the
    file (np.bincount of an empty input is int64, and NaN cannot be assigned into it). CSR, CSC and dense X with
    empty rows first, right after rows longer than a block and at the end (dense: one-row blocks, or two-row blocks
    of which rows 2-3 and 8-9 are all zero), and the same layouts without any stored entry (nnz = 0): every per-cell
    array equals the dense reference, and every row value equals the CSC file's (CSC adds with np.add.at and never
    had the defect)."""
    monkeypatch.setattr(scs, 'NNZ_BLOCK', nnz_block)
    monkeypatch.setattr(scs, 'DENSE_BLOCK_VALUES', dense_values)
    rows = OrderedDict()
    for name, X in (('rows', _empty_rows_matrix()), ('no_entries', np.zeros((4, RD_P), dtype=np.int64))):
        ref = _cells_reference(X, RD_IDS, RD_VOCAB)
        for layout in ('csc', 'csr', 'dense'):
            path = tmp_path / f'{name}_{layout}' / 'xft9600' / 'xft9600_batch0.h5ad'
            res = _measure_quiet(path, _reader_file(path, X, x_layout=layout))
            row = res['row']
            assert row['status'] == 'ok', (name, layout, row['error'])
            for a in ('tx', 'g_all', 'g', 'vtx', 's', 'h'):
                np.testing.assert_array_equal(res['arrays'][a], ref[a], err_msg=f'{name}:{layout}:{a}')
            if layout != 'csc':
                _assert_same_row(row, rows[(name, 'csc')], skip=('root', 'x_format'), where=(name, layout))
            rows[(name, layout)] = row
    r = rows[('rows', 'csr')]
    assert (r['cells'], r['x_entries'], r['tx_mean'], r['genes_mean'], r['tx_median']) == (10, 20, 3.9, 1.8, 0.0)
    r = rows[('no_entries', 'csr')]
    assert (r['cells'], r['x_entries'], r['tx_median'], r['genes_median'], r['hash_eligible']) == (4, 0, 0.0, 0.0, 0)
    assert (r['panel_detected_share'], r['top_genes']) == (0.0, '') and is_nan(r['vocab_tx_share'])


def test_compound_categorical_code_minus_one_is_missing(tmp_path):
    """FIX_SPEC L2 (measure-reader-2): in a legacy compound obs (anndata < 0.7), categorical code -1 is missing, as
    anndata reads it (NaN), and no longer the last category. filter_pass: a missing value is not 1, so its row is
    not a cell (TERRA's filter_cells); a text column counts no value there; a numeric QC column has NaN there. The
    same columns in a group obs give the same row (that branch masked -1 already).
    count_genes_per_cell.py:90 has the same defect; SPEC 0.1 keeps that file unchanged, so the screen reads with its
    own _read_column."""
    n = 12
    X = np.random.default_rng(5).integers(1, 4, size=(n, RD_P)).astype(np.int64)
    fp = [1] * n
    fp[3], fp[7], fp[8] = 0, -1, -1
    seg = [0, 1] * (n // 2)
    seg[1], seg[4] = -1, -1
    tc = [0, 1, 1] * (n // 3)
    tc[5] = -1
    rows = OrderedDict()
    for layout in ('compound', 'group'):
        obs = OrderedDict(cell_id=[f'9600_batch0_{i}' for i in range(n)], filter_pass=sss.Categorical([0, 1], fp),
                          segmentation_method=sss.Categorical(['boundary', 'nucleus'], seg),
                          transcript_counts=sss.Categorical(['50', '70'], tc))
        path = tmp_path / layout / 'xft9600' / 'xft9600_batch0.h5ad'
        rows[layout] = _measure_quiet(path, _reader_file(path, X, obs=obs, obs_layout=layout))
    kept = np.array([c == 1 for c in fp])
    res = rows['compound']
    r = res['row']
    assert (r['status'], r['filter_pass_column'], r['cells']) == ('ok', True, 9)
    np.testing.assert_array_equal(res['arrays']['kept'], kept)
    seg_kept = Counter(['boundary', 'nucleus'][c] for c, k in zip(seg, kept) if k and c >= 0)
    assert seg_kept == Counter(boundary=4, nucleus=3)
    assert r['segmentation_methods'] == 'boundary:4,nucleus:3'
    assert r['provider_tx_column'] == 'transcript_counts' and r['provider_tx_coverage'] == pytest.approx(8 / 9)
    _assert_same_row(r, rows['group']['row'], skip=('root',), where='compound vs group')
    np.testing.assert_array_equal(rows['group']['arrays']['kept'], kept)


def _nullable_strings(path, frame, name, values):
    """Rewrite column `name` of obs / var as anndata's nullable-string-array: 'values' (None written as '') and
    'mask' (True = missing)."""
    import h5py
    with h5py.File(path, 'a') as f:
        del f[frame][name]
        g = f[frame].create_group(name)
        g.attrs['encoding-type'] = 'nullable-string-array'
        g.attrs['encoding-version'] = '0.1.0'
        v = g.create_dataset('values', data=np.array(['' if x is None else x for x in values], dtype=object),
                             dtype=h5py.string_dtype('utf-8'))
        v.attrs['encoding-type'] = 'string-array'
        v.attrs['encoding-version'] = '0.2.0'
        m = g.create_dataset('mask', data=np.array([x is None for x in values], dtype=bool))
        m.attrs['encoding-type'] = 'array'
        m.attrs['encoding-version'] = '0.2.0'


def test_nullable_string_columns_read_as_text(tmp_path):
    """FIX_SPEC L3 (measure-reader-3): anndata's nullable-string-array (written when pandas infers strings, the
    pandas 3 default) reads as str with the masked entries missing, no longer as bytes. var/ensembl_id gave 0
    vocabulary genes without a note, obs/cell_id failed the file, and a text QC column held bytes. The file now
    equals the same columns written as a string array and categoricals with code -1."""
    n = 30
    X = np.random.default_rng(6).integers(0, 4, size=(n, RD_P)).astype(np.int64)
    ens = list(RD_IDS)
    ens[2] = None                                          # one column without an id
    cell_ids = [f'9600_batch0_{i}' for i in range(n)]
    seg = ['nucleus' if i % 3 == 0 else 'boundary' for i in range(n)]
    seg[4] = None
    rows = OrderedDict()
    for kind in ('plain', 'nullable'):
        obs = OrderedDict(cell_id=list(cell_ids), segmentation_method=sss.categorical_of(seg))
        path = tmp_path / kind / 'xft9600' / 'xft9600_batch0.h5ad'
        info = _reader_file(path, X, obs=obs, ensembl_ids=ens)
        if kind == 'nullable':
            _nullable_strings(path, 'var', 'ensembl_id', ens)
            _nullable_strings(path, 'obs', 'cell_id', cell_ids)
            _nullable_strings(path, 'obs', 'segmentation_method', seg)
        rows[kind] = _measure_quiet(path, info)['row']
    r = rows['nullable']
    assert (r['status'], r['section'], r['section_source']) == ('ok', '9600_batch0', 'cell_id'), r['error']
    assert (r['panel_genes'], r['vocab_panel_genes'], r['missing_ensembl_columns']) == (12, 9, 1)
    pos = (X > 0) & np.array([g in RD_VOCAB for g in ens])[None, :]
    assert r['genes_median'] == float(np.median(pos.sum(axis=1)))
    assert r['segmentation_methods'] == 'boundary:19,nucleus:10'
    _assert_same_row(r, rows['plain'], skip=('root',), where='nullable vs plain')


def test_failed_file_takes_its_section_from_readable_cell_ids(tmp_path):
    """FIX_SPEC L4 (measure-reader-4): X is read before obs, so a file whose X failed took its section from uns,
    never from its cell ids (A.3.5 puts the cell ids first). The fallback now reads the cell ids with the checks of
    A.3.2 (the length only when X gave n_obs) and the kept rows of filter_pass; ids that fail the checks leave the
    uns and file-name fallbacks as before."""
    import h5py
    n = 10
    X = np.ones((n, RD_P), dtype=np.int64)

    def failed(name, change, obs=None):
        path = tmp_path / name / 'xft9600' / 'xft9600_batch5.h5ad'
        info = _reader_file(path, X, obs=obs, k=5, uns_batch='batch7')
        with h5py.File(path, 'a') as f:
            if change == 'no_x':
                del f['X']
            elif change == 'no_shape':
                del f['X'].attrs['shape']
            elif change == 'short_indptr':                 # X fails after the cell ids are read
                ip = f['X']['indptr'][...]
                del f['X']['indptr']
                f['X'].create_dataset('indptr', data=ip[:-1])
            elif change == 'short_ids':                    # X readable, n_obs known: the ids have one value less
                ids = [x.decode() for x in f['obs']['cell_id'][...]]
                del f['obs']['cell_id']
                f['obs'].create_dataset('cell_id', data=np.array(ids[:-1], dtype=object),
                                        dtype=h5py.string_dtype('utf-8'))
        row = _measure_quiet(path, info)['row']
        assert row['status'] == 'error', (name, row)
        return row['section'], row['section_source'], row['section_note'], row['notes']

    from_ids = ('9600_batch5', 'cell_id', '', 'section_id_mismatch:uns=9600_batch7')
    from_uns = ('9600_batch7', 'uns', '', 'section_id_mismatch:file=9600_batch5')
    assert failed('no_x', 'no_x') == from_ids
    assert failed('no_shape', 'no_shape') == from_ids
    assert failed('short_indptr', 'short_indptr') == from_ids                  # as before the fix
    assert failed('no_cell_id', 'no_x', obs=OrderedDict(other=np.arange(n))) == from_uns
    assert failed('int_ids', 'no_x', obs=OrderedDict(cell_id=np.arange(n))) == from_uns
    none_ids = [f'9600_batch5_{i}' for i in range(n)]
    none_ids[3] = None
    assert failed('none_id', 'no_x', obs=OrderedDict(cell_id=sss.categorical_of(none_ids))) == from_uns
    assert failed('short_ids', 'short_ids') == from_uns
    # two prefixes: filter_pass keeps only the 9600_batch5 rows, as A.3.5 takes the kept rows' ids
    two = [f'9600_batch5_{i}' for i in range(6)] + [f'9600_batch6_{i}' for i in range(4)]
    keep = np.array([1] * 6 + [0] * 4, dtype=np.int64)
    assert failed('kept', 'no_x', obs=OrderedDict(cell_id=two, filter_pass=keep)) == from_ids
    assert failed('all_rows', 'no_x', obs=OrderedDict(cell_id=two)) == (
        '9600_batch5', 'cell_id', 'several_ids:9600_batch5,9600_batch6', 'section_id_mismatch:uns=9600_batch7')


def test_area_columns_by_exact_name(tmp_path):
    """FIX_SPEC L12 (r2-real-measure-semantics-4, tests-mutation-9): the cell area is the first of cell_area,
    Area.um2, Area, area (dataset 80's lower-case column) and volume that obs holds, by exact name: AREA is none.
    Each column gets its own values, so area_median says which one was read."""
    n = 40
    rng = np.random.default_rng(8)
    X = rng.integers(1, 5, size=(n, RD_P)).astype(np.int64)
    area = np.round(rng.uniform(20, 200, n), 3)
    cases = [(('Area',), 'Area'), (('volume',), 'volume'), (('area',), 'area'), (('AREA',), ''),
             (('area', 'volume'), 'area'), (('volume', 'area', 'Area'), 'Area'), (('Area', 'Area.um2'), 'Area.um2'),
             (('volume', 'area', 'Area', 'Area.um2', 'cell_area'), 'cell_area')]
    for k, (columns, want) in enumerate(cases):
        obs = OrderedDict(cell_id=[f'9600_batch{k}_{i}' for i in range(n)])
        for j, c in enumerate(columns):
            obs[c] = area * (j + 1)
        path = tmp_path / 'xft9600' / f'xft9600_batch{k}.h5ad'
        row = _measure_quiet(path, _reader_file(path, X, obs=obs, k=k))['row']
        assert (row['status'], row['area_column']) == ('ok', want), (columns, row['area_column'])
        if want:
            values = area * (columns.index(want) + 1)
            assert row['area_median'] == float(np.median(values)), columns
            assert row['tx_per_area'] == pytest.approx(X.sum() / values.sum(), rel=1e-12), columns
        else:
            assert is_nan(row['area_median']) and is_nan(row['tx_per_area']) and row['area_column'] == ''


# ------------------------------------------------------------------------------------------------------ 4. enumeration
def _single_record(screen):
    records = sorted((Path(screen) / 'shards').glob('*.json'))
    assert len(records) == 1, records
    return json.loads(records[0].read_text())


def test_enumeration_roots_datasets_usage_and_overwrite_guard(fx_r, tmp_path, monkeypatch):
    fx = fx_r.fx
    root_a, root_b = fx['roots']
    names, cohorts = scs.read_names(fx['names_files'])
    late = ['xfx9041', 'xfx9050-s1']                      # only in the second names file
    assert names == [n for n in fx['names'] if n not in late] + late
    assert cohorts == ['hst_corpus_fixture']
    assert len(names) == 17 and len(set(names)) == 17
    folders = {f['folder']: f for f in scs.locate_folders(names, fx['roots'])}
    assert folders['xfx9007']['root'] == root_a and folders['xfx9007']['also_in'] == [root_b]
    assert folders['xfx9006']['root'] == root_b and folders['xfx9006']['also_in'] == []
    assert all(f['status'] == 'ok' for f in folders.values())
    assert [f['file'] for f in folders['xfx9050-s2']['files']] == [
        'xfx9050-s2_batch1.h5ad', 'xfx9050-s2_batch2.h5ad', 'xfx9050-s2_batch3.h5ad', 'xfx9050-s2_batch4.h5ad',
        'xfx9050_part2.h5ad']
    # a symlinked folder (realpath recorded), a file in a subfolder, an absent folder
    root_c = tmp_path / 'rootC'
    real = tmp_path / 'elsewhere' / 'real9061'
    real.mkdir(parents=True)
    shutil.copy(Path(root_a) / 'xfx9005' / 'xfx9005_batch0.h5ad', real / 'xfx9061_batch0.h5ad')
    root_c.mkdir()
    os.symlink(real, root_c / 'xfx9061')
    (root_c / 'xfx9062' / 'sub').mkdir(parents=True)
    shutil.copy(Path(root_a) / 'xfx9012' / 'xfx9012_batch0.h5ad', root_c / 'xfx9062' / 'sub' / 'xfx9062_batch0.h5ad')
    names_c = write_names(tmp_path / 'names_c.txt', ['xfx9061', 'xfx9062', 'xfx9063'])
    located = scs.locate_folders(['xfx9061', 'xfx9062', 'xfx9063'], [str(root_c)])
    assert located[0]['realpath'] == os.path.realpath(real) and located[0]['path'] == str(root_c / 'xfx9061')
    assert [f['file'] for f in located[1]['files']] == ['sub/xfx9062_batch0.h5ad']
    assert 'files_below_top_level' in located[1]['notes']
    assert located[2]['status'] == 'missing'
    screen = tmp_path / 'screen_c'
    code, so, se = run_cli(measure_cmd(fx, screen, '--shard', 0, '--n_shards', 1, names=[names_c], roots=[root_c]))
    assert code == 1, se
    rows = read_tsv(screen / 'shards' / 'shard000of001_sections.tsv')
    assert [r['status'] for r in rows] == ['ok', 'ok', 'missing']
    assert {k for k, v in rows[2].items() if v != ''} == {'folder', 'folder_dataset_id', 'status'}
    record = _single_record(screen)
    assert record['status'] == 'failed' and record['counts']['folders_missing'] == 1
    assert record['folders'][0]['realpath'] == os.path.realpath(real)
    assert 'files_below_top_level' in record['folders'][1]['notes']
    # --datasets by folder name and by dataset id (names-file order)
    code, so, se = run_cli(measure_r(fx, tmp_path / 'ds_name', '--datasets', 'xfx9005'))
    assert code == 0, se
    record = _single_record(tmp_path / 'ds_name')
    assert record['shard_id'].startswith('datasets_') and [f['folder'] for f in record['folders']] == ['xfx9005']
    code, so, se = run_cli(measure_r(fx, tmp_path / 'ds_id', '--datasets', '9050'))
    assert code == 0, se
    assert [f['folder'] for f in _single_record(tmp_path / 'ds_id')['folders']] == ['xfx9050-s2', 'xfx9050-s1']
    # usage errors exit 2
    heldout_variants = {
        'no_val': "TEST_BATCH_IDS = ['9001_batch9']\n",
        'both': "VAL_BATCH_IDS = ['9041_batch0']\nTEST_BATCH_IDS = ['9041_batch0']\n",
        'outside': "VAL_BATCH_IDS = ['9041_batch0']\nTEST_BATCH_IDS = ['9001_batch9']\n"
                   "EXTRA_TEST_BATCH_IDS = ['9001_batch8']\n"}
    bad_heldout = {}
    for key, text in heldout_variants.items():
        bad_heldout[key] = tmp_path / f'heldout_{key}.py'
        bad_heldout[key].write_text(text)
    bad_names = write_names(tmp_path / 'names_bad.txt', ['xfx9005', 'nodigits'])
    usage = [
        ['--shard', 0, '--n_shards', 1, '--datasets', 'xfx9005'],
        ['--shard', 0],
        ['--n_shards', 3],
        ['--shard', 3, '--n_shards', 3],
        ['--shard', -1, '--n_shards', 3],
        ['--shard', 17, '--n_shards', 18],                 # an empty shard
        ['--datasets', 'xfx9999'],
        ['--datasets', '9999'],
        ['--datasets', ','],
        ['--expect_folders', 158],
        ['--tile_spacings', 0],
    ]
    for k, extra in enumerate(usage):
        code, so, se = run_cli(measure_r(fx, tmp_path / f'usage{k}', *extra))
        assert code == 2, (extra, se)
        assert not (tmp_path / f'usage{k}' / 'shards').exists(), extra
    for key, path in bad_heldout.items():
        cmd = measure_r(fx, tmp_path / f'usage_h_{key}', '--datasets', 'xfx9005')
        cmd[cmd.index('--heldout') + 1] = str(path)
        code, so, se = run_cli(cmd)
        assert code == 2, (key, se)
    for flag, value in (('--heldout', tmp_path / 'absent.py'), ('--token_dict', tmp_path / 'absent.pkl'),
                        ('--dataset_names', tmp_path / 'absent.txt')):
        cmd = measure_r(fx, tmp_path / 'usage_absent', '--datasets', 'xfx9005')
        i = cmd.index(flag)
        cmd[i + 1] = str(value)
        if flag == '--dataset_names':
            del cmd[i + 2]                                   # the second names file
        code, so, se = run_cli(cmd)
        assert code == 2, (flag, se)
    code, so, se = run_cli(measure_r(fx, tmp_path / 'usage_names', '--datasets', 'xfx9005', names=[bad_names]))
    assert code == 2, se
    code, so, se = run_cli(['measure', '--out_dir', tmp_path / 'x'])           # argparse: --token_dict missing
    assert code == 2
    # decide usage errors exit 2
    prefix = tmp_path / 'usage_decide' / 'p'
    for extra in (['--guard_sign_off', 'nokind'], ['--guard_sign_off', 'planet=mars'],
                  ['--allow_failed_files'], ['--max_plots', -1]):
        code, so, se = run_cli(decide_cmd(fx_r.screen, prefix, *extra, audit=fx['audit_tsv']))
        assert code == 2, (extra, se)
    code, so, se = run_cli(['decide', '--screen_dir', fx_r.screen, '--out_prefix', prefix])
    assert code == 2                                          # neither --overlay_tsv nor --no_overlay_audit
    code, so, se = run_cli(['decide', '--screen_dir', fx_r.screen, '--out_prefix', prefix, '--overlay_tsv',
                            fx['audit_tsv'], '--no_overlay_audit'])
    assert code == 2                                          # both
    assert not prefix.parent.exists()
    # the overwrite guards: measure exits 1 before any silver file is opened, decide before any shard is read
    opened = []

    def no_open(*args, **kwargs):
        opened.append(args)
        raise AssertionError('h5py.File must not be called')
    monkeypatch.setattr(scs.h5py, 'File', no_open)
    code, so, se = run_cli(measure_r(fx, fx_r.screen, '--shard', 0, '--n_shards', 1))
    assert code == 1 and 'shard outputs exist' in se and not opened
    monkeypatch.undo()

    def no_shards(*args, **kwargs):
        raise AssertionError('load_shards must not be called')
    monkeypatch.setattr(scs, 'load_shards', no_shards)
    code, so, se = run_cli(decide_cmd(fx_r.screen, fx_r.prefix, '--no_plots', audit=fx['audit_tsv']))
    assert code == 1 and 'decide outputs exist' in se


# ------------------------------------------------------------------------------------------------------ 5. section ids
def _small_file(path, section_ids, uns=None, cell_id=True, n_genes=40, t=60, seed=0):
    """A small silver file: cells with the given cell-id prefixes (one per cell), P90 genes."""
    ids = sss.panel_ids(90, n_genes)
    n = len(section_ids)
    w = sss.gene_weights('small', str(path), np.arange(n_genes))
    X = sss.draw_cells(f'small:{path}:{seed}', n, t, w)
    obs = OrderedDict()
    if cell_id:
        obs['cell_id'] = np.array([f'{s}_{i}' for i, s in enumerate(section_ids)], dtype=object)
    else:
        obs['other'] = np.arange(n)
    xy = sss.grid(max(1, int(math.ceil(math.sqrt(max(n, 1))))))[:n] if n else np.zeros((0, 2))
    sss.write_h5ad(path, X, ids, obs=obs, obs_index=[f'c{i}' for i in range(n)], spatial=xy, uns=uns or {})
    return X


def test_section_ids_fallbacks_and_multi_file_sections(fx_r, tmp_path):
    root = tmp_path / 'rootS'
    vocab = frozenset(sss.panel_ids(90, 200))
    settings = argparse.Namespace(hash_min_transcripts=20.0, tile_spacings=25.0, tile_min_cells=20,
                                  dead_tile_factor=0.25, downsample=50000, seed=0, heldout_split={})
    uns = {'dataset_id': '9201', 'batch': 'batch0', 'assay': 'xenium', 'tissue': 'skin', 'species': 'human',
           'condition': 'healthy'}
    cases = OrderedDict([
        ('xfs9201_batch0.h5ad', dict(ids=['9201_batch0'] * 30, uns=uns)),
        ('xfs9201_batch1.h5ad', dict(ids=['9201_batch1'] * 30, uns=dict(uns, batch='batch7'))),
        ('xfs9201_part3.h5ad', dict(ids=[], uns=dict(uns, batch='batch3'))),
        ('xfs9201_batch4.h5ad', dict(ids=[], uns=dict(uns, dataset_id=''))),
        ('xfs9201_batch5.h5ad', dict(ids=['9201_batch5'] * 20 + ['9201_batch6'] * 10, uns=dict(uns, batch='batch5'))),
        ('xfs9201_batch8.h5ad', dict(ids=['9201_batch8'] * 30, uns=dict(uns, batch='batch8'), cell_id=False)),
    ])
    rows = {}
    for k, (name, c) in enumerate(cases.items()):
        path = root / 'xfs9201' / name
        _small_file(path, c['ids'], uns=c['uns'], cell_id=c.get('cell_id', True))
        info = {'folder': 'xfs9201', 'dataset_id': '9201', 'root': str(root), 'file': name, 'file_index': k}
        rows[name] = scs.measure_file(str(path), info, vocab, settings)['row']
    r = rows['xfs9201_batch0.h5ad']
    assert (r['section'], r['section_source'], r['section_note'], r['notes']) == ('9201_batch0', 'cell_id', '', '')
    r = rows['xfs9201_batch1.h5ad']
    assert (r['section'], r['section_source']) == ('9201_batch1', 'cell_id')
    assert r['notes'] == 'section_id_mismatch:uns=9201_batch7'
    r = rows['xfs9201_part3.h5ad']
    assert (r['section'], r['section_source'], r['cells'], r['status']) == ('9201_batch3', 'uns', 0, 'ok')
    r = rows['xfs9201_batch4.h5ad']
    assert (r['section'], r['section_source'], r['status']) == ('9201_batch4', 'file', 'ok')
    r = rows['xfs9201_batch5.h5ad']
    assert (r['section'], r['section_note']) == ('9201_batch5', 'several_ids:9201_batch5,9201_batch6')
    r = rows['xfs9201_batch8.h5ad']
    assert (r['status'], r['section'], r['section_source']) == ('error', '9201_batch8', 'uns')
    assert "no 'cell_id'" in r['error']
    # decide refuses a file with two prefixes
    names = write_names(tmp_path / 'names_s1.txt', ['xfs9201'])
    root1 = tmp_path / 'rootS1'
    (root1 / 'xfs9201').mkdir(parents=True)
    for name in ('xfs9201_batch0.h5ad', 'xfs9201_batch5.h5ad'):
        shutil.copy(root / 'xfs9201' / name, root1 / 'xfs9201' / name)
    fx_s = dict(token_dict=fx_r.fx['token_dict'], heldout=fx_r.fx['heldout'])
    code, so, se = run_cli(measure_cmd(fx_s, tmp_path / 'screen_s1', names=[names], roots=[root1]))
    assert code == 0, se
    code, so, se = run_cli(decide_cmd(tmp_path / 'screen_s1', tmp_path / 'ds1' / 'p'))
    assert code == 1 and 'several sections' in se
    # a failed file whose section comes from uns: a review row section_id_fallback:uns;unreadable
    root2 = tmp_path / 'rootS2'
    for k in range(4):
        _small_file(root2 / 'xfs9202' / f'xfs9202_batch{k}.h5ad', [f'9202_batch{k}'] * 30,
                    uns=dict(uns, dataset_id='9202', batch=f'batch{k}'))
    _small_file(root2 / 'xfs9202' / 'xfs9202_part8.h5ad', ['9202_batch8'] * 30,
                uns=dict(uns, dataset_id='9202', batch='batch8'), cell_id=False)
    names2 = write_names(tmp_path / 'names_s2.txt', ['xfs9202'])
    code, so, se = run_cli(measure_cmd(fx_s, tmp_path / 'screen_s2', names=[names2], roots=[root2]))
    assert code == 1
    comp = write_composition(tmp_path / 'comp_s2.tsv', [(f'9202_batch{k}', 30) for k in range(4)]
                             + [('9202_batch8', 77)])
    code, so, se = run_cli(decide_cmd(tmp_path / 'screen_s2', tmp_path / 'ds2' / 'p', '--no_plots',
                                      '--allow_failed_files', '--corpus_sections', comp))
    assert code == 0, se
    dec = by_section(read_tsv(outputs(tmp_path / 'ds2' / 'p', 'decisions_proposed.tsv')))
    assert (dec['9202_batch8']['decision'], dec['9202_batch8']['reason'], dec['9202_batch8']['cells']) == (
        'review', 'section_id_fallback:uns;unreadable', '77')
    # multi-file sections: a repeated cell id across the two files, and a file touched after measure
    d = fx_r.fx['sections']['9050_batch0']
    names3 = write_names(tmp_path / 'names_9050.txt', ['xfx9050-s1', 'xfx9050-s2'])
    for variant in ('repeat', 'touch'):
        vroot = tmp_path / f'root_{variant}'
        for folder in ('xfx9050-s1', 'xfx9050-s2'):
            shutil.copytree(Path(fx_r.fx['roots'][0]) / folder, vroot / folder)
        if variant == 'repeat':
            (folder1, file1, rows1), (folder2, file2, rows2) = d['files']
            mod = dict(d)
            mod['cell_numbers'] = d['cell_numbers'].copy()
            mod['cell_numbers'][rows1[0]] = d['cell_numbers'][rows2[0]]
            os.remove(vroot / folder1 / file1)
            sss.write_section_file(str(vroot / folder1 / file1), mod, rows1)
        screen = tmp_path / f'screen_{variant}'
        code, so, se = run_cli(measure_r(fx_r.fx, screen, names=[names3], roots=[vroot]))
        assert code == 0, se
        if variant == 'touch':
            p = vroot / 'xfx9050-s1' / 'xfx9050_part1.h5ad'
            st = p.stat()
            os.utime(p, (st.st_atime, st.st_mtime + 10))
        code, so, se = run_cli(decide_cmd(screen, tmp_path / f'd_{variant}' / 'p', '--no_plots'))
        assert code == 1, se
        assert ('corpus integrity' if variant == 'repeat' else 'changed since measure') in se, se
    # the pooled record of 9050_batch0 against a dense reference over both files
    sec = by_section(read_tsv(outputs(fx_r.prefix, 'sections.tsv')))['9050_batch0']
    V = d['V']
    tx = d['X'].sum(axis=1).astype(float)
    g = (V > 0).sum(axis=1)
    assert (sec['cells'], sec['n_obs'], sec['n_files']) == ('1800', '1800', '2')
    assert sec['files'] == 'xfx9050-s1/xfx9050_part1.h5ad,xfx9050-s2/xfx9050_part2.h5ad'
    for col, q in (('tx_p10', 0.1), ('tx_median', 0.5), ('tx_p90', 0.9)):
        assert float(sec[col]) == pytest.approx(float(g6(np.quantile(tx, q))), rel=1e-6)
    for col, q in (('genes_p10', 0.1), ('genes_median', 0.5), ('genes_p90', 0.9)):
        assert float(sec[col]) == pytest.approx(float(g6(np.quantile(g, q))), rel=1e-6)
    assert float(sec['tx_mean']) == pytest.approx(tx.mean(), rel=1e-5)
    eligible = V.sum(axis=1) >= 20
    assert int(sec['hash_eligible']) == int(eligible.sum())
    assert int(sec['hash_unique']) == len(np.unique(V[eligible], axis=0))
    assert (float(sec['x_min']), float(sec['x_max']), float(sec['y_min']), float(sec['y_max'])) == (10, 39, 10, 69)
    assert (float(sec['spacing']), sec['nonfinite_cells'], sec['coordinates']) == (1.0, '0', 'ok')
    assert sec['section_source'] == 'cell_id'


# ---------------------------------------------------------------------------------------------------- 6. rule outcomes
def _profile_r(fx, section):
    """profile_r of a section of a one-panel unit (A.4.4), from the dense matrices."""
    unit = [s for s in fx['sections'] if s.split('_')[0] == section.split('_')[0]]
    cpm = {}
    for s in unit:
        d = fx['sections'][s]
        tot = np.where(d['V'][d['kept']] > 0, d['V'][d['kept']], 0).sum(axis=0).astype(float)
        cpm[s] = 1e6 * tot / tot.sum()
    peers = np.array([cpm[s] for s in unit if s != section])
    sel = np.median(peers, axis=0) >= 10
    return float(np.corrcoef(np.log1p(cpm[section][sel]), np.median(np.log1p(peers[:, sel]), axis=0))[0, 1])


def fixture_r_reasons(fx):
    """The expected reasons of fixture R with the computed parts filled in."""
    S = fx['sections']
    from scipy.stats import rankdata
    d = S['9007_batch0']
    Vk = d['V'][d['kept']]
    tot = np.where(Vk > 0, Vk, 0).sum(axis=0).astype(float)
    top1 = tot.max() / tot.sum()
    assert int(np.argmax(tot)) == 0
    d = S['9007_batch2']
    nz = d['X'][d['X'] != 0]
    nonint = np.count_nonzero(nz != np.floor(nz)) / len(nz)
    d = S['9020_batch3']
    tx, prov = d['X'].sum(axis=1).astype(float), np.asarray(d['obs']['transcript_counts'], dtype=float)
    exceed = np.mean(tx > prov * (1 + 1e-9) + 1e-9)
    rho = np.corrcoef(rankdata(tx), rankdata(prov))[0, 1]
    d = S['9020_batch4']
    below = np.mean(np.asarray(d['obs']['n_genes']) < (d['X'] > 0).sum(axis=1))
    fill = {'profile_r': g6(_profile_r(fx, '9001_batch7')), 'top1_share': g6(top1),
            'x_noninteger_share': g6(nonint), 'provider_exceed': g6(exceed), 'provider_spearman': g6(rho),
            'n_genes_below': g6(below)}
    out = OrderedDict()
    for s, (decision, reason) in sss.FIXTURE_R_EXPECTED.items():
        reason = (reason.replace('<profile_r>', fill['profile_r']).replace('<top1_share>', fill['top1_share'])
                  .replace('<x_noninteger_share>', fill['x_noninteger_share'])
                  .replace('<provider_exceed>', fill['provider_exceed'])
                  .replace('<provider_spearman>', fill['provider_spearman'])
                  .replace('<n_genes_below>', fill['n_genes_below']))
        assert '<' not in reason, reason
        out[s] = (decision, reason)
    return out


def expected_r_rows(fx):
    reasons = fixture_r_reasons(fx)
    rows = []
    for s in sorted(fx['sections'], key=scs.natural_key):
        d = fx['sections'][s]
        decision, reason = reasons[s]
        rows.append([s, s.split('_')[0], d['split'], str(int(d['kept'].sum())), decision, reason, 'rule'])
    return rows


def test_rule_outcomes_of_fixture_r(fx_r):
    fx = fx_r.fx
    text = outputs(fx_r.prefix, 'decisions_proposed.tsv').read_text()
    lines = [ln.split('\t') for ln in text.rstrip('\n').split('\n')]
    assert lines[0] == list(scs.DECISION_COLUMNS)
    expected = expected_r_rows(fx)
    assert len(lines) == 87
    for got, want in zip(lines[1:], expected):
        assert got == want, (got, want)
    cells = {r[0]: int(r[3]) for r in expected}
    assert cells['9050_batch0'] == 1800 and cells['9013_batch5'] == 948 and cells['9004_batch0'] == 810
    assert not outputs(fx_r.prefix, 'decisions.tsv').exists()
    summary = json.loads(outputs(fx_r.prefix, 'summary.json').read_text())
    assert summary['decisions_written'] is False
    reasons = summary['not_written_because']
    assert reasons[0].startswith('no --overrides') and reasons[1].startswith('26 review rows remain')
    assert len(reasons) == 2
    out_lines = fx_r.stdout.rstrip('\n').split('\n')
    assert out_lines[-3:] == ['DECISIONS NOT WRITTEN:'] + reasons
    pairs = outputs(fx_r.prefix, 'section_pairs.tsv').read_text().rstrip('\n').split('\n')
    assert len(pairs) == 1 and pairs[0].split('\t') == list(scs.PAIR_COLUMNS)
    near = read_tsv(outputs(fx_r.prefix, 'near_copies.tsv'))
    assert [(r['section_a'], r['section_b'], r['tagged']) for r in near] == [('9040_batch0', '9041_batch0', 'true')]
    report = outputs(fx_r.prefix, 'report.txt').read_text()
    assert 'filter_pass: absent in 84 of 87 files' in report
    secs = by_section(read_tsv(outputs(fx_r.prefix, 'sections.tsv')))
    for s, r in secs.items():
        if s.startswith('9030_'):
            assert 'unit_panel_merged' in r['notes'].split(';'), s
    assert summary['guard']['triggered'] == []
    for s in ('9007_batch0', '9007_batch1', '9007_batch3'):
        assert (secs[s]['top1_share_basis'], secs[s]['top1_share_n_peers']) == ('dataset', '4'), s
    for s in ('9006_batch0', '9006_batch1', '9006_batch2'):
        assert secs[s]['tx_median_basis'] == 'bin', s
    assert secs['9005_batch0']['tx_median_basis'] == 'panel'
    assert summary['counts']['files_without_filter_pass'] == 84
    assert summary['reasons']['audit_overlay'] == {'sections': 1, 'cells': 900}
    by = summary['counts']['by_split_decision']['train']
    assert by['exclude']['cells'] == 5448 and sum(v['cells'] for v in by.values()) == 76287


# ---------------------------------------------------------------------------- 6b. recalibrated rules (FIX_SPEC R1-R4)
def _tokens(text):
    return [t for t in (text or '').split(';') if t]


def test_gene_dropouts_are_information_only(fx_r):
    """FIX_SPEC R1: a section with gene_dropouts >= need has no review tag but the note gene_dropouts:<n>, and is
    listed per dataset unit with at most 5 of its genes (fixture R 9012_batch5: 6 dropouts)."""
    secs = by_section(read_tsv(outputs(fx_r.prefix, 'sections.tsv')))
    r = secs['9012_batch5']
    assert (r['decision'], r['all_reasons'], r['gene_dropouts']) == ('keep', '', '6')
    assert 'gene_dropouts:6' in _tokens(r['notes'])
    genes = r['dropout_genes'].split(',')
    assert len(genes) == 5 and len(set(genes)) == 5
    noted = [s for s, row in secs.items() if any(t.startswith('gene_dropouts:') for t in _tokens(row['notes']))]
    assert noted == ['9012_batch5']
    assert not any(t.startswith('gene_dropouts') for row in secs.values() for t in _tokens(row['all_reasons']))
    info = _summary(fx_r.prefix)['information']['gene_dropouts']
    assert [(line['dataset_id'], line['unit'] == secs['9012_batch5']['dataset_unit']) for line in info] == [
        ('9012', True)]
    assert info[0]['sections'] == [{'section': '9012_batch5', 'split': 'train', 'cells': 900, 'gene_dropouts': 6,
                                    'dropout_genes': genes}]


def _align_sec(section, split='train', cells=100, exceed=0.0, spearman=1.0, below=NAN, om=NAN, unit='p0'):
    """A section as rule_pass leaves it for align_dataset_step (FIX_SPEC R2): the four alignment metrics, its parts
    (align_parts at the default thresholds) and its place in the review list (1: between 'before' and 'after'); its
    dataset unit is '<dataset_id>|<unit>'."""
    dataset_id = section.split('_')[0]
    s = {'section': section, 'dataset_id': dataset_id, 'dataset_unit': f'{dataset_id}|{unit}', 'split': split,
         'cells': cells, 'provider_exceed_share': exceed, 'provider_spearman': spearman, 'n_genes_below_share': below,
         'original_id_match_share': om, '_notes': []}
    s['_align'] = scs.align_parts(s, scs.decide_defaults())
    s['_align_at'] = 1
    return s


def _align_run(secs, **overrides):
    review = OrderedDict((s['section'], ['before', 'after']) for s in secs)
    lines = scs.align_dataset_step(secs, review, scs.decide_defaults(**overrides))
    return review, [(ln['dataset_id'], ln['tag'], ln['kind'], ln['k'], ln['n']) for ln in lines], lines


def test_alignment_parts_and_the_dataset_step():
    """FIX_SPEC R2. The parts keep their thresholds; only an id share of exactly 1 relabels the provider parts
    provider_count_mismatch. Per dataset_id (not dataset unit) and tag: one of three is a review tag; two of three are
    dataset-wide notes plus one information line; a single section gets the no_siblings note; one of two is
    dataset-wide (a tie); a non-evaluable sibling does not count in n; --align_dataset_share moves the cut."""
    def parts(s):
        return OrderedDict((tag, [text for _, text in p]) for tag, p in s['_align'].items())
    assert parts(_align_sec('1_batch0', exceed=0.4, om=1.0)) == {'provider_count_mismatch': ['provider_exceed=0.4']}
    assert parts(_align_sec('1_batch0', exceed=0.4, spearman=0.5, below=0.2, om=1.0)) == OrderedDict([
        ('obs_misaligned', ['n_genes_below=0.2']),
        ('provider_count_mismatch', ['provider_exceed=0.4', 'provider_spearman=0.5'])])
    for om in (0.5, 0.0, NAN, 0.995):     # id share in (0, 1), 0 or NaN: every part is obs_misaligned
        want = ['provider_exceed=0.4', 'provider_spearman=0.5'] + (['original_id=0.5'] if om == 0.5 else [])
        assert parts(_align_sec('1_batch0', exceed=0.4, spearman=0.5, om=om)) == {'obs_misaligned': want}
    assert parts(_align_sec('1_batch0', exceed=0.01, spearman=0.9, below=0.01, om=0.99)) == {}
    assert parts(_align_sec('1_batch0', om=1.0)) == {}
    # one of three: the review tag, at the place rule_pass held for it
    secs = [_align_sec('2_batch0', exceed=0.4), _align_sec('2_batch1'), _align_sec('2_batch2')]
    review, got, _ = _align_run(secs)
    assert review == {'2_batch0': ['before', 'obs_misaligned:provider_exceed=0.4', 'after'],
                      '2_batch1': ['before', 'after'], '2_batch2': ['before', 'after']}
    assert got == [] and [s['_notes'] for s in secs] == [[], [], []]
    # two of three (one of them held out): dataset-wide notes, no tag, one line with the components
    secs = [_align_sec('3_batch0', exceed=0.4, cells=10),
            _align_sec('3_batch1', exceed=0.2, spearman=0.8, cells=20, split='validation'),
            _align_sec('3_batch2', spearman=0.95, cells=30)]
    review, got, lines = _align_run(secs)
    assert all(r == ['before', 'after'] for r in review.values())
    assert [s['_notes'] for s in secs] == [['obs_misaligned_dataset_wide:provider_exceed=0.4'],
                                          ['obs_misaligned_dataset_wide:provider_exceed=0.2,provider_spearman=0.8'], []]
    assert got == [('3', 'obs_misaligned', 'dataset_wide', 2, 3)]
    line = lines[0]
    assert (line['sections'], line['train_sections'], line['train_cells']) == (
        ['3_batch0', '3_batch1'], ['3_batch0'], 10)
    comps = OrderedDict((c['component'], (c['column'], c['violating'], c['min'], c['max'])) for c in line['components'])
    assert list(comps) == ['provider_exceed', 'provider_spearman', 'n_genes_below', 'original_id']
    assert comps['provider_exceed'] == ('provider_exceed_share', 2, 0.0, 0.4)
    assert comps['provider_spearman'] == ('provider_spearman', 1, 0.8, 1.0)
    assert comps['n_genes_below'][1] == 0 and is_nan(comps['n_genes_below'][2]) and is_nan(comps['n_genes_below'][3])
    # a single-section dataset: the no_siblings note (never dataset-wide), with its line
    secs = [_align_sec('4_batch0', exceed=0.4, om=1.0)]
    review, got, lines = _align_run(secs)
    assert review == {'4_batch0': ['before', 'after']}
    assert secs[0]['_notes'] == ['provider_count_mismatch_no_siblings:provider_exceed=0.4']
    assert got == [('4', 'provider_count_mismatch', 'no_siblings', 1, 1)]
    assert [c['component'] for c in lines[0]['components']] == ['provider_exceed', 'provider_spearman']
    # one of two: a tie counts as dataset-wide
    secs = [_align_sec('5_batch0', exceed=0.4), _align_sec('5_batch1')]
    review, got, _ = _align_run(secs)
    assert review['5_batch0'] == ['before', 'after'] and got == [('5', 'obs_misaligned', 'dataset_wide', 1, 2)]
    assert secs[0]['_notes'] == ['obs_misaligned_dataset_wide:provider_exceed=0.4']
    # a non-evaluable sibling (all four metrics NaN) is no member: 1 of 2 (dataset-wide), not 1 of 3
    secs = [_align_sec('6_batch0', exceed=0.4), _align_sec('6_batch1'),
            _align_sec('6_batch2', exceed=NAN, spearman=NAN)]
    review, got, _ = _align_run(secs)
    assert review['6_batch0'] == ['before', 'after'] and got == [('6', 'obs_misaligned', 'dataset_wide', 1, 2)]
    assert [(s['_align_member'], s['_align_n']) for s in secs] == [(True, 2), (True, 2), (False, 2)]   # for the report
    secs = [_align_sec('6_batch0', exceed=0.4), _align_sec('6_batch1'), _align_sec('6_batch2', exceed=NAN, om=1.0)]
    review, got, _ = _align_run(secs)
    assert review['6_batch0'] == ['before', 'obs_misaligned:provider_exceed=0.4', 'after'] and got == []
    # per dataset_id (7 is section-specific, 8 dataset-wide) and per tag; the share moves the cut
    secs = [_align_sec('7_batch0', exceed=0.4, om=1.0), _align_sec('7_batch1', below=0.3, om=1.0),
            _align_sec('7_batch2', om=1.0), _align_sec('7_batch3', om=1.0),
            _align_sec('8_batch0', exceed=0.4), _align_sec('8_batch1', exceed=0.4)]
    review, got, _ = _align_run(secs)
    assert review['7_batch0'][1] == 'provider_count_mismatch:provider_exceed=0.4'
    assert review['7_batch1'][1] == 'obs_misaligned:n_genes_below=0.3'
    assert got == [('8', 'obs_misaligned', 'dataset_wide', 2, 2)]
    # the dataset, not its unit: 2 of 5 sections of dataset 9 carry parts, both in unit p1 (2 of 2 there): review tags
    secs = [_align_sec('9_batch0', exceed=0.4, unit='p1'), _align_sec('9_batch1', exceed=0.3, unit='p1')] + [
        _align_sec(f'9_batch{k}', unit='p2') for k in (2, 3, 4)]
    review, got, _ = _align_run(secs)
    assert [review[f'9_batch{k}'][1] for k in (0, 1)] == ['obs_misaligned:provider_exceed=0.4',
                                                          'obs_misaligned:provider_exceed=0.3']
    assert got == [] and [s['_notes'] for s in secs] == [[]] * 5
    review, got, _ = _align_run([_align_sec('7_batch0', exceed=0.4), _align_sec('7_batch1'), _align_sec('7_batch2'),
                                 _align_sec('7_batch3')], align_dataset_share=0.25)
    assert got == [('7', 'obs_misaligned', 'dataset_wide', 1, 4)]
    for bad in (0, -1, NAN):
        with pytest.raises(scs.UsageError, match='align_dataset_share'):
            scs.decide_defaults(align_dataset_share=bad)


def _align_file(path, section, n=150, step=1.0, provider=None, id_change=0.0):
    """A small silver file of `section` for the alignment and spacing rules (FIX_SPEC R2 / R4): P90 panel (40 genes),
    lognormal depth per cell, positions on a grid of the given step, obs cell_id, original_cell_id (equal to the obs
    index; the first id_change share of the cells renamed) and, with `provider`, transcript_counts = the X total plus
    'pm2' (uniform -2..2: exceed > 0.01, r about 1) or 'up' (Poisson(3) >= 0: aligned)."""
    ids = sss.panel_ids(90, 40)
    w = sss.gene_weights(section.split('_')[0], section, np.arange(40))
    rng = np.random.default_rng(sss.crc('align:' + section))
    tcell = np.maximum(np.round(200 * np.exp(0.3 * rng.standard_normal(n))).astype(int), 30)
    X = sss.draw_cells(f'align:{section}', n, None, w, t_of_cell=tcell)
    index = [f'cell{i}' for i in range(n)]
    obs = OrderedDict()
    obs['cell_id'] = np.array([f'{section}_{i}' for i in range(n)], dtype=object)
    obs['original_cell_id'] = np.array([f'renamed{i}' if i < round(id_change * n) else c for i, c in enumerate(index)],
                                       dtype=object)
    if provider:
        noise = rng.integers(-2, 3, n) if provider == 'pm2' else rng.poisson(3, n)
        obs['transcript_counts'] = (X.sum(axis=1) + noise).astype(np.int64)
    xy = sss.grid(int(math.ceil(math.sqrt(n))), step)[:n]
    dataset_id, batch = section.split('_')
    uns = {'dataset_id': dataset_id, 'batch': batch, 'assay': 'xenium', 'tissue': 'skin', 'species': 'human',
           'condition': 'healthy'}
    sss.write_h5ad(path, X, ids, obs=obs, obs_index=index, spatial=xy, uns=uns)


ALIGN_PLAN = OrderedDict(
    [(f'9210_batch{k}', dict(provider='pm2' if k == 0 else 'up')) for k in range(3)]
    + [(f'9211_batch{k}', dict(provider='pm2', id_change=0.5) if k == 0 else dict(provider='up')) for k in range(3)]
    + [(f'9212_batch{k}', dict(provider='pm2' if k < 2 else 'up')) for k in range(3)]
    + [('9213_batch0', dict(provider='pm2'))]
    + [(f'9214_batch{k}', dict(step=2.0 if k == 5 else 1.0)) for k in range(6)])


@pytest.fixture(scope='module')
def fx_a(fx_r, tmp_path_factory):
    """Fixture A (alignment and spacing, ALIGN_PLAN): 16 small sections in 5 datasets, measured with fixture R's token
    dictionary and held-out module and decided without an audit."""
    base = tmp_path_factory.mktemp('fixture_align')
    root = base / 'silver'
    folders = []
    for section, kw in ALIGN_PLAN.items():
        dataset_id, batch = section.split('_')
        folder = f'xfa{dataset_id}'
        if folder not in folders:
            folders.append(folder)
        _align_file(root / folder / f'{folder}_{batch}.h5ad', section, **kw)
    names = write_names(base / 'names_align.txt', folders)
    fx = dict(token_dict=fx_r.fx['token_dict'], heldout=fx_r.fx['heldout'])
    screen = base / 'screen'
    code, so, se = run_cli(measure_cmd(fx, screen, names=[names], roots=[root]))
    assert code == 0, se
    prefix = base / 'decide' / 'p'
    code, so, se = run_cli(decide_cmd(screen, prefix, '--no_plots'))
    assert code == 0, se
    return SimpleNamespace(base=base, root=root, names=names, screen=screen, prefix=prefix)


def test_alignment_relabel_and_dataset_step_in_decide(fx_a):
    """FIX_SPEC R2 end to end: original_cell_id equal to the obs index (id share 1) and transcript_counts = X total
    +-2 give provider_count_mismatch and no obs_misaligned (9210_batch0, 1 of 3: a tag); with half its ids renamed,
    obs_misaligned with original_id=0.5 (9211_batch0); 2 of 3 are dataset-wide notes (9212) and a single section gets
    the no_siblings note (9213), each with one information line. R4: a 6-section unit with one section at twice the
    spacing of its siblings gets cell_loss review (9214_batch5)."""
    secs = by_section(read_tsv(outputs(fx_a.prefix, 'sections.tsv')))
    dec = by_section(read_tsv(outputs(fx_a.prefix, 'decisions_proposed.tsv')))
    assert list(dec) == list(ALIGN_PLAN)

    def exceed(s):
        return secs[s]['provider_exceed_share']

    def align_notes(s):                   # small sections also get few_tiles
        return [t for t in _tokens(secs[s]['notes']) if t.startswith(scs.ALIGN_TAGS)]
    for s in ('9210_batch0', '9211_batch0', '9212_batch0', '9212_batch1', '9213_batch0'):
        assert float(exceed(s)) > 0.01 and float(secs[s]['provider_spearman']) > 0.99, s
    for s, kw in ALIGN_PLAN.items():
        want = 0.5 if kw.get('id_change') else 1.0
        assert float(secs[s]['original_id_match_share']) == want, s
        if kw.get('provider') == 'up':
            assert (float(exceed(s)), align_notes(s)) == (0.0, []), s
    want = OrderedDict((s, ('keep', '')) for s in ALIGN_PLAN)
    want['9210_batch0'] = ('review', f"provider_count_mismatch:provider_exceed={exceed('9210_batch0')}")
    want['9211_batch0'] = ('review', f"obs_misaligned:provider_exceed={exceed('9211_batch0')},original_id=0.5")
    want['9214_batch5'] = ('review', 'cell_loss:2')
    assert OrderedDict((s, (r['decision'], r['reason'])) for s, r in dec.items()) == want
    for s in ('9212_batch0', '9212_batch1'):
        assert align_notes(s) == [f'provider_count_mismatch_dataset_wide:provider_exceed={exceed(s)}']
    assert align_notes('9213_batch0') == [
        f"provider_count_mismatch_no_siblings:provider_exceed={exceed('9213_batch0')}"]
    assert (secs['9214_batch5']['spacing_basis'], secs['9214_batch5']['spacing_n_peers']) == ('dataset', '5')
    info = _summary(fx_a.prefix)['information']
    assert [(ln['dataset_id'], ln['tag'], ln['kind'], ln['k'], ln['n'], ln['sections'], ln['train_cells'])
            for ln in info['align']] == [
        ('9212', 'provider_count_mismatch', 'dataset_wide', 2, 3, ['9212_batch0', '9212_batch1'], 300),
        ('9213', 'provider_count_mismatch', 'no_siblings', 1, 1, ['9213_batch0'], 150)]
    comps = {c['component']: c for c in info['align'][0]['components']}
    values = [float(exceed(f'9212_batch{k}')) for k in range(3)]
    assert (comps['provider_exceed']['violating'], comps['provider_spearman']['violating']) == (2, 0)
    assert comps['provider_exceed']['min'] == pytest.approx(min(values), abs=1e-6)
    assert comps['provider_exceed']['max'] == pytest.approx(max(values), abs=1e-6)
    assert _summary(fx_a.prefix)['settings']['thresholds']['align_dataset_share'] == 0.5
    assert info['top_gene_vs'] == [] and info['cell_loss_vs'] == [] and info['gene_dropouts'] == []


def test_top_gene_and_cell_loss_against_other_datasets_are_notes(fx_r, tmp_path, monkeypatch):
    """FIX_SPEC R3 / R4 probe (r2-pass2-2): with rule_pass wrapped so that fixture R's 9007_batch0 reads
    top1_share_basis 'panel' and 9013_batch7 reads spacing_basis 'bin', both are keep with the notes
    top_gene_vs_panel:<gene>:<share> and cell_loss_vs_bin:<ratio> and no tag, their metric columns equal the plain
    decide, and the information section lists them per dataset. Kills a missing and a note-dropping R3/R4."""
    force = {'9007_batch0': ('top1_share', 'panel'), '9013_batch7': ('spacing', 'bin')}
    original = scs.rule_pass

    def wrapped(s, *a, **kw):
        if s.get('section') in force:
            metric, basis = force[s['section']]
            s[f'{metric}_basis'] = basis
        return original(s, *a, **kw)
    monkeypatch.setattr(scs, 'rule_pass', wrapped)
    prefix = tmp_path / 'probe' / 'p'
    code, so, se = run_cli(decide_cmd(fx_r.screen, prefix, '--no_plots', audit=fx_r.fx['audit_tsv']))
    assert code == 0, se
    plain = by_section(read_tsv(outputs(fx_r.prefix, 'sections.tsv')))
    probe = by_section(read_tsv(outputs(prefix, 'sections.tsv')))
    notes = {'9007_batch0': 'top_gene_vs_panel:ENSG90700000000:0.399583', '9013_batch7': 'cell_loss_vs_bin:2'}
    for s, (metric, basis) in force.items():
        assert (plain[s][f'{metric}_basis'], probe[s][f'{metric}_basis']) == ('dataset', basis)
        assert plain[s]['decision'] == 'review' and probe[s]['decision'] == 'keep', probe[s]
        assert not [t for t in _tokens(probe[s]['all_reasons']) if t.startswith(('top_gene:', 'cell_loss:'))]
        assert notes[s] in _tokens(probe[s]['notes']) and notes[s] not in _tokens(plain[s]['notes'])
        for k in ('n_peers', 'peer_median', 'z', 'flag'):
            assert probe[s][f'{metric}_{k}'] == plain[s][f'{metric}_{k}'], (s, k)
        assert plain[s][f'{metric}_flag'] != ''
    for s in plain:
        if s not in force:
            assert (probe[s]['decision'], probe[s]['all_reasons'], probe[s]['notes']) == (
                plain[s]['decision'], plain[s]['all_reasons'], plain[s]['notes']), s
    info = _summary(prefix)['information']
    top = info['top_gene_vs']
    assert [(ln['dataset_id'], ln['bases'], [r['section'] for r in ln['sections']]) for ln in top] == [
        ('9007', ['panel'], ['9007_batch0'])]
    row = top[0]['sections'][0]
    assert (row['gene'], g6(row['share']), row['n_peers']) == (
        'ENSG90700000000', '0.399583', int(plain['9007_batch0']['top1_share_n_peers']))
    assert row['top1_peer_share'] == pytest.approx(float(plain['9007_batch0']['top1_peer_share']), abs=1e-6)
    assert row['peer_median'] == pytest.approx(float(plain['9007_batch0']['top1_share_peer_median']), abs=1e-6)
    loss = info['cell_loss_vs']
    assert [(ln['dataset_id'], ln['bases'], [r['section'] for r in ln['sections']]) for ln in loss] == [
        ('9013', ['bin'], ['9013_batch7'])]
    assert (loss[0]['sections'][0]['ratio'], loss[0]['ratio_min'], loss[0]['ratio_max']) == (2.0, 2.0, 2.0)
    assert _summary(fx_r.prefix)['information']['top_gene_vs'] == []
    # report section 9 lists both per dataset, and the notes by kind (FIX_SPEC R5)
    nine = _report(prefix)[1][9]
    p, q = plain['9007_batch0'], plain['9013_batch7']
    i = nine.index('    dataset 9007 (panel): share 0.399583 to 0.399583, 900 training cells')
    assert nine[i + 1] == ('      9007_batch0 (train, 900 cells): panel, gene G7_0 (ENSG90700000000), share 0.399583, '
                           f"top1_peer_share {p['top1_peer_share']}, {p['top1_share_n_peers']} peers, peer median top1 "
                           f"share {p['top1_share_peer_median']}")
    i = nine.index('    dataset 9013 (bin): spacing ratio 2 to 2, 900 training cells')
    assert nine[i + 1] == (f"      9013_batch7 (train, 900 cells): bin, spacing {q['spacing']} vs peer median "
                           f"{q['spacing_peer_median']} ({q['spacing_n_peers']} peers), ratio 2; area ratio to the "
                           'peers unknown')
    for kind, s in (('top_gene_vs_panel', '9007_batch0'), ('cell_loss_vs_bin', '9013_batch7')):
        i = nine.index(f'    {kind}: 1 training sections, 900 cells; held out: 0 sections')
        assert nine[i + 1] == f'      {s} (900)'
    assert '    top_gene_vs_panel: none' in _report(fx_r.prefix)[1][9]


def _rule_section(split='train', floor_share=0.2):
    """A readable section on which rule_pass fires nothing (no flags, clean coordinates and X, no alignment metric),
    with the given split and floor_share; its unit is 'u'."""
    return {'section': '1_batch0', 'dataset_id': '1', 'split': split, 'cells': 100, '_notes': [],
            '_shares': {'nonfinite': 0.0, 'zero': 0.0, 'duplicated': 0.0}, 'degenerate': False,
            'hash_repeats_same_xy': 0, 'hash_eligible': 100, 'dataset_unit': 'u', 'floor_share': floor_share,
            'gene_dropouts': NAN, 'chance_rate': NAN, 'peer_chance_rate': NAN, 'x_noninteger_share': 0.0,
            'x_noninteger': 0, 'x_negative': 0, 'x_nonfinite': 0, 'provider_exceed_share': NAN,
            'provider_spearman': NAN, 'n_genes_below_share': NAN, 'original_id_match_share': NAN,
            'coordinates': 'ok', 'section_source': 'cell_id'}


def test_floor_share_absolute_rule(fx_d):
    """FIX_SPEC N1, rule_pass: a training section with floor_share >= --floor_share_exclude (default 0.5) gets the
    exclude tag floor_share_absolute:<g6>; exactly 0.5 is excluded and 0.4999 is not; a held-out section at 0.9 gets
    the note and no tag; none (any case) and a threshold above 1 disable the rule; NaN never fires. Bad values are
    usage errors (exit 2)."""
    def run(fs, split='train', **kw):
        s = _rule_section(split, fs)
        excl, review = scs.rule_pass(s, {'u': {'sections': [s]}}, None, scs.decide_defaults(**kw))
        return excl, review, s['_notes']
    assert scs.decide_defaults().floor_share_exclude == 0.5
    assert run(0.5) == (['floor_share_absolute:0.5'], [], [])
    assert run(0.4999) == ([], [], [])
    assert run(0.7475) == (['floor_share_absolute:0.7475'], [], [])
    for split in ('validation', 'test'):
        assert run(0.9, split) == ([], [], ['floor_share_absolute:0.9'])
    assert run(0.4999, 'validation') == ([], [], [])
    for off in ('none', 'None', None, 1.5, float('inf'), '2'):
        assert run(1.0, floor_share_exclude=off) == ([], [], []), off
        assert run(1.0, 'test', floor_share_exclude=off) == ([], [], []), off
    assert run(1.0, floor_share_exclude=1.0) == (['floor_share_absolute:1'], [], [])
    assert run(0.3, floor_share_exclude='0.25') == (['floor_share_absolute:0.3'], [], [])
    assert run(NAN) == ([], [], []) and run(NAN, 'test') == ([], [], [])
    assert scs.decide_defaults(floor_share_exclude='none').floor_share_exclude is None
    for bad in (0, -0.1, NAN, 'abc', ''):
        with pytest.raises(scs.UsageError, match='floor_share_exclude must be a share > 0 or none'):
            scs.decide_defaults(floor_share_exclude=bad)
    code, so, se = run_cli(decide_cmd(fx_d.screen, fx_d.base / 'n1_bad' / 'p', '--floor_share_exclude', 'abc'))
    assert code == 2 and "--floor_share_exclude must be a share > 0 or none, got 'abc'" in se, se
    assert not (fx_d.base / 'n1_bad').exists()


# ------------------------------------------------------------------------------------------------------ 7. overlay
def _audit_case(tmp_path, name, rows):
    path = tmp_path / f'audit_{name}.tsv'
    sss.write_audit_tsv(path, rows)
    return path


def _audit_row(k, verdict, folder='xfa9300', root='/r', section=None, split='train', cells='100', file=None):
    file = file or f'{folder}_batch{k}.h5ad'
    return OrderedDict([('section', section or f'9300_batch{k}'), ('dataset_id', '9300'), ('folder', folder),
                        ('root', root), ('path', f'{root}/{folder}/{file}'), ('split', split),
                        ('held_out', 'false'), ('verdict', verdict), ('cells', cells)])


def _file(k, folder='xfa9300', section=None, split='train', cells=100, nonfinite=0, coordinates='ok', file=None):
    return {'folder': folder, 'file': file or f'{folder}_batch{k}.h5ad', 'section': section or f'9300_batch{k}',
            'split': split, 'cells': cells, 'nonfinite_cells': nonfinite, 'coordinates': coordinates,
            'file_index': k}


def test_overlay_mapping_and_refusals(tmp_path):
    verdicts = list(scs.VERDICTS)
    rows = [_audit_row(k, v) for k, v in enumerate(verdicts)]
    audit = scs.read_overlay_audit(_audit_case(tmp_path, 'all', rows))
    assert len(audit) == len(verdicts)
    join = scs.join_overlay_audit(audit, [_file(k) for k in range(len(verdicts))])
    excl, review, note, nothing = set(), set(), set(), set()
    for k, v in enumerate(verdicts):
        e = join[f'9300_batch{k}']
        assert e['verdict'] == v
        if e['tags'] == ['audit_overlay']:
            excl.add(v)
        elif e['tags'] == [f'audit_{v}']:
            review.add(v)
        elif e['notes'] == [f'audit_{v}']:
            note.add(v)
        else:
            assert (e['tags'], e['notes']) == ([], []), (v, e)
            nothing.add(v)
    assert excl == {'overlay'}
    assert review == {'fov_local', 'overlay_unconfirmed', 'close_pairs', 'duplicated_rows', 'no_coordinates',
                      'unreadable', 'error'}
    assert note == {'outputs_side_by_side', 'not_comparable', 'key_not_corroborated', 'conflict', 'fov_border_pairs'}
    assert nothing == {'clean'}
    assert excl | review | note | nothing == set(verdicts)
    # two-file sections
    for pair, verdict, note_text in ((('clean', 'no_coordinates'), 'no_coordinates',
                                      'audit_file_verdicts:clean,no_coordinates'),
                                     (('close_pairs', 'conflict'), 'close_pairs',
                                      'audit_file_verdicts:close_pairs,conflict')):
        rows = [_audit_row(0, pair[0], file='a_part1.h5ad', section='9300_batch0'),
                _audit_row(1, pair[1], folder='xfa9300-s2', file='a_part2.h5ad', section='9300_batch0')]
        audit = scs.read_overlay_audit(_audit_case(tmp_path, '_'.join(pair), rows))
        join = scs.join_overlay_audit(audit, [_file(0, file='a_part1.h5ad', section='9300_batch0'),
                                              _file(1, folder='xfa9300-s2', file='a_part2.h5ad',
                                                    section='9300_batch0')])
        e = join['9300_batch0']
        assert e['verdict'] == verdict and note_text in e['notes'], e
        assert e['tags'] == [f'audit_{verdict}']
    # refusals
    rows = [_audit_row(0, 'clean'), _audit_row(1, 'clean')]
    audit = scs.read_overlay_audit(_audit_case(tmp_path, 'two', rows))
    files = [_file(0), _file(1), _file(2)]
    with pytest.raises(scs.Failure, match='no overlay audit row'):
        scs.join_overlay_audit(audit, files)
    join = scs.join_overlay_audit(audit, files, allow_missing=True)
    assert join['9300_batch2']['tags'] == ['audit_missing'] and len(join.missing) == 1
    with pytest.raises(scs.Failure, match='two rows'):
        scs.read_overlay_audit(_audit_case(tmp_path, 'dup', [_audit_row(0, 'clean'), _audit_row(0, 'overlay')]))
    with pytest.raises(scs.Failure, match='split'):
        scs.join_overlay_audit(audit, [_file(0, split='test'), _file(1)])
    with pytest.raises(scs.Failure, match='section'):
        scs.join_overlay_audit(audit, [_file(0, section='9300_batch7'), _file(1)])
    weird = scs.read_overlay_audit(_audit_case(tmp_path, 'weird', [_audit_row(0, 'weird')]))
    with pytest.raises(scs.Failure, match='unknown verdict'):
        scs.join_overlay_audit(weird, [_file(0)])
    bad = _audit_row(0, 'clean')
    bad['path'] = '/elsewhere/xfa9300/xfa9300_batch0.h5ad'
    with pytest.raises(scs.Failure, match='not below its root'):
        scs.read_overlay_audit(_audit_case(tmp_path, 'outside', [bad]))
    bad = _audit_row(0, 'clean')
    bad['path'] = '/r/xfa9301/xfa9300_batch0.h5ad'
    with pytest.raises(scs.Failure, match='not in its folder'):
        scs.read_overlay_audit(_audit_case(tmp_path, 'folder', [bad]))
    # an hst_corpus_110m/ level below the root is accepted
    ok = _audit_row(0, 'clean')
    ok['path'] = '/r/hst_corpus_110m/xfa9300/xfa9300_batch0.h5ad'
    assert list(scs.read_overlay_audit(_audit_case(tmp_path, 'cohort', [ok]))) == [('xfa9300', 'xfa9300_batch0.h5ad')]
    # the cells check: a mismatch is a note; an empty audit cells skips it
    rows = [_audit_row(0, 'clean', cells='95'), _audit_row(1, 'clean', cells='')]
    audit = scs.read_overlay_audit(_audit_case(tmp_path, 'cells', rows))
    join = scs.join_overlay_audit(audit, [_file(0, cells=100, nonfinite=3), _file(1, cells=100, nonfinite=3)])
    assert join['9300_batch0']['notes'] == ['audit_cells_mismatch:0:97/95']
    assert join['9300_batch1']['notes'] == []
    assert scs.section_verdict(['clean', 'unreadable', 'conflict']) == 'conflict'
    assert scs.section_verdict(['clean', 'unreadable']) == 'unreadable'
    with pytest.raises(ValueError):
        scs.section_verdict(['weird'])


# ------------------------------------------------------------------------------------------------------ 8. real rows
def _stand_ins(audit):
    files = []
    for k, ((folder, rel), row) in enumerate(audit.items()):
        cells = row['cells'].strip()
        files.append({'folder': folder, 'file': rel, 'section': row['section'], 'split': row['split'],
                      'cells': int(cells) if cells else NAN, 'nonfinite_cells': 0,
                      'coordinates': 'ok' if cells else 'missing', 'file_index': 0})
    return files


TRAINING_OVERLAYS = {'1003_batch0', '1004_batch0', '1005_batch0', '1011_batch12', '1011_batch13'}


def _training_overlays(join, audit):
    split = {row['section']: row['split'] for row in audit.values()}
    return {s for s, e in join.items() if 'audit_overlay' in e['tags'] and split[s] == 'train'}


def test_real_audit_rows(tmp_path):
    path = audit_rows_fixture.write(tmp_path / 'audit_real_53.tsv')
    header = audit_rows_fixture.HEADER.split('\t')
    assert len(header) == 62 and len(audit_rows_fixture.ROWS) == 53
    assert all(len(r.split('\t')) == 62 for r in audit_rows_fixture.ROWS)
    audit = scs.read_overlay_audit(path)
    assert len(audit) == 53
    join = scs.join_overlay_audit(audit, _stand_ins(audit))
    assert join['1004_batch0']['verdict'] == 'overlay' and join['1011_batch12']['verdict'] == 'overlay'
    assert join['22_batch0']['verdict'] == 'close_pairs'
    assert join['1009_batch2']['verdict'] == 'key_not_corroborated'
    e = join['47_batch0']
    assert e['verdict'] == 'clean' and len(e['rows']) == 2
    assert not any(n.startswith('audit_file_verdicts') for n in e['notes'])
    assert _training_overlays(join, audit) == TRAINING_OVERLAYS
    assert Counter(r['verdict'] for r in audit.values()) == Counter(
        {'conflict': 24, 'close_pairs': 12, 'overlay': 9, 'clean': 4, 'not_comparable': 3,
         'key_not_corroborated': 1})
    real = os.environ.get('SCREEN_REAL_AUDIT_TSV')
    if real:                                                 # set: must be readable (never skipped)
        raw = Path(real).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == audit_rows_fixture.FULL_FILE_SHA256
        lines = set(raw.decode('utf-8').split('\n'))
        assert all(r in lines for r in audit_rows_fixture.ROWS)
        full = scs.read_overlay_audit(real)
        assert len(full) == 636
        assert len({r['section'] for r in full.values()}) == 635
        assert Counter(r['verdict'] for r in full.values()) == Counter(
            {'clean': 587, 'conflict': 24, 'close_pairs': 12, 'overlay': 9, 'not_comparable': 3,
             'key_not_corroborated': 1})
        join = scs.join_overlay_audit(full, _stand_ins(full))
        assert _training_overlays(join, full) == TRAINING_OVERLAYS
        assert join['47_batch0']['verdict'] == 'clean' and len(join['47_batch0']['rows']) == 2


# ------------------------------------------------------------------------------------------------------ 9. panel rule
def test_panel_rule_equals_terra_registry():
    gene_panels = pytest.importorskip('terra.tokenizers.gene_panels')
    g = [f'ENSG{i:011d}' for i in range(700)]
    sets = OrderedDict([
        ('A', g[0:100]), ('B', g[0:101]), ('C', g[0:102]),          # A~B, B~C reach 0.99, A~C does not
        ('D', g[200:400]), ('E', g[200:398]),                         # 198/200 = 0.99 exactly
        ('F', g[200:397] + [g[398]]),                                 # D~F 0.99, E~F 197/199 below
        ('G', g[500:600]), ('H', g[500:598])])                        # 98/100: separate
    n_obs = OrderedDict([('A', 500), ('B', 300), ('C', 900), ('D', 100), ('E', 100), ('F', 250), ('G', 10),
                         ('H', 40)])
    gene_sets = OrderedDict((k, frozenset(v)) for k, v in sets.items())
    ours = scs.panel_groups(gene_sets, n_obs, '0.99')
    token_dict = OrderedDict([('<pad>', 0), ('<mask>', 1), ('spv_example', 2)])
    for gene in g:
        token_dict[gene] = len(token_dict)
    batches = [gene_panels.BatchGenes(batch_key=f'{k}_batch0', gene_ids=tuple(v), n_var_rows=len(v),
                                      n_cells=n_obs[k], dataset=k, file=f'{k}.h5ad') for k, v in sets.items()]
    build = gene_panels.build_registry(batches, dict(token_dict), cohort='screen_test', jaccard_threshold='0.99',
                                       linkage='complete')
    theirs = {}
    for panel in build.registry['panels']:
        for key in panel['batches']:
            theirs[key.split('_')[0]] = panel['id']
    assert ours == theirs
    assert ours['B'] == ours['C'] != ours['A']
    assert ours['G'] != ours['H']
    assert len(set(ours.values())) == len(set(theirs.values()))
    # the unit merge at 0.9 joins 300 and 294 genes; 0.99 keeps them apart
    p1 = frozenset(sss.panel_ids(1, 300))
    p1m6 = frozenset(sorted(p1)[:294])
    unit = scs.panel_groups({'P1': p1, 'P1m6': p1m6}, {'P1': 3, 'P1m6': 3}, '0.9')
    assert unit['P1'] == unit['P1m6']
    sep = scs.panel_groups({'P1': p1, 'P1m6': p1m6}, {'P1': 3, 'P1m6': 3}, '0.99')
    assert sep['P1'] != sep['P1m6']


# ------------------------------------------------------------------------------------------------------ shared helpers
DECIDE_TSVS = ('sections.tsv', 'files.tsv', 'datasets.tsv', 'section_pairs.tsv', 'near_copies.tsv',
               'gene_coverage.tsv', 'decisions_proposed.tsv')


def _summary(prefix):
    return json.loads(outputs(prefix, 'summary.json').read_text())


def _summary_core(prefix, drop_names=False):
    s = _summary(prefix)
    for key in ('inputs', 'outputs', 'provenance'):
        s.pop(key)
    if drop_names:
        s['settings']['metric_settings'].pop('names_files')
    return s


def assert_same_decide(prefix_a, prefix_b, drop_names=False):
    for name in DECIDE_TSVS:
        assert outputs(prefix_a, name).read_bytes() == outputs(prefix_b, name).read_bytes(), name
    assert _summary_core(prefix_a, drop_names) == _summary_core(prefix_b, drop_names)


def _last_lines(stdout, n):
    return stdout.rstrip('\n').split('\n')[-n:]


def _write_overrides(path, rows, newline='\n'):
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        fh.write('section\tdecision\treason' + newline)
        for r in rows:
            fh.write('\t'.join(r) + newline)
    return str(path)


@pytest.fixture(scope='module')
def fx_fail(fx_r):
    """Fixture R plus a failed file: xfx9002/xfx9002_batch9.h5ad = the first half of the bytes of 9002_batch4's file,
    in a hard-linked copy of the silver tree, measured as one shard (exit 1); its audit TSV has the file's row
    (verdict unreadable, as the audit gives for a file it cannot read)."""
    fx = fx_r.fx
    base = fx_r.base / 'failed'
    roots = []
    for root in fx['roots']:
        dst = base / Path(root).name
        copy_tree_links(root, dst)
        roots.append(str(dst))
    raw = (Path(roots[0]) / 'xfx9002' / 'xfx9002_batch4.h5ad').read_bytes()
    (Path(roots[0]) / 'xfx9002' / 'xfx9002_batch9.h5ad').write_bytes(raw[:len(raw) // 2])
    root_a = fx['roots'][0]
    rows = list(fx['audit_rows']) + [OrderedDict([
        ('section', '9002_batch9'), ('dataset_id', '9002'), ('folder', 'xfx9002'), ('root', root_a),
        ('path', os.path.join(root_a, 'xfx9002', 'xfx9002_batch9.h5ad')), ('split', 'train'), ('held_out', 'false'),
        ('verdict', 'unreadable'), ('cells', '')])]
    audit = sss.write_audit_tsv(str(base / 'audit_failed.tsv'), rows)
    screen = base / 'screen'
    code, so, se = run_cli(measure_r(fx, screen, '--shard', 0, '--n_shards', 1, roots=roots))
    return SimpleNamespace(screen=screen, roots=roots, audit_tsv=audit, code=code, stderr=se)


@pytest.fixture(scope='module')
def guard_inputs(fx_r):
    """The overrides of tests 13 and 14: exclude the 6 sections of 9004, keep every other review row."""
    rows = []
    for r in read_tsv(outputs(fx_r.prefix, 'decisions_proposed.tsv')):
        if r['dataset_id'] == '9004':
            rows.append((r['section'], 'exclude', 'guard test: the CosMx lung dataset is dropped'))
        elif r['decision'] == 'review':
            rows.append((r['section'], 'keep', 'reviewed: acceptable'))
    path = _write_overrides(fx_r.base / 'overrides_guard.tsv', rows)
    return SimpleNamespace(path=path, rows=rows, tokens=['assay=cosmx', 'tissue=lung', 'dataset=9004', 'gene=coverage'])


# ------------------------------------------------------------------------------------------------------ 10. determinism
def test_sharding_and_names_order_are_deterministic(fx_r, fx_r3, tmp_path):
    fx = fx_r.fx
    assert len(list((Path(fx_r3) / 'shards').glob('*.json'))) == 3
    p3 = tmp_path / 'd3' / 'p'
    code, so, se = run_cli(decide_cmd(fx_r3, p3, '--no_plots', audit=fx['audit_tsv']))
    assert code == 0, se
    assert_same_decide(fx_r.prefix, p3)
    # a permuted names-file order (one file, reversed; the cohort reference kept), measured as two shards
    names = scs.read_names(fx['names_files'])[0]
    permuted = write_names(tmp_path / 'names_permuted.txt', ['hst_corpus_fixture'] + names[::-1])
    screen = tmp_path / 'screen_permuted'
    for i in range(2):
        code, so, se = run_cli(measure_r(fx, screen, '--shard', i, '--n_shards', 2, names=[permuted]))
        assert code == 0, se
    pp = tmp_path / 'dp' / 'p'
    code, so, se = run_cli(decide_cmd(screen, pp, '--no_plots', audit=fx['audit_tsv']))
    assert code == 0, se
    assert _summary(pp)['settings']['metric_settings']['names_files'] != _summary(
        fx_r.prefix)['settings']['metric_settings']['names_files']
    assert_same_decide(fx_r.prefix, pp, drop_names=True)


# ------------------------------------------------------------------------------------------------- 11. shard integrity
def _copy_screen(src, dst):
    shutil.copytree(src, dst)
    return Path(dst)


def _rewrite_npz(screen, change):
    """Apply change(arrays) to the only shard NPZ of `screen` and write its new sha256 into the record."""
    shards = Path(screen) / 'shards'
    record_path = sorted(shards.glob('*.json'))[0]
    record = json.loads(record_path.read_text())
    npz = shards / record['outputs']['npz']['file']
    with np.load(npz) as z:
        arrays = {k: z[k] for k in z.files}
    change(arrays)
    with open(npz, 'wb') as fh:
        np.savez(fh, **arrays)
    record['outputs']['npz']['sha256'] = hashlib.sha256(npz.read_bytes()).hexdigest()
    record['outputs']['npz']['size_bytes'] = npz.stat().st_size
    record_path.write_text(json.dumps(record, indent=1))


def test_shard_integrity_and_failed_files(fx_r, fx_r3, fx_fail, tmp_path):
    fx = fx_r.fx

    def decide(screen, name, *extra, audit=fx['audit_tsv']):
        return run_cli(decide_cmd(screen, tmp_path / name / 'p', '--no_plots', *extra, audit=audit))

    # a missing shard: refused; accepted with --allow_partial, which never writes decisions.tsv
    partial = _copy_screen(fx_r3, tmp_path / 'partial')
    for p in (partial / 'shards').glob('shard001of003*'):
        p.unlink()
    code, so, se = decide(partial, 'partial_refused')
    assert code == 1 and '6 of 17 folders have no shard' in se, se
    code, so, se = decide(partial, 'partial_ok', '--allow_partial')
    assert code == 0, se
    summary = _summary(tmp_path / 'partial_ok' / 'p')
    assert summary['partial'] == {'partial': True, 'missing_folders': [
        'xfx9002', 'xfx9005', 'xfx9010', 'xfx9013', 'xfx9040', 'xfx9050-s1']}
    assert summary['decisions_written'] is False
    assert summary['not_written_because'][-1].startswith('--allow_partial')
    assert not outputs(tmp_path / 'partial_ok' / 'p', 'decisions.tsv').exists()
    # a changed TSV (sha256)
    changed = _copy_screen(fx_r.screen, tmp_path / 'changed')
    tsv = next((changed / 'shards').glob('*_sections.tsv'))
    text = tsv.read_text()
    assert '\txenium\t' in text
    tsv.write_text(text.replace('\txenium\t', '\tXenium\t', 1))
    code, so, se = decide(changed, 'changed_d')
    assert code == 1 and 'changed since the record was written (sha256)' in se, se

    # an NPZ block whose file entry or length does not match its row (the record's sha256 rewritten to match)
    def wrong_file(arrays):
        files = arrays['block_files'].copy()
        files[3] = files[4]
        arrays['block_files'] = files

    def short_hashes(arrays):
        off = arrays['hash_offsets'].copy()
        off[1] -= 1
        arrays['hash_offsets'] = off
    for name, change, message in (('npz_file', wrong_file, 'block 3 (xfx9001/xfx9001_batch3.h5ad): the block is of'),
                                  ('npz_length', short_hashes, 'hash entries, the TSV row gives hash_unique')):
        screen = _copy_screen(fx_r.screen, tmp_path / name)
        _rewrite_npz(screen, change)
        code, so, se = decide(screen, name + '_d')
        assert code == 1 and message in se, (name, se)
    # a shard measured with another --hash_min_transcripts
    other = _copy_screen(fx_r3, tmp_path / 'other_setting')
    code, so, se = run_cli(measure_r(fx, other, '--shard', 1, '--n_shards', 3, '--hash_min_transcripts', 30,
                                     '--overwrite'))
    assert code == 0, se
    code, so, se = decide(other, 'other_setting_d')
    assert code == 1 and 'measured with different settings (hash_min_transcripts)' in se, se
    # a folder in two shards: a datasets_ shard and a shard file in one folder
    two = _copy_screen(fx_r3, tmp_path / 'two_shards')
    code, so, se = run_cli(measure_r(fx, two, '--datasets', 'xfx9005'))
    assert code == 0, se
    code, so, se = decide(two, 'two_shards_d')
    assert code == 1 and 'the folder xfx9005 is in two shards' in se, se
    # accepted: one shard rerun with --overwrite (only run_settings, timing and provenance differ)
    rerun = _copy_screen(fx_r3, tmp_path / 'rerun')
    old = json.loads((rerun / 'shards' / 'shard002of003.json').read_text())
    code, so, se = run_cli(measure_r(fx, rerun, '--shard', 2, '--n_shards', 3, '--overwrite'))
    assert code == 0, se
    new = json.loads((rerun / 'shards' / 'shard002of003.json').read_text())
    for key in ('metric_settings', 'folders', 'folders_all', 'counts', 'status', 'shard_id'):
        assert new[key] == old[key], key
    assert new['run_settings'] != old['run_settings'] and new['run_settings']['overwrite'] is True
    code, so, se = decide(rerun, 'rerun_d')
    assert code == 0, se
    assert_same_decide(fx_r.prefix, tmp_path / 'rerun_d' / 'p')
    # a 3-folder shard whose middle folder is missing: the missing row has no block; blocks 0 and 1 are verified
    # against the rows of the first and the third folder
    names = write_names(tmp_path / 'names_gap.txt', ['xfx9005', 'xfx9099', 'xfx9012'])
    gap = tmp_path / 'gap'
    code, so, se = run_cli(measure_r(fx, gap, names=[names]))
    assert code == 1 and 'MISSING xfx9099' in se
    rows = read_tsv(gap / 'shards' / 'all_sections.tsv')
    assert [(r['folder'], r['status']) for r in rows[:3]] == [('xfx9005', 'ok'), ('xfx9099', 'missing'),
                                                              ('xfx9012', 'ok')]
    with np.load(gap / 'shards' / 'all.npz') as z:
        assert z['block_files'].tolist() == [r['file'] for r in rows if r['status'] != 'missing']
        assert z['block_sections'].tolist()[:2] == ['9005_batch0', '9012_batch0']
    shards = scs.load_shards(str(gap), allow_partial=False)
    blocks = [r for r in shards['rows'] if r['status'] != 'missing']
    assert [(r['_block']['section'], r['_block']['file']) for r in blocks[:2]] == [
        ('9005_batch0', 'xfx9005_batch0.h5ad'), ('9012_batch0', 'xfx9012_batch0.h5ad')]
    assert not shards['partial'] and '_block' not in [r for r in shards['rows'] if r['status'] == 'missing'][0]
    code, so, se = decide(gap, 'gap_refused')
    assert code == 1 and '1 failed files or folders' in se and 'xfx9099 (folder) [missing]' in se, se
    comp = write_composition(tmp_path / 'comp_gap.tsv', [(s, n) for s, n in training_cells(fx).items()
                                                         if s.split('_')[0] in ('9005', '9012')])
    code, so, se = decide(gap, 'gap_ok', '--allow_failed_files', '--corpus_sections', comp)
    assert code == 0, se
    summary = _summary(tmp_path / 'gap_ok' / 'p')
    assert summary['failed']['unresolved_failed_files'] == ['xfx9099 (folder) [missing]']
    assert summary['not_written_because'][-1].startswith('1 unresolved failed files: xfx9099 (folder)')
    # a failed file: xfx9002_batch9.h5ad, the first half of 9002_batch4's bytes
    assert fx_fail.code == 1
    record = _single_record(fx_fail.screen)
    assert record['status'] == 'failed' and record['counts']['files_failed'] == 1
    row = [r for r in read_tsv(fx_fail.screen / 'shards' / 'shard000of001_sections.tsv')
           if r['file'] == 'xfx9002_batch9.h5ad']
    assert len(row) == 1
    assert (row[0]['status'], row[0]['section'], row[0]['section_source'], row[0]['split']) == (
        'error', '9002_batch9', 'file', 'train')
    code, so, se = decide(fx_fail.screen, 'fail_refused', audit=fx_fail.audit_tsv)
    assert code == 1 and '1 failed files or folders' in se and 'xfx9002/xfx9002_batch9.h5ad [error' in se, se
    code, so, se = decide(fx_fail.screen, 'fail_usage', '--allow_failed_files', audit=fx_fail.audit_tsv)
    assert code == 2 and '--allow_failed_files needs --corpus_sections' in se
    comp = write_composition(tmp_path / 'comp_fail.tsv', list(training_cells(fx).items()) + [('9002_batch9', 900)])
    code, so, se = decide(fx_fail.screen, 'fail_ok', '--allow_failed_files', '--corpus_sections', comp,
                          audit=fx_fail.audit_tsv)
    assert code == 0, se
    dec = by_section(read_tsv(outputs(tmp_path / 'fail_ok' / 'p', 'decisions_proposed.tsv')))
    r = dec['9002_batch9']
    assert (r['decision'], r['cells'], r['source']) == ('review', '900', 'rule')
    assert r['reason'] == 'audit_unreadable;section_id_fallback:file;unreadable'
    assert _summary(tmp_path / 'fail_ok' / 'p')['failed']['unreadable_sections'] == ['9002_batch9']


def test_shard_inputs_by_content_and_one_measuring_script(fx_r, fx_a, tmp_path):
    """FIX_SPEC L5 (measure-metrics-2, farm-compat-ops-1). decide compares the names files, the held-out module and
    the token dictionary of the shard records by sha256 and counts, not by path: fixture A measured as two shards, the
    second from byte-identical copies in another folder (a re-export), is accepted and decides exactly as one shard; a
    token dictionary with other bytes is refused. Shards of different scripts (script sha256 or commit) are refused
    unless --allow_mixed_scripts; the summary (inputs) and report section 1 list the measuring scripts."""
    fx = dict(token_dict=fx_r.fx['token_dict'], heldout=fx_r.fx['heldout'])
    export_b = tmp_path / 'export_b'
    export_b.mkdir()
    copies = {}
    for key, path in (('names', fx_a.names), ('token_dict', fx['token_dict']), ('heldout', fx['heldout'])):
        copies[key] = str(export_b / Path(path).name)
        shutil.copyfile(path, copies[key])
    fx_b = dict(token_dict=copies['token_dict'], heldout=copies['heldout'])
    screen = tmp_path / 'screen'
    for i, (inputs, names) in enumerate(((fx, fx_a.names), (fx_b, copies['names']))):
        code, so, se = run_cli(measure_cmd(inputs, screen, '--shard', i, '--n_shards', 2, names=[names],
                                           roots=[fx_a.root]))
        assert code == 0, se
    paths = sorted((screen / 'shards').glob('*.json'))
    settings = [json.loads(p.read_text())['metric_settings'] for p in paths]
    for key in ('heldout', 'token_dictionary'):
        assert settings[0][key]['path'] != settings[1][key]['path'], key
        assert settings[0][key]['sha256'] == settings[1][key]['sha256'], key
    prefix = tmp_path / 'd' / 'p'
    code, so, se = run_cli(decide_cmd(screen, prefix, '--no_plots'))
    assert code == 0, se
    assert_same_decide(fx_a.prefix, prefix, drop_names=True)
    summary = _summary(prefix)
    script_sha = hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    scripts = summary['inputs']['measuring_scripts']
    assert [(s['sha256'], s['records']) for s in scripts] == [(script_sha, 2)]
    commit = scripts[0]['commit']
    assert [(e['script_sha256'], e['script_commit']) for e in summary['inputs']['shards']] == [(script_sha, commit)] * 2
    report = outputs(prefix, 'report.txt').read_text().split('\n')
    assert f'  measured by: commit {commit or "unknown"}, script sha256 {script_sha} (2 shard records)' in report
    assert not [ln for ln in report if 'MIXED SCRIPTS' in ln]
    assert summary['settings']['flags']['allow_mixed_scripts'] is False
    # the held-out module named by the first record is gone (its export removed): the second record's copy is read
    screen_h = _copy_screen(screen, tmp_path / 'screen_h')
    first_record = screen_h / 'shards' / 'shard000of002.json'
    record = json.loads(first_record.read_text())
    record['metric_settings']['heldout']['path'] = str(tmp_path / 'removed_export' / Path(fx['heldout']).name)
    first_record.write_text(json.dumps(record, indent=1))
    prefix_h = tmp_path / 'dh' / 'p'
    code, so, se = run_cli(decide_cmd(screen_h, prefix_h, '--no_plots'))
    assert code == 0, se
    assert summary['inputs']['heldout_source'] == _summary(prefix_h)['inputs']['heldout_source'] == 'module'
    assert outputs(prefix_h, 'decisions_proposed.tsv').read_bytes() == outputs(prefix, 'decisions_proposed.tsv').read_bytes()
    # a token dictionary with the same genes but other bytes is another input
    changed = tmp_path / 'export_c' / Path(fx['token_dict']).name
    changed.parent.mkdir()
    changed.write_bytes(Path(fx['token_dict']).read_bytes() + b'\n')
    screen_c = tmp_path / 'screen_c'
    (screen_c / 'shards').mkdir(parents=True)
    for p in (screen / 'shards').glob('shard000of002*'):
        shutil.copyfile(p, screen_c / 'shards' / p.name)
    code, so, se = run_cli(measure_cmd(dict(fx_b, token_dict=str(changed)), screen_c, '--shard', 1, '--n_shards', 2,
                                       names=[copies['names']], roots=[fx_a.root]))
    assert code == 0, se
    code, so, se = run_cli(decide_cmd(screen_c, tmp_path / 'dc' / 'p', '--no_plots'))
    assert code == 1 and 'the shards were measured with different settings (token_dictionary)' in se, se
    # mixed scripts: another script sha256, or another commit, in the second record
    screen_m = _copy_screen(screen, tmp_path / 'screen_m')
    record_path = screen_m / 'shards' / 'shard001of002.json'
    record = json.loads(record_path.read_text())
    for field, value in (('commit', 'f' * 40), ('sha256', '0' * 64)):
        mixed = json.loads(json.dumps(record))
        mixed['script'][field] = value
        record_path.write_text(json.dumps(mixed, indent=1))
        code, so, se = run_cli(decide_cmd(screen_m, tmp_path / f'dm_{field}' / 'p', '--no_plots'))
        assert code == 1 and 'the shards were measured by different scripts: ' in se, se
        other = f"script sha256 {mixed['script']['sha256']}, commit {mixed['script']['commit']}: 1 records"
        assert other in se and '--allow_mixed_scripts' in se, se
        assert not outputs(tmp_path / f'dm_{field}' / 'p', 'decisions_proposed.tsv').exists()
    prefix_m = tmp_path / 'dm' / 'p'
    code, so, se = run_cli(decide_cmd(screen_m, prefix_m, '--no_plots', '--allow_mixed_scripts'))
    assert code == 0, se
    assert outputs(prefix_m, 'decisions_proposed.tsv').read_bytes() == outputs(prefix, 'decisions_proposed.tsv').read_bytes()
    summary = _summary(prefix_m)
    assert [(s['sha256'], s['commit'], s['records']) for s in summary['inputs']['measuring_scripts']] == [
        (script_sha, commit, 1), ('0' * 64, commit, 1)]
    assert summary['settings']['flags']['allow_mixed_scripts'] is True
    report = outputs(prefix_m, 'report.txt').read_text().split('\n')
    assert f'  measured by: commit {commit or "unknown"}, script sha256 {"0" * 64} (1 shard records)' in report
    assert '  MIXED SCRIPTS: the shards were measured by different scripts (accepted with --allow_mixed_scripts)' in report


# ------------------------------------------------------------------------------------------------------ 12. overrides
def _section_info(prefix):
    return OrderedDict((r['section'], {'split': r['split'], 'dataset_id': r['dataset_id'],
                                       'rule_decision': r['rule_decision']})
                       for r in read_tsv(outputs(prefix, 'sections.tsv')))


def test_overrides(fx_r, fx_d, tmp_path):
    fx = fx_r.fx
    rule = by_section(read_tsv(outputs(fx_r.prefix, 'decisions_proposed.tsv')))
    # a section row flips a rule decision; a dataset row resolves the dataset's review rows; \r\n line ends
    path = _write_overrides(tmp_path / 'ov1.tsv', [('9001_batch6', 'keep', 'low depth, but a sparse tissue'),
                                                    ('dataset:9002', 'keep', 'two depth groups by design')],
                            newline='\r\n')
    assert b'\r\n' in Path(path).read_bytes()
    prefix = tmp_path / 'ov1' / 'p'
    code, so, se = run_cli(decide_cmd(fx_r.screen, prefix, '--no_plots', '--overrides', path, audit=fx['audit_tsv']))
    assert code == 0, se
    dec = by_section(read_tsv(outputs(prefix, 'decisions_proposed.tsv')))
    assert rule['9001_batch6']['decision'] == 'exclude'
    assert (dec['9001_batch6']['decision'], dec['9001_batch6']['reason'], dec['9001_batch6']['source']) == (
        'keep', 'low depth, but a sparse tissue', 'manual')
    for k in (3, 4, 5):
        s = f'9002_batch{k}'
        assert rule[s]['decision'] == 'review'
        assert (dec[s]['decision'], dec[s]['reason'], dec[s]['source']) == ('keep', 'two depth groups by design',
                                                                            'manual')
    assert {s for s in dec if dec[s] != rule[s]} == {'9001_batch6', '9002_batch3', '9002_batch4', '9002_batch5'}
    secs = by_section(read_tsv(outputs(prefix, 'sections.tsv')))
    assert (secs['9001_batch6']['rule_decision'], secs['9001_batch6']['decision_source']) == ('exclude', 'manual')
    summary = _summary(prefix)
    assert summary['inputs']['overrides']['rows'] == 2
    manual_cells = sum(int(rule[s]['cells']) for s in ('9001_batch6', '9002_batch3', '9002_batch4', '9002_batch5'))
    assert summary['reasons']['manual_keep'] == {'sections': 4, 'cells': manual_cells}
    assert summary['not_written_because'] == ['23 review rows remain (e.g. 9001_batch5, 9001_batch7, 9001_batch8, '
                                              '9003_batch2, 9003_batch7)']
    # a header-only file is accepted and resolves nothing
    path = _write_overrides(tmp_path / 'ov_empty.tsv', [])
    prefix = tmp_path / 'ov_empty' / 'p'
    code, so, se = run_cli(decide_cmd(fx_r.screen, prefix, '--no_plots', '--overrides', path, audit=fx['audit_tsv']))
    assert code == 0, se
    assert outputs(prefix, 'decisions_proposed.tsv').read_bytes() == outputs(
        fx_r.prefix, 'decisions_proposed.tsv').read_bytes()
    # refusals
    info = _section_info(fx_r.prefix)
    cases = [
        ('held_out', [('9041_batch0', 'keep', 'x')], '9041_batch0 is held out (validation)'),
        ('unknown', [('9001_batch77', 'keep', 'x')], "'9001_batch77' is not a measured training section"),
        ('dup_section', [('9001_batch5', 'keep', 'x'), ('9001_batch5', 'exclude', 'y')],
         'line 3: a second row for 9001_batch5'),
        ('dup_dataset', [('dataset:9002', 'keep', 'x'), ('dataset:9002', 'keep', 'y')],
         'line 3: a second row for dataset:9002'),
        ('no_review', [('dataset:9050', 'keep', 'x')], 'dataset:9050 matches no training review row'),
        ('bad_decision', [('9001_batch5', 'drop', 'x')], "line 2: decision 'drop' (keep or exclude)"),
        ('empty_reason', [('9001_batch5', 'keep', '  ')], 'line 2: 9001_batch5 has an empty reason'),
    ]
    for name, rows, message in cases:
        path = _write_overrides(tmp_path / f'bad_{name}.tsv', rows)
        with pytest.raises(scs.Failure, match=re.escape(message)):
            scs.read_overrides(path, info)
    code, so, se = run_cli(decide_cmd(fx_r.screen, tmp_path / 'ov_bad' / 'p', '--no_plots', '--overrides',
                                      tmp_path / 'bad_held_out.tsv', audit=fx['audit_tsv']))
    assert code == 1 and 'the overrides are refused' in se
    assert not outputs(tmp_path / 'ov_bad' / 'p', 'decisions_proposed.tsv').exists()
    # the manual pass on fixture D
    fxd = fx_d.fx
    path = _write_overrides(tmp_path / 'ov_d.tsv', [('9109_batch0', 'keep', 'the validation section is the copy'),
                                                     ('9101_batch0', 'exclude', 'the origin of the chain is dropped')])
    prefix = tmp_path / 'ov_d' / 'p'
    code, so, se = run_cli(decide_cmd(fx_d.screen, prefix, '--no_plots', *D_ARGS, '--overrides',
                                      path, audit=fxd['audit_tsv']))
    assert code == 0, se
    dec = by_section(read_tsv(outputs(prefix, 'decisions_proposed.tsv')))
    secs = by_section(read_tsv(outputs(prefix, 'sections.tsv')))
    rule_d = by_section(read_tsv(outputs(fx_d.prefix, 'sections.tsv')))
    assert (dec['9109_batch0']['decision'], dec['9109_batch0']['source']) == ('keep', 'manual')
    assert 'duplicate_kept_manually:9108_batch0' in secs['9109_batch0']['notes'].split(';')
    assert (dec['9101_batch0']['decision'], dec['9101_batch0']['source']) == ('exclude', 'manual')
    assert (dec['9101_batch1']['decision'], dec['9101_batch1']['reason'], dec['9101_batch1']['source']) == (
        'keep', '', 'rule')
    assert (dec['9101_batch2']['decision'], dec['9101_batch2']['reason'], dec['9101_batch2']['source']) == (
        'exclude', 'duplicate_of:9101_batch1', 'rule')
    assert 'duplicate_few_eligible:9101_batch0:0.25' in rule_d['9110_batch0']['all_reasons'].split(';')
    assert 'duplicate_few_eligible' not in secs['9110_batch0']['all_reasons']
    pairs = {(r['section_a'], r['section_b']): r['relation'] for r in read_tsv(outputs(prefix, 'section_pairs.tsv'))}
    assert pairs[('9108_batch0', '9109_batch0')] == 'duplicate_blocked_b'
    assert pairs[('9101_batch1', '9101_batch2')] == 'duplicate_excluded_b'


def _r6_row(dataset_id, decision, reasons, split='train'):
    return {'split': split, 'dataset_id': dataset_id, 'rule_decision': decision, 'rule_reasons': list(reasons)}


def test_dataset_rows_never_cover_copy_or_leak_rows(tmp_path):
    """FIX_SPEC R6 (r2-review-surface-5), read_overrides: a dataset row does not apply to training review rows whose
    first-pass reasons hold possible_copy, shares_heldout_cells, shares_cells, duplicate_few_eligible or duplicate_of;
    they stay review until a section row resolves them, and a dataset row matching only such rows is refused. Also the
    read_overrides half of the 4-section L9 case (r2-pass2-5)."""
    sections = OrderedDict([
        ('1_batch0', _r6_row('1', 'review', ['low_vs_panel:tx_median'])),
        ('1_batch1', _r6_row('1', 'review', ['shares_cells:1_batch2:150'])),
        ('1_batch2', _r6_row('1', 'review', ['within_section_copies:0.1', 'possible_copy:2_batch0'])),
        ('1_batch3', _r6_row('1', 'keep', [])),
        ('2_batch0', _r6_row('2', 'held_out', [], split='validation'))])
    path = _write_overrides(tmp_path / 'r6_mixed.tsv', [('dataset:1', 'keep', 'maps checked')])
    out = scs.read_overrides(path, sections)
    assert dict(out['applied']) == {'1_batch0': ('keep', 'maps checked', 'dataset:1')}
    assert dict(out['dataset_skipped']) == {'1': ['1_batch1', '1_batch2']}
    # a section row resolves a copy row; the dataset row still leaves the other one
    path = _write_overrides(tmp_path / 'r6_section.tsv', [('1_batch1', 'keep', 'the copy is wanted'),
                                                           ('dataset:1', 'keep', 'maps checked')])
    out = scs.read_overrides(path, sections)
    assert dict(out['applied']) == {'1_batch1': ('keep', 'the copy is wanted', '1_batch1'),
                                    '1_batch0': ('keep', 'maps checked', 'dataset:1')}
    assert dict(out['dataset_skipped']) == {'1': ['1_batch2']}
    # each copy or leak tag of FIX_SPEC R6 (listed here, not taken from the module) holds its row back: a dataset row
    # matching only that row is refused
    for tag in ('possible_copy', 'shares_heldout_cells', 'shares_cells', 'duplicate_few_eligible', 'duplicate_of'):
        info = OrderedDict([('3_batch0', _r6_row('3', 'review', ['control_high:0.2', f'{tag}:3_batch1:5'])),
                            ('3_batch1', _r6_row('3', 'keep', []))])
        path = _write_overrides(tmp_path / f'r6_{tag}.tsv', [('dataset:3', 'keep', 'x')])
        with pytest.raises(scs.Failure, match=re.escape(
                'line 2: dataset:3 matches no training review row without a section row (rows with a copy or leak '
                'tag need a section row: 3_batch0)')):
            scs.read_overrides(path, info)
    # without first-pass reasons (an older caller) every review row is matched, as before
    plain = OrderedDict((s, {k: v for k, v in i.items() if k != 'rule_reasons'}) for s, i in sections.items())
    out = scs.read_overrides(_write_overrides(tmp_path / 'r6_plain.tsv', [('dataset:1', 'keep', 'x')]), plain)
    assert list(out['applied']) == ['1_batch0', '1_batch1', '1_batch2'] and dict(out['dataset_skipped']) == {}
    # L9: X (keep), C (exclude: a copy of X), B (keep), R (review). With C and R as section rows the dataset line
    # matches nothing; with only C as a section row it resolves R
    l9 = OrderedDict([('7_batch0', _r6_row('7', 'keep', [])),
                      ('7_batch1', _r6_row('7', 'exclude', ['duplicate_of:7_batch0'])),
                      ('7_batch2', _r6_row('7', 'keep', [])),
                      ('7_batch3', _r6_row('7', 'review', ['low_vs_panel:tx_median']))])
    path = _write_overrides(tmp_path / 'l9_both.tsv', [('7_batch1', 'keep', 'copy kept'),
                                                       ('7_batch3', 'keep', 'map checked'),
                                                       ('dataset:7', 'keep', 'pasted from the report')])
    with pytest.raises(scs.Failure, match=re.escape('dataset:7 matches no training review row without a section row')):
        scs.read_overrides(path, l9)
    path = _write_overrides(tmp_path / 'l9_c.tsv', [('7_batch1', 'keep', 'copy kept'),
                                                    ('dataset:7', 'keep', 'pasted from the report')])
    out = scs.read_overrides(path, l9)
    assert dict(out['applied']) == {'7_batch1': ('keep', 'copy kept', '7_batch1'),
                                    '7_batch3': ('keep', 'pasted from the report', 'dataset:7')}


def test_dataset_rows_and_copy_rows_in_decide(fx_d, tmp_path):
    """FIX_SPEC R6 on fixture D: 9109_batch1 (shares_heldout_cells) is 9109's only review row, so report section 7
    marks it 'section line required' and prints no dataset:9109 line (L9); pass 2 with that line written by hand is
    refused, and a section line resolves 9109_batch1. With 9105_batch2 under review for another reason (audit
    close_pairs), the report's dataset:9105 line resolves 9105_batch2 only: 9105_batch0/1 (shares_cells) stay review,
    are listed in summary information dataset_rows_skipped and in the pass-2 report, and the final file is not
    written. The pass-2 report names the manual keep of 9109_batch1 with its tag (T1)."""
    report = outputs(fx_d.prefix, 'report.txt').read_text().split('\n')
    assert not [ln for ln in report if ln.startswith('dataset:9109\t')]
    assert ('    9109_batch1: shares_heldout_cells:9108_batch0:5  [section line required: first-pass reasons hold '
            'shares_heldout_cells]') in report
    assert '  dataset 9109: section lines only (a dataset line would resolve none of these rows)' in report
    line = 'dataset:9109\tkeep\t'
    path = tmp_path / 'r6_9109.tsv'
    path.write_text('section\tdecision\treason\n' + line + 'pasted from the report\n')
    prefix = tmp_path / 'r6_9109' / 'p'
    code, so, se = run_cli(decide_cmd(fx_d.screen, prefix, '--no_plots', *D_ARGS, '--overrides',
                                      path, audit=fx_d.fx['audit_tsv']))
    assert code == 1 and 'dataset:9109 matches no training review row without a section row (rows with a copy or ' \
                         'leak tag need a section row: 9109_batch1)' in se, se
    assert not outputs(prefix, 'decisions_proposed.tsv').exists()
    rows = [dict(r, verdict='close_pairs') if r['section'] == '9105_batch2' else dict(r) for r in fx_d.fx['audit_rows']]
    audit = sss.write_audit_tsv(str(tmp_path / 'audit_r6.tsv'), rows)
    first = tmp_path / 'r6_first' / 'p'
    code, so, se = run_cli(decide_cmd(fx_d.screen, first, '--no_plots', *D_ARGS, audit=audit))
    assert code == 0, se
    dec1 = by_section(read_tsv(outputs(first, 'decisions_proposed.tsv')))
    assert [(s, dec1[s]['decision'], dec1[s]['reason']) for s in ('9105_batch0', '9105_batch1', '9105_batch2')] == [
        ('9105_batch0', 'review', 'within_section_copies:0.1;shares_cells:9105_batch1:150'),
        ('9105_batch1', 'review', 'shares_cells:9105_batch0:150'), ('9105_batch2', 'review', 'audit_close_pairs')]
    assert _summary(first)['information']['dataset_rows_skipped'] == []
    seven = _report(first)[1][7]
    assert seven[seven.index('  dataset 9105:') + 1:seven.index('  dataset 9106:')] == [
        '    9105_batch0: within_section_copies:0.1;shares_cells:9105_batch1:150  [section line required: first-pass '
        'reasons hold shares_cells]',
        '    9105_batch1: shares_cells:9105_batch0:150  [section line required: first-pass reasons hold shares_cells]',
        '    9105_batch2: audit_close_pairs', '9105_batch0\tkeep\t', '9105_batch1\tkeep\t', '9105_batch2\tkeep\t',
        'dataset:9105\tkeep\t']
    path = _write_overrides(tmp_path / 'r6_pass2.tsv', [('dataset:9105', 'keep', 'close pairs checked on the map'),
                                                         ('9109_batch1', 'keep', 'five shared cells are acceptable')])
    prefix = tmp_path / 'r6_pass2' / 'p'
    code, so, se = run_cli(decide_cmd(fx_d.screen, prefix, '--no_plots', *D_ARGS, '--overrides',
                                      path, audit=audit))
    assert code == 0, se
    dec = by_section(read_tsv(outputs(prefix, 'decisions_proposed.tsv')))
    assert (dec['9105_batch2']['decision'], dec['9105_batch2']['source']) == ('keep', 'manual')
    assert (dec['9109_batch1']['decision'], dec['9109_batch1']['source']) == ('keep', 'manual')
    for s in ('9105_batch0', '9105_batch1'):
        assert (dec[s]['decision'], dec[s]['reason'], dec[s]['source']) == (
            dec1[s]['decision'], dec1[s]['reason'], 'rule'), s
    summary = _summary(prefix)
    assert summary['information']['dataset_rows_skipped'] == [{'dataset_id': '9105', 'line': 2, 'sections': [
        {'section': '9105_batch0', 'decision': 'review', 'copy_or_leak': ['shares_cells:9105_batch1:150']},
        {'section': '9105_batch1', 'decision': 'review', 'copy_or_leak': ['shares_cells:9105_batch0:150']}]}]
    assert summary['decisions_written'] is False
    assert any(re.match(r'\d+ review rows remain \(e\.g\. .*9105_batch0', r) for r in summary['not_written_because'])
    # the section keep line of the leak row: listed with its tag for the report (T1's list of R6 rows)
    assert summary['information']['manual_keeps_copy_or_leak'] == [{
        'section': '9109_batch1', 'dataset_id': '9109', 'cells': int(dec['9109_batch1']['cells']),
        'rule_decision': 'review', 'copy_or_leak': ['shares_heldout_cells:9108_batch0:5'],
        'reason': 'five shared cells are acceptable', 'override': '9109_batch1'}]
    # the pass-2 report: section 6 names 9109_batch1 and its tag; section 7 marks the copy rows the dataset row left
    headings, rep = _report(prefix)
    six = rep[6]
    keeps = six[six.index('  manual keeps of rows with a copy or leak tag:') + 1:]
    assert keeps[0] == (f"    9109_batch1 ({dec['9109_batch1']['cells']} cells): review -> keep (override "
                        '9109_batch1): shares_heldout_cells:9108_batch0:5; reason: five shared cells are acceptable')
    seven = rep[7]
    assert seven[seven.index('  dataset 9105:') + 1:seven.index('  dataset 9106:')] == [
        '    9105_batch0: within_section_copies:0.1;shares_cells:9105_batch1:150  [section line required: first-pass '
        'reasons hold shares_cells]',
        '    9105_batch1: shares_cells:9105_batch0:150  [section line required: first-pass reasons hold shares_cells]',
        '9105_batch0\tkeep\t', '9105_batch1\tkeep\t',
        '  dataset 9105: section lines only (a dataset line would resolve none of these rows)']
    assert ('    dataset:9105 (line 2): 9105_batch0 review (shares_cells:9105_batch1:150); 9105_batch1 review '
            '(shares_cells:9105_batch0:150)') in seven


def _causes(pairs, info, manual):
    """duplicate_pass without and with the manual decisions, the changed sections (an exclude or a review tag gained
    or lost, without a manual row of their own) and manual_pass_causes of them."""
    args = scs.decide_defaults()
    first = scs.duplicate_pass(pairs, info, {}, args)
    final = scs.duplicate_pass(pairs, info, manual, args)

    def decision(dup, s):
        return 'exclude' if s in dup['excluded'] else 'review' if dup['tags'][s] else 'keep'
    changed = [s for s in info if s not in manual and decision(first, s) != decision(final, s)]
    return first, final, changed, scs.manual_pass_causes(pairs, first, final, set(manual), changed)


def test_manual_pass_causes():
    """FIX_SPEC T1 (r2-pass2-fixes-and-recalibration-3): the manual rows named by a row that the manual pass changed.
    Direct: X is a copy of P; P excluded by hand frees X, which names P. Chain (the review's probe): P holds 200 cells
    of X, X 100 of Y, P and Y share nothing; P excluded by hand frees X and makes Y a copy of X: both name P. Sharing:
    S and M share 120 cells (partial, both reviewed); M excluded by hand drops S's shares_cells tag while the pair stays
    partial, so only the 'gone' side of the pair links S to M; a chance pair with another manual row Q links nothing."""
    cells = OrderedDict([('1_batch0', 400), ('1_batch1', 400)])
    first, final, changed, causes = _causes([_dup_pair('1_batch0', '1_batch1', cells, 300)], _dup_info(cells),
                                            OrderedDict([('1_batch0', 'exclude')]))
    assert (dict(first['excluded']), dict(final['excluded'])) == ({'1_batch1': '1_batch0'}, {})
    assert changed == ['1_batch1'] and causes == {'1_batch1': ['1_batch0']}
    cells = OrderedDict([('1_batch0', 500), ('1_batch1', 300), ('1_batch2', 180)])          # P, X, Y
    pairs = [_dup_pair('1_batch0', '1_batch1', cells, 200), _dup_pair('1_batch1', '1_batch2', cells, 100)]
    first, final, changed, causes = _causes(pairs, _dup_info(cells), OrderedDict([('1_batch0', 'exclude')]))
    assert (dict(first['excluded']), dict(final['excluded'])) == ({'1_batch1': '1_batch0'}, {'1_batch2': '1_batch1'})
    assert causes == {'1_batch1': ['1_batch0'], '1_batch2': ['1_batch0']}
    assert first['gone'] == {'1_batch1'} and final['gone'] == {'1_batch0', '1_batch2'}
    cells = OrderedDict([('2_batch0', 400), ('2_batch1', 400), ('2_batch2', 400), ('3_batch0', 400)])  # S, M, Q, K
    pairs = [_dup_pair('2_batch0', '2_batch1', cells, 120), dict(_dup_pair('2_batch0', '2_batch2', cells, 5),
                                                                 beyond_chance=False)]
    manual = OrderedDict([('2_batch1', 'exclude'), ('2_batch2', 'exclude'), ('3_batch0', 'keep')])
    first, final, changed, causes = _causes(pairs, _dup_info(cells), manual)
    assert first['tags']['2_batch0'] == ['shares_cells:2_batch1:120'] and final['tags']['2_batch0'] == []
    assert first['relations'] == final['relations'] == ['partial', 'chance']
    assert changed == ['2_batch0'] and causes == {'2_batch0': ['2_batch1']}


def test_manual_pass_causes_name_only_rows_behind_the_change():
    """FIX_SPEC T1 (review rv-rules-1): a manual row is named only when it can have changed the row. K is a
    rule-excluded section kept by hand (gone only in the first pass), E a section excluded by hand (gone only in the
    final pass). A: K shares 50 cells with A (review in both passes), A 50 with E, C holds 300 of E's 400 cells: C,
    freed by E, names E only. B: K shares 50 cells with E itself: C names E only. C: E frees X, Y becomes a copy of X
    and shares 50 cells with K: X and Y name E only. D: P excluded by hand frees X, and Z then shares 50 cells with X
    (keep -> review): Z names P (a sharing review depends on the partner's gone status)."""
    cells = OrderedDict((f'4_batch{k}', 400) for k in range(4))                  # K, A, E, C
    pairs = [_dup_pair('4_batch0', '4_batch1', cells, 50), _dup_pair('4_batch1', '4_batch2', cells, 50),
             _dup_pair('4_batch2', '4_batch3', cells, 300)]
    first, final, changed, causes = _causes(pairs, _dup_info(cells, excluded={'4_batch0'}),
                                            OrderedDict([('4_batch0', 'keep'), ('4_batch2', 'exclude')]))
    assert (first['tags']['4_batch1'], final['tags']['4_batch1']) == (['shares_cells:4_batch2:50'],
                                                                      ['shares_cells:4_batch0:50'])
    assert changed == ['4_batch3'] and causes == {'4_batch3': ['4_batch2']}
    cells = OrderedDict((f'6_batch{k}', 400) for k in range(3))                  # E, C, K
    pairs = [_dup_pair('6_batch0', '6_batch1', cells, 300), _dup_pair('6_batch0', '6_batch2', cells, 50)]
    first, final, changed, causes = _causes(pairs, _dup_info(cells, excluded={'6_batch2'}),
                                            OrderedDict([('6_batch0', 'exclude'), ('6_batch2', 'keep')]))
    assert first['relations'] == ['duplicate_excluded_b', 'partial'] and final['relations'] == ['partial', 'partial']
    assert changed == ['6_batch1'] and causes == {'6_batch1': ['6_batch0']}
    cells = OrderedDict((f'5_batch{k}', 400) for k in range(4))                  # E, X, Y, K
    pairs = [_dup_pair('5_batch0', '5_batch1', cells, 300), _dup_pair('5_batch1', '5_batch2', cells, 250),
             _dup_pair('5_batch2', '5_batch3', cells, 50)]
    first, final, changed, causes = _causes(pairs, _dup_info(cells, excluded={'5_batch3'}),
                                            OrderedDict([('5_batch0', 'exclude'), ('5_batch3', 'keep')]))
    assert dict(final['excluded']) == {'5_batch2': '5_batch1'}
    assert causes == {'5_batch1': ['5_batch0'], '5_batch2': ['5_batch0']}
    cells = OrderedDict((f'7_batch{k}', 400) for k in range(3))                  # P, X, Z
    pairs = [_dup_pair('7_batch0', '7_batch1', cells, 300), _dup_pair('7_batch1', '7_batch2', cells, 50)]
    first, final, changed, causes = _causes(pairs, _dup_info(cells), OrderedDict([('7_batch0', 'exclude')]))
    assert (first['tags']['7_batch2'], final['tags']['7_batch2']) == ([], ['shares_cells:7_batch1:50'])
    assert first['relations'][1] == final['relations'][1] == 'partial'
    assert causes == {'7_batch1': ['7_batch0'], '7_batch2': ['7_batch0']}


def test_manual_pass_changes_are_named(fx_d, tmp_path):
    """FIX_SPEC T1 on fixture D: sections.tsv has rule_reasons (the first-pass reasons) next to all_reasons. A row
    whose decision the manual pass changed without an override row of its own gets the note
    decision_changed_by_manual_pass:<manual rows>: 9102_batch1 (its copy partner 9102_batch0 excluded by hand), and
    the chain 9101_batch0 (excluded by hand) -> 9101_batch1 (freed) -> 9101_batch2 (now a copy of 9101_batch1), where
    both name 9101_batch0. The summary lists every changed training row (keep included) with both reason lists, and
    every manual keep of a copy or leak row."""
    header = outputs(fx_d.prefix, 'sections.tsv').read_text().split('\n')[0].split('\t')
    assert header[header.index('rule_reasons') + 1] == 'all_reasons'
    plain = by_section(read_tsv(outputs(fx_d.prefix, 'sections.tsv')))
    assert all(r['rule_reasons'] == r['all_reasons'] for r in plain.values())
    assert not [s for s, r in plain.items() if 'decision_changed_by_manual_pass' in r['notes']]
    info = _summary(fx_d.prefix)['information']
    assert (info['decision_changes'], info['manual_keeps_copy_or_leak']) == ([], [])
    path = _write_overrides(tmp_path / 't1.tsv', [('9101_batch0', 'exclude', 'the origin of the chain is dropped'),
                                                   ('9102_batch0', 'exclude', 'the original is dropped'),
                                                   ('9109_batch0', 'keep', 'the validation section is the copy'),
                                                   ('9109_batch1', 'keep', 'five shared cells are acceptable')])
    prefix = tmp_path / 't1' / 'p'
    code, so, se = run_cli(decide_cmd(fx_d.screen, prefix, '--no_plots', *D_ARGS, '--overrides', path,
                                      audit=fx_d.fx['audit_tsv']))
    assert code == 0, se
    secs = by_section(read_tsv(outputs(prefix, 'sections.tsv')))
    got = OrderedDict((s, (r['rule_decision'], r['rule_reasons'], r['decision'], r['decision_source'], r['all_reasons'],
                           [t for t in _tokens(r['notes']) if t.startswith('decision_changed_by_manual_pass')]))
                      for s, r in secs.items() if r['decision'] != r['rule_decision'] or s == '9102_batch2')
    assert got == OrderedDict([
        ('9101_batch0', ('review', 'shares_cells:9101_batch2:150,9110_batch0:100', 'exclude', 'manual', '', [])),
        ('9101_batch1', ('exclude', 'duplicate_of:9101_batch0', 'keep', 'rule', '',
                         ['decision_changed_by_manual_pass:9101_batch0'])),
        ('9101_batch2', ('review', 'shares_cells:9101_batch0:150', 'exclude', 'rule', 'duplicate_of:9101_batch1',
                         ['decision_changed_by_manual_pass:9101_batch0'])),
        ('9102_batch0', ('keep', '', 'exclude', 'manual', '', [])),
        ('9102_batch1', ('exclude', 'duplicate_of:9102_batch0', 'keep', 'rule', '',
                         ['decision_changed_by_manual_pass:9102_batch0'])),
        ('9102_batch2', ('exclude', 'duplicate_of:9102_batch0', 'exclude', 'rule', 'duplicate_of:9102_batch1', [])),
        ('9109_batch0', ('exclude', 'duplicate_of:9108_batch0', 'keep', 'manual',
                         'shares_heldout_cells:9108_batch0:260', [])),
        ('9109_batch1', ('review', 'shares_heldout_cells:9108_batch0:5', 'keep', 'manual',
                         'shares_heldout_cells:9108_batch0:5', []))])
    assert secs['9110_batch0']['decision'] == secs['9110_batch0']['rule_decision'] == 'review'
    assert 'duplicate_few_eligible' in secs['9110_batch0']['rule_reasons']
    assert 'duplicate_few_eligible' not in secs['9110_batch0']['all_reasons']
    # review rv-report-1: section 7's mark gives the first-pass tag that the row's final reasons no longer show
    assert (f"    9110_batch0: {secs['9110_batch0']['reason']}  [section line required: first-pass reasons hold "
            'duplicate_few_eligible (not in the final reasons: duplicate_few_eligible:9101_batch0:0.25)]'
            in _report(prefix)[1][7])
    info = _summary(prefix)['information']
    changes = OrderedDict((c['section'], c) for c in info['decision_changes'])
    assert list(changes) == [s for s in got if s != '9102_batch2']
    assert changes['9101_batch2'] == {
        'section': '9101_batch2', 'dataset_id': '9101', 'cells': int(secs['9101_batch2']['cells']),
        'rule_decision': 'review', 'rule_reasons': ['shares_cells:9101_batch0:150'], 'decision': 'exclude',
        'decision_source': 'rule', 'reason': 'duplicate_of:9101_batch1', 'all_reasons': ['duplicate_of:9101_batch1'],
        'override': '', 'manual_rows': ['9101_batch0']}
    assert [(c['decision_source'], c['override'], c['manual_rows']) for c in changes.values()] == [
        ('manual', '9101_batch0', []), ('rule', '', ['9101_batch0']), ('rule', '', ['9101_batch0']),
        ('manual', '9102_batch0', []), ('rule', '', ['9102_batch0']), ('manual', '9109_batch0', []),
        ('manual', '9109_batch1', [])]
    assert [(k['section'], k['copy_or_leak'], k['override']) for k in info['manual_keeps_copy_or_leak']] == [
        ('9109_batch0', ['duplicate_of:9108_batch0', 'shares_heldout_cells:9108_batch0:260'], '9109_batch0'),
        ('9109_batch1', ['shares_heldout_cells:9108_batch0:5'], '9109_batch1')]
    # report section 6 lists them: every changed row with both reason lists, then the manual keeps of copy or leak
    # rows (FIX_SPEC T1); the plain pass lists none
    six = _report(fx_d.prefix)[1][6]
    assert '  decisions that differ from the first pass (rule_decision; training rows, keep included): none' in six
    assert '  manual keeps of rows with a copy or leak tag: none' in six
    six = _report(prefix)[1][6]
    start = six.index('  decisions that differ from the first pass (rule_decision; training rows, keep included):')
    end = six.index('  manual keeps of rows with a copy or leak tag:')
    block = six[start + 1:end]
    assert [ln.split(' ')[4] for ln in block if not ln.startswith('      ')] == list(changes)
    cells = {s: secs[s]['cells'] for s in secs}
    assert block[:9] == [
        f"    9101_batch0 ({cells['9101_batch0']} cells): review -> exclude (manual, override 9101_batch0)",
        '      first-pass reasons: shares_cells:9101_batch2:150,9110_batch0:100',
        '      final reasons: (none); manual reason: the origin of the chain is dropped',
        f"    9101_batch1 ({cells['9101_batch1']} cells): exclude -> keep (rule, changed by the manual pass through "
        '9101_batch0)',
        '      first-pass reasons: duplicate_of:9101_batch0', '      final reasons: (none)',
        f"    9101_batch2 ({cells['9101_batch2']} cells): review -> exclude (rule, changed by the manual pass through "
        '9101_batch0)',
        '      first-pass reasons: shares_cells:9101_batch0:150', '      final reasons: duplicate_of:9101_batch1']
    assert six[end + 1:end + 3] == [
        f"    9109_batch0 ({cells['9109_batch0']} cells): exclude -> keep (override 9109_batch0): "
        'duplicate_of:9108_batch0;shares_heldout_cells:9108_batch0:260; reason: the validation section is the copy',
        f"    9109_batch1 ({cells['9109_batch1']} cells): review -> keep (override 9109_batch1): "
        'shares_heldout_cells:9108_batch0:5; reason: five shared cells are acceptable']
    assert f"  exclude 9101_batch2 ({cells['9101_batch2']} cells, rule) [changed by the manual pass]: " \
           'duplicate_of:9101_batch1' in six


def test_manual_pass_causes_of_fixture_d_at_the_default_floor_share(fx_d, tmp_path):
    """FIX_SPEC T1 (review rv-rules-1) at decide level: fixture D at the default --floor_share_exclude, where
    9110_batch0 (floor share 0.7475) is rule-excluded and is kept by hand here. It shares cells only with 9101_batch0,
    which is gone in the final pass of both cases, so its keep changes no other row. (a) 9101_batch0 has the audit
    verdict overlay and 9101_batch1 is excluded by hand: 9101_batch2 (freed) names 9101_batch1 only. (b) 9101_batch0
    is excluded by hand: 9101_batch1 (freed) and 9101_batch2 (now its copy) name 9101_batch0 only."""
    keep = ('9110_batch0', 'keep', 'floor share accepted on the map')
    for name, overlays, manual, want in (
            ('a', ('9101_batch0',), ('9101_batch1', 'exclude', 'dropped by hand'), {'9101_batch2': '9101_batch1'}),
            ('b', (), ('9101_batch0', 'exclude', 'dropped by hand'),
             {'9101_batch1': '9101_batch0', '9101_batch2': '9101_batch0'})):
        rows = [dict(r, verdict='overlay') if r['section'] in overlays else dict(r) for r in fx_d.fx['audit_rows']]
        audit = sss.write_audit_tsv(str(tmp_path / f'audit_t1_{name}.tsv'), rows)
        path = _write_overrides(tmp_path / f't1_{name}.tsv', [manual, keep])
        prefix = tmp_path / f't1_{name}' / 'p'
        code, so, se = run_cli(decide_cmd(fx_d.screen, prefix, '--no_plots', '--max_sections_per_hash', 4,
                                          '--overrides', path, audit=audit))
        assert code == 0, se
        secs = by_section(read_tsv(outputs(prefix, 'sections.tsv')))
        assert (secs['9110_batch0']['rule_decision'], secs['9110_batch0']['decision']) == ('exclude', 'keep')
        got = OrderedDict((s, [t for t in _tokens(r['notes']) if t.startswith('decision_changed_by_manual_pass')])
                          for s, r in secs.items() if r['split'] == 'train' and r['decision_source'] == 'rule'
                          and r['decision'] != r['rule_decision'])
        assert got == OrderedDict((s, [f'decision_changed_by_manual_pass:{m}']) for s, m in want.items()), (name, got)


# ------------------------------------------------------------------------------------------------------ 13. guard
def _guard_expected(fx, excluded):
    """Excluded share of the training cells per guard token, from the fixture description."""
    total, lost = Counter(), Counter()
    for s, d in fx['sections'].items():
        if d['split'] != 'train':
            continue
        n = int(d['kept'].sum())
        for token in (f"assay={d['assay']}", f"tissue={d['tissue'].replace(' ', '_')}",
                      f"condition={d['condition']}", f"dataset={d['dataset_id']}"):
            total[token] += n
            lost[token] += n if s in excluded else 0
    return {t: lost[t] / total[t] for t in total}


def test_composition_guard(fx_r, guard_inputs, tmp_path):
    fx = fx_r.fx

    def decide(name, *extra):
        prefix = tmp_path / name / 'p'
        code, so, se = run_cli(decide_cmd(fx_r.screen, prefix, '--no_plots', '--overrides', guard_inputs.path, *extra,
                                          audit=fx['audit_tsv']))
        assert code == 0, se
        return prefix, so
    prefix, so = decide('none_signed')
    summary = _summary(prefix)
    guard = summary['guard']
    assert sorted(guard['triggered']) == sorted(guard_inputs.tokens)
    dec = by_section(read_tsv(outputs(prefix, 'decisions_proposed.tsv')))
    excluded = {s for s, r in dec.items() if r['decision'] == 'exclude'}
    rule_excluded = {s for s, (d, _) in sss.FIXTURE_R_EXPECTED.items() if d == 'exclude'}
    assert excluded == rule_excluded | {f'9004_batch{k}' for k in range(6)}
    assert not any(r['decision'] == 'review' for r in dec.values())
    expected = _guard_expected(fx, excluded)
    groups = {g['token']: g for g in guard['groups']}
    assert set(groups) == set(expected)
    for token, share in expected.items():
        assert groups[token]['excluded_share'] == pytest.approx(share, abs=1e-6), token
        assert groups[token]['triggered'] is (token in guard_inputs.tokens), token
    assert [round(100 * groups[t]['excluded_share'], 1) for t in ('assay=xenium', 'tissue=skin', 'condition=healthy',
                                                                 'dataset=9013')] == [7.7, 10.1, 14.4, 25.5]
    assert 'tissue=lymph_node' in groups
    assert groups['dataset=9004']['by_tag'] == {'manual': 1.0}
    assert summary['not_written_because'] == ['triggered guard groups not signed off: ' + ' '.join(guard['triggered'])]
    assert _last_lines(so, 2) == ['DECISIONS NOT WRITTEN:'] + summary['not_written_because']
    report = outputs(prefix, 'report.txt').read_text()
    assert all(token in report for token in guard_inputs.tokens)
    coverage = read_tsv(outputs(prefix, 'gene_coverage.tsv'))
    lost_all = {r['gene'] for r in coverage if r['share_lost'] == '1'}
    assert lost_all == set(sss.panel_vocab('P4')) and len(lost_all) == 900
    assert all(float(r['share_lost']) < 1 for r in coverage if r['gene'] not in lost_all)
    assert guard['gene']['genes_over'] == 900 and guard['gene']['triggered'] is True
    # three of the four sign-offs: not written; all four: written
    for k in (0, 3):
        three = [t for i, t in enumerate(guard_inputs.tokens) if i != k]
        prefix, so = decide(f'three_{k}', '--guard_sign_off', *three)
        assert not outputs(prefix, 'decisions.tsv').exists()
        assert _summary(prefix)['not_written_because'] == [
            f'triggered guard groups not signed off: {guard_inputs.tokens[k]}']
    prefix, so = decide('all_signed', '--guard_sign_off', *guard_inputs.tokens)
    assert outputs(prefix, 'decisions.tsv').exists()
    assert _last_lines(so, 1) == ['decisions.tsv WRITTEN']
    assert _summary(prefix)['guard']['unsigned'] == []


# ------------------------------------------------------------------------------------------------------ 14. final file
def test_final_file_conditions(fx_r, fx_fail, guard_inputs, tmp_path):
    fx = fx_r.fx
    sign = ['--guard_sign_off', *guard_inputs.tokens]
    full = ['--overrides', guard_inputs.path, *sign]

    def run(name, screen, *extra, audit=fx['audit_tsv']):
        prefix = tmp_path / name / 'p'
        code, so, se = run_cli(decide_cmd(screen, prefix, '--no_plots', *extra, audit=audit))
        assert code == 0, (name, se)
        return prefix, _summary(prefix), so
    prefix_q, summary, so = run('qualifying', fx_r.screen, *full)
    final = outputs(prefix_q, 'decisions.tsv')
    assert summary['decisions_written'] is True and summary['not_written_because'] == []
    rows = scs.read_decisions_contract(str(final), final=True)
    assert len(rows) == 86 and not any(r['decision'] == 'review' for r in rows)
    assert {r['section'] for r in rows if r['source'] == 'manual'} == {r[0] for r in guard_inputs.rows}
    assert final.read_bytes() == outputs(prefix_q, 'decisions_proposed.tsv').read_bytes()
    assert _last_lines(so, 2) == [f'final decisions: {final}', 'decisions.tsv WRITTEN']
    with pytest.raises(scs.Failure, match='is a review row'):
        scs.read_decisions_contract(str(outputs(fx_r.prefix, 'decisions_proposed.tsv')), final=True)
    assert len(scs.read_decisions_contract(str(outputs(fx_r.prefix, 'decisions_proposed.tsv')))) == 86
    # each condition violated in turn
    one_less = _write_overrides(tmp_path / 'ov_one_less.tsv', [r for r in guard_inputs.rows if r[0] != '9005_batch0'])
    comp = write_composition(tmp_path / 'comp_without_failed.tsv', list(training_cells(fx).items()))
    cases = [
        ('no_overrides', fx_r.screen, sign, fx['audit_tsv'], 'no --overrides: decisions.tsv is written only'),
        ('review_left', fx_r.screen, ['--overrides', one_less, *sign], fx['audit_tsv'],
         '1 review rows remain (e.g. 9005_batch0)'),
        ('unsigned', fx_r.screen, ['--overrides', guard_inputs.path, '--guard_sign_off', *guard_inputs.tokens[:3]],
         fx['audit_tsv'], 'triggered guard groups not signed off: gene=coverage'),
        ('partial_flag', fx_r.screen, [*full, '--allow_partial'], fx['audit_tsv'],
         '--allow_partial (a partial screen is never final)'),
        ('unresolved', fx_fail.screen, [*full, '--allow_failed_files', '--corpus_sections', comp], fx_fail.audit_tsv,
         '1 unresolved failed files: xfx9002/xfx9002_batch9.h5ad [error'),
        ('no_audit', fx_r.screen, full, None, '--no_overlay_audit (the overlay audit was not used)'),
    ]
    for name, screen, extra, audit, reason in cases:
        prefix, summary, so = run(name, screen, *extra, audit=audit)
        reasons = summary['not_written_because']
        assert not outputs(prefix, 'decisions.tsv').exists(), name
        assert summary['decisions_written'] is False, name
        assert any(r.startswith(reason) for r in reasons), (name, reasons)
        assert len(reasons) == (2 if name == 'no_overrides' else 1), (name, reasons)
        assert _last_lines(so, len(reasons) + 1) == ['DECISIONS NOT WRITTEN:'] + reasons
    # --overwrite: an old decisions.tsv is deleted when the new run does not qualify
    code, so, se = run_cli(decide_cmd(fx_r.screen, prefix_q, '--no_plots', *full, '--allow_partial', '--overwrite',
                                      audit=fx['audit_tsv']))
    assert code == 0, se
    assert not final.exists() and outputs(prefix_q, 'decisions_proposed.tsv').exists()


def test_final_file_is_written_last(fx_r, guard_inputs, tmp_path, monkeypatch):
    """FIX_SPEC L6 (farm-compat-ops-2, r2-pass2-4): a qualifying decide validates the final decisions into a temporary
    file in the same folder, records its sha256 in summary outputs, writes the report and the summary, and moves the
    file into place as the very last step. A failure before that step (here in the summary's provenance, after the
    report) leaves neither the final file, also where an earlier pass wrote one, nor the temporary file."""
    fx = fx_r.fx
    full = ['--overrides', guard_inputs.path, '--guard_sign_off', *guard_inputs.tokens]
    prefix = tmp_path / 'l6' / 'p'
    code, so, se = run_cli(decide_cmd(fx_r.screen, prefix, '--no_plots', *full, audit=fx['audit_tsv']))
    assert code == 0, se
    final = outputs(prefix, 'decisions.tsv')
    summary = _summary(prefix)
    assert summary['decisions_written'] is True
    assert summary['outputs']['decisions.tsv'] == hashlib.sha256(final.read_bytes()).hexdigest()
    names, _ = scs._decide_outputs('p')
    assert list(summary['outputs']) == [n for n in names if n != 'summary.json']
    staged = Path(f'{final}.tmp-{os.getpid()}')
    seen = []

    def failing(*args, **kwargs):
        seen.append((staged.exists(), final.exists()))
        raise RuntimeError('killed before the summary was written')
    monkeypatch.setattr(scs, 'provenance', failing)
    with pytest.raises(RuntimeError, match='killed before the summary'):
        run_cli(decide_cmd(fx_r.screen, prefix, '--no_plots', *full, '--overwrite', audit=fx['audit_tsv']))
    monkeypatch.undo()
    assert seen == [(True, False)]               # validated and staged, not yet in place
    assert not final.exists() and not staged.exists()
    assert [p.name for p in final.parent.iterdir() if '.tmp-' in p.name] == []
    # not qualifying: no staged file, and summary outputs have no decisions.tsv
    assert 'decisions.tsv' not in _summary(fx_r.prefix)['outputs']


# ------------------------------------------------------------------------------------------------- 15. corpus sections
def test_corpus_sections_check(fx_r, tmp_path):
    fx = fx_r.fx
    cells = training_cells(fx)
    assert cells['9050_batch0'] == 1800

    def run(name, rows):
        comp = write_composition(tmp_path / f'{name}.tsv', rows)
        return run_cli(decide_cmd(fx_r.screen, tmp_path / name / 'p', '--no_plots', '--corpus_sections', comp,
                                  audit=fx['audit_tsv']))
    code, so, se = run('match', list(cells.items()))
    assert code == 0, se
    assert _summary(tmp_path / 'match' / 'p')['inputs']['corpus_sections']['rows'] == len(cells)
    bad = OrderedDict([
        ('extra', (list(cells.items()) + [('9001_batch42', 900)],
                   'sections of the composition that the screen did not measure: 9001_batch42')),
        ('missing', ([(s, n) for s, n in cells.items() if s != '9013_batch2'],
                     f"9013_batch2 ({cells['9013_batch2']} cells) is not in the composition")),
        ('n_parent', ([(s, n + (s == '9050_batch0')) for s, n in cells.items()],
                      '9050_batch0: N_parent 1801, the screen counts 1800 cells')),
        ('held_out', (list(cells.items()) + [('9041_batch0', 900)],
                      'held-out sections in the composition: 9041_batch0')),
    ])
    for name, (rows, message) in bad.items():
        code, so, se = run(name, rows)
        assert code == 1 and '--corpus_sections does not match the screen' in se and message in se, (name, se)


# ------------------------------------------------------------------------------------------------------ 16. duplicates
FIXTURE_D_DECISIONS = OrderedDict([
    ('9101_batch0', ('review', 'shares_cells:9101_batch2:150,9110_batch0:100')),
    ('9101_batch1', ('exclude', 'duplicate_of:9101_batch0')),
    ('9101_batch2', ('review', 'shares_cells:9101_batch0:150')),
    ('9102_batch0', ('keep', '')),
    ('9102_batch1', ('exclude', 'duplicate_of:9102_batch0')),
    ('9102_batch2', ('exclude', 'duplicate_of:9102_batch0')),
    *[(f'9103_batch{k}', ('keep', '')) for k in range(5)],
    *[(f'9104_batch{k}', ('keep', '')) for k in range(3)],
    ('9105_batch0', ('review', 'within_section_copies:0.1;shares_cells:9105_batch1:150')),
    ('9105_batch1', ('review', 'shares_cells:9105_batch0:150')),
    ('9105_batch2', ('keep', '')),
    ('9105_batch3', ('keep', '')),
    ('9106_batch0', ('review', 'duplicate_rows:0.047619')),
    ('9107_batch0', ('keep', '')),
    *[(f'9107_batch{k}', ('exclude', 'duplicate_of:9107_batch0')) for k in (1, 2, 3)],
    ('9108_batch0', ('held_out', '')),
    ('9109_batch0', ('exclude', 'duplicate_of:9108_batch0')),
    ('9109_batch1', ('review', 'shares_heldout_cells:9108_batch0:5')),
    ('9110_batch0', ('review', 'duplicate_few_eligible:9101_batch0:0.25')),   # its depth tags are not pinned
    ('9111_batch0', ('keep', '')),
    ('9111_batch1', ('keep', '')),
])
DUPLICATE_FAMILY = ('duplicate_of', 'shares_cells', 'shares_heldout_cells', 'duplicate_few_eligible',
                    'within_section_copies', 'duplicate_rows', 'duplicate_kept_manually')
# section_a, section_b, shared, share_a, share_b, relation (expected_chance 0 and beyond_chance true unless 9104)
FIXTURE_D_PAIRS = [
    ('9101_batch0', '9101_batch1', 300, '0.75', '0.75', 'duplicate_excluded_b'),
    ('9101_batch0', '9101_batch2', 150, '0.375', '0.375', 'partial'),
    ('9101_batch0', '9110_batch0', 100, '0.25', '1', 'duplicate_blocked_b'),
    ('9101_batch1', '9101_batch2', 250, '0.625', '0.625', 'partial'),
    ('9102_batch0', '9102_batch1', 240, '0.6', '0.6', 'duplicate_excluded_b'),
    ('9102_batch0', '9102_batch2', 240, '0.6', '0.6', 'duplicate_excluded_b'),
    ('9102_batch1', '9102_batch2', 240, '0.6', '0.6', 'partial'),
    ('9104_batch0', '9104_batch1', 100, '0.25', '0.25', 'chance'),
    ('9104_batch0', '9104_batch2', 100, '0.25', '0.25', 'chance'),
    ('9104_batch1', '9104_batch2', 100, '0.25', '0.25', 'chance'),
    ('9105_batch0', '9105_batch1', 150, '0.375', '0.375', 'partial'),
    ('9107_batch0', '9107_batch1', 400, '1', '1', 'duplicate_excluded_b'),
    ('9107_batch0', '9107_batch2', 400, '1', '1', 'duplicate_excluded_b'),
    ('9107_batch0', '9107_batch3', 400, '1', '1', 'duplicate_excluded_b'),
    ('9107_batch1', '9107_batch2', 400, '1', '1', 'partial'),
    ('9107_batch1', '9107_batch3', 400, '1', '1', 'partial'),
    ('9107_batch2', '9107_batch3', 400, '1', '1', 'partial'),
    ('9108_batch0', '9109_batch0', 260, '0.65', '0.65', 'duplicate_excluded_b'),
    ('9108_batch0', '9109_batch1', 5, '0.0125', '0.0125', 'heldout_sharing'),
]


def test_duplicates_of_fixture_d(fx_d):
    pairs = read_tsv(outputs(fx_d.prefix, 'section_pairs.tsv'))
    got = [(r['section_a'], r['section_b'], int(r['shared']), r['share_a'], r['share_b'], r['relation'],
            r['expected_chance'], r['beyond_chance']) for r in pairs]
    want = [p + (('196', 'false') if p[0].startswith('9104') else ('0', 'true')) for p in FIXTURE_D_PAIRS]
    assert got == want
    dec = by_section(read_tsv(outputs(fx_d.prefix, 'decisions_proposed.tsv')))
    assert list(dec) == list(FIXTURE_D_DECISIONS)
    for s, (decision, reason) in FIXTURE_D_DECISIONS.items():
        assert dec[s]['decision'] == decision, (s, dec[s])
        if s == '9110_batch0':
            family = [t for t in dec[s]['reason'].split(';') if t.split(':')[0] in DUPLICATE_FAMILY]
            assert ';'.join(family) == reason, dec[s]['reason']
        else:
            assert dec[s]['reason'] == reason, (s, dec[s]['reason'])
    secs = by_section(read_tsv(outputs(fx_d.prefix, 'sections.tsv')))
    for k in range(5):
        s = secs[f'9103_batch{k}']
        assert s['hash_common_cells'] == '30'
        assert (s['tx_median_basis'], s['tx_median_n_peers']) == ('dataset', '4')
    for k in range(4):
        assert secs[f'9105_batch{k}']['tx_median_basis'] == 'panel'
    assert secs['9101_batch0']['hash_common_cells'] == '0'
    assert _summary(fx_d.prefix)['pairs']['rows'] == 19


def _dup_pair(a, b, cells, shared, eligible=None, split=None):
    """A pair_rows() row of sections a and b (cells / eligible / split: section -> value) sharing `shared` cells,
    beyond chance."""
    eligible = eligible or cells
    split = split or {}
    ea, eb = eligible[a], eligible[b]
    return OrderedDict([('section_a', a), ('section_b', b), ('split_a', split.get(a, 'train')),
                        ('split_b', split.get(b, 'train')), ('cells_a', cells[a]), ('cells_b', cells[b]),
                        ('eligible_a', ea), ('eligible_b', eb), ('shared', shared), ('share_a', shared / ea),
                        ('share_b', shared / eb), ('share_cells_a', shared / cells[a]),
                        ('share_cells_b', shared / cells[b]), ('expected_chance', 0.0), ('beyond_chance', True),
                        ('relation', '')])


def _dup_info(cells, eligible=None, split=None, excluded=()):
    eligible = eligible or cells
    split = split or {}
    return OrderedDict((s, {'split': split.get(s, 'train'), 'cells': c, 'hash_eligible': eligible[s],
                            'excluded': s in excluded}) for s, c in cells.items())


def test_duplicate_pass_heldout_exclude_tag_and_rule_excluded_partner():
    """FIX_SPEC F1 (decide-rules-1): only a training section is gone. (a) a training copy of a held-out section with
    an exclude tag is excluded as its copy; (b) with a share below --dup_exclude_share it gets shares_heldout_cells;
    (d) a training copy of a rule-excluded training section is not excluded (the partner is already gone)."""
    args = scs.decide_defaults()
    cells = OrderedDict([('1_batch0', 400), ('1_batch1', 400)])
    held = {'1_batch0': 'validation'}
    # (a) H = 1_batch0 held out with an exclude tag, T = 1_batch1 holds 300 of its 400 cells (share 0.75)
    out = scs.duplicate_pass([_dup_pair('1_batch0', '1_batch1', cells, 300, split=held)],
                             _dup_info(cells, split=held, excluded={'1_batch0'}), {}, args)
    assert dict(out['excluded']) == {'1_batch1': '1_batch0'}
    assert out['relations'] == ['duplicate_excluded_b'] and out['tags']['1_batch1'] == []
    # (b) T shares 120 cells (share 0.3 < 0.5, >= --pair_min_cells): the sharing review names H
    out = scs.duplicate_pass([_dup_pair('1_batch0', '1_batch1', cells, 120, split=held)],
                             _dup_info(cells, split=held, excluded={'1_batch0'}), {}, args)
    assert dict(out['excluded']) == {} and out['relations'] == ['heldout_sharing']
    assert out['tags']['1_batch1'] == ['shares_heldout_cells:1_batch0:120']
    # (d) E = 1_batch0 rule-excluded (training), C = 1_batch1 its full copy: C stays, and E's pair is partial
    out = scs.duplicate_pass([_dup_pair('1_batch0', '1_batch1', cells, 400)], _dup_info(cells, excluded={'1_batch0'}),
                             {}, args)
    assert dict(out['excluded']) == {} and out['relations'] == ['partial']
    assert out['tags'] == {'1_batch0': [], '1_batch1': []}


def _decide_d_with_overlays(fx_d, tmp_path, name, overlays):
    """Decide fixture D (as fx_d does) with an audit that gives `overlays` the verdict overlay (rule tag
    audit_overlay): (decisions by section, relation by pair)."""
    rows = [dict(r, verdict='overlay') if r['section'] in overlays else dict(r) for r in fx_d.fx['audit_rows']]
    audit = sss.write_audit_tsv(str(tmp_path / f'audit_{name}.tsv'), rows)
    prefix = tmp_path / name / 'p'
    code, so, se = run_cli(decide_cmd(fx_d.screen, prefix, '--no_plots', *D_ARGS, audit=audit))
    assert code == 0, se
    dec = by_section(read_tsv(outputs(prefix, 'decisions_proposed.tsv')))
    pairs = {(r['section_a'], r['section_b']): r['relation'] for r in read_tsv(outputs(prefix, 'section_pairs.tsv'))}
    return dec, pairs


def test_rule_excluded_section_is_gone_for_the_duplicate_pass(fx_d, tmp_path):
    """FIX_SPEC F1 (c), mutant S51 / keyless (review tm-1): a training section excluded by a rule is already gone, so
    its copies are not excluded as copies of it and one copy stays. 9107_batch0 is the first of four identical
    sections; 9102_batch0 the first of three sections that share 240 cells. Only a decide-level test kills S51."""
    dec, pairs = _decide_d_with_overlays(fx_d, tmp_path, 'rule_gone', ('9107_batch0', '9102_batch0'))
    got = OrderedDict((s, (dec[s]['decision'], dec[s]['reason'])) for s in dec if s[:4] in ('9102', '9107'))
    assert got == OrderedDict([
        ('9102_batch0', ('exclude', 'audit_overlay')), ('9102_batch1', ('keep', '')),
        ('9102_batch2', ('exclude', 'duplicate_of:9102_batch1')),
        ('9107_batch0', ('exclude', 'audit_overlay')), ('9107_batch1', ('keep', '')),
        ('9107_batch2', ('exclude', 'duplicate_of:9107_batch1')),
        ('9107_batch3', ('exclude', 'duplicate_of:9107_batch1'))])
    assert pairs[('9107_batch0', '9107_batch1')] == 'partial'
    assert pairs[('9107_batch1', '9107_batch2')] == 'duplicate_excluded_b'
    assert pairs[('9102_batch1', '9102_batch2')] == 'duplicate_excluded_b'


def test_heldout_exclude_tag_does_not_protect_training_copies(fx_d, tmp_path):
    """FIX_SPEC F1 (c), decide level (decide-joins-1 / decide-rules-1): a held-out section is never gone, even with a
    rule exclude tag, so its training copy is excluded and the partial sharer is still reviewed."""
    dec, pairs = _decide_d_with_overlays(fx_d, tmp_path, 'heldout_tag', ('9108_batch0',))
    assert (dec['9108_batch0']['decision'], dec['9108_batch0']['reason']) == ('held_out', '')
    assert (dec['9109_batch0']['decision'], dec['9109_batch0']['reason']) == ('exclude', 'duplicate_of:9108_batch0')
    assert (dec['9109_batch1']['decision'], dec['9109_batch1']['reason']) == (
        'review', 'shares_heldout_cells:9108_batch0:5')
    assert pairs[('9108_batch0', '9109_batch0')] == 'duplicate_excluded_b'


def test_few_eligible_copy_is_reviewed_not_excluded():
    """FIX_SPEC N1 (3): the reviewer's direct duplicate_pass test of the few-eligible guard
    (r2b/fewelig/test_few_eligible_guard.py; kills mutant S24), independent of fixture D and of N1. x (400 cells,
    100 hash-eligible: 0.25 < --dup_min_eligible_share 0.5) has all its eligible cells in y: share_x = 1 >=
    --dup_exclude_share, but x is only reviewed (duplicate_few_eligible), never excluded."""
    args = scs.decide_defaults()
    info = OrderedDict([('1_batch0', {'split': 'train', 'cells': 400, 'hash_eligible': 100, 'excluded': False}),
                        ('1_batch1', {'split': 'train', 'cells': 400, 'hash_eligible': 400, 'excluded': False})])
    pairs = [_dup_pair('1_batch0', '1_batch1', {'1_batch0': 400, '1_batch1': 400}, 100,
                       eligible={'1_batch0': 100, '1_batch1': 400})]
    dup = scs.duplicate_pass(pairs, info, {}, args)
    assert dup['excluded'] == {}
    assert dup['tags']['1_batch0'] == ['duplicate_few_eligible:1_batch1:0.25']   # shared / cells of x
    assert dup['blocked'] == {'1_batch0': '1_batch1'}
    assert dup['relations'] == ['duplicate_blocked_a']
    assert dup['tags']['1_batch1'] == ['shares_cells:1_batch0:100']             # the partner still lists x


def test_floor_share_exclusion_of_fixture_d(fx_d, tmp_path):
    """FIX_SPEC N1 (2): fixture D decided at the default --floor_share_exclude (0.5). 9110_batch0 (training, floor
    share 0.7475) is excluded as floor_share_absolute and is therefore gone for the duplicate pass: 9101_batch0 no
    longer shares cells with it (shares_cells:9101_batch2:150 only) and their pair becomes partial (not
    duplicate_blocked_b). Nothing else moves. The setting is in the summary, report section 3 shows the class, and the
    composition guard counts the exclusion (dataset=9110 loses its only section)."""
    prefix = tmp_path / 'n1' / 'p'
    code, so, se = run_cli(decide_cmd(fx_d.screen, prefix, '--no_plots', '--max_sections_per_hash', 4,
                                      audit=fx_d.fx['audit_tsv']))
    assert code == 0, se
    dec = by_section(read_tsv(outputs(prefix, 'decisions_proposed.tsv')))
    off = by_section(read_tsv(outputs(fx_d.prefix, 'decisions_proposed.tsv')))
    assert (dec['9110_batch0']['decision'], dec['9110_batch0']['reason']) == ('exclude', 'floor_share_absolute:0.7475')
    assert (dec['9101_batch0']['decision'], dec['9101_batch0']['reason']) == ('review', 'shares_cells:9101_batch2:150')
    assert [s for s in dec if dec[s] != off[s]] == ['9101_batch0', '9110_batch0']
    assert (off['9110_batch0']['decision'], off['9101_batch0']['reason']) == (
        'review', 'shares_cells:9101_batch2:150,9110_batch0:100')
    secs = by_section(read_tsv(outputs(prefix, 'sections.tsv')))
    assert secs['9110_batch0']['floor_share'] == '0.7475'
    assert [s for s, r in secs.items() if 'floor_share_absolute' in r['all_reasons'] + r['notes']] == ['9110_batch0']
    pairs = read_tsv(outputs(prefix, 'section_pairs.tsv'))
    pairs_off = read_tsv(outputs(fx_d.prefix, 'section_pairs.tsv'))
    assert [(p['section_a'], p['section_b'], q['relation'], p['relation']) for p, q in zip(pairs, pairs_off)
            if p != q] == [('9101_batch0', '9110_batch0', 'duplicate_blocked_b', 'partial')]
    summary, summary_off = _summary(prefix), _summary(fx_d.prefix)
    assert (summary['settings']['thresholds']['floor_share_exclude'],
            summary_off['settings']['thresholds']['floor_share_exclude']) == (0.5, None)
    cells = int(dec['9110_batch0']['cells'])
    assert summary['reasons']['floor_share_absolute'] == {'sections': 1, 'cells': cells}
    group = next(g for g in summary['guard']['groups'] if g['token'] == 'dataset=9110')
    assert (group['excluded_sections'], group['excluded_cells'], group['triggered']) == (1, cells, True)
    assert group['by_tag'] == {'floor_share_absolute': 1.0}
    assert 'dataset=9110' in summary['guard']['triggered'] and 'dataset=9110' not in summary_off['guard']['triggered']
    section3 = outputs(prefix, 'report.txt').read_text().split('\n3. ')[1].split('\n4. ')[0]
    assert f'    floor_share_absolute: 1 sections, {cells} cells' in section3.split('\n')


def test_chance_pairs_with_copy_sized_shares_are_listed(fx_d, tmp_path, monkeypatch):
    """FIX_SPEC T2 (decide-joins-2, listing only): the summary lists every pair with relation chance and max(share_a,
    share_b) >= --dup_exclude_share, and counts the dataset units with peer_chance_rate > 0. Fixture D: none such pair
    (9104's chance pairs share 0.25), one unit (9104) with a positive rate; with (9107_batch0, 9107_batch1), two
    identical sections, forced to chance, that pair is listed."""
    info = _summary(fx_d.prefix)['information']
    secs = by_section(read_tsv(outputs(fx_d.prefix, 'sections.tsv')))
    unit_9104 = secs['9104_batch0']['dataset_unit']
    assert info['chance_pairs'] == []
    assert (info['peer_chance_units']['units'], info['peer_chance_units']['list']) == (1, [unit_9104])
    assert info['peer_chance_units']['of'] == len({r['dataset_unit'] for r in secs.values()})
    assert float(secs['9104_batch0']['peer_chance_rate']) > 0
    original = scs.pair_rows

    def forced(*a, **kw):
        rows = original(*a, **kw)
        for p in rows:
            if (p['section_a'], p['section_b']) == ('9107_batch0', '9107_batch1'):
                p['beyond_chance'] = False
        return rows
    monkeypatch.setattr(scs, 'pair_rows', forced)
    prefix = tmp_path / 't2' / 'p'
    code, so, se = run_cli(decide_cmd(fx_d.screen, prefix, '--no_plots', *D_ARGS, audit=fx_d.fx['audit_tsv']))
    assert code == 0, se
    pairs = {(r['section_a'], r['section_b']): r['relation'] for r in read_tsv(outputs(prefix, 'section_pairs.tsv'))}
    assert pairs[('9107_batch0', '9107_batch1')] == 'chance'
    assert [p for p, r in pairs.items() if r == 'chance'] == [
        ('9104_batch0', '9104_batch1'), ('9104_batch0', '9104_batch2'), ('9104_batch1', '9104_batch2'),
        ('9107_batch0', '9107_batch1')]
    assert _summary(prefix)['information']['chance_pairs'] == [{
        'section_a': '9107_batch0', 'section_b': '9107_batch1', 'split_a': 'train', 'split_b': 'train',
        'cells_a': int(secs['9107_batch0']['cells']), 'cells_b': int(secs['9107_batch1']['cells']), 'shared': 400,
        'share_a': 1.0, 'share_b': 1.0, 'expected_chance': 0.0}]
    # report section 9 (FIX_SPEC R5 / T2)
    units = f"  dataset units with peer_chance_rate > 0: 1 of {info['peer_chance_units']['of']}: {unit_9104}"
    nine = _report(fx_d.prefix)[1][9]
    assert '  pairs classed chance with a share of at least --dup_exclude_share (0.5): none' in nine and units in nine
    nine = _report(prefix)[1][9]
    i = nine.index('  pairs classed chance with a share of at least --dup_exclude_share (0.5): 1')
    assert nine[i + 1:i + 3] == [
        f"    9107_batch0 (train, {secs['9107_batch0']['cells']} cells) / 9107_batch1 (train, "
        f"{secs['9107_batch1']['cells']} cells): 400 shared cells, shares 1 / 1, expected by chance 0", units]


# ------------------------------------------------------------------------------------------------------ 17. near copies
def test_near_copies(fx_r, fx_d, tmp_path):
    near = read_tsv(outputs(fx_r.prefix, 'near_copies.tsv'))
    assert [(r['section_a'], r['section_b'], r['same_dataset'], r['tagged']) for r in near] == [
        ('9040_batch0', '9041_batch0', 'false', 'true')]
    assert float(near[0]['profile_r']) >= 0.995 and 0.8 <= float(near[0]['cells_ratio']) <= 1.25
    near_d = read_tsv(outputs(fx_d.prefix, 'near_copies.tsv'))
    pairs = {(r['section_a'], r['section_b']) for r in near_d}
    assert pairs == {('9111_batch0', '9111_batch1')} | {(f'9107_batch{i}', f'9107_batch{j}')
                                                        for i in range(4) for j in range(i + 1, 4)}
    assert all(r['same_dataset'] == 'true' and r['tagged'] == 'false' for r in near_d)
    assert all('possible_copy' not in r['reason'] for r in read_tsv(outputs(fx_d.prefix, 'decisions_proposed.tsv')))
    # candidates need the cells and bounding-box ratios: two-folder screens of xfx9040 and xfx9041
    fx = fx_r.fx
    names = write_names(tmp_path / 'names_near.txt', ['xfx9040', 'xfx9041'])
    for variant in ('original', 'first450'):
        root = tmp_path / f'root_{variant}'
        for folder in ('xfx9040', 'xfx9041'):
            shutil.copytree(Path(fx['roots'][0]) / folder, root / folder, copy_function=os.link)
        if variant == 'first450':
            path = root / 'xfx9040' / 'xfx9040_batch0.h5ad'
            os.remove(path)                                   # the hard link only; the fixture file stays
            sss.write_section_file(str(path), fx['sections']['9040_batch0'], np.arange(450))
        screen = tmp_path / f'screen_{variant}'
        code, so, se = run_cli(measure_r(fx, screen, names=[names], roots=[root]))
        assert code == 0, se
        prefix = tmp_path / f'near_{variant}' / 'p'
        code, so, se = run_cli(decide_cmd(screen, prefix, '--no_plots'))
        assert code == 0, se
        near = read_tsv(outputs(prefix, 'near_copies.tsv'))
        dec = by_section(read_tsv(outputs(prefix, 'decisions_proposed.tsv')))
        if variant == 'original':
            assert [(r['section_a'], r['section_b'], r['tagged']) for r in near] == [
                ('9040_batch0', '9041_batch0', 'true')]
            assert 'possible_copy:9041_batch0' in dec['9040_batch0']['reason'].split(';')
        else:
            assert near == []
            assert dec['9040_batch0']['cells'] == '450' and 'possible_copy' not in dec['9040_batch0']['reason']


# ------------------------------------------------------- 17b. killing tests of the mutation review (FIX_SPEC M)
# The tests that verify-tests-mutation.md and second-tests-mutation-2..5 (review_2026-12-18) specify for the confirmed
# findings tests-mutation-2..25 of the screen. Each docstring names its finding (tm-<k>) and the mutants it kills
# (S<nn>: the review's mutant ids). tm-1 (S51) is test_rule_excluded_section_is_gone_for_the_duplicate_pass (16),
# tm-9 (S56) test_area_columns_by_exact_name (3b); tm-16, -20, -21 and -23 belong to test_subsample_train_split.py.
# Most tests call one step directly, at the default thresholds, with section dicts that hold the keys the step
# reads; the two tm-6 tests measure and decide sections held by two files, end to end.
def test_chance_expectation_crosses_rates_and_eligible_counts():
    """tm-2 (S26; second-tests-mutation-2): E_ab = rate*_a x eligible_b + rate*_b x eligible_a with capped rates, on
    pairs of unequal size and rate (fixture D's only chance pairs, 9104, are symmetric: swapping the eligible counts
    there changes nothing). The pairs share far more or far fewer cells than chance can give, so no chance call of
    decide-joins-2's open design question is pinned."""
    args = scs.decide_defaults()

    def sec(name, split, eligible, rate, peer=NAN):
        return {'section': name, 'split': split, 'cells': eligible, 'hash_eligible': eligible, 'chance_rate': rate,
                'peer_chance_rate': peer}

    def one(a, b, shared):
        rows = scs.pair_rows([a, b], {(0, 1): shared}, args)
        info = OrderedDict((s['section'], {'split': s['split'], 'cells': s['cells'],
                                           'hash_eligible': s['hash_eligible'], 'excluded': False}) for s in (a, b))
        return rows[0], scs.duplicate_pass(rows, info, {}, args)

    big_heldout = sec('8_batch0', 'test', 1_000_000, 0.002)
    small_train = sec('8_batch1', 'train', 20_000, 4e-5)
    # every cell of the training section is in the held-out one: E = 0.002 x 20,000 + 4e-5 x 1,000,000 = 80
    row, dup = one(big_heldout, small_train, 20_000)
    assert row['expected_chance'] == pytest.approx(80.0) and row['beyond_chance'] is True
    assert dict(dup['excluded']) == {'8_batch1': '8_batch0'} and dup['relations'] == ['duplicate_excluded_b']
    # a quarter of it: test leakage below the exclusion gate is still reviewed
    row, dup = one(big_heldout, small_train, 5_000)
    assert row['beyond_chance'] is True and dup['relations'] == ['heldout_sharing']
    assert dup['tags']['8_batch1'] == ['shares_heldout_cells:8_batch0:5000']
    # the other direction; a's own rate 0.003 is capped at its peer median 0: E = 0 x 20,000 + 0.02 x 1,000,000
    row, dup = one(sec('7_batch0', 'train', 1_000_000, 0.003, peer=0.0), sec('7_batch1', 'train', 20_000, 0.02), 100)
    assert row['expected_chance'] == pytest.approx(20_000.0) and row['beyond_chance'] is False
    assert dup['relations'] == ['chance'] and not any(dup['tags'].values()) and not dup['excluded']


def _copy_choice(rows, shared_pairs):
    """tm-3: duplicate_pass over sections `rows` ((section, split, cells, hash_eligible) in natural order) and their
    pairs ((a, b, shared) through pair_rows; chance rate 0, so beyond chance): (excluded, relation by pair, tags)."""
    args = scs.decide_defaults()
    secs = [dict(section=s, split=sp, cells=c, hash_eligible=e, chance_rate=0.0) for s, sp, c, e in rows]
    idx = {s['section']: i for i, s in enumerate(secs)}
    pairs = scs.pair_rows(secs, {tuple(sorted((idx[a], idx[b]))): n for a, b, n in shared_pairs}, args)
    info = OrderedDict((s['section'], {'split': s['split'], 'cells': s['cells'], 'hash_eligible': s['hash_eligible'],
                                       'excluded': False}) for s in secs)
    out = scs.duplicate_pass(pairs, info, {}, args)
    return dict(out['excluded']), {(p['section_a'], p['section_b']): r for p, r in zip(pairs, out['relations'])}, \
        out['tags']


def test_two_copy_candidates_larger_share_is_excluded():
    """tm-3 (S02, and S02b: the share key dropped; second-tests-mutation-3): of two copy candidates the one with the
    larger share goes (A.4.7(4)5), although the natural-order key alone would drop the other. Fixture D's candidate
    pairs all have equal shares and cells, so only the natural-order key was ever exercised."""
    # a crop (600 cells) wholly inside the full section (1,000 cells): shares 1.0 / 0.6 -> the crop goes, although
    # it is the earlier one in natural order
    excl, rel, _ = _copy_choice([('9201_batch0', 'train', 600, 600), ('9201_batch1', 'train', 1000, 1000)],
                                [('9201_batch0', '9201_batch1', 600)])
    assert excl == {'9201_batch0': '9201_batch1'}
    assert rel[('9201_batch0', '9201_batch1')] == 'duplicate_excluded_a'
    # the share decides before the cell count: 9203_batch0 has MORE cells (1,200, 700 eligible) but the larger share
    # (1.0 vs 0.7), so it goes
    excl, rel, _ = _copy_choice([('9203_batch0', 'train', 1200, 700), ('9203_batch1', 'train', 1000, 1000)],
                                [('9203_batch0', '9203_batch1', 700)])
    assert excl == {'9203_batch0': '9203_batch1'}
    assert rel[('9203_batch0', '9203_batch1')] == 'duplicate_excluded_a'


def test_two_copy_candidates_equal_shares_fewer_cells_is_excluded():
    """tm-3 (S03, S02, and S03b: the cell key dropped; second-tests-mutation-3): equal shares, then the candidate
    with fewer cells goes."""
    # equal shares 0.8 / 0.8 (1,000 eligible each); 1,000 vs 1,200 cells -> the smaller (earlier) one goes
    excl, rel, _ = _copy_choice([('9202_batch0', 'train', 1000, 1000), ('9202_batch1', 'train', 1200, 1000)],
                                [('9202_batch0', '9202_batch1', 800)])
    assert excl == {'9202_batch0': '9202_batch1'}
    assert rel[('9202_batch0', '9202_batch1')] == 'duplicate_excluded_a'


def test_heldout_partner_is_never_a_copy_candidate():
    """tm-3 (S01; second-tests-mutation-3): a held-out section is never a candidate (A.4.7(4)1), whether it comes
    later in natural order or holds the larger share."""
    # symmetric pair, the held-out section is the LATER one: the training copy still goes
    excl, rel, _ = _copy_choice([('9204_batch0', 'train', 400, 400), ('9204_batch1', 'validation', 400, 400)],
                                [('9204_batch0', '9204_batch1', 300)])
    assert excl == {'9204_batch0': '9204_batch1'}
    assert rel[('9204_batch0', '9204_batch1')] == 'duplicate_excluded_a'
    # a held-out crop (600 cells) inside a training section (1,000 cells): only the training section is a candidate
    # (share 0.6), although the held-out one has the larger share
    excl, rel, _ = _copy_choice([('9205_batch0', 'validation', 600, 600), ('9205_batch1', 'train', 1000, 1000)],
                                [('9205_batch0', '9205_batch1', 600)])
    assert excl == {'9205_batch1': '9205_batch0'}
    assert rel[('9205_batch0', '9205_batch1')] == 'duplicate_excluded_b'


def test_heldout_sharing_counts_cells_not_share():
    """tm-5 (S07, and the controls S07_cells and 'never'; second-tests-mutation-5): A.4.7(5), G.5: a training section
    gets shares_heldout_cells from --pair_min_cells (3) shared cells with a held-out section, whatever share of the
    training section that is; a training partner needs share_self >= --dup_review_share. Fixture D's held-out pair (5
    of 400 cells, share 0.0125) cannot tell these two rules apart."""
    args = scs.decide_defaults()

    def run(rows, shared):
        secs = [OrderedDict([('section', s), ('split', split), ('cells', n), ('hash_eligible', e),
                             ('chance_rate', 0.0), ('peer_chance_rate', 0.0)]) for s, split, n, e in rows]
        pairs = scs.pair_rows(secs, shared, args)
        info = OrderedDict((s['section'], {'split': s['split'], 'cells': s['cells'],
                                           'hash_eligible': s['hash_eligible'], 'excluded': False}) for s in secs)
        res = scs.duplicate_pass(pairs, info, {}, args)
        return [(p['section_a'], p['section_b'], p['shared']) for p in pairs], res

    # 3 shared cells, training-side share 0.0002 (the sizes of decide pass 1's 1011_batch19 - 1022_batch17 pair)
    pairs, res = run([('9201_batch0', 'train', 15326, 14934), ('9202_batch0', 'test', 14252, 14154)], {(0, 1): 3})
    assert pairs == [('9201_batch0', '9202_batch0', 3)] and res['relations'] == ['heldout_sharing']
    assert res['tags'] == {'9201_batch0': ['shares_heldout_cells:9202_batch0:3'], '9202_batch0': []}
    assert dict(res['excluded']) == {} and dict(res['blocked']) == {}
    # a 500-cell held-out crop inside a 300,000-cell training section (share 0.0017)
    rows = [('9203_batch0', 'train', 300000, 300000), ('9204_batch0', 'validation', 20000, 20000)]
    pairs, res = run(rows, {(0, 1): 500})
    assert res['relations'] == ['heldout_sharing']
    assert res['tags'] == {'9203_batch0': ['shares_heldout_cells:9204_batch0:500'], '9204_batch0': []}
    # the same pair between two training sections: only the side with share >= --dup_review_share is tagged
    pairs, res = run([(s, 'train', n, e) for s, _, n, e in rows], {(0, 1): 500})
    assert res['relations'] == ['partial']
    assert res['tags'] == {'9203_batch0': [], '9204_batch0': ['shares_cells:9203_batch0:500']}
    # below --pair_min_cells there is no pair and no tag
    pairs, res = run(rows, {(0, 1): 2})
    assert pairs == [] and res['tags'] == {'9203_batch0': [], '9204_batch0': []}


def test_duplicate_pass_chain_order():
    """tm-14 (S54): pairs are processed by the larger share first, then by shared cells (A.4.7(4)). A (150 cells)
    shares 140 with B (1,000); B shares 700 with C (1,200). This pins today's result, where both A and B go
    (tm-24, a design item for the user: B is the kept partner of A's exclusion, yet B goes as a copy of C)."""
    args = scs.decide_defaults()
    cells = OrderedDict([('5_batch0', 150), ('5_batch1', 1000), ('5_batch2', 1200)])
    pairs = [_dup_pair('5_batch0', '5_batch1', cells, 140), _dup_pair('5_batch1', '5_batch2', cells, 700)]
    res = scs.duplicate_pass(pairs, _dup_info(cells), {}, args)
    assert dict(res['excluded']) == {'5_batch0': '5_batch1', '5_batch1': '5_batch2'}
    assert res['relations'] == ['duplicate_excluded_a', 'duplicate_excluded_a']


def test_duplicate_pass_share_and_size_boundaries():
    """tm-22 (S28): a training share of exactly --dup_exclude_share (0.5) makes a candidate; tm-25 (S27): fewer than
    --dup_min_cells (100) shared cells never exclude, they are reviewed as shares_cells."""
    args = scs.decide_defaults()
    cells = OrderedDict([('10_batch0', 1000), ('10_batch1', 2000)])
    res = scs.duplicate_pass([_dup_pair('10_batch0', '10_batch1', cells, 500)], _dup_info(cells), {}, args)
    assert dict(res['excluded']) == {'10_batch0': '10_batch1'}
    cells = OrderedDict([('11_batch0', 100), ('11_batch1', 1000)])
    res = scs.duplicate_pass([_dup_pair('11_batch0', '11_batch1', cells, 60)], _dup_info(cells), {}, args)
    assert dict(res['excluded']) == {} and res['relations'] == ['partial']
    assert res['tags']['11_batch0'] == ['shares_cells:11_batch1:60']


def test_hash_join_sums_the_smaller_multiplicity():
    """tm-8 (S15): a pair's shared cells sum min(mult_a, mult_b) over its common hashes."""
    args = scs.decide_defaults()
    h = np.arange(1, 1001, dtype=np.uint64)
    ma = np.ones(1000, np.int64)
    mb = np.ones(1000, np.int64)
    ma[:300] = 2           # a holds hashes 1..300 twice
    mb[300:600] = 2        # b holds hashes 301..600 twice
    secs = [{'_hashes': h[:600], '_hash_mult': ma[:600]}, {'_hashes': h, '_hash_mult': mb}]
    shared, common = scs.hash_join(secs, args)
    assert shared == {(0, 1): 600}
    assert common.tolist() == [0, 0]


def test_hash_join_at_the_section_limit():
    """tm-22 (S33): a hash held by exactly --max_sections_per_hash sections still forms pairs; only more sections make
    it a common cell (hash_common_cells)."""
    args = scs.decide_defaults(max_sections_per_hash=3)
    secs = [{'_hashes': np.array([7], np.uint64), '_hash_mult': np.ones(1, np.int64)} for _ in range(3)]
    shared, common = scs.hash_join(secs, args)
    assert shared == {(0, 1): 1, (0, 2): 1, (1, 2): 1}
    assert common.tolist() == [0, 0, 0]
    secs.append({'_hashes': np.array([7], np.uint64), '_hash_mult': np.ones(1, np.int64)})
    shared, common = scs.hash_join(secs, args)
    assert shared == {}
    assert common.tolist() == [1, 1, 1, 1]


def _pooling_file(path, X, ids, section, numbers, xy):
    uns = {'dataset_id': section.split('_')[0], 'batch': section.split('_')[1], 'assay': 'xenium', 'tissue': 'skin',
           'species': 'human', 'condition': 'healthy'}
    obs = OrderedDict([('cell_id', np.array([f'{section}_{i}' for i in numbers], dtype=object))])
    sss.write_h5ad(path, X, ids, obs=obs, obs_index=[f'c{i}' for i in numbers], spatial=xy, uns=uns)


def test_multi_file_section_is_pooled(tmp_path):
    """tm-6: a section held by two files is pooled, end to end (measure, then decide): for the hash join (S31: a copy
    of its second file is found), its gene totals (S32: top1_share over both files), its spacing (S16: the worse
    file) and its degenerate flag (S17: any file). 9301_batch0 has two files, the second with grid step 2 and another
    top gene; 9302_batch0 is a copy of that second file; 9303_batch0's second file has 2 positions. (S30, pooled hash
    multiplicities, needs a hash in both files of one section; its effect is nil on the real corpus.)"""
    ids = sss.panel_ids(90, 40)
    n = 150                          # >= --dup_min_cells (100) shared cells for the copy
    w1 = sss.gene_weights('k6', 'part1', np.arange(40))
    w2 = sss.gene_weights('k6', 'part2', np.arange(40))[::-1].copy()      # another top gene in part 2
    X1 = sss.draw_cells('k6:part1', n, 60, w1)
    X2 = sss.draw_cells('k6:part2', n, 60, w2)
    root = tmp_path / 'rootK6'
    xy1 = sss.grid(13, step=1.0)[:n]
    xy2 = sss.grid(13, step=2.0)[:n] + np.array([100.0, 0.0])
    _pooling_file(root / 'xfm9301-s1' / 'xfm9301_part1.h5ad', X1, ids, '9301_batch0', range(0, n), xy1)
    _pooling_file(root / 'xfm9301-s2' / 'xfm9301_part2.h5ad', X2, ids, '9301_batch0', range(n, 2 * n), xy2)
    _pooling_file(root / 'xfm9302' / 'xfm9302_batch0.h5ad', X2, ids, '9302_batch0', range(n), xy2)   # part 2 copied
    X3 = sss.draw_cells('k6:9303a', n, 60, w1)
    X4 = sss.draw_cells('k6:9303b', n, 60, w1)
    xy4 = np.array([[5.0, 5.0] if i % 2 else [6.0, 6.0] for i in range(n)])                 # 2 positions
    _pooling_file(root / 'xfm9303-s1' / 'xfm9303_part1.h5ad', X3, ids, '9303_batch0', range(0, n), xy1)
    _pooling_file(root / 'xfm9303-s2' / 'xfm9303_part2.h5ad', X4, ids, '9303_batch0', range(n, 2 * n), xy4)
    folders = ['xfm9301-s1', 'xfm9301-s2', 'xfm9302', 'xfm9303-s1', 'xfm9303-s2']
    names = write_names(tmp_path / 'names_k6.txt', folders)
    fx_s = dict(token_dict=sss.write_token_dict(str(tmp_path / 'tok_k6.pkl'), ids),
                heldout=sss.write_heldout(str(tmp_path / 'heldout_k6.py'), [], []))
    screen = tmp_path / 'screen_k6'
    code, so, se = run_cli(measure_cmd(fx_s, screen, names=[names], roots=[root]))
    assert code == 0, se
    prefix = tmp_path / 'd_k6' / 'p'
    code, so, se = run_cli(decide_cmd(screen, prefix, '--no_plots'))
    assert code == 0, se
    secs = by_section(read_tsv(outputs(prefix, 'sections.tsv')))
    dec = by_section(read_tsv(outputs(prefix, 'decisions_proposed.tsv')))
    pairs = [(r['section_a'], r['section_b'], int(r['shared']), r['relation'])
             for r in read_tsv(outputs(prefix, 'section_pairs.tsv'))]
    eligible2 = int((X2.sum(axis=1) >= 20).sum())
    assert ('9301_batch0', '9302_batch0', eligible2, 'duplicate_excluded_b') in pairs
    assert (dec['9302_batch0']['decision'], dec['9302_batch0']['reason']) == ('exclude', 'duplicate_of:9301_batch0')
    tot = (X1.sum(axis=0) + X2.sum(axis=0)).astype(float)
    assert float(secs['9301_batch0']['top1_share']) == pytest.approx(tot.max() / tot.sum(), rel=1e-5)
    assert float(secs['9301_batch0']['spacing']) == 2.0
    assert secs['9303_batch0']['degenerate'] == 'true'
    assert 'coordinates_degenerate' in dec['9303_batch0']['reason'].split(';')


def test_pooled_hash_multiplicities_add_up(tmp_path):
    """tm-6 (S30, beyond the verifier's test, which leaves S30 out as no real section holds a hash in two files): the
    hash join counts a hash held by both files of a section with the sum of its multiplicities. 9304_batch0's two
    files hold the same 150 count vectors (other cell ids and positions); 9305_batch0 holds them twice in one file.
    Their pair shares min(2, 2) = 2 cells per vector; counting each pooled hash once (S30) or reading only the first
    file (S31) gives 1."""
    ids = sss.panel_ids(90, 40)
    n = 150
    X = sss.draw_cells('k6:9304', n, 60, sss.gene_weights('k6', '9304', np.arange(40)))
    root = tmp_path / 'rootK6b'
    _pooling_file(root / 'xfm9304-s1' / 'xfm9304_part1.h5ad', X, ids, '9304_batch0', range(0, n), sss.grid(13)[:n])
    _pooling_file(root / 'xfm9304-s2' / 'xfm9304_part2.h5ad', X, ids, '9304_batch0', range(n, 2 * n),
                  sss.grid(13)[:n] + np.array([100.0, 0.0]))
    _pooling_file(root / 'xfm9305' / 'xfm9305_batch0.h5ad', np.vstack([X, X]), ids, '9305_batch0', range(2 * n),
                  sss.grid(18)[:2 * n])
    names = write_names(tmp_path / 'names_k6b.txt', ['xfm9304-s1', 'xfm9304-s2', 'xfm9305'])
    fx_s = dict(token_dict=sss.write_token_dict(str(tmp_path / 'tok_k6b.pkl'), ids),
                heldout=sss.write_heldout(str(tmp_path / 'heldout_k6b.py'), [], []))
    screen = tmp_path / 'screen_k6b'
    code, so, se = run_cli(measure_cmd(fx_s, screen, names=[names], roots=[root]))
    assert code == 0, se
    prefix = tmp_path / 'd_k6b' / 'p'
    code, so, se = run_cli(decide_cmd(screen, prefix, '--no_plots'))
    assert code == 0, se
    eligible = int((X.sum(axis=1) >= 20).sum())
    secs = by_section(read_tsv(outputs(prefix, 'sections.tsv')))
    assert [(secs[s]['n_files'], secs[s]['hash_eligible']) for s in ('9304_batch0', '9305_batch0')] == [
        ('2', str(2 * eligible)), ('1', str(2 * eligible))]
    pairs = read_tsv(outputs(prefix, 'section_pairs.tsv'))
    assert [(r['section_a'], r['section_b'], int(r['shared'])) for r in pairs] == [
        ('9304_batch0', '9305_batch0', 2 * eligible)]


def _depth_unit(cells, low, conditions=None):
    """tm-4 / tm-12 / tm-22: one dataset unit U of sections 9900_batch<k> for depth_rule. Dataset basis on the depth
    family, flagged low on tx_median and genes_median where `low`; no profile gate (r 0.99 >= 0.95), no cell-size
    gate and, unless `conditions` differ, no condition gate. The unit itself has no panel or bin flag."""
    n = len(cells)
    conditions = list(conditions or ['healthy'] * n)
    secs = []
    for k, (c, is_low, cond) in enumerate(zip(cells, low, conditions)):
        s = {'section': f'9900_batch{k}', 'cells': c, 'dataset_unit': 'U', 'condition': cond, 'profile_r': 0.99,
             'profile_threshold': 0.95, '_condition_k': conditions.count(cond), '_condition_n': n,
             'density_ratio': 0.5, 'area_ratio': 1.0}
        for m in scs.DEPTH_FAMILY:
            s[f'{m}_basis'] = 'dataset'
            s[f'{m}_flag'] = 'low' if is_low and m in ('tx_median', 'genes_median') else ''
        secs.append(s)
    unit = {'sections': secs}
    for m in scs.DEPTH_FAMILY:
        unit[f'{m}_basis'], unit[f'{m}_flag'] = 'panel', ''
    return secs, {'U': unit}


LOW_DATASET = ['low_dataset:tx_median,genes_median']


def test_depth_rule_unit_mass_gate_either_share():
    """tm-4 (S05: 'or' -> 'and'; X1 / X2: a clause dropped; X3: >= instead of >; second-tests-mutation-4): A.4.6 gate
    4, unit_bimodal when the unit's low sections (dataset basis, tx_median or genes_median) are more than
    --unit_mass_share of its sections OR of its cells. Fixture R's only bimodal unit (9002, 3 of 6 equal sections)
    meets both at once, so it cannot tell 'or' from 'and' or a dropped clause."""
    args = scs.decide_defaults()
    assert args.unit_mass_share == 0.25 and args.min_unit_sections == 5
    # the cells alone: 1 of 5 sections (0.2) holding 400,000 of 1,000,000 cells (0.4)
    secs, units = _depth_unit([400000] + [150000] * 4, [True] + [False] * 4)
    assert scs.depth_rule(secs[0], units, args) == ([], LOW_DATASET + ['unit_bimodal:1/5'])
    # the sections alone: 2 of 5 sections (0.4) holding 100,000 of 1,000,000 cells (0.1)
    secs, units = _depth_unit([50000, 50000] + [300000] * 3, [True, True] + [False] * 3)
    for s in secs[:2]:
        assert scs.depth_rule(s, units, args) == ([], LOW_DATASET + ['unit_bimodal:2/5'])
    # neither (strictly more than 0.25 is needed): 1 of 5 sections holding 250,000 of 1,000,000 cells
    secs, units = _depth_unit([250000] + [187500] * 4, [True] + [False] * 4)
    assert scs.depth_rule(secs[0], units, args) == (['outlier_dataset:tx_median,genes_median'], [])


def test_depth_rule_nan_profile_and_a_half_condition_split():
    """tm-12 (S35): a NaN profile_r gates (profile_differs:nan, review), it does not let the outlier be excluded.
    tm-22 (S36): a unit split exactly half by condition (k/n = --condition_min_share 0.5) is not a condition minority,
    so the outlier is excluded."""
    args = scs.decide_defaults()
    secs, units = _depth_unit([100000] + [225000] * 4, [True] + [False] * 4)
    secs[0]['profile_r'] = NAN
    assert scs.depth_rule(secs[0], units, args) == ([], LOW_DATASET + ['profile_differs:nan'])
    secs[0]['profile_r'], secs[0]['profile_threshold'] = 0.99, NAN       # a NaN threshold gates as well
    assert scs.depth_rule(secs[0], units, args) == ([], LOW_DATASET + ['profile_differs:0.99'])
    conditions = ['healthy'] * 3 + ['psoriasis'] * 3
    secs, units = _depth_unit([100000] + [180000] * 5, [True] + [False] * 5, conditions)
    assert (secs[0]['_condition_k'], secs[0]['_condition_n']) == (3, 6)
    assert scs.depth_rule(secs[0], units, args) == (['outlier_dataset:tx_median,genes_median'], [])
    # one more psoriasis section: 3 of 7 healthy is a minority (review)
    secs, units = _depth_unit([100000] + [150000] * 6, [True] + [False] * 6, conditions + ['psoriasis'])
    assert scs.depth_rule(secs[0], units, args) == ([], LOW_DATASET + ['condition_minority:healthy:3/7'])


def test_rule_pass_shares_and_thresholds():
    """tm-7 (S04): duplicate_rows is a share of hash_eligible, not of cells. tm-22 (S29): exactly
    --dup_rows_exclude (0.05) excludes. tm-11 (S34): a gene-dropout count is reached at min(--dropout_min_genes,
    ceil(--dropout_min_share x |G|)), checked at real panel sizes from both sides; since FIX_SPEC R1 it gives the note
    gene_dropouts:<n>, never a review tag. On test_floor_share_absolute_rule's quiet section (6b)."""
    args = scs.decide_defaults()

    def run(**kw):
        s = _rule_section()
        s.update(kw)
        excl, review = scs.rule_pass(s, {'u': {'sections': [s]}}, None, args)
        return excl, review, s['_notes']
    assert run(cells=1000, hash_eligible=600, hash_repeats_same_xy=36) == (['duplicate_rows:0.06'], [], [])
    assert run(cells=1000, hash_eligible=1000, hash_repeats_same_xy=50) == (['duplicate_rows:0.05'], [], [])
    assert run(cells=1000, hash_eligible=1000, hash_repeats_same_xy=49) == ([], ['duplicate_rows:0.049'], [])
    for n_g, n_drop, note in ((5000, 5, True), (5000, 4, False),     # Xenium 5K panel: need = min(5, 50) = 5
                              (300, 3, True), (300, 2, False)):      # 300-gene panel: need = min(5, 3) = 3
        want = [f'gene_dropouts:{n_drop}'] if note else []
        assert run(gene_dropouts=n_drop, _n_G=n_g) == ([], [], want), (n_g, n_drop)


def _flag_section(name, unit, tx, assay='xenium', panel='P', size='700-1500'):
    s = {'section': name, 'dataset_unit': unit, 'peer_group': f'{assay}|{panel}', '_assay': assay, 'size_bin': size,
         '_notes': []}
    for m in scs.METRIC_SPECS:
        s[m] = NAN
    s['tx_median'] = tx
    return s


def test_section_flags_panel_peers_exclude_the_own_unit():
    """tm-13 (S43): panel peers are the sections of the panel group's OTHER dataset units; tm-22 (S14): exactly
    --min_group_sections (5) panel peers are enough for the panel basis. A 2-section unit (too small for the dataset
    basis) plus 5 single-section units of one panel."""
    args = scs.decide_defaults()
    secs = [_flag_section('20_batch0', 'uA', 60), _flag_section('20_batch1', 'uA', 62)] + [
        _flag_section(f'{21 + k}_batch0', f'u{k}', 200 + 10 * k) for k in range(5)]
    units = OrderedDict()
    for s in secs:
        units.setdefault(s['dataset_unit'], {'sections': []})['sections'].append(s)
    scs.section_flags(secs, units, args)
    a = secs[0]
    assert (a['tx_median_basis'], a['tx_median_n_peers']) == ('panel', 5)
    assert a['tx_median_peer_median'] == pytest.approx(220.0)
    assert sorted(p['section'] for p in a['_peers']['tx_median']) == [f'{21 + k}_batch0' for k in range(5)]


def _profile_section(name, totals, genes):
    order = np.argsort(np.asarray(genes, dtype='U'))
    ids = np.asarray(genes, dtype='U')[order]
    return {'section': name, '_gene_set': frozenset(genes), '_gene_ids': ids,
            '_gene_totals': np.asarray(totals, np.float64)[order]}


def test_unit_profiles_edges():
    """tm-18: gene dropouts only in units of >= 5 sections (S21); profile_r against median(ln1p CPM) of the peers,
    which differs from ln1p(median CPM) for an even number of peers (S20)."""
    args = scs.decide_defaults()
    rng = np.random.default_rng(7)
    genes = [f'ENSG{k:05d}' for k in range(40)]
    base = rng.uniform(50, 500, size=40)
    # 4 sections; the first has gene 0 dropped out: no dropout count in a unit of 4
    members = []
    for k in range(4):
        t = base * rng.uniform(0.7, 1.3, size=40)
        if k == 0:
            t[0] = 0.0
        members.append(_profile_section(f'30_batch{k}', t, genes))
    scs.unit_profiles({'u30': {'sections': members}}, args)
    assert all(is_nan(s['gene_dropouts']) and s['dropout_genes'] == '' for s in members)
    # 5 sections (4 peers each): profile_r of the first against a dense reference
    members = [_profile_section(f'31_batch{k}', base * rng.uniform(0.5, 1.5, size=40), genes) for k in range(5)]
    scs.unit_profiles({'u31': {'sections': members}}, args)
    M = np.vstack([s['_gene_totals'] for s in members])
    cpm = 1e6 * M / M.sum(axis=1, keepdims=True)
    lc = np.log1p(cpm)
    sel = np.median(cpm[1:], axis=0) >= args.profile_min_cpm
    want = float(np.corrcoef(lc[0, sel], np.median(lc[1:][:, sel], axis=0))[0, 1])
    assert members[0]['profile_r'] == pytest.approx(want, rel=1e-12, abs=1e-15)


def _near_section(name, split, cells, w, h, genes, totals, dataset=None):
    order = np.argsort(np.asarray(genes, dtype='U'))
    return {'section': name, 'split': split, 'dataset_id': dataset or name.split('_')[0], '_assay': 'xenium',
            'cells': cells, 'x_min': 0.0, 'x_max': float(w), 'y_min': 0.0, 'y_max': float(h),
            '_gene_set': frozenset(genes), '_gene_ids': np.asarray(genes, dtype='U')[order],
            '_gene_totals': np.asarray(totals, np.float64)[order]}


def test_near_copies_one_condition_at_a_time():
    """tm-15: a rotated copy matches (S44); shared genes count against the LARGER gene set (S45); the cell-count
    ratio alone rules a pair out (S19)."""
    args = scs.decide_defaults()
    rng = np.random.default_rng(3)
    g5k = [f'ENSG{k:05d}' for k in range(5000)]
    t5k = rng.uniform(1, 100, size=5000)
    # x and y extents exchanged, train vs held out of another dataset
    near = scs.near_copies([_near_section('8001_batch0', 'train', 10000, 1000, 500, g5k, t5k),
                            _near_section('8002_batch0', 'test', 10000, 500, 1000, g5k, t5k)], args)
    assert [(r['section_a'], r['section_b'], r['rotated'], r['tagged']) for r in near] == [
        ('8001_batch0', '8002_batch0', True, True)]
    # a 480-gene panel inside a 5,000-gene panel: not a near copy
    near = scs.near_copies([_near_section('8003_batch0', 'train', 10000, 1000, 1000, g5k[:480], t5k[:480]),
                            _near_section('8004_batch0', 'train', 10000, 1000, 1000, g5k, t5k)], args)
    assert near == []
    # identical genes and extents, twice the cells: not a near copy
    near = scs.near_copies([_near_section('8005_batch0', 'train', 10000, 1000, 1000, g5k, t5k),
                            _near_section('8006_batch0', 'train', 20000, 1000, 1000, g5k, t5k)], args)
    assert near == []


def _provider_file(tmp_path, name, obs_extra, n=120, index_name=None):
    """tm-10 / tm-17: one small Xenium-like file of section 9401_batch0, measured with measure_file: (row, X)."""
    ids = sss.panel_ids(90, 40)
    w = sss.gene_weights('k', name, np.arange(40))
    X = sss.draw_cells(f'k:{name}', n, 60, w)
    obs = OrderedDict([('cell_id', np.array([f'9401_batch0_{i}' for i in range(n)], dtype=object))])
    obs.update(obs_extra)
    path = tmp_path / 'xfk9401' / f'{name}.h5ad'
    uns = {'dataset_id': '9401', 'batch': 'batch0', 'assay': 'xenium', 'tissue': 'skin', 'species': 'human',
           'condition': 'healthy'}
    sss.write_h5ad(path, X, ids, obs=obs, obs_index=[f'c{i}' for i in range(n)], spatial=sss.grid(11)[:n], uns=uns)
    if index_name:
        import h5py
        with h5py.File(path, 'r+') as f:
            f['obs'].move('_index', index_name)
            f['obs'].attrs['_index'] = index_name
    settings = argparse.Namespace(hash_min_transcripts=20.0, tile_spacings=25.0, tile_min_cells=20,
                                  dead_tile_factor=0.25, downsample=50000, seed=0, heldout_split={})
    info = {'folder': 'xfk9401', 'dataset_id': '9401', 'root': str(tmp_path), 'file': path.name, 'file_index': 0}
    return scs.measure_file(str(path), info, frozenset(ids), settings)['row'], X


def test_control_columns_and_an_obs_index_by_its_attribute(tmp_path):
    """tm-10 (S08): Xenium's unassigned codewords are 'other' controls, not negative ones (A.3.4). tm-17 (S55): an obs
    index stored under another name than '_index' is found through the group's _index attribute (107 real files),
    so original_cell_id is compared with it."""
    n = 120
    ctl = OrderedDict([('transcript_counts', np.full(n, 100.0)), ('control_probe_counts', np.full(n, 1.0)),
                       ('control_codeword_counts', np.full(n, 1.5)), ('unassigned_codeword_counts', np.full(n, 8.0)),
                       ('deprecated_codeword_counts', np.full(n, 1.0)), ('genomic_control_counts', np.full(n, 1.0))])
    row, _ = _provider_file(tmp_path, 'controls', ctl, n=n)
    assert row['neg_control_columns'] == 'control_probe_counts,control_codeword_counts'
    assert row['other_control_columns'] == ('unassigned_codeword_counts,deprecated_codeword_counts,'
                                            'genomic_control_counts')
    assert row['neg_control_share'] == pytest.approx(2.5 / 102.5)
    assert row['other_control_share'] == pytest.approx(10.0 / 110.0)
    orig = np.array([f'c{i}' for i in range(n)], dtype=object)
    orig[:12] = 'other'                                        # 10 % differ
    row, _ = _provider_file(tmp_path, 'cell_index', OrderedDict([('original_cell_id', orig)]), n=n, index_name='cell')
    assert row['status'] == 'ok' and row['original_id_match_share'] == pytest.approx(0.9)


def test_decisions_contract_refuses_heldout_decisions_and_order(tmp_path):
    """tm-19 (S38, S39): the E.1 validator refuses a held-out row with another decision, and rows out of natural
    order."""
    header = '\t'.join(scs.DECISION_COLUMNS) + '\n'
    rows = ['9001_batch2\t9001\ttrain\t10\tkeep\t\trule\n', '9001_batch10\t9001\ttest\t10\theld_out\t\trule\n']
    p = tmp_path / 'ok_decisions_proposed.tsv'
    p.write_text(header + ''.join(rows))
    assert len(scs.read_decisions_contract(p)) == 2
    p = tmp_path / 'heldout_decisions_proposed.tsv'
    p.write_text(header + rows[0] + rows[1].replace('held_out', 'keep'))
    with pytest.raises(scs.Failure, match='the held-out section 9001_batch10 is keep'):
        scs.read_decisions_contract(p)
    p = tmp_path / 'order_decisions_proposed.tsv'
    p.write_text(header + rows[1] + rows[0])
    with pytest.raises(scs.Failure, match='not in natural order'):
        scs.read_decisions_contract(p)


def test_guard_boundaries():
    """tm-22 (S48): an assay, tissue or condition group triggers only above --guard_share (0.25); tm-25 (S18): a
    dataset triggers at --guard_dataset_share (0.5) already. Equal cell counts make the shares exact (the guard share
    is cell-weighted)."""
    args = scs.decide_defaults()
    secs = [{'section': f'40_batch{k}', 'cells': 100, 'assay': 'xenium', 'tissue': 'skin', 'condition': 'healthy',
             'dataset_id': '40', '_gene_set': frozenset(), '_symbols': {}} for k in range(4)]
    secs += [{'section': f'41_batch{k}', 'cells': 100, 'assay': 'merfish', 'tissue': 'lung', 'condition': 'disease',
              'dataset_id': '41', '_gene_set': frozenset(), '_symbols': {}} for k in range(2)]
    dec = {s['section']: {'decision': 'keep', 'source': 'rule', 'tags': []} for s in secs}
    dec['40_batch0'] = {'decision': 'exclude', 'source': 'rule', 'tags': ['outlier_dataset']}   # 1/4 of xenium
    dec['41_batch0'] = {'decision': 'exclude', 'source': 'rule', 'tags': ['outlier_dataset']}   # 1/2 of dataset 41
    g = scs.composition_guard(secs, dec, args)
    shares = {e['token']: e['excluded_share'] for e in g['groups']}
    assert (shares['assay=xenium'], shares['dataset=40'], shares['dataset=41']) == (0.25, 0.25, 0.5)
    assert 'assay=xenium' not in g['triggered'] and 'dataset=40' not in g['triggered']
    assert 'dataset=41' in g['triggered']


# -------------------------------------------------- 17c. killing tests of the fix round's mutation review (rv-mut-1..7)
# The tests that verify-rv-mutation (fix_2026-12-19/notes/verify-rv-mutation_tests.py.txt) specifies for the confirmed
# findings rv-mut-1..7 of the screen; rv-mut-9 belongs to test_subsample_train_split.py. Each docstring names its
# finding (rv-mut-<k>) and the mutants it kills (N<nn>: the ids of fix_2026-12-19/notes/rv-mutation.md). The bodies
# are the verifier's; only the names (test_rvkill_* / test_vkill_* there) and the docstrings' first words differ.
def test_manual_keep_of_a_rule_excluded_section_is_not_gone():
    """rv-mut-2 (N03; F1's `fixed.get(s) != 'keep'`): a rule-excluded training section E kept by hand is not gone, so
    its full training copy C is excluded as a copy of E, and E carries duplicate_kept_manually."""
    args = scs.decide_defaults()
    cells = OrderedDict([('1_batch0', 400), ('1_batch1', 400)])
    out = scs.duplicate_pass([_dup_pair('1_batch0', '1_batch1', cells, 400)], _dup_info(cells, excluded={'1_batch0'}),
                             {'1_batch0': 'keep'}, args)
    assert dict(out['excluded']) == {'1_batch1': '1_batch0'}
    assert out['relations'] == ['duplicate_excluded_b']
    assert out['notes']['1_batch0'] == ['duplicate_kept_manually:1_batch1']
    assert out['gone'] == {'1_batch1'}


def test_manual_keep_of_a_rule_excluded_section_keeps_its_heldout_tags():
    """rv-mut-2, held-out variant (N03): a rule-excluded training section E kept by hand is not gone, so it keeps the
    sharing review against a held-out section H: below --dup_exclude_share the tag shares_heldout_cells:H:<n>; at or
    above it also the note duplicate_kept_manually:H (the pair is blocked)."""
    args = scs.decide_defaults()
    cells = OrderedDict([('1_batch0', 400), ('1_batch1', 400)])
    held = {'1_batch1': 'test'}
    for shared, notes, rel in ((120, [], 'heldout_sharing'),
                               (300, ['duplicate_kept_manually:1_batch1'], 'duplicate_blocked_a')):
        out = scs.duplicate_pass([_dup_pair('1_batch0', '1_batch1', cells, shared, split=held)],
                                 _dup_info(cells, split=held, excluded={'1_batch0'}), {'1_batch0': 'keep'}, args)
        assert out['tags']['1_batch0'] == [f'shares_heldout_cells:1_batch1:{shared}'], shared
        assert out['notes']['1_batch0'] == notes and out['relations'] == [rel], shared
        assert out['gone'] == set() and dict(out['excluded']) == {}, shared
        # without the manual keep E is gone: no tag, no note
        out = scs.duplicate_pass([_dup_pair('1_batch0', '1_batch1', cells, shared, split=held)],
                                 _dup_info(cells, split=held, excluded={'1_batch0'}), {}, args)
        assert out['tags']['1_batch0'] == [] and out['notes']['1_batch0'] == [] and out['gone'] == {'1_batch0'}


def test_gene_dropout_list_holds_only_noted_sections():
    """rv-mut-6 (N08; R1): the gene-dropout list holds the sections with the NOTE (n >= need), not every section with
    a dropout: 1_batch1 (2 dropouts, below need, no note) is not listed."""
    base = {'dataset_id': '1', 'dataset_unit': '1|u', 'split': 'train', 'cells': 100}
    secs = [dict(base, section='1_batch0', gene_dropouts=6, dropout_genes='a,b,c,d,e', _dropout_note=True),
            dict(base, section='1_batch1', gene_dropouts=2, dropout_genes='a,b', _dropout_note=False)]
    info = scs.information_lines(secs, {'1|u': {'dataset_id': '1'}})
    assert [(e['unit'], [r['section'] for r in e['sections']]) for e in info['gene_dropouts']] == [
        ('1|u', ['1_batch0'])]


def test_alignment_member_by_original_id_or_n_genes_below_alone():
    """rv-mut-3 (N19, also N18; R2 members: at least one of the FOUR metrics finite): a sibling whose only finite
    metric is original_id_match_share (or n_genes_below_share) counts in n: 1 of 3, a review tag, not 1 of 2
    (dataset-wide)."""
    for kw in (dict(exceed=NAN, spearman=NAN, om=1.0), dict(exceed=NAN, spearman=NAN, below=0.0)):
        secs = [_align_sec('6_batch0', exceed=0.4), _align_sec('6_batch1'), _align_sec('6_batch2', **kw)]
        review, got, _ = _align_run(secs)
        assert [(s['_align_member'], s['_align_n']) for s in secs] == [(True, 3)] * 3, kw
        assert review['6_batch0'] == ['before', 'obs_misaligned:provider_exceed=0.4', 'after'] and got == [], kw


def test_top_gene_and_cell_loss_on_the_swapped_bases_are_notes(fx_r, tmp_path, monkeypatch):
    """rv-mut-1 (N25 / N26 / N68, also N67; R3 / R4 with the bases swapped against
    test_top_gene_and_cell_loss_against_other_datasets_are_notes): 9007_batch0 reads top1_share_basis 'bin' and
    9013_batch7 spacing_basis 'panel'; both are keep with the notes top_gene_vs_bin and cell_loss_vs_panel and no tag,
    and the information lists name the bases."""
    force = {'9007_batch0': ('top1_share', 'bin'), '9013_batch7': ('spacing', 'panel')}
    original = scs.rule_pass

    def wrapped(s, *a, **kw):
        if s.get('section') in force:
            metric, basis = force[s['section']]
            s[f'{metric}_basis'] = basis
        return original(s, *a, **kw)
    monkeypatch.setattr(scs, 'rule_pass', wrapped)
    prefix = tmp_path / 'swap' / 'p'
    code, so, se = run_cli(decide_cmd(fx_r.screen, prefix, '--no_plots', audit=fx_r.fx['audit_tsv']))
    assert code == 0, se
    plain = by_section(read_tsv(outputs(fx_r.prefix, 'sections.tsv')))
    probe = by_section(read_tsv(outputs(prefix, 'sections.tsv')))
    notes = {'9007_batch0': 'top_gene_vs_bin:ENSG90700000000:0.399583', '9013_batch7': 'cell_loss_vs_panel:2'}
    for s in force:
        assert plain[s]['decision'] == 'review' and probe[s]['decision'] == 'keep', probe[s]
        assert not [t for t in _tokens(probe[s]['all_reasons']) if t.startswith(('top_gene:', 'cell_loss:'))]
        assert notes[s] in _tokens(probe[s]['notes'])
    info = _summary(prefix)['information']
    assert [(ln['dataset_id'], ln['bases'], [r['section'] for r in ln['sections']]) for ln in info['top_gene_vs']] == [
        ('9007', ['bin'], ['9007_batch0'])]
    assert [(ln['dataset_id'], ln['bases'], [r['section'] for r in ln['sections']]) for ln in info['cell_loss_vs']] == [
        ('9013', ['panel'], ['9013_batch7'])]


def test_area_ratio_to_the_spacing_peers_with_the_same_column():
    """rv-mut-4 (N29 / N30 / N31; R4's area ratio where known): area_median over the median area_median of the spacing
    peers with the SAME area column (finite only), and the number of those peers; unknown without an area column."""
    peers = [{'area_column': 'cell_area', 'area_median': 20.0}, {'area_column': 'cell_area', 'area_median': 30.0},
             {'area_column': 'Area', 'area_median': 1000.0}, {'area_column': 'cell_area', 'area_median': NAN}]
    s = {'area_column': 'cell_area', 'area_median': 50.0, '_peers': {'spacing': peers}}
    assert scs._spacing_peer_area_ratio(s) == (2.0, 2)
    ratio, n = scs._spacing_peer_area_ratio(dict(s, area_column=''))
    assert is_nan(ratio) and n == 0


def test_information_lines_count_training_cells_only():
    """rv-mut-7 (N69; R3 / R4 information lines): train_cells sums the training sections of the dataset only; a
    flagged held-out section is listed but its cells are not training cells."""
    def sec(name, split, cells):
        return {'section': name, 'split': split, 'cells': cells, 'dataset_id': '1', 'dataset_unit': '1|u',
                'top1_share_flag': 'high', 'top1_share_basis': 'panel', '_top_gene': 'A', '_symbols': {},
                'top1_share': 0.6, 'top1_peer_share': 0.2, 'top1_share_n_peers': 3, 'top1_share_peer_median': 0.5}
    info = scs.information_lines([sec('1_batch0', 'train', 100), sec('1_batch1', 'test', 40)], {})
    assert [(e['dataset_id'], e['train_cells'], [r['section'] for r in e['sections']])
            for e in info['top_gene_vs']] == [('1', 100, ['1_batch0', '1_batch1'])]


def test_asymmetric_chance_pair_at_the_threshold_is_listed(fx_d, tmp_path, monkeypatch):
    """rv-mut-5 (N45 min / N46 >; T2 lists a chance pair when max(share_a, share_b) >= --dup_exclude_share): fixture
    D's chance pair (9104_batch0, 9104_batch1) with share_a forced to exactly 0.5 (share_b stays 0.25) is listed."""
    original = scs.pair_rows

    def forced(*a, **kw):
        rows = original(*a, **kw)
        for p in rows:
            if (p['section_a'], p['section_b']) == ('9104_batch0', '9104_batch1'):
                assert not p['beyond_chance'] and p['share_b'] == 0.25
                p['share_a'] = 0.5
        return rows
    monkeypatch.setattr(scs, 'pair_rows', forced)
    prefix = tmp_path / 't2asym' / 'p'
    code, so, se = run_cli(decide_cmd(fx_d.screen, prefix, '--no_plots', *D_ARGS, audit=fx_d.fx['audit_tsv']))
    assert code == 0, se
    got = [(p['section_a'], p['section_b'], p['share_a'], p['share_b'])
           for p in _summary(prefix)['information']['chance_pairs']]
    assert got == [('9104_batch0', '9104_batch1', 0.5, 0.25)]


# ----------------------------------------------------------------------------------------------- 18. robust statistics
ROBUST_CASES = [
    # case, value, peers, metric whose spec applies, threshold overrides, n_peers, peer median, z, flag
    ('V1', 50, [100, 130, 160, 200, 250, 310], 'tx_median', {}, 6, 178.885438, -2.6296, ''),
    ('V2', 30, [100, 130, 160, 200, 250, 310], 'tx_median', {}, 6, 178.885438, -3.6834, 'low'),
    ('V3', 0.6, [0.02, 0.05, 0.08, 0.12, 0.20, 0.25], 'floor_share', {}, 6, 0.1, 5.1884, 'high'),
    ('V4', 0.35, [0.02, 0.05, 0.08, 0.12, 0.20, 0.25], 'floor_share', {}, 6, 0.1, 2.5942, ''),
    ('V4b', 0.35, [0.1] * 6, 'floor_share', {}, 6, 0.1, 6.25, 'high'),          # the floor alone
    ('V5', 30, [100, 130, NAN, 160, 200, 250, NAN, 310], 'tx_median', {}, 6, 178.885438, -3.6834, 'low'),
    ('V6', 60, [195, 200, 205, 210, 190], 'tx_median', {}, 5, 200, -6.0199, 'low'),
    ('V7a', 40, [100, 105, 95, 42, 38], 'tx_median', {}, 5, 95, -4.325, 'low'),
    ('V7b', 40, [100, 105, 95, 40, 42, 38], 'tx_median', {}, 6, 63.166447, -0.6726, ''),
    ('V7c', 100, [105, 95, 40, 42, 38], 'tx_median', {}, 5, 42, 4.3375, ''),
    ('V8', 110, [200, 201, 199, 202, 198], 'tx_median', {'log_mad_floor': 0.01}, 5, 200, -59.7837, ''),
]


def test_robust_statistics():
    args = scs.decide_defaults()
    assert (args.z_low, args.ratio_low, args.log_mad_floor, args.share_mad_floor, args.floor_share_min_diff) == (
        3.0, 0.5, 0.2, 0.04, 0.15)
    for case, value, peers, metric, extra, n, median, z, flag in ROBUST_CASES:
        res = scs.robust_flags(value, peers, scs.METRIC_SPECS[metric], scs.decide_defaults(**extra))
        assert res['n_peers'] == n, case
        assert res['peer_median'] == pytest.approx(median, rel=1e-6), case
        assert abs(res['z'] - z) < 1e-4, (case, res['z'])
        assert res['flag'] == flag, case
    # V1: the MAD scale exceeds the floor
    q = np.log([100, 130, 160, 200, 250, 310])
    assert 1.4826 * np.median(np.abs(q - np.median(q))) == pytest.approx(0.484756, abs=1e-5)
    nothing = scs.robust_flags(NAN, [1, 2, 3], scs.METRIC_SPECS['tx_median'], args)
    assert math.isnan(nothing['z']) and nothing['flag'] == '' and nothing['n_peers'] == 3
    alone = scs.robust_flags(5, [NAN], scs.METRIC_SPECS['tx_median'], args)
    assert alone['n_peers'] == 0 and math.isnan(alone['z'])
    # profile_gate
    peers = [0.996, 0.995, 0.997, 0.994, 0.996]
    threshold, passed = scs.profile_gate(0.97, peers, args)
    assert threshold == pytest.approx(0.976, abs=1e-12) and passed is False
    assert scs.profile_gate(0.98, peers, args)[1] is True
    peers = [0.99, 0.97, 0.95, 0.99, 0.93]
    threshold, passed = scs.profile_gate(0.90, peers, args)
    assert threshold == pytest.approx(0.881044, abs=1e-6) and passed is True
    assert scs.profile_gate(0.85, peers, args)[1] is False
    threshold, passed = scs.profile_gate(0.99, [0.99, NAN, 0.98], args)     # two finite peers
    assert math.isnan(threshold) and passed is False
    assert scs.profile_gate(NAN, [0.996, 0.995, 0.997], args)[1] is False


# ---------------------------------------------------------------------------- 18b. the report (FIX_SPEC R5, R6, P)
REPORT_HEADINGS = [
    '1. Inputs', '2. What was not checked', '3. Decisions by reason (training sections; the deciding class only)',
    '4. Composition guard (excluded share of training cells per group)',
    '5. Composition before and after (training cells)', '6. Excluded and review sections',
    '7. Review rows by dataset, with override lines to paste into the overrides TSV (columns section, decision, '
    'reason; write each reason)', '8. Failed files', '9. Information only (no decision)', '10. decisions.tsv']
COPY_LEAK = ('possible_copy', 'shares_heldout_cells', 'shares_cells', 'duplicate_few_eligible', 'duplicate_of')
ALIGN_COLUMNS = ('provider_exceed_share', 'provider_spearman', 'n_genes_below_share', 'original_id_match_share')


def _report(prefix):
    """report.txt as (headings, OrderedDict section number -> its lines)."""
    headings, parts = [], OrderedDict()
    for line in outputs(prefix, 'report.txt').read_text().split('\n'):
        m = re.match(r'(\d+)\. ', line)
        if m:
            headings.append(line)
            parts[int(m.group(1))] = []
        elif parts:
            parts[next(reversed(parts))].append(line)
    return headings, parts


def _rows_text(rows, what='training sections'):
    """The report's '<n> training sections, <cells> cells[: names]' of sections.tsv rows (names when <= 30)."""
    text = f"{len(rows)} {what}, {sum(int(r['cells']) for r in rows)} cells"
    return text + (': ' + ', '.join(r['section'] for r in rows) if rows and len(rows) <= 30 else '')


def _section7(lines):
    """Report section 7: (listed rows: section -> (reason, mark or None), paste lines, datasets 'section lines
    only')."""
    listed, paste, only = OrderedDict(), [], []
    for ln in lines:
        if '\t' in ln:
            paste.append(ln)
            continue
        m = re.match(r'    (\S+): (.*?)(?:  \[section line required: (.*)\])?$', ln)
        if m:
            listed[m.group(1)] = (m.group(2), m.group(3))
        m = re.match(r'  dataset (\S+): section lines only', ln)
        if m:
            only.append(m.group(1))
    return listed, paste, only


def _expected_marks(secs):
    """section -> its expected section-7 mark (None: a dataset line resolves it) for every training review row of
    sections.tsv (FIX_SPEC R6 / L9; the five tags listed here, not taken from the module)."""
    out = OrderedDict()
    for s, r in secs.items():
        if r['split'] != 'train' or r['decision'] != 'review':
            continue
        full = [t for t in _tokens(r['rule_reasons']) if t.split(':')[0] in COPY_LEAK]
        tags = list(OrderedDict.fromkeys(t.split(':')[0] for t in full))
        hidden = [t for t in full if t not in _tokens(r['reason'])]
        out[s] = (f"first-pass decision {r['rule_decision']}" if r['rule_decision'] != 'review'
                  else 'first-pass reasons hold ' + ', '.join(tags)
                  + (f" (not in the final reasons: {';'.join(hidden)})" if hidden else '') if tags else None)
    return out


ALIGN_VALUE_COLUMNS = (('ratio', 'provider_tx_ratio'), ('exceed', 'provider_exceed_share'), ('r', 'provider_spearman'),
                       ('n_genes_below', 'n_genes_below_share'), ('id share', 'original_id_match_share'))


def _z1(text):
    return 'nan' if text == '' else f'{float(text):.1f}'


def _section6_expected(prefix):
    """section -> (the value lines report section 6 gives under an exclude / review row, recomputed from sections.tsv
    and datasets.tsv, except the provider-count line; that line's (label, value, dataset median) triples, or None)
    (FIX_SPEC P: r2-review-surface-6 and -7)."""
    secs = by_section(read_tsv(outputs(prefix, 'sections.tsv')))
    units = by_section([dict(u, section=u['unit']) for u in read_tsv(outputs(prefix, 'datasets.tsv'))])

    def metric(d, m):
        return f"{m} {d[m]} vs {d[f'{m}_peer_median']} ({d[f'{m}_basis'] or 'none'}, z {_z1(d[f'{m}_z'])})"
    out = OrderedDict()
    for s, r in secs.items():
        if r['split'] != 'train' or r['decision'] not in ('exclude', 'review'):
            continue
        lines = []
        flagged = [m for m in ('tx_median', 'genes_median', 'floor_share') if r[f'{m}_flag']]
        if flagged:
            lines.append('      depth: ' + '; '.join(metric(r, m) for m in flagged))
        unit = units.get(r['dataset_unit'], {})
        flagged = [m for m in ('tx_median', 'genes_median', 'floor_share') if unit.get(f'{m}_flag')]
        if flagged:
            lines.append(f"      dataset unit {r['dataset_unit']}: " + '; '.join(metric(unit, m) for m in flagged))
        flagged = [m for m in ('dead_area_share', 'neg_control_share', 'spacing') if r[f'{m}_flag']]
        if flagged:
            lines.append('      other flags: ' + '; '.join(metric(r, m) for m in flagged))
        if r['top1_share_flag']:
            gene, symbol = r['top_genes'].split(',')[0].split('/')[:2]
            name = f'{symbol} ({gene})' if symbol and symbol != gene else gene
            peers = f"{r['top1_share_n_peers'] or 0} {r['top1_share_basis'] or 'none'} peers"
            median = r['top1_share_peer_median'] or 'nan'
            lines.append(f"      top gene {name}: share {r['top1_share']}, not measured by any peer ({peers}; peer "
                         f'median top1 share {median})' if r['top1_peer_share'] == '' else
                         f"      top gene {name}: share {r['top1_share']} vs {r['top1_peer_share']} among {peers} "
                         f'(peer median top1 share {median})')
        kinds = [t.split(':')[0] for t in _tokens(r['all_reasons']) + _tokens(r['notes'])]
        align = None
        if any(k.startswith(('obs_misaligned', 'provider_count_mismatch')) for k in kinds):
            align = [(label, float(r[col]), float(np.median([float(x[col]) for x in secs.values()
                                                              if x['dataset_id'] == r['dataset_id'] and x[col] != ''])))
                     for label, col in ALIGN_VALUE_COLUMNS if r[col] != ''] or None
        out[s] = (lines, align)
    return out


def _assert_section6_values(six, head, expected):
    """The value lines of one section-6 entry (the lines after 'top genes', partner maps aside) equal `expected`."""
    lines, align = expected
    entry = _entry(six, head)
    assert [ln for ln in entry[2:] if not ln.startswith(('      partner maps: ', '      provider counts and '
                                                                                  'alignment: '))] == lines, entry
    got = [ln for ln in entry[2:] if ln.startswith('      provider counts and alignment: ')]
    assert len(got) == (1 if align else 0), entry
    if align:
        parts = re.findall(r'(ratio|exceed|r|n_genes_below|id share) (\S+) \(dataset median (\S+)\)', got[0])
        assert [p[0] for p in parts] == [a[0] for a in align], got
        for (label, v, m), (_, gv, gm) in zip(align, parts):
            assert (float(gv), float(gm)) == (pytest.approx(v, rel=1e-5), pytest.approx(m, rel=1e-5)), label


def test_report_sections_against_the_tables(fx_r, fx_d, tmp_path):
    """FIX_SPEC P content tests (r2-review-surface-8) on fixtures R and D: the ten headings; section 3 against
    sections.tsv; sections 4 and 5 against summary.json; every exclude and review row once in section 6 with its
    reason, map and measured values (sections.tsv, datasets.tsv); section 7's rows, marks and paste lines against
    sections.tsv, and both ways of pasting them (all section lines; the marked rows' section lines plus the dataset
    lines) accepted by read_overrides; section 9's near copies by category against near_copies.tsv and summary.json;
    datasets.tsv against sections.tsv; files.tsv's dead-area columns against the sections'."""
    for tag, prefix in (('r', fx_r.prefix), ('d', fx_d.prefix)):
        headings, rep = _report(prefix)
        assert headings == REPORT_HEADINGS
        secs = by_section(read_tsv(outputs(prefix, 'sections.tsv')))
        train = [r for r in secs.values() if r['split'] == 'train']
        summary = _summary(prefix)
        # section 3
        total = sum(int(r['cells']) for r in train)
        for d in ('keep', 'review', 'exclude'):
            rows = [r for r in train if r['decision'] == d]
            c = sum(int(r['cells']) for r in rows)
            assert f'  {d}: {len(rows)} sections, {c} cells ({100.0 * c / total:.2f} % of training cells)' in rep[3]
        held = [r for r in secs.values() if r['split'] != 'train']
        assert f"  held_out: {len(held)} sections, {sum(int(r['cells']) for r in held)} cells" in rep[3]
        n, cells = Counter(), Counter()
        for r in train:
            for k in ([f"manual_{r['decision']}"] if r['decision_source'] == 'manual'
                      else [t.split(':')[0] for t in _tokens(r['reason'])]):
                n[k] += 1
                cells[k] += int(r['cells'])
        assert [ln for ln in rep[3] if ln.startswith('    ')] == [
            f'    {k}: {n[k]} sections, {cells[k]} cells' for k in sorted(n, key=lambda k: (-cells[k], k))]
        # sections 4 and 5 against summary.json
        for g in summary['guard']['groups']:
            lines = [ln for ln in rep[4] if ln.startswith(f"  {g['kind']}={g['value']}: ")]
            assert len(lines) == (1 if g['excluded_cells'] or g['triggered'] else 0), g
            if lines:
                assert lines[0].startswith(f"  {g['kind']}={g['value']}: {100 * g['excluded_share']:.1f} % of "
                                           f"{g['cells']} cells")
                assert lines[0].endswith('  TRIGGERED') == g['triggered']
        gene = summary['guard']['gene']
        assert [ln for ln in rep[4] if ln.startswith('  gene coverage: ')] == [
            f"  gene coverage: {gene['genes_over']} of {gene['genes']} vocabulary genes lose more than 25 % of their "
            f"coverage{'  TRIGGERED' if gene['triggered'] else ''}"]
        for kind in ('assay', 'tissue', 'condition', 'dataset'):
            before, after = summary['composition']['before'][kind], summary['composition']['after'][kind]
            changed = [f'{k} {v} -> {after.get(k, 0)}' for k, v in before.items() if after.get(k, 0) != v]
            assert f"  {kind}: {len(before)} groups; changed: {', '.join(changed) or 'none'}" in rep[5]
        # section 6: every exclude and review row once, with its reason, map and values
        flagged = [r for r in train if r['decision'] in ('exclude', 'review')]
        heads = [ln for ln in rep[6] if re.match(r'  (exclude|review) ', ln)]
        assert flagged and len(heads) == len(flagged)
        values = _section6_expected(prefix)
        for r in flagged:
            changed = ' [changed by the manual pass]' if (r['decision_source'] == 'rule'
                                                          and r['decision'] != r['rule_decision']) else ''
            head = (f"  {r['decision']} {r['section']} ({r['cells']} cells, {r['decision_source']}){changed}: "
                    f"{r['reason']}")
            assert heads.count(head) == 1, head
            following = rep[6][rep[6].index(head) + 1]
            assert following == f"      top genes: {r['top_genes']}; map: (no map)", following
            _assert_section6_values(rep[6], head, values[r['section']])
        assert sum(bool(v[0]) for v in values.values()) >= (10 if tag == 'r' else 1)
        # section 7 against sections.tsv; the paste lines are accepted by read_overrides
        listed, paste, only = _section7(rep[7])
        marks = _expected_marks(secs)
        assert OrderedDict((s, m) for s, (_, m) in listed.items()) == marks and marks
        assert all(reason == secs[s]['reason'] for s, (reason, _) in listed.items())
        open_datasets = sorted({secs[s]['dataset_id'] for s, m in marks.items() if m is None}, key=scs.natural_key)
        assert [ln for ln in paste if not ln.startswith('dataset:')] == [f'{s}\tkeep\t' for s in marks]
        assert [ln for ln in paste if ln.startswith('dataset:')] == [f'dataset:{d}\tkeep\t' for d in open_datasets]
        assert only == sorted({secs[s]['dataset_id'] for s in marks} - set(open_datasets), key=scs.natural_key)
        info = OrderedDict((s, {'split': r['split'], 'dataset_id': r['dataset_id'], 'rule_decision': r['rule_decision'],
                                'rule_reasons': _tokens(r['rule_reasons'])}) for s, r in secs.items())
        sections_only = [ln.split('\t')[:2] + ['checked'] for ln in paste if not ln.startswith('dataset:')]
        out = scs.read_overrides(_write_overrides(tmp_path / f'{tag}_sections.tsv', sections_only), info)
        assert list(out['applied']) == list(marks)
        mixed = [ln.split('\t')[:2] + ['checked'] for ln in paste
                 if ln.startswith('dataset:') or marks[ln.split('\t')[0]]]
        out = scs.read_overrides(_write_overrides(tmp_path / f'{tag}_mixed.tsv', mixed), info)
        assert sorted(out['applied']) == sorted(marks)
        assert {k for k in out['applied'].values() if k[2].startswith('dataset:')} == {
            ('keep', 'checked', f"dataset:{secs[s]['dataset_id']}") for s, m in marks.items() if m is None}
        # section 9: the near copies by category, recomputed from near_copies.tsv, equal summary near_copies
        # (FIX_SPEC R5, r2-review-surface-2; fixture D: the 9107 group and the 9111 pair, same dataset, both kept)
        near = read_tsv(outputs(prefix, 'near_copies.tsv'))
        cats = OrderedDict((k, []) for k in ('tagged', 'same_dataset_train_train', 'cross_split_untagged',
                                             'heldout_only'))
        for p in near:
            n_train = (p['split_a'] == 'train') + (p['split_b'] == 'train')
            if p['tagged'] == 'true':
                cats['tagged'].append(p)
            elif n_train == 2 and p['same_dataset'] == 'true':
                cats['same_dataset_train_train'].append(p)
            elif n_train == 1 and p['same_dataset'] == 'true':
                cats['cross_split_untagged'].append(p)
            elif n_train == 0:
                cats['heldout_only'].append(p)
        assert sum(len(v) for v in cats.values()) == len(near)
        assert summary['near_copies'] == {
            'pairs': len(near), 'tagged': len(cats['tagged']),
            'same_dataset': sum(p['same_dataset'] == 'true' for p in near),
            'categories': {k: len(v) for k, v in cats.items()}}
        assert (f"  near copies: {len(near)} pairs in {outputs(prefix, 'near_copies.tsv')}: tagged "
                f"{len(cats['tagged'])}; same-dataset training/training {len(cats['same_dataset_train_train'])}; "
                f"cross-split (same dataset, one training and one held-out side, untagged) "
                f"{len(cats['cross_split_untagged'])}; held-out only {len(cats['heldout_only'])}") in rep[9]
        assert [ln for ln in rep[9] if ln.startswith('    untagged cross-split pair: ')] == [
            f"    untagged cross-split pair: {p['section_a']} ({p['split_a']}) / {p['section_b']} ({p['split_b']}): "
            f"profile r {p['profile_r']}, cells ratio {p['cells_ratio']}" for p in cats['cross_split_untagged']]
        assert [(p['section_a'], p['section_b']) for p in cats['same_dataset_train_train']
                if p['section_a'].startswith('9111')] == ([('9111_batch0', '9111_batch1')] if tag == 'd' else [])
        assert {k: len(v) for k, v in cats.items()} == (
            {'tagged': 1, 'same_dataset_train_train': 0, 'cross_split_untagged': 0, 'heldout_only': 0} if tag == 'r'
            else {'tagged': 0, 'same_dataset_train_train': 7, 'cross_split_untagged': 0, 'heldout_only': 0})
        # datasets.tsv against sections.tsv
        units = read_tsv(outputs(prefix, 'datasets.tsv'))
        assert sum(int(u['n_sections']) for u in units) == len(secs)
        for u in units:
            members = [r for r in secs.values() if r['dataset_unit'] == u['unit']]
            tr = [r for r in members if r['split'] == 'train']
            assert [int(u[c]) for c in ('n_sections', 'n_train', 'n_heldout', 'cells', 'train_cells')] == [
                len(members), len(tr), len(members) - len(tr), sum(int(r['cells']) for r in members),
                sum(int(r['cells']) for r in tr)], u['unit']
            assert [int(u[f'n_{d}']) for d in ('keep', 'review', 'exclude')] == [
                sum(r['decision'] == d for r in tr) for d in ('keep', 'review', 'exclude')], u['unit']
            assert int(u['excluded_cells']) == sum(int(r['cells']) for r in tr if r['decision'] == 'exclude')
        # files.tsv dead-area columns against the section's dead_area_share and source
        files = read_tsv(outputs(prefix, 'files.tsv'))
        for s, r in secs.items():
            mine = [f for f in files if f['section'] == s and f['dead_area_share'] != '']
            if r['dead_area_share'] == '':
                assert mine == [], s
                continue
            best = max(mine, key=lambda f: float(f['dead_area_share']))
            assert (best['dead_area_share'], best['dead_area_source']) == (r['dead_area_share'],
                                                                           r['dead_area_source']), s


def _class(r):
    """The alignment-evidence class of a sections.tsv row, recomputed (FIX_SPEC R5)."""
    provider = r['provider_spearman'] != '' or r['provider_exceed_share'] != ''
    ident = r['original_id_match_share'] != '' and float(r['original_id_match_share']) > 0
    return ('provider column and id check' if provider and ident else 'provider column only' if provider
            else 'id check only' if ident else 'none')


def _not_checked_expected(prefix, n_min=3, share='0.5'):
    """The dynamic lines of report section 2, recomputed from sections.tsv and datasets.tsv (n_min: the smallest
    n(D) at which one section of n(D) is below --align_dataset_share `share`)."""
    secs = read_tsv(outputs(prefix, 'sections.tsv'))
    units = by_section([dict(u, section=u['unit']) for u in read_tsv(outputs(prefix, 'datasets.tsv'))])
    train = [r for r in secs if r['split'] == 'train']
    lines = []
    for label in ('provider column and id check', 'provider column only', 'id check only', 'none'):
        rows = [r for r in train if _class(r) == label]
        line = f'    {label}: {_rows_text(rows)}'
        if label == 'none' and rows:
            line += '; datasets ' + ', '.join(sorted({r['dataset_id'] for r in rows}, key=scs.natural_key))
        lines.append(line)
    noted = [r for r in secs if 'obs_index_not_original_cell_id' in [t.split(':')[0] for t in _tokens(r['notes'])]]
    noted_train = [r for r in noted if r['split'] == 'train']
    lines.append(f'    obs_index_not_original_cell_id notes: {_rows_text(noted_train)}; held out: '
                 f'{len(noted) - len(noted_train)} sections')

    def none(d, m):
        return d[f'{m}_basis'] in ('', 'none')
    nodepth = [r for r in train if all(none(r, m) and none(units[r['dataset_unit']], m)
                                       for m in ('tx_median', 'genes_median'))]
    lines.append('  - no relative depth rule could judge (basis none on tx_median and genes_median, and no unit-level '
                 f'peers): {_rows_text(nodepth)}')
    top = [r for r in train if r['top1_share_basis'] != 'dataset']
    spacing = [r for r in train if r['spacing_basis'] != 'dataset']
    either = [r for r in train if r in top or r in spacing]
    lines.append('  - top_gene and cell_loss are judged only within the dataset unit; without the dataset basis on '
                 f'top1_share or spacing: {_rows_text(either)} ({len(top)} on top1_share, {len(spacing)} on spacing)')
    members = Counter(r['dataset_id'] for r in secs if any(r[c] != '' for c in ALIGN_COLUMNS))
    small = [r for r in train if members[r['dataset_id']] < n_min]
    lines.append('  - obs_misaligned and provider_count_mismatch are judged only within the dataset (dataset_id, all '
                 f'splits): no section of a dataset with fewer than {n_min} evaluable sections can get either as a '
                 f'review tag (n(D) < {n_min} at --align_dataset_share {share}): '
                 f"{len({r['dataset_id'] for r in small})} datasets, " + _rows_text(small))
    return lines, nodepth


def _notes_expected(prefix):
    """The notes-by-kind lines of report section 9, recomputed from sections.tsv."""
    secs = read_tsv(outputs(prefix, 'sections.tsv'))
    kinds = OrderedDict()
    for r in sorted(secs, key=lambda r: scs.natural_key(r['section'])):
        for k in OrderedDict.fromkeys(t.split(':')[0] for t in _tokens(r['notes'])):
            kinds.setdefault(k, []).append(r)
    lines = []
    for k in list(scs.NOTE_KINDS) + sorted(k for k in kinds if k not in scs.NOTE_KINDS):
        rows = kinds.get(k, [])
        train = [r for r in rows if r['split'] == 'train']
        if not rows:
            lines.append(f'    {k}: none')
            continue
        lines.append(f"    {k}: {len(train)} training sections, {sum(int(r['cells']) for r in train)} cells; held "
                     f'out: {len(rows) - len(train)} sections')
        names = [f"{r['section']} ({r['cells']})" for r in train]
        lines += ['      ' + ', '.join(names[i:i + 8]) for i in range(0, len(names), 8)]
    return lines


def _entry(lines, head):
    """A report entry: the first line starting with `head` and the more deeply indented lines that follow it."""
    i = next(k for k, ln in enumerate(lines) if ln.startswith(head))
    j = next((k for k in range(i + 1, len(lines)) if lines[k] == '' or re.match(r'  \S', lines[k])), len(lines))
    return lines[i:j]


def test_report_what_was_not_checked_and_information(fx_r, tmp_path):
    """FIX_SPEC R5 on fixture R: the dynamic lines of section 2 recomputed from sections.tsv and datasets.tsv (the
    alignment-evidence classes, the obs_index_not_original_cell_id count, the sections no relative depth rule could
    judge, top_gene / cell_loss without the dataset basis, n(D) < 3) and the reworded serial-section line; with
    --min_group_sections 1000 --min_peer_units 1000 the no-peer line names 9005_batch0. Section 9: the near-copy
    counts equal summary near_copies, the notes by kind recomputed from sections.tsv, the gene dropouts of
    9012_batch5, no chance pair. Section 6: 9007_batch0's top gene with its top1_peer_share and basis."""
    headings, rep = _report(fx_r.prefix)
    two = rep[2]
    assert two[0] == ('  - re-processed or re-segmented copies other than the near-copy candidates (pseudobulk r >= '
                      '0.995, cell-count and bounding-box ratios within [0.8, 1.25]); serial-section leakage: '
                      'same-dataset near copies are found and listed in section 9 and near_copies.tsv, but not tagged')
    expected, nodepth = _not_checked_expected(fx_r.prefix)
    start = two.index('  - obs alignment evidence per training section (what obs_misaligned and '
                      'provider_count_mismatch can judge; provider: provider_spearman or provider_exceed_share '
                      'measured; id: original_id_match_share > 0):')
    assert two[start + 1:start + 6] == expected[:5]
    assert two[start + 6] == ("    n_genes_below_share checks only the row order after harmonize: scanpy's "
                              'filter_cells rewrites n_genes from X')
    assert two[start + 7:start + 10] == expected[5:] and two[start + 10] == ''
    assert two[start + 2] == ('    provider column only: 18 training sections, 16110 cells: '
                              + ', '.join(f'{d}_batch{k}' for d in (9004, 9010, 9020) for k in range(6)))
    assert two[start + 4].startswith('    none: 66 training sections, 60177 cells; datasets 9001, 9002, 9003, ')
    assert nodepth == []
    # no peers anywhere: the sections of units below --min_unit_sections are named
    prefix = tmp_path / 'nopeers' / 'p'
    code, so, se = run_cli(decide_cmd(fx_r.screen, prefix, '--no_plots', '--min_group_sections', 1000,
                                      '--min_peer_units', 1000, audit=fx_r.fx['audit_tsv']))
    assert code == 0, se
    expected_np, nodepth = _not_checked_expected(prefix)
    assert '9005_batch0' in [r['section'] for r in nodepth] and len(nodepth) <= 30
    assert expected_np[5] in _report(prefix)[1][2]
    assert expected_np[5].endswith(': ' + ', '.join(r['section'] for r in nodepth))
    # section 9
    nine = rep[9]
    summary = _summary(fx_r.prefix)
    cats = summary['near_copies']['categories']
    assert (sum(cats.values()), cats['tagged']) == (summary['near_copies']['pairs'], summary['near_copies']['tagged'])
    assert cats == {'tagged': 1, 'same_dataset_train_train': 0, 'cross_split_untagged': 0, 'heldout_only': 0}
    assert (f"  near copies: 1 pairs in {outputs(fx_r.prefix, 'near_copies.tsv')}: tagged 1; same-dataset "
            'training/training 0; cross-split (same dataset, one training and one held-out side, untagged) 0; '
            'held-out only 0') in nine
    i = nine.index('  notes by kind (training sections with their cells, keep included; held-out sections as '
                   'counts):')
    assert nine[i + 1:] == _notes_expected(fx_r.prefix) + ['']
    assert '    unit_panel_merged: 6 training sections, 5400 cells; held out: 0 sections' in nine
    secs = by_section(read_tsv(outputs(fx_r.prefix, 'sections.tsv')))
    genes = secs['9012_batch5']['dropout_genes']
    assert len(genes.split(',')) == 5
    i = nine.index('  gene dropouts (notes gene_dropouts:<n>, no tag), per dataset unit:')
    assert nine[i + 1:i + 3] == [f"    {secs['9012_batch5']['dataset_unit']}:",
                                 f'      9012_batch5 (train, 900 cells): 6 dropout genes; dropout_genes {genes}']
    assert '  pairs classed chance with a share of at least --dup_exclude_share (0.5): none' in nine
    assert f"  dataset units with peer_chance_rate > 0: 0 of {len(read_tsv(outputs(fx_r.prefix, 'datasets.tsv')))}" \
           in nine
    for title in ('  obs alignment effects shared by the dataset or of a section without siblings (notes '
                  '<tag>_dataset_wide / <tag>_no_siblings, no tag):',
                  '  top_gene against other datasets (panel or bin basis; notes top_gene_vs_<basis>, no tag), per '
                  'dataset:',
                  '  cell_loss against other datasets (panel or bin basis; notes cell_loss_vs_<basis>, no tag), per '
                  'dataset:'):
        assert nine[nine.index(title) + 1] == '    none', title
    # section 6: the top gene of 9007_batch0 against its peers
    r = secs['9007_batch0']
    assert (r['top1_peer_share'], r['top1_share_basis'], r['top1_share_n_peers']) == ('0.0989722', 'dataset', '4')
    assert ('      top gene G7_0 (ENSG90700000000): share 0.399583 vs 0.0989722 among 4 dataset peers (peer median '
            f"top1 share {r['top1_share_peer_median']})") in rep[6]
    assert '      depth: tx_median 70 vs 200 (panel, z -5.2); genes_median 49 vs 107 (panel, z -3.9)' in rep[6]
    assert ('      dataset unit 9005|xenium|gp-519a307df9b4: tx_median 70 vs 200 (panel, z -5.2); genes_median 49 vs '
            '107 (panel, z -3.9)') in rep[6]
    five = _entry(rep[6], '  review 9001_batch5 (')
    assert '      other flags: dead_area_share 0.138889 vs 0 (dataset, z 3.5)' in five


def test_report_notes_by_kind_with_planted_audit_notes(fx_r, tmp_path):
    """FIX_SPEC R5 (r2-review-surface-3): fixture R decided with an audit whose rows carry the five note verdicts, a
    multi-file section with two verdicts and a cell-count mismatch; no decision moves, and report section 9 lists
    every note kind with its training sections and cells and its held-out sections as a count."""
    verdicts = {'9001_batch0': 'conflict', '9001_batch1': 'key_not_corroborated', '9002_batch0': 'not_comparable',
                '9010_batch0': 'outputs_side_by_side', '9011_batch0': 'fov_border_pairs', '9041_batch0': 'conflict'}
    rows = []
    for r in fx_r.fx['audit_rows']:
        r = dict(r)
        if r['section'] in verdicts:
            r['verdict'] = verdicts[r['section']]
        elif r['section'] == '9050_batch0' and r['folder'] == 'xfx9050-s2':
            r['verdict'] = 'conflict'
        elif r['section'] == '9012_batch0':
            r['cells'] = str(int(r['cells']) - 1)
        rows.append(r)
    audit = sss.write_audit_tsv(str(tmp_path / 'audit_notes.tsv'), rows)
    prefix = tmp_path / 'notes' / 'p'
    code, so, se = run_cli(decide_cmd(fx_r.screen, prefix, '--no_plots', audit=audit))
    assert code == 0, se
    assert outputs(prefix, 'decisions_proposed.tsv').read_bytes() == outputs(
        fx_r.prefix, 'decisions_proposed.tsv').read_bytes()
    secs = by_section(read_tsv(outputs(prefix, 'sections.tsv')))
    assert 'audit_file_verdicts:clean,conflict' in _tokens(secs['9050_batch0']['notes'])
    assert any(t.startswith('audit_cells_mismatch:') for t in _tokens(secs['9012_batch0']['notes']))
    nine = _report(prefix)[1][9]
    i = nine.index('  notes by kind (training sections with their cells, keep included; held-out sections as '
                   'counts):')
    assert nine[i + 1:] == _notes_expected(prefix) + ['']
    for line in ('    audit_conflict: 2 training sections, 2700 cells; held out: 1 sections',
                 '      9001_batch0 (900), 9050_batch0 (1800)',
                 '    audit_key_not_corroborated: 1 training sections, 900 cells; held out: 0 sections',
                 '    audit_not_comparable: 1 training sections, 900 cells; held out: 0 sections',
                 '    audit_outputs_side_by_side: 1 training sections, 900 cells; held out: 0 sections',
                 '    audit_fov_border_pairs: 1 training sections, 900 cells; held out: 0 sections',
                 '    audit_cells_mismatch: 1 training sections, 900 cells; held out: 0 sections',
                 '      9012_batch0 (900)',
                 '    audit_file_verdicts: 1 training sections, 1800 cells; held out: 0 sections'):
        assert line in nine, line


def test_report_lines_of_fixture_a(fx_a):
    """FIX_SPEC R5 / P on fixture A: section 9 holds R2's dataset-wide (9212) and no-siblings (9213) lines with
    their components; section 2 counts the alignment-evidence classes (provider and id: 9210-9213; id only: 9214)
    and n(D) < 3 (9213); section 6 gives 9210_batch0's provider values with their dataset medians and 9214_batch5's
    spacing flag."""
    headings, rep = _report(fx_a.prefix)
    assert headings == REPORT_HEADINGS
    secs = by_section(read_tsv(outputs(fx_a.prefix, 'sections.tsv')))
    info = _summary(fx_a.prefix)['information']
    nine = rep[9]
    for line in info['align']:
        comps = '; '.join(f"{c['component']} ({c['column']}) violated by {c['violating']}, {g6(c['min'])} to "
                          f"{g6(c['max'])} over the members" for c in line['components'])
        assert (f"    dataset {line['dataset_id']}: {line['tag']} {line['kind']}, {line['k']} of {line['n']} evaluable "
                f"sections ({len(line['train_sections'])} training, {line['train_cells']} cells): "
                f"{', '.join(line['sections'])}; {comps}") in nine
    assert [ln.split(':')[0] for ln in nine if ln.startswith('    dataset 921')] == ['    dataset 9212',
                                                                                    '    dataset 9213']
    assert '    dataset 9213: provider_count_mismatch no_siblings, 1 of 1 evaluable sections (1 training, 150 ' \
           'cells): 9213_batch0; ' in '\n'.join(nine)
    expected, nodepth = _not_checked_expected(fx_a.prefix)
    assert all(line in rep[2] for line in expected), [ln for ln in expected if ln not in rep[2]]
    assert expected[0] == '    provider column and id check: 10 training sections, 1500 cells: ' + ', '.join(
        s for s in ALIGN_PLAN if not s.startswith('9214'))
    assert expected[2] == '    id check only: 6 training sections, 900 cells: ' + ', '.join(
        f'9214_batch{k}' for k in range(6))
    assert expected[-1].endswith('(n(D) < 3 at --align_dataset_share 0.5): 1 datasets, 1 training sections, 150 '
                                 'cells: 9213_batch0')
    values = _section6_expected(fx_a.prefix)    # every listed row's values, the provider counts with dataset medians
    for s, (lines, align) in values.items():
        r = secs[s]
        _assert_section6_values(rep[6], f"  {r['decision']} {s} (", (lines, align))
    assert [a[0] for a in values['9210_batch0'][1]] == ['ratio', 'exceed', 'r', 'id share']
    r = secs['9214_batch5']
    assert (f"      other flags: spacing {r['spacing']} vs {r['spacing_peer_median']} (dataset, z "
            f"{float(r['spacing_z']):.1f})") in _entry(rep[6], '  review 9214_batch5 (')


def test_section_7_marks_and_dataset_lines(tmp_path):
    """FIX_SPEC R6 / L9, the 4-section case of r2-pass2-5: X (600 cells), C (500, holding 400 of X: C is X's copy),
    B (400, sharing 40 with C) and R (300, a first-pass review row). With C and R overridden, section 7 lists only B
    (first-pass decision keep) and prints no dataset line; with only C overridden it lists B and R, and its dataset
    line is accepted by read_overrides and resolves R. The marks follow the first-pass reasons (rule_reasons), not the
    final ones, and give in full the first-pass copy or leak tokens that the final reasons no longer show (review
    rv-report-1)."""
    args = scs.decide_defaults()
    cells = OrderedDict([('7_batch0', 600), ('7_batch1', 500), ('7_batch2', 400), ('7_batch3', 300)])
    pairs = [_dup_pair('7_batch0', '7_batch1', cells, 400), _dup_pair('7_batch1', '7_batch2', cells, 40)]
    review = {'7_batch3': ['low_vs_panel:tx_median']}

    def decisions(dup):
        out = OrderedDict()
        for s in cells:
            ex = [f"duplicate_of:{dup['excluded'][s]}"] if s in dup['excluded'] else []
            rv = review.get(s, []) + dup['tags'][s]
            out[s] = ('exclude' if ex else 'review' if rv else 'keep', ex + rv, ';'.join(ex or rv))
        return out
    first = decisions(scs.duplicate_pass(pairs, _dup_info(cells), {}, args))
    assert [d for d, _, _ in first.values()] == ['keep', 'exclude', 'keep', 'review']
    info = OrderedDict((s, {'split': 'train', 'dataset_id': '7', 'rule_decision': d, 'rule_reasons': reasons})
                       for s, (d, reasons, _) in first.items())
    for manual, want in (
            (('7_batch1', '7_batch3'), [
                '  dataset 7:', '    7_batch2: shares_cells:7_batch1:40  [section line required: first-pass decision '
                'keep]', '7_batch2\tkeep\t',
                '  dataset 7: section lines only (a dataset line would resolve none of these rows)']),
            (('7_batch1',), [
                '  dataset 7:', '    7_batch2: shares_cells:7_batch1:40  [section line required: first-pass decision '
                'keep]', '    7_batch3: low_vs_panel:tx_median', '7_batch2\tkeep\t', '7_batch3\tkeep\t',
                'dataset:7\tkeep\t'])):
        final = decisions(scs.duplicate_pass(pairs, _dup_info(cells), OrderedDict((s, 'keep') for s in manual), args))
        rows = [{'section': s, 'dataset_id': '7', 'decision': 'keep' if s in manual else d, 'reason': reason,
                 'rule_decision': first[s][0], 'rule_reasons': ';'.join(first[s][1])}
                for s, (d, _, reason) in final.items()]
        lines = scs.override_paste_lines(rows)
        assert lines == want, lines
        pasted = [(s, 'keep', 'kept by hand') for s in manual] + [
            (ln.split('\t')[0], 'keep', 'pasted from the report') for ln in lines if ln.startswith('dataset:')]
        out = scs.read_overrides(_write_overrides(tmp_path / f"l9_{len(manual)}.tsv", pasted), info)
        assert dict(out['applied']) == dict([(s, ('keep', 'kept by hand', s)) for s in manual] + (
            [('7_batch3', ('keep', 'pasted from the report', 'dataset:7'))] if len(manual) == 1 else []))
    assert scs.override_paste_lines([]) == ['  none']
    # the marks read the first-pass reasons, as read_overrides does: a copy tag that the manual pass dropped still
    # needs a section line, one that it added does not
    rows = [{'section': '8_batch0', 'dataset_id': '8', 'decision': 'review', 'reason': 'audit_close_pairs',
             'rule_decision': 'review', 'rule_reasons': 'audit_close_pairs;shares_cells:8_batch2:150',
             'all_reasons': 'audit_close_pairs'},
            {'section': '8_batch1', 'dataset_id': '8', 'decision': 'review',
             'reason': 'audit_close_pairs;duplicate_few_eligible:8_batch2', 'rule_decision': 'review',
             'rule_reasons': 'audit_close_pairs', 'all_reasons': 'audit_close_pairs;duplicate_few_eligible:8_batch2'}]
    assert scs.override_paste_lines(rows) == [
        '  dataset 8:',
        '    8_batch0: audit_close_pairs  [section line required: first-pass reasons hold shares_cells (not in the '
        'final reasons: shares_cells:8_batch2:150)]',
        '    8_batch1: audit_close_pairs;duplicate_few_eligible:8_batch2', '8_batch0\tkeep\t', '8_batch1\tkeep\t',
        'dataset:8\tkeep\t']
    info = OrderedDict((r['section'], {'split': 'train', 'dataset_id': '8', 'rule_decision': 'review',
                                       'rule_reasons': r['rule_reasons'].split(';')}) for r in rows)
    path = _write_overrides(tmp_path / 'l9_first_pass.tsv', [('dataset:8', 'keep', 'checked on the map')])
    assert list(scs.read_overrides(path, info)['applied']) == ['8_batch1']


def test_composition_changes_are_cut_at_30():
    """FIX_SPEC P (r2-review-surface-10): report section 5 names at most 30 changed groups per kind, then
    ', +<n> more (see summary.json composition)'."""
    before = OrderedDict((f'd{i}', 100) for i in range(50))
    after = OrderedDict((f'd{i}', 50 if i < 44 else 100) for i in range(50))
    text = scs.composition_change_text(before, after)
    assert text.count(' -> ') == 30 and text.startswith('d0 100 -> 50, d1 100 -> 50, ')
    assert text.endswith(', d29 100 -> 50, +14 more (see summary.json composition)')
    after30 = OrderedDict((f'd{i}', 50 if i < 30 else 100) for i in range(50))
    assert scs.composition_change_text(before, after30).endswith('d29 100 -> 50')
    assert scs.composition_change_text(before, before) == 'none'
    assert scs.composition_change_text({'a': 5}, {}) == 'a 5 -> 0'


def test_composition_changes_beyond_30_in_the_report(fx_r, tmp_path, monkeypatch):
    """FIX_SPEC P (r2-review-surface-10), the reviewer's setup: fixture R decided with 40 more dataset groups whose
    training cells change (100 -> 50) in the composition; report section 5 names 30 of the 44 changed datasets and
    ends with '+14 more (see summary.json composition)', which holds all 44."""
    original = scs._composition
    calls = []

    def padded(train, keep):
        out = original(train, keep)
        out['dataset'].update((f'99{k:02d}', 50 if calls else 100) for k in range(40))
        calls.append(1)
        return out
    monkeypatch.setattr(scs, '_composition', padded)
    prefix = tmp_path / 'composition' / 'p'
    code, so, se = run_cli(decide_cmd(fx_r.screen, prefix, '--no_plots', audit=fx_r.fx['audit_tsv']))
    assert code == 0, se
    assert len(calls) == 2
    composition = _summary(prefix)['composition']
    changed = [k for k, v in composition['before']['dataset'].items() if composition['after']['dataset'][k] != v]
    assert len(changed) == 44 and changed[:4] == ['9001', '9003', '9013', '9030']
    line = next(ln for ln in _report(prefix)[1][5] if ln.startswith('  dataset: '))
    assert line.startswith('  dataset: 55 groups; changed: 9001 8100 -> 7200, 9003 7920 -> 6120, ')
    assert line.count(' -> ') == 30 and line.endswith(', 9925 100 -> 50, +14 more (see summary.json composition)')


def test_not_checked_lines():
    """FIX_SPEC R5: the dynamic lines of report section 2 on hand-made sections. The alignment-evidence classes (an
    unreadable section has none), the obs_index_not_original_cell_id count, no relative depth rule (basis none on both
    depth metrics and no unit-level peers), top_gene / cell_loss without the dataset basis (the union, with the counts
    per metric), and the datasets too small for an alignment tag at three --align_dataset_share values; names only up
    to 30 sections."""
    def sec(name, split='train', cells=10, spearman=NAN, exceed=NAN, om=NAN, notes='', depth='dataset', unit='u1',
            top='dataset', spacing='dataset', align_n=5, unreadable=False):
        return {'section': name, 'dataset_id': name.split('_')[0], 'split': split, 'cells': cells,
                'provider_spearman': spearman, 'provider_exceed_share': exceed, 'original_id_match_share': om,
                'notes': notes, 'tx_median_basis': depth, 'genes_median_basis': depth, 'dataset_unit': unit,
                'top1_share_basis': top, 'spacing_basis': spacing, '_align_n': align_n, '_unreadable': unreadable}
    sections = [
        sec('1_batch0', spearman=0.99, om=1.0), sec('1_batch1', exceed=0.0, om=0.5),
        sec('2_batch0', spearman=0.95, om=0.0, notes='obs_index_not_original_cell_id', align_n=2),
        sec('3_batch0', om=1.0, cells=20, align_n=1, top='panel'),
        sec('4_batch0', depth='none', unit='u4', top='none', spacing='none', align_n=0),
        sec('5_batch0', depth='none', unit='u5', spacing='bin', align_n=3),
        sec('6_batch0', unreadable=True, align_n=None, depth='', top='', spacing='', unit=''),
        sec('7_batch0', split='validation', om=0.0, notes='obs_index_not_original_cell_id', align_n=1, top='panel')]
    units = {'u1': {'tx_median_basis': 'dataset', 'genes_median_basis': 'dataset'},
             'u4': {'tx_median_basis': 'none', 'genes_median_basis': ''},
             'u5': {'tx_median_basis': 'panel', 'genes_median_basis': 'none'}}
    items = scs.not_checked_lines(scs.decide_defaults(), sections, units)
    assert items[0][1:6] == [
        '    provider column and id check: 2 training sections, 20 cells: 1_batch0, 1_batch1',
        '    provider column only: 1 training sections, 10 cells: 2_batch0',
        '    id check only: 1 training sections, 20 cells: 3_batch0',
        '    none: 3 training sections, 30 cells: 4_batch0, 5_batch0, 6_batch0; datasets 4, 5, 6',
        '    obs_index_not_original_cell_id notes: 1 training sections, 10 cells: 2_batch0; held out: 1 sections']
    assert items[1] == ['no relative depth rule could judge (basis none on tx_median and genes_median, and no '
                        'unit-level peers): 1 training sections, 10 cells: 4_batch0']
    assert items[2] == ['top_gene and cell_loss are judged only within the dataset unit; without the dataset basis on '
                        'top1_share or spacing: 3 training sections, 40 cells: 3_batch0, 4_batch0, 5_batch0 (2 on '
                        'top1_share, 2 on spacing)']
    for share, n_min, small in (('0.5', 3, '3 datasets, 3 training sections, 40 cells: 2_batch0, 3_batch0, 4_batch0'),
                                ('0.75', 2, '2 datasets, 2 training sections, 30 cells: 3_batch0, 4_batch0'),
                                ('0.3', 4, '4 datasets, 4 training sections, 50 cells: 2_batch0, 3_batch0, 4_batch0, '
                                           '5_batch0')):
        items = scs.not_checked_lines(scs.decide_defaults(align_dataset_share=float(share)), sections, units)
        assert items[3] == ['obs_misaligned and provider_count_mismatch are judged only within the dataset '
                            f'(dataset_id, all splits): no section of a dataset with fewer than {n_min} evaluable '
                            f'sections can get either as a review tag (n(D) < {n_min} at --align_dataset_share '
                            f'{share}): {small}'], share
    assert [scs.align_min_members(x) for x in (0.5, 0.75, 1.5, 1 / 3, 0.3, 0.25, 0.01)] == [3, 2, 2, 4, 4, 5, 101]
    assert scs.align_min_members(0) is None
    many = [sec(f'8_batch{k}', depth='none', unit='u4') for k in range(31)]
    items = scs.not_checked_lines(scs.decide_defaults(), many, units)
    assert items[1][0].endswith('peers): 31 training sections, 310 cells')


def test_value_texts_of_section_6():
    """FIX_SPEC P (r2-review-surface-6, -7): the value texts of report section 6, NaN branches included; the provider
    line of a row with an alignment note; the dataset medians (readable sections, all splits)."""
    d = {'tx_median': 133.0, 'tx_median_peer_median': 300.894, 'tx_median_basis': 'panel', 'tx_median_z': -4.08204}
    assert scs.depth_value_text(d, 'tx_median') == 'tx_median 133 vs 300.894 (panel, z -4.1)'
    assert scs.depth_value_text({'spacing': 2.0}, 'spacing') == 'spacing 2 vs nan (none, z nan)'
    s = {'_top_gene': 'ENSG1', '_symbols': {'ENSG1': 'SERPINA1'}, 'top1_share': 0.297237, 'top1_peer_share': 0.0050638,
         'top1_share_n_peers': 16, 'top1_share_basis': 'panel', 'top1_share_peer_median': 0.0712602}
    assert scs.top_gene_text(s) == ('top gene SERPINA1 (ENSG1): share 0.297237 vs 0.0050638 among 16 panel peers (peer '
                                    'median top1 share 0.0712602)')
    # top1_peer_share is taken over the peers that measure the gene (_top1_peer_n): named when fewer than the peers
    assert scs.top_gene_text(dict(s, _top1_peer_n=16)) == scs.top_gene_text(s)
    assert scs.top_gene_text(dict(s, _top1_peer_n=10)) == (
        'top gene SERPINA1 (ENSG1): share 0.297237 vs 0.0050638 among the 10 of 16 panel peers that measure it (peer '
        'median top1 share 0.0712602)')
    s.update(top1_peer_share=NAN, _symbols={}, top1_share_basis='bin', top1_share_n_peers=18)
    assert scs.top_gene_text(s) == ('top gene ENSG1: share 0.297237, not measured by any peer (18 bin peers; peer '
                                    'median top1 share 0.0712602)')
    assert scs.top_gene_text(dict(s, _top1_peer_n=0)) == scs.top_gene_text(s)
    medians = {('42', 'provider_spearman'): 0.99, ('42', 'provider_exceed_share'): 0.002}
    s = {'dataset_id': '42', 'provider_tx_ratio': NAN, 'provider_exceed_share': 0.001, 'provider_spearman': 0.779347,
         'n_genes_below_share': NAN, 'original_id_match_share': 1.0}
    assert scs.alignment_value_text(s, medians) == ('provider counts and alignment: exceed 0.001 (dataset median '
                                                    '0.002), r 0.779347 (dataset median 0.99), id share 1 (dataset '
                                                    'median nan)')
    assert scs.alignment_value_text({'dataset_id': '42'}, medians) == ''
    # a row listed for another reason with an alignment note (no tag) gets the provider line; without the note not
    row = {'dataset_id': '42', 'section': '42_batch0', 'dataset_unit': 'u', 'all_reasons': 'dead_area:tile:0.2',
           'notes': 'obs_misaligned_dataset_wide:provider_spearman', 'provider_spearman': 0.779347}
    assert scs.section_value_lines(row, {}, medians) == [
        'provider counts and alignment: r 0.779347 (dataset median 0.99)']
    assert scs.section_value_lines(dict(row, notes='gene_dropouts:6'), {}, medians) == []
    # the dataset medians: over the readable sections of the dataset_id, all splits, NaN skipped
    secs = [{'dataset_id': '42', 'split': 'train', 'provider_spearman': 0.75},
            {'dataset_id': '42', 'split': 'test', 'provider_spearman': 0.25},
            {'dataset_id': '42', 'split': 'train', 'provider_spearman': NAN},
            {'dataset_id': '42', 'split': 'train', 'provider_spearman': 0.125, '_unreadable': True},
            {'dataset_id': '43', 'split': 'validation', 'provider_spearman': 0.375}]
    assert scs.dataset_medians(secs, ['provider_spearman', 'provider_exceed_share']) == {
        ('42', 'provider_spearman'): 0.5, ('43', 'provider_spearman'): 0.375}


def test_top_gene_peer_share_counts_the_peers_that_measure_it():
    """FIX_SPEC P (r2-review-surface-6): top1_peer_share is the median share of the section's top gene over the
    top1_share peers that measure the gene. peer_values counts them (_top1_peer_n); the section-6 line names the count
    when it is below top1_share_n_peers, and so does the section-9 line of a top_gene_vs note."""
    def sec(name, totals, top=''):
        ids = np.asarray(sorted(totals), dtype='U')
        tot = np.asarray([totals[g] for g in ids], dtype=np.float64)
        return {'section': name, 'dataset_unit': 'u', 'peer_group': 'g', 'chance_rate': NAN, 'area_column': '',
                'tx_per_area': NAN, 'area_median': NAN, 'condition': 'healthy', '_top_gene': top, '_peers': {},
                '_gene_set': set(totals), '_gene_ids': ids, '_gene_totals': tot, '_gene_sum': float(tot.sum())}
    s = sec('1_batch0', {'A': 60.0, 'B': 40.0}, top='A')
    peers = [sec('2_batch0', {'A': 10.0, 'B': 90.0}), sec('3_batch0', {'A': 30.0, 'C': 70.0}),
             sec('4_batch0', {'B': 50.0, 'C': 50.0})]                       # 4_batch0 does not measure A
    s.update(top1_share=0.6, top1_share_basis='bin', top1_share_n_peers=3, top1_share_peer_median=0.5, _symbols={},
             _peers={'top1_share': peers})
    units = {'u': {'sections': [s] + peers}}
    scs.peer_values([s] + peers, units, scs.decide_defaults())
    assert (s['top1_peer_share'], s['_top1_peer_n']) == (pytest.approx(0.2), 2)       # median of 0.1 and 0.3
    assert [(p['_top1_peer_n'], is_nan(p['top1_peer_share'])) for p in peers] == [(0, True)] * 3
    assert scs.top_gene_text(s) == ('top gene A: share 0.6 vs 0.2 among the 2 of 3 bin peers that measure it (peer '
                                    'median top1 share 0.5)')
    # as a top_gene_vs note (a bin-basis flag): information_lines carries the count, section 9 prints it
    s.update(split='train', cells=100, dataset_id='1', top1_share_flag='high')
    top = scs.information_lines([s], {})['top_gene_vs']
    assert [(r['section'], r['top1_peer_n'], r['n_peers']) for e in top for r in e['sections']] == [('1_batch0', 2, 3)]
    lines = scs.information_section_lines(scs.decide_defaults(), [], [], {'near_copies.tsv': 'NC.tsv'},
                                          {'top_gene_vs': top})
    assert ('      1_batch0 (train, 100 cells): bin, gene A, share 0.6, top1_peer_share 0.2 (over the 2 peers that '
            'measure the gene), 3 peers, peer median top1 share 0.5') in lines
    s.update(top1_share_n_peers=2, _peers={'top1_share': peers[:2]})
    scs.peer_values([s], units, scs.decide_defaults())
    assert s['_top1_peer_n'] == 2
    assert scs.top_gene_text(s) == 'top gene A: share 0.6 vs 0.2 among 2 bin peers (peer median top1 share 0.5)'
    # section 9: the top_gene_vs line of a note names the count when it is below n_peers
    row = {'section': '22_batch0', 'split': 'train', 'cells': 100, 'basis': 'bin', 'gene': 'ENSG1', 'symbol': 'X',
           'share': 0.3, 'top1_peer_share': 0.01, 'n_peers': 18, 'peer_median': 0.07}
    for over, peer in ((3, 'top1_peer_share 0.01 (over the 3 peers that measure the gene)'),
                       (18, 'top1_peer_share 0.01'), (0, 'not measured by any peer')):
        r = dict(row, top1_peer_n=over, top1_peer_share=0.01 if over else NAN)
        information = {'top_gene_vs': [{'dataset_id': '22', 'bases': ['bin'], 'share_min': 0.3, 'share_max': 0.3,
                                        'train_cells': 100, 'sections': [r]}]}
        lines = scs.information_section_lines(scs.decide_defaults(), [], [], {'near_copies.tsv': 'NC.tsv'}, information)
        assert (f'      22_batch0 (train, 100 cells): bin, gene X (ENSG1), share 0.3, {peer}, 18 peers, peer median '
                'top1 share 0.07') in lines, peer


def test_near_copy_categories_and_section_9_lines():
    """FIX_SPEC R5 (r2-review-surface-2): the four near-copy categories are disjoint and cover every pair; section 9
    counts them, names near_copies.tsv and lists every untagged cross-split pair; the chance pairs and the units with
    peer_chance_rate > 0 (T2)."""
    def pair(a, sa, b, sb, tagged, r=0.999):
        return {'section_a': a, 'split_a': sa, 'section_b': b, 'split_b': sb, 'same_dataset': a[:2] == b[:2],
                'tagged': tagged, 'profile_r': r, 'cells_ratio': 1.0}
    near = [pair('11_batch0', 'train', '12_batch0', 'test', True),
            pair('11_batch1', 'train', '11_batch2', 'train', False),
            pair('13_batch0', 'train', '13_batch1', 'validation', False, 0.996273),
            pair('14_batch0', 'test', '15_batch0', 'test', False),
            pair('14_batch1', 'test', '14_batch2', 'validation', False),
            pair('16_batch0', 'train', '17_batch0', 'train', True)]
    cats = scs.near_copy_categories(near)
    assert {k: [p['section_a'] for p in v] for k, v in cats.items()} == {
        'tagged': ['11_batch0', '16_batch0'], 'same_dataset_train_train': ['11_batch1'],
        'cross_split_untagged': ['13_batch0'], 'heldout_only': ['14_batch0', '14_batch1']}
    information = {'chance_pairs': [{'section_a': '18_batch0', 'section_b': '18_batch1', 'split_a': 'train',
                                     'split_b': 'train', 'cells_a': 400, 'cells_b': 400, 'shared': 400, 'share_a': 1.0,
                                     'share_b': 1.0, 'expected_chance': 0.0}],
                   'peer_chance_units': {'units': 1, 'of': 9, 'list': ['18|xenium|gp-x']}}
    lines = scs.information_section_lines(scs.decide_defaults(), [], near, {'near_copies.tsv': 'NC.tsv'}, information)
    i = lines.index('  near copies: 6 pairs in NC.tsv: tagged 2; same-dataset training/training 1; cross-split (same '
                    'dataset, one training and one held-out side, untagged) 1; held-out only 2')
    assert lines[i + 1] == ('    untagged cross-split pair: 13_batch0 (train) / 13_batch1 (validation): profile r '
                            '0.996273, cells ratio 1')
    assert lines[i + 2].startswith('  notes by kind ')
    j = lines.index('  pairs classed chance with a share of at least --dup_exclude_share (0.5): 1')
    assert lines[j + 1:j + 3] == ['    18_batch0 (train, 400 cells) / 18_batch1 (train, 400 cells): 400 shared cells, '
                                  'shares 1 / 1, expected by chance 0',
                                  '  dataset units with peer_chance_rate > 0: 1 of 9: 18|xenium|gp-x']
    assert lines[0] == '  Nothing listed here changes a decision.'


REQUIRED_NOTE_KINDS = (                   # FIX_SPEC R5's list, written out here (not taken from the module)
    'obs_index_not_original_cell_id', 'audit_conflict', 'audit_key_not_corroborated', 'audit_not_comparable',
    'audit_outputs_side_by_side', 'audit_fov_border_pairs', 'audit_cells_mismatch', 'audit_file_verdicts', 'no_peers',
    'files_disagree', 'files_differ_in_genes', 'pooled_approx', 'x_noninteger', 'section_id_mismatch',
    'unit_panel_merged', 'few_tiles', 'gene_dropouts', 'obs_misaligned_dataset_wide', 'obs_misaligned_no_siblings',
    'provider_count_mismatch_dataset_wide', 'provider_count_mismatch_no_siblings', 'top_gene_vs_panel',
    'top_gene_vs_bin', 'cell_loss_vs_panel', 'cell_loss_vs_bin', 'floor_share_absolute')


def test_notes_by_kind_cover_the_required_kinds(fx_r, fx_d):
    """FIX_SPEC R5 (r2-review-surface-3): report section 9 has one line for every required note kind, present or not
    ('<kind>: none'), on fixtures R and D."""
    for prefix in (fx_r.prefix, fx_d.prefix):
        nine = _report(prefix)[1][9]
        start = nine.index('  notes by kind (training sections with their cells, keep included; held-out sections as '
                           'counts):')
        kinds = [ln.split(':')[0].strip() for ln in nine[start + 1:] if re.match(r'    \S', ln)]
        assert len(kinds) == len(set(kinds))
        assert [k for k in REQUIRED_NOTE_KINDS if k not in kinds] == []
        assert kinds[:len(REQUIRED_NOTE_KINDS)] == list(REQUIRED_NOTE_KINDS)


# ------------------------------------------------------------------------------------------------------ 19. plots
def _capture_plots(monkeypatch):
    """Wrap scs.make_plots: the returned index entries (with the counts that index.tsv does not hold) go to a list."""
    captured = []
    original = scs.make_plots

    def wrapped(*a, **kw):
        index = original(*a, **kw)
        captured.extend(index)
        return index
    monkeypatch.setattr(scs, 'make_plots', wrapped)
    return captured


RED, ORANGE, GREY = (1.0, 0.0, 0.0, 1.0), (1.0, 0.6470588235294118, 0.0, 1.0), (0.72, 0.72, 0.72, 1.0)
OUTLINE_KINDS = {(RED, '-'): 'rule_tiles', (ORANGE, '--'): 'rule_fovs', (GREY, '-'): 'other'}   # FIX_SPEC P's styles


def _capture_figures(monkeypatch):
    """Wrap matplotlib's Figure.savefig: per saved file name what the figure holds as drawn: the suptitle, the legend
    entries (label, edge colour or None), and per axes its title, x tick labels, unfilled rectangles (edge colour,
    line style), their zorders and the zorders of the scatters without a colour array (the holes)."""
    from matplotlib.colors import to_rgba
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle
    drawn = OrderedDict()
    original = Figure.savefig

    def savefig(self, fname, *a, **kw):
        result = original(self, fname, *a, **kw)
        legend = [(t.get_text(), to_rgba(h.get_edgecolor()) if hasattr(h, 'get_edgecolor') else None)
                  for lg in self.legends for t, h in zip(lg.get_texts(), lg.legend_handles)]

        def rects(ax):
            return [p for p in ax.patches if isinstance(p, Rectangle) and not p.get_fill()]
        axes = [SimpleNamespace(title=ax.get_title(), ticks=[t.get_text() for t in ax.get_xticklabels()],
                                outlines=[(to_rgba(p.get_edgecolor()), p.get_linestyle()) for p in rects(ax)],
                                zorders=[((to_rgba(p.get_edgecolor()), p.get_linestyle()), p.get_zorder())
                                         for p in rects(ax)],
                                hole_zorders=[c.get_zorder() for c in ax.collections if c.get_array() is None])
                for ax in self.axes]
        drawn[Path(fname).name] = SimpleNamespace(suptitle=self.get_suptitle(), legend=legend, axes=axes)
        return result
    monkeypatch.setattr(Figure, 'savefig', savefig)
    return drawn


def test_map_units_follow_the_rule_source():
    """FIX_SPEC P (r2-review-surface-1): map_units on a hand-made block. Low-depth units: >= --tile_min_cells cells
    and a median below --dead_tile_factor x tx_median. They are rule units only for the source of row['_dead'] and
    only when its n_dead >= --dead_min_dead; every other low-depth unit is 'other'."""
    block = {'tile_cells': np.array([25, 30, 10, 40, 50]), 'tile_median_tx': np.array([10.0, 20.0, 5.0, 30.0, 24.0]),
             'tile_size': 50.0, 'tile_ix': np.arange(5), 'tile_iy': np.zeros(5, dtype=int),
             'fov_cells': np.array([100, 20, 200, 300]), 'fov_median_tx': np.array([24.9, 1.0, 25.0, 3.0])}
    s = {'tx_median': 100.0}
    tiles, fovs = [True, True, False, False, True], [True, True, False, True]      # at 20 cells and 0.25 x 100
    none5, none4 = [False] * 5, [False] * 4

    def run(dead, s=s, block=block, **overrides):
        row = {} if dead is None else {'_dead': dead}
        out = scs.map_units(s, row, block, scs.decide_defaults(**overrides))
        return {k: tuple(v.tolist() for v in out[k]) for k in ('tiles', 'fovs')}, out['dead']
    assert run((0.6, 'tile', 5, 3)) == ({'tiles': (tiles, none5), 'fovs': (none4, fovs)}, (0.6, 'tile', 5, 3))
    assert run((0.4, 'tile', 5, 2))[0] == {'tiles': (none5, tiles), 'fovs': (none4, fovs)}
    assert run((0.4, 'tile', 5, 2), dead_min_dead=2)[0] == {'tiles': (tiles, none5), 'fovs': (none4, fovs)}
    assert run((0.5, 'fov', 4, 3))[0] == {'tiles': (none5, tiles), 'fovs': (fovs, none4)}
    assert run((0.5, 'fov', 4, 3), dead_min_dead=4)[0] == {'tiles': (none5, tiles), 'fovs': (none4, fovs)}
    assert run((0.0, '', 0, 0))[0] == {'tiles': (none5, tiles), 'fovs': (none4, fovs)}
    got, dead = run(None)
    assert got == {'tiles': (none5, tiles), 'fovs': (none4, fovs)} and dead[1:] == ('', 0, 0) and is_nan(dead[0])
    assert run((0.6, 'tile', 5, 3), tile_min_cells=26, dead_tile_factor=0.31)[0] == {
        'tiles': ([False, True, False, True, True], none5), 'fovs': (none4, [True, False, True, True])}
    assert run((0.6, 'tile', 5, 3), block=dict(block, tile_size=NAN))[0] == {'tiles': (none5, none5),
                                                                            'fovs': (none4, fovs)}
    assert run((0.6, 'tile', 5, 3), s={'tx_median': NAN})[0] == {'tiles': (none5, none5), 'fovs': (none4, none4)}


def test_plots_with_matplotlib(fx_r, tmp_path, monkeypatch):
    pytest.importorskip('matplotlib')
    fx = fx_r.fx
    prefix = tmp_path / 'plots' / 'p'
    captured = _capture_plots(monkeypatch)
    drawn = _capture_figures(monkeypatch)
    code, so, se = run_cli(decide_cmd(fx_r.screen, prefix, audit=fx['audit_tsv']))
    assert code == 0, se
    plots = Path(f'{prefix}_plots')
    index = read_tsv(plots / 'index.tsv')
    secs = read_tsv(outputs(prefix, 'sections.tsv'))
    want = {s['section'] for s in secs if s['decision'] in ('exclude', 'review')
            or s['audit_verdict'] in ('overlay', 'fov_local')}
    assert len(want) == 32
    assert {r['section'] for r in index if r['kind'] == 'section'} == want
    assert {r['assay'] for r in index if r['kind'] == 'metric'} == {'xenium', 'cosmx'}
    assert {p.name for p in plots.glob('*.png')} == {r['file'] for r in index}
    for r in index:
        assert (plots / r['file']).read_bytes()[:8] == b'\x89PNG\r\n\x1a\n', r['file']
    assert (plots / 'index.html').is_file()
    assert _summary(prefix)['plots'] == len(index)
    for name in DECIDE_TSVS:
        assert outputs(prefix, name).read_bytes() == outputs(fx_r.prefix, name).read_bytes(), name
    # FIX_SPEC P (r2-review-surface-1): the outlines drawn per file follow row['_dead'] (files.tsv): the rule's
    # source in colour only when n_dead >= --dead_min_dead; index.tsv keeps its columns
    assert (plots / 'index.tsv').read_text().split('\n')[0] == 'file\tkind\tassay\tmetric\tsection'
    assert [(e['file'], e['kind'], e['section']) for e in captured] == [(r['file'], r['kind'], r['section'])
                                                                        for r in index]
    maps = OrderedDict((e['section'], e) for e in captured if e['kind'] != 'metric')
    files = OrderedDict((f"{r['folder']}/{r['file']}", r) for r in read_tsv(outputs(prefix, 'files.tsv')))
    for s, e in maps.items():
        for c in e['files']:
            f = files[c['file']]
            assert (f['section'], f['dead_area_source'], f['dead_area_units_dead'], f['dead_area_units_evaluated']) == (
                s, c['dead_area_source'], str(c['units_dead']), str(c['units_evaluated'])), c
            assert f['dead_area_share'] == ('' if is_nan(c['dead_area_share']) else g6(c['dead_area_share'])), c
            rule = c['units_dead'] if c['units_dead'] >= 3 else 0
            assert (c['rule_tiles'], c['rule_fovs']) == ((rule, 0) if c['dead_area_source'] == 'tile' else
                                                         (0, rule) if c['dead_area_source'] == 'fov' else (0, 0)), c
    counts = {s: (maps[s]['rule_tiles'], maps[s]['rule_fovs']) for s in ('9004_batch5', '9001_batch5')}
    assert counts == {'9004_batch5': (0, 4), '9001_batch5': (5, 0)}
    assert maps['9004_batch5']['other_tiles'] > 0           # the low-depth tiles of an FOV-sourced statistic: grey
    assert 'dead area 0.133333 (fov)' in maps['9004_batch5']['suptitle']
    assert maps['9004_batch5']['suptitle'].split('\n')[2] == 'dead area 0.133333 (fov), tx_median 170, genes_median 119'
    assert 'dead area 0.138889 (tile)' in maps['9001_batch5']['suptitle']
    # as drawn: per panel the outlines by style (rule tiles red, rule FOVs orange dashed, other low-depth units light
    # grey) equal the returned counts; the legend and the suptitle of every map
    assert list(drawn) == [e['file'] for e in captured]
    legend = [('rule tiles', RED), ('rule FOVs', ORANGE), ('other low-depth units', GREY), ('holes', None)]
    for s, e in maps.items():
        fig = drawn[e['file']]
        assert fig.legend == legend and fig.suptitle == e['suptitle'], s
        panels = {ax.title: ax for ax in fig.axes if ax.title}
        assert list(panels) == [c['file'] for c in e['files']], s
        for c in e['files']:
            kinds = Counter(OUTLINE_KINDS.get(o, o) for o in panels[c['file']].outlines)
            assert kinds == Counter({k: v for k, v in (('rule_tiles', c['rule_tiles']), ('rule_fovs', c['rule_fovs']),
                                                       ('other', c['other_tiles'] + c['other_fovs'])) if v}), c
    assert Counter(OUTLINE_KINDS[o] for o in drawn['section_9004_batch5.png'].axes[0].outlines)['rule_fovs'] == 4
    for e in captured:
        if e['kind'] == 'metric':
            assert [ax.ticks for ax in drawn[e['file']].axes] == [e['ticks']], e['file']
    # the partner of a possible_copy row is mapped, held out included, and named in report section 6
    partner = [e for e in captured if e['kind'] == 'partner']
    assert [(e['section'], e['partner_of'], e['file']) for e in partner] == [
        ('9041_batch0', ['9040_batch0'], 'section_9041_batch0.png')]
    assert {r['section'] for r in index if r['kind'] == 'partner'} == {'9041_batch0'}
    six = _report(prefix)[1][6]
    assert f'      partner maps: 9041_batch0 (validation): {plots / "section_9041_batch0.png"}' in six
    for r in secs:
        if r['split'] == 'train' and r['decision'] in ('exclude', 'review'):
            entry = _entry(six, f"  {r['decision']} {r['section']} (")
            assert entry[1].endswith(f"; map: {plots / ('section_' + r['section'] + '.png')}"), entry
    # one tick label per dataset unit (every dataset of fixture R has one unit)
    ticks = [e['ticks'] for e in captured if e['kind'] == 'metric' and e['assay'] == 'xenium']
    assert ticks and all(t == ticks[0] for t in ticks)
    assert ticks[0] == sorted({r['dataset_id'] for r in secs if r['assay'] == 'xenium'}, key=scs.natural_key)


def test_partner_maps_of_fixture_d(fx_d, tmp_path, monkeypatch):
    """FIX_SPEC P (r2-review-surface-2): fixture D decided with plots maps the held-out partner 9108_batch0 of the
    shares_heldout_cells row 9109_batch1; report section 6 names the map of every exclude and review row once, and the
    partner map; the tables are those of the run without plots."""
    pytest.importorskip('matplotlib')
    prefix = tmp_path / 'plots_d' / 'p'
    captured = _capture_plots(monkeypatch)
    code, so, se = run_cli(decide_cmd(fx_d.screen, prefix, *D_ARGS, audit=fx_d.fx['audit_tsv']))
    assert code == 0, se
    plots = Path(f'{prefix}_plots')
    assert [(e['section'], e['partner_of']) for e in captured if e['kind'] == 'partner'] == [
        ('9108_batch0', ['9109_batch1'])]
    assert (plots / 'section_9108_batch0.png').read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'
    six = _report(prefix)[1][6]
    entry = _entry(six, '  review 9109_batch1 (')
    assert entry[-1] == f'      partner maps: 9108_batch0 (validation): {plots / "section_9108_batch0.png"}'
    listed = [r for r in read_tsv(outputs(prefix, 'sections.tsv'))
              if r['split'] == 'train' and r['decision'] in ('exclude', 'review')]
    assert len(listed) == 14 and len([ln for ln in six if re.match(r'  (exclude|review) ', ln)]) == len(listed)
    for r in listed:
        entry = _entry(six, f"  {r['decision']} {r['section']} (")
        assert entry[1].endswith(f"; map: {plots / ('section_' + r['section'] + '.png')}"), entry
        assert (plots / f"section_{r['section']}.png").is_file(), r['section']
    for name in DECIDE_TSVS:
        assert outputs(prefix, name).read_bytes() == outputs(fx_d.prefix, name).read_bytes(), name


def test_map_of_a_two_file_section(tmp_path, monkeypatch):
    """FIX_SPEC P (r2-review-surface-1): a section with two files gets one panel per file, each outlined from its own
    row['_dead']. File one (tile source, n_dead 3): three red rule tiles, its low FOV grey, one hole; the red outlines
    lie above the grey one (whose edges they share), the hole above both. File two (FOV source, n_dead 2 <
    --dead_min_dead): every low unit grey. The index entry sums the two files."""
    pytest.importorskip('matplotlib')
    drawn = _capture_figures(monkeypatch)
    grid = [(0, 0), (1, 0), (2, 0), (0, 1), (2, 1), (0, 2), (1, 2), (2, 2)]          # (1, 1) is a hole
    one = {'ds_x': np.array([1.0, 25.0]), 'ds_y': np.array([1.0, 25.0]), 'ds_tx': np.array([10.0, 100.0]),
           'tile_size': 10.0, 'tile_x0': 0.0, 'tile_y0': 0.0, 'tile_ix': np.array([g[0] for g in grid]),
           'tile_iy': np.array([g[1] for g in grid]), 'tile_cells': np.array([30] * 7 + [5]),
           'tile_median_tx': np.array([10.0] * 3 + [100.0] * 4 + [1.0]), 'fov_cells': np.array([90, 90]),
           'fov_median_tx': np.array([10.0, 100.0]), 'fov_xmin': np.zeros(2), 'fov_xmax': np.full(2, 30.0),
           'fov_ymin': np.array([0.0, 15.0]), 'fov_ymax': np.array([15.0, 30.0])}
    two = {'ds_x': np.array([1.0]), 'ds_y': np.array([1.0]), 'ds_tx': np.array([50.0]), 'tile_size': 10.0,
           'tile_x0': 0.0, 'tile_y0': 0.0, 'tile_ix': np.array([0, 1]), 'tile_iy': np.array([0, 0]),
           'tile_cells': np.array([40, 40]), 'tile_median_tx': np.array([5.0, 200.0]),
           'fov_cells': np.array([50, 50, 50]), 'fov_median_tx': np.array([1.0, 2.0, 300.0]),
           'fov_xmin': np.array([0.0, 10.0, 20.0]), 'fov_xmax': np.array([10.0, 20.0, 30.0]),
           'fov_ymin': np.zeros(3), 'fov_ymax': np.full(3, 10.0)}
    s = {'section': '7_batch0', 'split': 'train', 'decision': 'review', 'reason': 'dead_area:tile:0.5',
         'audit_verdict': 'clean', '_assay': 'xenium', 'dataset_unit': '7|xenium|gp-aaaaaa111111', 'tx_median': 100.0,
         'genes_median': 50.0, 'dead_area_share': 0.5, 'dead_area_source': 'tile',
         '_files': [({'folder': 'xfa7', 'file': 'one.h5ad', '_dead': (0.5, 'tile', 8, 3)}, one),
                    ({'folder': 'xfa7', 'file': 'two.h5ad', '_dead': (0.4, 'fov', 3, 2)}, two)]}
    index = scs.make_plots([s], {}, str(tmp_path / 'plots'), scs.decide_defaults(max_plots=400))
    entry = next(e for e in index if e['kind'] == 'section')
    keys = ('rule_tiles', 'rule_fovs', 'other_tiles', 'other_fovs', 'holes')
    assert [(c['file'], c['units_dead']) + tuple(c[k] for k in keys) for c in entry['files']] == [
        ('xfa7/one.h5ad', 3, 3, 0, 0, 1, 1), ('xfa7/two.h5ad', 2, 0, 0, 1, 2, 0)]
    assert [entry[k] for k in keys] == [3, 0, 1, 3, 1]
    fig = drawn[entry['file']]
    panels = {ax.title: Counter(OUTLINE_KINDS[o] for o in ax.outlines) for ax in fig.axes if ax.title}
    assert panels == {'xfa7/one.h5ad': Counter(rule_tiles=3, other=1), 'xfa7/two.h5ad': Counter(other=3)}
    first = next(ax for ax in fig.axes if ax.title == 'xfa7/one.h5ad')
    z = {kind: {zo for o, zo in first.zorders if OUTLINE_KINDS[o] == kind} for kind in ('rule_tiles', 'other')}
    assert len(z['rule_tiles']) == len(z['other']) == 1 and min(z['rule_tiles']) > max(z['other'])
    assert len(first.hole_zorders) == 1 and first.hole_zorders[0] > max(z['rule_tiles'])
    assert fig.suptitle.split('\n')[2] == 'dead area 0.5 (tile), tx_median 100, genes_median 50'


def test_strip_plot_ticks_of_a_two_unit_dataset(tmp_path, monkeypatch):
    """FIX_SPEC P (r2-review-surface-9): when a (dataset_id, assay) has more than one unit, each tick reads
    '<dataset_id>:<unit_panel[3:9]>'; a dataset with one unit keeps its id."""
    pytest.importorskip('matplotlib')
    drawn = _capture_figures(monkeypatch)
    units = OrderedDict((f'{d}|xenium|{p}', {'dataset_id': d, 'assay': 'xenium', 'unit_panel': p})
                        for d, p in (('7', 'gp-aaaaaa111111'), ('7', 'gp-bbbbbb222222'), ('8', 'gp-aaaaaa111111')))
    sections = [{'section': f'{u.split("|")[0]}_batch{k}', 'split': 'train', 'decision': 'keep', 'reason': '',
                 'audit_verdict': '', '_assay': 'xenium', 'dataset_unit': u, 'tx_median': 100.0 + k}
                for k, u in enumerate(units)]
    index = scs.make_plots(sections, units, str(tmp_path / 'plots'), scs.decide_defaults(max_plots=400))
    ticks = [e['ticks'] for e in index if e['kind'] == 'metric']
    assert len(ticks) == len(scs.PLOT_METRICS) and all(t == ['7:aaaaaa', '7:bbbbbb', '8'] for t in ticks)
    assert [[ax.ticks for ax in drawn[e['file']].axes] for e in index] == [[['7:aaaaaa', '7:bbbbbb', '8']]] * len(index)
    assert scs.strip_tick_labels(list(units)[:1] + list(units)[2:], units) == ['7', '8']
    assert scs.strip_tick_labels(['9|cosmx|gp-cccccc333333', '9|xenium|gp-dddddd444444'], {}) == ['9', '9']
    assert scs.strip_tick_labels(['9|xenium|gp-cccccc333333', '9|xenium|gp-dddddd444444'], {}) == ['9:cccccc',
                                                                                                    '9:dddddd']


def test_plots_without_matplotlib(fx_r, tmp_path, monkeypatch):
    fx = fx_r.fx
    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == 'matplotlib' or name.startswith('matplotlib.'):
            raise ImportError(f'{name} is blocked by the test')
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', blocked)
    prefix = tmp_path / 'noplots' / 'p'
    code, so, se = run_cli(decide_cmd(fx_r.screen, prefix, audit=fx['audit_tsv']))
    monkeypatch.undo()
    assert code == 0, se
    assert 'warning: matplotlib cannot be imported (ImportError: matplotlib is blocked by the test)' in se
    for name in DECIDE_TSVS + ('summary.json', 'report.txt'):
        assert outputs(prefix, name).is_file(), name
    assert not Path(f'{prefix}_plots').exists()
    for name in DECIDE_TSVS:
        assert outputs(prefix, name).read_bytes() == outputs(fx_r.prefix, name).read_bytes(), name
    assert _summary(prefix)['plots'] == 0


# ------------------------------------------------------------------------------------------------------ 20. hygiene
NEWER_ATTRIBUTES = {('datetime', 'UTC'), ('hashlib', 'file_digest'), ('typing', 'Self'), ('enum', 'StrEnum')}


def _newer_api_uses(tree):
    """Uses of the 3.11+ stdlib APIs of spec 0.2 in a module's AST."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and (
                node.value.id, node.attr) in NEWER_ATTRIBUTES:
            found.append(f'{node.value.id}.{node.attr}')
        elif isinstance(node, ast.ImportFrom):
            found += [f'{node.module}.{a.name}' for a in node.names if (node.module, a.name) in NEWER_ATTRIBUTES]
            if node.module == 'tomllib':
                found.append('tomllib')
        elif isinstance(node, ast.Import):
            found += [a.name for a in node.names if a.name == 'tomllib']
        elif isinstance(node, ast.Name) and node.id in ('ExceptionGroup', 'BaseExceptionGroup'):
            found.append(node.id)
        elif type(node).__name__ == 'TryStar':
            found.append('except*')
    return found


def test_python_310_and_lsf():
    for path in (SCRIPT, Path(__file__), SILVER_MODULE, AUDIT_MODULE):
        tree = ast.parse(path.read_text(), filename=str(path), feature_version=(3, 10))
        assert _newer_api_uses(tree) == [], path
    probe = ast.parse('import tomllib\nx = datetime.UTC\ntry:\n    pass\nexcept ExceptionGroup:\n    pass\n')
    assert _newer_api_uses(probe) == ['tomllib', 'datetime.UTC', 'ExceptionGroup']
    parser = scs.build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    required = {
        'measure': {'out_dir', 'token_dict', 'datasets', 'shard', 'n_shards', 'expect_folders', 'overwrite'},
        'decide': {'screen_dir', 'out_prefix', 'overlay_tsv', 'no_overlay_audit', 'corpus_sections', 'overrides',
                   'guard_sign_off', 'allow_partial', 'allow_failed_files', 'allow_missing_audit_rows', 'no_plots',
                   'overwrite'}}
    for lsf, command in ((MEASURE_LSF, 'measure'), (DECIDE_LSF, 'decide')):
        subprocess.run(['bash', '-n', str(lsf)], check=True)
        text = lsf.read_text()
        code = '\n'.join(line for line in text.splitlines() if not line.lstrip().startswith('#'))
        passed = set(re.findall(r'--([a-z_]+)', code))
        options = {s[2:] for s in sub.choices[command]._option_string_actions if s.startswith('--')}
        assert passed == required[command], passed ^ required[command]
        assert passed <= options, passed - options
        assert f'screen_corpus_sections.py {command}' in code
        assert 'HDF5_USE_FILE_LOCKING=FALSE' in code and '#BSUB -G team361' in text
    measure = MEASURE_LSF.read_text()
    for line in ('#BSUB -J "screen_measure[1-158]%40"', 'HDF5_USE_FILE_LOCKING=FALSE', '--expect_folders 158',
                 '--n_shards "$N_SHARDS"', 'N_SHARDS=${N_SHARDS:-158}',
                 'mkdir -p ../../logs/data_preparation/screen_corpus_sections'):
        assert line in measure, line
    # the file-locking default comes before every import of h5py and count_genes_per_cell
    lines = SCRIPT.read_text().splitlines()
    first = next(i for i, ln in enumerate(lines) if ln.startswith("os.environ.setdefault('HDF5_USE_FILE_LOCKING', "
                                                                  "'FALSE')"))
    imports = [i for i, ln in enumerate(lines)
               if re.match(r'\s*(import h5py|from h5py\b|import count_genes_per_cell|from count_genes_per_cell\b)', ln)]
    assert len(imports) >= 2 and min(imports) > first
    # no anndata / pandas, matplotlib only inside the plot function
    source = SCRIPT.read_text()
    assert not re.search(r'^\s*(import|from) (anndata|pandas)\b', source, re.M)
    mpl = [i for i, ln in enumerate(lines) if re.match(r'\s*(import|from) matplotlib', ln)]
    plot_start = next(i for i, ln in enumerate(lines) if ln.startswith('def make_plots('))
    plot_end = next(i for i, ln in enumerate(lines) if i > plot_start and ln.startswith('def '))
    assert mpl and all(plot_start < i < plot_end for i in mpl)


def _run_lsf(lsf, tmp_path, env):
    """Run an LSF script with bash in its folder, with a stand-in venv python: the version check (python -B -c ...)
    prints 'fake'; any other call logs its arguments, one per line. Returns (exit code, the logged calls as lists of
    arguments, stdout, stderr). Settings the test does not give are removed from the environment."""
    venv = tmp_path / 'venv' / 'bin'
    venv.mkdir(parents=True, exist_ok=True)
    log = tmp_path / 'argv.log'
    fake = venv / 'python'
    fake.write_text('#!/bin/bash\nif [[ "$2" == -c ]]; then echo fake; exit 0; fi\n'
                    f'{{ printf "%s\\n" "$@"; echo "<end>"; }} >> {log}\n')
    fake.chmod(0o755)
    e = dict(os.environ, VENV=str(tmp_path / 'venv'), OUT=str(tmp_path / 'out'), TOKEN_DICT='/dev/null')
    for k in ('DATASETS', 'LSB_JOBINDEX', 'OVERWRITE', 'N_SHARDS', 'DECIDE_ARGS', 'OVERLAY_TSV', 'NO_OVERLAY_AUDIT',
              'CORPUS_SECTIONS', 'OVERRIDES', 'GUARD_SIGN_OFF', 'ALLOW_PARTIAL', 'ALLOW_FAILED_FILES',
              'ALLOW_MISSING_AUDIT_ROWS', 'NO_PLOTS', 'OUT_PREFIX'):
        e.pop(k, None)
    e.update(env)
    if log.exists():
        log.unlink()
    p = subprocess.run(['bash', str(lsf)], cwd=str(lsf.parent), env=e, capture_output=True, text=True)
    calls, call = [], []
    for line in (log.read_text().split('\n')[:-1] if log.exists() else []):
        if line == '<end>':
            calls.append(call)
            call = []
        else:
            call.append(line)
    return p.returncode, calls, p.stdout, p.stderr


def test_measure_lsf_refuses_datasets_in_an_array_element(tmp_path):
    """FIX_SPEC L7 (farm-compat-ops-3): DATASETS is for a single (non-array) job. The array submitted without
    -J screen_measure_smoke, or with DATASETS left exported, gave elements that each measured the whole smoke set
    into one datasets_<sha8> shard; such an element now exits 2 before python runs. LSF's LSB_JOBINDEX is 0 or unset
    for a non-array job."""
    code, calls, so, se = _run_lsf(MEASURE_LSF, tmp_path, dict(DATASETS='1011,57', LSB_JOBINDEX='3'))
    assert (code, calls) == (2, []), (code, calls, se)
    assert 'DATASETS is for a single (non-array) job' in se and 'element 3' in se and 'screen_measure_smoke' in se, se
    code, calls, so, se = _run_lsf(MEASURE_LSF, tmp_path, dict(DATASETS='1011,57', LSB_JOBINDEX='3', OVERWRITE='1'))
    assert (code, calls) == (2, []), (code, calls, se)                          # a rerun of the element too
    for env in (dict(DATASETS='1011,57', LSB_JOBINDEX='0'), dict(DATASETS='1011,57')):       # the smoke job
        code, calls, so, se = _run_lsf(MEASURE_LSF, tmp_path, env)
        assert code == 0 and len(calls) == 1, (env, code, calls, se)
        assert calls[0][:3] == ['-B', 'screen_corpus_sections.py', 'measure'], calls
        assert calls[0][calls[0].index('--datasets') + 1] == '1011,57' and '--shard' not in calls[0], calls
    code, calls, so, se = _run_lsf(MEASURE_LSF, tmp_path, dict(LSB_JOBINDEX='3'))  # an array element, unchanged
    assert code == 0 and len(calls) == 1 and '--datasets' not in calls[0], (code, calls, se)
    assert ' '.join(calls[0]).endswith('--shard 2 --n_shards 158 --expect_folders 158'), calls
    code, calls, so, se = _run_lsf(MEASURE_LSF, tmp_path, {})                     # neither: refused, as before
    assert (code, calls) == (2, []) and 'not an array element' in se, (code, calls, se)


def test_decide_lsf_passes_decide_args(tmp_path):
    """FIX_SPEC L8 (decide-rules-4): DECIDE_ARGS reaches decide after the other options (so its value of an option
    wins), split at spaces, tabs and newlines and never glob-expanded (the glob matches files in the LSF's folder);
    unset, empty or blank, decide gets exactly the options it got before. --out_prefix and --screen_dir, also
    abbreviated or with '=', are refused before python runs (review rv-ops-1: the LSF's last line reads
    ${OUT_PREFIX}_decisions.tsv). The settings comment block names DECIDE_ARGS, and the GUARD_SIGN_OFF comment says
    that an override pass can trigger new guard groups (FIX_SPEC D)."""
    base = ['-B', 'screen_corpus_sections.py', 'decide', '--screen_dir', str(tmp_path / 'out'), '--out_prefix',
            str(tmp_path / 'out' / 'decide' / 'corpus_screen')]
    for value in (None, '', '  \t '):
        env = dict(NO_OVERLAY_AUDIT='1') if value is None else dict(NO_OVERLAY_AUDIT='1', DECIDE_ARGS=value)
        code, calls, so, se = _run_lsf(DECIDE_LSF, tmp_path, env)
        assert code == 0 and 'unbound variable' not in se, (value, code, se)
        assert calls == [base + ['--no_overlay_audit']], (value, calls)
        assert value or 'DECIDE_ARGS:' not in so, so
    args = ('--floor_share_exclude none  --align_dataset_share 0.4\t--z_low 3.5\n'
            '--overrides screen_corpus_sections_*.lsf')
    assert len(list(DECIDE_LSF.parent.glob('screen_corpus_sections_*.lsf'))) >= 2     # the glob would expand there
    env = dict(NO_OVERLAY_AUDIT='1', OVERRIDES='/y/overrides.tsv', GUARD_SIGN_OFF='dataset=7  tissue=skin',
               DECIDE_ARGS=args)
    code, calls, so, se = _run_lsf(DECIDE_LSF, tmp_path, env)
    assert code == 0, se
    assert calls == [base + ['--no_overlay_audit', '--overrides', '/y/overrides.tsv', '--guard_sign_off', 'dataset=7',
                             'tissue=skin', '--floor_share_exclude', 'none', '--align_dataset_share', '0.4',
                             '--z_low', '3.5', '--overrides', 'screen_corpus_sections_*.lsf']], calls
    assert 'DECIDE_ARGS: --floor_share_exclude none' in so, so
    # decide's parser takes the list: the options exist, the values parse, and the --overrides of DECIDE_ARGS (passed
    # last) wins over the one of OVERRIDES
    parsed = scs.build_parser().parse_args(calls[0][2:])
    assert (parsed.floor_share_exclude, parsed.align_dataset_share, parsed.z_low, parsed.overrides) == (
        'none', 0.4, 3.5, 'screen_corpus_sections_*.lsf')
    assert parsed.guard_sign_off == ['dataset=7', 'tissue=skin'] and parsed.no_overlay_audit is True
    # rv-ops-1: DECIDE_ARGS may not move the outputs or the measure folder (the LSF's last line tests
    # ${OUT_PREFIX}_decisions.tsv); argparse also takes abbreviations and the = form, so these are refused too
    for value in ('--out_prefix /y/p', '--out_prefix=/y/p', '--out /y/p', '--z_low 3.5\n--screen_dir /z', '--scr=/z'):
        ns = scs.build_parser().parse_args(base[2:] + ['--no_overlay_audit'] + value.split())
        assert (ns.screen_dir, ns.out_prefix) != (base[4], base[6]), value      # decide alone would take it
        code, calls, so, se = _run_lsf(DECIDE_LSF, tmp_path, dict(NO_OVERLAY_AUDIT='1', DECIDE_ARGS=value))
        assert (code, calls) == (2, []), (value, code, calls, se)
        assert 'set OUT / OUT_PREFIX instead' in se, (value, se)
    head = DECIDE_LSF.read_text().split('\nVENV=')[0]
    settings = ' '.join(line.lstrip('# ').strip() for line in head.splitlines() if line.startswith('#'))
    assert 'DECIDE_ARGS further decide options, passed last' in ' '.join(settings.split()), settings
    for phrase in ('guard counts manual excludes too', 'dataset=<id>', 'its own report section 4',
                   'summary.json guard.triggered', 'A token signed earlier also accepts a larger loss'):
        assert phrase in ' '.join(settings.split()), phrase


# ------------------------------------------------------------------------------------------------------ 21. stress
@pytest.mark.skipif(not os.environ.get('SCREEN_STRESS_DIR'), reason='opt-in: SCREEN_STRESS_DIR=<folder>')
def test_stress_largest_file():
    base = Path(os.environ['SCREEN_STRESS_DIR']) / f'screen_stress_{os.getpid()}'
    folder = base / 'silver' / 'xst9990'
    folder.mkdir(parents=True)
    try:
        started = time.time()
        nnz, ids = sss.write_big_csr(str(folder / 'xst9990_batch0.h5ad'), 1_617_614, 5000, 400, '9990_batch0')
        written = time.time() - started
        assert nnz == 647_045_600
        names = write_names(base / 'names.txt', ['xst9990'])
        token_dict = sss.write_token_dict(str(base / 'token_dictionary.pkl'), ids)
        heldout = sss.write_heldout(str(base / 'heldout.py'), [], [])
        out = base / 'screen'
        cmd = [sys.executable, '-B', str(SCRIPT), 'measure', '--out_dir', str(out), '--token_dict', token_dict,
               '--dataset_names', names, '--silver_roots', str(base / 'silver'), '--heldout', heldout]
        started = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        seconds = time.time() - started
        assert proc.returncode == 0, proc.stderr[-3000:]
        row = read_tsv(out / 'shards' / 'all_sections.tsv')[0]
        print(f'stress: {nnz} entries written in {written:.0f} s; measure took {seconds:.0f} s (the row: '
              f'{row["seconds"]} s), max_rss_mb {row["max_rss_mb"]}')
        assert row['status'] == 'ok' and int(row['cells']) == 1_617_614 and int(row['x_entries']) == nnz
        assert float(row['max_rss_mb']) < 3000
    finally:
        shutil.rmtree(base, ignore_errors=True)
