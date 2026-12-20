"""
Synthetic silver data for the corpus screen tests (screen_corpus_sections.py; test_screen_corpus_sections.py).

What it writes, with h5py only (the anndata on-disk layout that silver .h5ad files use, and the legacy layouts the
screen's reader still has to handle):
  write_h5ad()         one .h5ad file: X as int64 CSR with int32 indices / indptr (the corpus layout), CSC, dense,
                       non-canonical CSR (unsorted columns, split entries, stored zeros) or float32 / float64 CSR;
                       obs as a group (anndata >= 0.8: _index, column-order, categorical and nullable columns), as a
                       legacy compound dataset (categories in uns/<col>_categories) or as a group with a legacy
                       '__categories' group; var with _index (symbols) and ensembl_id; obsm/spatial; uns scalars.
  build_fixture_r()    fixture R of the test plan (D.1): 17 folders, 16 dataset ids, 86 sections in 87 files (the
                       two-file section 9050_batch0), two silver roots, two names files, a heldout module, a token
                       dictionary and a per-file overlay audit TSV. Every rule of decide has a section built to
                       trigger it; the expected decisions are in FIXTURE_R_EXPECTED.
  build_fixture_d()    fixture D (duplicates across sections): 29 sections on one 200-gene panel.
  build_test2_file()   the exact-metric files of test 2 (one per X layout, heterogeneous cells).
  write_big_csr()      a large int64 CSR file written in chunks (the stress test and the runtime measurement).

Cells are drawn as in the spec's prototypes: cell i of section s is default_rng([crc32(s), i]).multinomial(t, w)
with Zipf(0.8) gene weights times exp(0.15 g_dataset + 0.1 g_section); low-depth replacement cells use the key
s + ':alt'. Both fixture builders assert that no count vector occurs in two sections unless the fixture plans it.

This module is test support: it writes only below the folders it is given.
"""
import os
import pickle
import zlib
from collections import OrderedDict

import h5py
import numpy as np

STR = h5py.string_dtype('utf-8')


def crc(text):
    return zlib.crc32(text.encode('utf-8'))


# --------------------------------------------------------------------------------------------------------- columns
class Categorical:
    """A categorical obs / var column: categories (str or numbers) and integer codes (-1 = missing)."""

    def __init__(self, categories, codes):
        self.categories = list(categories)
        self.codes = np.asarray(codes, dtype=np.int32)


class Nullable:
    """A nullable integer / boolean column: values and a mask (True = missing)."""

    def __init__(self, values, mask):
        self.values = np.asarray(values)
        self.mask = np.asarray(mask, dtype=bool)


def categorical_of(values):
    """A Categorical of a list of str / None (categories sorted)."""
    cats = sorted({v for v in values if v is not None})
    pos = {c: i for i, c in enumerate(cats)}
    return Categorical(cats, [pos[v] if v is not None else -1 for v in values])


def _str_dataset(group, name, values):
    data = np.array([str(v) for v in values], dtype=object)
    ds = group.create_dataset(name, data=data, dtype=STR) if len(data) else group.create_dataset(
        name, shape=(0,), dtype=STR)
    ds.attrs['encoding-type'] = 'string-array'
    ds.attrs['encoding-version'] = '0.2.0'
    return ds


def _write_column(group, name, col):
    if isinstance(col, Categorical):
        g = group.create_group(name)
        g.attrs['encoding-type'] = 'categorical'
        g.attrs['encoding-version'] = '0.2.0'
        g.attrs['ordered'] = False
        if col.categories and all(isinstance(c, str) for c in col.categories):
            _str_dataset(g, 'categories', col.categories)
        else:
            g.create_dataset('categories', data=np.asarray(col.categories))
        g.create_dataset('codes', data=col.codes)
        return
    if isinstance(col, Nullable):
        g = group.create_group(name)
        g.attrs['encoding-type'] = 'nullable-integer' if col.values.dtype.kind in 'iu' else 'nullable-boolean'
        g.attrs['encoding-version'] = '0.1.0'
        g.create_dataset('values', data=col.values)
        g.create_dataset('mask', data=col.mask)
        return
    arr = np.asarray(col)
    if arr.dtype.kind in 'USO':
        _str_dataset(group, name, arr.tolist())
        return
    ds = group.create_dataset(name, data=arr)
    ds.attrs['encoding-type'] = 'array'
    ds.attrs['encoding-version'] = '0.2.0'


def _set_str_list_attr(node, name, values):
    if values:
        node.attrs.create(name, data=np.array(list(values), dtype=object), dtype=STR)
    else:
        node.attrs[name] = np.zeros(0, dtype=np.float64)


def _write_frame_group(f, frame, index, columns, legacy_categories=False):
    """A dataframe group (_index, column-order). legacy_categories: categorical columns are written as a codes
    dataset with their categories in a '__categories' group (anndata 0.7)."""
    g = f.create_group(frame)
    g.attrs['encoding-type'] = 'dataframe'
    g.attrs['encoding-version'] = '0.2.0'
    g.attrs['_index'] = '_index'
    _set_str_list_attr(g, 'column-order', list(columns))
    _str_dataset(g, '_index', index)
    legacy = g.create_group('__categories') if legacy_categories else None
    for name, col in columns.items():
        if legacy is not None and isinstance(col, Categorical):
            g.create_dataset(name, data=col.codes)
            _str_dataset(legacy, name, col.categories)
            continue
        _write_column(g, name, col)
    return g


def _write_obs_compound(f, index, columns):
    """Legacy (anndata < 0.7) compound obs: fields 'index' and the columns; categorical columns hold their codes
    and their categories go to uns/<col>_categories."""
    n = len(index)
    fields = [('index', f'S{max(1, max((len(s.encode()) for s in index), default=1))}')]
    values = {'index': np.array([s.encode() for s in index])}
    for name, col in columns.items():
        if isinstance(col, Categorical):
            fields.append((name, np.int32))
            values[name] = col.codes
            uns = f.require_group('uns')
            cats = col.categories
            if all(isinstance(c, str) for c in cats):
                uns.create_dataset(f'{name}_categories', data=np.array([c.encode() for c in cats]))
            else:
                uns.create_dataset(f'{name}_categories', data=np.asarray(cats))
            continue
        arr = np.asarray(col)
        if arr.dtype.kind in 'USO':
            enc = [str(v).encode() for v in arr.tolist()]
            fields.append((name, f'S{max(1, max((len(e) for e in enc), default=1))}'))
            values[name] = np.array(enc)
        else:
            fields.append((name, arr.dtype))
            values[name] = arr
    rec = np.zeros(n, dtype=fields)
    for name, _ in fields:
        rec[name] = values[name]
    f.create_dataset('obs', data=rec)


def write_h5ad(path, X, ensembl_ids, symbols=None, obs=None, obs_index=None, spatial='grid', uns=None,
               x_layout='csr', obs_layout='group', extra_x=None):
    """Write one synthetic silver file and return what was stored (for references): {'data', 'indices', 'indptr'}
    of a sparse X as written (non-canonical layouts included), 'n_obs', 'n_vars'.

    X: dense (n, p) counts (int or float). ensembl_ids: p ids (None = a missing id). obs: OrderedDict of columns
    (arrays, lists of str, Categorical, Nullable). spatial: an array (n, d) / (n,), None (no obsm/spatial).
    x_layout: csr, csr_float32, csr_float64, csc, dense, dense_float64, csr_noncanonical. obs_layout: group,
    compound, legacy_categories. uns: dict of str scalars; a value ('group',) writes a group, ('array', v) a
    1-element array."""
    X = np.asarray(X)
    n, p = X.shape
    obs = OrderedDict() if obs is None else OrderedDict(obs)
    obs_index = [str(i) for i in range(n)] if obs_index is None else list(obs_index)
    symbols = [f'gene{j}' for j in range(p)] if symbols is None else list(symbols)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    stored = {'n_obs': n, 'n_vars': p}
    with h5py.File(path, 'w') as f:
        f.attrs['encoding-type'] = 'anndata'
        f.attrs['encoding-version'] = '0.1.0'
        # X
        if x_layout in ('dense', 'dense_float64'):
            dtype = np.float64 if (x_layout == 'dense_float64' or X.dtype.kind == 'f') else np.int64
            ds = f.create_dataset('X', data=X.astype(dtype))
            ds.attrs['encoding-type'] = 'array'
            ds.attrs['encoding-version'] = '0.2.0'
        else:
            if x_layout == 'csc':
                major = X.T
            else:
                major = X
            indptr = [0]
            idx_parts, val_parts = [], []
            for r in range(major.shape[0]):
                nz = np.flatnonzero(major[r])
                v = major[r, nz]
                if x_layout == 'csr_noncanonical':
                    nz, v = nz[::-1], v[::-1]
                    cols, vals = [], []
                    for k, (c, x) in enumerate(zip(nz.tolist(), v.tolist())):
                        if k % 7 == 0:
                            cols += [c, c]
                            vals += [1, x - 1]
                        else:
                            cols.append(c)
                            vals.append(x)
                    zero_col = 0 if 0 not in set(nz.tolist()) else p - 1
                    cols.append(zero_col)
                    vals.append(0)
                    nz, v = np.asarray(cols, dtype=np.int64), np.asarray(vals)
                idx_parts.append(nz)
                val_parts.append(v)
                indptr.append(indptr[-1] + len(nz))
            indices = np.concatenate(idx_parts).astype(np.int32) if idx_parts else np.zeros(0, np.int32)
            data = np.concatenate(val_parts) if val_parts else np.zeros(0)
            if extra_x is not None:
                indices, data, indptr = extra_x(indices, data, np.asarray(indptr))
            ddtype = {'csr_float32': np.float32, 'csr_float64': np.float64}.get(
                x_layout, np.float64 if X.dtype.kind == 'f' else np.int64)
            data = np.asarray(data).astype(ddtype)
            g = f.create_group('X')
            g.attrs['encoding-type'] = 'csc_matrix' if x_layout == 'csc' else 'csr_matrix'
            g.attrs['encoding-version'] = '0.1.0'
            g.attrs['shape'] = np.array([n, p], dtype=np.int64)
            g.create_dataset('data', data=data)
            g.create_dataset('indices', data=indices.astype(np.int32))
            g.create_dataset('indptr', data=np.asarray(indptr, dtype=np.int32))
            stored.update(data=data, indices=indices.astype(np.int64), indptr=np.asarray(indptr, dtype=np.int64))
        # obs
        if obs_layout == 'compound':
            _write_obs_compound(f, obs_index, obs)
        else:
            _write_frame_group(f, 'obs', obs_index, obs,
                               legacy_categories=(obs_layout == 'legacy_categories'))
        # var
        var_cols = OrderedDict()
        if any(g is None for g in ensembl_ids):
            var_cols['ensembl_id'] = categorical_of(list(ensembl_ids))
        else:
            var_cols['ensembl_id'] = np.array(list(ensembl_ids), dtype=object)
        _write_frame_group(f, 'var', symbols, var_cols)
        # obsm
        obsm = f.create_group('obsm')
        obsm.attrs['encoding-type'] = 'dict'
        obsm.attrs['encoding-version'] = '0.1.0'
        if spatial is not None:
            sp = np.asarray(spatial)
            ds = obsm.create_dataset('spatial', data=sp.astype(np.float32))
            ds.attrs['encoding-type'] = 'array'
            ds.attrs['encoding-version'] = '0.2.0'
        # uns
        u = f.require_group('uns')
        for key, value in (uns or {}).items():
            if isinstance(value, tuple) and value and value[0] == 'group':
                u.create_group(key)
            elif isinstance(value, tuple) and value and value[0] == 'array':
                u.create_dataset(key, data=np.array([value[1]], dtype=object), dtype=STR)
            else:
                ds = u.create_dataset(key, data=str(value), dtype=STR)
                ds.attrs['encoding-type'] = 'string'
                ds.attrs['encoding-version'] = '0.2.0'
    return stored


def write_token_dict(path, gene_ids):
    """A token dictionary pickle: <pad>, <mask> and the vocabulary ids."""
    d = OrderedDict([('<pad>', 0), ('<mask>', 1)])
    for g in gene_ids:
        d.setdefault(g, len(d))
    with open(path, 'wb') as fh:
        pickle.dump(dict(d), fh)
    return path


def write_heldout(path, val, test, extra=None):
    lines = [f'VAL_BATCH_IDS = {list(val)!r}', f'TEST_BATCH_IDS = {list(test)!r}']
    for name, ids in (extra or {}).items():
        lines.append(f'{name} = {list(ids)!r}')
    with open(path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    return path


AUDIT_HEADER = ('section', 'dataset_id', 'folder', 'root', 'path', 'split', 'held_out', 'verdict', 'cells')


def write_audit_tsv(path, rows):
    """An overlay audit TSV with the columns decide needs (a subset of the real 62)."""
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\t'.join(AUDIT_HEADER) + '\n')
        for r in rows:
            fh.write('\t'.join(str(r.get(c, '')) for c in AUDIT_HEADER) + '\n')
    return path


# ------------------------------------------------------------------------------------------------------- the cells
def panel_ids(num, n, prefix='ENSG9'):
    return [f'{prefix}{num:02d}{i:08d}' for i in range(n)]


def gene_weights(dataset, section, ranks, mix=False, sigma_d=0.15, sigma_s=0.1):
    """Zipf(0.8) by rank, times exp(0.15 gd + 0.1 gs) (gd per dataset, gs per section), normalized."""
    ranks = np.asarray(ranks)
    w = (ranks + 1.0) ** -0.8
    if mix:
        w = 0.5 * w / w.sum() + 0.5 * w[::-1] / w.sum()
    gd = np.random.default_rng(crc(f'dataset:{dataset}')).standard_normal(1000)[ranks]
    gs = np.random.default_rng(crc(f'section:{section}')).standard_normal(1000)[ranks]
    w = w * np.exp(sigma_d * gd + sigma_s * gs)
    return w / w.sum()


def draw_cells(key, n, t, w, t_of_cell=None):
    """Cell i = default_rng([crc32(key), i]).multinomial(t, w)."""
    X = np.zeros((n, len(w)), np.int64)
    c = crc(key)
    for i in range(n):
        rng = np.random.default_rng([c, i])
        X[i] = rng.multinomial(int(t if t_of_cell is None else t_of_cell[i]), w)
    return X


def grid(side=30, step=1.0, rows=None):
    """Positions (10 + step i, 10 + step j), i = 0..side-1, j = 0..rows-1, cell index i * rows + j."""
    rows = rows or side
    i, j = np.meshgrid(np.arange(side), np.arange(rows), indexing='ij')
    return np.c_[10 + step * i.ravel(), 10 + step * j.ravel()].astype(float)


def assert_unique_vectors(sections, planned=()):
    """No count vector (of a vocabulary matrix) occurs in two sections unless (a, b) is planned."""
    owner = {}
    planned = {tuple(sorted(p)) for p in planned}
    for name, X in sections.items():
        for row in np.unique(X, axis=0):
            if row.sum() == 0:
                continue
            key = row.tobytes()
            prev = owner.get(key)
            if prev is not None and prev != name and tuple(sorted((prev, name))) not in planned:
                raise AssertionError(f'a count vector occurs in {prev} and {name}')
            owner.setdefault(key, name)


# ------------------------------------------------------------------------------------------------------- fixture R
PANEL_NUM = OrderedDict([('P1', 1), ('P3', 3), ('P4', 4), ('P6', 6), ('P7', 7), ('P10', 10), ('P12', 12), ('P20', 20)])


def panel_vocab(panel):
    if panel == 'P1m6':
        return panel_ids(1, 300)[:294]
    return panel_ids(PANEL_NUM[panel], 900 if panel == 'P4' else 300)


def panel_columns(panel):
    """(column ids, vocabulary mask, symbols): the vocabulary genes with one non-vocabulary column (ENSG8...)
    after every 10th of them (10 % extra columns)."""
    vocab = panel_vocab(panel)
    num = 1 if panel == 'P1m6' else PANEL_NUM[panel]
    n_extra = int(round(0.1 * len(vocab)))
    extra = panel_ids(num, n_extra, prefix='ENSG8')
    ids, mask, symbols = [], [], []
    k = 0
    for r, g in enumerate(vocab):
        ids.append(g)
        mask.append(True)
        symbols.append(f'G{num}_{r}')
        if (r + 1) % 10 == 0 and k < n_extra:
            ids.append(extra[k])
            mask.append(False)
            symbols.append(f'X{num}_{k}')
            k += 1
    return ids, np.asarray(mask), symbols


def embed(V, mask):
    """The full column matrix of a vocabulary matrix V (non-vocabulary columns zero)."""
    X = np.zeros((V.shape[0], len(mask)), dtype=V.dtype)
    X[:, np.flatnonzero(mask)] = V
    return X


# Expected decisions_proposed.tsv rows of fixture R (D.1): section -> (decision, reason). '<...>' parts are
# computed by the test from the dense matrices.
FIXTURE_R_EXPECTED = OrderedDict()


def _expect(section, decision, reason=''):
    FIXTURE_R_EXPECTED[section] = (decision, reason)


for _k in range(5):
    _expect(f'9001_batch{_k}', 'keep')
_expect('9001_batch5', 'review', 'dead_area:tile:0.138889')
_expect('9001_batch6', 'exclude', 'outlier_dataset:tx_median,genes_median')
_expect('9001_batch7', 'review', 'low_dataset:tx_median,genes_median;profile_differs:<profile_r>')
_expect('9001_batch8', 'review', 'low_dataset:floor_share')
_expect('9001_batch9', 'held_out')
for _k in range(3):
    _expect(f'9002_batch{_k}', 'keep')
for _k in range(3, 6):
    _expect(f'9002_batch{_k}', 'review', 'low_dataset:tx_median,genes_median;unit_bimodal:3/6')
_expect('9003_batch0', 'exclude', 'coordinates_nonfinite:0.05')
_expect('9003_batch1', 'exclude', 'coordinates_zero:1;coordinates_degenerate')
_expect('9003_batch2', 'review', 'coordinates_partial:nonfinite=0.00222222')
for _k in (3, 4, 5, 6):
    _expect(f'9003_batch{_k}', 'keep')
_expect('9003_batch7', 'review', 'coordinates_missing;audit_no_coordinates')
_expect('9003_batch8', 'review', 'coordinates_unsupported;audit_no_coordinates')
for _k in (0, 1, 2):
    _expect(f'9004_batch{_k}', 'keep')
_expect('9004_batch3', 'review', 'control_high:0.15')
_expect('9004_batch4', 'keep')
_expect('9004_batch5', 'review', 'dead_area:fov:0.133333')
_expect('9005_batch0', 'review', 'low_vs_panel:tx_median,genes_median;dataset_low_vs_panel:tx_median,genes_median')
for _k in range(3):
    _expect(f'9006_batch{_k}', 'review', 'low_vs_bin:tx_median,genes_median;dataset_low_vs_bin:tx_median,genes_median')
_expect('9007_batch0', 'review', 'top_gene:ENSG90700000000:<top1_share>')
_expect('9007_batch1', 'review', 'x_values:negative=1')
_expect('9007_batch2', 'review', 'x_noninteger:<x_noninteger_share>')
_expect('9007_batch3', 'keep')
_expect('9007_batch4', 'keep')
for _k in range(5):
    _expect(f'9010_batch{_k}', 'keep')
_expect('9010_batch5', 'review', 'low_dataset:tx_median,genes_median;cell_size_or_segmentation:density=1,area=0.3')
for _k in range(6):
    _expect(f'9011_batch{_k}', 'keep')
_expect('9011_batch6', 'review', 'low_dataset:tx_median,genes_median;condition_minority:fibrosis:2/7')
for _k in range(5):
    _expect(f'9012_batch{_k}', 'keep')
_expect('9012_batch5', 'keep')                    # gene_dropouts:6 is a note (FIX_SPEC R1)
for _k in range(3):
    _expect(f'9013_batch{_k}', 'keep')
_expect('9013_batch3', 'exclude', 'audit_overlay')
_expect('9013_batch4', 'review', 'within_section_copies:0.02')
_expect('9013_batch5', 'exclude', 'duplicate_rows:0.0506329')
_expect('9013_batch6', 'review', 'duplicate_rows:0.00990099')
_expect('9013_batch7', 'review', 'cell_loss:2')
for _k in (0, 1, 2, 5):
    _expect(f'9020_batch{_k}', 'keep')
_expect('9020_batch3', 'review', 'obs_misaligned:provider_exceed=<provider_exceed>,provider_spearman=<provider_spearman>')
_expect('9020_batch4', 'review', 'obs_misaligned:n_genes_below=<n_genes_below>')
for _k in range(5):
    _expect(f'9030_batch{_k}', 'keep')
_expect('9030_batch5', 'exclude', 'outlier_dataset:tx_median,genes_median')
_expect('9040_batch0', 'review', 'possible_copy:9041_batch0')
_expect('9041_batch0', 'held_out')
for _k in range(5):
    _expect(f'9050_batch{_k}', 'keep')


def _r_folder(dataset_id):
    return 'cmx9004' if dataset_id == '9004' else f'xfx{dataset_id}'


def build_fixture_r(base, sections_only=None):
    """Write fixture R below `base` and return its description:
    {'base', 'roots', 'names_files', 'heldout', 'token_dict', 'audit_tsv', 'audit_rows', 'folders',
     'sections': section -> {'X' (all rows, all columns), 'V' (vocabulary columns), 'kept', 'xy', 'ids' (column
     ids), 'mask', 'symbols', 'split', 'files': [(folder, file, row indices)], 'obs' extras, 'x_layout', ...}}.
    `sections_only`: build only these dataset ids (faster partial fixtures)."""
    base = os.path.abspath(base)
    root_a, root_b = os.path.join(base, 'silverA'), os.path.join(base, 'silverB')
    os.makedirs(root_a, exist_ok=True)
    os.makedirs(root_b, exist_ok=True)
    xy0 = grid()
    S = OrderedDict()

    def add(section, panel, V, xy, **kw):
        ds = section.split('_')[0]
        ids, mask, symbols = panel_columns(panel)
        d = dict(section=section, dataset_id=ds, panel=panel, V=V, xy=np.asarray(xy, float), ids=ids, mask=mask,
                 symbols=symbols, split='train', assay='xenium', tissue='skin', condition='healthy',
                 x_layout='csr', obs_layout='group', obs=OrderedDict(), kept=np.ones(len(V), bool),
                 spatial_mode='ok', cell_numbers=np.arange(len(V)), uns_extra={})
        d.update(kw)
        d['X'] = embed(V, mask)
        S[section] = d
        return d

    def normal(section, panel='P1', t=200, xy=None, mix=False):
        ds = section.split('_')[0]
        vocab = panel_vocab(panel)
        w = gene_weights(ds, section, np.arange(len(vocab)), mix=mix)
        xy = xy0 if xy is None else xy
        return draw_cells(section, len(xy), t, w), w, xy

    want = (lambda d: True) if sections_only is None else (lambda d: d in set(sections_only))
    # 9001
    if want('9001'):
        for k in range(10):
            s = f'9001_batch{k}'
            kw = {}
            if k == 5:
                V, w, xy = normal(s)
                tl = np.floor((xy - xy.min(0)) / 5.0).astype(int)
                dead = np.isin(tl[:, 0] * 6 + tl[:, 1], [0, 1, 2, 6, 7])
                V[dead] = draw_cells(s + ':alt', len(xy), 25, w)[dead]
            elif k == 6:
                V, w, xy = normal(s, t=60)
            elif k == 7:
                V, w, xy = normal(s, t=60, mix=True)
            elif k == 8:
                V, w, xy = normal(s)
                gi = np.round(xy - 10).astype(int)
                low = ((gi[:, 0] + 2 * gi[:, 1]) % 10) < 3
                V[low] = draw_cells(s + ':alt', len(xy), 15, w)[low]
            else:
                V, w, xy = normal(s)
            if k == 1:
                kw['x_layout'] = 'csc'
            elif k == 2:
                kw['x_layout'] = 'dense'
            elif k == 3:
                kw['x_layout'] = 'csr_noncanonical'
            elif k == 4:
                kw['x_layout'] = 'csr_float32'
            d = add(s, 'P1', V, xy, split='test' if k == 9 else 'train', **kw)
            if k == 0:
                extra_col = int(np.flatnonzero(~d['mask'])[0])
                d['X'][::10, extra_col] += 1
    # 9002
    if want('9002'):
        for k in range(6):
            s = f'9002_batch{k}'
            V, w, xy = normal(s, t=200 if k < 3 else 70)
            add(s, 'P1', V, xy)
    # 9003
    if want('9003'):
        for k in range(9):
            s = f'9003_batch{k}'
            V, w, xy = normal(s, 'P3')
            xy = xy.copy()
            kw = {}
            if k == 0:
                xy[::20, 0] = np.nan
            if k == 1:
                xy[:] = 0.0
            if k == 2:
                xy[[0, 450], 0] = np.nan
            kept = np.ones(len(xy), bool)
            if k in (3, 4):
                kept[::10] = False
            d = add(s, 'P3', V, xy, kept=kept, spatial_mode={7: 'missing', 8: 'one_d'}.get(k, 'ok'))
            if k == 3:
                d['obs']['filter_pass'] = kept.astype(np.int64)
            if k == 4:
                d['obs']['filter_pass'] = Categorical([0, 1], kept.astype(np.int32))
    # 9004: cosmx, P4 (900 genes), t 170, lung; 30 FOVs of 6 x 5 cells
    if want('9004'):
        fov_of = (np.floor((xy0[:, 0] - 10) / 6).astype(int) * 6 + np.floor((xy0[:, 1] - 10) / 5).astype(int))
        cell_id_in_fov = np.zeros(len(xy0), np.int64)
        for f_ in np.unique(fov_of):
            rows = np.flatnonzero(fov_of == f_)
            cell_id_in_fov[rows] = np.arange(1, len(rows) + 1)
        for k in range(6):
            s = f'9004_batch{k}'
            V, w, xy = normal(s, 'P4', t=170)
            neg, false = (20, 10) if k == 3 else (1, 1)
            if k == 5:
                deadf = np.isin(fov_of, [0, 1, 6, 7])
                V[deadf] = draw_cells(s + ':alt', len(xy), 25, w)[deadf]
            kept = np.ones(len(xy), bool)
            if k == 0:
                kept[::10] = False
            d = add(s, 'P4', V, xy, assay='cosmx', tissue='lung', kept=kept)
            tx = d['X'].sum(1)
            d['obs']['nCount_RNA'] = tx.astype(np.int64)
            d['obs']['nCount_negprobes'] = np.full(len(xy), neg, np.int64)
            d['obs']['nCount_falsecode'] = np.full(len(xy), false, np.int64)
            d['obs']['Area.um2'] = np.full(len(xy), 50.0)
            d['obs']['fov'] = fov_of.astype(np.int64)
            d['obs']['cell_ID'] = cell_id_in_fov.copy()
            if k == 0:
                d['obs']['filter_pass'] = Nullable(kept.astype(np.int64), np.zeros(len(xy), bool))
    # 9005
    if want('9005'):
        V, w, xy = normal('9005_batch0', t=70)
        add('9005_batch0', 'P1', V, xy)
    # 9006 (root B; legacy obs layouts)
    if want('9006'):
        for k in range(3):
            s = f'9006_batch{k}'
            V, w, xy = normal(s, 'P6', t=70)
            add(s, 'P6', V, xy, obs_layout={0: 'compound', 1: 'legacy_categories'}.get(k, 'group'))
    # 9007
    if want('9007'):
        for k in range(5):
            s = f'9007_batch{k}'
            vocab = panel_vocab('P7')
            w = gene_weights('9007', s, np.arange(len(vocab)))
            if k == 0:
                w = w * 0.6 / (1 - w[0])
                w[0] = 0.4
            V = draw_cells(s, len(xy0), 200, w)
            kw = {}
            if k == 2:
                kw['x_layout'] = 'csr_float64'
            d = add(s, 'P7', V, xy0, **kw)
            if k == 1:
                col = int(np.flatnonzero(d['mask'] & (d['X'][0] == 0))[0])
                d['X'][0, col] = -1
            if k == 2:
                d['X'] = d['X'].astype(np.float64)
                nz_r, nz_c = np.nonzero(d['X'])                 # row-major = CSR order
                sel = np.arange(0, len(nz_r), 50)
                d['X'][nz_r[sel], nz_c[sel]] += 0.5
    # 9010 (lymph node; transcript_counts, cell_area, nucleus_area)
    if want('9010'):
        for k in range(6):
            s = f'9010_batch{k}'
            V, w, xy = normal(s, 'P10', t=60 if k == 5 else 200)
            d = add(s, 'P10', V, xy, tissue='lymph node')
            d['obs']['transcript_counts'] = d['X'].sum(1).astype(np.int64)
            d['obs']['cell_area'] = np.full(len(xy), 30.0 if k == 5 else 100.0)
            d['obs']['nucleus_area'] = np.full(len(xy), 15.0 if k == 5 else 50.0)
    # 9011 (liver; two fibrosis sections)
    if want('9011'):
        for k in range(7):
            s = f'9011_batch{k}'
            V, w, xy = normal(s, 'P10', t=60 if k == 6 else 200)
            add(s, 'P10', V, xy, tissue='liver', condition='fibrosis' if k >= 5 else 'healthy')
    # 9012 (gene dropouts)
    if want('9012'):
        for k in range(6):
            s = f'9012_batch{k}'
            vocab = panel_vocab('P12')
            w = gene_weights('9012', s, np.arange(len(vocab)))
            if k == 5:
                w = w.copy()
                w[10:16] = 0
                w /= w.sum()
            add(s, 'P12', draw_cells(s, len(xy0), 200, w), xy0)
    # 9013
    if want('9013'):
        for k in range(8):
            s = f'9013_batch{k}'
            if k == 7:
                V, w, xy = normal(s, xy=grid(step=2.0))
            else:
                V, w, xy = normal(s)
            numbers = np.arange(len(V))
            if k == 4:
                V[100:118] = V[0:18]
            if k == 5:
                V = np.vstack([V, V[:48]])
                xy = np.vstack([xy, xy[:48]])
                numbers = np.arange(len(V))
            if k == 6:
                V = np.vstack([V, V[:9]])
                xy = np.vstack([xy, xy[:9]])
                numbers = np.arange(len(V))
            add(s, 'P1', V, xy, cell_numbers=numbers)
    # 9020 (alignment; kidney; lognormal depth)
    if want('9020'):
        for k in range(6):
            s = f'9020_batch{k}'
            vocab = panel_vocab('P20')
            w = gene_weights('9020', s, np.arange(len(vocab)))
            tcell = np.round(200 * np.exp(0.3 * np.random.default_rng(crc('t:' + s)).standard_normal(len(xy0))))
            tcell = np.maximum(tcell.astype(int), 30)
            V = draw_cells(s, len(xy0), None, w, t_of_cell=tcell)
            d = add(s, 'P20', V, xy0, tissue='kidney')
            unmapped = np.random.default_rng(crc('u:' + s)).poisson(3, len(xy0))
            prov = d['X'].sum(1) + unmapped
            ng = (d['X'] > 0).sum(1)
            if k == 3:
                prov = np.roll(prov, 1)
            if k == 4:
                ng = np.roll(ng, 1)
            d['obs']['transcript_counts'] = prov.astype(np.int64)
            d['obs']['n_genes'] = ng.astype(np.int64)
    # 9030 (one unit of two panels)
    if want('9030'):
        for k in range(6):
            s = f'9030_batch{k}'
            pn = 'P1' if k < 3 else 'P1m6'
            V, w, xy = normal(s, pn, t=60 if k == 5 else 200)
            add(s, pn, V, xy)
    # 9041 (validation) and its re-processed copy 9040
    if want('9041') or want('9040'):
        V41, w, xy = normal('9041_batch0', t=600)
        if want('9041'):
            add('9041_batch0', 'P1', V41, xy, split='validation')
        if want('9040'):
            V40 = np.random.default_rng(crc('copy:9040_batch0')).binomial(V41, 0.9)
            add('9040_batch0', 'P1', V40, xy0)
    # 9050 (the two-file section)
    if want('9050'):
        for k in range(5):
            s = f'9050_batch{k}'
            V, w, xy = normal(s, xy=grid(30, 1.0, 60) if k == 0 else None)
            add(s, 'P1', V, xy)
    # files
    folders = OrderedDict()
    for s, d in S.items():
        ds = d['dataset_id']
        if ds == '9050':
            if s == '9050_batch0':
                y = d['xy'][:, 1]
                d['files'] = [('xfx9050-s1', 'xfx9050_part1.h5ad', np.flatnonzero(y >= 40)),
                              ('xfx9050-s2', 'xfx9050_part2.h5ad', np.flatnonzero(y < 40))]
            else:
                d['files'] = [('xfx9050-s2', f'xfx9050-s2_batch{s.split("batch")[1]}.h5ad', np.arange(len(d['V'])))]
        else:
            folder = _r_folder(ds)
            d['files'] = [(folder, f'{folder}_batch{s.split("batch")[1]}.h5ad', np.arange(len(d['V'])))]
        for folder, fname, rows in d['files']:
            folders.setdefault(folder, []).append((s, fname))
    vocab_all = sorted({g for d in S.values() for g, m in zip(d['ids'], d['mask']) if m})
    out = OrderedDict([('base', base), ('roots', [root_a, root_b]), ('sections', S), ('folders', folders)])
    audit_rows = []
    for s, d in S.items():
        for folder, fname, rows in d['files']:
            root = root_b if folder == 'xfx9006' else root_a
            path = os.path.join(root, folder, fname)
            write_section_file(path, d, rows)
            kept = d['kept'][rows]
            xy = d['xy'][rows][kept]
            if d['spatial_mode'] == 'ok':
                cells_audit = str(int(kept.sum() - (~np.isfinite(xy).all(axis=1)).sum()))
            else:
                cells_audit = ''
            verdict = 'clean'
            if s == '9013_batch3':
                verdict = 'overlay'
            if s in ('9003_batch7', '9003_batch8'):
                verdict = 'no_coordinates'
            audit_rows.append(OrderedDict([('section', s), ('dataset_id', d['dataset_id']), ('folder', folder),
                                           ('root', root), ('path', path), ('split', d['split']),
                                           ('held_out', 'false' if d['split'] == 'train' else 'true'),
                                           ('verdict', verdict), ('cells', cells_audit)]))
    if sections_only is None or '9007' in set(sections_only):
        # a decoy copy of xfx9007 in root B: never read (root A comes first)
        decoy = os.path.join(root_b, 'xfx9007')
        os.makedirs(decoy, exist_ok=True)
        with open(os.path.join(decoy, 'xfx9007_batch0.h5ad'), 'wb') as fh:
            fh.write(b'not an hdf5 file: the decoy must never be read')
    names = list(folders)
    first = [n for n in names if n not in ('xfx9041', 'xfx9050-s1')]
    names1 = os.path.join(base, 'names_main.txt')
    names2 = os.path.join(base, 'names_additional.txt')
    with open(names1, 'w') as fh:
        fh.write('# fixture R dataset folders\n\n')
        for k, n in enumerate(first):
            fh.write(f'  {n}  \n' if k == 3 else f'{n}\n')
            if k == 5:
                fh.write('\n# a comment between names\n')
    with open(names2, 'w') as fh:
        fh.write('hst_corpus_fixture\n')
        rest = [n for n in names if n not in first]
        repeats = first[:2]
        for n in repeats + rest:
            fh.write(f'{n}\n')
    heldout = write_heldout(os.path.join(base, 'heldout_fixture.py'),
                            [s for s, d in S.items() if d['split'] == 'validation'],
                            [s for s, d in S.items() if d['split'] == 'test'],
                            extra={'EXTRA_TEST_BATCH_IDS': [s for s, d in S.items() if d['split'] == 'test']})
    token_dict = write_token_dict(os.path.join(base, 'token_dictionary_fixture.pkl'),
                                  vocab_all + panel_ids(90, 200) + test2_vocab())
    audit = write_audit_tsv(os.path.join(base, 'audit_fixture_r.tsv'), audit_rows)
    vectors = OrderedDict((s, d['V'][d['kept']]) for s, d in S.items())
    assert_unique_vectors(vectors, planned=[])
    out.update(names_files=[names1, names2], heldout=heldout, token_dict=token_dict, audit_tsv=audit,
               audit_rows=audit_rows, names=names)
    return out


def write_section_file(path, d, rows):
    """Write the rows `rows` of a fixture section description `d` as one silver file."""
    X = d['X'][rows]
    n = len(rows)
    numbers = d['cell_numbers'][rows]
    obs = OrderedDict()
    obs['cell_id'] = [f"{d['section']}_{i}" for i in numbers]
    for name, col in d['obs'].items():
        if isinstance(col, Categorical):
            obs[name] = Categorical(col.categories, col.codes[rows])
        elif isinstance(col, Nullable):
            obs[name] = Nullable(col.values[rows], col.mask[rows])
        else:
            obs[name] = np.asarray(col)[rows]
    if d['obs_layout'] == 'legacy_categories':
        obs['cell_id'] = Categorical(list(obs['cell_id']), np.arange(n))
    xy = d['xy'][rows]
    spatial = {'ok': xy, 'missing': None, 'one_d': xy[:, 0]}[d['spatial_mode']]
    uns = OrderedDict([('dataset_id', d['dataset_id']), ('batch', f"batch{d['section'].split('batch')[1]}"),
                       ('assay', d['assay']), ('species', 'human'), ('tissue', d['tissue']),
                       ('condition', d['condition'])])
    uns.update(d.get('uns_extra') or {})
    return write_h5ad(path, X, d['ids'], symbols=d['symbols'], obs=obs,
                      obs_index=[f'cell{int(i)}' for i in numbers], spatial=spatial, uns=uns,
                      x_layout=d['x_layout'], obs_layout=d['obs_layout'])


# ------------------------------------------------------------------------------------------------------- fixture D
def build_fixture_d(base):
    """Write fixture D (duplicates) below `base`: one root, one folder per dataset id (xfd<id>), one file per
    section. Returns {'base', 'roots', 'names_files', 'heldout', 'token_dict', 'audit_tsv', 'sections'}."""
    base = os.path.abspath(base)
    root = os.path.join(base, 'silverD')
    vocab = panel_ids(90, 200)
    ranks = np.arange(200)

    def w_of(dataset, key):
        return gene_weights(dataset, key, ranks)

    def own(name, n, t=100):
        return draw_cells(name, n, t, w_of(name.split('_')[0], name))

    S = OrderedDict()

    def sec(name, V, xy=None, split='train', layout='csr'):
        S[name] = dict(section=name, dataset_id=name.split('_')[0], V=V, xy=grid(20) if xy is None else xy,
                       split=split, x_layout=layout)

    A = own('9101_batch0', 400)
    sec('9101_batch0', A)
    B = np.vstack([A[:300], own('9101_batch1', 100)])
    sec('9101_batch1', B)
    C = np.vstack([A[150:300], B[300:400], own('9101_batch2', 150)])
    sec('9101_batch2', C)
    SH = draw_cells('9102:shared', 240, 100, w_of('9102', '9102:shared'))
    for k in range(3):
        s = f'9102_batch{k}'
        sec(s, np.vstack([SH, own(s, 160)]))
    CM = draw_cells('9103:common', 30, 100, w_of('9103', '9103:common'))
    for k in range(5):
        s = f'9103_batch{k}'
        sec(s, np.vstack([CM, own(s, 370)]))
    for k in range(3):
        s = f'9104_batch{k}'
        low = np.zeros((100, 200), np.int64)
        low[:50, 0] = 20
        low[50:, 1] = 20
        sec(s, np.vstack([low, own(s, 300)]))
    K = own('9105_batch0', 400)
    K[40:80] = K[0:40]
    sec('9105_batch0', K)
    L = own('9105_batch1', 400)
    L[0:150] = K[200:350]
    sec('9105_batch1', L)
    for k in (2, 3):
        s = f'9105_batch{k}'
        sec(s, own(s, 400))
    M = own('9106_batch0', 400)
    xy = grid(20)
    sec('9106_batch0', np.vstack([M, M[:20]]), np.vstack([xy, xy[:20]]))
    N = own('9107_batch0', 400)
    for k, layout in enumerate(('csr', 'csc', 'dense', 'csr_noncanonical')):
        sec(f'9107_batch{k}', N.copy(), layout=layout)
    P = own('9108_batch0', 400)
    sec('9108_batch0', P, split='validation')
    Q2 = own('9109_batch0', 400)
    Q2[:260] = P[:260]
    sec('9109_batch0', Q2)
    Q3 = own('9109_batch1', 400)
    Q3[:5] = P[300:305]
    sec('9109_batch1', Q3)
    R2 = np.vstack([own('9110_batch0', 300, t=15), A[300:400]])
    sec('9110_batch0', R2)
    G0 = own('9111_batch0', 400)
    sec('9111_batch0', G0)
    sec('9111_batch1', np.random.default_rng(crc('copy:9111_batch1')).binomial(G0, 0.9))
    planned = [('9101_batch0', '9101_batch1'), ('9101_batch0', '9101_batch2'), ('9101_batch1', '9101_batch2'),
               ('9101_batch0', '9110_batch0'), ('9101_batch1', '9110_batch0'), ('9101_batch2', '9110_batch0')]
    planned += [(f'9102_batch{a}', f'9102_batch{b}') for a in range(3) for b in range(3) if a < b]
    planned += [(f'9103_batch{a}', f'9103_batch{b}') for a in range(5) for b in range(5) if a < b]
    planned += [(f'9104_batch{a}', f'9104_batch{b}') for a in range(3) for b in range(3) if a < b]
    planned += [('9105_batch0', '9105_batch1')]
    planned += [(f'9107_batch{a}', f'9107_batch{b}') for a in range(4) for b in range(4) if a < b]
    planned += [('9108_batch0', '9109_batch0'), ('9108_batch0', '9109_batch1')]
    assert_unique_vectors(OrderedDict((s, d['V']) for s, d in S.items()), planned=planned)
    audit_rows = []
    folders = OrderedDict()
    symbols = [f'GQ_{r}' for r in range(200)]
    for s, d in S.items():
        folder = f"xfd{d['dataset_id']}"
        fname = f"{folder}_batch{s.split('batch')[1]}.h5ad"
        folders.setdefault(folder, []).append((s, fname))
        path = os.path.join(root, folder, fname)
        n = len(d['V'])
        obs = OrderedDict([('cell_id', [f'{s}_{i}' for i in range(n)])])
        uns = OrderedDict([('dataset_id', d['dataset_id']), ('batch', f"batch{s.split('batch')[1]}"),
                           ('assay', 'xenium'), ('species', 'human'), ('tissue', 'skin'), ('condition', 'healthy')])
        write_h5ad(path, d['V'], vocab, symbols=symbols, obs=obs, obs_index=[f'cell{i}' for i in range(n)],
                   spatial=d['xy'], uns=uns, x_layout=d['x_layout'])
        d['files'] = [(folder, fname, np.arange(n))]
        audit_rows.append(OrderedDict([('section', s), ('dataset_id', d['dataset_id']), ('folder', folder),
                                       ('root', root), ('path', path), ('split', d['split']),
                                       ('held_out', 'false' if d['split'] == 'train' else 'true'),
                                       ('verdict', 'clean'), ('cells', str(n))]))
    names = os.path.join(base, 'names_d.txt')
    with open(names, 'w') as fh:
        fh.write('\n'.join(folders) + '\n')
    heldout = write_heldout(os.path.join(base, 'heldout_d.py'),
                            [s for s, d in S.items() if d['split'] == 'validation'], [])
    token_dict = write_token_dict(os.path.join(base, 'token_dictionary_d.pkl'), vocab)
    audit = write_audit_tsv(os.path.join(base, 'audit_fixture_d.tsv'), audit_rows)
    return OrderedDict([('base', base), ('roots', [root]), ('names_files', [names]), ('heldout', heldout),
                        ('token_dict', token_dict), ('audit_tsv', audit), ('audit_rows', audit_rows),
                        ('sections', S), ('folders', folders), ('names', list(folders))])


# --------------------------------------------------------------------------------------------------- test-2 files
# One file per X layout (D.1 test 2). The integer layouts (int64 CSR, and the int64 CSR of the legacy compound obs
# file) cannot store NaN or 2.5: they hold the negative value only; the float layouts hold all three planted values.
TEST2_LAYOUTS = ('csr', 'csc', 'dense', 'csr_noncanonical', 'csr_float32', 'compound')
TEST2_CELLS = {'csr': 157, 'csc': 201, 'dense': 251, 'csr_noncanonical': 303, 'csr_float32': 351, 'compound': 401}
TEST2_INTEGER = ('csr', 'compound')


def test2_vocab():
    return panel_ids(95, 120)


def test2_columns():
    """130 columns: 120 vocabulary genes, 8 ids outside the vocabulary, one column repeating vocabulary id 10 (a
    duplicated Ensembl id) and one column without an id (None)."""
    vocab = test2_vocab()
    extra = panel_ids(95, 8, prefix='ENSG8')
    ids = []
    for r in range(120):
        ids.append(vocab[r])
        if r % 15 == 14:
            ids.append(extra[r // 15])
    ids.insert(37, vocab[10])
    ids.insert(90, None)
    assert len(ids) == 130
    symbols = [f'S{j}' for j in range(len(ids))]
    return ids, symbols


def build_test2_file(path, layout, seed=0):
    """One exact-metric file (D.1 test 2). Returns {'X' (dense float64, all rows, the planted values), 'kept', 'xy',
    'ids', 'symbols', 'obs' (as written), 'obs_index', 'uns', 'layout', 'x_layout', 'stored'}."""
    n = TEST2_CELLS[layout]
    rng = np.random.default_rng([seed, crc(layout)])
    ids, symbols = test2_columns()
    p = len(ids)
    X = np.zeros((n, p), dtype=np.float64)
    t = np.clip(np.round(np.exp(rng.normal(4.0, 1.4, n))), 1, 3000).astype(int)
    for i in range(n):
        k = int(rng.integers(1, min(p, t[i]) + 1))           # genes of the cell (each gets at least one count)
        cols = rng.choice(p, size=k, replace=False)
        X[i, cols] = rng.multinomial(t[i] - k, np.full(k, 1.0 / k)) + 1
    kept = np.ones(n, bool)
    kept[::7] = False
    xy = np.c_[rng.uniform(0, 40, n), rng.uniform(0, 25, n)]
    for i in np.flatnonzero(~kept):                          # filtered rows: t 5,000 on 100 genes, all at (-500, -500)
        X[i] = 0
        cols = rng.choice(p, size=100, replace=False)
        X[i, cols] = rng.multinomial(5000 - 100, np.full(100, 0.01)) + 1
        xy[i] = (-500.0, -500.0)
    kept_rows = np.flatnonzero(kept)
    xy[kept_rows[[50, 60, 70, 80, 90]]] = xy[kept_rows[[3, 10, 20, 30, 40]]]    # 5 duplicated positions
    xy[kept_rows[[5, 15]], 0] = np.nan                                           # 2 NaN coordinates
    xy = xy.astype(np.float32).astype(np.float64)            # as stored (obsm/spatial is float32)
    a, b, c = kept_rows[[25, 35, 45]]                        # a negative, a NaN and a non-integer value
    X[a, int(np.flatnonzero(X[a] == 0)[0])] = -2.0
    if layout not in TEST2_INTEGER:
        X[b, int(np.flatnonzero(X[b] > 0)[0])] = np.nan
        X[c, int(np.flatnonzero(X[c] > 0)[-1])] += 0.5
    obs_index = [f'bc{i}' for i in range(n)]
    obs = OrderedDict()
    obs['cell_id'] = [f'9500_batch{TEST2_LAYOUTS.index(layout)}_{i}' for i in range(n)]
    obs['filter_pass'] = kept.astype(np.int64)
    finite_sum = np.where(np.isfinite(X), X, 0).sum(axis=1)
    prov = np.round(finite_sum + rng.poisson(2, n)).astype(int)
    prov_text = [str(v) for v in prov]
    prov_text[int(kept_rows[7])] = 'n/a'
    obs['transcript_counts'] = categorical_of(prov_text)     # categorical of strings, one value 'n/a'
    obs['nCount_RNA'] = np.array([str(v) for v in prov], dtype=object)
    area = rng.uniform(20, 200, n)
    area[kept_rows[[2, 9]]] = np.nan
    area[kept_rows[11]] = 1.0                                # a tiny cell
    obs['cell_area'] = area
    obs['nucleus_area'] = area * rng.uniform(0.2, 0.8, n)
    fov = np.floor(np.nan_to_num(xy[:, 0], nan=0.0) / 10).astype(int) % 4
    obs['fov'] = categorical_of([str(v) for v in fov])       # FOV labels: a categorical of strings
    orig = list(obs_index)
    for i in range(0, n, 2):
        orig[i] = f'other{i}'
    obs['original_cell_id'] = orig                           # equal to the obs index in half the cells
    obs['n_genes'] = ((X > 0) & np.isfinite(X)).sum(axis=1).astype(np.int64)
    uns = OrderedDict([('dataset_id', '9500'), ('batch', f'batch{TEST2_LAYOUTS.index(layout)}'),
                       ('assay', 'xenium'), ('species', 'human'), ('tissue', 'Skin '), ('condition', 'Healthy')])
    if layout == 'csr':
        uns['tissue'] = ('group',)                           # read_failed:uns_tissue
    if layout == 'csc':
        uns['assay'] = ('array', 'Xenium')                   # a 1-element array: accepted as a scalar
    x_layout = 'csr' if layout == 'compound' else layout
    obs_layout = 'compound' if layout == 'compound' else 'group'
    Xw = X.astype(np.int64) if layout in TEST2_INTEGER else X
    stored = write_h5ad(path, Xw, ids, symbols=symbols, obs=obs, obs_index=obs_index, spatial=xy, uns=uns,
                        x_layout=x_layout, obs_layout=obs_layout)
    return OrderedDict([('X', X), ('kept', kept), ('xy', xy), ('ids', ids), ('symbols', symbols), ('obs', obs),
                        ('obs_index', obs_index), ('uns', uns), ('layout', layout), ('x_layout', x_layout),
                        ('stored', stored)])


# --------------------------------------------------------------------------------------------------- large files
def write_big_csr(path, n_cells, n_genes, nnz_per_cell, cell_id_prefix, chunk_cells=200_000, seed=0,
                  numbers=None, y_offset=0.0, gene_prefix='ENSG97'):
    """A large silver-like file: int64 CSR with int32 indices / indptr, written in chunks (uncompressed, as the
    corpus files are). Each cell has nnz_per_cell distinct genes (a random window of the panel) with counts 1-8.
    `numbers`: the cell numbers of the cell ids (default 0..n-1). Returns (stored entries, the column gene ids)."""
    rng = np.random.default_rng(seed)
    nnz = int(n_cells) * int(nnz_per_cell)
    numbers = np.arange(n_cells) if numbers is None else np.asarray(numbers)
    ids = panel_ids(int(gene_prefix[-2:]), n_genes, prefix=gene_prefix[:-2])
    with h5py.File(path, 'w') as f:
        f.attrs['encoding-type'] = 'anndata'
        f.attrs['encoding-version'] = '0.1.0'
        g = f.create_group('X')
        g.attrs['encoding-type'] = 'csr_matrix'
        g.attrs['encoding-version'] = '0.1.0'
        g.attrs['shape'] = np.array([n_cells, n_genes], dtype=np.int64)
        data = g.create_dataset('data', shape=(nnz,), dtype=np.int64, chunks=(min(nnz, 1 << 20),))
        indices = g.create_dataset('indices', shape=(nnz,), dtype=np.int32, chunks=(min(nnz, 1 << 20),))
        g.create_dataset('indptr', data=(np.arange(n_cells + 1, dtype=np.int64) * nnz_per_cell).astype(np.int32)
                         if nnz < 2 ** 31 else np.arange(n_cells + 1, dtype=np.int64) * nnz_per_cell)
        base_cols = np.arange(nnz_per_cell, dtype=np.int64)
        for a in range(0, n_cells, chunk_cells):
            b = min(n_cells, a + chunk_cells)
            m = b - a
            start = rng.integers(0, max(1, n_genes - nnz_per_cell + 1), m)
            cols = (start[:, None] + base_cols[None, :]).reshape(-1)
            vals = rng.integers(1, 9, m * nnz_per_cell)
            indices[a * nnz_per_cell:b * nnz_per_cell] = cols.astype(np.int32)
            data[a * nnz_per_cell:b * nnz_per_cell] = vals
        obs = f.create_group('obs')
        obs.attrs['encoding-type'] = 'dataframe'
        obs.attrs['encoding-version'] = '0.2.0'
        obs.attrs['_index'] = '_index'
        _set_str_list_attr(obs, 'column-order', ['cell_id', 'transcript_counts', 'cell_area', 'nucleus_area'])
        cid = obs.create_dataset('cell_id', shape=(n_cells,), dtype=STR, chunks=(min(n_cells, 1 << 16),))
        idx = obs.create_dataset('_index', shape=(n_cells,), dtype=STR, chunks=(min(n_cells, 1 << 16),))
        for a in range(0, n_cells, chunk_cells):
            b = min(n_cells, a + chunk_cells)
            cid[a:b] = np.array([f'{cell_id_prefix}_{i}' for i in numbers[a:b]], dtype=object)
            idx[a:b] = np.array([f'bc{i}' for i in numbers[a:b]], dtype=object)
        tc = rng.integers(nnz_per_cell * 4, nnz_per_cell * 6, n_cells)
        obs.create_dataset('transcript_counts', data=tc)
        obs.create_dataset('cell_area', data=rng.uniform(20, 200, n_cells))
        obs.create_dataset('nucleus_area', data=rng.uniform(10, 60, n_cells))
        var = f.create_group('var')
        var.attrs['encoding-type'] = 'dataframe'
        var.attrs['encoding-version'] = '0.2.0'
        var.attrs['_index'] = '_index'
        _set_str_list_attr(var, 'column-order', ['ensembl_id'])
        var.create_dataset('_index', data=np.array([f's{j}' for j in range(n_genes)], dtype=object), dtype=STR)
        var.create_dataset('ensembl_id', data=np.array(ids, dtype=object), dtype=STR)
        side = int(np.ceil(np.sqrt(n_cells)))
        k = np.arange(n_cells)
        xy = np.c_[(k // side) * 10.0, (k % side) * 10.0 + y_offset].astype(np.float32)
        obsm = f.create_group('obsm')
        obsm.create_dataset('spatial', data=xy)
        u = f.create_group('uns')
        dataset_id, batch = cell_id_prefix.split('_', 1)
        for key, value in (('dataset_id', dataset_id), ('batch', batch), ('assay', 'xenium'), ('species', 'human'),
                           ('tissue', 'lymph node'), ('condition', 'healthy')):
            u.create_dataset(key, data=value, dtype=STR)
    return nnz, ids
