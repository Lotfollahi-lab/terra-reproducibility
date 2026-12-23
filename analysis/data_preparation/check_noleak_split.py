#!/usr/bin/env python
"""
Independent check of the leak-free split written by make_noleak_split.py.

It does not reuse the builder's section map. It makes its own single
sequential pass over the corpus and reads two columns from each record batch:
the cell ids (section of every row, by TERRA's _batch_ids_from_cell_ids) and
the corpus's own n_nonzero_tokens. On Lustre that pass is I/O-bound (about an
hour for corpus C, whichever columns are read), so nothing reads the corpus a
second time; every check below is an array lookup. Then it checks:
  - TERRA's load_precomputed_split accepts the split (identity check);
  - the record: format, corpus rows, excluded batch ids = the October held-out
    sections (read from the cell ids at the October validation and test rows)
    plus the excluded sections;
  - no selected row belongs to an excluded or held-out section;
  - the selected sections are exactly the October training sections minus the
    excluded ones, each with all of its corpus rows;
  - the selected rows are the October train rows minus the excluded sections'
    rows, in the same order;
  - the lengths list has one entry per row and equals the October lengths list
    at the same rows, and the corpus's own n_nonzero_tokens at every selected
    row (the length keys the sampler sorts by belong to the right cells);
  - the row counts and steps per epoch equal the builder's record.
Prints PASS/FAIL lines and 'RESULT: PASS' or 'RESULT: FAIL' (exit 1).
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

NAME = 'hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_10'
D = '/lustre/scratch126/cellgen/lotfollahi/DATASETS'
DEFAULT_CORPUS = f'{D}/gold/cell-graph-tokenizer/hst_corpus_110m/{NAME}.dataset'
DEFAULT_TOK = f'{D}/tokenizer'
DEFAULT_EXCLUDE = ['1011_batch12', '1011_batch13', '1000_batch9',
                   '1011_batch19', '75_batch0', '75_batch1', '75_batch2',
                   '75_batch3']

RESULTS = []


def check(ok, msg):
    RESULTS.append(bool(ok))
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    return ok


def corpus_pass(ds, batch_ids_of, nnz_column='n_nonzero_tokens'):
    """One sequential pass over the record batches of the corpus, reading the
    cell_id and nnz_column columns together. Returns (codes, nnz, names):
    codes[r] is the section of row r as an index into the sorted array names,
    nnz[r] the corpus's n_nonzero_tokens of row r."""
    if ds._indices is not None:
        raise ValueError('The corpus must be read without an indices mapping.')
    import pyarrow as pa
    table = ds.data.table.select(['cell_id', nnz_column])
    if not pa.types.is_integer(table.schema.field(nnz_column).type):
        raise ValueError(f'{nnz_column} is not an integer column.')
    n = ds.num_rows
    codes = np.empty(n, dtype=np.int32)
    nnz = np.empty(n, dtype=np.int64)
    code_of = {}
    off = 0
    for rb in table.to_batches():
        k = rb.num_rows
        if k == 0:
            continue
        cid, nz = rb.column(0), rb.column(1)
        if cid.null_count or nz.null_count:
            raise ValueError(f'cell_id or {nnz_column} holds nulls.')
        if off + k > n:
            raise ValueError('The record batches hold more rows than the corpus.')
        b = batch_ids_of(np.asarray(cid.to_numpy(zero_copy_only=False),
                                    dtype='U'))
        u, inv = np.unique(b, return_inverse=True)
        gc = np.asarray([code_of.setdefault(x, len(code_of))
                         for x in u.tolist()], dtype=np.int32)
        codes[off:off + k] = gc[inv.ravel()]
        nnz[off:off + k] = nz.to_numpy(zero_copy_only=False)
        off += k
    if off != n:
        raise ValueError(f'The pass read {off:,} rows, the corpus has {n:,}.')
    order = sorted(code_of)
    remap = np.empty(len(code_of), dtype=np.int32)
    for new, x in enumerate(order):
        remap[code_of[x]] = new
    return remap[codes], nnz, np.asarray(order, dtype='U')


def load_list(path):
    with open(path, 'rb') as f:
        obj = pickle.load(f)
    return np.asarray(obj, dtype=np.int64)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--corpus', default=DEFAULT_CORPUS)
    p.add_argument('--tokenizer_dir', default=DEFAULT_TOK)
    p.add_argument('--name', default=NAME)
    p.add_argument('--tag', default='train_oct2025_noleak')
    p.add_argument('--exclude', nargs='+', default=DEFAULT_EXCLUDE)
    a = p.parse_args(argv)

    from datasets import load_from_disk
    from terra.datasets.utils import (PRECOMPUTED_SPLIT_FORMAT,
                                      _batch_ids_from_cell_ids,
                                      _identity_positions,
                                      load_precomputed_split)
    tok = a.tokenizer_dir
    f_split = os.path.join(tok, f'{a.name}_precomputed_split_{a.tag}.pkl')
    f_len = os.path.join(tok, f'{a.name}_n_nonzero_tokens_{a.tag}.pkl')
    f_json = f_split + '.json'
    f_old = {s: os.path.join(tok, f'{a.name}_precomputed_split_{s}_old.pkl')
             for s in ('train', 'validation', 'test')}
    f_old_len = os.path.join(tok, f'{a.name}_n_nonzero_tokens_train_old.pkl')
    exclude = set(a.exclude)

    ds = load_from_disk(a.corpus)
    n_rows = len(ds)
    print(f'corpus rows {n_rows:,}', flush=True)

    idx = np.asarray(load_precomputed_split(f_split, ds), dtype=np.int64)
    check(True, f'TERRA load_precomputed_split accepts the split ({len(idx):,} rows)')
    with open(f_split, 'rb') as f:
        rec = pickle.load(f)
    check(isinstance(rec, dict) and rec.get('format') == PRECOMPUTED_SPLIT_FORMAT,
          'record format terra_precomputed_split_v1')
    check(rec.get('n_rows') == n_rows, f"record n_rows {rec.get('n_rows')} = corpus rows")
    check(list(rec.get('identity_positions', [])) == _identity_positions(n_rows),
          f"record holds TERRA's {len(rec.get('identity_positions', []))} identity rows")
    check(bool(len(idx)) and (np.diff(idx) > 0).all() and idx[0] >= 0
          and idx[-1] < n_rows, 'rows strictly increasing, inside the corpus')

    print('corpus pass: cell ids and n_nonzero_tokens', flush=True)
    t0 = time.time()
    codes, corpus_nnz, names = corpus_pass(ds, _batch_ids_from_cell_ids)
    counts = np.bincount(codes, minlength=len(names))
    full = dict(zip(names.tolist(), counts.tolist()))
    print(f'corpus pass done ({time.time() - t0:.0f} s)', flush=True)
    check(int(counts.sum()) == n_rows and len(codes) == n_rows,
          f'section pass covers the corpus ({len(names)} sections)')
    excl_codes = np.asarray([int(np.searchsorted(names, s)) for s in sorted(exclude)])
    check(all(c < len(names) and names[c] == s for c, s in zip(excl_codes, sorted(exclude))),
          'every excluded section is in the corpus')

    old = {s: load_list(f) for s, f in f_old.items()}
    inside = all(len(v) and v.min() >= 0 and v.max() < n_rows for v in old.values())
    if not check(inside, 'every October list lies inside the corpus rows'):
        print('RESULT: FAIL', flush=True)
        return 1
    held_codes = np.unique(np.concatenate([codes[old['validation']],
                                           codes[old['test']]]))
    old_codes = codes[old['train']]
    train_secs = np.unique(old_codes)
    held = set(names[held_codes].tolist())
    old_train_secs = set(names[train_secs].tolist())
    print(f'October held-out sections {len(held)}, training sections '
          f'{len(old_train_secs)}', flush=True)
    check(not (held & old_train_secs), 'October training and held-out sections are disjoint')
    check(exclude <= old_train_secs, 'every excluded section is an October training section')
    check(set(rec.get('excluded_batch_ids') or []) == held | exclude,
          f"record excluded_batch_ids = October held-out + excluded "
          f"({len(rec.get('excluded_batch_ids') or [])})")

    sel_codes = codes[idx]
    u, n = np.unique(sel_codes, return_counts=True)
    sel_secs = set(names[u].tolist())
    check(not (sel_secs & exclude), 'no selected row is in an excluded section')
    check(not (sel_secs & held), 'no selected row is in an October held-out section')
    check(sel_secs == old_train_secs - exclude,
          f'selected sections = October training sections minus excluded '
          f'({len(sel_secs)})')
    partial = [names[c] for c, k in zip(u.tolist(), n.tolist())
               if full[names[c]] != k]
    check(not partial, f'every selected section has all its corpus rows '
          f'(partial: {partial[:5]})')

    expected = old['train'][~np.isin(old_codes, excl_codes)]
    check(np.array_equal(expected, idx),
          'rows = October train rows minus the excluded sections, same order')
    removed = len(old['train']) - len(idx)
    per_section = {s: int(np.count_nonzero(old_codes == c))
                   for s, c in zip(sorted(exclude), excl_codes)}
    print(f'removed rows {removed:,}: {per_section}', flush=True)

    lengths = load_list(f_len)
    old_len = load_list(f_old_len)
    same_n = len(lengths) == len(idx)
    check(same_n, f'lengths list has one entry per row ({len(lengths):,})')
    pos = np.minimum(np.searchsorted(old['train'], idx), len(old['train']) - 1)
    check(same_n and len(old_len) == len(old['train'])
          and np.array_equal(old['train'][pos], idx)
          and np.array_equal(old_len[pos], lengths),
          'lengths = October lengths at the same rows')
    n_diff = int(np.count_nonzero(corpus_nnz[idx] != lengths)) if same_n else -1
    check(n_diff == 0, f"lengths = the corpus's own n_nonzero_tokens at every "
          f"selected row ({n_diff:,} differ)")
    if len(old_len) == len(old['train']):
        d_old = int(np.count_nonzero(corpus_nnz[old['train']] != old_len))
        print(f'October train lengths list vs the corpus n_nonzero_tokens: '
              f'{d_old:,} of {len(old_len):,} differ', flush=True)

    with open(f_json) as f:
        summ = json.load(f)
    check(summ.get('rows') == len(idx) and summ.get('removed_rows') == removed,
          'builder record rows and removed rows agree')
    w_b = summ.get('steps_per_epoch', {}).get('16x288', {}).get('new_split')
    check(w_b == (-(-len(idx) // 16)) // 288, f'steps per epoch at 16 x 288 = {w_b}')

    ok = all(RESULTS)
    print('RESULT: ' + ('PASS' if ok else 'FAIL'), flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
