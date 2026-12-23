#!/usr/bin/env python
"""
Independent check of the leak-free split written by make_noleak_split.py.

It does not reuse the builder's section map. It reads the cell ids of the
selected rows directly (Arrow take, in slices) and counts the rows of every
section in the whole corpus in a separate sequential pass. Then it checks:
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
    at the same rows;
  - the row counts and steps per epoch equal the builder's record.
Prints PASS/FAIL lines and 'RESULT: PASS' or 'RESULT: FAIL' (exit 1).
"""
import argparse
import json
import os
import pickle
import sys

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


def batch_codes_at(ds, rows, batch_ids_of, names, step=2_000_000):
    """Section codes (indices into the sorted array names) of the cell ids at
    rows (any order), by Arrow take in slices."""
    import pyarrow as pa
    col = ds.data.column('cell_id')
    out = np.empty(len(rows), dtype=np.int32)
    for i in range(0, len(rows), step):
        taken = col.take(pa.array(rows[i:i + step], type=pa.int64()))
        b = batch_ids_of(np.asarray(taken.to_numpy(zero_copy_only=False),
                                    dtype='U'))
        c = np.searchsorted(names, b)
        if (c >= len(names)).any() or not np.array_equal(names[c], b):
            raise ValueError('A cell id has a batch id outside the corpus pass.')
        out[i:i + len(b)] = c
    return out


def rows_per_section(ds, batch_ids_of):
    from collections import Counter
    c = Counter()
    for chunk in ds.data.column('cell_id').chunks:
        if len(chunk):
            b = batch_ids_of(np.asarray(chunk.to_numpy(zero_copy_only=False),
                                        dtype='U'))
            u, n = np.unique(b, return_counts=True)
            c.update(dict(zip(u.tolist(), n.tolist())))
    return c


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

    full = rows_per_section(ds, _batch_ids_from_cell_ids)
    names = np.asarray(sorted(full), dtype='U')
    check(sum(full.values()) == n_rows, f'section pass covers the corpus ({len(names)} sections)')
    excl_codes = np.asarray([int(np.searchsorted(names, s)) for s in sorted(exclude)])
    check(all(c < len(names) and names[c] == s for c, s in zip(excl_codes, sorted(exclude))),
          'every excluded section is in the corpus')

    old = {s: load_list(f) for s, f in f_old.items()}
    held_codes = np.unique(np.concatenate([
        batch_codes_at(ds, old[s], _batch_ids_from_cell_ids, names)
        for s in ('validation', 'test')]))
    old_codes = batch_codes_at(ds, old['train'], _batch_ids_from_cell_ids, names)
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

    sel_codes = batch_codes_at(ds, idx, _batch_ids_from_cell_ids, names)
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
    check(len(lengths) == len(idx), f'lengths list has one entry per row ({len(lengths):,})')
    pos = np.searchsorted(old['train'], idx)
    check(np.array_equal(old['train'][pos], idx) and np.array_equal(old_len[pos], lengths),
          'lengths = October lengths at the same rows')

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
