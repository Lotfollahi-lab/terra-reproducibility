#!/usr/bin/env python
"""
Read-only check of a tokenized cell-graph corpus: is each neighbour
segment's relative coordinate the offset of the cell whose genes the segment
holds?

Tokenizers before TERRA 272c455 (2025-09-08) appended the neighbour offsets
in ascending cell-index order (the CSR order of spatial_connectivities) while
the gene segments are in distance order, so a neighbour's genes carry, by
chance, its own offset in about 1 of 10 segments. With cell_pos_enc coord the
offset is the only per-neighbour signal of the model. ecddc34 (2025-10-08,
fixed in 11dcce4) put the genes one segment behind their coordinates and left
the last segment empty. The check reads the padded corpora of 2025 (11
segments of model_input_size / 11 = 256 gene entries per row; 1 or 256
coordinates per segment) and compact corpora (segment_lengths; the first 256
stored genes of the first 11 segments, as the 10 x 256 reader takes them).
Nothing is written.

For each --corpus it prints
  1. provenance: the state.json fingerprint and data files (data-*-of-N.arrow)
     and those on disk, their mtimes, the rows and the columns. Builds of
     .../hst_corpus_110m/hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_10.dataset
     known from the job logs:
       filter job 8629, 2025-10-22 (rewritten once more on 22/23 Oct 2025
         without a log; the build the released TERRA-96M was trained on):
         10218 data files when saved, 112,578,039 rows
       concatenation 26419, 2025-11-21: 10253 data files, 112,993,276 rows
       concatenations 30266 / 30774, 2025-11-26 / 27 (parts re-tokenized on
         2025-11-25): 10208 data files, 112,578,039 rows
  2. tests that need no silver data, on the rows whose cell_id starts with
     --prefix (one section, e.g. 49_batch0_ of xhs49):
       a. the index cell's coordinate is (0, 0);
       b. the radii of the 10 stored neighbour coordinates do not decrease:
          ~0 % of the rows for index order, ~100 % for distance order (272c455
          and later, or the Sept 2025 radius sort);
       c. each neighbour gene segment is identified as the one cell of the
          section whose own segment holds the same genes, and for mutual
          neighbours i <-> k the offset stored with k's genes in row i must be
          exactly minus the offset stored with i's genes in row k (float
          subtraction is antisymmetric): ~100 % when the pairing is right,
          ~1 % for index order (both offsets of a pair must be right by
          chance, about 1 in 10 each); shifted coordinate indices (-1, +1)
          are tried too (ecddc34).
  3. with --silver_dir (the section's silver h5ad files, obs cell_id and
     obsm spatial): the 10 nearest neighbours recomputed (ties by cell
     index), the stored coordinates compared with their float32 offsets in
     ascending cell-index order and in distance order, and the gene segments
     with the distance order.
Then a VERDICT: INDEX ORDER, ALIGNED, SHIFTED BY ONE SEGMENT or UNCLEAR.

Farm (CPU, read only): check_coord_pairing.lsf, e.g.
  CORPORA="<dataset dir> [<dataset dir> ...]" PREFIX=49_batch0_ bsub < check_coord_pairing.lsf
A corpus can also be given as SHARDS:'<dir>/data-*-of-10218.arrow' (quoted),
arrow files read directly in name order (data files of an older build left
in a folder that a later save_to_disk reused).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np

SEGMENTS = 11       # the index cell and 10 neighbours, as the 10 x 256 read
GENES = 256         # genes per segment read


def provenance(path):
    out = {}
    state = os.path.join(path, 'state.json')
    if os.path.exists(state):
        with open(state) as f:
            st = json.load(f)
        files = [d['filename'] for d in st.get('_data_files', [])]
        out['fingerprint'] = st.get('_fingerprint')
        out['state_n_files'] = len(files)
        out['state_of_N'] = sorted({f.split('-of-')[-1] for f in files
                                    if '-of-' in f})
        out['state_mtime'] = time.strftime(
            '%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(state)))
    pats, mts = {}, []
    for a in glob.iglob(os.path.join(path, '*.arrow')):
        p = os.path.basename(a).split('-of-')[-1] if '-of-' in a else 'other'
        pats[p] = pats.get(p, 0) + 1
        if len(mts) < 50000:
            mts.append(os.path.getmtime(a))
    out['arrow_files_on_disk_by_of_N'] = pats
    if mts:
        out['arrow_mtime_range'] = [
            time.strftime('%Y-%m-%d %H:%M', time.localtime(x))
            for x in (min(mts), max(mts))]
    return out


def select_rows(ds, prefix):
    """Positions of the rows whose cell_id starts with prefix."""
    import pyarrow.compute as pc
    idx, off = [], 0
    for chunk in ds.data.column('cell_id').chunks:
        hits = np.nonzero(pc.starts_with(chunk, prefix).to_numpy(
            zero_copy_only=False))[0]
        idx.extend((hits + off).tolist())
        off += len(chunk)
    return idx


def decode(ds, idx, compact):
    """Cell ids, segment keys [n, 11] (a hash of the first 256 non-zero
    tokens; 0 = empty) and coordinates [n, 11, 2] float32 of the rows."""
    cols = ['cell_id', 'gene_tokens', 'rel_x_coord', 'rel_y_coord'] + (
        ['segment_lengths', 'model_input_size'] if compact else [])
    # keep_in_memory: no indices cache file in the corpus folder
    sub = ds.select(idx, keep_in_memory=True).select_columns(
        cols).with_format('numpy')
    n = len(idx)
    cids = []
    keys = np.zeros((n, SEGMENTS), dtype=np.int64)
    xy = np.full((n, SEGMENTS, 2), np.nan, dtype=np.float32)
    r = 0
    for batch in sub.iter(batch_size=2048):
        for j in range(len(batch['cell_id'])):
            g = np.asarray(batch['gene_tokens'][j], dtype=np.int64)
            x = np.asarray(batch['rel_x_coord'][j], dtype=np.float64)
            y = np.asarray(batch['rel_y_coord'][j], dtype=np.float64)
            if compact:
                lens = np.asarray(batch['segment_lengths'][j], dtype=np.int64)
                starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
                segs = [g[starts[s]:starts[s] + min(lens[s], GENES)]
                        for s in range(min(SEGMENTS, len(lens)))]
                x, y = x[:SEGMENTS], y[:SEGMENTS]
            else:
                # segments of model_input_size / 11 entries (256 for 2816)
                if len(x) == len(g):
                    # one coordinate per token (the 2025 parts, and the 90m
                    # corpus before fix_dataset)
                    seg_len = len(g) // SEGMENTS
                    x, y = x[::seg_len], y[::seg_len]
                else:
                    seg_len = len(g) // len(x)
                segs = [g[s * seg_len:(s + 1) * seg_len][:GENES]
                        for s in range(SEGMENTS)]
            for s, seg in enumerate(segs):
                t = seg[seg != 0]
                keys[r, s] = hash(t.tobytes()) if len(t) else 0
            xy[r, :len(x[:SEGMENTS]), 0] = x[:SEGMENTS]
            xy[r, :len(y[:SEGMENTS]), 1] = y[:SEGMENTS]
            cids.append(str(batch['cell_id'][j]))
            r += 1
    return cids, keys, xy


def silverfree(cids, keys, xy):
    n = len(cids)
    own = {}
    for i in range(n):
        if keys[i, 0]:
            own.setdefault(int(keys[i, 0]), []).append(i)
    # row of the cell whose genes segment s + 1 holds (-1 none, -2 ambiguous)
    nb = np.full((n, SEGMENTS - 1), -1, dtype=np.int64)
    for i in range(n):
        for s in range(SEGMENTS - 1):
            k = int(keys[i, s + 1])
            if k:
                c = own.get(k, [])
                nb[i, s] = c[0] if len(c) == 1 else -2
    res = {'rows': n}
    res['index_cell_zero'] = int(np.sum((xy[:, 0, 0] == 0)
                                        & (xy[:, 0, 1] == 0)))
    r2 = (xy[:, 1:, 0].astype(np.float64) ** 2
          + xy[:, 1:, 1].astype(np.float64) ** 2)
    res['radius_monotone_rows'] = int(np.sum(np.all(
        np.diff(r2, axis=1) >= -1e-9, axis=1)))
    res['neighbour_segments'] = int(np.sum(keys[:, 1:] != 0))
    res['neighbour_segments_identified'] = int(np.sum(nb >= 0))
    res['rows_with_empty_neighbour_segment'] = int(np.sum(np.any(
        keys[:, 1:] == 0, axis=1)))
    res['rows_last_segment_empty'] = int(np.sum(keys[:, SEGMENTS - 1] == 0))
    for shift in (-1, 0, 1):
        ok = m = 0
        for i in range(n):
            for s in range(SEGMENTS - 1):
                k = nb[i, s]
                if k < 0:
                    continue
                back = np.nonzero(nb[k] == i)[0]
                if len(back) == 0:
                    continue
                t = int(back[0])
                si, tk = s + 1 + shift, t + 1 + shift
                if not (1 <= si < SEGMENTS and 1 <= tk < SEGMENTS):
                    continue
                m += 1
                ok += bool(np.all(xy[i, si] == -xy[k, tk]))
        res[f'mutual_pairs_antisymmetric_shift{shift:+d}'] = [ok, m]
    return res, nb


def silver_check(cids, xy, nb, silver_dir, max_rows):
    import anndata as ad
    from sklearn.neighbors import NearestNeighbors
    row_of = {c: i for i, c in enumerate(cids)}
    res = dict(rows_checked=0, coords_ascending_index_order=0,
               coords_distance_order=0, coords_neither=0,
               gene_segments_in_distance_order=0, rows_with_d10_equal_d11=0,
               silver_files=[])
    for f in sorted(glob.glob(os.path.join(silver_dir, '**', '*.h5ad'),
                              recursive=True)):
        a = ad.read_h5ad(f, backed='r')
        if 'cell_id' not in a.obs:
            continue
        sc = np.asarray(a.obs['cell_id']).astype(str)
        rows = [row_of.get(c, -1) for c in sc]
        hit = np.nonzero(np.asarray(rows) >= 0)[0]
        if len(hit) == 0:
            continue
        res['silver_files'].append(os.path.basename(f))
        pos = np.asarray(a.obsm['spatial'])
        hit = hit[:max_rows]
        nn = NearestNeighbors(n_neighbors=min(12, len(pos))).fit(pos)
        dist, nbr = nn.kneighbors(pos[hit])
        for di, ni, i in zip(dist, nbr, hit):
            keep = ni != i
            d, k = di[keep], ni[keep]
            o = np.lexsort((k, d))
            d, k = d[o], k[o]
            res['rows_with_d10_equal_d11'] += int(len(d) > 10 and d[9] == d[10])
            k10 = k[:SEGMENTS - 1]
            off = (pos[k10] - pos[i]).astype(np.float32)
            r = rows[i]
            st = xy[r, 1:SEGMENTS]
            is_idx = bool(np.array_equal(st, off[np.argsort(k10, kind='stable')]))
            is_dst = bool(np.array_equal(st, off))
            res['rows_checked'] += 1
            res['coords_ascending_index_order'] += is_idx
            res['coords_distance_order'] += is_dst
            res['coords_neither'] += not (is_idx or is_dst)
            truth = [row_of.get(sc[x], -9) for x in k10]
            res['gene_segments_in_distance_order'] += bool(
                np.array_equal(nb[r], truth))
    return res


def load(path):
    """A dataset folder (load_from_disk), or 'SHARDS:<glob>': arrow files
    read directly in name order."""
    if path.startswith('SHARDS:'):
        from datasets import Dataset, concatenate_datasets
        files = sorted(glob.glob(path[len('SHARDS:'):]))
        print(f'reading {len(files)} shard files directly', flush=True)
        return concatenate_datasets([Dataset.from_file(f) for f in files])
    from datasets import load_from_disk
    return load_from_disk(path)


def verdict(res):
    n = res['rows']
    mono = res['radius_monotone_rows'] / n
    ok, m = res['mutual_pairs_antisymmetric_shift+0']
    p0 = ok / max(m, 1)
    okm, mm = res['mutual_pairs_antisymmetric_shift-1']
    okp, mp = res['mutual_pairs_antisymmetric_shift+1']
    if mono < 0.05 and p0 < 0.3:
        v = ('INDEX ORDER: neighbour coordinates are not paired with their '
             'gene segments (2025 tokenizer, no fix)')
    elif mono > 0.95 and p0 > 0.9:
        v = ('ALIGNED: coordinates in distance order and paired with their '
             'gene segments')
    elif mono > 0.95 and max(okm / max(mm, 1), okp / max(mp, 1)) > 0.9:
        v = 'SHIFTED BY ONE SEGMENT (ecddc34-era rows)'
    else:
        v = 'UNCLEAR: inspect the numbers'
    return (f'VERDICT: {v}  [radius-monotone rows {mono:.3f}; antisymmetric '
            f'mutual pairs {p0:.3f}]')


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--corpus', action='append', required=True,
                   help="A dataset folder, or SHARDS:'<dir>/data-*-of-10218"
                        ".arrow' (quote the glob); repeat for several.")
    p.add_argument('--prefix', default='49_batch0_',
                   help='cell_id prefix of the rows checked (one section).')
    p.add_argument('--max_rows', type=int, default=300000,
                   help='At most this many rows of the section are read.')
    p.add_argument('--silver_dir', default=None,
                   help="The section's silver folder (h5ad files with obs "
                        'cell_id and obsm spatial), for test 3.')
    args = p.parse_args(argv)
    for path in args.corpus:
        print(f'=== {path}', flush=True)
        if not path.startswith('SHARDS:'):
            print('provenance:', json.dumps(provenance(path)), flush=True)
        ds = load(path)
        compact = 'segment_lengths' in ds.column_names
        print(f'rows {ds.num_rows}; columns {ds.column_names}; compact '
              f'{compact}', flush=True)
        t0 = time.time()
        idx = select_rows(ds, args.prefix)[:args.max_rows]
        print(f'rows with cell_id prefix {args.prefix!r}: {len(idx)} '
              f'({time.time() - t0:.0f} s)', flush=True)
        if not idx:
            print('VERDICT: NO ROWS of that prefix', flush=True)
            continue
        cids, keys, xy = decode(ds, idx, compact)
        res, nb = silverfree(cids, keys, xy)
        print('silver-free:', json.dumps(res), flush=True)
        if args.silver_dir:
            print('silver:', json.dumps(silver_check(
                cids, xy, nb, args.silver_dir, args.max_rows)), flush=True)
        print(verdict(res), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
