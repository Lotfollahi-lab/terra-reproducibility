#!/usr/bin/env python
"""
Row-order noise of the k-means scores of test_model_checkpoint.py, from the
cached embeddings of run folders (adata_<epoch>_<dataset>.h5ad).

The evaluation's k-means (eval_utils.kmeans_clusters: k = the labels
present, n_init 10, random_state 0, 2 threads) depends on the row order
(k-means++ draws rows, sums run in row order), and two corpora can hold the
same cells in other orders. For each dataset this re-clusters the embedding
the evaluation clusters (CLUSTERED: the neighbourhood embedding for niches,
the cell embedding for cell types) with the same k-means in several row
orders - as stored ('stored': the evaluation's own order, so its NMI / ARI
are those of its metrics file), sorted by cell id ('cell_id', the same in
every folder) and N seeded random permutations ('perm<seed>') - and reports
NMI and ARI per order, their mean and sd over the permutations, and the
number of cells.

Given two folders (e.g. TERRA-96M re-scored on the 2025 corpus and on the
re-tokenized one), it also reports per dataset the cell ids in both and in
one only, and both folders' scores on the shared cells in the same orders
(cell-id order and the same permutations), which differ only through the
embeddings (and the labels, whose differences are counted). For folders of
the same checkpoint, the agreement of the cell and of the neighbourhood
embedding on the shared cells (row-wise cosine quantiles, identical or
not) shows whether the model's inputs changed: the cell embedding sees only
the cell's own genes (cell-only context), the neighbourhood embedding also
the neighbours' genes and coordinates.

The h5ad files are only read (h5py). Written next to them, or into
--output_folder_path (prefixed with the folder name):
  <folder>/<epoch>_<dataset>_<emb>_emb_kmeans_row_orders.json and .csv
  <folder A>/<epoch>_<dataset>_<emb>_emb_kmeans_shared_<name of B>.json, .csv
CPU only; farm22: kmeans_row_order.lsf (one dataset per array job).
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_utils  # noqa: E402

# test_model_checkpoint.py's clustering per dataset: (embedding, labels)
CLUSTERED = {
    'xhs49-1b_1p': ('neighborhood', 'niche_name'),
    'xhs1000-39b_1p': ('neighborhood', 'niche_type'),
    'xhk1007-41b_1p': ('cell', 'level_1_cell_type'),
    'xhb1002-75b_3p': ('cell', 'leiden_log1pnorm_res-1'),
    'chl59-8b_1p': ('neighborhood', 'niche'),
    'chr78-11b_1p': ('neighborhood', 'broad_anatomy'),
}
FORMAT = 'terra_kmeans_row_orders_v1'
DEFAULT_ARTIFACTS = '/nfs/team361/sb75/terra-reproducibility/artifacts'
EMBEDDINGS = ('cell', 'neighborhood')   # compared between two folders
CHUNK = 50000                           # rows per step of the comparison


def _layer(folder):
    """meta.enc_depth of the folder's params.yaml (the evaluated layer)."""
    params = Path(folder) / 'params.yaml'
    if not params.is_file():
        return None
    import yaml
    return (yaml.safe_load(params.read_text()).get('meta') or {}).get(
        'enc_depth')


def _obsm_key(f, emb, layer, path):
    keys = [k for k in f['obsm'] if re.fullmatch(rf'{emb}_emb_layer_\d+', k)]
    key = f'{emb}_emb_layer_{layer}' if layer is not None else (
        keys[0] if len(keys) == 1 else None)
    if key not in keys:
        raise ValueError(f"'{path}' has no obsm {key or emb + '_emb_layer_*'}"
                         f' (has {keys}).')
    return key


def _read_elem():
    try:
        from anndata.io import read_elem
    except ImportError:  # anndata < 0.11
        from anndata.experimental import read_elem
    return read_elem


def read_cached(folder, epoch, dataset):
    """Cell ids, labels and the evaluated embedding of a cached h5ad (read
    only), and the embedding's obsm key."""
    import h5py
    read_elem = _read_elem()
    emb, obs_col = CLUSTERED[dataset]
    path = Path(folder) / f'adata_{epoch}_{dataset}.h5ad'
    with h5py.File(path, 'r') as f:
        key = _obsm_key(f, emb, _layer(folder), path)
        obs = read_elem(f['obs'])
        X = np.asarray(read_elem(f['obsm'][key]))
    return np.asarray(obs.index, dtype=str), obs[obs_col], X, key


def read_embedding(folder, epoch, dataset, emb):
    """The <emb>_emb_layer_<enc_depth> matrix of a cached h5ad in its stored
    row order (read only), or None if the file has no such embedding."""
    import h5py
    path = Path(folder) / f'adata_{epoch}_{dataset}.h5ad'
    with h5py.File(path, 'r') as f:
        try:
            key = _obsm_key(f, emb, _layer(folder), path)
        except ValueError:
            return None
        return np.asarray(_read_elem()(f['obsm'][key]))


def embedding_agreement(a, b):
    """Row-wise agreement of two embeddings of the same cells (rows in the
    same order): identical or not, the largest absolute difference and the
    quantiles of the cosine similarity of each cell's two vectors."""
    if a.shape != b.shape:
        return {'n_cells': len(a), 'shapes': [list(a.shape), list(b.shape)]}
    cos, identical, largest = [], True, 0.0
    for start in range(0, len(a), CHUNK):
        x = np.asarray(a[start:start + CHUNK], dtype=np.float64)
        y = np.asarray(b[start:start + CHUNK], dtype=np.float64)
        identical = identical and bool(np.array_equal(a[start:start + CHUNK],
                                                      b[start:start + CHUNK]))
        if len(x):
            largest = max(largest, float(np.max(np.abs(x - y))))
        norms = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
        cos.append(np.einsum('ij,ij->i', x, y) / np.where(norms > 0, norms,
                                                          np.inf))
    cos = np.concatenate(cos) if cos else np.zeros(0)
    q = (np.quantile(cos, [0.0, 0.01, 0.1, 0.5]).tolist() if len(cos)
         else [None] * 4)
    return {'n_cells': len(a), 'identical': identical,
            'max_abs_difference': largest if len(cos) else None,
            'cosine_min': q[0], 'cosine_p01': q[1], 'cosine_p10': q[2],
            'cosine_median': q[3],
            'share_cosine_above_0.9999': (float(np.mean(cos > 0.9999))
                                          if len(cos) else None)}


def score(labels, X, rows, dataset, key, args):
    """The evaluation's k-means of X[rows]; NMI and ARI against labels."""
    import anndata as ad
    from sklearn.metrics.cluster import (adjusted_rand_score,
                                         normalized_mutual_info_score)
    emb, obs_col = CLUSTERED[dataset]
    obs = pd.DataFrame({obs_col: labels.iloc[rows].to_numpy()},
                       index=[str(i) for i in range(len(rows))])
    adata = ad.AnnData(obs=obs, obsm={key: X[rows]})
    cluster_key, record = eval_utils.kmeans_clusters(
        adata, emb, key, obs_col, n_init=args.kmeans_n_init,
        random_state=args.kmeans_random_state, n_threads=args.kmeans_threads)
    truth, predicted = adata.obs[obs_col], adata.obs[cluster_key]
    return {'n_cells': len(rows), 'k': record['k'],
            'nmi': float(normalized_mutual_info_score(
                truth, predicted, average_method='arithmetic')),
            'ari': float(adjusted_rand_score(truth, predicted)),
            'inertia': record['inertia'], 'n_iter': record['n_iter']}


def orders(cell_ids, rows, args):
    """The row orders of `rows` (positions in the stored file): stored,
    sorted by cell id, and the seeded permutations of the cell-id order."""
    by_id = rows[np.argsort(cell_ids[rows], kind='stable')]
    out = {'stored': np.sort(rows), 'cell_id': by_id}
    for seed in range(args.seed, args.seed + args.permutations):
        out[f'perm{seed}'] = by_id[np.random.default_rng(seed).permutation(
            len(by_id))]
    return out


def summarize(rows):
    perms = [r for r in rows if r['order'].startswith('perm')]
    out = {}
    for metric in ('nmi', 'ari'):
        values = np.array([r[metric] for r in perms])
        out[metric] = {'mean': float(values.mean()) if len(values) else None,
                       'sd': float(values.std(ddof=1)) if len(values) > 1
                       else None,
                       'min': float(values.min()) if len(values) else None,
                       'max': float(values.max()) if len(values) else None}
    return out


def write(path, record, rows):
    table = pd.DataFrame(rows)
    print(table.drop(columns=['inertia', 'n_iter']).to_string(index=False))
    eval_utils.write_json(f'{path}.json', dict(record, rows=rows))
    table.to_csv(f'{path}.csv', index=False)
    print(f'Wrote {path}.json and .csv')


def run(args):
    artifacts = Path(args.artifacts_folder_path) / args.cohort_name
    folders = [Path(os.path.abspath(f if os.sep in f else artifacts / f))
               for f in args.folders]
    if len({f.name for f in folders}) != len(folders):
        raise SystemExit('ERROR: give two folders with different names.')
    settings = {k: getattr(args, k) for k in (
        'epoch', 'permutations', 'seed', 'kmeans_n_init',
        'kmeans_random_state', 'kmeans_threads')}
    for dataset in args.datasets or list(CLUSTERED):
        if not all((f / f'adata_{args.epoch}_{dataset}.h5ad').is_file()
                   for f in folders):
            if args.datasets:
                raise SystemExit(f'ERROR: no adata_{args.epoch}_{dataset}.h5ad'
                                 f' in every folder of {folders}.')
            print(f'{dataset}: skipped (not cached in every folder)')
            continue
        data = [read_cached(f, args.epoch, dataset) for f in folders]
        emb, obs_col = CLUSTERED[dataset]
        name = f'{args.epoch}_{dataset}_{emb}_emb_kmeans'
        base = {'format': FORMAT, 'dataset': dataset, 'embedding': emb,
                'obs_col': obs_col, **settings}
        for folder, (ids, labels, X, key) in zip(folders, data):
            print(f'{folder.name} {dataset}: {len(ids):,} cells, {key}')
            rows = [dict(order=o, **score(labels, X, r, dataset, key, args))
                    for o, r in orders(ids, np.arange(len(ids)), args).items()]
            out = (Path(args.output_folder_path) / f'{folder.name}_{name}'
                   if args.output_folder_path else folder / name)
            write(f'{out}_row_orders', dict(base, folder=str(folder),
                                            use_rep=key,
                                            summary=summarize(rows)), rows)
        if len(folders) != 2:
            continue
        (ids_a, labels_a), (ids_b, labels_b) = (d[:2] for d in data)
        if not (pd.Index(ids_a).is_unique and pd.Index(ids_b).is_unique):
            raise SystemExit(f'ERROR: {dataset}: a cached file repeats cell '
                             'ids; the shared cells are not defined.')
        shared = np.intersect1d(ids_a, ids_b)
        pos_a = pd.Index(ids_a).get_indexer(shared)
        pos_b = pd.Index(ids_b).get_indexer(shared)
        overlap = {
            'n_cells': [len(ids_a), len(ids_b)], 'n_shared': len(shared),
            'n_only': [len(ids_a) - len(shared), len(ids_b) - len(shared)],
            'n_shared_labels_differ': int(np.sum(
                labels_a.iloc[pos_a].astype(str).to_numpy()
                != labels_b.iloc[pos_b].astype(str).to_numpy())),
            'shared_in_the_same_stored_order': bool(np.array_equal(
                shared[np.argsort(pos_a)], shared[np.argsort(pos_b)]))}
        print(f'{dataset}: {overlap}')
        if not len(shared):
            raise SystemExit(f'ERROR: {dataset}: the two folders share no '
                             f'cell id (e.g. {ids_a[:1]} and {ids_b[:1]}).')
        # Both embeddings of the shared cells, in the same (cell-id) order
        agreement = {}
        for e in EMBEDDINGS:
            pair = [d[2] if CLUSTERED[dataset][0] == e
                    else read_embedding(f, args.epoch, dataset, e)
                    for f, d in zip(folders, data)]
            agreement[e] = (None if any(x is None for x in pair) else
                            embedding_agreement(pair[0][pos_a],
                                                pair[1][pos_b]))
            del pair
        for e, values in agreement.items():
            print(f'{dataset}: {e} embeddings of the shared cells: '
                  f'{values or "not in both files"}')
        rows = []
        for folder, (ids, labels, X, key), pos in ((folders[0], data[0], pos_a),
                                                   (folders[1], data[1], pos_b)):
            rows += [dict(folder=folder.name, order=o,
                          **score(labels, X, r, dataset, key, args))
                     for o, r in orders(ids, pos, args).items()]
        summary = {f.name: summarize([r for r in rows if r['folder'] == f.name])
                   for f in folders}
        # B - A per order (the same cells in the same order but 'stored')
        a, b = (f.name for f in folders)
        by = {(r['folder'], r['order']): r for r in rows}
        delta = [{'order': o, 'nmi': by[b, o]['nmi'] - by[a, o]['nmi'],
                  'ari': by[b, o]['ari'] - by[a, o]['ari']}
                 for f, o in by if f == a]
        summary['difference'] = summarize(delta)
        summary['difference_rows'] = delta
        out = (Path(args.output_folder_path) / f'{folders[0].name}_{name}'
               if args.output_folder_path else folders[0] / name)
        write(f'{out}_shared_{folders[1].name}',
              dict(base, folders=[str(f) for f in folders], overlap=overlap,
                   embeddings=agreement, summary=summary), rows)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--folders', nargs='+', required=True,
                   help='One or two run folders: paths, or names under '
                        '<artifacts>/<cohort>.')
    p.add_argument('--epoch', default='ep2',
                   help='Epoch tag of the cached files (adata_<epoch>_<dataset>'
                        '.h5ad; default %(default)s).')
    p.add_argument('--datasets', nargs='*', choices=list(CLUSTERED),
                   help='Default: every dataset cached in every folder.')
    p.add_argument('--permutations', type=int, default=5)
    p.add_argument('--seed', type=int, default=0,
                   help='Seed of the first permutation (then seed + 1, ...).')
    p.add_argument('--kmeans_n_init', type=int, default=eval_utils.KMEANS_N_INIT)
    p.add_argument('--kmeans_random_state', type=int,
                   default=eval_utils.KMEANS_RANDOM_STATE)
    p.add_argument('--kmeans_threads', type=int,
                   default=eval_utils.KMEANS_THREADS)
    p.add_argument('--artifacts_folder_path', default=DEFAULT_ARTIFACTS)
    p.add_argument('--cohort_name', default='hst_corpus_110m')
    p.add_argument('--output_folder_path', default=None,
                   help='Write here instead of next to the h5ad files.')
    args = p.parse_args(argv)
    if len(args.folders) > 2:
        p.error('give one or two folders.')
    if args.permutations < 0 or args.kmeans_threads < 1:
        p.error('--permutations must be >= 0 and --kmeans_threads >= 1.')
    return args


if __name__ == '__main__':
    run(parse_args())
