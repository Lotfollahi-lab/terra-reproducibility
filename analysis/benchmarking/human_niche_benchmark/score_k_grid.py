"""Niche identification at a common grid of cluster numbers (default k = 3, 5, 10, 15, 20) for all methods and datasets.

Instead of matching each method to the ground-truth niche number (scoring.py), every method is clustered at the same
cluster numbers, and NMI/ARI are averaged over the grid. Same steps as scoring.cluster_and_score otherwise: 15-NN
graph on the method's embedding (run_info emb_key), Leiden (igraph, 2 iterations, seed 0), global NMI/ARI.

Resolution search: scoring.scan_resolutions with the list of k values (one upward scan on the 0.01 grid until the
cluster count has been above max(k) for SCAN_PATIENCE consecutive steps; for every k without an exact hit, the first
crossing refined on a 0.001 grid, or resolutions down to 1e-6 if the lowest grid resolution overshoots k). Per k, the
lowest resolution giving exactly k clusters is selected (select()); if k is never reached, the run with the closest
cluster number (lowest resolution on ties) is used and flagged ``matched = False``.
Methods clustered with k-means in the main protocol (cell-type composition) use k-means at each k (seed 0).

Writes ``<FINAL_OUTPUT_FOLDER_PATH>/<method>/<dataset>_<method>_k_grid_scores.csv`` (one row per k) and
``..._k_grid_scan.csv`` (every Leiden run). Run in the reference (banksy) environment (score_k_grid.lsf):
    python score_k_grid.py --index 1          # 1-based index into pairs()
    python score_k_grid.py --method terra --dataset xhs49-1b_1p
    python score_k_grid.py --index 1 --reuse_scan   # start from the saved scan; run only what new k values need
    python score_k_grid.py --index 1 --datasets chr78-11b_1p xhl3001-22b_1p   # pairs of these datasets only
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

sys.path.append(str(Path(__file__).parent))
from bench_utils import ALL_DATASETS, FINAL_OUTPUT_FOLDER_PATH, METHODS, NOT_APPLICABLE  # noqa: E402
import scoring  # noqa: E402

DATASETS = ALL_DATASETS   # every registered dataset (bench_utils.DATASETS)
K_GRID = [3, 5, 10, 15, 20]
RESULTS = Path(FINAL_OUTPUT_FOLDER_PATH)


def pairs(datasets=None):
    """(method, dataset) pairs with a finished result, in METHODS x DATASETS order (optionally only `datasets`)."""
    return [(m, d) for m in METHODS for d in DATASETS if datasets is None or d in datasets
            if (m, d) not in NOT_APPLICABLE
            and (RESULTS / m / f'{d}_{m}_embedded_clustered.h5ad').exists()]


def select(scan, k_grid):
    """Per k: lowest resolution with exactly k clusters, else the closest cluster number (flagged)."""
    rows = []
    for k in k_grid:
        hit = scan[scan['n_niches'] == k]
        if len(hit):
            run = hit.loc[hit['leiden_resolution'].idxmin()]
        else:
            dist = (scan['n_niches'] - k).abs()
            run = scan[dist == dist.min()].sort_values('leiden_resolution').iloc[0]
        rows.append(dict(k=k, leiden_resolution=run['leiden_resolution'], n_niches=int(run['n_niches']),
                         n_clusters_all=run.get('n_clusters_all', np.nan),
                         min_cluster_cells=run.get('min_cluster_cells', np.nan),
                         NMI=run['NMI'], ARI=run['ARI'], matched=bool(run['n_niches'] == k), grid=run['grid']))
    return pd.DataFrame(rows)


def kmeans_grid(adata, emb_key, k_grid):
    from sklearn.cluster import KMeans
    X = np.asarray(adata.obsm[emb_key], dtype=np.float32)
    rows = []
    for k in k_grid:
        labels = KMeans(n_clusters=k, random_state=0).fit_predict(X)
        rows.append(dict(k=k, leiden_resolution=np.nan, n_niches=scoring.count_clusters(labels),
                         n_clusters_all=int(len(np.unique(labels))), min_cluster_cells=scoring.MIN_CLUSTER_CELLS,
                         **scoring.niche_metrics(adata.obs['niche_gt'], labels), matched=True, grid='kmeans'))
    return pd.DataFrame(rows)


def main(args):
    scoring.check_environment()
    if args.index is not None:
        todo = pairs(args.datasets)
        if args.index > len(todo):
            print(f'Index {args.index} > {len(todo)} pairs: nothing to do.')
            return
        method, dataset = todo[args.index - 1]
    else:
        method, dataset = args.method, args.dataset
    k_grid = args.k_grid or K_GRID
    prefix = f'{dataset}_{method}'
    scan_path = RESULTS / method / f'{prefix}_k_grid_scan.csv'
    scores_path = RESULTS / method / f'{prefix}_k_grid_scores.csv'
    run_info = json.load(open(RESULTS / method / f'{prefix}_run_info.json'))
    emb_key = run_info['emb_key']
    clustering = run_info.get('clustering', 'leiden')
    if args.reuse_scan and not current_rule(scan_path if clustering == 'leiden' else scores_path):
        print(f'{method} / {dataset}: saved results predate the {scoring.MIN_CLUSTER_CELLS}-cell cluster rule; '
              'full rescan', flush=True)
        args.reuse_scan = False
    if args.reuse_scan:
        if reuse(method, dataset, clustering, k_grid, run_info, scan_path, scores_path):
            return
    full = sc.read_h5ad(RESULTS / method / f'{prefix}_embedded_clustered.h5ad')
    adata = sc.AnnData(obs=full.obs[['niche_gt']].copy(), obsm={emb_key: np.asarray(full.obsm[emb_key])})
    del full
    print(f'{method} / {dataset}: {adata.n_obs} cells, {emb_key} {adata.obsm[emb_key].shape}, {clustering}', flush=True)

    if clustering == 'kmeans':
        if args.reuse_scan:
            old = pd.read_csv(scores_path)
            old = old[old['k'].isin(k_grid)].drop(columns=['method', 'dataset', 'n_target'])
            new = kmeans_grid(adata, emb_key, [k for k in k_grid if k not in set(old['k'])])
            selected = pd.concat([old, new]).sort_values('k').reset_index(drop=True)
        else:
            selected = kmeans_grid(adata, emb_key, k_grid)
    else:
        neighbors_key = f'{emb_key}_neighbors'
        sc.pp.neighbors(adata, n_neighbors=scoring.N_LATENT_NEIGHBORS, use_rep=emb_key, key_added=neighbors_key,
                        random_state=0)
        start = (pd.read_csv(scan_path).drop(columns=['method', 'dataset']).to_dict('records')
                 if args.reuse_scan else None)
        scan = scoring.scan_resolutions(adata, neighbors_key, k_grid, start=start)
        scan.insert(0, 'method', method)
        scan.insert(1, 'dataset', dataset)
        scan.to_csv(scan_path, index=False)
        selected = select(scan, k_grid)

    write_scores(selected, method, dataset, run_info, scores_path)


def current_rule(path):
    """True when a saved scan / scores table counts clusters with the current minimum cluster size."""
    if not path.exists():
        return False
    df = pd.read_csv(path)
    return 'min_cluster_cells' in df and (df['min_cluster_cells'] == scoring.MIN_CLUSTER_CELLS).all()


def write_scores(selected, method, dataset, run_info, scores_path):
    selected = selected.drop(columns=['method', 'dataset', 'n_target'], errors='ignore')
    selected.insert(0, 'method', method)
    selected.insert(1, 'dataset', dataset)
    selected['n_target'] = run_info.get('n_target_clusters')
    selected.to_csv(scores_path, index=False)
    print(selected.round(3).to_string(index=False))


def reuse(method, dataset, clustering, k_grid, run_info, scan_path, scores_path):
    """--reuse_scan: select k from the saved Leiden scan (k-means: saved k values) when it already covers every
    k; True when done, False when the embedding is needed. A Leiden scan is extended with the refinement steps for
    the new k values (needs the embedding: the caller then runs the full path with the saved scan as start)."""
    if clustering == 'kmeans':
        old = pd.read_csv(scores_path)
        if set(k_grid) <= set(old['k']):
            write_scores(old[old['k'].isin(k_grid)].sort_values('k').reset_index(drop=True), method, dataset,
                         run_info, scores_path)
            return True
        return False
    scan = pd.read_csv(scan_path)
    if scan.loc[scan['grid'] == 'coarse', 'n_niches'].max() <= max(k_grid):
        raise ValueError(f'{scan_path}: the coarse scan does not reach k = {max(k_grid)}; rerun without --reuse_scan.')
    if all((scan['n_niches'] == k).any() for k in k_grid):
        write_scores(select(scan, k_grid), method, dataset, run_info, scores_path)
        return True
    return False


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Clustering at a common grid of cluster numbers.')
    parser.add_argument('--index', type=int, default=None, help='1-based index into pairs() (array jobs).')
    parser.add_argument('--method')
    parser.add_argument('--dataset')
    parser.add_argument('--reuse_scan', action='store_true',
                        help='Start from the saved scan / k-means scores; run only what new k values need.')
    parser.add_argument('--k_grid', type=int, nargs='+', default=None, help=f'Cluster numbers (default {K_GRID}).')
    parser.add_argument('--datasets', nargs='+', default=None,
                        help='With --index: index into the pairs of these datasets only.')
    args = parser.parse_args()
    if args.index is None and not (args.method and args.dataset):
        parser.error('use --index or --method and --dataset')
    main(args)
