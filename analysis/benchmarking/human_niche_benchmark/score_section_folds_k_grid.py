"""Niche identification at a common grid of cluster numbers (score_k_grid.py) on held-out sections (section k-fold).

The sections of a dataset are split into N_FOLDS folds (fewer if the dataset has fewer sections; each section is
held out once). Per fold:

- Fitted methods are refitted on the training sections and applied to the held-out sections, as in
  score_section_folds.py:
  - ``neigh_expr_pca``: PCA (20 dims) fitted on the training sections, held-out sections projected;
  - ``banksy``: per-feature z-scoring and PCA (20 dims) fitted on the training sections; then, as in the main
    benchmark (run_banksy.py), Harmony on the section when the held-out fold has more than one section. Harmony is
    applied to the cells that are clustered, like the main pipeline; it uses no labels.
- Methods without parameters fitted on the benchmark data (pretrained models, cell-type composition) keep their
  main-benchmark embedding, restricted to the held-out sections.
- The held-out sections of a fold are clustered together at k = 3, 5, 10, 15, 20 with the rules of score_k_grid.py
  (Leiden: lowest resolution giving exactly k clusters, closest cluster number if k is not reached; k-means for
  methods clustered with k-means) and scored against the ground-truth niches.

Folds: sections are assigned largest first (by cell number) to the fold with the fewest cells, so folds have
similar sizes; the assignment is deterministic and saved in the run info. Datasets with a single section (melanoma,
lymph node) cannot be split. CellCharter and NicheCompass (models trained with the section as covariate) are not
included.

Writes ``<FINAL_OUTPUT_FOLDER_PATH>/section_folds_k_grid/<method>/<dataset>_<method>_section_folds_k_grid.csv`` (one
row per fold and k) and ``..._run_info.json``. Run in the reference (banksy) environment
(score_section_folds_k_grid.lsf):
    python score_section_folds_k_grid.py --index 1          # 1-based index into pairs()
    python score_section_folds_k_grid.py --method banksy --dataset chl59-8b_1p
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent))
from bench_utils import FINAL_OUTPUT_FOLDER_PATH, METHODS, MULTI_SECTION_DATASETS, NOT_APPLICABLE, SECTION_KEY  # noqa: E402
import scoring  # noqa: E402
import score_k_grid as K  # noqa: E402
import score_section_folds as SF  # noqa: E402

DATASETS = MULTI_SECTION_DATASETS   # every registered dataset with > 1 section
N_FOLDS = 4
RESULTS = Path(FINAL_OUTPUT_FOLDER_PATH)
OUT = RESULTS / 'section_folds_k_grid'


def pairs(datasets=None):
    """(method, dataset) pairs in METHODS x DATASETS order: refitted methods, or methods with a main result."""
    return [(m, d) for m in METHODS for d in DATASETS if datasets is None or d in datasets
            if m not in SF.EXCLUDED and (m, d) not in NOT_APPLICABLE
            and (m in SF.REFIT or (RESULTS / m / f'{d}_{m}_embedded_clustered.h5ad').exists())]


def section_folds(section_values, n_folds=N_FOLDS):
    """{section: fold (1-based)}: largest section first into the fold with the fewest cells (ties: lower fold)."""
    sizes = pd.Series(section_values).value_counts()
    sizes = sizes.sort_index().sort_values(ascending=False, kind='stable')
    n_folds = min(n_folds, len(sizes))
    load = np.zeros(n_folds, dtype=int)
    assignment = {}
    for section, n in sizes.items():
        fold = int(np.argmin(load))
        assignment[section] = fold + 1
        load[fold] += n
    return assignment


def harmony(emb, sections):
    import harmonypy
    obs = pd.DataFrame({SECTION_KEY: pd.Categorical(sections)})
    z = np.asarray(harmonypy.run_harmony(emb.astype('float64'), obs, SECTION_KEY, random_state=0).Z_corr)
    return (z.T if z.shape[0] != len(emb) else z).astype(np.float32)   # harmonypy<0.0.10 returns dims x cells


# ---------------------------------------------------------------------------
# Scoring of one held-out fold (fresh process, as score_section_folds.score_fold)
# ---------------------------------------------------------------------------
def score_fold(niche_gt, emb, emb_key, clustering, k_grid):
    with tempfile.TemporaryDirectory() as tmp:
        fold_in = Path(tmp) / 'fold.h5ad'
        adata = ad.AnnData(obs=pd.DataFrame({'niche_gt': pd.Categorical(np.asarray(niche_gt, dtype=str))}))
        adata.obsm[emb_key] = emb
        adata.uns['fold'] = dict(emb_key=emb_key, clustering=clustering, k_grid=list(k_grid))
        adata.write_h5ad(fold_in)
        subprocess.run([sys.executable, __file__, '--score_fold', str(fold_in)], check=True)
        return pd.read_csv(Path(tmp) / 'fold_scores.csv')


def score_fold_file(fold_in):
    """--score_fold: cluster the saved fold at every k and score it (score_k_grid rules)."""
    import scanpy as sc
    adata = ad.read_h5ad(fold_in)
    info = adata.uns.pop('fold')
    emb_key, clustering, k_grid = info['emb_key'], info['clustering'], [int(k) for k in info['k_grid']]
    if clustering == 'kmeans':
        selected = K.kmeans_grid(adata, emb_key, k_grid)
    else:
        neighbors_key = f'{emb_key}_neighbors'
        sc.pp.neighbors(adata, n_neighbors=scoring.N_LATENT_NEIGHBORS, use_rep=emb_key, key_added=neighbors_key,
                        random_state=0)
        selected = K.select(scoring.scan_resolutions(adata, neighbors_key, k_grid), k_grid)
    selected.to_csv(Path(fold_in).parent / 'fold_scores.csv', index=False)


def main(args):
    scoring.check_environment()
    if args.score_fold:
        score_fold_file(args.score_fold)
        return
    if args.index is not None:
        todo = pairs(args.datasets)
        if args.index > len(todo):
            print(f'Index {args.index} > {len(todo)} pairs: nothing to do.')
            return
        method, dataset = todo[args.index - 1]
    else:
        method, dataset = args.method, args.dataset
    k_grid = args.k_grid or K.K_GRID
    out_dir = OUT / method
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()

    if method in SF.REFIT:
        adata = SF.load_benchmark_dataset(dataset)
        # Contiguous sections (needed by the block-diagonal BANKSY graph)
        adata = adata[np.argsort(adata.obs[SECTION_KEY].cat.codes.values, kind='stable')].copy()
        obs = adata.obs
        if method == 'neigh_expr_pca':
            X = SF.neigh_expr_features(adata)
        else:
            blocks, scales = SF.banksy_features(adata)
        del adata
        emb_key, clustering = f'{method}_section_fold', 'leiden'
    else:
        obs, emb_all, emb_key, clustering = SF.load_main_embedding(method, dataset)

    section_values = obs[SECTION_KEY].astype(str).values
    assignment = section_folds(section_values, args.n_folds)
    n_folds = max(assignment.values())
    print(f'{method} / {dataset}: {len(obs)} cells, {len(assignment)} sections in {n_folds} folds, '
          f'{"refit per fold" if method in SF.REFIT else "main embedding"}, {clustering}', flush=True)
    fold_of_cell = np.array([assignment[s] for s in section_values])
    frames = []
    for fold in range(1, n_folds + 1):
        test, train = np.flatnonzero(fold_of_cell == fold), np.flatnonzero(fold_of_cell != fold)
        held_out = sorted(s for s, f in assignment.items() if f == fold)
        if method == 'neigh_expr_pca':
            emb = SF.pca_fold(X, train, test)
        elif method == 'banksy':
            emb = SF.banksy_fold(blocks, scales, train, test)
            if len(held_out) > 1:
                emb = harmony(emb, section_values[test])
        else:
            emb = emb_all[test]
        df = score_fold(obs['niche_gt'].values[test], emb, emb_key, clustering, k_grid)
        df.insert(0, 'method', method)
        df.insert(1, 'dataset', dataset)
        df.insert(2, 'fold', fold)
        df.insert(3, 'held_out_sections', ';'.join(held_out))
        df.insert(4, 'n_cells', len(test))
        frames.append(df)
        print(f'  fold {fold} ({len(held_out)} sections, {len(test)} cells): mean NMI {df["NMI"].mean():.3f}, '
              f'ARI {df["ARI"].mean():.3f}', flush=True)

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out_dir / f'{dataset}_{method}_section_folds_k_grid.csv', index=False)
    info = dict(method=method, dataset=dataset, folds=assignment, k_grid=list(k_grid), refit=method in SF.REFIT,
                harmony=method == 'banksy', clustering=clustering, emb_key=emb_key,
                n_pcs=SF.N_PCS if method in SF.REFIT else None, seconds=time.time() - start,
                scoring_environment=scoring.environment_versions())
    with open(out_dir / f'{dataset}_{method}_section_folds_k_grid_run_info.json', 'w') as f:
        json.dump(info, f, indent=2)
    print(f'Mean over {n_folds} folds and k = {k_grid}: NMI {df["NMI"].mean():.3f}, ARI {df["ARI"].mean():.3f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Common cluster numbers on held-out section folds.')
    parser.add_argument('--index', type=int, default=None, help='1-based index into pairs() (array jobs).')
    parser.add_argument('--method')
    parser.add_argument('--dataset', choices=DATASETS)
    parser.add_argument('--datasets', nargs='+', default=None,
                        help='With --index: index into the pairs of these datasets only.')
    parser.add_argument('--n_folds', type=int, default=N_FOLDS, help=f'Section folds (default {N_FOLDS}).')
    parser.add_argument('--k_grid', type=int, nargs='+', default=None, help=f'Cluster numbers (default {K.K_GRID}).')
    parser.add_argument('--score_fold', help=argparse.SUPPRESS)   # internal: one held-out fold
    args = parser.parse_args()
    if args.index is None and not args.score_fold and not (args.method and args.dataset):
        parser.error('use --index or --method and --dataset')
    main(args)
