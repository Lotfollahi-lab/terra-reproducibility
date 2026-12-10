"""Leave-one-section-out niche identification (section k-fold) for the human niche benchmark.

In the main benchmark, methods with fitted parameters (PCA, BANKSY, ...) are fitted on all benchmark cells and
scored on the same cells. Here every section of a dataset is held out once:

- Fitted methods are refitted on the other sections and applied to the held-out section:
  - ``neigh_expr_pca``: neighbourhood counts and log-normalisation are per cell (nothing fitted); the PCA
    (20 dims) is fitted on the training sections and the held-out section is projected.
  - ``banksy``: the BANKSY neighbour matrices are per cell and per section (nothing fitted); the per-feature
    z-scoring and the PCA (20 dims) are fitted on the training sections and applied to the held-out section.
    No Harmony: only the held-out section is clustered, so there is no batch to integrate.
- Methods without parameters fitted on the benchmark data (pretrained models, and the cell-type composition
  vectors, which are computed from the labels of each cell's neighbourhood) keep their main-benchmark embedding
  (``<method>/<dataset>_<method>_embedded_clustered.h5ad``).
- For every method, only the held-out section is clustered and scored, with the protocol of the main benchmark
  (scoring.CLUSTERING: Leiden scan to the target or k-means); the target is the number of ground-truth niches with
  > 100 cells in that section. Scores are averaged over the held-out sections in the figures.

Datasets with a single section (melanoma, lymph node) cannot be split and are not included. CellCharter (scVI with
the section as batch covariate) is not included.

Writes ``<FINAL_OUTPUT_FOLDER_PATH>/section_folds/<method>/<dataset>_<method>_section_folds.csv`` (one row per
held-out section and clustering run: the scoring table plus ``fold``, ``held_out_section``, ``n_cells``) and
``..._section_folds_run_info.json``. Run in the reference (banksy) environment (score_section_folds.lsf):
    python score_section_folds.py --index 1          # 1-based index into pairs()
    python score_section_folds.py --method banksy --dataset chl59-8b_1p
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem
from sklearn.decomposition import PCA

sys.path.append(str(Path(__file__).parent))
from bench_utils import (MULTI_SECTION_DATASETS, FINAL_OUTPUT_FOLDER_PATH, METHODS, N_NEIGHS, NOT_APPLICABLE,  # noqa: E402
                         SECTION_KEY, MIN_CELLS_PER_NICHE, load_benchmark_dataset)
import scoring  # noqa: E402

DATASETS = MULTI_SECTION_DATASETS   # every registered dataset with > 1 section
REFIT = ['neigh_expr_pca', 'banksy']
EXCLUDED = ['cellcharter', 'nichecompass']                       # section covariate; not run here
N_PCS = 20
RESULTS = Path(FINAL_OUTPUT_FOLDER_PATH)
OUT = RESULTS / 'section_folds'


MIN_FOLD_TARGET = 2   # held-out sections with fewer niches of > MIN_CELLS_PER_NICHE cells are not scored (no niche
                      # structure to recover; every method scored 0 with one cluster)


def pairs():
    """(method, dataset) pairs in METHODS x DATASETS order: refitted methods, or methods with a main result."""
    return [(m, d) for m in METHODS for d in DATASETS
            if m not in EXCLUDED and (m, d) not in NOT_APPLICABLE
            and (m in REFIT or (RESULTS / m / f'{d}_{m}_embedded_clustered.h5ad').exists())]


# ---------------------------------------------------------------------------
# Embeddings: one (train fit -> held-out section) embedding per fold
# ---------------------------------------------------------------------------
def neigh_expr_features(adata):
    """Summed counts of the cell and its 10 nearest neighbours (per section), normalize_total(1e4) + log1p."""
    import scanpy as sc
    import squidpy as sq
    sq.gr.spatial_neighbors(adata, library_key=SECTION_KEY, coord_type='generic', spatial_key='spatial',
                            n_neighs=N_NEIGHS, set_diag=True)
    X = (adata.obsp['spatial_connectivities'].T @ adata.X).astype(np.float32)
    tmp = ad.AnnData(X=X)
    sc.pp.normalize_total(tmp, target_sum=1e4)
    sc.pp.log1p(tmp)
    X = tmp.X
    return np.asarray(X.toarray() if hasattr(X, 'toarray') else X, dtype=np.float32)


def banksy_features(adata):
    """Unscaled BANKSY blocks (own expression, neighbour mean, |AGF|), graphs built per section."""
    from banksy.embed_banksy import create_nbr_matrix
    import run_banksy as RB
    adata.X = adata.X.astype(np.float32)
    adata.obs['spatial_x'] = adata.obsm['spatial'][:, 0]
    adata.obs['spatial_y'] = adata.obsm['spatial'][:, 1]
    banksy_dict = RB.per_section_weights(adata)
    nbr = create_nbr_matrix(adata, banksy_dict, RB.NBR_WEIGHT_DECAY, RB.MAX_M, verbose=False)
    own = adata.X.toarray() if hasattr(adata.X, 'toarray') else np.asarray(adata.X)
    blocks = [own] + [np.absolute(np.asarray(nbr[m])) if np.iscomplexobj(nbr[m]) else np.asarray(nbr[m])
                      for m in range(RB.MAX_M + 1)]
    # BANKSY block weights (banksy.main.concatenate_all): own sqrt(1 - lambda), neighbour blocks share lambda
    n_k = len(blocks) - 1
    denom = sum(1 / 2 ** (k + 1) for k in range(n_k))
    scales = [np.sqrt(1 - RB.LAMBDA)] + [np.sqrt(1 / 2 ** (k + 1) / denom * RB.LAMBDA) for k in range(n_k)]
    return [b.astype(np.float32) for b in blocks], scales


def banksy_fold(blocks, scales, train, test):
    """z-score every feature with the training mean/SD (as scipy zscore, ddof 0; constant features -> 0),
    weight the blocks, PCA fitted on the training sections."""
    def scaled(idx, stats):
        out = []
        for b, s, (mu, sd) in zip(blocks, scales, stats):
            z = (b[idx] - mu) / np.where(sd > 0, sd, 1)
            z[:, sd == 0] = 0
            out.append(s * z)
        return np.concatenate(out, axis=1)
    stats = [(b[train].mean(0), b[train].std(0)) for b in blocks]
    pca = PCA(n_components=N_PCS, random_state=0).fit(scaled(train, stats))
    return pca.transform(scaled(test, stats)).astype(np.float32)


def pca_fold(X, train, test):
    pca = PCA(n_components=N_PCS, random_state=0).fit(X[train])
    return pca.transform(X[test]).astype(np.float32)


def load_main_embedding(method, dataset):
    """obs + the clustered embedding of the main benchmark (no refit)."""
    run_info = json.load(open(RESULTS / method / f'{dataset}_{method}_run_info.json'))
    emb_key = run_info['emb_key']
    with h5py.File(RESULTS / method / f'{dataset}_{method}_embedded_clustered.h5ad', 'r') as f:
        obs = read_elem(f['obs'])
        emb = np.asarray(read_elem(f[f'obsm/{emb_key}']))
    return obs, emb, emb_key, run_info.get('clustering', 'leiden')


# ---------------------------------------------------------------------------
# Scoring of one held-out section
# ---------------------------------------------------------------------------
def score_fold(obs, emb, emb_key, clustering, method, dataset, fold, section):
    """Scores one held-out section in a fresh Python process (--score_fold): scoring forks worker processes for
    the Leiden scan, which deadlocks when repeated in one process after BLAS/OpenMP threads have run."""
    with tempfile.TemporaryDirectory() as tmp:
        fold_in = Path(tmp) / 'fold.h5ad'
        adata = ad.AnnData(obs=obs[['niche_gt', SECTION_KEY]].copy())
        adata.obs['niche_gt'] = adata.obs['niche_gt'].astype(str).astype('category')
        adata.obs[SECTION_KEY] = adata.obs[SECTION_KEY].astype(str).astype('category')
        adata.obsm[emb_key] = emb
        adata.uns['fold'] = dict(emb_key=emb_key, clustering=clustering, method=method, dataset=dataset,
                                 fold=fold, section=section)
        adata.write_h5ad(fold_in)
        subprocess.run([sys.executable, __file__, '--score_fold', str(fold_in)], check=True)
        return pd.read_csv(Path(tmp) / 'fold_scores.csv')


def score_fold_file(fold_in):
    """--score_fold: cluster and score the held-out section saved by score_fold."""
    adata = ad.read_h5ad(fold_in)
    info = adata.uns.pop('fold')
    emb_key, clustering, method, dataset = info['emb_key'], info['clustering'], info['method'], info['dataset']
    fold, section = int(info['fold']), info['section']
    adata.obs['niche_gt'] = adata.obs['niche_gt'].astype(str).astype('category')
    n_target = int((adata.obs['niche_gt'].value_counts() > MIN_CELLS_PER_NICHE).sum())
    adata.uns['benchmark'] = dict(dataset_name=f'{dataset}_fold{fold}', n_target_clusters=n_target)
    with tempfile.TemporaryDirectory() as tmp:   # scoring writes a per-run csv; the combined table is kept
        df = scoring.CLUSTERING[clustering](adata, method, emb_key, Path(tmp))
    df['dataset'] = dataset
    df.insert(2, 'fold', fold)
    df.insert(3, 'held_out_section', section)
    df.insert(4, 'n_cells', adata.n_obs)
    df.to_csv(Path(fold_in).parent / 'fold_scores.csv', index=False)
    head = df[df['headline']].iloc[0]
    print(f'  fold {fold} ({section}, {adata.n_obs} cells, target {n_target}): headline NMI {head["NMI"]:.3f} '
          f'ARI {head["ARI"]:.3f} ({int(head["n_niches"])} clusters)', flush=True)


def main(args):
    scoring.check_environment()
    if args.score_fold:
        score_fold_file(args.score_fold)
        return
    if args.index is not None:
        todo = pairs()
        if args.index > len(todo):
            print(f'Index {args.index} > {len(todo)} pairs: nothing to do.')
            return
        method, dataset = todo[args.index - 1]
    else:
        method, dataset = args.method, args.dataset
    out_dir = OUT / method
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()

    if method in REFIT:
        adata = load_benchmark_dataset(dataset)
        # Contiguous sections (needed by the block-diagonal BANKSY graph)
        adata = adata[np.argsort(adata.obs[SECTION_KEY].cat.codes.values, kind='stable')].copy()
        obs = adata.obs
        if method == 'neigh_expr_pca':
            X = neigh_expr_features(adata)
        else:
            blocks, scales = banksy_features(adata)
        del adata
        emb_key, clustering = f'{method}_section_fold', 'leiden'
    else:
        obs, emb_all, emb_key, clustering = load_main_embedding(method, dataset)

    sections = sorted(obs[SECTION_KEY].astype(str).unique())
    print(f'{method} / {dataset}: {len(obs)} cells, {len(sections)} sections, '
          f'{"refit per fold" if method in REFIT else "main embedding"}, {clustering}', flush=True)
    section_values = obs[SECTION_KEY].astype(str).values
    frames = []
    for fold, section in enumerate(sections, start=1):
        test = np.flatnonzero(section_values == section)
        train = np.flatnonzero(section_values != section)
        n_target = int((obs['niche_gt'].iloc[test].astype(str).value_counts() > MIN_CELLS_PER_NICHE).sum())
        if n_target < MIN_FOLD_TARGET:   # e.g. CAMEO thymus 3006_batch13: 306 spots, no niche with > 100 cells
            print(f'  fold {fold} ({section}, {len(test)} cells): skipped, {n_target} niches with '
                  f'> {MIN_CELLS_PER_NICHE} cells', flush=True)
            continue
        if method == 'neigh_expr_pca':
            emb = pca_fold(X, train, test)
        elif method == 'banksy':
            emb = banksy_fold(blocks, scales, train, test)
        else:
            emb = emb_all[test]
        frames.append(score_fold(obs.iloc[test], emb, emb_key, clustering, method, dataset, fold, section))

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out_dir / f'{dataset}_{method}_section_folds.csv', index=False)
    info = dict(method=method, dataset=dataset, sections=sections, refit=method in REFIT, clustering=clustering,
                emb_key=emb_key, n_pcs=N_PCS if method in REFIT else None, seconds=time.time() - start,
                scoring_environment=scoring.environment_versions())
    with open(out_dir / f'{dataset}_{method}_section_folds_run_info.json', 'w') as f:
        json.dump(info, f, indent=2)
    heads = df[df['headline']]
    print(f'Mean over {len(sections)} held-out sections: headline NMI {heads["NMI"].mean():.3f}, '
          f'ARI {heads["ARI"].mean():.3f}; sweep NMI {df[df["in_sweep"]]["NMI"].mean():.3f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Leave-one-section-out niche identification.')
    parser.add_argument('--index', type=int, default=None, help='1-based index into pairs() (array jobs).')
    parser.add_argument('--method')
    parser.add_argument('--dataset', choices=DATASETS)
    parser.add_argument('--score_fold', help=argparse.SUPPRESS)   # internal: one held-out section
    args = parser.parse_args()
    if args.index is None and not args.score_fold and not (args.method and args.dataset):
        parser.error('use --index or --method and --dataset')
    main(args)
