"""Per-section scores of the k-grid clusterings (score_k_grid.py): the clustering is unchanged, the scoring is per section.

For every method and multi-section paper dataset, the k-grid clustering is redone with score_k_grid.py's procedure
(all sections of the dataset clustered jointly: 15-NN graph on the embedding with random_state 0, the same Leiden
resolution scan and per-k selection rule, Leiden igraph, 2 iterations, seed 0; k-means with seed 0 for methods
clustered with k-means). score_k_grid.py did not keep the cluster labels, and the graph construction and k-means are
not bit-reproducible across runs and thread counts (rerun at the saved resolution: dataset-wide NMI within ~0.007, and
at one k a cluster more), so the clustering is redone here and both the dataset-wide scores (NMI_all, ARI_all, next to
the saved score_k_grid.py values) and the per-section scores come from this one clustering. Labels are saved
(..._k_grid_labels.npz). NMI and ARI per section: on each section's cells against that section's ground truth.

Replicates: sections, and the donor of each section (DONORS below; sections of one donor are not independent).
Sections whose cells carry fewer than 2 ground-truth niches are flagged (``n_gt_niches``; NMI/ARI are not informative
there) and left out of the summaries by plot_section_scores.py.
Single-section datasets (melanoma, lymph node) need no recomputation: their per-section score is the saved score.

Writes ``<FINAL_OUTPUT_FOLDER_PATH>/<method>/<dataset>_<method>_k_grid_section_scores.csv`` (one row per k and section).
Run in the reference (banksy) environment (score_k_grid_sections.lsf):
    python score_k_grid_sections.py --index 1          # 1-based index into pairs()
    python score_k_grid_sections.py --method terra --dataset xhs1000-39b_1p
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

sys.path.append(str(Path(__file__).parent))
import scoring  # noqa: E402
from bench_utils import DATASETS, FINAL_OUTPUT_FOLDER_PATH, NOT_APPLICABLE, SECTION_KEY, SILVER_FOLDER_PATH  # noqa: E402
from score_k_grid import K_GRID, select  # noqa: E402

RESULTS = Path(FINAL_OUTPUT_FOLDER_PATH)
PAPER_DATASETS = ['xhs1000-39b_1p', 'xhs49-1b_1p', 'xhl3001-22b_1p', 'chln3004-1b_1p', 'chr78-11b_1p', 'vhb3003-3b_1p']
# Methods of the paper figures (plot_summary.MAIN_METHODS with --paper, and plot_results.PAPER_ABLATION)
PAPER_METHODS = ['terra', 'terra_ssl_a16', 'neigh_expr_pca', 'cellcharter', 'nichecompass', 'cell_type_composition_kmeans',
                 'cifm', 'banksy', 'novae', 'scgpt-spatial', 'cellplm', 'stofm', 'aido_tissue', 'nicheformer_rerun',
                 'terra_112m', 'terra_noneigh', 'terra_noneigh_cell_emb_nbavg', 'terra_random']


def donor_of(dataset, file_obs, file_name):
    """Donor of the section in one silver file (see module docstring)."""
    if dataset == 'xhs1000-39b_1p':
        return str(file_obs['Sanger patient ID'].iloc[0])
    if dataset == 'xhl3001-22b_1p':
        # samples of one donor: <donor>LF / <donor>MF (less / more fibrotic region), <donor>A / <donor>B
        return re.sub(r'(LF|MF|A|B)$', '', str(file_obs['sample'].iloc[0]))
    if dataset == 'chr78-11b_1p':
        # one specimen per section (CM007 ... CM020; CM013 holds 4 pieces); no donor column: specimen = donor
        return file_name.split('_')[0]
    if dataset == 'vhb3003-3b_1p':
        return str(file_obs['sample'].iloc[0])
    return 'all'


def section_donors(dataset):
    cfg = DATASETS[dataset]
    folder = Path(cfg.get('silver_folder', SILVER_FOLDER_PATH)) / dataset
    out = {}
    for f in sorted(os.listdir(folder)):
        if f.endswith('.h5ad') and any(p in f for p in cfg['file_patterns']):
            obs = ad.read_h5ad(folder / f, backed='r').obs
            section = '_'.join(str(obs['cell_id'].iloc[0]).split('_')[:2])
            out[section] = donor_of(dataset, obs, f)
    return out


def pairs():
    return [(m, d) for m in PAPER_METHODS for d in PAPER_DATASETS if (m, d) not in NOT_APPLICABLE
            and (RESULTS / m / f'{d}_{m}_k_grid_scores.csv').exists()]


def per_section(gt, labels, sections, donors, k):
    rows = []
    for s in pd.unique(sections):
        mask = sections == s
        g = gt[mask]
        rows.append(dict(k=k, section=s, donor=donors.get(s, 'all'), n_cells=int(mask.sum()),
                         n_gt_niches=int(pd.Series(g).nunique()), **scoring.niche_metrics(g, labels[mask])))
    return rows


def main(method, dataset):
    scoring.check_environment()
    prefix = f'{dataset}_{method}'
    saved = pd.read_csv(RESULTS / method / f'{prefix}_k_grid_scores.csv')
    out_path = RESULTS / method / f'{prefix}_k_grid_section_scores.csv'
    full = sc.read_h5ad(RESULTS / method / f'{prefix}_embedded_clustered.h5ad')
    sections = full.obs[SECTION_KEY].astype(str).to_numpy()
    gt = full.obs['niche_gt'].astype(str).to_numpy()
    donors = section_donors(dataset)
    if len(set(sections)) == 1:   # single section: the saved scores are the section scores
        rows = [dict(k=r.k, section=sections[0], donor='all', n_cells=len(sections), n_gt_niches=int(len(set(gt))),
                     NMI=r.NMI, ARI=r.ARI, n_niches=r.n_niches, matched=r.matched, leiden_resolution=r.leiden_resolution,
                     NMI_all=r.NMI, ARI_all=r.ARI, saved_NMI=r.NMI, saved_ARI=r.ARI) for r in saved.itertuples()]
        pd.DataFrame(rows).assign(method=method, dataset=dataset).to_csv(out_path, index=False)
        print(f'{method} / {dataset}: single section, saved scores copied -> {out_path}')
        return
    run_info = json.load(open(RESULTS / method / f'{prefix}_run_info.json'))
    emb_key = run_info['emb_key']
    clustering = run_info.get('clustering', 'leiden')
    adata = sc.AnnData(obs=full.obs[['niche_gt']].copy(), obsm={emb_key: np.asarray(full.obsm[emb_key])})
    del full
    print(f'{method} / {dataset}: {adata.n_obs} cells, {len(set(sections))} sections, {clustering}', flush=True)
    X = np.asarray(adata.obsm[emb_key], dtype=np.float32)
    if clustering == 'kmeans':
        from sklearn.cluster import KMeans
        runs = {k: (KMeans(n_clusters=k, random_state=0).fit_predict(X), np.nan, True) for k in K_GRID}
    else:
        neighbors_key = f'{emb_key}_neighbors'
        sc.pp.neighbors(adata, n_neighbors=scoring.N_LATENT_NEIGHBORS, use_rep=emb_key, key_added=neighbors_key,
                        random_state=0)
        selected = select(scoring.scan_resolutions(adata, neighbors_key, K_GRID), K_GRID)
        runs = {}
        for r in selected.itertuples():
            n = scoring._leiden(adata, neighbors_key, float(r.leiden_resolution), 'labels')
            if n != r.n_niches:
                raise ValueError(f'k={r.k}: {n} clusters, scan gave {r.n_niches} at the same resolution.')
            runs[int(r.k)] = (adata.obs['labels'].astype(str).to_numpy(), float(r.leiden_resolution), bool(r.matched))
    saved = saved.set_index('k')
    rows = []
    for k, (labels, res, matched) in runs.items():
        labels = np.asarray(labels).astype(str)
        n = scoring.count_clusters(labels)
        overall = scoring.niche_metrics(gt, labels)
        print(f'  k={k}: {n} clusters (saved {saved.loc[k, "n_niches"]}), NMI {overall["NMI"]:.4f} '
              f'(saved {saved.loc[k, "NMI"]:.4f}), ARI {overall["ARI"]:.4f} (saved {saved.loc[k, "ARI"]:.4f})',
              flush=True)
        for row in per_section(gt, labels, sections, donors, k):
            rows.append(dict(row, n_niches=n, matched=matched, leiden_resolution=res, NMI_all=overall['NMI'],
                             ARI_all=overall['ARI'], saved_NMI=saved.loc[k, 'NMI'], saved_ARI=saved.loc[k, 'ARI']))
    np.savez_compressed(RESULTS / method / f'{prefix}_k_grid_labels.npz', cell_id=adata.obs_names.astype(str).to_numpy(),
                        **{f'k{k}': np.asarray(v[0]).astype(str) for k, v in runs.items()})
    df = pd.DataFrame(rows).assign(method=method, dataset=dataset)
    df.to_csv(out_path, index=False)
    print(df.groupby('section')[['NMI', 'ARI']].mean().round(3).to_string())
    print(f'Wrote {out_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=int, default=None, help='1-based index into pairs().')
    parser.add_argument('--method')
    parser.add_argument('--dataset')
    a = parser.parse_args()
    if a.index is not None:
        todo = pairs()
        if a.index > len(todo):
            print(f'Index {a.index} > {len(todo)} pairs: nothing to do.')
            sys.exit(0)
        main(*todo[a.index - 1])
    else:
        main(a.method, a.dataset)
