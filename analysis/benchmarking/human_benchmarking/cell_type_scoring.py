"""
Shared parts of the human cell-type identification protocol (scvi_cell_type_benchmarking.py,
terra_finetune_cell_type.py, score_cell_type_sections.py).

- load(): the benchmark sections of a dataset, cells without a cell-type label removed
  (sections and label keys of terra_benchmarking.ipynb, cell-type sections).
- target_n_clusters(): number of cell types with > MIN_CELLS_PER_TYPE cells.
- score_embedding(): 15-NN graph on an embedding, scanpy Leiden (default arguments, as in the notebooks); base
  resolution = lowest resolution on a 0.01 grid giving the target number of clusters (else the closest cluster
  count), then the base and +-0.01..0.04 around it (9 runs) -> leiden_resolution, n_cell_types, NMI, ARI.

No scvi import here, so the protocol runs in any environment with scanpy.

Kept separate from human_niche_benchmark/scoring.py on purpose: that protocol runs Leiden with flavor='igraph' and
n_iterations=2, while the cell-type notebooks (terra/cellplm/nicheformer/scgpt-spatial_benchmarking.ipynb, cell-type
sections) use scanpy's defaults (leidenalg, iterated to convergence); sharing one scanner would change one benchmark.
"""

import os

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

SILVER = '/lustre/scratch126/cellgen/lotfollahi/DATASETS/silver'
MIN_CELLS_PER_TYPE = 100
N_NEIGHBORS = 15
SWEEP = [0.0, -0.04, -0.03, -0.02, -0.01, 0.01, 0.02, 0.03, 0.04]

# Sections and label keys from terra_benchmarking.ipynb (cell-type sections)
DATASETS = {
    'xhs1000-39b_1p': dict(batches=['batch11', 'batch19', 'batch32'], cell_type_key='new_annotation'),
    'chl59-8b_1p': dict(batches=['Lung9_Rep1', 'Lung9_Rep2', 'Lung5_Rep1', 'Lung5_Rep2', 'Lung6', 'Lung12'],
                        cell_type_key='cell_type'),
    'xhp1016-18b_1p': dict(batches=['output-XETG00055__0073068__Hml4-PNC-0-FFPE-1-s4__20250814__132610',
                                    'output-XETG00055__0073075__Hml7-PNC-0-FFPE-1-s4__20250814__132610'],
                           cell_type_key='Annotation_high'),
    'shp75-4b_1p': dict(batches=['STARmap-ISS_sample_W11_', 'STARmap-ISS_sample_W7_', 'STARmap-ISS_sample_W8-2_',
                                 'STARmap-ISS_sample_W9_'],
                        cell_type_key='leiden'),
}


def load(dataset):
    cfg = DATASETS[dataset]
    key = cfg['cell_type_key']
    files = sorted(f for f in os.listdir(f'{SILVER}/{dataset}')
                   if f.endswith('.h5ad') and any(b in f for b in cfg['batches']))
    if len(files) != len(cfg['batches']):
        raise ValueError(f'Expected {len(cfg["batches"])} files for {dataset}, found {files}.')
    adata_list = []
    for file in files:
        adata = sc.read_h5ad(f'{SILVER}/{dataset}/{file}')
        adata = adata[~adata.obs[key].isna()].copy()
        adata.obs['section'] = adata.obs['cell_id'].apply(lambda x: '_'.join(x.split('_')[:2]))
        adata_list.append(adata)
        print(file, adata.n_obs, flush=True)
    adata = ad.concat(adata_list, join='outer', index_unique=None)
    adata.obs_names = adata.obs['cell_id'].astype(str).values
    adata.obs['cell_type_gt'] = adata.obs[key].astype(str).astype('category')
    adata.obs['section'] = adata.obs['section'].astype('category')
    return adata, key


def target_n_clusters(labels):
    counts = pd.Series(np.asarray(labels, dtype=str)).value_counts()
    return int((counts > MIN_CELLS_PER_TYPE).sum())


def leiden_scores(adata, resolution, labels, neighbors_key='scvi', key_added='leiden_scvi'):
    sc.tl.leiden(adata, neighbors_key=neighbors_key, key_added=key_added, resolution=resolution)
    pred = adata.obs[key_added].astype(str).values
    return dict(leiden_resolution=round(resolution, 2), n_cell_types=len(set(pred)),
                NMI=normalized_mutual_info_score(labels, pred, average_method='arithmetic'),
                ARI=adjusted_rand_score(labels, pred))


def base_resolution(adata, labels, target, neighbors_key='scvi', key_added='leiden_scvi', verbose=True):
    """Lowest 0.01-grid resolution giving the target; else the closest cluster count. Returns (base, scan)."""
    scan, base = [], None
    for res in np.round(np.arange(0.05, 3.001, 0.01), 2):
        row = leiden_scores(adata, float(res), labels, neighbors_key, key_added)
        scan.append(row)
        if verbose:
            print(row, flush=True)
        if row['n_cell_types'] == target:
            base = float(res)
            break
        if row['n_cell_types'] > target + 5:
            break
    if base is None:
        base = min(scan, key=lambda r: (abs(r['n_cell_types'] - target), r['leiden_resolution']))['leiden_resolution']
        print(f'Target {target} not reached; base = {base} (closest cluster count).', flush=True)
    return base, scan


def score_embedding(emb, labels, target=None, verbose=False):
    """Protocol on an embedding (cells x dims) with ground-truth labels. Returns (scores DataFrame, info dict)."""
    labels = np.asarray(labels, dtype=str)
    target = target_n_clusters(labels) if target is None else target
    adata = ad.AnnData(obs=pd.DataFrame(index=[str(i) for i in range(len(labels))]),
                       obsm={'emb': np.asarray(emb, dtype=np.float32)})
    sc.pp.neighbors(adata, n_neighbors=N_NEIGHBORS, use_rep='emb', key_added='emb')
    base, scan = base_resolution(adata, labels, target, 'emb', 'leiden_emb', verbose)
    df = pd.DataFrame([leiden_scores(adata, base + d, labels, 'emb', 'leiden_emb') for d in SWEEP])
    reached = any(r['n_cell_types'] == target and r['leiden_resolution'] == base for r in scan)
    return df, dict(target_n_clusters=target, base_resolution=base, target_reached=reached)
