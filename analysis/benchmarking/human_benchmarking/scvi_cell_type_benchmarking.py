"""
scVI baseline for the human cell-type identification benchmark (benchmarking_comparison.ipynb, section 4).

Same cells and protocol as the other methods (terra_benchmarking.ipynb, cell-type sections):
- Cells: the benchmark sections of the dataset, cells without a cell-type label removed.
- Embedding: scVI on raw counts with the section as batch, settings of
  mouse_benchmarking/cell_type/scvi_benchmarking.ipynb (2 layers, 30 latent dims, negative binomial,
  early stopping, seed 12345).
- Clustering: 15-NN graph on the scVI latent, scanpy Leiden (default arguments, as in the notebooks).
  Base resolution = lowest resolution on a 0.01 grid that gives the target number of clusters (cell types with
  > 100 cells), then the base and +-0.01..0.04 around it (9 runs).

Output (in --output_dir):
  <dataset>_scvi_metric_scores_cell_type.csv   leiden_resolution, n_cell_types, NMI, ARI (base first, as the others)
  scvi/<dataset>_scvi_embedded.h5ad            latent (obsm['X_scVI']), labels, sections
  scvi/<dataset>_scvi_run_info.json            settings, target, epochs, versions

Usage (cellcharter environment, which has scvi-tools; via LSF):
    python scvi_cell_type_benchmarking.py --dataset xhs1000-39b_1p
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault('NUMBA_CPU_NAME', 'generic')

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scvi
from lightning.pytorch import seed_everything
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

SILVER = '/lustre/scratch126/cellgen/lotfollahi/DATASETS/silver'
SEED = 12345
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


def leiden_scores(adata, resolution, labels):
    sc.tl.leiden(adata, neighbors_key='scvi', key_added='leiden_scvi', resolution=resolution)
    pred = adata.obs['leiden_scvi'].astype(str).values
    return dict(leiden_resolution=round(resolution, 2), n_cell_types=len(set(pred)),
                NMI=normalized_mutual_info_score(labels, pred, average_method='arithmetic'),
                ARI=adjusted_rand_score(labels, pred))


def main(args):
    out_dir = Path(args.output_dir)
    (out_dir / 'scvi').mkdir(parents=True, exist_ok=True)
    adata, key = load(args.dataset)
    X = adata.X.data if hasattr(adata.X, 'data') else np.asarray(adata.X)
    if not np.all(X == np.round(X)):
        raise ValueError('X does not hold raw integer counts.')
    counts = adata.obs['cell_type_gt'].value_counts()
    target = int((counts > MIN_CELLS_PER_TYPE).sum())
    print(adata, f'\n{len(counts)} cell types, {target} with > {MIN_CELLS_PER_TYPE} cells (target).', flush=True)

    seed_everything(SEED)
    scvi.settings.seed = SEED
    adata.layers['counts'] = adata.X.copy()
    start = time.time()
    scvi.model.SCVI.setup_anndata(adata, layer='counts', batch_key='section')
    model = scvi.model.SCVI(adata, n_layers=2, n_latent=30, gene_likelihood='nb')
    model.train(early_stopping=True, enable_progress_bar=False)
    epochs = int(model.history['elbo_train'].shape[0])
    adata.obsm['X_scVI'] = model.get_latent_representation(adata).astype(np.float32)
    embedding_seconds = time.time() - start
    print(f'scVI: {epochs} epochs, {embedding_seconds / 60:.1f} min', flush=True)

    sc.pp.neighbors(adata, n_neighbors=N_NEIGHBORS, use_rep='X_scVI', key_added='scvi')
    labels = adata.obs['cell_type_gt'].astype(str).values

    # Base resolution: lowest 0.01-grid resolution giving the target; else the closest cluster count
    scan, base = [], None
    for res in np.round(np.arange(0.05, 3.001, 0.01), 2):
        row = leiden_scores(adata, float(res), labels)
        scan.append(row)
        print(row, flush=True)
        if row['n_cell_types'] == target:
            base = float(res)
            break
        if row['n_cell_types'] > target + 5:
            break
    if base is None:
        base = min(scan, key=lambda r: (abs(r['n_cell_types'] - target), r['leiden_resolution']))['leiden_resolution']
        print(f'Target {target} not reached; base = {base} (closest cluster count).', flush=True)

    rows = [leiden_scores(adata, base + d, labels) for d in SWEEP]
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f'{args.dataset}_scvi_metric_scores_cell_type.csv', index=False)
    print(df.to_string(index=False), flush=True)

    sc.tl.leiden(adata, neighbors_key='scvi', key_added='leiden_scvi', resolution=base)
    out = ad.AnnData(obs=adata.obs[['cell_id', 'section', 'cell_type_gt', 'leiden_scvi']].copy(),
                     obsm={'X_scVI': adata.obsm['X_scVI'], 'spatial': np.asarray(adata.obsm['spatial'])})
    out.write_h5ad(out_dir / 'scvi' / f'{args.dataset}_scvi_embedded.h5ad')
    info = dict(dataset=args.dataset, cell_type_key=key, n_cells=adata.n_obs, n_genes=adata.n_vars,
                sections=adata.obs['section'].cat.categories.tolist(), n_cell_types=len(counts),
                target_n_clusters=target, base_resolution=base, target_reached=base in [r['leiden_resolution'] for r in scan if r['n_cell_types'] == target],
                scvi=dict(n_layers=2, n_latent=30, gene_likelihood='nb', batch_key='section', early_stopping=True,
                          seed=SEED, epochs_trained=epochs),
                n_neighbors=N_NEIGHBORS, leiden='scanpy sc.tl.leiden defaults', embedding_seconds=embedding_seconds,
                versions=dict(scvi=scvi.__version__, scanpy=sc.__version__, anndata=ad.__version__))
    with open(out_dir / 'scvi' / f'{args.dataset}_scvi_run_info.json', 'w') as f:
        json.dump(info, f, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, choices=sorted(DATASETS))
    parser.add_argument('--output_dir', default=str(Path(__file__).resolve().parents[3] / 'artifacts' / 'benchmarking'
                                                    / 'human_cell_type'))
    main(parser.parse_args())
