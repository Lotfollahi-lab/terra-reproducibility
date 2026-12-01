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
import sys
import time
from pathlib import Path

os.environ.setdefault('NUMBA_CPU_NAME', 'generic')

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scvi
from lightning.pytorch import seed_everything

sys.path.append(str(Path(__file__).resolve().parent))
from cell_type_scoring import (DATASETS, MIN_CELLS_PER_TYPE, N_NEIGHBORS, SWEEP,  # noqa: E402
                               base_resolution, leiden_scores, load)

SEED = 12345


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
    base, scan = base_resolution(adata, labels, target)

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
