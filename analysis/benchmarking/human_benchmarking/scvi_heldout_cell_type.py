"""
Held-out scVI for the eczema cell-type comparison with fine-tuned TERRA (same 3 folds as terra_finetune_cell_type.py).

Fold k: scVI is trained on the 2 other benchmark sections (settings of scvi_cell_type_benchmarking.py: raw counts,
section as batch, 2 layers, 30 latent dims, negative binomial, early stopping, seed 12345), then the held-out section
is embedded with the trained encoder; its cells are never used for training. scVI's encoder does not take the batch
as input (encode_covariates=False, checked), so the latent of the held-out cells does not depend on the batch label
they are given (one of the training sections, only needed to register them).

Writes artifacts/benchmarking/human_cell_type/scvi_heldout/fold<k>_<section>_embedded.h5ad (obsm X_scVI, obs
cell_id/section/cell_type_gt) and fold<k>_<section>_run_info.json; scored by score_cell_type_sections.py.

Usage (cellcharter environment, which has scvi-tools; scvi_heldout_cell_type.lsf, array [1-3]):
    python scvi_heldout_cell_type.py --fold 1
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
import scanpy as sc
import scvi
from lightning.pytorch import seed_everything

sys.path.append(str(Path(__file__).resolve().parent))
from cell_type_scoring import load  # noqa: E402

DATASET = 'xhs1000-39b_1p'
SECTIONS = ['1000_batch11', '1000_batch19', '1000_batch32']   # fold k holds out SECTIONS[k-1]
SEED = 12345
OUT = Path(__file__).resolve().parents[3] / 'artifacts' / 'benchmarking' / 'human_cell_type' / 'scvi_heldout'


def main(fold):
    OUT.mkdir(parents=True, exist_ok=True)
    test_section = SECTIONS[fold - 1]
    adata, _ = load(DATASET)
    X = adata.X.data if hasattr(adata.X, 'data') else np.asarray(adata.X)
    if not np.all(X == np.round(X)):
        raise ValueError('X does not hold raw integer counts.')
    sections = adata.obs['section'].astype(str)
    if set(sections) != set(SECTIONS):
        raise ValueError(f'Unexpected sections: {sorted(set(sections))}')
    adata.layers['counts'] = adata.X.copy()
    train = adata[(sections != test_section).values].copy()
    test = adata[(sections == test_section).values].copy()
    train.obs['section'] = train.obs['section'].astype(str).astype('category')
    print(f'Fold {fold}: test {test_section} ({test.n_obs} cells); train {sorted(set(train.obs["section"]))} '
          f'({train.n_obs} cells)', flush=True)

    seed_everything(SEED)
    scvi.settings.seed = SEED
    start = time.time()
    scvi.model.SCVI.setup_anndata(train, layer='counts', batch_key='section')
    model = scvi.model.SCVI(train, n_layers=2, n_latent=30, gene_likelihood='nb')
    if model.module.encode_covariates:
        raise RuntimeError('Encoder uses the batch: the held-out latent would depend on the assigned batch.')
    model.train(early_stopping=True, enable_progress_bar=False)
    epochs = int(model.history['elbo_train'].shape[0])

    # Register the held-out cells under a training batch label (unused by the encoder), then embed them
    dummy = train.obs['section'].cat.categories[0]
    test.obs['section_true'] = test.obs['section'].astype(str)
    test.obs['section'] = pd_categorical(dummy, train.obs['section'].cat.categories, test.n_obs)
    latent = model.get_latent_representation(test).astype(np.float32)
    other = train.obs['section'].cat.categories[1]
    test.obs['section'] = pd_categorical(other, train.obs['section'].cat.categories, test.n_obs)
    latent_other = model.get_latent_representation(test).astype(np.float32)
    max_diff = float(np.abs(latent - latent_other).max())
    if max_diff > 1e-5:
        raise RuntimeError(f'Held-out latent depends on the batch label (max diff {max_diff}).')
    seconds = time.time() - start
    print(f'scVI: {epochs} epochs, {seconds / 60:.1f} min; latent independent of batch label (max diff '
          f'{max_diff:.1e})', flush=True)

    name = f'fold{fold}_{test_section}'
    obs = test.obs[['cell_id', 'cell_type_gt']].copy()
    obs['section'] = test.obs['section_true'].values
    ad.AnnData(obs=obs, obsm={'X_scVI': latent}).write_h5ad(OUT / f'{name}_embedded.h5ad')
    info = dict(fold=fold, test_section=test_section, train_sections=sorted(set(SECTIONS) - {test_section}),
                n_train_cells=train.n_obs, n_test_cells=test.n_obs,
                scvi=dict(n_layers=2, n_latent=30, gene_likelihood='nb', batch_key='section', early_stopping=True,
                          seed=SEED, epochs_trained=epochs, encode_covariates=False),
                held_out_latent_batch_check_max_diff=max_diff, seconds=seconds,
                versions=dict(scvi=scvi.__version__, scanpy=sc.__version__, anndata=ad.__version__))
    with open(OUT / f'{name}_run_info.json', 'w') as f:
        json.dump(info, f, indent=2)


def pd_categorical(value, categories, n):
    import pandas as pd
    return pd.Categorical([value] * n, categories=categories)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold', type=int, choices=[1, 2, 3], default=None, help='Default: LSB_JOBINDEX.')
    args = parser.parse_args()
    fold = args.fold or int(os.environ.get('LSB_JOBINDEX', 0))
    if fold not in (1, 2, 3):
        raise SystemExit('Give --fold 1..3 or run as array job [1-3].')
    main(fold)
