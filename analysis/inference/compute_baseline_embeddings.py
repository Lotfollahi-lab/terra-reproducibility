"""
Non-foundation-model baseline embeddings for the xhs tasks (niche label transfer, disease classification by MIL).

Embeds every cell of the held-out xhs AnnData (eczema + psoriasis Xenium) with one of three baselines, with the
settings of the human niche benchmark (analysis/benchmarking/human_niche_benchmark/ on branch human-niche-benchmark):

- neigh-expr-pca: summed counts of the cell and its 10 nearest spatial neighbours, normalize_total(1e4) + log1p,
  PCA to 20 dims.
- cell-type-composition: fraction of each annotated cell type (lvl5_annotation) among the cell and its 10 nearest
  spatial neighbours. Uses expert labels, from which niche annotations are often derived.
- banksy: BANKSY (raw counts, 10 neighbours, scaled-gaussian decay, max_m=1, lambda=0.8, PCA to 20 dims), then
  Harmony on the sample.
- cellcharter: scVI latent (sample as batch) aggregated over 3 layers of spatial neighbours (cellcharter env, GPU).
- nichecompass: NicheCompass latent (human gene programs, sample as covariate) (nichecompass env, GPU).

Spatial neighbourhoods are built per sample (sample_id), so no cell gets neighbours from another sample.

Output, as for the foundation-model embeddings (compute_zeroshot_embeddings.py):
  <output_dir>/<method>_emb.npy and <output_dir>/<method>_cell_ids.npy (cells in the order of the source AnnData).
These are sliced into the task folds with analysis/finetune/transfer_embeddings_between_splits.py.

Usage (banksy environment, via LSF):
    bsub < analysis/inference/compute_baseline_embeddings.lsf
"""

import argparse
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import squidpy as sq

N_NEIGHS = 10
N_PCS = 20
UNLABELLED = 'unlabelled'
# BANKSY settings of the human niche benchmark (run_banksy.py)
MAX_M = 1
NBR_WEIGHT_DECAY = 'scaled_gaussian'
LAMBDA = 0.8
COORD_KEYS = ('spatial_x', 'spatial_y', 'spatial')
# CellCharter and NicheCompass settings and gene programs are taken from the human niche benchmark scripts
# (branch human-niche-benchmark), so both run exactly as in the niche benchmark
NICHE_BENCHMARK_DIR = '/nfs/team361/me13/terra-reproducibility/analysis/benchmarking/human_niche_benchmark'


def spatial_weights(adata, sample_key):
    """Binary 10-NN graph with self loop, built per sample (squidpy, as in the benchmark).

    Samples with at most N_NEIGHS cells (one sample here has a single cell) get all their cells as neighbours.
    """
    samples = adata.obs[sample_key].astype(str).values
    counts = pd.Series(samples).value_counts()
    small = counts.index[counts <= N_NEIGHS]
    if len(small):
        print(f'Samples with <= {N_NEIGHS} cells (all their cells are neighbours): {dict(counts[small])}')
    big = ~np.isin(samples, small)
    sub = adata[big].copy()
    sq.gr.spatial_neighbors(sub, library_key=sample_key, coord_type='generic', spatial_key='spatial',
                            n_neighs=N_NEIGHS, set_diag=True)
    A = sp.csr_matrix((adata.n_obs, adata.n_obs), dtype=np.float32)
    idx = np.where(big)[0]
    C = sub.obsp['spatial_connectivities'].tocoo()
    A = A + sp.csr_matrix((C.data.astype(np.float32), (idx[C.row], idx[C.col])), shape=A.shape)
    for sample in small:
        cells = np.where(samples == sample)[0]
        rows, cols = np.meshgrid(cells, cells, indexing='ij')
        A = A + sp.csr_matrix((np.ones(rows.size, dtype=np.float32), (rows.ravel(), cols.ravel())), shape=A.shape)
    return A.tocsr()


def neigh_expr_pca(adata, sample_key):
    A = spatial_weights(adata, sample_key)
    adata.layers['X_neigh'] = (A.T @ adata.X).astype(np.float32)
    sc.pp.normalize_total(adata, target_sum=1e4, layer='X_neigh')
    sc.pp.log1p(adata, layer='X_neigh')
    sc.pp.pca(adata, layer='X_neigh', n_comps=N_PCS, random_state=0)
    return np.asarray(adata.obsm['X_pca'], dtype=np.float32)


def cell_type_composition(adata, sample_key, cell_type_key):
    labels = adata.obs[cell_type_key].astype(object).fillna(UNLABELLED).astype(str)
    labels[labels.isin(['nan', 'None', ''])] = UNLABELLED
    types = sorted(set(labels))
    print(f'Cell types ({cell_type_key}): {len(types)}; unlabelled cells: {np.mean(labels == UNLABELLED):.1%}')
    W = (spatial_weights(adata, sample_key) > 0).astype(np.float32)
    W = sp.diags(1 / np.asarray(W.sum(1)).ravel()) @ W
    codes = pd.Categorical(labels, categories=types).codes
    one_hot = sp.csr_matrix((np.ones(len(codes), dtype=np.float32), (np.arange(len(codes)), codes)),
                            shape=(len(codes), len(types)))
    return np.asarray((W @ one_hot).todense(), dtype=np.float32)


def banksy(adata, sample_key):
    import harmonypy
    from banksy.embed_banksy import generate_banksy_matrix
    from banksy.initialize_banksy import initialize_banksy
    from banksy_utils.umap_pca import pca_umap

    # Samples must be contiguous for the block-diagonal per-sample graphs
    order = np.argsort(adata.obs[sample_key].astype(str).values, kind='stable')
    adata = adata[order].copy()
    adata.X = adata.X.astype(np.float32)
    adata.obs['spatial_x'] = adata.obsm['spatial'][:, 0]
    adata.obs['spatial_y'] = adata.obsm['spatial'][:, 1]
    samples = adata.obs[sample_key].astype(str).values
    starts = np.concatenate([[0], np.flatnonzero(samples[1:] != samples[:-1]) + 1])
    weights = {m: [] for m in range(MAX_M + 1)}
    for start, end in zip(starts, np.append(starts[1:], adata.n_obs)):
        print(f'BANKSY graph for {samples[start]} ({end - start} cells)', flush=True)
        if end - start <= N_NEIGHS:
            # Too few cells for a neighbourhood: neighbour terms are zero for these cells
            for m in range(MAX_M + 1):
                weights[m].append(sp.csr_matrix((end - start, end - start)))
            continue
        section = initialize_banksy(adata[start:end], COORD_KEYS, N_NEIGHS, nbr_weight_decay=NBR_WEIGHT_DECAY,
                                    max_m=MAX_M, plt_edge_hist=False, plt_nbr_weights=False,
                                    plt_agf_angles=False, plt_theta=False)
        for m in range(MAX_M + 1):
            weights[m].append(section[NBR_WEIGHT_DECAY]['weights'][m])
    banksy_dict = {NBR_WEIGHT_DECAY: {'weights': {m: sp.block_diag(weights[m], format='csr')
                                                  for m in range(MAX_M + 1)}}}
    banksy_dict, _ = generate_banksy_matrix(adata, banksy_dict, [LAMBDA], MAX_M, verbose=False)
    pca_umap(banksy_dict, pca_dims=[N_PCS], add_umap=False, plt_remaining_var=False)
    emb = np.asarray(banksy_dict[NBR_WEIGHT_DECAY][LAMBDA]['adata'].obsm[f'reduced_pc_{N_PCS}'])
    del banksy_dict
    harmony = harmonypy.run_harmony(emb.astype('float64'), adata.obs, sample_key, random_state=0)
    emb = np.asarray(harmony.Z_corr)
    if emb.shape[0] != adata.n_obs:  # harmonypy < 0.0.10
        emb = emb.T
    out = np.empty_like(emb, dtype=np.float32)
    out[order] = emb
    return out


def cellcharter(adata, sample_key):
    """scVI (sample as batch) + CellCharter neighbourhood aggregation (3 layers), as run_cellcharter.py."""
    sys.path.insert(0, NICHE_BENCHMARK_DIR)
    import cellcharter as cc
    import run_cellcharter as settings
    import scvi
    from lightning.pytorch import seed_everything

    seed_everything(settings.SEED)
    scvi.settings.seed = settings.SEED
    adata.layers['counts'] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=1e6)
    sc.pp.log1p(adata)
    scvi.model.SCVI.setup_anndata(adata, layer='counts', batch_key=sample_key)
    model = scvi.model.SCVI(adata)
    model.train(early_stopping=True, enable_progress_bar=False)
    print(f'scVI epochs trained: {model.history["elbo_train"].shape[0]}', flush=True)
    adata.obsm['X_scVI'] = model.get_latent_representation(adata).astype(np.float32)
    adata.obsp['spatial_connectivities'] = spatial_weights(adata, sample_key)
    # The graph is block-diagonal by sample, so one pass over the whole graph equals CellCharter's per-sample loop
    # (which fails on the single-cell sample); a sample_key absent from obs selects the single pass
    cc.gr.aggregate_neighbors(adata, n_layers=settings.N_LAYERS, use_rep='X_scVI', out_key='X_cellcharter',
                              sample_key='_no_sample_split')
    return np.asarray(adata.obsm['X_cellcharter'], dtype=np.float32)


def nichecompass(adata, sample_key, n_epochs=None, lr=None, grad_clip_value=0.):
    """NicheCompass (OmniPath + NicheNet + MEBOCOST gene programs, sample covariate), as run_nichecompass.py."""
    sys.path.insert(0, NICHE_BENCHMARK_DIR)
    import run_nichecompass as settings

    pd.options.future.infer_string = False
    params = dict(settings.PARAMS, n_epochs=n_epochs or settings.PARAMS['n_epochs'], lr=lr or settings.PARAMS['lr'],
                  grad_clip_value=grad_clip_value)
    print(f'NicheCompass parameters: {params}', flush=True)
    gp_dict, _ = settings.build_gene_programs()
    adata.X = adata.X.astype(np.float32)   # float64 counts give a dtype mismatch in the encoder
    adata.layers['counts'] = adata.X.copy()
    adj = spatial_weights(adata, sample_key)
    adata.obsp['spatial_connectivities'] = adj.maximum(adj.T)
    settings.add_gps_from_gp_dict_to_adata(
        gp_dict=gp_dict, adata=adata,
        gp_targets_mask_key='nichecompass_gp_targets',
        gp_targets_categories_mask_key='nichecompass_gp_targets_categories',
        gp_sources_mask_key='nichecompass_gp_sources',
        gp_sources_categories_mask_key='nichecompass_gp_sources_categories',
        gp_names_key='nichecompass_gp_names',
        min_genes_per_gp=2, min_source_genes_per_gp=1, min_target_genes_per_gp=1, max_genes_per_gp=None,
        max_source_genes_per_gp=None, max_target_genes_per_gp=None)
    print(f'Gene programs retained: {len(adata.uns["nichecompass_gp_names"])}', flush=True)
    model = settings.NicheCompass(
        adata,
        counts_key='counts',
        adj_key='spatial_connectivities',
        cat_covariates_embeds_injection=['gene_expr_decoder'],
        cat_covariates_keys=[sample_key],
        cat_covariates_no_edges=[True],
        cat_covariates_embeds_nums=[adata.obs[sample_key].nunique()],
        gp_names_key='nichecompass_gp_names',
        active_gp_names_key='nichecompass_active_gp_names',
        gp_targets_mask_key='nichecompass_gp_targets',
        gp_targets_categories_mask_key='nichecompass_gp_targets_categories',
        gp_sources_mask_key='nichecompass_gp_sources',
        gp_sources_categories_mask_key='nichecompass_gp_sources_categories',
        latent_key='nichecompass_latent',
        conv_layer_encoder=params['conv_layer_encoder'],
        active_gp_thresh_ratio=params['active_gp_thresh_ratio'])
    model.train(n_epochs=params['n_epochs'], n_epochs_all_gps=params['n_epochs_all_gps'], lr=params['lr'],
                lambda_edge_recon=params['lambda_edge_recon'],
                lambda_gene_expr_recon=params['lambda_gene_expr_recon'],
                lambda_l1_masked=params['lambda_l1_masked'], lambda_l1_addon=params['lambda_l1_addon'],
                edge_batch_size=params['edge_batch_size'], n_sampled_neighbors=params['n_sampled_neighbors'],
                use_cuda_if_available=True, verbose=False, grad_clip_value=params['grad_clip_value'])
    return np.asarray(adata.obsm['nichecompass_latent'], dtype=np.float32)


def main(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    adata = ad.read_h5ad(args.source_adata)
    if args.counts_layer:
        adata.X = adata.layers[args.counts_layer]
    adata.layers = {}
    adata.obsm = {'spatial': np.asarray(adata.obsm['spatial'], dtype=float)}
    print(adata, flush=True)

    start = time.time()
    if args.method == 'neigh-expr-pca':
        emb = neigh_expr_pca(adata, args.sample_key)
    elif args.method == 'cell-type-composition':
        emb = cell_type_composition(adata, args.sample_key, args.cell_type_key)
    elif args.method == 'banksy':
        emb = banksy(adata, args.sample_key)
    elif args.method == 'cellcharter':
        emb = cellcharter(adata, args.sample_key)
    else:
        emb = nichecompass(adata, args.sample_key, args.n_epochs, args.lr, args.grad_clip_value)
    print(f'{args.method}: {emb.shape} in {(time.time() - start) / 60:.1f} min', flush=True)

    if not np.isfinite(emb).all():
        raise ValueError(f'{args.method}: non-finite values in the embedding.')
    np.save(output_dir / f'{args.method}_emb.npy', emb.astype(np.float32))
    np.save(output_dir / f'{args.method}_cell_ids.npy', adata.obs['cell_id'].astype(str).values.astype(object),
            allow_pickle=True)
    print(f'Wrote {output_dir / (args.method + "_emb.npy")}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Baseline embeddings for the xhs tasks.')
    parser.add_argument('--method', required=True, choices=['neigh-expr-pca', 'cell-type-composition', 'banksy',
                                                               'cellcharter', 'nichecompass'])
    parser.add_argument('--source_adata', type=str,
                        default='/nfs/team361/am84/TERRA/data/xhs/xhs_harmonized_nemo_heldout.h5ad')
    parser.add_argument('--counts_layer', type=str, default='counts', help="Layer with raw counts ('' = X).")
    parser.add_argument('--sample_key', type=str, default='sample_id')
    parser.add_argument('--cell_type_key', type=str, default='lvl5_annotation')
    parser.add_argument('--n_epochs', type=int, default=None, help='NicheCompass epochs (default: benchmark setting).')
    parser.add_argument('--lr', type=float, default=None, help='NicheCompass learning rate (default: benchmark setting).')
    parser.add_argument('--grad_clip_value', type=float, default=0.,
                        help='NicheCompass gradient value clipping (default 0 = off, as in the benchmark).')
    parser.add_argument('--output_dir', type=str, default='/nfs/team361/me13/TERRA/data/xhs')
    main(parser.parse_args())
