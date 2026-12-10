"""Shared definitions for the human niche-identification benchmark.

Paths, protocol constants, the datasets and the method registry, plus the two
functions every method script uses: ``load_benchmark_dataset`` (identical cells
for every method) and ``save_embedding`` (hands the embedding over to scoring,
score.py). Data loading mirrors
``analysis/benchmarking/human_benchmarking/terra_benchmarking.ipynb``; method
settings and metrics mirror ``analysis/benchmarking/mouse_benchmarking``.
"""
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

# ---------------------------------------------------------------------------
# Paths (adapt here; the .lsf scripts and job_wrapper.sh hold the matching
# job-level paths in a block at their top).
#
# Storage layout: jobs read inputs from lustre and write into a job-local lustre
# working folder (BENCH_OUTPUT_DIR / BENCH_CACHE_DIR, set by job_wrapper.sh); on
# success the wrapper copies results to FINAL_OUTPUT_FOLDER_PATH on NFS (backed
# up) and deletes the lustre folder. Without BENCH_OUTPUT_DIR, outputs go
# straight to the NFS folder (e.g. when results are read in notebooks).
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[3]
SILVER_FOLDER_PATH = os.environ.get(
    'BENCH_SILVER_DIR', '/lustre/scratch126/cellgen/lotfollahi/DATASETS/silver')
FINAL_OUTPUT_FOLDER_PATH = os.environ.get(
    'BENCH_FINAL_OUTPUT_DIR', str(REPO_ROOT / 'artifacts' / 'benchmarking' / 'human'))
if not os.path.isabs(FINAL_OUTPUT_FOLDER_PATH):
    # job_wrapper.sh resolves it in another folder than the scripts do
    raise ValueError(f'BENCH_FINAL_OUTPUT_DIR must be an absolute path: '
                     f'{FINAL_OUTPUT_FOLDER_PATH}')
OUTPUT_FOLDER_PATH = os.environ.get('BENCH_OUTPUT_DIR', FINAL_OUTPUT_FOLDER_PATH)
CACHE_FOLDER_PATH = os.environ.get(
    'BENCH_CACHE_DIR',
    f'/lustre/scratch126/cellgen/lotfollahi/{os.environ.get("USER", "user")}/'
    'human_niche_benchmark/cache')

# ---------------------------------------------------------------------------
# Protocol constants
# ---------------------------------------------------------------------------
MIN_CELLS_PER_NICHE = 100   # common cluster number = GT niches with > 100 cells
N_NEIGHS = 10               # spatial neighbours (mouse benchmark)
N_LATENT_NEIGHBORS = 15     # kNN graph on the embedding for Leiden
SECTION_KEY = 'section'

# ---------------------------------------------------------------------------
# Datasets: sections, labels and preprocessing copied from
# human_benchmarking/terra_benchmarking.ipynb (Section 2).
# ---------------------------------------------------------------------------
DATASETS = {
    'xhs1000-39b_1p': dict(
        label='Xenium skin (eczema)',
        file_patterns=['adata_batch11.h5ad', 'adata_batch19.h5ad',
                       'adata_batch32.h5ad'],
        niche_key='niche_type',
        drop_unlabeled=True,
        coord_scale=1.0,
        spot_size=20,
        # Cell-type annotations (cell-type composition baseline): finest level
        # first; 'coarse' = key of the paper's cell-type benchmark.
        cell_type_levels=dict(fine='cell_type', coarse='new_annotation')),
    'xhs49-1b_1p': dict(
        label='Xenium skin (melanoma)',
        file_patterns=['Xenium_Prime_Human_Skin_FFPE_outs'],
        niche_key='niche_name',
        drop_unlabeled=True,
        coord_scale=1.0,
        spot_size=20,
        # Not in silver: read from the annotated source file, matched on
        # obs['original_cell_id'] == source obs['cell_id'] (all 98,749 cells).
        cell_type_levels=dict(fine='fine_celltypes', broad='broad_celltypes',
                              coarse='celltype'),
        cell_type_source=('/nfs/team361/sb75/DATASETS/bronze/xhs49-1b_1p/'
                          'adata_xenium5k_melanoma_11jan.h5ad')),
    'chr78-11b_1p': dict(
        label='ISS reproductive tract',
        file_patterns=['CM007', 'CM008', 'CM009', 'CM011', 'CM013', 'CM015',
                       'CM016', 'CM017', 'CM018', 'CM019', 'CM020'],
        niche_key='broad_anatomy',
        drop_unlabeled=False,
        coord_scale=0.093,
        label_replace={'Urogenital Sinus': 'UrogenitalSinus'},
        spot_size=240 * 0.093),
    'chl59-8b_1p': dict(
        label='CosMx lung (NSCLC)',
        file_patterns=['Lung9_Rep1', 'Lung9_Rep2', 'Lung5_Rep1',
                       'Lung5_Rep2', 'Lung6', 'Lung12'],
        niche_key='niche',
        drop_unlabeled=True,
        coord_scale=0.18,   # NanoString px -> um
        spot_size=80 * 0.18,
        cell_type_levels=dict(fine='cell_type')),
    'vhb3003-3b_1p': dict(
        label='Visium HD breast (8 um bins)',
        # Built by analysis/data_preparation/process_visium_hd_breast.py
        # (samples P26, P29, P32; 8-um bins with >= 50 counts; niche =
        # pathologist annotation of the bin).
        silver_folder='/nfs/team361/me13/DATASETS/silver',
        file_patterns=[f'adata_batch{k}.h5ad' for k in range(3)],
        niche_key='niche',
        drop_unlabeled=True,
        coord_scale=1.0,
        spot_size=8),
    'chln3004-1b_1p': dict(
        label='CosMx lymph node',
        # Built by analysis/data_preparation/process_cosmx_lymph_node.py (one
        # CosMx 6K section; raw counts; coordinates in um; niche = annotation).
        silver_folder='/nfs/team361/me13/DATASETS/silver',
        file_patterns=['adata_batch0.h5ad'],
        niche_key='niche',
        drop_unlabeled=True,
        coord_scale=1.0,
        spot_size=8,
        cell_type_levels=dict(fine='cell_type')),
    'xhl3001-22b_1p': dict(
        label='Xenium lung (fibrosis, CAMEO)',
        # Built from theislab/CAMEO-Lung by
        # analysis/data_preparation/process_cameo_lung.py (22 samples; niche =
        # pathologist label of the 224-px patches containing the cell).
        silver_folder='/nfs/team361/me13/DATASETS/silver',
        file_patterns=[f'adata_batch{k}.h5ad' for k in range(22)],
        niche_key='niche',
        drop_unlabeled=True,
        coord_scale=1.0,
        spot_size=20),
    'vhl3002-1b_1p': dict(
        label='Visium HD lung (LUAD, segmented cells)',
        # Built by analysis/data_preparation/process_visium_hd_luad.py (one
        # section; cells = segmented objects, counts summed over their 2-um
        # bins and rounded; coordinates in um; niche = pathologist region).
        silver_folder='/nfs/team361/me13/DATASETS/silver',
        file_patterns=['adata_batch0.h5ad'],
        niche_key='niche',
        drop_unlabeled=True,
        coord_scale=1.0,
        spot_size=10),
    'xhb3005-7b_1p': dict(
        label='Xenium breast (CAMEO)',
        # Built from theislab/CAMEO-Breast by
        # analysis/data_preparation/process_cameo_lung.py (7 samples; niche =
        # pathologist label of the 224-px patches containing the cell).
        silver_folder='/nfs/team361/me13/DATASETS/silver',
        file_patterns=[f'adata_batch{k}.h5ad' for k in range(7)],
        niche_key='niche',
        drop_unlabeled=True,
        coord_scale=1.0,
        spot_size=20),
    'vht3006-22b_1p': dict(
        label='Visium thymus (CAMEO)',
        # Built from theislab/CAMEO-Thymus and the original Visium objects
        # (Yayon et al. 2024) by analysis/data_preparation/process_cameo_thymus.py
        # (22 samples; all in-tissue spots, whole transcriptome; coordinates in
        # um; niche = cortico-medullary axis region).
        silver_folder='/nfs/team361/me13/DATASETS/silver',
        file_patterns=[f'adata_batch{k}.h5ad' for k in range(22)],
        niche_key='niche',
        drop_unlabeled=True,
        coord_scale=1.0,
        spot_size=55,
        # Visium spots hold several cells, so there is no cell-type label per spot. The cell-type composition
        # baseline uses the per-spot cell-type abundances of the original objects instead (obs columns
        # 'B-memory' ... 'pDC'; adult samples 63 types, fetal samples 79, the 56 shared types are used), matched
        # on obs['barcode'] and normalised to fractions per spot.
        cell_type_levels=dict(fine='abundance'),
        cell_type_abundance=dict(
            source_folder='/lustre/scratch126/cellgen/lotfollahi/me13/DATASETS/bronze/thymus_yayon',
            first_column='B-memory', last_column='pDC')),
}
DATASET_LABELS = {name: cfg['label'] for name, cfg in DATASETS.items()}
# Every registered dataset, and those with more than one section (section k-fold analyses)
ALL_DATASETS = list(DATASETS)
MULTI_SECTION_DATASETS = [name for name, cfg in DATASETS.items() if len(cfg['file_patterns']) > 1]
# Datasets of the main figure (plot_results.py); the others get their own
# figures (plot_results.py --dataset).
MAIN_DATASETS = ['xhs1000-39b_1p', 'xhs49-1b_1p', 'chr78-11b_1p', 'chl59-8b_1p']
# Datasets by the source of their ground-truth niches (model-comparison figures per source, plot_results.py).
# The ISS reproductive tract (chr78-11b_1p) has no annotation source given; it is shown with the pathologist group.
ANNOTATION_SOURCES = {
    'pathologist': ['chln3004-1b_1p', 'xhl3001-22b_1p', 'xhb3005-7b_1p', 'vht3006-22b_1p', 'vhl3002-1b_1p',
                    'vhb3003-3b_1p', 'chr78-11b_1p'],
    'computational': ['xhs1000-39b_1p', 'xhs49-1b_1p', 'chl59-8b_1p'],
}

# ---------------------------------------------------------------------------
# Methods: order, labels and colours as in the paper's mouse figure
# (mouse_benchmarking/benchmarking_comparison.ipynb, PALETTE / METHOD_LABELS /
# method_emb_pairs). The paper assigns colours by position in its order, which
# includes GraphST (#78c7d2) between Banksy and Novae; colours are fixed per
# method here so dropping GraphST does not shift the others.
#
# A method's key is its result folder (artifacts/benchmarking/human/<key>/) and
# the ``method`` argument of save_embedding. New methods get a unique key and
# colour; the order here is the order in the figures. The run scripts of the
# methods below are on the branch human-niche-benchmark.
# ---------------------------------------------------------------------------
METHODS = {
    'terra': dict(label='TERRA', color='#73b7a2', note=''),
    'terra_hvg': dict(label='TERRA + HVG', color='#3d8c74',
                      note='2000 HVGs (seurat_v3) before tokenization'),
    'terra_112m': dict(label='TERRA-112M', color='#2b7a8c',
                       note='trained on the full corpus (no held-out split)'),
    'terra_random': dict(label='TERRA (random init)', color='#c9c9c9',
                         note='same architecture, untrained (capacity control)'),
    'terra_noneigh': dict(label='TERRA (no-neigh. pretraining)', color='#5e8f84',
                          note='TERRA-96M retrained with neighbour cells masked; '
                               'neighborhood_emb'),
    'terra_noneigh_cell_emb_nbavg': dict(label='TERRA (no-neigh. pretraining, cell emb., '
                                               'neigh. avg.)', color='#82a59d',
                                         note='no-neighbour model, cell_emb averaged over '
                                              '10 spatial neighbours'),
    'terra_ssl': dict(label='TERRA SSL fine-tuned, repo recipe (EMA enc.)', color='#a8d5c6',
                      note='self-supervised (no labels) LoRA fine-tuning on the dataset (run_terra_ssl.py); '
                           'EMA target encoder, collapses with this recipe'),
    'terra_ssl_context': dict(label='TERRA SSL fine-tuned, repo recipe (context enc.)', color='#1f6f5c',
                              note='same fine-tuning, embedded with the context encoder (LoRA merged)'),
    # SSL fine-tuning with the non-collapsing recipes of the eczema sweep (run_terra_ssl.py --recipe a16 / lr1e-4);
    # fine-tuned on all cells of the dataset without labels (transductive, as the baselines trained on the dataset)
    # the fine-tuned TERRA of the figures: a16 was selected by the configuration sweep (highest mean k-grid NMI on
    # chl59, vhl3002, xhb3005, vht3006; rule fixed before the results)
    'terra_ssl_a16': dict(label='TERRA SSL fine-tuned', color='#2f9e7e',
                          note='self-supervised LoRA fine-tuning on the dataset (lr 1e-3, LoRA alpha 16, EMA 0.996); '
                               'EMA target encoder'),
    'terra_ssl_a16_context': dict(label='TERRA SSL fine-tuned (context enc.)', color='#16584a',
                                  note='same fine-tuning (alpha 16), embedded with the context encoder'),
    'terra_ssl_lr1e-4': dict(label='TERRA SSL fine-tuned (lr 1e-4)', color='#5fb89c',
                             note='fallback recipe (lr 1e-4, LoRA alpha 256, EMA 0.996); EMA target encoder'),
    'terra_ssl_lr1e-4_context': dict(label='TERRA SSL fine-tuned (lr 1e-4, context enc.)', color='#3f7f6e',
                                     note='fallback recipe, embedded with the context encoder'),
    # configuration of the sweep, not selected (not in the figures)
    'terra_ssl_lr1e-5': dict(label='TERRA SSL fine-tuned (lr 1e-5)', color='#8fd1bb',
                             note='self-supervised LoRA fine-tuning on the dataset (lr 1e-5, LoRA alpha 256, '
                                  'EMA 0.996); EMA target encoder'),
    # configuration sweep of the SSL recipe on the non-paper datasets (run_terra_ssl.py --max_epochs 3): selected on
    # chl59, vhl3002, xhb3005, vht3006, then applied unchanged to the paper datasets
    'terra_ssl_lr1e-5_max3ep': dict(label='TERRA SSL fine-tuned (lr 1e-5, max 3 epochs)', color='#3fae8c',
                                    note='lr1e-5 recipe, at most 3 epochs'),
    'terra_ssl_a16_max3ep': dict(label='TERRA SSL fine-tuned (a16, max 3 epochs)', color='#a9dccb',
                                 note='a16 recipe, at most 3 epochs'),
    'terra_ssl_lr1e-4_max3ep': dict(label='TERRA SSL fine-tuned (lr 1e-4, max 3 epochs)', color='#7cc4ad',
                                    note='lr1e-4 recipe, at most 3 epochs'),
    'neigh_expr_pca': dict(label='Neigh. Expr. PCA', color='#f4a6a6', note=''),
    # Left out of the figures (results kept on disk): scVI latent averaged over 10
    # spatial neighbours ('scvi_nbavg'), TERRA-96M cell embedding with and without
    # neighbour averaging ('terra_cell_emb', 'terra_cell_emb_nbavg'), the
    # no-neighbour model's cell embedding ('terra_noneigh_cell_emb') and the
    # cell-type composition baseline clustered with Leiden ('cell_type_composition').
    'cell_type_composition_kmeans': dict(label='Cell-type comp.',
                                         color='#8fa35a',
                                         note='annotated cell types (finest level), '
                                              'k-means at the common cluster number '
                                              '(10 seeds); n/a for ISS'),
    'nichecompass': dict(label='NicheCompass', color='#d6b36a', note=''),
    'cellcharter': dict(label='CellCharter', color='#6fb6d8', note=''),
    'banksy': dict(label='Banksy', color='#b99ad6',
                   note='forced integration: + Harmony'),
    'novae': dict(label='Novae', color='#ffde17',
                  note='Leiden on Novae batch-corrected embedding'),
    # Earlier embeddings (method 'nicheformer', results kept on disk) replaced by
    # the rerun with the authors' recipe (run_nicheformer.py).
    'nicheformer_rerun': dict(label='NicheFormer', color='#95a3c3',
                              note='authors\' recipe: NaN technology mean -> 1, context tokens'),
    'cellplm': dict(label='CellPLM', color='#ea9776', note=''),
    'scgpt-spatial': dict(label='scGPT-spatial', color='#db96c0', note=''),
    'cifm': dict(label='CIFM', color='#c47b4b',
                 note='zero-shot ynyou/CIFM, 20 um radius graph; xhs49 (10x Xenium '
                      'Prime skin) likely in its pretraining data'),
    'heist': dict(label='HEIST', color='#a0526b',
                  note='zero-shot HirenMadhu/HEIST nonmarker_all, gene networks per '
                       'Leiden cluster; xhs49 (10x Xenium Prime skin) in its '
                       'pretraining data'),
    'stofm': dict(label='SToFM', color='#5a6fb0',
                  note='zero-shot PharMolix/SToFM: Geneformer-style cell encoder + SE(2) '
                       'transformer over ~1000-cell sub-slices with whole-section virtual '
                       'cells; no benchmark dataset in its pretraining corpus'),
    'aido_tissue': dict(label='AIDO.Tissue', color='#9b4fb0',
                        note='zero-shot genbio-ai/GB.Tissue-60M (formerly AIDO.Tissue-60M): '
                             'cell + 10 nearest cells, max-pool over the cell\'s tokens; '
                             'CosMx NSCLC (chl59) and 10x Xenium Prime skin (xhs49) possibly '
                             'in its pretraining data'),
}

# (method, dataset) pairs that could not be run with the compute available ("not run" in the figures).
# Pretrained foundation models (all TERRA variants included; also Novae, as in the niche-transfer figures). The
# other methods are fitted on each dataset (BANKSY, CellCharter, NicheCompass, neighbourhood PCA, cell-type
# composition). Marked in the summary heatmap (plot_summary.py).
FOUNDATION_MODELS = {m for m in METHODS if m.startswith('terra')} | {
    'novae', 'nicheformer', 'nicheformer_rerun', 'cellplm', 'scgpt-spatial', 'cifm', 'heist', 'stofm', 'aido_tissue'}
NOT_RUN = {
    # 1.55M bins x 18,085 genes: out of GPU memory on a 46 GB L40S at the default edge batch 4096; at 1024 ~2.3 h per
    # epoch (> 48 h); host memory peak ~444 GB. Needs an 80 GB H100 with ~480 GB RAM, which never became free.
    ('nichecompass', 'vhb3003-3b_1p'): 'Needs an 80 GB GPU and ~450 GB RAM',
}

# (method, dataset) pairs left out (n/a) although results exist on disk.
NOT_APPLICABLE = {
    # Nicheformer has no ISS technology token, and its ISS technology mean covers
    # only 27 of the 169 panel genes.
    ('nicheformer_rerun', 'chr78-11b_1p'): 'ISS not supported by Nicheformer',
    # Visium HD: no technology token and no technology mean in Nicheformer.
    ('nicheformer_rerun', 'vhb3003-3b_1p'): 'Visium HD not supported by Nicheformer',
    ('nicheformer_rerun', 'vhl3002-1b_1p'): 'Visium HD not supported by Nicheformer',
    # Visium spots (several cells each): Nicheformer is a single-cell model; its released technology means cover
    # only MERFISH, Xenium, CosMx, ISS and dissociated data, and the 'visium' assay token (9) is the same id the
    # Xenium tokenization notebooks use for Xenium.
    ('nicheformer_rerun', 'vht3006-22b_1p'): 'Visium (spots) not supported by Nicheformer',
    # The ground-truth niches of both skin datasets were annotated with NicheCompass, so NicheCompass would be scored
    # against its own output.
    ('nichecompass', 'xhs1000-39b_1p'): 'Ground-truth niches annotated with NicheCompass',
    ('nichecompass', 'xhs49-1b_1p'): 'Ground-truth niches annotated with NicheCompass',
}


def method_output_dir(method: str) -> Path:
    path = Path(OUTPUT_FOLDER_PATH) / method
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_benchmark_dataset(dataset_name: str,
                           subsample: int | None = None,
                           seed: int = 0) -> ad.AnnData:
    """Load the benchmark sections of a dataset as one AnnData.

    Raw counts stay in ``X``; the ground-truth niche is copied to
    ``obs['niche_gt']`` and the section (``<dataset_id>_batch<k>``) to
    ``obs['section']``. ``obs_names`` are the unique harmonized cell IDs.
    """
    cfg = DATASETS[dataset_name]
    niche_key = cfg['niche_key']
    folder = Path(cfg.get('silver_folder', SILVER_FOLDER_PATH)) / dataset_name

    files = sorted(f for f in os.listdir(folder)
                   if f.endswith('.h5ad')
                   and any(p in f for p in cfg['file_patterns']))
    if len(files) != len(cfg['file_patterns']):
        raise ValueError(f'Expected {len(cfg["file_patterns"])} files for '
                         f'{dataset_name}, found {files}.')

    adata_list = []
    for file in files:
        adata = sc.read_h5ad(folder / file)
        if cfg['drop_unlabeled']:
            adata = adata[~adata.obs[niche_key].isna()].copy()
        adata.obs[SECTION_KEY] = adata.obs['cell_id'].apply(
            lambda x: '_'.join(x.split('_')[:2]))
        # Original silver obs_names, used to match embeddings that were saved
        # without cell_id (e.g. some scGPT-spatial outputs).
        adata.obs['orig_obs_name'] = adata.obs_names.astype(str)
        adata_list.append(adata)

    adata = ad.concat(adata_list, join='outer', index_unique=None)
    adata.obs_names = adata.obs['cell_id'].astype(str).values
    if not adata.obs_names.is_unique:
        raise ValueError('cell_id is not unique across sections.')
    adata.obsm['spatial'] = (np.asarray(adata.obsm['spatial'], dtype=float)
                             * cfg['coord_scale'])

    labels = adata.obs[niche_key].astype(str)
    for old, new in cfg.get('label_replace', {}).items():
        labels = labels.str.replace(old, new, regex=False)
    adata.obs['niche_gt'] = pd.Categorical(labels)
    adata.obs[SECTION_KEY] = pd.Categorical(adata.obs[SECTION_KEY])

    if subsample is not None and subsample < adata.n_obs:
        # Smoke tests only: keep whole spatial structure of a random
        # contiguous window would be nicer, but a random subset is enough to
        # exercise the code paths.
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(adata.n_obs, subsample, replace=False))
        adata = adata[idx].copy()

    adata.uns['benchmark'] = dict(dataset_name=dataset_name,
                                  niche_key=niche_key,
                                  n_target_clusters=n_target_clusters(adata),
                                  spot_size=cfg['spot_size'])
    return adata


def n_target_clusters(adata: ad.AnnData) -> int:
    """Common cluster number: ground-truth niches with > 100 cells."""
    return int((adata.obs['niche_gt'].value_counts()
                > MIN_CELLS_PER_NICHE).sum())


def avg_cosine_similarity(X: np.ndarray) -> float:
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    n = X.shape[0]
    S = X.sum(axis=0)
    return float((S @ S - n) / (n * (n - 1)))


def row_groups(X: np.ndarray) -> np.ndarray:
    """An integer id per row of X; rows with identical bytes share one."""
    return pd.factorize(pd.Series([row.tobytes() for row in np.ascontiguousarray(X)]))[0]


def frac_duplicate_rows(X: np.ndarray) -> float:
    """Fraction of rows (e.g. cell embeddings) identical to another row."""
    ids = row_groups(X)
    return float((np.bincount(ids)[ids] > 1).mean())


def hf_snapshot_revision(snapshot_path, filename: str, revision: str,
                         setup: str) -> tuple[str, str]:
    """Commit and sha256 of a file of a local Hugging Face snapshot, from
    huggingface_hub's download metadata. The commit must be ``revision`` (pinned
    in the ``setup`` script)."""
    meta = (Path(snapshot_path) / '.cache' / 'huggingface' / 'download'
            / f'{filename}.metadata')
    commit, sha256 = meta.read_text().splitlines()[:2]
    if commit != revision:
        raise ValueError(f'Snapshot at {snapshot_path} is revision {commit}, '
                         f'expected {revision} ({setup}).')
    return commit, sha256


def ensembl_ids(dataset_name, gene_names):
    """Ensembl IDs of the panel genes, from the silver files' var.

    As in run_nicheformer.py (branch human-niche-benchmark):
    load_benchmark_dataset concatenates sections with ad.concat, which drops
    var columns, so they are read from the source files here.
    """
    cfg = DATASETS[dataset_name]
    folder = Path(cfg.get('silver_folder', SILVER_FOLDER_PATH)) / dataset_name
    mapping = {}
    for file in sorted(folder.glob('*.h5ad')):
        if not any(p in file.name for p in cfg['file_patterns']):
            continue
        var = ad.read_h5ad(file, backed='r').var
        for name, ensembl in zip(var.index.astype(str), var['ensembl_id'].astype(str)):
            if mapping.setdefault(name, ensembl) != ensembl:
                raise ValueError(f'{name} has two Ensembl IDs across sections.')
    return np.array([mapping[g] for g in gene_names])


@contextmanager
def patched(module, name, replacement):
    """Inside: module.<name> is replacement."""
    original = getattr(module, name)
    setattr(module, name, replacement)
    try:
        yield
    finally:
        setattr(module, name, original)


def save_embedding(adata: ad.AnnData, method: str, emb_key: str,
                   info: dict) -> None:
    """Write a method's embedding for scoring; the last step of every method script.

    Writes ``<method>/<dataset>_<method>_embedded.h5ad`` (slim AnnData) and
    ``<dataset>_<method>_run_info.json`` (``info`` plus the embedding key, cell
    and gene counts, the common cluster number and the embedding's average
    cosine similarity). job_wrapper.sh then clusters and scores it with
    ``score.py --pending`` in the reference environment.
    """
    out_dir = method_output_dir(method)
    dataset = adata.uns['benchmark']['dataset_name']
    write_run_info(out_dir, dataset, method, dict(
        emb_key=emb_key, n_cells=adata.n_obs, n_genes=adata.n_vars,
        n_sections=adata.obs[SECTION_KEY].nunique(),
        n_target_clusters=adata.uns['benchmark']['n_target_clusters'],
        avg_cosine_similarity=avg_cosine_similarity(
            np.asarray(adata.obsm[emb_key])),
        **info))
    save_results(adata, out_dir / f'{dataset}_{method}_embedded.h5ad')
    print(f'Wrote embedding {emb_key} to {out_dir}; scoring follows (score.py).')


def write_run_info(out_dir: Path, dataset_name: str, method: str,
                   info: dict) -> None:
    with open(out_dir / f'{dataset_name}_{method}_run_info.json', 'w') as f:
        json.dump(info, f, indent=2, default=str)


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.seconds = time.perf_counter() - self.start


def _drop_none(d: dict) -> dict:
    return {k: (_drop_none(v) if isinstance(v, dict) else v)
            for k, v in d.items() if v is not None}


def save_results(adata: ad.AnnData, path: Path) -> None:
    """Write a slim AnnData (no expression; embeddings, clusters, graphs).

    ``None`` values in ``uns`` (e.g. ``uns['log1p']['base']``) are dropped so
    the file also opens with the older anndata in the terra environment.
    '/' in obs/var column names (xhs1000: "Library type (CITE or 5'GEX/TCR)",
    'Segmentation Y/N?') becomes '_': anndata >= 0.12 refuses to write it.
    """
    adata_out = adata[:, []].copy()
    for key in list(adata_out.layers):
        del adata_out.layers[key]
    adata_out.uns = _drop_none(dict(adata_out.uns))
    for frame in (adata_out.obs, adata_out.var):
        frame.columns = [c.replace('/', '_') if isinstance(c, str) else c
                         for c in frame.columns]
    adata_out.write_h5ad(path)


def git_commit(repo_path) -> str:
    """Short commit of a git checkout, with '+dirty' if it has local changes.

    Recorded in run_info so results can be traced to the exact code version
    (e.g. the terra / nichecompass checkouts the environments load from).
    """
    import subprocess
    git = ['git', '-c', f'safe.directory={repo_path}', '-C', str(repo_path)]
    try:
        commit = subprocess.run(git + ['rev-parse', '--short', 'HEAD'],
                                capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = subprocess.run(git + ['status', '--porcelain'],
                               capture_output=True, text=True,
                               check=True).stdout.strip()
        return commit + ('+dirty' if dirty else '')
    except (subprocess.CalledProcessError, FileNotFoundError):
        return 'unknown'
