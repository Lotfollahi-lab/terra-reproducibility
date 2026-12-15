"""
Tiny local fixture of the metatoken integration test (test_metatoken_inference.py): the corpus0p1 campaign's layout
in miniature, built with TERRA's own code (the eval code f025864e on PYTHONPATH), so that the inference modes, the
cell-set builder and the embedding job run end to end on CPU in about a minute. Synthetic data only; no download.

The farm layout it mirrors (datasets/corpus_sub0p1pct.env, generate_corpus_ablation_runs.py):
- one tokenized corpus that holds training AND held-out sections (compact rows, batch_value List(int32)), read by the
  runs through a precomputed training split of index rows (the 0.1 % subset: here half of each training section) with
  the held-out sections in its excluded_batch_ids, and the subset's composition table;
- a token dictionary whose batch values end at 1449, so that n_special_values is 1448 and special_value_embed has
  1450 rows, as in the campaign (filler keys of other corpus sections pad the spv_ block);
- silver files reached through a folder of links (with a duplicate link), as the corpus' raw_data_folder_path;
- run folders runs/<variant>_rep<r>_<sha1[:8] of the config>/ of the metatoken category (base, no_metatk,
  metatoken_dropout x seeds 1000/2000/3000) with params.yaml, terra-latest.pth.tar and norm_factors.csv, and the
  campaign manifest.

Written to OUT_DIR by `build_fixture` (CLI: python metatoken_fixture.py OUT_DIR [--train_epochs 3] [--force]):
  token_dictionary.pkl  <pad> 0, <mask> 1, <cls_0>..<cls_99> 2-101, spt_species..spt_batch 102-106 (spt_batch = 106,
                        as cell_datasets.py hard-codes), 96 genes, then the spv_ block (species, tissues, assays, gene
                        panels, 1332 filler batch keys spv_7000_batch<k>, and last the fixture's batch keys: values
                        900_batch0-3 = 1442-1445, 901_batch0/1 = 1446/1447, 902_batch0/1 = 1448/1449), 64 dummy tokens
  norm_factors.csv      gene_id, mean, nonzero_mean, tie_break_mean of the training cells
  silver/datasets/<dataset_id>/<section>.h5ad  raw counts; obs cell_id '<dataset>_batch<k>_<i>', cell_type,
                        niche_type (dominant type of the 10 nearest cells), donor, panel, assay, section, tumour; obsm
                        spatial (um); uns dataset_id, batch, assay, species, tissue. 80 cells per section:
     900_batch0-3   training sections (xenium, skin, panel A = 96 genes, donors d1-d4)
     901_batch0/1   held out (panel A, donors d1/d2: the '5K' analog); 902_batch0/1 held out (panel B = 48 genes,
                    donors d1/d2: the '256-gene' analog)
  silver/corpus/        links <dataset_id> -> ../datasets/<dataset_id> (+ a duplicate link 900-copy): the runs'
                        data.raw_data_folder_path
  silver/newdata/cerv/  cerv_batch0-3: cosmx (panel C) and xenium (panel D) sections of two tumours, keys NOT in the
                        dictionary (the source of the Cervilla-like dataset)
  gold/mi_fixture_corpus.dataset  every corpus section, include_special_tokens True (5 x 16 compact rows)
  tokenizer/mi_fixture_corpus_precomputed_split_train_sub50pct.pkl  TERRA save_precomputed_split of the index rows
                        (even cell numbers of the training sections), excluded_batch_ids = the held-out sections
  tokenizer/mi_fixture_corpus_subsample_train_sub50pct_composition.tsv  a comment line, then section, N_parent, n, ...
  runs/, manifest.tsv, fixture.json
`build_cervilla_like` adds the Cervilla-like dataset (cerv_batch0/1 relabelled into the borrowed, untrained held-out
slots spv_902_batch0/1 with Cervilla silver columns, tokenized with include_special_tokens True, with the corpus-eval
provenance and check files and a sections JSON), `write_fixture_testbeds` the section tables and a registry of the
fixture, and `build_fake_farm` a miniature farm tree for metatoken_farm_checks.py (port of the testbeds scout's
make_fakes.py; --faults plants one error per check).
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import pickle
import shlex
import shutil
import sys
import types
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_BASE_CONFIG = HERE.parent / 'ablation' / 'ablation_pipeline' / 'base_config.yaml'
TESTBEDS_FOLDER = HERE / 'metatoken_testbeds'

# Vocabulary and layout
N_CLS = 100
N_GENES = 96
GENES = [f'ENSG{i + 1:011d}' for i in range(N_GENES)]
SYMBOLS = [f'GENE{i}' for i in range(N_GENES)]
N_DUMMY = 64
N_TABLE_ROWS = 1450                                # the campaign's special_value_embed (n_special_values 1448)
FILLER_DATASET = '7000'                            # batch keys of other corpus sections (never in the fixture data)
CELL_TYPES = ('T', 'B', 'Fib', 'Epi')
N_MARKERS = 12  # genes k*12 .. k*12+11 are the markers of type k; genes 48-95 are background genes
PANELS = {'A': list(range(96)), 'B': list(range(0, 96, 2)), 'C': list(range(0, 64)), 'D': list(range(24, 96))}
N_NEIGHS, TOKENIZED_SEQ_LEN_CELL = 4, 16           # stored rows: (4 + 1) x 16 = 80 (the corpus: 17 x 512)
N_SEGMENTS, SEQ_LEN_CELL = 3, 8                     # what the model reads (the campaign: 11 x 64)
MODEL_INPUT_SIZE = (N_NEIGHS + 1) * TOKENIZED_SEQ_LEN_CELL
GRID = (10, 8)                                      # cells per section: 80
SPACING_UM = 15.0
CORPUS_NAME = 'mi_fixture_corpus'
SUBSET_TAG = 'sub50pct'

# key, group, dataset_id, batch, assay, tissue, panel, donor, tumour, in the token dictionary, training section
SECTIONS = [
    ('900_batch0', 'corpus', '900', 'batch0', 'xenium', 'skin', 'A', 'd1', '', True, True),
    ('900_batch1', 'corpus', '900', 'batch1', 'xenium', 'skin', 'A', 'd2', '', True, True),
    ('900_batch2', 'corpus', '900', 'batch2', 'xenium', 'skin', 'A', 'd3', '', True, True),
    ('900_batch3', 'corpus', '900', 'batch3', 'xenium', 'skin', 'A', 'd4', '', True, True),
    ('901_batch0', 'corpus', '901', 'batch0', 'xenium', 'skin', 'A', 'd1', '', True, False),
    ('901_batch1', 'corpus', '901', 'batch1', 'xenium', 'skin', 'A', 'd2', '', True, False),
    ('902_batch0', 'corpus', '902', 'batch0', 'xenium', 'skin', 'B', 'd1', '', True, False),
    ('902_batch1', 'corpus', '902', 'batch1', 'xenium', 'skin', 'B', 'd2', '', True, False),
    ('cerv_batch0', 'newdata', 'cerv', 'batch0', 'cosmx', 'lung', 'C', 'p1', 'lung1', False, False),
    ('cerv_batch1', 'newdata', 'cerv', 'batch1', 'xenium', 'lung', 'D', 'p1', 'lung1', False, False),
    ('cerv_batch2', 'newdata', 'cerv', 'batch2', 'cosmx', 'breast', 'C', 'p2', 'breast1', False, False),
    ('cerv_batch3', 'newdata', 'cerv', 'batch3', 'xenium', 'breast', 'D', 'p2', 'breast1', False, False),
]
SECTION_FIELDS = ('key', 'group', 'dataset_id', 'batch', 'assay', 'tissue', 'panel', 'donor', 'tumour',
                  'in_dictionary', 'training')
DATASET_NAMES = {'900': 'fx900-4b', '901': 'fx901-2b', '902': 'fx902-2b'}

# The metatoken category of the campaign plan (ablation_plan.yaml): variant -> (category, label, overrides)
VARIANTS = {
    'base': ('base', 'Cell Graph (Combined) | MLP | Rank | 64 | 0.6 | No Norm', {}),
    'no_metatk': ('metatoken', 'No Metatoken', {'meta.special_tokens': []}),
    'metatoken_dropout': ('metatoken', 'Metatoken Dropout', {'mask.special_token_pad_ratio': 0.5}),
}
# Plan training options and the campaign schedule (datasets/corpus_sub0p1pct.env) set in every run config
TRAINING_OPTIONS = {'mask.pad_masks_to_batch_max': True}
SCHEDULES = {
    'campaign': {'optimization.start_lr': 1.0e-06, 'optimization.lr': 6.0e-05, 'optimization.final_lr': 1.0e-06,
                 'optimization.ema': [0.9995, 1.0]},
    # --train_epochs with a few dozen steps: with the campaign's EMA 0.9995 the target encoder (which infer() reads)
    # stays at its init, so base and metatoken_dropout would give the same embeddings; this schedule lets them diverge
    'fast': {'optimization.start_lr': 1.0e-04, 'optimization.lr': 1.0e-03, 'optimization.final_lr': 1.0e-04,
             'optimization.ema': [0.9, 1.0]},
}
# The tiny model (the campaign: enc_emb_dim 768, pred_emb_dim 768, 8 heads; enc_depth 3 kept)
TINY_MODEL = {'meta.enc_emb_dim': 16, 'meta.pred_emb_dim': 8, 'meta.num_heads': 2}
MANIFEST_COLUMNS = ['index', 'run_id', 'run_name', 'variant', 'category', 'label', 'replicate', 'seed',
                    'code_version', 'config_file_path', 'run_folder_path', 'eval_folder_path', 'source']
CODE_VERSION = 'f025864e (eval code; local metatoken fixture)'


def set_key(config: dict, dotted_key: str, value):
    node = config
    *parents, last = dotted_key.split('.')
    for part in parents:
        node = node.setdefault(part, {})
    node[last] = copy.deepcopy(value)


def sections() -> list:
    return [dict(zip(SECTION_FIELDS, s)) for s in SECTIONS]


def file_md5(path) -> str:
    digest = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


# ----------------------------------------------------------------------------------------------------------------
# Token dictionary, norm factors, silver files
# ----------------------------------------------------------------------------------------------------------------

def make_token_dict() -> dict:
    token_dict = {'<pad>': 0, '<mask>': 1}
    for i in range(N_CLS):
        token_dict[f'<cls_{i}>'] = len(token_dict)
    for key in ('spt_species', 'spt_tissue', 'spt_assay', 'spt_gene_panel', 'spt_batch'):
        token_dict[key] = len(token_dict)
    assert token_dict['spt_batch'] == 106
    for gene in GENES:
        token_dict[gene] = len(token_dict)
    spv = ['spv_homo_sapiens', 'spv_skin', 'spv_lung', 'spv_breast', 'spv_xenium', 'spv_cosmx']
    spv += [f'spv_gene_panel{size}' for size in sorted({len(PANELS[s['panel']]) for s in sections()
                                                         if s['in_dictionary']})]
    batch_keys = [f"spv_{s['key']}" for s in sections() if s['in_dictionary']]
    # Values start at 2 + N_CLS; filler batch keys move the fixture's batch keys to the end of the table
    n_filler = (N_TABLE_ROWS - 1) - (2 + N_CLS + len(spv) + len(batch_keys) - 1)
    spv += [f'spv_{FILLER_DATASET}_batch{k}' for k in range(n_filler)] + batch_keys
    for key in spv:
        token_dict[key] = len(token_dict)
    for i in range(N_DUMMY):
        token_dict[f'dummy_{i}'] = len(token_dict)
    return token_dict


def spv_offset(token_dict: dict) -> int:
    """S = min(spv id) - 2 - n_cls: value = token id - S (cell_tokenizers._special_token_values)."""
    spv_ids = [i for k, i in token_dict.items() if k.startswith('spv_')]
    return min(spv_ids) - 2 - sum(1 for k in token_dict if 'cls' in k)


def max_batch_special_value(token_dict: dict) -> int:
    """As corpus_ablation_utils.max_batch_special_value (review/minicorpus)."""
    batch_ids = [i for k, i in token_dict.items() if k.startswith('spv_') and k.split('_')[-1].startswith('batch')]
    return max(batch_ids) - spv_offset(token_dict)


def simulate_section(index: int, section: dict, rng_root: int = 0):
    """Raw counts of one section: 4 cell types in spatial stripes, gene x section effects, a cosmx platform effect."""
    import anndata as ad
    import scipy.sparse as sp
    from scipy.spatial import cKDTree

    rng = np.random.default_rng([rng_root, index])
    platform_rng = np.random.default_rng([rng_root, 999 if section['assay'] == 'cosmx' else 998])
    nx, ny = GRID
    xs, ys = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij')
    coords = np.stack([xs.ravel(), ys.ravel()], 1) * SPACING_UM + rng.normal(0, 3.0, (nx * ny, 2))
    n_cells = len(coords)
    # Dominant type by stripe of x (shifted per section), 75 % dominant
    stripe = ((xs.ravel() + index) // max(1, nx // len(CELL_TYPES))) % len(CELL_TYPES)
    types_ = np.where(rng.random(n_cells) < 0.75, stripe, rng.integers(0, len(CELL_TYPES), n_cells))
    rates = np.full((len(CELL_TYPES), N_GENES), 0.25)
    for k in range(len(CELL_TYPES)):
        rates[k, k * N_MARKERS:(k + 1) * N_MARKERS] = 3.0
    rates[:, 48:] *= np.random.default_rng(7).lognormal(0, 0.5, N_GENES - 48)  # fixed background profile
    section_effect = rng.lognormal(0, 0.3, N_GENES)
    platform_effect = platform_rng.lognormal(0, 0.6, N_GENES)
    size = rng.lognormal(0, 0.25, n_cells)
    genes = PANELS[section['panel']]
    lam = rates[types_][:, genes] * section_effect[genes] * platform_effect[genes] * size[:, None]
    counts = rng.poisson(lam).astype(np.float32)
    empty = counts.sum(1) == 0
    counts[np.where(empty)[0], rng.integers(0, len(genes), int(empty.sum()))] = 1.0
    # Niche: dominant type among the 10 nearest cells (the cell included)
    _, nn = cKDTree(coords).query(coords, k=10)
    comp = np.stack([(types_[nn] == k).mean(1) for k in range(len(CELL_TYPES))], 1)
    niche = np.array([f'niche_{CELL_TYPES[k]}' for k in comp.argmax(1)])

    adata = ad.AnnData(X=sp.csr_matrix(counts))
    adata.var_names = [SYMBOLS[g] for g in genes]
    adata.var['ensembl_id'] = [GENES[g] for g in genes]
    cell_ids = [f"{section['dataset_id']}_{section['batch']}_{c}" for c in range(n_cells)]
    adata.obs_names = cell_ids
    adata.obs['cell_id'] = cell_ids
    adata.obs['cell_type'] = [CELL_TYPES[k] for k in types_]
    adata.obs['niche_type'] = niche
    for key in ('donor', 'panel', 'assay', 'tumour'):
        adata.obs[key] = section[key]
    adata.obs['section'] = section['key']
    for key in ('cell_type', 'niche_type', 'donor', 'panel', 'assay', 'tumour', 'section'):
        adata.obs[key] = adata.obs[key].astype('category')
    adata.obsm['spatial'] = coords.astype(np.float64)
    adata.uns.update(dataset_id=section['dataset_id'], batch=section['batch'], assay=section['assay'],
                     species='homo_sapiens', tissue=section['tissue'])
    return adata


def write_norm_factors(adatas: dict, path: Path):
    """mean, nonzero_mean and tie_break_mean of the raw counts of the training cells (all 96 genes)."""
    total = np.zeros(N_GENES)
    nonzero = np.zeros(N_GENES)
    n_cells = 0
    for key, adata in adatas.items():
        if not key.startswith('900_'):
            continue
        cols = [GENES.index(g) for g in adata.var['ensembl_id']]
        x = adata.X.toarray()
        total[cols] += x.sum(0)
        nonzero[cols] += (x > 0).sum(0)
        n_cells += x.shape[0]
    mean = total / n_cells
    nz_mean = np.divide(total, nonzero, out=np.zeros(N_GENES), where=nonzero > 0)
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['gene_id', 'mean', 'nonzero_mean', 'tie_break_mean'])
        for gene, m, nzm in zip(GENES, mean, nz_mean):
            writer.writerow([gene, f'{m:.6g}', f'{nzm:.6g}', f'{m:.6g}'])


# ----------------------------------------------------------------------------------------------------------------
# Tokenization (corpus settings, tokenize_corpus_eval_data.lsf / cell-graph-tokenizer_xhl1020-1-16b_1p.yaml)
# ----------------------------------------------------------------------------------------------------------------

def tokenizer_settings(token_dict_path: Path, norm_factor_path: Path, include_special_tokens: bool) -> dict:
    return dict(
        nproc=1, processing_mode='sequential', model_input_size=MODEL_INPUT_SIZE, n_neighs=N_NEIGHS,
        include_zero_expr_genes=False, radius=None, delaunay=False,
        rank_cell_norm_method=None, rank_gene_norm_method=None, rank_count_norm_method=None,
        count_cell_norm_method=None, count_gene_norm_method=None, count_count_norm_method='shifted_log',
        norm_factor_file_path=str(norm_factor_path), pf_targets_file_path=None,
        token_dictionary_file_path=str(token_dict_path), include_special_tokens=include_special_tokens,
        special_tokens=None, stream_per_file=True, stable_rank_ties=True, rank_tie_break_norm_factor='tie_break_mean',
        eliminate_stored_zeros=True, storage_format='compact', pad_empty_neighbors=True)


def tokenize(out: Path, silver_folder: Path, name: str, include_special_tokens: bool) -> Path:
    from terra.tokenizers import CellGraphTokenizer

    tokenizer = CellGraphTokenizer(**tokenizer_settings(out / 'token_dictionary.pkl', out / 'norm_factors.csv',
                                                        include_special_tokens))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)
        tokenizer.tokenize_data(silver_folder, out / 'gold', name, use_generator=True,
                                cache_directory_path=str(out / 'cache' / name))
    shutil.rmtree(out / 'cache' / name, ignore_errors=True)
    return out / 'gold' / f'{name}.dataset'


# ----------------------------------------------------------------------------------------------------------------
# Training subset (index rows) and its composition
# ----------------------------------------------------------------------------------------------------------------

def write_subset(out: Path, corpus_path: Path, token_dict: dict) -> dict:
    """TERRA's precomputed training split of the index rows (the even cell numbers of every training section) with
    the held-out sections as excluded_batch_ids, and the composition table of the subset (as subsample_train_split.py
    writes them: a comment line, then section, dataset_id, assay, species, tissue, panel_size, batch_value_ok,
    N_parent, n, n_over_N, rule)."""
    from datasets import load_from_disk
    from terra.datasets.utils import save_precomputed_split

    corpus = load_from_disk(str(corpus_path))
    cell_ids = corpus['cell_id']
    by_section = {s['key']: s for s in sections()}
    index_rows, counts = [], {}
    for row, cell_id in enumerate(cell_ids):
        section = '_'.join(cell_id.split('_')[:2])
        if by_section[section]['training']:
            counts.setdefault(section, [0, 0])[0] += 1
            if int(cell_id.split('_')[2]) % 2 == 0:
                index_rows.append(row)
                counts[section][1] += 1
    heldout = sorted(s['key'] for s in sections() if s['group'] == 'corpus' and not s['training'])
    folder = out / 'tokenizer'
    folder.mkdir(parents=True, exist_ok=True)
    split_path = folder / f'{CORPUS_NAME}_precomputed_split_train_{SUBSET_TAG}.pkl'
    save_precomputed_split(corpus, index_rows, str(split_path), excluded_batch_ids=heldout)
    composition_path = folder / f'{CORPUS_NAME}_subsample_train_{SUBSET_TAG}_composition.tsv'
    columns = ['section', 'dataset_id', 'assay', 'species', 'tissue', 'panel_size', 'batch_value_ok', 'N_parent', 'n',
               'n_over_N', 'rule']
    with open(composition_path, 'w') as f:
        f.write(f'# {split_path.name}.json: train_{SUBSET_TAG} of {CORPUS_NAME} (metatoken fixture)\n')
        f.write('\t'.join(columns) + '\n')
        for section, (n_parent, n) in sorted(counts.items()):
            s = by_section[section]
            f.write('\t'.join(map(str, [section, s['dataset_id'], s['assay'], 'homo_sapiens', s['tissue'],
                                        len(PANELS[s['panel']]), 'true', n_parent, n, f'{n / n_parent:.6f}',
                                        'even cell numbers'])) + '\n')
    return {'split': str(split_path), 'composition': str(composition_path), 'n_index_rows': len(index_rows),
            'excluded_batch_ids': heldout, 'index_cells': {k: v[1] for k, v in counts.items()}}


# ----------------------------------------------------------------------------------------------------------------
# Run configs and checkpoints
# ----------------------------------------------------------------------------------------------------------------

def run_config(base_config: dict, out: Path, variant: str, replicate: int, token_dict: dict, epochs: int,
               subset_split: str, schedule: str = 'campaign') -> dict:
    """The campaign's run config (generate_corpus_ablation_runs.make_run_config) for the fixture's corpus."""
    config = copy.deepcopy(base_config)
    data = config['data']
    data.update({
        'dataset_name': CORPUS_NAME, 'tokenizer_type': 'cell_graph',
        'model_input_size': MODEL_INPUT_SIZE, 'n_neighs': N_NEIGHS, 'tokenized_seq_len_cell': TOKENIZED_SEQ_LEN_CELL,
        'truncate_neighbors': True,
        'rank_cell_norm_method': None, 'rank_gene_norm_method': None, 'rank_count_norm_method': None,
        'count_cell_norm_method': None, 'count_gene_norm_method': None, 'count_count_norm_method': 'shifted_log',
        'stable_rank_ties': True, 'rank_tie_break_norm_factor': 'tie_break_mean', 'eliminate_stored_zeros': True,
        'pad_empty_neighbors': True, 'zero_expr_from_raw_counts': False, 'gcrd_basis_target_read_depth': 153.4768,
        'gcrd_target_read_depth_per_gene': 0.0487, 'seurat_loess_span': 0.75,
        'raw_data_folder_path': str(out / 'silver' / 'corpus'),
        'tokenized_data_folder_path': str(out / 'gold' / f'{CORPUS_NAME}.dataset'),
        'val_batch_ids': None, 'test_batch_ids': None,
        'token_dict_folder_path': str(out / 'token_dictionary.pkl'),
        'norm_factor_file_path': str(out / 'norm_factors.csv'),
        'precomputed_split': subset_split, 'precomputed_n_nonzero_tokens': None,
        'n_segments': N_SEGMENTS, 'seq_len_cell': SEQ_LEN_CELL, 'seq_len_neighborhood': (N_SEGMENTS - 1) * SEQ_LEN_CELL,
        'batch_size': 16, 'num_workers': 0, 'pin_memory': False,
        # As the campaign: the smallest table that holds every batch value (n_special_values >= max value - 1)
        'n_special_values': max_batch_special_value(token_dict) - 1,
        'vocab_size': len(token_dict)})
    config['optimization']['epochs'] = max(epochs, 1)
    config['optimization']['warmup'] = 0
    for key, value in {**SCHEDULES[schedule], **TINY_MODEL}.items():
        set_key(config, key, value)
    config['state'].update({'folder_path': None, 'load_checkpoint': True, 'read_checkpoint': 'terra-latest.pth.tar',
                            'checkpoint_freq': max(epochs, 1) + 1, 'write_tag': 'terra'})
    config['seed'] = 1000 * replicate
    config['code_version'] = CODE_VERSION
    for key, value in TRAINING_OPTIONS.items():
        set_key(config, key, value)
    for key, value in VARIANTS[variant][2].items():
        set_key(config, key, value)
    return config


def config_hash(config: dict) -> str:
    import yaml
    return hashlib.sha1(yaml.dump(config, sort_keys=True).encode()).hexdigest()[:8]


def init_seed(config: dict, variant: str) -> int:
    """Seed of a random-init model: the run's seed (1000 x replicate) + an offset per variant (without it base and
    metatoken_dropout, which differ only in the pad ratio, would get identical weights)."""
    return int(config['seed']) + 17 * list(VARIANTS).index(variant)


def write_random_init_run(config: dict, run_folder: Path, seed: int):
    """params.yaml + terra-latest.pth.tar of a random-init model (no optimizer state)."""
    import torch
    import yaml
    from terra.tokenizers.params import reconcile_tokenizer_params
    from terra.utils.helper import init_model_from_config

    with open(config['data']['token_dict_folder_path'], 'rb') as f:
        token_dict = pickle.load(f)
    reconcile_tokenizer_params(config['data'])
    torch.manual_seed(seed)
    encoder, predictor = init_model_from_config(config, token_dict, 'cpu')
    generator = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for module in (encoder, predictor):
            for param in module.parameters():
                param.add_(0.1 * torch.randn(param.shape, generator=generator))
    target_encoder = copy.deepcopy(encoder)
    run_folder.mkdir(parents=True, exist_ok=True)
    with open(run_folder / 'params.yaml', 'w') as f:
        yaml.dump(config, f)
    shutil.copyfile(config['data']['norm_factor_file_path'], run_folder / 'norm_factors.csv')
    # As train() saves: encoder / predictor wrapped in DDP ('module.' keys), target_encoder deep-copied before the
    # DDP wrap (no prefix)
    torch.save({'encoder': {f'module.{k}': v for k, v in encoder.state_dict().items()},
                'predictor': {f'module.{k}': v for k, v in predictor.state_dict().items()},
                'target_encoder': target_encoder.state_dict(),
                'opt': None, 'scaler': None, 'epoch': 0, 'zero_epoch_tracking': True, 'loss': float('nan'),
                'batch_size': config['data']['batch_size'], 'world_size': 1, 'lr': config['optimization']['lr'],
                'rng_state': None},
               run_folder / 'terra-latest.pth.tar')


class _TrainContext:
    """TERRA's train() on CPU: a 1-process gloo group, DDP without device ids, wandb as a no-op namespace
    (as tests/test_training/test_train_loop.py does)."""

    def __init__(self, folder: Path):
        self.folder = folder

    def __enter__(self):
        import importlib

        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel

        self.train_module = importlib.import_module('terra.training.train')
        self._ddp = self.train_module.DistributedDataParallel
        self.train_module.DistributedDataParallel = lambda module, **kw: DistributedDataParallel(
            module, **{k: v for k, v in kw.items() if k not in ('device_ids', 'output_device')})
        self._wandb = sys.modules.get('wandb')
        sys.modules['wandb'] = types.SimpleNamespace(log=lambda payload, **kw: None)
        self.folder.mkdir(parents=True, exist_ok=True)
        pg_file = self.folder / 'gloo_pg'
        if pg_file.exists():
            pg_file.unlink()
        dist.init_process_group('gloo', init_method=f'file://{pg_file}', rank=0, world_size=1)
        return self

    def __exit__(self, *exc):
        import torch.distributed as dist
        dist.destroy_process_group()
        self.train_module.DistributedDataParallel = self._ddp
        if self._wandb is None:
            sys.modules.pop('wandb', None)
        else:
            sys.modules['wandb'] = self._wandb
        (self.folder / 'gloo_pg').unlink(missing_ok=True)
        return False


def write_trained_run(config: dict, run_folder: Path, context: _TrainContext):
    """TERRA's train() writes params.yaml, norm_factors.csv and terra-latest.pth.tar into run_folder."""
    from terra.datasets import prepare_dataset

    config = copy.deepcopy(config)
    # No training-gene list, as the campaign's runs (TERRA 3a620d7 had no training-gene lists)
    config['data']['derive_training_genes'] = False
    config['state']['load_checkpoint'] = False
    config['state']['read_checkpoint'] = None
    config['state']['folder_path'] = str(run_folder)
    train_dataset, _, _ = prepare_dataset(config, train_mode=True)
    run_folder.mkdir(parents=True, exist_ok=True)
    context.train_module.train(config, train_dataset=train_dataset, save_folder_path=str(run_folder),
                               LOCAL_RANK=0, WORLD_RANK=0)
    if not (run_folder / 'terra-latest.pth.tar').exists():
        raise RuntimeError(f'train() wrote no terra-latest.pth.tar into {run_folder}')


def trained_rows(checkpoint_path: Path):
    """Rows of the target encoder's special_value_embed with optimizer state (exp_avg_sq > 0)."""
    import torch
    ck = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    weights = [v for k, v in ck['target_encoder'].items() if k.endswith('special_value_embed.weight')]
    if not weights:
        return None, None
    if not ck.get('opt'):
        return int(weights[0].shape[0]), None
    w = weights[0]
    states = [s['exp_avg_sq'] for s in ck['opt']['state'].values()
              if 'exp_avg_sq' in s and s['exp_avg_sq'].shape == w.shape]
    if not states:
        return int(w.shape[0]), []
    return int(w.shape[0]), [int(i) for i in np.where(states[0].float().sum(1).numpy() > 0)[0]]


# ----------------------------------------------------------------------------------------------------------------
# The fixture
# ----------------------------------------------------------------------------------------------------------------

def build_fixture(out: Path, train_epochs: int = 0, schedule: str | None = None, seeds=(1000, 2000, 3000),
                  variants=tuple(VARIANTS), base_config_path: Path = DEFAULT_BASE_CONFIG, force: bool = False,
                  log=print) -> dict:
    """Build the fixture into `out` (see the module docstring); returns fixture.json's record."""
    import yaml

    out = Path(out).resolve()
    if out.exists():
        if not force:
            raise FileExistsError(f'{out} exists; pass force to rebuild it.')
        shutil.rmtree(out)
    out.mkdir(parents=True)
    if any(int(seed) % 1000 for seed in seeds):
        raise ValueError('seeds must be multiples of 1000 (replicate r has seed 1000 * r).')
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        raise ValueError(f'unknown variants {unknown}; known: {list(VARIANTS)}')
    with open(base_config_path) as f:
        base_config = yaml.safe_load(f)
    schedule = schedule or ('fast' if train_epochs > 0 else 'campaign')

    import terra
    terra_src = Path(terra.__file__).resolve().parent.parent

    # Token dictionary, silver files (and the folder of links the runs read), norm factors
    token_dict = make_token_dict()
    with open(out / 'token_dictionary.pkl', 'wb') as f:
        pickle.dump(token_dict, f)
    records, adatas = sections(), {}
    for index, section in enumerate(records):
        adata = simulate_section(index, section)
        folder = (out / 'silver' / 'datasets' / section['dataset_id'] if section['group'] == 'corpus'
                  else out / 'silver' / 'newdata' / section['dataset_id'])
        folder.mkdir(parents=True, exist_ok=True)
        adata.write_h5ad(folder / f"{section['key']}.h5ad")
        adatas[section['key']] = adata
        section.update(n_cells=int(adata.n_obs), n_genes=int(adata.n_vars),
                       silver_path=str(folder / f"{section['key']}.h5ad"))
    links = out / 'silver' / 'corpus'
    links.mkdir(parents=True)
    for dataset_id in sorted({s['dataset_id'] for s in records if s['group'] == 'corpus'}):
        os.symlink(f'../datasets/{dataset_id}', links / dataset_id)
    os.symlink('../datasets/900', links / '900-copy')
    write_norm_factors(adatas, out / 'norm_factors.csv')

    # The corpus (training and held-out sections) and its training subset
    corpus_path = tokenize(out, out / 'silver' / 'datasets', CORPUS_NAME, True)
    subset = write_subset(out, corpus_path, token_dict)
    shutil.rmtree(out / 'cache', ignore_errors=True)
    offset = spv_offset(token_dict)
    values = {k: i - offset for k, i in token_dict.items() if k.startswith('spv_')}
    for section in records:
        section['batch_value'] = values.get(f"spv_{section['key']}")

    # Runs
    runs = []
    context = _TrainContext(out / 'runs') if train_epochs > 0 else None
    if context is not None:
        context.__enter__()
    try:
        for replicate in [int(s) // 1000 for s in seeds]:
            for variant in variants:
                config = run_config(base_config, out, variant, replicate, token_dict, train_epochs,
                                    subset['split'], schedule)
                run_id = f'{variant}_rep{replicate}_{config_hash(config)}'
                run_folder = out / 'runs' / run_id
                if context is None:
                    seed = init_seed(config, variant)
                    write_random_init_run(config, run_folder, seed)
                else:
                    seed = config['seed']
                    write_trained_run(config, run_folder, context)
                (run_folder / 'training_complete').write_text('trained (metatoken fixture)\n')
                n_rows, with_gradient = trained_rows(run_folder / 'terra-latest.pth.tar')
                category, label, _ = VARIANTS[variant]
                runs.append({'run_id': run_id, 'run_name': f'{variant}_rep{replicate}', 'variant': variant,
                             'category': category, 'label': label, 'replicate': replicate, 'seed': 1000 * replicate,
                             'init_seed': seed, 'special_tokens': config['meta']['special_tokens'],
                             'special_token_pad_ratio': config['mask'].get('special_token_pad_ratio', 0.0),
                             'run_folder_path': str(run_folder),
                             'checkpoint': str(run_folder / 'terra-latest.pth.tar'),
                             'special_value_embed_rows': n_rows, 'rows_with_gradient': with_gradient})
                log(f'run {run_id}: special_value_embed rows {n_rows}, rows with gradient '
                    f'{with_gradient if with_gradient is not None else "n/a (no optimizer state)"}')
    finally:
        if context is not None:
            context.__exit__(None, None, None)

    with open(out / 'manifest.tsv', 'w', newline='') as f:
        writer = csv.writer(f, delimiter='\t', lineterminator='\n')
        writer.writerow(MANIFEST_COLUMNS)
        for index, run in enumerate(runs, start=1):
            writer.writerow([index, run['run_id'], run['run_name'], run['variant'], run['category'], run['label'],
                             run['replicate'], run['seed'], CODE_VERSION,
                             str(out / 'configs' / f"{run['run_id']}.yaml"), run['run_folder_path'],
                             str(out / 'eval' / run['variant'] / run['run_id']), 'corpus'])
    record = {
        'description': 'Tiny synthetic fixture of the metatoken integration test (metatoken_fixture.py).',
        'terra_src': str(terra_src),
        'mode': 'random_init' if train_epochs == 0 else f'train() {train_epochs} epochs on CPU',
        'schedule': {'name': schedule, **SCHEDULES[schedule]},
        'token_dictionary': str(out / 'token_dictionary.pkl'), 'norm_factors': str(out / 'norm_factors.csv'),
        'spt_batch': token_dict['spt_batch'], 'spv_offset': offset,
        'special_values': {k: v for k, v in values.items() if not k.startswith(f'spv_{FILLER_DATASET}_')},
        'n_special_values': max_batch_special_value(token_dict) - 1,
        'special_value_embed_rows': max_batch_special_value(token_dict) + 1,
        'trained_batch_values': sorted(s['batch_value'] for s in records if s['training']),
        'heldout_batch_values': sorted(s['batch_value'] for s in records if s['in_dictionary'] and not s['training']),
        'layout': {'stored': f'{N_NEIGHS + 1} segments x {TOKENIZED_SEQ_LEN_CELL}',
                   'read': f'{N_SEGMENTS} segments x {SEQ_LEN_CELL}', 'model_input_size': MODEL_INPUT_SIZE},
        'corpus': str(corpus_path), 'silver': str(links), 'silver_files': str(out / 'silver' / 'datasets'),
        'newdata_silver': str(out / 'silver' / 'newdata'), 'subset': subset,
        'dataset_names': DATASET_NAMES, 'sections': records, 'runs': runs, 'manifest': str(out / 'manifest.tsv'),
    }
    with open(out / 'fixture.json', 'w') as f:
        json.dump(record, f, indent=1)
    log(f'fixture written to {out}: {len(records)} sections, {len(runs)} runs')
    return record


# ----------------------------------------------------------------------------------------------------------------
# The Cervilla-like dataset: borrowed, untrained held-out slots (spv_902_batch0/1), as the farm design
# ----------------------------------------------------------------------------------------------------------------

# k, section, source section, platform, tumour, panel, borrowed slot (batch id)
CERVILLA_LIKE = [(0, 'cosmx_lung1', 'cerv_batch0', 'cosmx', 'Lung', 'cosmx_ucc1000', '902_batch0'),
                 (1, 'xmt1_lung1', 'cerv_batch1', 'xmt1', 'Lung', 'xenium_mt377', '902_batch1')]
CERVILLA_LIKE_NAME = 'cervilla_like'
COSMX_UM_PER_PX = 0.12028


def build_cervilla_like(fixture: Path, log=print) -> dict:
    """The fixture's newdata sections cerv_batch0/1 (cosmx and xenium of tumour lung1) in the Cervilla silver
    convention (prepare_cervilla_data.py: cell ids '<slot>_<i>' of the borrowed slots, obs section, platform, panel,
    tumour, cell_class (with Unassigned), niche_class, fov_edge, in_shared_area; obsm spatial (CosMx: global px) and
    spatial_um), tokenized in the corpus layout with include_special_tokens True, with corpus_eval_provenance.json
    (silver md5s), corpus_eval_check.json and silver/<name>_sections.json (shared_area_applied, alignment_qc)."""
    import anndata as ad
    import pandas as pd

    fixture = Path(fixture).resolve()
    silver = fixture / 'silver' / CERVILLA_LIKE_NAME
    silver.mkdir(parents=True, exist_ok=True)
    entries = []
    for k, section, source, platform, tumour, panel, slot in CERVILLA_LIKE:
        src = ad.read_h5ad(fixture / 'silver' / 'newdata' / 'cerv' / f'{source}.h5ad')
        dataset_id, batch = slot.split('_')
        n = src.n_obs
        cell_ids = [f'{slot}_{i}' for i in range(n)]
        cell_type = src.obs['cell_type'].astype(str).to_numpy()
        cell_class = np.where(np.arange(n) % 7 == 3, 'Unassigned', np.char.add('class_', cell_type.astype('U')))
        niche = src.obs['niche_type'].astype(str).to_numpy()
        niche_class = np.where(np.arange(n) % 5 == 1, 'mixed', niche)
        um = np.asarray(src.obsm['spatial'], dtype=np.float64)
        obs = pd.DataFrame({
            'cell_id': cell_ids, 'original_cell_id': src.obs_names.astype(str), 'n_genes': np.asarray(
                (src.X > 0).sum(1)).ravel().astype(np.int64),
            'section': section, 'platform': platform, 'panel': panel, 'tumour': tumour,
            'cell_class': pd.Categorical(cell_class), 'niche_class': pd.Categorical(niche_class),
            'fov_edge': (um[:, 0] < 20.0) if platform == 'cosmx' else np.zeros(n, dtype=bool),
            'in_shared_area': um[:, 1] < 70.0}, index=cell_ids)
        adata = ad.AnnData(X=src.X.copy(), obs=obs, var=src.var.copy())
        adata.obsm['spatial'] = um / COSMX_UM_PER_PX if platform == 'cosmx' else um.copy()
        adata.obsm['spatial_um'] = um.copy()
        adata.uns.update(dataset_id=dataset_id, batch=batch, assay=src.uns['assay'], species='homo_sapiens',
                         tissue='lung', condition='lung_adenocarcinoma', section=section, platform=platform,
                         batch_slot_note='borrowed untrained held-out slot; never keep it without the hook')
        path = silver / f'{CERVILLA_LIKE_NAME}_{section}.h5ad'
        adata.write_h5ad(path)
        entries.append({'k': k, 'section': section, 'batch_slot': slot, 'silver_file': str(path),
                        'md5': file_md5(path), 'n_cells': int(n), 'n_genes': int(adata.n_vars),
                        'cell_class_counts': {str(a): int(b) for a, b in
                                              pd.Series(cell_class).value_counts().sort_index().items()},
                        'niche_class_counts': {str(a): int(b) for a, b in
                                               pd.Series(niche_class).value_counts().sort_index().items()},
                        'label_qc': 'synthetic'})
    dataset_path = tokenize(fixture, silver, CERVILLA_LIKE_NAME, True)
    shutil.rmtree(fixture / 'cache', ignore_errors=True)
    (dataset_path / 'corpus_eval_provenance.json').write_text(json.dumps(
        {'format': 'terra_corpus_eval_provenance_v1', 'silver_file_md5s': {Path(e['silver_file']).name: e['md5']
                                                                          for e in entries}}, indent=1) + '\n')
    (dataset_path / 'corpus_eval_check.json').write_text(json.dumps(
        {'format': 'terra_corpus_eval_check_v1', 'dataset': str(dataset_path), 'checks': ['a', 'b', 'c', 'e'],
         'note': 'metatoken fixture'}, indent=1) + '\n')
    sections_json = fixture / 'silver' / f'{CERVILLA_LIKE_NAME}_sections.json'
    sections_json.write_text(json.dumps({
        'format': 'terra_cervilla_sections_v1', 'sections': entries,
        'alignment_qc': {'Lung': {'xenium_cells_in_fovs': 40, 'cosmx_cells_in_fovs': 36, 'ratio': 1.11,
                                  'pass': True}},
        'shared_area_applied': True, 'label_genes': GENES[:8], 'label_constants': {'note': 'synthetic'},
        'markers': {}, 'overlap_check': {'file': '', 'n_flags': 0}, 'code': {}, 'inputs': {}}, indent=1) + '\n')
    log(f'Cervilla-like dataset {dataset_path} ({sum(e["n_cells"] for e in entries)} cells, slots '
        f'{[e["batch_slot"] for e in entries]})')
    return {'dataset': str(dataset_path), 'silver': str(silver), 'sections_json': str(sections_json),
            'sections': entries}


# ----------------------------------------------------------------------------------------------------------------
# Section tables and registry of the fixture
# ----------------------------------------------------------------------------------------------------------------

FIXTURE_REF_LIST = ['900_batch2', '900_batch3', '900_batch0']


def write_tsv(path: Path, rows: list):
    columns = list(rows[0])
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def write_fixture_testbeds(out: Path, registry_template: Path | None = None, status: str = 'registered',
                           gpu_model: str = 'NVIDIAL40S', check_rows: int = 16, caps: dict | None = None) -> Path:
    """Section tables of the fixture's cell sets (the committed tables' consumer columns) and a registry derived
    from the committed one (same cell sets, modes and contrasts; `status`, r1.ref_list, r1/inference.gpu_model and
    inference.check_rows of the fixture). `caps` overrides embed_cap per section. Returns the registry path."""
    import yaml

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    caps = caps or {}

    def cap(section, default):
        return int(caps.get(section, default))
    xhs1022 = [
        {'section': '901_batch0', 'dataset_id': 901, 'batch': 0, 'split': 'test', 'role': 'secondary',
         'embed_cap': cap('901_batch0', 1000), 'in_contrasts': 'xhs1022_tg1', 'donor': 'd1', 'disease': 'eczema',
         'state': 'Lesional', 'tech_group': 'TG1', 'tech_batch': 'run_A', 'panel': 'xenium_prime5k'},
        {'section': '901_batch1', 'dataset_id': 901, 'batch': 1, 'split': 'test', 'role': 'secondary',
         'embed_cap': cap('901_batch1', 5), 'in_contrasts': 'xhs1022_tg1', 'donor': 'd2', 'disease': 'eczema',
         'state': 'Lesional', 'tech_group': 'TG1', 'tech_batch': 'run_B', 'panel': 'xenium_prime5k'},
        {'section': '902_batch0', 'dataset_id': 902, 'batch': 0, 'split': 'test', 'role': 'reference',
         'embed_cap': cap('902_batch0', 3), 'in_contrasts': 'xhs1022_tg3', 'donor': 'd1', 'disease': 'eczema',
         'state': 'Lesional', 'tech_group': 'TG3', 'tech_batch': '902_batch0', 'panel': 'xenium_skin256'},
        {'section': '902_batch1', 'dataset_id': 902, 'batch': 1, 'split': 'test', 'role': 'excluded',
         'embed_cap': cap('902_batch1', 0), 'in_contrasts': '', 'donor': 'd2', 'disease': 'eczema',
         'state': 'validation', 'tech_group': '', 'tech_batch': '', 'panel': 'xenium_skin256'}]
    h2 = [
        {'section': s, 'dataset_id': int(s[:3]), 'batch': int(s[-1]), 'panel': panel, 'donor': donor,
         'timepoint': 'W12', 'split': 'test', 'role': 'primary', 'embed_cap': cap(s, 1000),
         'in_contrasts': 'h2_5k_vs_256,h2_5k_vs_256_celltype', 'match_token_section': match}
        for s, panel, donor, match in (('901_batch0', 'xenium_prime5k', 'd1', 'REF_b'),
                                       ('901_batch1', 'xenium_prime5k', 'd2', 'REF_b'),
                                       ('902_batch0', 'xenium_skin256', 'd1', '900_batch1'),
                                       ('902_batch1', 'xenium_skin256', 'd2', '900_batch0'))]
    town = [
        {'section': s, 'dataset_id': 900, 'batch': int(s[-1]), 'panel': 'xenium_prime5k', 'donor': donor,
         'state': state, 'split': 'train', 'role': role, 'embed_cap': cap(s, default), 'in_contrasts': contrasts,
         'pair_id': pair, 'swap_token_section': swap, 'in_published_object': 'yes'}
        for s, donor, state, role, default, contrasts, pair, swap in (
            ('900_batch0', 'd1', 'NL', 'pair', 1000, 'town_pairs', 'NL_d1', '900_batch1'),
            ('900_batch1', 'd2', 'NL', 'pair', 1000, 'town_pairs', 'NL_d1', '900_batch0'),
            ('900_batch2', 'd3', 'D3', 'primary', 8, '', '', '900_batch3'),
            ('900_batch3', 'd4', 'D14', 'secondary', 8, '', '', '900_batch2'))]
    refs = [{'section': s, 'dataset_id': 900, 'batch': int(s[-1]), 'split': 'train', 'role': 'target',
             'embed_cap': 0, 'in_contrasts': '', 'ref_preference': i + 1, 'match_role': '', 'exclusion_reason': ''}
            for i, s in enumerate(FIXTURE_REF_LIST)]
    labels = [{'dataset_id': int(d), 'dataset_name': name, 'niche_key': 'niche_type', 'cell_type_key': 'cell_type'}
              for d, name in DATASET_NAMES.items()]
    cervilla = [
        {'k': k, 'section': section, 'platform': platform, 'tumour': tumour, 'uns_dataset_id': slot.split('_')[0],
         'uns_batch': slot.split('_')[1], 'borrowed_slot': f'spv_{slot}', 'batch_id': slot, 'panel': panel,
         'role': 'primary', 'embed_cap': cap(section, 1000), 'match_token_section': match,
         'in_contrasts': 'cervilla_cosmx_vs_mt'}
        for (k, section, _, platform, tumour, panel, slot), match in zip(CERVILLA_LIKE, ('900_batch2', '900_batch3'))]
    for name, rows in (('xhs1022_sections', xhs1022), ('h2_sections', h2), ('town_sections', town),
                       ('ref_candidates', refs), ('dataset_label_keys', labels), ('cervilla_sections', cervilla)):
        write_tsv(out / f'{name}.tsv', rows)
    template = Path(registry_template or TESTBEDS_FOLDER / 'registry.yaml')
    registry = yaml.safe_load(template.read_text())
    registry['status'] = status
    registry['inference']['gpu_model'] = gpu_model
    registry['inference']['check_rows'] = int(check_rows)
    registry['r1'] = {'ref_list': list(FIXTURE_REF_LIST), 'gpu_model': gpu_model} if status != 'draft' else {}
    path = out / 'registry.yaml'
    path.write_text(yaml.safe_dump(registry, sort_keys=False))
    return path


# ----------------------------------------------------------------------------------------------------------------
# A miniature farm tree for metatoken_farm_checks.py (port of the testbeds scout's make_fakes.py)
# ----------------------------------------------------------------------------------------------------------------

FAKE_CORPUS = 'hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_16_8704'
FAKE_TERRA_COMMIT = 'f025864ed030338767e6261f46f663baf6355010'
FAKE_DIM = 16
FAKE_DATASET_FOLDERS = {1000: ['xhs1000-39b_1p'], 1009: ['xhs1009-17b_1p'], 1010: ['xhs1010-26b_1p'],
                        1011: ['xhs1011-22b_1p'], 1022: ['xhs1022-1-55b_1p', 'xhs1022-2-55b_1p', 'xhs1022-3-55b_1p']}
FAKE_N_BATCHES = {1000: 39, 1009: 17, 1010: 26, 1011: 22, 1022: 55}
# other corpus datasets (Cervilla MATCH candidates and noise; synthetic ids): id -> (assay, tissue, panel, batches,
# training batches)
FAKE_OTHER = {59: ('cosmx', 'lung', 960, 8, (2, 3)), 36: ('xenium', 'skin', 377, 2, (0, 1)),
              3901: ('xenium', 'breast', 380, 4, (0, 1, 2, 3)), 3902: ('xenium', 'lung', 5001, 2, (0, 1)),
              3903: ('cosmx', 'colon', 1000, 2, (0, 1)), 1020: ('xenium', 'lung', 343, 9, tuple(range(9)))}
FAKE_NICHE_NAMES = ['Epidermis', 'Dermis', 'Vascular', 'Immune', 'Follicle', 'Adipose', 'Gland']
FAKE_NICHE_256_ONLY = ['Keratinocyte_256']
FAKE_NICHE12 = [f'N{i}' for i in range(1, 12)] + ['Dermis']
FAKE_NICHE19 = [f'niche19_{i}' for i in range(1, 18)] + ['Epidermis', 'Immune']
FAKE_VARIANTS = (('base', 'base', ['batch'], 0.0), ('no_metatk', 'metatoken', [], 0.0),
                 ('metatoken_dropout', 'metatoken', ['batch'], 0.5))
# The faults --faults plants (one per check; metatoken_farm_checks.py must catch every one)
FAKE_FAULTS = {
    'terra': 'TERRA_COMMIT of the export is another commit',
    'runs': 'metatoken_dropout rep3 trained with pad ratio 0.0; no_metatk rep2 with count_encoding value_bins',
    'dictionaries': 'the /nfs evaluation dictionary swaps the values of spv_1009_batch3 and spv_1009_batch4',
    'composition': 'batch_value_ok false for 1011_batch2',
    'tokens': 'the H1 row 1022_batch5 is trained in base rep2',
    'borrow': 'the borrowed slot 1022_batch40 is trained in metatoken_dropout rep1',
    'labels': 'the silver sample name of 1000_batch2 differs from the table',
    'rows': '1009_batch3 stores the value of 1009_batch4',
    'regions': 'the H2 primary section 1009_batch0 holds a second acquisition region in its frame, the H2 primary '
               '1000_batch6 a second Xenium output that only its repeated cell ids show, and the H2 primary '
               '1000_batch16 every row twice (with the other cases of FAKE_REGION_SCENARIOS)',
}
# The cases of the regions check (P0-13) planted in the faults tree: section -> (kind, expected outcome). The silver
# obs names follow the Xenium output folder (<cell id>_output-XETG<n>__<slide>__<region>__<date>__<time>), except
# xhs1000's '<cell id>_<sample>' (no output folder, as the farm's bronze object); every file carries original_cell_id
# (Xenium-like ids, numbered from the start in every output) and the acquisition columns of the farm's silver files
# (xhs1000/1010/1011: xenium_id, Xenium slide number, Xenium region number2, one value per sample like a sample sheet;
# xhs1009: slide_id, section_id, slide_and_section_id and an anatomical-like slide hint `region`). Every tissue is a
# fake_tissue layout (cells never nearly coincide), so close pairs come from overlays only
FAKE_REGION_SCENARIOS = {
    '1022_batch30': ('overlay', 'INFO since R1 (amendment B2 excluded it; a WARN with a proposal while it was the TG4 '
                                'reference of R0): a region of another slide in its frame (the farm defect); cells on '
                                'a grid (distance ties) and 5 rows at the position of another region\'s cells '
                                '(duplicated rows below 1 %: INFO); close pairs corroborate'),
    '1009_batch0': ('overlay', 'FAIL: H2 primary with a second region (slide_id, section_id, obs_names); close pairs '
                               'corroborate'),
    '1000_batch5': ('overlay_columns', 'WARN: T-own primary (SWAP token of 1000_batch18) whose obs names lack XETG: '
                                       'two regions by Xenium slide number + Xenium region number2'),
    '1000_batch6': ('dup_ids', 'FAIL: H2 primary holding a second Xenium output in its frame with the same sample-sheet '
                               'values: only the repeated cell ids show it (as the 11 xhs1000 samples with duplicate '
                               'obs names in the bronze object); close pairs corroborate'),
    '1000_batch10': ('interleaved', 'WARN verify (no proposal), close pairs do NOT corroborate: T-own primary holding '
                                    'two outputs side by side, each numbering its cells from the start, their rows '
                                    'interleaved in the file: the copies of an id fall into copy 1 / copy 2 by the row '
                                    'order, so the copy groups mix both outputs and look overlaid, but none of their '
                                    '600 mixed cells has a close pair'),
    '1000_batch20': ('hidden_overlay', 'WARN geometry alone (verify, no exclusion proposal): T-own primary holding a '
                                       'second output overlaid under the same sample-sheet values whose cell ids do '
                                       'not repeat (another suffix): no metadata key shows it, the close pairs do'),
    '1000_batch22': ('dup_rows', 'INFO: h2 descriptive (embed_cap 0) with 200 duplicated rows (copies at the same '
                                 'position: 25 % of its rows; no overlay, no close pairs)'),
    '1000_batch15': ('dup_rows_few', 'INFO, no FAIL: H2 primary with 3 duplicated rows (0.5 % of its rows, below 1 %)'),
    '1000_batch16': ('sheet_join', 'FAIL duplicated rows (not an overlay): H2 primary whose every row is written '
                                   'twice, the second copy with the sheet values of another region (a per-cell '
                                   'join)'),
    '1000_batch3': ('ids_apart', 'WARN verify: H2 primary holding a second output side by side, half of its ids '
                                 'repeating ids of the first (copy groups apart, a third of the cells): verify that '
                                 'both outputs belong to the sample'),
    '1000_batch32': ('ids_apart', 'clean: a second output side by side, half of its ids repeating ids of the first '
                                  '(copy groups apart: INFO repeated cell ids; close pairs at the baseline)'),
    '1000_batch0': ('patch', 'WARN verify: H2 primary of 6,000 cells with a second output of 150 cells (same sheet '
                             'values, ids not repeating) over one part: below the whole-section close-share floor, a '
                             'cluster of close pairs'),
    '1000_batch12': ('partial', 'WARN with proposal: T-own primary with a second region (other sheet values) in a '
                                'frame offset by most of its width: core-box overlap below 0.3, but the cells where '
                                'the regions mix sit on cells of the other region: a partial overlay'),
    '1009_batch3': ('touch', 'clean: H2 primary whose two section_id values touch edge to edge (border contact, INFO)'),
    '1010_batch6': ('dense', 'clean: a real tissue at 0.6 of the usual spacing (no overlay): comparable, no outlier'),
    '1010_batch11': ('conflict', 'WARN verify: town secondary whose obs names show one output while xenium_id splits '
                                 'its cells into two interleaved values: a metadata conflict, not an overlay'),
    '1011_batch20': ('overlay', 'INFO: a section without a testbed role'),
    '1022_batch50': ('overlay', 'INFO: an excluded validation section (embed_cap 0, no contrast)'),
    '1022_batch26': ('pieces', 'clean: one region, two tissue pieces far apart'),
    '1022_batch24': ('names_apart', 'clean: TG4 reference holding two outputs side by side (two output folders), each '
                                    'numbering its cells from the start, rows interleaved: their ids repeat only '
                                    'across the folders (no copy groups within one), no overlay'),
    '1022_batch4': ('pixels', 'WARN verify: xhs1022 descriptive whose coordinates are in another unit (x 4.7): close '
                              'pairs not comparable'),
    '1009_batch2': ('disjoint', 'clean: two section_id values side by side, apart (2 regions)'),
    '1022_batch23': ('strays', 'clean: 2 stray cells named after another region (INFO strays)'),
    '1010_batch5': ('no_key_overlay', 'WARN unauditable: obs names without XETG, no acquisition column; a second '
                                      'tissue overlaid (its ids continue the first): a geometry outlier, INFO (no '
                                      'testbed role)'),
}


def _read_tsv(path):
    with open(path, newline='') as fh:
        return list(csv.DictReader(fh, delimiter='\t'))


def fake_xenium_id(i: int) -> str:
    """A Xenium-like cell id ('aaaabikm-1': 8 letters a-p encoding i, then '-1'). Every output numbers its cells from
    the start, so two outputs filed under one section repeat ids."""
    return ''.join('abcdefghijklmnop'[(i >> (4 * k)) & 15] for k in range(7, -1, -1)) + '-1'


def fake_tissue(u, box=(0.0, 5000.0, 0.0, 5000.0), jitter=0.25, angle=0.0) -> np.ndarray:
    """The cell centroids of one tissue: a square lattice filling the box [x0, x1, y0, y1] row by row (cell i in row
    i // columns), every cell moved by up to `jitter` x the lattice constant on each axis by the uniform draws u (an
    (n, 2) array in [0, 1): the caller's random stream), then turned by `angle` (radians) about the box centre, rounded
    to 0.01. As real nuclei, no two cells come closer than (1 - 2 x jitter) x the constant, and the distances do not tie
    (a uniform scatter would give many cells a near-coincident neighbour, as an overlay does)."""
    u = np.asarray(u, dtype=float)
    n = len(u)
    x0, x1, y0, y1 = box
    columns = max(1, int(np.ceil(np.sqrt(n * (x1 - x0) / (y1 - y0)))))
    rows = max(1, int(np.ceil(n / columns)))
    ax, ay = (x1 - x0) / columns, (y1 - y0) / rows
    i = np.arange(n)
    xy = np.column_stack([x0 + (i % columns + 0.5) * ax, y0 + (i // columns + 0.5) * ay])
    xy = xy + (u - 0.5) * 2 * jitter * min(ax, ay)
    if angle:
        centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        xy = (xy - centre) @ turn.T + centre
    return xy.round(2)


def fake_token_dictionary() -> dict:
    td = {'<pad>': 0, '<mask>': 1}
    for i in range(N_CLS):
        td[f'<cls_{i}>'] = 2 + i
    for i, name in enumerate(('spt_gene_panel', 'spt_assay', 'spt_species', 'spt_tissue', 'spt_batch')):
        td[name] = 102 + i
    for i in range(300):
        td[f'ENSG{i:011d}'] = len(td)
    spv = ['spv_xenium', 'spv_cosmx', 'spv_merfish', 'spv_homo_sapiens'] + [
        f'spv_gene_panel{p}' for p in sorted({5001, 256} | {o[2] for o in FAKE_OTHER.values()})] + [
        f'spv_{t}' for t in ('skin', 'lung', 'breast', 'colon')]
    batch = []
    for d, n in FAKE_N_BATCHES.items():
        batch += [f'spv_{d}_batch{b}' for b in range(n)]
    for d, (_, _, _, n, _) in FAKE_OTHER.items():
        batch += [f'spv_{d}_batch{b}' for b in range(n)]
    n_filler = (N_TABLE_ROWS - 1) - (2 + N_CLS + len(spv) + len(batch) - 1)
    for k in spv + [f'spv_{FILLER_DATASET}_batch{i}' for i in range(n_filler)] + batch:
        td[k] = len(td)
    return td


def build_fake_farm(out: Path, tables_dir: Path, repo_root: Path, faults: bool = False, log=print) -> dict:
    """A miniature farm tree (dictionaries, composition table, 9 run folders with checkpoints and AdamW state,
    manifest, campaign.env, runs.tsv, silver files across roots with links and a duplicate, the corpus with its
    tokenizer record, a bronze xhs1022 object and a TERRA export) for metatoken_farm_checks.py; `faults` plants the
    errors of FAKE_FAULTS and the cases of the regions check (FAKE_REGION_SCENARIOS). Returns the paths the check
    script takes as arguments."""
    import anndata as ad
    import datasets
    import pandas as pd
    import torch
    import yaml

    out = Path(out)
    rng = np.random.default_rng(0)
    namespace = {}
    heldout_path = Path(repo_root) / 'analysis' / 'data_preparation' / 'heldout_batch_ids.py'
    exec(compile(heldout_path.read_text(), str(heldout_path), 'exec'), namespace)
    heldout = set(namespace['TEST_BATCH_IDS']) | set(namespace['VAL_BATCH_IDS'])
    tables = {n: _read_tsv(Path(tables_dir) / f'{n}.tsv') for n in
              ('xhs1022_sections', 'h2_sections', 'town_sections', 'ref_candidates')}
    rows = {}
    for t in tables.values():
        for r in t:
            rows.setdefault(r['section'], {}).update({k: v for k, v in r.items() if v})
    data = out / 'lustre' / 'DATASETS'
    nfs = out / 'nfs' / 'DATASETS'
    team = out / 'team361' / 'DATASETS'
    art = out / 'artifacts' / 'corpus0p1_ablation'
    for d in (data / 'tokenizer', nfs / 'tokenizer', art / 'runs', art / 'eval_xhs1022'):
        d.mkdir(parents=True, exist_ok=True)

    # TERRA export of the eval code (I-1)
    terra_export = out / 'nfs' / 'retok_checks' / 'terra_f025864e'
    (terra_export / 'src' / 'terra' / 'inference').mkdir(parents=True, exist_ok=True)
    (terra_export / 'src' / 'terra' / '__init__.py').write_text('')
    (terra_export / 'src' / 'terra' / 'inference' / 'infer.py').write_text('def infer():\n    pass\n')
    (terra_export / 'TERRA_COMMIT').write_text(('0' * 40 if faults else FAKE_TERRA_COMMIT) + '\n')

    # Dictionaries
    td = fake_token_dictionary()
    sub = spv_offset(td)
    lustre_dictionary = data / 'tokenizer' / 'token_dictionary_homo_sapiens.pkl'
    with open(lustre_dictionary, 'wb') as f:
        pickle.dump(td, f)
    td_eval = dict(td)
    if faults:  # swap two batch values in the evaluation dictionary
        a, b = 'spv_1009_batch3', 'spv_1009_batch4'
        td_eval[a], td_eval[b] = td[b], td[a]
    with open(nfs / 'tokenizer' / 'token_dictionary_homo_sapiens.pkl', 'wb') as f:
        pickle.dump(td_eval, f)

    def value(s):
        return td[f'spv_{s}'] - sub
    n_special = max(td[k] - sub for k in td if k.startswith('spv_')) - 1
    rows_table = n_special + 2
    assert n_special == 1448 and rows_table == N_TABLE_ROWS, (n_special, rows_table)

    # Sections
    sections_ = {}
    for d, n in FAKE_N_BATCHES.items():
        for b in range(n):
            s = f'{d}_batch{b}'
            sections_[s] = dict(assay='xenium', tissue='skin', panel=256 if d == 1009 else 5001,
                                train=s not in heldout and not (d == 1010 and b == 26))
    for d, (assay, tissue, panel, n, train) in FAKE_OTHER.items():
        for b in range(n):
            sections_[f'{d}_batch{b}'] = dict(assay=assay, tissue=tissue, panel=panel, train=b in train)
    training = [s for s, v in sections_.items() if v['train']]

    # Composition
    split_pkl = data / 'tokenizer' / f'{FAKE_CORPUS}_precomputed_split_train_sub0p1pct.pkl'
    split_pkl.write_bytes(b'placeholder')
    comp_rows = []
    for s in training:
        v = sections_[s]
        n = int(rng.integers(3, 8)) if s.startswith('1009_') else int(rng.integers(10, 25))
        ok = 'false' if faults and s == '1011_batch2' else 'true'
        comp_rows.append({'section': s, 'dataset_id': s.split('_')[0], 'assay': v['assay'], 'species': 'homo_sapiens',
                          'tissue': v['tissue'], 'panel_size': str(v['panel']), 'batch_value_ok': ok,
                          'N_parent': n * 1000, 'n': n, 'n_over_N': f'{1 / 1000:.6f}', 'rule': 'webster'})
    comp = data / 'tokenizer' / f'{FAKE_CORPUS}_subsample_train_sub0p1pct_composition.tsv'
    with open(comp, 'w') as fh:
        fh.write(f'# {FAKE_CORPUS}_precomputed_split_train_sub0p1pct.pkl.json: train_sub0p1pct, ... (fake)\n')
        fh.write('\t'.join(comp_rows[0]) + '\n')
        for r in comp_rows:
            fh.write('\t'.join(str(r[c]) for c in comp_rows[0]) + '\n')

    # Corpus (HF dataset) with TERRA's record
    silver_n = {}
    for s in sections_:
        d = int(s.split('_')[0])
        silver_n[s] = 600 if s.startswith(('1000_', '1011_batch12', '1011_batch13')) else (
            300 if d in FAKE_N_BATCHES else 40)
    cols = {k: [] for k in ('cell_id', 'batch_value', 'assay_value', 'gene_panel_value', 'species_value',
                            'tissue_value', 'n_nonzero_tokens')}
    for s, v in sections_.items():
        n = silver_n[s]
        stored = value('1009_batch4') if faults and s == '1009_batch3' else value(s)
        cols['cell_id'] += [f'{s}_{i}' for i in range(n)]
        cols['batch_value'] += [[stored]] * n
        cols['assay_value'] += [[td[f"spv_{v['assay']}"] - sub]] * n
        cols['gene_panel_value'] += [[td[f"spv_gene_panel{v['panel']}"] - sub]] * n
        cols['species_value'] += [[td['spv_homo_sapiens'] - sub]] * n
        cols['tissue_value'] += [[td[f"spv_{v['tissue']}"] - sub]] * n
        cols['n_nonzero_tokens'] += [64] * n
    features = datasets.Features({'cell_id': datasets.Value('string'),
                                  'batch_value': datasets.Sequence(datasets.Value('int32')),
                                  'assay_value': datasets.Sequence(datasets.Value('int32')),
                                  'gene_panel_value': datasets.Sequence(datasets.Value('int32')),
                                  'species_value': datasets.Sequence(datasets.Value('int32')),
                                  'tissue_value': datasets.Sequence(datasets.Value('int32')),
                                  'n_nonzero_tokens': datasets.Value('int32')})
    corpus_path = data / 'gold' / 'cell-graph-tokenizer' / 'hst_corpus_110m' / f'{FAKE_CORPUS}.dataset'
    order = rng.permutation(len(cols['cell_id']))  # rows of a section spread over the shards
    ds = datasets.Dataset.from_dict({k: [v[i] for i in order] for k, v in cols.items()}, features=features)
    ds.save_to_disk(str(corpus_path), num_shards=5)
    (corpus_path / 'terra_tokenizer_params.json').write_text(json.dumps({
        'tokenizer': 'CellGraphTokenizer', 'include_special_tokens': True, 'special_tokens': None,
        'storage_format': 'compact', 'n_neighs': 16, 'model_input_size': 8704,
        'token_dictionary_sha256': file_sha256(lustre_dictionary), 'terra_version': '0.0.0'}, indent=2) + '\n')

    # Silver
    genes5k = [f'ENSG{i:011d}' for i in range(0, 120)]
    genes256 = [f'ENSG{i:011d}' for i in range(100, 140)]
    slide = {}
    for s in sections_:
        d, b = int(s.split('_')[0]), int(s.split('batch')[1])
        if d == 1022:
            # The 3D series by donor block (TG3 = BK22, TG4 = BK25), so a section that left its technical group at R1
            # (1022_batch30, amendment B2) keeps the slide of its block
            block = rows.get(s, {}).get('block', '')
            slide[s] = {'BK22_3D': 'XETG00200__0033333', 'BK25_3D': 'XETG00200__0044444'}.get(
                block, 'XETG00155__0056918' if b in (0, 2) else 'XETG00155__0056910' if b in (1, 3)
                else 'XETG00341__0012345')
        elif d == 1011:
            slide[s] = 'XETG00155__0056918' if b == 12 else 'XETG00155__0056910' if b == 13 else 'XETG00155__0056911'
        else:
            slide[s] = 'XETG00099__0011111'
    not_published = {r['section'] for r in tables['town_sections'] if r.get('in_published_object') == 'no'}
    # Region folder of each section's Xenium output (obs names), and the acquisition columns of the farm's silver files
    region = {s: f"R{s.split('_')[0]}-{s.split('batch')[1]}" for s in sections_}

    def cell_names(slide_, region_, ids):
        return [f'{i}_output-{slide_}__{region_}__20250710__120000' for i in ids]

    def set_acquisition(obs, d, slide_, region_, region_number):
        """The acquisition columns of a section's cells in one region (xhs1009: slide / section ids; the others:
        xenium_id, Xenium slide number, Xenium region number2); xhs1022 has none (obs names only)."""
        n, number = len(obs), int(slide_.split('__')[1])
        if d == 1009:
            obs['slide_id'] = [f'S{number}'] * n
            obs['section_id'] = [f'sec{region_}'] * n
            obs['slide_and_section_id'] = [f'S{number}_sec{region_}'] * n
        elif d in (1000, 1010, 1011):
            obs['xenium_id'] = [f'{slide_}__{region_}'] * n
            obs['Xenium slide number'] = np.full(n, number)
            obs['Xenium region number2'] = np.full(n, region_number)

    def make_obs(s, n, gen=None):
        gen = rng if gen is None else gen
        d, b = int(s.split('_')[0]), int(s.split('batch')[1])
        r = rows.get(s, {})
        sample = r.get('sample_name', f'{d}_sample{b}')
        if faults and s == '1000_batch2':
            sample = 'BK21_Week 12'
        ids = [fake_xenium_id(i) for i in range(n)]
        # xhs1000: '<cell id>_<sample>' (the farm's bronze names carry no output folder); the others the Xenium folder
        obs = pd.DataFrame(index=[f'{i}_{sample}' for i in ids] if d == 1000 else cell_names(slide[s], region[s], ids))
        obs['sample' if d in (1000, 1009, 1010) else 'sample_id'] = pd.Categorical([sample] * n)
        obs['original_cell_id'] = ids
        if d in (1000, 1009):
            labels = FAKE_NICHE_NAMES + (FAKE_NICHE_256_ONLY if d == 1009 else [])
            col = pd.Categorical(gen.choice(labels, n))
            if s in not_published:
                col = pd.Categorical([np.nan] * n, categories=labels)
            obs['NICHE_NAMES'] = col
            obs['niche_type'] = col
            obs['Annotation'] = pd.Categorical(gen.choice(['KC', 'FB', 'EC', 'T'], n))
            obs['cell_type'] = obs['Annotation']
        elif d == 1010:
            obs['niche12'] = pd.Categorical(gen.choice(FAKE_NICHE12, n))
            obs['niche_type'] = obs['niche12']
            obs['lvl5_annotation'] = pd.Categorical(gen.choice(['KC', 'FB'], n))
            obs['cell_type'] = obs['lvl5_annotation']
        elif d == 1022:
            labelled = b < 20 or 22 <= b <= 37 or (b == 21)
            col = pd.Categorical(gen.choice(FAKE_NICHE19, n)) if labelled else pd.Categorical(
                [np.nan] * n, categories=FAKE_NICHE19)
            obs['niche19'] = col
            obs['niche_type'] = col
            obs['lvl5_annotation_all'] = pd.Categorical(gen.choice(['KC', 'FB'], n))
            obs['cell_type'] = obs['lvl5_annotation_all']
            obs['disease_overall'] = pd.Categorical([rows.get(s, {}).get('disease', 'eczema')] * n)
        obs['cell_id'] = [f'{s}_{i}' for i in range(n)]
        if d in (1011, 1022):  # Xenium cell metadata (fingerprint of a cell)
            g = np.random.default_rng(d * 100 + b)
            obs['x_centroid'] = g.uniform(0, 8000, n).round(3)
            obs['y_centroid'] = g.uniform(0, 8000, n).round(3)
            obs['transcript_counts'] = g.integers(10, 500, n)
            obs['cell_area'] = g.uniform(20, 300, n).round(4)
        set_acquisition(obs, d, slide[s], region[s], b % 4 + 1)
        if d == 1009:  # a slide hint that is an anatomical annotation (the regions check reports it, never decides)
            obs['region'] = np.random.default_rng(9000 + b).choice(['epidermis', 'dermis'], n)
        elif d in (1000, 1010, 1011):
            obs['xenium_id_recoded'] = [f'X{b}'] * n
        return obs

    def plant_region_case(s, obs, xy):
        """FAKE_REGION_SCENARIOS (faults tree): obs and coordinates of one case of the regions check."""
        kind = FAKE_REGION_SCENARIOS[s][0]
        d, b = int(s.split('_')[0]), int(s.split('batch')[1])
        g = np.random.default_rng(7000 + d + b)
        n = len(obs)
        if kind in ('overlay', 'overlay_columns', 'dup_ids'):
            # A second region of another slide (and region folder) in the same frame, as 1022_batch30 on the farm; its
            # cell ids start again (Xenium numbers every output from the start)
            m = 260 if s == '1022_batch30' else 300 if s in ('1000_batch5', '1000_batch6') else 200
            other_slide = 'XETG00200__0033333' if d == 1022 else 'XETG00099__0022222'
            other_region = f'R{d}-{b}x' if s != '1022_batch30' else 'R1022-37'
            extra = make_obs(s, m, gen=g)
            if d != 1000:  # xhs1000 names hold no output folder: '<cell id>_<sample>' as the section's own cells
                extra.index = cell_names(other_slide, other_region, extra['original_cell_id'])
            extra['cell_id'] = [f'{s}_{n + i}' for i in range(m)]
            if kind != 'dup_ids':  # dup_ids: the sample sheet's values, the same for both outputs
                set_acquisition(extra, d, other_slide, other_region, (b + 1) % 4 + 1)
            if s == '1022_batch30':  # the section's own region on a grid (distance ties)
                xy = np.array([(125.0 + 250 * (i % 20), 166.0 + 333 * (i // 20)) for i in range(n)])
            xy_extra = fake_tissue(g.uniform(0, 1, size=(m, 2)), angle=0.6)  # the other tissue, turned in the frame
            if s == '1022_batch30':  # 5 rows of the other region at positions of the first: duplicated rows (< 1 %)
                xy_extra[:5] = xy[:5]
            obs, xy = pd.concat([obs, extra]), np.vstack([xy, xy_extra])
            if kind == 'overlay_columns':  # no xenium_id: Xenium slide number + Xenium region number2 decide
                obs = obs.drop(columns=['xenium_id'])
        elif kind == 'hidden_overlay':  # a second output overlaid, the same sheet values, ids of another suffix
            m = 300
            extra = make_obs(s, m, gen=g)
            extra['original_cell_id'] = [fake_xenium_id(i)[:-1] + '2' for i in range(m)]
            extra.index = [f"{i}_{extra['sample'].iloc[0]}" for i in extra['original_cell_id']]
            extra['cell_id'] = [f'{s}_{n + i}' for i in range(m)]
            obs, xy = pd.concat([obs, extra]), np.vstack([xy, fake_tissue(g.uniform(0, 1, size=(m, 2)), angle=0.6)])
        elif kind == 'interleaved':  # two outputs side by side, each numbered from the start, rows interleaved
            half = n // 2
            ids = [fake_xenium_id(i) for i in range(half)] + [fake_xenium_id(i) for i in range(n - half)]
            obs['original_cell_id'] = ids
            obs.index = [f"{i}_{obs['sample'].iloc[0]}" for i in ids]
            xy = np.vstack([fake_tissue(g.uniform(0, 1, size=(half, 2)), (0, 2400, 0, 5000)),
                            fake_tissue(g.uniform(0, 1, size=(n - half, 2)), (2600, 5000, 0, 5000))])
            order = g.permutation(n)
            obs, xy = obs.iloc[order].copy(), xy[order]
            obs['cell_id'] = [f'{s}_{i}' for i in range(n)]
        elif kind in ('dup_rows', 'dup_rows_few'):  # rows written twice (the same cells at the same position)
            k = 200 if kind == 'dup_rows' else 3
            obs, xy = pd.concat([obs, obs.iloc[:k]]), np.vstack([xy, xy[:k]])
        elif kind == 'sheet_join':  # every row twice, the second copy with the sheet values of another region
            second = obs.copy()
            set_acquisition(second, d, 'XETG00099__0022222', f'R{d}-{b}x', (b + 1) % 4 + 1)
            second['cell_id'] = [f'{s}_{n + i}' for i in range(n)]
            order = np.column_stack([np.arange(n), n + np.arange(n)]).ravel()  # a row, then its copy
            obs, xy = pd.concat([obs, second]).iloc[order], np.vstack([xy, xy])[order]
        elif kind == 'ids_apart':  # a second output side by side, half of its ids repeating ids of the first
            m = 300
            extra = make_obs(s, m, gen=g)
            extra['original_cell_id'] = [fake_xenium_id(i if i % 2 == 0 else 10000 + i) for i in range(m)]
            extra.index = [f"{i}_{extra['sample'].iloc[0]}" for i in extra['original_cell_id']]
            extra['cell_id'] = [f'{s}_{n + i}' for i in range(m)]
            xy = fake_tissue(g.uniform(0, 1, size=(n, 2)), (0, 2000, 0, 5000))
            xy_extra = fake_tissue(g.uniform(0, 1, size=(m, 2)), (3000, 5000, 0, 5000))
            obs, xy = pd.concat([obs, extra]), np.vstack([xy, xy_extra])
        elif kind == 'touch':  # two section_id values on two strips that touch edge to edge (no overlay)
            second = np.arange(n) >= n // 2
            obs['section_id'] = np.where(second, f'sec{region[s]}b', f'sec{region[s]}')
            obs['slide_and_section_id'] = obs['slide_id'].astype(str) + '_' + obs['section_id'].astype(str)
            xy = fake_tissue(g.uniform(0, 1, size=(n, 2)), (0, 7500, 0, 2500))  # 30 x 10 cells: rows 0-4, 5-9
        elif kind == 'pieces':  # one region, two pieces 4 mm apart
            xy = np.vstack([fake_tissue(g.uniform(0, 1, size=(n // 2, 2)), (0, 3750, 0, 2500)),
                            fake_tissue(g.uniform(0, 1, size=(n - n // 2, 2)), (8000, 11750, 8000, 10500))])
        elif kind == 'disjoint':  # two tissue sections of one region side by side, 1 mm apart
            second = np.arange(n) >= n // 2
            obs['section_id'] = np.where(second, f'sec{region[s]}b', f'sec{region[s]}')
            obs['slide_and_section_id'] = obs['slide_id'].astype(str) + '_' + obs['section_id'].astype(str)
            xy = np.vstack([fake_tissue(g.uniform(0, 1, size=(n // 2, 2)), (0, 2000, 0, 5000)),
                            fake_tissue(g.uniform(0, 1, size=(n - n // 2, 2)), (3000, 5000, 0, 5000))])
        elif kind == 'dense':  # a real tissue at 0.6 of the usual spacing
            xy = fake_tissue(g.uniform(0, 1, size=(n, 2)), (0, 3000, 0, 3000))
        elif kind == 'patch':  # 6,000 cells (5,400 more), and a second output of 150 cells over one part of them
            more, m = make_obs(s, 5400, gen=g), 150
            more['original_cell_id'] = [fake_xenium_id(n + i) for i in range(5400)]
            extra = make_obs(s, m, gen=g)
            extra['original_cell_id'] = [fake_xenium_id(i)[:-1] + '2' for i in range(m)]
            for i, part in enumerate((more, extra)):
                part.index = [f"{c}_{part['sample'].iloc[0]}" for c in part['original_cell_id']]
                part['cell_id'] = [f'{s}_{n + 5400 * i + j}' for j in range(len(part))]
            side = 5000 * np.sqrt(10)  # the usual density
            xy = np.vstack([fake_tissue(g.uniform(0, 1, size=(n + 5400, 2)), (0, side, 0, side)),
                            fake_tissue(g.uniform(0, 1, size=(m, 2)), (6000, 8500, 6000, 8500), angle=0.6)])
            obs = pd.concat([obs, more, extra])
        elif kind == 'partial':  # a second region (other sheet values) in a frame offset by most of its width
            m = 300
            extra = make_obs(s, m, gen=g)
            extra['cell_id'] = [f'{s}_{n + i}' for i in range(m)]
            extra['original_cell_id'] = [fake_xenium_id(i)[:-1] + '3' for i in range(m)]
            extra.index = [f"{i}_{extra['sample'].iloc[0]}" for i in extra['original_cell_id']]
            set_acquisition(extra, d, 'XETG00099__0022222', f'R{d}-{b}x', (b + 1) % 4 + 1)
            xy_extra = fake_tissue(g.uniform(0, 1, size=(m, 2)), (3700, 8700, 0, 5000))  # 1.3 mm on the first
            obs, xy = pd.concat([obs, extra]), np.vstack([xy, xy_extra])
        elif kind == 'conflict':  # one output (obs names), xenium_id split per cell into two interleaved values
            obs['xenium_id'] = np.where(g.uniform(0, 1, n) < 0.4, f'{slide[s]}__{region[s]}b', obs['xenium_id'])
        elif kind == 'names_apart':  # two outputs side by side, each numbered from the start, rows interleaved
            half = n // 2
            ids = [fake_xenium_id(i) for i in range(half)] + [fake_xenium_id(i) for i in range(n - half)]
            obs['original_cell_id'] = ids
            obs.index = (cell_names(slide[s], region[s], ids[:half])
                         + cell_names(slide[s], f'{region[s]}b', ids[half:]))
            xy = np.vstack([fake_tissue(g.uniform(0, 1, size=(half, 2)), (0, 2000, 0, 5000)),
                            fake_tissue(g.uniform(0, 1, size=(n - half, 2)), (3000, 5000, 0, 5000))])
            order = g.permutation(n)
            obs, xy = obs.iloc[order].copy(), xy[order]
            obs['cell_id'] = [f'{s}_{i}' for i in range(n)]
        elif kind == 'pixels':  # coordinates in another unit (Xenium pixels of 0.2125 um)
            xy = xy * 4.7
        elif kind == 'strays':  # 2 cells named after another region of another slide, inside the frame
            extra = make_obs(s, 2, gen=g)
            extra.index = cell_names('XETG00200__0033333', 'R1022-25', extra['original_cell_id'])
            extra['cell_id'] = [f'{s}_{n + i}' for i in range(2)]
            obs, xy = pd.concat([obs, extra]), np.vstack([xy, [[2500.0, 2500.0], [2600.0, 2400.0]]])
        elif kind == 'no_key_overlay':  # obs names without XETG, no acquisition column (the slide hint stays), and a
            m = 200                     # second tissue overlaid whose cell ids continue the first's (none repeats)
            extra = make_obs(s, m, gen=g)
            extra['original_cell_id'] = [fake_xenium_id(n + i) for i in range(m)]
            extra['cell_id'] = [f'{s}_{n + i}' for i in range(m)]
            obs, xy = pd.concat([obs, extra]), np.vstack([xy, fake_tissue(g.uniform(0, 1, size=(m, 2)), angle=0.6)])
            obs.index = [f'cell{i}' for i in range(n + m)]
            obs = obs.drop(columns=['xenium_id', 'Xenium slide number', 'Xenium region number2'])
        return obs, np.asarray(xy, dtype=float)

    def write(adata, folder, name):
        folder.mkdir(parents=True, exist_ok=True)
        adata.write_h5ad(folder / name)

    # One tissue per section in a 5 mm frame (fake_tissue: cells that never nearly coincide; the same random draws as
    # a uniform scatter, so the labels drawn later stay the same)
    xy_12 = fake_tissue(rng.uniform(0, 1, size=(600, 2)))
    xy_13 = fake_tissue(rng.uniform(0, 1, size=(600, 2)))
    for s in sections_:
        d, b = int(s.split('_')[0]), int(s.split('batch')[1])
        if d not in FAKE_N_BATCHES:
            continue
        n = silver_n[s]
        obs = make_obs(s, n)
        xy = fake_tissue(rng.uniform(0, 1, size=(n, 2)))
        if s in ('1011_batch12', '1011_batch13'):
            xy = xy_12 if b == 12 else xy_13
        if d == 1022 and b in (0, 1, 2, 3):  # halves of the training sections (same names and coordinates)
            src = make_obs('1011_batch12' if b in (0, 2) else '1011_batch13', 600)
            half = slice(0, 300) if b in (0, 1) else slice(300, 600)
            obs.index = src.index[half]
            for c in ('x_centroid', 'y_centroid', 'transcript_counts', 'cell_area', 'original_cell_id'):
                obs[c] = src[c].to_numpy()[half]
            xy = (xy_12 if b in (0, 2) else xy_13)[half]
            if faults:  # a re-processed object: renamed cells, shifted coordinates; only the fingerprint is kept
                obs.index = [f'half{b}_{i}' for i in range(n)]
                xy = xy + 1000.0
        if faults and s in FAKE_REGION_SCENARIOS:
            obs, xy = plant_region_case(s, obs, xy)
            n = len(obs)
        genes = genes256 if d == 1009 else genes5k
        a = ad.AnnData(X=np.zeros((n, len(genes)), dtype=np.float32), obs=obs, var=pd.DataFrame(index=genes))
        a.var['ensembl_id'] = genes
        a.obsm['spatial'] = xy
        a.uns.update({'dataset_id': d, 'batch': f'batch{b}', 'condition': 'eczema', 'assay': 'xenium',
                      'tissue': 'skin'})
        if d == 1022:
            folder = FAKE_DATASET_FOLDERS[1022][0 if b < 20 else 1 if b < 38 else 2]
            root = data / 'silver'
        elif d == 1000:
            folder, root = FAKE_DATASET_FOLDERS[d][0], team / 'silver'
        else:
            folder, root = FAKE_DATASET_FOLDERS[d][0], data / 'silver'
        write(a, root / folder, f'adata_batch{b}.h5ad')
        if d == 1010 and b in (2, 3):  # a duplicate in another root (the yaml's folder name)
            write(a, nfs / 'silver' / 'xhs1010-27b_1p', f'adata_batch{b}.h5ad')
    # cohort folder of links (as make_cohort_links.py), deduplicated by the check; the runs' raw_data_folder_path
    cohort = data / 'silver' / 'hst_corpus_110m'
    cohort.mkdir(parents=True, exist_ok=True)
    for name in ('xhs1009-17b_1p', 'xhs1022-1-55b_1p'):
        link = cohort / name
        if not link.exists():
            os.symlink(f'../{name}', link)
    # bronze xhs1022 (sample_id + obs names)
    names, samples = [], []
    for b in range(38):
        s = f'1022_batch{b}'
        names += [f'x{b}_{i}-1_output-{slide[s]}__R__{i}' for i in range(5)]
        samples += [rows[s]['sample_name']] * 5
    bronze = ad.AnnData(obs=pd.DataFrame({'sample_id': pd.Categorical(samples)}, index=names))
    bronze_path = nfs / 'bronze' / 'xhs1022-55b_1p' / 'adata_psoriasis_validation_3d.h5ad'
    write(bronze, bronze_path.parent, bronze_path.name)

    # Runs
    manifest = []
    index = 0
    for variant, category, tokens, ratio in FAKE_VARIANTS:
        for r in (1, 2, 3):
            index += 1
            run_id = f'{variant}_rep{r}_{index:08x}'
            folder = art / 'runs' / run_id
            folder.mkdir(parents=True, exist_ok=True)
            pad = 0.0 if faults and variant == 'metatoken_dropout' and r == 3 else ratio
            count_encoding = 'value_bins' if faults and variant == 'no_metatk' and r == 2 else 'mlp'
            params = {'seed': 1000 * r,
                      'meta': {'special_tokens': tokens, 'gt_type': 'combined', 'count_encoding': count_encoding,
                               'enc_depth': 3, 'api_version': 'v3', 'use_bfloat16': True,
                               'attention_backend': 'torch'},
                      'mask': {'special_token_pad_ratio': pad},
                      'data': {'token_dict_folder_path': str(lustre_dictionary), 'precomputed_split': str(split_pkl),
                               'tokenized_data_folder_path': str(corpus_path), 'raw_data_folder_path': str(cohort),
                               'n_special_values': n_special, 'nz_spc': True, 'num_workers': 12},
                      'optimization': {'epochs': 300}, 'state': {'write_tag': 'terra'}}
            with open(folder / 'params.yaml', 'w') as f:
                yaml.dump(params, f)
            (folder / 'training_complete').write_text('')
            g = torch.Generator().manual_seed(index)
            W = torch.randn(rows_table, FAKE_DIM, generator=g) * 0.57
            trained = sorted({value(s) for s in training}) if tokens else []
            if faults and variant == 'base' and r == 2:
                trained = trained + [value('1022_batch5')]
            if faults and variant == 'metatoken_dropout' and r == 1:
                trained = trained + [value('1022_batch40')]
            W[trained] = torch.randn(len(trained), FAKE_DIM, generator=g)
            W[0] = 0
            enc = {'token_embed.weight': torch.randn(len(td), FAKE_DIM, generator=g),
                   'special_value_embed.weight': W.clone() * 1.01,
                   'blocks.0.attn.qkv.weight': torch.randn(3 * FAKE_DIM, FAKE_DIM, generator=g)}
            target = {k: v.clone() for k, v in enc.items()}
            target['special_value_embed.weight'] = W.clone()
            pred = {'predictor_embed.weight': torch.randn(FAKE_DIM, FAKE_DIM, generator=g)}
            state, i = {}, 0
            for name, prm in list(enc.items()) + list(pred.items()):
                if name == 'special_value_embed.weight' and not tokens:
                    continue  # never received a gradient: no AdamW state
                sq = torch.rand_like(prm) + 0.01
                if name == 'special_value_embed.weight':
                    sq = torch.zeros_like(prm)
                    sq[trained] = torch.rand(len(trained), FAKE_DIM) + 0.01
                state[i] = {'step': torch.tensor(99900.0), 'exp_avg': torch.zeros_like(prm), 'exp_avg_sq': sq}
                i += 1
            ck = {'encoder': {'module.' + k: v for k, v in enc.items()}, 'predictor': pred, 'target_encoder': target,
                  'opt': {'state': state, 'param_groups': [{'params': list(range(i))}]}, 'epoch': 299,
                  'rng_state': [np.random.get_state()]}
            torch.save(ck, folder / 'terra-latest.pth.tar')
            (folder / 'ep299_xhs1022-55b_1p_test_set.json').write_text(json.dumps(
                {'path': 'cell_ids', 'n_cells': 565132, 'seconds_selection': 3100.0 + index,
                 'seconds_inference': 1500.0 + index}))
            manifest.append({'index': index, 'run_id': run_id, 'run_name': f'{variant}_rep{r}', 'variant': variant,
                             'category': category, 'label': variant, 'replicate': r, 'seed': 1000 * r,
                             'code_version': '3a620d7', 'config_file_path': str(art / 'configs' / f'{run_id}.yaml'),
                             'run_folder_path': str(folder), 'eval_folder_path': str(art / 'eval' / variant / run_id),
                             'source': 'corpus'})
    manifest.append({**manifest[0], 'index': 99, 'run_id': 'base_rep1_minicorp', 'source': 'minicorpus'})
    with open(art / 'manifest.tsv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest[0]), delimiter='\t', lineterminator='\n')
        w.writeheader()
        w.writerows(manifest)
    env = {'EXPERIMENT_TAG': 'corpus0p1', 'CODE_VERSION': '3a620d7', 'DATA_DIRECTORY_PATH': str(data),
           'SUBSET_SPLIT_FILE_PATH': str(split_pkl), 'MINICORPUS_NAME': 'hst_corpus_110m_train_sub0p1pct_knn10',
           'TOKEN_DICTIONARY_FILE_PATH': str(lustre_dictionary)}
    (art / 'campaign.env').write_text('# fake\n' + ''.join(f'{k}={shlex.quote(v)}\n' for k, v in env.items()))
    # runs.tsv of summarize_xhs1022_ablation.py
    lines = []
    for variant, category, _, _ in FAKE_VARIANTS + (('masking_ratio_08', 'masking_ratio', [], 0.0),):
        for r in (1, 2, 3):
            if variant == 'metatoken_dropout' and r == 3:
                continue  # not evaluated yet
            for scope in ('all', 'psoriasis', 'eczema'):
                lines.append({'index': r, 'run_id': f'{variant}_rep{r}', 'category': category, 'variant': variant,
                              'label': variant, 'replicate': r, 'source': 'corpus', 'scope': scope,
                              'n_cells': 565132, 'n_labels': 19, 'cluster_key': 'niche_type',
                              'NMI': round(0.40 + 0.01 * r + rng.normal(0, 0.005), 4),
                              'ARI': round(0.20 + 0.01 * r + rng.normal(0, 0.005), 4), 'NMI_kgrid': '',
                              'ARI_kgrid': '', 'clustering': 'kmeans'})
    pd.DataFrame(lines).to_csv(art / 'eval_xhs1022' / 'runs.tsv', sep='\t', index=False)
    log(f'fake farm tree in {out} (faults: {faults}); value offset {sub}, table rows {rows_table}')
    return {'artifact_folder_path': str(art), 'eval_token_dictionary': str(nfs / 'tokenizer' /
                                                                          'token_dictionary_homo_sapiens.pkl'),
            'silver_roots': [str(data / 'silver'), str(nfs / 'silver'), str(team / 'silver')],
            'bronze_xhs1022': str(bronze_path), 'terra_src': str(terra_export / 'src'), 'corpus': str(corpus_path),
            'faults': dict(FAKE_FAULTS) if faults else {}}


# ----------------------------------------------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('out_dir', help='Folder to build (refused if it exists, unless --force).')
    parser.add_argument('--train_epochs', type=int, default=0,
                        help='0 (default): random-init checkpoints; N > 0: TERRA train() on CPU for N epochs.')
    parser.add_argument('--schedule', choices=list(SCHEDULES), default=None,
                        help="Optimizer schedule in params.yaml: 'campaign' (default without --train_epochs) or "
                             "'fast' (default with --train_epochs: lr 1e-3, EMA [0.9, 1.0], so the arms diverge).")
    parser.add_argument('--seeds', default='1000,2000,3000', help='Replicate r has seed 1000 * r.')
    parser.add_argument('--variants', default=','.join(VARIANTS), help='Comma-separated variants of the runs.')
    parser.add_argument('--base_config', default=str(DEFAULT_BASE_CONFIG),
                        help="The campaign's base_config.yaml the run configs start from.")
    parser.add_argument('--cervilla_like', action='store_true', help='Also build the Cervilla-like dataset.')
    parser.add_argument('--testbeds', default=None,
                        help='Also write the fixture\'s section tables and registry into this folder.')
    parser.add_argument('--fake_farm', action='store_true',
                        help='Build the miniature farm tree for metatoken_farm_checks.py instead of the fixture.')
    parser.add_argument('--tables_dir', default=str(TESTBEDS_FOLDER), help='--fake_farm: the section tables.')
    parser.add_argument('--repo_root', default=str(HERE.parent.parent), help='--fake_farm: a checkout.')
    parser.add_argument('--faults', action='store_true',
                        help='--fake_farm: plant one error per check (and the cases of the regions check).')
    parser.add_argument('--force', action='store_true', help='Remove OUT_DIR first.')
    args = parser.parse_args(argv)
    out = Path(args.out_dir).resolve()
    if args.fake_farm:
        if out.exists():
            if not args.force:
                sys.exit(f'{out} exists; pass --force to rebuild it.')
            shutil.rmtree(out)
        print(json.dumps(build_fake_farm(out, Path(args.tables_dir), Path(args.repo_root), args.faults), indent=1))
        return
    import logging
    record = build_fixture(out, args.train_epochs, args.schedule, [int(s) for s in args.seeds.split(',') if s],
                           [v for v in args.variants.split(',') if v], Path(args.base_config), args.force)
    logging.basicConfig(force=True)
    if args.cervilla_like:
        build_cervilla_like(out)
    if args.testbeds:
        print(f'registry: {write_fixture_testbeds(Path(args.testbeds))}')
    print(f"fixture: {record['manifest']}")


if __name__ == '__main__':
    main()
