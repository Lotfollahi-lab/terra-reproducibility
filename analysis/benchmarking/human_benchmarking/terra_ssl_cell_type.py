"""
Self-supervised (I-JEPA) fine-tuning of TERRA-96M, a16 recipe, on the cell-type benchmark datasets without a niche
benchmark model: xhp1016-18b_1p (Xenium developing pancreas) and shp75-4b_1p (STARmap placenta).

The other two datasets need no new run: their cell-type cells are exactly the cells of the niche benchmark, so the
niche benchmark's a16 models (human_niche_benchmark/run_terra_ssl.py --recipe a16; method terra_ssl_a16 and
terra_ssl_a16_context) are already fine-tuned on them (xhs1000-39b_1p: 53,655 cells; chl59-8b_1p: 533,961 cells).

Same setting as those runs: fine-tuned on every benchmark cell of the dataset and embedded on the same cells
(transductive, like scVI); labels are never used. Settings: run_terra_ssl.ssl_args with recipe a16 (I-JEPA of
pretraining, LoRA r16 / alpha 16 on qkv/proj/fc1/fc2, base weights frozen, lr 1e-3, EMA 0.996 -> 1, batch 144, the
eczema step budget TARGET_STEPS = 7,440 steps; seed 0).

Steps (one GPU job per dataset):
    1. cells and tokenization as the cell-type notebook (terra_benchmarking.ipynb, cell-type sections):
       cell_type_scoring.load (cells with a label), obs['batch'] from the cell id, sample/batch keys of the notebook
       (NOTEBOOK_KEYS), min_cells_per_gene 0, restricted to the cells of the benchmark embedding (sb75's zero-shot
       cell-type file: 9 of the 203,316 labelled xhp1016-18b_1p cells, each with 10 detected genes, are not in it).
       The tokenized data are kept (WORK/<dataset>/tokenized_benchmark_cells.dataset).
       Check: the zero-shot cell_emb of this tokenization equals the benchmark's TERRA cell-type embedding
       (sb75 NicheJEPA/<dataset>_embedded_cell_type_01112025_081731_614.h5ad): same cells, cosine >= 0.999.
    2. fine-tune (skipped if WORK/<dataset>/model exists, e.g. on a resubmission)
    3. embed all cells with the EMA target encoder and with the context encoder (LoRA merged;
       terra_ssl_finetune.context_model) -> cell_emb, spatial_cell_emb, neighborhood_emb; collapse check
       (mean pairwise cosine, effective rank) next to the zero-shot values.
Runs (RUNS, one per LSB_JOBINDEX): the a16 recipe (seed 0) on both datasets, and on the placenta two more seeds of
a16 and one gentler recipe (lr1e-5: lr 1e-5, LoRA alpha 256, EMA 0.996 -> 1; in the eczema sweep, terra_ssl_sweep.py,
the stable setting that changed the embedding geometry least). They show the run-to-run spread and whether a smaller
change of the pretrained model keeps the cell-type clustering; the recipe of the benchmark stays a16 (fixed in advance,
not chosen on cell-type labels).
Outputs (<run> = recipe, plus _seed<n> for seeds other than 0; a16 seed 0 = terra_ssl_a16):
    artifacts/benchmarking/human_cell_type/terra_ssl_<run>/<dataset>{,_context}_embedded.h5ad
        obsm cell_emb, spatial_cell_emb, neighborhood_emb; obs cell_id, section, cell_type_gt (labels for scoring only)
    artifacts/benchmarking/human_cell_type/terra_ssl_<run>/<dataset>_run_info.json

Usage (terra environment, GPU; terra_ssl_cell_type.lsf, array index = RUNS position):
    python terra_ssl_cell_type.py --run 5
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

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE))
sys.path.append(str(HERE.parent / 'human_niche_benchmark'))

DATASETS = ['xhp1016-18b_1p', 'shp75-4b_1p']
# (dataset, recipe, seed); LSB_JOBINDEX = position + 1
RUNS = [('xhp1016-18b_1p', 'a16', 0), ('shp75-4b_1p', 'a16', 0), ('shp75-4b_1p', 'a16', 1), ('shp75-4b_1p', 'a16', 2),
        ('shp75-4b_1p', 'lr1e-5', 0), ('xhp1016-18b_1p', 'lr1e-5', 0),
        # placenta a16 with the niche benchmark's 20-epoch cap (run_terra_ssl.MAX_EPOCHS): 16,179 cells are 112 steps
        # per epoch, so the step budget alone gives 66 epochs (run 2); the cap applies to every niche run, and
        # pancreas (3 epochs), eczema and NSCLC (the niche runs) are within it. Output terra_ssl_a16_max20ep.
        ('shp75-4b_1p', 'a16', 0, 20)]
# recipe -> settings over run_terra_ssl.ssl_args(..., 'a16') (lr, LoRA alpha, EMA momentum; start/final lr <= lr)
RECIPES = {'a16': {}, 'lr1e-5': dict(lr=1e-5, start_lr=1e-5, final_lr=1e-5, peft_alpha=256, ema_momentum=0.996)}
# (sample_key, batch_key) of the notebook's harmonize_tokenize_embed_pipeline call; obs['batch'] = '<id0><id1>'
NOTEBOOK_KEYS = {'xhp1016-18b_1p': (None, 'batch'), 'shp75-4b_1p': ('sample', 'batch')}
REPO = HERE.parents[2]
CT_DIR = REPO / 'artifacts' / 'benchmarking' / 'human_cell_type'
SB75 = Path('/nfs/team361/sb75/terra-reproducibility/artifacts/benchmarking/NicheJEPA')
ZERO_SHOT = '{d}_embedded_cell_type_01112025_081731_614.h5ad'
WORK = Path(os.environ.get('TERRA_SSL_CT_WORK', f'/lustre/scratch126/cellgen/lotfollahi/'
                                                f'{os.environ.get("USER", "user")}/terra_ssl_cell_type'))
KEYS = ['cell_emb', 'spatial_cell_emb', 'neighborhood_emb']


def zero_shot_check(emb_adata, dataset):
    """Cosine between this tokenization's zero-shot cell_emb and the benchmark's, per cell (same cell set)."""
    zs = ad.read_h5ad(SB75 / ZERO_SHOT.format(d=dataset), backed='r')
    zs_ids = zs.obs['cell_id'].astype(str).values
    ids = emb_adata.obs['cell_id'].astype(str).values
    if set(zs_ids) != set(ids) or len(zs_ids) != len(ids):
        raise ValueError(f'{dataset}: cells differ from the benchmark embedding ({len(ids)} vs {len(zs_ids)}).')
    pos = {c: i for i, c in enumerate(zs_ids)}
    idx = np.array([pos[c] for c in ids])
    out = {}
    for key in ['cell_emb', 'spatial_cell_emb']:
        a = np.asarray(emb_adata.obsm[key], dtype=np.float64)
        b = np.asarray(zs.obsm[key], dtype=np.float64)[idx]
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        out[key] = dict(n_cells=len(ids), cos_min=float(cos.min()), cos_mean=float(cos.mean()))
    zs.file.close()
    print(f'Zero-shot check vs {ZERO_SHOT.format(d=dataset)}: {out}', flush=True)
    if out['cell_emb']['cos_min'] < 0.999:
        raise ValueError(f'{dataset}: tokenization does not reproduce the benchmark embedding: {out}')
    return out


def run_name(recipe, seed, max_epochs=None):
    return recipe + ('' if seed == 0 else f'_seed{seed}') + (f'_max{max_epochs}ep' if max_epochs else '')


def main(dataset, recipe, seed, max_epochs=None):
    import torch
    from datasets import load_from_disk
    from terra.inference.embed import embed_dataset, harmonize_tokenize_embed_pipeline
    from terra.training.finetune_self_supervised import finetune_self_supervised, prepare_finetuned_model
    from cell_type_scoring import load
    from run_terra_ssl import BATCH_SIZE, MODEL, collapse_stats, ssl_args
    from terra_ssl_finetune import context_model

    start = time.time()
    name = run_name(recipe, seed, max_epochs)
    root = WORK / dataset if name == 'a16' else WORK / name / dataset   # a16 seed 0: the first runs' folders
    OUT = CT_DIR / f'terra_ssl_{name}'
    root.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    n_workers = int(os.environ.get('LSB_DJOB_NUMPROC', 4))
    info = dict(dataset=dataset, recipe=recipe, seed=seed, pretrained_model=MODEL, labels_used=False,
                train_cells='all cell-type benchmark cells (transductive)')

    # 1. Cells and tokenization of the notebook
    adata, _ = load(dataset)
    zs = ad.read_h5ad(SB75 / ZERO_SHOT.format(d=dataset), backed='r')
    bench_ids = set(zs.obs['cell_id'].astype(str))
    zs.file.close()
    keep = adata.obs['cell_id'].astype(str).isin(bench_ids).values
    info['n_cells_loaded_not_in_benchmark'] = int((~keep).sum())
    print(f'{dataset}: {(~keep).sum()} of {adata.n_obs} labelled cells not in the benchmark embedding, left out',
          flush=True)
    adata = adata[keep].copy()
    adata.obs['batch'] = adata.obs['cell_id'].apply(lambda x: x.split('_')[0] + x.split('_')[1])
    sample_key, batch_key = NOTEBOOK_KEYS[dataset]
    tokenized = root / 'tokenized_benchmark_cells.dataset'
    if not tokenized.exists():
        emb = harmonize_tokenize_embed_pipeline(
            adata=adata.copy(), sample_key=sample_key, batch_key=batch_key, model_folder_path=MODEL,
            cache_directory_path=str(root / 'cache_benchmark_cells'), min_cells_per_gene=0, batch_size=128,
            save_dataset_path=str(tokenized))
        info['zero_shot_check'] = zero_shot_check(emb, dataset)
        info['zero_shot_collapse'] = {k: collapse_stats(emb.obsm[k]) for k in ['cell_emb', 'spatial_cell_emb']}
        del emb
    tok = load_from_disk(str(tokenized))
    tok_ids = [str(c) for c in tok['cell_id']]
    if set(tok_ids) != bench_ids or len(tok_ids) != len(bench_ids):
        raise ValueError(f'Tokenized cells differ from the benchmark cells ({len(tok_ids)} vs {len(bench_ids)}).')
    cols = [c for c in tok.column_names if c != 'cell_id']
    print(f'{dataset}: {len(tok)} cells, sections {adata.obs["section"].value_counts().to_dict()}', flush=True)

    # 2. Self-supervised fine-tuning on all cells (no labels)
    # SSL_BATCH_SIZE: smaller batch for GPUs with < 80 GB (as the lymph node run, batch 72); default BATCH_SIZE
    batch = int(os.environ.get('SSL_BATCH_SIZE', BATCH_SIZE))
    args_ssl, n_steps = ssl_args(len(tok), n_workers, 'a16', batch, max_epochs=max_epochs)
    print(f'SSL batch size {batch}', flush=True)
    args_ssl['seed'] = seed
    args_ssl['finetune'].update(RECIPES[recipe])
    info.update(settings=args_ssl, steps=n_steps, max_epochs=max_epochs)
    model_dir = root / 'model'
    if (model_dir / 'model_checkpoint.pt').exists():
        print(f'Fine-tuned model exists, reused: {model_dir}', flush=True)
    else:
        train = tok.shuffle(seed=seed)
        train.set_format(type='torch', columns=cols, output_all_columns=True)
        print(f'SSL fine-tuning: {args_ssl["finetune"]["num_epochs"]} epochs, {n_steps} steps', flush=True)
        run_dir = finetune_self_supervised(args=args_ssl, dataset=train, save_folder_path=str(root / 'ssl'),
                                           run_name='run')
        prepare_finetuned_model(finetuned_checkpoint_dir=run_dir, pretrained_model_dir=MODEL,
                                output_dir=str(model_dir), use_peft=True)
        info['epoch_loss'] = {int(p.stem.split('_')[-1]): float(torch.load(p, map_location='cpu').get('loss', np.nan))
                              for p in Path(run_dir).glob('checkpoint_epoch_*.pt')}
        info['run_dir'] = str(run_dir)
    info['model_dir'] = str(model_dir)

    # 3. Embed with the EMA target encoder and with the context encoder
    labels = adata.obs.set_index('cell_id')['cell_type_gt'].astype(str)
    section = adata.obs.set_index('cell_id')['section'].astype(str)
    tok.set_format(type='torch', columns=cols, output_all_columns=True)
    info['collapse_check'] = {}
    for suffix, folder in [('', str(model_dir)), ('_context', context_model(model_dir))]:
        emb = embed_dataset(tok, folder, batch_size=128, num_workers=n_workers)
        obs = ad.AnnData(obs={'cell_id': tok_ids}).obs
        obs.index = tok_ids
        obs['section'] = section.loc[tok_ids].values
        obs['cell_type_gt'] = labels.loc[tok_ids].values
        out = ad.AnnData(obs=obs, obsm={k: np.asarray(emb[k], dtype=np.float32) for k in KEYS})
        if any(len(out.obsm[k]) != len(tok_ids) for k in KEYS):
            raise ValueError('Embedding rows differ from the tokenized cells.')
        out.write_h5ad(OUT / f'{dataset}{suffix}_embedded.h5ad')
        info['collapse_check'][suffix or '_target'] = {k: collapse_stats(out.obsm[k]) for k in KEYS[:2]}
        print(f'Embedded{suffix or " (target)"}: {info["collapse_check"][suffix or "_target"]}', flush=True)

    info.update(seconds=time.time() - start, torch=torch.__version__)
    with open(OUT / f'{dataset}_run_info.json', 'w') as f:
        json.dump(info, f, indent=2, default=str)
    print(f'{dataset}: done in {(time.time() - start) / 3600:.1f} h', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SSL TERRA fine-tuning on a cell-type benchmark dataset.')
    parser.add_argument('--run', type=int, default=int(os.environ.get('LSB_JOBINDEX', 0)),
                        help=f'1-based position in RUNS (default LSB_JOBINDEX): {RUNS}')
    a = parser.parse_args()
    if not 1 <= a.run <= len(RUNS):
        raise SystemExit(f'Give --run 1-{len(RUNS)} or run as array job.')
    print(f'Run {a.run}: {RUNS[a.run - 1]}', flush=True)
    main(*RUNS[a.run - 1])
