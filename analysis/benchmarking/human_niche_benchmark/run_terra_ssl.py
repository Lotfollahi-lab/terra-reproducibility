"""TERRA-96M fine-tuned self-supervised (no labels) on all sections of a benchmark dataset (method ``terra_ssl``).

Same objective and settings as the eczema runs (human_benchmarking/terra_ssl_finetune.py: I-JEPA objective of
pretraining, LoRA r16/alpha 256 on qkv/proj/fc1/fc2 of encoder and predictor, base weights frozen, target encoder by
EMA; config_Visium_IJEPA.yaml of sb75 terra-reproducibility analysis/Transfer_learning_visium), except the length:
every dataset gets the same number of optimizer steps as the eczema run on all 3 sections (TARGET_STEPS = 372 steps
x 20 epochs), so num_epochs = max(1, round(TARGET_STEPS / steps per epoch)); warm-up stays 10% of training
(warmup_epochs = 0.1 x num_epochs) and the EMA/lr/weight-decay schedules span the whole run as before. Datasets with
more than TARGET_STEPS x 144 cells get one epoch (more steps than TARGET_STEPS; recorded in the run info).
At most MAX_EPOCHS = 20 epochs (the eczema run's 20 passes): small datasets would otherwise pass over the same cells
many more times than in the calibration run (lymph node chln3004-1b_1p at batch 72 and thymus vht3006-22b_1p: 27).
Capped runs are written to SSL_ROOT/<recipe>_max20ep/<dataset>/ (earlier uncapped runs stay where they are).

Recipes (--recipe; settings in RECIPES):
    repo  config_Visium_IJEPA.yaml as above (lr 1e-3, LoRA alpha 256, EMA 0.9995 -> 1): methods terra_ssl and
          terra_ssl_context. Collapses (eczema sweep: mean cosine 1.0 within 2-3 epochs).
    a16   lr 1e-3, LoRA alpha 16, EMA 0.996 -> 1, otherwise as repo: methods terra_ssl_a16 and terra_ssl_a16_context.
          Best non-collapsing config of the eczema sweep (human_benchmarking/terra_ssl_sweep.py, collect_ssl_sweep.py).
    lr1e-4  lr 1e-4, LoRA alpha 256, EMA 0.996 -> 1: methods terra_ssl_lr1e-4(_context); fallback for datasets where
          a16 collapses.
    lr1e-5  lr 1e-5 (= start and final lr: constant), LoRA alpha 256, EMA 0.996 -> 1: method terra_ssl_lr1e-5; the
          gentle setting of the eczema sweep (best 15-NN cell-type accuracy, smallest change of the embedding
          geometry), run on the paper datasets as a second, pre-specified configuration next to a16.
Collapse is checked without labels after embedding (mean pairwise cosine and effective rank of 2000 random cells,
next to the zero-shot TERRA embedding; run info 'collapse_check', warning when the mean cosine is >= 0.9).

Fine-tuned on every benchmark cell of the dataset and scored on the same cells (transductive, like scVI fitted on
the scored sections); labels are never used.

Steps (one GPU job, run via run_method.lsf / job_wrapper.sh like run_terra.py, which scores the embedding):
    1. tokenize with harmonize_tokenize_embed_pipeline exactly as run_terra.py (kept on lustre in SSL_ROOT for reuse;
       its zero-shot neighborhood_emb is compared with the benchmark's terra embedding as a check)
    2. fine-tune (skipped with --model_dir, e.g. the eczema model of terra_ssl_finetune.py --run all)
    3. prepare_finetuned_model (LoRA merged) and embed_dataset -> cell_emb, neighborhood_emb, spatial_cell_emb
    4. save_embedding(method 'terra_ssl', neighborhood_emb), scored by job_wrapper.sh as every method
--encoder context (method terra_ssl_context): steps 1, 3, 4 only, embedding with the fine-tuned context encoder
(terra_ssl_finetune.context_model) instead of the EMA target encoder, which collapses with this recipe.

Tokenized data stay in SSL_ROOT/<dataset>/ (shared by the recipes); checkpoints and model folder in
SSL_ROOT/<dataset>/ (repo) or SSL_ROOT/<recipe>/<dataset>/ (not in the job folder that job_wrapper.sh removes), for
the other downstream tasks.

Usage (terra environment, GPU):
    SCRIPT=run_terra_ssl.py PYTHON_ENV=PYTHON_TERRA DATASET=chr78-11b_1p bsub ... < run_method.lsf
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import terra
from datasets import load_from_disk
from terra import harmonize_tokenize_embed_pipeline
from terra.inference.embed import embed_dataset
from terra.training.finetune_self_supervised import finetune_self_supervised, prepare_finetuned_model

sys.path.append(str(Path(__file__).parent))
from bench_utils import (FINAL_OUTPUT_FOLDER_PATH, SECTION_KEY, git_commit,  # noqa: E402
                         load_benchmark_dataset, save_embedding)
from run_terra import TERRA_MODELS  # noqa: E402
sys.path.append(str(Path(__file__).resolve().parents[1] / 'human_benchmarking'))
from terra_ssl_finetune import context_model  # noqa: E402

METHOD = 'terra_ssl'
EMB_KEY = 'neighborhood_emb'
MODEL = TERRA_MODELS['96m']
TERRA_SOURCE = Path(terra.__file__).resolve().parents[2]
SSL_ROOT = Path(os.environ.get('TERRA_SSL_ROOT',
                               f'/lustre/scratch126/cellgen/lotfollahi/{os.environ.get("USER", "user")}/terra_ssl_niche'))
SEED = 0
BATCH_SIZE = 144
TARGET_STEPS = 372 * 20     # eczema run on all 3 sections: 53,655 cells // 144 = 372 steps per epoch, 20 epochs
MAX_EPOCHS = 20             # never more passes over the data than the eczema run
RECIPES = {
    'repo': dict(lr=1e-3, peft_alpha=256, ema_momentum=0.9995),
    'a16': dict(lr=1e-3, peft_alpha=16, ema_momentum=0.996),
    'lr1e-4': dict(lr=1e-4, peft_alpha=256, ema_momentum=0.996),
    'lr1e-5': dict(lr=1e-5, peft_alpha=256, ema_momentum=0.996),
}
N_COLLAPSE_CELLS = 2000


def ssl_args(n_cells, n_workers, recipe='repo', batch_size=BATCH_SIZE, max_epochs=None):
    """config_Visium_IJEPA.yaml settings with the step budget and the recipe's lr, LoRA alpha and EMA momentum."""
    steps_per_epoch = n_cells // batch_size
    num_epochs = max(1, round(TARGET_STEPS / steps_per_epoch))
    if max_epochs is not None:
        num_epochs = min(num_epochs, max_epochs)
    return {
        'seed': SEED,
        'model': {'pretrained_checkpoint_path': MODEL},
        'data': {'batch_size': batch_size, 'pin_memory': True, 'num_workers': n_workers, 'drop_last': True,
                 'sample_segments': False, 'sample_gene_masks': True},
        'finetune': {'num_epochs': num_epochs, 'lr': 0.001, 'warmup_epochs': 0.1 * num_epochs, 'start_lr': 1e-05,
                     'final_lr': 1e-05, 'weight_decay': 0.04, 'final_weight_decay': 0.4, 'ema_momentum': 0.9995,
                     'final_ema_momentum': 1.0, 'loss_fn_type': 'smooth_l1', 'clip_grad': 2.0,
                     'use_bfloat16': True, 'use_peft': True, 'peft_method': 'lora', 'peft_rank': 16,
                     'peft_alpha': 256, 'peft_dropout': 0.1, 'peft_bias': 'none',
                     'peft_target_modules': ['qkv', 'proj', 'fc1', 'fc2'],
                     'save_every': max(1, num_epochs // 4)} | RECIPES[recipe],
    }, steps_per_epoch * num_epochs


def collapse_stats(x, seed=SEED):
    """Mean pairwise cosine and effective rank (participation ratio of the covariance eigenvalues) of a sample."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.random.default_rng(seed).choice(len(x), min(N_COLLAPSE_CELLS, len(x)), replace=False)]
    u = x / np.linalg.norm(x, axis=1, keepdims=True)
    n = len(u)
    cos = ((u @ u.T).sum() - n) / (n * (n - 1))
    ev = np.clip(np.linalg.eigvalsh(np.cov(x, rowvar=False)), 0, None)
    return dict(mean_cos=float(cos), eff_rank=float(ev.sum() ** 2 / (ev ** 2).sum()))


def tokenize(adata, root, cache_dir, multi_section, batch_size):
    """run_terra.py's pipeline call, keeping the tokenized dataset; returns the zero-shot check."""
    tokenized = root / 'tokenized.dataset'
    if tokenized.exists():
        print(f'Tokenized data exists, reused: {tokenized}')
        return tokenized, None
    emb = harmonize_tokenize_embed_pipeline(
        adata=adata.copy(), sample_key=SECTION_KEY if multi_section else None, batch_key='terra_batch',
        model_folder_path=MODEL, cache_directory_path=str(cache_dir), min_cells_per_gene=0,
        batch_size=batch_size, save_dataset_path=str(tokenized))
    check = None
    zs_path = (Path(FINAL_OUTPUT_FOLDER_PATH) / 'terra'
               / f'{adata.uns["benchmark"]["dataset_name"]}_terra_embedded_clustered.h5ad')
    if zs_path.exists():
        import anndata as ad
        zs = ad.read_h5ad(zs_path)
        common = emb.obs_names.intersection(zs.obs_names)
        a = np.asarray(emb[common].obsm[EMB_KEY], dtype=np.float64)
        b = np.asarray(zs[common].obsm[EMB_KEY], dtype=np.float64)
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        check = dict(n_cells=len(common), cos_min=float(cos.min()), cos_mean=float(cos.mean()))
        print(f'Zero-shot check vs {zs_path.name}: {check}', flush=True)
    return tokenized, check


def main(args):
    start = time.time()
    adata = load_benchmark_dataset(args.dataset, subsample=args.smoke or None)
    dataset = args.dataset
    tok_root = SSL_ROOT / ('smoke' if args.smoke else '') / dataset
    _, uncapped_steps = ssl_args(adata.n_obs, 1, args.recipe, args.ssl_batch_size)
    _, capped_steps = ssl_args(adata.n_obs, 1, args.recipe, args.ssl_batch_size, max_epochs=args.max_epochs)
    capped = capped_steps < uncapped_steps
    run_name = args.recipe + (f'_max{args.max_epochs}ep' if capped else '')
    root = (tok_root if run_name == 'repo' else SSL_ROOT / ('smoke' if args.smoke else '') / run_name / dataset)
    root.mkdir(parents=True, exist_ok=True)
    cell_ids = adata.obs_names.astype(str)
    multi_section = adata.obs[SECTION_KEY].nunique() > 1
    n_workers = int(os.environ.get('LSB_DJOB_NUMPROC', 4))
    cache_dir = Path(os.environ.get('BENCH_CACHE_DIR', tok_root / 'cache')) / dataset
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f'{dataset}: {adata.n_obs} cells, {adata.obs[SECTION_KEY].nunique()} sections; '
          f'CUDA {torch.cuda.is_available()}', flush=True)

    # 1. Tokenize
    tokenized, zs_check = tokenize(adata, tok_root, cache_dir, multi_section, args.batch_size)
    tok = load_from_disk(str(tokenized))
    tok_ids = [str(c) for c in tok['cell_id']]
    if set(tok_ids) != set(cell_ids) or len(tok_ids) != len(cell_ids):
        raise ValueError(f'Tokenized cells differ from the benchmark cells ({len(tok_ids)} vs {len(cell_ids)}).')
    cols = [c for c in tok.column_names if c != 'cell_id']

    # 2. Self-supervised fine-tuning (all cells, no labels)
    args_ssl, n_steps = ssl_args(len(tok), n_workers, args.recipe, args.ssl_batch_size, max_epochs=args.max_epochs)
    if args.smoke:   # CPU pipeline check: 2 steps of batch 2
        tok_train = tok.select(range(4))
        args_ssl['data'].update(batch_size=2, pin_memory=False)
        args_ssl['finetune'].update(num_epochs=1, warmup_epochs=0, save_every=1, use_bfloat16=False)
    else:
        tok_train = tok
    losses, run_dir = {}, None
    if args.encoder == 'context':   # embed only, with the context encoder of the existing fine-tuned model
        model_dir = context_model(args.model_dir or root / 'model')
        run_dir = None if args.model_dir else root / 'ssl' / 'run'
        print(f'Fine-tuning skipped; context encoder model {model_dir}')
    elif args.model_dir:
        model_dir = args.model_dir
        print(f'Fine-tuning skipped; model {model_dir}')
    else:
        train = tok_train.shuffle(seed=SEED)
        train.set_format(type='torch', columns=cols, output_all_columns=True)
        print(f'SSL fine-tuning: {len(train)} cells, {args_ssl["finetune"]["num_epochs"]} epochs, {n_steps} steps',
              flush=True)
        run_dir = finetune_self_supervised(args=args_ssl, dataset=train, save_folder_path=str(root / 'ssl'),
                                           run_name='run')
        model_dir = prepare_finetuned_model(finetuned_checkpoint_dir=run_dir, pretrained_model_dir=MODEL,
                                            output_dir=str(root / 'model'), use_peft=True)
        for p in sorted(Path(run_dir).glob('checkpoint_epoch_*.pt'), key=lambda p: int(p.stem.split('_')[-1])):
            losses[int(p.stem.split('_')[-1])] = float(torch.load(p, map_location='cpu').get('loss', np.nan))
        print(f'Losses {losses}', flush=True)

    # 3. Embed every cell with the fine-tuned model (rows in dataset order), back to benchmark order
    tok.set_format(type='torch', columns=cols, output_all_columns=True)
    emb = embed_dataset(tok, model_dir, batch_size=args.batch_size, num_workers=n_workers)
    order = dict(zip(tok_ids, range(len(tok_ids))))
    idx = np.array([order[c] for c in cell_ids])
    for key in ['cell_emb', 'neighborhood_emb', 'spatial_cell_emb']:
        if len(emb[key]) != len(tok_ids):
            raise ValueError(f'{key}: {len(emb[key])} rows for {len(tok_ids)} cells.')
        adata.obsm[key] = np.asarray(emb[key], dtype=np.float32)[idx]

    collapse = {key: collapse_stats(adata.obsm[key]) for key in ['cell_emb', EMB_KEY]}
    zs_path = Path(FINAL_OUTPUT_FOLDER_PATH) / 'terra' / f'{dataset}_terra_embedded_clustered.h5ad'
    if zs_path.exists() and not args.smoke:
        import anndata as ad
        zs = ad.read_h5ad(zs_path, backed='r')
        idx_zs = zs.obs_names.get_indexer(cell_ids)
        for key in ['cell_emb', EMB_KEY]:
            if key in zs.obsm:
                collapse[f'zero_shot_{key}'] = collapse_stats(np.asarray(zs.obsm[key])[idx_zs])
    print(f'Collapse check: {collapse}', flush=True)
    if collapse[EMB_KEY]['mean_cos'] >= 0.9:
        print(f'WARNING: {EMB_KEY} looks collapsed (mean pairwise cosine {collapse[EMB_KEY]["mean_cos"]:.3f})',
              flush=True)

    if args.smoke:
        print(f'Smoke done: {adata.n_obs} cells embedded, keys {list(adata.obsm)}; '
              f'cos(neighborhood_emb, spatial_cell_emb) row 0 = '
              f'{float(np.dot(adata.obsm[EMB_KEY][0], adata.obsm["spatial_cell_emb"][0]) / (np.linalg.norm(adata.obsm[EMB_KEY][0]) * np.linalg.norm(adata.obsm["spatial_cell_emb"][0]))):.3f}')
        return
    # 4. Save for scoring
    base = (METHOD if args.recipe == 'repo' else f'{METHOD}_{args.recipe}') + (
        '' if args.max_epochs == MAX_EPOCHS else f'_max{args.max_epochs}ep')
    method = base if args.encoder == 'target' else f'{base}_context'
    save_embedding(adata, method, EMB_KEY, dict(
        embedding_seconds=time.time() - start,
        params=dict(model=MODEL, labels_used=False, train_cells='all benchmark cells (transductive)',
                    model_dir=str(model_dir), run_dir=None if run_dir is None else str(run_dir),
                    reused_model=bool(args.model_dir) or args.encoder == 'context', embedding_encoder=args.encoder,
                    target_steps=TARGET_STEPS, max_epochs=args.max_epochs, epoch_capped=capped,
                    steps_without_cap=uncapped_steps, ssl_root=str(root),
                    steps=None if args.model_dir else n_steps, settings=args_ssl,
                    epoch_loss=losses, zero_shot_tokenization_check=zs_check, collapse_check=collapse,
                    recipe_name=args.recipe, recipe_settings=RECIPES[args.recipe], ssl_batch_size=args.ssl_batch_size,
                    recipe='config_Visium_IJEPA.yaml (sb75 terra-reproducibility analysis/Transfer_learning_visium), '
                           'step budget of the eczema run'
                           + ('' if args.recipe == 'repo' else f', with {RECIPES[args.recipe]}'),
                    terra_source=f'{TERRA_SOURCE} @ {git_commit(TERRA_SOURCE)}',
                    sample_key=SECTION_KEY if multi_section else None, batch_size=args.batch_size)))
    with open(root / f'run_info{"" if args.encoder == "target" else "_context"}.json', 'w') as f:
        json.dump(dict(dataset=dataset, model_dir=str(model_dir), losses=losses, steps=n_steps,
                       zero_shot_check=zs_check, collapse_check=collapse, recipe=args.recipe,
                       seconds=time.time() - start), f, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--batch_size', type=int, default=128, help='Tokenization/embedding batch size.')
    parser.add_argument('--model_dir', default=None,
                        help='Embed with this fine-tuned model folder instead of fine-tuning.')
    parser.add_argument('--encoder', choices=['target', 'context'], default='target',
                        help="'context' (method terra_ssl_context): no training; embed with the context encoder "
                             '(LoRA merged) of the fine-tuned model in SSL_ROOT/<dataset>/model, or of --model_dir; '
                             'the EMA target encoder collapses with this recipe.')
    parser.add_argument('--recipe', choices=list(RECIPES), default='repo',
                        help='Fine-tuning settings (RECIPES); non-repo recipes write SSL_ROOT/<recipe>/<dataset>/ '
                             'and methods terra_ssl_<recipe>[_context].')
    parser.add_argument('--ssl_batch_size', type=int, default=BATCH_SIZE,
                        help='Fine-tuning batch size (default 144 as the recipe; smaller for GPU memory, the step '
                             'budget stays TARGET_STEPS).')
    parser.add_argument('--max_epochs', type=int, default=MAX_EPOCHS,
                        help='Epoch cap (default MAX_EPOCHS); another cap -> method terra_ssl_<recipe>_max<N>ep '
                             '(configuration sweep on the non-paper datasets).')
    parser.add_argument('--smoke', type=int, default=0, metavar='N_CELLS',
                        help='CPU pipeline check on N_CELLS random cells (>= 11 per section), 2 training steps; '
                             'outputs in SSL_ROOT/smoke, nothing saved for scoring.')
    main(parser.parse_args())
