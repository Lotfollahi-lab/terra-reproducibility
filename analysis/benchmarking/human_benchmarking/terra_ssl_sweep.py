"""
Hyperparameter sweep for self-supervised (I-JEPA) TERRA fine-tuning, with a collapse check after every saved epoch.

With the recipe of config_Visium_IJEPA.yaml (terra_ssl_finetune.py) the embeddings of the eczema sections collapse
within 5 epochs. This sweep varies the settings that control the stability of the I-JEPA objective and records, per
epoch, whether the embedding collapses, so that stable settings can be found before any full benchmark run.

Setup (fixed): fold1 of terra_ssl_finetune.py, i.e. fine-tuned on the eczema sections batch19 + batch32 (no labels),
batch11 held out; tokenized data of terra_finetune_cell_type.py --step prepare; everything else as
config_Visium_IJEPA.yaml (LoRA rank 16 on qkv/proj/fc1/fc2 of the encoder and predictor, base weights frozen, target
encoder by EMA, smooth L1, gradient clipping 2.0, bf16, batch 144, seed 0).

Grid (GRID below, one config per LSB_JOBINDEX; config 1 = the repo recipe, as control):
    lr               1e-5, 1e-4, 1e-3   (peak lr; warm-up start and final lr = min(1e-5, lr))
    peft_alpha       16 (LoRA scale 1), 256 (scale 16, repo)
    ema_momentum     0.996, 0.9995 (repo); final EMA momentum 1.0 as in the repo
    weight decay     0.04 fixed, 0.04 -> 0.4 (repo)

Collapse check, at epoch 0 (pretrained model) and every epoch in EVAL_EPOCHS: embed 1,000 held-out (batch11) and
1,000 training cells, with both the EMA target encoder (the encoder embed_dataset uses after prepare_finetuned_model)
and the context encoder (LoRA merged); per embedding (cell_emb, spatial_cell_emb) and cell set: mean pairwise cosine,
effective rank (participation ratio of the singular values), 15-NN majority-vote cell-type accuracy (labels used only
here). Zero-shot reference values: mean cosine about 0.45-0.50, effective rank 6-8, 15-NN accuracy 0.78-0.82.

Storage: checkpoints and temporary model folders are written to node-local disk (TMPDIR) and dropped with the job;
copied to OUT/<config name>/: metrics.csv, losses.csv, settings.json and the last checkpoint.

Usage (terra environment, GPU; terra_ssl_sweep.lsf, array [1-24]):
    python terra_ssl_sweep.py --config 1             # or LSB_JOBINDEX
    python terra_ssl_sweep.py --list                 # print the grid
    python terra_ssl_sweep.py --config 1 --smoke     # CPU pipeline check (tiny data, 1 epoch)
"""

import argparse
import itertools
import json
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path

os.environ.setdefault('NUMBA_CPU_NAME', 'generic')

import numpy as np
import pandas as pd

from terra_ssl_finetune import MODEL, PREPARED, SEED, TOKENIZED, context_model, section_of, ssl_args

FOLD_TRAIN = ['1000_batch19', '1000_batch32']
HELD_OUT = '1000_batch11'
N_EVAL = 1000                      # cells per set (held-out, training)
EVAL_EPOCHS = [1, 2, 3, 5, 8, 12, 16, 20]
OUT = Path(f'/lustre/scratch126/cellgen/lotfollahi/{os.environ.get("USER", "user")}/ssl_sweep')

GRID = [dict(lr=lr, peft_alpha=alpha, ema_momentum=ema, wd_schedule=wd)
        for lr, alpha, ema, wd in itertools.product([1e-3, 1e-4, 1e-5], [256, 16], [0.9995, 0.996],
                                                    ['0.04->0.4', '0.04'])]
assert GRID[0] == dict(lr=1e-3, peft_alpha=256, ema_momentum=0.9995, wd_schedule='0.04->0.4')   # repo recipe


def config_name(cfg):
    return (f"lr{cfg['lr']:g}_alpha{cfg['peft_alpha']}_ema{cfg['ema_momentum']:g}_"
            f"wd{cfg['wd_schedule'].replace('->', 'to')}")


def settings(cfg, n_workers, num_epochs):
    args = ssl_args(n_workers)
    ft = args['finetune']
    low = min(1e-5, cfg['lr'])
    ft.update(lr=cfg['lr'], start_lr=low, final_lr=low, peft_alpha=cfg['peft_alpha'],
              ema_momentum=cfg['ema_momentum'], final_ema_momentum=1.0, weight_decay=0.04,
              final_weight_decay=0.4 if cfg['wd_schedule'] == '0.04->0.4' else 0.04,
              num_epochs=num_epochs, save_every=1)
    return args


def collapse_stats(x, y):
    """Mean pairwise cosine, effective rank, 15-NN majority-vote accuracy."""
    from sklearn.neighbors import NearestNeighbors
    x = np.asarray(x, dtype=np.float64)
    n = x / np.linalg.norm(x, axis=1, keepdims=True)
    s = n.sum(0)
    mean_cos = float((s @ s - len(n)) / (len(n) * (len(n) - 1)))
    xc = x - x.mean(0)
    sv = np.linalg.svd(xc, compute_uv=False)
    eff_rank = float(sv.sum() ** 2 / (sv ** 2).sum())
    codes, yi = np.unique(y, return_inverse=True)
    idx = NearestNeighbors(n_neighbors=16).fit(xc).kneighbors(xc, return_distance=False)[:, 1:]
    votes = np.zeros((len(x), len(codes)), dtype=np.int32)
    np.add.at(votes, (np.repeat(np.arange(len(x)), 15), yi[idx].ravel()), 1)
    return dict(mean_cos=mean_cos, eff_rank=eff_rank, knn15_acc=float(np.mean(votes.argmax(1) == yi)))


def main(index, smoke=False):
    import anndata as ad
    import torch
    from datasets import load_from_disk
    from terra.inference.embed import embed_dataset
    from terra.training.finetune_self_supervised import finetune_self_supervised, prepare_finetuned_model

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(levelname)s %(message)s')
    start = time.time()
    cfg = GRID[index - 1]
    name = config_name(cfg) + ('_smoke' if smoke else '')
    out_dir = OUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    local = Path(tempfile.mkdtemp(prefix=f'ssl_sweep_{index}_', dir=os.environ.get('TMPDIR', '/tmp')))
    n_workers = int(os.environ.get('LSB_DJOB_NUMPROC', 4))
    num_epochs = 1 if smoke else max(EVAL_EPOCHS)
    eval_epochs = [1] if smoke else EVAL_EPOCHS
    print(f'Config {index}/{len(GRID)}: {name} | local work folder {local} | results {out_dir}', flush=True)

    dataset = load_from_disk(str(TOKENIZED))
    sections = np.array([section_of(c) for c in dataset['cell_id']])
    rng = np.random.default_rng(SEED)
    train_idx = np.flatnonzero(np.isin(sections, FOLD_TRAIN))
    n_eval = 16 if smoke else N_EVAL
    eval_sets = {'held_out': np.sort(rng.choice(np.flatnonzero(sections == HELD_OUT), n_eval, replace=False)),
                 'train': np.sort(rng.choice(train_idx, n_eval, replace=False))}
    if smoke:
        train_idx = train_idx[:8]
    train_ds = dataset.select(train_idx.tolist()).shuffle(seed=SEED)
    train_ds.set_format(type='torch', columns=[c for c in train_ds.column_names if c != 'cell_id'],
                        output_all_columns=True)

    labels = ad.read_h5ad(PREPARED).obs.set_index('cell_id')['cell_type_gt'].astype(str)
    eval_data = {}
    for set_name, idx in eval_sets.items():
        ds = dataset.select(idx.tolist())
        ids = [str(c) for c in ds['cell_id']]
        ds.set_format(type='torch', columns=[c for c in ds.column_names if c != 'cell_id'], output_all_columns=True)
        eval_data[set_name] = (ds, labels.loc[ids].values)

    rows = []

    def evaluate(epoch, encoder, model_dir):
        for set_name, (ds, y) in eval_data.items():
            emb = embed_dataset(ds, str(model_dir), batch_size=8 if smoke else 128, num_workers=n_workers)
            for key in ['cell_emb', 'spatial_cell_emb']:
                rows.append(dict(config=name, epoch=epoch, encoder=encoder, cells=set_name, embedding=key,
                                 **collapse_stats(emb[key], y)))
        last = [r for r in rows if r['epoch'] == epoch and r['encoder'] == encoder and r['embedding'] == 'cell_emb']
        print(f'  epoch {epoch:2d} {encoder:7s} cell_emb: ' + ' | '.join(
            f"{r['cells']} cos {r['mean_cos']:.3f} rank {r['eff_rank']:.1f} 15NN {r['knn15_acc']:.3f}" for r in last),
            flush=True)
        pd.DataFrame(rows).to_csv(out_dir / 'metrics.csv', index=False)

    evaluate(0, 'pretrained', MODEL)

    args = settings(cfg, n_workers, num_epochs)
    if smoke:
        args['data'].update(batch_size=2, pin_memory=False)
        args['finetune'].update(warmup_epochs=0, use_bfloat16=False)
    with open(out_dir / 'settings.json', 'w') as f:
        json.dump(dict(config_index=index, config=cfg, name=name, settings=args, fold_train=FOLD_TRAIN,
                       held_out=HELD_OUT, n_train_cells=len(train_ds), n_eval_cells=n_eval,
                       pretrained_model=MODEL, eval_epochs=eval_epochs), f, indent=2, default=str)

    run_dir = Path(finetune_self_supervised(args=args, dataset=train_ds, save_folder_path=str(local), run_name='run'))

    losses = []
    for ckpt in sorted(run_dir.glob('checkpoint_epoch_*.pt'), key=lambda p: int(p.stem.split('_')[-1])):
        epoch = int(ckpt.stem.split('_')[-1])
        losses.append(dict(epoch=epoch, loss=float(torch.load(ckpt, map_location='cpu',
                                                               weights_only=False).get('loss', np.nan))))
    pd.DataFrame(losses).to_csv(out_dir / 'losses.csv', index=False)

    for epoch in eval_epochs:
        model_dir = local / f'model_epoch{epoch}'
        prepare_finetuned_model(finetuned_checkpoint_dir=str(run_dir), pretrained_model_dir=MODEL,
                                output_dir=str(model_dir), use_peft=True, checkpoint_epoch=epoch)
        evaluate(epoch, 'ema', model_dir)
        evaluate(epoch, 'context', context_model(model_dir))
        shutil.rmtree(model_dir, ignore_errors=True)                       # node-local only
        shutil.rmtree(Path(str(model_dir) + '_context'), ignore_errors=True)

    last = max(int(p.stem.split('_')[-1]) for p in run_dir.glob('checkpoint_epoch_*.pt'))
    shutil.copy2(run_dir / f'checkpoint_epoch_{last}.pt', out_dir / f'checkpoint_epoch_{last}.pt')
    shutil.copy2(run_dir / 'params.yaml', out_dir / 'params.yaml') if (run_dir / 'params.yaml').exists() else None
    shutil.rmtree(local, ignore_errors=True)                               # node-local only
    print(f'Config {index}: done in {(time.time() - start) / 60:.0f} min -> {out_dir}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SSL fine-tuning sweep with per-epoch collapse check.')
    parser.add_argument('--config', type=int, default=None, help=f'1-{len(GRID)}; default LSB_JOBINDEX.')
    parser.add_argument('--smoke', action='store_true', help='CPU pipeline check (tiny data, 1 epoch).')
    parser.add_argument('--list', action='store_true', help='Print the grid and exit.')
    a = parser.parse_args()
    if a.list:
        for i, c in enumerate(GRID, 1):
            print(i, config_name(c))
        raise SystemExit
    index = a.config or int(os.environ.get('LSB_JOBINDEX', 0))
    if not 1 <= index <= len(GRID):
        raise SystemExit(f'Give --config 1-{len(GRID)} or run as array job.')
    main(index, smoke=a.smoke)
