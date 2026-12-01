"""
Self-supervised (I-JEPA) fine-tuning of TERRA on the 3 eczema benchmark sections, without labels.

Data: xhs1000-39b_1p benchmark sections batch11 (BK18), batch19 (BK39), batch32 (BK30), the cells of the cell-type
benchmark (tokenized once by terra_finetune_cell_type.py --step prepare; its zero-shot cell_emb equals the
benchmark's). Labels are never used.

Runs (--run, or LSB_JOBINDEX 1-4):
    fold1, fold2, fold3   leave one section out: fine-tuned on the other two sections (SECTIONS[k-1] held out)
    all                   fine-tuned on all 3 sections
Each run embeds all 3 sections with the fine-tuned model (for the folds, only the held-out section is used in the
benchmark; the others are kept for checks and later tasks).

Fine-tuning: terra.training.finetune_self_supervised (sb75/terra; I-JEPA objective of pretraining, LoRA adapters on
qkv/proj/fc1/fc2 of the encoder and predictor, base weights frozen, target encoder updated by EMA), with the settings
of the only existing self-supervised fine-tuning config (sb75 terra-reproducibility
analysis/Transfer_learning_visium/config_Visium_IJEPA.yaml): LoRA rank 16, alpha 256, dropout 0.1; lr 1e-3 with 2
warm-up epochs from 1e-5, final 1e-5; weight decay 0.04 -> 0.4; EMA 0.9995 -> 1.0; smooth L1 loss; gradient
clipping 2.0; bf16; batch size 144; 20 epochs; gene masks sampled as in pretraining. Seed 0. The last epoch is used
(no validation in self-supervised fine-tuning). Embedding: prepare_finetuned_model (LoRA merged; the target encoder,
which embed_dataset uses, holds the EMA weights) and terra.inference.embed.embed_dataset as for the zero-shot
benchmark embedding (cell_emb: cell-only context, spatial_cell_emb: with the neighbourhood).

Outputs:
    WORK/ssl/<run>/run/                 checkpoints (every 5 epochs), params.yaml
    WORK/ssl/<run>/model/               embeddable model folder (as the pretrained bundle)
    artifacts/benchmarking/human_cell_type/terra_ssl/<run>_embedded.h5ad   all 3 sections: obsm cell_emb,
                                        spatial_cell_emb; obs cell_id, section, cell_type_gt (labels only for scoring)
    artifacts/benchmarking/human_cell_type/terra_ssl/<run>_run_info.json   sections, settings, losses, versions
    --encoder context: no training; the same files as <run>_context_* embedded with the fine-tuned context encoder
                                        (context_model: the EMA target encoder collapses with this recipe)

Usage (terra environment, GPU; terra_ssl_finetune.lsf, array [1-4]):
    python terra_ssl_finetune.py --run fold1
"""

import argparse
import json
import logging
import os
import time
from pathlib import Path

os.environ.setdefault('NUMBA_CPU_NAME', 'generic')

import anndata as ad
import numpy as np

SECTIONS = ['1000_batch11', '1000_batch19', '1000_batch32']
RUNS = ['fold1', 'fold2', 'fold3', 'all']            # LSB_JOBINDEX 1-4
MODEL = '/nfs/team361/sb75/terra-reproducibility/artifacts/models/01112025_081731_614'
REPO = Path(__file__).resolve().parents[3]
CELL_TYPE_DIR = REPO / 'artifacts' / 'benchmarking' / 'human_cell_type'
OUT = CELL_TYPE_DIR / 'terra_ssl'
WORK = Path(os.environ.get('TERRA_FT_WORK',
                           f'/lustre/scratch126/cellgen/lotfollahi/{os.environ.get("USER", "user")}/'
                           'human_cell_type_finetune'))
TOKENIZED = WORK / 'tokenized.dataset'       # terra_finetune_cell_type.py --step prepare
PREPARED = CELL_TYPE_DIR / 'terra_finetuned' / 'prepared.h5ad'
SEED = 0


def ssl_args(n_workers):
    """config_Visium_IJEPA.yaml (finetune and data settings); model paths set per run."""
    return {
        'seed': SEED,
        'model': {'pretrained_checkpoint_path': MODEL},
        'data': {'batch_size': 144, 'pin_memory': True, 'num_workers': n_workers, 'drop_last': True,
                 'sample_segments': False, 'sample_gene_masks': True},
        'finetune': {'num_epochs': 20, 'lr': 0.001, 'warmup_epochs': 2, 'start_lr': 1e-05, 'final_lr': 1e-05,
                     'weight_decay': 0.04, 'final_weight_decay': 0.4, 'ema_momentum': 0.9995,
                     'final_ema_momentum': 1.0, 'loss_fn_type': 'smooth_l1', 'clip_grad': 2.0,
                     'use_bfloat16': True, 'use_peft': True, 'peft_method': 'lora', 'peft_rank': 16,
                     'peft_alpha': 256, 'peft_dropout': 0.1, 'peft_bias': 'none',
                     'peft_target_modules': ['qkv', 'proj', 'fc1', 'fc2'], 'save_every': 5},
    }


def context_model(model_dir):
    """Copy of a prepared fine-tuned model folder whose target encoder (the one embed_dataset uses) is replaced by the
    fine-tuned context encoder with its LoRA adapters merged (prepare_finetuned_model's 'encoder').

    With the Visium recipe the EMA target encoder collapses during fine-tuning (all cells embedded almost identically,
    from epoch 5 on), while the context encoder it averages does not; embedding with the context encoder sidesteps
    the EMA. Written next to the folder as <model_dir>_context (reused if present).
    """
    import shutil
    import torch
    src = Path(model_dir)
    dst = src.with_name(src.name + '_context')
    if (dst / 'model_checkpoint.pt').exists():
        return str(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.name != 'model_checkpoint.pt':
            shutil.copy2(f, dst / f.name)
    ckpt = torch.load(src / 'model_checkpoint.pt', map_location='cpu', weights_only=False)
    if set(ckpt['encoder']) != set(ckpt['target_encoder']):
        raise ValueError(f'{src}: encoder and target encoder parameters differ.')
    ckpt['target_encoder'] = ckpt['encoder']
    ckpt['embedding_encoder'] = 'context encoder (LoRA merged), not the EMA target encoder'
    torch.save(ckpt, dst / 'model_checkpoint.pt')
    return str(dst)


def train_sections(run):
    if run == 'all':
        return list(SECTIONS)
    held_out = SECTIONS[int(run[-1]) - 1]
    return [s for s in SECTIONS if s != held_out]


def section_of(cell_id):
    return '_'.join(cell_id.split('_')[:2])


def main(run, smoke=False, encoder='target'):
    import scanpy as sc
    import torch
    from datasets import load_from_disk
    from terra.inference.embed import embed_dataset
    from terra.training.finetune_self_supervised import finetune_self_supervised, prepare_finetuned_model

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(levelname)s %(message)s')
    start = time.time()
    out_dir = WORK / 'ssl_smoke' if smoke else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    run_work = WORK / ('ssl_smoke' if smoke else 'ssl') / run
    n_workers = int(os.environ.get('LSB_DJOB_NUMPROC', 4))
    train = train_sections(run)

    dataset = load_from_disk(str(TOKENIZED))
    sections = [section_of(c) for c in dataset['cell_id']]
    if set(sections) != set(SECTIONS):
        raise ValueError(f'Unexpected sections in {TOKENIZED}: {sorted(set(sections))}')
    train_idx = [i for i, s in enumerate(sections) if s in train]
    if smoke:   # pipeline check on CPU: 8 training cells, 1 epoch, 8 embedded cells
        train_idx = train_idx[:8]
    train_ds = dataset.select(train_idx).shuffle(seed=SEED)
    train_ds.set_format(type='torch', columns=[c for c in train_ds.column_names if c != 'cell_id'],
                        output_all_columns=True)
    print(f'Run {run}: SSL fine-tuning on {train} ({len(train_ds)} cells, no labels)', flush=True)

    # 1. Self-supervised fine-tuning
    args = ssl_args(n_workers)
    if smoke:
        args['data'].update(batch_size=2, pin_memory=False)
        args['finetune'].update(num_epochs=1, warmup_epochs=0, save_every=1, use_bfloat16=False)
    suffix = '' if encoder == 'target' else '_context'
    if encoder == 'context':   # embed only, with the context encoder of the existing run
        run_dir = str(run_work / 'run')
        model_dir = context_model(run_work / 'model')
        print(f'Run {run}: fine-tuning skipped; embedding with the context encoder ({model_dir})', flush=True)
    else:
        run_dir = finetune_self_supervised(args=args, dataset=train_ds, save_folder_path=str(run_work),
                                           run_name='run')
        # 2. Embeddable model folder (LoRA merged, last epoch)
        model_dir = prepare_finetuned_model(finetuned_checkpoint_dir=run_dir, pretrained_model_dir=MODEL,
                                            output_dir=str(run_work / 'model'), use_peft=True)

    # 3. Embed all 3 sections as the zero-shot benchmark embedding
    full = load_from_disk(str(TOKENIZED))
    if smoke:
        full = full.select(range(8))
    cell_ids = [str(c) for c in full['cell_id']]   # embed_dataset returns rows in dataset order (no ids)
    full.set_format(type='torch', columns=[c for c in full.column_names if c != 'cell_id'],
                    output_all_columns=True)
    emb = embed_dataset(full, model_dir, batch_size=128, num_workers=n_workers)
    if len(emb['cell_emb']) != len(cell_ids):
        raise ValueError(f"{len(emb['cell_emb'])} embeddings for {len(cell_ids)} cells.")

    prepared = ad.read_h5ad(PREPARED)
    labels = prepared.obs.set_index('cell_id')['cell_type_gt'].astype(str)
    if smoke:
        labels = labels.loc[cell_ids]
    if set(cell_ids) != set(labels.index):
        raise ValueError('Embedded cells differ from the prepared benchmark cells.')
    obs = ad.AnnData(obs={'cell_id': cell_ids}).obs
    obs.index = cell_ids
    obs['section'] = [section_of(c) for c in cell_ids]
    obs['cell_type_gt'] = labels.loc[cell_ids].values
    obs['used_for_finetuning'] = obs['section'].isin(train)
    out = ad.AnnData(obs=obs, obsm={'cell_emb': np.asarray(emb['cell_emb'], dtype=np.float32),
                                    'spatial_cell_emb': np.asarray(emb['spatial_cell_emb'], dtype=np.float32)})
    out.write_h5ad(out_dir / f'{run}{suffix}_embedded.h5ad')

    ckpts = sorted(Path(run_dir).glob('checkpoint_epoch_*.pt'), key=lambda p: int(p.stem.split('_')[-1]))
    losses = {int(p.stem.split('_')[-1]): float(torch.load(p, map_location='cpu').get('loss', np.nan))
              for p in ckpts}
    info = dict(run=run, train_sections=train,
                held_out_section=None if run == 'all' else SECTIONS[int(run[-1]) - 1],
                n_train_cells=len(train_ds), n_embedded_cells=len(cell_ids), labels_used=False,
                pretrained_model=MODEL, settings=args, recipe='config_Visium_IJEPA.yaml (sb75 '
                'terra-reproducibility analysis/Transfer_learning_visium)', epoch_used=max(losses) if losses else None,
                epoch_loss=losses, run_dir=run_dir, model_dir=model_dir, embedding_encoder=encoder, seconds=time.time() - start,
                versions=dict(torch=torch.__version__, scanpy=sc.__version__, anndata=ad.__version__))
    with open(out_dir / f'{run}{suffix}_run_info.json', 'w') as f:
        json.dump(info, f, indent=2, default=str)
    print(f'Run {run}: done in {(time.time() - start) / 3600:.1f} h; losses {losses}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Self-supervised TERRA fine-tuning on the eczema sections.')
    parser.add_argument('--run', choices=RUNS, default=None, help='Default: RUNS[LSB_JOBINDEX - 1].')
    parser.add_argument('--smoke', action='store_true',
                        help='CPU pipeline check (8 cells, 1 epoch, 8 embedded cells; outputs under WORK/ssl_smoke).')
    parser.add_argument('--encoder', choices=['target', 'context'], default='target',
                        help="'context': no training; embed with the context encoder of the existing run "
                             "(context_model), outputs <run>_context_*.")
    a = parser.parse_args()
    index = int(os.environ.get('LSB_JOBINDEX', 0))
    run = a.run or (RUNS[index - 1] if 1 <= index <= len(RUNS) else None)
    if run is None:
        raise SystemExit('Give --run or run as array job [1-4].')
    main(run, smoke=a.smoke, encoder=a.encoder)
