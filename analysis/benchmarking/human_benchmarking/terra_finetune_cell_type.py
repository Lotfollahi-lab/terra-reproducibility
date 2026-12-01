"""
Fine-tuned TERRA for the human cell-type identification benchmark: 3-fold over the 3 eczema benchmark sections.

Data: xhs1000-39b_1p benchmark sections batch11 (BK18), batch19 (BK39), batch32 (BK30) (terra_benchmarking.ipynb,
cell-type section; the pretraining validation sections of hst_corpus_110m), cells with a `new_annotation` label.
Fold k: the k-th section is the test section; the model is fine-tuned on the other two (leave-one-section-out =
leave-one-patient-out). A stratified 10% of the training cells is the validation set for the learning-rate choice and
early stopping; test cells are used only for the final evaluation and the embedding.

Recipe of am84's niche/cell-transfer fine-tuning (terra-finetune_xhs_cell-transfer.yaml,
terra-finetune_single-outer-fold.py), via terra.training.finetune.finetune: pretrained TERRA-96M (target encoder),
block 11 attention (qkv, proj) and MLP (fc1, fc2) trainable, LayerNorm + linear head on the mean of the cell's gene
tokens (selection_type agg_cell), Adam, batch 500; lr in {1e-3, 1e-2} for 2 epochs each (best validation accuracy),
then up to 20 epochs with that lr, patience 2, best validation-loss state.

Context (control for the embedding type; --context): the classifier pools the cell's own gene tokens (agg_cell) of
- 'spatial': the full input (cell + neighbourhood tokens; the cell's tokens attend to the neighbourhood), as in
  am84's fine-tuning; zero-shot counterpart = TERRA's `spatial_cell_emb`;
- 'cell': the cell block only (the cell's own tokens; the neighbourhood is never seen), the context of TERRA's
  zero-shot `cell_emb` (the benchmark's TERRA embedding; return_layer_emb cell-only context).
Each context is fine-tuned separately, so the 2 x 2 design {zero-shot, fine-tuned} x {cell, spatial} separates the
effect of fine-tuning from the effect of the spatial context.

Embedding of the test section: the input of the classification head (mean of the cell's token outputs, layer-
normalised), i.e. the representation the classifier is trained on: `X_terra_ft` with the fine-tuned weights and
`X_terra_zs` with the pretrained weights (same context and pooling). --step check verifies on a few hundred cells that
the zero-shot head inputs equal layer_norm(cell_emb) ('cell') and layer_norm(spatial_cell_emb) ('spatial') of the
TERRA embedding pipeline (up to its bf16 inference).

Steps (terra environment; terra_finetune_cell_type.lsf):
    python terra_finetune_cell_type.py --step prepare                  # GPU: tokenize the 3 sections once
    python terra_finetune_cell_type.py --step check                    # CPU ok: context check on 300 cells
    python terra_finetune_cell_type.py --step fold --fold 1 --context cell   # GPU: fine-tune, evaluate, embed
    (array index 1-6: folds 1-3 with context 'spatial', then folds 1-3 with context 'cell')

Outputs:
  WORK (lustre): tokenized dataset, per-fold fine-tuning runs (checkpoints, params.yaml)
  OUT (NFS, artifacts/benchmarking/human_cell_type/terra_finetuned):
    prepared.h5ad                             cells, labels, sections, zero-shot cell_emb (pipeline check)
    fold<k>_<section>_<context>_embedded.h5ad        test cells: X_terra_ft, X_terra_zs, predictions
    fold<k>_<section>_<context>_test_cls_report.csv  supervised read-out (per class precision/recall/F1)
    fold<k>_<section>_<context>_run_info.json        split, lr search, epochs, settings, versions
    context_check.csv                                --step check
"""

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

sys.path.append(str(Path(__file__).resolve().parent))
from cell_type_scoring import load  # noqa: E402

DATASET = 'xhs1000-39b_1p'
SECTIONS = ['1000_batch11', '1000_batch19', '1000_batch32']   # fold k holds out SECTIONS[k - 1]
MODEL = '/nfs/team361/sb75/terra-reproducibility/artifacts/models/01112025_081731_614'
REPO = Path(__file__).resolve().parents[3]
OUT = REPO / 'artifacts' / 'benchmarking' / 'human_cell_type' / 'terra_finetuned'
WORK = Path(os.environ.get('TERRA_FT_WORK', f'/lustre/scratch126/cellgen/lotfollahi/{os.environ.get("USER")}'
                                              '/human_cell_type_finetune'))
LABEL = 'cell_type_cls_idx'
VAL_FRACTION = 0.10
SEED = 42
LR_VALUES = [0.001, 0.01]
EPOCHS_LR = 2
EPOCHS_FINAL = 20
PATIENCE = 2
TRAINABLE = ['11.attn.qkv', '11.attn.proj', '11.mlp.fc1', '11.mlp.fc2']
CONTEXTS = ['spatial', 'cell']


def model_config():
    import yaml
    with open(Path(MODEL) / 'model_config.yaml') as f:
        return yaml.safe_load(f)


def classification_model_class(context):
    """ClassificationModel for the context: unchanged for 'spatial'; for 'cell' the encoder input is cut to the cell
    block (special tokens + seq_len_cell index-cell tokens), so the cell's tokens never see the neighbourhood."""
    import torch
    from terra.models.modules import ClassificationModel
    if context == 'spatial':
        return ClassificationModel
    cfg = model_config()
    n_cell_block = len(cfg['meta']['special_tokens']) + cfg['data']['seq_len_cell']

    class CellContextClassificationModel(ClassificationModel):
        def forward(self, udata, masks_attention, selection_mask=None):
            n = udata['tokens'].shape[1]
            udata = {k: (v[:, :n_cell_block] if torch.is_tensor(v) and v.dim() >= 2 and v.shape[1] == n else v)
                     for k, v in udata.items()}
            masks_attention = masks_attention[..., :n_cell_block]
            if masks_attention.shape[-2] == n:   # [B, 1, L, L] masks (restricted special-token attention)
                masks_attention = masks_attention[..., :n_cell_block, :]
            if selection_mask is not None:
                if selection_mask[:, n_cell_block:].any():
                    raise ValueError('The selection mask selects tokens outside the cell block.')
                selection_mask = selection_mask[:, :n_cell_block]
            return super().forward(udata=udata, masks_attention=masks_attention, selection_mask=selection_mask)

    return CellContextClassificationModel


def finetune_args(lr, num_epochs):
    """Config of am84's cell-transfer fine-tuning (terra-finetune_xhs_cell-transfer.yaml) for one run, with bf16
    autocast (as in TERRA pretraining and inference) so batch size 500 with the full context fits a 46 GB GPU."""
    return {
        'model': {'pretrained_checkpoint_path': MODEL},
        'data': {'batch_size': 500, 'num_workers': int(os.environ.get('LSB_DJOB_NUMPROC', 4)),
                 'pin_memory': False, 'label_name': LABEL, 'mega_batch_mult_max': 1000},
        'finetune': {'use_peft': False, 'peft_method': 'lora', 'peft_rank': 8, 'peft_alpha': 16,
                     'peft_dropout': 0.0, 'peft_bias': 'none', 'peft_target_modules': TRAINABLE,
                     'peft_task_type': None, 'use_mlp': False, 'hidden_dim': 256, 'lr': lr,
                     'num_epochs': num_epochs, 'patience': PATIENCE, 'selection_type': 'agg_cell',
                     'excluded_tokens': None, 'top_k': None, 'use_bfloat16': True},
    }


# ---------------------------------------------------------------------------
# prepare: tokenize the 3 sections once
# ---------------------------------------------------------------------------
def prepare():
    from terra.inference.embed import harmonize_tokenize_embed_pipeline
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    adata, key = load(DATASET)
    if sorted(adata.obs['section'].unique()) != sorted(SECTIONS):
        raise ValueError(f'Sections {sorted(adata.obs["section"].unique())} != {SECTIONS}')
    # Keys of the notebook (terra_benchmarking.ipynb, 3.1): one sample per section
    adata.obs['batch'] = adata.obs['cell_id'].apply(lambda x: x.split('_')[0] + x.split('_')[1])
    n_samples = adata.obs['sample'].nunique()
    if n_samples != len(SECTIONS):
        raise ValueError(f"obs['sample'] has {n_samples} values, expected one per section.")
    emb = harmonize_tokenize_embed_pipeline(
        adata=adata, sample_key='sample', batch_key='batch', model_folder_path=MODEL,
        cache_directory_path=str(WORK / 'cache'), min_cells_per_gene=0, batch_size=128,
        save_dataset_path=str(WORK / 'tokenized.dataset'))
    classes = sorted(adata.obs['cell_type_gt'].astype(str).unique())
    obs = emb.obs[['cell_id', 'section', 'cell_type_gt']].copy()
    obs['cell_id'] = obs['cell_id'].astype(str)
    obs[LABEL] = pd.Categorical(obs['cell_type_gt'].astype(str), categories=classes).codes.astype(np.int64)
    out = ad.AnnData(obs=obs, obsm={'cell_emb': np.asarray(emb.obsm['cell_emb'], dtype=np.float32)})
    out.uns['classes'] = classes
    out.uns[f'{LABEL}_num_classes'] = len(classes)
    out.write_h5ad(OUT / 'prepared.h5ad')
    print(f'Prepared {out.n_obs} cells, {len(classes)} classes, sections {obs["section"].value_counts().to_dict()}')


# ---------------------------------------------------------------------------
# fold: fine-tune on two sections, evaluate and embed the third
# ---------------------------------------------------------------------------
def load_fold_data(fold):
    from datasets import load_from_disk
    from sklearn.model_selection import train_test_split
    prepared = ad.read_h5ad(OUT / 'prepared.h5ad')
    obs = prepared.obs
    test_section = SECTIONS[fold - 1]
    is_test = (obs['section'].astype(str) == test_section).values
    train_idx, test_idx = np.flatnonzero(~is_test), np.flatnonzero(is_test)
    # Stratified validation cells from the training sections (classes with < 2 cells stay in training)
    y = obs[LABEL].values[train_idx]
    counts = pd.Series(y).value_counts()
    strat_ok = np.isin(y, counts[counts >= 2].index)
    fit_idx, val_idx = train_test_split(train_idx[strat_ok], test_size=VAL_FRACTION, random_state=SEED,
                                        stratify=y[strat_ok])
    fit_idx = np.sort(np.concatenate([fit_idx, train_idx[~strat_ok]]))
    val_idx = np.sort(val_idx)

    dataset = load_from_disk(str(WORK / 'tokenized.dataset'))
    position = {cid: i for i, cid in enumerate(dataset['cell_id'])}
    missing = [c for c in obs['cell_id'] if c not in position]
    if missing:
        raise ValueError(f'{len(missing)} cells missing from the tokenized dataset, e.g. {missing[:3]}')

    def part(idx):
        a = ad.AnnData(obs=obs.iloc[idx][['cell_id', 'section', 'cell_type_gt', LABEL]].copy())
        a.uns[f'{LABEL}_num_classes'] = int(prepared.uns[f'{LABEL}_num_classes'])
        d = dataset.select([position[c] for c in a.obs['cell_id']])
        d.set_format(type='torch', columns=d.column_names, output_all_columns=True)
        return a, d

    parts = {name: part(idx) for name, idx in [('train', fit_idx), ('val', val_idx), ('test', test_idx)]}
    ids = {name: set(a.obs['cell_id']) for name, (a, _) in parts.items()}
    assert not (ids['test'] & (ids['train'] | ids['val'])) and not (ids['train'] & ids['val']), 'split overlap'
    assert set(parts['train'][0].obs['section']) | set(parts['val'][0].obs['section']) == set(SECTIONS) - {test_section}
    return prepared, test_section, parts


def run_finetune(parts, lr, num_epochs, save_dir, with_test, context):
    import terra.training.finetune as F
    train_a, train_d = parts['train']
    val_a, val_d = parts['val']
    test_a, test_d = parts['test'] if with_test else (None, None)
    original = F.ClassificationModel
    F.ClassificationModel = classification_model_class(context)
    try:
        return F.finetune(args=finetune_args(lr, num_epochs), train_adata=train_a, train_dataset=train_d,
                          val_adata=val_a, val_dataset=val_d, test_adata=test_a, test_dataset=test_d,
                          save_folder_path=str(save_dir))
    finally:
        F.ClassificationModel = original


def latest_best_checkpoint(save_dir):
    runs = sorted((d for d in Path(save_dir).iterdir() if d.is_dir() and (d / 'checkpoint_best.pt').exists()),
                  key=lambda d: d.stat().st_mtime)
    if not runs:
        raise FileNotFoundError(f'No checkpoint_best.pt under {save_dir}')
    return runs[-1] / 'checkpoint_best.pt'


def head_inputs(test_adata, test_dataset, num_classes, context, checkpoint=None, batch_size=500):
    """Per test cell: the classification head's input (pooled, layer-normalised cell tokens) and the predicted class,
    with the fine-tuned weights (checkpoint) or the pretrained encoder (checkpoint None, prediction undefined).
    Same model (for the context), data and masks as finetune()'s evaluation."""
    import torch
    import yaml
    from terra.datasets.cell_datasets import init_cell_dataset
    from terra.datasets.dataloaders import init_dataloader_and_sampler
    from terra.masks.block_masking import BlockMaskCollator
    from terra.training.finetune import build_selection_mask
    from terra.utils.helper import init_model_from_config, load_checkpoint, resolve_special_token_padding

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model_config = yaml.safe_load(open(Path(MODEL) / 'model_config.yaml'))
    token_dict = pickle.load(open(Path(MODEL) / 'token_dictionary.pkl', 'rb'))
    n_special_tokens = len(model_config['meta']['special_tokens'])
    pad_spc = resolve_special_token_padding(model_config, False)
    collator = BlockMaskCollator(
        n_targets=model_config['mask']['n_targets'], n_contexts=model_config['mask']['n_contexts'],
        n_segments=model_config['data']['n_segments'], seq_len_cell=model_config['data']['seq_len_cell'],
        seq_len_neighborhood=model_config['data']['seq_len_neighborhood'], n_special_tokens=n_special_tokens,
        per_block_mask_ratio=model_config['mask']['per_block_mask_ratio'], sample_segments=False,
        sample_gene_masks=False,
        restrict_special_attention=model_config['mask'].get('restrict_special_attention', False),
        special_token_pad_ratio=1.0 if pad_spc else 0.0)
    cell_dataset = init_cell_dataset(
        dataset=test_dataset, vocab_size=len(token_dict), seq_len_cell=model_config['data']['seq_len_cell'],
        seq_len_neighborhood=model_config['data']['seq_len_neighborhood'],
        tokenizer_type=model_config['data']['tokenizer_type'], gt_type=model_config['meta']['gt_type'],
        cell_pos_enc=model_config['meta']['cell_pos_enc'], special_tokens=model_config['meta']['special_tokens'],
        sampling_strategy=None, n_nonzero_tokens_list=None, include_cell_id=True,
        sep_gene_tokens_neb=model_config['data']['sep_gene_tokens_neb'],
        nz_spc=model_config['data'].get('nz_spc', False), pad_special_tokens=pad_spc,
        truncate_neighbors=model_config['data'].get('truncate_neighbors', False),
        tokenized_seq_len_cell=model_config['data'].get('tokenized_seq_len_cell', None))
    loader, _ = init_dataloader_and_sampler(
        cell_dataset=cell_dataset, batch_size=batch_size, distributed=False, world_size=1, rank=0, collate_fn=collator,
        pin_memory=False, num_workers=int(os.environ.get('LSB_DJOB_NUMPROC', 4)), drop_last=False,
        persistent_workers=False, mega_batch_mult_max=1000, seed=0)

    encoder, _ = init_model_from_config(model_config, token_dict, device)
    _, _, encoder, _, _, _, _ = load_checkpoint(device=device, r_path=Path(MODEL) / 'model_checkpoint.pt',
                                                encoder=None, predictor=None, target_encoder=encoder, opt=None,
                                                scaler=None, is_training=False)
    model = classification_model_class(context)(base_model=encoder, num_classes=num_classes, use_mlp=False,
                                                hidden_dim=256)
    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location='cpu')['model'])
    model.to(device).eval()
    captured = {}
    model.classification_head.register_forward_hook(lambda m, inp, out: captured.update(h=inp[0], logits=out))

    cell_ids, embs, preds = [], [], []
    with torch.no_grad():
        for udata, _, _, masks_attention, _ in loader:
            for k in udata:
                if k != 'cell_id':
                    udata[k] = udata[k].to(device, non_blocking=True)
            masks_attention = masks_attention.to(device, non_blocking=True)
            selection_mask = build_selection_mask(udata['tokens'], n_special_tokens, model_config, 'agg_cell',
                                                  None, None)
            model(udata=udata, masks_attention=masks_attention, selection_mask=selection_mask)
            cell_ids += list(udata['cell_id'])
            embs.append(captured['h'].float().cpu().numpy())
            preds.append(captured['logits'].argmax(1).cpu().numpy())
    order = pd.Series(np.arange(len(cell_ids)), index=pd.Index(cell_ids, dtype=str))
    if len(order) != test_adata.n_obs or set(order.index) != set(test_adata.obs['cell_id']):
        raise ValueError('Embedded cells do not match the test cells.')
    rows = order.loc[test_adata.obs['cell_id'].astype(str).values].values
    return np.concatenate(embs)[rows], np.concatenate(preds)[rows]


def run_fold(fold, context):
    import torch
    from sklearn.metrics import accuracy_score, classification_report, f1_score
    start = time.time()
    prepared, test_section, parts = load_fold_data(fold)
    classes = list(prepared.uns['classes'])
    num_classes = int(prepared.uns[f'{LABEL}_num_classes'])
    fold_work = WORK / f'fold{fold}_{test_section}' / context
    sizes = {k: a.n_obs for k, (a, _) in parts.items()}
    print(f'Fold {fold}, context {context}: test {test_section}; cells {sizes}', flush=True)

    # Learning rate: best validation accuracy after EPOCHS_LR epochs
    lr_val_acc = {}
    for lr in LR_VALUES:
        _, _, acc = run_finetune(parts, lr, EPOCHS_LR, fold_work / f'lr_{lr}', with_test=False, context=context)
        lr_val_acc[lr] = float(acc)
        print(f'  lr {lr}: validation accuracy {acc:.4f}', flush=True)
    best_lr = max(LR_VALUES, key=lambda lr: lr_val_acc[lr])

    # Final model with the chosen lr; finetune() evaluates the best-validation-loss state on the test section
    final_dir = fold_work / f'final_lr_{best_lr}'
    _, _, test_acc = run_finetune(parts, best_lr, EPOCHS_FINAL, final_dir, with_test=True, context=context)
    checkpoint = latest_best_checkpoint(final_dir)
    ckpt = torch.load(checkpoint, map_location='cpu')

    test_a, test_d = parts['test']
    emb_ft, pred = head_inputs(test_a, test_d, num_classes, context, checkpoint, batch_size=100)
    emb_zs, _ = head_inputs(test_a, test_d, num_classes, context, None, batch_size=100)
    y = test_a.obs[LABEL].values
    acc, macro_f1 = accuracy_score(y, pred), f1_score(y, pred, average='macro')
    if abs(acc - test_acc) > 1e-3:
        print(f'Warning: re-evaluated accuracy {acc:.6f} != finetune() test accuracy {test_acc:.6f}', flush=True)
    present = sorted(set(y) | set(pred))
    report = pd.DataFrame(classification_report(y, pred, labels=present, target_names=[classes[i] for i in present],
                                                output_dict=True, zero_division=0)).transpose()

    name = f'fold{fold}_{test_section}_{context}'
    obs = test_a.obs[['cell_id', 'section', 'cell_type_gt']].copy()
    obs['predicted_cell_type'] = pd.Categorical([classes[i] for i in pred])
    out = ad.AnnData(obs=obs, obsm={'X_terra_ft': emb_ft, 'X_terra_zs': emb_zs})
    out.write_h5ad(OUT / f'{name}_embedded.h5ad')
    report.to_csv(OUT / f'{name}_test_cls_report.csv', index_label='class')
    info = dict(fold=fold, context=context, test_section=test_section,
                train_sections=sorted(set(SECTIONS) - {test_section}),
                n_cells=sizes, val_fraction=VAL_FRACTION, seed=SEED, classes=classes,
                lr_validation_accuracy=lr_val_acc, best_lr=best_lr, epochs_lr_search=EPOCHS_LR,
                max_epochs=EPOCHS_FINAL, patience=PATIENCE, best_epoch=int(ckpt['epoch']) + 1,
                best_val_loss=ckpt.get('val_loss'), checkpoint=str(checkpoint),
                test_accuracy=float(acc), finetune_test_accuracy=float(test_acc), test_macro_f1=float(macro_f1),
                finetune_args=finetune_args(best_lr, EPOCHS_FINAL), pretrained_model=MODEL,
                embedding=('classification-head input: mean of the cell tokens (agg_cell), layer-normalised, '
                           f'context {context!r}; X_terra_zs = same with the pretrained encoder'),
                seconds=time.time() - start,
                versions=dict(torch=torch.__version__, scanpy=sc.__version__, anndata=ad.__version__))
    with open(OUT / f'{name}_run_info.json', 'w') as f:
        json.dump(info, f, indent=2, default=str)
    print(f'Fold {fold} ({test_section}, {context}): lr {best_lr}, best epoch {info["best_epoch"]}, '
          f'test accuracy {acc:.4f}, macro-F1 {macro_f1:.4f}', flush=True)


# ---------------------------------------------------------------------------
# check: zero-shot head inputs vs the embedding pipeline, both contexts
# ---------------------------------------------------------------------------
def check(n_cells):
    import torch
    import torch.nn.functional as F
    from datasets import load_from_disk
    from terra.inference.embed import embed_dataset
    prepared = ad.read_h5ad(OUT / 'prepared.h5ad')
    obs = prepared.obs[prepared.obs['section'].astype(str) == SECTIONS[0]].iloc[:n_cells]
    dataset = load_from_disk(str(WORK / 'tokenized.dataset'))
    position = {cid: i for i, cid in enumerate(dataset['cell_id'])}
    subset = dataset.select([position[c] for c in obs['cell_id']])
    subset.set_format(type='torch', columns=subset.column_names, output_all_columns=True)
    a = ad.AnnData(obs=obs[['cell_id']].copy())
    ref = embed_dataset(subset, MODEL, batch_size=10, num_workers=2)
    num_classes = int(prepared.uns[f'{LABEL}_num_classes'])
    rows = []
    for context, key in [('cell', 'cell_emb'), ('spatial', 'spatial_cell_emb')]:
        mine, _ = head_inputs(a, subset, num_classes, context, None, batch_size=10)
        r = F.layer_norm(torch.tensor(ref[key]), (ref[key].shape[1],)).numpy()
        cos = (mine * r).sum(1) / np.linalg.norm(mine, axis=1) / np.linalg.norm(r, axis=1)
        other = 'spatial_cell_emb' if key == 'cell_emb' else 'cell_emb'
        o = F.layer_norm(torch.tensor(ref[other]), (ref[other].shape[1],)).numpy()
        cos_other = (mine * o).sum(1) / np.linalg.norm(mine, axis=1) / np.linalg.norm(o, axis=1)
        rows.append(dict(context=context, reference=key, n_cells=len(mine), cos_min=cos.min(),
                         cos_median=np.median(cos), max_abs_diff=np.abs(mine - r).max(),
                         cos_median_other_embedding=np.median(cos_other)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'context_check.csv', index=False)
    print(df.to_string(index=False))
    # Same cells in the same order as embed_dataset? (embed_dataset returns the dataset order)
    if not (subset['cell_id'] == list(obs['cell_id'])):
        print('Note: dataset order differs from obs order.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Fine-tuned TERRA, 3-fold over the eczema benchmark sections.')
    parser.add_argument('--step', choices=['prepare', 'check', 'fold'], required=True)
    parser.add_argument('--fold', type=int, choices=[1, 2, 3], default=None,
                        help='Test section index (1-3); default from LSB_JOBINDEX (1-6).')
    parser.add_argument('--context', choices=CONTEXTS, default=None,
                        help="Encoder context; default from LSB_JOBINDEX (1-3 'spatial', 4-6 'cell').")
    parser.add_argument('--n_cells', type=int, default=300, help='--step check: number of cells.')
    args = parser.parse_args()
    if args.step == 'prepare':
        prepare()
    elif args.step == 'check':
        check(args.n_cells)
    else:
        index = int(os.environ.get('LSB_JOBINDEX', 0))
        fold = args.fold or ((index - 1) % 3 + 1 if 1 <= index <= 6 else None)
        context = args.context or (CONTEXTS[(index - 1) // 3] if 1 <= index <= 6 else None)
        if fold is None or context is None:
            raise SystemExit('Give --fold 1..3 and --context, or run as array job [1-6].')
        run_fold(fold, context)
