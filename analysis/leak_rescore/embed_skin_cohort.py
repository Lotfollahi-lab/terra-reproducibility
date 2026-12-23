#!/usr/bin/env python
"""Embed the Fig. 2b skin cohort with a TERRA checkpoint, the way am84's features were made.

am84's TERRA features of Fig. 2b (/nfs/team361/am84/TERRA/data/xhs/terra_{cell,nbr}_emb.npy, 2026-06-22)
come from analysis/inference/compute_zeroshot_embeddings.py, terra-reproducibility branch
human-niche-benchmark, with config/zeroshot-embeddings/terra_zeroshot_embeddings.yaml:
- input_type dataset: the cohort .dataset, reordered to the cohort h5ad's obs order;
- TERRA's embed_dataset with the model folder artifacts/models/01112025_081731_614, batch_size 128,
  num_workers 12, the last layer, no excluded genes, no top_k and no spatial cell embedding.

That script imports embed_dataset from the old module app.inference. Current TERRA has it as
terra.inference.embed.embed_dataset, where include_spatial_cell_emb defaults to True. This script makes
the same call through the current module and passes include_spatial_cell_emb=False.

Model folder:
- --checkpoint is linked as model_checkpoint.pt into <out>/model_folder.
- Next to it go copies of model_config.yaml, token_dictionary.pkl, ensembl_dictionary.pkl and
  gene_count_dictionary.pkl from --reference_folder (default: the released folder).
- Every model is thus built from the same config, loaded with the same loader and batched alike. Two
  models' embeddings then differ only by their weights.
- The script refuses to run unless the checkpoint's target_encoder keys and shapes equal those of the
  reference folder's model_checkpoint.pt.

Row order: am84's terra_cell_ids.npy is the obs order (checked 2026-12-23), so the dataset is reordered
to --order_ids instead of reading the 6.5 GB h5ad.

Outputs in --out:
- terra_cell_emb.npy, terra_nbr_emb.npy and terra_cell_ids.npy (am84's names);
- embed_info.json (inputs, checkpoint facts, timings).

--compare DIR compares the outputs with DIR's terra_cell_emb.npy, terra_nbr_emb.npy and
terra_cell_ids.npy on every row. It prints "RESULT: PASS" when the ids are identical and every value of
both embeddings is within --tol (default 1e-6), and exits 3 otherwise.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

RELEASED_FOLDER = '/nfs/team361/sb75/terra-reproducibility/artifacts/models/01112025_081731_614'
FOLDER_FILES = ('model_config.yaml', 'token_dictionary.pkl', 'ensembl_dictionary.pkl',
                'gene_count_dictionary.pkl')


def _sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def _target_encoder_shapes(checkpoint_path):
    """Keys and shapes of the checkpoint's target encoder, without a DDP 'module.' prefix."""
    import torch
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if 'target_encoder' not in ckpt:
        raise ValueError(f'{checkpoint_path} has no target_encoder (keys: {sorted(ckpt)})')
    shapes = {}
    for key, value in ckpt['target_encoder'].items():
        name = key[len('module.'):] if key.startswith('module.') else key
        shapes[name] = tuple(value.shape)
    facts = {k: ckpt[k] for k in ('epoch', 'iter_number') if k in ckpt}
    del ckpt
    return shapes, facts


def check_same_architecture(checkpoint, reference_checkpoint):
    """Raise unless both checkpoints' target encoders have the same keys and shapes."""
    shapes, facts = _target_encoder_shapes(checkpoint)
    ref_shapes, ref_facts = _target_encoder_shapes(reference_checkpoint)
    only = sorted(set(shapes) ^ set(ref_shapes))
    differ = sorted(k for k in set(shapes) & set(ref_shapes) if shapes[k] != ref_shapes[k])
    if only or differ:
        raise ValueError(
            f'target_encoder of {checkpoint} does not match {reference_checkpoint}: '
            f'keys in one only {only[:10]} ({len(only)}), shapes differ {differ[:10]} ({len(differ)})')
    return {'n_tensors': len(shapes), 'n_parameters': int(sum(np.prod(s) for s in shapes.values())),
            'checkpoint_facts': facts, 'reference_facts': ref_facts}


def build_model_folder(out, checkpoint, reference_folder):
    """<out>/model_folder: reference config and dictionaries, checkpoint linked as model_checkpoint.pt."""
    folder = Path(out) / 'model_folder'
    folder.mkdir(parents=True, exist_ok=True)
    for name in FOLDER_FILES:
        src = Path(reference_folder) / name
        if not src.is_file():
            raise FileNotFoundError(src)
        shutil.copyfile(src, folder / name)
    link = folder / 'model_checkpoint.pt'
    if link.is_symlink() or link.exists():
        link.unlink()
    os.symlink(os.path.realpath(checkpoint), link)
    return folder


def reorder_to(dataset_ids, order_ids):
    """Positions of order_ids in dataset_ids; both must hold the same unique ids."""
    pos = {}
    for i, c in enumerate(dataset_ids):
        if c in pos:
            raise ValueError(f'cell id {c!r} occurs twice in the dataset')
        pos[c] = i
    if len(order_ids) != len(pos):
        raise ValueError(f'--order_ids has {len(order_ids)} ids, the dataset {len(pos)}')
    try:
        idx = [pos[c] for c in order_ids]
    except KeyError as e:
        raise ValueError(f'cell id {e.args[0]!r} of --order_ids is not in the dataset') from None
    if len(set(idx)) != len(idx):
        raise ValueError('--order_ids holds a cell id twice')
    return idx


def compare_outputs(out, ref, tol):
    """Compare out's and ref's embeddings row by row; return (passed, lines)."""
    out, ref = Path(out), Path(ref)
    lines = []
    ids = np.load(out / 'terra_cell_ids.npy', allow_pickle=True).astype(str)
    ref_ids = np.load(ref / 'terra_cell_ids.npy', allow_pickle=True).astype(str)
    n_out = len(ids)
    if n_out < len(ref_ids):
        # a --limit run: compare with the reference's first rows
        lines.append(f'(outputs hold {n_out:,} rows: compared with the first {n_out:,} of {len(ref_ids):,})')
        ref_ids = ref_ids[:n_out]
    same_ids = ids.shape == ref_ids.shape and bool((ids == ref_ids).all())
    lines.append(f'ids: {len(ids):,} vs {len(ref_ids):,}, identical in order: {same_ids}')
    passed = same_ids
    for name in ('terra_cell_emb.npy', 'terra_nbr_emb.npy'):
        a = np.load(out / name, mmap_mode='r')
        b = np.load(ref / name, mmap_mode='r')[:n_out]
        if a.shape != b.shape:
            lines.append(f'{name}: shapes {a.shape} vs {b.shape}')
            passed = False
            continue
        n = a.shape[0]
        row_max = np.empty(n, dtype=np.float64)
        cos = np.empty(n, dtype=np.float64)
        for s in range(0, n, 100_000):
            x = np.asarray(a[s:s + 100_000], dtype=np.float64)
            y = np.asarray(b[s:s + 100_000], dtype=np.float64)
            row_max[s:s + len(x)] = np.abs(x - y).max(axis=1)
            cos[s:s + len(x)] = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
        within = int((row_max <= tol).sum())
        ok = within == n
        passed = passed and ok
        lines.append(f'{name}: rows {n:,}, rows within {tol:g} {within:,}, max |d| {row_max.max():.3g}, '
                     f'median row max |d| {np.median(row_max):.3g}, min cosine {cos.min():.8f} '
                     f'-> {"PASS" if ok else "FAIL"}')
    return passed, lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--dataset', required=True, help='cohort .dataset (HF datasets folder)')
    p.add_argument('--order_ids', required=True, help='npy of cell ids in the output order')
    p.add_argument('--checkpoint', required=True, help='TERRA checkpoint (.pth.tar or model_checkpoint.pt)')
    p.add_argument('--reference_folder', default=RELEASED_FOLDER,
                   help='model folder whose config and dictionaries are used (default: released 96M)')
    p.add_argument('--out', required=True)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--num_workers', type=int, default=12)
    p.add_argument('--limit', type=int, default=None, help='embed only the first N rows (tests)')
    p.add_argument('--compare', default=None, help='folder with reference terra_*_emb.npy to compare with')
    p.add_argument('--tol', type=float, default=1e-6)
    a = p.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    info = {'argv': sys.argv, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}

    import terra
    import terra.inference.embed as E
    info['terra_file'] = terra.__file__
    commit = Path(terra.__file__).resolve().parents[2] / 'TERRA_COMMIT'
    info['terra_commit'] = commit.read_text().strip() if commit.is_file() else None
    print(f'terra: {terra.__file__} (commit {info["terra_commit"]})', flush=True)

    # A failed checkpoint load must stop the run, not continue with a random model.
    import inspect
    lc_params = inspect.signature(E.load_checkpoint).parameters
    if 'raise_on_error' not in lc_params or lc_params['raise_on_error'].default is not True:
        raise RuntimeError('terra.inference.embed.load_checkpoint does not raise on errors by default')

    ref_ckpt = Path(a.reference_folder) / 'model_checkpoint.pt'
    t0 = time.time()
    info['architecture'] = check_same_architecture(a.checkpoint, ref_ckpt)
    print(f'architecture: {info["architecture"]["n_tensors"]} tensors, '
          f'{info["architecture"]["n_parameters"]:,} parameters, same as {ref_ckpt}; '
          f'checkpoint {info["architecture"]["checkpoint_facts"]}', flush=True)
    folder = build_model_folder(out, a.checkpoint, a.reference_folder)
    ck = Path(os.path.realpath(a.checkpoint))
    info['checkpoint'] = {'path': str(ck), 'bytes': ck.stat().st_size,
                          'mtime': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(ck.stat().st_mtime))}
    info['model_folder'] = {'path': str(folder),
                            'model_config_sha256': _sha256(folder / 'model_config.yaml'),
                            'token_dictionary_sha256': _sha256(folder / 'token_dictionary.pkl')}
    info['seconds_checks'] = round(time.time() - t0, 1)

    from datasets import load_from_disk
    t0 = time.time()
    ds = load_from_disk(a.dataset)
    order = np.load(a.order_ids, allow_pickle=True).astype(str).tolist()
    idx = reorder_to([str(c) for c in ds['cell_id']], order)
    if a.limit:
        idx = idx[:a.limit]
        order = order[:a.limit]
    ds = ds.select(idx)
    cell_ids = np.array(ds['cell_id'])
    if cell_ids.astype(str).tolist() != order:
        raise RuntimeError('reordered dataset ids differ from --order_ids')
    ds.set_format(type='torch', columns=list(ds.column_names), output_all_columns=True)
    info['n_rows'] = len(ds)
    info['seconds_reorder'] = round(time.time() - t0, 1)
    print(f'dataset {a.dataset}: {len(ds):,} rows in --order_ids order ({info["seconds_reorder"]} s)',
          flush=True)

    t0 = time.time()
    emb = E.embed_dataset(dataset=ds, model_folder_path=str(folder), emb_layer=None,
                          agg_excluded_genes=None, top_k=None, batch_size=a.batch_size,
                          num_workers=a.num_workers, include_spatial_cell_emb=False)
    info['seconds_embed'] = round(time.time() - t0, 1)
    for key, name in (('cell_emb', 'terra_cell_emb.npy'), ('neighborhood_emb', 'terra_nbr_emb.npy')):
        if emb[key].shape[0] != len(cell_ids):
            raise RuntimeError(f'{key} has {emb[key].shape[0]} rows for {len(cell_ids)} cells')
        np.save(out / name, emb[key])
    np.save(out / 'terra_cell_ids.npy', cell_ids)
    info['shapes'] = {k: list(v.shape) for k, v in emb.items()}
    print(f'embedded in {info["seconds_embed"]} s: {info["shapes"]}', flush=True)

    rc = 0
    if a.compare:
        passed, lines = compare_outputs(out, a.compare, a.tol)
        info['compare'] = {'with': a.compare, 'tol': a.tol, 'passed': passed, 'lines': lines}
        print('\n'.join(lines))
        print(f'RESULT: {"PASS" if passed else "FAIL"}', flush=True)
        rc = 0 if passed else 3
    info['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    with open(out / 'embed_info.json', 'w') as f:
        json.dump(info, f, indent=1, default=str)
    return rc


if __name__ == '__main__':
    sys.exit(main())
