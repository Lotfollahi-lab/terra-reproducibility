"""
Per-section scores of the eczema cell-type identification benchmark (xhs1000-39b_1p: 1000_batch11, 1000_batch19,
1000_batch32), for the comparison with fine-tuned TERRA (terra_finetune_cell_type.py, 3-fold: each section is
embedded by the model fine-tuned on the other two, so every method is clustered per section).

Protocol (cell_type_scoring.score_embedding, as scvi_cell_type_benchmarking.py): per section, 15-NN graph on the
embedding, scanpy Leiden, base resolution = lowest on the 0.01 grid giving the section's target number (cell types
with > 100 cells in the section), 9 runs (base, +-0.01..0.04); NMI/ARI against `new_annotation`.
Methods with one embedding of all 3 sections are also scored on the 3 sections together (section 'all'), which reproduces the protocol of the
main figure for scVI (check against its CSV) and puts the hand-picked resolutions of the notebooks next to it.

Embeddings (read only): the files the benchmark notebooks cluster (cell-type sections), scVI from
scvi_cell_type_benchmarking.py (trained without labels on the 3 sections, so not zero-shot) and held-out scVI per
fold (scvi_heldout_cell_type.py), fine-tuned TERRA per fold and context. Control for the embedding type (2 x 2):
TERRA zero-shot / fine-tuned x cell-only context / spatial context. Zero-shot: the benchmark's `cell_emb` and
`spatial_cell_emb` (same file), and the classifier-head inputs with the pretrained weights (X_terra_zs: same
representation as the fine-tuned one, only the weights differ). Self-supervised fine-tuned TERRA (no labels;
terra_ssl_finetune.py): held-out (fold k model, its held-out section) and all 3 sections (one model, every section),
each with cell_emb and spatial_cell_emb; the first runs used the repo recipe, which collapses (SSL sweep). With the
a16 recipe: the round-7 models of the niche benchmark (SSL_A16), fine-tuned on the same 3 sections.

Writes artifacts/benchmarking/human_cell_type/sections/xhs1000-39b_1p_cell_type_section_scores.csv (one row per
method, section and resolution) and ..._section_info.csv (target, base resolution, cells per method and section).
Run in the cellcharter environment (as scvi_cell_type_benchmarking.py; score_cell_type_sections.lsf):
    python score_cell_type_sections.py
"""

import argparse
import multiprocessing as mp
import os
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
from cell_type_scoring import score_embedding  # noqa: E402

DATASET = 'xhs1000-39b_1p'
SECTIONS = ['1000_batch11', '1000_batch19', '1000_batch32']
SB75 = Path('/nfs/team361/sb75/terra-reproducibility/artifacts/benchmarking')
REPO = Path(__file__).resolve().parents[3]
CELL_TYPE_DIR = REPO / 'artifacts' / 'benchmarking' / 'human_cell_type'
FT_DIR = CELL_TYPE_DIR / 'terra_finetuned'

# label, file, obsm key (as in the notebooks' sc.pp.neighbors(use_rep=...))
ZERO_SHOT = [
    ('TERRA', SB75 / 'NicheJEPA' / f'{DATASET}_embedded_cell_type_01112025_081731_614.h5ad', 'cell_emb'),
    ('TERRA (spatial cell emb.)', SB75 / 'NicheJEPA' / f'{DATASET}_embedded_cell_type_01112025_081731_614.h5ad',
     'spatial_cell_emb'),
    ('CellPLM', SB75 / 'CellPLM' / f'{DATASET}_embedded.h5ad', 'emb'),
    ('Nicheformer', SB75 / 'nicheformer' / f'{DATASET}_embedded.h5ad', 'X_niche_embeddings'),
    ('scGPT-spatial', SB75 / 'scGPT-spatial' / f'{DATASET}_embedded.h5ad', 'X'),
    # Not zero-shot: trained (without labels) on the 3 sections it is scored on
    ('scVI (trained on all 3 sections)', CELL_TYPE_DIR / 'scvi' / f'{DATASET}_scvi_embedded.h5ad', 'X_scVI'),
]
# Per fold (one file per held-out section, trained on the other two; scvi_heldout_cell_type.py)
HELDOUT = [('scVI (held-out)', CELL_TYPE_DIR / 'scvi_heldout', 'X_scVI')]
# Per fold and context (one file per held-out section): label, obsm key
CONTEXTS = ['cell', 'spatial']
FINETUNED = [('TERRA fine-tuned ({c})', 'X_terra_ft'), ('TERRA zero-shot ({c}, head input)', 'X_terra_zs')]
# Self-supervised fine-tuning without labels (terra_ssl_finetune.py); each file holds all 3 sections.
# fold<k>: fine-tuned on the 2 other sections, scored on its held-out section only; all: fine-tuned on the 3 sections.
SSL_DIR = CELL_TYPE_DIR / 'terra_ssl'
SSL_KEYS = [('cell', 'cell_emb'), ('spatial', 'spatial_cell_emb')]
# File suffix, label: embedded with the EMA target encoder (collapses with this recipe) or the context encoder
# (terra_ssl_finetune.py --encoder context)
SSL_VARIANTS = [('', ''), ('_context', ' (context enc.)')]
# Self-supervised fine-tuning with the non-collapsing recipe of the eczema sweep (lr 1e-3, LoRA alpha 16, EMA 0.996;
# human_niche_benchmark/run_terra_ssl.py --recipe a16, round 7): fine-tuned on all cells of xhs1000-39b_1p, which are
# exactly the 3 sections of this benchmark, so the same setting as 'all 3 sections' above. Target and context encoder.
NICHE_DIR = CELL_TYPE_DIR.parent / 'human'
SSL_A16 = [('TERRA SSL fine-tuned (a16 recipe), all 3 sections ({c})', 'terra_ssl_a16'),
           ('TERRA SSL fine-tuned (a16 recipe, context enc.), all 3 sections ({c})', 'terra_ssl_a16_context')]


def read(path, key):
    a = ad.read_h5ad(path)
    obs = a.obs.copy()
    cell_id = obs['cell_id'].astype(str).values if 'cell_id' in obs else a.obs_names.astype(str).values
    label = obs['cell_type_gt'] if 'cell_type_gt' in obs else obs['new_annotation']
    df = pd.DataFrame({'cell_id': cell_id, 'label': label.astype(str).values})
    df['section'] = df['cell_id'].str.split('_').str[:2].str.join('_')
    return df, np.asarray(a.obsm[key], dtype=np.float32)


def score(method, section, df, emb, tasks, infos=None):
    """Queue one (method, section) for scoring; run in parallel by run_tasks."""
    if df['label'].isin(['nan', 'None']).any():
        raise ValueError(f'{method}: unlabeled cells in {section}.')
    tasks.append((method, section, df['label'].values, np.ascontiguousarray(emb)))


def score_task(method, section, labels, emb):
    scores, info = score_embedding(emb, labels)
    scores.insert(0, 'method', method)
    scores.insert(1, 'section', section)
    print(f'{method:40s} {section:13s} n={len(labels):6d} target={info["target_n_clusters"]:2d} '
          f'base={info["base_resolution"]:.2f} NMI={scores["NMI"].mean():.3f} ARI={scores["ARI"].mean():.3f}',
          flush=True)
    return scores, dict(method=method, section=section, n_cells=len(labels), **info)


def run_tasks(tasks, n_workers):
    """Score all queued (method, section) pairs, one process each (results in queue order)."""
    print(f'Scoring {len(tasks)} (method, section) pairs with {n_workers} processes', flush=True)
    with mp.get_context('fork').Pool(n_workers, maxtasksperchild=1) as pool:
        results = pool.starmap(score_task, tasks, chunksize=1)
    return [r[0] for r in results], [r[1] for r in results]


def main(args):
    out = CELL_TYPE_DIR / 'sections'
    out.mkdir(parents=True, exist_ok=True)
    rows, infos, reference = [], None, None   # rows: queued tasks
    for method, path, key in ZERO_SHOT:
        df, emb = read(path, key)
        cells = set(df['cell_id'])
        if reference is None:
            reference = cells
        elif cells != reference:
            raise ValueError(f'{method}: cells differ from TERRA ({len(cells)} vs {len(reference)}).')
        if not args.skip_joint:
            score(method, 'all', df, emb, rows, infos)
        for section in SECTIONS:
            m = (df['section'] == section).values
            score(method, section, df[m].reset_index(drop=True), emb[m], rows, infos)
    for method, folder, key in HELDOUT:
        for fold, section in enumerate(SECTIONS, start=1):
            path = folder / f'fold{fold}_{section}_embedded.h5ad'
            if not path.exists():
                print(f'Missing (not run yet): {path}')
                continue
            df, emb = read(path, key)
            if set(df['cell_id']) != {c for c in reference if c.startswith(section + '_')}:
                raise ValueError(f'{method} fold {fold}: cells differ from the benchmark cells of {section}.')
            score(method, section, df, emb, rows, infos)
    for context in CONTEXTS:
        for fold, section in enumerate(SECTIONS, start=1):
            path = FT_DIR / f'fold{fold}_{section}_{context}_embedded.h5ad'
            if not path.exists():
                print(f'Missing (not run yet): {path}')
                continue
            for label, key in FINETUNED:
                method = label.format(c=context)
                df, emb = read(path, key)
                if set(df['cell_id']) != {c for c in reference if c.startswith(section + '_')}:
                    raise ValueError(f'{method} fold {fold}: cells differ from the benchmark cells of {section}.')
                score(method, section, df, emb, rows, infos)
    for suffix, variant in SSL_VARIANTS:
        for context, key in SSL_KEYS:
            for fold, section in enumerate(SECTIONS, start=1):
                path = SSL_DIR / f'fold{fold}{suffix}_embedded.h5ad'
                if not path.exists():
                    print(f'Missing (not run yet): {path}')
                    continue
                method = f'TERRA SSL fine-tuned{variant}, held-out ({context})'
                df, emb = read(path, key)
                if set(df['cell_id']) != reference:
                    raise ValueError(f'{method} fold {fold}: cells differ from the benchmark cells.')
                m = (df['section'] == section).values
                score(method, section, df[m].reset_index(drop=True), emb[m], rows, infos)
            path = SSL_DIR / f'all{suffix}_embedded.h5ad'
            if not path.exists():
                print(f'Missing (not run yet): {path}')
                continue
            method = f'TERRA SSL fine-tuned{variant}, all 3 sections ({context})'
            df, emb = read(path, key)
            if set(df['cell_id']) != reference:
                raise ValueError(f'{method}: cells differ from the benchmark cells.')
            if not args.skip_joint:
                score(method, 'all', df, emb, rows, infos)
            for section in SECTIONS:
                m = (df['section'] == section).values
                score(method, section, df[m].reset_index(drop=True), emb[m], rows, infos)
    for label, method_dir in SSL_A16:
        path = NICHE_DIR / method_dir / f'{DATASET}_{method_dir}_embedded_clustered.h5ad'
        if not path.exists():
            print(f'Missing (not run yet): {path}')
            continue
        for context, key in SSL_KEYS:
            method = label.format(c=context)
            df, emb = read(path, key)
            if set(df['cell_id']) != reference:
                raise ValueError(f'{method}: cells differ from the benchmark cells.')
            if not args.skip_joint:
                score(method, 'all', df, emb, rows, infos)
            for section in SECTIONS:
                m = (df['section'] == section).values
                score(method, section, df[m].reset_index(drop=True), emb[m], rows, infos)
    scores_csv = out / f'{DATASET}_cell_type_section_scores.csv'
    info_csv = out / f'{DATASET}_cell_type_section_info.csv'
    old_rows, old_infos = [], []
    if args.reuse and scores_csv.exists():   # keep scored (method, section) pairs, score only the new ones
        old_scores, old_info = pd.read_csv(scores_csv), pd.read_csv(info_csv)
        done = set(zip(old_info['method'], old_info['section']))
        rows = [t for t in rows if (t[0], t[1]) not in done]
        queued = {(t[0], t[1]) for t in rows}
        old_rows = [old_scores]
        old_infos = old_info.to_dict('records')
        print(f'Reusing {len(done)} scored pairs; {len(queued)} new', flush=True)
    rows, infos = run_tasks(rows, int(os.environ.get('LSB_DJOB_NUMPROC', os.cpu_count()))) if rows else ([], [])
    pd.concat(old_rows + rows, ignore_index=True).to_csv(scores_csv, index=False)
    pd.DataFrame(old_infos + infos).to_csv(info_csv, index=False)
    print(f'Wrote {out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reuse', action='store_true',
                        help='Keep the (method, section) pairs already in the scores CSV; score only new ones.')
    parser.add_argument('--skip_joint', action='store_true', help="Do not score the 3 sections together ('all').")
    main(parser.parse_args())
