"""CAMEO Visium thymus (vht3006-22b_1p): scoring variants that separate the label and age effects.

On all 22 sections the clusterings of most methods follow the donor's age (fetal vs postnatal) before the
cortico-medullary niches, and the benchmark label (10 ordinal bins of the continuous CMA score cma_v2) cuts a smooth
gradient into thin rings (summary/datasets/vht3006-22b_1p/spatial_maps_thymus_*.png). Variants:
  --label niche   the benchmark label (10 CMA bins)
  --label level0  CAMEO's coarse region, obs['annotations_level_0'] (Edge / Cortex / Medulla)
  --sections all | postnatal | complete
                               all 22 sections; the 12 postnatal ones (3 months to 2 years; the 10 fetal
                               sections, 13-19 weeks post-fertilization, left out); or the 5 postnatal sections
                               that contain all 10 niches with > 100 spots (COMPLETE: no fetal tissue, and every
                               section has the full capsule-to-medulla range, so no section is a partial cut)
Each method's existing embedding (restricted to the sections) is clustered and scored again with the k-grid protocol
of score_k_grid.py (Leiden at k = 3, 5, 10, 15, 20; k-means for cell-type composition; clusters with > 100 spots
count towards k). Embeddings are not recomputed: methods fitted on all sections (e.g. Neigh. Expr. PCA, BANKSY,
NicheCompass) keep that fit. (niche, all) is the main benchmark (score_k_grid.py) and is read from there.

    python score_thymus_postnatal.py --index i --label level0 --sections all   # one method (farm array)
    python score_thymus_postnatal.py --plot                                    # figures: models and ablations
Writes <results>/thymus_variants/<label>_<sections>/<method>_k_grid_scores.csv (niche/postnatal: the earlier
<results>/thymus_postnatal/) and summary/datasets/vht3006-22b_1p/niche_{NMI,ARI}_thymus_variants[_ablation].{png,svg,pdf}.
Run in the banksy environment (scoring); --plot in the terra environment.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATASET = 'vht3006-22b_1p'
LABELS = {'niche': 'niche_gt', 'level0': 'annotations_level_0'}
TITLES = {('niche', 'all'): 'All 22 sections',
          ('niche', 'postnatal'): 'Postnatal (12 sections)',
          ('niche', 'complete'): 'Postnatal, all 10 niches (5)',
          ('level0', 'all'): 'Edge / Cortex / Medulla, all 22 sections',
          ('level0', 'postnatal'): 'Edge / Cortex / Medulla, postnatal sections (12)'}


def out_dir(results, label, sections):
    return results / ('thymus_postnatal' if (label, sections) == ('niche', 'postnatal')
                      else f'thymus_variants/{label}_{sections}')


COMPLETE = ['3006_batch1', '3006_batch2', '3006_batch4', '3006_batch18', '3006_batch19']   # 3, 14, 3, 6, 6 months


def postnatal(obs):
    return ~obs['development_stage'].astype(str).str.contains('post-fertilization').values


def score(index, label, sections):
    import scanpy as sc
    import scoring
    from score_k_grid import K_GRID, RESULTS, kmeans_grid, pairs, select
    scoring.check_environment()
    todo = [m for m, _ in pairs([DATASET])]
    if index > len(todo):
        print(f'Index {index} > {len(todo)} methods: nothing to do.')
        return
    method = todo[index - 1]
    prefix = f'{DATASET}_{method}'
    run_info = json.load(open(RESULTS / method / f'{prefix}_run_info.json'))
    emb_key, clustering = run_info['emb_key'], run_info.get('clustering', 'leiden')
    full = sc.read_h5ad(RESULTS / method / f'{prefix}_embedded_clustered.h5ad')
    keep = {'postnatal': postnatal(full.obs), 'all': np.ones(full.n_obs, dtype=bool),
            'complete': full.obs['section'].astype(str).isin(COMPLETE).values}[sections]
    obs = full.obs.loc[keep, ['section']].copy()
    obs['niche_gt'] = full.obs.loc[keep, LABELS[label]].astype(str).values   # the scored label
    adata = sc.AnnData(obs=obs, obsm={emb_key: np.asarray(full.obsm[emb_key])[keep]})
    del full
    n_target = int((adata.obs['niche_gt'].value_counts() > scoring.MIN_CLUSTER_CELLS).sum())
    print(f'{method}: {adata.n_obs} spots, {adata.obs["section"].nunique()} sections, label {LABELS[label]} '
          f'({n_target} classes with > {scoring.MIN_CLUSTER_CELLS} spots), {emb_key}, {clustering}', flush=True)
    if clustering == 'kmeans':
        selected = kmeans_grid(adata, emb_key, K_GRID)
    else:
        key = f'{emb_key}_neighbors'
        sc.pp.neighbors(adata, n_neighbors=scoring.N_LATENT_NEIGHBORS, use_rep=emb_key, key_added=key,
                        random_state=0)
        selected = select(scoring.scan_resolutions(adata, key, K_GRID), K_GRID)
    selected.insert(0, 'method', method)
    selected.insert(1, 'dataset', f'{DATASET}_{label}_{sections}')
    selected['label'] = LABELS[label]
    selected['n_spots'] = adata.n_obs
    selected['n_target'] = n_target
    out = out_dir(RESULTS, label, sections)
    out.mkdir(parents=True, exist_ok=True)
    selected.to_csv(out / f'{method}_k_grid_scores.csv', index=False)
    print(selected[['k', 'n_niches', 'n_clusters_all', 'NMI', 'ARI', 'matched']].round(3).to_string(index=False))


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from bench_utils import FINAL_OUTPUT_FOLDER_PATH, METHODS
    from plot_results import (PAPER_RC, PROTOCOL_TITLES, k_grid_rows, plot_paper_metric_comparison,
                              split_figsize, split_methods)
    results = Path(FINAL_OUTPUT_FOLDER_PATH)
    frames, labels = [], {}
    for (label, sections), title in TITLES.items():
        if label != 'niche':   # the coarse-label variant did not help and was stopped
            continue
        name = f'{DATASET}_{label}_{sections}'
        if (label, sections) == ('niche', 'all'):
            df, _ = k_grid_rows([DATASET])
        else:
            paths = sorted(out_dir(results, label, sections).glob('*_k_grid_scores.csv'))
            if not paths:
                continue
            df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
        frames.append(df.assign(dataset=name)[['method', 'dataset', 'k', 'NMI', 'ARI', 'matched']])
        labels[name] = title
    rows = pd.concat(frames, ignore_index=True)
    groups = split_methods([m for m in METHODS if m in set(rows['method'])])   # {'_models': [...], '_ablation': [...]}
    marks = {(m, d): '‡' for (m, d), g in rows.groupby(['method', 'dataset']) if not g['matched'].astype(bool).all()}
    out = results / 'summary' / 'datasets' / DATASET
    titles = {'_models': 'section subsets', '_ablation': 'TERRA ablations, section subsets'}
    with plt.rc_context(PAPER_RC):
        for suffix, methods in groups.items():
            for metric in ['NMI', 'ARI']:
                fig = plot_paper_metric_comparison(rows, metric, labels, methods, split_figsize(len(methods)), marks,
                                                   ncols=3)
                fig.suptitle(f'CAMEO Visium thymus (10 CMA bins): {titles[suffix]}\n{PROTOCOL_TITLES["k_grid"]}',
                             fontweight='medium', y=1.25)
                name = f'niche_{metric}_thymus_variants{"" if suffix == "_models" else suffix}'
                for ext in ['png', 'svg', 'pdf']:
                    fig.savefig(out / f'{name}.{ext}', bbox_inches='tight')
                plt.close(fig)
    table = rows.groupby(['method', 'dataset'])[['NMI', 'ARI']].mean().unstack('dataset').round(3)
    table.columns = [f'{metric}_{d.replace(DATASET + "_", "")}' for metric, d in table.columns]
    table = table.loc[[m for m in METHODS if m in table.index]]
    table.to_csv(out / 'thymus_variants_k_grid_means.csv')
    print(table.to_string())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--index', type=int, help='1-based method index (score_k_grid.pairs for the thymus).')
    p.add_argument('--label', choices=list(LABELS), default='niche')
    p.add_argument('--sections', choices=['all', 'postnatal', 'complete'], default='postnatal')
    p.add_argument('--plot', action='store_true')
    a = p.parse_args()
    plot() if a.plot else score(a.index, a.label, a.sections)
