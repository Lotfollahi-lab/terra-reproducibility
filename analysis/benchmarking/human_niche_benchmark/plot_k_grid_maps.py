"""Spatial maps of the k-grid clusterings: ground-truth niches and every paper method's clusters at one k.

The k-grid (score_k_grid.py) saves resolutions and scores, not labels. Step 1 re-runs each method's clustering at the
saved resolution of the chosen k with the same settings (15-NN graph on run_info emb_key, Leiden igraph, 2 iterations,
seed 0; k-means seed 0 for k-means methods), checks that the cluster count and NMI equal the saved k-grid row, and
caches the labels. Step 2 plots, per selected section, the ground truth and one panel per method; each predicted
cluster gets the colour of the ground-truth niche it overlaps most (Hungarian matching on the whole dataset), clusters
left over are grey.

k: the grid value closest to the number of ground-truth niches (> 100 cells; ties to the larger k), unless --k.
Methods: the rows of the paper summary heatmap (summary/figures/paper/niche_summary_table.csv), in that order;
methods without a k-grid result on the dataset get an empty panel (n/a or not run).

Run in the reference (banksy) environment:
    python plot_k_grid_maps.py --dataset chr78-11b_1p --method terra     # step 1 for one method (array job)
    python plot_k_grid_maps.py --dataset chr78-11b_1p --plot              # step 2: the figures
Output: summary/datasets/<dataset>/k_grid_maps/ (labels_<method>_k<k>.csv.gz, check_k<k>.csv,
spatial_maps_k_grid_<dataset>_k<k>_<section>.{svg,pdf,png}).
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
import h5py  # noqa: E402
from anndata.io import read_elem  # noqa: E402

sys.path.append(str(Path(__file__).parent))
from bench_utils import (DATASET_LABELS, FINAL_OUTPUT_FOLDER_PATH, METHODS, NOT_APPLICABLE, NOT_RUN,  # noqa: E402
                         N_LATENT_NEIGHBORS)
import scoring  # noqa: E402
import nature_style  # noqa: E402
from plot_results import UNMATCHED, match_clusters_to_niches, niche_colors, read_obs_and_coords  # noqa: E402

RESULTS = Path(FINAL_OUTPUT_FOLDER_PATH)
SUMMARY = RESULTS / 'summary'
K_GRID = [3, 5, 10, 15, 20]
MM = 1 / 25.4


def paper_methods():
    """Method keys in the order of the paper heatmap rows."""
    table = pd.read_csv(SUMMARY / 'figures' / 'paper' / 'niche_summary_table.csv')
    by_label = {v['label']: k for k, v in METHODS.items()}
    labels = list(dict.fromkeys(table['method']))
    missing = [lab for lab in labels if lab not in by_label]
    if missing:
        raise ValueError(f'Heatmap rows without a method key: {missing}')
    return [by_label[lab] for lab in labels]


def heatmap_na(method, dataset):
    """True if the paper heatmap shows `method` as n/a on `dataset` (e.g. cell-type composition without cell types)."""
    table = pd.read_csv(SUMMARY / 'figures' / 'paper' / 'niche_summary_table.csv', keep_default_na=False)
    col = [c for c in table.columns if f'[{dataset}]' in c]
    row = table[(table['method'] == METHODS[method]['label']) & (table['metric'] == 'NMI')]
    return bool(col) and len(row) == 1 and str(row[col[0]].iloc[0]) == 'n/a'


def scores_path(method, dataset):
    return RESULTS / method / f'{dataset}_{method}_k_grid_scores.csv'


def choose_k(dataset, k_arg):
    if k_arg:
        return k_arg
    n_target = int(pd.read_csv(scores_path('terra', dataset))['n_target'].iloc[0])
    return min(K_GRID, key=lambda k: (abs(k - n_target), -k))


def out_dir(dataset):
    path = SUMMARY / 'datasets' / dataset / 'k_grid_maps'
    path.mkdir(parents=True, exist_ok=True)
    return path


def cluster(method, dataset, k):
    """Step 1: labels of `method` at k, checked against the saved k-grid row."""
    scoring.check_environment()
    row = pd.read_csv(scores_path(method, dataset)).set_index('k').loc[k]
    prefix = f'{dataset}_{method}'
    run_info = json.load(open(RESULTS / method / f'{prefix}_run_info.json'))
    emb_key = run_info['emb_key']
    with h5py.File(RESULTS / method / f'{prefix}_embedded_clustered.h5ad', 'r') as f:
        obs = read_elem(f['obs'])
        emb = np.asarray(read_elem(f['obsm'][emb_key]))
    adata = sc.AnnData(obs=obs[['niche_gt']].copy(), obsm={emb_key: emb})
    print(f'{method} / {dataset}: {adata.n_obs} cells, {emb_key} {emb.shape}, k={k}', flush=True)
    if run_info.get('clustering', 'leiden') == 'kmeans':
        from sklearn.cluster import KMeans
        labels = KMeans(n_clusters=k, random_state=0).fit_predict(np.asarray(emb, dtype=np.float32)).astype(str)
    else:
        key = f'{emb_key}_neighbors'
        sc.pp.neighbors(adata, n_neighbors=N_LATENT_NEIGHBORS, use_rep=emb_key, key_added=key, random_state=0)
        scoring._leiden(adata, key, float(row['leiden_resolution']), 'k_grid_cluster')
        labels = adata.obs['k_grid_cluster'].astype(str).values
    metrics = scoring.niche_metrics(adata.obs['niche_gt'], labels)
    n_niches = scoring.count_clusters(labels)
    check = dict(method=method, dataset=dataset, k=k, leiden_resolution=row['leiden_resolution'],
                 n_niches=n_niches, n_niches_saved=int(row['n_niches']), NMI=metrics['NMI'],
                 NMI_saved=row['NMI'], ARI=metrics['ARI'], ARI_saved=row['ARI'], matched=bool(row['matched']))
    check['identical'] = (n_niches == check['n_niches_saved'] and abs(metrics['NMI'] - row['NMI']) < 1e-6
                          and abs(metrics['ARI'] - row['ARI']) < 1e-6)
    print(check, flush=True)
    out = out_dir(dataset)
    pd.Series(labels, index=adata.obs_names, name='cluster').to_csv(out / f'labels_{method}_k{k}.csv.gz')
    json.dump(check, open(out / f'check_{method}_k{k}.json', 'w'), indent=1, default=str)


def plot(dataset, k, n_sections, max_cells):
    """Step 2: one figure per selected section (ground truth + one panel per paper method)."""
    out = out_dir(dataset)
    methods = paper_methods()
    checks = [json.load(open(p)) for m in methods if (p := out / f'check_{m}_k{k}.json').exists()]
    pd.DataFrame(checks).to_csv(out / f'check_k{k}.csv', index=False)
    bad = [c['method'] for c in checks if not c['identical']]
    if bad:
        print(f'WARNING: re-clustering differs from the saved k-grid for {bad} (see check_k{k}.csv)', flush=True)
    matched = {c['method']: c['matched'] for c in checks}
    ref = read_obs_and_coords(RESULTS / 'terra' / f'{dataset}_terra_embedded_clustered.h5ad')
    gt = ref.obs['niche_gt'].astype(str)
    gt_colors = niche_colors(gt.value_counts().index.tolist())
    sections = ref.obs['section'].astype(str)
    n_niches = (pd.crosstab(sections, gt) > 100).sum(1).sort_values(ascending=False)
    panels = []   # (title, colours per cell of the dataset or None, note)
    for m in methods:
        label = METHODS[m]['label']
        path = out / f'labels_{m}_k{k}.csv.gz'
        if not path.exists():
            note = ('not run' if (m, dataset) in NOT_RUN else
                    'n/a' if (m, dataset) in NOT_APPLICABLE or heatmap_na(m, dataset) else 'missing')
            panels.append((label, None, note))
            continue
        pred = pd.read_csv(path, index_col=0)['cluster'].astype(str).reindex(ref.obs_names)
        if pred.isna().any():
            raise ValueError(f'{m}: labels do not cover the reference cells')
        mapping = match_clusters_to_niches(gt, pred)
        colors = np.array([gt_colors.get(mapping.get(p), UNMATCHED) for p in pred.values])
        panels.append((label + ('' if matched.get(m, True) else ' ‡'), colors, ''))
    gt_all = np.array([gt_colors[g] for g in gt.values])
    # Niche number as in the k-grid scoring (niches with more than 100 cells); the legend lists every label.
    n_target = int(pd.read_csv(scores_path('terra', dataset))['n_target'].iloc[0])
    dataset_label = DATASET_LABELS[dataset].replace(' um ', ' \u00b5m ')
    note_unreachable = (' \u2021: k not reachable, closest cluster number shown.'
                        if any(t.endswith(' \u2021') for t, _, _ in panels) else '')
    n_small = len(gt_colors) - n_target
    note_small = (f'\nAnnotated niches: those with more than 100 cells; {n_small} smaller '
                  f'label{"s are" if n_small > 1 else " is"} shown only in the legend.' if n_small > 0 else '')
    n_cols = 5
    n_rows = int(np.ceil((len(panels) + 1) / n_cols))
    for section in n_niches.index[:n_sections]:
        idx = np.flatnonzero((sections == section).values)
        if max_cells and len(idx) > max_cells:
            idx = np.sort(np.random.default_rng(0).choice(idx, max_cells, replace=False))
        xy = ref.obsm['spatial'][idx]
        size = float(np.clip(12000 / len(idx), 0.05, 3.0))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(183 * MM, 183 * MM * n_rows / n_cols * 1.05),
                                 squeeze=False)
        for ax, (title, colors, note) in zip(axes.flat, [('Ground truth', gt_all, '')] + panels):
            ax.set_title(title, fontsize=6, pad=2)
            ax.set_aspect('equal')
            ax.axis('off')
            if colors is None:
                ax.text(0.5, 0.5, note, ha='center', va='center', fontsize=6, transform=ax.transAxes)
                continue
            ax.scatter(xy[:, 0], xy[:, 1], c=colors[idx], s=size, linewidths=0, rasterized=True)
            ax.invert_yaxis()
        for ax in list(axes.flat)[len(panels) + 1:]:
            ax.axis('off')
        handles = [plt.Line2D([], [], marker='o', linestyle='', markersize=3, color=c, label=n)
                   for n, c in gt_colors.items()]
        handles.append(plt.Line2D([], [], marker='o', linestyle='', markersize=3, color=UNMATCHED,
                                  label='cluster not matched to a niche'))
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=5,
                   frameon=False, title='Ground-truth niches', title_fontsize=6)
        fig.suptitle(f'{dataset_label}, section {section}: clusters at k = {k} '
                     f'({n_target} annotated niches)', fontsize=7)
        fig.text(0.5, -0.30 if len(gt_colors) > 12 else -0.2,
                 'Each cluster is coloured by the ground-truth niche it overlaps most (matching over the whole '
                 'dataset); grey: clusters left over.' + note_unreachable + note_small,
                 ha='center', va='top', fontsize=5)
        fig.tight_layout()
        nature_style.finalize(fig)
        stem = out / f'spatial_maps_k_grid_{dataset}_k{k}_{section}'
        for ext in ('svg', 'pdf', 'png'):
            fig.savefig(f'{stem}.{ext}', dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f'Wrote {stem}.svg/.pdf/.png', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--dataset', required=True, choices=list(DATASET_LABELS))
    parser.add_argument('--k', type=int, default=None, choices=K_GRID)
    parser.add_argument('--method', default=None, help='Step 1 for this method.')
    parser.add_argument('--index', type=int, default=None,
                        help='Step 1 for the index-th (1-based) paper method with a k-grid result.')
    parser.add_argument('--plot', action='store_true', help='Step 2: the figures.')
    parser.add_argument('--n_sections', type=int, default=2)
    parser.add_argument('--max_cells', type=int, default=150000, help='Plotting-only subsample per section.')
    parser.add_argument('--list', action='store_true', help='Print the methods step 1 runs and the chosen k.')
    args = parser.parse_args()
    k = choose_k(args.dataset, args.k)
    todo = [m for m in paper_methods() if scores_path(m, args.dataset).exists()]
    if args.list:
        print(f'k = {k}; {len(todo)} methods: {todo}')
    elif args.plot:
        plot(args.dataset, k, args.n_sections, args.max_cells)
    else:
        method = args.method or (todo[args.index - 1] if args.index and args.index <= len(todo) else None)
        if method is None:
            sys.exit('Nothing to do (set --method or a valid --index).')
        cluster(method, args.dataset, k)
