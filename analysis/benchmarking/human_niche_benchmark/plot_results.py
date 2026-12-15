"""Figures of the human niche benchmark.

Collects the results first (collect_results.py -> summary/*.csv), then:

- ``python plot_results.py``: all bar figures, in two folders, one per protocol:
    summary/figures/          k-grid (main): bar = mean over the Leiden clusterings with k = 3, 5, 10, 15, 20
                              niches (score_k_grid.py), dots = the 5 k values
    summary/figures/target/   target: bar = mean over the resolution sweep around the ground-truth number of
                              niches (sweep.csv), dots = the sweep runs
  each with niche_{NMI,ARI}_comparison_human (``bench_utils.MAIN_DATASETS``), ..._human_models and
  ..._human_ablation (without the ISS dataset, ``SPLIT_DATASETS``: TERRA vs the other methods / TERRA and its
  variants, ``ABLATION``) and ..._human_models_{pathologist,computational} (``bench_utils.ANNOTATION_SOURCES``).
  Error bar = 1 SD, dashed line = TERRA mean (paper convention, mouse_benchmarking/benchmarking_comparison.ipynb).
  plot_summary.py writes the summary heatmaps to the same two folders.
- ``python plot_results.py --dataset vhb3003-3b_1p [--maps]``: summary/datasets/<dataset>/scores_<dataset>.csv and,
  with ``--maps``, spatial maps of the ground truth and every method's headline clustering
  (``spatial_maps_<dataset>_selected.png``: the sections with the most ground-truth niches;
  ``..._part<k>.png``: all sections). Predicted clusters take the colour of the ground-truth niche they
  overlap most (Hungarian matching); unmatched clusters are grey. Reads every
  method's clustered result: up to ~200 GB for Visium HD, so run it via LSF.

Methods: every method in ``bench_utils.METHODS`` with results, in that order
(colours and labels from there); ``NOT_APPLICABLE`` pairs show "n/a", methods
with an embedding but no complete k-grid scores yet show "pending". Double dagger:
k-grid, at least one k whose number of niches Leiden cannot reach (the nearest
reachable clustering is used); sweep, the target number is never reached.
Runs in the terra or banksy environment.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import anndata as ad  # noqa: E402
import h5py  # noqa: E402
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from anndata.io import read_elem  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[3] / 'utils'))
import collect_results  # noqa: E402
from analysis_utils import custom_palette  # noqa: E402
from bench_utils import (ANNOTATION_SOURCES, DATASET_LABELS, FINAL_OUTPUT_FOLDER_PATH, MAIN_DATASETS,  # noqa: E402
                         METHODS, NOT_APPLICABLE, NOT_RUN)
import nature_style  # noqa: E402

UNMATCHED = '#c3c2b7'
# TERRA variants of the ablation figure; the model-comparison figure has TERRA and every other method
ABLATION = ['terra', 'terra_hvg', 'terra_112m', 'terra_random', 'terra_noneigh', 'terra_noneigh_cell_emb_nbavg',
            'terra_ssl', 'terra_ssl_context', 'terra_ssl_lr1e-5', 'terra_ssl_a16_context', 'terra_ssl_lr1e-4',
            'terra_ssl_lr1e-4_context', 'terra_ssl_lr1e-5_max3ep', 'terra_ssl_a16_max3ep', 'terra_ssl_lr1e-4_max3ep']
# Datasets of the split figures (no ISS reproductive tract)
SPLIT_DATASETS = ['xhs1000-39b_1p', 'xhs49-1b_1p', 'chl59-8b_1p']
# k-grid protocol (score_k_grid.py): one Leiden clustering per k in K_GRID, bar = mean over the k values
K_GRID = [3, 5, 10, 15, 20]
PROTOCOL_TITLES = {'k_grid': 'k-grid: mean over Leiden clusterings with k = 3, 5, 10, 15, 20 niches',
                   'target': 'target: resolution sweep around the ground-truth number of niches'}


def k_grid_rows(datasets):
    """One row per (method, dataset, k) of the complete k-grid scores (score_k_grid.py), not-applicable pairs left
    out; and the set of pairs with an incomplete grid."""
    rows, incomplete = [], set()
    for m in METHODS:
        for d in datasets:
            path = Path(FINAL_OUTPUT_FOLDER_PATH) / m / f'{d}_{m}_k_grid_scores.csv'
            if (m, d) in NOT_APPLICABLE or not path.exists():
                continue
            df = pd.read_csv(path)
            if sorted(df['k'].unique()) != K_GRID:
                incomplete.add((m, d))
                continue
            rows.append(df.assign(method=m, dataset=d)[['method', 'dataset', 'k', 'NMI', 'ARI', 'matched']])
    if not rows:
        return pd.DataFrame(columns=['method', 'dataset', 'k', 'NMI', 'ARI', 'matched']), incomplete
    return pd.concat(rows, ignore_index=True), incomplete


def protocol_rows(summary, datasets, done, protocol):
    """Rows to plot (one per clustering run), the ‡ annotations and the text for bars without rows.

    k_grid: one row per k; ‡ = at least one k whose number of niches Leiden cannot reach (nearest reachable used).
    target: the resolution sweep around the target number (sweep.csv); ‡ = target number not reached.
    A method with an embedding but no (complete) k-grid scores yet shows "pending"; not applicable shows "n/a";
    bench_utils.NOT_RUN pairs show "not run"."""
    if protocol == 'target':
        rows = pd.read_csv(summary / 'sweep.csv')
        marks = {(r.method, r.dataset): '‡' for r in done.itertuples() if r.n_clusters != r.n_target}
        return rows, marks, {k: 'not run' for k in NOT_RUN}
    rows, incomplete = k_grid_rows(datasets)
    marks = {(m, d): '‡' for (m, d), g in rows.groupby(['method', 'dataset'])
             if not g['matched'].astype(bool).all()}
    have = set(zip(rows['method'], rows['dataset']))
    missing = {(r.method, r.dataset): 'pending' for r in done.itertuples() if (r.method, r.dataset) not in have}
    missing.update({k: 'not run' for k in NOT_RUN})   # bench_utils.NOT_RUN: compute not available
    if incomplete:
        print('Incomplete k-grid (pending):', sorted(incomplete))
    return rows, marks, missing


def split_methods(methods):
    """{suffix: methods} of the model-comparison and ablation figures."""
    return {'_models': [m for m in methods if m == 'terra' or m not in ABLATION],
            '_ablation': [m for m in methods if m in ABLATION]}


def split_figsize(n):
    return max(0.24 * n + 0.6, 3.0), 2.6

# rcParams of the paper figure (mouse notebook, cell "Run Notebook Setup")
PAPER_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}


# ---------------------------------------------------------------------------
# Bars
# ---------------------------------------------------------------------------
def plot_paper_metric_comparison(rows, metric, dataset_labels, method_order,
                                 figsize_per_panel=(3.0, 2.4), annotations=None, ncols=None, missing=None,
                                 method_labels=None):
    """Paper-style bar figure, one panel per dataset (drawing code of the mouse
    notebook's ``plot_metric_comparison``).

    ``rows``: one row per clustering run (e.g. ``sweep.csv`` or ``matched.csv``).
    Bar = mean of the metric over the runs of a method, error bar = 1 SD,
    dots = individual runs, dashed line = TERRA mean.
    ``annotations``: {(method, dataset): text} printed above a bar.
    ``ncols``: panels per row (default: all in one row).
    ``missing``: {(method, dataset): text} for bars without rows (default "n/a").
    ``method_labels``: {method: tick label} (default: METHODS labels).
    """
    n_panels = len(dataset_labels)
    ncols = min(ncols or n_panels, n_panels)
    nrows = -(-n_panels // ncols)
    fig, grid = plt.subplots(
        nrows, ncols,
        figsize=(figsize_per_panel[0] * ncols, figsize_per_panel[1] * nrows),
        sharey=True, constrained_layout=True, squeeze=False)
    for ax in grid.ravel()[n_panels:]:
        ax.set_visible(False)
    axes = list(grid.ravel()[:n_panels])
    first_in_row = set(grid[:, 0])
    n_methods = len(method_order)
    colors = [METHODS[m]['color'] for m in method_order]

    for ax, (dataset, label) in zip(axes, dataset_labels.items()):
        sub = rows[rows['dataset'] == dataset]
        means, sds, all_vals = [], [], []
        for m in method_order:
            vals = sub.loc[sub['method'] == m, metric].values
            means.append(np.mean(vals) if len(vals) > 0 else 0)
            sds.append(np.std(vals) if len(vals) > 0 else 0)
            all_vals.append(vals)
        x = np.arange(n_methods)

        ax.bar(x, means, width=0.6, color=colors, edgecolor='white',
               linewidth=0.6, alpha=0.75, zorder=2)
        ax.errorbar(x, means, yerr=sds, fmt='none', ecolor='0.25',
                    elinewidth=0.8, capsize=2.5, capthick=0.8, zorder=3)
        rng = np.random.default_rng(42)
        for i, vals in enumerate(all_vals):
            if len(vals) == 0:
                ax.text(i, 0.01, (missing or {}).get((method_order[i], dataset), 'n/a'),
                        ha='center', va='bottom', fontsize=6,
                        color='0.4', rotation=90)
                continue
            jitter = rng.uniform(-0.15, 0.15, size=len(vals))
            ax.scatter(np.full(len(vals), i) + jitter, vals, s=12, color='0.15',
                       edgecolor='white', linewidth=0.3, zorder=4, alpha=0.65)
        if 'terra' in method_order:
            ax.axhline(y=means[method_order.index('terra')], color='0.3',
                       linestyle='--', linewidth=0.8, zorder=1, alpha=0.7)
        for (m, d), text in (annotations or {}).items():
            if d == dataset and m in method_order:
                i = method_order.index(m)
                ax.text(i, means[i] + sds[i] + 0.02, text, ha='center',
                        va='bottom', fontsize=7)

        ax.set_title(label, fontweight='medium')
        ax.set_xticks(x)
        ax.set_xticklabels([(method_labels or {}).get(m, METHODS[m]['label']) for m in method_order],
                           rotation=45, ha='right')
        ax.tick_params(axis='x', pad=1)
        ax.set_ylabel(f'{metric} (↑)' if ax in first_in_row else '')
        ax.set_xlim(-0.5, n_methods - 0.5)
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
        ax.grid(axis='y', linewidth=0.3, alpha=0.5)
    return fig


def bar_figures(summary, datasets, out, name, figsize_per_panel, split=False, protocol='k_grid'):
    """Bars of ``protocol`` (k_grid or target) for ``datasets``: ``<out>/niche_{NMI,ARI}_comparison_<name>``;
    ``split``: also the model-comparison (``_models``) and ablation (``_ablation``) figures on ``SPLIT_DATASETS``.
    Returns the plotted methods."""
    headline = pd.read_csv(summary / 'headline.csv')
    done = headline[(headline['status'] == 'done') & headline['dataset'].isin(datasets)]
    methods = [m for m in METHODS if m in set(done['method'])]
    labels = {d: DATASET_LABELS[d] for d in datasets}
    rows, marks, missing = protocol_rows(summary, datasets, done, protocol)
    figures = [('', labels, methods, figsize_per_panel(len(methods)))]
    if split:
        split_labels = {d: labels[d] for d in SPLIT_DATASETS if d in labels}
        figures += [(group, split_labels, group_methods, split_figsize(len(group_methods)))
                    for group, group_methods in split_methods(methods).items()]
    with plt.rc_context(PAPER_RC):
        for group, panel_labels, group_methods, figsize in figures:
            for metric in ['NMI', 'ARI']:
                fig = plot_paper_metric_comparison(rows, metric, panel_labels, group_methods, figsize, marks,
                                                   missing=missing)
                fig.suptitle(PROTOCOL_TITLES[protocol], fontsize=8, color='0.35', y=1.06)
                for ext in ['svg', 'pdf', 'png']:
                    nature_style.finalize(fig)
                    fig.savefig(out / f'niche_{metric}_comparison_{name}{group}.{ext}')
                plt.close(fig)
    return methods


def annotation_source_figures(summary, out, protocol='k_grid'):
    """Model-comparison bars (TERRA and every non-ablation method) on the datasets of each ground-truth source
    (``ANNOTATION_SOURCES``): ``<out>/niche_{NMI,ARI}_comparison_human_models_{pathologist,computational}``, 3 panels
    per row. "n/a" = not applicable, "pending" = k-grid scores not computed yet."""
    headline = pd.read_csv(summary / 'headline.csv')
    with plt.rc_context(PAPER_RC):
        for source, datasets in ANNOTATION_SOURCES.items():
            done = headline[(headline['status'] == 'done') & headline['dataset'].isin(datasets)]
            methods = split_methods([m for m in METHODS if m in set(done['method'])])['_models']
            rows, marks, missing = protocol_rows(summary, datasets, done, protocol)
            labels = {d: DATASET_LABELS[d] for d in datasets}
            for metric in ['NMI', 'ARI']:
                fig = plot_paper_metric_comparison(rows, metric, labels, methods, split_figsize(len(methods)),
                                                   marks, ncols=3, missing=missing)
                fig.suptitle(f'{source.capitalize()}-annotated niches\n{PROTOCOL_TITLES[protocol]}',
                             fontweight='medium')
                for ext in ['svg', 'pdf', 'png']:
                    nature_style.finalize(fig)
                    fig.savefig(out / f'niche_{metric}_comparison_human_models_{source}.{ext}')
                plt.close(fig)
            print(f'{source}: {len(datasets)} datasets, {len(methods)} methods')


def dataset_table(summary, dataset, methods, done):
    """Sweep means and headline scores of one dataset (scores_<dataset>.csv)."""
    sweep = pd.read_csv(summary / 'sweep.csv')
    sweep = sweep[sweep['dataset'] == dataset]
    head = done.set_index('method')
    kg, _ = k_grid_rows([dataset])
    return pd.DataFrame({
        'method': [METHODS[m]['label'] for m in methods],
        'k_grid_NMI': [kg.loc[kg['method'] == m, 'NMI'].mean() for m in methods],
        'k_grid_ARI': [kg.loc[kg['method'] == m, 'ARI'].mean() for m in methods],
        'sweep_NMI': [sweep.loc[sweep['method'] == m, 'NMI'].mean() for m in methods],
        'sweep_ARI': [sweep.loc[sweep['method'] == m, 'ARI'].mean() for m in methods],
        'headline_NMI': head.loc[methods, 'NMI'].values,
        'headline_ARI': head.loc[methods, 'ARI'].values,
        'headline_n_clusters': head.loc[methods, 'n_clusters'].values,
        'target': head.loc[methods, 'n_target'].values})


# ---------------------------------------------------------------------------
# Spatial maps
# ---------------------------------------------------------------------------
def match_clusters_to_niches(niche_gt, predicted):
    """Map each predicted cluster to the GT niche it overlaps most (Hungarian)."""
    table = pd.crosstab(predicted, niche_gt)
    rows, cols = linear_sum_assignment(-table.values)
    return {table.index[r]: table.columns[c] for r, c in zip(rows, cols)}


def niche_colors(categories):
    """Ground-truth niche colours from the repo's custom_palette (utils/analysis_utils.py)."""
    palette = list(custom_palette.values())
    return {cat: palette[i % len(palette)] for i, cat in enumerate(categories)}


def read_obs_and_coords(path):
    """Only obs and obsm['spatial'] of a result file (the embeddings are not needed)."""
    with h5py.File(path, 'r') as f:
        obs = read_elem(f['obs'])
        coords = read_elem(f['obsm/spatial'])
    if 'sample' in obs:  # sample names as section titles
        obs['section'] = obs['sample'].astype(str).astype('category')
    adata = ad.AnnData(obs=obs)
    adata.obsm['spatial'] = coords
    return adata


def plot_spatial_panels(adatas, section, axes, gt_colors, max_cells=None, seed=0):
    """Ground truth + one panel per method for one section.

    ``adatas``: {panel title: AnnData with obs 'niche_gt', 'section',
    'predicted_niche' and obsm 'spatial'}; all on the same cells. Large
    sections are randomly subsampled to ``max_cells`` for plotting only.
    """
    ref = next(iter(adatas.values()))
    idx = np.flatnonzero((ref.obs['section'] == section).values)
    if max_cells and len(idx) > max_cells:
        idx = np.sort(np.random.default_rng(seed).choice(idx, max_cells, replace=False))
    coords = ref.obsm['spatial'][idx]
    point_size = float(np.clip(40000 / max(len(idx), 1), 0.3, 6.0))

    def scatter(ax, colors, title):
        ax.scatter(coords[:, 0], coords[:, 1], c=colors, s=point_size,
                   linewidths=0, rasterized=True)
        ax.set_title(title, fontsize=8)
        ax.set_aspect('equal')
        ax.invert_yaxis()
        ax.axis('off')

    gt = ref.obs['niche_gt'].astype(str).values[idx]
    scatter(axes[0], [gt_colors.get(g, UNMATCHED) for g in gt], f'{section}: ground truth')
    for ax, (name, adata) in zip(axes[1:], adatas.items()):
        pred_all = adata.obs['predicted_niche'].astype(str)
        mapping = match_clusters_to_niches(adata.obs['niche_gt'].astype(str), pred_all)
        pred = pred_all.reindex(ref.obs_names[idx]).values
        scatter(ax, [gt_colors.get(mapping.get(p), UNMATCHED) for p in pred], name)


def spatial_figure(adatas, sections, gt_colors, dataset_label, path, max_cells):
    n_cols = len(adatas) + 1
    fig, axes = plt.subplots(len(sections), n_cols, figsize=(1.9 * n_cols, 2.0 * len(sections)),
                             squeeze=False)
    for row, section in zip(axes, sections):
        plot_spatial_panels(adatas, section, row, gt_colors, max_cells=max_cells)
    handles = [plt.Line2D([], [], marker='o', linestyle='', color=c, label=n) for n, c in gt_colors.items()]
    handles.append(plt.Line2D([], [], marker='o', linestyle='', color=UNMATCHED, label='unmatched cluster'))
    fig.legend(handles=handles, loc='center left', bbox_to_anchor=(1.0, 0.5), fontsize=7, frameon=False,
               title=f'{dataset_label}: ground-truth niches', title_fontsize=8)
    fig.tight_layout()
    nature_style.finalize(fig)
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {path}', flush=True)


def spatial_maps(dataset, methods, unreachable, out, args):
    label = DATASET_LABELS[dataset]
    adatas = {METHODS[m]['label'] + (' ‡' if (m, dataset) in unreachable else ''):
              read_obs_and_coords(collect_results.RESULTS / m / f'{dataset}_{m}_embedded_clustered.h5ad')
              for m in methods}
    ref = next(iter(adatas.values()))
    gt = ref.obs['niche_gt'].astype(str)
    gt_colors = niche_colors(gt.value_counts().index.tolist())
    sections = ref.obs['section'].astype(str)
    # Sections with the most ground-truth niches (> 100 cells in the section) first
    n_niches = (pd.crosstab(sections, gt) > 100).sum(1).sort_values(ascending=False)
    print('Ground-truth niches per section:\n', n_niches.to_string(), flush=True)
    selected = n_niches.index[:args.n_selected].tolist()
    spatial_figure(adatas, selected, gt_colors, label, out / f'spatial_maps_{dataset}_selected.png',
                   args.max_cells)
    ordered = sorted(sections.unique())
    for k, start in enumerate(range(0, len(ordered), args.sections_per_page)):
        spatial_figure(adatas, ordered[start:start + args.sections_per_page], gt_colors, label,
                       out / f'spatial_maps_{dataset}_part{k + 1}.png', args.max_cells)


# Paper ablation figure (--paper --ablation): TERRA, its fine-tuned versions and its pretraining / input variants
# (complete k-grid on the six paper datasets; the repo-recipe and lr 1e-4 SSL runs are left out: incomplete)
PAPER_ABLATION = ['terra', 'terra_ssl_a16', 'terra_112m', 'terra_noneigh',
                  'terra_noneigh_cell_emb_nbavg', 'terra_random']
PAPER_ABLATION_LABELS = {'terra': 'TERRA', 'terra_ssl_a16': 'SSL fine-tuned',
                         'terra_112m': 'TERRA-112M',
                         'terra_noneigh': 'No-neigh. pretraining',
                         'terra_noneigh_cell_emb_nbavg': 'No-neigh. + neigh. avg.', 'terra_random': 'Random init.'}


ABLATION_NOTE = ("\nSSL fine-tuned: self-supervised LoRA fine-tuning on each dataset, no labels;\nTERRA-112M: trained on the full "
                 "corpus, no held-out split (held-out levels do not apply); No-neigh. pretraining: retrained with "
                 "neighbour cells masked;\nNo-neigh. + neigh. avg.: its cell embedding averaged over 10 spatial "
                 "neighbours; Random init.: same architecture, untrained.")


def paper_figures(ablation=False):
    """Paper figure, per dataset: the six datasets of the paper heatmap (plot_summary.PAPER_GROUPS), k-grid bars
    (mean over k, SD, dots = k values), methods in the heatmap's order (mean scaled NMI), each panel with its
    technology and held-out level (plot_summary.HELD_OUT). Writes summary/figures/paper/niche_{NMI,ARI}_per_dataset;
    with ablation, PAPER_ABLATION in that order -> niche_{NMI,ARI}_per_dataset_ablation."""
    import plot_summary
    plot_summary.GROUPS = plot_summary.PAPER_GROUPS
    plot_summary.use_paper_methods()
    datasets = [d for _, ds in plot_summary.PAPER_GROUPS for d in ds]
    tech = {d: t for t, ds in plot_summary.PAPER_GROUPS for d in ds}
    raw, *_ = plot_summary.score_table(plot_summary.k_grid_scores(), 'NMI')
    methods = PAPER_ABLATION if ablation else list(raw.index)   # heatmap order (best mean scaled NMI first)
    rows, incomplete = k_grid_rows(datasets)
    rows = rows[rows['method'].isin(methods)]
    if incomplete & {(m, d) for m in methods for d in datasets}:
        print('Incomplete k-grid, left out:', sorted(incomplete))
    marks = {(m, d): '‡' for (m, d), g in rows.groupby(['method', 'dataset']) if not g['matched'].astype(bool).all()}
    missing = {k: 'not run' for k in NOT_RUN}
    labels = {d: f"{plot_summary.SHORT[d].replace(chr(10), ' ')} ({tech[d]})" for d in datasets}
    out = collect_results.OUT / 'figures' / 'paper'
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(PAPER_RC):
        for metric in ['NMI', 'ARI']:
            size = (0.3 * len(methods) + 0.8, 2.9) if ablation else (0.24 * len(methods) + 0.6, 2.9)
            fig = plot_paper_metric_comparison(rows, metric, labels, methods, size, marks, ncols=3, missing=missing,
                                               method_labels=PAPER_ABLATION_LABELS if ablation else None)
            for ax, d in zip([a for a in fig.axes if a.get_visible()], datasets):
                level = plot_summary.HELD_OUT[d]
                ax.set_title(labels[d], fontweight='medium', pad=16)
                ax.text(0.5, 1.02, f'held-out {level}', transform=ax.transAxes, ha='center', va='bottom',
                        fontsize=7, color='white',
                        bbox=dict(boxstyle='round,pad=0.25', facecolor=plot_summary.HELD_OUT_COLORS[level],
                                  edgecolor='none'))
            fig.suptitle(PROTOCOL_TITLES['k_grid'], fontsize=8, color='0.35', y=1.04)
            fig.text(0.0, -0.03, "Bar: mean over k; error bar: SD; dots: k = 3, 5, 10, 15, 20; dashed line: TERRA. "
                     "\u2021: a k that Leiden cannot reach exactly (nearest used). n/a: not applicable to the technology, "
                     "no cell-type annotation, or (NicheCompass, skin) ground truth annotated with NicheCompass; not run: compute not available.\nHeld out (relative to TERRA's pretraining "
                     "data): section = the benchmark sections were not trained on, other sections of the same patients "
                     "were; dataset = no data of the dataset was trained on, the technology was; technology = no data "
                     "of the technology was trained on." + (ABLATION_NOTE if ablation else ''),
                     fontsize=6.5, color='0.35', ha='left', va='top')
            for ext in ['svg', 'pdf', 'png']:
                nature_style.finalize(fig)
                fig.savefig(out / f'niche_{metric}_per_dataset{"_ablation" if ablation else ""}.{ext}')
            plt.close(fig)
    print(f'Wrote {out}')


def main(args):
    if args.paper:
        paper_figures(args.ablation)
        return
    collect_results.main()
    summary = collect_results.OUT
    if args.dataset is None:
        for protocol, out in [('k_grid', summary / 'figures'), ('target', summary / 'figures' / 'target')]:
            out.mkdir(parents=True, exist_ok=True)
            bar_figures(summary, MAIN_DATASETS, out, 'human', lambda n: (0.24 * n + 0.6, 2.6),
                        split=True, protocol=protocol)
            annotation_source_figures(summary, out, protocol=protocol)
            print(f'Wrote {out}')
        return
    # One dataset: its score table and (--maps) spatial maps of the headline clusterings, outside figures/
    dataset = args.dataset
    out = summary / 'datasets' / dataset
    out.mkdir(parents=True, exist_ok=True)
    headline = pd.read_csv(summary / 'headline.csv')
    done = headline[(headline['status'] == 'done') & (headline['dataset'] == dataset)]
    methods = [m for m in METHODS if m in set(done['method'])]
    dataset_table(summary, dataset, methods, done).to_csv(out / f'scores_{dataset}.csv', index=False)
    if args.maps:
        unreachable = {(r.method, r.dataset): '‡' for r in done.itertuples() if r.n_clusters != r.n_target}
        spatial_maps(dataset, methods, unreachable, out, args)
    print(f'Wrote {out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Benchmark figures (k-grid in summary/figures/, target protocol in '
                                                 'summary/figures/target/), or one dataset\'s table and maps.')
    parser.add_argument('--dataset', choices=list(DATASET_LABELS), default=None,
                        help='One dataset: summary/datasets/<dataset>/scores_<dataset>.csv (+ --maps).')
    parser.add_argument('--paper', action='store_true',
                        help='Paper figure per dataset (6 datasets, held-out level): summary/figures/paper/.')
    parser.add_argument('--ablation', action='store_true',
                        help='With --paper: the TERRA variants (PAPER_ABLATION) instead of the methods.')
    parser.add_argument('--maps', action='store_true', help='Spatial maps (with --dataset; high memory).')
    parser.add_argument('--n_selected', type=int, default=4, help='Sections in the selected spatial-map figure.')
    parser.add_argument('--sections_per_page', type=int, default=8)
    parser.add_argument('--max_cells', type=int, default=60000, help='Plotting-only subsample per section.')
    args = parser.parse_args()
    if args.maps and args.dataset is None:
        parser.error('--maps needs --dataset')
    main(args)
