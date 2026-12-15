"""Summary heatmap of niche identification across datasets (main methods).

Rows: main methods (TERRA and the baselines; no TERRA ablations), sorted by mean scaled score; pretrained
foundation models (bench_utils.FOUNDATION_MODELS) have a dot in the FM column.
Columns: datasets, grouped by technology (Visium HD lung left out: every method except CellCharter and neighbourhood
PCA fails on it), then three summary columns. Each cell shows the score of the chosen protocol:
    k_grid (default)  mean over the k-grid (k = 3, 5, 10, 15, 20 clusters; <method>/<dataset>_<method>_k_grid_scores.csv
                      of score_k_grid.py); shown only when all 5 k are scored. Where Leiden cannot reach a k exactly,
                      the nearest reachable clustering is scored (as in the k-grid figures).
    target            headline score at the common cluster number (summary/headline.csv; main-figure protocol)
Its colour is the score min-max scaled within the dataset over the methods with a
result (best = 1, worst = 0), so that datasets with low and high absolute scores weigh the same.

Summary columns:
    Mean scaled   mean of the scaled scores over the datasets the method has
    Mean rank     mean rank within dataset (1 = best) over the same datasets
    Coverage      datasets with a result / datasets shown
n/a = not applicable to the technology or no annotation (bench_utils.NOT_APPLICABLE, cell-type composition without
cell-type labels); 'not run' = compute not available (bench_utils.NOT_RUN); '-' = no result (failed or pending). Summary columns use only the datasets a method has, so they
must be read together with the coverage.

Writes niche_{NMI,ARI}_summary_heatmap.{png,svg,pdf} and niche_summary_table.csv to summary/figures/ (k_grid) and
summary/figures/target/ (target). Run in the reference (banksy) environment:
    python plot_summary.py [--protocol k_grid|target]      # default: both
    python plot_summary.py --paper                         # paper figure: 6 datasets with their held-out level
                                                           # (PAPER_GROUPS, HELD_OUT) -> summary/figures/paper/
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.transforms import blended_transform_factory, offset_copy  # noqa: E402

sys.path.append(str(Path(__file__).parent))
import collect_results  # noqa: E402
from bench_utils import (DATASETS, FINAL_OUTPUT_FOLDER_PATH, FOUNDATION_MODELS, METHODS, NOT_APPLICABLE,  # noqa: E402
                         NOT_RUN)
from plot_results import ABLATION, PAPER_RC  # noqa: E402
import nature_style  # noqa: E402

MAIN_METHODS = [m for m in METHODS if m == 'terra' or m not in ABLATION]
# Methods left out of the paper figures (--paper; plot_results.py --paper): HEIST (its embedding is dominated by its
# per-tile preprocessing clusters; kept in the full heatmap)
PAPER_EXCLUDE = {'heist'}


def use_paper_methods():
    global MAIN_METHODS
    MAIN_METHODS = [m for m in MAIN_METHODS if m not in PAPER_EXCLUDE]
# Datasets grouped by technology (Visium HD lung left out, see module docstring)
GROUPS = [
    ('Xenium', ['xhs1000-39b_1p', 'xhs49-1b_1p', 'xhl3001-22b_1p', 'xhb3005-7b_1p']),
    ('CosMx', ['chl59-8b_1p', 'chln3004-1b_1p']),
    ('ISS', ['chr78-11b_1p']),
    ('Visium HD', ['vhb3003-3b_1p']),
    ('Visium', ['vht3006-22b_1p']),
]
# Paper figure (--paper): the six datasets of the paper, ordered from the least to the most held out, and how far each
# is from TERRA-96M's pretraining data (hst_corpus_110m; analysis/data_preparation/hst_corpus_110m/
# hst_corpus_110m_dataset_split.txt: sections in val_batch_ids / test_batch_ids are not trained on):
#   section     xhs1000-39b_1p: the 3 benchmark sections are validation sections; the same patients' other sections
#               (other time points, non-lesional skin) and the other patients are in the training data
#   dataset     xhs49-1b_1p (its only section is a validation section), xhl3001-22b_1p and chln3004-1b_1p (not in
#               the corpus); the technology (Xenium, CosMx) is in the training data
#   technology  chr78-11b_1p (ISS CARTANA; all 11 sections are validation sections, no other ISS data) and
#               vhb3003-3b_1p (no Visium HD data in the corpus)
PAPER_GROUPS = [
    ('Xenium', ['xhs1000-39b_1p', 'xhs49-1b_1p', 'xhl3001-22b_1p']),
    ('CosMx', ['chln3004-1b_1p']),
    ('ISS', ['chr78-11b_1p']),
    ('Visium HD', ['vhb3003-3b_1p']),
]
HELD_OUT = {'xhs1000-39b_1p': 'section', 'xhs49-1b_1p': 'dataset', 'xhl3001-22b_1p': 'dataset',
            'chln3004-1b_1p': 'dataset', 'chr78-11b_1p': 'technology', 'vhb3003-3b_1p': 'technology'}
HELD_OUT_COLORS = {'section': '#9ecae1', 'patient': '#6baed6', 'dataset': '#3182bd', 'technology': '#08519c'}
SHORT = {'xhs1000-39b_1p': 'Skin\n(eczema)', 'xhs49-1b_1p': 'Skin\n(melanoma)', 'xhl3001-22b_1p': 'Lung\n(fibrosis)',
         'xhb3005-7b_1p': 'Breast', 'chl59-8b_1p': 'Lung\n(NSCLC)', 'chln3004-1b_1p': 'Lymph\nnode',
         'chr78-11b_1p': 'Reproductive\ntract', 'vhb3003-3b_1p': 'Breast', 'vht3006-22b_1p': 'Thymus'}
# Single-hue sequential ramp, light -> dark (TERRA teal of the paper palette at the dark end)
CMAP = LinearSegmentedColormap.from_list('teal', ['#eef6f3', '#a8d5c6', '#73b7a2', '#3d8c74', '#1f5f4f'])
MISSING_COLOR = '#f2f2f2'
K_GRID = [3, 5, 10, 15, 20]
TITLES = {'k_grid': 'mean over k = 3, 5, 10, 15, 20', 'target': 'common cluster number'}


def k_grid_scores():
    """One row per (method, dataset) with the k-grid mean of NMI and ARI (only complete grids)."""
    rows = []
    for m in MAIN_METHODS:
        for _, ds in GROUPS:
            for d in ds:
                path = Path(FINAL_OUTPUT_FOLDER_PATH) / m / f'{d}_{m}_k_grid_scores.csv'
                if (m, d) in NOT_APPLICABLE or not path.exists():   # e.g. NicheCompass on the skin datasets
                    continue
                df = pd.read_csv(path)
                if sorted(df['k'].unique()) != K_GRID:
                    print(f'incomplete k-grid, left out: {m} {d} (k = {sorted(df["k"].unique())})')
                    continue
                rows.append(dict(method=m, dataset=d, status='done', NMI=df['NMI'].mean(), ARI=df['ARI'].mean(),
                                 n_unmatched_k=int((~df['matched'].astype(bool)).sum())))
    return pd.DataFrame(rows)


def score_table(headline, metric):
    datasets = [d for _, ds in GROUPS for d in ds]
    raw = (headline[headline['status'] == 'done']
           .pivot_table(index='method', columns='dataset', values=metric, aggfunc='first')
           .reindex(index=MAIN_METHODS, columns=datasets))
    status = pd.DataFrame('-', index=MAIN_METHODS, columns=datasets)
    for m in MAIN_METHODS:
        for d in datasets:
            if pd.notna(raw.loc[m, d]):
                status.loc[m, d] = 'done'
            elif (m, d) in NOT_APPLICABLE or (m.startswith('cell_type_composition')
                                              and not DATASETS[d].get('cell_type_levels')):
                status.loc[m, d] = 'n/a'
            elif (m, d) in NOT_RUN:
                status.loc[m, d] = 'not run'
    lo, hi = raw.min(), raw.max()
    scaled = (raw - lo) / (hi - lo).replace(0, np.nan)
    ranks = raw.rank(ascending=False, method='min')
    summary = pd.DataFrame({'mean_scaled': scaled.mean(1), 'mean_rank': ranks.mean(1),
                            'n_datasets': raw.notna().sum(1)})
    summary = summary[summary['n_datasets'] > 0]          # methods without any result yet are left out
    order = summary.sort_values(['mean_scaled', 'n_datasets'], ascending=[False, False]).index
    return raw.loc[order], scaled.loc[order], status.loc[order], summary.loc[order], datasets


def text_color(value):
    return 'white' if value > 0.6 else '#1a1a1a'


def plot(raw, scaled, status, summary, datasets, metric, out, protocol, paper=False):
    n_rows, n_data = raw.shape
    n_cols = n_data + 3
    gap = 0.35                                   # space between the datasets and the summary columns
    x_data = np.arange(n_data, dtype=float)
    x_sum = n_data + gap + np.arange(3)
    x_fm = -0.5 - gap - 0.3                      # foundation-model marker column
    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(0.62 * n_cols + 2.2, 0.36 * n_rows + 1.6))
        for i, m in enumerate(raw.index):
            for j, d in enumerate(datasets):
                if status.loc[m, d] == 'done':
                    v = scaled.loc[m, d]
                    face = CMAP(0.0 if np.isnan(v) else v)
                    ax.add_patch(plt.Rectangle((x_data[j] - 0.5, i - 0.5), 1, 1, facecolor=face,
                                               edgecolor='white', linewidth=1.5))
                    ax.text(x_data[j], i, f'{raw.loc[m, d]:.2f}', ha='center', va='center', fontsize=7.5,
                            color=text_color(0.0 if np.isnan(v) else v))
                else:
                    ax.add_patch(plt.Rectangle((x_data[j] - 0.5, i - 0.5), 1, 1, facecolor=MISSING_COLOR,
                                               edgecolor='white', linewidth=1.5))
                    ax.text(x_data[j], i, status.loc[m, d], ha='center', va='center', fontsize=6.5,
                            color='#8a8a8a')
            if m in FOUNDATION_MODELS:   # FM marker column, left of the datasets
                ax.plot(x_fm, i, 'o', color='#3d8c74', markersize=4.5)
            s = summary.loc[m]
            ax.add_patch(plt.Rectangle((x_sum[0] - 0.5, i - 0.5), 1, 1, facecolor=CMAP(s['mean_scaled']),
                                       edgecolor='white', linewidth=1.5))
            ax.text(x_sum[0], i, f"{s['mean_scaled']:.2f}", ha='center', va='center', fontsize=7.5,
                    fontweight='bold', color=text_color(s['mean_scaled']))
            ax.text(x_sum[1], i, f"{s['mean_rank']:.1f}", ha='center', va='center', fontsize=7.5)
            ax.text(x_sum[2], i, f"{int(s['n_datasets'])}/{n_data}", ha='center', va='center', fontsize=7.5,
                    color='#1a1a1a' if s['n_datasets'] == n_data else '#8a8a8a')
        ax.set_xlim(x_fm - 0.3, x_sum[-1] + 0.5)
        ax.set_ylim(n_rows - 0.5, -0.5)
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels([METHODS[m]['label'] for m in raw.index])
        for label, m in zip(ax.get_yticklabels(), raw.index):
            if m == 'terra':
                label.set_fontweight('bold')
        ax.set_xticks([x_fm] + list(x_data) + list(x_sum))
        ax.set_xticklabels(['FM'] + [SHORT[d] for d in datasets] + ['Mean\nscaled', 'Mean\nrank', 'Coverage'], fontsize=7.5)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        # Technology group labels and rules above the dataset names
        above = blended_transform_factory(ax.transData, ax.transAxes)
        lift = 16 if paper else 0                # room for the held-out row
        rule = offset_copy(above, fig=fig, y=30 + lift, units='points')
        start = 0
        for name, ds in GROUPS:
            end = start + len(ds) - 1
            ax.plot([start - 0.42, end + 0.42], [1, 1], transform=rule, color='#8a8a8a', lw=0.8, clip_on=False)
            ax.text((start + end) / 2, 1, name, transform=offset_copy(above, fig=fig, y=33 + lift, units='points'),
                    ha='center', va='bottom', fontsize=8.5, fontweight='medium')
            start = end + 1
        if paper:   # held-out level of each dataset, between the technology and the dataset names
            ax.text(x_fm, 1, 'Held out', transform=offset_copy(above, fig=fig, y=31, units='points'), ha='center',
                    va='center', fontsize=6.5, color='#5a5a5a')
            for j, d in enumerate(datasets):
                level = HELD_OUT[d]
                ax.text(x_data[j], 1, level, transform=offset_copy(above, fig=fig, y=31, units='points'),
                        ha='center', va='center', fontsize=6.5, color='white',
                        bbox=dict(boxstyle='round,pad=0.25', facecolor=HELD_OUT_COLORS[level], edgecolor='none'))
        # Colour bar
        sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 1))
        cbar = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.02)
        cbar.set_label(f'{metric} scaled within dataset\n(0 = worst, 1 = best method)', fontsize=7.5)
        cbar.ax.tick_params(labelsize=7, length=2)
        cbar.outline.set_visible(False)
        ax.set_title(f'Niche identification across datasets ({metric}, {TITLES[protocol]})',
                     fontsize=10, pad=58 + (16 if paper else 0))
        fig.text(0.01, -0.02, f"FM (\u25cf): pretrained foundation model; the other methods are fitted on each dataset. "
                 f"Cell values: {metric}, {TITLES[protocol]}. n/a: not applicable to the technology, no cell-type "
                 "annotation, or (NicheCompass, skin) ground truth annotated with NicheCompass; not run: compute not available; -: no result. Summary columns use only the datasets a method has."
                 + ("\nHeld out (relative to TERRA's pretraining data): section = the benchmark sections were not trained on, "
                    "other sections of the same patients were; dataset = no data of the dataset was trained on, the "
                    "technology was; technology = no data of the technology was trained on." if paper else ''),
                 fontsize=6.5, color='#5a5a5a', ha='left', va='top')
        out.mkdir(parents=True, exist_ok=True)
        for ext in ['png', 'svg', 'pdf']:
            nature_style.finalize(fig)
            fig.savefig(out / f'niche_{metric}_summary_heatmap.{ext}')
        plt.close(fig)


def main():
    global GROUPS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--protocol', choices=['k_grid', 'target'], default=None, help='Default: both.')
    parser.add_argument('--paper', action='store_true',
                        help='Paper figure: the six datasets of PAPER_GROUPS with their held-out level (k_grid); '
                             'written to summary/figures/paper/.')
    a = parser.parse_args()
    if a.paper:
        GROUPS = PAPER_GROUPS
        use_paper_methods()
        write('k_grid', paper=True)
        return
    for p in [a.protocol] if a.protocol else ['k_grid', 'target']:
        write(p)


def write(protocol, paper=False):
    if protocol == 'target':
        collect_results.main()
        headline = pd.read_csv(collect_results.OUT / 'headline.csv')
        out = collect_results.OUT / 'figures' / 'target'
    else:
        headline = k_grid_scores()
        out = collect_results.OUT / 'figures' / ('paper' if paper else '')
    tables = []
    for metric in ['NMI', 'ARI']:
        raw, scaled, status, summary, datasets = score_table(headline, metric)
        plot(raw, scaled, status, summary, datasets, metric, out, protocol, paper)
        t = raw.where(status == 'done', status).copy()
        t.columns = [SHORT[d].replace('\n', ' ') + f' [{d}]' + (f' (held out: {HELD_OUT[d]})' if paper else '')
                     for d in datasets]
        t = pd.concat([t, summary], axis=1)
        t.insert(0, 'metric', metric)
        t.index = [METHODS[m]['label'] for m in t.index]
        tables.append(t)
    pd.concat(tables).to_csv(out / 'niche_summary_table.csv', index_label='method')
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
