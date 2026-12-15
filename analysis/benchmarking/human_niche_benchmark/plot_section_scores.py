"""Per-section niche scores of the k-grid clusterings (score_k_grid_sections.py), with sections as replicates.

Reads ``<method>/<dataset>_<method>_k_grid_section_scores.csv`` (one row per k and section) for the paper methods and
the multi-section paper datasets (the single-section datasets have one score each and are left out). Per section the
score is the mean over k = 3, 5, 10, 15, 20; sections with fewer than 2 ground-truth niches are left out (NMI/ARI are
not informative there). Sections of one donor are not independent (lung fibrosis: 22 sections of 18 donors), so the
tables also give the per-donor means.

Writes to ``<FINAL_OUTPUT_FOLDER_PATH>/summary/``:
- ``section_scores_k_grid.csv``: one row per method, dataset and section (mean over k, donor, cells);
- ``section_scores_k_grid_donors.csv``: one row per method, dataset and donor (mean over its sections);
- ``section_scores_k_grid_vs_terra.csv``: per method and dataset, the number of sections and donors in which TERRA
  scores higher (paired: same sections);
- ``extra_figures/sections_k_grid/niche_{NMI,ARI}_sections_k_grid{,_ablation}.{svg,pdf,png}``: paper-style bars
  (bar = mean over sections, error bar = 1 SD, dots = sections), methods in the heatmap's order; ``_ablation`` =
  TERRA and its variants.

Usage (terra environment):
    python plot_section_scores.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.append(str(Path(__file__).parent))
import plot_results as P  # noqa: E402
import plot_summary  # noqa: E402
from bench_utils import FINAL_OUTPUT_FOLDER_PATH, MULTI_SECTION_DATASETS, NOT_APPLICABLE, NOT_RUN  # noqa: E402
import nature_style  # noqa: E402

RESULTS = Path(FINAL_OUTPUT_FOLDER_PATH)
# as score_k_grid_sections.py (not imported: it needs the scoring environment)
PAPER_DATASETS = ['xhs1000-39b_1p', 'xhs49-1b_1p', 'xhl3001-22b_1p', 'chln3004-1b_1p', 'chr78-11b_1p', 'vhb3003-3b_1p']
PAPER_METHODS = ['terra', 'terra_ssl_a16', 'neigh_expr_pca', 'cellcharter', 'nichecompass', 'cell_type_composition_kmeans',
                 'cifm', 'banksy', 'novae', 'scgpt-spatial', 'cellplm', 'stofm', 'aido_tissue', 'nicheformer_rerun',
                 'terra_112m', 'terra_noneigh', 'terra_noneigh_cell_emb_nbavg', 'terra_random']
OUT = RESULTS / 'summary' / 'extra_figures' / 'sections_k_grid'
DATASETS = [d for d in PAPER_DATASETS if d in MULTI_SECTION_DATASETS]
K_GRID = [3, 5, 10, 15, 20]


def collect():
    """One row per method, dataset and section: NMI/ARI averaged over the k-grid."""
    frames, missing = [], []
    for m in PAPER_METHODS:
        for d in DATASETS:
            path = RESULTS / m / f'{d}_{m}_k_grid_section_scores.csv'
            if (m, d) in NOT_APPLICABLE or (m, d) in NOT_RUN:
                continue
            if not path.exists():
                # no dataset-wide k-grid score either: not applicable (e.g. no cell-type annotation), n/a in the figure
                if (RESULTS / m / f'{d}_{m}_k_grid_scores.csv').exists():
                    missing.append((m, d))
                continue
            frames.append(pd.read_csv(path))
    if missing:
        raise FileNotFoundError(f'Missing section scores: {missing}')
    runs = pd.concat(frames, ignore_index=True)
    bad = runs.groupby(['method', 'dataset', 'section'])['k'].apply(lambda s: sorted(s) != K_GRID)
    if bad.any():
        raise ValueError(f'Incomplete k-grid: {list(bad[bad].index)}')
    flat = runs[runs['n_gt_niches'] < 2][['dataset', 'section']].drop_duplicates()
    if len(flat):
        print('Left out (fewer than 2 ground-truth niches):', flat.to_records(index=False).tolist())
    runs = runs[runs['n_gt_niches'] >= 2]
    keys = ['method', 'dataset', 'section', 'donor', 'n_cells', 'n_gt_niches']
    sections = runs.groupby(keys)[['NMI', 'ARI']].mean()
    sections['n_k_not_reached'] = runs.groupby(keys)['matched'].apply(lambda s: int((~s.astype(bool)).sum()))
    return sections.reset_index()


def vs_terra(sections, donors):
    """Sections / donors in which TERRA scores higher than each method (same sections)."""
    out = []
    for unit, table in [('section', sections), ('donor', donors)]:
        for metric in ['NMI', 'ARI']:
            wide = table.pivot_table(index=['dataset', unit], columns='method', values=metric)
            for m in wide.columns.drop('terra'):
                pair = wide[['terra', m]].dropna()
                for d, g in pair.groupby(level='dataset'):
                    out.append(dict(method=m, dataset=d, unit=unit, metric=metric, n=len(g),
                                    terra_higher=int((g['terra'] > g[m]).sum()),
                                    mean_difference=(g['terra'] - g[m]).mean()))
    return (pd.DataFrame(out).pivot_table(index=['method', 'dataset', 'unit', 'n'], columns='metric',
                                          values=['terra_higher', 'mean_difference']))


def figures(sections):
    plot_summary.GROUPS = plot_summary.PAPER_GROUPS
    plot_summary.use_paper_methods()
    raw, *_ = plot_summary.score_table(plot_summary.k_grid_scores(), 'NMI')
    models = [m for m in raw.index if m in PAPER_METHODS]   # heatmap order (best mean scaled NMI first)
    tech = {d: t for t, ds in plot_summary.PAPER_GROUPS for d in ds}
    labels = {d: f"{plot_summary.SHORT[d].replace(chr(10), ' ')} ({tech[d]})" for d in DATASETS}
    n_sections = sections.groupby('dataset')['section'].nunique()
    n_donors = sections.groupby('dataset')['donor'].nunique()
    missing = {k: 'not run' for k in NOT_RUN}
    OUT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(P.PAPER_RC):
        for suffix, methods in [('', models), ('_ablation', P.PAPER_ABLATION)]:
            rows = sections[sections['method'].isin(methods)]
            marks = {(m, d): '‡' for (m, d), g in rows.groupby(['method', 'dataset'])
                     if (g['n_k_not_reached'] > 0).any()}
            for metric in ['NMI', 'ARI']:
                size = (0.3 * len(methods) + 0.8, 2.9) if suffix else (0.24 * len(methods) + 0.6, 2.9)
                fig = P.plot_paper_metric_comparison(
                    rows, metric, labels, methods, size, marks, ncols=2, missing=missing,
                    method_labels=P.PAPER_ABLATION_LABELS if suffix else None)
                for ax, d in zip([a for a in fig.axes if a.get_visible()], DATASETS):
                    level = plot_summary.HELD_OUT[d]
                    ax.set_title(f'{labels[d]}\n{n_sections[d]} sections, {n_donors[d]} donors',
                                 fontweight='medium', pad=16)
                    ax.text(0.5, 1.02, f'held-out {level}', transform=ax.transAxes, ha='center', va='bottom',
                            fontsize=7, color='white',
                            bbox=dict(boxstyle='round,pad=0.25', facecolor=plot_summary.HELD_OUT_COLORS[level],
                                      edgecolor='none'))
                fig.suptitle('Per-section scores of the k-grid clusterings (clustered jointly, scored per section)',
                             fontsize=8, color='0.35', y=1.04)
                fig.text(0.0, -0.03, "Bar: mean over sections; error bar: SD; dots: sections, each the mean over "
                         "k = 3, 5, 10, 15, 20; dashed line: TERRA. ‡: a k that Leiden cannot reach exactly "
                         "(nearest used).\nn/a: not applicable to the technology, no cell-type annotation, or (NicheCompass, skin) ground "
                         "truth annotated with NicheCompass; not run: compute not available.\n"
                         "Sections with fewer than 2 ground-truth niches left out. Sections of one donor are not "
                         "independent." + (P.ABLATION_NOTE if suffix else ''),
                         fontsize=6.5, color='0.35', ha='left', va='top')
                for ext in ['svg', 'pdf', 'png']:
                    nature_style.finalize(fig)
                    fig.savefig(OUT / f'niche_{metric}_sections_k_grid{suffix}.{ext}')
                plt.close(fig)
    print(f'Wrote {OUT}')


def main():
    sections = collect()
    donors = (sections.groupby(['method', 'dataset', 'donor'])
              .agg(NMI=('NMI', 'mean'), ARI=('ARI', 'mean'), n_sections=('section', 'size')).reset_index())
    summary_dir = RESULTS / 'summary'
    sections.to_csv(summary_dir / 'section_scores_k_grid.csv', index=False)
    donors.to_csv(summary_dir / 'section_scores_k_grid_donors.csv', index=False)
    wins = vs_terra(sections, donors)
    wins.to_csv(summary_dir / 'section_scores_k_grid_vs_terra.csv')
    print(sections.groupby(['method', 'dataset'])['NMI'].agg(['mean', 'std']).unstack('dataset').round(3)
          .to_string())
    figures(sections)


if __name__ == '__main__':
    main()
