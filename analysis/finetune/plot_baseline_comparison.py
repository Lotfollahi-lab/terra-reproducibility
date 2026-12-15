"""
Niche label transfer (Fig. 2b) for all foundation models and the non-foundation-model baselines
(neighbourhood-expression PCA, cell-type composition, BANKSY, CellCharter, NicheCompass), in two benchmarks:

- kNN: zero-shot kNN on frozen embeddings, k selected on the inner fold (aggregated_best_k in cv_results).
  Foundation-model results are the existing runs in --fm_tasks_dir; baselines were run with the same scripts and
  folds in --baseline_tasks_dir.
- Linear probing: one identical linear layer per model (config/finetuning/linear-probing-all_xhs_niche-transfer.yaml:
  z-scored features, seeded), lr selected on the inner fold (aggregated_best_lr); all models in --baseline_tasks_dir.

Per fold, accuracy and macro-F1 are read from the classification report of the selected hyperparameter. The results
tables (one row per model and fold) are written next to the figures. Bars: mean over the 4 outer folds; dots: folds;
style as in boxplot.ipynb.

Best of both (niche-transfer_best_{Accuracy,Macro-F1}): per model and metric, the setting (kNN or linear probing) with
the higher mean over the outer folds; the bar is labelled with the setting it comes from
(niche-transfer_best_results.csv: one row per model, metric and fold).

Usage (terra environment):
    python analysis/finetune/plot_baseline_comparison.py
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
import nature_style  # noqa: E402  (same folder)

# label, artifact name (without the -zeroshot / -linear-probing part), colour, foundation model?
MODELS = [
    ('TERRA', 'terra', '#66c2a5', True),
    ('CellPLM', 'cellplm', '#fc8d62', True),
    ('Nicheformer', 'nicheformer', '#8da0cb', True),
    ('scGPT-spatial', 'scgpt-spatial', '#e78ac3', True),
    ('Novae', 'novae', '#ffd92f', True),
    ('Neigh. Expr. PCA', 'neigh-expr-pca', '#f4a6a6', False),
    ('Cell-Type Comp.', 'cell-type-composition', '#8fa35a', False),
    ('BANKSY', 'banksy', '#b99ad6', False),
    ('CellCharter', 'cellcharter', '#6fb6d8', False),
    ('NicheCompass', 'nichecompass', '#d6b36a', False),
]
# --variant extended: the methods of the niche identification figures, i.e. without NicheCompass (the skin ground-truth
# niches were annotated with NicheCompass) and with CIFM, SToFM, AIDO.Tissue and TERRA SSL fine-tuned
# (analysis/inference/compute_fm_extra_embeddings.py; kNN and linear probing in --baseline_tasks_dir).
# Colours as in the niche identification figures. Output files: niche-transfer-extended_*.
MODELS_EXTENDED = [
    ('TERRA', 'terra', '#66c2a5', True),
    ('TERRA SSL fine-tuned', 'terra-ssl', '#2f9e7e', True),
    ('CellPLM', 'cellplm', '#fc8d62', True),
    ('Nicheformer', 'nicheformer', '#8da0cb', True),
    ('scGPT-spatial', 'scgpt-spatial', '#e78ac3', True),
    ('Novae', 'novae', '#ffd92f', True),
    ('CIFM', 'cifm', '#c47b4b', True),
    ('SToFM', 'stofm', '#5a6fb0', True),
    ('AIDO.Tissue', 'aido-tissue', '#9b4fb0', True),
    ('Neigh. Expr. PCA', 'neigh-expr-pca', '#f4a6a6', False),
    ('Cell-Type Comp.', 'cell-type-composition', '#8fa35a', False),
    ('BANKSY', 'banksy', '#b99ad6', False),
    ('CellCharter', 'cellcharter', '#6fb6d8', False),
]
N_FOLDS = 4
TASK = 'xhs_niche-transfer'


def selected_report(fold_dir, fold):
    """Classification report of the k (kNN) or lr (linear probing) selected on the inner fold."""
    cv = pd.read_csv(fold_dir / f'cv_results_outer_fold_{fold}.csv')
    if 'aggregated_best_k' in cv:
        return fold_dir / f'test_cls_report_k={int(cv["aggregated_best_k"].iloc[0])}.csv'
    if 'aggregated_best_lr' in cv:
        return fold_dir / f'test_cls_report_lr={float(cv["aggregated_best_lr"].iloc[0]):g}.csv'
    raise ValueError(f'No selected hyperparameter in {fold_dir} (columns {list(cv.columns)}).')


def artifact_dir(setting, artifact, foundation_model, fm_dir, baseline_dir):
    if setting == 'kNN':
        if foundation_model:
            # foundation models run by am84 are in fm_dir; the ones added later in baseline_dir
            path = fm_dir / TASK / 'model_artifacts' / f'{artifact}-zeroshot'
            return path if path.exists() else baseline_dir / TASK / 'model_artifacts' / f'{artifact}-zeroshot'
        return baseline_dir / TASK / 'model_artifacts' / artifact
    return baseline_dir / TASK / 'model_artifacts' / f'{artifact}-linear-probing'


def results_table(setting, fm_dir, baseline_dir):
    rows = []
    for label, artifact, _, foundation_model in MODELS:
        base = artifact_dir(setting, artifact, foundation_model, fm_dir, baseline_dir)
        for fold in range(1, N_FOLDS + 1):
            fold_dir = base / f'outer-fold_{fold}'
            if not (fold_dir / f'cv_results_outer_fold_{fold}.csv').exists():
                continue
            path = selected_report(fold_dir, fold)
            report = pd.read_csv(path, index_col=0)
            rows.append({'setting': setting, 'method': label, 'fold': fold, 'source': str(path),
                         'Accuracy': float(report.loc['accuracy'].iloc[0]),
                         'Macro-F1': float(report.loc['macro avg', 'f1-score'])})
    return pd.DataFrame(rows)


SETTING_SHORT = {'kNN': 'kNN', 'Linear probing': 'LP'}


def best_of_settings(tables, metric):
    """Per model: the folds of the setting with the higher mean `metric` (ties: kNN)."""
    df = pd.concat(tables, ignore_index=True)
    means = df.groupby(['method', 'setting'])[metric].mean().unstack('setting').reindex(columns=list(SETTING_SHORT))
    best = means.idxmax(axis=1)
    keep = df[df['setting'] == df['method'].map(best)].copy()
    keep.insert(0, 'metric', metric)
    return keep


def bar_plot(df, metric, title, path, annotate_setting=False):
    """Bars = mean over folds, dots = folds (boxplot.ipynb style); models without results are left out.
    annotate_setting: write the setting of each bar (best-of-both figure) above it."""
    plt.rcParams.update({'font.size': 9, 'svg.fonttype': 'none', 'pdf.fonttype': 42})
    present = [m for m in MODELS if m[0] in set(df['method'])]
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    for i, (label, _, color, _) in enumerate(present):
        values = df.loc[df['method'] == label, metric].values
        ax.bar(i, values.mean(), width=0.7, color=color, edgecolor='black', linewidth=0.85)
        ax.scatter(np.full(len(values), i), values, s=3.6 ** 2, facecolor=color, edgecolor='black',
                   linewidth=0.45, alpha=0.75, zorder=10)
        if annotate_setting:
            setting = df.loc[df['method'] == label, 'setting'].iloc[0]
            ax.text(i, max(values.max(), values.mean()) + 0.02, SETTING_SHORT[setting], ha='center', va='bottom',
                    fontsize=6)
    n_fm = sum(1 for m in present if m[3])
    if 0 < n_fm < len(present):
        ax.axvline(n_fm - 0.5, color='0.6', linestyle=':', linewidth=0.8)
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels([m[0] for m in present], rotation=45, ha='right')
    ax.set_ylabel(metric)
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=9)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    handles = [Line2D([0], [0], marker='o', linestyle='', color='w', markerfacecolor=m[2], markeredgecolor='black',
                      markersize=6, label=m[0]) for m in present]
    ax.legend(handles=handles, frameon=False, bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=7)
    fig.tight_layout()
    for ext in ['svg', 'png']:
        nature_style.finalize(fig)
        fig.savefig(path.with_suffix(f'.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {path}.svg/.png')


SPIDER_STYLE = {'kNN': dict(color='#3b6ea8', linestyle='-', marker='o'),
                'Linear probing': dict(color='#d1495b', linestyle='--', marker='s')}


def spider_plot(tables, metric, path):
    """Radar chart: one spoke per model (foundation models first, clockwise from the top), one polygon per setting
    (mean over the outer folds); the shaded band around each polygon spans the fold minimum to maximum."""
    plt.rcParams.update({'font.size': 9, 'svg.fonttype': 'none', 'pdf.fonttype': 42})
    df = pd.concat(tables, ignore_index=True)
    present = [m for m in MODELS if m[0] in set(df['method'])]
    labels = [m[0] for m in present]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    closed = np.append(angles, angles[0])
    fig, ax = plt.subplots(figsize=(4.6, 4.6), subplot_kw={'projection': 'polar'})
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    for setting, style in SPIDER_STYLE.items():
        stats = (df[df['setting'] == setting].groupby('method')[metric].agg(['mean', 'min', 'max'])
                 .reindex(labels))
        if stats['mean'].isna().all():
            continue
        loop = lambda s: np.append(s.values, s.values[0])  # noqa: E731
        ax.fill_between(closed, loop(stats['min']), loop(stats['max']), color=style['color'], alpha=0.12,
                        linewidth=0, zorder=0.5)
        ax.plot(closed, loop(stats['mean']), color=style['color'], linestyle=style['linestyle'], linewidth=1.6,
                marker=style['marker'], markersize=4, zorder=1, label=setting if setting == 'kNN' else f'{setting} ({SETTING_SHORT[setting]})')
        # dashed circle at TERRA's mean: a model whose spoke lies outside it beats TERRA in this setting
        if 'TERRA' in stats.index and not np.isnan(stats.loc['TERRA', 'mean']):
            ring = np.linspace(0, 2 * np.pi, 361)
            ax.plot(ring, np.full_like(ring, stats.loc['TERRA', 'mean']), color=style['color'], linestyle=(0, (3, 2)),
                    linewidth=0.9, alpha=0.75, zorder=0.8)
    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=8)
    for tick, (label, _, _, foundation_model) in zip(ax.get_xticklabels(), present):
        tick.set_fontweight('bold' if label == 'TERRA' else 'normal')
        tick.set_color('black' if foundation_model else '0.35')
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=6, color='0.4')
    for tick in ax.get_yticklabels():
        tick.set_bbox(dict(facecolor='white', edgecolor='none', pad=0.6, alpha=0.85))
        tick.set_zorder(20)
    ax.set_rlabel_position(180 / len(labels))
    ax.grid(color='0.8', linewidth=0.6)
    ax.set_axisbelow(False)
    ax.spines['polar'].set_color('0.6')
    ax.set_title(f'Niche label transfer: {metric}', fontsize=10, pad=18)
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=8)
    fig.text(0.5, -0.04, ('Mean over 4 outer folds; band = fold range; dashed circles: TERRA\'s mean per setting. '
             'Grey labels: non-foundation-model baselines.'),
             ha='center', fontsize=6, color='0.4')
    fig.tight_layout()
    for ext in ['svg', 'png', 'pdf']:
        nature_style.finalize(fig)
        fig.savefig(path.with_suffix(f'.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {path}.svg/.png/.pdf')


def main(args):
    global MODELS
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    prefix = 'niche-transfer'
    if args.variant == 'extended':
        MODELS, prefix = MODELS_EXTENDED, 'niche-transfer-extended'
    if args.from_csv:
        tables = [pd.read_csv(out / f'{prefix}_{slug}_results.csv') for slug in ['knn', 'linear-probing']]
        for metric in ['Accuracy', 'Macro-F1']:
            spider_plot(tables, metric, out / f'{prefix}_spider_{metric}')
        return
    fm_dir, baseline_dir = Path(args.fm_tasks_dir), Path(args.baseline_tasks_dir)
    tables = []
    for setting, slug in [('kNN', 'knn'), ('Linear probing', 'linear-probing')]:
        df = results_table(setting, fm_dir, baseline_dir)
        if df.empty:
            print(f'{setting}: no results yet')
            continue
        tables.append(df)
        df.to_csv(out / f'{prefix}_{slug}_results.csv', index=False)
        print(f'== {setting}')
        print(df.groupby('method', sort=False)[['Accuracy', 'Macro-F1']].agg(['mean', 'std', 'count']).round(3))
        for metric in ['Accuracy', 'Macro-F1']:
            bar_plot(df, metric, f'Niche label transfer ({setting})', out / f'{prefix}_{slug}_{metric}')

    if tables:
        best = []
        for metric in ['Accuracy', 'Macro-F1']:
            df = best_of_settings(tables, metric)
            best.append(df)
            print(f'== Best of kNN and linear probing ({metric})')
            print(df.groupby(['method', 'setting'], sort=False)[metric].agg(['mean', 'std', 'count']).round(3))
            bar_plot(df, metric, 'Niche label transfer (best of kNN and LP)', out / f'{prefix}_best_{metric}',
                     annotate_setting=True)
        pd.concat(best, ignore_index=True).to_csv(out / f'{prefix}_best_results.csv', index=False)
        for metric in ['Accuracy', 'Macro-F1']:
            spider_plot(tables, metric, out / f'{prefix}_spider_{metric}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Niche label transfer benchmarks (kNN, linear probing).')
    parser.add_argument('--fm_tasks_dir', type=str, default='/nfs/team361/am84/TERRA/tasks')
    parser.add_argument('--baseline_tasks_dir', type=str, default='/nfs/team361/me13/TERRA/tasks')
    parser.add_argument('--output_dir', type=str, default='/nfs/team361/me13/TERRA/figures')
    parser.add_argument('--variant', choices=['main', 'extended'], default='main',
                        help='main: Fig. 2b methods; extended: niche identification methods (see MODELS_EXTENDED).')
    parser.add_argument('--from_csv', action='store_true',
                        help='Only draw the spider charts, from the results tables already in --output_dir.')
    main(parser.parse_args())
