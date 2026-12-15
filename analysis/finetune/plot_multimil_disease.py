"""
Disease classification by multiple-instance learning (Supp. Fig. 9e): all foundation models and the non-foundation-model
baselines, sample-level bags, two splits (unseen patients; unseen samples), 4 outer folds each.

Reads <tasks_dir>/xhs_disease-classification-{patient,sample}/model_artifacts/multimil-<model>-bag-sample/
outer-fold_N/test_extra_metrics_outer_fold_N.json (multimil_outer-fold.py). Two levels of the same predictions:
- cell: cell-count-weighted metrics, the metric of the original figure (CELL_Accuracy, CELL_AUC-ROC);
- bag: one prediction per sample (19 test samples per fold), the unit the model classifies.
Bars: mean over the outer folds; dots: folds. Models without results yet are left out (printed).

Writes to --output_dir: multimil-disease_results.csv (one row per model, split and fold) and
multimil-disease_{cell,bag}_{Accuracy,AUC-ROC,Macro-F1}.{svg,png,pdf} (one panel per split).

Usage (terra environment):
    python analysis/finetune/plot_multimil_disease.py
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
import nature_style  # noqa: E402  (same folder)

# label, artifact name (multimil-<name>-bag-sample), colour, foundation model?
# Colours as in the niche label transfer figures (plot_baseline_comparison.py).
MODELS = [
    ('TERRA', 'terra-cell', '#66c2a5', True),
    # cell embedding, like TERRA (terra-cell); the neighbourhood-embedding run (multimil-terra-ssl-bag-sample) is a
    # diagnostic and not plotted
    ('TERRA SSL fine-tuned', 'terra-ssl-cell', '#2f9e7e', True),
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
    ('NicheCompass', 'nichecompass', '#d6b36a', False),
]
SPLITS = [('patient', 'Unseen patients'), ('sample', 'Unseen samples')]
LEVELS = {'cell': 'cell_count_weighted', 'bag': 'bag_level'}
METRICS = {'Accuracy': 'accuracy', 'AUC-ROC': 'auc_roc', 'Macro-F1': 'macro_f1'}
N_FOLDS = 4


def results_table(tasks_dir):
    rows, missing = [], []
    for label, name, _, fm in MODELS:
        for split, _ in SPLITS:
            model_dir = (Path(tasks_dir) / f'xhs_disease-classification-{split}' / 'model_artifacts'
                         / f'multimil-{name}-bag-sample')
            files = [model_dir / f'outer-fold_{k}' / f'test_extra_metrics_outer_fold_{k}.json'
                     for k in range(1, N_FOLDS + 1)]
            if not all(f.exists() for f in files):
                missing.append(f'{label} ({split}: {sum(f.exists() for f in files)}/{N_FOLDS} folds)')
                continue
            for k, f in enumerate(files, 1):
                d = json.loads(f.read_text())
                row = dict(method=label, split=split, fold=k, foundation_model=fm,
                           n_test_bags=d['bag_level']['n_test'], n_test_cells=d['cell_count_weighted']['n_test'])
                for level, key in LEVELS.items():
                    for metric, mkey in METRICS.items():
                        row[f'{level}_{metric}'] = d[key][mkey]
                rows.append(row)
    if missing:
        print('Left out (incomplete):', '; '.join(missing))
    return pd.DataFrame(rows)


def bar_figure(df, column, title, path):
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'legend.fontsize': 6.5, 'axes.linewidth': 0.8, 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'svg.fonttype': 'none'})
    models = [m for m in MODELS if m[0] in set(df['method'])]
    fig, axes = plt.subplots(1, len(SPLITS), figsize=(0.26 * len(models) * len(SPLITS) + 1.6, 2.3), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (split, split_title) in zip(axes, SPLITS):
        sub = df[df['split'] == split]
        for i, (label, _, color, _) in enumerate(models):
            vals = sub.loc[sub['method'] == label, column].to_numpy()
            ax.bar(i, vals.mean(), width=0.75, color=color, edgecolor='black', linewidth=0.7, zorder=2)
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, s=9, color=color, edgecolor='black',
                       linewidth=0.4, alpha=0.8, zorder=3)
        n_fm = sum(m[3] for m in models)
        if 0 < n_fm < len(models):
            ax.axvline(n_fm - 0.5, color='0.55', linestyle=':', linewidth=0.8, zorder=1)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([m[0] for m in models], rotation=45, ha='right')
        ax.set_title(split_title)
        ax.set_ylim(0, 1.03)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel(column.split('_', 1)[1])
    handles = [Line2D([0], [0], marker='o', linestyle='', markerfacecolor=c, markeredgecolor='black',
                      markersize=4.5, label=label) for label, _, c, _ in models]
    axes[-1].legend(handles=handles, loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=False)
    fig.suptitle(title, fontsize=8, y=1.07)
    fig.text(0.0, -0.36, 'Bars: mean over 4 outer folds; dots: folds. Left of the dotted line: foundation models; '
             'right: methods fitted on the dataset.', fontsize=6, color='0.35', ha='left', va='top')
    for ext in ['svg', 'png', 'pdf']:
        nature_style.finalize(fig)
        fig.savefig(path.with_suffix(f'.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {path}.svg/.png/.pdf')


def main(args):
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = results_table(args.tasks_dir)
    df.to_csv(out / 'multimil-disease_results.csv', index=False)
    order = [m[0] for m in MODELS if m[0] in set(df['method'])]
    for level, level_title in [('cell', 'cell-weighted'), ('bag', 'per sample')]:
        cols = [f'{level}_{m}' for m in METRICS]
        print(f'== {level_title}')
        print(df.groupby(['method', 'split'])[cols].mean().unstack('split').reindex(order).round(3).to_string())
        for metric in METRICS:
            bar_figure(df, f'{level}_{metric}', f'Disease classification (MIL, {level_title})',
                       out / f'multimil-disease_{level}_{metric}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tasks_dir', default='/nfs/team361/me13/TERRA/tasks')
    parser.add_argument('--output_dir', default='/nfs/team361/me13/TERRA/figures')
    main(parser.parse_args())
