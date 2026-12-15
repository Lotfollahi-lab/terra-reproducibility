"""
Per-section cell-type identification on the eczema benchmark sections, with fine-tuned TERRA (3-fold: each section
embedded by the model fine-tuned on the other two). Input: score_cell_type_sections.py output.

Bars: mean over the 3 sections (each section: mean over its 9 Leiden resolutions); dots: the sections.
Also writes the per-method summary and the supervised read-out of the fine-tuned classifier (accuracy, macro-F1 on
the held-out section; from terra_finetune_cell_type.py run info).

Usage (terra, banksy or cellcharter environment):
    python plot_cell_type_sections.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / 'human_niche_benchmark'))
import nature_style  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
CELL_TYPE_DIR = REPO / 'artifacts' / 'benchmarking' / 'human_cell_type'
SECTIONS_DIR = CELL_TYPE_DIR / 'sections'
DATASET = 'xhs1000-39b_1p'
# Supervised fine-tuning (terra_finetune_cell_type.py) stays in the scores CSV but not in the figure.
# SSL: embedded with the fine-tuned context encoder; the EMA target encoder ('TERRA SSL fine-tuned, ...') collapses
# with this recipe and stays in the scores CSV only.
# TERRA SSL fine-tuned: the a16 recipe on all cells of the 3 sections (round 7 of the niche benchmark); the earlier
# repo-recipe runs collapse (SSL sweep) and are left out of the figures (still in the scores CSV).
METHODS = ['TERRA', 'TERRA SSL fine-tuned (a16 recipe), all 3 sections (cell)',
           'TERRA SSL fine-tuned (a16 recipe, context enc.), all 3 sections (cell)',
           'TERRA (spatial cell emb.)', 'TERRA SSL fine-tuned (a16 recipe), all 3 sections (spatial)',
           'TERRA SSL fine-tuned (a16 recipe, context enc.), all 3 sections (spatial)',
           'CellPLM', 'Nicheformer', 'scGPT-spatial', 'scVI (held-out)', 'scVI (trained on all 3 sections)']
# Simplified figure (<DATASET>_cell_type_sections_simple.*): one TERRA SSL variant and short labels.
SIMPLE = {'TERRA': 'TERRA (zero-shot)',
          'TERRA SSL fine-tuned (a16 recipe), all 3 sections (cell)': 'TERRA SSL fine-tuned (all 3 sections)',
          'CellPLM': 'CellPLM', 'Nicheformer': 'Nicheformer', 'scGPT-spatial': 'scGPT-spatial',
          'scVI (held-out)': 'scVI (held-out)', 'scVI (trained on all 3 sections)': 'scVI (all 3 sections)'}
SECTION_LABELS = {'1000_batch11': 'batch11 (BK18)', '1000_batch19': 'batch19 (BK39)', '1000_batch32': 'batch32 (BK30)'}


def main():
    scores = pd.read_csv(SECTIONS_DIR / f'{DATASET}_cell_type_section_scores.csv')
    per_section = (scores[scores['section'] != 'all'].groupby(['method', 'section'], sort=False)[['NMI', 'ARI']]
                   .mean().reset_index())
    methods = [m for m in METHODS if m in set(per_section['method'])]
    summary = per_section.groupby('method')[['NMI', 'ARI']].agg(['mean', 'std']).reindex(methods)
    summary.columns = [f'{m}_{s}' for m, s in summary.columns]
    joint = scores[scores['section'] == 'all'].groupby('method')[['NMI', 'ARI']].mean().add_prefix('all_sections_')
    summary = summary.join(joint)
    summary.round(4).to_csv(SECTIONS_DIR / f'{DATASET}_cell_type_section_summary.csv')
    per_section.round(4).to_csv(SECTIONS_DIR / f'{DATASET}_cell_type_section_means.csv', index=False)
    print(summary.round(3).to_string())

    readout = []
    for path in sorted((CELL_TYPE_DIR / 'terra_finetuned').glob('fold*_run_info.json')):
        info = json.load(open(path))
        readout.append(dict(context=info['context'], fold=info['fold'], test_section=info['test_section'], best_lr=info['best_lr'],
                            best_epoch=info['best_epoch'], test_accuracy=info['test_accuracy'],
                            test_macro_f1=info['test_macro_f1']))
    if readout:
        readout = pd.DataFrame(readout)
        readout.to_csv(SECTIONS_DIR / f'{DATASET}_terra_finetuned_classifier.csv', index=False)
        print(readout.round(3).to_string(index=False))

    sns.set(style='white')
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.linewidth': 0.8, 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'svg.fonttype': 'none'})
    palette = dict(zip(METHODS, sns.color_palette('Greens', 4)[1:] + sns.color_palette('Blues', 4)[1:]
                       + sns.color_palette('Set2', 8)[3:8]))
    out = SECTIONS_DIR / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    plot(per_section, methods, {m: m for m in methods}, palette, out / f'{DATASET}_cell_type_sections',
         figsize=(8.5, 3.2), rotation=45)
    simple = [m for m in SIMPLE if m in methods]
    plot(per_section, simple, SIMPLE, palette, out / f'{DATASET}_cell_type_sections_simple',
         figsize=(7.0, 3.4), rotation=35)
    print(f'Wrote {out}')


def plot(per_section, methods, labels, palette, path, figsize, rotation):
    markers = dict(zip(SECTION_LABELS, ['o', 's', '^']))
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for ax, metric in zip(axes, ['NMI', 'ARI']):
        for i, m in enumerate(methods):
            d = per_section[per_section['method'] == m]
            ax.bar(i, d[metric].mean(), width=0.75, color=palette[m], edgecolor='black', linewidth=0.85)
            jitter = np.linspace(-0.15, 0.15, len(d))
            for j, (_, r) in enumerate(d.iterrows()):
                ax.scatter(i + jitter[j], r[metric], s=14, color='white', edgecolor='black', linewidth=0.7,
                           marker=markers.get(r['section'], 'o'), zorder=3)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([labels[m] for m in methods], rotation=rotation,
                           ha='right' if rotation else 'center', fontsize=7 if rotation else 6.5)
        ax.set_ylabel(f'{metric} (↑)')
        ax.set_ylim(0, 1)
        sns.despine(ax=ax)
    handles = [plt.Line2D([], [], marker=markers[s], linestyle='', markerfacecolor='white', markeredgecolor='black',
                          label=SECTION_LABELS[s]) for s in SECTION_LABELS]
    axes[1].legend(handles=handles, title='Section', frameon=False, bbox_to_anchor=(1.0, 1.0), loc='upper left')
    fig.suptitle('Cell-type identification, Xenium eczema, per held-out section', fontsize=9)
    fig.tight_layout()
    for ext in ['svg', 'pdf', 'png']:
        nature_style.finalize(fig)
        fig.savefig(f'{path}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
