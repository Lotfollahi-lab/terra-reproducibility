"""
Offline tests of plot_xhs1022_ablation.py on a synthetic campaign with the rows of the corpus ablation manifest (67
corpus rows, 72 mini-corpus rows; variants, categories, labels and replicates of ablation_plan.yaml). Covers:
- bar statistics, labels and marks, bands, captions;
- coverage and missing rows, references and seed-paired differences;
- the layout: text inside the figures for one to three scopes in both fonts, panel columns aligned across rows;
- the written figures and tables, and the errors.
Needs numpy, pandas and matplotlib.

Usage: python test_plot_xhs1022_ablation.py [--scratch DIR] [--keep]
    (a new temporary folder is made inside DIR; with --keep its synthetic tables and figures are kept and printed)
"""

import argparse
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
import matplotlib.colors
import matplotlib.legend
import matplotlib.patches
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plot_xhs1022_ablation as plot  # noqa: E402

N_PASS = 0

# (variant, category, label, replicates), in the plan's order
CORPUS_VARIANTS = [
    ('base', 'base', 'Cell Graph (Combined) | MLP | Rank | 64 | 0.6 | No Norm', 3),
    ('cell_graph_tokenizer_rank', 'tokenizer', 'Cell Graph (Rank)', 3),
    ('cell_graph_tokenizer_counts', 'tokenizer', 'Cell Graph (Counts)', 3),
    ('combined_16_seq_len', 'sequence_length', '16', 3), ('combined_32_seq_len', 'sequence_length', '32', 3),
    ('combined_128_seq_len', 'sequence_length', '128', 3), ('combined_256_seq_len', 'sequence_length', '256', 3),
    ('combined_value_bins_20', 'expression_encoding', '20 Bins', 3),
    ('combined_value_bins_50', 'expression_encoding', '50 Bins', 3),
    ('combined_value_bins_100', 'expression_encoding', '100 Bins', 3),
    ('coord_aligned', 'spatial_encoding', 'Coordinate', 3),
    ('03_mask', 'masking_ratio', '0.3', 3), ('04_mask', 'masking_ratio', '0.4', 3),
    ('05_mask', 'masking_ratio', '0.5', 3), ('07_mask', 'masking_ratio', '0.7', 3),
    ('08_mask', 'masking_ratio', '0.8', 3), ('09_mask', 'masking_ratio', '0.9', 3),
    ('no_metatk', 'metatoken', 'No Metatoken', 3), ('metatoken_dropout', 'metatoken', 'Metatoken Dropout', 3),
    ('192_dim', 'architecture', '192 Dim', 1), ('384_dim', 'architecture', '384 Dim', 1),
    ('960_dim', 'architecture', '960 Dim', 1), ('1152_dim', 'architecture', '1152 Dim', 1),
    ('1_enc_layer', 'architecture', '1 Enc. Layer', 1), ('4_enc_layer', 'architecture', '4 Enc. Layers', 1),
    ('5_enc_layer', 'architecture', '5 Enc. Layers', 1), ('3_pred_layer', 'architecture', '3 Pred. Layers', 3)]
NORMALIZATION_LABELS = ['Mean', 'NZ Mean', 'Gene Corr. RD Mean', 'Gene Corr. RD NZ Mean', 'Seurat v3',
                        'Pearson Residuals']
MINI_VARIANTS = (
    [('cell_neigh_tokenizer_combined', 'tokenizer', 'Cell Neigh. (Combined)', 3),
     ('cell_neigh_tokenizer_rank', 'tokenizer', 'Cell Neigh. (Rank)', 3),
     ('cell_neigh_tokenizer_counts', 'tokenizer', 'Cell Neigh. (Counts)', 3),
     ('shifted_log', 'normalization_unnormalized_ranks', 'Shifted Log', 3),
     ('read_depth_shifted_log', 'normalization_unnormalized_ranks', 'RD Shifted Log', 3),
     ('gene_corrected_read_depth_shifted_log', 'normalization_unnormalized_ranks', 'Gene Corr. RD Shifted Log', 3)]
    + [(name, 'normalization_unnormalized_ranks', label, 3) for name, label in zip(
        ['mean_no_norm_rank', 'nz_mean_no_norm_rank', 'gene_corrected_read_depth_mean_no_norm_rank',
         'gene_corrected_read_depth_nz_mean_no_norm_rank', 'seurat_no_norm_rank', 'pearson_residuals_no_norm_rank'],
        NORMALIZATION_LABELS)]
    + [(name, 'normalization_full', label, 3) for name, label in zip(
        ['mean', 'nz_mean', 'gene_corrected_read_depth_mean', 'gene_corrected_read_depth_nz_mean', 'seurat',
         'pearson_residuals'], NORMALIZATION_LABELS)]
    + [(name, 'normalization_unnormalized_counts', label, 3) for name, label in zip(
        ['no_norm_mean_rank', 'no_norm_nz_mean_rank', 'no_norm_gene_corrected_read_depth_mean_rank',
         'no_norm_gene_corrected_read_depth_nz_mean_rank', 'no_norm_seurat_rank', 'no_norm_pearson_residuals_rank'],
        NORMALIZATION_LABELS)])
SCOPE_CELLS = {'all': (565132, 15), 'psoriasis': (231451, 12), 'eczema': (333681, 14)}
SCOPE_LEVELS = {'all': 0.52, 'psoriasis': 0.57, 'eczema': 0.49}


def check(condition, message):
    global N_PASS
    if not condition:
        raise AssertionError(f'FAIL {message}')
    N_PASS += 1
    print(f'PASS {message}')


def manifest_rows(sources=('corpus', 'minicorpus')) -> list:
    """The manifest's rows: corpus rows first, within each source replicate 1 of every variant, then 2, then 3."""
    rows = []
    for source, variants in (('corpus', CORPUS_VARIANTS), ('minicorpus', MINI_VARIANTS)):
        if source not in sources:
            continue
        for replicate in (1, 2, 3):
            for variant, category, label, replicates in variants:
                if replicate <= replicates:
                    rows.append({'index': len(rows) + 1, 'run_id': f'{variant}_rep{replicate}_{len(rows):08x}',
                                 'category': category, 'variant': variant, 'label': label,
                                 'replicate': replicate, 'source': source})
    return rows


def effect(variant: str) -> float:
    """A fixed synthetic effect of a variant on the scores (base 0)."""
    return 0.0 if variant == 'base' else ((sum(map(ord, variant)) % 23) - 15) / 200


def synthetic_campaign(folder: Path, not_trained=(), unscored=(), legacy=(), per_file=(), short_kgrid=(),
                       partial=(), cells_differ=(), clustering='kmeans', sources=('corpus', 'minicorpus'),
                       seed=0) -> tuple:
    """runs.tsv and status.tsv as summarize_xhs1022_ablation.py writes them. Variants whose runs have
    - `not_trained`, `unscored`: no scores (not trained; trained);
    - `legacy`: no k-grid and no metatoken record (legacy file name: special_tokens null, no pad ratio);
    - `per_file`: per_file_statistics True;
    - `short_kgrid`: a k-grid mean over 4 of the 5 k;
    - `partial`: no scores for replicate 3 (trained);
    - `cells_differ`: replicate 1 scored on 2 cells fewer."""
    rng = np.random.default_rng(seed)
    rows = manifest_rows(sources)
    runs, status = [], []
    for row in rows:
        if row['variant'] in not_trained:
            status.append({**row, 'state': 'not trained', 'detail': ''})
            continue
        if row['variant'] in unscored or (row['variant'] in partial and row['replicate'] == 3):
            status.append({**row, 'state': 'trained, not evaluated', 'detail': ''})
            continue
        legacy_row = row['variant'] in legacy
        status.append({**row, 'state': plot.LEGACY_STATE if legacy_row else 'evaluated', 'detail': ''})
        matched = '5,10,15,20' if row['variant'] in short_kgrid else '3,5,10,15,20'
        for scope, (n_cells, n_labels) in SCOPE_CELLS.items():
            nmi = SCOPE_LEVELS[scope] + effect(row['variant']) + rng.normal(0, 0.01)
            ari = nmi / 2 + rng.normal(0, 0.008)
            fewer = 2 if row['variant'] in cells_differ and row['replicate'] == 1 else 0
            runs.append({**row, 'scope': scope, 'n_cells': n_cells - fewer, 'n_labels': n_labels,
                         'cluster_key': f'neighborhood_emb_kmeans_k{n_labels}', 'NMI': nmi, 'ARI': ari,
                         'NMI_kgrid': math.nan if legacy_row else nmi - 0.03 + rng.normal(0, 0.01),
                         'ARI_kgrid': math.nan if legacy_row else ari - 0.02 + rng.normal(0, 0.008),
                         'kgrid_n_matched': math.nan if legacy_row else len(matched.split(',')),
                         'k_grid': '' if legacy_row else '3,5,10,15,20',
                         'kgrid_matched': '' if legacy_row else matched, 'clustering': clustering,
                         'special_tokens': ('null' if legacy_row else '[]' if row['variant'] == 'no_metatk'
                                            else '["batch"]'),
                         'special_token_pad_ratio': (math.nan if legacy_row else
                                                     0.5 if row['variant'] == 'metatoken_dropout' else 0.0),
                         'tokenized_data_folder_path': f'/data/{row["source"]}.dataset',
                         'per_file_statistics': row['variant'] in per_file})
    folder.mkdir(parents=True, exist_ok=True)
    runs_df, status_df = pd.DataFrame(runs), pd.DataFrame(status)
    runs_df.to_csv(folder / 'runs.tsv', sep='\t', index=False)
    status_df.to_csv(folder / 'status.tsv', sep='\t', index=False)
    return runs_df, status_df


def run_script(*args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(HERE / 'plot_xhs1022_ablation.py'), *map(str, args)],
                          capture_output=True, text=True)


def texts_outside(fig) -> list:
    """What reaches past a figure's edges: an axes with its drawn tick labels, axis labels and texts (tight bbox), or
    a figure or subfigure text (titles, captions, legends)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = fig.bbox

    def outside(extent) -> bool:
        return extent.x0 < box.x0 - 1 or extent.x1 > box.x1 + 1 or extent.y0 < box.y0 - 1 or extent.y1 > box.y1 + 1

    found = [f'axes {ax.get_xlabel()}' for ax in fig.get_axes() if outside(ax.get_tightbbox(renderer))]
    # Tick labels (also those of ticks outside the view, which are not drawn) are in the axes' tight bbox
    tick_labels = {id(label) for ax in fig.get_axes() for axis in (ax.xaxis, ax.yaxis)
                   for tick in axis.get_major_ticks() + axis.get_minor_ticks() for label in (tick.label1, tick.label2)}
    for text in fig.findobj(matplotlib.text.Text):
        if text.axes is None and id(text) not in tick_labels and text.get_visible() and text.get_text().strip() \
                and outside(text.get_window_extent(renderer)):
            found.append(text.get_text()[:50])
    return found


def outside_figure(fig, extent) -> bool:
    box = fig.bbox
    return extent.x0 < box.x0 - 1 or extent.x1 > box.x1 + 1 or extent.y0 < box.y0 - 1 or extent.y1 > box.y1 + 1


def caption_overlaps(fig) -> bool:
    """Whether a legend overlaps the caption text."""
    renderer = fig.canvas.get_renderer()
    texts = [text for text in fig.findobj(matplotlib.text.Text) if text.get_text() == fig.caption_string]
    legends = fig.findobj(matplotlib.legend.Legend)
    if not texts or not legends:
        return False
    text, legend = texts[0].get_window_extent(renderer), legends[0].get_window_extent(renderer)
    return text.overlaps(legend)


def test_statistics(root: Path):
    folder = root / 'statistics'
    synthetic_campaign(folder / 'eval', legacy=('08_mask',), per_file=('seurat',), short_kgrid=('04_mask',))
    runs, status = plot.read_tables(folder / 'eval')
    variants = plot.variant_table(status)
    check(len(variants) == 51 and int(variants['n_planned'].sum()) == 139,
          'variant table: 51 variants, 139 planned runs')
    check(variants.at['192_dim', 'n_planned'] == 1 and variants.at['cell_neigh_tokenizer_rank', 'source']
          == 'minicorpus', 'variant table: planned runs and source per variant')
    bars = plot.category_bars(runs, variants, 'masking_ratio', 'psoriasis', 'NMI')
    check([bar.variant for bar in bars] == ['base', '03_mask', '04_mask', '05_mask', '07_mask', '08_mask', '09_mask'],
          'masking panel: the base first, then the arms in manifest order')
    expected = runs[(runs['variant'] == '05_mask') & (runs['scope'] == 'psoriasis')].sort_values('replicate')['NMI']
    bar = bars[3]
    check(math.isclose(bar.mean, expected.mean()) and math.isclose(bar.sd, expected.std(ddof=1))
          and list(bar.replicates) == [1, 2, 3] and bar.value_text == f'{expected.mean():.3f}',
          'bar: mean and SD (ddof 1) over the replicates, value label')
    check(bars[0].label == '0.6' and bars[0].role == 'base', "base bar: labelled with the base's setting, bold role")
    kgrid = plot.category_bars(runs, variants, 'masking_ratio', 'psoriasis', 'NMI_kgrid')
    check(kgrid[5].n == 0 and kgrid[5].label == '0.8' and kgrid[5].value_text == 'not evaluated (n=0/3)',
          'a variant without k-grid values: no bar, n=0/3 in its value label')
    check(kgrid[2].label == '0.4' + plot.KGRID_MARK and bars[2].label == '0.4',
          'k-grid mean over fewer k: marked in the k-grid panels only')
    partial = plot.Bar('x', 'x', 'k', np.array([0.5, 0.6]), np.array([1, 3]), 3)
    check(partial.value_text == '0.550 (n=2/3)', 'value label: n=k/N for a variant missing runs')
    tokenizer = plot.category_bars(runs, variants, 'tokenizer', 'eczema', 'NMI')
    check([bar.variant for bar in tokenizer] == ['base', 'shifted_log', 'cell_graph_tokenizer_rank',
                                                  'cell_graph_tokenizer_counts', 'cell_neigh_tokenizer_combined',
                                                  'cell_neigh_tokenizer_rank', 'cell_neigh_tokenizer_counts'],
          'tokenizer panel: base, its tokenization on the mini-corpus, then the arms')
    check(tokenizer[1].label == 'CG (Cmb.)' + plot.MINI_MARK and tokenizer[1].role == 'reference'
          and tokenizer[4].label == 'CN (Cmb.)' + plot.MINI_MARK and tokenizer[2].label == 'CG (Rank)',
          'tokenizer labels: short forms, mini-corpus mark')
    check(tokenizer[0].color == plot.CELL_GRAPH_COLOR and tokenizer[1].color == plot.CELL_GRAPH_COLOR
          and tokenizer[4].color == plot.BAR_COLOR, 'tokenizer colours: cell graph dark, cell neighborhood light')
    normalization = plot.normalization_bars(runs, variants, 'all', 'NMI')
    check(len(normalization) == 22 and normalization[0].variant == 'base' and normalization[0].role == 'context'
          and normalization[1].variant == 'shifted_log' and normalization[1].role == 'reference',
          'normalization panel: the base in grey (context), shifted_log the reference, 21 arms')
    seurat = [bar for bar in normalization if bar.variant == 'seurat'][0]
    check(seurat.label == 'Seurat v3' + plot.PER_FILE_MARK
          and seurat.color == plot.NORMALIZATION_GROUPS['normalization_full'][1],
          'normalization: per-file statistics mark and group colour, no mini-corpus mark (all arms are)')
    ordered = plot.sort_bars(kgrid)
    check(ordered[-1].variant == '08_mask' and all(first.mean >= second.mean for first, second in
                                                   zip(ordered[:-2], ordered[1:-1])),
          'sorting: best first, variants without a value last')
    low, high = plot.shared_limits([bars, kgrid])
    check(low == 0.0 and high > max(bar.right for bar in bars + kgrid if bar.n), 'shared limits: room right of the bars')
    negative = [plot.Bar('x', 'x', 'k', np.array([-0.05, 0.02]), np.array([1, 2]), 2)]
    check(plot.shared_limits([negative])[0] < -0.05, 'shared limits: below zero for negative values')
    # Pooled seed SD and the band of panels with one-run arms
    part = runs[runs['scope'] == 'all']
    groups = [group['NMI'].to_numpy() for _, group in part.groupby('variant') if len(group) > 1]
    pooled = math.sqrt(sum(((values - values.mean()) ** 2).sum() for values in groups)
                       / sum(len(values) - 1 for values in groups))
    sd, dof = plot.pooled_sd(runs, 'all', 'NMI')
    check(math.isclose(sd, pooled) and dof == sum(len(values) - 1 for values in groups),
          'pooled seed SD over the variants with two or more runs')
    architecture = plot.category_bars(runs, variants, 'architecture', 'all', 'NMI')
    band = plot.one_run_band(runs, architecture, 'all', 'NMI')
    check(band is not None and math.isclose(band[0], architecture[0].mean) and math.isclose(band[1], pooled)
          and plot.one_run_band(runs, bars, 'psoriasis', 'NMI') is None,
          'band: base mean +/- pooled SD in panels with a one-run arm only')
    check(plot.shared_limits([architecture], [band])[1] >= band[0] + band[1], 'shared limits: include the band')
    # Coverage and missing rows
    complete = plot.complete_runs(runs, ['NMI_kgrid', 'ARI_kgrid'], list(plot.SCOPES))
    missing = plot.missing_rows(runs, status, ['NMI_kgrid', 'ARI_kgrid'], list(plot.SCOPES), complete)
    check(len(complete) == 136 and set(missing['variant']) == {'08_mask'}
          and set(missing['reason']) == {plot.LEGACY_STATE}, 'coverage: legacy rows lack the k-grid')
    complete = plot.complete_runs(runs, ['NMI', 'ARI'], list(plot.SCOPES))
    check(len(complete) == 139, 'coverage: every row has k-means scores')
    zero = runs.copy()
    rows = (zero['variant'] == '05_mask') & (zero['replicate'] == 2)
    zero.loc[rows, ['NMI_kgrid', 'ARI_kgrid']] = math.nan
    zero.loc[rows, 'kgrid_n_matched'] = 0
    complete = plot.complete_runs(zero, ['NMI_kgrid', 'ARI_kgrid'], list(plot.SCOPES))
    missing = plot.missing_rows(zero, status, ['NMI_kgrid', 'ARI_kgrid'], list(plot.SCOPES), complete)
    reason = missing.loc[missing['variant'] == '05_mask', 'reason'].iloc[0]
    check(reason == 'evaluated: no k of the Leiden grid matched', 'missing rows: an evaluated run without a k-grid '
                                                                  'value gets the reason')
    check('1 runs matched no k of the grid' in plot.protocol_sentence(zero, 'kgrid', ['05_mask'], list(plot.SCOPES))
          and plot.KGRID_MARK in plot.protocol_sentence(zero, 'kgrid', ['04_mask'], list(plot.SCOPES))
          and plot.KGRID_MARK not in plot.protocol_sentence(zero, 'kgrid', ['05_mask'], list(plot.SCOPES)),
          'k-grid caption notes only for the variants a figure shows')
    # Captions
    check(plot.metatoken_settings(runs) == (['no_metatk', 'metatoken_dropout'], ['08_mask']),
          'metatoken: in distribution without the token or with padding; legacy records unknown')
    sentence = plot.metatoken_sentence(runs, variants, full=True)
    check('all but No Metatoken, Metatoken Dropout)' in sentence and 'not the benefit' in sentence
          and 'Setting not recorded for 0.8 (scored with the legacy file name)' in sentence
          and 'out of distribution' not in plot.metatoken_sentence(runs, variants, full=False),
          'metatoken sentence: full in the metatoken figures, legacy records named')
    legacy_base = runs.copy()
    first = (legacy_base['variant'] == 'base') & (legacy_base['replicate'] == 1)
    legacy_base.loc[first, 'special_tokens'] = math.nan
    legacy_base.loc[first, 'special_token_pad_ratio'] = math.nan
    check(plot.metatoken_settings(legacy_base)[0] == ['no_metatk', 'metatoken_dropout'],
          'metatoken: a variant is decided by a run with a recorded setting')
    check(plot.parse_tokens('null') is None and plot.parse_tokens(math.nan) is None and plot.parse_tokens('') is None
          and plot.parse_tokens('[]') == [] and plot.parse_tokens('["batch"]') == ['batch'],
          'metatoken records: null, NaN and empty are unknown')
    complete = plot.complete_runs(runs, ['NMI_kgrid', 'ARI_kgrid'], list(plot.SCOPES))
    shown = plot.category_variants(variants, 'architecture')
    check(plot.coverage_sentence(status, complete, shown) == 'Runs shown: 13 of 13 have scores in every panel; '
                                                              'campaign: 136 of 139.',
          'coverage sentence: the runs a figure shows, and the campaign')
    shown = plot.category_variants(variants, 'masking_ratio')
    check(plot.coverage_sentence(status, complete, shown).startswith('Runs shown: 18 of 21 have scores in every panel '
                                                                    '(n=k/N'), 'coverage sentence: n=k/N hint')
    check(plot.protocol_problem(runs, 'kmeans') == '' and plot.protocol_problem(runs, 'kgrid') == '',
          'protocols: runs.tsv of k-means scores fits both')
    check('needs --clustering kmeans' in plot.protocol_problem(runs.assign(clustering='leiden'), 'kmeans')
          and plot.protocol_problem(runs.assign(clustering='leiden'), 'kgrid') == '',
          'protocols: Leiden scores in NMI/ARI are not k-means')
    check("has no ['NMI_kgrid', 'ARI_kgrid']" in plot.protocol_problem(runs.drop(columns=['NMI_kgrid', 'ARI_kgrid']),
                                                                       'kgrid'),
          'protocols: an older runs.tsv without k-grid columns')


def test_differences(root: Path):
    folder = root / 'differences'
    synthetic_campaign(folder / 'eval', not_trained=('seurat_no_norm_rank',), per_file=('pearson_residuals',),
                       short_kgrid=('nz_mean',))
    runs, status = plot.read_tables(folder / 'eval')
    # One missing replicate of the reference of the mini-corpus rows: pairs only where both have a value
    runs = runs[~((runs['variant'] == 'shifted_log') & (runs['replicate'] == 2))]
    variants = plot.variant_table(status)
    check(plot.reference_of('03_mask', 'corpus', variants) == 'base'
          and plot.reference_of('cell_neigh_tokenizer_rank', 'minicorpus', variants) == 'shifted_log'
          and plot.reference_of('shifted_log', 'minicorpus', variants) == 'base'
          and plot.reference_of('base', 'corpus', variants) is None,
          'references: base for corpus rows and shifted_log, shifted_log for the other mini-corpus rows')
    groups = plot.difference_groups(variants)
    check(groups[0] == (plot.MINI_CHECK_TITLE, ['shifted_log']) and 'shifted_log' not in groups[7][1]
          and groups[7][0] == 'Normalization: Unnormalized Ranks', 'groups: the mini-corpus check first')
    table = plot.paired_differences(runs, variants, 'kmeans', list(plot.SCOPES))
    check(len(table) == 50 * 3 * 2 and 'base' not in set(table['variant']),
          'paired differences: every variant but the base, per scope and metric')
    record = table[(table['variant'] == 'nz_mean') & (table['scope'] == 'all') & (table['metric'] == 'NMI')].iloc[0]
    values = runs[(runs['variant'] == 'nz_mean') & (runs['scope'] == 'all')].set_index('replicate')['NMI']
    reference = runs[(runs['variant'] == 'shifted_log') & (runs['scope'] == 'all')].set_index('replicate')['NMI']
    expected = np.array([values[1] - reference[1], values[3] - reference[3]])
    check(record['reference'] == 'shifted_log' and record['n_pairs'] == 2 and record['replicates'] == '1,3'
          and record['n_planned_pairs'] == 3 and math.isclose(record['mean_difference'], expected.mean())
          and math.isclose(record['sd_difference'], expected.std(ddof=1)),
          'paired differences: only replicates both have, mean and SD (ddof 1)')
    record = table[(table['variant'] == '05_mask') & (table['scope'] == 'eczema') & (table['metric'] == 'ARI')].iloc[0]
    values = runs[(runs['variant'] == '05_mask') & (runs['scope'] == 'eczema')].set_index('replicate')['ARI']
    base = runs[(runs['variant'] == 'base') & (runs['scope'] == 'eczema')].set_index('replicate')['ARI']
    check(record['reference'] == 'base' and record['n_pairs'] == 3
          and math.isclose(record['mean_difference'], float((values - base).mean())),
          'paired differences: corpus rows minus the base')
    record = table[(table['variant'] == 'seurat_no_norm_rank') & (table['scope'] == 'all')].iloc[0]
    check(record['n_pairs'] == 0 and math.isnan(record['mean_difference']),
          'paired differences: a variant without runs has no pairs')
    single = table[(table['variant'] == '192_dim') & (table['scope'] == 'all') & (table['metric'] == 'NMI')].iloc[0]
    check(single['n_pairs'] == 1 and math.isnan(single['sd_difference']), 'paired differences: one pair, no SD')
    check(table.loc[table['variant'] == 'pearson_residuals', 'per_file_statistics'].all()
          and not table.loc[table['variant'] == 'mean', 'per_file_statistics'].any(),
          'paired differences: per-file statistics column')
    check(plot.difference_label('nz_mean', table) == 'NZ Mean' + plot.MINI_MARK + ' (n=2/3)'
          and plot.difference_label('192_dim', table) == '192 Dim'
          and plot.difference_label('shifted_log', table) == 'Shifted Log' + plot.MINI_MARK + ' vs. base (n=2/3)'
          and plot.difference_label('seurat_no_norm_rank', table) == 'Seurat v3' + plot.MINI_MARK + ' (n=0/3)'
          and plot.difference_label('pearson_residuals', table) == 'Pearson Residuals' + plot.MINI_MARK
          + plot.PER_FILE_MARK + ' (n=2/3)', 'difference labels: marks, n=k/N when pairs are missing')
    kgrid = plot.paired_differences(runs, variants, 'kgrid', list(plot.SCOPES))
    check(plot.KGRID_MARK in plot.difference_label('nz_mean', kgrid)
          and plot.KGRID_MARK not in plot.difference_label('mean', kgrid), 'difference labels: k-grid mark')
    part = table[(table['scope'] == 'all') & (table['metric'] == 'NMI') & (table['n_pairs'] > 1)]
    expected = math.sqrt(((part['n_pairs'] - 1) * part['sd_difference'] ** 2).sum() / (part['n_pairs'] - 1).sum())
    check(math.isclose(plot.pooled_difference_sd(table, 'all', 'NMI'), expected),
          'pooled SD of the paired differences')


def test_layout(root: Path):
    folder = root / 'layout'
    synthetic_campaign(folder / 'eval', not_trained=('seurat',), legacy=('08_mask',), partial=('base', 'nz_mean'),
                       cells_differ=('nz_mean',))
    runs, status = plot.read_tables(folder / 'eval')
    variants = plot.variant_table(status)
    categories = list(plot.CATEGORY_PANELS)
    try:
        for font in ('DejaVu Sans', 'auto'):
            name = plot.configure_font(font)
            for scopes in (['all'], ['psoriasis', 'all'], list(plot.SCOPES)):
                for protocol in ('kmeans', 'kgrid'):
                    columns = plot.PROTOCOLS[protocol][1]
                    complete = plot.complete_runs(runs, list(columns.values()), scopes)
                    limits = {(scope, metric): plot.shared_limits(
                        [plot.category_bars(runs, variants, category, scope, columns[metric])
                         for category in categories]) for scope in scopes for metric in plot.METRICS}
                    title = f'corpus0p1_ablation - Ablations on xhs1022 ({plot.PROTOCOLS[protocol][0]})'
                    figures = {
                        'ablations': plot.ablation_figure(runs, variants, status, complete, protocol, scopes,
                                                          categories, limits, title),
                        'masking': plot.ablation_figure(runs, variants, status, complete, protocol, scopes,
                                                        ['masking_ratio'], limits,
                                                        title.replace('Ablations', 'Masking Ratio')),
                        'normalization': plot.normalization_figure(runs, variants, status, complete, protocol,
                                                                   scopes, title.replace('Ablations',
                                                                                         'Normalization')),
                        'differences': plot.differences_figure(
                            plot.paired_differences(runs, variants, protocol, scopes), variants, runs, status,
                            complete, protocol, scopes, 'corpus0p1_ablation - Differences to the Reference, Paired '
                                                        f'by Seed, on xhs1022 ({plot.PROTOCOLS[protocol][0]})')}
                    for kind, fig in figures.items():
                        outside = texts_outside(fig)
                        check(not outside, f'{name}, {len(scopes)} scopes, {protocol}, {kind}: every text inside the '
                                           f'figure {outside[:3]}')
                        check(not caption_overlaps(fig), f'{name}, {len(scopes)} scopes, {protocol}, {kind}: legend '
                                                         'clear of the caption text')
                    frames = [artist for artist in figures['ablations'].findobj(matplotlib.patches.Rectangle)
                              if not artist.get_fill() and artist.get_edgecolor()[:3] == matplotlib.colors.to_rgb(
                                  plot.FRAME_COLOR)]
                    check(len(frames) == len(categories) and all(
                        not outside_figure(figures['ablations'], frame.get_window_extent()) for frame in frames),
                        f'{name}, {len(scopes)} scopes, {protocol}: a frame inside the figure per row')
                    columns_aligned = all(
                        len({round(ax.get_position().x0, 6) for ax in column}) == 1
                        and len({round(ax.get_position().x1, 6) for ax in column}) == 1
                        for column in zip(*figures['ablations'].panel_axes))
                    check(columns_aligned, f'{name}, {len(scopes)} scopes, {protocol}: panel columns aligned across '
                                           'the rows')
                    for fig in figures.values():
                        matplotlib.pyplot.close(fig)
    finally:
        plot.configure_font('auto')
    # A campaign without mini-corpus rows: no caption explains marks, references or groups it does not draw
    synthetic_campaign(folder / 'corpus_only', sources=('corpus',))
    runs, status = plot.read_tables(folder / 'corpus_only')
    variants = plot.variant_table(status)
    complete = plot.complete_runs(runs, ['NMI', 'ARI'], list(plot.SCOPES))
    limits = {(scope, metric): plot.shared_limits([plot.category_bars(runs, variants, category, scope, metric)
                                                   for category in categories])
              for scope in plot.SCOPES for metric in plot.METRICS}
    captions = [plot.ablation_figure(runs, variants, status, complete, 'kmeans', list(plot.SCOPES), categories, limits,
                                     'Corpus only').caption_string,
                plot.differences_figure(plot.paired_differences(runs, variants, 'kmeans', list(plot.SCOPES)),
                                        variants, runs, status, complete, 'kmeans', list(plot.SCOPES),
                                        'Corpus only').caption_string]
    matplotlib.pyplot.close('all')
    check(not any(mark in text for text in captions for mark in (plot.MINI_MARK, 'CN (', plot.MINI_CHECK_TITLE)),
          'corpus-only campaign: no mini-corpus, CN or check sentences')


def test_script(root: Path):
    folder = root / 'script'
    synthetic_campaign(folder / 'artifact' / 'eval_xhs1022', legacy=('08_mask', '09_mask'),
                       not_trained=('seurat', 'pearson_residuals'), unscored=('coord_aligned',),
                       per_file=('no_norm_seurat_rank',))
    result = run_script('--artifact_folder_path', folder / 'artifact', '--formats', 'pdf,png')
    check(result.returncode == 0, f'script runs ({result.stderr.strip()[-400:]})')
    figures = folder / 'artifact' / 'eval_xhs1022' / 'figures'
    names = ['xhs1022_ablations', 'xhs1022_normalization', 'xhs1022_paired_differences'] + [
        f'xhs1022_{category}' for category in plot.CATEGORY_PANELS]
    expected = [figures / f'{name}_{protocol}.{extension}' for name in names for protocol in ('kmeans', 'kgrid')
                for extension in ('pdf', 'png')]
    check(all(path.is_file() and path.stat().st_size > 1000 for path in expected),
          f'figures: {len(expected)} files (pdf and png of 10 figures per protocol)')
    check((figures / 'paired_differences_kmeans.tsv').is_file() and (figures / 'paired_differences_kgrid.tsv').is_file(),
          'paired differences tables')
    output = result.stdout
    check(output.startswith('status.tsv of 20'), 'report: the time status.tsv was written')
    check('k-means, k = number of niche labels: 130 of 139 runs have scores' in output
          and 'not trained: 6 (rows 84, 85, 108, 109, 132, 133)' in output
          and 'trained, not evaluated: 3 (rows 11, 38, 58)' in output, 'coverage report: k-means, by state with rows')
    check('Leiden k-grid, mean over k = 3, 5, 10, 15, 20: 124 of 139 runs' in output
          and f'{plot.LEGACY_STATE}: 6 (rows 16, 17, 43, 44, 63, 64)' in output,
          'coverage report: legacy rows lack the k-grid')
    check('DRY_RUN=1 bash submit_corpus_ablation_array.sh datasets/corpus_sub0p1pct.env 84,85,108,109,132,133' in output
          and '--select 11,38,58 --dry_run' in output and '--clustering' not in output,
          'coverage report: the training and scoring dry-run lines')
    missing = pd.read_csv(figures / 'missing_kgrid.tsv', sep='\t')
    check(len(missing) == 15 and list(missing.columns) == ['index', 'run_id', 'variant', 'category', 'replicate',
                                                           'source', 'state', 'reason'],
          'missing rows table')
    check('Wrote 44 files' in output, 'files reported')
    result = run_script('--artifact_folder_path', folder / 'artifact', '--protocols', 'kgrid', '--scopes', 'all',
                        '--formats', 'png', '--figures_folder_path', folder / 'one_scope', '--campaign_name', 'Test',
                        '--font', 'DejaVu Sans')
    check(result.returncode == 0 and (folder / 'one_scope' / 'xhs1022_ablations_kgrid.png').is_file()
          and not (folder / 'one_scope' / 'xhs1022_ablations_kmeans.png').exists(),
          'one protocol, one scope, own output folder, another font')
    synthetic_campaign(folder / 'leiden' / 'eval_xhs1022', clustering='leiden')
    result = run_script('--artifact_folder_path', folder / 'leiden')
    check(result.returncode != 0 and 'needs --clustering kmeans' in result.stderr
          and not (folder / 'leiden' / 'eval_xhs1022' / 'figures').exists(),
          'error before any figure: Leiden scores are not plotted as k-means')
    synthetic_campaign(folder / 'leiden' / 'eval_xhs1022', clustering='leiden', unscored=('coord_aligned',))
    result = run_script('--artifact_folder_path', folder / 'leiden', '--protocols', 'kgrid', '--formats', 'png')
    check(result.returncode == 0 and '--clustering leiden --select 11,38,58 --dry_run' in result.stdout,
          'Leiden scores: the k-grid protocol works, the scoring line names the clustering')


def test_errors(root: Path):
    folder = root / 'errors'
    result = run_script('--artifact_folder_path', folder / 'missing')
    check(result.returncode != 0 and 'run summarize_xhs1022_ablation.py first' in result.stderr,
          'error: no runs.tsv')
    runs, status = synthetic_campaign(folder / 'empty' / 'eval_xhs1022')
    runs.iloc[0:0].to_csv(folder / 'empty' / 'eval_xhs1022' / 'runs.tsv', sep='\t', index=False)
    result = run_script('--artifact_folder_path', folder / 'empty')
    check(result.returncode != 0 and 'has no evaluated run yet' in result.stderr, 'error: no evaluated run')
    synthetic_campaign(folder / 'bad' / 'eval_xhs1022')
    result = run_script('--artifact_folder_path', folder / 'bad', '--protocols', 'leiden')
    check(result.returncode != 0 and 'Unknown or missing' in result.stderr, 'error: unknown protocol')
    runs, status = synthetic_campaign(folder / 'duplicated' / 'eval_xhs1022')
    pd.concat([runs, runs.iloc[:1]]).to_csv(folder / 'duplicated' / 'eval_xhs1022' / 'runs.tsv', sep='\t',
                                            index=False)
    result = run_script('--artifact_folder_path', folder / 'duplicated')
    check(result.returncode != 0 and 'more than one run per variant, scope and replicate' in result.stderr,
          'error: duplicated runs')
    runs, status = synthetic_campaign(folder / 'old' / 'eval_xhs1022')
    runs.drop(columns=['NMI_kgrid', 'ARI_kgrid', 'kgrid_n_matched', 'k_grid', 'kgrid_matched']).to_csv(
        folder / 'old' / 'eval_xhs1022' / 'runs.tsv', sep='\t', index=False)
    result = run_script('--artifact_folder_path', folder / 'old')
    check(result.returncode != 0 and 'written by an older summarize_xhs1022_ablation.py' in result.stderr
          and 'Traceback' not in result.stderr, 'error: an older runs.tsv without k-grid columns, no traceback')
    result = run_script('--artifact_folder_path', folder / 'old', '--protocols', 'kmeans', '--formats', 'png')
    check(result.returncode == 0, 'an older runs.tsv: the k-means protocol works')


def main():
    parser = argparse.ArgumentParser(description='Offline tests of plot_xhs1022_ablation.py.')
    parser.add_argument('--scratch', type=str, default='', help='Folder for the temporary test folder.')
    parser.add_argument('--keep', action='store_true', help='Keep the test folder (tables and figures).')
    args = parser.parse_args()
    root = Path(tempfile.mkdtemp(prefix='test_plot_xhs1022_', dir=args.scratch or None))
    try:
        test_statistics(root)
        test_differences(root)
        test_layout(root)
        test_script(root)
        test_errors(root)
    finally:
        if args.keep:
            print(f'Kept {root}')
        else:
            shutil.rmtree(root, ignore_errors=True)
    print(f'{N_PASS} checks passed.')


if __name__ == '__main__':
    main()
