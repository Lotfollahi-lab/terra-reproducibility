"""
Figures of a corpus ablation campaign's scores on the ablation evaluation set xhs1022, in the style of the mouse
ablation figures of the TERRA manuscript (Supp. Figs. 3 and 5; ablation_pipeline/compare_ablations.py). Reads the
tables of summarize_xhs1022_ablation.py (run it first): runs.tsv (one line per evaluated run and scope) and status.tsv
(every manifest row with its state), from --eval_folder_path (default <artifact folder>/eval_xhs1022). Writes into
--figures_folder_path (default <eval folder>/figures), for each clustering protocol (--protocols):
- kmeans: k-means with k = number of niche labels (runs.tsv NMI, ARI; summarized with --clustering kmeans);
- kgrid: the benchmarks' Leiden k-grid, the mean over the matched k of k = 3, 5, 10, 15, 20 (NMI_kgrid, ARI_kgrid).
  The scan skips a k that no resolution step gives exactly, and which k it skips differs between runs; the scores
  depend on k (on average they rise with it). So the bars (means of each run's mean over its own matched k) are not
  comparable between variants whose runs matched other k, and each paired difference (a run minus its reference's
  run of the same seed) is taken over the k both runs matched (xhs1022_kgrid.py).

Figures (--formats, default pdf and png):
- xhs1022_ablations_<protocol>: the Supp. Fig. 3 layout. One row per category (tokenizer, sequence length, expression
  encoding, spatial encoding, masking ratio, metatoken, architecture), with an NMI and an ARI panel for each scope
  (--scopes: psoriasis, eczema, all sections). The base runs are each category's reference bar, labelled with the
  base's setting in that category (bold; dashed line: their mean). The tokenizer panels also show the base
  tokenization trained on the mini-corpus (variant shifted_log, 'CG (Cmb.)' with the mini-corpus mark; dotted line),
  the reference of the cell-neighborhood arms, which are trained on the mini-corpus too. The panels of a column share
  their x axis and width, so bar lengths compare across rows.
- xhs1022_normalization_<protocol>: the Supp. Fig. 5 layout. The normalization arms (all trained on the mini-corpus)
  are coloured by group (unnormalized ranks, unnormalized counts, full normalization). The base (corpus) is in grey: it
  has the tokenization of the Shifted Log arm, read from the corpus. Shifted Log is the reference (bold, dashed line).
- xhs1022_paired_differences_<protocol>: per variant, the difference to its reference paired by replicate (replicate r
  has seed 1000 r in every variant). Corpus rows are compared with the base, mini-corpus rows with shifted_log, the
  base's tokenization on the mini-corpus. The summary's variants.tsv pairs every variant with the base instead.
  A first group, the mini-corpus check, is shifted_log minus the base. These runs have the same index cells and tokens
  up to distance ties, in another data order, so the difference is expected within seed noise. The figure shows the
  mean and SD (ddof 1) over the pairs, dots per pair, and a grey band of the pooled SD of the paired differences.
  For the k-grid, a pair's difference is the mean of the per-k differences (runs.tsv NMI_k<k>, ARI_k<k>) over the k
  both runs matched; a pair whose runs matched k but none in common is left out.
- xhs1022_<category>_<protocol>: each category row of the first figure on its own.

Tables:
- paired_differences_<protocol>.tsv: the numbers of the differences figure; for the k-grid also the shared k of each
  pair (shared_k, in the order of replicates: 3,10,15;10,15,20), the fewest (n_shared_k_min) and the replicates left
  out for want of a shared k (no_shared_k).
- missing_<protocol>.tsv: the manifest rows without a score of the protocol in a selected scope, with their state
  and the reason.

Statistics and marks:
- Bars: the mean over the runs (replicates) of a variant. Error bars: the SD (ddof 1), none for one run.
- Dots: the runs, coloured by replicate.
- Value labels: the mean, with n=k/N when only k of the N runs in the manifest have a value.
- Bars are sorted best first in every panel, as in the published figures.
- Panels with a one-run arm (architecture) have a grey band: the base mean plus or minus the seed SD, pooled over the
  variants with two or more runs.
- Tick label marks:
  - mini-corpus variants: a dagger;
  - per-file statistics (*, runs.tsv per_file_statistics): from mini-corpus files in training, from full sections in
    the evaluation;
  - k-grid means over fewer k than the grid (section sign, bars only; runs.tsv kgrid_n_matched).
- A run without a value for a metric (e.g. scored before the k-grid existed, legacy file name; or no k of the grid
  matched) counts as not evaluated for it.
- Captions state the protocol, the cells and how many of the runs shown have scores.

Caveats stated in the figures:
- The cell-neighborhood arms read raw count values: the plan's cell_neigh tokenization has no normalization. The base,
  the cell-graph arms and Shifted Log read shifted-log values; the rank arms read none. So CN (Cmb.) and CN (Cnts.)
  differ from their references in the value transform too.
- Metatokens are padded at inference for every run. That is out of distribution for runs trained with the batch token
  and no padding.

Not here:
- Supp. Fig. 3's Integration column: the xhs1022 evaluation scores niches only.
- Supp. Fig. 4: expressed genes per cell.
- Supp. Fig. 6: UMAP and spatial maps, which need embeddings (test_model_checkpoint.py --cache_adata).

Is everything complete? (GPU head node)
1. Training: in the ablation_pipeline export of review/minicorpus, DRY_RUN=1 bash submit_corpus_ablation_array.sh
   datasets/corpus_sub0p1pct.env 1-139 gives the training state of every row (trained, queued or running, waiting for
   data, to submit).
2. Evaluation: submit_xhs1022_ablation_eval.py --artifact_folder_path <A> --dry_run gives the scoring state of every
   trained row ('evaluated: 139': every run is scored with its last checkpoint), including queued, failed and waiting
   evaluation jobs; --resubmit_failed submits failed rows again once their cause is fixed. It shows rows without a
   finished training as 'not trained' (step 1 tells why).
3. summarize_xhs1022_ablation.py: its warnings (cells, k grid) and status.tsv.
4. This script prints, per protocol, the rows without a score in the selected scopes with their state and reason and
   the lines of steps 1 and 2 for them, and writes them to missing_<protocol>.tsv.

Usage:
    python plot_xhs1022_ablation.py \
        --artifact_folder_path /nfs/team361/sb75/terra-reproducibility/artifacts/corpus0p1_ablation \
        [--protocols kmeans,kgrid] [--scopes psoriasis,eczema,all] [--formats pdf,png] [--font auto]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import textwrap
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402
from xhs1022_kgrid import format_k, matched_k, shared_k_difference  # noqa: E402

SCOPES = ('psoriasis', 'eczema', 'all')
SCOPE_TITLES = {'psoriasis': 'Psoriasis', 'eczema': 'Eczema', 'all': 'All Sections'}
# Protocol: (title, runs.tsv column per metric)
PROTOCOLS = {'kmeans': ('k-means, k = number of niche labels', {'NMI': 'NMI', 'ARI': 'ARI'}),
             'kgrid': ('Leiden k-grid, k = 3, 5, 10, 15, 20', {'NMI': 'NMI_kgrid', 'ARI': 'ARI_kgrid'})}
METRICS = ('NMI', 'ARI')
BASE_VARIANT = 'base'
# The base's tokenization (shifted-log values) trained on the mini-corpus: the reference of the mini-corpus rows
MINI_BASE_VARIANT = 'shifted_log'
MINI_SOURCE = 'minicorpus'
CATEGORY_PANELS = ('tokenizer', 'sequence_length', 'expression_encoding', 'spatial_encoding', 'masking_ratio',
                   'metatoken', 'architecture')
CATEGORY_TITLES = {'tokenizer': 'Tokenizer', 'sequence_length': 'Sequence Length per Cell',
                   'expression_encoding': 'Expression Encoding', 'spatial_encoding': 'Spatial Encoding',
                   'masking_ratio': 'Masking Ratio', 'metatoken': 'Metatoken', 'architecture': 'Architecture',
                   'normalization_unnormalized_ranks': 'Normalization: Unnormalized Ranks',
                   'normalization_full': 'Normalization: Full Normalization',
                   'normalization_unnormalized_counts': 'Normalization: Unnormalized Counts'}
MINI_CHECK_TITLE = 'Mini-Corpus Check'
# Normalization categories (groups of Supp. Fig. 5) and their colours
NORMALIZATION_GROUPS = {'normalization_unnormalized_ranks': ('Unnormalized Ranks', '#2E4A6B'),
                        'normalization_unnormalized_counts': ('Unnormalized Counts', '#4F95C8'),
                        'normalization_full': ('Full Normalization', '#BFD9EC')}
# Order of the categories in the paired-differences figure (after the mini-corpus check)
DIFFERENCE_CATEGORIES = ('tokenizer', 'sequence_length', 'expression_encoding', 'spatial_encoding', 'masking_ratio',
                         'metatoken', 'normalization_unnormalized_ranks', 'normalization_full',
                         'normalization_unnormalized_counts', 'architecture')
# The base's setting in each category (its bar label there)
BASE_LABELS = {'tokenizer': 'CG (Cmb.)', 'sequence_length': '64', 'expression_encoding': 'MLP',
               'spatial_encoding': 'Rank', 'masking_ratio': '0.6', 'metatoken': 'Metatoken',
               'architecture': 'Base (768/3/1)'}
NORMALIZATION_BASE_LABEL = 'Shifted Log (base, corpus)'
# Shorter labels, as in the published figures
SHORT_LABELS = {'Cell Graph (Combined)': 'CG (Cmb.)', 'Cell Graph (Rank)': 'CG (Rank)',
                'Cell Graph (Counts)': 'CG (Cnts.)', 'Cell Neigh. (Combined)': 'CN (Cmb.)',
                'Cell Neigh. (Rank)': 'CN (Rank)', 'Cell Neigh. (Counts)': 'CN (Cnts.)', 'Coordinate': 'Coord'}
BAR_COLOR = '#56B4E9'
CELL_GRAPH_COLOR = '#2E4A6B'
CORPUS_BASE_COLOR = '#A6A6A6'
DOT_COLORS = ('#F0E442', '#E69F00', '#D55E00')
HEADER_COLOR = '#E6E7E8'
FRAME_COLOR = '#D0D0D0'
BAND_COLOR = '0.9'
BAR_ALPHA = 0.9
MINI_MARK = '†'
PER_FILE_MARK = '*'
KGRID_MARK = '§'
RUN_COLUMNS = ('run_id', 'variant', 'category', 'label', 'replicate', 'source', 'scope')
STATUS_COLUMNS = ('index', 'run_id', 'variant', 'category', 'label', 'replicate', 'source', 'state')
LEGACY_STATE = 'evaluated (no k-grid, legacy file name)'
# States of status.tsv whose rows wait for their training (the training dry run tells why)
TRAINING_STATES = ('not trained', 'evaluated before training finished')
# The cell-neighborhood arms that read count values: raw counts (the plan's cell_neigh tokenization has no
# normalization), while the base, the other cell-graph arms and Shifted Log read shifted-log values
CN_VALUE_VARIANTS = ('cell_neigh_tokenizer_combined', 'cell_neigh_tokenizer_counts')
# The campaign's training env (ablation_pipeline), for the training dry-run line of the coverage report
TRAINING_ENV = 'datasets/corpus_sub0p1pct.env'
# Layout (inches): bar pitch, a row's other height (titles, x axis), the part of it a row title takes, scope width,
# white space between framed rows
BAR_HEIGHT = 0.23
ROW_EXTRA = 0.85
ROW_TITLE = 0.22
SCOPE_WIDTH = 5.4
ROW_GAP = 0.12
CAPTION_FONT_SIZE = 6.8
# Characters per inch of a 12 pt title and of 6.8 pt caption text (configure_font: DejaVu Sans is wider than Arial)
TITLE_CHARACTERS_PER_INCH = 12.0
CAPTION_CHARACTERS_PER_INCH = 21.0

def configure_font(name: str = 'auto') -> str:
    """Arial or Helvetica if installed (as the manuscript figures), else matplotlib's DejaVu Sans, or `name`; picking an
    installed font avoids a findfont warning per text. Sets the text widths the titles and captions are wrapped to."""
    global TITLE_CHARACTERS_PER_INCH, CAPTION_CHARACTERS_PER_INCH
    if name == 'auto':
        installed = {font.name for font in font_manager.fontManager.ttflist}
        name = next((font for font in ('Arial', 'Helvetica') if font in installed), 'DejaVu Sans')
    narrow = name in ('Arial', 'Helvetica')
    # Measured: 12 pt titles 13.2 (Arial) and 11.7 (DejaVu Sans) characters per inch; 6.8 pt captions at least 22.4
    # and 20.2 characters per inch
    TITLE_CHARACTERS_PER_INCH = 12.0 if narrow else 10.5
    CAPTION_CHARACTERS_PER_INCH = 21.0 if narrow else 18.5
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': [name, 'DejaVu Sans'], 'font.size': 8,
                         'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 200,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    return name


configure_font()


@dataclass
class Bar:
    """A variant in a panel: its runs' values of one metric and scope (those with a value) and replicates."""
    variant: str
    label: str
    color: str
    values: np.ndarray
    replicates: np.ndarray
    n_planned: int
    # 'base': bold, dashed line at the mean; 'reference': bold, dotted line (dashed if the panel has no base bar);
    # 'context' (the corpus base in the normalization panels), 'arm'
    role: str = 'arm'

    @property
    def n(self) -> int:
        return len(self.values)

    @property
    def mean(self) -> float:
        return float(np.mean(self.values)) if self.n else math.nan

    @property
    def sd(self) -> float:
        return float(np.std(self.values, ddof=1)) if self.n > 1 else math.nan

    @property
    def right(self) -> float:
        """Rightmost drawn x: dots, mean + SD."""
        return max(float(np.max(self.values)), self.mean + (self.sd if np.isfinite(self.sd) else 0.0)) \
            if self.n else math.nan

    @property
    def left(self) -> float:
        return min(float(np.min(self.values)), self.mean - (self.sd if np.isfinite(self.sd) else 0.0)) \
            if self.n else math.nan

    @property
    def value_text(self) -> str:
        text = f'{self.mean:.3f}' if self.n else 'not evaluated'
        return text + (f' (n={self.n}/{self.n_planned})' if self.n < self.n_planned else '')


# Tables

def as_bool(values: pd.Series) -> pd.Series:
    """True/False of a TSV column (bools, or their text after a round trip; empty: False)."""
    return values.map(lambda value: str(value).strip().lower() in ('true', '1'))


def read_tables(eval_folder_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """runs.tsv and status.tsv of summarize_xhs1022_ablation.py, with the columns this script reads."""
    tables = {}
    for name, columns in (('runs', RUN_COLUMNS), ('status', STATUS_COLUMNS)):
        path = eval_folder_path / f'{name}.tsv'
        if not path.is_file():
            raise FileNotFoundError(f'{path} does not exist: run summarize_xhs1022_ablation.py first.')
        # k lists as text (a column of single k would be read as numbers)
        table = pd.read_csv(path, sep='\t', dtype={'run_id': str, 'variant': str, 'category': str, 'label': str,
                                                   'k_grid': str, 'kgrid_matched': str})
        missing = [column for column in columns if column not in table.columns and column != 'source']
        if missing:
            raise ValueError(f'{path} lacks the columns {missing}: written by another version of '
                             'summarize_xhs1022_ablation.py?')
        table['source'] = table['source'].fillna('corpus') if 'source' in table.columns else 'corpus'
        tables[name] = table
    runs, status = tables['runs'], tables['status']
    if status.empty:
        raise ValueError(f"{eval_folder_path / 'status.tsv'} has no rows.")
    runs['per_file_statistics'] = (as_bool(runs['per_file_statistics']) if 'per_file_statistics' in runs.columns
                                   else False)
    duplicated = runs.duplicated(['variant', 'scope', 'replicate'], keep=False)
    if duplicated.any():
        examples = runs.loc[duplicated, ['variant', 'scope', 'replicate', 'run_id']].head(4).to_dict('records')
        raise ValueError(f'runs.tsv has more than one run per variant, scope and replicate, e.g. {examples}.')
    return runs, status


def protocol_problem(runs: pd.DataFrame, protocol: str) -> str:
    """Why runs.tsv cannot be plotted with a protocol: its columns are missing (an older summary), or the NMI/ARI
    columns hold the scores of another clustering than k-means (summarize_xhs1022_ablation.py --clustering)."""
    columns = list(PROTOCOLS[protocol][1].values())
    missing = [column for column in columns if column not in runs.columns]
    if missing:
        return (f'runs.tsv has no {missing} (written by an older summarize_xhs1022_ablation.py: run it again, or '
                f'leave out --protocols {protocol}).')
    if protocol == 'kmeans' and 'clustering' in runs.columns:
        methods = {str(method) for method in runs['clustering'].dropna() if str(method).strip()}
        if methods - {'kmeans'}:
            return (f'runs.tsv holds {sorted(methods)} scores in NMI/ARI (summarize_xhs1022_ablation.py --clustering): '
                    'the kmeans protocol needs --clustering kmeans; plot the Leiden k-grid alone with --protocols '
                    'kgrid.')
    if protocol == 'kgrid':
        # The paired differences need the matched k and the per-k scores of every run with a k-grid mean
        has_means = any(pd.to_numeric(runs[column], errors='coerce').notna().any() for column in columns)
        per_k = [column for column in runs.columns if column.startswith(('NMI_k', 'ARI_k'))
                 and column.rsplit('_k', 1)[1].isdigit()]
        if has_means and ('kgrid_matched' not in runs.columns or not per_k):
            return ('runs.tsv has k-grid means but no kgrid_matched or per-k columns (NMI_k<k>, ARI_k<k>), which the '
                    'paired k-grid differences need (written by an older summarize_xhs1022_ablation.py: run it again, '
                    'or leave out --protocols kgrid).')
    return ''


def variant_table(status: pd.DataFrame) -> pd.DataFrame:
    """One row per variant of the manifest (in its order): category, label, source, planned runs."""
    return (status.groupby('variant', sort=False)
            .agg(category=('category', 'first'), label=('label', 'first'), source=('source', 'first'),
                 n_planned=('run_id', 'count')))


def values_by_replicate(runs: pd.DataFrame, variant: str, scope: str, column: str) -> dict:
    """replicate -> value of the variant's runs with a value of `column` in `scope`."""
    if column not in runs.columns:
        return {}
    part = runs[(runs['variant'] == variant) & (runs['scope'] == scope)]
    values = pd.to_numeric(part[column], errors='coerce')
    return {int(replicate): float(value) for replicate, value in zip(part['replicate'], values) if np.isfinite(value)}


def k_grid_size(runs: pd.DataFrame) -> int:
    """The number of k of the Leiden k-grid (runs.tsv k_grid; 0 without)."""
    if 'k_grid' not in runs.columns:
        return 0
    return max((len([k for k in str(grid).split(',') if k.strip()]) for grid in runs['k_grid'].dropna()), default=0)


def short_kgrid_mask(runs: pd.DataFrame, column: str) -> pd.Series:
    """Lines whose k-grid mean of `column` is over fewer k than the grid (only for the k-grid columns)."""
    if not column.endswith('_kgrid') or column not in runs.columns or 'kgrid_n_matched' not in runs.columns:
        return pd.Series(False, index=runs.index)
    matched = pd.to_numeric(runs['kgrid_n_matched'], errors='coerce')
    values = pd.to_numeric(runs[column], errors='coerce')
    return values.notna() & matched.notna() & (matched < k_grid_size(runs))


def has_short_kgrid(runs: pd.DataFrame, variant: str, scopes: list, column: str) -> bool:
    mask = short_kgrid_mask(runs, column)
    return bool((mask & (runs['variant'] == variant) & runs['scope'].isin(scopes)).any())


def has_per_file_statistics(runs: pd.DataFrame, variant: str) -> bool:
    return bool(runs.loc[runs['variant'] == variant, 'per_file_statistics'].any())


def pooled_sd(runs: pd.DataFrame, scope: str, column: str) -> tuple[float, int]:
    """The seed SD in a scope, pooled over the variants with two or more runs with a value (ddof 1 within each), and
    its degrees of freedom."""
    if column not in runs.columns:
        return math.nan, 0
    part = runs[runs['scope'] == scope]
    values = pd.to_numeric(part[column], errors='coerce')
    squares, dof = 0.0, 0
    for _, group in values.groupby(part['variant']):
        group = group.dropna()
        if len(group) > 1:
            squares += float(((group - group.mean()) ** 2).sum())
            dof += len(group) - 1
    return (math.sqrt(squares / dof), dof) if dof else (math.nan, 0)


# Bars

def make_bar(runs: pd.DataFrame, variants: pd.DataFrame, variant: str, label: str, scope: str, column: str,
             color: str, role: str = 'arm', mark_source: bool = True) -> Bar:
    """A variant's bar; `mark_source` False: no mini-corpus mark (a panel whose arms are all mini-corpus rows)."""
    values = values_by_replicate(runs, variant, scope, column)
    replicates = np.array(sorted(values), dtype=int)
    text = SHORT_LABELS.get(label, label)
    if mark_source and variants.at[variant, 'source'] == MINI_SOURCE:
        text += MINI_MARK
    if has_per_file_statistics(runs, variant):
        text += PER_FILE_MARK
    if has_short_kgrid(runs, variant, [scope], column):
        text += KGRID_MARK
    return Bar(variant, text, color, np.array([values[replicate] for replicate in replicates], dtype=float),
               replicates, int(variants.at[variant, 'n_planned']), role)


def category_variants(variants: pd.DataFrame, category: str) -> list:
    """The variants a category panel shows: the base, in the tokenizer panel the base's tokenization on the
    mini-corpus, then the category's variants."""
    shown = [BASE_VARIANT] if BASE_VARIANT in variants.index else []
    if category == 'tokenizer' and MINI_BASE_VARIANT in variants.index:
        shown.append(MINI_BASE_VARIANT)
    return shown + list(variants.index[variants['category'] == category])


def category_bars(runs: pd.DataFrame, variants: pd.DataFrame, category: str, scope: str, column: str) -> list:
    """The bars of a category panel; the base labelled with its setting in the category."""
    bars = []
    for variant in category_variants(variants, category):
        if variant == BASE_VARIANT:
            label, role = BASE_LABELS.get(category, 'Base'), 'base'
        elif variant == MINI_BASE_VARIANT and category == 'tokenizer':
            label, role = BASE_LABELS['tokenizer'], 'reference'
        else:
            label, role = variants.at[variant, 'label'], 'arm'
        cell_graph = variant in (BASE_VARIANT, MINI_BASE_VARIANT) or variant.startswith('cell_graph')
        color = CELL_GRAPH_COLOR if category == 'tokenizer' and cell_graph else BAR_COLOR
        bars.append(make_bar(runs, variants, variant, label, scope, column, color, role))
    return bars


def normalization_variants(variants: pd.DataFrame) -> list:
    shown = [BASE_VARIANT] if BASE_VARIANT in variants.index else []
    return shown + list(variants.index[variants['category'].isin(list(NORMALIZATION_GROUPS))])


def normalization_bars(runs: pd.DataFrame, variants: pd.DataFrame, scope: str, column: str) -> list:
    """The bars of the normalization panel: the base (corpus) in grey, then the arms coloured by group; shifted_log
    (the base's tokenization on the mini-corpus) is the reference."""
    bars = []
    for variant in normalization_variants(variants):
        if variant == BASE_VARIANT:
            bars.append(make_bar(runs, variants, variant, NORMALIZATION_BASE_LABEL, scope, column,
                                 CORPUS_BASE_COLOR, 'context'))
        else:
            bars.append(make_bar(runs, variants, variant, variants.at[variant, 'label'], scope, column,
                                 NORMALIZATION_GROUPS[variants.at[variant, 'category']][1],
                                 'reference' if variant == MINI_BASE_VARIANT else 'arm', mark_source=False))
    return bars


def sort_bars(bars: list) -> list:
    """Best (highest mean) first; variants without a value last, in their order."""
    return sorted(bars, key=lambda bar: (bar.n == 0, -bar.mean if bar.n else 0.0))


def one_run_band(runs: pd.DataFrame, bars: list, scope: str, column: str) -> tuple | None:
    """For a panel with an arm of one planned run: (base mean, pooled seed SD), the noise reference of
    compare_ablations.py; None otherwise or without a base value."""
    base = next((bar for bar in bars if bar.role == 'base' and bar.n), None)
    if base is None or not any(bar.role == 'arm' and bar.n_planned == 1 for bar in bars):
        return None
    sd, _ = pooled_sd(runs, scope, column)
    return (base.mean, sd) if np.isfinite(sd) else None


def shared_limits(bar_lists: list, bands: list = ()) -> tuple[float, float]:
    """x limits for panels sharing an axis: from 0 (or below, for negative values) to the rightmost dot, error bar or
    band, with room for the value labels (more if a label carries n=k/N)."""
    lefts = [bar.left for bars in bar_lists for bar in bars if bar.n]
    rights = [bar.right for bars in bar_lists for bar in bars if bar.n]
    for band in bands:
        if band is not None:
            lefts.append(band[0] - band[1])
            rights.append(band[0] + band[1])
    if not rights:
        return 0.0, 1.0
    low, high = min(0.0, min(lefts)), max(0.0, max(rights))
    span = (high - low) or 1.0
    room = 0.45 if any(0 < bar.n < bar.n_planned for bars in bar_lists for bar in bars) else 0.3
    return (low - 0.04 * span if low < 0 else 0.0), high + room * span


def draw_bars(ax, bars: list, xlim: tuple, metric: str, band: tuple | None = None):
    """Horizontal bars (sorted best first), SD error bars, dots by replicate, value labels, the reference lines and
    the noise band."""
    bars = sort_bars(bars)
    span = xlim[1] - xlim[0]
    rng = np.random.default_rng(7)
    if band is not None:
        ax.axvspan(band[0] - band[1], band[0] + band[1], color=BAND_COLOR, linewidth=0, zorder=0)
    if xlim[0] < 0:
        ax.axvline(0, color='0.25', linewidth=0.6, zorder=1)
    base = next((bar for bar in bars if bar.role == 'base' and bar.n), None)
    reference = next((bar for bar in bars if bar.role == 'reference' and bar.n), None)
    if base is not None:
        ax.axvline(base.mean, color='0.3', linewidth=0.6, linestyle='--', zorder=1)
    if reference is not None:
        dotted = any(bar.role == 'base' for bar in bars)
        ax.axvline(reference.mean, color='0.3', linewidth=0.75, linestyle=':' if dotted else '--', zorder=1)
    for position, bar in enumerate(bars):
        if not bar.n:
            # A swatch in the bar's colour keeps the group of an arm without a value (normalization panels)
            ax.scatter([xlim[0] + 0.025 * span], [position], marker='s', s=12, color=bar.color, alpha=BAR_ALPHA,
                       edgecolors='0.45', linewidths=0.4, zorder=3)
            ax.text(xlim[0] + 0.05 * span, position, bar.value_text, va='center', fontsize=6, color='0.4',
                    style='italic')
            continue
        ax.barh(position, bar.mean, height=0.62, color=bar.color, alpha=BAR_ALPHA, edgecolor='white',
                linewidth=0.4, zorder=2)
        if np.isfinite(bar.sd):
            ax.errorbar(bar.mean, position, xerr=bar.sd, fmt='none', ecolor='0.2', elinewidth=0.7, capsize=1.6,
                        zorder=3)
        jitter = position + rng.uniform(-0.17, 0.17, bar.n)
        ax.scatter(bar.values, jitter, s=9, c=[DOT_COLORS[(replicate - 1) % len(DOT_COLORS)]
                                               for replicate in bar.replicates],
                   edgecolors='0.25', linewidths=0.35, zorder=4)
        ax.text(max(bar.right, 0.0) + 0.015 * span, position, bar.value_text, va='center', fontsize=6.5, zorder=5)
    ax.set_yticks(np.arange(len(bars)))
    ax.set_yticklabels([bar.label for bar in bars], fontsize=7)
    for tick, bar in zip(ax.get_yticklabels(), bars):
        if bar.role in ('base', 'reference'):
            tick.set_fontweight('bold')
    ax.set_ylim(len(bars) - 0.5, -0.5)
    ax.set_xlim(*xlim)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.tick_params(axis='x', labelsize=7)
    ax.tick_params(axis='y', length=2, pad=2)
    ax.set_xlabel(f'{metric} (↑)', fontsize=7.5)
    ax.grid(axis='x', linewidth=0.3, alpha=0.6)
    ax.set_axisbelow(True)


# Layout

def scope_title(runs: pd.DataFrame, scope: str, compact: bool = False) -> str:
    """The scope with its cells (the most common count of the runs), noting runs scored on other counts; `compact`:
    on two lines, for narrow blocks."""
    name = SCOPE_TITLES.get(scope, scope)
    counts = (pd.to_numeric(runs.loc[runs['scope'] == scope, 'n_cells'], errors='coerce').dropna()
              if 'n_cells' in runs.columns else pd.Series(dtype=float))
    if counts.empty:
        return name
    cells, differ = int(counts.mode().iloc[0]), counts.nunique() > 1
    if compact:
        return f"{name}\n({cells:,} cells{'; varies' if differ else ''})"
    return f"{name} ({cells:,} cells{', cells differ between runs' if differ else ''})"


def cells_differ(runs: pd.DataFrame, scopes: list) -> bool:
    """Whether the runs of a scope were scored on different numbers of cells."""
    if 'n_cells' not in runs.columns:
        return False
    part = runs[runs['scope'].isin(scopes)]
    return bool((pd.to_numeric(part['n_cells'], errors='coerce').groupby(part['scope']).nunique() > 1).any())


def wrap_title(title: str, width: float) -> tuple[str, int]:
    """The figure title wrapped to the figure width: the protocol in brackets on its own line if the title does not fit
    on one; and its number of lines."""
    characters = max(20, int(0.92 * width * TITLE_CHARACTERS_PER_INCH))
    if len(title) <= characters:
        return title, 1
    head, separator, tail = title.partition(' (')
    parts = [head, '(' + tail] if separator else [title]
    lines = [line for part in parts for line in textwrap.wrap(part, characters)]
    return '\n'.join(lines), len(lines)


def legend_columns(n_handles: int, beside: bool) -> int:
    return (1 if n_handles <= 4 else 2) if beside else 3


def legend_options(n_handles: int, beside: bool) -> dict:
    return dict(ncol=legend_columns(n_handles, beside), frameon=False, fontsize=7, handletextpad=0.3,
                columnspacing=1.2, borderaxespad=0.2)


def caption_layout(text: str, width: float, handles: list) -> tuple[str, float, bool]:
    """The wrapped caption, the height of the caption area (inches; text and legend measured as drawn at the save
    resolution) and whether the legend sits beside the text (wide figures) or under it."""
    beside = width >= 9
    characters = max(40, int(width * (0.64 if beside else 0.96) * CAPTION_CHARACTERS_PER_INCH))
    wrapped = '\n'.join(textwrap.wrap(text, characters))
    dpi = plt.rcParams['savefig.dpi']
    probe = plt.figure(figsize=(width, 4), dpi=dpi)
    text_artist = probe.text(0, 1, wrapped, va='top', fontsize=CAPTION_FONT_SIZE)
    legend = probe.legend(handles=handles, loc='upper right', **legend_options(len(handles), beside)) \
        if handles else None
    probe.canvas.draw()
    renderer = probe.canvas.get_renderer()
    text_height = text_artist.get_window_extent(renderer).height / dpi
    legend_height = legend.get_window_extent(renderer).height / dpi if legend is not None else 0.0
    plt.close(probe)
    height = (max(text_height, legend_height) if beside else text_height + legend_height + 0.04) + 0.1
    return wrapped, height, beside


def figure_with_rows(title: str, heights: list, width: float, caption_height: float):
    """A figure with a title, one subfigure per row (`heights` in inches) with ROW_GAP between them, and a caption
    subfigure; at the save resolution, so that the layout measures text as it is saved."""
    text, n_lines = wrap_title(title, width)
    rows = list(heights) + [caption_height]
    total = 0.1 + 0.2 * n_lines + sum(rows) + ROW_GAP * (len(rows) - 1)
    fig = plt.figure(figsize=(width, total), dpi=plt.rcParams['savefig.dpi'], layout='constrained')
    title_text = fig.suptitle(text, fontsize=12)
    subfigures = np.asarray(fig.subfigures(len(rows), 1, squeeze=False, hspace=ROW_GAP / (sum(rows) / len(rows)),
                                           height_ratios=rows)).ravel()
    return fig, title_text, list(subfigures[:-1]), subfigures[-1]


def draw_caption(subfigure, text: str, beside: bool, handles: list) -> dict:
    """The caption text at the top left; the legend beside it (top right) or under it (placed by finish())."""
    subfigure.set_facecolor('none')
    text_artist = subfigure.text(0.005, 0.98, text, va='top', ha='left', fontsize=CAPTION_FONT_SIZE, color='0.25',
                                 transform=subfigure.transSubfigure)
    legend = None
    if handles:
        legend = subfigure.legend(handles=handles, loc='upper right' if beside else 'upper left',
                                  bbox_to_anchor=(1.0, 1.0) if beside else (0.0, 0.5),
                                  bbox_transform=subfigure.transSubfigure, **legend_options(len(handles), beside))
    return {'subfigure': subfigure, 'text': text_artist, 'legend': legend, 'beside': beside, 'string': text}


def replicate_handles(runs: pd.DataFrame) -> list:
    replicates = sorted({int(replicate) for replicate in runs['replicate'].dropna()}) or [1, 2, 3]
    return [Line2D([0], [0], marker='o', linestyle='', markersize=4,
                   markerfacecolor=DOT_COLORS[(replicate - 1) % len(DOT_COLORS)], markeredgecolor='0.25',
                   markeredgewidth=0.4, label=f'Replicate {replicate} (seed {1000 * replicate})')
            for replicate in replicates]


def draw_row(subfigure, title: str | None, panels: dict, scopes: list, limits: dict, runs: pd.DataFrame,
             bands: dict) -> dict:
    """One row: a block per scope with an NMI and an ARI panel (`panels[(scope, metric)]`: bars), with the row title.
    Returns the row's subfigure, titles, axes (column order) and their blocks for finish()."""
    subfigure.set_facecolor('white')
    title_text = subfigure.suptitle(title, fontsize=10) if title else None
    blocks = np.asarray(subfigure.subfigures(1, len(scopes), squeeze=False, wspace=0.02)).ravel()
    axes, owners, scope_titles = [], [], []
    for block, scope in zip(blocks, scopes):
        block.set_facecolor('none')
        scope_titles.append(block.suptitle(scope_title(runs, scope), fontsize=8.5))
        block_axes = np.asarray(block.subplots(1, len(METRICS), squeeze=False)).ravel()
        for ax, metric in zip(block_axes, METRICS):
            draw_bars(ax, panels[(scope, metric)], limits[(scope, metric)], metric, bands.get((scope, metric)))
            axes.append(ax)
            owners.append(block)
    return {'subfigure': subfigure, 'title': title_text, 'below': scope_titles, 'axes': axes, 'owners': owners,
            'blocks': list(blocks), 'frame': True}


def add_band(container, edge: float, inset: bool) -> float:
    """Grey band from the top of a figure or subfigure down to the display y `edge` (inset inside a row's frame);
    returns its lower edge as a fraction of the container."""
    box = container.bbox
    transform = getattr(container, 'transSubfigure', container.transFigure)
    fraction = min(max((box.y1 - edge) / box.height, 0.0), 1.0)
    pad_x, pad_y = (3.0 / box.width, 3.0 / box.height) if inset else (0.0, 0.0)
    band = Rectangle((pad_x, 1 - fraction), 1 - 2 * pad_x, fraction - pad_y, transform=transform,
                     facecolor=HEADER_COLOR, edgecolor='none', zorder=-10)
    band.set_in_layout(False)
    container.add_artist(band)
    return 1 - fraction


def add_frame(subfigure):
    """A light frame just inside a row (kept whole by the saved bounding box, unlike the subfigure's own edge)."""
    box = subfigure.bbox
    pad_x, pad_y = 1.5 / box.width, 1.5 / box.height
    frame = Rectangle((pad_x, pad_y), 1 - 2 * pad_x, 1 - 2 * pad_y, transform=subfigure.transSubfigure, fill=False,
                      edgecolor=FRAME_COLOR, linewidth=0.8, zorder=-5)
    frame.set_in_layout(False)
    subfigure.add_artist(frame)


def fit_value_labels(columns: list, renderer):
    """Narrow the panels of a column ((axes, scope block) pairs), keeping their left edge, so that every value label
    ends inside its scope block: the labels sit at data x positions and move with the panel's right edge."""
    for column in columns:
        allowed = []
        for ax, owner in column:
            right = owner.bbox.x1 - 3
            low, high = ax.get_xlim()
            for text in ax.texts:
                fraction = (text.get_position()[0] - low) / (high - low)
                if fraction > 0:
                    allowed.append((right - text.get_window_extent(renderer).width - ax.bbox.x0) / fraction)
        width = column[0][0].bbox.width
        if allowed and min(allowed) < width:
            scale = max(min(allowed), 0.5 * width) / width
            for ax, _ in column:
                box = ax.get_position()
                ax.set_position([box.x0, box.y0, box.width * scale, box.height])


def finish(fig, title_text, rows: list, caption: dict, align: bool = True, letters: bool = False,
           center_titles: bool = False):
    """After one layout pass:
    - freeze the layout;
    - give the panels of a column the same x extent (`align`, so that bar lengths compare across rows) and narrow
      them where value labels would leave their scope block;
    - center each scope title over its panels (`center_titles`);
    - draw the grey bands behind the figure and row titles (ending midway to the titles below), the row frames,
      letters and the dotted separators between the scope blocks;
    - put the legend just under the caption text (when it is not beside it)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    try:
        fig.set_layout_engine('none')
    except AttributeError:  # matplotlib < 3.6
        fig.set_constrained_layout(False)
    pairs = [list(zip(row['axes'], row['owners'])) for row in rows]
    if align and len(rows) > 1:
        columns = [list(column) for column in zip(*pairs)]
        for column in columns:
            left = max(ax.get_position().x0 for ax, _ in column)
            right = min(ax.get_position().x1 for ax, _ in column)
            for ax, _ in column:
                box = ax.get_position()
                ax.set_position([left, box.y0, right - left, box.height])
    else:
        columns = [[pair] for row_pairs in pairs for pair in row_pairs]
    fit_value_labels(columns, renderer)
    if center_titles:
        for row in rows:
            per_block = len(row['axes']) // max(len(row['blocks']), 1)
            for number, title in enumerate(row['below']):
                block_axes = row['axes'][number * per_block:(number + 1) * per_block]
                title.set_x((block_axes[0].get_position().x0 + block_axes[-1].get_position().x1) / 2)
    first_top = rows[0]['subfigure'].bbox.y1 if rows else title_text.get_window_extent(renderer).y0
    add_band(fig, (title_text.get_window_extent(renderer).y0 + first_top) / 2, inset=False)
    for number, row in enumerate(rows):
        subfigure, top = row['subfigure'], 1.0
        if row.get('frame'):
            add_frame(subfigure)
        if row['title'] is not None:
            extent = row['title'].get_window_extent(renderer)
            below = [title.get_window_extent(renderer).y1 for title in row['below']]
            top = add_band(subfigure, (extent.y0 + max(below)) / 2 if below else extent.y0 - 0.04 * fig.dpi,
                           inset=True)
            if letters:
                center = ((extent.y0 + extent.y1) / 2 - subfigure.bbox.y0) / subfigure.bbox.height
                subfigure.text(0.008, center, chr(ord('a') + number), fontsize=11, fontweight='bold', va='center',
                               ha='left', transform=subfigure.transSubfigure)
        box = subfigure.bbox
        for left, right in zip(row['blocks'], row['blocks'][1:]):
            x = ((left.bbox.x1 + right.bbox.x0) / 2 - box.x0) / box.width
            separator = Line2D([x, x], [0.04, top - 0.03], transform=subfigure.transSubfigure, color='0.6',
                               linewidth=0.8, linestyle=(0, (2, 2)))
            separator.set_in_layout(False)
            subfigure.add_artist(separator)
    if caption['legend'] is not None and not caption['beside']:
        subfigure = caption['subfigure']
        bottom = caption['text'].get_window_extent(renderer).y0
        fraction = (bottom - subfigure.bbox.y0) / subfigure.bbox.height
        caption['legend'].set_bbox_to_anchor((0.0, fraction - 0.02), transform=subfigure.transSubfigure)
    fig.panel_axes = [row['axes'] for row in rows]
    fig.caption_string = caption['string']
    return fig


# Captions

def complete_runs(runs: pd.DataFrame, columns: list, scopes: list) -> set:
    """Runs with a value of every metric column in every selected scope."""
    complete = None
    for column in columns:
        for scope in scopes:
            part = runs[runs['scope'] == scope]
            if column in part.columns:
                ids = set(part.loc[pd.to_numeric(part[column], errors='coerce').notna(), 'run_id'])
            else:
                ids = set()
            complete = ids if complete is None else complete & ids
    return complete or set()


def coverage_sentence(status: pd.DataFrame, complete: set, shown: list, hint: bool = True) -> str:
    """How many of the runs a figure shows have scores in every panel, and of the campaign; `hint`: what n=k/N of the
    bar labels means."""
    rows = status[status['variant'].isin(shown)]
    done, total = int(rows['run_id'].isin(complete).sum()), len(rows)
    text = f'Runs shown: {done} of {total} have scores in every panel'
    if done < total and hint:
        text += ' (n=k/N: runs with a value, of the N in the manifest)'
    campaign = int(status['run_id'].isin(complete).sum())
    if (done, total) != (campaign, len(status)):
        text += f'; campaign: {campaign} of {len(status)}'
    return text + '.'


def parse_tokens(value) -> list | None:
    """The metatoken list of a runs.tsv special_tokens value (JSON); None if not recorded (empty, NaN or null: scores
    with the legacy file name, written before the record had it)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).strip()
    if not text or text in ('null', 'nan', 'None'):
        return None
    try:
        tokens = json.loads(text)
    except ValueError:
        return None
    return tokens if isinstance(tokens, list) else None


def metatoken_settings(runs: pd.DataFrame) -> tuple[list, list] | None:
    """The variants trained without a batch metatoken or with metatoken padding (special_token_pad_ratio > 0), for
    which padding at inference is in distribution, and the variants without a recorded setting; None without the
    columns. A variant is decided by its first line with a recorded setting."""
    if 'special_tokens' not in runs.columns or 'special_token_pad_ratio' not in runs.columns:
        return None
    in_distribution, unknown = [], []
    for variant, part in runs.groupby('variant', sort=False):
        decided = None
        for tokens_value, ratio_value in zip(part['special_tokens'], part['special_token_pad_ratio']):
            tokens = parse_tokens(tokens_value)
            if tokens is None:
                continue
            ratio = pd.to_numeric(pd.Series([ratio_value]), errors='coerce').iloc[0]
            decided = not tokens or (pd.notna(ratio) and ratio > 0)
            break
        if decided is None:
            unknown.append(variant)
        elif decided:
            in_distribution.append(variant)
    return in_distribution, unknown


def variant_name(variants: pd.DataFrame, variant: str) -> str:
    if variant == BASE_VARIANT:
        return 'the base'
    label = variants.at[variant, 'label'] if variant in variants.index else variant
    return SHORT_LABELS.get(label, label)


def metatoken_sentence(runs: pd.DataFrame, variants: pd.DataFrame, full: bool) -> str:
    text = 'Metatokens are padded at inference for every run (the held-out sections have no batch token)'
    if not full:
        return text + '.'
    settings = metatoken_settings(runs)
    if settings is None:
        return text + ': out of distribution for runs trained with the batch token and no padding.'
    in_distribution, unknown = settings
    text += ': out of distribution for the runs trained with the batch token and no padding'
    if in_distribution:
        text += f" (all but {', '.join(variant_name(variants, variant) for variant in in_distribution)})"
    text += ('. The metatoken panels compare the models as used on new sections, not the benefit of the token when it '
             'is available.')
    if unknown:
        text += (f" Setting not recorded for {', '.join(variant_name(variants, variant) for variant in unknown)} "
                 '(scored with the legacy file name).')
    return text


def protocol_sentence(runs: pd.DataFrame, protocol: str, shown: list, scopes: list, bars: bool = True) -> str:
    """The k-means k per scope; for the k-grid, the runs averaging fewer k (`bars`: in a figure of bars) and those
    without a value."""
    part = runs[runs['variant'].isin(shown) & runs['scope'].isin(scopes)]
    if protocol == 'kmeans':
        labels = []
        for scope in scopes:
            counts = (pd.to_numeric(part.loc[part['scope'] == scope, 'n_labels'], errors='coerce').dropna()
                      if 'n_labels' in part.columns else pd.Series(dtype=float))
            if not counts.empty:
                labels.append(f'{SCOPE_TITLES.get(scope, scope).lower()} {int(counts.mode().iloc[0])}')
        return f" k-means k (niche labels): {', '.join(labels)}." if labels else ''
    text = ''
    if bars and (short_kgrid_mask(part, 'NMI_kgrid').any() or short_kgrid_mask(part, 'ARI_kgrid').any()):
        text += (f' {KGRID_MARK} the k-grid mean of some runs is over fewer than the {k_grid_size(runs)} k (runs.tsv '
                 'kgrid_matched). Bars average the k each run matched, and the scores depend on k (on average they '
                 'rise with it), so bars over other k are not comparable: the paired-differences figure compares each '
                 "run with its reference's run of the same seed over the k both matched (a run that shares no matched "
                 'k with it is left out).')
    if 'kgrid_n_matched' in part.columns:
        none = part.loc[pd.to_numeric(part['kgrid_n_matched'], errors='coerce') == 0, 'run_id'].nunique()
        if none:
            text += f' {none} runs matched no k of the grid and count as not evaluated.'
    return text


BARS_TEXT = ('Bars: mean over the runs of a variant; error bars: SD (ddof 1, none for one run); dots: runs by '
             'replicate; values: means.')
BASE_REFERENCE_TEXT = 'Bold: the base, labelled with its setting; dashed line: the base mean.'
MINI_TEXT = (MINI_MARK + ' trained on the mini-corpus (index cells with their 10 nearest neighbours, re-tokenized) and '
             'evaluated on the sections tokenized the same way; the other runs read the tokenized corpus.')
BAND_TEXT = ('Grey band (panels with one-run arms): base mean \u00b1 the seed SD pooled over the variants with two or '
             'more runs.')
ARCHITECTURE_TEXT = 'Base (768/3/1): 768 dimensions, 3 encoder layers, 1 predictor layer.'
NORMALIZATION_TEXT = ('Bold: Shifted Log, the base tokenization trained on the mini-corpus, the reference of the arms; '
                      'dashed line: its mean. All normalization arms are trained on the mini-corpus (index cells with '
                      'their 10 nearest neighbours, re-tokenized) and evaluated on the sections tokenized the same '
                      'way. Grey bar: the base, read from the corpus.')
CELLS_TEXT = 'Cells differ between the runs of a scope: see the warning of summarize_xhs1022_ablation.py.'


def raw_value_labels(variants: pd.DataFrame) -> str:
    return ' and '.join(variant_name(variants, variant) + MINI_MARK for variant in CN_VALUE_VARIANTS
                        if variant in variants.index)


def tokenizer_text(variants: pd.DataFrame) -> str:
    """The tokenizer panels' reference and value transforms, for the variants the campaign has."""
    parts = []
    if MINI_BASE_VARIANT in variants.index:
        parts.append(f'Tokenizer panels: CG (Cmb.){MINI_MARK} is the base tokenization trained on the mini-corpus (the '
                     f'Shifted Log runs), the reference of the CN{MINI_MARK} arms (dotted line: its mean).')
    raw = raw_value_labels(variants)
    if raw:
        parts.append(f"{raw} read raw count values (the plan's cell_neigh tokenization has no normalization); the base, "
                     'the other cell-graph bars and Shifted Log read shifted-log values, the rank arms none. So their '
                     'contrasts include the value transform.')
    return ' '.join(parts)


def differences_text(variants: pd.DataFrame, groups: list, protocol: str = 'kmeans') -> str:
    """The differences figure's references, for the variants and groups it shows, and its marks (for the k-grid, a
    pair counts in n=k/N only if its runs share a matched k)."""
    text = 'Differences paired by replicate (same seed): corpus rows minus the base'
    mini = [variant for variant in variants.index
            if variants.at[variant, 'source'] == MINI_SOURCE and variant != MINI_BASE_VARIANT]
    if mini and MINI_BASE_VARIANT in variants.index:
        text += f'; {MINI_MARK} rows minus Shifted Log{MINI_MARK}, the base tokenization trained on the mini-corpus'
        raw = raw_value_labels(variants)
        if raw:
            text += f' ({raw} also differ from it in their raw count values)'
    text += '.'
    if any(title == MINI_CHECK_TITLE for title, _ in groups):
        text += (f' {MINI_CHECK_TITLE}: Shifted Log{MINI_MARK} minus the base, the same index cells and tokens up to '
                 'distance ties, in another data order: expected within seed noise; a clear difference calls for care '
                 f'with every {MINI_MARK} comparison.')
    counted = ('pairs with both runs scored and a matched k in common' if protocol == 'kgrid'
               else 'pairs with both runs scored')
    return text + (' Diamonds: mean over the pairs; error bars: SD (ddof 1); dots: pairs by replicate; grey band: '
                   '\u00b1 the SD of the paired differences pooled over the variants with two or more pairs; n=k/N: '
                   f"{counted}, of the N planned, in the row's panel with the fewest; n/a: no pair. The summary's "
                   'variants.tsv pairs every variant with the base.')


def caption(protocol: str, runs: pd.DataFrame, variants: pd.DataFrame, status: pd.DataFrame, complete: set,
            shown: list, scopes: list, parts: list, hint: bool = True, bars: bool = True) -> str:
    """A figure's caption: the data and protocol, `parts`, the per-file, k-grid and cell notes of the variants it
    shows, and its coverage (`hint`: with what n=k/N of the bar labels means; `bars`: a figure of bars)."""
    text = [f'xhs1022: 36 held-out labelled skin sections (niche_type labels); {PROTOCOLS[protocol][0]}.'] + parts
    if any(has_per_file_statistics(runs, variant) for variant in shown):
        text.append(f'{PER_FILE_MARK} per-file statistics from mini-corpus files in training, from the full sections '
                    'in the evaluation.')
    text.append(protocol_sentence(runs, protocol, shown, scopes, bars).strip())
    if cells_differ(runs[runs['variant'].isin(shown)], scopes):
        text.append(CELLS_TEXT)
    text.append(coverage_sentence(status, complete, shown, hint))
    return ' '.join(part for part in text if part)


# Figures

def ablation_figure(runs: pd.DataFrame, variants: pd.DataFrame, status: pd.DataFrame, complete: set, protocol: str,
                    scopes: list, categories: list, limits: dict, title: str):
    """Rows of category panels (Supp. Fig. 3 layout); one category: no row title (the figure title names it)."""
    columns = PROTOCOLS[protocol][1]
    panels = {category: {(scope, metric): category_bars(runs, variants, category, scope, columns[metric])
                         for scope in scopes for metric in METRICS} for category in categories}
    bands = {category: {(scope, metric): one_run_band(runs, panels[category][(scope, metric)], scope,
                                                      columns[metric])
                        for scope in scopes for metric in METRICS} for category in categories}
    row_titles = len(categories) > 1
    heights = [ROW_EXTRA - (0 if row_titles else ROW_TITLE)
               + BAR_HEIGHT * max(2, len(panels[category][(scopes[0], METRICS[0])])) for category in categories]
    width = SCOPE_WIDTH * len(scopes)
    shown = list(dict.fromkeys(variant for category in categories
                               for variant in category_variants(variants, category)))
    parts = [BARS_TEXT, BASE_REFERENCE_TEXT]
    if 'tokenizer' in categories:
        parts.append(tokenizer_text(variants))
    if any(variants.at[variant, 'source'] == MINI_SOURCE for variant in shown):
        parts.append(MINI_TEXT)
    if any(band is not None for category in categories for band in bands[category].values()):
        parts.append(BAND_TEXT)
    if 'architecture' in categories:
        parts.append(ARCHITECTURE_TEXT)
    parts.append(metatoken_sentence(runs, variants, full='metatoken' in categories))
    handles = replicate_handles(runs)
    text, caption_height, beside = caption_layout(
        caption(protocol, runs, variants, status, complete, shown, scopes, parts), width, handles)
    fig, title_text, rows, caption_subfigure = figure_with_rows(title, heights, width, caption_height)
    drawn = [draw_row(subfigure, CATEGORY_TITLES.get(category, category) if row_titles else None, panels[category],
                      scopes, limits, runs, bands[category]) for subfigure, category in zip(rows, categories)]
    return finish(fig, title_text, drawn, draw_caption(caption_subfigure, text, beside, handles), align=True,
                  letters=row_titles)


def normalization_figure(runs: pd.DataFrame, variants: pd.DataFrame, status: pd.DataFrame, complete: set,
                         protocol: str, scopes: list, title: str):
    """The normalization arms by group (Supp. Fig. 5 layout)."""
    columns = PROTOCOLS[protocol][1]
    panels = {(scope, metric): normalization_bars(runs, variants, scope, columns[metric])
              for scope in scopes for metric in METRICS}
    limits = {key: shared_limits([bars]) for key, bars in panels.items()}
    height = ROW_EXTRA - ROW_TITLE + BAR_HEIGHT * max(2, len(panels[(scopes[0], METRICS[0])]))
    width = SCOPE_WIDTH * len(scopes)
    handles = [Patch(facecolor=color, alpha=BAR_ALPHA, label=name) for name, color in NORMALIZATION_GROUPS.values()]
    handles.append(Patch(facecolor=CORPUS_BASE_COLOR, alpha=BAR_ALPHA, label='Base (corpus rows)'))
    handles += replicate_handles(runs)
    parts = [BARS_TEXT, NORMALIZATION_TEXT, metatoken_sentence(runs, variants, full=False)]
    text, caption_height, beside = caption_layout(
        caption(protocol, runs, variants, status, complete, normalization_variants(variants), scopes, parts), width,
        handles)
    fig, title_text, rows, caption_subfigure = figure_with_rows(title, [height], width, caption_height)
    drawn = [draw_row(rows[0], None, panels, scopes, limits, runs, {})]
    return finish(fig, title_text, drawn, draw_caption(caption_subfigure, text, beside, handles), align=False)


def reference_of(variant: str, source: str, variants: pd.DataFrame) -> str | None:
    """The reference of a variant's seed-paired difference: the base for corpus rows and for shifted_log, shifted_log
    (the base's tokenization on the mini-corpus) for the other mini-corpus rows; None if the manifest lacks it."""
    if source == MINI_SOURCE and variant != MINI_BASE_VARIANT:
        reference = MINI_BASE_VARIANT
    else:
        reference = BASE_VARIANT
    return reference if reference in variants.index and reference != variant else None


def difference_groups(variants: pd.DataFrame) -> list:
    """(title, variants) of the differences figure: the mini-corpus check first, then the categories."""
    groups = []
    if MINI_BASE_VARIANT in variants.index and BASE_VARIANT in variants.index:
        groups.append((MINI_CHECK_TITLE, [MINI_BASE_VARIANT]))
    for category in DIFFERENCE_CATEGORIES:
        members = [variant for variant in variants.index[variants['category'] == category]
                   if variant not in (BASE_VARIANT, MINI_BASE_VARIANT)]
        if members:
            groups.append((CATEGORY_TITLES.get(category, category), members))
    return groups


def run_lines(runs: pd.DataFrame, variant: str, scope: str) -> dict:
    """replicate -> the runs.tsv line of the variant's run in `scope`."""
    part = runs[(runs['variant'] == variant) & (runs['scope'] == scope)]
    return {int(replicate): line for replicate, (_, line) in zip(part['replicate'], part.iterrows())}


def kgrid_pairs(runs: pd.DataFrame, variant: str, reference: str | None, scope: str, metric: str) -> tuple:
    """The k-grid differences of a variant's runs to its reference's runs of the same replicate, each over the k both
    runs matched (xhs1022_kgrid.py): {replicate: difference}, {replicate: shared k} and the replicates whose two runs
    matched k but none in common (left out)."""
    lines = run_lines(runs, variant, scope)
    reference_lines = run_lines(runs, reference, scope) if reference else {}
    differences, shared, unshared = {}, {}, []
    for replicate in sorted(set(lines) & set(reference_lines)):
        difference, ks = shared_k_difference(lines[replicate], reference_lines[replicate], metric)
        if ks:
            differences[replicate], shared[replicate] = difference, ks
        elif matched_k(lines[replicate]) and matched_k(reference_lines[replicate]):
            unshared.append(replicate)
    return differences, shared, unshared


def paired_differences(runs: pd.DataFrame, variants: pd.DataFrame, protocol: str, scopes: list) -> pd.DataFrame:
    """Per variant (but the base), scope and metric: the differences to its reference paired by replicate; for the
    k-grid, each over the k both runs matched."""
    columns = PROTOCOLS[protocol][1]
    records = []
    for _, members in difference_groups(variants):
        for variant in members:
            source = variants.at[variant, 'source']
            reference = reference_of(variant, source, variants)
            per_file = has_per_file_statistics(runs, variant) or bool(reference and
                                                                      has_per_file_statistics(runs, reference))
            for scope in scopes:
                for metric in METRICS:
                    column = columns[metric]
                    shared, unshared = {}, []
                    if protocol == 'kgrid':
                        by_replicate, shared, unshared = kgrid_pairs(runs, variant, reference, scope, metric)
                    else:
                        values = values_by_replicate(runs, variant, scope, column)
                        reference_values = values_by_replicate(runs, reference, scope, column) if reference else {}
                        by_replicate = {replicate: values[replicate] - reference_values[replicate]
                                        for replicate in set(values) & set(reference_values)}
                    pairs = sorted(by_replicate)
                    differences = np.array([by_replicate[replicate] for replicate in pairs], dtype=float)
                    records.append({
                        'category': variants.at[variant, 'category'], 'variant': variant,
                        'label': variants.at[variant, 'label'], 'source': source, 'reference': reference or '',
                        'scope': scope, 'metric': metric, 'column': column, 'n_pairs': len(pairs),
                        'n_planned_pairs': min(int(variants.at[variant, 'n_planned']),
                                               int(variants.at[reference, 'n_planned']) if reference else 0),
                        'mean_difference': float(differences.mean()) if len(pairs) else math.nan,
                        'sd_difference': float(differences.std(ddof=1)) if len(pairs) > 1 else math.nan,
                        'replicates': ','.join(str(replicate) for replicate in pairs),
                        'differences': ','.join(f'{value:.6g}' for value in differences),
                        'per_file_statistics': per_file,
                        'shared_k': ';'.join(format_k(shared[replicate]) for replicate in pairs if replicate in shared),
                        'n_shared_k_min': min((len(ks) for ks in shared.values()), default=math.nan),
                        'no_shared_k': ','.join(str(replicate) for replicate in unshared)})
    table = pd.DataFrame(records, columns=['category', 'variant', 'label', 'source', 'reference', 'scope', 'metric',
                                           'column', 'n_pairs', 'n_planned_pairs', 'mean_difference', 'sd_difference',
                                           'replicates', 'differences', 'per_file_statistics', 'shared_k',
                                           'n_shared_k_min', 'no_shared_k'])
    table['n_shared_k_min'] = pd.to_numeric(table['n_shared_k_min'], errors='coerce').astype('Int64')
    return table


def difference_label(variant: str, table: pd.DataFrame) -> str:
    """A variant's row label: short label, marks, 'vs. base' for shifted_log, and n=k/N if a panel has fewer pairs
    (k: the fewest over the panels) than planned (N: the fewer runs of the variant and its reference)."""
    rows = table[table['variant'] == variant]
    record = rows.iloc[0]
    label = SHORT_LABELS.get(record['label'], record['label'])
    if record['source'] == MINI_SOURCE:
        label += MINI_MARK
    if rows['per_file_statistics'].any():
        label += PER_FILE_MARK
    if variant == MINI_BASE_VARIANT:
        label += ' vs. base'
    fewest, planned = int(rows['n_pairs'].min()), int(record['n_planned_pairs'])
    return label + (f' (n={fewest}/{planned})' if fewest < planned else '')


def shared_k_counts(table: pd.DataFrame, scope: str, n_grid: int) -> tuple:
    """The k-grid pairs of a scope's NMI panels (NMI and ARI share the k): (compared over all k of the grid,
    compared, compared over a single k, left out for want of a shared k). `table`: the in-memory table of
    paired_differences() (text columns), not one read back from its TSV."""
    part = table[(table['metric'] == METRICS[0]) & (table['scope'] == scope)]
    sizes = [len(parse_list(ks, int)) for text in part['shared_k'].fillna('') for ks in str(text).split(';')
             if ks.strip()]
    unshared = sum(len(parse_list(text, int)) for text in part['no_shared_k'].fillna(''))
    return sum(size == n_grid for size in sizes), len(sizes), sum(size == 1 for size in sizes), unshared


def join_and(items: list) -> str:
    return items[0] if len(items) == 1 else ', '.join(items[:-1]) + ' and ' + items[-1]


def shared_k_sentence(table: pd.DataFrame, scopes: list, n_grid: int) -> str:
    """The k-grid pairs of the differences figure: over how many k they compare, and those left out for want of a
    shared k; per scope panel if the figure has several (the runs match k per scope), each pair once (in its NMI
    panel: NMI and ARI share the k)."""
    counts = [(scope,) + shared_k_counts(table, scope, n_grid) for scope in scopes]
    counts = [count for count in counts if count[2] or count[4]]
    if not counts:
        return ''
    text = 'Leiden k-grid: each pair is compared over the k both runs matched (paired_differences_kgrid.tsv shared_k)'
    if len(scopes) == 1:
        _, full, compared, single, unshared = counts[0]
        if compared:
            text += f': {full} of {compared} pairs over all {n_grid} k'
            if single:
                text += f', {single} over a single k'
        if unshared:
            text += f"; {unshared} {'pair' if unshared == 1 else 'pairs'} without a shared k left out"
        return text + '.'
    names = [SCOPE_TITLES.get(count[0], count[0]).lower() for count in counts]
    text += f'. Pairs over all {n_grid} k: ' + ', '.join(
        f'{name} {full} of {compared}' for name, (_, full, compared, _, _) in zip(names, counts))
    if any(count[3] for count in counts):
        text += '; over a single k: ' + join_and([f'{name} {count[3]}' for name, count in zip(names, counts)])
    if any(count[4] for count in counts):
        text += '; left out for want of a shared k: ' + join_and([f'{name} {count[4]}'
                                                                   for name, count in zip(names, counts)])
    return text + '.'


def pooled_difference_sd(table: pd.DataFrame, scope: str, metric: str) -> float:
    """The SD of the paired differences in a panel, pooled over the variants with two or more pairs."""
    part = table[(table['scope'] == scope) & (table['metric'] == metric) & (table['n_pairs'] > 1)]
    dof = int((part['n_pairs'] - 1).sum())
    if not dof:
        return math.nan
    return math.sqrt(float(((part['n_pairs'] - 1) * part['sd_difference'] ** 2).sum()) / dof)


def parse_list(text, cast) -> list:
    return [cast(value) for value in str(text).split(',') if str(value).strip() and str(value) != 'nan']


def differences_figure(table: pd.DataFrame, variants: pd.DataFrame, runs: pd.DataFrame, status: pd.DataFrame,
                       complete: set, protocol: str, scopes: list, title: str):
    """Seed-paired differences to the reference, one row per variant, grouped (mini-corpus check, categories); the
    x axes of a metric are symmetric about zero and shared by the scopes."""
    rows, labels, headers = [], [], []
    groups = difference_groups(variants)
    for group_title, members in groups:
        headers.append(len(labels))
        labels.append(group_title)
        rows.append(None)
        for variant in members:
            labels.append(difference_label(variant, table))
            rows.append(variant)
    bands = {(scope, metric): pooled_difference_sd(table, scope, metric) for scope in scopes for metric in METRICS}
    limits = {}
    for metric in METRICS:
        part = table[(table['metric'] == metric) & (table['n_pairs'] > 0) & table['scope'].isin(scopes)]
        extent = [abs(value) for text in part['differences'] for value in parse_list(text, float)]
        extent += list((part['mean_difference'].abs() + part['sd_difference'].fillna(0)).dropna())
        extent += [band for (scope, name), band in bands.items() if name == metric and np.isfinite(band)]
        limits[metric] = 1.12 * max(extent) if extent and max(extent) > 0 else 0.01
    height = 0.75 + 0.165 * len(rows)
    width = 2.0 + 2.6 * len(scopes)
    handles = replicate_handles(runs)
    shown = list(variants.index)
    parts = [differences_text(variants, groups, protocol)]
    if protocol == 'kgrid':
        parts.append(shared_k_sentence(table, scopes, k_grid_size(runs)))
    if any(variants.at[variant, 'source'] == MINI_SOURCE for variant in shown):
        parts.append(MINI_TEXT)
    parts.append(metatoken_sentence(runs, variants, full=False))
    text, caption_height, beside = caption_layout(
        caption(protocol, runs, variants, status, complete, shown, scopes, parts, hint=False, bars=False), width,
        handles)
    fig, title_text, subfigures, caption_subfigure = figure_with_rows(title, [height], width, caption_height)
    panel = subfigures[0]
    panel.set_facecolor('white')
    blocks = np.asarray(panel.subfigures(1, len(scopes), squeeze=False, wspace=0.02,
                                         width_ratios=[1.6] + [1.0] * (len(scopes) - 1))).ravel()
    y = np.arange(len(rows))
    axes, owners, scope_titles = [], [], []
    for position, (block, scope) in enumerate(zip(blocks, scopes)):
        block.set_facecolor('none')
        scope_titles.append(block.suptitle(scope_title(runs, scope, compact=True), fontsize=8.5))
        block_axes = np.asarray(block.subplots(1, len(METRICS), squeeze=False, sharey=True)).ravel()
        for column, (ax, metric) in enumerate(zip(block_axes, METRICS)):
            axes.append(ax)
            owners.append(block)
            data = table[(table['scope'] == scope) & (table['metric'] == metric)].set_index('variant')
            for number, (start, end) in enumerate(zip(headers, headers[1:] + [len(rows)])):
                if number % 2 == 0:
                    ax.axhspan(start - 0.5, end - 0.5, color='0.96', linewidth=0, zorder=0)
            band = bands[(scope, metric)]
            if np.isfinite(band):
                ax.axvspan(-band, band, color=BAND_COLOR, linewidth=0, zorder=0.5)
            ax.axvline(0, color='0.3', linewidth=0.7, zorder=1)
            for row, variant in zip(y, rows):
                if variant is None:
                    continue
                if variant not in data.index or not data.at[variant, 'n_pairs']:
                    ax.text(0, row, 'n/a', ha='center', va='center', fontsize=5.5, color='0.45', zorder=3)
                    continue
                differences = parse_list(data.at[variant, 'differences'], float)
                replicates = parse_list(data.at[variant, 'replicates'], int)
                # Dots above the row's centre line, so that the mean diamond does not hide one
                ax.scatter(differences, row - 0.3 + np.linspace(0, 0.16, len(differences)), s=8,
                           c=[DOT_COLORS[(replicate - 1) % len(DOT_COLORS)] for replicate in replicates],
                           edgecolors='0.25', linewidths=0.3, zorder=3)
                mean, sd = data.at[variant, 'mean_difference'], data.at[variant, 'sd_difference']
                ax.errorbar(mean, row + 0.08, xerr=sd if np.isfinite(sd) else None, fmt='D', markersize=2.8,
                            color='0.1', elinewidth=0.8, capsize=1.5, zorder=4)
            ax.set_ylim(len(rows) - 0.5, -0.5)
            ax.set_yticks(y)
            if position == 0 and column == 0:
                ax.set_yticklabels(labels, fontsize=6.8)
                for index in headers:
                    ax.get_yticklabels()[index].set_fontweight('bold')
            else:
                ax.tick_params(axis='y', labelleft=False)
            ax.set_xlim(-limits[metric], limits[metric])
            ax.tick_params(axis='y', length=0)
            ax.tick_params(axis='x', labelsize=6.5)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
            ax.set_xlabel(f'Δ {metric}', fontsize=7.5)
            ax.grid(axis='x', linewidth=0.3, alpha=0.6)
            ax.set_axisbelow(True)
    drawn = [{'subfigure': panel, 'title': None, 'below': scope_titles, 'axes': axes, 'owners': owners,
              'blocks': list(blocks)}]
    return finish(fig, title_text, drawn, draw_caption(caption_subfigure, text, beside, handles), align=False,
                  center_titles=True)


# Coverage

def missing_rows(runs: pd.DataFrame, status: pd.DataFrame, columns: list, scopes: list, complete: set) -> pd.DataFrame:
    """The manifest rows without a value of every protocol column in every selected scope, with the reason."""
    missing = status[~status['run_id'].isin(complete)].copy()
    reasons = []
    for record in missing.to_dict('records'):
        part = runs[runs['run_id'] == record['run_id']]
        gaps = []
        if not part.empty and record['state'] != LEGACY_STATE:
            for column in columns:
                for scope in scopes:
                    line = part[part['scope'] == scope]
                    if line.empty:
                        gaps.append(f'no {scope} scores')
                    elif column not in line.columns or pd.to_numeric(line[column], errors='coerce').isna().all():
                        matched = (pd.to_numeric(line['kgrid_n_matched'], errors='coerce').iloc[0]
                                   if 'kgrid_n_matched' in line.columns else math.nan)
                        gaps.append('no k of the Leiden grid matched' if column.endswith('_kgrid') and matched == 0
                                    else f'no {column}')
        reasons.append(record['state'] + (f": {'; '.join(dict.fromkeys(gaps))}" if gaps else ''))
    missing['reason'] = reasons
    return missing


def report_coverage(protocol: str, status: pd.DataFrame, missing: pd.DataFrame, scopes: list,
                    artifact_folder_path: Path, clustering: str = 'kmeans'):
    """The rows without a score of the protocol, by reason, and the dry-run lines that show their live state: the
    training driver's for rows whose training is not finished, the evaluation driver's for the others."""
    title = PROTOCOLS[protocol][0]
    if missing.empty:
        print(f'{title}: all {len(status)} runs of the manifest have scores in {", ".join(scopes)}.')
        return
    print(f'{title}: {len(status) - len(missing)} of {len(status)} runs have scores in {", ".join(scopes)}; '
          f'without:')
    for reason, part in missing.groupby('reason', sort=False):
        print(f"  {reason}: {len(part)} (rows {', '.join(str(index) for index in part['index'])})")
    training = missing[missing['state'].isin(TRAINING_STATES)]
    if not training.empty:
        print('  Their training state (GPU head node, ablation_pipeline export of review/minicorpus): DRY_RUN=1 bash '
              f"submit_corpus_ablation_array.sh {TRAINING_ENV} {','.join(str(index) for index in training['index'])}")
    scoring = missing[~missing['state'].isin(TRAINING_STATES)]
    if not scoring.empty:
        method = f' --clustering {clustering}' if clustering and clustering != 'kmeans' else ''
        print(f'  Their scoring state (GPU head node): python submit_xhs1022_ablation_eval.py --artifact_folder_path '
              f"{artifact_folder_path}{method} --select {','.join(str(index) for index in scoring['index'])} "
              '--dry_run')


def save(fig, folder: Path, name: str, formats: list) -> list:
    """Saved with the whole figure, grown (with a small margin) only where something reaches past it."""
    fig.canvas.draw()
    full = fig.bbox_inches
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    inside = (tight.x0 >= full.x0 - 1e-3 and tight.y0 >= full.y0 - 1e-3 and tight.x1 <= full.x1 + 1e-3
              and tight.y1 <= full.y1 + 1e-3)
    box = full if inside else Bbox.union([full, tight]).padded(0.02)
    paths = []
    for extension in formats:
        path = folder / f'{name}.{extension}'
        fig.savefig(path, bbox_inches=box)
        paths.append(path)
    plt.close(fig)
    return paths


def main(args):
    configure_font(args.font)
    artifact_folder_path = Path(args.artifact_folder_path)
    eval_folder_path = Path(args.eval_folder_path or artifact_folder_path / 'eval_xhs1022')
    figures_folder_path = Path(args.figures_folder_path or eval_folder_path / 'figures')
    protocols = [protocol.strip() for protocol in args.protocols.split(',') if protocol.strip()]
    scopes = [scope.strip() for scope in args.scopes.split(',') if scope.strip()]
    formats = [extension.strip().lstrip('.') for extension in args.formats.split(',') if extension.strip()]
    unknown = ([protocol for protocol in protocols if protocol not in PROTOCOLS]
               + [scope for scope in scopes if scope not in SCOPES])
    if unknown or not protocols or not scopes or not formats:
        raise ValueError(f'Unknown or missing protocols / scopes / formats: {unknown or "none given"} (protocols '
                         f'{list(PROTOCOLS)}, scopes {list(SCOPES)}).')
    runs, status = read_tables(eval_folder_path)
    if runs.empty:
        raise ValueError(f"{eval_folder_path / 'runs.tsv'} has no evaluated run yet.")
    problems = [problem for problem in (protocol_problem(runs, protocol) for protocol in protocols) if problem]
    if problems:
        raise ValueError(' '.join(problems))
    written_at = datetime.fromtimestamp((eval_folder_path / 'status.tsv').stat().st_mtime)
    print(f"status.tsv of {written_at:%Y-%m-%d %H:%M} (summarize_xhs1022_ablation.py: rerun it for the current state)")
    variants = variant_table(status)
    campaign = args.campaign_name or artifact_folder_path.name
    categories = [category for category in CATEGORY_PANELS if (variants['category'] == category).any()]
    figures_folder_path.mkdir(parents=True, exist_ok=True)
    written = []
    methods = runs['clustering'].dropna().astype(str) if 'clustering' in runs.columns else pd.Series(dtype=str)
    clustering = methods.mode().iloc[0] if not methods.empty else 'kmeans'
    for protocol in protocols:
        title, columns = PROTOCOLS[protocol]
        complete = complete_runs(runs, list(columns.values()), scopes)
        missing = missing_rows(runs, status, list(columns.values()), scopes, complete)
        report_coverage(protocol, status, missing, scopes, artifact_folder_path, clustering)
        missing_path = figures_folder_path / f'missing_{protocol}.tsv'
        missing[[column for column in ('index', 'run_id', 'variant', 'category', 'replicate', 'source', 'state',
                                       'reason') if column in missing.columns]].to_csv(missing_path, sep='\t',
                                                                                       index=False)
        written.append(missing_path)
        limits = {}
        for scope in scopes:
            for metric in METRICS:
                bar_lists = [category_bars(runs, variants, category, scope, columns[metric])
                             for category in categories]
                limits[(scope, metric)] = shared_limits(bar_lists, [one_run_band(runs, bars, scope, columns[metric])
                                                                    for bars in bar_lists])
        if categories:
            written += save(ablation_figure(runs, variants, status, complete, protocol, scopes, categories, limits,
                                            f'{campaign} - Ablations on xhs1022 ({title})'),
                            figures_folder_path, f'xhs1022_ablations_{protocol}', formats)
            for category in categories:
                written += save(ablation_figure(runs, variants, status, complete, protocol, scopes, [category],
                                                limits, f'{campaign} - {CATEGORY_TITLES[category]} on xhs1022 '
                                                        f'({title})'),
                                figures_folder_path, f'xhs1022_{category}_{protocol}', formats)
        if variants['category'].isin(list(NORMALIZATION_GROUPS)).any():
            written += save(normalization_figure(runs, variants, status, complete, protocol, scopes,
                                                 f'{campaign} - Normalization on xhs1022 ({title})'),
                            figures_folder_path, f'xhs1022_normalization_{protocol}', formats)
        table = paired_differences(runs, variants, protocol, scopes)
        table_path = figures_folder_path / f'paired_differences_{protocol}.tsv'
        table.to_csv(table_path, sep='\t', index=False)
        written.append(table_path)
        if not table.empty:
            written += save(differences_figure(table, variants, runs, status, complete, protocol, scopes,
                                               f'{campaign} - Differences to the Reference, Paired by Seed, on '
                                               f'xhs1022 ({title})'),
                            figures_folder_path, f'xhs1022_paired_differences_{protocol}', formats)
    print(f'Wrote {len(written)} files to {figures_folder_path}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Plot the ablation runs' scores on xhs1022 (summarize first).")
    parser.add_argument('--artifact_folder_path', type=str,
                        default='/nfs/team361/sb75/terra-reproducibility/artifacts/corpus0p1_ablation',
                        help='Artifact folder of the campaign.')
    parser.add_argument('--eval_folder_path', type=str, default='',
                        help='Folder of runs.tsv and status.tsv (default: <artifact folder>/eval_xhs1022).')
    parser.add_argument('--figures_folder_path', type=str, default='',
                        help='Output folder (default: <eval folder>/figures).')
    parser.add_argument('--protocols', type=str, default='kmeans,kgrid',
                        help='Clustering protocols: kmeans (k = number of niche labels), kgrid (Leiden k-grid mean).')
    parser.add_argument('--scopes', type=str, default='psoriasis,eczema,all',
                        help='Scopes, in the order of the panels: psoriasis, eczema, all.')
    parser.add_argument('--formats', type=str, default='pdf,png', help='File formats, e.g. pdf,png,svg.')
    parser.add_argument('--campaign_name', type=str, default='',
                        help='Name in the figure titles (default: the artifact folder name).')
    parser.add_argument('--font', type=str, default='auto',
                        help='Font (default: Arial or Helvetica if installed, else DejaVu Sans).')
    cli = parser.parse_args()
    try:
        main(cli)
    except (ValueError, FileNotFoundError) as error:
        sys.exit(f'ERROR: {error}')
