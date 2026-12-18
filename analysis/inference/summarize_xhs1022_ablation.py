"""
Scores of a corpus ablation campaign's runs on the ablation evaluation set xhs1022 (test_model_checkpoint.py
--include_xhs1022: the 36 held-out sections of xhs1022-55b_1p with niche labels, eval_utils.XHS1022_GROUPS). Reads
<run folder>/<epoch tag>_xhs1022-55b_1p_niche_scores_<clustering>.json (or the older name without the method, if its
record has this method) for every row of the campaign's manifest.tsv, and writes into --output_folder_path (default
<artifact folder>/eval_xhs1022):
- runs.tsv: one line per evaluated run and scope (all, psoriasis, eczema): index, run_id, category, variant, label,
  replicate, source, scope, n_cells, n_labels, cluster_key, NMI, ARI (k-means with as many clusters as niche labels),
  NMI_kgrid, ARI_kgrid (the benchmarks' Leiden protocol: the mean, over the k of the grid 3, 5, 10, 15, 20 that the
  scan matched, of the scores at the lowest resolution giving exactly k clusters; a k that no resolution step gives
  is skipped; kgrid_n_matched the number of matched k, k_grid the grid, kgrid_matched the matched k),
  NMI_k<k>, ARI_k<k> per k, the clustering and the run's metatoken setting (infer() pads metatokens, which is out of
  the training distribution for runs trained with special_token_pad_ratio 0, e.g. the base), the tokenized dataset the
  cells were read from (the corpus for corpus rows; for mini-corpus rows the sections tokenized with the run's
  tokenization, submit_xhs1022_ablation_eval.py) and per_file_statistics: a mini-corpus run whose normalization takes
  per-file statistics (a *_norm_method of its params.yaml is seurat_v3 or analytic_pearson_residuals) and whose
  training dataset was tokenized with the statistics of its mini-corpus files (the ablation_provenance.json of the
  params.yaml's data.tokenized_data_folder_path has no file_statistics entry, or the dataset has no provenance file):
  its statistics came from a mini-corpus file (about 1 % of a section) in training but from the full section in the
  evaluation (printed as a note). Not flagged: corpus runs, and mini-corpus runs whose training dataset was tokenized
  with the statistics of the full source files (file_statistics), which take full-section statistics in both;
- variants.tsv: per variant and scope, the number of runs, and for each metric (NMI, ARI, NMI_kgrid, ARI_kgrid) the
  number of runs with a value, the mean and sd (n - 1), the difference to the base unpaired (diff_to_base; NMI, ARI:
  of the means) and paired by replicate (the campaign gives replicate r of every variant the seed 1000 r): mean and
  sd of variant minus base over the replicates both have (k-grid: whose two runs share a matched k, see below),
  n_pairs; and kgrid_n_matched_min, the fewest matched k of a run's k-grid mean (a warning is printed when the runs of
  a scope average other k). The k-grid means of the runs (NMI_kgrid_mean, ARI_kgrid_mean) average the k each run
  matched; the scores depend on k (on average they rise with it), so the k-grid differences to the base are taken
  over the k both runs matched (xhs1022_kgrid.py): NMI_kgrid_paired_diff averages, per replicate, the per-k
  differences over the k the variant's and the base's run of that replicate share, and NMI_kgrid_diff_to_base
  averages these shared-k differences over the pairs of a variant's run and a base run (any replicates) that share a
  matched k (for runs that matched every k, the difference of the means); kgrid_shared_k lists the shared k per
  replicate (1:3,10,15|2:10,15,20); kgrid_pairs_no_shared_k counts the replicates whose two runs matched k but none in
  common (left out of the paired differences), kgrid_cross_pairs_no_shared_k the pairs of a variant's run and a base
  run of any replicates that did (left out of NMI_kgrid_diff_to_base);
- status.tsv: every manifest row with its state and detail: evaluated; evaluated (no k-grid, legacy file name) (in the
  k-means tables); evaluated on an older checkpoint or other data (the record's checkpoint bytes and mtime are not
  those of the file <write_tag>-latest.pth.tar resolves to, or a mini-corpus row was scored on another tokenized
  dataset than submit_xhs1022_ablation_eval.py computes: left out of the tables, the driver submits it again);
  evaluated before training finished (no training_complete: the scores of an unfinished checkpoint, listed but left
  out of the tables); trained, not evaluated; not trained.
It prints the variant tables, the state counts per category, the rows that are trained but not evaluated, and, for
the selected categories, the rows not trained and the variants without an evaluated run.

Usage:
    python summarize_xhs1022_ablation.py \
        --artifact_folder_path /nfs/team361/sb75/terra-reproducibility/artifacts/corpus0p1_ablation \
        [--epoch_tag ep299] [--clustering kmeans] [--categories base,masking_ratio]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import pandas as pd

from submit_xhs1022_ablation_eval import (DEFAULT_EVAL_DATASET_NAME, DEFAULT_MINICORPUS_NAME, FILE_STATISTICS_KEY,
                                          PROVENANCE_FILE_NAME, eval_data_of, read_params, read_scores, stale_reasons,
                                          write_tag_of)
from xhs1022_kgrid import K_GRID_COLUMNS, format_k, matched_k, shared_k_difference

DATASET_NAME = 'xhs1022-55b_1p'
SCOPES = ('all', 'psoriasis', 'eczema')
BASE_VARIANT = 'base'
RUN_COLUMNS = ['index', 'run_id', 'category', 'variant', 'label', 'replicate', 'source']
METRICS = ('NMI', 'ARI', 'NMI_kgrid', 'ARI_kgrid')
METRIC_BLOCKS = (('k-means, k = number of niche labels', 'NMI', 'ARI'),
                 ('Leiden k-grid, mean over the matched k of k = 3, 5, 10, 15, 20', 'NMI_kgrid', 'ARI_kgrid'))
EVALUATED = 'evaluated'
LEGACY = 'evaluated (no k-grid, legacy file name)'
STALE = 'evaluated on an older checkpoint or other data'
UNFINISHED = 'evaluated before training finished'
PENDING = 'trained, not evaluated'
NOT_TRAINED = 'not trained'
STATES = (EVALUATED, LEGACY, STALE, UNFINISHED, PENDING, NOT_TRAINED)
# Normalizations that take statistics of the whole file being tokenized (in the evaluation a full section; in a
# mini-corpus run's training a mini-corpus file, unless its dataset has FILE_STATISTICS_KEY)
PER_FILE_STATISTICS_METHODS = ('seurat_v3', 'analytic_pearson_residuals')
# FILE_STATISTICS_KEY (submit_xhs1022_ablation_eval.py): the entry of a tokenized dataset's ablation_provenance.json
# (ablation_pipeline/tokenize_dataset.py) when the dataset was tokenized with these statistics computed on the full
# source file of each mini-corpus file (the folder, the sha256 of its record and its number of files) instead of on the
# mini-corpus file
PER_FILE_STATISTICS_NOTE = ('per-file statistics: training = mini-corpus file (no file_statistics in the training '
                            "dataset's ablation_provenance.json), evaluation = full section; compare with care")


def read_manifest(manifest_file_path: Path) -> list[dict]:
    with open(manifest_file_path) as file:
        rows = list(csv.DictReader(file, delimiter='\t'))
    missing = [column for column in RUN_COLUMNS[:-1] + ['run_folder_path'] if column not in (rows[0] if rows else {})]
    if not rows or missing:
        raise ValueError(f'{manifest_file_path} has no rows or lacks the columns {missing}.')
    return rows


def uses_per_file_statistics(params: dict) -> bool:
    """Whether a run's data config normalizes with statistics of the whole tokenized file (any *_norm_method is one of
    PER_FILE_STATISTICS_METHODS)."""
    return any(str(key).endswith('_norm_method') and value in PER_FILE_STATISTICS_METHODS
               for key, value in (params.get('data') or {}).items())


def read_provenance(dataset_path: Path) -> dict | None:
    """The ablation_provenance.json of a tokenized dataset; None without one."""
    path = Path(dataset_path) / PROVENANCE_FILE_NAME
    if not path.is_file():
        return None
    try:
        provenance = json.loads(path.read_text())
    except ValueError as error:
        raise ValueError(f'{path} is not readable JSON ({error}).') from error
    if not isinstance(provenance, dict):
        raise ValueError(f'{path} holds no JSON object.')
    return provenance


def trained_with_file_statistics(trained_path: Path) -> bool:
    """Whether a mini-corpus run's training dataset was tokenized with the per-file statistics of the full source files
    (each mini-corpus file normalized with those of its source file, as a corpus-scale tokenization would): its
    ablation_provenance.json has a FILE_STATISTICS_KEY entry. A dataset without a provenance file, or an entry that
    holds nothing (null, empty), counts as tokenized with the statistics of its mini-corpus files."""
    return bool((read_provenance(trained_path) or {}).get(FILE_STATISTICS_KEY))


def per_file_statistics_caveat(params: dict, data: dict | None) -> bool:
    """runs.tsv per_file_statistics: whether a run's per-file statistics came from other cells in training than in the
    evaluation. True for a mini-corpus run (`data`: eval_data_of) that normalizes with per-file statistics
    (uses_per_file_statistics) and whose training dataset was not tokenized with those of the full source files
    (trained_with_file_statistics): statistics of a mini-corpus file in training, of the full section in the
    evaluation. Never for a corpus run (`data` None), which reads full sections in both."""
    return (data is not None and uses_per_file_statistics(params)
            and not trained_with_file_statistics(data['trained']))


def score_lines(base: dict, record: dict, per_file_statistics: bool) -> list[dict]:
    """The runs.tsv lines of a scores record: one per scope."""
    metatokens = record.get('metatokens') or {}
    lines = []
    for score in record['scores']:
        grid = score.get('leiden_k_grid') or {}
        per_k = {f'{metric}_k{entry["k"]}': entry[metric] for entry in grid.get('per_k', [])
                 for metric in ('NMI', 'ARI')}
        matched = [str(entry['k']) for entry in grid.get('per_k', []) if entry.get('resolution') is not None]
        lines.append({**base, **{key: score[key] for key in
                                 ('scope', 'n_cells', 'n_labels', 'cluster_key', 'NMI', 'ARI')},
                      'NMI_kgrid': grid.get('NMI_mean'), 'ARI_kgrid': grid.get('ARI_mean'),
                      'kgrid_n_matched': grid.get('n_matched'),
                      'k_grid': ','.join(str(k) for k in grid.get('k_grid') or []),
                      'kgrid_matched': ','.join(matched), **per_k,
                      'clustering': record.get('clustering', ''),
                      'special_tokens': json.dumps(metatokens.get('special_tokens')),
                      'special_token_pad_ratio': metatokens.get('special_token_pad_ratio'),
                      'tokenized_data_folder_path': (record.get('data') or {}).get('tokenized_data_folder_path', ''),
                      'per_file_statistics': per_file_statistics})
    return lines


def collect(rows: list[dict], epoch_tag: str, dataset_name: str, clustering: str,
            minicorpus_name: str = DEFAULT_MINICORPUS_NAME,
            eval_dataset_name: str = DEFAULT_EVAL_DATASET_NAME) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-run scores of the evaluated rows, and the state of every row."""
    scores, status = [], []
    for row in rows:
        run_folder_path = Path(row['run_folder_path'])
        base = {column: row.get(column, '') for column in RUN_COLUMNS}
        trained = (run_folder_path / 'training_complete').is_file()
        record, _, legacy = read_scores(run_folder_path, epoch_tag, clustering, dataset_name)
        detail = ''
        if record is None:
            state = PENDING if trained else NOT_TRAINED
        elif not trained:
            # Scores of an unfinished checkpoint: listed, not used
            state = UNFINISHED
        else:
            params = read_params(run_folder_path) if (run_folder_path / 'params.yaml').is_file() else {}
            data = eval_data_of(row, params, minicorpus_name, eval_dataset_name)
            stale = stale_reasons(record, run_folder_path, write_tag_of(params), data['tokenized'] if data else None)
            if stale:
                # Scores of another checkpoint or evaluation dataset: listed, not used
                state, detail = STALE, '; '.join(stale)
            else:
                state = LEGACY if legacy else EVALUATED
                scores += score_lines(base, record, per_file_statistics_caveat(params, data))
        status.append({**base, 'state': state, 'detail': detail})
    columns = RUN_COLUMNS + ['scope', 'n_cells', 'n_labels', 'cluster_key', 'NMI', 'ARI', 'NMI_kgrid', 'ARI_kgrid',
                             'kgrid_n_matched', 'k_grid', 'kgrid_matched']
    per_k_columns = sorted({key for score in scores for key in score
                            if key.startswith(('NMI_k', 'ARI_k')) and key[-1].isdigit()},
                           key=lambda key: (int(key.rsplit('_k', 1)[1]), key))
    columns += per_k_columns + ['clustering', 'special_tokens', 'special_token_pad_ratio',
                                'tokenized_data_folder_path', 'per_file_statistics']
    return (pd.DataFrame(scores, columns=columns),
            pd.DataFrame(status, columns=RUN_COLUMNS + ['state', 'detail']))


def replicate_key(replicate: str) -> tuple:
    """Sort key of a replicate (numeric order: 2 before 10)."""
    return (0, int(replicate), '') if replicate.isdigit() else (1, 0, replicate)


def kgrid_pairs(lines: dict, base_lines: dict) -> tuple[list, list, int]:
    """The k-grid pairs of a variant's runs with the base's runs of the same replicate (`lines`, `base_lines`:
    replicate -> runs.tsv line): the replicates whose two runs share a matched k, those k for each, and the number of
    replicates whose two runs matched k but none in common (xhs1022_kgrid.py)."""
    replicates, shared, unshared = [], [], 0
    for replicate in sorted(set(lines) & set(base_lines), key=replicate_key):
        line, base_line = lines[replicate], base_lines[replicate]
        ks = sorted(set(matched_k(line)) & set(matched_k(base_line)))
        if ks:
            replicates.append(replicate)
            shared.append(ks)
        elif matched_k(line) and matched_k(base_line):
            unshared += 1
    return replicates, shared, unshared


def summarize(scores: pd.DataFrame, rows: list[dict]) -> pd.DataFrame:
    """Per variant and scope: runs, mean and sd of NMI and ARI, differences to the base (unpaired, and paired by
    replicate; the k-grid differences over the k both runs matched), the fewest matched k of the k-grid means. Refuses
    more than one run per variant, scope and replicate, as the figures do."""
    duplicated = scores.duplicated(['variant', 'scope', 'replicate'], keep=False)
    if duplicated.any():
        examples = '; '.join(f"variant {line['variant']}, scope {line['scope']}, replicate {line['replicate']}: "
                             f"{line['run_id']}" for line in scores[duplicated].head(4).to_dict('records'))
        raise ValueError('more than one evaluated run per variant, scope and replicate (a variant and replicate '
                         f'listed twice in the manifest?), e.g. {examples}.')
    order = {}
    for row in rows:  # the manifest's order of the variants (the plan's), base first
        order.setdefault(row['variant'], (row['variant'] != BASE_VARIANT, int(row['index'])))
    base_runs = scores[scores['variant'] == BASE_VARIANT]
    records = []
    for (variant, scope), group in scores.groupby(['variant', 'scope'], sort=False):
        record = {'category': group['category'].iloc[0], 'variant': variant, 'label': group['label'].iloc[0],
                  'scope': scope, 'n': int(len(group))}
        base_lines_table = base_runs[base_runs['scope'] == scope]
        base_scope = base_lines_table.set_index('replicate')
        paired = group.set_index('replicate').join(base_scope[list(METRICS)], rsuffix='_base', how='inner')
        lines = {str(line['replicate']): line for line in group.to_dict('records')}
        base_lines = {str(line['replicate']): line for line in base_lines_table.to_dict('records')}
        pair_replicates, pair_k, unshared = kgrid_pairs(lines, base_lines)
        cross_unshared = sum(1 for line in lines.values() for base_line in base_lines.values()
                             if matched_k(line) and matched_k(base_line)
                             and not set(matched_k(line)) & set(matched_k(base_line)))
        for metric in METRICS:
            values = pd.to_numeric(group[metric], errors='coerce').dropna()
            record[f'{metric}_n'] = int(len(values))
            record[f'{metric}_mean'] = float(values.mean()) if len(values) else math.nan
            record[f'{metric}_sd'] = float(values.std(ddof=1)) if len(values) > 1 else math.nan
            if metric in K_GRID_COLUMNS:
                # Over the k both runs matched: per replicate, and over the pairs of a variant's and a base run (any
                # replicates) that share a matched k
                per_k = K_GRID_COLUMNS[metric]
                differences = pd.Series([shared_k_difference(lines[replicate], base_lines[replicate], per_k)[0]
                                         for replicate in pair_replicates], dtype=float)
                every_pair = [shared_k_difference(line, base_line, per_k)[0]
                              for line in lines.values() for base_line in base_lines.values()]
                every_pair = [value for value in every_pair if not math.isnan(value)]
                record[f'{metric}_diff_to_base'] = (float(sum(every_pair) / len(every_pair)) if every_pair
                                                    else math.nan)
            else:
                base_values = (pd.to_numeric(base_scope[metric], errors='coerce').dropna() if not base_scope.empty
                               else pd.Series(dtype=float))
                record[f'{metric}_diff_to_base'] = (record[f'{metric}_mean'] - float(base_values.mean())
                                                    if len(base_values) and len(values) else math.nan)
                differences = (pd.to_numeric(paired[metric], errors='coerce')
                               - pd.to_numeric(paired[f'{metric}_base'], errors='coerce')).dropna()
            record[f'{metric}_n_pairs'] = int(len(differences))
            record[f'{metric}_paired_diff'] = float(differences.mean()) if len(differences) else math.nan
            record[f'{metric}_paired_sd'] = float(differences.std(ddof=1)) if len(differences) > 1 else math.nan
        matched = pd.to_numeric(group['kgrid_n_matched'], errors='coerce').dropna()
        record['kgrid_n_matched_min'] = int(matched.min()) if len(matched) else None
        record['kgrid_shared_k'] = '|'.join(f'{replicate}:{format_k(ks)}'
                                            for replicate, ks in zip(pair_replicates, pair_k))
        record['kgrid_pairs_no_shared_k'] = unshared
        record['kgrid_cross_pairs_no_shared_k'] = cross_unshared
        records.append(record)
    columns = ['category', 'variant', 'label', 'scope', 'n'] + [
        f'{metric}_{part}' for metric in METRICS
        for part in ('n', 'mean', 'sd', 'diff_to_base', 'n_pairs', 'paired_diff', 'paired_sd')] + [
        'kgrid_n_matched_min', 'kgrid_shared_k', 'kgrid_pairs_no_shared_k', 'kgrid_cross_pairs_no_shared_k']
    table = pd.DataFrame(records, columns=columns)
    table['kgrid_n_matched_min'] = table['kgrid_n_matched_min'].astype('Int64')
    table['_order'] = table['variant'].map(lambda variant: order.get(variant, (True, 10 ** 9)))
    table['_scope'] = table['scope'].map(lambda scope: SCOPES.index(scope) if scope in SCOPES else len(SCOPES))
    return table.sort_values(['_scope', '_order']).drop(columns=['_order', '_scope']).reset_index(drop=True)


def format_value(mean: float, sd: float) -> str:
    if math.isnan(mean):
        return '-'
    return f'{mean:.3f}' + (f' ± {sd:.3f}' if not math.isnan(sd) else '')


def cell_count_warnings(scores: pd.DataFrame) -> list[str]:
    """Scopes whose runs were scored on different numbers of cells (corpus and mini-corpus rows read the same
    cells of the 36 sections, from the corpus or from the sections tokenized with the run's tokenization)."""
    warnings = []
    if scores.empty:
        return warnings
    for scope, part in scores.groupby('scope', sort=False):
        if part['n_cells'].nunique() > 1:
            detail = '; '.join(f"{int(n_cells):,} cells: {len(group)} runs ({', '.join(sorted(set(group['source'])))})"
                               for n_cells, group in part.groupby('n_cells'))
            warnings.append(f'WARNING scope {scope}: the runs were scored on different numbers of cells ({detail}). '
                            'Their scores are not comparable; check the test_set.json of the runs.')
    return warnings


def kgrid_warnings(scores: pd.DataFrame) -> list[str]:
    """Scopes whose runs' Leiden k-grid means average different k: another k grid (k_grid) or other matched k
    (kgrid_matched, kgrid_n_matched)."""
    warnings = []
    if scores.empty:
        return warnings
    with_grid = scores[scores['k_grid'].fillna('').astype(str) != '']
    # k-means NMI / ARI have k = number of niche labels in every run; the Leiden search (--clustering leiden) can stop
    # at its cap with another number of clusters
    methods = set(scores['clustering'].fillna('').astype(str)) if 'clustering' in scores.columns else set()
    comparable = ' (the k-means NMI / ARI columns are)' if methods == {'kmeans'} else ''
    for scope, part in with_grid.groupby('scope', sort=False):
        combinations = part.fillna({'kgrid_matched': ''}).groupby(['k_grid', 'kgrid_matched'], sort=True)
        if len(combinations) > 1:
            detail = '; '.join(f"k grid {k_grid}, {len(matched.split(',')) if matched else 0} matched "
                               f"({matched or 'none'}): {len(group)} runs"
                               for (k_grid, matched), group in combinations)
            warnings.append(f'WARNING scope {scope}: the Leiden k-grid means of the runs are over different k '
                            f'({detail}). Their NMI_kgrid / ARI_kgrid average other sets of k, so the k-grid means '
                            'and sds of variants.tsv (NMI_kgrid_mean/_sd, ARI_kgrid_mean/_sd) are not comparable '
                            f'between variants{comparable}; its k-grid differences to the base compare two runs over '
                            'the k both matched (the shared k per replicate: kgrid_shared_k) and leave out the pairs '
                            'without a shared k (kgrid_pairs_no_shared_k for the paired differences, '
                            'kgrid_cross_pairs_no_shared_k for diff_to_base), and runs.tsv has the per-k scores '
                            '(NMI_k<k>, ARI_k<k>).')
    return warnings


def print_report(table: pd.DataFrame, status: pd.DataFrame, rows: list[dict], categories: set | None,
                 per_file_variants: list | None = None):
    selected = (lambda category: True) if not categories else (lambda category: category in categories
                                                                or category == BASE_VARIANT)
    shown = table[table['category'].map(selected)] if not table.empty else table
    for scope in SCOPES:
        part = shown[shown['scope'] == scope] if not shown.empty else shown
        if part.empty:
            continue
        for title, nmi, ari in METRIC_BLOCKS:
            if part[f'{nmi}_n'].sum() == 0:
                continue
            note = '; each k-grid difference over the k both runs matched' if nmi in K_GRID_COLUMNS else ''
            print(f'\nxhs1022, scope {scope}, {title}: mean ± sd over replicates; difference to the base paired by '
                  f'replicate (mean over the pairs, their number in brackets){note}')
            print(f"  {'category':<20} {'variant':<26} {'n':>2}  {'NMI':<16} {'dNMI':>12}  {'ARI':<16} {'dARI':>12}")
            for record in part.to_dict('records'):
                print(f"  {record['category']:<20} {record['variant']:<26} {record[f'{nmi}_n']:>2}  "
                      f"{format_value(record[f'{nmi}_mean'], record[f'{nmi}_sd']):<16} "
                      f"{record[f'{nmi}_paired_diff']:>+7.3f} {'(' + str(record[f'{nmi}_n_pairs']) + ')':<4}  "
                      f"{format_value(record[f'{ari}_mean'], record[f'{ari}_sd']):<16} "
                      f"{record[f'{ari}_paired_diff']:>+7.3f} {'(' + str(record[f'{ari}_n_pairs']) + ')':<4}")
    flagged = [variant for variant, category in (per_file_variants or []) if selected(category)]
    if flagged and not shown.empty:
        print(f"\n{PER_FILE_STATISTICS_NOTE}: {', '.join(flagged)}")
    print('\nRows per category:')
    for category, part in status.groupby('category', sort=False):
        counts = part['state'].value_counts().to_dict()
        print(f'  {category:<34} ' + ', '.join(f'{state}: {counts[state]}' for state in STATES if state in counts))
    for record in status[status['state'] == PENDING].to_dict('records'):
        if selected(record['category']):
            print(f"  trained, not evaluated: row {record['index']} {record['run_id']} ({record['category']}, "
                  f"replicate {record['replicate']})")
    for record in status[status['state'] == LEGACY].to_dict('records'):
        if selected(record['category']):
            print(f"  evaluated (no k-grid, legacy file name; in the k-means tables only): row {record['index']} "
                  f"{record['run_id']}")
    for record in status[status['state'] == STALE].to_dict('records'):
        print(f"  evaluated on an older checkpoint or other data (left out of the tables): row {record['index']} "
              f"{record['run_id']}: {record['detail']}")
    for record in status[status['state'] == UNFINISHED].to_dict('records'):
        print(f"  evaluated before training finished (scores of an unfinished checkpoint): row {record['index']} "
              f"{record['run_id']}")
    if categories:
        for record in status[status['state'] == NOT_TRAINED].to_dict('records'):
            if selected(record['category']):
                print(f"  not trained: row {record['index']} {record['run_id']} ({record['category']}, "
                      f"replicate {record['replicate']})")
        evaluated = set(table['variant']) if not table.empty else set()
        for variant in dict.fromkeys(row['variant'] for row in rows if selected(row['category'])):
            if variant not in evaluated:
                print(f'  no evaluated run yet: variant {variant}')


def main(args):
    artifact_folder_path = Path(args.artifact_folder_path)
    output_folder_path = Path(args.output_folder_path or artifact_folder_path / 'eval_xhs1022')
    rows = read_manifest(Path(args.manifest_file_path or artifact_folder_path / 'manifest.tsv'))
    scores, status = collect(rows, args.epoch_tag, args.dataset_name, args.clustering, args.minicorpus_name,
                             args.eval_dataset_name)
    table = summarize(scores, rows) if not scores.empty else pd.DataFrame()
    output_folder_path.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output_folder_path / 'runs.tsv', sep='\t', index=False)
    table.to_csv(output_folder_path / 'variants.tsv', sep='\t', index=False)
    status.to_csv(output_folder_path / 'status.tsv', sep='\t', index=False)
    categories = {category.strip() for category in args.categories.split(',') if category.strip()} or None
    if table.empty:
        print(f'No run is evaluated on xhs1022 with {args.clustering} yet.')
    flagged = scores[scores['per_file_statistics'] == True]  # noqa: E712 (a column of booleans)
    per_file_variants = list(dict.fromkeys(zip(flagged['variant'], flagged['category'])))
    print_report(table, status, rows, categories, per_file_variants)
    for warning in cell_count_warnings(scores) + kgrid_warnings(scores):
        print(warning)
    print(f'\nWrote runs.tsv, variants.tsv and status.tsv to {output_folder_path}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Summarize the ablation runs\' scores on xhs1022.')
    parser.add_argument('--artifact_folder_path', type=str,
                        default='/nfs/team361/sb75/terra-reproducibility/artifacts/corpus0p1_ablation',
                        help='Artifact folder of the campaign (manifest.tsv, runs/).')
    parser.add_argument('--manifest_file_path', type=str, default='',
                        help='Manifest (default: <artifact folder>/manifest.tsv).')
    parser.add_argument('--output_folder_path', type=str, default='',
                        help='Output folder (default: <artifact folder>/eval_xhs1022).')
    parser.add_argument('--epoch_tag', type=str, default='ep299',
                        help='Checkpoint tag of the evaluation (terra-ep299.pth.tar -> ep299).')
    parser.add_argument('--clustering', type=str, default='kmeans', choices=['kmeans', 'leiden'],
                        help='Clustering method of the scores (test_model_checkpoint.py --clustering).')
    parser.add_argument('--dataset_name', type=str, default=DATASET_NAME,
                        help='Dataset name of the scores (with the training-genes suffix, if any).')
    parser.add_argument('--minicorpus_name', type=str, default=DEFAULT_MINICORPUS_NAME,
                        help="Dataset name of the mini-corpus (as submit_xhs1022_ablation_eval.py's).")
    parser.add_argument('--eval_dataset_name', type=str, default=DEFAULT_EVAL_DATASET_NAME,
                        help="Dataset name of xhs1022 tokenized with the mini-corpus tokenizations (as "
                             "submit_xhs1022_ablation_eval.py's).")
    parser.add_argument('--categories', type=str, default='',
                        help='Print only these categories (and the base), e.g. base,masking_ratio.')
    cli = parser.parse_args()
    try:
        main(cli)
    except (ValueError, FileNotFoundError) as error:
        sys.exit(f'ERROR: {error}')
