"""
Scores of a corpus ablation campaign's runs on the ablation evaluation set xhs1022 (test_model_checkpoint.py
--include_xhs1022: the 36 held-out sections of xhs1022-55b_1p with niche labels, eval_utils.XHS1022_GROUPS). Reads
<run folder>/<epoch tag>_xhs1022-55b_1p_niche_scores_<clustering>.json (or the older name without the method, if its
record has this method) for every row of the campaign's manifest.tsv, and writes into --output_folder_path (default
<artifact folder>/eval_xhs1022):
- runs.tsv: one line per evaluated run and scope (all, psoriasis, eczema): index, run_id, category, variant, label,
  replicate, source, scope, n_cells, n_labels, cluster_key, NMI, ARI (k-means with as many clusters as niche labels),
  NMI_kgrid, ARI_kgrid (the benchmarks' Leiden protocol: the mean over the k grid 3, 5, 10, 15, 20 of the scores at the
  lowest resolution giving exactly k clusters; kgrid_n_matched k), NMI_k<k>, ARI_k<k> per k, the clustering and the
  run's metatoken setting and the tokenized dataset the cells were read from (the corpus for corpus rows; for
  mini-corpus rows the sections tokenized with the run's tokenization, submit_xhs1022_ablation_eval.py)
  (infer() pads metatokens, which is out of the training distribution for runs trained with special_token_pad_ratio
  0, e.g. the base);
- variants.tsv: per variant and scope, the number of runs, and for each metric (NMI, ARI, NMI_kgrid, ARI_kgrid) the
  number of runs with a value, the mean and sd (n - 1), the differences
  of the means to the base's (unpaired) and the differences paired by replicate (the campaign gives replicate r of
  every variant the seed 1000 r): mean and sd of variant minus base over the replicates both have, n_pairs;
- status.tsv: every manifest row with its state: evaluated; evaluated before training finished (no
  training_complete: the scores of an unfinished checkpoint, listed but left out of the tables); trained, not
  evaluated; not trained.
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
from pathlib import Path

import pandas as pd

DATASET_NAME = 'xhs1022-55b_1p'
SCOPES = ('all', 'psoriasis', 'eczema')
BASE_VARIANT = 'base'
RUN_COLUMNS = ['index', 'run_id', 'category', 'variant', 'label', 'replicate', 'source']
METRICS = ('NMI', 'ARI', 'NMI_kgrid', 'ARI_kgrid')
METRIC_BLOCKS = (('k-means, k = number of niche labels', 'NMI', 'ARI'),
                 ('Leiden k-grid, mean over k = 3, 5, 10, 15, 20', 'NMI_kgrid', 'ARI_kgrid'))
STATES = ('evaluated', 'evaluated before training finished', 'trained, not evaluated', 'not trained')


def read_manifest(manifest_file_path: Path) -> list[dict]:
    with open(manifest_file_path) as file:
        rows = list(csv.DictReader(file, delimiter='\t'))
    missing = [column for column in RUN_COLUMNS[:-1] + ['run_folder_path'] if column not in (rows[0] if rows else {})]
    if not rows or missing:
        raise ValueError(f'{manifest_file_path} has no rows or lacks the columns {missing}.')
    return rows


def scores_record(run_folder_path: Path, epoch_tag: str, dataset_name: str, clustering: str) -> dict | None:
    """The run's scores record of this clustering method: the file named with the method, else the older file
    without it if its record has this method."""
    for name in (f'{epoch_tag}_{dataset_name}_niche_scores_{clustering}.json',
                 f'{epoch_tag}_{dataset_name}_niche_scores.json'):
        path = run_folder_path / name
        if path.is_file():
            record = json.loads(path.read_text())
            if record.get('dataset') != dataset_name:
                raise ValueError(f"{path} holds the scores of {record.get('dataset')!r}, not {dataset_name!r}.")
            if record.get('clustering') == clustering:
                return record
    return None


def collect(rows: list[dict], epoch_tag: str, dataset_name: str,
            clustering: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-run scores of the evaluated rows, and the state of every row."""
    scores, status = [], []
    for row in rows:
        run_folder_path = Path(row['run_folder_path'])
        base = {column: row.get(column, '') for column in RUN_COLUMNS}
        trained = (run_folder_path / 'training_complete').is_file()
        record = scores_record(run_folder_path, epoch_tag, dataset_name, clustering)
        if record is not None and not trained:
            # Scores of an unfinished checkpoint: listed, not used
            state = 'evaluated before training finished'
        elif record is not None:
            metatokens = record.get('metatokens') or {}
            for score in record['scores']:
                grid = score.get('leiden_k_grid') or {}
                per_k = {f'{metric}_k{entry["k"]}': entry[metric] for entry in grid.get('per_k', [])
                         for metric in ('NMI', 'ARI')}
                scores.append({**base, **{key: score[key] for key in
                                          ('scope', 'n_cells', 'n_labels', 'cluster_key', 'NMI', 'ARI')},
                               'NMI_kgrid': grid.get('NMI_mean'), 'ARI_kgrid': grid.get('ARI_mean'),
                               'kgrid_n_matched': grid.get('n_matched'), **per_k,
                               'clustering': record.get('clustering', ''),
                               'special_tokens': json.dumps(metatokens.get('special_tokens')),
                               'special_token_pad_ratio': metatokens.get('special_token_pad_ratio'),
                               'tokenized_data_folder_path': (record.get('data') or {}).get(
                                   'tokenized_data_folder_path', '')})
            state = 'evaluated'
        elif trained:
            state = 'trained, not evaluated'
        else:
            state = 'not trained'
        status.append({**base, 'state': state})
    columns = RUN_COLUMNS + ['scope', 'n_cells', 'n_labels', 'cluster_key', 'NMI', 'ARI', 'NMI_kgrid', 'ARI_kgrid',
                             'kgrid_n_matched']
    per_k_columns = sorted({key for score in scores for key in score if '_k' in key and key[-1].isdigit()},
                           key=lambda key: (int(key.rsplit('_k', 1)[1]), key))
    columns += per_k_columns + ['clustering', 'special_tokens', 'special_token_pad_ratio',
                                'tokenized_data_folder_path']
    return pd.DataFrame(scores, columns=columns), pd.DataFrame(status, columns=RUN_COLUMNS + ['state'])


def summarize(scores: pd.DataFrame, rows: list[dict]) -> pd.DataFrame:
    """Per variant and scope: runs, mean and sd of NMI and ARI, differences to the base (unpaired, and paired by
    replicate)."""
    order = {}
    for row in rows:  # the manifest's order of the variants (the plan's), base first
        order.setdefault(row['variant'], (row['variant'] != BASE_VARIANT, int(row['index'])))
    base_runs = scores[scores['variant'] == BASE_VARIANT]
    records = []
    for (variant, scope), group in scores.groupby(['variant', 'scope'], sort=False):
        record = {'category': group['category'].iloc[0], 'variant': variant, 'label': group['label'].iloc[0],
                  'scope': scope, 'n': int(len(group))}
        base_scope = base_runs[base_runs['scope'] == scope].set_index('replicate')
        paired = group.set_index('replicate').join(base_scope[list(METRICS)], rsuffix='_base', how='inner')
        for metric in METRICS:
            values = pd.to_numeric(group[metric], errors='coerce').dropna()
            record[f'{metric}_n'] = int(len(values))
            record[f'{metric}_mean'] = float(values.mean()) if len(values) else math.nan
            record[f'{metric}_sd'] = float(values.std(ddof=1)) if len(values) > 1 else math.nan
            base_values = (pd.to_numeric(base_scope[metric], errors='coerce').dropna() if not base_scope.empty
                           else pd.Series(dtype=float))
            record[f'{metric}_diff_to_base'] = (record[f'{metric}_mean'] - float(base_values.mean())
                                                if len(base_values) and len(values) else math.nan)
            differences = (pd.to_numeric(paired[metric], errors='coerce')
                           - pd.to_numeric(paired[f'{metric}_base'], errors='coerce')).dropna()
            record[f'{metric}_n_pairs'] = int(len(differences))
            record[f'{metric}_paired_diff'] = float(differences.mean()) if len(differences) else math.nan
            record[f'{metric}_paired_sd'] = float(differences.std(ddof=1)) if len(differences) > 1 else math.nan
        records.append(record)
    columns = ['category', 'variant', 'label', 'scope', 'n'] + [
        f'{metric}_{part}' for metric in METRICS
        for part in ('n', 'mean', 'sd', 'diff_to_base', 'n_pairs', 'paired_diff', 'paired_sd')]
    table = pd.DataFrame(records, columns=columns)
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


def print_report(table: pd.DataFrame, status: pd.DataFrame, rows: list[dict], categories: set | None):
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
            print(f'\nxhs1022, scope {scope}, {title}: mean ± sd over replicates; difference to the base paired by '
                  'replicate (mean over the pairs, their number in brackets)')
            print(f"  {'category':<20} {'variant':<26} {'n':>2}  {'NMI':<16} {'dNMI':>12}  {'ARI':<16} {'dARI':>12}")
            for record in part.to_dict('records'):
                print(f"  {record['category']:<20} {record['variant']:<26} {record[f'{nmi}_n']:>2}  "
                      f"{format_value(record[f'{nmi}_mean'], record[f'{nmi}_sd']):<16} "
                      f"{record[f'{nmi}_paired_diff']:>+7.3f} {'(' + str(record[f'{nmi}_n_pairs']) + ')':<4}  "
                      f"{format_value(record[f'{ari}_mean'], record[f'{ari}_sd']):<16} "
                      f"{record[f'{ari}_paired_diff']:>+7.3f} {'(' + str(record[f'{ari}_n_pairs']) + ')':<4}")
    print('\nRows per category:')
    for category, part in status.groupby('category', sort=False):
        counts = part['state'].value_counts().to_dict()
        print(f'  {category:<34} ' + ', '.join(f'{state}: {counts[state]}' for state in STATES if state in counts))
    for record in status[status['state'] == 'trained, not evaluated'].to_dict('records'):
        if selected(record['category']):
            print(f"  trained, not evaluated: row {record['index']} {record['run_id']} ({record['category']}, "
                  f"replicate {record['replicate']})")
    for record in status[status['state'] == 'evaluated before training finished'].to_dict('records'):
        print(f"  evaluated before training finished (scores of an unfinished checkpoint): row {record['index']} "
              f"{record['run_id']}")
    if categories:
        for record in status[status['state'] == 'not trained'].to_dict('records'):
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
    scores, status = collect(rows, args.epoch_tag, args.dataset_name, args.clustering)
    table = summarize(scores, rows) if not scores.empty else pd.DataFrame()
    output_folder_path.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output_folder_path / 'runs.tsv', sep='\t', index=False)
    table.to_csv(output_folder_path / 'variants.tsv', sep='\t', index=False)
    status.to_csv(output_folder_path / 'status.tsv', sep='\t', index=False)
    categories = {category.strip() for category in args.categories.split(',') if category.strip()} or None
    if table.empty:
        print(f'No run is evaluated on xhs1022 with {args.clustering} yet.')
    print_report(table, status, rows, categories)
    for warning in cell_count_warnings(scores):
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
    parser.add_argument('--categories', type=str, default='',
                        help='Print only these categories (and the base), e.g. base,masking_ratio.')
    main(parser.parse_args())
