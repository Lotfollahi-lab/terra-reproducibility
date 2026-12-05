"""
Scores of a corpus ablation campaign's runs on the ablation evaluation set xhs1022 (test_model_checkpoint.py
--include_xhs1022: the 36 held-out sections of xhs1022-55b_1p with niche labels, eval_utils.XHS1022_GROUPS). Reads
<run folder>/<epoch tag>_xhs1022-55b_1p_niche_scores.json for every row of the campaign's manifest.tsv and writes
into --output_folder_path (default <artifact folder>/eval_xhs1022):
- runs.tsv: one line per evaluated run and scope (all, psoriasis, eczema): index, run_id, category, variant, label,
  replicate, source, scope, n_cells, n_labels, cluster_key, NMI, ARI;
- variants.tsv: per variant and scope, the number of runs, the mean and sd (n - 1) of NMI and ARI, and the
  differences of the means to the base variant's (same scope);
- status.tsv: every manifest row with its state (evaluated, trained but not evaluated, not trained).
It prints the variant table per scope and every row that is not evaluated (nothing is left out silently).

Usage:
    python summarize_xhs1022_ablation.py \
        --artifact_folder_path /nfs/team361/sb75/terra-reproducibility/artifacts/corpus0p1_ablation \
        [--epoch_tag ep299] [--categories base,masking_ratio]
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


def read_manifest(manifest_file_path: Path) -> list[dict]:
    with open(manifest_file_path) as file:
        rows = list(csv.DictReader(file, delimiter='\t'))
    missing = [column for column in RUN_COLUMNS[:-1] + ['run_folder_path'] if column not in (rows[0] if rows else {})]
    if not rows or missing:
        raise ValueError(f'{manifest_file_path} has no rows or lacks the columns {missing}.')
    return rows


def collect(rows: list[dict], epoch_tag: str, dataset_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-run scores of the evaluated rows, and the state of every row."""
    scores, status = [], []
    for row in rows:
        run_folder_path = Path(row['run_folder_path'])
        scores_file_path = run_folder_path / f'{epoch_tag}_{dataset_name}_niche_scores.json'
        base = {column: row.get(column, '') for column in RUN_COLUMNS}
        if scores_file_path.is_file():
            record = json.loads(scores_file_path.read_text())
            if record.get('dataset') != dataset_name:
                raise ValueError(f"{scores_file_path} holds the scores of {record.get('dataset')!r}, not "
                                 f'{dataset_name!r}.')
            for score in record['scores']:
                scores.append({**base, **{key: score[key] for key in
                                          ('scope', 'n_cells', 'n_labels', 'cluster_key', 'NMI', 'ARI')},
                               'clustering': record.get('clustering', '')})
            state = 'evaluated'
        elif (run_folder_path / 'training_complete').is_file():
            state = 'trained, not evaluated'
        else:
            state = 'not trained'
        status.append({**base, 'state': state})
    columns = RUN_COLUMNS + ['scope', 'n_cells', 'n_labels', 'cluster_key', 'NMI', 'ARI', 'clustering']
    return pd.DataFrame(scores, columns=columns), pd.DataFrame(status, columns=RUN_COLUMNS + ['state'])


def summarize(scores: pd.DataFrame, rows: list[dict]) -> pd.DataFrame:
    """Per variant and scope: runs, mean and sd of NMI and ARI, differences of the means to the base's."""
    order = {}
    for row in rows:  # the manifest's order of the variants (the plan's), base first if present
        order.setdefault(row['variant'], (row['variant'] != BASE_VARIANT, int(row['index'])))
    records = []
    for (variant, scope), group in scores.groupby(['variant', 'scope'], sort=False):
        record = {'category': group['category'].iloc[0], 'variant': variant, 'label': group['label'].iloc[0],
                  'scope': scope, 'n': int(len(group))}
        for metric in ('NMI', 'ARI'):
            values = group[metric].astype(float)
            record[f'{metric}_mean'] = float(values.mean())
            record[f'{metric}_sd'] = float(values.std(ddof=1)) if len(values) > 1 else math.nan
        records.append(record)
    table = pd.DataFrame(records, columns=['category', 'variant', 'label', 'scope', 'n', 'NMI_mean', 'NMI_sd',
                                           'ARI_mean', 'ARI_sd'])
    for metric in ('NMI', 'ARI'):
        base_means = table[table['variant'] == BASE_VARIANT].set_index('scope')[f'{metric}_mean']
        table[f'{metric}_diff_to_base'] = table[f'{metric}_mean'] - table['scope'].map(base_means)
    table['_order'] = table['variant'].map(lambda variant: order.get(variant, (True, 10 ** 9)))
    table['_scope'] = table['scope'].map(lambda scope: SCOPES.index(scope) if scope in SCOPES else len(SCOPES))
    return table.sort_values(['_scope', '_order']).drop(columns=['_order', '_scope']).reset_index(drop=True)


def format_value(mean: float, sd: float) -> str:
    return f'{mean:.3f}' + (f' ± {sd:.3f}' if not math.isnan(sd) else '')


def print_tables(table: pd.DataFrame, status: pd.DataFrame, categories: set | None):
    shown = table if not categories else table[table['category'].isin(categories | {BASE_VARIANT})]
    for scope in SCOPES:
        part = shown[shown['scope'] == scope]
        if part.empty:
            continue
        print(f'\nxhs1022, scope {scope} (mean ± sd over replicates; difference to the base mean):')
        print(f"  {'category':<20} {'variant':<26} {'n':>2}  {'NMI':<16} {'dNMI':>7}  {'ARI':<16} {'dARI':>7}")
        for record in part.itertuples(index=False):
            print(f'  {record.category:<20} {record.variant:<26} {record.n:>2}  '
                  f'{format_value(record.NMI_mean, record.NMI_sd):<16} {record.NMI_diff_to_base:>+7.3f}  '
                  f'{format_value(record.ARI_mean, record.ARI_sd):<16} {record.ARI_diff_to_base:>+7.3f}')
    counts = status['state'].value_counts().to_dict()
    print('\nRows: ' + ', '.join(f'{state}: {counts.get(state, 0)}'
                                 for state in ('evaluated', 'trained, not evaluated', 'not trained')))
    pending = status[status['state'] == 'trained, not evaluated']
    if categories:
        pending = pending[pending['category'].isin(categories | {BASE_VARIANT})]
    for record in pending.to_dict('records'):
        print(f"  trained, not evaluated: row {record['index']} {record['run_id']} ({record['category']}, "
              f"replicate {record['replicate']})")


def main(args):
    artifact_folder_path = Path(args.artifact_folder_path)
    output_folder_path = Path(args.output_folder_path or artifact_folder_path / 'eval_xhs1022')
    rows = read_manifest(Path(args.manifest_file_path or artifact_folder_path / 'manifest.tsv'))
    scores, status = collect(rows, args.epoch_tag, args.dataset_name)
    table = summarize(scores, rows) if not scores.empty else pd.DataFrame()
    output_folder_path.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output_folder_path / 'runs.tsv', sep='\t', index=False)
    table.to_csv(output_folder_path / 'variants.tsv', sep='\t', index=False)
    status.to_csv(output_folder_path / 'status.tsv', sep='\t', index=False)
    categories = {category.strip() for category in args.categories.split(',') if category.strip()} or None
    if table.empty:
        print('No run is evaluated on xhs1022 yet.')
    else:
        print_tables(table, status, categories)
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
    parser.add_argument('--dataset_name', type=str, default=DATASET_NAME,
                        help='Dataset name of the scores (with the training-genes suffix, if any).')
    parser.add_argument('--categories', type=str, default='',
                        help='Print only these categories (and the base), e.g. base,masking_ratio.')
    main(parser.parse_args())
