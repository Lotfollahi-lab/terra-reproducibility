"""
This script prepares the silver folder of the ablation evaluation set xhs1022 for the mini-corpus tokenizations of
the corpus ablation campaign (datasets/xhs1022_eval_minicorpus.env). test_model_checkpoint.py --include_xhs1022
(terra-reproducibility review/xhs1022-eval) scores runs on the 36 held-out sections of xhs1022-55b_1p with niche
labels: batches 0-19 (psoriasis) and 22-37 (eczema); 20 and 21 are training batches, 38-54 have no niche labels.
Corpus runs read these sections from the corpus. Mini-corpus runs were trained on other tokenizations, so they need
the sections tokenized with each of the 22 mini-corpus tokenizations, as the mini-corpus was (same plan, factor file,
gcrd constants and pinned code; submit_tokenization.sh with the env file).

The folder <data directory>/silver/<name> holds links <section>.h5ad to the sections' silver files of the corpus
dataset folders silver/xhs1022-*55b_1p (no copies). The tokenizer builds each section's neighbour graph from its own
file and keeps the cells that pass its filter, which are the corpus rows of the section (build_minicorpus.py checks
the same equality for the training sections), so the evaluation reads the same cells for corpus and mini-corpus runs.

Checks (the script stops on any, before writing):
- every wanted batch is in exactly one silver file of the xhs1022 folders (uns dataset_id 1022 and batch);
- every cell that passes TERRA's filter has a niche label (obs[--label_key], not NaN and not empty);
- every probed gene has a row and a finite, positive value in each factor column the mini-corpus tokenizations read
  (the factor file the mini-corpus was tokenized with); otherwise its values would be NaN in those tokenizations.
Writes <name>/xhs1022_eval_silver.json (sections, files, cells, labels, factor columns) last. A rerun with a complete
folder only reports it; an incomplete one needs --overwrite.

Usage (TERRA environment; the pinned TERRA code first on PYTHONPATH):
```bash
python prepare_xhs1022_eval_silver.py --data_directory_path /lustre/scratch126/cellgen/lotfollahi/DATASETS \
    --plan_file_path <mini-corpus plan> --norm_factor_file_path <mini-corpus factor copy> [--name xhs1022_heldout36]
```
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ablation_utils import load_plan
from build_minicorpus import anndata_io, check_factors, needed_factor_columns, section_id_of_file, var_gene_ids

DATASET_ID = '1022'
DEFAULT_BATCHES = tuple(range(0, 20)) + tuple(range(22, 38))
DEFAULT_NAME = 'xhs1022_heldout36'
RECORD_FILE_NAME = 'xhs1022_eval_silver.json'
FORMAT = 'terra_xhs1022_eval_silver_v1'


def parse_batches(spec: str) -> tuple[int, ...]:
    """'0-19,22-37' -> (0, ..., 19, 22, ..., 37)."""
    batches = []
    for part in (part.strip() for part in spec.split(',') if part.strip()):
        first, _, last = part.partition('-')
        batches += range(int(first), int(last or first) + 1)
    if not batches or len(set(batches)) != len(batches):
        raise ValueError(f'--batches {spec!r} names no batch or a batch twice.')
    return tuple(batches)


def find_sections(silver_directory_path: Path, folder_glob: str, batches: tuple[int, ...]) -> dict:
    """The silver file of every wanted section ('1022_batch<k>'), from the uns of the files of the dataset folders."""
    wanted = {f'{DATASET_ID}_batch{batch}' for batch in batches}
    found = {}
    folders = sorted(path for path in silver_directory_path.glob(folder_glob) if path.is_dir())
    if not folders:
        raise FileNotFoundError(f'No silver folder {silver_directory_path}/{folder_glob}.')
    for folder in folders:
        for file_path in sorted(folder.glob('**/*.h5ad')):
            section = section_id_of_file(file_path)
            if section in wanted:
                found.setdefault(section, []).append(file_path)
    missing = sorted(wanted - set(found), key=lambda section: int(section.rsplit('batch', 1)[1]))
    duplicated = {section: [str(path) for path in paths] for section, paths in found.items() if len(paths) > 1}
    if missing or duplicated:
        raise ValueError(f'Sections without a silver file in {[str(folder) for folder in folders]}: {missing}; '
                         f'sections in several files: {duplicated}.')
    return {section: found[section][0] for section in sorted(found, key=lambda s: int(s.rsplit('batch', 1)[1]))}


def label_counts(file_path: Path, label_key: str) -> dict:
    """Cells passing TERRA's filter (filter_pass == 1, all cells without the column), labelled ones, label values."""
    import h5py
    read_elem, _ = anndata_io()
    with h5py.File(file_path, 'r') as file:
        obs = read_elem(file['obs'])
    passing = obs[obs['filter_pass'] == 1] if 'filter_pass' in obs.columns else obs
    if label_key not in passing.columns:
        raise ValueError(f'{file_path} has no obs column {label_key!r}.')
    labels = passing[label_key].astype(object)
    labelled = labels.notna() & ~labels.astype(str).str.strip().isin(['', 'nan', 'None', 'NaN'])
    return {'n_cells': int(len(passing)), 'n_labelled': int(labelled.sum()),
            'n_labels': int(labels[labelled].nunique())}


def main(args):
    data_directory_path = Path(args.data_directory_path)
    silver_directory_path = data_directory_path / 'silver'
    output_folder_path = silver_directory_path / args.name
    record_file_path = output_folder_path / RECORD_FILE_NAME
    if record_file_path.is_file() and not args.overwrite:
        record = json.loads(record_file_path.read_text())
        print(f"{output_folder_path} is complete: {record['n_sections']} sections, {record['n_cells']:,} cells "
              '(--overwrite rebuilds it).')
        return
    if output_folder_path.exists() and any(output_folder_path.iterdir()) and not args.overwrite:
        raise FileExistsError(f'{output_folder_path} holds files but no {RECORD_FILE_NAME}: an incomplete run; rerun '
                              'with --overwrite.')

    batches = parse_batches(args.batches)
    sections = find_sections(silver_directory_path, args.folder_glob, batches)
    print(f'{len(sections)} sections of dataset {DATASET_ID} found in silver/{args.folder_glob}.', flush=True)

    # Labels: every cell the tokenizer keeps must have one
    counts = {section: label_counts(file_path, args.label_key) for section, file_path in sections.items()}
    unlabelled = {section: count['n_cells'] - count['n_labelled'] for section, count in counts.items()
                  if count['n_labelled'] != count['n_cells']}
    if unlabelled:
        raise ValueError(f'Cells without a {args.label_key} label among the cells the tokenizer keeps: {unlabelled}.')

    # Factors: every probed gene needs a finite positive value in each column the tokenizations read
    tokenizations, _ = load_plan(args.plan_file_path)
    columns = needed_factor_columns(tokenizations)
    norm_factor_df = pd.read_csv(args.norm_factor_file_path)
    probed = set().union(*(set(var_gene_ids(file_path)) for file_path in sections.values()))
    without_row, invalid = check_factors(norm_factor_df, probed, columns)
    if without_row or invalid:
        summary = {column: f'{len(genes)} genes, e.g. {genes[:5]}' for column, genes in invalid.items()}
        raise ValueError(f'{len(without_row)} probed genes have no row in {args.norm_factor_file_path} (e.g. '
                         f'{without_row[:5]}) and these columns lack finite positive values: {summary}. The '
                         'tokenizations that read them would give NaN values; report this before going on.')
    print(f'Norm factors: {len(probed):,} probed genes, columns {columns}: all finite and positive.', flush=True)

    # Links, then the record (last)
    output_folder_path.mkdir(parents=True, exist_ok=True)
    for path in list(output_folder_path.glob('*.h5ad')) + [record_file_path]:
        if path.is_symlink() or path.exists():
            path.unlink()
    for section, file_path in sections.items():
        os.symlink(Path(file_path).resolve(), output_folder_path / f'{section}.h5ad')
    record = {
        'format': FORMAT,
        'name': args.name,
        'created': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        'batches': list(batches),
        'label_key': args.label_key,
        'plan_file_path': str(Path(args.plan_file_path).resolve()),
        'norm_factor_file_path': str(Path(args.norm_factor_file_path).resolve()),
        'factor_columns_checked': columns,
        'n_probed_genes': len(probed),
        'n_sections': len(sections),
        'n_cells': int(sum(count['n_cells'] for count in counts.values())),
        'sections': {section: {'file': str(Path(file_path).resolve()), **counts[section]}
                     for section, file_path in sections.items()},
    }
    temporary_path = record_file_path.with_name(f'.{RECORD_FILE_NAME}.tmp')
    temporary_path.write_text(json.dumps(record, indent=1))
    os.replace(temporary_path, record_file_path)
    print(f"Wrote {len(sections)} links and {RECORD_FILE_NAME} to {output_folder_path}: {record['n_cells']:,} "
          f"cells, {min(count['n_labels'] for count in counts.values())}-"
          f"{max(count['n_labels'] for count in counts.values())} niche labels per section.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Silver links of the xhs1022 evaluation set for the mini-corpus '
                                                 'tokenizations.')
    parser.add_argument('--data_directory_path', type=str, required=True, help='DATASETS root (silver/ below it).')
    parser.add_argument('--plan_file_path', type=str, required=True,
                        help='The mini-corpus plan (build_minicorpus.py --minicorpus_plan_file_path).')
    parser.add_argument('--norm_factor_file_path', type=str, required=True,
                        help='The factor file the mini-corpus was tokenized with (its copy with .done).')
    parser.add_argument('--name', type=str, default=DEFAULT_NAME, help='Dataset name of the evaluation set.')
    parser.add_argument('--batches', type=str, default='0-19,22-37',
                        help='Batches of dataset 1022 (default: the 36 held-out sections with niche labels).')
    parser.add_argument('--folder_glob', type=str, default='xhs1022-*55b_1p',
                        help='Silver folders of the dataset (below <data directory>/silver).')
    parser.add_argument('--label_key', type=str, default='niche_type', help='Niche label column.')
    parser.add_argument('--overwrite', action='store_true', help='Rebuild the folder.')
    main(parser.parse_args())
