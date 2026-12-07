"""
This script prepares the silver folder of the ablation evaluation set xhs1022 for the mini-corpus tokenizations of
the corpus ablation campaign (datasets/xhs1022_eval_minicorpus.env). test_model_checkpoint.py --include_xhs1022
(terra-reproducibility review/xhs1022-eval) scores runs on the 36 held-out sections of xhs1022-55b_1p with niche
labels: batches 0-19 (psoriasis) and 22-37 (eczema); 20 and 21 are training batches, 38-54 have no niche labels.
Corpus runs read these sections from the corpus. Mini-corpus runs were trained on other tokenizations, so they need
the sections tokenized with each of the 22 mini-corpus tokenizations, with the settings of the runs' training data
(the mini-corpus's plan, factor file, gcrd constants and pinned code; submit_tokenization.sh with the env file). The
Seurat v3 and analytic Pearson residual tokenizations compute statistics per file (gene means and variances with their
LOESS fit; gene sums, total counts and the clip at sqrt(n_cells)), here of the full sections. Their training datasets
are normalized with the statistics of the full source sections of the mini-corpus files too, and their datasets here
are made again the same way (compute_minicorpus_file_statistics.py --mode sections on this folder; the file statistics
env files, FARM_minicorpus.md section 10), so both take full-section statistics. The per-cell and factor-based
normalizations give the same values in both anyway.

The folder <data directory>/silver/<name> holds one file <section>.h5ad per section, made from the section's silver
file of the corpus dataset folders silver/xhs1022-*55b_1p. The tokenizer builds each section's neighbour graph from its
own file and keeps the cells that pass its filter, which are the corpus rows of the section (build_minicorpus.py checks
the same equality for the training sections; --reference_test_set_file_path checks it against the cells a corpus row
was scored on), so the evaluation reads the same cells for corpus and mini-corpus runs. The file is a link to the
silver file, unless the cells that pass the filter store explicit zeros in X: then it is a cleaned copy, written as
build_minicorpus.py writes the mini-corpus files (the passing cells only, X in canonical CSR without stored zeros, obs,
var, uns and obsm; layers, obsp, varm, varp and raw are not copied). The corpus was tokenized with
eliminate_stored_zeros and the mini-corpus files hold no stored zeros, but the mini-corpus tokenizations run with
TERRA's defaults (as recorded in the runs' configs), whose sparse ranking path tokenizes stored zeros as genes with
value 0.

Checks (the script stops on any, before writing):
- every wanted batch is in exactly one silver file of the xhs1022 folders (uns dataset_id 1022 and batch);
- every section has cells that pass TERRA's filter (filter_pass == 1, all cells without the column), and each of them
  has a niche label (obs[--label_key], not NaN and not empty);
- with --reference_test_set_file_path (<run folder>/ep299_xhs1022-55b_1p_test_set.json of a scored corpus row): the
  passing cells of every section are as many as the section's cells there (batch_counts), which names no other
  section;
- the factor file is the copy the mini-corpus was tokenized with (its sha256 is the copy's in the mini-corpus build
  record <data directory>/silver/<--minicorpus_name>/minicorpus_provenance.json), and every probed gene has a row and
  a finite, positive value in each factor column the mini-corpus tokenizations read; otherwise its values would be NaN
  in those tokenizations;
- every passing cell has a detected gene of the token dictionary (a count > 0 in a gene whose id is a key with 'ENS'
  of --token_dictionary_file_path; the mini-corpus build refuses such cells too): the corpus kept such cells only as
  padding (pad_empty_neighbors), the mini-corpus tokenizations would drop them as neighbours.
Reported, not refused: passing cells with counts in genes whose factors were filled in the factor copy (norm_factors
.filled of the build record, after build_minicorpus.py --fill_undetected_factors) or that were never detected in the
training cells (n_nonzero_cells 0 in the factor file): the tokenizations that read factors give these counts an
arbitrary rank.
Writes <name>/xhs1022_eval_silver.json last: the inputs and, per section, the source file, the mode ('link' or
'copy'), the cells, the labels, n_stored_zeros_removed, n_cells_without_vocabulary_gene and n_filled_gene_cells. A
rerun with a complete folder only reports it; an incomplete one, or one written by an older version of this script,
needs --overwrite.

Usage (TERRA environment):
```bash
python prepare_xhs1022_eval_silver.py --data_directory_path /lustre/scratch126/cellgen/lotfollahi/DATASETS \
    --plan_file_path <mini-corpus plan> --norm_factor_file_path <mini-corpus factor copy> \
    --token_dictionary_file_path <token dictionary> --minicorpus_name <mini-corpus name> \
    [--reference_test_set_file_path <run folder>/ep299_xhs1022-55b_1p_test_set.json] [--name xhs1022_heldout36]
```
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from ablation_utils import load_plan
from build_minicorpus import (NOT_COPIED_ELEMENTS, anndata_io, check_factors, needed_factor_columns,
                              section_id_of_file, sha256, subset_rows, var_gene_ids)
from corpus_ablation_utils import MINICORPUS_PROVENANCE_FILE_NAME, minicorpus_silver_folder_path

DATASET_ID = '1022'
DEFAULT_BATCHES = tuple(range(0, 20)) + tuple(range(22, 38))
DEFAULT_NAME = 'xhs1022_heldout36'
RECORD_FILE_NAME = 'xhs1022_eval_silver.json'
FORMAT = 'terra_xhs1022_eval_silver_v2'
# Stored entries of a CSR X read at a time when its sections are checked (about 100 MB of values and indices)
CHUNK_ENTRIES = 1 << 23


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


def passing_rows(obs: pd.DataFrame) -> np.ndarray:
    """TERRA's filter_cells: the rows with filter_pass == 1, all rows without the column."""
    if 'filter_pass' in obs.columns:
        return np.flatnonzero(obs['filter_pass'].values == 1)
    return np.arange(obs.shape[0])


def label_counts(file_path: Path, label_key: str) -> dict:
    """Cells of the file, cells passing TERRA's filter, labelled ones among them, label values."""
    import h5py
    read_elem, _ = anndata_io()
    with h5py.File(file_path, 'r') as file:
        obs = read_elem(file['obs'])
    passing = obs.iloc[passing_rows(obs)]
    if label_key not in passing.columns:
        raise ValueError(f'{file_path} has no obs column {label_key!r}.')
    labels = passing[label_key].astype(object)
    labelled = labels.notna() & ~labels.astype(str).str.strip().isin(['', 'nan', 'None', 'NaN'])
    return {'n_cells_file': int(obs.shape[0]), 'n_cells': int(len(passing)), 'n_labelled': int(labelled.sum()),
            'n_labels': int(labels[labelled].nunique())}


def reference_differences(counts: dict, reference_file_path: Path) -> tuple[list, int | None]:
    """How the passing cells per section differ from the cells per section (batch_counts) of a test set record of
    test_model_checkpoint.py (empty: they agree), and the record's number of cells."""
    record = json.loads(Path(reference_file_path).read_text())
    if not isinstance(record.get('batch_counts'), dict):
        raise ValueError(f'{reference_file_path} has no batch_counts: not a test set record of '
                         'test_model_checkpoint.py (<run folder>/ep299_xhs1022-55b_1p_test_set.json).')
    reference = {str(section): int(n) for section, n in record['batch_counts'].items() if int(n)}
    differences = [f"{section}: {count['n_cells']:,} here, "
                   + (f'{reference[section]:,} there' if section in reference else 'none there')
                   for section, count in counts.items() if reference.get(section) != count['n_cells']]
    differences += [f'{section}: none here, {reference[section]:,} there'
                    for section in sorted(set(reference) - set(counts))]
    return differences, record.get('n_cells')


def filled_factor_genes(provenance_file_path: Path, norm_factor_file_path: Path, norm_factor_df: pd.DataFrame,
                        genes: set) -> list[str]:
    """
    The genes of `genes` whose factors were filled in the mini-corpus factor copy (norm_factors.filled of the
    mini-corpus build record) or that were never detected in the training cells (n_nonzero_cells 0 in the factor file;
    the genes build_minicorpus.py --fill_undetected_factors fills). The factor file must be the copy the build record
    names (same sha256).
    """
    if not provenance_file_path.is_file():
        raise FileNotFoundError(f'No mini-corpus build record {provenance_file_path}: build the mini-corpus first '
                                '(build_minicorpus.py) or correct --minicorpus_name.')
    norm_factors = json.loads(provenance_file_path.read_text()).get('norm_factors') or {}
    if norm_factors.get('copy_sha256') != sha256(norm_factor_file_path):
        raise ValueError(f'{norm_factor_file_path} is not the factor copy the mini-corpus was tokenized with: '
                         f"{provenance_file_path} records {norm_factors.get('copy')} with another sha256.")
    filled = set().union(*(set(column_genes) for column_genes in (norm_factors.get('filled') or {}).values()))
    if 'n_nonzero_cells' in norm_factor_df.columns:
        first_rows = norm_factor_df.drop_duplicates('gene_id').set_index('gene_id')
        filled |= set(first_rows.index[pd.to_numeric(first_rows['n_nonzero_cells'], errors='coerce') == 0])
    return sorted(filled & set(genes))


def x_encoding(x_element) -> str:
    """'csr', 'csc' or 'dense' (an h5py dataset): the storage of a silver file's X."""
    import h5py
    if isinstance(x_element, h5py.Dataset):
        return 'dense'
    encoding = x_element.attrs.get('encoding-type', x_element.attrs.get('h5sparse_format', ''))
    encoding = encoding.decode() if isinstance(encoding, bytes) else str(encoding)
    return encoding.replace('_matrix', '')


def passing_x_blocks(x_element, rows: np.ndarray, chunk_entries: int):
    """
    The rows `rows` (ascending) of a silver file's X, in order, as canonical CSR blocks (sorted indices, duplicates
    summed, as the tokenizer canonicalizes X) that keep the stored zeros: read with h5py in blocks of about
    `chunk_entries` stored entries for a CSR X, else at once from the whole matrix (a CSC or dense X). (Not with
    anndata's backed sparse datasets, as build_minicorpus.read_x_rows: their row selection fails with some anndata and
    scipy versions, e.g. anndata 0.12.2 with scipy 1.17.)
    """
    import scipy.sparse as sp
    if x_encoding(x_element) != 'csr':
        read_elem, _ = anndata_io()
        block = sp.csr_matrix(read_elem(x_element))[rows]
        block.sum_duplicates()
        yield block
        return
    indptr = np.asarray(x_element['indptr'][:], dtype=np.int64)
    n_rows = len(indptr) - 1
    n_columns = int(x_element.attrs.get('shape', x_element.attrs.get('h5sparse_shape'))[1])
    keep = np.zeros(n_rows, dtype=bool)
    keep[rows] = True
    start = 0
    while start < n_rows:
        end = min(max(int(np.searchsorted(indptr, indptr[start] + chunk_entries, side='right')) - 1, start + 1),
                  n_rows)
        if keep[start:end].any():
            low, high = int(indptr[start]), int(indptr[end])
            block = sp.csr_matrix((x_element['data'][low:high], x_element['indices'][low:high],
                                   indptr[start:end + 1] - low), shape=(end - start, n_columns))[keep[start:end]]
            block.sum_duplicates()
            yield block
        start = end


def read_passing_x(x_element, rows: np.ndarray, chunk_entries: int):
    """The rows `rows` (ascending) of a silver file's X as one canonical CSR matrix that keeps the stored zeros."""
    import scipy.sparse as sp
    blocks = list(passing_x_blocks(x_element, rows, chunk_entries))
    return sp.vstack(blocks, format='csr') if len(blocks) > 1 else sp.csr_matrix(blocks[0])


def x_counts(file_path: Path, vocabulary: set, filled_genes: list, chunk_entries: int = CHUNK_ENTRIES) -> dict:
    """
    Over the cells of a silver file that pass TERRA's filter: the zeros stored explicitly in X (canonical CSR), the
    cells without a detected gene of the vocabulary (no count > 0 in a gene whose var['ensembl_id'] is in it), the
    cells with counts in `filled_genes`, and those of the genes that have counts.
    """
    import h5py
    read_elem, _ = anndata_io()
    with h5py.File(file_path, 'r') as file:
        obs = read_elem(file['obs'])
        gene_ids = read_elem(file['var'])['ensembl_id'].astype(str).to_numpy()
        in_vocabulary = np.isin(gene_ids, sorted(vocabulary)).astype(np.int64)
        is_filled = np.isin(gene_ids, filled_genes).astype(np.int64)
        n_stored_zeros = n_without_vocabulary = n_filled = 0
        cells_per_gene = np.zeros(len(gene_ids), dtype=np.int64)
        for block in passing_x_blocks(file['X'], passing_rows(obs), chunk_entries):
            n_stored_zeros += int(np.count_nonzero(block.data == 0))
            detected = block.copy()
            detected.data = (detected.data > 0).astype(np.int64)
            detected.eliminate_zeros()
            n_without_vocabulary += int(np.count_nonzero(detected @ in_vocabulary == 0))
            n_filled += int(np.count_nonzero(detected @ is_filled))
            cells_per_gene += np.asarray(detected.sum(axis=0)).ravel().astype(np.int64)
    return {'n_stored_zeros_removed': n_stored_zeros, 'n_cells_without_vocabulary_gene': n_without_vocabulary,
            'n_filled_gene_cells': n_filled,
            'filled_genes_with_counts': gene_ids[(is_filled > 0) & (cells_per_gene > 0)].tolist()}


def write_clean_copy(source_file_path: Path, output_file_path: Path, chunk_entries: int = CHUNK_ENTRIES) -> dict:
    """
    The cleaned copy of a silver file, as build_minicorpus.build_section writes the mini-corpus files: the cells that
    pass TERRA's filter, X in canonical CSR without stored zeros, obs, var, uns and obsm (the NOT_COPIED_ELEMENTS are
    left out), written under a temporary name and renamed. Returns the zeros removed and the elements not copied.
    """
    import anndata as ad
    import h5py
    read_elem, _ = anndata_io()
    with h5py.File(source_file_path, 'r') as file:
        obs = read_elem(file['obs'])
        var = read_elem(file['var'])
        uns = read_elem(file['uns']) if 'uns' in file else {}
        obsm = {key: read_elem(file['obsm'][key]) for key in file['obsm'].keys()} if 'obsm' in file else {}
        not_copied = [key for key in NOT_COPIED_ELEMENTS
                      if key in file and (not isinstance(file[key], h5py.Group) or len(file[key].keys()))]
        rows = passing_rows(obs)
        x = read_passing_x(file['X'], rows, chunk_entries)
    n_stored_zeros = int(np.count_nonzero(x.data == 0))
    x.eliminate_zeros()
    copy = ad.AnnData(X=x, obs=obs.iloc[rows].copy(), var=var, uns=uns,
                      obsm={key: subset_rows(value, rows) for key, value in obsm.items()})
    temporary_file_path = output_file_path.with_name(f'.{output_file_path.name}.tmp')
    copy.write_h5ad(temporary_file_path)
    os.replace(temporary_file_path, output_file_path)
    return {'n_stored_zeros_removed': n_stored_zeros, 'not_copied': not_copied}


def main(args):
    data_directory_path = Path(args.data_directory_path)
    silver_directory_path = data_directory_path / 'silver'
    output_folder_path = silver_directory_path / args.name
    record_file_path = output_folder_path / RECORD_FILE_NAME
    if record_file_path.is_file() and not args.overwrite:
        record = json.loads(record_file_path.read_text())
        if record.get('format') != FORMAT:
            raise FileExistsError(f"{record_file_path} was written by an older version of this script (format "
                                  f"{record.get('format')!r}), which did not check X for stored zeros and cells "
                                  'without a vocabulary gene: rerun with --overwrite.')
        print(f"{output_folder_path} is complete: {record['n_sections']} sections ({record['n_copies']} cleaned "
              f"copies), {record['n_cells']:,} cells (--overwrite rebuilds it).")
        return
    if output_folder_path.exists() and any(output_folder_path.iterdir()) and not args.overwrite:
        raise FileExistsError(f'{output_folder_path} holds files but no {RECORD_FILE_NAME}: an incomplete run; rerun '
                              'with --overwrite.')

    batches = parse_batches(args.batches)
    sections = find_sections(silver_directory_path, args.folder_glob, batches)
    print(f'{len(sections)} sections of dataset {DATASET_ID} found in silver/{args.folder_glob}.', flush=True)

    # Cells and labels: every section has cells the tokenizer keeps, and each of them has a label
    counts = {section: label_counts(file_path, args.label_key) for section, file_path in sections.items()}
    without_cells = [section for section, count in counts.items() if count['n_cells'] == 0]
    if without_cells:
        raise ValueError(f'Sections without a cell that passes the filter: {without_cells}.')
    unlabelled = {section: count['n_cells'] - count['n_labelled'] for section, count in counts.items()
                  if count['n_labelled'] != count['n_cells']}
    if unlabelled:
        raise ValueError(f'Cells without a {args.label_key} label among the cells the tokenizer keeps: {unlabelled}.')
    n_cells = int(sum(count['n_cells'] for count in counts.values()))

    # The same cells as the corpus rows were scored on
    reference = None
    if args.reference_test_set_file_path:
        reference_file_path = Path(args.reference_test_set_file_path)
        differences, reference_n_cells = reference_differences(counts, reference_file_path)
        if differences:
            raise ValueError(f'The cells that pass the filter differ from the cells of the reference test set '
                             f'{reference_file_path} (a scored corpus row): {differences}. Mini-corpus and corpus '
                             'runs would not be scored on the same cells; report this before going on.')
        reference = {'file': str(reference_file_path.resolve()), 'n_cells': reference_n_cells}
        print(f"Reference test set {reference_file_path}: the {len(sections)} sections' {n_cells:,} cells agree.",
              flush=True)

    # Factors: the mini-corpus's copy, with a finite positive value for every probed gene in each column the
    # tokenizations read
    tokenizations, _ = load_plan(args.plan_file_path)
    columns = needed_factor_columns(tokenizations)
    norm_factor_file_path = Path(args.norm_factor_file_path)
    norm_factor_df = pd.read_csv(norm_factor_file_path)
    provenance_file_path = (minicorpus_silver_folder_path(data_directory_path, args.minicorpus_name)
                            / MINICORPUS_PROVENANCE_FILE_NAME)
    probed = set().union(*(set(var_gene_ids(file_path)) for file_path in sections.values()))
    filled = filled_factor_genes(provenance_file_path, norm_factor_file_path, norm_factor_df, probed)
    without_row, invalid = check_factors(norm_factor_df, probed, columns)
    if without_row or invalid:
        summary = {column: f'{len(genes)} genes, e.g. {genes[:5]}' for column, genes in invalid.items()}
        raise ValueError(f'{len(without_row)} probed genes have no row in {norm_factor_file_path} (e.g. '
                         f'{without_row[:5]}) and these columns lack finite positive values: {summary}. The '
                         'tokenizations that read them would give NaN values; report this before going on.')
    print(f'Norm factors: {len(probed):,} probed genes, columns {columns}: all finite and positive.', flush=True)
    print(f'Factor copy: the one of the mini-corpus build record {provenance_file_path}; probed genes with filled '
          f'factors or never detected in the training cells: {len(filled)}{f" {filled[:10]}" if filled else ""}.',
          flush=True)

    # X of the cells the tokenizer keeps: stored zeros, cells without a detected vocabulary gene (the tokenizer's
    # protein-coding and miRNA genes, as build_minicorpus.py reads them), counts in genes with filled factors
    with open(args.token_dictionary_file_path, 'rb') as file:
        vocabulary = {key for key in pickle.load(file) if 'ENS' in str(key)}
    for position, (section, file_path) in enumerate(sections.items(), start=1):
        count = counts[section]
        count.update(x_counts(file_path, vocabulary, filled, args.chunk_entries))
        print(f"[{position}/{len(sections)}] {section}: {count['n_cells']:,} cells; "
              f"{count['n_stored_zeros_removed']:,} stored zeros, "
              f"{count['n_cells_without_vocabulary_gene']:,} cells without a vocabulary gene, "
              f"{count['n_filled_gene_cells']:,} cells with counts in filled genes -> "
              f"{'copy' if count['n_stored_zeros_removed'] else 'link'}", flush=True)
    without_vocabulary = {section: count['n_cells_without_vocabulary_gene'] for section, count in counts.items()
                          if count['n_cells_without_vocabulary_gene']}
    if without_vocabulary:
        raise ValueError(f'{sum(without_vocabulary.values()):,} cells the tokenizer keeps have no detected gene of the '
                         f'token dictionary: {without_vocabulary}. The corpus kept such cells only as padding '
                         '(pad_empty_neighbors); the mini-corpus tokenizations (TERRA defaults, as the runs were '
                         'trained) would drop them as neighbours. Report this before going on.')
    with_filled = {section: count['n_filled_gene_cells'] for section, count in counts.items()
                   if count['n_filled_gene_cells']}
    if with_filled:
        genes = sorted(set().union(*(set(counts[section]['filled_genes_with_counts']) for section in with_filled)))
        print(f'WARNING: {sum(with_filled.values()):,} cells the tokenizer keeps have counts in genes whose factors '
              f'were filled in the factor copy or that were never detected in the training cells ({len(genes)} genes, '
              f'e.g. {genes[:10]}): {with_filled}. The tokenizations that read factors give these counts an arbitrary '
              f'rank (recorded in {RECORD_FILE_NAME}).', flush=True)

    # Links or cleaned copies, then the record (last)
    output_folder_path.mkdir(parents=True, exist_ok=True)
    # The record first: without it the folder counts as incomplete (the env file lists no silver files), so a run that
    # stops while the old section files are removed cannot leave a record next to a partial set
    if record_file_path.is_symlink() or record_file_path.exists():
        record_file_path.unlink()
    for path in list(output_folder_path.glob('*.h5ad')) + list(output_folder_path.glob('.*.h5ad.tmp')):
        if path.is_symlink() or path.exists():
            path.unlink()
    for section, file_path in sections.items():
        count = counts[section]
        output_file_path = output_folder_path / f'{section}.h5ad'
        if count['n_stored_zeros_removed']:
            written = write_clean_copy(Path(file_path), output_file_path, args.chunk_entries)
            if written['n_stored_zeros_removed'] != count['n_stored_zeros_removed']:
                raise RuntimeError(f"{file_path} changed while this script ran: {count['n_stored_zeros_removed']} "
                                   f"stored zeros when checked, {written['n_stored_zeros_removed']} when copied.")
            count.update(mode='copy', not_copied=written['not_copied'])
            print(f"{section}: wrote a cleaned copy ({written['n_stored_zeros_removed']:,} stored zeros removed).",
                  flush=True)
        else:
            os.symlink(Path(file_path).resolve(), output_file_path)
            count['mode'] = 'link'
    n_copies = sum(count['mode'] == 'copy' for count in counts.values())
    record = {
        'format': FORMAT,
        'name': args.name,
        'created': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        'batches': list(batches),
        'label_key': args.label_key,
        'plan_file_path': str(Path(args.plan_file_path).resolve()),
        'norm_factor_file_path': str(norm_factor_file_path.resolve()),
        'minicorpus_provenance_file_path': str(provenance_file_path.resolve()),
        'token_dictionary_file_path': str(Path(args.token_dictionary_file_path).resolve()),
        'factor_columns_checked': columns,
        'n_probed_genes': len(probed),
        'filled_genes': filled,
        'reference_test_set': reference,
        'n_sections': len(sections),
        'n_links': len(sections) - n_copies,
        'n_copies': n_copies,
        'n_cells': n_cells,
        'n_stored_zeros_removed': int(sum(count['n_stored_zeros_removed'] for count in counts.values())),
        'n_filled_gene_cells': int(sum(count['n_filled_gene_cells'] for count in counts.values())),
        'sections': {section: {'file': str(Path(file_path).resolve()), **counts[section]}
                     for section, file_path in sections.items()},
    }
    temporary_path = record_file_path.with_name(f'.{RECORD_FILE_NAME}.tmp')
    temporary_path.write_text(json.dumps(record, indent=1))
    os.replace(temporary_path, record_file_path)
    print(f"Wrote {len(sections)} section files ({record['n_links']} links, {n_copies} cleaned copies) and "
          f"{RECORD_FILE_NAME} to {output_folder_path}: {n_cells:,} cells, "
          f"{min(count['n_labels'] for count in counts.values())}-"
          f"{max(count['n_labels'] for count in counts.values())} niche labels per section.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Silver folder of the xhs1022 evaluation set for the mini-corpus '
                                                 'tokenizations.')
    parser.add_argument('--data_directory_path', type=str, required=True, help='DATASETS root (silver/ below it).')
    parser.add_argument('--plan_file_path', type=str, required=True,
                        help='The mini-corpus plan (build_minicorpus.py --minicorpus_plan_file_path).')
    parser.add_argument('--norm_factor_file_path', type=str, required=True,
                        help='The factor file the mini-corpus was tokenized with (its copy with .done).')
    parser.add_argument('--token_dictionary_file_path', type=str, required=True,
                        help='The token dictionary the mini-corpus was tokenized with (TOKEN_DICTIONARY_FILE_PATH).')
    parser.add_argument('--minicorpus_name', type=str, required=True,
                        help='Dataset name of the mini-corpus: its build record <data directory>/silver/<name>/'
                             'minicorpus_provenance.json names the factor copy and the genes whose factors it filled.')
    parser.add_argument('--reference_test_set_file_path', type=str, default='',
                        help='Optional: <run folder>/ep299_xhs1022-55b_1p_test_set.json of a scored corpus row; the '
                             'cells per section (batch_counts) must equal the cells that pass the filter here.')
    parser.add_argument('--name', type=str, default=DEFAULT_NAME, help='Dataset name of the evaluation set.')
    parser.add_argument('--batches', type=str, default='0-19,22-37',
                        help='Batches of dataset 1022 (default: the 36 held-out sections with niche labels).')
    parser.add_argument('--folder_glob', type=str, default='xhs1022-[0-9]*-55b_1p',
                        help='Silver folders of the dataset (below <data directory>/silver).')
    parser.add_argument('--label_key', type=str, default='niche_type', help='Niche label column.')
    parser.add_argument('--chunk_entries', type=int, default=CHUNK_ENTRIES,
                        help='Stored entries of a CSR X read at a time when the sections are checked.')
    parser.add_argument('--overwrite', action='store_true', help='Rebuild the folder.')
    main(parser.parse_args())
