"""
This script checks the held-out evaluation data of the corpus ablation campaign in the corpus layout (one tokenized
dataset that all corpus rows of the manifest read with their configs unchanged; `tokenize_corpus_eval_data.lsf` runs it
before and after tokenizing it with `analysis/tokenization/create_tokenized_dataset.py`), and records what the dataset
was made from. It exits with 1 if a check fails; the coverage reports never fail.

The record of the input files (corpus_ablation_utils.CORPUS_EVAL_PROVENANCE_FILE_NAME, corpus_eval_provenance.json:
TERRA's record holds only settings, so it is the same for any input files tokenized with them): with
`--save_input_md5s FILE` (before the tokenization) the md5 of every label file is written to FILE; with
`--write_provenance FILE` (after it) the label files must still have these md5s, and the record is written into the
dataset as its last file (the md5 of each silver file by file name, of the tokenizer config, token dictionary and factor
file, and the TERRA code version). tokenize_corpus_eval_data.lsf counts a dataset as complete only with it.

Before tokenization (`--config_only`; also part of the full check when `--tokenizer_config_file_path` is given):
- config: the tokenizer config of the evaluation data equals a corpus tokenizer config (`--reference_config_file_path`,
  e.g. cell-graph-tokenizer_xhl1020-1-16b_1p.yaml; all 158 corpus configs have the same tokenization, paths and wandb
  sections) except the experiment name and description (CONFIG_DIFFERENCES) and `include_special_tokens`, which must
  be the value of `--include_special_tokens` (expected_config; default false); its factor file and token dictionary are
  the given ones; create_tokenized_dataset.py writes it to
  `--eval_dataset_path` and reads exactly the label files (every h5ad file below its silver folder);
- every vocabulary gene of the label files has a finite `tie_break_mean` in the corpus factor file (otherwise TERRA's
  tokenizer stops on it);
- (d) gene coverage report: the genes of the label files, how many are in the token dictionary, how many of these were
  never detected in the training split of the corpus (`n_nonzero_cells` 0 in the corpus factor file: their token
  embeddings are untrained in every run) and their share of the detected genes of the held-out cells. A lower bound for
  the 0.1 % campaign: its runs trained only on the subset's cells and read only the top-ranked genes of each segment,
  so genes detected elsewhere in the training split can be untrained too; with `--minicorpus_plan_file_path` and
  `--minicorpus_norm_factor_file_path`, also the genes without a finite positive value in the factor columns the
  mini-corpus tokenizations read (for the later mini-corpus tokenization of the held-out data, rows 68-139).
After tokenization:
- (a) the dataset's tokenizer record (terra_tokenizer_params.json) equals the corpus record (`--corpus_dataset_path`) in
  every key except RECORD_DIFFERENCES (the TERRA version string and file paths, whose sha256 are compared) and
  `include_special_tokens`, which must be the value of `--include_special_tokens` (expected_record): false by default
  (the lung data), so that keeping the metatoken fails instead of using the batch slots that the label files borrow
  from a corpus training dataset; true for data whose silver files carry borrowed untrained held-out slots that only the
  hook of analysis/inference/embed_metatoken_modes.py may keep (the Cervilla data, datasets/
  corpus_eval_cervilla_xc_3p.env; evaluate_ablation_run.py still refuses keep without --allow_keep_metatoken). The
  check includes norm_factor_sha256 and token_dictionary_sha256, which must also be the sha256 of the given factor file
  and token dictionary;
- (b) TERRA's reconcile_tokenizer_params (evaluate_ablation_run.reconcile_with_run, the check of the evaluation) passes
  for packaged corpus runs: `--run_folder_path`, or with `--artifact_folder_path` every trained corpus row of the
  manifest (training_complete), at least the first; the run's data config pointed at the dataset, with its packaged
  norm_factors.csv;
- (c) the dataset's rows are exactly the cells of the label files (same number, same cell ids, no duplicates);
- (d) as above;
- (e) the dataset has its record of the input files, and the silver files it records are the label files as they are
  now (same file names and md5s); otherwise it was tokenized from other silver files (e.g. before prepare_lung_data.py
  was rerun) and must be removed and tokenized again;
- (f) only with `--include_special_tokens true`: the dataset has the assay/species/tissue/gene_panel/batch value columns
  (SPECIAL_TOKEN_COLUMNS); every row has one batch value, and the rows of each section (the batch id of their cell ids)
  have batch_value = token_dictionary['spv_<batch id>'] - subtract (subtract = smallest spv_ token - 2 - the number of
  keys containing 'cls', the tokenizer's offset); the slots of the label files (uns dataset_id and batch) are distinct
  and held out (analysis/data_preparation/heldout_batch_ids.py), and they are the batch ids of the rows.
The full check writes `corpus_eval_check.json` into the dataset folder
(corpus_ablation_utils.CORPUS_EVAL_CHECK_FILE_NAME) only if every check passed, with the md5 of the TERRA record and of
the input record it checked, the md5 of the label files and their size and modification time (`label_files_identity`,
taken before the md5s, so that it never vouches for contents newer than these): the submit script and the evaluation
job evaluate corpus rows only on data that passed since they were tokenized, for the current label files unchanged
since (corpus_ablation_utils.eval_dataset_problem: the same size and modification time, or else the same md5s). A check
file of an earlier pass stays while the full check runs (evaluations that start meanwhile still find it; it is bound to
the records and label files it checked), is replaced atomically if every check passes, and is removed if a check fails
or the check stops with an error (Python exception or Ctrl-C); a check killed before it ends (e.g. SIGKILL at
TERM_MEMLIMIT) leaves it as it was. `--config_only` never touches it.

Usage:
```bash
python check_corpus_eval_dataset.py --eval_dataset_path ... --corpus_dataset_path ... --label_file_paths ... \
    --token_dictionary_file_path ... --norm_factor_file_path ... (--artifact_folder_path ... | --run_folder_path ...) \
    [--tokenizer_config_file_path ... --reference_config_file_path ...] \
    [--config_only | --save_input_md5s FILE | --write_provenance FILE] \
    [--minicorpus_plan_file_path ... --minicorpus_norm_factor_file_path ...] [--include_special_tokens false|true]
```
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ablation_utils import file_md5, file_md5s_by_name
from corpus_ablation_utils import (CORPUS_EVAL_CHECK_FILE_NAME, CORPUS_EVAL_PROVENANCE_FILE_NAME,
                                   TOKENIZER_RECORD_FILE_NAME, label_files_identity, tokenizer_config_dataset_path)

# Record keys that may differ from the corpus record: the TERRA version string (the corpus parts may come from another
# commit with the same tokenizer; concatenate_datasets.py does not compare it either) and file paths (their contents are
# compared by sha256)
RECORD_DIFFERENCES = ("terra_version", "norm_factor_file_path", "pf_targets_file_path")
# Record keys that differ from the corpus record by design, with the value the evaluation data must have (the default,
# --include_special_tokens false; expected_record gives the value of the option)
EXPECTED_RECORD = {"include_special_tokens": False}
# Config keys (section, key) that may differ from the corpus tokenizer config, and those with a required value (the
# default; expected_config)
CONFIG_DIFFERENCES = (("experiment", "experiment_name"), ("experiment", "experiment_description"))
EXPECTED_CONFIG = {("tokenization", "include_special_tokens"): False}
TIE_BREAK_COLUMN = "tie_break_mean"
# Check (f), with --include_special_tokens true: the special token columns the tokenizer writes
SPECIAL_TOKEN_COLUMNS = ("assay_value", "species_value", "tissue_value", "gene_panel_value", "batch_value")


def expected_record(include_special_tokens: bool = False) -> dict:
    """EXPECTED_RECORD with include_special_tokens as given (--include_special_tokens)."""
    return {**EXPECTED_RECORD, "include_special_tokens": bool(include_special_tokens)}


def expected_config(include_special_tokens: bool = False) -> dict:
    """EXPECTED_CONFIG with include_special_tokens as given (--include_special_tokens)."""
    return {**EXPECTED_CONFIG, ("tokenization", "include_special_tokens"): bool(include_special_tokens)}


class Checks:
    """Collects the results of the checks; `failed` is True after any failure."""

    def __init__(self):
        self.failed = False

    def result(self, name: str, problems: list, passed_message: str):
        if problems:
            self.failed = True
            print(f"FAIL {name}:\n  " + "\n  ".join(problems), flush=True)
        else:
            print(f"PASS {name}: {passed_message}", flush=True)


def file_sha256(file_path: Path | str) -> str:
    digest = hashlib.sha256()
    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(1 << 23), b""):
            digest.update(block)
    return digest.hexdigest()


def flat_sections(config: dict) -> dict:
    """{(section, key): value} of a tokenizer config."""
    return {(section, key): value for section, values in config.items() for key, value in (values or {}).items()}


def config_problems(config_file_path: Path, reference_config_file_path: Path, eval_dataset_path: Path,
                    norm_factor_file_path: Path, token_dictionary_file_path: Path, label_file_paths: list,
                    include_special_tokens: bool = False) -> list:
    """Differences of the evaluation data's tokenizer config from the corpus config and the given paths; the files the
    tokenizer would read (every h5ad file below <data directory>/silver/<experiment name>) must be the label files."""
    config = yaml.safe_load(open(config_file_path))
    reference = yaml.safe_load(open(reference_config_file_path))
    values, reference_values = flat_sections(config), flat_sections(reference)
    expected = expected_config(include_special_tokens)
    problems = []
    for key in sorted(set(values) | set(reference_values)):
        if key in CONFIG_DIFFERENCES:
            continue
        if key in expected:
            if values.get(key, "<absent>") != expected[key]:
                problems.append(f"{key[0]}.{key[1]} is {values.get(key, '<absent>')!r}, must be {expected[key]!r}")
            continue
        if values.get(key, "<absent>") != reference_values.get(key, "<absent>"):
            problems.append(f"{key[0]}.{key[1]} is {values.get(key, '<absent>')!r}, the corpus config "
                            f"({reference_config_file_path.name}) has {reference_values.get(key, '<absent>')!r}")
    derived = tokenizer_config_dataset_path(config)
    if derived != eval_dataset_path:
        problems.append(f"create_tokenized_dataset.py would write {derived}, not --eval_dataset_path "
                        f"{eval_dataset_path}")
    for key, given in [("norm_factor_file_path", norm_factor_file_path),
                       ("token_dictionary_file_path", token_dictionary_file_path)]:
        if Path(config["paths"][key]) != given:
            problems.append(f"paths.{key} is {config['paths'][key]}, not {given}")
    silver_folder_path = (Path(config["paths"]["data_directory_path"]) / "silver"
                          / config["experiment"]["experiment_name"])
    tokenizer_inputs = sorted(str(path.resolve()) for path in silver_folder_path.glob("**/*.h5ad"))
    if tokenizer_inputs != sorted(str(Path(path).resolve()) for path in label_file_paths):
        problems.append(f"the tokenizer would read {tokenizer_inputs} (every h5ad file below {silver_folder_path}), "
                        f"not exactly the label files {sorted(label_file_paths)}")
    return problems


def read_label_files(label_file_paths: list) -> list:
    """Per label file: its cell ids, Ensembl id per gene and number of cells in which each gene is detected."""
    import anndata as ad
    import scipy.sparse as sp

    files = []
    for file_path in label_file_paths:
        adata = ad.read_h5ad(file_path)
        if "cell_id" not in adata.obs or "ensembl_id" not in adata.var:
            raise KeyError(f"{file_path} needs obs['cell_id'] and var['ensembl_id'] (silver file).")
        X = sp.csr_matrix(adata.X)
        files.append({"file": str(file_path), "cell_ids": adata.obs["cell_id"].astype(str).to_numpy(),
                      "genes": pd.DataFrame({"ensembl_id": adata.var["ensembl_id"].astype(str).to_numpy(),
                                             "symbol": adata.var_names.astype(str),
                                             "n_detected": np.asarray((X > 0).sum(axis=0)).ravel()}),
                      "batch_id": (f"{adata.uns['dataset_id']}_{adata.uns['batch']}"
                                   if "dataset_id" in adata.uns and "batch" in adata.uns else None)})
        print(f"{file_path}: {adata.n_obs} cells, {adata.n_vars} genes.", flush=True)
    return files


def gene_table(files: list, token_dict: dict, norm_factor_df: pd.DataFrame) -> pd.DataFrame:
    """One row per gene of the label files: symbol, detected cells in all files, in the vocabulary, corpus factors."""
    genes = pd.concat([file["genes"] for file in files]).groupby("ensembl_id", sort=True).agg(
        symbol=("symbol", "first"), n_detected=("n_detected", "sum"))
    genes["in_vocabulary"] = [token_dict.get(gene_id) is not None for gene_id in genes.index]
    first_rows = norm_factor_df.drop_duplicates("gene_id").set_index("gene_id")
    genes["has_factor_row"] = genes.index.isin(first_rows.index)
    for column in ["n_nonzero_cells", TIE_BREAK_COLUMN]:
        values = first_rows[column] if column in first_rows else pd.Series(dtype=float)
        genes[column] = pd.to_numeric(values.reindex(genes.index), errors="coerce").to_numpy(dtype=np.float64)
    return genes


def tie_break_problems(genes: pd.DataFrame) -> list:
    """Vocabulary genes without a finite tie_break_mean (TERRA's tokenizer stops on them)."""
    vocabulary = genes[genes["in_vocabulary"]]
    bad = vocabulary[~np.isfinite(vocabulary[TIE_BREAK_COLUMN].to_numpy())]
    if not len(bad):
        return []
    return [f"{len(bad)} vocabulary genes of the label files have no finite {TIE_BREAK_COLUMN} in the corpus factor "
            f"file: {', '.join(f'{symbol} ({gene_id})' for gene_id, symbol in bad['symbol'].items())}"]


def coverage_report(genes: pd.DataFrame, n_files: int):
    """(d): genes, vocabulary, genes never detected in the training split of the corpus (untrained token embeddings; a
    lower bound for the subset campaign)."""
    vocabulary = genes[genes["in_vocabulary"]]
    untrained = vocabulary[~(vocabulary["n_nonzero_cells"].fillna(0) > 0)]
    detected = vocabulary["n_detected"].sum()
    share = untrained["n_detected"].sum() / detected if detected else float("nan")
    print(f"REPORT gene coverage: {len(genes)} genes in the {n_files} label files; {len(vocabulary)} in the token "
          f"dictionary (tokenized), {len(genes) - len(vocabulary)} not (dropped by the tokenizer); "
          f"{len(untrained)} of the tokenized genes were never detected in the training split of the corpus "
          f"(n_nonzero_cells 0 or no factor row: untrained token embeddings in every run; a lower bound for the 0.1 % "
          f"campaign, whose runs trained only on the subset's cells and their top-ranked genes), {share:.2%} of the "
          f"detected (cell, gene) entries of the tokenized genes in the held-out cells.", flush=True)
    for gene_id, gene in untrained.iterrows():
        print(f"  untrained: {gene['symbol']} ({gene_id}): detected in {int(gene['n_detected'])} held-out cells",
              flush=True)


def minicorpus_factor_report(genes: pd.DataFrame, plan_file_path: Path, norm_factor_file_path: Path):
    """Genes of the label files without a finite positive value in the factor columns of the mini-corpus plan."""
    from ablation_utils import load_plan
    from build_minicorpus import check_factors, needed_factor_columns

    tokenizations, _ = load_plan(plan_file_path)
    columns = needed_factor_columns(tokenizations)
    without_row, invalid = check_factors(pd.read_csv(norm_factor_file_path), set(genes.index), columns)
    detected = set(genes.index[genes["n_detected"] > 0])
    print(f"REPORT mini-corpus factors ({norm_factor_file_path}; columns {columns} of {plan_file_path.name}): "
          f"{len(without_row)} genes of the label files without a factor row (the factor normalizations of the "
          f"mini-corpus tokenizations stop on them), {len(set(without_row) & detected)} of them detected in held-out "
          f"cells; per column, genes without a finite positive value (NaN values in those arms): "
          f"{ {column: len(gene_ids) for column, gene_ids in invalid.items()} or 'none'}.", flush=True)
    for gene_id in without_row:
        print(f"  no factor row: {genes.loc[gene_id, 'symbol']} ({gene_id})", flush=True)
    for column, gene_ids in invalid.items():
        print(f"  no finite positive {column}: "
              + ", ".join(f"{genes.loc[gene_id, 'symbol']} ({gene_id}"
                          f"{', detected in held-out cells' if gene_id in detected else ''})" for gene_id in gene_ids),
              flush=True)


def record_problems(eval_record: dict, corpus_record: dict, norm_factor_file_path: Path,
                    token_dictionary_file_path: Path, include_special_tokens: bool = False) -> list:
    """(a): differences of the evaluation data's record from the corpus record and the given files."""
    expected = expected_record(include_special_tokens)
    problems = []
    for key in sorted(set(eval_record) | set(corpus_record)):
        if key in RECORD_DIFFERENCES:
            continue
        if key in expected:
            if eval_record.get(key, "<absent>") != expected[key]:
                problems.append(f"{key} is {eval_record.get(key, '<absent>')!r}, must be {expected[key]!r}")
            continue
        if eval_record.get(key, "<absent>") != corpus_record.get(key, "<absent>"):
            problems.append(f"{key}: evaluation data {eval_record.get(key, '<absent>')!r}, corpus "
                            f"{corpus_record.get(key, '<absent>')!r}")
    for key, file_path in [("norm_factor_sha256", norm_factor_file_path),
                           ("token_dictionary_sha256", token_dictionary_file_path)]:
        if eval_record.get(key) != file_sha256(file_path):
            problems.append(f"{key} of the evaluation data is not the sha256 of {file_path}")
    return problems


def trained_corpus_runs(artifact_folder_path: Path) -> list:
    """Run folders of the manifest's corpus rows that finished training (training_complete), in manifest order."""
    with open(artifact_folder_path / "manifest.tsv") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    return [Path(row["run_folder_path"]) for row in rows
            if row["source"] == "corpus" and (Path(row["run_folder_path"]) / "training_complete").exists()]


def run_problems(run_folder_paths: list, eval_dataset_path: Path) -> tuple[list, list]:
    """(b): reconcile_with_run of each packaged run against the dataset; returns the problems and the layouts read."""
    from evaluate_ablation_run import reconcile_with_run

    problems, layouts = [], []
    for run_folder_path in run_folder_paths:
        config_file_path = run_folder_path / "model_config.yaml"
        if not config_file_path.exists():
            problems.append(f"{run_folder_path} is not packaged (no model_config.yaml)")
            continue
        model_config = yaml.safe_load(open(config_file_path))
        try:
            reconcile_with_run(run_folder_path, model_config, eval_dataset_path)
        except (ValueError, FileNotFoundError) as error:
            problems.append(f"{run_folder_path.name}: {error}")
            continue
        data = model_config["data"]
        layouts.append(f"{run_folder_path.name}: {data['n_segments']} x {data['seq_len_cell']}")
    return problems, layouts


def cell_problems(eval_dataset_path: Path, files: list) -> tuple[list, int]:
    """(c): the dataset's cell ids against those of the label files."""
    from datasets import load_from_disk

    dataset_ids = load_from_disk(str(eval_dataset_path)).data.column("cell_id").to_pylist()
    label_ids = np.concatenate([file["cell_ids"] for file in files])
    problems = []
    for name, ids in [("dataset", dataset_ids), ("label files", label_ids)]:
        n_duplicated = len(ids) - len(set(ids))
        if n_duplicated:
            problems.append(f"{n_duplicated} cell ids occur more than once in the {name}")
    dataset_set, label_set = set(map(str, dataset_ids)), set(map(str, label_ids))
    if len(dataset_ids) != len(label_ids):
        problems.append(f"{len(dataset_ids)} rows, but {len(label_ids)} cells in the label files")
    only_dataset, only_labels = sorted(dataset_set - label_set), sorted(label_set - dataset_set)
    if only_dataset:
        problems.append(f"{len(only_dataset)} rows are not cells of the label files, e.g. {only_dataset[:5]}")
    if only_labels:
        problems.append(f"{len(only_labels)} cells of the label files are not rows of the dataset (e.g. removed by the "
                        f"tokenizer's filter_pass), e.g. {only_labels[:5]}")
    return problems, len(dataset_ids)


def special_value_subtract(token_dict: dict) -> int:
    """The tokenizer's offset of the special values (CellBaseTokenizer._special_token_values): the smallest spv_ token
    - 2 (<pad> and the zero count embedding) - the number of keys containing 'cls'."""
    spv_ids = [token_id for key, token_id in token_dict.items() if str(key).startswith("spv_")]
    return min(spv_ids) - 2 - sum(1 for key in token_dict if "cls" in str(key))


def held_out_batch_ids() -> set:
    """The validation and test batch ids of the corpus (analysis/data_preparation/heldout_batch_ids.py)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data_preparation"))
    from heldout_batch_ids import TEST_BATCH_IDS, VAL_BATCH_IDS

    return set(VAL_BATCH_IDS) | set(TEST_BATCH_IDS)


def special_token_problems(eval_dataset_path: Path, files: list, token_dict: dict) -> tuple[list, dict]:
    """(f), with --include_special_tokens true: the special token columns, the batch value of each section's rows
    against the token dictionary, and the slots of the label files (distinct, held out, the batch ids of the rows).
    Returns the problems and the batch values found per batch id."""
    import pyarrow.compute as pc
    from datasets import load_from_disk

    features = json.loads((eval_dataset_path / "dataset_info.json").read_text())["features"]
    missing = [column for column in SPECIAL_TOKEN_COLUMNS if column not in features]
    if missing:
        return [f"the dataset lacks the special token columns {missing}"], {}
    table = load_from_disk(str(eval_dataset_path)).data
    column = table.column("batch_value")
    lengths = np.asarray(pc.list_value_length(column).to_numpy(zero_copy_only=False))
    if (lengths != 1).any():
        return [f"{int((lengths != 1).sum())} rows do not hold exactly one batch value"], {}
    values = np.asarray(pc.list_flatten(column).to_numpy(zero_copy_only=False))
    batch_ids = np.array([str(cell_id).rsplit("_", 1)[0] for cell_id in table.column("cell_id").to_pylist()])
    subtract = special_value_subtract(token_dict)
    problems, found = [], {}
    for batch_id in np.unique(batch_ids):
        stored = sorted(int(value) for value in np.unique(values[batch_ids == batch_id]))
        found[str(batch_id)] = stored
        key = f"spv_{batch_id}"
        if key not in token_dict:
            problems.append(f"{batch_id}: {key} is not in the token dictionary")
        elif stored != [token_dict[key] - subtract]:
            problems.append(f"{batch_id}: batch_value {stored}, expected {key} - {subtract} = "
                            f"{token_dict[key] - subtract}")
    slots = [file["batch_id"] for file in files]
    if None in slots:
        problems.append(f"label files without uns dataset_id/batch: "
                        f"{[file['file'] for file in files if file['batch_id'] is None]}")
    duplicated = sorted({slot for slot in slots if slots.count(slot) > 1})
    if duplicated:
        problems.append(f"label files share batch slots: {duplicated}")
    try:
        held_out = held_out_batch_ids()
        not_held_out = sorted(slot for slot in set(slots) - {None} if slot not in held_out)
        if not_held_out:
            problems.append(f"slots of corpus training sections (not in heldout_batch_ids.py): {not_held_out}")
    except ImportError as error:
        problems.append(f"heldout_batch_ids.py cannot be imported (export analysis/data_preparation): {error}")
    if set(found) != set(slots) - {None}:
        problems.append(f"the batch ids of the rows {sorted(found)} are not the slots of the label files "
                        f"{sorted(set(slots) - {None})}")
    return problems, found


def write_json(file_path: Path, values: dict):
    """`values` as JSON, written atomically (temporary file in the same folder, then renamed)."""
    temporary_file_path = file_path.with_name(f".{file_path.name}.tmp")
    temporary_file_path.write_text(json.dumps(values, indent=1))
    temporary_file_path.replace(file_path)


def save_input_md5s(label_file_paths: list, output_file_path: Path):
    """--save_input_md5s, before the tokenization: the md5 of every label file (the silver files the tokenizer reads,
    by file name)."""
    md5s = file_md5s_by_name(label_file_paths)
    output_file_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_file_path, md5s)
    print(f"Saved the md5 of the {len(md5s)} label files (the tokenizer's input files) to {output_file_path}.",
          flush=True)


def write_provenance(eval_dataset_path: Path, saved_md5s_file_path: Path, label_file_paths: list,
                     tokenizer_config_file_path: Path, token_dictionary_file_path: Path,
                     norm_factor_file_path: Path) -> bool:
    """
    --write_provenance, after the tokenization: if the dataset is complete (TERRA's record) and the label files still
    have the md5s saved before it, CORPUS_EVAL_PROVENANCE_FILE_NAME (what the dataset was made from) is written into the
    dataset as its last file. Returns whether it was written.
    """
    from ablation_utils import get_code_version

    saved = json.loads(saved_md5s_file_path.read_text())
    current = file_md5s_by_name(label_file_paths)
    if not (eval_dataset_path / TOKENIZER_RECORD_FILE_NAME).is_file():
        print(f"FAIL input record: {eval_dataset_path} has no {TOKENIZER_RECORD_FILE_NAME} (the tokenization did not "
              f"finish); remove it and resubmit.", flush=True)
        return False
    if saved != current:
        print(f"FAIL input record: the label files changed during the tokenization (md5 before {saved}, now "
              f"{current}); remove {eval_dataset_path} and resubmit once they are final.", flush=True)
        return False
    provenance = {"silver_file_md5s": current,
                  "tokenizer_config_md5": file_md5(tokenizer_config_file_path),
                  "code_version": get_code_version(),
                  "token_dictionary_md5": file_md5(token_dictionary_file_path),
                  "norm_factor_md5": file_md5(norm_factor_file_path)}
    write_json(eval_dataset_path / CORPUS_EVAL_PROVENANCE_FILE_NAME, provenance)
    print(f"Recorded the input files of {eval_dataset_path} ({len(current)} silver files, code "
          f"{provenance['code_version']}) in {CORPUS_EVAL_PROVENANCE_FILE_NAME}.", flush=True)
    return True


def input_problems(eval_dataset_path: Path, label_md5s: dict) -> list:
    """(e): the dataset's record of its input files must exist and record exactly the label files (names, md5s)."""
    provenance_file_path = eval_dataset_path / CORPUS_EVAL_PROVENANCE_FILE_NAME
    if not provenance_file_path.is_file():
        return [f"{eval_dataset_path} has no {CORPUS_EVAL_PROVENANCE_FILE_NAME} (tokenize_corpus_eval_data.lsf writes "
                f"it last): not tokenized completely by it; remove the dataset and resubmit (FARM_corpus_eval.md, "
                f"section 1)"]
    recorded = json.loads(provenance_file_path.read_text()).get("silver_file_md5s") or {}
    if recorded == label_md5s:
        return []
    changed = sorted(name for name in set(recorded) & set(label_md5s) if recorded[name] != label_md5s[name])
    return [f"the dataset was tokenized from other silver files than the label files as they are now (changed since: "
            f"{changed or 'none'}; only in the dataset: {sorted(set(recorded) - set(label_md5s)) or 'none'}; only in "
            f"the label files: {sorted(set(label_md5s) - set(recorded)) or 'none'}), e.g. after prepare_lung_data.py "
            f"was rerun: remove the dataset and resubmit (FARM_corpus_eval.md, section 1)"]


def write_check_file(eval_dataset_path: Path, corpus_record_file_path: Path, files: list, n_rows: int,
                     run_folder_paths: list, label_md5s: dict, label_identity: dict,
                     include_special_tokens: bool = False):
    """CORPUS_EVAL_CHECK_FILE_NAME in the dataset folder, replaced atomically: what passed the checks (the md5 of the
    TERRA record and of the input record it checked, the label files' md5s and their size and modification time as
    taken before the md5s, `label_identity`, and the --include_special_tokens setting the data passed with)."""
    label_file_paths = [file["file"] for file in files]
    check = {"record_md5": hashlib.md5((eval_dataset_path / TOKENIZER_RECORD_FILE_NAME).read_bytes()).hexdigest(),
             "provenance_md5": hashlib.md5((eval_dataset_path / CORPUS_EVAL_PROVENANCE_FILE_NAME).read_bytes())
             .hexdigest(),
             "corpus_record": str(corpus_record_file_path),
             "corpus_record_md5": hashlib.md5(corpus_record_file_path.read_bytes()).hexdigest(),
             "label_file_paths": label_file_paths,
             "silver_file_md5s": label_md5s,
             "label_files": label_identity,
             "n_rows": n_rows,
             "runs_checked": [str(path) for path in run_folder_paths],
             "include_special_tokens": bool(include_special_tokens),
             "checked_at": datetime.datetime.now().isoformat(timespec="seconds")}
    check_file_path = eval_dataset_path / CORPUS_EVAL_CHECK_FILE_NAME
    write_json(check_file_path, check)
    print(f"Wrote {check_file_path}.", flush=True)


def main(args):
    eval_dataset_path = Path(args.eval_dataset_path)
    if args.save_input_md5s:
        save_input_md5s(args.label_file_paths, Path(args.save_input_md5s))
        return
    if args.write_provenance:
        if not write_provenance(eval_dataset_path, Path(args.write_provenance), args.label_file_paths,
                                Path(args.tokenizer_config_file_path), Path(args.token_dictionary_file_path),
                                Path(args.norm_factor_file_path)):
            sys.exit(1)
        return
    if args.config_only:
        # Before tokenization: the dataset and its check file are left as they are
        if run_checks(args) is None:
            print("FAIL: the evaluation data do not pass the checks above.", flush=True)
            sys.exit(1)
        print("PASS: configuration and factors checked.", flush=True)
        return
    # The check file of an earlier pass stays while the checks run (evaluations that start meanwhile still find it; it
    # is bound to the records and label files it checked); it is replaced atomically if every check passes, and removed
    # if one fails or the check stops with an error (a killed check leaves it as it was)
    check_file_path = eval_dataset_path / CORPUS_EVAL_CHECK_FILE_NAME
    try:
        passed = run_checks(args)
        if passed is None:
            check_file_path.unlink(missing_ok=True)
            print("FAIL: the evaluation data do not pass the checks above.", flush=True)
            sys.exit(1)
        write_check_file(eval_dataset_path, **passed)
    except BaseException:
        check_file_path.unlink(missing_ok=True)
        raise
    print(f"PASS: {eval_dataset_path} checked.", flush=True)


def special_tokens_flag(args) -> bool:
    """--include_special_tokens as a bool (false when absent, e.g. a Namespace built by a test)."""
    return str(getattr(args, "include_special_tokens", "false")).lower() == "true"


def run_checks(args) -> dict | None:
    """
    The checks of the module docstring in its order (with --config_only those before tokenization), with their PASS,
    FAIL and REPORT lines. Returns None if one failed, else what write_check_file records ({} with --config_only).
    """
    eval_dataset_path = Path(args.eval_dataset_path)
    norm_factor_file_path = Path(args.norm_factor_file_path)
    token_dictionary_file_path = Path(args.token_dictionary_file_path)
    include_special_tokens = special_tokens_flag(args)
    special = str(include_special_tokens).lower()
    checks = Checks()
    if args.tokenizer_config_file_path:
        checks.result("config", config_problems(Path(args.tokenizer_config_file_path),
                                                Path(args.reference_config_file_path), eval_dataset_path,
                                                norm_factor_file_path, token_dictionary_file_path,
                                                args.label_file_paths, include_special_tokens),
                      f"{args.tokenizer_config_file_path} has the tokenization of the corpus config "
                      f"{Path(args.reference_config_file_path).name} (experiment name and description differ, "
                      f"include_special_tokens {special}) and writes {eval_dataset_path}")
    files = read_label_files(args.label_file_paths)
    with open(token_dictionary_file_path, "rb") as file:
        token_dict = pickle.load(file)
    genes = gene_table(files, token_dict, pd.read_csv(norm_factor_file_path))
    checks.result("tie-break factors", tie_break_problems(genes),
                  f"every vocabulary gene of the label files has a finite {TIE_BREAK_COLUMN}")
    coverage_report(genes, len(files))
    if args.minicorpus_plan_file_path:
        minicorpus_factor_report(genes, Path(args.minicorpus_plan_file_path),
                                 Path(args.minicorpus_norm_factor_file_path))
    if args.config_only:
        return None if checks.failed else {}

    record_file_path = eval_dataset_path / TOKENIZER_RECORD_FILE_NAME
    corpus_record_file_path = Path(args.corpus_dataset_path) / TOKENIZER_RECORD_FILE_NAME
    run_folder_paths = []
    if not record_file_path.exists() or not corpus_record_file_path.exists():
        checks.result("(a) tokenizer record", [f"{path} does not exist" for path in
                                               [record_file_path, corpus_record_file_path] if not path.exists()],
                      "")
    else:
        eval_record = json.loads(record_file_path.read_text())
        checks.result("(a) tokenizer record",
                      record_problems(eval_record, json.loads(corpus_record_file_path.read_text()),
                                      norm_factor_file_path, token_dictionary_file_path, include_special_tokens),
                      f"equal to the corpus record {corpus_record_file_path} except "
                      f"{', '.join(RECORD_DIFFERENCES)} and include_special_tokens {special} (norm factors and "
                      f"token dictionary by sha256)")
        if args.run_folder_path:
            run_folder_paths = [Path(args.run_folder_path)]
        else:
            run_folder_paths = trained_corpus_runs(Path(args.artifact_folder_path))
        if run_folder_paths:
            problems, layouts = run_problems(run_folder_paths, eval_dataset_path)
        else:
            problems = [f"no corpus row of {args.artifact_folder_path}/manifest.tsv has finished training "
                        f"(training_complete); rerun the check with --run_folder_path or later"]
            layouts = []
        checks.result("(b) reconcile_tokenizer_params", problems,
                      f"the configs of {len(layouts)} packaged corpus runs fit the dataset ({'; '.join(layouts)})")
    if (eval_dataset_path / "dataset_info.json").exists():
        problems, n_rows = cell_problems(eval_dataset_path, files)
    else:
        problems, n_rows = [f"{eval_dataset_path} is not a saved dataset (no dataset_info.json)"], 0
    checks.result("(c) cells", problems,
                  f"{n_rows} rows, exactly the cells of the {len(files)} label files")
    # Size and modification time first, then the md5s: the check file never vouches for contents newer than the md5s it
    # records (a label file rewritten during the check differs from the recorded size or time, so the readiness test
    # compares its md5 again)
    label_identity = label_files_identity(args.label_file_paths)
    label_md5s = file_md5s_by_name(args.label_file_paths)
    checks.result("(e) input files", input_problems(eval_dataset_path, label_md5s),
                  f"{CORPUS_EVAL_PROVENANCE_FILE_NAME} records the {len(label_md5s)} label files as they are now (md5)")
    if include_special_tokens:
        if (eval_dataset_path / "dataset_info.json").exists():
            problems, found = special_token_problems(eval_dataset_path, files, token_dict)
        else:
            problems, found = [f"{eval_dataset_path} is not a saved dataset (no dataset_info.json)"], {}
        checks.result("(f) special token values", problems,
                      f"the {len(SPECIAL_TOKEN_COLUMNS)} special token columns; batch values "
                      f"{ {batch_id: values[0] for batch_id, values in found.items()} } = the token dictionary's "
                      f"(subtract {special_value_subtract(token_dict)}); the {len(found)} slots held out and distinct")
    if checks.failed:
        return None
    return {"corpus_record_file_path": corpus_record_file_path, "files": files, "n_rows": n_rows,
            "run_folder_paths": run_folder_paths, "label_md5s": label_md5s, "label_identity": label_identity,
            "include_special_tokens": include_special_tokens}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Processing command line arguments...')
    parser.add_argument('--eval_dataset_path', type=str, required=True,
                        help='The evaluation data in the corpus layout (EVAL_CORPUS_DATASET_PATH).')
    parser.add_argument('--corpus_dataset_path', type=str, required=True,
                        help='The tokenized corpus whose record the evaluation data must have (CORPUS_DATASET_PATH).')
    parser.add_argument('--label_file_paths', type=str, nargs='+', required=True,
                        help='Label (silver) files of the evaluation data, one per section (LABEL_FILE_PATHS).')
    parser.add_argument('--token_dictionary_file_path', type=str, required=True, help='Human token dictionary.')
    parser.add_argument('--norm_factor_file_path', type=str, required=True,
                        help='Norm factors of the corpus training split (NORM_FACTOR_FILE_PATH of the campaign).')
    runs = parser.add_mutually_exclusive_group(required=True)
    runs.add_argument('--artifact_folder_path', type=str,
                      help='Campaign folder: check (b) for every trained corpus row of its manifest.')
    runs.add_argument('--run_folder_path', type=str, help='One packaged corpus run for check (b).')
    parser.add_argument('--tokenizer_config_file_path', type=str, default=None,
                        help='Tokenizer config of the evaluation data (checked against --reference_config_file_path).')
    parser.add_argument('--reference_config_file_path', type=str, default=None,
                        help='A tokenizer config of the corpus, e.g. cell-graph-tokenizer_xhl1020-1-16b_1p.yaml.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--config_only', action='store_true',
                      help='Before tokenization: only the config, the tie-break factors and the coverage reports.')
    mode.add_argument('--save_input_md5s', type=str, default=None,
                      help='Before tokenization: only write the md5 of every label file to this JSON file.')
    mode.add_argument('--write_provenance', type=str, default=None,
                      help='After tokenization: only write the record of the input files into the dataset, if the '
                           'label files still have the md5s of this JSON file (--save_input_md5s); needs '
                           '--tokenizer_config_file_path.')
    parser.add_argument('--minicorpus_plan_file_path', type=str, default=None,
                        help='Optional report: the mini-corpus plan (factor columns of its tokenizations).')
    parser.add_argument('--minicorpus_norm_factor_file_path', type=str, default=None,
                        help='Optional report: the mini-corpus factor copy.')
    parser.add_argument('--include_special_tokens', type=str, choices=["false", "true"], default="false",
                        help='The include_special_tokens the config and record must have (EVAL_INCLUDE_SPECIAL_TOKENS); '
                             'true adds check (f) of the special token values (the Cervilla data).')
    args = parser.parse_args()
    if bool(args.tokenizer_config_file_path) != bool(args.reference_config_file_path):
        parser.error('--tokenizer_config_file_path and --reference_config_file_path go together.')
    if args.config_only and not args.tokenizer_config_file_path:
        parser.error('--config_only needs --tokenizer_config_file_path and --reference_config_file_path.')
    if args.write_provenance and not args.tokenizer_config_file_path:
        parser.error('--write_provenance needs --tokenizer_config_file_path (its md5 is recorded).')
    if bool(args.minicorpus_plan_file_path) != bool(args.minicorpus_norm_factor_file_path):
        parser.error('--minicorpus_plan_file_path and --minicorpus_norm_factor_file_path go together.')

    main(args)
