"""
Shared definitions of the corpus ablation campaign (`generate_corpus_ablation_runs.py`, the mini-corpus of the
variants the tokenized corpus does not hold: `build_minicorpus.py`, `write_minicorpus_index_splits.py`,
`check_minicorpus.py`): which variants read the tokenized TERRA-96M corpus and in which layout, how the other
tokenizations and the mini-corpus files are named, and where their index-cell splits are. For the evaluation of the
campaign on labelled held-out data (`submit_corpus_evaluation_array.sh`, `evaluate_corpus_ablation_array.lsf`,
`summarize_corpus_evaluation.py`, `check_corpus_eval_dataset.py`): which tokenized dataset of the held-out data each
manifest row is evaluated on (`eval_dataset_path`, the one rule all of them use).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
from pathlib import Path

import yaml

from ablation_utils import (NORM_METHOD_KEYS, NUM_SHARDS, PROVENANCE_FILE_NAME, file_md5s_by_name,
                            get_tokenized_dataset_path, load_plan)

# Tokenizations of the plan that the tokenized corpus (16 neighbours x 512 ranked genes per row) holds, as the number of
# genes per cell the model reads (seq_len_cell); every one reads the cell and its N_SEGMENTS - 1 nearest neighbours.
CORPUS_SEQ_LEN_CELL = {"base": 64, "seq_len_16": 16, "seq_len_32": 32, "seq_len_128": 128, "seq_len_256": 256}
N_SEGMENTS = 11
# The data keys of the corpus model config that describe the corpus and its tokenization (copied into every corpus run
# config; `${TERRA_DATA_DIR}` is replaced by the data directory)
CORPUS_DATA_KEYS = ["dataset_name", "tokenizer_type", "model_input_size", "n_neighs", "tokenized_seq_len_cell",
                    "truncate_neighbors", "rank_cell_norm_method", "rank_gene_norm_method", "rank_count_norm_method",
                    "count_cell_norm_method", "count_gene_norm_method", "count_count_norm_method", "stable_rank_ties",
                    "rank_tie_break_norm_factor", "eliminate_stored_zeros", "pad_empty_neighbors",
                    "zero_expr_from_raw_counts", "gcrd_basis_target_read_depth", "gcrd_target_read_depth_per_gene",
                    "seurat_loess_span", "raw_data_folder_path", "tokenized_data_folder_path", "val_batch_ids",
                    "test_batch_ids"]
# Rank ties of the mini-corpus tokenizations are broken by the column the corpus was tokenized with, so that their
# ranked genes follow the same rule as the corpus runs' (the plan's datasets use the dataset's own `mean`)
CORPUS_TIE_BREAK_NORM_FACTOR = "tie_break_mean"
INDEX_SPLIT_SUFFIX = "_precomputed_split_index_cells.pkl"
SOURCES = ("corpus", "minicorpus")
# The mini-corpus (build_minicorpus.py): one silver file per section (per source file of a section stored in several
# silver files) with its index cells (obs column MINICORPUS_INDEX_COLUMN) and their nearest neighbours, the table of
# the index cells and the build record (written last), all in <data directory>/silver/<mini-corpus name>/
MINICORPUS_INDEX_COLUMN = "minicorpus_index"
MINICORPUS_INDEX_FILE_NAME = "minicorpus_index_cells.tsv"
MINICORPUS_PROVENANCE_FILE_NAME = "minicorpus_provenance.json"
# Gene-corrected read depth constants (a, b) of the corpus norm factors: compute_cohort_norm_factors.py computed the
# gene_corrected_read_depth_* columns of hst_corpus_110m_train_norm_factors.csv with its defaults (its .lsf passes
# none), norm_factors.GCRD_CONSTANTS["terra_110m"]. The mini-corpus is tokenized with them (GCRD_CONSTANTS of its env
# file), so that the tokenizer's gcrd normalization matches the factors it divides by.
CORPUS_GCRD_CONSTANTS = (151.1754621380761, 0.04705053555567159)
# The corpus layout as its tokenizer configs (config/cell-graph-tokenizer/cell-graph-tokenizer_<corpus dataset>.yaml)
# write it with create_tokenized_dataset.py: 16 neighbours x 512 ranked genes per row (model_input_size 8704), ranks of
# raw counts, shifted-log values; dataset names <dataset>_32_None_None_None_None_None_shifted_log_knn_16_8704 without
# option suffixes (the concatenated corpus is named so, with dataset hst_corpus_110m)
CORPUS_LAYOUT = {"tokenizer": "cell-graph-tokenizer", "n_neighs": 16, "model_input_size": 8704,
                 **dict.fromkeys(NORM_METHOD_KEYS), "count_count_norm_method": "shifted_log"}
# TERRA's record of the tokenizer settings, written last into a tokenized dataset (terra.tokenizers.params
# TOKENIZER_PARAMS_FILE): a dataset folder without it is incomplete. It holds only settings and the sha256 of the factor
# file and token dictionary, so it is the same for any input files tokenized with the same settings
TOKENIZER_RECORD_FILE_NAME = "terra_tokenizer_params.json"
# What the held-out data in the corpus layout were made from, written into the dataset by tokenize_corpus_eval_data.lsf
# (check_corpus_eval_dataset.py --write_provenance) after TERRA's record, as the last file: the md5 of each silver file
# (by file name, as ablation_provenance.json of tokenize_dataset.py records them; hashed before the tokenization and
# unchanged after it), of the tokenizer config, token dictionary and factor file, and the TERRA code version. A dataset
# folder without it is incomplete
CORPUS_EVAL_PROVENANCE_FILE_NAME = "corpus_eval_provenance.json"
# Written into the held-out data in the corpus layout by check_corpus_eval_dataset.py once every check passed (replaced
# when a later check passes, removed when one fails), with the md5 of the TERRA record and of the input record it
# checked, the md5 of the label files and their size and modification time (`label_files_identity`): corpus rows are
# evaluated only on checked data whose label files are unchanged since (`eval_dataset_problem`)
CORPUS_EVAL_CHECK_FILE_NAME = "corpus_eval_check.json"
# The file whose md5 evaluation_complete records as eval_data_provenance_md5 for --eval_dataset_path data, the first of
# these that exists (as evaluate_ablation_run.EVAL_DATA_PROVENANCE_FILE_NAMES): the input record of the corpus-layout
# data, ablation_provenance.json of tokenize_dataset.py (mini-corpus rows; both record the silver files), TERRA's record
EVAL_DATA_PROVENANCE_FILE_NAMES = (CORPUS_EVAL_PROVENANCE_FILE_NAME, PROVENANCE_FILE_NAME, TOKENIZER_RECORD_FILE_NAME)
# md5 of the label files within this process (`label_file_md5s`, keyed by absolute path, size and modification time):
# the submit script asks `eval_dataset_problem` about every row, but hashes the label files once
LABEL_FILE_MD5_CACHE = {}
# Datasets for which `eval_dataset_problem` printed its note on label files that changed only in size or modification
# time (once per process)
NOTED_DATASET_PATHS = set()


def data_source(tokenization_name: str) -> str:
    """'corpus' if the tokenized corpus holds the tokenization, else 'minicorpus' (re-tokenized subset)."""
    return "corpus" if tokenization_name in CORPUS_SEQ_LEN_CELL else "minicorpus"


def minicorpus_tokenizations(tokenizations: dict) -> dict:
    """The plan's tokenizations as the mini-corpus is tokenized: ties broken by the corpus tie-break column."""
    tokenizations = copy.deepcopy(tokenizations)
    for tokenization in tokenizations.values():
        if tokenization["stable_rank_ties"]:
            tokenization["rank_tie_break_norm_factor"] = CORPUS_TIE_BREAK_NORM_FACTOR
    return tokenizations


def minicorpus_dataset_path(tokenization: dict,
                            data_directory_path: Path | str,
                            minicorpus_name: str) -> Path:
    """Tokenized mini-corpus dataset of a (mini-corpus) tokenization, named as by `tokenize_dataset.py`."""
    return get_tokenized_dataset_path(tokenization, data_directory_path, minicorpus_name)


def index_split_path(dataset_path: Path | str) -> Path:
    """Split file (TERRA `data.precomputed_split`) with the rows of the index cells of a mini-corpus dataset."""
    dataset_path = Path(dataset_path)
    return dataset_path.parent / f"{dataset_path.name.removesuffix('.dataset')}{INDEX_SPLIT_SUFFIX}"


def minicorpus_silver_folder_path(data_directory_path: Path | str,
                                  minicorpus_name: str) -> Path:
    """Silver folder of the mini-corpus (its section files, index table and build record)."""
    return Path(data_directory_path) / "silver" / minicorpus_name


def minicorpus_plan(plan: dict) -> dict:
    """
    The plan as `tokenize_dataset.py` tokenizes the mini-corpus: only the tokenizations the corpus does not hold (and
    the variants that use them, which `load_plan` checks), ties broken by the corpus tie-break column. Its datasets are
    named as the generator's `minicorpus_dataset_path` names them, and its tokenization indices (1-based, in this
    order) are those of the mini-corpus only, so that `submit_tokenization.sh` submits exactly these.
    """
    plan = copy.deepcopy(plan)
    options = plan.setdefault("tokenizer_options", {})
    if options.get("stable_rank_ties"):
        options["rank_tie_break_norm_factor"] = CORPUS_TIE_BREAK_NORM_FACTOR
    plan["tokenizations"] = {name: spec for name, spec in plan["tokenizations"].items()
                             if data_source(name) == "minicorpus"}
    plan["variants"] = {name: variant for name, variant in plan["variants"].items()
                        if data_source(variant.get("tokenization", "base")) == "minicorpus"}
    return plan


def write_minicorpus_plan(plan_file_path: Path | str,
                          output_file_path: Path | str) -> Path:
    """`minicorpus_plan` of the plan file, written atomically to `output_file_path` (unchanged if equal)."""
    with open(plan_file_path) as file:
        plan = minicorpus_plan(yaml.safe_load(file))
    output_file_path = Path(output_file_path)
    text = yaml.safe_dump(plan, sort_keys=False)
    if output_file_path.exists() and output_file_path.read_text() == text:
        return output_file_path
    output_file_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_file_path = output_file_path.with_name(f".{output_file_path.name}.tmp")
    temporary_file_path.write_text(text)
    temporary_file_path.replace(output_file_path)
    return output_file_path


def max_batch_special_value(token_dict: dict) -> int:
    """Largest batch special value of the token dictionary (`spv_<dataset id>_batch<k>` token - offset, as the
    tokenizer computes it): the special value embedding needs n_special_values >= this - 1 rows beyond the two
    reserved ones."""
    spv_ids = [token_id for key, token_id in token_dict.items() if str(key).startswith("spv_")]
    n_cls_tokens = sum(1 for key in token_dict if "cls" in str(key))
    offset = min(spv_ids) - 2 - n_cls_tokens
    batch_ids = [token_id for key, token_id in token_dict.items()
                 if str(key).startswith("spv_") and str(key).split("_")[-1].startswith("batch")]
    return max(batch_ids) - offset


def tokenizer_config_dataset_path(config: dict) -> Path:
    """
    The dataset that `analysis/tokenization/create_tokenized_dataset.py` writes for a tokenizer config (its naming:
    `<data directory>/gold/<tokenizer>/<experiment name>/<experiment name>_<shards>_<six norm methods>_<graph><model
    input size>[_incl_zero_expr].dataset`; no suffix for the tokenizer options).
    """
    experiment, tokenization = config["experiment"], config["tokenization"]
    graph = ""
    if tokenization.get("n_neighs"):
        graph += f"knn_{tokenization['n_neighs']}_"
    if tokenization.get("radius"):
        graph += f"radius_{tokenization['radius']}_"
    if tokenization.get("delaunay"):
        graph += "delaunay_"
    norm_methods = "_".join(str(tokenization.get(key)) for key in NORM_METHOD_KEYS)
    zero_expr = "_incl_zero_expr" if tokenization.get("include_zero_expr_genes") else ""
    name = (f"{experiment['experiment_name']}_{tokenization['num_shards']}_{norm_methods}_{graph}"
            f"{experiment['model_input_size']}{zero_expr}")
    return (Path(config["paths"]["data_directory_path"]) / "gold" / experiment["tokenizer"]
            / experiment["experiment_name"] / f"{name}.dataset")


def corpus_layout_dataset_path(data_directory_path: Path | str,
                               dataset_name: str) -> Path:
    """Tokenized dataset of `dataset_name` in the corpus layout (CORPUS_LAYOUT), named as create_tokenized_dataset.py
    names the output of a corpus tokenizer config with experiment name `dataset_name`."""
    norm_methods = "_".join(str(CORPUS_LAYOUT[key]) for key in NORM_METHOD_KEYS)
    return (Path(data_directory_path) / "gold" / CORPUS_LAYOUT["tokenizer"] / dataset_name /
            f"{dataset_name}_{NUM_SHARDS}_{norm_methods}_knn_{CORPUS_LAYOUT['n_neighs']}_"
            f"{CORPUS_LAYOUT['model_input_size']}.dataset")


def eval_dataset_path(row: dict,
                      tokenizations: dict,
                      variants: dict,
                      data_directory_path: Path | str,
                      eval_name: str,
                      corpus_eval_dataset_path: Path | str) -> Path:
    """
    The tokenized held-out dataset `eval_name` that the run of a manifest row (columns `source`, `variant`) is
    evaluated on, the one rule of the submit script, the evaluation job and the summary:
    - source corpus: `corpus_eval_dataset_path`, the held-out data in the corpus layout (16 x 512, corpus factors, ties
      by tie_break_mean), which every corpus row reads with its config unchanged, as it reads the corpus
      (truncate_neighbors, tokenized_seq_len_cell);
    - source minicorpus: the held-out data tokenized like the row's mini-corpus dataset, named as tokenize_dataset.py
      names the datasets of the mini-corpus plan (`minicorpus_tokenizations` of the plan's tokenization of the row's
      variant), with the dataset name `eval_name`.
    `tokenizations` and `variants` are `load_plan` of the campaign's plan.
    """
    source = row["source"]
    variant = variants.get(row["variant"])
    if variant is None:
        raise KeyError(f"Variant {row['variant']} of manifest row {row.get('index')} is not in the plan.")
    tokenization_name = variant["tokenization"]
    if data_source(tokenization_name) != source:
        raise ValueError(f"Manifest row {row.get('index')} ({row['variant']}) has source {source!r}, but the plan's "
                         f"tokenization {tokenization_name} is read from the {data_source(tokenization_name)}.")
    if source == "corpus":
        return Path(corpus_eval_dataset_path)
    return get_tokenized_dataset_path(minicorpus_tokenizations(tokenizations)[tokenization_name], data_directory_path,
                                      eval_name)


def eval_dataset_paths(rows: list,
                       plan_file_path: Path | str,
                       data_directory_path: Path | str,
                       eval_name: str,
                       corpus_eval_dataset_path: Path | str) -> dict:
    """`eval_dataset_path` of every manifest row (dicts with the manifest columns), by manifest index (int)."""
    tokenizations, variants = load_plan(plan_file_path)
    return {int(row["index"]): eval_dataset_path(row, tokenizations, variants, data_directory_path, eval_name,
                                                 corpus_eval_dataset_path)
            for row in rows}


def label_files_identity(label_file_paths: list) -> dict:
    """
    {absolute path (symbolic links not resolved): [size in bytes, modification time in whole seconds]} of the label
    files: a cheap fingerprint, recorded in CORPUS_EVAL_CHECK_FILE_NAME and compared for every row by
    `eval_dataset_problem` (lists, so that it compares equal after a JSON round trip; whole seconds, so that it does not
    depend on the timestamp resolution of the client). It is a fast path: where it differs, `eval_dataset_problem`
    compares the md5s recorded with it. The contents are also compared by md5 in the dataset check
    (CORPUS_EVAL_PROVENANCE_FILE_NAME) and in the guard of evaluate_ablation_run.py.
    """
    identity = {}
    for file_path in sorted(map(str, label_file_paths)):
        status = os.stat(file_path)
        identity[os.path.abspath(file_path)] = [status.st_size, status.st_mtime_ns // 1_000_000_000]
    return identity


def label_file_md5s(label_file_paths: list) -> dict:
    """`file_md5s_by_name` of the label files with LABEL_FILE_MD5_CACHE: each file is hashed once per process (again
    only if its size or modification time changes), however many rows `eval_dataset_problem` is asked about."""
    return file_md5s_by_name(label_file_paths, LABEL_FILE_MD5_CACHE)


def identity_differences(recorded: dict, current: dict) -> list:
    """How a recorded `label_files_identity` differs from the current one: each path whose [size, modification time]
    differs, then the paths only recorded and the paths only current."""
    differences = [f"{path}: recorded {recorded[path]}, now {current[path]}"
                   for path in sorted(set(recorded) & set(current)) if recorded[path] != current[path]]
    only_recorded, only_current = sorted(set(recorded) - set(current)), sorted(set(current) - set(recorded))
    if only_recorded:
        differences.append(f"only recorded: {', '.join(only_recorded)}")
    if only_current:
        differences.append(f"only current: {', '.join(only_current)}")
    return differences


def md5_differences(recorded: dict, current: dict) -> str:
    """The file names whose md5 differs between two `file_md5s_by_name` results, and those only in one of them."""
    changed = sorted(name for name in set(recorded) & set(current) if recorded[name] != current[name])
    return (f"changed since {changed or 'none'}, only in the dataset {sorted(set(recorded) - set(current)) or 'none'}, "
            f"only in the label files {sorted(set(current) - set(recorded)) or 'none'}")


def eval_data_provenance_file_path(dataset_path: Path | str) -> Path | None:
    """The file of EVAL_DATA_PROVENANCE_FILE_NAMES whose md5 evaluation_complete records for the dataset (None if it
    has none)."""
    for file_name in EVAL_DATA_PROVENANCE_FILE_NAMES:
        file_path = Path(dataset_path) / file_name
        if file_path.is_file():
            return file_path
    return None


def eval_dataset_problem(dataset_path: Path | str,
                         source: str,
                         label_file_paths: list | None = None) -> str | None:
    """
    Why the evaluation data of a row of `source` are not ready (None if they are): a tokenized dataset is complete once
    it has TERRA's record (written last; tokenize_dataset.py also renames the folder only when it is complete).
    - Corpus rows: the held-out data in the corpus layout are complete once they also have
      CORPUS_EVAL_PROVENANCE_FILE_NAME, and must have passed check_corpus_eval_dataset.py since they were tokenized
      (CORPUS_EVAL_CHECK_FILE_NAME with the md5 of the current TERRA record and input record) and, with
      `label_file_paths` (LABEL_FILE_PATHS of the jobs), for exactly these label files, unchanged since the check: the
      same size and modification time (`label_files_identity`), or else, for the same files, the md5s the check recorded
      (`label_file_md5s`; a copy, `touch` or byte-identical rewrite does not hold the rows back; a note on stderr says
      so once per process).
    - Mini-corpus rows, with `label_file_paths`: the silver files that the dataset's ablation_provenance.json records
      (tokenize_dataset.py) must be the label files as they are now (names and md5s), the check (iii) of
      evaluate_ablation_run.py, so that a dataset made from older silver files waits instead of failing in its job.
    The label files are hashed only if needed, once per process (LABEL_FILE_MD5_CACHE).
    """
    dataset_path = Path(dataset_path)
    record_file_path = dataset_path / TOKENIZER_RECORD_FILE_NAME
    if not record_file_path.is_file():
        return f"no {TOKENIZER_RECORD_FILE_NAME} (not tokenized yet, or incomplete)"
    if source != "corpus":
        if label_file_paths is None:
            return None
        try:
            recorded_md5s = json.loads((dataset_path / PROVENANCE_FILE_NAME).read_text()).get("silver_file_md5s")
        except (OSError, ValueError, AttributeError):
            recorded_md5s = None
        if not isinstance(recorded_md5s, dict):
            return (f"no silver_file_md5s in {PROVENANCE_FILE_NAME} (tokenize_dataset.py records the silver files it "
                    f"read): not made by FARM_corpus_eval.md section 7; remove it with the removal line of section 7 "
                    f"and rerun section 7")
        try:
            md5s = label_file_md5s(label_file_paths)
        except (OSError, ValueError) as error:
            return f"the label files cannot be hashed ({error})"
        if md5s != recorded_md5s:
            return (f"tokenized from other silver files than LABEL_FILE_PATHS ({PROVENANCE_FILE_NAME}: "
                    f"{md5_differences(recorded_md5s, md5s)}), e.g. before prepare_lung_data.py was rerun: remove it "
                    f"with the removal line of FARM_corpus_eval.md section 7 and rerun section 7")
        return None
    provenance_file_path = dataset_path / CORPUS_EVAL_PROVENANCE_FILE_NAME
    if not provenance_file_path.is_file():
        return (f"no {CORPUS_EVAL_PROVENANCE_FILE_NAME} (tokenize_corpus_eval_data.lsf writes it last: not tokenized "
                f"completely)")
    check_file_path = dataset_path / CORPUS_EVAL_CHECK_FILE_NAME
    if not check_file_path.is_file():
        return (f"not checked: no {CORPUS_EVAL_CHECK_FILE_NAME} (check_corpus_eval_dataset.py writes it when all "
                f"checks pass)")
    try:
        check = json.loads(check_file_path.read_text())
    except ValueError:
        check = None
    if not isinstance(check, dict):
        check = {}
    if (check.get("record_md5") != hashlib.md5(record_file_path.read_bytes()).hexdigest()
            or check.get("provenance_md5") != hashlib.md5(provenance_file_path.read_bytes()).hexdigest()):
        return (f"{CORPUS_EVAL_CHECK_FILE_NAME} was written for another {TOKENIZER_RECORD_FILE_NAME} or "
                f"{CORPUS_EVAL_PROVENANCE_FILE_NAME} (tokenized again since the check)")
    if label_file_paths is not None:
        try:
            identity = label_files_identity(label_file_paths)
        except OSError as error:
            return f"a label file cannot be read ({error})"
        recorded = check.get("label_files") if isinstance(check.get("label_files"), dict) else {}
        if recorded != identity:
            # The size and modification time are a fast path: where they differ (e.g. the files were copied, touched or
            # written again with the same contents by prepare_lung_data.py), the md5s recorded with them decide, for the
            # same files
            differences = identity_differences(recorded, identity)
            recorded_md5s = check.get("silver_file_md5s")
            if set(recorded) == set(identity) and isinstance(recorded_md5s, dict):
                try:
                    md5s = label_file_md5s(label_file_paths)
                except (OSError, ValueError) as error:
                    return f"the label files cannot be hashed ({error})"
                if md5s == recorded_md5s:
                    if str(dataset_path) not in NOTED_DATASET_PATHS:
                        NOTED_DATASET_PATHS.add(str(dataset_path))
                        print(f"Note: the label files differ in size or modification time from what "
                              f"{CORPUS_EVAL_CHECK_FILE_NAME} of {dataset_path} records ({'; '.join(differences)}), "
                              f"but not in their contents (md5): the data are ready.", file=sys.stderr, flush=True)
                    return None
                changed = sorted(name for name in set(md5s) | set(recorded_md5s)
                                 if md5s.get(name) != recorded_md5s.get(name))
                differences.append(f"contents (md5) changed: {', '.join(changed)}")
            elif set(recorded) == set(identity):
                differences.append("no md5s recorded to compare the contents with")
            return (f"{CORPUS_EVAL_CHECK_FILE_NAME} was written for other label files than LABEL_FILE_PATHS "
                    f"({'; '.join(differences)}; files added, removed or rewritten since the check, e.g. by "
                    f"prepare_lung_data.py): rerun tokenize_corpus_eval_data.lsf (FARM_corpus_eval.md, section 1); if "
                    f"its check finds that the dataset was tokenized from other silver files, remove the dataset and "
                    f"tokenize again")
    return None


def eval_dataset_ready(dataset_path: Path | str,
                       source: str,
                       label_file_paths: list | None = None) -> bool:
    """Whether the evaluation data of a row of `source` are ready (`eval_dataset_problem`)."""
    return eval_dataset_problem(dataset_path, source, label_file_paths) is None
