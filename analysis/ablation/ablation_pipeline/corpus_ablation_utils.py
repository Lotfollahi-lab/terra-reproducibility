"""
Shared definitions of the corpus ablation campaign (`generate_corpus_ablation_runs.py`, the mini-corpus tokenization
of the variants the tokenized corpus does not hold, and their checks): which variants read the tokenized TERRA-96M
corpus and in which layout, how the other tokenizations are named, and where their index-cell splits are.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from ablation_utils import get_tokenized_dataset_path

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


def write_minicorpus_plan(plan_file_path: Path | str,
                          output_file_path: Path | str) -> Path:
    """The plan with the corpus tie-break, for `tokenize_dataset.py` on the mini-corpus (same dataset names as the
    generator's `minicorpus_dataset_path`)."""
    with open(plan_file_path) as file:
        plan = yaml.safe_load(file)
    options = plan.setdefault("tokenizer_options", {})
    if options.get("stable_rank_ties"):
        options["rank_tie_break_norm_factor"] = CORPUS_TIE_BREAK_NORM_FACTOR
    output_file_path = Path(output_file_path)
    with open(output_file_path, "w") as file:
        yaml.safe_dump(plan, file, sort_keys=False)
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
