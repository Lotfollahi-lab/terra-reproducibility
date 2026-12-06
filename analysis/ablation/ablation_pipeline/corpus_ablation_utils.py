"""
Shared definitions of the corpus ablation campaign (`generate_corpus_ablation_runs.py`, the mini-corpus of the
variants the tokenized corpus does not hold: `build_minicorpus.py`, `write_minicorpus_index_splits.py`,
`check_minicorpus.py`): which variants read the tokenized TERRA-96M corpus and in which layout, how the other
tokenizations and the mini-corpus files are named, and where their index-cell splits are.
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
