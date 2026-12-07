"""
Diagnostics for check_minicorpus.py's 'values of segment k' outcomes: index cells whose mini-corpus row has the gene
tokens and coordinates of their corpus row but other values in a segment. For each such segment it prints every
differing value: the gene token, the corpus and mini-corpus values, their distance in float32 units in the last place
(ULP), the count they are the log1p of, and numpy's float32 log1p of that count on this machine. numpy's float32
log1p can round differently in the last bit on different CPUs (TERRA's compact.py notes it; check_minicorpus.py
reports at most MAX_ROUNDING_ULP as rounding). Larger distances are real differences of the counts or their order.

The cells are the examples check_minicorpus.py printed in its last summary line (--check_log_file_path, e.g. the
minicorpus_splits_<job>.out log) or --cell_ids. Reads only these rows of the corpus and of the mini-corpus dataset.

Usage (the values of datasets/minicorpus_sub0p1pct.env; pinned TERRA first on PYTHONPATH):
```bash
python diagnose_minicorpus_values.py --corpus_dataset_path ... --plan_file_path <mini-corpus plan> \
    --data_directory_path ... --minicorpus_name ... (--check_log_file_path <log> | --cell_ids <id>,<id>)
```
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ablation_utils import get_seq_len_cell, get_tokenized_dataset_path, load_plan
from check_minicorpus import COLUMNS, MAX_ROUNDING_ULP, corpus_segments, ulp_distance
from corpus_ablation_utils import MINICORPUS_INDEX_FILE_NAME, minicorpus_silver_folder_path


def example_cell_ids(check_log_file_path: Path | str) -> list[str]:
    """The example cell ids of the 'values of segment' outcomes in the last summary line of a check_minicorpus.py
    log ('Mini-corpus <tokenization> vs corpus at ...; examples {...}')."""
    lines = [line for line in Path(check_log_file_path).read_text(errors="replace").splitlines()
             if " vs corpus at " in line and "; examples " in line]
    if not lines:
        raise ValueError(f"{check_log_file_path} holds no summary line of check_minicorpus.py.")
    examples = ast.literal_eval(lines[-1].split("; examples ", 1)[1].strip())
    return [cell_id for outcome, cell_ids in examples.items() if outcome.startswith("values of segment")
            for cell_id in cell_ids]


def main(args):
    from datasets import load_from_disk

    if args.check_log_file_path:
        cell_ids = example_cell_ids(args.check_log_file_path)
    else:
        cell_ids = [cell_id.strip() for cell_id in args.cell_ids.split(",") if cell_id.strip()]
    if not cell_ids:
        raise ValueError("No cell to diagnose: the log has no 'values of segment' example, or --cell_ids is empty.")
    tokenizations, _ = load_plan(args.plan_file_path)
    tokenization = tokenizations[args.tokenization]
    n_segments, seq_len_cell = tokenization["n_neighs"] + 1, get_seq_len_cell(tokenization)
    index_cells = pd.read_csv(minicorpus_silver_folder_path(args.data_directory_path, args.minicorpus_name)
                              / MINICORPUS_INDEX_FILE_NAME, sep="\t", dtype={"cell_id": str}).set_index("cell_id")
    unknown = [cell_id for cell_id in cell_ids if cell_id not in index_cells.index]
    if unknown:
        raise ValueError(f"Not index cells of the mini-corpus: {unknown[:5]}.")
    mini = load_from_disk(str(get_tokenized_dataset_path(tokenization, args.data_directory_path,
                                                         args.minicorpus_name)))
    corpus = load_from_disk(args.corpus_dataset_path)
    mini_index = pd.Index(np.asarray(mini.select_columns(["cell_id"])["cell_id"], dtype=str))
    columns = [column for column in COLUMNS + ["segment_lengths", "model_input_size"] if column in corpus.column_names]
    largest, n_values, n_segments_differing = 0, 0, 0
    for cell_id in cell_ids:
        corpus_row = corpus.select_columns(columns).select([int(index_cells.at[cell_id, "corpus_row"])])[0]
        mini_row = mini.select_columns(["cell_id", "gene_tokens", "gene_expr"]).select(
            [int(mini_index.get_loc(cell_id))])[0]
        if corpus_row["cell_id"] != cell_id or mini_row["cell_id"] != cell_id:
            raise ValueError(f"Row mismatch for {cell_id}: corpus {corpus_row['cell_id']}, mini-corpus "
                             f"{mini_row['cell_id']}.")
        corpus_tokens, corpus_values = corpus_segments(corpus_row, n_segments, seq_len_cell)
        mini_tokens = np.asarray(mini_row["gene_tokens"], dtype=np.int64).reshape(n_segments, seq_len_cell)
        mini_values = np.asarray(mini_row["gene_expr"], dtype=np.float32).reshape(n_segments, seq_len_cell)
        for segment in range(n_segments):
            if not np.array_equal(corpus_tokens[segment], mini_tokens[segment]):
                print(f"{cell_id} segment {segment}: other gene tokens (another cell or gene order, not rounding)")
                continue
            differ = np.flatnonzero(corpus_values[segment] != mini_values[segment])
            if not len(differ):
                continue
            ulps = ulp_distance(corpus_values[segment][differ], mini_values[segment][differ])
            largest, n_values, n_segments_differing = max(largest, int(ulps.max())), n_values + len(differ), \
                n_segments_differing + 1
            print(f"{cell_id} segment {segment}: {len(differ)} of {seq_len_cell} values differ, at most "
                  f"{int(ulps.max())} ULP")
            for position, ulp in list(zip(differ, ulps))[:args.max_values]:
                corpus_value, mini_value = corpus_values[segment][position], mini_values[segment][position]
                count = float(np.expm1(np.float64(corpus_value)))
                here = np.log1p(np.float32(round(count)))
                print(f"  token {int(corpus_tokens[segment][position])}: corpus {float(corpus_value)!r}, mini-corpus "
                      f"{float(mini_value)!r} ({int(ulp)} ULP); count {count:.4f}; float32 log1p of "
                      f"{round(count)} here {float(here)!r}")
    if not n_values:
        print(f"{len(cell_ids)} cells: no value differs from its corpus row.")
        return
    verdict = (f"within {MAX_ROUNDING_ULP} ULP: float32 log1p rounding" if largest <= MAX_ROUNDING_ULP
               else "beyond rounding: report this")
    print(f"{len(cell_ids)} cells, {n_segments_differing} segments, {n_values} values differ, at most {largest} ULP "
          f"apart ({verdict}).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Show how mini-corpus values differ from the corpus at index cells.")
    parser.add_argument("--corpus_dataset_path", type=str, required=True, help="Tokenized corpus (.dataset).")
    parser.add_argument("--plan_file_path", type=str, required=True, help="The mini-corpus plan.")
    parser.add_argument("--data_directory_path", type=str, required=True, help="DATASETS root.")
    parser.add_argument("--minicorpus_name", type=str, required=True, help="Dataset name of the mini-corpus.")
    parser.add_argument("--tokenization", type=str, default="shifted_log",
                        help="Mini-corpus tokenization equal to the corpus's (default shifted_log).")
    parser.add_argument("--check_log_file_path", type=str, default="",
                        help="Log of check_minicorpus.py (e.g. minicorpus_splits_<job>.out): its example cells.")
    parser.add_argument("--cell_ids", type=str, default="", help="Comma-separated index cells instead of the log's.")
    parser.add_argument("--max_values", type=int, default=5, help="Differing values printed per segment.")
    cli = parser.parse_args()
    try:
        main(cli)
    except (ValueError, FileNotFoundError) as error:
        sys.exit(f"ERROR: {error}")
