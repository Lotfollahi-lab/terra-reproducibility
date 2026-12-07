"""
This script checks the mini-corpus end to end against the tokenized corpus: the mini-corpus tokenization that equals
the corpus's own (`--tokenization`, default shifted_log: cell graph, ranks of raw counts with ties broken by the
corpus tie_break_mean, shifted-log values, 10 neighbours x 64 genes) must give each index cell the row that the
corpus runs read from the corpus (its first `n_neighs + 1` segments, first `seq_len_cell` genes of each:
`truncate_neighbors` / `tokenized_seq_len_cell`). Compared per index cell: the gene tokens of every segment exactly,
the values as float32 (both are numpy's float32 log1p of the counts), the relative coordinates of the cell and its
neighbours as float32, and the special token values.

Where the rows can legitimately differ:
- the corpus took the first 10 of 16 neighbours, the mini-corpus tokenizer computes 10 neighbours, so where distances
  tie at the 10th neighbour the two can hold different (equidistant) cells from that segment on. Such rows are
  reported as ties (same neighbour distances, other cells);
- numpy's float32 log1p can round differently in the last bit on different CPUs (its SIMD code depends on the CPU;
  TERRA's compact.py notes it), and the corpus and the mini-corpus were tokenized on different farm nodes. A segment
  with the same tokens and coordinates whose values differ by at most MAX_ROUNDING_ULP units in the last place of
  float32 is reported as rounding (diagnose_minicorpus_values.py shows the values of such cells).
Any other difference fails the check: in the index cell's own segment (tokenization), in the values (beyond rounding)
or coordinates of segments with the same tokens, in the special values, or in neighbours at other distances.

Usage (pinned TERRA first on PYTHONPATH; FARM_minicorpus.md):
```bash
python check_minicorpus.py --corpus_dataset_path ... --plan_file_path <mini-corpus plan> --data_directory_path ... \
    --minicorpus_name ... [--tokenization shifted_log] [--n_cells 0 (all)]
```
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from ablation_utils import get_seq_len_cell, get_tokenized_dataset_path, load_plan
from corpus_ablation_utils import MINICORPUS_INDEX_FILE_NAME, minicorpus_silver_folder_path

SPECIAL_VALUE_COLUMNS = ["batch_value", "gene_panel_value", "assay_value", "species_value", "tissue_value"]
COLUMNS = ["cell_id", "gene_tokens", "gene_expr", "rel_x_coord", "rel_y_coord"]
# Values of a segment with the same tokens and coordinates that differ by at most this many units in the last place
# of float32: rounding of float32 log1p on another CPU, not another cell or count
MAX_ROUNDING_ULP = 2


def ulp_distance(first, second) -> np.ndarray:
    """Distance of float32 values in units in the last place (0 for equal values, also +0 and -0; 1 for adjacent
    floats)."""
    keys = []
    for values in (first, second):
        bits = np.asarray(values, dtype=np.float32).view(np.int32).astype(np.int64)
        keys.append(np.where(bits < 0, -(bits & 0x7FFFFFFF), bits))
    return np.abs(keys[0] - keys[1])


def corpus_segments(row: dict, n_segments: int, seq_len_cell: int) -> tuple[np.ndarray, np.ndarray]:
    """The first n_segments segments, first seq_len_cell entries each, of a corpus row (compact or padded)."""
    from terra.datasets.compact import _stored_positions
    tokens, values = np.asarray(row["gene_tokens"]), np.asarray(row["gene_expr"], dtype=np.float32)
    if "segment_lengths" in row:
        model_input_size = int(row["model_input_size"])
        positions = _stored_positions(np.asarray(row["segment_lengths"], dtype=np.int64), model_input_size)
        padded_tokens = np.zeros(model_input_size, dtype=np.int64)
        padded_values = np.zeros(model_input_size, dtype=np.float32)
        padded_tokens[positions], padded_values[positions] = tokens, values
        tokens, values = padded_tokens, padded_values
        n_row_segments = len(row["segment_lengths"])
    else:
        n_row_segments = len(row["rel_x_coord"])
    stride = int(len(tokens) / n_row_segments)
    return (tokens[:n_row_segments * stride].reshape(n_row_segments, stride)[:n_segments, :seq_len_cell],
            values[:n_row_segments * stride].reshape(n_row_segments, stride)[:n_segments, :seq_len_cell])


def compare(corpus_row: dict, mini_row: dict, n_segments: int, seq_len_cell: int) -> str:
    """'equal', 'tie' (rows differ from a neighbour segment on whose neighbours are equidistant), 'rounding' (same
    cells, tokens and coordinates; values differ by at most MAX_ROUNDING_ULP in the last place) or the reason the rows
    differ."""
    corpus_tokens, corpus_values = corpus_segments(corpus_row, n_segments, seq_len_cell)
    mini_tokens = np.asarray(mini_row["gene_tokens"], dtype=np.int64).reshape(n_segments, seq_len_cell)
    mini_values = np.asarray(mini_row["gene_expr"], dtype=np.float32).reshape(n_segments, seq_len_cell)
    corpus_x = np.asarray(corpus_row["rel_x_coord"], dtype=np.float32)[:n_segments]
    corpus_y = np.asarray(corpus_row["rel_y_coord"], dtype=np.float32)[:n_segments]
    mini_x = np.asarray(mini_row["rel_x_coord"], dtype=np.float32)
    mini_y = np.asarray(mini_row["rel_y_coord"], dtype=np.float32)
    for column in SPECIAL_VALUE_COLUMNS:  # one value per row, stored as a list of one
        if column in corpus_row and column in mini_row and not np.array_equal(
                np.ravel(corpus_row[column]).astype(np.int64), np.ravel(mini_row[column]).astype(np.int64)):
            return f"special value {column}"
    if len(mini_x) != n_segments:
        return f"{len(mini_x)} segments"
    if not np.array_equal(corpus_tokens[0], mini_tokens[0]):
        return "own segment tokens"
    rounded = False
    for segment in range(n_segments):
        same_cell = (np.array_equal(corpus_tokens[segment], mini_tokens[segment])
                     and corpus_x[segment] == mini_x[segment] and corpus_y[segment] == mini_y[segment])
        if same_cell:
            differ = corpus_values[segment] != mini_values[segment]
            if differ.any():
                if ulp_distance(corpus_values[segment][differ], mini_values[segment][differ]).max() > MAX_ROUNDING_ULP:
                    return f"values of segment {segment}"
                rounded = True
            continue
        # From here on other cells: legitimate only as equidistant neighbours (a tie at the k-th neighbour)
        corpus_distance = np.hypot(corpus_x[segment:], corpus_y[segment:])
        mini_distance = np.hypot(mini_x[segment:], mini_y[segment:])
        return "tie" if np.array_equal(np.sort(corpus_distance), np.sort(mini_distance)) and segment > 0 else \
            f"neighbour segment {segment}"
    return "rounding" if rounded else "equal"


def main(args):
    from datasets import load_from_disk

    tokenizations, _ = load_plan(args.plan_file_path)
    tokenization = tokenizations[args.tokenization]
    if tokenization["tokenizer"] != "cell-graph-tokenizer":
        raise ValueError(f"{args.tokenization} is not a cell-graph tokenization.")
    n_segments, seq_len_cell = tokenization["n_neighs"] + 1, get_seq_len_cell(tokenization)
    index_cells = pd.read_csv(minicorpus_silver_folder_path(args.data_directory_path, args.minicorpus_name)
                              / MINICORPUS_INDEX_FILE_NAME, sep="\t", dtype={"cell_id": str})
    if args.n_cells:
        index_cells = index_cells.sample(n=min(args.n_cells, len(index_cells)), random_state=0).sort_values(
            "corpus_row")
    mini = load_from_disk(str(get_tokenized_dataset_path(tokenization, args.data_directory_path,
                                                         args.minicorpus_name)))
    corpus = load_from_disk(args.corpus_dataset_path)
    mini_rows = pd.Index(np.asarray(mini.select_columns(["cell_id"])["cell_id"], dtype=str)).get_indexer(
        index_cells["cell_id"].to_numpy(dtype=str))
    if (mini_rows < 0).any():
        raise ValueError(f"{int((mini_rows < 0).sum())} index cells are not in the mini-corpus dataset.")
    columns = [column for column in COLUMNS + SPECIAL_VALUE_COLUMNS + ["segment_lengths", "model_input_size"]
               if column in corpus.column_names]
    mini_columns = [column for column in COLUMNS + SPECIAL_VALUE_COLUMNS if column in mini.column_names]
    corpus_rows = index_cells["corpus_row"].to_numpy(dtype=np.int64)
    outcomes, examples = {}, {}
    for start in range(0, len(index_cells), args.chunk_size):
        corpus_chunk = corpus.select_columns(columns).select(corpus_rows[start:start + args.chunk_size])[:]
        mini_chunk = mini.select_columns(mini_columns).select(mini_rows[start:start + args.chunk_size])[:]
        for i, cell_id in enumerate(corpus_chunk["cell_id"]):
            if cell_id != mini_chunk["cell_id"][i]:
                raise ValueError(f"Row mismatch: corpus {cell_id}, mini-corpus {mini_chunk['cell_id'][i]}.")
            outcome = compare({column: corpus_chunk[column][i] for column in columns},
                              {column: mini_chunk[column][i] for column in mini_columns}, n_segments, seq_len_cell)
            outcomes[outcome] = outcomes.get(outcome, 0) + 1
            if len(examples.setdefault(outcome, [])) < 3:
                examples[outcome].append(cell_id)
        print(f"{min(start + args.chunk_size, len(index_cells)):,} of {len(index_cells):,} index cells compared: "
              f"{outcomes}", flush=True)
    failures = {outcome: n for outcome, n in outcomes.items() if outcome not in ("equal", "tie", "rounding")}
    print(f"Mini-corpus {args.tokenization} vs corpus at {n_segments} x {seq_len_cell}: {outcomes}; examples "
          f"{examples}")
    if failures:
        print(f"FAIL: {sum(failures.values())} index cells differ beyond neighbour-distance ties: {failures}")
        sys.exit(1)
    print(f"PASS: {outcomes.get('equal', 0):,} rows identical, {outcomes.get('tie', 0):,} differ only by "
          f"equidistant neighbours, {outcomes.get('rounding', 0):,} only by float32 rounding of values (at most "
          f"{MAX_ROUNDING_ULP} ULP).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare the mini-corpus with the corpus at the index cells.")
    parser.add_argument("--corpus_dataset_path", type=str, required=True, help="Tokenized corpus (.dataset).")
    parser.add_argument("--plan_file_path", type=str, required=True, help="The mini-corpus plan.")
    parser.add_argument("--data_directory_path", type=str, required=True, help="DATASETS root.")
    parser.add_argument("--minicorpus_name", type=str, required=True, help="Dataset name of the mini-corpus.")
    parser.add_argument("--tokenization", type=str, default="shifted_log",
                        help="Mini-corpus tokenization equal to the corpus's (default shifted_log).")
    parser.add_argument("--n_cells", type=int, default=0, help="Compare a random sample of index cells (0: all).")
    parser.add_argument("--chunk_size", type=int, default=4096, help="Rows read per step.")
    main(parser.parse_args())
