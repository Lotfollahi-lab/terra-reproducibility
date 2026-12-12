"""
This script writes the index-cell split of every tokenized mini-corpus dataset (`build_minicorpus.py`, tokenized by
`submit_tokenization.sh` with the mini-corpus env file): TERRA's precomputed split (`save_precomputed_split`, format
terra_precomputed_split_v1, with the dataset's identity record) of the rows of the index cells, at
`corpus_ablation_utils.index_split_path(<dataset>)`, the `data.precomputed_split` of the mini-corpus run configs. A
mini-corpus dataset holds the index cells and their neighbours; training reads only the index cells' rows, as the
corpus runs read only the subset's rows of the corpus.

For each tokenization of the mini-corpus plan whose dataset is complete (its `ablation_provenance.json` exists): the
dataset must have been tokenized from the current mini-corpus files (the md5 of every silver file equals that of the
build record), and every index cell of `minicorpus_index_cells.tsv` must be in exactly one row; the split is written
under a temporary name and renamed, so `submit_corpus_ablation_array.sh` only sees complete splits. Existing splits are
kept (`--overwrite` rewrites them); datasets that are not tokenized yet are listed as pending (rerun later).

Usage (pinned TERRA first on PYTHONPATH; FARM_minicorpus.md):
```bash
python write_minicorpus_index_splits.py --plan_file_path <mini-corpus plan> --data_directory_path ... \
    --minicorpus_name ... [--overwrite]
```
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ablation_utils import PROVENANCE_FILE_NAME, get_tokenized_dataset_path, load_plan
from corpus_ablation_utils import (MINICORPUS_INDEX_FILE_NAME, MINICORPUS_PROVENANCE_FILE_NAME, index_split_path,
                                   minicorpus_silver_folder_path)


def index_rows(cell_ids: np.ndarray, index_cell_ids: np.ndarray) -> np.ndarray:
    """Ascending rows of the index cells; every index cell must be in exactly one row."""
    rows = pd.Index(cell_ids).get_indexer_for(index_cell_ids)
    if (rows < 0).any():
        raise ValueError(f"{int((rows < 0).sum())} index cells are not in the dataset (e.g. "
                         f"{index_cell_ids[rows < 0][:3].tolist()}).")
    if len(rows) != len(index_cell_ids):
        raise ValueError("Index cells occur in several rows of the dataset.")
    return np.sort(rows)


def main(args):
    from datasets import load_from_disk
    from terra.datasets.utils import save_precomputed_split

    silver_folder_path = minicorpus_silver_folder_path(args.data_directory_path, args.minicorpus_name)
    provenance_file_path = silver_folder_path / MINICORPUS_PROVENANCE_FILE_NAME
    if not provenance_file_path.exists():
        raise FileNotFoundError(f"{provenance_file_path} does not exist: build_minicorpus.py has not finished.")
    with open(provenance_file_path) as file:
        build = json.load(file)
    index_cells = pd.read_csv(silver_folder_path / MINICORPUS_INDEX_FILE_NAME, sep="\t", dtype={"cell_id": str})
    index_cell_ids = index_cells["cell_id"].to_numpy(dtype=str)
    if len(index_cell_ids) != build["n_index_cells"]:
        raise ValueError(f"{MINICORPUS_INDEX_FILE_NAME} has {len(index_cell_ids)} cells, the build record "
                         f"{build['n_index_cells']}.")

    tokenizations, _ = load_plan(args.plan_file_path)
    written, kept, pending = [], [], []
    for name, tokenization in tokenizations.items():
        dataset_path = get_tokenized_dataset_path(tokenization, args.data_directory_path, args.minicorpus_name)
        split_path = index_split_path(dataset_path)
        if not (dataset_path / PROVENANCE_FILE_NAME).exists():
            pending.append(name)
            continue
        with open(dataset_path / PROVENANCE_FILE_NAME) as file:
            silver_file_md5s = json.load(file)["silver_file_md5s"]
        if silver_file_md5s != build["silver_file_md5s"]:
            raise ValueError(f"{dataset_path} was not tokenized from the current mini-corpus files (their md5 differ "
                             f"from {provenance_file_path}): move it away and resubmit its tokenization.")
        if split_path.exists() and not args.overwrite:
            kept.append(name)
            continue
        dataset = load_from_disk(str(dataset_path))
        if len(dataset) != build["n_minicorpus_cells"]:
            raise ValueError(f"{dataset_path} has {len(dataset)} rows, the mini-corpus {build['n_minicorpus_cells']} "
                             "cells.")
        rows = index_rows(np.asarray(dataset.select_columns(["cell_id"])["cell_id"], dtype=str), index_cell_ids)
        temporary_path = split_path.with_name(f".{split_path.name}.tmp")
        save_precomputed_split(dataset, rows.tolist(), str(temporary_path))
        os.replace(temporary_path, split_path)
        written.append(name)
        print(f"{name}: {len(rows):,} index rows of {len(dataset):,} -> {split_path}", flush=True)
    print(f"Index splits written: {len(written)}, kept: {len(kept)}, datasets not tokenized yet: {len(pending)}"
          f"{f' ({pending})' if pending else ''}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write the index-cell splits of the tokenized mini-corpus datasets.")
    parser.add_argument("--plan_file_path", type=str, required=True,
                        help="The mini-corpus plan (build_minicorpus.py --minicorpus_plan_file_path).")
    parser.add_argument("--data_directory_path", type=str, required=True, help="DATASETS root.")
    parser.add_argument("--minicorpus_name", type=str, required=True, help="Dataset name of the mini-corpus.")
    parser.add_argument("--overwrite", action="store_true", help="Rewrite existing splits.")
    main(parser.parse_args())
