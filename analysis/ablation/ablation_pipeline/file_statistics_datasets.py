"""
This script lists the tokenized datasets of the file statistics tokenizations (the plan of the file statistics env
files, written by compute_minicorpus_file_statistics.py: the 3 Seurat v3 and 3 Pearson residual tokenizations of the
mini-corpus plan) in each of --dataset_names (the mini-corpus and the xhs1022 evaluation set) with their state, and with
--remove_stale removes the stale ones, so that these tokenizations can be made again with the statistics of the full
source files (FARM_minicorpus.md section 10). States:
- `file statistics`: made with the current statistics of the dataset's statistics folder (<data directory>/silver/
  <dataset name>_file_statistics): its ablation_provenance.json has file_statistics with that folder and the sha256 of
  the folder's record terra_file_statistics.json, as has its TERRA record (terra_tokenizer_params.json); kept;
- `other file statistics`: made with file statistics of another folder or record; kept (tokenize_dataset.py refuses to
  skip it: if the statistics were recomputed, move it away by hand);
- `stale`: made without file statistics, i.e. with statistics of each tokenized file's own cells (no file_statistics in
  its ablation_provenance.json, or no ablation_provenance.json: a legacy dataset); removed with --remove_stale, with its
  index-cell split file (`corpus_ablation_utils.index_split_path`: the mini-corpus datasets have one, which
  write_minicorpus_index_splits.py writes again for the new dataset);
- `missing`: not tokenized (yet); a split file without its dataset is removed with --remove_stale.
The datasets of other tokenizations are never touched. A dataset whose ablation_provenance.json is unreadable stops the
script.

Before removing anything, --remove_stale refuses (and removes nothing) if a training row of the campaign's manifest
(--campaign_folder_path/manifest.tsv; its config's data.tokenized_data_folder_path) reads one of the datasets to be
removed and has a run folder (training started on the stale dataset: move the run folder away first) or bjobs lists its
element <--experiment_tag>_train[<row>] in a state other than DONE or EXIT (any other failure of bjobs refuses too).
bjobs sees only the LSF cluster it runs on: run on farm22, it cannot see the training arrays on tiger, so the runbook
checks the 18 rows on tiger first (FARM_minicorpus.md 10c). The runbook's one-liner refuses before running this script
while a tokenization job of the campaign is not finished.

Usage (FARM_minicorpus.md section 10, with the values of datasets/minicorpus_sub0p1pct_file_statistics.env):
```bash
python file_statistics_datasets.py --plan_file_path <file statistics plan> --data_directory_path ... \
    --dataset_names <mini-corpus name> xhs1022_heldout36 \
    [--campaign_folder_path <campaign artifact folder> --experiment_tag corpus0p1 --remove_stale]
```
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import yaml

from ablation_utils import PROVENANCE_FILE_NAME, get_tokenized_dataset_path, load_plan
from corpus_ablation_utils import (FILE_STATISTICS_PROVENANCE_KEY, FILE_STATISTICS_RECORD_FILE_NAME,
                                   file_statistics_folder_path, file_statistics_provenance, index_split_path,
                                   uses_file_statistics)

FILE_STATISTICS = "file statistics"
OTHER_FILE_STATISTICS = "other file statistics"
STALE = "stale"
MISSING = "missing"
STATES = (FILE_STATISTICS, OTHER_FILE_STATISTICS, STALE, MISSING)
TOKENIZER_PARAMS_FILE_NAME = "terra_tokenizer_params.json"
# bjobs output when no job matches
NO_JOB = re.compile(r"is not found|no unfinished job", re.IGNORECASE)


def current_statistics(data_directory_path: Path | str, dataset_name: str) -> dict | None:
    """The file_statistics entry a dataset made with its current statistics folder records (None without a record)."""
    folder_path = file_statistics_folder_path(data_directory_path, dataset_name)
    if not (folder_path / FILE_STATISTICS_RECORD_FILE_NAME).is_file():
        return None
    return file_statistics_provenance(folder_path)


def dataset_state(dataset_path: Path, current: dict | None) -> tuple[str, str]:
    """The state of a tokenized dataset (one of STATES) and why."""
    if not dataset_path.exists():
        return MISSING, "not tokenized"
    provenance_file_path = dataset_path / PROVENANCE_FILE_NAME
    if not provenance_file_path.is_file():
        return STALE, f"no {PROVENANCE_FILE_NAME}"
    try:
        provenance = json.loads(provenance_file_path.read_text())
    except ValueError as error:
        raise ValueError(f"{provenance_file_path} is not readable JSON ({error}); look at the dataset by hand.") from error
    entry = provenance.get(FILE_STATISTICS_PROVENANCE_KEY)
    if not entry:
        return STALE, f"no file statistics, code {provenance.get('code_version')}"
    params_file_path = dataset_path / TOKENIZER_PARAMS_FILE_NAME
    params = json.loads(params_file_path.read_text()) if params_file_path.is_file() else {}
    if current is None:
        return OTHER_FILE_STATISTICS, "the statistics folder has no record"
    if (entry.get("folder_path") != current["folder_path"] or entry.get("record_sha256") != current["record_sha256"]
            or params.get("file_statistics_record_sha256") != current["record_sha256"]):
        return OTHER_FILE_STATISTICS, (f"record sha256 {str(entry.get('record_sha256'))[:12]} of "
                                       f"{entry.get('folder_path')}, TERRA record "
                                       f"{str(params.get('file_statistics_record_sha256'))[:12]}; the folder's is "
                                       f"{current['record_sha256'][:12]}")
    return FILE_STATISTICS, f"record sha256 {current['record_sha256'][:12]}, code {provenance.get('code_version')}"


def unfinished_array_rows(job_name: str) -> set[int]:
    """The indices of the elements <job_name>[<index>] that bjobs lists in a state other than DONE or EXIT. Any failure
    of bjobs other than finding no job raises (the rows would be unknown)."""
    try:
        result = subprocess.run(["bjobs", "-J", f"{job_name}*", "-o", "job_name stat", "-noheader"],
                                capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"bjobs failed ({error}), so the queued training rows are unknown.") from error
    output = f"{result.stdout}{result.stderr}".strip()
    if result.returncode != 0 and not NO_JOB.search(output):
        raise RuntimeError(f"bjobs failed (exit code {result.returncode}), so the queued training rows are unknown: "
                           f"{output[:300]}")
    element = re.compile(rf"{re.escape(job_name)}\[(\d+)\]")
    rows = set()
    for line in result.stdout.splitlines():
        parts = line.split()
        if not parts or NO_JOB.search(line):
            continue
        if len(parts) != 2:
            raise RuntimeError(f"bjobs printed {line!r}, not '<job name> <state>': the queued training rows are "
                               "unknown.")
        match = element.fullmatch(parts[0])
        if match and parts[1] not in ("DONE", "EXIT"):
            rows.add(int(match.group(1)))
    return rows


def training_problems(campaign_folder_path: Path, experiment_tag: str, dataset_paths: list[Path]) -> list[str]:
    """Why the datasets cannot be removed now: training rows of the campaign that read one of them and have a run
    folder or an unfinished job."""
    manifest_file_path = campaign_folder_path / "manifest.tsv"
    if not manifest_file_path.is_file():
        raise FileNotFoundError(f"{manifest_file_path} does not exist: give the campaign's artifact folder.")
    targets = {os.path.normpath(str(path)) for path in dataset_paths}
    with open(manifest_file_path) as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    readers = []
    for row in rows:
        with open(row["config_file_path"]) as file:
            data = yaml.safe_load(file)["data"]
        if os.path.normpath(os.path.expandvars(str(data.get("tokenized_data_folder_path")))) in targets:
            readers.append(row)
    if not readers:
        return []
    unfinished = unfinished_array_rows(f"{experiment_tag}_train")
    problems = []
    for row in readers:
        if Path(row["run_folder_path"]).exists():
            problems.append(f"row {row['index']} ({row['run_id']}) has a run folder {row['run_folder_path']}: its "
                            "training started on the stale dataset (move the folder away first)")
        if int(row["index"]) in unfinished:
            problems.append(f"row {row['index']} ({row['run_id']}) is queued or running "
                            f"({experiment_tag}_train[{row['index']}])")
    return problems


def main(args):
    tokenizations, _ = load_plan(args.plan_file_path)
    others = [name for name, tokenization in tokenizations.items() if not uses_file_statistics(tokenization)]
    if others:
        raise ValueError(f"{args.plan_file_path} has tokenizations without file statistics ({others}): pass the file "
                         "statistics plan (PLAN_FILE_PATH of a file statistics env file).")
    if args.remove_stale and not (args.campaign_folder_path and args.experiment_tag):
        raise ValueError("--remove_stale needs --campaign_folder_path and --experiment_tag (the training rows).")
    counts = dict.fromkeys(STATES, 0)
    stale, orphan_splits = [], []
    for dataset_name in args.dataset_names:
        current = current_statistics(args.data_directory_path, dataset_name)
        folder_path = file_statistics_folder_path(args.data_directory_path, dataset_name)
        print(f"{dataset_name}: statistics folder {folder_path}: "
              + (f"record sha256 {current['record_sha256'][:12]} ({current['n_files']} files)" if current else
                 "no record"))
        for name, tokenization in tokenizations.items():
            dataset_path = get_tokenized_dataset_path(tokenization, args.data_directory_path, dataset_name)
            split_path = index_split_path(dataset_path)
            state, detail = dataset_state(dataset_path, current)
            counts[state] += 1
            if state == STALE:
                stale.append((dataset_path, split_path))
            elif state == MISSING and split_path.exists():
                orphan_splits.append(split_path)
            print(f"  {name}: {state} ({detail})" + ("; index split exists" if split_path.exists() else "")
                  + f": {dataset_path}")
    splits = [split for _, split in stale if split.exists()] + orphan_splits
    print(f"{sum(counts.values())} datasets: " + ", ".join(f"{state} {count}" for state, count in counts.items())
          + f"; index split files of stale or missing datasets: {len(splits)}.")
    if not args.remove_stale:
        return
    if not stale and not splits:
        print("Nothing to remove.")
        return
    problems = training_problems(Path(args.campaign_folder_path), args.experiment_tag,
                                 [dataset_path for dataset_path, _ in stale])
    if problems:
        raise SystemExit("REFUSED (nothing removed): " + "; ".join(problems) + ".")
    for split_path in splits:
        split_path.unlink()
    for dataset_path, _ in stale:
        shutil.rmtree(dataset_path)
    print(f"Removed {len(stale)} stale datasets and {len(splits)} index split files"
          + (f": {', '.join(path.name for path, _ in stale)}" if stale else "") + ".")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="State of the datasets of the file statistics tokenizations; removal "
                                                 "of those made without file statistics.")
    parser.add_argument("--plan_file_path", type=str, required=True,
                        help="The file statistics plan (PLAN_FILE_PATH of a file statistics env file).")
    parser.add_argument("--data_directory_path", type=str, required=True, help="DATASETS root.")
    parser.add_argument("--dataset_names", type=str, nargs="+", required=True,
                        help="Datasets tokenized with these tokenizations (the mini-corpus, xhs1022_heldout36).")
    parser.add_argument("--campaign_folder_path", type=str, default=None,
                        help="The campaign's artifact folder (manifest.tsv, run folders): with --remove_stale.")
    parser.add_argument("--experiment_tag", type=str, default=None,
                        help="The campaign's tag (training jobs <tag>_train[<row>]): with --remove_stale.")
    parser.add_argument("--remove_stale", action="store_true",
                        help="Remove the stale datasets and their index split files (and split files without dataset).")
    main(parser.parse_args())
