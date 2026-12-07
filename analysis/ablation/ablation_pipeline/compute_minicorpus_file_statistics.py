"""
This script computes the Seurat v3 and analytic Pearson residual statistics that the mini-corpus of the corpus
ablation campaign is tokenized with in the tokenizations that normalize with them (`corpus_ablation_utils`
FILE_STATISTICS_NORM_METHODS; in the mini-corpus plan seurat_no_norm_rank, seurat, no_norm_seurat_rank,
pearson_residuals_no_norm_rank, pearson_residuals and no_norm_pearson_residuals_rank), and writes the plan of these
tokenizations.

TERRA's tokenizer computes these statistics over the cells of the file it tokenizes: Seurat v3 the gene means and
variances and the LOESS fit of the log variances on the log means, Pearson residuals the gene sums, the total count and
the clip at sqrt(cells). A mini-corpus file (`build_minicorpus.py`) holds the index cells of a section and their nearest
neighbours, about 1 % of the section and sometimes 11 cells, so its own statistics are not those of the section (and
the LOESS fit fails on some files). Here they are computed with TERRA's `compute_file_statistics`
(`terra.tokenizers.file_statistics`, TERRA exp/minicorpus-file-statistics, read as the tokenizer reads the file: its
cells that pass the filter) and written with `write_file_statistics` to `--file_statistics_folder_path`
(<data directory>/silver/<dataset name>_file_statistics), one `<stem>.npz` per file the tokenizer will read:
- mode `minicorpus`: the statistics of the SOURCE silver file of each mini-corpus file (`source_file` of its entry in
  the build record minicorpus_provenance.json), under the mini-corpus file's stem (`<section>`, or
  `<section>__part<k>of<n>` for a section stored in several silver files, which the corpus tokenizer read one by one).
  `tokenize_dataset.py --file_statistics_folder_path` then normalizes each mini-corpus file with the statistics of its
  source file, so the index cells' rows are those a tokenization of the full sections gives them;
- mode `sections`: every file of the dataset is a full section (the xhs1022 evaluation set: links to the sections'
  silver files or cleaned copies, `prepare_xhs1022_eval_silver.py`), so the statistics are those of the file itself,
  the statistics the tokenizer would compute from it; recorded so that the evaluation datasets of these tokenizations
  are made as the training datasets are (same TERRA code, file statistics in their provenance).

Checks (the script stops on any; the record is not written):
- the Seurat v3 tokenizations of the plan state one LOESS span (`seurat_loess_span`, 0.3 in the plan), with which the
  statistics are fitted; the derived plan names every dataset as the plan it is derived from does;
- the build record (`minicorpus`) or the folder's record xhs1022_eval_silver.json (`sections`) lists exactly the h5ad
  files of the dataset's silver folder (the files the tokenizer reads), and every file the statistics are computed
  from exists;
- per file: the cells that pass TERRA's filter are as many as the record holds for it (`n_section_cells`, `n_cells`),
  and the statistics are of the genes, in the order, and of the count dtype of the file to be tokenized (TERRA's
  `check_file_statistics`, which the tokenizer repeats);
- a failed LOESS fit stops the job once all files are done, with the list of every file whose fit failed (there is no
  fallback; the statistics of the other files are written, the record is not).
Then TERRA's folder record terra_file_statistics.json is written last (`write_file_statistics_record`; the tokenizer
refuses a folder without it), with the metadata: format, mode, dataset name, the TERRA code version (CODE_VERSION of
the code on PYTHONPATH: the separately exported TERRA), the terra-reproducibility commit, the LOESS span, the
tokenizations of the plan, the input record (path and sha256) and per file the tokenized file, the source file (as
given and resolved), its md5 and its cells. Nothing in it depends on the time of the run, so recomputing the same
statistics gives the same record (and record sha256, which the tokenized datasets record). A rerun with a complete
folder of the same inputs only reports it; a folder of other inputs, or an incomplete one, needs --overwrite.

Also writes --plan_file_path: the plan of --source_plan_file_path (the mini-corpus plan) with only these
tokenizations and their variants (`corpus_ablation_utils.file_statistics_plan`; unchanged if equal), which the file
statistics env files tokenize with.

Usage (`compute_minicorpus_file_statistics.lsf` runs it on a farm22 CPU node with the values of a file statistics env
file, e.g. datasets/minicorpus_sub0p1pct_file_statistics.env; the exported TERRA first on PYTHONPATH):
```bash
python compute_minicorpus_file_statistics.py --mode minicorpus|sections --data_directory_path ... --dataset_name ... \
    --file_statistics_folder_path ... --source_plan_file_path <mini-corpus plan> --plan_file_path <output plan> \
    [--workers N] [--overwrite]
```
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

from ablation_utils import NORM_METHOD_KEYS, file_md5, get_code_version, get_tokenized_dataset_path, load_plan
from build_minicorpus import anndata_io, repro_commit, sha256
from corpus_ablation_utils import (FILE_STATISTICS_RECORD_FILE_NAME, MINICORPUS_PROVENANCE_FILE_NAME,
                                   write_file_statistics_plan)
from prepare_xhs1022_eval_silver import RECORD_FILE_NAME as SECTIONS_RECORD_FILE_NAME

FORMAT = "terra_minicorpus_file_statistics_v1"
MODES = ("minicorpus", "sections")
# Text of TERRA's error when the Seurat v3 LOESS fit of a file fails (compute_file_statistics)
LOESS_FAILURE_TEXT = "LOESS fit"
STATISTICS_SUFFIX = ".npz"


def seurat_loess_span(tokenizations: dict) -> float | None:
    """The LOESS span of the Seurat v3 tokenizations (of `load_plan`); None if there is none. Each must state its span
    (None would be TERRA's default) and all the same."""
    spans = {name: tokenization["seurat_loess_span"] for name, tokenization in tokenizations.items()
             if "seurat_v3" in [tokenization[key] for key in NORM_METHOD_KEYS]}
    if not spans:
        return None
    unset = sorted(name for name, span in spans.items() if span is None)
    if unset:
        raise ValueError(f"The Seurat v3 tokenizations {unset} of the plan state no seurat_loess_span (the tokenizer "
                         "would use its default): set it in the plan's tokenizer_options.")
    if len({float(span) for span in spans.values()}) > 1:
        raise ValueError(f"The Seurat v3 tokenizations of the plan have different LOESS spans {spans}: one folder of "
                         "statistics holds one span.")
    return float(next(iter(spans.values())))


def silver_files(silver_folder_path: Path) -> list[str]:
    """The h5ad files the tokenizer reads from a silver folder (relative paths)."""
    return sorted(str(path.relative_to(silver_folder_path)) for path in silver_folder_path.glob("**/*.h5ad"))


def minicorpus_tasks(silver_folder_path: Path) -> tuple[list[dict], dict]:
    """One task per mini-corpus file of the build record (statistics of its source file), and the input record."""
    record_file_path = silver_folder_path / MINICORPUS_PROVENANCE_FILE_NAME
    if not record_file_path.is_file():
        raise FileNotFoundError(f"{record_file_path} does not exist: build_minicorpus.py has not finished.")
    build = json.loads(record_file_path.read_text())
    entries = build["sections"]
    files = [entry.get("file") for entry in entries]
    if None in files or len(set(files)) != len(files) or set(files) != set(build["silver_file_md5s"]):
        raise ValueError(f"{record_file_path}: its sections do not name each written file once.")
    found = silver_files(silver_folder_path)
    if found != sorted(files):
        raise ValueError(f"The tokenizer would read {len(found)} h5ad files from {silver_folder_path}, but the build "
                         f"record lists {len(files)} (only in the folder: {sorted(set(found) - set(files))[:5]}; only "
                         f"in the record: {sorted(set(files) - set(found))[:5]}).")
    tasks = [{"name": Path(entry["file"]).stem, "source_file": str(entry["source_file"]),
              "tokenized_file": str(silver_folder_path / entry["file"]), "n_obs": int(entry["n_section_cells"]),
              "label": f"{entry['section']}" + (f" (part {entry['part']} of {entry['n_parts']})" if entry.get("part")
                                                else "")}
             for entry in entries]
    return tasks, {"record_file_path": str(record_file_path.resolve()), "record_sha256": sha256(record_file_path)}


def section_tasks(silver_folder_path: Path) -> tuple[list[dict], dict]:
    """One task per section file of the folder's record (statistics of the file itself), and the input record."""
    record_file_path = silver_folder_path / SECTIONS_RECORD_FILE_NAME
    if not record_file_path.is_file():
        raise FileNotFoundError(f"{record_file_path} does not exist: prepare_xhs1022_eval_silver.py writes it last.")
    sections = json.loads(record_file_path.read_text())["sections"]
    files = sorted(f"{section}.h5ad" for section in sections)
    found = silver_files(silver_folder_path)
    if found != files:
        raise ValueError(f"The tokenizer would read {len(found)} h5ad files from {silver_folder_path}, but its record "
                         f"{record_file_path.name} lists {len(files)} sections (only in the folder: "
                         f"{sorted(set(found) - set(files))[:5]}; only in the record: "
                         f"{sorted(set(files) - set(found))[:5]}).")
    tasks = [{"name": section, "source_file": str(silver_folder_path / f"{section}.h5ad"),
              "tokenized_file": str(silver_folder_path / f"{section}.h5ad"), "n_obs": int(info["n_cells"]),
              "label": section}
             for section, info in sections.items()]
    return tasks, {"record_file_path": str(record_file_path.resolve()), "record_sha256": sha256(record_file_path)}


def genes_and_count_dtype(file_path: Path | str) -> tuple:
    """var['ensembl_id'] and the dtype of X of an h5ad file (without reading X)."""
    import h5py
    read_elem, _ = anndata_io()
    with h5py.File(file_path, "r") as file:
        var = read_elem(file["var"])
        x = file["X"]
        dtype = x["data"].dtype if isinstance(x, h5py.Group) else x.dtype
    return var["ensembl_id"].astype(str).to_numpy(), str(dtype)


def compute_statistics(task: dict) -> dict:
    """The statistics of one file (TERRA's compute_file_statistics), checked and written as <folder>/<name>.npz. A
    failed LOESS fit is returned (all files are computed before the job stops); any other error is raised."""
    from terra.tokenizers.file_statistics import (check_file_statistics, compute_file_statistics,
                                                  write_file_statistics)
    started = time.time()
    block_bytes = {} if task["block_bytes"] is None else {"block_bytes": task["block_bytes"]}
    try:
        statistics = compute_file_statistics(task["source_file"], task["seurat_loess_span"], **block_bytes)
    except ValueError as error:
        if LOESS_FAILURE_TEXT in str(error):
            return {"name": task["name"], "label": task["label"], "source_file": task["source_file"],
                    "loess_failure": str(error)}
        raise
    if statistics["n_obs"] != task["n_obs"]:
        raise ValueError(f"{task['source_file']}: {statistics['n_obs']} cells pass the filter, but the record holds "
                         f"{task['n_obs']} for {task['tokenized_file']}.")
    ensembl_ids, x_dtype = genes_and_count_dtype(task["tokenized_file"])
    check_file_statistics(statistics, ensembl_ids, x_dtype, seurat_loess_span=task["seurat_loess_span"],
                          require_seurat=task["seurat_loess_span"] is not None, require_pearson=True,
                          label=f"'{task['tokenized_file']}' (statistics of '{task['source_file']}')")
    written = write_file_statistics(statistics, task["folder_path"], task["name"])
    return {"name": task["name"], "label": task["label"], "statistics_file": written.name,
            "tokenized_file": Path(task["tokenized_file"]).name, "source_file": task["source_file"],
            "source_file_resolved": os.path.realpath(task["source_file"]), "source_md5": file_md5(task["source_file"]),
            "n_obs": int(statistics["n_obs"]), "n_vars": int(statistics["n_vars"]), "x_dtype": statistics["x_dtype"],
            "seconds": round(time.time() - started, 1)}


def is_written_here(path: Path) -> bool:
    """Files of a statistics folder that this script (TERRA's writers) writes: statistics files, the record and their
    temporary files."""
    name = path.name
    return (name == FILE_STATISTICS_RECORD_FILE_NAME or (name.endswith(STATISTICS_SUFFIX) and not name.startswith("."))
            or (name.startswith(".") and name.endswith(".tmp")
                and (STATISTICS_SUFFIX in name or FILE_STATISTICS_RECORD_FILE_NAME in name)))


def main(args):
    started = time.time()
    data_directory_path = Path(args.data_directory_path)
    silver_folder_path = data_directory_path / "silver" / args.dataset_name
    folder_path = Path(args.file_statistics_folder_path)
    if not folder_path.is_absolute():
        raise ValueError(f"--file_statistics_folder_path must be an absolute path, not {folder_path}.")
    if folder_path.resolve() == silver_folder_path.resolve():
        raise ValueError("The statistics folder must not be the silver folder the tokenizer reads.")
    record_file_path = folder_path / FILE_STATISTICS_RECORD_FILE_NAME
    try:
        import terra.tokenizers.file_statistics  # noqa: F401
    except ImportError as error:
        raise ImportError("The TERRA on PYTHONPATH has no terra.tokenizers.file_statistics: put the file statistics "
                          "export (setup_code.sh with a file statistics env file) first on PYTHONPATH.") from error

    # The plan of the file statistics tokenizations (named as in the plan it is derived from) and their LOESS span
    write_file_statistics_plan(args.source_plan_file_path, args.plan_file_path)
    source_tokenizations, _ = load_plan(args.source_plan_file_path)
    tokenizations, _ = load_plan(args.plan_file_path)
    renamed = [name for name, tokenization in tokenizations.items()
               if get_tokenized_dataset_path(tokenization, data_directory_path, args.dataset_name)
               != get_tokenized_dataset_path(source_tokenizations[name], data_directory_path, args.dataset_name)]
    if renamed:
        raise ValueError(f"The derived plan names the datasets of {renamed} otherwise than {args.source_plan_file_path}.")
    span = seurat_loess_span(tokenizations)
    print(f"File statistics plan {args.plan_file_path}: {len(tokenizations)} tokenizations ({', '.join(tokenizations)});"
          f" Seurat v3 LOESS span {span}.", flush=True)

    # The files the statistics are for and the files they are computed from
    tasks, inputs = (minicorpus_tasks if args.mode == "minicorpus" else section_tasks)(silver_folder_path)
    missing = sorted(task["source_file"] for task in tasks if not Path(task["source_file"]).is_file())
    if missing:
        raise FileNotFoundError(f"{len(missing)} files the statistics are computed from do not exist (e.g. "
                                f"{missing[:3]}).")
    names = sorted(task["name"] for task in tasks)
    if len(set(names)) != len(names):
        raise ValueError(f"Files of {silver_folder_path} share a stem; the tokenizer finds statistics by stem.")
    expected = {"format": FORMAT, "mode": args.mode, "dataset_name": args.dataset_name,
                "code_version": get_code_version(), "repro_commit": repro_commit(), "seurat_loess_span": span,
                "tokenizations": list(tokenizations), "inputs": inputs}
    print(f"{len(tasks)} files of {silver_folder_path} ({args.mode}: statistics of "
          f"{'their source files' if args.mode == 'minicorpus' else 'the files themselves'}); TERRA "
          f"{expected['code_version']}.", flush=True)

    # A complete folder of the same inputs is only reported
    if record_file_path.is_file() and not args.overwrite:
        record = json.loads(record_file_path.read_text())
        metadata = record.get("metadata") or {}
        differing = [key for key in expected if key != "repro_commit" and metadata.get(key) != expected[key]]
        if sorted(record.get("files") or {}) != [f"{name}{STATISTICS_SUFFIX}" for name in names]:
            differing.append("files")
        if differing:
            raise FileExistsError(f"{folder_path} holds statistics of other inputs (its record differs in {differing});"
                                  " --overwrite recomputes them.")
        print(f"{folder_path} is complete: {record['n_files']} statistics files, record sha256 "
              f"{sha256(record_file_path)}; nothing to do (--overwrite recomputes them).")
        return
    if folder_path.is_dir():
        others = sorted(path.name for path in folder_path.iterdir() if not is_written_here(path))
        if others:
            raise FileExistsError(f"{folder_path} holds files this script does not write: {others[:5]}.")
        leftovers = sorted(path.name for path in folder_path.iterdir())
        if leftovers and not args.overwrite:
            raise FileExistsError(f"{folder_path} holds statistics without a record (e.g. {leftovers[:3]}): an "
                                  "incomplete run; rerun with --overwrite.")
        # The record first, so that a run that stops while removing never leaves a record next to other files
        record_file_path.unlink(missing_ok=True)
        for path in folder_path.iterdir():
            path.unlink()
    folder_path.mkdir(parents=True, exist_ok=True)

    # The statistics, largest files first
    for task in tasks:
        task.update(seurat_loess_span=span, folder_path=str(folder_path), block_bytes=args.block_bytes)
    tasks.sort(key=lambda task: -os.path.getsize(task["source_file"]))
    results, failures = [], []
    context = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers), mp_context=context) as executor:
        futures = [executor.submit(compute_statistics, task) for task in tasks]
        try:
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                position = len(results) + len(failures) + 1
                if "loess_failure" in result:
                    failures.append(result)
                    print(f"[{position}/{len(tasks)}] {result['label']}: LOESS FAILED on {result['source_file']}",
                          flush=True)
                    continue
                results.append(result)
                print(f"[{position}/{len(tasks)}] {result['label']}: {result['n_obs']:,} cells, {result['n_vars']:,} "
                      f"genes ({result['x_dtype']}) of {result['source_file']} -> {result['statistics_file']}; "
                      f"{result['seconds']} s", flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    if failures:
        raise ValueError(f"The Seurat v3 LOESS fit (span {span}) failed on {len(failures)} of {len(tasks)} files; no "
                         "record was written (there is no fallback; report this before going on):\n"
                         + "\n".join(f"  {failure['label']}: {failure['loess_failure']}" for failure in
                                     sorted(failures, key=lambda failure: failure["name"])))

    # The record, last
    from terra.tokenizers.file_statistics import write_file_statistics_record
    results.sort(key=lambda result: result["name"])
    metadata = {**expected, "files": {result["name"]: {key: result[key] for key in [
        "tokenized_file", "source_file", "source_file_resolved", "source_md5", "n_obs", "n_vars", "x_dtype"]}
        for result in results}}
    write_file_statistics_record(folder_path, names=names, metadata=metadata)
    cells = [result["n_obs"] for result in results]
    print(f"Wrote the statistics of {len(results)} files ({len({result['label'].split(' ')[0] for result in results})} "
          f"sections; {min(cells):,}-{max(cells):,} cells each) and {FILE_STATISTICS_RECORD_FILE_NAME} (sha256 "
          f"{sha256(record_file_path)}) to {folder_path} in {time.time() - started:.0f} s.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seurat v3 / Pearson residual statistics of the full source files of "
                                                 "the mini-corpus files (or of full sections).")
    parser.add_argument("--mode", type=str, choices=MODES, required=True,
                        help="minicorpus: statistics of the source file of each mini-corpus file (build record); "
                             "sections: each file is a full section (the xhs1022 evaluation set), statistics of the "
                             "file itself.")
    parser.add_argument("--data_directory_path", type=str, required=True, help="DATASETS root (silver/ below it).")
    parser.add_argument("--dataset_name", type=str, required=True,
                        help="The dataset whose files are tokenized with the statistics (its silver folder).")
    parser.add_argument("--file_statistics_folder_path", type=str, required=True,
                        help="Output folder of the statistics and their record (FILE_STATISTICS_FOLDER_PATH).")
    parser.add_argument("--source_plan_file_path", type=str, required=True,
                        help="The plan the tokenizations are taken from (the mini-corpus plan, "
                             "MINICORPUS_PLAN_FILE_PATH).")
    parser.add_argument("--plan_file_path", type=str, required=True,
                        help="Output: the plan of its file statistics tokenizations (PLAN_FILE_PATH).")
    parser.add_argument("--workers", type=int, default=int(os.environ.get("LSB_DJOB_NUMPROC", 1)),
                        help="Parallel files (default: the job's slots).")
    parser.add_argument("--block_bytes", type=int, default=None,
                        help="Largest dense block of the Seurat v3 gene statistics in bytes (default: TERRA's).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Recompute, removing the folder's statistics and record first.")
    main(parser.parse_args())
