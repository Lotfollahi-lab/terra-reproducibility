"""
This script builds the mini-corpus of the corpus ablation campaign (`generate_corpus_ablation_runs.py`): the silver data
of the variants whose tokenization the tokenized corpus does not hold (the normalization arms and the
cell-neighborhood tokenizer). The campaign trains on the index cells of a training subset of the corpus
(`subsample_train_split.py`, e.g. train_sub0p1pct: about 96,000 cells of all 416 training sections); each row a model
reads holds an index cell and its nearest neighbours. Re-tokenizing whole sections for these arms would mean
tokenizing all 96M training cells, so the mini-corpus keeps, per section, only the index cells and their
`--n_neighs` nearest neighbours, which is all that the tokenization of an index cell reads (its own counts, its
neighbours' counts and their coordinates).

Per section (a silver file of the corpus, named by `uns['dataset_id']` and `uns['batch']` as the tokenizer names its
batch special value), as the corpus tokenizer saw it:
- the cells that pass TERRA's filter (`filter_pass == 1` if the column exists; the corpus rows of the section),
- their k-nearest-neighbour graph from TERRA's `construct_neighbor_graph` with the tokenizer's arguments (`n_neighs`,
  no radius, no Delaunay, no self loops) on `obsm['spatial']`,
- the index cells (the subset's cell ids, read from the corpus) and their neighbours, in file order, are written to
  `<data directory>/silver/<mini-corpus name>/<section>.h5ad` with all obs columns (plus `minicorpus_index`, True for
  index cells), var, uns and obsm of the source file; X is the source's raw counts at these rows, in canonical CSR
  without stored zeros (the corpus was tokenized with `eliminate_stored_zeros`; layers, obsp, varm, varp and raw are
  not copied).
A section stored in several silver files (e.g. one section of dataset 47 in the folders xho47-S1-1b_1p and
xho47-S2-1b_1p, both with uns batch 'batch0') was tokenized file by file: the corpus tokenizer built each file's
neighbour graph on its own. Each of its files with index cells therefore becomes its own mini-corpus file,
`<section>__part<k>of<n>.h5ad` (k-th of the section's n files in path order), built as above from that file. The
index cells are assigned to the files by cell id, which must be unique over the section's passing cells (the corpus
refuses duplicate cell ids), and the files' passing cells must add up to the section's parent rows.
Checks (the job stops on any): the subset split passes TERRA's identity check against the corpus; every section of the
subset has a silver file; the passing cells of its files equal the section's parent rows of the subset's composition
table (N_parent) and its index cells the subset's quota (n); every index cell is found once among them; no mini-corpus
cell lacks a detected gene of the token dictionary (its segment would be dropped as a neighbour: the corpus kept such
segments with `pad_empty_neighbors`); and each index cell's neighbours recomputed on the mini-corpus file equal those on
the full section, as the tokenizer orders them (by distance, then file order). Neighbours can only differ where
distances tie at the k-th neighbour (sklearn picks one of the tied cells, depending on the cells present); such cells
are counted per section and the job stops if more than `--max_neighbor_mismatches` index cells (default 0.1 %) differ.

Normalization factors: the mini-corpus is tokenized with the corpus training norm factors (tie_break_mean, mean,
nonzero_mean and their gene-corrected read depth versions), copied to `--minicorpus_norm_factor_file_path` with
`<copy>.done` (written last, `submit_tokenization.sh` waits for it). The tokenizer looks up the factor of every
probed gene of a file (also genes without counts) and divides by it, so every gene of the mini-corpus files needs a
finite, positive value in each factor column the plan's mini-corpus tokenizations read: checked before any section is
built. A gene that is never detected in the corpus training cells has no value (NaN). Its counts are zero in every
mini-corpus cell, so any finite value gives the same tokens, but NaN would put NaN entries into the sparse ranking
path. Such genes stop the job, unless `--fill_undetected_factors` writes them as 1.0 into the copy (only genes with
n_nonzero_cells 0 in the factor file, and checked to be zero in every mini-corpus cell). The copy then differs from
the corpus file, so the mini-corpus run configs must name it (`generate_corpus_ablation_runs.py
--minicorpus_norm_factor_file_path`); without the option the copy is byte-identical (checked by sha256) and the
configs may keep the corpus file.

Per-file statistics: the per-cell and factor-based normalizations (read depth, gene-corrected read depth, mean, nonzero
mean, shifted log) give the index cells their corpus values from the mini-corpus files. Seurat v3 (gene means,
variances and their LOESS fit) and analytic Pearson residuals (gene sums, total counts and the clip at sqrt(n_cells))
take statistics of the file the tokenizer reads, which would be the mini-corpus file (its index cells and their
neighbours, spatially clustered, about 1 % of the section; their LOESS fit can fail). Their 6 tokenizations are
therefore made with the statistics of each mini-corpus file's full source file (`compute_minicorpus_file_statistics.py`
from the build record's `source_file`, `tokenize_dataset.py --file_statistics_folder_path`, the file statistics env
file; FARM_minicorpus.md section 10), which gives the index cells the rows of a tokenization of the full sections. The
cells and neighbour counts per section are recorded.

Also writes `--minicorpus_plan_file_path`, the plan `tokenize_dataset.py` tokenizes the mini-corpus with (only the
mini-corpus tokenizations, ties broken by the corpus tie-break column; `corpus_ablation_utils.minicorpus_plan`), and
in the silver folder `minicorpus_index_cells.tsv` (cell_id, section, corpus_row, file) and `minicorpus_provenance.json`
(inputs, versions, per-section counts and checks, the md5 of every section file; written last, before the factor
copy's `.done`). A rerun with complete outputs does nothing; incomplete outputs need `--overwrite`.

Usage (`build_minicorpus.lsf` runs it on a farm22 CPU node with the values of datasets/minicorpus_sub0p1pct.env):
```bash
python build_minicorpus.py --corpus_dataset_path ... --subset_split_file_path ... --silver_directory_path ... \
    --corpus_dataset_names_file_path ... --minicorpus_name ... --token_dictionary_file_path ... \
    --norm_factor_file_path ... --minicorpus_norm_factor_file_path ... --plan_file_path ... \
    --minicorpus_plan_file_path ... [--n_neighs 10] [--workers N] [--fill_undetected_factors] [--overwrite] [--dry_run]
```
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ablation_utils import file_md5, get_code_version, load_plan
from corpus_ablation_utils import (MINICORPUS_INDEX_COLUMN, MINICORPUS_INDEX_FILE_NAME,
                                   MINICORPUS_PROVENANCE_FILE_NAME, data_source, minicorpus_dataset_path,
                                   minicorpus_silver_folder_path, minicorpus_tokenizations, write_minicorpus_plan)

PROVENANCE_FORMAT = "terra_minicorpus_v1"
# Factor column of a gene normalization ('mean' / 'nonzero_mean') after a cell normalization, as the tokenizer reads it
CELL_NORM_FACTOR_PREFIX = {None: "", "read_depth": "read_depth_", "gene_corrected_read_depth": "gene_corrected_read_depth_",
                           "cell_area": "cell_area_"}
FILLED_FACTOR_VALUE = 1.0
NOT_COPIED_ELEMENTS = ("layers", "obsp", "varm", "varp", "raw")


# ---- helpers shared with the workers

def anndata_io():
    """`read_elem` and `sparse_dataset` of the installed anndata (anndata.io since 0.11, before anndata.experimental)."""
    try:
        from anndata.io import read_elem, sparse_dataset
    except ImportError:
        from anndata.experimental import read_elem, sparse_dataset
    return read_elem, sparse_dataset


def section_id_of_file(file_path: Path | str) -> str:
    """The section (batch id) of a silver file as the tokenizer names its batch special value and harmonize_batch its
    cell ids: '<uns dataset_id>_<uns batch>'."""
    import h5py
    read_elem, _ = anndata_io()
    with h5py.File(file_path, "r") as file:
        dataset_id, batch = read_elem(file["uns"]["dataset_id"]), read_elem(file["uns"]["batch"])
    dataset_id = dataset_id.decode() if isinstance(dataset_id, bytes) else dataset_id
    batch = batch.decode() if isinstance(batch, bytes) else batch
    return f"{dataset_id}_{batch}"


def var_gene_ids(file_path: Path | str) -> np.ndarray:
    """`var['ensembl_id']` of a silver file."""
    import h5py
    read_elem, _ = anndata_io()
    with h5py.File(file_path, "r") as file:
        var = read_elem(file["var"])
    return var["ensembl_id"].astype(str).to_numpy()


def knn_graph(coords: np.ndarray, n_neighs: int):
    """Connectivities and distances (CSR) of the k-nearest-neighbour graph exactly as the tokenizers compute it."""
    import anndata as ad
    import scipy.sparse as sp
    from terra.preprocessors.graph import construct_neighbor_graph
    adata = ad.AnnData(X=sp.csr_matrix((coords.shape[0], 1), dtype=np.float32), obsm={"spatial": coords})
    adata = construct_neighbor_graph(adata, n_neighs=n_neighs, radius=None, delaunay=False, include_self_loop=False,
                                     compute_neighbor_counts=False)
    return sp.csr_matrix(adata.obsp["spatial_connectivities"]), sp.csr_matrix(adata.obsp["spatial_distances"])


def ordered_neighbors(connectivities, distances, row: int) -> np.ndarray:
    """Neighbours of a cell in the order the cell-graph tokenizer puts their segments: the stored connectivities of its
    row (column order) sorted stably by distance (a zero distance, e.g. of duplicate coordinates, sorts first; the
    tokenizer gives it 1e-9, which sorts the same)."""
    start, end = connectivities.indptr[row], connectivities.indptr[row + 1]
    neighbors = connectivities.indices[start:end][connectivities.data[start:end] != 0]
    neighbors = np.sort(neighbors)
    neighbor_distances = np.asarray(distances[row, neighbors].todense()).ravel() if len(neighbors) else np.zeros(0)
    return neighbors[np.argsort(neighbor_distances, kind="stable")]


def subset_rows(value, rows: np.ndarray):
    """Rows of an obsm entry (array or DataFrame)."""
    return value.iloc[rows] if hasattr(value, "iloc") else value[rows]


def read_x_rows(x_element, rows: np.ndarray):
    """Rows (ascending) of a silver file's X, as canonical CSR."""
    import h5py
    import scipy.sparse as sp
    read_elem, sparse_dataset = anndata_io()
    if isinstance(x_element, h5py.Group):
        try:
            x = sparse_dataset(x_element)[rows]
        # (AttributeError: backed row selection of anndata 0.12.2 with scipy 1.17)
        except (AttributeError, TypeError, ValueError, IndexError, NotImplementedError):
            x = read_elem(x_element)[rows]
    else:
        x = x_element[rows]
    x = sp.csr_matrix(x)
    x.sum_duplicates()
    x.sort_indices()
    return x


def build_section(task: dict) -> dict:
    """Build (or with dry_run only check) the mini-corpus file of one section; returns its counts and checks."""
    import anndata as ad
    import h5py

    started = time.time()
    section, source_file_path = task["section"], Path(task["silver_file_path"])
    index_cell_ids = np.asarray(task["index_cell_ids"], dtype=str)
    read_elem, _ = anndata_io()
    with h5py.File(source_file_path, "r") as file:
        obs = read_elem(file["obs"])
        var = read_elem(file["var"])
        uns = read_elem(file["uns"]) if "uns" in file else {}
        obsm = {key: read_elem(file["obsm"][key]) for key in file["obsm"].keys()} if "obsm" in file else {}
        not_copied = [key for key in NOT_COPIED_ELEMENTS
                      if key in file and (not isinstance(file[key], h5py.Group) or len(file[key].keys()))]
        if "spatial" not in obsm or "cell_id" not in obs.columns:
            raise ValueError(f"{source_file_path}: no obsm['spatial'] or obs['cell_id'].")
        # TERRA's filter_cells: the cells with filter_pass == 1, all cells without the column
        passing = (np.where(obs["filter_pass"].values == 1)[0] if "filter_pass" in obs.columns
                   else np.arange(obs.shape[0]))
        if task["n_parent"] is not None and len(passing) != task["n_parent"]:
            raise ValueError(f"{section} ({source_file_path}): {len(passing)} cells pass the filter, but the corpus "
                             f"holds {task['n_parent']} rows of the section (composition table): another silver file?")
        passing_cell_ids = obs["cell_id"].astype(str).to_numpy()[passing]
        lookup = pd.Index(passing_cell_ids)
        if not lookup.is_unique:
            raise ValueError(f"{source_file_path}: duplicate cell ids among the passing cells.")
        index_positions = lookup.get_indexer(index_cell_ids)
        if (index_positions < 0).any():
            raise ValueError(f"{section}: {int((index_positions < 0).sum())} index cells (e.g. "
                             f"{index_cell_ids[index_positions < 0][:3].tolist()}) are not passing cells of "
                             f"{source_file_path}.")
        coords = np.asarray(subset_rows(obsm["spatial"], passing))
        connectivities, distances = knn_graph(coords, task["n_neighs"])
        full_neighbors = [ordered_neighbors(connectivities, distances, row) for row in index_positions]
        n_short = sum(len(neighbors) != task["n_neighs"] for neighbors in full_neighbors)
        mini_positions = np.unique(np.concatenate([index_positions, *full_neighbors]).astype(np.int64))
        source_rows = passing[mini_positions]
        x = read_x_rows(file["X"], source_rows)
    del connectivities, distances

    n_stored_zeros = int((x.data == 0).sum())
    if n_stored_zeros:
        x.eliminate_zeros()
    gene_ids = var["ensembl_id"].astype(str).to_numpy()
    in_vocabulary = np.isin(gene_ids, task["vocabulary_gene_ids"])
    n_detected = np.asarray((x[:, np.flatnonzero(in_vocabulary)] > 0).sum(axis=1)).ravel()
    if (n_detected == 0).any():
        raise ValueError(f"{section}: {int((n_detected == 0).sum())} mini-corpus cells have no detected gene of the "
                         "token dictionary (the corpus kept their segments as padding with pad_empty_neighbors; the "
                         "mini-corpus tokenization would drop them).")
    filled = np.isin(gene_ids, task["filled_gene_ids"])
    if filled.any() and x[:, np.flatnonzero(filled)].nnz:
        raise ValueError(f"{section}: genes whose factors were filled ({gene_ids[filled].tolist()[:5]}) have counts in "
                         "mini-corpus cells; their factor value matters.")

    obs_mini = obs.iloc[source_rows].copy()
    is_index = np.zeros(len(source_rows), dtype=bool)
    is_index[np.searchsorted(mini_positions, index_positions)] = True
    obs_mini[MINICORPUS_INDEX_COLUMN] = is_index
    obsm_mini = {key: subset_rows(value, source_rows) for key, value in obsm.items()}
    uns = dict(uns)
    uns["minicorpus"] = {"section": section, "source_file": str(source_file_path), "n_neighs": int(task["n_neighs"]),
                         "n_section_cells": int(len(passing)), "n_index_cells": int(len(index_positions)),
                         "part": int(task.get("part") or 1), "n_parts": int(task.get("n_parts", 1))}

    # The neighbours on the mini-corpus file, as the tokenizer will compute them
    mini_coords = np.asarray(subset_rows(obsm["spatial"], source_rows))
    mini_connectivities, mini_distances = knn_graph(mini_coords, task["n_neighs"])
    mini_index_rows = np.flatnonzero(is_index)
    mini_cell_ids = passing_cell_ids[mini_positions]
    index_order = np.argsort(index_positions)  # mini rows of the index cells are in file order
    n_set_mismatch = n_order_mismatch = 0
    mismatch_examples = []
    for mini_row, task_row in zip(mini_index_rows, index_order):
        expected = passing_cell_ids[full_neighbors[task_row]]
        found = mini_cell_ids[ordered_neighbors(mini_connectivities, mini_distances, mini_row)]
        if set(expected) != set(found):
            n_set_mismatch += 1
        elif not np.array_equal(expected, found):
            n_order_mismatch += 1
        else:
            continue
        if len(mismatch_examples) < 3:
            mismatch_examples.append(str(index_cell_ids[task_row]))

    result = {"section": section, "part": task.get("part"), "n_parts": task.get("n_parts", 1),
              "source_file": str(source_file_path), "n_cells_file": int(obs.shape[0]),
              "n_section_cells": int(len(passing)), "n_index_cells": int(len(index_positions)),
              "n_minicorpus_cells": int(len(source_rows)), "n_genes": int(len(gene_ids)),
              "n_index_cells_with_fewer_neighbors": int(n_short), "n_neighbor_set_mismatches": int(n_set_mismatch),
              "n_neighbor_order_mismatches": int(n_order_mismatch), "neighbor_mismatch_examples": mismatch_examples,
              "n_stored_zeros_removed": n_stored_zeros, "not_copied": not_copied, "file": None, "md5": None}
    if not task["dry_run"]:
        output_file_path = Path(task["output_folder_path"]) / task["output_file_name"]
        temporary_file_path = output_file_path.with_name(f".{output_file_path.name}.tmp")
        mini = ad.AnnData(X=x, obs=obs_mini, var=var, uns=uns, obsm=obsm_mini)
        mini.write_h5ad(temporary_file_path)
        os.replace(temporary_file_path, output_file_path)
        result.update({"file": output_file_path.name, "md5": file_md5(output_file_path)})
    result["seconds"] = round(time.time() - started, 1)
    return result


# ---- main process

def sha256(file_path: Path | str) -> str:
    digest = hashlib.sha256()
    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(1 << 23), b""):
            digest.update(block)
    return digest.hexdigest()


def repro_commit() -> str | None:
    """The terra-reproducibility commit of this script: REPRO_COMMIT at the top of a git-archive export, else git."""
    root = Path(__file__).resolve().parents[3]
    if (root / "REPRO_COMMIT").exists():
        return (root / "REPRO_COMMIT").read_text().strip()
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def composition_file_path_of(subset_split_file_path: Path) -> Path:
    """The composition table that subsample_train_split.py writes next to a subset split."""
    name = subset_split_file_path.name
    if "_precomputed_split_" not in name or not name.endswith(".pkl"):
        raise ValueError(f"{subset_split_file_path} is not named <corpus>_precomputed_split_<subset>.pkl.")
    corpus_name, subset = name[:-len(".pkl")].split("_precomputed_split_", 1)
    return subset_split_file_path.with_name(f"{corpus_name}_subsample_{subset}_composition.tsv")


def read_index_cells(corpus_dataset_path: Path, subset_split_file_path: Path) -> pd.DataFrame:
    """Cell id, section and corpus row of every index cell of the subset (TERRA checks the split against the corpus)."""
    from datasets import load_from_disk
    from terra.datasets.utils import _batch_ids_from_cell_ids, _cell_ids_at, _read_precomputed_split

    dataset = load_from_disk(str(corpus_dataset_path))
    rows, record = _read_precomputed_split(str(subset_split_file_path), dataset, as_arrays=True)
    if record is None:
        raise ValueError(f"{subset_split_file_path} is a legacy split without identity record.")
    rows = np.asarray(rows, dtype=np.int64)
    if rows.ndim != 1 or len(rows) == 0 or (np.diff(rows) <= 0).any() or rows[0] < 0 or rows[-1] >= len(dataset):
        raise ValueError(f"{subset_split_file_path}: the rows are not ascending rows of the corpus.")
    print(f"Reading the cell ids of {len(rows):,} subset rows of {corpus_dataset_path} ({len(dataset):,} rows)...",
          flush=True)
    cell_ids = np.asarray(_cell_ids_at(dataset, rows.tolist()), dtype=str)
    if len(set(cell_ids)) != len(cell_ids):
        raise ValueError("The subset holds duplicate cell ids.")
    return pd.DataFrame({"cell_id": cell_ids, "section": _batch_ids_from_cell_ids(cell_ids), "corpus_row": rows})


def read_composition(composition_file_path: Path) -> pd.DataFrame:
    """Per section: parent rows (N_parent) and subset quota (n) of subsample_train_split.py's composition table."""
    table = pd.read_csv(composition_file_path, sep="\t", skiprows=1, quoting=3, dtype={"section": str})
    missing = {"section", "N_parent", "n"} - set(table.columns)
    if missing:
        raise ValueError(f"{composition_file_path} lacks the columns {sorted(missing)}.")
    return table.set_index("section")[["N_parent", "n"]]


def map_sections_to_files(silver_directory_path: Path, dataset_names: list[str], sections: set) -> dict:
    """The silver files of every wanted section (in path order), from the uns of every h5ad file of the corpus
    datasets' silver folders (the files the corpus tokenizer read); usually one, several for a section stored in
    several files (`split_section_by_file`)."""
    files = {}
    missing_folders = [name for name in dataset_names if not (silver_directory_path / name).is_dir()]
    if missing_folders:
        raise FileNotFoundError(f"Silver folders of corpus datasets are missing: {missing_folders[:5]} "
                                f"({len(missing_folders)} of {len(dataset_names)}).")
    for name in dataset_names:
        for file_path in sorted((silver_directory_path / name).glob("**/*.h5ad")):
            files.setdefault(section_id_of_file(file_path), []).append(file_path)
    unmatched = sorted(section for section in sections if section not in files)
    if unmatched:
        raise ValueError(f"Sections without a silver file: {unmatched[:5]} ({len(unmatched)}).")
    return {section: sorted(files[section]) for section in sections}


def split_section_by_file(section: str, file_paths: list, index_cell_ids, n_parent: int | None) -> list[dict]:
    """
    The parts of a section stored in several silver files: per file (in the given order) with index cells, its
    1-based number among the section's files, the file, its passing cells (TERRA's filter) and the index cells among
    them. The index cells are assigned by cell id, which must be unique over the passing cells of all the files (the
    corpus holds no duplicate cell ids); every index cell must be in one file, and the files' passing cells must add up
    to `n_parent` (the section's corpus rows; not checked if None).
    """
    import h5py
    read_elem, _ = anndata_io()
    passing_ids = []
    for file_path in file_paths:
        with h5py.File(file_path, "r") as file:
            obs = read_elem(file["obs"])
        if "cell_id" not in obs.columns:
            raise ValueError(f"{file_path}: no obs['cell_id'].")
        passing = obs[obs["filter_pass"].values == 1] if "filter_pass" in obs.columns else obs
        passing_ids.append(passing["cell_id"].astype(str).to_numpy())
    names = [str(path) for path in file_paths]
    all_ids = np.concatenate(passing_ids)
    unique_ids, counts = np.unique(all_ids, return_counts=True)
    if (counts > 1).any():
        raise ValueError(f"Section {section} is stored in {len(names)} silver files ({names}), and "
                         f"{int((counts > 1).sum()):,} passing cell ids occur more than once among them (e.g. "
                         f"{unique_ids[counts > 1][:3].tolist()}), so the index cells cannot be assigned to their "
                         "files by cell id. Report this before going on.")
    sizes = [len(ids) for ids in passing_ids]
    if n_parent is not None and sum(sizes) != n_parent:
        raise ValueError(f"Section {section}: its {len(names)} silver files ({names}) hold {sizes} passing cells, "
                         f"{sum(sizes)} in all, but the corpus holds {n_parent} rows of the section (composition "
                         "table).")
    index_cell_ids = np.asarray(index_cell_ids, dtype=str)
    part_of_cell = np.full(len(index_cell_ids), -1)
    for part, ids in enumerate(passing_ids):
        part_of_cell[pd.Index(ids).get_indexer(index_cell_ids) >= 0] = part
    if (part_of_cell < 0).any():
        raise ValueError(f"Section {section}: {int((part_of_cell < 0).sum())} index cells (e.g. "
                         f"{index_cell_ids[part_of_cell < 0][:3].tolist()}) are not passing cells of its files "
                         f"{names}.")
    return [{"part": part + 1, "n_parts": len(names), "silver_file_path": names[part], "n_parent": sizes[part],
             "index_cell_ids": index_cell_ids[part_of_cell == part].tolist()}
            for part in range(len(names)) if (part_of_cell == part).any()]


def section_file_name(section: str, part: int | None, n_parts: int) -> str:
    """Mini-corpus file of a section, or of the k-th of the n silver files of a section stored in several files."""
    return f"{section}.h5ad" if part is None else f"{section}__part{part}of{n_parts}.h5ad"


def needed_factor_columns(tokenizations: dict) -> list[str]:
    """The norm factor columns that the tokenizations read: the gene normalizations ('mean' / 'nonzero_mean' after
    the cell normalization) and the rank tie-break column."""
    columns = set()
    for tokenization in tokenizations.values():
        for stream in ("rank", "count"):
            gene_norm_method = tokenization[f"{stream}_gene_norm_method"]
            if gene_norm_method in ("mean", "nonzero_mean"):
                columns.add(CELL_NORM_FACTOR_PREFIX[tokenization[f"{stream}_cell_norm_method"]] + gene_norm_method)
        if tokenization["rank_tie_break_norm_factor"] is not None:
            columns.add(tokenization["rank_tie_break_norm_factor"])
    return sorted(columns)


def check_factors(norm_factor_df: pd.DataFrame, gene_ids: set, columns: list[str]) -> tuple[list, dict]:
    """Genes without a row, and per column the genes whose value (first row of the gene, as the tokenizer reads it) is
    not finite and positive."""
    missing_columns = [column for column in columns if column not in norm_factor_df.columns]
    if missing_columns:
        raise ValueError(f"The norm factor file lacks the columns {missing_columns}.")
    first_rows = norm_factor_df.drop_duplicates("gene_id").set_index("gene_id")
    without_row = sorted(gene_ids - set(first_rows.index))
    present = sorted(gene_ids & set(first_rows.index))
    invalid = {}
    for column in columns:
        values = pd.to_numeric(first_rows.loc[present, column], errors="coerce").to_numpy(dtype=np.float64)
        bad = ~(np.isfinite(values) & (values > 0))
        if bad.any():
            invalid[column] = [gene for gene, is_bad in zip(present, bad) if is_bad]
    return without_row, invalid


def remove_outputs(silver_folder_path: Path, norm_factor_copy_path: Path):
    """Remove what this script writes (the factor copy's .done first, the build record before the section files)."""
    for file_path in [Path(f"{norm_factor_copy_path}.done"), norm_factor_copy_path,
                      silver_folder_path / MINICORPUS_PROVENANCE_FILE_NAME,
                      silver_folder_path / MINICORPUS_INDEX_FILE_NAME]:
        file_path.unlink(missing_ok=True)
    for file_path in list(silver_folder_path.glob("*.h5ad")) + list(silver_folder_path.glob(".*.h5ad.tmp")):
        file_path.unlink()


def package_versions() -> dict:
    versions = {"python": platform.python_version()}
    for name in ["numpy", "scipy", "pandas", "anndata", "h5py", "sklearn", "squidpy", "datasets"]:
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "?")
        except ImportError:
            versions[name] = None
    return versions


def main(args):
    started = time.time()
    silver_directory_path = Path(args.silver_directory_path)
    silver_folder_path = silver_directory_path / args.minicorpus_name
    data_directory_path = silver_directory_path.parent
    if silver_folder_path != minicorpus_silver_folder_path(data_directory_path, args.minicorpus_name):
        raise ValueError("--silver_directory_path must be <data directory>/silver.")
    norm_factor_copy_path = Path(args.minicorpus_norm_factor_file_path)
    done_file_path = Path(f"{norm_factor_copy_path}.done")
    provenance_file_path = silver_folder_path / MINICORPUS_PROVENANCE_FILE_NAME

    # The plan the mini-corpus is tokenized with, and that its dataset names are the generator's
    tokenizations, _ = load_plan(args.plan_file_path)
    mini_tokenizations = minicorpus_tokenizations({name: tokenization for name, tokenization in tokenizations.items()
                                                    if data_source(name) == "minicorpus"})
    if not args.dry_run:
        write_minicorpus_plan(args.plan_file_path, args.minicorpus_plan_file_path)
        derived, _ = load_plan(args.minicorpus_plan_file_path)
        if list(derived) != list(mini_tokenizations) or any(
                minicorpus_dataset_path(derived[name], data_directory_path, args.minicorpus_name)
                != minicorpus_dataset_path(mini_tokenizations[name], data_directory_path, args.minicorpus_name)
                for name in derived):
            raise ValueError("The derived plan does not name the mini-corpus datasets as the generator does.")
        print(f"Wrote the mini-corpus plan ({len(derived)} tokenizations) to {args.minicorpus_plan_file_path}.",
              flush=True)

    if provenance_file_path.exists() and done_file_path.exists() and not args.overwrite:
        print(f"{silver_folder_path} is complete ({provenance_file_path.name}, {done_file_path.name}); nothing to do "
              "(--overwrite rebuilds it).")
        return
    leftovers = [path for path in [done_file_path, norm_factor_copy_path, provenance_file_path,
                                   silver_folder_path / MINICORPUS_INDEX_FILE_NAME] if path.exists()]
    leftovers += sorted(silver_folder_path.glob("*.h5ad")) if silver_folder_path.is_dir() else []
    if leftovers and not args.overwrite and not args.dry_run:
        raise FileExistsError(f"Outputs of an incomplete build exist (e.g. {[str(path) for path in leftovers[:3]]}); "
                              "rerun with --overwrite.")
    if silver_folder_path.is_dir():
        others = [path for path in silver_folder_path.iterdir() if not (
            path.suffix == ".h5ad" or path.name.endswith(".h5ad.tmp")
            or path.name in (MINICORPUS_INDEX_FILE_NAME, MINICORPUS_PROVENANCE_FILE_NAME))]
        if others:
            raise FileExistsError(f"{silver_folder_path} holds files this script does not write: {others[:5]}.")

    # Index cells of the subset, by section, with the subset's composition
    subset_split_file_path = Path(args.subset_split_file_path)
    index_cells = read_index_cells(Path(args.corpus_dataset_path), subset_split_file_path)
    sections = sorted(index_cells["section"].unique())
    composition = None
    composition_file_path = (Path(args.composition_file_path) if args.composition_file_path
                             else composition_file_path_of(subset_split_file_path))
    if not args.no_composition_check:
        composition = read_composition(composition_file_path)
        counts = index_cells["section"].value_counts()
        wrong = [section for section in sections
                 if section not in composition.index or int(composition.at[section, "n"]) != int(counts[section])]
        if wrong or set(composition.index[composition["n"] > 0]) != set(sections):
            raise ValueError(f"The index cells per section differ from {composition_file_path} (e.g. {wrong[:3]}).")
    print(f"{len(index_cells):,} index cells in {len(sections)} sections.", flush=True)

    dataset_names = [line.strip() for line in open(args.corpus_dataset_names_file_path) if line.strip()]
    section_files = map_sections_to_files(silver_directory_path, dataset_names, set(sections))
    print(f"Mapped the sections to silver files of {len(dataset_names)} corpus datasets.", flush=True)

    # One part per section, or per file with index cells of a section stored in several files
    n_parent = composition["N_parent"].to_dict() if composition is not None else {}
    parts = []
    for section in sections:
        index_cell_ids = index_cells.loc[index_cells["section"] == section, "cell_id"].tolist()
        section_parent = int(n_parent[section]) if section in n_parent else None
        if len(section_files[section]) == 1:
            parts.append({"section": section, "part": None, "n_parts": 1,
                          "silver_file_path": str(section_files[section][0]), "n_parent": section_parent,
                          "index_cell_ids": index_cell_ids})
            continue
        section_parts = split_section_by_file(section, section_files[section], index_cell_ids, section_parent)
        print(f"Section {section} is stored in {len(section_files[section])} silver files: "
              + "; ".join(f"{part['silver_file_path']}: {part['n_parent']:,} passing cells, "
                          f"{len(part['index_cell_ids'])} index cells" for part in section_parts)
              + (f" (files without index cells: {len(section_files[section]) - len(section_parts)})"
                 if len(section_parts) < len(section_files[section]) else ""), flush=True)
        parts += [{"section": section, **part} for part in section_parts]

    # Norm factors: every probed gene of these files needs a value in each column the tokenizations read
    import pickle
    with open(args.token_dictionary_file_path, "rb") as file:
        token_dict = pickle.load(file)
    vocabulary = {key for key in token_dict if "ENS" in str(key)}  # the tokenizer's protein-coding and miRNA genes
    columns = needed_factor_columns(mini_tokenizations)
    norm_factor_df = pd.read_csv(args.norm_factor_file_path)
    file_genes = {part["silver_file_path"]: var_gene_ids(part["silver_file_path"]) for part in parts}
    probed = set().union(*map(set, file_genes.values()))
    without_row, invalid = check_factors(norm_factor_df, probed, columns)
    if without_row:
        raise ValueError(f"{len(without_row)} probed genes have no row in {args.norm_factor_file_path} (e.g. "
                         f"{without_row[:5]}); the tokenizer would fail.")
    invalid_genes = sorted(set().union(*invalid.values())) if invalid else []
    first_rows = norm_factor_df.drop_duplicates("gene_id").set_index("gene_id")
    filled_gene_ids = []
    if invalid_genes:
        detected = [gene for gene in invalid_genes if float(first_rows.at[gene, "n_nonzero_cells"]) != 0]
        summary = {column: f"{len(genes)} genes, e.g. {genes[:3]}" for column, genes in invalid.items()}
        if detected or not args.fill_undetected_factors:
            raise ValueError(
                f"{len(invalid_genes)} probed genes lack a finite positive factor: {summary}"
                + (f"; {len(detected)} of them are detected in training cells (e.g. {detected[:3]}), so a filled value "
                   "would change their tokens" if detected else
                   "; all are never detected in the training cells: rerun with --fill_undetected_factors (and then "
                   "regenerate the mini-corpus run configs with --minicorpus_norm_factor_file_path)"))
        filled_gene_ids = invalid_genes
        print(f"Filling {len(filled_gene_ids)} never-detected genes with {FILLED_FACTOR_VALUE} in the factor copy: "
              f"{summary}", flush=True)
    print(f"Norm factors: {len(probed):,} probed genes, columns {columns}: "
          f"{'all finite and positive' if not invalid_genes else f'{len(invalid_genes)} filled'}.", flush=True)

    # The sections (or their parts), largest first
    tasks = [{**part, "output_file_name": section_file_name(part["section"], part["part"], part["n_parts"]),
              "n_neighs": args.n_neighs,
              "vocabulary_gene_ids": sorted(set(file_genes[part["silver_file_path"]]) & vocabulary),
              "filled_gene_ids": sorted(set(file_genes[part["silver_file_path"]]) & set(filled_gene_ids)),
              "output_folder_path": str(silver_folder_path), "dry_run": args.dry_run}
             for part in parts]
    tasks.sort(key=lambda task: -(task["n_parent"] or 0))
    if args.dry_run:
        tasks = tasks[-args.dry_run_sections:]
        print(f"Dry run: checking the {len(tasks)} smallest sections in memory; nothing is written.", flush=True)
    else:
        if args.overwrite:
            if silver_folder_path.is_dir():
                remove_outputs(silver_folder_path, norm_factor_copy_path)
            else:
                Path(f"{norm_factor_copy_path}.done").unlink(missing_ok=True)
        silver_folder_path.mkdir(parents=True, exist_ok=True)

    results = []
    context = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers), mp_context=context) as executor:
        futures = {executor.submit(build_section, task): task["section"] for task in tasks}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            label = result["section"] + (f" (part {result['part']} of {result['n_parts']})" if result["part"] else "")
            print(f"[{len(results)}/{len(tasks)}] {label}: {result['n_minicorpus_cells']:,} cells "
                  f"({result['n_index_cells']:,} index cells of {result['n_section_cells']:,}); neighbour mismatches "
                  f"{result['n_neighbor_set_mismatches']} (set) / {result['n_neighbor_order_mismatches']} (order); "
                  f"{result['seconds']} s", flush=True)
    results.sort(key=lambda result: (result["section"], result["part"] or 0))

    n_mismatch = sum(result["n_neighbor_set_mismatches"] + result["n_neighbor_order_mismatches"] for result in results)
    n_index = sum(result["n_index_cells"] for result in results)
    max_mismatch = (math.floor(args.max_neighbor_mismatches * n_index) if args.max_neighbor_mismatches < 1
                    else int(args.max_neighbor_mismatches))
    print(f"{n_index:,} index cells, {sum(result['n_minicorpus_cells'] for result in results):,} mini-corpus cells; "
          f"{n_mismatch} index cells whose neighbours differ on the mini-corpus file (allowed: {max_mismatch}); "
          f"{sum(result['n_index_cells_with_fewer_neighbors'] for result in results)} with fewer than "
          f"{args.n_neighs} neighbours; {sum(result['n_stored_zeros_removed'] for result in results)} stored zeros "
          "removed.", flush=True)
    if n_mismatch > max_mismatch:
        raise ValueError(f"{n_mismatch} index cells have other neighbours on the mini-corpus files than on their "
                         f"sections (more than {max_mismatch}); see the sections above.")
    if args.dry_run:
        print(f"Dry run complete in {time.time() - started:.0f} s.")
        return

    # Index table, factor copy, build record, then the factor copy's .done
    file_of_cell = {cell_id: task["output_file_name"] for task in tasks for cell_id in task["index_cell_ids"]}
    index_table = index_cells.sort_values("corpus_row").assign(file=lambda table: table["cell_id"].map(file_of_cell))
    if index_table["file"].isna().any() or set(index_table["file"]) != {result["file"] for result in results}:
        raise ValueError("The index table does not map every index cell to a written mini-corpus file.")
    index_table_path = silver_folder_path / MINICORPUS_INDEX_FILE_NAME
    index_table.to_csv(index_table_path, sep="\t", index=False)
    temporary_copy_path = norm_factor_copy_path.with_name(f".{norm_factor_copy_path.name}.tmp")
    norm_factor_copy_path.parent.mkdir(parents=True, exist_ok=True)
    if filled_gene_ids:
        patched = norm_factor_df.copy()
        for column in columns:
            is_filled = patched["gene_id"].isin(invalid.get(column, []))
            patched.loc[is_filled, column] = FILLED_FACTOR_VALUE
        patched.to_csv(temporary_copy_path, index=False)
    else:
        shutil.copyfile(args.norm_factor_file_path, temporary_copy_path)
        if sha256(temporary_copy_path) != sha256(args.norm_factor_file_path):
            raise OSError(f"The copy of {args.norm_factor_file_path} differs from it.")
    os.replace(temporary_copy_path, norm_factor_copy_path)
    provenance = {
        "format": PROVENANCE_FORMAT,
        "minicorpus_name": args.minicorpus_name,
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve()),
        "repro_commit": repro_commit(),
        "code_version": get_code_version(),
        "versions": package_versions(),
        "inputs": {"corpus_dataset_path": str(Path(args.corpus_dataset_path).resolve()),
                   "subset_split_file_path": str(subset_split_file_path.resolve()),
                   "subset_split_sha256": sha256(subset_split_file_path),
                   "composition_file_path": None if composition is None else str(composition_file_path.resolve()),
                   "corpus_dataset_names_file_path": str(Path(args.corpus_dataset_names_file_path).resolve()),
                   "corpus_dataset_names_sha256": sha256(args.corpus_dataset_names_file_path),
                   "token_dictionary_file_path": str(Path(args.token_dictionary_file_path).resolve()),
                   "plan_file_path": str(Path(args.plan_file_path).resolve()),
                   "n_neighs": args.n_neighs},
        "norm_factors": {"source": str(Path(args.norm_factor_file_path).resolve()),
                         "source_sha256": sha256(args.norm_factor_file_path),
                         "copy": str(norm_factor_copy_path.resolve()), "copy_sha256": sha256(norm_factor_copy_path),
                         "columns_checked": columns, "filled_value": FILLED_FACTOR_VALUE if filled_gene_ids else None,
                         "filled": {column: genes for column, genes in invalid.items()} if filled_gene_ids else {}},
        "n_index_cells": int(n_index),
        "n_sections": len({result["section"] for result in results}),
        "n_section_files": len(results),
        "multi_file_sections": {section: [str(path) for path in files] for section, files in section_files.items()
                                if len(files) > 1},
        "n_minicorpus_cells": int(sum(result["n_minicorpus_cells"] for result in results)),
        "n_neighbor_mismatches": int(n_mismatch),
        "index_cells_file": index_table_path.name,
        "index_cells_sha256": sha256(index_table_path),
        "silver_file_md5s": {result["file"]: result["md5"] for result in results},
        "sections": results,
    }
    temporary_provenance_path = provenance_file_path.with_name(f".{provenance_file_path.name}.tmp")
    with open(temporary_provenance_path, "w") as file:
        json.dump(provenance, file, indent=1)
    os.replace(temporary_provenance_path, provenance_file_path)
    done_file_path.write_text(f"{provenance_file_path}\n{sha256(provenance_file_path)}\n")
    print(f"Wrote {len(results)} section files ({provenance['n_sections']} sections), {index_table_path.name} and "
          f"{provenance_file_path.name} to "
          f"{silver_folder_path}, and the norm factors to {norm_factor_copy_path} (+ .done) in "
          f"{time.time() - started:.0f} s.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the mini-corpus of a training subset of the corpus.")
    parser.add_argument("--corpus_dataset_path", type=str, required=True, help="Tokenized corpus (.dataset).")
    parser.add_argument("--subset_split_file_path", type=str, required=True,
                        help="Subset split of the corpus training split (subsample_train_split.py).")
    parser.add_argument("--composition_file_path", type=str, default="",
                        help="Its composition table (default: the one subsample_train_split.py wrote next to it).")
    parser.add_argument("--no_composition_check", action="store_true",
                        help="Skip the per-section checks against the composition table.")
    parser.add_argument("--silver_directory_path", type=str, required=True,
                        help="<data directory>/silver: the corpus datasets' silver folders and the mini-corpus folder.")
    parser.add_argument("--corpus_dataset_names_file_path", type=str, required=True,
                        help="The corpus datasets (silver folder names), e.g. hst_corpus_110m_dataset_names.txt.")
    parser.add_argument("--minicorpus_name", type=str, required=True, help="Dataset name of the mini-corpus.")
    parser.add_argument("--n_neighs", type=int, default=10, help="Neighbours per index cell (the plan's n_neighs).")
    parser.add_argument("--token_dictionary_file_path", type=str, required=True, help="Human token dictionary.")
    parser.add_argument("--norm_factor_file_path", type=str, required=True,
                        help="Norm factors of the corpus training split.")
    parser.add_argument("--minicorpus_norm_factor_file_path", type=str, required=True,
                        help="Their copy for the mini-corpus tokenization (with <copy>.done, written last).")
    parser.add_argument("--fill_undetected_factors", action="store_true",
                        help="Write 1.0 into the copy for probed genes never detected in the training cells.")
    parser.add_argument("--plan_file_path", type=str, required=True, help="The campaign's ablation plan.")
    parser.add_argument("--minicorpus_plan_file_path", type=str, required=True,
                        help="Output: the plan tokenize_dataset.py tokenizes the mini-corpus with.")
    parser.add_argument("--max_neighbor_mismatches", type=float, default=0.001,
                        help="Index cells allowed to have other neighbours on the mini-corpus file (ties at the k-th "
                             "neighbour): a share below 1, else a number (default 0.001).")
    parser.add_argument("--workers", type=int, default=int(os.environ.get("LSB_DJOB_NUMPROC", 1)),
                        help="Parallel sections (default: the job's slots).")
    parser.add_argument("--overwrite", action="store_true", help="Rebuild, removing earlier outputs first.")
    parser.add_argument("--dry_run", action="store_true",
                        help="Run every check up to the factors and build the smallest sections in memory only.")
    parser.add_argument("--dry_run_sections", type=int, default=3, help="Sections the dry run builds (default 3).")
    main(parser.parse_args())
