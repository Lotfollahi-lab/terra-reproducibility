"""
This script prepares the 12 sections of Cervilla et al. (Genome Biol 2026; CosMx 1K, Xenium Multi-Tissue without
("xmt1") and with ("xmt2") multimodal segmentation, Xenium Prime 5K ("x5k"); breast, lung and colorectal tumours) as
held-out silver files in the corpus convention, with the pre-registered labels, for the cross-assay testbed (claim X) of
the metatoken integration test. It reads the bronze folder of
analysis/data_preparation/download_cervilla_platform_data.py; the sections, their uns values and their borrowed batch
slots come from analysis/inference/metatoken_testbeds/cervilla_sections.tsv (CERVILLA_SECTIONS_TABLE of
datasets/corpus_eval_cervilla_xc_3p.env).

Per section, in this order:
1. Read it with cervilla_readers.py (Xenium bundle; CosMx slide, read once for its two tumours).
2. CosMx: the tumour of each FOV by the authors' slide rules (assign_cosmx_tumours; the bladder FOVs of slide S1 by
   elimination). The script stops if a FOV has a problem (several rules, or partly in the area of one), unless
   --cosmx_fov_overrides gives a TSV (slide, fov, tumour; tumour `none` leaves the FOV out) that the user wrote after
   reviewing inspect/cosmx_fov_table.tsv; every FOV with a problem must be listed. FOVs assigned to one rule but partly
   in the area of an overlapping one (the table's note) are printed and recorded for review, not blocking (an override
   can change them too). Bladder, ovarian and lymphoma FOVs stay unassigned (in no section).
3. CosMx: cross-FOV duplicates removed (centroids within 2 um in different FOVs; the copy with fewer counts goes) and
   `fov_edge` set (local centroid in the authors' barrel band). Xenium: `fov_edge` False.
4. harmonize_batch as for the TERRA corpus (Ensembl ids from the corpus gene map, >= --min_genes genes per cell, integer
   CSR counts) with the uns values of the table (dataset_id 1022, batch `batch<38+k>`, assay, species, tissue,
   condition): obs['cell_id'] = '1022_batch<38+k>_<i>', the borrowed untrained held-out slot spv_1022_batch<38+k> of
   the table (never kept at inference without the hook; Cervilla cells are never joined to corpus metadata by cell id).
5. Genes without a finite tie_break_mean in the corpus training norm factors (--norm_factor_file_path) are dropped
   (logged): TERRA's tokenizer stops on vocabulary genes without one.
6. Cells without a detected gene of the token dictionary are removed, and X is written canonical (sorted indices, no
   duplicates, no stored zeros).
7. Labels (cervilla_labels.py, pre-registered): cell_class and niche_class (and the columns behind them) from the label
   genes present in every section.
8. Shared area (rule R1-d; cervilla_readers.shared_area) of each tumour's xmt1 and CosMx sections: the xmt1 cells in the
   CosMx FOV boxes after the authors' transform (computed on all bundle cells and all CosMx cells of the tumour, before
   steps 4-6; the CosMx slide coordinates are shifted relative to the tumour's rule minimum, the minimum over all cells
   of the slide that satisfy the tumour's rule, taken at step 1 before the overrides and the deduplication as the
   authors' filter_cosmx: their fitted shifts hold relative to it), the CosMx FOVs whose box holds >= 50 xmt1 cells;
   obs `cosmx_fov`, `fov_has_xenium`, `in_shared_area`; the alignment QC passes if xmt1 / CosMx cells in these FOVs lie
   in [0.8, 1.6] (the paper's shared-area ratio) and records the minimum of the tumour's FOV cells, the rule minimum
   and their offset; `shared_area_applied` is true only if it passes for every tumour of the table (shared_area_rule).
9. The slots are asserted (at the start, with their special values in the token dictionary): held out
   (heldout_batch_ids.py), not 1022 batches 0-37, distinct.
10. The corpus-overlap check: every corpus silver file under --overlap_silver_roots (linked folders followed; each
    folder and file once, by its real path) with the same assay (or none) and n_obs within +-25 % of a section is
    compared with it (backed reads; the number and size of the files read in full are printed first): Jaccard of the
    min-shifted coordinates rounded to 1 um (CosMx px at 0.12028 and 0.18 um/px; the 8 axis-aligned orientations: x/y
    swapped, x flipped, y flipped), KS distance of the per-cell totals, Pearson r of the per-gene detection rates on
    20,000 cells. A candidate is flagged if Jaccard > 0.2, or KS < 0.01 with |dn|/n < 0.001, or r > 0.995 with
    |dn|/n < 0.05; a file that cannot be read is flagged too (it cannot be ruled out). Listed, not flagged: dangling
    links (the file is gone), folders that cannot be listed, the linked folders, and copies of this dataset's silver
    files (uns batch_slot_note of this script: written after the corpus was built, so never in it). Any flag: exit 1
    and no .done. The CosMx sections are tumour subsets of slides, so slide-level corpus copies (about 3x n_obs) fall
    outside the window: the first row of the TSV and the overlap record say so (OVERLAP_COSMX_SLIDE_NOTE).
11. The label QC TSV. It and the sections JSON (overlap check `pending`) are written before step 10, so that
    `--overlap_only` completes a preparation that ended during the check: it reruns the check on the written silver
    files (their md5s must be those of the sections JSON).

Outputs (next to the silver folder <DATA>/silver/cervilla_xc_3p/, which holds the 12 silver files
cervilla_xc_3p_<section>.h5ad and nothing else): cervilla_xc_3p_sections.json (format terra_cervilla_sections_v1),
cervilla_xc_3p_label_qc.tsv, cervilla_xc_3p_overlap_check.tsv and cervilla_xc_3p.done, removed first and written last
(the tokenization job requires it). The user reviews the label QC (and the overlap TSV) before any embedding job; a
revision of the labels reruns this script and the tokenization (check (e) of check_corpus_eval_dataset.py compares the
md5 of the silver files).

Run in the TERRA environment; on the farm with prepare_cervilla_data.lsf (FARM_metatoken.md):
```bash
bsub -env "all,EVAL_ENV_FILE_PATH=datasets/corpus_eval_cervilla_xc_3p.env" < prepare_cervilla_data.lsf
```
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import pickle
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

import cervilla_labels as labels
from ablation_utils import cells_without_vocabulary_genes, file_md5

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data_preparation"))
import cervilla_readers as readers  # noqa: E402
import download_cervilla_platform_data as downloader  # noqa: E402
from harmonize_bronze_to_silver import harmonize_batch  # noqa: E402
from heldout_batch_ids import TEST_BATCH_IDS, VAL_BATCH_IDS  # noqa: E402

SECTIONS_FORMAT = "terra_cervilla_sections_v1"
BATCH_SLOT_NOTE = "borrowed untrained held-out slot; never keep it without the hook"
TABLE_COLUMNS = ["k", "section", "platform", "tumour", "uns_tissue", "uns_assay", "uns_species", "uns_condition",
                 "zenodo_record", "zip", "extracted_folder", "cosmx_slide", "uns_dataset_id", "uns_batch",
                 "borrowed_slot", "batch_id", "panel"]
PLATFORM_ASSAYS = {"cosmx": "cosmx", "xmt1": "xenium", "xmt2": "xenium", "x5k": "xenium"}
TUMOURS = ("Breast", "Lung", "Colorectal")
# The labelled xhs1022 sections 0-37 (H1 and training sections 20/21) must never lend their slot
LABELLED_1022_BATCHES = 38
PLATFORM_PROVENANCE = {
    "cosmx": {"panel": "CosMx Universal Cell Characterization 1000-plex", "analyzer": "AtoMx flat files",
              "segmentation": "DAPI + membrane stain", "run": "CxAms124 (fall 2023, NanoString TAP)"},
    "xmt1": {"panel": "Xenium hMulti_v1 (377 genes)", "analyzer": "Xenium Onboard Analysis 1.5.0.3",
             "segmentation": "nucleus expansion (no multimodal segmentation)", "run": "2023-09-22 (XETG00051)"},
    "xmt2": {"panel": "Xenium hMulti_v1 (377 genes)", "analyzer": "Xenium Onboard Analysis 3.2.1.2",
             "segmentation": "multimodal cell segmentation", "run": "2025-03-05"},
    "x5k": {"panel": "Xenium Prime hAtlas_v1.1 (5001 genes)", "analyzer": "Xenium Onboard Analysis 3.2.1.2",
            "segmentation": "multimodal cell segmentation", "run": "2025-02-24"},
}
FIRST_OBS_COLUMNS = ["cell_id", "original_cell_id", "n_genes", "section", "platform", "panel", "tumour"]
COSMX_OBS_COLUMNS = ["slide", "fov", "cell_ID", "CenterX_local_px", "CenterY_local_px", "CenterX_global_px",
                     "CenterY_global_px", "x_slide_mm", "y_slide_mm", "Area", "negprobe_counts", "systemcontrol_counts"]
LABEL_OBS_COLUMNS = (["label_gene_counts"] + [f"score_{cls}" for cls in labels.CLASSES]
                     + ["cell_class_call", "label_cluster", "cell_class", "niche_class", "nn10_dist_um"])
SHARED_AREA_OBS_COLUMNS = ["cosmx_fov", "fov_has_xenium", "in_shared_area"]
FOV_OVERRIDE_TUMOURS = (*readers.COSMX_TUMOUR_RULES, *readers.COSMX_ELIMINATION_TUMOUR.values(), "none")
# The corpus-overlap check (step 10)
OVERLAP_SILVER_ROOTS = ("/lustre/scratch126/cellgen/lotfollahi/DATASETS/silver",
                        "/lustre/scratch126/cellgen/team361/DATASETS/silver",
                        "/nfs/team361/sb75/DATASETS/silver")
OVERLAP_N_OBS_TOLERANCE = 0.25
# The limit of the n_obs window for the CosMx sections (the first row of the overlap TSV and the overlap record): the
# corpus stores a CosMx dataset as one file per slide (extract_utils.pre_process_cosmx)
OVERLAP_COSMX_SLIDE_NOTE = (f"CosMx sections are tumour subsets of slides (CxAms124S1: Breast, Lung, Bladder; "
                            f"CxAms124S2: Colorectal, Ovarian, Lymphoma), so slide-level copies (about 3x n_obs) fall "
                            f"outside the +-{round(OVERLAP_N_OBS_TOLERANCE * 100)} % window and are not screened")
OVERLAP_COSMX_UM_PER_PX = (readers.COSMX_UM_PER_PX, 0.18)  # the Cervilla and the corpus (chl59) CosMx pixel sizes
# (x/y swapped, x flipped, y flipped): the 8 axis-aligned orientations of a copy (the spec's swap and y flip, and the
# x flips, which add the 180-degree rotation, the other 90-degree rotation and the other mirror images)
OVERLAP_ORIENTATIONS = tuple((swap, flip_x, flip_y) for swap in (False, True) for flip_x in (False, True)
                             for flip_y in (False, True))
OVERLAP_DETECTION_CELLS = 20_000
OVERLAP_SEED = 0
OVERLAP_JACCARD_MAX = 0.2
OVERLAP_KS_MAX, OVERLAP_KS_DN_MAX = 0.01, 0.001
OVERLAP_R_MIN, OVERLAP_R_DN_MAX = 0.995, 0.05
OVERLAP_CHUNK = 50_000
OVERLAP_COLUMNS = ["section", "section_assay", "section_n_cells", "candidate_file", "candidate_assay",
                   "candidate_n_cells", "rel_dn", "jaccard", "jaccard_variant", "ks", "detection_r", "n_shared_genes",
                   "flagged", "flags", "status"]


def to_json(value):
    """JSON value of a numpy scalar or array (for the summary)."""
    return value.item() if hasattr(value, "item") else value.tolist() if hasattr(value, "tolist") else str(value)


def write_text_atomic(file_path: Path, text: str):
    temporary_path = file_path.with_name(f".{file_path.name}.tmp")
    temporary_path.write_text(text)
    os.replace(temporary_path, file_path)


def file_sha1(file_path: Path) -> str:
    return hashlib.sha1(Path(file_path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- inputs

def read_sections_table(table_file_path: Path, batch_token_dataset_id: int) -> pd.DataFrame:
    """The sections table, with its slots asserted (step 9): `spv_<dataset id>_batch<38+k>` of the held-out lists,
    not a labelled xhs1022 section (batches 0-37), distinct, consistent with the uns columns."""
    table = pd.read_csv(table_file_path, sep="\t", dtype=str, keep_default_na=False)
    missing = [column for column in TABLE_COLUMNS if column not in table.columns]
    if missing:
        raise KeyError(f"{table_file_path} lacks the columns {missing}")
    held_out = set(VAL_BATCH_IDS) | set(TEST_BATCH_IDS)
    problems = []
    for row in table.itertuples():
        k = int(row.k)
        if row.batch_id != f"{row.uns_dataset_id}_{row.uns_batch}" or row.borrowed_slot != f"spv_{row.batch_id}":
            problems.append(f"{row.section}: batch_id {row.batch_id} / borrowed_slot {row.borrowed_slot} do not match "
                            f"uns {row.uns_dataset_id}_{row.uns_batch}")
        if int(row.uns_dataset_id) != batch_token_dataset_id or row.uns_batch != f"batch{LABELLED_1022_BATCHES + k}":
            problems.append(f"{row.section}: slot {row.batch_id}, expected {batch_token_dataset_id}_batch"
                            f"{LABELLED_1022_BATCHES + k} (k = {k})")
        if row.batch_id not in held_out:
            problems.append(f"{row.section}: slot {row.batch_id} is not held out (heldout_batch_ids.py)")
        batch_number = int(row.uns_batch.removeprefix("batch")) if row.uns_batch.startswith("batch") else -1
        if row.uns_dataset_id == "1022" and 0 <= batch_number < LABELLED_1022_BATCHES:
            problems.append(f"{row.section}: slot {row.batch_id} is a labelled xhs1022 section (batches 0-37)")
        if row.platform not in PLATFORM_ASSAYS or PLATFORM_ASSAYS[row.platform] != row.uns_assay:
            problems.append(f"{row.section}: platform {row.platform} with assay {row.uns_assay}")
        if row.tumour not in TUMOURS:
            problems.append(f"{row.section}: tumour {row.tumour}")
        if row.platform == "cosmx" and not row.cosmx_slide:
            problems.append(f"{row.section}: CosMx section without cosmx_slide")
    for column in ["section", "batch_id", "k"]:
        duplicated = sorted(table[column][table[column].duplicated()])
        if duplicated:
            problems.append(f"duplicated {column}: {duplicated}")
    if problems:
        raise ValueError(f"{table_file_path}:\n  " + "\n  ".join(problems))
    if len(table) != 12:
        print(f"WARNING: {table_file_path} lists {len(table)} sections (the registered table has 12).", flush=True)
    return table


def silver_file_name(dataset_name: str, section: str) -> str:
    return f"{dataset_name}_{section}.h5ad"


def check_silver_folder(silver_folder: Path, dataset_name: str, sections: list) -> list:
    """The silver folder must hold only this dataset's section files (the tokenizer reads every h5ad file below it);
    returns this dataset's files of sections no longer in the table (removed before the new files are written)."""
    if not silver_folder.exists():
        return []
    expected = {silver_file_name(dataset_name, section) for section in sections}
    stale, foreign = [], []
    for path in sorted(silver_folder.rglob("*")):
        if path.is_dir():
            continue
        if path.name in expected or (path.parent == silver_folder and path.name.startswith(f".{dataset_name}_")
                                     and path.name.endswith(".h5ad.tmp")):
            continue
        if path.parent == silver_folder and path.name.startswith(f"{dataset_name}_") and path.suffix == ".h5ad":
            stale.append(path)
        else:
            foreign.append(path)
    if foreign:
        raise FileExistsError(f"{silver_folder} holds files that this script did not write: {foreign}")
    return stale


def check_bronze(bronze_directory_path: Path, table: pd.DataFrame) -> dict:
    """The downloader's manifest entry of every zip of the table: MD5-checked against the pinned value, extracted."""
    manifest_path = bronze_directory_path / "download_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} does not exist: run download_cervilla_platform_data.py first.")
    manifest = json.loads(manifest_path.read_text())
    entries = {entry["name"]: entry for entry in manifest.get("files", [])}
    pinned = {name: md5 for _, name, _, md5 in downloader.FILES}
    problems = []
    for name in sorted(set(table["zip"])):
        entry = entries.get(name)
        if entry is None or not entry.get("md5_verified") or entry.get("md5") != pinned.get(name):
            recorded = {key: entry.get(key) for key in ("md5", "md5_verified")} if entry else "no manifest entry"
            problems.append(f"{name}: not downloaded and MD5-checked ({recorded}; pinned MD5 {pinned.get(name)})")
            continue
        missing = [path for path in entry.get("extracted", []) if not (bronze_directory_path / path).is_file()]
        if missing or not entry.get("extracted"):
            problems.append(f"{name}: extracted files missing: {missing or 'none recorded'}")
    if problems:
        raise FileNotFoundError(f"{bronze_directory_path}:\n  " + "\n  ".join(problems))
    return {"manifest_md5": file_md5(manifest_path), "entries": {name: entries[name] for name in set(table["zip"])}}


def read_fov_overrides(file_path: Path) -> dict:
    """--cosmx_fov_overrides: {(slide, fov): tumour or None}, from a TSV with the columns slide, fov and tumour (e.g. a
    copy of inspect/cosmx_fov_table.tsv with the tumour of the problem FOVs filled in; `none` leaves a FOV out)."""
    table = pd.read_csv(file_path, sep="\t", dtype=str, keep_default_na=False)
    missing = [column for column in ("slide", "fov", "tumour") if column not in table.columns]
    if missing:
        raise KeyError(f"{file_path} lacks the columns {missing}")
    overrides = {}
    for row in table.itertuples():
        if not row.tumour:
            continue
        if row.tumour not in FOV_OVERRIDE_TUMOURS:
            raise ValueError(f"{file_path}: tumour {row.tumour!r} of FOV {row.slide}/{row.fov} is not one of "
                             f"{FOV_OVERRIDE_TUMOURS}")
        overrides[(row.slide, str(row.fov))] = None if row.tumour == "none" else row.tumour
    return overrides


def load_tie_break(norm_factor_file_path: Path) -> dict:
    factors = pd.read_csv(norm_factor_file_path).drop_duplicates("gene_id")
    values = pd.to_numeric(factors["tie_break_mean"], errors="coerce").astype(float)
    return dict(zip(factors["gene_id"].astype(str), values))


# ---------------------------------------------------------------- steps 1-6

def prepare_cosmx_slide(folder: Path, slide: str, overrides: dict):
    """Steps 1-3 for a CosMx slide: read it, assign the FOVs to tumours (with the overrides), remove cross-FOV
    duplicates and set fov_edge. Returns the slide's cells and a record (with the rule minimum of each tumour, the
    reference of the authors' CosMx shift in step 8: computed on the slide as read, before the overrides and the
    deduplication, as the authors' filter_cosmx)."""
    adata = readers.read_cosmx_slide(folder, slide)
    rule_minima = readers.cosmx_rule_minima(adata.obs, slide)
    _, table = readers.assign_cosmx_tumours(adata.obs, slide)
    table["override"] = None
    fov_names = table["fov"].astype(str)
    for (override_slide, fov), tumour in overrides.items():
        if override_slide != slide:
            continue
        if not (fov_names == fov).any():
            raise ValueError(f"--cosmx_fov_overrides names FOV {fov} of {slide}, which has no cells")
        table.loc[fov_names == fov, "override"] = tumour if tumour is not None else "none"
    unresolved = table[table["problem"].notna() & table["override"].isna()]
    if len(unresolved):
        raise ValueError(f"{slide}: FOVs with a problem: "
                         f"{dict(zip(unresolved['fov'].astype(str), unresolved['problem']))}; review "
                         f"inspect/cosmx_fov_table.tsv of the downloader's --inspect and pass --cosmx_fov_overrides "
                         f"(slide, fov, tumour) for every one of them.")
    final = [None if override == "none" else override if override is not None else tumour
             for tumour, override in zip(table["tumour"], table["override"])]
    table["final_tumour"] = final
    review = table[table["note"].notna() & table["override"].isna()]
    if len(review):
        print(f"{slide}: FOVs to review (assigned, not blocking; an override can change them): "
              f"{dict(zip(review['fov'].astype(str), review['note']))}", flush=True)
    adata.obs["tumour"] = adata.obs["fov"].astype(str).map(dict(zip(fov_names, final)))
    totals = np.asarray(adata.X.sum(axis=1)).ravel()
    drop, n_pairs = readers.cross_fov_duplicates(np.asarray(adata.obsm["spatial_um"], dtype=np.float64),
                                                 adata.obs["fov"].to_numpy(), totals)
    adata = adata[~drop].copy()
    adata.obs["fov_edge"] = readers.fov_edge_flags(adata.obs)
    info = {"slide": slide, "n_cells_read": int(len(drop)), "n_cross_fov_duplicate_pairs": int(n_pairs),
            "n_duplicates_removed": int(drop.sum()),
            "fovs_per_tumour": {str(t): int(n) for t, n in pd.Series(final, dtype=object).value_counts().items()},
            "overridden_fovs": {f: o for f, o in zip(fov_names, table["override"]) if o is not None},
            "fovs_to_review": dict(zip(review["fov"].astype(str), review["note"])),
            "rule_minima": rule_minima,
            "coordinate_source": adata.uns["cosmx_columns"]["coordinate_source"],
            "fov_table": json.loads(table.to_json(orient="records"))}
    print(f"{slide}: {adata.n_obs} cells after removing {info['n_duplicates_removed']} cross-FOV duplicates; FOVs per "
          f"tumour {info['fovs_per_tumour']}; overrides {info['overridden_fovs'] or 'none'}.", flush=True)
    return adata, info


def harmonize_section(adata: ad.AnnData, row, gene_map: dict, token_dict: dict, tie_break: dict, min_genes: int):
    """Steps 4-6: harmonize_batch with the table's uns values, genes without a finite tie_break_mean dropped, cells
    without a vocabulary gene removed, canonical X."""
    n_cells_read, n_genes_read = adata.shape
    uns_params = {"dataset_id": int(row.uns_dataset_id), "assay": row.uns_assay, "species": row.uns_species,
                  "tissue": row.uns_tissue, "condition": row.uns_condition, "batch": row.uns_batch}
    adata = harmonize_batch(adata, uns_params=uns_params, misc_params={"min_genes": min_genes},
                            gene_ensembl_map_dict=gene_map)
    n_cells_min_genes, n_genes_mapped = adata.shape
    finite = np.array([math.isfinite(tie_break.get(gene_id, math.nan))
                       for gene_id in adata.var["ensembl_id"].astype(str)], dtype=bool)
    dropped = [str(gene) for gene in adata.var_names[~finite]]
    print(f"{row.section}: dropping {len(dropped)} genes without a finite tie_break_mean in the corpus norm factors: "
          f"{dropped}", flush=True)
    adata = adata[:, finite].copy()
    empty = cells_without_vocabulary_genes(adata, token_dict)
    print(f"{row.section}: removing {int(empty.sum())} cells without a detected gene of the token dictionary.",
          flush=True)
    adata = adata[~empty].copy()
    X = sp.csr_matrix(adata.X)
    X.eliminate_zeros()
    X.sum_duplicates()
    X.sort_indices()
    adata.X = X
    if adata.n_obs == 0:
        raise ValueError(f"{row.section}: no cells left after the harmonization")
    assert adata.obs_names.is_unique and adata.obs["cell_id"].is_unique
    info = {"n_cells_read": int(n_cells_read), "n_genes_read": int(n_genes_read),
            f"n_cells_with_{min_genes}_genes": int(n_cells_min_genes), "n_genes_mapped": int(n_genes_mapped),
            "genes_without_finite_tie_break_mean": dropped,
            "n_cells_without_vocabulary_genes": int(empty.sum()), "n_cells": int(adata.n_obs),
            "n_genes": int(adata.n_vars)}
    return adata, info


def table_uns(row) -> dict:
    """The uns values of a section of the sections table (what harmonize_batch writes into its silver file)."""
    return {"section": row.section, "dataset_id": int(row.uns_dataset_id), "batch": row.uns_batch,
            "assay": row.uns_assay, "species": row.uns_species, "tissue": row.uns_tissue}


def check_token_dictionary(sections: list, token_dict: dict, n_special_values: int, genes: dict | None = None) -> dict:
    """Special values of every section (batch slot, assay, species, tissue; distinct batch values) and the rows the
    special value embedding needs (prepare_lung_data.py); with `genes` ({section: Ensembl ids}) also the gene coverage.
    `sections` holds uns-like dicts (section, dataset_id, batch, assay, species, tissue): run on the sections table
    before any data are read (a missing key fails at once), and again on the silver uns. Returns the batch value of each
    section."""
    spv_start_idx = min(value for key, value in token_dict.items() if str(key).startswith("spv_"))
    max_cls_tokens = sum(1 for key in token_dict if "cls" in str(key))
    offset = spv_start_idx - 2 - max_cls_tokens
    batch_values = {}
    for uns in sections:
        section = uns["section"]
        keys = [f"spv_{uns['dataset_id']}_{uns['batch']}", f"spv_{uns['assay']}", f"spv_{uns['species']}",
                f"spv_{uns['tissue']}"]
        missing = [key for key in keys if key not in token_dict]
        if missing:
            raise KeyError(f"{section}: special values missing from the token dictionary: {missing}")
        batch_values[section] = int(token_dict[keys[0]] - offset)
        if genes is not None:
            section_genes = pd.Index(genes[section])
            print(f"{section}: {int(section_genes.isin(list(token_dict.keys())).sum())} of {len(section_genes)} genes in "
                  f"the token dictionary; batch slot {keys[0]}, batch special value {batch_values[section]}", flush=True)
    if len(set(batch_values.values())) != len(batch_values):
        raise ValueError(f"Sections share a batch special value: {batch_values}")
    needed = max(batch_values.values()) - 1
    print(f"Batch special values {batch_values}: the configs need n_special_values >= {needed} (N_SPECIAL_VALUES "
          f"{n_special_values}: {'OK' if n_special_values >= needed else 'TOO SMALL'}).", flush=True)
    if n_special_values < needed:
        raise ValueError(f"N_SPECIAL_VALUES {n_special_values} < {needed}.")
    return batch_values


# ---------------------------------------------------------------- step 8

def cosmx_shared_area_input(adata: ad.AnnData, slide_info: dict, row) -> dict:
    """What step 8 needs of a CosMx section (before steps 4-6): the slide mm and FOV of its cells (the FOV boxes) and
    the rule minimum of its tumour on its slide (prepare_cosmx_slide; the reference of the authors' CosMx shift)."""
    reference = slide_info["rule_minima"].get(row.tumour, {}).get("min_mm")
    if reference is None:
        raise ValueError(f"{row.section}: no cell of {row.cosmx_slide} satisfies the {row.tumour} rule "
                         f"(COSMX_TUMOUR_RULES), so the authors' CosMx shift (step 8) has no reference; check the "
                         f"slide coordinates (--inspect) and --cosmx_fov_overrides")
    return {"slide_mm": adata.obs[["x_slide_mm", "y_slide_mm"]].to_numpy(dtype=np.float64),
            "fov": adata.obs["fov"].to_numpy(), "reference_min_mm": reference}


def apply_shared_area(sections: dict, table: pd.DataFrame, raw: dict) -> dict:
    """Step 8: the shared-area columns of every section and the alignment QC of each tumour with an xmt1 and a CosMx
    section. `raw` holds, per section, the coordinates the FOV boxes are computed from (before steps 4-6) and, for
    CosMx, the tumour's rule minimum (`reference_min_mm`, the reference of the authors' shift); the alignment QC also
    records the minimum of the FOV cells, the rule minimum and their offset."""
    for adata in sections.values():
        adata.obs["cosmx_fov"] = ""
        adata.obs["fov_has_xenium"] = False
        adata.obs["in_shared_area"] = False
    alignment_qc = {}
    for tumour in TUMOURS:
        rows = table[table["tumour"] == tumour]
        xmt1 = rows[rows["platform"] == "xmt1"]["section"].tolist()
        cosmx = rows[rows["platform"] == "cosmx"]["section"].tolist()
        if not (xmt1 and cosmx):
            continue
        xenium, cosmx_adata = sections[xmt1[0]], sections[cosmx[0]]
        boxes = raw[cosmx[0]]
        raw_fov = readers.xenium_in_cosmx_fovs(raw[xmt1[0]]["xy_um"], boxes["slide_mm"], boxes["fov"], tumour,
                                               boxes["reference_min_mm"])
        fov_of = dict(zip(raw[xmt1[0]]["original_cell_id"], raw_fov))
        xenium_fov = xenium.obs["original_cell_id"].astype(str).map(fov_of).to_numpy()
        cosmx_fov = cosmx_adata.obs["fov"].to_numpy()
        result = readers.shared_area(xenium_fov, cosmx_fov)
        result["qc"].update(readers.shared_area_reference(boxes["slide_mm"], boxes["reference_min_mm"]))
        alignment_qc[tumour] = result["qc"]
        xenium.obs["cosmx_fov"] = np.asarray(xenium_fov, dtype=str)
        xenium.obs["fov_has_xenium"] = result["xenium_in"]
        xenium.obs["in_shared_area"] = result["xenium_in"]
        cosmx_adata.obs["cosmx_fov"] = np.asarray(cosmx_fov).astype(str)
        cosmx_adata.obs["fov_has_xenium"] = result["cosmx_in"]
        cosmx_adata.obs["in_shared_area"] = result["cosmx_in"]
        print(f"Shared area {tumour}: {result['qc']}", flush=True)
    return alignment_qc


def shared_area_rule(alignment_qc: dict, table: pd.DataFrame) -> bool:
    """Rule R1-d: the shared area applies (shared_area_applied) only if the alignment QC exists and passes for every
    tumour of the sections table; otherwise claim X uses whole sections."""
    tumours = sorted(set(table["tumour"]))
    return bool(tumours) and all(tumour in alignment_qc and alignment_qc[tumour]["pass"] for tumour in tumours)


# ---------------------------------------------------------------- step 10: corpus-overlap check

def h5ad_screen(file_path: Path) -> dict:
    """uns['assay'] and uns['batch_slot_note'] (None if absent) and n_obs of an h5ad file, read with h5py (no AnnData
    load)."""
    import h5py

    def uns_string(f, key):
        if "uns" not in f or key not in f["uns"] or not isinstance(f["uns"][key], h5py.Dataset):
            return None
        value = f["uns"][key][()]
        return value.decode() if isinstance(value, bytes) else str(value)

    with h5py.File(file_path, "r") as f:
        X = f["X"]
        if isinstance(X, h5py.Dataset):
            n_obs = int(X.shape[0])
        else:
            shape = X.attrs.get("shape", X.attrs.get("h5sparse_shape"))
            n_obs = int(shape[0])
        return {"assay": uns_string(f, "assay"), "batch_slot_note": uns_string(f, "batch_slot_note"), "n_obs": n_obs}


def detection_rates(genes: np.ndarray, detected: np.ndarray, n_cells: int) -> pd.Series:
    rates = pd.Series(np.asarray(detected, dtype=np.float64) / max(n_cells, 1), index=pd.Index(genes, dtype=str))
    return rates.groupby(level=0).mean()


def section_overlap_summary(adata: ad.AnnData) -> dict:
    """What the overlap check compares of a Cervilla section: coordinates in um, per-cell totals, detection rates of
    OVERLAP_DETECTION_CELLS cells (by Ensembl id)."""
    X = sp.csr_matrix(adata.X)
    rows = np.sort(np.random.default_rng(OVERLAP_SEED).choice(adata.n_obs, min(adata.n_obs, OVERLAP_DETECTION_CELLS),
                                                             replace=False))
    detected = np.asarray((X[rows] > 0).sum(axis=0)).ravel()
    return {"n_obs": int(adata.n_obs), "assay": str(adata.uns["assay"]),
            "xy_um": np.asarray(adata.obsm["spatial_um"], dtype=np.float64)[:, :2],
            "totals": np.asarray(X.sum(axis=1)).ravel(),
            "detection": detection_rates(adata.var["ensembl_id"].astype(str).to_numpy(), detected, len(rows))}


def h5ad_row_reader(X, n_vars: int):
    """Rows [start, stop) of the X of an open h5ad file as a scipy CSR matrix, read with h5py (anndata's backed
    sparse slicing depends on private scipy API that newer scipy versions lack): dense X, CSR (row ranges of indptr) or
    CSC (read whole)."""
    import h5py

    if isinstance(X, h5py.Dataset):
        return lambda start, stop: sp.csr_matrix(X[start:stop])
    encoding = X.attrs.get("encoding-type", X.attrs.get("h5sparse_format", "csr_matrix"))
    encoding = encoding.decode() if isinstance(encoding, bytes) else str(encoding)
    shape = tuple(int(v) for v in X.attrs.get("shape", X.attrs.get("h5sparse_shape")))
    if encoding.startswith("csc"):
        whole = sp.csc_matrix((X["data"][:], X["indices"][:], X["indptr"][:]), shape=shape).tocsr()
        return lambda start, stop: whole[start:stop]
    data, indices, indptr = X["data"], X["indices"], X["indptr"]

    def rows(start, stop):
        pointers = indptr[start:stop + 1].astype(np.int64)
        return sp.csr_matrix((data[pointers[0]:pointers[-1]], indices[pointers[0]:pointers[-1]],
                              pointers - pointers[0]), shape=(stop - start, n_vars))

    return rows


def candidate_summary(file_path: Path, n: int) -> dict:
    """The same for a corpus silver file of n cells, read with h5py in row chunks (coordinates as stored: Xenium um,
    CosMx px)."""
    import h5py

    try:
        from anndata.io import read_elem
    except ImportError:  # anndata < 0.11
        from anndata.experimental import read_elem
    with h5py.File(file_path, "r") as f:
        var = read_elem(f["var"])
        genes = (var["ensembl_id"].astype(str).to_numpy() if "ensembl_id" in var.columns
                 else var.index.astype(str).to_numpy())
        xy = (np.asarray(read_elem(f["obsm"]["spatial"]), dtype=np.float64)[:, :2]
              if "obsm" in f and "spatial" in f["obsm"] else None)
        read_rows = h5ad_row_reader(f["X"], len(genes))
        sample = np.sort(np.random.default_rng(OVERLAP_SEED).choice(n, min(n, OVERLAP_DETECTION_CELLS), replace=False))
        totals, detected = np.zeros(n), np.zeros(len(genes))
        for start in range(0, n, OVERLAP_CHUNK):
            stop = min(n, start + OVERLAP_CHUNK)
            block = read_rows(start, stop)
            totals[start:stop] = np.asarray(block.sum(axis=1)).ravel()
            chosen = sample[(sample >= start) & (sample < stop)] - start
            if len(chosen):
                detected += np.asarray((block[chosen] > 0).sum(axis=0)).ravel()
    return {"n_obs": n, "xy": xy, "totals": totals, "detection": detection_rates(genes, detected, len(sample))}


def coordinate_keys(xy: np.ndarray) -> np.ndarray:
    """The set of min-shifted coordinates rounded to 1 um, as int64 keys."""
    grid = np.rint(xy - xy.min(axis=0)).astype(np.int64)
    return np.unique(grid[:, 0] * (1 << 32) + grid[:, 1])


def best_jaccard(section_keys: np.ndarray, candidate_xy: np.ndarray, candidate_assay) -> tuple:
    """The largest Jaccard index of the section's coordinate keys with the candidate's, over the candidate's units
    (um; CosMx or unknown assays also px at OVERLAP_COSMX_UM_PER_PX) and its 8 axis-aligned orientations (x/y swapped,
    x flipped, y flipped: every 90-degree rotation and mirror image). A flip is a negation: coordinate_keys min-shifts."""
    scales = {"um": 1.0}
    if candidate_assay in (None, "cosmx"):
        scales.update({f"px*{scale}": scale for scale in OVERLAP_COSMX_UM_PER_PX})
    best, best_variant = 0.0, ""
    for unit, scale in scales.items():
        for swap, flip_x, flip_y in OVERLAP_ORIENTATIONS:
            xy = candidate_xy * scale
            if swap:
                xy = xy[:, ::-1]
            if flip_x or flip_y:
                xy = xy * np.array([-1.0 if flip_x else 1.0, -1.0 if flip_y else 1.0])
            keys = coordinate_keys(xy)
            n_shared = len(np.intersect1d(section_keys, keys, assume_unique=True))
            value = n_shared / (len(section_keys) + len(keys) - n_shared)
            if value > best:
                best = value
                best_variant = (f"{unit}{', swapped' if swap else ''}{', x flipped' if flip_x else ''}"
                                f"{', y flipped' if flip_y else ''}")
    return best, best_variant


def within(path: Path, folders: list) -> bool:
    return any(path == folder or folder in path.parents for folder in folders)


def collect_candidate_files(roots: list, exclude_folders: list) -> dict:
    """The .h5ad files below the overlap roots, linked folders followed: the silver roots link dataset folders (folders
    of links to the datasets of a cohort; dataset folders linked between the roots), and Path.rglob does not descend
    into linked folders before Python 3.13. Each folder and file is taken once, by its real path (this also stops link
    loops); hidden files and everything in the excluded folders (the dataset's own silver folder) are skipped. Returns
    the files (real paths, in walk order), the dangling links (.h5ad names whose target is gone), the linked folders
    ({link, target, status: followed | already screened | excluded (own silver folder), outside_roots}), the excluded
    folders met (not linked) and the folders that could not be listed ({folder, error})."""
    excluded = [Path(os.path.realpath(folder)) for folder in exclude_folders]
    root_folders = [Path(os.path.realpath(root)) for root in roots if Path(root).is_dir()]
    files, dangling, linked, excluded_met, unlistable = [], [], [], [], []
    seen_folders, seen_files = set(), set()

    def unlisted(error: OSError):
        unlistable.append({"folder": str(error.filename), "error": repr(error)})

    for root in roots:
        if not Path(root).is_dir():
            print(f"Overlap check: {root} does not exist (skipped).", flush=True)
            continue
        print(f"Overlap check: collecting the .h5ad files below {root} (linked folders followed)...", flush=True)
        for folder, subfolders, names in os.walk(root, followlinks=True, onerror=unlisted):
            real = Path(os.path.realpath(folder))
            screened, own = real in seen_folders, within(real, excluded)
            if os.path.islink(folder):
                linked.append({"link": folder, "target": str(real), "outside_roots": not within(real, root_folders),
                               "status": "excluded (own silver folder)" if own
                               else "already screened" if screened else "followed"})
                if linked[-1]["outside_roots"] and linked[-1]["status"] == "followed":
                    print(f"Overlap check: following {folder} -> {real} (outside the roots)", flush=True)
            elif own and not screened:
                excluded_met.append(folder)
            if screened or own:
                subfolders[:] = []  # the folder's files were (or are never) taken: do not descend again
                seen_folders.add(real)
                continue
            seen_folders.add(real)
            subfolders.sort()
            for name in sorted(names):
                if name.startswith(".") or not name.endswith(".h5ad"):
                    continue
                path = os.path.join(folder, name)
                if not os.path.exists(path):  # a dangling link (or a link loop) holds no cells
                    dangling.append(path)
                    continue
                real_file = Path(os.path.realpath(path))
                if real_file not in seen_files and not within(real_file, excluded):
                    seen_files.add(real_file)
                    files.append(real_file)
    return {"files": files, "dangling": dangling, "linked": linked, "excluded": excluded_met,
            "unlistable": unlistable}


def compare_pair(section_keys: np.ndarray, summary: dict, candidate: dict, assay) -> dict:
    """The three tests of one (section, candidate) pair: Jaccard (and its variant), KS, detection r."""
    from scipy.stats import ks_2samp

    result = {}
    if candidate["xy"] is not None and len(candidate["xy"]):
        result["jaccard"], result["jaccard_variant"] = best_jaccard(section_keys, candidate["xy"], assay)
    result["ks"] = float(ks_2samp(summary["totals"], candidate["totals"], method="asymp").statistic)
    shared = summary["detection"].index.intersection(candidate["detection"].index)
    result["n_shared_genes"] = len(shared)
    a, b = summary["detection"][shared].to_numpy(), candidate["detection"][shared].to_numpy()
    if len(shared) >= 3 and a.std() > 0 and b.std() > 0:
        result["detection_r"] = float(np.corrcoef(a, b)[0, 1])
    return result


def overlap_check(summaries: dict, roots: list, exclude_folders: list, output_file_path: Path) -> dict:
    """Step 10 (module docstring). The candidates are collected (collect_candidate_files) and screened first (h5py:
    assay, n_obs, the uns batch_slot_note of this script), so that the number and size of the files read in full are
    printed before they are read; then each is read once and compared with its sections. Writes the TSV (one row per
    candidate pair, plus rows of section '*': first the note on the CosMx sections (OVERLAP_COSMX_SLIDE_NOTE, also in
    the record) if there are any, unreadable files, files of this dataset, dangling links, linked folders, excluded and
    unlistable folders) and returns the record of the sections JSON."""
    found = collect_candidate_files(roots, exclude_folders)
    cosmx_note = (OVERLAP_COSMX_SLIDE_NOTE if any(summary["assay"] == "cosmx" for summary in summaries.values())
                  else None)
    rows = ([{"section": "*", "candidate_file": "", "flagged": False, "flags": "", "status": f"note: {cosmx_note}"}]
            if cosmx_note else [])
    rows += [{"section": "*", "candidate_file": path, "flagged": False, "flags": "",
              "status": "dangling link (no file)"} for path in found["dangling"]]
    rows += [{"section": "*", "candidate_file": entry["link"], "flagged": False, "flags": "",
              "status": f"linked folder -> {entry['target']}: {entry['status']}"
                        f"{' (outside the roots)' if entry['outside_roots'] else ''}"} for entry in found["linked"]]
    rows += [{"section": "*", "candidate_file": folder, "flagged": False, "flags": "",
              "status": "excluded (own silver folder)"} for folder in found["excluded"]]
    # A folder that cannot be listed is reported, not flagged: the spec flags only by the three tests (an existing file
    # that cannot be read is flagged, as it could be a damaged corpus file)
    rows += [{"section": "*", "candidate_file": entry["folder"], "flagged": False, "flags": "",
              "status": f"unlistable folder: {entry['error']}"} for entry in found["unlistable"]]
    for entry in found["unlistable"]:
        print(f"WARNING: overlap check: {entry['folder']} cannot be listed ({entry['error']}).", flush=True)
    candidates, n_own = [], 0
    for file_path in found["files"]:
        try:
            screen = h5ad_screen(file_path)
        except Exception as e:  # noqa: BLE001 (flagged: a file that cannot be read cannot be ruled out)
            rows.append({"section": "*", "candidate_file": str(file_path), "flagged": True, "flags": "unreadable",
                         "status": f"unreadable: {e!r}"})
            continue
        if screen["batch_slot_note"] == BATCH_SLOT_NOTE:
            # A copy of this dataset's silver files (e.g. synced between the roots): written by this script after the
            # corpus was built, so it cannot be in the corpus
            n_own += 1
            rows.append({"section": "*", "candidate_file": str(file_path), "candidate_assay": screen["assay"] or "",
                         "candidate_n_cells": screen["n_obs"], "flagged": False, "flags": "",
                         "status": "excluded (own data: uns batch_slot_note of prepare_cervilla_data.py)"})
            continue
        sections = [section for section, summary in summaries.items()
                    if (screen["assay"] is None or screen["assay"] == summary["assay"])
                    and abs(screen["n_obs"] - summary["n_obs"]) / summary["n_obs"] <= OVERLAP_N_OBS_TOLERANCE]
        if sections:
            candidates.append((file_path, screen, sections))
    n_bytes = sum(os.path.getsize(file_path) for file_path, _, _ in candidates)
    n_pairs = sum(len(sections) for _, _, sections in candidates)
    linked_followed = [entry for entry in found["linked"] if entry["status"] == "followed"]
    print(f"Overlap check: {len(found['files'])} corpus silver files found ({len(linked_followed)} linked folders "
          f"followed, {sum(entry['outside_roots'] for entry in linked_followed)} of them outside the roots; "
          f"{len(found['dangling'])} dangling links; {n_own} files of this dataset excluded); {len(candidates)} files "
          f"({n_bytes / 1e9:.2f} GB) are read in full for {n_pairs} candidate pairs.", flush=True)
    section_keys = {section: coordinate_keys(summary["xy_um"]) for section, summary in summaries.items()}
    for file_path, screen, sections in candidates:
        try:
            candidate, error = candidate_summary(file_path, screen["n_obs"]), None
        except Exception as e:  # noqa: BLE001 (flagged: a candidate that cannot be read cannot be ruled out)
            candidate, error = None, e
        for section in sections:
            summary = summaries[section]
            rel_dn = abs(screen["n_obs"] - summary["n_obs"]) / summary["n_obs"]
            row = {"section": section, "section_assay": summary["assay"], "section_n_cells": summary["n_obs"],
                   "candidate_file": str(file_path), "candidate_assay": screen["assay"] or "",
                   "candidate_n_cells": screen["n_obs"], "rel_dn": round(rel_dn, 6)}
            flags = []
            if candidate is None:
                row["status"] = f"unreadable: {error!r}"
                flags.append("unreadable")
            else:
                try:
                    row.update(compare_pair(section_keys[section], summary, candidate, screen["assay"]))
                    row["status"] = "compared"
                except Exception as e:  # noqa: BLE001 (flagged: a pair that cannot be compared cannot be ruled out)
                    row["status"] = f"comparison failed: {e!r}"
                    flags.append("error")
            if row.get("jaccard", 0.0) > OVERLAP_JACCARD_MAX:
                flags.append("jaccard")
            if row.get("ks", 1.0) < OVERLAP_KS_MAX and rel_dn < OVERLAP_KS_DN_MAX:
                flags.append("ks")
            if row.get("detection_r", 0.0) > OVERLAP_R_MIN and rel_dn < OVERLAP_R_DN_MAX:
                flags.append("detection_r")
            row["flagged"], row["flags"] = bool(flags), ",".join(flags)
            rows.append(row)
        del candidate  # one candidate in memory at a time
    table = pd.DataFrame(rows, columns=OVERLAP_COLUMNS)
    output_file_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_file_path.with_name(f".{output_file_path.name}.tmp")
    table.to_csv(temporary_path, sep="\t", index=False)
    os.replace(temporary_path, output_file_path)
    n_flags = int(table["flagged"].fillna(False).astype(bool).sum())
    print(f"Overlap check: {n_pairs} candidate pairs compared, {n_flags} flagged; {output_file_path}", flush=True)
    if cosmx_note:
        print(f"Overlap check: note: {cosmx_note}.", flush=True)
    for row in table[table["flagged"].fillna(False).astype(bool)].itertuples():
        print(f"  FLAGGED {row.section} ~ {row.candidate_file}: {row.flags} (jaccard {row.jaccard}, ks {row.ks}, r "
              f"{row.detection_r}, |dn|/n {row.rel_dn})", flush=True)
    return {"status": "done", "checked": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "file": str(output_file_path), "note": cosmx_note, "n_flags": n_flags, "n_candidate_pairs": n_pairs,
            "n_files_screened": len(found["files"]), "n_files_read": len(candidates), "bytes_read": n_bytes,
            "n_excluded_own_data": n_own, "n_dangling_links": len(found["dangling"]),
            "n_linked_folders": len(found["linked"]), "n_linked_folders_followed": len(linked_followed),
            "n_linked_folders_outside_roots": sum(entry["outside_roots"] for entry in linked_followed),
            "n_unlistable_folders": len(found["unlistable"]), "roots": [str(root) for root in roots]}


# ---------------------------------------------------------------- outputs

def finalize_section(adata: ad.AnnData, row, label_obs: pd.DataFrame, label_qc: dict, common_genes: list,
                     zip_entry: dict, alignment_qc: dict) -> ad.AnnData:
    """The silver obs (in the order of the module docstring) and uns of a section."""
    obs = adata.obs
    obs["section"], obs["platform"], obs["panel"], obs["tumour"] = row.section, row.platform, row.panel, row.tumour
    for column, values in label_obs.items():
        obs[column] = values.to_numpy()
    platform_columns = COSMX_OBS_COLUMNS if row.platform == "cosmx" else readers.XENIUM_QC_COLUMNS
    columns = (FIRST_OBS_COLUMNS + [c for c in platform_columns if c in obs] + ["fov_edge"] + LABEL_OBS_COLUMNS
               + SHARED_AREA_OBS_COLUMNS)
    obs = obs[columns].copy()
    for column in ["section", "platform", "panel", "tumour", "cosmx_fov"] + (["slide"] if "slide" in obs else []):
        obs[column] = obs[column].astype(str).astype("category")
    for column in ["fov_edge", "fov_has_xenium", "in_shared_area"]:
        obs[column] = obs[column].astype(bool)
    adata.obs = obs
    reader = {key: adata.uns.pop(key) for key in ("xenium_panel", "xenium_feature_types", "cosmx_columns")
              if key in adata.uns}
    provenance = {"zenodo_record": str(row.zenodo_record), "zip": row.zip, "zip_md5": zip_entry["md5"],
                  "extracted_folder": row.extracted_folder, **PLATFORM_PROVENANCE[row.platform],
                  "xenium_design_id": reader.get("xenium_panel", {}).get("design_id", "")}
    adata.uns.update({"section": row.section, "platform": row.platform, "panel": row.panel,
                      "tumour": row.tumour, "batch_slot": row.borrowed_slot, "batch_slot_note": BATCH_SLOT_NOTE,
                      "provenance": provenance, "reader": json.dumps(reader, default=to_json),
                      "label_constants": dict(labels.LABEL_CONSTANTS), "label_genes": list(common_genes),
                      "label_qc": json.dumps(label_qc, default=to_json),
                      "shared_area": json.dumps(alignment_qc.get(row.tumour) if row.platform in ("cosmx", "xmt1")
                                                else "not applicable", default=to_json),
                      "source": "Cervilla, Grases et al. Genome Biol (2026), doi:10.1186/s13059-026-03937-y; Zenodo "
                                f"{row.zenodo_record} ({row.zip}); CC BY 4.0"})
    return adata


def write_silver(adatas: list, silver_folder: Path, dataset_name: str, stale: list) -> dict:
    """The silver files, written atomically (temporary file, then renamed); this dataset's files of sections no longer
    in the table are removed. Returns the path of each section."""
    silver_folder.mkdir(parents=True, exist_ok=True)
    check_silver_folder(silver_folder, dataset_name, [adata.uns["section"] for adata in adatas])
    for path in stale:
        print(f"Removing {path} (not in the sections table).", flush=True)
        path.unlink()
    for path in silver_folder.glob(f".{dataset_name}_*.h5ad.tmp"):
        path.unlink()
    paths = {}
    for adata in adatas:
        path = silver_folder / silver_file_name(dataset_name, adata.uns["section"])
        temporary_path = path.with_name(f".{path.name}.tmp")
        adata.write_h5ad(temporary_path)
        os.replace(temporary_path, path)
        paths[adata.uns["section"]] = path
        print(f"Saved {path} {adata.shape}.", flush=True)
    return paths


def label_qc_table(adatas: list) -> pd.DataFrame:
    """One row per section: label genes, low-information share, calls, classes and niche classes (shares), the call /
    cluster agreement and the markers that could not be scaled."""
    rows = []
    for adata in adatas:
        qc = json.loads(adata.uns["label_qc"])
        row = {"section": adata.uns["section"], "platform": adata.uns["platform"], "tumour": adata.uns["tumour"],
               "n_cells": qc["n_cells"], "n_label_genes": qc["n_label_genes"],
               "missing_label_genes": ",".join(qc["missing_label_genes"]),
               "low_information_share": round(qc["low_information_share"], 4),
               "call_vs_cluster_agreement": qc["call_vs_cluster_agreement"], "n_clusters": qc["n_clusters"],
               "markers_not_scaled": ",".join(sorted(g for g, info in qc["marker_scaling"].items()
                                                     if info["status"] != "ok"))}
        for cls in labels.CLASSES + [labels.UNASSIGNED]:
            row[f"call_{cls}"] = round(qc["call_share"].get(cls, 0.0), 4)
        for cls in labels.CLASSES + [labels.UNASSIGNED]:
            row[f"cell_class_{cls}"] = round(qc["cell_class_share"].get(cls, 0.0), 4)
        for niche in labels.NICHE_CLASSES + [labels.UNASSIGNED]:
            row[f"niche_class_{niche}"] = round(qc["niche_class_share"].get(niche, 0.0), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def code_record() -> dict:
    here = Path(__file__).resolve().parent
    data_preparation = here.parents[1] / "data_preparation"
    files = [here / "prepare_cervilla_data.py", here / "cervilla_labels.py", here / "ablation_utils.py",
             data_preparation / "cervilla_readers.py", data_preparation / "harmonize_bronze_to_silver.py",
             data_preparation / "download_cervilla_platform_data.py"]
    record = {path.name: file_sha1(path) for path in files}
    repro_commit = here.parents[2] / "REPRO_COMMIT"
    record["repro_commit"] = repro_commit.read_text().strip() if repro_commit.exists() else "unknown (not an export)"
    return record


def write_done(done_file_path: Path, paths: dict, md5s: dict, outputs: list):
    """The .done file (atomically, last): the silver files with their md5 and the other outputs."""
    write_text_atomic(done_file_path, "".join(f"silver: {paths[section]} {md5s[section]}\n" for section in paths)
                      + "".join(f"output: {path}\n" for path in outputs))
    print(f"Wrote {done_file_path}.", flush=True)


def output_paths(args) -> dict:
    silver_folder = Path(args.silver_directory_path)
    base = silver_folder.parent / args.dataset_name
    return {"silver": silver_folder, "sections": Path(f"{base}_sections.json"),
            "label_qc": Path(f"{base}_label_qc.tsv"), "overlap": Path(f"{base}_overlap_check.tsv"),
            "done": Path(f"{base}.done")}


def run_overlap_check(args, paths: dict, summary: dict, summaries: dict, silver_paths: dict, md5s: dict):
    """Step 10 and the end of the preparation: the overlap check, its record in the sections JSON (rewritten), then exit
    1 on any flag, else the .done file."""
    summary["overlap_check"] = overlap_check(summaries, args.overlap_silver_roots, [paths["silver"]], paths["overlap"])
    write_text_atomic(paths["sections"], json.dumps(summary, indent=2, default=to_json))
    if summary["overlap_check"]["n_flags"]:
        print(f"FAIL: the overlap check flagged {summary['overlap_check']['n_flags']} candidates ({paths['overlap']}); "
              f"no .done file.", flush=True)
        sys.exit(1)
    write_done(paths["done"], silver_paths, md5s, [paths["sections"], paths["label_qc"], paths["overlap"]])


def overlap_only(args, paths: dict):
    """--overlap_only: the overlap check of the written silver files (their md5s must be those of the sections JSON,
    which the preparation writes before its overlap check, so this also completes a preparation that ended during the
    check); the .done file is written if nothing is flagged."""
    if not paths["sections"].exists():
        raise FileNotFoundError(f"{paths['sections']} does not exist: the preparation ended before its overlap check; "
                                f"rerun the whole preparation.")
    summary = json.loads(paths["sections"].read_text())
    summaries, silver_paths, md5s = {}, {}, {}
    for entry in summary["sections"]:
        path = Path(entry["silver_file"])
        md5s[entry["section"]] = file_md5(path)
        if md5s[entry["section"]] != entry["md5"]:
            raise ValueError(f"{path} changed since {paths['sections']} was written: rerun the whole preparation.")
        silver_paths[entry["section"]] = path
        summaries[entry["section"]] = section_overlap_summary(ad.read_h5ad(path))
    run_overlap_check(args, paths, summary, summaries, silver_paths, md5s)


def main(args):
    paths = output_paths(args)
    paths["done"].unlink(missing_ok=True)
    if args.overlap_only:
        overlap_only(args, paths)
        return
    problems = labels.marker_table_problems(args.marker_table_file_path)
    if problems:
        raise ValueError(f"The marker table does not match cervilla_labels.py: {problems}")
    table = read_sections_table(Path(args.sections_table_file_path), args.batch_token_dataset_id)
    stale = check_silver_folder(paths["silver"], args.dataset_name, table["section"].tolist())
    bronze_directory_path = Path(args.bronze_directory_path)
    bronze = check_bronze(bronze_directory_path, table)
    with open(args.gene_mapping_dict_file_path, "rb") as file:
        gene_map = pickle.load(file)
    with open(args.token_dictionary_file_path, "rb") as file:
        token_dict = pickle.load(file)
    table_values = check_token_dictionary([table_uns(row) for row in table.itertuples()], token_dict,
                                          args.n_special_values)
    tie_break = load_tie_break(Path(args.norm_factor_file_path))
    overrides = read_fov_overrides(Path(args.cosmx_fov_overrides)) if args.cosmx_fov_overrides else {}
    unknown_slides = sorted({slide for slide, _ in overrides}
                            - set(table.loc[table["platform"] == "cosmx", "cosmx_slide"]))
    if unknown_slides:
        raise ValueError(f"--cosmx_fov_overrides names slides of no CosMx section of the table: {unknown_slides}")

    # Steps 1-6
    slides, sections, infos, raw = {}, {}, {}, {}
    for row in table.itertuples():
        print(f"== {row.section} (slot {row.borrowed_slot}; {row.zip})", flush=True)
        folder = bronze_directory_path / "extracted" / row.extracted_folder
        if row.platform == "cosmx":
            if row.cosmx_slide not in slides:
                slides[row.cosmx_slide] = prepare_cosmx_slide(folder, row.cosmx_slide, overrides)
            slide_adata, slide_info = slides[row.cosmx_slide]
            adata = slide_adata[slide_adata.obs["tumour"].to_numpy() == row.tumour].copy()
            if adata.n_obs == 0:
                raise ValueError(f"{row.section}: no CosMx cells of {row.tumour} on {row.cosmx_slide}")
            raw[row.section] = cosmx_shared_area_input(adata, slide_info, row)
            info = {"cosmx_slide": slide_info}
        else:
            adata = readers.read_xenium_bundle(folder)
            adata.obs["fov_edge"] = False
            raw[row.section] = {"xy_um": np.asarray(adata.obsm["spatial_um"], dtype=np.float64),
                                "original_cell_id": adata.obs["original_cell_id"].astype(str).to_numpy()}
            info = {"xenium_panel": adata.uns["xenium_panel"]}
        adata, harmonized = harmonize_section(adata, row, gene_map, token_dict, tie_break, args.min_genes)
        sections[row.section], infos[row.section] = adata, {**info, **harmonized}

    # Step 7: labels from the label genes present in every section
    common_genes = labels.common_label_genes(list(sections.values()))
    print(f"Label genes present in every section: {len(common_genes)} of {len(labels.LABEL_GENES)} (missing: "
          f"{sorted(set(labels.LABEL_GENES) - set(common_genes))}).", flush=True)
    label_results = {}
    for section, adata in sections.items():
        label_results[section] = labels.label_section(adata, genes=common_genes)
        print(f"{section}: cell_class {label_results[section][1]['cell_class_share']}", flush=True)

    # Step 8: shared area
    alignment_qc = apply_shared_area(sections, table, raw)
    shared_area_applied = shared_area_rule(alignment_qc, table)
    print(f"shared_area_applied: {shared_area_applied}", flush=True)

    # Silver files (step 9, the slots, was asserted with the table)
    finals = [finalize_section(sections[row.section], row, *label_results[row.section], common_genes,
                               bronze["entries"][row.zip], alignment_qc) for row in table.itertuples()]
    batch_values = check_token_dictionary([adata.uns for adata in finals], token_dict, args.n_special_values,
                                          genes={adata.uns["section"]: adata.var["ensembl_id"].astype(str).tolist()
                                                 for adata in finals})
    if batch_values != table_values:
        raise ValueError(f"The batch values of the silver uns {batch_values} are not those of the table {table_values}")
    silver_paths = write_silver(finals, paths["silver"], args.dataset_name, stale)
    md5s = {section: file_md5(path) for section, path in silver_paths.items()}

    # Step 11 (label QC) and the sections JSON come before the overlap check (step 10), which can be the longest step:
    # if the job ends during it, --overlap_only completes the preparation from the written files
    summaries = {adata.uns["section"]: section_overlap_summary(adata) for adata in finals}
    label_qc_table(finals).to_csv(paths["label_qc"].with_name(f".{paths['label_qc'].name}.tmp"), sep="\t", index=False)
    os.replace(paths["label_qc"].with_name(f".{paths['label_qc'].name}.tmp"), paths["label_qc"])
    entries = []
    for adata in finals:
        section = adata.uns["section"]
        entries.append({"section": section, "platform": adata.uns["platform"], "tumour": adata.uns["tumour"],
                        "panel": adata.uns["panel"], "batch_slot": adata.uns["batch_slot"],
                        "batch_id": f"{adata.uns['dataset_id']}_{adata.uns['batch']}",
                        "batch_value": batch_values[section], "silver_file": str(silver_paths[section]),
                        "md5": md5s[section], "n_cells": int(adata.n_obs), "n_genes": int(adata.n_vars),
                        "cell_class_counts": {str(k): int(v) for k, v in adata.obs["cell_class"].value_counts().items()},
                        "niche_class_counts": {str(k): int(v) for k, v in
                                               adata.obs["niche_class"].value_counts().items()},
                        "in_shared_area": int(adata.obs["in_shared_area"].sum()),
                        "fov_edge": int(adata.obs["fov_edge"].sum()),
                        "label_qc": json.loads(adata.uns["label_qc"]), "preparation": infos[section]})
    inputs = {"bronze_directory": str(bronze_directory_path), "download_manifest_md5": bronze["manifest_md5"],
              "zips": {name: {"md5": entry["md5"], "record": entry.get("record")}
                       for name, entry in sorted(bronze["entries"].items())},
              "sections_table": str(args.sections_table_file_path),
              "sections_table_md5": file_md5(args.sections_table_file_path),
              "marker_table": str(args.marker_table_file_path),
              "marker_table_md5": file_md5(args.marker_table_file_path),
              "token_dictionary": str(args.token_dictionary_file_path),
              "token_dictionary_md5": file_md5(args.token_dictionary_file_path),
              "norm_factor_file": str(args.norm_factor_file_path),
              "norm_factor_md5": file_md5(args.norm_factor_file_path),
              "gene_mapping_dict": str(args.gene_mapping_dict_file_path),
              "gene_mapping_dict_md5": file_md5(args.gene_mapping_dict_file_path),
              "cosmx_fov_overrides": str(args.cosmx_fov_overrides) if args.cosmx_fov_overrides else None,
              "cosmx_fov_overrides_md5": file_md5(args.cosmx_fov_overrides) if args.cosmx_fov_overrides else None,
              "min_genes": args.min_genes, "n_special_values": args.n_special_values}
    summary = {"format": SECTIONS_FORMAT,
               "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               "dataset_name": args.dataset_name, "silver_folder": str(paths["silver"]), "sections": entries,
               "alignment_qc": alignment_qc, "shared_area_applied": shared_area_applied,
               "label_genes": common_genes, "label_constants": dict(labels.LABEL_CONSTANTS),
               "markers": labels.MARKERS, "batch_slot_note": BATCH_SLOT_NOTE,
               "overlap_check": {"status": "pending", "file": str(paths["overlap"]), "n_flags": None},
               "label_qc_file": str(paths["label_qc"]), "code": code_record(), "inputs": inputs}
    write_text_atomic(paths["sections"], json.dumps(summary, indent=2, default=to_json))
    print(f"Section summary: {paths['sections']} (overlap check pending; if the job ends during the check, rerun with "
          f"--overlap_only); label QC: {paths['label_qc']}.", flush=True)

    # Step 10: the overlap check, then the .done file (or exit 1 on any flag)
    run_overlap_check(args, paths, summary, summaries, silver_paths, md5s)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Processing command line arguments...')
    parser.add_argument('--bronze_directory_path',
                        type=str,
                        default="/nfs/team361/sb75/DATASETS/bronze/cervilla_platforms",
                        help='Bronze folder of download_cervilla_platform_data.py (BRONZE_DIRECTORY_PATH).')
    parser.add_argument('--sections_table_file_path',
                        type=str,
                        default=str(Path(__file__).resolve().parents[2] / "inference" / "metatoken_testbeds"
                                    / "cervilla_sections.tsv"),
                        help='cervilla_sections.tsv (CERVILLA_SECTIONS_TABLE): sections, uns values and slots.')
    parser.add_argument('--dataset_name',
                        type=str,
                        default="cervilla_xc_3p",
                        help='EVAL_NAME; the silver files are <dataset name>_<section>.h5ad.')
    parser.add_argument('--silver_directory_path',
                        type=str,
                        required=True,
                        help='Silver folder of the dataset (<DATA_DIRECTORY_PATH>/silver/<EVAL_NAME>); the summary '
                             'files are written next to it.')
    parser.add_argument('--gene_mapping_dict_file_path',
                        type=str,
                        help='Gene symbol to Ensembl id dictionary of the TERRA corpus.')
    parser.add_argument('--token_dictionary_file_path',
                        type=str,
                        help='Human token dictionary.')
    parser.add_argument('--norm_factor_file_path',
                        type=str,
                        help='Norm factors of the corpus training split (tie_break_mean).')
    parser.add_argument('--batch_token_dataset_id',
                        type=int,
                        default=1022,
                        help='Dataset id of the borrowed batch slots (BATCH_TOKEN_DATASET_ID).')
    parser.add_argument('--n_special_values',
                        type=int,
                        default=1448,
                        help='N_SPECIAL_VALUES of the campaign, checked against the batch special values.')
    parser.add_argument('--cosmx_fov_overrides',
                        type=str,
                        default=None,
                        help='TSV (slide, fov, tumour) for the CosMx FOVs whose tumour the slide rules leave open, '
                             'written after reviewing inspect/cosmx_fov_table.tsv; tumour none leaves a FOV out.')
    parser.add_argument('--marker_table_file_path',
                        type=str,
                        default=str(Path(__file__).resolve().parent / labels.MARKER_TABLE_FILE_NAME),
                        help='The pre-registered marker table (checked against cervilla_labels.py).')
    parser.add_argument('--overlap_silver_roots',
                        type=str,
                        nargs='+',
                        default=list(OVERLAP_SILVER_ROOTS),
                        help='Silver roots of the corpus files of the overlap check.')
    parser.add_argument('--overlap_only',
                        action='store_true',
                        help='Only rerun the overlap check on the written silver files (and write the .done file if '
                             'nothing is flagged).')
    parser.add_argument('--min_genes',
                        type=int,
                        default=10,
                        help='Minimum detected genes per cell (as the TERRA corpus).')
    args = parser.parse_args()
    if not args.overlap_only:
        missing = [name for name in ("gene_mapping_dict_file_path", "token_dictionary_file_path",
                                     "norm_factor_file_path") if getattr(args, name) is None]
        if missing:
            parser.error(f"missing arguments: {', '.join('--' + name for name in missing)}")

    main(args)
