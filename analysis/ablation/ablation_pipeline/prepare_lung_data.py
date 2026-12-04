"""
This script prepares sections of the Vannan et al. (2025) lung fibrosis Xenium data (GEO GSE250346; 343-gene panel),
with the pathologist H&E region annotations as labels, for the lung ablations: the lung-specific data preparation of
the ablation pipeline (the paths are the values of `datasets/lung.env`). It reads the bronze folder that
`analysis/data_preparation/download_vannan_lung_data.py` writes.

1. Sections: `--samples` (LUNG_SAMPLES) are GEO sample names or the annotation table's pre-publication names; the
   latter are mapped with the downloader's `annotations/annotation_sample_names.csv`, because the authors' renaming did
   not carry the less/more affected labels over consistently. Each section's cells come from its Xenium output: counts
   of the cell-feature matrix (gene expression features) and the cell centroids in um (`obsm['spatial']`). For
   sections in a shared output (TMA5; VUILD104MA2, VUILD48LA1, VUILD105MA1), the section's cells are the cells of its
   transcripts file. The authors' clean-up tables of VUILD105MA1 are not applied (a warning names them).
2. Gene names: before publication, a decoding error had swapped 35 gene names. Per section, the per-gene totals of the
   matrix are compared with those of the section's transcripts file (qv >= 20, assigned to a cell; the transcripts files
   carry the corrected names). If they agree under the corrected names, the names are kept; if they agree under the
   old names, the 35 features are renamed to their corrected names; otherwise the script stops
   (`--gene_names keep|correct` overrides the check).
3. Labels: `region_type` is the annotated region type of a cell (misspellings merged). Cells outside every region, or in
   regions of several types (0.8% of the annotated cells), get `Unassigned`, which the evaluation does not score;
   `region_annotation` says which (annotated / none / several types). For annotated cells, the region instances, the
   authors' cell types (final_CT, final_lineage, final_sublineage) and computational niches (CNiche, TNiche) are kept
   for reference. The script stops if the annotated cells are not found at their annotated centroids (a wrong sample
   match).
4. Harmonization as for the TERRA corpus (`harmonize_batch`: Ensembl ids, cells with >= 10 genes, integer CSR counts),
   then removal of cells without a detected gene of the token dictionary, with X written canonical (sorted indices, no
   duplicates, no stored zeros; check_setup.py, checks 2 and 8). The human token dictionary has no special values for
   these sections, and the tokenizer needs a batch special value for each section, distinct between sections
   (check 2). Section k (in the order of `--samples`) therefore uses the slot `spv_<BATCH_TOKEN_DATASET_ID>_batch<k>`
   of a corpus dataset as `uns` dataset id and batch. Every arm is trained from scratch on these sections, so the slot
   only tells the sections apart. `uns` records the real provenance; do not use the batch metatoken of a pretrained
   TERRA model with these files.
5. Norm factors of the cohort (the selected sections; norm_factors.py with the tokenizer's constants), the schedule
   (EPOCHS and WARMUP matched to the mouse runs' 216,600 optimizer steps at 128 cells per step; `datasets/lung.env`
   reads them from the schedule file) and the token dictionary checks.

The silver files are `<silver folder>/<dataset name>_<GEO sample>.h5ad`. Silver files of an earlier selection are
removed, because the tokenizer reads every h5ad file in the folder. `<norm factors>.done` is removed first and written
last; the tokenization waits for it.

Run in the TERRA environment with the pinned TERRA code on the path; on the farm with `prepare_lung_data.lsf`:
```bash
cd /nfs/team361/sb75/terra-reproducibility/analysis/ablation/ablation_pipeline
bash setup_code.sh datasets/lung.env       # pinned TERRA code (only the environment check if it is there)
source datasets/lung.env && source "${ENV_PATH}/bin/activate" && export PYTHONPATH="${CODE_PATH}/src"
python prepare_lung_data.py --bronze_directory_path "${BRONZE_DIRECTORY_PATH}" --list_samples   # candidates, then exits
mkdir -p ../../../logs/ablation/lung_ablation
bsub -env "all,DATASET_ENV_FILE_PATH=datasets/lung.env" < prepare_lung_data.lsf
```
Then follow README.md, "Steps on the farm (OVCA)", from step 3 on, with `datasets/lung.env` instead of
`datasets/ovca.env` (`source datasets/lung.env` again first: it reads the silver files and the schedule).
"""

from __future__ import annotations

import argparse
import gzip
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

from ablation_utils import cells_without_vocabulary_genes
from norm_factors import compute_norm_factors

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data_preparation"))
import download_vannan_lung_data as lung_data  # noqa: E402
from harmonize_bronze_to_silver import harmonize_batch  # noqa: E402

LABEL_KEY = "region_type"
UNASSIGNED_LABEL = "Unassigned"
# Annotated cells must lie within 1 um of their annotated centroid in the section's cells table
CENTROID_TOLERANCE_UM = 1.0
CENTROID_MATCH_SHARE = 0.9
# Schedule of the mouse runs: 300 epochs of 722 iterations, 3 of them warmup (1%)
TARGET_STEPS = 300 * 722
CELLS_PER_GPU_STEP, N_GPUS = 32, 4  # base_config.yaml batch_size; run_ablation_array.lsf GPUs
ANNOTATION_COLUMNS = ["annotation_type_instance", "final_CT", "final_lineage", "final_sublineage", "CNiche", "TNiche"]


def resolve_samples(names: list[str],
                    bronze_directory_path: Path) -> list[tuple[str, list[str]]]:
    """GEO sample and annotation sample names of each requested section (GEO or annotation name)."""
    mapping = pd.read_csv(bronze_directory_path / "annotations" / "annotation_sample_names.csv")
    resolved = []
    for name in names:
        if name in lung_data.SAMPLE_TMAS:
            geo_sample = name
        else:
            rows = mapping[mapping["annotation_sample"] == name]
            if rows.empty or pd.isna(rows["geo_sample"].iloc[0]):
                raise ValueError(f"{name} is neither a GEO sample nor an annotation sample name with a GEO match "
                                 f"(annotation_sample_names.csv): check the downloader's matching.")
            geo_sample = rows["geo_sample"].iloc[0]
        annotation_names = mapping.loc[mapping["geo_sample"] == geo_sample, "annotation_sample"].tolist()
        resolved.append((geo_sample, annotation_names))
    geo_samples = [geo_sample for geo_sample, _ in resolved]
    if len(set(geo_samples)) != len(geo_samples):
        raise ValueError(f"Sections listed twice: {geo_samples}")
    return resolved


def bundle_files(manifest: dict,
                 geo_sample: str,
                 bronze_directory_path: Path) -> dict:
    """The Xenium bundle of a section, its cells table and cell-feature matrix, and the section's transcripts file."""
    records = {record["name"]: record for record in manifest["files"]}
    bundle = lung_data.bundle_of_sample(geo_sample, records)
    if bundle not in records:
        raise FileNotFoundError(f"{geo_sample}: its Xenium bundle {bundle} was not downloaded (TMA "
                                f"{lung_data.SAMPLE_TMAS[geo_sample]}; see the downloader's --tmas).")
    extracted = [bronze_directory_path / "xenium" / path for path in records[bundle]["extracted"]]
    matrices = [path for path in extracted if path.name == "cell_feature_matrix.h5"]
    cells_tables = [path for path in extracted if path.name in ("cells.csv.gz", "cells.parquet")]
    if len(matrices) != 1:
        raise ValueError(f"{geo_sample}: expected one cell-feature matrix in {bundle}, found {len(matrices)}.")
    next_to_matrix = sorted((path for path in cells_tables if path.parent == matrices[0].parent),
                            key=lambda path: path.name != "cells.csv.gz")
    if not next_to_matrix:
        raise ValueError(f"{geo_sample}: no cells table next to {matrices[0]}.")
    cells_table = next_to_matrix[0]
    transcripts = next((record["name"] for record in records.values()
                        if record["kind"] == "transcripts" and record.get("sample") == geo_sample), None)
    return {"bundle": bundle, "shared": bundle in (lung_data.SHARED_OUTPUT, lung_data.TMA5_OUTPUT),
            "matrix": matrices[0], "cells_table": cells_table,
            "transcripts": bronze_directory_path / "geo" / transcripts if transcripts else None}


def read_matrix(matrix_path: Path) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    """Gene expression counts (cells x genes, CSR), cell ids and gene names of a 10x cell-feature matrix."""
    import h5py

    with h5py.File(matrix_path, "r") as f:
        group = f["matrix"]
        n_features, n_cells = group["shape"][:]
        counts = sp.csc_matrix((group["data"][:], group["indices"][:], group["indptr"][:]),
                               shape=(n_features, n_cells)).T.tocsr()
        cell_ids = group["barcodes"][:].astype(str)
        names = group["features/name"][:].astype(str)
        is_gene = group["features/feature_type"][:].astype(str) == "Gene Expression"
    return counts[:, np.flatnonzero(is_gene)], cell_ids, names[is_gene]


def transcript_table(transcripts_path: Path,
                     columns: list[str]):
    """Chunks of a transcripts file (the given columns) without unassigned transcripts, with the sample prefixes removed
    from the cell ids of TMA5 and shared-output files (which have a `sample` column)."""
    with gzip.open(transcripts_path, "rt") as f:
        header = [column.strip().strip('"') for column in f.readline().split(",")]
    columns = [column for column in columns if column != "sample"] + (["sample"] if "sample" in header else [])
    for chunk in pd.read_csv(transcripts_path, usecols=columns, chunksize=5_000_000):
        cell_ids = chunk["cell_id"].astype(str)
        if "sample" in chunk.columns:
            prefixes = chunk["sample"].astype(str) + "_"
            cell_ids = pd.Series([cell_id[len(prefix):] if cell_id.startswith(prefix) else cell_id
                                  for cell_id, prefix in zip(cell_ids, prefixes)], index=chunk.index)
        chunk["cell_id"] = cell_ids
        yield chunk[~cell_ids.str.endswith("UNASSIGNED")]


def gene_name_state(counts: sp.csr_matrix,
                    gene_names: np.ndarray,
                    transcripts_path: Path) -> dict:
    """Whether the matrix's per-gene totals (over the given cells) equal those of the transcripts file (qv >= 20, the
    same cells) under the corrected gene names, under the old ones, or neither."""
    transcript_totals = pd.Series(dtype="float64")
    for chunk in transcript_table(transcripts_path, ["cell_id", "feature_name", "qv"]):
        is_control = chunk["feature_name"].astype(str).str.match(lung_data.NON_GENE_FEATURE_PATTERN)
        chunk = chunk[(chunk["qv"] >= 20) & ~is_control]
        transcript_totals = transcript_totals.add(chunk["feature_name"].astype(str).value_counts(), fill_value=0)
    matrix_totals = dict(zip(gene_names, np.asarray(counts.sum(axis=0)).ravel()))

    def agrees(a, b):
        return abs(a - b) <= max(1, 0.01 * max(a, b))

    swapped = [gene for gene in lung_data.GENE_NAME_CORRECTIONS if gene in matrix_totals]
    n_corrected = int(sum(agrees(matrix_totals[gene], transcript_totals.get(gene, 0)) for gene in swapped))
    n_old = int(sum(agrees(matrix_totals[gene], transcript_totals.get(lung_data.GENE_NAME_CORRECTIONS[gene], 0))
                    for gene in swapped))
    others = [gene for gene in matrix_totals if gene not in lung_data.GENE_NAME_CORRECTIONS]
    n_others = int(sum(agrees(matrix_totals[gene], transcript_totals.get(gene, 0)) for gene in others))
    state = ("corrected" if swapped and n_corrected == len(swapped)
             else "old" if swapped and n_old == len(swapped) else "inconclusive")
    return {"state": state, "n_swapped_genes": len(swapped), "n_agreeing_with_corrected_names": n_corrected,
            "n_agreeing_with_old_names": n_old, "n_other_genes": len(others), "n_other_genes_agreeing": n_others}


def read_section(geo_sample: str,
                 annotation_names: list[str],
                 files: dict,
                 annotations: pd.DataFrame,
                 gene_names_mode: str) -> tuple[ad.AnnData, dict]:
    """Counts, centroids and labels of one section (cells of its Xenium output, or of its transcripts file in a shared
    output), with the gene names checked (and corrected if needed)."""
    counts, cell_ids, gene_names = read_matrix(files["matrix"])
    cells = (pd.read_csv(files["cells_table"], usecols=["cell_id", "x_centroid", "y_centroid"])
             if files["cells_table"].name == "cells.csv.gz"
             else pd.read_parquet(files["cells_table"], columns=["cell_id", "x_centroid", "y_centroid"]))
    cells["cell_id"] = cells["cell_id"].astype(str)
    cells = cells.set_index("cell_id").reindex(cell_ids)
    if cells["x_centroid"].isna().any():
        raise ValueError(f"{geo_sample}: {int(cells['x_centroid'].isna().sum())} matrix cells are not in the cells "
                         f"table.")
    keep = np.ones(len(cell_ids), dtype=bool)
    if files["shared"]:
        if files["transcripts"] is None:
            raise FileNotFoundError(f"{geo_sample}: its transcripts file, which names its cells in the shared output, "
                                    f"was not downloaded.")
        section_cell_ids = set()
        for chunk in transcript_table(files["transcripts"], ["cell_id"]):
            section_cell_ids.update(chunk["cell_id"].unique())
        keep = np.isin(cell_ids, list(section_cell_ids))
        print(f"{geo_sample}: {int(keep.sum())} of {len(cell_ids)} cells of the shared output {files['bundle']} are in "
              f"its transcripts file.", flush=True)
        if geo_sample == "VUILD105MA1":
            print("WARNING: VUILD105MA1 overlaps other samples in its output; the authors' clean-up tables "
                  "(GSE250346_remove_coordinates/remove_nuclei_VUILD105MA1.csv.gz) are not applied.", flush=True)
    counts, cell_ids, cells = counts[np.flatnonzero(keep)], cell_ids[keep], cells.loc[cell_ids[keep]]

    # Gene names: corrected names as published, or renamed from the names before the correction
    info = {"geo_sample": geo_sample, "annotation_sample_names": annotation_names, "xenium_bundle": files["bundle"],
            "xenium_output_folder": files["matrix"].parent.name}
    if gene_names_mode == "auto":
        if files["transcripts"] is None:
            raise FileNotFoundError(f"{geo_sample}: no transcripts file to check the gene names against; download it "
                                    f"or set --gene_names.")
        check = gene_name_state(counts, gene_names, files["transcripts"])
        info["gene_name_check"] = check
        print(f"{geo_sample}: gene-name check {check}", flush=True)
        if check["state"] == "inconclusive":
            raise ValueError(f"{geo_sample}: the matrix agrees with its transcripts file neither under the corrected "
                             f"nor under the old gene names ({check}); inspect it, then set --gene_names keep|correct.")
        rename = check["state"] == "old"
    else:
        rename = gene_names_mode == "correct"
    if rename:
        gene_names = np.array([lung_data.GENE_NAME_CORRECTIONS.get(gene, gene) for gene in gene_names])
    info["gene_names"] = "renamed to the corrected names" if rename else "as in the matrix (corrected)"

    # Labels: the region type of each annotated cell; Unassigned outside regions or in regions of several types
    obs = pd.DataFrame({"original_cell_id": cell_ids, "sample": geo_sample}, index=[f"{geo_sample}_{cell_id}"
                                                                                    for cell_id in cell_ids])
    section_annotations = annotations[annotations["sample"].isin(annotation_names)]
    region_types = section_annotations.groupby("cell_id")["annotation_type"].agg(lambda x: sorted(set(x)))
    first_rows = section_annotations.drop_duplicates("cell_id").set_index("cell_id")
    n_types = obs["original_cell_id"].map(region_types.map(len)).fillna(0).astype(int).to_numpy()
    obs[LABEL_KEY] = np.where(n_types == 1, obs["original_cell_id"].map(region_types.str[0]), UNASSIGNED_LABEL)
    obs["region_annotation"] = np.select([n_types == 1, n_types > 1], ["annotated", "several types"], "none")
    instances = section_annotations.groupby("cell_id")["annotation_type_instance"].agg(
        lambda x: ";".join(sorted(set(x))))
    obs["region_instances"] = obs["original_cell_id"].map(instances)
    for column in ANNOTATION_COLUMNS[1:]:
        obs[column] = obs["original_cell_id"].map(first_rows[column])
    for column in [LABEL_KEY, "region_annotation", "region_instances", *ANNOTATION_COLUMNS[1:]]:
        obs[column] = obs[column].astype("category")
    info["n_cells_in_output_section"] = len(obs)
    info["n_annotated_cells_in_table"] = int(section_annotations["cell_id"].nunique())
    info["n_cells_by_region_annotation"] = {key: int(n) for key, n in obs["region_annotation"].value_counts().items()}

    # Annotated cells must sit at their annotated centroids (else the sample match is wrong)
    joined = first_rows[["x_centroid", "y_centroid"]].join(cells, rsuffix="_output", how="left")
    found = joined["x_centroid_output"].notna()
    distances = np.hypot(joined["x_centroid"] - joined["x_centroid_output"],
                         joined["y_centroid"] - joined["y_centroid_output"])
    share = float((distances <= CENTROID_TOLERANCE_UM).mean()) if len(joined) else 0.0
    info["annotated_cells_at_their_centroid"] = round(share, 4)
    info["annotated_cells_not_in_output"] = int((~found).sum())
    if len(joined) == 0 or share < CENTROID_MATCH_SHARE:
        raise ValueError(f"{geo_sample}: only {share:.1%} of the annotated cells of {annotation_names} lie within "
                         f"{CENTROID_TOLERANCE_UM} um of their annotated centroid in {files['bundle']}: wrong match.")

    adata = ad.AnnData(X=counts, obs=obs, var=pd.DataFrame(index=pd.Index(gene_names)),
                       obsm={"spatial": cells[["x_centroid", "y_centroid"]].to_numpy(dtype=np.float32)})
    return adata, info


def schedule(n_cells: int) -> dict:
    """Epochs and warmup epochs that match the mouse runs in optimizer steps: DistributedSampler pads the cells to a
    multiple of the GPUs, and each GPU drops its last incomplete batch."""
    iterations_per_epoch = math.ceil(n_cells / N_GPUS) // CELLS_PER_GPU_STEP
    epochs = max(1, round(TARGET_STEPS / iterations_per_epoch))
    warmup = max(1, round(epochs / 100))
    return {"EPOCHS": epochs, "WARMUP": warmup, "N_CELLS": n_cells, "ITERATIONS_PER_EPOCH": iterations_per_epoch,
            "STEPS": epochs * iterations_per_epoch, "WARMUP_STEPS": warmup * iterations_per_epoch}


def batch_slots(token_dict: dict,
                dataset_id: int,
                n_sections: int) -> list[str]:
    """`batch<k>` slots of a corpus dataset with special values in the token dictionary, one per section."""
    slots = [f"batch{k}" for k in range(n_sections)]
    missing = [slot for slot in slots if f"spv_{dataset_id}_{slot}" not in token_dict]
    if missing:
        counts = {}
        for key in token_dict:
            parts = str(key).split("_")
            if len(parts) == 3 and parts[0] == "spv" and parts[2].startswith("batch") and parts[1].isdigit():
                counts[parts[1]] = counts.get(parts[1], 0) + 1
        candidates = sorted((dataset for dataset, n in counts.items() if n >= n_sections), key=int)
        missing_keys = [f"spv_{dataset_id}_{slot}" for slot in missing]
        raise KeyError(f"The token dictionary lacks {missing_keys}. Corpus datasets "
                       f"with >= {n_sections} batch slots: {candidates}; set BATCH_TOKEN_DATASET_ID to one of them.")
    return slots


def check_token_dictionary(adatas: list[ad.AnnData],
                           token_dict: dict,
                           n_special_values: int):
    """Gene coverage, special values of every section and the rows the special value embedding needs."""
    spv_start_idx = min(value for key, value in token_dict.items() if str(key).startswith("spv_"))
    max_cls_tokens = sum(1 for key in token_dict if "cls" in str(key))
    offset = spv_start_idx - 2 - max_cls_tokens
    batch_values = []
    for adata in adatas:
        keys = [f"spv_{adata.uns['dataset_id']}_{adata.uns['batch']}", f"spv_{adata.uns['assay']}",
                f"spv_{adata.uns['species']}", f"spv_{adata.uns['tissue']}"]
        missing = [key for key in keys if key not in token_dict]
        if missing:
            raise KeyError(f"{adata.uns['geo_sample']}: special values missing from the token dictionary: {missing}")
        batch_values.append(token_dict[keys[0]] - offset)
        n_in_dict = int(adata.var["ensembl_id"].isin(token_dict.keys()).sum())
        print(f"{adata.uns['geo_sample']}: {n_in_dict} of {adata.n_vars} genes in the token dictionary; batch slot "
              f"{keys[0]}, batch special value {batch_values[-1]}", flush=True)
    if len(set(batch_values)) != len(batch_values):
        raise ValueError(f"Sections share a batch special value: {batch_values}")
    needed = max(batch_values) - 1
    print(f"Batch special values {batch_values}: the configs need n_special_values >= {needed} (N_SPECIAL_VALUES "
          f"{n_special_values}: {'OK' if n_special_values >= needed else 'TOO SMALL'}).", flush=True)
    if n_special_values < needed:
        raise ValueError(f"N_SPECIAL_VALUES {n_special_values} < {needed}: raise it in datasets/lung.env.")


def list_samples(bronze_directory_path: Path):
    """The downloader's per-sample summary: candidate sections with their cells and annotation."""
    manifest = json.loads((bronze_directory_path / "download_manifest.json").read_text())
    rows = []
    for sample, entry in manifest.get("samples", {}).items():
        if not isinstance(entry, dict) or "error" in entry:
            continue
        rows.append({"geo_sample": sample, "tma": entry.get("tma"), "shared_output": entry.get("shared_output"),
                     "annotation_names": ",".join(entry.get("annotation_sample_names", [])),
                     "n_cells": entry.get("n_cells_with_transcripts") if entry.get("shared_output")
                     else entry.get("n_cells_in_output"),
                     "n_annotated": entry.get("n_annotated_cells"), "annotated_share": entry.get("annotated_share"),
                     "n_region_types": len(entry.get("region_types", [])),
                     "sample_type": (entry.get("geo_metadata") or {}).get("sample_type"),
                     "diagnosis": (entry.get("geo_metadata") or {}).get("clinical_diagnosis")})
    with pd.option_context("display.max_rows", None, "display.width", 200):
        print(pd.DataFrame(rows).sort_values(["tma", "geo_sample"]).to_string(index=False))


def main(args):
    bronze_directory_path = Path(args.bronze_directory_path)
    if args.list_samples:
        list_samples(bronze_directory_path)
        return
    done_file_path = Path(f"{args.norm_factor_file_path}.done")
    done_file_path.unlink(missing_ok=True)
    manifest = json.loads((bronze_directory_path / "download_manifest.json").read_text())
    with open(args.token_dictionary_file_path, "rb") as file:
        token_dict = pickle.load(file)
    with open(args.gene_mapping_dict_file_path, "rb") as file:
        gene_ensembl_map_dict = pickle.load(file)
    annotations = pd.read_csv(bronze_directory_path / "annotations" / lung_data.ANNOTATION_TABLE)
    annotations["annotation_type"] = annotations["annotation_type"].replace(lung_data.REGION_TYPE_SPELLINGS)
    annotations["cell_id"] = annotations["cell_id"].astype(str)
    # GEO metadata (diagnosis, less/more affected) of the downloaded samples
    gsm_samples = {record["gsm"]: record["sample"] for record in manifest["files"] if "gsm" in record}
    series_metadata = lung_data.read_series_matrix(bronze_directory_path / "geo" / lung_data.SERIES_MATRIX, gsm_samples)

    sections = resolve_samples(args.samples, bronze_directory_path)
    slots = batch_slots(token_dict, args.batch_token_dataset_id, len(sections))
    adatas, infos = [], []
    for (geo_sample, annotation_names), slot in zip(sections, slots):
        print(f"== {geo_sample} (annotation names {annotation_names}; batch slot "
              f"spv_{args.batch_token_dataset_id}_{slot})", flush=True)
        files = bundle_files(manifest, geo_sample, bronze_directory_path)
        adata, info = read_section(geo_sample, annotation_names, files, annotations, args.gene_names)
        metadata = series_metadata.get(geo_sample, {})
        diagnosis = metadata.get("clinical_diagnosis") or "unknown"
        uns_params = {"dataset_id": args.batch_token_dataset_id, "assay": "xenium", "species": "homo_sapiens",
                      "tissue": "lung", "condition": "healthy" if diagnosis == "Control" else "fibrosis",
                      "batch": slot}
        adata = harmonize_batch(adata, uns_params=uns_params, misc_params={"min_genes": args.min_genes},
                                gene_ensembl_map_dict=gene_ensembl_map_dict)
        empty = cells_without_vocabulary_genes(adata, token_dict)
        print(f"{geo_sample}: removing {int(empty.sum())} cells without a detected gene of the token dictionary.",
              flush=True)
        adata = adata[~empty].copy()
        adata.X.eliminate_zeros()
        adata.X.sum_duplicates()
        adata.X.sort_indices()
        assert adata.obs_names.is_unique and adata.obs["cell_id"].is_unique
        adata.uns.update({"geo_sample": geo_sample, "gsm": metadata.get("gsm") or "unknown",
                          "tma": lung_data.SAMPLE_TMAS[geo_sample],
                          "clinical_diagnosis": diagnosis, "sample_type": metadata.get("sample_type") or "unknown",
                          "annotation_sample_names": annotation_names, "source": "Vannan et al. Nat Genet (2025), GEO "
                          "GSE250346; labels: GSE250346_HE_annotations (pathologist H&E regions)",
                          "batch_slot_note": f"dataset_id and batch are a borrowed special value slot "
                          f"(spv_{args.batch_token_dataset_id}_{slot}) that only tells the sections apart; not corpus "
                          f"dataset {args.batch_token_dataset_id}",
                          "xenium_bundle": info["xenium_bundle"], "gene_names": info["gene_names"]})
        info.update({"batch_slot": f"spv_{args.batch_token_dataset_id}_{slot}", "n_cells": adata.n_obs,
                     "n_genes": adata.n_vars,
                     "label_counts": {key: int(n) for key, n in adata.obs[LABEL_KEY].value_counts().items()}})
        print(f"{geo_sample}: {adata.n_obs} cells, {adata.n_vars} genes; {LABEL_KEY}:\n"
              f"{adata.obs[LABEL_KEY].value_counts().to_string()}", flush=True)
        adatas.append(adata)
        infos.append(info)
    check_token_dictionary(adatas, token_dict, args.n_special_values)

    # Silver files: replace the files of an earlier selection (the tokenizer reads every h5ad file of the folder)
    silver_directory_path = Path(args.silver_directory_path)
    silver_directory_path.mkdir(parents=True, exist_ok=True)
    new_paths = [silver_directory_path / f"{args.dataset_name}_{info['geo_sample']}.h5ad" for info in infos]
    others = [path for path in silver_directory_path.glob("*.h5ad")
              if path not in new_paths and not path.name.startswith(f"{args.dataset_name}_")]
    if others:
        raise FileExistsError(f"{silver_directory_path} holds h5ad files that this script did not write: {others}")
    for path in silver_directory_path.glob(f"{args.dataset_name}_*.h5ad"):
        if path not in new_paths:
            print(f"Removing {path} (not in the selection).", flush=True)
            path.unlink()
    for adata, path in zip(adatas, new_paths):
        temporary_path = path.with_name(f".{path.name}.tmp")
        adata.write_h5ad(temporary_path)
        os.replace(temporary_path, path)
        print(f"Saved {path} {adata.shape}.", flush=True)

    # Norm factors of the cohort, schedule and summary; the .done file last
    norm_factor_df = compute_norm_factors(adatas)
    norm_factor_df.to_csv(args.norm_factor_file_path, index=False)
    print(f"Saved normalization factors of {len(norm_factor_df)} genes to {args.norm_factor_file_path}.", flush=True)
    plan = schedule(sum(adata.n_obs for adata in adatas))
    Path(args.schedule_file_path).write_text("".join(f"{key}={value}\n" for key, value in plan.items()))
    print(f"Schedule {plan} written to {args.schedule_file_path} (datasets/lung.env reads EPOCHS and WARMUP).",
          flush=True)
    summary_path = silver_directory_path.parent / f"{args.dataset_name}_sections.json"
    summary_path.write_text(json.dumps({"sections": infos, "schedule": plan}, indent=2, default=str))
    print(f"Section summary: {summary_path}", flush=True)
    done_file_path.write_text("".join(f"silver: {path}\n" for path in new_paths)
                              + f"norm_factors: {args.norm_factor_file_path}\nschedule: {args.schedule_file_path}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Processing command line arguments...')
    parser.add_argument('--bronze_directory_path',
                        type=str,
                        required=True,
                        help='Bronze folder of download_vannan_lung_data.py.')
    parser.add_argument('--list_samples',
                        action='store_true',
                        help='Print the candidate sections (cells, annotated share, region types) and exit.')
    parser.add_argument('--samples',
                        type=str,
                        nargs='+',
                        help='Sections: GEO sample names or annotation sample names (LUNG_SAMPLES).')
    parser.add_argument('--dataset_name',
                        type=str,
                        help='DATASET_NAME; the silver files are <dataset name>_<GEO sample>.h5ad.')
    parser.add_argument('--silver_directory_path',
                        type=str,
                        help='Silver folder of the dataset (<DATA_DIRECTORY_PATH>/silver/<DATASET_NAME>).')
    parser.add_argument('--norm_factor_file_path',
                        type=str,
                        help='Output per-gene normalization factors.')
    parser.add_argument('--schedule_file_path',
                        type=str,
                        help='Output EPOCHS/WARMUP file that datasets/lung.env reads.')
    parser.add_argument('--gene_mapping_dict_file_path',
                        type=str,
                        help='Gene symbol to Ensembl id dictionary of the TERRA corpus.')
    parser.add_argument('--token_dictionary_file_path',
                        type=str,
                        help='Human token dictionary.')
    parser.add_argument('--batch_token_dataset_id',
                        type=int,
                        default=1020,
                        help='Corpus dataset whose batch special value slots (batch0, batch1, ...) the sections use.')
    parser.add_argument('--n_special_values',
                        type=int,
                        default=1448,
                        help='N_SPECIAL_VALUES of the env file, checked against the batch special values.')
    parser.add_argument('--gene_names',
                        choices=["auto", "keep", "correct"],
                        default="auto",
                        help='auto: check every section against its transcripts file; keep / correct: skip the check.')
    parser.add_argument('--min_genes',
                        type=int,
                        default=10,
                        help='Minimum detected genes per cell (as the TERRA corpus).')
    args = parser.parse_args()
    if not args.list_samples:
        missing = [name for name in ("samples", "dataset_name", "silver_directory_path", "norm_factor_file_path",
                                     "schedule_file_path", "gene_mapping_dict_file_path", "token_dictionary_file_path")
                   if getattr(args, name) is None]
        if missing:
            parser.error(f"missing arguments: {', '.join('--' + name for name in missing)}")

    main(args)
