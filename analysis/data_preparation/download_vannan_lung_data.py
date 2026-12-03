"""
This script downloads the 10x Xenium lung data of Vannan et al., "Spatial transcriptomics identifies molecular niche
dysregulation associated with distal lung remodeling in pulmonary fibrosis", Nat Genet (2025), with the pathologist
annotations of the H&E images of the same sections, from GEO (GSE250346) to the bronze tier.

Data: 45 lung samples (healthy donors and pulmonary fibrosis; tissue microarray cores; 343-gene panel) on five tissue
microarrays (TMAs). On TMA1-4 (28 samples) each sample has its own Xenium output, except VUILD104MA2, VUILD48LA1 and
VUILD105MA1, which share one output because their fields of view overlapped; TMA5 (17 samples) has one output for the
whole slide. The per-sample `transcripts.csv.gz` files carry sample-prefixed cell ids, so they assign the cells of the
shared outputs to samples. Before publication the authors corrected a codeword decoding error that had swapped 35 gene
names (`GSE250346_RDS_README.txt`); the manifest checks whether an extracted cell-feature matrix carries the corrected
names (see below).

Annotations (`GSE250346_HE_annotations.tar.gz`): one GeoJSON per annotated region (25 region types, e.g.
`fibroblastic_focus`, `TLS`, `granuloma`, `normal_alveoli`), in folders per TMA and sample, and
`cells_partitioned_by_annotation.csv`, which assigns the authors' cells (`sample`, `full_cell_id` =
<sample>_<Xenium cell id>, `cell_id`, centroids in um, cell types, CNiche/TNiche) to the regions. A cell can lie in
several regions (0.8% of the 770,092 annotated cells). The authors removed regions that were poor examples of their
feature, held no cells or covered more than 95% of a sample's cells. The table names most samples by their
pre-publication names, whose less/more affected labels did not always carry over (e.g. TILD028MF is GEO's TILD028LA),
so the script matches them to the GEO samples (see below) and writes the result to
`annotations/annotation_sample_names.csv`.

Downloaded by default (about 150 GB; `--tmas` selects TMAs):
- the Xenium output bundles (`.tar.gz`: the 25 per-sample bundles of TMA1-4, the shared bundle of the three
  overlapping samples and the TMA5 bundle), kept so that the samples can be opened in Xenium Explorer;
  `--skip_xenium_bundles` leaves them out (about 16 GB remain);
- the per-sample `transcripts.csv.gz` files;
- always: the annotations, the authors' Seurat object (nucleus counts and cell metadata) with its README, the two
  VUILD105MA1 clean-up tables and GEO's series matrix (sample metadata: diagnosis, less/more affected, TMA, punch
  size, age, sex).
Never downloaded: the GraphSAGE transcript embeddings and node tables (65 GB). The H&E images (per-sample registered
images and whole-slide images, 17 GB) only with `--include_he_images`.

GEO publishes no checksums. Each per-sample file is checked against the size in GEO's `filelist.txt` (pinned by MD5),
each series file against a pinned size, and every gzip stream is read to its end, which checks its CRC-32 and length
(a marker file skips this on reruns). Interrupted downloads are resumed. From each Xenium bundle, the files that
TERRA's harmonization reads (cells table, cell-feature matrix, gene panel, experiment and metrics files) are extracted
to `xenium/<output folder>/`, and the annotations to `annotations/`. `download_manifest.json` records the sources,
sizes and checks, and
- the annotation summary: cells, regions and samples per region type, cells in several region types, annotated cells
  per annotation sample name;
- the GEO sample of each annotation sample name: given by the old sample names in the transcripts files that have
  them (TMA5 and the three samples of the shared output), or found as the one GEO sample of the same donor in whose
  Xenium cells table at least 90% of the annotated cells lie within 1 um of their annotated centroid (cell ids repeat
  between outputs, so the centroids decide);
- per GEO sample: its metadata, the Xenium output its cells come from, its number of cells and the share of them that
  is annotated;
- for `--gene_name_check_samples` (default VUHD095, the smallest sample with its own bundle): whether the per-gene
  totals of the extracted cell-feature matrix equal those of the sample's transcripts file (qv >= 20, assigned to a
  cell) under the corrected gene names or under the names from before the correction.

Usage:
```bash
python download_vannan_lung_data.py --output_directory_path /lustre/scratch126/cellgen/lotfollahi/DATASETS/bronze/vannan_lung_fibrosis
python download_vannan_lung_data.py --tmas 1 4 --skip_xenium_bundles   # e.g. only TMA1 and TMA4, without the bundles
```
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import gzip
import hashlib
import http.client
import json
import re
import shutil
import tarfile
import threading
import time
import urllib.request
import zlib
from pathlib import Path, PurePosixPath


CHUNK_SIZE = 8 * 1024 * 1024
USER_AGENT = "terra-reproducibility"

GEO_ACCESSION = "GSE250346"
SERIES_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE250nnn/GSE250346/suppl"
# GEO's table of the per-sample files (name, size); pinned by size and MD5 (state of 2025-06-20)
FILELIST = ("filelist.txt", 18235, "0010ac828b488a7e661144025869eb65")
ANNOTATION_ARCHIVE = "GSE250346_HE_annotations.tar.gz"
ANNOTATION_TABLE = "GSE250346_HE_annotations/cells_partitioned_by_annotation.csv"
SHARED_OUTPUT = "GSE250346_output-XETG00048__0003789__VUILD104MA2VUILD48LA1VUILD105MA1__20230308__003731.tar.gz"
SHARED_OUTPUT_SAMPLES = ("VUILD104MA2", "VUILD48LA1", "VUILD105MA1")
TMA5_OUTPUT = "GSE250346_IPFTMA5.tar.gz"
# Series files: name -> (size in bytes, TMA (None: downloaded for every selection), kind)
SERIES_FILES = {
    ANNOTATION_ARCHIVE: (28290702, None, "annotations"),
    "GSE250346_RDS_README.txt": (5184, None, "readme"),
    "GSE250346_Seurat_GSE250346_CORRECTED_SEE_RDS_README_082024.rds": (1014335925, None, "seurat"),
    "GSE250346_remove_coordinates_VUILD105MA1.csv.gz": (109, None, "cleanup_table"),
    "GSE250346_remove_nuclei_VUILD105MA1.csv.gz": (2123, None, "cleanup_table"),
    SHARED_OUTPUT: (6585620892, 2, "xenium_output"),
    SHARED_OUTPUT.replace(".tar.gz", "_transcripts.csv.gz"): (774354169, 2, "transcripts"),
    TMA5_OUTPUT: (47808535828, 5, "xenium_output"),
    "GSE250346_IPFTMA1.svs.tiff.gz": (74033680, 1, "he_image"),
    "GSE250346_IPFTMA2.svs.tiff.gz": (52389771, 2, "he_image"),
    "GSE250346_IPFTMA3.svs.tiff.gz": (85406781, 3, "he_image"),
    "GSE250346_IPFTMA4.svs.tiff.gz": (64748979, 4, "he_image"),
    "GSE250346_IPFTMA5.svs.tiff.gz": (221159148, 5, "he_image"),
}
# Samples (GEO names) per TMA, from the folders of the annotation archive
SAMPLES_PER_TMA = {
    1: ["VUHD116A", "VUHD116B", "VUILD102LA", "VUILD102MA", "VUILD107MA", "VUILD96LA", "VUILD96MA"],
    2: ["VUHD069", "VUHD095", "VUHD113", "VUILD104MA1", "VUILD104MA2", "VUILD105MA1", "VUILD105MA2", "VUILD48LA1",
        "VUILD48LA2"],
    3: ["THD0008", "VUILD106MA", "VUILD110LA", "VUILD115MA"],
    4: ["THD0011", "TILD117LA", "TILD117MA1", "TILD175MA", "VUILD78LA", "VUILD78MA", "VUILD91LA", "VUILD91MA"],
    5: ["TILD028LA", "TILD049MA", "TILD080LA", "TILD111LA", "TILD113LA", "TILD117MA2", "TILD130LA", "TILD167LA",
        "TILD299MA", "TILD315MA", "VUHD038", "VUHD049", "VUHD090", "VUILD141MA", "VUILD142MA", "VUILD49LA",
        "VUILD58MA"],
}
SAMPLE_TMAS = {sample: tma for tma, samples in SAMPLES_PER_TMA.items() for sample in samples}
# Donor part of a sample name (e.g. VUILD102 in VUILD102LF and VUILD102MA), for matching annotation sample names
DONOR_PATTERN = re.compile(r"^(VUILD|VUHD|TILD|THD)0*(\d+)")
# Share of a sample's annotated cells that must lie within 1 um of their annotated centroid in a Xenium cells table
CENTROID_MATCH_SHARE = 0.9
SERIES_MATRIX = "GSE250346_series_matrix.txt.gz"
# Misspelled region types in the annotation archive
REGION_TYPE_SPELLINGS = {"epithelial_detatchment": "epithelial_detachment",
                         "ariway_smooth_muscle": "airway_smooth_muscle"}
# Files of a Xenium output that the harmonization reads
XENIUM_MEMBERS = {"cells.csv.gz", "cells.parquet", "cell_feature_matrix.h5", "gene_panel.json", "experiment.xenium",
                  "metrics_summary.csv"}
# Gene names before -> after the authors' correction of the codeword decoding (GSE250346_RDS_README.txt): before the
# correction, the counts of MRC1 were labelled ACTA2, and so on
GENE_NAME_CORRECTIONS = {
    "ACTA2": "MRC1", "APLNR": "TGFB3", "CCL18": "GDF15", "CCL21": "HLA-DRA", "CDKN2A": "FGF2", "CEACAM6": "ELN",
    "COL1A2": "ACTA2", "COL4A3": "LAMP3", "CSPG4": "APLNR", "ELANE": "WT1", "ELN": "PDGFRB", "FGF2": "PLIN2",
    "FGF7": "HES1", "FN1": "COL1A2", "GDF15": "SFRP4", "HES1": "TGFB2", "HLA-DRA": "CCL21", "ITGA3": "FGF7",
    "ITGAX": "ITGB1", "ITGB1": "ITGA3", "ITGB6": "FN1", "JCHAIN": "MUC5AC", "LAMP3": "CDKN2A", "LYZ": "ITGB6",
    "MRC1": "COL4A3", "MUC5AC": "PPARG", "PDGFRA": "ITGAX", "PDGFRB": "LYZ", "PLIN2": "CCL18", "PPARG": "JCHAIN",
    "SFRP4": "CEACAM6", "TGFB2": "PDGFRA", "TGFB3": "CSPG4", "TREM2": "ELANE", "WT1": "TREM2",
}
# Xenium control probes and codewords
NON_GENE_FEATURE_PATTERN = r"^(NegControl|BLANK|UnassignedCodeword|DeprecatedCodeword|Intergenic)"


def sample_file_url(gsm: str,
                    file_name: str) -> str:
    """URL of a per-sample supplementary file (GEO groups samples in folders of 1,000, e.g. GSM7990nnn)."""
    return f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:-3]}nnn/{gsm}/suppl/{file_name}"


def to_json(value):
    """JSON value of a numpy scalar or array (for the manifest)."""
    return value.item() if hasattr(value, "item") else value.tolist() if hasattr(value, "tolist") else str(value)


def file_md5(file_path: Path) -> str:
    hasher = hashlib.md5(usedforsecurity=False)
    with open(file_path, "rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_file(url: str,
                  file_path: Path,
                  size: int,
                  n_attempts: int = 5):
    """Download a file and check its size. Data is written to a `.part` file first so that interrupted downloads are
    resumed with an HTTP range request instead of restarted."""
    if file_path.exists() and file_path.stat().st_size == size:
        return
    file_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = file_path.with_name(f"{file_path.name}.part")
    for attempt in range(1, n_attempts + 1):
        try:
            offset = part_path.stat().st_size if part_path.exists() else 0
            if offset > size:
                part_path.unlink()
                offset = 0
            if offset < size:
                print(f"Downloading {file_path.name} ({size / 1e9:.2f} GB, starting at byte {offset})...", flush=True)
                request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                if offset > 0:
                    request.add_header("Range", f"bytes={offset}-")
                with urllib.request.urlopen(request, timeout=120) as response:
                    if offset > 0 and response.status != 206:
                        # The server sent the whole file, e.g. because it ignored the range request
                        offset = 0
                    with open(part_path, "ab" if offset > 0 else "wb") as f:
                        while chunk := response.read(CHUNK_SIZE):
                            f.write(chunk)
            n_bytes = part_path.stat().st_size
            if n_bytes != size:
                raise OSError(f"{file_path.name}: {n_bytes} of {size} bytes downloaded.")
            part_path.rename(file_path)
            print(f"Downloaded {file_path.name}.", flush=True)
            return
        except (OSError, http.client.HTTPException) as e:
            print(f"{file_path.name}: attempt {attempt}/{n_attempts} failed: {e!r}", flush=True)
            if attempt < n_attempts:
                time.sleep(60)
    raise RuntimeError(f"Failed to download {url} after {n_attempts} attempts.")


def marker_matches(marker_path: Path,
                   file_path: Path,
                   **expected) -> bool:
    """Whether a marker file records the current size and modification time of `file_path` (and `expected`)."""
    if not marker_path.exists():
        return False
    stat = file_path.stat()
    marker = json.loads(marker_path.read_text())
    return (marker.get("size") == stat.st_size and marker.get("mtime_ns") == stat.st_mtime_ns
            and all(marker.get(key) == value for key, value in expected.items()))


def write_marker(marker_path: Path,
                 file_path: Path,
                 **content):
    stat = file_path.stat()
    marker_path.write_text(json.dumps({"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, **content}, indent=2))


def verify_gzip(file_path: Path):
    """Read a gzip file to its end, which checks the CRC-32 and length of every gzip member."""
    marker_path = file_path.with_name(f"{file_path.name}.verified")
    if marker_matches(marker_path, file_path):
        return
    print(f"Checking the gzip stream of {file_path.name}...", flush=True)
    with gzip.open(file_path, "rb") as f:
        while f.read(CHUNK_SIZE):
            pass
    write_marker(marker_path, file_path, check="gzip CRC-32 and length")


def extract_tar_members(archive_path: Path,
                        output_directory_path: Path,
                        basenames: set | None,
                        claims: dict,
                        claims_lock: threading.Lock) -> list[str]:
    """Extract the regular files of a .tar.gz archive whose file name is in `basenames` (every file if None), skipping
    macOS metadata. Members are extracted to their path inside the archive, or below a folder named after the archive
    if they sit at its top level. The gzip stream is read to its end, which checks its CRC-32 and length. Returns the
    extracted paths, relative to the output directory."""
    marker_path = archive_path.with_name(f"{archive_path.name}.extracted")
    selection = sorted(basenames) if basenames is not None else "all"
    if marker_matches(marker_path, archive_path, selection=selection):
        members = json.loads(marker_path.read_text())["members"]
        if all((output_directory_path / path).is_file() for path in members):
            with claims_lock:
                claims.update({str(output_directory_path / path): archive_path.name for path in members})
            return members
    print(f"Extracting {archive_path.name}...", flush=True)
    archive_folder = archive_path.name.removesuffix(".tar.gz")
    extracted = []
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar:
            parts = [part for part in PurePosixPath(member.name).parts if part not in ("/", ".")]
            if not member.isfile() or not parts or parts[0] == "__MACOSX" or parts[-1] == ".DS_Store" \
                    or parts[-1].startswith("._"):
                continue
            if ".." in parts:
                raise ValueError(f"{archive_path.name}: member {member.name} points outside the output folder.")
            if basenames is not None and parts[-1] not in basenames:
                continue
            relative_path = str(PurePosixPath(*parts)) if len(parts) > 1 else f"{archive_folder}/{parts[0]}"
            target_path = output_directory_path / relative_path
            with claims_lock:
                if claims.setdefault(str(target_path), archive_path.name) != archive_path.name:
                    raise ValueError(f"{relative_path} is in both {claims[str(target_path)]} and {archive_path.name}.")
            if not (target_path.is_file() and target_path.stat().st_size == member.size):
                target_path.parent.mkdir(parents=True, exist_ok=True)
                part_path = target_path.with_name(f"{target_path.name}.part")
                with tar.extractfile(member) as source, open(part_path, "wb") as target:
                    shutil.copyfileobj(source, target, CHUNK_SIZE)
                part_path.rename(target_path)
            extracted.append(relative_path)
        # Read the rest of the gzip stream so that its CRC-32 and length are checked
        while tar.fileobj.read(CHUNK_SIZE):
            pass
    write_marker(marker_path, archive_path, selection=selection, members=extracted,
                 check="gzip CRC-32 and length")
    print(f"Extracted {len(extracted)} files from {archive_path.name}.", flush=True)
    return extracted


def read_filelist(filelist_path: Path) -> tuple[list[list[str]], dict]:
    """The per-sample file rows (File, name, time, size, type) of GEO's file table, and the sample of each GSM (named
    in its GraphSAGE embedding file)."""
    rows = [line.split("\t") for line in filelist_path.read_text().splitlines() if line.startswith("File\t")]
    gsm_samples = {name.split("_", 1)[0]: name.split("_", 1)[1].removesuffix("_50_embeddings.npy.gz")
                   for _, name, *_ in rows if name.endswith("_50_embeddings.npy.gz")}
    if sorted(gsm_samples.values()) != sorted(SAMPLE_TMAS):
        raise ValueError(f"The samples in {FILELIST[0]} differ from the pinned table: {sorted(gsm_samples.values())}")
    return rows, gsm_samples


def select_files(filelist_path: Path,
                 tmas: list[int],
                 skip_xenium_bundles: bool,
                 include_he_images: bool) -> list[dict]:
    """The files to download: the series files and, from GEO's file table, the per-sample files of the selected TMAs
    (Xenium bundles, transcripts and, optionally, registered H&E images; never the GraphSAGE embeddings and nodes)."""
    rows, gsm_samples = read_filelist(filelist_path)
    excluded_kinds = {"xenium_output"} if skip_xenium_bundles else set()
    if not include_he_images:
        excluded_kinds.add("he_image")
    files = []
    for name, (size, tma, kind) in SERIES_FILES.items():
        if (tma is None or tma in tmas) and kind not in excluded_kinds:
            files.append({"name": name, "url": f"{SERIES_URL}/{name}", "size": size, "kind": kind, "tma": tma})
    for _, name, _, size, _ in rows:
        gsm = name.split("_", 1)[0]
        sample = gsm_samples[gsm]
        if name.endswith(("_50_embeddings.npy.gz", "_node_meta.csv.gz")):
            continue
        if name.endswith("_transcripts.csv.gz"):
            kind = "transcripts"
        elif name.endswith(".tar.gz"):
            kind = "xenium_output"
        elif "_registered_HE." in name:
            kind = "he_image"
        else:
            raise ValueError(f"Unknown file in {FILELIST[0]}: {name}")
        if SAMPLE_TMAS[sample] in tmas and kind not in excluded_kinds:
            files.append({"name": name, "url": sample_file_url(gsm, name), "size": int(size), "kind": kind,
                          "tma": SAMPLE_TMAS[sample], "gsm": gsm, "sample": sample})
    return files


def process_file(file: dict,
                 output_directory_path: Path,
                 claims: dict,
                 claims_lock: threading.Lock) -> dict:
    """Download a file, check it and extract what is needed; a file that fails the check is downloaded once more."""
    file_path = output_directory_path / "geo" / file["name"]
    record = {key: value for key, value in file.items()}
    for attempt in range(2):
        download_file(file["url"], file_path, file["size"])
        try:
            if file["kind"] == "xenium_output":
                record["extracted"] = extract_tar_members(file_path, output_directory_path / "xenium",
                                                          XENIUM_MEMBERS, claims, claims_lock)
            elif file["kind"] == "annotations":
                record["extracted"] = extract_tar_members(file_path, output_directory_path / "annotations", None,
                                                          claims, claims_lock)
            else:
                with open(file_path, "rb") as f:
                    is_gzip = f.read(2) == b"\x1f\x8b"
                if is_gzip:
                    verify_gzip(file_path)
                record["check"] = "size, gzip CRC-32 and length" if is_gzip else "size"
            record.setdefault("check", "size, gzip CRC-32 and length")
            return record
        except (OSError, EOFError, zlib.error, tarfile.TarError) as e:
            print(f"{file_path.name} failed the check ({e!r}).", flush=True)
            if attempt == 1:
                raise
            print(f"Downloading {file_path.name} again...", flush=True)
            for path in (file_path, file_path.with_name(f"{file_path.name}.verified"),
                         file_path.with_name(f"{file_path.name}.extracted")):
                path.unlink(missing_ok=True)


def read_series_matrix(series_matrix_path: Path,
                       gsm_samples: dict) -> dict:
    """Sample metadata from GEO's series matrix: title and the `key: value` characteristics of every sample."""
    titles, accessions, characteristics = [], [], []
    with gzip.open(series_matrix_path, "rt") as f:
        for line in f:
            fields = [field.strip('"') for field in line.rstrip("\n").split("\t")]
            if fields[0] == "!Sample_title":
                titles = fields[1:]
            elif fields[0] == "!Sample_geo_accession":
                accessions = fields[1:]
            elif fields[0] == "!Sample_characteristics_ch1":
                characteristics.append(fields[1:])
    metadata = {}
    for i, gsm in enumerate(accessions):
        entry = {"gsm": gsm, "title": titles[i] if i < len(titles) else None}
        for row in characteristics:
            if i < len(row) and ": " in row[i]:
                key, value = row[i].split(": ", 1)
                entry[key.replace(" ", "_")] = value
        metadata[gsm_samples.get(gsm, gsm)] = entry
    return metadata


def donor_key(sample_name: str):
    match = DONOR_PATTERN.match(sample_name)
    return (match.group(1), int(match.group(2))) if match else sample_name


def bundle_of_sample(sample: str,
                     records_by_name: dict) -> str:
    """The Xenium bundle that holds a sample's cells: its own (TMA1-4), the shared one or the TMA5 one."""
    if sample in SHARED_OUTPUT_SAMPLES:
        return SHARED_OUTPUT
    if SAMPLE_TMAS[sample] == 5:
        return TMA5_OUTPUT
    return next((name for name, record in records_by_name.items()
                 if record["kind"] == "xenium_output" and record.get("sample") == sample),
                f"(per-sample bundle of {sample})")


def read_cells_table(output_directory_path: Path,
                     records_by_name: dict,
                     bundle: str,
                     cells_tables: dict):
    """The cells table (cell_id, x_centroid, y_centroid, output folder) of a downloaded Xenium bundle (None if it was
    not downloaded), cached in `cells_tables`."""
    import pandas as pd

    if bundle not in cells_tables:
        tables = []
        for relative_path in records_by_name.get(bundle, {}).get("extracted", []):
            path = output_directory_path / "xenium" / relative_path
            if path.name == "cells.csv.gz":
                table = pd.read_csv(path, usecols=["cell_id", "x_centroid", "y_centroid"])
            elif path.name == "cells.parquet" and not (path.parent / "cells.csv.gz").is_file():
                table = pd.read_parquet(path, columns=["cell_id", "x_centroid", "y_centroid"])
            else:
                continue
            table["cell_id"] = table["cell_id"].astype(str)
            table["output_folder"] = str(PurePosixPath(relative_path).parent)
            tables.append(table)
        cells_tables[bundle] = pd.concat(tables, ignore_index=True) if tables else None
    return cells_tables[bundle]


def summarize_annotations(annotations) -> dict:
    """Cells, regions and samples per region type, cells in several region types and annotated cells per annotation
    sample name."""
    region_types_per_cell = annotations.groupby("full_cell_id")["annotation_type"].nunique()
    per_region_type = annotations.groupby("annotation_type").agg(
        n_cells=("full_cell_id", "nunique"), n_regions=("annotation_type_instance", "nunique"),
        n_samples=("sample", "nunique")).sort_values("n_cells", ascending=False)
    return {"n_rows": len(annotations),
            "n_cells": int(region_types_per_cell.size),
            "n_cells_in_several_region_types": int((region_types_per_cell > 1).sum()),
            "region_types": {region_type: {key: int(value) for key, value in row.items()}
                             for region_type, row in per_region_type.iterrows()},
            "n_annotated_cells_per_annotation_sample": {
                sample: int(n) for sample, n in annotations.groupby("sample")["full_cell_id"].nunique().items()}}


def match_annotation_samples(output_directory_path: Path,
                             records_by_name: dict,
                             annotations,
                             cells_tables: dict) -> dict:
    """The GEO sample of each sample name of the annotation table. Evidence: the old sample name in the transcripts
    files that carry one, and the share of the annotated cells that lie within 1 um of their annotated centroid in the
    Xenium cells table of each GEO sample of the same donor (cell ids repeat between outputs, so the centroids
    decide)."""
    import numpy as np
    import pandas as pd

    old_sample_names = {}
    for record in records_by_name.values():
        if record["kind"] == "transcripts" and "sample" in record:
            head = pd.read_csv(output_directory_path / "geo" / record["name"], nrows=1)
            if "old_sample_name" in head.columns:
                old_sample_names[str(head["old_sample_name"].iloc[0])] = record["sample"]
    matches = {}
    annotated_cells = annotations.drop_duplicates("full_cell_id")
    for annotation_sample, sample_cells in annotated_cells.groupby("sample"):
        shares = {}
        for candidate in [sample for sample in SAMPLE_TMAS if donor_key(sample) == donor_key(annotation_sample)]:
            cells = read_cells_table(output_directory_path, records_by_name,
                                     bundle_of_sample(candidate, records_by_name), cells_tables)
            if cells is None or cells["cell_id"].duplicated().any():
                shares[candidate] = None
                continue
            joined = sample_cells[["cell_id", "x_centroid", "y_centroid"]].merge(
                cells, on="cell_id", how="left", suffixes=("", "_output"))
            distances = np.hypot(joined["x_centroid"] - joined["x_centroid_output"],
                                 joined["y_centroid"] - joined["y_centroid_output"])
            shares[candidate] = round(float((distances <= 1).mean()), 4)
        by_centroids = [sample for sample, share in shares.items()
                        if share is not None and share >= CENTROID_MATCH_SHARE]
        by_name = old_sample_names.get(annotation_sample)
        if by_name is not None:
            geo_sample = by_name
            evidence = "old_sample_name of the transcripts file" + (
                ", confirmed by the centroids" if by_centroids == [by_name] else
                ", centroids not checked" if shares.get(by_name) is None else ", CONTRADICTED by the centroids")
        elif len(by_centroids) == 1:
            geo_sample, evidence = by_centroids[0], "centroids"
        elif not by_centroids and annotation_sample in SAMPLE_TMAS and shares.get(annotation_sample) is None:
            geo_sample, evidence = annotation_sample, "same name (centroids not checked: bundle not downloaded)"
        else:
            geo_sample, evidence = None, "UNRESOLVED"
        matches[annotation_sample] = {"geo_sample": geo_sample, "evidence": evidence,
                                      "n_annotated_cells": len(sample_cells),
                                      "share_within_1um_per_candidate": shares}
    return matches


def check_samples(output_directory_path: Path,
                  records_by_name: dict,
                  annotations,
                  matches: dict,
                  series_metadata: dict,
                  tmas: list[int],
                  cells_tables: dict) -> dict:
    """Per GEO sample of the selected TMAs: GEO metadata, the Xenium bundle and output folders that hold its cells,
    its number of cells (cells table of its own output, or cells in its transcripts file for shared outputs), its
    annotation sample names, annotated cells and their share."""
    import pandas as pd

    transcripts_of_sample = {record["sample"]: record["name"] for record in records_by_name.values()
                             if record["kind"] == "transcripts" and "sample" in record}
    annotation_names_of = {}
    for annotation_sample, match in matches.items():
        annotation_names_of.setdefault(match["geo_sample"], []).append(annotation_sample)
    results = {}
    for sample in [sample for tma in tmas for sample in SAMPLES_PER_TMA[tma]]:
        try:
            bundle = bundle_of_sample(sample, records_by_name)
            shared = bundle in (SHARED_OUTPUT, TMA5_OUTPUT)
            result = {"tma": SAMPLE_TMAS[sample], "geo_metadata": series_metadata.get(sample), "xenium_bundle": bundle,
                      "shared_output": shared}
            cells = read_cells_table(output_directory_path, records_by_name, bundle, cells_tables)
            if cells is not None:
                result["output_folders"] = sorted(cells["output_folder"].unique())
                result["n_cells_in_output"] = len(cells)
            if shared and sample in transcripts_of_sample:
                # The cells of a sample in a shared output: the cell ids of its transcripts file
                cell_ids = set()
                for chunk in pd.read_csv(output_directory_path / "geo" / transcripts_of_sample[sample],
                                         usecols=["cell_id"], chunksize=5_000_000):
                    cell_ids.update(chunk["cell_id"].astype(str).unique())
                result["n_cells_with_transcripts"] = len([cell_id for cell_id in cell_ids
                                                          if not cell_id.endswith("UNASSIGNED")])
            names = sorted(annotation_names_of.get(sample, []))
            result["annotation_sample_names"] = names
            result["n_annotated_cells"] = sum(matches[name]["n_annotated_cells"] for name in names)
            n_cells = result.get("n_cells_with_transcripts") if shared else result.get("n_cells_in_output")
            if n_cells:
                result["annotated_share"] = round(result["n_annotated_cells"] / n_cells, 4)
            result["region_types"] = sorted(annotations.loc[annotations["sample"].isin(names),
                                                            "annotation_type"].unique())
        except Exception as e:  # noqa: BLE001 (informational)
            result = {"tma": SAMPLE_TMAS[sample], "error": repr(e)}
        results[sample] = result
    return results


def check_gene_names(output_directory_path: Path,
                     records: list[dict],
                     sample: str) -> dict:
    """Compare the per-gene totals of a sample's extracted cell-feature matrix with the transcripts of its transcripts
    file (qv >= 20, assigned to a cell): equal totals under the same names mean that the matrix carries the corrected
    gene names; totals that equal those of the corrected partner gene mean that it carries the names from before the
    correction."""
    import h5py
    import numpy as np
    import pandas as pd

    bundle = next((r for r in records if r["kind"] == "xenium_output" and r.get("sample") == sample), None)
    transcripts = next((r for r in records if r["kind"] == "transcripts" and r.get("sample") == sample), None)
    if bundle is None or transcripts is None:
        return {"sample": sample, "result": "skipped: its Xenium bundle or transcripts file was not downloaded"}
    matrix_path = next(output_directory_path / "xenium" / path for path in bundle["extracted"]
                       if path.endswith("cell_feature_matrix.h5"))
    with h5py.File(matrix_path, "r") as f:
        names = f["matrix/features/name"][:].astype(str)
        feature_types = f["matrix/features/feature_type"][:].astype(str)
        totals = np.bincount(f["matrix/indices"][:], weights=f["matrix/data"][:], minlength=len(names))
    matrix_totals = {name: int(total) for name, feature_type, total in zip(names, feature_types, totals)
                     if feature_type == "Gene Expression"}
    transcript_totals = pd.Series(dtype="int64")
    for chunk in pd.read_csv(output_directory_path / "geo" / transcripts["name"],
                             usecols=["cell_id", "feature_name", "qv"], chunksize=5_000_000):
        chunk = chunk[~chunk["cell_id"].astype(str).str.endswith("UNASSIGNED") & (chunk["qv"] >= 20)
                      & ~chunk["feature_name"].astype(str).str.match(NON_GENE_FEATURE_PATTERN)]
        transcript_totals = transcript_totals.add(chunk["feature_name"].astype(str).value_counts(), fill_value=0)

    def agrees(a, b):
        return abs(a - b) <= max(1, 0.01 * max(a, b))

    swapped = [gene for gene in GENE_NAME_CORRECTIONS if gene in matrix_totals]
    n_corrected = int(sum(agrees(matrix_totals[gene], transcript_totals.get(gene, 0)) for gene in swapped))
    n_old = int(sum(agrees(matrix_totals[gene], transcript_totals.get(GENE_NAME_CORRECTIONS[gene], 0))
                    for gene in swapped))
    other_genes = [gene for gene in matrix_totals if gene not in GENE_NAME_CORRECTIONS]
    n_other_equal = int(sum(matrix_totals[gene] == transcript_totals.get(gene, 0) for gene in other_genes))
    if swapped and n_corrected == len(swapped):
        result = "corrected gene names"
    elif swapped and n_old == len(swapped):
        result = "gene names from BEFORE the correction: build the counts from the transcripts files instead"
    else:
        result = "inconclusive"
    return {"sample": sample, "result": result, "n_genes_in_matrix": len(matrix_totals),
            "n_swapped_genes_checked": len(swapped), "n_swapped_genes_agreeing_with_corrected_names": n_corrected,
            "n_swapped_genes_agreeing_with_old_names": n_old, "n_other_genes": len(other_genes),
            "n_other_genes_with_equal_totals": n_other_equal}


def main(args):
    output_directory_path = Path(args.output_directory_path)
    tmas = sorted(set(args.tmas))
    if not set(tmas) <= set(SAMPLES_PER_TMA):
        raise ValueError(f"Unknown TMAs: {tmas}")

    # GEO's file table, pinned by MD5
    filelist_name, filelist_size, filelist_md5 = FILELIST
    filelist_path = output_directory_path / "geo" / filelist_name
    download_file(f"{SERIES_URL}/{filelist_name}", filelist_path, filelist_size)
    if file_md5(filelist_path) != filelist_md5:
        raise ValueError(f"{filelist_path} differs from the pinned version: GEO's files changed, so check them and "
                         f"update FILELIST (and SERIES_FILES) before downloading.")
    files = select_files(filelist_path, tmas, args.skip_xenium_bundles, args.include_he_images)
    # GEO's series matrix (sample metadata; small, updated by GEO from time to time, so not pinned)
    series_matrix_path = output_directory_path / "geo" / SERIES_MATRIX
    request = urllib.request.Request(f"{SERIES_URL.removesuffix('/suppl')}/matrix/{SERIES_MATRIX}",
                                     headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        series_matrix_path.write_bytes(response.read())
    print(f"Downloading {len(files)} files ({sum(file['size'] for file in files) / 1e9:.1f} GB) of TMAs {tmas} to "
          f"{output_directory_path} with {args.max_workers} parallel downloads.", flush=True)

    # Downloads (smallest first), checks and extractions; the other files go on if one fails
    claims, claims_lock = {}, threading.Lock()
    records, failures = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {executor.submit(process_file, file, output_directory_path, claims, claims_lock): file
                   for file in sorted(files, key=lambda file: file["size"])}
        for future in concurrent.futures.as_completed(futures):
            try:
                records.append(future.result())
            except Exception as e:  # noqa: BLE001 (reported below)
                failures.append({"name": futures[future]["name"], "error": repr(e)})
                print(f"FAILED: {futures[future]['name']}: {e!r}", flush=True)
    records.sort(key=lambda record: record["name"])

    manifest = {
        "download_date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "study": "Vannan et al. Spatial transcriptomics identifies molecular niche dysregulation associated with "
                 "distal lung remodeling in pulmonary fibrosis. Nat Genet (2025)",
        "geo_accession": f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={GEO_ACCESSION}",
        "filelist": {"name": filelist_name, "size": filelist_size, "md5": filelist_md5},
        "series_matrix": {"name": SERIES_MATRIX, "size": series_matrix_path.stat().st_size,
                          "md5": file_md5(series_matrix_path)},
        "options": {"tmas": tmas, "skip_xenium_bundles": args.skip_xenium_bundles,
                    "include_he_images": args.include_he_images},
        "files": records,
        "failed_files": failures,
    }

    # Annotation summary, sample matching and checks; informational, so they do not fail the download
    records_by_name = {record["name"]: record for record in records}
    cells_tables = {}
    try:
        import pandas as pd

        annotations = pd.read_csv(output_directory_path / "annotations" / ANNOTATION_TABLE)
        annotations["annotation_type"] = annotations["annotation_type"].replace(REGION_TYPE_SPELLINGS)
        annotations["cell_id"] = annotations["cell_id"].astype(str)
        manifest["annotations"] = summarize_annotations(annotations)
        matches = match_annotation_samples(output_directory_path, records_by_name, annotations, cells_tables)
        manifest["annotation_sample_names"] = matches
        gsm_of_sample = {sample: gsm for gsm, sample in read_filelist(filelist_path)[1].items()}
        mapping = pd.DataFrame([{"annotation_sample": name, "geo_sample": match["geo_sample"],
                                 "gsm": gsm_of_sample.get(match["geo_sample"]),
                                 "tma": SAMPLE_TMAS.get(match["geo_sample"]), "evidence": match["evidence"],
                                 "n_annotated_cells": match["n_annotated_cells"]}
                                for name, match in matches.items()])
        mapping.to_csv(output_directory_path / "annotations" / "annotation_sample_names.csv", index=False)
        unresolved = [name for name, match in matches.items() if match["geo_sample"] is None]
        print(f"Matched {len(matches) - len(unresolved)} of {len(matches)} annotation sample names to GEO samples"
              + (f"; unresolved: {unresolved}" if unresolved else "."), flush=True)
        series_metadata = read_series_matrix(series_matrix_path, read_filelist(filelist_path)[1])
        manifest["samples"] = check_samples(output_directory_path, records_by_name, annotations, matches,
                                            series_metadata, tmas, cells_tables)
    except Exception as e:  # noqa: BLE001
        manifest["samples"] = {"error": repr(e)}
        print(f"Annotation summary failed: {e!r}", flush=True)
    manifest["gene_name_checks"] = []
    for sample in args.gene_name_check_samples:
        try:
            check = check_gene_names(output_directory_path, records, sample)
        except Exception as e:  # noqa: BLE001
            check = {"sample": sample, "error": repr(e)}
        print(json.dumps(check, indent=4, default=to_json), flush=True)
        manifest["gene_name_checks"].append(check)

    manifest_path = output_directory_path / "download_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=4, default=to_json)
    print(f"Saved the download manifest to {manifest_path}.", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} files failed (see the manifest); rerun the script to resume them.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Processing command line arguments...')
    parser.add_argument('--output_directory_path',
                        type=str,
                        default="/lustre/scratch126/cellgen/lotfollahi/DATASETS/bronze/vannan_lung_fibrosis",
                        help='Bronze directory path to download the GSE250346 data to.')
    parser.add_argument('--tmas',
                        type=int,
                        nargs='+',
                        default=[1, 2, 3, 4, 5],
                        help='TMAs whose sample files to download (the annotations and Seurat object always are).')
    parser.add_argument('--skip_xenium_bundles',
                        action='store_true',
                        help='Do not download the Xenium output bundles (about 134 GB for all TMAs).')
    parser.add_argument('--include_he_images',
                        action='store_true',
                        help='Also download the registered per-sample and the whole-slide H&E images (17 GB).')
    parser.add_argument('--gene_name_check_samples',
                        type=str,
                        nargs='*',
                        default=["VUHD095"],
                        help='Samples whose cell-feature matrix is checked for the corrected gene names.')
    parser.add_argument('--max_workers',
                        type=int,
                        default=4,
                        help='Parallel downloads.')
    args = parser.parse_args()

    main(args)
