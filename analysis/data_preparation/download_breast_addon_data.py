"""
This script downloads the two 10x Xenium FFPE human breast cancer sections with the custom add-on panel (Xenium Human
Breast panel of 280 genes plus 100 custom genes; Xenium Onboard Analysis 1.0.2 release of 2023), an invasive ductal
(IDC) and an invasive lobular carcinoma (ILC) section, to the bronze tier, with the region annotations that Bhuva et
al., "Library size confounds biology in spatial transcriptomics data", Genome Biol 25, 99 (2024), drew on the matched
H&E images: DCIS, invasive tumour, normal ducts, immune cells, cysts, blood vessels, adipose tissue and stroma (the ILC
section has no DCIS and no cysts).

- Per-cell labels: `idc.csv` and `ilc.csv` (columns `cell`, the integer cell id of the 1.0.2 outputs, and `domain`)
  from Zenodo record 15411357 (CC BY 4.0), the SpaceHack copy of the labels in the SubcellularSpatialData package:
  572,319 IDC and 365,298 ILC cells, one region each.
- Region polygons: `IDC.geojson` and `ILC.geojson` from Zenodo record 10516814 (Bhuva et al., CC BY 4.0).
- Expression: from each 10x output bundle (`*_outs.zip`; 25.9 and 17.1 GB), only the files that TERRA's harmonization
  reads (cells table, cell-feature matrix, gene panel, experiment and metrics files) are fetched, with HTTP range
  requests, to `xenium/<bundle>_outs/` (the layout of the corpus bronze folders); zipfile checks their CRC-32. With
  `--full_bundles`, the whole zips are downloaded (resumable) to `10x/`, kept, and the files are extracted from them.

The two sections are in the TERRA pretraining corpus (dataset 25, xhb25-2b_1p; dataset 27 is the 1.3.0 re-release of
the IDC section), so they suit ablations trained from scratch, not zero-shot evaluation.

The Zenodo files are checked by MD5 and the zip sizes against pinned values; interrupted downloads are resumed.
`download_manifest.json` records the sources and checks, and per section: the cells of the cells table, the genes of
the cell-feature matrix, the labelled share, label ids that are not in the cells table (expected: none), the label
distribution, the spatial coherence of the labels (the share of each labelled cell's 10 nearest labelled neighbours
with the same label, next to the share expected for labels placed at random; a value near the random one would mean
that the label ids belong to another release), and the coordinate ranges of the cells and of the polygons, with the
polygon classes.

Usage:
```bash
python download_breast_addon_data.py --output_directory_path /lustre/scratch126/cellgen/lotfollahi/DATASETS/bronze/xenium_breast_addon
```
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import http.client
import io
import json
import shutil
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath


CHUNK_SIZE = 8 * 1024 * 1024
USER_AGENT = "terra-reproducibility"

ZENODO_FILES = {
    # file name: (Zenodo record, size in bytes, MD5)
    "idc.csv": (15411357, 11061482, "219392e7c41587efaeb315d172fba7b0"),
    "ilc.csv": (15411357, 7434051, "d1b150c706539f0f20d9df5496a08984"),
    "IDC.geojson": (10516814, 2032233, "01dc5d6edc4993a4ee3ea629f62b9d5a"),
    "ILC.geojson": (10516814, 805933, "5b0a37579eff27725c04b58fa3077dbb"),
}
ZENODO_URL = "https://zenodo.org/api/records/{record_id}/files/{file_name}/content"
# The S3 copy answers range requests reliably (10x's CloudFront mirror, cf.10xgenomics.com, can stall on them)
TENX_URL = "https://s3-us-west-2.amazonaws.com/10x.files/samples/xenium/1.0.2/{bundle}/{bundle}_outs.zip"
SECTIONS = {
    "IDC": {"bundle": "Xenium_V1_FFPE_Human_Breast_IDC_With_Addon", "zip_size": 25902625910, "labels": "idc.csv",
            "polygons": "IDC.geojson"},
    "ILC": {"bundle": "Xenium_V1_FFPE_Human_Breast_ILC_With_Addon", "zip_size": 17109364784, "labels": "ilc.csv",
            "polygons": "ILC.geojson"},
}
# Files of a Xenium output that the harmonization reads
XENIUM_MEMBERS = {"cells.csv.gz", "cells.parquet", "cell_feature_matrix.h5", "gene_panel.json", "experiment.xenium",
                  "metrics_summary.csv"}
N_NEIGHBORS = 10


class HTTPRangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file that fetches the bytes it needs with HTTP range requests (at least
    `read_ahead` bytes per request), so that `zipfile` can read single members of a remote zip."""

    def __init__(self,
                 url: str,
                 size: int,
                 read_ahead: int = 4 * 1024 * 1024,
                 n_attempts: int = 5):
        super().__init__()
        self.url, self.size, self.read_ahead, self.n_attempts = url, size, read_ahead, n_attempts
        self.position, self.buffer_start, self.buffer = 0, 0, b""

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = max(0, base + offset)
        return self.position

    def fetch(self, start: int, end: int) -> bytes:
        """Bytes start to end - 1, retried on errors and on responses that do not start at `start`."""
        for attempt in range(1, self.n_attempts + 1):
            try:
                request = urllib.request.Request(self.url, headers={"User-Agent": USER_AGENT,
                                                                    "Range": f"bytes={start}-{end - 1}"})
                with urllib.request.urlopen(request, timeout=120) as response:
                    content_range = response.headers.get("Content-Range", "")
                    if response.status != 206 or not content_range.startswith(f"bytes {start}-"):
                        raise OSError(f"Unexpected answer to a range request: {response.status} {content_range!r}")
                    data = response.read()
                if len(data) != end - start:
                    raise OSError(f"Range request returned {len(data)} of {end - start} bytes.")
                return data
            except (OSError, http.client.HTTPException) as e:
                print(f"Range request {start}-{end - 1} failed (attempt {attempt}/{self.n_attempts}): {e!r}",
                      flush=True)
                if attempt < self.n_attempts:
                    time.sleep(30)
        raise RuntimeError(f"Failed to read bytes {start}-{end - 1} of {self.url}.")

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.position
        n = min(n, self.size - self.position)
        if n <= 0:
            return b""
        offset = self.position - self.buffer_start
        if not (0 <= offset and offset + n <= len(self.buffer)):
            self.buffer_start = self.position
            self.buffer = self.fetch(self.position, min(self.size, self.position + max(n, self.read_ahead)))
            offset = 0
        data = self.buffer[offset:offset + n]
        self.position += len(data)
        return data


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
                  md5: str | None = None,
                  n_attempts: int = 5):
    """Download a file and check its size (and MD5). Data is written to a `.part` file first so that interrupted
    downloads are resumed with an HTTP range request instead of restarted."""
    if file_path.exists() and file_path.stat().st_size == size and (md5 is None or file_md5(file_path) == md5):
        print(f"{file_path} already exists and is valid. Skipping download...", flush=True)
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
                print(f"Downloading {url} ({size / 1e9:.2f} GB, starting at byte {offset})...", flush=True)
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
            if n_bytes < size:
                raise OSError(f"Download interrupted after {n_bytes} of {size} bytes.")
            if n_bytes > size or (md5 is not None and file_md5(part_path) != md5):
                part_path.unlink()
                raise OSError(f"Size or MD5 mismatch for {file_path.name}.")
            part_path.rename(file_path)
            print(f"Downloaded and verified {file_path}.", flush=True)
            return
        except (OSError, http.client.HTTPException) as e:
            print(f"Attempt {attempt}/{n_attempts} failed: {e!r}", flush=True)
            if attempt < n_attempts:
                time.sleep(60)
    raise RuntimeError(f"Failed to download {url} after {n_attempts} attempts.")


def extract_zip_members(zip_source,
                        output_directory_path: Path,
                        basenames: set,
                        n_attempts: int = 3) -> list[str]:
    """Extract the members of a zip (a local path or an HTTPRangeFile) whose file name is in `basenames`, keeping
    their paths inside the zip. zipfile checks each member's CRC-32 while it is read; a member that fails is read
    again. Returns the extracted paths, relative to the output directory."""
    extracted = []
    with zipfile.ZipFile(zip_source) as zip_file:
        for info in zip_file.infolist():
            parts = PurePosixPath(info.filename).parts
            if info.is_dir() or not parts or parts[-1] not in basenames:
                continue
            if ".." in parts or info.filename.startswith("/"):
                raise ValueError(f"Zip member {info.filename} points outside the output folder.")
            relative_path = str(PurePosixPath(*parts))
            target_path = output_directory_path / relative_path
            if target_path.is_file() and target_path.stat().st_size == info.file_size:
                print(f"{target_path} already extracted. Skipping...", flush=True)
                extracted.append(relative_path)
                continue
            target_path.parent.mkdir(parents=True, exist_ok=True)
            part_path = target_path.with_name(f"{target_path.name}.part")
            for attempt in range(1, n_attempts + 1):
                try:
                    print(f"Extracting {info.filename} ({info.file_size / 1e6:.1f} MB)...", flush=True)
                    with zip_file.open(info) as source, open(part_path, "wb") as target:
                        shutil.copyfileobj(source, target, CHUNK_SIZE)
                    break
                except (OSError, zipfile.BadZipFile, RuntimeError) as e:
                    print(f"Extracting {info.filename} failed (attempt {attempt}/{n_attempts}): {e!r}", flush=True)
                    if attempt == n_attempts:
                        raise
                    if isinstance(zip_source, HTTPRangeFile):
                        zip_source.buffer = b""  # fetch the bytes again
            part_path.rename(target_path)
            extracted.append(relative_path)
    return extracted


def polygon_summary(geojson_path: Path) -> dict:
    """Number of features, their classes and the coordinate range of a (QuPath) GeoJSON file."""
    def coordinates(geometry):
        stack = [geometry.get("coordinates", [])] if geometry else []
        while stack:
            item = stack.pop()
            if item and isinstance(item[0], (int, float)):
                yield item[0], item[1]
            else:
                stack.extend(item)

    content = json.loads(geojson_path.read_text())
    if isinstance(content, list):  # QuPath can export a plain list of features
        features = content
    else:
        features = content["features"] if content.get("type") == "FeatureCollection" else [content]
    classes, xs, ys = {}, [], []
    for feature in features:
        properties = feature.get("properties") or {}
        classification = properties.get("classification")
        name = (classification.get("name") if isinstance(classification, dict) else classification) \
            or properties.get("name") or "unnamed"
        classes[name] = classes.get(name, 0) + 1
        for x, y in coordinates(feature.get("geometry")):
            xs.append(x)
            ys.append(y)
    return {"n_features": len(features), "classes": classes,
            "x_range": [min(xs), max(xs)] if xs else None, "y_range": [min(ys), max(ys)] if ys else None}


def check_section(section: str,
                  output_directory_path: Path,
                  extracted: list[str]) -> dict:
    """Labelled share, unmatched label ids, label distribution, spatial coherence of the labels and coordinate ranges
    of one section."""
    import h5py
    import numpy as np
    import pandas as pd
    from scipy.spatial import cKDTree

    xenium_path = output_directory_path / "xenium"
    cells_path = next(xenium_path / path for path in extracted if path.endswith("cells.csv.gz"))
    matrix_path = next(xenium_path / path for path in extracted if path.endswith("cell_feature_matrix.h5"))
    cells = pd.read_csv(cells_path, usecols=["cell_id", "x_centroid", "y_centroid"])
    with h5py.File(matrix_path, "r") as f:
        feature_types = f["matrix/features/feature_type"][:].astype(str)
        n_matrix_cells = int(f["matrix/shape"][1])
    labels = pd.read_csv(output_directory_path / "annotations" / SECTIONS[section]["labels"])
    labels = labels.rename(columns={"cell": "cell_id", "domain": "label"})
    if pd.api.types.is_numeric_dtype(cells["cell_id"]) != pd.api.types.is_numeric_dtype(labels["cell_id"]):
        cells["cell_id"], labels["cell_id"] = cells["cell_id"].astype(str), labels["cell_id"].astype(str)
    joined = labels.merge(cells, on="cell_id", how="left")
    matched = joined.dropna(subset=["x_centroid"])
    summary = {"n_cells": len(cells), "n_cells_in_matrix": n_matrix_cells,
               "n_genes": int((feature_types == "Gene Expression").sum()),
               "n_labels": len(labels), "n_label_ids_not_in_cells_table": int(len(joined) - len(matched)),
               "n_cells_with_several_labels": int(labels["cell_id"].duplicated().sum()),
               "labelled_share": round(matched["cell_id"].nunique() / len(cells), 4),
               "label_counts": {label: int(n) for label, n in labels["label"].value_counts().items()},
               "cell_x_range": [float(cells["x_centroid"].min()), float(cells["x_centroid"].max())],
               "cell_y_range": [float(cells["y_centroid"].min()), float(cells["y_centroid"].max())]}
    if len(matched) > N_NEIGHBORS:
        coordinates = matched[["x_centroid", "y_centroid"]].to_numpy()
        label_codes = pd.factorize(matched["label"])[0]
        _, neighbors = cKDTree(coordinates).query(coordinates, k=N_NEIGHBORS + 1)
        same = label_codes[neighbors[:, 1:]] == label_codes[:, None]
        shares = np.bincount(label_codes) / len(label_codes)
        summary["neighbor_label_agreement"] = round(float(same.mean()), 4)
        summary["neighbor_label_agreement_if_random"] = round(float((shares ** 2).sum()), 4)
    summary["polygons"] = polygon_summary(output_directory_path / "annotations" / SECTIONS[section]["polygons"])
    return summary


def main(args):
    output_directory_path = Path(args.output_directory_path)
    output_directory_path.mkdir(parents=True, exist_ok=True)

    # Labels and polygons from Zenodo
    downloaded_files = []
    for file_name, (record_id, size, md5) in ZENODO_FILES.items():
        url = ZENODO_URL.format(record_id=record_id, file_name=urllib.parse.quote(file_name))
        download_file(url, output_directory_path / "annotations" / file_name, size, md5)
        downloaded_files.append({"path": f"annotations/{file_name}", "url": url, "size": size, "md5": md5,
                                 "zenodo_record": f"https://zenodo.org/records/{record_id}"})

    # The harmonization files of the 10x outputs: fetched from the remote zips, or extracted from downloaded zips
    sections = {}
    for section, info in SECTIONS.items():
        url = TENX_URL.format(bundle=info["bundle"])
        bundle_directory_path = output_directory_path / "xenium" / f"{info['bundle']}_outs"
        if args.full_bundles:
            zip_path = output_directory_path / "10x" / f"{info['bundle']}_outs.zip"
            download_file(url, zip_path, info["zip_size"])
            downloaded_files.append({"path": str(zip_path.relative_to(output_directory_path)), "url": url,
                                     "size": info["zip_size"]})
            zip_source = zip_path
        else:
            zip_source = HTTPRangeFile(url, info["zip_size"])
        extracted = extract_zip_members(zip_source, bundle_directory_path, XENIUM_MEMBERS)
        extracted = [str(PurePosixPath(bundle_directory_path.name) / path) for path in extracted]
        sections[section] = {"bundle": info["bundle"], "zip_url": url, "zip_size": info["zip_size"],
                             "extracted": extracted}

    # Checks; informational, so they do not fail the download
    for section, entry in sections.items():
        print(f"Checking {section}...", flush=True)
        try:
            entry["checks"] = check_section(section, output_directory_path, entry["extracted"])
        except Exception as e:  # noqa: BLE001
            entry["checks"] = {"error": repr(e)}
        print(json.dumps(entry["checks"], indent=4, default=to_json), flush=True)

    manifest = {
        "download_date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "study": "Bhuva et al. Library size confounds biology in spatial transcriptomics data. Genome Biol 25, 99 "
                 "(2024). doi:10.1186/s13059-024-03241-7",
        "expression": "10x Genomics, FFPE Human Breast with Custom Add-on Panel (Xenium Onboard Analysis 1.0.2): "
                      "https://www.10xgenomics.com/datasets/ffpe-human-breast-with-custom-add-on-panel-1-standard",
        "options": {"full_bundles": args.full_bundles},
        "downloaded_files": downloaded_files,
        "sections": sections,
    }
    manifest_path = output_directory_path / "download_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=4, default=to_json)
    print(f"Saved download manifest to {manifest_path}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Processing command line arguments...')
    parser.add_argument('--output_directory_path',
                        type=str,
                        default="/lustre/scratch126/cellgen/lotfollahi/DATASETS/bronze/xenium_breast_addon",
                        help='Bronze directory path to download the breast add-on data to.')
    parser.add_argument('--full_bundles',
                        action='store_true',
                        help='Download the whole 10x zips (43 GB; kept) instead of fetching the needed files only.')
    args = parser.parse_args()

    main(args)
