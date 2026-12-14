"""
Offline tests of download_cervilla_platform_data.py and cervilla_readers.py. Synthetic zips in the layout of the Zenodo
zips of Cervilla et al. (Xenium bundles: cell_feature_matrix.h5, cells.parquet, gene_panel.json, analysis_summary.html
next to transcripts, boundaries and images; CosMx slides: the AtoMx flat files next to the transcript and polygon
files and a stray hidden partial file) are served by a local HTTP server with range support and fault injection
(cut transfers, HTTP 403/429), so nothing is downloaded from the internet:
1. download: MD5 refusal, resume from a cut transfer and from a .part file, a 403 or 429 stops the run at once (no
   retry, the plain User-Agent), at most 2 parallel streams, selective extraction (hidden, transcript, polygon and
   image members skipped), markers (a rerun downloads and extracts nothing; a changed file is extracted again; damaged
   markers and manifest are written again, atomically), --delete_zips_after_extraction, --files, --skip_noseg_xenium;
2. --inspect on the synthetic bundles: bytes cell ids decoded, non-gene features dropped, cell_ID 0 rows dropped, the
   px -> mm slope and intercept (problems: another pixel size; global px only), the FOV -> tumour table and its
   problems (a FOV across a tumour boundary; bladder FOVs by elimination) and FOVs to review (partly in the area of an
   overlapping rule), duplicates, fov_edge, gene checks, the shared-area QC (the CosMx shift relative to the tumour's
   rule minimum, the authors' reference: FOV 12, a Breast FOV partly in the Lung area, moves the Lung minimum 2 mm
   below the Lung FOVs) and the corpus CosMx silver ranges;
3. the 13 reader checks of the reference readers (fake bundles), the rule minima and the refusal of a missing shift
   reference, and the CosMx column lookup (the integer cell_ID next to a string cell_id in the metadata column orders
   of real AtoMx exports; identifier columns of the exprMat; case-only matches).
The writers of the synthetic bundles (write_xenium_bundle, write_cosmx_slide, cosmx_layout, aligned_xenium_xy) and
rule_min_mm (the authors' reference of the CosMx shift) are also used by
analysis/ablation/ablation_pipeline/test_prepare_cervilla_data.py.

Needs numpy, pandas, scipy, h5py, pyarrow, anndata (the terra venv has them).

Usage:
```bash
python test_cervilla_platform_data.py                      # scratch files in a new temporary folder
python test_cervilla_platform_data.py <scratch folder>
```
"""

from __future__ import annotations

import contextlib
import functools
import gzip
import hashlib
import importlib.util
import io
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.parse
import zipfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
N_PASS = 0
COSMX_UM_PER_PX = 0.12028
FOV_PX = 4256


def check(condition, message):
    global N_PASS
    if not condition:
        raise AssertionError(message)
    N_PASS += 1
    print(f"PASS {message}", flush=True)


def load(name, folder=HERE):
    spec = importlib.util.spec_from_file_location(name, Path(folder) / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- HTTP server with range requests and fault injection
class Handler(SimpleHTTPRequestHandler):
    requests = []     # dicts: path, status, n_bytes, range, user_agent
    cut_once = {}     # path -> number of bytes after which the next full (200) response is cut
    refuse = {}       # path -> (HTTP code, only range requests): the next matching request is refused
    active = [0, 0]   # downloads in progress, most at once
    lock = threading.Lock()

    def log_message(self, *args):
        pass

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        local_path = self.translate_path(self.path)
        entry = {"path": path, "range": self.headers.get("Range"), "user_agent": self.headers.get("User-Agent")}
        refusal = Handler.refuse.get(path)
        if refusal is not None and (not refusal[1] or "Range" in self.headers):
            del Handler.refuse[path]
            Handler.requests.append({**entry, "status": refusal[0], "n_bytes": 0})
            self.send_error(refusal[0])
            return
        if not os.path.isfile(local_path):
            Handler.requests.append({**entry, "status": 404, "n_bytes": 0})
            self.send_error(404)
            return
        size = os.path.getsize(local_path)
        start, end, status = 0, size - 1, 200
        if "Range" in self.headers:
            first, last = self.headers["Range"].split("=", 1)[1].split("-")
            start, end, status = int(first), min(int(last), size - 1) if last else size - 1, 206
        cut = Handler.cut_once.pop(path, None) if status == 200 else None
        with Handler.lock:
            Handler.active[0] += 1
            Handler.active[1] = max(Handler.active[1], Handler.active[0])
        try:
            self.send_response(status)
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            n_sent = 0
            with open(local_path, "rb") as f:
                f.seek(start)
                remaining = end - start + 1 if cut is None else min(cut, end - start + 1)
                while remaining > 0:
                    chunk = f.read(min(1 << 14, remaining))
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
                    n_sent += len(chunk)
                    time.sleep(0.001)  # slow enough that parallel downloads overlap
        finally:
            with Handler.lock:
                Handler.active[0] -= 1
        Handler.requests.append({**entry, "status": status, "n_bytes": n_sent})
        if cut is not None:
            self.close_connection = True


def start_server(directory):
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(directory)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


# ---------------------------------------------------------------- synthetic bundles (also used by the prep test)
XENIUM_CONTROLS = [("NegControlProbe_00042", "Negative Control Probe"), ("BLANK_0006", "Blank Codeword"),
                   ("DeprecatedCodeword_0001", "Deprecated Codeword"), ("UnassignedCodeword_0001", "Unassigned Codeword"),
                   ("GenomicControl_0001", "Genomic Control")]


def write_xenium_bundle(folder: Path, genes: list, counts: np.ndarray, xy_um: np.ndarray, design_id: str, rng,
                        segmentation: str = "Boundary Stain"):
    """A Xenium bundle: cell_feature_matrix.h5 (CSC features x cells, gene and control features, bytes barcodes),
    cells.parquet (binary cell ids in shuffled order, centroids in um, QC columns), gene_panel.json and
    analysis_summary.html. Returns the barcodes (row order of `counts`)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    folder.mkdir(parents=True, exist_ok=True)
    n = counts.shape[0]
    features = list(genes) + [name for name, _ in XENIUM_CONTROLS]
    types_ = ["Gene Expression"] * len(genes) + [kind for _, kind in XENIUM_CONTROLS]
    full = np.hstack([counts, rng.integers(0, 2, (n, len(XENIUM_CONTROLS)))]).astype(np.int64)
    matrix = sp.csc_matrix(full.T)
    barcodes = [f"cell{i:06d}-1" for i in range(n)]
    with h5py.File(folder / "cell_feature_matrix.h5", "w") as f:
        group = f.create_group("matrix")
        group["barcodes"] = np.array(barcodes, dtype="S")
        group["data"] = matrix.data.astype(np.uint32)
        group["indices"] = matrix.indices.astype(np.int64)
        group["indptr"] = matrix.indptr.astype(np.int64)
        group["shape"] = np.array([len(features), n], dtype=np.int32)
        feature_group = group.create_group("features")
        feature_group["name"] = np.array(features, dtype="S")
        feature_group["id"] = np.array([f"ENSG8{i:010d}" for i in range(len(features))], dtype="S")
        feature_group["feature_type"] = np.array(types_, dtype="S")
        feature_group["genome"] = np.array(["Unknown"] * len(features), dtype="S")
    order = rng.permutation(n)
    totals = counts.sum(axis=1)
    table = pa.table({"cell_id": pa.array([barcodes[i].encode() for i in order], type=pa.binary()),
                      "x_centroid": xy_um[order, 0].astype(np.float64), "y_centroid": xy_um[order, 1].astype(np.float64),
                      "transcript_counts": totals[order].astype(np.int64),
                      "control_probe_counts": np.zeros(n, dtype=np.int64)[order],
                      "total_counts": totals[order].astype(np.int64), "cell_area": rng.uniform(20, 80, n)[order],
                      "nucleus_area": rng.uniform(5, 20, n)[order],
                      "segmentation_method": pa.array([segmentation.encode()] * n, type=pa.binary())})
    pq.write_table(table, folder / "cells.parquet")
    (folder / "gene_panel.json").write_text(json.dumps(
        {"metadata": {"file_version": "1.0"}, "payload": {"panel": {
            "identity": {"design_id": design_id, "name": f"synthetic {design_id}"}, "num_gene_targets": len(genes)}}}))
    (folder / "analysis_summary.html").write_text("<html><body>synthetic analysis summary</body></html>")
    return barcodes


def cosmx_layout(fov_origins_mm: dict, n_per_fov: int, rng) -> pd.DataFrame:
    """CosMx cells of FOVs at the given slide origins (mm): fov, cell_ID (1..n per FOV), local and global centroids
    in px (0.12028 um per px) and slide mm."""
    frames = []
    for fov, (ox, oy) in fov_origins_mm.items():
        local = rng.uniform(0, FOV_PX, (n_per_fov, 2))
        frames.append(pd.DataFrame({"fov": fov, "cell_ID": np.arange(1, n_per_fov + 1),
                                    "CenterX_local_px": local[:, 0], "CenterY_local_px": local[:, 1],
                                    "CenterX_global_px": ox * 1000 / COSMX_UM_PER_PX + local[:, 0],
                                    "CenterY_global_px": oy * 1000 / COSMX_UM_PER_PX + local[:, 1]}))
    cells = pd.concat(frames, ignore_index=True)
    cells["x_slide_mm"] = cells["CenterX_global_px"] * COSMX_UM_PER_PX / 1000
    cells["y_slide_mm"] = cells["CenterY_global_px"] * COSMX_UM_PER_PX / 1000
    return cells


def write_cosmx_slide(folder: Path, slide: str, cells: pd.DataFrame, genes: list, counts: np.ndarray, rng,
                      slide_mm: bool = True):
    """The AtoMx flat files of a slide: exprMat (fov, cell_ID, a `cell` column, genes, negative probes, a system
    control, plus one cell_ID 0 row per FOV), metadata (centroids; x/y_slide_mm if `slide_mm`) and fov_positions."""
    folder.mkdir(parents=True, exist_ok=True)
    expression = pd.DataFrame(counts, columns=genes)
    expression.insert(0, "cell", [f"c_1_{f}_{c}" for f, c in zip(cells["fov"], cells["cell_ID"])])
    expression.insert(0, "cell_ID", cells["cell_ID"].to_numpy())
    expression.insert(0, "fov", cells["fov"].to_numpy())
    expression["NegPrb1"] = rng.integers(0, 2, len(cells))
    expression["NegPrb2"] = 0
    expression["SystemControl1"] = rng.integers(0, 2, len(cells))
    zero_rows = pd.DataFrame([{"fov": fov, "cell_ID": 0, "cell": f"c_1_{fov}_0", **{g: 50 for g in genes},
                               "NegPrb1": 3, "NegPrb2": 1, "SystemControl1": 2} for fov in sorted(cells["fov"].unique())])
    expression = pd.concat([zero_rows, expression], ignore_index=True)
    with gzip.open(folder / f"{slide}_exprMat_file.csv.gz", "wt") as f:
        expression.to_csv(f, index=False)
    metadata = cells[["fov", "cell_ID", "CenterX_local_px", "CenterY_local_px", "CenterX_global_px",
                      "CenterY_global_px"] + (["x_slide_mm", "y_slide_mm"] if slide_mm else [])].copy()
    metadata.insert(2, "Area", rng.integers(800, 4000, len(cells)))
    metadata.insert(3, "AspectRatio", rng.uniform(0.5, 2, len(cells)))
    with gzip.open(folder / f"{slide}_metadata_file.csv.gz", "wt") as f:
        metadata.to_csv(f, index=False)
    positions = cells.groupby("fov")[["CenterX_global_px", "CenterY_global_px"]].min().reset_index()
    positions.columns = ["fov", "x_global_px", "y_global_px"]
    with gzip.open(folder / f"{slide}_fov_positions_file.csv.gz", "wt") as f:
        positions.to_csv(f, index=False)


# The tumour rules of the authors' filter_cosmx (alignment_cosmx_xenium.R; the tests' own copy, not the reader's): the
# CosMx shift of the shared area is relative to the minimum over all cells of the slide that satisfy them
AUTHORS_TUMOUR_RULES = {"Breast": lambda x, y: y < 6.5, "Lung": lambda x, y: (y > 6) & (x > 7.5),
                        "Colorectal": lambda x, y: (y > 10) & (x > 8)}


def rule_min_mm(cells: pd.DataFrame, tumour: str) -> np.ndarray:
    """The authors' reference of the CosMx shift: the minimum x/y_slide_mm over all cells of the slide (every FOV, with
    its cross-FOV duplicates) that satisfy the tumour's rule."""
    x, y = cells["x_slide_mm"].to_numpy(dtype=np.float64), cells["y_slide_mm"].to_numpy(dtype=np.float64)
    inside = AUTHORS_TUMOUR_RULES[tumour](x, y)
    return np.array([x[inside].min(), y[inside].min()])


def aligned_xenium_xy(cosmx_slide_mm: np.ndarray, cosmx_fov: np.ndarray, tumour: str, rng, *, reference_min_mm,
                      density: float = 1.2, n_outside: int = 150,
                      offset: float = 3000.0) -> tuple[np.ndarray, np.ndarray]:
    """Xenium centroids (um) of a serial section aligned with CosMx cells by the authors' transform (the CosMx shift
    relative to `reference_min_mm`, the tumour's rule minimum: rule_min_mm): `density` x the CosMx cells of each FOV
    inside its box (of the FOV's cells in `cosmx_slide_mm`), `n_outside` cells outside every box and two anchors that
    put the frame's minimum at 0, mapped back through the rotation. Returns the centroids and the FOV whose box each was
    drawn in (-1 outside every box)."""
    alignment = {"Breast": (-165, 2150, 725), "Colorectal": (73, 400, 3050), "Lung": (18, 720, 975)}
    angle, shift_x, shift_y = alignment[tumour]
    cos_um = (cosmx_slide_mm - np.asarray(reference_min_mm, dtype=np.float64)) * 1000 + np.array([shift_x, shift_y])
    frame, drawn_in = [], []
    for fov in np.unique(cosmx_fov):
        box = cos_um[cosmx_fov == fov]
        n = int(round(density * len(box)))
        frame.append(rng.uniform(box.min(axis=0), box.max(axis=0), (n, 2)))
        drawn_in.append(np.full(n, fov))
    top = cos_um.max(axis=0)
    frame.append(top + rng.uniform(100, 1500, (n_outside, 2)))
    frame.append(np.array([[0.0, top[1] + 2000], [top[0] + 2000, 0.0]]))
    drawn_in += [np.full(n_outside, -1), np.full(2, -1)]
    frame = np.vstack(frame)
    assert frame.min() >= 0, f"{tumour}: a CosMx box lies below the frame's origin (the anchors must be its minimum)"
    theta = -angle * np.pi / 180
    rotate_back = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    return frame @ rotate_back.T + offset, np.concatenate(drawn_in)


def xenium_zip(zip_path: Path, stem: str, bundle_folder: Path, rng, xoa3: bool = False):
    """A Xenium zip: top folder <stem>/ with the bundle files, transcripts, boundaries and morphology images, and a
    macOS resource fork."""
    with zipfile.ZipFile(zip_path, "w") as zf:
        for name in ["analysis_summary.html", "cell_feature_matrix.h5", "cells.parquet", "gene_panel.json"]:
            zf.write(bundle_folder / name, f"{stem}/{name}", compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr(f"{stem}/transcripts.parquet", rng.bytes(30_000), compress_type=zipfile.ZIP_STORED)
        zf.writestr(f"{stem}/cell_boundaries.parquet", rng.bytes(5_000), compress_type=zipfile.ZIP_STORED)
        zf.writestr(f"{stem}/nucleus_boundaries.parquet", rng.bytes(5_000), compress_type=zipfile.ZIP_STORED)
        image = f"{stem}/morphology_focus/morphology_focus_0000.ome.tif" if xoa3 else f"{stem}/morphology_focus.ome.tif"
        zf.writestr(image, rng.bytes(150_000), compress_type=zipfile.ZIP_STORED)
        zf.writestr(f"__MACOSX/{stem}/._cells.parquet", b"x", compress_type=zipfile.ZIP_STORED)


def cosmx_zip(zip_path: Path, stem: str, slide_folder: Path, slide: str, rng):
    """A CosMx zip: top folder <stem>/ with the three flat files, the transcript and polygon files and the stray hidden
    partial polygon file."""
    with zipfile.ZipFile(zip_path, "w") as zf:
        for kind in ["exprMat_file", "metadata_file", "fov_positions_file"]:
            zf.write(slide_folder / f"{slide}_{kind}.csv.gz", f"{stem}/{slide}_{kind}.csv.gz",
                     compress_type=zipfile.ZIP_STORED)
        zf.writestr(f"{stem}/{slide}_tx_file.csv.gz", rng.bytes(120_000), compress_type=zipfile.ZIP_STORED)
        zf.writestr(f"{stem}/{slide}-polygons.csv.gz", rng.bytes(20_000), compress_type=zipfile.ZIP_STORED)
        zf.writestr(f"{stem}/.{slide}-polygons.csv.gz.SgLsy7", rng.bytes(8_000), compress_type=zipfile.ZIP_STORED)


# ---------------------------------------------------------------- the synthetic Zenodo records
XENIUM_GENES = ["EPCAM", "PDGFRA", "CD3E", "KIT", "MS4A1", "CD68", "PECAM1", "MZB1"] + [f"GENE{i:02d}" for i in range(1, 8)]
COSMX_GENES = ["EPCAM", "PDGFRA", "CD3E", "KIT", "FCGR3A/B"] + [f"GENE{i:02d}" for i in range(1, 11)]
# CosMx slide S1: Breast FOVs (y < 6.5 mm), Lung FOVs (y > 6, x > 7.5), bladder FOVs (no rule: by elimination), a
# FOV across the Breast boundary y = 6.5 mm (a problem) and a Breast FOV partly in the Lung area, where the two rules
# overlap (6 < y < 6.5, x > 7.5: assigned, a FOV to review)
S1_FOVS = {1: (1.0, 1.0), 2: (1.5, 1.0), 3: (1.0, 1.5), 4: (1.5, 1.5),
           5: (9.0, 8.0), 6: (9.5, 8.0), 7: (9.0, 8.5), 8: (9.5, 8.5),
           9: (2.0, 8.0), 10: (2.5, 8.0),
           11: (4.0, 6.3), 12: (9.0, 5.8)}


def poisson_counts(n: int, n_genes: int, rng, rate: float = 2.0) -> np.ndarray:
    counts = rng.poisson(rate, (n, n_genes)).astype(np.int64)
    counts[counts.sum(axis=1) == 0, 0] = 1
    return counts


def build_records(serve: Path, work: Path, rng) -> dict:
    """The synthetic zips under serve/records/<record>/files/ and the CosMx cells (for the checks)."""
    for path in (serve, work):
        shutil.rmtree(path, ignore_errors=True)
        path.mkdir(parents=True)
    cells = cosmx_layout(S1_FOVS, 50, rng)
    # fov 2 holds a copy of cell 1 of fov 1 (same position, fewer counts): a cross-FOV duplicate
    duplicate = cells.iloc[[0]].copy()
    duplicate["fov"], duplicate["cell_ID"] = 2, int(cells["cell_ID"].max()) + 1
    cells = pd.concat([cells, duplicate], ignore_index=True)
    counts = poisson_counts(len(cells), len(COSMX_GENES), rng, rate=3.0)
    counts[-1] = 0
    counts[-1, 0] = 1
    write_cosmx_slide(work / "cosmx_CxAms124S1", "CxAms124S1", cells, COSMX_GENES, counts, rng)
    zips = {}
    record_folder = serve / "records" / "17986017" / "files"
    record_folder.mkdir(parents=True)
    cosmx_zip(record_folder / "cosmx_CxAms124S1.zip", "cosmx_CxAms124S1", work / "cosmx_CxAms124S1", "CxAms124S1", rng)
    zips["cosmx_CxAms124S1.zip"] = 17986017
    slide_mm = cells[["x_slide_mm", "y_slide_mm"]].to_numpy()
    # The xmt1 truth with the authors' reference: the Lung rule minimum includes the cells of FOV 12 (a Breast FOV
    # partly in the Lung area), 2 mm below the Lung FOVs
    for tumour, fovs in (("Breast", [1, 2, 3, 4]), ("Lung", [5, 6, 7, 8])):
        mask = cells["fov"].isin(fovs).to_numpy() & ~(np.arange(len(cells)) == len(cells) - 1)
        xy, _ = aligned_xenium_xy(slide_mm[mask], cells["fov"].to_numpy()[mask], tumour, rng,
                                  reference_min_mm=rule_min_mm(cells, tumour))
        stem = f"xenium_{tumour}"
        write_xenium_bundle(work / stem, XENIUM_GENES, poisson_counts(len(xy), len(XENIUM_GENES), rng), xy,
                            "hMulti_v1", rng, segmentation="Nucleus Expansion")
        xenium_zip(record_folder / f"{stem}.zip", stem, work / stem, rng)
        zips[f"{stem}.zip"] = 17986017
    record_folder = serve / "records" / "18000256" / "files"
    record_folder.mkdir(parents=True)
    for stem, design_id in (("xeniumMT_Breast", "hLung_v1"), ("xenium5K_Breast", "hAtlas_v1.1")):
        xy = rng.uniform(0, 3000, (300, 2))
        write_xenium_bundle(work / stem, XENIUM_GENES, poisson_counts(300, len(XENIUM_GENES), rng, rate=4.0), xy,
                            design_id, rng)
        xenium_zip(record_folder / f"{stem}.zip", stem, work / stem, rng, xoa3=True)
        zips[f"{stem}.zip"] = 18000256
    files = []
    for name, record in zips.items():
        path = serve / "records" / str(record) / "files" / name
        files.append((record, name, path.stat().st_size, hashlib.md5(path.read_bytes()).hexdigest()))
    return {"files": tuple(files), "cells": cells}


def run_download(dl, bronze: Path, **options):
    args = types.SimpleNamespace(output_directory_path=str(bronze), files=None, skip_noseg_xenium=False,
                                 delete_zips_after_extraction=False, max_parallel=2)
    for key, value in options.items():
        setattr(args, key, value)
    log, error = io.StringIO(), None
    with contextlib.redirect_stdout(log):
        try:
            dl.download(args)
        except (SystemExit, RuntimeError, ValueError) as e:
            error = e
    manifest_path = bronze / "download_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    return manifest, log.getvalue(), error


def url_path(record: int, name: str) -> str:
    return f"/records/{record}/files/{name}"


def test_download(root: Path) -> dict:
    rng = np.random.default_rng(0)
    dl = load("download_cervilla_platform_data")
    dl.time = types.SimpleNamespace(sleep=lambda seconds: None)  # no waiting between retries
    dl.CHUNK_SIZE = 4096  # small reads, so that a cut transfer leaves a partial file
    serve, work = root / "serve", root / "work"
    built = build_records(serve, work, rng)
    dl.FILES = built["files"]
    server, base_url = start_server(serve)
    dl.ZENODO_URL = f"{base_url}/records/{{record}}/files/{{name}}?download=1"
    sizes = {name: size for _, name, size, _ in dl.FILES}
    bronze = root / "bronze"
    shutil.rmtree(bronze, ignore_errors=True)

    # First run, with one transfer cut half-way (resumed with a range request)
    cut = url_path(18000256, "xenium5K_Breast.zip")
    Handler.cut_once[cut] = sizes["xenium5K_Breast.zip"] // 2
    Handler.requests.clear()
    Handler.active[:] = [0, 0]
    manifest, log, error = run_download(dl, bronze)
    names = sorted(name for _, name, _, _ in dl.FILES)
    check(error is None and manifest["failed_files"] == [] and sorted(r["name"] for r in manifest["files"]) == names
          and all(r["md5_verified"] for r in manifest["files"]),
          f"download: all {len(names)} zips downloaded, MD5-checked and recorded in the manifest")
    check(any(r["path"] == cut and r["status"] == 206 for r in Handler.requests),
          "download: a cut transfer is resumed with a range request")
    check(all(r["user_agent"] == "terra-reproducibility" for r in Handler.requests),
          "download: every request carries the plain User-Agent terra-reproducibility")
    check(1 <= Handler.active[1] <= 2, f"download: at most 2 parallel streams (at most {Handler.active[1]} at once)")
    extracted = {folder.name: sorted(p.name for p in folder.iterdir()) for folder in (bronze / "extracted").iterdir()}
    xenium_files = sorted(dl.XENIUM_MEMBERS)
    check(extracted == {**{name.removesuffix(".zip"): xenium_files for name in names if name.startswith("xenium")},
                        "cosmx_CxAms124S1": sorted(f"CxAms124S1{suffix}" for suffix in dl.COSMX_MEMBER_SUFFIXES)},
          "download: only the needed files are extracted, flat, to extracted/<zip stem>/")
    cosmx_record = next(r for r in manifest["files"] if r["name"] == "cosmx_CxAms124S1.zip")
    mt_record = next(r for r in manifest["files"] if r["name"] == "xeniumMT_Breast.zip")
    check(cosmx_record["skipped_members"].get("hidden") == ["cosmx_CxAms124S1/.CxAms124S1-polygons.csv.gz.SgLsy7"]
          and cosmx_record["skipped_members"].get("transcripts") == ["cosmx_CxAms124S1/CxAms124S1_tx_file.csv.gz"]
          and cosmx_record["skipped_members"].get("polygons") == ["cosmx_CxAms124S1/CxAms124S1-polygons.csv.gz"]
          and sorted(mt_record["skipped_members"]) == ["hidden", "images", "polygons", "transcripts"]
          and mt_record["skipped_members"]["images"] == ["xeniumMT_Breast/morphology_focus/morphology_focus_0000.ome.tif"],
          "download: hidden, transcript, polygon and image members are skipped (recorded by reason)")
    markers = sorted(str(p.relative_to(bronze / "markers")) for p in (bronze / "markers").rglob("*") if p.is_file())
    check(len(markers) == len(names) + sum(len(files) for files in extracted.values())
          and all((bronze / "zips" / f"{name}.verified").exists() for name in names),
          "download: a marker per extracted file and per zip, and a .verified marker per zip")

    # Rerun: nothing is downloaded, checked or extracted again
    Handler.requests.clear()
    _, log2, error = run_download(dl, bronze)
    check(error is None and Handler.requests == [] and "Extracting" not in log2 and "Checking the MD5" not in log2,
          "download: a rerun downloads, checks and extracts nothing")

    # A changed extracted file is extracted again (the zip is still there: no download)
    victim = bronze / "extracted" / "xenium_Breast" / "gene_panel.json"
    original = victim.read_bytes()
    victim.write_bytes(b"{}")
    Handler.requests.clear()
    _, log3, error = run_download(dl, bronze)
    check(error is None and victim.read_bytes() == original and Handler.requests == []
          and log3.count("Extracting") == 1,
          "download: a changed extracted file is extracted again from the kept zip (and nothing else)")

    # Damaged records (e.g. truncated by a job killed while an older version wrote them) count as missing: the member
    # is extracted again, the MD5 of the zip with a damaged .verified and summary marker is checked again, and the
    # manifest is written again; no rerun stops on them
    member_marker = bronze / "markers" / "xenium_Breast" / "cells.parquet.extracted"
    member_marker.write_text(member_marker.read_text()[:25])
    (bronze / "zips" / "xenium_Lung.zip.verified").write_text('{"size": 12')
    (bronze / "markers" / "xenium_Lung.json").write_text('{"zip": ')
    (bronze / "download_manifest.json").write_text("{")
    Handler.requests.clear()
    manifest, log4, error = run_download(dl, bronze)
    records = [member_marker, bronze / "zips" / "xenium_Lung.zip.verified", bronze / "markers" / "xenium_Lung.json"]
    check(error is None and Handler.requests == [] and log4.count("Extracting") == 1
          and "Extracting xenium_Breast/cells.parquet" in log4 and log4.count("Checking the MD5") == 1
          and "Checking the MD5 of xenium_Lung.zip" in log4 and manifest["failed_files"] == []
          and sorted(r["name"] for r in manifest["files"]) == names
          and all(isinstance(dl.read_json_record(path), dict) for path in records)
          and not list(bronze.rglob("*.tmp")),
          "download: damaged markers and manifest are written again (one member extracted, one MD5 checked again; "
          "no temporary files left: the records are written atomically)")

    # A wrong MD5 deletes the file and fails
    wrong = dl.FILES
    dl.FILES = tuple((record, name, size, "0" * 32 if name == "xenium_Lung.zip" else md5)
                     for record, name, size, md5 in wrong)
    bronze_md5 = root / "bronze_md5"
    shutil.rmtree(bronze_md5, ignore_errors=True)
    manifest, log, error = run_download(dl, bronze_md5, files=["xenium_Lung.zip", "xenium_Breast.zip"])
    check(isinstance(error, RuntimeError) and [f["name"] for f in manifest["failed_files"]] == ["xenium_Lung.zip"]
          and "MD5" in manifest["failed_files"][0]["error"] and not (bronze_md5 / "zips" / "xenium_Lung.zip").exists()
          and not (bronze_md5 / "zips" / "xenium_Lung.zip.part").exists()
          and [r["name"] for r in manifest["files"]] == ["xenium_Breast.zip"]
          and manifest["incomplete_files"] == ["xenium_Lung.zip"],
          "download: an MD5 mismatch deletes the zip and fails (the other zip completes)")
    dl.FILES = wrong

    # A .part file is resumed with a range request
    bronze_part = root / "bronze_part"
    shutil.rmtree(bronze_part, ignore_errors=True)
    (bronze_part / "zips").mkdir(parents=True)
    content = (serve / "records" / "18000256" / "files" / "xeniumMT_Breast.zip").read_bytes()
    (bronze_part / "zips" / "xeniumMT_Breast.zip.part").write_bytes(content[:len(content) // 3])
    Handler.requests.clear()
    manifest, log, error = run_download(dl, bronze_part, files=["xeniumMT_Breast.zip"])
    check(error is None and [(r["status"], r["range"]) for r in Handler.requests] == [(206, f"bytes={len(content) // 3}-")]
          and (bronze_part / "zips" / "xeniumMT_Breast.zip").read_bytes() == content
          and manifest["files"][0]["md5_verified"],
          "download: a .part file is resumed with a range request and the zip is complete")

    # HTTP 403 ends the run at once: no retry, the other zips are not requested
    bronze_403 = root / "bronze_403"
    shutil.rmtree(bronze_403, ignore_errors=True)
    smallest = min(dl.FILES, key=lambda file: file[2])
    Handler.refuse[url_path(smallest[0], smallest[1])] = (403, False)
    Handler.requests.clear()
    manifest, log, error = run_download(dl, bronze_403, max_parallel=1)
    check(isinstance(error, SystemExit) and str(error) == "Zenodo refused (HTTP 403): rerun later"
          and [r["path"] for r in Handler.requests] == [url_path(smallest[0], smallest[1])]
          and manifest["files"] == [] and not list((bronze_403 / "zips").glob("*.zip")),
          "download: HTTP 403 stops the run at once (requested once, no retry; the other zips are not started)")

    # HTTP 429 on the resume of a cut transfer: the run stops and the .part stays; a later run resumes it
    bronze_429 = root / "bronze_429"
    shutil.rmtree(bronze_429, ignore_errors=True)
    target = url_path(18000256, "xenium5K_Breast.zip")
    Handler.cut_once[target] = sizes["xenium5K_Breast.zip"] // 2
    Handler.refuse[target] = (429, True)
    Handler.requests.clear()
    manifest, log, error = run_download(dl, bronze_429, files=["xenium5K_Breast.zip"])
    part = bronze_429 / "zips" / "xenium5K_Breast.zip.part"
    n_part = part.stat().st_size if part.exists() else 0
    check(isinstance(error, SystemExit) and str(error) == "Zenodo refused (HTTP 429): rerun later"
          and [r["status"] for r in Handler.requests] == [200, 429] and 0 < n_part < sizes["xenium5K_Breast.zip"]
          and all(r["user_agent"] == "terra-reproducibility" for r in Handler.requests),
          "download: HTTP 429 on a resume stops the run without a retry; the .part file stays")
    Handler.requests.clear()
    manifest, log, error = run_download(dl, bronze_429, files=["xenium5K_Breast.zip"])
    check(error is None and [(r["status"], r["range"]) for r in Handler.requests] == [(206, f"bytes={n_part}-")]
          and manifest["files"][0]["md5_verified"],
          "download: the rerun resumes the .part file with a range request")

    # --delete_zips_after_extraction: zips deleted once extracted; a rerun downloads nothing
    bronze_delete = root / "bronze_delete"
    shutil.rmtree(bronze_delete, ignore_errors=True)
    manifest, log, error = run_download(dl, bronze_delete, delete_zips_after_extraction=True)
    check(error is None and not list((bronze_delete / "zips").glob("*.zip"))
          and all(not r["zip_kept"] for r in manifest["files"]) and len(list((bronze_delete / "extracted").iterdir()))
          == len(names), "download: --delete_zips_after_extraction deletes the zips and keeps the extracted files")
    Handler.requests.clear()
    _, log, error = run_download(dl, bronze_delete, delete_zips_after_extraction=True)
    check(error is None and Handler.requests == [] and "already extracted" in log,
          "download: after the zips are deleted, a rerun downloads nothing")

    # --files and --skip_noseg_xenium select zips; unknown names and more than 2 streams are refused
    check([file[1] for file in dl.selected_files(None, True)] == [n for n in [f[1] for f in dl.FILES]
                                                                   if n not in dl.NOSEG_XENIUM_ZIPS]
          and [file[1] for file in dl.selected_files(["xenium_Lung.zip"], True)] == []
          and [file[1] for file in dl.selected_files(["xenium5K_Breast.zip"], False)] == ["xenium5K_Breast.zip"],
          "download: --files and --skip_noseg_xenium select the zips")
    try:
        dl.selected_files(["nosuch.zip"], False)
        refused = False
    except ValueError:
        refused = True
    # (--files names no pinned zip, so that even an accepted --max_parallel would download nothing from Zenodo)
    result = subprocess.run([sys.executable, str(HERE / "download_cervilla_platform_data.py"), "--output_directory_path",
                             str(root / "never"), "--max_parallel", "3", "--files", "nosuch.zip"],
                            capture_output=True, text=True)
    check(refused and result.returncode == 2 and "invalid choice" in result.stderr and not (root / "never").exists(),
          "download: an unknown zip and --max_parallel 3 are refused (nothing downloaded)")
    server.shutdown()
    return {"dl": dl, "bronze": bronze, "cells": built["cells"]}


# ---------------------------------------------------------------- --inspect
def test_inspect(root: Path, downloaded: dict):
    import anndata as ad

    dl, bronze = downloaded["dl"], downloaded["bronze"]
    references = root / "references"
    references.mkdir(exist_ok=True)
    symbols = sorted(set(XENIUM_GENES + COSMX_GENES) - {"FCGR3A/B", "GENE07"})
    gene_map = {symbol: f"ENSG{i:011d}" for i, symbol in enumerate(symbols)}
    token_dict = {"<pad>": 0, **{gene_id: i + 1 for i, gene_id in enumerate(gene_map.values())
                                 if gene_id != gene_map["GENE06"]}}
    factors = pd.DataFrame({"gene_id": list(gene_map.values()),
                            "tie_break_mean": [np.nan if g == "GENE05" else 1.0 for g in gene_map]})
    (references / "gene_map.pkl").write_bytes(pickle.dumps(gene_map))
    (references / "token_dict.pkl").write_bytes(pickle.dumps(token_dict))
    factors.to_csv(references / "factors.csv", index=False)
    (references / "ucc.txt").write_text("\n".join(COSMX_GENES + ["UCC_ONLY"]) + "\n")
    corpus = root / "corpus_silver" / "chl59-8b_1p"
    corpus.mkdir(parents=True, exist_ok=True)
    silver = ad.AnnData(X=sp.csr_matrix(np.ones((5, 2))), obsm={"spatial": np.array(
        [[100, 200], [5000, 300], [40000, 41000], [7, 9], [100, 100]], dtype=np.float32)})
    silver.write_h5ad(corpus / "chl59-8b_1p_batch0.h5ad")
    args = types.SimpleNamespace(output_directory_path=str(bronze),
                                 gene_mapping_dict_file_path=str(references / "gene_map.pkl"),
                                 token_dictionary_file_path=str(references / "token_dict.pkl"),
                                 norm_factor_file_path=str(references / "factors.csv"),
                                 corpus_silver_folder_path=str(root / "corpus_silver"),
                                 ucc_list_file_path=str(references / "ucc.txt"))
    before = {str(p): p.stat().st_mtime_ns for p in bronze.rglob("*") if p.is_file()}
    with contextlib.redirect_stdout(io.StringIO()) as log:
        dl.inspect(args)
    report = json.loads((bronze / "inspect" / "inspect_report.json").read_text())
    after = {str(p): p.stat().st_mtime_ns for p in bronze.rglob("*") if p.is_file() and "inspect" not in p.parts}
    check(before == after and (bronze / "inspect" / "inspect_report.txt").exists()
          and "== Problems" in log.getvalue(),
          "inspect: read-only (only inspect/ is written); the text report is printed and saved")
    check(all(entry["md5_ok"] and entry["md5_source"] == ".verified marker" for entry in report["zips"].values())
          and len(report["zips"]["cosmx_CxAms124S1.zip"]["members"]) == 6,
          "inspect: zips with their MD5 (from the markers) and members")
    breast = report["xenium"]["xenium_Breast"]
    check(breast["barcodes_dtype"].startswith("|S") and breast["cells_parquet_cell_id_type"] == "binary"
          and breast["barcodes_equal_cells_parquet_ids"] and breast["n_genes"] == len(XENIUM_GENES)
          and breast["feature_types"]["Gene Expression"] == len(XENIUM_GENES)
          and breast["feature_types"].get("Genomic Control") == 1 and breast["segmentation_method"]
          == {"Nucleus Expansion": breast["n_cells"]} and breast["design_id_ok"],
          "inspect: Xenium bytes cell ids decoded and matched, non-gene features dropped, segmentation counts")
    check(not report["xenium"]["xeniumMT_Breast"]["design_id_ok"] and report["xenium"]["xenium5K_Breast"]["design_id_ok"]
          and any("xeniumMT_Breast: panel hLung_v1, expected hMulti_v1" in p for p in report["problems"]),
          "inspect: a Xenium bundle with another panel is reported (hAtlas_v1.1 for 5K accepted)")
    cosmx = report["cosmx"]["CxAms124S1"]
    check(cosmx["n_cell_id_0_rows"] == len(S1_FOVS) and cosmx["n_cells"] == len(downloaded["cells"])
          and cosmx["columns"]["negative_probes"] == ["NegPrb1", "NegPrb2"]
          and cosmx["columns"]["system_controls"] == ["SystemControl1"]
          and cosmx["columns"]["combined_gene_names"] == ["FCGR3A/B"],
          "inspect: CosMx cell_ID 0 rows dropped and counted; negative, system and combined columns reported")
    check(cosmx["coordinate_source"] == "x_slide_mm/y_slide_mm" and cosmx["px_to_mm_slope_ok"]
          and all(abs(slope - 0.00012028) < 1e-8 for slope in cosmx["px_to_mm_slope"])
          and all(abs(intercept) < 1e-6 for intercept in cosmx["px_to_mm_intercept_mm"])
          and not any("px -> mm" in p or "x/y_slide_mm" in p for p in report["problems"]),
          "inspect: the px -> mm slope (0.00012028) and intercept (0 mm) of the CosMx coordinates")
    table = pd.read_csv(bronze / "inspect" / "cosmx_fov_table.tsv", sep="\t")
    check(cosmx["fovs_per_tumour"] == {"Breast": 5, "Lung": 4, "Bladder": 2}
          and cosmx["fov_problems"] == {"11": "partly in the area of ['Breast']"} and len(table) == len(S1_FOVS)
          and table.set_index("fov").loc[9, "tumour"] == "Bladder" and pd.isna(table.set_index("fov").loc[11, "tumour"])
          and any("FOV 11: partly in the area of ['Breast']" in p for p in report["problems"])
          and any("5 FOVs assigned to Breast (expected 40-58)" in p for p in report["problems"]),
          "inspect: the FOV -> tumour table (bladder by elimination) with its problems (a FOV across a boundary)")
    fov12 = table.set_index("fov").loc[12]
    check(set(cosmx["fov_notes"]) == {"12"} and "also partly in the area of ['Lung']" in cosmx["fov_notes"]["12"]
          and fov12["tumour"] == "Breast" and pd.isna(fov12["problem"]) and fov12["note"] == cosmx["fov_notes"]["12"]
          and table["note"].notna().sum() == 1
          and any("FOV 12: assigned to Breast, review: also partly in the area of ['Lung']" in p and "not blocking" in p
                  for p in report["problems"]),
          "inspect: a FOV assigned to one rule but partly in the area of an overlapping rule is listed for review (note "
          "column and problems list; not blocking)")
    # The px -> mm relation of other metadata: global px only (the tumour rules then assume zero offset: a problem to
    # review), and slide mm of another pixel size with an offset (a slope problem; the intercepts are reported)
    rng = np.random.default_rng(5)
    probe_cells = cosmx_layout({1: (1.0, 1.0), 2: (1.5, 1.0)}, 40, rng)
    shifted = probe_cells.copy()
    shifted["x_slide_mm"] = shifted["CenterX_global_px"] * 0.18 / 1000 + 0.5
    shifted["y_slide_mm"] = shifted["CenterY_global_px"] * COSMX_UM_PER_PX / 1000 + 0.25
    probes = {}
    for name, cells, slide_mm in (("px_only", probe_cells, False), ("shifted", shifted, True)):
        folder = root / "inspect_probes" / name
        write_cosmx_slide(folder, "CxAms124S1", cells, COSMX_GENES,
                          poisson_counts(len(cells), len(COSMX_GENES), rng), rng, slide_mm=slide_mm)
        problems = []
        with contextlib.redirect_stdout(io.StringIO()):
            result, _, _ = dl.inspect_cosmx(folder, "CxAms124S1", problems)
        probes[name] = (result, problems)
    (px_only, px_problems), (moved, moved_problems) = probes["px_only"], probes["shifted"]
    check(px_only["px_to_mm_slope_ok"] is None and px_only["px_to_mm_intercept_mm"] is None
          and any("no x/y_slide_mm" in p and "zero offset" in p for p in px_problems)
          and moved["px_to_mm_slope_ok"] is False and abs(moved["px_to_mm_slope"][0] - 0.00018) < 1e-9
          and abs(moved["px_to_mm_intercept_mm"][0] - 0.5) < 1e-6 and abs(moved["px_to_mm_intercept_mm"][1] - 0.25) < 1e-6
          and any("px -> mm slope" in p and "1 %" in p for p in moved_problems),
          "inspect: global px only is a problem to review (zero offset assumed); another pixel size is a problem; the "
          "intercepts are reported")
    check(cosmx["cross_fov_duplicates_dropped"] == 1 and 0 < cosmx["fov_edge_share"] < 0.1
          and cosmx["fov_positions"]["n_rows"] == len(S1_FOVS),
          "inspect: cross-FOV duplicates, the fov_edge share and the FOV positions")
    genes = report["genes"]
    check(genes["xenium_Breast"]["n_mapped"] == len(XENIUM_GENES) - 1
          and genes["xenium_Breast"]["n_in_token_dictionary"] == len(XENIUM_GENES) - 2
          and genes["xenium_Breast"]["n_with_finite_tie_break_mean"] == len(XENIUM_GENES) - 2
          and genes["xenium_Breast"]["n_label_genes"] == 8 and genes["cosmx_CxAms124S1"]["n_label_genes"] == 4
          and genes["cosmx_CxAms124S1"]["ucc_list"]["not_in_columns"] == ["UCC_ONLY"]
          and report["label_genes_in_every_section"]["n"] == 4
          and any("15 gene columns (expected 1000" in p for p in report["problems"]),
          "inspect: genes mapped, in the token dictionary, with a finite tie_break_mean, label genes, the UCC list")
    check(all(report["shared_area"][tumour]["pass"] and 1.1 < report["shared_area"][tumour]["ratio"] < 1.3
              and report["shared_area"][tumour]["n_shared_fovs"] == 4 for tumour in ("Breast", "Lung"))
          and report["shared_area"]["Colorectal"].startswith("not computable"),
          "inspect: the shared-area QC per tumour (xmt1 cells in the CosMx FOV boxes after the authors' transform)")
    # The reference of the CosMx shift is the tumour's rule minimum (the authors' filter_cosmx), not the minimum of the
    # tumour's FOV cells: FOV 12 (assigned to Breast, partly in the Lung area) puts the Lung rule minimum 2 mm below the
    # Lung FOVs; the xmt1 Lung truth is built with the rule minimum, so the Lung QC above fails with the FOV-set minimum
    cells = downloaded["cells"]
    keep = np.arange(len(cells)) != len(cells) - 1  # the cross-FOV duplicate is not in the FOV boxes
    expected = {}
    for tumour, fovs in (("Breast", [1, 2, 3, 4, 12]), ("Lung", [5, 6, 7, 8])):
        fov_set = cells.loc[keep & cells["fov"].isin(fovs).to_numpy(), ["x_slide_mm", "y_slide_mm"]].to_numpy()
        expected[tumour] = (fov_set.min(axis=0), rule_min_mm(cells, tumour))
    x, y = cells["x_slide_mm"].to_numpy(), cells["y_slide_mm"].to_numpy()
    check(all(np.allclose(report["shared_area"][t]["cosmx_fov_set_min_mm"], fov_set_min, atol=1e-6)
              and np.allclose(report["shared_area"][t]["cosmx_rule_min_mm"], rule_min, atol=1e-6)
              and np.allclose(report["shared_area"][t]["rule_min_offset_um"], (fov_set_min - rule_min) * 1000, atol=0.1)
              and np.allclose(cosmx["rule_minima"][t]["min_mm"], rule_min, atol=1e-9)
              and cosmx["rule_minima"][t]["n_cells"] == int(AUTHORS_TUMOUR_RULES[t](x, y).sum())
              for t, (fov_set_min, rule_min) in expected.items())
          and report["shared_area"]["Breast"]["rule_min_offset_um"] == [0.0, 0.0]
          and 1900 < report["shared_area"]["Lung"]["rule_min_offset_um"][1] < 2001
          and rule_min_mm(cells, "Lung")[1] < 6.1 and set(cosmx["rule_minima"]) == {"Breast", "Lung"},
          "inspect: the CosMx shift is relative to the tumour's rule minimum over every cell of the slide (FOV 12, a "
          "Breast FOV partly in the Lung area, moves the Lung minimum 2 mm below the Lung FOVs); the FOV-set minimum, "
          "the rule minimum and their offset are reported")
    ranges = report["corpus_cosmx_silver"]
    check(list(ranges.values()) == [{"n_obs": 5, "x_range": [7.0, 40000.0], "y_range": [9.0, 41000.0]}],
          "inspect: the spatial ranges of the corpus CosMx silver files")


# ---------------------------------------------------------------- the 13 checks of the reference readers
def test_readers(root: Path):
    R = load("cervilla_readers")
    rng = np.random.default_rng(0)

    # Xenium bundle: gene + control features, bytes cell ids in cells.parquet (shuffled order)
    xen = root / "readers" / "xenium_Breast"
    xen.mkdir(parents=True, exist_ok=True)
    genes = ["EPCAM", "PDGFRA", "CD3E", "KIT"]
    features = genes + ["NegControlProbe_00042", "BLANK_0006"]
    types_ = ["Gene Expression"] * 4 + ["Negative Control Probe", "Blank Codeword"]
    n = 300
    counts = sp.random(len(features), n, density=0.4, random_state=1, data_rvs=lambda k: rng.integers(1, 5, k)).tocsc()
    barcodes = np.array([f"aaaa{i:04d}-1" for i in range(n)])
    with h5py.File(xen / "cell_feature_matrix.h5", "w") as f:
        g = f.create_group("matrix")
        g["barcodes"] = barcodes.astype("S")
        g["data"], g["indices"], g["indptr"] = counts.data.astype(np.uint32), counts.indices, counts.indptr
        g["shape"] = np.array([len(features), n])
        fg = g.create_group("features")
        fg["name"] = np.array(features, dtype="S")
        fg["id"] = np.array([f"ENSG{i:011d}" for i in range(len(features))], dtype="S")
        fg["feature_type"] = np.array(types_, dtype="S")
        fg["genome"] = np.array(["Unknown"] * len(features), dtype="S")
    order = rng.permutation(n)
    pd.DataFrame({"cell_id": [b.encode() for b in barcodes[order]], "x_centroid": rng.uniform(0, 5000, n)[order],
                  "y_centroid": rng.uniform(0, 5000, n)[order], "total_counts": np.arange(n)[order],
                  "segmentation_method": ["Boundary Stain"] * n}).to_parquet(xen / "cells.parquet")
    (xen / "gene_panel.json").write_text(json.dumps({"payload": {"panel": {"identity": {"design_id": "hMulti_v1",
                                                                                        "name": "x"},
                                                                           "num_gene_targets": 377}}}))
    a = R.read_xenium_bundle(xen)
    check(list(a.var_names) == genes and a.n_obs == n, "readers: Xenium: gene-expression features only, all cells")
    check(np.array_equal(a.X.toarray(), counts.T.toarray()[:, :4]), "readers: Xenium: counts as in the h5 (cells x genes)")
    check(a.obs["total_counts"].to_numpy().tolist() == list(range(n)),
          "readers: Xenium: bytes cell ids decoded and aligned")
    check(a.obsm["spatial"].dtype == np.float32 and a.uns["xenium_panel"]["design_id"] == "hMulti_v1",
          "readers: Xenium: um, panel")

    # CosMx slide: two tissue islands (Breast y < 6.5 mm, Lung y > 6 & x > 7.5 mm), 4 FOVs each, cell_ID 0 rows,
    # negative probes, a combined probe name, duplicated cells in overlapping FOVs, edge cells
    cos = root / "readers" / "cosmx_CxAms124S1"
    cos.mkdir(parents=True, exist_ok=True)
    rows, meta = [], []
    fov_origin = {1: (1.0, 1.0), 2: (1.5, 1.0), 3: (1.0, 1.5), 4: (1.5, 1.5),
                  5: (9.0, 8.0), 6: (9.5, 8.0), 7: (9.0, 8.5), 8: (9.5, 8.5)}  # mm
    gene_cols = ["EPCAM", "PDGFRA", "CD3E", "FCGR3A/B"]
    for fov, (ox, oy) in fov_origin.items():
        rows.append({"fov": fov, "cell_ID": 0, **{g: 50 for g in gene_cols}, "NegPrb1": 3, "NegPrb2": 1})
        for c in range(1, 41):
            lx, ly = rng.uniform(0, 4256, 2)
            rows.append({"fov": fov, "cell_ID": c, **{g: int(rng.integers(0, 6)) for g in gene_cols},
                         "NegPrb1": int(rng.integers(0, 2)), "NegPrb2": 0})
            meta.append({"fov": fov, "cell_ID": c, "Area": 100, "CenterX_local_px": lx, "CenterY_local_px": ly,
                         "CenterX_global_px": ox * 1000 / R.COSMX_UM_PER_PX + lx,
                         "CenterY_global_px": oy * 1000 / R.COSMX_UM_PER_PX + ly})
    # fov 2 duplicates cell 1 of fov 1 (same position, fewer counts)
    dup = dict(meta[0])
    dup.update({"fov": 2, "cell_ID": 41})
    meta.append(dup)
    rows.append({"fov": 2, "cell_ID": 41, **{g: 0 for g in gene_cols}, "EPCAM": 1, "NegPrb1": 0, "NegPrb2": 0})
    with gzip.open(cos / "CxAms124S1_exprMat_file.csv.gz", "wt") as f:
        pd.DataFrame(rows).to_csv(f, index=False)
    with gzip.open(cos / "CxAms124S1_metadata_file.csv.gz", "wt") as f:
        pd.DataFrame(meta).to_csv(f, index=False)
    c = R.read_cosmx_slide(cos, "CxAms124S1", chunksize=97)
    check(c.n_obs == 8 * 40 + 1 and not (c.obs["cell_ID"] == 0).any(),
          "readers: CosMx: cell_ID 0 rows dropped, chunked read")
    check(list(c.var_names) == gene_cols and c.uns["cosmx_columns"]["negative_probes"] == ["NegPrb1", "NegPrb2"],
          "readers: CosMx: negative probes in obs, not in X (the combined name stays for harmonize_batch to drop)")
    xy = c.obsm["spatial_um"]
    check(abs(float(np.median(xy[c.obs["fov"].to_numpy() == 5, 0])) / 1000 - 9.256) < 0.1,
          "readers: CosMx: um from global px")
    check(np.allclose(c.obsm["spatial"][:, 0], c.obs["CenterX_global_px"].to_numpy(), atol=0.01),
          "readers: CosMx: obsm['spatial'] in global px (corpus convention), obsm['spatial_um'] in um")
    tumour, table = R.assign_cosmx_tumours(c.obs, "CxAms124S1")
    check(tumour[c.obs["fov"].to_numpy() <= 4].eq("Breast").all()
          and tumour[c.obs["fov"].to_numpy() >= 5].eq("Lung").all(),
          "readers: CosMx: FOVs assigned to tumours by the authors' slide rules")
    check(table["problem"].isna().all(), "readers: CosMx: no FOV fails the rules")
    drop, n_pairs = R.cross_fov_duplicates(xy, c.obs["fov"].to_numpy(), np.asarray(c.X.sum(axis=1)).ravel())
    check(int(drop.sum()) == 1 and c.obs["cell_ID"].to_numpy()[drop][0] == 41,
          "readers: CosMx: the duplicate with fewer counts dropped")
    edge = R.fov_edge_flags(c.obs)
    check(0 < edge.mean() < 0.1, "readers: CosMx: FOV-edge (barrel band) flags")

    # The rule minimum of each tumour of the slide (the reference of the authors' CosMx shift): over every cell that
    # satisfies the rule; a rule without cells has none
    minima = R.cosmx_rule_minima(c.obs, "CxAms124S1")
    x, y = c.obs["x_slide_mm"].to_numpy(), c.obs["y_slide_mm"].to_numpy()
    check(set(minima) == {"Breast", "Lung"}
          and all(np.allclose(minima[t]["min_mm"], rule_min_mm(c.obs, t), atol=1e-12)
                  and minima[t]["n_cells"] == int(AUTHORS_TUMOUR_RULES[t](x, y).sum()) for t in ("Breast", "Lung"))
          and R.cosmx_rule_minima(c.obs[c.obs["fov"] <= 4], "CxAms124S1")["Lung"] == {"min_mm": None, "n_cells": 0},
          "readers: CosMx: the rule minimum of each tumour of the slide (none for a rule without cells)")

    # shared area: Xenium cells = the CosMx Breast cells mapped back through the authors' transform (the CosMx shift
    # relative to the Breast rule minimum)
    brt = tumour.eq("Breast").to_numpy()
    cos_mm = c.obs.loc[brt, ["x_slide_mm", "y_slide_mm"]].to_numpy()
    angle, sx, sy = R.COSMX_XENIUM_ALIGNMENT["Breast"]
    cos_um = (cos_mm - rule_min_mm(c.obs, "Breast")) * 1000 + [sx, sy]
    theta = -angle * np.pi / 180
    inv = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])  # rotation by -theta
    # Xenium cells in the aligned frame: the CosMx cells plus cells outside the FOVs, with frame minimum 0 on both axes
    # (the authors' transform puts the rotated Xenium minimum at the origin)
    frame = np.vstack([cos_um, rng.uniform(0, 8000, (500, 2)), [[0.0, 4000.0], [4000.0, 0.0]]])
    xen_xy = frame @ inv.T + 3000.0
    fov_of = R.xenium_in_cosmx_fovs(xen_xy, cos_mm, c.obs.loc[brt, "fov"].to_numpy(), "Breast",
                                    minima["Breast"]["min_mm"])
    check((fov_of[:len(cos_um)] != "out").mean() > 0.95, "readers: shared area: Xenium cells under the CosMx FOVs are found")
    try:
        R.xenium_in_cosmx_fovs(xen_xy, cos_mm, c.obs.loc[brt, "fov"].to_numpy(), "Breast", None)
        refused = False
    except ValueError:
        refused = True
    check(refused, "readers: shared area: the CosMx shift needs the tumour's rule minimum (no fallback to the minimum "
                   "of the FOV cells)")

    # CosMx column lookup: the integer cell_ID next to a string cell_id in the metadata, in the column orders of real
    # AtoMx exports (NanoString 6K flat files: cell_ID, cell, ..., fov, ..., cell_id; WTx flat files: cell_id before
    # cell_ID; older files without cell_id): the exact candidate name wins, in candidate order
    id_cells = cosmx_layout({1: (1.0, 1.0), 2: (1.5, 1.0)}, 5, rng)
    string_ids = [f"c_1_{f}_{c}" for f, c in zip(id_cells["fov"], id_cells["cell_ID"])]
    coordinates = ["CenterX_local_px", "CenterY_local_px", "CenterX_global_px", "CenterY_global_px", "x_slide_mm",
                   "y_slide_mm"]
    id_values = {"cell_ID": id_cells["cell_ID"].to_numpy(), "cell": string_ids, "cell_id": string_ids,
                 "fov": id_cells["fov"].to_numpy(), "nCount_RNA": 10, "Area": 100, "Run_Tissue_name": "CxAms124 S1",
                 **{column: id_cells[column].to_numpy() for column in coordinates}}
    id_layouts = {"6K (cell_ID, cell, ..., fov, ..., cell_id)": ["cell_ID", "cell", "nCount_RNA", "fov", "Area",
                                                                  "cell_id", "Run_Tissue_name"] + coordinates,
                  "WTx (fov, ..., cell_id, ..., cell_ID, ..., cell)": ["fov", "Area", "cell_id", "Run_Tissue_name",
                                                                       "cell_ID", "nCount_RNA", "cell"] + coordinates,
                  "older (fov, cell_ID, ...)": ["fov", "cell_ID", "Area"] + coordinates}
    expression = pd.DataFrame({"fov": [1, 2] + id_cells["fov"].tolist(),
                               "cell_ID": [0, 0] + id_cells["cell_ID"].tolist(),
                               "cell": ["c_1_1_0", "c_1_2_0"] + string_ids,
                               "EPCAM": [9, 9] + rng.integers(1, 5, len(id_cells)).tolist(),
                               "CD3E": [9, 9] + rng.integers(0, 5, len(id_cells)).tolist()})
    read_ok = {}
    for i, (name, order) in enumerate(id_layouts.items()):
        folder = root / "readers" / f"cosmx_ids_{i}"
        folder.mkdir(parents=True, exist_ok=True)
        expression.to_csv(folder / "CxAms124S1_exprMat_file.csv.gz", index=False)
        meta = pd.DataFrame({column: id_values[column] for column in order})
        meta.to_csv(folder / "CxAms124S1_metadata_file.csv.gz", index=False)
        try:
            a = R.read_cosmx_slide(folder, "CxAms124S1")
            read_ok[name] = (R._column(meta, ["cell_ID", "cell_id"]) == "cell_ID" and a.n_obs == len(id_cells)
                             and a.obs["cell_ID"].tolist() == id_cells["cell_ID"].tolist()
                             and list(a.var_names) == ["EPCAM", "CD3E"]
                             and a.uns["cosmx_columns"]["metadata_id_columns"] == ["fov", "cell_ID"])
        except Exception as e:  # noqa: BLE001 (the failure is the result)
            read_ok[name] = repr(e)
    if not all(value is True for value in read_ok.values()):
        print(read_ok)
    check(all(value is True for value in read_ok.values()),
          "readers: CosMx: the integer cell_ID is used next to a string cell_id, in the metadata column orders of real "
          "AtoMx exports (6K: cell_ID first and cell_id later; WTx: cell_id first; older files)")
    folder = root / "readers" / "cosmx_ids_expression"
    folder.mkdir(parents=True, exist_ok=True)
    expression.assign(cell_id=["c_1_1_0", "c_1_2_0"] + string_ids).to_csv(folder / "CxAms124S1_exprMat_file.csv.gz",
                                                                          index=False)
    pd.DataFrame({column: id_values[column] for column in id_layouts["older (fov, cell_ID, ...)"]}).to_csv(
        folder / "CxAms124S1_metadata_file.csv.gz", index=False)
    a = R.read_cosmx_slide(folder, "CxAms124S1")
    check(list(a.var_names) == ["EPCAM", "CD3E"] and a.n_obs == len(id_cells)
          and a.uns["cosmx_columns"]["expression_id_columns"] == ["fov", "cell_ID", "cell", "cell_id"],
          "readers: CosMx: identifier columns of the exprMat (cell, a string cell_id) are not genes")
    frame = pd.DataFrame(columns=["FOV", "Cell_ID", "CELL_ID", "Area"])
    try:
        R._column(frame, ["cell_ID", "cell_id"])
        ambiguous = ""
    except KeyError as e:
        ambiguous = str(e)
    check(R._column(frame, ["fov"]) == "FOV" and R._column(frame, ["AREA"]) == "Area" and "ambiguous" in ambiguous
          and R._column(frame, ["x_slide_mm"], required=False) is None,
          "readers: CosMx: a column found only up to case must be unique (two case variants of cell_ID are refused)")


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="test_cervilla_platform_data_")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    downloaded = test_download(root)
    test_inspect(root, downloaded)
    test_readers(root)
    print(f"\nAll {N_PASS} checks passed.")


if __name__ == "__main__":
    main()
