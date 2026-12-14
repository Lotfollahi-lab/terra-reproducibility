"""
This script downloads the Xenium and CosMx data of Cervilla, Grases et al., "A technical comparison of spatial
transcriptomics platforms across six cancer types", Genome Biol (2026), doi:10.1186/s13059-026-03937-y (data CC BY 4.0;
Zenodo records 17986017 and 18000256), to the bronze tier, for the cross-assay testbed of the metatoken integration test
(claim X: CosMx vs Xenium Multi-Tissue on consecutive FFPE sections of the same breast, lung and colorectal tumours).

Downloaded (FILES, pinned by size and MD5; 11 zips, 34.45 GB):
- 17986017 (fall 2023): `cosmx_CxAms124S1.zip` (Breast, Lung and Bladder FOVs) and `cosmx_CxAms124S2.zip` (Colorectal,
  Ovarian and Lymphoma FOVs), CosMx Universal Cell Characterization 1000-plex, AtoMx flat files; `xenium_{Breast,Lung,
  Colorectal}.zip`, Xenium Multi-Tissue hMulti_v1 without multimodal segmentation (XOA 1.5.0.3; "xmt1", the serial
  sections processed with the CosMx ones; `--skip_noseg_xenium` leaves them out: 29.86 GB);
- 18000256 (2025): `xeniumMT_*.zip` ("xmt2", hMulti_v1 with multimodal segmentation) and `xenium5K_*.zip` ("x5k", Xenium
  Prime hAtlas_v1.1), XOA 3.2.1.2.
Not downloaded: the AtoMx TileDB export, the bladder, ovarian and lymphoma Xenium zips and the H&E images.

Each zip is downloaded to `zips/` with a `.part` file that a rerun resumes with an HTTP range request (at most
`--max_parallel` 2 streams, the plain User-Agent "terra-reproducibility"); its MD5 is checked after the download (a
mismatch deletes it and fails) and recorded in a `.verified` marker. HTTP 403 and 429 (Zenodo's bot protection) end
the run at once ("Zenodo refused (HTTP <code>): rerun later"; the `.part` files stay for the resume); there is no retry
for them and no other User-Agent. From each zip only the files the preparation reads are extracted, flat, to
`extracted/<zip stem>/` (zipfile checks each member's CRC-32): Xenium `cell_feature_matrix.h5`, `cells.parquet`,
`gene_panel.json`, `analysis_summary.html`; CosMx `*_exprMat_file.csv.gz`, `*_metadata_file.csv.gz`,
`*_fov_positions_file.csv.gz`; hidden members (e.g. the stray `.CxAms124S1-polygons.csv.gz.<rand>`), transcripts,
polygons and images never are. Every extracted file has a marker (`markers/<zip stem>/<file>.extracted`: size,
modification time, zip MD5, member CRC-32) and every zip a summary marker (`markers/<zip stem>.json`), so that a rerun
extracts nothing again, also after `--delete_zips_after_extraction` (default: the zips stay). `download_manifest.json`
records the sources, checks and extracted files (merged across runs, e.g. with `--files`). Markers and the manifest are
written atomically (a temporary file, then renamed); a damaged marker counts as missing (the file is checked or
extracted again).

`--inspect` (read-only on the data; nothing is downloaded) reads the extracted files and writes
`inspect/inspect_report.{txt,json}` and `inspect/cosmx_fov_table.tsv`:
- per zip: MD5 (from its marker, else computed) and members;
- per Xenium section: feature types and panel design_id (expected hMulti_v1 x 6, hAtlas_v1.1 x 3), cells, cells with
  >= 10 genes, median genes per cell, x/y ranges (um), segmentation_method counts, the cell id dtypes and whether the
  matrix barcodes are the cells.parquet ids;
- per CosMx slide: the columns of the flat files (counts, negative and system-control probes, combined names), cell_ID
  0 rows, the coordinate source, the px -> mm slope (expected 0.00012028; a problem if off by > 1 %) and intercept (a
  problem to review if the metadata has global px only: the tumour rules then assume zero offset), the FOV -> tumour
  table of cervilla_readers.assign_cosmx_tumours (expected 40-58 FOVs per tumour; problems listed, and, not blocking,
  the FOVs to review: assigned to one rule but partly in the area of an overlapping one; the user reviews the table and,
  if needed, writes the --cosmx_fov_overrides TSV of prepare_cervilla_data.py), the rule minimum of each tumour (the
  reference of the authors' CosMx shift: every cell of the slide that satisfies the tumour's rule), cross-FOV duplicates
  and the fov_edge share;
- per section, the genes: mapped to Ensembl ids (corpus gene map), in the token dictionary, with a finite
  tie_break_mean in the corpus norm factors, the 91 label genes present (cervilla_labels.LABEL_GENES); for CosMx the
  number of gene columns (expected 1000, the UCC list; compared name by name with `--ucc_list_file_path`);
- the shared-area QC per tumour (xmt1 cells in the CosMx FOV boxes after the authors' transform, the CosMx shift
  relative to the tumour's rule minimum as in the preparation; rule R1-d), with the minimum of the tumour's FOV cells,
  the rule minimum and their offset;
- the spatial ranges of the corpus CosMx silver files (chl59, chc61; global px expected).

Usage (on the farm with download_cervilla_platform_data.lsf, then the --inspect line of FARM_metatoken.md):
```bash
python download_cervilla_platform_data.py --output_directory_path /nfs/team361/sb75/DATASETS/bronze/cervilla_platforms
python download_cervilla_platform_data.py --output_directory_path /nfs/team361/sb75/DATASETS/bronze/cervilla_platforms --inspect
```
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import http.client
import json
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath


CHUNK_SIZE = 8 * 1024 * 1024
USER_AGENT = "terra-reproducibility"
ZENODO_URL = "https://zenodo.org/records/{record}/files/{name}?download=1"
# The zips the metatoken integration test needs: (Zenodo record, zip name, size in bytes, MD5); state of 2026-12-12
# (both records unchanged since 2026-01-05; the newer version 20199229 of 17986017 holds the same files)
FILES = (
    (17986017, "cosmx_CxAms124S1.zip", 2891732599, "6de6c25317beced3f971dbdcce81e12e"),
    (17986017, "cosmx_CxAms124S2.zip", 4434893294, "086cf077c493169519a3aed6c15e0e2d"),
    (17986017, "xenium_Breast.zip", 1557084684, "d56c29833a227961ac5b59b1bc82b8eb"),
    (17986017, "xenium_Lung.zip", 1846831067, "cf21fc941efb25192e24a3e11e1424bd"),
    (17986017, "xenium_Colorectal.zip", 1191482608, "a188d37e3934bc098cfa69b858a907bb"),
    (18000256, "xeniumMT_Breast.zip", 2549894379, "84fa7d746dea9c8bf3f39e82f39dc17a"),
    (18000256, "xeniumMT_Lung.zip", 3122458587, "77a0ef227cdb982a1a76586c937df656"),
    (18000256, "xeniumMT_Colorectal.zip", 3812064031, "c7482bf0beb6558c2e357cad8f62dca8"),
    (18000256, "xenium5K_Breast.zip", 3450787103, "a94faa232b0f72bf7bf77149879fa88f"),
    (18000256, "xenium5K_Lung.zip", 3814395909, "ae9f8705a2ad0bdd7a115201098ef85d"),
    (18000256, "xenium5K_Colorectal.zip", 5779526368, "7a59cd4f99b55215c77bd8f566e8df34"),
)
# The Xenium Multi-Tissue zips without multimodal segmentation (17986017; --skip_noseg_xenium)
NOSEG_XENIUM_ZIPS = ("xenium_Breast.zip", "xenium_Lung.zip", "xenium_Colorectal.zip")
# The panel each Xenium zip must have (gene_panel.json design_id)
EXPECTED_DESIGN_IDS = {"xenium_": "hMulti_v1", "xeniumMT_": "hMulti_v1", "xenium5K_": "hAtlas_v1.1"}
MAX_PARALLEL = 2
REFUSED_HTTP_CODES = (403, 429)
# Files extracted from the zips (by file name; the zips are flattened into extracted/<zip stem>/)
XENIUM_MEMBERS = ("cell_feature_matrix.h5", "cells.parquet", "gene_panel.json", "analysis_summary.html")
COSMX_MEMBER_SUFFIXES = ("_exprMat_file.csv.gz", "_metadata_file.csv.gz", "_fov_positions_file.csv.gz")
IMAGE_SUFFIXES = (".tif", ".tiff", ".btf", ".png", ".jpg", ".jpeg", ".zarr")
# --inspect: expectations
EXPECTED_COSMX_UM_PER_PX_SLOPE = 0.00012028  # x_slide_mm per global px
EXPECTED_FOVS_PER_TUMOUR = (40, 58)
EXPECTED_COSMX_GENES = 1000
MIN_GENES = 10
DESIGN_TUMOURS = ("Breast", "Lung", "Colorectal")
CORPUS_COSMX_SILVER_PREFIXES = ("chl59", "chc61")


class ZenodoRefused(Exception):
    """Zenodo answered 403 or 429 (bot protection or rate limit): the run stops and is rerun later."""

    def __init__(self, code: int, url: str):
        super().__init__(f"Zenodo refused (HTTP {code}): rerun later ({url})")
        self.code = code


class DownloadStopped(Exception):
    """Another download was refused, so this one stopped (its .part file stays for the resume)."""


def to_json(value):
    """JSON value of a numpy scalar or array (for the manifest and the report)."""
    return value.item() if hasattr(value, "item") else value.tolist() if hasattr(value, "tolist") else str(value)


def write_text_atomic(file_path: Path, text: str):
    """`text` written to a temporary file in the same folder, then renamed (a killed job leaves no partial file)."""
    temporary_path = file_path.with_name(f".{file_path.name}.tmp")
    temporary_path.write_text(text)
    temporary_path.replace(file_path)


def file_md5(file_path: Path) -> str:
    hasher = hashlib.md5(usedforsecurity=False)
    with open(file_path, "rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_json_record(file_path: Path) -> dict | None:
    """A JSON record (marker, manifest) as a dict; None if it is missing or damaged (e.g. truncated by a job killed by an
    older version of this script, whose markers were not written atomically), so that it is written again instead of
    stopping every rerun."""
    try:
        record = json.loads(Path(file_path).read_text())
    except (OSError, ValueError):  # json.JSONDecodeError and UnicodeDecodeError are ValueErrors
        return None
    return record if isinstance(record, dict) else None


def marker_matches(marker_path: Path,
                   file_path: Path,
                   **expected) -> bool:
    """Whether a marker file records the current size and modification time of `file_path` (and `expected`); a missing
    or damaged marker does not match (the file is checked or extracted again)."""
    if not marker_path.exists() or not file_path.exists():
        return False
    stat = file_path.stat()
    marker = read_json_record(marker_path)
    if marker is None:
        print(f"WARNING: {marker_path} cannot be read: checked again.", flush=True)
        return False
    return (marker.get("size") == stat.st_size and marker.get("mtime_ns") == stat.st_mtime_ns
            and all(marker.get(key) == value for key, value in expected.items()))


def write_marker(marker_path: Path,
                 file_path: Path,
                 **content):
    """A marker with the size and modification time of `file_path`, written atomically."""
    stat = file_path.stat()
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(marker_path, json.dumps({"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, **content},
                                              indent=2))


def download_file(url: str,
                  file_path: Path,
                  size: int,
                  stop_event: threading.Event | None = None,
                  n_attempts: int = 5):
    """Download a file and check its size. Data is written to a `.part` file first so that interrupted downloads are
    resumed with an HTTP range request instead of restarted. HTTP 403 and 429 raise ZenodoRefused at once (no retry);
    other errors are retried. Stops with DownloadStopped when `stop_event` is set (another download was refused)."""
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
                if stop_event is not None and stop_event.is_set():
                    raise DownloadStopped(file_path.name)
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
                            if stop_event is not None and stop_event.is_set():
                                raise DownloadStopped(file_path.name)
            n_bytes = part_path.stat().st_size
            if n_bytes != size:
                raise OSError(f"{file_path.name}: {n_bytes} of {size} bytes downloaded.")
            part_path.rename(file_path)
            print(f"Downloaded {file_path.name}.", flush=True)
            return
        except urllib.error.HTTPError as e:
            if e.code in REFUSED_HTTP_CODES:
                if stop_event is not None:
                    stop_event.set()  # before the error reaches the main thread, so that no other download starts
                raise ZenodoRefused(e.code, url) from None
            print(f"{file_path.name}: attempt {attempt}/{n_attempts} failed: {e!r}", flush=True)
            if attempt < n_attempts:
                time.sleep(60)
        except (OSError, http.client.HTTPException) as e:
            print(f"{file_path.name}: attempt {attempt}/{n_attempts} failed: {e!r}", flush=True)
            if attempt < n_attempts:
                time.sleep(60)
    raise RuntimeError(f"Failed to download {url} after {n_attempts} attempts.")


def verify_md5(zip_path: Path,
               md5: str):
    """Check a downloaded zip against its pinned MD5 (skipped if its `.verified` marker still matches); a mismatch
    deletes the zip and fails."""
    marker_path = zip_path.with_name(f"{zip_path.name}.verified")
    if marker_matches(marker_path, zip_path, md5=md5):
        return
    print(f"Checking the MD5 of {zip_path.name}...", flush=True)
    actual = file_md5(zip_path)
    if actual != md5:
        zip_path.unlink()
        marker_path.unlink(missing_ok=True)
        raise ValueError(f"{zip_path.name}: MD5 {actual}, pinned {md5}; the file was deleted (rerun to download it "
                         f"again; if it fails again, the Zenodo record changed: check it and update FILES).")
    write_marker(marker_path, zip_path, md5=md5, check="md5")


def zip_kind(name: str) -> str:
    return "cosmx" if name.startswith("cosmx_") else "xenium"


def member_selection(member_name: str, kind: str) -> tuple[bool, str]:
    """Whether a zip member is extracted, and why (needed, hidden, transcripts, polygons, images, not needed)."""
    parts = [part for part in PurePosixPath(member_name).parts if part not in ("/", ".")]
    name = parts[-1] if parts else ""
    if not name or any(part.startswith(".") or part == "__MACOSX" for part in parts):
        return False, "hidden"
    lower = name.lower()
    if lower.startswith("transcripts.") or "_tx_file" in lower:
        return False, "transcripts"
    if "polygons" in lower or lower.endswith("_boundaries.parquet") or lower.endswith("_boundaries.csv.gz"):
        return False, "polygons"
    if lower.endswith(IMAGE_SUFFIXES) or lower.startswith("morphology"):
        return False, "images"
    if (kind == "xenium" and name in XENIUM_MEMBERS) or (kind == "cosmx" and name.endswith(COSMX_MEMBER_SUFFIXES)):
        return True, "needed"
    return False, "not needed"


def member_marker_path(output_directory_path: Path, stem: str, name: str) -> Path:
    return output_directory_path / "markers" / stem / f"{name}.extracted"


def extract_members(zip_path: Path,
                    output_directory_path: Path,
                    md5: str) -> tuple[list, dict]:
    """Extract the needed members of a zip, flat, to extracted/<zip stem>/ (a file whose marker still matches is kept);
    zipfile checks each member's CRC-32 while it is read. Returns the extracted files (relative to the output
    directory, with member, size and CRC) and the skipped members by reason."""
    stem = zip_path.name.removesuffix(".zip")
    kind = zip_kind(zip_path.name)
    target_folder = output_directory_path / "extracted" / stem
    extracted, skipped, names = [], {}, set()
    with zipfile.ZipFile(zip_path) as zip_file:
        for info in zip_file.infolist():
            if info.is_dir():
                continue
            keep, reason = member_selection(info.filename, kind)
            if not keep:
                skipped.setdefault(reason, []).append(info.filename)
                continue
            name = PurePosixPath(info.filename).name
            if name in names:
                raise ValueError(f"{zip_path.name}: two members named {name}")
            names.add(name)
            target_path = target_folder / name
            marker_path = member_marker_path(output_directory_path, stem, name)
            expected = {"zip": zip_path.name, "zip_md5": md5, "member": info.filename, "crc": info.CRC}
            if not marker_matches(marker_path, target_path, **expected):
                print(f"Extracting {info.filename} ({info.file_size / 1e6:.1f} MB) from {zip_path.name}...", flush=True)
                target_folder.mkdir(parents=True, exist_ok=True)
                part_path = target_path.with_name(f".{name}.part")
                with zip_file.open(info) as source, open(part_path, "wb") as target:
                    shutil.copyfileobj(source, target, CHUNK_SIZE)
                part_path.replace(target_path)
                write_marker(marker_path, target_path, **expected)
            extracted.append({"path": str(target_path.relative_to(output_directory_path)), "member": info.filename,
                              "size": info.file_size, "crc": info.CRC})
    if not extracted:
        raise ValueError(f"{zip_path.name}: none of the needed files is in the zip (members: "
                         f"{sorted(name for names_ in skipped.values() for name in names_)[:20]})")
    return extracted, skipped


def zip_marker_path(output_directory_path: Path, name: str) -> Path:
    return output_directory_path / "markers" / f"{name.removesuffix('.zip')}.json"


def extraction_complete(output_directory_path: Path,
                        name: str,
                        md5: str) -> dict | None:
    """The zip's summary marker if its extraction is complete for the pinned MD5 (every extracted file with a matching
    marker), else None (also for a damaged marker: the zip is then checked and extracted again)."""
    marker_path = zip_marker_path(output_directory_path, name)
    if not marker_path.exists():
        return None
    marker = read_json_record(marker_path)
    if marker is None or marker.get("md5") != md5:
        return None
    stem = name.removesuffix(".zip")
    for entry in marker.get("extracted", []):
        file_path = output_directory_path / entry["path"]
        if not marker_matches(member_marker_path(output_directory_path, stem, file_path.name), file_path,
                              zip=name, zip_md5=md5, member=entry["member"], crc=entry["crc"]):
            return None
    return marker


def process_zip(file: tuple,
                output_directory_path: Path,
                delete_zips: bool,
                stop_event: threading.Event) -> dict:
    """Download one zip (unless its extraction is complete), check its MD5 and extract the needed files."""
    record_id, name, size, md5 = file
    if stop_event.is_set():
        raise DownloadStopped(name)
    zip_path = output_directory_path / "zips" / name
    record = {"record": record_id, "name": name, "url": ZENODO_URL.format(record=record_id, name=name), "size": size,
              "md5": md5, "kind": zip_kind(name), "zip_path": str(zip_path.relative_to(output_directory_path))}
    marker = extraction_complete(output_directory_path, name, md5)
    if marker is None:
        download_file(record["url"], zip_path, size, stop_event)
        verify_md5(zip_path, md5)
        extracted, skipped = extract_members(zip_path, output_directory_path, md5)
        marker = {"zip": name, "md5": md5, "md5_verified": True, "extracted": extracted,
                  "skipped_members": skipped,
                  "extracted_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
        write_text_atomic(zip_marker_path(output_directory_path, name), json.dumps(marker, indent=2))
        record["status"] = "downloaded and extracted"
    else:
        record["status"] = "already extracted"
    if delete_zips and zip_path.exists():
        zip_path.unlink()
        zip_path.with_name(f"{name}.verified").unlink(missing_ok=True)
        print(f"Deleted {zip_path} (extracted).", flush=True)
    record.update({"md5_verified": bool(marker.get("md5_verified")), "zip_kept": zip_path.exists(),
                   "extracted": [entry["path"] for entry in marker["extracted"]],
                   "skipped_members": marker.get("skipped_members", {})})
    print(f"{name}: {record['status']} ({len(record['extracted'])} files).", flush=True)
    return record


def selected_files(names: list | None,
                   skip_noseg_xenium: bool) -> list:
    """The FILES rows to process (`--files`, `--skip_noseg_xenium`)."""
    known = {file[1]: file for file in FILES}
    if names:
        unknown = sorted(set(names) - set(known))
        if unknown:
            raise ValueError(f"Unknown zips {unknown}; the pinned zips are {sorted(known)}.")
        files = [known[name] for name in names]
    else:
        files = list(FILES)
    return [file for file in files if not (skip_noseg_xenium and file[1] in NOSEG_XENIUM_ZIPS)]


def write_manifest(output_directory_path: Path,
                   records: list,
                   failures: list,
                   options: dict):
    """download_manifest.json, merged with the records of earlier runs (by zip name); a zip whose extraction is not
    complete now (failed, stopped, or an extracted file changed since) is listed under incomplete_files instead."""
    manifest_path = output_directory_path / "download_manifest.json"
    previous = read_json_record(manifest_path) if manifest_path.exists() else {}
    if previous is None:
        # Only the zips of this run are then listed; a rerun without --files lists the others again (already extracted)
        print(f"WARNING: {manifest_path} cannot be read: written again from this run's zips.", flush=True)
        previous = {}
    by_name = {record["name"]: record for record in previous.get("files", [])}
    by_name.update({record["name"]: record for record in records})
    pinned = {file[1]: file for file in FILES}
    failed_names = {failure["name"] for failure in failures}
    failed_names |= {name for name in by_name
                     if name not in pinned or extraction_complete(output_directory_path, name, pinned[name][3]) is None}
    manifest = {
        "download_date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "study": "Cervilla, Grases et al. A technical comparison of spatial transcriptomics platforms across six "
                 "cancer types. Genome Biol (2026). doi:10.1186/s13059-026-03937-y",
        "licence": "CC BY 4.0 (data); attribute the article and the Zenodo DOIs 10.5281/zenodo.17986017 and "
                   "10.5281/zenodo.18000256",
        "zenodo_records": ["https://zenodo.org/records/17986017", "https://zenodo.org/records/18000256"],
        "options": options,
        "files": sorted((record for name, record in by_name.items() if name not in failed_names),
                        key=lambda record: record["name"]),
        "incomplete_files": sorted(failed_names),
        "failed_files": failures,
    }
    write_text_atomic(manifest_path, json.dumps(manifest, indent=4, default=to_json))
    print(f"Saved the download manifest to {manifest_path}.", flush=True)


def download(args):
    output_directory_path = Path(args.output_directory_path)
    files = selected_files(args.files, args.skip_noseg_xenium)
    output_directory_path.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {len(files)} zips ({sum(file[2] for file in files) / 1e9:.2f} GB) to {output_directory_path} "
          f"with at most {args.max_parallel} parallel downloads.", flush=True)
    stop_event = threading.Event()
    records, failures, stopped, refused = [], [], [], None
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_parallel) as executor:
        futures = {executor.submit(process_zip, file, output_directory_path, args.delete_zips_after_extraction,
                                   stop_event): file for file in sorted(files, key=lambda file: file[2])}
        for future in concurrent.futures.as_completed(futures):
            name = futures[future][1]
            try:
                records.append(future.result())
            except ZenodoRefused as e:
                refused = refused or e
                stop_event.set()
                for other in futures:
                    other.cancel()
                print(f"STOPPED: {e}", flush=True)
            except (DownloadStopped, concurrent.futures.CancelledError):
                stopped.append(name)
            except Exception as e:  # noqa: BLE001 (reported below)
                failures.append({"name": name, "error": repr(e)})
                print(f"FAILED: {name}: {e!r}", flush=True)
    write_manifest(output_directory_path, records, failures,
                   {"files": args.files, "skip_noseg_xenium": args.skip_noseg_xenium,
                    "delete_zips_after_extraction": args.delete_zips_after_extraction,
                    "max_parallel": args.max_parallel})
    if refused is not None:
        print(f"Not finished: {sorted(stopped)}", flush=True)
        raise SystemExit(f"Zenodo refused (HTTP {refused.code}): rerun later")
    if failures:
        raise RuntimeError(f"{len(failures)} zips failed (see the manifest); rerun the script to resume them.")


# ---------------------------------------------------------------- --inspect

def readers():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cervilla_readers

    return cervilla_readers


def label_genes() -> list:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ablation" / "ablation_pipeline"))
    from cervilla_labels import LABEL_GENES

    return list(LABEL_GENES)


def inspect_zip(output_directory_path: Path, file: tuple) -> dict:
    """MD5 and members of a zip (from its markers once it is deleted)."""
    _, name, size, md5 = file
    zip_path = output_directory_path / "zips" / name
    marker_path = zip_marker_path(output_directory_path, name)
    result = {"zip_present": zip_path.exists(), "pinned_md5": md5, "pinned_size": size}
    if zip_path.exists():
        verified = zip_path.with_name(f"{name}.verified")
        result["md5"] = md5 if marker_matches(verified, zip_path, md5=md5) else file_md5(zip_path)
        result["md5_source"] = ".verified marker" if marker_matches(verified, zip_path, md5=md5) else "computed"
        with zipfile.ZipFile(zip_path) as zip_file:
            result["members"] = {info.filename: info.file_size for info in zip_file.infolist() if not info.is_dir()}
    elif read_json_record(marker_path) is not None:
        marker = read_json_record(marker_path)
        result["md5"] = marker.get("md5")
        result["md5_source"] = "extraction marker (zip deleted)"
        result["members"] = {entry["member"]: entry["size"] for entry in marker.get("extracted", [])}
        result["skipped_members"] = marker.get("skipped_members", {})
    elif marker_path.exists():
        result["md5"] = None
        result["md5_source"] = "zip deleted and its extraction marker damaged (rerun the download)"
    else:
        result["md5"] = None
        result["md5_source"] = "not downloaded"
    result["md5_ok"] = result["md5"] == md5
    return result


def inspect_xenium(folder: Path, name: str) -> tuple[dict, object]:
    """--inspect of one Xenium bundle; also returns the reader's AnnData."""
    import h5py
    import numpy as np
    import pyarrow.parquet as pq

    R = readers()
    with h5py.File(folder / "cell_feature_matrix.h5", "r") as f:
        barcodes = R._decode(f["matrix/barcodes"][:])
        barcodes_dtype = str(f["matrix/barcodes"].dtype)
    cell_id_type = str(pq.read_schema(folder / "cells.parquet").field("cell_id").type)
    cells_ids = R._decode(pq.read_table(folder / "cells.parquet", columns=["cell_id"]).column("cell_id").to_pylist())
    adata = R.read_xenium_bundle(folder)
    n_genes = np.asarray((adata.X > 0).sum(axis=1)).ravel()
    xy = np.asarray(adata.obsm["spatial_um"], dtype=np.float64)
    expected = next(design for prefix, design in sorted(EXPECTED_DESIGN_IDS.items(), key=lambda x: -len(x[0]))
                    if name.startswith(prefix))
    result = {"feature_types": adata.uns["xenium_feature_types"], "panel": adata.uns["xenium_panel"],
              "expected_design_id": expected, "design_id_ok": adata.uns["xenium_panel"]["design_id"] == expected,
              "n_genes": int(adata.n_vars), "n_cells": int(adata.n_obs),
              f"n_cells_with_{MIN_GENES}_genes": int((n_genes >= MIN_GENES).sum()),
              "median_genes_per_cell": float(np.median(n_genes)) if len(n_genes) else 0.0,
              "x_range_um": [float(xy[:, 0].min()), float(xy[:, 0].max())],
              "y_range_um": [float(xy[:, 1].min()), float(xy[:, 1].max())],
              "segmentation_method": ({str(k): int(v) for k, v in adata.obs["segmentation_method"].value_counts().items()}
                                      if "segmentation_method" in adata.obs else "absent"),
              "barcodes_dtype": barcodes_dtype, "cells_parquet_cell_id_type": cell_id_type,
              "barcodes_equal_cells_parquet_ids": bool(len(barcodes) == len(cells_ids)
                                                        and set(barcodes) == set(cells_ids))}
    return result, adata


def px_to_mm(obs, coordinate_source: str, slide: str, problems: list) -> dict:
    """The global px -> slide mm relation of a CosMx slide. With both coordinate types: per axis the slope (expected
    EXPECTED_COSMX_UM_PER_PX_SLOPE; a slope off by > 1 % is a problem) and the intercept (median of mm - slope x px; the
    reader uses the slide mm, so it is informational). With global px only, the reader puts slide mm = px x 0.12028 um
    with zero offset, which the absolute mm thresholds of the tumour rules depend on: a problem to review."""
    import numpy as np

    has_px = "CenterX_global_px" in obs and "CenterY_global_px" in obs
    if has_px and coordinate_source == "x_slide_mm/y_slide_mm":
        slopes, intercepts = [], []
        for axis in ("x", "y"):
            px = obs[f"Center{axis.upper()}_global_px"].to_numpy(dtype=np.float64)
            mm = obs[f"{axis}_slide_mm"].to_numpy(dtype=np.float64)
            slope = float(np.polyfit(px, mm, 1)[0])
            slopes.append(slope)
            intercepts.append(float(np.median(mm - slope * px)))
        ok = bool(all(abs(slope / EXPECTED_COSMX_UM_PER_PX_SLOPE - 1) < 0.01 for slope in slopes))
        if not ok:
            problems.append(f"{slide}: px -> mm slope {slopes} differs from the expected {EXPECTED_COSMX_UM_PER_PX_SLOPE}"
                            f" by more than 1 % (the reader uses x/y_slide_mm; check the pixel size)")
        return {"px_to_mm_slope": slopes, "px_to_mm_intercept_mm": intercepts, "px_to_mm_slope_ok": ok}
    if has_px:
        problems.append(f"{slide}: no x/y_slide_mm in the metadata: the tumour rules read global px x 0.12028 um with "
                        f"zero offset (unverified): check the FOV table against the tumour blocks")
        return {"px_to_mm_slope": "not computable (no x/y_slide_mm: slide mm = global px x 0.12028 um, zero offset)",
                "px_to_mm_intercept_mm": None, "px_to_mm_slope_ok": None}
    return {"px_to_mm_slope": "not computable (no global px: the slide mm are used)", "px_to_mm_intercept_mm": None,
            "px_to_mm_slope_ok": None}


def inspect_cosmx(folder: Path, slide: str, problems: list) -> tuple[dict, object, object]:
    """--inspect of one CosMx slide; also returns the reader's AnnData (with tumour and duplicate columns) and the FOV
    table."""
    import numpy as np
    import pandas as pd

    R = readers()
    adata = R.read_cosmx_slide(folder, slide)
    obs = adata.obs
    columns = adata.uns["cosmx_columns"]
    result = {"columns": columns, "n_cells": int(adata.n_obs), "n_cell_id_0_rows": columns["n_cell_id_0_rows"],
              "coordinate_source": columns["coordinate_source"],
              **px_to_mm(obs, columns["coordinate_source"], slide, problems),
              # The reference of the authors' CosMx shift per tumour (the shared area): every cell of the slide that
              # satisfies the tumour's rule, before the deduplication (alignment_cosmx_xenium.R filter_cosmx)
              "rule_minima": R.cosmx_rule_minima(obs, slide)}
    tumour, table = R.assign_cosmx_tumours(obs, slide)
    adata.obs["tumour"] = tumour.to_numpy()
    result["fovs_per_tumour"] = {str(k): int(v) for k, v in table["tumour"].value_counts().items()}
    result["cells_per_tumour"] = {str(k): int(v) for k, v in adata.obs["tumour"].value_counts().items()}
    for t, n in result["fovs_per_tumour"].items():
        if t in DESIGN_TUMOURS and not EXPECTED_FOVS_PER_TUMOUR[0] <= n <= EXPECTED_FOVS_PER_TUMOUR[1]:
            problems.append(f"{slide}: {n} FOVs assigned to {t} (expected {EXPECTED_FOVS_PER_TUMOUR[0]}-"
                            f"{EXPECTED_FOVS_PER_TUMOUR[1]})")
    fov_problems = table[table["problem"].notna()]
    result["fov_problems"] = {str(row["fov"]): row["problem"] for _, row in fov_problems.iterrows()}
    for _, row in fov_problems.iterrows():
        problems.append(f"{slide}: FOV {row['fov']}: {row['problem']} (review cosmx_fov_table.tsv; overrides: "
                        f"prepare_cervilla_data.py --cosmx_fov_overrides)")
    fov_notes = table[table["note"].notna()]
    result["fov_notes"] = {str(row["fov"]): row["note"] for _, row in fov_notes.iterrows()}
    for _, row in fov_notes.iterrows():
        problems.append(f"{slide}: FOV {row['fov']}: assigned to {row['tumour']}, {row['note']} (not blocking; an "
                        f"override can change it)")
    totals = np.asarray(adata.X.sum(axis=1)).ravel()
    drop, n_pairs = R.cross_fov_duplicates(np.asarray(adata.obsm["spatial_um"], dtype=np.float64),
                                           obs["fov"].to_numpy(), totals)
    adata.obs["duplicate"] = drop
    result["cross_fov_duplicate_pairs"] = int(n_pairs)
    result["cross_fov_duplicates_dropped"] = int(drop.sum())
    if "CenterX_local_px" in obs:
        result["fov_edge_share"] = float(R.fov_edge_flags(obs).mean())
    else:
        result["fov_edge_share"] = "not computable (no local px)"
        problems.append(f"{slide}: no CenterX/Y_local_px: fov_edge cannot be set")
    try:
        positions = pd.read_csv(R.cosmx_slide_file(folder, slide, "fov_positions_file"))
        result["fov_positions"] = {"n_rows": int(len(positions)), "columns": [str(c) for c in positions.columns]}
    except FileNotFoundError as e:
        result["fov_positions"] = f"missing ({e})"
    return result, adata, table


def gene_report(var_names: list, gene_map: dict | None, token_dict: dict | None, tie_break: dict | None,
                all_label_genes: list) -> dict:
    """Genes of a section: mapped to Ensembl ids, in the token dictionary, with a finite tie_break_mean, label genes."""
    import math

    result = {"n_genes": len(var_names)}
    if gene_map is None:
        return {**result, "mapped": "no gene map"}
    mapped = [g for g in var_names if g in gene_map]
    result["n_mapped"] = len(mapped)
    result["unmapped_examples"] = sorted(set(var_names) - set(mapped))[:30]
    if token_dict is not None:
        result["n_in_token_dictionary"] = int(sum(gene_map[g] in token_dict for g in mapped))
    if tie_break is not None:
        finite = [g for g in mapped if isinstance(tie_break.get(gene_map[g]), float)
                  and math.isfinite(tie_break[gene_map[g]])]
        result["n_with_finite_tie_break_mean"] = len(finite)
        result["mapped_without_finite_tie_break_mean"] = sorted(set(mapped) - set(finite))[:30]
    present = [g for g in all_label_genes if g in set(mapped)]
    result["n_label_genes"] = len(present)
    result["missing_label_genes"] = sorted(set(all_label_genes) - set(present))
    return result


def corpus_cosmx_ranges(corpus_silver_folder_path: Path) -> dict:
    """obsm['spatial'] ranges of the corpus CosMx silver files (chl59, chc61): the corpus convention for CosMx."""
    import anndata as ad
    import numpy as np

    results = {}
    if not corpus_silver_folder_path.is_dir():
        return {"error": f"{corpus_silver_folder_path} does not exist"}
    for folder in sorted(corpus_silver_folder_path.iterdir()):
        if not (folder.is_dir() and folder.name.startswith(CORPUS_COSMX_SILVER_PREFIXES)):
            continue
        for file_path in sorted(folder.glob("*.h5ad"))[:20]:
            try:
                adata = ad.read_h5ad(file_path, backed="r")
                xy = np.asarray(adata.obsm["spatial"], dtype=np.float64)
                results[str(file_path)] = {"n_obs": int(adata.n_obs), "x_range": [float(xy[:, 0].min()),
                                                                                  float(xy[:, 0].max())],
                                           "y_range": [float(xy[:, 1].min()), float(xy[:, 1].max())]}
                adata.file.close()
            except Exception as e:  # noqa: BLE001 (informational)
                results[str(file_path)] = {"error": repr(e)}
    return results or {"error": f"no chl59*/chc61* folders in {corpus_silver_folder_path}"}


def load_reference(file_path: Path | None, kind: str, problems: list):
    """The gene map / token dictionary (pickles) or the tie_break_mean of the norm factors (None if unavailable)."""
    import pickle

    import pandas as pd

    if file_path is None or not Path(file_path).exists():
        problems.append(f"{kind}: {file_path} does not exist; its gene checks are skipped")
        return None
    if kind == "norm factors":
        factors = pd.read_csv(file_path)
        values = pd.to_numeric(factors.get("tie_break_mean"), errors="coerce")
        return dict(zip(factors["gene_id"].astype(str), values.astype(float)))
    with open(file_path, "rb") as f:
        return pickle.load(f)


def inspect(args):
    """--inspect: read-only report of the extracted files (module docstring)."""
    import numpy as np
    import pandas as pd

    output_directory_path = Path(args.output_directory_path)
    inspect_folder = output_directory_path / "inspect"
    inspect_folder.mkdir(parents=True, exist_ok=True)
    R = readers()
    problems = []
    report = {"created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
              "bronze": str(output_directory_path), "zips": {}, "xenium": {}, "cosmx": {}, "genes": {},
              "shared_area": {}, "corpus_cosmx_silver": {}, "problems": problems}
    gene_map = load_reference(args.gene_mapping_dict_file_path, "gene map", problems)
    token_dict = load_reference(args.token_dictionary_file_path, "token dictionary", problems)
    tie_break = load_reference(args.norm_factor_file_path, "norm factors", problems)
    all_label_genes = label_genes()
    ucc = ([line.strip() for line in open(args.ucc_list_file_path) if line.strip()]
           if args.ucc_list_file_path else None)
    xmt1_xy, cosmx_cells, fov_tables = {}, {}, []
    for file in FILES:
        name = file[1]
        stem = name.removesuffix(".zip")
        report["zips"][name] = inspect_zip(output_directory_path, file)
        if not report["zips"][name]["md5_ok"] and report["zips"][name]["md5"] is not None:
            problems.append(f"{name}: MD5 {report['zips'][name]['md5']} is not the pinned {file[3]}")
        elif report["zips"][name]["md5"] is None and report["zips"][name]["md5_source"] != "not downloaded":
            problems.append(f"{name}: {report['zips'][name]['md5_source']}")
        folder = output_directory_path / "extracted" / stem
        if not folder.is_dir():
            problems.append(f"{name}: not extracted ({folder} missing)")
            continue
        try:
            if zip_kind(name) == "xenium":
                result, adata = inspect_xenium(folder, name)
                report["xenium"][stem] = result
                if not result["design_id_ok"]:
                    problems.append(f"{stem}: panel {result['panel']['design_id']}, expected "
                                    f"{result['expected_design_id']}")
                if not result["barcodes_equal_cells_parquet_ids"]:
                    problems.append(f"{stem}: the matrix barcodes are not the cells.parquet ids")
                report["genes"][stem] = gene_report(list(adata.var_names), gene_map, token_dict, tie_break,
                                                    all_label_genes)
                if name in NOSEG_XENIUM_ZIPS:
                    xmt1_xy[stem.split("_", 1)[1]] = np.asarray(adata.obsm["spatial_um"], dtype=np.float64)
            else:
                slide = stem.split("_", 1)[1]
                result, adata, table = inspect_cosmx(folder, slide, problems)
                report["cosmx"][slide] = result
                fov_tables.append(table)
                genes = report["genes"][stem] = gene_report(list(adata.var_names), gene_map, token_dict, tie_break,
                                                            all_label_genes)
                genes["n_gene_columns"] = int(adata.n_vars)
                genes["gene_columns_expected"] = EXPECTED_COSMX_GENES
                if ucc is not None:
                    genes["ucc_list"] = {"n": len(ucc), "not_in_columns": sorted(set(ucc) - set(adata.var_names)),
                                         "not_in_list": sorted(set(adata.var_names) - set(ucc))}
                if adata.n_vars != EXPECTED_COSMX_GENES:
                    problems.append(f"{slide}: {adata.n_vars} gene columns (expected {EXPECTED_COSMX_GENES}, the UCC "
                                    f"list)")
                keep = ~adata.obs["duplicate"].to_numpy()
                for tumour in DESIGN_TUMOURS:
                    cells = keep & (adata.obs["tumour"].to_numpy() == tumour)
                    if cells.any():
                        cosmx_cells[tumour] = (adata.obs.loc[cells, ["x_slide_mm", "y_slide_mm"]]
                                               .to_numpy(dtype=np.float64), adata.obs.loc[cells, "fov"].to_numpy(),
                                               result["rule_minima"][tumour]["min_mm"])
            del adata
        except Exception as e:  # noqa: BLE001 (informational; reported)
            problems.append(f"{name}: inspection failed: {e!r}")
    common = [g for g in all_label_genes if all(g not in entry.get("missing_label_genes", all_label_genes)
                                                for entry in report["genes"].values())]
    report["label_genes_in_every_section"] = {"n": len(common), "of": len(all_label_genes),
                                              "missing": sorted(set(all_label_genes) - set(common))}
    for tumour in DESIGN_TUMOURS:
        if tumour in xmt1_xy and tumour in cosmx_cells:
            # The authors' transform as in prepare_cervilla_data.py: the CosMx shift relative to the tumour's rule
            # minimum (never None here: a FOV takes a tumour only if its cells satisfy the rule), the FOV boxes from the
            # tumour's FOV cells
            slide_mm, fov, reference = cosmx_cells[tumour]
            xenium_fov = R.xenium_in_cosmx_fovs(xmt1_xy[tumour], slide_mm, fov, tumour, reference)
            report["shared_area"][tumour] = {**R.shared_area(xenium_fov, fov)["qc"],
                                             **R.shared_area_reference(slide_mm, reference)}
            if not report["shared_area"][tumour]["pass"]:
                problems.append(f"shared area {tumour}: alignment QC fails ({report['shared_area'][tumour]})")
        else:
            report["shared_area"][tumour] = "not computable (xmt1 or CosMx cells missing)"
    report["corpus_cosmx_silver"] = corpus_cosmx_ranges(Path(args.corpus_silver_folder_path))
    if fov_tables:
        table = pd.concat(fov_tables, ignore_index=True)
        write_text_atomic(inspect_folder / "cosmx_fov_table.tsv", table.to_csv(sep="\t", index=False))
    write_text_atomic(inspect_folder / "inspect_report.txt", report_text(report))
    write_text_atomic(inspect_folder / "inspect_report.json", json.dumps(report, indent=2, default=to_json))
    print(report_text(report), flush=True)
    print(f"Wrote {inspect_folder / 'inspect_report.json'}, inspect_report.txt and cosmx_fov_table.tsv.", flush=True)


def report_text(report: dict) -> str:
    """The human-readable --inspect report."""
    lines = [f"Cervilla bronze inspection of {report['bronze']} ({report['created']})", "", "== Zips"]
    for name, entry in report["zips"].items():
        lines.append(f"{name}: md5 {'OK' if entry['md5_ok'] else 'NOT OK'} ({entry['md5_source']}); "
                     f"{len(entry.get('members', {}))} members; zip {'kept' if entry['zip_present'] else 'absent'}")
    lines += ["", "== Xenium sections"]
    for stem, entry in report["xenium"].items():
        lines.append(f"{stem}: panel {entry['panel']['design_id']} (expected {entry['expected_design_id']}), "
                     f"{entry['n_genes']} genes; {entry['n_cells']} cells, {entry[f'n_cells_with_{MIN_GENES}_genes']} "
                     f"with >= {MIN_GENES} genes, median {entry['median_genes_per_cell']} genes; x "
                     f"{entry['x_range_um']} um, y {entry['y_range_um']} um; segmentation {entry['segmentation_method']}"
                     f"; feature types {entry['feature_types']}; cell ids: barcodes {entry['barcodes_dtype']}, "
                     f"cells.parquet {entry['cells_parquet_cell_id_type']}, equal: "
                     f"{entry['barcodes_equal_cells_parquet_ids']}")
    lines += ["", "== CosMx slides"]
    for slide, entry in report["cosmx"].items():
        columns = entry["columns"]
        lines.append(f"{slide}: {entry['n_cells']} cells; {columns['expression_columns']} expression columns "
                     f"({columns['genes']} genes, negative probes {len(columns['negative_probes'])}, system controls "
                     f"{len(columns['system_controls'])}, combined names {columns['combined_gene_names']}); "
                     f"{entry['n_cell_id_0_rows']} cell_ID 0 rows; coordinates {entry['coordinate_source']}; px -> mm "
                     f"slope {entry['px_to_mm_slope']} (expected {EXPECTED_COSMX_UM_PER_PX_SLOPE}), intercept "
                     f"{entry['px_to_mm_intercept_mm']} mm; FOVs per tumour "
                     f"{entry['fovs_per_tumour']} (expected {EXPECTED_FOVS_PER_TUMOUR[0]}-"
                     f"{EXPECTED_FOVS_PER_TUMOUR[1]}); cells per tumour {entry['cells_per_tumour']}; FOV problems "
                     f"{entry['fov_problems'] or 'none'}; FOVs to review {entry['fov_notes'] or 'none'}; rule minima "
                     f"(reference of the CosMx shift) {entry['rule_minima']}; cross-FOV duplicates "
                     f"{entry['cross_fov_duplicates_dropped']} ({entry['cross_fov_duplicate_pairs']} pairs); fov_edge "
                     f"share {entry['fov_edge_share']}; id columns: exprMat {columns['expression_id_columns']}, "
                     f"metadata {columns['metadata_id_columns']}; metadata columns {columns['metadata_columns']}; fov "
                     f"positions {entry['fov_positions']}")
    lines += ["", "== Genes"]
    for stem, entry in report["genes"].items():
        lines.append(f"{stem}: {json.dumps(entry, default=to_json)}")
    lines.append(f"label genes in every section: {report.get('label_genes_in_every_section')}")
    lines += ["", "== Shared area (xmt1 vs CosMx, rule R1-d)"]
    for tumour, entry in report["shared_area"].items():
        lines.append(f"{tumour}: {entry}")
    lines += ["", "== Corpus CosMx silver files (obsm['spatial'], global px expected)"]
    for file_path, entry in report["corpus_cosmx_silver"].items():
        lines.append(f"{file_path}: {entry}")
    lines += ["", "== Problems"] + ([f"- {problem}" for problem in report["problems"]] or ["none"])
    return "\n".join(lines) + "\n"


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Processing command line arguments...')
    parser.add_argument('--output_directory_path',
                        type=str,
                        default="/nfs/team361/sb75/DATASETS/bronze/cervilla_platforms",
                        help='Bronze directory path to download the Cervilla et al. data to.')
    parser.add_argument('--skip_noseg_xenium',
                        action='store_true',
                        help='Leave out the 2023 Xenium Multi-Tissue zips without multimodal segmentation (4.6 GB).')
    parser.add_argument('--delete_zips_after_extraction',
                        action='store_true',
                        help='Delete each zip once its MD5 is checked and its files are extracted (default: keep).')
    parser.add_argument('--max_parallel',
                        type=int,
                        choices=list(range(1, MAX_PARALLEL + 1)),
                        default=MAX_PARALLEL,
                        help=f'Parallel downloads (at most {MAX_PARALLEL}: Zenodo throttles more).')
    parser.add_argument('--inspect',
                        action='store_true',
                        help='Only inspect the extracted files (no download) and write inspect/inspect_report.*.')
    parser.add_argument('--files',
                        type=str,
                        nargs='+',
                        default=None,
                        help='Only these zips (names as in FILES).')
    parser.add_argument('--gene_mapping_dict_file_path',
                        type=str,
                        default="/lustre/scratch126/cellgen/lotfollahi/DATASETS/genes/"
                                "homo_sapiens_gene_name_to_ensembl_id_dict.pkl",
                        help='--inspect: gene symbol to Ensembl id dictionary of the TERRA corpus.')
    parser.add_argument('--token_dictionary_file_path',
                        type=str,
                        default="/lustre/scratch126/cellgen/lotfollahi/DATASETS/tokenizer/"
                                "token_dictionary_homo_sapiens.pkl",
                        help='--inspect: human token dictionary.')
    parser.add_argument('--norm_factor_file_path',
                        type=str,
                        default="/nfs/team361/sb75/terra-reproducibility/artifacts/data/hst_corpus_110m/"
                                "hst_corpus_110m_train_norm_factors.csv",
                        help='--inspect: norm factors of the corpus training split (tie_break_mean).')
    parser.add_argument('--corpus_silver_folder_path',
                        type=str,
                        default="/lustre/scratch126/cellgen/lotfollahi/DATASETS/silver",
                        help='--inspect: silver folder with the corpus CosMx datasets (chl59, chc61).')
    parser.add_argument('--ucc_list_file_path',
                        type=str,
                        default=None,
                        help='--inspect: optional list of the CosMx UCC gene names (one per line).')
    args = parser.parse_args()

    if args.inspect:
        inspect(args)
    else:
        download(args)
