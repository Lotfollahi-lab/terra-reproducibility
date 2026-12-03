"""End-to-end tests of download_vannan_lung_data.py and download_breast_addon_data.py against a local HTTP server
with range support that serves a synthetic GEO tree, synthetic 10x zips and synthetic Zenodo files.

Offline: nothing is downloaded from the internet. Needs numpy, pandas, h5py and scipy (the terra venv has them).

Usage:
```bash
python test_label_downloaders.py                      # scratch files in a new temporary folder
python test_label_downloaders.py <scratch folder> [<folder with the two download scripts>]
```
"""

import contextlib
import functools
import gzip
import hashlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
import threading
import types
import zipfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="test_label_downloaders_")).resolve()
SCRIPTS = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).parent).resolve()
RNG = np.random.default_rng(0)
N_PASS = 0


def check(condition, message):
    global N_PASS
    if not condition:
        raise AssertionError(message)
    N_PASS += 1
    print(f"PASS {message}")


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.time = types.SimpleNamespace(sleep=lambda seconds: None)  # no waiting between retries
    return module


# ---------------------------------------------------------------- HTTP server with range requests and fault injection
class Handler(SimpleHTTPRequestHandler):
    requests = []     # (path, status, n_bytes)
    cut_once = {}     # path -> number of bytes after which the first full response is cut

    def log_message(self, *args):
        pass

    def do_GET(self):
        local_path = self.translate_path(self.path)
        if not os.path.isfile(local_path):
            Handler.requests.append((self.path, 404, 0))
            self.send_error(404)
            return
        size = os.path.getsize(local_path)
        start, end, status = 0, size - 1, 200
        if "Range" in self.headers:
            first, last = self.headers["Range"].split("=", 1)[1].split("-")
            start, end, status = int(first), min(int(last), size - 1) if last else size - 1, 206
        cut = Handler.cut_once.pop(self.path, None) if status == 200 else None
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
                chunk = f.read(min(1 << 20, remaining))
                self.wfile.write(chunk)
                remaining -= len(chunk)
                n_sent += len(chunk)
        Handler.requests.append((self.path, status, n_sent))
        if cut is not None:
            self.close_connection = True


def start_server(directory):
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(directory)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


# ---------------------------------------------------------------- synthetic Xenium data
OTHER_GENES = [f"GENE{i:02d}" for i in range(1, 11)]
CONTROLS = ["NegControlProbe_00001", "NegControlCodeword_0500", "UnassignedCodeword_0001"]


def xenium_id(i):
    letters = ""
    for _ in range(8):
        letters = chr(ord("a") + i % 16) + letters
        i //= 16
    return f"{letters}-1"


def make_cells(n, first_id, x_offset):
    return pd.DataFrame({"cell_id": [xenium_id(first_id + i) for i in range(n)],
                         "x_centroid": RNG.uniform(0, 2000, n) + x_offset,
                         "y_centroid": RNG.uniform(0, 2000, n)})


def make_transcripts(cells, genes, prefix=None, sample=None, old_name=None, tma5=False):
    """Transcripts of cells (Poisson counts with gene-specific rates), plus low-quality, unassigned and control
    transcripts. Returns the table and the per-cell counts (qv >= 20, assigned, genes only)."""
    rates = {gene: 0.3 + 0.07 * i for i, gene in enumerate(genes)}
    rows = []
    counts = {}
    for cell_id in cells["cell_id"]:
        for gene in genes:
            n = RNG.poisson(rates[gene])
            if n:
                counts[(cell_id, gene)] = n
                rows += [(cell_id, gene, 40.0)] * n
        if RNG.random() < 0.3:
            rows.append((cell_id, genes[0], 10.0))                 # low quality: not counted
            rows.append((cell_id, CONTROLS[0], 40.0))              # control probe: not counted
    rows += [("UNASSIGNED", gene, 40.0) for gene in genes[:5]]     # unassigned: not counted
    table = pd.DataFrame(rows, columns=["cell_id", "feature_name", "qv"])
    table.insert(0, "transcript_id", np.arange(len(table)) + 281487861613759)
    table.insert(2, "overlaps_nucleus", RNG.integers(0, 2, len(table)))
    table["x_location"], table["y_location"], table["z_location"] = 1.0, 2.0, 3.0
    table["fov_name"], table["nucleus_distance"] = "A1", 0.5
    table = table[["transcript_id", "cell_id", "overlaps_nucleus", "feature_name", "x_location", "y_location",
                   "z_location", "qv", "fov_name", "nucleus_distance"]]
    if prefix is not None:  # format of the TMA5 and shared-output files
        table["cell_id"] = prefix + "_" + table["cell_id"]
        table["transcript_id"] = prefix + "_" + table["transcript_id"].astype(str)
        table.insert(0, "old_sample_name", old_name)
        table.insert(0, "sample", sample)
        if tma5:
            table["codeword_index"] = 7
    return table, counts


def write_matrix(path, cells, counts, genes, swap=None):
    """10x cell_feature_matrix.h5 (CSC, features x cells); with `swap` (old -> corrected names), each feature named
    `old` holds the counts of its corrected partner, as before the authors' correction."""
    features = list(genes) + CONTROLS
    data, indices, indptr = [], [], [0]
    for cell_id in cells["cell_id"]:
        for j, feature in enumerate(features):
            source = swap.get(feature, feature) if swap else feature
            n = counts.get((cell_id, source), 0)
            if n:
                data.append(n)
                indices.append(j)
        indptr.append(len(data))
    with h5py.File(path, "w") as f:
        group = f.create_group("matrix")
        group["data"] = np.array(data, dtype=np.uint32)
        group["indices"] = np.array(indices, dtype=np.int64)
        group["indptr"] = np.array(indptr, dtype=np.int64)
        group["shape"] = np.array([len(features), len(cells)], dtype=np.int32)
        group["barcodes"] = np.array(cells["cell_id"].astype(str), dtype="S")
        feature_group = group.create_group("features")
        feature_group["name"] = np.array(features, dtype="S")
        feature_group["id"] = np.array(features, dtype="S")
        feature_group["feature_type"] = np.array(["Gene Expression"] * len(genes) + ["Negative Control Probe"] * 3,
                                                 dtype="S")


def write_csv_gz(table, path):
    with gzip.open(path, "wt") as f:
        table.to_csv(f, index=False)


def write_output_folder(folder, cells, counts, genes, swap=None):
    folder.mkdir(parents=True, exist_ok=True)
    write_csv_gz(cells.assign(transcript_counts=1, cell_area=10.0), folder / "cells.csv.gz")
    write_matrix(folder / "cell_feature_matrix.h5", cells, counts, genes, swap)
    (folder / "gene_panel.json").write_text(json.dumps({"genes": genes}))
    (folder / "experiment.xenium").write_text(json.dumps({"analysis_sw_version": "xenium-1.3.0"}))
    (folder / "metrics_summary.csv").write_text("num_cells\n%d\n" % len(cells))
    (folder / "morphology.ome.tif").write_bytes(RNG.bytes(300_000))   # not extracted
    (folder / "transcripts.parquet").write_bytes(RNG.bytes(10_000))   # not extracted


def tar_gz(source_folder, archive_path, arcname, extra_members=()):
    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(source_folder, arcname=arcname)
        for name, content in extra_members:
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))


# ---------------------------------------------------------------- lung: synthetic GEO tree
SAMPLES_PER_TMA = {1: ["VUHD116A", "VUILD102LA", "VUILD102MA"],
                   2: ["VUHD095", "VUILD104MA1", "VUILD104MA2", "VUILD105MA1", "VUILD48LA1"],
                   5: ["TILD028LA", "TILD117MA2"]}
# annotation (pre-publication) name -> GEO sample; the LF/MF labels do not follow the GEO names
TRUTH = {"VUHD116A": "VUHD116A", "VUILD102LF": "VUILD102MA", "VUILD102MF": "VUILD102LA", "VUHD095": "VUHD095",
         "VUILD104LF": "VUILD104MA1", "VUILD104MF": "VUILD104MA2", "VUILD105LF": "VUILD105MA1",
         "VUILD48LF": "VUILD48LA1", "TILD028MF": "TILD028LA", "TILD117MFB": "TILD117MA2"}
OLD_NAME = {geo: old for old, geo in TRUTH.items()}


def build_geo(lung, geo_root, swap_vuhd095=False):
    genes = sorted(lung.GENE_NAME_CORRECTIONS) + OTHER_GENES
    shutil.rmtree(geo_root, ignore_errors=True)
    series = geo_root / "series" / "suppl"
    series.mkdir(parents=True)
    work = geo_root.parent / "work"
    shutil.rmtree(work, ignore_errors=True)
    shared_samples = lung.SHARED_OUTPUT_SAMPLES
    gsms = {sample: f"GSM90000{i:02d}" for i, sample in
            enumerate([s for tma in SAMPLES_PER_TMA for s in SAMPLES_PER_TMA[tma]], start=10)}
    filelist = ["#Archive/File\tName\tTime\tSize\tType", "Archive\tGSE250346_RAW.tar\t06/20/2025 16:39:36\t1\tTAR"]
    sample_cells, expected_cells_with_transcripts = {}, {}
    shared_tables, shared_counts, tma5_tables, tma5_counts = [], {}, [], {}
    next_shared_id = next_tma5_id = 0

    def add_sample_file(gsm, name, content):
        folder = geo_root / "samples" / f"{gsm[:-3]}nnn" / gsm / "suppl"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(content)
        filelist.append(f"File\t{name}\t06/03/2025 21:51:12\t{len(content)}\tTAR")

    for tma, samples in SAMPLES_PER_TMA.items():
        for k, sample in enumerate(samples):
            gsm = gsms[sample]
            # never downloaded: listed but not served (a request for them would be a 404)
            filelist.append(f"File\t{gsm}_{sample}_50_embeddings.npy.gz\t04/10/2025 12:09:42\t2143166449\tNPY")
            filelist.append(f"File\t{gsm}_{sample}_node_meta.csv.gz\t04/10/2025 12:07:39\t335704881\tCSV")
            filelist.append(f"File\t{gsm}_{sample}_registered_HE.tif.gz\t04/09/2025 12:36:23\t629226279\tTIFF")
            n = 200 + 20 * k
            if sample in shared_samples:
                cells = make_cells(n, next_shared_id, x_offset=3000 * shared_samples.index(sample))
                next_shared_id += n
                table, counts = make_transcripts(cells, genes, prefix=sample, sample=sample, old_name=OLD_NAME[sample])
                shared_tables.append(cells)
                shared_counts.update(counts)
                buffer = io.BytesIO()
                with gzip.GzipFile(fileobj=buffer, mode="wb") as f:
                    f.write(table.to_csv(index=False).encode())
                add_sample_file(gsm, f"{gsm}_output-XETG00048__0003789__{sample}__20230308__003731_transcripts.csv.gz",
                                buffer.getvalue())
            elif tma == 5:
                cells = make_cells(n, next_tma5_id, x_offset=3000 * k)
                next_tma5_id += n
                table, counts = make_transcripts(cells, genes, prefix=sample, sample=sample, old_name=OLD_NAME[sample],
                                                 tma5=True)
                tma5_tables.append(cells)
                tma5_counts.update(counts)
                buffer = io.BytesIO()
                with gzip.GzipFile(fileobj=buffer, mode="wb") as f:
                    f.write(table.to_csv(index=False).encode())
                add_sample_file(gsm, f"{gsm}_{sample}_transcripts.csv.gz", buffer.getvalue())
            else:
                cells = make_cells(n, 0, x_offset=0)   # ids repeat between per-sample outputs
                table, counts = make_transcripts(cells, genes)
                folder_name = f"output-XETG00048__0003817__{sample}__20230308__003731"
                swap = lung.GENE_NAME_CORRECTIONS if (swap_vuhd095 and sample == "VUHD095") else None
                write_output_folder(work / folder_name, cells, counts, genes, swap)
                archive = work / f"{gsm}_{folder_name}.tar.gz"
                tar_gz(work / folder_name, archive, folder_name)
                add_sample_file(gsm, archive.name, archive.read_bytes())
                buffer = io.BytesIO()
                with gzip.GzipFile(fileobj=buffer, mode="wb") as f:
                    f.write(table.to_csv(index=False).encode())
                add_sample_file(gsm, f"{gsm}_{folder_name}_transcripts.csv.gz", buffer.getvalue())
            sample_cells[sample] = cells
            assigned = table["cell_id"].astype(str)
            expected_cells_with_transcripts[sample] = assigned[~assigned.str.endswith("UNASSIGNED")].nunique()

    # shared output (folder named with the pre-publication names) and TMA5 output
    shared_cells = pd.concat(shared_tables, ignore_index=True)
    shared_folder = "output-XETG00048__0003789__VUILD104MFVUILD48LFVUILD105LF__20230308__003731"
    write_output_folder(work / shared_folder, shared_cells, shared_counts, genes)
    tar_gz(work / shared_folder, series / lung.SHARED_OUTPUT, shared_folder)
    write_csv_gz(pd.DataFrame({"cell_id": shared_cells["cell_id"]}),
                 series / lung.SHARED_OUTPUT.replace(".tar.gz", "_transcripts.csv.gz"))
    tma5_cells = pd.concat(tma5_tables, ignore_index=True)
    tma5_folder = "output-XETG00099__0099999__IPFTMA5__20240101__000000"
    write_output_folder(work / tma5_folder, tma5_cells, tma5_counts, genes)
    tar_gz(work / tma5_folder, series / lung.TMA5_OUTPUT, tma5_folder,
           extra_members=[("._resource_fork", b"x"), ("loose_top_level_file.txt", b"y")])

    # annotations: pre-publication names, a misspelled type, a few cells in two region types, a .DS_Store
    rows = []
    for old, geo in TRUTH.items():
        cells = sample_cells[geo]
        chosen = cells.sample(frac=0.6, random_state=1)
        for i, (_, cell) in enumerate(chosen.iterrows()):
            region_type = ["fibrosis", "normal_alveoli", "epithelial_detatchment", "TLS"][i % 4]
            base = {"sample": old, "full_cell_id": f"{old}_{cell['cell_id']}", "cell_id": cell["cell_id"],
                    "x_centroid": cell["x_centroid"] + 0.01, "y_centroid": cell["y_centroid"] - 0.01,
                    "CNiche": "C1", "TNiche": "T1", "final_CT": "AT1", "final_lineage": "Epithelial",
                    "final_sublineage": "Alveolar", "tma": f"TMA{lung.SAMPLE_TMAS[geo]}"}
            rows.append({**base, "annotation_type_instance": f"{region_type}_1", "annotation_type": region_type,
                         "annotation_instance": 1, "Annotation_Type": region_type.title(),
                         "num_cells_annotation_type_instance": len(chosen)})
            if i % 25 == 0:
                rows.append({**base, "annotation_type_instance": "artery_1", "annotation_type": "artery",
                             "annotation_instance": 1, "Annotation_Type": "Artery",
                             "num_cells_annotation_type_instance": 5})
    annotations = pd.DataFrame(rows)[["sample", "full_cell_id", "cell_id", "annotation_type_instance",
                                      "annotation_type", "annotation_instance", "Annotation_Type",
                                      "num_cells_annotation_type_instance", "x_centroid", "y_centroid", "CNiche",
                                      "TNiche", "final_CT", "final_lineage", "final_sublineage", "tma"]]
    annotation_folder = work / "GSE250346_HE_annotations"
    (annotation_folder / "IPFTMA1_annotations" / "VUILD102LF").mkdir(parents=True)
    annotations.to_csv(annotation_folder / "cells_partitioned_by_annotation.csv", index=False)
    (annotation_folder / ".DS_Store").write_bytes(b"\0" * 10)
    (annotation_folder / "IPFTMA1_annotations" / "VUILD102LF" / "fibrosis_1.geojson").write_text('{"type": "Feature"}')
    tar_gz(annotation_folder, series / lung.ANNOTATION_ARCHIVE, "GSE250346_HE_annotations")

    (series / "GSE250346_RDS_README.txt").write_text("readme\n")
    with gzip.open(series / "GSE250346_Seurat_GSE250346_CORRECTED_SEE_RDS_README_082024.rds", "wb") as f:
        f.write(RNG.bytes(50_000))
    write_csv_gz(pd.DataFrame({"x": [1]}), series / "GSE250346_remove_coordinates_VUILD105MA1.csv.gz")
    write_csv_gz(pd.DataFrame({"cell_id": ["a"]}), series / "GSE250346_remove_nuclei_VUILD105MA1.csv.gz")
    (series / "filelist.txt").write_text("\n".join(filelist) + "\n")
    # series matrix
    samples = list(gsms)
    matrix_lines = ["!Series_title\t\"synthetic\"",
                    "!Sample_title\t" + "\t".join(f'"{s}_title"' for s in samples),
                    "!Sample_geo_accession\t" + "\t".join(f'"{gsms[s]}"' for s in samples),
                    "!Sample_characteristics_ch1\t" + "\t".join(f'"tma: {lung.SAMPLE_TMAS[s]}"' for s in samples),
                    "!Sample_characteristics_ch1\t" + "\t".join('"sample type: More_affected"' for s in samples)]
    (geo_root / "series" / "matrix").mkdir()
    with gzip.open(geo_root / "series" / "matrix" / "GSE250346_series_matrix.txt.gz", "wt") as f:
        f.write("\n".join(matrix_lines) + "\n")
    shutil.rmtree(work)
    return expected_cells_with_transcripts, annotations


def patch_samples(lung):
    lung.SAMPLES_PER_TMA = SAMPLES_PER_TMA
    lung.SAMPLE_TMAS = {sample: tma for tma, samples in SAMPLES_PER_TMA.items() for sample in samples}
    lung.CHUNK_SIZE = 4096   # small reads, so that a cut transfer leaves a partial file to resume


def patch_urls(lung, url_root, geo_root):
    lung.SERIES_URL = f"{url_root}/series/suppl"
    lung.sample_file_url = lambda gsm, name: f"{url_root}/samples/{gsm[:-3]}nnn/{gsm}/suppl/{name}"
    series = geo_root / "series" / "suppl"
    filelist = series / "filelist.txt"
    lung.FILELIST = ("filelist.txt", filelist.stat().st_size, hashlib.md5(filelist.read_bytes()).hexdigest())
    lung.SERIES_FILES = {name: ((series / name).stat().st_size if (series / name).exists() else size, tma, kind)
                         for name, (size, tma, kind) in lung.SERIES_FILES.items()}


def run_lung(lung, output, tmas=(1, 2, 5), extra=()):
    parser_args = types.SimpleNamespace(output_directory_path=str(output), tmas=list(tmas), skip_xenium_bundles=False,
                                        include_he_images=False, gene_name_check_samples=["VUHD095"], max_workers=3)
    for key, value in extra:
        setattr(parser_args, key, value)
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        lung.main(parser_args)
    return json.loads((output / "download_manifest.json").read_text()), stdout.getvalue()


def test_lung():
    serve_root = ROOT / "serve"
    shutil.rmtree(serve_root, ignore_errors=True)
    lung = load("download_vannan_lung_data")
    patch_samples(lung)
    expected_cells, annotations = build_geo(lung, serve_root / "geo")
    server, base_url = start_server(serve_root)
    patch_urls(lung, f"{base_url}/geo", serve_root / "geo")
    output = ROOT / "out_lung"
    shutil.rmtree(output, ignore_errors=True)

    # first run, with one transfer cut half-way (resumed with a range request)
    cut_name = next(name for name in os.listdir(serve_root / "geo" / "samples" / "GSM9000nnn" / "GSM9000011" / "suppl")
                    if name.endswith(".tar.gz"))
    cut_path = f"/geo/samples/GSM9000nnn/GSM9000011/suppl/{cut_name}"
    Handler.cut_once[cut_path] = 50_000
    Handler.requests.clear()
    manifest, log = run_lung(lung, output)
    check(manifest["failed_files"] == [], "lung: no failed files")
    check(any(path == cut_path and status == 206 for path, status, _ in Handler.requests),
          "lung: a cut transfer is resumed with a range request")
    requested = {path for path, _, _ in Handler.requests}
    check(not any(p.endswith(("_50_embeddings.npy.gz", "_node_meta.csv.gz", "_registered_HE.tif.gz", ".svs.tiff.gz"))
                  for p in requested), "lung: embeddings, node tables and H&E images are never requested")
    check(all(status in (200, 206) for _, status, _ in Handler.requests), "lung: no request fails")
    kinds = pd.Series([record["kind"] for record in manifest["files"]]).value_counts().to_dict()
    check(kinds == {"transcripts": 11, "xenium_output": 7, "cleanup_table": 2, "annotations": 1, "readme": 1,
                    "seurat": 1}, f"lung: expected files per kind ({kinds})")
    xenium = output / "xenium"
    extracted = sorted(str(p.relative_to(xenium)) for p in xenium.rglob("*") if p.is_file())
    check(not any(p.endswith(("morphology.ome.tif", "transcripts.parquet")) for p in extracted),
          "lung: only the harmonization files are extracted from the bundles")
    check(sum(p.endswith("cell_feature_matrix.h5") for p in extracted) == 7, "lung: seven cell-feature matrices")
    check("GSE250346_IPFTMA5/loose_top_level_file.txt" not in extracted and not any("._" in p for p in extracted),
          "lung: macOS metadata and unselected top-level files are skipped")
    check(not list((output / "annotations").rglob(".DS_Store")), "lung: annotation .DS_Store files are skipped")
    mapping = pd.read_csv(output / "annotations" / "annotation_sample_names.csv")
    check(dict(zip(mapping["annotation_sample"], mapping["geo_sample"])) == TRUTH,
          "lung: every annotation sample name is matched to its GEO sample, also where LF/MF do not follow the GEO names")
    evidence = dict(zip(mapping["annotation_sample"], mapping["evidence"]))
    check(evidence["VUILD102LF"] == "centroids" and "confirmed by the centroids" in evidence["TILD028MF"]
          and "confirmed by the centroids" in evidence["VUILD104MF"], f"lung: evidence recorded ({evidence})")
    samples = manifest["samples"]
    check(all("error" not in entry for entry in samples.values()), "lung: no per-sample errors")
    for sample, n in expected_cells.items():
        if samples[sample]["shared_output"]:
            check(samples[sample]["n_cells_with_transcripts"] == n,
                  f"lung: {sample}: cells of a shared output counted from its transcripts file ({n})")
    check(samples["VUILD102MA"]["annotation_sample_names"] == ["VUILD102LF"]
          and abs(samples["VUILD102MA"]["annotated_share"] - 0.6) < 0.01, "lung: annotated share per GEO sample")
    check(samples["TILD028LA"]["geo_metadata"]["tma"] == "5", "lung: GEO metadata per sample")
    regions = manifest["annotations"]["region_types"]
    check("epithelial_detachment" in regions and "epithelial_detatchment" not in regions,
          "lung: misspelled region types are merged")
    n_two = (annotations.groupby("full_cell_id")["annotation_type"].nunique() > 1).sum()
    check(manifest["annotations"]["n_cells_in_several_region_types"] == n_two, "lung: cells in several region types")
    gene_check = manifest["gene_name_checks"][0]
    check(gene_check["result"] == "corrected gene names" and gene_check["n_swapped_genes_checked"] == 35
          and gene_check["n_other_genes_with_equal_totals"] == 10, f"lung: gene-name check passes ({gene_check})")

    # rerun: nothing is downloaded, checked or extracted again
    Handler.requests.clear()
    manifest2, log2 = run_lung(lung, output)
    check({path for path, _, _ in Handler.requests} == {"/geo/series/matrix/GSE250346_series_matrix.txt.gz"},
          "lung: a rerun only fetches the series matrix")
    check("Checking the gzip stream" not in log2 and "Extracting" not in log2, "lung: a rerun checks nothing again")
    check(manifest2["samples"] == manifest["samples"], "lung: a rerun gives the same per-sample results")

    # a corrupt download (same size) is detected and downloaded again; a partial file is resumed
    victim = next((output / "geo").glob("GSM9000010_*_transcripts.csv.gz"))
    data = bytearray(victim.read_bytes())
    data[len(data) // 2] ^= 0xFF
    victim.write_bytes(bytes(data))
    victim.with_name(victim.name + ".verified").unlink()
    partial = next((output / "geo").glob("GSM9000012_*_transcripts.csv.gz"))
    content = partial.read_bytes()
    partial.unlink()
    partial.with_name(partial.name + ".verified").unlink()
    partial.with_name(partial.name + ".part").write_bytes(content[:len(content) // 3])
    Handler.requests.clear()
    manifest3, log3 = run_lung(lung, output)
    check("failed the check" in log3 and manifest3["failed_files"] == [], "lung: a corrupt file is downloaded again")
    check(any(path.endswith(partial.name) and status == 206 for path, status, _ in Handler.requests),
          "lung: a partial file is resumed with a range request")
    check(partial.read_bytes() == content, "lung: the resumed file is complete")

    # a matrix with the gene names from before the correction is flagged
    swapped = load("download_vannan_lung_data")
    patch_samples(swapped)
    build_geo(swapped, serve_root / "geo_swapped", swap_vuhd095=True)
    patch_urls(swapped, f"{base_url}/geo_swapped", serve_root / "geo_swapped")
    output_swapped = ROOT / "out_lung_swapped"
    shutil.rmtree(output_swapped, ignore_errors=True)
    manifest4, _ = run_lung(swapped, output_swapped, tmas=(2,))
    gene_check = manifest4["gene_name_checks"][0]
    check(gene_check["result"].startswith("gene names from BEFORE the correction"),
          f"lung: a matrix with pre-correction names is flagged ({gene_check['result']})")
    check(set(manifest4["samples"]) == set(SAMPLES_PER_TMA[2]) and manifest4["failed_files"] == [],
          "lung: --tmas restricts the samples")
    server.shutdown()


# ---------------------------------------------------------------- breast
def build_breast(breast, serve_root):
    sections = {}
    for section, info in breast.SECTIONS.items():
        n = 3000 if section == "IDC" else 2000
        cells = pd.DataFrame({"cell_id": np.arange(1, n + 1), "x_centroid": RNG.uniform(0, 1000, n),
                              "y_centroid": RNG.uniform(0, 1000, n)})
        regions = np.where(cells["x_centroid"] < 500, "Invasive Tumor", np.where(cells["y_centroid"] < 500, "Stroma",
                                                                                   "DCIS"))
        labelled = cells.sample(frac=0.9, random_state=2)
        labels = pd.DataFrame({"cell": labelled["cell_id"], "domain": regions[labelled.index]})
        folder = serve_root / "zenodo"
        folder.mkdir(parents=True, exist_ok=True)
        labels.to_csv(folder / info["labels"], index=False)
        polygons = [{"type": "Feature", "geometry": {"type": "Polygon",
                                                     "coordinates": [[[0, 0], [500, 0], [500, 1000], [0, 1000], [0, 0]]]},
                     "properties": {"classification": {"name": "Invasive Tumor"}}}]
        (folder / info["polygons"]).write_text(json.dumps(polygons))  # a plain list, as QuPath can export
        genes = OTHER_GENES
        counts = {(cell_id, gene): 1 for cell_id in cells["cell_id"] for gene in genes[:3]}
        work = ROOT / "breast_work" / section
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        write_csv_gz(cells.assign(transcript_counts=3), work / "cells.csv.gz")
        write_matrix(work / "cell_feature_matrix.h5", cells.assign(cell_id=cells["cell_id"].astype(str)),
                     {(str(c), g): v for (c, g), v in counts.items()}, genes)
        zip_folder = serve_root / "10x" / info["bundle"]
        zip_folder.mkdir(parents=True, exist_ok=True)
        zip_path = zip_folder / f"{info['bundle']}_outs.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("morphology.ome.tif", RNG.bytes(40_000_000), compress_type=zipfile.ZIP_STORED)
            zf.write(work / "cells.csv.gz", "cells.csv.gz", compress_type=zipfile.ZIP_STORED)
            zf.write(work / "cell_feature_matrix.h5", "cell_feature_matrix.h5", compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("gene_panel.json", json.dumps({"genes": genes}), compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("experiment.xenium", "{}", compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("metrics_summary.csv", "num_cells\n1\n", compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("cell_feature_matrix/matrix.mtx.gz", RNG.bytes(1000), compress_type=zipfile.ZIP_STORED)
            zf.writestr("transcripts.csv.gz", RNG.bytes(20_000_000), compress_type=zipfile.ZIP_STORED)
        sections[section] = {"zip_size": zip_path.stat().st_size, "n_cells": n, "labels": labels}
    return sections


def test_breast():
    serve_root = ROOT / "serve_breast"
    shutil.rmtree(serve_root, ignore_errors=True)
    breast = load("download_breast_addon_data")
    sections = build_breast(breast, serve_root)
    server, base_url = start_server(serve_root)
    breast.ZENODO_URL = f"{base_url}/zenodo/{{file_name}}?record={{record_id}}"
    breast.TENX_URL = f"{base_url}/10x/{{bundle}}/{{bundle}}_outs.zip"
    for section, info in breast.SECTIONS.items():
        info["zip_size"] = sections[section]["zip_size"]
    breast.ZENODO_FILES = {name: (record, (serve_root / "zenodo" / name).stat().st_size,
                                  hashlib.md5((serve_root / "zenodo" / name).read_bytes()).hexdigest())
                           for name, (record, _, _) in breast.ZENODO_FILES.items()}
    output = ROOT / "out_breast"
    shutil.rmtree(output, ignore_errors=True)
    Handler.requests.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        breast.main(types.SimpleNamespace(output_directory_path=str(output), full_bundles=False))
    manifest = json.loads((output / "download_manifest.json").read_text())
    for section, entry in manifest["sections"].items():
        served = sum(n for path, _, n in Handler.requests if path.endswith(f"{entry['bundle']}_outs.zip"))
        check(served < 0.25 * sections[section]["zip_size"],
              f"breast: {section}: only part of the zip is fetched ({served} of {sections[section]['zip_size']} bytes)")
        files = sorted(p.name for p in (output / "xenium" / f"{entry['bundle']}_outs").iterdir())
        check(files == sorted(breast.XENIUM_MEMBERS - {"cells.parquet"}),
              f"breast: {section}: the harmonization files are extracted ({files})")
        checks = entry["checks"]
        check("error" not in checks and checks["n_label_ids_not_in_cells_table"] == 0
              and abs(checks["labelled_share"] - 0.9) < 0.001 and checks["n_genes"] == 10,
              f"breast: {section}: labels join the cells table")
        check(checks["neighbor_label_agreement"] > checks["neighbor_label_agreement_if_random"] + 0.3,
              f"breast: {section}: labels are spatially coherent ({checks['neighbor_label_agreement']} vs "
              f"{checks['neighbor_label_agreement_if_random']} at random)")
        check(checks["polygons"]["classes"] == {"Invasive Tumor": 1} and checks["polygons"]["x_range"] == [0, 500],
              f"breast: {section}: polygon summary")
        with h5py.File(output / "xenium" / f"{entry['bundle']}_outs" / "cell_feature_matrix.h5") as f:
            check(int(f["matrix/shape"][1]) == sections[section]["n_cells"], f"breast: {section}: matrix intact")

    # labels of another release (shuffled ids) show up as spatially random
    idc = output / "annotations" / "idc.csv"
    labels = pd.read_csv(idc)
    labels["cell"] = RNG.permutation(labels["cell"].to_numpy())
    labels.to_csv(idc, index=False)
    shuffled = breast.check_section("IDC", output, manifest["sections"]["IDC"]["extracted"])
    check(abs(shuffled["neighbor_label_agreement"] - shuffled["neighbor_label_agreement_if_random"]) < 0.05,
          "breast: labels of the wrong cells look spatially random")
    sections["IDC"]["labels"].to_csv(idc, index=False)

    # full bundles: the zips are downloaded and the extracted files are kept
    Handler.requests.clear()
    with contextlib.redirect_stdout(io.StringIO()) as log:
        breast.main(types.SimpleNamespace(output_directory_path=str(output), full_bundles=True))
    check(all((output / "10x" / f"{info['bundle']}_outs.zip").stat().st_size == info["zip_size"]
              for info in breast.SECTIONS.values()), "breast: --full_bundles downloads the whole zips")
    check("already extracted" in log.getvalue() and "already exists and is valid" in log.getvalue(),
          "breast: a rerun keeps the extracted and downloaded files")

    # a corrupt member is detected by its CRC-32
    corrupt = ROOT / "corrupt.zip"
    shutil.copy(output / "10x" / f"{breast.SECTIONS['ILC']['bundle']}_outs.zip", corrupt)
    with zipfile.ZipFile(corrupt) as zf:
        info = zf.getinfo("cells.csv.gz")
        offset = info.header_offset + 30 + len(info.filename) + len(info.extra) + 100
    data = bytearray(corrupt.read_bytes())
    data[offset] ^= 0xFF
    corrupt.write_bytes(bytes(data))
    target = ROOT / "corrupt_out"
    shutil.rmtree(target, ignore_errors=True)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            breast.extract_zip_members(corrupt, target, {"cells.csv.gz"})
        raised = False
    except zipfile.BadZipFile:
        raised = True
    check(raised and not (target / "cells.csv.gz").exists(), "breast: a corrupt member fails its CRC-32 check")
    server.shutdown()


if __name__ == "__main__":
    test_lung()
    test_breast()
    print(f"\nAll {N_PASS} checks passed.")
