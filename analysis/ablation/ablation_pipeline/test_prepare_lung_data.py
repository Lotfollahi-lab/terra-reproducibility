"""
Offline end-to-end test of prepare_lung_data.py. It builds synthetic GSE250346 bronze folders with the real downloader
(download_vannan_lung_data.py, through the synthetic GEO tree and local server of
analysis/data_preparation/test_label_downloaders.py), then prepares sections from them: renamed samples, own, shared and
TMA5 outputs, labels, batch slots, canonical X, gene-name correction, reruns and refusals. Only the imports that the
tested code does not use here are stubbed (pyensembl; TERRA's normalizer, copied); harmonize_batch, scanpy and anndata
run for real. Needs the TERRA environment's packages (numpy, pandas, scipy, h5py, anndata, scanpy, pyyaml).

Usage:
```bash
python test_prepare_lung_data.py                    # scratch files in a new temporary folder
python test_prepare_lung_data.py <scratch folder>
```
"""

import contextlib
import importlib.util
import io
import json
import math
import pickle
import shutil
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_PREPARATION = HERE.parents[1] / "data_preparation"
ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="test_prepare_lung_data_")).resolve()
N_PASS = 0


def check(condition, message):
    global N_PASS
    if not condition:
        raise AssertionError(message)
    N_PASS += 1
    print(f"PASS {message}")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Stubs: TERRA's normalizer (norm_factors.py imports it; copied from terra/preprocessors/normalizers.py) and pyensembl
# (harmonize_bronze_to_silver.py imports it for gene maps that are not used here)
def normalize_by_gene_corrected_read_depth(x, basis_target_read_depth=153.4768, target_read_depth_per_gene=0.0487):
    return x / x.sum(axis=1).reshape(-1, 1) * (basis_target_read_depth + x.shape[1] * target_read_depth_per_gene)


normalizers = types.ModuleType("terra.preprocessors.normalizers")
normalizers.normalize_by_gene_corrected_read_depth = normalize_by_gene_corrected_read_depth
for module_name, module in {"terra": types.ModuleType("terra"),
                            "terra.preprocessors": types.ModuleType("terra.preprocessors"),
                            "terra.preprocessors.normalizers": normalizers}.items():
    sys.modules.setdefault(module_name, module)
pyensembl = types.ModuleType("pyensembl")
pyensembl.EnsemblRelease = object
sys.modules.setdefault("pyensembl", pyensembl)

import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(HERE))
prepare = load_module("prepare_lung_data", HERE / "prepare_lung_data.py")
sys.argv = [sys.argv[0], str(ROOT / "downloader")]  # the downloader test takes its scratch folder from argv
downloader_test = load_module("test_label_downloaders", DATA_PREPARATION / "test_label_downloaders.py")


def make_bronze(server_url, serve_root, name, swap_vuhd095=False, tmas=(1, 2, 5)):
    lung = downloader_test.load("download_vannan_lung_data")
    downloader_test.patch_samples(lung)
    downloader_test.build_geo(lung, serve_root / name, swap_vuhd095=swap_vuhd095)
    downloader_test.patch_urls(lung, f"{server_url}/{name}", serve_root / name)
    bronze = ROOT / f"bronze_{name}"
    shutil.rmtree(bronze, ignore_errors=True)
    manifest, _ = downloader_test.run_lung(lung, bronze, tmas=tmas)
    assert manifest["failed_files"] == []
    return lung, bronze


def write_dictionaries(lung):
    genes = sorted(lung.GENE_NAME_CORRECTIONS) + downloader_test.OTHER_GENES
    gene_map = {gene: f"ENSG{i:011d}" for i, gene in enumerate(genes) if gene != "GENE10"}  # GENE10: no Ensembl id
    token_dict = {"<pad>": 0, "<mask>": 1, "<cls>": 2}
    for ensembl_id in gene_map.values():
        token_dict[ensembl_id] = len(token_dict)
    for key in ["spt_batch", "spt_assay", "spt_species", "spt_tissue"]:
        token_dict[key] = len(token_dict)
    for key in (["spv_xenium", "spv_homo_sapiens", "spv_lung"] + [f"spv_1020_batch{k}" for k in range(16)]
                + ["spv_7_batch0", "spv_7_batch1"]):
        token_dict[key] = len(token_dict)
    paths = {"gene_map": ROOT / "gene_map.pkl", "token_dict": ROOT / "token_dict.pkl"}
    paths["gene_map"].write_bytes(pickle.dumps(gene_map))
    paths["token_dict"].write_bytes(pickle.dumps(token_dict))
    return paths, gene_map


def run_prepare(bronze, samples, dictionaries, name="xhl_test_1p", batch_token_dataset_id=1020, gene_names="auto"):
    (ROOT / "tokenizer").mkdir(exist_ok=True)
    args = types.SimpleNamespace(
        bronze_directory_path=str(bronze), list_samples=False, samples=samples, dataset_name=name,
        silver_directory_path=str(ROOT / "silver" / name),
        norm_factor_file_path=str(ROOT / "tokenizer" / f"{name}_norm_factors.csv"),
        schedule_file_path=str(ROOT / "tokenizer" / f"{name}_schedule.env"),
        gene_mapping_dict_file_path=str(dictionaries["gene_map"]),
        token_dictionary_file_path=str(dictionaries["token_dict"]), batch_token_dataset_id=batch_token_dataset_id,
        n_special_values=1448, gene_names=gene_names, min_genes=10)
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        prepare.main(args)
    return log.getvalue()


def transcript_cell_ids(path):
    table = pd.read_csv(path)
    cell_ids = table["cell_id"].astype(str)
    if "sample" in table.columns:
        cell_ids = pd.Series([c[len(s) + 1:] for c, s in zip(cell_ids, table["sample"].astype(str))])
    return set(cell_ids[~cell_ids.str.endswith("UNASSIGNED")])


def raises(function, exception, text=""):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            function()
    except exception as e:
        return text in str(e)
    return False


def main():
    serve_root = ROOT / "serve"
    shutil.rmtree(serve_root, ignore_errors=True)
    serve_root.mkdir(parents=True)
    server, server_url = downloader_test.start_server(serve_root)
    lung, bronze = make_bronze(server_url, serve_root, "geo")
    dictionaries, gene_map = write_dictionaries(lung)
    annotations = pd.read_csv(bronze / "annotations" / lung.ANNOTATION_TABLE)
    annotations["annotation_type"] = annotations["annotation_type"].replace(lung.REGION_TYPE_SPELLINGS)
    manifest = json.loads((bronze / "download_manifest.json").read_text())
    records = {record["name"]: record for record in manifest["files"]}

    # Four sections: annotation names (one renamed against its LF/MF label), a GEO name, a shared and a TMA5 output
    samples = ["VUILD102LF", "VUHD116A", "VUILD104MF", "TILD028MF"]
    expected_geo = ["VUILD102MA", "VUHD116A", "VUILD104MA2", "TILD028LA"]
    log = run_prepare(bronze, samples, dictionaries)
    silver = ROOT / "silver" / "xhl_test_1p"
    files = sorted(path.name for path in silver.glob("*.h5ad"))
    check(files == sorted(f"xhl_test_1p_{sample}.h5ad" for sample in expected_geo),
          f"one silver file per section, named by GEO sample ({files})")
    summary = json.loads((ROOT / "silver" / "xhl_test_1p_sections.json").read_text())
    n_cells_total = 0
    for k, geo_sample in enumerate(expected_geo):
        adata = ad.read_h5ad(silver / f"xhl_test_1p_{geo_sample}.h5ad")
        n_cells_total += adata.n_obs
        info = summary["sections"][k]
        check(adata.uns["dataset_id"] == 1020 and adata.uns["batch"] == f"batch{k}"
              and adata.uns["geo_sample"] == geo_sample,
              f"{geo_sample}: batch slot spv_1020_batch{k} and provenance in uns")
        X = adata.X
        check(X.format == "csr" and np.issubdtype(X.dtype, np.integer) and X.has_canonical_format
              and (X.data > 0).all(),
              f"{geo_sample}: X is canonical integer CSR without stored zeros")
        check(adata.n_vars == len(gene_map) and list(adata.var["ensembl_id"]) == [gene_map[g] for g in adata.var_names],
              f"{geo_sample}: genes without Ensembl id dropped, Ensembl ids in var")
        check(adata.obs["cell_id"].is_unique and adata.obs["cell_id"].str.startswith(f"1020_batch{k}_").all()
              and (np.asarray(X.getnnz(axis=1)) >= 10).all(),
              f"{geo_sample}: harmonized cell ids, >= 10 genes per cell")
        # Labels: the one region type of each annotated cell, else Unassigned
        names = [name for name, geo in downloader_test.TRUTH.items() if geo == geo_sample]
        types_per_cell = (annotations[annotations["sample"].isin(names)].groupby("cell_id")["annotation_type"]
                          .agg(lambda x: sorted(set(x))))
        expected = [types_per_cell[c][0] if c in types_per_cell and len(types_per_cell[c]) == 1 else "Unassigned"
                    for c in adata.obs["original_cell_id"]]
        check(list(adata.obs["region_type"].astype(str)) == expected
              and (adata.obs["region_type"] == "Unassigned").any()
              and adata.obs["region_annotation"].astype(str).isin(["annotated", "none", "several types"]).all(),
              f"{geo_sample}: region_type labels (several types and unannotated -> Unassigned)")
        check(info["annotated_cells_at_their_centroid"] == 1.0 and info["gene_name_check"]["state"] == "corrected",
              f"{geo_sample}: annotated cells at their centroids; gene names checked (corrected)")
        bundle = lung.bundle_of_sample(geo_sample, records)
        cells_path = next(bronze / "xenium" / p for p in records[bundle]["extracted"] if p.endswith("cells.csv.gz"))
        cells = pd.read_csv(cells_path).set_index("cell_id").loc[adata.obs["original_cell_id"]]
        check(np.allclose(adata.obsm["spatial"], cells[["x_centroid", "y_centroid"]].to_numpy(np.float32)),
              f"{geo_sample}: obsm['spatial'] = centroids of the cells table (um)")
        if bundle in (lung.SHARED_OUTPUT, lung.TMA5_OUTPUT):
            transcripts = next(bronze / "geo" / r["name"] for r in records.values()
                               if r["kind"] == "transcripts" and r.get("sample") == geo_sample)
            check(set(adata.obs["original_cell_id"]) <= transcript_cell_ids(transcripts),
                  f"{geo_sample}: only the section's cells of its shared output")
    plan = dict(line.split("=") for line in (ROOT / "tokenizer" / "xhl_test_1p_schedule.env").read_text().split())
    iterations = math.ceil(n_cells_total / 4) // 32
    check(int(plan["N_CELLS"]) == n_cells_total and int(plan["EPOCHS"]) == round(216_600 / iterations)
          and int(plan["WARMUP"]) == max(1, round(int(plan["EPOCHS"]) / 100)), f"schedule matched in steps ({plan})")
    factors = pd.read_csv(ROOT / "tokenizer" / "xhl_test_1p_norm_factors.csv")
    done = (ROOT / "tokenizer" / "xhl_test_1p_norm_factors.csv.done").read_text()
    check(len(factors) == len(gene_map) and done.count("silver:") == 4, "norm factors of the cohort and .done written")
    check("Batch special values" in log and "OK" in log, "token dictionary checks pass")

    # Another selection: files of the earlier one are removed, slots follow the new order
    run_prepare(bronze, ["VUHD116A", "VUILD102MF"], dictionaries)
    files = sorted(path.name for path in silver.glob("*.h5ad"))
    check(files == ["xhl_test_1p_VUHD116A.h5ad", "xhl_test_1p_VUILD102LA.h5ad"],
          f"a new selection replaces the silver files ({files})")
    check(ad.read_h5ad(silver / "xhl_test_1p_VUILD102LA.h5ad").uns["batch"] == "batch1", "slots follow the new order")

    # Refusals: foreign h5ad files, missing batch slots, a wrong sample match
    (silver / "foreign.h5ad").write_bytes(b"x")
    check(raises(lambda: run_prepare(bronze, ["VUHD116A"], dictionaries), FileExistsError, "did not write"),
          "refuses to delete h5ad files it did not write")
    (silver / "foreign.h5ad").unlink()
    check(raises(lambda: run_prepare(bronze, samples, dictionaries, batch_token_dataset_id=7), KeyError, "1020"),
          "missing batch slots: refuses and names datasets with enough slots")
    mapping_path = bronze / "annotations" / "annotation_sample_names.csv"
    mapping = pd.read_csv(mapping_path)
    original = mapping_path.read_text()
    mapping.loc[mapping["annotation_sample"] == "VUILD102LF", "geo_sample"] = "VUILD102LA"
    mapping.to_csv(mapping_path, index=False)
    check(raises(lambda: run_prepare(bronze, ["VUILD102LF"], dictionaries), ValueError, "wrong match"),
          "a wrong sample match is caught by the centroids")
    mapping_path.write_text(original)
    check(raises(lambda: run_prepare(bronze, ["NOSUCH1"], dictionaries), ValueError, "neither a GEO sample"),
          "unknown section names are refused")

    # Matrix with the gene names from before the authors' correction: renamed (auto), or kept with --gene_names keep
    swapped_lung, swapped = make_bronze(server_url, serve_root, "geo_swapped", swap_vuhd095=True, tmas=(2,))
    transcripts = next(swapped / "geo" / r["name"] for r in json.loads((swapped / "download_manifest.json").read_text())
                       ["files"] if r["kind"] == "transcripts" and r.get("sample") == "VUHD095")
    table = pd.read_csv(transcripts)
    table = table[(table["cell_id"] != "UNASSIGNED") & (table["qv"] >= 20)]
    for mode, expect_corrected in (("auto", True), ("keep", False)):
        run_prepare(swapped, ["VUHD095"], dictionaries, name=f"xhl_swapped_{mode}", gene_names=mode)
        adata = ad.read_h5ad(ROOT / "silver" / f"xhl_swapped_{mode}" / f"xhl_swapped_{mode}_VUHD095.h5ad")
        kept = table[table["cell_id"].isin(set(adata.obs["original_cell_id"]))]
        totals = kept["feature_name"].value_counts()
        silver_totals = pd.Series(np.asarray(adata.X.sum(axis=0)).ravel(), index=adata.var_names)
        swapped_genes = [g for g in lung.GENE_NAME_CORRECTIONS if g in silver_totals.index]
        agree = all(silver_totals[g] == totals.get(g, 0) for g in swapped_genes)
        check(agree == expect_corrected, f"--gene_names {mode}: the 35 swapped genes "
              f"{'carry the corrected counts' if expect_corrected else 'keep the old counts'}")
    swapped_summary = json.loads((ROOT / "silver" / "xhl_swapped_auto_sections.json").read_text())["sections"][0]
    check(swapped_summary["gene_name_check"]["state"] == "old"
          and swapped_summary["gene_names"] == "renamed to the corrected names", "the check finds the old names")

    # Candidate list from the downloader's manifest
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        prepare.main(types.SimpleNamespace(bronze_directory_path=str(bronze), list_samples=True))
    check(all(sample in log.getvalue() for sample in ["VUILD102MA", "TILD028LA", "VUILD104MA2"]),
          "--list_samples prints the candidate sections")
    server.shutdown()
    print(f"\nAll {N_PASS} checks passed.")


if __name__ == "__main__":
    main()
