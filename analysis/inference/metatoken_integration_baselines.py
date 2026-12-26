"""
Descriptive expression baselines of the metatoken integration test (may run any time after R2; never part of a
verdict): the scored cells of a contrast (by default the primary contrasts of the active claims, X and P) are scored
with the registered B and F (metatoken_metrics_core.py, the same strata as the metric job) on representations made from
their counts instead of TERRA:
- pca_expr: log-normalised counts (target sum 1e4 over the genes of both batches' panels, log1p), PCA-50 fitted on the
  scored cells;
- harmony_expr: Harmony (harmonypy, batch = the contrast's batch, random_state 0) on pca_expr (skipped, with a note,
  without harmonypy);
- pca_expr_nn10: the spatial 10-NN mean of pca_expr within the section (the cell and its 9 nearest cells by x/y in um,
  among all cells of the section's silver file), a neighbourhood baseline next to neighborhood_emb_layer_3.
Counts come from the silver files the cell set was built from (split.pkl.json sections.<section>.silver_file); genes
are the intersection of the two batches' panels (the genes of every silver file of the contrast). Cells are found by
cell_id within their own section's silver file (Cervilla ids are never joined to corpus data). The silver coordinates
of the scored cells are checked against rows.parquet (x_um, y_um). scVI is deferred (design D2).
Input checks, read-only, before anything is computed and also when the baselines exist already (so that rerunning the
job on existing outputs checks their inputs and writes nothing):
- silver identity: every silver file the contrast reads must be the file the cell set recorded (split.pkl.json
  sections.<section>: silver_size (bytes) and silver_mtime (int seconds), and silver_md5 where the record has one, i.e.
  the Cervilla set); a difference, or a record without size or mtime, refuses the contrast;
- cell_id uniqueness: the cell_id of every scored cell must occur once in its section's silver file (otherwise the
  lookup by cell_id would take one of the rows silently).
Writes MI_ROOT/baselines/<contrast>/{pca_expr,harmony_expr,pca_expr_nn10}.json (format terra_metatoken_baseline_v1),
which record the checks (silver_identity, cell_id_uniqueness). A refused contrast (no qualifying stratum, a silver
file, identity, cell_id, gene or coordinate problem) is reported and does not stop the others; the job then exits 2.
The checks only refuse or add record fields: no baseline value depends on them.

Usage:
    python metatoken_integration_baselines.py --registry metatoken_testbeds/registry.yaml --mi_root $MI_ROOT \\
        [--contrasts cervilla_cosmx_vs_mt h2_5k_vs_256] [--overwrite]
"""
from __future__ import annotations

import os

os.environ.setdefault("NUMBA_CPU_NAME", "generic")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_utils import write_json  # noqa: E402
from metatoken_integration_metrics import (Refusal, cellset_record, code_record, contrast_cells,  # noqa: E402
                                           definition_sha256, load_registry, load_rows, package_versions)

BASELINE_FORMAT = "terra_metatoken_baseline_v1"
BASELINES = ("pca_expr", "harmony_expr", "pca_expr_nn10")
TARGET_SUM = 1e4
SPATIAL_K = 10              # the cell and its 9 nearest cells of the section
COORDINATE_TOLERANCE_UM = 1e-3


def silver_coordinates(adata) -> np.ndarray:
    """um coordinates of a silver file: obsm['spatial_um'] (Cervilla, every platform), else obsm['spatial'] (corpus
    Xenium um), as rows.parquet's x_um / y_um."""
    key = "spatial_um" if "spatial_um" in adata.obsm else "spatial"
    return np.asarray(adata.obsm[key], dtype=np.float64)[:, :2]


def silver_cell_ids(adata) -> np.ndarray:
    return np.asarray(adata.obs["cell_id"] if "cell_id" in adata.obs.columns else adata.obs_names, dtype=str)


def log_normalise(counts, target_sum: float = TARGET_SUM) -> np.ndarray:
    """Counts (cells x genes, sparse or dense) -> log1p(counts / total x target_sum), total over these genes."""
    import scipy.sparse as sp

    X = counts.tocsr().astype(np.float64) if sp.issparse(counts) else np.asarray(counts, dtype=np.float64)
    totals = np.asarray(X.sum(axis=1)).ravel()
    scale = np.divide(target_sum, totals, out=np.zeros_like(totals), where=totals > 0)
    X = X.multiply(scale[:, None]).tocsr() if sp.issparse(X) else X * scale[:, None]
    X = X.toarray() if sp.issparse(X) else X
    return np.log1p(X).astype(np.float32)


def section_files(cellset_rec: dict, sections) -> dict:
    out = {}
    for section in sections:
        path = ((cellset_rec.get("sections") or {}).get(section) or {}).get("silver_file")
        if not path or not Path(path).is_file():
            raise Refusal(f"the cell set's record names no existing silver file for section {section} ({path})")
        out[section] = str(path)
    return out


def file_md5(path, chunk: int = 1 << 24) -> str:
    """md5 of a file, as metatoken_cellsets.file_md5 recorded silver_md5."""
    digest = hashlib.md5()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def utc(seconds: int) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(seconds))


def silver_identity(cid: str, section: str, path: str, section_rec: dict) -> dict:
    """The silver file of a section against the cell set's record of it (split.pkl.json sections.<section>, written by
    metatoken_cellsets.silver_for_section): size (bytes) and mtime (int seconds) always, md5 where the record has one.
    Refuses a difference, naming the section, the file and the differing values, and a record without size or mtime."""
    missing = [key for key in ("silver_size", "silver_mtime") if section_rec.get(key) is None]
    if missing:
        raise Refusal(f"{cid}: the cell set's record of section {section} has no {' or '.join(missing)}, so its "
                      f"silver file {path} cannot be checked")
    stat = os.stat(path)
    found = {"size": int(stat.st_size), "mtime": int(stat.st_mtime)}
    recorded = {"size": int(section_rec["silver_size"]), "mtime": int(section_rec["silver_mtime"])}
    compared = ["size", "mtime"]
    if section_rec.get("silver_md5"):
        found["md5"], recorded["md5"] = file_md5(path), str(section_rec["silver_md5"])
        compared.append("md5")
    shown = {"size": lambda v: f"{v} bytes", "mtime": lambda v: f"{v} ({utc(v)})", "md5": str}
    differ = [f"{key} {shown[key](found[key])} (recorded {shown[key](recorded[key])})" for key in compared
              if found[key] != recorded[key]]
    if differ:
        same = [key for key in compared if found[key] == recorded[key]]
        raise Refusal(f"{cid}: the silver file of section {section} is not the one the cell set was built from: "
                      f"{path}: {'; '.join(differ)}" + (f" ({' and '.join(same)} as recorded)" if same else ""))
    return {"size": found["size"], "mtime": found["mtime"], "md5": found.get("md5"), "compared": compared}


def scored_positions(cid: str, section: str, path: str, ids: np.ndarray, wanted: list) -> np.ndarray:
    """Rows of the scored cells (their cell_ids `wanted`) in a silver file's cell ids `ids`. Refuses a scored cell that
    is missing from the file or whose cell_id occurs more than once in it."""
    position, repeated = {}, set()
    for i, cell_id in enumerate(ids):
        if cell_id in position:
            repeated.add(cell_id)
        else:
            position[cell_id] = i
    missing = [c for c in wanted if c not in position]
    if missing:
        raise Refusal(f"{cid}: {len(missing)} scored cells of {section} are not in {path} (e.g. {missing[0]})")
    twice = [c for c in wanted if c in repeated]
    if twice:
        raise Refusal(f"{cid}: {len(twice)} scored cells of {section} have a cell_id that occurs more than once in "
                      f"{path} (e.g. {twice[0]}, {int(np.sum(ids == twice[0]))} times): the cell cannot be found by "
                      "its cell_id")
    return np.array([position[c] for c in wanted], dtype=np.int64)


def check_silver_inputs(cid: str, cellset_rec: dict, files: dict, wanted: dict) -> tuple[dict, dict]:
    """The read-only input checks of a contrast: the identity of every silver file (silver_identity), then the scored
    cells' cell_ids in each file (scored_positions; obs and var read with backed='r'). Returns the identity per section
    and the var names per section."""
    import anndata as ad

    identity = {section: silver_identity(cid, section, path, (cellset_rec.get("sections") or {}).get(section) or {})
                for section, path in files.items()}
    var_names = {}
    for section, path in files.items():
        adata = ad.read_h5ad(path, backed="r")
        try:
            scored_positions(cid, section, path, silver_cell_ids(adata), wanted[section])
            var_names[section] = set(adata.var_names.astype(str))
        finally:
            adata.file.close()
    return identity, var_names


def contrast_baselines(registry: dict, mi_root, cid: str, overwrite: bool = False) -> list[Path]:
    import anndata as ad
    import metatoken_metrics_core as mc
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors

    entry = registry["contrasts"][cid]
    cell_set = entry["cell_set"]
    out_dir = Path(mi_root) / "baselines" / cid
    paths = [out_dir / f"{name}.json" for name in BASELINES]
    t0 = time.time()
    record = cellset_record(mi_root, cell_set)
    if record is None:
        raise Refusal(f"cell set {cell_set} of {cid} is not built")
    rows = load_rows(mi_root, cell_set, record)
    obs, strata, scored = contrast_cells(entry, rows)
    if strata is None:
        raise Refusal(f"{cid} has no qualifying stratum")
    batch_key = entry["batch_key"]
    sections = sorted(obs.loc[scored, "section"].astype(str).unique())
    files = section_files(record, sections)
    mine_of = {s: scored[obs.loc[scored, "section"].astype(str).to_numpy() == s] for s in sections}
    wanted = {s: rows.loc[mine_of[s], "cell_id"].astype(str).tolist() for s in sections}
    # The input checks run before the existing-output return, so that a rerun on existing baselines checks them
    identity, var_names = check_silver_inputs(cid, record, files, wanted)
    n_md5 = sum("md5" in v["compared"] for v in identity.values())
    print(f"{cid}: inputs checked: {len(files)} silver files as the cell set recorded them (size and mtime; md5 for "
          f"{n_md5} of them); the cell_ids of the {len(scored)} scored cells occur once each in their section's silver "
          "file", flush=True)
    if not overwrite and all(p.is_file() for p in paths):
        print(f"{cid}: baselines exist (--overwrite recomputes them)")
        return paths
    batches_of = {s: str(obs.loc[obs["section"] == s, batch_key].iloc[0]) for s in sections}
    panels = {}
    for section in files:
        genes = var_names[section]
        b = batches_of[section]
        panels[b] = genes if b not in panels else panels[b] & genes
    genes = sorted(set.intersection(*panels.values()))
    if len(genes) < mc.PCA_DIM + 1:
        raise Refusal(f"{cid}: only {len(genes)} genes are shared by the batches' panels")
    expr = {}           # section -> (log-normalised matrix of all its cells, coordinates, positions of scored rows)
    coord_diff = 0.0
    for section, path in files.items():
        adata = ad.read_h5ad(path)
        ids = silver_cell_ids(adata)
        gene_index = adata.var_names.astype(str).get_indexer(genes)
        X = log_normalise(adata.X[:, gene_index])
        xy = silver_coordinates(adata)
        mine = mine_of[section]
        where = scored_positions(cid, section, path, ids, wanted[section])
        coord_diff = max(coord_diff, float(np.abs(xy[where] - rows.loc[mine, ["x_um", "y_um"]].to_numpy()).max()))
        expr[section] = (X, xy, mine, where)
        del adata
    if coord_diff > COORDINATE_TOLERANCE_UM:
        raise Refusal(f"{cid}: silver coordinates differ from rows.parquet by up to {coord_diff:.3g} um")
    fit = np.concatenate([X[where] for X, _, _, where in expr.values()])
    pca = PCA(n_components=mc.PCA_DIM, svd_solver="full").fit(fit.astype(np.float64))
    dim = mc.PCA_DIM
    Z_pca = np.full((len(rows), dim), np.nan, dtype=np.float32)
    Z_nn = np.full((len(rows), dim), np.nan, dtype=np.float32)
    for section, (X, xy, mine, where) in expr.items():
        P = pca.transform(X.astype(np.float64)).astype(np.float32)
        Z_pca[mine] = P[where]
        k = min(SPATIAL_K, len(xy))
        _, nb = NearestNeighbors(n_neighbors=k).fit(xy).kneighbors(xy[where])
        Z_nn[mine] = P[nb].mean(axis=1)
    batch_all = rows[batch_key].to_numpy(dtype=object)
    spaces = {"pca_expr": Z_pca, "pca_expr_nn10": Z_nn}
    Zh, version = mc.harmony_space(Z_pca, scored, batch_all, random_state=0)
    spaces["harmony_expr"] = Zh
    common = {"format": BASELINE_FORMAT, "contrast": cid, "contrast_definition_sha256": definition_sha256(entry),
              "cell_set": cell_set, "genes": {"n": len(genes),
                                              "sha256": hashlib.sha256("\n".join(genes).encode()).hexdigest()},
              "pca_explained_variance": float(pca.explained_variance_ratio_.sum()), "target_sum": TARGET_SUM,
              "spatial_k": SPATIAL_K, "coordinate_max_abs_diff_um": coord_diff, "silver_files": files,
              "silver_identity": {"against": "split.pkl.json sections.<section> (silver_size, silver_mtime, "
                                             "silver_md5 where recorded)", "sections": identity},
              "cell_id_uniqueness": {"rule": "each scored cell's cell_id occurs once in its section's silver file",
                                     "unique": True, "n_scored_cells": int(len(scored)),
                                     "sections": {s: len(wanted[s]) for s in sections}},
              "scored_cells_sha256": mc.scored_cells_sha256(rows, scored),
              "strata_sha256": hashlib.sha256(mc.strata_definition_tsv(strata, tuple(entry["batches"])).encode())
              .hexdigest(), "inputs": {"rows_sha256": rows.attrs["sha256"]}, "versions": package_versions(),
              "code": {**code_record(), "metatoken_integration_baselines.py": hashlib.sha1(
                  Path(__file__).read_bytes()).hexdigest()}}
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, path in zip(BASELINES, paths):
        Z = spaces[name]
        out = dict(common, baseline=name)
        if Z is None:
            out.update(endpoints=None, skipped="harmonypy is not installed")
        else:
            res = mc.score_embedding(Z, strata, tuple(entry["batches"]), secondary=False)[0]
            out.update(endpoints={k: res[k] for k in ("B", "CBNR", "iLISI_median_rel", "F", "lisi_invalid")},
                       per_unit={"B": res["B_per_unit"], "F": {u: v["F"] for u, v in res["F_per_unit"].items()}},
                       n_strata=int(res["n_strata"]), n_cells=int(res["n_cells"]),
                       units=[str(u) for u in mc._units(strata)])
            if name == "harmony_expr":
                out["harmonypy"] = version
        out["seconds"] = round(time.time() - t0, 1)
        write_json(path, out)
        print(f"wrote {path}" + (f" (B {out['endpoints']['B']:.4f}, F {out['endpoints']['F']:.4f})"
                                 if out.get("endpoints") else f" ({out.get('skipped')})"))
    return paths


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--registry", required=True, help="metatoken_testbeds/registry.yaml.")
    parser.add_argument("--mi_root", required=True, help="MI_ROOT (cellsets/ read, baselines/ written).")
    parser.add_argument("--contrasts", nargs="+", default=None,
                        help="Contrasts (default: the primary contrasts of the active claims).")
    parser.add_argument("--overwrite", action="store_true", help="Recompute existing baselines.")
    args = parser.parse_args(argv)
    try:
        registry = load_registry(args.registry)
        contrasts = args.contrasts or [spec["primary_contrast"] for spec in (registry.get("claims") or {}).values()
                                       if str(spec.get("status", "active")) != "not_tested"]
        unknown = [c for c in contrasts if c not in registry["contrasts"]]
        if unknown:
            raise Refusal(f"unknown contrasts {unknown}")
    except Refusal as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 2
    # A refused contrast (e.g. a primary without a qualifying stratum, a registered UNTESTABLE outcome) does not stop
    # the others; the job still exits 2
    refused = []
    for cid in contrasts:
        try:
            contrast_baselines(registry, args.mi_root, cid, args.overwrite)
        except Refusal as error:
            print(f"REFUSED: {error}" if str(error).startswith(cid) else f"REFUSED: {cid}: {error}", file=sys.stderr,
                  flush=True)
            refused.append(cid)
    if refused:
        done = [cid for cid in contrasts if cid not in refused]
        print(f"Refused contrasts: {', '.join(refused)}; baselines done (written or kept) for: "
              f"{', '.join(done) if done else 'none'}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
