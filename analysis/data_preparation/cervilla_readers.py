"""
Readers of the Cervilla et al. bundles (Zenodo 17986017, 18000256; "A technical comparison of spatial transcriptomics
platforms across six cancer types", Genome Biol 2026) for download_cervilla_platform_data.py (--inspect) and
analysis/ablation/ablation_pipeline/prepare_cervilla_data.py. Written from the zip listings (Zenodo previews) and the
authors' code (github.com/scervilla/SpatialBenchmarking, MIT): preprocessing/load_xenium.R, load_xenium_v1v2.R,
alignment/alignment_cosmx_xenium.R. The column names of the CosMx flat files are not known before the data are
downloaded: --inspect prints them; the candidates below cover the AtoMx exports seen so far (NanoString public flat
files and AtoMx 1.3) and fail loudly otherwise.

Xenium (all three Xenium kinds): <stem>/cell_feature_matrix.h5 (10x HDF5, CSC features x cells; only feature_type
"Gene Expression" is kept), <stem>/cells.parquet (cell_id may be bytes: decoded), <stem>/gene_panel.json. These bundles
have no experiment.xenium, so extract_utils.pre_process_10x_xenium (which opens it unconditionally) cannot read them.
CosMx (slide zips cosmx_CxAms124S1/S2): <stem>/CxAms124S{1,2}_exprMat_file.csv.gz (fov, cell_ID, genes, negative
probes), _metadata_file.csv.gz, _fov_positions_file.csv.gz; cell_ID 0 rows are per-FOV unassigned transcripts, not
cells. Pixel size 0.12028 um (the authors: 36 px = 4.33 um); an FOV is 4256 x 4256 px (0.51 mm).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

COSMX_UM_PER_PX = 0.12028
COSMX_FOV_EDGE_PX = (36, 4220)  # the authors' barrel band: local centroid < 36 px or > 4220 px from the FOV origin
XENIUM_QC_COLUMNS = ["transcript_counts", "control_probe_counts", "genomic_control_counts", "control_codeword_counts",
                     "unassigned_codeword_counts", "deprecated_codeword_counts", "total_counts", "cell_area",
                     "nucleus_area", "nucleus_count", "segmentation_method"]
COSMX_ID_COLUMNS = ("fov", "cell_ID", "cell")
COSMX_NEGATIVE_PREFIXES = ("NegPrb", "Negative")
COSMX_SYSTEM_PREFIXES = ("SystemControl", "FalseCode")
# The CosMx metadata columns a section keeps (when present)
COSMX_METADATA_COLUMNS = ["Area", "CenterX_local_px", "CenterY_local_px", "CenterX_global_px", "CenterY_global_px",
                          "x_slide_mm", "y_slide_mm"]
# Tumour of a CosMx cell from its slide position in mm (alignment_cosmx_xenium.R, filter_cosmx: Run_Tissue_name and
# x_slide_mm / y_slide_mm of the AtoMx TileDB obs). The rules of a slide may overlap; a FOV takes a tumour only if its
# cells satisfy one rule (assign_cosmx_tumours). The minimum over all cells that satisfy a rule is the reference of the
# authors' CosMx shift (cosmx_rule_minima, xenium_in_cosmx_fovs).
COSMX_TUMOUR_RULES = {
    "Breast": ("CxAms124S1", lambda x, y: y < 6.5),
    "Lung": ("CxAms124S1", lambda x, y: (y > 6) & (x > 7.5)),
    "Colorectal": ("CxAms124S2", lambda x, y: (y > 10) & (x > 8)),
    "Ovarian": ("CxAms124S2", lambda x, y: y < 8.5),
    "Lymphoma": ("CxAms124S2", lambda x, y: (y > 7.5) & (x < 8)),
}
# The authors' script has no rule for the bladder block of slide S1: its FOVs are those of S1 whose cells satisfy no
# rule of the slide at all (by elimination)
COSMX_ELIMINATION_TUMOUR = {"CxAms124S1": "Bladder"}
# Xenium (no multimodal segmentation, 17986017) -> CosMx alignment of the authors (alignment_cosmx_xenium.R):
# rotation of the Xenium centroids (degrees) and shift of the CosMx slide coordinates (um)
COSMX_XENIUM_ALIGNMENT = {"Breast": (-165, 2150, 725), "Colorectal": (73, 400, 3050), "Lung": (18, 720, 975),
                          "Ovarian": (-182, 2400, 470), "Lymphoma": (-180, 515, 930), "Bladder": (-70, 2150, 725)}
# Shared area (registered rule R1-d): the CosMx FOVs whose box holds >= SHARED_AREA_MIN_XENIUM_CELLS Xenium cells; the
# alignment QC of a tumour passes if Xenium / CosMx cells in these FOV boxes lie in ALIGNMENT_RATIO_RANGE (Xenium finds
# 5-30 % more cells than CosMx in the shared area, Cervilla et al.)
SHARED_AREA_MIN_XENIUM_CELLS = 50
ALIGNMENT_RATIO_RANGE = (0.8, 1.6)


def _decode(values) -> np.ndarray:
    return np.array([v.decode() if isinstance(v, (bytes, bytearray)) else str(v) for v in values], dtype=object)


def read_xenium_bundle(folder: Path):
    """Raw gene-expression counts (cells x genes, CSR int64), centroids in um and QC columns of one Xenium bundle."""
    import anndata as ad
    import h5py

    folder = Path(folder)
    with h5py.File(folder / "cell_feature_matrix.h5", "r") as f:
        g = f["matrix"]
        n_features, n_cells = (int(v) for v in g["shape"][:])
        counts = sp.csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=(n_features, n_cells)).T.tocsr()
        barcodes = _decode(g["barcodes"][:])
        names = _decode(g["features/name"][:])
        ids = _decode(g["features/id"][:])
        types = _decode(g["features/feature_type"][:])
    is_gene = types == "Gene Expression"
    cells = pd.read_parquet(folder / "cells.parquet")
    cells["cell_id"] = _decode(cells["cell_id"])
    if cells["cell_id"].duplicated().any():
        raise ValueError(f"{folder}: cells.parquet has duplicated cell ids")
    cells = cells.set_index("cell_id").reindex(barcodes)
    if cells["x_centroid"].isna().any():
        raise ValueError(f"{folder}: {int(cells['x_centroid'].isna().sum())} matrix cells are not in cells.parquet")
    obs = pd.DataFrame({"original_cell_id": barcodes}, index=pd.Index(barcodes, dtype=str))
    for column in XENIUM_QC_COLUMNS:
        if column in cells:
            obs[column] = (pd.Categorical(_decode(cells[column])) if column == "segmentation_method"
                           else cells[column].to_numpy())
    X = counts[:, np.flatnonzero(is_gene)].astype(np.int64)
    var = pd.DataFrame({"ensembl_id_10x": ids[is_gene]}, index=pd.Index(names[is_gene], dtype=str))
    adata = ad.AnnData(X=X, obs=obs, var=var)
    adata.obsm["spatial"] = cells[["x_centroid", "y_centroid"]].to_numpy(dtype=np.float32)  # um (corpus convention)
    adata.obsm["spatial_um"] = adata.obsm["spatial"].copy()
    panel = json.loads((folder / "gene_panel.json").read_text())["payload"]["panel"]
    adata.uns["xenium_panel"] = {"design_id": str(panel["identity"]["design_id"]), "name": str(panel["identity"]["name"]),
                                 "num_gene_targets": int(panel["num_gene_targets"])}
    adata.uns["xenium_feature_types"] = {str(t): int(n) for t, n in pd.Series(types).value_counts().items()}
    return adata


def _column(df: pd.DataFrame, candidates, required=True):
    """The column of the first candidate, in candidate order: exact names first (an AtoMx metadata file can hold the
    integer cell_ID and a string cell_id side by side, in either order), then a name that differs only by case, which
    must be unique (several case variants of a candidate raise a KeyError)."""
    for c in candidates:
        if c in df.columns:
            return c
    by_case = {}
    for column in df.columns:
        by_case.setdefault(str(column).lower(), []).append(column)
    for c in candidates:
        matches = by_case.get(c.lower(), [])
        if len(matches) > 1:
            raise KeyError(f"the columns {matches} match {c!r} only up to case (ambiguous)")
        if matches:
            return matches[0]
    if required:
        raise KeyError(f"none of {candidates} in the columns {list(df.columns)[:40]}")
    return None


def cosmx_slide_file(folder: Path, slide: str, kind: str) -> Path:
    """The flat file `<slide>_<kind>.csv.gz` (or `.csv`) of a slide folder; exactly one must exist (a glob such as
    `<slide>_exprMat_file.csv*` would also match marker or partial files)."""
    found = [Path(folder) / f"{slide}_{kind}{suffix}" for suffix in (".csv.gz", ".csv")]
    found = [path for path in found if path.is_file()]
    if len(found) != 1:
        raise FileNotFoundError(f"{folder}: expected one {slide}_{kind}.csv[.gz], found {[p.name for p in found]}")
    return found[0]


def read_cosmx_slide(folder: Path, slide: str, chunksize: int = 50_000):
    """Raw counts (cells x genes, CSR int64) of one CosMx slide, without cell_ID 0 rows; negative-probe and system-control
    columns go to obs (sums), not to X; coordinates in um (x_slide_mm/y_slide_mm x 1000 if the metadata has them, else
    global px x COSMX_UM_PER_PX) and slide mm (for the tumour rules). uns['cosmx_columns'] describes the files (for
    --inspect)."""
    import anndata as ad

    folder = Path(folder)
    expr_path = cosmx_slide_file(folder, slide, "exprMat_file")
    meta_path = cosmx_slide_file(folder, slide, "metadata_file")
    blocks, keys, neg, sysc, genes = [], [], [], [], None
    n_columns, n_zero_rows, id_columns = 0, 0, []
    id_names = {name.lower() for name in COSMX_ID_COLUMNS}
    for chunk in pd.read_csv(expr_path, chunksize=chunksize):
        fov_c, cell_c = _column(chunk, ["fov"]), _column(chunk, ["cell_ID", "cell_id"])
        n_zero_rows += int((chunk[cell_c] == 0).sum())
        chunk = chunk[chunk[cell_c] != 0]
        if genes is None:
            n_columns = len(chunk.columns)
            # Identifier columns (fov, cell_ID and string ids such as cell or cell_id, in any case) are not genes
            id_columns = [c for c in chunk.columns if c in (fov_c, cell_c) or str(c).lower() in id_names]
            other = [c for c in chunk.columns if c not in id_columns]
            negc = [c for c in other if c.startswith(COSMX_NEGATIVE_PREFIXES)]
            sysc_cols = [c for c in other if c.startswith(COSMX_SYSTEM_PREFIXES)]
            genes = [c for c in other if c not in negc and c not in sysc_cols]
        keys.append(chunk[fov_c].astype(str) + "_" + chunk[cell_c].astype(str))
        blocks.append(sp.csr_matrix(chunk[genes].to_numpy(dtype=np.int64)))
        neg.append(chunk[negc].to_numpy().sum(axis=1) if negc else np.zeros(len(chunk), dtype=np.int64))
        sysc.append(chunk[sysc_cols].to_numpy().sum(axis=1) if sysc_cols else np.zeros(len(chunk), dtype=np.int64))
    if genes is None:
        raise ValueError(f"{expr_path} is empty")
    X = sp.vstack(blocks).tocsr()
    index = pd.Index(pd.concat(keys).to_numpy(), dtype=str)
    if index.duplicated().any():
        raise ValueError(f"{slide}: {int(index.duplicated().sum())} duplicated (fov, cell_ID) rows in {expr_path.name}")
    meta = pd.read_csv(meta_path)
    m_fov, m_cell = _column(meta, ["fov"]), _column(meta, ["cell_ID", "cell_id"])
    meta.index = pd.Index(meta[m_fov].astype(str) + "_" + meta[m_cell].astype(str), dtype=str)
    if meta.index.duplicated().any():
        raise ValueError(f"{slide}: {int(meta.index.duplicated().sum())} duplicated (fov, cell_ID) rows in "
                         f"{meta_path.name}")
    if not index.isin(meta.index).all():
        raise ValueError(f"{slide}: {int((~index.isin(meta.index)).sum())} expression rows without metadata")
    meta = meta.loc[index]
    obs = pd.DataFrame(index=pd.Index([f"{slide}_{k}" for k in index], dtype=str))
    obs["original_cell_id"] = obs.index.to_numpy()
    obs["slide"] = slide
    obs["fov"] = meta[m_fov].to_numpy()
    obs["cell_ID"] = meta[m_cell].to_numpy()
    obs["negprobe_counts"] = np.concatenate(neg)
    obs["systemcontrol_counts"] = np.concatenate(sysc)
    for c in COSMX_METADATA_COLUMNS:
        col = _column(meta, [c], required=False)
        if col is not None:
            obs[c] = meta[col].to_numpy()
    if "x_slide_mm" in obs and "y_slide_mm" in obs:
        coordinate_source = "x_slide_mm/y_slide_mm"
    elif "CenterX_global_px" in obs:
        obs["x_slide_mm"] = obs["CenterX_global_px"] * COSMX_UM_PER_PX / 1000
        obs["y_slide_mm"] = obs["CenterY_global_px"] * COSMX_UM_PER_PX / 1000
        coordinate_source = "CenterX/Y_global_px x 0.12028 um (check against the tumour rules)"
    else:
        raise KeyError(f"{slide}: no slide or global coordinates in the metadata ({list(meta.columns)[:40]})")
    adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=pd.Index(genes, dtype=str)))
    um = obs[["x_slide_mm", "y_slide_mm"]].to_numpy(dtype=np.float64) * 1000
    adata.obsm["spatial_um"] = um.astype(np.float32)
    # Corpus convention for CosMx (extract_utils.pre_process_cosmx): obsm['spatial'] in global px
    adata.obsm["spatial"] = (obs[["CenterX_global_px", "CenterY_global_px"]].to_numpy(dtype=np.float64)
                             if "CenterX_global_px" in obs else um / COSMX_UM_PER_PX).astype(np.float32)
    adata.uns["cosmx_columns"] = {"genes": len(genes), "negative_probes": negc, "system_controls": sysc_cols,
                                  "expression_columns": n_columns,
                                  "expression_id_columns": [str(c) for c in id_columns],
                                  "metadata_id_columns": [str(m_fov), str(m_cell)], "n_cell_id_0_rows": n_zero_rows,
                                  "combined_gene_names": [g for g in genes if "/" in g or " " in g],
                                  "metadata_columns": [str(c) for c in meta.columns],
                                  "coordinate_source": coordinate_source}
    return adata


def assign_cosmx_tumours(obs: pd.DataFrame, slide: str, min_share: float = 0.99) -> tuple[pd.Series, pd.DataFrame]:
    """Tumour of every cell of a slide by FOV: the FOV's cells must satisfy one tumour rule of the slide (>= min_share of
    them) and no other; a FOV whose cells satisfy no rule of the slide at all takes the slide's elimination tumour
    (COSMX_ELIMINATION_TUMOUR, the bladder block of S1). Returns the per-cell tumour (None for FOVs with a problem) and
    the per-FOV table for --inspect (problem: several rules, partly in the area of a rule, or no rule; note: a FOV
    assigned to one rule whose cells also lie partly in the area of an overlapping rule, e.g. S1 Breast y < 6.5 and Lung
    y > 6 & x > 7.5; not blocking, but the least certain assignments, so the user reviews them)."""
    rules = {t: f for t, (s, f) in COSMX_TUMOUR_RULES.items() if s == slide}
    if not rules:
        raise ValueError(f"no tumour rules for the CosMx slide {slide}")
    rows = []
    for fov, d in obs.groupby("fov", sort=True):
        x, y = d["x_slide_mm"].to_numpy(), d["y_slide_mm"].to_numpy()
        shares = {t: float(np.mean(f(x, y))) for t, f in rules.items()}
        hits = [t for t, s in shares.items() if s >= min_share]
        partial = [t for t, s in shares.items() if 0 < s < min_share]
        tumour, problem, note = None, None, None
        if len(hits) == 1:
            tumour = hits[0]
            if partial:
                note = (f"review: also partly in the area of {partial} (shares "
                        f"{', '.join(f'{t} {shares[t]:.3f}' for t in partial)})")
        elif hits:
            problem = f"several rules {hits}"
        elif partial:
            problem = f"partly in the area of {partial}"
        elif slide in COSMX_ELIMINATION_TUMOUR:
            tumour = COSMX_ELIMINATION_TUMOUR[slide]
        else:
            problem = "no rule"
        rows.append({"slide": slide, "fov": fov, "n_cells": len(d), "x_mm": float(np.median(x)),
                     "y_mm": float(np.median(y)), **{f"share_{t}": s for t, s in shares.items()},
                     "tumour": tumour, "problem": problem, "note": note})
    table = pd.DataFrame(rows)
    tumour_of = dict(zip(table["fov"], table["tumour"]))
    return obs["fov"].map(tumour_of), table


def fov_edge_flags(obs: pd.DataFrame) -> np.ndarray:
    lo, hi = COSMX_FOV_EDGE_PX
    x, y = obs["CenterX_local_px"].to_numpy(), obs["CenterY_local_px"].to_numpy()
    return (x < lo) | (x > hi) | (y < lo) | (y > hi)


def cross_fov_duplicates(xy_um: np.ndarray, fov: np.ndarray, total_counts: np.ndarray, radius_um: float = 2.0):
    """Cells of two different FOVs whose centroids are within radius_um (the same cell segmented in overlapping FOVs):
    the one with fewer counts (ties: the later row) is marked for removal."""
    from scipy.spatial import cKDTree

    pairs = cKDTree(xy_um).query_pairs(radius_um, output_type="ndarray")
    pairs = pairs[fov[pairs[:, 0]] != fov[pairs[:, 1]]]
    drop = np.zeros(len(xy_um), dtype=bool)
    for i, j in pairs:
        if drop[i] or drop[j]:
            continue
        drop[j if total_counts[j] <= total_counts[i] else i] = True
    return drop, len(pairs)


def cosmx_rule_minima(obs: pd.DataFrame, slide: str) -> dict:
    """The reference of the authors' CosMx shift for each tumour rule of a slide: alignment_cosmx_xenium.R keeps the
    cells of the slide that satisfy the tumour's rule (filter_cosmx) and min-shifts x_slide_mm and y_slide_mm over them,
    and its fitted shifts (COSMX_XENIUM_ALIGNMENT) hold relative to that minimum. Computed over every cell of `obs`, the
    slide as read (before FOV overrides and cross-FOV deduplication). Returns {tumour: {"min_mm": [x, y] (None if no
    cell satisfies the rule), "n_cells": cells satisfying the rule}}; the elimination tumour has no rule, no entry."""
    x, y = obs["x_slide_mm"].to_numpy(dtype=np.float64), obs["y_slide_mm"].to_numpy(dtype=np.float64)
    minima = {}
    for tumour, (rule_slide, rule) in COSMX_TUMOUR_RULES.items():
        if rule_slide != slide:
            continue
        inside = np.asarray(rule(x, y), dtype=bool)
        minima[tumour] = {"min_mm": [float(x[inside].min()), float(y[inside].min())] if inside.any() else None,
                          "n_cells": int(inside.sum())}
    return minima


def shared_area_reference(cosmx_slide_mm: np.ndarray, reference_min_mm) -> dict:
    """The record of the CosMx shift reference of a tumour (alignment QC, --inspect): the minimum of the tumour's FOV
    cells (`cosmx_slide_mm`, the FOV boxes), the rule minimum (cosmx_rule_minima; the shift is relative to it) and their
    offset in um (FOV-set minus rule minimum; non-zero when FOVs straddle the rule boundary or reach into the area of
    an overlapping rule, e.g. S1 Breast FOVs at 6 < y < 6.5 mm and x > 7.5 mm, or an override)."""
    fov_set = np.asarray(cosmx_slide_mm, dtype=np.float64).min(axis=0)
    rule = np.asarray(reference_min_mm, dtype=np.float64)
    return {"cosmx_fov_set_min_mm": [round(float(v), 6) for v in fov_set],
            "cosmx_rule_min_mm": [round(float(v), 6) for v in rule],
            "rule_min_offset_um": [round(float(v), 1) for v in (fov_set - rule) * 1000]}


def xenium_in_cosmx_fovs(xenium_xy_um: np.ndarray, cosmx_slide_mm: np.ndarray, cosmx_fov: np.ndarray, tumour: str,
                         reference_min_mm):
    """The authors' shared area (alignment_cosmx_xenium.R): rotate the Xenium centroids, shift the CosMx slide
    coordinates relative to `reference_min_mm` (the tumour's rule minimum, cosmx_rule_minima: the authors' fitted shifts
    hold relative to it, not to the minimum of the FOV cells), and give each Xenium cell the CosMx FOV whose bounding
    box (of its shifted cells: the tumour's FOV cells `cosmx_slide_mm`) contains it ('out' otherwise). Only for the
    17986017 Xenium bundles (no multimodal segmentation), with the CosMx cells of one tumour."""
    reference = np.asarray(reference_min_mm, dtype=np.float64)  # None gives nan (refused)
    if reference.shape != (2,) or not np.isfinite(reference).all():
        raise ValueError(f"{tumour}: reference_min_mm must be the (x, y) slide mm of the tumour's rule minimum "
                         f"(cosmx_rule_minima), not {reference_min_mm!r}")
    angle, shift_x, shift_y = COSMX_XENIUM_ALIGNMENT[tumour]
    if tumour in ("Bladder", "Colorectal"):
        # The authors' script has extra steps here (Bladder: a second block rotated by 2 degrees; Colorectal: CosMx
        # cells above a fitted line removed). The Colorectal filter only drops CosMx cells that lie outside the Xenium
        # tissue; it does not move the FOV boxes.
        pass
    theta = -angle * np.pi / 180
    xy = xenium_xy_um - xenium_xy_um.min(axis=0)
    xr = xy[:, 0] * np.cos(theta) - xy[:, 1] * np.sin(theta)
    yr = xy[:, 0] * np.sin(theta) + xy[:, 1] * np.cos(theta)
    xr, yr = xr - xr.min(), yr - yr.min()
    cos_um = (cosmx_slide_mm - reference) * 1000 + np.array([shift_x, shift_y])
    out = np.full(len(xr), "out", dtype=object)
    for f in np.unique(cosmx_fov):
        c = cos_um[cosmx_fov == f]
        inside = (xr >= c[:, 0].min()) & (xr <= c[:, 0].max()) & (yr >= c[:, 1].min()) & (yr <= c[:, 1].max())
        out[inside] = str(f)
    return out


def shared_area(xenium_fov: np.ndarray, cosmx_fov: np.ndarray,
                min_xenium_cells: int = SHARED_AREA_MIN_XENIUM_CELLS,
                ratio_range: tuple = ALIGNMENT_RATIO_RANGE) -> dict:
    """The shared area of a tumour's 17986017 Xenium section and its CosMx section (rule R1-d), from the CosMx FOV box of
    each Xenium cell (`xenium_fov`, xenium_in_cosmx_fovs: 'out' outside every box) and the FOV of each CosMx cell: the
    CosMx FOVs whose box holds >= min_xenium_cells Xenium cells, the Xenium cells in these boxes and the CosMx cells of
    these FOVs; the alignment QC passes if the ratio of the two cell numbers lies in ratio_range. Returns the per-cell
    results and the QC record."""
    xenium_fov = np.asarray(xenium_fov).astype(str)
    counts = pd.Series(xenium_fov[xenium_fov != "out"], dtype=object).value_counts()
    shared_fovs = sorted(str(f) for f, n in counts.items() if n >= min_xenium_cells)
    cosmx_fov_str = np.asarray(cosmx_fov).astype(str)
    cosmx_in = np.isin(cosmx_fov_str, shared_fovs)
    xenium_in = np.isin(xenium_fov, shared_fovs)
    n_xenium, n_cosmx = int(xenium_in.sum()), int(cosmx_in.sum())
    ratio = n_xenium / n_cosmx if n_cosmx else None
    passed = bool(ratio is not None and ratio_range[0] <= ratio <= ratio_range[1])
    qc = {"xenium_cells_in_fovs": n_xenium, "cosmx_cells_in_fovs": n_cosmx,
          "ratio": None if ratio is None else round(float(ratio), 4), "pass": passed,
          "n_cosmx_fovs": int(len(np.unique(cosmx_fov_str))), "n_shared_fovs": len(shared_fovs),
          "shared_fovs": shared_fovs, "min_xenium_cells": int(min_xenium_cells), "ratio_range": list(ratio_range)}
    return {"xenium_fov": xenium_fov, "xenium_in": xenium_in, "cosmx_in": cosmx_in, "qc": qc}
