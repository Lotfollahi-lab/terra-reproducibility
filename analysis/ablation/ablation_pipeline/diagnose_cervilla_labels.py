#!/usr/bin/env python
"""
Read-only diagnostic of the pre-registered Cervilla labels (cell_class, niche_class) for the user's label-QC decision
(SPEC 9.4: the user reviews the label QC before any embedding job; at most one documented revision, from QC only, which
reruns the prep and the tokenization). Run it after prepare_cervilla_data.py (FARM_metatoken.md step 5) and before the
tokenization (step 6). It writes nothing except the optional --out_json. Job 905746 (2026-12-17, R0 labels) decided the
revision (amendment B7: cell_class = the per-cell call); run again on the rerun prep, it checks the revised labels.

Inputs: the 12 silver files of the prep (<silver folder>/*.h5ad: counts in X, the label columns in obs, obsm spatial_um,
uns label_genes / label_constants / label_qc) and its sections JSON (marker_scaling q, md5s, the code record). Code:
cervilla_labels.py and the metatoken modules are imported from --code_dir, the export the prep ran from (its
analysis/ablation/ablation_pipeline and analysis/inference; e9a73020 for the R0 labels of job 905746); registered
functions are called, not rewritten, and no bytecode is written into --code_dir. Only the label-gene entries of X are
kept (read in row chunks).

Report (stdout, between "=== DIAGNOSE CERVILLA LABELS" and "=== END DIAGNOSE CERVILLA LABELS"; about 255 lines
of at most 300 characters):
- Provenance: code_dir REPRO_COMMIT and cervilla_labels.py sha1 against the prep's code record, silver md5s against the
  sections JSON, label constants against the silver uns.
- V0 self-check: label_gene_counts, cell_class_call, cell_class and niche_class recomputed with the registered functions
  on the silver counts must equal the stored values. cell_class follows the label rule of the imported cervilla_labels
  (named in the V0 line): final_classes if the module has it (amendment B7: cell_class = the per-cell call), else the
  R0 cluster majority (exports before B7, e.g. e9a73020), both on the STORED label_cluster (Leiden is not rerun, and no
  variant changes the clustering). The stored floats (the 8 class scores, q99 of the sections JSON, nn10_dist_um) must
  be within Q_REL_TOL / SCORE_ABS_TOL / NN10_ABS_TOL_UM (exact counts printed too); the emulation's own pieces (variant
  scorer, label_values fast path, selection-key test vectors) must equal the registered ones; and the provenance must
  hold, as it alone covers the Leiden step (not rerun): silver md5 = sections JSON (unless --no_md5), cervilla_labels.py
  sha1 = the prep's code record, uns label_constants and the label_qc constants = the registered constants, uns
  label_qc = the sections JSON. The agreement is printed per column and every failed item is listed. Exit code 3 if the
  self-check fails (the report is printed all the same).
- A (whole sections, as the label QC): A1 the Unassigned decomposition (low information s < min_label_counts;
  informative with top score < call_min_score; top >= call_min_score but margin < call_min_margin; called) and the
  cluster step (Unassigned calls rescued, calls overwritten: cell_class against the call, so both 0 under the call
  rule), quantiles of s, shares with s >= 5/10/20/50, nn10 > 100 um, Unassigned neighbours; A2 per class: cells,
  own-call share, rescued cells (own top class = the class; class score 0), calls overwritten away; A3 overwritten
  calls vs kept calls (own score, own markers detected, final-class score, distance to the nearest cell called the
  final class); A4 spatial clustering of rare-class calls (another call of the class within 50 um, vs a permutation
  among the called cells); A5 breast EPCAM+ cells (ESR1/PGR/AR/ERBB2).
- B (population P: CosMx and xmt1 cells in the shared area without fov_edge; xmt2 / x5k whole sections; a CosMx /
  xmt1 section without any shared-area cell falls back to the whole section, marked * in A5 and B2): B1 per marker
  and section the detection rate (>= 1 count) among the P cells and the informative P cells, the q99 of the sections
  JSON and the median y of the positive cells; B2 (rows of B1) n P and the q = log1p(S) ceiling; B3 class-score shares
  >= 0.1 / >= 0.2 among the informative P cells.
- C: the stored Leiden clusters (sizes, clusters with >= cluster_min_assigned calls, majority clusters, cells covered,
  the largest cluster and its low-information share, informative cells without a marker count, the agreement of the
  calls with the cluster majority = the label QC's call_vs_cluster_agreement; under the call rule the majority is QC
  only).
- D: every Cervilla contrast of registry.yaml with the registered selection (selection_keys, select_set: quota label,
  eligibility, exclude, embed_cap per (section, label, eligibility group); contrast_cells / balanced_strata, unit_counts,
  nested_in_cap, MIN_UNITS_PRIMARY) on the silver cells. The builder joins the tokenized rows to the silver obs by
  cell_id, and check (c) of step 6 makes the rows exactly the silver cells, so the counts are those of the step-8 cell
  set (row order only breaks key ties: the number of duplicate keys is printed).
- E (--variants only): the candidate revisions of the label-QC review, from the cached intermediates and the stored
  label_cluster: per section the Unassigned shares and the cluster step; per variant the class shares per platform and
  tumour and the primary and niche contrasts with the registered selection. V0 = registered (the stored labels). The
  JSON (--out_json) holds every number (label_rule: the rule of V0), also per variant the A1 shares and class / niche
  counts, and the cross-tables cell_class x (in_shared_area, fov_edge) and cell_class x niche_class per section.

Usage (farm22; the TERRA venv the prep used; Python >= 3.10):
    python -B diagnose_cervilla_labels.py --code_dir /nfs/team361/sb75/review_exports/metatoken_integration \\
        [--silver_folder /lustre/scratch126/cellgen/lotfollahi/DATASETS/silver/cervilla_xc_3p] [--sections_json ...] \\
        [--variants [R1,R2,...]] [--out_json diagnose.json] [--no_md5]
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # never write __pycache__ into the --code_dir export (it must stay a copy of its commit)

import argparse  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform as platform_module  # noqa: E402
import resource  # noqa: E402
import socket  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402

DEFAULT_CODE_DIR = "/nfs/team361/sb75/review_exports/metatoken_integration"
DEFAULT_SILVER_FOLDER = "/lustre/scratch126/cellgen/lotfollahi/DATASETS/silver/cervilla_xc_3p"
CELL_SET = "cervilla"
REPORT_BEGIN = "=== DIAGNOSE CERVILLA LABELS"
REPORT_END = "=== END DIAGNOSE CERVILLA LABELS"
MAX_LINE = 300
CHUNK_ROWS = 20_000            # silver rows per read of X (only the label-gene entries are kept)
NEAR_UM = 50.0                 # A4: another call of the same class within this distance
NULL_PERMUTATIONS = 3          # A4: random subsets of the called cells (seeds 0..)
FOV_MIN_CELLS = 50             # D: a shared FOV enters the FOV correlation with >= this many cells on both platforms
MIN_FOVS = 5
TRANSITIONS_PER_SECTION = 5    # A3: call -> final transitions per section (rare classes first), each >= MIN_TRANSITION
MIN_TRANSITION = 10
# V0 self-check: the labels and label_gene_counts must be equal; the stored floats (q99 in the sections JSON, the
# float32 scores and nn10_dist_um) within these tolerances (libm / SIMD builds can differ in the last bit between nodes)
Q_REL_TOL = 1e-9
SCORE_ABS_TOL = 1e-6
NN10_ABS_TOL_UM = 1e-3
RARE_CLASSES = ("T_NK", "B", "plasma", "myeloid", "mast")
BREAST_GENES = ("ESR1", "PGR", "AR", "ERBB2")
PLATFORM_ORDER = ("cosmx", "xmt1", "xmt2", "x5k")
TUMOUR_ORDER = ("Breast", "Lung", "Colorectal")
ABBR = {"epithelial": "ep", "stromal": "st", "endothelial": "en", "T_NK": "T", "B": "B", "plasma": "pl",
        "myeloid": "my", "mast": "ma", "tumour-rich": "tr", "stroma-rich": "sr", "immune-rich": "ir", "mixed": "mx",
        "Unassigned": "U"}
# The candidate revisions of the label-QC review (label-mechanism analysis, 2026-12-16): name -> (description, spec).
# The expected effects in brackets come from that analysis's SYNTHETIC sections (assumed expression, not fitted to the
# real data), so they are hypotheses for the user's QC decision, never a verdict: the report prints the real numbers.
# spec: majority none (cell_class = the call; the registered rule since amendment B7) / all (the R0 rule; the default
# of a spec without majority, so R3 and R4 keep the R0 cluster majority, as in job 905746) / fill (the cluster class
# fills only Unassigned informative cells) / fill_agree (fill only if the cell's own top-scoring class is the cluster
# class); informative_q (q99 over the informative positive cells); agg top2 (mean of the 2 largest y of the class);
# call_min_score, niche_min_assigned (constants).
VARIANTS = {
    "R1": ("cell_class = the per-cell call; label_cluster kept for QC only (no rescue, no overwrite)",
           {"majority": "none"}),
    "R1n3": ("R1 with niche_min_assigned 3 (keeps niche labels where the cell-level Unassigned share is high)",
             {"majority": "none", "niche_min_assigned": 3}),
    "R2": ("the cluster class fills only Unassigned informative cells; called cells keep their call",
           {"majority": "fill"}),
    "R2b": ("R2, filled only if the cell's own top-scoring class (score > 0) is the cluster class",
            {"majority": "fill_agree"}),
    "R3": ("q99 over the informative positive cells (with the R0 cluster majority) [synthetic: more coverage, lower "
           "CosMx rare-class precision]", {"informative_q": True}),
    "R4": ("top-2 marker mean, call_min_score 0.25 (with the R0 cluster majority) [synthetic: more coverage, lower "
           "CosMx rare-class precision]", {"agg": "top2", "call_min_score": 0.25}),
}
OBS_COLUMNS = ("label_gene_counts", "cell_class_call", "label_cluster", "cell_class", "niche_class", "nn10_dist_um",
               "fov_edge", "in_shared_area", "cosmx_fov")
# The cell_class rule of V0 = the rule of the imported cervilla_labels (the code under test): final_classes since
# amendment B7 (2026-12-17; cell_class = the per-cell call), the cluster majority before it (R0 exports, e.g. e9a73020)
RULE_CALL = "call"
RULE_MAJORITY = "cluster majority"
RULE_TEXT = {RULE_CALL: "call, final_classes of the export (amendment B7)",
             RULE_MAJORITY: "cluster majority, R0 (the export has no final_classes)"}


# ----------------------------------------------------------------------------------------------------- formatting

class Report:
    """The printed report: lines longer than MAX_LINE are wrapped at the last ' | ', else ', ', else ' ' (a hard cut
    only without any of them); continuation lines start with '  '."""

    def __init__(self):
        self.lines = []

    def __call__(self, line: str = ""):
        line = str(line)
        while len(line) > MAX_LINE:
            for sep, keep in ((" | ", 0), (", ", 1), (" ", 0)):
                cut = line.rfind(sep, 0, MAX_LINE - keep)
                if cut > MAX_LINE // 3:
                    break
            else:
                cut, sep, keep = MAX_LINE, "", 0
            self.lines.append(line[:cut + keep])
            line = "  " + line[cut + len(sep):]
        self.lines.append(line)


def fr(v, digits: int = 3) -> str:
    """A share as '.123' (1 as '1.000'); '-' for None / nan."""
    if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
        return "-"
    s = f"{float(v):.{digits}f}"
    if s.startswith("0."):
        return s[1:]
    if s.startswith("-0."):
        return "-" + s[2:]
    return s


def fn(v) -> str:
    """A count; >= 10,000 as '22k' / '1.3M'."""
    if v is None:
        return "-"
    v = int(v)
    if v < 10_000:
        return str(v)
    if v < 1_000_000:
        return f"{v / 1000:.0f}k"
    return f"{v / 1e6:.1f}M"


def fx(v, digits: int = 2) -> str:
    if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
        return "-"
    return f"{float(v):.{digits}f}"


def med(values) -> float:
    values = np.asarray(values, dtype=np.float64)
    return float(np.median(values)) if len(values) else float("nan")


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [jsonable(v) for v in value.tolist()]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def log(text: str):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", file=sys.stderr, flush=True)


def peak_rss_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1e9 if sys.platform == "darwin" else rss * 1024 / 1e9


def file_hash(path: Path, algorithm: str, chunk: int = 1 << 24) -> str:
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------------- code_dir

def load_code(code_dir: Path) -> types.SimpleNamespace:
    """cervilla_labels and the metatoken modules of the export (never copies next to this script)."""
    pipeline = code_dir / "analysis" / "ablation" / "ablation_pipeline"
    inference = code_dir / "analysis" / "inference"
    for folder in (pipeline, inference):
        if not folder.is_dir():
            raise SystemExit(f"ERROR: {folder} is not a folder: --code_dir must be the export root (it holds analysis/)")
    here = str(Path(__file__).resolve().parent)
    sys.path[:] = [p for p in sys.path if p not in ("", ".", here)]
    sys.path.insert(0, str(pipeline))
    sys.path.insert(0, str(inference))
    import cervilla_labels as L
    import metatoken_cellsets as cs
    import metatoken_decision as md
    import metatoken_integration_metrics as mim
    import metatoken_metrics_core as mc
    modules = {"cervilla_labels": L, "metatoken_cellsets": cs, "metatoken_metrics_core": mc,
               "metatoken_integration_metrics": mim, "metatoken_decision": md}
    for name, module in modules.items():
        path = Path(module.__file__).resolve()
        if code_dir.resolve() not in path.parents:
            raise SystemExit(f"ERROR: {name} was imported from {path}, not from --code_dir {code_dir}")
    commit_file = code_dir / "REPRO_COMMIT"
    return types.SimpleNamespace(L=L, cs=cs, mc=mc, mim=mim, md=md, pipeline=pipeline, inference=inference,
                                 commit=commit_file.read_text().strip() if commit_file.exists() else "unknown",
                                 labels_sha1=file_hash(Path(L.__file__), "sha1"))


# ----------------------------------------------------------------------------------------------------- reading

def read_label_counts(path: Path, genes: list, chunk_rows: int, read_elem) -> tuple:
    """Counts of `genes` (cells x genes, CSR float64, in the order of `genes`) read from the silver X in row chunks
    (only the label-gene entries are kept), and a record of X."""
    import h5py

    with h5py.File(path, "r") as f:
        var = f["var"]
        var_names = np.asarray(read_elem(var[var.attrs.get("_index", "_index")])).astype(str)
        position = {g: i for i, g in enumerate(var_names)}
        missing = [g for g in genes if g not in position]
        if missing:
            raise SystemExit(f"ERROR: {path}: label genes {missing} are not in var_names")
        lookup = np.full(len(var_names), -1, dtype=np.int64)
        for j, g in enumerate(genes):
            lookup[position[g]] = j
        X = f["X"]
        if isinstance(X, h5py.Dataset):  # dense X (not expected)
            n = int(X.shape[0])
            cols = np.array([position[g] for g in genes])
            order = np.argsort(cols)
            block = np.asarray(X[:, cols[order]], dtype=np.float64)
            dense = np.empty_like(block)
            dense[:, order] = block
            out = sp.csr_matrix(dense)
            record = {"encoding": "dense", "n_vars": len(var_names), "nnz": int(np.count_nonzero(block)),
                      "dtype": str(X.dtype)}
        else:
            encoding = X.attrs.get("encoding-type", "")
            encoding = encoding.decode() if isinstance(encoding, bytes) else str(encoding)
            shape = tuple(int(v) for v in X.attrs["shape"])
            n = shape[0]
            indptr = np.asarray(X["indptr"][:], dtype=np.int64)
            rows, cols, data = [], [], []
            if encoding == "csr_matrix":
                for start in range(0, n, chunk_rows):
                    stop = min(n, start + chunk_rows)
                    lo, hi = int(indptr[start]), int(indptr[stop])
                    if hi == lo:
                        continue
                    sel = lookup[np.asarray(X["indices"][lo:hi], dtype=np.int64)]
                    keep = sel >= 0
                    if not keep.any():
                        continue
                    values = np.asarray(X["data"][lo:hi])
                    row = np.repeat(np.arange(start, stop, dtype=np.int64), np.diff(indptr[start:stop + 1]))
                    rows.append(row[keep])
                    cols.append(sel[keep])
                    data.append(values[keep].astype(np.float64))
            elif encoding == "csc_matrix":
                for j, g in enumerate(genes):
                    c = position[g]
                    lo, hi = int(indptr[c]), int(indptr[c + 1])
                    rows.append(np.asarray(X["indices"][lo:hi], dtype=np.int64))
                    cols.append(np.full(hi - lo, j, dtype=np.int64))
                    data.append(np.asarray(X["data"][lo:hi]).astype(np.float64))
            else:
                raise SystemExit(f"ERROR: {path}: X has encoding {encoding!r} (csr_matrix expected)")

            def cat(parts, dtype):
                return np.concatenate(parts) if parts else np.zeros(0, dtype=dtype)

            out = sp.csr_matrix((cat(data, np.float64), (cat(rows, np.int64), cat(cols, np.int64))),
                                shape=(n, len(genes)), dtype=np.float64)
            record = {"encoding": encoding, "n_vars": len(var_names), "nnz": int(X["data"].shape[0]),
                      "dtype": str(X["data"].dtype)}
    out.sum_duplicates()
    out.eliminate_zeros()
    out.sort_indices()
    record["integer_counts"] = bool(np.all(np.mod(out.data, 1) == 0))
    return out, record


def read_section(code, path: Path, chunk_rows: int) -> dict:
    """obs columns, the spatial coordinates label_section used, uns and the label-gene counts of one silver file."""
    import h5py

    cs, L = code.cs, code.L
    read_elem = cs._read_elem()
    columns = OBS_COLUMNS + tuple(f"score_{k}" for k in L.CLASSES)
    silver = cs.read_silver(str(path), columns, obsm_keys=("spatial", "spatial_um"))
    obs = silver["obs"]
    absent = [c for c in columns if c not in obs.columns]
    if absent:
        raise SystemExit(f"ERROR: {path}: obs has no {absent}")
    # label_section: obsm spatial_um if present, else spatial (CosMx silver: spatial in px, spatial_um in um)
    key = "spatial_um" if "spatial_um" in silver["obsm"] else "spatial"
    if key not in silver["obsm"]:
        raise SystemExit(f"ERROR: {path}: no obsm['spatial_um'] or obsm['spatial']")
    uns = {}
    with h5py.File(path, "r") as f:
        for k in ("section", "platform", "tumour", "dataset_id", "batch", "label_qc", "label_constants", "label_genes"):
            if "uns" in f and k in f["uns"]:
                uns[k] = read_elem(f["uns"][k])
    for k in ("section", "platform", "tumour", "dataset_id", "batch", "label_qc"):
        value = uns.get(k)
        value = value.item() if hasattr(value, "item") else value
        uns[k] = value.decode() if isinstance(value, bytes) else (None if value is None else str(value))
    uns["label_constants"] = {k: (v.item() if hasattr(v, "item") else v)
                              for k, v in (uns.get("label_constants") or {}).items()}
    genes = [g.decode() if isinstance(g, bytes) else str(g)
             for g in np.asarray(uns.get("label_genes", [])).tolist()] or list(L.LABEL_GENES)
    X, x_record = read_label_counts(path, genes, chunk_rows, read_elem)
    xy_full = np.asarray(silver["obsm"][key], dtype=np.float64)
    return {"obs": obs, "xy_full": xy_full, "xy": xy_full[:, :2], "spatial_key": key, "uns": uns, "genes": genes,
            "X": X, "x_record": x_record}


# ----------------------------------------------------------------------------------------------------- labels

def class_scores_variant(L, x: sp.csr_matrix, genes: list, c: dict, informative=None, agg: str = "mean"):
    """L.class_scores with the two options of the candidate revisions (otherwise the same arithmetic): q from the
    informative positive cells only (`informative`, R3) and the mean of the 2 largest y of a class (agg 'top2', R4).
    With no option it equals L.class_scores (checked in the self-check)."""
    col = {g: i for i, g in enumerate(genes)}
    xc = x.tocsc()
    n = x.shape[0]
    y, info = {}, {}
    for cls, markers in L.MARKERS.items():
        for g in markers:
            if g in y:
                continue
            if g not in col:
                y[g], info[g] = None, {"status": "absent"}
                continue
            v = xc[:, col[g]]
            keep = v.data > 0
            if informative is not None:
                keep = keep & informative[v.indices]
            pos = v.data[keep]
            if len(pos) < c["min_positive_cells"]:
                y[g], info[g] = None, {"status": "too few positive cells", "n_positive": int(len(pos))}
                continue
            q = float(np.quantile(pos, c["scale_quantile"]))
            yy = np.zeros(n)
            yy[v.indices] = np.minimum(1.0, v.data / q)
            y[g], info[g] = yy, {"status": "ok", "n_positive": int(len(pos)), "q": q}
    scores = {}
    for cls, markers in L.MARKERS.items():
        if agg == "mean":
            scores[cls] = np.mean([y[g] if y[g] is not None else np.zeros(n) for g in markers], axis=0)
        else:
            Y = np.stack([y[g] if y[g] is not None else np.zeros(n) for g in markers], axis=1)
            scores[cls] = np.sort(Y, axis=1)[:, -2:].mean(axis=1)
    return pd.DataFrame(scores), info


def own_top_class(L, scores: pd.DataFrame) -> np.ndarray:
    """The cell's own top-scoring class (first maximum, as call_cells' stable order); Unassigned if all scores are 0."""
    S = scores[L.CLASSES].to_numpy()
    return np.where(S.max(axis=1) > 0, np.array(L.CLASSES, dtype=object)[S.argmax(axis=1)], L.UNASSIGNED)


def label_rule(L) -> str:
    """The cell_class rule of a label module: RULE_CALL if it has final_classes (amendment B7), else RULE_MAJORITY."""
    return RULE_CALL if callable(getattr(L, "final_classes", None)) else RULE_MAJORITY


def v0_classes(L, calls: np.ndarray, clusters: np.ndarray, low: np.ndarray, c: dict) -> tuple:
    """cell_class by the label module's own rule, and the cluster majority with its table (QC): (rule, final,
    cluster_final, cluster_table). With final_classes, final is its result (the calls); without it, the R0 rule: final =
    the cluster majority."""
    rule = label_rule(L)
    if rule == RULE_CALL:
        final, cluster_final, cluster_table = L.final_classes(calls, clusters, low, c)
    else:
        cluster_final, cluster_table = L.cluster_majority(calls, clusters, low, c)
        final = cluster_final
    return rule, np.asarray(final, dtype=object), np.asarray(cluster_final, dtype=object), cluster_table


def run_variant(L, d: dict, spec: dict) -> dict:
    """The labels of a candidate revision from the section's cached intermediates (stored label_cluster)."""
    U = L.UNASSIGNED
    c = dict(d["c"])
    for key in ("call_min_score", "niche_min_assigned"):
        if key in spec:
            c[key] = spec[key]
    if spec.get("informative_q") or spec.get("agg", "mean") != "mean":
        scores, _ = class_scores_variant(L, d["x"], d["genes"], c, ~d["low"] if spec.get("informative_q") else None,
                                         spec.get("agg", "mean"))
    else:
        scores = d["scores"]
    calls = np.asarray(L.call_cells(scores, d["low"], c), dtype=object)
    majority = spec.get("majority", "all")
    if majority == "none":
        final = calls.copy()
    else:
        cluster_final, _ = L.cluster_majority(calls, d["clusters"], d["low"], c)
        cluster_final = np.asarray(cluster_final, dtype=object)
        if majority == "all":
            final = cluster_final
        elif majority in ("fill", "fill_agree"):
            fill = (calls == U) & (cluster_final != U)
            if majority == "fill_agree":
                fill &= own_top_class(L, scores) == cluster_final
            final = np.where(fill, cluster_final, calls).astype(object)
            final[d["low"]] = U
        else:
            raise ValueError(f"unknown majority {majority!r}")
    niche, _ = L.niche_classes(d["xy_full"], final, c)
    return {"calls": calls, "final": np.asarray(final, dtype=object), "niche": np.asarray(niche, dtype=object),
            "scores": scores, "c": c}


def as_categorical(values, categories) -> pd.Categorical:
    values = np.asarray(values, dtype=object).astype(str)
    unknown = sorted(set(np.unique(values)) - set(categories))
    if unknown:
        raise ValueError(f"labels outside {categories}: {unknown}")
    return pd.Categorical(values, categories=list(categories))


def fast_label_values(cs, series: pd.Series) -> np.ndarray:
    """cs.label_values(series, UNASSIGNED) of a categorical column, through its categories (same values; checked)."""
    cat = series.cat
    mapped = cs.label_values(np.asarray(cat.categories, dtype=object), cs.UNASSIGNED)
    codes = cat.codes.to_numpy()
    out = np.full(len(series), None, dtype=object)
    valid = codes >= 0
    out[valid] = mapped[codes[valid]]
    return out


# ----------------------------------------------------------------------------------------------------- per section

def section_population(platform: str, in_area: np.ndarray, fov_edge: np.ndarray) -> tuple:
    """Population P: CosMx / xmt1 cells in the shared area without fov_edge; xmt2 / x5k the whole section. A CosMx /
    xmt1 section without any shared-area cell falls back to the whole section, flagged (third value True)."""
    if platform in ("cosmx", "xmt1"):
        if in_area.any():
            return in_area & ~fov_edge, "shared area, no fov_edge", False
        return ~fov_edge, "whole section: NO shared-area cell", True
    return ~fov_edge, "whole section" + (", no fov_edge" if fov_edge.any() else ""), False


def canonical_json(value) -> str:
    """Order-independent text of a JSON value (NaN-safe: equal NaNs give equal text)."""
    return json.dumps(value, sort_keys=True, default=str)


def nearest_other_share(xy: np.ndarray, radius: float) -> float:
    """Share of the points whose nearest other point lies within `radius`."""
    from scipy.spatial import cKDTree

    if len(xy) < 2:
        return float("nan")
    dist, _ = cKDTree(xy).query(xy, k=2)
    return float((dist[:, 1] <= radius).mean())


def crosstab_counts(a, b) -> dict:
    t = pd.crosstab(pd.Series(np.asarray(a).astype(str), name="a"), pd.Series(np.asarray(b).astype(str), name="b"))
    return {str(i): {str(j): int(v) for j, v in row.items() if v} for i, row in t.iterrows()}


def diagnose_section(code, section: str, row, data: dict, json_entry: dict, variants: dict) -> tuple:
    """V0 recomputation and self-check, A / B / C statistics, the variant labels; returns (stats, frame part)."""
    from scipy.spatial import cKDTree

    L, cs = code.L, code.cs
    U = L.UNASSIGNED
    obs, xy, uns, genes, X = data["obs"], data["xy"], data["uns"], data["genes"], data["X"]
    n = len(obs)
    c = dict(L.LABEL_CONSTANTS)
    stored_constants = uns.get("label_constants") or {}
    constants_equal = {k: stored_constants.get(k) for k in c} == c
    gi = {g: i for i, g in enumerate(genes)}

    # V0: the registered steps of label_section (the stored label_cluster stands for Leiden); cell_class by the rule of
    # the imported module (the call since amendment B7, the cluster majority in R0 exports); cluster_final = the
    # cluster majority, whose agreement with the calls is the QC field call_vs_cluster_agreement under both rules
    t0 = time.time()
    x, s = L.normalized_label_expression(X)
    low = s < c["min_label_counts"]
    scores, info = L.class_scores(x, genes, c)
    calls = np.asarray(L.call_cells(scores, low, c), dtype=object)
    clusters = np.asarray(obs["label_cluster"].astype(str).to_numpy(), dtype=object)
    rule, final, cluster_final, cluster_table = v0_classes(L, calls, clusters, low, c)
    niche, d10 = L.niche_classes(data["xy_full"], final, c)
    niche = np.asarray(niche, dtype=object)

    # Self-check against the stored columns and the sections JSON
    stored_call = obs["cell_class_call"].astype(str).to_numpy()
    stored_final = obs["cell_class"].astype(str).to_numpy()
    stored_niche = obs["niche_class"].astype(str).to_numpy()
    json_scaling = ((json_entry or {}).get("label_qc") or {}).get("marker_scaling") or {}
    q_diff, q_exact, q_maxrel = [], 0, 0.0
    for g, rec in info.items():
        jrec = json_scaling.get(g, {})
        if rec.get("status") != jrec.get("status"):
            q_diff.append(f"{g} status {rec.get('status')} vs {jrec.get('status')}")
        elif rec.get("status") == "ok":
            jq = jrec.get("q")
            rel = abs(rec["q"] - jq) / max(abs(jq), 1e-300) if isinstance(jq, (int, float)) else float("inf")
            q_exact += int(rec["q"] == jq)
            q_maxrel = max(q_maxrel, rel)
            if rel > Q_REL_TOL:
                q_diff.append(f"{g} q {rec['q']!r} vs {jq!r}")
        else:
            q_exact += 1
    score_dev = np.zeros(n)
    for k in L.CLASSES:
        score_dev = np.maximum(score_dev, np.abs(scores[k].to_numpy(np.float32).astype(np.float64)
                                                 - obs[f"score_{k}"].to_numpy(np.float32).astype(np.float64)))
    nn10_dev = np.abs(d10.astype(np.float32).astype(np.float64)
                      - obs["nn10_dist_um"].to_numpy(np.float32).astype(np.float64))
    variant_scorer_equal = np.array_equal(class_scores_variant(L, x, genes, c)[0][L.CLASSES].to_numpy(),
                                          scores[L.CLASSES].to_numpy())
    label_values_equal = all(np.array_equal(fast_label_values(cs, obs[col].astype("category")),
                                            cs.label_values(obs[col].to_numpy(), cs.UNASSIGNED))
                             for col in ("cell_class", "niche_class"))
    uns_qc = json.loads(uns["label_qc"]) if uns.get("label_qc") else None
    # the constants label_section was called with (label_qc 'constants'): they also cover the Leiden step, which is not
    # recomputed here (the stored label_cluster stands for it)
    qc_constants = uns_qc.get("constants") if isinstance(uns_qc, dict) else None
    check = {
        "n": n,
        "label_gene_counts": int((s.astype(np.int64) != obs["label_gene_counts"].to_numpy(np.int64)).sum()),
        "scores": int((score_dev > SCORE_ABS_TOL).sum()), "scores_inexact": int((score_dev > 0).sum()),
        "scores_maxabs": float(score_dev.max()) if n else 0.0,
        "cell_class_call": int((calls.astype(str) != stored_call).sum()),
        "cell_class": int((final.astype(str) != stored_final).sum()),
        "niche_class": int((niche.astype(str) != stored_niche).sum()),
        "nn10_dist_um": int((nn10_dev > NN10_ABS_TOL_UM).sum()), "nn10_inexact": int((nn10_dev > 0).sum()),
        "nn10_maxabs": float(nn10_dev.max()) if n else 0.0,
        "q": q_diff, "n_q": len(info), "q_exact": q_exact, "q_maxrel": q_maxrel,
        "constants_equal": bool(constants_equal),
        "qc_constants_equal": (isinstance(qc_constants, dict)
                               and {k: qc_constants.get(k) for k in c} == c),
        "variant_scorer_equal": bool(variant_scorer_equal), "label_values_equal": bool(label_values_equal),
        "integer_counts": data["x_record"]["integer_counts"],
        "uns_label_qc_equals_json": (uns_qc is not None and json_entry is not None
                                     and canonical_json(uns_qc) == canonical_json(json_entry.get("label_qc"))),
        "spatial_key": data["spatial_key"], "label_rule": rule}
    t_v0 = time.time() - t0

    # Arrays shared by A / B / C
    S_mat = scores[L.CLASSES].to_numpy()
    srt = np.sort(S_mat, axis=1)
    top, second = srt[:, -1], srt[:, -2]
    inf = ~low
    called = calls != U
    rescued = (calls == U) & (final != U)
    overwritten = called & (final != calls)
    own_top = own_top_class(L, scores)
    Xb = X.copy()
    Xb.data = np.ones_like(Xb.data)
    marker_cols = {k: [gi[g] for g in m if g in gi] for k, m in L.MARKERS.items()}
    n_markers = {k: np.asarray(Xb[:, cols].sum(axis=1)).ravel() for k, cols in marker_cols.items()}
    all_marker_cols = sorted({j for cols in marker_cols.values() for j in cols})
    no_marker = np.asarray(Xb[:, all_marker_cols].sum(axis=1)).ravel() == 0
    fov_edge = obs["fov_edge"].to_numpy(dtype=bool)
    in_area = obs["in_shared_area"].to_numpy(dtype=bool)
    P, population, population_fallback = section_population(row["platform"], in_area, fov_edge)
    tree = cKDTree(xy)
    _, knn = tree.query(xy, k=min(11, n))
    neigh_u = (final[knn[:, 1:]] == U).mean(axis=1) if n > 1 else np.zeros(n)
    is_u = final == U

    # A1
    a1 = {"n": n, "low_info": float(low.mean()),
          "inf_top_lt_min": float((inf & (top < c["call_min_score"])).mean()),
          "inf_margin_lt_min": float((inf & (top >= c["call_min_score"])
                                      & (top - second < c["call_min_margin"])).mean()),
          "called": float(called.mean()), "rescued": float(rescued.mean()), "overwritten": float(overwritten.mean()),
          "cell_class_U": float(is_u.mean()), "niche_U": float((niche == U).mean()),
          "s_quantiles": [float(v) for v in np.quantile(s, [0.1, 0.25, 0.5, 0.75, 0.9])],
          "s_ge": {str(t): float((s >= t).mean()) for t in (5, 10, 20, 50)},
          "nn10_gt_100um": float((d10 > c["niche_max_dist_um"]).mean()),
          "u_neighbours_of_u": float(neigh_u[is_u].mean()) if is_u.any() else float("nan"),
          "u_neighbours_of_assigned": float(neigh_u[~is_u].mean()) if (~is_u).any() else float("nan"),
          "partition_ok": bool(np.array_equal(called, inf & (top >= c["call_min_score"])
                                              & (top - second >= c["call_min_margin"])))}

    # A2 per class
    a2 = {}
    for k in L.CLASSES:
        fk = final == k
        rk = rescued & fk
        a2[k] = {"n_final": int(fk.sum()), "own_call_share": float((calls[fk] == k).mean()) if fk.any() else None,
                 "n_calls": int((calls == k).sum()), "n_rescued": int(rk.sum()),
                 "rescued_own_top_agrees": float((own_top[rk] == k).mean()) if rk.any() else None,
                 "rescued_score_zero": float((scores[k].to_numpy()[rk] == 0).mean()) if rk.any() else None,
                 "n_calls_overwritten_away": int(((calls == k) & (final != k)).sum()),
                 "median_s_final": med(s[fk]) if fk.any() else None}

    # A3 overwritten calls (rare-class calls first)
    a3 = []
    if overwritten.any():
        pairs = pd.Series(list(zip(calls[overwritten], final[overwritten]))).value_counts()
        pairs = [(kj, int(v)) for kj, v in pairs.items() if v >= MIN_TRANSITION]
        pairs.sort(key=lambda item: (item[0][0] not in RARE_CLASSES, -item[1]))
        trees = {}
        for (k, j), count in pairs[:TRANSITIONS_PER_SECTION]:
            sel = overwritten & (calls == k) & (final == j)
            kept = (calls == k) & (final == k)
            if j not in trees:
                pts = xy[calls == j]
                trees[j] = cKDTree(pts) if len(pts) else None

            def dist(mask, j=j):
                return trees[j].query(xy[mask], k=1)[0] if trees[j] is not None and mask.any() else np.array([np.nan])
            a3.append({"call": k, "final": j, "n": count, "own_score": med(scores[k].to_numpy()[sel]),
                       "own_markers": med(n_markers[k][sel]), "final_score": med(scores[j].to_numpy()[sel]),
                       "dist_final_call_um": med(dist(sel)), "n_kept": int(kept.sum()),
                       "kept_own_score": med(scores[k].to_numpy()[kept]) if kept.any() else None,
                       "kept_own_markers": med(n_markers[k][kept]) if kept.any() else None,
                       "kept_dist_final_call_um": med(dist(kept)) if kept.any() else None})

    # A4 spatial clustering of rare-class calls (random subsets of the called cells as the null)
    a4 = {}
    called_idx = np.flatnonzero(called)
    for k in RARE_CLASSES:
        idx = np.flatnonzero(calls == k)
        if len(idx) < 10:
            a4[k] = {"n_calls": int(len(idx))}
            continue
        null = [nearest_other_share(xy[np.random.default_rng(seed).choice(called_idx, len(idx), replace=False)],
                                    NEAR_UM) for seed in range(NULL_PERMUTATIONS)]
        a4[k] = {"n_calls": int(len(idx)), "near_share": nearest_other_share(xy[idx], NEAR_UM),
                 "near_share_null": float(np.mean(null)), "own_markers": med(n_markers[k][idx])}

    # A5 breast epithelium (P)
    a5 = None
    if row["tumour"] == "Breast" and "EPCAM" in gi:
        epcam = P & inf & (np.asarray(X[:, gi["EPCAM"]].todense()).ravel() > 0)
        a5 = {"population": population, "n_inf_P": int((P & inf).sum()), "n_epcam_pos": int(epcam.sum()),
              "called_epithelial": float((calls[epcam] == "epithelial").mean()) if epcam.any() else None,
              "median_score_epithelial": med(scores["epithelial"].to_numpy()[epcam]) if epcam.any() else None}
        for g in BREAST_GENES:
            if g in gi:
                a5[f"{g}_pos"] = (float((np.asarray(X[:, gi[g]].todense()).ravel()[epcam] > 0).mean())
                                  if epcam.any() else None)

    # B per marker (P) and q (whole section)
    xc = x.tocsc()
    Xc = X.tocsc()
    S_med = float(np.median(s[s > 0])) if (s > 0).any() else 1.0
    ceiling = float(np.log1p(S_med))
    b1, top_low = {}, []
    for k, markers in L.MARKERS.items():
        for g in markers:
            if g not in gi:
                continue
            j = gi[g]
            rows = Xc.indices[Xc.indptr[j]:Xc.indptr[j + 1]]
            counts = Xc.data[Xc.indptr[j]:Xc.indptr[j + 1]]
            pos = np.zeros(n, dtype=bool)
            pos[rows] = True
            jq = (json_scaling.get(g) or {}).get("q")
            v = xc[:, j]
            ymed = med(np.minimum(1.0, v.data / jq)) if jq else None
            if jq:
                top_rows = v.indices[v.data >= jq]
                if len(top_rows):
                    top_low.append(float(low[top_rows].mean()))
            in_p = P[rows]
            b1[g] = {"class": k, "det_all": float(pos[P].mean()) if P.any() else None,
                     "det_inf": float(pos[P & inf].mean()) if (P & inf).any() else None,
                     "det_all_section": float(pos.mean()),
                     "mean_count_pos_P": float(counts[in_p].mean()) if in_p.any() else None,
                     "q": jq, "q_at_ceiling": bool(jq is not None and jq >= ceiling - 1e-9), "y_median_pos": ymed}
    b2 = {"S": S_med, "log1p_S": ceiling, "n_scaled": int(sum(1 for r in b1.values() if r["q"] is not None)),
          "n_q_at_ceiling": int(sum(1 for r in b1.values() if r["q_at_ceiling"])),
          "low_info_share_of_top1pct_median": med(top_low) if top_low else None}
    b3 = {k: {"ge_0.1": float((scores[k].to_numpy()[P & inf] >= 0.1).mean()) if (P & inf).any() else None,
              "ge_0.2": float((scores[k].to_numpy()[P & inf] >= 0.2).mean()) if (P & inf).any() else None}
          for k in L.CLASSES}

    # C Leiden (stored clusters); the agreement of the calls with the cluster majority (= label_qc
    # call_vs_cluster_agreement under both rules; under the call rule the majority labels nothing)
    tab = cluster_table
    majority = tab["label"] != "own calls"
    low_by_cluster = pd.Series(low).groupby(clusters).mean()
    big = tab.loc[tab["n_cells"].idxmax()]
    sizes = tab["n_cells"].to_numpy()
    cl = {"n_clusters": int(len(tab)),
          "size_quantiles": [float(v) for v in np.quantile(sizes, [0.0, 0.1, 0.5, 0.9, 1.0])],
          "n_ge_min_called": int((tab["n_called"] >= c["cluster_min_assigned"]).sum()),
          "n_majority": int(majority.sum()),
          "cells_in_majority": float(tab.loc[majority, "n_cells"].sum() / n),
          "largest_size": int(big["n_cells"]), "largest_low_info": float(low_by_cluster.loc[big["cluster"]]),
          "largest_label": str(big["label"]),
          "inf_without_marker_count": float(no_marker[inf].mean()) if inf.any() else None,
          "agreement": float((calls[called] == cluster_final[called]).mean()) if called.any() else None}

    stats = {"section": section, "platform": row["platform"], "tumour": row["tumour"], "population": population,
             "population_fallback": bool(population_fallback),
             "n_P": int(P.sum()), "check": check, "x_record": data["x_record"], "A1": a1, "A2": a2, "A3": a3,
             "A4": a4, "A5": a5, "B1": b1, "B2": b2, "B3": b3, "C": cl, "seconds_v0": round(t_v0, 1),
             "class_by_area_edge": crosstab_counts(stored_final, [f"in_shared_area={a}|fov_edge={e}"
                                                                  for a, e in zip(in_area, fov_edge)]),
             "class_by_niche": crosstab_counts(stored_final, stored_niche)}

    # Frame part (D / E): stored labels, and the variants' labels
    part = pd.DataFrame({"cell_id": obs["cell_id"].astype(str).to_numpy(), "section": section,
                         "platform": str(row["platform"]), "tumour": str(row["tumour"]), "role": str(row["role"]),
                         "fov_edge": fov_edge, "in_shared_area": in_area,
                         "cosmx_fov": obs["cosmx_fov"].astype(str).to_numpy(), "s": s.astype(np.int32)})
    class_categories = list(L.CLASSES) + [U]
    niche_categories = list(L.NICHE_CLASSES) + [U]
    part["call@V0"] = as_categorical(stored_call, class_categories)
    part["cell_class@V0"] = as_categorical(stored_final, class_categories)
    part["niche_class@V0"] = as_categorical(stored_niche, niche_categories)
    stats["E"] = {}
    if variants:
        cache = {"c": c, "x": x, "genes": genes, "low": low, "scores": scores, "clusters": clusters,
                 "xy_full": data["xy_full"]}
        for name, (_, spec) in variants.items():
            t1 = time.time()
            v = run_variant(L, cache, spec)
            vc, vf, vn, vcst = v["calls"], v["final"], v["niche"], v["c"]
            vs = np.sort(v["scores"][L.CLASSES].to_numpy(), axis=1)
            stats["E"][name] = {"called": float((vc != U).mean()), "cell_class_U": float((vf == U).mean()),
                                "niche_U": float((vn == U).mean()),
                                "inf_top_lt_min": float((inf & (vs[:, -1] < vcst["call_min_score"])).mean()),
                                "inf_margin_lt_min": float((inf & (vs[:, -1] >= vcst["call_min_score"])
                                                            & (vs[:, -1] - vs[:, -2] < vcst["call_min_margin"])).mean()),
                                "rescued": float(((vc == U) & (vf != U)).mean()),
                                "overwritten": float(((vc != U) & (vf != vc)).mean()),
                                "class_share": {k: float((vf == k).mean()) for k in L.CLASSES},
                                "class_counts": {k: int((vf == k).sum()) for k in L.CLASSES + [U]},
                                "niche_counts": {k: int((vn == k).sum()) for k in list(L.NICHE_CLASSES) + [U]},
                                "seconds": round(time.time() - t1, 1)}
            part[f"call@{name}"] = as_categorical(vc, class_categories)
            part[f"cell_class@{name}"] = as_categorical(vf, class_categories)
            part[f"niche_class@{name}"] = as_categorical(vn, niche_categories)
    return stats, part


# ----------------------------------------------------------------------------------------------------- contrasts

def builder_frame(code, base: pd.DataFrame, variant: str) -> pd.DataFrame:
    """The builder's joined rows (build_set_frame) with the labels of `variant`: label_values, Unassigned -> None."""
    cs = code.cs
    f = base[["cell_id", "source_row", "section", "platform", "tumour", "role", "fov_edge", "in_shared_area",
              "cosmx_fov", "s", "sel_key"]].copy()
    f["cell_class"] = fast_label_values(cs, base[f"cell_class@{variant}"])
    f["niche_class"] = fast_label_values(cs, base[f"niche_class@{variant}"])
    f["call"] = fast_label_values(cs, base[f"call@{variant}"])
    return f


def eligible_mask(frame: pd.DataFrame, spec: dict) -> np.ndarray:
    """select_set's eligibility: the quota label not null, the excluded values left out."""
    mask = frame[spec["quota_label"]].notna().to_numpy()
    for column, value in (spec.get("exclude") or {}).items():
        mask &= ~(frame[column].to_numpy() == value)
    return mask


def contrast_tables(code, registry: dict, table: pd.DataFrame, frame: pd.DataFrame, contrast_ids: list) -> dict:
    """The registered selection (select_set) and, per contrast, its strata (contrast_cells / balanced_strata), units
    (unit_counts) and nesting (nested_in_cap), with the eligible / embedded counts per unit x label x batch and, per
    stratum, the median s and the rescued / overwritten shares of its scored cells (embedded cells if it fails)."""
    cs, mc, mim = code.cs, code.mc, code.mim
    spec = registry["cell_sets"][CELL_SET]
    selected, counts, quota, eligibility = cs.select_set(CELL_SET, frame, table, registry, spec.get("exclude"))
    rows = selected.reset_index(drop=True)
    caps = {str(s): int(table.loc[s, "embed_cap"]) for s in table.index}
    eligible = eligible_mask(frame, spec)
    out = {"selection": counts, "n_selected": int(len(rows)), "quota": quota, "eligibility": eligibility,
           "contrasts": {}}
    for cid in contrast_ids:
        entry = registry["contrasts"][cid]
        unit_key, label_key, batch_key = entry["unit_key"], entry["label_key"], entry["batch_key"]
        batches = list(entry["batches"])
        obs, strata, _ = mim.contrast_cells(entry, rows)
        nested, details = mc.nested_in_cap(entry, rows, caps, quota, eligibility)
        units = mim.unit_counts(entry, obs, strata)
        el = frame[eligible & mc.filter_mask(frame, entry.get("filter")) & frame[batch_key].isin(batches).to_numpy()]
        el_counts = el.groupby([unit_key, label_key, batch_key]).size()
        emb_counts = obs.groupby([unit_key, label_key, batch_key]).size()
        cells = {}
        for unit in sorted(set(el[unit_key].dropna()) | set(obs[unit_key].dropna())):
            for label in sorted(set(el.loc[el[unit_key] == unit, label_key].dropna())
                                | set(obs.loc[obs[unit_key] == unit, label_key].dropna())):
                hit = (strata[(strata["unit"] == unit) & (strata["label"] == label)]
                       if strata is not None else pd.DataFrame())
                item = {"eligible": {b: int(el_counts.get((unit, label, b), 0)) for b in batches},
                        "embedded": {b: int(emb_counts.get((unit, label, b), 0)) for b in batches},
                        "m": int(hit["m"].iloc[0]) if len(hit) else 0, "over": "scored" if len(hit) else "embedded"}
                g = obs[(obs[unit_key] == unit) & (obs[label_key] == label)]
                groups = {}
                for b in batches:
                    if len(hit) and b in hit["idx"].iloc[0]:
                        groups[b] = rows.loc[hit["idx"].iloc[0][b]]
                    else:
                        groups[b] = g[g[batch_key] == b]
                item["median_s"] = {b: med(gb["s"]) if len(gb) else None for b, gb in groups.items()}
                item["rescued"] = {b: float(gb["call"].isna().mean()) if len(gb) else None for b, gb in groups.items()}
                if label_key == quota:
                    item["overwritten"] = {b: float((gb["call"].notna() & (gb["call"] != gb[label_key])).mean())
                                           if len(gb) else None for b, gb in groups.items()}
                cells[(unit, label)] = item
        n_units = sum(1 for u in units if u["n_strata"])
        out["contrasts"][cid] = {"entry": entry, "nested": bool(nested), "nesting_problems": details["problems"],
                                 "units": units, "n_units": n_units,
                                 "n_strata": int(len(strata)) if strata is not None else 0,
                                 "n_scored": int(sum(u["n_cells"] for u in units)), "cells": cells}
    return out, rows


def composition_and_fovs(frame: pd.DataFrame, label_key: str, batches: list) -> dict:
    """Per tumour and label, among the cells in the shared area without fov_edge (Unassigned cells included in the
    totals): share ratio batch2 / batch1 and the Spearman r over the shared FOVs (>= FOV_MIN_CELLS such cells on both
    platforms) of the label's share per FOV."""
    area = frame[frame["in_shared_area"].to_numpy() & ~frame["fov_edge"].to_numpy()
                 & frame["platform"].isin(batches).to_numpy()]
    out = {}
    for tumour, t in area.groupby("tumour"):
        totals = t.groupby("platform").size()
        fov_tot = t.groupby(["cosmx_fov", "platform"]).size().unstack(fill_value=0)
        if not set(batches) <= set(fov_tot.columns):
            continue
        fovs = fov_tot[(fov_tot[batches[0]] >= FOV_MIN_CELLS) & (fov_tot[batches[1]] >= FOV_MIN_CELLS)].index
        for label, g in t[t[label_key].notna()].groupby(label_key):
            nb = g.groupby("platform").size()
            shares = [nb.get(b, 0) / totals.get(b, np.nan) for b in batches]
            ratio = shares[1] / shares[0] if shares[0] else float("nan")
            r = None
            if len(fovs) >= MIN_FOVS:
                per = g.groupby(["cosmx_fov", "platform"]).size().unstack(fill_value=0)
                per = per.reindex(index=fovs, columns=batches, fill_value=0) / fov_tot.loc[fovs, batches]
                if per[batches[0]].nunique() > 1 and per[batches[1]].nunique() > 1:
                    r = float(per[batches[0]].rank().corr(per[batches[1]].rank()))
            out[(tumour, label)] = {"share_ratio": ratio, "fov_r": r, "n_fovs": int(len(fovs))}
    return out


def contrast_json(t: dict) -> dict:
    return {"selection": t["selection"], "n_selected": t["n_selected"],
            "contrasts": {cid: {**{k: v for k, v in c.items() if k != "cells"},
                                "cells": [{"unit": u, "label": lab, **item} for (u, lab), item in c["cells"].items()]}
                          for cid, c in t["contrasts"].items()}}


# ----------------------------------------------------------------------------------------------------- main

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--code_dir", default=DEFAULT_CODE_DIR,
                        help=f"export root holding analysis/ablation/ablation_pipeline and analysis/inference "
                             f"(default {DEFAULT_CODE_DIR})")
    parser.add_argument("--silver_folder", default=DEFAULT_SILVER_FOLDER, help="folder of the 12 silver .h5ad files")
    parser.add_argument("--sections_json", default=None,
                        help="the prep's sections JSON (default <silver folder>_sections.json next to the folder)")
    parser.add_argument("--registry", default=None,
                        help="registry.yaml (default <code_dir>/analysis/inference/metatoken_testbeds/registry.yaml)")
    parser.add_argument("--variants", nargs="?", const="all", default=None,
                        help=f"section E: all candidate revisions, or a comma list of {list(VARIANTS)}")
    parser.add_argument("--out_json", default=None, help="write every computed number to this JSON file")
    parser.add_argument("--no_md5", action="store_true", help="skip the md5 of the silver files")
    parser.add_argument("--chunk_rows", type=int, default=CHUNK_ROWS)
    return parser.parse_args(argv)


def print_report(r: Report, code, args, ctx: dict):
    L, md, mc = code.L, code.md, code.mc
    U = L.UNASSIGNED
    sections, stats, variants = ctx["sections"], ctx["stats"], ctx["variants"]
    registry, d0, comp, e_tables = ctx["registry"], ctx["d0"], ctx["comp"], ctx["e_tables"]
    contrast_ids = ctx["contrast_ids"]
    prep_code, json_entries, md5 = ctx["prep_code"], ctx["json_entries"], ctx["md5"]

    r(f"{REPORT_BEGIN} (read-only) | script sha1 {ctx['script_sha1'][:12]} | "
      f"{datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')} | host {socket.gethostname()} | "
      f"python {platform_module.python_version()} " + " ".join(f"{k} {v}" for k, v in ctx["versions"].items()))
    r(f"code_dir {args.code_dir} | REPRO_COMMIT {code.commit[:12]} (prep record "
      f"{str(prep_code.get('repro_commit'))[:12]}: {'same' if code.commit == prep_code.get('repro_commit') else 'DIFFERENT'})"
      f" | cervilla_labels.py sha1 {code.labels_sha1[:12]} = prep record: "
      f"{code.labels_sha1 == prep_code.get('cervilla_labels.py')} | registry {ctx['registry_path'].name} status "
      f"{registry.get('status')}")
    md5_ok = [s for s in sections if md5.get(s) == (json_entries.get(s) or {}).get("md5")]
    sj = ctx["sections_json"]
    r(f"silver {args.silver_folder} ({ctx['n_files']} .h5ad) | sections JSON {ctx['sections_json_path'].name} "
      f"({sj.get('format')}, created {sj.get('created')}) | md5 = sections JSON: "
      + (f"{len(md5_ok)}/{len(sections)}" if md5 else "not checked (--no_md5)")
      + f" | shared_area_applied {sj.get('shared_area_applied')} | sections {len(sections)}, cells {ctx['n_cells']:,}")
    n_const = sum(stats[s]["check"]["constants_equal"] is True for s in sections)
    n_qc_const = sum(stats[s]["check"]["qc_constants_equal"] is True for s in sections)
    r(f"label constants (code_dir; = silver uns label_constants in {n_const}/{len(sections)}, = uns label_qc constants "
      f"in {n_qc_const}/{len(sections)}): " + ", ".join(f"{k} {v}" for k, v in L.LABEL_CONSTANTS.items()))
    # V0 self-check
    total = sum(stats[s]["check"]["n"] for s in sections)
    keys = ("cell_class_call", "cell_class", "niche_class", "label_gene_counts", "scores", "nn10_dist_um")
    bad = {k: sum(stats[s]["check"][k] for s in sections) for k in keys}
    n_q = sum(stats[s]["check"]["n_q"] for s in sections)
    q_bad = sum(len(stats[s]["check"]["q"]) for s in sections)
    q_exact = sum(stats[s]["check"]["q_exact"] for s in sections)
    inexact = {k: sum(stats[s]["check"][f"{k}_inexact"] for s in sections) for k in ("scores", "nn10")}
    maxabs = {k: max(stats[s]["check"][f"{k}_maxabs"] for s in sections) for k in ("scores", "nn10")}
    aux = {k: sum(1 for s in sections if stats[s]["check"][k] is True) for k in
           ("variant_scorer_equal", "label_values_equal", "integer_counts", "uns_label_qc_equals_json")}
    ok = ctx["self_check_ok"]
    exact_keys = ("cell_class_call", "cell_class", "niche_class", "label_gene_counts")
    n_sec = len(sections)
    r(f"V0 SELF-CHECK {'PASS' if ok else 'FAIL'} (label rule: {RULE_TEXT[ctx['label_rule']]}; recomputed from the "
      f"silver counts, stored label_cluster; with the provenance above: md5, cervilla_labels.py sha1, constants): "
      f"equal cells / {total:,}: "
      + ", ".join(f"{k} {total - bad[k]:,} ({(total - bad[k]) / max(total, 1):.6f})" for k in exact_keys)
      + f"; scores x8 within {SCORE_ABS_TOL:g} {total - bad['scores']:,} (exact {total - inexact['scores']:,}, max "
      f"{maxabs['scores']:.1e}); nn10_dist_um within {NN10_ABS_TOL_UM:g} {total - bad['nn10_dist_um']:,} (exact "
      f"{total - inexact['nn10']:,}); q99 = JSON {n_q - q_bad}/{n_q} (rel {Q_REL_TOL:g}; exact {q_exact}) | uns "
      f"label_qc = JSON {aux['uns_label_qc_equals_json']}/{n_sec} | key test vectors {ctx['key_vectors_ok']} | "
      f"variant scorer = class_scores {aux['variant_scorer_equal']}/{n_sec}, label_values fast path "
      f"{aux['label_values_equal']}/{n_sec} | duplicate keys {ctx['n_dup_keys']} | X integer counts "
      f"{aux['integer_counts']}/{n_sec} (information, not part of PASS)")
    if not ok:
        r("V0 SELF-CHECK FAILED ON: " + "; ".join(ctx["self_check_failures"]))
    for s in sections:
        ch = stats[s]["check"]
        diff = {k: ch[k] for k in keys if ch[k]}
        if diff or ch["q"]:
            r(f"  self-check mismatches {s}: {diff} q {ch['q'][:3]}")

    # A1
    r("== A1 (whole sections) cell_class Unassigned decomposition, shares of all cells: low = s<5 | top<.2 = "
      "informative, top score < call_min_score | margin = top >= .20, margin < .05 | called | resc = Unassigned call -> "
      "cluster class | ovw = call -> other class (resc and ovw are 0 under the call rule) | U = cell_class Unassigned "
      "(= low + top<.2 + margin - resc) | nU = niche")
    r(f"{'section':<16} {'n':>7} {'low':>5} {'top<.2':>6} {'margin':>6} {'called':>6} {'resc':>5} {'ovw':>5} "
      f"{'U':>5} {'nU':>5} | s q10/q25/q50/q75/q90 | s>=5/10/20/50 | nn10>100um | U-neighbour share of U/assigned")
    for s in sections:
        a = stats[s]["A1"]
        q = "/".join(f"{v:.0f}" for v in a["s_quantiles"])
        r(f"{s:<16} {a['n']:>7} {fr(a['low_info']):>5} {fr(a['inf_top_lt_min']):>6} {fr(a['inf_margin_lt_min']):>6} "
          f"{fr(a['called']):>6} {fr(a['rescued']):>5} {fr(a['overwritten']):>5} {fr(a['cell_class_U']):>5} "
          f"{fr(a['niche_U']):>5} | {q} | " + "/".join(fr(a["s_ge"][t], 2) for t in ("5", "10", "20", "50"))
          + f" | {fr(a['nn10_gt_100um'])} | {fr(a['u_neighbours_of_u'], 2)}/{fr(a['u_neighbours_of_assigned'], 2)}"
          + ("" if a["partition_ok"] else " PARTITION MISMATCH"))

    # A2
    r("== A2 per class (whole sections): <class> <cell_class n> <own-call share> r<rescued n> <rescued: own top class "
      "= class>/<rescued: class score 0> -<calls of the class overwritten to another class>")
    for s in sections:
        items = []
        for k in L.CLASSES:
            a = stats[s]["A2"][k]
            items.append(f"{ABBR[k]} {fn(a['n_final'])} {fr(a['own_call_share'], 2)} r{fn(a['n_rescued'])}"
                         + (f" {fr(a['rescued_own_top_agrees'], 2)}/{fr(a['rescued_score_zero'], 2)}"
                            if a["n_rescued"] else "") + f" -{fn(a['n_calls_overwritten_away'])}")
        r(f"{s:<16} " + " | ".join(items))

    # A3
    r(f"== A3 overwritten calls (call>final, rare-class calls first, <= {TRANSITIONS_PER_SECTION} with >= "
      f"{MIN_TRANSITION} cells): n, medians of own score sk, own markers detected mk, final-class score sj, distance to "
      "the nearest cell CALLED the final class d (um); [kept calls of the class: sk mk d]")
    for s in sections:
        items = [f"{ABBR[t['call']]}>{ABBR[t['final']]} {t['n']}: sk{fr(t['own_score'], 2)} mk{fx(t['own_markers'], 0)} "
                 f"sj{fr(t['final_score'], 2)} d{fx(t['dist_final_call_um'], 0)} [sk{fr(t['kept_own_score'], 2)} "
                 f"mk{fx(t['kept_own_markers'], 0)} d{fx(t['kept_dist_final_call_um'], 0)}]"
                 for t in stats[s]["A3"]]
        if items:
            r(f"{s:<16} " + " | ".join(items))
    quiet = [s for s in sections if not stats[s]["A3"]]
    if quiet:
        r(f"no transition with >= {MIN_TRANSITION} cells: " + ", ".join(quiet))

    # A4
    r(f"== A4 rare-class calls: <class> n<calls> <share with another call of the class within {NEAR_UM:.0f} um>/<same "
      f"for random subsets of the called cells, mean of {NULL_PERMUTATIONS}> mk<median markers of the class detected>")
    for s in sections:
        items = []
        for k in RARE_CLASSES:
            a = stats[s]["A4"][k]
            items.append(f"{ABBR[k]} n{fn(a['n_calls'])}" + (f" {fr(a['near_share'], 2)}/{fr(a['near_share_null'], 2)} "
                                                             f"mk{fx(a['own_markers'], 0)}" if "near_share" in a else ""))
        r(f"{s:<16} " + " | ".join(items))

    # A5
    r("== A5 breast, informative EPCAM+ cells of P: n | called epithelial | median score_epithelial | ESR1+ PGR+ AR+ "
      "ERBB2+ shares")
    for s in sections:
        a = stats[s]["A5"]
        if a:
            r(f"{s:<16} n {a['n_epcam_pos']} of {a['n_inf_P']} informative | {fr(a['called_epithelial'])} | "
              f"{fx(a['median_score_epithelial'])} | " + " ".join(f"{g} {fr(a.get(g + '_pos'))}" for g in BREAST_GENES)
              + (f" | * P = {a['population']}" if stats[s]["population_fallback"] else ""))

    # B
    order = sorted(sections, key=lambda s: (TUMOUR_ORDER.index(stats[s]["tumour"])
                                            if stats[s]["tumour"] in TUMOUR_ORDER else 9,
                                            PLATFORM_ORDER.index(stats[s]["platform"])
                                            if stats[s]["platform"] in PLATFORM_ORDER else 9))
    r("== B1 per marker, P = CosMx / xmt1 cells in the shared area without fov_edge, xmt2 / x5k whole sections: <detected "
      "(>= 1 count) among P> <detected among informative P> <q99, sections JSON> <median y of the positive cells, whole "
      "section> ('-' = not scaled). B2 rows: n P | S = median s (s > 0), log1p(S) = the largest x, markers with q99 = "
      "log1p(S) / scaled, median over markers of the low-information share of the cells with x >= q99")
    r(f"{'cls':<3} {'marker':<9}" + " ".join(f"{s:>19}" for s in order))
    first = stats[sections[0]]["B1"]
    for g, rec in first.items():
        cells = []
        for s in order:
            b = stats[s]["B1"].get(g)
            cells.append(f"{fr(b['det_all']):>4} {fr(b['det_inf']):>4} {fx(b['q']):>4} {fr(b['y_median_pos'], 2):>3}"
                         if b else "-")
        r(f"{ABBR[rec['class']]:<3} {g:<9}" + " ".join(f"{cell:>19}" for cell in cells))
    n_p_text = {s: ("*" if stats[s]["population_fallback"] else "") + f"{stats[s]['n_P']:,}" for s in order}
    r(f"{'B2':<3} {'n P':<9}" + " ".join(f"{n_p_text[s]:>19}" for s in order))
    r(f"{'B2':<3} {'S ceiling':<9}" + " ".join(
        f"{stats[s]['B2']['S']:.0f} {stats[s]['B2']['log1p_S']:.2f} {stats[s]['B2']['n_q_at_ceiling']}/"
        f"{stats[s]['B2']['n_scaled']} {fr(stats[s]['B2']['low_info_share_of_top1pct_median'], 2)}".rjust(19)
        for s in order))
    fallback = [s for s in order if stats[s]["population_fallback"]]
    if fallback:
        r(f"B2 * NO shared-area cell in {', '.join(fallback)}: P falls back to the whole section without fov_edge there "
          "(A5, B1 and B3 of these sections are not shared-area values)")
    r("== B3 class score among the informative P cells: share >= 0.1 / share >= 0.2 (call_min_score)")
    r(f"{'class':<11}" + " ".join(f"{s:>16}" for s in order))
    for k in L.CLASSES:
        r(f"{k:<11}" + " ".join(f"{fr(stats[s]['B3'][k]['ge_0.1']) + '/' + fr(stats[s]['B3'][k]['ge_0.2']):>16}"
                                 for s in order))

    # C
    r(f"== C stored Leiden clusters (whole sections; the cluster majority labels cells only under the R0 rule, QC only "
      f"under the call rule): n | size min/q10/q50/q90/max | clusters with >= "
      f"{L.LABEL_CONSTANTS['cluster_min_assigned']} calls | majority clusters | cells in them | largest: size, "
      "low-info share, label | informative cells without a marker count | call/cluster agreement (= label QC "
      "call_vs_cluster_agreement)")
    for s in sections:
        cl = stats[s]["C"]
        r(f"{s:<16} {cl['n_clusters']:>5} | " + "/".join(f"{v:.0f}" for v in cl["size_quantiles"])
          + f" | {cl['n_ge_min_called']} | {cl['n_majority']} | {fr(cl['cells_in_majority'])} | {cl['largest_size']}, "
          f"{fr(cl['largest_low_info'])}, {cl['largest_label']} | {fr(cl['inf_without_marker_count'])} | "
          f"{fr(cl['agreement'], 4)}")

    # D
    def label_order(label_key: str) -> list:
        return list(L.CLASSES) if label_key == "cell_class" else list(L.NICHE_CLASSES)

    def summary_text(c: dict) -> str:
        entry = c["entry"]
        per_unit = ", ".join(f"{u['unit']} {u['n_strata']}" for u in c["units"])
        verdict = ""
        if entry.get("role") == "primary":
            verdict = (f" -> {'testable' if c['n_units'] >= md.MIN_UNITS_PRIMARY else 'UNTESTABLE'} "
                       f"(MIN_UNITS_PRIMARY {md.MIN_UNITS_PRIMARY})")
        return (f"units with a qualifying stratum {c['n_units']} of {len(c['units'])} [{per_unit}]; strata "
                f"{c['n_strata']}; scored cells {c['n_scored']:,}; nested_in_cap {c['nested']}"
                + (f" ({'; '.join(c['nesting_problems'])})" if c["nesting_problems"] else "") + verdict)

    def short_summary(cid: str, c: dict) -> str:
        entry = c["entry"]
        text = (f"{cid.replace('cervilla_', '')} {c['n_units']}/{len(c['units'])} units ["
                + " ".join(f"{u['unit']} {u['n_strata']}" for u in c["units"])
                + f"] {c['n_strata']} strata {c['n_scored']:,} cells")
        if entry.get("role") == "primary":
            text += " testable" if c["n_units"] >= md.MIN_UNITS_PRIMARY else " UNTESTABLE"
            if not c["nested"]:
                text += f" NOT NESTED ({'; '.join(c['nesting_problems'])})"
        return text

    def compact_lines(c: dict, mode: str, prefix: str = ""):
        """One line per tumour. mode 'eligible': per label 'eligible b1/b2>embedded b1/b2 m'; 'embedded': per label
        'embedded b1/b2 m s<median s of the scored (or embedded) cells b1/b2>'."""
        entry = c["entry"]
        b1, b2 = entry["batches"]
        for tumour in TUMOUR_ORDER:
            items = []
            for label in label_order(entry["label_key"]):
                item = c["cells"].get((tumour, label))
                if item is None:
                    items.append(f"{ABBR[label]} 0/0 FAIL")
                    continue
                e, m, el = item["embedded"], item["m"], item["eligible"]
                verdict = f"m{m}" if m else "FAIL"
                if mode == "embedded":
                    text = (f"{ABBR[label]} {e[b1]}/{e[b2]} {verdict} s{fx(item['median_s'][b1], 0)}/"
                            f"{fx(item['median_s'][b2], 0)}")
                else:
                    text = f"{ABBR[label]} {fn(el[b1])}/{fn(el[b2])}>{e[b1]}/{e[b2]} {verdict}"
                items.append(text)
            r(f"{prefix}{tumour:<10} " + " | ".join(items))

    spec = registry["cell_sets"][CELL_SET]
    r(f"== D registered labels and selection on the silver cells (= the tokenized rows: check (c) of step 6), the "
      f"builder's functions ({CELL_SET}: quota {d0['quota']}, eligibility {d0['eligibility']}, exclude "
      f"{spec.get('exclude')}, embed_cap of {spec['sections_table']}); eligible = label and cell_class assigned, "
      f"contrast filter, no fov_edge; embedded = selected; strata need >= {mc.MIN_PER_BATCH} cells per batch, m = "
      f"min({mc.CAP_PER_BATCH}, counts)")
    r(f"D0 per section: rows/eligible/selected and the selected cells per cell_class ({d0['n_selected']:,} selected)")
    for platform in PLATFORM_ORDER:
        items = []
        for s in sections:
            if stats[s]["platform"] != platform:
                continue
            cnt = d0["selection"].get(s, {})
            labels = cnt.get("label_counts_selected", {})
            items.append(f"{stats[s]['tumour']} {fn(stats[s]['A1']['n'])}/{fn(cnt.get('n_eligible', 0))}/"
                         f"{cnt.get('n_selected', 0)} " + " ".join(f"{ABBR[k]}{labels.get(k, 0)}" for k in L.CLASSES))
        if items:
            r(f"{platform:<5} " + " | ".join(items))
    for cid in contrast_ids:
        c = d0["contrasts"][cid]
        entry = c["entry"]
        b1, b2 = entry["batches"]
        r(f"-- {cid} ({entry.get('role')}, claim {entry.get('claim')}): unit {entry['unit_key']}, label "
          f"{entry['label_key']}, batches {b1}/{b2}, filter {entry.get('filter') or {}}"
          + ("" if entry.get("role") == "primary" else
             f" | per tumour and label: eligible {b1}/{b2} > embedded {b1}/{b2}, m (or FAIL)"))
        if entry.get("role") == "primary":
            r(f"{'tumour':<10} {'label':<11} eligible>embedded {b1} / {b2} | m | scored cells (embedded if FAIL): "
              f"rescued {b1}/{b2}, overwritten {b1}/{b2}, median s {b1}/{b2} | in the shared area: share ratio "
              f"{b2}/{b1}, Spearman r of the share per FOV")
            cp = comp.get(cid, {})
            for tumour in TUMOUR_ORDER:
                for label in label_order(entry["label_key"]):
                    item = c["cells"].get((tumour, label))
                    if item is None:
                        r(f"{tumour:<10} {label:<11} no cell")
                        continue
                    el, e = item["eligible"], item["embedded"]
                    xq = cp.get((tumour, label), {})
                    r(f"{tumour:<10} {label:<11} {el[b1]}>{e[b1]} / {el[b2]}>{e[b2]} | "
                      + (f"m {item['m']}" if item["m"] else "FAIL") + f" | resc {fr(item['rescued'][b1], 2)}/"
                      f"{fr(item['rescued'][b2], 2)} ovw {fr(item['overwritten'][b1], 2)}/"
                      f"{fr(item['overwritten'][b2], 2)} s {fx(item['median_s'][b1], 0)}/{fx(item['median_s'][b2], 0)}"
                      f" | {fx(xq.get('share_ratio'))}, r {fx(xq.get('fov_r'))} ({xq.get('n_fovs', 0)} FOVs)")
        else:
            compact_lines(c, "eligible")
        r(f"{cid} ({entry.get('role')}): " + summary_text(c))

    # E
    if variants:
        r("== E candidate revisions from QC only (stored label_cluster, Leiden not rerun; registered selection and "
          "strata; [synthetic: ...] = an expectation from the synthetic label-mechanism sections, not a result on these "
          "data). E1: per section U/nU = cell_class / niche Unassigned shares, r = rescued, o = overwritten, c = "
          "called share (shown where the scores change)")
        names = ["V0"] + list(variants)
        r(f"{'section':<16} " + " ".join(f"{name:<26}" for name in names))
        for s in sections:
            a = stats[s]["A1"]
            items = [f"{fr(a['cell_class_U'])}/{fr(a['niche_U'])} r{fr(a['rescued'])} o{fr(a['overwritten'])}"]
            for name in variants:
                e = stats[s]["E"][name]
                text = f"{fr(e['cell_class_U'])}/{fr(e['niche_U'])} r{fr(e['rescued'])} o{fr(e['overwritten'])}"
                if abs(e["called"] - a["called"]) > 1e-12:
                    text += f" c{fr(e['called'])}"
                items.append(text)
            r(f"{s:<16} " + " ".join(f"{t:<26}" for t in items))
        primary = [cid for cid in contrast_ids if registry["contrasts"][cid].get("role") == "primary"]
        niche_ids = [cid for cid in contrast_ids if registry["contrasts"][cid]["label_key"] == "niche_class"]
        r("per variant: cls = class shares per tumour (" + " ".join(ABBR[k] for k in L.CLASSES) + " U) on "
          + " | ".join(PLATFORM_ORDER) + "; pri = primary strata (embedded cosmx/xmt1, m or FAIL, median s of the "
          "scored cells); nic = niche strata (eligible>embedded cosmx/xmt1, m or FAIL)")
        for name, (rationale, _) in variants.items():
            et = e_tables[name]
            r(f"-- {name}: {rationale} | " + " | ".join(short_summary(cid, et["contrasts"][cid])
                                                        for cid in primary + niche_ids))
            if not (name == "R1n3" and "R1" in variants):
                for tumour in TUMOUR_ORDER:
                    blocks = []
                    for platform in PLATFORM_ORDER:
                        hits = [s for s in sections if stats[s]["platform"] == platform and stats[s]["tumour"] == tumour]
                        if hits:
                            e = stats[hits[0]]["E"][name]
                            blocks.append(f"{platform} " + " ".join(fr(e["class_share"][k], 4) for k in L.CLASSES)
                                          + f" U{fr(e['cell_class_U'])}")
                    r(f"  cls {tumour:<10} " + " | ".join(blocks))
                for cid in primary:
                    compact_lines(et["contrasts"][cid], "embedded", prefix="  pri ")
            for cid in niche_ids:
                compact_lines(et["contrasts"][cid], "eligible", prefix="  nic ")


def main(argv=None) -> int:
    args = parse_args(argv)
    t_start = time.time()
    code_dir = Path(args.code_dir)
    code = load_code(code_dir)
    L, cs = code.L, code.cs
    silver_folder = Path(args.silver_folder)
    sections_json_path = Path(args.sections_json or f"{silver_folder.parent / silver_folder.name}_sections.json")
    registry_path = Path(args.registry or code.inference / "metatoken_testbeds" / "registry.yaml")
    registry = cs.load_registry(registry_path)
    table = cs.read_table(cs.table_path(registry_path, registry, CELL_SET))
    sections_json = json.loads(sections_json_path.read_text())
    json_entries = {e["section"]: e for e in sections_json.get("sections", [])}
    if args.variants is None:
        variants = {}
    elif args.variants == "all":
        variants = dict(VARIANTS)
    else:
        names = [v.strip() for v in args.variants.split(",") if v.strip()]
        unknown = [v for v in names if v not in VARIANTS]
        if unknown:
            raise SystemExit(f"ERROR: unknown variants {unknown}; choose from {list(VARIANTS)}")
        variants = {v: VARIANTS[v] for v in names}
    contrast_ids = [cid for cid, e in registry["contrasts"].items() if e.get("cell_set") == CELL_SET]

    # Sections: silver files by their uns slot (as the builder), in table order
    sections = [s for s in table.index if int(table.loc[s, "embed_cap"]) > 0]
    slot_of = {s: str(table.loc[s, "batch_id"]) for s in sections}
    by_slot = {}
    files = sorted(silver_folder.glob("*.h5ad"))
    for path in files:
        uns = cs.silver_uns(str(path))
        by_slot.setdefault(f"{uns.get('dataset_id')}_{uns.get('batch')}", []).append(path)
    missing = [s for s in sections if len(by_slot.get(slot_of[s], [])) != 1]
    if missing:
        raise SystemExit(f"ERROR: sections without exactly one silver file in {silver_folder}: "
                         f"{[(s, [p.name for p in by_slot.get(slot_of[s], [])]) for s in missing]}")
    paths = {s: by_slot[slot_of[s]][0] for s in sections}
    log(f"{len(sections)} sections; code_dir {code_dir} (REPRO_COMMIT {code.commit}); variants {list(variants) or '-'}")

    md5 = {}
    if not args.no_md5:
        t0 = time.time()
        for s in sections:
            md5[s] = file_hash(paths[s], "md5")
        log(f"md5 of {len(sections)} silver files: {time.time() - t0:.0f} s "
            f"({sum(p.stat().st_size for p in paths.values()) / 1e9:.2f} GB)")

    stats, parts = {}, []
    offset = 0
    for s in sections:
        t0 = time.time()
        data = read_section(code, paths[s], args.chunk_rows)
        t_read = time.time() - t0
        if data["uns"].get("section") not in (None, s):
            raise SystemExit(f"ERROR: {paths[s]} has uns section {data['uns'].get('section')}, the table says {s}")
        row = {k: str(table.loc[s, k]) for k in ("platform", "tumour", "role")}
        st, part = diagnose_section(code, s, row, data, json_entries.get(s), variants)
        st["seconds_read"] = round(t_read, 1)
        st["seconds_total"] = round(time.time() - t0, 1)
        part.insert(1, "source_row", np.arange(offset, offset + len(part), dtype=np.int64))
        offset += len(part)
        stats[s], data = st, None
        parts.append(part)
        log(f"{s}: {st['A1']['n']} cells, X nnz {st['x_record']['nnz']} ({st['x_record']['dtype']}, "
            f"{st['x_record']['n_vars']} genes); read {t_read:.1f} s, V0 {st['seconds_v0']:.1f} s, total "
            f"{st['seconds_total']:.1f} s; peak RSS {peak_rss_gb():.2f} GB")
    base = pd.concat(parts, ignore_index=True)
    parts = None
    t0 = time.time()
    base["sel_key"] = cs.selection_keys(base["cell_id"].tolist(),
                                        (registry.get("selection") or {}).get("key_seed", cs.KEY_SEED))
    key_vectors_ok = all(int(cs.selection_keys([k])[0]) == v for k, v in cs.KEY_TEST_VECTORS.items())
    n_dup_keys = int(base["sel_key"].duplicated().sum())
    log(f"selection keys of {len(base)} cells: {time.time() - t0:.1f} s")

    # D: the registered labels
    t0 = time.time()
    frame0 = builder_frame(code, base, "V0")
    d0, _ = contrast_tables(code, registry, table, frame0, contrast_ids)
    comp = {cid: composition_and_fovs(frame0, registry["contrasts"][cid]["label_key"],
                                      list(registry["contrasts"][cid]["batches"]))
            for cid in contrast_ids if (registry["contrasts"][cid].get("filter") or {}).get("in_shared_area")}
    frame0 = None
    log(f"D: {time.time() - t0:.1f} s; peak RSS {peak_rss_gb():.2f} GB")
    # E: the variants
    e_tables = {}
    for name in variants:
        t0 = time.time()
        e_tables[name], _ = contrast_tables(code, registry, table, builder_frame(code, base, name), contrast_ids)
        log(f"E {name}: {time.time() - t0:.1f} s; peak RSS {peak_rss_gb():.2f} GB")

    keys = ("cell_class_call", "cell_class", "niche_class", "label_gene_counts", "scores", "nn10_dist_um")
    rule = label_rule(L)
    # PASS: (1) the stored labels are reproduced (cell_class by the rule of the imported cervilla_labels, `rule`: the
    # call with final_classes, else the R0 cluster majority); (2) the emulation's own pieces (variant scorer,
    # label_values fast path, selection keys) equal the registered ones; (3) provenance: the silver files are those of
    # the sections JSON (md5, unless --no_md5), the prep ran this cervilla_labels.py, and the constants recorded in the
    # silver uns (label_constants, label_qc constants) are the registered ones. (3) also covers the Leiden step, which
    # is not recomputed (the stored label_cluster stands for it), and uns label_qc = the sections JSON ties the files to
    # the JSON whose q99 values are checked.
    prep_code = sections_json.get("code") or {}
    n_sec = len(sections)

    def short_list(names: list) -> str:
        return ", ".join(names[:4]) + (f", ... ({len(names)})" if len(names) > 4 else "")

    failures = []
    for k in keys:
        bad_sections = [s for s in sections if stats[s]["check"][k]]
        if bad_sections:
            failures.append(f"{k} differs in {short_list(bad_sections)}")
    q_bad_sections = [s for s in sections if stats[s]["check"]["q"]]
    if q_bad_sections:
        failures.append(f"q99 differs from the sections JSON in {short_list(q_bad_sections)}")
    for k, text in (("variant_scorer_equal", "variant scorer != class_scores"),
                    ("label_values_equal", "label_values fast path != label_values"),
                    ("constants_equal", "uns label_constants != registered"),
                    ("qc_constants_equal", "uns label_qc constants != registered"),
                    ("uns_label_qc_equals_json", "uns label_qc != sections JSON label_qc")):
        bad_sections = [s for s in sections if stats[s]["check"][k] is not True]
        if bad_sections:
            failures.append(f"{text} in {short_list(bad_sections)}")
    if not key_vectors_ok:
        failures.append("selection-key test vectors")
    if code.labels_sha1 != prep_code.get("cervilla_labels.py"):
        failures.append(f"cervilla_labels.py sha1 {code.labels_sha1[:12]} != prep record "
                        f"{str(prep_code.get('cervilla_labels.py'))[:12]}")
    if md5:
        md5_bad = [s for s in sections if md5.get(s) != (json_entries.get(s) or {}).get("md5")]
        if md5_bad:
            failures.append(f"silver md5 != sections JSON in {short_list(md5_bad)}")
    missing_entries = [s for s in sections if s not in json_entries]
    if missing_entries:
        failures.append(f"no sections JSON entry for {short_list(missing_entries)}")
    self_check_ok = not failures
    log(f"V0 self-check {'PASS' if self_check_ok else 'FAIL'} ({n_sec} sections; label rule {rule})"
        + ("" if self_check_ok else ": " + "; ".join(failures)))
    versions = {}
    from importlib import metadata
    for name, dist in (("numpy", "numpy"), ("pandas", "pandas"), ("scipy", "scipy"), ("sklearn", "scikit-learn"),
                       ("anndata", "anndata"), ("h5py", "h5py"), ("scanpy", "scanpy")):
        try:
            versions[name] = metadata.version(dist)
        except Exception:  # noqa: BLE001
            versions[name] = "?"
    ctx = {"sections": sections, "stats": stats, "variants": variants, "registry": registry, "d0": d0, "comp": comp,
           "e_tables": e_tables, "contrast_ids": contrast_ids, "prep_code": prep_code,
           "json_entries": json_entries, "md5": md5, "sections_json": sections_json,
           "sections_json_path": sections_json_path, "registry_path": registry_path, "n_files": len(files),
           "n_cells": int(len(base)), "self_check_ok": self_check_ok, "self_check_failures": failures,
           "key_vectors_ok": key_vectors_ok, "n_dup_keys": n_dup_keys, "versions": versions,
           "script_sha1": file_hash(Path(__file__), "sha1"), "label_rule": rule}
    r = Report()
    print_report(r, code, args, ctx)
    total = time.time() - t_start
    r(f"{REPORT_END} | {len(r.lines) + 1} lines | {total:.0f} s | peak RSS {peak_rss_gb():.2f} GB | exit "
      f"{0 if self_check_ok else 3}")
    print("\n".join(r.lines), flush=True)

    if args.out_json:
        out = {"format": "terra_cervilla_label_diagnostic_v1", "script_sha1": ctx["script_sha1"],
               "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               "code_dir": str(code_dir), "code_commit": code.commit, "labels_sha1": code.labels_sha1,
               "prep_code": ctx["prep_code"], "silver_folder": str(silver_folder),
               "sections_json": str(sections_json_path), "md5": md5, "label_rule": rule,
               "self_check_ok": self_check_ok, "self_check_failures": failures,
               "variants": {k: {"rationale": v[0], "spec": v[1]} for k, v in variants.items()},
               "sections": stats, "D": {**contrast_json(d0), "composition": {
                   cid: [{"unit": u, "label": lab, **v} for (u, lab), v in cp.items()] for cid, cp in comp.items()}},
               "E": {name: contrast_json(et) for name, et in e_tables.items()},
               "seconds": round(total, 1), "peak_rss_gb": round(peak_rss_gb(), 2), "report": r.lines}
        Path(args.out_json).write_text(json.dumps(jsonable(out), indent=1))
        log(f"wrote {args.out_json}")
    return 0 if self_check_ok else 3


if __name__ == "__main__":
    sys.exit(main())
