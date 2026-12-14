"""
Metric functions of the metatoken integration test (metatoken_integration_metrics.py scores the embeddings with them,
metatoken_integration_baselines.py the expression baselines, and the summary's controls come from them). One call of
`score_embedding` scores one embedding (one run x mode x contrast) on the registered cells; every arm, mode, baseline
and control of a contrast is scored on the SAME balanced cells. Tested in test_metatoken_metrics.py.

Registered definitions (the constants below are part of the registration R0, metatoken_testbeds/registry.yaml):
- Scored cells: the contrast's rows of its cell set (rows.parquet of metatoken_cellsets.py, filtered by the contrast's
  `filter`); per stratum (unit x label), the batches of the contrast each with >= MIN_PER_BATCH cells; the stratum gets
  m = min(CAP_PER_BATCH, counts) cells per batch, the m with the smallest selection key `sel_key` (selection_keys:
  blake2b-64 of '<KEY_SEED>:<cell id>' with person KEY_PERSON, stored as uint64 in rows.parquet and sorted as uint64).
  The cell-set builder embedded, per (section, quota label, eligibility group), the embed_cap cells with the smallest
  keys; when every section of a contrast has embed_cap >= CAP_PER_BATCH, the label is the set's quota label and the
  filter, unit and batch keys are section-level or eligibility columns, the selection among the embedded cells equals
  the selection among all cells (nested_in_cap; required for primary contrasts).
- Space: PCA_DIM-d PCA (centred, unscaled, svd_solver 'full') of the arm's embedding fitted on the scored cells of the
  contrast ("pca50", primary); the raw 768-d embedding ("raw", secondary).
- B (primary endpoint): per stratum, exact Euclidean kNN graph (LISI_K = 90 neighbours including self, as
  scib_metrics.nearest_neighbors.pynndescent(X, 90) returns), per-cell LISI = scib_metrics.lisi_knn(perplexity =
  LISI_K // 3 = 30, the scib default for 90 neighbours), scaled s_i = (LISI_i - 1)/(n_batches - 1); B_stratum =
  mean_i s_i / mean_p mean_i s_i(perm p), p = 0..PERMUTATIONS-1 permutations of the batch labels within the stratum on
  the same graph (np.random.default_rng(p).permutation; identical for every arm). B_unit = cell-weighted mean of its
  strata (weights 2m); B = mean of the units (equal weight per tumour / donor). 1 = as mixed as random.
- CBNR (twin of B): per stratum, share of the CBNR_K nearest neighbours (self excluded) from the other batch divided
  by its random expectation m / (2m - 1); aggregated as B.
- iLISI_median (secondary, scib-compatible): scaled median of the per-cell LISI per stratum (scib's ilisi_knn) /
  its permutation mean; aggregated as B.
- F (guard): per unit and direction (batch a -> b), KNeighborsClassifier(TRANSFER_K = 15, uniform, brute, euclidean)
  fitted on batch a's scored cells with their stratum labels, predicting batch b's; macro-F1 over the unit's stratum
  labels; F_unit = mean of the two directions; F = mean of the units.
- NMI_within (secondary guard): per unit x batch, KMeans(k = number of the unit's labels, n_init 10, random_state 0,
  2 OpenMP threads as eval_utils.KMEANS_*) NMI vs the labels; averaged over batches, then units. nmi_random: the same
  on N(0, I) 50-d values of the same cells (the precondition NMI_within > nmi_random).
- purity_within (secondary): share of the 15 nearest same-batch neighbours with the cell's label; as F.
- kBET (secondary): scib_metrics.kbet_per_label on the unit's scored cells (KBET_K = 50 neighbours incl. self, as the
  scib Benchmarker), mean over units. graph_connectivity: scib_metrics.graph_connectivity (GC_K = 15), mean over units.
- probe (descriptive): per unit, LogisticRegression(max_iter 2000) on the first PROBE_DIM PCA components, GroupKFold
  (PROBE_FOLDS) over spatial blocks (section x PROBE_BLOCK_UM grid), balanced accuracy (0.5 = no batch information).
- kmeans_global (descriptive, xhs1022 set): k-means of all the set's cells (k = labels, eval_utils.KMEANS_*), NMI / ARI.
- Controls on A0 (per seed): offset (+v on the second batch, ||v|| = 2 x the median within-stratum distance of the
  batch centroids to their mean, measured on A0, direction N(0, I) seeded), isotropic noise (SD calibrated on each A0
  seed's own embedding to lower NMI_within by 0.05 +- 0.005), Harmony (harmonypy on the pca50 space, batch = contrast
  batch) and per-(unit x batch) centring. The registered offset control adds the A0 offset to the anchor space (Harmony,
  or centring) and is judged against it (offset_anchor); the offset on A0 itself is descriptive (B >= 0 caps its fall
  at B(A0)).
- Pseudo-batch reference: each section split at the median of its first spatial principal axis, B of the halves
  within (unit, batch, label) strata ("no technical effect" reference, descriptive).
- Mechanism (within-model, raw 768-d): leverage = median ||e1 - e2|| / d15(e2); following = share of the own token's
  effect (e_OWN - e_REF) that moves with the token under SWAP (`following`).

Positions: `obs` frames hold the cell set's rows with their row numbers as index (read rows.parquet with its default
RangeIndex and filter it with apply_filter); strata, embeddings Z, `section` and `xy` arrays are indexed by these row
numbers (Z has one row per row of rows.parquet).
"""
from __future__ import annotations

import os

# Before any numba / jax import (scib-metrics, umap, pynndescent): numba compiles for a generic CPU (identical on every
# node), jax runs on the CPU
os.environ.setdefault("NUMBA_CPU_NAME", "generic")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import hashlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# scib_metrics.graph_connectivity calls the deprecated pd.value_counts once per unit (one warning line each)
warnings.filterwarnings("ignore", message="pandas.value_counts is deprecated", category=FutureWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ablation" / "ablation_pipeline"))
# Never edited (its sha1 is in every lung evaluation_complete marker): import only
from evaluate_ablation_run import embedding_statistics, label_conditioned_asw  # noqa: E402,F401
from eval_utils import KMEANS_N_INIT, KMEANS_RANDOM_STATE, KMEANS_THREADS  # noqa: E402

PCA_DIM = 50
LISI_K = 90
LISI_PERPLEXITY = LISI_K // 3
CBNR_K = 30
PERMUTATIONS = 10
CAP_PER_BATCH = 1000
MIN_PER_BATCH = 100
TRANSFER_K = 15
PURITY_K = 15
KBET_K = 50
GC_K = 15
PROBE_DIM = 10
PROBE_BLOCK_UM = 500.0
PROBE_FOLDS = 5
NOISE_TARGET_NMI_DROP = 0.05
NOISE_TOLERANCE = 0.005
LISI_INVALID_MAX_FRACTION = 0.001   # scib returns LISI = -1 when the perplexity search fails (H == 0)
# Selection key (one function for the cell-set builder and the metrics; registry `selection`)
KEY_SEED = 0
KEY_PERSON = b"terra-mtk-cells"
KEY_COLUMN = "sel_key"
KEY_CHECK_ROWS = 10_000             # rows whose stored key the metric job recomputes (random, seed 0)


# ----------------------------------------------------------------------------------------------------------------------
# Cells
# ----------------------------------------------------------------------------------------------------------------------
def selection_keys(cell_ids, seed=KEY_SEED) -> np.ndarray:
    """uint64 key of each cell id: blake2b-64 of '<seed>:<cell id>' with person KEY_PERSON (independent of row order
    and of the other cells; registered, section 3.6 of the design)."""
    data = b"".join(hashlib.blake2b(f"{int(seed)}:{c}".encode("utf-8"), digest_size=8,
                                    person=KEY_PERSON).digest() for c in cell_ids)
    return np.frombuffer(data, dtype="<u8").astype(np.uint64)


def check_selection_keys(rows: pd.DataFrame, n_check: int = KEY_CHECK_ROWS, seed: int = 0) -> int:
    """Recompute the key of `n_check` random rows (np.random.default_rng(seed); all rows if fewer) and compare it with
    the stored uint64 `sel_key`; raise on another dtype or any mismatch. Returns the number of rows checked."""
    if KEY_COLUMN not in rows.columns:
        raise ValueError(f"rows.parquet has no {KEY_COLUMN} column")
    if rows[KEY_COLUMN].dtype != np.uint64:
        raise ValueError(f"{KEY_COLUMN} is stored as {rows[KEY_COLUMN].dtype}, not uint64 (an int64 view sorts keys "
                         ">= 2^63 wrongly)")
    n = len(rows)
    pick = np.sort(np.random.default_rng(seed).choice(n, size=min(int(n_check), n), replace=False))
    expected = selection_keys(rows["cell_id"].astype(str).to_numpy()[pick], KEY_SEED)
    stored = rows[KEY_COLUMN].to_numpy(dtype=np.uint64)[pick]
    bad = np.flatnonzero(expected != stored)
    if len(bad):
        first = int(pick[bad[0]])
        raise ValueError(f"{len(bad)} of {len(pick)} checked rows hold another {KEY_COLUMN} than selection_keys "
                         f"(first: row {first}, cell {rows['cell_id'].iloc[first]!r}): the cell set was built with "
                         "another key")
    return int(len(pick))


def filter_mask(obs: pd.DataFrame, filt: dict | None) -> np.ndarray:
    """Rows matching a contrast filter: each column equals the value, or is in the list (missing values never match)."""
    mask = np.ones(len(obs), dtype=bool)
    for column, value in (filt or {}).items():
        if column not in obs.columns:
            raise KeyError(f"filter column {column!r} is not a column of the rows")
        values = list(value) if isinstance(value, (list, tuple, set)) else [value]
        mask &= obs[column].isin(values).to_numpy()
    return mask


def apply_filter(obs: pd.DataFrame, filt: dict | None) -> pd.DataFrame:
    """The rows of `obs` matching the filter (filter_mask), keeping their index (the row numbers)."""
    return obs[filter_mask(obs, filt)]


def _positions(obs: pd.DataFrame) -> np.ndarray:
    pos = obs.index.to_numpy()
    if not np.issubdtype(pos.dtype, np.integer) or (len(pos) and pos.min() < 0) or not obs.index.is_unique:
        raise ValueError("obs needs its row numbers as a unique non-negative integer index (rows.parquet read with "
                         "its RangeIndex)")
    return pos.astype(np.int64)


def balanced_strata(obs: pd.DataFrame, unit_key: str, label_key: str, batch_key: str, batches,
                    cap: int = CAP_PER_BATCH, min_cells: int = MIN_PER_BATCH, require_all: bool = True,
                    key_col: str = KEY_COLUMN) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Strata (unit x label) of the contrast's `batches` (>= 2). A batch takes part in a stratum if it has >= min_cells
    cells there; require_all (2-batch contrasts, the registered default): every batch must take part, else the stratum
    is dropped; otherwise (multi-section reference groups) >= 2 batches must. m = min(cap, counts of the taking part
    batches) cells per batch, the m smallest uint64 keys `key_col` (ties, never expected, by row number). Positions
    are obs's index (row numbers). Returns (strata table: unit, label, m, batches (tuple), idx (dict batch -> sorted
    row numbers), n_available (dict); sorted row numbers of all scored cells).
    """
    batches = tuple(batches)
    if len(batches) < 2:
        raise ValueError("a contrast needs at least two batches")
    if key_col not in obs.columns or obs[key_col].dtype != np.uint64:
        raise ValueError(f"the selection needs the uint64 key column {key_col!r}")
    o = obs[[unit_key, label_key, batch_key]].copy()
    o["pos"] = _positions(obs)
    o["key"] = obs[key_col].to_numpy(dtype=np.uint64)
    o = o[o[batch_key].isin(batches) & o[label_key].notna() & o[unit_key].notna()]
    rows = []
    for (unit, label), g in o.groupby([unit_key, label_key], observed=True, sort=True):
        counts = g[batch_key].value_counts()
        present = tuple(b for b in batches if counts.get(b, 0) >= min_cells)
        if len(present) < 2 or (require_all and len(present) < len(batches)):
            continue
        m = int(min(cap, *(counts[b] for b in present)))
        idx = {}
        for b in present:
            gb = g[g[batch_key] == b]
            pos, key = gb["pos"].to_numpy(), gb["key"].to_numpy(dtype=np.uint64)
            idx[b] = np.sort(pos[np.lexsort((pos, key))[:m]])
        rows.append({"unit": unit, "label": label, "m": m, "batches": present, "idx": idx,
                     "n_available": {b: int(counts[b]) for b in present}})
    strata = pd.DataFrame(rows)
    if strata.empty:
        raise ValueError("no stratum has enough cells in two or more batches")
    scored = np.sort(np.concatenate([np.concatenate(list(r["idx"].values())) for _, r in strata.iterrows()]))
    return strata, scored


def strata_definition_tsv(strata: pd.DataFrame, batches) -> str:
    """The definition of the strata (unit, label, m, the batches taking part and each batch's available cells) as TSV
    text: identical for every run and mode of a contrast (its sha256 is the metric files' strata_sha256)."""
    batches = tuple(batches)
    lines = ["\t".join(["unit", "label", "m", "batches"] + [f"n_available_{b}" for b in batches])]
    for _, r in strata.iterrows():
        lines.append("\t".join([str(r["unit"]), str(r["label"]), str(int(r["m"])), ",".join(map(str, r["batches"]))]
                               + [str(r["n_available"].get(b, 0)) for b in batches]))
    return "\n".join(lines) + "\n"


def scored_cells_sha256(obs_or_cell_ids, scored: np.ndarray) -> str:
    """sha256 of '\\n'.join of the scored cells' ids in ascending row order (`obs_or_cell_ids`: a frame with cell_id
    indexed by row number, or a cell-id array indexed by row number)."""
    if isinstance(obs_or_cell_ids, pd.DataFrame):
        ids = obs_or_cell_ids.loc[np.sort(scored), "cell_id"].astype(str).tolist()
    else:
        ids = [str(c) for c in np.asarray(obs_or_cell_ids, dtype=object)[np.sort(scored)]]
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def _section_level(rows: pd.DataFrame, column: str, section_key: str = "section") -> bool:
    """Whether a column is constant within each section (missing values count as one value)."""
    if column == section_key:
        return True
    return bool((rows.groupby(section_key, observed=True, sort=False)[column].nunique(dropna=False) <= 1).all())


def nested_in_cap(contrast: dict, rows: pd.DataFrame, embed_caps: dict, quota_label: str, eligibility=(),
                  cap: int = CAP_PER_BATCH) -> tuple[bool, dict]:
    """
    Whether the contrast's selection among the embedded cells equals the selection among all cells (the nesting rule):
    every section of the contrast's batches (after its filter) has embed_cap >= cap, the label is the cell set's quota
    label, and the filter, unit and batch columns are section-level (constant within each section of the set's rows:
    role, tech_group, pair_id, ...) or eligibility columns of the set. Also refused: a section whose embedded cells of
    one (quota label, eligibility group) exceed its embed_cap (the sections table changed since the build).
    `embed_caps`: section -> embed_cap of the set's sections table. Returns (nested, details: sections, cap_bound (min
    embed_cap of the sections), problems).
    """
    eligibility = list(eligibility or [])
    batch_key = contrast["batch_key"]
    sub = apply_filter(rows, contrast.get("filter"))
    sub = sub[sub[batch_key].isin(list(contrast["batches"]))]
    sections = sorted(sub["section"].astype(str).unique())
    problems = []
    caps = {}
    for section in sections:
        if section not in embed_caps:
            problems.append(f"section {section} is not in the sections table")
            continue
        caps[section] = int(embed_caps[section])
        if caps[section] < cap:
            problems.append(f"section {section} has embed_cap {caps[section]} < {cap}")
    if contrast["label_key"] != quota_label:
        problems.append(f"label {contrast['label_key']} is not the cell set's quota label {quota_label}")
    own = rows[rows["section"].astype(str).isin(sections)]
    checked = [("filter", c) for c in (contrast.get("filter") or {})] + [("unit", contrast["unit_key"]),
                                                                          ("batch", batch_key)]
    for what, column in checked:
        if column in eligibility:
            continue
        if column not in own.columns:
            problems.append(f"{what} column {column} is not a column of the rows")
        elif len(own) and not _section_level(own, column):
            problems.append(f"{what} column {column} varies within a section and is not an eligibility column")
    if len(own) and quota_label in own.columns:
        group = ["section", quota_label] + [c for c in eligibility if c in own.columns]
        counts = own.groupby(group, observed=True, dropna=True).size()
        for key, n in counts.items():
            section = key[0] if isinstance(key, tuple) else key
            if section in caps and int(n) > caps[section]:
                problems.append(f"section {section} holds {int(n)} embedded cells of {key} > its embed_cap "
                                f"{caps[section]} (the sections table changed after the cell set was built)")
                break
    cap_bound = min(caps.values()) if caps else None
    return not problems, {"sections": sections, "cap_bound": cap_bound, "problems": problems}


# ----------------------------------------------------------------------------------------------------------------------
# Spaces
# ----------------------------------------------------------------------------------------------------------------------
def pca_space(X: np.ndarray, fit_idx: np.ndarray, dim: int = PCA_DIM) -> tuple[np.ndarray, float]:
    """
    PCA (centred, unscaled, full SVD) fitted on the scored cells `fit_idx` of the contrast and applied to every row
    of X (controls / pseudo-batches can then use cells outside the balanced subsets in the same basis). Returns
    (scores of all rows, explained-variance share on the fitted cells).
    """
    from sklearn.decomposition import PCA

    pca = PCA(n_components=dim, svd_solver="full").fit(np.asarray(X[fit_idx], dtype=np.float64))
    Z = pca.transform(np.asarray(X, dtype=np.float64)).astype(np.float32)
    return Z, float(pca.explained_variance_ratio_.sum())


def harmony_space(Z: np.ndarray, fit_idx: np.ndarray, batch: np.ndarray, random_state: int = 0):
    """
    harmonypy on the pca50 scores of the scored cells (batch = the contrast's batch). Returns (array of Z's shape
    with the corrected rows at fit_idx and NaN elsewhere, harmonypy version), or (None, None) without harmonypy.
    """
    try:
        import harmonypy
    except ImportError:
        return None, None
    Zs = np.asarray(Z[fit_idx], np.float64)
    meta = pd.DataFrame({"batch": pd.Categorical(np.asarray(batch)[fit_idx].astype(str))})
    try:
        ho = harmonypy.run_harmony(Zs, meta, ["batch"], random_state=random_state)
    except TypeError:  # versions without random_state
        ho = harmonypy.run_harmony(Zs, meta, ["batch"])
    Zc = np.asarray(ho.Z_corr)
    if Zc.shape != Zs.shape:  # 0.0.x returns (dims x cells)
        Zc = Zc.T
    if Zc.shape != Zs.shape:
        raise ValueError(f"unexpected harmony output shape {Zc.shape} for input {Zs.shape}")
    out = np.full(Z.shape, np.nan, dtype=np.float32)
    out[fit_idx] = Zc
    return out, getattr(harmonypy, "__version__", "?")


def center_space(Z: np.ndarray, fit_idx: np.ndarray, unit: np.ndarray, batch: np.ndarray) -> np.ndarray:
    """Per-(unit x batch) centring of the scored cells to their unit mean (fallback / secondary correction);
    rows outside fit_idx are NaN."""
    out = np.full(Z.shape, np.nan, dtype=np.float32)
    Zs = np.asarray(Z[fit_idx], dtype=np.float64)
    u, b = np.asarray(unit)[fit_idx], np.asarray(batch)[fit_idx]
    for uu in np.unique(u):
        mu = u == uu
        m_u = Zs[mu].mean(0)
        for bb in np.unique(b[mu]):
            mb = mu & (b == bb)
            Zs[mb] += m_u - Zs[mb].mean(0)
    out[fit_idx] = Zs
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Neighbours and LISI
# ----------------------------------------------------------------------------------------------------------------------
def knn_incl_self(Z: np.ndarray, k: int):
    """Exact Euclidean kNN (brute force) including self, as scib's pynndescent wrapper returns it."""
    from sklearn.neighbors import NearestNeighbors

    k = min(k, len(Z))
    dist, idx = NearestNeighbors(n_neighbors=k, algorithm="brute", metric="euclidean").fit(Z).kneighbors(Z)
    return idx, dist.astype(np.float32)


def drop_self(idx: np.ndarray, k: int) -> np.ndarray:
    """The first k neighbours of each row other than the row itself (robust to duplicates)."""
    rows = np.arange(len(idx))[:, None]
    order = np.argsort(idx == rows, axis=1, kind="stable")  # self (if present) moves to the end, order kept
    return np.take_along_axis(idx, order, axis=1)[:, :k]


def shift_distances(idx: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """
    Each row's distances minus its smallest non-self distance (self set to 0). The perplexity search of
    scib_metrics.lisi_knn computes P_j = exp(-beta d_j) in float32 without this shift, so a cell whose neighbour
    distances are large relative to their spread underflows (sum P = 0 -> H = 0 -> simpson -1 -> LISI = -1, a value
    np.nanmedian keeps). H(beta), P and hence LISI are invariant to a per-row shift, so the shift changes nothing else
    (checked in test_lisi_shift_invariance).
    """
    rows = np.arange(len(idx))[:, None]
    is_self = idx == rows
    d = np.where(is_self, np.inf, dist)
    shifted = dist - d.min(axis=1, keepdims=True)
    return np.where(is_self, 0.0, np.maximum(shifted, 0.0)).astype(np.float32)


def per_cell_lisi(idx: np.ndarray, dist: np.ndarray, codes: np.ndarray, perplexity: float = LISI_PERPLEXITY,
                  shift: bool = True):
    """scib_metrics.lisi_knn on a precomputed graph (distances row-shifted, see shift_distances); returns (lisi,
    number of invalid cells (scib's -1 sentinel or non-finite))."""
    from scib_metrics import lisi_knn
    from scib_metrics.nearest_neighbors import NeighborsResults

    d = shift_distances(idx, dist) if shift else dist
    lisi = np.asarray(lisi_knn(NeighborsResults(indices=idx, distances=d), codes, perplexity=perplexity), float)
    invalid = ~np.isfinite(lisi) | (lisi < 0.5)   # scib's sentinel is -1; float32 rounding gives 0.99999...
    n_labels = len(np.unique(codes))
    lisi = np.where(invalid, np.nan, np.clip(lisi, 1.0, float(n_labels)))
    return lisi, int(invalid.sum())


def stratum_mixing(Z_s: np.ndarray, codes: np.ndarray) -> dict:
    """B, CBNR and the scib-median iLISI of one balanced stratum (codes 0..k-1, m cells each, k >= 2)."""
    n = len(Z_s)
    k = int(codes.max()) + 1
    m = int((codes == 0).sum())
    idx, dist = knn_incl_self(Z_s, LISI_K)
    lisi, bad = per_cell_lisi(idx, dist, codes)
    if bad > LISI_INVALID_MAX_FRACTION * n:
        raise FloatingPointError(f"{bad} of {n} cells without a valid LISI (perplexity search failed)")
    ok = np.isfinite(lisi)
    scaled = (lisi[ok] - 1.0) / (k - 1)
    perm_mean, perm_median = [], []
    for p in range(PERMUTATIONS):
        pc = np.random.default_rng(p).permutation(codes)
        lp, _ = per_cell_lisi(idx, dist, pc)
        okp = np.isfinite(lp)
        perm_mean.append(((lp[okp] - 1.0) / (k - 1)).mean())
        perm_median.append((np.median(lp[okp]) - 1.0) / (k - 1))
    nb = drop_self(idx, CBNR_K)
    other = (codes[nb] != codes[:, None]).mean()
    return {"n": n, "m": m, "k": k, "lisi_mean_scaled": float(scaled.mean()),
            "perm_mean_scaled": float(np.mean(perm_mean)), "B": float(scaled.mean() / np.mean(perm_mean)),
            "iLISI_median_rel": float(((np.median(lisi[ok]) - 1.0) / (k - 1)) / np.mean(perm_median)),
            "CBNR": float(other / ((n - m) / (n - 1))), "lisi_invalid": bad}


def _stratum_cells(r):
    """Positional indices and batch codes (order of r['batches']) of one stratum."""
    sel = np.concatenate([r["idx"][b] for b in r["batches"]])
    codes = np.concatenate([np.full(len(r["idx"][b]), j) for j, b in enumerate(r["batches"])])
    return sel, codes


def endpoint_mixing(Z: np.ndarray, strata: pd.DataFrame, batches: tuple | None = None) -> tuple[dict, pd.DataFrame]:
    """B / CBNR / iLISI_median_rel per stratum, per unit (cell-weighted) and overall (units equally weighted)."""
    rows = []
    for _, r in strata.iterrows():
        sel, codes = _stratum_cells(r)
        rows.append({"unit": r["unit"], "label": r["label"], **stratum_mixing(Z[sel], codes)})
    per = pd.DataFrame(rows)
    out = {}
    for key in ("B", "CBNR", "iLISI_median_rel"):
        unit_means = {str(u): float(np.average(g[key], weights=g["n"])) for u, g in per.groupby("unit", sort=True)}
        out[key] = float(np.mean(list(unit_means.values())))
        out[f"{key}_per_unit"] = unit_means
    out["n_strata"] = len(per)
    out["n_cells"] = int(per["n"].sum())
    out["lisi_invalid"] = int(per["lisi_invalid"].sum())
    return out, per


# ----------------------------------------------------------------------------------------------------------------------
# Guards and secondary readouts
# ----------------------------------------------------------------------------------------------------------------------
def _unit_cells(strata, unit):
    """Scored cells of one unit: positional indices, labels, batch names."""
    s = strata[strata["unit"] == unit]
    idx, lab, bat = [], [], []
    for _, r in s.iterrows():
        for b in r["batches"]:
            idx.append(r["idx"][b])
            lab += [r["label"]] * len(r["idx"][b])
            bat += [b] * len(r["idx"][b])
    return np.concatenate(idx), np.asarray(lab, dtype=object), np.asarray(bat, dtype=object)


def _units(strata):
    return sorted(strata["unit"].unique(), key=str)


def transfer_f1(Z: np.ndarray, strata: pd.DataFrame, batches: tuple | None = None) -> dict:
    """
    F: leave-one-batch-out kNN label transfer per unit: for each batch h, a KNeighborsClassifier (k 15) fitted on the
    unit's other batches predicts h's cells; macro-F1 over the labels of h's strata; F_unit = mean over h (= both
    directions for two batches); F = mean of the units.
    """
    from sklearn.metrics import f1_score
    from sklearn.neighbors import KNeighborsClassifier

    per_unit = {}
    for unit in _units(strata):
        idx, lab, bat = _unit_cells(strata, unit)
        scores = {}
        for h in sorted(set(bat), key=str):
            tr, te = bat != h, bat == h
            labels = sorted(set(lab[te]), key=str)
            clf = KNeighborsClassifier(n_neighbors=TRANSFER_K, weights="uniform", algorithm="brute",
                                       metric="euclidean").fit(Z[idx[tr]], lab[tr])
            scores[str(h)] = float(f1_score(lab[te], clf.predict(Z[idx[te]]), labels=labels, average="macro",
                                            zero_division=0))
        per_unit[str(unit)] = {"to_batch": scores, "F": float(np.mean(list(scores.values())))}
    return {"F": float(np.mean([v["F"] for v in per_unit.values()])), "F_per_unit": per_unit}


def within_batch_structure(Z: np.ndarray, strata: pd.DataFrame, batches: tuple | None = None) -> dict:
    """NMI_within (k-means, k = labels of the unit x batch) and purity_within (15-NN label share), per unit x batch."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import normalized_mutual_info_score
    from threadpoolctl import threadpool_limits

    nmi, pur = [], []
    for unit in _units(strata):
        idx, lab, bat = _unit_cells(strata, unit)
        for b in sorted(set(bat), key=str):
            sel = bat == b
            k = len(set(lab[sel]))
            X = np.ascontiguousarray(Z[idx[sel]], dtype=np.float32)
            with threadpool_limits(limits=KMEANS_THREADS, user_api="openmp"):
                cl = KMeans(n_clusters=k, n_init=KMEANS_N_INIT, random_state=KMEANS_RANDOM_STATE).fit_predict(X)
            nmi.append(normalized_mutual_info_score(lab[sel], cl))
            nb, _ = knn_incl_self(X, PURITY_K + 1)
            nb = drop_self(nb, PURITY_K)
            pur.append(float((lab[sel][nb] == lab[sel][:, None]).mean()))
    return {"NMI_within": float(np.mean(nmi)), "purity_within": float(np.mean(pur))}


def scib_batch_readouts(Z: np.ndarray, strata: pd.DataFrame, batches: tuple | None = None) -> dict:
    """kBET per label (50-NN) and graph connectivity (15-NN) per unit, means over units (scib_metrics)."""
    from scib_metrics import graph_connectivity, kbet_per_label
    from scib_metrics.nearest_neighbors import NeighborsResults

    kb, gc = [], []
    for unit in _units(strata):
        idx, lab, bat = _unit_cells(strata, unit)
        i50, d50 = knn_incl_self(Z[idx], KBET_K)
        kb.append(float(kbet_per_label(NeighborsResults(indices=i50, distances=d50), bat, lab)))
        gc.append(float(graph_connectivity(NeighborsResults(indices=i50[:, :GC_K], distances=d50[:, :GC_K]), lab)))
    return {"kBET": float(np.nanmean(kb)), "graph_connectivity": float(np.mean(gc))}


def batch_probe(Z: np.ndarray, strata: pd.DataFrame, section: np.ndarray, xy: np.ndarray) -> dict:
    """Descriptive: balanced accuracy of a logistic batch probe on the first PROBE_DIM components, GroupKFold over
    spatial blocks (section x PROBE_BLOCK_UM grid), per unit (chance = 1 / number of batches)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold

    acc = []
    for unit in _units(strata):
        idx, _, bat = _unit_cells(strata, unit)
        blocks = pd.Series([f"{s}|{int(x // PROBE_BLOCK_UM)}|{int(y // PROBE_BLOCK_UM)}"
                            for s, (x, y) in zip(section[idx], xy[idx])]).astype("category").cat.codes.to_numpy()
        folds = min(PROBE_FOLDS, len(np.unique(blocks)))
        scores = []
        for tr, te in GroupKFold(n_splits=folds).split(Z[idx], bat, blocks):
            if len(set(bat[tr])) < 2 or len(set(bat[te])) < 2:
                continue
            clf = LogisticRegression(max_iter=2000).fit(Z[idx[tr], :PROBE_DIM], bat[tr])
            scores.append(balanced_accuracy_score(bat[te], clf.predict(Z[idx[te], :PROBE_DIM])))
        acc.append(np.mean(scores) if scores else np.nan)
    return {"probe_balanced_accuracy": float(np.nanmean(acc))}


# ----------------------------------------------------------------------------------------------------------------------
# Controls
# ----------------------------------------------------------------------------------------------------------------------
def offset_control(Z: np.ndarray, strata: pd.DataFrame, batch: np.ndarray, seed: int = 0,
                   norm: float | None = None):
    """
    Synthetic per-batch offset: every batch but the first of each stratum's batch order gets its own seeded random
    direction (np.random.default_rng([seed, j])) of length `norm`; norm None = 2 x the median over strata of the
    distance between the stratum's batch centroids and their mean, measured on Z. Returns (Z + offsets, norm).
    The registered control measures the norm on A0 and adds the offset to the anchor space (Harmony or centring of
    A0), where B has room to fall: on A0 itself B >= 0 caps the fall at B(A0), which may be below the SESOI.
    """
    if norm is None:
        d = []
        for _, r in strata.iterrows():
            cents = np.stack([Z[r["idx"][b]].mean(0) for b in r["batches"]])
            d += list(np.linalg.norm(cents - cents.mean(0), axis=1))
        norm = 2 * float(np.median(d))
    norm = float(norm)
    order = list(dict.fromkeys(b for bs in strata["batches"] for b in bs))
    out = np.array(Z, dtype=np.float32, copy=True)
    for j, b in enumerate(order[1:], start=1):
        v = np.random.default_rng([seed, j]).standard_normal(Z.shape[1])
        out[np.asarray(batch) == b] += (v * norm / np.linalg.norm(v)).astype(np.float32)
    return out, norm


def noise_control(Z: np.ndarray, rel_sd: float, seed: int = 0) -> np.ndarray:
    """Isotropic Gaussian noise, SD = rel_sd x the RMS per-dimension SD of Z (same draw for every seed: seed 0)."""
    scale = rel_sd * float(np.sqrt(np.nanmean(Z.var(0))))
    return (Z + np.random.default_rng(seed).standard_normal(Z.shape).astype(np.float32) * scale).astype(np.float32)


def calibrate_noise(Z: np.ndarray, strata: pd.DataFrame, target_drop: float = NOISE_TARGET_NMI_DROP,
                    tol: float = NOISE_TOLERANCE, lo: float = 0.0, hi: float = 3.0,
                    max_iter: int = 14) -> tuple[float, float]:
    """Bisection on rel_sd so that NMI_within drops by target_drop (each A0 seed on its own embedding, so that
    the A0 jobs need no dependency); returns (rel_sd, drop)."""
    base = within_batch_structure(Z, strata)["NMI_within"]
    drop = 0.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        drop = base - within_batch_structure(noise_control(Z, mid), strata)["NMI_within"]
        if abs(drop - target_drop) <= tol:
            return mid, drop
        lo, hi = (mid, hi) if drop < target_drop else (lo, mid)
    return 0.5 * (lo + hi), drop


def pseudo_batch_B(Z: np.ndarray, obs: pd.DataFrame, unit_key: str, label_key: str, batch_key: str,
                   section_key: str, batches: tuple, xy: np.ndarray) -> dict:
    """B of spatial halves (first principal axis of the section's xy, median split) as pseudo-batches within
    (unit x batch, label) strata: the no-technical-effect reference (descriptive). obs: the contrast's rows (index =
    row numbers); Z and xy (n_rows, 2): all rows, indexed by row number. The batch may be the section itself
    (xhs1022_tg3 / tg4: batch_key == section_key)."""
    o = obs[list(dict.fromkeys([unit_key, label_key, batch_key, section_key, "cell_id", KEY_COLUMN]))].copy()
    xy_o = np.asarray(xy, dtype=np.float64)[_positions(obs)]
    half = np.full(len(o), None, dtype=object)
    for s in o.loc[o[batch_key].isin(batches), section_key].unique():
        sel = (o[section_key] == s).to_numpy()
        c = xy_o[sel] - xy_o[sel].mean(0)
        proj = c @ np.linalg.svd(c, full_matrices=False)[2][0]
        half[np.flatnonzero(sel)] = np.where(proj <= np.median(proj), "h0", "h1")
    o["pseudo_batch"] = half
    o["pseudo_unit"] = o[unit_key].astype(str) + "|" + o[batch_key].astype(str)
    strata, _ = balanced_strata(o, "pseudo_unit", label_key, "pseudo_batch", ("h0", "h1"))
    res, _ = endpoint_mixing(Z, strata)
    per_batch = {}
    for b in batches:
        vals = [v for u, v in res["B_per_unit"].items() if u.endswith(f"|{b}")]
        per_batch[str(b)] = float(np.mean(vals)) if vals else np.nan
    return {"B_pseudo": float(np.nanmean(list(per_batch.values()))), "B_pseudo_per_batch": per_batch}


def nmi_random(strata: pd.DataFrame, seed: int = 0, dim: int = PCA_DIM) -> float:
    """NMI_within of N(0, I) `dim`-d values of the scored cells (np.random.default_rng(seed)): the floor every arm's
    NMI_within must exceed (registered precondition)."""
    scored = np.sort(np.concatenate([np.concatenate(list(r["idx"].values())) for _, r in strata.iterrows()]))
    Z = np.zeros((int(scored.max()) + 1, dim), dtype=np.float32)
    Z[scored] = np.random.default_rng(seed).standard_normal((len(scored), dim)).astype(np.float32)
    return float(within_batch_structure(Z, strata)["NMI_within"])


def kmeans_global(Z: np.ndarray, labels) -> dict:
    """Descriptive (xhs1022 set): k-means of the cells (k = their distinct labels; eval_utils.KMEANS_N_INIT,
    KMEANS_RANDOM_STATE, KMEANS_THREADS as the campaign's xhs1022 scores) and its NMI / ARI with the labels."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    from threadpoolctl import threadpool_limits

    labels = pd.Series(labels, dtype=object)
    keep = labels.notna().to_numpy()
    lab = labels[keep].astype(str).to_numpy()
    k = int(len(np.unique(lab)))
    if k < 2 or keep.sum() < k:
        raise ValueError(f"k-means needs >= 2 labels and as many cells, got {k} labels and {int(keep.sum())} cells")
    X = np.ascontiguousarray(np.asarray(Z)[keep], dtype=np.float32)
    t0 = time.time()
    with threadpool_limits(limits=KMEANS_THREADS, user_api="openmp"):
        km = KMeans(n_clusters=k, n_init=KMEANS_N_INIT, random_state=KMEANS_RANDOM_STATE).fit(X)
    return {"NMI": float(normalized_mutual_info_score(lab, km.labels_)),
            "ARI": float(adjusted_rand_score(lab, km.labels_)),
            "k": k, "n_cells": int(len(lab)), "n_features": int(X.shape[1]), "n_init": int(KMEANS_N_INIT),
            "random_state": int(KMEANS_RANDOM_STATE), "threads": int(KMEANS_THREADS),
            "seconds": round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------------------------------------------------
# Mechanism (within-model; raw 768-d embeddings of the same cells under two modes)
# ----------------------------------------------------------------------------------------------------------------------
def leverage(E1: np.ndarray, E2: np.ndarray, k: int = 15) -> float:
    """Median over cells of ||e1 - e2|| / distance to the k-th nearest neighbour of e2 (self excluded)."""
    idx, dist = knn_incl_self(E2, k + 1)
    return float(np.median(np.linalg.norm(E1 - E2, axis=1) / np.maximum(dist[:, -1], 1e-12)))


def following(E_own: np.ndarray, E_ref: np.ndarray, E_swap: np.ndarray, group: np.ndarray, token_group: np.ndarray,
              label: np.ndarray, min_rel_norm: float = 1e-3) -> float:
    """
    Token-effect following (relative to OWN, independent of the size of the data-path batch/panel effect).
    tau[x, l] = mean over the cells of token group x (section / batch) in label l of (e_OWN - e_REF): what the own
    token does to them. Under SWAP the cells of x get the token of pi(x) = token_group. Per (x, l):
        f = < mean(e_SWAP - e_OWN), tau[pi(x), l] - tau[x, l] > / || tau[pi(x), l] - tau[x, l] ||^2
    1 = the token's effect moves with the token (identity code, absorption, conditioning alike), 0 = it stays with
    the cells (the effect depends on the cell-token pairing, or there is none). Cell-weighted mean over (x, l);
    NaN if every ||tau[pi(x)] - tau[x]|| is below min_rel_norm x the RMS norm of e_OWN (an inert token).
    """
    scale = float(np.sqrt((E_own ** 2).sum(1).mean()))
    tau, num = {}, {}
    for x in np.unique(group):
        for lab in np.unique(label[group == x]):
            sel = (group == x) & (label == lab)
            tau[(x, lab)] = (E_own[sel] - E_ref[sel]).mean(0)
            num[(x, lab)] = sel
    vals, weights = [], []
    for (x, lab), sel in num.items():
        pis = np.unique(token_group[sel])
        if len(pis) != 1 or pis[0] == x or (pis[0], lab) not in tau:
            continue
        v = tau[(pis[0], lab)] - tau[(x, lab)]
        if np.linalg.norm(v) < min_rel_norm * scale:
            continue
        vals.append(float((E_swap[sel] - E_own[sel]).mean(0) @ v / (v @ v)))
        weights.append(int(sel.sum()))
    return float(np.average(vals, weights=weights)) if vals else np.nan


# ----------------------------------------------------------------------------------------------------------------------
# One embedding of one contrast
# ----------------------------------------------------------------------------------------------------------------------
def score_embedding(Z: np.ndarray, strata: pd.DataFrame, batches: tuple | None = None,
                    section: np.ndarray | None = None,
                    xy: np.ndarray | None = None, secondary: bool = True) -> tuple[dict, pd.DataFrame, dict]:
    """All endpoints of one embedding in one space (Z: rows = all cells of the testbed; strata index into it)."""
    t = {}
    t0 = time.time()
    mix, per = endpoint_mixing(Z, strata)
    t["mixing"] = time.time() - t0
    t0 = time.time()
    out = {**mix, **transfer_f1(Z, strata)}
    t["transfer"] = time.time() - t0
    if secondary:
        t0 = time.time()
        out.update(within_batch_structure(Z, strata))
        t["within"] = time.time() - t0
        t0 = time.time()
        out.update(scib_batch_readouts(Z, strata))
        t["scib"] = time.time() - t0
        if section is not None and xy is not None:
            t0 = time.time()
            out.update(batch_probe(Z, strata, section, xy))
            t["probe"] = time.time() - t0
    return out, per, t
