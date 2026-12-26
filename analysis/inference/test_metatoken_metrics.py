"""
Offline tests of the metrics side of the metatoken integration test: metatoken_metrics_core.py (the 8 checks of the
design's prototype tests on synthetic testbeds, adapted to the uint64 selection key), the cell selection (key test
vectors, uint64 order, the nesting rule against rows in the schema of rows.parquet), and end to end on a synthetic
MI_ROOT written in the on-disk schemas of the design's section 6 (cell sets, embedding folders and records, job records,
a registry, section tables and a manifest of 9 runs: 3 arms x 3 seeds, planted batch effects):
metatoken_integration_metrics.py (stages a0 / 1a / 1b, markers, blinding of the token runs, refusals, Harmony without
harmonypy, the space of the registered offset control with centring and with a harmonypy stand-in, the strata report),
summarize_metatoken_integration.py (calibrate, verdict, its refusals, planted HELPS / NO_EFFECT / HURTS / OVER_MIXING /
INVALID / UNTESTABLE scenarios, the offset control at the B floor of A0 and of the anchor, the guard margins, the
verdicts.tsv columns, the pins of calibration.json and the read lock), the claims rules of calibrate and verdict,
unscorable contrasts as calibration inputs, partly scored comparisons, the inputs behind the embedding records (job
record checks, checkpoint, training genes, a stale cell set), mechanism.json after an amendment,
plot_metatoken_integration.py, submit_metatoken_metrics.sh with stand-ins for bsub and bjobs, and
metatoken_integration_baselines.py on synthetic silver files (with its input checks: silver identity against the
cell set's record, unique cell_ids of the scored cells, also when the baselines exist). Needs numpy, pandas,
pyarrow, pyyaml, scikit-learn, scib-metrics, scanpy, anndata and matplotlib (no TERRA, no GPU); about 8 minutes.

Usage: python test_metatoken_metrics.py [--scratch DIR]
(a new temporary folder is made inside DIR, default the system's; nothing is deleted)
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import importlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_utils  # noqa: E402
import metatoken_decision as md  # noqa: E402
import metatoken_metrics_core as mc  # noqa: E402

N_PASS = 0


def check(condition, message):
    global N_PASS
    if not condition:
        raise AssertionError(f"FAIL {message}")
    N_PASS += 1
    print(f"PASS {message}", flush=True)


def raises(function, exception=Exception, text=""):
    try:
        function()
    except exception as error:
        return text in str(error)
    return False


# ----------------------------------------------------------------------------------------------------------------------
# 1. The prototype's checks of the metrics (synthetic testbeds), with the uint64 selection key
# ----------------------------------------------------------------------------------------------------------------------
def synthetic_testbed(n_units=3, n_labels=6, cells_per_section=3000, dim=768, offset=0.0, seed=0, comp_shift=0.0,
                      label_sep=3.0, spatial=0.5, noise=1.0, batch_names=("cosmx", "xenium_mt")):
    """Units x labels x batches, one section per unit x batch with xy in um, a smooth spatial field, label centroids
    shared across batches, a per-(unit x batch) technical offset and label-composition differences; obs carries the
    registered selection key (sel_key, uint64) like rows.parquet."""
    rng = np.random.default_rng(seed)
    rank = 32
    basis = np.linalg.qr(rng.standard_normal((dim, rank)))[0]
    mu = rng.standard_normal((n_units, n_labels, rank)) * label_sep
    off_dir = rng.standard_normal((n_units, rank))
    off_dir /= np.linalg.norm(off_dir, axis=1, keepdims=True)
    rows, X = [], []
    for u in range(n_units):
        for j, b in enumerate(batch_names):
            p = np.ones(n_labels)
            p[: n_labels // 2] += comp_shift * (1 if j == 0 else -1)
            p = np.clip(p, 0.05, None)
            p /= p.sum()
            lab = rng.choice(n_labels, cells_per_section, p=p)
            xy = rng.uniform(0, 5000, (cells_per_section, 2))
            field = np.stack([np.sin(xy[:, 0] / 700 + k) + np.cos(xy[:, 1] / 900 + 2 * k) for k in range(rank)], 1)
            lat = mu[u, lab] + spatial * field + noise * rng.standard_normal((cells_per_section, rank))
            lat += j * offset * off_dir[u] * label_sep
            X.append(lat @ basis.T + 0.05 * rng.standard_normal((cells_per_section, dim)))
            for i in range(cells_per_section):
                rows.append((f"u{u}", f"L{lab[i]}", b, f"u{u}_{b}", f"u{u}_{b}_c{i}", xy[i, 0], xy[i, 1]))
    obs = pd.DataFrame(rows, columns=["unit", "label", "batch", "section", "cell_id", "x", "y"])
    obs["sel_key"] = mc.selection_keys(obs["cell_id"].to_numpy())
    return obs, np.concatenate(X).astype(np.float32)


def prepare(obs, X, batches=("cosmx", "xenium_mt")):
    strata, scored = mc.balanced_strata(obs, "unit", "label", "batch", batches)
    Z, ev = mc.pca_space(X, scored)
    return strata, scored, Z, ev


def test_lisi_shift_invariance():
    rng = np.random.default_rng(0)
    worst, bad = 0.0, 0
    for scale, offset in ((1.0, 0.0), (1.0, 400.0)):
        Zs = rng.standard_normal((600, 50)).astype(np.float32) * scale
        Zs[:, 0] += offset * (np.arange(600) % 2)
        Zs[:3] += 300.0
        codes = np.repeat([0, 1], 300)
        idx, dist = mc.knn_incl_self(Zs, mc.LISI_K)
        raw, _ = mc.per_cell_lisi(idx, dist, codes, shift=False)
        sh, bad_sh = mc.per_cell_lisi(idx, dist, codes, shift=True)
        ok = np.isfinite(raw)
        worst = max(worst, float(np.abs(raw[ok] - sh[ok]).max()))
        bad += bad_sh
    check(bad == 0 and worst < 1e-4,
          f"LISI shift invariance: shifted distances give scib's LISI (max diff {worst:.1e}) and no invalid cell")


def test_composition_shift_is_not_a_batch_effect():
    obs, X = synthetic_testbed(offset=0.0, comp_shift=1.5, seed=1)
    strata, scored, Z, _ = prepare(obs, X)
    mix, _ = mc.endpoint_mixing(Z, strata)
    check(0.9 < mix["B"] < 1.1 and 0.9 < mix["CBNR"] < 1.1,
          f"a composition shift alone scores B about 1 stratified (B {mix['B']:.3f}, CBNR {mix['CBNR']:.3f})")


def test_offset_monotone_and_mean_vs_median():
    res = []
    for off in (0.0, 0.5, 1.0, 1.5, 2.5):
        obs, X = synthetic_testbed(offset=off, seed=2)
        strata, scored, Z, _ = prepare(obs, X)
        mix, _ = mc.endpoint_mixing(Z, strata)
        res.append((off, mix["B"], mix["iLISI_median_rel"]))
    B = [r[1] for r in res]
    check(all(a > b for a, b in zip(B, B[1:])) and 0.9 < B[0] < 1.1,
          "B falls monotonically with a batch offset (mixed > offset): " + ", ".join(f"{b:.3f}" for b in B))
    check(res[-1][1] > res[-1][2], f"the mean-based B stays above the scib median near separation (B {res[-1][1]:.4f}"
                                   f", median {res[-1][2]:.2e})")


def test_multi_section_reference_group():
    names = tuple(f"s{i}" for i in range(7))
    out = {}
    for off in (0.0, 1.0):
        obs, X = synthetic_testbed(n_units=1, n_labels=5, cells_per_section=1500, offset=0.0, seed=7,
                                   batch_names=names)
        rng = np.random.default_rng(8)
        shifts = {b: rng.standard_normal(X.shape[1]) * off * 0.25 for b in names}
        X = X + np.stack([shifts[b] for b in obs["batch"]]).astype(np.float32)
        strata, scored = mc.balanced_strata(obs, "unit", "label", "batch", names, require_all=False)
        Z, _ = mc.pca_space(X, scored)
        res = mc.score_embedding(Z, strata, secondary=False)[0]
        out[off] = (res["B"], int(strata["batches"].map(len).max()))
    check(0.9 < out[0.0][0] < 1.1 and out[1.0][0] < out[0.0][0] - 0.1 and out[0.0][1] == 7,
          f"multi-section reference group (7 sections, require_all false): B {out[0.0][0]:.3f} mixed, "
          f"{out[1.0][0]:.3f} with section offsets")


def test_controls_and_correction():
    batches = ("cosmx", "xenium_mt")
    obs, X = synthetic_testbed(offset=1.0, seed=3)
    strata, scored, Z, _ = prepare(obs, X)
    batch = obs["batch"].to_numpy()
    base = mc.score_embedding(Z, strata, batches, secondary=False)[0]
    cen = mc.score_embedding(mc.center_space(Z, scored, obs["unit"].to_numpy(), batch), strata, batches,
                             secondary=False)[0]
    Zo, _ = mc.offset_control(Z, strata, batch)
    off = mc.score_embedding(Zo, strata, batches, secondary=False)[0]
    rel, drop = mc.calibrate_noise(Z, strata)
    noi = mc.score_embedding(mc.noise_control(Z, rel), strata, batches, secondary=False)[0]
    check(cen["B"] > base["B"] > off["B"] and noi["B"] > base["B"] and noi["F"] < base["F"],
          f"controls: centring raises B ({base['B']:.3f} -> {cen['B']:.3f}), the offset lowers it ({off['B']:.3f}), "
          f"noise raises B ({noi['B']:.3f}) and lowers F ({base['F']:.3f} -> {noi['F']:.3f})")


def control_readings(offset: float, noise: bool = False, own_norm: bool = False) -> dict:
    """B and F per seed (3 synthetic testbeds, seeds 10-12) of A0, the offset on A0, the centred space (the anchor:
    centring stands in for Harmony, which needs harmonypy), the A0 offset on the centred space (A0 norm; the registered
    offset control), as the a0 metric job computes them; noise=True adds the noise control, own_norm=True the offset
    whose norm is measured on the centred space instead."""
    batches = ("cosmx", "xenium_mt")
    vals = {k: {"B": [], "F": []} for k in ("A0", "offset", "centring", "offset_anchor")
            + (("noise",) if noise else ()) + (("own_norm",) if own_norm else ())}
    rel = None
    for s in range(3):
        obs, X = synthetic_testbed(offset=offset, seed=10 + s)
        strata, scored, Z, _ = prepare(obs, X)
        batch = obs["batch"].to_numpy()
        Zo, norm = mc.offset_control(Z, strata, batch)
        Zc = mc.center_space(Z, scored, obs["unit"].to_numpy(), batch)
        spaces = {"A0": Z, "offset": Zo, "centring": Zc,
                  "offset_anchor": mc.offset_control(Zc, strata, batch, norm=norm)[0]}
        if noise:
            if rel is None:
                rel, _ = mc.calibrate_noise(Z, strata)
            spaces["noise"] = mc.noise_control(Z, rel)
        if own_norm:
            spaces["own_norm"] = mc.offset_control(Zc, strata, batch)[0]
        for k, Zk in spaces.items():
            r = mc.score_embedding(Zk, strata, batches, secondary=False)[0]
            vals[k]["B"].append(r["B"])
            vals[k]["F"].append(r["F"])
    vals["G"] = float(np.mean(vals["centring"]["B"]) - np.mean(vals["A0"]["B"]))
    return vals


def offset_readings(vals: dict) -> dict:
    """control_verdict('offset') of the registered control (the A0 offset on the anchor space vs the anchor), of the
    offset on A0 vs A0 (offset_at_floor) and, if computed, of the offset whose norm was measured on the anchor space."""
    pairs = [("registered", "offset_anchor", "centring"), ("on_A0", "offset", "A0"),
             ("own_norm", "own_norm", "centring")]
    return {name: md.control_verdict("offset", vals[ctrl]["B"], vals[ref]["B"], vals[ctrl]["F"], vals[ref]["F"],
                                     vals["G"]) for name, ctrl, ref in pairs if ctrl in vals}


def test_controls_through_the_registered_rule():
    vals = control_readings(1.0, noise=True)
    read = offset_readings(vals)
    ok_noi, v_noi = md.control_verdict("noise", vals["noise"]["B"], vals["A0"]["B"], vals["noise"]["F"],
                                       vals["A0"]["F"], vals["G"])
    check(read["registered"] == (True, "HURTS_BATCH") and read["on_A0"] == (True, "HURTS_BATCH"),
          f"the offset control reads {read['registered'][1]} through the registered rule (the A0 offset on the centred "
          f"space vs the centred space; on A0 itself {read['on_A0'][1]})")
    check(ok_noi and v_noi in ("OVER_MIXING", "HURTS_BIOLOGY", "HURTS_BOTH"),
          f"the noise control reads {v_noi} through the registered rule (G {vals['G']:.3f})")


def test_offset_control_at_the_floor():
    # A strong batch effect that the anchor closes: B >= 0, so the offset on A0 falls by at most B(A0), which is below
    # dB; added to the anchor space (B about 1), the same offset falls far
    vals = control_readings(2.0, own_norm=True)
    read = offset_readings(vals)
    b_a0, dB = float(np.mean(vals["A0"]["B"])), md.sesoi_b(vals["G"])
    check(b_a0 < dB and read["on_A0"][0] is False and read["registered"] == (True, "HURTS_BATCH"),
          f"offset control at the floor (B_A0 {b_a0:.3f} < dB {dB:.3f}): on A0 itself it reads {read['on_A0'][1]} "
          f"(B {np.mean(vals['offset']['B']):.4f}), the registered control (A0 offset on the anchor space, B "
          f"{np.mean(vals['centring']['B']):.3f} -> {np.mean(vals['offset_anchor']['B']):.3f}) passes")
    check(read["own_norm"][0] is False,
          f"the offset norm is A0's: measured on the anchor space it is about 0 and the control reads "
          f"{read['own_norm'][1]} (B {np.mean(vals['own_norm']['B']):.3f})")


def test_pseudo_batch_reference():
    # A reference group whose batch is the section (xhs1022_tg3 / tg4: batch_key == section_key == 'section'): the
    # column list of pseudo_batch_B held 'section' twice and raised 'Cannot index with multidimensional key'
    sections = ("1022_batch22", "1022_batch25")
    obs, X = synthetic_testbed(n_units=1, n_labels=4, cells_per_section=2000, offset=0.5, seed=4,
                               batch_names=sections)
    obs = obs.rename(columns={"unit": "tech_group", "label": "niche_type"})
    obs["section"] = obs["batch"]
    _, scored = mc.balanced_strata(obs, "tech_group", "niche_type", "section", sections, require_all=False)
    Z, _ = mc.pca_space(X, scored)
    xy = obs[["x", "y"]].to_numpy()
    same = mc.pseudo_batch_B(Z, obs, "tech_group", "niche_type", "section", "section", sections, xy)
    twin = mc.pseudo_batch_B(Z, obs.assign(section_copy=obs["section"]), "tech_group", "niche_type", "section_copy",
                             "section", sections, xy)
    check(np.isfinite(same["B_pseudo"]) and set(same["B_pseudo_per_batch"]) == set(sections)
          and all(np.isfinite(v) for v in same["B_pseudo_per_batch"].values()) and same == twin,
          f"pseudo-batch reference with batch == section (TG3 / TG4): B_pseudo {same['B_pseudo']:.3f} per section, the "
          "value of a copy of the section column as the batch")


def test_mechanism_readouts():
    rng = np.random.default_rng(5)
    n, dim = 2000, 64
    own_batch = np.repeat([0, 1], n // 2)
    label = np.tile(np.repeat([0, 1], n // 4), 2)
    panel = np.where(own_batch[:, None] == 1, 4.0, 0.0) * np.eye(dim)[0]
    E_base = rng.standard_normal((n, dim)) + panel + label[:, None] * 3.0 * np.eye(dim)[1]
    token = np.stack([np.zeros(dim), np.eye(dim)[0] * 1.0, np.eye(dim)[2] * 1.0])
    E_own, E_swap, E_ref = E_base + token[own_batch], E_base + token[1 - own_batch], E_base + token[2]
    f_id = mc.following(E_own, E_ref, E_swap, own_batch, 1 - own_batch, label)
    f_inert = mc.following(E_base, E_base, E_base, own_batch, 1 - own_batch, label)
    lev_id = mc.leverage(E_own, E_swap)
    lev_inert = mc.leverage(E_base + 1e-4, E_base)
    check(lev_inert < md.LEVERAGE_INERT_MAX < lev_id and np.isnan(f_inert) and abs(f_id - 1.0) < 0.05,
          f"mechanism readouts: following {f_id:.2f} of an identity code (panel effect 4x the token), NaN when inert; "
          f"leverage {lev_id:.3f} vs {lev_inert:.1e}")


def test_decision_rule_examples():
    rec = md.contrast_verdict([0.46, 0.47, 0.45], [0.40, 0.41, 0.39], [0.71, 0.70, 0.72], [0.70, 0.71, 0.70],
                              harmony_gap=0.2, seeds=md.REGISTERED_SEEDS)
    rec2 = md.contrast_verdict([0.401, 0.409, 0.392], [0.40, 0.41, 0.39], [0.70, 0.71, 0.70], [0.70, 0.71, 0.70],
                               harmony_gap=0.2, seeds=md.REGISTERED_SEEDS)
    rec3 = md.contrast_verdict([0.50, 0.51, 0.49], [0.40, 0.41, 0.39], [0.60, 0.61, 0.60], [0.70, 0.71, 0.70],
                               harmony_gap=0.2, seeds=md.REGISTERED_SEEDS)
    rec4 = md.contrast_verdict([0.401, 0.409, 0.392], [0.40, 0.41, 0.39], [0.70, 0.71, 0.70], [0.70, 0.71, 0.70],
                               harmony_gap=0.03, seeds=md.REGISTERED_SEEDS)
    check([r["verdict"] for r in (rec, rec2, rec3, rec4)] == ["HELPS", "NO_EFFECT", "OVER_MIXING", "UNTESTABLE"]
          and raises(lambda: md.contrast_verdict([0.4, 0.4], [0.4, 0.4], [0.7, 0.7], [0.7, 0.7], 0.2,
                                                 seeds=(1000, 2000)), ValueError),
          "decision-rule examples: HELPS, NO_EFFECT, OVER_MIXING, UNTESTABLE; a missing seed raises")


# ----------------------------------------------------------------------------------------------------------------------
# 2. Selection: keys, uint64 order, nesting
# ----------------------------------------------------------------------------------------------------------------------
KEY_VECTORS = {"1000_batch0_0": 15538228964688331942, "1009_batch12_17": 17091275944649750019,
               "1022_batch38_5": 6297170203581843338, "1022_batch0_123": 5795771312398867497}


def test_selection_keys(root: Path):
    keys = mc.selection_keys(list(KEY_VECTORS), 0)
    check(keys.dtype == np.uint64 and [int(k) for k in keys] == list(KEY_VECTORS.values()),
          "selection_keys gives the 4 registered test vectors (uint64)")
    frame = pd.DataFrame({"cell_id": list(KEY_VECTORS), "sel_key": keys})
    path = root / "keys.parquet"
    frame.to_parquet(path, index=False)
    back = pd.read_parquet(path)
    order = back.sort_values("sel_key", kind="stable")["cell_id"].tolist()
    check(back["sel_key"].dtype == np.uint64 and back["sel_key"].tolist() == [int(k) for k in keys]
          and order == sorted(KEY_VECTORS, key=KEY_VECTORS.get),
          "uint64 keys round-trip through parquet and sort as unsigned (keys >= 2^63 last)")
    as_int64 = keys.view(np.int64)
    check(sorted(KEY_VECTORS, key=KEY_VECTORS.get) != [list(KEY_VECTORS)[i] for i in np.argsort(as_int64)],
          "an int64 view would sort the keys >= 2^63 first (the pitfall the uint64 storage avoids)")
    check(mc.check_selection_keys(back) == 4, "check_selection_keys accepts the stored keys")
    wrong = back.copy()
    wrong.loc[2, "sel_key"] = np.uint64(5)
    check(raises(lambda: mc.check_selection_keys(wrong), ValueError, "another sel_key"),
          "check_selection_keys refuses a key that selection_keys does not give")
    signed = back.copy()
    signed["sel_key"] = signed["sel_key"].astype(np.int64)
    check(raises(lambda: mc.check_selection_keys(signed), ValueError, "not uint64"),
          "check_selection_keys refuses keys stored as int64")
    # balanced_strata takes the m smallest uint64 keys (not the m smallest int64 views)
    obs = pd.DataFrame({"unit": "u", "label": "L", "batch": ["a"] * 4 + ["b"] * 4,
                        "cell_id": [f"a{i}" for i in range(4)] + [f"b{i}" for i in range(4)]})
    obs["sel_key"] = np.array([2 ** 63 + 5, 3, 2 ** 64 - 1, 7, 1, 2 ** 63, 9, 2], dtype=np.uint64)
    strata, scored = mc.balanced_strata(obs, "unit", "label", "batch", ("a", "b"), cap=2, min_cells=1)
    check(strata.iloc[0]["idx"]["a"].tolist() == [1, 3] and strata.iloc[0]["idx"]["b"].tolist() == [4, 7]
          and scored.tolist() == [1, 3, 4, 7],
          "balanced_strata selects the m smallest keys in uint64 order")


def population(seed=0, n_per=(1500, 1300, 400, 1200), labels=("N1", "N2", "N3"), extra_cols=None):
    """Rows of all cells of 4 sections (2 donors x 2 panels) in the column layout of rows.parquet (no embedding cap)."""
    rng = np.random.default_rng(seed)
    secs = [("1000_batch0", "xenium_prime5k", "BK18"), ("1009_batch1", "xenium_skin256", "BK18"),
            ("1000_batch2", "xenium_prime5k", "BK20"), ("1009_batch3", "xenium_skin256", "BK20")]
    parts = []
    for (section, panel, donor), n in zip(secs, n_per):
        lab = rng.choice(list(labels), n * len(labels))
        ids = [f"{section}_{i}" for i in range(len(lab))]
        parts.append(pd.DataFrame({"cell_id": ids, "section": section, "batch_id": section, "panel": panel,
                                   "donor": donor, "role": "primary", "niche_type": lab,
                                   "cell_type": rng.choice(["T1", "T2"], len(lab)),
                                   "x_um": rng.uniform(0, 3000, len(lab)), "y_um": rng.uniform(0, 3000, len(lab))}))
    rows = pd.concat(parts, ignore_index=True)
    rows["sel_key"] = mc.selection_keys(rows["cell_id"].to_numpy())
    return rows


def embed_cap(rows: pd.DataFrame, caps: dict, quota: str, eligibility=()) -> pd.DataFrame:
    """The cell-set builder's selection (design section 7.2): per (section, quota label, eligibility group) the
    embed_cap cells with the smallest keys, non-null quota label only; returned in row order with a new RangeIndex."""
    keep = np.zeros(len(rows), dtype=bool)
    group = ["section", quota] + list(eligibility)
    for key, part in rows[rows[quota].notna()].groupby(group, sort=False, observed=True):
        section = key[0]
        take = part.sort_values("sel_key", kind="stable").index[:caps[section]]
        keep[take] = True
    return rows[keep].reset_index(drop=True)


def test_nested_selection():
    rows = population()
    contrast = {"unit_key": "donor", "label_key": "niche_type", "batch_key": "panel",
                "batches": ["xenium_prime5k", "xenium_skin256"], "filter": {"role": "primary"}}
    caps = {s: 1000 for s in rows["section"].unique()}
    embedded = embed_cap(rows, caps, "niche_type")
    full_strata, full_scored = mc.balanced_strata(mc.apply_filter(rows, contrast["filter"]), "donor", "niche_type",
                                                  "panel", tuple(contrast["batches"]))
    emb_strata, emb_scored = mc.balanced_strata(mc.apply_filter(embedded, contrast["filter"]), "donor", "niche_type",
                                                "panel", tuple(contrast["batches"]))
    full_ids = rows.loc[full_scored, "cell_id"].tolist()
    emb_ids = embedded.loc[emb_scored, "cell_id"].tolist()
    check(len(embedded) < len(rows) and full_ids == emb_ids
          and full_strata["m"].tolist() == emb_strata["m"].tolist(),
          f"nested selection: the scored cells among the embedded cells (caps 1000, {len(embedded)} of {len(rows)} "
          f"cells) are the scored cells among all cells ({len(full_ids)} cells, m per stratum "
          f"{sorted(set(full_strata['m']))})")
    rng = np.random.default_rng(1)
    X_all = rng.standard_normal((len(rows), 32)).astype(np.float32)
    X_all[rows["panel"].to_numpy() == "xenium_skin256"] += 0.7
    position = pd.Series(np.arange(len(rows)), index=rows["cell_id"])
    X_emb = X_all[position[embedded["cell_id"]].to_numpy()]
    B_all = mc.endpoint_mixing(X_all, full_strata)[0]["B"]
    B_emb = mc.endpoint_mixing(X_emb, emb_strata)[0]["B"]
    check(abs(B_all - B_emb) < 1e-12, f"B on the embedded cells equals B on all cells ({B_emb:.4f})")
    nested, details = mc.nested_in_cap(contrast, embedded, caps, "niche_type", [])
    check(nested and details["cap_bound"] == 1000 and not details["problems"],
          "nested_in_cap: caps >= 1000, quota label, section-level filter -> nested")
    # The same through a rows.parquet file (pyarrow uint64 key, RangeIndex = row numbers), as the metric job reads it
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "rows.parquet"
        embedded.to_parquet(path, index=False)
        back = pd.read_parquet(path)
    _, back_scored = mc.balanced_strata(mc.apply_filter(back, contrast["filter"]), "donor", "niche_type", "panel",
                                        tuple(contrast["batches"]))
    check(back["sel_key"].dtype == np.uint64 and mc.check_selection_keys(back) == min(len(back), mc.KEY_CHECK_ROWS)
          and back.loc[back_scored, "cell_id"].tolist() == full_ids
          and mc.nested_in_cap(contrast, back, caps, "niche_type", [])[0],
          "rows.parquet round trip: uint64 keys checked against selection_keys, the same scored cells, still nested")
    small = dict(caps, **{"1000_batch2": 250})
    embedded_small = embed_cap(rows, small, "niche_type")
    _, small_scored = mc.balanced_strata(mc.apply_filter(embedded_small, contrast["filter"]), "donor", "niche_type",
                                         "panel", tuple(contrast["batches"]))
    nested, details = mc.nested_in_cap(contrast, embedded_small, small, "niche_type", [])
    check(not nested and any("embed_cap 250 < 1000" in p for p in details["problems"])
          and embedded_small.loc[small_scored, "cell_id"].tolist() != full_ids,
          "a section with embed_cap < 1000 breaks the nesting (and does change the selection)")
    nested, details = mc.nested_in_cap(dict(contrast, label_key="cell_type"), embedded, caps, "niche_type", [])
    check(not nested and any("quota label" in p for p in details["problems"]),
          "nested_in_cap: another label than the set's quota label is not nested")
    shuffled = embedded.copy()
    shuffled["mixed"] = np.where(np.arange(len(shuffled)) % 2, "a", "b")
    nested, details = mc.nested_in_cap(dict(contrast, filter={"mixed": "a"}), shuffled, caps, "niche_type", [])
    check(not nested and any("varies within a section" in p for p in details["problems"]),
          "nested_in_cap: a cell-level filter column is not nested")
    nested, _ = mc.nested_in_cap(dict(contrast, filter={"mixed": "a"}), shuffled, caps, "niche_type", ["mixed"])
    check(nested, "nested_in_cap: an eligibility column of the set may filter")
    embedded_big = embed_cap(rows, {s: 1200 for s in caps}, "niche_type")
    nested, details = mc.nested_in_cap(contrast, embedded_big, caps, "niche_type", [])
    check(not nested and any("table changed" in p for p in details["problems"]),
          "nested_in_cap: more embedded cells than a section's embed_cap (the table changed after the build) -> not "
          "nested")
    check(mc.filter_mask(rows, {"panel": ["xenium_prime5k"], "role": "primary"}).sum()
          == (rows["panel"] == "xenium_prime5k").sum()
          and mc.filter_mask(rows, {}).all() and raises(lambda: mc.filter_mask(rows, {"nope": 1}), KeyError),
          "apply_filter: a column equals a value or is in a list; an unknown column is refused")


# ----------------------------------------------------------------------------------------------------------------------
# 3. A synthetic MI_ROOT in the schemas of the design's section 6
# ----------------------------------------------------------------------------------------------------------------------
TERRA_COMMIT = "f025864ed030338767e6261f46f663baf6355010"
GPU_NAME = "NVIDIA L40S"
DIM, RANK = 64, 16
ARMS = {"A0": "no_metatk", "A1": "base", "A2": "metatoken_dropout"}
SEEDS = (1000, 2000, 3000)
REF_LIST = ["1011_batch14", "1011_batch1", "1011_batch15"]
# Planted batch-offset sizes (x the label separation) per (arm, mode kind): A2 PAD mixes much more than A0 NONE
EFFECTS = {("A0", "NONE"): 1.0, ("A1", "PAD"): 0.85, ("A2", "PAD"): 0.55, ("A1", "REF"): 0.75, ("A2", "REF"): 0.7,
           ("A1", "OWN"): 1.0, ("A2", "OWN"): 1.0, ("A1", "SWAP"): 1.1, ("A2", "SWAP"): 1.1, ("A1", "MATCH"): 0.65,
           ("A2", "MATCH"): 0.6}
# cell set -> (unit column of the generator, technical column the offset follows, labels of the quota label)
GENERATOR = {"cervilla": ("tumour", "platform", ("Epithelial", "Tcell")), "h2": ("donor", "panel", ("N1", "N2")),
             "town": ("donor", "panel", ("N1", "N2")), "xhs1022": ("tech_group", "tech_batch", ("N1", "N2"))}
# Offset multiple of each technical batch: one offset between the two batches of every contrast (cosmx vs xmt1, xmt2
# vs x5k, run_A vs run_B, 5K vs 256), half an offset between consecutive serial sections of the reference group
TECH_STEP = {"cosmx": 0.0, "xmt1": 1.0, "xmt2": 0.0, "x5k": 1.0, "xenium_prime5k": 0.0, "xenium_skin256": 1.0,
             "run_A": 0.0, "run_B": 1.0, "1022_batch22": 0.0, "1022_batch25": 0.5, "1022_batch28": 1.0}
SECTIONS = {
    "cervilla": [dict(section=f"{p}_{t.lower()}", k=k, platform=p, tumour=t, panel=panel, role=role, embed_cap=1000,
                      in_contrasts=ic, match_token_section="1000_batch4")
                 for k, (p, t, panel, role, ic) in enumerate(
                     [("cosmx", "Breast", "cosmx_ucc1000", "primary", "cervilla_cosmx_vs_mt"),
                      ("cosmx", "Lung", "cosmx_ucc1000", "primary", "cervilla_cosmx_vs_mt"),
                      ("xmt1", "Breast", "xenium_mt377", "primary", "cervilla_cosmx_vs_mt"),
                      ("xmt1", "Lung", "xenium_mt377", "primary", "cervilla_cosmx_vs_mt"),
                      ("xmt2", "Breast", "xenium_mt377", "secondary", "cervilla_mt_vs_5k"),
                      ("xmt2", "Lung", "xenium_mt377", "secondary", "cervilla_mt_vs_5k"),
                      ("x5k", "Breast", "xenium_prime5k", "secondary", "cervilla_mt_vs_5k"),
                      ("x5k", "Lung", "xenium_prime5k", "secondary", "cervilla_mt_vs_5k")])],
    "h2": [dict(section=s, panel=p, donor=d, timepoint="D0", role="primary", embed_cap=1000,
                in_contrasts="h2_5k_vs_256", match_token_section=m)
           for s, p, d, m in [("1000_batch0", "xenium_prime5k", "BK18", "1011_batch1"),
                              ("1000_batch2", "xenium_prime5k", "BK20", "1011_batch1"),
                              ("1009_batch0", "xenium_skin256", "BK18", "1009_batch12"),
                              ("1009_batch1", "xenium_skin256", "BK18", "1009_batch12"),
                              ("1009_batch3", "xenium_skin256", "BK20", "1009_batch15"),
                              ("1009_batch4", "xenium_skin256", "BK20", "1009_batch15")]],
    "town": [dict(section=s, panel=p, donor=d, state="NL", pair_id=pair, role=role, embed_cap=cap,
                  in_contrasts="town_pairs" if pair else "", swap_token_section=swap, in_published_object=True)
             for s, p, d, pair, role, cap, swap in [
                 ("1000_batch4", "xenium_prime5k", "BK18", "NL_BK18", "pair", 1000, "1009_batch12"),
                 ("1009_batch12", "xenium_skin256", "BK18", "NL_BK18", "pair", 1000, "1000_batch4"),
                 ("1000_batch8", "xenium_prime5k", "BK20", "NL_BK20", "pair", 1000, "1009_batch15"),
                 ("1009_batch15", "xenium_skin256", "BK20", "NL_BK20", "pair", 1000, "1000_batch8"),
                 ("1000_batch10", "xenium_prime5k", "BK21", "", "primary", 250, "1000_batch11"),
                 ("1000_batch11", "xenium_prime5k", "BK27", "", "primary", 250, "1000_batch10")]],
    "xhs1022": [dict(section=s, donor=d, disease="eczema", state="L", tech_group=g, tech_batch=b, role=role,
                     embed_cap=cap, in_contrasts=ic)
                for s, d, g, b, role, cap, ic in [
                    ("1022_batch0", "BK1", "TG1", "run_A", "secondary", 1000, "xhs1022_tg1"),
                    ("1022_batch2", "BK1", "TG1", "run_A", "secondary", 1000, "xhs1022_tg1"),
                    ("1022_batch15", "BK1", "TG1", "run_B", "secondary", 1000, "xhs1022_tg1"),
                    ("1022_batch1", "BK2", "TG2", "run_A", "secondary", 1000, "xhs1022_tg2"),
                    ("1022_batch3", "BK2", "TG2", "run_A", "secondary", 1000, "xhs1022_tg2"),
                    ("1022_batch14", "BK2", "TG2", "run_B", "secondary", 1000, "xhs1022_tg2"),
                    ("1022_batch22", "BK22", "TG3", "1022_batch22", "reference", 250, "xhs1022_tg3"),
                    ("1022_batch25", "BK22", "TG3", "1022_batch25", "reference", 250, "xhs1022_tg3"),
                    ("1022_batch28", "BK22", "TG3", "1022_batch28", "reference", 250, "xhs1022_tg3")]],
}
CONTRASTS = {
    "cervilla_cosmx_vs_mt": {"role": "primary", "claim": "X", "cell_set": "cervilla", "unit_key": "tumour",
                             "label_key": "cell_class", "batch_key": "platform", "batches": ["cosmx", "xmt1"],
                             "filter": {"in_shared_area": True}, "require_all": True},
    "h2_5k_vs_256": {"role": "primary", "claim": "P", "cell_set": "h2", "unit_key": "donor", "label_key": "niche_type",
                     "batch_key": "panel", "batches": ["xenium_prime5k", "xenium_skin256"],
                     "filter": {"role": "primary"}, "require_all": True},
    "cervilla_mt_vs_5k": {"role": "secondary", "claim": "X", "cell_set": "cervilla", "unit_key": "tumour",
                          "label_key": "cell_class", "batch_key": "platform", "batches": ["xmt2", "x5k"], "filter": {},
                          "require_all": True},
    "xhs1022_tg1": {"role": "secondary", "claim": "P", "cell_set": "xhs1022", "unit_key": "tech_group",
                    "label_key": "niche_type", "batch_key": "tech_batch", "batches": ["run_A", "run_B"],
                    "filter": {"tech_group": "TG1"}, "require_all": True, "min_harmony_gap": 0.05},
    "xhs1022_tg2": {"role": "secondary", "claim": "P", "cell_set": "xhs1022", "unit_key": "tech_group",
                    "label_key": "niche_type", "batch_key": "tech_batch", "batches": ["run_A", "run_B"],
                    "filter": {"tech_group": "TG2"}, "require_all": True, "min_harmony_gap": 0.05},
    "xhs1022_tg3": {"role": "reference", "cell_set": "xhs1022", "unit_key": "tech_group", "label_key": "niche_type",
                    "batch_key": "section", "batches": ["1022_batch22", "1022_batch25", "1022_batch28"],
                    "filter": {"tech_group": "TG3"}, "require_all": False},
    "town_pairs": {"role": "mechanism", "cell_set": "town", "unit_key": "pair_id", "label_key": "niche_type",
                   "batch_key": "panel", "batches": ["xenium_prime5k", "xenium_skin256"], "filter": {"role": "pair"},
                   "require_all": True},
}
ROW_COLUMNS = ["source_row", "cell_id", "dataset", "batch_id", "section", "spv_key", "batch_value", "role",
               "niche_type", "cell_type", "cell_class", "niche_class", "donor", "state", "disease", "timepoint",
               "panel", "platform", "tumour", "tech_group", "tech_batch", "pair_id", "swap_token_section",
               "match_token_section", "fov_edge", "in_shared_area", "x_um", "y_um", "sel_key"]
DATASETS = {"1000": "xhs1000-39b_1p", "1009": "xhs1009-17b_1p", "1022": "xhs1022-55b_1p"}


def sha256_of(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=str) + "\n")


def stable_seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")


class World:
    """Registry, section tables, manifest (9 runs + 2 rows that are not runs of the test), run folders, cell sets
    and the embeddings of every (run, cell set, mode) of Phases 1a and 1b, written as embed_metatoken_modes.py and
    metatoken_cellsets.py write them (record.json and split.pkl.json last)."""

    def __init__(self, root: Path, contrasts=None, status="registered", anchor="centring", effects=None,
                 cells=130, ref_list=REF_LIST):
        self.root = Path(root)
        self.repo = self.root / "repo"
        self.testbeds = self.repo / "metatoken_testbeds"
        self.mi_root = self.root / "mi_root"
        self.artifacts = self.root / "artifacts"
        self.contrasts = {c: copy.deepcopy(CONTRASTS[c]) for c in (contrasts or CONTRASTS)}
        self.sets = list(dict.fromkeys(e["cell_set"] for e in self.contrasts.values()))
        self.effects = dict(EFFECTS, **(effects or {}))
        self.cells = cells
        self.ref_list = list(ref_list)
        self.registry = self.make_registry(status, anchor)
        self.write_registry()
        self.write_tables()
        self.runs = self.write_manifest()
        self.rows = {s: self.write_cellset(s) for s in self.sets}
        self.write_embeddings()

    # -- registry, tables, manifest -----------------------------------------------------------------------------
    def make_registry(self, status, anchor) -> dict:
        cell_sets = {
            "xhs1022": {"dataset": "corpus", "sections_table": "xhs1022_sections.tsv", "quota_label": "niche_type",
                        "eligibility": []},
            "h2": {"dataset": "corpus", "sections_table": "h2_sections.tsv", "quota_label": "niche_type",
                   "eligibility": []},
            "town": {"dataset": "corpus", "sections_table": "town_sections.tsv", "quota_label": "niche_type",
                     "eligibility": [], "drop_index_rows": True},
            "cervilla": {"dataset": "cervilla", "sections_table": "cervilla_sections.tsv",
                         "quota_label": "cell_class", "eligibility": ["in_shared_area"], "exclude": {"fov_edge": True}}}
        return {"format": "terra_metatoken_registry_v1", "status": status,
                "claims": {"X": {"status": "active", "primary_contrast": "cervilla_cosmx_vs_mt"},
                           "P": {"status": "active", "primary_contrast": "h2_5k_vs_256"}},
                "runs": {"arms": dict(ARMS), "seeds": list(SEEDS), "base_seeds": list(SEEDS),
                         "read_checkpoint": "terra-latest.pth.tar"},
                "inference": {"terra_commit": TERRA_COMMIT, "batch_size": 128, "emb_layers": [3],
                              "embeddings": ["neighborhood_emb_layer_3", "cell_emb_layer_3"], "training_genes": "auto",
                              "gpu_model": "NVIDIAL40S", "check_rows": 2048},
                "selection": {"key_seed": 0, "key_person": "terra-mtk-cells", "cap_scored": 1000, "cap_other": 250},
                "cell_sets": {s: cell_sets[s] for s in self.sets},
                "modes": {"1a": {"A0": {"all": ["NONE"]}, "A1": {"all": ["PAD"]}, "A2": {"all": ["PAD"]},
                                 "check": {"MONCHECK": "h2"}},
                          "1b": {arm: {"all": ["REF"], "town": ["OWN", "SWAP"], "h2": ["MATCH"],
                                       "cervilla": ["MATCH"]} for arm in ("A1", "A2")}},
                "contrasts": copy.deepcopy(self.contrasts),
                "mechanism": {"cell_set": "town", "contrast": "town_pairs", "label_key": "niche_type",
                              "group_key": "section", "token_group_key": "swap_token_section",
                              "sections_roles": ["pair", "primary", "secondary"]},
                "rules": {"R1-g_sesoi_anchor": "harmony unless amended"},
                "r1": {"ref_list": list(self.ref_list), "sesoi_anchor": anchor},
                "r2": {}}

    @property
    def registry_path(self) -> Path:
        return self.testbeds / "registry.yaml"

    def write_registry(self, path=None):
        self.testbeds.mkdir(parents=True, exist_ok=True)
        Path(path or self.registry_path).write_text(yaml.safe_dump(self.registry, sort_keys=False))

    def set_registry(self, **changes) -> Path:
        """Change the World's registry (keys 'a__b' for nested entries) and rewrite registry.yaml."""
        self.registry = self.changed_registry(**changes)
        self.write_registry()
        return self.registry_path

    def registry_variant(self, name: str, **changes) -> Path:
        """A changed copy of the registry next to it (the World's registry is unchanged)."""
        path = self.testbeds / name
        path.write_text(yaml.safe_dump(self.changed_registry(**changes), sort_keys=False))
        return path

    def changed_registry(self, **changes) -> dict:
        registry = copy.deepcopy(self.registry)
        for key, value in changes.items():
            target = registry
            parts = key.split("__")
            for part in parts[:-1]:
                target = target.setdefault(part, {})
            target[parts[-1]] = value
        return registry

    def write_tables(self):
        for cell_set, sections in SECTIONS.items():
            frame = pd.DataFrame(sections)
            frame.to_csv(self.testbeds / f"{cell_set}_sections.tsv", sep="\t", index=False)

    def write_manifest(self) -> dict:
        rows, runs = [], {}
        index = 0
        for replicate, seed in enumerate(SEEDS, start=1):
            for arm, variant in ARMS.items():
                index += 1
                run_id = f"{variant}_rep{replicate}_{stable_seed(variant, seed) % 16 ** 8:08x}"
                folder = self.artifacts / "runs" / run_id
                folder.mkdir(parents=True, exist_ok=True)
                tokens = [] if arm == "A0" else ["batch"]
                (folder / "params.yaml").write_text(yaml.safe_dump(
                    {"seed": seed, "data": {"special_tokens": tokens,
                                            "special_token_pad_ratio": 0.5 if arm == "A2" else 0.0}}))
                (folder / "terra-latest.pth.tar").write_bytes(f"checkpoint of {run_id}".encode())
                row = {"index": index, "run_id": run_id, "run_name": f"{variant}_rep{replicate}", "variant": variant,
                       "category": "metatoken", "label": variant, "replicate": replicate, "seed": seed,
                       "code_version": "test", "config_file_path": str(folder / "params.yaml"),
                       "run_folder_path": str(folder), "eval_folder_path": str(self.artifacts / "eval" / run_id),
                       "source": "corpus"}
                rows.append(row)
                runs[(arm, seed)] = dict(row, arm=arm, job_index=index)
        for extra in ({"variant": "08_mask", "source": "corpus"}, {"variant": "metatoken_dropout",
                                                                  "source": "minicorpus"}):
            index += 1
            rows.append({"index": index, "run_id": f"{extra['variant']}_x_{index}", "run_name": f"x_{index}",
                         "variant": extra["variant"], "category": "other", "label": "other", "replicate": 1,
                         "seed": 1000, "code_version": "test", "config_file_path": "-", "run_folder_path": "-",
                         "eval_folder_path": "-", "source": extra["source"]})
        self.manifest = self.artifacts / "manifest.tsv"
        pd.DataFrame(rows).to_csv(self.manifest, sep="\t", index=False)
        return runs

    # -- cell sets ------------------------------------------------------------------------------------------------
    def write_cellset(self, cell_set: str) -> pd.DataFrame:
        rng = np.random.default_rng(stable_seed("cells", cell_set))
        unit_col, _, labels = GENERATOR[cell_set]
        parts = []
        source = 0
        for i, sec in enumerate(SECTIONS[cell_set]):
            n = self.cells if cell_set != "xhs1022" else self.cells - 20
            lab = np.repeat(labels, n)
            if cell_set == "cervilla":
                batch_id = f"1022_batch{38 + sec['k']}"
                dataset = "cervilla_xc_3p"
            else:
                batch_id = sec["section"]
                dataset = DATASETS[sec["section"].split("_")[0]]
            m = len(lab)
            frame = pd.DataFrame({
                "source_row": np.arange(source, source + m) * 3 + 7, "cell_id": [f"{batch_id}_{j}" for j in range(m)],
                "dataset": dataset, "batch_id": batch_id, "section": sec["section"], "spv_key": f"spv_{batch_id}",
                "batch_value": np.int32(300 + i), "role": sec["role"]})
            source += m
            if cell_set == "cervilla":
                frame["cell_class"] = lab
                frame["niche_class"] = np.where(rng.random(m) < 0.5, "tumour_core", "stroma")
                frame["niche_type"], frame["cell_type"] = None, None
                frame["platform"], frame["tumour"], frame["panel"] = sec["platform"], sec["tumour"], sec["panel"]
                frame["in_shared_area"] = rng.random(m) < 0.92
            else:
                frame["niche_type"] = lab
                frame["cell_type"] = np.where(rng.random(m) < 0.5, "T1", "T2")
                frame["cell_class"], frame["niche_class"] = None, None
                frame["platform"], frame["tumour"] = "xenium", None
                frame["panel"] = sec.get("panel", "xenium_prime5k")
                frame["in_shared_area"] = False
            for column in ("donor", "state", "disease", "timepoint", "tech_group", "tech_batch", "pair_id",
                           "swap_token_section", "match_token_section"):
                frame[column] = sec.get(column)
            frame["fov_edge"] = False
            frame["x_um"] = rng.uniform(0, 2000, m)
            frame["y_um"] = rng.uniform(0, 2000, m)
            parts.append(frame)
        rows = pd.concat(parts, ignore_index=True)
        rows["sel_key"] = mc.selection_keys(rows["cell_id"].to_numpy())
        rows = rows[ROW_COLUMNS]
        folder = self.mi_root / "cellsets" / cell_set
        folder.mkdir(parents=True, exist_ok=True)
        rows.to_parquet(folder / "rows.parquet", index=False)
        (folder / "split.pkl").write_bytes(b"split of " + cell_set.encode())
        table = self.testbeds / f"{cell_set}_sections.tsv"
        modes = self.modes_json(cell_set, rows)
        write_json(folder / "modes.json", {"format": "terra_metatoken_modes_v1", "modes": modes})
        record = {"format": "terra_metatoken_cellset_v1", "cell_set": cell_set, "created": "2026-12-13T00:00:00",
                  "repro_commit": "test", "registry_sha256": sha256_of(self.registry_path),
                  "sections_table_sha256": sha256_of(table),
                  "dataset": {"kind": "cervilla" if cell_set == "cervilla" else "corpus", "path": "-",
                              "n_rows": int(rows["source_row"].max()) + 1, "record_sha256": "x"},
                  "token_dictionary": {"path": "-", "sha256": "y", "subtract": 2, "n_rows_table": 1450},
                  "selection": {"key_seed": 0, "key_person": "terra-mtk-cells",
                                "quota_label": self.registry["cell_sets"][cell_set]["quota_label"],
                                "eligibility": self.registry["cell_sets"][cell_set]["eligibility"],
                                "caps_by_role": {}},
                  "sections": {s: {"n_selected": int(n)} for s, n in rows.groupby("section").size().items()},
                  "n_rows": int(len(rows)),
                  "batch_counts": {s: int(n) for s, n in rows.groupby("section").size().items()},
                  "cell_ids_sha256": hashlib.sha256("\n".join(rows["cell_id"]).encode()).hexdigest(),
                  "rows_sha256": sha256_of(folder / "rows.parquet"), "split_sha256": sha256_of(folder / "split.pkl")}
        write_json(folder / "split.pkl.json", record)
        return rows

    def modes_json(self, cell_set, rows) -> dict:
        sections = SECTIONS[cell_set]
        value = {s["section"]: 300 + i for i, s in enumerate(sections)}

        def lookup(target_of):
            out = []
            for s in sections:
                batch_id = f"1022_batch{38 + s['k']}" if cell_set == "cervilla" else s["section"]
                target = target_of(s)
                out.append({"section": s["section"], "spv_key": f"spv_{batch_id}", "stored": value[s["section"]],
                            "fed": 900 + stable_seed(target) % 400, "fed_key": f"spv_{target}"})
            return out

        modes = {f"REF-{r}": {"kind": "REF", "lookup": lookup(lambda s, r=r: r)} for r in self.ref_list}
        if cell_set == "town":
            modes["OWN"] = {"kind": "OWN", "lookup": lookup(lambda s: s["section"])}
            modes["SWAP"] = {"kind": "SWAP", "lookup": lookup(lambda s: s["swap_token_section"])}
        if cell_set in ("h2", "cervilla"):
            modes["MATCH"] = {"kind": "MATCH", "lookup": lookup(lambda s: s["match_token_section"])}
        return modes

    # -- embeddings -----------------------------------------------------------------------------------------------
    def set_modes(self, arm, phase, cell_set) -> list[str]:
        spec = self.registry["modes"][phase].get(arm, {})
        names = []
        for kind in list(spec.get("all", [])) + list(spec.get(cell_set, [])):
            names += [f"REF-{r}" for r in self.ref_list] if kind == "REF" else [kind]
        return names

    def embedding(self, arm, seed, cell_set, mode, stem) -> np.ndarray:
        rows = self.rows[cell_set]
        unit_col, tech_col, labels = GENERATOR[cell_set]
        base = np.random.default_rng(stable_seed("latent", cell_set))
        units = sorted(rows[unit_col].astype(str).unique())
        mu = {u: base.standard_normal((len(labels), RANK)) * 3.0 for u in units}
        techs = list(dict.fromkeys(rows[tech_col].astype(str)))
        direction = {(u, t): v / np.linalg.norm(v) for u in units for t in techs
                     for v in [base.standard_normal(RANK)]}
        fixed = base.standard_normal((len(rows), RANK))
        sections = list(dict.fromkeys(rows["section"]))
        codes = {s: 0.4 * base.standard_normal(RANK) for s in sections + self.ref_list + ["1009_batch12",
                                                                                       "1009_batch15", "1011_batch1",
                                                                                       "1000_batch4"]}
        basis = np.linalg.qr(base.standard_normal((DIM, RANK)))[0]
        basis_cell = np.linalg.qr(base.standard_normal((DIM, RANK)))[0]
        kind = "REF" if mode.startswith("REF-") else mode
        rng = np.random.default_rng(stable_seed(arm, seed, cell_set, mode, stem))
        size = self.effects[(arm, kind)] + rng.normal(0, 0.03)
        if kind == "REF":
            size += 0.02 * self.ref_list.index(mode[4:])
        label_index = {lab: j for j, lab in enumerate(labels)}
        u = rows[unit_col].astype(str).to_numpy()
        t = rows[tech_col].astype(str).to_numpy()
        lab = rows[GENERATOR[cell_set][2] and self.registry["cell_sets"][cell_set]["quota_label"]].to_numpy()
        latent = np.stack([mu[uu][label_index[ll]] for uu, ll in zip(u, lab)]) + 0.8 * fixed
        latent += np.stack([TECH_STEP[tt] * size * 3.0 * direction[(uu, tt)] for uu, tt in zip(u, t)])
        if kind in ("OWN", "SWAP", "MATCH", "REF"):
            if kind == "REF":
                targets = [mode[4:]] * len(rows)
            elif kind == "OWN":
                targets = rows["section"].tolist()
            elif kind == "SWAP":
                targets = rows["swap_token_section"].tolist()
            else:
                targets = rows["match_token_section"].tolist()
            latent += np.stack([codes[x] for x in targets])
        latent += 0.3 * rng.standard_normal(latent.shape)
        X = latent @ (basis if stem == "neighborhood" else basis_cell).T + 0.05 * rng.standard_normal((len(rows), DIM))
        return X.astype(np.float16)

    def write_embeddings(self):
        for (arm, seed), run in self.runs.items():
            phases = ("1a",) if arm == "A0" else ("1a", "1b")
            for phase in phases:
                job_id = str(7000 + 2 * run["job_index"] + (phase == "1b"))
                check_name = "MONCHECK" if phase == "1a" else "IDCHECK"
                write_json(self.mi_root / "embeddings" / run["run_id"] / f"job_{job_id}.json",
                           {"phase": phase, "host": "test", check_name: {"rows": 2048, "plain_repeat_max_abs": 0.0,
                                                                         "hooked_vs_plain_max_abs": 0.0,
                                                                         "bitwise": True, "pass": True}})
                for cell_set in self.sets:
                    for mode in self.set_modes(arm, phase, cell_set):
                        self.write_mode(run, arm, seed, cell_set, mode, job_id)

    def write_mode(self, run, arm, seed, cell_set, mode, job_id):
        folder = self.mi_root / "embeddings" / run["run_id"] / cell_set / mode
        folder.mkdir(parents=True, exist_ok=True)
        cellsets = self.mi_root / "cellsets" / cell_set
        outputs = {}
        for stem, key in (("neighborhood", "neighborhood_emb_layer_3"), ("cell", "cell_emb_layer_3")):
            X = self.embedding(arm, seed, cell_set, mode, stem)
            path = folder / f"{key}.f16.npy"
            np.save(path, X)
            outputs[path.name] = {"shape": list(X.shape), "dtype": "float16", "sha256": sha256_of(path),
                                  "max_abs_fp32": float(np.abs(X).max()), "max_abs_fp16_error": 0.0}
        shutil.copyfile(cellsets / "rows.parquet", folder / "obs.parquet")
        outputs["obs.parquet"] = {"n_rows": len(self.rows[cell_set]), "sha256": sha256_of(folder / "obs.parquet")}
        cs_record = json.loads((cellsets / "split.pkl.json").read_text())
        modes = json.loads((cellsets / "modes.json").read_text())["modes"]
        kind = "REF" if mode.startswith("REF-") else mode
        checkpoint = Path(run["run_folder_path"]) / "terra-latest.pth.tar"
        record = {"format": "terra_metatoken_embedding_v1", "created": "2026-12-13T00:00:00", "host": "test-gpu",
                  "lsf_job_id": job_id, "code": {"repro_commit": "embed-test"},
                  "terra": {"path": "-", "commit": TERRA_COMMIT, "torch": "-", "cuda": "-", "gpu_name": GPU_NAME,
                            "gpu_name_normalized": "nvidial40s", "expected_gpu": "NVIDIAL40S"},
                  "run": {"run_id": run["run_id"], "manifest_index": run["index"], "variant": run["variant"],
                          "arm": arm, "replicate": run["replicate"], "seed": seed, "loaded_epoch": 299,
                          "run_folder": run["run_folder_path"], "read_checkpoint": checkpoint.name,
                          "checkpoint": {"identity": eval_utils.checkpoint_identity(checkpoint),
                                         "sha256": sha256_of(checkpoint)}},
                  "cell_set": {"name": cell_set, "split_sha256": cs_record["split_sha256"],
                               "rows_sha256": cs_record["rows_sha256"], "n_cells": len(self.rows[cell_set])},
                  "mode": {"name": mode, "kind": kind, "keep_special_tokens": kind not in ("NONE", "PAD"),
                           "lookup": [dict(e, stored_trained=False, fed_trained=True, n_cells=1)
                                      for e in modes.get(mode, {}).get("lookup", [])]},
                  "hook": {"loads": 1, "calls": 1, "cells": len(self.rows[cell_set]), "expected_output_ok": True},
                  "inference": {"batch_size": 128, "emb_layers": [3],
                                "training_genes": {"choice": "auto", "applied": False, "suffix": "",
                                                   "reason": "the model folder has no training_genes.json",
                                                   "list_path": "", "list_sha256": "", "list_source": "",
                                                   "n_training_genes": 0}},
                  "outputs": outputs}
        write_json(folder / "record.json", record)

    # -- helpers for the tests ------------------------------------------------------------------------------------
    def run(self, arm, seed) -> dict:
        return self.runs[(arm, seed)]

    def metric_argv(self, run, stage, *extra, registry=None) -> list[str]:
        return ["--registry", str(registry or self.registry_path), "--mi_root", str(self.mi_root),
                "--manifest_file_path", str(self.manifest), "--run_id", run["run_id"], "--stage", stage, *extra]

    def summary_argv(self, stage, registry=None, *extra) -> list[str]:
        return ["--registry", str(registry or self.registry_path), "--mi_root", str(self.mi_root),
                "--manifest_file_path", str(self.manifest), "--stage", stage, *extra]


def in_process(main, argv) -> tuple[int, str, str]:
    """Run a script's main(argv) in this process (numba / jax compile once) and capture its output."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


# A harmonypy stand-in for the tests (harmonypy is not installed here): a Harmony-like partial correction that moves
# each batch 90 % of the way to the global mean, so its space differs from the per-(unit x batch) centring anchor
HARMONY_STUB = '''"""harmonypy stand-in of test_metatoken_metrics.py (written to its scratch folder, not installed)."""
import numpy as np

__version__ = "0.0.0+test-stub"


class _Out:
    def __init__(self, Z):
        self.Z_corr = Z


def run_harmony(data_mat, meta_data, vars_use, random_state=0, **kwargs):
    Z = np.asarray(data_mat, float).copy()
    batch = meta_data[vars_use[0]].astype(str).to_numpy()
    mean = Z.mean(0)
    for b in np.unique(batch):
        Z[batch == b] -= 0.9 * (Z[batch == b].mean(0) - mean)
    return _Out(Z.T)
'''


@contextlib.contextmanager
def harmonypy_stub(folder: Path):
    """harmonypy is the stub (HARMONY_STUB) inside the block; an installed harmonypy is shadowed and restored."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "harmonypy.py").write_text(HARMONY_STUB)
    saved = sys.modules.pop("harmonypy", None)
    sys.path.insert(0, str(folder))
    importlib.invalidate_caches()
    try:
        yield
    finally:
        sys.path.remove(str(folder))
        sys.modules.pop("harmonypy", None)
        if saved is not None:
            sys.modules["harmonypy"] = saved
        importlib.invalidate_caches()


def registered_offset_control(w: World, run: dict, cid: str, registry_path: Path) -> dict:
    """B and F of the registered offset control recomputed from the stored A0 embedding (neighbourhood, PCA-50 of the
    scored cells), as the a0 metric job's controls.json should hold them: the offset whose norm is measured on A0
    (directions of seed 0) added to the registry's anchor space, Harmony of A0 or its centring."""
    import metatoken_integration_metrics as mim

    registry = mim.load_registry(registry_path)
    entry = registry["contrasts"][cid]
    cell_set = entry["cell_set"]
    record = mim.cellset_record(w.mi_root, cell_set)
    rows = mim.load_rows(w.mi_root, cell_set, record)
    info = mim.prepare_contrasts(registry, registry_path, cell_set, [cid], rows, record)[cid]
    folder = mim.embedding_dir(w.mi_root, run["run_id"], cell_set, "NONE")
    X, _ = mim.load_embedding(folder, mim.EMBEDDINGS["neighborhood"], json.loads((folder / "record.json").read_text()),
                              len(rows))
    strata, scored = info["strata"], info["scored"]
    batch = rows[entry["batch_key"]].to_numpy(dtype=object)
    Z, _ = mc.pca_space(X, scored)
    norm = mc.offset_control(Z, strata, batch, seed=0)[1]
    if mim.anchor_of(registry) == "harmony":
        anchor = mc.harmony_space(Z, scored, batch, random_state=0)[0]
    else:
        anchor = mc.center_space(Z, scored, rows[entry["unit_key"]].to_numpy(dtype=object), batch)
    res = mc.score_embedding(mc.offset_control(anchor, strata, batch, seed=0, norm=norm)[0], strata,
                             tuple(entry["batches"]), secondary=False)[0]
    return {"B": float(res["B"]), "F": float(res["F"]), "norm": norm}


VALUE_PATTERN = re.compile(r"\b(?:B|F|CBNR|NMI)\s+-?\d\.\d{3}")


def logged_values(text: str, metric_files: list) -> list[str]:
    """Endpoint values of the given metric files that appear in a log (3 or 4 decimals), and value-like patterns."""
    found = VALUE_PATTERN.findall(text)
    for path in metric_files:
        data = json.loads(Path(path).read_text())
        for key in ("B", "F", "CBNR", "iLISI_median_rel"):
            value = (data.get("endpoints") or {}).get(key)
            if isinstance(value, float) and np.isfinite(value) and value not in (0.0, 1.0):
                for text_value in (f"{value:.3f}", f"{value:.4f}", repr(value)):
                    if text_value in text:
                        found.append(f"{key} {text_value} of {Path(path).name}")
    return found


def test_end_to_end(root: Path):
    import metatoken_integration_metrics as mim
    import plot_metatoken_integration as pmi
    import summarize_metatoken_integration as smi

    t0 = time.time()
    w = World(root / "e2e")
    # Strata report: the CLI, rows and registry only (run before any embedding)
    proc = subprocess.run([sys.executable, str(HERE / "metatoken_integration_metrics.py"), "--registry",
                           str(w.registry_path), "--mi_root", str(w.mi_root), "--strata_report"],
                          capture_output=True, text=True)
    check(proc.returncode == 0 and proc.stdout.count("-> testable") == 2 and "unit NL_BK20: 2 strata" in proc.stdout
          and "nested_in_cap False (cap_bound 250)" in proc.stdout,
          "--strata_report (CLI): qualifying strata per contrast and unit, both primaries testable, the 250-cap "
          "reference group not nested")
    # Refusals before scoring
    draft = w.registry_variant("registry_draft.yaml", status="draft")
    code, out, err = in_process(mim.main, w.metric_argv(w.run("A0", 1000), "a0", registry=draft))
    check(code == 2 and "status 'draft'" in err, "the metric job refuses a draft registry")
    code, out, err = in_process(mim.main, w.metric_argv(w.run("A2", 1000), "a0"))
    check(code == 2 and "stage a0 is for the arms" in err, "stage a0 refuses a token run")
    code, out, err = in_process(mim.main, w.metric_argv(w.run("A0", 1000), "1a"))
    check(code == 2 and "stage 1a is for the arms" in err, "stage 1a refuses an A0 run")
    harmony = w.registry_variant("registry_harmony.yaml", r1={"ref_list": REF_LIST, "sesoi_anchor": "harmony"})
    if not mim.harmonypy_available():
        code, out, err = in_process(mim.main, w.metric_argv(w.run("A0", 1000), "a0", registry=harmony))
        check(code == 2 and "harmonypy is not installed" in err and "never a silent fallback" in err,
              "stage a0 refuses when the registered anchor is harmony and harmonypy is missing (non-test run)")
        code, out, err = in_process(mim.main, w.metric_argv(w.run("A0", 1000), "a0", "--test_without_harmonypy",
                                                            registry=harmony))
        controls = json.loads((w.mi_root / "metrics" / w.run("A0", 1000)["run_id"] / "h2_5k_vs_256" /
                               "controls.json").read_text())
        check(code == 0 and "TEST MODE" in out and controls["harmony"] is None
              and "Harmony control skipped" in controls["harmony_skipped"],
              "--test_without_harmonypy: Harmony skipped with a clear message (harmony null in controls.json)")
    else:
        print("NOTE harmonypy is installed here: the refusal without it is not exercised")
    # The Harmony branch of the registered offset control (a harmonypy stand-in): the A0 offset is added to the Harmony
    # space, not to A0 or to the centred space (centring stands in below; the summary refuses an offset_anchor made for
    # another anchor)
    with harmonypy_stub(root / "harmonypy_stub"):
        code, out, err = in_process(mim.main, w.metric_argv(w.run("A0", 1000), "a0", "--contrasts", "h2_5k_vs_256",
                                                            registry=harmony))
        stub_controls = json.loads((w.mi_root / "metrics" / w.run("A0", 1000)["run_id"] / "h2_5k_vs_256" /
                                    "controls.json").read_text()) if code == 0 else {}
        expected = registered_offset_control(w, w.run("A0", 1000), "h2_5k_vs_256", harmony) if code == 0 else {}
    on_harmony = stub_controls.get("offset_anchor") or {}
    check(code == 0 and (stub_controls.get("harmony") or {}).get("version") == "0.0.0+test-stub"
          and on_harmony.get("anchor") == "harmony" and on_harmony.get("norm") == stub_controls["offset"]["norm"]
          and (on_harmony.get("B"), on_harmony.get("F")) == (expected.get("B"), expected.get("F"))
          and on_harmony["B"] < stub_controls["harmony"]["B"] - 0.1 and on_harmony["B"] != stub_controls["offset"]["B"],
          f"Harmony anchor (harmonypy stand-in): controls.json offset_anchor is the A0 offset (A0 norm) added to the "
          f"Harmony space, as recomputed from the A0 embedding (B {on_harmony.get('B', float('nan')):.3f}, Harmony "
          f"{(stub_controls.get('harmony') or {}).get('B', float('nan')):.3f}, the offset on A0 "
          f"{(stub_controls.get('offset') or {}).get('B', float('nan')):.3f})")
    # Stage a0 for the 3 A0 runs (registered anchor: centring)
    logs = {}
    for seed in SEEDS:
        code, out, err = in_process(mim.main, w.metric_argv(w.run("A0", seed), "a0"))
        logs[("A0", seed)] = out + err
        check(code == 0, f"stage a0 of {w.run('A0', seed)['run_id']} completes")
    run_root = w.mi_root / "metrics" / w.run("A0", 1000)["run_id"]
    marker = json.loads((run_root / "complete_a0.json").read_text())
    metric = json.loads((run_root / "h2_5k_vs_256" / "NONE" / "neighborhood.pca50.json").read_text())
    keys = {"run_id", "variant", "arm", "seed", "contrast", "contrast_definition_sha256", "cell_set", "mode",
            "embedding", "space", "pca_explained_variance", "endpoints", "per_unit", "n_strata", "n_cells", "units",
            "nested_in_cap", "cap_bound", "scored_cells_sha256", "strata_sha256", "embedding_statistics", "inputs",
            "versions", "code", "seconds"}
    check(keys <= set(metric) and metric["format"] == "terra_metatoken_metrics_v1"
          and set(metric["endpoints"]) >= {"B", "CBNR", "iLISI_median_rel", "F", "lisi_invalid", "NMI_within",
                                           "purity_within", "kBET", "graph_connectivity", "probe_balanced_accuracy"}
          and set(metric["per_unit"]) >= {"B", "CBNR", "F"} and metric["nested_in_cap"] and metric["cap_bound"] == 1000
          and metric["units"] == ["BK18", "BK20"]
          and set(metric["inputs"]) == {"embedding_record_sha256", "embedding_file_sha256", "rows_sha256"},
          "metric JSON (neighborhood x pca50): the keys of the design's schema 6.6, all endpoints, nesting recorded")
    raw = json.loads((run_root / "h2_5k_vs_256" / "NONE" / "neighborhood.raw.json").read_text())
    cell = json.loads((run_root / "h2_5k_vs_256" / "NONE" / "cell.pca50.json").read_text())
    check(set(raw["endpoints"]) == {"B", "CBNR", "iLISI_median_rel", "F", "lisi_invalid"}
          and raw["pca_explained_variance"] is None and cell["embedding"] == "cell_emb_layer_3"
          and 0 < cell["pca_explained_variance"] <= 1,
          "neighborhood x raw and cell x pca50: B and F (and twins) only; PCA variance recorded for pca50")
    shas = {json.loads((w.mi_root / "metrics" / w.run("A0", s)["run_id"] / "h2_5k_vs_256" / "NONE" /
                        f"{stem}.json").read_text())["strata_sha256"]
            for s in SEEDS for stem in ("neighborhood.pca50", "neighborhood.raw", "cell.pca50")}
    strata_tsv = pd.read_csv(run_root / "h2_5k_vs_256" / "NONE" / "neighborhood.pca50.strata.tsv", sep="\t")
    check(len(shas) == 1 and list(strata_tsv.columns[:4]) == ["unit", "label", "m", "batches"]
          and {"B", "CBNR", "n"} <= set(strata_tsv.columns) and len(strata_tsv) == metric["n_strata"],
          "one strata_sha256 for every run and space; the strata TSV holds the definition and per-stratum values")
    xk = json.loads((run_root / "xhs1022_tg1" / "NONE" / "neighborhood.pca50.json").read_text())
    check(xk["descriptive"]["kmeans_global"]["k"] == 2 and xk["descriptive"]["kmeans_global"]["n_cells"] == 1980
          and "asw_label" in xk["descriptive"],
          "xhs1022: descriptive k-means of the whole set (NMI / ARI, k = labels) and the label-conditioned ASW")
    controls = json.loads((run_root / "cervilla_cosmx_vs_mt" / "controls.json").read_text())
    check({"harmony", "centring", "offset", "offset_anchor", "noise", "pseudo_batch", "nmi_random", "A0"}
          <= set(controls)
          and controls["offset"]["B"] < controls["A0"]["B"] < controls["centring"]["B"]
          and controls["offset_anchor"]["anchor"] == "centring"
          and controls["offset_anchor"]["norm"] == controls["offset"]["norm"] > 0
          and controls["offset_anchor"]["B"] < controls["centring"]["B"] - 0.1
          and abs(controls["noise"]["nmi_drop"] - 0.05) < 0.02
          and controls["nmi_random"] < controls["A0"]["NMI_within"],
          "controls.json (schema 6.7): offset lowers B, centring raises it, the A0 offset on the registered anchor "
          "(centring) lowers the anchor's B, noise calibrated to an NMI drop of ~0.05, nmi_random below A0")
    # The space the registered offset control is added to: the centred space, not A0 (an offset_anchor computed on A0
    # would equal the offset on A0 and, judged against the anchor, pass without any offset)
    every = [json.loads((w.mi_root / "metrics" / w.run("A0", s)["run_id"] / cid / "controls.json").read_text())
             for s in SEEDS for cid in w.contrasts]
    gap = min(c["offset_anchor"]["B"] - c["offset"]["B"] for c in every)
    on_centring = json.loads((run_root / "h2_5k_vs_256" / "controls.json").read_text())["offset_anchor"]
    expected = registered_offset_control(w, w.run("A0", 1000), "h2_5k_vs_256", w.registry_path)
    check(all(c["offset_anchor"]["anchor"] == "centring" for c in every) and gap > 0.03
          and (on_centring["B"], on_centring["F"]) == (expected["B"], expected["F"])
          and on_centring["B"] != on_harmony.get("B"),
          f"the registered offset control on the centred space (every contrast and seed: B at least {gap:.3f} above "
          "the same offset on A0; h2 seed 1000 equal to the recomputation from the A0 embedding, and not the Harmony "
          "space's value)")
    check(set(marker["contrasts"]) == set(w.contrasts) and marker["stage"] == "a0" and marker["files"]
          and all(k.endswith("/NONE") for k in marker["inputs"]),
          "complete_a0.json: contrasts, inputs (embedding records) and files")
    check(VALUE_PATTERN.search(logs[("A0", 1000)]) is not None, "the A0 job prints its endpoint values")
    code, out, err = in_process(mim.main, w.metric_argv(w.run("A0", 2000), "a0"))
    check(code == 0 and "kept" in out and out.count("wrote ") == 1, "a rerun keeps the outputs whose inputs are "
                                                                   "unchanged (only the marker is rewritten)")
    # Refusals on changed inputs
    rows_path = w.mi_root / "cellsets" / "h2" / "rows.parquet"
    original = rows_path.read_bytes()
    changed = pd.read_parquet(rows_path)
    changed.loc[0, "donor"] = "BK99"
    changed.to_parquet(rows_path, index=False)
    code, out, err = in_process(mim.main, w.metric_argv(w.run("A0", 1000), "a0"))
    check(code == 2 and "the rows changed after the record was written" in err,
          "a rows.parquet whose sha256 is not the cell set's record is refused")
    rows_path.write_bytes(original)
    npy = w.mi_root / "embeddings" / w.run("A0", 1000)["run_id"] / "h2" / "NONE" / "neighborhood_emb_layer_3.f16.npy"
    keep = npy.read_bytes()
    npy.write_bytes(keep[:-2] + bytes([keep[-2] ^ 1, keep[-1]]))
    code, out, err = in_process(mim.main, w.metric_argv(w.run("A0", 1000), "a0", "--overwrite"))
    check(code == 2 and "its record" in err, "an embedding file whose sha256 is not its record's is refused")
    npy.write_bytes(keep)
    marker_a0 = w.mi_root / "metrics" / w.run("A0", 1000)["run_id"] / "complete_a0.json"
    gone = not marker_a0.exists()
    code, out, err = in_process(mim.main, w.metric_argv(w.run("A0", 1000), "a0"))
    files = json.loads(marker_a0.read_text())["files"] if marker_a0.is_file() else {}
    check(gone and code == 0 and out.count("wrote ") == 1 and "kept" in out
          and {"h2_5k_vs_256/NONE/neighborhood.pca50.json", "h2_5k_vs_256/NONE/neighborhood.pca50.strata.tsv",
               "h2_5k_vs_256/controls.json"} <= set(files),
          "a refused job leaves its stage without a marker; with the inputs restored a rerun keeps the outputs and "
          "marks the stage complete again (the kept files listed in the marker)")
    # Token runs, stages 1a and 1b (blinded logs)
    for stage in ("1a", "1b"):
        for arm in ("A1", "A2"):
            for seed in SEEDS:
                run = w.run(arm, seed)
                code, out, err = in_process(mim.main, w.metric_argv(run, stage))
                files = [w.mi_root / "metrics" / run["run_id"] / rel for rel in
                         json.loads((w.mi_root / "metrics" / run["run_id"] / f"complete_{stage}.json").read_text())[
                             "files"] if rel.endswith(".json")] if code == 0 else []
                leaked = logged_values(out + err, files)
                check(code == 0 and files and not leaked,
                      f"stage {stage} of {run['run_id']}: complete, no endpoint value in the log"
                      + (f" (leaked: {leaked[:3]})" if leaked else ""))
    mech = json.loads((w.mi_root / "metrics" / w.run("A2", 1000)["run_id"] / "mechanism.json").read_text())
    check(set(mech["B_town_pairs"]) == {"PAD", "OWN", "SWAP", "REF_mean"} | {f"REF-{r}" for r in REF_LIST}
          and set(mech["leverage"]) >= {"OWN_vs_REF", "SWAP_vs_OWN", "PAD_vs_REF_mean"} and mech["n_cells"] == 1560
          and np.isfinite(mech["following"]) and mech["ref_spread"] >= 0,
          f"mechanism.json (schema 6.8): B of town_pairs per mode, REF spread, leverage, following "
          f"{mech['following']:.2f}")
    registry = mim.load_registry(w.registry_path)
    runs = mim.metatoken_runs(registry, mim.read_manifests([w.manifest]))
    states = {(r["run_id"], stage): mim.stage_status(registry, w.mi_root, r, stage)[0] for r in runs
              for stage in mim.STAGES if r["arm"] in mim.STAGE_ARMS[stage]}
    check(len(runs) == 9 and len(states) == 15 and set(states.values()) == {"complete"},
          "stage_status: the 9 runs of the manifest (other rows ignored) are complete in all their stages")
    # Summary: calibrate
    code, out, err = in_process(smi.main, w.summary_argv("calibrate", harmony))
    check(code == 2 and "no harmony control" in err, "calibrate refuses a harmony anchor without the Harmony control")
    run_a0 = w.mi_root / "metrics" / w.run("A0", 1000)["run_id"] / "h2_5k_vs_256" / "NONE" / "neighborhood.pca50.json"
    saved = run_a0.read_bytes()
    planted = json.loads(saved)
    planted["arm"] = "A2"
    run_a0.write_text(json.dumps(planted))
    code, out, err = in_process(smi.main, w.summary_argv("calibrate"))
    check(code == 2 and "holds arm 'A2'" in err, "calibrate refuses a token-arm metric file among its inputs")
    run_a0.write_bytes(saved)
    store = smi.Store(registry, w.mi_root, runs, allowed_arms=("A0",))
    check(raises(lambda: store.metric("A2", 1000, "h2_5k_vs_256", "PAD", "neighborhood", "pca50"), mim.Refusal,
                 "files only"), "calibrate's reader refuses to open any A1 / A2 metric file")
    code, out, err = in_process(smi.main, w.summary_argv("calibrate"))
    cal_path = w.mi_root / "summary" / "calibration.json"
    sha1 = mim.sha256_file(cal_path) if cal_path.is_file() else None
    cal = json.loads(cal_path.read_text()) if cal_path.is_file() else {}
    cal_tsv = pd.read_csv(w.mi_root / "summary" / "calibration.tsv", sep="\t") if cal_path.is_file() else None
    check(code == 0 and "r2:" in out and f"calibration_sha256: {sha1}" in out
          and set(cal["contrasts"]) == set(w.contrasts) and cal["anchor"] == "centring"
          and all(cal["contrasts"][c]["offset"]["ok"] for c in cal["contrasts"])
          and cal["contrasts"]["xhs1022_tg1"]["included"] is True and list(cal_tsv.columns) == smi.CALIBRATION_COLUMNS,
          "calibrate: calibration.json / .tsv for every contrast (G, dB, testability, controls through the registered "
          "rule: offset passes), xhs1022 inclusion, the R2 block printed")
    in_process(smi.main, w.summary_argv("calibrate"))
    check(mim.sha256_file(cal_path) == sha1, "calibration.json is deterministic (a rerun gives the same sha256)")
    # Summary: verdict refusals, then the verdict
    code, out, err = in_process(smi.main, w.summary_argv("verdict"))
    check(code == 2 and "needs status calibrated" in err, "verdict refuses before the registry is calibrated (R2)")
    w.set_registry(status="calibrated", r2={"calibration_sha256": "0" * 64})
    code, out, err = in_process(smi.main, w.summary_argv("verdict"))
    check(code == 2 and "is not the sha256" in err, "verdict refuses a calibration sha256 mismatch")
    w.set_registry(r2={"calibration_sha256": sha1})
    if cal["gates"]["family"]["extend_to_5_seeds"]:
        code, out, err = in_process(smi.main, w.summary_argv("verdict"))
        check(code == 2 and "gate_override" in err, "verdict refuses a fired family gate without an override")
        w.set_registry(r2={"calibration_sha256": sha1, "gate_override": "test: synthetic data"})
    code, out, err = in_process(smi.main, w.summary_argv("verdict"))
    summary = w.mi_root / "summary"
    claims = json.loads((summary / "claims.json").read_text()) if code == 0 else {}
    verdicts = pd.read_csv(summary / "verdicts.tsv", sep="\t", dtype=str, keep_default_na=False) if code == 0 else None
    check(code == 0 and list(verdicts.columns) == smi.VERDICT_COLUMNS and claims["X"]["class"] == "YES"
          and claims["P"]["class"] == "YES" and "increased within-label mixing across platforms" in out,
          f"verdict on the metric job's outputs: planted A2 PAD mixing reads YES for X "
          f"({claims.get('X', {}).get('verdict')}) and P ({claims.get('P', {}).get('verdict')}); the registered answer "
          "text is printed")
    comparisons = set(zip(verdicts["contrast"], verdicts["comparison"]))
    check({("cervilla_cosmx_vs_mt", c) for c in ("C2", "C1", "C3", "PADcost", "A2REF", "MATCH_REF")} <= comparisons
          and ("xhs1022_combined", "C2_combined") in comparisons and ("town_pairs", "C2") in comparisons
          and ((verdicts["contrast"] == "h2_5k_vs_256") & (verdicts["comparison"] == "C2")).sum() == 3,
          "verdicts.tsv: C2 / C1 / C3 / PADcost / A2REF / MATCH_REF, the combined xhs1022 contrast, and C2 in three "
          "embedding x space combinations on the primaries")
    primary = verdicts[(verdicts["contrast"] == "h2_5k_vs_256") & (verdicts["comparison"] == "C2")
                       & (verdicts["space"] == "pca50") & (verdicts["embedding"] == "neighborhood_emb_layer_3")].iloc[0]
    check(primary["interval"] == "pooled" and primary["seeds"] == "1000,2000,3000"
          and len(primary["per_seed_dB"].split(",")) == 3 and primary["paired_verdict"] != "",
          "the primary row: pooled interval, the registered seeds, per-seed differences and the paired verdict")
    on_primary = verdicts[(verdicts["contrast"] == "h2_5k_vs_256") & (verdicts["comparison"].isin(["C2", "C1"]))]
    check(len(on_primary) == 4 and set(on_primary["dF"]) == {primary["dF"]}
          and set(on_primary.loc[on_primary["comparison"] == "C1", "interval"]) == {"paired"},
          "secondary comparisons on a primary contrast (C1, C2 in the other embedding x space) use the primary dF")
    check(set(claims["mechanism"]) == {"A1", "A2"} and all(m["call"] in ("CONDITIONING", "IDENTITY_CODE",
                                                                         "IDENTITY_CODE_WEAK", "INERT", "UNCLASSIFIED")
                                                           for m in claims["mechanism"].values())
          and (summary / "mechanism.tsv").is_file() and (summary / "summary_record.json").is_file(),
          "mechanism calls per token arm, mechanism.tsv and summary_record.json written")
    code = pmi.main(["--mi_root", str(w.mi_root)])
    png = summary / "figures" / "metatoken_integration.png"
    check(code == 0 and png.is_file() and png.stat().st_size > 20_000
          and (summary / "figures" / "metatoken_integration.pdf").is_file(),
          f"the figure renders (pdf and png, {png.stat().st_size // 1000 if png.is_file() else 0} kB)")
    code, out, err = in_process(smi.main, w.summary_argv("verdict", None, "--claims", "P"))
    only_p = json.loads((summary / "claims.json").read_text()) if code == 0 else {}
    rows_p = pd.read_csv(summary / "verdicts.tsv", sep="\t", dtype=str, keep_default_na=False) if code == 0 else None
    x_primary = rows_p[(rows_p["contrast"] == "cervilla_cosmx_vs_mt") & (rows_p["comparison"] == "C2")
                       & (rows_p["space"] == "pca50")
                       & (rows_p["embedding"] == "neighborhood_emb_layer_3")] if code == 0 else None
    check(code == 0 and "P" in only_p and "X" not in only_p and only_p["P"]["verdict"] == claims["P"]["verdict"]
          and "claim X: not evaluated (--claims P)" in only_p["not_scored"]
          and list(x_primary["interval"]) == ["pooled"],
          "verdict --claims P answers P alone (X listed as not evaluated; X's primary row keeps the pooled interval)")
    code, out, err = in_process(smi.main, w.summary_argv("verdict"))
    readings = json.loads((summary / "verdict_lock.json").read_text())["readings"]
    check(code == 0 and {"X", "P"} <= set(json.loads((summary / "claims.json").read_text()))
          and len(readings) == 1 and readings[0]["calibration_sha256"] == sha1
          and set(readings[0]["claims"]) == {"X", "P"},
          "verdict without --claims answers both claims again (the read lock keeps the one reading of the first "
          "verdict: same calibration)")
    print(f"     (end to end: {time.time() - t0:.0f} s)")
    return w


# ----------------------------------------------------------------------------------------------------------------------
# 4. The summary on planted metric files (exact verdicts)
# ----------------------------------------------------------------------------------------------------------------------
B0, F0 = np.array([0.50, 0.51, 0.49]), np.array([0.80, 0.81, 0.79])
JITTER = np.array([0.002, -0.003, 0.001])


def plant(w: World, cid: str, sides: dict, controls: dict, units=("u1", "u2")):
    """Metric JSONs (3 embedding x space files, same values) of the given (arm, mode) sides and the A0 controls."""
    import metatoken_integration_metrics as mim

    entry = w.registry["contrasts"][cid]
    definition = mim.definition_sha256(entry)
    anchor = mim.anchor_of(w.registry)
    hashes = {"scored_cells_sha256": hashlib.sha256(cid.encode()).hexdigest(),
              "strata_sha256": hashlib.sha256(cid[::-1].encode()).hexdigest()}
    for (arm, mode), (B, F) in sides.items():
        for i, seed in enumerate(SEEDS):
            run = w.run(arm, seed)
            record = w.mi_root / "embeddings" / run["run_id"] / entry["cell_set"] / mode / "record.json"
            for stem, space in (("neighborhood", "pca50"), ("neighborhood", "raw"), ("cell", "pca50")):
                endpoints = {"B": float(B[i]), "F": float(F[i]), "CBNR": float(B[i]), "iLISI_median_rel": float(B[i]),
                             "lisi_invalid": 0}
                if (stem, space) == ("neighborhood", "pca50"):
                    endpoints["NMI_within"] = 0.6
                write_json(w.mi_root / "metrics" / run["run_id"] / cid / mode / f"{stem}.{space}.json",
                           {"format": "terra_metatoken_metrics_v1", "run_id": run["run_id"], "variant": run["variant"],
                            "arm": arm, "seed": seed, "contrast": cid, "contrast_definition_sha256": definition,
                            "cell_set": entry["cell_set"], "mode": mode,
                            "embedding": f"{stem}_emb_layer_3", "space": space, "endpoints": endpoints,
                            "units": list(units), **hashes,
                            "inputs": {"embedding_record_sha256": sha256_of(record)}})
    for i, seed in enumerate(SEEDS):
        run = w.run("A0", seed)
        record = w.mi_root / "embeddings" / run["run_id"] / entry["cell_set"] / "NONE" / "record.json"
        a0 = {"B": float(sides[("A0", "NONE")][0][i]), "F": float(sides[("A0", "NONE")][1][i]), "NMI_within": 0.6}
        out = {"format": "terra_metatoken_controls_v1", "run_id": run["run_id"], "variant": run["variant"], "arm": "A0",
               "seed": seed, "contrast": cid, "contrast_definition_sha256": definition, **hashes, "A0": a0,
               "nmi_random": 0.05, "pseudo_batch": {"B_pseudo": 1.0, "B_pseudo_per_batch": {}},
               "inputs": {"embedding_record_sha256": sha256_of(record)}}
        for kind, (dB, dF) in controls.items():
            out[kind] = {"B": a0["B"] + dB[i] if np.ndim(dB) else a0["B"] + dB,
                         "F": a0["F"] + dF[i] if np.ndim(dF) else a0["F"] + dF, "rel_sd": 1.0, "nmi_drop": 0.05,
                         "norm": 1.0}
            if kind == "offset_anchor":
                out[kind]["anchor"] = anchor
        write_json(w.mi_root / "metrics" / run["run_id"] / cid / "controls.json", out)


# Control - A0 per kind (B, F); offset_anchor (the registered offset control, the A0 offset added to the anchor space)
# is 0.3 below the anchor (+0.4)
GOOD_CONTROLS = {"centring": (0.4, 0.0), "harmony": (0.4, 0.0), "offset": (-0.3, 0.0), "offset_anchor": (0.1, 0.0),
                 "noise": (0.3 + JITTER, -0.1 + JITTER)}


def planted_claims(w: World, plan: dict, override=None, b0_overrides=None) -> tuple[int, dict, str]:
    """Plant the primary contrasts' metrics, calibrate, register R2, run the verdict; returns (code, claims, err).
    plan: contrast -> {dB, dF, controls, units, refs (also A1 REF-<r> of every REF row, B + 0.06), F0 (per-seed F of
    A0, default F0)} (planted), or {unscorable: reason} (no metric file; the a0 markers give the reason, as stage a0
    does for a contrast without a qualifying stratum)."""
    import summarize_metatoken_integration as smi

    for folder in ("metrics", "summary"):
        shutil.rmtree(w.mi_root / folder, ignore_errors=True)
    w.set_registry(status="registered", r2={})
    unscorable = {}
    for cid, spec in plan.items():
        if cid.startswith("_"):
            continue
        if spec.get("unscorable"):
            unscorable[cid] = spec["unscorable"]
            continue
        b0, f0 = (b0_overrides or {}).get(cid, B0), np.asarray(spec.get("F0", F0), float)
        sides = {("A0", "NONE"): (b0, f0), ("A2", "PAD"): (b0 + spec["dB"], f0 + spec.get("dF", 0.0)),
                 ("A1", "PAD"): (b0 + 0.02 + JITTER, f0)}
        for ref in w.ref_list if spec.get("refs") else ():
            sides[("A1", f"REF-{ref}")] = (b0 + 0.06 + JITTER, f0)
        plant(w, cid, sides, spec.get("controls", GOOD_CONTROLS), units=spec.get("units", ("u1", "u2")))
    for seed in SEEDS if unscorable else ():
        write_json(w.mi_root / "metrics" / w.run("A0", seed)["run_id"] / "complete_a0.json",
                   {"stage": "a0", "unscorable_contrasts": unscorable})
    code, out, err = in_process(smi.main, w.summary_argv("calibrate"))
    w.calibrate_log = out + err
    if code != 0:
        return code, {}, err
    sha = hashlib.sha256((w.mi_root / "summary" / "calibration.json").read_bytes()).hexdigest()
    w.set_registry(status="calibrated", r2={"calibration_sha256": sha, "gate_override": override})
    for hook in plan.get("_hooks", []):
        hook(w)
    code, out, err = in_process(smi.main, w.summary_argv("verdict"))
    claims = json.loads((w.mi_root / "summary" / "claims.json").read_text()) if code == 0 else {}
    return code, claims, err + out


def test_summary_scenarios(root: Path):
    import summarize_metatoken_integration as smi

    w = World(root / "planted", contrasts=["cervilla_cosmx_vs_mt", "h2_5k_vs_256"])
    X, P = "cervilla_cosmx_vs_mt", "h2_5k_vs_256"
    code, claims, log = planted_claims(w, {X: {"dB": 0.10 + JITTER}, P: {"dB": JITTER}})
    check(code == 0 and claims["X"]["verdict"] == "HELPS" and claims["X"]["class"] == "YES"
          and claims["P"]["verdict"] == "NO_EFFECT"
          and "Equivalent to the token-free model" in claims["P"]["answer_text"],
          "planted: X B +0.10 (dB 0.08) -> HELPS / YES; P B +-0.003 -> NO_EFFECT (TOST)")
    # Answer texts: only claim X carries the manuscript's cross-assay credit (MS ¶51, ¶95; SI ¶7, ¶29)
    check("cross-batch label transfer non-inferior (ΔF = " in claims["X"]["answer_text"]
          and "not reduced" not in claims["X"]["answer_text"]
          and claims["P"]["answer_text"].endswith("No within-Xenium cross-panel benefit; this does not bear on the "
                                                  "cross-assay credit (claim X).")
          and "¶" not in claims["P"]["answer_text"] and "Remove" not in claims["P"]["answer_text"],
          "answer texts: X HELPS states the transfer as non-inferior (with its bound); P's NO EFFECT is a "
          "within-Xenium finding that leaves the cross-assay credit (MS ¶51/¶95, SI ¶7/¶29) to claim X")
    code, claims, log = planted_claims(w, {X: {"dB": JITTER}, P: {"dB": 0.10 + JITTER}})
    check(code == 0 and claims["X"]["verdict"] == "NO_EFFECT" and claims["P"]["verdict"] == "HELPS"
          and claims["X"]["answer_text"].endswith("Remove the integration credit (MS ¶51, ¶95; SI ¶7, ¶29).")
          and "increased within-label mixing across gene panels" in claims["P"]["answer_text"],
          "answer texts: X NO EFFECT removes the cross-assay integration credit (MS ¶51, ¶95; SI ¶7, ¶29)")
    verdicts = pd.read_csv(w.mi_root / "summary" / "verdicts.tsv", sep="\t", dtype=str, keep_default_na=False)
    c1 = verdicts[(verdicts["contrast"] == X) & (verdicts["comparison"] == "C1")].iloc[0]
    check(list(verdicts.columns) == smi.VERDICT_COLUMNS
          and c1["interval"] == "paired" and c1["arm"] == "A1 PAD" and c1["reference"] == "A0 NONE"
          and "C3 on" in " ".join(claims["not_scored"]),
          "verdicts.tsv columns; C1 with the paired interval; the unscored Phase-1b comparisons are listed, not "
          "dropped silently")
    code, claims, log = planted_claims(w, {X: {"dB": -0.10 + JITTER}, P: {"dB": 0.10 + JITTER, "dF": -0.10 + JITTER}})
    check(code == 0 and claims["X"]["verdict"] == "HURTS_BATCH" and claims["X"]["class"] == "NO"
          and claims["P"]["verdict"] == "OVER_MIXING" and claims["P"]["class"] == "NO",
          "planted: X B -0.10 -> HURTS_BATCH / NO; P B +0.10 with F -0.10 -> OVER_MIXING / NO")
    check(claims["X"]["answer_text"].startswith("Remove the credit and report the harm: HURTS_BATCH")
          and claims["P"]["answer_text"].startswith("The token harms within-Xenium cross-panel integration: report it: "
                                                    "OVER_MIXING")
          and "credit" not in claims["P"]["answer_text"],
          "answer texts: X NO removes the credit and reports the harm; P NO reports the within-Xenium harm only")
    # The offset control at the floor: A0 far from mixed (B 0.05 < dB 0.11), the anchor +0.55; the offset on A0 itself
    # can only fall to 0 (NO_EFFECT, descriptive), the A0 offset on the anchor space falls 0.5 below the anchor
    b0_floor = np.array([0.050, 0.055, 0.045])
    floor = dict(GOOD_CONTROLS, centring=(0.55, 0.0), harmony=(0.55, 0.0), offset=(0.001 - b0_floor, 0.0),
                 offset_anchor=(0.05, 0.0))
    code, claims, log = planted_claims(w, {X: {"dB": 0.30 + JITTER, "controls": floor}, P: {"dB": JITTER}},
                                       b0_overrides={X: b0_floor})
    cal = json.loads((w.mi_root / "summary" / "calibration.json").read_text()) if code == 0 else {}
    cal_tsv = pd.read_csv(w.mi_root / "summary" / "calibration.tsv", sep="\t", dtype=str,
                          keep_default_na=False) if code == 0 else None
    x_row = cal_tsv[cal_tsv["contrast"] == X].iloc[0] if code == 0 else {}
    check(code == 0 and claims["X"]["verdict"] == "HELPS"
          and cal["contrasts"][X]["offset"] == {"ok": True, "verdict": "HURTS_BATCH", "reference": "centring",
                                                "norm": [1.0, 1.0, 1.0], "anchor_at_floor": False}
          and cal["contrasts"][X]["offset_at_floor"] == {"verdict": "NO_EFFECT", "ok": False, "at_floor": True}
          and x_row["offset_ok"] == "True" and x_row["offset_at_floor"] == "NO_EFFECT (B_A0 <= dB)",
          "planted: B_A0 0.05 below dB 0.11 -> the registered offset control (A0 offset on the anchor space) passes "
          "and X reads HELPS (the offset on A0 itself, NO_EFFECT at the floor, is reported as offset_at_floor only)")
    up = dict(GOOD_CONTROLS, offset_anchor=(0.4 + 0.1 + JITTER, 0.0))
    code, claims, log = planted_claims(w, {X: {"dB": 0.10 + JITTER, "controls": up}, P: {"dB": JITTER}})
    check(code == 0 and claims["X"]["verdict"] == "INVALID" and "offset_control" in claims["X"]["answer_text"]
          and claims["P"]["verdict"] == "NO_EFFECT",
          "planted: an offset control that raises B above the anchor fails -> X INVALID (P unaffected)")
    w.set_registry(r1=dict(w.registry["r1"], sesoi_anchor="harmony"))   # the planted controls are for centring
    code, out, err = in_process(smi.main, w.summary_argv("calibrate"))
    check(code == 2 and "no offset control on the harmony anchor" in err,
          "calibrate refuses an offset control made on another space than the registered anchor (rerun stage a0)")
    # Harmony anchor: the offset control is 0.3 below the Harmony space; against centring it would read a rise
    harmony_offset = dict(GOOD_CONTROLS, harmony=(0.6, 0.0), centring=(0.1, 0.0), offset_anchor=(0.3, 0.0))
    code, claims, log = planted_claims(w, {X: {"dB": 0.20 + JITTER, "controls": harmony_offset}, P: {"dB": JITTER}})
    cal = json.loads((w.mi_root / "summary" / "calibration.json").read_text()) if code == 0 else {}
    w.set_registry(r1=dict(w.registry["r1"], sesoi_anchor="centring"))
    check(code == 0 and claims["X"]["verdict"] == "HELPS"
          and cal["contrasts"][X]["offset"]["reference"] == "harmony" and cal["contrasts"][X]["offset"]["ok"],
          "with the harmony anchor the offset control is judged against the Harmony space")
    stale = {k: v for k, v in GOOD_CONTROLS.items() if k != "offset_anchor"}
    code, claims, log = planted_claims(w, {X: {"dB": 0.10 + JITTER, "controls": stale}, P: {"dB": JITTER}})
    check(code == 2 and "no offset control on the centring anchor" in log,
          "calibrate refuses controls.json without the registered offset control (offset_anchor): rerun stage a0")
    # The anchor's own B floor: the anchor barely mixes (B 0.014 <= dB 0.02; G 0.012, untestable), so the offset
    # control reads UNTESTABLE however far B falls. It is waived for the verdicts without a B call: X reads UNTESTABLE
    # for its Harmony gap (it read INVALID), and a B call on the contrast (PADcost, whose A1 REF has room) stays INVALID
    b0_low = np.array([0.002, 0.003, 0.001])
    at_floor = dict(GOOD_CONTROLS, centring=(0.012, 0.0), harmony=(0.012, 0.0), offset=(-b0_low, 0.0),
                    offset_anchor=(-b0_low, 0.0))
    code, claims, log = planted_claims(w, {X: {"dB": 0.30 + JITTER, "controls": at_floor, "refs": True},
                                           P: {"dB": JITTER}}, b0_overrides={X: b0_low})
    cal = json.loads((w.mi_root / "summary" / "calibration.json").read_text()) if code == 0 else {}
    cal_tsv = pd.read_csv(w.mi_root / "summary" / "calibration.tsv", sep="\t", dtype=str,
                          keep_default_na=False) if code == 0 else None
    verdicts = pd.read_csv(w.mi_root / "summary" / "verdicts.tsv", sep="\t", dtype=str,
                           keep_default_na=False) if code == 0 else None
    on_x = verdicts[verdicts["contrast"] == X].set_index("comparison") if code == 0 else None
    waived = "offset_control_waived_at_floor"
    check(code == 0 and claims["X"]["verdict"] == "UNTESTABLE"
          and claims["X"]["answer"] == md.CLAIM_ANSWER["UNTESTABLE"]
          and waived in claims["X"]["flags"] and claims["P"]["verdict"] == "NO_EFFECT"
          and cal["contrasts"][X]["offset"] == {"ok": False, "verdict": "UNTESTABLE", "reference": "centring",
                                                "norm": [1.0, 1.0, 1.0], "anchor_at_floor": True}
          and cal_tsv.loc[cal_tsv["contrast"] == X, "offset_verdict"].iloc[0] == "UNTESTABLE (B_anchor <= dB)",
          "planted: an anchor at its B floor (B 0.014 <= dB 0.02) -> the offset control cannot pass (UNTESTABLE, "
          "flagged B_anchor <= dB in calibration.tsv) and is waived: X reads UNTESTABLE for its Harmony gap, not "
          "INVALID")
    no_b_call = on_x.loc[["C2", "C1", "C3"]] if code == 0 else None
    check(code == 0 and len(no_b_call) == 5 and set(no_b_call["verdict"]) == {"UNTESTABLE"}
          and all(waived in f for f in no_b_call["flags"]) and on_x.loc["PADcost", "verdict"] == "INVALID"
          and on_x.loc["PADcost", "answer"] == md.CLAIM_ANSWER["INVALID"],
          "planted: at the anchor's floor the waiver covers the verdicts without a B call (C2 in 3 embedding x space "
          "combinations, C1, C3), not a B call (PADcost HURTS_BATCH, whose A1 REF has room: INVALID)")
    code, claims, log = planted_claims(w, {X: {"dB": 0.30 + JITTER, "dF": -0.10 + JITTER, "controls": at_floor},
                                           P: {"dB": JITTER}}, b0_overrides={X: b0_low})
    check(code == 0 and claims["X"]["verdict"] == "HURTS_BIOLOGY" and claims["X"]["class"] == "NO"
          and waived in claims["X"]["flags"],
          "planted: at the anchor's floor a shown loss of label transfer (no B call) still reads HURTS_BIOLOGY / NO")
    # Off the floor the offset control is not waived: an anchor with room (B 0.53) whose offset does not lower B fails
    # on an untestable contrast too (G 0.03), and X reads INVALID
    deaf_offset = dict(GOOD_CONTROLS, centring=(0.03, 0.0), harmony=(0.03, 0.0), offset_anchor=(0.03, 0.0))
    code, claims, log = planted_claims(w, {X: {"dB": 0.30 + JITTER, "controls": deaf_offset}, P: {"dB": JITTER}})
    cal = json.loads((w.mi_root / "summary" / "calibration.json").read_text()) if code == 0 else {}
    check(code == 0 and claims["X"]["verdict"] == "INVALID" and "offset_control" in claims["X"]["answer_text"]
          and cal["contrasts"][X]["offset"]["verdict"] == "UNTESTABLE"
          and cal["contrasts"][X]["offset"]["anchor_at_floor"] is False,
          "planted: an offset control that does not lower an anchor with room (B 0.53) fails also on an untestable "
          "contrast -> X INVALID (no waiver off the floor)")

    job = sorted((w.mi_root / "embeddings" / w.run("A2", 2000)["run_id"]).glob("job_*.json"))[0]
    job_bytes = job.read_bytes()      # the Phase-1a job record of A2 seed 2000 (restored after its scenario)

    def fail_moncheck(world):
        data = json.loads(job_bytes)
        data["MONCHECK"]["pass"] = False
        job.write_text(json.dumps(data))

    deaf_noise = dict(GOOD_CONTROLS, noise=(0.3 + JITTER, 0.0))
    # MONCHECK runs once per embedding job (on the h2 check rows) and vouches for every PAD / NONE output of the job:
    # a failed one invalidates both claims, and INVALID takes precedence over the noise-control downgrade
    code, claims, log = planted_claims(w, {X: {"dB": 0.10 + JITTER}, P: {"dB": 0.10 + JITTER, "controls": deaf_noise},
                                           "_hooks": [fail_moncheck]})
    check(code == 0 and all(claims[c]["verdict"] == "INVALID" and claims[c]["class"] == "INVALID"
                            and any(f.startswith("hook:") and "MONCHECK" in f for f in claims[c]["flags"])
                            for c in ("X", "P")) and "precondition failed: ['hook']" in claims["P"]["answer_text"],
          "planted: a failed MONCHECK of one token run's job makes every claim scored on its outputs INVALID (before "
          "the noise-control downgrade)")
    job.write_bytes(job_bytes)
    code, claims, log = planted_claims(w, {X: {"dB": 0.10 + JITTER}, P: {"dB": 0.10 + JITTER, "controls": deaf_noise}})
    text = claims["P"]["answer_text"] if code == 0 else ""
    check(code == 0 and claims["X"]["verdict"] == "HELPS"
          and claims["P"]["verdict"] == "HELPS_GUARD_INCONCLUSIVE" and "guard_insensitive" in claims["P"]["flags"]
          and claims["P"]["class"] == "YES" and claims["P"]["answer"] == md.GUARD_INSENSITIVE_ANSWER
          and "cross-batch label transfer non-inferior (" in text and "failed its noise control" in text
          and "not reduced" not in text and "not shown" not in text,
          "planted: a noise control the guard misses downgrades P's HELPS to HELPS_GUARD_INCONCLUSIVE (still YES); "
          "its answer and text say the transfer was non-inferior but the guard insensitive; X keeps HELPS")
    # HELPS_GUARD_INCONCLUSIVE of F: dF -0.06 with an F seed SD of 0.05 (dF margin 0.125): no loss shown, and
    # non-inferiority not shown (lower 90 % bound -0.147); the text never says 'not reduced'
    f_wide = np.array([0.70, 0.75, 0.65])
    sharp_noise = dict(GOOD_CONTROLS, noise=(0.3 + JITTER, -0.3 + JITTER))
    code, claims, log = planted_claims(w, {X: {"dB": 0.10 + JITTER},
                                           P: {"dB": 0.10 + JITTER, "dF": -0.06, "F0": f_wide,
                                               "controls": sharp_noise}})
    text = claims["P"]["answer_text"] if code == 0 else ""
    check(code == 0 and claims["P"]["verdict"] == "HELPS_GUARD_INCONCLUSIVE" and claims["P"]["class"] == "YES"
          and claims["P"]["answer"] == md.CLAIM_ANSWER["HELPS_GUARD_INCONCLUSIVE"]
          and "guard_insensitive" not in claims["P"]["flags"]
          and "with no loss of cross-batch label transfer shown but its non-inferiority not shown either (ΔF = -0.060, "
              "lower 90 % bound -0.147, margin -dF = -0.125)." in text
          and "not reduced" not in text and "noise control" not in text,
          "planted: F non-inferiority not shown -> HELPS_GUARD_INCONCLUSIVE whose text reports the transfer bound "
          "against the margin instead of 'transfer not reduced'")
    # G 0.03 puts dB at its 0.02 floor, below 2.5 x SD(B_A0) = 0.025, which would fire the gate; but X is untestable,
    # so NO EFFECT, which the gate serves, is out of reach at any seed count: the gate is skipped (no override needed)
    weak = dict(GOOD_CONTROLS, centring=(0.03, 0.0), harmony=(0.03, 0.0), offset_anchor=(0.03 - 0.3, 0.0))
    code, claims, log = planted_claims(w, {X: {"dB": 0.10 + JITTER, "controls": weak}, P: {"dB": JITTER}})
    gate_x = claims["family"]["gate"]["per_claim"]["X"] if code == 0 else {}
    cal_tsv = pd.read_csv(w.mi_root / "summary" / "calibration.tsv", sep="\t", dtype=str,
                          keep_default_na=False) if code == 0 else None
    check(code == 0 and claims["X"]["verdict"] == "UNTESTABLE" and claims["X"]["class"] == "UNTESTABLE"
          and claims["X"]["answer_text"].startswith("No claim either way")
          and gate_x["extend_to_5_seeds"] is False and "Harmony gap G 0.0300 < 0.05" in gate_x["skipped"]
          and claims["family"]["gate"]["family"]["extend_to_5_seeds"] is False
          and claims["family"]["gate_override"] is None
          and "X skipped (not testable: Harmony gap G 0.0300 < 0.05" in w.calibrate_log
          and "X: {extend_to_5_seeds: false, skipped: not testable}" in w.calibrate_log
          and cal_tsv.loc[cal_tsv["contrast"] == X, "gate_skipped"].iloc[0].startswith("not testable"),
          "planted: Harmony gap G 0.03 -> X UNTESTABLE although B rose (no claim either way); its seed gate is skipped "
          "with the reason printed (dB at the floor would fire it), so the verdict needs no override")
    # UNTESTABLE for too few units (G 0.4 is testable): the answer names the units, never the Harmony gap; every
    # comparison on the primary contrast follows the units rule, not only the primary one
    code, claims, log = planted_claims(w, {X: {"dB": 0.10 + JITTER, "units": ("u1",), "refs": True},
                                           P: {"dB": JITTER}})
    verdicts = pd.read_csv(w.mi_root / "summary" / "verdicts.tsv", sep="\t", dtype=str,
                           keep_default_na=False) if code == 0 else None
    on_x = verdicts[verdicts["contrast"] == X] if code == 0 else None
    c3_flags = on_x.loc[on_x["comparison"] == "C3", "flags"].iloc[0].split(";") if code == 0 else []
    check(code == 0 and claims["X"]["verdict"] == "UNTESTABLE"
          and claims["X"]["answer"] == f"UNTESTABLE - fewer than {md.MIN_UNITS_PRIMARY} units with a qualifying "
                                       "stratum; no harm shown"
          and "Harmony gap" not in claims["X"]["answer_text"] and "units" in claims["X"]["answer_text"],
          "planted: X on 1 qualifying unit -> UNTESTABLE, and claims.json's answer names the units (not 'Harmony gap "
          "G < 0.05' at G 0.4)")
    check(code == 0 and set(on_x["comparison"]) == {"C2", "C1", "C3", "PADcost"} and len(on_x) == 6
          and set(on_x["testable"]) == {"False"} and set(on_x["verdict"]) == {"UNTESTABLE"}
          and {f for f in c3_flags if f.startswith("C3[")} == {f"C3[REF-{r}]=UNTESTABLE" for r in REF_LIST},
          "planted: on a primary contrast with too few units every comparison (C2 in the three embedding x space "
          "combinations, C1, C3 and its per-REF flags, PADcost) is untestable, not only the primary one")
    reason = "no stratum has >= 100 cells in the contrast's batches"
    code, claims, log = planted_claims(w, {X: {"unscorable": reason}, P: {"dB": JITTER}})
    verdicts = pd.read_csv(w.mi_root / "summary" / "verdicts.tsv", sep="\t", dtype=str,
                           keep_default_na=False) if code == 0 else None
    answer = f"UNTESTABLE - fewer than {md.MIN_UNITS_PRIMARY} units with a qualifying stratum ({reason}); no harm shown"
    check(code == 0 and claims["X"]["verdict"] == "UNTESTABLE" and claims["X"]["answer"] == answer
          and claims["X"]["answer_text"] == f"No claim either way ({answer})." and answer in log
          and list(verdicts.loc[verdicts["contrast"] == X, "answer"]) == [answer],
          "planted: a primary without a qualifying stratum -> UNTESTABLE whose answer (claims.json, verdicts.tsv, the "
          "printed text) names the missing strata, not the Harmony gap")
    cal_tsv = pd.read_csv(w.mi_root / "summary" / "calibration.tsv", sep="\t", dtype=str,
                          keep_default_na=False) if code == 0 else None
    x_row = cal_tsv[cal_tsv["contrast"] == X].iloc[0] if code == 0 else {}
    skipped = f"not testable: no qualifying stratum ({reason}); NO EFFECT is out of reach at any seed count"
    check(code == 0 and x_row["gate_skipped"] == skipped and x_row["extend_to_5_seeds"] == "False"
          and claims["family"]["gate"]["per_claim"]["X"]["skipped"] == skipped
          and f"X skipped ({skipped})" in w.calibrate_log,
          "planted: the seed gate of a primary without a qualifying stratum is skipped, with its reason in "
          "calibration.tsv (gate_skipped) as in calibration.json and the printed gate line")
    wide = np.array([0.40, 0.50, 0.60])
    code, claims, log = planted_claims(w, {X: {"dB": 0.10 + JITTER}, P: {"dB": JITTER}}, b0_overrides={P: wide})
    check(code == 2 and "family seed gate fired" in log,
          "verdict refuses when the family seed gate fired (P: dB 0.08 < 2.5 x SD 0.1) and seeds are still 3")
    code, claims, log = planted_claims(w, {X: {"dB": 0.10 + JITTER}, P: {"dB": JITTER}}, b0_overrides={P: wide},
                                       override="user decision: keep 3 seeds (test)")
    check(code == 0 and claims["family"]["gate_override"] == "user decision: keep 3 seeds (test)"
          and claims["family"]["gate"]["family"]["extend_to_5_seeds"] is True,
          "with r2.gate_override the verdict proceeds and records the override")


def test_registration_pins(root: Path):
    """The calibration pins the decision rule, the summary and the registry (all but status and r2); the read lock keeps
    every reading and refuses a registration after reading that is unlabelled or reuses a label (design section
    10.4)."""
    import metatoken_integration_metrics as mim
    import summarize_metatoken_integration as smi

    w = World(root / "pins", contrasts=["cervilla_cosmx_vs_mt", "h2_5k_vs_256"])
    X, P = "cervilla_cosmx_vs_mt", "h2_5k_vs_256"
    summary = w.mi_root / "summary"
    lock_path = summary / "verdict_lock.json"
    code, claims, log = planted_claims(w, {X: {"dB": np.array([0.05, 0.01, 0.09])}, P: {"dB": JITTER}})
    sha = mim.sha256_file(summary / "calibration.json")
    cal = json.loads((summary / "calibration.json").read_text())
    lock = json.loads(lock_path.read_text()) if lock_path.is_file() else {}
    check(code == 0 and claims["X"]["verdict"] == "INCONCLUSIVE"
          and cal["rule_sha1"] == mim.sha1_file(HERE / "metatoken_decision.py")
          and cal["summary_sha1"] == mim.sha1_file(HERE / "summarize_metatoken_integration.py")
          and cal["registry_rules_sha256"] == smi.registry_rules_sha256(mim.load_registry(w.registry_path)),
          "calibration.json pins the decision rule (sha1 of metatoken_decision.py), the summary (sha1 of "
          "summarize_metatoken_integration.py) and the registry without status and r2")
    first = (lock.get("readings") or [{}])[0]
    check(lock.get("format") == smi.LOCK_FORMAT and len(lock["readings"]) == 1 and first["calibration_sha256"] == sha
          and first["seeds"] == list(SEEDS)
          and first["claims"]["X"] == {"verdict": "INCONCLUSIVE", "class": "INCONCLUSIVE"}
          and first["post_reading_registration"] is None and claims["read_lock"]["readings"] == lock["readings"]
          and claims["read_lock"]["this_reading"] == 1 and claims["post_reading_registration"] is None
          and "verdict_lock.json (reading 1: first reading of calibration" in log,
          "the first verdict writes summary/verdict_lock.json with one reading (its calibration sha256, seeds and "
          "answers; X read INCONCLUSIVE)")
    # A rule changed after the calibration (here SESOI_B_FRACTION 0.2 -> 1.0) and a registry changed beyond status
    # and r2 (r1.ref_list cut to 2 REF rows) are refused
    changed = root / "pins" / "metatoken_decision_changed.py"
    changed.write_text((HERE / "metatoken_decision.py").read_text().replace("SESOI_B_FRACTION = 0.2",
                                                                          "SESOI_B_FRACTION = 1.0"))
    registered_rule = smi.RULE_FILE
    smi.RULE_FILE = changed
    try:
        code, out, err = in_process(smi.main, w.summary_argv("verdict"))
    finally:
        smi.RULE_FILE = registered_rule
    check(code == 2 and "is not the decision rule the registered calibration was made with" in err,
          "the verdict refuses a metatoken_decision.py changed after the calibration (SESOI_B_FRACTION 0.2 -> 1.0)")
    # The summary holds verdict-stage rules (the units rule on every comparison, dF of the secondaries) and the
    # registered answer texts: a summary changed after the calibration (here claim P's NO EFFECT text) is refused too
    changed_summary = root / "pins" / "summarize_changed.py"
    text = (HERE / "summarize_metatoken_integration.py").read_text()
    changed_summary.write_text(text.replace('"P": "No within-Xenium cross-panel benefit;',
                                            '"P": "No within-Xenium gain;'))
    registered_summary = smi.SUMMARY_FILE
    smi.SUMMARY_FILE = changed_summary
    try:
        code, out, err = in_process(smi.main, w.summary_argv("verdict"))
    finally:
        smi.SUMMARY_FILE = registered_summary
    check(changed_summary.read_text() != text and code == 2
          and "is not the summary the registered calibration was made with" in err,
          "the verdict refuses a summarize_metatoken_integration.py changed after the calibration (an answer text)")
    w.set_registry(r1=dict(w.registry["r1"], ref_list=REF_LIST[:2]))
    code, out, err = in_process(smi.main, w.summary_argv("verdict"))
    w.set_registry(r1=dict(w.registry["r1"], ref_list=list(REF_LIST)))
    check(code == 2 and "the registry changed after the registered calibration" in err,
          "the verdict refuses a registry changed after the calibration beyond status and r2 (r1.ref_list cut)")
    before = lock_path.read_bytes()
    code, out, err = in_process(smi.main, w.summary_argv("verdict"))
    check(code == 0 and lock_path.read_bytes() == before and "POST-READING" not in out,
          "a rerun of the verdict on the same calibration (the step-12 rerun after Phase 1b) passes the lock, which "
          "is unchanged")
    # Seeds added after the INCONCLUSIVE reading (new A0 values here), calibrated and registered again
    w.set_registry(status="registered", r2={})
    b0 = B0 + np.array([0.004, -0.002, 0.001])
    for cid, dB in ((X, np.array([0.08, 0.09, 0.10])), (P, JITTER)):
        plant(w, cid, {("A0", "NONE"): (b0, F0), ("A2", "PAD"): (b0 + dB, F0), ("A1", "PAD"): (b0 + 0.02 + JITTER, F0)},
              GOOD_CONTROLS)
    code, out, err = in_process(smi.main, w.summary_argv("calibrate"))
    sha2 = mim.sha256_file(summary / "calibration.json")
    check(code == 0 and sha2 != sha and "NOTE: a verdict was already read with calibration" in out
          and "  post_reading_registration: " in out,
          "calibrate after a reading: the new calibration notes the earlier reading and its R2 block holds "
          "post_reading_registration")
    w.set_registry(status="calibrated", r2={"calibration_sha256": sha2, "gate_override": None})
    code, out, err = in_process(smi.main, w.summary_argv("verdict"))
    check(code == 2 and "a verdict was already read with calibration" in err and lock_path.read_bytes() == before,
          "the verdict refuses a new calibration after a reading (optional stopping) without "
          "r2.post_reading_registration")
    label = "test: seeds added after an INCONCLUSIVE reading"
    w.set_registry(r2={"calibration_sha256": sha2, "gate_override": None, "post_reading_registration": label})
    code, out, err = in_process(smi.main, w.summary_argv("verdict"))
    claims = json.loads((summary / "claims.json").read_text()) if code == 0 else {}
    readings = json.loads(lock_path.read_text())["readings"]
    reading_1 = f"[1] calibration {sha[:12]} ({first['created']}: X INCONCLUSIVE, P NO_EFFECT)"
    note = f"[POST-READING REGISTRATION: {label}; not the pre-registered answer; earlier readings: {reading_1}.]"
    check(code == 0 and claims["post_reading_registration"] == label
          and all(claims[c]["answer_text"].endswith(note) for c in ("X", "P"))
          and out.count(f"POST-READING REGISTRATION: {label}") == 3
          and claims["read_lock"]["first_reading"] == first and claims["read_lock"]["this_reading"] == 2
          and len(readings) == 2 and readings[0] == first and readings[1]["calibration_sha256"] == sha2
          and readings[1]["post_reading_registration"] == label and claims["read_lock"]["readings"] == readings,
          "with r2.post_reading_registration the new verdict runs: the label and the earlier reading's answers are "
          "stored in claims.json and printed with every answer text; the lock keeps the first reading and adds the "
          "second")
    second = lock_path.read_bytes()
    code, out, err = in_process(smi.main, w.summary_argv("verdict"))
    claims = json.loads((summary / "claims.json").read_text()) if code == 0 else {}
    check(code == 0 and lock_path.read_bytes() == second and claims["post_reading_registration"] == label
          and claims["X"]["answer_text"].endswith(note),
          "a rerun on the second reading's calibration passes with its label; the lock is unchanged")
    # A third registration after reading must not reuse a label: every post-reading registration is separately labelled
    w.set_registry(status="registered", r2={})
    b0 = B0 + np.array([-0.003, 0.002, 0.004])
    for cid, dB in ((X, np.array([0.07, 0.09, 0.11])), (P, JITTER)):
        plant(w, cid, {("A0", "NONE"): (b0, F0), ("A2", "PAD"): (b0 + dB, F0), ("A1", "PAD"): (b0 + 0.02 + JITTER, F0)},
              GOOD_CONTROLS)
    code, out, err = in_process(smi.main, w.summary_argv("calibrate"))
    sha3 = mim.sha256_file(summary / "calibration.json")
    check(code == 0 and sha3 not in (sha, sha2) and f"calibration {sha2[:12]}" in out and f"(not {label!r}" in out,
          "calibrate after two readings lists both and the label already used")
    w.set_registry(status="calibrated", r2={"calibration_sha256": sha3, "gate_override": None,
                                            "post_reading_registration": label})
    code, out, err = in_process(smi.main, w.summary_argv("verdict"))
    check(code == 2 and "already labels an earlier reading" in err and lock_path.read_bytes() == second,
          "the verdict refuses a third calibration that reuses the second reading's label (the lock is unchanged)")
    label3 = "test: a third registration after reading"
    w.set_registry(r2={"calibration_sha256": sha3, "gate_override": None, "post_reading_registration": label3})
    code, out, err = in_process(smi.main, w.summary_argv("verdict"))
    claims = json.loads((summary / "claims.json").read_text()) if code == 0 else {}
    readings = json.loads(lock_path.read_text())["readings"]
    reading_2 = (f"[2] calibration {sha2[:12]} ({readings[1]['created']}, labelled {label!r}: X "
                 f"{readings[1]['claims']['X']['verdict']}, P NO_EFFECT)")
    check(code == 0 and len(readings) == 3 and readings[2]["post_reading_registration"] == label3
          and all(claims[c]["answer_text"].endswith(f"[POST-READING REGISTRATION: {label3}; not the pre-registered "
                                                    f"answer; earlier readings: {reading_1}; {reading_2}.]")
                  for c in ("X", "P")) and claims["read_lock"]["this_reading"] == 3,
          "with a label of its own the third registration runs; every answer text lists both earlier readings")
    # Back to the first calibration (its A0 values planted again: the same calibration sha256): a rerun of reading 1,
    # unlabelled, which notes the later readings
    w.set_registry(status="registered", r2={})
    for cid, dB in ((X, np.array([0.05, 0.01, 0.09])), (P, JITTER)):
        plant(w, cid, {("A0", "NONE"): (B0, F0), ("A2", "PAD"): (B0 + dB, F0), ("A1", "PAD"): (B0 + 0.02 + JITTER, F0)},
              GOOD_CONTROLS)
    code, out, err = in_process(smi.main, w.summary_argv("calibrate"))
    calibrated_again = mim.sha256_file(summary / "calibration.json")
    w.set_registry(status="calibrated", r2={"calibration_sha256": calibrated_again, "gate_override": None})
    third = lock_path.read_bytes()
    code, out, err = in_process(smi.main, w.summary_argv("verdict"))
    claims = json.loads((summary / "claims.json").read_text()) if code == 0 else {}
    check(calibrated_again == sha and code == 0 and claims["X"]["verdict"] == "INCONCLUSIVE"
          and claims["post_reading_registration"] is None and "POST-READING" not in out
          and lock_path.read_bytes() == third and claims["read_lock"]["this_reading"] == 1
          and "NOTE: this calibration is reading 1 of 3" in out and f"[3] calibration {sha3[:12]}" in out,
          "a verdict on the first calibration again is a rerun of reading 1 (no label; the later readings are noted, "
          "the lock is unchanged)")
    # A read lock without its readings (here one of the first lock format) refuses calibrate before it writes anything,
    # and the verdict
    cal_path = summary / "calibration.json"
    cal_bytes = cal_path.read_bytes()
    lock_path.write_text(json.dumps({"format": "terra_metatoken_verdict_lock_v1", "calibration_sha256": sha}))
    cal_path.unlink()
    w.set_registry(status="registered", r2={})
    code, out, err = in_process(smi.main, w.summary_argv("calibrate"))
    check(code == 2 and "is not a read lock of format terra_metatoken_verdict_lock_v2" in err and not cal_path.exists(),
          "calibrate refuses a read lock without its readings before it writes calibration.json")
    cal_path.write_bytes(cal_bytes)
    w.set_registry(status="calibrated", r2={"calibration_sha256": sha, "gate_override": None})
    code, out, err = in_process(smi.main, w.summary_argv("verdict"))
    check(code == 2 and "is not a read lock of format" in err, "the verdict refuses a read lock without its readings")
    lock_path.write_bytes(third)


# ----------------------------------------------------------------------------------------------------------------------
# 4b. Claims, calibration inputs, partly scored comparisons and the inputs behind the embedding records
# ----------------------------------------------------------------------------------------------------------------------
H2_NONE = {"role": "secondary", "claim": "P", "cell_set": "h2", "unit_key": "donor", "label_key": "niche_type",
           "batch_key": "panel", "batches": ["xenium_prime5k", "xenium_skin256"], "filter": {"donor": "BK99"},
           "require_all": True}


def test_claims_and_inputs(root: Path):
    import metatoken_integration_metrics as mim
    import summarize_metatoken_integration as smi

    t0 = time.time()
    w = World(root / "claims", contrasts=["cervilla_cosmx_vs_mt", "h2_5k_vs_256", "town_pairs"])
    shutil.rmtree(w.mi_root / "cellsets" / "cervilla")          # the Cervilla data not prepared; claim X still active
    w.set_registry(contrasts__h2_none=H2_NONE)                   # a contrast without a qualifying stratum
    summary = w.mi_root / "summary"

    def metric(arm, seed, stage, *extra):
        return in_process(mim.main, w.metric_argv(w.run(arm, seed), stage, *extra))

    def summarize(stage, *extra):
        return in_process(smi.main, w.summary_argv(stage, None, *extra))

    def status(arm, seed, stage):
        return mim.stage_status(mim.load_registry(w.registry_path), w.mi_root, w.run(arm, seed), stage,
                                registry_path=w.registry_path)

    for seed in SEEDS:
        code, out, err = metric("A0", seed, "a0")
        assert code == 0, err
    markers = [w.mi_root / "metrics" / w.run("A0", s)["run_id"] / "complete_a0.json" for s in SEEDS]
    first = json.loads(markers[0].read_text())
    check("h2_none" in first["unscorable_contrasts"] and "cervilla_cosmx_vs_mt" in first["skipped_contrasts"],
          "stage a0: an unscorable contrast and a contrast of an unbuilt cell set are recorded in the marker")
    # Claims at calibrate: every active claim is calibrated and gated together
    code, out, err = summarize("calibrate")
    check(code == 2 and "claim X" in err and "not_tested" in err,
          "calibrate refuses while claim X is active and its primary contrast has no A0 metrics")
    code, out, err = summarize("calibrate", "--claims", "P")
    check(code == 2 and "leaves out the active claims ['X']" in err and not (summary / "calibration.json").exists(),
          "calibrate --claims P refuses while claim X is active (no calibration, no family gate on P alone)")
    code, out, err = summarize("calibrate", "--claims", "Q")
    check(code == 2 and "unknown claims ['Q']" in err, "--claims refuses an unknown claim")
    w.set_registry(claims__X={"status": "not_tested", "primary_contrast": "cervilla_cosmx_vs_mt"})
    code, out, err = summarize("calibrate")
    cal = json.loads((summary / "calibration.json").read_text()) if code == 0 else {}
    check(code == 0 and cal["claims"] == ["P"] and list(cal["gates"]["per_claim"]) == ["P"]
          and cal["contrasts"]["h2_none"]["testable"] is False
          and set(cal["unscorable_markers"]) == {str(p) for p in markers}
          and all(set(v) == {"h2_none"} for v in cal["unscorable_markers"].values())
          and not any(p.endswith("complete_a0.json") for p in cal["inputs"]),
          "with claims.X.status not_tested, P is calibrated alone; the unscorable contrast's reasons are recorded, "
          "the a0 markers are not calibration inputs")
    sha = mim.sha256_file(summary / "calibration.json")
    w.set_registry(status="calibrated", r2={"calibration_sha256": sha, "gate_override": "test: synthetic data"})
    for arm in ("A1", "A2"):
        for seed in SEEDS:
            code, out, err = metric(arm, seed, "1a")
            assert code == 0, err
    before = markers[0].read_bytes()
    time.sleep(1.1)                                               # the marker's 'created' has 1 s resolution
    code, out, err = metric("A0", 1000, "a0")
    rewritten = code == 0 and "kept" in out and markers[0].read_bytes() != before
    code, out, err = summarize("verdict")
    claims = json.loads((summary / "claims.json").read_text()) if code == 0 else {}
    check(rewritten and code == 0 and "P" in claims and "X" not in claims,
          "rerunning an unchanged a0 job rewrites its marker; the verdict still runs (the reasons are unchanged)")
    saved = markers[1].read_bytes()
    changed = json.loads(saved)
    changed["unscorable_contrasts"] = {}
    markers[1].write_text(json.dumps(changed))
    code, out, err = summarize("verdict")
    check(code == 2 and "no longer finds the contrasts ['h2_none'] unscorable" in err,
          "the verdict refuses when an a0 marker no longer finds a calibrated contrast unscorable")
    markers[1].write_bytes(saved)
    w.set_registry(claims__X={"status": "active", "primary_contrast": "cervilla_cosmx_vs_mt"})
    code, out, err = summarize("verdict")
    check(code == 2 and "are not the calibrated ones" in err,
          "the verdict refuses when the registry's active claims are not the calibrated ones (X made active later)")
    w.set_registry(claims__X={"status": "not_tested", "primary_contrast": "cervilla_cosmx_vs_mt"})
    code, out, err = summarize("verdict", "--claims", "X")
    check(code == 2 and "status not_tested" in err, "verdict --claims refuses a claim that is not_tested")
    # Phase 1b scored for two of the three A2 seeds (e.g. Phase-2 runs embedded in Phase 1a only)
    for arm in ("A1", "A2"):
        for seed in SEEDS:
            if (arm, seed) != ("A2", 3000):
                code, out, err = metric(arm, seed, "1b")
                assert code == 0, err
    code, out, err = summarize("verdict")
    claims = json.loads((summary / "claims.json").read_text()) if code == 0 else {}
    partly = [s for s in claims.get("not_scored", []) if "partly scored" in s]
    check(code == 0 and claims["P"]["class"] in md.CLAIM_CLASS.values()
          and any(s.startswith("A2REF on h2_5k_vs_256") and "lacks seeds [3000]" in s for s in partly)
          and any(s.startswith("MATCH_REF on h2_5k_vs_256") for s in partly)
          and any(s.startswith("mechanism A2: partly scored") and "[3000]" in s for s in partly)
          and set(claims["mechanism"]) == {"A1"},
          "Phase 1b missing for one A2 seed: claim P is answered, the A2 comparisons and the A2 mechanism are listed "
          "as partly scored (the missing seed named), never computed on fewer seeds")
    pad = w.mi_root / "metrics" / w.run("A2", 3000)["run_id"] / "h2_5k_vs_256" / "PAD" / "neighborhood.pca50.json"
    pad_bytes = pad.read_bytes()
    pad.unlink()
    code, out, err = summarize("verdict")
    check(code == 2 and "lacks seeds [3000]" in err, "a partly scored primary comparison refuses the verdict stage")
    pad.write_bytes(pad_bytes)
    code, out, err = metric("A2", 3000, "1b")
    assert code == 0, err
    code, out, err = summarize("verdict")
    claims = json.loads((summary / "claims.json").read_text()) if code == 0 else {}
    mech = json.loads((w.mi_root / "metrics" / w.run("A2", 1000)["run_id"] / "mechanism.json").read_text())
    check(code == 0 and set(claims["mechanism"]) == {"A1", "A2"} and set(mech["B_source"].values()) == {"metric file"},
          "with every seed scored the A2 mechanism is called; mechanism.json takes B from the current metric files")
    # The job record behind an embedding record (MONCHECK / IDCHECK)
    run = w.run("A2", 2000)
    record = json.loads((w.mi_root / "embeddings" / run["run_id"] / "h2" / "PAD" / "record.json").read_text())
    job = w.mi_root / "embeddings" / run["run_id"] / f"job_{record['lsf_job_id']}.json"
    job_bytes = job.read_bytes()
    job.unlink()
    state, detail = status("A2", 2000, "1a")
    code, out, err = metric("A2", 2000, "1a", "--overwrite")
    check(state == "waiting" and f"{job.name} not found" in detail and code == 2 and f"{job.name} not found" in err,
          "an embedding record whose job record is gone: the stage waits and the metric job refuses (not first at "
          "the verdict)")
    data = json.loads(job_bytes)
    data["MONCHECK"]["pass"] = False
    job.write_text(json.dumps(data))
    state, detail = status("A2", 2000, "1a")
    check(state == "waiting" and "MONCHECK" in detail and "did not pass" in detail,
          "a job record whose MONCHECK did not pass: the stage waits")
    job.write_bytes(job_bytes)
    check(status("A2", 2000, "1a")[0] == "complete", "with the job record restored the stage is complete again")
    # The run's checkpoint and training genes
    folder = Path(w.run("A0", 1000)["run_folder_path"])
    checkpoint = folder / "terra-latest.pth.tar"
    stat = checkpoint.stat()
    os.utime(checkpoint, ns=(stat.st_atime_ns, stat.st_mtime_ns + 60 * 10 ** 9))
    state, detail = status("A0", 1000, "a0")
    code, out, err = metric("A0", 1000, "a0")
    code_v, out_v, err_v = summarize("verdict")
    check(state == "waiting" and "is not the one embedded" in detail and code == 2 and "checkpoint" in err
          and code_v == 2 and "not made from the run's current inputs" in err_v,
          "a checkpoint replaced after embedding (size / mtime): the stage waits, the metric job and the summary "
          "refuse")
    os.utime(checkpoint, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    (folder / "training_genes.json").write_text("{}")
    state, detail = status("A0", 1000, "a0")
    check(state == "waiting" and "training genes" in detail and "now holds training_genes.json" in detail,
          "a training_genes.json added to the run folder after embedding ('auto' would now apply it): waiting")
    (folder / "training_genes.json").unlink()
    check(status("A0", 1000, "a0")[0] == "complete", "checkpoint and training genes restored: complete again")
    # A cell set that its sections table no longer gives (embed_cap changed after the build)
    table = w.testbeds / "h2_sections.tsv"
    table_bytes = table.read_bytes()
    frame = pd.read_csv(table, sep="\t", dtype=str, keep_default_na=False)
    frame.loc[frame["section"] == "1000_batch0", "embed_cap"] = "500"
    frame.to_csv(table, sep="\t", index=False)
    state, detail = status("A2", 1000, "1a")
    code, out, err = metric("A2", 1000, "1a", "--overwrite")
    report = subprocess.run([sys.executable, str(HERE / "metatoken_integration_metrics.py"), "--registry",
                             str(w.registry_path), "--mi_root", str(w.mi_root), "--strata_report", "--contrasts",
                             "h2_5k_vs_256"], capture_output=True, text=True)
    check(state == "waiting" and "cell set h2 is stale" in detail and code == 2 and "rebuild" in err
          and "CELL SET STALE" in report.stdout and "NESTING FAILS" in report.stdout,
          "a sections table changed after the build (no per-section values in the record: its sha256): the stage "
          "waits, the metric job refuses, the strata report flags the set and the primary's nesting")
    record_path = w.mi_root / "cellsets" / "h2" / "split.pkl.json"
    record_bytes = record_path.read_bytes()
    cellset = json.loads(record_bytes)
    for section in cellset["sections"]:
        cellset["sections"][section]["table_values"] = {"role": "primary", "embed_cap": 1000}
    write_json(record_path, cellset)
    frame = pd.read_csv(table, sep="\t", dtype=str, keep_default_na=False)
    frame["embed_cap"] = "1000"
    frame["timepoint"] = "D7"
    frame.to_csv(table, sep="\t", index=False)
    registry = mim.load_registry(w.registry_path)
    caps, problems = mim.built_caps(registry, w.registry_path, "h2", cellset)
    state = status("A2", 1000, "1a")[0]
    frame.loc[frame["section"] == "1000_batch0", "embed_cap"] = "1500"
    frame.to_csv(table, sep="\t", index=False)
    caps_2, problems_2 = mim.built_caps(registry, w.registry_path, "h2", cellset)
    check(not problems and state == "complete" and caps_2["1000_batch0"] == 1000
          and problems_2 == ["embed_cap changed since the build: 1000_batch0 1000 -> 1500"],
          "with the builder's per-section table values: a table change that keeps every embed_cap is not stale; a "
          "raised embed_cap is, and the caps the rows were built with are the ones the nesting rule uses")
    table.write_bytes(table_bytes)
    record_path.write_bytes(record_bytes)
    # mechanism.json after an amendment of town_pairs: stage 1b rerun before stage 1a
    run = w.run("A2", 1000)
    mech_path = w.mi_root / "metrics" / run["run_id"] / "mechanism.json"
    old_pad = json.loads(mech_path.read_text())["B_town_pairs"]["PAD"]
    w.set_registry(contrasts__town_pairs__filter={"role": "pair", "pair_id": ["NL_BK18"]})
    code, out, err = metric("A2", 1000, "1b")
    mech = json.loads(mech_path.read_text()) if code == 0 else {}
    code_1a, out, err_1a = metric("A2", 1000, "1a")
    pad_now = json.loads((w.mi_root / "metrics" / run["run_id"] / "town_pairs" / "PAD" /
                          "neighborhood.pca50.json").read_text())["endpoints"]["B"]
    check(code == 0 and code_1a == 0 and mech["B_source"]["PAD"] == "recomputed"
          and abs(mech["B_town_pairs"]["PAD"] - pad_now) < 1e-12 and abs(pad_now - old_pad) > 1e-6
          and status("A2", 1000, "1b")[0] == "complete",
          "after an amendment of town_pairs, stage 1b run before stage 1a recomputes B(PAD) on the new strata (the "
          "stale stage-1a file is not reused): it equals the rerun stage-1a value")
    print(f"     (claims and inputs: {time.time() - t0:.0f} s)")


# ----------------------------------------------------------------------------------------------------------------------
# 5. submit_metatoken_metrics.sh (stand-ins for bsub and bjobs) and the LSF files
# ----------------------------------------------------------------------------------------------------------------------
def fake_lsf(root: Path) -> dict:
    """bsub (logs its arguments and the script's first line, queues '<job name> PEND' for bjobs) and bjobs (the
    status of the jobs named -J; FAKE_BJOBS_FAIL makes it fail)."""
    folder = root / "bin"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "bsub").write_text(
        '#!/bin/bash\n'
        'name=""; args="$*"; while [ $# -gt 0 ]; do case "$1" in -J) name="$2"; shift 2;; *) shift;; esac; done\n'
        '{ echo "ARGS=$args"; echo "PWD=$(pwd)"; echo "STDIN=$(head -1)"; echo "--"; } >> "$FAKE_LSF_LOG"\n'
        'echo "$name PEND" >> "$FAKE_BJOBS"\n'
        'echo "Job <123> is submitted to queue <normal>."\n')
    (folder / "bjobs").write_text(
        '#!/bin/bash\n'
        'if [ -n "$FAKE_BJOBS_FAIL" ]; then echo "LSF is down" >&2; exit 1; fi\n'
        'name=""; while [ $# -gt 0 ]; do case "$1" in -J) name="$2"; shift 2;; *) shift;; esac; done\n'
        'out=$(awk -v n="$name" \'$1 == n {print $2}\' "$FAKE_BJOBS" 2>/dev/null)\n'
        'if [ -n "$out" ]; then echo "$out"; else echo "Job <$name> is not found" >&2; exit 255; fi\n')
    for name in ("bsub", "bjobs"):
        (folder / name).chmod(0o755)
    return {**os.environ, "PATH": f"{folder}:{os.environ['PATH']}", "FAKE_LSF_LOG": str(root / "lsf.log"),
            "FAKE_BJOBS": str(root / "bjobs.txt")}


def test_submit(root: Path, w: World):
    export = root / "export" / "analysis" / "inference"
    export.mkdir(parents=True)
    for name in ("submit_metatoken_metrics.sh", "metatoken_integration_metrics.lsf", "metatoken_integration_metrics.py",
                 "eval_utils.py"):
        shutil.copyfile(HERE / name, export / name)
    env_file = root / "metatoken_integration.env"
    env_file.write_text(f'MI_ROOT="{w.mi_root}"\nREGISTRY_FILE_PATH="{w.registry_path}"\n'
                        f'MANIFEST_FILE_PATHS="{w.manifest}"\nENV_PATH="{sys.prefix}"\n'
                        'CPU_QUEUE="normal"; CPU_GROUP="team361"\n')
    env = fake_lsf(root)

    def submit(stage, *extra, **variables):
        return subprocess.run(["bash", str(export / "submit_metatoken_metrics.sh"), str(env_file), stage, *extra],
                              capture_output=True, text=True, env={**env, **variables})

    proc = submit("a0", DRY_RUN="1")
    check(proc.returncode == 0 and proc.stdout.count(": complete (") == 3 and "0 job(s) to submit (DRY_RUN)"
          in proc.stdout and (root / "export" / "logs" / "inference" / "metatoken_integration").is_dir(),
          "submit a0 (DRY_RUN): the 3 complete A0 runs are skipped; the log folder is created")
    target = w.run("A2", 2000)
    (w.mi_root / "metrics" / target["run_id"] / "complete_1a.json").unlink()
    proc = submit("1a", DRY_RUN="1")
    check(proc.returncode == 0 and f"DRY_RUN: bsub -J mtk_metrics_{target['run_name']}_1a -q normal -G team361"
          in proc.stdout and proc.stdout.count(": complete (") == 5 and "1 job(s) to submit" in proc.stdout,
          "submit 1a (DRY_RUN): a run without its marker is listed with its bsub line; complete runs are skipped")
    proc = submit("1a", FAKE_BJOBS_FAIL="1")
    check(proc.returncode == 1 and "bjobs failed" in proc.stderr, "submit refuses when bjobs fails")
    proc = submit("1a")
    log = (root / "lsf.log").read_text() if (root / "lsf.log").is_file() else ""
    check(proc.returncode == 0 and log.count("ARGS=") == 1 and f"-J mtk_metrics_{target['run_name']}_1a" in log
          and f"RUN_ID={target['run_id']},STAGE=1a" in log and f"MI_ENV_FILE_PATH={env_file}" in log
          and "STDIN=#!/bin/bash" in log and f"PWD={export}" in log,
          "submit 1a: one bsub of the stale run with its job name, environment and the LSF script, from the export")
    proc = submit("1a")
    check(proc.returncode == 0 and "is unfinished: not submitted" in proc.stdout
          and (root / "lsf.log").read_text().count("ARGS=") == 1,
          "submit 1a again: the queued job (bjobs) is not submitted a second time")
    record = w.mi_root / "embeddings" / w.run("A1", 1000)["run_id"] / "h2" / "PAD" / "record.json"
    saved = record.read_bytes()
    record.unlink()
    proc = submit("1a", w.run("A1", 1000)["run_name"], DRY_RUN="1")
    check(proc.returncode == 0 and ": waiting (" in proc.stdout and proc.stdout.count("\n") == 2,
          "submit 1a <run name>: only that run; waiting while one of its embedding records is missing")
    record.write_bytes(saved)
    proc = submit("1a", "no_such_run", DRY_RUN="1")
    check(proc.returncode != 0 and "are not runs of stage 1a" in proc.stderr, "an unknown run name is refused")
    for script in ("submit_metatoken_metrics.sh", "metatoken_integration_metrics.lsf",
                   "metatoken_integration_baselines.lsf"):
        check(subprocess.run(["bash", "-n", str(HERE / script)]).returncode == 0, f"bash -n {script}")
    bsub = {name: re.findall(r"^#BSUB (.+?)\s{2,}#", (HERE / name).read_text(), re.M)
            for name in ("metatoken_integration_metrics.lsf", "metatoken_integration_baselines.lsf")}
    check(bsub["metatoken_integration_metrics.lsf"] == [
        "-G team361", "-J mtk_metrics", "-o ../../logs/inference/metatoken_integration/metrics_%J.out",
        "-e ../../logs/inference/metatoken_integration/metrics_%J.err", "-q normal", "-n 8", "-M 16000",
        '-R "select[mem>16000] rusage[mem=16000] span[hosts=1]"', "-W 4:00"],
          "metatoken_integration_metrics.lsf: farm22 normal, team361, 8 cores, 16000 MB, 4 h, the design's log path")
    check(bsub["metatoken_integration_baselines.lsf"][0] == "-G team361"
          and {"-q normal", "-n 8", "-M 32000", '-R "select[mem>32000] rusage[mem=32000] span[hosts=1]"',
               "-W 4:00"} <= set(bsub["metatoken_integration_baselines.lsf"]),
          "metatoken_integration_baselines.lsf: farm22 normal, team361, 8 cores, 32000 MB, 4 h")


# ----------------------------------------------------------------------------------------------------------------------
# 6. Descriptive baselines on synthetic silver files
# ----------------------------------------------------------------------------------------------------------------------
def write_silver(w: World, cell_set: str, folder: Path) -> dict:
    """One silver h5ad per section: the section's cells plus 40 cells that were not embedded, integer counts over a
    panel of the section's batch (60 genes shared by every panel, plus panel-specific genes), um coordinates. The cell
    set's record gets each file's silver_file, silver_size and silver_mtime, and silver_md5 for cervilla, as
    metatoken_cellsets.silver_for_section records them. The 40 extra cells of the last h2 section share one obs name
    (their cell_ids stay unique), like the repeated obs names anndata warned about in the farm's silver files."""
    import warnings

    import anndata as ad
    import scipy.sparse as sp

    folder.mkdir(parents=True, exist_ok=True)
    rows = w.rows[cell_set]
    tech = GENERATOR[cell_set][1]
    quota = w.registry["cell_sets"][cell_set]["quota_label"]
    shared = [f"ENSG{i:011d}" for i in range(60)]
    record_path = w.mi_root / "cellsets" / cell_set / "split.pkl.json"
    record = json.loads(record_path.read_text())
    repeated_names = repeated_names_section(w) if cell_set == "h2" else None
    paths = {}
    for section, part in rows.groupby("section", sort=False):
        rng = np.random.default_rng(stable_seed("silver", section))
        panel = str(part[tech].iloc[0])
        own = [f"ENSP{stable_seed(panel) % 1000:03d}{i:08d}" for i in range(8)]
        genes = shared + own
        labels = part[quota].astype(str).tolist() + ["unlabelled"] * 40
        ids = part["cell_id"].astype(str).tolist() + [f"{section}_extra_{i}" for i in range(40)]
        names = ids[:len(part)] + [f"{section}_extra"] * 40 if str(section) == repeated_names else ids
        rates = {lab: rng.gamma(2.0, 2.0, len(genes)) for lab in sorted(set(labels))}
        counts = np.stack([rng.poisson(rates[lab]) for lab in labels]).astype(np.float32)
        xy = np.concatenate([part[["x_um", "y_um"]].to_numpy(), rng.uniform(0, 2000, (40, 2))])
        key = "spatial_um" if cell_set == "cervilla" else "spatial"
        path = folder / f"{section}.h5ad"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)      # anndata: obs names not unique (repeated_names)
            adata = ad.AnnData(X=sp.csr_matrix(counts), obs=pd.DataFrame({"cell_id": ids}, index=names),
                               var=pd.DataFrame(index=genes), obsm={key: xy})
            adata.write_h5ad(path)
        paths[section] = str(path)
        record["sections"].setdefault(section, {})["silver_file"] = str(path)
        record_silver_identity(record, section, md5=cell_set == "cervilla")
    record_path.write_text(json.dumps(record, indent=1) + "\n")
    return paths


def repeated_names_section(w: World) -> str:
    """The h2 section whose silver file repeats obs names (write_silver)."""
    return sorted(w.rows["h2"]["section"].astype(str).unique())[-1]


def record_silver_identity(record: dict, section, md5: bool):
    """silver_size, silver_mtime (int seconds) and silver_md5 (None without md5) of a section's silver_file, as the
    cell-set builder records them."""
    entry = record["sections"][section]
    stat = os.stat(entry["silver_file"])
    entry.update(silver_size=int(stat.st_size), silver_mtime=int(stat.st_mtime),
                 silver_md5=hashlib.md5(Path(entry["silver_file"]).read_bytes()).hexdigest() if md5 else None)


def tree_state(*folders) -> dict:
    """path -> (size, mtime_ns) of every file below the folders (a run that writes nothing leaves it as it was)."""
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for folder in folders
            for p in sorted(Path(folder).rglob("*")) if p.is_file()}


def test_baselines(root: Path, w: World):
    import warnings

    import anndata as ad
    import metatoken_integration_baselines as mib
    import metatoken_integration_metrics as mim

    for cell_set in ("h2", "cervilla"):
        write_silver(w, cell_set, root / "silver" / cell_set)
    argv = ["--registry", str(w.registry_path), "--mi_root", str(w.mi_root)]
    code, out, err = in_process(mib.main, argv)
    folder = w.mi_root / "baselines"
    results = {(c, b): json.loads((folder / c / f"{b}.json").read_text()) for c in ("cervilla_cosmx_vs_mt",
                                                                                 "h2_5k_vs_256")
               for b in mib.BASELINES if (folder / c / f"{b}.json").is_file()}
    metric = json.loads((w.mi_root / "metrics" / w.run("A0", 1000)["run_id"] / "h2_5k_vs_256" / "NONE" /
                         "neighborhood.pca50.json").read_text())
    pca = results.get(("h2_5k_vs_256", "pca_expr"), {})
    check(code == 0 and len(results) == 6 and pca.get("genes", {}).get("n") == 60
          and pca.get("scored_cells_sha256") == metric["scored_cells_sha256"]
          and pca.get("strata_sha256") == metric["strata_sha256"]
          and all(0 <= results[(c, b)]["endpoints"]["B"] <= 2 for c, b in results if b != "harmony_expr")
          and results[("h2_5k_vs_256", "pca_expr_nn10")]["endpoints"]["F"] >= 0,
          "baselines: pca_expr and its spatial 10-NN mean on the 60 genes shared by the panels, scored with B and F on "
          "the metric job's cells and strata (default: the primary contrasts)")
    harmony = results.get(("h2_5k_vs_256", "harmony_expr"), {})
    if mim.harmonypy_available():
        check(harmony.get("endpoints") is not None, "baselines: harmony_expr scored (harmonypy installed)")
    else:
        check(harmony.get("skipped") == "harmonypy is not installed" and harmony.get("endpoints") is None,
              "baselines: harmony_expr skipped with a note without harmonypy (descriptive)")

    # The input checks: silver identity against the cell set's record, cell_id uniqueness, and what the outputs record
    records = {c: w.mi_root / "cellsets" / c / "split.pkl.json" for c in ("h2", "cervilla")}
    recorded = {c: json.loads(records[c].read_text())["sections"] for c in records}
    contrasts = {"h2_5k_vs_256": ("h2", ["size", "mtime"]),
                 "cervilla_cosmx_vs_mt": ("cervilla", ["size", "mtime", "md5"])}
    files = {cid: results[(cid, "pca_expr")]["silver_files"] for cid in contrasts}
    identity_ok = all(
        results[(cid, b)]["silver_identity"]["sections"] == {
            s: {"size": recorded[cs][s]["silver_size"], "mtime": recorded[cs][s]["silver_mtime"],
                "md5": recorded[cs][s]["silver_md5"], "compared": compared} for s in files[cid]}
        and "split.pkl.json" in results[(cid, b)]["silver_identity"]["against"]
        for cid, (cs, compared) in contrasts.items() for b in mib.BASELINES)
    uniqueness = {cid: results[(cid, "pca_expr")]["cell_id_uniqueness"] for cid in contrasts}
    uniqueness_ok = all(u["unique"] is True and set(u["sections"]) == set(files[cid])
                        and u["n_scored_cells"] == sum(u["sections"].values()) == results[(cid, "pca_expr")]["n_cells"]
                        for cid, u in uniqueness.items())
    said = [f"{cid}: inputs checked: {len(files[cid])} silver files as the cell set recorded them (size and mtime; md5 "
            f"for {len(files[cid]) if cs == 'cervilla' else 0} of them); the cell_ids of the "
            f"{uniqueness[cid]['n_scored_cells']} scored cells occur once each in their section's silver file"
            for cid, (cs, _) in contrasts.items()]
    check(identity_ok and uniqueness_ok and all(line in out for line in said) and min(map(len, files.values())) >= 2,
          "baselines check every silver file against the cell set's record (size and mtime; md5 where recorded, i.e. "
          "cervilla) and the uniqueness of the scored cells' cell_ids, print what they checked and record both in "
          "every output (silver_identity, cell_id_uniqueness)")
    repeated = repeated_names_section(w)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        adata = ad.read_h5ad(files["h2_5k_vs_256"][repeated], backed="r")
        names_unique, ids_unique = adata.obs_names.is_unique, adata.obs["cell_id"].is_unique
        adata.file.close()
    check(repeated in files["h2_5k_vs_256"] and not names_unique and ids_unique
          and any("not unique" in str(item.message) for item in caught),
          "baselines read a silver file whose obs names repeat (anndata warns, as in the step-12 log) by its unique "
          "cell_ids: not refused, scored above")
    state = tree_state(w.mi_root / "baselines", w.mi_root / "cellsets", root / "silver")
    code, out, err = in_process(mib.main, argv)
    check(code == 0 and all(line in out for line in said)
          and out.count("baselines exist (--overwrite recomputes them)") == 2 and "wrote " not in out
          and tree_state(w.mi_root / "baselines", w.mi_root / "cellsets", root / "silver") == state,
          "baselines rerun on existing outputs: the input checks run read-only and print what they checked, the "
          "outputs are kept and nothing is written")

    kept = tree_state(folder)
    h2_args = argv + ["--contrasts", "h2_5k_vs_256"]
    section = sorted(files["h2_5k_vs_256"])[0]
    path_s = files["h2_5k_vs_256"][section]
    path, rec = Path(path_s), recorded["h2"][section]
    stat = path.stat()
    head = f"REFUSED: h2_5k_vs_256: the silver file of section {section} is not the one the cell set was built from: "
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 60 * 10 ** 9))
    moved = int(path.stat().st_mtime)
    code, out, err = in_process(mib.main, h2_args)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    check(code == 2 and f"{head}{path_s}: mtime {moved} (" in err and f"(recorded {rec['silver_mtime']} (" in err
          and "Refused contrasts: h2_5k_vs_256; baselines done (written or kept) for: none" in err
          and "(size as recorded)" in err and "inputs checked" not in out and "baselines exist" not in out
          and tree_state(folder) == kept,
          "baselines refuse a silver file whose mtime is not the cell set's record (section, file and both values "
          "named), also when the baselines exist: the checks run before the outputs are kept; nothing is written")
    with open(path, "ab") as file:
        file.write(b"\0" * 16)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    code, out, err = in_process(mib.main, h2_args)
    with open(path, "r+b") as file:
        file.truncate(stat.st_size)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    check(code == 2 and f"{head}{path_s}: size {stat.st_size + 16} bytes (recorded {rec['silver_size']} bytes) "
          "(mtime as recorded)" in err and tree_state(folder) == kept,
          "baselines refuse a silver file whose size is not the cell set's record (same mtime)")
    cv_section = sorted(files["cervilla_cosmx_vs_mt"])[0]
    cv_path_s = files["cervilla_cosmx_vs_mt"][cv_section]
    cv_path, cv_rec = Path(cv_path_s), recorded["cervilla"][cv_section]
    cv_stat = cv_path.stat()
    data = bytearray(cv_path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    cv_path.write_bytes(bytes(data))
    os.utime(cv_path, ns=(cv_stat.st_atime_ns, cv_stat.st_mtime_ns))
    changed_md5 = hashlib.md5(bytes(data)).hexdigest()
    code, out, err = in_process(mib.main, argv + ["--contrasts", "cervilla_cosmx_vs_mt"])
    data[len(data) // 2] ^= 0xFF
    cv_path.write_bytes(bytes(data))
    os.utime(cv_path, ns=(cv_stat.st_atime_ns, cv_stat.st_mtime_ns))
    check(code == 2 and "REFUSED: cervilla_cosmx_vs_mt: the silver file of section "
          f"{cv_section} is not the one the cell set was built from: {cv_path_s}: md5 {changed_md5} (recorded "
          f"{cv_rec['silver_md5']}) (size and mtime as recorded)" in err
          and hashlib.md5(cv_path.read_bytes()).hexdigest() == cv_rec["silver_md5"] and tree_state(folder) == kept,
          "baselines refuse a cervilla silver file whose md5 is not the cell set's record (same size and mtime)")
    chunk = cv_path.stat().st_size // 3 + 1                        # three reads, the last one shorter
    check(mib.file_md5(cv_path, chunk=chunk) == mib.file_md5(cv_path) == hashlib.md5(cv_path.read_bytes()).hexdigest()
          == cv_rec["silver_md5"],
          "baselines: file_md5 reads a silver file in chunks (three chunks give the md5 of the whole file, as the cell "
          "set recorded it)")
    text = records["h2"].read_text()
    broken = json.loads(text)
    del broken["sections"][section]["silver_mtime"]
    records["h2"].write_text(json.dumps(broken, indent=1) + "\n")
    code, out, err = in_process(mib.main, h2_args)
    records["h2"].write_text(text)
    check(code == 2 and f"REFUSED: h2_5k_vs_256: the cell set's record of section {section} has no silver_mtime, so "
          f"its silver file {path_s} cannot be checked" in err and tree_state(folder) == kept,
          "baselines refuse a cell-set record without silver_size or silver_mtime (nothing to check the file against)")
    registry = mim.load_registry(w.registry_path)
    h2_record = mim.cellset_record(w.mi_root, "h2")
    rows = mim.load_rows(w.mi_root, "h2", h2_record)
    obs, _, scored = mim.contrast_cells(registry["contrasts"]["h2_5k_vs_256"], rows)
    scored_id = str(rows.loc[scored[obs.loc[scored, "section"].astype(str).to_numpy() == section], "cell_id"].iloc[0])
    backup = path.with_name(path.name + ".orig")
    shutil.copy2(path, backup)
    adata = ad.read_h5ad(path)
    ids = adata.obs["cell_id"].astype(str).to_numpy().copy()
    ids[-1] = scored_id                                       # an extra cell now carries a scored cell's cell_id
    adata.obs["cell_id"] = ids
    adata.write_h5ad(path)
    record_silver_identity(h2_record, section, md5=False)      # the record of the changed file: identity passes
    records["h2"].write_text(json.dumps(h2_record, indent=1) + "\n")
    code, out, err = in_process(mib.main, h2_args)
    os.replace(backup, path)
    records["h2"].write_text(text)
    check(code == 2 and f"REFUSED: h2_5k_vs_256: 1 scored cells of {section} have a cell_id that occurs more than once "
          f"in {path_s} (e.g. {scored_id}, 2 times): the cell cannot be found by its cell_id" in err
          and "baselines exist" not in out and tree_state(folder) == kept
          and int(path.stat().st_mtime) == rec["silver_mtime"] and path.stat().st_size == rec["silver_size"],
          "baselines refuse a scored cell whose cell_id occurs twice in its section's silver file (the lookup would "
          "take one row silently), also when the baselines exist; nothing is written")

    silver = Path(json.loads(records["h2"].read_text())["sections"]["1000_batch0"]["silver_file"])
    adata = ad.read_h5ad(silver)
    adata.obsm["spatial"] = adata.obsm["spatial"] + 5.0
    adata.write_h5ad(silver)
    h2_record = json.loads(records["h2"].read_text())
    record_silver_identity(h2_record, "1000_batch0", md5=False)   # a file the record names, other coordinates
    records["h2"].write_text(json.dumps(h2_record, indent=1) + "\n")
    shutil.rmtree(folder / "cervilla_cosmx_vs_mt")
    code, out, err = in_process(mib.main, ["--registry", str(w.registry_path), "--mi_root", str(w.mi_root),
                                           "--contrasts", "h2_5k_vs_256", "cervilla_cosmx_vs_mt", "--overwrite"])
    check(code == 2 and "REFUSED: h2_5k_vs_256: silver coordinates differ" in err
          and all((folder / "cervilla_cosmx_vs_mt" / f"{b}.json").is_file() for b in mib.BASELINES)
          and "Refused contrasts: h2_5k_vs_256; baselines done (written or kept) for: cervilla_cosmx_vs_mt" in err,
          "baselines refuse silver files whose coordinates are not the rows' (another file than the cell set's); the "
          "refused contrast does not stop the next one (cervilla written after h2 was refused; exit 2)")
    code, out, err = in_process(mib.main, ["--registry", str(w.registry_path), "--mi_root", str(w.mi_root),
                                           "--contrasts", "h2_5k_vs_256", "--overwrite"])
    check(code == 2 and "Refused contrasts: h2_5k_vs_256; baselines done (written or kept) for: none" in err
          and "were written" not in err,
          "baselines whose every contrast is refused end with 'done ... for: none' (exit 2)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scratch", default=None,
                        help="Folder in which a new temporary folder is made (default: the system temporary folder).")
    cli = parser.parse_args()
    if cli.scratch:
        Path(cli.scratch).mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="test_metatoken_metrics_", dir=cli.scratch)).resolve()
    t0 = time.time()
    test_lisi_shift_invariance()
    test_composition_shift_is_not_a_batch_effect()
    test_offset_monotone_and_mean_vs_median()
    test_multi_section_reference_group()
    test_controls_and_correction()
    test_controls_through_the_registered_rule()
    test_offset_control_at_the_floor()
    test_pseudo_batch_reference()
    test_mechanism_readouts()
    test_decision_rule_examples()
    test_selection_keys(root)
    test_nested_selection()
    world = test_end_to_end(root)
    test_summary_scenarios(root)
    test_registration_pins(root)
    test_claims_and_inputs(root)
    test_submit(root / "submit", world)
    test_baselines(root, world)
    print(f"\nAll {N_PASS} checks passed. ({time.time() - t0:.0f} s; files in {root})")


if __name__ == "__main__":
    main()
