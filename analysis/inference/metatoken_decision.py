"""
Registered decision rule of the metatoken integration test, imported by summarize_metatoken_integration.py (the
verdicts) and by the operating-characteristics simulation metatoken_oc_sim.py (which therefore runs the summary's very
code). The commit that adds this file, made before any token arm is read, is part of the registration R0
(metatoken_testbeds/registry.yaml); its constants change only in a registration commit made before reading.

Two claims, each decided by ONE primary test (critique issue 3); every other contrast is secondary and descriptive:
- Claim X (cross-assay, the paper's): contrast cervilla_cosmx_vs_mt, Cervilla CosMx 1K vs Xenium Multi-Tissue 377
  (batch = platform, unit = tumour, stratum = unit x the registered marker class cell_class).
- Claim P (within Xenium, cross-panel): contrast h2_5k_vs_256, xhs1000 Prime 5K vs xhs1009 256-gene, donor-matched
  (batch = panel, unit = donor BK18/20/21/27, stratum = unit x niche_type).
Primary contrast C2 = metatoken_dropout PAD - no_metatk NONE, seed-paired. Endpoint B (stratified, balanced, MEAN
per-cell LISI scaled (LISI-1)/(n_batches-1), divided by its within-stratum permutation mean) on neighborhood_emb_layer_3
in the arm's own PCA-50 space (metatoken_metrics_core.py). Guard F (cross-batch kNN label transfer macro-F1, both
directions), required only to be "not HURTS" for YES and NO EFFECT.

Everything here is numpy + scipy.stats; the verdict function is vectorised over leading axes, so that the simulation
runs the very code the summary runs. Inputs are per-seed values in the order of the registered seed list
(REGISTERED_SEEDS for the arms A0 / A2, registry runs.base_seeds for the base arm A1). A missing or extra seed is an
error, never a silent drop.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

# ----------------------------------------------------------------------------------------------------------------------
# Registered constants (change only in a new registration commit made before any token arm is read)
# ----------------------------------------------------------------------------------------------------------------------
REGISTERED_SEEDS = (1000, 2000, 3000)   # (1000, 2000, 3000, 4000, 5000) only by a registration commit before reading
ALPHA_DIRECTIONAL = 0.05                # HELPS / HURTS / OVER-MIXING: two-sided 95 % t-interval excludes 0
ALPHA_EQUIVALENCE = 0.05                # NO EFFECT: TOST, i.e. the 90 % t-interval lies inside (-dB, +dB)
SESOI_B_FLOOR = 0.02                    # dB = max(SESOI_B_FLOOR, SESOI_B_FRACTION * G)
SESOI_B_FRACTION = 0.2                  # G = mean over the A0 seeds of B(Harmony(PCA50(A0))) - B(PCA50(A0))
HARMONY_GAP_MIN = 0.05                  # G < this: UNTESTABLE (only harm can be called)
GUARD_F_FLOOR = 0.02                    # dF = max(GUARD_F_FLOOR, GUARD_F_SD_MULTIPLIER * s_p(F))
GUARD_F_SD_MULTIPLIER = 2.5             # s_p(F): SD pooled over the in-distribution arms A0 NONE and A2 PAD
# Sign rule of every directional call: every seed-paired difference in the call's direction for n <= 4 seeds; at most
# one discordant seed for n >= 5 (metatoken_oc_sim.py: "all of 5" costs ~8 points of power and buys nothing under H0).
SIGN_RULE_MAX_DISCORDANT = {3: 0, 4: 0, 5: 1, 6: 1, 7: 1}
# Seed-count gate, decided on the A0 seeds only (before any token arm is read): if dB < POWER_GATE_RATIO * SD(B over
# the A0 seeds), NO EFFECT is out of reach at 3 seeds -> register seeds 4000/5000 for no_metatk and
# metatoken_dropout before reading any arm (metatoken_oc_sim.py, section 5).
POWER_GATE_RATIO = 2.5
# Primary interval: SD pooled over the two in-distribution arms of the contrast, df = 2(n - 1), SE = s_p sqrt(2/n)
# (for equal n this SE is exact whatever the two variances; only the df assume equality). Secondary contrasts
# (C1 = A1 PAD - A0, C3 = A1 REF - A0, A1 PAD - A1 REF, MATCH - REF, OWN - REF, ...) use the paired interval
# (SD of the n seed-paired differences, df n - 1) and the testbed's dF from the primary arms.
PRIMARY_INTERVAL = "pooled"
SECONDARY_INTERVAL = "paired"
# "testbed" is the registry's primary contrast id of the claim (claims.<claim>.primary_contrast)
PRIMARY = {
    "X": {"testbed": "cervilla_cosmx_vs_mt", "contrast": "C2", "arm": ("metatoken_dropout", "PAD"),
          "reference": ("no_metatk", "NONE"), "endpoint": "B", "guard": "F", "embedding": "neighborhood_emb_layer_3",
          "space": "pca50"},
    "P": {"testbed": "h2_5k_vs_256", "contrast": "C2",
          "arm": ("metatoken_dropout", "PAD"), "reference": ("no_metatk", "NONE"), "endpoint": "B", "guard": "F",
          "embedding": "neighborhood_emb_layer_3", "space": "pca50"},
}
# A primary contrast with fewer qualifying units (tumours / donors with at least one balanced stratum) is UNTESTABLE
MIN_UNITS_PRIMARY = 2
# Offset control at the anchor's B floor (offset_control_at_floor): B >= 0, so the offset added to an anchor space whose
# mean B is at most dB cannot fall by dB, and the control cannot pass by construction. It is then waived for a verdict
# that makes no B call (these); a B call (HURTS_BATCH, HURTS_BOTH) still needs it and stays INVALID
OFFSET_FLOOR_WAIVABLE = ("UNTESTABLE", "HURTS_BIOLOGY")
# Mechanism (within-model, secondary): absolute INERT threshold on the median leverage ||e_m1 - e_m2|| / d15(e_m2)
LEVERAGE_INERT_MAX = 0.10
# Token-effect following (metatoken_metrics_core.following: share of the own token's effect e_OWN - e_REF that moves
# with the token under SWAP; independent of the size of the panel effect): "follows" if >= FOLLOWING_MIN in every seed
FOLLOWING_MIN = 0.5
# Within-model call of NMI_within for the padding cost (A1 PAD - A1 REF): 'down' at this threshold triggers the
# separate statement of the summary (padded inference of a pad-0 token is out of distribution)
NMI_WITHIN_MODEL_THRESHOLD = 0.02

VERDICTS = ("HELPS", "HELPS_GUARD_INCONCLUSIVE", "OVER_MIXING", "HURTS_BATCH", "HURTS_BIOLOGY", "HURTS_BOTH",
            "NO_EFFECT", "INCONCLUSIVE", "UNTESTABLE", "INVALID")
CODE = {name: i for i, name in enumerate(VERDICTS)}
DIRECTIONAL = ("HELPS", "HELPS_GUARD_INCONCLUSIVE", "OVER_MIXING", "HURTS_BATCH", "HURTS_BIOLOGY", "HURTS_BOTH")
CLAIM_ANSWER = {
    "HELPS": "YES",
    "HELPS_GUARD_INCONCLUSIVE": "YES (transfer guard inconclusive: not HURTS, not shown non-inferior)",
    "OVER_MIXING": "NO - more mixing at a shown loss of cross-batch label transfer (over-mixing)",
    "HURTS_BATCH": "NO - the token arm integrates worse",
    "HURTS_BIOLOGY": "NO - the token arm loses cross-batch label transfer",
    "HURTS_BOTH": "NO - the token arm integrates worse and loses label transfer",
    "NO_EFFECT": "NO EFFECT - equivalent to no token within the SESOI (TOST)",
    "INCONCLUSIVE": "INCONCLUSIVE at the registered seeds",
    "UNTESTABLE": "UNTESTABLE - Harmony gap G < 0.05 (no correctable batch effect); no harm shown",
    "INVALID": "INVALID - a registered precondition failed",
}
# The answer of a HELPS that a failed noise control downgrades to HELPS_GUARD_INCONCLUSIVE (apply_preconditions): F was
# shown non-inferior, but the guard missed noise-made mixing, so that is no evidence that label transfer is kept
GUARD_INSENSITIVE_ANSWER = ("YES (transfer guard insensitive: non-inferior, but its noise control failed, so this does "
                            "not show that label transfer is kept)")
CLAIM_CLASS = {"HELPS": "YES", "HELPS_GUARD_INCONCLUSIVE": "YES", "OVER_MIXING": "NO", "HURTS_BATCH": "NO",
               "HURTS_BIOLOGY": "NO", "HURTS_BOTH": "NO", "NO_EFFECT": "NO_EFFECT", "INCONCLUSIVE": "INCONCLUSIVE",
               "UNTESTABLE": "UNTESTABLE", "INVALID": "INVALID"}


# ----------------------------------------------------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------------------------------------------------
def sesoi_b(harmony_gap: float) -> float:
    """dB = max(0.02, 0.2 G) on the B scale (G: Harmony gap of the testbed, mean over the A0 seeds)."""
    return float(max(SESOI_B_FLOOR, SESOI_B_FRACTION * float(harmony_gap)))


def testable(harmony_gap) -> np.ndarray:
    """A testbed can give HELPS / NO EFFECT only if Harmony closes at least HARMONY_GAP_MIN of B on A0."""
    return np.asarray(harmony_gap, float) >= HARMONY_GAP_MIN


def max_discordant(n: int) -> int:
    if n not in SIGN_RULE_MAX_DISCORDANT:
        raise ValueError(f"no registered sign rule for {n} seeds")
    return SIGN_RULE_MAX_DISCORDANT[n]


def check_seeds(seeds, registered=REGISTERED_SEEDS) -> tuple:
    """The seeds of a contrast must be exactly the registered list, in order (no silent drop, no extra seed).
    `registered`: REGISTERED_SEEDS for contrasts of the arms A0 / A2, registry runs.base_seeds for those of A1."""
    seeds = tuple(int(s) for s in seeds)
    registered = tuple(int(s) for s in registered)
    if seeds != registered:
        raise ValueError(f"seeds {seeds} are not the registered list {registered}: a missing run is an error "
                         f"(rerun it), an extra seed needs a registration commit made before any arm is read")
    return seeds


def pooled_sd(*groups, axis=-1):
    """SD pooled over groups of seed values (each (..., n)): sqrt(sum SS / sum (n_g - 1)), and its df."""
    groups = [np.asarray(g, float) for g in groups]
    ss = sum(((g - g.mean(axis, keepdims=True)) ** 2).sum(axis) for g in groups)
    df = sum(g.shape[axis] - 1 for g in groups)
    return np.sqrt(ss / df), df


def spread(arm, ref, interval: str):
    """
    SE of the mean seed-paired difference and its df. arm, ref: (..., n), seed-paired in the last axis.
    pooled: s_p^2 = (SS(arm) + SS(ref)) / (2 (n - 1)), SE = s_p sqrt(2 / n), df = 2 (n - 1).
    paired: s_d = SD(arm - ref, ddof 1), SE = s_d / sqrt(n), df = n - 1.
    Returns (s, se, df) with s the pooled SD (pooled) or the SD of the differences (paired).
    """
    arm, ref = np.asarray(arm, float), np.asarray(ref, float)
    n = arm.shape[-1]
    if ref.shape != arm.shape or n < 2:
        raise ValueError(f"seed-paired arrays of equal shape with >= 2 seeds expected, got {arm.shape}, {ref.shape}")
    if interval == "pooled":
        s, df = pooled_sd(arm, ref)
        return s, s * np.sqrt(2.0 / n), df
    if interval == "paired":
        s = (arm - ref).std(-1, ddof=1)
        return s, s / np.sqrt(n), n - 1
    raise ValueError(interval)


def t_quantile(p: float, df: int) -> float:
    return float(stats.t.ppf(p, df))


def guard_margin_f(F_a0, F_a2, floor=GUARD_F_FLOOR, multiplier=GUARD_F_SD_MULTIPLIER):
    """dF of a testbed: max(0.02, 2.5 s_p(F)), s_p pooled over the in-distribution arms A0 NONE and A2 PAD."""
    s, _ = pooled_sd(F_a0, F_a2)
    return np.maximum(floor, multiplier * s)


# ----------------------------------------------------------------------------------------------------------------------
# Verdict of one contrast on one testbed (vectorised over leading axes)
# ----------------------------------------------------------------------------------------------------------------------
def contrast_verdicts(B_arm, B_ref, F_arm, F_ref, delta_B, is_testable=True, interval=PRIMARY_INTERVAL,
                      delta_F=None, guard_floor=GUARD_F_FLOOR, guard_mult=GUARD_F_SD_MULTIPLIER, n_discordant=None):
    """
    Verdict codes (CODE / VERDICTS) for arrays of shape (..., n): B and F of the arm and of the reference per seed
    (seed-paired in the last axis). delta_B: SESOI of B (scalar or broadcastable to (...)); is_testable: G >= 0.05.
    delta_F: the testbed's guard margin; None (primary) = max(guard_floor, guard_mult * s_p(F)) from the two arms.
    Returns (codes, details).

    B_up   : mean dB >= delta_B, lower 95 % bound > 0, sign rule (> 0)
    B_down : mean dB <= -delta_B, upper 95 % bound < 0, sign rule (< 0)
    F_down : mean dF <= -delta_F, upper 95 % bound < 0, sign rule (< 0)               ["harm shown"]
    F_ni   : lower 90 % bound of dF > -delta_F                                          [non-inferior]
    B_equiv: 90 % interval of dB inside (-delta_B, +delta_B)                            [TOST]
    Precedence: not testable -> HURTS_* if harm shown else UNTESTABLE; B_up & F_down -> OVER_MIXING; B_up ->
    HELPS (F_ni) or HELPS_GUARD_INCONCLUSIVE; B_down / F_down -> HURTS_BATCH / HURTS_BIOLOGY / HURTS_BOTH;
    B_equiv -> NO_EFFECT; else INCONCLUSIVE.
    """
    B_arm, B_ref, F_arm, F_ref = (np.asarray(x, float) for x in (B_arm, B_ref, F_arm, F_ref))
    n = B_arm.shape[-1]
    k = max_discordant(n) if n_discordant is None else n_discordant
    dB, dF = B_arm - B_ref, F_arm - F_ref
    _, seB, dfB = spread(B_arm, B_ref, interval)
    _, seF, dfF = spread(F_arm, F_ref, interval)
    if delta_F is None:
        delta_F = guard_margin_f(F_ref, F_arm, guard_floor, guard_mult)
    delta_F = np.asarray(delta_F, float)
    delta_B = np.asarray(delta_B, float)
    mB, mF = dB.mean(-1), dF.mean(-1)
    t975B, t95B = t_quantile(1 - ALPHA_DIRECTIONAL / 2, dfB), t_quantile(1 - ALPHA_EQUIVALENCE, dfB)
    t975F, t95F = t_quantile(1 - ALPHA_DIRECTIONAL / 2, dfF), t_quantile(1 - ALPHA_EQUIVALENCE, dfF)
    posB = (dB > 0).sum(-1) >= n - k
    negB = (dB < 0).sum(-1) >= n - k
    negF = (dF < 0).sum(-1) >= n - k
    B_up = (mB >= delta_B) & (mB - t975B * seB > 0) & posB
    B_down = (mB <= -delta_B) & (mB + t975B * seB < 0) & negB
    F_down = (mF <= -delta_F) & (mF + t975F * seF < 0) & negF
    F_ni = (mF - t95F * seF) > -delta_F
    B_equiv = ((mB - t95B * seB) > -delta_B) & ((mB + t95B * seB) < delta_B)
    is_testable = np.broadcast_to(np.asarray(is_testable, bool), mB.shape)

    codes = np.full(mB.shape, CODE["INCONCLUSIVE"], dtype=np.int8)
    codes[B_equiv] = CODE["NO_EFFECT"]
    codes[B_down & ~F_down] = CODE["HURTS_BATCH"]
    codes[F_down & ~B_down] = CODE["HURTS_BIOLOGY"]
    codes[F_down & B_down] = CODE["HURTS_BOTH"]
    codes[B_up & ~F_down & ~F_ni] = CODE["HELPS_GUARD_INCONCLUSIVE"]
    codes[B_up & ~F_down & F_ni] = CODE["HELPS"]
    # Not testable: only HURTS_* can be called, so B up with F down stays HURTS_BIOLOGY there
    codes[B_up & F_down & is_testable] = CODE["OVER_MIXING"]
    harm = B_down | F_down
    codes[~is_testable & ~harm] = CODE["UNTESTABLE"]
    details = dict(n=n, df_B=dfB, df_F=dfF, mean_dB=mB, se_dB=seB, ci95_dB=(mB - t975B * seB, mB + t975B * seB),
                   ci90_dB=(mB - t95B * seB, mB + t95B * seB), mean_dF=mF, se_dF=seF,
                   ci95_dF=(mF - t975F * seF, mF + t975F * seF), ci90_dF=(mF - t95F * seF, mF + t95F * seF),
                   delta_B=delta_B, delta_F=delta_F, n_pos_B=(dB > 0).sum(-1), n_neg_F=(dF < 0).sum(-1),
                   B_up=B_up, B_down=B_down, F_down=F_down, F_noninferior=F_ni, B_equivalent=B_equiv)
    return codes, details


def _scalar(value):
    if isinstance(value, tuple):
        return tuple(_scalar(v) for v in value)
    value = np.asarray(value)
    return value.ravel()[0].item() if value.size else None


def contrast_verdict(B_arm, B_ref, F_arm, F_ref, harmony_gap, interval=PRIMARY_INTERVAL, delta_F=None,
                     preconditions_ok=True, seeds=None, registered=REGISTERED_SEEDS, enough_units=True):
    """
    One contrast x testbed: per-seed lists in registered seed order -> verdict record (JSON-able). seeds: the seed
    list of the values (checked against `registered`: REGISTERED_SEEDS, or registry runs.base_seeds for contrasts of
    the base arm A1). delta_F: None for the primary contrast (margin from its two arms); for a secondary contrast pass
    the testbed's margin from the arms A0 NONE and A2 PAD (guard_margin_f(F_A0, F_A2)). enough_units: False for a
    primary contrast with fewer than MIN_UNITS_PRIMARY qualifying units, which is then not testable (like G < 0.05:
    only harm can be called).
    """
    if seeds is not None:
        check_seeds(seeds, registered)
    if not preconditions_ok:
        return {"verdict": "INVALID", "answer": CLAIM_ANSWER["INVALID"],
                "reason": "a registered precondition failed (controls / hook / NMI checks)"}
    arrays = [np.asarray(x, float)[None, :] for x in (B_arm, B_ref, F_arm, F_ref)]
    if not np.all([np.isfinite(a).all() for a in arrays]):
        return {"verdict": "INVALID", "answer": CLAIM_ANSWER["INVALID"], "reason": "non-finite endpoint"}
    d_B = sesoi_b(harmony_gap)
    is_testable = bool(testable(harmony_gap)) and bool(enough_units)
    codes, det = contrast_verdicts(*arrays, d_B, is_testable, interval, delta_F=delta_F)
    verdict = VERDICTS[int(codes[0])]
    out = {"verdict": verdict, "answer": CLAIM_ANSWER[verdict], "harmony_gap": float(harmony_gap), "interval": interval,
           "testable": is_testable, "enough_units": bool(enough_units),
           "per_seed_dB": (arrays[0] - arrays[1])[0].tolist(), "per_seed_dF": (arrays[2] - arrays[3])[0].tolist()}
    if verdict == "UNTESTABLE" and not enough_units:
        out["answer"] = (f"UNTESTABLE - fewer than {MIN_UNITS_PRIMARY} units with a qualifying stratum; "
                         "no harm shown")
    out.update({key: _scalar(value) for key, value in det.items()})
    # the paired 2-df interval is always reported next to the pooled one (critique issue 3)
    if interval == "pooled":
        _, det_p = contrast_verdicts(*arrays, d_B, is_testable, "paired", delta_F=det["delta_F"])
        out["paired_ci95_dB"] = _scalar(det_p["ci95_dB"])
        out["paired_ci90_dB"] = _scalar(det_p["ci90_dB"])
        out["verdict_with_paired_interval"] = VERDICTS[int(contrast_verdicts(
            *arrays, d_B, is_testable, "paired", delta_F=det["delta_F"])[0][0])]
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Claim level
# ----------------------------------------------------------------------------------------------------------------------
def claim_verdict(claim: str, primary: dict, secondary: dict | None = None) -> dict:
    """
    The answer to claim X or P is the primary test's verdict alone. Secondary verdicts (C1, C3, xhs1022 groups,
    Multi-Tissue vs 5K, ...) are attached as descriptive flags; a secondary directional call opposite to the primary
    one is flagged ("secondary_disagreement"), never used to change the answer.
    """
    verdict = primary["verdict"]
    flags = []
    for name, record in (secondary or {}).items():
        v = record.get("verdict")
        if v is None:
            continue
        if CLAIM_CLASS.get(verdict) == "YES" and CLAIM_CLASS.get(v) == "NO":
            flags.append(f"secondary_disagreement:{name}={v}")
        if CLAIM_CLASS.get(verdict) == "NO" and CLAIM_CLASS.get(v) == "YES":
            flags.append(f"secondary_disagreement:{name}={v}")
    if primary.get("verdict_with_paired_interval") not in (None, verdict):
        flags.append(f"paired_interval_gives:{primary['verdict_with_paired_interval']}")
    return {"claim": claim, "primary": PRIMARY.get(claim), "verdict": verdict, "class": CLAIM_CLASS[verdict],
            "answer": CLAIM_ANSWER[verdict], "flags": sorted(set(flags))}


# ----------------------------------------------------------------------------------------------------------------------
# Preconditions (checked on A0 and the controls before any token arm is read)
# ----------------------------------------------------------------------------------------------------------------------
def seed_count_gate(B_a0, harmony_gap) -> dict:
    """
    Registered seed-count gate (A0 only): extend to seeds 4000/5000 (no_metatk and metatoken_dropout) if
    dB < POWER_GATE_RATIO * SD(B over the A0 seeds). Decided and committed before any token arm is read.
    """
    B_a0 = np.asarray(B_a0, float)
    s = float(B_a0.std(ddof=1))
    d_B = sesoi_b(harmony_gap)
    return {"delta_B": d_B, "sd_B_a0": s, "ratio": d_B / s if s > 0 else np.inf,
            "extend_to_5_seeds": bool(d_B < POWER_GATE_RATIO * s)}


def family_seed_gate(gates: dict) -> dict:
    """Seeds are shared by the testbeds: extend both claims to 5 seeds if EITHER primary testbed's gate fires."""
    return {"extend_to_5_seeds": any(g["extend_to_5_seeds"] for g in gates.values()), "per_testbed": gates}


def apply_preconditions(record: dict, offset_ok: bool, noise_ok: bool, hook_ok: bool = True,
                        nmi_above_random: bool = True, anchor_at_floor: bool = False) -> dict:
    """
    Registered effect of the preconditions on a contrast's verdict record (contrast_verdict output):
    - offset control fails (B does not register an added batch offset), a hook check fails (keep modes), or an arm's
      NMI_within is not above a random embedding's -> INVALID. At the anchor's B floor (anchor_at_floor: the
      calibration's offset_control_at_floor) the offset control cannot pass by construction: a failed one is waived,
      with flag 'offset_control_waived_at_floor', for a verdict that makes no B call (OFFSET_FLOOR_WAIVABLE:
      UNTESTABLE, HURTS_BIOLOGY); a B call (HURTS_BATCH, HURTS_BOTH) still reads INVALID;
    - noise control fails (the guard F does not catch noise-made mixing) -> HELPS becomes HELPS_GUARD_INCONCLUSIVE
      with flag 'guard_insensitive' and its own answer (GUARD_INSENSITIVE_ANSWER: F was shown non-inferior, the guard
      is what failed); NO_EFFECT / HURTS / INCONCLUSIVE and a HELPS_GUARD_INCONCLUSIVE of F stand (flagged).
    The paired-interval verdict reported next to a primary one (verdict_with_paired_interval) gets the same treatment
    (INVALID with an INVALID primary verdict).
    """
    out = dict(record)
    flags = list(out.get("flags", []))
    paired = out.get("verdict_with_paired_interval")

    def failed(verdict: str) -> list:
        offset_holds = offset_ok or (anchor_at_floor and verdict in OFFSET_FLOOR_WAIVABLE)
        return [n for n, ok in (("offset_control", offset_holds), ("hook", hook_ok), ("nmi_vs_random",
                                                                                      nmi_above_random)) if not ok]

    if failed(out["verdict"]):
        out.update(verdict="INVALID", answer=CLAIM_ANSWER["INVALID"],
                   reason=f"precondition failed: {failed(out['verdict'])}")
        if paired is not None:
            out["verdict_with_paired_interval"] = "INVALID"
        return out
    if paired is not None and failed(paired):
        out["verdict_with_paired_interval"] = paired = "INVALID"
    if not offset_ok:
        flags.append("offset_control_waived_at_floor")
    if not noise_ok:
        flags.append("guard_insensitive")
        if out["verdict"] == "HELPS":
            out.update(verdict="HELPS_GUARD_INCONCLUSIVE", answer=GUARD_INSENSITIVE_ANSWER)
        if paired == "HELPS":
            out["verdict_with_paired_interval"] = "HELPS_GUARD_INCONCLUSIVE"
    out["flags"] = flags
    return out


def control_verdict(kind: str, B_ctrl, B_ref, F_ctrl, F_ref, harmony_gap) -> tuple[bool, str]:
    """
    Calibration controls (same cells, per A0 seed), judged with the primary rule (pooled interval) as control vs
    reference:
      offset: the per-batch synthetic offset (length measured on A0) added to the registered anchor space (Harmony of
              A0, or centring), vs that anchor space; must read HURTS_BATCH or HURTS_BOTH. (B >= 0, so the offset added
              to A0 itself falls by at most mean B(A0) and could never read HURTS_BATCH once mean B(A0) <= dB; the
              summary reports that A0-based reading as offset_at_floor, descriptive. The same holds on an anchor space
              whose mean B is at most dB: offset_control_at_floor);
      noise:  isotropic noise lowering within-batch NMI by ~0.05, added to A0, vs A0; must read OVER_MIXING,
              HURTS_BIOLOGY or HURTS_BOTH.
    A failed offset control makes the testbed's verdicts INVALID (the endpoint is not sensitive), at the anchor's B
    floor only those that make a B call; a failed noise control downgrades HELPS (the guard is not sensitive;
    apply_preconditions).
    """
    rec = contrast_verdict(B_ctrl, B_ref, F_ctrl, F_ref, harmony_gap, interval=PRIMARY_INTERVAL)
    ok = {"offset": ("HURTS_BATCH", "HURTS_BOTH"),
          "noise": ("OVER_MIXING", "HURTS_BIOLOGY", "HURTS_BOTH")}[kind]
    return rec["verdict"] in ok, rec["verdict"]


def offset_control_at_floor(B_anchor, harmony_gap) -> bool:
    """
    The offset control's floor: True if the mean B of the registered anchor space over the A0 seeds is at most
    dB = sesoi_b(G). B >= 0, so the A0 offset added to that space falls by at most that mean and cannot read
    HURTS_BATCH: the control cannot pass by construction (apply_preconditions then waives it for a verdict without a B
    call). Such a testbed is never testable: G <= mean B(anchor) <= dB implies G <= SESOI_B_FLOOR < HARMONY_GAP_MIN.
    """
    return bool(float(np.mean(np.asarray(B_anchor, float))) <= sesoi_b(harmony_gap))


# ----------------------------------------------------------------------------------------------------------------------
# Secondary helpers
# ----------------------------------------------------------------------------------------------------------------------
def ref_average(values_by_ref: dict) -> np.ndarray:
    """C3: per seed, the mean of B (or F) over the REF rows (each value array in registered seed order)."""
    arrays = [np.asarray(v, float) for v in values_by_ref.values()]
    if len(arrays) < 2 or len({a.shape for a in arrays}) != 1:
        raise ValueError("C3 needs >= 2 REF rows of equal length")
    return np.mean(arrays, axis=0)


def mechanism_threshold(dB_town_pairs, B_ref_by_seed) -> float:
    """
    Threshold of the within-model mechanism calls on town_pairs: max(dB, 2 x the mean over seeds of (max_r - min_r)
    B(REF_r)), the spread of B over the k registered REF rows (k = 3; generalises 2 |B(REF_a) - B(REF_b)| of the
    design to k rows). B_ref_by_seed: {REF mode: per-seed B} or an array (k REF rows, n seeds).
    """
    rows = list(B_ref_by_seed.values()) if isinstance(B_ref_by_seed, dict) else list(B_ref_by_seed)
    B = np.asarray([np.asarray(r, float) for r in rows], float)
    if B.ndim != 2 or B.shape[0] < 2 or B.shape[1] < 1:
        raise ValueError(f"the REF spread needs >= 2 REF rows of per-seed values, got shape {B.shape}")
    if not np.isfinite(B).all():
        raise ValueError("non-finite B of a REF row")
    spread_mean = float((B.max(axis=0) - B.min(axis=0)).mean())
    return float(max(float(dB_town_pairs), 2.0 * spread_mean))


def xhs1022_combined(per_group: dict, min_gap: float = HARMONY_GAP_MIN) -> dict:
    """
    The combined xhs1022 cross-run contrast of the technical groups TG1 / TG2. per_group: {group: {B_arm, B_ref, F_arm,
    F_ref (per-seed values, seed-paired), G (the group's Harmony gap, mean over the A0 seeds)}}. A group enters only if
    G >= min_gap (critique issue 5); B and F are the equal-weight means over the included groups per seed, the SESOI is
    sesoi_b(mean G of the included groups), and same_sign_all_groups says whether the mean dB of every included group
    has one sign. Returns the combined per-seed arrays (None if no group is included) with these fields.
    """
    included = sorted(name for name, g in per_group.items() if float(g["G"]) >= min_gap)
    excluded = sorted(set(per_group) - set(included))
    out = {"groups_included": included, "groups_excluded": excluded,
           "group_G": {name: float(g["G"]) for name, g in sorted(per_group.items())},
           "group_mean_dB": {name: float(np.mean(np.asarray(g["B_arm"], float) - np.asarray(g["B_ref"], float)))
                             for name, g in sorted(per_group.items())}}
    if not included:
        out.update(B_arm=None, B_ref=None, F_arm=None, F_ref=None, harmony_gap=None, delta_B=None,
                   same_sign_all_groups=None)
        return out
    shapes = {np.asarray(per_group[name][key], float).shape for name in included
              for key in ("B_arm", "B_ref", "F_arm", "F_ref")}
    if len(shapes) != 1:
        raise ValueError(f"the groups' per-seed arrays differ in shape: {sorted(shapes)}")
    combined = {key: np.mean([np.asarray(per_group[name][key], float) for name in included], axis=0)
                for key in ("B_arm", "B_ref", "F_arm", "F_ref")}
    gap = float(np.mean([float(per_group[name]["G"]) for name in included]))
    signs = {int(np.sign(out["group_mean_dB"][name])) for name in included}
    out.update({key: value.tolist() for key, value in combined.items()})
    out.update(harmony_gap=gap, delta_B=sesoi_b(gap), same_sign_all_groups=len(signs) == 1)
    return out


def within_model_call(diff, threshold):
    """
    Within-model contrasts (A1 PAD - A1 REF, OWN - REF, SWAP - OWN, MATCH - REF): seed-paired differences of ONE
    model on the same cells. 'up' / 'down' if |mean| >= threshold and the sign rule holds; 'none' if the paired 90 %
    interval lies inside +-threshold; else 'unclear'. threshold: mechanism_threshold (B) or
    NMI_WITHIN_MODEL_THRESHOLD (NMI_within of the padding cost).
    """
    d = np.asarray(diff, float)
    n = len(d)
    k = max_discordant(n)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    t95 = t_quantile(1 - ALPHA_EQUIVALENCE, n - 1)
    if m >= threshold and (d > 0).sum() >= n - k:
        return "up"
    if m <= -threshold and (d < 0).sum() >= n - k:
        return "down"
    if (m - t95 * se > -threshold) and (m + t95 * se < threshold):
        return "none"
    return "unclear"


def mechanism_call(own_minus_ref, swap_minus_own, threshold, leverage_own_ref, leverage_swap_own, following_swap):
    """
    Mechanism signature of one token arm on cells whose own token is trained (secondary). Per-seed arrays:
      own_minus_ref, swap_minus_own: B differences (same cells, same model);
      leverage_*: median ||e1 - e2|| / d15(e2) (raw 768-d);
      following_swap: metatoken_metrics_core.following (share of the own token's effect that moves with the
        token).
    CONDITIONING : OWN - REF 'up' and SWAP - OWN 'down' (the right token mixes, a wrong one separates).
    IDENTITY_CODE: OWN - REF 'down', SWAP - OWN not 'up', following >= FOLLOWING_MIN in every seed.
    INERT        : both B calls 'none' and both median leverages < LEVERAGE_INERT_MAX in every seed.
    IDENTITY_CODE_WEAK: OWN - REF 'none' or 'unclear', SWAP - OWN not 'up', following and leverages >=
                  LEVERAGE_INERT_MAX in every seed (an identity code that changes mixing by less than the threshold).
    else UNCLASSIFIED. (ABSORPTION = IDENTITY_CODE or IDENTITY_CODE_WEAK here and the claim's answer YES between arms.)
    threshold: mechanism_threshold(dB of town_pairs, B of the REF rows).
    """
    a = within_model_call(own_minus_ref, threshold)
    b = within_model_call(swap_minus_own, threshold)
    lev = np.maximum(np.asarray(leverage_own_ref, float), np.asarray(leverage_swap_own, float))
    fol = np.asarray(following_swap, float)
    follows = bool(np.all(np.isfinite(fol)) and np.all(fol >= FOLLOWING_MIN))
    if a == "up" and b == "down":
        return "CONDITIONING"
    if a == "down" and b != "up" and follows:
        return "IDENTITY_CODE"
    if a == "none" and b == "none" and np.all(lev < LEVERAGE_INERT_MAX):
        return "INERT"
    if a in ("none", "unclear") and b != "up" and follows and np.all(lev >= LEVERAGE_INERT_MAX):
        return "IDENTITY_CODE_WEAK"   # the token moves cells with its identity but changes mixing by < threshold
    return "UNCLASSIFIED"


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    a0_B, a0_F = 0.40 + rng.normal(0, 0.01, 3), 0.70 + rng.normal(0, 0.01, 3)
    rec = contrast_verdict(a0_B + 0.06, a0_B, a0_F + 0.001, a0_F, harmony_gap=0.20, seeds=REGISTERED_SEEDS)
    print(rec["verdict"], {k: rec[k] for k in ("mean_dB", "delta_B", "delta_F", "ci95_dB", "paired_ci95_dB")})
