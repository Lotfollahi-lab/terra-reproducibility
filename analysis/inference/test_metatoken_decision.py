"""
Offline tests of the registered decision rule of the metatoken integration test (metatoken_decision.py) and of its
operating characteristics (metatoken_oc_sim.py): a verdict example for every verdict code (and the precedence of harm
over untestability), the registered seed lists (check_seeds), the seed-count gate and the family gate, the
preconditions, the control rule, the mechanism signatures of the re-validation toy (the calls of the design's
mechanism_toy_v2.out, with the real metric code of metatoken_metrics_core.py), the k = 3 mechanism threshold, the
combined xhs1022 contrast, the simulation at 2,000 repetitions against the registered table (design section 10.6,
within 3 points), the committed 100,000-repetition output (made with the current rule), and REGISTERED_SEEDS against
the registry (when metatoken_testbeds/registry.yaml is in the checkout). Needs numpy, scipy, pandas, scikit-learn and
scib-metrics (no TERRA, no GPU); about 2 minutes.

Usage: python test_metatoken_decision.py
"""
from __future__ import annotations

import hashlib
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metatoken_decision as md  # noqa: E402

N_PASS = 0
S = md.REGISTERED_SEEDS
# Design section 10.6 (seeds, dB in seed SDs): NO EFFECT under the null, YES at +3 and +4 SDs, false calls under null
REGISTERED_TABLE = {(3, 1.5): (0.15, 0.76, 0.93, 0.042), (3, 2.0): (0.37, 0.74, 0.93, 0.027),
                    (3, 2.5): (0.62, 0.65, 0.91, 0.020), (3, 3.0): (0.81, 0.46, 0.85, 0.020),
                    (3, 4.0): (0.96, 0.11, 0.49, 0.019), (5, 2.0): (0.78, 0.94, 1.00, 0.004),
                    (5, 2.5): (0.95, 0.78, 0.99, 0.002), (5, 3.0): (0.99, 0.50, 0.94, 0.002)}
# Expected calls of the design's mechanism toy (mechanism_toy_v2.out): r -> mechanism -> call
TOY_CALLS = {3: {"inert": "INERT", "identity": "IDENTITY_CODE", "condition": "CONDITIONING",
                 "absorb": "IDENTITY_CODE", "overcorrect": "INERT"},
             4: {"inert": "INERT", "identity": "IDENTITY_CODE_WEAK", "condition": "CONDITIONING",
                 "absorb": "IDENTITY_CODE", "overcorrect": "INERT"},
             5: {"inert": "INERT", "identity": "IDENTITY_CODE_WEAK", "condition": "CONDITIONING",
                 "absorb": "IDENTITY_CODE", "overcorrect": "INERT"}}


def check(condition, message):
    global N_PASS
    if not condition:
        raise AssertionError(f"FAIL {message}")
    N_PASS += 1
    print(f"PASS {message}")


def raises(function, exception=ValueError, text=""):
    try:
        function()
    except exception as error:
        return text in str(error)
    return False


def verdict(B_arm, B_ref, F_arm, F_ref, G=0.2, **kwargs):
    return md.contrast_verdict(B_arm, B_ref, F_arm, F_ref, G, seeds=kwargs.pop("seeds", S), **kwargs)


def test_constants():
    check(md.REGISTERED_SEEDS == (1000, 2000, 3000) and md.ALPHA_DIRECTIONAL == 0.05
          and md.ALPHA_EQUIVALENCE == 0.05, "registered seeds 1000/2000/3000; alpha 0.05 (95 % directional, TOST 90 %)")
    check((md.SESOI_B_FLOOR, md.SESOI_B_FRACTION, md.HARMONY_GAP_MIN) == (0.02, 0.2, 0.05)
          and md.sesoi_b(0.05) == 0.02 and abs(md.sesoi_b(0.4) - 0.08) < 1e-12,
          "dB = max(0.02, 0.2 G); testable from G 0.05")
    check((md.GUARD_F_FLOOR, md.GUARD_F_SD_MULTIPLIER, md.POWER_GATE_RATIO) == (0.02, 2.5, 2.5)
          and abs(float(md.guard_margin_f([0.7, 0.8, 0.9], [0.7, 0.8, 0.9])) - 0.25) < 1e-12
          and float(md.guard_margin_f([0.7] * 3, [0.7] * 3)) == 0.02,
          "dF = max(0.02, 2.5 s_p(F)) pooled over the two arms; gate ratio 2.5")
    check(md.SIGN_RULE_MAX_DISCORDANT[3] == 0 and md.SIGN_RULE_MAX_DISCORDANT[4] == 0
          and md.SIGN_RULE_MAX_DISCORDANT[5] == 1 and raises(lambda: md.max_discordant(2)),
          "sign rule: no discordant seed at n <= 4, at most 1 at n >= 5; no rule for 2 seeds")
    check(md.PRIMARY["X"]["testbed"] == "cervilla_cosmx_vs_mt" and md.PRIMARY["P"]["testbed"] == "h2_5k_vs_256"
          and all(p["arm"] == ("metatoken_dropout", "PAD") and p["reference"] == ("no_metatk", "NONE")
                  and p["embedding"] == "neighborhood_emb_layer_3" and p["space"] == "pca50"
                  for p in md.PRIMARY.values()),
          "primary tests: C2 = metatoken_dropout PAD - no_metatk NONE on the registry's primary contrast ids")
    check((md.LEVERAGE_INERT_MAX, md.FOLLOWING_MIN, md.MIN_UNITS_PRIMARY, md.NMI_WITHIN_MODEL_THRESHOLD)
          == (0.10, 0.5, 2, 0.02) and md.PRIMARY_INTERVAL == "pooled" and md.SECONDARY_INTERVAL == "paired",
          "mechanism, unit, NMI and interval constants")


def test_verdict_codes():
    b0, f0 = [0.40, 0.41, 0.39], [0.70, 0.71, 0.70]
    rec = verdict([0.46, 0.47, 0.45], b0, [0.71, 0.70, 0.72], f0)
    check(rec["verdict"] == "HELPS" and rec["answer"] == "YES" and rec["interval"] == "pooled"
          and rec["verdict_with_paired_interval"] is not None and abs(rec["mean_dB"] - 0.06) < 1e-12,
          "HELPS: B up by 1.5 dB with the 95 % bound above 0 and F non-inferior (paired verdict reported)")
    f_wide = np.array([0.70, 0.75, 0.65])
    rec = verdict(np.array(b0) + 0.06, b0, f_wide - 0.06, f_wide)
    check(rec["verdict"] == "HELPS_GUARD_INCONCLUSIVE" and not rec["F_down"] and not rec["F_noninferior"]
          and md.CLAIM_CLASS[rec["verdict"]] == "YES",
          "HELPS_GUARD_INCONCLUSIVE: B up, F neither shown down nor non-inferior (claim class YES)")
    rec = verdict([0.50, 0.51, 0.49], b0, [0.60, 0.61, 0.60], f0)
    check(rec["verdict"] == "OVER_MIXING", "OVER_MIXING: B up and F down (both shown)")
    rec = verdict([0.34, 0.35, 0.33], b0, f0, f0)
    check(rec["verdict"] == "HURTS_BATCH", "HURTS_BATCH: B down by 1.5 dB, F unchanged")
    rec = verdict(b0, b0, np.array(f0) - 0.1, f0)
    check(rec["verdict"] == "HURTS_BIOLOGY", "HURTS_BIOLOGY: F down although B is equivalent (harm before NO_EFFECT)")
    rec = verdict([0.34, 0.35, 0.33], b0, np.array(f0) - 0.1, f0)
    check(rec["verdict"] == "HURTS_BOTH", "HURTS_BOTH: B and F down")
    rec = verdict([0.401, 0.409, 0.392], b0, f0, f0)
    check(rec["verdict"] == "NO_EFFECT" and rec["B_equivalent"],
          "NO_EFFECT: the 90 % interval of dB inside +-dB (TOST)")
    b_wide = np.array([0.40, 0.45, 0.35])
    rec = verdict(b_wide + 0.03, b_wide, f0, f0)
    check(rec["verdict"] == "INCONCLUSIVE", "INCONCLUSIVE: below the SESOI and not equivalent")
    rec = verdict([0.401, 0.409, 0.392], b0, f0, f0, G=0.03)
    check(rec["verdict"] == "UNTESTABLE" and not rec["testable"], "UNTESTABLE: Harmony gap G < 0.05")
    rec = verdict([0.34, 0.35, 0.33], b0, f0, f0, G=0.03)
    check(rec["verdict"] == "HURTS_BATCH", "an untestable contrast still calls harm (HURTS_BATCH at G 0.03)")
    rec = verdict([0.46, 0.47, 0.45], b0, f0, f0, enough_units=False)
    check(rec["verdict"] == "UNTESTABLE" and "units" in rec["answer"],
          "UNTESTABLE: a primary contrast with fewer than 2 qualifying units, even with B up")
    over = ([0.50, 0.51, 0.49], b0, [0.60, 0.61, 0.60], f0)
    rec, rec_units = verdict(*over, G=0.03), verdict(*over, enough_units=False)
    check(rec["verdict"] == "HURTS_BIOLOGY" and rec["B_up"] and rec["F_down"] and not rec["testable"]
          and rec_units["verdict"] == "HURTS_BIOLOGY",
          "not testable (G 0.03, or too few units): B up with F down reads HURTS_BIOLOGY, not OVER_MIXING (only "
          "HURTS can be called, design section 10.3 step 1)")
    codes, _ = md.contrast_verdicts(np.array([over[0]] * 2), np.array([b0] * 2), np.array([over[2]] * 2),
                                    np.array([f0] * 2), 0.04, is_testable=np.array([True, False]))
    check([md.VERDICTS[c] for c in codes] == ["OVER_MIXING", "HURTS_BIOLOGY"],
          "contrast_verdicts: the same values read OVER_MIXING when testable and HURTS_BIOLOGY when not")
    rec = md.contrast_verdict([0.46, 0.47, 0.45], b0, f0, f0, 0.2, preconditions_ok=False)
    check(rec["verdict"] == "INVALID", "INVALID: a failed precondition")
    rec = md.contrast_verdict([0.46, np.nan, 0.45], b0, f0, f0, 0.2)
    check(rec["verdict"] == "INVALID" and rec["reason"] == "non-finite endpoint", "INVALID: a non-finite endpoint")
    check(set(md.VERDICTS) == set(md.CLAIM_ANSWER) == set(md.CLAIM_CLASS) and len(md.VERDICTS) == 10,
          "every verdict code has an answer and a claim class")
    # vectorised: the simulation's call gives the scalar wrapper's codes
    arms = np.array([[0.46, 0.47, 0.45], [0.34, 0.35, 0.33], [0.401, 0.409, 0.392]])
    codes, _ = md.contrast_verdicts(arms, np.tile(b0, (3, 1)), np.tile(f0, (3, 1)), np.tile(f0, (3, 1)), 0.04)
    check([md.VERDICTS[c] for c in codes] == ["HELPS", "HURTS_BATCH", "NO_EFFECT"],
          "contrast_verdicts (vectorised, as the simulation runs it) gives the codes of contrast_verdict")
    rec = verdict([0.46, 0.47, 0.45], b0, f0, f0, interval="paired")
    check(rec["interval"] == "paired" and rec["df_B"] == 2 and "verdict_with_paired_interval" not in rec,
          "secondary interval: paired, df = n - 1")


def test_seeds():
    check(md.check_seeds([1000, 2000, 3000]) == (1000, 2000, 3000), "check_seeds accepts the registered list")
    check(raises(lambda: md.check_seeds([1000, 2000]), ValueError, "missing run is an error"),
          "a missing seed is an error (never dropped)")
    check(raises(lambda: md.check_seeds([1000, 2000, 3000, 4000])), "an extra seed needs a registration")
    check(raises(lambda: md.check_seeds([2000, 1000, 3000])), "the seed order is the registered order")
    check(md.check_seeds([1000, 2000, 3000], registered=[1000, 2000, 3000]) == (1000, 2000, 3000)
          and raises(lambda: md.check_seeds([1000, 2000, 3000, 4000, 5000], registered=(1000, 2000, 3000)))
          and md.check_seeds([1000, 2000, 3000, 4000, 5000], registered=[1000, 2000, 3000, 4000, 5000])
          == (1000, 2000, 3000, 4000, 5000),
          "check_seeds against another registered list (runs.base_seeds of the base arm)")
    b0, f0 = [0.40, 0.41, 0.39], [0.70, 0.71, 0.70]
    check(raises(lambda: md.contrast_verdict([0.4, 0.4], [0.4, 0.4], [0.7, 0.7], [0.7, 0.7], 0.2,
                                             seeds=(1000, 2000))),
          "contrast_verdict refuses a missing seed")
    rec = md.contrast_verdict(np.array(b0) + 0.06, b0, f0, f0, 0.2, seeds=(1000, 2000, 3000),
                              registered=(1000, 2000, 3000))
    check(rec["verdict"] == "HELPS", "contrast_verdict checks the seeds against the given registered list")


def test_gates():
    gate = md.seed_count_gate([0.40, 0.41, 0.39], 0.4)
    check(not gate["extend_to_5_seeds"] and abs(gate["delta_B"] - 0.08) < 1e-12 and abs(gate["sd_B_a0"] - 0.01) < 1e-9,
          "gate does not fire: dB 0.08 >= 2.5 x SD(B_A0) 0.025")
    fired = md.seed_count_gate([0.30, 0.40, 0.50], 0.4)
    check(fired["extend_to_5_seeds"] and fired["ratio"] < md.POWER_GATE_RATIO,
          "gate fires: dB 0.08 < 2.5 x SD(B_A0) 0.25 (A0 seeds only)")
    edge = md.seed_count_gate([0.5, 0.5, 0.5], 0.4)
    check(not edge["extend_to_5_seeds"] and edge["ratio"] == np.inf, "zero seed SD: the gate does not fire")
    family = md.family_seed_gate({"X": gate, "P": fired})
    check(family["extend_to_5_seeds"] and set(family["per_testbed"]) == {"X", "P"},
          "family gate: extend both claims if EITHER primary's gate fires")
    check(not md.family_seed_gate({"X": gate, "P": gate})["extend_to_5_seeds"], "family gate quiet if neither fires")


def test_preconditions_and_controls():
    b0, f0 = [0.40, 0.41, 0.39], [0.70, 0.71, 0.70]
    helps = verdict([0.46, 0.47, 0.45], b0, f0, f0)
    out = md.apply_preconditions(helps, offset_ok=False, noise_ok=True)
    check(out["verdict"] == "INVALID" and "offset_control" in out["reason"], "a failed offset control -> INVALID")
    out = md.apply_preconditions(helps, offset_ok=True, noise_ok=True, hook_ok=False)
    check(out["verdict"] == "INVALID" and "hook" in out["reason"], "a failed hook check -> INVALID")
    out = md.apply_preconditions(helps, offset_ok=True, noise_ok=True, nmi_above_random=False)
    check(out["verdict"] == "INVALID" and "nmi_vs_random" in out["reason"], "NMI_within not above random -> INVALID")
    out = md.apply_preconditions(helps, offset_ok=True, noise_ok=False)
    check(out["verdict"] == "HELPS_GUARD_INCONCLUSIVE" and "guard_insensitive" in out["flags"]
          and md.CLAIM_CLASS[out["verdict"]] == "YES" and out["answer"] == md.GUARD_INSENSITIVE_ANSWER
          and out["answer"] != md.CLAIM_ANSWER["HELPS_GUARD_INCONCLUSIVE"] and out["F_noninferior"],
          "a failed noise control downgrades HELPS to HELPS_GUARD_INCONCLUSIVE (flag guard_insensitive) with its own "
          "answer (F non-inferior, the guard insensitive), not 'not shown non-inferior'")
    f_wide = np.array([0.70, 0.75, 0.65])
    hgi = verdict(np.array(b0) + 0.06, b0, f_wide - 0.06, f_wide)
    out = md.apply_preconditions(hgi, offset_ok=True, noise_ok=False)
    check(hgi["verdict"] == out["verdict"] == "HELPS_GUARD_INCONCLUSIVE" and not out["F_noninferior"]
          and out["answer"] == md.CLAIM_ANSWER["HELPS_GUARD_INCONCLUSIVE"] and "guard_insensitive" in out["flags"],
          "a HELPS_GUARD_INCONCLUSIVE of F (non-inferiority not shown) keeps its answer under a failed noise control "
          "(flagged)")
    no_effect = verdict([0.401, 0.409, 0.392], b0, f0, f0)
    out = md.apply_preconditions(no_effect, offset_ok=True, noise_ok=False)
    check(out["verdict"] == "NO_EFFECT" and "guard_insensitive" in out["flags"],
          "a failed noise control leaves NO_EFFECT (flagged)")
    out = md.apply_preconditions(helps, offset_ok=True, noise_ok=True)
    check(out["verdict"] == "HELPS" and out["flags"] == [], "passing preconditions change nothing")
    check(helps["verdict_with_paired_interval"] == "HELPS"
          and md.apply_preconditions(helps, offset_ok=False, noise_ok=True)["verdict_with_paired_interval"] == "INVALID"
          and md.apply_preconditions(helps, offset_ok=True, noise_ok=True,
                                     hook_ok=False)["verdict_with_paired_interval"] == "INVALID"
          and md.apply_preconditions(helps, offset_ok=True,
                                     noise_ok=False)["verdict_with_paired_interval"] == "HELPS_GUARD_INCONCLUSIVE"
          and md.apply_preconditions(helps, offset_ok=True, noise_ok=True)["verdict_with_paired_interval"] == "HELPS",
          "the paired-interval verdict next to the primary goes through the preconditions too (INVALID; the noise "
          "downgrade)")
    claim = md.claim_verdict("P", md.apply_preconditions(helps, offset_ok=False, noise_ok=True), {})
    check(claim["verdict"] == "INVALID" and not any(f.startswith("paired_interval_gives") for f in claim["flags"]),
          "an INVALID primary gets no paired_interval_gives flag")
    ok, v = md.control_verdict("offset", [0.20, 0.21, 0.19], b0, f0, f0, 0.2)
    check(ok and v == "HURTS_BATCH", "offset control (B down) reads HURTS_BATCH: passes")
    ok, v = md.control_verdict("noise", [0.60, 0.61, 0.59], b0, np.array(f0) - 0.05, f0, 0.2)
    check(ok and v == "OVER_MIXING", "noise control (B up, F down) reads OVER_MIXING: passes")
    ok, v = md.control_verdict("noise", b0, b0, np.array(f0) - 0.05, f0, 0.2)
    check(ok and v == "HURTS_BIOLOGY", "noise control reading HURTS_BIOLOGY passes")
    ok, v = md.control_verdict("offset", [0.401, 0.409, 0.392], b0, f0, f0, 0.2)
    check(not ok and v == "NO_EFFECT", "an offset control the endpoint misses fails")
    ok, v = md.control_verdict("offset", [0.50, 0.51, 0.49], b0, f0, f0, 0.2)
    check(not ok and v == "HELPS", "an offset control that raises B fails")
    # B >= 0: an offset on an A0 far from mixed (mean B 0.011 < dB 0.12 at G 0.6) falls by at most 0.011 and reads
    # NO_EFFECT however strong it is; the registered control adds the A0 offset to the anchor space (B 0.61 here)
    b_floor = np.array([0.010, 0.012, 0.011])
    ok_a0, v_a0 = md.control_verdict("offset", [0.0, 0.0001, 0.0], b_floor, f0, f0, 0.6)
    ok, v = md.control_verdict("offset", b_floor + 0.02, b_floor + 0.6, f0, f0, 0.6)
    check(not ok_a0 and v_a0 == "NO_EFFECT" and ok and v == "HURTS_BATCH",
          "offset control at the floor: on A0 itself (B_A0 0.011 < dB 0.12) it cannot pass (NO_EFFECT); the A0 offset "
          "on the anchor space (B 0.61 -> 0.03) reads HURTS_BATCH")
    ok, v = md.control_verdict("noise", [0.60, 0.61, 0.59], b0, f0, f0, 0.2)
    check(not ok and v == "HELPS", "a noise control the guard misses (reads HELPS) fails")
    ok, v = md.control_verdict("noise", [0.60, 0.61, 0.59], b0, np.array(f0) - 0.05, f0, 0.03)
    check(ok and v == "HURTS_BIOLOGY", "on an untestable contrast the noise control reads HURTS_BIOLOGY: passes")
    # The anchor's B floor: an anchor that barely mixes (mean B 0.014 <= dB 0.02 at G 0.012) leaves the offset no room
    # to fall by dB, so the control reads UNTESTABLE however strong the offset is; it is then waived for a verdict that
    # makes no B call, never for a B call
    a0_floor, anchor = np.array([0.002, 0.003, 0.001]), np.array([0.014, 0.015, 0.013])
    gap = float(np.mean(anchor - a0_floor))
    ok, v = md.control_verdict("offset", [0.0, 0.0, 0.0], anchor, f0, f0, gap)
    check(not ok and v == "UNTESTABLE" and md.offset_control_at_floor(anchor, gap)
          and not md.offset_control_at_floor([0.53, 0.54, 0.52], 0.03)
          and not md.offset_control_at_floor(anchor + 0.01, gap),
          "offset control at the anchor's floor (mean B 0.014 <= dB 0.02): it reads UNTESTABLE even with B taken to 0 "
          "(offset_control_at_floor True; False for an anchor at B 0.53 or at 0.024)")
    rng = np.random.default_rng(3)
    cases = [(rng.uniform(0, 0.1, 3), rng.uniform(0, 0.1, 3)) for _ in range(5000)]
    floor = [(a, h) for a, h in cases if md.offset_control_at_floor(h, float(np.mean(h - a)))]
    check(len(floor) > 50 and not any(md.testable(float(np.mean(h - a))) for a, h in floor),
          f"an anchor at its B floor makes the testbed untestable ({len(floor)} random floor cases, none testable)")
    untestable = verdict([0.30, 0.31, 0.29], a0_floor, f0, f0, G=gap)
    harm_f = verdict([0.30, 0.31, 0.29], a0_floor, np.array(f0) - 0.1, f0, G=gap)
    harm_b = verdict([0.10, 0.11, 0.09], [0.50, 0.51, 0.49], f0, f0, G=gap)
    out_u = md.apply_preconditions(untestable, offset_ok=False, noise_ok=True, anchor_at_floor=True)
    out_f = md.apply_preconditions(harm_f, offset_ok=False, noise_ok=True, anchor_at_floor=True)
    out_b = md.apply_preconditions(harm_b, offset_ok=False, noise_ok=True, anchor_at_floor=True)
    waived = "offset_control_waived_at_floor"
    check(untestable["verdict"] == out_u["verdict"] == "UNTESTABLE" and out_u["answer"] == untestable["answer"]
          and waived in out_u["flags"] and out_u["verdict_with_paired_interval"] == "UNTESTABLE"
          and harm_f["verdict"] == out_f["verdict"] == "HURTS_BIOLOGY" and waived in out_f["flags"]
          and harm_b["verdict"] == "HURTS_BATCH" and out_b["verdict"] == "INVALID"
          and out_b["verdict_with_paired_interval"] == "INVALID" and "offset_control" in out_b["reason"],
          "at the anchor's floor a failed offset control is waived for UNTESTABLE and HURTS_BIOLOGY (flagged), not for "
          "a B call (HURTS_BATCH -> INVALID)")
    out = md.apply_preconditions(untestable, offset_ok=False, noise_ok=True)
    out_h = md.apply_preconditions(untestable, offset_ok=False, noise_ok=True, hook_ok=False, anchor_at_floor=True)
    out_ok = md.apply_preconditions(untestable, offset_ok=True, noise_ok=True, anchor_at_floor=True)
    check(out["verdict"] == "INVALID" and out_h["verdict"] == "INVALID" and out_h["reason"].endswith("['hook']")
          and out_ok["verdict"] == "UNTESTABLE" and waived not in out_ok["flags"],
          "off the floor a failed offset control still makes UNTESTABLE INVALID; the floor waives the offset control "
          "only (a failed hook check stays INVALID); a passing control needs no waiver")


def toy_embeddings(mech, r, seed, dim=32, n_labels=6, n=300):
    """The re-validation toy of the mechanism signatures (design: mechanism_toy_v2.py): 2 batches x 6 labels, a
    panel effect of norm 4 that is r times an identity token code; modes A0, PAD, REF, OWN, SWAP."""
    rng = np.random.default_rng(seed)
    mu = rng.normal(0, 3.0, (n_labels, dim))
    d = np.zeros((2, dim))
    d[1] = rng.normal(0, 1.0, dim)
    d[1] *= 4.0 / np.linalg.norm(d[1])
    labels = np.repeat(np.arange(n_labels), 2 * n)
    batch = np.tile(np.repeat([0, 1], n), n_labels)
    noise = rng.normal(0, 1.0, (len(labels), dim))
    t = np.linalg.norm(d[1]) / r
    codes = rng.normal(0, 1.0, (3, dim))
    codes *= t / np.linalg.norm(codes, axis=1, keepdims=True)

    def data_path(arm):
        shrink = 0.5 if (mech == "overcorrect" and arm != "A0") else 1.0
        keep = not (mech in ("absorb", "overcorrect") and arm != "A0")
        return mu[labels] * shrink + (d[batch] if keep else 0.0) + noise

    def write(tok):
        return {"inert": 0.0, "overcorrect": 0.0, "identity": codes[tok] if mech == "identity" else None,
                "condition": -d[tok], "absorb": d[tok]}[mech]

    x = data_path("arm")
    E = {"A0": data_path("A0"), "PAD": x, "REF": x + write(np.zeros_like(batch)), "OWN": x + write(batch),
         "SWAP": x + write(1 - batch)}
    strata = pd.DataFrame([{"unit": "u", "label": lab, "m": n, "batches": ("b0", "b1"),
                            "idx": {"b0": np.flatnonzero((labels == lab) & (batch == 0)),
                                    "b1": np.flatnonzero((labels == lab) & (batch == 1))}} for lab in range(n_labels)])
    return {k: np.asarray(v, np.float32) for k, v in E.items()}, labels, batch, strata


def test_mechanism_toy():
    import metatoken_metrics_core as mc

    t0 = time.time()
    calls = {}
    for r in (3, 4, 5):
        for mech in ("inert", "identity", "condition", "absorb", "overcorrect"):
            per = {k: [] for k in ("PAD", "REF", "OWN", "SWAP", "lev_or", "lev_so", "fol")}
            for seed in range(3):
                E, labels, batch, strata = toy_embeddings(mech, r, seed)
                for k in ("PAD", "REF", "OWN", "SWAP"):
                    per[k].append(mc.endpoint_mixing(E[k], strata)[0]["B"])
                per["lev_or"].append(mc.leverage(E["OWN"], E["REF"]))
                per["lev_so"].append(mc.leverage(E["SWAP"], E["OWN"]))
                per["fol"].append(mc.following(E["OWN"], E["REF"], E["SWAP"], batch, 1 - batch, labels))
            P = {k: np.asarray(v) for k, v in per.items()}
            calls[(r, mech)] = md.mechanism_call(P["OWN"] - P["REF"], P["SWAP"] - P["OWN"], 0.05, P["lev_or"],
                                                 P["lev_so"], P["fol"])
    expected = {(r, m): c for r, row in TOY_CALLS.items() for m, c in row.items()}
    wrong = {k: (v, expected[k]) for k, v in calls.items() if v != expected[k]}
    check(not wrong, f"mechanism_call on the toy gives the 15 calls of mechanism_toy_v2.out ({time.time() - t0:.0f} s)"
          + (f": {wrong}" if wrong else ""))


def test_mechanism_threshold():
    refs = {"REF-a": [0.30, 0.31, 0.32], "REF-b": [0.33, 0.30, 0.35], "REF-c": [0.31, 0.36, 0.30]}
    spread = np.mean([0.03, 0.06, 0.05])
    check(abs(md.mechanism_threshold(0.05, refs) - 2 * spread) < 1e-12,
          "mechanism_threshold with k = 3 REF rows: 2 x mean over seeds of (max - min) when above dB")
    check(md.mechanism_threshold(0.2, refs) == 0.2, "mechanism_threshold: dB when the REF spread is smaller")
    check(abs(md.mechanism_threshold(0.05, np.array(list(refs.values()))) - 2 * spread) < 1e-12,
          "mechanism_threshold takes an array (REF rows x seeds) too")
    check(raises(lambda: md.mechanism_threshold(0.05, {"REF-a": [0.3, 0.3, 0.3]})),
          "mechanism_threshold refuses fewer than 2 REF rows")
    two = md.mechanism_threshold(0.0, {"a": [0.30, 0.31], "b": [0.32, 0.30]})
    check(abs(two - 2 * np.mean([0.02, 0.01])) < 1e-12, "k = 2 reduces to the design's 2 |B(REF_a) - B(REF_b)|")


def test_xhs1022_combined():
    g1 = {"B_arm": [0.50, 0.52, 0.51], "B_ref": [0.40, 0.41, 0.40], "F_arm": [0.8] * 3, "F_ref": [0.8] * 3, "G": 0.3}
    g2 = {"B_arm": [0.40, 0.41, 0.40], "B_ref": [0.45, 0.46, 0.45], "F_arm": [0.7] * 3, "F_ref": [0.7] * 3, "G": 0.1}
    low = dict(g2, G=0.03)
    out = md.xhs1022_combined({"xhs1022_tg1": g1, "xhs1022_tg2": low})
    check(out["groups_included"] == ["xhs1022_tg1"] and out["groups_excluded"] == ["xhs1022_tg2"]
          and out["B_arm"] == g1["B_arm"] and abs(out["delta_B"] - md.sesoi_b(0.3)) < 1e-12
          and out["same_sign_all_groups"] is True,
          "xhs1022_combined: a group with G_g < 0.05 is left out; dB = sesoi_b(mean G of the included)")
    out = md.xhs1022_combined({"xhs1022_tg1": g1, "xhs1022_tg2": g2})
    check(np.allclose(out["B_arm"], np.mean([g1["B_arm"], g2["B_arm"]], axis=0))
          and np.allclose(out["F_ref"], [0.75] * 3) and abs(out["harmony_gap"] - 0.2) < 1e-12
          and out["same_sign_all_groups"] is False,
          "xhs1022_combined: equal-weight means of the included groups; groups of opposite sign are flagged")
    out = md.xhs1022_combined({"xhs1022_tg1": dict(g1, G=0.01), "xhs1022_tg2": low})
    check(out["groups_included"] == [] and out["B_arm"] is None and out["delta_B"] is None,
          "xhs1022_combined: no group included -> no combined values")


def test_oc_simulation():
    import metatoken_oc_sim as oc

    t0 = time.time()
    table = oc.registered_table(oc.base_model_table(2000, np.random.default_rng(oc.SEED)))
    worst = max(abs(got - want) for key, row in table.items()
                for got, want in zip((row["NO_EFFECT_null"], row["YES_plus3"], row["YES_plus4"], row["false_null"]),
                                     REGISTERED_TABLE[key]))
    check(set(table) == set(REGISTERED_TABLE) and worst <= 0.03,
          f"metatoken_oc_sim at 2,000 repetitions reproduces the registered table within 3 points (worst "
          f"{100 * worst:.1f}; {time.time() - t0:.0f} s)")
    out = (HERE / "metatoken_oc_sim.out").read_text()
    rule_sha1 = hashlib.sha1((HERE / "metatoken_decision.py").read_bytes()).hexdigest()
    head = re.search(r"^REPS (\d+) per cell; rule: metatoken_decision\.py \(sha1 ([0-9a-f]{40})\)", out, re.M)
    check(head is not None and int(head.group(1)) == 100_000 and head.group(2) == rule_sha1,
          "metatoken_oc_sim.out: 100,000 repetitions, made with the current metatoken_decision.py (sha1)")
    rows = re.findall(r"^\s+(\d)\s+([\d.]+) \|\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)$",
                      out.split("=== Registered table")[1], re.M)
    committed = {(int(n), float(dB)): tuple(map(float, values)) for n, dB, *values in rows}
    worst = max(abs(got - want) for key, row in committed.items() for got, want in zip(row, REGISTERED_TABLE[key]))
    check(set(committed) == set(REGISTERED_TABLE) and worst <= 0.005 + 1e-9,
          f"the committed output's registered table equals design section 10.6 up to its rounding to whole percent "
          f"(worst {100 * worst:.2f} points)")


def test_registry_seeds():
    import yaml

    path = HERE / "metatoken_testbeds" / "registry.yaml"
    if not path.is_file():
        print(f"NOTE {path} is not in this checkout (implementer A's file): REGISTERED_SEEDS == registry runs.seeds "
              "is checked once it is")
        return
    registry = yaml.safe_load(path.read_text())
    check([int(s) for s in registry["runs"]["seeds"]] == list(md.REGISTERED_SEEDS),
          "REGISTERED_SEEDS == registry runs.seeds")


def main():
    t0 = time.time()
    test_constants()
    test_verdict_codes()
    test_seeds()
    test_gates()
    test_preconditions_and_controls()
    test_mechanism_threshold()
    test_xhs1022_combined()
    test_registry_seeds()
    test_oc_simulation()
    test_mechanism_toy()
    print(f"\nAll {N_PASS} checks passed. ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
