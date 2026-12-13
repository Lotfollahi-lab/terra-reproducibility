"""
Operating characteristics of the registered decision rule at the VERDICT level: metatoken_decision.contrast_verdicts,
imported from this folder, i.e. the very function summarize_metatoken_integration.py runs, for one claim (its single
primary test) and for the family of the two claims. The output of a run at 100,000 repetitions per cell is committed
next to this file (metatoken_oc_sim.out) at the registration R0; its key numbers are the table of section 10.6 of the
design (printed last, "Registered table").

Model (units: the run-to-run seed SD of each endpoint, sigma_B = sigma_F = 1 for the reference arm A0):
- per seed s: (B_A0, F_A0, B_arm, F_arm) ~ N(mu + effect, Sigma), Sigma = kron([[1, rho], [rho, r^2]] scaled,
  [[1, r_BF], [r_BF, 1]]): rho = seed pairing of A0 and the arm (same seed), r_BF = within-run correlation of B and F,
  the arm's SD = sd_ratio (heteroscedasticity);
- dB (SESOI of B) is fixed in sigma_B units (it comes from the Harmony gap of A0, not from the arm data);
- dF = max(floor, 2.5 s_p(F)) with s_p pooled over A0 and the arm (as registered); floor in sigma_F units
  (0 = the floor never binds; 5 = an F seed SD of 0.004 with the 0.02 floor);
- two claims (testbeds X and P) share the 9 runs: run noise correlated r_T across testbeds.
Scenarios (dB_eff, dF_eff): null (0, 0); small (1, 0); at the SESOI (dB, 0); real (+3, 0), (+4, 0); batch harm (-3, 0);
guard harm (0, -3), (0, -5); over-mixing (+3, -3), (+3, -5).
Outputs: verdict shares per scenario, claim classes (YES / NO / NO_EFFECT / INCONCLUSIVE), false directional rates, the
family-wise rate over the two claims, TOST size, and the two-stage seed-count gate. Deterministic: one generator
(SEED), so a rerun with the same numpy and repetitions prints the same numbers.

Usage: python metatoken_oc_sim.py [--reps 100000] > metatoken_oc_sim.out
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metatoken_decision as md  # noqa: E402

SEED = 20261212
REPS = int(os.environ.get("OC_REPS", 100_000))
V = md.VERDICTS
C = md.CODE
YES = (C["HELPS"], C["HELPS_GUARD_INCONCLUSIVE"])
NO = (C["OVER_MIXING"], C["HURTS_BATCH"], C["HURTS_BIOLOGY"], C["HURTS_BOTH"])
DIRECTIONAL = YES + NO
# The rows of the registered table (design section 10.6): (seeds, dB in seed SDs)
TABLE_ROWS = ((3, 1.5), (3, 2.0), (3, 2.5), (3, 3.0), (3, 4.0), (5, 2.0), (5, 2.5), (5, 3.0))


def cov4(rho, r_bf, sd_ratio):
    pair = np.array([[1.0, rho * sd_ratio], [rho * sd_ratio, sd_ratio ** 2]])
    end = np.array([[1.0, r_bf], [r_bf, 1.0]])
    return np.kron(pair, end)  # order: B_A0, F_A0, B_arm, F_arm


def draw(rng, reps, n, effB, effF, rho=0.0, r_bf=0.0, sd_ratio=1.0, n_testbeds=1, r_t=0.0):
    """(testbed, reps, n, 4) seed values; the testbeds share the runs (correlation r_t)."""
    L = np.linalg.cholesky(cov4(rho, r_bf, sd_ratio))
    common = rng.standard_normal((reps, n, 4)) @ L.T
    out = []
    for _ in range(n_testbeds):
        spec = rng.standard_normal((reps, n, 4)) @ L.T
        x = np.sqrt(r_t) * common + np.sqrt(1 - r_t) * spec if n_testbeds > 1 else spec
        x = x.copy()
        x[..., 2] += effB
        x[..., 3] += effF
        out.append(x)
    return np.stack(out)


def verdicts(x, dB, floor, n=None):
    if n is not None:
        x = x[..., :n, :]
    codes, _ = md.contrast_verdicts(x[..., 2], x[..., 0], x[..., 3], x[..., 1], delta_B=dB, is_testable=True,
                                    interval=md.PRIMARY_INTERVAL, guard_floor=floor,
                                    guard_mult=md.GUARD_F_SD_MULTIPLIER)
    return codes


def shares(codes):
    return {v: float((codes == C[v]).mean()) for v in V[:8]}


def klass(codes):
    return {"YES": float(np.isin(codes, YES).mean()), "NO": float(np.isin(codes, NO).mean()),
            "NOEFF": float((codes == C["NO_EFFECT"]).mean()), "INCONC": float((codes == C["INCONCLUSIVE"]).mean())}


def false_rate(name, codes):
    """Directional calls that contradict the scenario's truth."""
    if name == "null":
        bad = DIRECTIONAL
    elif name in ("small(+1,0)", "at_SESOI", "real(+3,0)", "real(+4,0)"):
        bad = NO  # harm or over-mixing claimed for a pure B gain
    elif name == "batch_harm(-3,0)":
        bad = YES + (C["OVER_MIXING"], C["HURTS_BIOLOGY"])
    elif name.startswith("guard_harm"):
        bad = YES + (C["OVER_MIXING"], C["HURTS_BATCH"], C["HURTS_BOTH"])
    elif name.startswith("over_mix"):
        bad = (C["HURTS_BATCH"], C["HURTS_BOTH"])
    else:
        raise KeyError(name)
    return float(np.isin(codes, bad).mean())


def scenarios(dB):
    return [("null", 0.0, 0.0), ("small(+1,0)", 1.0, 0.0), ("at_SESOI", dB, 0.0), ("real(+3,0)", 3.0, 0.0),
            ("real(+4,0)", 4.0, 0.0), ("batch_harm(-3,0)", -3.0, 0.0), ("guard_harm(0,-3)", 0.0, -3.0),
            ("guard_harm(0,-5)", 0.0, -5.0), ("over_mix(+3,-3)", 3.0, -3.0), ("over_mix(+3,-5)", 3.0, -5.0)]


def fmt(d, keys):
    return " ".join(f"{d[k]:6.3f}" for k in keys)


def base_model_table(reps: int, rng, print_rows: bool = False) -> dict:
    """Section 1 (one claim, base model: rho 0, r_BF 0, equal SDs, F floor not binding): {(n, dB, scenario): (verdict
    shares, claim classes, false directional rate)} for n = 3, 5 and dB = 1.5 ... 4 seed SDs."""
    keys = ["HELPS", "HELPS_GUARD_INCONCLUSIVE", "OVER_MIXING", "HURTS_BATCH", "HURTS_BIOLOGY", "HURTS_BOTH",
            "NO_EFFECT", "INCONCLUSIVE"]
    base = {}
    for n in (3, 5):
        for dB in (1.5, 2.0, 2.5, 3.0, 4.0):
            for name, eb, ef in scenarios(dB):
                x = draw(rng, reps, n, eb, ef)[0]
                c = verdicts(x, dB, 0.0)
                s, k, f = shares(c), klass(c), false_rate(name, c)
                base[(n, dB, name)] = (s, k, f)
                if print_rows:
                    print(f"{n:2d} {dB:4.1f} {name:18s} | {fmt(s, keys)} | {k['YES']:6.3f} {k['NO']:6.3f} {f:6.3f}")
            if print_rows:
                print()
    return base


def registered_table(base: dict) -> dict:
    """The key numbers of the base model (design section 10.6): per (seeds, dB) NO EFFECT under the null, YES at +3
    and +4 seed SDs, and the false directional calls under the null."""
    return {(n, dB): {"NO_EFFECT_null": base[(n, dB, "null")][1]["NOEFF"],
                      "YES_plus3": base[(n, dB, "real(+3,0)")][1]["YES"],
                      "YES_plus4": base[(n, dB, "real(+4,0)")][1]["YES"],
                      "false_null": base[(n, dB, "null")][2]} for n, dB in TABLE_ROWS}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reps", type=int, default=REPS,
                        help="Repetitions per cell (default 100,000, or the environment variable OC_REPS).")
    reps = parser.parse_args().reps
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    rule = os.path.join(os.path.dirname(os.path.abspath(__file__)), "metatoken_decision.py")
    with open(rule, "rb") as file:
        rule_sha1 = hashlib.sha1(file.read()).hexdigest()
    print(f"REPS {reps} per cell; rule: metatoken_decision.py (sha1 {rule_sha1}); generator seed {SEED}; "
          f"numpy {np.__version__}")
    print("Units: seed SD of each endpoint. dB = SESOI of B; dF = max(floor, 2.5 s_p(F)).")

    # ------------------------------------------------------------------------------------------------------------
    print("\n=== 1. One claim, base model (rho 0, r_BF 0, equal SDs, F floor not binding): verdict shares ===")
    print(f"{'n':>2} {'dB':>4} {'scenario':18s} | HELPS  H_GI   OVMIX  HURT_B HURT_F HURT_2 NOEFF  INCONC | "
          f"YES    NO     false")
    base = base_model_table(reps, rng, print_rows=True)

    # ------------------------------------------------------------------------------------------------------------
    print("\n=== 2. Robustness: worst case over rho {0, 0.5}, r_BF {-0.5, 0, 0.5}, sd_ratio {1, 2}, floor {0, 5} ===")
    print("Per (n, dB): max false-directional rate per scenario, and min/max of P(NO_EFFECT | null), "
          "P(YES | +3), P(YES | +4)")
    grid = list(itertools.product((0.0, 0.5), (-0.5, 0.0, 0.5), (1.0, 2.0), (0.0, 5.0)))
    reps_r = max(reps // 4, 20_000)
    for n in (3, 5):
        for dB in (1.5, 2.0, 2.5, 3.0, 4.0):
            worst = {}
            ne, y3, y4 = [], [], []
            worst_cfg = {}
            for rho, r_bf, sdr, floor in grid:
                for name, eb, ef in scenarios(dB):
                    x = draw(rng, reps_r, n, eb, ef, rho=rho, r_bf=r_bf, sd_ratio=sdr)[0]
                    c = verdicts(x, dB, floor)
                    f = false_rate(name, c)
                    if f > worst.get(name, -1):
                        worst[name] = f
                        worst_cfg[name] = (rho, r_bf, sdr, floor)
                    if name == "null":
                        ne.append(klass(c)["NOEFF"])
                    if name == "real(+3,0)":
                        y3.append(klass(c)["YES"])
                    if name == "real(+4,0)":
                        y4.append(klass(c)["YES"])
            top = max(worst, key=worst.get)
            print(f"n {n} dB {dB:3.1f} | max false: " + ", ".join(f"{k} {v:.3f}" for k, v in worst.items()
                                                                   if v >= 0.005) +
                  f" | overall max {worst[top]:.3f} ({top}, rho/r_BF/sd/floor {worst_cfg[top]})"
                  f" | NOEFF|null {min(ne):.2f}-{max(ne):.2f} | YES|+3 {min(y3):.2f}-{max(y3):.2f}"
                  f" | YES|+4 {min(y4):.2f}-{max(y4):.2f}")

    # ------------------------------------------------------------------------------------------------------------
    print("\n=== 3. Family of the two claims (X, P): runs shared, r_T = cross-testbed correlation of run noise ===")
    print(f"{'n':>2} {'dB':>4} {'r_T':>4} {'rho':>4} | null: any-false  both-NOEFF  >=1-NOEFF | "
          f"+3 both: both-YES >=1-YES any-false | X +3, P null: X-YES P-false")
    for n in (3, 5):
        for dB in (2.0, 2.5, 3.0):
            for r_t in (0.0, 0.5):
                for rho in (0.0, 0.5):
                    x = draw(rng, reps, n, 0.0, 0.0, rho=rho, n_testbeds=2, r_t=r_t)
                    c = verdicts(x, dB, 0.0)
                    anyf = np.isin(c, DIRECTIONAL).any(0).mean()
                    both_ne = (c == C["NO_EFFECT"]).all(0).mean()
                    one_ne = (c == C["NO_EFFECT"]).any(0).mean()
                    x = draw(rng, reps, n, 3.0, 0.0, rho=rho, n_testbeds=2, r_t=r_t)
                    c = verdicts(x, dB, 0.0)
                    both_y = np.isin(c, YES).all(0).mean()
                    one_y = np.isin(c, YES).any(0).mean()
                    anyf3 = np.isin(c, NO).any(0).mean()
                    xs = draw(rng, reps, n, 0.0, 0.0, rho=rho, n_testbeds=2, r_t=r_t)
                    xs[0, ..., 2] += 3.0
                    c = verdicts(xs, dB, 0.0)
                    print(f"{n:2d} {dB:4.1f} {r_t:4.1f} {rho:4.1f} | {anyf:15.4f} {both_ne:11.3f} {one_ne:10.3f} | "
                          f"{both_y:17.3f} {one_y:7.3f} {anyf3:9.4f} | {np.isin(c[0], YES).mean():12.3f} "
                          f"{np.isin(c[1], DIRECTIONAL).mean():7.4f}")

    # ------------------------------------------------------------------------------------------------------------
    print("\n=== 4. TOST size and magnitude over-claims (base model) ===")
    print("P(NO_EFFECT | true effect = +dB or -dB) must be <= 0.05 (TOST); P(YES | effect = dB/2) = over-claims of a "
          "sub-SESOI effect (direction right, size not)")
    for n in (3, 5):
        for dB in (1.5, 2.0, 2.5, 3.0, 4.0):
            rates = []
            for eff in (dB, -dB):
                x = draw(rng, reps, n, eff, 0.0)[0]
                rates.append((verdicts(x, dB, 0.0) == C["NO_EFFECT"]).mean())
            x = draw(rng, reps, n, dB / 2, 0.0)[0]
            over = np.isin(verdicts(x, dB, 0.0), YES).mean()
            print(f"n {n} dB {dB:3.1f} | NOEFF at +dB {rates[0]:.4f}, at -dB {rates[1]:.4f} | YES at dB/2 {over:.4f}")

    # ------------------------------------------------------------------------------------------------------------
    print("\n=== 5. Seed-count gate (registered): from the 3 A0 seeds only, extend to 5 seeds if dB < 2.5 SD(B_A0) ===")
    print(f"{'dB':>4} {'scenario':18s} | P(extend) | fixed-3: NOEFF YES false | gated: NOEFF YES false | "
          f"fixed-5: NOEFF YES false | gated NOEFF at +dB")
    for dB in (1.5, 2.0, 2.5, 3.0, 4.0):
        for name, eb, ef in (("null", 0.0, 0.0), ("real(+3,0)", 3.0, 0.0), ("real(+4,0)", 4.0, 0.0),
                             ("guard_harm(0,-5)", 0.0, -5.0)):
            x = draw(rng, reps, 5, eb, ef)[0]
            s_a0 = x[:, :3, 0].std(axis=1, ddof=1)
            extend = dB < md.POWER_GATE_RATIO * s_a0
            c3 = verdicts(x, dB, 0.0, n=3)
            c5 = verdicts(x, dB, 0.0, n=5)
            cg = np.where(extend, c5, c3)
            row = []
            for c in (c3, cg, c5):
                k = klass(c)
                row.append(f"{k['NOEFF']:.3f} {k['YES']:.3f} {false_rate(name, c):.4f}")
            xb = draw(rng, reps, 5, dB, 0.0)[0]
            eb_ = dB < md.POWER_GATE_RATIO * xb[:, :3, 0].std(axis=1, ddof=1)
            cgb = np.where(eb_, verdicts(xb, dB, 0.0, n=5), verdicts(xb, dB, 0.0, n=3))
            print(f"{dB:4.1f} {name:18s} | {extend.mean():9.3f} | {row[0]:>23s} | {row[1]:>22s} | {row[2]:>23s} | "
                  f"{(cgb == C['NO_EFFECT']).mean():.4f}")

    # ------------------------------------------------------------------------------------------------------------
    print("\n=== 5b. Family of the two claims under the gate (extend both if EITHER testbed's gate fires) ===")
    print(f"{'dB_X':>4} {'dB_P':>4} {'r_T':>4} | P(extend) | null: any-false both-NOEFF >=1-NOEFF | "
          f"+3 both: both-YES >=1-YES | X +3 / P null: X-YES P-false | TOST size (both at +dB): any-NOEFF")
    for dBx, dBp in ((2.0, 2.0), (2.5, 2.5), (3.0, 3.0), (2.0, 4.0), (1.5, 3.0)):
        for r_t in (0.0, 0.5):
            res = []
            for eff in ((0.0, 0.0), (3.0, 3.0), (3.0, 0.0), (dBx, dBp)):
                x = draw(rng, reps, 5, 0.0, 0.0, n_testbeds=2, r_t=r_t)
                x[0, ..., 2] += eff[0]
                x[1, ..., 2] += eff[1]
                ext = ((dBx < md.POWER_GATE_RATIO * x[0, :, :3, 0].std(axis=1, ddof=1)) |
                       (dBp < md.POWER_GATE_RATIO * x[1, :, :3, 0].std(axis=1, ddof=1)))
                cx = np.where(ext, verdicts(x[0], dBx, 0.0, n=5), verdicts(x[0], dBx, 0.0, n=3))
                cp = np.where(ext, verdicts(x[1], dBp, 0.0, n=5), verdicts(x[1], dBp, 0.0, n=3))
                res.append((ext.mean(), cx, cp))
            e0, cx, cp = res[0]
            nul = (f"{(np.isin(cx, DIRECTIONAL) | np.isin(cp, DIRECTIONAL)).mean():.4f} "
                   f"{((cx == C['NO_EFFECT']) & (cp == C['NO_EFFECT'])).mean():.3f} "
                   f"{((cx == C['NO_EFFECT']) | (cp == C['NO_EFFECT'])).mean():.3f}")
            _, cx3, cp3 = res[1]
            both = (f"{(np.isin(cx3, YES) & np.isin(cp3, YES)).mean():.3f} "
                    f"{(np.isin(cx3, YES) | np.isin(cp3, YES)).mean():.3f}")
            _, cxs, cps = res[2]
            one = f"{np.isin(cxs, YES).mean():.3f} {np.isin(cps, DIRECTIONAL).mean():.4f}"
            _, cxb, cpb = res[3]
            tost = f"{((cxb == C['NO_EFFECT']) | (cpb == C['NO_EFFECT'])).mean():.4f}"
            print(f"{dBx:4.1f} {dBp:4.1f} {r_t:4.1f} | {e0:9.3f} | {nul:>36s} | {both:>17s} | {one:>17s} | {tost}")

    # ------------------------------------------------------------------------------------------------------------
    print("\n=== 6. Sign rule at n = 5: all 5 vs at most 1 discordant (base model) ===")
    for dB in (2.0, 2.5, 3.0):
        for name, eb, ef in (("null", 0.0, 0.0), ("real(+3,0)", 3.0, 0.0), ("guard_harm(0,-5)", 0.0, -5.0)):
            x = draw(rng, reps, 5, eb, ef)[0]
            out = []
            for k in (0, 1):
                c, _ = md.contrast_verdicts(x[..., 2], x[..., 0], x[..., 3], x[..., 1], delta_B=dB,
                                            guard_floor=0.0, n_discordant=k)
                kk = klass(c)
                out.append(f"k={k}: YES {kk['YES']:.3f} NO {kk['NO']:.3f} false {false_rate(name, c):.4f}")
            print(f"dB {dB:3.1f} {name:18s} | " + " | ".join(out))

    # ------------------------------------------------------------------------------------------------------------
    print("\n=== 7. Interval choice for the primary (base model, n = 3): pooled (df 4) vs paired (df 2) ===")
    for dB in (2.0, 2.5, 3.0):
        for rho in (0.0, 0.5, 0.8):
            for name, eb in (("null", 0.0), ("real(+3,0)", 3.0)):
                x = draw(rng, reps, 3, eb, 0.0, rho=rho)[0]
                res = []
                for iv in ("pooled", "paired"):
                    c, _ = md.contrast_verdicts(x[..., 2], x[..., 0], x[..., 3], x[..., 1], delta_B=dB,
                                                interval=iv, guard_floor=0.0)
                    kk = klass(c)
                    res.append(f"{iv}: NOEFF {kk['NOEFF']:.3f} YES {kk['YES']:.3f} false {false_rate(name, c):.4f}")
                print(f"dB {dB:3.1f} rho {rho:3.1f} {name:10s} | " + " | ".join(res))
    print("\n=== Registered table (design section 10.6; base model of section 1) ===")
    print(f"{'seeds':>5} {'dB':>4} | NO_EFFECT|null  YES|+3  YES|+4  false|null")
    for (n, dB), row in registered_table(base).items():
        print(f"{n:5d} {dB:4.1f} | {row['NO_EFFECT_null']:14.3f} {row['YES_plus3']:7.3f} {row['YES_plus4']:7.3f} "
              f"{row['false_null']:11.3f}")
    print(f"\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
