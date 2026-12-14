"""
Summary of the metatoken integration test: the calibration on the no-token runs (stage calibrate) and the registered
verdicts (stage verdict), from the metric files of metatoken_integration_metrics.py (MI_ROOT/metrics) with the rule of
metatoken_decision.py. Writes into MI_ROOT/summary.

Common steps: the runs are mapped to (arm, seed) through the manifests (registry runs.arms; A0 / A2 use runs.seeds,
A1 runs.base_seeds); the registry's seeds must equal metatoken_decision.REGISTERED_SEEDS. Every metric file read must be
current: its embedding record unchanged (sha256) and still made from the run's checkpoint and training genes, its
contrast definition that of the registry, and per contrast one scored_cells_sha256 and one strata_sha256 over every
run, mode, embedding and space; every embedding record read must come from one checkpoint epoch and one GPU model. A
missing seed is an error, never dropped: a comparison none of whose runs is scored yet (e.g. Phase 1b before its metric
jobs) is listed as not scored; a partly scored one (some seeds or REF rows only) refuses the stage if it is the primary
comparison of an evaluated claim, and is otherwise listed as not scored with the missing seeds (not compared).

Stage calibrate (after the A0 metric jobs, before the registration R2; reads A0 files only and refuses any other): per
contrast the Harmony gap G per seed (B of the registered anchor, r1.sesoi_anchor or harmony, minus B of A0 in the
neighbourhood PCA-50) and its mean, the SESOI dB = sesoi_b(G), testability (G >= 0.05, and for a primary contrast at
least 2 units with a qualifying stratum), the offset and noise controls through the registered rule
(metatoken_decision.control_verdict: the offset control is the A0 offset added to the anchor space, judged against the
anchor, since B >= 0 caps the fall of an offset on A0 itself at B(A0); that A0-based reading is reported as
offset_at_floor, descriptive; an anchor whose mean B is at most dB is at the floor itself, anchor_at_floor: the control
cannot pass there and the verdict stage waives it for a verdict without a B call; the noise control is judged against
A0), the pseudo-batch reference, nmi_random and, for the xhs1022 technical groups, their inclusion
(G_g >= min_harmony_gap); for the primary contrast of each active claim the seed-count gate (skipped, with the reason
printed, for a primary that is not testable: only harm can be called there and NO EFFECT, which the gate serves, is out
of reach at any seed count), then the family gate. Every active claim is calibrated and gated together: a --claims list
that leaves one out is refused.
Writes calibration.json (deterministic: rerunning on the same inputs gives the same sha256; its inputs are the metric,
control and record files read, plus the unscorable-contrast reasons of the a0 markers; it pins the sha1 of
metatoken_decision.py and of this script and the sha256 of the registry without status and r2) and calibration.tsv, and
prints the R2 block to commit (calibration sha256, gates, seeds decision). An active claim whose primary contrast has no
A0 metrics is refused (record claims.<claim>.status not_tested first if its data cannot be prepared).

Stage verdict (needs registry status calibrated, r2.calibration_sha256 == sha256(calibration.json), the calibration's
inputs unchanged, its claims the registry's active claims, and the decision rule, this script and the registry it pins
unchanged: the sha1 of metatoken_decision.py and of this script (its verdict rules and answer texts) and the sha256 of
the registry without status and r2; if the family gate fired and the registry still has 3 seeds, a reason in
r2.gate_override; --claims restricts the claims answered, the others are listed as not evaluated; read lock, design
section 10.4: summary/verdict_lock.json keeps one reading per calibration a verdict was read with (its calibration
sha256, seeds, answers and label), the first verdict writes it, and a verdict on a calibration not read before, a
registration after reading, is refused unless r2.post_reading_registration labels it with a label no earlier reading
used, which claims.json then stores and every answer text prints with the earlier readings): the primary test of each
claim, C2 = A2 PAD - A0 NONE on its primary contrast (neighbourhood PCA-50, pooled interval); secondary comparisons with
the paired interval, with the primary test's guard margin dF on a claim's primary contrast (in every embedding x space)
and dF from A0 NONE and A2 PAD of the contrast itself elsewhere: C1 = A1 PAD - A0, C3 = mean over the REF rows of A1
REF - A0 (per-REF verdicts as flags), PADcost = A1 PAD - A1 REF_mean, A2 REF_mean - A0 (descriptive), MATCH - REF_mean
for A1 and A2 (cell sets with MATCH), C2 on every other contrast, the xhs1022 combined contrast (technical groups with
G_g >= 0.05) plus each group, and C2 in cell_emb_layer_3 x PCA-50 and neighborhood_emb_layer_3 x raw on the primary
contrasts. Preconditions (metatoken_decision.apply_preconditions): offset control (at the anchor's B floor waived for a
verdict without a B call: UNTESTABLE, HURTS_BIOLOGY), hook (expected_output_ok of every record used, MONCHECK of the
PAD / NONE job, IDCHECK of the keep-mode job) and NMI_within of every arm above nmi_random; a failed noise control
downgrades HELPS. The mechanism of each token arm on town_pairs (metatoken_decision.mechanism_call; ABSORPTION = an
identity code and the claim's answer YES). The claim answer is the primary verdict; secondaries only add flags. Writes
verdicts.tsv, claims.json, mechanism.tsv and summary_record.json (last), and prints the registered answer texts.

Usage:
    python summarize_metatoken_integration.py --registry metatoken_testbeds/registry.yaml --mi_root $MI_ROOT \\
        --manifest_file_path $ARTIFACT_FOLDER_PATH/manifest.tsv --stage calibrate|verdict [--claims X P]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metatoken_decision as md  # noqa: E402
from eval_utils import write_json  # noqa: E402
from metatoken_integration_metrics import (EMBEDDINGS, Refusal, anchor_of, arm_seeds,  # noqa: E402
                                           definition_sha256, job_check_problems, job_record_path, load_registry,
                                           marker_path, metatoken_runs, normalize_gpu_name, read_json, read_manifests,
                                           ref_modes, repro_commit, run_input_problems, run_inputs, sha1_file,
                                           sha256_file, write_text_atomic)

CALIBRATION_FORMAT = "terra_metatoken_calibration_v1"
SUMMARY_FORMAT = "terra_metatoken_summary_v1"
LOCK_FORMAT = "terra_metatoken_verdict_lock_v2"
# The registered decision rule and this summary (its verdict-stage rules and answer texts): calibration.json records
# their sha1, the verdict stage refuses another one
RULE_FILE = HERE / "metatoken_decision.py"
SUMMARY_FILE = Path(__file__).resolve()
PRIMARY_SCORING = ("neighborhood", "pca50")
VARIANT_SCORINGS = (("cell", "pca50"), ("neighborhood", "raw"))
BATCH_WORDS = {"X": "platforms", "P": "gene panels"}
# Manuscript actions of the registered answer texts: only claim X (cross-assay) bears on the paper's integration credit
# (MS ¶51, ¶95; SI ¶7, ¶29); claim P (within Xenium, across gene panels) can neither support nor refute it (critique
# issue 1), so its NO EFFECT and NO texts state the within-Xenium finding only
NO_EFFECT_ACTION = {"X": "Remove the integration credit (MS ¶51, ¶95; SI ¶7, ¶29).",
                    "P": "No within-Xenium cross-panel benefit; this does not bear on the cross-assay credit "
                         "(claim X)."}
NO_ACTION = {"X": "Remove the credit and report the harm",
             "P": "The token harms within-Xenium cross-panel integration: report it"}
VERDICT_COLUMNS = ["claim", "contrast", "comparison", "arm", "reference", "embedding", "space", "interval", "seeds",
                   "G", "testable", "dB", "dF", "mean_dB", "ci95_dB_lo", "ci95_dB_hi", "ci90_dB_lo", "ci90_dB_hi",
                   "mean_dF", "ci95_dF_lo", "ci95_dF_hi", "ci90_dF_lo", "ci90_dF_hi", "per_seed_dB", "per_seed_dF",
                   "verdict", "answer", "paired_verdict", "flags"]
CALIBRATION_COLUMNS = ["contrast", "role", "claim", "seeds", "units", "G", "G_per_seed", "dB", "testable",
                       "offset_verdict", "offset_ok", "offset_at_floor", "noise_verdict", "noise_ok", "B_A0_mean",
                       "B_pseudo", "nmi_random", "included", "extend_to_5_seeds", "sd_B_a0", "gate_ratio",
                       "gate_skipped"]
# Comparisons that feed a claim's secondary_disagreement flags (descriptive and within-model ones do not)
FLAG_COMPARISONS = ("C2", "C1", "C3", "C2_combined")
CANNOT_BE_SUPPORTED = ("own tokens for new data (held-out rows are untrained)",
                       "parity with Harmony or scVI unless shown",
                       "section identity versus a register effect (needs the Phase-2 presence control)",
                       "full scale")


def fmt(value, digits: int = 6) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    try:
        return f"{float(value):.{digits}g}"
    except (TypeError, ValueError):
        return str(value)


def tsv(rows: list[dict], columns: list[str]) -> str:
    lines = ["\t".join(columns)]
    for row in rows:
        lines.append("\t".join(" ".join(str(row.get(c, "")).split()) for c in columns))
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------------------------------------------------
# Reading the metric files
# ----------------------------------------------------------------------------------------------------------------------
class PartialSide(Refusal):
    """A comparison side scored for some of its registered seeds (or REF rows) but not all: the comparison cannot be
    made (a missing seed is never dropped). The primary comparison of an evaluated claim refuses the stage; any other
    comparison is listed as not scored."""


class Store:
    """Reads (and checks) the metric, control and mechanism files and the embedding records behind them; records the
    sha256 of every file read and the facts the common assertions need."""

    def __init__(self, registry: dict, mi_root, runs: list[dict], allowed_arms=("A0", "A1", "A2")):
        self.registry = registry
        self.mi_root = Path(mi_root)
        self.runs = {(r["arm"], r["seed"]): r for r in runs}
        self.allowed = tuple(allowed_arms)
        self.read = {}
        self.hashes = {}
        self.records = {}
        self.epochs = {}
        self.gpus = {}
        self.code = {}
        self.cache = {}
        self.current_inputs = {}
        self.unscorable_used = {}

    def run(self, arm: str, seed: int) -> dict:
        if arm not in self.allowed:
            raise Refusal(f"this stage reads {self.allowed} files only, not {arm}")
        run = self.runs.get((arm, int(seed)))
        if run is None:
            raise Refusal(f"no manifest run of arm {arm} with seed {seed}: a missing seed is an error (never dropped)")
        return run

    def _read(self, path: Path) -> dict:
        key = str(path)
        if key not in self.cache:
            self.read[key] = sha256_file(path)
            self.cache[key] = read_json(path)
        return self.cache[key]

    def _check_identity(self, data: dict, path: Path, run: dict, cid: str):
        for key, value in (("run_id", run["run_id"]), ("arm", run["arm"]), ("seed", run["seed"])):
            if data.get(key) != value:
                raise Refusal(f"{path} holds {key} {data.get(key)!r}, expected {value!r}")
        if data.get("contrast") != cid:
            raise Refusal(f"{path} holds contrast {data.get('contrast')!r}")
        current = definition_sha256(self.registry["contrasts"][cid])
        if data.get("contrast_definition_sha256") != current:
            raise Refusal(f"{path} was computed for another definition of contrast {cid} (registry changed): rerun "
                          "the metric jobs")
        seen = self.hashes.setdefault(cid, {"scored_cells_sha256": data.get("scored_cells_sha256"),
                                            "strata_sha256": data.get("strata_sha256"), "first": str(path)})
        for key in ("scored_cells_sha256", "strata_sha256"):
            if data.get(key) != seen[key]:
                raise Refusal(f"{key} of {path} differs from {seen['first']}: the runs and modes of contrast {cid} "
                              "were not scored on the same cells / strata")

    def record(self, run: dict, cell_set: str, mode: str, expected_sha: str | None) -> dict:
        """The embedding record behind a metric file (its sha256 must be the metric file's input)."""
        path = self.mi_root / "embeddings" / run["run_id"] / cell_set / mode / "record.json"
        if not path.is_file():
            raise Refusal(f"{path} is missing")
        record = self._read(path)
        if expected_sha is not None and self.read[str(path)] != expected_sha:
            raise Refusal(f"{path} changed after the metrics were computed (stale metric files): rerun the metric job "
                          f"of {run['run_id']}")
        key = (run["run_id"], cell_set, mode)
        if key not in self.records:
            if run["run_id"] not in self.current_inputs:
                self.current_inputs[run["run_id"]] = run_inputs(self.registry, run)
            problems = run_input_problems(record, self.current_inputs[run["run_id"]])
            if problems:
                raise Refusal(f"{path} was not made from the run's current inputs ({'; '.join(problems)}): embed it "
                              "again and rerun the metric job")
            self.records[key] = record
            self.epochs[str(path)] = (record.get("run") or {}).get("loaded_epoch")
            terra = record.get("terra") or {}
            self.gpus[str(path)] = normalize_gpu_name(terra.get("gpu_name_normalized") or terra.get("gpu_name"))
            self.code.setdefault("embedding_repro_commits", set()).add((record.get("code") or {}).get("repro_commit"))
        return record

    def metric(self, arm: str, seed: int, cid: str, mode: str, stem: str, space: str) -> dict | None:
        run = self.run(arm, seed)
        path = self.mi_root / "metrics" / run["run_id"] / cid / mode / f"{stem}.{space}.json"
        if not path.is_file():
            return None
        data = self._read(path)
        self._check_identity(data, path, run, cid)
        if data.get("mode") != mode or data.get("embedding") != EMBEDDINGS[stem] or data.get("space") != space:
            raise Refusal(f"{path} holds mode / embedding / space {data.get('mode')} / {data.get('embedding')} / "
                          f"{data.get('space')}")
        entry = self.registry["contrasts"][cid]
        record = self.record(run, entry["cell_set"], mode, (data.get("inputs") or {}).get("embedding_record_sha256"))
        data["_record"] = record
        data["_run"] = run
        self.code.setdefault("metric_code", set()).add(json.dumps(data.get("code") or {}, sort_keys=True))
        return data

    def controls(self, seed: int, cid: str) -> dict | None:
        run = self.run("A0", seed)
        path = self.mi_root / "metrics" / run["run_id"] / cid / "controls.json"
        if not path.is_file():
            return None
        data = self._read(path)
        self._check_identity(data, path, run, cid)
        self.record(run, self.registry["contrasts"][cid]["cell_set"], "NONE",
                    (data.get("inputs") or {}).get("embedding_record_sha256"))
        return data

    def mechanism(self, arm: str, seed: int) -> dict | None:
        run = self.run(arm, seed)
        path = self.mi_root / "metrics" / run["run_id"] / "mechanism.json"
        if not path.is_file():
            return None
        data = self._read(path)
        mech = self.registry.get("mechanism") or {}
        cid = mech.get("contrast")
        contrast = self.registry["contrasts"].get(cid)
        if (data.get("run_id") != run["run_id"] or data.get("mechanism_definition_sha256") != definition_sha256(mech)
                or contrast is None or data.get("contrast_definition_sha256") != definition_sha256(contrast)):
            raise Refusal(f"{path} is not current (run, mechanism or {cid} definition differs): rerun stage 1b")
        seen = self.hashes.get(cid)
        if seen and (data.get("scored_cells_sha256"), data.get("strata_sha256")) != (seen["scored_cells_sha256"],
                                                                                    seen["strata_sha256"]):
            raise Refusal(f"{path} was computed on other cells / strata of {cid} than its metric files")
        for mode, item in ((data.get("inputs") or {}).get("modes") or {}).items():
            self.record(run, data["cell_set"], mode, item.get("embedding_record_sha256"))
        return data

    def unscorable(self, cid: str, seeds) -> str | None:
        """The reason every A0 run's complete_a0.json gives for not scoring a contrast (no qualifying stratum). The
        markers are not calibration inputs (a rerun of an unchanged job rewrites them): the reasons used are kept in
        unscorable_used, and the verdict stage checks that the markers still give them."""
        reasons = {}
        for seed in seeds:
            path = marker_path(self.mi_root, self.run("A0", seed)["run_id"], "a0")
            if not path.is_file():
                return None
            reason = (read_json(path).get("unscorable_contrasts") or {}).get(cid)
            if reason is None:
                return None
            reasons[str(path)] = reason
        for path, reason in reasons.items():
            self.unscorable_used.setdefault(path, {})[cid] = reason
        return next(iter(reasons.values()), None)

    def job_check(self, run_id: str, record: dict, mode: str) -> list[str]:
        """Problems of the hook checks behind an embedding record: expected_output_ok, and MONCHECK (PAD / NONE) or
        IDCHECK (keep modes) of the job that wrote it (job_<lsf_job_id>.json next to the run's embeddings). The metric
        job checks the same before it scores; this is read again for the verdict."""
        problems = []
        if (record.get("hook") or {}).get("expected_output_ok") is not True:
            problems.append(f"{run_id}/{mode}: hook expected_output_ok is not true")
        path = job_record_path(self.mi_root, run_id, record)
        job = self._read(path) if path.is_file() else None
        return problems + [f"{run_id}/{mode}: {p}" for p in job_check_problems(job, path.name, mode)]

    def assert_common(self):
        epochs = {e for e in self.epochs.values()}
        if len(epochs) > 1:
            raise Refusal(f"the embedding records come from several checkpoint epochs {sorted(map(str, epochs))}")
        gpus = {g for g in self.gpus.values()}
        if len(gpus) > 1:
            raise Refusal(f"the embedding records come from several GPU models {sorted(gpus)}")
        return {"loaded_epoch": next(iter(epochs)) if epochs else None, "gpu": next(iter(gpus)) if gpus else None}


def side(store: Store, arm: str, mode: str, seeds, cid: str, stem: str, space: str) -> dict | None:
    """Per-seed values of one arm and mode on a contrast (mode 'REF_mean': the mean over the REF rows): B, F,
    NMI_within (neighbourhood PCA-50 of the same mode), the records used. None if none of its runs is scored; a
    partly scored side raises PartialSide (a missing seed is never dropped)."""
    modes = ref_modes(store.registry) if mode == "REF_mean" else [mode]
    per_mode = {}
    for m in modes:
        metrics = [store.metric(arm, s, cid, m, stem, space) for s in seeds]
        if all(x is None for x in metrics):
            per_mode[m] = None
            continue
        missing = [s for s, x in zip(seeds, metrics) if x is None]
        if missing:
            raise PartialSide(f"{arm} {m} on {cid} ({stem}.{space}) lacks seeds {missing}: a missing seed is an error")
        per_mode[m] = metrics
    if all(v is None for v in per_mode.values()):
        return None
    absent = [m for m, v in per_mode.items() if v is None]
    if absent:
        raise PartialSide(f"{arm} on {cid} ({stem}.{space}) has some REF rows scored and not {absent}")
    out = {"modes": modes, "metrics": per_mode, "B_by_mode": {}, "F_by_mode": {}, "nmi_by_mode": {}}
    for m, metrics in per_mode.items():
        out["B_by_mode"][m] = np.array([x["endpoints"]["B"] for x in metrics], float)
        out["F_by_mode"][m] = np.array([x["endpoints"]["F"] for x in metrics], float)
        nmi_metrics = metrics if (stem, space) == PRIMARY_SCORING else [
            store.metric(arm, s, cid, m, *PRIMARY_SCORING) for s in seeds]
        out["nmi_by_mode"][m] = np.array([np.nan if x is None else x["endpoints"].get("NMI_within", np.nan)
                                          for x in nmi_metrics], float)
    out["B"] = md.ref_average(out["B_by_mode"]) if mode == "REF_mean" else out["B_by_mode"][mode]
    out["F"] = md.ref_average(out["F_by_mode"]) if mode == "REF_mean" else out["F_by_mode"][mode]
    out["units"] = per_mode[modes[0]][0].get("units") or []
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Stage calibrate
# ----------------------------------------------------------------------------------------------------------------------
def active_claims(registry: dict) -> list[str]:
    """The claims of the registry whose status is not not_tested, in registry order."""
    return [claim for claim, spec in (registry.get("claims") or {}).items()
            if str((spec or {}).get("status", "active")) != "not_tested"]


def selected_claims(registry: dict, wanted) -> list[str]:
    """The active claims that --claims names (every active claim without it); an unknown or not_tested claim is
    refused."""
    active = active_claims(registry)
    if not wanted:
        return active
    known = list(registry.get("claims") or {})
    unknown = [c for c in wanted if c not in known]
    if unknown:
        raise Refusal(f"unknown claims {unknown} (the registry's claims: {known})")
    inactive = [c for c in wanted if c not in active]
    if inactive:
        raise Refusal(f"claims {inactive} have status not_tested in the registry")
    return [c for c in active if c in wanted]


def check_claims(registry: dict):
    """Every active claim names a primary contrast of the registry (role primary, the same claim)."""
    for claim in active_claims(registry):
        cid = (registry["claims"][claim] or {}).get("primary_contrast")
        entry = registry["contrasts"].get(cid) or {}
        if entry.get("role") != "primary" or entry.get("claim") != claim:
            raise Refusal(f"claim {claim}: its primary_contrast {cid!r} is not a contrast of the registry with role "
                          f"primary and claim {claim}")


def untestable_cause(item: dict) -> str:
    """Why a calibrated contrast is not testable: no qualifying stratum (the a0 markers' reason), a Harmony gap below
    HARMONY_GAP_MIN, too few qualifying units."""
    if item.get("untestable_reason"):
        return f"no qualifying stratum ({item['untestable_reason']})"
    causes = []
    if "G" in item and not bool(md.testable(item["G"])):
        causes.append(f"Harmony gap G {item['G']:.4f} < {md.HARMONY_GAP_MIN}")
    if not item.get("enough_units", True):
        causes.append(f"{item.get('units')} qualifying unit(s) < {md.MIN_UNITS_PRIMARY}")
    return "; ".join(causes) or "not testable"


def gate_text(claim: str, gate: dict) -> str:
    """One primary's seed gate as printed by calibrate."""
    if gate.get("skipped"):
        return f"{claim} skipped ({gate['skipped']})"
    return (f"{claim} {'FIRES' if gate.get('extend_to_5_seeds') else 'does not fire'} (dB {gate['delta_B']:.4f}, SD "
            f"{gate['sd_B_a0']:.4f}, ratio {gate['ratio']:.2f})")


def registry_rules_sha256(registry: dict) -> str:
    """sha256 of the registry without status and r2 (canonical JSON of the loaded registry): the rules, runs, cell sets,
    contrasts, claims and R1 outcomes a calibration is made under. R2 adds only status and r2, so the verdict stage
    refuses any other change made after the calibration."""
    return definition_sha256({key: value for key, value in registry.items() if key not in ("status", "r2")})


def check_registry_seeds(registry: dict):
    seeds = tuple(int(s) for s in registry["runs"].get("seeds") or [])
    if seeds != tuple(md.REGISTERED_SEEDS):
        raise Refusal(f"registry runs.seeds {seeds} differ from metatoken_decision.REGISTERED_SEEDS "
                      f"{md.REGISTERED_SEEDS}: both change together, in a registration commit")


def calibrate(args, registry: dict, runs: list[dict]) -> int:
    # The readings of the read lock (a malformed lock refuses before anything is written)
    lock_path = Path(args.mi_root) / "summary" / "verdict_lock.json"
    readings = lock_readings(lock_path)
    store = Store(registry, args.mi_root, runs, allowed_arms=("A0",))
    seeds = arm_seeds(registry, "A0")
    md.check_seeds(seeds)
    anchor = anchor_of(registry)
    claims = active_claims(registry)
    left_out = [c for c in claims if c not in selected_claims(registry, args.claims)]
    if left_out:
        raise Refusal(f"--claims leaves out the active claims {left_out}: the calibration gates every active claim "
                      "together (the family seed gate needs every primary calibrated). Omit --claims, or record "
                      "claims.<claim>.status not_tested in the registry (a user decision) before R2")
    primaries = {registry["claims"][c]["primary_contrast"]: c for c in claims}
    contrasts, not_scored = {}, {}
    for cid, entry in registry["contrasts"].items():
        metrics = [store.metric("A0", s, cid, "NONE", *PRIMARY_SCORING) for s in seeds]
        controls = [store.controls(s, cid) for s in seeds]
        if all(m is None for m in metrics) and all(c is None for c in controls):
            reason = store.unscorable(cid, seeds)
            if cid in primaries and reason is None:
                raise Refusal(f"claim {primaries[cid]}: its primary contrast {cid} has no A0 metrics (run the a0 "
                              f"metric jobs; if its data cannot be prepared, record claims.{primaries[cid]}.status "
                              "not_tested in the registry before R2)")
            if reason is not None:
                contrasts[cid] = {"role": entry.get("role"), "claim": entry.get("claim"), "units": 0,
                                  "testable": False, "untestable_reason": reason, "seeds": seeds}
            else:
                not_scored[cid] = "no A0 metrics"
            continue
        missing = [s for s, m, c in zip(seeds, metrics, controls) if m is None or c is None]
        if missing:
            raise Refusal(f"contrast {cid}: the A0 metrics or controls of seeds {missing} are missing (a missing seed "
                          "is an error)")
        for m, c in zip(metrics, controls):
            if abs(float(c["A0"]["B"]) - float(m["endpoints"]["B"])) > 1e-9:
                raise Refusal(f"contrast {cid}: controls.json and the NONE metrics of {m['run_id']} disagree on B")
            if c.get(anchor) is None:
                raise Refusal(f"contrast {cid}: controls.json of {m['run_id']} has no {anchor} control (the registered "
                              f"anchor; {c.get('harmony_skipped', 'harmonypy missing?')})")
            on_anchor = c.get("offset_anchor") or {}
            a0_norm = np.isclose(float(on_anchor.get("norm", np.nan)), float(c["offset"]["norm"]), rtol=1e-9, atol=0)
            if on_anchor.get("anchor") != anchor or not a0_norm:
                raise Refusal(f"contrast {cid}: controls.json of {m['run_id']} has no offset control on the {anchor} "
                              f"anchor with the A0 offset norm (offset_anchor {c.get('offset_anchor')!r}): rerun the "
                              "a0 metric job")
        B_a0 = np.array([m["endpoints"]["B"] for m in metrics], float)
        F_a0 = np.array([m["endpoints"]["F"] for m in metrics], float)
        G_per_seed = np.array([c[anchor]["B"] - c["A0"]["B"] for c in controls], float)
        G = float(G_per_seed.mean())
        units = list(metrics[0].get("units") or [])
        enough = len(units) >= md.MIN_UNITS_PRIMARY if entry.get("role") == "primary" else True
        item = {"role": entry.get("role"), "claim": entry.get("claim"), "cell_set": entry["cell_set"], "seeds": seeds,
                "runs": [m["run_id"] for m in metrics], "units": len(units), "unit_names": units,
                "enough_units": bool(enough), "anchor": anchor, "G_per_seed": G_per_seed.tolist(), "G": G,
                "delta_B": md.sesoi_b(G), "testable": bool(md.testable(G)) and bool(enough),
                "B_A0": B_a0.tolist(), "F_A0": F_a0.tolist(),
                "NMI_within_A0": [m["endpoints"].get("NMI_within") for m in metrics],
                "scored_cells_sha256": metrics[0]["scored_cells_sha256"], "strata_sha256": metrics[0]["strata_sha256"],
                "contrast_definition_sha256": metrics[0]["contrast_definition_sha256"]}
        per_control = {}
        for kind in ("harmony", "centring", "offset", "offset_anchor", "noise"):
            values = [c.get(kind) for c in controls]
            per_control[kind] = None if any(v is None for v in values) else {
                "B": [float(v["B"]) for v in values], "F": [float(v["F"]) for v in values]}
        item["controls"] = per_control
        # The registered offset control: the A0 offset on the anchor space against the anchor (B has room to fall there)
        ok, verdict = md.control_verdict("offset", per_control["offset_anchor"]["B"], per_control[anchor]["B"],
                                         per_control["offset_anchor"]["F"], per_control[anchor]["F"], G)
        item["offset"] = {"ok": bool(ok), "verdict": verdict, "reference": anchor,
                          "norm": [c["offset"].get("norm") for c in controls],
                          "anchor_at_floor": md.offset_control_at_floor(per_control[anchor]["B"], G)}
        ok, verdict = md.control_verdict("noise", per_control["noise"]["B"], B_a0, per_control["noise"]["F"], F_a0, G)
        item["noise"] = {"ok": bool(ok), "verdict": verdict, "rel_sd": [c["noise"].get("rel_sd") for c in controls],
                         "nmi_drop": [c["noise"].get("nmi_drop") for c in controls]}
        # Descriptive: the offset on A0 itself against A0. B >= 0, so it falls by at most mean B(A0) and cannot read
        # HURTS_BATCH once mean B(A0) <= dB ('at floor')
        ok, verdict = md.control_verdict("offset", per_control["offset"]["B"], B_a0, per_control["offset"]["F"], F_a0,
                                         G)
        item["offset_at_floor"] = {"verdict": verdict, "ok": bool(ok),
                                   "at_floor": bool(float(B_a0.mean()) <= md.sesoi_b(G))}
        pseudo = [(c.get("pseudo_batch") or {}).get("B_pseudo") for c in controls]
        item["pseudo_batch"] = {"B_pseudo": pseudo,
                                "mean": float(np.mean(pseudo)) if all(p is not None for p in pseudo) else None}
        nmi_random = [float(c["nmi_random"]) for c in controls]
        item["nmi_random"] = float(max(nmi_random))
        item["nmi_random_per_seed"] = nmi_random
        if entry.get("min_harmony_gap") is not None:
            item["min_harmony_gap"] = float(entry["min_harmony_gap"])
            item["included"] = bool(G >= float(entry["min_harmony_gap"]))
        if harmony := per_control.get("harmony"):
            item["harmony_versions"] = sorted({str((c.get("harmony") or {}).get("version")) for c in controls})
            item["harmony_gap_per_seed"] = [h - a for h, a in zip(harmony["B"], B_a0)]
        contrasts[cid] = item
    gates = {}
    for cid, claim in primaries.items():
        item = contrasts[cid]
        if "B_A0" not in item or not item.get("testable"):
            # The gate serves NO EFFECT, which an untestable primary cannot reach at any seed count (only harm can be
            # called there): it neither fires nor asks for Phase-2 runs. Recorded with the contrast (calibration.tsv
            # gate_skipped) also for a primary without a qualifying stratum
            gates[claim] = {"extend_to_5_seeds": False,
                            "skipped": f"not testable: {untestable_cause(item)}; NO EFFECT is out of reach at any "
                                       "seed count"}
            item["gate"] = gates[claim]
            continue
        gates[claim] = md.seed_count_gate(item["B_A0"], item["G"])
        item["gate"] = gates[claim]
    family = md.family_seed_gate(gates) if gates else {"extend_to_5_seeds": False, "per_testbed": {}}
    calibration = {"format": CALIBRATION_FORMAT, "anchor": anchor, "seeds": seeds,
                   "rule_sha1": sha1_file(RULE_FILE), "summary_sha1": sha1_file(SUMMARY_FILE),
                   "registry_rules_sha256": registry_rules_sha256(registry),
                   "runs": {str(s): store.run("A0", s)["run_id"] for s in seeds}, "claims": claims,
                   "primary_contrasts": {c: registry["claims"][c]["primary_contrast"] for c in claims},
                   "contrasts": contrasts, "not_scored": not_scored,
                   "gates": {"per_claim": gates, "family": family},
                   "registry_seeds": list(registry["runs"]["seeds"]), "inputs": dict(sorted(store.read.items())),
                   "unscorable_markers": dict(sorted(store.unscorable_used.items()))}
    calibration.update(store.assert_common())
    out_dir = Path(args.mi_root) / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "calibration.json"
    write_json(path, calibration)
    rows = []
    for cid, item in contrasts.items():
        gate = item.get("gate") or {}
        floor = item.get("offset_at_floor") or {}
        rows.append({"contrast": cid, "role": item.get("role"), "claim": item.get("claim") or "",
                     "seeds": ",".join(map(str, item.get("seeds", []))), "units": item.get("units"),
                     "G": fmt(item.get("G")), "G_per_seed": ",".join(fmt(v) for v in item.get("G_per_seed", [])),
                     "dB": fmt(item.get("delta_B")), "testable": item.get("testable"),
                     "offset_verdict": (item.get("offset") or {}).get("verdict", "")
                     + (" (B_anchor <= dB)" if (item.get("offset") or {}).get("anchor_at_floor") else ""),
                     "offset_ok": (item.get("offset") or {}).get("ok", ""),
                     "offset_at_floor": floor.get("verdict", "") + (" (B_A0 <= dB)" if floor.get("at_floor") else ""),
                     "noise_verdict": (item.get("noise") or {}).get("verdict", ""),
                     "noise_ok": (item.get("noise") or {}).get("ok", ""),
                     "B_A0_mean": fmt(np.mean(item["B_A0"])) if "B_A0" in item else "",
                     "B_pseudo": fmt((item.get("pseudo_batch") or {}).get("mean")),
                     "nmi_random": fmt(item.get("nmi_random")), "included": item.get("included", ""),
                     "extend_to_5_seeds": gate.get("extend_to_5_seeds", ""), "sd_B_a0": fmt(gate.get("sd_B_a0")),
                     "gate_ratio": fmt(gate.get("ratio")), "gate_skipped": gate.get("skipped", "")})
    write_text_atomic(out_dir / "calibration.tsv", tsv(rows, CALIBRATION_COLUMNS))
    sha = sha256_file(path)
    print(tsv(rows, CALIBRATION_COLUMNS))
    for cid, reason in not_scored.items():
        print(f"not calibrated: {cid} ({reason})")
    print(f"Wrote {path} (sha256 {sha}) and calibration.tsv.")
    print(f"Seed gate (dB < {md.POWER_GATE_RATIO} x SD(B over the A0 seeds) on either testable primary): "
          + ", ".join(gate_text(c, g) for c, g in gates.items())
          + f" -> family: {'EXTEND to 5 seeds' if family['extend_to_5_seeds'] else '3 seeds'}")
    print("\nR2 block to commit in metatoken_testbeds/registry.yaml (before any token arm is read):")
    r2_gates = ", ".join(f"{c}: {{extend_to_5_seeds: {str(g.get('extend_to_5_seeds')).lower()}"
                         + (f", ratio: {g['ratio']:.3f}" if "ratio" in g else "")
                         + (", skipped: not testable" if g.get("skipped") else "") + "}" for c, g in gates.items())
    decision = ("3 seeds (the family gate did not fire)" if not family["extend_to_5_seeds"] else
                "the family gate FIRED: extend runs.seeds and metatoken_decision.REGISTERED_SEEDS to [1000, 2000, "
                "3000, 4000, 5000] (Phase-2 runs of no_metatk and metatoken_dropout; re-calibrate), or record the "
                "user's reason in gate_override")
    read_before = bool(readings) and sha not in [r.get("calibration_sha256") for r in readings]
    print(f"r2:\n  calibration_sha256: {sha}\n  gate: {{{r2_gates}, family: "
          f"{str(family['extend_to_5_seeds']).lower()}}}\n  seeds_decision: \"{decision}\"\n  gate_override: null\n"
          + ("  post_reading_registration: \"<why this registration follows a verdict reading>\"\n" if read_before
             else "") + "status: calibrated")
    if read_before:
        used = [r["post_reading_registration"] for r in readings if r.get("post_reading_registration")]
        print(f"\nNOTE: a verdict was already read with {'; '.join(reading_text(r) for r in readings)} ({lock_path}). "
              "This calibration is a new registration after reading (adding seeds after reading is optional "
              "stopping): the verdict stage refuses it unless r2.post_reading_registration labels it with a label of "
              "its own" + (f" (not {', '.join(map(repr, used))}, already used)" if used else "")
              + ", and then prints the label and the earlier readings with every answer.")
    return 0


# ----------------------------------------------------------------------------------------------------------------------
# Stage verdict
# ----------------------------------------------------------------------------------------------------------------------
def verdict_row(claim, cid, comparison, arm, reference, stem, space, interval, seeds, record: dict) -> dict:
    lo95, hi95 = record.get("ci95_dB") or (None, None)
    lo90, hi90 = record.get("ci90_dB") or (None, None)
    flo95, fhi95 = record.get("ci95_dF") or (None, None)
    flo90, fhi90 = record.get("ci90_dF") or (None, None)
    return {"claim": claim or "", "contrast": cid, "comparison": comparison, "arm": arm, "reference": reference,
            "embedding": EMBEDDINGS.get(stem, stem), "space": space, "interval": interval,
            "seeds": ",".join(map(str, seeds)), "G": fmt(record.get("harmony_gap")),
            "testable": record.get("testable", ""), "dB": fmt(record.get("delta_B")), "dF": fmt(record.get("delta_F")),
            "mean_dB": fmt(record.get("mean_dB")), "ci95_dB_lo": fmt(lo95), "ci95_dB_hi": fmt(hi95),
            "ci90_dB_lo": fmt(lo90), "ci90_dB_hi": fmt(hi90), "mean_dF": fmt(record.get("mean_dF")),
            "ci95_dF_lo": fmt(flo95), "ci95_dF_hi": fmt(fhi95), "ci90_dF_lo": fmt(flo90), "ci90_dF_hi": fmt(fhi90),
            "per_seed_dB": ",".join(fmt(v) for v in record.get("per_seed_dB", [])),
            "per_seed_dF": ",".join(fmt(v) for v in record.get("per_seed_dF", [])),
            "verdict": record["verdict"], "answer": record.get("answer", ""),
            "paired_verdict": record.get("verdict_with_paired_interval", record["verdict"]),
            "flags": ";".join(record.get("flags", []))}


class Verdicts:
    """The comparisons of the verdict stage on top of a Store and the calibration. `primaries`: the primary contrasts
    of the active claims; `required`: those of the evaluated claims, whose primary comparison must be complete (a
    partly scored one refuses the stage; any other partly scored comparison is listed as not scored)."""

    def __init__(self, registry, store: Store, calibration: dict, primaries=(), required=()):
        self.registry = registry
        self.store = store
        self.cal = calibration["contrasts"]
        self.seeds = arm_seeds(registry, "A2")
        self.base_seeds = arm_seeds(registry, "A1")
        self.primaries = set(primaries)
        self.required = set(required)
        self.rows = []
        self.records = {}
        self.not_scored = []

    def seeds_of(self, arm):
        return self.base_seeds if arm == "A1" else self.seeds

    def guard_margin(self, cid, stem, space):
        """dF of a secondary comparison: on a claim's primary contrast the primary dF (neighbourhood PCA-50, whatever
        the comparison's embedding and space), on any other contrast its own guard_margin_f(F_A0 NONE, F_A2 PAD)."""
        if cid in self.primaries:
            stem, space = PRIMARY_SCORING
        a0 = side(self.store, "A0", "NONE", self.seeds, cid, stem, space)
        a2 = side(self.store, "A2", "PAD", self.seeds, cid, stem, space)
        if a0 is None or a2 is None:
            return None
        return float(md.guard_margin_f(a0["F"], a2["F"]))

    def preconditions(self, cid, sides, seeds_by_side) -> tuple[dict, list]:
        cal = self.cal[cid]
        flags, hook_problems, nmi_ok = [], [], True
        for (arm, s), seeds in zip(sides, seeds_by_side):
            for mode, metrics in s["metrics"].items():
                for seed, metric in zip(seeds, metrics):
                    hook_problems += self.store.job_check(metric["run_id"], metric["_record"], mode)
                nmi = s["nmi_by_mode"][mode]
                if not np.all(np.isfinite(nmi)) or not np.all(nmi > cal["nmi_random"]):
                    nmi_ok = False
                    flags.append(f"nmi_not_above_random:{arm}:{mode}")
        flags += [f"hook:{p}" for p in hook_problems]
        return {"offset_ok": bool(cal["offset"]["ok"]), "noise_ok": bool(cal["noise"]["ok"]),
                "hook_ok": not hook_problems, "nmi_above_random": nmi_ok,
                "anchor_at_floor": bool(cal["offset"].get("anchor_at_floor", False))}, flags

    def compare(self, claim, cid, comparison, arm, arm_mode, ref_arm, ref_mode, stem="neighborhood", space="pca50",
                interval=md.SECONDARY_INTERVAL, primary=False, extra_flags=None) -> dict | None:
        """One comparison (arm, mode) - (reference arm, mode) on a contrast; None if not scored yet."""
        if cid not in self.cal or "G" not in self.cal[cid]:
            if cid in self.cal and self.cal[cid].get("untestable_reason") and primary:
                reason = self.cal[cid]["untestable_reason"]
                record = {"verdict": "UNTESTABLE", "reason": reason, "flags": ["no_qualifying_stratum"],
                          "answer": (f"UNTESTABLE - fewer than {md.MIN_UNITS_PRIMARY} units with a qualifying stratum "
                                     f"({reason}); no harm shown")}
                self.rows.append(verdict_row(claim, cid, comparison, f"{arm} {arm_mode}", f"{ref_arm} {ref_mode}",
                                             stem, space, interval, self.seeds_of(arm), record))
                self.records[(cid, comparison, stem, space)] = record
                return record
            self.not_scored.append(f"{comparison} on {cid} ({stem}.{space}): contrast not calibrated")
            return None
        seeds = self.seeds_of(arm) if arm == "A1" or ref_arm == "A1" else self.seeds
        try:
            a = side(self.store, arm, arm_mode, seeds, cid, stem, space)
            r = side(self.store, ref_arm, ref_mode, seeds, cid, stem, space)
            delta_F = None if primary or a is None or r is None else self.guard_margin(cid, stem, space)
        except PartialSide as error:
            if primary and cid in self.required:
                raise
            self.not_scored.append(f"{comparison} on {cid} ({stem}.{space}): partly scored, not compared ({error})")
            return None
        if a is None or r is None:
            self.not_scored.append(f"{comparison} on {cid} ({stem}.{space}): {arm} {arm_mode} / {ref_arm} {ref_mode} "
                                   "not scored")
            return None
        cal = self.cal[cid]
        if not primary and delta_F is None:
            self.not_scored.append(f"{comparison} on {cid} ({stem}.{space}): no guard margin (A0 NONE / A2 PAD)")
            return None
        registered = self.base_seeds if (arm == "A1" or ref_arm == "A1") else md.REGISTERED_SEEDS
        # The too-few-units rule of a primary contrast holds for every comparison on it, not only the primary one
        record = md.contrast_verdict(a["B"], r["B"], a["F"], r["F"], cal["G"], interval=interval, delta_F=delta_F,
                                     seeds=seeds, registered=registered, enough_units=cal.get("enough_units", True))
        pre, flags = self.preconditions(cid, ((arm, a), (ref_arm, r)), (seeds, seeds))
        record = md.apply_preconditions(record, **pre)
        record["flags"] = sorted(set(record.get("flags", []) + flags + list(extra_flags or [])))
        if not pre["noise_ok"] and "guard_insensitive" not in record["flags"]:
            record["flags"] = sorted(record["flags"] + ["guard_insensitive"])
        record["preconditions"] = pre
        record["arm_side"] = {"B": a["B"].tolist(), "F": a["F"].tolist()}
        record["reference_side"] = {"B": r["B"].tolist(), "F": r["F"].tolist()}
        record["NMI"] = {"arm": {m: v.tolist() for m, v in a["nmi_by_mode"].items()},
                         "reference": {m: v.tolist() for m, v in r["nmi_by_mode"].items()}}
        if arm_mode == "REF_mean" or ref_mode == "REF_mean":
            record["B_by_ref"] = {m: v.tolist() for m, v in (a if arm_mode == "REF_mean" else r)["B_by_mode"].items()}
        self.rows.append(verdict_row(claim, cid, comparison, f"{arm} {arm_mode}", f"{ref_arm} {ref_mode}", stem, space,
                                     interval, seeds, record))
        self.records[(cid, comparison, stem, space)] = record
        return record

    def per_ref_flags(self, cid) -> list[str]:
        """C3 per REF row (A1 REF-<s> - A0 NONE) as flags."""
        flags = []
        try:
            delta_F = self.guard_margin(cid, *PRIMARY_SCORING)
        except PartialSide as error:
            self.not_scored.append(f"C3 per REF row on {cid}: partly scored ({error})")
            return flags
        if delta_F is None:
            return flags
        for mode in ref_modes(self.registry):
            try:
                a = side(self.store, "A1", mode, self.base_seeds, cid, *PRIMARY_SCORING)
                r = side(self.store, "A0", "NONE", self.base_seeds, cid, *PRIMARY_SCORING)
            except PartialSide as error:
                self.not_scored.append(f"C3[{mode}] on {cid}: partly scored ({error})")
                continue
            if a is None or r is None:
                continue
            rec = md.contrast_verdict(a["B"], r["B"], a["F"], r["F"], self.cal[cid]["G"], interval="paired",
                                      delta_F=delta_F, seeds=self.base_seeds, registered=self.base_seeds,
                                      enough_units=self.cal[cid].get("enough_units", True))
            flags.append(f"C3[{mode}]={rec['verdict']}")
        return flags

    def combined_xhs1022(self, groups: list[str]) -> dict | None:
        claim = self.registry["contrasts"][groups[0]].get("claim")
        per_group, flags = {}, []
        for cid in groups:
            if cid not in self.cal or "G" not in self.cal[cid]:
                continue
            try:
                a = side(self.store, "A2", "PAD", self.seeds, cid, *PRIMARY_SCORING)
                r = side(self.store, "A0", "NONE", self.seeds, cid, *PRIMARY_SCORING)
            except PartialSide as error:
                self.not_scored.append(f"C2_combined on xhs1022: group {cid} partly scored, not combined ({error})")
                return None
            if a is None or r is None:
                continue
            per_group[cid] = {"B_arm": a["B"], "B_ref": r["B"], "F_arm": a["F"], "F_ref": r["F"],
                              "G": self.cal[cid]["G"], "sides": (a, r)}
        if not per_group:
            self.not_scored.append("C2_combined on xhs1022: no technical group scored")
            return None
        comb = md.xhs1022_combined({k: {x: v for x, v in g.items() if x != "sides"} for k, g in per_group.items()},
                                   min_gap=min(float(self.registry["contrasts"][c].get("min_harmony_gap",
                                                                                     md.HARMONY_GAP_MIN))
                                               for c in per_group))
        if not comb["groups_included"]:
            record = {"verdict": "UNTESTABLE", "answer": "UNTESTABLE - no xhs1022 technical group has G_g >= 0.05",
                      "flags": [f"groups_excluded:{','.join(comb['groups_excluded'])}"], "combined": comb}
            self.rows.append(verdict_row(claim, "xhs1022_combined", "C2_combined", "A2 PAD", "A0 NONE",
                                         "neighborhood", "pca50", md.SECONDARY_INTERVAL, self.seeds, record))
            self.records[("xhs1022_combined", "C2_combined", "neighborhood", "pca50")] = record
            return record
        delta_F = float(md.guard_margin_f(comb["F_ref"], comb["F_arm"]))
        record = md.contrast_verdict(comb["B_arm"], comb["B_ref"], comb["F_arm"], comb["F_ref"], comb["harmony_gap"],
                                     interval=md.SECONDARY_INTERVAL, delta_F=delta_F, seeds=self.seeds)
        offset_ok = all(self.cal[c]["offset"]["ok"] for c in comb["groups_included"])
        noise_ok = all(self.cal[c]["noise"]["ok"] for c in comb["groups_included"])
        hook_ok, nmi_ok = True, True
        for c in comb["groups_included"]:
            pre, f = self.preconditions(c, (("A2", per_group[c]["sides"][0]), ("A0", per_group[c]["sides"][1])),
                                        (self.seeds, self.seeds))
            hook_ok &= pre["hook_ok"]
            nmi_ok &= pre["nmi_above_random"]
            flags += f
        record = md.apply_preconditions(record, offset_ok, noise_ok, hook_ok, nmi_ok)
        if not comb["same_sign_all_groups"]:
            flags.append("groups_disagree_in_sign")
        record["flags"] = sorted(set(record.get("flags", []) + flags
                                     + [f"groups_included:{','.join(comb['groups_included'])}"]))
        record["combined"] = {k: v for k, v in comb.items() if k not in ("B_arm", "B_ref", "F_arm", "F_ref")}
        self.rows.append(verdict_row(claim, "xhs1022_combined", "C2_combined", "A2 PAD", "A0 NONE", "neighborhood",
                                     "pca50", md.SECONDARY_INTERVAL, self.seeds, record))
        self.records[("xhs1022_combined", "C2_combined", "neighborhood", "pca50")] = record
        return record


def answer_text(claim: str, record: dict, n_seeds: int) -> str:
    """The registered answer text of a claim from its primary record (design section 10.5, as amended before R0)."""
    verdict = record["verdict"]
    cls = md.CLAIM_CLASS[verdict]
    G = record.get("harmony_gap")
    if cls == "YES":
        share = f"{100 * record['mean_dB'] / G:.0f} % of the Harmony gap" if G else "Harmony gap unknown"
        text = (f"At reduced scale (0.1 % corpus, 3-layer TERRA, 64 genes per segment, {n_seeds} seeds), training "
                "with a per-section batch token with dropout and padding it at inference increased within-label mixing "
                f"across {BATCH_WORDS.get(claim, 'batches')} by ΔB = {record['mean_dB']:.3f} ({share}), ")
        transfer = (f"ΔF = {record['mean_dF']:+.3f}, lower 90 % bound {(record.get('ci90_dF') or (np.nan,))[0]:+.3f}, "
                    f"margin -dF = -{record['delta_F']:.3f}")
        guard_failed = "guard_insensitive" in (record.get("flags") or [])
        # HELPS_GUARD_INCONCLUSIVE never claims 'not reduced': F non-inferiority was either not shown, or shown by a
        # guard that failed its noise control
        if record.get("F_noninferior"):
            text += f"with cross-batch label transfer non-inferior ({transfer})."
            if guard_failed:
                text += (" The transfer guard failed its noise control (it did not catch noise-made mixing), so this "
                         "non-inferiority does not show that label transfer is kept.")
        else:
            text += (f"with no loss of cross-batch label transfer shown but its non-inferiority not shown either "
                     f"({transfer}).")
            if guard_failed:
                text += " The transfer guard also failed its noise control (it did not catch noise-made mixing)."
        return text
    if cls == "NO_EFFECT":
        share = f"{100 * record['delta_B'] / G:.0f} % of the Harmony gap" if G else "Harmony gap unknown"
        return (f"Equivalent to the token-free model within ±{record['delta_B']:.3f} ({share}). "
                + NO_EFFECT_ACTION.get(claim, "No integration benefit on this testbed."))
    if cls == "NO":
        lead = NO_ACTION.get(claim, "The token harms integration on this testbed: report it")
        return (f"{lead}: {verdict} (ΔB = {record.get('mean_dB', float('nan')):.3f}, ΔF = "
                f"{record.get('mean_dF', float('nan')):.3f}).")
    if cls == "UNTESTABLE":
        return f"No claim either way ({record.get('answer', 'UNTESTABLE')})."
    if cls == "INCONCLUSIVE":
        return ("INCONCLUSIVE at the registered seeds; reported as such (adding seeds now would be optional stopping "
                "and needs a new, separately labelled registration).")
    return f"INVALID: {record.get('reason', 'a registered precondition failed')}."


def lock_readings(lock_path: Path) -> list[dict]:
    """The readings of the read lock summary/verdict_lock.json (design section 10.4): one entry per distinct
    calibration a verdict was read with, in reading order ([] before the first verdict)."""
    if not lock_path.is_file():
        return []
    lock = read_json(lock_path)
    readings = lock.get("readings")
    if lock.get("format") != LOCK_FORMAT or not isinstance(readings, list) or not readings:
        raise Refusal(f"{lock_path} is not a read lock of format {LOCK_FORMAT} with its readings: report it (a read "
                      "lock is never edited or deleted)")
    return readings


def reading_text(reading: dict) -> str:
    """One reading of the read lock as printed: calibration, time, label and the answers read."""
    answers = ", ".join(f"{c} {v.get('verdict')}" for c, v in (reading.get("claims") or {}).items())
    label = reading.get("post_reading_registration")
    return (f"calibration {str(reading.get('calibration_sha256'))[:12]} ({reading.get('created')}"
            + (f", labelled {label!r}" if label else "") + (f": {answers}" if answers else "") + ")")


def post_reading_note(label: str, earlier: list[dict]) -> str:
    """The label of a registration made after a verdict was read (r2.post_reading_registration), printed with every
    answer text, with every earlier reading of the read lock."""
    listed = "; ".join(f"[{i}] {reading_text(r)}" for i, r in enumerate(earlier, start=1))
    return (f"POST-READING REGISTRATION: {label}; not the pre-registered answer"
            + (f"; earlier readings: {listed}" if listed else ""))


def verdict(args, registry: dict, runs: list[dict]) -> int:
    t0 = time.time()
    if registry.get("status") != "calibrated":
        raise Refusal(f"registry status {registry.get('status')!r}: the verdict stage needs status calibrated (R2)")
    out_dir = Path(args.mi_root) / "summary"
    cal_path = out_dir / "calibration.json"
    if not cal_path.is_file():
        raise Refusal(f"{cal_path} does not exist (run --stage calibrate)")
    cal_sha = sha256_file(cal_path)
    if registry["r2"].get("calibration_sha256") != cal_sha:
        raise Refusal(f"r2.calibration_sha256 {registry['r2'].get('calibration_sha256')!r} is not the sha256 of "
                      f"{cal_path} ({cal_sha})")
    calibration = read_json(cal_path)
    seeds = arm_seeds(registry, "A2")
    if [int(s) for s in calibration["seeds"]] != seeds:
        raise Refusal(f"the calibration used seeds {calibration['seeds']}, the registry has {seeds}: re-calibrate")
    for path, sha in calibration.get("inputs", {}).items():
        if not Path(path).is_file() or sha256_file(path) != sha:
            raise Refusal(f"{path}, an input of the registered calibration, changed or is gone")
    for path, used in (calibration.get("unscorable_markers") or {}).items():
        now = (read_json(path).get("unscorable_contrasts") or {}) if Path(path).is_file() else None
        if now is None or any(now.get(cid) != reason for cid, reason in used.items()):
            raise Refusal(f"{path} no longer finds the contrasts {sorted(used)} unscorable (or is gone), as it did for "
                          "the registered calibration: re-calibrate")
    active = active_claims(registry)
    if sorted(active) != sorted(calibration.get("claims") or []):
        raise Refusal(f"the registry's active claims {active} are not the calibrated ones {calibration.get('claims')} "
                      "(a claim status changed after the calibration): re-calibrate and register R2 again")
    # R2 pins the calibration, the calibration pins the decision rule, this summary and the registry (all but status
    # and r2)
    rule_sha1 = sha1_file(RULE_FILE)
    if calibration.get("rule_sha1") != rule_sha1:
        raise Refusal(f"metatoken_decision.py (sha1 {rule_sha1}) is not the decision rule the registered calibration "
                      f"was made with (sha1 {calibration.get('rule_sha1')}): the rule changes only in a registration "
                      "commit made before reading; re-calibrate and register R2 again")
    summary_sha1 = sha1_file(SUMMARY_FILE)
    if calibration.get("summary_sha1") != summary_sha1:
        raise Refusal(f"summarize_metatoken_integration.py (sha1 {summary_sha1}) is not the summary the registered "
                      f"calibration was made with (sha1 {calibration.get('summary_sha1')}): its verdict rules and "
                      "answer texts change only in a registration commit made before reading; re-calibrate and "
                      "register R2 again")
    if calibration.get("registry_rules_sha256") != registry_rules_sha256(registry):
        raise Refusal("the registry changed after the registered calibration (beyond status and r2: the rules, runs, "
                      "cell sets, contrasts, claims or r1): re-calibrate and register R2 again")
    family = calibration["gates"]["family"]
    override = str(registry["r2"].get("gate_override") or "").strip()
    if family.get("extend_to_5_seeds") and len(seeds) == 3 and not override:
        raise Refusal("the family seed gate fired at calibration and the registry still has 3 seeds: extend to 5 "
                      "seeds (R2) or record the user's reason in r2.gate_override")
    # Read lock (design section 10.4): every verdict on a calibration not read before adds a reading; once a verdict was
    # read, such a calibration (e.g. seeds added after an INCONCLUSIVE reading) is a new registration after reading and
    # needs a label of its own
    lock_path = out_dir / "verdict_lock.json"
    readings = lock_readings(lock_path)
    label = str(registry["r2"].get("post_reading_registration") or "").strip() or None
    index = next((i for i, r in enumerate(readings) if r.get("calibration_sha256") == cal_sha), None)
    if index is None and readings:
        read = "; ".join(reading_text(r) for r in readings)
        if label is None:
            raise Refusal(f"a verdict was already read with {read} ({lock_path}); this calibration ({cal_sha}) is a "
                          "new registration after reading (adding seeds after reading is optional stopping): label it "
                          "in r2.post_reading_registration, which is then printed with every answer")
        if label in [r.get("post_reading_registration") for r in readings]:
            raise Refusal(f"r2.post_reading_registration {label!r} already labels an earlier reading ({read}; "
                          f"{lock_path}): each registration after reading needs a label of its own (design section "
                          "10.4)")
    post_label = readings[index].get("post_reading_registration") if index is not None else label
    earlier = readings[:index] if index is not None else list(readings)
    claims = selected_claims(registry, args.claims)
    primary_of = {c: registry["claims"][c]["primary_contrast"] for c in active}
    primaries = set(primary_of.values())
    store = Store(registry, args.mi_root, runs)
    V = Verdicts(registry, store, calibration, primaries=primaries, required={primary_of[c] for c in claims})
    for claim in active:
        if claim not in claims:
            V.not_scored.append(f"claim {claim}: not evaluated (--claims {' '.join(args.claims)})")
    has_match = {s for s, spec in (registry["modes"].get("1b") or {}).get("A1", {}).items() if "MATCH" in (spec or [])}
    combined_groups = [cid for cid, e in registry["contrasts"].items() if e.get("min_harmony_gap") is not None]
    for cid, entry in registry["contrasts"].items():
        claim = entry.get("claim")
        is_primary = cid in primaries
        if is_primary:
            V.compare(claim, cid, "C2", "A2", "PAD", "A0", "NONE", interval=md.PRIMARY_INTERVAL, primary=True)
            for stem, space in VARIANT_SCORINGS:
                V.compare(claim, cid, "C2", "A2", "PAD", "A0", "NONE", stem, space)
        else:
            V.compare(claim, cid, "C2", "A2", "PAD", "A0", "NONE")
        V.compare(claim, cid, "C1", "A1", "PAD", "A0", "NONE")
        flags = V.per_ref_flags(cid) if cid in V.cal and "G" in V.cal[cid] else []
        V.compare(claim, cid, "C3", "A1", "REF_mean", "A0", "NONE", extra_flags=flags)
        V.compare(claim, cid, "PADcost", "A1", "PAD", "A1", "REF_mean")
        V.compare(claim, cid, "A2REF", "A2", "REF_mean", "A0", "NONE")
        if entry["cell_set"] in has_match:
            V.compare(claim, cid, "MATCH_REF", "A1", "MATCH", "A1", "REF_mean")
            V.compare(claim, cid, "MATCH_REF", "A2", "MATCH", "A2", "REF_mean")
    if combined_groups:
        V.combined_xhs1022(combined_groups)

    # Claims: the primary verdict; secondaries add flags only
    claims_out = {}
    for claim in claims:
        cid = primary_of[claim]
        primary = V.records.get((cid, "C2", *PRIMARY_SCORING))
        if primary is None:
            raise Refusal(f"claim {claim}: the primary comparison C2 on {cid} is not scored (run the 1a metric jobs)")
        secondary = {}
        for (c, comparison, stem, space), rec in V.records.items():
            if (c, comparison, stem, space) == (cid, "C2", *PRIMARY_SCORING) or comparison not in FLAG_COMPARISONS:
                continue
            row_claim = (registry["contrasts"][combined_groups[0]].get("claim") if c == "xhs1022_combined" else
                         registry["contrasts"].get(c, {}).get("claim"))
            if row_claim != claim or (c in combined_groups and comparison == "C2"):
                continue
            secondary[f"{comparison}:{c}:{stem}.{space}"] = rec
        cv = md.claim_verdict(claim, primary, secondary)
        # The primary record's answer names the cause (e.g. an UNTESTABLE for too few units, not G < 0.05, or the noise
        # control's downgrade of HELPS); it always belongs to the record's verdict (contrast_verdict and
        # apply_preconditions set them together)
        cv["answer"] = primary.get("answer") or cv["answer"]
        cv["flags"] = sorted(set(cv["flags"] + [f for f in primary.get("flags", []) if f]))
        cv["answer_text"] = answer_text(claim, primary, len(seeds))
        if post_label:
            cv["answer_text"] += f" [{post_reading_note(post_label, earlier)}.]"
        cv["post_reading_registration"] = post_label
        cv["primary_contrast"] = cid
        cv["primary_record"] = primary
        cv["secondary_verdicts"] = {k: v["verdict"] for k, v in secondary.items()}
        claims_out[claim] = cv

    # Mechanism per token arm (town_pairs)
    mech_rows, mech_out = [], {}
    mech_reg = registry.get("mechanism") or {}
    town_cal = V.cal.get(mech_reg.get("contrast"), {})
    for arm in ("A1", "A2"):
        arm_seeds_ = V.seeds_of(arm)
        data = [store.mechanism(arm, s) for s in arm_seeds_]
        if all(d is None for d in data):
            V.not_scored.append(f"mechanism {arm}: no mechanism.json (stage 1b)")
            continue
        missing = [s for s, d in zip(arm_seeds_, data) if d is None]
        if missing:
            V.not_scored.append(f"mechanism {arm}: partly scored, not called (mechanism.json missing for seeds "
                                f"{missing}; a missing seed is never dropped)")
            continue
        if "delta_B" not in town_cal:
            V.not_scored.append(f"mechanism {arm}: {mech_reg.get('contrast')} not calibrated (no dB)")
            continue
        refs = ref_modes(registry)
        B = {m: np.array([d["B_town_pairs"][m] for d in data], float) for m in ["PAD", "OWN", "SWAP", "REF_mean"]
             + refs}
        threshold = md.mechanism_threshold(town_cal["delta_B"], {m: B[m] for m in refs})
        own_minus_ref, swap_minus_own = B["OWN"] - B["REF_mean"], B["SWAP"] - B["OWN"]
        lev_or = np.array([d["leverage"]["OWN_vs_REF"] for d in data], float)
        lev_so = np.array([d["leverage"]["SWAP_vs_OWN"] for d in data], float)
        lev_pr = np.array([d["leverage"]["PAD_vs_REF_mean"] for d in data], float)
        fol = np.array([np.nan if d["following"] is None else d["following"] for d in data], float)
        call = md.mechanism_call(own_minus_ref, swap_minus_own, threshold, lev_or, lev_so, fol)
        identity = call in ("IDENTITY_CODE", "IDENTITY_CODE_WEAK")
        absorption = {c: bool(identity and claims_out.get(c, {}).get("class") == "YES") for c in claims_out}
        mech_out[arm] = {"call": call, "threshold": threshold, "delta_B_town_pairs": town_cal["delta_B"],
                         "seeds": arm_seeds_, "own_minus_ref": own_minus_ref.tolist(),
                         "swap_minus_own": swap_minus_own.tolist(),
                         "own_vs_ref_call": md.within_model_call(own_minus_ref, threshold),
                         "swap_vs_own_call": md.within_model_call(swap_minus_own, threshold),
                         "leverage_own_ref": lev_or.tolist(), "leverage_swap_own": lev_so.tolist(),
                         "leverage_pad_ref_mean": lev_pr.tolist(), "following": fol.tolist(),
                         "B": {m: v.tolist() for m, v in B.items()},
                         "ref_spread": [d["ref_spread"] for d in data], "absorption": absorption}
        row = {"arm": arm, "variant": registry["runs"]["arms"][arm], "seeds": ",".join(map(str, arm_seeds_)),
               "call": call, "threshold": fmt(threshold), "delta_B_town_pairs": fmt(town_cal["delta_B"]),
               "own_vs_ref_call": mech_out[arm]["own_vs_ref_call"],
               "swap_vs_own_call": mech_out[arm]["swap_vs_own_call"],
               "own_minus_ref": ",".join(fmt(v) for v in own_minus_ref),
               "swap_minus_own": ",".join(fmt(v) for v in swap_minus_own),
               "leverage_own_ref": ",".join(fmt(v) for v in lev_or),
               "leverage_swap_own": ",".join(fmt(v) for v in lev_so),
               "leverage_pad_ref_mean": ",".join(fmt(v) for v in lev_pr), "following": ",".join(fmt(v) for v in fol),
               "ref_spread": ",".join(fmt(d["ref_spread"]) for d in data),
               **{f"B_{m}": ",".join(fmt(v) for v in B[m]) for m in B},
               "B_A0_band": ",".join(fmt(v) for v in town_cal.get("B_A0", [])),
               **{f"absorption_{c}": absorption[c] for c in absorption}}
        mech_rows.append(row)

    # Padding cost (separate statement)
    padcost = {}
    statement = None
    for claim, cid in primary_of.items():
        rec = V.records.get((cid, "PADcost", *PRIMARY_SCORING))
        if rec is None:
            continue
        nmi_diff = np.asarray(rec["NMI"]["arm"]["PAD"], float) - np.mean(
            [np.asarray(v, float) for v in rec["NMI"]["reference"].values()], axis=0)
        nmi_call = md.within_model_call(nmi_diff, md.NMI_WITHIN_MODEL_THRESHOLD) if np.isfinite(nmi_diff).all() \
            else "unclear"
        padcost[cid] = {"claim": claim, "verdict": rec["verdict"], "mean_dB": rec.get("mean_dB"),
                        "ci95_dB": rec.get("ci95_dB"), "nmi_within_diff": nmi_diff.tolist(), "nmi_call": nmi_call}
        if rec["verdict"].startswith("HURTS") or nmi_call == "down":
            statement = ("padded inference of a token trained at pad 0 (the TERRA-112M protocol) is out of "
                         "distribution and costs " + "; ".join(
                             f"ΔB = {p['mean_dB']:.3f} on {c} ({p['verdict']}, NMI_within call {p['nmi_call']})"
                             for c, p in padcost.items() if p.get("mean_dB") is not None)
                         + ". The campaign's padded xhs1022 scores of the base-inheriting corpus rows are biased "
                           "against them.")
    padcost["statement"] = statement

    common = store.assert_common()
    family_out = {"classes": {c: v["class"] for c, v in claims_out.items()}, "gate": calibration["gates"],
                  "seeds": seeds, "base_seeds": V.base_seeds, "gate_override": override or None,
                  "any_yes": any(v["class"] == "YES" for v in claims_out.values()),
                  "all_no_effect": bool(claims_out) and all(v["class"] == "NO_EFFECT" for v in claims_out.values())}
    out_dir.mkdir(parents=True, exist_ok=True)
    new_reading = index is None
    if new_reading:
        readings = readings + [{
            "calibration_sha256": cal_sha, "created": datetime.now().isoformat(timespec="seconds"), "seeds": seeds,
            "base_seeds": V.base_seeds, "registry_sha256": sha256_file(args.registry), "rule_sha1": rule_sha1,
            "summary_sha1": summary_sha1,
            "claims": {c: {"verdict": v["verdict"], "class": v["class"]} for c, v in claims_out.items()},
            "post_reading_registration": post_label}]
        index = len(readings) - 1
        write_json(lock_path, {"format": LOCK_FORMAT, "readings": readings})
    later = readings[index + 1:]
    claims_json = {**claims_out, "family": family_out, "mechanism": mech_out,
                   "mechanism_contrast": mech_reg.get("contrast"), "PADcost": padcost,
                   "not_scored": V.not_scored, "cannot_be_supported": list(CANNOT_BE_SUPPORTED),
                   "post_reading_registration": post_label,
                   "read_lock": {"path": str(lock_path), "this_reading": index + 1, "new_reading": new_reading,
                                 "first_reading": readings[0], "readings": readings}}
    write_text_atomic(out_dir / "verdicts.tsv", tsv(V.rows, VERDICT_COLUMNS))
    write_json(out_dir / "claims.json", claims_json)
    mech_columns = list(dict.fromkeys(k for row in mech_rows for k in row)) or ["arm", "call"]
    write_text_atomic(out_dir / "mechanism.tsv", tsv(mech_rows, mech_columns))
    metric_codes = sorted(store.code.get("metric_code", set()))
    embed_commits = sorted(str(c) for c in store.code.get("embedding_repro_commits", set()))
    record = {"format": SUMMARY_FORMAT, "created": datetime.now().isoformat(timespec="seconds"),
              "registry_sha256": sha256_file(args.registry), "calibration_sha256": cal_sha,
              "repro_commit": repro_commit(),
              "code": {"summarize_metatoken_integration.py": summary_sha1, "metatoken_decision.py": rule_sha1},
              "metric_code_versions": [json.loads(c) for c in metric_codes],
              "embedding_repro_commits": embed_commits,
              "mixed_metric_code": len(metric_codes) > 1, "mixed_embedding_commits": len(embed_commits) > 1,
              "verdict_lock_sha256": sha256_file(lock_path), "post_reading_registration": post_label,
              **common, "inputs": dict(sorted(store.read.items())), "seconds": round(time.time() - t0, 1)}
    write_json(out_dir / "summary_record.json", record)

    print(f"Wrote {out_dir}/verdicts.tsv ({len(V.rows)} rows), claims.json, mechanism.tsv, summary_record.json"
          + (f" and {lock_path.name} (reading {index + 1}: {'first reading' if index == 0 else 'new reading'} of "
             f"calibration {cal_sha[:12]})." if new_reading else "."))
    if record["mixed_metric_code"] or record["mixed_embedding_commits"]:
        print(f"NOTE: mixed code versions (metric code {len(metric_codes)}, embedding commits {embed_commits}).")
    if post_label:
        print(f"\n{post_reading_note(post_label, earlier)}.")
    if label and label != post_label:
        print(f"NOTE: r2.post_reading_registration ({label!r}) is not applied: this calibration was read before, as "
              f"reading {index + 1} of {lock_path} ({reading_text(readings[index])}).")
    if later:
        print(f"NOTE: this calibration is reading {index + 1} of {len(readings)} in {lock_path}; later readings: "
              + "; ".join(f"[{i}] {reading_text(r)}" for i, r in enumerate(later, start=index + 2)) + ".")
    for item in V.not_scored:
        print(f"not scored: {item}")
    for claim, cv in claims_out.items():
        rec = cv["primary_record"]
        print(f"\nClaim {claim} ({cv['primary_contrast']}, C2 = A2 PAD - A0 NONE, pooled): {cv['verdict']} -> "
              f"{cv['class']}")
        if "mean_dB" in rec:
            print(f"  ΔB {rec['mean_dB']:+.4f} (95 % CI {rec['ci95_dB'][0]:+.4f} to {rec['ci95_dB'][1]:+.4f}; dB "
                  f"{rec['delta_B']:.4f}, G {rec['harmony_gap']:.4f}); ΔF {rec['mean_dF']:+.4f} (dF "
                  f"{rec['delta_F']:.4f}); paired interval gives {rec.get('verdict_with_paired_interval')}")
        print(f"  {cv['answer_text']}")
        if cv["flags"]:
            print(f"  flags: {'; '.join(cv['flags'])}")
    for arm, m in mech_out.items():
        print(f"\nMechanism {arm} ({registry['runs']['arms'][arm]}): {m['call']} (threshold {m['threshold']:.4f})"
              + ("; ABSORPTION for " + ", ".join(c for c, v in m["absorption"].items() if v)
                 if any(m["absorption"].values()) else ""))
    if statement:
        print(f"\nSeparate statement: {statement}")
    print("\nCannot be supported by this test: " + "; ".join(CANNOT_BE_SUPPORTED) + ".")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registry", required=True, help="metatoken_testbeds/registry.yaml.")
    parser.add_argument("--mi_root", required=True, help="MI_ROOT (metrics/ read, summary/ written).")
    parser.add_argument("--manifest_file_path", action="append", required=True,
                        help="Campaign manifest.tsv (again for a Phase-2 manifest).")
    parser.add_argument("--stage", required=True, choices=("calibrate", "verdict"))
    parser.add_argument("--claims", nargs="+", default=None,
                        help="verdict: the claims to answer (default: every active claim). calibrate always "
                             "calibrates every active claim and refuses a list that leaves one out.")
    args = parser.parse_args(argv)
    try:
        registry = load_registry(args.registry)
        check_registry_seeds(registry)
        check_claims(registry)
        runs = metatoken_runs(registry, read_manifests(args.manifest_file_path))
        if args.stage == "calibrate":
            return calibrate(args, registry, runs)
        return verdict(args, registry, runs)
    except Refusal as error:
        print(f"REFUSED: {error}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
