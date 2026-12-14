"""
Metric job of the metatoken integration test (CPU, farm22; one job per run and stage): scores the embeddings that
embed_metatoken_modes.py wrote for one run (MI_ROOT/embeddings/<run_id>/<cell set>/<MODE>/) on every contrast of the
registry (metatoken_testbeds/registry.yaml) with the registered metrics of metatoken_metrics_core.py, on the cells and
strata the contrast's rows give (MI_ROOT/cellsets/<cell set>/rows.parquet, built by metatoken_cellsets.py).

Stages (registry runs.arms: A0 no_metatk, A1 base, A2 metatoken_dropout):
- a0: an A0 run, mode NONE; also the controls of every contrast (controls.json: Harmony, per-(unit x batch) centring,
  a synthetic batch offset on A0 and the same offset added to the registered anchor space (offset_anchor, the
  registered offset control), isotropic noise calibrated to lower NMI_within by 0.05, the pseudo-batch reference and
  nmi_random), the inputs of the summary's calibration (SESOI, testability, control checks, seed gate);
- 1a: a token run (A1 / A2), mode PAD;
- 1b: a token run, the Phase-1b modes (REF-<section> for every registered REF row, OWN and SWAP on town, MATCH on h2
  and cervilla), plus mechanism.json (B of town_pairs under every mode, leverage and token following).
Per contrast and mode: neighborhood_emb_layer_3 in its own PCA-50 of the contrast's scored cells (all endpoints),
neighborhood_emb_layer_3 raw and cell_emb_layer_3 in PCA-50 (B and F): MI_ROOT/metrics/<run_id>/<contrast>/<MODE>/
<neighborhood|cell>.<pca50|raw>.json (format terra_metatoken_metrics_v1) and .strata.tsv (per-stratum values; the
strata definition, identical for every run and mode, gives strata_sha256). complete_<stage>.json is written last; it
records the inputs (embedding records, rows, contrast definitions), so the submit script (submit_metatoken_metrics.sh)
resubmits a run only when they changed. A job removes the stage's marker before it scores, so a refused or failed job
leaves the stage incomplete. Outputs whose inputs are unchanged are kept (--overwrite rescores them).

Inputs are verified before anything is scored: the embedding record (format, run, cell set and its split / rows
sha256, mode lookup against modes.json, hook expected_output_ok, TERRA commit, batch size and GPU of the registry, the
run's checkpoint by size and mtime against the record's checkpoint identity, the run folder's training_genes.json
against the record's 'auto' training genes, and MONCHECK / IDCHECK passed in the job record job_<lsf_job_id>.json),
the sha256 of every embedding file, obs.parquet == rows.parquet (same bytes), the rows' sha256 against the cell set's
record and the stored selection keys against selection_keys() on 10,000 random rows. A cell set must still be the one
its sections table gives (embed_cap of every embedded section as built, else the table's sha256), else the stage
waits and the job refuses (rebuild the set). A primary contrast must satisfy the nesting rule
(metatoken_metrics_core.nested_in_cap, with the caps the set was built with), else the job refuses.

Blinding: for A1 / A2 runs nothing but files and timings is printed (no endpoint value); values are read only by the
summary's verdict stage after the registration R2. The A0 job prints its values (they calibrate the test).

Harmony (the registered SESOI anchor, rule R1-g): if the anchor (r1.sesoi_anchor, default harmony) is harmony and
harmonypy is missing, stage a0 refuses (never a silent fallback). --test_without_harmonypy (tests only) writes the
controls without Harmony instead and says so.

--strata_report reads only the rows and the registry (run it after R1, before any embedding): per contrast and unit
the qualifying strata (>= 100 cells per batch), m and the cells, the nesting check, and whether a primary contrast has
the 2 qualifying units it needs (fewer: UNTESTABLE, registered).

Usage:
    python metatoken_integration_metrics.py --registry metatoken_testbeds/registry.yaml --mi_root $MI_ROOT \\
        --manifest_file_path $ARTIFACT_FOLDER_PATH/manifest.tsv --run_id <run_id> --stage a0|1a|1b \\
        [--contrasts ...] [--overwrite]
    python metatoken_integration_metrics.py --registry metatoken_testbeds/registry.yaml --mi_root $MI_ROOT \\
        --strata_report [--contrasts ...]
"""
from __future__ import annotations

import os

# Before any numba / jax import (metatoken_metrics_core imports them lazily or through scib-metrics)
os.environ.setdefault("NUMBA_CPU_NAME", "generic")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import importlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_utils  # noqa: E402
from eval_utils import write_json  # noqa: E402

REGISTRY_FORMAT = "terra_metatoken_registry_v1"
CELLSET_FORMAT = "terra_metatoken_cellset_v1"
EMBEDDING_FORMAT = "terra_metatoken_embedding_v1"
MODES_FORMAT = "terra_metatoken_modes_v1"
METRICS_FORMAT = "terra_metatoken_metrics_v1"
CONTROLS_FORMAT = "terra_metatoken_controls_v1"
MECHANISM_FORMAT = "terra_metatoken_mechanism_v1"
COMPLETE_FORMAT = "terra_metatoken_metrics_complete_v1"
STAGES = ("a0", "1a", "1b")
STAGE_PHASE = {"a0": "1a", "1a": "1a", "1b": "1b"}
STAGE_ARMS = {"a0": ("A0",), "1a": ("A1", "A2"), "1b": ("A1", "A2")}
SCORING_STATUSES = ("registered", "calibrated")
# file stem of the metric outputs -> embedding (the .f16.npy files of an embedding folder)
EMBEDDINGS = {"neighborhood": "neighborhood_emb_layer_3", "cell": "cell_emb_layer_3"}
# (embedding, space, all endpoints): neighborhood x pca50 is primary (all endpoints), the others give B and F
SCORINGS = (("neighborhood", "pca50", True), ("neighborhood", "raw", False), ("cell", "pca50", False))
TOKEN_FREE_MODES = ("NONE", "PAD")
LOOKUP_KEYS = ("section", "spv_key", "stored", "fed", "fed_key")
KMEANS_GLOBAL_SETS = ("xhs1022",)
# The registered offset control (controls.json offset_anchor): recorded in the controls' inputs, so that a controls.json
# written without it is not current and a rerun of stage a0 recomputes it
OFFSET_CONTROL = "A0 offset (A0 norm) added to the anchor space, judged against the anchor"
VERSION_PACKAGES = ("numpy", "scipy", "sklearn", "scib_metrics", "jax", "pynndescent", "harmonypy", "pandas")
MANIFEST_COLUMNS = ("index", "run_id", "run_name", "variant", "replicate", "seed", "run_folder_path", "source")


class Refusal(RuntimeError):
    """An input or registry problem: nothing (more) is written."""


# ----------------------------------------------------------------------------------------------------------------------
# Small helpers (also used by summarize_metatoken_integration.py and submit_metatoken_metrics.sh)
# ----------------------------------------------------------------------------------------------------------------------
def sha256_file(path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def sha1_file(path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def canonical_json(obj) -> str:
    """Key-sorted compact JSON (the input of the definition hashes)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def definition_sha256(entry) -> str:
    """sha256 of the canonical JSON of a registry entry (contrast_definition_sha256 of the metric files)."""
    return hashlib.sha256(canonical_json(entry).encode("utf-8")).hexdigest()


def write_text_atomic(path, text: str):
    path = Path(path)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def read_json(path):
    with open(path) as file:
        return json.load(file)


def repro_commit() -> str | None:
    """The terra-reproducibility commit of this code: REPRO_COMMIT of the git archive export (next to analysis/), else
    the checkout's HEAD; None if neither is known."""
    path = HERE.parents[1] / "REPRO_COMMIT"
    if path.is_file():
        return path.read_text().strip() or None
    try:
        out = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def code_record() -> dict:
    return {"repro_commit": repro_commit(),
            "metatoken_metrics_core.py": sha1_file(HERE / "metatoken_metrics_core.py"),
            "metatoken_integration_metrics.py": sha1_file(HERE / "metatoken_integration_metrics.py")}


def package_versions() -> dict:
    out = {}
    for name in VERSION_PACKAGES:
        try:
            module = importlib.import_module(name)
        except ImportError:
            out[name] = None
            continue
        out[name] = str(getattr(module, "__version__", "?"))
    return out


def harmonypy_available() -> bool:
    return importlib.util.find_spec("harmonypy") is not None


def normalize_gpu_name(name) -> str:
    """'NVIDIA L40S' == 'NVIDIAL40S' (the normalisation of metatoken_modes.normalize_gpu_name)."""
    return re.sub("[^a-z0-9]", "", str(name or "").lower())


def job_context() -> dict:
    return {"created": datetime.now().isoformat(timespec="seconds"), "host": socket.gethostname(),
            "lsf_job_id": os.environ.get("LSB_JOBID")}


# ----------------------------------------------------------------------------------------------------------------------
# Registry, manifests, runs
# ----------------------------------------------------------------------------------------------------------------------
def load_registry(path) -> dict:
    with open(path) as file:
        registry = yaml.safe_load(file)
    if not isinstance(registry, dict) or registry.get("format") != REGISTRY_FORMAT:
        raise Refusal(f"{path} is not a {REGISTRY_FORMAT} registry")
    for key in ("runs", "cell_sets", "modes", "contrasts", "selection"):
        if not isinstance(registry.get(key), dict):
            raise Refusal(f"{path} has no '{key}' mapping")
    registry["r1"] = registry.get("r1") or {}
    registry["r2"] = registry.get("r2") or {}
    return registry


def check_selection_constants(registry: dict):
    """The registry's selection must be the one the metrics code implements."""
    import metatoken_metrics_core as mc

    selection = registry["selection"]
    expected = {"key_seed": mc.KEY_SEED, "key_person": mc.KEY_PERSON.decode(), "cap_scored": mc.CAP_PER_BATCH}
    differ = {key: selection.get(key) for key, value in expected.items() if selection.get(key) != value}
    if differ:
        raise Refusal(f"registry selection {differ} differs from metatoken_metrics_core ({expected})")


def arm_seeds(registry: dict, arm: str) -> list[int]:
    """The registered seeds of an arm: runs.base_seeds for A1 (base), runs.seeds for A0 and A2."""
    runs = registry["runs"]
    key = "base_seeds" if arm == "A1" else "seeds"
    return [int(seed) for seed in runs.get(key) or runs.get("seeds") or []]


def ref_modes(registry: dict) -> list[str]:
    return [f"REF-{section}" for section in (registry["r1"].get("ref_list") or [])]


def anchor_of(registry: dict) -> str:
    """The registered SESOI anchor: r1.sesoi_anchor (R1 amendment), else harmony (rule R1-g)."""
    anchor = str(registry["r1"].get("sesoi_anchor") or "harmony").lower()
    if anchor.startswith("centr"):
        return "centring"
    if anchor.startswith("harmony"):
        return "harmony"
    raise Refusal(f"unknown r1.sesoi_anchor {registry['r1'].get('sesoi_anchor')!r} (harmony or centring)")


def read_manifests(paths) -> list[dict]:
    rows = []
    for path in paths:
        with open(path) as file:
            part = list(csv.DictReader(file, delimiter="\t"))
        missing = [c for c in MANIFEST_COLUMNS if c not in (part[0] if part else {})]
        if not part or missing:
            raise Refusal(f"{path} has no rows or lacks the columns {missing}")
        for row in part:
            row["manifest_file_path"] = str(path)
        rows += part
    return rows


def metatoken_runs(registry: dict, manifest_rows: list[dict], arms=("A0", "A1", "A2")) -> list[dict]:
    """The runs of the test in the manifests: variant of runs.arms, source corpus and a registered seed of the arm
    (seed == 1000 x replicate asserted). One run per (arm, seed); sorted by arm, then seed."""
    variant_arm = {str(variant): arm for arm, variant in registry["runs"]["arms"].items()}
    runs, seen = [], {}
    for row in manifest_rows:
        arm = variant_arm.get(row["variant"])
        if arm is None or arm not in arms or row.get("source") != "corpus":
            continue
        seed, replicate = int(row["seed"]), int(row["replicate"])
        if seed != 1000 * replicate:
            raise Refusal(f"manifest run {row['run_id']}: seed {seed} is not 1000 x replicate {replicate}")
        if seed not in arm_seeds(registry, arm):
            continue
        key = (arm, seed)
        if key in seen:
            raise Refusal(f"two manifest runs of {key}: {seen[key]} and {row['run_id']}")
        seen[key] = row["run_id"]
        runs.append({"run_id": row["run_id"], "run_name": row["run_name"], "variant": row["variant"], "arm": arm,
                     "seed": seed, "replicate": replicate, "run_folder_path": row["run_folder_path"],
                     "manifest_index": row["index"], "manifest_file_path": row["manifest_file_path"]})
    return sorted(runs, key=lambda r: (r["arm"], r["seed"]))


def run_of(registry: dict, manifest_rows: list[dict], run_id: str) -> dict:
    """The manifest run `run_id` (refused unless it is a run of the test), its seed checked against params.yaml."""
    matches = [row for row in manifest_rows if row["run_id"] == run_id]
    if len(matches) != 1:
        raise Refusal(f"run {run_id} is {'not' if not matches else 'more than once'} in the manifests")
    runs = [r for r in metatoken_runs(registry, matches)]
    if not runs:
        row = matches[0]
        raise Refusal(f"run {run_id} (variant {row['variant']}, seed {row['seed']}, source {row.get('source')}) is not "
                      f"a run of the test (arms {registry['runs']['arms']}, registered seeds)")
    run = runs[0]
    params_path = Path(run["run_folder_path"]) / "params.yaml"
    if not params_path.is_file():
        raise Refusal(f"{params_path} does not exist")
    with open(params_path) as file:
        params_seed = (yaml.safe_load(file) or {}).get("seed")
    if params_seed is None or int(params_seed) != run["seed"]:
        raise Refusal(f"{params_path} has seed {params_seed}, the manifest {run['seed']}")
    return run


def stage_modes(registry: dict, arm: str, stage: str) -> dict:
    """{cell set: [mode folder names]} of a stage for an arm (registry `modes`; REF -> REF-<section> of r1.ref_list)."""
    phase = registry["modes"].get(STAGE_PHASE[stage]) or {}
    spec = phase.get(arm) or {}
    out = {}
    for cell_set in registry["cell_sets"]:
        names = []
        for kind in list(spec.get("all") or []) + list(spec.get(cell_set) or []):
            names += ref_modes(registry) if kind == "REF" else [str(kind)]
        if stage == "a0":
            names = [n for n in names if n == "NONE"]
        elif stage == "1a":
            names = [n for n in names if n == "PAD"]
        else:
            names = [n for n in names if n not in TOKEN_FREE_MODES]
        if names:
            out[cell_set] = list(dict.fromkeys(names))
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Cell sets and embedding records
# ----------------------------------------------------------------------------------------------------------------------
def cellset_dir(mi_root, cell_set) -> Path:
    return Path(mi_root) / "cellsets" / cell_set


def record_value(record: dict, key: str):
    """A top-level key of a record (or of its 'totals' block)."""
    if key in record:
        return record[key]
    return (record.get("totals") or {}).get(key)


def cellset_record(mi_root, cell_set) -> dict | None:
    """split.pkl.json of a built cell set (written last by the builder), None if the set is not built."""
    path = cellset_dir(mi_root, cell_set) / "split.pkl.json"
    if not path.is_file():
        return None
    record = read_json(path)
    if record.get("format") != CELLSET_FORMAT or record.get("cell_set", cell_set) != cell_set:
        raise Refusal(f"{path} is not the {CELLSET_FORMAT} record of cell set {cell_set}")
    return record


def embedding_dir(mi_root, run_id, cell_set, mode) -> Path:
    return Path(mi_root) / "embeddings" / run_id / cell_set / mode


def read_modes_json(mi_root, cell_set) -> dict:
    path = cellset_dir(mi_root, cell_set) / "modes.json"
    if not path.is_file():
        return {}
    modes = read_json(path)
    if isinstance(modes, dict) and modes.get("format") == MODES_FORMAT:
        modes = modes.get("modes", {k: v for k, v in modes.items() if k != "format"})
    return modes


def _lookup_rows(lookup) -> list:
    return sorted(tuple(str(entry.get(key)) for key in LOOKUP_KEYS) for entry in (lookup or []))


def job_check_name(mode: str) -> str:
    """The hook check of the embedding job that vouches for a mode: MONCHECK (PAD / NONE) or IDCHECK (keep modes)."""
    return "MONCHECK" if mode in TOKEN_FREE_MODES else "IDCHECK"


def job_record_path(mi_root, run_id: str, record: dict) -> Path:
    """job_<lsf_job_id>.json of the embedding job that wrote a record (next to the run's embeddings)."""
    return Path(mi_root) / "embeddings" / run_id / f"job_{record.get('lsf_job_id')}.json"


def job_check_problems(job, job_file: str, mode: str) -> list[str]:
    """Why a job record (None: missing) does not vouch for a mode: its MONCHECK / IDCHECK (under its name, or under
    'checks') must be a result with pass true."""
    if job is None:
        return [f"job record {job_file} not found"]
    name = job_check_name(mode)
    result = job.get(name) if isinstance(job.get(name), dict) else (job.get("checks") or {}).get(name)
    if not isinstance(result, dict) or result.get("pass") is not True:
        return [f"{name} of {job_file} did not pass"]
    return []


def run_inputs(registry: dict, run: dict) -> dict:
    """The run's current inputs that can be checked without TERRA: the identity of its checkpoint
    (eval_utils.checkpoint_identity of runs.read_checkpoint: real path, size, mtime; None if missing) and whether the
    run folder holds a training_genes.json (TERRA's 'auto' training genes take that file whenever it exists)."""
    folder = Path(run["run_folder_path"])
    path = folder / str(registry["runs"].get("read_checkpoint") or "terra-latest.pth.tar")
    return {"checkpoint_path": str(path), "checkpoint": eval_utils.checkpoint_identity(path),
            "training_genes_file": (folder / eval_utils.TRAINING_GENES_FILE).is_file()}


def run_input_problems(record: dict, current: dict) -> list[str]:
    """Why a record was not made from the run's current checkpoint and training genes (the embedding job's
    completeness rule compares their sha256 / the resolved list with TERRA; here: size and mtime of the checkpoint
    (eval_utils.same_checkpoint), and the presence of the run folder's list for the 'auto' choice)."""
    problems = []
    recorded = ((record.get("run") or {}).get("checkpoint") or {}).get("identity")
    if current["checkpoint"] is None:
        problems.append(f"the run's checkpoint {current['checkpoint_path']} does not exist")
    elif not eval_utils.same_checkpoint(recorded, current["checkpoint"]):
        problems.append(f"the run's checkpoint {current['checkpoint_path']} is not the one embedded (its size / mtime "
                        "differ from the record's run.checkpoint.identity)")
    genes = (record.get("inference") or {}).get("training_genes") or {}
    if genes.get("choice") == "auto" and "applied" in genes:
        from_folder = bool(genes.get("applied")) and genes.get("list_source") == "model_folder"
        if from_folder != current["training_genes_file"]:
            change = "now holds" if current["training_genes_file"] else "no longer holds"
            problems.append(f"training genes: the run folder {change} {eval_utils.TRAINING_GENES_FILE} (the record's "
                            f"'auto' list: applied {genes.get('applied')}, source {genes.get('list_source')!r})")
    return problems


def embedding_record_problems(record: dict, registry: dict, run_id: str, cell_set: str, mode: str,
                              cellset_rec: dict, modes_json: dict, current: dict | None = None,
                              mi_root=None) -> list[str]:
    """Why an embedding record is not complete for the current inputs (B's view of the record of
    embed_metatoken_modes.py). `current` (run_inputs): also the run's checkpoint and training genes; `mi_root`: also
    the MONCHECK / IDCHECK of the job record that wrote it."""
    problems = []
    if record.get("format") != EMBEDDING_FORMAT:
        problems.append(f"format {record.get('format')!r}")
    if (record.get("run") or {}).get("run_id") != run_id:
        problems.append(f"run {(record.get('run') or {}).get('run_id')!r}")
    cs = record.get("cell_set") or {}
    if cs.get("name") != cell_set:
        problems.append(f"cell set {cs.get('name')!r}")
    for key in ("split_sha256", "rows_sha256"):
        if cs.get(key) != record_value(cellset_rec, key):
            problems.append(f"cell_set.{key} differs from the cell set's record (the set was rebuilt)")
    mode_rec = record.get("mode") or {}
    if mode_rec.get("name") != mode:
        problems.append(f"mode {mode_rec.get('name')!r}")
    if mode not in TOKEN_FREE_MODES:
        lookup = (modes_json.get(mode) or {}).get("lookup")
        if lookup is None:
            problems.append(f"modes.json of {cell_set} has no mode {mode}")
        elif _lookup_rows(mode_rec.get("lookup")) != _lookup_rows(lookup):
            problems.append("the mode lookup differs from modes.json")
    if (record.get("hook") or {}).get("expected_output_ok") is not True:
        problems.append("hook expected_output_ok is not true")
    inference = registry.get("inference") or {}
    terra = record.get("terra") or {}
    if inference.get("terra_commit") and terra.get("commit") != inference["terra_commit"]:
        problems.append(f"TERRA commit {terra.get('commit')!r} is not the registry's")
    if inference.get("batch_size") and (record.get("inference") or {}).get("batch_size") != inference["batch_size"]:
        problems.append(f"batch size {(record.get('inference') or {}).get('batch_size')!r} is not the registry's")
    if inference.get("gpu_model"):
        gpu = terra.get("expected_gpu") or terra.get("gpu_name_normalized") or terra.get("gpu_name")
        if normalize_gpu_name(gpu) != normalize_gpu_name(inference["gpu_model"]):
            problems.append(f"GPU {gpu!r} is not the registry's {inference['gpu_model']!r}")
    outputs = record.get("outputs") or {}
    n_rows = record_value(cellset_rec, "n_rows")
    for stem, key in EMBEDDINGS.items():
        out = outputs.get(f"{key}.f16.npy") or {}
        if out.get("dtype") != "float16" or not out.get("shape") or (n_rows is not None
                                                                     and int(out["shape"][0]) != int(n_rows)):
            problems.append(f"output {key}.f16.npy missing or not ({n_rows}, d) float16")
    if (outputs.get("obs.parquet") or {}).get("sha256") != record_value(cellset_rec, "rows_sha256"):
        problems.append("obs.parquet is not the cell set's rows.parquet")
    if current is not None:
        problems += run_input_problems(record, current)
    if mi_root is not None:
        path = job_record_path(mi_root, run_id, record)
        problems += job_check_problems(read_json(path) if path.is_file() else None, path.name, mode)
    return problems


def embedding_input(mi_root, registry, run_id, cell_set, mode, cellset_rec, modes_json, current=None) -> dict:
    """{record_sha256, rows_sha256, problems} of one (cell set, mode) of a run."""
    path = embedding_dir(mi_root, run_id, cell_set, mode) / "record.json"
    out = {"record_sha256": None, "rows_sha256": record_value(cellset_rec, "rows_sha256"), "problems": []}
    if not path.is_file():
        out["problems"].append(f"no {path}")
        return out
    out["record_sha256"] = sha256_file(path)
    out["problems"] = embedding_record_problems(read_json(path), registry, run_id, cell_set, mode, cellset_rec,
                                                modes_json, current, mi_root)
    return out


def stage_plan(registry: dict, mi_root, run: dict, stage: str, contrasts=None, registry_path=None) -> dict:
    """What a stage scores for a run: the contrasts whose cell set is built (with their modes), the skipped ones and
    the (cell set, mode) inputs with their record sha256 and problems (mechanism: town PAD as well in stage 1b);
    with `registry_path`, also the built cell sets that their sections table no longer gives (stale_sets)."""
    arm = run["arm"]
    if arm not in STAGE_ARMS[stage]:
        raise Refusal(f"stage {stage} is for the arms {STAGE_ARMS[stage]}; run {run['run_id']} is {arm}")
    if stage == "1b" and len(ref_modes(registry)) < 2:
        raise Refusal("stage 1b needs the registered REF rows (r1.ref_list, >= 2): the registry has "
                      f"{registry['r1'].get('ref_list')!r}")
    modes_by_set = stage_modes(registry, arm, stage)
    wanted = list(registry["contrasts"]) if not contrasts else list(contrasts)
    unknown = [c for c in wanted if c not in registry["contrasts"]]
    if unknown:
        raise Refusal(f"unknown contrasts {unknown}")
    built, plan, skipped = {}, {}, {}
    for cid in wanted:
        entry = registry["contrasts"][cid]
        cell_set = entry["cell_set"]
        if cell_set not in built:
            built[cell_set] = cellset_record(mi_root, cell_set)
        if built[cell_set] is None:
            skipped[cid] = f"cell set {cell_set} not built"
            continue
        modes = modes_by_set.get(cell_set, [])
        if not modes:
            skipped[cid] = f"no {stage} modes for cell set {cell_set}"
            continue
        plan[cid] = {"cell_set": cell_set, "modes": modes, "definition_sha256": definition_sha256(entry)}
    mechanism = None
    mech = registry.get("mechanism") or {}
    if stage == "1b" and mech.get("contrast") in plan:
        town = mech.get("cell_set", plan[mech["contrast"]]["cell_set"])
        needed = ["PAD"] + [m for m in ref_modes(registry)] + ["OWN", "SWAP"]
        mechanism = {"cell_set": town, "contrast": mech["contrast"], "modes": needed,
                     "definition_sha256": definition_sha256(mech)}
    pairs = {}
    for cid, item in plan.items():
        for mode in item["modes"]:
            pairs[(item["cell_set"], mode)] = True
    if mechanism:
        for mode in mechanism["modes"]:
            pairs[(mechanism["cell_set"], mode)] = True
    inputs, modes_json = {}, {}
    current = run_inputs(registry, run) if pairs else None
    for cell_set, mode in pairs:
        if cell_set not in modes_json:
            modes_json[cell_set] = read_modes_json(mi_root, cell_set)
        inputs[f"{cell_set}/{mode}"] = embedding_input(mi_root, registry, run["run_id"], cell_set, mode,
                                                       built[cell_set], modes_json[cell_set], current)
    cellsets = {k: v for k, v in built.items() if v is not None}
    stale = {}
    if registry_path is not None:
        for cell_set in dict.fromkeys(item["cell_set"] for item in plan.values()):
            problems = built_caps(registry, registry_path, cell_set, cellsets[cell_set])[1]
            if problems:
                stale[cell_set] = problems
    return {"contrasts": plan, "skipped": skipped, "mechanism": mechanism, "inputs": inputs, "cellsets": cellsets,
            "stale_sets": stale}


def marker_path(mi_root, run_id, stage) -> Path:
    return Path(mi_root) / "metrics" / run_id / f"complete_{stage}.json"


def stage_status(registry: dict, mi_root, run: dict, stage: str, registry_path=None) -> tuple[str, str]:
    """('complete' | 'ready' | 'waiting', detail) of a run's stage: waiting while a required embedding record is
    missing or not complete (or, with `registry_path`, a cell set is stale: it must be rebuilt); complete if
    complete_<stage>.json records the current inputs; else ready (to submit)."""
    try:
        plan = stage_plan(registry, mi_root, run, stage, registry_path=registry_path)
    except Refusal as error:
        return "waiting", str(error)
    if not plan["contrasts"]:
        return "waiting", "no contrast has a built cell set"
    if plan["stale_sets"]:
        cell_set, problems = next(iter(plan["stale_sets"].items()))
        return "waiting", f"cell set {cell_set} is stale (rebuild it and embed it again): {problems[0]}"
    waiting = {key: item["problems"] for key, item in plan["inputs"].items() if item["problems"]}
    if waiting:
        first = next(iter(waiting))
        return "waiting", f"{len(waiting)} embedding(s) not complete, e.g. {first}: {waiting[first][0]}"
    path = marker_path(mi_root, run["run_id"], stage)
    if not path.is_file():
        return "ready", "not scored"
    marker = read_json(path)
    stale = marker_differences(marker, plan)
    return ("ready", f"stale: {stale[0]}") if stale else ("complete", str(path))


def _marker_inputs(plan: dict) -> dict:
    return {key: {"record_sha256": item["record_sha256"], "rows_sha256": item["rows_sha256"]}
            for key, item in sorted(plan["inputs"].items())}


def _marker_contrasts(plan: dict) -> dict:
    return {cid: {"cell_set": item["cell_set"], "modes": item["modes"],
                  "contrast_definition_sha256": item["definition_sha256"]} for cid, item in plan["contrasts"].items()}


def marker_differences(marker: dict, plan: dict) -> list[str]:
    out = []
    if marker.get("contrasts") != _marker_contrasts(plan):
        out.append("contrasts, their modes or definitions changed")
    if marker.get("inputs") != _marker_inputs(plan):
        out.append("embedding records or rows changed")
    if (marker.get("mechanism") or {}).get("definition_sha256") != (plan.get("mechanism") or {}).get(
            "definition_sha256"):
        out.append("the mechanism definition changed")
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Rows, sections, strata
# ----------------------------------------------------------------------------------------------------------------------
def load_rows(mi_root, cell_set: str, cellset_rec: dict, check_keys: bool = True) -> pd.DataFrame:
    """rows.parquet of a cell set (row numbers as index), its sha256 checked against the set's record and its stored
    selection keys against selection_keys() on KEY_CHECK_ROWS random rows."""
    import metatoken_metrics_core as mc

    path = cellset_dir(mi_root, cell_set) / "rows.parquet"
    if not path.is_file():
        raise Refusal(f"{path} does not exist")
    sha = sha256_file(path)
    expected = str(record_value(cellset_rec, "rows_sha256"))
    if sha != expected:
        raise Refusal(f"{path} has sha256 {sha[:12]}..., the cell set's record {expected[:12]}...: the rows changed "
                      "after the record was written")
    rows = pd.read_parquet(path).reset_index(drop=True)
    for column in ("cell_id", "section", mc.KEY_COLUMN):
        if column not in rows.columns:
            raise Refusal(f"{path} has no {column} column")
    if "source_row" in rows.columns and len(rows) > 1 and not (np.diff(rows["source_row"].to_numpy()) > 0).all():
        raise Refusal(f"{path}: source_row is not strictly ascending")
    if check_keys:
        try:
            mc.check_selection_keys(rows)
        except ValueError as error:
            raise Refusal(f"{path}: {error}") from error
    rows.attrs["sha256"] = sha
    return rows


def sections_table(registry: dict, registry_path, cell_set: str) -> tuple[dict, str]:
    """embed_cap per section of the cell set's sections table (registry cell_sets.<set>.sections_table, next to the
    registry) and the table's sha256."""
    name = registry["cell_sets"][cell_set]["sections_table"]
    path = Path(registry_path).resolve().parent / name
    if not path.is_file():
        raise Refusal(f"sections table {path} of cell set {cell_set} does not exist")
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if "section" not in table.columns or "embed_cap" not in table.columns:
        raise Refusal(f"{path} has no section / embed_cap column")
    caps = {str(s): int(float(c or 0)) for s, c in zip(table["section"], table["embed_cap"])}
    return caps, sha256_file(path)


def built_caps(registry: dict, registry_path, cell_set: str, cellset_rec: dict) -> tuple[dict, list[str]]:
    """The embed_cap per section that the cell set's rows were selected with, and why the set is not the one its
    current sections table gives ([] if it is; otherwise it must be rebuilt, as the embedding job refuses it too).
    From the record's per-section table values (split.pkl.json sections.<section>.table_values.embed_cap, written by
    metatoken_cellsets.py) when it has them for every section: the embedded sections and their caps must be the
    table's; else the table's sha256 must be the record's sections_table_sha256."""
    now, sha = sections_table(registry, registry_path, cell_set)
    sections = cellset_rec.get("sections") or {}
    values = {str(s): (v.get("table_values") if isinstance(v, dict) else None) for s, v in sections.items()}
    if values and all(isinstance(v, dict) and v.get("embed_cap") is not None for v in values.values()):
        built = {s: int(v["embed_cap"]) for s, v in values.items()}
        embedded = {s: c for s, c in now.items() if c > 0}
        problems = []
        if set(built) != set(embedded):
            problems.append(f"embedded sections differ from the sections table: {sorted(set(built) ^ set(embedded))}")
        changed = [f"{s} {built[s]} -> {embedded[s]}" for s in sorted(set(built) & set(embedded))
                   if built[s] != embedded[s]]
        if changed:
            problems.append(f"embed_cap changed since the build: {', '.join(changed)}")
        return built, problems
    recorded = record_value(cellset_rec, "sections_table_sha256")
    if recorded != sha:
        return now, [f"the sections table (sha256 {sha[:12]}...) is not the one the set was built from "
                     f"({str(recorded)[:12]}...)"]
    return now, []


def contrast_cells(entry: dict, rows: pd.DataFrame):
    """The contrast's rows (filter, then its batches; index = row numbers), its strata and scored row numbers; None
    strata if no stratum qualifies."""
    import metatoken_metrics_core as mc

    obs = mc.apply_filter(rows, entry.get("filter"))
    obs = obs[obs[entry["batch_key"]].isin(list(entry["batches"]))]
    try:
        strata, scored = mc.balanced_strata(obs, entry["unit_key"], entry["label_key"], entry["batch_key"],
                                            tuple(entry["batches"]), require_all=bool(entry.get("require_all", True)))
    except ValueError as error:
        if not str(error).startswith("no stratum"):
            raise Refusal(f"contrast selection failed: {error}") from error
        return obs, None, None
    return obs, strata, scored


def unit_counts(entry: dict, obs: pd.DataFrame, strata) -> list[dict]:
    """Per unit of the contrast's rows: qualifying strata, their m range and scored cells (strata report)."""
    out = []
    for unit in sorted(obs[entry["unit_key"]].dropna().astype(str).unique()):
        s = strata[strata["unit"].astype(str) == unit] if strata is not None else pd.DataFrame()
        n_cells = int(sum(r["m"] * len(r["batches"]) for _, r in s.iterrows())) if len(s) else 0
        out.append({"unit": unit, "n_strata": int(len(s)), "m_min": int(s["m"].min()) if len(s) else 0,
                    "m_max": int(s["m"].max()) if len(s) else 0, "n_cells": n_cells,
                    "labels": [str(v) for v in s["label"]] if len(s) else []})
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------------------------------------------------
def load_embedding(directory: Path, key: str, record: dict, n_rows: int) -> tuple[np.ndarray, str]:
    """The fp16 embedding `key` as float32, after its sha256 is checked against the record."""
    path = directory / f"{key}.f16.npy"
    expected = ((record.get("outputs") or {}).get(path.name) or {}).get("sha256")
    sha = sha256_file(path)
    if sha != expected:
        raise Refusal(f"{path} has sha256 {sha[:12]}..., its record {str(expected)[:12]}...")
    X = np.load(path)
    if X.dtype != np.float16 or X.ndim != 2 or X.shape[0] != n_rows:
        raise Refusal(f"{path} holds {X.dtype} {X.shape}, expected ({n_rows}, d) float16")
    return X.astype(np.float32), sha


def endpoint_block(res: dict, full: bool) -> tuple[dict, dict]:
    endpoints = {key: res[key] for key in ("B", "CBNR", "iLISI_median_rel", "F", "lisi_invalid")}
    if full:
        endpoints.update({key: res.get(key) for key in ("NMI_within", "purity_within", "kBET", "graph_connectivity",
                                                        "probe_balanced_accuracy")})
    per_unit = {"B": res["B_per_unit"], "CBNR": res["CBNR_per_unit"],
                "F": {unit: v["F"] for unit, v in res["F_per_unit"].items()},
                "F_to_batch": {unit: v["to_batch"] for unit, v in res["F_per_unit"].items()}}
    return endpoints, per_unit


def strata_values_tsv(strata: pd.DataFrame, per: pd.DataFrame, batches) -> str:
    """Per-stratum values next to the strata definition."""
    import metatoken_metrics_core as mc

    definition = mc.strata_definition_tsv(strata, batches).splitlines()
    value_cols = ["n", "B", "CBNR", "iLISI_median_rel", "lisi_mean_scaled", "perm_mean_scaled", "lisi_invalid"]
    lines = [definition[0] + "\t" + "\t".join(value_cols)]
    for line, (_, r) in zip(definition[1:], per.iterrows()):
        lines.append(line + "\t" + "\t".join(repr(float(r[c])) if c not in ("n", "lisi_invalid") else str(int(r[c]))
                                             for c in value_cols))
    return "\n".join(lines) + "\n"


def asw_by_unit(Z: np.ndarray, strata: pd.DataFrame) -> float:
    """Descriptive: label-conditioned batch silhouette (evaluate_ablation_run.label_conditioned_asw) of the scored
    cells, mean over units."""
    import metatoken_metrics_core as mc

    vals = []
    for unit in mc._units(strata):
        idx, lab, bat = mc._unit_cells(strata, unit)
        value, _ = mc.label_conditioned_asw(np.asarray(Z[idx], dtype=np.float32), bat.astype(str), pd.Series(lab))
        if np.isfinite(value):
            vals.append(value)
    return float(np.mean(vals)) if vals else float("nan")


class Context:
    """One job: registry, run, stage, paths and the printing rule (blinding)."""

    def __init__(self, args, registry, run, stage):
        self.args = args
        self.registry = registry
        self.run = run
        self.stage = stage
        self.mi_root = Path(args.mi_root)
        self.out_root = self.mi_root / "metrics" / run["run_id"]
        self.blind = run["arm"] != "A0"
        self.versions = package_versions()
        self.code = code_record()
        self.files = {}

    def say(self, text: str):
        print(text, flush=True)

    def values(self, text: str):
        """Endpoint values: printed for A0 runs only."""
        if not self.blind:
            print(text, flush=True)

    def wrote(self, path: Path, seconds: float | None = None):
        rel = str(path.relative_to(self.out_root))
        self.files[rel] = sha256_file(path)
        self.say(f"wrote {path}" + ("" if seconds is None else f" ({seconds:.1f} s)"))

    def kept(self, *paths: Path):
        """Outputs kept because their inputs are unchanged: listed in the stage's marker like written ones."""
        for path in paths:
            if path.is_file():
                self.files[str(path.relative_to(self.out_root))] = sha256_file(path)
        self.say(f"kept {paths[0]} (inputs unchanged)")


def identity(ctx: Context, cid: str, entry: dict, mode: str, emb_key: str, space: str) -> dict:
    run = ctx.run
    return {"format": METRICS_FORMAT, "run_id": run["run_id"], "variant": run["variant"], "arm": run["arm"],
            "seed": run["seed"], "contrast": cid, "contrast_definition_sha256": definition_sha256(entry),
            "cell_set": entry["cell_set"], "mode": mode, "embedding": emb_key, "space": space}


def output_current(path: Path, inputs: dict, definition: str) -> bool:
    if not path.is_file():
        return False
    try:
        old = read_json(path)
    except (OSError, ValueError):
        return False
    return old.get("inputs") == inputs and old.get("contrast_definition_sha256") == definition


def score_set_mode(ctx: Context, cell_set: str, mode: str, rows: pd.DataFrame, contrasts: dict, record: dict,
                   record_sha: str):
    """Every contrast of a cell set under one mode: both embeddings, the registered spaces, A0 controls (stage a0).
    An embedding is loaded (and its sha256 checked) only if one of its outputs is not current."""
    import metatoken_metrics_core as mc

    directory = embedding_dir(ctx.mi_root, ctx.run["run_id"], cell_set, mode)
    n_rows = len(rows)
    section_all = rows["section"].astype(str).to_numpy()
    xy_all = rows[["x_um", "y_um"]].to_numpy(dtype=np.float64) if {"x_um", "y_um"} <= set(rows.columns) else None
    for stem, emb_key in EMBEDDINGS.items():
        declared = ((record.get("outputs") or {}).get(f"{emb_key}.f16.npy") or {}).get("sha256")
        inputs = {"embedding_record_sha256": record_sha, "embedding_file_sha256": declared,
                  "rows_sha256": rows.attrs["sha256"]}
        todo = []
        for cid, info in contrasts.items():
            for s, space, full in SCORINGS:
                if s != stem:
                    continue
                path = ctx.out_root / cid / mode / f"{stem}.{space}.json"
                if not ctx.args.overwrite and output_current(path, inputs, info["definition"]):
                    ctx.kept(path, path.with_name(f"{stem}.{space}.strata.tsv"))
                    continue
                todo.append((cid, info, space, full, path))
        controls = ctx.stage == "a0" and stem == "neighborhood" and mode == "NONE"
        if not todo and not controls:
            continue
        X, _ = load_embedding(directory, emb_key, record, n_rows)
        kmeans, statistics = None, {}
        for cid, info, space, full, path in todo:
            entry, strata, scored = info["entry"], info["strata"], info["scored"]
            t0 = time.time()
            path.parent.mkdir(parents=True, exist_ok=True)
            if space == "pca50":
                Z, explained = mc.pca_space(X, scored)
            else:
                Z, explained = X, None
            batches = tuple(entry["batches"])
            res, per, timings = mc.score_embedding(Z, strata, batches, section_all, xy_all, secondary=full)
            endpoints, per_unit = endpoint_block(res, full)
            if cid not in statistics:
                statistics[cid] = mc.embedding_statistics(X[scored])
            out = identity(ctx, cid, entry, mode, emb_key, space)
            out.update({"pca_explained_variance": explained, "endpoints": endpoints, "per_unit": per_unit,
                        "n_strata": int(res["n_strata"]), "n_cells": int(res["n_cells"]),
                        "units": [str(u) for u in mc._units(strata)], "nested_in_cap": info["nested"],
                        "cap_bound": info["cap_bound"], "nesting_problems": info["nesting_problems"],
                        "scored_cells_sha256": info["scored_sha"], "strata_sha256": info["strata_sha"],
                        "embedding_statistics": statistics[cid], "inputs": inputs})
            if full:
                descriptive = {"asw_label": asw_by_unit(Z, strata)}
                if cell_set in KMEANS_GLOBAL_SETS:
                    if kmeans is None:
                        label = ctx.registry["cell_sets"][cell_set]["quota_label"]
                        kmeans = mc.kmeans_global(X, rows[label].to_numpy(dtype=object))
                        kmeans.update(space="raw", embedding=emb_key, label_key=label)
                    descriptive["kmeans_global"] = kmeans
                out["descriptive"] = descriptive
            strata_path = path.with_name(f"{stem}.{space}.strata.tsv")
            write_text_atomic(strata_path, strata_values_tsv(strata, per, batches))
            out.update({"versions": ctx.versions, "code": ctx.code,
                        "seconds": {"total": round(time.time() - t0, 1),
                                    **{k: round(v, 1) for k, v in timings.items()}}})
            write_json(path, out)
            ctx.wrote(strata_path)
            ctx.wrote(path, time.time() - t0)
            ctx.values(f"  {cid} {mode} {emb_key} {space}: B {endpoints['B']:.4f} F {endpoints['F']:.4f} "
                       f"CBNR {endpoints['CBNR']:.4f} ({res['n_strata']} strata, {res['n_cells']} cells)")
        if controls:
            for cid, info in contrasts.items():
                a0_controls(ctx, cid, info, rows, X, inputs, xy_all)
        del X


def a0_controls(ctx: Context, cid: str, info: dict, rows: pd.DataFrame, X: np.ndarray, inputs: dict, xy_all):
    """controls.json of one contrast (A0 NONE, neighbourhood embedding in PCA-50 of the scored cells)."""
    import metatoken_metrics_core as mc

    path = ctx.out_root / cid / "controls.json"
    harmony_ok = harmonypy_available()
    anchor = anchor_of(ctx.registry)
    control_inputs = dict(inputs, harmonypy=harmony_ok, anchor=anchor, offset_control=OFFSET_CONTROL)
    if not ctx.args.overwrite and output_current(path, control_inputs, info["definition"]):
        ctx.kept(path)
        return
    t0 = time.time()
    entry, strata, scored, obs = info["entry"], info["strata"], info["scored"], info["obs"]
    batches = tuple(entry["batches"])
    batch_all = rows[entry["batch_key"]].to_numpy(dtype=object)
    unit_all = rows[entry["unit_key"]].to_numpy(dtype=object)
    Z, explained = mc.pca_space(X, scored)

    def bf(Zk):
        res = mc.score_embedding(Zk, strata, batches, secondary=False)[0]
        return {"B": res["B"], "F": res["F"]}

    a0 = dict(bf(Z), NMI_within=mc.within_batch_structure(Z, strata)["NMI_within"])
    out = {"format": CONTROLS_FORMAT, **{k: v for k, v in identity(ctx, cid, entry, "NONE", EMBEDDINGS["neighborhood"],
                                                                    "pca50").items() if k != "format"},
           "pca_explained_variance": explained, "anchor": anchor}
    Zh, version = mc.harmony_space(Z, scored, batch_all, random_state=0)
    if Zh is None:
        out["harmony"] = None
        out["harmony_skipped"] = "harmonypy is not installed: Harmony control skipped (--test_without_harmonypy)"
        ctx.say(f"  {cid}: {out['harmony_skipped']}")
    else:
        out["harmony"] = dict(bf(Zh), NMI_within=mc.within_batch_structure(Zh, strata)["NMI_within"],
                              version=version)
    Zc = mc.center_space(Z, scored, unit_all, batch_all)
    out["centring"] = bf(Zc)
    # The offset on A0 itself (descriptive: B >= 0 caps its fall at B(A0), below the SESOI once A0 is far from mixed)
    Zo, norm = mc.offset_control(Z, strata, batch_all, seed=0)
    out["offset"] = dict(norm=norm, **bf(Zo))
    # The registered offset control: the same offset (directions and A0 norm) added to the anchor space, where B has
    # room to fall; the summary judges it against the anchor
    Za = Zc if anchor == "centring" else Zh
    out["offset_anchor"] = None if Za is None else dict(
        norm=norm, anchor=anchor, **bf(mc.offset_control(Za, strata, batch_all, seed=0, norm=norm)[0]))
    rel_sd, drop = mc.calibrate_noise(Z, strata)
    out["noise"] = dict(rel_sd=rel_sd, nmi_drop=drop, **bf(mc.noise_control(Z, rel_sd)))
    if xy_all is not None:
        try:
            out["pseudo_batch"] = mc.pseudo_batch_B(Z, obs, entry["unit_key"], entry["label_key"], entry["batch_key"],
                                                    "section", batches, xy_all)
        except ValueError as error:
            out["pseudo_batch"] = {"B_pseudo": None, "B_pseudo_per_batch": {}, "problem": str(error)}
    else:
        out["pseudo_batch"] = {"B_pseudo": None, "B_pseudo_per_batch": {}, "problem": "no x_um / y_um"}
    out["nmi_random"] = mc.nmi_random(strata, seed=0)
    out["A0"] = a0
    out.update({"scored_cells_sha256": info["scored_sha"], "strata_sha256": info["strata_sha"],
                "inputs": control_inputs, "versions": ctx.versions, "code": ctx.code,
                "seconds": round(time.time() - t0, 1)})
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, out)
    ctx.wrote(path, time.time() - t0)
    harmony = out["harmony"]["B"] if out["harmony"] else float("nan")
    on_anchor = out["offset_anchor"] or {"B": float("nan"), "F": float("nan")}
    ctx.values(f"  {cid} controls: A0 B {a0['B']:.4f} F {a0['F']:.4f} NMI {a0['NMI_within']:.4f} | harmony B "
               f"{harmony:.4f} | centring B {out['centring']['B']:.4f} | offset B {out['offset']['B']:.4f} F "
               f"{out['offset']['F']:.4f} | offset on {anchor} B {on_anchor['B']:.4f} F {on_anchor['F']:.4f} | noise "
               f"B {out['noise']['B']:.4f} F {out['noise']['F']:.4f} (rel_sd {rel_sd:.3f}, NMI drop {drop:.4f}) | "
               f"nmi_random {out['nmi_random']:.4f}")


def current_metric_B(path: Path, inputs: dict, info: dict) -> float | None:
    """B of a metric file computed from exactly these inputs (embedding record and file, rows) and the contrast's
    current definition, scored cells and strata; None if there is no such file (e.g. the stage-1a file of PAD before
    stage 1a was rerun after an amendment of the contrast)."""
    if not path.is_file():
        return None
    try:
        metric = read_json(path)
    except (OSError, ValueError):
        return None
    current = (metric.get("inputs") == inputs and metric.get("contrast_definition_sha256") == info["definition"]
               and metric.get("scored_cells_sha256") == info["scored_sha"]
               and metric.get("strata_sha256") == info["strata_sha"])
    return float(metric["endpoints"]["B"]) if current else None


def mechanism(ctx: Context, plan: dict, rows: pd.DataFrame, cellset_rec: dict, info: dict):
    """mechanism.json of a token run (stage 1b): B of town_pairs per mode (neighbourhood PCA-50; taken from the mode's
    metric file only if that is current for these inputs and strata, else recomputed), the REF spread, leverage (raw
    neighbourhood embedding of the scored town_pairs cells) and token following (labelled town cells of the
    mechanism's section roles)."""
    import metatoken_metrics_core as mc

    mech_reg = ctx.registry["mechanism"]
    mech = plan["mechanism"]
    town, cid = mech["cell_set"], mech["contrast"]
    refs = ref_modes(ctx.registry)
    t0 = time.time()
    strata, scored = info["strata"], info["scored"]
    key = EMBEDDINGS["neighborhood"]
    raw = {}
    B, B_source = {}, {}
    inputs = {}
    for mode in ["PAD", "OWN", "SWAP"] + refs:
        directory = embedding_dir(ctx.mi_root, ctx.run["run_id"], town, mode)
        record_path = directory / "record.json"
        record_sha = sha256_file(record_path)
        X, file_sha = load_embedding(directory, key, read_json(record_path), len(rows))
        inputs[mode] = {"embedding_record_sha256": record_sha, "embedding_file_sha256": file_sha}
        reused = current_metric_B(ctx.out_root / cid / mode / "neighborhood.pca50.json",
                                  dict(inputs[mode], rows_sha256=rows.attrs["sha256"]), info)
        if reused is not None:
            B[mode], B_source[mode] = reused, "metric file"
        else:
            B[mode] = float(mc.endpoint_mixing(mc.pca_space(X, scored)[0], strata)[0]["B"])
            B_source[mode] = "recomputed"
        raw[mode] = X
    B["REF_mean"] = float(np.mean([B[m] for m in refs]))
    sub = rows[rows["role"].isin(list(mech_reg.get("sections_roles") or []))] if "role" in rows.columns else rows
    sub = sub[sub[mech_reg["label_key"]].notna()]
    labelled = ctx.registry["r1"].get("town_labelled_sections")
    if labelled:
        sub = sub[sub["section"].astype(str).isin([str(s) for s in labelled])]
    pos = sub.index.to_numpy()
    E_ref = np.mean([raw[m][pos] for m in refs], axis=0)
    fol = mc.following(raw["OWN"][pos], E_ref, raw["SWAP"][pos], sub[mech_reg["group_key"]].astype(str).to_numpy(),
                       sub[mech_reg["token_group_key"]].astype(str).to_numpy(),
                       sub[mech_reg["label_key"]].astype(str).to_numpy())
    S = np.sort(scored)
    E_ref_s = np.mean([raw[m][S] for m in refs], axis=0)
    lev = {"OWN_vs_REF": float(np.mean([mc.leverage(raw["OWN"][S], raw[m][S]) for m in refs])),
           "OWN_vs_REF_per_ref": {m: mc.leverage(raw["OWN"][S], raw[m][S]) for m in refs},
           "SWAP_vs_OWN": mc.leverage(raw["SWAP"][S], raw["OWN"][S]),
           "PAD_vs_REF_mean": mc.leverage(raw["PAD"][S], E_ref_s)}
    out = {"format": MECHANISM_FORMAT, "run_id": ctx.run["run_id"], "variant": ctx.run["variant"],
           "arm": ctx.run["arm"], "seed": ctx.run["seed"], "cell_set": town, "contrast": cid,
           "mechanism_definition_sha256": mech["definition_sha256"],
           "contrast_definition_sha256": info["definition"], "embedding": key,
           "B_town_pairs": {m: B[m] for m in ["PAD", "OWN", "SWAP"] + refs + ["REF_mean"]}, "B_source": B_source,
           "ref_modes": refs, "ref_spread": float(max(B[m] for m in refs) - min(B[m] for m in refs)),
           "leverage": lev, "following": fol, "n_cells": int(len(pos)), "n_cells_leverage": int(len(S)),
           "following_sections": sorted(sub["section"].astype(str).unique().tolist()),
           "scored_cells_sha256": info["scored_sha"], "strata_sha256": info["strata_sha"],
           "inputs": {"rows_sha256": rows.attrs["sha256"], "modes": inputs},
           "versions": ctx.versions, "code": ctx.code, "seconds": round(time.time() - t0, 1)}
    path = ctx.out_root / "mechanism.json"
    write_json(path, out)
    ctx.wrote(path, time.time() - t0)


def prepare_contrasts(registry: dict, registry_path, cell_set: str, cids: list, rows: pd.DataFrame,
                      cellset_rec: dict, refuse: bool = True) -> dict:
    """Strata, nesting and hashes of the contrasts of one cell set (identical for every run and mode). The nesting
    rule uses the caps the set was built with (built_caps). A stale set and a primary contrast that breaks the nesting
    rule are refused (refuse=False: reported in the contrasts' 'nesting_problems', none of them nested)."""
    import metatoken_metrics_core as mc

    caps, stale = built_caps(registry, registry_path, cell_set, cellset_rec)
    if stale and refuse:
        raise Refusal(f"cell set {cell_set} is not the one its sections table gives ({'; '.join(stale)}): rebuild it "
                      "(metatoken_cellsets.py --overwrite) and embed it again")
    set_reg = registry["cell_sets"][cell_set]
    out = {}
    for cid in cids:
        entry = registry["contrasts"][cid]
        obs, strata, scored = contrast_cells(entry, rows)
        nested, details = mc.nested_in_cap(entry, rows, caps, set_reg["quota_label"], set_reg.get("eligibility") or [])
        if stale:
            nested, details = False, dict(details, problems=[f"stale cell set: {p}" for p in stale]
                                          + details["problems"])
        if refuse and entry.get("role") == "primary" and not nested:
            raise Refusal(f"primary contrast {cid} breaks the nesting rule (its selection among the embedded cells "
                          f"would differ from the selection among all cells): {'; '.join(details['problems'])}")
        item = {"entry": entry, "obs": obs, "strata": strata, "scored": scored, "nested": bool(nested),
                "cap_bound": details["cap_bound"], "nesting_problems": details["problems"],
                "definition": definition_sha256(entry)}
        if strata is not None:
            item["scored_sha"] = mc.scored_cells_sha256(rows, scored)
            item["strata_sha"] = hashlib.sha256(
                mc.strata_definition_tsv(strata, tuple(entry["batches"])).encode("utf-8")).hexdigest()
        out[cid] = item
    return out


def score_run(args, registry: dict) -> int:
    manifests = read_manifests(args.manifest_file_path)
    run = run_of(registry, manifests, args.run_id)
    stage = args.stage
    ctx = Context(args, registry, run, stage)
    t_start = time.time()
    ctx.say(f"run {run['run_id']} ({run['variant']} = {run['arm']}, seed {run['seed']}), stage {stage}; MI_ROOT "
            f"{ctx.mi_root}; blinded output: {ctx.blind}")
    if stage == "a0" and anchor_of(registry) == "harmony" and not harmonypy_available():
        if not args.test_without_harmonypy:
            raise Refusal("the registered SESOI anchor is harmony (rule R1-g / r1.sesoi_anchor) and harmonypy is not "
                          "installed: install it, or register the centring anchor by an R1 amendment before any A0 "
                          "metric is computed (never a silent fallback)")
        ctx.say("TEST MODE: harmonypy is not installed; the Harmony control is skipped (--test_without_harmonypy)")
    plan = stage_plan(registry, args.mi_root, run, stage, args.contrasts, registry_path=args.registry)
    for cid, reason in plan["skipped"].items():
        ctx.say(f"skipped contrast {cid}: {reason}")
    if not plan["contrasts"]:
        raise Refusal("no contrast to score (no built cell set)")
    if plan["stale_sets"]:
        raise Refusal("cell sets that their sections table no longer gives (rebuild them with metatoken_cellsets.py "
                      "--overwrite and embed them again): " + "; ".join(
                          f"{s}: {', '.join(p)}" for s, p in plan["stale_sets"].items()))
    waiting = {key: item["problems"] for key, item in plan["inputs"].items() if item["problems"]}
    if waiting:
        raise Refusal("embeddings not complete: " + "; ".join(f"{key}: {', '.join(p)}" for key, p in waiting.items()))
    ctx.out_root.mkdir(parents=True, exist_ok=True)
    marker = marker_path(ctx.mi_root, run["run_id"], stage)
    if marker.exists():
        marker.unlink()   # rewritten last, once every output of the stage is current again
    unscorable = {}
    sets = list(dict.fromkeys(item["cell_set"] for item in plan["contrasts"].values()))
    mechanism_info = None
    for cell_set in sets:
        cellset_rec = plan["cellsets"][cell_set]
        rows = load_rows(ctx.mi_root, cell_set, cellset_rec)
        cids = [cid for cid, item in plan["contrasts"].items() if item["cell_set"] == cell_set]
        prepared = prepare_contrasts(registry, args.registry, cell_set, cids, rows, cellset_rec)
        for cid in list(prepared):
            if prepared[cid]["strata"] is None:
                unscorable[cid] = "no stratum has >= 100 cells in the contrast's batches"
                ctx.say(f"WARNING: contrast {cid} has no qualifying stratum: not scored")
                del prepared[cid]
        modes = list(dict.fromkeys(m for cid in cids for m in plan["contrasts"][cid]["modes"]))
        for mode in modes:
            in_mode = {cid: prepared[cid] for cid in prepared if mode in plan["contrasts"][cid]["modes"]}
            if not in_mode:
                continue
            directory = embedding_dir(ctx.mi_root, run["run_id"], cell_set, mode)
            record_sha = plan["inputs"][f"{cell_set}/{mode}"]["record_sha256"]
            record = read_json(directory / "record.json")
            if sha256_file(directory / "record.json") != record_sha:
                raise Refusal(f"{directory}/record.json changed while the job ran")
            obs_sha = sha256_file(directory / "obs.parquet")
            if obs_sha != rows.attrs["sha256"]:
                raise Refusal(f"{directory}/obs.parquet is not the cell set's rows.parquet (other bytes)")
            t0 = time.time()
            score_set_mode(ctx, cell_set, mode, rows, in_mode, record, record_sha)
            ctx.say(f"scored {cell_set}/{mode}: {len(in_mode)} contrast(s) in {time.time() - t0:.0f} s")
        mech = plan["mechanism"]
        if mech and mech["cell_set"] == cell_set and mech["contrast"] in prepared:
            mechanism_info = (rows, cellset_rec, prepared[mech["contrast"]])
    if mechanism_info is not None:
        mechanism(ctx, plan, *mechanism_info)
    if args.contrasts:
        ctx.say(f"--contrasts given: {marker.name} is not written (rerun without --contrasts to mark the stage "
                "complete)")
        return 0
    complete = {"format": COMPLETE_FORMAT, **job_context(), "run_id": run["run_id"], "variant": run["variant"],
                "arm": run["arm"], "seed": run["seed"], "stage": stage,
                "registry_sha256": sha256_file(args.registry), "contrasts": _marker_contrasts(plan),
                "skipped_contrasts": plan["skipped"], "unscorable_contrasts": unscorable,
                "mechanism": plan["mechanism"], "inputs": _marker_inputs(plan),
                "files": dict(sorted(ctx.files.items())), "versions": ctx.versions, "code": ctx.code,
                "seconds": round(time.time() - t_start, 1)}
    write_json(marker, complete)
    ctx.say(f"wrote {marker} ({len(ctx.files)} output files of the stage, written or kept; "
            f"{time.time() - t_start:.0f} s)")
    return 0


# ----------------------------------------------------------------------------------------------------------------------
# Strata report
# ----------------------------------------------------------------------------------------------------------------------
def strata_report(args, registry: dict) -> int:
    import metatoken_decision as md

    wanted = list(args.contrasts or registry["contrasts"])
    rows_by_set = {}
    print(f"Strata report (registry status {registry.get('status')}): qualifying strata have >= 100 cells in every "
          "batch (any 2 batches for require_all false); m = min(1000, counts) cells per batch.")
    for cid in wanted:
        if cid not in registry["contrasts"]:
            raise Refusal(f"unknown contrast {cid}")
        entry = registry["contrasts"][cid]
        cell_set = entry["cell_set"]
        record = cellset_record(args.mi_root, cell_set)
        head = (f"\n{cid} ({entry.get('role')}{', claim ' + entry['claim'] if entry.get('claim') else ''}): cell set "
                f"{cell_set}, unit {entry['unit_key']}, label {entry['label_key']}, batch {entry['batch_key']} "
                f"{list(entry['batches'])}, filter {entry.get('filter') or {}}")
        print(head)
        if record is None:
            print("  cell set not built")
            continue
        if cell_set not in rows_by_set:
            rows_by_set[cell_set] = load_rows(args.mi_root, cell_set, record)
            stale = built_caps(registry, args.registry, cell_set, record)[1]
            if stale:
                print(f"  CELL SET STALE: {cell_set} is not the one its sections table gives ({'; '.join(stale)}): "
                      "rebuild it before embedding (the metric job refuses it)")
        rows = rows_by_set[cell_set]
        prepared = prepare_contrasts(registry, args.registry, cell_set, [cid], rows, record, refuse=False)[cid]
        if entry.get("role") == "primary" and not prepared["nested"]:
            print("  NESTING FAILS: the metric job refuses this primary contrast")
        print(f"  nested_in_cap {prepared['nested']} (cap_bound {prepared['cap_bound']})"
              + (f"; problems: {'; '.join(prepared['nesting_problems'])}" if prepared["nesting_problems"] else ""))
        counts = unit_counts(entry, prepared["obs"], prepared["strata"])
        for c in counts:
            if c["n_strata"]:
                print(f"  unit {c['unit']}: {c['n_strata']} strata, m {c['m_min']}-{c['m_max']}, {c['n_cells']:,} "
                      f"cells; labels {', '.join(c['labels'])}")
            else:
                print(f"  unit {c['unit']}: no qualifying stratum (left out of B and F)")
        n_units = sum(1 for c in counts if c["n_strata"])
        total = sum(c["n_cells"] for c in counts)
        verdict = ""
        if entry.get("role") == "primary":
            verdict = ("testable" if n_units >= md.MIN_UNITS_PRIMARY else
                       f"UNTESTABLE (fewer than {md.MIN_UNITS_PRIMARY} units with a qualifying stratum; registered)")
        print(f"  units with a qualifying stratum: {n_units} of {len(counts)}; scored cells {total:,}"
              + (f" -> {verdict}" if verdict else ""))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registry", required=True, help="metatoken_testbeds/registry.yaml (registration).")
    parser.add_argument("--mi_root", required=True, help="MI_ROOT: cellsets/, embeddings/, metrics/ (written).")
    parser.add_argument("--manifest_file_path", action="append", default=[],
                        help="Campaign manifest.tsv (give it again for a Phase-2 manifest).")
    parser.add_argument("--run_id", help="The run to score (manifest run_id).")
    parser.add_argument("--stage", choices=STAGES, help="a0 (A0, NONE + controls), 1a (token run, PAD) or 1b (token "
                                                        "run, REF-*/OWN/SWAP/MATCH + mechanism).")
    parser.add_argument("--contrasts", nargs="+", default=None,
                        help="Score only these contrasts (no completeness marker is written).")
    parser.add_argument("--overwrite", action="store_true", help="Rescore outputs whose inputs are unchanged.")
    parser.add_argument("--strata_report", action="store_true",
                        help="Print the qualifying strata per contrast and unit from the rows only, and exit.")
    parser.add_argument("--test_without_harmonypy", action="store_true",
                        help="Tests only: without harmonypy, write controls.json without the Harmony control instead "
                             "of refusing (the summary refuses a harmony anchor without it).")
    args = parser.parse_args(argv)
    try:
        registry = load_registry(args.registry)
        if args.strata_report:
            return strata_report(args, registry)
        if not args.run_id or not args.stage or not args.manifest_file_path:
            parser.error("--run_id, --stage and --manifest_file_path are required (or --strata_report)")
        if registry.get("status") not in SCORING_STATUSES:
            raise Refusal(f"registry status {registry.get('status')!r}: the cell sets and modes depend on the R1 "
                          f"outcomes (status registered or calibrated needed)")
        check_selection_constants(registry)
        return score_run(args, registry)
    except Refusal as error:
        print(f"REFUSED: {error}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
