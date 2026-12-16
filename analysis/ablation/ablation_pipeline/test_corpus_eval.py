"""
Offline tests of the evaluation of the corpus ablation campaign on labelled held-out data, with the pinned TERRA code
(first on PYTHONPATH) and its environment (torch, datasets, scanpy, scib_metrics, wandb):
1. units: the evaluation-data rule of corpus_ablation_utils (corpus rows -> the corpus-layout dataset, mini-corpus rows
   -> the names tokenize_dataset.py gives the mini-corpus plan's datasets, distinct from the lung ablation campaign's),
   the tokenizer config of the held-out data against all 158 corpus configs, the env files and Python 3.10 syntax; the
   commands of FARM_corpus_eval.md (one line with single spaces, bash syntax, its bjobs guards with a stub bjobs in
   every state, the removal line of section 1);
2. end to end on synthetic data, from an export laid out as on the farm (the ablation pipeline,
   create_tokenized_dataset.py, the two tokenizer configs with test paths) and the repository's evaluation env file next
   to a test campaign env file: a compact "corpus" part tokenized with a corpus tokenizer config, the campaign's configs
   (generate_corpus_ablation_runs.sh, a tiny base model), three corpus runs with random weights packaged by
   package_run.py, tokenize_corpus_eval_data.lsf (config check, md5 of the silver files, create_tokenized_dataset.py,
   the record of the input files corpus_eval_provenance.json, dataset check and its corpus_eval_check.json), refusals
   of check_corpus_eval_dataset.py (incl. an interrupted tokenization and silver files changed during it), the check
   file during a re-check (kept while it runs, replaced on a pass, removed on an error; size and time taken before the
   md5s), the evaluation job evaluate_corpus_ablation_array.lsf (site scripts stubbed) for the three runs in drop mode,
   its rerun, its refusals (untrained row, unchecked data), the refusal of keep mode, and the summary;
3. the guard of evaluate_ablation_run.py --eval_dataset_path: a matching dataset is accepted, mismatching ones
   (settings, factors, token dictionary, layout, provenance, input silver files; the refusal names the runbook section
   that makes the data again) and unchecked ones (no record, no record of the input files) are refused, keep mode is
   refused, the label file contents are a compared marker input, and without the option the marker inputs are those of
   before;
4. submit_corpus_evaluation_array.sh as a dry run with stub bjobs/md5sum: row states (corpus rows wait until their
   data are complete and passed the check for the current label files, compared by size and time, else by md5, hashed
   once per process; mini-corpus rows wait until their dataset records the current label files), selection by number,
   category or variant, the queued rows of its own arrays only, RECHECK, options, refusals; the removal line of
   FARM_corpus_eval.md section 7;
5. summarize_corpus_evaluation.py on synthetic evaluation outputs (values, statistics, statuses incl. evaluations on
   other data or labels, figures with and without the base, the corpus base label);
6. a change of the held-out data after the evaluation (end to end, after 2 and 3): a silver file written again with
   the same contents keeps the data ready; one rewritten in place with the same cells (other labels) is refused by the
   job, the guard and the dataset check, and the summary leaves the runs out; after the dataset is removed and
   tokenized again (cells dropped from another file), the evaluations are stale and the job evaluates again;
7. the Cervilla data of the metatoken integration test (datasets/corpus_eval_cervilla_xc_3p.env; units in 1, end to
   end after 6): the tokenizer config against the corpus configs with include_special_tokens: true, the env file, the
   config and record checks with --include_special_tokens, and tokenize_corpus_eval_data.lsf on three Cervilla-like
   sections with borrowed slots (it waits for the preparation's .done file; the record and the special token columns,
   check (f) of the batch values, its refusal of a wrong batch value, and the refusals across the two settings). These
   10 checks need files of the metatoken export (CERVILLA_EXPORT_FILES); in the corpus_eval export of
   FARM_corpus_eval.md, which lacks them, they are skipped (SKIP lines; 130 checks instead of 140).

Usage (about 6-10 minutes; 13 minutes on a laptop CPU):
```bash
PYTHONPATH=/nfs/team361/sb75/terra_corpus_ablation/src python test_corpus_eval.py \
    --corpus_config /nfs/team361/sb75/terra_corpus_ablation/configs/model/hst_corpus_110m/hst_corpus_110m_knn10_seq256.yaml
```
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import hashlib
import io
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from ablation_utils import (file_md5s_by_name, format_file_md5s, get_runs, get_tokenized_dataset_path,  # noqa: E402
                            load_plan)
from corpus_ablation_utils import (CORPUS_EVAL_CHECK_FILE_NAME, CORPUS_EVAL_PROVENANCE_FILE_NAME,  # noqa: E402
                                   CORPUS_GCRD_CONSTANTS, corpus_layout_dataset_path, data_source, eval_dataset_path,
                                   eval_dataset_paths, eval_dataset_problem, label_files_identity, minicorpus_plan,
                                   minicorpus_tokenizations, tokenizer_config_dataset_path, write_minicorpus_plan)

N_PASS = 0
EVAL_NAME = "xhl_gse250346_1p"
CORPUS_NAME = "hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_16_8704"
EVAL_ENV = "corpus_eval_xhl_gse250346_1p.env"
MINI_EVAL_ENV = "corpus_eval_xhl_gse250346_1p_minicorpus.env"
LUNG_CONFIG = "config/cell-graph-tokenizer/cell-graph-tokenizer_xhl_gse250346_1p.yaml"
REFERENCE_CONFIG = "config/cell-graph-tokenizer/cell-graph-tokenizer_xhl1020-1-16b_1p.yaml"
CORPUS_PART = "xhl1020-1-16b_1p"
# The Cervilla data of the metatoken integration test: the corpus layout with the special token columns
CERVILLA_NAME = "cervilla_xc_3p"
CERVILLA_ENV = "corpus_eval_cervilla_xc_3p.env"
CERVILLA_CONFIG = "config/cell-graph-tokenizer/cell-graph-tokenizer_cervilla_xc_3p.yaml"
SPECIAL_TOKEN_COLUMNS = ["assay_value", "species_value", "tissue_value", "gene_panel_value", "batch_value"]
# The Cervilla cases need files of the metatoken export (FARM_metatoken.md) that the corpus_eval export
# (FARM_corpus_eval.md) does not hold; without them the 10 Cervilla checks are skipped (130 checks)
CERVILLA_EXPORT_FILES = ["analysis/data_preparation/heldout_batch_ids.py",
                         "analysis/inference/metatoken_testbeds/cervilla_sections.tsv", CERVILLA_CONFIG]
N_CERVILLA_UNIT_CHECKS, N_CERVILLA_END_TO_END_CHECKS = 4, 6
# Synthetic genes: 120 vocabulary genes; the corpus part probes 0-74, the held-out panel 0-79 (75-79 never detected in
# the corpus training cells) and 5 genes outside the vocabulary
N_VOCABULARY = 120
LUNG_GENES = list(range(80))
LUNG_EXTRA_GENES = [f"ENSG9{i:010d}" for i in range(5)]
CORPUS_GENES = list(range(75))
NEW_FILES = ["check_corpus_eval_dataset.py", "summarize_corpus_evaluation.py", "test_corpus_eval.py",
             "corpus_ablation_utils.py", "evaluate_ablation_run.py", "ablation_utils.py", "prepare_cervilla_data.py",
             "cervilla_labels.py", "test_prepare_cervilla_data.py", "diagnose_cervilla_labels.py"]
# Every command of FARM_corpus_eval.md starts with the fetch of the shared checkout; most then change into the export
FARM_PREFIX = "cd /nfs/team361/sb75/terra-reproducibility && git fetch origin"
FARM_PIPELINE_CD = "cd /nfs/team361/sb75/review_exports/corpus_eval/analysis/ablation/ablation_pipeline && "
# The bjobs guard of the runbook: any job that bjobs lists as unfinished, or any bjobs error, means wait
FAIL_CLOSED_GUARD = '2>&1 || true; } | grep -q -v -E "^(DONE|EXIT)$|is not found|No unfinished job|^$"'
UNFINISHED_STATES = ["PEND", "PROV", "WAIT", "RUN", "PSUSP", "USUSP", "SSUSP", "UNKWN", "ZOMBI"]


def check(condition, message):
    global N_PASS
    if not condition:
        raise AssertionError(message)
    N_PASS += 1
    print(f"PASS {message}", flush=True)


def source_env(env_file_path: Path, names: list) -> dict:
    """Values of `names` after sourcing an env file with bash."""
    script = 'source "$1" >/dev/null 2>&1; shift; for name in "$@"; do printf "%s\\0" "${!name-}"; done'
    output = subprocess.run(["bash", "-c", script, "bash", str(env_file_path), *names], capture_output=True,
                            text=True, check=True).stdout
    return dict(zip(names, output.split("\0")[:len(names)]))


def format_ranges(indices) -> str:
    """LSF array specification of indices, as the submit scripts print it (e.g. [1, 2, 3, 7] -> '1-3,7')."""
    parts = []
    for index in sorted(indices):
        if parts and parts[-1][1] == index - 1:
            parts[-1][1] = index
        else:
            parts.append([index, index])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in parts)


def cervilla_files_missing() -> list:
    """The files of CERVILLA_EXPORT_FILES that this checkout or export lacks."""
    return [name for name in CERVILLA_EXPORT_FILES if not (REPO_ROOT / name).is_file()]


def file_md5(file_path: Path) -> str:
    return hashlib.md5(Path(file_path).read_bytes()).hexdigest()


def read_marker(file_path: Path) -> dict:
    return dict(line.split(": ", 1) for line in Path(file_path).read_text().splitlines() if ": " in line)


def stub_bin(root: Path) -> Path:
    """bjobs (BJOBS_OUTPUT / BJOBS_ERROR) and md5sum (macOS has md5) stubs."""
    bin_folder = root / "bin"
    bin_folder.mkdir(exist_ok=True)
    (bin_folder / "bjobs").write_text("#!/bin/bash\nif [ -n \"${BJOBS_ERROR:-}\" ]; then echo \"${BJOBS_ERROR}\" >&2; "
                                      "exit 255; fi\ncat \"${BJOBS_OUTPUT:-/dev/null}\"\n")
    md5 = shutil.which("md5sum")
    (bin_folder / "md5sum").write_text("#!/bin/bash\n" + (f'exec {md5} "$@"\n' if md5 else
                                                          'printf "%s  %s\\n" "$(md5 -q "$1")" "$1"\n'))
    for path in bin_folder.iterdir():
        path.chmod(0o755)
    return bin_folder


# ---- synthetic campaign

def token_dictionary() -> dict:
    """Special tokens, the vocabulary genes and the special values (incl. the borrowed slots spv_1020_batch0-8, and,
    appended, the CosMx, breast and colon values and the Cervilla slots spv_1022_batch38-49)."""
    token_dict = {"<pad>": 0, "<mask>": 1, "<cls>": 2, "spt_batch": 3, "spt_gene_panel": 4, "spt_assay": 5,
                  "spt_species": 6, "spt_tissue": 7}
    for i in range(N_VOCABULARY):
        token_dict[f"ENSG{i:011d}"] = len(token_dict)
    for key in ["spv_xenium", "spv_homo_sapiens", "spv_lung"] + [f"spv_1020_batch{k}" for k in range(16)]:
        token_dict[key] = len(token_dict)
    for key in ["spv_cosmx", "spv_breast", "spv_colon"] + [f"spv_1022_batch{k}" for k in range(38, 50)]:
        token_dict[key] = len(token_dict)
    return token_dict


def write_section(file_path: Path, genes: list, n_cells: int, dataset_id: int, batch: str, rng, rates: np.ndarray,
                  labels: bool, assay: str = "xenium", tissue: str = "lung"):
    import anndata as ad
    import scipy.sparse as sp

    gene_ids = [gene if isinstance(gene, str) else f"ENSG{gene:011d}" for gene in genes]
    gene_rates = np.array([rates[gene] if isinstance(gene, int) else 1.5 for gene in genes])
    counts = rng.poisson(gene_rates, (n_cells, len(genes))).astype(np.int64)
    for row in range(n_cells):  # at least 10 detected genes, as the corpus floor
        if (counts[row] > 0).sum() < 10:
            counts[row, rng.choice(len(genes), 10, replace=False)] += 1
    coordinates = rng.uniform(0, 1000, (n_cells, 2)).astype(np.float32)
    obs = pd.DataFrame({"cell_id": [f"{dataset_id}_{batch}_{i}" for i in range(n_cells)]},
                       index=[f"cell{i}" for i in range(n_cells)])
    if labels:
        region = np.where(coordinates[:, 0] < 400, "Normal alveoli", np.where(coordinates[:, 1] < 500, "Fibrosis",
                                                                               "Airway"))
        obs["region_type"] = np.where(rng.random(n_cells) < 0.15, "Unassigned", region)
    adata = ad.AnnData(X=sp.csr_matrix(counts), obs=obs,
                       var=pd.DataFrame({"ensembl_id": gene_ids}, index=[f"GENE{i}" for i in range(len(genes))]),
                       obsm={"spatial": coordinates},
                       uns={"dataset_id": dataset_id, "batch": batch, "assay": assay, "species": "homo_sapiens",
                            "tissue": tissue})
    file_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(file_path)
    return counts


def norm_factors(corpus_counts: list) -> pd.DataFrame:
    """Factors of the corpus part's cells as compute_cohort_norm_factors.py writes them (every vocabulary gene has a
    row; never detected genes get the tie_break_mean fill)."""
    genes = [f"ENSG{i:011d}" for i in range(N_VOCABULARY)]
    sums, n_probing, n_nonzero = np.zeros(N_VOCABULARY), np.zeros(N_VOCABULARY), np.zeros(N_VOCABULARY)
    for counts in corpus_counts:
        sums[CORPUS_GENES] += counts.sum(axis=0)
        n_probing[CORPUS_GENES] += len(counts)
        n_nonzero[CORPUS_GENES] += (counts > 0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        factors = pd.DataFrame({"gene_id": genes, "nonzero_mean": sums / n_nonzero, "mean": sums / n_probing,
                                "n_cells": n_probing, "n_nonzero_cells": n_nonzero,
                                "probing_cell_mean": sums / n_probing, "n_probing_cells": n_probing})
    detected = factors["n_nonzero_cells"] > 0
    factors["tie_break_mean"] = np.where(detected, factors["probing_cell_mean"],
                                         factors.loc[detected, "probing_cell_mean"].max() + 1)
    return factors


def tiny_base_config(file_path: Path):
    """The base config with a tiny model (CPU)."""
    config = yaml.safe_load(open(HERE / "base_config.yaml"))
    config["meta"].update({"enc_emb_dim": 16, "pred_emb_dim": 16, "num_heads": 2, "enc_depth": 1, "pred_depth": 1})
    file_path.write_text(yaml.safe_dump(config, sort_keys=False))


def rewrite_assignments(text: str, values: dict) -> str:
    """The lines NAME=... of an env file with new values (the other lines unchanged)."""
    lines = []
    for line in text.splitlines():
        name = line.split("=", 1)[0]
        lines.append(f'{name}="{values[name]}"' if "=" in line and name in values and not line.startswith("#")
                     else line)
    return "\n".join(lines) + "\n"


def make_campaign(root: Path, name: str, corpus_config: Path, with_data: bool, terra_src: Path | None) -> dict:
    """A campaign as on the farm: data folder, factors, pinned code folder, the env files (the repository's evaluation
    env files next to a test campaign env file) and the generated configs (generate_corpus_ablation_runs.sh)."""
    base = root / name
    data = base / "DATASETS"
    (data / "tokenizer").mkdir(parents=True)
    token_dict = token_dictionary()
    (data / "tokenizer" / "token_dictionary_homo_sapiens.pkl").write_bytes(pickle.dumps(token_dict))
    rng = np.random.default_rng(0)
    rates = np.exp(rng.normal(0.2, 0.8, N_VOCABULARY))
    corpus_counts = []
    if with_data:
        for k in range(3):  # held-out sections (borrowed batch slots, as prepare_lung_data.py)
            write_section(data / "silver" / EVAL_NAME / f"{EVAL_NAME}_SAMPLE{k}.h5ad", LUNG_GENES + LUNG_EXTRA_GENES,
                          170 + 30 * k, 1020, f"batch{k}", rng, rates, labels=True)
        for k in range(2):  # a corpus part
            corpus_counts.append(write_section(data / "silver" / CORPUS_PART / f"{CORPUS_PART}_batch{k}.h5ad",
                                               CORPUS_GENES, 160, 1020, f"batch{8 + k}", rng, rates, labels=False))
    else:
        corpus_counts.append(rng.poisson(rates[CORPUS_GENES], (50, len(CORPUS_GENES))))
    factor_file_path = base / "artifacts" / "data" / "hst_corpus_110m_train_norm_factors.csv"
    factor_file_path.parent.mkdir(parents=True)
    norm_factors(corpus_counts).to_csv(factor_file_path, index=False)
    code_path = base / "terra_corpus_ablation"
    (code_path / "configs" / "model" / "hst_corpus_110m").mkdir(parents=True)
    (code_path / "CODE_VERSION").write_text("terra 3a620d7ae1f70525aafa596aab367f7648d053c0\n")
    if terra_src is not None:  # a copy, as setup_code.sh makes it (terra.__file__ under CODE_PATH; CODE_VERSION found)
        shutil.copytree(terra_src, code_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(corpus_config, code_path / "configs" / "model" / "hst_corpus_110m" / "hst_corpus_110m_knn10_seq256.yaml")
    shutil.copy(HERE / "ablation_plan.yaml", base / "ablation_plan.yaml")
    tiny_base_config(base / "base_config.yaml")
    artifact = base / "artifacts" / "corpus0p1_ablation"
    envs = base / "envs"
    envs.mkdir()
    (envs / "corpus_sub0p1pct.env").write_text(rewrite_assignments(
        (HERE / "datasets" / "corpus_sub0p1pct.env").read_text(),
        {"ARTIFACT_FOLDER_PATH": artifact, "PLAN_FILE_PATH": base / "ablation_plan.yaml",
         "BASE_CONFIG_FILE_PATH": base / "base_config.yaml", "DATA_DIRECTORY_PATH": data,
         "NORM_FACTOR_FILE_PATH": factor_file_path, "CODE_PATH": code_path,
         "ENV_PATH": Path(sys.executable).parent.parent}))
    shutil.copy(HERE / "datasets" / EVAL_ENV, envs / EVAL_ENV)
    result = subprocess.run(["bash", str(HERE / "generate_corpus_ablation_runs.sh"), str(envs / "corpus_sub0p1pct.env")],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"generate_corpus_ablation_runs.sh failed: {result.stdout[-2000:]}{result.stderr[-2000:]}")
    manifest = pd.read_csv(artifact / "manifest.tsv", sep="\t", dtype=str)
    values = source_env(envs / EVAL_ENV, ["EVAL_CORPUS_DATASET_PATH", "EVAL_ARTIFACT_FOLDER_PATH", "LABEL_FILE_PATHS",
                                          "CORPUS_DATASET_PATH", "PLAN_FILE_PATH"])
    return {"base": base, "data": data, "factors": factor_file_path, "code_path": code_path, "artifact": artifact,
            "envs": envs, "eval_env": envs / EVAL_ENV, "manifest": manifest, "token_dict": token_dict,
            "token_dictionary_path": data / "tokenizer" / "token_dictionary_homo_sapiens.pkl", **values}


def row_of(campaign: dict, variant: str, replicate: int = 1) -> dict:
    manifest = campaign["manifest"]
    return manifest[(manifest["variant"] == variant) & (manifest["replicate"] == str(replicate))].iloc[0].to_dict()


def package(row: dict, token_dict: dict, seed: int):
    """A trained run with random weights: params.yaml, the latest checkpoint at the last epoch, package_run.py and
    training_complete, as run_corpus_ablation_array.lsf leaves it."""
    import torch

    from terra.utils.helper import init_model_from_config

    config = yaml.safe_load(open(row["config_file_path"]))
    run_folder_path = Path(row["run_folder_path"])
    run_folder_path.mkdir(parents=True, exist_ok=True)
    (run_folder_path / "params.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    torch.manual_seed(seed)
    encoder, predictor = init_model_from_config(config, token_dict, "cpu")
    with torch.no_grad():
        for parameter in encoder.parameters():
            parameter.add_(0.05 * torch.randn(parameter.shape))
    encoder_state = {f"module.{key}": value for key, value in encoder.state_dict().items()}
    torch.save({"encoder": encoder_state, "predictor": {f"module.{key}": value for key, value
                                                        in predictor.state_dict().items()},
                "target_encoder": encoder_state, "epoch": config["optimization"]["epochs"] - 1},
               run_folder_path / "terra-latest.pth.tar")
    result = subprocess.run([sys.executable, "package_run.py", "--run_folder_path", str(run_folder_path),
                             "--norm_factor_file_path", config["data"]["norm_factor_file_path"]],
                            capture_output=True, text=True, cwd=HERE)
    if result.returncode != 0:
        raise RuntimeError(result.stdout + result.stderr)
    (run_folder_path / "training_complete").write_text("trained: test\n")


def make_export(root: Path, campaign: dict) -> Path:
    """The export of FARM_corpus_eval.md (ablation pipeline, create_tokenized_dataset.py, the tokenizer configs of the
    lung and the corpus reference), with the Cervilla tokenizer config and heldout_batch_ids.py (check (f) of the
    Cervilla data) when they are there (the metatoken export holds them), the configs with the campaign's test paths."""
    export = root / "export"
    shutil.copytree(HERE, export / "analysis" / "ablation" / "ablation_pipeline",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (export / "analysis" / "tokenization").mkdir(parents=True)
    shutil.copy(REPO_ROOT / "analysis" / "tokenization" / "create_tokenized_dataset.py",
                export / "analysis" / "tokenization")
    with_cervilla = not cervilla_files_missing()
    if with_cervilla:
        (export / "analysis" / "data_preparation").mkdir(parents=True)
        shutil.copy(REPO_ROOT / "analysis" / "data_preparation" / "heldout_batch_ids.py",
                    export / "analysis" / "data_preparation")
    for config_name in [LUNG_CONFIG, REFERENCE_CONFIG] + ([CERVILLA_CONFIG] if with_cervilla else []):
        config = yaml.safe_load(open(REPO_ROOT / config_name))
        config["paths"].update({"data_directory_path": f"{campaign['data']}/",
                                "norm_factor_file_path": str(campaign["factors"]),
                                "token_dictionary_file_path": str(campaign["token_dictionary_path"])})
        (export / config_name).parent.mkdir(parents=True, exist_ok=True)
        (export / config_name).write_text(yaml.safe_dump(config))
    return export


# ---- 1. units

def python_heredocs(text: str) -> list:
    """The Python of the <<'PY' ... PY here-documents of a shell script."""
    blocks, block = [], None
    for line in text.splitlines():
        if block is None:
            if line.rstrip().endswith("<<'PY'"):
                block = []
        elif line == "PY":
            blocks.append("\n".join(block))
            block = None
        else:
            block.append(line)
    return blocks


def farm_commands() -> list:
    """The lines of the ```bash blocks of FARM_corpus_eval.md, one list per block."""
    blocks, block = [], None
    for line in (HERE / "FARM_corpus_eval.md").read_text().splitlines():
        if block is None:
            if line.strip() == "```bash":
                block = []
        elif line.strip() == "```":
            blocks.append(block)
            block = None
        else:
            block.append(line)
    return blocks


def run_guard(condition: str, bin_folder: Path, folder: Path, output: str | None, pipefail: bool = False) -> str:
    """'WAIT' or 'GO': the bjobs condition of a runbook guard with the stub bjobs printing `output` (None: bjobs fails
    with 'LSF is down'), in a shell with or without pipefail."""
    output_file = folder / "bjobs_output.txt"
    output_file.write_text(f"{output}\n" if output else "")
    env = {**os.environ, "PATH": f"{bin_folder}:{os.environ['PATH']}", "BJOBS_OUTPUT": str(output_file)}
    if output is None:
        env["BJOBS_ERROR"] = "LSF is down. Please wait ..."
    return subprocess.run(["bash", *(["-o", "pipefail"] if pipefail else []), "-c",
                           f"if {condition}; then echo WAIT; else echo GO; fi"], capture_output=True,
                          text=True, env=env).stdout.strip()


def test_units(corpus_config: Path):
    for name in NEW_FILES:
        ast.parse((HERE / name).read_text(), feature_version=(3, 10))
    check(True, "Python 3.10 syntax of the new and changed scripts")
    heredocs = [block for name in ["submit_corpus_evaluation_array.sh", "evaluate_corpus_ablation_array.lsf"]
                for block in python_heredocs((HERE / name).read_text())]
    for block in heredocs:
        ast.parse(block, feature_version=(3, 10))
    check(len(heredocs) == 2, "Python 3.10 syntax of the Python here-documents of the submit script and the job")
    for name in ["submit_corpus_evaluation_array.sh", "evaluate_corpus_ablation_array.lsf",
                 "tokenize_corpus_eval_data.lsf", f"datasets/{EVAL_ENV}", f"datasets/{MINI_EVAL_ENV}",
                 "prepare_cervilla_data.lsf", f"datasets/{CERVILLA_ENV}"]:
        subprocess.run(["bash", "-n", str(HERE / name)], check=True)
    check(True, "bash syntax of the job, submit and env files")

    # The md5s of files by name (the silver files of a provenance, the label files of evaluation_complete)
    folder = Path(tempfile.mkdtemp(prefix="test_corpus_eval_md5_"))
    (folder / "a").mkdir()
    files = [folder / "s1.h5ad", folder / "s0.h5ad", folder / "a" / "s0.h5ad"]
    for i, file_path in enumerate(files):
        file_path.write_bytes(b"x" * (i + 1))
    cache = {}
    md5s = file_md5s_by_name(files[:2], cache)
    try:
        file_md5s_by_name(files, cache)
        duplicates_refused = False
    except ValueError:
        duplicates_refused = True
    files[0].write_bytes(b"changed in place")
    rehashed = file_md5s_by_name(files[:2], cache)
    check(list(md5s) == ["s1.h5ad", "s0.h5ad"] and duplicates_refused and rehashed["s1.h5ad"] == file_md5(files[0])
          and rehashed["s1.h5ad"] != md5s["s1.h5ad"] and rehashed["s0.h5ad"] == md5s["s0.h5ad"]
          and format_file_md5s(md5s) == f"s1.h5ad={md5s['s1.h5ad']} s0.h5ad={md5s['s0.h5ad']}",
          "md5s by file name in the given order (names must be unique); a file rewritten in place is hashed again")

    # The runbook: every command is one line with single spaces (the terminal paste collapses runs of spaces) from the
    # fetch of the shared checkout, valid bash, with the Python of its -c code valid for Python 3.10
    blocks = farm_commands()
    commands = [line for block in blocks for line in block]
    for command in commands:
        subprocess.run(["bash", "-n", "-c", command], check=True)
    python_codes = [command.split('/bin/python" -c "', 1)[1].split('" "$', 1)[0].replace('\\"', '"')
                    for command in commands if '/bin/python" -c "' in command]
    for code in python_codes:
        ast.parse(code, feature_version=(3, 10))
    check(len(commands) == 15 and all(len(block) == 1 for block in blocks)
          and all(command.startswith(FARM_PREFIX) and "  " not in command and "\t" not in command
                  for command in commands) and len(python_codes) == 1,
          "FARM_corpus_eval.md: 15 commands, each one line with single spaces from the fetch of the shared checkout, "
          "valid bash (Python 3.10 in its -c code)")
    # Its bjobs guards: any job bjobs lists as unfinished (in any state) or a bjobs error means wait, as in the submit
    # scripts; only no job (or finished ones) lets the line go on
    guards = [command for command in commands if "if { bjobs" in command]
    folder = Path(tempfile.mkdtemp(prefix="test_corpus_eval_guards_"))
    bin_folder = stub_bin(folder)
    cases = {**dict.fromkeys(UNFINISHED_STATES + [None], "WAIT"),
             **dict.fromkeys(["DONE", "EXIT", "Job <tokenize_corpus_eval_data> is not found", "No unfinished job found",
                              ""], "GO")}
    outcomes = {(index, output, pipefail): run_guard(command[command.index("if { bjobs") + 3:
                                                             command.index("; then echo")],
                                                     bin_folder, folder, output, pipefail) == expected
                for index, command in enumerate(guards) for output, expected in cases.items()
                for pipefail in (False, True)}
    check(len(guards) == 5 and all(command.count("{ bjobs -o stat -noheader -J ") == command.count(FAIL_CLOSED_GUARD)
                                   == command.count("bjobs -") for command in guards)
          and not any("2>/dev/null" in command or "PEND|RUN" in command for command in commands)
          and all(outcomes.values()),
          f"the 5 bjobs guards of the runbook wait for any unfinished state ({', '.join(UNFINISHED_STATES)}) and when "
          f"bjobs fails, and go on without a job (not found, none unfinished, DONE, EXIT), with and without pipefail")
    removal = next(command for command in commands if "rm -rf $D" in command)
    dataset = folder / "lung.dataset"
    removal = removal.split(f"{FARM_PREFIX} && ", 1)[1].replace(removal.split("D=", 1)[1].split(" ", 1)[0],
                                                                 str(dataset))
    results = []
    for output, check_file in [("RUN", True), ("Job <tokenize_corpus_eval_data> is not found", True),
                               ("Job <tokenize_corpus_eval_data> is not found", False)]:
        dataset.mkdir(exist_ok=True)
        (dataset / CORPUS_EVAL_CHECK_FILE_NAME).unlink(missing_ok=True)
        if check_file:
            (dataset / CORPUS_EVAL_CHECK_FILE_NAME).write_text("{}")
        (folder / "bjobs_output.txt").write_text(output + "\n")
        result = subprocess.run(["bash", "-c", removal], capture_output=True, text=True,
                                env={**os.environ, "PATH": f"{bin_folder}:{os.environ['PATH']}",
                                     "BJOBS_OUTPUT": str(folder / "bjobs_output.txt")})
        results.append((result.stdout.strip(), dataset.exists()))
    check(results[0] == ("a tokenize_corpus_eval_data job is unfinished (or bjobs failed): wait", True)
          and results[1] == (f"{dataset} passed its check (corpus_eval_check.json): not removed", True)
          and results[2] == (f"removed {dataset}", False),
          "the removal line of section 1 waits for an unfinished job, keeps a checked dataset and removes an unchecked "
          "one")

    # The tokenizer config of the held-out data: a corpus config with another name (and no special token columns)
    config, reference = yaml.safe_load(open(REPO_ROOT / LUNG_CONFIG)), yaml.safe_load(open(REPO_ROOT / REFERENCE_CONFIG))
    names = [line.strip() for line in open(REPO_ROOT / "analysis/data_preparation/hst_corpus_110m/"
                                           "hst_corpus_110m_dataset_names.txt") if line.strip()]
    corpus_configs = [yaml.safe_load(open(REPO_ROOT / f"config/cell-graph-tokenizer/cell-graph-tokenizer_{name}.yaml"))
                      for name in names]
    check(len(corpus_configs) == 158 and all(
        corpus[section] == reference[section] for corpus in corpus_configs for section in ["tokenization", "paths",
                                                                                            "wandb"])
        and all(corpus["experiment"]["model_input_size"] == 8704 for corpus in corpus_configs),
          "all 158 corpus tokenizer configs have the reference config's tokenization, paths and wandb sections")
    tokenization = dict(config["tokenization"])
    check(tokenization.pop("include_special_tokens") is False and tokenization == reference["tokenization"]
          and config["paths"] == reference["paths"] and config["wandb"] == reference["wandb"]
          and {key: value for key, value in config["experiment"].items()
               if key not in ("experiment_name", "experiment_description")}
          == {key: value for key, value in reference["experiment"].items()
              if key not in ("experiment_name", "experiment_description")}
          and config["experiment"]["experiment_name"] == EVAL_NAME,
          "lung tokenizer config = corpus config except name, description and include_special_tokens: false")
    corpus_data = yaml.safe_load(open(corpus_config))["data"]
    check((tokenization["n_neighs"], config["experiment"]["model_input_size"], tokenization["count_count_norm_method"],
           tokenization["stable_rank_ties"], tokenization["rank_tie_break_norm_factor"],
           tokenization["eliminate_stored_zeros"], tokenization["pad_empty_neighbors"], tokenization["storage_format"],
           "zero_expr_from_raw_counts" in tokenization)
          == (corpus_data["n_neighs"], corpus_data["model_input_size"], corpus_data["count_count_norm_method"],
              corpus_data["stable_rank_ties"], corpus_data["rank_tie_break_norm_factor"],
              corpus_data["eliminate_stored_zeros"], corpus_data["pad_empty_neighbors"], "compact", False)
          and corpus_data["zero_expr_from_raw_counts"] is False
          and all(tokenization[key] is None for key in ["rank_cell_norm_method", "rank_gene_norm_method",
                                                        "rank_count_norm_method", "count_cell_norm_method",
                                                        "count_gene_norm_method"]),
          "its settings are the corpus model config's (16 x 512, shifted_log, ties by tie_break_mean, stored zeros "
          "removed, empty neighbours padded, compact; zero_expr_from_raw_counts at the default false)")

    # Env files
    corpus = source_env(HERE / "datasets" / "corpus_sub0p1pct.env",
                        ["EXPERIMENT_TAG", "ARTIFACT_FOLDER_PATH", "DATA_DIRECTORY_PATH", "CODE_PATH", "ENV_PATH",
                         "CORPUS_NAME", "NORM_FACTOR_FILE_PATH", "TOKEN_DICTIONARY_FILE_PATH", "PLAN_FILE_PATH"])
    names = ["EXPERIMENT_TAG", "ARTIFACT_FOLDER_PATH", "DATA_DIRECTORY_PATH", "CODE_PATH", "ENV_PATH", "PLAN_FILE_PATH",
             "NORM_FACTOR_FILE_PATH", "EVAL_NAME", "LABEL_KEYS", "UNASSIGNED_LABEL", "METATOKEN_MODES",
             "EVAL_CORPUS_DATASET_PATH", "CORPUS_DATASET_PATH", "EVAL_ARTIFACT_FOLDER_PATH", "EVAL_TOKENIZER_CONFIG_FILE",
             "CORPUS_TOKENIZER_CONFIG_FILE", "QUEUE", "LSF_GROUP", "MAX_CONCURRENT", "EVAL_CORES", "EVAL_MEMORY",
             "EVAL_GPU_MEMORY", "GPU_MODEL", "RUN_LIMIT", "RESERVATION", "EVAL_FP32"]
    evaluation = source_env(HERE / "datasets" / EVAL_ENV, names)
    lung = source_env(HERE / "datasets" / "lung.env", ["DATASET_NAME", "LABEL_KEYS", "UNASSIGNED_LABEL",
                                                       "EXPERIMENT_TAG", "ARTIFACT_FOLDER_PATH"])
    mini = source_env(HERE / "datasets" / "minicorpus_sub0p1pct.env",
                      ["PLAN_FILE_PATH", "NORM_FACTOR_FILE_PATH", "GCRD_CONSTANTS", "CODE_PATH", "ENV_PATH",
                       "CORPUS_DATASET_PATH", "EXPERIMENT_TAG", "ARTIFACT_FOLDER_PATH", "DATA_DIRECTORY_PATH",
                       "TOKEN_DICTIONARY_FILE_PATH"])
    check(all(evaluation[key] == corpus[key] for key in ["EXPERIMENT_TAG", "ARTIFACT_FOLDER_PATH", "DATA_DIRECTORY_PATH",
                                                         "CODE_PATH", "ENV_PATH", "PLAN_FILE_PATH",
                                                         "NORM_FACTOR_FILE_PATH"])
          and evaluation["CODE_PATH"] == "/nfs/team361/sb75/terra_corpus_ablation",
          "the evaluation env file has the campaign's values (it sources corpus_sub0p1pct.env)")
    check((evaluation["EVAL_NAME"], evaluation["LABEL_KEYS"], evaluation["UNASSIGNED_LABEL"])
          == (lung["DATASET_NAME"], lung["LABEL_KEYS"], lung["UNASSIGNED_LABEL"]) == (EVAL_NAME, "region_type",
                                                                                         "Unassigned")
          and evaluation["METATOKEN_MODES"] == "drop",
          "the lung data, label key, unassigned label and drop mode")
    check(Path(evaluation["EVAL_CORPUS_DATASET_PATH"]) == corpus_layout_dataset_path(corpus["DATA_DIRECTORY_PATH"],
                                                                                     EVAL_NAME)
          == tokenizer_config_dataset_path(config)
          and Path(evaluation["CORPUS_DATASET_PATH"]) == Path(mini["CORPUS_DATASET_PATH"])
          == corpus_layout_dataset_path(corpus["DATA_DIRECTORY_PATH"], "hst_corpus_110m")
          and Path(evaluation["CORPUS_DATASET_PATH"]).name == f"{corpus['CORPUS_NAME']}.dataset",
          "the corpus-layout evaluation data are where create_tokenized_dataset.py writes them; the corpus as named")
    check(evaluation["EVAL_ARTIFACT_FOLDER_PATH"] == f"{corpus['ARTIFACT_FOLDER_PATH']}/eval_{EVAL_NAME}"
          and (evaluation["QUEUE"], evaluation["LSF_GROUP"], evaluation["MAX_CONCURRENT"], evaluation["EVAL_FP32"])
          == ("inference", "s10396", "8", "0") and evaluation["EVAL_MEMORY"] == "128G"
          and int(evaluation["EVAL_CORES"]) == 12 and int(evaluation["EVAL_GPU_MEMORY"]) <= 48000
          and (REPO_ROOT / evaluation["EVAL_TOKENIZER_CONFIG_FILE"]).resolve() == (REPO_ROOT / LUNG_CONFIG).resolve()
          and (REPO_ROOT / evaluation["CORPUS_TOKENIZER_CONFIG_FILE"]).resolve()
          == (REPO_ROOT / REFERENCE_CONFIG).resolve(),
          "evaluation outputs, job settings (inference, s10396, 8 at a time, 12 cores, 128G) and the configs")
    mini_eval = source_env(HERE / "datasets" / MINI_EVAL_ENV,
                           ["PLAN_FILE_PATH", "NORM_FACTOR_FILE_PATH", "GCRD_CONSTANTS", "CODE_PATH", "ENV_PATH",
                            "DATASET_NAME", "EVAL_GENE_SET", "EXPERIMENT_TAG", "ARTIFACT_FOLDER_PATH",
                            "DATA_DIRECTORY_PATH", "TOKEN_DICTIONARY_FILE_PATH", "SILVER_FILE_PATHS"])
    check(all(mini_eval[key] == mini[key] for key in ["PLAN_FILE_PATH", "NORM_FACTOR_FILE_PATH", "GCRD_CONSTANTS",
                                                      "CODE_PATH", "ENV_PATH", "DATA_DIRECTORY_PATH",
                                                      "TOKEN_DICTIONARY_FILE_PATH"])
          and tuple(map(float, mini_eval["GCRD_CONSTANTS"].split())) == CORPUS_GCRD_CONSTANTS
          and mini_eval["PLAN_FILE_PATH"] == f"{corpus['ARTIFACT_FOLDER_PATH']}/minicorpus/minicorpus_plan.yaml"
          and mini_eval["NORM_FACTOR_FILE_PATH"].endswith("/tokenizer/hst_corpus_110m_train_sub0p1pct_knn10_norm_factors.csv")
          and mini_eval["CODE_PATH"] == corpus["CODE_PATH"] and mini_eval["DATASET_NAME"] == EVAL_NAME
          and mini_eval["EVAL_GENE_SET"] == "all_genes",
          "the mini-corpus tokenization env file: the mini-corpus plan, factor copy, gcrd constants and code, the lung "
          "dataset name")
    tags = [mini_eval["EXPERIMENT_TAG"], lung["EXPERIMENT_TAG"], mini["EXPERIMENT_TAG"], corpus["EXPERIMENT_TAG"]]
    folders = [mini_eval["ARTIFACT_FOLDER_PATH"], lung["ARTIFACT_FOLDER_PATH"], mini["ARTIFACT_FOLDER_PATH"],
               corpus["ARTIFACT_FOLDER_PATH"]]
    check(len(set(tags)) == 4 and len(set(folders)) == 4
          and mini_eval["ARTIFACT_FOLDER_PATH"].startswith(evaluation["EVAL_ARTIFACT_FOLDER_PATH"] + "/")
          and not mini_eval["EXPERIMENT_TAG"].startswith(f"{lung['EXPERIMENT_TAG']}_"),
          f"its job tag and artifact folder are its own ({mini_eval['EXPERIMENT_TAG']}; lung, mini-corpus, campaign: "
          f"{tags[1:]})")

    # The Cervilla data (only in an export with the metatoken files; the corpus_eval export of FARM_corpus_eval.md
    # lacks them)
    missing = cervilla_files_missing()
    if missing:
        print(f"SKIP the {N_CERVILLA_UNIT_CHECKS} Cervilla unit checks: {missing} not in this export (the metatoken "
              f"export has them)", flush=True)
    else:
        test_cervilla_units(corpus_configs, reference, corpus, evaluation, names)

    # The jobs and submit scripts source the env files under `set -euo pipefail`, also before their data folders exist
    # (here: the farm paths, absent)
    sourced = [subprocess.run(["bash", "-c", 'set -euo pipefail; source "$1"; echo "sourced: [${LABEL_FILE_PATHS:-}'
                               '${SILVER_FILE_PATHS:-}]"', "bash", str(HERE / "datasets" / name)],
                              capture_output=True, text=True)
               for name in [EVAL_ENV, MINI_EVAL_ENV, "minicorpus_sub0p1pct.env", CERVILLA_ENV]]
    check(all(result.returncode == 0 and "sourced: [" in result.stdout for result in sourced),
          "the evaluation env files (and the mini-corpus env file they build on) can be sourced under set -euo "
          "pipefail before the silver folders exist")

    # The evaluation-data rule
    tokenizations, variants = load_plan(HERE / "ablation_plan.yaml")
    rows = [{"index": i, "variant": run["variant"], "source": data_source(run["tokenization"])}
            for i, run in enumerate(get_runs(variants), start=1)]
    data_directory = "/D"
    corpus_eval_path = corpus_layout_dataset_path(data_directory, EVAL_NAME)
    paths = {row["index"]: eval_dataset_path(row, tokenizations, variants, data_directory, EVAL_NAME, corpus_eval_path)
             for row in rows}
    corpus_rows = [row for row in rows if row["source"] == "corpus"]
    mini_rows = [row for row in rows if row["source"] == "minicorpus"]
    check(len(corpus_rows) == 67 and all(paths[row["index"]] == corpus_eval_path for row in corpus_rows),
          "corpus rows -> the one corpus-layout dataset")
    plan_file_path = Path(tempfile.mkdtemp(prefix="test_corpus_eval_plan_")) / "minicorpus_plan.yaml"
    plan_file_path.write_text(yaml.safe_dump(minicorpus_plan(yaml.safe_load(open(HERE / "ablation_plan.yaml")))))
    listing = subprocess.run([sys.executable, "tokenize_dataset.py", "--list", "--plan_file_path", str(plan_file_path),
                              "--data_directory_path", data_directory, "--dataset_name", EVAL_NAME],
                             capture_output=True, text=True, check=True, cwd=HERE).stdout
    listed = {Path(line.split("\t")[3]) for line in listing.splitlines() if line.strip()}
    mini_paths = {paths[row["index"]] for row in mini_rows}
    check(len(mini_rows) == 72 and len(listed) == 22 and mini_paths == listed,
          "mini-corpus rows -> the 22 datasets submit_tokenization.sh writes with the mini-corpus plan and the lung name")
    lung_campaign = {get_tokenized_dataset_path(tokenization, data_directory, EVAL_NAME)
                     for tokenization in tokenizations.values()}
    check(not (lung_campaign & (mini_paths | {corpus_eval_path})) and all("tiesbytie_break_mean" in path.name
                                                                          for path in mini_paths)
          and all("tiesbymean" in path.name for path in lung_campaign),
          "no evaluation dataset is one of the lung ablation campaign's 27 datasets (ties by mean, knn_10)")
    mini_row = mini_rows[0]
    check(paths[mini_row["index"]] == get_tokenized_dataset_path(
        minicorpus_tokenizations(tokenizations)[variants[mini_row["variant"]]["tokenization"]], data_directory,
        EVAL_NAME), "a mini-corpus row: the row's variant's tokenization, ties by tie_break_mean")
    wrong = dict(corpus_rows[0], source="minicorpus")
    try:
        eval_dataset_path(wrong, tokenizations, variants, data_directory, EVAL_NAME, corpus_eval_path)
        refused = False
    except ValueError:
        refused = True
    check(refused, "a row whose source disagrees with the plan is refused")


def test_cervilla_units(corpus_configs: list, reference: dict, corpus: dict, evaluation: dict, names: list):
    """The unit checks of the Cervilla data (section 7): the tokenizer config, the config and record checks with
    --include_special_tokens, the env file."""
    # The tokenizer config of the Cervilla data: a corpus config with another name and include_special_tokens: true
    # written explicitly (the corpus configs leave it at the tokenizer default, true)
    cervilla_config = yaml.safe_load(open(REPO_ROOT / CERVILLA_CONFIG))
    cervilla_tokenization = dict(cervilla_config["tokenization"])
    check(cervilla_tokenization.pop("include_special_tokens") is True
          and all("include_special_tokens" not in corpus["tokenization"] for corpus in corpus_configs)
          and all(cervilla_tokenization == corpus["tokenization"] for corpus in corpus_configs)
          and "special_tokens" not in cervilla_tokenization
          and cervilla_config["paths"] == reference["paths"] and cervilla_config["wandb"] == reference["wandb"]
          and {key: value for key, value in cervilla_config["experiment"].items()
               if key not in ("experiment_name", "experiment_description")}
          == {key: value for key, value in reference["experiment"].items()
              if key not in ("experiment_name", "experiment_description")}
          and cervilla_config["experiment"]["experiment_name"] == CERVILLA_NAME,
          "Cervilla tokenizer config = each of the 158 corpus configs except name, description and "
          "include_special_tokens: true (no special_tokens key: all five tokens are read)")
    import check_corpus_eval_dataset as checker

    def config_check(config_name, include_special_tokens):
        config_values = yaml.safe_load(open(REPO_ROOT / config_name))
        silver = Path(config_values["paths"]["data_directory_path"]) / "silver" / config_values["experiment"]["experiment_name"]
        return checker.config_problems(REPO_ROOT / config_name, REPO_ROOT / REFERENCE_CONFIG,
                                       tokenizer_config_dataset_path(config_values),
                                       Path(config_values["paths"]["norm_factor_file_path"]),
                                       Path(config_values["paths"]["token_dictionary_file_path"]),
                                       sorted(str(path) for path in silver.glob("**/*.h5ad")), include_special_tokens)

    cervilla_true, cervilla_false = config_check(CERVILLA_CONFIG, True), config_check(CERVILLA_CONFIG, False)
    lung_false, lung_true = config_check(LUNG_CONFIG, False), config_check(LUNG_CONFIG, True)
    check(cervilla_true == [] and lung_false == [] and len(cervilla_false) == len(lung_true) == 1
          and "include_special_tokens is True, must be False" in cervilla_false[0]
          and "include_special_tokens is False, must be True" in lung_true[0],
          "the config check takes include_special_tokens from --include_special_tokens (Cervilla true, lung false)")
    folder = Path(tempfile.mkdtemp(prefix="test_corpus_eval_records_"))
    (folder / "factors.csv").write_text("gene_id,tie_break_mean\nENSG00000000000,1.0\n")
    (folder / "token_dictionary.pkl").write_bytes(pickle.dumps(token_dictionary()))
    sha256 = {name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
              for name in ["factors.csv", "token_dictionary.pkl"]}
    corpus_record = {"tokenizer": "CellGraphTokenizer", "terra_version": "0.0.0", "n_neighs": 16,
                     "model_input_size": 8704, "include_special_tokens": True, "special_tokens": None,
                     "storage_format": "compact", "norm_factor_file_path": "/corpus/factors.csv",
                     "norm_factor_sha256": sha256["factors.csv"], "token_dictionary_sha256": sha256["token_dictionary.pkl"]}
    cervilla_record = {**corpus_record, "terra_version": "1.0.0", "norm_factor_file_path": str(folder / "factors.csv")}
    lung_record = {**cervilla_record, "include_special_tokens": False}

    def record_check(record, include_special_tokens):
        return checker.record_problems(record, corpus_record, folder / "factors.csv", folder / "token_dictionary.pkl",
                                       include_special_tokens)

    check(record_check(cervilla_record, True) == [] and record_check(lung_record, False) == []
          and record_check(cervilla_record, False) == ["include_special_tokens is True, must be False"]
          and record_check(lung_record, True) == ["include_special_tokens is False, must be True"]
          and record_check({**cervilla_record, "special_tokens": ["batch"]}, True) != []
          and checker.expected_record() == checker.EXPECTED_RECORD == {"include_special_tokens": False},
          "the record check (a) takes include_special_tokens from --include_special_tokens; the lung default is "
          "unchanged and every other key (e.g. special_tokens) must still be the corpus record's")

    # The Cervilla env file: the campaign's values, the Cervilla data with their labels, drop mode, the special token
    # columns, the corpus-layout dataset where create_tokenized_dataset.py writes it, the preparation inputs
    cervilla = source_env(HERE / "datasets" / CERVILLA_ENV,
                          names + ["EVAL_INCLUDE_SPECIAL_TOKENS", "EVAL_PREP_DONE_FILE_PATH", "BRONZE_DIRECTORY_PATH",
                                   "CERVILLA_SECTIONS_TABLE", "BATCH_TOKEN_DATASET_ID", "GENE_MAPPING_DICT_FILE_PATH",
                                   "TOKEN_DICTIONARY_FILE_PATH", "N_SPECIAL_VALUES"])
    lung_inputs = source_env(HERE / "datasets" / "lung.env", ["GENE_MAPPING_DICT_FILE_PATH"])
    check(all(cervilla[key] == corpus[key] for key in ["EXPERIMENT_TAG", "ARTIFACT_FOLDER_PATH", "DATA_DIRECTORY_PATH",
                                                       "CODE_PATH", "ENV_PATH", "PLAN_FILE_PATH",
                                                       "NORM_FACTOR_FILE_PATH", "TOKEN_DICTIONARY_FILE_PATH"])
          and (cervilla["EVAL_NAME"], cervilla["LABEL_KEYS"], cervilla["UNASSIGNED_LABEL"], cervilla["METATOKEN_MODES"],
               cervilla["EVAL_INCLUDE_SPECIAL_TOKENS"])
          == (CERVILLA_NAME, "cell_class niche_class", "Unassigned", "drop", "true")
          and Path(cervilla["EVAL_CORPUS_DATASET_PATH"]) == corpus_layout_dataset_path(corpus["DATA_DIRECTORY_PATH"],
                                                                                      CERVILLA_NAME)
          == tokenizer_config_dataset_path(cervilla_config)
          and cervilla["CORPUS_DATASET_PATH"] == evaluation["CORPUS_DATASET_PATH"]
          and (REPO_ROOT / cervilla["EVAL_TOKENIZER_CONFIG_FILE"]).resolve() == (REPO_ROOT / CERVILLA_CONFIG).resolve()
          and cervilla["CORPUS_TOKENIZER_CONFIG_FILE"] == evaluation["CORPUS_TOKENIZER_CONFIG_FILE"]
          and (HERE / cervilla["CERVILLA_SECTIONS_TABLE"]).resolve()
          == (REPO_ROOT / "analysis" / "inference" / "metatoken_testbeds" / "cervilla_sections.tsv").resolve()
          and (HERE / cervilla["CERVILLA_SECTIONS_TABLE"]).is_file()
          and cervilla["BATCH_TOKEN_DATASET_ID"] == "1022" and cervilla["N_SPECIAL_VALUES"] == "1448"
          and cervilla["GENE_MAPPING_DICT_FILE_PATH"] == lung_inputs["GENE_MAPPING_DICT_FILE_PATH"]
          and cervilla["BRONZE_DIRECTORY_PATH"] == "/nfs/team361/sb75/DATASETS/bronze/cervilla_platforms"
          and cervilla["EVAL_PREP_DONE_FILE_PATH"] == f"{corpus['DATA_DIRECTORY_PATH']}/silver/{CERVILLA_NAME}.done"
          and cervilla["EVAL_ARTIFACT_FOLDER_PATH"] == f"{corpus['ARTIFACT_FOLDER_PATH']}/eval_{CERVILLA_NAME}",
          "the Cervilla env file: campaign values, the Cervilla data and labels, drop mode, special token columns, "
          "its corpus-layout dataset, the sections table and the preparation inputs")


# ---- 2. end to end

def run_tokenization(export: Path, config_name: str, work: Path, env: dict) -> Path:
    """create_tokenized_dataset.py with a config of the export (as tokenize_corpus_eval_data.lsf runs it)."""
    work.mkdir(parents=True, exist_ok=True)
    result = subprocess.run([sys.executable, str(export / "analysis/tokenization/create_tokenized_dataset.py"),
                             "--config_file", str(export / config_name)], capture_output=True, text=True, cwd=work,
                            env=env)
    if result.returncode != 0:
        raise RuntimeError(result.stdout[-3000:] + result.stderr[-3000:])
    return tokenizer_config_dataset_path(yaml.safe_load(open(export / config_name)))


def test_end_to_end(root: Path, corpus_config: Path, terra_src: Path) -> dict:
    campaign = make_campaign(root, "e2e", corpus_config, with_data=True, terra_src=terra_src)
    export = make_export(root, campaign)
    pipeline = export / "analysis" / "ablation" / "ablation_pipeline"
    bin_folder = stub_bin(root)
    env = {**os.environ, "WANDB_MODE": "offline", "WANDB_SILENT": "true", "PYTHONWARNINGS": "ignore",
           "PATH": f"{bin_folder}:{os.environ['PATH']}", "LSB_DJOB_NUMPROC": "2"}

    # The corpus part with a corpus tokenizer config, as the corpus record
    part_path = run_tokenization(export, REFERENCE_CONFIG, root / "work_part", env)
    corpus_path = Path(campaign["CORPUS_DATASET_PATH"])
    shutil.copytree(part_path, corpus_path)
    check((corpus_path / "terra_tokenizer_params.json").exists(), "corpus part tokenized with a corpus config")

    # Trained corpus runs: base, 16 genes per cell, no metatoken (replicate 1)
    rows = [row_of(campaign, variant) for variant in ["base", "combined_16_seq_len", "no_metatk"]]
    for seed, row in enumerate(rows):
        package(row, campaign["token_dict"], seed)
    check(all(Path(row["run_folder_path"], "model_checkpoint.pt").is_symlink() for row in rows),
          f"three corpus runs packaged (rows {[int(row['index']) for row in rows]})")

    # The tokenization job: config check, create_tokenized_dataset.py, dataset check
    job_env = {**env, "EVAL_ENV_FILE_PATH": str(campaign["eval_env"])}
    result = subprocess.run(["bash", "tokenize_corpus_eval_data.lsf"], capture_output=True, text=True, cwd=pipeline,
                            env=job_env)
    out = result.stdout + result.stderr
    eval_path = Path(campaign["EVAL_CORPUS_DATASET_PATH"])
    check(result.returncode == 0 and out.count("PASS: ") == 2 and "PASS config:" in out
          and "PASS (a) tokenizer record" in out and "PASS (b) reconcile_tokenizer_params: the configs of 3 packaged" in out
          and "PASS (c) cells: 600 rows" in out and "PASS (e) input files" in out
          and "Saved the md5 of the 3 label files" in out and "Recorded the input files" in out
          and (eval_path / "terra_tokenizer_params.json").exists(),
          f"tokenize_corpus_eval_data.lsf tokenizes and checks the held-out data ({out.strip().splitlines()[-1]})")
    check("85 genes in the 3 label files; 80 in the token dictionary (tokenized), 5 not" in out
          and "5 of the tokenized genes were never detected in the training split of the corpus" in out
          and "a lower bound for the 0.1 % campaign" in out,
          "gene coverage report: 5 genes outside the vocabulary, 5 untrained (a lower bound)")
    record = json.loads((eval_path / "terra_tokenizer_params.json").read_text())
    columns = json.loads((eval_path / "dataset_info.json").read_text())["features"]
    check(record["include_special_tokens"] is False and record["storage_format"] == "compact"
          and (record["n_neighs"], record["model_input_size"]) == (16, 8704) and "segment_lengths" in columns
          and not any(column.endswith("_value") for column in columns),
          "the evaluation data: compact 16 x 512 rows without special token columns")
    label_files = campaign["LABEL_FILE_PATHS"].split()
    provenance_file = eval_path / CORPUS_EVAL_PROVENANCE_FILE_NAME
    provenance = json.loads(provenance_file.read_text()) if provenance_file.exists() else {}
    check(provenance.get("silver_file_md5s") == file_md5s_by_name(label_files)
          and list(provenance["silver_file_md5s"]) == [Path(path).name for path in label_files]
          and provenance.get("code_version") == "terra 3a620d7ae1f70525aafa596aab367f7648d053c0"
          and provenance.get("tokenizer_config_md5") == file_md5(export / LUNG_CONFIG)
          and provenance.get("norm_factor_md5") == file_md5(campaign["factors"])
          and provenance.get("token_dictionary_md5") == file_md5(campaign["token_dictionary_path"])
          and not list((Path(campaign["EVAL_ARTIFACT_FOLDER_PATH"]) / "tokenization").glob("label_file_md5s_*")),
          f"{CORPUS_EVAL_PROVENANCE_FILE_NAME} records the silver files (md5 by name), the config, factors, token "
          f"dictionary and code version")
    check_file = eval_path / CORPUS_EVAL_CHECK_FILE_NAME
    check_record = json.loads(check_file.read_text()) if check_file.exists() else {}
    check(check_record.get("record_md5") == file_md5(eval_path / "terra_tokenizer_params.json")
          and check_record.get("provenance_md5") == file_md5(provenance_file)
          and check_record.get("silver_file_md5s") == provenance["silver_file_md5s"]
          and check_record.get("label_files") == label_files_identity(label_files)
          and check_record.get("n_rows") == 600 and len(check_record.get("runs_checked", [])) == 3
          and eval_dataset_problem(eval_path, "corpus") is None
          and eval_dataset_problem(eval_path, "corpus", label_files) is None,
          f"the passed check is recorded in {CORPUS_EVAL_CHECK_FILE_NAME} (md5 of the record and input record, label "
          f"files, rows, runs)")

    # Refusals of the check
    check_args = [sys.executable, "check_corpus_eval_dataset.py", "--corpus_dataset_path", str(corpus_path),
                  "--token_dictionary_file_path", str(campaign["token_dictionary_path"]),
                  "--norm_factor_file_path", str(campaign["factors"]), "--artifact_folder_path",
                  str(campaign["artifact"])]
    tampered = root / "tampered.dataset"
    shutil.copytree(eval_path, tampered)
    (tampered / "terra_tokenizer_params.json").write_text(json.dumps({**record, "pad_empty_neighbors": False}))
    result = subprocess.run(check_args + ["--eval_dataset_path", str(tampered), "--label_file_paths", *label_files],
                            capture_output=True, text=True, cwd=pipeline, env=env)
    check(result.returncode == 1 and "FAIL (a) tokenizer record" in result.stdout
          and "pad_empty_neighbors" in result.stdout and "FAIL (b)" in result.stdout
          and not (tampered / CORPUS_EVAL_CHECK_FILE_NAME).exists(),
          "the check refuses a dataset tokenized with other settings (and removes the copied check file)")
    result = subprocess.run(check_args + ["--eval_dataset_path", str(eval_path), "--label_file_paths",
                                          *label_files[:-1]], capture_output=True, text=True, cwd=pipeline, env=env)
    check(result.returncode == 1 and "FAIL (c) cells" in result.stdout and "are not cells of the label files"
          in result.stdout and not check_file.exists() and "not checked" in eval_dataset_problem(eval_path, "corpus")
          and eval_dataset_problem(eval_path, "minicorpus") is None,
          "the check refuses rows that are not cells of the label files; the data are then not ready for corpus rows")
    result = subprocess.run(["bash", "tokenize_corpus_eval_data.lsf"], capture_output=True, text=True, cwd=pipeline,
                            env=job_env)
    check(result.returncode == 0 and "Already tokenized" in result.stdout and result.stdout.count("PASS: ") == 2
          and "Recorded the input files" not in result.stdout
          and eval_dataset_problem(eval_path, "corpus", label_files) is None,
          "a rerun only checks the existing dataset, which is ready again")

    # The check file during a re-check (check_corpus_eval_dataset.main in this process, a step replaced): the earlier
    # one stays while the checks run, is replaced atomically on a pass and removed when the check stops with an error;
    # the size and modification time it records are taken before the md5s
    import check_corpus_eval_dataset as checker
    import corpus_ablation_utils

    checker_args = argparse.Namespace(
        eval_dataset_path=str(eval_path), corpus_dataset_path=str(corpus_path), label_file_paths=label_files,
        token_dictionary_file_path=str(campaign["token_dictionary_path"]), norm_factor_file_path=str(campaign["factors"]),
        artifact_folder_path=str(campaign["artifact"]), run_folder_path=None, tokenizer_config_file_path=None,
        reference_config_file_path=None, config_only=False, save_input_md5s=None, write_provenance=None,
        minicorpus_plan_file_path=None, minicorpus_norm_factor_file_path=None)
    original_input_problems, original_md5s_by_name = checker.input_problems, checker.file_md5s_by_name

    def recheck(input_problems=original_input_problems, md5s_by_name=original_md5s_by_name):
        checker.input_problems, checker.file_md5s_by_name = input_problems, md5s_by_name
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                checker.main(checker_args)
        except BaseException as error:  # the check's own exit or the error raised by a replaced step
            return error
        finally:
            checker.input_problems, checker.file_md5s_by_name = original_input_problems, original_md5s_by_name
        return None

    seen, inode = [], check_file.stat().st_ino
    error = recheck(input_problems=lambda *values: seen.append(check_file.exists()) or original_input_problems(*values))
    check(error is None and seen == [True] and check_file.exists() and check_file.stat().st_ino != inode
          and not list(eval_path.glob(f".{CORPUS_EVAL_CHECK_FILE_NAME}*")),
          "a re-check keeps the earlier check file while its checks run and replaces it atomically when they pass")

    def interrupted(*values):
        raise KeyboardInterrupt("bkill")

    error = recheck(input_problems=interrupted)
    check(isinstance(error, KeyboardInterrupt) and not check_file.exists()
          and "not checked" in eval_dataset_problem(eval_path, "corpus", label_files),
          "a re-check that stops with an error (here SIGINT, which bkill sends first) removes the check file")
    status = os.stat(label_files[0])

    def touched_before_hashing(file_paths, *values):
        os.utime(label_files[0], ns=(status.st_atime_ns, status.st_mtime_ns + 10 ** 10))
        return original_md5s_by_name(file_paths, *values)

    error = recheck(md5s_by_name=touched_before_hashing)
    recorded = json.loads(check_file.read_text())["label_files"] if check_file.exists() else {}
    corpus_ablation_utils.NOTED_DATASET_PATHS.clear()
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        problem = eval_dataset_problem(eval_path, "corpus", label_files)
    check(error is None and recorded.get(os.path.abspath(label_files[0])) == [status.st_size,
                                                                            status.st_mtime_ns // 10 ** 9]
          and recorded != label_files_identity(label_files) and problem is None
          and "but not in their contents (md5): the data are ready" in stderr.getvalue(),
          "the check file records the label files' size and modification time from before their md5s (a file written "
          "during the check is compared by md5): ready, with a note, as the contents are unchanged")
    os.utime(label_files[0], ns=(status.st_atime_ns, status.st_mtime_ns))
    check(eval_dataset_problem(eval_path, "corpus", label_files) is None
          and json.loads(check_file.read_text())["label_files"] == label_files_identity(label_files),
          "with the modification time restored the recorded size and time match again")
    result = subprocess.run(["bash", "tokenize_corpus_eval_data.lsf"], capture_output=True, text=True, cwd=pipeline,
                            env={**job_env, "CONFIG_ONLY": "1"})
    check(result.returncode == 0 and "CONFIG_ONLY=1" in result.stdout and result.stdout.count("PASS: ") == 1
          and "REPORT gene coverage" in result.stdout and "Already tokenized" not in result.stdout
          and "PASS (a)" not in result.stdout and check_file.exists(),
          "CONFIG_ONLY=1: only the config check and the reports (the check file is kept)")
    # An interrupted tokenization (no record of the input files) is refused by the job and not ready
    moved_provenance = root / CORPUS_EVAL_PROVENANCE_FILE_NAME
    shutil.move(provenance_file, moved_provenance)
    result = subprocess.run(["bash", "tokenize_corpus_eval_data.lsf"], capture_output=True, text=True, cwd=pipeline,
                            env=job_env)
    problem = eval_dataset_problem(eval_path, "corpus", label_files)
    shutil.move(moved_provenance, provenance_file)
    check(result.returncode != 0 and "exists without corpus_eval_provenance.json" in result.stderr
          and "Already tokenized" not in result.stdout and problem is not None
          and f"no {CORPUS_EVAL_PROVENANCE_FILE_NAME}" in problem and check_file.exists(),
          "a dataset without its record of the input files (interrupted tokenization) is refused and not ready")
    # The record of the input files is written only for a complete dataset whose silver files did not change
    md5_file = root / "saved_md5s.json"
    result = subprocess.run(check_args + ["--eval_dataset_path", str(eval_path), "--label_file_paths", *label_files,
                                          "--save_input_md5s", str(md5_file)], capture_output=True, text=True,
                            cwd=pipeline, env=env)
    saved = json.loads(md5_file.read_text()) if md5_file.exists() else {}
    check(result.returncode == 0 and saved == file_md5s_by_name(label_files),
          "--save_input_md5s writes the md5 of the label files")
    md5_file.write_text(json.dumps({**saved, Path(label_files[0]).name: "0" * 32}))
    partial = root / "partial.dataset"
    shutil.copytree(eval_path, partial, ignore=shutil.ignore_patterns(CORPUS_EVAL_PROVENANCE_FILE_NAME,
                                                                      CORPUS_EVAL_CHECK_FILE_NAME))
    write_args = ["--label_file_paths", *label_files, "--tokenizer_config_file_path", str(export / LUNG_CONFIG),
                  "--reference_config_file_path", str(export / REFERENCE_CONFIG), "--write_provenance", str(md5_file)]
    result = subprocess.run(check_args + ["--eval_dataset_path", str(partial), *write_args], capture_output=True,
                            text=True, cwd=pipeline, env=job_env | {"PYTHONPATH": str(campaign["code_path"] / "src")})
    check(result.returncode == 1 and "changed during the tokenization" in result.stdout
          and not (partial / CORPUS_EVAL_PROVENANCE_FILE_NAME).exists(),
          "--write_provenance refuses silver files that changed during the tokenization")
    (partial / "terra_tokenizer_params.json").unlink()
    md5_file.write_text(json.dumps(saved))
    result = subprocess.run(check_args + ["--eval_dataset_path", str(partial), *write_args], capture_output=True,
                            text=True, cwd=pipeline, env=job_env | {"PYTHONPATH": str(campaign["code_path"] / "src")})
    check(result.returncode == 1 and "the tokenization did not finish" in result.stdout
          and not (partial / CORPUS_EVAL_PROVENANCE_FILE_NAME).exists(),
          "--write_provenance refuses a dataset without TERRA's record")
    shutil.rmtree(partial)
    lung_config = export / LUNG_CONFIG
    original_config = lung_config.read_text()
    lung_config.write_text(original_config.replace("pad_empty_neighbors: true", "pad_empty_neighbors: false"))
    result = subprocess.run(check_args + ["--eval_dataset_path", str(eval_path), "--label_file_paths", *label_files,
                                          "--tokenizer_config_file_path", str(lung_config),
                                          "--reference_config_file_path", str(export / REFERENCE_CONFIG),
                                          "--config_only"], capture_output=True, text=True, cwd=pipeline, env=env)
    lung_config.write_text(original_config)
    check(result.returncode == 1 and "FAIL config" in result.stdout and "pad_empty_neighbors" in result.stdout,
          "the config check refuses another tokenizer setting")
    stray_file = campaign["data"] / "silver" / EVAL_NAME / "old" / "stray.h5ad"
    stray_file.parent.mkdir()
    shutil.copy(label_files[0], stray_file)
    result = subprocess.run(check_args + ["--eval_dataset_path", str(eval_path), "--label_file_paths", *label_files,
                                          "--tokenizer_config_file_path", str(lung_config),
                                          "--reference_config_file_path", str(export / REFERENCE_CONFIG),
                                          "--config_only"], capture_output=True, text=True, cwd=pipeline, env=env)
    shutil.rmtree(stray_file.parent)
    check(result.returncode == 1 and "FAIL config" in result.stdout and "the tokenizer would read" in result.stdout
          and (eval_path / CORPUS_EVAL_CHECK_FILE_NAME).exists(),
          "the config check refuses a silver folder with other h5ad files than the label files (--config_only keeps "
          "the check file)")

    # Dry run: the three trained corpus rows have their evaluation data
    submit_env = {**env, "DRY_RUN": "1"}
    result = subprocess.run(["bash", "submit_corpus_evaluation_array.sh", str(campaign["eval_env"])],
                            capture_output=True, text=True, cwd=pipeline, env=submit_env)
    expected = format_ranges(int(row["index"]) for row in rows)
    check(result.returncode == 0 and f"corpus0p1_eval_{EVAL_NAME}[{expected}]%8" in result.stdout.replace("\\", "")
          and "not trained: 136" in result.stderr and "to evaluate: 3" in result.stderr,
          f"the submit script selects the three trained rows [{expected}]")

    # The evaluation job (site scripts stubbed), as an array element
    site = root / "site"
    site.mkdir()
    (site / "check_and_load_cuda.sh").write_text("check_and_load_cuda() { echo 'stub: no CUDA module'; }\n")
    (site / "modules_init.sh").write_text("module() { :; }\n")
    eval_job_env = {**job_env, "ENV_PATH": str(Path(sys.executable).parent.parent), "ADVANCED_BASH_SCRIPT_PATH": str(site),
                    "MODULES_INIT_FILE_PATH": str(site / "modules_init.sh"), "EVAL_NUM_WORKERS": "0",
                    "PYTHONPATH": str(campaign["code_path"] / "src")}
    for row in rows:
        result = subprocess.run(["bash", "evaluate_corpus_ablation_array.lsf"], capture_output=True, text=True,
                                cwd=pipeline, env={**eval_job_env, "LSB_JOBINDEX": row["index"]})
        if result.returncode != 0:
            raise RuntimeError(result.stdout[-4000:] + result.stderr[-4000:])
    eval_folders = [Path(campaign["EVAL_ARTIFACT_FOLDER_PATH"]) / row["variant"] / row["run_id"] for row in rows]
    markers = [read_marker(folder / "evaluation_complete") for folder in eval_folders]
    check(all(marker["eval_data_path"] == str(eval_path) and marker["modes"] == "drop"
              and marker["eval_data_checks"] == "terra_tokenizer_record input_files"
              and marker["eval_data_provenance_md5"] == file_md5(provenance_file)
              and marker["label_file_md5s"] == format_file_md5s(file_md5s_by_name(label_files))
              and marker["batch_integration_metrics"] == "drop" and marker["eval_data_cells"] == "600"
              and marker["terra_code_version"] == "terra 3a620d7ae1f70525aafa596aab367f7648d053c0"
              for marker in markers),
          "the evaluation job evaluates the three runs on the held-out data (drop mode, record and input files "
          "checked, the md5 of the input record and of the label files recorded)")
    prefix = f"{EVAL_NAME}_neighborhood_emb"
    metrics = pd.read_csv(eval_folders[0] / f"{prefix}_niche_identification_metrics_res_sweep.csv")
    integration = pd.read_csv(eval_folders[0] / f"{prefix}_batch_integration_metrics.csv")
    check(len(metrics) == 9 and set(metrics["region_key"]) == {"region_type"}
          and metrics["n_label_categories"].iloc[0] == 3 and "iLISI_relative" in set(integration["metric"])
          and not list(eval_folders[0].glob("*keep_metatoken*")),
          "niche metrics on the resolution grid and batch-integration metrics over the 3 sections; no keep outputs")
    result = subprocess.run(["bash", "evaluate_corpus_ablation_array.lsf"], capture_output=True, text=True,
                            cwd=pipeline, env={**eval_job_env, "LSB_JOBINDEX": rows[0]["index"]})
    check(result.returncode == 0 and "Already evaluated" in result.stdout, "a rerun stops at once (up to date)")
    untrained = row_of(campaign, "08_mask")
    result = subprocess.run(["bash", "evaluate_corpus_ablation_array.lsf"], capture_output=True, text=True,
                            cwd=pipeline, env={**eval_job_env, "LSB_JOBINDEX": untrained["index"]})
    check(result.returncode != 0 and "has not finished training" in result.stderr,
          "the job refuses a row that has not finished training")
    moved_check_file = root / CORPUS_EVAL_CHECK_FILE_NAME
    shutil.move(check_file, moved_check_file)
    result = subprocess.run(["bash", "evaluate_corpus_ablation_array.lsf"], capture_output=True, text=True,
                            cwd=pipeline, env={**eval_job_env, "LSB_JOBINDEX": rows[1]["index"]})
    shutil.move(moved_check_file, check_file)
    check(result.returncode != 0 and "are not ready: not checked" in result.stderr
          and "Evaluation data:" not in result.stdout,
          "the job refuses a corpus row whose evaluation data have not passed their check")

    # keep mode is refused on the held-out data (no special token columns, no --allow_keep_metatoken)
    base_row = rows[0]
    keep_args = [sys.executable, "evaluate_ablation_run.py", "--model_folder_path", base_row["run_folder_path"],
                 "--output_folder_path", str(root / "keep_eval"), "--dataset_name", EVAL_NAME, "--label_file_paths",
                 *label_files, "--label_keys", "region_type", "--unassigned_label", "Unassigned", "--eval_gene_set",
                 "all_genes", "--eval_dataset_path", str(eval_path), "--metatoken_modes", "drop", "keep"]
    for extra in [[], ["--allow_keep_metatoken"]]:
        result = subprocess.run(keep_args + extra, capture_output=True, text=True, cwd=pipeline, env=eval_job_env)
        check(result.returncode != 0 and "Refusing to keep the metatoken" in result.stderr
              and not (root / "keep_eval" / "evaluation_complete").exists(),
              f"keep mode on the held-out data is refused {'even with' if extra else 'without'} "
              f"--allow_keep_metatoken (no batch_value column)")

    # Dry run after the evaluation; RECHECK submits evaluated rows again
    result = subprocess.run(["bash", "submit_corpus_evaluation_array.sh", str(campaign["eval_env"])],
                            capture_output=True, text=True, cwd=pipeline, env=submit_env)
    check(result.returncode == 0 and "Nothing to submit" in result.stdout and "evaluated: 3" in result.stderr,
          "evaluated rows are not submitted again")
    result = subprocess.run(["bash", "submit_corpus_evaluation_array.sh", str(campaign["eval_env"])],
                            capture_output=True, text=True, cwd=pipeline, env={**submit_env, "RECHECK": "1"})
    check(result.returncode == 0 and f"[{expected}]" in result.stdout.replace("\\", "") and "to re-check: 3" in result.stderr
          and "FORCE_EVAL=0" in result.stdout, "RECHECK=1 submits them for a check of their evaluation")

    # Summary of the partial campaign
    result = run_summary(campaign, pipeline, env)
    results = Path(campaign["EVAL_ARTIFACT_FOLDER_PATH"]) / "results"
    runs = pd.read_csv(results / "runs.csv") if (results / "runs.csv").exists() else pd.DataFrame()
    check(result.returncode == 0 and "evaluated: 3, not trained: 136" in result.stdout and len(runs) == 3 * 11
          and (results / "figures" / "ablation_sequence_length_drop.png").exists()
          and (results / "figures" / "ablation_metatoken_drop.png").exists(),
          f"the summary of the partial campaign: 3 runs x 11 rows, figures ({result.stdout.strip().splitlines()[-1]})")
    return {"campaign": campaign, "export": export, "rows": rows, "eval_path": eval_path, "env": eval_job_env,
            "record": record, "pipeline": pipeline, "job_env": job_env, "base_env": env, "label_files": label_files,
            "corpus_path": corpus_path}


def run_summary(campaign: dict, pipeline: Path, env: dict):
    """summarize_corpus_evaluation.py with the values of the campaign's evaluation env file (FARM_corpus_eval.md,
    section 5)."""
    values = source_env(campaign["eval_env"], ["ARTIFACT_FOLDER_PATH", "EVAL_ARTIFACT_FOLDER_PATH", "EVAL_NAME",
                                               "LABEL_KEYS", "PLAN_FILE_PATH", "DATA_DIRECTORY_PATH",
                                               "EVAL_CORPUS_DATASET_PATH", "METATOKEN_MODES", "LABEL_FILE_PATHS",
                                               "UNASSIGNED_LABEL"])
    return subprocess.run([sys.executable, "summarize_corpus_evaluation.py", "--artifact_folder_path",
                           values["ARTIFACT_FOLDER_PATH"], "--eval_artifact_folder_path",
                           values["EVAL_ARTIFACT_FOLDER_PATH"], "--eval_name", values["EVAL_NAME"], "--label_keys",
                           *values["LABEL_KEYS"].split(), "--label_file_paths", *values["LABEL_FILE_PATHS"].split(),
                           "--unassigned_label", values["UNASSIGNED_LABEL"], "--plan_file_path",
                           values["PLAN_FILE_PATH"], "--data_directory_path", values["DATA_DIRECTORY_PATH"],
                           "--eval_corpus_dataset_path", values["EVAL_CORPUS_DATASET_PATH"], "--metatoken_modes",
                           *values["METATOKEN_MODES"].split()], capture_output=True, text=True, cwd=pipeline, env=env)


# ---- 3. the guard of evaluate_ablation_run.py

def test_guard(root: Path, e2e: dict):
    import corpus_ablation_utils
    import evaluate_ablation_run as evaluation

    campaign, row = e2e["campaign"], e2e["rows"][0]
    model_folder = Path(row["run_folder_path"])
    model_config = yaml.safe_load(open(model_folder / "model_config.yaml"))
    eval_path = e2e["eval_path"]
    label_files = e2e["label_files"]
    label_md5s = file_md5s_by_name(label_files)
    check(evaluation.CORPUS_EVAL_PROVENANCE_FILE_NAME == corpus_ablation_utils.CORPUS_EVAL_PROVENANCE_FILE_NAME
          and evaluation.EVAL_DATA_PROVENANCE_FILE_NAMES == corpus_ablation_utils.EVAL_DATA_PROVENANCE_FILE_NAMES
          and evaluation.TOKENIZER_RECORD_FILE_NAME == corpus_ablation_utils.TOKENIZER_RECORD_FILE_NAME,
          "evaluate_ablation_run.py and corpus_ablation_utils.py name the same record files in the same order")

    def arguments(dataset_path, allow_keep=False):
        return argparse.Namespace(eval_dataset_path=str(dataset_path), model_folder_path=str(model_folder),
                                  allow_keep_metatoken=allow_keep, eval_gene_set="all_genes",
                                  metatoken_modes=["drop", "keep"], label_keys=["region_type"],
                                  label_file_paths=label_files, fp32_embeddings=False)

    def refused(dataset_path, modes, text, model=model_config, allow_keep=False):
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                evaluation.check_override_dataset(arguments(dataset_path, allow_keep), model, modes)
        except (ValueError, FileNotFoundError) as error:
            return text in str(error)
        return False

    with contextlib.redirect_stdout(io.StringIO()):
        checks = evaluation.check_override_dataset(arguments(eval_path), model_config, ["drop"])
    check(checks == ["terra_tokenizer_record", "input_files"],
          "the guard accepts the matching corpus-layout dataset made from the label files")

    def variant_dataset(name, record_changes=None, provenance=None, columns=None, inputs=None):
        dataset_path = root / "guard" / name
        dataset_path.mkdir(parents=True)
        if record_changes is not None:
            (dataset_path / "terra_tokenizer_params.json").write_text(json.dumps({**e2e["record"], **record_changes}))
        if provenance is not None:
            (dataset_path / "ablation_provenance.json").write_text(json.dumps(provenance))
        if inputs is not None:  # the record of the input files of the corpus-layout data
            (dataset_path / CORPUS_EVAL_PROVENANCE_FILE_NAME).write_text(json.dumps({"silver_file_md5s": inputs}))
        info = json.loads((eval_path / "dataset_info.json").read_text())
        info["features"].update({column: {"dtype": "int32", "_type": "Value"} for column in columns or []})
        (dataset_path / "dataset_info.json").write_text(json.dumps(info))
        return dataset_path

    for name, changes, text in [
            ("settings", {"count_count_norm_method": None}, "count_count_norm_method"),
            ("ties", {"rank_tie_break_norm_factor": "mean"}, "rank_tie_break_norm_factor"),
            ("factors", {"norm_factor_sha256": "0" * 64}, "norm_factor_file_path"),
            ("dictionary", {"token_dictionary_sha256": "0" * 64}, "another token dictionary"),
            ("layout", {"n_neighs": 10, "model_input_size": 704}, "layout")]:
        check(refused(variant_dataset(name, changes, inputs=label_md5s), ["drop"], text),
              f"the guard refuses a dataset with other {name} ({text})")
    check(refused(variant_dataset("unchecked"), ["drop"], "Refusing to evaluate"),
          "the guard refuses a dataset it cannot check (no record, no provenance)")
    check(refused(variant_dataset("corpus_part", {}), ["drop"], "records no input silver files"),
          "the guard refuses data with the corpus record but no record of their input files (e.g. a corpus part of "
          "dataset 1020, whose cell ids the lung files share)")
    stale = variant_dataset("stale", {}, inputs={**label_md5s, Path(label_files[0]).name: "0" * 32})
    check(refused(stale, ["drop"], "were tokenized from other silver files")
          and "(FARM_corpus_eval.md, section 1, for the corpus-layout data of the corpus campaign)"
          in evaluation.input_file_problem(stale, label_files),
          "the guard refuses data tokenized from other contents of a label file (to be made again: section 1)")
    fewer = variant_dataset("fewer", {}, inputs=dict(list(label_md5s.items())[:-1]))
    check(refused(fewer, ["drop"], f"only in the label files ['{Path(label_files[-1]).name}']"),
          "the guard refuses data tokenized from fewer silver files than the label files")
    check(refused(eval_path, ["drop", "keep"], "Refusing to keep the metatoken"),
          "keep mode is refused without special token columns")
    with_columns = variant_dataset("columns", {}, columns=["batch_value"], inputs=label_md5s)
    check(refused(with_columns, ["drop", "keep"], "--allow_keep_metatoken (not given)"),
          "keep mode is refused without --allow_keep_metatoken, also with the columns")
    with contextlib.redirect_stdout(io.StringIO()):
        checks = evaluation.check_override_dataset(arguments(with_columns, allow_keep=True), model_config,
                                                   ["drop", "keep"])
    check(checks == ["terra_tokenizer_record", "input_files"],
          "keep mode with the dataset's own columns and --allow_keep_metatoken")

    # (ii) ablation_provenance.json of the evaluation data and the run's training data (mini-corpus rows); its silver
    # files must be the label files (iii)
    provenance = {"code_version": "terra 3a620d7", "tokenization": {"model_input_size": 704},
                  "token_dictionary_md5": "a", "norm_factor_md5": "b", "gcrd_constants": list(CORPUS_GCRD_CONSTANTS),
                  "silver_file_md5s": {"x.h5ad": "c"}}
    train_dataset = variant_dataset("train_minicorpus", provenance=provenance)
    mini_config = copy.deepcopy(model_config)
    mini_config["data"]["tokenized_data_folder_path"] = str(train_dataset)
    same = variant_dataset("eval_minicorpus", provenance={**provenance, "silver_file_md5s": label_md5s})
    with contextlib.redirect_stdout(io.StringIO()):
        checks = evaluation.check_override_dataset(arguments(same), mini_config, ["drop"])
    check(checks == ["ablation_provenance", "input_files"],
          "provenance check (ii): same tokenization, made from the label files (other silver files than the training "
          "data's) accepted")
    other = variant_dataset("eval_gcrd", provenance={**provenance, "gcrd_constants": None,
                                                     "silver_file_md5s": label_md5s})
    check(refused(other, ["drop"], "gcrd_constants", model=mini_config), "provenance check (ii) refuses other gcrd constants")
    other_silver = variant_dataset("eval_other_silver",
                                   provenance={**provenance, "silver_file_md5s": {"lung.h5ad": "d"}})
    check(refused(other_silver, ["drop"],
                  "ablation_provenance.json: changed since none, only in the dataset ['lung.h5ad']", model=mini_config)
          and "(FARM_corpus_eval.md, section 7, for the mini-corpus tokenizations of the corpus campaign)"
          in evaluation.input_file_problem(other_silver, label_files),
          "a mini-corpus tokenization of other silver files than the label files is refused (to be made again: "
          "section 7)")

    # The marker inputs: with the option the given path, the md5 of the record of the input files and of the label
    # files (compared); without it as before
    checkpoint_args = argparse.Namespace(**{**vars(arguments(eval_path)), "metatoken_modes": ["drop"]})
    marker = evaluation.get_marker_inputs(checkpoint_args, {"region_type": "Unassigned"}, model_config)
    check(marker["eval_data_path"] == str(eval_path)
          and marker["eval_data_provenance_md5"] == file_md5(eval_path / CORPUS_EVAL_PROVENANCE_FILE_NAME)
          and marker["label_file_md5s"] == format_file_md5s(label_md5s),
          "with --eval_dataset_path: the given path, the md5 of its record of the input files and of the label files")
    marker_folder = root / "guard" / "marker"
    marker_folder.mkdir()
    marker_args = argparse.Namespace(**{**vars(checkpoint_args), "dataset_name": EVAL_NAME,
                                        "emb_key": "neighborhood_emb"})
    (marker_folder / "evaluation_complete").write_text(
        "".join(f"{key}: {value}\n" for key, value in marker.items() if key != "label_file_md5s"))
    reasons = evaluation.evaluation_differences(marker_args, marker_folder, marker)
    check(any(reason.startswith("label_file_md5s: recorded '<missing>'") for reason in reasons),
          "a marker without the label file md5s is stale for --eval_dataset_path data")
    (marker_folder / "evaluation_complete").write_text(
        "".join(f"{key}: {value}\n" for key, value in {**marker, "label_file_md5s": "x.h5ad=0"}.items()))
    reasons = evaluation.evaluation_differences(marker_args, marker_folder, marker)
    check(any(reason.startswith("label_file_md5s: recorded 'x.h5ad=0'") for reason in reasons),
          "other label file contents make the evaluation stale")
    without = argparse.Namespace(**{**vars(checkpoint_args), "eval_dataset_path": None})
    own_config = copy.deepcopy(model_config)
    own_config["data"]["tokenized_data_folder_path"] = str(eval_path)
    marker = evaluation.get_marker_inputs(without, {"region_type": "Unassigned"}, own_config)
    check(marker["eval_data_path"] == str(eval_path) and marker["eval_data_provenance_md5"] == "none"
          and set(marker) == set(evaluation.MARKER_INPUT_KEYS) | {"eval_code_files", "checkpoint"},
          "without it: the training data and 'none' without ablation_provenance.json, as before")
    (marker_folder / "evaluation_complete").write_text(
        "".join(f"{key}: {value}\n" for key, value in marker.items()))
    reasons = evaluation.evaluation_differences(argparse.Namespace(**{**vars(marker_args), "eval_dataset_path": None}),
                                                marker_folder, marker)
    check(not any("label_file_md5s" in reason for reason in reasons),
          "without it, the label file md5s are not compared (markers of the dataset campaigns keep their keys)")
    result = subprocess.run([sys.executable, "evaluate_ablation_run.py", "--model_folder_path", str(model_folder),
                             "--output_folder_path", str(root / "x"), "--dataset_name", "x", "--label_file_paths",
                             "a", "--label_keys", "k", "--unassigned_label", "u", "--eval_gene_set", "all_genes",
                             "--allow_keep_metatoken"], capture_output=True, text=True, cwd=HERE)
    check(result.returncode == 2 and "only applies with --eval_dataset_path" in result.stderr,
          "--allow_keep_metatoken without --eval_dataset_path is an error")


# ---- 6. a change of the held-out data after the evaluation

def test_data_change(root: Path, e2e: dict):
    import anndata as ad

    campaign, rows, eval_path = e2e["campaign"], e2e["rows"], e2e["eval_path"]
    pipeline, job_env, env, label_files = e2e["pipeline"], e2e["job_env"], e2e["base_env"], e2e["label_files"]
    eval_job_env = e2e["env"]
    check_file = eval_path / CORPUS_EVAL_CHECK_FILE_NAME
    base_row = rows[0]
    eval_folder = Path(campaign["EVAL_ARTIFACT_FOLDER_PATH"]) / base_row["variant"] / base_row["run_id"]
    old_marker = read_marker(eval_folder / "evaluation_complete")
    evaluation_args = [sys.executable, "evaluate_ablation_run.py", "--model_folder_path", base_row["run_folder_path"],
                       "--output_folder_path", str(eval_folder), "--dataset_name", EVAL_NAME, "--label_file_paths",
                       *label_files, "--label_keys", "region_type", "--unassigned_label", "Unassigned",
                       "--eval_gene_set", "all_genes", "--eval_dataset_path", str(eval_path), "--metatoken_modes",
                       "drop", "--num_workers", "0", "--check_only"]

    def job(row):
        return subprocess.run(["bash", "evaluate_corpus_ablation_array.lsf"], capture_output=True, text=True,
                              cwd=pipeline, env={**eval_job_env, "LSB_JOBINDEX": row["index"]})

    # A silver (label) file written again with the same contents (as prepare_lung_data.py writes it: a temporary file,
    # then a rename) and a later modification time: the data stay ready (by md5) and the evaluation up to date
    file_status = os.stat(label_files[0])
    temporary_file = Path(label_files[0]).with_name(".rewrite.tmp")
    shutil.copyfile(label_files[0], temporary_file)
    os.replace(temporary_file, label_files[0])
    os.utime(label_files[0], ns=(file_status.st_atime_ns, file_status.st_mtime_ns + 10 ** 10))
    result = job(base_row)
    check(result.returncode == 0 and "Already evaluated" in result.stdout
          and "but not in their contents (md5): the data are ready" in result.stderr
          and label_files_identity(label_files) != json.loads(check_file.read_text())["label_files"],
          "a label file written again with the same contents and a later time: the job finds the data ready (md5) "
          "and the evaluation up to date")

    # A silver (label) file rewritten in place with the same cells and other labels (e.g. prepare_lung_data.py rerun
    # for a label fix): the cell ids and TERRA's record of the tokenized data are unchanged
    adata = ad.read_h5ad(label_files[0])
    cell_ids = list(adata.obs["cell_id"])
    adata.obs["region_type"] = adata.obs["region_type"].astype(str).replace({"Fibrosis": "Airway"})
    adata.write_h5ad(label_files[0])
    check(list(ad.read_h5ad(label_files[0], backed="r").obs["cell_id"]) == cell_ids,
          "a label file rewritten in place with the same cell ids and other labels")
    problem = eval_dataset_problem(eval_path, "corpus", label_files)
    check(problem is not None and "written for other label files" in problem,
          "the corpus-layout data are no longer ready for the current label files")
    result = subprocess.run(["bash", "submit_corpus_evaluation_array.sh", str(campaign["eval_env"])],
                            capture_output=True, text=True, cwd=pipeline, env={**env, "DRY_RUN": "1", "RECHECK": "1"})
    check(result.returncode == 0 and "Nothing to submit" in result.stdout
          and "waiting for eval data: 3" in result.stderr and "written for other label files" in result.stderr,
          "RECHECK=1 does not submit the evaluated rows on the old data (they wait for their evaluation data)")
    result = subprocess.run(evaluation_args, capture_output=True, text=True, cwd=pipeline, env=eval_job_env)
    check(result.returncode not in (0, 3) and "were tokenized from other silver files" in result.stderr
          and "Evaluation up to date" not in result.stdout,
          "the guard of evaluate_ablation_run.py refuses the old data (--check_only fails instead of 'up to date')")
    result = job(base_row)
    check(result.returncode != 0 and "not ready" in result.stderr and "Already evaluated" not in result.stdout,
          "the evaluation job refuses the old data instead of reporting 'Already evaluated'")
    result = run_summary(campaign, pipeline, env)
    check(result.returncode == 0 and "evaluated: 0," in result.stdout and "evaluated on other data: 3" in result.stdout
          and f"the label files changed since the evaluation (md5 differs: {Path(label_files[0]).name})"
          in result.stdout,
          "the summary leaves the three runs out (evaluated on other label file contents)")
    result = subprocess.run(["bash", "tokenize_corpus_eval_data.lsf"], capture_output=True, text=True, cwd=pipeline,
                            env=job_env)
    check(result.returncode != 0 and "Already tokenized" in result.stdout and "FAIL (e) input files" in result.stdout
          and "tokenized from other silver files" in result.stdout and not check_file.exists(),
          "a rerun of the tokenization job fails the dataset check (other silver files) and removes the check file")

    # As FARM_corpus_eval.md: remove the dataset (it has no check file now), drop cells from another silver file, and
    # tokenize again
    shutil.rmtree(eval_path)
    adata = ad.read_h5ad(label_files[1])
    adata[20:].copy().write_h5ad(label_files[1])
    result = subprocess.run(["bash", "tokenize_corpus_eval_data.lsf"], capture_output=True, text=True, cwd=pipeline,
                            env=job_env)
    out = result.stdout + result.stderr
    check(result.returncode == 0 and "Recorded the input files" in out and "PASS (c) cells: 580 rows" in out
          and "PASS (e) input files" in out and eval_dataset_problem(eval_path, "corpus", label_files) is None,
          "tokenized again from the current silver files (580 cells) and checked")
    result = subprocess.run(evaluation_args, capture_output=True, text=True, cwd=pipeline, env=eval_job_env)
    check(result.returncode == 3 and "eval_data_provenance_md5: recorded" in result.stdout
          and "label_file_md5s: recorded" in result.stdout,
          "the evaluation made on the old data is stale (record of the input files and label file md5s)")
    result = run_summary(campaign, pipeline, env)
    check(result.returncode == 0 and "evaluated on other data: 3" in result.stdout
          and "was tokenized again since the evaluation" in result.stdout,
          "the summary lists the runs as evaluated on other data until they are evaluated again")
    result = job(base_row)
    marker = read_marker(eval_folder / "evaluation_complete")
    check(result.returncode == 0 and "Evaluating all modes because" in result.stdout
          and marker.get("eval_data_cells") == "580" and old_marker["eval_data_cells"] == "600"
          and marker.get("eval_data_provenance_md5") == file_md5(eval_path / CORPUS_EVAL_PROVENANCE_FILE_NAME)
          and marker.get("label_file_md5s") == format_file_md5s(file_md5s_by_name(label_files))
          and marker.get("label_file_md5s") != old_marker["label_file_md5s"],
          "the job evaluates the run again on the new data (as RECHECK=1 submits it)")
    result = run_summary(campaign, pipeline, env)
    check(result.returncode == 0 and "evaluated: 1, not trained: 136" in result.stdout
          and "evaluated on other data: 2" in result.stdout,
          "the summary includes the run evaluated again and still leaves out the two others")


# ---- 4. the submit script

def test_submit(root: Path, corpus_config: Path):
    campaign = make_campaign(root, "submit", corpus_config, with_data=False, terra_src=None)
    bin_folder = stub_bin(root)
    for k in range(2):  # label files (only their existence is read)
        path = campaign["data"] / "silver" / EVAL_NAME / f"{EVAL_NAME}_S{k}.h5ad"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")

    def submit(*extra, env=None):
        result = subprocess.run(["bash", str(HERE / "submit_corpus_evaluation_array.sh"), str(campaign["eval_env"]),
                                 *extra], capture_output=True, text=True,
                                env={**os.environ, "PATH": f"{bin_folder}:{os.environ['PATH']}", "DRY_RUN": "1",
                                     **(env or {})})
        return result.returncode, result.stdout + result.stderr

    status, out = submit()
    check(status == 0 and "Nothing to submit" in out and "not trained: 139" in out, "nothing trained: nothing submitted")
    manifest = campaign["manifest"]
    trained = [row_of(campaign, variant) for variant in ["base", "03_mask", "04_mask"]] + [
        row_of(campaign, "base", 2), row_of(campaign, "mean")]
    for row in trained:
        Path(row["run_folder_path"]).mkdir(parents=True)
        (Path(row["run_folder_path"]) / "training_complete").write_text("trained\n")
    status, out = submit()
    mini_path = eval_dataset_paths([trained[-1]], campaign["PLAN_FILE_PATH"], campaign["data"], EVAL_NAME,
                                   campaign["EVAL_CORPUS_DATASET_PATH"])[int(trained[-1]["index"])]
    check(status == 0 and "Nothing to submit" in out and "waiting for eval data: 5" in out
          and f"Waiting for the evaluation data {campaign['EVAL_CORPUS_DATASET_PATH']}" in out
          and f"Waiting for the evaluation data {mini_path}" in out,
          "trained rows wait for their evaluation data (corpus layout; the mini-corpus row's own)")
    eval_path = Path(campaign["EVAL_CORPUS_DATASET_PATH"])
    eval_path.mkdir(parents=True)
    status, out = submit()
    check(status == 0 and "Nothing to submit" in out and "waiting for eval data: 5" in out,
          "a dataset folder without TERRA's record is incomplete")
    (eval_path / "terra_tokenizer_params.json").write_text("{}")
    status, out = submit()
    check(status == 0 and "Nothing to submit" in out and "waiting for eval data: 5" in out
          and f"{eval_path}: no {CORPUS_EVAL_PROVENANCE_FILE_NAME}" in out,
          "corpus-layout data with TERRA's record but without the record of their input files are incomplete")
    label_files = source_env(campaign["eval_env"], ["LABEL_FILE_PATHS"])["LABEL_FILE_PATHS"].split()
    (eval_path / CORPUS_EVAL_PROVENANCE_FILE_NAME).write_text(json.dumps(
        {"silver_file_md5s": file_md5s_by_name(label_files)}))
    status, out = submit()
    check(status == 0 and "Nothing to submit" in out and "waiting for eval data: 5" in out
          and f"{eval_path}: not checked: no {CORPUS_EVAL_CHECK_FILE_NAME}" in out,
          "corpus-layout data with both records but without a passed check: the corpus rows wait")

    def write_check(**changes):
        values = {"record_md5": file_md5(eval_path / "terra_tokenizer_params.json"),
                  "provenance_md5": file_md5(eval_path / CORPUS_EVAL_PROVENANCE_FILE_NAME),
                  "label_files": label_files_identity(label_files), "silver_file_md5s": file_md5s_by_name(label_files),
                  **changes}
        (eval_path / CORPUS_EVAL_CHECK_FILE_NAME).write_text(json.dumps({key: value for key, value in values.items()
                                                                         if value is not None}))

    for changes, text in [({"record_md5": "0" * 32}, "a check of an earlier tokenization (TERRA record)"),
                          ({"provenance_md5": "0" * 32}, "a check of an earlier tokenization (record of the inputs)")]:
        write_check(**changes)
        status, out = submit()
        check(status == 0 and "Nothing to submit" in out and "waiting for eval data: 5" in out
              and "was written for another terra_tokenizer_params.json or corpus_eval_provenance.json" in out,
              f"{text} does not count")
    write_check(label_files=None)
    status, out = submit()
    check(status == 0 and "waiting for eval data: 5" in out and "written for other label files than LABEL_FILE_PATHS"
          in out, "a check file that does not record the label files does not count")
    write_check()
    status, out = submit()
    check(status == 0 and "waiting for eval data: 1" in out and "to evaluate: 4" in out,
          "a passed check of the current label files: the corpus rows are ready")
    original = Path(label_files[0]).read_bytes()
    recorded_time = os.stat(label_files[0]).st_mtime_ns // 10 ** 9
    Path(label_files[0]).write_bytes(original + b"rewritten")
    os.utime(label_files[0], ns=(os.stat(label_files[0]).st_atime_ns, (recorded_time + 5) * 10 ** 9))
    status, out = submit()
    check(status == 0 and "Nothing to submit" in out and "waiting for eval data: 5" in out
          and "written for other label files than LABEL_FILE_PATHS" in out and "rerun tokenize_corpus_eval_data.lsf"
          in out and f"{label_files[0]}: recorded [0, {recorded_time}], now [9, {recorded_time + 5}]" in out
          and f"contents (md5) changed: {Path(label_files[0]).name}" in out,
          "a label file rewritten since the check: the corpus rows wait (rerun the tokenization job); the reason lists "
          "the recorded and current size and time and the changed contents")
    added = Path(label_files[0]).with_name(f"{EVAL_NAME}_S9.h5ad")
    Path(label_files[0]).write_bytes(original)
    write_check()
    added.write_bytes(b"")
    status, out = submit()
    added.unlink()
    check(status == 0 and "waiting for eval data: 5" in out and "written for other label files" in out
          and f"only current: {added}" in out, "a label file added since the check: the corpus rows wait")
    write_check()
    # Size and modification time are a fast path: a label file touched or written again with the same contents is
    # compared by md5 (the md5s the check recorded), once per process
    file_status = os.stat(label_files[0])
    os.utime(label_files[0], ns=(file_status.st_atime_ns, file_status.st_mtime_ns + 5 * 10 ** 9))
    status, touched_out = submit()
    Path(label_files[0]).write_bytes(original)
    os.utime(label_files[0], ns=(file_status.st_atime_ns, file_status.st_mtime_ns + 9 * 10 ** 9))
    status_rewritten, out = submit()
    check(status == 0 and status_rewritten == 0 and all(
        "to evaluate: 4" in text and "waiting for eval data: 1" in text and text.count("Note: the label files") == 1
        and "but not in their contents (md5): the data are ready" in text for text in [touched_out, out]),
          "a label file touched or written again with the same contents: the corpus rows are ready (md5), with one note")
    write_check(silver_file_md5s=None, label_files={**label_files_identity(label_files),
                                                    os.path.abspath(label_files[0]): [0, 0]})
    status, out = submit()
    check(status == 0 and "waiting for eval data: 5" in out and "no md5s recorded to compare the contents with" in out,
          "a check file without md5s: a label file with another size or time keeps the corpus rows waiting")
    write_check()
    import ablation_utils
    import corpus_ablation_utils

    hashed, original_file_md5 = [], ablation_utils.file_md5
    ablation_utils.file_md5 = lambda file_path: hashed.append(str(file_path)) or original_file_md5(file_path)
    os.utime(label_files[0], ns=(file_status.st_atime_ns, file_status.st_mtime_ns + 20 * 10 ** 9))
    corpus_ablation_utils.LABEL_FILE_MD5_CACHE.clear()
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            problems = [eval_dataset_problem(eval_path, "corpus", label_files) for _ in range(67)]
    finally:
        ablation_utils.file_md5 = original_file_md5
    check(problems == [None] * 67 and sorted(hashed) == sorted(label_files),
          "the label files are hashed once per process, however many corpus rows are asked about")
    write_check()

    # Mini-corpus rows: ready only once the silver files that their dataset records are the label files as they are now
    label_md5s = file_md5s_by_name(label_files)
    mini_path.mkdir(parents=True)
    (mini_path / "terra_tokenizer_params.json").write_text("{}")
    outputs = []
    for provenance in [None, {"silver_file_md5s": {**label_md5s, Path(label_files[0]).name: "0" * 32}},
                       {"silver_file_md5s": label_md5s}]:
        if provenance is not None:
            (mini_path / "ablation_provenance.json").write_text(json.dumps(provenance))
        outputs.append(submit())
    shutil.rmtree(mini_path)
    check(all(status == 0 and "waiting for eval data: 1" in out and "to evaluate: 4" in out
              for status, out in outputs[:2])
          and f"{mini_path}: no silver_file_md5s in ablation_provenance.json" in outputs[0][1]
          and f"{mini_path}: tokenized from other silver files than LABEL_FILE_PATHS (ablation_provenance.json: "
              f"changed since ['{Path(label_files[0]).name}']" in outputs[1][1]
          and "rerun section 7" in outputs[1][1]
          and outputs[2][0] == 0 and "waiting for eval data: 0" in outputs[2][1] and "to evaluate: 5" in outputs[2][1],
          "a mini-corpus row waits while its dataset records no silver files or other ones (remove it, rerun section "
          "7), and is ready once they are the label files")
    corpus_indices = sorted(int(row["index"]) for row in trained[:-1])
    ranges = format_ranges

    status, out = submit()
    plain = out.replace("\\", "")  # printf %q escapes brackets and commas
    check(status == 0 and f"corpus0p1_eval_{EVAL_NAME}[{ranges(corpus_indices)}]%8" in plain
          and "-q inference -G s10396 -n 12 -M 128G" in plain and "gmem=40000" in plain and "gmodel" not in plain
          and "to evaluate: 4" in out and "waiting for eval data: 1" in out and "-W" not in plain.split("DRY_RUN:")[1]
          and f"EVAL_ENV_FILE_PATH={campaign['eval_env']}," in plain,
          f"corpus rows with data are submitted to inference with group s10396 ([{ranges(corpus_indices)}])")
    status, out = submit(env={"GPU_MODEL": "NVIDIAL40S", "QUEUE": "gpu-normal", "LSF_GROUP": "s99999",
                              "RUN_LIMIT": "4:00", "RESERVATION": "lab-res", "MAX_CONCURRENT": "2", "EVAL_FP32": "1",
                              "EVAL_CORES": "6", "EVAL_MEMORY": "64G", "EVAL_GPU_MEMORY": "20000"})
    plain = out.replace("\\", "")
    check(status == 0 and "gmodel=NVIDIAL40S" in plain and "-q gpu-normal -G s99999" in plain and "-W 4:00" in plain
          and "-U lab-res" in plain and "%2" in plain and "EVAL_FP32=1" in plain and "-n 6 -M 64G" in plain
          and "rusage[mem=64G]" in plain and "gmem=20000" in plain,
          "options of the command line take precedence over the env file")
    evaluated = trained[1]
    folder = Path(campaign["EVAL_ARTIFACT_FOLDER_PATH"]) / evaluated["variant"] / evaluated["run_id"]
    folder.mkdir(parents=True)
    (folder / "evaluation_complete").write_text("modes: drop\n")
    status, out = submit()
    rest = [index for index in corpus_indices if index != int(evaluated["index"])]
    check(status == 0 and f"[{ranges(rest)}]" in out.replace("\\", "") and "evaluated: 1" in out,
          "an evaluated row is left out")
    status, out = submit("base")
    base_indices = sorted(int(row["index"]) for row in trained if row["variant"] == "base")
    check(status == 0 and f"[{ranges(base_indices)}]" in out.replace("\\", ""), "rows selected by variant name")
    status, out = submit("masking_ratio,1")
    check(status == 0 and f"[{ranges([1, int(trained[2]['index'])])}]" in out.replace("\\", "")
          and "masking_ratio" in out and "evaluated" in out, "rows selected by category and number (dry-run table)")
    status, out = submit("masking")
    check(status != 0 and "neither a row range nor a category" in out, "an unknown name is refused")
    bjobs_output = root / "bjobs_eval.txt"
    bjobs_output.write_text(f"corpus0p1_eval_{EVAL_NAME}[1] RUN\ncorpus0p1_eval_{EVAL_NAME}[{trained[2]['index']}] "
                            f"PEND\ncorpus0p1_train[{trained[3]['index']}] RUN\ncorpus0p1_eval_other[{trained[3]['index']}] "
                            f"RUN\ncorpus0p1_eval_{EVAL_NAME}[{trained[3]['index']}] DONE\n")
    status, out = submit(env={"BJOBS_OUTPUT": str(bjobs_output)})
    check(status == 0 and "queued or running: 2" in out and f"[{trained[3]['index']}]" in out.replace("\\", ""),
          "rows queued in an evaluation array of this campaign and data are skipped (not training or other data)")
    untrained = [row_of(campaign, variant) for variant in ["05_mask", "07_mask"]]
    training_bjobs = root / "bjobs_train.txt"
    training_bjobs.write_text(f"corpus0p1_train[{untrained[0]['index']}] RUN\n"
                              f"corpus0p1_eval_{EVAL_NAME}[{untrained[1]['index']}] RUN\n")
    result = subprocess.run(["bash", str(HERE / "submit_corpus_ablation_array.sh"), str(campaign["envs"] /
                                                                                       "corpus_sub0p1pct.env")],
                            capture_output=True, text=True,
                            env={**os.environ, "PATH": f"{bin_folder}:{os.environ['PATH']}", "DRY_RUN": "1",
                                 "BJOBS_OUTPUT": str(training_bjobs)})
    check(result.returncode == 0 and "queued or running: 1" in result.stderr,
          "the training submit script counts its own array only (the evaluation job names do not match)")
    status, out = submit(env={"BJOBS_ERROR": "LSF is down."})
    check(status != 0 and "bjobs failed" in out, "refuses when bjobs fails")
    status, out = submit(env={"RECHECK": "1"})
    check(status == 0 and f"[{ranges(corpus_indices)}]" in out.replace("\\", "") and "to re-check: 1" in out,
          "RECHECK=1 includes the evaluated row")
    env_text = campaign["eval_env"].read_text()
    campaign["eval_env"].write_text(env_text.replace('METATOKEN_MODES="drop"', 'METATOKEN_MODES="drop keep"'))
    status, out = submit()
    campaign["eval_env"].write_text(env_text)
    check(status != 0 and "keeping the metatoken on held-out data" in out, "keep mode is refused")
    campaign["eval_env"].write_text(env_text.replace('EVAL_ARTIFACT_FOLDER_PATH="${ARTIFACT_FOLDER_PATH}/eval_${EVAL_NAME}"',
                                                     'EVAL_ARTIFACT_FOLDER_PATH="${ARTIFACT_FOLDER_PATH}/eval"'))
    status, out = submit()
    campaign["eval_env"].write_text(env_text)
    check(status != 0 and "must not be the manifest's eval folder" in out, "the manifest's eval folder is refused")
    plan = Path(campaign["PLAN_FILE_PATH"])
    plan_text = plan.read_text()
    plan.write_text(plan_text + "\n# changed\n")
    status, out = submit()
    plan.write_text(plan_text)
    check(status != 0 and "changed since the configs were generated" in out, "refuses configs of an older plan")
    version = campaign["code_path"] / "CODE_VERSION"
    version_text = version.read_text()
    version.write_text("terra 0000000\n")
    status, out = submit()
    version.write_text(version_text)
    check(status != 0 and "differs from the configs'" in out, "refuses another pinned code version")
    check(len(manifest) == 139, "139 manifest rows")

    # The mini-corpus tokenization of the held-out data: submit_tokenization.sh with the repository's env file (paths
    # moved to the test campaign; stub bsub) submits the 22 tokenizations with the mini-corpus plan, factor copy, gcrd
    # constants and the lung dataset name, and tokenize_dataset.py names them as the evaluation-data rule expects
    envs = campaign["envs"]
    mini_artifact = campaign["artifact"] / "minicorpus"
    (envs / "minicorpus_sub0p1pct.env").write_text(rewrite_assignments(
        (HERE / "datasets" / "minicorpus_sub0p1pct.env").read_text(),
        {"ARTIFACT_FOLDER_PATH": mini_artifact, "DATA_DIRECTORY_PATH": campaign["data"],
         "CODE_PATH": campaign["code_path"], "ENV_PATH": Path(sys.executable).parent.parent}))
    eval_mini_artifact = Path(campaign["EVAL_ARTIFACT_FOLDER_PATH"]) / "minicorpus_tokenization"
    (envs / MINI_EVAL_ENV).write_text(rewrite_assignments((HERE / "datasets" / MINI_EVAL_ENV).read_text(),
                                                          {"ARTIFACT_FOLDER_PATH": eval_mini_artifact}))
    write_minicorpus_plan(campaign["PLAN_FILE_PATH"], mini_artifact / "minicorpus_plan.yaml")
    factor_copy = campaign["data"] / "tokenizer" / "hst_corpus_110m_train_sub0p1pct_knn10_norm_factors.csv"
    shutil.copy(campaign["factors"], factor_copy)
    Path(f"{factor_copy}.done").write_text("done\n")
    bsub_log = root / "bsub_tokenize.txt"
    (bin_folder / "bsub").write_text(
        "#!/bin/bash\n{ printf '%s\\n' \"$*\"; for name in DATASET_NAME PLAN_FILE_PATH NORM_FACTOR_FILE_PATH "
        "GCRD_CONSTANTS CODE_PATH TOKEN_DICTIONARY_FILE_PATH DATA_DIRECTORY_PATH GENE_SET SILVER_FILE_PATHS; do "
        f"printf '%s=%s\\n' \"$name\" \"${{!name-}}\"; done; }} > {bsub_log}\necho 'Job <1> is submitted.'\n")
    (bin_folder / "bsub").chmod(0o755)
    result = subprocess.run(["bash", str(HERE / "submit_tokenization.sh"), str(envs / MINI_EVAL_ENV), "standard"],
                            capture_output=True, text=True,
                            env={**os.environ, "PATH": f"{bin_folder}:{os.environ['PATH']}"})
    (bin_folder / "bsub").unlink()
    submitted = bsub_log.read_text().splitlines() if bsub_log.exists() else [""]
    values = dict(line.split("=", 1) for line in submitted[1:] if "=" in line)
    listing = subprocess.run([sys.executable, "tokenize_dataset.py", "--list", "--plan_file_path",
                              values.get("PLAN_FILE_PATH", ""), "--data_directory_path",
                              values.get("DATA_DIRECTORY_PATH", ""), "--dataset_name", values.get("DATASET_NAME", "")],
                             capture_output=True, text=True, cwd=HERE).stdout
    listed = {Path(line.split("\t")[3]) for line in listing.splitlines() if line.strip()}
    mini_rows = [row for row in manifest.to_dict("records") if row["source"] == "minicorpus"]
    expected = set(eval_dataset_paths(mini_rows, campaign["PLAN_FILE_PATH"], campaign["data"], EVAL_NAME,
                                      campaign["EVAL_CORPUS_DATASET_PATH"]).values())
    all_indices = ",".join(str(index) for index in range(1, 23))
    check(result.returncode == 0 and f"-J corpus0p1evalmini_tokenize_standard[{all_indices}]%6" in submitted[0]
          and "-q normal" in submitted[0] and values.get("DATASET_NAME") == EVAL_NAME
          and values.get("PLAN_FILE_PATH") == str(mini_artifact / "minicorpus_plan.yaml")
          and values.get("NORM_FACTOR_FILE_PATH") == str(factor_copy)
          and tuple(map(float, values.get("GCRD_CONSTANTS", "0 0").split())) == CORPUS_GCRD_CONSTANTS
          and values.get("CODE_PATH") == str(campaign["code_path"]) and values.get("GENE_SET") == "all_genes"
          and len(values.get("SILVER_FILE_PATHS", "").split()) == 2 and len(listed) == 22 and listed == expected
          and (eval_mini_artifact / "logs").is_dir(),
          "the mini-corpus tokenization env file: submit_tokenization.sh submits the 22 tokenizations whose datasets "
          "are the evaluation data of the mini-corpus rows")

    # The removal line of FARM_corpus_eval.md section 7 (farm22): of the 22 mini-corpus datasets of the lung data it
    # removes exactly those made from other silver files than the label files (never the lung campaign's datasets or the
    # corpus-layout dataset), and refuses while bjobs lists an unfinished mini-corpus tokenization job or fails, and
    # without label files
    removal = next(command for block in farm_commands() for command in block if "input_file_problem" in command)
    mini_paths = sorted(set(expected))
    tokenizations, _ = load_plan(campaign["PLAN_FILE_PATH"])
    lung_campaign_path = get_tokenized_dataset_path(tokenizations["base"], campaign["data"], EVAL_NAME)
    label_md5s = file_md5s_by_name(label_files)
    stale_md5s = {**label_md5s, Path(label_files[0]).name: "0" * 32}
    for path, md5s in [(mini_paths[0], stale_md5s), (mini_paths[1], label_md5s), (lung_campaign_path, stale_md5s)]:
        path.mkdir(parents=True)
        (path / "terra_tokenizer_params.json").write_text("{}")
        (path / "ablation_provenance.json").write_text(json.dumps({"silver_file_md5s": md5s}))
    no_labels_env = envs / "corpus_eval_no_labels.env"
    no_labels_env.write_text(f'source "$(dirname "${{BASH_SOURCE[0]}}")/{EVAL_ENV}"\nLABEL_FILE_PATHS=""\n')

    def remove_stale(env_file, bjobs_output="Job <corpus0p1evalmini_tokenize*> is not found", bjobs_error=None):
        (root / "bjobs_mini.txt").write_text(bjobs_output + "\n")
        command = removal.split(FARM_PIPELINE_CD, 1)[1].replace(f"datasets/{EVAL_ENV}", str(env_file))
        result = subprocess.run(["bash", "-c", command], capture_output=True, text=True, cwd=HERE,
                                env={**os.environ, "PATH": f"{bin_folder}:{os.environ['PATH']}",
                                     "BJOBS_OUTPUT": str(root / "bjobs_mini.txt"), "PYTHONWARNINGS": "ignore",
                                     **({"BJOBS_ERROR": bjobs_error} if bjobs_error else {})})
        return result.returncode, result.stdout + result.stderr

    refusals = [remove_stale(campaign["eval_env"], "RUN"), remove_stale(campaign["eval_env"], bjobs_error="LSF is down."),
                remove_stale(no_labels_env)]
    kept = all(path.exists() for path in [mini_paths[0], mini_paths[1], lung_campaign_path])
    status, out = remove_stale(campaign["eval_env"])
    check(all("a corpus0p1evalmini_tokenize job is unfinished (or bjobs failed): wait" in text
              for _, text in refusals[:2])
          and refusals[2][0] != 0 and "LABEL_FILE_PATHS is empty: nothing removed" in refusals[2][1] and kept
          and status == 0 and f"removing {mini_paths[0]} (made from other silver files)" in out
          and "22 mini-corpus datasets of the lung data, 1 removed" in out and not mini_paths[0].exists()
          and mini_paths[1].exists() and lung_campaign_path.exists() and eval_path.exists(),
          "the removal line of section 7 removes only the mini-corpus datasets of the lung data made from other silver "
          "files, and refuses while a tokenization job is unfinished, when bjobs fails or without label files")


# ---- 5. the summary

def test_summary(root: Path, corpus_config: Path):
    campaign = make_campaign(root, "summary", corpus_config, with_data=False, terra_src=None)
    eval_root = Path(campaign["EVAL_ARTIFACT_FOLDER_PATH"])
    expected_path = campaign["EVAL_CORPUS_DATASET_PATH"]
    Path(expected_path).mkdir(parents=True)
    (Path(expected_path) / "terra_tokenizer_params.json").write_text('{"model_input_size": 8704}')
    label_files = []
    for k in range(2):  # label files (only their contents are hashed)
        label_file = campaign["data"] / "silver" / EVAL_NAME / f"{EVAL_NAME}_S{k}.h5ad"
        label_file.parent.mkdir(parents=True, exist_ok=True)
        label_file.write_bytes(f"labels {k}".encode())
        label_files.append(str(label_file))
    label_md5s = format_file_md5s(file_md5s_by_name(label_files))
    # The md5 that evaluation_complete records is that of the record of the input files, not of TERRA's record
    (Path(expected_path) / CORPUS_EVAL_PROVENANCE_FILE_NAME).write_text(json.dumps(
        {"silver_file_md5s": file_md5s_by_name(label_files)}))
    (Path(expected_path) / CORPUS_EVAL_CHECK_FILE_NAME).write_text(json.dumps({"n_rows": 600}))
    data_md5 = file_md5(Path(expected_path) / CORPUS_EVAL_PROVENANCE_FILE_NAME)
    rng = np.random.default_rng(3)
    nmi = {}

    def evaluated(variant, replicate, eval_data_path=expected_path, skip=(), root_folder=eval_root, **marker_changes):
        row = row_of(campaign, variant, replicate)
        Path(row["run_folder_path"]).mkdir(parents=True, exist_ok=True)
        (Path(row["run_folder_path"]) / "training_complete").write_text("trained\n")
        folder = root_folder / variant / row["run_id"]
        folder.mkdir(parents=True)
        prefix = f"{EVAL_NAME}_neighborhood_emb"
        values = rng.uniform(0.2, 0.6, 9)
        nmi[(variant, replicate)] = values
        pd.DataFrame({"resolution": [round(0.6 + 0.1 * i, 1) for i in range(9)], "n_clusters": range(8, 17),
                      "region_key": "region_type", "NMI": values, "ARI": values / 2, "AMI": values - 0.01,
                      "n_labelled_cells": 500, "n_label_categories": 3, "n_clusters_labelled": range(7, 16)}).to_csv(
            folder / f"{prefix}_niche_identification_metrics_res_sweep.csv", index=False)
        pd.DataFrame({"metric": ["iLISI", "ASW", "MMD", "iLISI_max", "iLISI_random", "iLISI_relative"],
                      "score": [0.5, 0.1, 0.2, 0.9, 0.8, 0.5 / 0.8]}).to_csv(
            folder / f"{prefix}_batch_integration_metrics.csv", index=False)
        if "statistics" not in skip:
            pd.DataFrame([{"emb_key": "neighborhood_emb", "participation_ratio": 10.0, "complete_collapse": False,
                           "dimensional_collapse": variant == "08_mask", "between_cell_variance_fraction": 0.01}]).to_csv(
                folder / f"{prefix}_avg_cosine_similarity.csv", index=False)
        marker = {"modes": "drop", "eval_data_path": eval_data_path, "gpu": "NVIDIA L40S",
                  "eval_data_provenance_md5": data_md5, "embedding_precision": "bf16",
                  "batch_integration_metrics": "drop", "eval_data_cells": "600",
                  "label_file_paths": " ".join(label_files), "unassigned_labels": "region_type=Unassigned",
                  "label_file_md5s": label_md5s, **marker_changes}
        (folder / "evaluation_complete").write_text("".join(f"{key}: {value}\n" for key, value in marker.items()
                                                            if value is not None))
        return row

    base_rows = [evaluated("base", 1), evaluated("base", 2)]
    mask_row = evaluated("08_mask", 1)
    other = evaluated("03_mask", 1, eval_data_path="/elsewhere/old.dataset")
    retokenized = evaluated("07_mask", 1, eval_data_provenance_md5="0" * 32)
    incomplete = evaluated("04_mask", 1, skip=("statistics",))
    relabelled = evaluated("combined_value_bins_20", 1, label_file_md5s=label_md5s.replace("=", "=f", 1))
    unknown_labels = evaluated("combined_value_bins_50", 1, label_file_md5s=None)
    other_unassigned = evaluated("combined_value_bins_100", 1, unassigned_labels="region_type=Unknown")
    fewer_cells = evaluated("09_mask", 1, eval_data_cells="580")
    pending = row_of(campaign, "05_mask")
    Path(pending["run_folder_path"]).mkdir(parents=True)
    (Path(pending["run_folder_path"]) / "training_complete").write_text("trained\n")
    values = source_env(campaign["eval_env"], ["ARTIFACT_FOLDER_PATH", "DATA_DIRECTORY_PATH", "PLAN_FILE_PATH"])

    def summarize(root_folder):
        result = subprocess.run([sys.executable, "summarize_corpus_evaluation.py", "--artifact_folder_path",
                                 values["ARTIFACT_FOLDER_PATH"], "--eval_artifact_folder_path", str(root_folder),
                                 "--eval_name", EVAL_NAME, "--label_keys", "region_type", "--label_file_paths",
                                 *label_files, "--unassigned_label", "Unassigned", "--plan_file_path",
                                 values["PLAN_FILE_PATH"], "--data_directory_path", values["DATA_DIRECTORY_PATH"],
                                 "--eval_corpus_dataset_path", expected_path], capture_output=True, text=True,
                                cwd=HERE, env={**os.environ, "PYTHONWARNINGS": "ignore"})
        return result.returncode, result.stdout + result.stderr

    status, out = summarize(eval_root)
    if status != 0:
        raise RuntimeError(out[-3000:])
    results = eval_root / "results"
    runs = pd.read_csv(results / "runs.csv")
    variants = pd.read_csv(results / "variants.csv")
    status_df = pd.read_csv(results / "run_status.csv")
    check("evaluated: 3, not trained: 128, not evaluated: 1, evaluated on other data: 6, incomplete outputs: 1" in out
          and f"{int(other['index']):>4} {other['run_id']}: evaluation_complete records /elsewhere/old.dataset" in out
          and f"{int(retokenized['index']):>4} {retokenized['run_id']}: {expected_path} was tokenized again" in out
          and f"{int(incomplete['index']):>4} {incomplete['run_id']}: drop:" in out
          and f"{int(pending['index']):>4} {pending['run_id']}" in out
          and out.count(" base_rep3_") == 1,
          "the statuses are counted and every row left out is listed")
    check(f"{int(relabelled['index']):>4} {relabelled['run_id']}: the label files changed since the evaluation (md5 "
          f"differs: {Path(label_files[0]).name})" in out
          and f"{int(unknown_labels['index']):>4} {unknown_labels['run_id']}: evaluation_complete records no "
          f"label_file_md5s" in out
          and f"{int(other_unassigned['index']):>4} {other_unassigned['run_id']}: other unassigned labels" in out
          and f"{int(fewer_cells['index']):>4} {fewer_cells['run_id']}: evaluation_complete records 580 cells, the "
          f"checked" in out,
          "evaluations with other label file contents, unknown contents, other unassigned labels or another number of "
          "cells than the checked data count as evaluated on other data")
    check(len(runs) == 3 * 11 and set(runs["run_id"]) == {row["run_id"] for row in base_rows + [mask_row]}
          and len(status_df) == 139, "runs.csv: the 3 evaluated runs x (9 resolutions, mean, best)")
    base_label = "Cell Graph (Combined) | MLP | Rank | 64 | 0.6 | Shifted Log (corpus)"
    check(set(runs.loc[runs["variant"] == "base", "label"]) == {base_label}
          and set(status_df.loc[status_df["variant"] == "base", "label"]) == {base_label}
          and set(variants.loc[variants["variant"] == "base", "label"]) == {base_label}
          and set(runs.loc[runs["variant"] == "08_mask", "label"]) == {"0.8"},
          "the corpus base is labelled with its shifted-log values in the tables")
    base_means = [nmi[("base", 1)].mean(), nmi[("base", 2)].mean()]
    mean_row = variants[(variants["variant"] == "base") & (variants["resolution"] == "mean")
                        & (variants["metric"] == "NMI")].iloc[0]
    check(mean_row["n"] == 2 and np.isclose(mean_row["mean"], np.mean(base_means))
          and np.isclose(mean_row["sd"], np.std(base_means, ddof=1)) and np.isclose(mean_row["diff_to_base"], 0),
          "variants.csv: base NMI over the resolution means (n, mean, sd, difference 0)")
    best_row = variants[(variants["variant"] == "08_mask") & (variants["resolution"] == "best")
                        & (variants["metric"] == "NMI")].iloc[0]
    base_best = np.mean([nmi[("base", 1)].max(), nmi[("base", 2)].max()])
    check(best_row["n"] == 1 and np.isclose(best_row["mean"], nmi[("08_mask", 1)].max()) and np.isnan(best_row["sd"])
          and np.isclose(best_row["diff_to_base"], nmi[("08_mask", 1)].max() - base_best),
          "variants.csv: the per-run best resolution and the difference to the base mean")
    resolution_row = variants[(variants["variant"] == "08_mask") & (variants["resolution"] == "1.0")
                              & (variants["metric"] == "NMI")].iloc[0]
    flag_row = variants[(variants["variant"] == "08_mask") & (variants["metric"] == "dimensional_collapse")].iloc[0]
    check(np.isclose(resolution_row["mean"], nmi[("08_mask", 1)][4]) and flag_row["mean"] == 1.0
          and (results / "figures" / "ablation_masking_ratio_drop.png").exists()
          and (results / "figures" / "ablation_masking_ratio_drop.pdf").exists()
          and (results / "variants_overview.csv").exists() and "no base run is evaluated" not in out,
          "per resolution, collapse flags as shares, the masking-ratio figure")

    # A partial campaign without an included base run (e.g. its elements still running or failed): figures without
    # the base, a warning, no error
    no_base_root = root / "summary_no_base"
    for variant in ["03_mask", "08_mask"]:
        evaluated(variant, 1, root_folder=no_base_root)
    status, out = summarize(no_base_root)
    figure = no_base_root / "results" / "figures" / "ablation_masking_ratio_drop.png"
    overview = pd.read_csv(no_base_root / "results" / "variants_overview.csv") if status == 0 else pd.DataFrame()
    check(status == 0 and "WARNING: no base run is evaluated in drop mode" in out and figure.exists()
          and "evaluated: 2," in out and overview["NMI_resmean_diff_to_base"].isna().all(),
          "the summary of a campaign whose base runs are not evaluated: figures without the base, no differences")


# ---- 7. the Cervilla data (special token columns)

def plant_batch_value(dataset_path: Path, output_path: Path, batch_id: str, delta: int):
    """A copy of a tokenized dataset (with its records) in which the rows of one section have another batch value."""
    from datasets import load_from_disk

    dataset = load_from_disk(str(dataset_path))
    prefix = f"{batch_id}_"

    def shift(batch):
        batch["batch_value"] = [[value[0] + delta] if cell_id.startswith(prefix) else value
                                for value, cell_id in zip(batch["batch_value"], batch["cell_id"])]
        return batch

    dataset.map(shift, batched=True, features=dataset.features, keep_in_memory=True).save_to_disk(str(output_path))
    for name in ["terra_tokenizer_params.json", CORPUS_EVAL_PROVENANCE_FILE_NAME]:
        shutil.copy(dataset_path / name, output_path / name)


def test_cervilla_tokenization(root: Path, e2e: dict):
    """tokenize_corpus_eval_data.lsf with the Cervilla env file on three Cervilla-like sections (borrowed slots
    spv_1022_batch38/41/47; CosMx breast, Xenium breast and lung)."""
    campaign, export, pipeline = e2e["campaign"], e2e["export"], e2e["pipeline"]
    rng = np.random.default_rng(7)
    rates = np.exp(rng.normal(0.2, 0.8, N_VOCABULARY))
    silver = campaign["data"] / "silver" / CERVILLA_NAME
    for k, assay, tissue, section in [(0, "cosmx", "breast", "cosmx_breast"), (3, "xenium", "breast", "xmt1_breast"),
                                      (10, "xenium", "lung", "x5k_lung")]:
        write_section(silver / f"{CERVILLA_NAME}_{section}.h5ad", LUNG_GENES, 120 + 10 * k, 1022, f"batch{38 + k}",
                      rng, rates, labels=False, assay=assay, tissue=tissue)
    env_file = campaign["envs"] / CERVILLA_ENV
    shutil.copy(HERE / "datasets" / CERVILLA_ENV, env_file)
    values = source_env(env_file, ["EVAL_CORPUS_DATASET_PATH", "LABEL_FILE_PATHS", "EVAL_PREP_DONE_FILE_PATH"])
    label_files = values["LABEL_FILE_PATHS"].split()
    eval_path = Path(values["EVAL_CORPUS_DATASET_PATH"])
    done_file = Path(values["EVAL_PREP_DONE_FILE_PATH"])
    job_env = {**e2e["base_env"], "EVAL_ENV_FILE_PATH": str(env_file)}
    result = subprocess.run(["bash", "tokenize_corpus_eval_data.lsf"], capture_output=True, text=True, cwd=pipeline,
                            env=job_env)
    check(result.returncode != 0 and "the data preparation did not finish" in result.stderr and not eval_path.exists(),
          "Cervilla: the tokenization job waits for the preparation's .done file")
    done_file.write_text("".join(f"silver: {path}\n" for path in label_files))
    result = subprocess.run(["bash", "tokenize_corpus_eval_data.lsf"], capture_output=True, text=True, cwd=pipeline,
                            env=job_env)
    out = result.stdout + result.stderr
    n_cells = sum(120 + 10 * k for k in (0, 3, 10))
    check(result.returncode == 0 and "PASS config:" in out and "include_special_tokens true" in out
          and "PASS (a) tokenizer record" in out and "PASS (b) reconcile_tokenizer_params: the configs of 3 packaged" in out
          and f"PASS (c) cells: {n_cells} rows" in out and "PASS (e) input files" in out
          and "PASS (f) special token values" in out and (eval_path / CORPUS_EVAL_CHECK_FILE_NAME).exists()
          and json.loads((eval_path / CORPUS_EVAL_CHECK_FILE_NAME).read_text())["include_special_tokens"] is True
          and eval_dataset_problem(eval_path, "corpus", label_files) is None,
          f"Cervilla: tokenize_corpus_eval_data.lsf tokenizes and checks with --include_special_tokens true "
          f"({(result.stdout.strip().splitlines() or [''])[-1]})")
    record = json.loads((eval_path / "terra_tokenizer_params.json").read_text())
    columns = json.loads((eval_path / "dataset_info.json").read_text())["features"]
    check(record["include_special_tokens"] is True and record["special_tokens"] is None
          and record["storage_format"] == "compact" and (record["n_neighs"], record["model_input_size"]) == (16, 8704)
          and "segment_lengths" in columns and all(column in columns for column in SPECIAL_TOKEN_COLUMNS)
          and {key: value for key, value in record.items() if key not in ("terra_version", "norm_factor_file_path")}
          == {key: value for key, value in e2e["record"].items()
              if key not in ("terra_version", "norm_factor_file_path", "include_special_tokens")}
          | {"include_special_tokens": True},
          "Cervilla: compact 16 x 512 rows WITH the special token columns; the record is the lung's but for "
          "include_special_tokens true")
    from datasets import load_from_disk

    table = load_from_disk(str(eval_path)).data
    token_dict = campaign["token_dict"]
    subtract = min(v for key, v in token_dict.items() if key.startswith("spv_")) - 2 - sum("cls" in key for key in token_dict)
    found = {}
    for cell_id, value in zip(table.column("cell_id").to_pylist(), table.column("batch_value").to_pylist()):
        found.setdefault(cell_id.rsplit("_", 1)[0], set()).add(tuple(value))
    check(found == {f"1022_batch{38 + k}": {(token_dict[f"spv_1022_batch{38 + k}"] - subtract,)} for k in (0, 3, 10)},
          f"Cervilla: each section's rows hold its borrowed slot's batch value (spv_1022_batch<38+k> - {subtract})")
    tampered = root / "cervilla_tampered.dataset"
    plant_batch_value(eval_path, tampered, "1022_batch41", 1)
    check_args = [sys.executable, "check_corpus_eval_dataset.py", "--corpus_dataset_path", str(e2e["corpus_path"]),
                  "--token_dictionary_file_path", str(campaign["token_dictionary_path"]), "--norm_factor_file_path",
                  str(campaign["factors"]), "--artifact_folder_path", str(campaign["artifact"]), "--label_file_paths",
                  *label_files]
    result = subprocess.run(check_args + ["--eval_dataset_path", str(tampered), "--include_special_tokens", "true"],
                            capture_output=True, text=True, cwd=pipeline, env=e2e["base_env"])
    check(result.returncode == 1 and "FAIL (f) special token values" in result.stdout
          and "1022_batch41: batch_value" in result.stdout and "PASS (c) cells" in result.stdout
          and not (tampered / CORPUS_EVAL_CHECK_FILE_NAME).exists(),
          "Cervilla: check (f) refuses a section whose rows hold another batch value")
    result = subprocess.run(check_args + ["--eval_dataset_path", str(eval_path), "--include_special_tokens", "false"],
                            capture_output=True, text=True, cwd=pipeline, env=e2e["base_env"])
    lung_copy = root / "lung_copy.dataset"  # a failed check removes the check file: not the lung data's own
    shutil.copytree(e2e["eval_path"], lung_copy, ignore=shutil.ignore_patterns(CORPUS_EVAL_CHECK_FILE_NAME))
    lung = subprocess.run([sys.executable, "check_corpus_eval_dataset.py", "--corpus_dataset_path",
                           str(e2e["corpus_path"]), "--token_dictionary_file_path",
                           str(campaign["token_dictionary_path"]), "--norm_factor_file_path", str(campaign["factors"]),
                           "--artifact_folder_path", str(campaign["artifact"]), "--label_file_paths",
                           *e2e["label_files"], "--eval_dataset_path", str(lung_copy),
                           "--include_special_tokens", "true"], capture_output=True, text=True, cwd=pipeline,
                          env=e2e["base_env"])
    check(result.returncode == 1 and "include_special_tokens is True, must be False" in result.stdout
          and "(f)" not in result.stdout and not (eval_path / CORPUS_EVAL_CHECK_FILE_NAME).exists()
          and lung.returncode == 1 and "include_special_tokens is False, must be True" in lung.stdout
          and "FAIL (f) special token values" in lung.stdout and "lacks the special token columns" in lung.stdout,
          "Cervilla: the data fail the check with --include_special_tokens false (record), the lung data with true "
          "(record and the missing special token columns); a failed check removes the check file")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus_config", required=True)
    parser.add_argument("--scratch", default=None)
    parser.add_argument("--skip_end_to_end", action="store_true",
                        help="Skip sections 2, 3, 6 and 7 (no TERRA, torch or wandb needed).")
    cli = parser.parse_args()
    root = Path(cli.scratch or tempfile.mkdtemp(prefix="test_corpus_eval_")).resolve()
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    corpus_config = Path(cli.corpus_config).resolve()
    test_units(corpus_config)
    if not cli.skip_end_to_end:
        import terra

        terra_src = Path(terra.__file__).resolve().parents[1]
        e2e = test_end_to_end(root, corpus_config, terra_src)
        test_guard(root, e2e)
        test_data_change(root, e2e)
        missing = cervilla_files_missing()
        if missing:
            print(f"SKIP the {N_CERVILLA_END_TO_END_CHECKS} Cervilla end-to-end checks: {missing} not in this export "
                  f"(the metatoken export has them)", flush=True)
        else:
            test_cervilla_tokenization(root, e2e)
    test_submit(root, corpus_config)
    test_summary(root, corpus_config)
    print(f"\nAll {N_PASS} checks passed.")


if __name__ == "__main__":
    main()
