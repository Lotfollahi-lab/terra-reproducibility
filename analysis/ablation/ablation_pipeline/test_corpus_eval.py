"""
Offline tests of the evaluation of the corpus ablation campaign on labelled held-out data, with the pinned TERRA code
(first on PYTHONPATH) and its environment (torch, datasets, scanpy, scib_metrics, wandb):
1. units: the evaluation-data rule of corpus_ablation_utils (corpus rows -> the corpus-layout dataset, mini-corpus rows
   -> the names tokenize_dataset.py gives the mini-corpus plan's datasets, distinct from the lung ablation campaign's),
   the tokenizer config of the held-out data against all 158 corpus configs, the env files and Python 3.10 syntax;
2. end to end on synthetic data, from an export laid out as on the farm (the ablation pipeline,
   create_tokenized_dataset.py, the two tokenizer configs with test paths) and the repository's evaluation env file next
   to a test campaign env file: a compact "corpus" part tokenized with a corpus tokenizer config, the campaign's configs
   (generate_corpus_ablation_runs.sh, a tiny base model), three corpus runs with random weights packaged by
   package_run.py, tokenize_corpus_eval_data.lsf (config check, create_tokenized_dataset.py, dataset check and its
   corpus_eval_check.json), refusals of check_corpus_eval_dataset.py, the evaluation job
   evaluate_corpus_ablation_array.lsf (site scripts stubbed) for the three runs in drop mode, its rerun, its refusals
   (untrained row, unchecked data), the refusal of keep mode, and the summary;
3. the guard of evaluate_ablation_run.py --eval_dataset_path: a matching dataset is accepted, mismatching ones (settings,
   factors, token dictionary, layout, provenance) and an unchecked one are refused, keep mode is refused, and without
   the option the marker inputs are those of before;
4. submit_corpus_evaluation_array.sh as a dry run with stub bjobs/md5sum: row states (corpus rows wait until their
   data passed the check), selection by number, category or variant, the queued rows of its own arrays only, RECHECK,
   options, refusals;
5. summarize_corpus_evaluation.py on synthetic evaluation outputs (values, statistics, statuses, figures).

Usage (about 3-5 minutes):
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
from ablation_utils import get_runs, get_tokenized_dataset_path, load_plan  # noqa: E402
from corpus_ablation_utils import (CORPUS_EVAL_CHECK_FILE_NAME, CORPUS_GCRD_CONSTANTS,  # noqa: E402
                                   corpus_layout_dataset_path, data_source, eval_dataset_path, eval_dataset_paths,
                                   eval_dataset_problem, minicorpus_plan, minicorpus_tokenizations,
                                   tokenizer_config_dataset_path, write_minicorpus_plan)

N_PASS = 0
EVAL_NAME = "xhl_gse250346_1p"
CORPUS_NAME = "hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_16_8704"
EVAL_ENV = "corpus_eval_xhl_gse250346_1p.env"
MINI_EVAL_ENV = "corpus_eval_xhl_gse250346_1p_minicorpus.env"
LUNG_CONFIG = "config/cell-graph-tokenizer/cell-graph-tokenizer_xhl_gse250346_1p.yaml"
REFERENCE_CONFIG = "config/cell-graph-tokenizer/cell-graph-tokenizer_xhl1020-1-16b_1p.yaml"
CORPUS_PART = "xhl1020-1-16b_1p"
# Synthetic genes: 120 vocabulary genes; the corpus part probes 0-74, the held-out panel 0-79 (75-79 never detected in
# the corpus training cells) and 5 genes outside the vocabulary
N_VOCABULARY = 120
LUNG_GENES = list(range(80))
LUNG_EXTRA_GENES = [f"ENSG9{i:010d}" for i in range(5)]
CORPUS_GENES = list(range(75))
NEW_FILES = ["check_corpus_eval_dataset.py", "summarize_corpus_evaluation.py", "test_corpus_eval.py",
             "corpus_ablation_utils.py", "evaluate_ablation_run.py"]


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
    """Special tokens, the vocabulary genes and the special values (incl. the borrowed slots spv_1020_batch0-8)."""
    token_dict = {"<pad>": 0, "<mask>": 1, "<cls>": 2, "spt_batch": 3, "spt_gene_panel": 4, "spt_assay": 5,
                  "spt_species": 6, "spt_tissue": 7}
    for i in range(N_VOCABULARY):
        token_dict[f"ENSG{i:011d}"] = len(token_dict)
    for key in ["spv_xenium", "spv_homo_sapiens", "spv_lung"] + [f"spv_1020_batch{k}" for k in range(16)]:
        token_dict[key] = len(token_dict)
    return token_dict


def write_section(file_path: Path, genes: list, n_cells: int, dataset_id: int, batch: str, rng, rates: np.ndarray,
                  labels: bool):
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
                       uns={"dataset_id": dataset_id, "batch": batch, "assay": "xenium", "species": "homo_sapiens",
                            "tissue": "lung"})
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
    """The export of FARM_corpus_eval.md (ablation pipeline, create_tokenized_dataset.py, the two tokenizer configs),
    the configs with the campaign's test paths."""
    export = root / "export"
    shutil.copytree(HERE, export / "analysis" / "ablation" / "ablation_pipeline",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (export / "analysis" / "tokenization").mkdir(parents=True)
    shutil.copy(REPO_ROOT / "analysis" / "tokenization" / "create_tokenized_dataset.py",
                export / "analysis" / "tokenization")
    for config_name in [LUNG_CONFIG, REFERENCE_CONFIG]:
        config = yaml.safe_load(open(REPO_ROOT / config_name))
        config["paths"].update({"data_directory_path": f"{campaign['data']}/",
                                "norm_factor_file_path": str(campaign["factors"]),
                                "token_dictionary_file_path": str(campaign["token_dictionary_path"])})
        (export / config_name).parent.mkdir(parents=True, exist_ok=True)
        (export / config_name).write_text(yaml.safe_dump(config))
    return export


# ---- 1. units

def test_units(corpus_config: Path):
    for name in NEW_FILES:
        ast.parse((HERE / name).read_text(), feature_version=(3, 10))
    check(True, "Python 3.10 syntax of the new and changed scripts")
    for name in ["submit_corpus_evaluation_array.sh", "evaluate_corpus_ablation_array.lsf",
                 "tokenize_corpus_eval_data.lsf", f"datasets/{EVAL_ENV}", f"datasets/{MINI_EVAL_ENV}"]:
        subprocess.run(["bash", "-n", str(HERE / name)], check=True)
    check(True, "bash syntax of the job, submit and env files")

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

    # The jobs and submit scripts source the env files under `set -euo pipefail`, also before their data folders exist
    # (here: the farm paths, absent)
    sourced = [subprocess.run(["bash", "-c", 'set -euo pipefail; source "$1"; echo "sourced: [${LABEL_FILE_PATHS:-}'
                               '${SILVER_FILE_PATHS:-}]"', "bash", str(HERE / "datasets" / name)],
                              capture_output=True, text=True)
               for name in [EVAL_ENV, MINI_EVAL_ENV, "minicorpus_sub0p1pct.env"]]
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
          and "PASS (c) cells: 600 rows" in out and (eval_path / "terra_tokenizer_params.json").exists(),
          f"tokenize_corpus_eval_data.lsf tokenizes and checks the held-out data ({out.strip().splitlines()[-1]})")
    check("85 genes in the 3 label files; 80 in the token dictionary (tokenized), 5 not" in out
          and "5 of the tokenized genes were never detected in the corpus training cells" in out,
          "gene coverage report: 5 genes outside the vocabulary, 5 untrained")
    record = json.loads((eval_path / "terra_tokenizer_params.json").read_text())
    columns = json.loads((eval_path / "dataset_info.json").read_text())["features"]
    check(record["include_special_tokens"] is False and record["storage_format"] == "compact"
          and (record["n_neighs"], record["model_input_size"]) == (16, 8704) and "segment_lengths" in columns
          and not any(column.endswith("_value") for column in columns),
          "the evaluation data: compact 16 x 512 rows without special token columns")
    check_file = eval_path / CORPUS_EVAL_CHECK_FILE_NAME
    check_record = json.loads(check_file.read_text()) if check_file.exists() else {}
    check(check_record.get("record_md5") == file_md5(eval_path / "terra_tokenizer_params.json")
          and check_record.get("n_rows") == 600 and len(check_record.get("runs_checked", [])) == 3
          and eval_dataset_problem(eval_path, "corpus") is None,
          f"the passed check is recorded in {CORPUS_EVAL_CHECK_FILE_NAME} (md5 of the record, rows, runs)")

    # Refusals of the check
    check_args = [sys.executable, "check_corpus_eval_dataset.py", "--corpus_dataset_path", str(corpus_path),
                  "--token_dictionary_file_path", str(campaign["token_dictionary_path"]),
                  "--norm_factor_file_path", str(campaign["factors"]), "--artifact_folder_path",
                  str(campaign["artifact"])]
    label_files = campaign["LABEL_FILE_PATHS"].split()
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
          and eval_dataset_problem(eval_path, "corpus") is None,
          "a rerun only checks the existing dataset, which is ready again")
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
              and marker["eval_data_checks"] == "terra_tokenizer_record"
              and marker["eval_data_provenance_md5"] == file_md5(eval_path / "terra_tokenizer_params.json")
              and marker["batch_integration_metrics"] == "drop" and marker["eval_data_cells"] == "600"
              and marker["terra_code_version"] == "terra 3a620d7ae1f70525aafa596aab367f7648d053c0"
              for marker in markers),
          "the evaluation job evaluates the three runs on the held-out data (drop mode, record checked, its md5 "
          "recorded)")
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
    values = source_env(campaign["eval_env"], ["ARTIFACT_FOLDER_PATH", "EVAL_ARTIFACT_FOLDER_PATH", "EVAL_NAME",
                                               "LABEL_KEYS", "PLAN_FILE_PATH", "DATA_DIRECTORY_PATH",
                                               "EVAL_CORPUS_DATASET_PATH", "METATOKEN_MODES"])
    result = subprocess.run([sys.executable, "summarize_corpus_evaluation.py", "--artifact_folder_path",
                             values["ARTIFACT_FOLDER_PATH"], "--eval_artifact_folder_path",
                             values["EVAL_ARTIFACT_FOLDER_PATH"], "--eval_name", values["EVAL_NAME"], "--label_keys",
                             *values["LABEL_KEYS"].split(), "--plan_file_path", values["PLAN_FILE_PATH"],
                             "--data_directory_path", values["DATA_DIRECTORY_PATH"], "--eval_corpus_dataset_path",
                             values["EVAL_CORPUS_DATASET_PATH"], "--metatoken_modes",
                             *values["METATOKEN_MODES"].split()], capture_output=True, text=True, cwd=pipeline,
                            env=env)
    results = Path(values["EVAL_ARTIFACT_FOLDER_PATH"]) / "results"
    runs = pd.read_csv(results / "runs.csv") if (results / "runs.csv").exists() else pd.DataFrame()
    check(result.returncode == 0 and "evaluated: 3, not trained: 136" in result.stdout and len(runs) == 3 * 11
          and (results / "figures" / "ablation_sequence_length_drop.png").exists()
          and (results / "figures" / "ablation_metatoken_drop.png").exists(),
          f"the summary of the partial campaign: 3 runs x 11 rows, figures ({result.stdout.strip().splitlines()[-1]})")
    return {"campaign": campaign, "export": export, "rows": rows, "eval_path": eval_path, "env": eval_job_env,
            "record": record}


# ---- 3. the guard of evaluate_ablation_run.py

def test_guard(root: Path, e2e: dict):
    import evaluate_ablation_run as evaluation

    campaign, row = e2e["campaign"], e2e["rows"][0]
    model_folder = Path(row["run_folder_path"])
    model_config = yaml.safe_load(open(model_folder / "model_config.yaml"))
    eval_path = e2e["eval_path"]

    def arguments(dataset_path, allow_keep=False):
        return argparse.Namespace(eval_dataset_path=str(dataset_path), model_folder_path=str(model_folder),
                                  allow_keep_metatoken=allow_keep, eval_gene_set="all_genes",
                                  metatoken_modes=["drop", "keep"], label_keys=["region_type"],
                                  label_file_paths=["a.h5ad"], fp32_embeddings=False)

    def refused(dataset_path, modes, text, model=model_config, allow_keep=False):
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                evaluation.check_override_dataset(arguments(dataset_path, allow_keep), model, modes)
        except (ValueError, FileNotFoundError) as error:
            return text in str(error)
        return False

    with contextlib.redirect_stdout(io.StringIO()):
        checks = evaluation.check_override_dataset(arguments(eval_path), model_config, ["drop"])
    check(checks == ["terra_tokenizer_record"], "the guard accepts the matching corpus-layout dataset")

    def variant_dataset(name, record_changes=None, provenance=None, columns=None):
        dataset_path = root / "guard" / name
        dataset_path.mkdir(parents=True)
        if record_changes is not None:
            (dataset_path / "terra_tokenizer_params.json").write_text(json.dumps({**e2e["record"], **record_changes}))
        if provenance is not None:
            (dataset_path / "ablation_provenance.json").write_text(json.dumps(provenance))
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
        check(refused(variant_dataset(name, changes), ["drop"], text),
              f"the guard refuses a dataset with other {name} ({text})")
    check(refused(variant_dataset("unchecked"), ["drop"], "Refusing to evaluate"),
          "the guard refuses a dataset it cannot check (no record, no provenance)")
    check(refused(eval_path, ["drop", "keep"], "Refusing to keep the metatoken"),
          "keep mode is refused without special token columns")
    with_columns = variant_dataset("columns", {}, columns=["batch_value"])
    check(refused(with_columns, ["drop", "keep"], "--allow_keep_metatoken (not given)"),
          "keep mode is refused without --allow_keep_metatoken, also with the columns")
    with contextlib.redirect_stdout(io.StringIO()):
        checks = evaluation.check_override_dataset(arguments(with_columns, allow_keep=True), model_config,
                                                   ["drop", "keep"])
    check(checks == ["terra_tokenizer_record"], "keep mode with the dataset's own columns and --allow_keep_metatoken")

    # (ii) ablation_provenance.json of the evaluation data and the run's training data (mini-corpus rows)
    provenance = {"code_version": "terra 3a620d7", "tokenization": {"model_input_size": 704},
                  "token_dictionary_md5": "a", "norm_factor_md5": "b", "gcrd_constants": list(CORPUS_GCRD_CONSTANTS),
                  "silver_file_md5s": {"x.h5ad": "c"}}
    train_dataset = variant_dataset("train_minicorpus", provenance=provenance)
    mini_config = copy.deepcopy(model_config)
    mini_config["data"]["tokenized_data_folder_path"] = str(train_dataset)
    same = variant_dataset("eval_minicorpus", provenance={**provenance, "silver_file_md5s": {"lung.h5ad": "d"}})
    with contextlib.redirect_stdout(io.StringIO()):
        checks = evaluation.check_override_dataset(arguments(same), mini_config, ["drop"])
    check(checks == ["ablation_provenance"], "provenance check (ii): same tokenization, other silver files accepted")
    other = variant_dataset("eval_gcrd", provenance={**provenance, "gcrd_constants": None})
    check(refused(other, ["drop"], "gcrd_constants", model=mini_config), "provenance check (ii) refuses other gcrd constants")

    # The marker inputs: with the option the given path and the record's md5, without it as before
    checkpoint_args = argparse.Namespace(**{**vars(arguments(eval_path)), "metatoken_modes": ["drop"]})
    marker = evaluation.get_marker_inputs(checkpoint_args, {"region_type": "Unassigned"}, model_config)
    check(marker["eval_data_path"] == str(eval_path)
          and marker["eval_data_provenance_md5"] == file_md5(eval_path / "terra_tokenizer_params.json"),
          "with --eval_dataset_path: the given path and the md5 of its TERRA record")
    without = argparse.Namespace(**{**vars(checkpoint_args), "eval_dataset_path": None})
    own_config = copy.deepcopy(model_config)
    own_config["data"]["tokenized_data_folder_path"] = str(eval_path)
    marker = evaluation.get_marker_inputs(without, {"region_type": "Unassigned"}, own_config)
    check(marker["eval_data_path"] == str(eval_path) and marker["eval_data_provenance_md5"] == "none"
          and set(marker) == set(evaluation.MARKER_INPUT_KEYS) | {"eval_code_files", "checkpoint"},
          "without it: the training data and 'none' without ablation_provenance.json, as before")
    result = subprocess.run([sys.executable, "evaluate_ablation_run.py", "--model_folder_path", str(model_folder),
                             "--output_folder_path", str(root / "x"), "--dataset_name", "x", "--label_file_paths",
                             "a", "--label_keys", "k", "--unassigned_label", "u", "--eval_gene_set", "all_genes",
                             "--allow_keep_metatoken"], capture_output=True, text=True, cwd=HERE)
    check(result.returncode == 2 and "only applies with --eval_dataset_path" in result.stderr,
          "--allow_keep_metatoken without --eval_dataset_path is an error")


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
          and f"{eval_path}: not checked: no {CORPUS_EVAL_CHECK_FILE_NAME}" in out,
          "corpus-layout data with TERRA's record but without a passed check: the corpus rows wait")
    (eval_path / CORPUS_EVAL_CHECK_FILE_NAME).write_text(json.dumps({"record_md5": "0" * 32}))
    status, out = submit()
    check(status == 0 and "Nothing to submit" in out and "waiting for eval data: 5" in out
          and "was written for another terra_tokenizer_params.json" in out,
          "a check of an earlier tokenization does not count")
    (eval_path / CORPUS_EVAL_CHECK_FILE_NAME).write_text(json.dumps(
        {"record_md5": file_md5(eval_path / "terra_tokenizer_params.json")}))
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


# ---- 5. the summary

def test_summary(root: Path, corpus_config: Path):
    campaign = make_campaign(root, "summary", corpus_config, with_data=False, terra_src=None)
    eval_root = Path(campaign["EVAL_ARTIFACT_FOLDER_PATH"])
    expected_path = campaign["EVAL_CORPUS_DATASET_PATH"]
    Path(expected_path).mkdir(parents=True)
    (Path(expected_path) / "terra_tokenizer_params.json").write_text('{"model_input_size": 8704}')
    record_md5 = file_md5(Path(expected_path) / "terra_tokenizer_params.json")
    rng = np.random.default_rng(3)
    nmi = {}

    def evaluated(variant, replicate, eval_data_path=expected_path, skip=(), data_md5=record_md5):
        row = row_of(campaign, variant, replicate)
        Path(row["run_folder_path"]).mkdir(parents=True)
        (Path(row["run_folder_path"]) / "training_complete").write_text("trained\n")
        folder = eval_root / variant / row["run_id"]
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
        (folder / "evaluation_complete").write_text(f"modes: drop\neval_data_path: {eval_data_path}\ngpu: NVIDIA L40S\n"
                                                    f"eval_data_provenance_md5: {data_md5}\n"
                                                    f"embedding_precision: bf16\nbatch_integration_metrics: drop\n")
        return row

    base_rows = [evaluated("base", 1), evaluated("base", 2)]
    mask_row = evaluated("08_mask", 1)
    other = evaluated("03_mask", 1, eval_data_path="/elsewhere/old.dataset")
    retokenized = evaluated("07_mask", 1, data_md5="0" * 32)
    incomplete = evaluated("04_mask", 1, skip=("statistics",))
    pending = row_of(campaign, "05_mask")
    Path(pending["run_folder_path"]).mkdir(parents=True)
    (Path(pending["run_folder_path"]) / "training_complete").write_text("trained\n")
    values = source_env(campaign["eval_env"], ["ARTIFACT_FOLDER_PATH", "DATA_DIRECTORY_PATH", "PLAN_FILE_PATH"])
    result = subprocess.run([sys.executable, "summarize_corpus_evaluation.py", "--artifact_folder_path",
                             values["ARTIFACT_FOLDER_PATH"], "--eval_artifact_folder_path", str(eval_root),
                             "--eval_name", EVAL_NAME, "--label_keys", "region_type", "--plan_file_path",
                             values["PLAN_FILE_PATH"], "--data_directory_path", values["DATA_DIRECTORY_PATH"],
                             "--eval_corpus_dataset_path", expected_path], capture_output=True, text=True, cwd=HERE,
                            env={**os.environ, "PYTHONWARNINGS": "ignore"})
    out = result.stdout + result.stderr
    if result.returncode != 0:
        raise RuntimeError(out[-3000:])
    results = eval_root / "results"
    runs = pd.read_csv(results / "runs.csv")
    variants = pd.read_csv(results / "variants.csv")
    status = pd.read_csv(results / "run_status.csv")
    check("evaluated: 3, not trained: 132, not evaluated: 1, evaluated on other data: 2, incomplete outputs: 1" in out
          and f"{int(other['index']):>4} {other['run_id']}: evaluation_complete records /elsewhere/old.dataset" in out
          and f"{int(retokenized['index']):>4} {retokenized['run_id']}: {expected_path} was tokenized again" in out
          and f"{int(incomplete['index']):>4} {incomplete['run_id']}: drop:" in out
          and f"{int(pending['index']):>4} {pending['run_id']}" in out
          and out.count(" base_rep3_") == 1,
          "the statuses are counted and every row left out is listed")
    check(len(runs) == 3 * 11 and set(runs["run_id"]) == {row["run_id"] for row in base_rows + [mask_row]}
          and len(status) == 139, "runs.csv: the 3 evaluated runs x (9 resolutions, mean, best)")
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
          and (results / "variants_overview.csv").exists(),
          "per resolution, collapse flags as shares, the masking-ratio figure")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus_config", required=True)
    parser.add_argument("--scratch", default=None)
    parser.add_argument("--skip_end_to_end", action="store_true",
                        help="Skip sections 2 and 3 (no TERRA, torch or wandb needed).")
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
    test_submit(root, corpus_config)
    test_summary(root, corpus_config)
    print(f"\nAll {N_PASS} checks passed.")


if __name__ == "__main__":
    main()
