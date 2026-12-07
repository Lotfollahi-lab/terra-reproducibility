"""
Offline end-to-end test of the mini-corpus of the corpus ablation campaign on synthetic data, with the pinned TERRA
code (first on PYTHONPATH) and its environment:
1. synthetic silver sections of two corpus datasets (raw counts with stored zeros, a filter_pass column, extra obs,
   obsm and layer entries) and their norm factors (gcrd columns with the corpus constants);
2. a compact "corpus" tokenized from them with the corpus settings (16 neighbours, shifted_log, tie_break_mean,
   pad_empty_neighbors, eliminate_stored_zeros, compact rows) and a section-stratified subset split with its
   composition table, in TERRA's split format;
3. build_minicorpus.py (CLI, 2 processes): section files, index table, build record, factor copy, mini-corpus plan;
   reruns and refusals; a section stored in two silver files (dataset 300 in dsC-S1_1p and dsC-S2_1p, both batch0, as
   xho47 in the corpus) gives one mini-corpus file per source file, and split_section_by_file refuses repeated cell
   ids, a wrong cell total and index cells outside the files;
4. tokenize_dataset.py (CLI) on the mini-corpus for 6 of its 22 tokenizations (sparse and dense ranking paths, factor
   and gcrd normalizations with the corpus gcrd constants, Seurat v3, Pearson residuals, cell-neighborhood);
5. write_minicorpus_index_splits.py and check_minicorpus.py (the shifted_log rows equal the corpus rows read at
   10 x 64, every index cell);
6. TERRA's prepare_dataset on a mini-corpus config of generate_corpus_ablation_runs.py (the index rows only) and
   reconcile_tokenizer_params (the configs match the tokenized datasets);
7. file statistics (with a TERRA that has terra.tokenizers.file_statistics, e.g. the export of
   exp/minicorpus-file-statistics; skipped otherwise): compute_minicorpus_file_statistics.py on the mini-corpus (the
   statistics of every file's full source file, the split section's two source files among them; the record and its
   metadata; rerun, incomplete folder, other inputs) and on full sections (mode sections, as the xhs1022 evaluation
   set), a LOESS fit that fails on a source file; file_statistics_datasets.py and the removal one-liner of
   FARM_minicorpus.md (run as written, with an env file of the test data and a fake bjobs, with and without pipefail)
   remove exactly the stale datasets and their index splits, and refuse while a tokenization job is unfinished, bjobs
   fails, or a training row of these datasets has a run folder or is queued; tokenize_dataset.py makes the 6 Seurat
   v3 / Pearson residual tokenizations with the statistics (provenance and TERRA record; skipping and refusals); the
   index cells' mini-corpus rows equal their rows in a tokenization of the full sections (tokens, coordinates and
   special values exactly, values up to float rounding), which with the statistics of the sections equals one without
   them; the other datasets and splits are unchanged; the index splits and the run configs of the 18 rows (TERRA's
   reconcile_tokenizer_params and prepare_dataset; with --pinned_terra_src also with the campaign's pinned TERRA);
   submit_tokenization.sh, tokenize_dataset.lsf and compute_minicorpus_file_statistics.lsf with the file statistics
   env files (fake bsub and venv; refused for an export of another commit), and with --terra_repo setup_code.sh with a
   file statistics env file;
8. undetected genes: the build refuses NaN factors, --fill_undetected_factors fills them, and the generator's
   --minicorpus_norm_factor_file_path changes only the mini-corpus rows;
plus the derived plans (the mini-corpus plan, the plan of its 6 file statistics tokenizations), the factor columns, the
tie classification of the check, the env files, bash -n of the shell scripts and Python 3.10 syntax.

Usage (about 5 minutes; the file statistics export first on PYTHONPATH, optionally the campaign's pinned TERRA and a
TERRA git checkout that holds both commits):
```bash
PYTHONPATH=/nfs/team361/sb75/terra_corpus_ablation_stats/src python test_minicorpus.py [--scratch DIR] \
    [--pinned_terra_src /nfs/team361/sb75/terra_corpus_ablation/src] [--terra_repo /nfs/team361/sb75/terra]
```
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import io
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ablation_utils import file_md5, get_runs, get_tokenized_dataset_path, load_plan  # noqa: E402
from build_minicorpus import composition_file_path_of, needed_factor_columns, split_section_by_file  # noqa: E402
from check_minicorpus import MAX_ROUNDING_ULP, compare, ulp_distance  # noqa: E402
from compute_minicorpus_file_statistics import seurat_loess_span  # noqa: E402
from diagnose_minicorpus_values import example_cell_ids  # noqa: E402
from corpus_ablation_utils import (CORPUS_GCRD_CONSTANTS, FILE_STATISTICS_PROVENANCE_KEY,  # noqa: E402
                                   FILE_STATISTICS_RECORD_FILE_NAME, MINICORPUS_INDEX_COLUMN,
                                   MINICORPUS_INDEX_FILE_NAME, MINICORPUS_PROVENANCE_FILE_NAME, file_statistics_plan,
                                   file_statistics_provenance, index_split_path, minicorpus_dataset_path,
                                   minicorpus_plan, minicorpus_tokenizations, uses_file_statistics,
                                   write_file_statistics_plan, write_minicorpus_plan)

N_PASS = 0
N_GENES = 140
CORPUS_NAME = "hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_16_8704"
MINICORPUS_NAME = "hst_corpus_110m_train_sub0p1pct_knn10"
SPLIT_NAME = f"{CORPUS_NAME}_precomputed_split_train_sub0p1pct.pkl"
# Sections: (dataset folder, dataset id, batch, cells, panel genes, held out)
SECTIONS = [("dsA_1p", 100, "batch0", 420, range(0, 100), False),
            ("dsA_1p", 100, "batch1", 260, range(0, 100), False),
            ("dsB_1p", 200, "batch0", 310, list(range(30, 129)) + [139], False),
            ("dsB_1p", 200, "batch1", 120, list(range(30, 129)) + [139], True),
            # One section in two silver files (both uns batch0, cell ids unique across them), as xho47 S1/S2
            ("dsC-S1_1p", 300, "batch0", 150, range(0, 100), False),
            ("dsC-S2_1p", 300, "batch0", 130, range(0, 100), False)]
CELL_ID_OFFSETS = {"dsC-S2_1p": 1000}
SPLIT_FOLDERS = ["dsC-S1_1p", "dsC-S2_1p"]
TESTED_TOKENIZATIONS = ["shifted_log", "mean", "gene_corrected_read_depth_mean", "seurat",
                        "pearson_residuals_no_norm_rank", "cell_neigh"]
# The tokenizations of the mini-corpus plan that normalize with file statistics (Seurat v3, Pearson residuals), their
# indices in the mini-corpus plan, and the manifest rows of their 18 runs (FARM_minicorpus.md section 10)
FILE_STATISTICS_TOKENIZATIONS = ["seurat_no_norm_rank", "pearson_residuals_no_norm_rank", "seurat", "pearson_residuals",
                                 "no_norm_seurat_rank", "no_norm_pearson_residuals_rank"]
FILE_STATISTICS_PLAN_INDICES = [9, 10, 15, 16, 21, 22]
FILE_STATISTICS_ROWS = [78, 79, 84, 85, 90, 91, 102, 103, 108, 109, 114, 115, 126, 127, 132, 133, 138, 139]
EVAL_NAME = "xhs1022_heldout36"
# The prefix of the runbook's commands run from the export of this folder
RUNBOOK_PREFIX = ("cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd "
                  "/nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && ")
ENV_KEYS = ["EXPERIMENT_TAG", "DATASET_NAME", "DATA_DIRECTORY_PATH", "PLAN_FILE_PATH", "MINICORPUS_PLAN_FILE_PATH",
            "CODE_PATH", "TERRA_COMMIT", "FILE_STATISTICS_FOLDER_PATH", "FILE_STATISTICS_MODE", "ARTIFACT_FOLDER_PATH",
            "ENV_PATH", "NORM_FACTOR_FILE_PATH", "TOKEN_DICTIONARY_FILE_PATH", "GCRD_CONSTANTS", "EVAL_GENE_SET",
            "SILVER_FILE_PATHS", "MINICORPUS_NAME", "CAMPAIGN_ARTIFACT_FOLDER_PATH", "CAMPAIGN_EXPERIMENT_TAG"]


def check(condition, message):
    global N_PASS
    if not condition:
        raise AssertionError(message)
    N_PASS += 1
    print(f"PASS {message}", flush=True)


def run(command, env=None):
    result = subprocess.run([sys.executable, *command], capture_output=True, text=True, cwd=HERE,
                            env={**os.environ, "PYTHONWARNINGS": "ignore", **(env or {})})
    return result.returncode, result.stdout + result.stderr


# ---- synthetic inputs

def make_silver(root: Path) -> dict:
    """Silver files of the sections; returns the token dictionary path and the corpus norm factor path."""
    import anndata as ad
    import scipy.sparse as sp

    data = root / "DATASETS"
    (data / "tokenizer").mkdir(parents=True)
    genes = [f"ENSG{i:011d}" for i in range(N_GENES)]
    token_dict = {"<pad>": 0, "<mask>": 1, "<cls>": 2, "spt_batch": 3, "spt_gene_panel": 4, "spt_assay": 5,
                  "spt_species": 6, "spt_tissue": 7, **{gene: 8 + i for i, gene in enumerate(genes)}}
    for key in ["spv_xenium", "spv_homo_sapiens", "spv_lung", "spv_gene_panel100"] + [
            f"spv_{d}_batch{k}" for d in (100, 200, 300) for k in range(4)]:
        token_dict[key] = len(token_dict)
    token_dictionary_path = data / "tokenizer" / "token_dictionary_homo_sapiens.pkl"
    token_dictionary_path.write_bytes(pickle.dumps(token_dict))
    rng = np.random.default_rng(0)
    rates = np.exp(rng.normal(0.3, 1.0, N_GENES))
    rates[139] = 0.0  # never detected
    sums, nonzero_sums, gcrd_sums, gcrd_nonzero_sums = (np.zeros(N_GENES) for _ in range(4))
    n_probing, n_nonzero = np.zeros(N_GENES), np.zeros(N_GENES)
    for folder, dataset_id, batch, n_cells, panel, held_out in SECTIONS:
        panel = list(panel)
        counts = rng.poisson(rates[panel], (n_cells, len(panel))).astype(np.int64)
        for row in range(n_cells):  # at least 10 detected genes
            if (counts[row] > 0).sum() < 10:
                counts[row, rng.choice(len(panel) - 1, 10, replace=False)] += 1
        x = sp.csr_matrix(counts)
        # A few explicit stored zeros
        x = sp.csr_matrix((np.concatenate([x.data, np.zeros(5, dtype=np.int64)]),
                           (np.concatenate([np.repeat(np.arange(n_cells), np.diff(x.indptr)), np.arange(5)]),
                            np.concatenate([x.indices, [len(panel) - 1] * 5]))), shape=x.shape)
        x.sum_duplicates()
        offset = CELL_ID_OFFSETS.get(folder, 0)
        obs = pd.DataFrame({"cell_id": [f"{dataset_id}_{batch}_{offset + i}" for i in range(n_cells)],
                            "cell_type": pd.Categorical(rng.choice(["a", "b", "c"], n_cells))},
                           index=[f"c{i}" for i in range(n_cells)])
        if folder in ("dsA_1p", "dsC-S2_1p"):
            obs["filter_pass"] = (rng.random(n_cells) > 0.05).astype(int)
        adata = ad.AnnData(X=x, obs=obs, var=pd.DataFrame({"ensembl_id": [genes[g] for g in panel]},
                                                          index=[f"gene{g}" for g in panel]),
                           obsm={"spatial": rng.uniform(0, 1000, (n_cells, 2)).astype(np.float32),
                                 "X_extra": rng.normal(size=(n_cells, 3))},
                           layers={"counts": x.copy()},
                           uns={"dataset_id": dataset_id, "batch": batch, "assay": "xenium",
                                "species": "homo_sapiens", "tissue": "lung", "condition": {"note": "synthetic"}})
        (data / "silver" / folder).mkdir(parents=True, exist_ok=True)
        adata.write_h5ad(data / "silver" / folder / f"{folder}_{batch}.h5ad")
        if not held_out:  # factor statistics of the training sections, as compute_cohort_norm_factors.py
            dense = counts.astype(float)
            target = CORPUS_GCRD_CONSTANTS[0] + len(panel) * CORPUS_GCRD_CONSTANTS[1]
            gcrd = dense / dense.sum(axis=1, keepdims=True) * target
            sums[panel] += dense.sum(axis=0)
            nonzero_sums[panel] += dense.sum(axis=0)
            gcrd_sums[panel] += gcrd.sum(axis=0)
            gcrd_nonzero_sums[panel] += gcrd.sum(axis=0)
            n_probing[panel] += n_cells
            n_nonzero[panel] += (dense > 0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        factors = pd.DataFrame({"gene_id": genes, "nonzero_mean": nonzero_sums / n_nonzero, "mean": sums / n_probing,
                                "gene_corrected_read_depth_nonzero_mean": gcrd_nonzero_sums / n_nonzero,
                                "gene_corrected_read_depth_mean": gcrd_sums / n_probing, "n_cells": n_probing,
                                "n_nonzero_cells": n_nonzero, "probing_cell_mean": sums / n_probing,
                                "n_probing_cells": n_probing})
    detected = factors["n_nonzero_cells"] > 0
    factors["tie_break_mean"] = np.where(detected, factors["probing_cell_mean"],
                                         factors.loc[detected, "probing_cell_mean"].max() + 1)
    # Gene 139 is never detected (compute_cohort_norm_factors.py: NaN, its batches have weight 0): a finite placeholder
    # here, as if other training data detected it (the fill test sets NaN)
    for column in ["nonzero_mean", "mean", "gene_corrected_read_depth_nonzero_mean", "gene_corrected_read_depth_mean"]:
        factors.loc[~detected, column] = 2.0
    norm_factor_path = root / "artifacts" / "hst_corpus_110m_train_norm_factors.csv"
    norm_factor_path.parent.mkdir(parents=True)
    factors.to_csv(norm_factor_path, index=False)
    names = root / "hst_corpus_110m_dataset_names.txt"
    names.write_text("dsA_1p\ndsB_1p\ndsC-S1_1p\ndsC-S2_1p\n")
    return {"data": data, "token_dictionary": token_dictionary_path, "norm_factors": norm_factor_path, "names": names}


def make_corpus(paths: dict) -> dict:
    """The compact corpus of the synthetic datasets (corpus tokenizer settings) and a subset split of its training
    rows with the composition table."""
    import datasets
    from terra.datasets.utils import _batch_ids_from_cell_ids, save_precomputed_split
    from terra.tokenizers import CellGraphTokenizer

    data = paths["data"]
    gold = data / "gold" / "cell-graph-tokenizer"
    parts = []
    for folder in ["dsA_1p", "dsB_1p", *SPLIT_FOLDERS]:
        tokenizer = CellGraphTokenizer(
            nproc=1, processing_mode="sequential", model_input_size=17 * 96, include_zero_expr_genes=False,
            n_neighs=16, radius=None, delaunay=False, rank_cell_norm_method=None, rank_gene_norm_method=None,
            rank_count_norm_method=None, count_cell_norm_method=None, count_gene_norm_method=None,
            count_count_norm_method="shifted_log", norm_factor_file_path=str(paths["norm_factors"]),
            token_dictionary_file_path=str(paths["token_dictionary"]), stable_rank_ties=True,
            rank_tie_break_norm_factor="tie_break_mean", pad_empty_neighbors=True, eliminate_stored_zeros=True,
            storage_format="compact")
        with contextlib.redirect_stderr(io.StringIO()):
            tokenizer.tokenize_data(input_directory=data / "silver" / folder, output_directory=gold / folder,
                                    output_file_prefix=f"{folder}_part", use_generator=True,
                                    cache_directory_path=data / "cache" / folder, num_shards=1)
        parts.append(gold / folder / f"{folder}_part.dataset")
    corpus_path = gold / "hst_corpus_110m" / f"{CORPUS_NAME}.dataset"
    corpus = datasets.concatenate_datasets([datasets.load_from_disk(str(part)) for part in parts])
    corpus.save_to_disk(str(corpus_path), num_shards=2)
    shutil.copy(parts[0] / "terra_tokenizer_params.json", corpus_path / "terra_tokenizer_params.json")
    corpus = datasets.load_from_disk(str(corpus_path))
    sections = _batch_ids_from_cell_ids(np.asarray(corpus["cell_id"], dtype=str))
    rng = np.random.default_rng(1)
    rows, table = [], []
    for section in ["100_batch0", "100_batch1", "200_batch0", "300_batch0"]:  # 200_batch1 is held out
        section_rows = np.flatnonzero(sections == section)
        n = max(1, round((0.06 if section == "300_batch0" else 0.03) * len(section_rows)))
        rows += sorted(rng.choice(section_rows, n, replace=False).tolist())
        table.append((section, len(section_rows), n))
    rows = sorted(rows)
    split_path = data / "tokenizer" / SPLIT_NAME
    save_precomputed_split(corpus, rows, str(split_path), excluded_batch_ids=["200_batch1"])
    composition_path = composition_file_path_of(split_path)
    composition_path.write_text("# synthetic\nsection\tdataset_id\tN_parent\tn\n"
                                + "".join(f"{s}\t{s.split('_')[0]}\t{N}\t{n}\n" for s, N, n in table))
    return {"corpus": corpus_path, "split": split_path, "n_index": len(rows), "composition": composition_path}


def build_command(paths: dict, root: Path, *extra) -> list:
    return ["build_minicorpus.py", "--corpus_dataset_path", str(paths["corpus"]),
            "--subset_split_file_path", str(paths["split"]), "--silver_directory_path", str(paths["data"] / "silver"),
            "--corpus_dataset_names_file_path", str(paths["names"]), "--minicorpus_name", MINICORPUS_NAME,
            "--token_dictionary_file_path", str(paths["token_dictionary"]),
            "--norm_factor_file_path", str(paths["norm_factors"]),
            "--minicorpus_norm_factor_file_path", str(paths["norm_copy"]),
            "--plan_file_path", str(HERE / "ablation_plan.yaml"), "--minicorpus_plan_file_path", str(paths["mini_plan"]),
            "--workers", "2", *extra]


# ---- tests

def test_units():
    tokenizations, variants = load_plan(HERE / "ablation_plan.yaml")
    plan = minicorpus_plan(yaml.safe_load(open(HERE / "ablation_plan.yaml")))
    check(len(plan["tokenizations"]) == 22 and len(plan["variants"]) == 24
          and "base" not in plan["tokenizations"] and "cell_neigh" in plan["tokenizations"]
          and plan["tokenizer_options"]["rank_tie_break_norm_factor"] == "tie_break_mean",
          "mini-corpus plan: the 22 tokenizations and 24 variants the corpus does not hold, corpus tie-break")
    runs = [run for run in get_runs(variants) if run["variant"] in plan["variants"]]
    check(len(runs) == 72, "the mini-corpus plan's variants are the 72 mini-corpus runs")
    check(needed_factor_columns(minicorpus_tokenizations({name: tokenizations[name] for name in plan["tokenizations"]}))
          == ["gene_corrected_read_depth_mean", "gene_corrected_read_depth_nonzero_mean", "mean", "nonzero_mean",
              "tie_break_mean"], "factor columns the mini-corpus tokenizations read")
    check(composition_file_path_of(Path("/t/X_precomputed_split_train_sub0p1pct.pkl"))
          == Path("/t/X_subsample_train_sub0p1pct_composition.tsv"), "composition table next to the subset split")
    seg = 4
    row = {"gene_tokens": list(range(1, 3 * seg + 1)), "gene_expr": [1.0] * (3 * seg),
           "rel_x_coord": [0.0, 1.0, 2.0], "rel_y_coord": [0.0, 0.0, 0.0], "batch_value": 3}
    tied = dict(row, gene_tokens=list(range(1, 2 * seg + 1)) + [99] * seg, rel_x_coord=[0.0, 1.0, 0.0],
                rel_y_coord=[0.0, 0.0, 2.0])
    far = dict(tied, rel_y_coord=[0.0, 0.0, 3.0])
    check(compare(row, row, 3, seg) == "equal" and compare(row, tied, 3, seg) == "tie"
          and compare(row, far, 3, seg) == "neighbour segment 2"
          and compare(row, dict(row, batch_value=4), 3, seg) == "special value batch_value"
          and compare(row, dict(row, gene_expr=[1.0] * seg + [2.0] * (2 * seg)), 3, seg) == "values of segment 1",
          "check: equal rows, equidistant neighbours (tie), other neighbours, special values, values")
    up = [np.float32(1.0)]
    for _ in range(3):
        up.append(np.nextafter(up[-1], np.float32(2.0)))
    one_ulp, three_ulp = float(up[1]), float(up[3])
    check(MAX_ROUNDING_ULP == 2
          and compare(row, dict(row, gene_expr=[1.0] * seg + [one_ulp] + [1.0] * (2 * seg - 1)), 3, seg) == "rounding"
          and compare(dict(row, gene_expr=[one_ulp] + [1.0] * (3 * seg - 1)), row, 3, seg) == "rounding"
          and compare(row, dict(row, gene_expr=[1.0] * seg + [three_ulp] + [1.0] * (2 * seg - 1)), 3, seg)
          == "values of segment 1"
          and compare(row, dict(far, gene_expr=[1.0] * seg + [one_ulp] + [1.0] * (2 * seg - 1)), 3, seg)
          == "neighbour segment 2",
          "check: values of the same cells within 2 float32 ULP (log1p on another CPU) are rounding; larger "
          "differences and other neighbours still fail")
    check(ulp_distance([0.0, 1.0, -1.0, 2.5], [-0.0, one_ulp, float(np.nextafter(np.float32(-1.0), np.float32(-2.0))),
                                               2.5]).tolist() == [0, 1, 1, 0],
          "ulp_distance: +0/-0 equal, adjacent floats 1 apart on both signs")
    log_path = Path(tempfile.mkdtemp(prefix="test_minicorpus_log_")) / "minicorpus_splits_1.out"
    log_path.write_text("Index splits written: 22\nMini-corpus shifted_log vs corpus at 11 x 64: {'equal': 5, "
                        "'values of segment 2': 1, 'tie': 1}; examples {'equal': ['a'], 'values of segment 2': "
                        "['100_batch0_7'], 'tie': ['b']}\nFAIL: 1 index cells differ\n")
    check(example_cell_ids(log_path) == ["100_batch0_7"],
          "diagnose_minicorpus_values.py: the example cells of the 'values of segment' outcomes of the check's log")
    for name in ["build_minicorpus.py", "write_minicorpus_index_splits.py", "check_minicorpus.py",
                 "diagnose_minicorpus_values.py",
                 "corpus_ablation_utils.py", "generate_corpus_ablation_runs.py", "tokenize_dataset.py",
                 "compute_minicorpus_file_statistics.py", "file_statistics_datasets.py", "test_minicorpus.py"]:
        ast.parse((HERE / name).read_text(), feature_version=(3, 10))
    check(True, "Python 3.10 syntax of the mini-corpus scripts")
    values = {}
    for name in ["corpus_sub0p1pct", "minicorpus_sub0p1pct"]:
        output = subprocess.run(["bash", "-c", f'source "{HERE}/datasets/{name}.env" && printf "%s\\n" '
                                 '"$DATA_DIRECTORY_PATH" "$CODE_PATH" "$ENV_PATH" "$TOKEN_DICTIONARY_FILE_PATH" '
                                 '"$SUBSET_SPLIT_FILE_PATH" "${MINICORPUS_NAME:-$DATASET_NAME}" '
                                 '"${CORPUS_NORM_FACTOR_FILE_PATH:-$NORM_FACTOR_FILE_PATH}" '
                                 '"${SOURCE_PLAN_FILE_PATH:-$PLAN_FILE_PATH}"'],
                                capture_output=True, text=True, check=True).stdout
        values[name] = output.splitlines()
    gcrd = subprocess.run(["bash", "-c", f'source "{HERE}/datasets/minicorpus_sub0p1pct.env" && echo $GCRD_CONSTANTS'],
                          capture_output=True, text=True, check=True).stdout.split()
    check(values["corpus_sub0p1pct"] == values["minicorpus_sub0p1pct"]
          and tuple(map(float, gcrd)) == CORPUS_GCRD_CONSTANTS,
          "the mini-corpus env file has the campaign's data, code, factors and plan, and the corpus gcrd constants")
    test_file_statistics_units()


def env_values(env_file_path: Path | str, keys=ENV_KEYS, env=None) -> tuple[int, dict, str]:
    """Exit status, the values of `keys` (empty if unset) and stderr of an env file sourced under set -euo pipefail."""
    script = (f'set -euo pipefail; source "{env_file_path}"; printf "%s\\n" '
              + " ".join(f'"${{{key}:-}}"' for key in keys))
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env)
    return out.returncode, dict(zip(keys, out.stdout.split("\n"))), out.stderr


def test_file_statistics_units():
    """The plan of the file statistics tokenizations, their LOESS span, the file statistics env files and the shell
    scripts (no TERRA needed)."""
    with open(HERE / "ablation_plan.yaml") as file:
        mini = minicorpus_plan(yaml.safe_load(file))
    stats = file_statistics_plan(mini)
    check(list(stats["tokenizations"]) == FILE_STATISTICS_TOKENIZATIONS
          and [list(mini["tokenizations"]).index(name) + 1 for name in stats["tokenizations"]]
          == FILE_STATISTICS_PLAN_INDICES
          and sorted(stats["variants"]) == sorted(FILE_STATISTICS_TOKENIZATIONS)
          and all(variant["tokenization"] == name for name, variant in stats["variants"].items())
          and stats["tokenizer_options"] == mini["tokenizer_options"]
          and stats["training_options"] == mini["training_options"]
          and [name for name, spec in mini["tokenizations"].items()
               if uses_file_statistics(spec)] == FILE_STATISTICS_TOKENIZATIONS,
          "file statistics plan: the 6 Seurat v3 / Pearson residual tokenizations of the mini-corpus plan (indices 9, "
          "10, 15, 16, 21, 22) and their variants, with the plan's options")
    folder = Path(tempfile.mkdtemp(prefix="test_minicorpus_plans_"))
    write_minicorpus_plan(HERE / "ablation_plan.yaml", folder / "mini.yaml")
    write_file_statistics_plan(folder / "mini.yaml", folder / "stats.yaml")
    before = (folder / "stats.yaml").stat()
    write_file_statistics_plan(folder / "mini.yaml", folder / "stats.yaml")
    after = (folder / "stats.yaml").stat()
    mini_tokenizations, _ = load_plan(folder / "mini.yaml")
    stats_tokenizations, stats_variants = load_plan(folder / "stats.yaml")
    check(list(stats_tokenizations) == FILE_STATISTICS_TOKENIZATIONS and len(stats_variants) == 6
          and all(get_tokenized_dataset_path(stats_tokenizations[name], "/D", MINICORPUS_NAME)
                  == get_tokenized_dataset_path(mini_tokenizations[name], "/D", MINICORPUS_NAME)
                  for name in stats_tokenizations)
          and (before.st_ino, before.st_mtime_ns) == (after.st_ino, after.st_mtime_ns)
          and sorted(path.name for path in folder.iterdir()) == ["mini.yaml", "stats.yaml"],
          "the written file statistics plan names the datasets as the mini-corpus plan; an equal plan is not rewritten")
    check(seurat_loess_span(stats_tokenizations) == 0.3 and seurat_loess_span(
        {name: mini_tokenizations[name] for name in ["shifted_log", "pearson_residuals"]}) is None,
          "LOESS span of the plan's Seurat v3 tokenizations: 0.3 (none without Seurat v3)")
    for changed, text in [({"seurat": 0.5}, "different LOESS spans"), ({"no_norm_seurat_rank": None}, "state no")]:
        tokenizations = {name: dict(tokenization) for name, tokenization in stats_tokenizations.items()}
        for name, span in changed.items():
            tokenizations[name]["seurat_loess_span"] = span
        try:
            seurat_loess_span(tokenizations)
        except ValueError as error:
            check(text in str(error), f"seurat_loess_span refuses {changed}")
        else:
            raise AssertionError(f"seurat_loess_span accepted {changed}")
    without = dict(mini, tokenizations={"shifted_log": mini["tokenizations"]["shifted_log"]},
                   variants={"shifted_log": mini["variants"]["shifted_log"]})
    (folder / "without.yaml").write_text(yaml.safe_dump(without, sort_keys=False))
    try:
        write_file_statistics_plan(folder / "without.yaml", folder / "none.yaml")
    except ValueError as error:
        check("has no tokenization with a seurat_v3" in str(error) and not (folder / "none.yaml").exists(),
              "a plan without file statistics tokenizations gives no file statistics plan")
    else:
        raise AssertionError("write_file_statistics_plan accepted a plan without file statistics tokenizations")

    # The file statistics env files: the mini-corpus / evaluation set values with the plan, the TERRA export, the
    # statistics folder and job names of their own
    datasets = HERE / "datasets"
    statuses, values = {}, {}
    for name in ["corpus_sub0p1pct", "minicorpus_sub0p1pct", "xhs1022_eval_minicorpus",
                 "minicorpus_sub0p1pct_file_statistics", "xhs1022_eval_minicorpus_file_statistics"]:
        statuses[name], values[name], _ = env_values(datasets / f"{name}.env")
    mini_env, mini_stats = values["minicorpus_sub0p1pct"], values["minicorpus_sub0p1pct_file_statistics"]
    eval_env, eval_stats = values["xhs1022_eval_minicorpus"], values["xhs1022_eval_minicorpus_file_statistics"]
    campaign = values["corpus_sub0p1pct"]
    same = ["DATASET_NAME", "DATA_DIRECTORY_PATH", "ARTIFACT_FOLDER_PATH", "ENV_PATH", "NORM_FACTOR_FILE_PATH",
            "TOKEN_DICTIONARY_FILE_PATH", "GCRD_CONSTANTS", "EVAL_GENE_SET", "SILVER_FILE_PATHS", "MINICORPUS_NAME"]
    check(set(statuses.values()) == {0}
          and all(mini_stats[key] == mini_env[key] for key in same)
          and all(eval_stats[key] == eval_env[key] for key in same)
          and mini_stats["MINICORPUS_PLAN_FILE_PATH"] == mini_env["PLAN_FILE_PATH"]
          == eval_stats["MINICORPUS_PLAN_FILE_PATH"] == eval_env["PLAN_FILE_PATH"]
          and mini_stats["PLAN_FILE_PATH"] == eval_stats["PLAN_FILE_PATH"]
          == f"{mini_env['ARTIFACT_FOLDER_PATH']}/minicorpus_file_statistics_plan.yaml"
          and mini_stats["FILE_STATISTICS_FOLDER_PATH"]
          == f"{mini_env['DATA_DIRECTORY_PATH']}/silver/{mini_env['DATASET_NAME']}_file_statistics"
          and eval_stats["FILE_STATISTICS_FOLDER_PATH"]
          == f"{eval_env['DATA_DIRECTORY_PATH']}/silver/{EVAL_NAME}_file_statistics"
          and (mini_stats["FILE_STATISTICS_MODE"], eval_stats["FILE_STATISTICS_MODE"]) == ("minicorpus", "sections")
          and mini_stats["CODE_PATH"] == eval_stats["CODE_PATH"] != campaign["CODE_PATH"]
          and campaign["CODE_PATH"] == mini_env["CODE_PATH"] == eval_env["CODE_PATH"]
          and re.fullmatch(r"[0-9a-f]{40}", mini_stats["TERRA_COMMIT"]) is not None
          and mini_stats["TERRA_COMMIT"] == eval_stats["TERRA_COMMIT"] != campaign["TERRA_COMMIT"]
          and len({campaign["EXPERIMENT_TAG"], mini_env["EXPERIMENT_TAG"], eval_env["EXPERIMENT_TAG"],
                   mini_stats["EXPERIMENT_TAG"], eval_stats["EXPERIMENT_TAG"]}) == 5
          and mini_stats["CAMPAIGN_ARTIFACT_FOLDER_PATH"] == campaign["ARTIFACT_FOLDER_PATH"]
          and mini_stats["CAMPAIGN_EXPERIMENT_TAG"] == campaign["EXPERIMENT_TAG"]
          and not mini_env["FILE_STATISTICS_FOLDER_PATH"] and not eval_env["FILE_STATISTICS_FOLDER_PATH"],
          "the file statistics env files source cleanly under set -euo pipefail: the mini-corpus resp. evaluation set "
          "values, the plan of the 6 tokenizations (one for both), their statistics folders and modes, the TERRA "
          "export of its own (not the campaign's code), job names of their own, the campaign's folder and tag")
    text = (HERE / "FARM_minicorpus.md").read_text()
    removal = [line for line in text.splitlines() if "file_statistics_datasets.py" in line and "--remove_stale" in line]
    guard = re.search(r"for N in ([^;]+); do bjobs -o stat -noheader -J \"\$N\*\" 2>&1 \|\| true; done; \} \| "
                      r"grep -q -v -E \"\^\(DONE\|EXIT\)\$\|is not found\|No unfinished job\|\^\$\"; then",
                      removal[0]) if removal else None
    check(len(removal) == 1 and guard is not None
          and sorted(guard.group(1).split()) == sorted([f"{tag}_tokenize" for tag in [
              mini_env["EXPERIMENT_TAG"], eval_env["EXPERIMENT_TAG"], mini_stats["EXPERIMENT_TAG"],
              eval_stats["EXPERIMENT_TAG"]]] + ["minicorpus_splits"])
          and ",".join(map(str, FILE_STATISTICS_ROWS)) in text,
          "FARM_minicorpus.md: one removal line, guarded (bjobs, fail-closed) by the tokenization jobs of all 4 "
          "tokenization tags and the index split job; the 18 rows")
    shell_files = ["setup_code.sh", "submit_tokenization.sh", "tokenize_dataset.lsf",
                   "compute_minicorpus_file_statistics.lsf", "datasets/minicorpus_sub0p1pct_file_statistics.env",
                   "datasets/xhs1022_eval_minicorpus_file_statistics.env"]
    check(all(subprocess.run(["bash", "-n", str(HERE / name)]).returncode == 0 for name in shell_files),
          f"bash -n of {', '.join(shell_files)}")


def test_split_units(root: Path):
    import anndata as ad
    import scipy.sparse as sp

    folder = root / "split_units"
    folder.mkdir()

    def write(name, cell_ids, filter_pass=None):
        obs = pd.DataFrame({"cell_id": cell_ids}, index=[f"c{i}" for i in range(len(cell_ids))])
        if filter_pass is not None:
            obs["filter_pass"] = filter_pass
        path = folder / f"{name}.h5ad"
        ad.AnnData(X=sp.csr_matrix(np.ones((len(cell_ids), 2))), obs=obs).write_h5ad(path)
        return path

    a = write("a", ["7_batch0_0", "7_batch0_1", "7_batch0_2"], [1, 1, 0])
    b = write("b", ["7_batch0_3", "7_batch0_4"])
    c = write("c", ["7_batch0_9"])
    parts = split_section_by_file("7_batch0", [a, b, c], ["7_batch0_4", "7_batch0_0"], 5)
    check([(part["part"], part["n_parts"], part["n_parent"], part["index_cell_ids"]) for part in parts]
          == [(1, 3, 2, ["7_batch0_0"]), (2, 3, 2, ["7_batch0_4"])],
          "split_section_by_file: index cells by file (passing cells only), files without index cells left out")
    collide = write("collide", ["7_batch0_1", "7_batch0_5"])
    for files, cell_ids, n_parent, text, message in [
            ([a, collide], ["7_batch0_0"], None, "occur more than once",
             "split_section_by_file: cell ids repeated across the files are refused"),
            ([a, b], ["7_batch0_0"], 5, "but the corpus holds 5 rows",
             "split_section_by_file: passing cells that do not add up to the section's corpus rows are refused"),
            ([a, b], ["7_batch0_2"], 4, "are not passing cells",
             "split_section_by_file: an index cell that is no passing cell of the files is refused")]:
        try:
            split_section_by_file("7_batch0", files, cell_ids, n_parent)
        except ValueError as error:
            check(text in str(error), message)
        else:
            raise AssertionError(message)


def test_build(root: Path, paths: dict):
    import anndata as ad

    status, out = run(build_command(paths, root, "--dry_run"))
    check(status == 0 and "Dry run complete" in out and not (paths["data"] / "silver" / MINICORPUS_NAME).exists(),
          f"dry run checks without writing ({out.strip().splitlines()[-1]})")
    status, out = run(build_command(paths, root))
    check(status == 0 and "Wrote 5 section files (4 sections)" in out
          and "Section 300_batch0 is stored in 2 silver files" in out, f"build ({out.strip().splitlines()[-1][:120]})")
    folder = paths["data"] / "silver" / MINICORPUS_NAME
    provenance = json.loads((folder / MINICORPUS_PROVENANCE_FILE_NAME).read_text())
    index = pd.read_csv(folder / MINICORPUS_INDEX_FILE_NAME, sep="\t", dtype={"cell_id": str})
    check(provenance["n_index_cells"] == paths["n_index"] == len(index) and provenance["n_sections"] == 4
          and provenance["n_section_files"] == 5
          and sorted(provenance["silver_file_md5s"]) == ["100_batch0.h5ad", "100_batch1.h5ad", "200_batch0.h5ad",
                                                         "300_batch0__part1of2.h5ad", "300_batch0__part2of2.h5ad"]
          and sorted(provenance["multi_file_sections"]) == ["300_batch0"]
          and provenance["n_neighbor_mismatches"] == 0,
          "build record: index cells, sections, section files, md5s, the split section, no mismatches")
    check(Path(f"{paths['norm_copy']}.done").exists()
          and provenance["norm_factors"]["copy_sha256"] == provenance["norm_factors"]["source_sha256"],
          "factor copy byte-identical, .done written")
    corpus_silver = ad.read_h5ad(paths["data"] / "silver" / "dsA_1p" / "dsA_1p_batch0.h5ad")
    mini = ad.read_h5ad(folder / "100_batch0.h5ad")
    passing = corpus_silver[corpus_silver.obs["filter_pass"] == 1]
    index_ids = set(index.loc[index["section"] == "100_batch0", "cell_id"])
    check(set(mini.obs.loc[mini.obs[MINICORPUS_INDEX_COLUMN], "cell_id"]) == index_ids
          and mini.obs["filter_pass"].eq(1).all() and "cell_type" in mini.obs and "X_extra" in mini.obsm
          and len(mini.layers) == 0 and mini.uns["dataset_id"] == 100 and mini.uns["batch"] == "batch0"
          and mini.uns["minicorpus"]["n_index_cells"] == len(index_ids) and mini.var_names.equals(passing.var_names),
          "section file: index flag, passing cells only, obs/obsm/uns/var kept, layers dropped")
    rows = passing.obs_names.get_indexer(mini.obs_names)
    check((rows >= 0).all() and (np.diff(rows) > 0).all()
          and (passing.X[rows] != mini.X).nnz == 0 and (mini.X.data != 0).all(),
          "section file: the source rows in file order, the same counts without stored zeros")
    from scipy.spatial.distance import cdist
    coords = passing.obsm["spatial"].astype(np.float64)
    distances = cdist(coords, coords)
    np.fill_diagonal(distances, np.inf)
    neighbors = np.argsort(distances, axis=1)[:, :10]
    index_rows = passing.obs_names.get_indexer(mini.obs_names[mini.obs[MINICORPUS_INDEX_COLUMN]])
    expected = set(index_rows) | set(neighbors[index_rows].ravel())
    check(set(rows) == expected, "section file: exactly the index cells and their 10 nearest neighbours")
    split_index = index[index["section"] == "300_batch0"]
    numbers = split_index["cell_id"].str.rsplit("_", n=1).str[1].astype(int)
    check((numbers < 1000).any() and (numbers >= 1000).any()
          and set(split_index.loc[numbers < 1000, "file"]) == {"300_batch0__part1of2.h5ad"}
          and set(split_index.loc[numbers >= 1000, "file"]) == {"300_batch0__part2of2.h5ad"},
          "split section: index cells in both files, each mapped to the mini-corpus file of its source file")
    for part, source_folder in enumerate(SPLIT_FOLDERS, start=1):
        source = ad.read_h5ad(paths["data"] / "silver" / source_folder / f"{source_folder}_batch0.h5ad")
        source = source[source.obs["filter_pass"] == 1] if "filter_pass" in source.obs else source
        part_file = f"300_batch0__part{part}of2.h5ad"
        mini_part = ad.read_h5ad(folder / part_file)
        part_coords = source.obsm["spatial"].astype(np.float64)
        part_distances = cdist(part_coords, part_coords)
        np.fill_diagonal(part_distances, np.inf)
        part_neighbors = np.argsort(part_distances, axis=1)[:, :10]
        part_index_rows = source.obs_names.get_indexer(mini_part.obs_names[mini_part.obs[MINICORPUS_INDEX_COLUMN]])
        check(set(mini_part.obs.loc[mini_part.obs[MINICORPUS_INDEX_COLUMN], "cell_id"])
              == set(split_index.loc[split_index["file"] == part_file, "cell_id"])
              and set(source.obs_names.get_indexer(mini_part.obs_names))
              == set(part_index_rows) | set(part_neighbors[part_index_rows].ravel())
              and mini_part.uns["minicorpus"]["part"] == part and mini_part.uns["minicorpus"]["n_parts"] == 2
              and mini_part.uns["minicorpus"]["source_file"].endswith(f"{source_folder}/{source_folder}_batch0.h5ad"),
              f"split section, part {part}: its index cells and their 10 nearest neighbours within its own file")
    status, out = run(build_command(paths, root))
    check(status == 0 and "nothing to do" in out, "a complete build is not redone")
    Path(f"{paths['norm_copy']}.done").unlink()
    status, out = run(build_command(paths, root))
    check(status != 0 and "--overwrite" in out, "an incomplete build needs --overwrite")
    status, out = run(build_command(paths, root, "--overwrite"))
    check(status == 0 and json.loads((folder / MINICORPUS_PROVENANCE_FILE_NAME).read_text())["silver_file_md5s"]
          == provenance["silver_file_md5s"], "--overwrite rebuilds the same section files")
    return provenance


def test_tokenize_and_splits(root: Path, paths: dict):
    import datasets
    from terra.datasets.utils import prepare_dataset
    from terra.tokenizers.params import read_tokenizer_params, reconcile_tokenizer_params

    tokenizations, _ = load_plan(paths["mini_plan"])
    names = list(tokenizations)
    silver_files = sorted(str(path) for path in (paths["data"] / "silver" / MINICORPUS_NAME).glob("*.h5ad"))
    for name in TESTED_TOKENIZATIONS:
        status, out = run(["tokenize_dataset.py", "--tokenization_index", str(names.index(name) + 1),
                           "--plan_file_path", str(paths["mini_plan"]), "--data_directory_path", str(paths["data"]),
                           "--dataset_name", MINICORPUS_NAME, "--silver_file_paths", *silver_files,
                           "--norm_factor_file_path", str(paths["norm_copy"]),
                           "--token_dictionary_file_path", str(paths["token_dictionary"]),
                           "--gcrd_constants", *map(str, CORPUS_GCRD_CONSTANTS)])
        check(status == 0 and "Saved tokenized dataset" in out, f"tokenize_dataset.py: mini-corpus {name}")
    record = read_tokenizer_params(get_tokenized_dataset_path(tokenizations["gene_corrected_read_depth_mean"],
                                                              paths["data"], MINICORPUS_NAME))
    provenance = json.loads((get_tokenized_dataset_path(tokenizations["gene_corrected_read_depth_mean"],
                                                        paths["data"], MINICORPUS_NAME)
                             / "ablation_provenance.json").read_text())
    check((record["gcrd_basis_target_read_depth"], record["gcrd_target_read_depth_per_gene"]) == CORPUS_GCRD_CONSTANTS
          and provenance["gcrd_constants"] == list(CORPUS_GCRD_CONSTANTS),
          "the gcrd constants of the corpus factors reach the tokenizer and the provenance")
    status, out = run(["write_minicorpus_index_splits.py", "--plan_file_path", str(paths["mini_plan"]),
                       "--data_directory_path", str(paths["data"]), "--minicorpus_name", MINICORPUS_NAME])
    check(status == 0 and f"written: {len(TESTED_TOKENIZATIONS)}" in out and "not tokenized yet: 16" in out,
          "index splits of the tokenized datasets; the others pending")
    status, out = run(["write_minicorpus_index_splits.py", "--plan_file_path", str(paths["mini_plan"]),
                       "--data_directory_path", str(paths["data"]), "--minicorpus_name", MINICORPUS_NAME])
    check(status == 0 and f"kept: {len(TESTED_TOKENIZATIONS)}" in out, "existing splits are kept")
    status, out = run(["check_minicorpus.py", "--corpus_dataset_path", str(paths["corpus"]),
                       "--plan_file_path", str(paths["mini_plan"]), "--data_directory_path", str(paths["data"]),
                       "--minicorpus_name", MINICORPUS_NAME, "--chunk_size", "7"])
    check(status == 0 and f"PASS: {paths['n_index']} rows identical, 0 differ" in out,
          f"shifted_log mini-corpus rows equal the corpus rows at 10 x 64 ({out.strip().splitlines()[-1]})")
    some_cells = pd.read_csv(paths["data"] / "silver" / MINICORPUS_NAME / MINICORPUS_INDEX_FILE_NAME, sep="\t",
                             dtype={"cell_id": str})["cell_id"].tolist()[:2]
    status, out = run(["diagnose_minicorpus_values.py", "--corpus_dataset_path", str(paths["corpus"]),
                       "--plan_file_path", str(paths["mini_plan"]), "--data_directory_path", str(paths["data"]),
                       "--minicorpus_name", MINICORPUS_NAME, "--cell_ids", ",".join(some_cells)])
    check(status == 0 and "2 cells: no value differs from its corpus row." in out,
          f"diagnose_minicorpus_values.py reads the corpus and mini-corpus rows of index cells ({out.strip()[-160:]})")

    # The mini-corpus configs of the generator against the tokenized datasets
    import generate_corpus_ablation_runs as gen
    code_path = root / "terra_corpus_ablation"
    code_path.mkdir(exist_ok=True)
    (code_path / "CODE_VERSION").write_text("terra 3a620d7ae1f70525aafa596aab367f7648d053c0\n")
    corpus_config = root / "corpus_config.yaml"
    corpus_config.write_text(yaml.safe_dump({"data": {
        "dataset_name": "hst_corpus_110m", "tokenizer_type": "cell_graph", "model_input_size": 8704, "n_neighs": 16,
        "tokenized_seq_len_cell": 512, "truncate_neighbors": True, "rank_cell_norm_method": None,
        "rank_gene_norm_method": None, "rank_count_norm_method": None, "count_cell_norm_method": None,
        "count_gene_norm_method": None, "count_count_norm_method": "shifted_log", "stable_rank_ties": True,
        "rank_tie_break_norm_factor": "tie_break_mean", "eliminate_stored_zeros": True, "pad_empty_neighbors": True,
        "zero_expr_from_raw_counts": False, "gcrd_basis_target_read_depth": 153.4768,
        "gcrd_target_read_depth_per_gene": 0.0487, "seurat_loess_span": 0.75,
        "raw_data_folder_path": "${TERRA_DATA_DIR}/silver/hst_corpus_110m",
        "tokenized_data_folder_path": f"${{TERRA_DATA_DIR}}/gold/cell-graph-tokenizer/hst_corpus_110m/{CORPUS_NAME}"
                                      ".dataset", "val_batch_ids": ["200_batch1"], "test_batch_ids": []}}))
    args = argparse.Namespace(
        plan_file_path=str(HERE / "ablation_plan.yaml"), base_config_file_path=str(HERE / "base_config.yaml"),
        corpus_config_file_path=str(corpus_config), data_directory_path=str(paths["data"]),
        subset_split_file_path=str(paths["split"]), minicorpus_name=MINICORPUS_NAME,
        token_dictionary_file_path=str(paths["token_dictionary"]), norm_factor_file_path=str(paths["norm_factors"]),
        artifact_folder_path=str(root / "artifacts" / "campaign"), experiment_tag="corpus0p1", epochs=300, warmup=3,
        batch_size=128, num_workers=12, n_special_values=1448, code_path=str(code_path))
    with contextlib.redirect_stdout(io.StringIO()):
        gen.main(args)
    manifest = pd.read_csv(Path(args.artifact_folder_path) / "manifest.tsv", sep="\t")
    configs = {f"{row.variant}_{row.replicate}": yaml.safe_load(open(row.config_file_path))
               for row in manifest.itertuples()}
    variants = {"shifted_log": "shifted_log", "mean": "mean",
                "gene_corrected_read_depth_mean": "gene_corrected_read_depth_mean", "seurat": "seurat",
                "pearson_residuals_no_norm_rank": "pearson_residuals_no_norm_rank",
                "cell_neigh_tokenizer_combined": "cell_neigh"}
    for variant in variants:
        data = configs[f"{variant}_1"]["data"]
        with contextlib.redirect_stderr(io.StringIO()):
            reconcile_tokenizer_params(data)
        train, val, test = prepare_dataset({"data": data, "meta": configs[f"{variant}_1"]["meta"]}, train_mode=False)
        check(val is None and test is None and len(train) == paths["n_index"]
              and set(train["cell_id"]) == set(pd.read_csv(paths["data"] / "silver" / MINICORPUS_NAME
                                                           / MINICORPUS_INDEX_FILE_NAME, sep="\t")["cell_id"]),
              f"{variant}: the generator's config matches its tokenized dataset; training reads the index rows only")
    return args, configs


def terra_has_file_statistics() -> bool:
    try:
        import terra.tokenizers.file_statistics  # noqa: F401
    except ImportError:
        return False
    return True


def sha256_of(file_path: Path | str) -> str:
    return hashlib.sha256(Path(file_path).read_bytes()).hexdigest()


def tree_md5s(path: Path) -> dict:
    """md5 of every file below `path` (or of `path` itself)."""
    if path.is_file():
        return {path.name: file_md5(path)}
    return {str(file.relative_to(path)): file_md5(file) for file in sorted(path.rglob("*")) if file.is_file()}


def statistics_command(paths: dict, mode: str, dataset_name: str, folder: Path, plan: Path, *extra,
                       source_plan: Path | None = None) -> list:
    return ["compute_minicorpus_file_statistics.py", "--mode", mode, "--data_directory_path", str(paths["data"]),
            "--dataset_name", dataset_name, "--file_statistics_folder_path", str(folder),
            "--source_plan_file_path", str(source_plan or paths["mini_plan"]), "--plan_file_path", str(plan),
            "--workers", "2", *extra]


def tokenize_command(paths: dict, plan: Path, index: int, dataset_name: str, *extra) -> list:
    silver_files = sorted(str(path) for path in (paths["data"] / "silver" / dataset_name).glob("*.h5ad"))
    return ["tokenize_dataset.py", "--tokenization_index", str(index), "--plan_file_path", str(plan),
            "--data_directory_path", str(paths["data"]), "--dataset_name", dataset_name,
            "--silver_file_paths", *silver_files, "--norm_factor_file_path", str(paths["norm_copy"]),
            "--token_dictionary_file_path", str(paths["token_dictionary"]),
            "--gcrd_constants", *map(str, CORPUS_GCRD_CONSTANTS), *extra]


def dataset_rows(dataset_path: Path, cell_ids) -> dict:
    """The rows of `cell_ids` (all cells if None) of a tokenized dataset, by cell id, as numpy arrays."""
    import datasets
    dataset = datasets.load_from_disk(str(dataset_path))
    ids = np.asarray(dataset["cell_id"], dtype=str)
    positions = {cell_id: row for row, cell_id in enumerate(ids)}
    cell_ids = list(ids) if cell_ids is None else list(cell_ids)
    selected = dataset.select([positions[cell_id] for cell_id in cell_ids])
    return {cell_id: {key: np.asarray(value) for key, value in selected[row].items()}
            for row, cell_id in enumerate(cell_ids)}


def compare_rows(first: dict, second: dict) -> dict:
    """Per cell of `first`: 'identical', 'rounding' (all but gene_expr identical, gene_expr allclose) or the first
    column that differs."""
    outcomes = {}
    for cell_id, row in first.items():
        other = second[cell_id]
        differing = [key for key in row if key != "gene_expr" and not np.array_equal(row[key], other[key])]
        if differing:
            outcomes[cell_id] = differing[0]
        elif np.array_equal(row["gene_expr"], other["gene_expr"]):
            outcomes[cell_id] = "identical"
        elif np.allclose(row["gene_expr"], other["gene_expr"], rtol=1e-6, atol=1e-6):
            outcomes[cell_id] = "rounding"
        else:
            outcomes[cell_id] = "gene_expr"
    return outcomes


def write_fake_tools(root: Path) -> dict:
    """A fake bjobs and bsub, a venv whose python is the running interpreter and one whose python prints its
    arguments (FAKE_BJOBS_* and FAKE_BSUB_LOG steer them)."""
    tools = root / "fake_tools"
    bin_folder, venv, argvenv = tools / "bin", tools / "venv", tools / "argvenv"
    for folder in (bin_folder, venv / "bin", argvenv / "bin"):
        folder.mkdir(parents=True, exist_ok=True)
    (bin_folder / "bjobs").write_text(
        '#!/bin/bash\n'
        'if [ -n "${FAKE_BJOBS_FAIL:-}" ]; then echo "LSF is down" >&2; exit 255; fi\n'
        'J=""; while [ "$#" -gt 0 ]; do if [ "$1" = "-J" ]; then J="$2"; shift; fi; shift; done\n'
        'case "$J" in\n'
        '  *tokenize*) if [ -n "${FAKE_BJOBS_TOKENIZE:-}" ]; then echo "${FAKE_BJOBS_TOKENIZE}"; '
        'else echo "Job <$J> is not found" >&2; exit 255; fi ;;\n'
        '  minicorpus_splits*) if [ -n "${FAKE_BJOBS_SPLITS:-}" ]; then echo "${FAKE_BJOBS_SPLITS}"; '
        'else echo "Job <$J> is not found" >&2; exit 255; fi ;;\n'
        '  *_train*) if [ -n "${FAKE_BJOBS_TRAIN:-}" ]; then echo "${J%\\*}[${FAKE_BJOBS_TRAIN% *}] '
        '${FAKE_BJOBS_TRAIN#* }"; else echo "Job <$J> is not found" >&2; exit 255; fi ;;\n'
        '  *) echo "Job <$J> is not found" >&2; exit 255 ;;\n'
        'esac\n')
    (bin_folder / "bsub").write_text(
        '#!/bin/bash\n'
        '{ printf "ARGS:"; printf " %s" "$@"; printf "\\n"; '
        'echo "ENV: FILE_STATISTICS_FOLDER_PATH=${FILE_STATISTICS_FOLDER_PATH-<unset>} '
        'PLAN_FILE_PATH=${PLAN_FILE_PATH} CODE_PATH=${CODE_PATH} DATASET_NAME=${DATASET_NAME} '
        'GCRD_CONSTANTS=${GCRD_CONSTANTS-<unset>}"; } '
        '>> "${FAKE_BSUB_LOG}"\n'
        'cat > /dev/null\necho "Job <1> is submitted to queue <normal>."\n')
    (venv / "bin" / "python").write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')
    (venv / "bin" / "activate").write_text(f'export PATH="{venv / "bin"}:$PATH"\n')
    for name in ("python", "python3"):
        (argvenv / "bin" / name).write_text('#!/bin/bash\nprintf "ARGS:"; printf " %s" "$@"; printf "\\n"\n')
    (argvenv / "bin" / "activate").write_text(f'export PATH="{argvenv / "bin"}:$PATH"\n')
    for path in [bin_folder / "bjobs", bin_folder / "bsub", venv / "bin" / "python", argvenv / "bin" / "python",
                 argvenv / "bin" / "python3"]:
        path.chmod(0o755)
    return {"bin": bin_folder, "venv": venv, "argvenv": argvenv}


def write_test_env_files(root: Path, paths: dict, code_path: Path, env_path: Path, campaign_path: Path,
                         name: str = "env_copy") -> Path:
    """Copies of the mini-corpus, evaluation set and file statistics env files with the test's data, artifact, code
    and venv folders (they source each other from their folder)."""
    folder = root / name / "datasets"
    folder.mkdir(parents=True, exist_ok=True)
    artifact = root / "artifacts" / "minicorpus"
    substitutions = {
        "minicorpus_sub0p1pct.env": {"DATA_DIRECTORY_PATH": paths["data"], "ARTIFACT_FOLDER_PATH": artifact,
                                     "ENV_PATH": env_path, "CODE_PATH": code_path},
        "xhs1022_eval_minicorpus.env": {"ARTIFACT_FOLDER_PATH": artifact},
        "minicorpus_sub0p1pct_file_statistics.env": {"CODE_PATH": code_path,
                                                     "CAMPAIGN_ARTIFACT_FOLDER_PATH": campaign_path},
        "xhs1022_eval_minicorpus_file_statistics.env": {}}
    for env_name, values in substitutions.items():
        text = (HERE / "datasets" / env_name).read_text()
        for key, value in values.items():
            text, count = re.subn(rf'^{key}=.*$', f'{key}="{value}"', text, flags=re.M)
            assert count == 1, (env_name, key)
        (folder / env_name).write_text(text)
    return folder


def make_full_sections(paths: dict, build: dict) -> dict:
    """The full sections of the mini-corpus files as an evaluation set (silver/<EVAL_NAME>, as
    prepare_xhs1022_eval_silver.py writes it: cleaned copies of the source files, one per mini-corpus file stem, and
    its record), and a second folder with links to them (tokenized without file statistics)."""
    from prepare_xhs1022_eval_silver import RECORD_FILE_NAME, write_clean_copy
    folder = paths["data"] / "silver" / EVAL_NAME
    links = paths["data"] / "silver" / "fullsec_internal"
    folder.mkdir(parents=True)
    links.mkdir(parents=True)
    sections = {}
    for entry in build["sections"]:
        stem = Path(entry["file"]).stem
        write_clean_copy(Path(entry["source_file"]), folder / f"{stem}.h5ad")
        os.symlink(folder / f"{stem}.h5ad", links / f"{stem}.h5ad")
        sections[stem] = {"file": entry["source_file"], "mode": "copy", "n_cells": entry["n_section_cells"]}
    (folder / RECORD_FILE_NAME).write_text(json.dumps({"sections": sections}, indent=1))
    return {"eval_silver": folder, "internal_silver": links}


def test_file_statistics(root: Path, paths: dict, args, configs, cli):
    """compute_minicorpus_file_statistics.py, file_statistics_datasets.py with the runbook's removal line,
    tokenize_dataset.py with file statistics, the rows of the index cells against full sections, and the job
    scripts with the file statistics env files."""
    from terra.tokenizers.file_statistics import read_file_statistics

    data = paths["data"]
    folder = data / "silver" / f"{MINICORPUS_NAME}_file_statistics"
    stats_plan = paths["mini_plan"].parent / "minicorpus_file_statistics_plan.yaml"
    build_path = data / "silver" / MINICORPUS_NAME / MINICORPUS_PROVENANCE_FILE_NAME
    build = json.loads(build_path.read_text())
    entries = {Path(entry["file"]).stem: entry for entry in build["sections"]}

    # 1. The statistics of the mini-corpus files' source files
    status, out = run(statistics_command(paths, "minicorpus", MINICORPUS_NAME, folder, stats_plan))
    check(status == 0 and "Wrote the statistics of 5 files (4 sections" in out
          and "6 tokenizations (seurat_no_norm_rank, pearson_residuals_no_norm_rank, seurat, pearson_residuals, "
              "no_norm_seurat_rank, no_norm_pearson_residuals_rank); Seurat v3 LOESS span 0.3." in out,
          f"compute_minicorpus_file_statistics.py --mode minicorpus ({out.strip().splitlines()[-1][:100]})")
    record_path = folder / FILE_STATISTICS_RECORD_FILE_NAME
    record = json.loads(record_path.read_text())
    metadata = record["metadata"]
    from ablation_utils import get_code_version
    check(sorted(record["files"]) == sorted(f"{stem}.npz" for stem in entries) and record["seurat_loess_span"] == 0.3
          and metadata["mode"] == "minicorpus" and metadata["dataset_name"] == MINICORPUS_NAME
          and metadata["code_version"] == get_code_version() and metadata["seurat_loess_span"] == 0.3
          and metadata["tokenizations"] == FILE_STATISTICS_TOKENIZATIONS
          and metadata["inputs"] == {"record_file_path": str(build_path.resolve()),
                                     "record_sha256": sha256_of(build_path)}
          and all(record["files"][f"{stem}.npz"]["source_file"] == os.path.abspath(entry["source_file"])
                  and metadata["files"][stem]["source_md5"] == file_md5(entry["source_file"])
                  and metadata["files"][stem]["n_obs"] == entry["n_section_cells"]
                  and metadata["files"][stem]["tokenized_file"] == entry["file"] for stem, entry in entries.items())
          and record["files"]["300_batch0__part1of2.npz"]["source_file"].endswith("dsC-S1_1p/dsC-S1_1p_batch0.h5ad")
          and record["files"]["300_batch0__part2of2.npz"]["source_file"].endswith("dsC-S2_1p/dsC-S2_1p_batch0.h5ad")
          and sorted(path.name for path in folder.iterdir())
          == sorted([FILE_STATISTICS_RECORD_FILE_NAME] + [f"{stem}.npz" for stem in entries]),
          "statistics folder: one file per mini-corpus file, under its stem, of its source silver file (each of the "
          "split section's two files of its own), and the record with the inputs, sources' md5 and code version")
    import anndata as ad
    exact = True
    for stem, entry in entries.items():
        source = ad.read_h5ad(entry["source_file"])
        if "filter_pass" in source.obs:
            source = source[source.obs["filter_pass"] == 1]
        counts = source.X.toarray()
        statistics = read_file_statistics(folder / f"{stem}.npz")
        mini_cells = ad.read_h5ad(data / "silver" / MINICORPUS_NAME / entry["file"]).n_obs
        exact &= (statistics["n_obs"] == counts.shape[0] > mini_cells
                  and np.array_equal(statistics["pearson"]["gene_sums"], counts.sum(axis=0))
                  and statistics["pearson"]["sum_total"] == counts.sum()
                  and np.allclose(statistics["seurat"]["gene_means"], counts.mean(axis=0), rtol=1e-12))
    check(exact, "each file's statistics are those of all passing cells of its source file (more than the mini-corpus "
                 "file holds): gene sums, total, gene means")

    # Rerun, incomplete folder, other inputs
    original = record_path.read_bytes()
    status, out = run(statistics_command(paths, "minicorpus", MINICORPUS_NAME, folder, stats_plan))
    check(status == 0 and "is complete" in out and record_path.read_bytes() == original,
          "a complete folder of the same inputs is only reported")
    record_path.rename(root / "record.moved")
    status, out = run(statistics_command(paths, "minicorpus", MINICORPUS_NAME, folder, stats_plan))
    check(status != 0 and "incomplete run; rerun with --overwrite" in out,
          "statistics without a record need --overwrite")
    (root / "record.moved").unlink()
    (folder / "notes.txt").write_text("not written by the script")
    status, out = run(statistics_command(paths, "minicorpus", MINICORPUS_NAME, folder, stats_plan, "--overwrite"))
    check(status != 0 and "holds files this script does not write: ['notes.txt']" in out
          and (folder / "100_batch0.npz").exists(), "--overwrite removes nothing from a folder with other files")
    (folder / "notes.txt").unlink()
    status, out = run(statistics_command(paths, "minicorpus", MINICORPUS_NAME, folder, stats_plan, "--overwrite"))
    check(status == 0 and record_path.read_bytes() == original,
          "--overwrite recomputes the same statistics and record, byte for byte (no time in the record)")
    other_plan = root / "file_statistics_other" / "plan.yaml"
    other_plan.parent.mkdir()
    mini = yaml.safe_load(paths["mini_plan"].read_text())
    mini["tokenizer_options"]["seurat_loess_span"] = 0.5
    (other_plan.parent / "source.yaml").write_text(yaml.safe_dump(mini, sort_keys=False))
    status, out = run(statistics_command(paths, "minicorpus", MINICORPUS_NAME, folder, other_plan,
                                         source_plan=other_plan.parent / "source.yaml"))
    check(status != 0 and "statistics of other inputs" in out and "seurat_loess_span" in out
          and record_path.read_bytes() == original, "a folder of other inputs (LOESS span) is refused, not changed")

    # 2. A LOESS fit that fails on a source file stops the job with the list of files, without a record
    test_loess_failure(root, paths)

    # 3. Full sections (an evaluation set as prepare_xhs1022_eval_silver.py writes it): statistics of the files
    full = make_full_sections(paths, build)
    eval_folder = data / "silver" / f"{EVAL_NAME}_file_statistics"
    status, out = run(statistics_command(paths, "sections", EVAL_NAME, eval_folder, stats_plan))
    eval_record = json.loads((eval_folder / FILE_STATISTICS_RECORD_FILE_NAME).read_text())
    same = True
    for stem in entries:
        first, second = (read_file_statistics(path / f"{stem}.npz") for path in (folder, eval_folder))
        same &= (first["n_obs"] == second["n_obs"] and first["x_dtype"] == second["x_dtype"]
                 and np.array_equal(first["ensembl_id"], second["ensembl_id"])
                 and all(np.array_equal(first[kind][key], second[kind][key]) for kind, keys in
                         [("seurat", ["gene_means", "expected_std"]), ("pearson", ["gene_sums", "sum_total"])]
                         for key in keys))
    check(status == 0 and f"5 files of {full['eval_silver']} (sections: statistics of the files themselves)" in out
          and eval_record["metadata"]["mode"] == "sections"
          and sorted(eval_record["files"]) == sorted(f"{stem}.npz" for stem in entries) and same,
          "--mode sections: the statistics of each full section file itself (a cleaned copy) equal those of its "
          "source file")

    # 4. The datasets before the removal: the tokenizations without file statistics of test 4 are stale, as are
    #    evaluation datasets made without them; another statistics record, other tokenizations and the index splits
    tokenizations, _ = load_plan(paths["mini_plan"])
    stats_tokenizations, _ = load_plan(stats_plan)
    mini_paths ={name: get_tokenized_dataset_path(tokenizations[name], data, MINICORPUS_NAME)
                  for name in tokenizations}
    eval_paths = {name: get_tokenized_dataset_path(tokenizations[name], data, EVAL_NAME) for name in tokenizations}
    for name in FILE_STATISTICS_TOKENIZATIONS + ["shifted_log", "mean"]:
        eval_paths[name].mkdir(parents=True)
        provenance = {"code_version": "terra 3a620d7", "tokenization": tokenizations[name]}
        if name == "no_norm_pearson_residuals_rank":
            provenance[FILE_STATISTICS_PROVENANCE_KEY] = {"folder_path": "/elsewhere", "record_sha256": "0" * 64,
                                                          "n_files": 5}
        (eval_paths[name] / "ablation_provenance.json").write_text(json.dumps(provenance))
    orphan_split = index_split_path(mini_paths["pearson_residuals"])
    orphan_split.write_text("a split of a dataset that is not there")
    kept = {name: mini_paths[name] for name in TESTED_TOKENIZATIONS if not uses_file_statistics(tokenizations[name])}
    kept.update({f"{EVAL_NAME} {name}": eval_paths[name] for name in ["shifted_log", "mean",
                                                                       "no_norm_pearson_residuals_rank"]})
    kept_md5s = {name: tree_md5s(path) for name, path in kept.items()}
    kept_md5s.update({f"split {name}": tree_md5s(index_split_path(mini_paths[name]))
                      for name in TESTED_TOKENIZATIONS if not uses_file_statistics(tokenizations[name])})
    listing = ["file_statistics_datasets.py", "--plan_file_path", str(stats_plan), "--data_directory_path", str(data),
               "--dataset_names", MINICORPUS_NAME, EVAL_NAME]
    status, out = run(listing)
    check(status == 0 and "12 datasets: file statistics 0, other file statistics 1, stale 7, missing 4; index split "
                          "files of stale or missing datasets: 3." in out,
          "file_statistics_datasets.py: 2 stale mini-corpus datasets with splits, 5 stale and 1 of another statistics "
          "record in the evaluation set, 4 missing (one with a split file)")
    status, out = run(listing[:2] + [str(paths["mini_plan"])] + listing[3:])
    check(status != 0 and "pass the file statistics plan" in out, "file_statistics_datasets.py refuses another plan")
    old_pearson = dataset_rows(mini_paths["pearson_residuals_no_norm_rank"], None)
    index_cells = pd.read_csv(data / "silver" / MINICORPUS_NAME / MINICORPUS_INDEX_FILE_NAME, sep="\t",
                              dtype={"cell_id": str})["cell_id"].tolist()
    status, out = run(tokenize_command(paths, stats_plan, FILE_STATISTICS_TOKENIZATIONS.index("seurat") + 1,
                                       MINICORPUS_NAME, "--file_statistics_folder_path", str(folder)))
    check(status != 0 and "differs in: " in out and "file_statistics" in out
          and "remove the datasets made without them" in out,
          "tokenize_dataset.py with file statistics stops on a dataset made without them")

    # 5. The runbook's removal line, as written, with the test's env files and a fake bjobs
    tools = write_fake_tools(root)
    code_path = root / "fake_code"
    (code_path / "src" / "terra" / "tokenizers").mkdir(parents=True)
    (code_path / "CODE_VERSION").write_text("terra fake\n")
    env_folder = write_test_env_files(root, paths, code_path, tools["venv"], Path(args.artifact_folder_path))
    text = (HERE / "FARM_minicorpus.md").read_text()
    line = next(line for line in text.splitlines()
                if "file_statistics_datasets.py" in line and "--remove_stale" in line)
    check(line.startswith(RUNBOOK_PREFIX + "source datasets/minicorpus_sub0p1pct_file_statistics.env && "),
          "the removal line runs from the export with the mini-corpus file statistics env file")
    command = line[len(RUNBOOK_PREFIX):].replace("datasets/minicorpus_sub0p1pct_file_statistics.env",
                                                 str(env_folder / "minicorpus_sub0p1pct_file_statistics.env"))
    manifest = pd.read_csv(Path(args.artifact_folder_path) / "manifest.tsv", sep="\t")
    rows = {int(row.index): row for row in manifest.itertuples()}
    stats_rows = sorted(index for index, row in rows.items()
                        if yaml.safe_load(open(row.config_file_path))["data"]["tokenized_data_folder_path"]
                        in {str(mini_paths[name]) for name in FILE_STATISTICS_TOKENIZATIONS})
    check(stats_rows == FILE_STATISTICS_ROWS, f"the runs of the 6 tokenizations are manifest rows {stats_rows}")
    other_spec = re.search(r"submit_corpus_ablation_array\.sh datasets/corpus_sub0p1pct\.env (68-77,\S+)$", text, re.M)
    other_rows = set()
    for part in (other_spec.group(1).split(",") if other_spec else []):
        first, _, last = part.partition("-")
        other_rows.update(range(int(first), int(last or first) + 1))
    check(sorted(other_rows) == sorted(set(range(68, 140)) - set(FILE_STATISTICS_ROWS))
          and sorted(index for index, row in rows.items() if row.source == "minicorpus") == list(range(68, 140)),
          "FARM_minicorpus.md step 6: the 54 other mini-corpus rows, without the 18")
    pearson_row = next(index for index, row in rows.items()
                       if row.variant == "pearson_residuals_no_norm_rank" and row.replicate == 1)

    def removal(pipefail=False, **fake):
        # (an interactive shell may have pipefail set: the bjobs guard must fail closed in both)
        shell = ["bash", "-o", "pipefail", "-c", command] if pipefail else ["bash", "-c", command]
        result = subprocess.run(shell, capture_output=True, text=True, cwd=HERE,
                                env={**os.environ, "PATH": f"{tools['bin']}:{os.environ['PATH']}",
                                     "PYTHONWARNINGS": "ignore", **fake})
        return result.returncode, result.stdout + result.stderr

    def stale_left():
        return all(mini_paths[name].exists() for name in ["seurat", "pearson_residuals_no_norm_rank"])

    refused = "REFUSED: a tokenization or index split job"
    for fake, text, message in [
            ({"FAKE_BJOBS_TOKENIZE": "RUN"}, refused, "while a tokenization job runs"),
            ({"FAKE_BJOBS_TOKENIZE": "DONE\nPEND"}, refused, "while one is pending"),
            ({"FAKE_BJOBS_TOKENIZE": "DONE", "FAKE_BJOBS_SPLITS": "RUN"}, refused, "while the index split job runs"),
            ({"FAKE_BJOBS_FAIL": "1"}, refused, "when bjobs fails"),
            ({"FAKE_BJOBS_TOKENIZE": "DONE", "FAKE_BJOBS_TRAIN": f"{pearson_row} RUN"}, "is queued or running",
             f"while a training row of a stale dataset (row {pearson_row}) is queued")]:
        outs = [removal(pipefail, **fake)[1] for pipefail in (False, True)]
        check(all(text in out for out in outs) and stale_left() and orphan_split.exists(),
              f"the removal line refuses {message} (with and without pipefail)")
    run_folder = Path(rows[pearson_row].run_folder_path)
    run_folder.mkdir(parents=True)
    status, out = removal(FAKE_BJOBS_TOKENIZE="EXIT")
    check(status != 0 and "has a run folder" in out and stale_left(),
          "the removal line refuses while a training row of a stale dataset has a run folder")
    shutil.rmtree(run_folder)
    status, out = removal(FAKE_BJOBS_TOKENIZE="DONE", FAKE_BJOBS_TRAIN=f"{pearson_row} DONE")
    removed = [name for name in FILE_STATISTICS_TOKENIZATIONS if not eval_paths[name].exists()]
    check(status == 0 and "Removed 7 stale datasets and 3 index split files" in out
          and not any(mini_paths[name].exists() or index_split_path(mini_paths[name]).exists()
                      for name in FILE_STATISTICS_TOKENIZATIONS)
          and removed == FILE_STATISTICS_TOKENIZATIONS[:-1]
          and {name: tree_md5s(path) for name, path in kept.items()} == {name: kept_md5s[name] for name in kept}
          and all(tree_md5s(index_split_path(mini_paths[name])) == kept_md5s[f"split {name}"]
                  for name in TESTED_TOKENIZATIONS if not uses_file_statistics(tokenizations[name])),
          "the removal line removes exactly the stale datasets, their index splits and the split without dataset; "
          "the other tokenizations' datasets and splits and the dataset of another statistics record are unchanged")
    status, out = removal(True, FAKE_BJOBS_TOKENIZE="DONE")
    check(status == 0 and "Nothing to remove." in out, "a second removal (pipefail set) finds nothing to remove")
    shutil.rmtree(eval_paths["no_norm_pearson_residuals_rank"])  # (by hand, as FARM_minicorpus.md says)
    for name in ["shifted_log", "mean"]:
        shutil.rmtree(eval_paths[name])

    # 6. The 6 tokenizations with the statistics: mini-corpus and full sections; full sections without them
    for name in FILE_STATISTICS_TOKENIZATIONS:
        index = FILE_STATISTICS_TOKENIZATIONS.index(name) + 1
        status, out = run(tokenize_command(paths, stats_plan, index, MINICORPUS_NAME,
                                           "--file_statistics_folder_path", str(folder)))
        status_eval, out_eval = run(tokenize_command(paths, stats_plan, index, EVAL_NAME,
                                                     "--file_statistics_folder_path", str(eval_folder)))
        status_internal, out_internal = run(tokenize_command(paths, stats_plan, index, "fullsec_internal"))
        check(status == status_eval == status_internal == 0
              and all("Saved tokenized dataset" in text for text in (out, out_eval, out_internal))
              and "Seurat v3 / Pearson residual statistics of" in out,
              f"tokenize_dataset.py: {name} of the mini-corpus and of the full sections with file statistics, and of "
              "the full sections without")
    from terra.tokenizers.params import read_tokenizer_params
    expected = {MINICORPUS_NAME: file_statistics_provenance(folder), EVAL_NAME: file_statistics_provenance(eval_folder)}
    recorded = True
    for name in FILE_STATISTICS_TOKENIZATIONS:
        for dataset_name, entry in expected.items():
            dataset_path = get_tokenized_dataset_path(stats_tokenizations[name], data, dataset_name)
            provenance = json.loads((dataset_path / "ablation_provenance.json").read_text())
            params = read_tokenizer_params(dataset_path)
            recorded &= (provenance[FILE_STATISTICS_PROVENANCE_KEY] == entry
                         and params["file_statistics_record_sha256"] == entry["record_sha256"]
                         and params["file_statistics_folder_path"] == entry["folder_path"]
                         and provenance["gcrd_constants"] == list(CORPUS_GCRD_CONSTANTS))
        internal = get_tokenized_dataset_path(stats_tokenizations[name], data, "fullsec_internal")
        recorded &= (FILE_STATISTICS_PROVENANCE_KEY not in json.loads((internal / "ablation_provenance.json")
                                                                      .read_text())
                     and "file_statistics_record_sha256" not in read_tokenizer_params(internal))
    check(recorded and expected[MINICORPUS_NAME]["n_files"] == 5
          and expected[MINICORPUS_NAME]["record_sha256"] == sha256_of(record_path),
          "provenance file_statistics (folder, record sha256, files) and TERRA's record of the statistics; none "
          "without them")
    status, out = run(listing)
    check(status == 0 and "12 datasets: file statistics 12, other file statistics 0, stale 0, missing 0" in out,
          "file_statistics_datasets.py after the tokenization: all 12 datasets made with the current statistics")
    status, out = run(tokenize_command(paths, stats_plan, 1, MINICORPUS_NAME, "--file_statistics_folder_path",
                                       str(folder)))
    check(status == 0 and "already exists, made from the same inputs. Skipping" in out,
          "a dataset made with the same statistics is skipped")
    status, out = run(tokenize_command(paths, paths["mini_plan"], FILE_STATISTICS_PLAN_INDICES[2], MINICORPUS_NAME))
    check(status != 0 and "differs in: file_statistics" in out and "submit it with its file statistics env file" in out,
          "the mini-corpus plan without file statistics stops on a dataset made with them (no silent skip)")
    status, out = run(tokenize_command(paths, paths["mini_plan"], 1, MINICORPUS_NAME, "--file_statistics_folder_path",
                                       str(folder)))
    check(status == 0 and "normalizes with no file statistics" in out and "already exists" in out,
          "other tokenizations ignore the statistics folder (provenance unchanged: skipped)")

    # 7. The index cells' rows: mini-corpus with the statistics of the source files = full sections
    equal_internal, outcomes, old_outcomes = True, {}, None
    for name in FILE_STATISTICS_TOKENIZATIONS:
        full_rows = dataset_rows(get_tokenized_dataset_path(stats_tokenizations[name], data, EVAL_NAME), None)
        internal_rows = dataset_rows(get_tokenized_dataset_path(stats_tokenizations[name], data, "fullsec_internal"),
                                     None)
        equal_internal &= set(compare_rows(full_rows, internal_rows).values()) == {"identical"}
        mini_rows = dataset_rows(get_tokenized_dataset_path(stats_tokenizations[name], data, MINICORPUS_NAME),
                                 index_cells)
        outcomes[name] = pd.Series(compare_rows(mini_rows, full_rows)).value_counts().to_dict()
        if name == "pearson_residuals_no_norm_rank":
            old_outcomes = pd.Series(compare_rows({cell: old_pearson[cell] for cell in index_cells},
                                                  full_rows)).value_counts().to_dict()
    check(equal_internal, "full sections: the rows with the statistics of the files themselves are those without "
                          "(the evaluation set's datasets of these tokenizations equal the earlier ones)")
    check(all(set(counts) <= {"identical", "rounding"} and sum(counts.values()) == paths["n_index"]
              for counts in outcomes.values()),
          f"every index cell's mini-corpus row equals its row of the full sections: tokens, coordinates, special "
          f"values exactly, values up to float rounding ({outcomes})")
    check(set(old_outcomes) - {"identical", "rounding"}, f"without the statistics, the Pearson residual rows of the "
                                                         f"mini-corpus files differ ({old_outcomes})")

    # 8. Index splits and the run configs of the 18 rows with the new datasets
    status, out = run(["write_minicorpus_index_splits.py", "--plan_file_path", str(paths["mini_plan"]),
                       "--data_directory_path", str(data), "--minicorpus_name", MINICORPUS_NAME])
    check(status == 0 and "Index splits written: 6, kept: 4, datasets not tokenized yet: 12 (" in out,
          "index splits of the 6 new datasets; the others are kept")
    from terra.datasets.utils import prepare_dataset
    from terra.tokenizers.params import reconcile_tokenizer_params
    config_files = []
    for name in FILE_STATISTICS_TOKENIZATIONS:
        config = configs[f"{name}_1"]
        data_config = dict(config["data"])
        with contextlib.redirect_stderr(io.StringIO()):
            reconcile_tokenizer_params(data_config)
        train, val, test = prepare_dataset({"data": data_config, "meta": config["meta"]}, train_mode=False)
        check(val is None and test is None and len(train) == paths["n_index"]
              and set(train["cell_id"]) == set(index_cells)
              and not set(data_config) - set(config["data"]) - {"stable_rank_ties", "rank_tie_break_norm_factor",
                                                                 "zero_expr_from_raw_counts", "seurat_loess_span",
                                                                 "gcrd_basis_target_read_depth",
                                                                 "gcrd_target_read_depth_per_gene",
                                                                 "eliminate_stored_zeros", "pad_empty_neighbors",
                                                                 "aggregate_own_neighbors"},
              f"{name}_1: its run config reconciles with the new dataset and reads the index rows only")
        config_files.append(next(row.config_file_path for row in rows.values()
                                 if row.variant == name and row.replicate == 1))
    if cli.pinned_terra_src:
        script = ("import contextlib, io, sys, yaml\n"
                  "from terra.datasets.utils import prepare_dataset\n"
                  "from terra.tokenizers.params import reconcile_tokenizer_params\n"
                  "for path in sys.argv[1:]:\n"
                  "    config = yaml.safe_load(open(path))\n"
                  "    with contextlib.redirect_stderr(io.StringIO()):\n"
                  "        reconcile_tokenizer_params(config['data'])\n"
                  "    train, _, _ = prepare_dataset(config, train_mode=False)\n"
                  "    print('OK', len(train))\n")
        result = subprocess.run([sys.executable, "-c", script, *config_files], capture_output=True, text=True,
                                env={**os.environ, "PYTHONPATH": cli.pinned_terra_src, "PYTHONWARNINGS": "ignore"})
        reads = [line.split() for line in result.stdout.splitlines() if line.startswith("OK ")]
        check(result.returncode == 0 and len(reads) == 6 and {parts[1] for parts in reads} == {str(paths["n_index"])},
              f"the pinned TERRA ({cli.pinned_terra_src}) reconciles the 6 run configs with the new datasets and reads "
              f"their index rows ({(result.stdout + result.stderr).strip()[-200:]})")

    # 9. The job scripts with the file statistics env files
    argument_env_folder = write_test_env_files(root, paths, code_path, tools["argvenv"],
                                               Path(args.artifact_folder_path), name="env_copy_arguments")
    test_job_scripts(root, paths, tools, env_folder, argument_env_folder, code_path, folder, eval_folder, stats_plan)
    if cli.terra_repo:
        test_setup_code(root, Path(cli.terra_repo))


def test_loess_failure(root: Path, paths: dict):
    """A source file whose LOESS fit fails (11 cells, as the mini-corpus files on the farm) stops the statistics job
    after all files, with the list of the failed files; the record is not written."""
    import anndata as ad
    import scipy.sparse as sp
    from terra.preprocessors.normalizers import seurat_v3_statistics

    data = root / "loess" / "DATASETS"
    name = "loessmini"
    silver, sources = data / "silver" / name, data / "silver" / "sources"
    silver.mkdir(parents=True)
    sources.mkdir(parents=True)
    genes = [f"ENSG{i:011d}" for i in range(80)]
    rng = np.random.default_rng(5)
    n_cells = int(rng.integers(5, 15))
    few = rng.poisson(rng.uniform(0.01, 0.2), (n_cells, 80)).astype(np.float32)
    few[:, 0] = 1
    try:
        seurat_v3_statistics(sp.csr_matrix(few), loess_span=0.3)
    except ValueError:
        pass
    else:
        print("SKIP the LOESS failure: the fit of these cells succeeds with this skmisc.")
        return
    many = np.random.default_rng(6).poisson(np.exp(np.random.default_rng(7).normal(0, 1, 80)), (300, 80))
    entries, md5s = [], {}
    for batch, counts in enumerate([few, many.astype(np.float32)]):
        adata = ad.AnnData(X=sp.csr_matrix(counts),
                           obs=pd.DataFrame({"cell_id": [f"9_batch{batch}_{i}" for i in range(len(counts))]},
                                            index=[f"c{i}" for i in range(len(counts))]),
                           var=pd.DataFrame({"ensembl_id": genes}, index=genes))
        adata.write_h5ad(sources / f"source{batch}.h5ad")
        adata.write_h5ad(silver / f"9_batch{batch}.h5ad")
        entries.append({"section": f"9_batch{batch}", "part": None, "n_parts": 1,
                        "source_file": str(sources / f"source{batch}.h5ad"), "file": f"9_batch{batch}.h5ad",
                        "n_section_cells": len(counts)})
        md5s[f"9_batch{batch}.h5ad"] = file_md5(silver / f"9_batch{batch}.h5ad")
    (silver / MINICORPUS_PROVENANCE_FILE_NAME).write_text(json.dumps({"sections": entries,
                                                                      "silver_file_md5s": md5s}))
    folder = data / "silver" / f"{name}_file_statistics"
    command = statistics_command({"data": data, "mini_plan": paths["mini_plan"]}, "minicorpus", name, folder,
                                 root / "loess" / "plan.yaml")
    status, out = run(command)
    check(status != 0 and "LOESS fit (span 0.3) failed on 1 of 2 files" in out and "9_batch0: The Seurat v3 LOESS fit"
          in out and "source0.h5ad" in out and not (folder / FILE_STATISTICS_RECORD_FILE_NAME).exists()
          and (folder / "9_batch1.npz").exists(),
          "a failed LOESS fit stops the job after all files, naming the file; no record")
    status, out = run(command)
    check(status != 0 and "--overwrite" in out, "the folder without record then needs --overwrite")


def test_job_scripts(root: Path, paths: dict, tools: dict, env_folder: Path, argument_env_folder: Path, code_path: Path,
                     folder: Path, eval_folder: Path, stats_plan: Path):
    """submit_tokenization.sh, tokenize_dataset.lsf and compute_minicorpus_file_statistics.lsf with the file
    statistics env files (copies with the test's folders; `argument_env_folder`: with a venv whose python prints its
    arguments), a fake bsub and venvs."""
    log = root / "fake_bsub.log"
    environment = {**os.environ, "PATH": f"{tools['bin']}:{os.environ['PATH']}", "FAKE_BSUB_LOG": str(log),
                   "PYTHONWARNINGS": "ignore"}

    def submit(env_name, **extra):
        log.unlink(missing_ok=True)
        result = subprocess.run(["bash", str(HERE / "submit_tokenization.sh"), str(env_folder / env_name), "standard"],
                                capture_output=True, text=True, env={**environment, **extra})
        return result.returncode, result.stdout + result.stderr, log.read_text() if log.exists() else ""

    record_path = folder / FILE_STATISTICS_RECORD_FILE_NAME
    record_path.rename(root / "record.moved")
    status, out, submitted = submit("minicorpus_sub0p1pct_file_statistics.env")
    check(status != 0 and "terra_file_statistics.json does not exist" in out and not submitted,
          "submit_tokenization.sh refuses until the statistics folder has its record")
    (root / "record.moved").rename(record_path)
    status, out, submitted = submit("minicorpus_sub0p1pct_file_statistics.env")
    check(status != 0 and "has no file statistics" in out and not submitted,
          "submit_tokenization.sh refuses a TERRA code folder without file statistics")
    (code_path / "src" / "terra" / "tokenizers" / "file_statistics.py").write_text("")
    status, out, submitted = submit("minicorpus_sub0p1pct_file_statistics.env")
    commit = env_values(env_folder / "minicorpus_sub0p1pct_file_statistics.env")[1]["TERRA_COMMIT"]
    check(status != 0 and f"CODE_VERSION (terra fake) is not terra {commit}" in out and not submitted,
          "submit_tokenization.sh refuses a TERRA code folder of another version than the env file's TERRA_COMMIT")
    (code_path / "CODE_VERSION").write_text(f"terra {commit}\n")
    status, out, submitted = submit("minicorpus_sub0p1pct_file_statistics.env", TERRA_COMMIT="0" * 40)
    check(status == 0 and "Tokenizations (standard): 1,2,3,4,5,6; gene sets: all_genes" in out
          and "-J corpus0p1ministats_tokenize_standard[1,2,3,4,5,6]%6" in submitted
          and f"FILE_STATISTICS_FOLDER_PATH={folder} " in submitted and f"PLAN_FILE_PATH={stats_plan} " in submitted
          and f"DATASET_NAME={MINICORPUS_NAME} " in submitted
          and f"GCRD_CONSTANTS={' '.join(map(str, CORPUS_GCRD_CONSTANTS))}" in submitted,
          "submit_tokenization.sh with the mini-corpus file statistics env file: the 6 tokenizations, the statistics "
          "folder, plan and gcrd constants passed to the jobs (TERRA_COMMIT of the env file, not of the shell)")
    status, out, submitted = submit("xhs1022_eval_minicorpus_file_statistics.env")
    check(status == 0 and "-J corpus0p1xhs1022ministats_tokenize_standard[1,2,3,4,5,6]%6" in submitted
          and f"FILE_STATISTICS_FOLDER_PATH={eval_folder} " in submitted and f"DATASET_NAME={EVAL_NAME} " in submitted
          and f"PLAN_FILE_PATH={stats_plan} " in submitted,
          "submit_tokenization.sh with the evaluation set's file statistics env file: its statistics folder, the same "
          "plan")
    status, out, submitted = submit("minicorpus_sub0p1pct.env", FILE_STATISTICS_FOLDER_PATH="/stale/value")
    check(status == 0 and "-J corpus0p1mini_tokenize_standard[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22]"
          in submitted and "FILE_STATISTICS_FOLDER_PATH=<unset>" in submitted,
          "submit_tokenization.sh with the mini-corpus env file: all 22 tokenizations, no statistics folder (also not "
          "from the submitting shell)")

    # tokenize_dataset.lsf passes the folder only when it is set
    lsf_environment = {**environment, "PLAN_FILE_PATH": str(stats_plan), "DATA_DIRECTORY_PATH": str(paths["data"]),
                       "DATASET_NAME": MINICORPUS_NAME, "SILVER_FILE_PATHS": "/a.h5ad /b.h5ad",
                       "NORM_FACTOR_FILE_PATH": str(paths["norm_copy"]),
                       "TOKEN_DICTIONARY_FILE_PATH": str(paths["token_dictionary"]), "CODE_PATH": str(code_path),
                       "ENV_PATH": str(tools["argvenv"]), "GENE_SET": "all_genes", "LSB_JOBINDEX": "3",
                       "GCRD_CONSTANTS": "1.5 0.25"}
    results = {}
    for label, extra in [("with", {"FILE_STATISTICS_FOLDER_PATH": str(folder)}), ("without", {})]:
        result = subprocess.run(["bash", str(HERE / "tokenize_dataset.lsf")], capture_output=True, text=True,
                                cwd=HERE, env={**lsf_environment, **extra})
        results[label] = (result.returncode, result.stdout)
    check(results["with"][0] == results["without"][0] == 0
          and f"--gcrd_constants 1.5 0.25 --file_statistics_folder_path {folder}\n" in results["with"][1]
          and "--tokenization_index 3 " in results["with"][1]
          and results["without"][1].rstrip().endswith("--gcrd_constants 1.5 0.25")
          and "--file_statistics_folder_path" not in results["without"][1],
          "tokenize_dataset.lsf passes --file_statistics_folder_path only when FILE_STATISTICS_FOLDER_PATH is set")

    # compute_minicorpus_file_statistics.lsf: the values of the file statistics env files
    outputs = {}
    for env_name in ["minicorpus_sub0p1pct_file_statistics.env", "xhs1022_eval_minicorpus_file_statistics.env",
                     "minicorpus_sub0p1pct.env"]:
        env_values_copy = env_values(argument_env_folder / env_name)[1]
        result = subprocess.run(["bash", str(HERE / "compute_minicorpus_file_statistics.lsf")], capture_output=True,
                                text=True, cwd=HERE,
                                env={**environment, "DATASET_ENV_FILE_PATH": str(argument_env_folder / env_name),
                                     "LSB_DJOB_NUMPROC": "8", "STATISTICS_OPTIONS": "--overwrite",
                                     "FILE_STATISTICS_MODE": "stale"})
        outputs[env_name] = (result.returncode, result.stdout + result.stderr, env_values_copy)
    status, out, values = outputs["minicorpus_sub0p1pct_file_statistics.env"]
    eval_status, eval_out, eval_values = outputs["xhs1022_eval_minicorpus_file_statistics.env"]
    check(status == eval_status == 0
          and f"compute_minicorpus_file_statistics.py --mode minicorpus --data_directory_path {paths['data']} "
              f"--dataset_name {MINICORPUS_NAME} --file_statistics_folder_path {folder} --source_plan_file_path "
              f"{paths['mini_plan']} --plan_file_path {stats_plan} --workers 8 --overwrite" in out
          and f"--mode sections --data_directory_path {paths['data']} --dataset_name {EVAL_NAME} "
              f"--file_statistics_folder_path {eval_folder} --source_plan_file_path {paths['mini_plan']} "
              f"--plan_file_path {stats_plan} --workers 8 --overwrite" in eval_out
          and values["CODE_PATH"] == eval_values["CODE_PATH"] == str(code_path),
          "compute_minicorpus_file_statistics.lsf runs the script with the env file's mode, dataset, folder and plans "
          "(not the submitting shell's mode)")
    status, out, _ = outputs["minicorpus_sub0p1pct.env"]
    check(status != 0 and "FILE_STATISTICS_FOLDER_PATH is not set" in out,
          "compute_minicorpus_file_statistics.lsf refuses an env file without file statistics")
    version = (code_path / "CODE_VERSION").read_text()
    (code_path / "CODE_VERSION").write_text("terra fake\n")
    result = subprocess.run(["bash", str(HERE / "compute_minicorpus_file_statistics.lsf")], capture_output=True,
                            text=True, cwd=HERE,
                            env={**environment, "LSB_DJOB_NUMPROC": "8", "DATASET_ENV_FILE_PATH": str(
                                argument_env_folder / "minicorpus_sub0p1pct_file_statistics.env")})
    (code_path / "CODE_VERSION").write_text(version)
    check(result.returncode != 0 and "CODE_VERSION (terra fake) is not terra " in result.stderr
          and "compute_minicorpus_file_statistics.py" not in result.stdout,
          "compute_minicorpus_file_statistics.lsf refuses a TERRA code folder of another version than TERRA_COMMIT")


def test_setup_code(root: Path, terra_repo: Path):
    """setup_code.sh with a file statistics env file exports its TERRA into its own folder and refuses a commit
    without file statistics."""
    commit = env_values(HERE / "datasets" / "minicorpus_sub0p1pct_file_statistics.env")[1]["TERRA_COMMIT"]
    pinned = env_values(HERE / "datasets" / "corpus_sub0p1pct.env")[1]["TERRA_COMMIT"]
    env_path = Path(sys.executable).parent.parent
    results = {}
    for label, terra_commit in [("stats", commit), ("pinned", pinned)]:
        env_file = root / f"setup_{label}.env"
        env_file.write_text(f'TERRA_COMMIT="{terra_commit}"\nCODE_PATH="{root / f"export_{label}"}"\n'
                            f'ENV_PATH="{env_path}"\nFILE_STATISTICS_FOLDER_PATH="{root / "statistics"}"\n')
        result = subprocess.run(["bash", str(HERE / "setup_code.sh"), str(env_file)], capture_output=True, text=True,
                                env={**os.environ, "REPO_PATH": str(terra_repo), "TERRA_URL": "/nonexistent",
                                     "PYTHONWARNINGS": "ignore"})
        results[label] = (result.returncode, result.stdout + result.stderr)
    stats_path = root / "export_stats"
    check(results["stats"][0] == 0 and (stats_path / "CODE_VERSION").read_text().strip() == f"terra {commit}"
          and (stats_path / "src" / "terra" / "tokenizers" / "file_statistics.py").is_file()
          and f"Pinned TERRA code at {stats_path}: terra {commit}" in results["stats"][1],
          f"setup_code.sh exports {commit[:7]} with file statistics into its own folder ({results['stats'][1][-150:]})")
    check(results["pinned"][0] != 0 and "file_statistics_folder_path is missing" in results["pinned"][1]
          and not (root / "export_pinned").exists(),
          f"setup_code.sh refuses {pinned[:7]} (no file statistics) for a file statistics env file")


def test_fill(root: Path, paths: dict, args, configs):
    import generate_corpus_ablation_runs as gen

    factors = pd.read_csv(paths["norm_factors"])
    for column in ["nonzero_mean", "mean", "gene_corrected_read_depth_nonzero_mean", "gene_corrected_read_depth_mean"]:
        factors.loc[factors["gene_id"] == f"ENSG{139:011d}", column] = np.nan
    nan_factors = root / "artifacts" / "nan_norm_factors.csv"
    factors.to_csv(nan_factors, index=False)
    fill_paths = dict(paths, norm_factors=nan_factors, norm_copy=root / "fill" / "copy.csv",
                      mini_plan=root / "fill" / "plan.yaml")
    command = build_command(fill_paths, root, "--overwrite")
    status, out = run(command)
    check(status != 0 and "--fill_undetected_factors" in out and "1 probed genes lack" in out,
          "NaN factors of a probed gene stop the build")
    factors.loc[factors["gene_id"] == f"ENSG{100:011d}", "mean"] = np.nan  # detected in training cells
    factors.to_csv(nan_factors, index=False)
    status, out = run(command + ["--fill_undetected_factors"])
    check(status != 0 and "detected in training cells" in out, "a detected gene's missing factor is never filled")
    factors.loc[factors["gene_id"] == f"ENSG{100:011d}", "mean"] = 1.5
    factors.to_csv(nan_factors, index=False)
    status, out = run(command + ["--fill_undetected_factors"])
    copy = pd.read_csv(fill_paths["norm_copy"])
    provenance = json.loads((paths["data"] / "silver" / MINICORPUS_NAME / MINICORPUS_PROVENANCE_FILE_NAME).read_text())
    check(status == 0 and (copy.loc[copy["gene_id"] == f"ENSG{139:011d}", "mean"] == 1.0).all()
          and provenance["norm_factors"]["filled"]["mean"] == [f"ENSG{139:011d}"]
          and provenance["norm_factors"]["copy_sha256"] != provenance["norm_factors"]["source_sha256"],
          "--fill_undetected_factors writes 1.0 for never-detected genes into the copy and records them")
    filled_args = argparse.Namespace(**{**vars(args), "minicorpus_norm_factor_file_path": str(fill_paths["norm_copy"]),
                                        "artifact_folder_path": str(root / "artifacts" / "campaign_filled")})
    with contextlib.redirect_stdout(io.StringIO()):
        gen.main(filled_args)
    manifest = pd.read_csv(Path(filled_args.artifact_folder_path) / "manifest.tsv", sep="\t")
    original = pd.read_csv(Path(args.artifact_folder_path) / "manifest.tsv", sep="\t")
    corpus_rows = manifest["source"] == "corpus"
    same_corpus = all(Path(a).read_text() == Path(b).read_text().replace(str(root / "artifacts" / "campaign"),
                                                                          str(root / "artifacts" / "campaign_filled"))
                      for a, b in zip(manifest.loc[corpus_rows, "config_file_path"],
                                      original.loc[corpus_rows, "config_file_path"]))
    filled = {f"{row.variant}_{row.replicate}": yaml.safe_load(open(row.config_file_path))
              for row in manifest.itertuples()}
    check(same_corpus and (manifest.loc[corpus_rows, "run_id"] == original.loc[corpus_rows, "run_id"]).all()
          and filled["mean_1"]["data"]["norm_factor_file_path"] == str(fill_paths["norm_copy"])
          and configs["mean_1"]["data"]["norm_factor_file_path"] == str(paths["norm_factors"])
          and filled["base_1"]["data"]["norm_factor_file_path"] == str(paths["norm_factors"]),
          "--minicorpus_norm_factor_file_path changes only the mini-corpus rows (corpus run ids unchanged)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scratch", default=None)
    parser.add_argument("--pinned_terra_src", default=None,
                        help="The campaign's pinned TERRA (src): also reconcile the run configs of the 18 rows with "
                             "the datasets made with file statistics and read their index rows with it.")
    parser.add_argument("--terra_repo", default=None,
                        help="A TERRA git checkout with the commits of the file statistics env file and of the "
                             "campaign: also test setup_code.sh with the file statistics env file.")
    cli = parser.parse_args()
    root = Path(cli.scratch or tempfile.mkdtemp(prefix="test_minicorpus_")).resolve()
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    test_units()
    test_split_units(root)
    paths = make_silver(root)
    paths.update(make_corpus(paths))
    paths.update({"norm_copy": paths["data"] / "tokenizer" / f"{MINICORPUS_NAME}_norm_factors.csv",
                  "mini_plan": root / "artifacts" / "minicorpus" / "minicorpus_plan.yaml"})
    check(paths["n_index"] > 0, f"synthetic corpus and subset ({paths['n_index']} index cells)")
    test_build(root, paths)
    args, configs = test_tokenize_and_splits(root, paths)
    if terra_has_file_statistics():
        test_file_statistics(root, paths, args, configs, cli)
    else:
        print("SKIP the file statistics tests: this TERRA has no terra.tokenizers.file_statistics (run them with the "
              "file statistics export first on PYTHONPATH).", flush=True)
    test_fill(root, paths, args, configs)
    print(f"\nAll {N_PASS} checks passed.")


if __name__ == "__main__":
    main()
