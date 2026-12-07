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
7. undetected genes: the build refuses NaN factors, --fill_undetected_factors fills them, and the generator's
   --minicorpus_norm_factor_file_path changes only the mini-corpus rows;
plus the derived plan, the factor columns, the tie classification of the check, the env files and Python 3.10 syntax.

Usage (about 3 minutes):
```bash
PYTHONPATH=/nfs/team361/sb75/terra_corpus_ablation/src python test_minicorpus.py [--scratch DIR]
```
"""

from __future__ import annotations

import argparse
import ast
import contextlib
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
sys.path.insert(0, str(HERE))
from ablation_utils import get_runs, get_tokenized_dataset_path, load_plan  # noqa: E402
from build_minicorpus import composition_file_path_of, needed_factor_columns, split_section_by_file  # noqa: E402
from check_minicorpus import MAX_ROUNDING_ULP, compare, ulp_distance  # noqa: E402
from diagnose_minicorpus_values import example_cell_ids  # noqa: E402
from corpus_ablation_utils import (CORPUS_GCRD_CONSTANTS, MINICORPUS_INDEX_COLUMN, MINICORPUS_INDEX_FILE_NAME,  # noqa: E402
                                   MINICORPUS_PROVENANCE_FILE_NAME, index_split_path, minicorpus_dataset_path,
                                   minicorpus_plan, minicorpus_tokenizations)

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
                 "test_minicorpus.py"]:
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
    test_fill(root, paths, args, configs)
    print(f"\nAll {N_PASS} checks passed.")


if __name__ == "__main__":
    main()
