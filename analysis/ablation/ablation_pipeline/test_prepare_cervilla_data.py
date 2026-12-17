"""
Offline end-to-end test of prepare_cervilla_data.py on a synthetic Cervilla bronze folder: Xenium bundles and CosMx flat
files in the layout of the Zenodo zips (the writers of analysis/data_preparation/test_cervilla_platform_data.py), two
tumours (Breast and Lung) on CosMx slide S1 and on the three Xenium kinds, cells of known classes in spatial patches. The
token dictionary, the corpus factors, the packaged corpus run and the export come from the campaign helpers of
test_corpus_eval.py. Checked:
1. labels: the 32 checks of the reference labels (cervilla_labels.py; synthetic sections of three noise levels), with
   the call-only rule of amendment B7 (cell_class = cell_class_call; label_cluster stored, its cluster majority only in
   the QC field call_vs_cluster_agreement; checked again on the silver files of 2, and with the true classes as
   clusters, where the R0 rule would change calls whatever Leiden does) and the label rule of the diagnostic's V0
   (diagnose_cervilla_labels.py; the V0 line that FARM_metatoken.md step 5 e expects);
2. the preparation: the silver obs, uns and obsm; cell ids 1022_batch<38+k>_<i> with the slots of the table; the CosMx
   FOVs (FOVs across a tumour boundary stop the script until --cosmx_fov_overrides names them: one is left out, one
   assigned to Lung; bladder FOVs stay unassigned; a FOV partly in the area of an overlapping rule is recorded for
   review, not blocking), cross-FOV duplicates removed and fov_edge set; genes without a finite tie_break_mean dropped;
   the labels (accuracy, the label genes present in every section); in_shared_area and the alignment QC (the CosMx
   shift relative to the tumour's rule minimum over every cell of the slide, taken before the overrides, with which
   the xmt1 truth is built: the straddling FOV overridden to Lung puts the Lung FOV cells 200 um below it, and the
   xmt1 Lung cells of the FOV boxes are the shared area; the QC records both minima and their offset; a section whose
   rule no cell satisfies is refused; a failing QC, and shared_area_applied only if every tumour passes); the
   corpus-overlap check (the dataset's own silver folder excluded, decoys compared and not flagged, a planted copy of a
   section, shifted and in px at 0.18 um/px, flagged with exit 1 and no .done, an unreadable file flagged, a dangling
   link listed, --overlap_only; linked folders followed: a copy rotated by 180 degrees behind a linked folder outside
   the roots flagged, a link loop ended; a copy of the dataset's own silver file excluded); a job that ends during the
   overlap check leaves the sections JSON (overlap check pending) and --overlap_only completes it; no foreign files;
   the sections JSON and label QC; .done last; refusals (slots of the table, marker table, an override of an unknown
   slide, a special value missing from the token dictionary, bronze manifest); the note of the overlap TSV (its first
   row) and record that the CosMx sections are tumour subsets of slides (slide-level copies fall outside the window);
3. end to end with the campaign's pinned TERRA: tokenize_corpus_eval_data.lsf (create_tokenized_dataset.py with the
   Cervilla config, then check_corpus_eval_dataset.py --include_special_tokens true) passes on the prepared silver files
   and writes corpus_eval_check.json; a planted wrong batch_value fails check (f).

Usage (about 5 minutes; --skip_tokenization leaves out 3, which needs TERRA, torch and wandb):
```bash
PYTHONPATH=/nfs/team361/sb75/terra_corpus_ablation/src python test_prepare_cervilla_data.py \
    --corpus_config /nfs/team361/sb75/terra_corpus_ablation/configs/model/hst_corpus_110m/hst_corpus_110m_knn10_seq256.yaml
```
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml

HERE = Path(__file__).resolve().parent
DATA_PREPARATION = HERE.parents[1] / "data_preparation"
SECTIONS_TABLE = HERE.parents[1] / "inference" / "metatoken_testbeds" / "cervilla_sections.tsv"
REGISTRY = SECTIONS_TABLE.parent / "registry.yaml"
N_PASS = 0


def check(condition, message):
    global N_PASS
    if not condition:
        raise AssertionError(message)
    N_PASS += 1
    print(f"PASS {message}", flush=True)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sys.path.insert(0, str(HERE))
import cervilla_labels as L  # noqa: E402

platform = load_module("test_cervilla_platform_data", DATA_PREPARATION / "test_cervilla_platform_data.py")
corpus_eval = load_module("test_corpus_eval", HERE / "test_corpus_eval.py")
prepare = load_module("prepare_cervilla_data", HERE / "prepare_cervilla_data.py")

DATASET = "cervilla_xc_3p"
TUMOURS = ("Breast", "Lung")
# Genes: the 91 label genes are vocabulary genes 0-90 of the campaign's token dictionary, OTHER01-29 genes 91-119;
# OTHER29 gets no finite tie_break_mean, NOFACTOR1 maps to an Ensembl id outside the vocabulary and the factors, and
# FCGR3A/B and UNMAPPED1 have no Ensembl id; the Multi-Tissue-like panels lack the label gene ADIPOQ
OTHER = [f"OTHER{i:02d}" for i in range(1, 30)]
GENE_MAP = {**{gene: f"ENSG{i:011d}" for i, gene in enumerate(L.LABEL_GENES)},
            **{gene: f"ENSG{91 + j:011d}" for j, gene in enumerate(OTHER)}, "NOFACTOR1": "ENSG90000000001"}
NAN_FACTOR_GENE = "OTHER29"
COSMX_PANEL = list(L.LABEL_GENES) + OTHER[:20] + [NAN_FACTOR_GENE, "NOFACTOR1", "FCGR3A/B", "UNMAPPED1"]
MT_PANEL = [gene for gene in L.LABEL_GENES if gene != "ADIPOQ"] + OTHER[:10] + [NAN_FACTOR_GENE, "NOFACTOR1"]
PRIME5K_PANEL = list(L.LABEL_GENES) + OTHER[:28] + [NAN_FACTOR_GENE, "NOFACTOR1"]
MARKER_GENES = {gene for genes in L.MARKERS.values() for gene in genes}
PATCHES = {
    "tumour": {"epithelial": 1.0},
    "stroma": {"stromal": 0.7, "endothelial": 0.3},
    "immune": {"T_NK": 0.4, "B": 0.15, "plasma": 0.15, "myeloid": 0.25, "mast": 0.05},
    "mixed": {"epithelial": 0.3, "stromal": 0.25, "endothelial": 0.1, "T_NK": 0.15, "myeloid": 0.15, "B": 0.05},
}
# CosMx slide S1: Breast FOVs 1-4 (y < 6.5 mm), Lung FOVs 5-8 (y > 6, x > 7.5), bladder FOVs 9-10 (no rule: by
# elimination), FOV 11 across the Breast boundary y = 6.5 mm (a problem until overridden: left out) and FOV 12 across
# the Lung boundary x = 7.5 mm (a problem until overridden: assigned to Lung, so the Lung FOV cells reach 200 um below
# the Lung rule minimum in x, the authors' reference of the CosMx shift); the patch of each FOV
S1_FOVS = {1: ((1.0, 1.0), "tumour"), 2: ((1.5, 1.0), "stroma"), 3: ((1.0, 1.5), "immune"), 4: ((1.5, 1.5), "mixed"),
           5: ((9.0, 8.0), "immune"), 6: ((9.5, 8.0), "tumour"), 7: ((9.0, 8.5), "stroma"), 8: ((9.5, 8.5), "mixed"),
           9: ((2.0, 8.0), "mixed"), 10: ((2.5, 8.0), "mixed"), 11: ((4.0, 6.3), "mixed"), 12: ((7.3, 8.0), "stroma")}
# The CosMx section of each FOV (12 by the override) and the cells per FOV (the Lung section keeps > 5 % fewer cells
# than the Breast one, so that a copy of one CosMx section is not compared with the other by the r and KS tests)
FOV_TUMOURS = {1: "Breast", 2: "Breast", 3: "Breast", 4: "Breast", 5: "Lung", 6: "Lung", 7: "Lung", 8: "Lung",
               12: "Lung"}
CELLS_PER_FOV = {1: 200, 2: 200, 3: 200, 4: 200, 5: 160, 6: 160, 7: 160, 8: 160, 9: 100, 10: 100, 11: 100, 12: 100}
N_DUPLICATES = 3


# ---------------------------------------------------------------- 1. the reference labels (32 checks)

def synthetic_label_section(seed, background, signal, extra_genes=200, n_per_patch=600):
    """Patches on a grid: tumour patch (epithelial), stroma patch (stromal 70 % + endothelial 30 %), immune patch
    (T_NK 40 %, B 15 %, plasma 15 %, myeloid 25 %, mast 5 %) and a mixed patch (all classes)."""
    rng = np.random.default_rng(seed)
    genes = list(L.LABEL_GENES) + [f"OTHER{i}" for i in range(extra_genes)]
    gi = {g: i for i, g in enumerate(genes)}
    truth, xy, patch_of = [], [], []
    for p, (name, comp) in enumerate(PATCHES.items()):
        cls = rng.choice(list(comp), size=n_per_patch, p=np.array(list(comp.values())) / sum(comp.values()))
        ox, oy = (p % 2) * 2000.0, (p // 2) * 2000.0
        xy.append(np.c_[ox + rng.uniform(0, 600, n_per_patch), oy + rng.uniform(0, 600, n_per_patch)])
        truth += list(cls)
        patch_of += [name] * n_per_patch
    truth = np.array(truth, dtype=object)
    n = len(truth)
    lam = np.full((n, len(genes)), background)
    lam[:, len(L.LABEL_GENES):] = 1.0  # non-label genes (panel content outside the 91)
    for i, cls in enumerate(truth):
        for g in L.MARKERS[cls]:
            lam[i, gi[g]] += signal * rng.uniform(0.3, 1.5)
    counts = rng.poisson(lam)
    a = ad.AnnData(X=sp.csr_matrix(counts.astype(np.int64)), var=pd.DataFrame(index=genes),
                   obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]))
    a.obsm["spatial"] = np.vstack(xy).astype(np.float32)
    return a, truth, np.array(patch_of)


def call_only_qc_ok(obs: pd.DataFrame, qc: dict) -> bool:
    """label_cluster is stored (qc n_clusters clusters) and the QC's call_vs_cluster_agreement is the agreement of the
    calls with the cluster majority on it (cluster_majority: QC only since amendment B7)."""
    calls = obs["cell_class_call"].astype(str).to_numpy().astype(object)
    clusters = obs["label_cluster"].astype(str).to_numpy().astype(object)
    low = obs["label_gene_counts"].to_numpy() < L.LABEL_CONSTANTS["min_label_counts"]
    majority, table = L.cluster_majority(calls, clusters, low)
    called = calls != L.UNASSIGNED
    return (len(set(clusters)) == qc["n_clusters"] == len(table) > 1
            and qc["call_vs_cluster_agreement"] == float((calls[called] == majority[called]).mean()))


def test_labels():
    for name, bg, sig in [("xenium_like", 0.02, 3.0), ("cosmx_like", 0.15, 3.0), ("prime5k_like", 0.02, 1.2)]:
        a, truth, patch = synthetic_label_section(1, bg, sig)
        obs, qc = L.label_section(a)
        lab = obs["cell_class"].astype(str).to_numpy()
        assigned = lab != L.UNASSIGNED
        acc = float((lab[assigned] == truth[assigned]).mean())
        print(name, "assigned share", round(assigned.mean(), 3), "accuracy", round(acc, 3), "clusters",
              qc["n_clusters"], "call/cluster agreement", round(qc["call_vs_cluster_agreement"], 3))
        check(assigned.mean() >= 0.7, f"labels: {name}: >= 70 % of cells assigned")
        check(acc >= 0.9, f"labels: {name}: >= 90 % of assigned cells get their true class")
        niche = obs["niche_class"].astype(str).to_numpy()
        for p, expected in [("tumour", "tumour-rich"), ("stroma", "stroma-rich"), ("immune", "immune-rich")]:
            share = float((niche[patch == p] == expected).mean())
            check(share >= 0.8, f"labels: {name}: {p} patch is {expected} for >= 80 % of its cells ({share:.2f})")
        check(float((niche[patch == "mixed"] == "mixed").mean()) >= 0.6, f"labels: {name}: the mixed patch is mostly "
                                                                         f"mixed")
        obs2, _ = L.label_section(a)
        check(obs2["cell_class"].astype(str).equals(obs["cell_class"].astype(str))
              and obs2["niche_class"].astype(str).equals(obs["niche_class"].astype(str)), f"labels: {name}: deterministic")
        # The call-only rule (amendment B7): cell_class is the call, niche_class follows from it; the Leiden clusters
        # are stored, and their majority is only compared with the calls (QC)
        calls = obs["cell_class_call"].astype(str).to_numpy().astype(object)
        niche_of_calls, _ = L.niche_classes(np.asarray(a.obsm["spatial"], dtype=np.float64), calls)
        check((lab == calls).all() and (niche == niche_of_calls).all(),
              f"labels: {name}: cell_class = cell_class_call on every cell (B7) and niche_class follows from it")
        check(call_only_qc_ok(obs, qc), f"labels: {name}: label_cluster stored ({qc['n_clusters']} clusters); "
                                        f"call_vs_cluster_agreement = the calls vs its cluster majority (QC only)")
    # The same without Leiden, whose clusters differ between environments: with the true classes as the clusters (pure
    # clusters) the R0 cluster majority would change cells of both sections, so a label_section that went back to it
    # fails here whatever Leiden does; label_section keeps every call
    leiden_clusters, r0_changed, kept_calls = L.leiden_clusters, [], []
    try:
        for name, bg, sig in [("cosmx_like", 0.15, 3.0), ("prime5k_like", 0.02, 1.2)]:
            a, truth, _ = synthetic_label_section(1, bg, sig)
            L.leiden_clusters = lambda x, c=L.LABEL_CONSTANTS, truth=truth: truth.astype(str)
            obs, _ = L.label_section(a)
            calls = obs["cell_class_call"].astype(str).to_numpy().astype(object)
            clusters = obs["label_cluster"].astype(str).to_numpy().astype(object)
            low = obs["label_gene_counts"].to_numpy() < L.LABEL_CONSTANTS["min_label_counts"]
            r0_changed.append(int((L.cluster_majority(calls, clusters, low)[0] != calls).sum()))
            kept_calls.append(bool((clusters == truth.astype(str)).all()
                                   and (obs["cell_class"].astype(str).to_numpy() == calls).all()))
    finally:
        L.leiden_clusters = leiden_clusters
    check(all(kept_calls) and min(r0_changed) > 0,
          f"labels: the true classes as clusters (no Leiden): cell_class = cell_class_call on cosmx_like and "
          f"prime5k_like, where the R0 cluster majority would change {r0_changed[0]} / {r0_changed[1]} cells")
    # final_classes keeps every call: one cluster of 24 epithelial calls, one T_NK call and one Unassigned cell (R0:
    # all 26 cells epithelial)
    calls = np.array(["epithelial"] * 24 + ["T_NK", L.UNASSIGNED], dtype=object)
    clusters, low = np.array(["0"] * 26, dtype=object), np.zeros(26, dtype=bool)
    final, cluster_final, cluster_table = L.final_classes(calls, clusters, low)
    majority, majority_table = L.cluster_majority(calls, clusters, low)
    check(final is not calls and list(final) == list(calls)
          and list(cluster_final) == list(majority) == ["epithelial"] * 26 and cluster_table.equals(majority_table),
          "labels: final_classes returns a copy of the calls unchanged, and the cluster majority with its table (QC)")
    # The diagnostic's V0 follows the label module under test: the call with final_classes, the R0 cluster majority
    # without it (exports before B7, e.g. e9a73020); its import sets sys.dont_write_bytecode, restored here. The V0
    # line that FARM_metatoken.md step 5 e expects is the one the diagnostic prints under the call rule
    write_bytecode = sys.dont_write_bytecode
    diagnose = load_module("diagnose_cervilla_labels", HERE / "diagnose_cervilla_labels.py")
    sys.dont_write_bytecode = write_bytecode
    r0_module = types.SimpleNamespace(cluster_majority=L.cluster_majority)
    rule, v0_final, _, _ = diagnose.v0_classes(L, calls, clusters, low, L.LABEL_CONSTANTS)
    rule_r0, v0_final_r0, v0_cluster_r0, _ = diagnose.v0_classes(r0_module, calls, clusters, low, L.LABEL_CONSTANTS)
    farm = (HERE.parents[1] / "inference" / "FARM_metatoken.md").read_text()
    check(diagnose.label_rule(L) == rule == diagnose.RULE_CALL and list(v0_final) == list(calls)
          and diagnose.label_rule(r0_module) == rule_r0 == diagnose.RULE_MAJORITY
          and list(v0_final_r0) == list(v0_cluster_r0) == ["epithelial"] * 26
          and f"V0 SELF-CHECK PASS (label rule: {diagnose.RULE_TEXT[diagnose.RULE_CALL]};" in farm,
          "labels: the diagnostic's V0 rule is the label module's: the call with final_classes (B7), else the cluster "
          "majority (R0 exports); FARM_metatoken.md step 5 e expects its V0 line of the call rule")

    # low-information cells and a missing marker
    a, truth, _ = synthetic_label_section(2, 0.02, 3.0)
    X = a.X.tolil()
    X[:50, :len(L.LABEL_GENES)] = 0
    a.X = sp.csr_matrix(X)
    obs, qc = L.label_section(a)
    check((obs["cell_class"].astype(str).to_numpy()[:50] == L.UNASSIGNED).all(), "labels: low-information cells are "
                                                                                 "Unassigned")
    b = a[:, [g for g in a.var_names if g != "KIT"]].copy()
    obs, qc = L.label_section(b)
    check(qc["missing_label_genes"] == ["KIT"] and qc["marker_scaling"]["KIT"]["status"] == "absent",
          "labels: a label gene missing from a section is reported")


# ---------------------------------------------------------------- 2. synthetic bronze and the preparation

def draw_classes(patches, rng) -> np.ndarray:
    classes = []
    for patch in patches:
        composition = PATCHES[patch]
        classes.append(rng.choice(list(composition), p=np.array(list(composition.values())) / sum(composition.values())))
    return np.array(classes, dtype=object)


def expression(classes: np.ndarray, panel: list, rng, background: float, signal: float) -> np.ndarray:
    """Poisson counts: background on every gene, the class's markers raised; 12 filler counts per cell on non-marker
    genes with a factor, so that every cell keeps >= 10 genes after the harmonization."""
    gi = {gene: i for i, gene in enumerate(panel)}
    lam = np.full((len(classes), len(panel)), background)
    for i, cls in enumerate(classes):
        for gene in L.MARKERS[cls]:
            if gene in gi:
                lam[i, gi[gene]] += signal * rng.uniform(0.3, 1.5)
    counts = rng.poisson(lam).astype(np.int64)
    filler = [gi[gene] for gene in panel if gene in GENE_MAP and gene not in MARKER_GENES
              and gene not in (NAN_FACTOR_GENE, "NOFACTOR1")]
    for i in range(len(classes)):
        counts[i, rng.choice(filler, 12, replace=False)] += 1
    return counts


def patch_layout(n_per_patch: int, rng) -> tuple[np.ndarray, np.ndarray]:
    xy, patches = [], []
    for p, name in enumerate(PATCHES):
        ox, oy = (p % 2) * 2000.0, (p // 2) * 2000.0
        xy.append(np.c_[ox + rng.uniform(0, 600, n_per_patch), oy + rng.uniform(0, 600, n_per_patch)])
        patches += [name] * n_per_patch
    return np.vstack(xy), np.array(patches)


def build_bronze(root: Path, table: pd.DataFrame, rng) -> dict:
    """The extracted files of the synthetic zips, the downloader's manifest, and the truth: the class of every cell
    (by original cell id), the patch of the patch-layout sections and the FOV box of every xmt1 cell."""
    bronze = root / "bronze"
    shutil.rmtree(bronze, ignore_errors=True)
    extracted = bronze / "extracted"
    truth, patch_truth, fov_truth = {}, {}, {}
    # CosMx slide S1 (both tumours, the bladder and the problem FOVs) with cross-FOV duplicates
    frames = []
    for fov, (origin, patch) in S1_FOVS.items():
        cells = platform.cosmx_layout({fov: origin}, CELLS_PER_FOV[fov], rng)
        cells["patch"] = patch
        frames.append(cells)
    cells = pd.concat(frames, ignore_index=True)
    duplicates = cells[cells["fov"] == 1].iloc[:N_DUPLICATES].copy()
    duplicates["fov"] = 2
    duplicates["cell_ID"] = np.arange(1, N_DUPLICATES + 1) + 1000
    cells["duplicate"] = False
    duplicates["duplicate"] = True
    cells = pd.concat([cells, duplicates], ignore_index=True)
    classes = draw_classes(cells["patch"], rng)
    counts = expression(classes, COSMX_PANEL, rng, 0.15, 3.0)
    counts[cells["duplicate"].to_numpy()] = 0
    counts[cells["duplicate"].to_numpy(), 0] = 1
    platform.write_cosmx_slide(extracted / "cosmx_CxAms124S1", "CxAms124S1", cells, COSMX_PANEL, counts, rng)
    truth["cosmx"] = dict(zip([f"CxAms124S1_{f}_{c}" for f, c in zip(cells["fov"], cells["cell_ID"])], classes))
    # xmt1: serial sections aligned with the CosMx FOVs of each section by the authors' transform (the CosMx shift
    # relative to the tumour's rule minimum over every cell of the slide; the FOV boxes from the section's FOV cells)
    for tumour in ("Breast", "Lung"):
        fovs = [fov for fov, fov_tumour in FOV_TUMOURS.items() if fov_tumour == tumour]
        mask = cells["fov"].isin(fovs).to_numpy() & ~cells["duplicate"].to_numpy()
        xy, drawn_in = platform.aligned_xenium_xy(cells.loc[mask, ["x_slide_mm", "y_slide_mm"]].to_numpy(),
                                                  cells.loc[mask, "fov"].to_numpy(), tumour, rng,
                                                  reference_min_mm=platform.rule_min_mm(cells, tumour))
        patch_of_fov = {fov: patch for fov, (_, patch) in S1_FOVS.items()}
        xenium_classes = draw_classes([patch_of_fov.get(fov, "mixed") for fov in drawn_in], rng)
        barcodes = platform.write_xenium_bundle(extracted / f"xenium_{tumour}", MT_PANEL,
                                                expression(xenium_classes, MT_PANEL, rng, 0.02, 3.0), xy, "hMulti_v1",
                                                rng, segmentation="Nucleus Expansion")
        truth[f"xmt1_{tumour.lower()}"] = dict(zip(barcodes, xenium_classes))
        fov_truth[f"xmt1_{tumour.lower()}"] = dict(zip(barcodes, drawn_in))
    # xmt2 and x5k: patch layouts
    for kind, prefix, panel, design_id, signal in (("xmt2", "xeniumMT_", MT_PANEL, "hMulti_v1", 3.0),
                                                   ("x5k", "xenium5K_", PRIME5K_PANEL, "hAtlas_v1.1", 1.5)):
        for tumour in TUMOURS:
            xy, patches = patch_layout(300, rng)
            section_classes = draw_classes(patches, rng)
            barcodes = platform.write_xenium_bundle(extracted / f"{prefix}{tumour}", panel,
                                                    expression(section_classes, panel, rng, 0.02, signal), xy,
                                                    design_id, rng)
            truth[f"{kind}_{tumour.lower()}"] = dict(zip(barcodes, section_classes))
            patch_truth[f"{kind}_{tumour.lower()}"] = dict(zip(barcodes, patches))
    pinned = {name: (record, md5) for record, name, _, md5 in prepare.downloader.FILES}
    entries = []
    for name in sorted(set(table["zip"])):
        stem = name.removesuffix(".zip")
        entries.append({"record": pinned[name][0], "name": name, "md5": pinned[name][1], "md5_verified": True,
                        "extracted": sorted(f"extracted/{stem}/{path.name}" for path in (extracted / stem).iterdir())})
    (bronze / "download_manifest.json").write_text(json.dumps({"files": entries}, indent=2))
    return {"bronze": bronze, "truth": truth, "patch_truth": patch_truth, "fov_truth": fov_truth, "cells": cells}


def write_h5ad(file_path: Path, X, var_ids, xy, assay=None):
    """A corpus-like silver file for the overlap check."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    adata = ad.AnnData(X=sp.csr_matrix(X), var=pd.DataFrame({"ensembl_id": var_ids},
                                                            index=[f"G{i}" for i in range(len(var_ids))]),
                       obsm={"spatial": np.asarray(xy, dtype=np.float32)})
    if assay is not None:
        adata.uns["assay"] = assay
    adata.write_h5ad(file_path)


def write_decoys(folder: Path, rng):
    """Corpus silver files of the overlap check that must not be flagged: a Xenium file and a file without assay of
    similar size (compared), a CosMx file of the CosMx sections' size (compared at the px scales) and a small file
    (no candidate)."""
    ids = list(GENE_MAP.values())[:100]
    for name, n, assay, scale in [("xhb_decoy-1b_1p/xhb_decoy_batch0.h5ad", 1300, "xenium", 1.0),
                                  ("noassay_decoy/noassay_decoy.h5ad", 1150, None, 1.0),
                                  ("chc_decoy-1b_1p/chc_decoy_batch0.h5ad", 720, "cosmx", 1 / 0.18),
                                  ("xhl_far-1b_1p/xhl_far_batch0.h5ad", 100, "xenium", 1.0)]:
        rates = np.exp(rng.normal(-1, 1.2, len(ids)))
        write_h5ad(folder / name, rng.poisson(rates, (n, len(ids))), ids, rng.uniform(0, 3000, (n, 2)) * scale, assay)


def run_prepare(paths: dict, overrides=None, roots=None, overlap_only=False, table=None, marker_table=None,
                bronze=None) -> tuple:
    args = types.SimpleNamespace(
        bronze_directory_path=str(bronze or paths["bronze"]), sections_table_file_path=str(table or paths["table"]),
        dataset_name=DATASET, silver_directory_path=str(paths["silver"]),
        gene_mapping_dict_file_path=str(paths["gene_map"]), token_dictionary_file_path=str(paths["token_dict"]),
        norm_factor_file_path=str(paths["factors"]), batch_token_dataset_id=1022, n_special_values=1448,
        cosmx_fov_overrides=str(overrides) if overrides else None,
        marker_table_file_path=str(marker_table or HERE / L.MARKER_TABLE_FILE_NAME),
        overlap_silver_roots=[str(root) for root in (roots if roots is not None else paths["roots"])],
        overlap_only=overlap_only, min_genes=10)
    log, outcome = io.StringIO(), 0
    with contextlib.redirect_stdout(log):
        try:
            prepare.main(args)
        except SystemExit as e:
            outcome = e.code
        except Exception as e:  # noqa: BLE001 (the refusal is the result)
            outcome = e
    return outcome, log.getvalue()


def test_preparation(root: Path, campaign: dict) -> dict:
    rng = np.random.default_rng(11)
    table = pd.read_csv(SECTIONS_TABLE, sep="\t", dtype=str, keep_default_na=False)
    # match_token_section (rule R1-f) is written by the R1 commit (status registered) from registry.yaml
    # r1.cervilla_match; the drafts (R0, the R1 candidate) leave it empty
    registry = yaml.safe_load(REGISTRY.read_text())
    draft = registry["status"] == "draft"
    match = dict(zip(table["section"], table["match_token_section"]))
    check(len(table) == 12 and list(table["batch_id"]) == [f"1022_batch{38 + k}" for k in range(12)]
          and list(table["borrowed_slot"]) == [f"spv_1022_batch{38 + k}" for k in range(12)]
          and table["section"].tolist() == [f"{platform_}_{tumour}" for platform_ in ("cosmx", "xmt1", "xmt2", "x5k")
                                            for tumour in ("breast", "lung", "colorectal")]
          and set(table["embed_cap"]) == {"1000"}
          and match == (dict.fromkeys(match, "") if draft else (registry.get("r1") or {}).get("cervilla_match"))
          and table.set_index("section").loc["cosmx_breast", "role"] == "primary"
          and table.set_index("section").loc["x5k_lung", "in_contrasts"] == "cervilla_mt_vs_5k",
          "the sections table: 12 sections with the borrowed slots spv_1022_batch38-49, roles, caps and contrasts; "
          + ("match_token_section empty (registry.yaml status draft)" if draft
             else "match_token_section = registry.yaml r1.cervilla_match (R1-f)"))
    test_table = table[table["tumour"].isin(TUMOURS)]
    paths = {"table": root / "cervilla_sections_test.tsv", "silver": campaign["data"] / "silver" / DATASET,
             "gene_map": root / "gene_map.pkl", "token_dict": campaign["token_dictionary_path"],
             "factors": campaign["factors"], "decoys": root / "corpus_silver_decoys"}
    test_table.to_csv(paths["table"], sep="\t", index=False)
    paths["gene_map"].write_bytes(pickle.dumps(GENE_MAP))
    factors = pd.read_csv(campaign["factors"])
    factors.loc[factors["gene_id"] == GENE_MAP[NAN_FACTOR_GENE], "tie_break_mean"] = np.nan
    factors.to_csv(campaign["factors"], index=False)
    built = build_bronze(root, test_table, rng)
    paths["bronze"] = built["bronze"]
    write_decoys(paths["decoys"], rng)
    paths["roots"] = [campaign["data"] / "silver", paths["decoys"]]
    out = {"sections": paths["silver"].parent / f"{DATASET}_sections.json",
           "label_qc": paths["silver"].parent / f"{DATASET}_label_qc.tsv",
           "overlap": paths["silver"].parent / f"{DATASET}_overlap_check.tsv",
           "done": paths["silver"].parent / f"{DATASET}.done"}

    # Refusals before anything is read: a foreign file in the silver folder; then the FOV across the boundary
    paths["silver"].mkdir(parents=True, exist_ok=True)
    (paths["silver"] / "notes.txt").write_text("not a section")
    outcome, _ = run_prepare(paths)
    check(isinstance(outcome, FileExistsError) and "did not write" in str(outcome),
          "prep: a foreign file in the silver folder is refused (the tokenizer reads every h5ad file below it)")
    (paths["silver"] / "notes.txt").unlink()
    outcome, _ = run_prepare(paths)
    check(isinstance(outcome, ValueError) and "FOVs with a problem" in str(outcome) and "'11'" in str(outcome)
          and "'12'" in str(outcome) and "--cosmx_fov_overrides" in str(outcome) and not out["done"].exists(),
          "prep: a CosMx FOV across a tumour boundary stops the script until an override names it")

    # The preparation (FOV 11 left out and FOV 12 assigned to Lung by the overrides; a stale file of an earlier section
    # list is removed)
    overrides = root / "fov_overrides.tsv"
    overrides.write_text("slide\tfov\ttumour\nCxAms124S1\t11\tnone\nCxAms124S1\t12\tLung\n")
    stale = paths["silver"] / f"{DATASET}_cosmx_ovarian.h5ad"
    shutil.copy(paths["decoys"] / "xhl_far-1b_1p" / "xhl_far_batch0.h5ad", stale)
    outcome, log = run_prepare(paths, overrides=overrides)
    if outcome != 0:
        print(log[-6000:])
    check(outcome == 0 and out["done"].exists(), "prep: the preparation runs and writes its .done file")
    files = sorted(path.name for path in paths["silver"].iterdir())
    check(files == sorted(f"{DATASET}_{section}.h5ad" for section in test_table["section"]) and not stale.exists()
          and "Removing" in log, "prep: one silver file per section and nothing else (a stale section file removed)")
    summary = json.loads(out["sections"].read_text())
    adatas = {section: ad.read_h5ad(paths["silver"] / f"{DATASET}_{section}.h5ad") for section in test_table["section"]}
    rows = test_table.set_index("section")
    first = prepare.FIRST_OBS_COLUMNS
    ok = []
    for section, adata in adatas.items():
        row = rows.loc[section]
        platform_columns = prepare.COSMX_OBS_COLUMNS if row["platform"] == "cosmx" else prepare.readers.XENIUM_QC_COLUMNS
        expected_columns = (first + [c for c in platform_columns if c in adata.obs] + ["fov_edge"]
                            + prepare.LABEL_OBS_COLUMNS + prepare.SHARED_AREA_OBS_COLUMNS)
        ok.append(list(adata.obs.columns) == expected_columns
                  and (row["platform"] != "cosmx" or all(c in adata.obs for c in prepare.COSMX_OBS_COLUMNS))
                  and (row["platform"] == "cosmx" or "segmentation_method" in adata.obs)
                  and set(adata.obsm) == {"spatial", "spatial_um"}
                  and adata.obs["section"].astype(str).eq(section).all()
                  and adata.obs["platform"].astype(str).eq(row["platform"]).all()
                  and adata.obs["panel"].astype(str).eq(row["panel"]).all()
                  and adata.obs["tumour"].astype(str).eq(row["tumour"]).all()
                  and all(adata.obs[c].dtype == bool for c in ("fov_edge", "fov_has_xenium", "in_shared_area")))
    check(all(ok), "prep: silver obs columns in order (identity, platform QC or CosMx columns, fov_edge, labels, "
                   "shared area) and obsm spatial / spatial_um")
    uns_ok = all(adata.uns["dataset_id"] == 1022 and adata.uns["batch"] == rows.loc[s, "uns_batch"]
                 and adata.uns["batch_slot"] == rows.loc[s, "borrowed_slot"]
                 and adata.uns["batch_slot_note"] == "borrowed untrained held-out slot; never keep it without the hook"
                 and (adata.uns["assay"], adata.uns["species"], adata.uns["tissue"], adata.uns["condition"])
                 == (rows.loc[s, "uns_assay"], "homo_sapiens", rows.loc[s, "uns_tissue"], rows.loc[s, "uns_condition"])
                 and adata.uns["section"] == s and adata.uns["platform"] == rows.loc[s, "platform"]
                 and set(adata.uns["provenance"]) >= {"zenodo_record", "zip", "zip_md5", "panel", "analyzer",
                                                      "segmentation", "run"}
                 and adata.uns["provenance"]["zip"] == rows.loc[s, "zip"]
                 and dict(adata.uns["label_constants"]) == L.LABEL_CONSTANTS
                 for s, adata in adatas.items())
    check(uns_ok, "prep: silver uns (dataset_id 1022, the table's batch slot and values, the slot note, provenance, "
                  "label constants)")
    check(all(adata.obs["cell_id"].is_unique and adata.obs["cell_id"].astype(str).str.fullmatch(
        rf"1022_{rows.loc[s, 'uns_batch']}_\d+").all() for s, adata in adatas.items()),
          "prep: cell ids 1022_batch<38+k>_<i> with the slot of the table")
    cosmx = adatas["cosmx_breast"]
    cells = built["cells"]
    breast_cells = cells[cells["fov"].isin([1, 2, 3, 4]) & ~cells["duplicate"]]
    check(cosmx.n_obs == len(breast_cells) and not cosmx.obs["original_cell_id"].astype(str).str.endswith(
        tuple(f"_2_{1000 + i}" for i in range(1, N_DUPLICATES + 1))).any()
          and 0 < cosmx.obs["fov_edge"].mean() < 0.1 and not adatas["xmt1_breast"].obs["fov_edge"].any()
          and summary["sections"][0]["preparation"]["cosmx_slide"]["n_duplicates_removed"] == N_DUPLICATES,
          f"prep: CosMx cross-FOV duplicates removed ({N_DUPLICATES}) and fov_edge set (False for Xenium)")
    lung = adatas["cosmx_lung"]
    check(set(cosmx.obs["fov"]) == {1, 2, 3, 4} and set(lung.obs["fov"]) == {5, 6, 7, 8, 12}
          and summary["sections"][0]["preparation"]["cosmx_slide"]["fovs_per_tumour"]
          == {"Breast": 4, "Lung": 5, "Bladder": 2}
          and summary["sections"][0]["preparation"]["cosmx_slide"]["overridden_fovs"] == {"11": "none", "12": "Lung"}
          and summary["sections"][0]["preparation"]["cosmx_slide"]["fovs_to_review"] == {},
          "prep: CosMx cells split by FOV into tumours; bladder FOVs and the FOV overridden to none are in no section, "
          "the FOV overridden to Lung is in cosmx_lung")
    # A FOV assigned to Breast but partly in the Lung area (the rules overlap at 6 < y < 6.5, x > 7.5): recorded for
    # review, not blocking; an override can change it
    review_cells = platform.cosmx_layout({1: (1.0, 1.0), 2: (9.0, 5.8), 3: (9.0, 8.0)}, 60, rng)
    review_folder = root / "review_slide"
    platform.write_cosmx_slide(review_folder, "CxAms124S1", review_cells, COSMX_PANEL,
                               expression(draw_classes(["mixed"] * len(review_cells), rng), COSMX_PANEL, rng, 0.15, 3.0),
                               rng)
    with contextlib.redirect_stdout(io.StringIO()) as review_log:
        reviewed, review_info = prepare.prepare_cosmx_slide(review_folder, "CxAms124S1", {})
        overridden, override_info = prepare.prepare_cosmx_slide(review_folder, "CxAms124S1",
                                                                {("CxAms124S1", "2"): "Lung"})
    check(set(review_info["fovs_to_review"]) == {"2"} and "partly in the area of ['Lung']" in review_info["fovs_to_review"]["2"]
          and set(reviewed.obs.loc[reviewed.obs["fov"] == 2, "tumour"]) == {"Breast"}
          and "FOVs to review" in review_log.getvalue() and override_info["fovs_to_review"] == {}
          and set(overridden.obs.loc[overridden.obs["fov"] == 2, "tumour"]) == {"Lung"},
          "prep: a CosMx FOV assigned to one rule but partly in the area of an overlapping rule is recorded for review "
          "(not blocking); an override changes it")
    # The rule minimum of each tumour (the reference of the CosMx shift) is taken over every cell of the slide that
    # satisfies the rule, before the overrides: the Lung minimum lies in the Breast FOV 2 (6 < y < 6.5 mm), 2 mm below
    # the Lung FOV 3, with or without the override that moves FOV 2 to Lung
    lung_min = platform.rule_min_mm(review_cells, "Lung")
    check(np.allclose(review_info["rule_minima"]["Lung"]["min_mm"], lung_min, atol=1e-9) and lung_min[1] < 6.1
          and np.allclose(review_info["rule_minima"]["Breast"]["min_mm"], platform.rule_min_mm(review_cells, "Breast"),
                          atol=1e-9)
          and override_info["rule_minima"] == review_info["rule_minima"],
          "prep: the rule minimum of each tumour is taken over every cell of the slide that satisfies the rule (a "
          "Breast FOV partly in the Lung area moves the Lung minimum), before the overrides")
    lung_row = types.SimpleNamespace(section="cosmx_lung", tumour="Lung", cosmx_slide="CxAms124S1")
    refusals = []
    for rule_minima in ({"Lung": {"min_mm": None, "n_cells": 0}}, {"Breast": {"min_mm": [1.0, 1.0], "n_cells": 9}}):
        try:
            prepare.cosmx_shared_area_input(overridden, {"rule_minima": rule_minima}, lung_row)
            refusals.append("")
        except ValueError as e:
            refusals.append(str(e))
    given = prepare.cosmx_shared_area_input(overridden, override_info, lung_row)
    check(all("satisfies the Lung rule" in refusal for refusal in refusals)
          and given["reference_min_mm"] == review_info["rule_minima"]["Lung"]["min_mm"],
          "prep: a CosMx section whose tumour rule no cell of the slide satisfies is refused (no reference of the "
          "CosMx shift; never the minimum of the FOV cells)")
    check(np.allclose(cosmx.obsm["spatial"], cosmx.obs[["CenterX_global_px", "CenterY_global_px"]].to_numpy(), atol=0.01)
          and np.allclose(cosmx.obsm["spatial_um"], cosmx.obs[["x_slide_mm", "y_slide_mm"]].to_numpy() * 1000,
                          atol=0.05)
          and np.array_equal(adatas["x5k_lung"].obsm["spatial"], adatas["x5k_lung"].obsm["spatial_um"]),
          "prep: obsm['spatial'] in the corpus convention (CosMx global px, Xenium um), obsm['spatial_um'] in um")
    dropped = [entry["preparation"]["genes_without_finite_tie_break_mean"] for entry in summary["sections"]]
    check(all(sorted(genes) == sorted([NAN_FACTOR_GENE, "NOFACTOR1"]) for genes in dropped)
          and not any(gene in adata.var_names for adata in adatas.values()
                      for gene in (NAN_FACTOR_GENE, "NOFACTOR1", "FCGR3A/B", "UNMAPPED1"))
          and all(list(adata.var["ensembl_id"]) == [GENE_MAP[g] for g in adata.var_names] for adata in adatas.values()),
          "prep: genes without a finite tie_break_mean dropped (logged), genes without an Ensembl id dropped")
    check(all(adata.X.format == "csr" and np.issubdtype(adata.X.dtype, np.integer) and adata.X.has_canonical_format
              and (adata.X.data > 0).all() and (np.asarray(adata.X.getnnz(axis=1)) >= 10).all()
              for adata in adatas.values()),
          "prep: X canonical integer CSR without stored zeros, >= 10 genes per cell")

    # Labels
    common = [gene for gene in L.LABEL_GENES if gene != "ADIPOQ"]
    accuracies = {}
    for section, adata in adatas.items():
        truth = built["truth"][section if not section.startswith("cosmx") else "cosmx"]
        expected = adata.obs["original_cell_id"].astype(str).map(truth).to_numpy()
        labels_ = adata.obs["cell_class"].astype(str).to_numpy()
        assigned = labels_ != L.UNASSIGNED
        accuracies[section] = (round(float(assigned.mean()), 3), round(float((labels_[assigned] == expected[assigned])
                                                                             .mean()), 3))
    print(f"label (assigned share, accuracy) per section: {accuracies}")
    check(summary["label_genes"] == common and all(list(adata.uns["label_genes"]) == common for adata in adatas.values())
          and all(json.loads(adata.uns["label_qc"])["missing_label_genes"] == ["ADIPOQ"] for adata in adatas.values()),
          "prep: labels from the label genes present in every section (ADIPOQ, missing in the Multi-Tissue panels, is "
          "dropped everywhere)")
    check(all(share >= 0.5 and accuracy >= 0.8 for share, accuracy in accuracies.values())
          and all(set(adata.obs["cell_class"].astype(str)) <= set(L.CLASSES) | {L.UNASSIGNED}
                  and set(adata.obs["niche_class"].astype(str)) <= set(L.NICHE_CLASSES) | {L.UNASSIGNED}
                  for adata in adatas.values()),
          "prep: cell_class from the pre-registered markers (>= 50 % assigned, >= 80 % of them right), niche_class")
    patch_ok = []
    for section, patches in built["patch_truth"].items():
        adata = adatas[section]
        patch = adata.obs["original_cell_id"].astype(str).map(patches).to_numpy()
        niche = adata.obs["niche_class"].astype(str).to_numpy()
        patch_ok.append(float((niche[patch == "tumour"] == "tumour-rich").mean()) >= 0.7)
    check(all(patch_ok), "prep: the cells of a tumour patch are mostly tumour-rich (niche_class)")
    check(all((adata.obs["cell_class"].astype(str) == adata.obs["cell_class_call"].astype(str)).all()
              and call_only_qc_ok(adata.obs, json.loads(adata.uns["label_qc"])) for adata in adatas.values()),
          "prep: the silver files store the call-only labels (B7): cell_class = cell_class_call; label_cluster, with "
          "call_vs_cluster_agreement as its QC")

    # Shared area
    qc = summary["alignment_qc"]
    xmt1 = adatas["xmt1_breast"]
    drawn_in = xmt1.obs["original_cell_id"].astype(str).map(built["fov_truth"]["xmt1_breast"]).to_numpy()
    check(set(qc) == set(TUMOURS) and all(entry["pass"] and 1.1 < entry["ratio"] < 1.3 for entry in qc.values())
          and qc["Breast"]["n_shared_fovs"] == 4 and qc["Lung"]["n_shared_fovs"] == 5
          and summary["shared_area_applied"] is True
          and np.array_equal(xmt1.obs["in_shared_area"].to_numpy(), drawn_in != -1)
          and set(xmt1.obs.loc[drawn_in == -1, "cosmx_fov"].astype(str)) == {"out"}
          and cosmx.obs["in_shared_area"].all() and cosmx.obs["fov_has_xenium"].all()
          and not adatas["xmt2_breast"].obs["in_shared_area"].any()
          and set(adatas["x5k_breast"].obs["cosmx_fov"].astype(str)) == {""},
          "prep: in_shared_area of the xmt1 and CosMx cells and the alignment QC per tumour (ratio about 1.2: pass)")
    # The straddling FOV 12, overridden to Lung, puts the Lung FOV cells 200 um below the Lung rule minimum in x: the
    # CosMx shift is relative to the rule minimum (the authors' reference, with which the xmt1 truth is built), so every
    # xmt1 Lung cell drawn in a FOV box is in the shared area and the cells of FOV 12's box (which overlaps no other;
    # the boxes of adjacent FOVs share a 12 um band) get FOV 12 (with the minimum of the FOV cells, about 40 % of them
    # would fall outside every box)
    xmt1_lung = adatas["xmt1_lung"]
    drawn_lung = xmt1_lung.obs["original_cell_id"].astype(str).map(built["fov_truth"]["xmt1_lung"]).to_numpy()
    lung_fov = xmt1_lung.obs["cosmx_fov"].astype(str).to_numpy()
    lung_fov_set = cells.loc[cells["fov"].isin([5, 6, 7, 8, 12]), ["x_slide_mm", "y_slide_mm"]].to_numpy().min(axis=0)
    lung_rule = platform.rule_min_mm(cells, "Lung")
    breast_rule = platform.rule_min_mm(cells, "Breast")
    check(np.array_equal(xmt1_lung.obs["in_shared_area"].to_numpy(), drawn_lung != -1)
          and set(lung_fov[drawn_lung == -1]) == {"out"} and (drawn_lung == 12).sum() > 50
          and np.array_equal(lung_fov == "12", drawn_lung == 12)
          and np.allclose(qc["Lung"]["cosmx_rule_min_mm"], lung_rule, atol=1e-6)
          and np.allclose(qc["Lung"]["cosmx_fov_set_min_mm"], lung_fov_set, atol=1e-6)
          and np.allclose(qc["Lung"]["rule_min_offset_um"], (lung_fov_set - lung_rule) * 1000, atol=0.1)
          and qc["Lung"]["rule_min_offset_um"][0] < -150
          and np.allclose(qc["Breast"]["cosmx_rule_min_mm"], breast_rule, atol=1e-6)
          and qc["Breast"]["rule_min_offset_um"] == [0.0, 0.0]
          and np.allclose(summary["sections"][0]["preparation"]["cosmx_slide"]["rule_minima"]["Lung"]["min_mm"],
                          lung_rule, atol=1e-9),
          "prep: the CosMx shift of the shared area is relative to the tumour's rule minimum, not to the minimum of "
          "the FOV cells (a straddling FOV overridden to Lung): the xmt1 Lung cells drawn in a FOV box are the shared "
          "area, FOV 12's get FOV 12; the alignment QC records the FOV-set minimum, the rule minimum and their offset")
    small = {"cosmx_breast": ad.AnnData(obs=pd.DataFrame({"fov": [1] * 60 + [2] * 60}, index=[f"c{i}" for i in
                                                                                              range(120)])),
             "xmt1_breast": ad.AnnData(obs=pd.DataFrame({"original_cell_id": [f"x{i}" for i in range(100)]},
                                                        index=[f"x{i}" for i in range(100)]))}
    small_raw = {"cosmx_breast": {"slide_mm": np.vstack([rng.uniform([1, 1], [1.5, 1.5], (60, 2)),
                                                         rng.uniform([1.5, 1], [2, 1.5], (60, 2))]),
                                  "fov": np.array([1] * 60 + [2] * 60), "reference_min_mm": [1.0, 1.0]},
                 "xmt1_breast": {"xy_um": rng.uniform(0, 50000, (100, 2)),
                                 "original_cell_id": np.array([f"x{i}" for i in range(100)])}}
    small_table = test_table[test_table["section"].isin(["cosmx_breast", "xmt1_breast"])]
    with contextlib.redirect_stdout(io.StringIO()):
        failing = prepare.apply_shared_area(small, small_table, small_raw)
    check(not failing["Breast"]["pass"] and failing["Breast"]["ratio"] is None
          and not small["cosmx_breast"].obs["in_shared_area"].any(),
          "prep: a misaligned xmt1 section fails the alignment QC (shared_area_applied would be false)")
    passing = {tumour: {"pass": True} for tumour in TUMOURS}
    check(prepare.shared_area_rule(passing, test_table)
          and not prepare.shared_area_rule({**passing, "Lung": {"pass": False}}, test_table)
          and not prepare.shared_area_rule({"Breast": {"pass": True}}, test_table)
          and not prepare.shared_area_rule(passing, table),
          "prep: shared_area_applied (rule R1-d) only if the alignment QC passes for every tumour of the table (a "
          "failing or missing tumour: whole sections)")

    # Token dictionary, sections JSON, label QC, .done last
    token_dict = campaign["token_dict"]
    subtract = min(v for key, v in token_dict.items() if key.startswith("spv_")) - 2 - sum("cls" in key for key in token_dict)
    entries = {entry["section"]: entry for entry in summary["sections"]}
    check(summary["format"] == "terra_cervilla_sections_v1"
          and set(summary) >= {"sections", "alignment_qc", "shared_area_applied", "label_genes", "label_constants",
                               "markers", "overlap_check", "code", "inputs"}
          and all(set(entry) >= {"section", "batch_slot", "silver_file", "md5", "n_cells", "n_genes",
                                 "cell_class_counts", "niche_class_counts", "label_qc"} for entry in entries.values())
          and all(entries[s]["md5"] == corpus_eval.file_md5(paths["silver"] / f"{DATASET}_{s}.h5ad")
                  and entries[s]["batch_value"] == token_dict[rows.loc[s, "borrowed_slot"]] - subtract
                  and entries[s]["n_cells"] == adatas[s].n_obs for s in adatas)
          and summary["markers"] == L.MARKERS and summary["label_constants"] == L.LABEL_CONSTANTS
          and summary["overlap_check"]["file"] == str(out["overlap"]) and summary["overlap_check"]["n_flags"] == 0
          and summary["code"]["prepare_cervilla_data.py"] == corpus_eval.hashlib.sha1(
              (HERE / "prepare_cervilla_data.py").read_bytes()).hexdigest(),
          "prep: the sections JSON (format, per-section slot, md5, counts, batch value, label QC; alignment QC, labels, "
          "markers, overlap check, code, inputs)")
    label_qc = pd.read_csv(out["label_qc"], sep="\t")
    check(list(label_qc["section"]) == list(test_table["section"]) and "cell_class_epithelial" in label_qc
          and "niche_class_tumour-rich" in label_qc and (label_qc["n_label_genes"] == 90).all(),
          "prep: the label QC TSV, one row per section")
    done_time = out["done"].stat().st_mtime_ns
    done_lines = out["done"].read_text().splitlines()
    check(all(path.stat().st_mtime_ns <= done_time for path in [out["sections"], out["label_qc"], out["overlap"],
                                                                *paths["silver"].iterdir()])
          and sum(line.startswith("silver: ") for line in done_lines) == len(adatas)
          and all(entries[s]["md5"] in out["done"].read_text() for s in adatas),
          "prep: the .done file is written last and lists the silver files with their md5")

    # Overlap check: the own folder excluded, decoys compared, nothing flagged
    overlap = pd.read_csv(out["overlap"], sep="\t", keep_default_na=False)
    compared = overlap[overlap["status"] == "compared"]
    check(not overlap["candidate_file"].str.contains(f"/silver/{DATASET}/").any()
          and overlap.loc[overlap["status"] == "excluded (own silver folder)", "candidate_file"].tolist()
          == [str(paths["silver"])]
          and set(compared["candidate_file"].map(lambda p: Path(p).name)) == {"xhb_decoy_batch0.h5ad",
                                                                              "noassay_decoy.h5ad",
                                                                              "chc_decoy_batch0.h5ad"}
          and not compared["flagged"].astype(str).eq("True").any()
          and set(compared.loc[compared["candidate_file"].str.endswith("chc_decoy_batch0.h5ad"), "section"])
          == {"cosmx_breast", "cosmx_lung"}
          and not compared["candidate_file"].str.endswith("xhl_far_batch0.h5ad").any(),
          "prep: the overlap check compares the corpus files of the same (or no) assay and size (+-25 %), not the "
          "dataset's own folder; no decoy is flagged")
    # The limit of the window for the CosMx sections (tumour subsets of slides) is stated in the TSV (its first row)
    # and in the overlap record; a check without CosMx sections has no such note
    note = prepare.OVERLAP_COSMX_SLIDE_NOTE
    with contextlib.redirect_stdout(io.StringIO()):
        xenium_only = prepare.overlap_check({"xmt1_breast": prepare.section_overlap_summary(adatas["xmt1_breast"])},
                                            [str(root / "no_corpus_here")], [], root / "overlap_xenium_only.tsv")
    check(overlap.iloc[0]["section"] == "*" and overlap.iloc[0]["status"] == f"note: {note}"
          and overlap.iloc[0]["candidate_file"] == "" and str(overlap.iloc[0]["flagged"]) == "False"
          and overlap["status"].str.startswith("note: ").sum() == 1 and summary["overlap_check"]["note"] == note
          and all(text in note for text in ("CosMx sections are tumour subsets of slides", "slide-level copies",
                                            "about 3x n_obs", "+-25 % window"))
          and xenium_only["note"] is None
          and pd.read_csv(root / "overlap_xenium_only.tsv", sep="\t").empty,
          "prep: the overlap TSV (first row) and the overlap record state that the CosMx sections are tumour subsets "
          "of slides, so slide-level copies (about 3x n_obs) fall outside the +-25 % window (no note without CosMx)")

    # A planted copy of a section (shifted, in px at 0.18 um/px) is flagged: exit 1, no .done; --overlap_only reruns
    source = adatas["cosmx_breast"]
    planted = paths["decoys"] / "chl_copy-1b_1p" / "chl_copy_batch0.h5ad"
    write_h5ad(planted, source.X, source.var["ensembl_id"].to_numpy(),
               (np.asarray(source.obsm["spatial_um"], dtype=np.float64) + [1234.5, 777.0]) / 0.18, "cosmx")
    outcome, log = run_prepare(paths, overlap_only=True)
    overlap = pd.read_csv(out["overlap"], sep="\t", keep_default_na=False)
    flagged = overlap[overlap["flagged"].astype(str) == "True"]
    check(outcome == 1 and not out["done"].exists() and list(flagged["section"]) == ["cosmx_breast"]
          and flagged["candidate_file"].iloc[0] == str(planted.resolve())
          and float(flagged["jaccard"].iloc[0]) > 0.9 and flagged["jaccard_variant"].iloc[0] == "px*0.18"
          and flagged["flags"].iloc[0] == "jaccard,ks,detection_r"
          and json.loads(out["sections"].read_text())["overlap_check"]["n_flags"] == 1 and "FLAGGED" in log,
          "prep: the overlap check flags a planted copy of a section (shifted, px at 0.18 um/px): exit 1, no .done")
    planted.unlink()
    broken = paths["decoys"] / "broken-1b_1p" / "broken_batch0.h5ad"
    broken.parent.mkdir()
    broken.write_bytes(b"not an HDF5 file")
    outcome, log = run_prepare(paths, overlap_only=True)
    overlap = pd.read_csv(out["overlap"], sep="\t", keep_default_na=False)
    flagged = overlap[overlap["flagged"].astype(str) == "True"]
    check(outcome == 1 and not out["done"].exists() and list(flagged["flags"]) == ["unreadable"]
          and flagged["candidate_file"].iloc[0] == str(broken.resolve()),
          "prep: a corpus silver file that cannot be read is flagged too (it cannot be ruled out): exit 1")
    shutil.rmtree(broken.parent)
    dangling = paths["decoys"] / "links-1b_1p" / "gone_batch0.h5ad"
    dangling.parent.mkdir()
    dangling.symlink_to(root / "no_such_file.h5ad")
    outcome, log = run_prepare(paths, overlap_only=True)
    overlap = pd.read_csv(out["overlap"], sep="\t", keep_default_na=False)
    listed = overlap[overlap["candidate_file"] == str(dangling)]
    overlap_record = json.loads(out["sections"].read_text())["overlap_check"]
    check(outcome == 0 and out["done"].exists() and overlap_record["n_flags"] == 0
          and overlap_record["n_dangling_links"] == 1 and list(listed["status"]) == ["dangling link (no file)"]
          and list(listed["flagged"].astype(str)) == ["False"],
          "prep: --overlap_only reruns the check on the written silver files and writes the .done file; a dangling "
          "link (its file is gone) is listed, not flagged")
    shutil.rmtree(dangling.parent)

    # Linked folders are followed: a copy of a section (rotated by 180 degrees) in a dataset folder outside the roots,
    # linked into a root, is flagged; a link loop ends; a copy of this dataset's own silver file in a root is excluded
    elsewhere = root / "outside_roots" / "xhb_rotated-1b_1p"
    source = adatas["xmt1_breast"]
    write_h5ad(elsewhere / "xhb_rotated_batch0.h5ad", source.X, source.var["ensembl_id"].to_numpy(),
               [9000.0, 7000.0] - np.asarray(source.obsm["spatial_um"], dtype=np.float64), "xenium")
    link = paths["decoys"] / "xhb_rotated-1b_1p"
    link.symlink_to(elsewhere, target_is_directory=True)
    loop = paths["decoys"] / "loop-1b_1p" / "up"
    loop.parent.mkdir()
    loop.symlink_to(paths["decoys"], target_is_directory=True)
    own_copy = paths["decoys"] / DATASET / f"{DATASET}_x5k_lung.h5ad"
    own_copy.parent.mkdir()
    shutil.copy(paths["silver"] / f"{DATASET}_x5k_lung.h5ad", own_copy)
    outcome, log = run_prepare(paths, overlap_only=True)
    overlap = pd.read_csv(out["overlap"], sep="\t", keep_default_na=False)
    flagged = overlap[overlap["flagged"].astype(str) == "True"]
    record = json.loads(out["sections"].read_text())["overlap_check"]
    status = dict(zip(overlap["candidate_file"], overlap["status"]))
    check(outcome == 1 and not out["done"].exists() and list(flagged["section"]) == ["xmt1_breast"]
          and flagged["candidate_file"].iloc[0] == str((elsewhere / "xhb_rotated_batch0.h5ad").resolve())
          and float(flagged["jaccard"].iloc[0]) > 0.9
          and flagged["jaccard_variant"].iloc[0] == "um, x flipped, y flipped"
          and status.get(str(link)) == f"linked folder -> {elsewhere.resolve()}: followed (outside the roots)"
          and record["n_linked_folders_followed"] == 1 and record["n_linked_folders_outside_roots"] == 1
          and status.get(str(loop)) == f"linked folder -> {paths['decoys'].resolve()}: already screened",
          "prep: the overlap check follows linked folders (a copy rotated by 180 degrees, behind a linked folder "
          "outside the roots, is flagged) and ends link loops; the linked folders are listed")
    check((overlap["candidate_file"] == str(own_copy.resolve())).sum() == 1
          and status.get(str(own_copy.resolve()), "").startswith("excluded (own data")
          and record["n_excluded_own_data"] == 1 and record["n_files_read"] < record["n_files_screened"],
          "prep: a copy of this dataset's silver files in a corpus root is excluded (own data), not compared or "
          "flagged")
    for path in (link, loop.parent, own_copy.parent, elsewhere):
        if path.is_symlink():
            path.unlink()
        else:
            shutil.rmtree(path)

    # The job ends during the overlap check (here: when the check starts): the silver files, the label QC and the
    # sections JSON (overlap check pending) are there, no .done; --overlap_only completes the preparation
    overlap_check = prepare.overlap_check

    def killed(*args, **kwargs):
        raise SystemExit("TERM_RUNLIMIT: job killed after reaching LSF run time limit")

    prepare.overlap_check = killed
    try:
        outcome, log = run_prepare(paths, overrides=overrides)
    finally:
        prepare.overlap_check = overlap_check
    pending = json.loads(out["sections"].read_text())
    check(str(outcome).startswith("TERM_RUNLIMIT") and not out["done"].exists()
          and pending["overlap_check"] == {"status": "pending", "file": str(out["overlap"]), "n_flags": None}
          and out["label_qc"].exists() and "overlap check pending" in log
          and all(entry["md5"] == corpus_eval.file_md5(Path(entry["silver_file"])) for entry in pending["sections"]),
          "prep: a job that ends during the overlap check leaves the silver files, the label QC and the sections JSON "
          "(overlap check pending), and no .done")
    outcome, log = run_prepare(paths, overlap_only=True)
    completed = json.loads(out["sections"].read_text())
    check(outcome == 0 and out["done"].exists() and completed["overlap_check"]["status"] == "done"
          and completed["overlap_check"]["n_flags"] == 0 and completed["sections"] == pending["sections"]
          and "read in full" in log,
          "prep: --overlap_only then completes the preparation (the .done file)")

    # Refusals: slots of the table, the marker table, the bronze manifest
    for change, text in [({"uns_batch": "batch20", "batch_id": "1022_batch20", "borrowed_slot": "spv_1022_batch20"},
                          "is not held out"),
                         ({"uns_batch": "batch5", "batch_id": "1022_batch5", "borrowed_slot": "spv_1022_batch5"},
                          "is a labelled xhs1022 section"),
                         ({"borrowed_slot": "spv_1022_batch39"}, "do not match")]:
        bad = test_table.copy()
        for key, value in change.items():
            bad.loc[bad.index[0], key] = value
        bad.to_csv(root / "bad_table.tsv", sep="\t", index=False)
        try:
            prepare.read_sections_table(root / "bad_table.tsv", 1022)
            raised = ""
        except ValueError as e:
            raised = str(e)
        check(text in raised, f"prep: the sections table is refused: {text}")
    duplicated = pd.concat([test_table, test_table.iloc[[0]]])
    duplicated.to_csv(root / "bad_table.tsv", sep="\t", index=False)
    try:
        prepare.read_sections_table(root / "bad_table.tsv", 1022)
        raised = ""
    except ValueError as e:
        raised = str(e)
    check("duplicated batch_id" in raised, "prep: the sections table is refused: a slot used twice")
    markers = pd.read_csv(HERE / L.MARKER_TABLE_FILE_NAME, sep="\t", dtype=str, keep_default_na=False)
    markers.loc[markers["gene"] == "KIT", "class"] = "B"
    markers.to_csv(root / "bad_markers.tsv", sep="\t", index=False)
    outcome, _ = run_prepare(paths, overrides=overrides, marker_table=root / "bad_markers.tsv")
    check(isinstance(outcome, ValueError) and "marker table" in str(outcome) and out["done"].exists() is False,
          "prep: a marker table that differs from cervilla_labels.py is refused (the .done file is removed first)")
    typo = root / "fov_overrides_typo.tsv"
    typo.write_text("slide\tfov\ttumour\nCxAms124S1\t11\tnone\nCxAms124S2\t11\tnone\n")
    outcome, _ = run_prepare(paths, overrides=typo)
    check(isinstance(outcome, ValueError) and "['CxAms124S2']" in str(outcome),
          "prep: an override of a slide that no CosMx section of the table uses is refused (never ignored)")
    token_dict_missing = {key: value for key, value in campaign["token_dict"].items() if key != "spv_1022_batch41"}
    (root / "token_dict_missing.pkl").write_bytes(pickle.dumps(token_dict_missing))
    outcome, log = run_prepare({**paths, "token_dict": root / "token_dict_missing.pkl"}, overrides=overrides)
    check(isinstance(outcome, KeyError) and "xmt1_breast" in str(outcome) and "spv_1022_batch41" in str(outcome)
          and "== " not in log,
          "prep: a special value missing from the token dictionary (the xmt1_breast slot) is refused before any section "
          "is read")
    bronze_copy = root / "bronze_copy"
    shutil.copytree(built["bronze"], bronze_copy)
    manifest = json.loads((bronze_copy / "download_manifest.json").read_text())
    manifest["files"] = [entry for entry in manifest["files"] if entry["name"] != "xenium5K_Lung.zip"]
    (bronze_copy / "download_manifest.json").write_text(json.dumps(manifest))
    outcome, _ = run_prepare(paths, overrides=overrides, bronze=bronze_copy)
    check(isinstance(outcome, FileNotFoundError) and "xenium5K_Lung.zip" in str(outcome),
          "prep: a zip that the downloader did not MD5-check and extract is refused")
    outcome, log = run_prepare(paths, overlap_only=True)
    check(outcome == 0 and out["done"].exists(), "prep: the .done file again (--overlap_only) for the tokenization")
    return {"paths": paths, "out": out, "adatas": adatas, "table": test_table}


# ---------------------------------------------------------------- 3. tokenization and its check

def test_tokenization(root: Path, campaign: dict, prepared: dict):
    export = corpus_eval.make_export(root, campaign)
    pipeline = export / "analysis" / "ablation" / "ablation_pipeline"
    bin_folder = corpus_eval.stub_bin(root)
    env = {**os.environ, "WANDB_MODE": "offline", "WANDB_SILENT": "true", "PYTHONWARNINGS": "ignore",
           "PATH": f"{bin_folder}:{os.environ['PATH']}", "LSB_DJOB_NUMPROC": "2"}
    part_path = corpus_eval.run_tokenization(export, corpus_eval.REFERENCE_CONFIG, root / "work_part", env)
    corpus_path = Path(campaign["CORPUS_DATASET_PATH"])
    shutil.copytree(part_path, corpus_path)
    row = corpus_eval.row_of(campaign, "base")
    corpus_eval.package(row, campaign["token_dict"], 0)
    env_file = campaign["envs"] / corpus_eval.CERVILLA_ENV
    shutil.copy(HERE / "datasets" / corpus_eval.CERVILLA_ENV, env_file)
    values = corpus_eval.source_env(env_file, ["EVAL_CORPUS_DATASET_PATH", "LABEL_FILE_PATHS"])
    eval_path = Path(values["EVAL_CORPUS_DATASET_PATH"])
    label_files = values["LABEL_FILE_PATHS"].split()
    result = subprocess.run(["bash", "tokenize_corpus_eval_data.lsf"], capture_output=True, text=True, cwd=pipeline,
                            env={**env, "EVAL_ENV_FILE_PATH": str(env_file)})
    output = result.stdout + result.stderr
    n_cells = sum(adata.n_obs for adata in prepared["adatas"].values())
    if result.returncode != 0:
        print(output[-6000:])
    check(result.returncode == 0 and "PASS config:" in output and "PASS (a) tokenizer record" in output
          and "PASS (b) reconcile_tokenizer_params: the configs of 1 packaged" in output
          and f"PASS (c) cells: {n_cells} rows" in output and "PASS (e) input files" in output
          and "PASS (f) special token values" in output
          and (eval_path / corpus_eval.CORPUS_EVAL_CHECK_FILE_NAME).exists()
          and json.loads((eval_path / corpus_eval.CORPUS_EVAL_CHECK_FILE_NAME).read_text())["include_special_tokens"]
          is True and (eval_path / corpus_eval.CORPUS_EVAL_PROVENANCE_FILE_NAME).exists()
          and sorted(label_files) == sorted(str(path) for path in prepared["paths"]["silver"].glob("*.h5ad")),
          f"tokenization: create_tokenized_dataset.py with the Cervilla config, then check_corpus_eval_dataset.py "
          f"--include_special_tokens true passes on the prepared silver files ({n_cells} rows)")
    record = json.loads((eval_path / "terra_tokenizer_params.json").read_text())
    columns = json.loads((eval_path / "dataset_info.json").read_text())["features"]
    check(record["include_special_tokens"] is True and record["special_tokens"] is None
          and all(column in columns for column in corpus_eval.SPECIAL_TOKEN_COLUMNS),
          "tokenization: the record says include_special_tokens true and the dataset has the special token columns")
    tampered = root / "cervilla_tampered.dataset"
    corpus_eval.plant_batch_value(eval_path, tampered, "1022_batch39", 2)
    result = subprocess.run([sys.executable, "check_corpus_eval_dataset.py", "--eval_dataset_path", str(tampered),
                             "--corpus_dataset_path", str(corpus_path), "--label_file_paths", *label_files,
                             "--token_dictionary_file_path", str(campaign["token_dictionary_path"]),
                             "--norm_factor_file_path", str(campaign["factors"]), "--artifact_folder_path",
                             str(campaign["artifact"]), "--include_special_tokens", "true"],
                            capture_output=True, text=True, cwd=pipeline, env=env)
    check(result.returncode == 1 and "FAIL (f) special token values" in result.stdout
          and "1022_batch39: batch_value" in result.stdout,
          "tokenization: a planted wrong batch_value (the cosmx_lung slot) fails check (f)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus_config", required=True,
                        help="The corpus model config of the pinned TERRA (as test_corpus_eval.py).")
    parser.add_argument("--scratch", default=None)
    parser.add_argument("--skip_tokenization", action="store_true",
                        help="Skip section 3 (no TERRA, torch or wandb needed).")
    cli = parser.parse_args()
    root = Path(cli.scratch or tempfile.mkdtemp(prefix="test_prepare_cervilla_data_")).resolve()
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    test_labels()
    terra_src = None
    if not cli.skip_tokenization:
        import terra

        terra_src = Path(terra.__file__).resolve().parents[1]
    campaign = corpus_eval.make_campaign(root, "campaign", Path(cli.corpus_config).resolve(), with_data=True,
                                         terra_src=terra_src)
    prepared = test_preparation(root, campaign)
    if not cli.skip_tokenization:
        test_tokenization(root, campaign, prepared)
    print(f"\nAll {N_PASS} checks passed.")


if __name__ == "__main__":
    main()
