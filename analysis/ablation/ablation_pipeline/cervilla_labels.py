"""
The pre-registered labels of the Cervilla et al. sections (cell class and neighbourhood class), made by
prepare_cervilla_data.py before any model is scored. Labels are made per section, from that section's counts of the 91
genes shared by all three panels (CosMx Universal Cell Characterization 1000-plex, Xenium Human Multi-Tissue and Cancer
hMulti_v1 377, Xenium Prime 5K hAtlas_v1.1), with no information from other sections and no model output. The markers
and label genes are also in cervilla_marker_table.tsv (with the 10x Ensembl ids); marker_table_problems() checks that
the two agree. The constants are registered with the code (registration commit R0); the user reviews the label QC
before any embedding job, and at most one documented revision, from QC only, is allowed (it reruns the preparation and
the tokenization). That revision was made on 2026-12-17 (registry amendment B7, decided on the read-only diagnostic job
905746): cell_class is the per-cell call (step 5). No constant, marker or class changed.

Steps per section (constants in LABEL_CONSTANTS; markers in MARKERS; every marker is one of LABEL_GENES):
1. Counts of the label genes (matched by gene symbol, `adata.var_names`, after the corpus harmonization; the
   preparation uses the label genes present in every section). A cell with fewer than `min_label_counts` counts on
   the label genes is low-information: cell_class "Unassigned".
2. x = log1p(counts / s * S), s = the cell's counts on the label genes, S = median of s over cells with s > 0.
3. Per marker gene g: y_g = min(1, x_g / q_g), q_g = the `scale_quantile` quantile of x_g over the cells with a count of g
   (positive cells). A marker with fewer than `min_positive_cells` positive cells gets y_g = 0 (logged).
4. Class score = mean of y over the class's markers. Call = the top class if its score >= `call_min_score` and it beats
   the second class by >= `call_min_margin`; otherwise Unassigned.
5. cell_class = the call (final_classes). Leiden clusters are computed for the QC only and stored (label_cluster): x of
   the marker genes (the 36 genes of MARKERS), scaled (max 10), PCA (`n_pcs`), kNN (`n_neighbors`), Leiden
   (`leiden_resolution`, igraph flavour, seed `leiden_seed`). The QC field call_vs_cluster_agreement compares the calls
   with the cluster majority (cluster_majority: a cluster with >= `cluster_min_assigned` called cells whose most
   frequent call has a share >= `cluster_min_share` of them). R0 gave that majority class to all the cells of such a
   cluster except the low-information ones (they stayed Unassigned); the label QC of R0 (prep job 730153), as measured
   by the diagnostic job 905746, showed that it overwrote rare calls (CosMx colorectal: 155 of 156 T_NK calls) and made
   the label source depend on the platform, so the one revision of SPEC 9.4 (2026-12-17, registry amendment B7) made
   cell_class the call.
6. Neighbourhood class: the cell and its 10 nearest cells of the section (`niche_k`, spatial um), without members farther
   than `niche_max_dist_um`; with >= `niche_min_assigned` assigned members, the shares of the groups NICHE_GROUPS decide:
   tumour-rich / stroma-rich / immune-rich (share >= `niche_share`), else mixed; else Unassigned.

Smooth muscle / pericyte cannot be a class: PDGFRB is the only marker of it on all three panels (ACTA2, MYH11, ACTG2, DES,
CNN1 are not on the 5K panel; RGS5, NOTCH3, MYLK not on the Multi-Tissue panel), so it is part of "stromal".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

# The 91 genes on all three panels (display names of the CosMx UCC list that are also Xenium hMulti_v1 and hAtlas_v1.1
# gene targets; Cervilla et al. report the same number). Ensembl ids (10x panel files) in cervilla_marker_table.tsv.
LABEL_GENES = (
    "ADGRL4 ADIPOQ ANGPT2 AR CCL19 CCR2 CCR7 CD14 CD163 CD19 CD1C CD2 CD27 CD274 CD28 CD34 CD3E CD4 CD5L CD68 CD70 CD79A "
    "CD83 CD86 CD8A CD93 CENPF CLEC10A CLEC14A COL17A1 COL5A2 CSF2RA CSF3 CTLA4 CTSG CXCL10 CXCL9 CXCR4 DPT DST EGFR "
    "EPCAM ERBB2 ESR1 FAS FKBP11 FOXP3 GDF15 GZMA GZMB GZMK HAVCR2 HPGDS IGF1 IL1RL1 IL2RA IL3RA KIT KLRB1 KRT20 LAG3 "
    "LAMP3 LGR5 LIF MARCO MET MFAP5 MKI67 MRC1 MS4A1 MYC MZB1 PCNA PDCD1 PDGFRA PDGFRB PECAM1 PGR PPARG PRF1 PROX1 SELL "
    "SNAI1 SOX2 TCL1A THBS2 TNFRSF13B TNFRSF17 TNFRSF9 TOP2A UBE2C").split()

MARKERS = {
    "epithelial": ["EPCAM", "ERBB2", "MET", "EGFR"],
    "stromal": ["PDGFRA", "PDGFRB", "DPT", "COL5A2", "THBS2", "MFAP5"],
    "endothelial": ["PECAM1", "ADGRL4", "CLEC14A", "CD93"],
    "T_NK": ["CD3E", "CD2", "CD28", "CD8A", "GZMA", "PRF1"],
    "B": ["MS4A1", "CD19", "CD79A", "TCL1A"],
    "plasma": ["MZB1", "TNFRSF17", "FKBP11"],
    "myeloid": ["CD68", "CD163", "CD14", "MRC1", "CD86"],
    "mast": ["KIT", "HPGDS", "IL1RL1", "CTSG"],
}
CLASSES = list(MARKERS)
UNASSIGNED = "Unassigned"
NICHE_GROUPS = {"tumour": ["epithelial"], "stroma": ["stromal", "endothelial"],
                "immune": ["T_NK", "B", "plasma", "myeloid", "mast"]}
NICHE_NAMES = {"tumour": "tumour-rich", "stroma": "stroma-rich", "immune": "immune-rich"}
NICHE_CLASSES = [*NICHE_NAMES.values(), "mixed"]
LABEL_CONSTANTS = dict(min_label_counts=5, min_positive_cells=50, scale_quantile=0.99, call_min_score=0.20,
                       call_min_margin=0.05, n_pcs=30, n_neighbors=15, leiden_resolution=2.0, leiden_seed=0,
                       cluster_min_assigned=20, cluster_min_share=0.8, niche_k=10, niche_max_dist_um=100.0,
                       niche_min_assigned=6, niche_share=0.6)
MARKER_TABLE_FILE_NAME = "cervilla_marker_table.tsv"

assert all(g in LABEL_GENES for genes in MARKERS.values() for g in genes)
assert len(LABEL_GENES) == 91 and len(set(LABEL_GENES)) == 91


def marker_table_problems(marker_table_file_path: Path | str = Path(__file__).resolve().parent
                          / MARKER_TABLE_FILE_NAME) -> list[str]:
    """Differences between the marker table (class, gene, ensembl_id_10x, role, note) and MARKERS / LABEL_GENES: the
    markers of each class in order, and every label gene once."""
    table = pd.read_csv(marker_table_file_path, sep="\t", dtype=str, keep_default_na=False)
    problems = []
    if sorted(table["gene"]) != sorted(LABEL_GENES):
        problems.append(f"the table's genes are not the {len(LABEL_GENES)} label genes (only in the table: "
                        f"{sorted(set(table['gene']) - set(LABEL_GENES))}, missing: "
                        f"{sorted(set(LABEL_GENES) - set(table['gene']))}, duplicated: "
                        f"{sorted(table['gene'][table['gene'].duplicated()])})")
    markers = table[table["role"] == "marker"]
    by_class = {cls: list(rows["gene"]) for cls, rows in markers.groupby("class", sort=False)}
    if by_class != MARKERS:
        problems.append(f"the table's markers {by_class} differ from MARKERS {MARKERS}")
    return problems


def common_label_genes(adatas: list) -> list[str]:
    """The label genes present in every section (by var_names), in LABEL_GENES order: a gene missing in any section is
    dropped everywhere, so that every section is labelled from the same genes."""
    return [g for g in LABEL_GENES if all(g in adata.var_names for adata in adatas)]


def label_gene_matrix(adata, genes=LABEL_GENES) -> tuple[sp.csr_matrix, list[str]]:
    """Counts (cells x label genes, CSR float64) of the label genes present in `adata` (by var_names), and their names.
    The caller checks that every section has the same genes (common_label_genes)."""
    present = [g for g in genes if g in adata.var_names]
    idx = [adata.var_names.get_loc(g) for g in present]
    X = adata.X[:, idx]
    X = sp.csr_matrix(X, dtype=np.float64)
    return X, present


def normalized_label_expression(X: sp.csr_matrix) -> tuple[sp.csr_matrix, np.ndarray]:
    """x = log1p(counts / s * S) per cell (s = counts on the label genes, S = median of s over cells with s > 0)."""
    s = np.asarray(X.sum(axis=1)).ravel()
    S = float(np.median(s[s > 0])) if (s > 0).any() else 1.0
    scale = np.divide(S, s, out=np.zeros_like(s), where=s > 0)
    x = sp.diags(scale) @ X
    x = x.tocsr()
    x.data = np.log1p(x.data)
    return x, s


def class_scores(x: sp.csr_matrix, genes: list[str], c=LABEL_CONSTANTS) -> tuple[pd.DataFrame, dict]:
    """Per-cell class scores (mean of the scaled marker expression) and per-marker scaling info."""
    col = {g: i for i, g in enumerate(genes)}
    info, y = {}, {}
    xc = x.tocsc()
    for cls, markers in MARKERS.items():
        for g in markers:
            if g in y:
                continue
            if g not in col:
                info[g] = {"status": "absent"}
                y[g] = None
                continue
            v = xc[:, col[g]]
            pos = v.data[v.data > 0]
            if len(pos) < c["min_positive_cells"]:
                info[g] = {"status": "too few positive cells", "n_positive": int(len(pos))}
                y[g] = None
                continue
            q = float(np.quantile(pos, c["scale_quantile"]))
            yy = np.zeros(x.shape[0])
            yy[v.indices] = np.minimum(1.0, v.data / q)
            y[g] = yy
            info[g] = {"status": "ok", "n_positive": int(len(pos)), "q": q}
    n = x.shape[0]
    scores = {cls: np.mean([y[g] if y[g] is not None else np.zeros(n) for g in markers], axis=0)
              for cls, markers in MARKERS.items()}
    return pd.DataFrame(scores), info


def call_cells(scores: pd.DataFrame, low_info: np.ndarray, c=LABEL_CONSTANTS) -> np.ndarray:
    """Top class if its score and margin pass, else Unassigned; low-information cells Unassigned."""
    S = scores[CLASSES].to_numpy()
    order = np.argsort(-S, axis=1, kind="stable")
    top, second = S[np.arange(len(S)), order[:, 0]], S[np.arange(len(S)), order[:, 1]]
    ok = (top >= c["call_min_score"]) & (top - second >= c["call_min_margin"]) & ~low_info
    return np.where(ok, np.array(CLASSES, dtype=object)[order[:, 0]], UNASSIGNED)


def leiden_clusters(x: sp.csr_matrix, c=LABEL_CONSTANTS) -> np.ndarray:
    """Leiden clusters of the section on its normalized label-gene expression."""
    import anndata as ad
    import scanpy as sc

    a = ad.AnnData(X=x.astype(np.float32))
    sc.pp.scale(a, max_value=10)
    n_pcs = min(c["n_pcs"], a.n_vars - 1, a.n_obs - 1)
    sc.pp.pca(a, n_comps=n_pcs, random_state=c["leiden_seed"])
    sc.pp.neighbors(a, n_neighbors=c["n_neighbors"], use_rep="X_pca", random_state=c["leiden_seed"])
    sc.tl.leiden(a, resolution=c["leiden_resolution"], flavor="igraph", n_iterations=2, directed=False,
                 random_state=c["leiden_seed"])
    return a.obs["leiden"].astype(str).to_numpy()


def cluster_majority(calls: np.ndarray, clusters: np.ndarray, low_info: np.ndarray, c=LABEL_CONSTANTS):
    """For the QC only (call_vs_cluster_agreement; the label rule of R0, replaced by the call with amendment B7).
    Cluster label = most frequent call among its called cells if they are >= cluster_min_assigned and the share is
    >= cluster_min_share (given to every cell of the cluster except the low-information ones, which stay Unassigned);
    in the other clusters each cell keeps its own call; per-cluster table for the QC report."""
    df = pd.DataFrame({"cluster": clusters, "call": calls})
    rows, label_of = [], {}
    for k, d in df.groupby("cluster", sort=True):
        called = d["call"][d["call"] != UNASSIGNED]
        counts = called.value_counts()
        if len(called) >= c["cluster_min_assigned"] and counts.iloc[0] / len(called) >= c["cluster_min_share"]:
            label_of[k] = counts.index[0]
        else:
            label_of[k] = None  # not pure enough: the cells keep their own calls
        rows.append({"cluster": k, "n_cells": len(d), "n_called": len(called),
                     "top_call": counts.index[0] if len(counts) else None,
                     "top_share": float(counts.iloc[0] / len(called)) if len(called) else 0.0,
                     "label": label_of[k] or "own calls"})
    final = np.array([label_of[k] if label_of[k] is not None else call for k, call in zip(clusters, calls)],
                     dtype=object)
    final[low_info] = UNASSIGNED
    return final, pd.DataFrame(rows)


def final_classes(calls: np.ndarray, clusters: np.ndarray, low_info: np.ndarray, c=LABEL_CONSTANTS):
    """The label rule (amendment B7): cell_class = the per-cell call (a copy). Also the cluster majority and its table,
    for the QC only (cluster_majority). Returns (final, cluster_final, cluster_table)."""
    cluster_final, cluster_table = cluster_majority(calls, clusters, low_info, c)
    final = np.asarray(calls, dtype=object).copy()
    return final, cluster_final, cluster_table


def niche_classes(spatial_um: np.ndarray, labels: np.ndarray, c=LABEL_CONSTANTS) -> tuple[np.ndarray, np.ndarray]:
    """Neighbourhood class of each cell from the labels of the cell and its niche_k nearest cells (members farther than
    niche_max_dist_um dropped); also the distance to the niche_k-th neighbour (um)."""
    from sklearn.neighbors import NearestNeighbors

    k = c["niche_k"] + 1  # the cell itself and its niche_k nearest cells
    nn = NearestNeighbors(n_neighbors=min(k, len(spatial_um))).fit(spatial_um)
    dist, ind = nn.kneighbors(spatial_um)
    group_of = {cls: grp for grp, members in NICHE_GROUPS.items() for cls in members}
    groups = list(NICHE_GROUPS)
    member_groups = np.vectorize(lambda l: group_of.get(l, ""), otypes=[object])(labels[ind])
    valid = (dist <= c["niche_max_dist_um"]) & (member_groups != "")
    n_assigned = valid.sum(axis=1)
    shares = np.stack([((member_groups == g) & valid).sum(axis=1) for g in groups], axis=1) / np.maximum(n_assigned, 1)[:, None]
    out = np.full(len(labels), "mixed", dtype=object)
    for j, g in enumerate(groups):
        out[(shares[:, j] >= c["niche_share"]) & (out == "mixed")] = NICHE_NAMES[g]
    out[n_assigned < c["niche_min_assigned"]] = UNASSIGNED
    return out, dist[:, -1]


def label_section(adata, c=LABEL_CONSTANTS, genes=LABEL_GENES) -> tuple[pd.DataFrame, dict]:
    """All label columns of one section (obs-aligned DataFrame) and its QC record, from the label genes `genes` (the
    preparation passes common_label_genes of all sections). `adata` has raw integer counts in X, symbols in var_names
    and obsm['spatial_um'] (or obsm['spatial'] in um)."""
    X, genes = label_gene_matrix(adata, genes)
    x, s = normalized_label_expression(X)
    low_info = s < c["min_label_counts"]
    scores, marker_info = class_scores(x, genes, c)
    calls = call_cells(scores, low_info, c)
    marker_cols = [genes.index(g) for g in sorted({g for m in MARKERS.values() for g in m}) if g in genes]
    clusters = leiden_clusters(x[:, marker_cols], c)
    final, cluster_final, cluster_table = final_classes(calls, clusters, low_info, c)
    key = "spatial_um" if "spatial_um" in adata.obsm else "spatial"  # CosMx silver: spatial in px, spatial_um in um
    niche, d10 = niche_classes(np.asarray(adata.obsm[key], dtype=np.float64), final, c)
    obs = pd.DataFrame(index=adata.obs_names)
    obs["label_gene_counts"] = s.astype(np.int64)
    for cls in CLASSES:
        obs[f"score_{cls}"] = scores[cls].to_numpy(dtype=np.float32)
    obs["cell_class_call"] = pd.Categorical(calls)
    obs["label_cluster"] = pd.Categorical(clusters)
    obs["cell_class"] = pd.Categorical(final)
    obs["niche_class"] = pd.Categorical(niche)
    obs["nn10_dist_um"] = d10.astype(np.float32)
    called = calls != UNASSIGNED
    qc = {"n_cells": int(adata.n_obs), "n_label_genes": len(genes), "missing_label_genes": sorted(set(LABEL_GENES) - set(genes)),
          "low_information_share": float(low_info.mean()), "marker_scaling": marker_info,
          "call_share": {k: float(v) for k, v in pd.Series(calls).value_counts(normalize=True).items()},
          "cell_class_share": {k: float(v) for k, v in pd.Series(final).value_counts(normalize=True).items()},
          "niche_class_share": {k: float(v) for k, v in pd.Series(niche).value_counts(normalize=True).items()},
          "call_vs_cluster_agreement": float((calls[called] == cluster_final[called]).mean()) if called.any() else None,
          "n_clusters": int(cluster_table.shape[0]), "constants": dict(c)}
    return obs, qc
