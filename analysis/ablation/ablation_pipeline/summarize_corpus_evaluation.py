"""
This script summarizes the evaluation of the corpus ablation campaign on labelled held-out data
(`evaluate_corpus_ablation_array.lsf`: `evaluate_ablation_run.py --eval_dataset_path`, outputs in
`<EVAL_ARTIFACT_FOLDER_PATH>/<variant>/<run id>/`) for every row of the campaign's manifest, on a partial campaign as
well: every row that is not trained, not evaluated, evaluated on other data or whose outputs are incomplete is listed
(all of them) and left out of the tables. "Evaluated on other data" compares what evaluation_complete records with the
current inputs: the evaluation data (`corpus_ablation_utils.eval_dataset_path`, the rule of the jobs: another path, or
the same path tokenized again since from other silver files, i.e. the md5 of its input record
(corpus_eval_provenance.json, else ablation_provenance.json, else TERRA's record:
corpus_ablation_utils.EVAL_DATA_PROVENANCE_FILE_NAMES) is not the recorded one; for corpus rows also another number of
rows than the dataset's corpus_eval_check.json), the label files (`--label_file_paths`: paths, and contents by md5) and
the unassigned labels (`--unassigned_label`).

Read per evaluated run and metatoken mode (file prefix `<eval name>_` for drop, `<eval name>_keep_metatoken_` for keep;
the modes `evaluation_complete` records, of `--metatoken_modes`):
- `<prefix><emb key>_niche_identification_metrics_res_sweep.csv`: per Leiden resolution (0.6-1.4) and label key
  (`region_key`) NMI, ARI, AMI, n_clusters (all cells), n_clusters_labelled, n_label_categories, n_labelled_cells;
- `<prefix><emb key>_batch_integration_metrics.csv` (two or more sections; columns metric, score): iLISI, ASW, MMD,
  iLISI_max, iLISI_random, iLISI_relative, ASW_label_<key>;
- `<prefix><emb key>_avg_cosine_similarity.csv` (one row): collapse statistics and the flags complete_collapse and
  dimensional_collapse;
- `evaluation_complete` (`<key>: <value>` lines): evaluation data, modes, precision, GPU, code versions.

Writes to `<EVAL_ARTIFACT_FOLDER_PATH>/results/`:
- `runs.csv`: one row per run, metatoken mode, label key and resolution: the niche scores at each resolution, their mean
  over the resolutions (`resolution` mean, the main statistic of the mouse comparisons and compare_ablations.py) and
  each score's maximum over the resolutions (`best`, the per-run best resolution of that score, chosen with the labels:
  optimistic; `best_resolution_<score>`; n_clusters at the best NMI resolution), with the run's batch-integration
  metrics, collapse statistics and flags and what evaluation_complete records;
- `variants.csv`: per variant, metatoken mode, label key, resolution (each, mean, best; `-` for the metrics without a
  resolution) and metric: n (replicates with a value), mean, sd (ddof 1) and the difference of the mean to the base
  variant's mean in the same mode, label key and resolution (`diff_to_base`);
- `variants_overview.csv`: the same per variant, mode and label key in one row (mean and sd of the niche scores over
  the resolution means and at the best resolutions, and of iLISI_relative and ASW), printed at the end;
- `run_status.csv`: every manifest row with its status;
- `figures/ablation_<category>_<mode>.{png,pdf}`: per ablation category and metatoken mode, each variant of the category
  and the base (with its setting in the category; mini-corpus variants marked): the replicates as points (colored by
  replicate, i.e. seed), their mean as a line and the base mean as a dashed line, for NMI, ARI and AMI (mean over the
  resolutions; per label key) and iLISI_relative and ASW (if computed). The base is in every figure, not in one of its
  own; while no base run of a mode is included (e.g. not evaluated yet), its figures have no base (with a warning).
The corpus base reads shifted-log values of the corpus, so its label in the tables ends in "Shifted Log (corpus)"
instead of the plan's "No Norm" (CORPUS_BASE_NORMALIZATION_LABEL).

Usage (`source` the evaluation env file first; FARM_corpus_eval.md):
```bash
python summarize_corpus_evaluation.py --artifact_folder_path "$ARTIFACT_FOLDER_PATH" \
    --eval_artifact_folder_path "$EVAL_ARTIFACT_FOLDER_PATH" --eval_name "$EVAL_NAME" --label_keys $LABEL_KEYS \
    --label_file_paths $LABEL_FILE_PATHS --unassigned_label "$UNASSIGNED_LABEL" \
    --plan_file_path "$PLAN_FILE_PATH" --data_directory_path "$DATA_DIRECTORY_PATH" \
    --eval_corpus_dataset_path "$EVAL_CORPUS_DATASET_PATH" [--metatoken_modes $METATOKEN_MODES]
```
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ablation_utils import (CATEGORY_ORDER, file_md5s_by_name, format_file_md5s, format_unassigned_labels,
                            parse_unassigned_labels)
from corpus_ablation_utils import CORPUS_EVAL_CHECK_FILE_NAME, eval_data_provenance_file_path, eval_dataset_paths

RESOLUTIONS = [round(step * 0.1, 1) for step in range(6, 15)]  # evaluate_ablation_run.RESOLUTIONS
NICHE_METRICS = ["NMI", "ARI", "AMI"]
CLUSTER_COLUMNS = ["n_clusters", "n_clusters_labelled", "n_label_categories", "n_labelled_cells"]
INTEGRATION_METRICS = ["iLISI", "ASW", "MMD", "iLISI_max", "iLISI_random", "iLISI_relative"]
COLLAPSE_COLUMNS = ["complete_collapse", "dimensional_collapse", "participation_ratio",
                    "between_cell_variance_fraction", "top_pc_variance_fraction", "rankme", "mean_dim_std"]
MARKER_COLUMNS = ["eval_data_path", "embedding_precision", "gpu", "terra_code_version", "eval_code_sha1",
                  "eval_data_checks", "evaluated_at"]
RUN_COLUMNS = ["index", "run_id", "variant", "category", "label", "replicate", "seed", "source"]
MODE_PREFIXES = {"drop": "{eval_name}_", "keep": "{eval_name}_keep_metatoken_"}
# The base's setting in each category (the corpus base reads shifted-log values of the corpus, unlike the plan's
# raw-count base, so it is not "No Norm" in the normalization categories)
BASE_LABELS = {"tokenizer": "Cell Graph (Combined)", "sequence_length": "64", "expression_encoding": "MLP",
               "spatial_encoding": "Rank", "masking_ratio": "0.6", "metatoken": "Metatoken",
               "normalization_unnormalized_ranks": "Shifted Log (corpus)", "normalization_full": "Shifted Log (corpus)",
               "normalization_unnormalized_counts": "Shifted Log (corpus)",
               "architecture": "768 Dim, 3 Enc., 1 Pred. Layer"}
# The value normalization of the corpus base in the tables: its plan label ends in the plan base's "No Norm"
CORPUS_BASE_NORMALIZATION_LABEL = "Shifted Log (corpus)"
# Figure panels: (metric, which values are better) per panel; the niche scores once per label key
FIGURE_INTEGRATION_METRICS = [("iLISI_relative", "higher: mixed like random at 1"), ("ASW", "closer to 0: mixed")]
# Replicate colors (categorical slots 1-3 of the reference palette, validated for all pairs), ink and reference line
REPLICATE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
OTHER_REPLICATE_COLOR = "#8a8985"
INK, SECONDARY_INK, REFERENCE_COLOR = "#0b0b0b", "#52514e", "#8a8985"


def read_marker(marker_file_path: Path) -> dict:
    """Values recorded in `evaluation_complete` (empty if there is none), as in evaluate_ablation_run.py."""
    if not marker_file_path.exists():
        return {}
    return dict(line.split(": ", 1) for line in marker_file_path.read_text().splitlines() if ": " in line)


def eval_data_md5(dataset_path: Path) -> str | None:
    """The md5 that evaluation_complete records for --eval_dataset_path data (evaluate_ablation_run.get_marker_inputs:
    of the first of EVAL_DATA_PROVENANCE_FILE_NAMES that exists); None if the dataset has none of them now."""
    file_path = eval_data_provenance_file_path(dataset_path)
    return hashlib.md5(file_path.read_bytes()).hexdigest() if file_path is not None else None


def checked_rows(dataset_path: Path) -> str | None:
    """The number of rows that corpus_eval_check.json of corpus-layout data records (None without it)."""
    try:
        return str(json.loads((Path(dataset_path) / CORPUS_EVAL_CHECK_FILE_NAME).read_text())["n_rows"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def table_label(row: dict) -> str:
    """The label of a manifest row in the tables: the corpus base reads shifted-log values of the corpus, unlike the
    plan's raw-count base ("No Norm")."""
    if row["variant"] != "base" or row["source"] != "corpus":
        return row["label"]
    parts = row["label"].split(" | ")
    if parts[-1] == "No Norm":
        return " | ".join(parts[:-1] + [CORPUS_BASE_NORMALIZATION_LABEL])
    return f"{row['label']} ({CORPUS_BASE_NORMALIZATION_LABEL})"


def other_data_detail(marker: dict, expected_path: Path, current_md5: str | None, current_inputs: dict,
                      n_checked_rows: str | None) -> str:
    """Why an evaluation was made on other data than the row's current evaluation data, label files or unassigned
    labels (empty if it was not)."""
    if Path(marker.get("eval_data_path", "")) != expected_path:
        return f"evaluation_complete records {marker.get('eval_data_path', '<none>')}, now {expected_path}"
    if current_md5 is not None and marker.get("eval_data_provenance_md5") != current_md5:
        return (f"{expected_path} was tokenized again since the evaluation (md5 of its input record {current_md5}, "
                f"evaluation_complete {marker.get('eval_data_provenance_md5', '<none>')})")
    if n_checked_rows is not None and marker.get("eval_data_cells") != n_checked_rows:
        return (f"evaluation_complete records {marker.get('eval_data_cells', '<none>')} cells, the checked "
                f"{expected_path} has {n_checked_rows} rows")
    for key, text in [("label_file_paths", "label files"), ("unassigned_labels", "unassigned labels")]:
        if marker.get(key) != current_inputs[key]:
            return (f"other {text}: evaluation_complete records {marker.get(key, '<none>')!r}, now "
                    f"{current_inputs[key]!r}")
    if marker.get("label_file_md5s") != current_inputs["label_file_md5s"]:
        if "label_file_md5s" not in marker:
            return "evaluation_complete records no label_file_md5s (the label file contents are unknown)"
        recorded = dict(item.split("=", 1) for item in marker["label_file_md5s"].split() if "=" in item)
        current = dict(item.split("=", 1) for item in current_inputs["label_file_md5s"].split())
        changed = sorted(name for name in set(recorded) | set(current) if recorded.get(name) != current.get(name))
        return f"the label files changed since the evaluation (md5 differs: {', '.join(changed)})"
    return ""


def collect(args) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    The niche metric rows, the per-run (and mode) integration and collapse values of all evaluated runs, and the status
    of every manifest row.
    """
    with open(Path(args.artifact_folder_path) / "manifest.tsv") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    expected_paths = eval_dataset_paths(rows, args.plan_file_path, args.data_directory_path, args.eval_name,
                                        args.eval_corpus_dataset_path)
    metric_frames, run_records, statuses, data_missing = [], [], [], []
    current_md5s = {path: eval_data_md5(path) for path in set(expected_paths.values())}
    n_checked_rows = {path: checked_rows(path) for path in set(expected_paths.values())}
    # The current label files and unassigned labels, as evaluation_complete records them (evaluate_ablation_run.py)
    current_inputs = {"label_file_paths": " ".join(args.label_file_paths),
                      "unassigned_labels": format_unassigned_labels(parse_unassigned_labels(args.unassigned_label,
                                                                                            args.label_keys)),
                      "label_file_md5s": format_file_md5s(file_md5s_by_name(args.label_file_paths))}
    for row in rows:
        index = int(row["index"])
        eval_folder_path = Path(args.eval_artifact_folder_path) / row["variant"] / row["run_id"]
        marker = read_marker(eval_folder_path / "evaluation_complete")
        status, detail = "evaluated", ""
        expected_path = expected_paths[index]
        current_md5 = current_md5s[expected_path]
        if not (Path(row["run_folder_path"]) / "training_complete").exists():
            status = "not trained"
        elif not marker:
            status, detail = "not evaluated", "no evaluation_complete (not submitted, queued, running or failed)"
        elif (other := other_data_detail(marker, expected_path, current_md5, current_inputs,
                                         n_checked_rows[expected_path] if row["source"] == "corpus" else None)):
            status, detail = "evaluated on other data", other
        else:
            if current_md5 is None:
                data_missing.append((index, row["run_id"], str(expected_paths[index])))
            modes = [mode for mode in marker.get("modes", "").split() if mode in args.metatoken_modes]
            missing = []
            if not modes:
                missing.append(f"no mode of {args.metatoken_modes} (evaluated: {marker.get('modes', '<none>')})")
            for mode in modes:
                prefix = MODE_PREFIXES[mode].format(eval_name=args.eval_name) + args.emb_key
                metrics_file_path = eval_folder_path / f"{prefix}_niche_identification_metrics_res_sweep.csv"
                statistics_file_path = eval_folder_path / f"{prefix}_avg_cosine_similarity.csv"
                if not metrics_file_path.exists() or not statistics_file_path.exists():
                    missing.append(f"{mode}: {metrics_file_path.name} or {statistics_file_path.name} is missing")
                    continue
                metrics_df = pd.read_csv(metrics_file_path)
                absent_keys = [key for key in args.label_keys if key not in set(metrics_df["region_key"])]
                if absent_keys:
                    missing.append(f"{mode}: no metrics for label keys {absent_keys}")
                metrics_df = metrics_df[metrics_df["region_key"].isin(args.label_keys)].copy()
                run_values = {key: row[key] for key in RUN_COLUMNS} | {"label": table_label(row)}
                for key, value in run_values.items():
                    metrics_df[key] = value
                metrics_df["metatoken_mode"] = mode
                metric_frames.append(metrics_df)
                record = {**run_values, "metatoken_mode": mode,
                          **{key: marker.get(key, "") for key in MARKER_COLUMNS}}
                statistics = pd.read_csv(statistics_file_path).iloc[0]
                record.update({column: statistics.get(column, np.nan) for column in COLLAPSE_COLUMNS})
                integration_file_path = eval_folder_path / f"{prefix}_batch_integration_metrics.csv"
                if integration_file_path.exists():
                    scores = pd.read_csv(integration_file_path).set_index("metric")["score"]
                    record.update(scores.to_dict())
                elif mode in marker.get("batch_integration_metrics", "").split():
                    missing.append(f"{mode}: {integration_file_path.name} is missing")
                run_records.append(record)
            if missing:
                status, detail = "incomplete outputs", "; ".join(missing)
        statuses.append({**{key: row[key] for key in RUN_COLUMNS}, "label": table_label(row), "status": status,
                         "detail": detail, "eval_folder_path": str(eval_folder_path),
                         "eval_data_path": str(expected_path)})
    status_df = pd.DataFrame(statuses)
    if data_missing:
        print(f"WARNING: the evaluation data of {len(data_missing)} evaluated runs do not exist now, so it cannot be "
              f"checked that they were not tokenized again since (included):")
        for index, run_id, dataset_path in data_missing:
            print(f"  {index:>4} {run_id}: {dataset_path}")
    included = set(status_df.loc[status_df["status"] == "evaluated", "run_id"])
    metrics_df = (pd.concat(metric_frames, ignore_index=True) if metric_frames
                  else pd.DataFrame(columns=RUN_COLUMNS + ["metatoken_mode", "resolution", "region_key"]))
    run_df = pd.DataFrame(run_records, columns=None if run_records else RUN_COLUMNS + ["metatoken_mode"])
    metrics_df = metrics_df[metrics_df["run_id"].isin(included)]
    run_df = run_df[run_df["run_id"].isin(included)] if len(run_df) else run_df
    return metrics_df, run_df, status_df, pd.DataFrame(rows)


def print_status(status_df: pd.DataFrame):
    """Counts per status and every row that is not evaluated (no cap)."""
    counts = status_df["status"].value_counts()
    print(f"Manifest rows: {len(status_df)}; " + ", ".join(f"{status}: {counts.get(status, 0)}" for status in
                                                           ["evaluated", "not trained", "not evaluated",
                                                            "evaluated on other data", "incomplete outputs"]))
    for status in ["not evaluated", "evaluated on other data", "incomplete outputs", "not trained"]:
        status_rows = status_df[status_df["status"] == status]
        if len(status_rows):
            print(f"{status} ({len(status_rows)} rows, left out):")
            for _, row in status_rows.iterrows():
                print(f"  {int(row['index']):>4} {row['run_id']}" + (f": {row['detail']}" if row["detail"]
                                                                     and status != "not evaluated" else ""))


def warn_mixed(run_df: pd.DataFrame):
    """Warn if the included evaluations differ in what produced them (GPU, precision, code; each run's evaluation data
    are checked against its row's in `collect`, and corpus and mini-corpus rows read different datasets by design)."""
    for column in ["gpu", "embedding_precision", "terra_code_version", "eval_code_sha1"]:
        if column in run_df and run_df[column].nunique() > 1:
            print(f"WARNING: the evaluations differ in {column}: " +
                  "; ".join(f"{value} ({count} runs)" for value, count in run_df[column].value_counts().items()))


def run_table(metrics_df: pd.DataFrame, run_df: pd.DataFrame) -> pd.DataFrame:
    """runs.csv: the resolution rows, their mean and the best resolution of each score, with the run's values."""
    keys = RUN_COLUMNS + ["metatoken_mode", "region_key"]
    metrics_df = metrics_df.copy()
    for column in NICHE_METRICS + CLUSTER_COLUMNS:
        if column not in metrics_df:
            metrics_df[column] = np.nan
    resolution_df = metrics_df[keys + ["resolution"] + NICHE_METRICS + CLUSTER_COLUMNS].copy()
    resolution_df["resolution"] = resolution_df["resolution"].map(lambda value: f"{float(value):.1f}")
    frames = [resolution_df]
    if len(metrics_df):
        grouped = metrics_df.groupby(keys, sort=False)
        mean_df = grouped[NICHE_METRICS + CLUSTER_COLUMNS].mean().reset_index()
        mean_df["resolution"] = "mean"
        best_records = []
        for group_keys, group in grouped:
            record = dict(zip(keys, group_keys), resolution="best")
            for metric in NICHE_METRICS:
                values = group[metric].to_numpy(dtype=float)
                if np.isfinite(values).any():
                    best = group.iloc[int(np.nanargmax(values))]
                    record[metric], record[f"best_resolution_{metric}"] = best[metric], float(best["resolution"])
                    if metric == "NMI":
                        record.update({column: best[column] for column in CLUSTER_COLUMNS})
            best_records.append(record)
        frames += [mean_df, pd.DataFrame(best_records)]
    table = pd.concat(frames, ignore_index=True)
    if len(run_df):
        table = table.merge(run_df.drop(columns=[column for column in RUN_COLUMNS if column != "run_id"]),
                            on=["run_id", "metatoken_mode"], how="left")
    resolution_order = {f"{value:.1f}": i for i, value in enumerate(RESOLUTIONS)} | {"mean": 100, "best": 101}
    table["_order"] = table["resolution"].map(resolution_order)
    table["_index"] = table["index"].astype(int)
    return table.sort_values(["_index", "metatoken_mode", "region_key", "_order"]).drop(
        columns=["_order", "_index"]).reset_index(drop=True)


def variant_table(table: pd.DataFrame, run_df: pd.DataFrame) -> pd.DataFrame:
    """variants.csv: per variant, mode, label key, resolution and metric the replicate statistics and the base
    difference."""
    variant_keys = ["category", "variant", "label", "source"]
    niche = table.melt(id_vars=variant_keys + ["run_id", "metatoken_mode", "region_key", "resolution"],
                       value_vars=NICHE_METRICS + ["n_clusters"], var_name="metric", value_name="value")
    run_metrics = [column for column in run_df.columns
                   if column in INTEGRATION_METRICS + COLLAPSE_COLUMNS or str(column).startswith("ASW_label_")]
    frames = [niche]
    if run_metrics:
        per_run = run_df[variant_keys + ["run_id", "metatoken_mode"] + run_metrics].copy()
        for column in run_metrics:
            # The collapse flags as 0/1 (their mean is the share of flagged runs)
            values = per_run[column].map(lambda value: {"True": 1.0, "False": 0.0}.get(str(value), value))
            per_run[column] = pd.to_numeric(values, errors="coerce").astype(float)
        per_run = per_run.melt(id_vars=variant_keys + ["run_id", "metatoken_mode"], value_vars=run_metrics,
                               var_name="metric", value_name="value")
        per_run["region_key"], per_run["resolution"] = "-", "-"
        frames.append(per_run)
    long_df = pd.concat(frames, ignore_index=True)
    long_df["value"] = pd.to_numeric(long_df["value"], errors="coerce")
    group_keys = variant_keys + ["metatoken_mode", "region_key", "resolution", "metric"]
    summary = (long_df.groupby(group_keys, sort=False)["value"]
               .agg(n="count", mean="mean", sd=lambda values: values.std(ddof=1) if values.count() > 1 else np.nan)
               .reset_index())
    base = (summary[summary["variant"] == "base"][["metatoken_mode", "region_key", "resolution", "metric", "mean"]]
            .rename(columns={"mean": "base_mean"}))
    summary = summary.merge(base, on=["metatoken_mode", "region_key", "resolution", "metric"], how="left")
    summary["diff_to_base"] = summary["mean"] - summary["base_mean"]
    return summary


def overview_table(summary: pd.DataFrame) -> pd.DataFrame:
    """variants_overview.csv: one row per variant, mode and label key."""
    rows = []
    niche = summary[summary["resolution"].isin(["mean", "best"]) & summary["metric"].isin(NICHE_METRICS)]
    run_level = summary[summary["resolution"] == "-"].set_index(["variant", "metatoken_mode", "metric"])
    for (category, variant, label, source, mode, key), group in niche.groupby(
            ["category", "variant", "label", "source", "metatoken_mode", "region_key"], sort=False):
        record = {"category": category, "variant": variant, "label": label, "source": source,
                  "metatoken_mode": mode, "region_key": key, "n": int(group["n"].max())}
        for _, item in group.iterrows():
            name = f"{item['metric']}_{'resmean' if item['resolution'] == 'mean' else 'best'}"
            record.update({f"{name}_mean": item["mean"], f"{name}_sd": item["sd"],
                           f"{name}_diff_to_base": item["diff_to_base"]})
        for metric in ["iLISI_relative", "ASW"]:
            if (variant, mode, metric) in run_level.index:
                item = run_level.loc[(variant, mode, metric)]
                record.update({f"{metric}_mean": item["mean"], f"{metric}_sd": item["sd"],
                               f"{metric}_diff_to_base": item["diff_to_base"]})
        rows.append(record)
    return pd.DataFrame(rows)


def tick_label(variant: str, label: str, source: str, category: str) -> str:
    if variant == "base":
        return f"Base: {BASE_LABELS.get(category, label)}"
    return f"{label} (mini)" if source == "minicorpus" else label


def plot_category(points: pd.DataFrame, category: str, mode: str, panels: list, args, figure_path: Path):
    """One figure per category and mode: a panel per metric with the replicates, their mean and the base mean."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # The base first if it has an included run in this mode (write_figures warns if not)
    variants = sorted(dict.fromkeys(points["variant"]), key=lambda variant: variant != "base")
    has_base = "base" in variants
    labels = {variant: tick_label(variant, *points.loc[points["variant"] == variant, ["label", "source"]].iloc[0],
                                  category) for variant in variants}
    width = max(2.4, 0.42 * len(variants) + 0.9)
    fig, axes = plt.subplots(1, len(panels), figsize=(width * len(panels), 3.9), squeeze=False)
    replicates = sorted(points["replicate"].astype(int).unique())
    offsets = {replicate: (i - (len(replicates) - 1) / 2) * 0.12 for i, replicate in enumerate(replicates)}
    for ax, (column, title, better) in zip(axes[0], panels):
        values = points.dropna(subset=[column])
        for x, variant in enumerate(variants):
            variant_values = values[values["variant"] == variant]
            for _, run in variant_values.iterrows():
                replicate = int(run["replicate"])
                color = (REPLICATE_COLORS[replicate - 1] if replicate - 1 < len(REPLICATE_COLORS)
                         else OTHER_REPLICATE_COLOR)
                ax.plot(x + offsets[replicate], run[column], "o", markersize=6, color=color,
                        markeredgecolor="white", markeredgewidth=1.0, zorder=3)
            if len(variant_values):
                ax.plot([x - 0.25, x + 0.25], [variant_values[column].mean()] * 2, color=INK, linewidth=2,
                        solid_capstyle="round", zorder=2)
        base_values = values.loc[values["variant"] == "base", column]
        if len(base_values):
            ax.axhline(base_values.mean(), color=REFERENCE_COLOR, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.set_xticks(range(len(variants)))
        ax.set_xticklabels([labels[variant] for variant in variants], rotation=40, ha="right", fontsize=8,
                           color=INK)
        ax.set_xlim(-0.6, len(variants) - 0.4)
        ax.set_title(f"{title}\n({better})", fontsize=9, color=INK)
        ax.tick_params(axis="y", labelsize=8, colors=SECONDARY_INK)
        ax.tick_params(axis="x", colors=SECONDARY_INK)
        ax.grid(axis="y", color="#e6e5e1", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color("#b9b8b2")
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=6, markeredgecolor="white",
                          color=REPLICATE_COLORS[replicate - 1] if replicate - 1 < len(REPLICATE_COLORS)
                          else OTHER_REPLICATE_COLOR, label=f"replicate {replicate} (seed {1000 * replicate})")
               for replicate in replicates]
    handles.append(plt.Line2D([], [], color=INK, linewidth=2, label="mean of the replicates"))
    if has_base:
        handles.append(plt.Line2D([], [], color=REFERENCE_COLOR, linewidth=1, linestyle=(0, (4, 3)),
                                  label="base mean"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.02))
    mode_text = "metatoken removed at inference" if mode == "drop" else "metatoken kept at inference"
    fig.suptitle(f"{category.replace('_', ' ')}: held-out evaluation on {args.eval_name} ({mode_text}); niche scores "
                 f"averaged over the Leiden resolutions {RESOLUTIONS[0]}-{RESOLUTIONS[-1]}", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in [".png", ".pdf"]:
        fig.savefig(figure_path.with_suffix(suffix), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_figures(table: pd.DataFrame, run_df: pd.DataFrame, args, figures_folder_path: Path) -> list:
    """The category figures (resolution means of the niche scores, run-level integration metrics)."""
    means = table[table["resolution"] == "mean"]
    points = means.pivot_table(index=["run_id", "variant", "category", "label", "source", "replicate",
                                      "metatoken_mode"], columns="region_key", values=NICHE_METRICS,
                               aggfunc="first")
    points.columns = [f"{metric} ({key})" for metric, key in points.columns]
    points = points.reset_index()
    integration = [(metric, better) for metric, better in FIGURE_INTEGRATION_METRICS
                   if metric in run_df and pd.to_numeric(run_df[metric], errors="coerce").notna().any()]
    if integration:
        integration_df = run_df[["run_id", "metatoken_mode"] + [metric for metric, _ in integration]].copy()
        for metric, _ in integration:
            integration_df[metric] = pd.to_numeric(integration_df[metric], errors="coerce")
        points = points.merge(integration_df, on=["run_id", "metatoken_mode"], how="left")
    panels = [(f"{metric} ({key})", f"{metric} ({key})", "higher is better") for key in args.label_keys
              for metric in NICHE_METRICS if f"{metric} ({key})" in points]
    panels += [(metric, metric, better) for metric, better in integration]
    written = []
    for mode in sorted(points["metatoken_mode"].unique()):
        mode_points = points[points["metatoken_mode"] == mode]
        base_points = mode_points[mode_points["variant"] == "base"]
        if base_points.empty:
            print(f"WARNING: no base run is evaluated in {mode} mode (all left out); its figures have no base.")
        for category in CATEGORY_ORDER:
            if category == "base":
                continue
            category_points = mode_points[mode_points["category"] == category]
            if category_points.empty:
                continue
            figure_path = figures_folder_path / f"ablation_{category}_{mode}"
            plot_category(pd.concat([frame for frame in [base_points, category_points] if not frame.empty]),
                          category, mode, panels, args, figure_path)
            written.append(figure_path.with_suffix(".png"))
    return written


def main(args):
    results_folder_path = Path(args.eval_artifact_folder_path) / "results"
    metrics_df, run_df, status_df, _ = collect(args)
    print_status(status_df)
    results_folder_path.mkdir(parents=True, exist_ok=True)
    status_df.to_csv(results_folder_path / "run_status.csv", index=False)
    if metrics_df.empty:
        print(f"No evaluated run yet; wrote only {results_folder_path / 'run_status.csv'}.")
        return
    warn_mixed(run_df)
    table = run_table(metrics_df, run_df)
    table.to_csv(results_folder_path / "runs.csv", index=False)
    summary = variant_table(table, run_df)
    summary.to_csv(results_folder_path / "variants.csv", index=False)
    overview = overview_table(summary)
    overview.to_csv(results_folder_path / "variants_overview.csv", index=False)
    figures = write_figures(table, run_df, args, results_folder_path / "figures")
    n_runs = table["run_id"].nunique()
    print(f"Wrote runs.csv ({n_runs} runs), variants.csv, variants_overview.csv and run_status.csv to "
          f"{results_folder_path}, and {len(figures)} figures to {results_folder_path / 'figures'}.")
    columns = [column for column in ["variant", "metatoken_mode", "region_key", "n", "NMI_resmean_mean",
                                     "NMI_resmean_sd", "NMI_resmean_diff_to_base", "ARI_resmean_mean",
                                     "AMI_resmean_mean", "NMI_best_mean", "iLISI_relative_mean", "ASW_mean"]
               if column in overview]
    with pd.option_context("display.max_rows", None, "display.max_columns", None, "display.width", 250,
                           "display.float_format", "{:.4f}".format):
        print(overview[columns].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Processing command line arguments...')
    parser.add_argument('--artifact_folder_path', type=str, required=True,
                        help='Campaign folder (manifest.tsv; ARTIFACT_FOLDER_PATH).')
    parser.add_argument('--eval_artifact_folder_path', type=str, required=True,
                        help='Evaluation folder (<variant>/<run id>/ outputs; EVAL_ARTIFACT_FOLDER_PATH).')
    parser.add_argument('--eval_name', type=str, required=True,
                        help='Dataset name of the evaluation data, the prefix of the output files (EVAL_NAME).')
    parser.add_argument('--label_keys', type=str, nargs='+', required=True, help='Label keys (LABEL_KEYS).')
    parser.add_argument('--label_file_paths', type=str, nargs='+', required=True,
                        help='The current label files (LABEL_FILE_PATHS): runs evaluated with other label files or '
                             'other contents of them are left out.')
    parser.add_argument('--unassigned_label', type=str, required=True,
                        help='The current unassigned label(s) (UNASSIGNED_LABEL): runs evaluated with others are left '
                             'out.')
    parser.add_argument('--plan_file_path', type=str, required=True, help='The campaign\'s plan (PLAN_FILE_PATH).')
    parser.add_argument('--data_directory_path', type=str, required=True, help='DATA_DIRECTORY_PATH.')
    parser.add_argument('--eval_corpus_dataset_path', type=str, required=True,
                        help='Evaluation data of the corpus rows (EVAL_CORPUS_DATASET_PATH).')
    parser.add_argument('--metatoken_modes', type=str, nargs='+', choices=['drop', 'keep'], default=['drop'],
                        help='Metatoken modes to summarize (METATOKEN_MODES).')
    parser.add_argument('--emb_key', type=str, default='neighborhood_emb', help='Evaluated embedding.')
    args = parser.parse_args()

    main(args)
