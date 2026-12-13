"""
The figure of the metatoken integration test, from the summary's outputs (summarize_metatoken_integration.py:
MI_ROOT/summary/calibration.json, verdicts.tsv and claims.json; nothing is recomputed). Panel (a), the design schematic,
is drawn by hand; this script draws:
- (b) one integration-conservation plane per testbed (claim X's and P's primary contrasts, cervilla_mt_vs_5k, the
  xhs1022 combined contrast, town_pairs): x = dF, y = dB against A0 NONE in the neighbourhood PCA-50; the seed-paired
  differences of C2 (A2 PAD - A0) as dots, 95 % CI crosses of C2, C1 (A1 PAD - A0) and C3 (A1 REF_mean - A0), the SESOI
  box +-dB x +-dF, and the controls on A0 per seed (Harmony, offset, noise: control - A0);
- (c) the T-own intervention panel: B on town_pairs under PAD / REF-* / OWN / SWAP for A1 and A2 (one line per seed),
  the A0 band (range over the A0 seeds) and the token following of each arm;
- (d) the padding cost A1 PAD - A1 REF_mean per testbed (mean dB with its 95 % CI).
Colours follow the arm: A2 (metatoken_dropout) blue, A1 (base) orange; controls and references are neutral ink with
their own marker shapes. Writes <output folder>/metatoken_integration.pdf and .png (default MI_ROOT/summary/figures).

Usage: python plot_metatoken_integration.py --mi_root $MI_ROOT [--output_folder_path DIR]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

# Arms (categorical slots 1-2 of the reference palette; validated all-pairs) and the chart ink
A2_COLOR, A1_COLOR = "#2a78d6", "#eb6834"
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE, SURFACE, BAND = "#e1e0d9", "#c3c2b7", "#ffffff", "#ecebe6"
CONTROL_MARKERS = {"harmony": ("D", "Harmony"), "offset": ("v", "offset"), "noise": ("s", "noise")}
COMPARISONS = (("C2", A2_COLOR, "o", "C2 = A2 PAD - A0"), ("C1", A1_COLOR, "o", "C1 = A1 PAD - A0"),
               ("C3", A1_COLOR, "s", "C3 = A1 REF - A0"))
PRIMARY = ("neighborhood_emb_layer_3", "pca50")
# Short names of the testbeds (planes, padding-cost rows); other contrast ids are shown as they are
SHORT_NAMES = {"cervilla_cosmx_vs_mt": "CosMx vs MT", "h2_5k_vs_256": "5K vs 256", "cervilla_mt_vs_5k": "MT vs 5K",
               "xhs1022_combined": "xhs1022 runs", "xhs1022_tg1": "xhs1022 TG1", "xhs1022_tg2": "xhs1022 TG2",
               "town_pairs": "T-own pairs"}
SHORT_VERDICTS = {"HELPS_GUARD_INCONCLUSIVE": "HELPS (guard inconcl.)", "OVER_MIXING": "OVER-MIXING",
                  "HURTS_BATCH": "HURTS batch", "HURTS_BIOLOGY": "HURTS biology", "HURTS_BOTH": "HURTS both",
                  "NO_EFFECT": "NO EFFECT"}
FONT = 6.5      # tick and annotation text; titles and axis labels 7


def short_name(cid: str) -> str:
    return SHORT_NAMES.get(cid, cid)


def short_verdict(verdict: str) -> str:
    return SHORT_VERDICTS.get(verdict, verdict)


def read_tsv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path) as file:
        return list(csv.DictReader(file, delimiter="\t"))


def floats(text) -> np.ndarray:
    return np.array([float(v) for v in str(text or "").split(",") if v not in ("", "nan")], float)


def num(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


def find_row(rows, contrast, comparison, embedding=PRIMARY[0], space=PRIMARY[1], arm=None):
    for row in rows:
        if (row["contrast"], row["comparison"], row["embedding"], row["space"]) == (contrast, comparison, embedding,
                                                                                    space):
            if arm is None or row["arm"].startswith(arm):
                return row
    return None


def testbeds(claims: dict, calibration: dict) -> list[tuple[str, str]]:
    """(contrast id, title) of the planes of panel (b)."""
    out = []
    for claim in ("X", "P"):
        cid = (claims.get(claim) or {}).get("primary_contrast") or calibration.get("primary_contrasts", {}).get(claim)
        if cid:
            out.append((cid, f"{claim}: {short_name(cid)}"))
    out += [("cervilla_mt_vs_5k", f"{short_name('cervilla_mt_vs_5k')} (control)"),
            ("xhs1022_combined", short_name("xhs1022_combined")), ("town_pairs", short_name("town_pairs"))]
    return out


def control_deltas(calibration: dict, cid: str) -> dict:
    """{control: (dF per seed, dB per seed)} of control - A0 on a contrast (the combined xhs1022 contrast: mean of the
    included technical groups)."""
    contrasts = calibration.get("contrasts", {})
    ids = [cid]
    if cid == "xhs1022_combined":
        ids = [c for c, item in contrasts.items() if item.get("included")]
    out = {}
    for kind in CONTROL_MARKERS:
        parts = []
        for c in ids:
            item = contrasts.get(c) or {}
            ctrl = (item.get("controls") or {}).get(kind)
            if not ctrl or "B_A0" not in item:
                continue
            parts.append((np.asarray(ctrl["F"], float) - np.asarray(item["F_A0"], float),
                          np.asarray(ctrl["B"], float) - np.asarray(item["B_A0"], float)))
        if parts:
            out[kind] = (np.mean([p[0] for p in parts], axis=0), np.mean([p[1] for p in parts], axis=0))
    return out


def style_axes(ax, x_bins=None, y_bins=None):
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=FONT, width=0.6, length=3)
    compact = FuncFormatter(lambda value, _: f"{value:g}".replace("-", "−"))   # 0.02, 0, -0.02 (no 0.000)
    if x_bins:
        ax.xaxis.set_major_locator(MaxNLocator(x_bins))
        ax.xaxis.set_major_formatter(compact)
    if y_bins:
        ax.yaxis.set_major_locator(MaxNLocator(y_bins))
        ax.yaxis.set_major_formatter(compact)
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def panel_label(ax, letter):
    ax.text(-0.02, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK, ha="right",
            va="bottom")


def empty(ax, text):
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", fontsize=7, color=MUTED, wrap=True)


def plane(ax, rows, calibration, cid, title):
    from matplotlib.patches import Rectangle

    style_axes(ax, x_bins=2, y_bins=4)
    comparison = "C2_combined" if cid == "xhs1022_combined" else "C2"
    c2 = find_row(rows, cid, comparison)
    # title over the plane, the C2 verdict as its second line (inside the plane it collides with the data)
    ax.set_title(f"{title}\n{short_verdict(c2['verdict']) if c2 else 'not scored'}", fontsize=FONT, color=INK,
                 loc="left", linespacing=1.3)
    if c2 is None:
        empty(ax, "not scored")
        return
    dB, dF = num(c2["dB"]), num(c2["dF"])
    if np.isfinite(dB) and np.isfinite(dF):
        ax.add_patch(Rectangle((-dF, -dB), 2 * dF, 2 * dB, fill=False, linestyle=(0, (3, 2)), linewidth=0.8,
                               edgecolor=MUTED, zorder=1))
    ax.axhline(0, color=BASELINE, linewidth=0.8, zorder=1)
    ax.axvline(0, color=BASELINE, linewidth=0.8, zorder=1)
    for kind, (dFs, dBs) in control_deltas(calibration, cid).items():
        marker, _ = CONTROL_MARKERS[kind]
        ax.scatter(dFs, dBs, marker=marker, s=18, facecolor="none", edgecolor=INK_2, linewidth=0.8, zorder=2)
    seeds_x, seeds_y = floats(c2["per_seed_dF"]), floats(c2["per_seed_dB"])
    ax.scatter(seeds_x, seeds_y, s=14, color=A2_COLOR, alpha=0.55, edgecolor=SURFACE, linewidth=0.6, zorder=3)
    for name, color, marker, _ in COMPARISONS:
        row = c2 if name == "C2" else find_row(rows, cid, name)
        if row is None:
            continue
        x, y = num(row["mean_dF"]), num(row["mean_dB"])
        ax.plot([num(row["ci95_dF_lo"]), num(row["ci95_dF_hi"])], [y, y], color=color, linewidth=1.2, zorder=4)
        ax.plot([x, x], [num(row["ci95_dB_lo"]), num(row["ci95_dB_hi"])], color=color, linewidth=1.2, zorder=4)
        ax.scatter([x], [y], s=26, marker=marker, color=color, edgecolor=SURFACE, linewidth=0.8, zorder=5)


def intervention(ax, claims, calibration):
    style_axes(ax, y_bins=5)
    mech = claims.get("mechanism") or {}
    modes = None
    for arm, color, label in (("A1", A1_COLOR, "A1 base"), ("A2", A2_COLOR, "A2 dropout")):
        item = mech.get(arm)
        if not item:
            continue
        B = item["B"]
        if modes is None:
            refs = sorted(m for m in B if m.startswith("REF-"))
            modes = ["PAD"] + refs + ["OWN", "SWAP"]
        x = np.arange(len(modes))
        values = np.array([B[m] for m in modes], float)        # (modes, seeds)
        offset = -0.08 if arm == "A1" else 0.08
        for s in range(values.shape[1]):
            ax.plot(x + offset, values[:, s], color=color, linewidth=0.8, alpha=0.6, zorder=3)
        fol = [v for v in item.get("following", []) if v is not None and np.isfinite(v)]
        # the call and the token following go into the legend entry (as annotations they collide at SWAP)
        ax.scatter(x + offset, values.mean(axis=1), s=24, color=color, edgecolor=SURFACE, linewidth=0.8, zorder=4,
                   label=f"{label}: {item['call']}" + (f", following {np.mean(fol):.2f}" if fol else ""))
    if modes is None:
        empty(ax, "mechanism not scored (stage 1b)")
        return
    town = (calibration.get("contrasts") or {}).get((claims.get("mechanism_contrast") or "town_pairs"), {})
    if town.get("B_A0"):
        lo, hi = float(np.min(town["B_A0"])), float(np.max(town["B_A0"]))
        ax.axhspan(lo, hi, color=BAND, zorder=1, label="A0 band (range over seeds)")
        ax.axhline(float(np.mean(town["B_A0"])), color=MUTED, linewidth=0.8, zorder=2)
    ax.set_xticks(np.arange(len(modes)))
    # REF-<section> labels are wider than the tick spacing: slanted, anchored at their tick
    ax.set_xticklabels(modes, fontsize=FONT - 0.5, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_ylabel("B (T-own pairs)", fontsize=7, color=INK_2)
    ax.legend(fontsize=FONT - 0.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=2,
              handletextpad=0.3, columnspacing=1.2)


def padding_cost(ax, rows, claims):
    style_axes(ax, x_bins=4)
    order = []
    for claim in ("X", "P"):
        cid = (claims.get(claim) or {}).get("primary_contrast")
        if cid:
            order.append(cid)
    order += ["cervilla_mt_vs_5k", "xhs1022_tg1", "xhs1022_tg2", "town_pairs"]
    found = [(cid, find_row(rows, cid, "PADcost")) for cid in order]
    found = [(cid, row) for cid, row in found if row is not None]
    if not found:
        empty(ax, "PADcost not scored (stage 1b)")
        return
    y = np.arange(len(found))[::-1]
    for yy, (cid, row) in zip(y, found):
        ax.plot([num(row["ci95_dB_lo"]), num(row["ci95_dB_hi"])], [yy, yy], color=A1_COLOR, linewidth=1.2)
        ax.scatter([num(row["mean_dB"])], [yy], s=24, color=A1_COLOR, edgecolor=SURFACE, linewidth=0.8, zorder=3)
        ax.text(1.02, yy, short_verdict(row["verdict"]), transform=ax.get_yaxis_transform(), fontsize=FONT - 0.5,
                color=INK_2, va="center", ha="left")
    ax.axvline(0, color=BASELINE, linewidth=0.8)
    ax.set_ylim(y.min() - 0.6, y.max() + 0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([short_name(cid) for cid, _ in found], fontsize=FONT)
    ax.set_xlabel("ΔB = A1 PAD - A1 REF_mean (95 % CI)", fontsize=7, color=INK_2)


def plot(mi_root, output_folder_path=None) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    summary = Path(mi_root) / "summary"
    calibration_path, claims_path = summary / "calibration.json", summary / "claims.json"
    for path in (calibration_path, claims_path, summary / "verdicts.tsv"):
        if not path.is_file():
            raise FileNotFoundError(f"{path} does not exist: run summarize_metatoken_integration.py first")
    calibration = json.loads(calibration_path.read_text())
    claims = json.loads(claims_path.read_text())
    rows = read_tsv(summary / "verdicts.tsv")
    plt.rcParams.update({"font.family": "sans-serif", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(7.2, 6.0), facecolor=SURFACE)
    grid = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.1], hspace=0.62)
    top = grid[0].subgridspec(1, 5, wspace=0.5)
    # (d) carries testbed names left and verdicts right of its plot: more room between (c) and (d)
    bottom = grid[1].subgridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.5)
    planes = [fig.add_subplot(top[0, i]) for i in range(5)]
    for i, (ax, (cid, title)) in enumerate(zip(planes, testbeds(claims, calibration))):
        plane(ax, rows, calibration, cid, title)
        ax.set_xlabel("ΔF", fontsize=7, color=INK_2)
        if i == 0:
            ax.set_ylabel("ΔB (vs A0 NONE)", fontsize=7, color=INK_2)
    panel_label(planes[0], "b")
    legend = [Line2D([], [], color=c, marker=m, linewidth=1.2, markersize=4, label=label)
              for _, c, m, label in COMPARISONS]
    legend += [Line2D([], [], color=A2_COLOR, marker="o", linestyle="none", alpha=0.55, markersize=3.5,
                      label="C2 per seed")]
    legend += [Line2D([], [], color=INK_2, marker=m, linestyle="none", markerfacecolor="none", markersize=4,
                      label=f"{name} - A0 (per seed)") for m, name in CONTROL_MARKERS.values()]
    legend += [Line2D([], [], color=MUTED, linestyle=(0, (3, 2)), linewidth=0.8, label="SESOI ±dB, ±dF")]
    fig.legend(handles=legend, loc="lower center", ncol=4, fontsize=FONT - 0.5, frameon=False,
               bbox_to_anchor=(0.5, 0.97))
    ax_c = fig.add_subplot(bottom[0, 0])
    intervention(ax_c, claims, calibration)
    panel_label(ax_c, "c")
    ax_d = fig.add_subplot(bottom[0, 1])
    padding_cost(ax_d, rows, claims)
    panel_label(ax_d, "d")
    out = Path(output_folder_path) if output_folder_path else summary / "figures"
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        path = out / f"metatoken_integration.{ext}"
        tmp = out / f".metatoken_integration.tmp-{os.getpid()}.{ext}"
        fig.savefig(tmp, dpi=300, bbox_inches="tight", facecolor=SURFACE)
        os.replace(tmp, path)
        paths.append(path)
    plt.close(fig)
    return paths


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mi_root", required=True, help="MI_ROOT (summary/ read).")
    parser.add_argument("--output_folder_path", default=None, help="Default: MI_ROOT/summary/figures.")
    args = parser.parse_args(argv)
    try:
        paths = plot(args.mi_root, args.output_folder_path)
    except FileNotFoundError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    for path in paths:
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
