"""
This script draws the cells of each silver file at their coordinates (`obsm['spatial']`, um), colored by a label key
(e.g. `region_type`), to check a dataset's labels before tokenization: whether the labelled regions form contiguous
tissue structures, and whether the cells without a label (the unassigned label, light grey) lie where expected. Cells in
regions of several types (`region_annotation` == 'several types', written by prepare_lung_data.py) are drawn in dark
grey on top. A label has the same color in every panel; y increases downwards, as in the images.

Writes `<output folder>/label_maps_<label key>.png` (every section in a grid with one legend) and a larger
`<output folder>/<section>_<label key>.png` per silver file, and prints the label counts per section.

Usage (`source datasets/<dataset>.env` first; any environment with anndata and matplotlib):
```bash
python plot_label_maps.py --silver_file_paths ${SILVER_FILE_PATHS} --label_key region_type \
    --unassigned_label "${UNASSIGNED_LABEL}" --output_folder_path "${DATA_DIRECTORY_PATH}/silver/${DATASET_NAME}_label_maps"
```
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

UNASSIGNED_COLOR = "#d9d9d9"
SEVERAL_TYPES_COLOR = "#404040"
STATUS_KEY, SEVERAL_TYPES = "region_annotation", "several types"
# 37 distinct colors: tab20, Set1 and Dark2
PALETTE = list(plt.get_cmap("tab20").colors) + list(plt.get_cmap("Set1").colors) + list(plt.get_cmap("Dark2").colors)


def read_section(silver_file_path: Path,
                 label_key: str) -> tuple[str, pd.DataFrame]:
    """Title and cells (x, y, label, annotation status) of one silver file."""
    adata = ad.read_h5ad(silver_file_path, backed="r")
    if label_key not in adata.obs.columns:
        raise KeyError(f"{silver_file_path}: no obs column {label_key!r}.")
    cells = pd.DataFrame({"x": np.asarray(adata.obsm["spatial"])[:, 0], "y": np.asarray(adata.obsm["spatial"])[:, 1],
                          "label": adata.obs[label_key].astype(str).to_numpy()})
    cells["status"] = adata.obs[STATUS_KEY].astype(str).to_numpy() if STATUS_KEY in adata.obs.columns else ""
    name = str(adata.uns.get("geo_sample", silver_file_path.stem))
    annotation_names = adata.uns.get("annotation_sample_names")
    if annotation_names is not None and len(annotation_names) and list(annotation_names) != [name]:
        name = f"{name} ({', '.join(map(str, annotation_names))})"
    adata.file.close()
    return name, cells


def point_size(n_cells: int,
               panel_area_square_inches: float) -> float:
    """Marker area (points^2) that covers about half of the panel with the cells."""
    return float(np.clip(0.5 * 72 ** 2 * panel_area_square_inches / max(n_cells, 1), 0.05, 20))


def draw(ax,
         cells: pd.DataFrame,
         colors: dict,
         unassigned_label: str,
         size: float):
    several = cells["status"] == SEVERAL_TYPES
    background = (cells["label"] == unassigned_label) & ~several
    ax.scatter(cells.loc[background, "x"], cells.loc[background, "y"], s=size, c=UNASSIGNED_COLOR, linewidths=0,
               rasterized=True)
    for label, color in colors.items():
        mask = (cells["label"] == label) & ~several
        if mask.any():
            ax.scatter(cells.loc[mask, "x"], cells.loc[mask, "y"], s=size, color=color, linewidths=0, rasterized=True)
    if several.any():
        ax.scatter(cells.loc[several, "x"], cells.loc[several, "y"], s=size, c=SEVERAL_TYPES_COLOR, linewidths=0,
                   rasterized=True)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.tick_params(labelsize=6)


def legend_handles(colors: dict,
                   counts: pd.Series,
                   unassigned_label: str,
                   n_unassigned: int,
                   n_several: int) -> list:
    handles = [Line2D([], [], marker="o", linestyle="", color=color, markersize=6,
                      label=f"{label} ({int(counts[label]):,})")
               for label, color in colors.items() if counts.get(label)]
    handles.append(Line2D([], [], marker="o", linestyle="", color=UNASSIGNED_COLOR, markersize=6,
                          label=f"{unassigned_label} ({n_unassigned:,})"))
    if n_several:
        handles.append(Line2D([], [], marker="o", linestyle="", color=SEVERAL_TYPES_COLOR, markersize=6,
                              label=f"several types ({n_several:,})"))
    return handles


def main(args):
    output_folder_path = Path(args.output_folder_path)
    output_folder_path.mkdir(parents=True, exist_ok=True)
    sections = [read_section(Path(path), args.label_key) for path in args.silver_file_paths]

    # One color per label over all sections, most frequent first
    all_cells = pd.concat([cells for _, cells in sections], ignore_index=True)
    labelled = all_cells[(all_cells["label"] != args.unassigned_label) & (all_cells["status"] != SEVERAL_TYPES)]
    counts = labelled["label"].value_counts()
    if len(counts) > len(PALETTE):
        print(f"WARNING: {len(counts)} labels but {len(PALETTE)} colors; colors repeat.")
    colors = {label: PALETTE[i % len(PALETTE)] for i, label in enumerate(counts.index)}

    # Grid of all sections with one legend
    n_columns = min(3, len(sections))
    n_rows = math.ceil(len(sections) / n_columns)
    panel_inches, legend_inches, title_inches = 4.5, 1.8, 0.6
    height = panel_inches * n_rows + legend_inches + title_inches
    figure, axes = plt.subplots(n_rows, n_columns, figsize=(panel_inches * n_columns, height), squeeze=False)
    # Fixed margins (tight_layout ignores the equal-aspect boxes and lets titles overlap the tick labels above)
    figure.subplots_adjust(left=0.06, right=0.98, bottom=legend_inches / height, top=1 - title_inches / height,
                           wspace=0.25, hspace=0.35)
    for ax, (name, cells) in zip(axes.flat, sections):
        n_labelled = int(((cells["label"] != args.unassigned_label) & (cells["status"] != SEVERAL_TYPES)).sum())
        draw(ax, cells, colors, args.unassigned_label, point_size(len(cells), (panel_inches * 0.8) ** 2))
        ax.set_title(f"{name}\n{len(cells):,} cells, {n_labelled / len(cells):.0%} labelled", fontsize=8)
        print(f"== {name}: {len(cells):,} cells\n{cells['label'].value_counts().to_string()}")
    for ax in axes.flat[len(sections):]:
        ax.axis("off")
    n_unassigned = int(((all_cells["label"] == args.unassigned_label) & (all_cells["status"] != SEVERAL_TYPES)).sum())
    n_several = int((all_cells["status"] == SEVERAL_TYPES).sum())
    figure.legend(handles=legend_handles(colors, counts, args.unassigned_label, n_unassigned, n_several),
                  loc="lower center", ncol=4, fontsize=7, frameon=False)
    figure.suptitle(f"{args.label_key} (um)", fontsize=10)
    grid_path = output_folder_path / f"label_maps_{args.label_key}.png"
    figure.savefig(grid_path, dpi=args.dpi)
    plt.close(figure)
    print(f"Saved {grid_path}")

    # One larger map per section, with the labels it has
    for (name, cells), path in zip(sections, args.silver_file_paths):
        figure, ax = plt.subplots(figsize=(11, 8.5))
        draw(ax, cells, colors, args.unassigned_label, point_size(len(cells), 8 ** 2))
        section_counts = cells.loc[cells["status"] != SEVERAL_TYPES, "label"].value_counts()
        ax.set_title(f"{name}: {args.label_key} ({len(cells):,} cells; um)", fontsize=10)
        ax.legend(handles=legend_handles({label: colors[label] for label in colors if label in section_counts},
                                         section_counts, args.unassigned_label,
                                         int(section_counts.get(args.unassigned_label, 0)),
                                         int((cells["status"] == SEVERAL_TYPES).sum())),
                  loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7, frameon=False)
        figure.tight_layout()
        section_path = output_folder_path / f"{Path(path).stem}_{args.label_key}.png"
        figure.savefig(section_path, dpi=args.dpi)
        plt.close(figure)
        print(f"Saved {section_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Processing command line arguments...')
    parser.add_argument('--silver_file_paths',
                        type=str,
                        nargs='+',
                        required=True,
                        help='Silver files (one section each), e.g. ${SILVER_FILE_PATHS}.')
    parser.add_argument('--label_key',
                        type=str,
                        default='region_type',
                        help='obs column to color by.')
    parser.add_argument('--unassigned_label',
                        type=str,
                        default='Unassigned',
                        help='Label of cells outside the labelled regions (light grey).')
    parser.add_argument('--output_folder_path',
                        type=str,
                        required=True,
                        help='Folder for the PNG files.')
    parser.add_argument('--dpi',
                        type=int,
                        default=200,
                        help='Resolution of the PNG files.')
    args = parser.parse_args()

    main(args)
