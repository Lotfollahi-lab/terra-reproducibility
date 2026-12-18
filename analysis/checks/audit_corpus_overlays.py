#!/usr/bin/env python
"""
Corpus overlay audit (read-only): which silver sections of the hst_corpus_110m corpus hold the cells of two (or more)
acquisitions laid over each other in one coordinate frame?

TERRA's tokenizer builds one 16-nearest-neighbour graph per silver section file (obsm['spatial'], the cells with
filter_pass == 1, the cell itself excluded). Where a data provider filed two capture regions under one sample, or cut
samples by position out of a frame that several placements share, the section holds two tissues laid over each other
and the graph mixes them. The P0-13 regions check of the metatoken test (analysis/inference/metatoken_farm_checks.py,
check_regions; farm run of 2026-12-15) found this in 1022_batch30, 1009_batch8/9 and 1011_batch12/13, auditing only
the five skin datasets. This script applies its signals to every silver section of the corpus: every dataset of the
dataset-name files and the split file in analysis/data_preparation/hst_corpus_110m/.

Evidence per section, on its distinct rows (a row at the position of an earlier row, or a copy of a cell id on its
first copy, is a duplicated row, reported apart):
  close pairs    no metadata needed: real cell centroids never nearly coincide, tissue laid over tissue does. A close
                 cell has another cell within 0.25 x s, s = the dataset's spacing (the median over its sections of the
                 section median nearest-neighbour distance; about 7.4 um in the skin data, whose clean sections had a
                 close share of 0.0000 at the median, 90th percentile <= 0.002, and whose overlays had 4-7 % close cells
                 among their mixed cells). A section compares with its dataset at a spacing (median distance to its 8th
                 nearest cell) of 0.5-2 x the dataset's; outside that range (another coordinate unit, or a far denser
                 or sparser tissue) its own median nearest-neighbour distance is the unit instead ('own' close share).
                 Flags: a close share >= 0.01 with >= 5 close cells (a geometry outlier if also >= 4 x the dataset
                 median; a dataset whose median is itself >= 0.01 is reported as dataset-wide), or a cluster of close
                 cells in one part (>= 20 close cells and >= 2 % of the cells within 15 s of a close cell).
  keys           the Xenium output folder in the obs names (XETG<n>__<slide>__<region folder>); the acquisition column
                 pairs of the skin check (xenium_id, Xenium slide + region number, slide / section ids); every obs
                 column whose name has a slide / region / section / sample / run / roi / core / tma / library / chip /
                 donor / patient / batch ... token; the repeated Xenium cell ids (a second output filed under one
                 section repeats the ids of the first: key 'cell ids'). A usable key (values for >= 95 % of the cells,
                 <= 5 % strays) with two or more regions (>= 50 cells and >= 0.5 % of the section) is scored on
                 TERRA's graph: the foreign-neighbour fraction, the core-box overlap of its regions (>= 0.3 with a
                 fraction >= 0.01: an overlay, else border contact) and the close pairs of its mixed cells (>= 25 %
                 foreign neighbours) and of each region, which corroborate an overlay or turn border contact into a
                 partial overlay. A column name alone decides nothing: an anatomical annotation interlocks, but its
                 mixed cells have no close pairs (INFO, not corroborated).
  hard-core test cells of one acquisition never nearly coincide. Where >= 0.1 % of the cells have a close partner
                 at the section's own spacing (d1 < 0.25 x its median; clean sections: about 0.01 %, artifacts),
                 every categorical obs column (any name, 2-256 values: e.g. Histology,
                 replicate) and every acquisition key is tested: the close pairs that join two cells of the same value
                 against the number independence predicts. A value with >= 20 expected and <= 0.2 x that observed is
                 a separate layer; a column whose separate values hold >= 10 % of the close pairs names the overlaid
                 samples (separable) and is scored as a key, and corroborates its overlay (or turns border contact
                 into a partial overlay) without a dataset baseline: single-section datasets and other units are
                 judged too. Annotations of overlaid tissue pair at about the independence rate, a cell segmented
                 twice above it; FOV and tile columns are left out (border duplicates pair across tiles).
  FOV frames     a FOV column (fov, FOV, fov_id, field of view; its regions need only >= 50 cells): FOV core boxes
                 stacked over the section's box (the sum of the FOV box areas >= 1.5 x the section box's area, with a
                 median pairwise FOV box overlap >= 0.5) means FOV-local coordinates, every FOV in one frame (e.g.
                 squidpy's read.nanostring puts CenterX_local_px into obsm['spatial']). Where the obs hold CosMx local
                 and global columns (CenterX_local_px / CenterX_global_px, x_FOV_px / x_slide_mm, ...) or obsm holds
                 'spatial_fov', it says which of them obsm['spatial'] is (an affine map per axis).
Verdict of a section (its strongest finding): overlay (a key overlay that the close pairs corroborate), fov_local,
overlay_unconfirmed (a key overlay that the close pairs cannot judge: < 500 mixed cells, or the spacing is not
comparable), close_pairs (the geometry alone) -- these four are FLAGGED; then the secondary findings duplicated_rows
(>= 1 % of the rows), outputs_side_by_side (copy groups of repeated cell ids apart, >= 10 % of the cells),
not_comparable, key_not_corroborated (a key overlay whose >= 500 mixed cells have no close pairs), conflict (a column
says overlay where the obs names show one output), fov_border_pairs; else clean; unreadable / no_coordinates.

Reads the obs names, a few obs columns, obsm['spatial'] (and 'spatial_fov') and the uns scalars dataset_id / batch /
assay / tissue of every file, never X. A section is named as split_dataset.py names its cells (the prefix of the
silver cell_id), else by uns dataset_id + batch (TERRA's batch token), else by folder and file name. Writes
<out_prefix>_sections.tsv (one row per section) and <out_prefix>_summary.json (per dataset: spacing, close-share
distribution, outliers; the flagged sections with split, cell count and deciding evidence; totals by split), and
prints a report. Thresholds are those of the P0-13 check, validated on the skin data only: plot a flagged section
before excluding it. Exit status 0, also with flagged sections (2: usage error, 1: crash).

usage (farm22, a batch job: audit_corpus_overlays.lsf; or interactively on a few datasets):
  python -B audit_corpus_overlays.py --out_prefix <path prefix> [--workers 8] [--datasets 1009,1011,59]
"""
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import Counter, OrderedDict, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
HELPERS = REPO / 'analysis' / 'inference' / 'metatoken_farm_checks.py'
if not HELPERS.is_file():
    raise SystemExit(f'ERROR: {HELPERS} is missing: this script imports the close-pair and kNN helpers of the P0-13 '
                     'regions check (export analysis/inference/metatoken_farm_checks.py with analysis/checks)')
sys.path.insert(0, str(HELPERS.parent))
import metatoken_farm_checks as mfc  # noqa: E402

REPORT_FORMAT = 'terra_corpus_overlay_audit_v1'
COHORT = mfc.CORPUS_COHORT                                     # hst_corpus_110m
CORPUS_FILES = REPO / 'analysis' / 'data_preparation' / COHORT
DEFAULT_NAMES = (CORPUS_FILES / f'{COHORT}_dataset_names.txt', CORPUS_FILES / f'{COHORT}_dataset_names_additional.txt')
DEFAULT_SPLIT = CORPUS_FILES / f'{COHORT}_dataset_split.txt'
SILVER_ROOTS = tuple(mfc.SILVER_ROOTS)                         # the tokenizer read the first (lotfollahi Lustre)
FOLDER_ID = re.compile(r'^[a-z]+?(\d+)(?:[-_]|$)')             # xhb1002-AT3-1b_1p -> 1002, chl59-8b_1p -> 59
SECTION_ID = re.compile(r'^(\d+)_batch(\d+)$')
SILVER_CELL_ID = re.compile(r'^(\d+)_batch(\d+)_\d+$')         # harmonize_batch: <dataset_id>_<batch>_<i>
COHORT_REFERENCE = re.compile(r'^hst_corpus_')                 # a names file may name a cohort (hst_corpus_90m)

# Key columns, found by the tokens of their names (split at non-letters and camel case, lower case)
KEY_TOKENS = frozenset({'slide', 'slides', 'region', 'regions', 'section', 'sections', 'xenium', 'run', 'roi', 'core',
                        'cores', 'tma', 'capture', 'acquisition', 'library', 'chip', 'sample', 'samples',
                        'specimen', 'block', 'donor', 'patient', 'subject', 'individual', 'replicate', 'puck', 'batch',
                        'experiment', 'placement', 'position'})
FOV_TOKENS = frozenset({'fov', 'fovs', 'tile', 'tiles'})       # imaging tiles: FOV treatment (side by side)
SKIP_TOKENS = frozenset({'x', 'y', 'z', 'px', 'um', 'mm', 'centroid', 'center', 'centre', 'area', 'count', 'counts',
                         'score', 'scores', 'prob', 'probability', 'confidence', 'distance', 'size', 'width', 'height',
                         'mean', 'median', 'std', 'total', 'fraction', 'pct', 'percent', 'log', 'norm', 'umap', 'pca',
                         'leiden', 'louvain', 'cluster', 'clusters', 'niche', 'type', 'annotation', 'label', 'labels',
                         'pred', 'predicted', 'qc', 'pass', 'filter', 'local', 'global'})
MAX_KEY_COLUMNS = 40           # key columns read per file at most (in column order; the rest are listed as capped)
FOV_STACKED = 1.5              # FOV-local: sum of the FOV core-box areas >= 1.5 x the section's core-box area ...
FOV_PAIR_OVERLAP = 0.5         # ... and a median pairwise FOV core-box overlap >= 0.5 (tiled FOVs: ~0)
FOV_MAX_BOXES = 400            # pairwise FOV overlaps over at most this many FOVs (a fixed random subset)
MAX_PAIR_REGIONS = 400         # core-box overlaps among the largest 400 regions of a key at most (whole-slide FOV keys)
# Within-sample hard-core test. Cells of one acquisition never nearly coincide, so where samples lie over each other
# in one frame, a cell's close partner (own spacing: nearest-neighbour distance < 0.25 x the section's median) comes
# from another sample. Per column (categorical columns of any name, and the key columns; FOV and tile columns are
# left out: their border duplicates pair across FOVs too), the close pairs that join two cells of the same value are
# compared with the number independence of the two cells' values predicts. A value is a separate layer if that
# number is >= HARDCORE_MIN_EXPECTED and it holds <= HARDCORE_DEPLETION of it; a column names the layers (separable)
# if its separate values hold >= HARDCORE_MIN_COVER of the close pairs. Annotations of overlaid tissue pair at about
# the independence rate, duplicated cells (one cell segmented twice) above it.
HARDCORE_MIN_CLOSE = 20        # close pairs with a value on both cells, at least
HARDCORE_MIN_SHARE = 0.001     # and >= 0.1 % of the cells close: the test names the layers of excess close pairs (clean
                               # sections: about 0.0001, the few close pairs are segmentation artifacts that can pair
                               # across, e.g., Xenium segmentation methods; the weakest corpus overlay: 0.0039)
HARDCORE_MIN_EXPECTED = 20     # same-value pairs expected under independence for a value to be tested
HARDCORE_DEPLETION = 0.2       # a separate layer: observed same-value pairs <= 0.2 x expected
HARDCORE_MIN_COVER = 0.1       # a separable column: its separate values hold >= 10 % of the close pairs
MAX_SAMPLE_VALUES = 256        # columns with 2-256 values are tested
MAX_SAMPLE_COLUMNS = 64        # categorical columns read per file at most
HARDCORE = 'hard-core test'    # the evidence name of the test
FRAME_TOLERANCE = 1e-4         # obsm spatial = an affine map of a column pair per axis: RMS residual <= 1e-4 x range
LOCAL_PAIRS = (('CenterX_local_px', 'CenterY_local_px'), ('x_FOV_px', 'y_FOV_px'), ('x_local_px', 'y_local_px'))
GLOBAL_PAIRS = (('CenterX_global_px', 'CenterY_global_px'), ('x_global_px', 'y_global_px'),
                ('x_slide_mm', 'y_slide_mm'))
TOP_REGIONS = 8                # regions listed per key in texts and the summary (all are scored)
TOP_PAIRS = 10                 # region pairs listed per key (the largest core-box overlaps)
VERDICTS = OrderedDict([       # strongest first; the first four are flagged
    ('overlay', 'a key overlay that the close pairs corroborate'),
    ('fov_local', 'FOV-local coordinates: every FOV in one frame'),
    ('overlay_unconfirmed', 'a key overlay that the close pairs cannot judge'),
    ('close_pairs', 'close pairs alone (no key shows an overlay): a high close share or a cluster'),
    ('duplicated_rows', f'duplicated rows >= {mfc.REGION_DUPLICATED:.0%} of the rows (TERRA graph holds them twice)'),
    ('outputs_side_by_side', 'two Xenium outputs side by side (copy groups apart)'),
    ('not_comparable', "spacing not comparable with the dataset's: verify the coordinates"),
    ('key_not_corroborated', 'a key overlay whose mixed cells have no close pairs (interlocking annotation?)'),
    ('conflict', 'a column says overlay where the obs names show one output'),
    ('fov_border_pairs', 'near-coincident cells where FOVs meet'),
    ('clean', 'no finding'),
    ('no_coordinates', 'no usable coordinates'),
    ('unreadable', 'the file could not be read'),
    ('error', 'the audit crashed on this section (a bug: see the text)')])
FLAGGED = ('overlay', 'fov_local', 'overlay_unconfirmed', 'close_pairs')
SECONDARY = ('duplicated_rows', 'outputs_side_by_side', 'not_comparable', 'key_not_corroborated', 'conflict',
             'fov_border_pairs')
UNAUDITABLE = ('no_coordinates', 'unreadable', 'error')
TSV_COLUMNS = ('section', 'dataset_id', 'folder', 'split', 'held_out', 'verdict', 'flagged', 'findings', 'assay',
               'tissue', 'cells_in_file', 'cells', 'cells_distinct', 'coordinates', 'duplicated_rows',
               'duplicated_share', 'd1_median', 'spacing', 'spacing_rel', 'comparable', 'close_share', 'close_cells',
               'close_share_own', 'close_cells_own', 'dataset_spacing', 'dataset_close_median', 'geometry_outlier',
               'close_high', 'cluster_found', 'cluster_close_cells', 'cluster_cells', 'cluster_close_share',
               'cluster_x', 'cluster_y', 'usable_keys', 'key', 'key_regions', 'foreign_mean', 'core_overlap',
               'mixed_cells', 'mixed_close_share', 'partial', 'corroboration', 'fov_key', 'fovs', 'fov_stacking',
               'fov_pair_overlap_median', 'frame', 'repeated_ids', 'candidate_columns', 'evidence', 'notes', 'root',
               'path', 'seconds', 'corroborated_by', 'hardcore_tested', 'hardcore_key', 'hardcore_depletion',
               'hardcore_close_pairs', 'hardcore_cover', 'hardcore_separate')
num, fmt, short = mfc.num, mfc.fmt, mfc.short


# ------------------------------------------------------------------------------------------------------------ inputs
def read_names(paths):
    """The dataset folder names of the names files, in order, without repeats; cohort references (hst_corpus_90m in
    the additional file: the earlier cohort that the main list already holds) are returned apart."""
    names, cohorts = OrderedDict(), []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            name = line.strip()
            if not name or name.startswith('#'):
                continue
            if COHORT_REFERENCE.match(name):
                cohorts.append(name)
            else:
                names.setdefault(name, str(path))
    return list(names), cohorts


def read_split(path):
    """val_batch_ids / test_batch_ids of the split file (the TERRA-96M split; heldout_batch_ids.py holds the same
    lists): section -> 'validation' / 'test'."""
    text = Path(path).read_text()
    split = OrderedDict()
    for key, name in (('val_batch_ids', 'validation'), ('test_batch_ids', 'test')):
        m = re.search(rf'{key}\s*:\s*\[(.*?)\]', text, re.S)
        if not m:
            raise SystemExit(f'ERROR: {path} has no {key} list')
        for section in re.findall(r"['\"]([^'\"]+)['\"]", m.group(1)):
            if section in split and split[section] != name:
                raise SystemExit(f'ERROR: {path}: {section} is in both the validation and the test list')
            split[section] = name
    return split


def folder_dataset_id(name):
    m = FOLDER_ID.match(name)
    return str(int(m.group(1))) if m else None


def silver_index(names, roots, split_ids=()):
    """The silver folders of the corpus datasets: per name, the first root holding <root>/<name> (else
    <root>/hst_corpus_110m/<name>; the tokenizer read the first root), its *.h5ad files (else those below it), and the
    other roots that hold the folder too. Datasets of the split file whose id matches no listed folder are looked up by
    id (<root>/<letters><id>-*). Returns (folders, missing names, the split dataset ids without a folder)."""
    folders, missing = [], []
    seen_ids = set()

    def locate(name):
        hits = []
        for root in roots:
            for base in (root, os.path.join(root, COHORT)):
                path = os.path.join(base, name)
                if os.path.isdir(path):
                    hits.append((root, path))
                    break
        return hits

    def files_of(path):
        found = sorted(Path(path).glob('*.h5ad')) or sorted(Path(path).rglob('*.h5ad'))
        return [str(f) for f in found]

    def add(name, origin):
        hits = locate(name)
        if not hits:
            missing.append(name)
            return
        root, path = hits[0]
        files = files_of(path)
        folders.append(OrderedDict([('folder', name), ('dataset_id', folder_dataset_id(name)), ('root', root),
                                    ('path', path), ('also_in', [r for r, _ in hits[1:]]), ('origin', origin),
                                    ('files', files), ('bytes', sum(os.path.getsize(f) for f in files))]))
        seen_ids.add(folder_dataset_id(name))
    for name in names:
        add(name, 'names file')
    unmatched = []
    for d in sorted({s.split('_')[0] for s in split_ids if SECTION_ID.match(s)} - seen_ids, key=int):
        found = []
        for root in roots:
            for base in (root, os.path.join(root, COHORT)):
                if os.path.isdir(base):
                    found += [e for e in sorted(os.listdir(base))
                              if folder_dataset_id(e) == d and os.path.isdir(os.path.join(base, e))]
        found = list(OrderedDict.fromkeys(found))
        if found:
            for name in found:
                add(name, 'split file')
        else:
            unmatched.append(d)
    return folders, missing, unmatched


# ------------------------------------------------------------------------------------------------------- one section
def name_tokens(name):
    """The lower-case tokens of a column name: 'Xenium region number2' -> xenium, region, number, 2; 'slideID' ->
    slide, id; 'CenterX_local_px' -> center, x, local, px."""
    return [t.lower() for t in re.findall(r'[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+', str(name))]


def key_kind(name):
    """'fov' for a FOV column, 'acquisition' for a column with a key token, None for the other columns (and for
    columns with a coordinate / measurement / label token, e.g. CenterX_local_px, fov_x, region_type, niche)."""
    tokens = set(name_tokens(name))
    if tokens & SKIP_TOKENS:
        return None
    if tokens & FOV_TOKENS or {'field', 'view'} <= tokens:
        return 'fov'
    if tokens & KEY_TOKENS:
        return 'acquisition'
    return None


def _text(value):
    return value.decode('utf-8', 'replace') if isinstance(value, bytes) else str(value)


def h5_first_value(item):
    """The first value of an obs column of an h5ad file (a string / numeric dataset or a categorical group) as str,
    without reading the column; None where the encoding is another."""
    import h5py
    try:
        if isinstance(item, h5py.Dataset):
            return _text(item[0]) if item.shape and item.shape[0] else None
        if 'codes' in item and 'categories' in item:
            code = int(item['codes'][0])
            return _text(item['categories'][code]) if code >= 0 else None
    except Exception:
        return None
    return None


def read_section(path):
    """What the audit reads of a silver file: the obs names, the obs column names, the key columns (key_kind, at most
    MAX_KEY_COLUMNS), the skin check's acquisition columns, filter_pass, original_cell_id, the CosMx local / global
    coordinate columns, the first silver cell_id; obsm['spatial'] (x_centroid / y_centroid without it) and
    obsm['spatial_fov']; the uns scalars dataset_id, batch, assay, tissue; and the codes and categories of the
    categorical obs columns with 2-MAX_SAMPLE_VALUES categories (at most MAX_SAMPLE_COLUMNS, FOV / tile columns left
    out) for the hard-core test. Never X. Old encodings: anndata's backed reader."""
    import numpy as np
    import pandas as pd
    out = OrderedDict([('notes', []), ('categorical', OrderedDict())])

    def sample_column(c, n_categories):
        return (2 <= n_categories <= MAX_SAMPLE_VALUES and key_kind(c) != 'fov'
                and len(out['categorical']) < MAX_SAMPLE_COLUMNS)

    def select(columns):
        kinds = OrderedDict((c, key_kind(c)) for c in columns)
        keys = [c for c in columns if kinds[c]]
        out['key_columns'] = OrderedDict((c, kinds[c]) for c in keys[:MAX_KEY_COLUMNS])
        out['capped_columns'] = keys[MAX_KEY_COLUMNS:]
        combo = [c for cs in mfc.ACQUISITION_KEYS.values() for c in cs]
        frame = [c for pair in LOCAL_PAIRS + GLOBAL_PAIRS for c in pair]
        wanted = ['filter_pass', 'original_cell_id'] + list(out['key_columns']) + combo + frame
        return [c for c in OrderedDict.fromkeys(wanted) if c in columns]
    try:
        import h5py
        read_elem = mfc._read_elem()
        with h5py.File(path, 'r') as f:
            g = f['obs']
            index_key = _text(g.attrs.get('_index', '_index'))
            names = np.asarray(read_elem(g[index_key])).astype(str)
            columns = [_text(c) for c in g.attrs.get('column-order', [])] or [k for k in g.keys() if k != index_key]
            out['columns'] = columns
            wanted = select(columns)
            obsm_keys = list(f['obsm'].keys()) if 'obsm' in f else []
            if 'spatial' not in obsm_keys:
                wanted += [c for c in ('x_centroid', 'y_centroid') if c in columns and c not in wanted]
            data = OrderedDict((c, read_elem(g[c])) for c in wanted if c in g)
            out['obs'] = pd.DataFrame(data, index=pd.Index(names))
            for c in columns:  # categorical columns: codes and categories only
                item = g.get(c)
                if (isinstance(item, h5py.Group) and 'codes' in item and 'categories' in item
                        and sample_column(c, item['categories'].shape[0])):
                    out['categorical'][c] = (np.asarray(item['codes'][:], dtype=np.int64),
                                             [_text(x) for x in item['categories'][:]])
            out['first_cell_id'] = h5_first_value(g['cell_id']) if 'cell_id' in g else None
            out['obsm_keys'] = obsm_keys
            out['spatial'] = np.asarray(read_elem(f['obsm']['spatial'])) if 'spatial' in obsm_keys else None
            out['spatial_fov'] = (np.asarray(read_elem(f['obsm']['spatial_fov'])) if 'spatial_fov' in obsm_keys
                                  else None)
            out['uns'] = OrderedDict()
            for key in ('dataset_id', 'batch', 'assay', 'tissue'):
                if 'uns' in f and key in f['uns']:
                    value = read_elem(f['uns'][key])
                    value = value.item() if hasattr(value, 'item') else value
                    out['uns'][key] = _text(value) if isinstance(value, bytes) else value
    except Exception as error:  # old encodings: anndata's own reader (backed: X stays on disk)
        import anndata as ad
        a = ad.read_h5ad(path, backed='r')
        try:
            out['columns'] = [str(c) for c in a.obs.columns]
            wanted = select(out['columns'])
            if 'spatial' not in a.obsm:
                wanted += [c for c in ('x_centroid', 'y_centroid') if c in a.obs.columns and c not in wanted]
            out['obs'] = a.obs[wanted].copy()
            out['obs'].index = a.obs_names.astype(str)
            for c in a.obs.columns:
                column = a.obs[c]
                if isinstance(column.dtype, pd.CategoricalDtype) and sample_column(str(c), len(column.cat.categories)):
                    out['categorical'][str(c)] = (column.cat.codes.to_numpy().astype(np.int64),
                                                  [str(x) for x in column.cat.categories])
            out['first_cell_id'] = str(a.obs['cell_id'].iloc[0]) if 'cell_id' in a.obs and a.n_obs else None
            out['obsm_keys'] = list(a.obsm.keys())
            out['spatial'] = np.asarray(a.obsm['spatial']) if 'spatial' in a.obsm else None
            out['spatial_fov'] = np.asarray(a.obsm['spatial_fov']) if 'spatial_fov' in a.obsm else None
            out['uns'] = OrderedDict((k, a.uns[k]) for k in ('dataset_id', 'batch', 'assay', 'tissue') if k in a.uns)
            out['notes'].append(f'read with anndata ({type(error).__name__}: {str(error)[:120]})')
        finally:
            a.file.close()
    return out


def section_name(meta, path, dataset_id):
    """The section id <dataset_id>_batch<b>: the prefix of the first silver cell_id (split_dataset.py assigns rows to
    splits by it), else uns dataset_id + batch (TERRA's batch token), else the folder's dataset id + the batch number
    of the file name. (section, source, a note where the sources disagree or None)."""
    found = OrderedDict()
    m = SILVER_CELL_ID.match(meta.get('first_cell_id') or '')
    if m:
        found['cell_id'] = f'{int(m.group(1))}_batch{int(m.group(2))}'
    uns = meta.get('uns') or {}
    md = re.match(r'^(\d+)(?:\.0+)?$', str(uns.get('dataset_id', '')).strip())
    mb = re.match(r'^batch(\d+)$', str(uns.get('batch', '')).strip())
    if md and mb:
        found['uns'] = f'{int(md.group(1))}_batch{int(mb.group(1))}'
    mf = re.search(r'batch(\d+)\.h5ad$', os.path.basename(path))
    if mf and dataset_id is not None:
        found['file'] = f'{dataset_id}_batch{int(mf.group(1))}'
    if not found:
        return None, None, 'no section id (no silver cell_id, uns dataset_id / batch or batch<b>.h5ad)'
    source, section = next(iter(found.items()))
    note = (None if len(set(found.values())) == 1 else
            'section ids disagree: ' + ', '.join(f'{k} {v}' for k, v in found.items()) + f' (uses {source})')
    return section, source, note


def region_table(values, xy, min_cells, min_fraction):
    """The regions of a key (mfc.region_table, coded, with a minimum fraction of 0 for FOVs): values with >= min_cells
    cells (all cells in a smaller section) and >= min_fraction of the section, largest first (ties by value), with
    bounding boxes [x_min, x_max, y_min, y_max] and core boxes (the REGION_CORE quantiles; None without coordinates).
    Returns (regions, every cell's region index (-1: a stray or missing value), stray cells, the 5 largest stray values,
    values)."""
    import numpy as np
    import pandas as pd
    n = len(values)
    codes, uniques = pd.factorize(np.asarray(values, dtype=object))
    counts = np.bincount(codes[codes >= 0], minlength=len(uniques))
    threshold = max(min(min_cells, n), min_fraction * n)
    big = sorted(np.flatnonzero(counts >= threshold).tolist(), key=lambda i: (-counts[i], str(uniques[i])))
    cell_region = np.full(n, -1, dtype=np.int64)
    if big:
        region_of = np.full(len(uniques), -1, dtype=np.int64)
        region_of[big] = np.arange(len(big))
        cell_region[codes >= 0] = region_of[codes[codes >= 0]]
    regions = []
    if xy is not None and big:
        members = split_by_code(cell_region, len(big))
        for i, rows in zip(big, members):
            p = xy[rows]
            q = np.quantile(p[:, :2], mfc.REGION_CORE, axis=0)
            regions.append({'value': str(uniques[i]), 'n': int(counts[i]),
                            'bbox': [round(float(p[:, 0].min()), 1), round(float(p[:, 0].max()), 1),
                                     round(float(p[:, 1].min()), 1), round(float(p[:, 1].max()), 1)],
                            'core': [round(float(q[0, 0]), 1), round(float(q[1, 0]), 1), round(float(q[0, 1]), 1),
                                     round(float(q[1, 1]), 1)]})
    else:
        regions = [{'value': str(uniques[i]), 'n': int(counts[i]), 'bbox': None, 'core': None} for i in big]
    small = np.flatnonzero(counts < threshold)
    top = small[np.argsort(-counts[small], kind='stable')[:5]]
    return (regions, cell_region, int(counts[small].sum()), {str(uniques[i]): int(counts[i]) for i in top},
            int(len(uniques)))


def split_by_code(codes, k):
    """The row indices of every code 0..k-1 (one sort instead of k comparisons)."""
    import numpy as np
    rows = np.flatnonzero(codes >= 0)
    rows = rows[np.argsort(codes[rows], kind='stable')]
    bounds = np.searchsorted(codes[rows], np.arange(k + 1))
    return [rows[bounds[j]:bounds[j + 1]] for j in range(k)]


def box_overlaps(boxes):
    """For every pair i < j of boxes [x0, x1, y0, y1]: the intersection area over the smaller box's area (NaN where
    the smaller box has no area), as mfc.bbox_overlap. (i, j, overlap) arrays."""
    import numpy as np
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    i, j = np.triu_indices(len(b), 1)
    width = np.minimum(b[i, 1], b[j, 1]) - np.maximum(b[i, 0], b[j, 0])
    height = np.minimum(b[i, 3], b[j, 3]) - np.maximum(b[i, 2], b[j, 2])
    area = (b[:, 1] - b[:, 0]) * (b[:, 3] - b[:, 2])
    smaller = np.minimum(area[i], area[j])
    with np.errstate(divide='ignore', invalid='ignore'):
        overlap = np.where(smaller > 0, np.clip(width, 0, None) * np.clip(height, 0, None) / smaller, np.nan)
    return i, j, overlap


def fov_facts(fact, xy):
    """FOV-local coordinates from a FOV key: the sum of its FOVs' core-box areas over the core-box area of the
    section (stacking; tiled FOVs ~1 or less, FOVs in one frame ~ their number) and the median pairwise core-box
    overlap of its FOVs (at most FOV_MAX_BOXES, a fixed random subset)."""
    import numpy as np
    boxes = np.asarray([r['core'] for r in fact['regions']], dtype=float)
    q = np.quantile(xy[:, :2], mfc.REGION_CORE, axis=0)
    section = (q[1, 0] - q[0, 0]) * (q[1, 1] - q[0, 1])
    areas = (boxes[:, 1] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 2])
    stacking = float(areas.sum() / section) if section > 0 else float('nan')
    subset = boxes
    if len(boxes) > FOV_MAX_BOXES:
        subset = boxes[np.sort(np.random.default_rng(0).choice(len(boxes), FOV_MAX_BOXES, replace=False))]
    overlap = box_overlaps(subset)[2]
    median = float(np.nanmedian(overlap)) if np.isfinite(overlap).any() else float('nan')
    fact.update(fovs=len(boxes), fov_stacking=num(stacking, 3), fov_pair_overlap_median=num(median, 3),
                fov_local=bool(len(boxes) >= 2 and stacking >= FOV_STACKED and median >= FOV_PAIR_OVERLAP))


def affine_match(a, b):
    """Is a (n, 2) an affine map of b (n, 2) axis by axis (a = c b + d) to an RMS residual <= FRAME_TOLERANCE x the
    range of a? None with fewer than 3 finite rows."""
    import numpy as np
    a, b = np.asarray(a, dtype=float)[:, :2], np.asarray(b, dtype=float)[:, :2]
    ok = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    if ok.sum() < 3:
        return None
    for axis in (0, 1):
        x, y = b[ok, axis], a[ok, axis]
        span = float(np.ptp(y))
        if span == 0 or float(np.ptp(x)) == 0:
            return bool(span == 0 and float(np.ptp(x)) == 0)
        xc = x - x.mean()
        slope = float((xc * (y - y.mean())).sum() / (xc * xc).sum())
        residual = y - y.mean() - slope * xc
        if math.sqrt(float((residual * residual).mean())) > FRAME_TOLERANCE * span:
            return False
    return True


def coordinate_frame(obs, xy, spatial_fov):
    """Which frame obsm['spatial'] is, from the CosMx coordinate columns of the obs (LOCAL_PAIRS, GLOBAL_PAIRS) and
    obsm['spatial_fov'] (squidpy: the global frame): 'local' (an affine map of local columns, of no global pair),
    'global', 'neither' or None (nothing to compare); with the matches."""
    import numpy as np
    import pandas as pd
    matches = OrderedDict()
    for kind, pairs in (('local', LOCAL_PAIRS), ('global', GLOBAL_PAIRS)):
        for pair in pairs:
            if all(c in obs.columns for c in pair):
                other = np.column_stack([pd.to_numeric(pd.Series(np.asarray(obs[c])), errors='coerce') for c in pair])
                matches['/'.join(pair)] = (kind, affine_match(xy, other))
    if spatial_fov is not None:
        matches["obsm['spatial_fov']"] = ('global', affine_match(xy, spatial_fov))
    if not matches:
        return None, matches
    local = any(k == 'local' and m for k, m in matches.values())
    glob_ = any(k == 'global' and m for k, m in matches.values())
    return ('global' if glob_ else 'local' if local else 'neither'), matches


def candidate_keys(obs, key_columns):
    """The keys of a section's cells: name -> (kind, columns, positional Series of str with NaN, Counter of
    placeholders). obs_names: XETG<instrument>:<slide>:<region folder> of the Xenium output folder in the names (as
    mfc.region_keys); the skin check's acquisition column keys (mfc.ACQUISITION_KEYS, a combined key needs all its
    columns); every key column alone (kind 'fov' or 'acquisition'; the column of a one-column skin key is not
    repeated)."""
    import numpy as np
    import pandas as pd
    keys = OrderedDict()
    match = pd.Series(np.asarray(obs.index).astype(str)).str.extract(mfc.REGION_NAME)
    hit = match[0].notna()
    values = pd.Series(np.nan, index=match.index, dtype=object)
    values[hit] = 'XETG' + match.loc[hit, 0] + ':' + match.loc[hit, 1] + ':' + match.loc[hit, 2].fillna('')
    keys['obs_names'] = ('acquisition', [], values, Counter())
    single = set()
    for name, columns in mfc.ACQUISITION_KEYS.items():
        if all(c in obs.columns for c in columns):
            found = Counter()
            parts = [mfc.key_values(obs[c], found) for c in columns]
            keys[name] = ('acquisition', list(columns),
                          parts[0] if len(parts) == 1 else parts[0].str.cat(parts[1:], sep='|'), found)
            if len(columns) == 1:
                single.add(columns[0])
    for column, kind in key_columns.items():
        if column in obs.columns and column not in single:
            found = Counter()
            keys[column] = (kind, [column], mfc.key_values(obs[column], found), found)
    return keys


def key_tier(name, kind):
    """The order in which keys decide: the output folder, the skin check's column keys, other columns, the cell ids."""
    return 0 if name == 'obs_names' else 1 if name in mfc.ACQUISITION_KEYS else 3 if kind == 'ids' else 2


def hardcore_test(codes, categories, nn, close):
    """The hard-core test of one column (HARDCORE_*): codes of the distinct cells (-1: no value), every cell's nearest
    neighbour nn and the close cells. Per value: the close pairs of its cells (held), those whose partner holds the
    same value (same) and the number independence predicts (held x the share of the value among the partners). None
    with fewer than HARDCORE_MIN_CLOSE close pairs with a value on both cells; else OrderedDict(close_pairs, same,
    expected, depletion = same / expected, separable, cover = the separate values' share of the close pairs,
    separate = [[value, held, same, expected], ...] largest first)."""
    import numpy as np
    i = np.flatnonzero(close)
    a, b = codes[i], codes[nn[i]]
    ok = (a >= 0) & (b >= 0)
    a, b = a[ok], b[ok]
    n = len(a)
    if n < HARDCORE_MIN_CLOSE:
        return None
    k = int(max(a.max(), b.max())) + 1
    held = np.bincount(a, minlength=k)
    expected = held * (np.bincount(b, minlength=k) / n)
    same = np.bincount(a[a == b], minlength=k)
    separate = (expected >= HARDCORE_MIN_EXPECTED) & (same <= HARDCORE_DEPLETION * expected)
    order = np.flatnonzero(separate)[np.argsort(-held[separate], kind='stable')]
    covered = int(held[separate].sum())
    return OrderedDict([
        ('close_pairs', n), ('same', int(same.sum())), ('expected', round(float(expected.sum()), 1)),
        ('depletion', num(float(same.sum() / expected.sum())) if expected.sum() > 0 else None),
        ('separable', bool(covered >= max(HARDCORE_MIN_CLOSE, HARDCORE_MIN_COVER * n))), ('cover', num(covered / n)),
        ('separate', [[categories[v] if v < len(categories) else str(v), int(held[v]), int(same[v]),
                       round(float(expected[v]), 1)] for v in order[:TOP_REGIONS]])])


def audit_section(task):
    """The facts of one silver section file (run in a worker): name, split-independent counts, the cells as TERRA
    tokenizes them (filter_pass == 1) and their coordinates (obsm spatial, every column; else x/y_centroid), duplicated
    rows; on the distinct rows the keys (candidate_keys and the repeated cell ids, counted within one value of the keys
    that split the section, as audit_regions), their regions and, on TERRA's graph (16 neighbours, built only if a key
    has two regions), foreign-neighbour fractions, mixed cells and overlay / contact (mfc.mark_overlay; FOV keys get
    fov_facts instead of a vote); the coordinate frame; every distinct cell's nearest-neighbour distance (_d1), the
    coordinates (_xy) and the distances of each scored key's mixed cells and regions (_key_d1), arrays that the
    dataset step (finalize_dataset) scores and drops."""
    import numpy as np
    import pandas as pd
    t0 = time.time()
    f = OrderedDict([('section', None), ('dataset_id', task['dataset_id']), ('folder', task['folder']),
                     ('root', task['root']), ('path', task['path']), ('status', 'ok'), ('notes', []), ('keys', {}),
                     ('n', None), ('n_distinct', None), ('cells_in_file', None), ('coordinates', 'none')])
    try:
        meta = read_section(task['path'])
    except Exception as error:
        f['status'] = 'unreadable'
        f['error'] = f'{type(error).__name__}: {str(error)[:200]}'
        mf = re.search(r'batch(\d+)\.h5ad$', os.path.basename(task['path']))
        f['section'] = (f"{task['dataset_id']}_batch{int(mf.group(1))}" if mf and task['dataset_id'] else
                        f"{task['folder']}/{os.path.basename(task['path'])}")
        f['seconds'] = round(time.time() - t0, 2)
        return f
    f['notes'] += meta['notes']
    section, source, note = section_name(meta, task['path'], task['dataset_id'])
    f['section'] = section or f"{task['folder']}/{os.path.basename(task['path'])}"
    f['section_source'] = source
    if note:
        f['notes'].append(note)
    uns = meta.get('uns') or {}
    f['assay'], f['tissue'] = str(uns.get('assay', '')), str(uns.get('tissue', ''))
    f['candidate_columns'] = list(meta['key_columns'])
    if meta['capped_columns']:
        f['notes'].append(f"{len(meta['capped_columns'])} more key columns not read: "
                          f"{short(meta['capped_columns'], 5)}")
    obs = meta['obs']
    f['cells_in_file'] = n_file = int(len(obs))
    keep = np.ones(n_file, dtype=bool)
    if 'filter_pass' in obs.columns:
        keep = np.asarray(pd.to_numeric(pd.Series(np.asarray(obs['filter_pass'])), errors='coerce')) == 1
        if not keep.all():
            f['notes'].append(f'filter_pass: {int((~keep).sum())} cells left out (as TERRA filter_cells)')
    coords, spatial = None, meta.get('spatial')
    if spatial is not None and spatial.ndim == 2 and len(spatial) == n_file and spatial.shape[1] >= 2:
        coords, f['coordinates'] = np.asarray(spatial, dtype=float), f'obsm spatial ({spatial.shape[1]} columns)'
    elif 'x_centroid' in obs.columns and 'y_centroid' in obs.columns:
        coords = np.column_stack([pd.to_numeric(pd.Series(np.asarray(obs[c])), errors='coerce')
                                  for c in ('x_centroid', 'y_centroid')]).astype(float)
        f['coordinates'] = 'x_centroid/y_centroid (no obsm spatial)'
    elif spatial is not None:
        f['notes'].append(f'obsm spatial of shape {tuple(spatial.shape)} for {n_file} cells: not used')
    spatial_fov = meta.get('spatial_fov')
    if coords is not None:
        finite = np.isfinite(coords).all(axis=1)
        if not finite[keep].all():
            f['notes'].append(f'{int((keep & ~finite).sum())} cells without finite coordinates left out')
        keep &= finite
        coords = coords[keep]
        if spatial_fov is not None:
            spatial_fov = spatial_fov[keep] if len(spatial_fov) == n_file else None
    obs = obs[keep]
    f['n'] = n = int(len(obs))
    positions = len(np.unique(coords, axis=0)) if coords is not None and n else 0
    if coords is not None and n and positions < max(3, mfc.REGION_DEGENERATE * n):
        f['notes'].append(f'degenerate coordinates: {positions} positions for {n} cells')
        f['coordinates'] += ' (degenerate: not used)'
        coords = None
    keys_all = candidate_keys(obs, meta['key_columns'])
    id_source, ids_all = mfc.cell_ids(obs)
    ids_all = ids_all.reset_index(drop=True)
    dup, earlier = (mfc.duplicated_rows(coords, ids_all) if coords is not None and n else
                    (np.zeros(n, dtype=bool), np.full(n, -1)))
    distinct = ~dup
    f['n_distinct'] = m = int(distinct.sum())
    f['duplicated'] = OrderedDict([('rows', int(dup.sum())), ('share', num(dup.sum() / n) if n else None),
                                   ('same_id', 0)])
    if dup.any():
        rows, origin = np.flatnonzero(dup), earlier[dup]
        f['duplicated']['same_id'] = int((pd.Series(ids_all.to_numpy()[rows]) ==
                                          pd.Series(ids_all.to_numpy()[origin])).sum())
    keys = OrderedDict((name, (kind, columns, values[distinct].reset_index(drop=True), found))
                       for name, (kind, columns, values, found) in keys_all.items())
    xy_all = coords[:, :2] if coords is not None else None
    obs, ids = obs[distinct], ids_all[distinct].reset_index(drop=True)
    coords = coords[distinct] if coords is not None else None
    xy = coords[:, :2] if coords is not None else None
    if spatial_fov is not None:
        spatial_fov = spatial_fov[distinct]
    codes = OrderedDict()

    def score(name, fact, cell_region):
        regions = fact['regions']
        if fact['usable'] and len(regions) < 2 and (regions or fact['kind'] == 'ids'):
            fact['foreign_mean'], fact['foreign_share'] = 0.0, 0.0
        elif fact['usable'] and len(regions) >= 2:
            codes[name] = cell_region
            if xy is not None:
                if fact['kind'] == 'fov':
                    fov_facts(fact, xy)
                pairs = regions[:MAX_PAIR_REGIONS]  # the largest regions (regions are sorted by size)
                if len(regions) > MAX_PAIR_REGIONS:
                    fact['overlap_regions'] = MAX_PAIR_REGIONS
                i, j, overlap = box_overlaps([r['core'] for r in pairs])
                ranked = np.argsort(-np.nan_to_num(overlap, nan=-1.0), kind='stable')[:TOP_PAIRS]
                fact['overlap'] = [[pairs[i[p]]['value'], pairs[j[p]]['value'], num(float(overlap[p]))]
                                   for p in ranked]
        f['keys'][name] = fact
    def evaluate(name, kind, columns, values, placeholders):
        """A key's regions, usability and (score) codes / core-box overlaps."""
        valid = int(values.notna().sum())
        coverage = valid / m if m else 0.0
        regions, cell_region, n_strays, strays, n_values = region_table(
            values, xy, mfc.REGION_MIN_CELLS, 0.0 if kind == 'fov' else mfc.REGION_MIN_FRACTION)
        usable, reason = True, ''
        if coverage < mfc.REGION_COVERAGE:
            usable, reason = False, f'values for {coverage:.1%} of the cells' + (
                f' (placeholders {dict(placeholders.most_common(3))} count as missing)' if placeholders else '')
        elif n_strays > mfc.REGION_MAX_STRAYS * valid:
            usable, reason = False, f'fragmented: {n_values} values, {n_strays / valid:.1%} of the cells in strays'
        fact = OrderedDict([('kind', kind), ('columns', columns), ('coverage', num(coverage)), ('usable', usable),
                            ('reason', reason), ('n_values', n_values), ('regions', regions), ('n_strays', n_strays),
                            ('strays', strays), ('foreign_mean', None), ('foreign_share', None), ('overlap', [])])
        if placeholders:
            fact['placeholders'] = dict(placeholders.most_common(5))
        score(name, fact, cell_region)
        return fact
    for name, (kind, columns, values, placeholders) in keys.items():
        evaluate(name, kind, columns, values, placeholders)
    # The repeated Xenium cell ids: copies within one value of the keys that split the section (FOV keys too: CosMx
    # numbers its cells per FOV)
    split = [k for k, kf in f['keys'].items() if kf['usable'] and kf['n_values'] >= 2]
    partition = None
    for k in split:
        part = keys[k][2].fillna('').astype(str)
        partition = part if partition is None else partition + '\x1f' + part
    copies_all, n_repeated = mfc.copy_labels(ids_all)
    copies, n_scored = mfc.copy_labels(ids, partition)
    valid = int(ids.notna().sum())
    coverage = valid / m if m else 0.0
    regions, cell_region, n_strays, strays, n_values = region_table(copies, xy, mfc.REGION_MIN_CELLS,
                                                                    mfc.REGION_MIN_FRACTION)
    usable, reason = True, ''
    if coverage < mfc.REGION_COVERAGE:
        usable, reason = False, f'values for {coverage:.1%} of the cells'
    elif ids.nunique() < 0.2 * valid:
        usable, reason = False, f'not per-cell ids: {ids.nunique()} distinct values for {valid} cells'
    fact = OrderedDict([('kind', 'ids'), ('columns', [id_source]), ('coverage', num(coverage)), ('usable', usable),
                        ('reason', reason), ('n_values', n_values), ('regions', regions), ('n_strays', n_strays),
                        ('strays', strays), ('foreign_mean', None), ('foreign_share', None), ('overlap', []),
                        ('repeated_ids', n_repeated), ('repeated_scored', n_scored), ('partition', split or None),
                        ('cells_in_copies', int(copies.notna().sum())), ('twins', 0), ('twin_apart_median', None)])
    if n_repeated and xy_all is not None:
        distances = mfc.twin_distances(ids_all, copies_all, xy_all)
        if len(distances):
            same = distances <= mfc.REGION_SAME_POSITION
            fact.update(twins=int(len(distances)), twins_same_position=num(float(same.mean())),
                        twin_apart_median=num(float(np.median(distances[~same])), 1) if (~same).any() else None)
    score('cell ids', fact, cell_region)
    # TERRA's graph (only if a key has two regions) and the nearest-neighbour distances
    query, key_d1 = None, OrderedDict()
    if coords is not None and m >= 2:
        query = mfc.knn_query(coords, max(mfc.REGION_K, mfc.REGION_SPACING_K) if codes else mfc.REGION_SPACING_K)
    # The hard-core test on the close pairs at the section's own spacing: the categorical columns (any name) and the
    # acquisition keys with 2-MAX_SAMPLE_VALUES values; a separable column that is no key yet is scored as one
    f['hardcore'], f['hardcore_tested'] = OrderedDict(), 0
    tests = OrderedDict()
    if query is not None and query[1].shape[1] >= 2:
        nn = query[0][:, 1]
        close = query[1][:, 1] < mfc.REGION_CLOSE * float(np.median(query[1][:, 1]))
        if close.sum() >= HARDCORE_MIN_CLOSE and close.mean() >= HARDCORE_MIN_SHARE:
            for name, (column_codes, categories) in meta['categorical'].items():
                if len(column_codes) == n_file:
                    tests[name] = (column_codes[keep][distinct], categories)
            for name, (kind, columns, values, _) in keys.items():
                if kind == 'acquisition' and name not in tests:
                    column_codes, uniques = pd.factorize(np.asarray(values, dtype=object))
                    if 2 <= len(uniques) <= MAX_SAMPLE_VALUES:
                        tests[name] = (np.asarray(column_codes, dtype=np.int64), [str(u) for u in uniques])
            f['hardcore_tested'] = len(tests)
            for name, (column_codes, categories) in tests.items():
                result = hardcore_test(column_codes, categories, nn, close)
                if result:
                    f['hardcore'][name] = result
    for name in [k for k, r in f['hardcore'].items() if r['separable']]:
        if name not in f['keys']:
            column_codes, categories = tests[name]
            labels = np.asarray(categories, dtype=object)
            values = mfc.key_values(np.where(column_codes >= 0, labels[np.clip(column_codes, 0, None)], None))
            evaluate(name, 'acquisition', [name], values, Counter())
        f['keys'][name]['hardcore'] = f['hardcore'][name]
    if codes and query is not None and query[1].shape[1] < min(mfc.REGION_K + 1, m):
        query = mfc.knn_query(coords, max(mfc.REGION_K, mfc.REGION_SPACING_K))  # the graph needs 16 neighbours
    if codes and query is not None:
        neighbours = mfc.knn_neighbours(coords, query=query)
        for name, c in codes.items():
            fraction, mean, share, scored = mfc.foreign_fraction(c, neighbours)
            mixed = np.nan_to_num(fraction, nan=0.0) >= mfc.REGION_FOREIGN_CELL
            f['keys'][name].update(foreign_mean=num(mean), foreign_share=num(share), cells_scored=scored,
                                   mixed_cells=int(mixed.sum()))
            members = split_by_code(c, len(f['keys'][name]['regions']))
            key_d1[name] = {'mixed': query[1][mixed, 1], 'regions': [query[1][rows, 1] for rows in members]}
    f['d1_median'] = f['spacing'] = None
    if query is not None and np.isfinite(query[1]).all():
        d1 = query[1][:, 1]
        f['_d1'], f['_xy'], f['_key_d1'] = d1, xy, key_d1
        f['d1_median'] = float(f'{float(np.median(d1)):.4g}')
        f['spacing'] = float(f'{float(np.median(query[1][:, min(mfc.REGION_SPACING_K, query[1].shape[1] - 1)])):.4g}')
    for fact in f['keys'].values():
        mfc.mark_overlay(fact)
    # The output folder in the obs names outranks the columns: where it shows no overlay, a column that says overlay
    # is a conflict (as audit_regions)
    names = f['keys']['obs_names']
    f['conflicts'] = []
    if names['usable'] and not names['contaminated']:
        for k, kf in f['keys'].items():
            if kf['kind'] == 'acquisition' and k != 'obs_names' and kf['contaminated']:
                kf.update(contaminated=False, contact=False, conflict=True)
                f['conflicts'].append(k)
    f['usable_keys'] = [k for k, kf in f['keys'].items() if kf['usable'] and kf['kind'] != 'ids']
    id_fact = f['keys']['cell ids']
    f['repeated_ids'] = id_fact['repeated_ids'] if id_fact['usable'] else 0
    fovs = [k for k, kf in f['keys'].items() if kf['kind'] == 'fov' and kf.get('fovs')]
    f['fov_key'] = max(fovs, key=lambda k: f['keys'][k]['fovs']) if fovs else None
    # FOV-local coordinates: stacked FOV boxes (fov_facts), or obsm spatial = the local columns while a global pair
    # exists or the FOV key holds several FOVs
    frame_matches = OrderedDict()
    f['frame'] = None
    if xy is not None and n:
        f['frame'], frame_matches = coordinate_frame(obs, xy, spatial_fov)
    f['frame_matches'] = OrderedDict((k, v[1]) for k, v in frame_matches.items())
    several_fovs = bool(f['fov_key'] and f['keys'][f['fov_key']]['fovs'] >= 2)
    fov_local_by_frame = bool(f['frame'] == 'local' and (any(v[0] == 'global' for v in frame_matches.values())
                                                         or several_fovs))
    f['fov_local'] = bool(fov_local_by_frame or any(f['keys'][k].get('fov_local') for k in fovs))
    f['fov_local_by'] = ([k for k in fovs if f['keys'][k].get('fov_local')]
                         + (['coordinate columns'] if fov_local_by_frame else []))
    f['seconds'] = round(time.time() - t0, 2)
    return f


def audit_section_guarded(task):
    """audit_section; a crash (a bug, not an unreadable file) becomes a section with status 'error' and the run goes
    on."""
    try:
        return audit_section(task)
    except Exception as error:
        import traceback
        mf = re.search(r'batch(\d+)\.h5ad$', os.path.basename(task['path']))
        return OrderedDict([
            ('section', f"{task['dataset_id']}_batch{int(mf.group(1))}" if mf and task['dataset_id'] else
             f"{task['folder']}/{os.path.basename(task['path'])}"), ('dataset_id', task['dataset_id']),
            ('folder', task['folder']), ('root', task['root']), ('path', task['path']), ('status', 'error'),
            ('error', f'{type(error).__name__}: {str(error)[:200]} | ' + ' / '.join(
                line.strip() for line in traceback.format_exc().strip().splitlines()[-4:])),
            ('notes', []), ('keys', {}), ('n', None), ('n_distinct', None), ('cells_in_file', None),
            ('coordinates', 'none')])


# ------------------------------------------------------------------------------------------------------ one dataset
def judge_keys(f, spacing, median_close):
    """The close pairs of every key with an overlay or border contact (as mfc.judge_overlay: the close share of its
    mixed cells, mixed_corroborate, and its region with the highest close share that passes the rule, best_group);
    then the section's overlay: the overlaid keys (no FOV key, no conflict) and the touching keys whose mixed cells
    corroborate (a partial overlay); corroborated if the section is a geometry outlier or a key's mixed cells or one of
    its regions are; the deciding key: corroborated first, then by key_tier, foreign-neighbour fraction, regions."""
    for k, kd in f.get('_key_d1', {}).items():
        kf = f['keys'][k]
        if not (kf.get('contaminated') or kf.get('contact')):
            continue
        share, cells, _ = mfc.close_pairs(kd['mixed'], spacing)
        kf['mixed_close_share'], kf['mixed_close_cells'] = num(share), cells
        kf['mixed_corroborate'] = mfc.geometry_outlier(share, median_close, cells)
        best = None
        for r, d in zip(kf['regions'], kd['regions']):
            share_r, cells_r, _ = mfc.close_pairs(d, spacing)
            if mfc.geometry_outlier(share_r, median_close, cells_r) and (best is None or share_r > best[1]):
                best = (r['value'], share_r, cells_r)
        kf['best_group'] = (OrderedDict([('value', best[0]), ('close_share', num(best[1])), ('close_cells', best[2])])
                            if best else None)
    decide_overlay(f, judged=True)


def decide_overlay(f, judged):
    """The overlay verdict of a section from its keys (see judge_keys; judged False: spacing not comparable, so the
    dataset's close pairs say nothing). A separable key of the hard-core test corroborates on its own (its close pairs
    join cells of different values only; the test needs no dataset baseline), also turning border contact into a
    partial overlay."""
    overlaid, corroborated = [], []
    for k, kf in f['keys'].items():
        if kf['kind'] == 'fov' or kf.get('conflict') or not kf['usable']:
            continue
        hard = bool((kf.get('hardcore') or {}).get('separable'))
        if kf.get('contaminated'):
            overlaid.append(k)
            if hard or (judged and (kf.get('mixed_corroborate') or kf.get('best_group'))):
                corroborated.append(k)
        elif kf.get('contact') and (hard or (judged and kf.get('mixed_corroborate'))):
            kf.update(contaminated=True, contact=False, partial=True)
            overlaid.append(k)
            corroborated.append(k)
    f['overlay_keys'], f['contaminated'] = overlaid, bool(overlaid)
    f['contacts'] = [k for k, kf in f['keys'].items() if kf.get('contact') and kf['kind'] != 'fov']
    if not overlaid:
        return
    key = min(corroborated or overlaid, key=lambda k: (key_tier(k, f['keys'][k]['kind']),
                                                       -(f['keys'][k]['foreign_mean'] or 0.0),
                                                       -len(f['keys'][k]['regions'])))
    kf = f['keys'][key]
    f.update(key=key, foreign_mean=kf['foreign_mean'], foreign_share=kf['foreign_share'], overlay=kf['overlay'],
             partial=bool(kf.get('partial')))
    hard = [k for k in corroborated if (f['keys'][k].get('hardcore') or {}).get('separable')]
    if corroborated or (judged and f.get('geometry_outlier')):
        f['corroboration'] = mfc.REGION_CORROBORATE
        f['corroborated_by'] = (([HARDCORE] if hard else [])
                                + (['dataset close pairs'] if judged and (f.get('geometry_outlier') or
                                                                          len(hard) < len(corroborated)) else []))
    elif not judged:
        f['corroboration'] = (f"{mfc.REGION_NOT_COMPARABLE} (spacing {fmt(f.get('spacing_rel'), 2)} x the "
                              "dataset's)")
    elif (kf.get('mixed_cells') or 0) >= mfc.REGION_JUDGE_CELLS:
        f['corroboration'], f['judged_not'] = mfc.REGION_NOT_CORROBORATE[kf['kind']], True
    else:
        f['corroboration'] = (f"{mfc.REGION_CANNOT_JUDGE} ({kf.get('mixed_cells') or 0} mixed cells, fewer than "
                              f'{mfc.REGION_JUDGE_CELLS})')


def finalize_dataset(dataset_id, sections):
    """Score the close pairs of a dataset's sections (as mfc.close_pair_facts, for any dataset): s, the reference
    spacing, comparability, close shares against s (and against the section's own median d1: unit-free), the
    dataset median / quantiles, geometry outliers, the absolute flag close_high, judge_keys (comparable) or
    decide_overlay (not comparable), clusters (comparable sections that are no geometry outlier); then every section's
    findings and verdict; the arrays are dropped. Returns the dataset's block."""
    import numpy as np
    scored = [f for f in sections if f.get('_d1') is not None and len(f['_d1'])]
    for f in sections:
        f.update(close_share=None, close_cells=None, close_share_own=None, close_cells_own=None, d1_median_rel=None,
                 spacing_rel=None, comparable=None, geometry_outlier=False, close_high=False, close_high_own=False,
                 cluster=None, dataset_spacing=None, dataset_close_median=None)
    block = OrderedDict([('dataset_id', dataset_id), ('folders', sorted({f['folder'] for f in sections})),
                         ('sections', len(sections)), ('sections_with_coordinates', len(scored))])
    spacing = median_close = None
    if scored:
        spacing = float(np.median([np.median(f['_d1']) for f in scored]))
        reference = float(np.median([f['spacing'] for f in scored]))
        for f in scored:
            close, cells, rel = mfc.close_pairs(f['_d1'], spacing)
            own, own_cells, _ = mfc.close_pairs(f['_d1'], float(np.median(f['_d1'])))
            ratio = f['spacing'] / reference if reference > 0 else float('nan')
            f.update(close_share=num(close), close_cells=cells, close_share_own=num(own), close_cells_own=own_cells,
                     d1_median_rel=num(rel, 3), spacing_rel=num(ratio, 3),
                     comparable=bool(mfc.REGION_COMPARABLE[0] <= ratio <= mfc.REGION_COMPARABLE[1]),
                     dataset_spacing=float(f'{spacing:.4g}'))
        comparable = [f for f in scored if f['comparable']]
        shares = np.array([f['close_share'] for f in comparable if f['close_share'] is not None], dtype=float)
        median_close = float(np.median(shares)) if len(shares) else float('nan')
        for f in scored:
            f['dataset_close_median'] = num(median_close, 5)
            if f['comparable']:
                f['geometry_outlier'] = mfc.geometry_outlier(f['close_share'], median_close, f['close_cells'])
                f['close_high'] = bool(f['close_share'] is not None and f['close_cells'] >= mfc.REGION_CLOSE_MIN_CELLS
                                       and f['close_share'] >= mfc.REGION_CLOSE_SHARE)
                judge_keys(f, spacing, median_close)
                if not f['geometry_outlier']:
                    f['cluster'] = mfc.close_cluster(f['_xy'], (f['_d1'] > 0) & (f['_d1'] < mfc.REGION_CLOSE * spacing),
                                                     spacing, median_close)
            else:
                f['close_high_own'] = bool(f['close_share_own'] is not None
                                           and f['close_cells_own'] >= mfc.REGION_CLOSE_MIN_CELLS
                                           and f['close_share_own'] >= mfc.REGION_CLOSE_SHARE)
                decide_overlay(f, judged=False)
        top = max(comparable, key=lambda f: -1.0 if f['close_share'] is None else f['close_share'], default=None)
        own = np.array([f['close_share_own'] for f in scored if f['close_share_own'] is not None], dtype=float)
        block.update([
            ('spacing', float(f'{spacing:.4g}')), ('reference_spacing', float(f'{reference:.4g}')),
            ('comparable', len(comparable)), ('not_comparable', [f['section'] for f in scored if not f['comparable']]),
            ('close_share_median', num(median_close, 5)),
            ('close_share_p90', num(float(np.percentile(shares, 90)), 5) if len(shares) else None),
            ('close_share_p99', num(float(np.percentile(shares, 99)), 5) if len(shares) else None),
            ('close_share_max', num(float(shares.max()), 5) if len(shares) else None),
            ('max_section', top['section'] if top is not None and top['close_share'] else None),
            ('close_share_own_median', num(float(np.median(own)), 5) if len(own) else None),
            ('dataset_wide', bool(len(shares) and median_close >= mfc.REGION_CLOSE_SHARE)),
            ('geometry_outliers', [f['section'] for f in comparable if f['geometry_outlier']]),
            ('close_high', [f['section'] for f in scored if f['close_high'] or f['close_high_own']]),
            ('clusters', [f['section'] for f in comparable if (f['cluster'] or {}).get('found')])])
    for f in sections:
        if f['status'] == 'ok' and 'overlay_keys' not in f:  # no scored coordinates: nothing is contaminated
            decide_overlay(f, judged=False)
        assign_verdict(f, block)
        for k in [k for k in f if k.startswith('_')]:
            del f[k]
    verdicts = Counter(f['verdict'] for f in sections)
    block.update([('cells', sum(f.get('n') or 0 for f in sections)),
                  ('verdicts', OrderedDict((v, verdicts[v]) for v in VERDICTS if verdicts[v])),
                  ('flagged', [f['section'] for f in sections if f['verdict'] in FLAGGED]),
                  ('secondary', [f['section'] for f in sections if f['verdict'] in SECONDARY]),
                  ('fov_local', [f['section'] for f in sections if f.get('fov_local')]),
                  ('duplicated_rows', sum((f.get('duplicated') or {}).get('rows', 0) for f in sections)),
                  ('assays', dict(Counter(f.get('assay') or '?' for f in sections))),
                  ('usable_keys', dict(Counter(k for f in sections for k in f.get('usable_keys', [])))),
                  ('candidate_columns', dict(Counter(c for f in sections for c in f.get('candidate_columns', []))))])
    return block


# ------------------------------------------------------------------------------------------------- verdicts, texts
def key_text(f, k):
    """'<key> (<kind>): <r> regions: <value> <n> [x .., y ..], ...; largest core-box overlap ..; foreign ..,
    cells >= 25 % foreign .. (<m> mixed cells); mixed cells close ..; best region ..' (the cell ids: the ids held by
    several rows and the copies' distance first)."""
    kf = f['keys'][k]
    regions = kf['regions']
    boxes = ', '.join(f"{r['value']} {r['n']}" + (f" [x {r['bbox'][0]:.0f}-{r['bbox'][1]:.0f}, y {r['bbox'][2]:.0f}-"
                                                  f"{r['bbox'][3]:.0f}]" if r['bbox'] else '')
                      for r in regions[:TOP_REGIONS]) + (f' ... (+{len(regions) - TOP_REGIONS})'
                                                         if len(regions) > TOP_REGIONS else '')
    head = (f"cell ids ({kf['columns'][0]}): {kf['repeated_ids']} ids held by several rows (copies a median "
            f"{fmt(kf.get('twin_apart_median'), 0)} apart), copy groups {kf['cells_in_copies']} cells"
            if kf['kind'] == 'ids' else f"{k}{' (FOV)' if kf['kind'] == 'fov' else ''}")
    text = f"{head}: {len(regions)} region{'s' if len(regions) != 1 else ''}: {boxes}"
    if kf.get('overlay') is not None:
        text += f"; largest core-box overlap {fmt(kf['overlay'], 2)}"
    if kf.get('foreign_mean') is not None:
        text += (f"; foreign {fmt(kf['foreign_mean'])}, cells >= {mfc.REGION_FOREIGN_CELL:.0%} foreign "
                 f"{fmt(kf['foreign_share'])} ({kf.get('mixed_cells', 0)} mixed cells)")
    if kf.get('mixed_close_cells') is not None:
        text += f"; mixed cells close {fmt(kf['mixed_close_share'], 4)} ({kf['mixed_close_cells']} close)"
    if kf.get('best_group'):
        b = kf['best_group']
        text += f"; region {b['value']} close {fmt(b['close_share'], 4)} ({b['close_cells']} close)"
    if kf.get('hardcore'):
        text += f'; {hardcore_text(kf["hardcore"])}'
    return text + (' -> partial overlay' if kf.get('partial') else ' -> overlay' if kf.get('contaminated') else
                   ' -> conflict with the obs names' if kf.get('conflict') else
                   ' -> border contact' if kf.get('contact') else '')


def hardcore_text(result):
    """'hard-core test: <same> same-value close pairs where independence predicts <expected> (depletion ..) among
    <n> close pairs; separate layers: <value> (<same> of <expected>), ...'"""
    layers = ', '.join(f'{v} ({same} of {expected:.0f})' for v, _, same, expected in result['separate'][:4])
    return (f"{HARDCORE}: {result['same']} same-value close pairs where independence predicts "
            f"{result['expected']:.0f} (depletion {fmt(result['depletion'], 2)}) among {result['close_pairs']} close "
            'pairs' + (f"; separate layers: {layers} ({fmt(result['cover'], 2)} of the close pairs)"
                       if layers else ''))


def close_text(f):
    """The close pairs of a section against its dataset."""
    if f.get('close_share') is None:
        return 'no close pairs (no usable coordinates)'
    text = (f"{fmt(f['close_share'], 4)} of the cells within {mfc.REGION_CLOSE} s of another cell ({f['close_cells']}"
            f" cells; dataset median {fmt(f.get('dataset_close_median'), 4)}, s {fmt(f.get('dataset_spacing'), 3)}), "
            f"median d1 {fmt(f['d1_median_rel'], 2)} s, spacing {fmt(f['spacing_rel'], 2)} x the dataset's; own "
            f"spacing {fmt(f['close_share_own'], 4)} ({f['close_cells_own']} cells)")
    c = f.get('cluster') or {}
    if c.get('found'):
        text += (f"; cluster: {c['close_cells']} of the {c['cells']} cells within {mfc.REGION_SCAN_RADIUS} s of "
                 f"({c['centre'][0]:.0f}, {c['centre'][1]:.0f}) are close ({fmt(c['close_share'], 3)})")
    return text


def fov_text(f):
    parts = []
    k = f.get('fov_key')
    if k:
        kf = f['keys'][k]
        parts.append(f"{k}: {kf['fovs']} FOVs, their core boxes stacked {fmt(kf['fov_stacking'], 2)} x over the "
                     f"section's box (median pairwise FOV box overlap {fmt(kf['fov_pair_overlap_median'], 2)}; "
                     f'FOV-local: stacked >= {FOV_STACKED} x with a median overlap >= {FOV_PAIR_OVERLAP})')
    if 'coordinate columns' in f.get('fov_local_by', []):
        matched = [c for c, m in f['frame_matches'].items() if m]
        parts.append(f"obsm['spatial'] is an affine map of {', '.join(matched) or '-'} (local), of none of "
                     + ', '.join(c for c, m in f['frame_matches'].items() if not m))
    return '; '.join(parts) + f'; close pairs {close_text(f)}'


def assign_verdict(f, block):
    """The findings of a section (kind, text) and its verdict (the strongest, VERDICTS order)."""
    findings = []
    if f['status'] in ('unreadable', 'error'):
        findings.append((f['status'], f.get('error', '')))
    elif f.get('_d1') is None and f.get('close_share') is None:
        findings.append(('no_coordinates', f"coordinates: {f['coordinates']}; {f.get('n')} cells"))
    else:
        corroborated = f.get('contaminated') and f.get('corroboration') == mfc.REGION_CORROBORATE
        if f.get('contaminated'):
            kind = ('overlay' if corroborated else 'key_not_corroborated' if f.get('judged_not') else
                    'overlay_unconfirmed')
            others = [k for k in f['overlay_keys'] if k != f['key']]
            backed = [k for k in others if f['keys'][k].get('mixed_corroborate') or f['keys'][k].get('best_group')]
            bare = [k for k in others if k not in backed]
            also = ((f"; also overlaid: {', '.join(backed)}" if backed else '')
                    + (f"; overlaid, its mixed cells without close pairs: {', '.join(bare)}" if bare else ''))
            by = f" ({', '.join(f['corroborated_by'])})" if f.get('corroborated_by') else ''
            findings.append((kind, key_text(f, f['key']) + also
                             + f"; section close pairs {close_text(f)} -> {f['corroboration']}{by}"))
        if f.get('fov_local'):
            findings.append(('fov_local', fov_text(f)))
        geometry = (f.get('geometry_outlier') or (f.get('close_high') and block.get('dataset_wide'))
                    or f.get('close_high_own') or (f.get('cluster') or {}).get('found'))
        if geometry and not corroborated and not f.get('fov_local'):
            why = ('a geometry outlier of its dataset (>= ' + f'{mfc.REGION_CLOSE_FACTOR} x the median)'
                   if f.get('geometry_outlier') else
                   'dataset-wide close pairs (the median of its dataset of ' + f"{block.get('comparable')} comparable "
                   f'sections is itself >= {mfc.REGION_CLOSE_SHARE})'
                   if f.get('close_high') and block.get('dataset_wide') else
                   'close share against its own spacing (spacing not comparable)' if f.get('close_high_own') else
                   'a cluster of close cells in one part')
            border = [k for k, kf in f['keys'].items() if kf['kind'] == 'fov' and kf.get('mixed_corroborate')]
            layers = [k for k, r in (f.get('hardcore') or {}).items() if r['separable'] and k not in f['overlay_keys']]
            findings.append(('close_pairs', f'{why}: {close_text(f)}'
                             + ('' if f.get('contaminated') else '; no key shows an overlay')
                             + ''.join(f'; {k}: {hardcore_text(f["hardcore"][k])} (its regions show no overlay: '
                                       'separate layers in a small part)' for k in layers)
                             + (f"; the cells where FOVs meet hold close pairs ({', '.join(border)}: fov_border_pairs)"
                                if border else '')))
        dup = f.get('duplicated') or {}
        if dup.get('rows') and (dup.get('share') or 0) >= mfc.REGION_DUPLICATED:
            findings.append(('duplicated_rows', f"{dup['rows']} duplicated rows ({dup['share']:.2%} of the {f['n']} "
                                                f"rows: at the position of an earlier row, or a copy of a cell id on "
                                                f"its first copy; {dup['same_id']} repeat the earlier row's cell id)"))
        ids = f['keys'].get('cell ids') or {}
        if (not f.get('contaminated') and ids.get('usable') and len(ids.get('regions', [])) >= 2
                and ids.get('foreign_mean') is not None and f.get('n_distinct')
                and ids['cells_in_copies'] >= mfc.REGION_SECOND_OUTPUT * f['n_distinct']):
            share = ids['cells_in_copies'] / f['n_distinct']
            findings.append(('outputs_side_by_side', key_text(f, 'cell ids') + f'; {share:.1%} of the cells in '
                                                                                'copy groups: verify that both '
                                                                                'outputs belong'))
        if f.get('comparable') is False:
            findings.append(('not_comparable', f"spacing {fmt(f['spacing_rel'], 2)} x the dataset's (median d1 "
                                               f"{fmt(f['d1_median_rel'], 2)} s): another coordinate unit or a far "
                                               f"denser / sparser tissue; own-spacing close share "
                                               f"{fmt(f['close_share_own'], 4)}"))
        if f.get('conflicts'):
            findings.append(('conflict', '; '.join(key_text(f, k) for k in f['conflicts'])
                             + ': the output folder in the obs names shows no overlay'))
        border = [k for k, kf in f['keys'].items() if kf['kind'] == 'fov' and kf.get('mixed_corroborate')]
        if border and not f.get('fov_local'):
            findings.append(('fov_border_pairs', '; '.join(key_text(f, k) for k in border)
                             + ': cells where FOVs meet sit on cells of the other FOV (segmented twice in overlapping '
                               'FOV margins?)'))
    rank = list(VERDICTS)
    f['findings'] = [OrderedDict([('kind', k), ('text', t)]) for k, t in findings]
    f['verdict'] = min((k for k, _ in findings), key=rank.index, default='clean')
    f['flagged'] = f['verdict'] in FLAGGED


# --------------------------------------------------------------------------------------------------------- outputs
def tsv_row(f):
    kf = f['keys'].get(f.get('key')) if f.get('key') else None
    hard = hardcore_columns(f)
    c = f.get('cluster') or {}
    fov = f['keys'].get(f.get('fov_key')) if f.get('fov_key') else {}
    dup = f.get('duplicated') or {}
    row = OrderedDict([
        ('section', f['section']), ('dataset_id', f['dataset_id']), ('folder', f['folder']), ('split', f.get('split')),
        ('held_out', f.get('held_out')), ('verdict', f['verdict']), ('flagged', f['flagged']),
        ('findings', ','.join(x['kind'] for x in f.get('findings', []))), ('assay', f.get('assay')),
        ('tissue', f.get('tissue')), ('cells_in_file', f.get('cells_in_file')), ('cells', f.get('n')),
        ('cells_distinct', f.get('n_distinct')), ('coordinates', f.get('coordinates')),
        ('duplicated_rows', dup.get('rows')), ('duplicated_share', dup.get('share')), ('d1_median', f.get('d1_median')),
        ('spacing', f.get('spacing')), ('spacing_rel', f.get('spacing_rel')), ('comparable', f.get('comparable')),
        ('close_share', f.get('close_share')), ('close_cells', f.get('close_cells')),
        ('close_share_own', f.get('close_share_own')), ('close_cells_own', f.get('close_cells_own')),
        ('dataset_spacing', f.get('dataset_spacing')), ('dataset_close_median', f.get('dataset_close_median')),
        ('geometry_outlier', f.get('geometry_outlier')), ('close_high', f.get('close_high') or f.get('close_high_own')),
        ('cluster_found', c.get('found')), ('cluster_close_cells', c.get('close_cells')),
        ('cluster_cells', c.get('cells')),
        ('cluster_close_share', c.get('close_share')), ('cluster_x', (c.get('centre') or [None, None])[0]),
        ('cluster_y', (c.get('centre') or [None, None])[1]), ('usable_keys', ','.join(f.get('usable_keys', []))),
        ('key', f.get('key')),
        ('key_regions', '; '.join(f"{r['value']}:{r['n']}" for r in kf['regions'][:TOP_REGIONS]) if kf else None),
        ('foreign_mean', f.get('foreign_mean') if f.get('key') else None),
        ('core_overlap', f.get('overlay') if f.get('key') else None),
        ('mixed_cells', kf.get('mixed_cells') if kf else None),
        ('mixed_close_share', kf.get('mixed_close_share') if kf else None), ('partial', f.get('partial')),
        ('corroboration', f.get('corroboration')), ('fov_key', f.get('fov_key')), ('fovs', fov.get('fovs')),
        ('fov_stacking', fov.get('fov_stacking')), ('fov_pair_overlap_median', fov.get('fov_pair_overlap_median')),
        ('frame', f.get('frame')), ('repeated_ids', f.get('repeated_ids')),
        ('candidate_columns', ','.join(f.get('candidate_columns', []))),
        ('evidence', ' | '.join(x['text'] for x in f.get('findings', []))), ('notes', '; '.join(f.get('notes', []))),
        ('root', f['root']), ('path', f['path']), ('seconds', f.get('seconds')),
        ('corroborated_by', ','.join(f.get('corroborated_by') or [])), ('hardcore_tested', f.get('hardcore_tested')),
        ('hardcore_key', hard[0] if hard else None),
        ('hardcore_depletion', f['hardcore'][hard[0]]['depletion'] if hard else None),
        ('hardcore_close_pairs', f['hardcore'][hard[0]]['close_pairs'] if hard else None),
        ('hardcore_cover', f['hardcore'][hard[0]]['cover'] if hard else None),
        ('hardcore_separate', '; '.join(f'{v}:{same}/{expected:.0f}' for v, _, same, expected
                                        in f['hardcore'][hard[0]]['separate']) if hard else None)])
    assert tuple(row) == TSV_COLUMNS
    return row


def hardcore_columns(f):
    """The separable columns of the hard-core test, the deciding key first, then by depletion."""
    results = f.get('hardcore') or {}
    return sorted((k for k, r in results.items() if r['separable']),
                  key=lambda k: (k != f.get('key'), results[k]['depletion'] if results[k]['depletion'] is not None
                                 else 1.0, k))


def tsv_value(v):
    if v is None:
        return ''
    if isinstance(v, bool):
        return 'true' if v else 'false'
    return re.sub(r'[\t\r\n]+', ' ', str(v))


def entry(f):
    """A flagged or secondary section in the summary: what it is, its split and cells, and its deciding evidence."""
    keys = OrderedDict()
    for k in ([f['key']] if f.get('key') else []) + ([f['fov_key']] if f.get('fov_key') else []):
        kf = f['keys'][k]
        keys[k] = OrderedDict((x, kf.get(x)) for x in (
            'kind', 'columns', 'foreign_mean', 'foreign_share', 'overlay', 'mixed_cells', 'mixed_close_share',
            'mixed_close_cells', 'best_group', 'partial', 'fovs', 'fov_stacking', 'fov_pair_overlap_median'))
        keys[k]['regions'] = kf['regions'][:TOP_REGIONS]
        keys[k]['n_regions'] = len(kf['regions'])
        keys[k]['overlap'] = kf.get('overlap', [])[:3]
    return OrderedDict([
        ('section', f['section']), ('dataset_id', f['dataset_id']), ('folder', f['folder']), ('split', f.get('split')),
        ('held_out', f.get('held_out')), ('verdict', f['verdict']), ('assay', f.get('assay')),
        ('cells', f.get('n')), ('cells_in_file', f.get('cells_in_file')), ('cells_distinct', f.get('n_distinct')),
        ('findings', f.get('findings')), ('key', f.get('key')), ('corroboration', f.get('corroboration')),
        ('close_share', f.get('close_share')), ('close_cells', f.get('close_cells')),
        ('close_share_own', f.get('close_share_own')), ('dataset_close_median', f.get('dataset_close_median')),
        ('dataset_spacing', f.get('dataset_spacing')), ('spacing_rel', f.get('spacing_rel')),
        ('cluster', f.get('cluster')), ('frame', f.get('frame')), ('frame_matches', f.get('frame_matches')),
        ('corroborated_by', f.get('corroborated_by')),
        ('hardcore', OrderedDict((k, f['hardcore'][k]) for k in hardcore_columns(f))),
        ('keys', keys), ('duplicated', f.get('duplicated')), ('notes', f.get('notes')), ('path', f['path'])])


def jsonable(value):
    import numpy as np
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def write_atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp-{os.getpid()}')
    tmp.write_text(text)
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def repo_commit():
    """The commit of the code: REPRO_COMMIT next to the export's analysis folder (git archive), else git."""
    marker = REPO / 'REPRO_COMMIT'
    if marker.is_file():
        return marker.read_text().strip() + ' (REPRO_COMMIT)'
    try:
        return subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              timeout=20).stdout.strip() or None
    except Exception:
        return None


def versions():
    out = OrderedDict([('python', platform.python_version())])
    for name in ('numpy', 'scipy', 'pandas', 'h5py', 'anndata'):
        try:
            out[name] = __import__(name).__version__
        except Exception as error:
            out[name] = f'missing ({type(error).__name__})'
    return out


# ------------------------------------------------------------------------------------------------------------ main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--silver_roots', nargs='+', default=list(SILVER_ROOTS),
                   help='Silver roots, first first (the tokenizer read the first): <root>/<dataset folder>/*.h5ad.')
    p.add_argument('--dataset_names', nargs='+', default=[str(x) for x in DEFAULT_NAMES],
                   help='Files of corpus dataset folder names (cohort references such as hst_corpus_90m are skipped).')
    p.add_argument('--split_file', default=str(DEFAULT_SPLIT),
                   help='val_batch_ids / test_batch_ids of the corpus split (sections not listed are training).')
    p.add_argument('--out_prefix', required=True,
                   help='Outputs <out_prefix>_sections.tsv and <out_prefix>_summary.json.')
    p.add_argument('--workers', type=int, default=int(os.environ.get('LSB_DJOB_NUMPROC') or 1),
                   help='Processes reading sections (default LSB_DJOB_NUMPROC, else 1).')
    p.add_argument('--datasets', default='',
                   help='Comma-separated dataset folder names or dataset ids to audit (default: all).')
    p.add_argument('--max_files', type=int, default=0, help='Audit at most this many files (testing; 0: all).')
    args = p.parse_args(argv)
    if args.workers < 1:
        p.error('--workers must be >= 1')
    return args


def run_tasks(tasks, workers, on_result):
    """Audit the files (in task order, the largest first; with workers > 1 in a fork pool, results as they come;
    a dataset is scored once its last file is in, so the parent holds the distance arrays of unfinished datasets:
    about 40 bytes per cell at most)."""
    if workers == 1 or len(tasks) <= 1:
        for task in tasks:
            on_result(audit_section_guarded(task))
        return
    methods = multiprocessing.get_all_start_methods()
    context = multiprocessing.get_context('fork' if 'fork' in methods else None)
    with context.Pool(min(workers, len(tasks)), maxtasksperchild=64) as pool:
        for result in pool.imap_unordered(audit_section_guarded, tasks, chunksize=1):
            on_result(result)


def main(argv=None):
    import numpy as np
    args = parse_args(argv)
    t0 = time.time()
    names, cohorts = read_names(args.dataset_names)
    split = read_split(args.split_file)
    folders, missing, unmatched = silver_index(names, args.silver_roots, split)
    if args.datasets:
        wanted = {x.strip() for x in args.datasets.split(',') if x.strip()}
        folders = [x for x in folders if x['folder'] in wanted or x['dataset_id'] in wanted]
        if not folders:
            raise SystemExit(f'ERROR: --datasets {args.datasets} matches no silver folder')
    tasks = [OrderedDict([('path', path), ('folder', x['folder']), ('dataset_id', x['dataset_id']),
                          ('root', x['root'])]) for x in folders for path in x['files']]
    if args.max_files:
        tasks = tasks[:args.max_files]
    if not tasks:
        raise SystemExit(f'ERROR: no silver h5ad file of the {len(names)} listed datasets under '
                         f"{', '.join(args.silver_roots)} ({len(missing)} names without a folder)")
    empty = [x['folder'] for x in folders if not x['files']]
    # The largest files first: better load balance, and a memory limit shows in the first minutes
    sizes = {t['path']: os.path.getsize(t['path']) for t in tasks}
    tasks.sort(key=lambda t: -sizes[t['path']])
    total_bytes = sum(sizes.values())
    print(f'=== corpus overlay audit ({COHORT}; read-only: obs, obsm, uns scalars; never X)', flush=True)
    print(f'  {len(names)} dataset folders listed ({", ".join(os.path.basename(x) for x in args.dataset_names)}'
          + (f'; cohort references skipped: {", ".join(cohorts)}' if cohorts else '') + f'); {len(folders)} '
          f'audited folders, {len(tasks)} files, {total_bytes / 1e9:.1f} GB; {len(missing)} names without a silver '
          f'folder{": " + short(missing, 10) if missing else ""}; split file {os.path.basename(args.split_file)}: '
          f"{sum(v == 'validation' for v in split.values())} validation + {sum(v == 'test' for v in split.values())}"
          f' test sections; roots {", ".join(args.silver_roots)} (first first); workers {args.workers}', flush=True)
    by_root = Counter(x['root'] for x in folders)
    print('  folders per root: ' + ', '.join(f'{r} {by_root[r]}' for r in args.silver_roots if by_root[r])
          + (f"; also in another root: {sum(bool(x['also_in']) for x in folders)}" if folders else '')
          + (f'; folders without h5ad files: {short(empty, 10)}' if empty else ''), flush=True)
    # Results per folder-dataset id; a dataset is scored once all its files are in
    pending = Counter(t['dataset_id'] or t['folder'] for t in tasks)
    results, blocks, done = defaultdict(list), OrderedDict(), [0]

    def on_result(f):
        d = f['dataset_id'] or f['folder']
        results[d].append(f)
        done[0] += 1
        if done[0] % 50 == 0 or done[0] == len(tasks):
            elapsed = time.time() - t0
            left = elapsed / done[0] * (len(tasks) - done[0])
            print(f'    {done[0]}/{len(tasks)} files ({elapsed:.0f} s; about {left:.0f} s to go)', flush=True)
        if len(results[d]) == pending[d]:
            sections = sorted(results[d], key=lambda x: section_order(x['section']))
            for x in sections:
                x['split'] = split.get(x['section'], 'train')
                x['held_out'] = x['split'] != 'train'
            try:
                blocks[d] = finalize_dataset(d, sections)
            except Exception as error:  # a bug: the dataset's sections become 'error', the run goes on
                import traceback
                traceback.print_exc()
                for x in sections:
                    for k in [k for k in x if k.startswith('_')]:
                        del x[k]
                    x.update(status='error', error=f'dataset step crashed: {type(error).__name__}: {str(error)[:200]}',
                             findings=[OrderedDict([('kind', 'error'), ('text', 'dataset step crashed: '
                                                                                f'{type(error).__name__}: {error}')])],
                             verdict='error', flagged=False)
                blocks[d] = OrderedDict([('dataset_id', d), ('folders', sorted({x['folder'] for x in sections})),
                                         ('sections', len(sections)), ('error', f'{type(error).__name__}: {error}'),
                                         ('cells', 0), ('verdicts', OrderedDict([('error', len(sections))])),
                                         ('flagged', []), ('secondary', []), ('fov_local', []), ('duplicated_rows', 0),
                                         ('assays', {}), ('usable_keys', {}), ('candidate_columns', {})])
    run_tasks(tasks, args.workers, on_result)
    facts = [f for d in blocks for f in results[d]]
    facts.sort(key=lambda x: section_order(x['section']))
    # Section ids: repeats, and split sections that no file holds
    counts = Counter(f['section'] for f in facts)
    repeated = sorted(s for s, c in counts.items() if c > 1)
    audited_ids = {f['dataset_id'] for f in facts}
    not_found = [s for s in split if s not in counts and (args.datasets == '' or s.split('_')[0] in audited_ids)]
    write_outputs(args, facts, blocks, split, names, cohorts, folders, missing, unmatched, repeated, not_found,
                  time.time() - t0, empty)
    return 0


def section_order(section):
    m = SECTION_ID.match(section or '')
    return (0, int(m.group(1)), int(m.group(2)), '') if m else (1, 0, 0, str(section))


def write_outputs(args, facts, blocks, split, names, cohorts, folders, missing, unmatched, repeated, not_found,
                  seconds, empty=()):
    tsv = Path(f'{args.out_prefix}_sections.tsv')
    tsv.parent.mkdir(parents=True, exist_ok=True)
    lines = ['\t'.join(TSV_COLUMNS)] + ['\t'.join(tsv_value(v) for v in tsv_row(f).values()) for f in facts]
    write_atomic(tsv, '\n'.join(lines) + '\n')
    # Totals by verdict and split
    totals = OrderedDict()
    for verdict in VERDICTS:
        group = [f for f in facts if f['verdict'] == verdict]
        if group:
            totals[verdict] = OrderedDict([
                ('sections', len(group)), ('cells', sum(f.get('n') or 0 for f in group)),
                ('train_sections', sum(f['split'] == 'train' for f in group)),
                ('train_cells', sum(f.get('n') or 0 for f in group if f['split'] == 'train')),
                ('held_out_sections', sum(f['split'] != 'train' for f in group)),
                ('held_out_cells', sum(f.get('n') or 0 for f in group if f['split'] != 'train'))])
    flagged = [f for f in facts if f['flagged']]
    train_cells = sum(f.get('n') or 0 for f in facts if f['split'] == 'train')
    flagged_train_cells = sum(f.get('n') or 0 for f in flagged if f['split'] == 'train')
    summary = OrderedDict([
        ('format', REPORT_FORMAT), ('created', time.strftime('%Y-%m-%dT%H:%M:%S')), ('host', platform.node()),
        ('seconds', round(seconds, 1)), ('workers', args.workers),
        ('provenance', OrderedDict([('script', str(Path(__file__).resolve())), ('script_sha256', sha256(__file__)),
                                    ('helpers', str(HELPERS)), ('helpers_sha256', sha256(HELPERS)),
                                    ('commit', repo_commit()), ('versions', versions())])),
        ('inputs', OrderedDict([
            ('silver_roots', args.silver_roots),
            ('dataset_names', [OrderedDict([('path', p), ('sha256', sha256(p))]) for p in args.dataset_names]),
            ('split_file', OrderedDict([('path', args.split_file), ('sha256', sha256(args.split_file)),
                                        ('validation', sum(v == 'validation' for v in split.values())),
                                        ('test', sum(v == 'test' for v in split.values()))])),
            ('datasets_filter', args.datasets or None), ('max_files', args.max_files or None),
            ('folders_listed', len(names)), ('cohort_references_skipped', cohorts),
            ('folders_audited', [OrderedDict([(k, x[k]) for k in ('folder', 'dataset_id', 'root', 'also_in', 'origin')]
                                             + [('files', len(x['files'])), ('gb', round(x['bytes'] / 1e9, 3))])
                                 for x in folders]),
            ('names_without_folder', missing), ('folders_without_files', list(empty)),
            ('split_datasets_without_folder', unmatched)])),
        ('rules', OrderedDict([
            ('graph', f"TERRA's: {mfc.REGION_K} nearest neighbours on obsm['spatial'] (every column; x/y_centroid if "
                      'missing), self excluded, filter_pass == 1, per section; scored on the distinct rows'),
            ('close_pairs', f'close cell: nearest-neighbour distance d1 < {mfc.REGION_CLOSE} x s (s: the median over '
                            "the dataset's sections of the section median d1); comparable: a section spacing (median "
                            f'distance to the {mfc.REGION_SPACING_K}th nearest cell) of {mfc.REGION_COMPARABLE[0]}-'
                            f"{mfc.REGION_COMPARABLE[1]} x the dataset's (else the own median d1 is the unit); flag: "
                            f'close share >= {mfc.REGION_CLOSE_SHARE} with >= {mfc.REGION_CLOSE_MIN_CELLS} close cells '
                            f'(geometry outlier: also >= {mfc.REGION_CLOSE_FACTOR} x the dataset median), or a cluster'
                            f' (>= {mfc.REGION_SCAN_CELLS} close cells and >= max({mfc.REGION_SCAN_SHARE}, '
                            f'{mfc.REGION_CLOSE_FACTOR} x median) within {mfc.REGION_SCAN_RADIUS} s of a close cell)'),
            ('keys', 'obs_names (Xenium output folder), the skin check column keys ' + ', '.join(mfc.ACQUISITION_KEYS)
                     + ', obs columns with a key token (' + ', '.join(sorted(KEY_TOKENS)) + '; FOV: '
                     + ', '.join(sorted(FOV_TOKENS)) + ', field+view), the repeated cell ids; a region: >= '
                     f'{mfc.REGION_MIN_CELLS} cells and >= {mfc.REGION_MIN_FRACTION:.1%} (FOV: cells only); usable: '
                     f'values for >= {mfc.REGION_COVERAGE:.0%}, <= {mfc.REGION_MAX_STRAYS:.0%} strays; overlay: '
                     f'foreign-neighbour fraction >= {mfc.REGION_CONTAMINATED} and core-box ({mfc.REGION_CORE[0]:.0%}-'
                     f'{mfc.REGION_CORE[1]:.0%}) overlap >= {mfc.REGION_OVERLAY}; corroborated by the section, the '
                     f'mixed cells (>= {mfc.REGION_FOREIGN_CELL:.0%} foreign) or a region as a geometry outlier, or '
                     f'by the {HARDCORE}; not corroborated: none of these among >= {mfc.REGION_JUDGE_CELLS} mixed '
                     'cells'),
            ('hardcore', f'sections with >= {HARDCORE_MIN_SHARE:.1%} of the cells close at the own spacing (d1 < '
                         f'{mfc.REGION_CLOSE} x the section median d1); per '
                         f'column (categorical columns of any name with 2-{MAX_SAMPLE_VALUES} values, at most '
                         f'{MAX_SAMPLE_COLUMNS} per file, and the acquisition keys; FOV / tile columns left out) the '
                         'same-value close pairs against independence (held x the value share among the partners); '
                         f'a separate layer: >= {HARDCORE_MIN_EXPECTED} expected and <= {HARDCORE_DEPLETION} x that '
                         f'observed; separable: separate values hold >= {HARDCORE_MIN_COVER:.0%} of >= '
                         f'{HARDCORE_MIN_CLOSE} close pairs; a separable column is scored as a key and corroborates '
                         'its overlay or border contact (partial overlay) without a dataset baseline'),
            ('fov_local', f'a FOV key with >= 2 FOVs whose core-box areas sum to >= {FOV_STACKED} x the section '
                          f'box with a median pairwise FOV box overlap >= {FOV_PAIR_OVERLAP}, or obsm spatial an '
                          f'affine map (RMS <= {FRAME_TOLERANCE} x range) of the local columns ' + ', '.join(
                              '/'.join(p) for p in LOCAL_PAIRS) + ' and of no global pair ' + ', '.join(
                              '/'.join(p) for p in GLOBAL_PAIRS) + " or obsm['spatial_fov']"),
            ('verdicts', VERDICTS), ('flagged', FLAGGED),
            ('caveat', 'thresholds of the P0-13 regions check, validated on the five skin datasets only (Xenium, um, '
                       's about 7.4): plot a flagged section before excluding it')])),
        ('totals', OrderedDict([
            ('sections', len(facts)), ('cells', sum(f.get('n') or 0 for f in facts)),
            ('train_sections', sum(f['split'] == 'train' for f in facts)), ('train_cells', train_cells),
            ('flagged_sections', len(flagged)), ('flagged_cells', sum(f.get('n') or 0 for f in flagged)),
            ('flagged_train_sections', sum(f['split'] == 'train' for f in flagged)),
            ('flagged_train_cells', flagged_train_cells),
            ('flagged_train_cell_share', num(flagged_train_cells / train_cells, 6) if train_cells else None),
            ('by_verdict', totals)])),
        ('datasets', OrderedDict((d, blocks[d]) for d in sorted(blocks, key=lambda d: (not str(d).isdigit(),
                                                                                    int(d) if str(d).isdigit() else 0,
                                                                                    str(d))))),
        ('flagged', [entry(f) for f in flagged]),
        ('secondary', [entry(f) for f in facts if f['verdict'] in SECONDARY]),
        ('unauditable', [OrderedDict([('section', f['section']), ('verdict', f['verdict']),
                                      ('reason', (f['findings'][0]['text'] if f['findings'] else '')),
                                      ('path', f['path'])]) for f in facts if f['verdict'] in UNAUDITABLE]),
        ('repeated_section_ids', repeated), ('split_sections_not_found', not_found)])
    json_path = Path(f'{args.out_prefix}_summary.json')
    write_atomic(json_path, json.dumps(summary, indent=1, default=jsonable) + '\n')
    print_report(summary, facts)
    print(f'\nSections: {tsv} (sha256 {sha256(tsv)})\nSummary: {json_path} (sha256 {sha256(json_path)})', flush=True)


def print_report(summary, facts):
    print('\n=== datasets (s: spacing, the median nearest-neighbour distance in coordinate units; close share: cells '
          f'with another cell within {mfc.REGION_CLOSE} s)', flush=True)
    for d, b in summary['datasets'].items():
        verdicts = ', '.join(f'{k} {v}' for k, v in b['verdicts'].items())
        line = (f"  {d} ({short(b['folders'], 3)}; {short([f'{k} {v}' for k, v in b['assays'].items()], 3)}): "
                f"{b['sections']} sections, {b['cells']} cells; ")
        if b.get('spacing') is not None:
            line += (f"s {b['spacing']} ({b['comparable']} of {b['sections_with_coordinates']} comparable); close "
                     f"share median {fmt(b['close_share_median'], 4)}, p90 {fmt(b['close_share_p90'], 4)}, max "
                     f"{fmt(b['close_share_max'], 4)} ({b['max_section'] or '-'}); own-spacing median "
                     f"{fmt(b['close_share_own_median'], 4)}"
                     + ('; DATASET-WIDE close pairs' if b['dataset_wide'] else '')
                     + f"; outliers {short(b['geometry_outliers'], 6) or '-'}"
                     + f"; clusters {short(b['clusters'], 6) or '-'}"
                     + f"; not comparable {short(b['not_comparable'], 4) or '-'}; ")
        else:
            line += 'no section with usable coordinates; '
        line += f'verdicts {verdicts}'
        if b['usable_keys']:
            line += f"; keys {short([f'{k} {v}' for k, v in sorted(b['usable_keys'].items(), key=lambda x: -x[1])], 6)}"
        print(line, flush=True)
    flagged = [f for f in facts if f['flagged']]
    print(f'\n=== flagged sections ({len(flagged)}: {", ".join(FLAGGED)})', flush=True)
    for f in flagged:
        print(f"  {f['verdict'].upper()} {f['section']} ({f['split']}; {f.get('assay') or '?'}; {f['n']} cells; "
              f"{f['folder']})", flush=True)
        for x in f['findings']:
            print(f"      {x['kind']}: {x['text']}", flush=True)
        if f.get('notes'):
            print(f"      notes: {'; '.join(f['notes'])}", flush=True)
    secondary = [f for f in facts if f['verdict'] in SECONDARY]
    print(f'\n=== secondary findings ({len(secondary)} sections; worth a look, not overlays by themselves)', flush=True)
    by_kind = defaultdict(list)
    for f in facts:
        for x in f.get('findings', []):
            if x['kind'] in SECONDARY:
                by_kind[x['kind']].append(f)
    for kind in SECONDARY:
        if by_kind[kind]:
            listed = [f"{f['section']} ({f['split']})" for f in by_kind[kind]]
            print(f'  {kind} ({len(listed)}): ' + short(listed, 12), flush=True)
    unauditable = [f for f in facts if f['verdict'] in UNAUDITABLE]
    if unauditable:
        print(f'\n=== unauditable ({len(unauditable)})', flush=True)
        for f in unauditable:
            print(f"  {f['verdict']} {f['section']}: {f['findings'][0]['text'] if f['findings'] else ''} ({f['path']})",
                  flush=True)
    t = summary['totals']
    print('\n=== SUMMARY', flush=True)
    print(f"  {t['sections']} sections, {t['cells']} cells ({t['train_sections']} training sections, "
          f"{t['train_cells']} cells); flagged {t['flagged_sections']} sections, {t['flagged_cells']} cells; of them "
          f"training {t['flagged_train_sections']} sections, {t['flagged_train_cells']} cells "
          f"({fmt(t['flagged_train_cell_share'], 6)} of the training cells)", flush=True)
    for verdict, v in t['by_verdict'].items():
        print(f"  {verdict:<21} {v['sections']:>5} sections {v['cells']:>11} cells (train {v['train_sections']} / "
              f"{v['train_cells']}; held out {v['held_out_sections']} / {v['held_out_cells']})", flush=True)
    inputs = summary['inputs']
    if inputs['names_without_folder'] or inputs['split_datasets_without_folder'] or inputs['folders_without_files']:
        print(f"  names without a silver folder: {inputs['names_without_folder'] or '-'}; folders without h5ad "
              f"files: {inputs['folders_without_files'] or '-'}; split datasets without a folder: "
              f"{inputs['split_datasets_without_folder'] or '-'}", flush=True)
    if summary['split_sections_not_found']:
        print(f"  split sections that no audited file holds: {short(summary['split_sections_not_found'], 12)}",
              flush=True)
    if summary['repeated_section_ids']:
        print(f"  section ids held by several files: {short(summary['repeated_section_ids'], 12)}", flush=True)


if __name__ == '__main__':
    sys.exit(main())
