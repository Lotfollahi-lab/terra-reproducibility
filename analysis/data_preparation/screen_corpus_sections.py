#!/usr/bin/env python
"""
Corpus quality screen of hst_corpus_110m: a read-only, per-section screen of
the silver data the corpus was tokenized from, and the decision file that
subsample_train_split.py --exclude_sections reads (which training sections
the screened subsets keep).

Why it reads silver: the tokenized corpus holds ranks and normalized values of
an index cell and its neighbours, so depth (transcripts and genes per cell),
detection and provider QC must come from the silver .h5ad files. Defects such
as overlaid acquisitions, copied cells, duplicated rows, obs columns that no
longer belong to their rows and broken coordinates poison the neighbour graph
or the targets, so they are screened too. Nothing is deleted, re-tokenized or
written next to the data: the screen writes only into its own folder.

Two stages (subcommands):

  measure   one LSF array element per dataset folder (158). Per silver file:
            depth and detection from X (transcripts, vocabulary genes,
            singletons, top genes, gene totals), X value checks (negative,
            non-finite, non-integer, stored zeros, non-canonical CSR),
            coordinates (non-finite, (0, 0), duplicated, degenerate, spacing),
            dead tiles and dead FOVs, provider QC where present (controls,
            cell area, provider transcripts), obs alignment checks, a 64-bit
            hash of every cell's (gene, count) vector (duplicates within and
            across sections) and a downsample of at most 50,000 cells for maps.
            One shard = <out_dir>/shards/<id>_sections.tsv (one row per file),
            <id>.npz (per-file arrays) and <id>.json (the record, written
            last; a shard without it is incomplete).
  decide    one job. Pools the files of each section (47_batch0 is two files:
            the two halves of one training section, with disjoint cell ids),
            compares every section with its peers (its dataset unit, its
            gene panel, its panel-size bin), joins the overlay audit
            (audit_corpus_overlays.py, one row per file) and the cell hashes,
            and writes, with P = --out_prefix (default
            <screen_dir>/decide/corpus_screen):
              P_sections.tsv        one row per section: every metric, the peer
                                    statistics, flags, reasons and decisions
              P_files.tsv           one row per file
              P_datasets.tsv        one row per dataset unit
              P_section_pairs.tsv   sections sharing cells (exact hashes)
              P_near_copies.tsv     re-processed copies (pseudobulk r >= 0.995)
              P_gene_coverage.tsv   training cells per vocabulary gene, before
                                    and after the screen
              P_decisions_proposed.tsv  the proposal (with review rows)
              P_decisions.tsv       the final file (only after the review)
              P_summary.json, P_report.txt, P_plots/ (strip plots, maps)

The rules (decide; thresholds are options, all recorded in the summary):
- Exclude: an audit verdict 'overlay' (a key overlay that close pairs
  corroborate); non-finite or (0, 0) coordinates in >= 1 % of a file's cells;
  degenerate coordinates; exact duplicate rows (same cell, same position) in
  >= 5 % of the hashed cells; a copy (>= 50 % of its hashed cells found in
  another section, beyond chance; a held-out section is never the one
  excluded); and a clear depth outlier within its dataset unit (>= 5
  sections): median transcripts or genes per cell at least 3 robust SD below
  the leave-one-out median and at most half of it, when none of four gates
  applies (another expression profile, a condition held by a minority of the
  unit, smaller or differently segmented cells, more than 25 % of the unit
  low); and an absolute floor share: at least --floor_share_exclude (0.5)
  of the cells have only 10-19 genes (floor_share_absolute; a held-out
  section gets a note).
- Review (never excluded by a rule): every gated depth outlier; depth lows
  against the panel or bin peers (units of fewer than 5 sections, and whole
  datasets); a high floor share; dead tiles or FOVs; a high negative-control
  share; top-gene domination and cell loss (larger spacing) within the
  dataset unit; within-section copies; some duplicate rows; non-integer or
  negative X; obs columns misaligned with X (obs_misaligned), or provider
  counts that disagree with provably aligned rows (provider_count_mismatch),
  when fewer than --align_dataset_share of the dataset's evaluable sections
  show it; partial or missing coordinates; the audit verdicts fov_local,
  overlay_unconfirmed, close_pairs, duplicated_rows, no_coordinates,
  unreadable and error; possible re-processed copies of another dataset;
  partial sharing of cells; unreadable files.
- Information only (notes, listed in report section 9 with the near copies,
  the chance-classed pairs and the notes by kind): gene dropouts; top-gene
  domination and cell loss against panel or bin peers (other datasets);
  alignment effects shared by the dataset (or of a section without siblings).
- Only training sections get keep, exclude or review; held-out sections are
  measured, compared and reported, and always get held_out.

The human step: P_decisions_proposed.tsv is a proposal. P_decisions.tsv, the
only file the sampler reads, is written only by a decide pass with
--overrides (a reviewed TSV with a section or dataset:<id> row, and a reason,
for every review row; report section 7 prints the lines to paste and marks
the rows that a dataset row never resolves (a copy or leak tag in the
first-pass reasons, or a first-pass decision other than review),
'section line required'), with every triggered composition-guard group
signed off (--guard_sign_off), with the overlay audit used and without
--allow_partial or unresolved failed files. Otherwise decide prints
"DECISIONS NOT WRITTEN:" and the reasons as its last lines (exit code 0).

What is not checked (report section 2 repeats it): re-processed or
re-segmented copies other than the near-copy candidates; serial-section
leakage (same-dataset near copies are found and listed in report section 9
and P_near_copies.tsv, but not tagged); transcript-level metrics (Q20 share,
share of transcripts assigned to cells, decoded transcripts per area: silver
holds no transcripts); MERSCOPE blank rates (blanks were dropped at
extraction); z-stacks; cell-type composition, IF intensities, doublet scores,
illumination gradients, edge effects; the audit's FOV-local thresholds
(synthetic only, so fov_local is review); and the thresholds are
uncalibrated on the real distributions. Section 2 also counts the training
sections that the rules could not judge: their obs-alignment evidence by
class, no relative depth rule (no peers), top_gene / cell_loss without the
dataset basis, and obs alignment in datasets too small for an alignment
review tag (fewer than 3 evaluable sections at --align_dataset_share 0.5).

Usage (farm22; run from analysis/data_preparation of a `git archive` export
of the branch, with REPRO_COMMIT at its top):
  measure, one element per dataset folder:
    mkdir -p ../../logs/data_preparation/screen_corpus_sections && OUT=<folder> bsub < screen_corpus_sections_measure.lsf
  a smoke run (one job, its own OUT; folder names or dataset ids):
    OUT=<smoke folder> DATASETS=1011,57,14 bsub -J screen_measure_smoke < screen_corpus_sections_measure.lsf
  rerun element k (shard k-1) after a failure:
    OUT=<folder> OVERWRITE=1 bsub -J "screen_measure[k]" < screen_corpus_sections_measure.lsf
  decide (first pass, then again with OVERRIDES and GUARD_SIGN_OFF; the guard
  counts manual excludes, so if that pass's report section 4 (or summary.json
  guard.triggered) lists groups that no earlier report listed, rerun with
  their tokens, and check the shares: a token signed earlier also accepts a
  larger loss; further decide options go in DECIDE_ARGS, which refuses
  --out_prefix and --screen_dir: set OUT_PREFIX / OUT instead):
    OUT=<folder> OVERLAY_TSV=<audit TSV> bsub < screen_corpus_sections_decide.lsf
  local (any env with numpy, scipy, h5py; matplotlib for the plots):
    python -B screen_corpus_sections.py measure --out_dir out --token_dict token_dictionary_homo_sapiens.pkl \\
        --silver_roots <silver root> --datasets 1011
    python -B screen_corpus_sections.py decide --screen_dir out --overlay_tsv <audit TSV> --allow_partial

Exit codes: 0 success (also when sections are flagged and when P_decisions.tsv
is not written); 1 a failure or refusal (inconsistent inputs, unreadable
files, existing outputs without --overwrite); 2 a usage error.
"""
import os

os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')  # before anything imports h5py

import argparse  # noqa: E402
import collections  # noqa: E402
import csv  # noqa: E402
import datetime  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import html  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import pickle  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import resource  # noqa: E402
import runpy  # noqa: E402
import socket  # noqa: E402
import struct  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from collections import OrderedDict  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'checks'))
from count_genes_per_cell import (  # noqa: E402
    _n_obs, _read_column as _shared_read_column, _read_str_array, _sparse_format)
import h5py  # noqa: E402

# Block sizes, read at call time (tests set them on this module)
NNZ_BLOCK = 4_000_000           # stored entries per CSR / CSC block
DENSE_BLOCK_VALUES = 4_000_000  # values per dense block: max(1, DENSE_BLOCK_VALUES // n_vars) rows
ID_CHUNK = 262_144              # cell ids per np.char.partition call (bounds the transient strings)

SHARD_FORMAT = 'terra_corpus_screen_shard_v2'
SUMMARY_FORMAT = 'terra_corpus_screen_summary_v2'
COHORT = 'hst_corpus_110m'
DEFAULT_NAMES = (HERE / COHORT / f'{COHORT}_dataset_names.txt',
                 HERE / COHORT / f'{COHORT}_dataset_names_additional.txt')
DEFAULT_SILVER_ROOTS = ('/lustre/scratch126/cellgen/lotfollahi/DATASETS/silver',
                        '/nfs/team361/sb75/DATASETS/silver',
                        '/lustre/scratch126/cellgen/team361/DATASETS/silver')
DEFAULT_HELDOUT = HERE / 'heldout_batch_ids.py'

# Cell hash, section and sample keys (change HASH_VERSION with any change)
MIX1 = 0xBF58476D1CE4E5B9
MIX2 = 0x94D049BB133111EB
MASK64 = 2 ** 64 - 1
PERSON_GENE = b'terra-screen-g'      # blake2b personalisation, <= 16 bytes
PERSON_SECTION = b'terra-screen-s'
STREAM_COUNT = 0x9E3779B97F4A7C15
STREAM_CELL = 0xC2B2AE3D27D4EB4F
STREAM_SAMPLE = 0x165667B19E3779F9
HASH_VERSION = 'blake2b64-splitmix64-cellhash-v1'
METRICS_VERSION = 'screen-metrics-v3'   # v3: FIX_SPEC L1-L4 and L12 can change measured values
_U = np.uint64
_MIX1, _MIX2 = _U(MIX1), _U(MIX2)
_S27, _S30, _S31 = _U(27), _U(30), _U(31)
_CHUNK = 1 << 22

# Copied from audit_corpus_overlays.py (review/corpus-overlay-audit bdfd393b): names, folder ids, column kinds, verdicts
FOLDER_ID = re.compile(r'^[a-z]+?(\d+)(?:[-_]|$)')             # xhb1002-AT3-1b_1p -> 1002, chl59-8b_1p -> 59
COHORT_REFERENCE = re.compile(r'^hst_corpus_')                 # a names file may name a cohort (hst_corpus_90m)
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
VERDICTS = OrderedDict([       # strongest first; the first four are flagged
    ('overlay', 'a key overlay that the close pairs corroborate'),
    ('fov_local', 'FOV-local coordinates: every FOV in one frame'),
    ('overlay_unconfirmed', 'a key overlay that the close pairs cannot judge'),
    ('close_pairs', 'close pairs alone (no key shows an overlay): a high close share or a cluster'),
    ('duplicated_rows', 'duplicated rows >= the audit threshold of the rows (TERRA graph holds them twice)'),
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
# Section verdict across the files of a section: flagged, then secondary, then unauditable, then clean
VERDICT_STRENGTH = FLAGGED + SECONDARY + UNAUDITABLE + ('clean',)
AUDIT_REVIEW = ('fov_local', 'overlay_unconfirmed', 'close_pairs', 'duplicated_rows', 'no_coordinates', 'unreadable',
                'error')
AUDIT_NOTE = ('outputs_side_by_side', 'not_comparable', 'key_not_corroborated', 'conflict', 'fov_border_pairs')
AUDIT_COLUMNS = ('section', 'folder', 'root', 'path', 'split', 'verdict', 'cells')

# Provider QC columns (first present wins where a list names alternatives)
PROVIDER_TX_COLUMNS = ('transcript_counts', 'transcript_count', 'nCount_RNA')
NEG_CONTROL_COLUMNS = ('control_probe_counts', 'control_codeword_counts', 'nCount_negprobes', 'nCount_falsecode')
OTHER_CONTROL_COLUMNS = ('unassigned_codeword_counts', 'deprecated_codeword_counts', 'genomic_control_counts')
AREA_COLUMNS = ('cell_area', 'Area.um2', 'Area', 'area', 'volume')   # exact names; 'area': dataset 80 (FIX_SPEC L12)

DECISION_COLUMNS = ('section', 'dataset_id', 'split', 'cells', 'decision', 'reason', 'source')
DECISIONS = ('keep', 'exclude', 'review', 'held_out')
GUARD_KINDS = ('assay', 'tissue', 'condition', 'dataset', 'gene')
DEPTH_FAMILY = ('tx_median', 'genes_median', 'floor_share')

# The shard TSV (one row per file); first column 'section'
SHARD_COLUMNS = (
    'section', 'section_source', 'section_note', 'dataset_id', 'folder', 'folder_dataset_id', 'file', 'file_index',
    'root', 'split', 'status', 'error',
    'uns_dataset_id', 'uns_batch', 'assay', 'tissue', 'species', 'condition',
    'n_obs', 'cells', 'filter_pass_column',
    'x_format', 'x_dtype', 'x_entries', 'x_noncanonical', 'x_stored_zeros', 'x_negative', 'x_nonfinite',
    'x_noninteger', 'x_noninteger_share',
    'panel_genes', 'vocab_panel_genes', 'duplicate_ensembl_columns', 'missing_ensembl_columns',
    'vocab_gene_set_sha256', 'panel_detected_share',
    'vocab_tx_share', 'tx_p10', 'tx_median', 'tx_mean', 'tx_p90', 'genes_p10', 'genes_median', 'genes_mean',
    'genes_p90', 'lt10_share', 'floor_share', 'singleton_share', 'top1_share', 'top10_share', 'top_genes',
    'tx_per_100_panel_genes',
    'coordinates', 'spatial_dims', 'nonfinite_cells', 'zero_xy_cells', 'duplicated_xy_cells', 'distinct_positions',
    'degenerate', 'x_min', 'x_max', 'y_min', 'y_max', 'spacing', 'tile_size', 'tiles', 'tiles_evaluated',
    'dead_tiles', 'dead_tile_cell_share', 'dead_cell_ratio', 'interior_holes',
    'fov_column', 'fovs', 'fovs_evaluated', 'low_fovs', 'low_fov_cell_share', 'fov_missing_ids', 'fov_qc_column',
    'fov_qc_values', 'cosmx_id_gap_share',
    'provider_tx_column', 'provider_tx_coverage', 'provider_tx_ratio', 'provider_exceed_share', 'provider_spearman',
    'n_genes_below_share', 'original_id_match_share',
    'neg_control_columns', 'other_control_columns', 'control_denominator', 'ctl_cells', 'ctl_tx_sum', 'ctl_neg_sum',
    'ctl_other_sum', 'neg_control_share', 'other_control_share',
    'area_column', 'area_coverage', 'area_median', 'area_tiny_share', 'area_huge_share', 'area_nonpositive_share',
    'area_cells', 'area_tx_sum', 'area_sum', 'tx_per_area', 'density_median', 'nucleus_cell_area_ratio',
    'segmentation_methods',
    'hash_eligible', 'hash_unique', 'hash_repeats', 'hash_repeats_same_xy', 'chance_rate', 'downsample_cells',
    'seconds', 'max_rss_mb', 'notes')
INT_COLUMNS = frozenset((
    'file_index', 'n_obs', 'cells', 'x_entries', 'x_stored_zeros', 'x_negative', 'x_nonfinite', 'x_noninteger',
    'panel_genes', 'vocab_panel_genes', 'duplicate_ensembl_columns', 'missing_ensembl_columns', 'spatial_dims',
    'nonfinite_cells', 'zero_xy_cells', 'duplicated_xy_cells', 'distinct_positions', 'tiles', 'tiles_evaluated',
    'dead_tiles', 'interior_holes', 'fovs', 'fovs_evaluated', 'low_fovs', 'fov_missing_ids', 'ctl_cells',
    'area_cells', 'hash_eligible', 'hash_unique', 'hash_repeats', 'hash_repeats_same_xy', 'downsample_cells'))
BOOL_COLUMNS = frozenset(('filter_pass_column', 'x_noncanonical', 'degenerate'))
TEXT_COLUMNS = frozenset((
    'section', 'section_source', 'section_note', 'dataset_id', 'folder', 'folder_dataset_id', 'file', 'root', 'split',
    'status', 'error', 'uns_dataset_id', 'uns_batch', 'assay', 'tissue', 'species', 'condition', 'x_format', 'x_dtype',
    'vocab_gene_set_sha256', 'top_genes', 'coordinates', 'fov_column', 'fov_qc_column', 'fov_qc_values',
    'provider_tx_column', 'neg_control_columns', 'other_control_columns', 'control_denominator', 'area_column',
    'segmentation_methods', 'notes'))
TIMING_COLUMNS = ('seconds', 'max_rss_mb')
NPZ_BLOCK_ARRAYS = (       # (offsets name, [arrays], TSV length column)
    ('gene_offsets', ('gene_codes', 'symbol_codes', 'gene_totals', 'gene_in_vocab'), 'panel_genes'),
    ('hash_offsets', ('hashes', 'hash_mult'), 'hash_unique'),
    ('txh_offsets', ('txh_values', 'txh_counts'), None),
    ('gh_offsets', ('gh_values', 'gh_counts'), None),
    ('ds_offsets', ('ds_x', 'ds_y', 'ds_tx', 'ds_genes'), 'downsample_cells'),
    ('tile_offsets', ('tile_ix', 'tile_iy', 'tile_cells', 'tile_median_tx'), 'tiles'),
    ('fov_offsets', ('fov_cells', 'fov_median_tx', 'fov_xmin', 'fov_xmax', 'fov_ymin', 'fov_ymax'), 'fovs'))
NPZ_DTYPES = {'gene_codes': np.int32, 'symbol_codes': np.int32, 'gene_totals': np.float64, 'gene_in_vocab': bool,
              'hashes': np.uint64, 'hash_mult': np.uint32, 'txh_values': np.float64, 'txh_counts': np.int64,
              'gh_values': np.int64, 'gh_counts': np.int64, 'ds_x': np.float32, 'ds_y': np.float32,
              'ds_tx': np.float64, 'ds_genes': np.int32, 'tile_ix': np.int64, 'tile_iy': np.int64,
              'tile_cells': np.int64, 'tile_median_tx': np.float64, 'fov_cells': np.int64,
              'fov_median_tx': np.float64, 'fov_xmin': np.float64, 'fov_xmax': np.float64, 'fov_ymin': np.float64,
              'fov_ymax': np.float64}


class Failure(Exception):
    """A reason to stop (exit 1): inconsistent inputs, unreadable data, existing outputs."""


class UsageError(Exception):
    """A usage error (exit 2)."""


def log(message):
    print(message, file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------------------------------- keys
def mix64_int(z):
    """SplitMix64 finalizer of a Python int (modulo 2**64)."""
    z = int(z) & MASK64
    z = ((z ^ (z >> 30)) * MIX1) & MASK64
    z = ((z ^ (z >> 27)) * MIX2) & MASK64
    return z ^ (z >> 31)


def mix64(z, xor=0):
    """mix64_int(entry ^ xor) of each entry of a uint64 array (a new uint64 array)."""
    z = np.asarray(z, dtype=np.uint64).reshape(-1)
    out = np.empty_like(z)
    x_or = _U(int(xor) & MASK64)
    for a in range(0, len(z), _CHUNK):
        x = z[a:a + _CHUNK] ^ x_or
        x ^= x >> _S30
        x *= _MIX1
        x ^= x >> _S27
        x *= _MIX2
        x ^= x >> _S31
        out[a:a + _CHUNK] = x
    assert out.dtype == np.uint64
    return out


def _blake64(text, person):
    return int.from_bytes(hashlib.blake2b(text.encode('utf-8'), digest_size=8, person=person).digest(), 'little')


_GENE_KEYS = {}


def gene_key(text):
    """The 64-bit key of an Ensembl id (blake2b-64, personalised, little-endian)."""
    key = _GENE_KEYS.get(text)
    if key is None:
        key = _GENE_KEYS[text] = _blake64(text, PERSON_GENE)
    return key


def section_key(text):
    """The 64-bit key of a section id (blake2b-64, personalised, little-endian)."""
    return _blake64(text, PERSON_SECTION)


def count_code(value):
    """The code of a count x (finite, > 0): int(x) if x is integral and < 2**63, else the IEEE-754 float64 bits of x
    with bit 63 set (a float32 count and its float64 widening share a code)."""
    x = float(value)
    if not (math.isfinite(x) and x > 0):
        raise ValueError(f'count_code is defined for finite counts > 0, got {value!r}')
    if x == math.floor(x) and x < 2.0 ** 63:
        return int(x)
    return struct.unpack('<Q', struct.pack('<d', x))[0] | (1 << 63)


def count_codes(values):
    """count_code of every entry of an array (finite, > 0), as a uint64 array."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(v) & (v > 0)):
        raise ValueError('count_codes is defined for finite counts > 0')
    integral = (v == np.floor(v)) & (v < 2.0 ** 63)
    out = np.empty(len(v), dtype=np.uint64)
    out[integral] = v[integral].astype(np.uint64)
    out[~integral] = np.ascontiguousarray(v[~integral]).view(np.uint64) | _U(1 << 63)
    return out


def cell_hash_int(entries):
    """The cell hash of {gene id: count} by Python ints (reference of the vectorized hash)."""
    total = 0
    for gene, x in entries.items():
        total += mix64_int(gene_key(gene) ^ mix64_int(count_code(x) ^ STREAM_COUNT))
    return mix64_int((total & MASK64) ^ STREAM_CELL)


def sample_base(section, seed):
    return mix64_int(section_key(section) ^ mix64_int((int(seed) & MASK64) ^ STREAM_SAMPLE))


def sample_keys(rows, section, seed):
    """The downsample key of each row (0-based position among the file's kept cells)."""
    return mix64(np.asarray(rows, dtype=np.uint64), sample_base(section, seed))


def batch_ids(ids):
    """TERRA's _batch_ids_from_cell_ids: '<dataset_id>_<batch>' of '<dataset_id>_<batch>_<i>' (a '<U' array)."""
    p1 = np.char.partition(ids, '_')
    p2 = np.char.partition(p1[:, 2], '_')
    return np.char.add(np.char.add(p1[:, 0], '_'), p2[:, 0])


def natural_key(text):
    """'1000_batch11' sorts after '78_batch3' and '1000_batch2' (numbers
    compared as numbers; any two texts are comparable)."""
    parts = tuple((0, int(p), '') if p.isdigit() else (1, 0, p)
                  for p in re.split(r'(\d+)', text) if p)
    return parts, text


# ------------------------------------------------------------------------------------------------- names and folders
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


def folder_dataset_id(name):
    m = FOLDER_ID.match(name)
    return str(int(m.group(1))) if m else None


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


def locate_folders(names, roots):
    """Each dataset folder, root by root (root/<name>, then root/hst_corpus_110m/<name>; the first hit is read, as
    by the tokenizer), with its .h5ad files (Path.glob('**/*.h5ad'), sorted, the tokenizer's rule)."""
    out = []
    for index, name in enumerate(names):
        hits = []
        for root in roots:
            for base in (root, os.path.join(root, COHORT)):
                path = os.path.join(base, name)
                if os.path.isdir(path):
                    hits.append((root, path))
                    break
        entry = OrderedDict([('folder', name), ('dataset_id', folder_dataset_id(name)), ('index_in_names', index),
                             ('root', None), ('path', None), ('realpath', None), ('also_in', []), ('files', []),
                             ('notes', []), ('status', 'missing')])
        if hits:
            root, path = hits[0]
            entry.update(root=root, path=path, realpath=os.path.realpath(path), also_in=[r for r, _ in hits[1:]])
            files = sorted(Path(path).glob('**/*.h5ad'))
            top = sorted(Path(path).glob('*.h5ad'))
            if [str(f) for f in top] != [str(f) for f in files]:
                entry['notes'].append('files_below_top_level')
            for f in files:
                st = f.stat()
                entry['files'].append(OrderedDict([
                    ('file', f.relative_to(path).as_posix()), ('path', str(f)), ('size_bytes', int(st.st_size)),
                    ('mtime', float(st.st_mtime))]))
            entry['status'] = 'ok' if files else 'missing'
            if not files:
                entry['notes'].append('no_h5ad_files')
        else:
            entry['notes'].append('not_found')
        out.append(entry)
    return out


def read_heldout(path):
    """section -> 'validation' / 'test' from heldout_batch_ids.py (VAL_BATCH_IDS, TEST_BATCH_IDS; any other
    module-level *_BATCH_IDS list must lie within their union)."""
    path = str(path)
    if not os.path.isfile(path):
        raise UsageError(f'the heldout module {path} does not exist')
    module = runpy.run_path(path)
    for key in ('VAL_BATCH_IDS', 'TEST_BATCH_IDS'):
        if not isinstance(module.get(key), (list, tuple)):
            raise UsageError(f'{path} has no list {key}')
    val, test = [str(s) for s in module['VAL_BATCH_IDS']], [str(s) for s in module['TEST_BATCH_IDS']]
    both = sorted(set(val) & set(test), key=natural_key)
    if both:
        raise UsageError(f'{path}: these section ids are in both VAL_BATCH_IDS and TEST_BATCH_IDS: {both}')
    union = set(val) | set(test)
    for key, value in module.items():
        if key.endswith('_BATCH_IDS') and key not in ('VAL_BATCH_IDS', 'TEST_BATCH_IDS') and isinstance(
                value, (list, tuple)):
            outside = sorted({str(s) for s in value} - union, key=natural_key)
            if outside:
                raise UsageError(f'{path}: {key} holds ids that are in neither VAL_BATCH_IDS nor TEST_BATCH_IDS: '
                                 f'{outside[:10]}')
    split = OrderedDict()
    for s in val:
        split[s] = 'validation'
    for s in test:
        split[s] = 'test'
    return split


# ------------------------------------------------------------------------------------------------------ small helpers
def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def write_atomic(path, write, binary=True):
    """Write through a temporary name, then os.replace (no partial file under the final name)."""
    tmp = f'{path}.tmp-{os.getpid()}'
    try:
        with open(tmp, 'wb' if binary else 'w', **({} if binary else {'encoding': 'utf-8', 'newline': ''})) as f:
            write(f)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def write_text_atomic(path, text):
    write_atomic(path, lambda f: f.write(text.encode('utf-8')))


def write_json_atomic(path, obj):
    write_text_atomic(path, json.dumps(jsonable(obj), indent=1, sort_keys=False) + '\n')


def jsonable(value, digits=None):
    """JSON-safe copy: numpy scalars to Python, NaN/inf to None, floats rounded to `digits` decimals if given."""
    if isinstance(value, dict):
        return OrderedDict((str(k), jsonable(v, digits)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return [jsonable(v, digits) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if not math.isfinite(v):
            return None
        return round(v, digits) if digits is not None else v
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist(), digits)
    if isinstance(value, Path):
        return str(value)
    return value


def clean_cell(text):
    """A TSV cell: tabs, \\r and \\n become a space and '"' becomes "'"."""
    return str(text).replace('\t', ' ').replace('\r', ' ').replace('\n', ' ').replace('"', "'")


def is_nan(value):
    return value is None or (isinstance(value, (float, np.floating)) and not math.isfinite(float(value)))


def tsv_shard_value(value):
    """Shard TSV encoding: integers plainly, floats as repr(float) (round-trips), NaN empty, true / false."""
    if value is None:
        return ''
    if isinstance(value, (bool, np.bool_)):
        return 'true' if value else 'false'
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return repr(v) if math.isfinite(v) else ''
    return clean_cell(value)


def tsv_out_value(value):
    """Decide TSV encoding: floats as format(v, '.6g'), NaN empty, true / false."""
    if value is None:
        return ''
    if isinstance(value, (bool, np.bool_)):
        return 'true' if value else 'false'
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return format(v, '.6g') if math.isfinite(v) else ''
    return clean_cell(value)


def g6(value):
    """A number in a reason detail: format(v, '.6g'), NaN as 'nan'."""
    if is_nan(value):
        return 'nan'
    return format(float(value), '.6g')


def parse_typed(column, text):
    """A shard TSV cell back to its value (int, float, bool, str; empty numeric cells are NaN)."""
    if column in TEXT_COLUMNS:
        return text
    if column in BOOL_COLUMNS:
        return {'true': True, 'false': False}.get(text)
    if text == '':
        return float('nan')
    if column in INT_COLUMNS:
        try:
            return int(text)
        except ValueError:
            return float(text)
    return float(text)


def write_tsv(path, columns, rows, encode=tsv_out_value):
    buf = io.StringIO()
    buf.write('\t'.join(columns) + '\n')
    for row in rows:
        buf.write('\t'.join(encode(row.get(c)) for c in columns) + '\n')
    write_text_atomic(path, buf.getvalue())


def read_tsv_rows(path):
    """(header, [dict]) of a TSV without comment lines (csv, tab, QUOTE_NONE)."""
    with open(path, newline='', encoding='utf-8') as fh:
        reader = csv.reader(fh, delimiter='\t', quoting=csv.QUOTE_NONE)
        rows = list(reader)
    if not rows:
        return [], []
    header = rows[0]
    out = []
    for n, r in enumerate(rows[1:], start=2):
        if len(r) != len(header):
            raise Failure(f'{path}: line {n} has {len(r)} fields, the header {len(header)}')
        out.append(OrderedDict(zip(header, r)))
    return header, out


def max_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024.0 * 1024.0) if sys.platform == 'darwin' else r / 1024.0


def script_commit():
    """The commit of this script: REPRO_COMMIT two levels above its folder (a git archive export), else git."""
    record = HERE.parent.parent / 'REPRO_COMMIT'
    if record.is_file():
        words = record.read_text().split()
        if words:
            return words[0]
    try:
        out = subprocess.run(['git', '-C', str(HERE), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                             timeout=30).stdout.strip()
        return out or None
    except (OSError, subprocess.SubprocessError):
        return None


def provenance(command, started):
    try:
        import scipy
        scipy_version = scipy.__version__
    except ImportError:
        scipy_version = None
    script = Path(__file__).resolve()
    return OrderedDict([
        ('script', OrderedDict([('path', str(script)), ('sha256', sha256_file(script)), ('commit', script_commit())])),
        ('versions', OrderedDict([('python', platform.python_version()), ('numpy', np.__version__),
                                  ('scipy', scipy_version), ('h5py', h5py.__version__)])),
        ('host', socket.gethostname()), ('lsf_job_id', os.environ.get('LSB_JOBID')),
        ('lsf_array_index', os.environ.get('LSB_JOBINDEX')),
        ('created', datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')),
        ('seconds', round(time.time() - started, 3)), ('max_rss_mb', round(max_rss_mb(), 1)),
        ('command', ' '.join(command))])


def to_float(values, column=None, notes=None):
    """A QC column as float64: numeric as is, nullable masked values NaN, categorical through its categories,
    object or string values through float(v) (a value that does not convert, or None, becomes NaN; if a non-empty
    value did not convert, the note provider_column_nonnumeric:<column> is added to `notes`)."""
    if values is None:
        return None
    arr = np.asarray(values)
    if arr.dtype.kind in 'biuf':
        return arr.astype(np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    bad = False
    for i, v in enumerate(arr.ravel().tolist()):
        if v is None:
            continue
        if isinstance(v, bytes):
            v = v.decode('utf-8', 'replace')
        if isinstance(v, float) and not math.isfinite(v):
            continue
        if isinstance(v, str) and v.strip() == '':
            continue
        try:
            out.flat[i] = float(v)
        except (TypeError, ValueError):
            bad = True
    if bad and notes is not None and column is not None:
        notes.append(f'provider_column_nonnumeric:{column}')
    return out


def to_text(values):
    """A string-valued column as a list of str or None (bytes decoded; None and NaN missing)."""
    if values is None:
        return None
    out = []
    for v in np.asarray(values, dtype=object).ravel().tolist():
        if v is None:
            out.append(None)
        elif isinstance(v, bytes):
            out.append(v.decode('utf-8', 'replace'))
        elif isinstance(v, (float, np.floating)) and not math.isfinite(float(v)):
            out.append(None)
        elif isinstance(v, (np.integer, np.floating)):
            out.append(str(v.item()))
        else:
            out.append(str(v))
    return out


def top_values(texts, mask, k=5):
    """The k most frequent values among texts[mask] as '<value>:<count>' joined by ',' (ties by value)."""
    counter = collections.Counter(t for t, m in zip(texts, mask) if m and t is not None)
    items = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    return ','.join(f'{v}:{n}' for v, n in items)


def hist_quantile(values, counts, q):
    """np.quantile(..., method='linear') of the values expanded by their counts (values ascending, counts > 0)."""
    values = np.asarray(values, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.int64)
    n = int(counts.sum())
    if n == 0:
        return float('nan')
    h = (n - 1) * q
    lo = int(np.floor(h))
    frac = h - lo
    cum = np.cumsum(counts)
    i_lo = int(np.searchsorted(cum, lo + 1))
    i_hi = int(np.searchsorted(cum, min(lo + 1, n - 1) + 1))
    return float(values[i_lo] + frac * (values[i_hi] - values[i_lo]))


def merge_hist(parts):
    """Merge (values, counts) histograms: counts of equal values are added."""
    parts = [(np.asarray(v), np.asarray(c)) for v, c in parts if len(v)]
    if not parts:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64)
    values = np.concatenate([v for v, _ in parts])
    counts = np.concatenate([c for _, c in parts]).astype(np.int64)
    u, inv = np.unique(values, return_inverse=True)
    return u, np.bincount(inv.reshape(-1), weights=counts, minlength=len(u)).astype(np.int64)


def sorted_run_medians(keys_sorted_runs_start, n_in_run, t_sorted):
    """Median of each sorted run [a, a + n) of t_sorted: (t[a + (n - 1) // 2] + t[a + n // 2]) / 2."""
    a = keys_sorted_runs_start
    n = n_in_run
    return (t_sorted[a + (n - 1) // 2] + t_sorted[a + n // 2]) / 2.0


def dead_area(cells, medians, ref_median, min_cells, factor, min_units, min_dead):
    """Share of the cells of the evaluated units (>= min_cells cells) that lie in dead units (median tx strictly
    below factor x ref_median); NaN with fewer than min_units evaluated units; 0 with fewer than min_dead dead units.
    Returns (share, n_evaluated, n_dead)."""
    cells = np.asarray(cells, dtype=np.int64)
    medians = np.asarray(medians, dtype=np.float64)
    evaluated = cells >= min_cells
    n_eval = int(evaluated.sum())
    if not math.isfinite(float(ref_median)) if ref_median is not None else True:
        return float('nan'), n_eval, 0
    dead = evaluated & (medians < factor * float(ref_median))
    n_dead = int(dead.sum())
    if n_eval < max(1, min_units):
        return float('nan'), n_eval, n_dead
    if n_dead < min_dead:
        return 0.0, n_eval, n_dead
    return float(cells[dead].sum() / cells[evaluated].sum()), n_eval, n_dead


# ------------------------------------------------------------------------------------------------- measure: reading
def _read_column(f, frame, name):
    """Column `name` of obs / var, or None if absent: count_genes_per_cell._read_column with two corrections that the
    shared module does not get (SPEC 0.1: nobody edits it), so every caller here (cell ids, filter_pass, Ensembl ids,
    the QC columns, decide's multi-file check) reads:
    - a legacy compound frame's categorical code -1 as missing (None), as anndata reads it (NaN), not as the last
      category (FIX_SPEC L2);
    - a nullable-string-array column ({'values', 'mask'} with string values, which anndata writes when pandas infers
      strings) as str with the masked entries None, not as bytes (FIX_SPEC L3).
    Everything else is the shared reader's."""
    df = f[frame]
    if isinstance(df, h5py.Dataset):                                      # legacy compound dataset
        cats = f.get(f'uns/{name}_categories')
        if cats is not None and name in (df.dtype.names or ()):
            codes = np.asarray(df[name])
            if codes.dtype.kind in 'iu':
                cats = np.asarray(cats.asstr()[...] if cats.dtype.kind in 'SO' else cats[...], dtype=object)
                out = np.empty(codes.shape, dtype=object)
                ok = codes >= 0
                out[ok] = cats[codes[ok]]
                out[~ok] = None
                return out
    elif name in df:
        node = df[name]
        if (isinstance(node, h5py.Group) and 'categories' not in node and 'values' in node
                and node['values'].dtype.kind in 'SO'):                   # nullable-string-array
            values = np.asarray(node['values'].asstr()[...], dtype=object)
            if 'mask' in node:
                values[np.asarray(node['mask'][...], dtype=bool)] = None
            return values
    return _shared_read_column(f, frame, name)


def _attr_text(value, default):
    if value is None:
        return default
    if isinstance(value, bytes):
        return value.decode('utf-8')
    if isinstance(value, np.ndarray) and value.size == 1:
        value = value.reshape(-1)[0]
        return value.decode('utf-8') if isinstance(value, bytes) else str(value)
    return str(value)


def _uns_scalar(f, key, notes):
    """An uns scalar as stripped text ('' if absent); a group or a longer array gives read_failed:uns_<key>."""
    try:
        if 'uns' not in f or not isinstance(f['uns'], h5py.Group) or key not in f['uns']:
            return ''
        node = f['uns'][key]
        if not isinstance(node, h5py.Dataset):
            raise ValueError(f'uns/{key} is a group')
        v = node[()]
        if isinstance(v, np.ndarray):
            if v.size != 1:
                raise ValueError(f'uns/{key} holds {v.size} values')
            v = v.reshape(-1)[0]
        if isinstance(v, bytes):
            v = v.decode('utf-8')
        if isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, bytes):
            v = v.decode('utf-8')
        return str(v).strip()
    except Exception:
        notes.append(f'read_failed:uns_{key}')
        return ''


def _frame_index_name(f, frame):
    node = f[frame]
    if isinstance(node, h5py.Dataset):
        names = node.dtype.names or ()
        for name in ('index', '_index'):
            if name in names:
                return name
        return None
    return _attr_text(node.attrs.get('_index'), '_index')


def _frame_index(f, frame):
    """The index column of obs / var as a list of str or None (None if absent)."""
    name = _frame_index_name(f, frame)
    if name is None:
        return None
    node = f[frame]
    if isinstance(node, h5py.Group):
        if name not in node:
            return None
        return to_text(_read_str_array(node[name]))       # a string (or categorical) index dataset
    return to_text(_read_column(f, frame, name))          # legacy compound frame: its 'index' field


def _obs_column_order(f):
    obs = f['obs']
    if isinstance(obs, h5py.Dataset):
        return [n for n in (obs.dtype.names or ()) if n not in ('index', '_index')]
    order = obs.attrs.get('column-order')
    index_name = _attr_text(obs.attrs.get('_index'), '_index')
    if order is not None:
        out = []
        for x in np.atleast_1d(order).tolist():
            out.append(x.decode('utf-8') if isinstance(x, bytes) else str(x))
        return [c for c in out if c != index_name]
    return sorted(k for k in obs.keys() if k not in (index_name, '__categories'))


def _spatial(f, n_obs, notes):
    """(xy float64 (n, 2) or None, coordinates status, spatial_dims)."""
    if 'obsm' not in f:
        return None, 'missing', float('nan')
    obsm = f['obsm']
    if isinstance(obsm, h5py.Dataset):                     # legacy compound obsm
        if 'spatial' not in (obsm.dtype.names or ()):
            return None, 'missing', float('nan')
        arr = np.asarray(obsm['spatial'])
    else:
        if 'spatial' not in obsm:
            return None, 'missing', float('nan')
        node = obsm['spatial']
        if not isinstance(node, h5py.Dataset):
            return None, 'unsupported', float('nan')
        if node.ndim != 2 or node.dtype.kind not in 'biuf':
            return None, 'unsupported', (int(node.shape[1]) if node.ndim == 2 else float('nan'))
        arr = node[...]
    if arr.ndim != 2 or arr.shape[0] != n_obs or arr.shape[1] < 2 or arr.dtype.kind not in 'biuf':
        return None, 'unsupported', (int(arr.shape[1]) if arr.ndim == 2 else float('nan'))
    d = int(arr.shape[1])
    if d != 2:
        notes.append(f'spatial_dims:{d}')
    return np.asarray(arr[:, :2], dtype=np.float64), 'ok', d


def _n_vars(X):
    if isinstance(X, h5py.Dataset):
        return int(X.shape[1])
    shape = X.attrs['shape'] if 'shape' in X.attrs else X.attrs['h5sparse_shape']
    return int(shape[1])


def _value_checks(vals, checks):
    """Counts of the stored values as read: entries (!= 0), stored zeros, negative, non-finite, non-integer."""
    fin = np.isfinite(vals)
    checks['entries'] += int(np.count_nonzero(vals != 0))
    checks['stored_zeros'] += int(np.count_nonzero(vals == 0))
    checks['negative'] += int(np.count_nonzero(vals < 0))
    checks['nonfinite'] += int(np.count_nonzero(~fin))
    checks['noninteger'] += int(np.count_nonzero(fin & (vals != np.floor(np.where(fin, vals, 0.0)))))


def _canonical(index, local):
    """Whether `index` is strictly increasing within every run of `local` (a decrease only where a run starts)."""
    if len(index) < 2:
        return True
    inc = index[1:] > index[:-1]
    start = np.zeros(len(index), dtype=bool)
    rs = local[1:-1]
    start[rs[rs < len(index)]] = True
    return bool(np.all(inc | start[1:]))


def _merge_duplicates(major, minor, vals):
    """Sort entries by (major, minor) and add up equal (major, minor) runs (every run is non-empty)."""
    o = np.lexsort((minor, major))
    major, minor, vals = major[o], minor[o], vals[o]
    brk = np.ones(len(major), dtype=bool)
    brk[1:] = (major[1:] != major[:-1]) | (minor[1:] != minor[:-1])
    idx = np.flatnonzero(brk)
    if len(idx):
        vals = np.add.reduceat(vals, idx)
    return major[idx], minor[idx], vals


def _row_block(cols, vals, local, nrow, vocab, gkey, kept_blk, n_vars):
    """Per-row tx, g_all, g, vtx, s and hash sums of a canonical row block, and its gene-total contribution.
    A block without stored entries is valid (empty rows, an all-zero dense block, a file with nnz = 0): np.bincount of
    an empty input returns int64 zeros whatever the weights, so tx and vtx are cast to float64 before NaN can be
    assigned (FIX_SPEC L1)."""
    rid = np.repeat(np.arange(nrow, dtype=np.int64), np.diff(local))
    fin = np.isfinite(vals)
    tx = np.bincount(rid, weights=np.where(fin, vals, 0.0), minlength=nrow).astype(np.float64, copy=False)
    tx[np.bincount(rid, weights=(~fin).astype(np.float64), minlength=nrow) > 0] = np.nan
    posall = fin & (vals > 0)
    pos = vocab[cols] & posall
    g_all = np.bincount(rid, weights=posall.astype(np.float64), minlength=nrow).astype(np.int64)
    g = np.bincount(rid, weights=pos.astype(np.float64), minlength=nrow).astype(np.int64)
    s = np.bincount(rid, weights=(pos & (vals == 1)).astype(np.float64), minlength=nrow).astype(np.int64)
    vtx = np.bincount(rid, weights=np.where(pos, vals, 0.0), minlength=nrow).astype(np.float64, copy=False)
    e = np.zeros(len(vals), dtype=np.uint64)
    if pos.any():
        e[pos] = mix64(gkey[cols[pos]] ^ mix64(count_codes(vals[pos]), STREAM_COUNT))
    cs = np.zeros(len(e) + 1, dtype=np.uint64)
    np.cumsum(e, dtype=np.uint64, out=cs[1:])
    hsum = cs[local[1:]] - cs[local[:-1]]          # uint64 - uint64 wraps correctly
    assert hsum.dtype == np.uint64
    sel = posall & kept_blk[rid]
    gt = np.bincount(cols[sel], weights=vals[sel], minlength=n_vars)
    return tx, g_all, g, vtx, s, hsum, gt


def scan_x(f, n_obs, vocab, gkey, kept):
    """Per-cell values over all rows, gene totals over kept cells, value checks, format (A.3.3)."""
    X = f['X']
    n_vars = len(vocab)
    out = dict(tx=np.zeros(n_obs, np.float64), g_all=np.zeros(n_obs, np.int64), g=np.zeros(n_obs, np.int64),
               vtx=np.zeros(n_obs, np.float64), s=np.zeros(n_obs, np.int64), hsum=np.zeros(n_obs, np.uint64),
               gene_total=np.zeros(n_vars, np.float64), noncanonical=False)
    checks = dict(entries=0, stored_zeros=0, negative=0, nonfinite=0, noninteger=0)
    if isinstance(X, h5py.Dataset):
        fmt = 'dense'
        if X.ndim != 2 or X.shape != (n_obs, n_vars):
            raise ValueError(f'X has shape {X.shape}, obs and var give ({n_obs}, {n_vars})')
        dtype = X.dtype
        step = max(1, DENSE_BLOCK_VALUES // max(1, n_vars))
        for r0 in range(0, n_obs, step):
            r1 = min(n_obs, r0 + step)
            block = np.asarray(X[r0:r1], dtype=np.float64)
            fin = np.isfinite(block)
            checks['entries'] += int(np.count_nonzero(block != 0))
            checks['negative'] += int(np.count_nonzero(block < 0))
            checks['nonfinite'] += int(np.count_nonzero(~fin))
            checks['noninteger'] += int(np.count_nonzero(fin & (block != np.floor(np.where(fin, block, 0.0)))))
            rr, cc = np.nonzero(block)
            vals = block[rr, cc]
            nrow = r1 - r0
            local = np.zeros(nrow + 1, dtype=np.int64)
            np.cumsum(np.bincount(rr, minlength=nrow), out=local[1:])
            tx, g_all, g, vtx, s, hsum, gt = _row_block(cc.astype(np.int64), vals, local, nrow, vocab, gkey,
                                                        kept[r0:r1], n_vars)
            for k, v in (('tx', tx), ('g_all', g_all), ('g', g), ('vtx', vtx), ('s', s), ('hsum', hsum)):
                out[k][r0:r1] = v
            out['gene_total'] += gt
    else:
        fmt = _sparse_format(X)
        shape = X.attrs['shape'] if 'shape' in X.attrs else X.attrs['h5sparse_shape']
        if (int(shape[0]), int(shape[1])) != (n_obs, n_vars):
            raise ValueError(f'X has shape {tuple(int(s) for s in shape)}, obs and var give ({n_obs}, {n_vars})')
        indptr = np.asarray(X['indptr'][...], dtype=np.int64)
        indices, data = X['indices'], X['data']
        dtype = data.dtype
        if fmt == 'csr':
            if len(indptr) != n_obs + 1:
                raise ValueError(f'X/indptr has {len(indptr)} entries for {n_obs} rows')
            row = 0
            while row < n_obs:
                start = int(indptr[row])
                end_row = int(np.searchsorted(indptr, start + NNZ_BLOCK, side='right')) - 1
                end_row = min(max(end_row, row + 1), n_obs)   # at least one row; a long row is one block
                end = int(indptr[end_row])
                nrow = end_row - row
                local = (indptr[row:end_row + 1] - start).astype(np.int64)
                cols = np.asarray(indices[start:end], dtype=np.int64)
                vals = np.asarray(data[start:end], dtype=np.float64)
                _value_checks(vals, checks)
                if len(cols) and (cols.min() < 0 or cols.max() >= n_vars):
                    raise ValueError(f'X/indices hold a column outside 0..{n_vars - 1}')
                if not _canonical(cols, local):
                    out['noncanonical'] = True
                    rid = np.repeat(np.arange(nrow, dtype=np.int64), np.diff(local))
                    rid, cols, vals = _merge_duplicates(rid, cols, vals)
                    local = np.zeros(nrow + 1, dtype=np.int64)
                    np.cumsum(np.bincount(rid, minlength=nrow), out=local[1:])
                tx, g_all, g, vtx, s, hsum, gt = _row_block(cols, vals, local, nrow, vocab, gkey,
                                                            kept[row:end_row], n_vars)
                for k, v in (('tx', tx), ('g_all', g_all), ('g', g), ('vtx', vtx), ('s', s), ('hsum', hsum)):
                    out[k][row:end_row] = v
                out['gene_total'] += gt
                row = end_row
        else:                                                   # csc
            if len(indptr) != n_vars + 1:
                raise ValueError(f'X/indptr has {len(indptr)} entries for {n_vars} columns')
            nonfin = np.zeros(n_obs, np.int64)
            c0 = 0
            while c0 < n_vars:
                c1 = max(c0 + 1, int(np.searchsorted(indptr, indptr[c0] + NNZ_BLOCK, side='right')) - 1)
                c1 = min(c1, n_vars)
                a, b = int(indptr[c0]), int(indptr[c1])
                rows = np.asarray(indices[a:b], dtype=np.int64)
                vals = np.asarray(data[a:b], dtype=np.float64)
                _value_checks(vals, checks)
                if len(rows) and (rows.min() < 0 or rows.max() >= n_obs):
                    raise ValueError(f'X/indices hold a row outside 0..{n_obs - 1}')
                local = (indptr[c0:c1 + 1] - a).astype(np.int64)
                colof = np.repeat(np.arange(c0, c1, dtype=np.int64), np.diff(local))
                if not _canonical(rows, local):
                    out['noncanonical'] = True
                    colof, rows, vals = _merge_duplicates(colof, rows, vals)
                fin = np.isfinite(vals)
                np.add.at(out['tx'], rows[fin], vals[fin])
                np.add.at(nonfin, rows[~fin], 1)
                posall = fin & (vals > 0)
                pos = vocab[colof] & posall
                np.add.at(out['g_all'], rows[posall], 1)
                np.add.at(out['g'], rows[pos], 1)
                np.add.at(out['vtx'], rows[pos], vals[pos])
                np.add.at(out['s'], rows[pos & (vals == 1)], 1)
                if pos.any():
                    e = mix64(gkey[colof[pos]] ^ mix64(count_codes(vals[pos]), STREAM_COUNT))
                    np.add.at(out['hsum'], rows[pos], e)
                sel = posall & kept[rows]
                out['gene_total'] += np.bincount(colof[sel], weights=vals[sel], minlength=n_vars)
                c0 = c1
            out['tx'][nonfin > 0] = np.nan
    assert out['hsum'].dtype == np.uint64
    out['h'] = mix64(out.pop('hsum'), STREAM_CELL)
    out['format'] = fmt
    out['dtype'] = np.dtype(dtype).name
    out['checks'] = checks
    return out


def _quantile(values, q):
    return float(np.quantile(values, q)) if len(values) else float('nan')


def _ratio(num, den):
    num, den = float(num), float(den)
    return num / den if den != 0 and math.isfinite(den) else float('nan')


def _sorted_runs(keys_major, keys_minor, t):
    """Runs of equal (major, minor) after np.lexsort((t, minor, major)): (major, minor, count, median of t)."""
    o = np.lexsort((t, keys_minor, keys_major))
    a, b, ts = keys_major[o], keys_minor[o], t[o]
    if len(a) == 0:
        return a, b, np.zeros(0, np.int64), np.zeros(0, np.float64), o, np.zeros(0, np.int64)
    brk = np.ones(len(a), dtype=bool)
    brk[1:] = (a[1:] != a[:-1]) | (b[1:] != b[:-1])
    starts = np.flatnonzero(brk)
    n = np.diff(np.append(starts, len(a)))
    med = (ts[starts + (n - 1) // 2] + ts[starts + n // 2]) / 2.0
    return a[starts], b[starts], n.astype(np.int64), med, o, starts


def interior_holes(ix, iy):
    """Empty grid positions whose 4 neighbours are occupied tiles."""
    return int(len(hole_positions(ix, iy)[0]))


def hole_positions(ix, iy):
    """(ix, iy) of the interior holes (for the maps)."""
    if len(ix) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    ix = np.asarray(ix, np.int64) + 1
    iy = np.asarray(iy, np.int64) + 1
    width = int(iy.max()) + 2
    occ = np.unique(ix * width + iy)
    cand = np.unique(np.concatenate([(ix + dx) * width + (iy + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]))
    cand = cand[~np.isin(cand, occ)]
    cx, cy = cand // width, cand % width
    ok = np.ones(len(cand), dtype=bool)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ok &= np.isin((cx + dx) * width + (cy + dy), occ)
    return cx[ok] - 1, cy[ok] - 1


def _empty_block():
    block = OrderedDict()
    block['gene_ids'] = np.zeros(0, dtype='<U1')
    block['symbols'] = np.zeros(0, dtype='<U1')
    for _, names, _ in NPZ_BLOCK_ARRAYS:
        for name in names:
            if name in ('gene_codes', 'symbol_codes'):
                continue
            block[name] = np.zeros(0, dtype=NPZ_DTYPES[name])
    block['tile_size'] = float('nan')
    block['tile_x0'] = float('nan')
    block['tile_y0'] = float('nan')
    return block


def _file_name_section(file_value, folder_id):
    m = re.search(r'batch(\d+)\.h5ad$', os.path.basename(file_value))
    if m and folder_id:
        return f'{folder_id}_batch{int(m.group(1))}'
    return ''


def _section_identity(state, folder_info):
    """(section, section_source, section_note, notes) from the cell ids, else uns, else the file name (A.3.5)."""
    notes = []
    section, source, note = '', '', ''
    ids = state.get('cell_ids')
    if ids is not None and len(ids):
        kept = state.get('kept')
        sel = ids[kept] if (kept is not None and len(kept) == len(ids) and kept.any()) else ids
        prefixes = set()
        for a in range(0, len(sel), max(1, ID_CHUNK)):
            chunk = np.asarray(sel[a:a + max(1, ID_CHUNK)].tolist(), dtype='U')
            prefixes.update(np.unique(batch_ids(chunk)).tolist())
        prefixes = sorted(prefixes, key=natural_key)
        if prefixes:
            section, source = prefixes[0], 'cell_id'
            if len(prefixes) > 1:
                note = 'several_ids:' + ','.join(prefixes)
    uns_id = ''
    if state.get('uns_dataset_id') and state.get('uns_batch'):
        uns_id = f"{state['uns_dataset_id']}_{state['uns_batch']}"
    file_id = _file_name_section(folder_info['file'], folder_info.get('dataset_id'))
    if not section and uns_id:
        section, source = uns_id, 'uns'
    if not section and file_id:
        section, source = file_id, 'file'
    for src, value in (('uns', uns_id), ('file', file_id)):
        if value and section and value != section:
            notes.append(f'section_id_mismatch:{src}={value}')
    return section, source, note, notes


def _read_cell_ids(f, n_obs=None):
    """obs/cell_id as an object array of str (A.3.2, required). Raises ValueError when the column is absent, has
    another length than n_obs (when n_obs is known) or holds a value that is not a string."""
    ids = _read_column(f, 'obs', 'cell_id')
    if ids is None:
        raise ValueError("obs has no 'cell_id' column")
    ids = np.asarray(ids, dtype=object)
    if n_obs is not None and len(ids) != n_obs:
        raise ValueError(f'obs/cell_id has {len(ids)} values for {n_obs} rows')
    if not all(isinstance(v, str) for v in ids.tolist()):
        raise ValueError("obs/cell_id holds a value that is not a string")
    return ids


def _read_kept(f, n_obs):
    """(kept rows, whether obs/filter_pass is present) by the semantics of count_genes_per_cell.genes_per_cell
    (A.3.2): numeric fp == 1, otherwise elementwise isinstance(v, (bool, int, float, np.number)) and v == 1; absent,
    every row. Raises ValueError when the column has another length than n_obs."""
    fp = _read_column(f, 'obs', 'filter_pass')
    if fp is None:
        return np.ones(n_obs, dtype=bool), False
    fp = np.asarray(fp)
    if len(fp) != n_obs:
        raise ValueError(f'obs/filter_pass has {len(fp)} values for {n_obs} rows')
    if fp.dtype.kind in 'biuf':
        return fp == 1, True
    return np.fromiter((isinstance(v, (bool, int, float, np.number)) and v == 1 for v in fp), dtype=bool,
                       count=len(fp)), True


def _fallback_uns(path, state):
    """The section fallbacks of a failed file (A.3.2, A.3.5), each in its own try.
    - The cell ids, when the failure came before they were read (FIX_SPEC L4: e.g. X unreadable, which is read
      first): with the checks of A.3.2 (the length only when X gave n_obs), and then the kept rows of filter_pass if
      that reads too. A file whose ids fail those checks keeps the uns / file-name fallbacks, as before.
    - uns dataset_id / batch, when not read yet."""
    if state.get('cell_ids') is None:
        try:
            with h5py.File(path, 'r') as f:
                state['cell_ids'] = _read_cell_ids(f, state.get('n_obs'))
                state['kept'] = _read_kept(f, len(state['cell_ids']))[0]
        except Exception:
            pass
    if state.get('uns_read'):
        return
    try:
        with h5py.File(path, 'r') as f:
            scratch = []
            state['uns_dataset_id'] = _uns_scalar(f, 'dataset_id', scratch)
            state['uns_batch'] = _uns_scalar(f, 'batch', scratch)
    except Exception:
        pass


def measure_file(path, folder_info, vocab, settings):
    """Measure one silver file (A.3.2-A.3.6): {'row': the shard TSV row, 'arrays': per-cell arrays and the NPZ
    block}. A failure of a required field gives a row with status 'error' (the traceback goes to stderr)."""
    started = time.time()
    row = OrderedDict((c, None) for c in SHARD_COLUMNS)
    row.update(section='', section_source='', section_note='', folder=folder_info['folder'],
               folder_dataset_id=folder_info.get('dataset_id') or '', file=folder_info['file'],
               file_index=int(folder_info['file_index']), root=folder_info.get('root') or '', status='ok', error='')
    notes = []
    state = {}
    arrays = OrderedDict()
    try:
        block = _measure_body(path, folder_info, vocab, settings, row, notes, state, arrays)
    except Exception as e:
        traceback.print_exc(file=sys.stderr)
        _fallback_uns(path, state)
        keep = {k: row[k] for k in ('folder', 'folder_dataset_id', 'file', 'file_index', 'root')}
        row = OrderedDict((c, None) for c in SHARD_COLUMNS)
        row.update(keep)
        row.update(status='error', error=clean_cell(f'{type(e).__name__}: {e}'),
                   uns_dataset_id=state.get('uns_dataset_id', ''), uns_batch=state.get('uns_batch', ''))
        if state.get('n_obs') is not None:
            row['n_obs'] = int(state['n_obs'])
        block = _empty_block()
        arrays = OrderedDict()
        notes = []
    section, source, note, id_notes = _section_identity(state, folder_info)
    notes.extend(id_notes)
    row['section'], row['section_source'], row['section_note'] = section, source, note
    row['dataset_id'] = section.split('_')[0] if section else ''
    heldout = getattr(settings, 'heldout_split', None) or {}
    row['split'] = heldout.get(section, 'train') if section else ''
    if row['status'] == 'error' and not section:
        row['error'] = clean_cell(row['error'] + ' (no section id: no cell_id, uns or batch<k> file name)')
    if row['status'] == 'ok' and not section:
        row['status'] = 'error'
        row['error'] = 'ValueError: no section id (no cell_id prefix, uns dataset_id / batch or batch<k> file name)'
        block = _empty_block()
    if row['status'] == 'ok':
        # the downsample keys need the section
        _finish_downsample(row, block, state, settings)
    row['seconds'] = round(time.time() - started, 3)
    row['max_rss_mb'] = round(max_rss_mb(), 1)
    row['notes'] = ';'.join(OrderedDict.fromkeys(notes))
    block['section'] = section
    block['file'] = folder_info['file']
    arrays['block'] = block
    return {'row': row, 'arrays': arrays}


def _measure_body(path, folder_info, vocab, settings, row, notes, state, arrays):
    with h5py.File(path, 'r') as f:
        n_obs = int(_n_obs(f))
        state['n_obs'] = n_obs
        row['n_obs'] = n_obs
        for key in ('dataset_id', 'batch'):
            state[f'uns_{key}'] = _uns_scalar(f, key, notes)
        state['uns_read'] = True
        row['uns_dataset_id'], row['uns_batch'] = state['uns_dataset_id'], state['uns_batch']
        for key in ('assay', 'tissue', 'species', 'condition'):
            row[key] = _uns_scalar(f, key, notes).lower()
        # required: cell ids
        state['cell_ids'] = _read_cell_ids(f, n_obs)
        # required: filter_pass (as count_genes_per_cell.genes_per_cell / TERRA's filter_cells)
        kept, row['filter_pass_column'] = _read_kept(f, n_obs)
        state['kept'] = kept
        # required: var ensembl ids
        ens = _read_column(f, 'var', 'ensembl_id')
        if ens is None:
            raise ValueError("var has no 'ensembl_id' column")
        ens = list(np.asarray(ens, dtype=object).ravel().tolist())
        is_str = np.array([isinstance(g, str) for g in ens], dtype=bool)
        gene_ids = [g if isinstance(g, str) else '' for g in ens]
        vocab_col = np.array([isinstance(g, str) and g in vocab for g in ens], dtype=bool)
        try:
            symbols = _frame_index(f, 'var')
            if symbols is None or len(symbols) != len(ens):
                raise ValueError('no var index')
            symbols = [s if s is not None else '' for s in symbols]
        except Exception:
            symbols = [''] * len(ens)
            notes.append('read_failed:var_index')
        # required: spatial structure
        xy, coordinates, spatial_dims = _spatial(f, n_obs, notes)
        # required: X
        n_vars = _n_vars(f['X'])
        if n_vars != len(ens):
            raise ValueError(f'X has {n_vars} columns, var has {len(ens)} rows')
        gkey = np.array([gene_key(g) if v else 0 for g, v in zip(gene_ids, vocab_col)], dtype=np.uint64)
        xs = scan_x(f, n_obs, vocab_col, gkey, kept)
        # optional: obs QC and alignment columns, each in its own try
        obs_columns = []
        try:
            obs_columns = _obs_column_order(f)
        except Exception:
            notes.append('read_failed:obs_columns')
        present = set(obs_columns)

        def column(name, numeric=True):
            if name not in present:
                return None
            try:
                values = _read_column(f, 'obs', name)
                if values is None or len(values) != n_obs:
                    raise ValueError(f'obs/{name} has the wrong length')
                return to_float(values, name, notes) if numeric else to_text(values)
            except Exception:
                notes.append(f'read_failed:{name}')
                return None

        obs_index = None
        try:
            obs_index = _frame_index(f, 'obs')
            if obs_index is not None and len(obs_index) != n_obs:
                obs_index = None
        except Exception:
            notes.append('read_failed:obs_index')
        fov_column = next((c for c in obs_columns if key_kind(c) == 'fov'), None)
        qc = {}
        for name in ('n_genes',) + PROVIDER_TX_COLUMNS + NEG_CONTROL_COLUMNS + OTHER_CONTROL_COLUMNS + AREA_COLUMNS + (
                'nucleus_area', 'cell_ID'):
            if name in present:
                qc[name] = column(name)
        texts = {}
        for name in ('original_cell_id', 'segmentation_method', 'qcFlagsFOV'):
            if name in present:
                texts[name] = column(name, numeric=False)
        fov_values = column(fov_column, numeric=False) if fov_column else None
        fov_numeric = None
        if fov_column == 'fov':
            # integer FOV labels for cosmx_id_gap_share (information only): no note, FOV labels need not be numbers
            try:
                values = _read_column(f, 'obs', 'fov')
                if values is not None and len(values) == n_obs:
                    fov_numeric = to_float(values)
            except Exception:
                fov_numeric = None
    # ------------------------------------------------------------------ metrics (file closed)
    tx, g_all, g, vtx, s, h = xs['tx'], xs['g_all'], xs['g'], xs['vtx'], xs['s'], xs['h']
    arrays.update(tx=tx, g_all=g_all, g=g, vtx=vtx, s=s, h=h, kept=kept)
    cells = int(kept.sum())
    row['cells'] = cells
    row['x_format'], row['x_dtype'] = xs['format'], xs['dtype']
    ch = xs['checks']
    row['x_entries'] = ch['entries']
    row['x_noncanonical'] = bool(xs['noncanonical'])
    row['x_stored_zeros'] = ch['stored_zeros']
    row['x_negative'] = ch['negative']
    row['x_nonfinite'] = ch['nonfinite']
    row['x_noninteger'] = ch['noninteger']
    row['x_noninteger_share'] = _ratio(ch['noninteger'], ch['entries'])
    if xs['noncanonical']:
        notes.append('x_noncanonical')
    if ch['stored_zeros']:
        notes.append(f"x_stored_zeros:{ch['stored_zeros']}")
    # genes
    vocab_ids = sorted({gid for gid, v in zip(gene_ids, vocab_col) if v})
    seen, dup = set(), 0
    for gid, ok in zip(gene_ids, is_str):
        if ok:
            if gid in seen:
                dup += 1
            seen.add(gid)
    row['panel_genes'] = len(gene_ids)
    row['vocab_panel_genes'] = len(vocab_ids)
    row['duplicate_ensembl_columns'] = dup
    row['missing_ensembl_columns'] = int((~is_str).sum())
    row['vocab_gene_set_sha256'] = sha256_text('\n'.join(vocab_ids))
    gene_total = xs['gene_total']
    row['panel_detected_share'] = _ratio(int(np.count_nonzero(gene_total > 0)), len(gene_ids))
    # depth over kept cells
    tx_k, g_k = tx[kept], g[kept]
    fin_tx = np.isfinite(tx_k)
    txf = tx_k[fin_tx]
    row['vocab_tx_share'] = _ratio(vtx[kept][fin_tx].sum(), txf.sum())
    row['tx_p10'], row['tx_median'], row['tx_p90'] = (_quantile(txf, q) for q in (0.1, 0.5, 0.9))
    row['tx_mean'] = float(txf.mean()) if len(txf) else float('nan')
    row['genes_p10'], row['genes_median'], row['genes_p90'] = (_quantile(g_k, q) for q in (0.1, 0.5, 0.9))
    row['genes_mean'] = float(g_k.mean()) if len(g_k) else float('nan')
    row['lt10_share'] = float(np.mean(g_k < 10)) if len(g_k) else float('nan')
    row['floor_share'] = float(np.mean((g_k >= 10) & (g_k <= 19))) if len(g_k) else float('nan')
    row['singleton_share'] = _ratio(s[kept].sum(), g_k.sum())
    top = gene_top(np.array(gene_ids, dtype=object)[vocab_col], np.array(symbols, dtype=object)[vocab_col],
                   gene_total[vocab_col])
    row['top1_share'], row['top10_share'], row['top_genes'] = top['top1_share'], top['top10_share'], top['top_genes']
    row['tx_per_100_panel_genes'] = _ratio(100.0 * row['tx_median'], len(vocab_ids))
    # coordinates, tiles
    row['coordinates'] = coordinates
    row['spatial_dims'] = spatial_dims
    block = _empty_block()
    xk = None
    if coordinates == 'ok':
        xk = xy[kept]
        finite = np.isfinite(xk).all(axis=1)
        pts = xk[finite]
        n_finite = len(pts)
        row['nonfinite_cells'] = int((~finite).sum())
        row['zero_xy_cells'] = int(np.count_nonzero((xk[:, 0] == 0) & (xk[:, 1] == 0)))
        uniq = np.unique(pts, axis=0) if n_finite else np.zeros((0, 2))
        row['distinct_positions'] = int(len(uniq))
        row['duplicated_xy_cells'] = int(n_finite - len(uniq))
        row['degenerate'] = bool(len(uniq) < min(n_finite, max(3, math.ceil(0.05 * n_finite))))
        if n_finite:
            row['x_min'], row['x_max'] = float(pts[:, 0].min()), float(pts[:, 0].max())
            row['y_min'], row['y_max'] = float(pts[:, 1].min()), float(pts[:, 1].max())
        spacing = float('nan')
        if len(uniq) >= 2:
            from scipy.spatial import cKDTree
            spacing = float(np.median(cKDTree(uniq).query(uniq, k=2)[0][:, 1]))
        row['spacing'] = spacing
        tile_size = settings.tile_spacings * spacing if (math.isfinite(spacing) and spacing > 0) else float('nan')
        row['tile_size'] = tile_size
        use = finite & fin_tx
        if math.isfinite(tile_size) and use.any():
            x0, y0 = row['x_min'], row['y_min']
            fx = np.floor((xk[use, 0] - x0) / tile_size)
            fy = np.floor((xk[use, 1] - y0) / tile_size)
            if fx.max() >= 1e6 or fy.max() >= 1e6:
                notes.append('tile_grid_too_large')
            else:
                tix, tiy, tcells, tmed, _, _ = _sorted_runs(fx.astype(np.int64), fy.astype(np.int64), tx_k[use])
                block.update(tile_ix=tix, tile_iy=tiy, tile_cells=tcells, tile_median_tx=tmed, tile_size=tile_size,
                             tile_x0=x0, tile_y0=y0)
                row['tiles'] = int(len(tix))
                share, n_eval, n_dead = dead_area(tcells, tmed, row['tx_median'], settings.tile_min_cells,
                                                  settings.dead_tile_factor, 1, 0)
                row['tiles_evaluated'], row['dead_tiles'], row['dead_tile_cell_share'] = n_eval, n_dead, share
                evaluated = tcells >= settings.tile_min_cells
                dead = evaluated & (tmed < settings.dead_tile_factor * row['tx_median'])
                row['dead_cell_ratio'] = (float(np.median(tcells[dead] / np.median(tcells[evaluated])))
                                          if dead.any() else float('nan'))
                row['interior_holes'] = interior_holes(tix, tiy)
    # FOVs
    row['fov_column'] = fov_column or ''
    if fov_column and fov_values is not None:
        labels = np.array([v if v is not None else '' for v in fov_values], dtype=object)
        has = np.array([v is not None for v in fov_values], dtype=bool)
        use = kept & np.isfinite(tx) & has
        lab_u = np.asarray(labels[use].tolist(), dtype='U') if use.any() else np.zeros(0, dtype='<U1')
        codes_u, codes = (np.unique(lab_u, return_inverse=True) if len(lab_u) else (lab_u, np.zeros(0, np.int64)))
        codes = codes.reshape(-1).astype(np.int64)
        _, _, fcells, fmed, order, starts = _sorted_runs(codes, np.zeros(len(codes), np.int64), tx[use])
        block.update(fov_cells=fcells, fov_median_tx=fmed)
        boxes = np.full((len(fcells), 4), np.nan)
        if coordinates == 'ok' and len(fcells):
            fxy = xy[use]
            fin_xy = np.isfinite(fxy).all(axis=1)
            for k in range(len(fcells)):
                sel = order[starts[k]:starts[k] + fcells[k]]
                sel = sel[fin_xy[sel]]
                if len(sel):
                    boxes[k] = (fxy[sel, 0].min(), fxy[sel, 0].max(), fxy[sel, 1].min(), fxy[sel, 1].max())
        block.update(fov_xmin=boxes[:, 0], fov_xmax=boxes[:, 1], fov_ymin=boxes[:, 2], fov_ymax=boxes[:, 3])
        row['fovs'] = int(len(fcells))
        share, n_eval, n_dead = dead_area(fcells, fmed, row['tx_median'], settings.tile_min_cells,
                                          settings.dead_tile_factor, 1, 0)
        row['fovs_evaluated'], row['low_fovs'], row['low_fov_cell_share'] = n_eval, n_dead, share
        try:
            ints = [int(x) for x in codes_u.tolist()]
            row['fov_missing_ids'] = (max(ints) - min(ints) + 1 - len(set(ints))) if ints else float('nan')
        except ValueError:
            row['fov_missing_ids'] = float('nan')
    if 'qcFlagsFOV' in texts and texts['qcFlagsFOV'] is not None:
        row['fov_qc_column'] = 'qcFlagsFOV'
        row['fov_qc_values'] = top_values(texts['qcFlagsFOV'], kept)
    else:
        row['fov_qc_column'], row['fov_qc_values'] = '', ''
    cell_id_col = qc.get('cell_ID')
    if fov_numeric is not None and cell_id_col is not None:
        fv, cv = fov_numeric, cell_id_col
        if (np.all(np.isfinite(fv)) and np.all(np.isfinite(cv)) and np.all(fv == np.floor(fv))
                and np.all(cv == np.floor(cv)) and n_obs):
            u, inv = np.unique(fv, return_inverse=True)
            mx = np.full(len(u), -np.inf)
            np.maximum.at(mx, inv.reshape(-1), cv)
            total = float(mx.sum())
            row['cosmx_id_gap_share'] = 1.0 - n_obs / total if total > 0 else float('nan')
    # provider transcripts and alignment
    prov_name = next((c for c in PROVIDER_TX_COLUMNS if qc.get(c) is not None), None)
    row['provider_tx_column'] = prov_name or ''
    prov = qc.get(prov_name) if prov_name else None
    if prov is not None:
        pk = prov[kept]
        row['provider_tx_coverage'] = float(np.mean(np.isfinite(pk))) if cells else float('nan')
        okp = np.isfinite(pk) & (pk > 0) & fin_tx
        row['provider_tx_ratio'] = float(np.median(tx_k[okp] / pk[okp])) if okp.any() else float('nan')
        both = np.isfinite(pk) & fin_tx
        if both.sum() >= 100:
            a, b = tx_k[both], pk[both]
            row['provider_exceed_share'] = float(np.mean(a > b * (1 + 1e-9) + 1e-9))
            row['provider_spearman'] = _rank_r(a, b)
    ng = qc.get('n_genes')
    if ng is not None:
        nk = ng[kept]
        okn = np.isfinite(nk)
        if okn.sum() >= 100:
            row['n_genes_below_share'] = float(np.mean(nk[okn] < g_all[kept][okn]))
    orig = texts.get('original_cell_id')
    if orig is not None and obs_index is not None:
        both = np.array([a is not None and b is not None for a, b in zip(obs_index, orig)], dtype=bool) & kept
        if both.any():
            eq = np.array([a == b for a, b in zip(obs_index, orig)], dtype=bool)
            row['original_id_match_share'] = float(np.mean(eq[both]))
    # controls
    neg_cols = [c for c in NEG_CONTROL_COLUMNS if qc.get(c) is not None]
    other_cols = [c for c in OTHER_CONTROL_COLUMNS if qc.get(c) is not None]
    row['neg_control_columns'] = ','.join(neg_cols)
    row['other_control_columns'] = ','.join(other_cols)
    if neg_cols or other_cols:
        if prov is not None:
            row['control_denominator'] = 'provider'
            den = prov
        else:
            row['control_denominator'] = 'silver'
            notes.append('control_denominator:silver')
            den = tx
        ok = kept & np.isfinite(den)
        for c in neg_cols + other_cols:
            ok &= np.isfinite(qc[c])
        row['ctl_cells'] = int(ok.sum())
        row['ctl_tx_sum'] = float(den[ok].sum())
        neg_sum = float(sum(qc[c][ok].sum() for c in neg_cols))
        other_sum = float(sum(qc[c][ok].sum() for c in other_cols))
        row['ctl_neg_sum'] = neg_sum if neg_cols else float('nan')
        row['ctl_other_sum'] = other_sum if other_cols else float('nan')
        row['neg_control_share'] = _ratio(neg_sum, row['ctl_tx_sum'] + neg_sum) if neg_cols else float('nan')
        row['other_control_share'] = (_ratio(other_sum, row['ctl_tx_sum'] + other_sum) if other_cols
                                      else float('nan'))
    else:
        row['control_denominator'] = ''
    # cell area
    area_name = next((c for c in AREA_COLUMNS if qc.get(c) is not None), None)
    row['area_column'] = area_name or ''
    if area_name:
        ar = qc[area_name][kept]
        fin_a = np.isfinite(ar)
        row['area_coverage'] = float(np.mean(fin_a)) if cells else float('nan')
        af = ar[fin_a]
        posa = af[af > 0]
        if len(posa):
            med = float(np.median(posa))
            row['area_median'] = med
            row['area_tiny_share'] = float(np.mean(af < 0.25 * med))
            row['area_huge_share'] = float(np.mean(af > 4 * med))
        if len(af):
            row['area_nonpositive_share'] = float(np.mean(af <= 0))
        okd = fin_tx & fin_a & (ar > 0)
        row['area_cells'] = int(okd.sum())
        row['area_tx_sum'] = float(tx_k[okd].sum())
        row['area_sum'] = float(ar[okd].sum())
        row['tx_per_area'] = _ratio(row['area_tx_sum'], row['area_sum'])
        row['density_median'] = float(np.median(tx_k[okd] / ar[okd])) if okd.any() else float('nan')
    nuc, cell_area = qc.get('nucleus_area'), qc.get('cell_area')
    if nuc is not None and cell_area is not None:
        ok = kept & np.isfinite(nuc) & np.isfinite(cell_area) & (cell_area > 0)
        row['nucleus_cell_area_ratio'] = float(np.median(nuc[ok] / cell_area[ok])) if ok.any() else float('nan')
    seg = texts.get('segmentation_method')
    row['segmentation_methods'] = top_values(seg, kept) if seg is not None else ''
    # cell hashes
    eligible = kept & (vtx >= settings.hash_min_transcripts)
    he = h[eligible]
    hu, hm = np.unique(he, return_counts=True)
    row['hash_eligible'] = int(eligible.sum())
    row['hash_unique'] = int(len(hu))
    row['hash_repeats'] = int(eligible.sum() - len(hu))
    same = 0
    if coordinates == 'ok':
        sel = eligible & np.isfinite(xy).all(axis=1)
        if sel.sum() > 1:
            a, b, c = h[sel], xy[sel, 0], xy[sel, 1]
            o = np.lexsort((c, b, a))
            a, b, c = a[o], b[o], c[o]
            same = int(np.count_nonzero((a[1:] == a[:-1]) & (b[1:] == b[:-1]) & (c[1:] == c[:-1])))
    row['hash_repeats_same_xy'] = same
    row['chance_rate'] = _ratio(row['hash_repeats'] - same, row['hash_eligible'])
    assert hu.dtype == np.uint64
    block.update(hashes=hu.astype(np.uint64), hash_mult=hm.astype(np.uint32))
    # histograms
    tv, tc = np.unique(txf, return_counts=True)
    gv, gc = np.unique(g_k, return_counts=True)
    block.update(txh_values=tv.astype(np.float64), txh_counts=tc.astype(np.int64), gh_values=gv.astype(np.int64),
                 gh_counts=gc.astype(np.int64))
    # gene block
    block['gene_ids'] = np.asarray(gene_ids, dtype='U') if gene_ids else np.zeros(0, dtype='<U1')
    block['symbols'] = np.asarray(symbols, dtype='U') if symbols else np.zeros(0, dtype='<U1')
    block['gene_totals'] = gene_total.astype(np.float64)
    block['gene_in_vocab'] = vocab_col.astype(bool)
    # the downsample is drawn once the section id is known
    state['xk'] = xk
    state['tx_k'] = tx_k
    state['g_k'] = g_k
    return block


def _finish_downsample(row, block, state, settings):
    xk = state.get('xk')
    if xk is None:
        row['downsample_cells'] = 0
        return
    finite = np.isfinite(xk).all(axis=1)
    rows = np.flatnonzero(finite)
    if len(rows) == 0 or settings.downsample <= 0:
        row['downsample_cells'] = 0
        return
    keys = sample_keys(rows.astype(np.uint64), row['section'], settings.seed)
    if len(rows) > settings.downsample:
        o = np.lexsort((rows, keys))[:settings.downsample]
        rows = np.sort(rows[o])
    block.update(ds_x=xk[rows, 0].astype(np.float32), ds_y=xk[rows, 1].astype(np.float32),
                 ds_tx=state['tx_k'][rows].astype(np.float64), ds_genes=state['g_k'][rows].astype(np.int32))
    row['downsample_cells'] = int(len(rows))


def _rank_r(a, b):
    """Pearson r of the average-tie ranks of a and b (NaN for a constant vector)."""
    from scipy.stats import rankdata
    ra, rb = rankdata(a), rankdata(b)
    if np.all(ra == ra[0]) or np.all(rb == rb[0]):
        return float('nan')
    return float(np.corrcoef(ra, rb)[0, 1])


def gene_top(ids, symbols, totals):
    """top1 / top10 shares and the 3 top genes of vocabulary totals summed per Ensembl id."""
    ids = np.asarray(ids, dtype=object)
    out = {'top1_share': float('nan'), 'top10_share': float('nan'), 'top_genes': ''}
    if len(ids) == 0:
        return out
    u, first, inv = np.unique(np.asarray(ids.tolist(), dtype='U'), return_index=True, return_inverse=True)
    tot = np.bincount(inv.reshape(-1), weights=np.asarray(totals, dtype=np.float64), minlength=len(u))
    s = float(tot.sum())
    if s <= 0:
        return out
    order = sorted(range(len(u)), key=lambda i: (-tot[i], u[i]))
    out['top1_share'] = float(tot[order[0]] / s)
    out['top10_share'] = float(tot[order[:10]].sum() / s)
    sym = np.asarray(symbols, dtype=object)
    out['top_genes'] = ','.join(f'{u[i]}/{sym[first[i]] or ""}/{format(float(tot[i] / s), ".6g")}'
                                for i in order[:3])
    return out


# ------------------------------------------------------------------------------------------------- measure: the shard
def _shard_paths(out_dir, shard_id):
    shards = os.path.join(out_dir, 'shards')
    return (os.path.join(shards, f'{shard_id}_sections.tsv'), os.path.join(shards, f'{shard_id}.npz'),
            os.path.join(shards, f'{shard_id}.json'))


def _select_folders(names, args):
    """(selected folder names, shard id) for --shard / --datasets / neither."""
    if args.datasets is not None:
        tokens = [t.strip() for t in args.datasets.split(',') if t.strip()]
        if not tokens:
            raise UsageError('--datasets is empty')
        chosen = []
        for token in tokens:
            if token.isdigit():
                hits = [n for n in names if folder_dataset_id(n) == str(int(token))]
            else:
                hits = [n for n in names if n == token]
            if not hits:
                raise UsageError(f'--datasets: {token!r} matches no folder of the names files (give an exact folder '
                                 'name or the digits of a dataset id)')
            chosen.extend(h for h in hits if h not in chosen)
        chosen = [n for n in names if n in chosen]                  # names-file order
        digest = sha256_text('\n'.join(sorted(chosen)))[:8]
        return chosen, f'datasets_{digest}'
    if args.shard is not None:
        selected = names[args.shard::args.n_shards]
        if not selected:
            raise UsageError(f'shard {args.shard} of {args.n_shards}: no dataset folder')
        return selected, f'shard{args.shard:03d}of{args.n_shards:03d}'
    return list(names), 'all'


def _read_vocab(path):
    with open(path, 'rb') as fh:
        token_dict = pickle.load(fh)
    return frozenset(str(k) for k in token_dict if 'ENS' in str(k))


def _assemble_npz(blocks):
    """The shard NPZ arrays from the per-file blocks (block k = the k-th TSV row whose status is not missing)."""
    gene_vocab = sorted({g for b in blocks for g in b['gene_ids'].tolist()})
    symbol_vocab = sorted({s for b in blocks for s in b['symbols'].tolist()})
    gpos = {g: i for i, g in enumerate(gene_vocab)}
    spos = {s: i for i, s in enumerate(symbol_vocab)}
    arrays = OrderedDict()
    arrays['block_sections'] = np.asarray([b['section'] for b in blocks] or [''], dtype='U')[:len(blocks)]
    arrays['block_files'] = np.asarray([b['file'] for b in blocks] or [''], dtype='U')[:len(blocks)]
    arrays['gene_vocab'] = np.asarray(gene_vocab or [''], dtype='U')[:len(gene_vocab)]
    arrays['symbol_vocab'] = np.asarray(symbol_vocab or [''], dtype='U')[:len(symbol_vocab)]
    for offsets, names, _ in NPZ_BLOCK_ARRAYS:
        lengths = []
        parts = {name: [] for name in names}
        for b in blocks:
            if offsets == 'gene_offsets':
                ids = b['gene_ids'].tolist()
                parts['gene_codes'].append(np.asarray([gpos[g] for g in ids], dtype=np.int32))
                parts['symbol_codes'].append(np.asarray([spos[s] for s in b['symbols'].tolist()], dtype=np.int32))
                parts['gene_totals'].append(np.asarray(b['gene_totals'], dtype=np.float64))
                parts['gene_in_vocab'].append(np.asarray(b['gene_in_vocab'], dtype=bool))
                lengths.append(len(ids))
            else:
                n = len(b[names[0]])
                for name in names:
                    arr = np.asarray(b[name], dtype=NPZ_DTYPES[name])
                    if len(arr) != n:
                        raise AssertionError(f'block arrays of unequal length ({name})')
                    parts[name].append(arr)
                lengths.append(n)
        arrays[offsets] = np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)]).astype(np.int64)
        for name in names:
            arrays[name] = (np.concatenate(parts[name]).astype(NPZ_DTYPES[name]) if parts[name]
                            else np.zeros(0, dtype=NPZ_DTYPES[name]))
    for name in ('tile_size', 'tile_x0', 'tile_y0'):
        arrays[name] = np.asarray([float(b[name]) for b in blocks], dtype=np.float64)
    assert arrays['hashes'].dtype == np.uint64
    for name, arr in arrays.items():
        assert arr.dtype != object, name
    return arrays


def run_measure(args, command):
    started = time.time()
    if args.shard is not None and args.datasets is not None:
        raise UsageError('give --shard or --datasets, not both')
    if args.shard is not None and args.n_shards is None:
        raise UsageError('--shard needs --n_shards')
    if args.n_shards is not None and args.shard is None:
        raise UsageError('--n_shards needs --shard')
    if args.shard is not None and not 0 <= args.shard < args.n_shards:
        raise UsageError(f'--shard {args.shard} is not in 0..{args.n_shards - 1}')
    names_files = [str(p) for p in (args.dataset_names or DEFAULT_NAMES)]
    for p in names_files:
        if not os.path.isfile(p):
            raise UsageError(f'the names file {p} does not exist')
    if not os.path.isfile(args.token_dict):
        raise UsageError(f'the token dictionary {args.token_dict} does not exist')
    heldout_path = str(args.heldout or DEFAULT_HELDOUT)
    heldout = read_heldout(heldout_path)
    names, cohorts = read_names(names_files)
    for name in names:
        if folder_dataset_id(name) is None:
            raise UsageError(f'the folder name {name!r} has no dataset id (expected <letters><digits>...)')
    if args.expect_folders is not None and args.expect_folders != len(names):
        raise UsageError(f'--expect_folders {args.expect_folders}, but the names files give {len(names)} folders')
    for name, value in (('--tile_spacings', args.tile_spacings), ('--dead_tile_factor', args.dead_tile_factor)):
        if not value > 0:
            raise UsageError(f'{name} must be > 0')
    selected, shard_id = _select_folders(names, args)
    roots = [str(r) for r in (args.silver_roots or DEFAULT_SILVER_ROOTS)]
    tsv_path, npz_path, json_path = _shard_paths(args.out_dir, shard_id)
    existing = [p for p in (tsv_path, npz_path, json_path) if os.path.exists(p)]
    if existing and not args.overwrite:
        raise Failure(f'shard outputs exist: {", ".join(existing)}; give --overwrite (OVERWRITE=1) to replace them')
    os.makedirs(os.path.dirname(tsv_path), exist_ok=True)
    vocab = _read_vocab(args.token_dict)
    settings = argparse.Namespace(hash_min_transcripts=args.hash_min_transcripts, tile_spacings=args.tile_spacings,
                                  tile_min_cells=args.tile_min_cells, dead_tile_factor=args.dead_tile_factor,
                                  downsample=args.downsample, seed=args.seed, heldout_split=heldout)
    folders = locate_folders(selected, roots)
    index_of = {n: i for i, n in enumerate(names)}
    rows, blocks = [], []
    n_failed = n_missing = 0
    for folder in folders:
        folder['index_in_names'] = index_of[folder['folder']]
        if folder['status'] == 'missing':
            n_missing += 1
            row = OrderedDict((c, None) for c in SHARD_COLUMNS)
            row.update(folder=folder['folder'], folder_dataset_id=folder['dataset_id'] or '', status='missing')
            rows.append(row)
            log(f"MISSING {folder['folder']}: {'; '.join(folder['notes'])} (roots {roots})")
            continue
        for k, entry in enumerate(folder['files']):
            info = {'folder': folder['folder'], 'dataset_id': folder['dataset_id'], 'root': folder['root'],
                    'file': entry['file'], 'file_index': k}
            result = measure_file(entry['path'], info, vocab, settings)
            row = result['row']
            if row['status'] != 'ok':
                n_failed += 1
                log(f"ERROR {folder['folder']}/{entry['file']}: {row['error']}")
            else:
                log(f"{folder['folder']}/{entry['file']}: {row['section']} {row['cells']} cells, "
                    f"{row['x_entries']} entries, {row['seconds']} s, {row['max_rss_mb']} MB")
            rows.append(row)
            blocks.append(result['arrays']['block'])
    status = 'failed' if (n_failed or n_missing) else 'ok'
    # write: the old record first, then TSV and NPZ under temporary names, the record last
    if os.path.exists(json_path):
        os.remove(json_path)
    write_tsv(tsv_path, SHARD_COLUMNS, rows, encode=tsv_shard_value)
    arrays = _assemble_npz(blocks)

    def write_npz(fh):
        np.savez(fh, **arrays)
    write_atomic(npz_path, write_npz)
    ok_rows = [r for r in rows if r['status'] == 'ok']
    record = OrderedDict()
    record['format'] = SHARD_FORMAT
    record['status'] = status
    record['shard_id'] = shard_id
    record['n_shards'] = args.n_shards
    record['shard_index'] = args.shard
    record['datasets_option'] = args.datasets
    for folder in folders:
        folder.pop('status', None)
    record['folders'] = folders
    record['n_folders_total'] = len(names)
    record['folders_all'] = list(names)
    record['metric_settings'] = OrderedDict([
        ('hash_min_transcripts', args.hash_min_transcripts), ('tile_spacings', args.tile_spacings),
        ('tile_min_cells', args.tile_min_cells), ('dead_tile_factor', args.dead_tile_factor),
        ('downsample', args.downsample), ('seed', args.seed), ('silver_roots', roots),
        ('names_files', [OrderedDict([('path', os.path.abspath(p)), ('sha256', sha256_file(p))])
                         for p in names_files]),
        ('cohort_references', cohorts),
        ('heldout', OrderedDict([('path', os.path.abspath(heldout_path)), ('sha256', sha256_file(heldout_path)),
                                 ('n_validation', sum(v == 'validation' for v in heldout.values())),
                                 ('n_test', sum(v == 'test' for v in heldout.values()))])),
        ('token_dictionary', OrderedDict([('path', os.path.abspath(args.token_dict)),
                                          ('sha256', sha256_file(args.token_dict)),
                                          ('n_vocabulary_genes', len(vocab))])),
        ('metrics_version', METRICS_VERSION), ('hash_version', HASH_VERSION)])
    record['run_settings'] = OrderedDict([
        ('shard_index', args.shard), ('n_shards', args.n_shards), ('datasets', args.datasets),
        ('out_dir', os.path.abspath(args.out_dir)), ('overwrite', bool(args.overwrite)),
        ('expect_folders', args.expect_folders), ('nnz_block', NNZ_BLOCK),
        ('dense_block_values', DENSE_BLOCK_VALUES)])
    record['outputs'] = OrderedDict([
        ('tsv', OrderedDict([('file', os.path.basename(tsv_path)), ('sha256', sha256_file(tsv_path)),
                             ('size_bytes', os.path.getsize(tsv_path))])),
        ('npz', OrderedDict([('file', os.path.basename(npz_path)), ('sha256', sha256_file(npz_path)),
                             ('size_bytes', os.path.getsize(npz_path))]))])
    record['counts'] = OrderedDict([
        ('files', len(blocks)), ('files_failed', n_failed), ('folders_missing', n_missing),
        ('sections', len({r['section'] for r in ok_rows})), ('cells', int(sum(r['cells'] or 0 for r in ok_rows)))])
    record.update(provenance(command, started))
    write_json_atomic(json_path, record)
    log(f'shard {shard_id}: {len(folders)} folders, {len(blocks)} files ({n_failed} failed, {n_missing} folders '
        f'missing), {record["counts"]["cells"]} cells, status {status}; {json_path}')
    return 1 if status == 'failed' else 0


# ---------------------------------------------------------------------------------------------- decide: the shards
def _len_of(row, column):
    value = row.get(column)
    return 0 if is_nan(value) else int(value)


def _block_views(arrays, k):
    """Block k of a shard NPZ as a dict of arrays (gene ids and symbols decoded)."""
    block = OrderedDict()
    block['section'] = str(arrays['block_sections'][k])
    block['file'] = str(arrays['block_files'][k])
    for offsets, names, _ in NPZ_BLOCK_ARRAYS:
        off = arrays[offsets]
        a, b = int(off[k]), int(off[k + 1])
        for name in names:
            block[name] = arrays[name][a:b]
    block['gene_ids'] = arrays['gene_vocab'][block['gene_codes']] if len(block['gene_codes']) else np.zeros(0, '<U1')
    block['symbols'] = (arrays['symbol_vocab'][block['symbol_codes']] if len(block['symbol_codes'])
                        else np.zeros(0, '<U1'))
    for name in ('tile_size', 'tile_x0', 'tile_y0'):
        block[name] = float(arrays[name][k])
    return block


def _comparable_settings(settings):
    """metric_settings without the paths of the names files, the held-out module and the token dictionary: those
    inputs are compared by sha256 and counts, and their paths stay in the records as provenance (FIX_SPEC L5,
    measure-metrics-2 / farm-compat-ops-1: a byte-identical re-export elsewhere measures the same)."""
    out = json.loads(json.dumps(settings or {}))
    for entry in out.get('names_files') or []:
        if isinstance(entry, dict):
            entry.pop('path', None)
    for key in ('heldout', 'token_dictionary'):
        if isinstance(out.get(key), dict):
            out[key].pop('path', None)
    return out


def _script_identity(record):
    script = record.get('script') if isinstance(record.get('script'), dict) else {}
    return script.get('sha256'), script.get('commit')


def load_shards(screen_dir, allow_partial, allow_mixed_scripts=False):
    """Every shard record of <screen_dir>/shards, verified (A.4.1(1)): the TSV and NPZ sha256, every NPZ block
    against its TSV row, equal metric_settings (the names files, the held-out module and the token dictionary by
    sha256 and counts, not by path), one measuring script (script sha256 and commit; else a refusal unless
    allow_mixed_scripts), no folder in two shards, and the coverage of the names files. Returns the records, rows,
    metric_settings (of the first record), the folder lists and 'scripts': [{'sha256', 'commit', 'records'}]."""
    shard_dir = os.path.join(screen_dir, 'shards')
    records = []
    for path in sorted(glob.glob(os.path.join(shard_dir, '*.json'))):
        try:
            with open(path, encoding='utf-8') as fh:
                record = json.load(fh)
        except (OSError, ValueError) as e:
            raise Failure(f'{path}: not a readable JSON record ({e})')
        if not isinstance(record, dict) or record.get('format') != SHARD_FORMAT:
            log(f'warning: {path} is not a shard record of format {SHARD_FORMAT}; ignored')
            continue
        records.append((path, record))
    if not records:
        raise Failure(f'no shard records ({SHARD_FORMAT}) in {shard_dir}: run measure first')
    a = _comparable_settings(records[0][1].get('metric_settings'))
    reference = json.dumps(a, sort_keys=True)
    for path, record in records[1:]:
        b = _comparable_settings(record.get('metric_settings'))
        if json.dumps(b, sort_keys=True) != reference:
            keys = sorted(k for k in set(a) | set(b) if json.dumps(a.get(k), sort_keys=True)
                          != json.dumps(b.get(k), sort_keys=True))
            raise Failure(f'the shards were measured with different settings ({", ".join(keys)}): '
                          f'{records[0][0]} and {path}; measure them again with one setting')
    scripts = OrderedDict()
    for path, record in records:
        scripts.setdefault(_script_identity(record), []).append(path)
    if len(scripts) > 1 and not allow_mixed_scripts:
        raise Failure('the shards were measured by different scripts: '
                      + '; '.join(f'script sha256 {sha}, commit {commit}: {len(paths)} records (e.g. {paths[0]})'
                                  for (sha, commit), paths in scripts.items())
                      + '; measure them again from one export, or give --allow_mixed_scripts')
    folders_all = records[0][1].get('folders_all')
    for path, record in records:
        if record.get('folders_all') != folders_all:
            raise Failure(f'{path}: its names-file folder list differs from {records[0][0]}')
    owner = {}
    rows = []
    for path, record in records:
        outputs = record.get('outputs') or {}
        files = {}
        for kind in ('tsv', 'npz'):
            entry = outputs.get(kind) or {}
            p = os.path.join(shard_dir, str(entry.get('file')))
            if not os.path.isfile(p):
                raise Failure(f'{path}: its {kind.upper()} {p} is missing (an incomplete shard: rerun its element)')
            if sha256_file(p) != entry.get('sha256'):
                raise Failure(f'{path}: its {kind.upper()} {p} changed since the record was written (sha256)')
            files[kind] = p
        for folder in record.get('folders') or []:
            name = folder['folder']
            if name in owner:
                raise Failure(f'the folder {name} is in two shards: {owner[name]} and {path} (a DATASETS run must use '
                              'its own OUT)')
            owner[name] = path
        header, raw = read_tsv_rows(files['tsv'])
        if header != list(SHARD_COLUMNS):
            raise Failure(f'{files["tsv"]}: the columns are not those of this script ({METRICS_VERSION})')
        typed = [OrderedDict((c, parse_typed(c, r[c])) for c in SHARD_COLUMNS) for r in raw]
        with np.load(files['npz'], allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        blocks = [r for r in typed if r['status'] != 'missing']
        if len(arrays['block_sections']) != len(blocks) or len(arrays['block_files']) != len(blocks):
            raise Failure(f'{files["npz"]}: {len(arrays["block_sections"])} blocks for {len(blocks)} file rows')
        fileinfo = {}
        for folder in record.get('folders') or []:
            for f in folder.get('files') or []:
                fileinfo[(folder['folder'], f['file'])] = f
        for k, row in enumerate(blocks):
            block = _block_views(arrays, k)
            where = f'{files["npz"]} block {k} ({row["folder"]}/{row["file"]})'
            if block['section'] != row['section'] or block['file'] != row['file']:
                raise Failure(f'{where}: the block is of {block["section"]} / {block["file"]}, the TSV row of '
                              f'{row["section"]} / {row["file"]}')
            ok = row['status'] == 'ok'
            for offsets, names, column in NPZ_BLOCK_ARRAYS:
                if column is None:
                    continue
                expected = _len_of(row, column) if ok else 0
                if len(block[names[0]]) != expected:
                    raise Failure(f'{where}: {len(block[names[0]])} {offsets[:-8]} entries, the TSV row gives '
                                  f'{column} = {expected}')
            if ok:
                ids = sorted(set(block['gene_ids'][block['gene_in_vocab']].tolist()))
                if sha256_text('\n'.join(ids)) != row['vocab_gene_set_sha256']:
                    raise Failure(f'{where}: the vocabulary genes do not hash to the row\'s vocab_gene_set_sha256')
            row['_block'] = block
        for row in typed:
            row['_record'] = path
            row['_shard'] = record.get('shard_id')
            row['_fileinfo'] = fileinfo.get((row['folder'], row['file']))
        rows.extend(typed)
    covered = set(owner)
    missing = [n for n in (folders_all or []) if n not in covered]
    if missing and not allow_partial:
        raise Failure(f'{len(missing)} of {len(folders_all)} folders have no shard (e.g. {", ".join(missing[:10])}); '
                      'measure them, or give --allow_partial (which never writes decisions.tsv)')
    return {'records': records, 'rows': rows, 'metric_settings': records[0][1].get('metric_settings'),
            'folders_all': list(folders_all or []), 'missing_folders': missing, 'partial': bool(missing),
            'scripts': [OrderedDict([('sha256', sha), ('commit', commit), ('records', len(paths))])
                        for (sha, commit), paths in scripts.items()]}


def failed_rows(shards):
    """The failed rows (status error or missing) and the failed records."""
    rows = [r for r in shards['rows'] if r['status'] != 'ok']
    records = [p for p, rec in shards['records'] if rec.get('status') != 'ok']
    return rows, records


def _describe_row(row):
    where = f"{row['folder']}/{row['file']}" if row.get('file') else f"{row['folder']} (folder)"
    return f"{where} [{row['status']}{': ' + row['error'] if row.get('error') else ''}]"


def check_multi_file_sections(by_section):
    """Reopen the files of every multi-file section (size and mtime must equal the record's) and refuse if two
    files share a cell id. Returns the multi-file sections."""
    out = []
    for section, files in by_section.items():
        if len(files) < 2:
            continue
        ids = []
        for row in files:
            info = row.get('_fileinfo') or {}
            path = info.get('path')
            try:
                st = os.stat(path)
            except (OSError, TypeError):
                raise Failure(f'the silver file changed since measure: {path} of {section} cannot be found')
            if int(st.st_size) != int(info.get('size_bytes', -1)) or float(st.st_mtime) != float(info.get('mtime', -1)):
                raise Failure(f'the silver file changed since measure: {path} of {section} (size or mtime differs '
                              'from the shard record; measure its folder again)')
            with h5py.File(path, 'r') as f:
                values = _read_column(f, 'obs', 'cell_id')
            if values is None:
                raise Failure(f'{path}: obs has no cell_id column')
            text = [v.decode('utf-8') if isinstance(v, bytes) else str(v) for v in np.asarray(values, object).tolist()]
            ids.append(np.unique(np.asarray(text, dtype='U')))
        for i in range(len(files)):
            for j in range(i + 1, len(files)):
                common = np.intersect1d(ids[i], ids[j])
                if len(common):
                    a = f"{files[i]['folder']}/{files[i]['file']}"
                    b = f"{files[j]['folder']}/{files[j]['file']}"
                    raise Failure(f'corpus integrity: files {a} and {b} of section {section} share {len(common)} cell '
                                  f'ids, e.g. {", ".join(common[:3].tolist())}')
        out.append(OrderedDict([('section', section), ('files', [f"{r['folder']}/{r['file']}" for r in files]),
                                ('cells', [int(r['cells']) for r in files]),
                                ('cells_total', int(sum(int(r['cells']) for r in files)))]))
    return out


# ---------------------------------------------------------------------------------------------- decide: the audit
class AuditJoin(OrderedDict):
    """section -> {'verdict', 'rows', 'tags', 'notes', 'missing'}; .unmatched = audit rows of no measured file,
    .missing = measured files without a row."""
    unmatched = ()
    missing = ()


def read_overlay_audit(path):
    """The per-file TSV of audit_corpus_overlays.py (bdfd393b): (folder, rel) -> row (A.4.1(4))."""
    try:
        with open(path, newline='', encoding='utf-8') as fh:
            table = list(csv.reader(fh, delimiter='\t', quoting=csv.QUOTE_NONE))
    except (OSError, UnicodeDecodeError) as e:
        raise Failure(f'{path}: cannot read the overlay audit TSV ({e})')
    if not table:
        raise Failure(f'{path}: the overlay audit TSV is empty')
    header = table[0]
    absent = [c for c in AUDIT_COLUMNS if c not in header]
    if absent:
        raise Failure(f'{path}: the overlay audit TSV has no column {", ".join(absent)}')
    out = OrderedDict()
    for n, fields in enumerate(table[1:], start=2):
        if not fields or fields == ['']:
            continue
        if len(fields) != len(header):
            raise Failure(f'{path} line {n}: {len(fields)} fields, the header has {len(header)}')
        row = OrderedDict(zip(header, fields))
        root, full, folder = row['root'], row['path'], row['folder']
        prefix = root if root.endswith('/') else root + '/'
        if not root or not full.startswith(prefix):
            raise Failure(f'{path} line {n}: the path {full} is not below its root {root}')
        rest = full[len(prefix):]
        if rest.startswith(COHORT + '/'):
            rest = rest[len(COHORT) + 1:]
        if not folder or not rest.startswith(folder + '/'):
            raise Failure(f'{path} line {n}: the path {full} is not in its folder {folder}')
        rel = rest[len(folder) + 1:]
        key = (folder, rel)
        if key in out:
            raise Failure(f'{path} line {n}: the file {folder}/{rel} has two rows (line {out[key]["_line"]})')
        row['_line'] = n
        row['_rel'] = rel
        out[key] = row
    return out


def section_verdict(verdicts):
    """The strongest verdict: flagged (VERDICTS order), then secondary, then unauditable, then clean."""
    verdicts = list(verdicts)
    if not verdicts:
        return None
    for v in verdicts:
        if v not in VERDICT_STRENGTH:
            raise ValueError(f'unknown audit verdict {v!r}')
    return min(verdicts, key=VERDICT_STRENGTH.index)


def join_overlay_audit(audit, files, allow_missing=False):
    """Join the audit rows to the measured files by (folder, file) and map the section verdicts to tags and notes.
    `files`: dicts with folder, file, section, split, cells, nonfinite_cells, coordinates (and file_index). Raises
    Failure on every refusal of A.4.1(4)."""
    out = AuditJoin()
    problems, missing, matched = [], [], set()
    ordered = sorted(files, key=lambda f: (natural_key(f['section']), f['file'], f['folder']))
    for f in ordered:
        key = (f['folder'], f['file'])
        entry = out.setdefault(f['section'], {'verdict': None, 'rows': [], 'tags': [], 'notes': [], 'missing': []})
        row = audit.get(key)
        if row is None:
            missing.append(f)
            entry['missing'].append(f"{f['folder']}/{f['file']}")
            continue
        matched.add(key)
        where = f"{f['folder']}/{f['file']} (audit line {row.get('_line')})"
        if row['section'] != f['section']:
            problems.append(f"{where}: section {row['section']} in the audit, {f['section']} in the screen")
        if row['split'] != f['split']:
            problems.append(f"{where}: split {row['split']} in the audit, {f['split']} in the screen")
        if row['verdict'] not in VERDICTS:
            problems.append(f"{where}: unknown verdict {row['verdict']!r}")
        entry['rows'].append(row)
        cells_text = str(row.get('cells', '')).strip()
        if f.get('coordinates') == 'ok' and cells_text and not is_nan(f.get('cells')) and not is_nan(
                f.get('nonfinite_cells')):
            try:
                audit_cells = int(float(cells_text))
            except ValueError:
                problems.append(f"{where}: cells {cells_text!r} is not a number")
                continue
            screen = int(f['cells']) - int(f['nonfinite_cells'])
            if screen != audit_cells:
                entry['notes'].append(f"audit_cells_mismatch:{f.get('file_index', '')}:{screen}/{audit_cells}")
    if problems:
        raise Failure('the overlay audit disagrees with the screen: ' + '; '.join(problems))
    if missing and not allow_missing:
        raise Failure(f'{len(missing)} measured files have no overlay audit row (or give --allow_missing_audit_rows): '
                      + ', '.join(f"{f['folder']}/{f['file']}" for f in missing[:20])
                      + (f' and {len(missing) - 20} more' if len(missing) > 20 else ''))
    for section, entry in out.items():
        verdicts = [r['verdict'] for r in entry['rows']]
        if verdicts:
            verdict = section_verdict(verdicts)
            entry['verdict'] = verdict
            if len(set(verdicts)) > 1:
                entry['notes'].insert(0, 'audit_file_verdicts:' + ','.join(verdicts))
            if verdict == 'overlay':
                entry['tags'].append('audit_overlay')
            elif verdict in AUDIT_REVIEW:
                entry['tags'].append(f'audit_{verdict}')
            elif verdict in AUDIT_NOTE:
                entry['notes'].append(f'audit_{verdict}')
        if entry['missing']:
            entry['tags'].append('audit_missing')
    out.unmatched = [row for key, row in audit.items() if key not in matched]
    out.missing = missing
    return out


def read_corpus_sections(path):
    """section -> N_parent of a sampler composition TSV ('#' lines skipped)."""
    try:
        text = Path(path).read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError) as e:
        raise Failure(f'{path}: cannot read the corpus sections TSV ({e})')
    lines = [ln.rstrip('\r') for ln in text.split('\n') if ln.strip() and not ln.startswith('#')]
    if not lines:
        raise Failure(f'{path}: no header line')
    header = lines[0].split('\t')
    if 'section' not in header or 'N_parent' not in header:
        raise Failure(f'{path}: the header must hold section and N_parent')
    out = OrderedDict()
    for n, line in enumerate(lines[1:], start=2):
        fields = line.split('\t')
        if len(fields) != len(header):
            raise Failure(f'{path}: a line has {len(fields)} fields, the header {len(header)}')
        row = dict(zip(header, fields))
        section = row['section']
        if section in out:
            raise Failure(f'{path}: the section {section} has two rows')
        if not row['N_parent'].strip().isdigit():
            raise Failure(f'{path}: N_parent {row["N_parent"]!r} of {section} is not a count')
        out[section] = int(row['N_parent'])
    return out


def check_corpus_sections(composition, measured, unreadable, heldout, partial):
    """A.4.1(5): the composition's sections and N_parent against the measured training sections."""
    problems = []
    held = sorted((s for s in composition if s in heldout), key=natural_key)
    if held:
        problems.append(f'held-out sections in the composition: {", ".join(held[:10])}')
    for section, cells in sorted(measured.items(), key=lambda kv: natural_key(kv[0])):
        if section in unreadable:
            continue
        if section not in composition:
            problems.append(f'{section} ({cells} cells) is not in the composition')
        elif composition[section] != cells:
            problems.append(f'{section}: N_parent {composition[section]}, the screen counts {cells} cells')
    if not partial:
        extra = sorted((s for s in composition if s not in measured and s not in unreadable and s not in heldout),
                       key=natural_key)
        if extra:
            problems.append(f'sections of the composition that the screen did not measure: {", ".join(extra[:10])}'
                            + (f' and {len(extra) - 10} more' if len(extra) > 10 else ''))
    if problems:
        raise Failure('--corpus_sections does not match the screen: ' + '; '.join(problems))


# --------------------------------------------------------------------------------------------- decide: pooling
POOL_SUM = ('n_obs', 'cells', 'x_entries', 'x_stored_zeros', 'x_negative', 'x_nonfinite', 'x_noninteger',
            'nonfinite_cells', 'zero_xy_cells', 'duplicated_xy_cells', 'distinct_positions', 'tiles', 'tiles_evaluated',
            'dead_tiles', 'interior_holes', 'fovs', 'fovs_evaluated', 'low_fovs', 'fov_missing_ids', 'hash_eligible',
            'hash_repeats_same_xy', 'downsample_cells', 'ctl_cells', 'ctl_tx_sum', 'ctl_neg_sum', 'ctl_other_sum',
            'area_cells', 'area_tx_sum', 'area_sum')
POOL_MAX = ('panel_genes', 'duplicate_ensembl_columns', 'missing_ensembl_columns', 'spatial_dims', 'x_max', 'y_max',
            'spacing', 'tile_size', 'dead_tile_cell_share', 'dead_cell_ratio', 'low_fov_cell_share',
            'cosmx_id_gap_share', 'provider_exceed_share', 'n_genes_below_share', 'area_tiny_share',
            'area_huge_share', 'area_nonpositive_share')
POOL_MIN = ('x_min', 'y_min', 'provider_spearman', 'original_id_match_share', 'provider_tx_coverage', 'area_coverage')
POOL_ANY = ('filter_pass_column', 'x_noncanonical', 'degenerate')
POOL_WEIGHTED = ('area_median', 'density_median', 'provider_tx_ratio', 'nucleus_cell_area_ratio')
UNS_FIELDS = ('assay', 'tissue', 'species', 'condition')


def _finite(values):
    return [float(v) for v in values if not is_nan(v)]


def _section_genes(blocks):
    """(vocabulary ids sorted unique, their totals summed per id, symbol per id) of the blocks of a section."""
    ids, totals, symbols = [], [], {}
    for block in blocks:
        mask = np.asarray(block['gene_in_vocab'], dtype=bool)
        gi = block['gene_ids'][mask]
        ids.append(gi)
        totals.append(np.asarray(block['gene_totals'], np.float64)[mask])
        for g, s in zip(gi.tolist(), block['symbols'][mask].tolist()):
            symbols.setdefault(g, s)
    if not ids or not sum(len(x) for x in ids):
        return np.zeros(0, '<U1'), np.zeros(0, np.float64), symbols
    u, inv = np.unique(np.concatenate(ids), return_inverse=True)
    tot = np.bincount(inv.reshape(-1), weights=np.concatenate(totals), minlength=len(u))
    return u, tot, symbols


def pool_section(rows, blocks):
    """One record per section from its files (A.4.2): a single file gives its row; several files are pooled.
    `rows` and `blocks` are in file order. Keys starting with '_' are internal (never written)."""
    rows, blocks = list(rows), list(blocks)
    if len(rows) == 1:
        rec = OrderedDict((c, rows[0][c]) for c in SHARD_COLUMNS if c not in TIMING_COLUMNS)
        notes = [n for n in str(rows[0]['notes'] or '').split(';') if n]
    else:
        rec = OrderedDict((c, rows[0][c]) for c in SHARD_COLUMNS if c not in TIMING_COLUMNS)
        notes = []
        for r in rows:
            for n in str(r['notes'] or '').split(';'):
                if n and n not in notes:
                    notes.append(n)
        for c in POOL_SUM:
            vals = _finite(r[c] for r in rows)
            rec[c] = (int(sum(vals)) if c in INT_COLUMNS else float(sum(vals))) if vals else float('nan')
        for c in POOL_MAX:
            vals = _finite(r[c] for r in rows)
            rec[c] = max(vals) if vals else float('nan')
            if c in INT_COLUMNS and vals:
                rec[c] = int(rec[c])
        for c in POOL_MIN:
            vals = _finite(r[c] for r in rows)
            rec[c] = min(vals) if vals else float('nan')
        for c in POOL_ANY:
            rec[c] = any(bool(r[c]) for r in rows if r[c] is not None)
        for c in POOL_WEIGHTED:
            pairs = [(float(r[c]), float(r['cells'])) for r in rows if not is_nan(r[c]) and not is_nan(r['cells'])]
            w = sum(p[1] for p in pairs)
            rec[c] = sum(v * n for v, n in pairs) / w if pairs and w > 0 else float('nan')
            if not is_nan(rec[c]):
                notes.append(f'pooled_approx:{c}')
        coords = [r['coordinates'] for r in rows]
        rec['coordinates'] = 'unsupported' if 'unsupported' in coords else 'missing' if 'missing' in coords else 'ok'
        sources = [r['section_source'] for r in rows]
        rec['section_source'] = 'cell_id' if all(s == 'cell_id' for s in sources) else next(
            s for s in sources if s != 'cell_id')
        for field in UNS_FIELDS:
            if len({r[field] for r in rows}) > 1:
                notes.append(f'files_disagree:{field}')
        # histograms
        tv, tc = merge_hist([(b['txh_values'], b['txh_counts']) for b in blocks])
        gv, gc = merge_hist([(b['gh_values'], b['gh_counts']) for b in blocks])
        n_t, n_g = int(tc.sum()), int(gc.sum())
        for q, c in ((0.1, 'tx_p10'), (0.5, 'tx_median'), (0.9, 'tx_p90')):
            rec[c] = hist_quantile(tv, tc, q)
        for q, c in ((0.1, 'genes_p10'), (0.5, 'genes_median'), (0.9, 'genes_p90')):
            rec[c] = hist_quantile(gv, gc, q)
        tx_sums = [float(np.dot(b['txh_values'], b['txh_counts'])) for b in blocks]
        g_sums = [float(np.dot(b['gh_values'].astype(np.float64), b['gh_counts'])) for b in blocks]
        rec['tx_mean'] = sum(tx_sums) / n_t if n_t else float('nan')
        rec['genes_mean'] = sum(g_sums) / n_g if n_g else float('nan')
        rec['lt10_share'] = float(gc[gv < 10].sum() / n_g) if n_g else float('nan')
        rec['floor_share'] = float(gc[(gv >= 10) & (gv <= 19)].sum() / n_g) if n_g else float('nan')
        # ratios of pooled sums (vtx and singleton sums recovered from each file's share)
        vtx = sum(float(r['vocab_tx_share']) * t for r, t in zip(rows, tx_sums) if not is_nan(r['vocab_tx_share']))
        rec['vocab_tx_share'] = _ratio(vtx, sum(tx_sums))
        ssum = sum(float(r['singleton_share']) * g for r, g in zip(rows, g_sums) if not is_nan(r['singleton_share']))
        rec['singleton_share'] = _ratio(ssum, sum(g_sums))
        rec['x_noninteger_share'] = _ratio(rec['x_noninteger'], rec['x_entries'])
        neg_cols = any(r['neg_control_columns'] for r in rows)
        other_cols = any(r['other_control_columns'] for r in rows)
        rec['neg_control_share'] = (_ratio(rec['ctl_neg_sum'], rec['ctl_tx_sum'] + rec['ctl_neg_sum'])
                                    if neg_cols and not is_nan(rec['ctl_neg_sum']) else float('nan'))
        rec['other_control_share'] = (_ratio(rec['ctl_other_sum'], rec['ctl_tx_sum'] + rec['ctl_other_sum'])
                                      if other_cols and not is_nan(rec['ctl_other_sum']) else float('nan'))
        rec['tx_per_area'] = _ratio(rec['area_tx_sum'], rec['area_sum']) if not is_nan(rec['area_sum']) else float(
            'nan')
        # genes: totals summed per Ensembl id, the union of the gene sets
        sets = [frozenset(b['gene_ids'][np.asarray(b['gene_in_vocab'], bool)].tolist()) for b in blocks]
        if len(set(sets)) > 1:
            notes.append('files_differ_in_genes')
        all_ids = np.concatenate([b['gene_ids'] for b in blocks]) if blocks else np.zeros(0, '<U1')
        all_tot = np.concatenate([np.asarray(b['gene_totals'], np.float64) for b in blocks]) if blocks else np.zeros(0)
        named = all_ids != ''
        if named.any():
            u, inv = np.unique(all_ids[named], return_inverse=True)
            tot = np.bincount(inv.reshape(-1), weights=all_tot[named], minlength=len(u))
            rec['panel_detected_share'] = float(np.count_nonzero(tot > 0) / len(u))
        # hashes: the union, multiplicities of equal hashes added
        h = np.concatenate([b['hashes'] for b in blocks]) if blocks else np.zeros(0, np.uint64)
        m = np.concatenate([b['hash_mult'] for b in blocks]).astype(np.int64) if blocks else np.zeros(0, np.int64)
        hu, inv = np.unique(h, return_inverse=True)
        rec['hash_unique'] = int(len(hu))
        rec['hash_repeats'] = int(rec['hash_eligible'] - len(hu)) if not is_nan(rec['hash_eligible']) else float('nan')
        rec['chance_rate'] = (_ratio(rec['hash_repeats'] - rec['hash_repeats_same_xy'], rec['hash_eligible'])
                              if not is_nan(rec['hash_repeats']) else float('nan'))
        rec['status'] = 'ok' if all(r['status'] == 'ok' for r in rows) else 'error'
        rec['error'] = '; '.join(r['error'] for r in rows if r['error'])
    # genes of the section (vocabulary ids, totals, symbols)
    gene_ids, gene_totals, symbols = _section_genes(blocks)
    if len(rows) > 1:
        rec['vocab_panel_genes'] = int(len(gene_ids))
        rec['vocab_gene_set_sha256'] = sha256_text('\n'.join(gene_ids.tolist()))
        top = gene_top(gene_ids, [symbols.get(g, '') for g in gene_ids.tolist()], gene_totals)
        rec['top1_share'], rec['top10_share'], rec['top_genes'] = top['top1_share'], top['top10_share'], top[
            'top_genes']
        rec['tx_per_100_panel_genes'] = _ratio(100.0 * rec['tx_median'], len(gene_ids))
    if len(rows) == 1 and blocks:
        hashes, mult = blocks[0]['hashes'], blocks[0]['hash_mult'].astype(np.int64)
    elif blocks:
        h = np.concatenate([b['hashes'] for b in blocks])
        m = np.concatenate([b['hash_mult'] for b in blocks]).astype(np.int64)
        hashes, inv = np.unique(h, return_inverse=True)
        mult = np.bincount(inv.reshape(-1), weights=m, minlength=len(hashes)).astype(np.int64)
    else:
        hashes, mult = np.zeros(0, np.uint64), np.zeros(0, np.int64)
    rec['n_files'] = len(rows)
    rec['files'] = ','.join(f"{r['folder']}/{r['file']}" for r in rows)
    rec['notes'] = ';'.join(notes)
    shares = {'nonfinite': [], 'zero': [], 'duplicated': []}
    for r in rows:
        if r['coordinates'] == 'ok' and not is_nan(r['cells']) and r['cells']:
            for key, col in (('nonfinite', 'nonfinite_cells'), ('zero', 'zero_xy_cells'),
                             ('duplicated', 'duplicated_xy_cells')):
                if not is_nan(r[col]):
                    shares[key].append(float(r[col]) / float(r['cells']))
    rec['_shares'] = {k: (max(v) if v else float('nan')) for k, v in shares.items()}
    rec['_gene_ids'] = gene_ids
    rec['_gene_totals'] = gene_totals
    rec['_gene_set'] = frozenset(gene_ids.tolist())
    rec['_symbols'] = symbols
    rec['_hashes'] = np.asarray(hashes, dtype=np.uint64)
    rec['_hash_mult'] = np.asarray(mult, dtype=np.int64)
    gsum = float(gene_totals.sum()) if len(gene_totals) else 0.0
    if gsum > 0:
        order = sorted(range(len(gene_ids)), key=lambda i: (-gene_totals[i], gene_ids[i]))
        rec['_top_gene'] = str(gene_ids[order[0]])
    else:
        rec['_top_gene'] = ''
    rec['_gene_sum'] = gsum
    rec['_files'] = list(zip(rows, blocks))
    return rec


def group_value(text):
    """A guard / peer group value: stripped, lower-cased, spaces as '_', '' -> 'unknown'."""
    value = str(text or '').strip().lower().replace(' ', '_')
    value = re.sub(r'\s', '_', value)
    return value or 'unknown'


# ----------------------------------------------------------------------------------- decide: panels, units, bins
def parse_jaccard(text):
    try:
        value = Fraction(str(text))
    except (ValueError, ZeroDivisionError):
        raise UsageError(f'a Jaccard threshold must be a decimal in (0, 1], got {text!r}')
    if not 0 < value <= 1:
        raise UsageError(f'a Jaccard threshold must be in (0, 1], got {text!r}')
    return value


def _panel_clusters(gene_sets, n_obs, threshold):
    """TERRA's complete-linkage registry merge (gene_panels.build_registry at f025864e) over the distinct gene sets
    of the sections: [(canonical sha, [member shas])], and section -> sha."""
    thr = parse_jaccard(threshold)
    by_sha = OrderedDict()
    sha_of = {}
    for section in sorted(gene_sets, key=natural_key):
        genes = tuple(sorted(gene_sets[section]))
        sha = sha256_text('\n'.join(genes))
        sha_of[section] = sha
        member = by_sha.setdefault(sha, {'set': frozenset(genes), 'n_genes': len(genes), 'sections': 0, 'n_obs': 0})
        member['sections'] += 1
        member['n_obs'] += int(n_obs.get(section, 0) or 0)
    shas = sorted(by_sha)
    sets = [by_sha[s]['set'] for s in shas]
    counts = {}
    for i in range(len(shas)):
        for j in range(i + 1, len(shas)):
            a, b = sets[i], sets[j]
            small, large = sorted((len(a), len(b)))
            if large == 0 or small * thr.denominator < thr.numerator * large:
                continue
            inter = len(a & b)
            union = len(a) + len(b) - inter
            if union and inter * thr.denominator >= thr.numerator * union:
                counts[(i, j)] = (inter, union)

    def reach(i, j):
        if i > j:
            i, j = j, i
        return (i, j) in counts

    candidates = sorted(counts, key=lambda p: (-Fraction(*counts[p]), shas[p[0]], shas[p[1]]))
    cluster_of = list(range(len(shas)))
    clusters = {i: [i] for i in range(len(shas))}
    for i, j in candidates:
        ci, cj = cluster_of[i], cluster_of[j]
        if ci == cj:
            continue
        if any(not reach(x, y) for x in clusters[ci] for y in clusters[cj]):
            continue
        keep, drop = min(ci, cj), max(ci, cj)
        for x in clusters[drop]:
            cluster_of[x] = keep
        clusters[keep] = sorted(clusters[keep] + clusters.pop(drop))

    def canonical_order(index):
        m = by_sha[shas[index]]
        return (-m['sections'], -m['n_obs'], -m['n_genes'], shas[index])

    out = []
    for members in clusters.values():
        canonical = min(members, key=canonical_order)
        out.append((shas[canonical], sorted(shas[x] for x in members)))
    return out, sha_of


def panel_groups(gene_sets, n_obs, threshold='0.99'):
    """section -> panel id ('gp-' + canonical sha256[:12]) by TERRA's complete-linkage rule."""
    clusters, sha_of = _panel_clusters(gene_sets, n_obs, threshold)
    panel_of_sha = {}
    for canonical, members in clusters:
        for sha in members:
            panel_of_sha[sha] = 'gp-' + canonical[:12]
    return OrderedDict((s, panel_of_sha[sha_of[s]]) for s in sorted(gene_sets, key=natural_key))


def size_bin(n_genes, edges):
    if is_nan(n_genes):
        return 'unknown'
    lo = 0
    for edge in edges:
        if n_genes <= edge:
            return f'({lo},{edge}]'
        lo = edge
    return f'({lo},inf)'


def assign_groups(secs, args):
    """Panel ids, peer groups, dataset units (with their unit panels) and size bins of the sections in `secs`
    (readable sections with cells > 0)."""
    gene_sets = OrderedDict((s['section'], s['_gene_set']) for s in secs)
    n_obs = {s['section']: int(s['n_obs']) if not is_nan(s['n_obs']) else 0 for s in secs}
    panel = panel_groups(gene_sets, n_obs, args.jaccard)
    sha_panel = {}
    for s in secs:
        s['panel_id'] = panel[s['section']]
        s['_assay'] = group_value(s['assay'])
        s['peer_group'] = f"{s['_assay']}|{s['panel_id']}"
        s['size_bin'] = size_bin(s['vocab_panel_genes'], args.size_bin_edges)
        sha_panel[sha256_text('\n'.join(sorted(s['_gene_set'])))] = s['panel_id']
    by_da = OrderedDict()
    for s in secs:
        by_da.setdefault((s['dataset_id'], s['_assay']), []).append(s)
    units = OrderedDict()
    for (dataset_id, assay), members in by_da.items():
        clusters, sha_of = _panel_clusters(OrderedDict((s['section'], s['_gene_set']) for s in members),
                                           {s['section']: n_obs[s['section']] for s in members}, args.unit_jaccard)
        cluster_of_sha = {}
        for canonical, shas in clusters:
            for sha in shas:
                cluster_of_sha[sha] = canonical
        for s in members:
            canonical = cluster_of_sha[sha_of[s['section']]]
            unit_panel = sha_panel[canonical]
            uid = f'{dataset_id}|{assay}|{unit_panel}'
            s['dataset_unit'] = uid
            unit = units.setdefault(uid, OrderedDict([('unit', uid), ('dataset_id', dataset_id), ('assay', assay),
                                                      ('unit_panel', unit_panel), ('sections', [])]))
            unit['sections'].append(s)
    for unit in units.values():
        unit['sections'].sort(key=lambda s: natural_key(s['section']))
        panels = sorted({s['panel_id'] for s in unit['sections']})
        unit['panel_ids'] = ','.join(panels)
        sizes = _finite(s['vocab_panel_genes'] for s in unit['sections'])
        unit['size_bin'] = size_bin(float(np.median(sizes)), args.size_bin_edges) if sizes else 'unknown'
        unit['peer_group'] = f"{unit['assay']}|{unit['unit_panel']}"
        unit['bin_group'] = f"{unit['assay']}|{unit['size_bin']}"
        if len(panels) > 1:
            for s in unit['sections']:
                s['_notes'].append('unit_panel_merged')
    return units


# ----------------------------------------------------------------------------------- decide: robust statistics
METRIC_SPECS = OrderedDict([
    ('tx_median', {'direction': 'low', 'scale': 'ln', 'floor': 'log_mad_floor', 'criterion': ('ratio', 'ratio_low')}),
    ('genes_median', {'direction': 'low', 'scale': 'ln', 'floor': 'log_mad_floor',
                      'criterion': ('ratio', 'ratio_low')}),
    ('floor_share', {'direction': 'high', 'scale': 'linear', 'floor': 'share_mad_floor',
                     'criterion': ('diff', 'floor_share_min_diff')}),
    ('dead_area_share', {'direction': 'high', 'scale': 'linear', 'floor': 'share_mad_floor',
                         'criterion': ('diff', 'dead_share_min_diff')}),
    ('neg_control_share', {'direction': 'high', 'scale': 'linear', 'floor': 'control_mad_floor',
                           'criterion': ('diff', 'control_min_diff')}),
    ('top1_share', {'direction': 'high', 'scale': 'linear', 'floor': 'top1_mad_floor',
                    'criterion': ('diff', 'top1_min_diff')}),
    ('spacing', {'direction': 'high', 'scale': 'ln', 'floor': 'spacing_mad_floor',
                 'criterion': ('ratio', 'spacing_ratio')}),
])
METRIC_COLUMNS = tuple(f'{m}_{k}' for m in METRIC_SPECS for k in ('basis', 'n_peers', 'peer_median', 'z', 'flag'))


def _option(args, value):
    return float(getattr(args, value)) if isinstance(value, str) else float(value)


def _on_scale(values, scale):
    a = np.asarray(values, dtype=np.float64)
    return np.log(np.maximum(a, 1e-9)) if scale == 'ln' else a


def robust_flags(value, peers, spec, args):
    """Robust z of `value` against `peers` on the metric's scale, z = (v - m) / max(1.4826 MAD, floor), and the flag
    ('low' / 'high' when |z| >= --z_low in the metric's direction and the practical criterion holds; else '')."""
    p = np.asarray([float(v) for v in peers if not is_nan(v)], dtype=np.float64)
    out = {'z': float('nan'), 'peer_median': float('nan'), 'flag': '', 'n_peers': int(len(p))}
    if is_nan(value) or len(p) == 0:
        return out
    q = _on_scale(p, spec['scale'])
    m = float(np.median(q))
    sd = max(1.4826 * float(np.median(np.abs(q - m))), _option(args, spec['floor']))
    v = float(_on_scale([float(value)], spec['scale'])[0])
    z = (v - m) / sd if sd > 0 else float('nan')
    pm = math.exp(m) if spec['scale'] == 'ln' else m
    kind, criterion = spec['criterion']
    c = _option(args, criterion)
    flag = ''
    if spec['direction'] == 'low':
        practical = value <= c * pm if kind == 'ratio' else value <= m - c
        if z <= -float(args.z_low) and practical:
            flag = 'low'
    else:
        practical = value >= c * pm if kind == 'ratio' else value >= m + c
        if z >= float(args.z_low) and practical:
            flag = 'high'
    out.update(z=z, peer_median=pm, flag=flag)
    return out


def profile_gate(r, peer_rs, args):
    """(threshold, passed): threshold = median - max(--profile_mad_factor x 1.4826 MAD, --profile_min_drop) over at
    least 3 finite peer values (else NaN); passed only if r and the threshold are finite and r >= threshold."""
    p = np.asarray(_finite(peer_rs), dtype=np.float64)
    if len(p) < 3:
        return float('nan'), False
    med = float(np.median(p))
    mad = float(np.median(np.abs(p - med)))
    threshold = med - max(float(args.profile_mad_factor) * 1.4826 * mad, float(args.profile_min_drop))
    passed = (not is_nan(r)) and float(r) >= threshold
    return threshold, passed


def _set_metric(s, metric, basis, res):
    """The metric columns of a section; basis '' (no value) and 'none' (too few peers) carry no statistics."""
    has = basis not in ('', 'none')
    s[f'{metric}_basis'] = basis
    s[f'{metric}_n_peers'] = int(res.get('n_peers', 0)) if has else 0
    s[f'{metric}_peer_median'] = res.get('peer_median', float('nan')) if has else float('nan')
    s[f'{metric}_z'] = res.get('z', float('nan')) if has else float('nan')
    s[f'{metric}_flag'] = res.get('flag', '') if has else ''


def section_flags(secs, units, args):
    """Per section and metric: the basis (dataset, panel, bin or none), its peers and the flag (A.4.4)."""
    by_panel, by_bin = OrderedDict(), OrderedDict()
    for s in secs:
        by_panel.setdefault(s['peer_group'], []).append(s)
        by_bin.setdefault(f"{s['_assay']}|{s['size_bin']}", []).append(s)
    unit_of = {s['section']: s['dataset_unit'] for s in secs}
    for s in secs:
        unit = units[s['dataset_unit']]['sections']
        s['_peers'] = {}
        for metric, spec in METRIC_SPECS.items():
            value = s.get(metric)
            if is_nan(value):
                _set_metric(s, metric, '', {'n_peers': 0})
                s['_peers'][metric] = []
                continue
            chosen, peers = '', []
            dataset = [p for p in unit if p is not s and not is_nan(p.get(metric))]
            if len(dataset) >= int(args.min_unit_sections) - 1:
                chosen, peers = 'dataset', dataset
            else:
                panel = [p for p in by_panel[s['peer_group']] if unit_of[p['section']] != s['dataset_unit']
                         and not is_nan(p.get(metric))]
                if len(panel) >= int(args.min_group_sections):
                    chosen, peers = 'panel', panel
                else:
                    group = by_bin[f"{s['_assay']}|{s['size_bin']}"]
                    in_bin = [p for p in group
                              if unit_of[p['section']] != s['dataset_unit'] and not is_nan(p.get(metric))]
                    if len(in_bin) >= int(args.min_group_sections):
                        chosen, peers = 'bin', in_bin
            if not chosen:
                s['_notes'].append(f'no_peers:{metric}')
                _set_metric(s, metric, 'none', {'n_peers': 0})
                s['_peers'][metric] = []
                continue
            res = robust_flags(value, [p[metric] for p in peers], spec, args)
            _set_metric(s, metric, chosen, res)
            s['_peers'][metric] = peers


def unit_flags(units, args):
    """Unit level (depth family): the unit's median against the other units of its peer group, else its bin
    group (at least --min_peer_units)."""
    for unit in units.values():
        for metric in DEPTH_FAMILY:
            vals = _finite(s.get(metric) for s in unit['sections'])
            unit[metric] = float(np.median(vals)) if vals else float('nan')
    by_peer, by_bin = OrderedDict(), OrderedDict()
    for unit in units.values():
        by_peer.setdefault(unit['peer_group'], []).append(unit)
        by_bin.setdefault(unit['bin_group'], []).append(unit)
    for unit in units.values():
        for metric in DEPTH_FAMILY:
            value = unit[metric]
            basis, peers = '', []
            if not is_nan(value):
                cand = [u for u in by_peer[unit['peer_group']] if u is not unit and not is_nan(u[metric])]
                if len(cand) >= int(args.min_peer_units):
                    basis, peers = 'panel', cand
                else:
                    cand = [u for u in by_bin[unit['bin_group']] if u is not unit and not is_nan(u[metric])]
                    if len(cand) >= int(args.min_peer_units):
                        basis, peers = 'bin', cand
                    else:
                        basis = 'none'
            res = (robust_flags(value, [u[metric] for u in peers], METRIC_SPECS[metric], args) if peers
                   else {'n_peers': 0, 'peer_median': float('nan'), 'z': float('nan'), 'flag': ''})
            unit[f'{metric}_basis'] = basis
            unit[f'{metric}_n_peers'] = res['n_peers']
            unit[f'{metric}_peer_median'] = res['peer_median']
            unit[f'{metric}_z'] = res['z']
            unit[f'{metric}_flag'] = res['flag']


def _totals_on(s, genes):
    ids = s['_gene_ids']
    if not len(genes):
        return np.zeros(0)
    idx = np.searchsorted(ids, genes)
    idx = np.minimum(idx, max(len(ids) - 1, 0))
    out = np.where(ids[idx] == genes, s['_gene_totals'][idx], 0.0) if len(ids) else np.zeros(len(genes))
    return np.asarray(out, dtype=np.float64)


def _pearson(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if len(a) < 2 or np.all(a == a[0]) or np.all(b == b[0]):
        return float('nan')
    with np.errstate(all='ignore'):
        return float(np.corrcoef(a, b)[0, 1])


def unit_profiles(units, args):
    """profile_r, profile_threshold, gene_dropouts and dropout_genes of every section (A.4.4)."""
    for unit in units.values():
        members = unit['sections']
        for s in members:
            s['profile_r'] = float('nan')
            s['profile_threshold'] = float('nan')
            s['gene_dropouts'] = float('nan')
            s['dropout_genes'] = ''
            s['_n_G'] = 0
        if len(members) < 3:
            continue
        G = sorted(frozenset.intersection(*[s['_gene_set'] for s in members]))
        for s in members:
            s['_n_G'] = len(G)
        if not G:
            continue
        genes = np.asarray(G, dtype='U')
        M = np.vstack([_totals_on(s, genes) for s in members])
        sums = M.sum(axis=1, keepdims=True)
        with np.errstate(all='ignore'):
            cpm = np.where(sums > 0, 1e6 * M / np.where(sums > 0, sums, 1.0), np.nan)
        lc = np.log1p(cpm)
        n = len(members)
        for i, s in enumerate(members):
            others = [j for j in range(n) if j != i]
            P = cpm[others]
            if np.isnan(cpm[i]).any() or np.isnan(P).any():
                continue
            med = np.median(P, axis=0)
            sel = med >= float(args.profile_min_cpm)
            if int(sel.sum()) >= 10:
                s['profile_r'] = _pearson(lc[i, sel], np.median(lc[others][:, sel], axis=0))
            if n >= 5:
                det = (P > 0).mean(axis=0)
                drop = (det >= float(args.dropout_min_detected)) & (med >= float(args.dropout_min_cpm)) & (
                    cpm[i] < float(args.dropout_factor) * med)
                s['gene_dropouts'] = int(drop.sum())
                idx = np.flatnonzero(drop)
                idx = sorted(idx.tolist(), key=lambda k: (-med[k], G[k]))[:5]
                s['dropout_genes'] = ','.join(G[k] for k in idx)
        for i, s in enumerate(members):
            threshold, _ = profile_gate(s['profile_r'], [m['profile_r'] for j, m in enumerate(members) if j != i], args)
            s['profile_threshold'] = threshold


def peer_values(secs, units, args):
    """peer_chance_rate, density_ratio, area_ratio, condition_share and top1_peer_share (A.4.4)."""
    by_panel = OrderedDict()
    for s in secs:
        by_panel.setdefault(s['peer_group'], []).append(s)
    for s in secs:
        unit = units[s['dataset_unit']]['sections']
        others = [p for p in unit if p is not s]
        rates = _finite(p['chance_rate'] for p in others)
        if len(rates) < 2:
            rates = _finite(p['chance_rate'] for p in by_panel[s['peer_group']] if p is not s)
        s['peer_chance_rate'] = float(np.median(rates)) if len(rates) >= 2 else float('nan')
        same_area = [p for p in others if p['area_column'] == s['area_column'] and s['area_column']]
        dens = _finite(p['tx_per_area'] for p in same_area)
        area = _finite(p['area_median'] for p in same_area)
        s['density_ratio'] = (_ratio(s['tx_per_area'], np.median(dens)) if len(dens) >= 4 and not is_nan(
            s['tx_per_area']) else float('nan'))
        s['area_ratio'] = (_ratio(s['area_median'], np.median(area)) if len(area) >= 4 and not is_nan(
            s['area_median']) else float('nan'))
        cond = group_value(s['condition'])
        s['_condition_k'] = sum(1 for p in unit if group_value(p['condition']) == cond)
        s['_condition_n'] = len(unit)
        s['condition_share'] = s['_condition_k'] / len(unit) if unit else float('nan')
        shares = []
        gene = s['_top_gene']
        if gene and s.get('top1_share_basis') in ('dataset', 'panel', 'bin'):
            for p in s['_peers'].get('top1_share', []):
                if gene in p['_gene_set'] and p['_gene_sum'] > 0:
                    shares.append(float(_totals_on(p, np.asarray([gene], dtype='U'))[0]) / p['_gene_sum'])
        s['top1_peer_share'] = float(np.median(shares)) if shares else float('nan')
        s['_top1_peer_n'] = len(shares)          # the top1_share peers that measure the gene (for the report)


def recompute_dead_area(s, args):
    """dead_area_share of a section: the worst file's FOV statistic (>= --fov_min_fovs evaluated FOVs), else its
    tile statistic (>= --dead_min_tiles evaluated tiles), else NaN (note few_tiles); reference: the section's
    pooled tx_median."""
    ref = s['tx_median']
    best, source, few = float('nan'), '', False
    for row, block in s['_files']:
        fov = dead_area(block['fov_cells'], block['fov_median_tx'], ref, int(args.tile_min_cells),
                        float(args.dead_tile_factor), int(args.fov_min_fovs), int(args.dead_min_dead))
        if not is_nan(fov[0]):
            stat = (fov[0], 'fov', fov[1], fov[2])
        else:
            tile = dead_area(block['tile_cells'], block['tile_median_tx'], ref, int(args.tile_min_cells),
                             float(args.dead_tile_factor), int(args.dead_min_tiles), int(args.dead_min_dead))
            stat = (tile[0], 'tile' if not is_nan(tile[0]) else '', tile[1], tile[2])
            if is_nan(tile[0]) and (row['coordinates'] == 'ok' or len(block['fov_cells'])):
                few = True
        row['_dead'] = stat
        if not is_nan(stat[0]) and (is_nan(best) or stat[0] > best):
            best, source = stat[0], stat[1]
    s['dead_area_share'] = best
    s['dead_area_source'] = source
    if is_nan(best) and few:
        s['_notes'].append('few_tiles')


# ---------------------------------------------------------------------------------------------- decide: rules
ALIGN_TAGS = ('obs_misaligned', 'provider_count_mismatch')       # FIX_SPEC R2, in reason order
ALIGN_METRICS = OrderedDict([('provider_exceed', 'provider_exceed_share'), ('provider_spearman', 'provider_spearman'),
                             ('n_genes_below', 'n_genes_below_share'), ('original_id', 'original_id_match_share')])
ALIGN_COMPONENTS = {'obs_misaligned': tuple(ALIGN_METRICS),
                    'provider_count_mismatch': ('provider_exceed', 'provider_spearman')}


def align_parts(s, args):
    """The obs-alignment parts of a section by tag (A.4.6; FIX_SPEC R2): OrderedDict tag -> [(component, text)].
    The parts and thresholds are those of obs_misaligned. When original_id_match_share == 1 the X rows provably line
    up with the provider's cell table (Xenium silver is built positionally, extract_utils.py:84), so the provider
    parts (provider_exceed, provider_spearman) form provider_count_mismatch; otherwise every part is obs_misaligned.
    n_genes_below and original_id always stay obs_misaligned; a section can carry both tags."""
    a = float(args.align_review_share)
    provider, other = [], []
    v = s['provider_exceed_share']
    if not is_nan(v) and v > a:
        provider.append(('provider_exceed', f'provider_exceed={g6(v)}'))
    v = s['provider_spearman']
    if not is_nan(v) and v < float(args.align_min_spearman):
        provider.append(('provider_spearman', f'provider_spearman={g6(v)}'))
    v = s['n_genes_below_share']
    if not is_nan(v) and v > a:
        other.append(('n_genes_below', f'n_genes_below={g6(v)}'))
    om = s['original_id_match_share']
    if not is_nan(om) and 0 < om < 1 - a:
        other.append(('original_id', f'original_id={g6(om)}'))
    out = OrderedDict()
    if not is_nan(om) and float(om) == 1.0:
        if other:
            out['obs_misaligned'] = other
        if provider:
            out['provider_count_mismatch'] = provider
    elif provider or other:
        out['obs_misaligned'] = provider + other
    return out


def align_dataset_step(secs, review, args):
    """FIX_SPEC R2, after rule_pass of every section and before the provisional decisions: obs_misaligned and
    provider_count_mismatch judged within the dataset (dataset_id, all splits). Members of D: the readable sections
    (`secs`) with at least one of the four alignment metrics finite; n(D) members, k_T(D) of them carry parts of tag
    T. Section-specific iff n(D) >= 2 and k_T(D) / n(D) < --align_dataset_share: the review tag T:<parts>, put
    where rule_pass held its place (s['_align_at'] in review[section]). n(D) < 2: the note T_no_siblings:<parts>.
    Otherwise (dataset-wide; a tie counts as dataset-wide): the note T_dataset_wide:<parts>. Every section of `secs`
    gets s['_align_member'] (evaluable) and s['_align_n'] (n(D) of its dataset), for the report. Returns the
    information lines of the dataset-wide and no-siblings groups (one per dataset and tag)."""
    share = float(args.align_dataset_share)
    members = OrderedDict()
    for s in sorted(secs, key=lambda x: natural_key(x['section'])):
        s['_align_member'] = any(not is_nan(s.get(col)) for col in ALIGN_METRICS.values())
        if s['_align_member']:
            members.setdefault(s['dataset_id'], []).append(s)
    for s in secs:
        s['_align_n'] = len(members.get(s['dataset_id'], ()))
    kind_of, lines = {}, []
    for dataset_id in sorted(members, key=natural_key):
        mem = members[dataset_id]
        n = len(mem)
        for tag in ALIGN_TAGS:
            carriers = [s for s in mem if tag in (s.get('_align') or {})]
            k = len(carriers)
            if not k:
                continue
            kind = 'section' if n >= 2 and k / n < share else 'no_siblings' if n < 2 else 'dataset_wide'
            for s in carriers:
                kind_of[(s['section'], tag)] = kind
            if kind == 'section':
                continue
            components = []
            for comp in ALIGN_COMPONENTS[tag]:
                col = ALIGN_METRICS[comp]
                vals = _finite(s.get(col) for s in mem)
                components.append(OrderedDict([
                    ('component', comp), ('column', col),
                    ('violating', sum(1 for s in carriers if any(c == comp for c, _ in s['_align'][tag]))),
                    ('min', min(vals) if vals else float('nan')), ('max', max(vals) if vals else float('nan'))]))
            lines.append(OrderedDict([
                ('dataset_id', dataset_id), ('tag', tag), ('kind', kind), ('k', k), ('n', n),
                ('sections', [s['section'] for s in carriers]),
                ('train_sections', [s['section'] for s in carriers if s['split'] == 'train']),
                ('train_cells', int(sum(float(s['cells']) for s in carriers if s['split'] == 'train'))),
                ('components', components)]))
    for s in secs:
        tags = []
        for tag, parts in (s.get('_align') or {}).items():
            text = ','.join(t for _, t in parts)
            kind = kind_of[(s['section'], tag)]
            if kind == 'section':
                tags.append(f'{tag}:{text}')
            else:
                s['_notes'].append(f'{tag}_{kind}:{text}')
        at = s.get('_align_at', len(review[s['section']]))
        review[s['section']][at:at] = tags
    return lines


def _spacing_peer_area_ratio(s):
    """(area_median / median area_median of the section's spacing peers with the same area column, n of those
    peers); (NaN, 0) when unknown (FIX_SPEC R4: the area ratio to the peers where known)."""
    col = s.get('area_column')
    if not col or is_nan(s.get('area_median')):
        return float('nan'), 0
    vals = _finite(p.get('area_median') for p in (s.get('_peers') or {}).get('spacing', [])
                   if p.get('area_column') == col)
    if not vals:
        return float('nan'), 0
    return _ratio(s['area_median'], float(np.median(vals))), len(vals)


def information_lines(secs, units):
    """The per-dataset lines of FIX_SPEC R1, R3 and R4 for the report's information section (no decision):
    gene_dropouts (the sections with the note gene_dropouts:<n>, per dataset unit), top_gene_vs (the top1_share flags
    on the panel or bin basis, per dataset_id) and cell_loss_vs (the spacing flags on the panel or bin basis, per
    dataset_id, with the area ratio to the spacing peers where known)."""
    ordered = sorted(secs, key=lambda x: natural_key(x['section']))
    drop = OrderedDict()
    for s in ordered:
        if s.get('_dropout_note'):
            drop.setdefault(s['dataset_unit'], []).append(OrderedDict([
                ('section', s['section']), ('split', s['split']), ('cells', int(s['cells'])),
                ('gene_dropouts', int(s['gene_dropouts'])),
                ('dropout_genes', [g for g in str(s.get('dropout_genes') or '').split(',') if g])]))
    gene_dropouts = [OrderedDict([('unit', u), ('dataset_id', units[u]['dataset_id']), ('sections', rows)])
                     for u, rows in sorted(drop.items(), key=lambda kv: natural_key(kv[0]))]

    def per_dataset(metric, entry):
        by = OrderedDict()
        for s in ordered:
            if s.get(f'{metric}_flag') and s.get(f'{metric}_basis') in ('panel', 'bin'):
                by.setdefault(s['dataset_id'], []).append(entry(s))
        return by
    top = per_dataset('top1_share', lambda s: OrderedDict([
        ('section', s['section']), ('split', s['split']), ('cells', int(s['cells'])), ('basis', s['top1_share_basis']),
        ('gene', s['_top_gene']), ('symbol', (s.get('_symbols') or {}).get(s['_top_gene'], '')),
        ('share', s['top1_share']), ('top1_peer_share', s['top1_peer_share']),
        ('top1_peer_n', s.get('_top1_peer_n', 0)), ('n_peers', s['top1_share_n_peers']),
        ('peer_median', s['top1_share_peer_median'])]))

    def loss_entry(s):
        ratio, n_area = _spacing_peer_area_ratio(s)
        return OrderedDict([
            ('section', s['section']), ('split', s['split']), ('cells', int(s['cells'])), ('basis', s['spacing_basis']),
            ('ratio', _ratio(s['spacing'], s['spacing_peer_median'])), ('spacing', s['spacing']),
            ('n_peers', s['spacing_n_peers']), ('peer_median', s['spacing_peer_median']),
            ('area_column', s.get('area_column') or ''), ('area_ratio_to_peers', ratio), ('area_peers', n_area)])
    loss = per_dataset('spacing', loss_entry)

    def lines(by, value):
        out = []
        for dataset_id, rows in by.items():
            vals = _finite(r[value] for r in rows)
            out.append(OrderedDict([
                ('dataset_id', dataset_id), ('bases', sorted({r['basis'] for r in rows})),
                ('sections', rows), ('train_cells', sum(r['cells'] for r in rows if r['split'] == 'train')),
                (f'{value}_min', min(vals) if vals else float('nan')),
                (f'{value}_max', max(vals) if vals else float('nan'))]))
        return out
    return OrderedDict([('gene_dropouts', gene_dropouts), ('top_gene_vs', lines(top, 'share')),
                        ('cell_loss_vs', lines(loss, 'ratio'))])


def _partners(items, limit=3):
    items = list(items)
    text = ','.join(items[:limit])
    if len(items) > limit:
        text += f',+{len(items) - limit}'
    return text


def depth_rule(s, units, args):
    """(exclude tags, review tags) of the depth family (A.4.6, the depth rule)."""
    excl, review = [], []
    D = [m for m in DEPTH_FAMILY if s.get(f'{m}_basis') == 'dataset' and s.get(f'{m}_flag')]
    if any(m in D for m in ('tx_median', 'genes_median')):
        gates = []
        r, thr = s['profile_r'], s['profile_threshold']
        if is_nan(r) or is_nan(thr) or r < thr:
            gates.append(f'profile_differs:{g6(r)}')
        k, n = s['_condition_k'], s['_condition_n']
        if n and k / n < float(args.condition_min_share):
            gates.append(f"condition_minority:{group_value(s['condition'])}:{k}/{n}")
        dr, ar = s['density_ratio'], s['area_ratio']
        if (not is_nan(dr) and dr >= float(args.density_keep_ratio)) or (
                not is_nan(ar) and ar <= float(args.area_small_ratio)):
            gates.append(f'cell_size_or_segmentation:density={g6(dr)},area={g6(ar)}')
        members = units[s['dataset_unit']]['sections']
        low = [p for p in members if any(p.get(f'{m}_basis') == 'dataset' and p.get(f'{m}_flag') == 'low'
                                         for m in ('tx_median', 'genes_median'))]
        n_unit = len(members)
        cells_unit = sum(float(p['cells']) for p in members)
        cells_low = sum(float(p['cells']) for p in low)
        if n_unit and (len(low) / n_unit > float(args.unit_mass_share) or (
                cells_unit > 0 and cells_low / cells_unit > float(args.unit_mass_share))):
            gates.append(f'unit_bimodal:{len(low)}/{n_unit}')
        if gates:
            review.append(f"low_dataset:{','.join(D)}")
            review.extend(gates)
        else:
            excl.append(f"outlier_dataset:{','.join(D)}")
    elif D == ['floor_share']:
        review.append('low_dataset:floor_share')
    for basis in ('panel', 'bin'):
        flagged = [m for m in DEPTH_FAMILY if s.get(f'{m}_basis') == basis and s.get(f'{m}_flag')]
        if flagged:
            review.append(f"low_vs_{basis}:{','.join(flagged)}")
    unit = units[s['dataset_unit']]
    for basis in ('panel', 'bin'):
        flagged = [m for m in DEPTH_FAMILY if unit.get(f'{m}_basis') == basis and unit.get(f'{m}_flag')]
        if flagged:
            review.append(f"dataset_low_vs_{basis}:{','.join(flagged)}")
    return excl, review


def floor_share_rule(s, args):
    """FIX_SPEC N1, the absolute floor-share exclusion: 'floor_share_absolute:<g6>' when --floor_share_exclude is set
    and the section's finite floor_share reaches it (an exclude tag for a training section, a note for a held-out
    one), else ''. `none` disables the rule; so does a value above 1 (a share never reaches it)."""
    threshold, fs = args.floor_share_exclude, s.get('floor_share')
    if threshold is None or is_nan(fs) or float(fs) < float(threshold):
        return ''
    return f'floor_share_absolute:{g6(fs)}'


def rule_pass(s, units, audit_entry, args):
    """Every tag of a readable section except the duplicate and sharing tags and the obs-alignment tags: (exclude
    tags, review tags), and notes added to s['_notes'] (A.4.6). The alignment parts go to s['_align'] (and their
    place in the review list to s['_align_at']) for align_dataset_step (FIX_SPEC R2)."""
    excl, review = [], []
    notes = s['_notes']
    audit_tags = list(audit_entry['tags']) if audit_entry else []
    if 'audit_overlay' in audit_tags:
        excl.append('audit_overlay')
    sh = s['_shares']
    if not is_nan(sh['nonfinite']) and sh['nonfinite'] >= float(args.coord_defect_share):
        excl.append(f"coordinates_nonfinite:{g6(sh['nonfinite'])}")
    if not is_nan(sh['zero']) and sh['zero'] >= float(args.coord_defect_share):
        excl.append(f"coordinates_zero:{g6(sh['zero'])}")
    if s['degenerate'] is True:
        excl.append('coordinates_degenerate')
    dup_share = _ratio(s['hash_repeats_same_xy'], s['hash_eligible']) if not is_nan(s['hash_eligible']) else float(
        'nan')
    s['_dup_share'] = dup_share
    if not is_nan(dup_share) and dup_share >= float(args.dup_rows_exclude):
        excl.append(f'duplicate_rows:{g6(dup_share)}')
    d_excl, d_review = depth_rule(s, units, args)
    excl.extend(d_excl)
    review.extend(d_review)
    tag = floor_share_rule(s, args)
    if tag:                                   # FIX_SPEC N1: excluded in training, a note when held out
        (excl if s['split'] == 'train' else notes).append(tag)
    if s.get('dead_area_share_flag'):
        review.append(f"dead_area:{s['dead_area_source']}:{g6(s['dead_area_share'])}")
    if s.get('neg_control_share_flag'):
        review.append(f"control_high:{g6(s['neg_control_share'])}")
    if s.get('top1_share_flag'):              # FIX_SPEC R3: a review tag only within the dataset unit
        text = f"{s['_top_gene']}:{g6(s['top1_share'])}"
        if s.get('top1_share_basis') == 'dataset':
            review.append(f'top_gene:{text}')
        else:
            notes.append(f"top_gene_vs_{s.get('top1_share_basis')}:{text}")
    if s.get('spacing_flag'):                 # FIX_SPEC R4: likewise
        text = g6(_ratio(s['spacing'], s['spacing_peer_median']))
        if s.get('spacing_basis') == 'dataset':
            review.append(f'cell_loss:{text}')
        else:
            notes.append(f"cell_loss_vs_{s.get('spacing_basis')}:{text}")
    n_drop = s.get('gene_dropouts')
    s['_dropout_note'] = False
    if not is_nan(n_drop):
        need = max(1, min(int(args.dropout_min_genes), math.ceil(float(args.dropout_min_share) * s['_n_G'])))
        if n_drop >= need:                    # FIX_SPEC R1: information only
            notes.append(f'gene_dropouts:{int(n_drop)}')
            s['_dropout_note'] = True
    rate, peer = s['chance_rate'], s['peer_chance_rate']
    if not is_nan(rate) and not is_nan(peer) and rate >= float(args.within_copies_min) and rate >= float(
            args.within_copies_factor) * peer:
        review.append(f'within_section_copies:{g6(rate)}')
    if not is_nan(dup_share) and float(args.dup_rows_review) <= dup_share < float(args.dup_rows_exclude):
        review.append(f'duplicate_rows:{g6(dup_share)}')
    share = s['x_noninteger_share']
    if not is_nan(share) and share >= float(args.noninteger_review):
        review.append(f'x_noninteger:{g6(share)}')
    elif not is_nan(s['x_noninteger']) and s['x_noninteger'] > 0:
        notes.append(f"x_noninteger:{int(s['x_noninteger'])}")
    parts = [f'{name}={int(s[col])}' for name, col in (('negative', 'x_negative'), ('nonfinite', 'x_nonfinite'))
             if not is_nan(s[col]) and s[col] > 0]
    if parts:
        review.append('x_values:' + ','.join(parts))
    s['_align'] = align_parts(s, args)        # FIX_SPEC R2: tagged or noted by align_dataset_step
    s['_align_at'] = len(review)
    om = s['original_id_match_share']
    if not is_nan(om) and om == 0:
        notes.append('obs_index_not_original_cell_id')
    parts = []
    for name in ('nonfinite', 'zero'):
        v = sh[name]
        if not is_nan(v) and 0 < v < float(args.coord_defect_share):
            parts.append(f'{name}={g6(v)}')
    if not is_nan(sh['duplicated']) and sh['duplicated'] >= float(args.coord_dup_review):
        parts.append(f"duplicated={g6(sh['duplicated'])}")
    if parts:
        review.append('coordinates_partial:' + ','.join(parts))
    if s['coordinates'] in ('missing', 'unsupported'):
        review.append(f"coordinates_{s['coordinates']}")
    review.extend(t for t in audit_tags if t != 'audit_overlay')
    if s['section_source'] != 'cell_id':
        review.append(f"section_id_fallback:{s['section_source']}")
    if audit_entry:
        notes.extend(audit_entry['notes'])
    return excl, review


# ---------------------------------------------------------------------------------------- decide: duplicates
def hash_join(secs, args):
    """Shared cells of every pair of sections from their pooled hash multisets (A.4.7(1)): ({(i, j): shared},
    hash_common_cells per section index). `secs` in natural order; i < j."""
    S = len(secs)
    lengths = [len(s['_hashes']) for s in secs]
    total = int(sum(lengths))
    common = np.zeros(S, dtype=np.int64)
    if total == 0:
        return {}, common
    hashes = np.concatenate([s['_hashes'] for s in secs])
    codes = np.repeat(np.arange(S, dtype=np.int32), lengths)
    mult = np.concatenate([s['_hash_mult'] for s in secs]).astype(np.int64)
    order = np.argsort(hashes)
    hashes = hashes[order]
    codes = codes[order]
    mult = mult[order]
    del order
    brk = np.ones(total, dtype=bool)
    brk[1:] = hashes[1:] != hashes[:-1]
    del hashes
    starts = np.flatnonzero(brk)
    del brk
    runs = np.diff(np.append(starts, total))
    limit = int(args.max_sections_per_hash)
    big = runs > limit
    if big.any():
        entries = np.repeat(big, runs)
        common += np.bincount(codes[entries], weights=mult[entries], minlength=S).astype(np.int64)
        del entries
    pair_codes, weights = [], []
    for k in range(2, limit + 1):
        sel = runs == k
        if not sel.any():
            continue
        idx = starts[sel][:, None] + np.arange(k)[None, :]
        C = codes[idx].astype(np.int64)
        Mu = mult[idx]
        for i in range(k):
            for j in range(i + 1, k):
                a = np.minimum(C[:, i], C[:, j])
                b = np.maximum(C[:, i], C[:, j])
                pair_codes.append(a * S + b)
                weights.append(np.minimum(Mu[:, i], Mu[:, j]))
    shared = {}
    if pair_codes:
        pc = np.concatenate(pair_codes)
        w = np.concatenate(weights)
        u, inv = np.unique(pc, return_inverse=True)
        tot = np.bincount(inv.reshape(-1), weights=w, minlength=len(u)).astype(np.int64)
        for code, n in zip(u.tolist(), tot.tolist()):
            shared[(code // S, code % S)] = int(n)
    return shared, common


def pair_rows(secs, shared, args):
    """Every pair with shared >= --pair_min_cells, with shares, the capped chance expectation and beyond_chance."""
    out = []
    for (i, j), n in sorted(shared.items()):
        if n < int(args.pair_min_cells):
            continue
        a, b = secs[i], secs[j]
        ea, eb = float(a['hash_eligible']), float(b['hash_eligible'])

        def capped(s):
            rate = 0.0 if is_nan(s['chance_rate']) else float(s['chance_rate'])
            peer = s.get('peer_chance_rate')
            return min(rate, float(peer)) if not is_nan(peer) else rate
        expected = capped(a) * eb + capped(b) * ea
        out.append(OrderedDict([
            ('section_a', a['section']), ('section_b', b['section']), ('split_a', a['split']),
            ('split_b', b['split']), ('cells_a', int(a['cells'])), ('cells_b', int(b['cells'])),
            ('eligible_a', int(ea)), ('eligible_b', int(eb)), ('shared', int(n)),
            ('share_a', _ratio(n, ea)), ('share_b', _ratio(n, eb)), ('share_cells_a', _ratio(n, a['cells'])),
            ('share_cells_b', _ratio(n, b['cells'])), ('expected_chance', expected),
            ('beyond_chance', bool(n >= float(args.dup_chance_factor) * expected)), ('relation', '')]))
    return out


def duplicate_pass(pairs, sections, fixed, args):
    """The duplicate pass and the sharing review (A.4.7(4)-(6)). `pairs`: pair_rows(); `sections`: section ->
    {'split', 'cells', 'hash_eligible', 'excluded'} (excluded: by a rule exclude tag); `fixed`: section -> 'keep' /
    'exclude' (manual decisions: excludes count as excluded, keeps are never excluded). Only a training section is
    ever gone: a held-out section with an exclude tag still protects nothing, so its training copy is excluded
    (decide-rules-1). Returns {'excluded': {section: partner}, 'blocked': {section: partner}, 'tags': {section:
    [review tags]}, 'notes': {section: [notes]}, 'relations': [relation per pair], 'gone': {the sections gone at the
    end: rule-excluded training sections not kept by hand, manual excludes and the copies excluded here}}."""
    fixed = fixed or {}
    gone = {s for s, info in sections.items()
            if info['split'] == 'train' and info.get('excluded') and fixed.get(s) != 'keep'}
    gone |= {s for s, d in fixed.items() if d == 'exclude'}
    excluded, blocked = OrderedDict(), OrderedDict()
    tags = {s: [] for s in sections}
    notes = {s: [] for s in sections}
    few_named = {s: set() for s in sections}
    nat = {s: natural_key(s) for s in sections}
    work = [p for p in pairs if p['beyond_chance'] and p['shared'] >= int(args.dup_min_cells)]
    work.sort(key=lambda p: (-max(p['share_a'], p['share_b']), -p['shared'], nat[p['section_a']],
                             nat[p['section_b']]))
    for p in work:
        cands = []
        for x, y, share in ((p['section_a'], p['section_b'], p['share_a']),
                            (p['section_b'], p['section_a'], p['share_b'])):
            info = sections[x]
            if info['split'] != 'train' or share < float(args.dup_exclude_share):
                continue
            if x in gone or y in gone:
                continue
            if fixed.get(x) == 'keep':
                notes[x].append(f'duplicate_kept_manually:{y}')
                blocked.setdefault(x, y)
                continue
            if float(info['hash_eligible']) < float(args.dup_min_eligible_share) * float(info['cells']):
                tags[x].append(f"duplicate_few_eligible:{y}:{g6(p['shared'] / float(info['cells']))}")
                few_named[x].add(y)
                blocked.setdefault(x, y)
                continue
            cands.append((x, y, share))
        if len(cands) == 1:
            x, y, _ = cands[0]
        elif len(cands) == 2:
            c0, c1 = cands     # the larger share, then fewer cells, then the later one in natural order
            k0 = (c0[2], -float(sections[c0[0]]['cells']))
            k1 = (c1[2], -float(sections[c1[0]]['cells']))
            if k0 != k1:
                x, y, _ = c0 if k0 > k1 else c1
            else:
                x, y, _ = c0 if nat[c0[0]] > nat[c1[0]] else c1
        else:
            continue
        excluded[x] = y
        gone.add(x)
    for s, info in sections.items():
        if info['split'] != 'train' or s in gone:
            continue
        held, train = [], []
        for p in pairs:
            if not p['beyond_chance'] or s not in (p['section_a'], p['section_b']):
                continue
            a_side = p['section_a'] == s
            y = p['section_b'] if a_side else p['section_a']
            share = p['share_a'] if a_side else p['share_b']
            if y in gone or y in few_named[s]:
                continue
            if sections[y]['split'] != 'train':
                if p['shared'] >= int(args.pair_min_cells):
                    held.append((y, p['shared']))
            elif share >= float(args.dup_review_share):
                train.append((y, p['shared']))
        for name, items in (('shares_heldout_cells', held), ('shares_cells', train)):
            if items:
                items.sort(key=lambda t: (-t[1], nat[t[0]]))
                tags[s].append(f'{name}:' + _partners(f'{y}:{n}' for y, n in items))
    relations = []
    for p in pairs:
        a, b = p['section_a'], p['section_b']
        if excluded.get(a) == b:
            rel = 'duplicate_excluded_a'
        elif excluded.get(b) == a:
            rel = 'duplicate_excluded_b'
        elif blocked.get(a) == b:
            rel = 'duplicate_blocked_a'
        elif blocked.get(b) == a:
            rel = 'duplicate_blocked_b'
        elif not p['beyond_chance']:
            rel = 'chance'
        elif sections[a]['split'] != 'train' or sections[b]['split'] != 'train':
            rel = 'heldout_sharing'
        elif max(p['share_a'], p['share_b']) >= float(args.dup_review_share):
            rel = 'partial'
        else:
            rel = 'beyond_chance'
        relations.append(rel)
    return {'excluded': excluded, 'blocked': blocked, 'tags': tags, 'notes': notes, 'relations': relations,
            'gone': gone}


def manual_pass_causes(pairs, first, final, manual_rows, changed):
    """FIX_SPEC T1 (r2-pass2-fixes-and-recalibration-3): the manual rows behind each section of `changed` (training
    rows whose final decision differs from rule_decision without an override row of their own). `first` and `final`
    are duplicate_pass() over `pairs` without and with the manual decisions; `manual_rows`: the sections an override
    row applies to. The manual rows of a changed row are those reachable from it through the pairs whose state differs
    between the two passes. A pair whose relation differs links both sides. A beyond-chance pair whose relation is
    the same links x to y only when y's gone status differs between the passes, x has no override row and x is not
    gone in the final pass, because x's sharing review reads whether y is gone (review rv-rules-1: edges both ways
    named the manual rows behind an unchanged neighbour). This covers chains (P excluded by hand frees X, and Y
    becomes a copy of X: X and Y both name P) and the sharing review (a row loses shares_cells because its partner is
    excluded by hand, while the pair stays partial). The rows named are a pointer, not proof: a relation that changes
    at a row whose decision did not change can still link a manual row that changed nothing, and a manual row whose
    gone status is the same in both passes (protected by its own override) is not named. Returns {section: [manual
    rows in natural order]}."""
    def gone_differs(s):
        return (s in first['gone']) != (s in final['gone'])
    edges = collections.defaultdict(set)
    for p, before, after in zip(pairs, first['relations'], final['relations']):
        a, b = p['section_a'], p['section_b']
        if before != after:
            edges[a].add(b)
            edges[b].add(a)
        elif p['beyond_chance']:
            # x -> y: x's final sharing review reads y's gone status; x's decision is not fixed by an override row
            # and x is not gone in the final pass (its review ran)
            for x, y in ((a, b), (b, a)):
                if gone_differs(y) and x not in manual_rows and x not in final['gone']:
                    edges[x].add(y)
    out = OrderedDict()
    for s in changed:
        seen, todo = {s}, [s]
        while todo:
            for y in edges[todo.pop()]:
                if y not in seen:
                    seen.add(y)
                    todo.append(y)
        out[s] = sorted((y for y in seen if y in manual_rows and y != s), key=natural_key)
    return out


def near_copies(secs, args):
    """Pseudobulk near copies (A.4.8): pairs of one assay with cell-count and bounding-box side ratios in
    [--near_ratio_low, --near_ratio_high] (direct or rotated) and >= --near_min_shared_genes x the larger gene set
    shared; r = Pearson of ln(1 + CPM) over the shared genes; every pair with r >= --near_min_r."""
    lo, hi = float(args.near_ratio_low), float(args.near_ratio_high)

    def within(x):
        return not is_nan(x) and lo <= x <= hi

    def sides(s):
        w = float(s['x_max']) - float(s['x_min']) if not (is_nan(s['x_max']) or is_nan(s['x_min'])) else float('nan')
        h = float(s['y_max']) - float(s['y_min']) if not (is_nan(s['y_max']) or is_nan(s['y_min'])) else float('nan')
        return w, h
    out = []
    ordered = sorted(secs, key=lambda s: natural_key(s['section']))
    for i, a in enumerate(ordered):
        wa, ha = sides(a)
        for b in ordered[i + 1:]:
            if a['_assay'] != b['_assay']:
                continue
            cr = _ratio(a['cells'], b['cells'])
            if not within(cr):
                continue
            wb, hb = sides(b)
            direct = (_ratio(wa, wb), _ratio(ha, hb))
            rotated = (_ratio(wa, hb), _ratio(ha, wb))
            if within(direct[0]) and within(direct[1]):
                rot, ratios = False, direct
            elif within(rotated[0]) and within(rotated[1]):
                rot, ratios = True, rotated
            else:
                continue
            ga, gb = a['_gene_set'], b['_gene_set']
            if not ga or not gb:
                continue
            common = ga & gb
            if len(common) < float(args.near_min_shared_genes) * max(len(ga), len(gb)):
                continue
            genes = np.asarray(sorted(common), dtype='U')
            ta, tb = _totals_on(a, genes), _totals_on(b, genes)
            if ta.sum() <= 0 or tb.sum() <= 0:
                continue
            r = _pearson(np.log1p(1e6 * ta / ta.sum()), np.log1p(1e6 * tb / tb.sum()))
            if is_nan(r) or r < float(args.near_min_r):
                continue
            out.append(OrderedDict([
                ('section_a', a['section']), ('section_b', b['section']), ('split_a', a['split']),
                ('split_b', b['split']), ('same_dataset', a['dataset_id'] == b['dataset_id']),
                ('shared_genes', len(common)), ('cells_ratio', cr), ('bbox_ratio_x', ratios[0]),
                ('bbox_ratio_y', ratios[1]), ('rotated', rot), ('profile_r', r),
                ('tagged', a['dataset_id'] != b['dataset_id'] and 'train' in (a['split'], b['split']))]))
    return out


# ------------------------------------------------------------------------------- decide: overrides and the guard
COPY_LEAK_TAGS = ('possible_copy', 'shares_heldout_cells', 'shares_cells', 'duplicate_few_eligible', 'duplicate_of')


def copy_or_leak_tags(reasons):
    """The copy or leak tags among `reasons` (FIX_SPEC R6): rows holding one need a section row of their own."""
    return [t for t in reasons if t.split(':')[0] in COPY_LEAK_TAGS]


def read_overrides(path, sections):
    """The reviewed overrides TSV (A.4.9). `sections`: section -> {'split', 'dataset_id', 'rule_decision',
    'rule_reasons' (optional: the first-pass reasons)} of every decision row. Returns {'path', 'sha256', 'rows',
    'section_rows', 'dataset_rows', 'applied', 'dataset_skipped'} where applied maps each overridden training section
    to (decision, reason, row key). A dataset row never covers a review row whose first-pass reasons hold a copy or
    leak tag (FIX_SPEC R6): such rows stay review until a section row resolves them; dataset_skipped maps each dataset
    row's id to the rows it left to section rows, and a dataset row that would match only such rows is refused like
    one that matches nothing. Any problem raises Failure."""
    try:
        raw = Path(path).read_bytes()
        text = raw.decode('utf-8')
    except (OSError, UnicodeDecodeError) as e:
        raise Failure(f'{path}: cannot read the overrides as UTF-8 ({e})')
    lines = [ln[:-1] if ln.endswith('\r') else ln for ln in text.split('\n')]
    lines = [ln for ln in lines if ln != '']
    if not lines:
        raise Failure(f'{path}: the overrides file has no header line')
    header = lines[0].split('\t')
    absent = [c for c in ('section', 'decision', 'reason') if c not in header]
    if absent:
        raise Failure(f'{path}: the overrides header has no column {", ".join(absent)}')
    problems = []
    section_rows, dataset_rows = OrderedDict(), OrderedDict()
    for n, line in enumerate(lines[1:], start=2):
        fields = line.split('\t')
        if len(fields) != len(header):
            problems.append(f'line {n}: {len(fields)} fields, the header has {len(header)}')
            continue
        row = dict(zip(header, fields))
        key, decision, reason = row['section'], row['decision'], row['reason']
        if decision not in ('keep', 'exclude'):
            problems.append(f'line {n}: decision {decision!r} (keep or exclude)')
        if not reason.strip():
            problems.append(f'line {n}: {key} has an empty reason')
        if key.startswith('dataset:'):
            dataset_id = key[len('dataset:'):]
            if dataset_id in dataset_rows:
                problems.append(f'line {n}: a second row for {key}')
            dataset_rows[dataset_id] = (decision, reason, n)
        else:
            if key in section_rows:
                problems.append(f'line {n}: a second row for {key}')
            info = sections.get(key)
            if info is None:
                problems.append(f'line {n}: {key!r} is not a measured training section with cells')
            elif info['split'] != 'train':
                problems.append(f'line {n}: {key} is held out ({info["split"]}); overrides apply to training sections')
            section_rows[key] = (decision, reason, n)
    applied = OrderedDict()
    for key, (decision, reason, n) in section_rows.items():
        if key in sections and sections[key]['split'] == 'train':
            applied[key] = (decision, reason, key)
    skipped = OrderedDict()
    for dataset_id, (decision, reason, n) in dataset_rows.items():
        matches = [s for s, info in sections.items() if info['dataset_id'] == dataset_id and info['split'] == 'train'
                   and info['rule_decision'] == 'review' and s not in section_rows]
        held = [s for s in matches if copy_or_leak_tags(sections[s].get('rule_reasons') or ())]
        matches = [s for s in matches if s not in held]
        if held:
            skipped[dataset_id] = held
        if not matches:
            problems.append(f'line {n}: dataset:{dataset_id} matches no training review row without a section row'
                            + (f' (rows with a copy or leak tag need a section row: {_partners(held, 10)})' if held
                               else ''))
        for s in matches:
            applied[s] = (decision, reason, f'dataset:{dataset_id}')
    if problems:
        raise Failure(f'{path}: the overrides are refused: ' + '; '.join(problems))
    return {'path': os.path.abspath(path), 'sha256': hashlib.sha256(raw).hexdigest(), 'rows': len(lines) - 1,
            'section_rows': section_rows, 'dataset_rows': dataset_rows, 'applied': applied,
            'dataset_skipped': skipped}


def composition_guard(sections, decisions, args):
    """The composition guard on the final decisions (A.4.9). `sections`: training section records (section, cells,
    assay, tissue, condition, dataset_id, _gene_set, _symbols); `decisions`: section -> {'decision', 'source',
    'tags'}. Returns {'groups', 'gene', 'coverage', 'triggered'}."""
    groups = OrderedDict()
    for s in sorted(sections, key=lambda x: natural_key(x['section'])):
        d = decisions[s['section']]
        cells = float(s['cells'])
        for kind in ('assay', 'tissue', 'condition', 'dataset'):
            value = s['dataset_id'] if kind == 'dataset' else group_value(s.get(kind))
            g = groups.setdefault((kind, value), OrderedDict([
                ('kind', kind), ('value', value), ('sections', 0), ('cells', 0.0), ('excluded_sections', 0),
                ('excluded_cells', 0.0), ('by_tag', collections.Counter())]))
            g['sections'] += 1
            g['cells'] += cells
            if d['decision'] == 'exclude':
                g['excluded_sections'] += 1
                g['excluded_cells'] += cells
                if d['source'] == 'manual':
                    g['by_tag']['manual'] += cells
                else:
                    for tag in d['tags']:
                        g['by_tag'][tag] += cells
    out_groups = []
    triggered = []
    for (kind, value), g in groups.items():
        share = g['excluded_cells'] / g['cells'] if g['cells'] > 0 else 0.0
        if kind == 'dataset':
            hit = (share >= float(args.guard_dataset_share)
                   or (g['sections'] and g['excluded_sections'] == g['sections']))
        else:
            hit = share > float(args.guard_share)
        entry = OrderedDict([('kind', kind), ('value', value), ('sections', g['sections']), ('cells', int(g['cells'])),
                             ('excluded_sections', g['excluded_sections']),
                             ('excluded_cells', int(g['excluded_cells'])),
                             ('excluded_share', share),
                             ('by_tag', OrderedDict((t, c / g['cells'] if g['cells'] else 0.0)
                                                    for t, c in sorted(g['by_tag'].items()))),
                             ('triggered', bool(hit)), ('token', f'{kind}={value}')])
        out_groups.append(entry)
        if hit:
            triggered.append(entry['token'])
    coverage, lost, n_sec, n_sec_after, symbol = {}, {}, collections.Counter(), collections.Counter(), {}
    for s in sections:
        cells = float(s['cells'])
        excluded = decisions[s['section']]['decision'] == 'exclude'
        for gene in s['_gene_set']:
            coverage[gene] = coverage.get(gene, 0.0) + cells
            n_sec[gene] += 1
            if excluded:
                lost[gene] = lost.get(gene, 0.0) + cells
            else:
                n_sec_after[gene] += 1
            if gene not in symbol:
                symbol[gene] = s['_symbols'].get(gene, '')
    rows = []
    for gene in sorted(coverage):
        before = coverage[gene]
        after = before - lost.get(gene, 0.0)
        share = lost.get(gene, 0.0) / before if before > 0 else 0.0
        rows.append(OrderedDict([('gene', gene), ('symbol', symbol.get(gene, '')), ('sections_before', n_sec[gene]),
                                 ('cells_before', int(before)), ('sections_after', n_sec_after[gene]),
                                 ('cells_after', int(after)), ('share_lost', share)]))
    over = [r for r in rows if r['share_lost'] > float(args.guard_gene_share) or (
        r['cells_before'] > 0 and r['share_lost'] >= 1)]
    largest = sorted(rows, key=lambda r: (-r['share_lost'], r['gene']))[:10]
    gene = OrderedDict([('kind', 'gene'), ('value', 'coverage'), ('genes', len(rows)), ('genes_over', len(over)),
                        ('largest_losses', [OrderedDict([('gene', r['gene']), ('symbol', r['symbol']),
                                                         ('share_lost', r['share_lost'])]) for r in largest]),
                        ('triggered', bool(over)), ('token', 'gene=coverage')])
    if over:
        triggered.append('gene=coverage')
    return {'groups': out_groups, 'gene': gene, 'coverage': rows, 'triggered': triggered}


def read_decisions_contract(path, final=None):
    """The E.1 validator: returns the rows (dicts) of a decisions TSV, or raises Failure listing every problem.
    final=True also refuses review rows; None infers it from the name (a *_proposed.tsv file may hold them)."""
    if final is None:
        final = not str(path).endswith('_proposed.tsv')
    raw = Path(path).read_bytes()
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError as e:
        raise Failure(f'{path}: not UTF-8 ({e})')
    problems = []
    if not text.endswith('\n'):
        problems.append('the file does not end with a newline')
    if '\r' in text:
        problems.append('a line ends in \\r')
    lines = text.split('\n')
    if lines and lines[-1] == '':
        lines = lines[:-1]
    if not lines or lines[0].split('\t') != list(DECISION_COLUMNS):
        raise Failure(f'{path}: the header must be exactly {list(DECISION_COLUMNS)}')
    rows, seen = [], set()
    for n, line in enumerate(lines[1:], start=2):
        if line == '' or line.startswith('#'):
            problems.append(f'line {n}: an empty or comment line')
            continue
        fields = line.split('\t')
        if len(fields) != len(DECISION_COLUMNS):
            problems.append(f'line {n}: {len(fields)} fields')
            continue
        row = OrderedDict(zip(DECISION_COLUMNS, fields))
        s = row['section']
        if not s or s != s.strip():
            problems.append(f'line {n}: bad section {s!r}')
        if s in seen:
            problems.append(f'line {n}: {s} appears twice')
        seen.add(s)
        if row['dataset_id'] != s.split('_')[0]:
            problems.append(f'line {n}: dataset_id {row["dataset_id"]} of {s}')
        if row['split'] not in ('train', 'validation', 'test'):
            problems.append(f'line {n}: split {row["split"]!r}')
        if not row['cells'].isdigit():
            problems.append(f'line {n}: cells {row["cells"]!r}')
        if row['decision'] not in DECISIONS:
            problems.append(f'line {n}: decision {row["decision"]!r}')
        if '"' in row['reason']:
            problems.append(f'line {n}: a quote in the reason')
        if row['source'] not in ('rule', 'manual'):
            problems.append(f'line {n}: source {row["source"]!r}')
        if row['split'] == 'train' and row['decision'] not in ('keep', 'exclude', 'review'):
            problems.append(f'line {n}: the training section {s} is {row["decision"]}')
        if row['split'] != 'train' and row['decision'] != 'held_out':
            problems.append(f'line {n}: the held-out section {s} is {row["decision"]}')
        if final and row['decision'] == 'review':
            problems.append(f'line {n}: {s} is a review row')
        rows.append(row)
    keys = [natural_key(r['section']) for r in rows]
    if keys != sorted(keys):
        problems.append('the rows are not in natural order')
    if problems:
        raise Failure(f'{path}: not a valid decisions file (E.1): ' + '; '.join(problems[:20]))
    return rows


# --------------------------------------------------------------------------------------------- decide: columns
SECTION_COLUMNS = (tuple(c for c in SHARD_COLUMNS if c not in TIMING_COLUMNS and c != 'notes')
                   + ('n_files', 'files', 'panel_id', 'peer_group', 'dataset_unit', 'size_bin', 'dead_area_share',
                      'dead_area_source') + METRIC_COLUMNS
                   + ('profile_r', 'profile_threshold', 'gene_dropouts', 'dropout_genes', 'peer_chance_rate',
                      'density_ratio', 'area_ratio', 'condition_share', 'top1_peer_share', 'hash_common_cells',
                      'audit_verdict', 'audit_flagged', 'rule_decision', 'decision', 'decision_source', 'reason',
                      'rule_reasons', 'all_reasons', 'notes'))
FILE_COLUMNS = (tuple(c for c in SHARD_COLUMNS if c not in TIMING_COLUMNS)
                + ('audit_verdict', 'dead_area_share', 'dead_area_source', 'dead_area_units_evaluated',
                   'dead_area_units_dead'))
DATASET_COLUMNS = (('unit', 'dataset_id', 'assay', 'unit_panel', 'panel_ids', 'size_bin', 'n_sections', 'n_train',
                    'n_heldout', 'cells', 'train_cells')
                   + tuple(f'{m}{k}' for m in DEPTH_FAMILY for k in ('', '_basis', '_n_peers', '_peer_median', '_z',
                                                                     '_flag'))
                   + ('n_keep', 'n_review', 'n_exclude', 'excluded_cells', 'excluded_share'))
PAIR_COLUMNS = ('section_a', 'section_b', 'split_a', 'split_b', 'cells_a', 'cells_b', 'eligible_a', 'eligible_b',
                'shared', 'share_a', 'share_b', 'share_cells_a', 'share_cells_b', 'expected_chance', 'beyond_chance',
                'relation')
NEAR_COLUMNS = ('section_a', 'section_b', 'split_a', 'split_b', 'same_dataset', 'shared_genes', 'cells_ratio',
                'bbox_ratio_x', 'bbox_ratio_y', 'rotated', 'profile_r', 'tagged')
COVERAGE_COLUMNS = ('gene', 'symbol', 'sections_before', 'cells_before', 'sections_after', 'cells_after',
                    'share_lost')
PLOT_METRICS = ('tx_median', 'genes_median', 'floor_share', 'dead_area_share', 'neg_control_share', 'singleton_share',
                'top10_share', 'tx_per_100_panel_genes', 'tx_per_area')
LOG_METRICS = ('tx_median', 'genes_median', 'tx_per_100_panel_genes', 'tx_per_area')


def float_or_none(value):
    """An option value: a number, or none / None (the rule is off). Raises ValueError otherwise."""
    if value is None or str(value).strip().lower() == 'none':
        return None
    return float(value)


THRESHOLD_OPTIONS = (
    ('min_unit_sections', int, 5), ('min_group_sections', int, 5), ('min_peer_units', int, 3),
    ('jaccard', str, '0.99'), ('unit_jaccard', str, '0.9'), ('size_bins', str, '200,400,700,1500,3500'),
    ('z_low', float, 3.0), ('ratio_low', float, 0.5), ('log_mad_floor', float, 0.2), ('share_mad_floor', float, 0.04),
    ('floor_share_min_diff', float, 0.15), ('dead_share_min_diff', float, 0.10), ('control_mad_floor', float, 0.005),
    ('control_min_diff', float, 0.01), ('top1_mad_floor', float, 0.02), ('top1_min_diff', float, 0.10),
    ('spacing_mad_floor', float, 0.1), ('spacing_ratio', float, 1.5), ('tile_min_cells', int, 20),
    ('dead_tile_factor', float, 0.25), ('dead_min_tiles', int, 30), ('fov_min_fovs', int, 10),
    ('dead_min_dead', int, 3), ('profile_min_cpm', float, 10.0), ('profile_mad_factor', float, 3.0),
    ('profile_min_drop', float, 0.02), ('condition_min_share', float, 0.5), ('density_keep_ratio', float, 0.75),
    ('area_small_ratio', float, 0.6), ('unit_mass_share', float, 0.25), ('dropout_min_detected', float, 0.9),
    ('dropout_min_cpm', float, 50.0), ('dropout_factor', float, 0.1), ('dropout_min_genes', int, 5),
    ('dropout_min_share', float, 0.01), ('coord_defect_share', float, 0.01), ('coord_dup_review', float, 0.05),
    ('dup_rows_review', float, 0.005), ('dup_rows_exclude', float, 0.05), ('within_copies_min', float, 0.01),
    ('within_copies_factor', float, 10.0), ('noninteger_review', float, 0.01), ('align_review_share', float, 0.01),
    ('align_min_spearman', float, 0.9), ('align_dataset_share', float, 0.5),
    ('floor_share_exclude', str, 0.5),
    ('near_min_shared_genes', float, 0.9), ('near_min_r', float, 0.995),
    ('near_ratio_low', float, 0.8), ('near_ratio_high', float, 1.25), ('pair_min_cells', int, 3),
    ('dup_chance_factor', float, 10.0), ('dup_exclude_share', float, 0.5), ('dup_min_cells', int, 100),
    ('dup_min_eligible_share', float, 0.5), ('dup_review_share', float, 0.01), ('max_sections_per_hash', int, 16),
    ('guard_share', float, 0.25), ('guard_dataset_share', float, 0.5), ('guard_gene_share', float, 0.25))
THRESHOLD_HELP = {
    'align_dataset_share': 'obs_misaligned / provider_count_mismatch is a review tag only when fewer than this share '
                           'of the evaluable sections of its dataset carry it (else a dataset-wide note)',
    'floor_share_exclude': 'a training section with floor_share (cells with 10-19 genes) at or above this share is '
                           'excluded (floor_share_absolute; held out: a note); none, or a value above 1, disables it'}


def decide_defaults(**overrides):
    """A namespace of the decide thresholds at their defaults (for tests and library use)."""
    ns = argparse.Namespace(**{name: default for name, _, default in THRESHOLD_OPTIONS})
    for k, v in overrides.items():
        setattr(ns, k, v)
    _finish_thresholds(ns)
    return ns


def _finish_thresholds(args):
    try:
        edges = [int(x) for x in str(args.size_bins).split(',') if x.strip()]
    except ValueError:
        raise UsageError(f'--size_bins must be comma-separated integers, got {args.size_bins!r}')
    if not edges or edges != sorted(set(edges)) or edges[0] <= 0:
        raise UsageError(f'--size_bins must be increasing positive integers, got {args.size_bins!r}')
    args.size_bin_edges = edges
    parse_jaccard(args.jaccard)
    parse_jaccard(args.unit_jaccard)
    share = float(args.align_dataset_share)
    if not (math.isfinite(share) and share > 0):
        raise UsageError(f'--align_dataset_share must be a share > 0, got {args.align_dataset_share!r}')
    try:                                      # FIX_SPEC N1: a share > 0, or none (a value above 1 never fires)
        fse = float_or_none(args.floor_share_exclude)
    except (TypeError, ValueError):
        fse = float('nan')
    if fse is not None and not fse > 0:
        raise UsageError(f'--floor_share_exclude must be a share > 0 or none, got {args.floor_share_exclude!r}')
    args.floor_share_exclude = fse


def _decide_outputs(prefix):
    names = ('sections.tsv', 'files.tsv', 'datasets.tsv', 'section_pairs.tsv', 'near_copies.tsv',
             'gene_coverage.tsv', 'decisions_proposed.tsv', 'decisions.tsv', 'summary.json', 'report.txt')
    return OrderedDict((n, f'{prefix}_{n}') for n in names), f'{prefix}_plots'


def _heldout_lists(shards):
    """section -> split from the recorded heldout module when it is unchanged, else from the measured rows. Every
    record's path is tried (FIX_SPEC L5: the records may name byte-identical copies at different paths)."""
    tried = set()
    for _, record in shards.get('records') or [(None, {'metric_settings': shards.get('metric_settings')})]:
        info = (record.get('metric_settings') or {}).get('heldout') or {}
        path = info.get('path')
        if not path or path in tried:
            continue
        tried.add(path)
        if os.path.isfile(path) and sha256_file(path) == info.get('sha256'):
            try:
                return read_heldout(path), 'module'
            except UsageError:
                pass
    out = OrderedDict()
    for r in shards['rows']:
        if r['section'] and r['split'] in ('validation', 'test'):
            out[r['section']] = r['split']
    return out, 'measured_rows'


def _weighted_quantiles(values, weights, qs=(0.1, 0.5, 0.9)):
    pairs = sorted((float(v), float(w)) for v, w in zip(values, weights) if not is_nan(v) and w > 0)
    if not pairs:
        return [float('nan')] * len(qs)
    total = sum(w for _, w in pairs)
    out = []
    for q in qs:
        acc = 0.0
        for v, w in pairs:
            acc += w
            if acc >= q * total - 1e-9:
                out.append(v)
                break
    return out


def _composition(train, keep):
    """Training cells by assay, tissue, condition and dataset, the cell-weighted depth quantiles and the size-bin
    shares of the sections in `keep`."""
    rows = [s for s in train if keep(s)]
    total = sum(float(s['cells']) for s in rows)
    out = OrderedDict([('sections', len(rows)), ('cells', int(total))])
    for kind in ('assay', 'tissue', 'condition', 'dataset'):
        c = collections.Counter()
        for s in rows:
            c[s['dataset_id'] if kind == 'dataset' else group_value(s.get(kind))] += int(s['cells'])
        out[kind] = OrderedDict(sorted(c.items(), key=lambda kv: natural_key(kv[0])))
    for metric in ('tx_median', 'genes_median'):
        q = _weighted_quantiles([s.get(metric) for s in rows], [float(s['cells']) for s in rows])
        out[f'{metric}_p10_p50_p90'] = q
    bins = collections.Counter()
    for s in rows:
        bins[s.get('size_bin') or 'unknown'] += float(s['cells'])
    out['size_bin_shares'] = OrderedDict((b, c / total if total else 0.0) for b, c in sorted(bins.items()))
    return out


def run_decide(args, command):
    started = time.time()
    prefix = args.out_prefix or os.path.join(args.screen_dir, 'decide', 'corpus_screen')
    outputs, plots_dir = _decide_outputs(prefix)
    existing = [p for p in list(outputs.values()) + [plots_dir] if os.path.exists(p)]
    if existing and not args.overwrite:
        raise Failure(f'decide outputs exist ({", ".join(existing[:3])}{"..." if len(existing) > 3 else ""}); give '
                      '--overwrite (OVERWRITE=1) to replace them')
    if os.path.exists(outputs['decisions.tsv']):
        os.remove(outputs['decisions.tsv'])                       # a run that does not qualify leaves no final file
    if os.path.isdir(plots_dir):                                  # --overwrite: no stale plots of an earlier run
        for name in os.listdir(plots_dir):
            if re.fullmatch(r'(section|metric)_.*\.png|index\.(tsv|html)', name):
                os.remove(os.path.join(plots_dir, name))
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    log(f'decide: reading the shards of {args.screen_dir}')
    shards = load_shards(args.screen_dir, args.allow_partial, getattr(args, 'allow_mixed_scripts', False))
    heldout, heldout_source = _heldout_lists(shards)
    rows = shards['rows']
    failed, failed_records = failed_rows(shards)
    if (failed or failed_records) and not args.allow_failed_files:
        listing = [_describe_row(r) for r in failed] or [f'record {p}' for p in failed_records]
        raise Failure(f'{len(failed)} failed files or folders (give --allow_failed_files with --corpus_sections to '
                      'make their sections review rows): ' + '; '.join(listing[:20]))
    several = [r for r in rows if r['status'] == 'ok' and str(r['section_note'] or '').startswith('several_ids')]
    if several:
        raise Failure('files whose cell ids name several sections (the corpus keys rows by one batch id per file): '
                      + '; '.join(f"{r['folder']}/{r['file']}: {r['section_note']}" for r in several[:10]))
    order_key = (lambda r: (r['section'] == '', natural_key(r['section'] or ''), r['file'] or '', r['folder']))
    ok_rows = sorted((r for r in rows if r['status'] == 'ok'), key=order_key)
    by_section = OrderedDict()
    for r in ok_rows:
        by_section.setdefault(r['section'], []).append(r)
    failed_by_section = OrderedDict()
    failed_nosection = []
    for r in sorted(failed, key=order_key):
        if r['section']:
            failed_by_section.setdefault(r['section'], []).append(r)
        else:
            failed_nosection.append(r)
    multi = check_multi_file_sections(by_section)
    composition = read_corpus_sections(args.corpus_sections) if args.corpus_sections else None
    # section records
    log('decide: pooling the files of each section')
    sections, zero_cells, failed_unknown, failed_heldout = [], [], [], []
    for section in sorted(set(by_section) | set(failed_by_section), key=natural_key):
        files = by_section.get(section, [])
        split = heldout.get(section, files[0]['split'] if files else failed_by_section[section][0]['split'])
        rec = pool_section(files, [r['_block'] for r in files]) if files else None
        if section in failed_by_section:
            frows = failed_by_section[section]
            if split == 'train':
                if composition is None or section not in composition:
                    failed_unknown.extend(frows)
                    continue
                if rec is None:
                    rec = OrderedDict((c, frows[0][c]) for c in SHARD_COLUMNS if c not in TIMING_COLUMNS)
                    rec.update(n_files=0, files='', notes='', _files=[], _gene_set=frozenset(), _symbols={},
                               _hashes=np.zeros(0, np.uint64), _hash_mult=np.zeros(0, np.int64),
                               _gene_ids=np.zeros(0, '<U1'), _gene_totals=np.zeros(0), _gene_sum=0.0, _top_gene='',
                               _shares={'nonfinite': float('nan'), 'zero': float('nan'),
                                        'duplicated': float('nan')})
                rec['n_files'] = len(files) + len(frows)
                rec['files'] = ','.join(f"{r['folder']}/{r['file']}" for r in sorted(files + frows, key=order_key))
                rec['cells'] = composition[section]
                rec['section'], rec['split'], rec['dataset_id'] = section, 'train', section.split('_')[0]
                rec['status'] = 'error'
                rec['_unreadable'] = True
                rec['_failed_rows'] = frows
            else:
                failed_heldout.extend(frows)
                if rec is None:
                    continue
                rec['_unreadable'] = True
                rec['_failed_rows'] = frows
        rec['split'] = split
        rec['_notes'] = [n for n in str(rec.get('notes') or '').split(';') if n]
        if not rec.get('_unreadable') and (is_nan(rec['cells']) or int(rec['cells']) == 0):
            zero_cells.append(rec)
            continue
        sections.append(rec)
    by_name = OrderedDict((s['section'], s) for s in sections)
    stat_secs = [s for s in sections if not s.get('_unreadable')]
    unreadable = [s for s in sections if s.get('_unreadable') and s['split'] == 'train']
    # overlay audit
    audit, audit_join, file_verdict = None, AuditJoin(), {}
    if args.overlay_tsv:
        log(f'decide: joining the overlay audit {args.overlay_tsv}')
        audit = read_overlay_audit(args.overlay_tsv)
        join_files = []
        for s in sections:
            for r, _ in s.get('_files', []):
                join_files.append({k: r[k] for k in ('folder', 'file', 'section', 'split', 'cells', 'nonfinite_cells',
                                                     'coordinates', 'file_index')})
        for r in failed:
            if r['section'] and r['status'] == 'error':
                join_files.append({'folder': r['folder'], 'file': r['file'], 'section': r['section'],
                                   'split': r['split'], 'cells': float('nan'), 'nonfinite_cells': float('nan'),
                                   'coordinates': 'missing', 'file_index': r['file_index']})
        audit_join = join_overlay_audit(audit, join_files, allow_missing=args.allow_missing_audit_rows)
        for key, row in audit.items():
            file_verdict[key] = row['verdict']
    # corpus sections
    if composition is not None:
        measured = OrderedDict((s['section'], int(s['cells'])) for s in stat_secs if s['split'] == 'train')
        check_corpus_sections(composition, measured, {s['section'] for s in unreadable}, set(heldout),
                              shards['partial'])
    # groups, statistics
    log(f'decide: {len(stat_secs)} sections with statistics, {len(unreadable)} unreadable training sections')
    units = assign_groups(stat_secs, args)
    for s in stat_secs:
        recompute_dead_area(s, args)
    section_flags(stat_secs, units, args)
    unit_flags(units, args)
    unit_profiles(units, args)
    peer_values(stat_secs, units, args)
    # rule pass
    ex_tags, rv_tags = OrderedDict(), OrderedDict()
    for s in stat_secs:
        ex_tags[s['section']], rv_tags[s['section']] = rule_pass(s, units, audit_join.get(s['section']), args)
    information = OrderedDict([('align', align_dataset_step(stat_secs, rv_tags, args))])
    information.update(information_lines(stat_secs, units))
    near = near_copies(stat_secs, args)
    copy_partners = collections.defaultdict(list)
    for p in near:
        if not p['tagged']:
            continue
        for x, y in ((p['section_a'], p['section_b']), (p['section_b'], p['section_a'])):
            if by_name[x]['split'] == 'train':
                copy_partners[x].append(y)
    for x, partners in copy_partners.items():
        partners = sorted(set(partners), key=lambda y: (by_name[y]['split'] == 'train', natural_key(y)))
        rv_tags[x].append('possible_copy:' + _partners(partners))
    for s in unreadable:
        entry = audit_join.get(s['section'])
        ex, rv = [], []
        if entry and 'audit_overlay' in entry['tags']:
            ex.append('audit_overlay')
        if entry:
            rv.extend(t for t in entry['tags'] if t != 'audit_overlay')
            s['_notes'].extend(entry['notes'])
        if s['section_source'] and s['section_source'] != 'cell_id':
            rv.append(f"section_id_fallback:{s['section_source']}")
        rv.append('unreadable')
        ex_tags[s['section']], rv_tags[s['section']] = ex, rv
    # duplicates: the join, the provisional decisions, the duplicate pass and the sharing review
    log('decide: joining the cell hashes')
    shared, common = hash_join(stat_secs, args)
    for s, n in zip(stat_secs, common.tolist()):
        s['hash_common_cells'] = int(n)
    pairs = pair_rows(stat_secs, shared, args)
    dup_info = OrderedDict((s['section'], {'split': s['split'], 'cells': s['cells'],
                                           'hash_eligible': s['hash_eligible'] if not is_nan(s['hash_eligible']) else 0,
                                           'excluded': bool(ex_tags[s['section']])}) for s in stat_secs)
    first = duplicate_pass(pairs, dup_info, {}, args)

    def decide_rule(name, dup):
        ex = list(ex_tags[name])
        rv = list(rv_tags[name])
        if dup is not None and name in dup_info:
            if name in dup['excluded']:
                ex.append(f"duplicate_of:{dup['excluded'][name]}")
            rv.extend(dup['tags'].get(name, []))
        return ('exclude' if ex else 'review' if rv else 'keep'), ex, rv
    rule = OrderedDict()
    for s in sections:
        rule[s['section']] = decide_rule(s['section'], first)
    for s in sections:
        s['rule_decision'] = rule[s['section']][0] if s['split'] == 'train' else 'held_out'
    # manual pass
    overrides, manual, final_dup = None, OrderedDict(), first
    if args.overrides:
        info = OrderedDict((s['section'], {'split': s['split'], 'dataset_id': s['dataset_id'],
                                           'rule_decision': s['rule_decision'],
                                           'rule_reasons': rule[s['section']][1] + rule[s['section']][2]})
                           for s in sections)
        overrides = read_overrides(args.overrides, info)
        manual = OrderedDict((k, v) for k, v in overrides['applied'].items())
        final_dup = duplicate_pass(pairs, dup_info, OrderedDict((k, v[0]) for k, v in manual.items()), args)
    for i, rel in enumerate(final_dup['relations']):
        pairs[i]['relation'] = rel
    decisions = OrderedDict()
    for s in sections:
        name = s['section']
        decision, ex, rv = decide_rule(name, final_dup)
        s['rule_reasons'] = ';'.join(rule[name][1] + rule[name][2])     # FIX_SPEC T1: behind rule_decision
        s['all_reasons'] = ';'.join(ex + rv)
        if name in final_dup['notes']:
            s['_notes'].extend(final_dup['notes'][name])
        if s['split'] != 'train':
            s.update(decision='held_out', decision_source='rule', reason='')
        elif name in manual:
            s.update(decision=manual[name][0], decision_source='manual', reason=manual[name][1])
        else:
            s.update(decision=decision, decision_source='rule',
                     reason=';'.join(ex) if decision == 'exclude' else ';'.join(rv) if decision == 'review' else '')
        tags = [t.split(':')[0] for t in (ex if s['decision'] == 'exclude' and s['decision_source'] == 'rule' else [])]
        decisions[name] = {'decision': s['decision'], 'source': s['decision_source'], 'tags': tags}
        entry = audit_join.get(name)
        s['audit_verdict'] = entry['verdict'] if entry and entry['verdict'] else ''
        s['audit_flagged'] = s['audit_verdict'] in FLAGGED
    train = [s for s in sections if s['split'] == 'train']
    # FIX_SPEC T1: a training row whose decision the manual pass changed without an override row of its own names the
    # manual rows behind the change; the report lists every changed row and every manual keep of a copy or leak row
    changed = [s['section'] for s in train if s['decision_source'] == 'rule' and s['decision'] != s['rule_decision']]
    causes = manual_pass_causes(pairs, first, final_dup, set(manual), changed) if changed else OrderedDict()
    for name, partners in causes.items():
        by_name[name]['_notes'].append('decision_changed_by_manual_pass:' + (','.join(partners) or 'unattributed'))
    for s in sections:
        s['notes'] = ';'.join(OrderedDict.fromkeys(s['_notes']))

    def tokens(text):
        return [t for t in str(text or '').split(';') if t]
    information['decision_changes'] = [OrderedDict([
        ('section', s['section']), ('dataset_id', s['dataset_id']), ('cells', int(s['cells'])),
        ('rule_decision', s['rule_decision']), ('rule_reasons', tokens(s['rule_reasons'])),
        ('decision', s['decision']), ('decision_source', s['decision_source']), ('reason', s['reason']),
        ('all_reasons', tokens(s['all_reasons'])), ('override', manual[s['section']][2] if s['section'] in manual
                                                    else ''), ('manual_rows', causes.get(s['section'], []))])
        for s in train if s['decision'] != s['rule_decision']]
    information['manual_keeps_copy_or_leak'] = []
    for s in train:
        tags = copy_or_leak_tags(OrderedDict.fromkeys(tokens(s['rule_reasons']) + tokens(s['all_reasons'])))
        if s['decision_source'] == 'manual' and s['decision'] == 'keep' and tags:
            information['manual_keeps_copy_or_leak'].append(OrderedDict([
                ('section', s['section']), ('dataset_id', s['dataset_id']), ('cells', int(s['cells'])),
                ('rule_decision', s['rule_decision']), ('copy_or_leak', tags), ('reason', s['reason']),
                ('override', manual[s['section']][2])]))
    # FIX_SPEC R6: the copy or leak rows that dataset rows left to section rows (with their final decision)
    information['dataset_rows_skipped'] = [OrderedDict([
        ('dataset_id', d), ('line', overrides['dataset_rows'][d][2]),
        ('sections', [OrderedDict([('section', s), ('decision', by_name[s]['decision']),
                                   ('copy_or_leak', copy_or_leak_tags(rule[s][1] + rule[s][2]))]) for s in rows])])
        for d, rows in (overrides['dataset_skipped'] if overrides else {}).items()]
    # FIX_SPEC T2 (decide-joins-2, listing only): pairs called chance although one side holds a copy-sized share, and
    # the dataset units whose capped chance rate is above zero (where the chance baseline can hide a copy)
    information['chance_pairs'] = [
        OrderedDict((k, p[k]) for k in ('section_a', 'section_b', 'split_a', 'split_b', 'cells_a', 'cells_b', 'shared',
                                        'share_a', 'share_b', 'expected_chance'))
        for p in pairs if p['relation'] == 'chance'
        and max(_finite((p['share_a'], p['share_b'])) or [0.0]) >= float(args.dup_exclude_share)]
    positive = sorted({s['dataset_unit'] for s in stat_secs
                       if not is_nan(s.get('peer_chance_rate')) and s['peer_chance_rate'] > 0}, key=natural_key)
    information['peer_chance_units'] = OrderedDict([('units', len(positive)), ('of', len(units)),
                                                    ('list', positive)])
    # FIX_SPEC P (r2-review-surface-2): every partner of a possible_copy or shares_heldout_cells row (held out
    # included), for the maps and report section 6; the tags name at most three. The pairs hold only pairs with
    # >= --pair_min_cells shared cells (pair_rows)
    partners = OrderedDict()
    for s in train:
        kinds = {t.split(':')[0] for t in tokens(s['all_reasons'])}
        names = []
        if 'possible_copy' in kinds:
            names += sorted(set(copy_partners.get(s['section'], [])),
                            key=lambda y: (by_name[y]['split'] == 'train', natural_key(y)))
        if 'shares_heldout_cells' in kinds:
            held = [(p['section_b'] if p['section_a'] == s['section'] else p['section_a'], p['shared']) for p in pairs
                    if p['relation'] == 'heldout_sharing' and s['section'] in (p['section_a'], p['section_b'])]
            names += [y for y, _ in sorted(held, key=lambda t: (-t[1], natural_key(t[0])))]
        if names:
            partners[s['section']] = list(OrderedDict.fromkeys(names))
    guard = composition_guard(train, decisions, args)
    signed = set(args.guard_sign_off or [])
    unsigned = [t for t in guard['triggered'] if t not in signed]
    review_left = [s['section'] for s in train if s['decision'] == 'review']
    unresolved_failed = [_describe_row(r) for r in failed_unknown + failed_nosection]
    reasons = []
    if not args.overrides:
        reasons.append('no --overrides: decisions.tsv is written only by a pass with the reviewed overrides')
    if review_left:
        reasons.append(f'{len(review_left)} review rows remain (e.g. {", ".join(review_left[:5])})')
    if unsigned:
        reasons.append('triggered guard groups not signed off: ' + ' '.join(unsigned))
    if args.allow_partial:
        reasons.append('--allow_partial (a partial screen is never final)')
    if unresolved_failed:
        reasons.append(f'{len(unresolved_failed)} unresolved failed files: ' + '; '.join(unresolved_failed[:5]))
    if not args.overlay_tsv:
        reasons.append('--no_overlay_audit (the overlay audit was not used)')
    write_final = not reasons
    # outputs
    log('decide: writing the outputs')
    dec_rows = []
    for s in sections:
        dec_rows.append(OrderedDict([('section', s['section']), ('dataset_id', s['section'].split('_')[0]),
                                     ('split', s['split']), ('cells', int(s['cells'])), ('decision', s['decision']),
                                     ('reason', s['reason']), ('source', s['decision_source'])]))
    _write_decisions(outputs['decisions_proposed.tsv'], dec_rows, final=False)
    write_tsv(outputs['sections.tsv'], SECTION_COLUMNS, sections)
    file_rows = []
    for r in sorted((r for r in rows if r['status'] != 'missing'), key=order_key):
        out = OrderedDict((c, r[c]) for c in SHARD_COLUMNS if c not in TIMING_COLUMNS)
        out['audit_verdict'] = file_verdict.get((r['folder'], r['file']), '')
        dead = r.get('_dead')
        if dead:
            out.update(dead_area_share=dead[0], dead_area_source=dead[1], dead_area_units_evaluated=dead[2],
                       dead_area_units_dead=dead[3])
        file_rows.append(out)
    write_tsv(outputs['files.tsv'], FILE_COLUMNS, file_rows)
    unit_rows = []
    for unit in sorted(units.values(), key=lambda u: natural_key(u['unit'])):
        members = unit['sections']
        tr = [s for s in members if s['split'] == 'train']
        row = OrderedDict((c, unit.get(c)) for c in DATASET_COLUMNS)
        row.update(n_sections=len(members), n_train=len(tr), n_heldout=len(members) - len(tr),
                   cells=int(sum(float(s['cells']) for s in members)),
                   train_cells=int(sum(float(s['cells']) for s in tr)),
                   n_keep=sum(s['decision'] == 'keep' for s in tr), n_review=sum(s['decision'] == 'review' for s in tr),
                   n_exclude=sum(s['decision'] == 'exclude' for s in tr))
        row['excluded_cells'] = int(sum(float(s['cells']) for s in tr if s['decision'] == 'exclude'))
        row['excluded_share'] = _ratio(row['excluded_cells'], row['train_cells'])
        unit_rows.append(row)
    write_tsv(outputs['datasets.tsv'], DATASET_COLUMNS, unit_rows)
    write_tsv(outputs['section_pairs.tsv'], PAIR_COLUMNS, pairs)
    write_tsv(outputs['near_copies.tsv'], NEAR_COLUMNS, near)
    write_tsv(outputs['gene_coverage.tsv'], COVERAGE_COLUMNS, guard['coverage'])
    plots = []
    if not args.no_plots:
        plots = make_plots(sections, units, plots_dir, args, partners=partners)
    # summary and report
    counts = OrderedDict()
    by = OrderedDict()
    for s in sections:
        d = by.setdefault(s['split'], OrderedDict()).setdefault(s['decision'], OrderedDict([('sections', 0),
                                                                                           ('cells', 0)]))
        d['sections'] += 1
        d['cells'] += int(s['cells'])
    counts['by_split_decision'] = by
    files_ok = [r for r in rows if r['status'] == 'ok']
    counts['files'] = len([r for r in rows if r['status'] != 'missing'])
    counts['files_failed'] = len([r for r in rows if r['status'] == 'error'])
    counts['folders_missing'] = len([r for r in rows if r['status'] == 'missing'])
    counts['sections'] = len(sections)
    counts['sections_zero_cells'] = [s['section'] for s in zero_cells]
    counts['multi_file_sections'] = multi
    counts['files_without_filter_pass'] = sum(1 for r in files_ok if r['filter_pass_column'] is False)
    reason_counts = OrderedDict()
    for s in train:
        if s['decision_source'] == 'manual':
            keys = [f"manual_{s['decision']}"]
        else:
            keys = [t.split(':')[0] for t in s['reason'].split(';') if t]
        for k in keys:
            e = reason_counts.setdefault(k, OrderedDict([('sections', 0), ('cells', 0)]))
            e['sections'] += 1
            e['cells'] += int(s['cells'])
    relation_counts = collections.Counter(p['relation'] for p in pairs)
    summary = OrderedDict()
    summary['format'] = SUMMARY_FORMAT
    summary['inputs'] = OrderedDict([
        ('screen_dir', os.path.abspath(args.screen_dir)),
        ('shards', [OrderedDict([('record', p), ('sha256', sha256_file(p)), ('shard_id', rec.get('shard_id')),
                                 ('status', rec.get('status')), ('script_sha256', _script_identity(rec)[0]),
                                 ('script_commit', _script_identity(rec)[1])]) for p, rec in shards['records']]),
        ('measuring_scripts', shards['scripts']),                  # FIX_SPEC L5
        ('overlay_tsv', OrderedDict([('path', os.path.abspath(args.overlay_tsv)),
                                     ('sha256', sha256_file(args.overlay_tsv)),
                                     ('rows', len(audit))]) if args.overlay_tsv else None),
        ('overrides', OrderedDict([('path', overrides['path']), ('sha256', overrides['sha256']),
                                   ('rows', overrides['rows'])]) if overrides else None),
        ('corpus_sections', OrderedDict([('path', os.path.abspath(args.corpus_sections)),
                                         ('sha256', sha256_file(args.corpus_sections)),
                                         ('rows', len(composition))]) if composition is not None else None),
        ('heldout_source', heldout_source)])
    summary['settings'] = OrderedDict([
        ('thresholds', OrderedDict((name, getattr(args, name)) for name, _, _ in THRESHOLD_OPTIONS)),
        ('flags', OrderedDict((k, bool(getattr(args, k))) for k in (
            'allow_partial', 'allow_failed_files', 'allow_missing_audit_rows', 'allow_mixed_scripts',
            'no_overlay_audit', 'no_plots'))),
        ('max_plots', args.max_plots), ('guard_sign_off', sorted(signed)),
        ('metric_settings', shards['metric_settings'])])
    summary['counts'] = counts
    summary['reasons'] = OrderedDict(sorted(reason_counts.items()))
    summary['guard'] = OrderedDict([('groups', guard['groups']), ('gene', guard['gene']),
                                    ('triggered', guard['triggered']), ('signed_off', sorted(signed)),
                                    ('unsigned', unsigned)])
    summary['composition'] = OrderedDict([
        ('before', _composition(train, lambda s: True)),
        ('after', _composition(train, lambda s: s['decision'] != 'exclude'))])
    summary['pairs'] = OrderedDict([('rows', len(pairs)), ('by_relation', OrderedDict(sorted(relation_counts.items()))),
                                    ('common_hash_cells', int(sum(s.get('hash_common_cells', 0) for s in stat_secs)))])
    summary['near_copies'] = OrderedDict([('pairs', len(near)), ('tagged', sum(1 for p in near if p['tagged'])),
                                          ('same_dataset', sum(1 for p in near if p['same_dataset'])),
                                          ('categories', OrderedDict((k, len(v)) for k, v in
                                                                     near_copy_categories(near).items()))])
    summary['partial'] = OrderedDict([('partial', shards['partial']), ('missing_folders', shards['missing_folders'])])
    summary['failed'] = OrderedDict([
        ('unreadable_sections', [s['section'] for s in unreadable]),
        ('failed_heldout_files', [_describe_row(r) for r in failed_heldout]),
        ('unresolved_failed_files', unresolved_failed)])
    summary['information'] = information
    summary['decisions_written'] = write_final
    summary['not_written_because'] = reasons
    report = build_report(args, shards, sections, zero_cells, multi, counts, reason_counts, guard, unsigned,
                          summary['composition'], pairs, near, audit_join, failed, failed_unknown + failed_nosection,
                          failed_heldout, plots, plots_dir, outputs, write_final, reasons, heldout_source, composition,
                          information=information, units=units, partners=partners)
    # FIX_SPEC L6 (farm-compat-ops-2, r2-pass2-4): the final file is validated into a temporary file, its sha256 goes
    # into the summary, and it replaces <prefix>_decisions.tsv as the very last step: a run that fails or is killed
    # before then leaves no final file beside the outputs of an earlier pass
    staged = None
    try:
        if write_final:
            staged = _write_decisions(outputs['decisions.tsv'], dec_rows, final=True, stage=True)
        write_text_atomic(outputs['report.txt'], report)
        summary['outputs'] = OrderedDict(
            (name, sha256_file(staged if name == 'decisions.tsv' and staged else p)) for name, p in outputs.items()
            if name != 'summary.json' and (os.path.exists(p) or (name == 'decisions.tsv' and staged)))
        summary['plots'] = len(plots)
        summary['provenance'] = provenance(command, started)
        write_text_atomic(outputs['summary.json'], json.dumps(jsonable(summary, 6), indent=1, sort_keys=False) + '\n')
        if staged:
            os.replace(staged, outputs['decisions.tsv'])
            staged = None
    finally:
        if staged and os.path.exists(staged):
            os.remove(staged)
    n_ex = sum(s['decision'] == 'exclude' for s in train)
    n_rv = sum(s['decision'] == 'review' for s in train)
    log(f'decide: {len(train)} training sections: {len(train) - n_ex - n_rv} keep, {n_rv} review, {n_ex} exclude; '
        f'outputs {prefix}_*')
    print(f'sections: {len(sections)} ({len(train)} training: {len(train) - n_ex - n_rv} keep, {n_rv} review, '
          f'{n_ex} exclude); proposal {outputs["decisions_proposed.tsv"]}; report {outputs["report.txt"]}')
    if write_final:
        print(f'final decisions: {outputs["decisions.tsv"]}')
        print('decisions.tsv WRITTEN')
    else:
        print('DECISIONS NOT WRITTEN:')
        for reason in reasons:
            print(reason)
    sys.stdout.flush()
    return 0


def _write_decisions(path, rows, final, stage=False):
    """Write a decisions TSV (E.1) through a temporary file that is validated before it replaces `path`. stage=True
    (FIX_SPEC L6): validate it and return the temporary path, which the caller moves into place last (or removes)."""
    text = '\t'.join(DECISION_COLUMNS) + '\n' + ''.join(
        '\t'.join(clean_cell(r[c]) for c in DECISION_COLUMNS) + '\n' for r in rows)
    tmp = f'{path}.tmp-{os.getpid()}'
    staged = False
    try:
        with open(tmp, 'wb') as f:
            f.write(text.encode('utf-8'))
        read_decisions_contract(tmp, final=final)
        if stage:
            staged = True
            return tmp
        os.replace(tmp, path)
    finally:
        if not staged and os.path.exists(tmp):
            os.remove(tmp)


# ------------------------------------------------------------------------------------- decide: report helpers
REPORT_LIST_MAX = 30          # sections or groups named in one report line at most


def _tokens(text):
    return [t for t in str(text or '').split(';') if t]


def _note_kinds(s):
    return [n.split(':')[0] for n in _tokens(s.get('notes'))]


def _rows_text(rows, what='training sections'):
    """'<n> training sections, <cells> cells' plus ': name, ...' when there are at most REPORT_LIST_MAX rows."""
    names = [s['section'] for s in rows]
    text = f"{len(rows)} {what}, {int(sum(int(s['cells']) for s in rows))} cells"
    return text + (': ' + ', '.join(names) if names and len(names) <= REPORT_LIST_MAX else '')


ALIGN_EVIDENCE = OrderedDict([('provider_and_id', 'provider column and id check'),
                              ('provider', 'provider column only'), ('id', 'id check only'), ('none', 'none')])


def alignment_evidence(s):
    """FIX_SPEC R5 (r2-real-measure-semantics-2): the obs-alignment evidence of a section, a key of ALIGN_EVIDENCE.
    provider: a provider transcript column was compared with X (provider_spearman or provider_exceed_share finite);
    id: the obs index holds the provider's cell ids (original_id_match_share finite and > 0)."""
    provider = not (is_nan(s.get('provider_spearman')) and is_nan(s.get('provider_exceed_share')))
    om = s.get('original_id_match_share')
    ident = not is_nan(om) and float(om) > 0
    return 'provider_and_id' if provider and ident else 'provider' if provider else 'id' if ident else 'none'


def align_min_members(share):
    """The smallest n(D) at which one section carrying an alignment tag is section-specific in align_dataset_step
    (n(D) >= 2 and 1 / n(D) < --align_dataset_share; 3 at the default 0.5): in a dataset with fewer evaluable
    sections, neither alignment tag can be a review tag. None for a share <= 0 (refused as a usage error)."""
    share = float(share)
    if not share > 0:
        return None
    n = 2
    while not 1 / n < share:
        n += 1
    return n


def not_checked_lines(args, sections, units):
    """The dynamic items of report section 2 (FIX_SPEC R5): per item a list of lines, the first one the bullet.
    Training sections the rules could not judge: their obs-alignment evidence by class; no relative depth rule
    (basis none on tx_median and genes_median, and no unit-level peers); top_gene / cell_loss without the dataset
    basis; obs_misaligned / provider_count_mismatch in datasets with fewer evaluable sections than
    align_min_members (n(D) < 3 at the default --align_dataset_share)."""
    units = units or {}
    train = [s for s in sections if s['split'] == 'train']
    readable = [s for s in train if not s.get('_unreadable')]
    items = []
    by_class = OrderedDict((k, []) for k in ALIGN_EVIDENCE)
    for s in train:
        by_class[alignment_evidence(s)].append(s)
    lines = ['obs alignment evidence per training section (what obs_misaligned and provider_count_mismatch can '
             'judge; provider: provider_spearman or provider_exceed_share measured; id: original_id_match_share > 0):']
    for key, label in ALIGN_EVIDENCE.items():
        rows = by_class[key]
        line = f'    {label}: {_rows_text(rows)}'
        if key == 'none' and rows:
            line += '; datasets ' + ', '.join(sorted({s['dataset_id'] for s in rows}, key=natural_key))
        lines.append(line)
    noted = [s for s in sections if 'obs_index_not_original_cell_id' in _note_kinds(s)]
    noted_train = [s for s in noted if s['split'] == 'train']
    lines.append(f'    obs_index_not_original_cell_id notes: {_rows_text(noted_train)}; held out: '
                 f'{len(noted) - len(noted_train)} sections')
    lines.append("    n_genes_below_share checks only the row order after harmonize: scanpy's filter_cells rewrites "
                 'n_genes from X')
    items.append(lines)

    def no_basis(d, metric):
        return (d.get(f'{metric}_basis') or 'none') == 'none'
    depth = ('tx_median', 'genes_median')
    nodepth = [s for s in readable if all(no_basis(s, m) for m in depth)
               and all(no_basis(units.get(s.get('dataset_unit')) or {}, m) for m in depth)]
    items.append(['no relative depth rule could judge (basis none on tx_median and genes_median, and no unit-level '
                  f'peers): {_rows_text(nodepth)}'])
    top = {s['section'] for s in readable if s.get('top1_share_basis') != 'dataset'}
    spacing = {s['section'] for s in readable if s.get('spacing_basis') != 'dataset'}
    either = [s for s in readable if s['section'] in top or s['section'] in spacing]
    items.append(['top_gene and cell_loss are judged only within the dataset unit; without the dataset basis on '
                  f'top1_share or spacing: {_rows_text(either)} ({len(top)} on top1_share, {len(spacing)} on '
                  'spacing)'])
    n_min = align_min_members(args.align_dataset_share)
    small = [s for s in readable if (s.get('_align_n') or 0) < n_min]
    datasets = {s['dataset_id'] for s in small}
    items.append(['obs_misaligned and provider_count_mismatch are judged only within the dataset (dataset_id, all '
                  f'splits): no section of a dataset with fewer than {n_min} evaluable sections can get either as a '
                  f'review tag (n(D) < {n_min} at --align_dataset_share {g6(args.align_dataset_share)}): '
                  f'{len(datasets)} datasets, ' + _rows_text(small)])
    return items


def composition_change_text(before, after, limit=REPORT_LIST_MAX):
    """The changed groups of one kind for report section 5: at most `limit`, then ', +<n> more (see summary.json
    composition)' (FIX_SPEC P, r2-review-surface-10)."""
    changed = [(k, v, after.get(k, 0)) for k, v in before.items() if after.get(k, 0) != v]
    if not changed:
        return 'none'
    text = ', '.join(f'{k} {v} -> {a}' for k, v, a in changed[:limit])
    if len(changed) > limit:
        text += f', +{len(changed) - limit} more (see summary.json composition)'
    return text


def _z_text(z):
    return 'nan' if is_nan(z) else f'{float(z):.1f}'


def depth_value_text(d, metric):
    """A flagged metric for report section 6, e.g. 'tx_median 133 vs 300.894 (panel, z -4.1)': the value and the peer
    median (six significant digits), basis and robust z (one decimal); FIX_SPEC P. `d`: a section or a dataset unit."""
    return (f"{metric} {g6(d.get(metric))} vs {g6(d.get(f'{metric}_peer_median'))} "
            f"({d.get(f'{metric}_basis') or 'none'}, z {_z_text(d.get(f'{metric}_z'))})")


def top_gene_text(s):
    """The top gene of a section with a top1_share flag, for report section 6 (FIX_SPEC P, r2-review-surface-6): its
    share, its median share among the peers (top1_peer_share; 'not measured by any peer' when NaN), the peers and their
    median top1 share. top1_peer_share is taken over the top1_share peers that measure the gene (_top1_peer_n of the
    top1_share_n_peers); when that is fewer, the line says so."""
    gene = s.get('_top_gene') or ''
    symbol = (s.get('_symbols') or {}).get(gene) or ''
    name = f'{symbol} ({gene})' if symbol and symbol != gene else gene
    n, basis = s.get('top1_share_n_peers') or 0, s.get('top1_share_basis') or 'none'
    peers = f'{n} {basis} peers'
    median = g6(s.get('top1_share_peer_median'))
    share = g6(s.get('top1_share'))
    if is_nan(s.get('top1_peer_share')):
        return f'top gene {name}: share {share}, not measured by any peer ({peers}; peer median top1 share {median})'
    measured = s.get('_top1_peer_n')
    among = peers if measured is None or measured == n else f'the {measured} of {n} {basis} peers that measure it'
    return (f"top gene {name}: share {share} vs {g6(s['top1_peer_share'])} among {among} (peer median top1 share "
            f'{median})')


ALIGN_VALUES = (('ratio', 'provider_tx_ratio'), ('exceed', 'provider_exceed_share'), ('r', 'provider_spearman'),
                ('n_genes_below', 'n_genes_below_share'), ('id share', 'original_id_match_share'))


def dataset_medians(sections, columns):
    """(dataset_id, column) -> the median of the column over the dataset's readable sections (all splits)."""
    vals = collections.defaultdict(list)
    for s in sections:
        if s.get('_unreadable'):
            continue
        for col in columns:
            if not is_nan(s.get(col)):
                vals[(s['dataset_id'], col)].append(float(s[col]))
    return {k: float(np.median(v)) for k, v in vals.items()}


def alignment_value_text(s, medians):
    """The provider-count and alignment values of an obs_misaligned / provider_count_mismatch section for report
    section 6, each with its dataset median (FIX_SPEC P): provider ratio, exceed share, Spearman r, and the
    n_genes_below and id shares where measured. '' when none is measured."""
    parts = [f"{label} {g6(s.get(col))} (dataset median {g6(medians.get((s['dataset_id'], col)))})"
             for label, col in ALIGN_VALUES if not is_nan(s.get(col))]
    return ('provider counts and alignment: ' + ', '.join(parts)) if parts else ''


def section_value_lines(s, units, medians):
    """The measured values behind an exclude / review row, for report section 6 (FIX_SPEC P): every flagged depth
    metric of the section and of its dataset unit, and the other flagged metrics of dead area, negative controls and
    spacing (value vs peer median, basis, z), the top gene of a top1_share flag, and the provider-count and alignment
    values of a row with an obs_misaligned / provider_count_mismatch tag or note."""
    out = []
    flagged = [m for m in DEPTH_FAMILY if s.get(f'{m}_flag')]
    if flagged:
        out.append('depth: ' + '; '.join(depth_value_text(s, m) for m in flagged))
    unit = (units or {}).get(s.get('dataset_unit')) or {}
    flagged = [m for m in DEPTH_FAMILY if unit.get(f'{m}_flag')]
    if flagged:
        out.append(f"dataset unit {s['dataset_unit']}: " + '; '.join(depth_value_text(unit, m) for m in flagged))
    flagged = [m for m in ('dead_area_share', 'neg_control_share', 'spacing') if s.get(f'{m}_flag')]
    if flagged:
        out.append('other flags: ' + '; '.join(depth_value_text(s, m) for m in flagged))
    if s.get('top1_share_flag'):
        out.append(top_gene_text(s))
    kinds = [t.split(':')[0] for t in _tokens(s.get('all_reasons'))] + _note_kinds(s)
    if any(k.startswith(ALIGN_TAGS) for k in kinds):
        text = alignment_value_text(s, medians)
        if text:
            out.append(text)
    return out


def section_line_required(s):
    """FIX_SPEC R6 / L9: a review row that a dataset:<id> override row does not resolve (read_overrides): its
    first-pass decision is not review, or its first-pass reasons hold a copy or leak tag. '' when a dataset row
    resolves it, else the reason. The first-pass copy or leak tokens that the row's final reasons no longer show are
    given in full (review rv-report-1), since report section 7 lists the final reasons only."""
    if s.get('rule_decision') != 'review':
        return f"first-pass decision {s.get('rule_decision')}"
    tags = copy_or_leak_tags(_tokens(s.get('rule_reasons')))
    if tags:
        hidden = [t for t in tags if t not in _tokens(s.get('reason'))]
        return ('first-pass reasons hold ' + ', '.join(OrderedDict.fromkeys(t.split(':')[0] for t in tags))
                + (f" (not in the final reasons: {';'.join(hidden)})" if hidden else ''))
    return ''


def override_paste_lines(train):
    """Report section 7 (A.4.10; FIX_SPEC R6 / L9): per dataset its training review rows, rows that need their own
    section line marked '[section line required: ...]', a section line to paste per row, and the dataset:<id> line
    only when at least one listed row is resolved by it; otherwise the mark 'section lines only'."""
    by_dataset = OrderedDict()
    for s in train:
        if s['decision'] == 'review':
            by_dataset.setdefault(s['dataset_id'], []).append(s)
    if not by_dataset:
        return ['  none']
    out = []
    for dataset_id in sorted(by_dataset, key=natural_key):
        rows = by_dataset[dataset_id]
        out.append(f'  dataset {dataset_id}:')
        required = [section_line_required(s) for s in rows]
        for s, why in zip(rows, required):
            out.append(f"    {s['section']}: {s['reason']}" + (f'  [section line required: {why}]' if why else ''))
        for s in rows:
            out.append(f"{s['section']}\tkeep\t")
        if all(required):
            out.append(f'  dataset {dataset_id}: section lines only (a dataset line would resolve none of these rows)')
        else:
            out.append(f'dataset:{dataset_id}\tkeep\t')
    return out


def near_copy_categories(near):
    """The near-copy pairs by category (FIX_SPEC R5, r2-review-surface-2): tagged (another dataset, a training side),
    same-dataset training/training, cross-split (same dataset, one training and one held-out side; untagged) and
    held-out only. The four are disjoint and cover every pair."""
    out = OrderedDict([('tagged', []), ('same_dataset_train_train', []), ('cross_split_untagged', []),
                       ('heldout_only', [])])
    for p in near:
        n_train = (p['split_a'] == 'train') + (p['split_b'] == 'train')
        if p['tagged']:
            out['tagged'].append(p)
        elif n_train == 2:
            out['same_dataset_train_train'].append(p)
        elif n_train == 1:
            out['cross_split_untagged'].append(p)
        else:
            out['heldout_only'].append(p)
    return out


NOTE_KINDS = ('obs_index_not_original_cell_id', 'audit_conflict', 'audit_key_not_corroborated', 'audit_not_comparable',
              'audit_outputs_side_by_side', 'audit_fov_border_pairs', 'audit_cells_mismatch', 'audit_file_verdicts',
              'no_peers', 'files_disagree', 'files_differ_in_genes', 'pooled_approx', 'x_noninteger',
              'section_id_mismatch', 'unit_panel_merged', 'few_tiles', 'gene_dropouts', 'obs_misaligned_dataset_wide',
              'obs_misaligned_no_siblings', 'provider_count_mismatch_dataset_wide',
              'provider_count_mismatch_no_siblings', 'top_gene_vs_panel', 'top_gene_vs_bin', 'cell_loss_vs_panel',
              'cell_loss_vs_bin', 'floor_share_absolute', 'decision_changed_by_manual_pass')


def notes_by_kind(sections):
    """kind -> (training sections carrying a note of that kind, keep included; number of held-out sections), for
    every kind of NOTE_KINDS (in that order) and then every other kind present (FIX_SPEC R5, r2-review-surface-3)."""
    found = OrderedDict()
    for s in sorted(sections, key=lambda x: natural_key(x['section'])):
        for kind in OrderedDict.fromkeys(_note_kinds(s)):
            found.setdefault(kind, []).append(s)
    out = OrderedDict()
    for kind in list(NOTE_KINDS) + sorted(k for k in found if k not in NOTE_KINDS):
        rows = found.get(kind, [])
        train = [s for s in rows if s['split'] == 'train']
        out[kind] = (train, len(rows) - len(train))
    return out


def _wrapped(items, indent, per_line=8):
    return [indent + ', '.join(items[i:i + per_line]) for i in range(0, len(items), per_line)]


def information_section_lines(args, sections, near, outputs, information):
    """Report section 9, information only (no decision; FIX_SPEC R5): R2's dataset-wide and no-siblings lines, R3 /
    R4's cross-dataset lines, R1's gene dropouts, T2's chance pairs, the near copies by category and the notes by
    kind."""
    out = []
    w = out.append
    w('  Nothing listed here changes a decision.')
    w('  obs alignment effects shared by the dataset or of a section without siblings (notes '
      '<tag>_dataset_wide / <tag>_no_siblings, no tag):')
    for e in information.get('align') or []:
        comps = '; '.join(f"{c['component']} ({c['column']}) violated by {c['violating']}, {g6(c['min'])} to "
                          f"{g6(c['max'])} over the members" for c in e['components'])
        names = e['sections'] if len(e['sections']) <= REPORT_LIST_MAX else []
        w(f"    dataset {e['dataset_id']}: {e['tag']} {e['kind']}, {e['k']} of {e['n']} evaluable sections "
          f"({len(e['train_sections'])} training, {e['train_cells']} cells){': ' + ', '.join(names) if names else ''}"
          f'; {comps}')
    if not information.get('align'):
        w('    none')
    w('  top_gene against other datasets (panel or bin basis; notes top_gene_vs_<basis>, no tag), per dataset:')
    for e in information.get('top_gene_vs') or []:
        w(f"    dataset {e['dataset_id']} ({', '.join(e['bases'])}): share {g6(e['share_min'])} to "
          f"{g6(e['share_max'])}, {e['train_cells']} training cells")
        for r in e['sections']:
            gene = f"{r['symbol']} ({r['gene']})" if r['symbol'] and r['symbol'] != r['gene'] else r['gene']
            peer = ('not measured by any peer' if is_nan(r['top1_peer_share'])
                    else f"top1_peer_share {g6(r['top1_peer_share'])}")
            if not is_nan(r['top1_peer_share']) and r.get('top1_peer_n', r['n_peers']) != r['n_peers']:
                peer += f" (over the {r['top1_peer_n']} peers that measure the gene)"
            w(f"      {r['section']} ({r['split']}, {r['cells']} cells): {r['basis']}, gene {gene}, share "
              f"{g6(r['share'])}, {peer}, {r['n_peers']} peers, peer median top1 share {g6(r['peer_median'])}")
    if not information.get('top_gene_vs'):
        w('    none')
    w('  cell_loss against other datasets (panel or bin basis; notes cell_loss_vs_<basis>, no tag), per dataset:')
    for e in information.get('cell_loss_vs') or []:
        w(f"    dataset {e['dataset_id']} ({', '.join(e['bases'])}): spacing ratio {g6(e['ratio_min'])} to "
          f"{g6(e['ratio_max'])}, {e['train_cells']} training cells")
        for r in e['sections']:
            area = ('area ratio to the peers unknown' if is_nan(r['area_ratio_to_peers']) else
                    f"area ratio to the spacing peers {g6(r['area_ratio_to_peers'])} ({r['area_peers']} peers, "
                    f"{r['area_column']})")
            w(f"      {r['section']} ({r['split']}, {r['cells']} cells): {r['basis']}, spacing {g6(r['spacing'])} vs "
              f"peer median {g6(r['peer_median'])} ({r['n_peers']} peers), ratio {g6(r['ratio'])}; {area}")
    if not information.get('cell_loss_vs'):
        w('    none')
    w('  gene dropouts (notes gene_dropouts:<n>, no tag), per dataset unit:')
    for e in information.get('gene_dropouts') or []:
        w(f"    {e['unit']}:")
        for r in e['sections']:
            w(f"      {r['section']} ({r['split']}, {r['cells']} cells): {r['gene_dropouts']} dropout genes; "
              f"dropout_genes {','.join(r['dropout_genes']) or '(none)'}")
    if not information.get('gene_dropouts'):
        w('    none')
    chance = information.get('chance_pairs') or []
    w(f'  pairs classed chance with a share of at least --dup_exclude_share ({g6(args.dup_exclude_share)}): '
      f'{len(chance) or "none"}')
    for p in chance:
        w(f"    {p['section_a']} ({p['split_a']}, {p['cells_a']} cells) / {p['section_b']} ({p['split_b']}, "
          f"{p['cells_b']} cells): {p['shared']} shared cells, shares {g6(p['share_a'])} / {g6(p['share_b'])}, "
          f"expected by chance {g6(p['expected_chance'])}")
    units = information.get('peer_chance_units') or {}
    listed = units.get('list') or []
    w(f"  dataset units with peer_chance_rate > 0: {units.get('units', 0)} of {units.get('of', 0)}"
      + (': ' + ', '.join(listed) if listed and len(listed) <= REPORT_LIST_MAX else ''))
    cats = near_copy_categories(near)
    w(f"  near copies: {len(near)} pairs in {outputs['near_copies.tsv']}: tagged {len(cats['tagged'])}; same-dataset "
      f"training/training {len(cats['same_dataset_train_train'])}; cross-split (same dataset, one training and one "
      f"held-out side, untagged) {len(cats['cross_split_untagged'])}; held-out only {len(cats['heldout_only'])}")
    for p in cats['cross_split_untagged']:
        w(f"    untagged cross-split pair: {p['section_a']} ({p['split_a']}) / {p['section_b']} ({p['split_b']}): "
          f"profile r {g6(p['profile_r'])}, cells ratio {g6(p['cells_ratio'])}")
    w('  notes by kind (training sections with their cells, keep included; held-out sections as counts):')
    for kind, (train, n_held) in notes_by_kind(sections).items():
        if not train and not n_held:
            w(f'    {kind}: none')
            continue
        w(f"    {kind}: {len(train)} training sections, {int(sum(int(s['cells']) for s in train))} cells; held out: "
          f'{n_held} sections')
        out.extend(_wrapped([f"{s['section']} ({int(s['cells'])})" for s in train], '      '))
    return out


def build_report(args, shards, sections, zero_cells, multi, counts, reason_counts, guard, unsigned, composition,
                 pairs, near, audit_join, failed, unresolved, failed_heldout, plots, plots_dir, outputs, written,
                 reasons, heldout_source, corpus_sections, information=None, units=None, partners=None):
    """The report text (A.4.10). `information`: summary['information'] (the information-only lines of FIX_SPEC R1-R4,
    T1, T2 and R6), for sections 6, 7 and 9. `units`: the dataset units (unit-level peers). `partners`: training
    section -> the sections whose maps are drawn as its possible_copy / shares_heldout_cells partners."""
    information = information or {}
    units = units or {}
    partners = partners or {}
    out = []
    w = out.append
    train = [s for s in sections if s['split'] == 'train']
    w('CORPUS QUALITY SCREEN: decide report')
    w('')
    w('1. Inputs')
    w(f'  screen folder: {os.path.abspath(args.screen_dir)} ({len(shards["records"])} shard records)')
    scripts = shards.get('scripts') or []
    for sc in scripts:                        # FIX_SPEC L5: the measuring script of the shards
        w(f"  measured by: commit {sc['commit'] or 'unknown'}, script sha256 {sc['sha256'] or 'unknown'} "
          f"({sc['records']} shard records)")
    if len(scripts) > 1:
        w('  MIXED SCRIPTS: the shards were measured by different scripts (accepted with --allow_mixed_scripts)')
    if shards['partial']:
        w(f'  PARTIAL: {len(shards["missing_folders"])} of {len(shards["folders_all"])} folders have no shard '
          f'(e.g. {", ".join(shards["missing_folders"][:5])})')
    w(f'  files: {counts["files"]} ({counts["files_failed"]} failed), folders missing: {counts["folders_missing"]}')
    w(f'  filter_pass: absent in {counts["files_without_filter_pass"]} of '
      f'{counts["files"] - counts["files_failed"]} files')
    w(f'  overlay audit: {args.overlay_tsv or "NOT USED (--no_overlay_audit; no audit rules, never final)"}')
    if audit_join is not None and getattr(audit_join, 'unmatched', None):
        w(f'  audit rows of no measured file: {len(audit_join.unmatched)} (e.g. '
          + ', '.join(f"{r['folder']}/{r['_rel']}" for r in audit_join.unmatched[:5]) + ')')
    if audit_join is not None and getattr(audit_join, 'missing', None):
        w('  measured files without an audit row (review tag audit_missing): '
          + ', '.join(f"{f['folder']}/{f['file']}" for f in audit_join.missing[:20]))
    w(f'  overrides: {args.overrides or "none (first pass)"}')
    if corpus_sections is None:
        w('  corpus sections: not given: the cells per section were NOT checked against the corpus here (the sampler '
          'checks them)')
    else:
        w(f'  corpus sections: {args.corpus_sections}: sections and cells match')
    w(f'  held-out lists: {heldout_source}')
    for folder in (f for _, rec in shards['records'] for f in rec.get('folders') or []):
        if folder.get('notes'):
            w(f'  folder {folder["folder"]}: {", ".join(folder["notes"])}')
    w(f'  multi-file sections: {len(multi)}')
    for m in multi:
        w(f'    {m["section"]}: {", ".join(m["files"])} ({", ".join(str(c) for c in m["cells"])} cells; '
          f'{m["cells_total"]} in all; no shared cell id)')
    if zero_cells:
        w(f'  sections without cells (left out of the decisions): {", ".join(s["section"] for s in zero_cells)}')
    w('')
    w('2. What was not checked')
    for line in (
            're-processed or re-segmented copies other than the near-copy candidates (pseudobulk r >= '
            f'{args.near_min_r}, cell-count and bounding-box ratios within [{args.near_ratio_low}, '
            f'{args.near_ratio_high}]); serial-section leakage: same-dataset near copies are found and listed in '
            'section 9 and near_copies.tsv, but not tagged',
            'transcript-level metrics (Q20 share, share of transcripts assigned to cells, decoded transcripts per '
            'area): silver holds no transcripts',
            'MERSCOPE blank rates (blanks were dropped at extraction)',
            'z-stacks (silver is 2-D; the 3-D set, STARmap 75, is held out)',
            'cell-type composition, IF intensities, doublet scores, illumination gradients, edge-versus-interior '
            'effects',
            "the audit's FOV-local thresholds (synthetic only; fov_local is review)",
            'the thresholds are uncalibrated on the real distributions'):
        w(f'  - {line}')
    for item in not_checked_lines(args, sections, units):     # FIX_SPEC R5: what the rules could not judge
        w(f'  - {item[0]}')
        out.extend(item[1:])
    w('')
    w('3. Decisions by reason (training sections; the deciding class only)')
    n_train_cells = sum(int(s['cells']) for s in train)
    for d in ('keep', 'review', 'exclude'):
        rows = [s for s in train if s['decision'] == d]
        c = sum(int(s['cells']) for s in rows)
        w(f'  {d}: {len(rows)} sections, {c} cells ({100.0 * c / n_train_cells if n_train_cells else 0:.2f} % of '
          f'training cells)')
    held = [s for s in sections if s['split'] != 'train']
    w(f'  held_out: {len(held)} sections, {sum(int(s["cells"]) for s in held)} cells')
    for tag, e in sorted(reason_counts.items(), key=lambda kv: (-kv[1]['cells'], kv[0])):
        w(f'    {tag}: {e["sections"]} sections, {e["cells"]} cells')
    w('')
    w('4. Composition guard (excluded share of training cells per group)')
    w('  In brackets the share per exclude tag: a section with several tags counts under each, so they can add up '
      'to more than the total.')
    for g in guard['groups']:
        if g['excluded_cells'] or g['triggered']:
            by_tag = ', '.join(f'{t} {100 * v:.1f} %' for t, v in g['by_tag'].items())
            w(f"  {g['kind']}={g['value']}: {100 * g['excluded_share']:.1f} % of {g['cells']} cells"
              f"{' (' + by_tag + ')' if by_tag else ''}{'  TRIGGERED' if g['triggered'] else ''}")
    gene = guard['gene']
    w(f"  gene coverage: {gene['genes_over']} of {gene['genes']} vocabulary genes lose more than "
      f"{100 * args.guard_gene_share:.0f} % of their coverage{'  TRIGGERED' if gene['triggered'] else ''}")
    for e in gene['largest_losses'][:10]:
        if e['share_lost'] > 0:
            w(f"    {e['gene']} {e['symbol']}: {100 * e['share_lost']:.1f} %")
    if guard['triggered']:
        w('  sign-off tokens (pass the ones you accept with --guard_sign_off / GUARD_SIGN_OFF):')
        w('    ' + ' '.join(guard['triggered']))
        if unsigned:
            w('  not signed off: ' + ' '.join(unsigned))
    else:
        w('  no guard group is triggered')
    w('')
    w('5. Composition before and after (training cells)')
    for kind in ('assay', 'tissue', 'condition', 'dataset'):
        before, after = composition['before'][kind], composition['after'][kind]
        w(f'  {kind}: {len(before)} groups; changed: {composition_change_text(before, after)}')
    for metric in ('tx_median', 'genes_median'):
        b, a = composition['before'][f'{metric}_p10_p50_p90'], composition['after'][f'{metric}_p10_p50_p90']
        w(f'  cell-weighted p10 / p50 / p90 of {metric}: {" / ".join(g6(x) for x in b)} -> '
          f'{" / ".join(g6(x) for x in a)}')
    bb, ba = composition['before']['size_bin_shares'], composition['after']['size_bin_shares']
    w('  size-bin shares: ' + ', '.join(f'{k} {100 * v:.1f} % -> {100 * ba.get(k, 0):.1f} %' for k, v in bb.items()))
    w('')
    w('6. Excluded and review sections')
    plot_of = {p['section']: p['file'] for p in plots if p['kind'] in ('section', 'partner')}
    by_name = {s['section']: s for s in sections}

    def map_of(name):
        return os.path.join(plots_dir, plot_of[name]) if name in plot_of else '(no map)'
    medians = dataset_medians(sections, [col for _, col in ALIGN_VALUES])
    for d in ('exclude', 'review'):
        for s in (x for x in train if x['decision'] == d):
            changed = ' [changed by the manual pass]' if (s['decision_source'] == 'rule' and s['decision']
                                                        != s['rule_decision']) else ''
            w(f"  {d} {s['section']} ({int(s['cells'])} cells, {s['decision_source']}){changed}: {s['reason']}")
            w(f"      top genes: {s.get('top_genes') or ''}; map: {map_of(s['section'])}")
            for line in section_value_lines(s, units, medians):
                w(f'      {line}')
            if partners.get(s['section']):           # FIX_SPEC P: the copy and leak partners, held out included
                w('      partner maps: ' + '; '.join(
                    f"{p} ({by_name[p]['split'] if p in by_name else 'not measured'}): {map_of(p)}"
                    for p in partners[s['section']]))
    flagged = [s for s in sections if s.get('audit_verdict') in ('overlay', 'fov_local')]
    if flagged:
        w('  audit overlay / fov_local sections:')
        for s in flagged:
            w(f"    {s['section']} ({s['split']}, {s['audit_verdict']}, {s['decision']}): {map_of(s['section'])}")
    # FIX_SPEC T1: every training row whose decision differs from the first pass, and the manual keeps of copy or
    # leak rows
    changes = information.get('decision_changes') or []
    w('  decisions that differ from the first pass (rule_decision; training rows, keep included):'
      + ('' if changes else ' none'))
    for e in changes:
        how = e['decision_source']
        if e['override']:
            how += f", override {e['override']}"
        elif e['decision_source'] == 'rule':
            how += ', changed by the manual pass through ' + (','.join(e['manual_rows']) or 'unattributed')
        w(f"    {e['section']} ({e['cells']} cells): {e['rule_decision']} -> {e['decision']} ({how})")
        w(f"      first-pass reasons: {';'.join(e['rule_reasons']) or '(none)'}")
        w(f"      final reasons: {';'.join(e['all_reasons']) or '(none)'}"
          + (f"; manual reason: {e['reason']}" if e['decision_source'] == 'manual' else ''))
    keeps = information.get('manual_keeps_copy_or_leak') or []
    w('  manual keeps of rows with a copy or leak tag:' + ('' if keeps else ' none'))
    for e in keeps:
        w(f"    {e['section']} ({e['cells']} cells): {e['rule_decision']} -> keep (override {e['override']}): "
          f"{';'.join(e['copy_or_leak'])}; reason: {e['reason']}")
    w('')
    w('7. Review rows by dataset, with override lines to paste into the overrides TSV (columns section, decision, '
      'reason; write each reason)')
    w('  A dataset line resolves the review rows of its dataset that have no section line, and it is refused when it '
      'resolves none. It never resolves a row marked [section line required] (a first-pass decision other than '
      'review, or a copy or leak tag in the first-pass reasons): paste a section line for each of those. A dataset '
      "marked 'section lines only' has no row that a dataset line would resolve.")
    out.extend(override_paste_lines(train))
    skipped = information.get('dataset_rows_skipped') or []
    if skipped:
        w('  dataset rows of the overrides that left copy or leak rows to section rows (final decision, tags):')
        for e in skipped:
            w(f"    dataset:{e['dataset_id']} (line {e['line']}): " + '; '.join(
                f"{r['section']} {r['decision']} ({', '.join(r['copy_or_leak'])})" for r in e['sections']))
    w('')
    w('8. Failed files')
    if not failed:
        w('  none')
    for r in failed:
        w(f'  {_describe_row(r)}; section {r["section"] or "(unknown)"}')
    if unresolved:
        w('  unresolved (no section id, or a training section not in --corpus_sections): '
          + '; '.join(_describe_row(r) for r in unresolved))
    if failed_heldout:
        w('  held-out sections with failed files (listed only): ' + '; '.join(_describe_row(r) for r in failed_heldout))
    w('')
    w('9. Information only (no decision)')
    out.extend(information_section_lines(args, sections, near, outputs, information))
    w('')
    w('10. decisions.tsv')
    if written:
        w(f'  WRITTEN: {outputs["decisions.tsv"]}')
    else:
        w('  NOT WRITTEN, because:')
        for reason in reasons:
            w(f'    - {reason}')
        w(f'  the proposal: {outputs["decisions_proposed.tsv"]}')
    return '\n'.join(out) + '\n'


# --------------------------------------------------------------------------------------------- decide: plots
def map_units(s, row, block, args):
    """The units a section map outlines for one file (FIX_SPEC P, r2-review-surface-1). (share, source, n_eval,
    n_dead) = row['_dead'], the file's dead-area statistic. A unit is low-depth when it holds >= --tile_min_cells cells
    and its median transcripts per cell lie below --dead_tile_factor x the section's tx_median (the dead units of
    dead_area). The low-depth units of the statistic's source (tile or fov) are 'rule' units when n_dead >=
    --dead_min_dead; every other low-depth unit is 'other'. Returns {'tiles': (rule mask, other mask), 'fovs': (rule
    mask, other mask), 'dead': (share, source, n_eval, n_dead)} over the file's tiles and FOVs."""
    share, source, n_eval, n_dead = row.get('_dead') or (float('nan'), '', 0, 0)
    ref = s['tx_median']
    rule_on = source in ('tile', 'fov') and n_dead >= int(args.dead_min_dead)
    out = {'dead': (share, source, n_eval, n_dead)}
    for kind, cells, med in (('tiles', 'tile_cells', 'tile_median_tx'), ('fovs', 'fov_cells', 'fov_median_tx')):
        n = len(block[cells])
        low = np.zeros(n, dtype=bool)
        usable = n and not is_nan(ref) and (kind == 'fovs' or (not is_nan(block['tile_size'])
                                                                and len(block['tile_ix'])))
        if usable:
            low = (np.asarray(block[cells]) >= int(args.tile_min_cells)) & (
                np.asarray(block[med], dtype=np.float64) < float(args.dead_tile_factor) * float(ref))
        is_rule = rule_on and source == ('tile' if kind == 'tiles' else 'fov')
        out[kind] = (low if is_rule else np.zeros(n, dtype=bool), np.zeros(n, dtype=bool) if is_rule else low)
    return out


# zorder: the rule's outlines lie above the grey ones (a grey FOV never hides a red tile edge), the holes above both
MAP_STYLE = {'rule_tiles': {'edgecolor': 'red', 'linewidth': 0.8, 'linestyle': '-', 'zorder': 3},
             'rule_fovs': {'edgecolor': 'orange', 'linewidth': 1.0, 'linestyle': '--', 'zorder': 3},
             'other': {'edgecolor': '0.72', 'linewidth': 0.6, 'linestyle': '-', 'zorder': 2}}
HOLE_ZORDER = 4


def _draw_section_map(mpl, s, path, args, headline):
    """One section map (A.4.11; FIX_SPEC P): per file a scatter of the downsampled cells coloured by log10(tx + 1),
    the low-depth units of map_units (the rule's source in colour, drawn above the other low-depth units in light
    grey), the holes, a legend, and a suptitle with the dead-area share and source, tx_median and genes_median.
    `mpl`: (pyplot, Rectangle, Patch, Line2D), imported by make_plots. Returns (per-file counts of the outlines drawn,
    suptitle)."""
    plt, Rectangle, Patch, Line2D = mpl
    files = s.get('_files') or []
    n = max(1, len(files))
    fig, axes = plt.subplots(1, n, figsize=(5.0 * n, 5.4), squeeze=False)
    counts = []
    for ax, (row, block) in zip(axes[0], files):
        x, y, t = block['ds_x'], block['ds_y'], block['ds_tx']
        if len(x):
            sc = ax.scatter(x, y, c=np.log10(np.where(np.isfinite(t), t, 0) + 1), s=2, cmap='viridis', linewidths=0)
            fig.colorbar(sc, ax=ax, fraction=0.04, label='log10(tx + 1)')
        units = map_units(s, row, block, args)
        c = OrderedDict([('file', f"{row['folder']}/{row['file']}"), ('dead_area_share', units['dead'][0]),
                         ('dead_area_source', units['dead'][1]), ('units_evaluated', units['dead'][2]),
                         ('units_dead', units['dead'][3]), ('rule_tiles', 0), ('rule_fovs', 0), ('other_tiles', 0),
                         ('other_fovs', 0), ('holes', 0)])
        size = block['tile_size']
        if not is_nan(size) and len(block['tile_ix']):
            for mask, key, style in ((units['tiles'][1], 'other_tiles', 'other'),
                                     (units['tiles'][0], 'rule_tiles', 'rule_tiles')):
                for ix, iy in zip(block['tile_ix'][mask], block['tile_iy'][mask]):
                    ax.add_patch(Rectangle((block['tile_x0'] + ix * size, block['tile_y0'] + iy * size), size, size,
                                           fill=False, **MAP_STYLE[style]))
                    c[key] += 1
            hx, hy = hole_positions(block['tile_ix'], block['tile_iy'])
            if len(hx):
                ax.scatter(block['tile_x0'] + (hx + 0.5) * size, block['tile_y0'] + (hy + 0.5) * size, marker='x',
                           color='magenta', s=18, linewidths=0.8, zorder=HOLE_ZORDER)
            c['holes'] = int(len(hx))
        for mask, key, style in ((units['fovs'][1], 'other_fovs', 'other'), (units['fovs'][0], 'rule_fovs',
                                                                            'rule_fovs')):
            for k in np.flatnonzero(mask):
                x0, x1, y0, y1 = (block['fov_xmin'][k], block['fov_xmax'][k], block['fov_ymin'][k],
                                  block['fov_ymax'][k])
                if np.isfinite([x0, x1, y0, y1]).all():
                    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, **MAP_STYLE[style]))
                    c[key] += 1
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_title(f"{row['folder']}/{row['file']}", fontsize=7)
        counts.append(c)
    suptitle = (f"{headline}\n"
                f"tx_per_area {g6(s.get('tx_per_area'))}, duplicate-row share {g6(s.get('_dup_share'))}, "
                f"audit {s.get('audit_verdict') or '-'}\n"
                f"dead area {g6(s.get('dead_area_share'))} ({s.get('dead_area_source') or 'no source'}), "
                f"tx_median {g6(s.get('tx_median'))}, genes_median {g6(s.get('genes_median'))}")
    fig.suptitle(suptitle, fontsize=7)
    handles = [Patch(fill=False, label='rule tiles', **MAP_STYLE['rule_tiles']),
               Patch(fill=False, label='rule FOVs', **MAP_STYLE['rule_fovs']),
               Patch(fill=False, label='other low-depth units', **MAP_STYLE['other']),
               Line2D([], [], marker='x', color='magenta', linestyle='none', markersize=5, label='holes')]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=6, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return counts, suptitle


def _map_entry(name, kind, s, counts, suptitle):
    """An index entry of a section map: the index.tsv columns, then (not in index.tsv) the per-file outline counts,
    their sums and the suptitle."""
    entry = OrderedDict([('file', name), ('kind', kind), ('assay', s.get('_assay', '')), ('metric', ''),
                         ('section', s['section'])])
    entry['files'] = counts
    for key in ('rule_tiles', 'rule_fovs', 'other_tiles', 'other_fovs', 'holes'):
        entry[key] = int(sum(c[key] for c in counts))
    entry['suptitle'] = suptitle
    return entry


def strip_tick_labels(unit_ids, units):
    """The x tick labels of a strip plot (FIX_SPEC P, r2-review-surface-9): the dataset id, or
    '<dataset_id>:<unit_panel[3:9]>' when its (dataset_id, assay) has more than one unit in the plot."""
    def key(u):
        unit = units.get(u) or {}
        parts = u.split('|')
        return (unit.get('dataset_id', parts[0]), unit.get('assay', parts[1] if len(parts) > 1 else ''))
    n = collections.Counter(key(u) for u in unit_ids)
    out = []
    for u in unit_ids:
        dataset_id = key(u)[0]
        if n[key(u)] > 1:
            panel = str((units.get(u) or {}).get('unit_panel') or (u.split('|') + ['', ''])[2])
            out.append(f'{dataset_id}:{panel[3:9]}')
        else:
            out.append(dataset_id)
    return out


def make_plots(sections, units, plots_dir, args, partners=None):
    """Strip plots per assay and metric, section maps, index.tsv and index.html (A.4.11). `partners`: section ->
    the sections whose maps are drawn too, as its possible_copy / shares_heldout_cells partners (FIX_SPEC P). The
    returned index entries carry, beyond the index.tsv columns, the tick labels of a strip plot ('ticks') and the
    outline counts and suptitle of a map. Without matplotlib: a warning and no plots."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch, Rectangle
    except Exception as e:                                   # ImportError, or a broken installation
        log(f'warning: matplotlib cannot be imported ({type(e).__name__}: {e}); no plots are written')
        return []
    os.makedirs(plots_dir, exist_ok=True)
    mpl = (plt, Rectangle, Patch, Line2D)
    partners = partners or {}
    index = []
    colours = {'keep': '0.6', 'review': 'tab:orange', 'exclude': 'tab:red'}
    stat = [s for s in sections if not s.get('_unreadable')]
    for assay in sorted({s['_assay'] for s in stat}):
        members = [s for s in stat if s['_assay'] == assay]
        unit_ids = sorted({s['dataset_unit'] for s in members}, key=natural_key)
        xpos = {u: i for i, u in enumerate(unit_ids)}
        ticks = strip_tick_labels(unit_ids, units)
        for metric in PLOT_METRICS:
            fig, ax = plt.subplots(figsize=(max(6.0, 0.35 * len(unit_ids) + 2), 4.0))
            any_point = False
            for s in members:
                v = s.get(metric)
                if is_nan(v) or (metric in LOG_METRICS and v <= 0):
                    continue
                any_point = True
                x = xpos[s['dataset_unit']] + (natural_key(s['section'])[0][-1][1] % 7 - 3) * 0.05
                if s['split'] != 'train':
                    ax.scatter([x], [v], s=22, facecolors='none', edgecolors='black', linewidths=0.8)
                else:
                    ax.scatter([x], [v], s=16, color=colours.get(s['decision'], '0.6'))
            if metric in LOG_METRICS and any_point:
                ax.set_yscale('log')
            ax.set_xticks(range(len(unit_ids)))
            ax.set_xticklabels(ticks, rotation=90, fontsize=6)
            ax.set_xlabel('dataset unit (dataset id, or id:panel when a dataset has several units)', fontsize=8)
            ax.set_ylabel(metric)
            ax.set_title(f'{assay}: {metric} (grey keep, orange review, red exclude, open held out)', fontsize=8)
            fig.tight_layout()
            name = f'metric_{_safe(assay)}_{metric}.png'
            fig.savefig(os.path.join(plots_dir, name), dpi=90)
            plt.close(fig)
            index.append(OrderedDict([('file', name), ('kind', 'metric'), ('assay', assay), ('metric', metric),
                                      ('section', ''), ('ticks', ticks)]))
    rank = {'exclude': 0, 'review': 1}
    chosen = [s for s in sections if s['decision'] in ('exclude', 'review')
              or s.get('audit_verdict') in ('overlay', 'fov_local')]
    chosen.sort(key=lambda s: (rank.get(s['decision'], 2), natural_key(s['section'])))
    chosen = chosen[:int(args.max_plots)]
    for s in chosen:
        reason = s['reason'] if len(s['reason']) < 160 else s['reason'][:157] + '...'
        name = f"section_{_safe(s['section'])}.png"
        counts, suptitle = _draw_section_map(mpl, s, os.path.join(plots_dir, name), args,
                                             f"{s['section']} ({s['split']}): {s['decision']}  {reason}")
        index.append(_map_entry(name, 'section', s, counts, suptitle))
    by_name = {s['section']: s for s in stat}
    drawn = {s['section'] for s in chosen}
    partner_of = OrderedDict()
    for s in chosen:
        for p in partners.get(s['section'], []):
            if p in by_name and p not in drawn:
                partner_of.setdefault(p, []).append(s['section'])
    for p, rows in partner_of.items():
        s = by_name[p]
        name = f"section_{_safe(p)}.png"
        counts, suptitle = _draw_section_map(mpl, s, os.path.join(plots_dir, name), args,
                                             f"{p} ({s['split']}): {s['decision']}; partner of {_partners(rows, 5)}")
        entry = _map_entry(name, 'partner', s, counts, suptitle)
        entry['partner_of'] = rows
        index.append(entry)
    write_tsv(os.path.join(plots_dir, 'index.tsv'), ('file', 'kind', 'assay', 'metric', 'section'), index)
    page = ['<!DOCTYPE html>', '<html><head><meta charset="utf-8"><title>corpus screen plots</title></head><body>']
    for e in index:
        label = e['section'] or f"{e['assay']} {e['metric']}"
        if e['kind'] == 'partner':
            label += f" (partner of {', '.join(e['partner_of'])})"
        page.append(f'<p>{html.escape(label)}<br><img src="{html.escape(e["file"])}" loading="lazy"></p>')
    page.append('</body></html>')
    write_text_atomic(os.path.join(plots_dir, 'index.html'), '\n'.join(page) + '\n')
    return index


def _safe(text):
    return re.sub(r'[^A-Za-z0-9_.-]', '_', str(text))


# ------------------------------------------------------------------------------------------------------- the CLI
def build_parser():
    parser = argparse.ArgumentParser(prog='screen_corpus_sections.py', description=__doc__.split('\n\n')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command')
    sub.required = True
    m = sub.add_parser('measure', help='stage 1: per-file metrics of the silver files (one shard)')
    m.add_argument('--out_dir', required=True, help='screen output folder (shards/ is created in it)')
    m.add_argument('--token_dict', required=True, help='token dictionary pickle (vocabulary = its ENS keys)')
    m.add_argument('--dataset_names', nargs='+', default=None, help='names files (default: the hst_corpus_110m files)')
    m.add_argument('--silver_roots', nargs='+', default=None, help='silver roots, in precedence order')
    m.add_argument('--heldout', default=None, help='heldout_batch_ids.py (VAL_BATCH_IDS, TEST_BATCH_IDS)')
    m.add_argument('--shard', type=int, default=None, help='this shard (0-based): folders[I::K]')
    m.add_argument('--n_shards', type=int, default=None, help='number of shards K')
    m.add_argument('--datasets', default=None, help='comma-separated folder names or dataset ids (one shard)')
    m.add_argument('--expect_folders', type=int, default=None, help='refuse unless the names files give N folders')
    m.add_argument('--hash_min_transcripts', type=float, default=20.0, help='cells hashed: vocabulary tx >= this')
    m.add_argument('--tile_spacings', type=float, default=25.0, help='tile side in median nearest-neighbour spacings')
    m.add_argument('--tile_min_cells', type=int, default=20, help='tiles / FOVs with fewer cells are not evaluated')
    m.add_argument('--dead_tile_factor', type=float, default=0.25, help='dead: median tx < factor x the file median')
    m.add_argument('--downsample', type=int, default=50000, help='cells kept per file for the maps')
    m.add_argument('--seed', type=int, default=0, help='seed of the downsample keys')
    m.add_argument('--overwrite', action='store_true', help='replace existing shard outputs')
    d = sub.add_parser('decide', help='stage 2: pool, compare, join the audit and the hashes, decide')
    d.add_argument('--screen_dir', required=True, help='the measure output folder')
    g = d.add_mutually_exclusive_group(required=True)
    g.add_argument('--overlay_tsv', default=None, help='per-file TSV of the overlay audit (bdfd393b)')
    g.add_argument('--no_overlay_audit', action='store_true', help='no audit rules (decisions.tsv is never written)')
    d.add_argument('--out_prefix', default=None, help='output prefix (default <screen_dir>/decide/corpus_screen)')
    d.add_argument('--overrides', default=None, help='the reviewed overrides TSV (section, decision, reason)')
    d.add_argument('--corpus_sections', default=None, help='sampler composition TSV (section, N_parent)')
    d.add_argument('--guard_sign_off', nargs='*', default=[], help='KIND=VALUE tokens of accepted guard groups')
    d.add_argument('--allow_partial', action='store_true', help='accept missing shards (never final)')
    d.add_argument('--allow_failed_files', action='store_true', help='failed files make review rows (needs '
                   '--corpus_sections)')
    d.add_argument('--allow_missing_audit_rows', action='store_true', help='a missing audit row is the review tag '
                   'audit_missing')
    d.add_argument('--allow_mixed_scripts', action='store_true', help='accept shards measured by different scripts '
                   '(script sha256 or commit; listed in the summary and the report)')
    d.add_argument('--no_plots', action='store_true', help='write no plots')
    d.add_argument('--max_plots', type=int, default=400, help='section maps at most')
    d.add_argument('--overwrite', action='store_true', help='replace existing outputs')
    for name, kind, default in THRESHOLD_OPTIONS:
        d.add_argument(f'--{name}', type=kind, default=default,
                       help=THRESHOLD_HELP.get(name, 'threshold') + f' (default {default})')
    return parser


def _check_decide_usage(args):
    for token in args.guard_sign_off or []:
        if '=' not in token:
            raise UsageError(f'--guard_sign_off {token!r}: expected KIND=VALUE')
        kind = token.split('=', 1)[0]
        if kind not in GUARD_KINDS:
            raise UsageError(f'--guard_sign_off {token!r}: KIND must be one of {", ".join(GUARD_KINDS)}')
    if args.allow_failed_files and not args.corpus_sections:
        raise UsageError('--allow_failed_files needs --corpus_sections (the corpus rows of unreadable sections)')
    if args.max_plots < 0:
        raise UsageError('--max_plots must be >= 0')
    _finish_thresholds(args)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2
    command = [os.path.basename(__file__)] + argv
    try:
        if args.command == 'measure':
            return run_measure(args, command)
        _check_decide_usage(args)
        return run_decide(args, command)
    except UsageError as e:
        log(f'usage error: {e}')
        return 2
    except Failure as e:
        log(f'FAILED: {e}')
        return 1


if __name__ == '__main__':
    sys.exit(main())
