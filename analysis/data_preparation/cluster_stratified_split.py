#!/usr/bin/env python
"""
A cluster-stratified subset of a corpus's training split: the sections and
per-section counts of a baseline subset made by subsample_train_split.py
(default train_sub1pct), but within each section the cells are spread over
the section's expression clusters with weights N_c ** alpha instead of N_c,
so that rare clusters get more cells and common ones fewer
(rebuttal/cluster_strat_2026-12-20/DESIGN.md). Like the baseline, the subset
is a split file in TERRA's format (data.precomputed_split) plus the parent's
per-layout lengths lists at its rows (data.precomputed_n_nonzero_tokens): no
TERRA change, nothing of the corpus is copied.

Inputs (NAME = the corpus folder name without '.dataset'):
- the corpus (--tokenized_data_folder_path), and in --tokenizer_folder_path
  NAME_precomputed_split_<parent>.pkl      the parent split (default train),
      whose TERRA record lists the excluded (held-out) batch ids
  NAME_precomputed_split_<baseline>.pkl    the baseline subset of the parent
      (default train_sub1pct), with its record (.pkl.json) if it has one
  NAME_n_nonzero_tokens_<parent>_<layout>.pkl (+ .json)   the parent's lists
- --labels_folder_path: the clustering job's labels, manifest.json (written
  once every section is done) and sections/<section>.npz + .json: the Leiden
  cluster of every cell of a training section, keyed by the id64 of its cell
  id (subsample_train_split.id64), and per-cluster sizes and QC medians.

Allocation, per section s with baseline quota Q_s (the baseline's cells of
s) and clusters c of N_c cells (N_s = sum N_c):
1. Low-quality clusters F: median detected genes or median total counts
   below --low_quality_ratio (0.5) x the section's median (the medians of the
   section's label json, compared exactly as binary fractions). F keeps its
   proportional share n_F = min(N_F, floor(Q_s N_F / N_s + 1/2)), split among
   its clusters by Webster with weights N_c.
2. The other clusters split Q_s - n_F by Webster with weights N_c ** alpha
   (subsample_train_split.section_weights) and caps min(N_c, ceil(max_boost
   Q_s N_c / N_s)) (exact). If the caps cannot hold Q_s - n_F (possible only
   with max_boost < 1), they are dropped for that section (caps N_c;
   recorded). Webster is subsample_train_split.webster (exact thresholds);
   clusters tied at the last seat are ordered by a seeded key per (section,
   cluster), CLUSTER_TIE_RULE.
3. Within cluster c: the n_c parent cells with the smallest selection keys,
   subsample_train_split.row_keys of the cell id with --seed (the baseline's
   keys for the same seed), ties by row. The baseline's cells of a cluster
   are then also its smallest keys, so within every cluster the two subsets
   are nested: a cluster that loses cells keeps a subset of the baseline's,
   one that gains keeps all of them plus more, and a section of one cluster
   keeps exactly the baseline's cells (checked when the baseline's record
   names the same seed and key version).

Outputs, in --output_folder_path (default: the tokenizer folder), SPLIT =
<baseline>_cs_a<alpha>, plus _b<max_boost> if it is not 10, _lq<ratio> if it
is not 0.5 and _seed<seed> if it is not 0 (e.g. train_sub1pct_cs_a0p5):
  NAME_precomputed_split_SPLIT.pkl
      TERRA's save_precomputed_split of the subset rows (ascending), with the
      corpus's identity record and the parent's excluded_batch_ids
  NAME_n_nonzero_tokens_SPLIT_<layout>.pkl (+ .json)   (compact corpora)
      the parent's lists at the subset rows (pickled array.array('i')), with
      records in the format of save_layout_n_nonzero_tokens.py that name the
      new split
  NAME_clusterstrat_SPLIT_sections.tsv
      per section: N_parent, Q, clusters, low-quality clusters, N_F, n_F,
      caps dropped, clusters at their cap, overlap with the baseline, the
      section medians, the corpus row ranges of its parent rows (half-open
      start:stop, ';'-joined) and tokens per layout (new and baseline)
  NAME_clusterstrat_SPLIT_clusters.tsv
      per section and cluster: size, medians, low_quality, Webster weight,
      cap, proportional = Q N_c / N_s, n, boost = n / proportional, the
      baseline's cells, the cells in both, the rule of n
  NAME_clusterstrat_SPLIT_summary.json
      totals, overlap with the baseline, the share of rows from rare clusters
      (below 1 % of their section) and from low-quality clusters in the
      baseline and the new subset, boost quantiles, caps, tokens per layout
  NAME_precomputed_split_SPLIT.pkl.json
      the record (inputs with sha256, settings, results, outputs with sha256,
      provenance), written last: a subset without it is incomplete
Read the tables with pandas.read_csv(path, sep='\\t').

Checks (exit 1 with a message on any): the corpus has a cell_id column and
its files hold its rows; the parent and baseline splits pass TERRA's identity
check; the baseline's rows are strictly ascending and all rows of the parent;
the parent split is exactly the corpus rows outside its excluded batch ids;
the parent lists' records name the corpus, the parent split and their layout,
and the lists have one entry per parent row, their records' sums and pass
TERRA's check_n_nonzero_tokens at the parent's rows (before the scan); the
baseline's record, if any, names the baseline file and, when it names the
current parent, its quotas are the baseline's cells per section; the labels'
manifest exists and lists every parent section; per section the json and npz
fit the contract, the npz has the sha256 of its json and of the manifest, the
json's medians are those of the npz's QC arrays, and its cell ids are exactly
the section's parent cells. Before writing: the
total and every section's count are the baseline's, the rows are unique,
ascending, rows of the parent and of no excluded batch, every section of the
baseline is present, every cluster has its allocated cells, the coupling with
the baseline holds (when expected), the cell ids of 1000 subset rows read back
through the corpus and their clusters those their cell ids have in the label
files (read again), and each sliced list passes check_n_nonzero_tokens. After
writing, the split is read back through TERRA (it must hold exactly the
checked rows, the parent's identity record and excluded ids), each list and
its record are read back and checked against the corpus at the rows read back,
the tables are read back; then the record is written and read back. Existing
outputs are kept unless --overwrite (checked before the corpus is read);
--dry_run runs every step and check before writing and writes nothing.

Training on the subset: as for the baseline, give the model config the new
split and the list of its layout (make_test_run_configs.py --precomputed_split
NAME_precomputed_split_SPLIT.pkl --precomputed_n_nonzero_tokens
NAME_n_nonzero_tokens_SPLIT_10x256.pkl); everything else as the baseline run.
Check the outputs without a corpus pass: checks/check_cluster_split.py.

usage (farm22 CPU node, TERRA venv): see cluster_stratified_split.lsf
"""
import argparse
import datetime
import decimal
import hashlib
import json
import logging
import math
import os
import pickle
import platform
import re
import sys
import time
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import subsample_train_split as sts  # noqa: E402
from subsample_train_split import Failure  # noqa: E402
from save_layout_n_nonzero_tokens import (  # noqa: E402
    FORMAT as LENGTHS_FORMAT, LAYOUT_KEYS, layout_kwargs, parse_layout,
    sha256, write_atomic)

logger = logging.getLogger('cluster_stratified_split')

RECORD_FORMAT = 'terra_cluster_strat_split_v1'
SUMMARY_FORMAT = 'terra_cluster_strat_summary_v1'
MANIFEST_FORMAT = 'terra_cluster_sections_manifest_v1'
SECTION_FORMAT = 'terra_cluster_sections_v1'
PLAN_FORMAT = 'terra_cluster_sections_plan_v1'
# The cell keys are the baseline's (subsample_train_split.KEY_VERSION). Change
# ALLOCATION_VERSION with any change of the low-quality rule, the caps, the
# Webster allocation or the tie order of clusters (tests pin it).
KEY_VERSION = sts.KEY_VERSION
ALLOCATION_VERSION = 'cluster-webster-v1'
# Stream of the cluster tie keys (SplitMix64 increment; the baseline's
# streams are STREAM_ROW and STREAM_TIE)
STREAM_CLUSTER_TIE = 0x9E3779B97F4A7C15
CLUSTER_TIE_RULE = ("seeded: mix64(id64('<section>|<cluster>') ^ "
                    'mix64(seed_key ^ STREAM_CLUSTER_TIE)), then cluster')
LOW_QUALITY_RULE = ('median_n_genes < ratio x section median_n_genes or '
                    'median_total_counts < ratio x section '
                    'median_total_counts (section label json, exact)')
CAP_RULE = ('min(N_c, ceil(max_boost Q_s N_c / N_s)); dropped if their sum '
            '< Q_s - n_F')
DEFAULT_ALPHA = '0.5'
DEFAULT_MAX_BOOST = '10'
DEFAULT_LOW_QUALITY_RATIO = '0.5'
DEFAULT_LAYOUTS = sts.DEFAULT_LAYOUTS
# Rare clusters of the summary: fewer cells than 1 % of their section
RARE_SHARE = Fraction(1, 100)
# Medians of the json recomputed from the npz's total_counts and n_genes:
# cluster_sections.py writes the json's from the same arrays (equal values);
# a difference beyond this relative tolerance (far above float32 rounding)
# means that the json does not describe the npz's cells, and is refused (the
# allocation's low-quality flags read the json's medians)
MEDIAN_RTOL = 1e-5
BOOST_QUANTILES = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)
MAX_LISTED = 20

# The scan of the cell ids (module names, so that tests can replace them)
scan_file = sts.scan_file
scanner = sts.scanner


class LabelProblem(Exception):
    """A label file that does not fit the contract or the parent cells."""


# ---------------------------------------------------------------------------
# Settings, names, tie order
# ---------------------------------------------------------------------------

def _decimal(text, what, low, high=None, low_open=False):
    """A plain decimal low <= x <= high (low < x if low_open), exactly."""
    try:
        value = decimal.Decimal(str(text).strip())
    except decimal.InvalidOperation:
        raise Failure(f'{what} {text!r}: give a decimal number.') from None
    bad = (not value.is_finite() or value < low or (low_open and value == low)
           or (high is not None and value > high))
    if bad:
        bounds = (f"{low} {'<' if low_open else '<='} {what.lstrip('-')}"
                  + (f' <= {high}' if high is not None else ''))
        raise Failure(f'{what} {text!r}: use {bounds}.')
    return value


def cluster_split_name(baseline, alpha, max_boost, low_quality_ratio, seed):
    """<baseline>_cs_a<alpha>[_b<max_boost>][_lq<ratio>][_seed<seed>]."""
    name = f'{baseline}_cs_a{sts.decimal_tag(alpha)}'
    if max_boost != decimal.Decimal(DEFAULT_MAX_BOOST):
        name += f'_b{sts.decimal_tag(max_boost)}'
    if low_quality_ratio != decimal.Decimal(DEFAULT_LOW_QUALITY_RATIO):
        name += f'_lq{sts.decimal_tag(low_quality_ratio)}'
    if seed != 0:
        name += f'_seed{seed}'
    return name


def cluster_tie_key(section, cluster, seed):
    """The tie-order key of a cluster (clusters tied at the last seat), in
    the style of subsample_train_split.tie_key."""
    return sts.mix64_int(sts.id64(f'{section}|{int(cluster)}') ^ sts.mix64_int(
        sts.seed_key(seed) ^ STREAM_CLUSTER_TIE))


def cluster_tie_ranks(section, n_clusters, seed):
    """The tie rank of each cluster of a section (0 = first)."""
    keys = [cluster_tie_key(section, c, seed) for c in range(n_clusters)]
    rank = [0] * n_clusters
    for r, c in enumerate(sorted(range(n_clusters),
                                 key=lambda c: (keys[c], c))):
        rank[c] = r
    return rank


# ---------------------------------------------------------------------------
# Allocation within a section
# ---------------------------------------------------------------------------

def _floor(x):
    return x.numerator // x.denominator


def _ceil(x):
    return -((-x.numerator) // x.denominator)


def low_quality_clusters(clusters, section_medians, ratio):
    """
    Whether each cluster is low quality: its median detected genes or its
    median total counts below `ratio` x the section's median. The json
    numbers are compared as the binary fractions they are and the ratio as
    its decimal fraction, so the decision is exact on every platform.
    """
    r = Fraction(ratio)
    genes = r * Fraction(section_medians['median_n_genes'])
    counts = r * Fraction(section_medians['median_total_counts'])
    return [Fraction(c['median_n_genes']) < genes
            or Fraction(c['median_total_counts']) < counts for c in clusters]


def _rules(members, quotas, sizes, caps, info):
    """The rule of each member's quota: whole, cap, tie-in, tie-out or
    divisor (in this order)."""
    tied, tie_in = set(info['tied']), set(info['tie_in'])
    out = {}
    for i, c in enumerate(members):
        if quotas[i] == sizes[c]:
            out[c] = 'whole'
        elif caps is not None and quotas[i] == caps[i]:
            out[c] = 'cap'
        elif i in tied:
            out[c] = 'tie-in' if i in tie_in else 'tie-out'
        else:
            out[c] = 'divisor'
    return out


def allocate_section(quota, sizes, low_quality, alpha, max_boost, tie_rank):
    """
    The cells per cluster of one section (DESIGN.md, Allocation): the
    low-quality clusters keep their proportional share n_F, split by Webster
    with weights N_c; the others split quota - n_F by Webster with weights
    N_c ** alpha and caps min(N_c, ceil(max_boost quota N_c / N_s)), dropped
    if they cannot hold quota - n_F. Ties at a last seat follow `tie_rank`.

    Returns a dict: n, weights, caps (None for low-quality clusters; the
    caps computed, also when dropped), rules (per cluster), N_F, n_F,
    caps_dropped, tied and tie_in (clusters tied at the last seat of their
    group, and those of them that took it).
    """
    k = len(sizes)
    total = sum(sizes)
    if not (len(low_quality) == len(tie_rank) == k) or k == 0:
        raise ValueError('sizes, low-quality flags and tie ranks differ in '
                         'length, or no cluster.')
    if any(int(n) < 1 for n in sizes) or not 0 <= quota <= total:
        raise ValueError(f'cluster sizes must be >= 1 and 0 <= quota <= '
                         f'{total} (quota {quota}).')
    low = [c for c in range(k) if low_quality[c]]
    other = [c for c in range(k) if not low_quality[c]]
    n_low_cells = sum(sizes[c] for c in low)
    n_f = min(n_low_cells, _floor(Fraction(quota * n_low_cells, total)
                                  + Fraction(1, 2)))
    out = {'n': [0] * k, 'weights': [0] * k, 'caps': [None] * k,
           'rules': [''] * k, 'N_F': n_low_cells, 'n_F': n_f,
           'caps_dropped': False, 'tied': [], 'tie_in': []}

    def seat(members, caps, weights, seats, cap_values):
        quotas, info = sts.webster(caps, weights, [0] * len(members), seats,
                                   [tie_rank[c] for c in members])
        for i, c in enumerate(members):
            out['n'][c] = quotas[i]
            out['weights'][c] = weights[i]
        for c, rule in _rules(members, quotas, sizes, cap_values,
                              info).items():
            out['rules'][c] = rule
        out['tied'] += [members[i] for i in info['tied']]
        out['tie_in'] += [members[i] for i in info['tie_in']]

    if low:
        low_sizes = [sizes[c] for c in low]
        seat(low, low_sizes, low_sizes, n_f, None)
    rest = quota - n_f
    if other:
        other_sizes = [sizes[c] for c in other]
        boost = Fraction(max_boost)
        caps = [min(n, _ceil(boost * quota * n / total)) for n in other_sizes]
        dropped = sum(caps) < rest
        for c, cap in zip(other, caps):
            out['caps'][c] = cap
        out['caps_dropped'] = dropped
        seat(other, other_sizes if dropped else caps,
             sts.section_weights(other_sizes, alpha), rest,
             None if dropped else caps)
    elif rest:
        raise AssertionError('allocate_section: seats left without clusters.')
    if sum(out['n']) != quota:
        raise AssertionError('allocate_section: the quotas do not add up.')
    return out


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

def _number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _count(value, low=0):
    return isinstance(value, int) and not isinstance(value, bool) \
        and value >= low


def _close(a, b, rtol=MEDIAN_RTOL):
    return abs(float(a) - float(b)) <= rtol * max(1.0, abs(float(b)))


def read_manifest(labels_dir):
    """The labels' manifest.json (refused without it, or not in the
    contract's format) and its sha256."""
    if not os.path.isdir(labels_dir):
        raise Failure(f"--labels_folder_path '{labels_dir}' is not a folder.")
    path = os.path.join(labels_dir, 'manifest.json')
    if not os.path.isfile(path):
        raise Failure(
            f"no manifest.json in '{labels_dir}': the clustering is not "
            "complete (the clustering script's 'status' command writes it "
            'once every section of its plan is done).')
    manifest = sts._read_json(path)
    problems = []
    if not isinstance(manifest, dict):
        raise Failure(f"'{path}' does not hold a JSON object.")
    if manifest.get('format') != MANIFEST_FORMAT:
        problems.append(f"format {manifest.get('format')!r}, expected "
                        f'{MANIFEST_FORMAT!r}')
    sections = manifest.get('sections')
    if not isinstance(sections, dict) or not sections:
        problems.append('no sections')
    else:
        bad = [s for s, e in sections.items() if not (
            isinstance(e, dict) and _count(e.get('n_cells'), 1)
            and _count(e.get('n_clusters'), 1)
            and isinstance(e.get('npz_sha256'), str))]
        if bad:
            problems.append(f'sections without n_cells, n_clusters and '
                            f'npz_sha256: {bad[:5]}')
        elif manifest.get('n_sections') != len(sections) or manifest.get(
                'n_cells') != sum(e['n_cells'] for e in sections.values()):
            problems.append(f"n_sections {manifest.get('n_sections')!r} and "
                            f"n_cells {manifest.get('n_cells')!r} are not "
                            'those of its sections')
    if problems:
        raise Failure(f"'{path}' is not a labels manifest: "
                      + '; '.join(problems))
    return manifest, sha256(path)


def read_section_labels(labels_dir, section, entry):
    """
    The labels of one section, checked against the contract: its json
    (format, section, n_cells, clusters 0..K-1 with sizes >= 1 and finite
    medians, the section's medians) and npz (sha256 = the json's = the
    manifest's; id64 strictly ascending; one cluster in [0, K) per cell; the
    json's cluster sizes; the cell and cluster counts of the json and the
    manifest; the section's and every cluster's medians of the json are
    those of the npz's total_counts and n_genes, within MEDIAN_RTOL: the
    allocation's low-quality flags read the json's). An npz without these
    arrays is returned with a warning (medians not recomputed).
    """
    base = os.path.join(labels_dir, 'sections', section)
    json_path, npz_path = base + '.json', base + '.npz'
    if not os.path.isfile(json_path):
        raise LabelProblem(f'{section}: no sections/{section}.json (the '
                           'section is not done)')
    try:
        with open(json_path) as fh:
            info = json.load(fh)
    except (OSError, ValueError) as e:
        raise LabelProblem(f'{section}: sections/{section}.json cannot be '
                           f'read ({type(e).__name__}: {e})') from None
    if not isinstance(info, dict):
        raise LabelProblem(f'{section}: sections/{section}.json does not '
                           'hold a JSON object')
    problems = []
    if info.get('format') != SECTION_FORMAT:
        problems.append(f"format {info.get('format')!r}")
    if info.get('section') != section:
        problems.append(f"section {info.get('section')!r}")
    clusters, k = info.get('clusters'), info.get('n_clusters')
    if not (_count(k, 1) and isinstance(clusters, list)
            and len(clusters) == k):
        entries = len(clusters) if isinstance(clusters, list) else 'no'
        problems.append(f'n_clusters {k!r} and {entries} cluster entries')
    else:
        for i, c in enumerate(clusters):
            if not (isinstance(c, dict) and c.get('cluster') == i
                    and _count(c.get('size'), 1)
                    and _number(c.get('median_total_counts'))
                    and _number(c.get('median_n_genes'))):
                problems.append(f'cluster entry {i}: {c!r}')
                break
    for key in ('median_total_counts', 'median_n_genes'):
        if not _number(info.get(key)):
            problems.append(f'{key} {info.get(key)!r}')
    if not problems and info.get('n_cells') != sum(c['size']
                                                   for c in clusters):
        problems.append(f"n_cells {info.get('n_cells')!r}, the clusters "
                        f"hold {sum(c['size'] for c in clusters)}")
    if problems:
        raise LabelProblem(f'{section}: sections/{section}.json does not fit '
                           'the contract: ' + '; '.join(problems))
    sizes = [c['size'] for c in clusters]
    if (entry.get('n_cells') != info['n_cells']
            or entry.get('n_clusters') != k):
        raise LabelProblem(
            f"{section}: the manifest records {entry.get('n_cells')} cells "
            f"and {entry.get('n_clusters')} clusters, sections/{section}"
            f".json {info['n_cells']} and {k}")
    if not os.path.isfile(npz_path):
        raise LabelProblem(f'{section}: no sections/{section}.npz')
    digest = sha256(npz_path)
    if digest != info.get('npz_sha256'):
        raise LabelProblem(
            f'{section}: sha256 mismatch: sections/{section}.npz has '
            f"{digest[:16]}..., its json records "
            f"{str(info.get('npz_sha256'))[:16]}...")
    if digest != entry.get('npz_sha256'):
        raise LabelProblem(
            f'{section}: sha256 mismatch: sections/{section}.npz has '
            f"{digest[:16]}..., the manifest records "
            f"{str(entry.get('npz_sha256'))[:16]}...")
    try:
        with np.load(npz_path, allow_pickle=False) as z:
            arrays = {key: z[key] for key in z.files if key in (
                'id64', 'cluster', 'total_counts', 'n_genes')}
    except Exception as e:   # truncated, not an npz
        raise LabelProblem(f'{section}: sections/{section}.npz cannot be '
                           f'read ({type(e).__name__}: {e})') from None
    ids, cluster = arrays.get('id64'), arrays.get('cluster')
    if ids is None or cluster is None:
        raise LabelProblem(f'{section}: sections/{section}.npz has no id64 '
                           f'or cluster array ({sorted(arrays)})')
    if ids.dtype == np.int64:
        ids = ids.view(np.uint64)
    if (ids.dtype != np.uint64 or ids.ndim != 1
            or not np.issubdtype(cluster.dtype, np.integer)
            or cluster.shape != ids.shape or len(ids) != info['n_cells']):
        raise LabelProblem(
            f'{section}: sections/{section}.npz: id64 {ids.dtype} '
            f'{ids.shape} and cluster {cluster.dtype} {cluster.shape}, '
            f"expected uint64 and integer arrays of {info['n_cells']} cells")
    if len(ids) > 1 and not bool(np.all(ids[1:] > ids[:-1])):
        raise LabelProblem(f'{section}: the id64 of sections/{section}.npz '
                           'are not strictly ascending (unsorted or '
                           'duplicate cell ids)')
    cluster = cluster.astype(np.int64)
    if int(cluster.min()) < 0 or int(cluster.max()) >= k:
        raise LabelProblem(f'{section}: sections/{section}.npz has cluster '
                           f'labels outside 0..{k - 1}')
    counts = np.bincount(cluster, minlength=k)
    if counts.tolist() != sizes:
        raise LabelProblem(f'{section}: the cluster sizes of sections/'
                           f'{section}.npz {counts.tolist()[:10]} are not '
                           f"those of its json {sizes[:10]}")
    warnings, differing = [], []
    order = None
    for key, column in (('median_total_counts', 'total_counts'),
                        ('median_n_genes', 'n_genes')):
        values = arrays.get(column)
        if values is None or values.shape != ids.shape:
            warnings.append(f'{section}: the npz has no {column} per cell '
                            '(medians not recomputed)')
            continue
        values = values.astype(np.float64)
        if not _close(np.median(values), info[key]):
            differing.append(f'section {key} {info[key]}, the npz gives '
                             f'{float(np.median(values))}')
        if order is None:
            order = np.argsort(cluster, kind='stable')
        parts = np.split(values[order], np.cumsum(counts)[:-1])
        differing += [f'cluster {c} {key} {clusters[c][key]}, the npz gives '
                      f'{float(np.median(part))}'
                      for c, part in enumerate(parts)
                      if not _close(np.median(part), clusters[c][key])]
    if differing:
        raise LabelProblem(
            f'{section}: the medians of sections/{section}.json are not '
            f'those of its npz (the json does not describe its cells; the '
            f'low-quality flags read them): {"; ".join(differing[:4])}'
            + (f' ... ({len(differing)} medians)' if len(differing) > 4
               else ''))
    return {'info': info, 'id64': ids, 'cluster': cluster.astype(np.int32),
            'npz_sha256': digest, 'json_sha256': sha256(json_path),
            'warnings': warnings}


def label_clusters_of(labels_dir, section, ids):
    """The cluster each id64 of `ids` has in sections/<section>.npz, read
    again from the file (not through read_section_labels); -1 for an id the
    file does not hold."""
    path = os.path.join(labels_dir, 'sections', f'{section}.npz')
    with np.load(path, allow_pickle=False) as z:
        label_ids, cluster = z['id64'], z['cluster']
    if label_ids.dtype == np.int64:
        label_ids = label_ids.view(np.uint64)
    ids = np.asarray(ids, dtype=np.uint64)
    if not len(label_ids):
        return np.full(len(ids), -1, dtype=np.int64)
    at = np.minimum(np.searchsorted(label_ids, ids), len(label_ids) - 1)
    return np.where(label_ids[at] == ids, cluster[at].astype(np.int64), -1)


def check_clusters_read_back(labels_dir, split, sections, rows, sec_codes,
                             assigned, ids):
    """
    Refuses (Failure) unless each of the corpus `rows` read back is in the
    cluster its cell id (id64 `ids`, read back through the corpus) has in its
    section's label file: `assigned` is the job's cluster of the row (within
    the section sections[sec_codes]). The label files are read again, so
    this checks the assignment of labels to rows, which the counts, the
    coupling and the tables cannot see (they hold for any partition of a
    section).
    """
    label = np.empty(len(rows), dtype=np.int64)
    for s in np.unique(sec_codes).tolist():
        at = np.flatnonzero(sec_codes == s)
        label[at] = label_clusters_of(labels_dir, sections[s], ids[at])
    bad = np.flatnonzero(label != assigned)
    if len(bad):
        raise Failure(
            f'{split}: {len(bad)} of the {len(rows)} rows read back are not '
            'in the cluster their cell id has in the label files (the labels '
            'were given to other rows than their cells):' + _listed(
                f'row {int(rows[i])} ({sections[int(sec_codes[i])]}): '
                f'cluster {int(assigned[i])}, the label file '
                f"{int(label[i]) if label[i] >= 0 else 'has no such cell'}"
                for i in bad))


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _write_json(path, obj):
    write_atomic(path, lambda f: f.write(
        (json.dumps(obj, indent=2) + '\n').encode()))


def _file_entry(path):
    return {'file': os.path.basename(path), 'size_bytes':
            os.path.getsize(path), 'sha256': sha256(path)}


def _fmt(value, digits=6):
    return '' if value is None else f'{float(value):.{digits}f}'


def _num(value):
    """A json number as written there (repr of a float: exact)."""
    return repr(value) if isinstance(value, float) else str(value)


def _bool(value):
    return 'true' if value else 'false'


def _listed(items):
    items = list(items)
    head = '\n  '.join(str(i) for i in items[:MAX_LISTED])
    more = (f'\n  ... and {len(items) - MAX_LISTED} more'
            if len(items) > MAX_LISTED else '')
    return '\n  ' + head + more


def _quantiles(values):
    if not len(values):
        return None
    q = np.quantile(np.asarray(values, dtype=np.float64), BOOST_QUANTILES)
    return {f'q{int(round(p * 100)):02d}': round(float(v), 6)
            for p, v in zip(BOOST_QUANTILES, q)}


def _share(part, whole):
    return round(part / whole, 6) if whole else None


def _write_tsv(path, columns, rows):
    text = '\t'.join(columns) + '\n' + ''.join(
        '\t'.join(sts._tsv_cell(row[c]) for c in columns) + '\n'
        for row in rows)
    write_atomic(path, lambda fh: fh.write(text.encode('utf-8')))


def _read_tsv(path):
    """The rows of a table written by _write_tsv (lines split at '\\n')."""
    with open(path, encoding='utf-8', newline='') as fh:
        lines = [line for line in fh.read().split('\n') if line]
    header = lines[0].split('\t') if lines else []
    if any(len(line.split('\t')) != len(header) for line in lines):
        raise Failure(f"'{path}' has rows of another width than its header.")
    return [dict(zip(header, line.split('\t'))) for line in lines[1:]]


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tokenized_data_folder_path', required=True,
                   help='The corpus (.dataset folder).')
    p.add_argument('--tokenizer_folder_path', required=True,
                   help='Folder of the parent and baseline splits and the '
                        "parent's lengths lists.")
    p.add_argument('--output_folder_path', default=None,
                   help='Default: --tokenizer_folder_path.')
    p.add_argument('--labels_folder_path', required=True,
                   help="The clustering job's labels folder (manifest.json, "
                        'sections/<section>.npz and .json).')
    p.add_argument('--parent_split', default='train',
                   help='The parent split (default: train).')
    p.add_argument('--baseline_split', default='train_sub1pct',
                   help='The baseline subset whose per-section counts are '
                        'kept (default: train_sub1pct).')
    p.add_argument('--alpha', default=DEFAULT_ALPHA,
                   help='Cluster weights N_c ** alpha, 0 <= alpha <= 1 '
                        f'(default {DEFAULT_ALPHA}; 1 = proportional, 0 = '
                        'equal).')
    p.add_argument('--max_boost', default=DEFAULT_MAX_BOOST,
                   help='Cap of a cluster: max_boost x its proportional share '
                        f'(default {DEFAULT_MAX_BOOST}; > 0; below 1 the caps '
                        'cannot hold every section and are dropped there).')
    p.add_argument('--low_quality_ratio', default=DEFAULT_LOW_QUALITY_RATIO,
                   help='A cluster whose median genes or counts are below '
                        "this x the section's median keeps its proportional "
                        'share '
                        f'(default {DEFAULT_LOW_QUALITY_RATIO}; 0 <= ratio <= '
                        '1, 0 = no guard).')
    p.add_argument('--seed', type=int, default=0,
                   help='Seed of the cell keys and the tie order (default 0: '
                        "the baseline's keys, for the coupled draw).")
    p.add_argument('--layouts', nargs='+', default=list(DEFAULT_LAYOUTS),
                   metavar='NxG',
                   help='<neighbours>x<genes> layouts whose parent lists are '
                        f"subset (default: {' '.join(DEFAULT_LAYOUTS)}); "
                        'ignored for padded corpora.')
    p.add_argument('--workers', type=int, default=32,
                   help='Processes scanning the arrow files (default 32; 1 '
                        'scans in this process).')
    p.add_argument('--overwrite', action='store_true',
                   help='Replace existing outputs (each file atomically).')
    p.add_argument('--dry_run', action='store_true',
                   help='Run every step and check, write nothing.')
    return p.parse_args(argv)


def _settings(args):
    """The checked settings and the split name."""
    for flag, value in (('--parent_split', args.parent_split),
                        ('--baseline_split', args.baseline_split)):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value or ''):
            raise Failure(f'{flag} {value!r}: use letters, digits, _ . -.')
    if args.parent_split == args.baseline_split:
        raise Failure('--baseline_split is the parent split.')
    if not 0 <= args.seed < 2 ** 63:
        raise Failure(f'--seed {args.seed}: use 0 <= seed < 2**63.')
    if args.workers < 1:
        raise Failure(f'--workers {args.workers}: use 1 or more.')
    alpha = _decimal(args.alpha, '--alpha', 0, 1)
    max_boost = _decimal(args.max_boost, '--max_boost', 0, low_open=True)
    ratio = _decimal(args.low_quality_ratio, '--low_quality_ratio', 0, 1)
    split = cluster_split_name(args.baseline_split, alpha, max_boost, ratio,
                               args.seed)
    return {'alpha': alpha, 'max_boost': max_boost,
            'low_quality_ratio': ratio, 'seed': args.seed, 'split': split}


def _output_paths(out_dir, name, split, layouts):
    split_path = os.path.join(out_dir, f'{name}_precomputed_split_{split}.pkl')
    return {
        'split': split_path,
        'record': split_path + '.json',
        'lengths': {lay['name']: os.path.join(
            out_dir, f"{name}_n_nonzero_tokens_{split}_{lay['name']}.pkl")
            for lay in layouts},
        'sections': os.path.join(
            out_dir, f'{name}_clusterstrat_{split}_sections.tsv'),
        'clusters': os.path.join(
            out_dir, f'{name}_clusterstrat_{split}_clusters.tsv'),
        'summary': os.path.join(
            out_dir, f'{name}_clusterstrat_{split}_summary.json'),
    }


# ---------------------------------------------------------------------------
# Steps of the job
# ---------------------------------------------------------------------------

def _parent_list_records(layouts, parent_lists, corpus, n_rows, parent_path,
                         parent_sha256, parent_size, corpus_record_sha256):
    """The records of the parent lists, which must name the corpus, the
    parent split (by sha256, else size) and their layout (as
    subsample_train_split.py checks them); the layouts whose record names
    another corpus record (a warning)."""
    records, other = {}, []
    for lay in layouts:
        key = lay['name']
        rec = sts._read_json(parent_lists[key] + '.json')
        problems = []
        if rec.get('format') != LENGTHS_FORMAT:
            problems.append(f"format {rec.get('format')!r}")
        if os.path.realpath(str(rec.get('tokenized_data_folder_path'))) != \
                os.path.realpath(corpus):
            problems.append(f"corpus {rec.get('tokenized_data_folder_path')}")
        if rec.get('corpus_n_rows') not in (None, n_rows):
            problems.append(f"corpus_n_rows {rec.get('corpus_n_rows')}, the "
                            f'corpus has {n_rows:,} rows')
        recorded = str(rec.get('precomputed_split'))
        if not (os.path.realpath(recorded) == os.path.realpath(parent_path)
                or os.path.basename(recorded) == os.path.basename(
                    parent_path)):
            problems.append(f'split {recorded}')
        if rec.get('split_sha256'):
            if rec['split_sha256'] != parent_sha256:
                problems.append("split_sha256 is not the parent split's")
        elif rec.get('split_size_bytes') != parent_size:
            problems.append(f"split_size_bytes {rec.get('split_size_bytes')},"
                            f' the parent split has {parent_size}')
        recorded_layout = rec.get('layout') or {}
        if any(recorded_layout.get(k) != lay[k] for k in LAYOUT_KEYS):
            problems.append(f'layout {recorded_layout}')
        if problems:
            raise Failure(f"'{parent_lists[key]}' was not made for this "
                          'corpus, parent split and layout:'
                          + _listed(problems))
        if (rec.get('corpus_record_sha256') and corpus_record_sha256
                and rec['corpus_record_sha256'] != corpus_record_sha256):
            other.append(key)
        records[key] = rec
    return records, other


def _check_parent_lists(layouts, parent_lists, records, parent_rows, ds,
                        check_n_nonzero_tokens):
    """Before the scan: each parent list has one entry per parent row and
    its record's sum, and passes TERRA's check_n_nonzero_tokens at evenly
    spaced parent rows. Returns the lists' sha256, sums and means."""
    stats = {}
    if not layouts:
        return stats
    check = sts._evenly_spaced(len(parent_rows))
    check_ds = ds.select(parent_rows[check].tolist())
    for lay in layouts:
        key = lay['name']
        full, digest = sts._read_list(parent_lists[key])
        rec = records[key]
        if not len(full) == len(parent_rows) == rec.get('n_cells'):
            raise Failure(f"'{parent_lists[key]}' has {len(full):,} entries "
                          f"(record: n_cells {rec.get('n_cells')}), the "
                          f'parent split {len(parent_rows):,} rows.')
        total = int(full.sum(dtype=np.int64))
        if rec.get('sum') not in (None, total):
            raise Failure(f"'{parent_lists[key]}': its entries sum to "
                          f"{total}, its record says {rec['sum']}.")
        try:
            check_n_nonzero_tokens(full[check].tolist(), check_ds,
                                   n_check=len(check), **layout_kwargs(lay))
        except ValueError as e:
            raise Failure(f"'{parent_lists[key]}': {e}") from None
        stats[key] = {'sha256': digest, 'sum': total,
                      'mean': float(full.mean()),
                      'size_bytes': os.path.getsize(parent_lists[key]),
                      'created': rec.get('created')}
    return stats


def _read_split(reader, path, ds, what):
    """A split through TERRA (identity check against the corpus): its rows
    (strictly ascending within the corpus) and its record."""
    try:
        indices, record = reader(path, ds)
    except ValueError as e:
        raise Failure(f'{what} does not fit the corpus: {e}') from None
    except Exception as e:   # truncated, or not a pickle
        raise Failure(f'{what} cannot be read ({type(e).__name__}: {e}).') \
            from None
    if record is None:
        raise Failure(f'{what} is a bare list (no TERRA record).')
    rows = sts._rows_array(indices, what)
    del indices
    if len(rows) == 0:
        raise Failure(f'{what} has no rows.')
    if rows[0] < 0 or rows[-1] >= len(ds) or np.any(np.diff(rows) <= 0):
        raise Failure(f'{what}: its rows are not strictly increasing within '
                      'the corpus.')
    return rows, {k: v for k, v in record.items() if k != 'indices'}


def _scan(files, n_rows, workers):
    """
    One pass over the cell ids of the corpus's arrow files
    (subsample_train_split.scan_file, files in parallel): the sorted section
    names (TERRA's batch ids, natural order), each row's section code and the
    id64 of its cell id, in corpus row order.
    """
    t0 = time.time()
    tasks = [(i, f, []) for i, f in enumerate(files)]
    results = [None] * len(files)
    step = max(1, len(files) // 40)
    done = rows_done = 0
    with scanner(workers) as imap:
        for res in imap(scan_file, tasks):
            results[res['index']] = res
            done += 1
            rows_done += res['n_rows']
            if done % step == 0 or done == len(files):
                elapsed = time.time() - t0
                logger.info(f'{done:,}/{len(files):,} files, {rows_done:,} '
                            f'rows, {elapsed:.0f} s elapsed, '
                            f'~{elapsed / done * (len(files) - done):.0f} s '
                            'left')
    bad = [r for r in results if r['n_null'] or r['n_no_separator']]
    if bad:
        raise Failure(
            'cell ids without a batch id (null, or no "_"): '
            + '; '.join(f"{os.path.basename(r['path'])}: {r['n_null']} null,"
                        f" {r['n_no_separator']} without '_' "
                        f"{r['examples']}" for r in bad[:5]))
    offsets = np.cumsum([0] + [r['n_rows'] for r in results])
    if int(offsets[-1]) != n_rows:
        raise Failure(f'the files hold {int(offsets[-1]):,} rows, the corpus '
                      f'{n_rows:,}.')
    names = sorted(set().union(*(r['names'] for r in results)),
                   key=sts.natural_key)
    code_of = {s: i for i, s in enumerate(names)}
    sec_all = np.empty(n_rows, dtype=np.int32)
    id_all = np.empty(n_rows, dtype=np.uint64)
    for i, r in enumerate(results):
        a, b = int(offsets[i]), int(offsets[i + 1])
        if b > a:
            local = np.array([code_of[s] for s in r['names']], dtype=np.int32)
            sec_all[a:b] = local[r['codes']]
            id_all[a:b] = r['id64']
        results[i] = None
    logger.info(f'cell ids of {n_rows:,} rows scanned in '
                f'{time.time() - t0:.0f} s with {workers} workers')
    return names, sec_all, id_all


def _row_ranges(parent_rows, sec, n_sec):
    """Per section, the half-open corpus row ranges of its parent rows (runs
    of consecutive corpus rows of the section)."""
    starts = np.flatnonzero(np.r_[True, (sec[1:] != sec[:-1])
                                  | (np.diff(parent_rows) != 1)])
    ends = np.r_[starts[1:], len(sec)]
    ranges = [[] for _ in range(n_sec)]
    for a, b in zip(starts.tolist(), ends.tolist()):
        ranges[int(sec[a])].append((int(parent_rows[a]),
                                    int(parent_rows[b - 1]) + 1))
    return ranges


def _baseline_record(path, baseline_path, baseline_sha256):
    """The baseline's record (subsample_train_split.py), if it has one: it
    must name the baseline file. None without one."""
    if not os.path.isfile(path):
        return None
    rec = sts._read_json(path)
    found = rec.get('format') if isinstance(rec, dict) else None
    if found != sts.RECORD_FORMAT:
        raise Failure(f"'{path}' is not a record of subsample_train_split.py "
                      f'(format {found!r}).')
    if rec.get('split_sha256') != baseline_sha256:
        raise Failure(f"'{path}' does not name the baseline split file "
                      f"'{baseline_path}' (split_sha256): the baseline was "
                      'rewritten after its record; rebuild it or remove the '
                      'stale record.')
    return rec


# ---------------------------------------------------------------------------
# The job
# ---------------------------------------------------------------------------

def run(args, command):
    import datasets
    from terra.datasets.compact import check_n_nonzero_tokens, is_compact
    from terra.datasets.utils import (PRECOMPUTED_SPLIT_FORMAT,
                                      _batch_ids_from_cell_ids,
                                      save_precomputed_split)
    from terra.tokenizers.params import (TOKENIZER_PARAMS_FILE,
                                         read_tokenizer_params)

    cfg = _settings(args)
    split = cfg['split']
    alpha, max_boost = cfg['alpha'], cfg['max_boost']
    ratio, seed = cfg['low_quality_ratio'], cfg['seed']
    corpus = os.path.abspath(args.tokenized_data_folder_path.rstrip('/'))
    name = os.path.basename(corpus)
    if name.endswith('.dataset'):
        name = name[:-len('.dataset')]
    tok_dir = os.path.abspath(args.tokenizer_folder_path)
    out_dir = os.path.abspath(args.output_folder_path or tok_dir)
    labels_dir = os.path.abspath(args.labels_folder_path)
    if not os.path.isdir(corpus):
        raise Failure(f"the corpus '{corpus}' is not a folder.")

    # ---- the corpus's storage format and layouts, from its record
    record = read_tokenizer_params(corpus)
    n_neighs = model_input_size = stride = None
    if record is None:
        storage_format = 'padded'
        logger.warning(f"'{corpus}' has no {TOKENIZER_PARAMS_FILE}: treated "
                       'as a padded corpus (split and tables only).')
        record = {}
    else:
        storage_format = record.get('storage_format', 'padded')
        n_neighs = record.get('n_neighs')
        model_input_size = record.get('model_input_size')
        if n_neighs and model_input_size:
            stride = int(model_input_size / (int(n_neighs) + 1))
    if storage_format not in ('padded', 'compact'):
        raise Failure(f'unknown storage_format {storage_format!r} in the '
                      f"record of '{corpus}'.")
    layouts = []
    if storage_format == 'compact':
        if (record.get('tokenizer') != 'CellGraphTokenizer' or not n_neighs
                or not model_input_size):
            raise Failure(
                f"'{corpus}' is compact, but its record has no k-NN layout "
                f"(tokenizer {record.get('tokenizer')!r}, n_neighs "
                f'{n_neighs!r}, model_input_size {model_input_size!r}).')
        try:
            layouts = [parse_layout(t, int(n_neighs), stride)
                       for t in args.layouts]
        except ValueError as e:
            raise Failure(str(e)) from None
        if len({lay['name'] for lay in layouts}) != len(layouts):
            raise Failure('--layouts lists a layout twice.')
    else:
        logger.warning('a padded corpus: no lengths lists are written.')

    # ---- inputs and outputs; nothing of the corpus is read before the
    # overwrite guard
    def tok_file(tail):
        return os.path.join(tok_dir, name + tail)
    parent, baseline = args.parent_split, args.baseline_split
    parent_path = tok_file(f'_precomputed_split_{parent}.pkl')
    baseline_path = tok_file(f'_precomputed_split_{baseline}.pkl')
    baseline_record_path = baseline_path + '.json'
    baseline_composition_path = tok_file(
        f'_subsample_{baseline}_composition.tsv')
    parent_lists = {lay['name']: tok_file(
        f"_n_nonzero_tokens_{parent}_{lay['name']}.pkl") for lay in layouts}
    paths = _output_paths(out_dir, name, split, layouts)
    outputs = [paths['split'], paths['record'], paths['sections'],
               paths['clusters'], paths['summary'],
               *[q for p in paths['lengths'].values()
                 for q in (p, p + '.json')]]
    if not os.path.isdir(out_dir):
        raise Failure(f"--output_folder_path '{out_dir}' is not a folder.")
    if not os.access(out_dir, os.W_OK):
        if not args.dry_run:
            raise Failure(f"--output_folder_path '{out_dir}' is not "
                          'writable.')
        logger.warning(f"--output_folder_path '{out_dir}' is not writable: "
                       'the run without --dry_run would stop here.')
    existing = [p for p in outputs if os.path.lexists(p)]
    if existing and not args.overwrite:
        raise Failure('outputs exist (--overwrite replaces them):'
                      + _listed(existing))
    inputs = [parent_path, baseline_path, baseline_record_path,
              baseline_composition_path,
              *[q for p in parent_lists.values() for q in (p, p + '.json')]]
    clash = {os.path.realpath(p) for p in outputs} & {
        os.path.realpath(p) for p in inputs}
    if clash:
        raise Failure(f'an output would replace an input: {sorted(clash)}')
    for what, path in (('parent split', parent_path),
                       ('baseline split', baseline_path)):
        if not os.path.isfile(path):
            raise Failure(f"the {what} '{path}' does not exist.")
    missing = [k for k, p in parent_lists.items()
               if not (os.path.isfile(p) and os.path.isfile(p + '.json'))]
    if missing:
        raise Failure(f'the parent split has no lengths list (+ .json) of '
                      f'the layouts {missing} in {tok_dir}; --layouts narrows '
                      'the set.')
    manifest, manifest_sha256 = read_manifest(labels_dir)
    logger.info(f"labels '{labels_dir}': {manifest['n_sections']} sections, "
                f"{manifest['n_cells']:,} cells")

    # ---- the corpus
    t0 = time.time()
    ds = datasets.load_from_disk(corpus)
    if is_compact(ds) != (storage_format == 'compact'):
        raise Failure(
            f"the columns of '{corpus}' are those of the "
            f"{'compact' if is_compact(ds) else 'padded'} format, its record "
            f'says {storage_format!r}.')
    if 'cell_id' not in ds.column_names:
        raise Failure(f"'{corpus}' has no cell_id column.")
    if getattr(ds, '_indices', None) is not None:
        raise Failure(f"'{corpus}' has an indices mapping; give a corpus "
                      'saved without one.')
    files = [f['filename'] for f in ds.cache_files]
    if not files:
        raise Failure(f"'{corpus}' is not memory-mapped from arrow files.")
    logger.info(f'{len(ds):,} rows in {len(files):,} files '
                f'({time.time() - t0:.0f} s)')

    # ---- the parent lists' records (no corpus pass)
    parent_size, parent_sha256 = (os.path.getsize(parent_path),
                                  sha256(parent_path))
    corpus_record_path = os.path.join(corpus, TOKENIZER_PARAMS_FILE)
    corpus_record_sha256 = (sha256(corpus_record_path)
                            if os.path.isfile(corpus_record_path) else None)
    list_records, other_corpus_record = _parent_list_records(
        layouts, parent_lists, corpus, len(ds), parent_path, parent_sha256,
        parent_size, corpus_record_sha256)
    if other_corpus_record:
        logger.warning(
            f'the records of the parent lists {other_corpus_record} name '
            f'another {TOKENIZER_PARAMS_FILE} of the corpus: the corpus '
            'record changed after the lists were counted (the lists are '
            'checked against the corpus rows below).')

    # ---- the parent and baseline splits, through TERRA
    t0 = time.time()
    reader = sts._split_reader()
    what = f"the parent split '{parent_path}'"
    parent_rows, parent_record = _read_split(reader, parent_path, ds, what)
    excluded_ids = parent_record.get('excluded_batch_ids')
    if excluded_ids is None:
        raise Failure(f'{what} records no excluded_batch_ids: the new split '
                      'passes on the held-out batches it excludes (training '
                      'then trusts the record).')
    excluded_ids = sorted(str(b) for b in excluded_ids)
    n_par = len(parent_rows)
    what_b = f"the baseline split '{baseline_path}'"
    base_rows, _ = _read_split(reader, baseline_path, ds, what_b)
    if not sts._is_subset(base_rows, parent_rows):
        at = np.minimum(np.searchsorted(parent_rows, base_rows), n_par - 1)
        outside = base_rows[parent_rows[at] != base_rows]
        raise Failure(f'{what_b} is not a subset of the parent split: '
                      f'{len(outside):,} of its {len(base_rows):,} rows are '
                      f'not in {parent} (e.g. rows {outside[:5].tolist()}).')
    base_pos = np.searchsorted(parent_rows, base_rows)
    baseline_size, baseline_sha256 = (os.path.getsize(baseline_path),
                                      sha256(baseline_path))
    base_rec = _baseline_record(baseline_record_path, baseline_path,
                                baseline_sha256)
    logger.info(f'parent {parent}: {n_par:,} rows, {len(excluded_ids)} '
                f'excluded batch ids; baseline {baseline}: '
                f'{len(base_rows):,} rows ({time.time() - t0:.0f} s)')
    heldout_note = None
    try:
        from heldout_batch_ids import TEST_BATCH_IDS, VAL_BATCH_IDS
        heldout = set(VAL_BATCH_IDS) | set(TEST_BATCH_IDS)
        heldout_note = heldout <= set(excluded_ids)
        if not heldout_note:
            logger.warning(
                f'{what} does not exclude all {len(heldout)} held-out batch '
                'ids of heldout_batch_ids.py: a training config whose '
                'val_batch_ids / test_batch_ids are not all among them makes '
                'every rank scan every cell id at start-up.')
    except ImportError:
        pass
    coupling_expected = None
    if base_rec is not None:
        sampling = base_rec.get('sampling') or {}
        coupling_expected = (sampling.get('seed') == seed and
                             sampling.get('key_version') == KEY_VERSION)
        if not coupling_expected:
            logger.warning(
                f"the baseline's record names seed {sampling.get('seed')!r} "
                f"and keys {sampling.get('key_version')!r}, this job seed "
                f'{seed} and {KEY_VERSION}: the subsets are not coupled '
                '(other cells within clusters).')
        if (base_rec.get('parent') or {}).get('sha256') != parent_sha256:
            logger.warning(f"the baseline's record names another parent "
                           f"split file than '{parent_path}' (sha256).")
    else:
        logger.warning(f"the baseline has no record '{baseline_record_path}':"
                       ' its seed is unknown, the coupling is measured, not '
                       'checked.')

    # ---- the parent lists, before the scan
    t0 = time.time()
    list_stats = _check_parent_lists(layouts, parent_lists, list_records,
                                     parent_rows, ds, check_n_nonzero_tokens)
    if layouts:
        logger.info(f'{len(layouts)} parent lengths lists read and checked '
                    f'({time.time() - t0:.0f} s)')

    # ---- one pass over the cell ids
    names, sec_all, id_all = _scan(files, len(ds), args.workers)
    positions = np.asarray(parent_record['identity_positions'],
                           dtype=np.int64)
    if not np.array_equal(id_all[positions], sts.id64_many(
            parent_record['identity_cell_ids'])):
        raise Failure('the scan does not hold the corpus cells at the rows '
                      "of the parent's identity record (file order?).")
    excluded_set = set(excluded_ids)
    name_excluded = np.array([s in excluded_set for s in names], dtype=bool)
    expected_rows = np.flatnonzero(~name_excluded[sec_all])
    if not np.array_equal(expected_rows, parent_rows):
        raise Failure(f'{what} is not the corpus rows outside its excluded '
                      f'batch ids ({len(expected_rows):,} such rows, the '
                      f'split has {n_par:,}).')
    del expected_rows

    # ---- strata: the parent's sections, the baseline's quotas
    par_sec = sec_all[parent_rows]
    counts = np.bincount(par_sec, minlength=len(names))
    used = np.flatnonzero(counts)
    remap = np.full(len(names), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    sec = remap[par_sec]
    del par_sec
    sections = [names[i] for i in used]
    sizes = [int(n) for n in counts[used]]
    n_sec = len(sections)
    quotas = np.bincount(sec[base_pos], minlength=n_sec).astype(np.int64)
    total = int(quotas.sum())
    ranges = _row_ranges(parent_rows, sec, n_sec)
    quotas_sha256 = hashlib.sha256(''.join(
        f'{s}\t{n}\t{q}\n' for s, n, q in zip(sections, sizes,
                                              quotas.tolist())).encode()
                                   ).hexdigest()
    if base_rec is not None and (base_rec.get('parent') or {}).get(
            'sha256') == parent_sha256:
        recorded = (base_rec.get('sampling') or {}).get('quotas_sha256')
        if recorded != quotas_sha256:
            raise Failure(
                "the baseline's cells per section (recounted from its rows) "
                "are not the quotas of its record (quotas_sha256): the scan's "
                'sections are not those the baseline was made with.')
    no_baseline = [s for s, q in zip(sections, quotas.tolist()) if q == 0]
    if no_baseline:
        logger.warning(f'{len(no_baseline)} parent sections have no baseline '
                       f'cell and none in the new subset: {no_baseline[:5]}')
    logger.info(f'{n_par:,} parent rows in {n_sec} sections; the baseline '
                f'{total:,} rows')

    # ---- the labels: every parent section, its cell ids exactly the
    # section's parent cells
    t0 = time.time()
    manifest_sections = manifest['sections']
    absent = [s for s in sections if s not in manifest_sections]
    if absent:
        raise Failure(f'the labels have no section {absent[:MAX_LISTED]} '
                      f'({len(absent)} of the {n_sec} parent sections are '
                      'not in manifest.json): cluster them first.')
    extra = sorted(set(manifest_sections) - set(sections), key=sts.natural_key)
    if extra:
        logger.warning(f'{len(extra)} labelled sections are not parent '
                       f'sections (ignored): {extra[:5]}')
    id_par = id_all[parent_rows]
    order_id = np.lexsort((id_par, sec))
    sec_start = np.zeros(n_sec + 1, dtype=np.int64)
    np.cumsum(np.asarray(sizes, dtype=np.int64), out=sec_start[1:])
    gcl = np.full(n_par, -1, dtype=np.int32)
    labels, problems, warnings = [], [], []
    offset = 0
    offsets = []
    for s, section in enumerate(sections):
        offsets.append(offset)
        try:
            lab = read_section_labels(labels_dir, section,
                                      manifest_sections[section])
        except LabelProblem as e:
            problems.append(str(e))
            labels.append(None)
            continue
        pos = order_id[sec_start[s]:sec_start[s + 1]]
        ids = id_par[pos]
        duplicates = int(np.count_nonzero(ids[1:] == ids[:-1]))
        if duplicates:
            problems.append(f'{section}: {duplicates} parent rows share a '
                            'cell id (id64) with another row of the section: '
                            'labels keyed by cell id cannot be assigned')
        elif len(lab['id64']) != len(ids) or not np.array_equal(lab['id64'],
                                                                 ids):
            common = int(np.intersect1d(lab['id64'], ids,
                                        assume_unique=True).size)
            problems.append(
                f"{section}: the labels' cell ids are not the section's "
                f"parent cells: {len(lab['id64']):,} labelled cells, "
                f'{len(ids):,} parent rows, {common:,} in common')
        else:
            gcl[pos] = offset + lab['cluster']
        warnings += lab['warnings']
        k = lab['info']['n_clusters']
        labels.append({'info': lab['info'], 'npz_sha256': lab['npz_sha256'],
                       'json_sha256': lab['json_sha256']})
        offset += k
    offsets.append(offset)
    del order_id
    if problems:
        raise Failure(f'{len(problems)} sections whose labels do not fit '
                      '(the cluster labels of the clustering job, keyed by '
                      'cell id):' + _listed(problems))
    if int(gcl.min()) < 0:
        raise AssertionError('a parent row without a cluster.')
    n_clusters_total = offset
    if warnings:
        logger.warning(f'{len(warnings)} label medians could not be '
                       'recomputed from the npz (the allocation reads the '
                       "json's):" + _listed(warnings))
    sections_sha256 = hashlib.sha256(''.join(
        f"{s}\t{lab['npz_sha256']}\t{lab['json_sha256']}\n"
        for s, lab in zip(sections, labels)).encode()).hexdigest()
    plan_path = os.path.join(labels_dir, 'plan.json')
    plan_sha256 = sha256(plan_path) if os.path.isfile(plan_path) else None
    logger.info(f'labels of {n_sec} sections read and checked: '
                f'{n_clusters_total:,} clusters ({time.time() - t0:.0f} s)')

    # ---- allocation per section
    alloc = []
    for s, section in enumerate(sections):
        info = labels[s]['info']
        clusters = info['clusters']
        csizes = [c['size'] for c in clusters]
        low = low_quality_clusters(clusters, info, ratio)
        rank = cluster_tie_ranks(section, len(clusters), seed)
        a = allocate_section(int(quotas[s]), csizes, low, alpha, max_boost,
                             rank)
        a.update(sizes=csizes, low_quality=low, tie_rank=rank)
        alloc.append(a)
    n_alloc = np.zeros(n_clusters_total, dtype=np.int64)
    for s, a in enumerate(alloc):
        n_alloc[offsets[s]:offsets[s + 1]] = a['n']

    # ---- the cells: within a cluster, the smallest keys (ties by row)
    t0 = time.time()
    keys = sts.row_keys(id_par, seed)
    order = np.lexsort((keys, gcl))
    sorted_gcl = gcl[order]
    sorted_keys = keys[order]
    duplicate_keys = int(np.count_nonzero(
        (sorted_keys[1:] == sorted_keys[:-1])
        & (sorted_gcl[1:] == sorted_gcl[:-1])))
    del sorted_keys, keys
    if duplicate_keys:
        logger.warning(f'{duplicate_keys} cells share a key with another cell '
                       'of their cluster; they are ordered by row.')
    cluster_sizes = np.bincount(gcl, minlength=n_clusters_total)
    starts = np.zeros(n_clusters_total, dtype=np.int64)
    np.cumsum(cluster_sizes[:-1], out=starts[1:])
    rank = np.empty(n_par, dtype=np.int64)
    rank[order] = np.arange(n_par, dtype=np.int64) - starts[sorted_gcl]
    del order, sorted_gcl
    new_pos = np.flatnonzero(rank < n_alloc[gcl])
    # the coupling: the baseline's m_c cells of every cluster are its m_c
    # smallest keys (as the new n_c cells are)
    m_base = np.bincount(gcl[base_pos], minlength=n_clusters_total)
    coupled = bool(np.all(rank[base_pos] < m_base[gcl[base_pos]]))
    del rank
    rows = parent_rows[new_pos]
    logger.info(f'{len(rows):,} rows selected ({time.time() - t0:.0f} s)')

    # ---- checks of the selection
    problems = sts._row_problems(
        rows, total, quotas.tolist(), parent_rows, remap, sec_all,
        name_excluded, 1 if total and int(quotas.min()) > 0 else 0)
    if np.any((quotas > 0) & (np.bincount(sec[new_pos], minlength=n_sec)
                              == 0)):
        problems.append('a section of the baseline without cells')
    if not np.array_equal(np.bincount(gcl[new_pos],
                                      minlength=n_clusters_total), n_alloc):
        problems.append('the cells per cluster are not the allocation')
    if problems:
        raise Failure(f'{split}: ' + '; '.join(problems))
    # coupled, the new and the baseline cells of a cluster are its n_c and
    # m_c smallest keys: nested, overlapping in min(n_c, m_c) cells
    in_base = np.zeros(n_par, dtype=bool)
    in_base[base_pos] = True
    overlap = np.bincount(gcl[new_pos[in_base[new_pos]]],
                          minlength=n_clusters_total)
    del in_base
    if coupled and not np.array_equal(overlap, np.minimum(n_alloc, m_base)):
        raise AssertionError('coupled subsets that are not nested.')
    if coupling_expected and not coupled:
        raise Failure(
            f'{split}: the baseline is not, within every cluster, the cells '
            "with the smallest keys: the baseline's record names seed "
            f'{seed} and the keys {KEY_VERSION}, so its rows are not those '
            'that subsample_train_split.py selects with them.')
    # the cell ids of evenly spaced subset rows, read back through the corpus
    picked = sts._evenly_spaced(len(rows))
    check = rows[picked]
    ids = sts._cell_ids_at(ds, check)
    back = [str(b) for b in _batch_ids_from_cell_ids(
        np.asarray(ids, dtype='U'))]
    read_ids = sts.id64_many(ids)
    if not np.array_equal(read_ids, id_all[check]) or back != [
            names[c] for c in sec_all[check]] or any(b in excluded_set
                                                    for b in back):
        raise Failure(f'{split}: the corpus rows read back do not hold the '
                      'cells and sections the scan found, or excluded ones.')
    # and their clusters: those their cell ids have in the label files
    check_sec = sec[new_pos[picked]]
    check_clusters_read_back(
        labels_dir, split, sections, check, check_sec,
        gcl[new_pos[picked]].astype(np.int64)
        - np.asarray(offsets, dtype=np.int64)[check_sec], read_ids)
    logger.info(f'{split}: {len(rows):,} rows checked: the baseline counts '
                f'per section, rows of {parent}, no excluded batch, the '
                f'clusters of {len(check):,} rows read back; overlap with the '
                f'baseline {int(overlap.sum()):,} rows (coupled: {coupled})')

    # ---- lengths lists: the parent's at the subset's positions
    lengths, tokens_new, tokens_base, token_summary, derived_from = \
        {}, {}, {}, {}, {}
    for lay in layouts:
        t1 = time.time()
        key = lay['name']
        full, digest = sts._read_list(parent_lists[key])
        if digest != list_stats[key]['sha256']:
            raise Failure(f"'{parent_lists[key]}' changed while the job ran.")
        sub = full[new_pos]
        check = sts._evenly_spaced(len(sub))
        try:
            check_n_nonzero_tokens(sub[check].tolist(),
                                   ds.select(rows[check].tolist()),
                                   n_check=len(check), **layout_kwargs(lay))
        except ValueError as e:
            raise Failure(f'{split}, layout {key}: {e}') from None
        lengths[key] = sub
        tokens_new[key] = np.bincount(sec[new_pos], weights=sub.astype(
            np.float64), minlength=n_sec).astype(np.int64)
        tokens_base[key] = np.bincount(sec[base_pos], weights=full[
            base_pos].astype(np.float64), minlength=n_sec).astype(np.int64)
        new_sum, base_sum = int(tokens_new[key].sum()), int(
            tokens_base[key].sum())
        token_summary[key] = {
            'new_sum': new_sum, 'baseline_sum': base_sum,
            'ratio': round(new_sum / base_sum, 6) if base_sum else None,
            'new_mean': round(new_sum / len(rows), 4),
            'baseline_mean': round(base_sum / len(base_rows), 4),
            'parent_mean': round(list_stats[key]['mean'], 4)}
        derived_from[key] = {'path': parent_lists[key],
                             'size_bytes': list_stats[key]['size_bytes'],
                             'sha256': digest,
                             'created': list_stats[key]['created']}
        del full
        logger.info(f'{key}: sliced and checked ({time.time() - t1:.0f} s); '
                    f'tokens new / baseline {token_summary[key]["ratio"]}')

    # ---- tables and summary
    sec_new = np.bincount(sec[new_pos], minlength=n_sec)
    sec_overlap = np.zeros(n_sec, dtype=np.int64)
    section_rows, cluster_rows = [], []
    boosts, boosts_other = [], []
    rare = {'n_clusters': 0, 'N': 0, 'base': 0, 'new': 0}
    lowq = {'n_clusters': 0, 'n_sections': 0, 'N': 0, 'base': 0, 'new': 0}
    caps_dropped, n_at_cap, n_whole = [], 0, 0
    single = {'n': 0, 'rows_equal_baseline': 0}
    for s, section in enumerate(sections):
        a, info = alloc[s], labels[s]['info']
        q, n_s = int(quotas[s]), sizes[s]
        lo, hi = offsets[s], offsets[s + 1]
        sec_overlap[s] = int(overlap[lo:hi].sum())
        if a['caps_dropped']:
            caps_dropped.append(section)
        at_cap = sum(r == 'cap' for r in a['rules'])
        n_at_cap += at_cap
        n_whole += sum(r == 'whole' for r in a['rules'])
        if len(a['sizes']) == 1:
            single['n'] += 1
            single['rows_equal_baseline'] += int(sec_overlap[s] == q)
        if any(a['low_quality']):
            lowq['n_sections'] += 1
        for c, n_c in enumerate(a['sizes']):
            g = lo + c
            prop = Fraction(q * n_c, n_s)
            boost = (Fraction(a['n'][c]) / prop) if q else None
            if boost is not None:
                boosts.append(float(boost))
                if not a['low_quality'][c]:
                    boosts_other.append(float(boost))
            if n_c * RARE_SHARE.denominator < n_s * RARE_SHARE.numerator:
                rare['n_clusters'] += 1
                rare['N'] += n_c
                rare['base'] += int(m_base[g])
                rare['new'] += a['n'][c]
            if a['low_quality'][c]:
                lowq['n_clusters'] += 1
                lowq['N'] += n_c
                lowq['base'] += int(m_base[g])
                lowq['new'] += a['n'][c]
            cl = info['clusters'][c]
            cluster_rows.append({
                'section': section, 'cluster': c, 'size': n_c,
                'median_total_counts': _num(cl['median_total_counts']),
                'median_n_genes': _num(cl['median_n_genes']),
                'low_quality': _bool(a['low_quality'][c]),
                'weight': a['weights'][c],
                'cap': '' if a['caps'][c] is None else a['caps'][c],
                'proportional': _fmt(prop), 'n': a['n'][c],
                'boost': _fmt(boost), 'n_baseline': int(m_base[g]),
                'n_overlap': int(overlap[g]), 'rule': a['rules'][c]})
        row = {'section': section, 'N_parent': n_s, 'Q': q,
               'n_clusters': len(a['sizes']),
               'n_low_quality': sum(a['low_quality']), 'N_F': a['N_F'],
               'n_F': a['n_F'], 'caps_dropped': _bool(a['caps_dropped']),
               'n_at_cap': at_cap, 'n_overlap': int(sec_overlap[s]),
               'overlap_share': _fmt(sec_overlap[s] / q if q else None),
               'median_total_counts': _num(info['median_total_counts']),
               'median_n_genes': _num(info['median_n_genes']),
               'first_row': ranges[s][0][0],
               'n_row_ranges': len(ranges[s]),
               'row_ranges': ';'.join(f'{x}:{y}' for x, y in ranges[s])}
        for key in tokens_new:
            row[f'tokens_{key}'] = int(tokens_new[key][s])
            row[f'tokens_{key}_baseline'] = int(tokens_base[key][s])
        section_rows.append(row)
    if sec_new.tolist() != quotas.tolist():
        raise AssertionError('the tables do not hold the quotas.')
    allocation_sha256 = hashlib.sha256(''.join(
        f"{r['section']}\t{r['cluster']}\t{r['size']}\t{r['n']}\n"
        for r in cluster_rows).encode()).hexdigest()
    n_overlap = int(overlap.sum())
    summary = {
        'format': SUMMARY_FORMAT, 'split': split, 'baseline_split': baseline,
        'parent_split': parent, 'n_rows': len(rows),
        'n_parent_rows': n_par, 'n_sections': n_sec,
        'n_clusters': n_clusters_total,
        'settings': {'alpha': str(alpha), 'max_boost': str(max_boost),
                     'low_quality_ratio': str(ratio), 'seed': seed},
        'overlap': {'rows': n_overlap, 'share': _share(n_overlap, len(rows)),
                    'coupled': coupled, 'coupling_expected': coupling_expected,
                    'note': ('coupled: in every cluster the new and the '
                             "baseline's cells are its n_c and m_c "
                             'smallest keys (overlap min(n_c, m_c))')},
        'rare_clusters': {
            'definition': f'clusters of fewer than {RARE_SHARE} of their '
                          "section's cells",
            'n_clusters': rare['n_clusters'],
            'parent_share': _share(rare['N'], n_par),
            'baseline_share': _share(rare['base'], len(base_rows)),
            'new_share': _share(rare['new'], len(rows))},
        'low_quality': {
            'rule': LOW_QUALITY_RULE, 'n_clusters': lowq['n_clusters'],
            'n_sections': lowq['n_sections'],
            'parent_share': _share(lowq['N'], n_par),
            'baseline_share': _share(lowq['base'], len(base_rows)),
            'new_share': _share(lowq['new'], len(rows))},
        'boost_quantiles': {
            'definition': 'n / (Q N_c / N_s) per cluster of a section with '
                          'Q > 0',
            'all_clusters': _quantiles(boosts), 'n_all': len(boosts),
            'not_low_quality': _quantiles(boosts_other),
            'n_not_low_quality': len(boosts_other)},
        'caps': {'rule': CAP_RULE, 'sections_caps_dropped': caps_dropped,
                 'n_clusters_at_cap': n_at_cap,
                 'n_clusters_whole': n_whole},
        'single_cluster_sections': single,
        'tokens': token_summary,
        'labels': {'median_warnings': len(warnings),
                   'sections_not_in_parent': extra},
    }
    section_columns = list(section_rows[0].keys())
    cluster_columns = list(cluster_rows[0].keys())

    # ---- write; the record last
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec='seconds')
    script_dir = os.path.dirname(os.path.abspath(__file__))
    terra_dir = os.path.dirname(os.path.abspath(sys.modules['terra'].__file__))
    provenance = {
        'created': now, 'host': platform.node(),
        'lsf_job_id': os.environ.get('LSB_JOBID'),
        'terra_commit': sts._code_commit(terra_dir, os.path.dirname(
            os.path.dirname(terra_dir)), 'TERRA_COMMIT'),
        'script_commit': sts._code_commit(script_dir, os.path.dirname(
            os.path.dirname(script_dir)), 'REPRO_COMMIT'),
    }
    result = {'name': name, 'split': split, 'paths': paths,
              'sections': sections, 'sizes': sizes,
              'quotas': quotas.tolist(), 'rows': rows,
              'baseline_rows': base_rows, 'allocation': alloc,
              'cluster_offsets': offsets, 'summary': summary,
              'coupled': coupled, 'excluded_batch_ids': excluded_ids,
              'section_rows': section_rows, 'cluster_rows': cluster_rows}
    message = (f'{split}: {len(rows):,} rows in {n_sec} sections and '
               f'{n_clusters_total:,} clusters; overlap with {baseline} '
               f'{n_overlap:,} rows ({100 * n_overlap / len(rows):.1f} %); '
               'rare-cluster share '
               f"{summary['rare_clusters']['baseline_share']} -> "
               f"{summary['rare_clusters']['new_share']}, low-quality share "
               f"{summary['low_quality']['baseline_share']} -> "
               f"{summary['low_quality']['new_share']}; caps dropped in "
               f'{len(caps_dropped)} sections')
    logger.info(message)
    if args.dry_run:
        logger.info(f"[dry run] would write {paths['split']} (+ .json), "
                    f"{paths['sections']}, {paths['clusters']}, "
                    f"{paths['summary']} and {len(paths['lengths'])} lengths "
                    f"lists: {list(paths['lengths'].values())}")
        print('\n[dry run: nothing written]\n' + message)
        return result

    t0 = time.time()
    if os.path.lexists(paths['record']):
        # (--overwrite) the subset is complete once its record is written
        os.remove(paths['record'])
    tmp = f"{paths['split']}.tmp-{os.getpid()}"
    try:
        save_precomputed_split(ds, rows.tolist(), tmp,
                               excluded_batch_ids=list(excluded_ids))
        os.replace(tmp, paths['split'])
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    # read back as train() reads it: exactly the checked rows, the parent's
    # identity record and excluded ids
    try:
        back, back_record = reader(paths['split'], ds)
    except Exception as e:   # truncated, not a pickle, another dataset
        raise Failure(f"'{paths['split']}', read back: {type(e).__name__}: "
                      f'{e}') from None
    back = sts._rows_array(back, f"'{paths['split']}'")
    if not np.array_equal(back, rows):
        raise Failure(f"'{paths['split']}' does not read back as the written "
                      'rows.')
    for k in ('format', 'n_rows', 'identity_positions', 'identity_cell_ids'):
        if (back_record or {}).get(k) != parent_record.get(k):
            raise Failure(f"'{paths['split']}': its {k} is not the parent "
                          "split's.")
    if (back_record or {}).get('excluded_batch_ids') != excluded_ids:
        raise Failure(f"'{paths['split']}': its excluded_batch_ids are not "
                      "the parent split's.")
    split_size, split_sha256 = (os.path.getsize(paths['split']),
                                sha256(paths['split']))
    settings = {
        'alpha': str(alpha), 'max_boost': str(max_boost),
        'low_quality_ratio': str(ratio), 'seed': seed,
        'key_version': KEY_VERSION, 'allocation_version': ALLOCATION_VERSION,
        'webster': f'subsample_train_split.webster ({sts.ALLOCATION_VERSION})',
        'weight_scale_bits': sts.WEIGHT_SCALE_BITS,
        'low_quality_rule': LOW_QUALITY_RULE, 'cap_rule': CAP_RULE,
        'cluster_tie_rule': CLUSTER_TIE_RULE,
        'rare_cluster_share': str(RARE_SHARE),
        'layouts': [lay['name'] for lay in layouts]}
    for lay in layouts:
        key = lay['name']
        sub = lengths[key]
        out_list = sts._int_list(sub)
        path = paths['lengths'][key]
        write_atomic(path, lambda fh: pickle.dump(
            out_list, fh, protocol=pickle.HIGHEST_PROTOCOL))
        list_record = {k: v for k, v in list_records[key].items()
                       if k not in ('subsample', 'clusterstrat')}
        list_record.update({
            'precomputed_split': paths['split'], 'split': split,
            'split_size_bytes': split_size, 'split_sha256': split_sha256,
            **provenance,
            'n_cells': len(sub), 'sum': int(sub.sum(dtype=np.int64)),
            'mean': float(sub.mean()), 'min': int(sub.min()),
            'max': int(sub.max()),
            'derived_from': derived_from[key],
            'clusterstrat': {
                'record': os.path.basename(paths['record']),
                'baseline_split': baseline, 'alpha': str(alpha),
                'max_boost': str(max_boost),
                'low_quality_ratio': str(ratio), 'seed': seed,
                'key_version': KEY_VERSION,
                'allocation_version': ALLOCATION_VERSION},
        })
        _write_json(path + '.json', list_record)
    _write_tsv(paths['sections'], section_columns, section_rows)
    _write_tsv(paths['clusters'], cluster_columns, cluster_rows)
    _write_json(paths['summary'], summary)
    # read back each list (and its record) as train() checks it, on the
    # corpus at the rows read back from the split; the tables
    if layouts:
        subset_ds = ds.select(back.tolist())
        for lay in layouts:
            sts._verify_written_list(
                paths['lengths'][lay['name']], lengths[lay['name']],
                paths['split'], split_sha256, split_size, lay, subset_ds,
                check_n_nonzero_tokens)
        del subset_ds
    table = _read_tsv(paths['sections'])
    if ([r['section'] for r in table] != sections
            or [int(r['Q']) for r in table] != quotas.tolist()
            or [int(r['N_parent']) for r in table] != sizes):
        raise Failure(f"'{paths['sections']}' does not read back as the "
                      'sections, their parent cells and quotas.')
    table = _read_tsv(paths['clusters'])
    if [(r['section'], int(r['cluster']), int(r['n'])) for r in table] != [
            (r['section'], r['cluster'], r['n']) for r in cluster_rows]:
        raise Failure(f"'{paths['clusters']}' does not read back as the "
                      'cells per cluster.')
    back_summary = sts._read_json(paths['summary'])
    if back_summary.get('split') != split or back_summary.get(
            'n_rows') != len(rows):
        raise Failure(f"'{paths['summary']}' does not read back as the "
                      f'summary of {split}.')
    sel_ids = np.sort(id_all[rows]).astype('<u8')
    corpus_info = {
        'tokenized_data_folder_path': corpus, 'name': name,
        'n_rows': len(ds), 'n_files': len(files),
        'storage_format': storage_format, 'n_neighs': n_neighs,
        'model_input_size': model_input_size, 'segment_length': stride,
        'record_sha256': corpus_record_sha256,
        'state_sha256': (sha256(os.path.join(corpus, 'state.json'))
                         if os.path.isfile(os.path.join(corpus, 'state.json'))
                         else None)}
    base_info = {
        'split': baseline, 'path': baseline_path,
        'size_bytes': baseline_size, 'sha256': baseline_sha256,
        'n_rows': len(base_rows), 'quotas_sha256': quotas_sha256,
        'record': None if base_rec is None else {
            'path': baseline_record_path,
            'sha256': sha256(baseline_record_path),
            'seed': (base_rec.get('sampling') or {}).get('seed'),
            'key_version': (base_rec.get('sampling') or {}).get(
                'key_version')},
        'composition': (_file_entry(baseline_composition_path)
                        if os.path.isfile(baseline_composition_path)
                        else None)}
    record_out = {
        'format': RECORD_FORMAT,
        'split': split, 'split_file': os.path.basename(paths['split']),
        'split_sha256': split_sha256, 'split_size_bytes': split_size,
        'split_format': PRECOMPUTED_SPLIT_FORMAT,
        'n_rows': len(rows), 'first_row': int(rows[0]),
        'last_row': int(rows[-1]), 'n_row_ranges': sts._n_ranges(rows),
        'rows_sha256': hashlib.sha256(rows.astype('<i8').tobytes()
                                      ).hexdigest(),
        'cell_set_sha256': hashlib.sha256(sel_ids.tobytes()).hexdigest(),
        'inputs': {
            'corpus': corpus_info,
            'parent': {'split': parent, 'path': parent_path,
                       'size_bytes': parent_size, 'sha256': parent_sha256,
                       'n_rows': n_par, 'n_sections': n_sec,
                       'excluded_batch_ids': excluded_ids,
                       'excludes_heldout_batch_ids_py': heldout_note},
            'baseline': base_info,
            'labels': {'path': labels_dir,
                       'manifest_sha256': manifest_sha256,
                       'plan_json_sha256': plan_sha256,
                       'sections_sha256': sections_sha256,
                       'sections_sha256_rule': ('sha256 of the lines '
                                                '<section>\\t<npz sha256>\\t'
                                                '<json sha256>\\n of the '
                                                'parent sections, in order'),
                       'n_sections': n_sec,
                       'n_cells': int(sum(sizes)),
                       'n_clusters': n_clusters_total,
                       'settings': manifest.get('settings')},
            'parent_lists': derived_from,
        },
        'settings': settings,
        'results': {
            'n_rows': len(rows), 'n_sections': n_sec,
            'n_clusters': n_clusters_total,
            'quotas_sha256': quotas_sha256,
            'allocation_sha256': allocation_sha256,
            'allocation_sha256_rule': ('sha256 of the lines <section>\\t'
                                       '<cluster>\\t<size>\\t<n>\\n of the '
                                       'clusters table'),
            'overlap': summary['overlap'],
            'rare_clusters': summary['rare_clusters'],
            'low_quality': {k: v for k, v in summary['low_quality'].items()
                            if k != 'rule'},
            'sections_caps_dropped': caps_dropped,
            'n_clusters_at_cap': n_at_cap,
            'single_cluster_sections': single,
            'duplicate_keys': duplicate_keys,
            'tokens': token_summary,
            'label_median_warnings': warnings[:MAX_LISTED],
            'n_label_median_warnings': len(warnings),
        },
        'outputs': {
            'split': _file_entry(paths['split']),
            'lengths': {
                key: dict(_file_entry(path),
                          record_file=os.path.basename(path) + '.json',
                          record_sha256=sha256(path + '.json'))
                for key, path in paths['lengths'].items()},
            'sections_table': _file_entry(paths['sections']),
            'clusters_table': _file_entry(paths['clusters']),
            'summary': _file_entry(paths['summary']),
        },
        'provenance': dict(provenance, command=command, versions={
            'python': platform.python_version(), 'numpy': np.__version__,
            'datasets': datasets.__version__}),
    }
    _write_json(paths['record'], record_out)
    record_back = sts._read_json(paths['record'])
    if (record_back.get('split_sha256') != sha256(paths['split'])
            or record_back.get('n_rows') != len(rows)):
        os.remove(paths['record'])
        raise Failure(f"'{paths['record']}' does not read back as the record "
                      'of the split file (removed: the subset is '
                      'incomplete).')
    result['record'] = record_out
    logger.info(f'{split}: wrote {paths["split"]} (+ .json), the tables and '
                f'{len(paths["lengths"])} lengths lists, and read them back '
                f'({time.time() - t0:.0f} s)')
    example = paths['lengths'].get('10x256') or next(
        iter(paths['lengths'].values()), None)
    print('\n' + message + f"\n    {paths['split']}\n"
          '\nTrain on it as on the baseline, with its split and the list of '
          'the layout, e.g.\n  make_test_run_configs.py ... '
          f"--precomputed_split {paths['split']}"
          + (f' --precomputed_n_nonzero_tokens {example}' if example else ''))
    return result


def main(argv=None):
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s')
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    try:
        run(args, [os.path.basename(__file__)] + argv)
    except Failure as e:
        logger.error(str(e))
        sys.exit(1)


if __name__ == '__main__':
    main()
