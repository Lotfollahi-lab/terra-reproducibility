#!/usr/bin/env python
"""
Section-stratified random subsets of a corpus's training split (e.g. 1 % and
10 % of the 96M training cells of hst_corpus_110m), for cheap pilots and for
paired comparisons on fewer cells. Nothing of the corpus is copied: a subset
is a split file in TERRA's format (data.precomputed_split) plus the per-cell
lengths lists of the layouts the models read
(data.precomputed_n_nonzero_tokens), taken from the parent's lists.

What is selected:
- Population: the rows of the parent split (--split, default train), which
  must be exactly the corpus rows outside the batch ids its record excludes
  (the held-out batches). Validation, test and evaluation files are
  untouched.
- Strata: sections, the batch ids '<dataset_id>_<batch>' of the cell ids
  (TERRA's _batch_ids_from_cell_ids, exact string matching), found in one
  pass over the cell ids of the corpus's arrow files (--workers processes).
- Quotas: proportional to a section's parent cells, with exact totals
  T = floor(f * N + 1/2) and at least --min_per_section cells per section
  (default 1: every section, dataset and panel of the parent is in every
  subset). The quotas are the sequential Webster (Sainte-Lague) allocation,
  a divisor method, with floors, caps and a seeded tie order: every quota is
  a non-decreasing function of T, so smaller subsets are always nested in
  larger ones. (Largest-remainder rounding is not: a section can lose a cell
  when the total grows, the Alabama paradox.) --allocation tempered --alpha A
  weighs sections by N_s ** A instead (more cells for small sections; the
  subset is then not self-weighting).
- Within a section: the n_s cells with the smallest keys, i.e. simple random
  sampling without replacement. A cell's key is a 64-bit hash of its cell id
  (personalized blake2b) mixed with --seed (SplitMix64), so the selection
  does not depend on the worker count, the read order or the row order, the
  same seed selects the same cells after a rebuild of the corpus from the
  same silver data, and the subsets of every fraction (of this or any later
  call with the same seed, allocation and minimum) are nested.

Screened populations and size-matched subsets (only with these options;
without them every output is what the script wrote before they existed):
- --exclude_sections DECISIONS: the decisions TSV of
  screen_corpus_sections.py decide (<prefix>_decisions.tsv; columns
  section, dataset_id, split, cells, decision, reason, source). The
  population becomes the parent rows of the sections it keeps; the sections
  it excludes are in no subset (they stay in the composition table, with
  n = 0 and rule 'excluded'). Every parent section needs exactly one keep or
  exclude row whose cells equal its parent rows (--allow_cell_count_mismatch
  warns instead); held_out rows are allowed for the parent's excluded batch
  ids only. The proposed file (decisions_proposed.tsv) is refused: it still
  holds review rows, which the screen resolves only after the review.
  Totals, quotas, the tie order (dense over the kept sections, in the order
  of the full one) and every statistic are those of the population, so a
  file that excludes nothing gives the quotas and cells of no file. The
  split names carry --population_tag (default qc): train_qc_sub10pct.
- --totals N [N ...]: subsets of exactly N rows, named <parent>[_<tag>]_n<N>
  (e.g. train_n5000000, train_qc_n9603194).
- --match_records RECORD [RECORD ...]: subsets with as many rows as earlier
  subsets, read from their records (NAME_precomputed_split_SPLIT.pkl.json),
  e.g. the screened subsets of exactly the sizes of train_sub1pct and
  train_sub10pct, for comparisons at the same number of steps. A record must
  have the subset format and name this corpus (name, rows) and this parent
  split (split, sha256, rows), else the job stops; another corpus record or
  TERRA commit only warns (both are kept in the new record).
- --fractions defaults to 0.01 0.1 only if neither --totals nor
  --match_records is given.
All subsets of one call (fractions and totals) are nested in the order of
their totals T; two requests with one T are refused when totals are given.
A screened subset's TERRA split keeps the parent's excluded_batch_ids (the
held-out batches, as train() and validate_split.py expect): screened-out
sections are absent from its rows, not excluded batches in TERRA's sense.

Outputs, per fraction, in --output_folder_path (default: the tokenizer
folder, next to the parent's files), with NAME = the corpus folder name
without '.dataset' and SPLIT = <parent>_sub<100 f>pct (e.g. train_sub1pct,
train_sub10pct; _a<alpha>, _min<m> and _seed<seed> are appended for
non-default settings; a screened population inserts _<tag> after the parent,
and a total N replaces _sub<100 f>pct by _n<N>):
  NAME_precomputed_split_SPLIT.pkl
      TERRA's save_precomputed_split of the subset rows (ascending), with
      the corpus's identity record and the parent's excluded_batch_ids, so
      train() refuses it for another tokenization and skips its held-out
      scan
  NAME_n_nonzero_tokens_SPLIT_<layout>.pkl (+ .json)   (compact corpora)
      the parent's per-layout lengths lists at the subset's positions:
      pickled array.array('i'), with records in the format of
      save_layout_n_nonzero_tokens.py that name the subset split
  NAME_subsample_SPLIT_composition.tsv
      per section: dataset, assay, species, tissue and panel size (decoded
      from the corpus's special-value columns with the token dictionary),
      parent and subset cells, inclusion probability, quota rule, row
      ranges, tokens per layout, context exposure (screened populations:
      plus decision, decision_reason and decision_source); read it with
      pandas.read_csv(path, sep='\\t', skiprows=1, quoting=3) (its first
      line is a comment; comment='#' would cut any cell that holds a '#',
      quoting=3 reads quote characters of --section_table values as text)
  NAME_subsample_SPLIT_summary.json
      totals, allocation statistics, context exposure, tokens per layout,
      and the composition by dataset, assay, species, tissue and panel size
      (screened populations: N is the population, N_parent the parent;
      shares and ratios against both)
  NAME_precomputed_split_SPLIT.pkl.json
      the subset's record (corpus, parent, sampling settings, results,
      provenance; screened populations: the decisions file, its sha256 and
      the excluded sections; totals: the total and the matched record),
      written last: a fraction without it is incomplete

Checks before anything is written (exit 1 otherwise): the corpus has a
cell_id column and its files hold its rows; the parent split passes TERRA's
identity check and equals the corpus rows outside its excluded batch ids;
before the scan, the parent lists' records name the corpus, the parent split
and their layout, and the lists have one entry per parent row, the sum their
records give and pass TERRA's check_n_nonzero_tokens (a list whose record
names another corpus record warns); per fraction the exact total, the
per-section counts recounted from the selected rows, rows strictly ascending
and in the parent, no row of an excluded batch, every parent section present
(minimum >= 1), nesting in the next larger fraction, the cell ids of 1000
subset rows read back through the corpus, and each sliced list passes
check_n_nonzero_tokens at the rows train() checks. After writing, every file
is read back before the subset record is written: the split through TERRA
(identity check against the corpus), which must hold exactly the rows
checked before; each lengths list and its record, with
check_n_nonzero_tokens on the corpus at those rows (as train() runs it); the
tables; then the record. Existing outputs are kept unless --overwrite
(checked before the corpus is read); --dry_run runs every step and check
before writing and writes nothing (it warns if the output folder is not
writable). The scan stops with an error if no file result comes for
SCAN_RESULT_TIMEOUT seconds (e.g. a scanning process was killed).
With the options above, also before the overwrite guard: the decisions
file's format (UTF-8, the 7 columns, no comment line, valid values, no
duplicated section, no review row, keep / exclude only for train and
held_out never for train), the population tag, the totals (whole numbers
>= 1, none twice) and the match records (readable JSON with a number of
rows); once the parent split is read, each match record against it; after
the scan, the decisions against the parent sections (every one with a keep
or exclude row of its parent rows, at least one kept, no held_out row for a
parent section, no row for another section unless held_out and excluded by
the parent) and each total within [sum of the minima, population rows];
before each subset record is written, the decisions file's sha256 again (a
file changed during the job leaves the subset incomplete).

Training on a subset: give the model config the subset split and the list of
its layout, e.g. with analysis/model_training/make_test_run_configs.py
--precomputed_split <NAME_precomputed_split_SPLIT.pkl>
--precomputed_n_nonzero_tokens <NAME_n_nonzero_tokens_SPLIT_10x256.pkl>
(it checks the list against the split) and data.derive_training_genes false
(as the full-corpus runs it is compared with). Keep the config's
val_batch_ids and test_batch_ids. Schedules count in epochs of the run's own
split (at 8 x 256 an epoch is 468 iterations at 1 % and 4,689 at 10 %): set
epochs, warmup, EMA and checkpoint frequency for the step budget (README,
Data Preparation).

Context exposure: each training row also carries its neighbours' tokens
(10 of them in the 10x256 layout), so a subset of a fraction f of the index
cells exposes about 1 - (1 - f) ** (K + 1) of the training cells (about 10 %
at 1 % and 69 % at 10 % for K = 10). The summary reports this upper bound
per section and for the corpus; a run that keeps a random number of
neighbours per batch (mask.sample_segments) reads fewer of them (README).
Harmless for compute savings and paired comparisons on one subset; report it
for data-scaling claims.

usage (farm22 CPU node, TERRA venv): see subsample_train_split.lsf; e.g.
the screened subsets of the corpus screen, 1 % and 10 % of the population
and two of exactly the sizes of train_sub1pct and train_sub10pct
(train_qc_sub1pct, train_qc_n960319, train_qc_sub10pct, train_qc_n9603194):
  EXCLUDE_SECTIONS=<screen folder>/decide/corpus_screen_decisions.tsv \\
  MATCH_RECORDS="$TOK/<NAME>_precomputed_split_train_sub1pct.pkl.json \\
  $TOK/<NAME>_precomputed_split_train_sub10pct.pkl.json" \\
  bsub < subsample_train_split.lsf
"""
import argparse
import array
import collections
import contextlib
import csv
import datetime
import decimal
import hashlib
import json
import logging
import math
import multiprocessing as mp
import os
import pickle
import platform
import re
import sys
import time
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from save_layout_n_nonzero_tokens import (  # noqa: E402
    FORMAT as LENGTHS_FORMAT, LAYOUT_KEYS, git_head, layout_kwargs,
    parse_layout, sha256, write_atomic)

logger = logging.getLogger('subsample_train_split')

RECORD_FORMAT = 'terra_subsample_split_v1'
SUMMARY_FORMAT = 'terra_subsample_summary_v1'
# Change KEY_VERSION with any change of the hash, its constants, the cell-id
# encoding or the order within a section; ALLOCATION_VERSION with any change
# of the quotas or the tie order (tests pin both)
KEY_VERSION = 'blake2b64-splitmix64-v1'
ALLOCATION_VERSION = 'webster-floor-cap-v1'
SECTION_RULE = ('terra.datasets.utils._batch_ids_from_cell_ids, exact string '
                'match')
TIE_RULE = ('seeded: mix64(id64(section) ^ mix64(seed_key ^ STREAM_TIE)), '
            'then name')
DEFAULT_FRACTIONS = ('0.01', '0.1')
DEFAULT_LAYOUTS = ('16x512', '16x256', '10x512', '10x256', '6x256')
DEFAULT_TEMPERED_ALPHA = '0.5'
DEFAULT_TOKEN_DICTIONARY = 'token_dictionary_homo_sapiens.pkl'
# Subset rows whose cell ids are read back through the corpus, per fraction
N_READ_BACK = 1000
# Seconds the scan waits for the next file's result before it stops: a file
# takes seconds (farm22, 2 Dec 2026: at most 2 s), and a Pool never returns
# the result of a task whose process was killed (it would wait until the
# job's walltime)
SCAN_RESULT_TIMEOUT = 1800
# Environment of the scanning processes (as save_eval_splits.py): the
# parallelism comes from the processes
WORKER_ENV = {'TERRA_PREFETCH_THREADS': '0', 'OMP_NUM_THREADS': '1',
              'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
# The corpus's special-value columns (one int per row), as the tokenizer
# writes them (TERRA compact.SPECIAL_TOKEN_NAMES)
SPECIAL_NAMES = ('batch', 'gene_panel', 'assay', 'species', 'tissue')
ANNOTATIONS = ('assay', 'species', 'tissue', 'panel_size')

# ---- screened populations (--exclude_sections): the decisions TSV of
# screen_corpus_sections.py decide (its columns, in its order; extra columns
# are ignored) and the split-name tag of the population
DECISION_COLUMNS = ('section', 'dataset_id', 'split', 'cells', 'decision',
                    'reason', 'source')
DECISION_VALUES = ('keep', 'exclude', 'review', 'held_out')
DECISION_SPLITS = ('train', 'validation', 'test')
DECISION_SOURCES = ('rule', 'manual')
DEFAULT_POPULATION_TAG = 'qc'
# A tag must not make a screened name read as an unscreened one: _sub...
# (the fraction subsets, which checks/check_subsample_split.py finds by that
# prefix) or _n<digits> (the totals)
POPULATION_TAG_PATTERN = r'[a-z][a-z0-9]{0,15}'
# Problems listed per kind in a refusal (the review rows: all of them)
MAX_LISTED = 20

# ---- keys: SplitMix64 finalizer with TERRA's constants
# (terra/datasets/panel_subsampling.py), own domain and streams
MASK64 = (1 << 64) - 1
MIX1 = 0xBF58476D1CE4E5B9
MIX2 = 0x94D049BB133111EB
DOMAIN = int.from_bytes(b'corpsubs', 'big')
STREAM_ROW = 0xD1B54A32D192ED03
STREAM_TIE = 0x8CB92BA72F3D8DD7
PERSON = b'terra-subsample'      # blake2b personalization (<= 16 bytes)
# numpy: uint64 array operations wrap modulo 2**64 silently (scalar
# operations would warn), so only arrays and these constants are used
_U = np.uint64
_S27, _S30, _S31 = _U(27), _U(30), _U(31)
_MIX1, _MIX2 = _U(MIX1), _U(MIX2)
_CHUNK = 1 << 22

# ---- quotas: lambda = a / 2**128 (exact bisection, see webster())
WEIGHT_SCALE_BITS = 20
_D = 1 << 128
_HALF_D = _D >> 1


class Failure(Exception):
    """A reason to stop before (or instead of) writing."""


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------

def mix64_int(z):
    """SplitMix64 finalizer of a Python int (modulo 2**64)."""
    z = int(z) & MASK64
    z = ((z ^ (z >> 30)) * MIX1) & MASK64
    z = ((z ^ (z >> 27)) * MIX2) & MASK64
    return z ^ (z >> 31)


def mix64(z, xor=0):
    """mix64_int(entry ^ xor) of each entry of a uint64 array (new array)."""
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
    return out


def id64(text):
    """64-bit identity of a cell id or section name (stable everywhere)."""
    return int.from_bytes(hashlib.blake2b(
        text.encode('utf-8'), digest_size=8, person=PERSON).digest(),
        'little')


def id64_many(texts):
    """id64 of each of `texts`, as a uint64 array."""
    data = b''.join(hashlib.blake2b(t.encode('utf-8'), digest_size=8,
                                    person=PERSON).digest() for t in texts)
    return np.frombuffer(data, dtype='<u8').astype(np.uint64)


def seed_key(seed):
    return mix64_int(mix64_int(DOMAIN ^ (int(seed) & MASK64)))


def row_keys(ids, seed):
    """The selection key of each cell (uint64 array of its id64)."""
    return mix64(ids, mix64_int(seed_key(seed) ^ STREAM_ROW))


def tie_key(section, seed):
    """The tie-order key of a section (sections tied at the last seat)."""
    return mix64_int(id64(section) ^ mix64_int(seed_key(seed) ^ STREAM_TIE))


# ---------------------------------------------------------------------------
# Fractions, names, quotas
# ---------------------------------------------------------------------------

def parse_fraction(text):
    """A fraction 0 < f <= 1 given as a plain decimal, exactly (Decimal)."""
    try:
        value = decimal.Decimal(str(text).strip())
    except decimal.InvalidOperation:
        raise Failure(f'fraction {text!r}: give a decimal number, e.g. '
                      '0.01.') from None
    if not value.is_finite() or not 0 < value <= 1:
        raise Failure(f'fraction {text!r}: use 0 < fraction <= 1.')
    return value


def decimal_tag(value):
    """'0.5' -> '0p5', '10' -> '10' (a plain decimal, '.' as 'p')."""
    return format(value.normalize(), 'f').replace('.', 'p')


def fraction_tag(value):
    """The tag of a fraction: 100 f as a plain decimal, '.' as 'p', 'pct'."""
    return decimal_tag(value * 100) + 'pct'


def target_total(fraction, n):
    """T = floor(f n + 1/2), with f exact."""
    return int(math.floor(Fraction(fraction) * n + Fraction(1, 2)))


def subset_split_name(parent, fraction, alpha, min_per_section, seed, *,
                      tag=None, total=None):
    """<parent>[_<tag>]_sub<100 f>pct for a fraction f, or
    <parent>[_<tag>]_n<total> for a total (exactly one of the two), then
    _a<alpha>, _min<m> and _seed<seed> for non-default settings."""
    if (fraction is None) == (total is None):
        raise ValueError('subset_split_name: give exactly one of fraction '
                         'and total.')
    name = f'{parent}_{tag}' if tag else parent
    if total is not None:
        name += f'_n{int(total)}'
    else:
        name += f'_sub{fraction_tag(fraction)}'
    if alpha is not None:
        name += f'_a{decimal_tag(alpha)}'
    if min_per_section != 1:
        name += f'_min{min_per_section}'
    if seed != 0:
        name += f'_seed{seed}'
    return name


def section_weights(sizes, alpha=None):
    """W_s: N_s (proportional), else max(1, round(N_s ** alpha * 2**20)),
    half to even, of the decimal alpha from a 60-digit decimal power (N_s
    >= 1): the same weights on every platform, where a float pow can differ
    by an ulp and round a weight the other way."""
    if alpha is None:
        return [int(n) for n in sizes]
    a = decimal.Decimal(str(alpha))
    context = decimal.Context(prec=60, rounding=decimal.ROUND_HALF_EVEN)
    scale = decimal.Decimal(1 << WEIGHT_SCALE_BITS)
    out = []
    for n in sizes:
        w = context.multiply(context.power(decimal.Decimal(int(n)), a), scale)
        out.append(max(1, int(w.to_integral_value(
            rounding=decimal.ROUND_HALF_EVEN))))
    return out


def _counts_at(a, weights, sizes, floors):
    out = []
    for w, n, low in zip(weights, sizes, floors):
        c = (a * w + _HALF_D) // _D
        out.append(low if c < low else (n if c > n else c))
    return out


def webster(sizes, weights, floors, total, tie_rank):
    """
    Section quotas n_s summing to `total`: the floors, then the first
    total - sum(floors) seat events (s, k), k in [floor_s, N_s), in the
    order of their thresholds (2k + 1) / (2 W_s), ties in the order of
    `tie_rank` (the sequential Webster / Sainte-Lague divisor method with
    floors and caps). Every quota is a non-decreasing function of `total`.

    Returns (quotas, info): info['lambda'] is the threshold of the last
    seat (a Fraction; 0 with floors only), info['tied'] the sections tied
    at it and info['tie_in'] those of them that took a seat.
    """
    n_sec = len(sizes)
    if not (len(weights) == len(floors) == len(tie_rank) == n_sec):
        raise ValueError('sizes, weights, floors and tie ranks differ in '
                         'length.')
    if any(w < 1 for w in weights) or any(
            not 0 <= low <= n for low, n in zip(floors, sizes)):
        raise ValueError('weights must be >= 1 and 0 <= floor <= size.')
    floor_total, size_total = sum(floors), sum(sizes)
    if not floor_total <= total <= size_total:
        raise ValueError(f'the total {total} is outside [{floor_total}, '
                         f'{size_total}].')
    if total == floor_total:
        return list(floors), {'lambda': Fraction(0), 'tied': [],
                              'tie_in': []}
    # The smallest a with count(a) >= total (count(0) = sum(floors)):
    # lambda = a / 2**128. Two thresholds differ by at least
    # 1 / (2 W_s W_t) > 2**-127 (W < 2**63), so the bracket (lo, hi] holds
    # one threshold value, at which every tied section gains one seat.
    hi = max(-(-n * _D // w) for n, w in zip(sizes, weights))
    lo = 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if sum(_counts_at(mid, weights, sizes, floors)) >= total:
            hi = mid
        else:
            lo = mid
    n_lo = _counts_at(lo, weights, sizes, floors)
    n_hi = _counts_at(hi, weights, sizes, floors)
    tied = [s for s in range(n_sec) if n_hi[s] > n_lo[s]]
    if any(n_hi[s] - n_lo[s] != 1 for s in tied):
        raise AssertionError('webster: a section gained more than one seat '
                             'at one threshold.')
    need = total - sum(n_lo)
    if not 0 < need <= len(tied):
        raise AssertionError('webster: the bracket does not hold the seat.')
    lambdas = {Fraction(2 * n_lo[s] + 1, 2 * weights[s]) for s in tied}
    if len(lambdas) != 1:
        raise AssertionError('webster: tied sections at different '
                             'thresholds.')
    tied.sort(key=lambda s: tie_rank[s])
    quotas = list(n_lo)
    for s in tied[:need]:
        quotas[s] += 1
    if len(tied) == 1:
        # one section at the last threshold: no tie
        return quotas, {'lambda': lambdas.pop(), 'tied': [], 'tie_in': []}
    return quotas, {'lambda': lambdas.pop(), 'tied': tied,
                    'tie_in': tied[:need]}


def quota_labels(sizes, weights, floors, quotas, info):
    """The rule each quota follows: whole, floor, tie-in, tie-out or
    proportional (in this order)."""
    lam = info['lambda']
    tied, tie_in = set(info['tied']), set(info['tie_in'])
    labels = []
    for s, (n_s, w, low, q) in enumerate(zip(sizes, weights, floors,
                                             quotas)):
        r = math.floor(lam * w + Fraction(1, 2))
        if q == n_s:
            labels.append('whole')
        elif q == low and low > r:
            labels.append('floor')
        elif s in tied:
            labels.append('tie-in' if s in tie_in else 'tie-out')
        else:
            labels.append('proportional')
    return labels


def kish_deff(sizes, quotas):
    """Kish's design effect of the weights N_s / n_s of the selected cells."""
    pairs = [(n, q) for n, q in zip(sizes, quotas) if q > 0]
    total = sum(q for _, q in pairs)
    covered = sum(n for n, _ in pairs)
    if not total:
        return None
    return float(Fraction(total) * sum(Fraction(n * n, q) for n, q in pairs)
                 / (covered * covered))


def exposure(sizes, quotas, k):
    """
    Per section, the probability that a cell is selected or is one of the
    first k neighbours of a selected cell, if every in-degree is k (the
    mean in-degree of a k-NN graph): 1 - prod_{j=0..k_s} (N - n - j) /
    (N - j), k_s = min(k, N - 1). An upper bound (Jensen), exact to first
    order in n / N.
    """
    out = []
    for n_s, q in zip(sizes, quotas):
        n_s, q = int(n_s), int(q)
        k_s = min(int(k), n_s - 1)
        if n_s - q <= k_s:
            out.append(1.0)
            continue
        missed = 1.0
        for j in range(k_s + 1):
            missed *= (n_s - q - j) / (n_s - j)
        out.append(1.0 - missed)
    return out


def natural_key(text):
    """'1000_batch11' sorts after '78_batch3' and '1000_batch2' (numbers
    compared as numbers; any two texts are comparable)."""
    parts = tuple((0, int(p), '') if p.isdigit() else (1, 0, p)
                  for p in re.split(r'(\d+)', text) if p)
    return parts, text


# ---------------------------------------------------------------------------
# The scan of the cell ids
# ---------------------------------------------------------------------------

def _init_worker():
    os.environ.update(WORKER_ENV)


def scan_file(task):
    """
    One arrow file of the corpus: the section (TERRA's batch id) of each
    row as local codes into the file's sorted section names, the id64 of
    each cell id, and, for the special-value columns given, their values at
    the first and last row of each run of a section's rows (the tokenizer
    writes one value per silver file).
    """
    index, path, value_columns = task
    import datasets
    from terra.datasets.utils import _batch_ids_from_cell_ids

    t0 = time.time()
    ds = datasets.Dataset.from_file(path)
    table = getattr(ds.data, 'table', ds.data)
    column = table.column('cell_id')
    res = {'index': index, 'path': path, 'n_rows': len(column),
           'n_null': int(column.null_count), 'n_no_separator': 0,
           'examples': [], 'names': [],
           'codes': np.zeros(0, dtype=np.int32),
           'id64': np.zeros(0, dtype=np.uint64), 'values': {}}
    if res['n_null'] or not len(column):
        res['seconds'] = time.time() - t0
        return res
    ids = column.to_pylist()
    text = np.asarray(ids, dtype='U')
    no_separator = np.char.find(text, '_') < 0
    res['n_no_separator'] = int(no_separator.sum())
    if res['n_no_separator']:
        res['examples'] = [ids[i] for i in np.flatnonzero(no_separator)[:3]]
        res['seconds'] = time.time() - t0
        return res
    names, codes = np.unique(_batch_ids_from_cell_ids(text),
                             return_inverse=True)
    codes = np.asarray(codes).reshape(-1).astype(np.int32)
    res['names'] = [str(n) for n in names]
    res['codes'] = codes
    res['id64'] = id64_many(ids)
    if value_columns:
        n = len(codes)
        starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
        ends = np.r_[starts[1:] - 1, n - 1]
        values = {}
        for col in value_columns:
            chunked = table.column(col)
            for a, b in zip(starts.tolist(), ends.tolist()):
                seen = values.setdefault(int(codes[a]), {}).setdefault(
                    col, set())
                for r in sorted({a, b}):
                    v = chunked[r].as_py()
                    seen.add(int(v[0]) if isinstance(v, list) and len(v) == 1
                             and isinstance(v[0], int) else 'malformed')
        res['values'] = values
    res['seconds'] = time.time() - t0
    return res


@contextlib.contextmanager
def scanner(workers):
    """`map` over the files: in this process for one worker, else in a pool
    of spawned processes started with WORKER_ENV (results unordered; a
    Failure when no result comes for SCAN_RESULT_TIMEOUT seconds)."""
    if workers <= 1:
        yield map
        return
    saved = {key: os.environ.get(key) for key in WORKER_ENV}
    os.environ.update(WORKER_ENV)
    try:
        pool = mp.get_context('spawn').Pool(workers, initializer=_init_worker)
    finally:
        # this process keeps its settings (e.g. TERRA's read-ahead)
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def imap(fn, tasks):
        results = pool.imap_unordered(fn, tasks)
        while True:
            try:
                yield results.next(timeout=SCAN_RESULT_TIMEOUT)
            except StopIteration:
                return
            except mp.TimeoutError:
                raise Failure(
                    f'no scan result for {SCAN_RESULT_TIMEOUT} s: a scanning '
                    'process may have died (memory, signal); nothing was '
                    'written.') from None
    with pool:
        yield imap


# ---------------------------------------------------------------------------
# Annotations
# ---------------------------------------------------------------------------

def special_value_decoder(token_dict):
    """value -> the name of its spv_ token ('xenium', 'gene_panel700',
    '1000_batch11'), as the tokenizer encodes them; None for 0 (padding)
    and values of other tokens."""
    spv = {k: v for k, v in token_dict.items()
           if isinstance(k, str) and k.startswith('spv_')}
    if not spv:
        return None
    n_cls = sum(1 for k in token_dict if isinstance(k, str) and 'cls' in k)
    subtract = min(spv.values()) - 2 - n_cls
    name_of = {v: k[len('spv_'):] for k, v in spv.items()}

    def decode(value):
        if value == 0:
            return None
        return name_of.get(value + subtract)
    return decode


def section_annotations(raw, sections, decode, registry_panels):
    """
    Per section: assay, species, tissue and panel size from the special
    values read in the scan ('unknown' for padding or values without an
    spv_ token, 'mixed' for several values), and the batch value check.
    Without a decoder the raw values are given ('value:<v>').
    """
    out, mismatched, mixed = {}, [], []
    for s in sections:
        columns = raw.get(s, {})
        ann = {}

        def one(col):
            values = columns.get(f'{col}_value')
            if not values:
                return 'unknown', None
            if len(values) > 1:
                mixed.append((s, col))
                return 'mixed', None
            v = next(iter(values))
            if v == 'malformed':
                return 'unknown', None
            return None, v
        for col in ('assay', 'species', 'tissue'):
            text, v = one(col)
            if text is None:
                text = f'value:{v}' if decode is None else (
                    decode(v) or 'unknown')
            ann[col] = text
        text, v = one('gene_panel')
        if text is None:
            if registry_panels:
                text = f'registry_value:{v}'
            elif decode is None:
                text = f'value:{v}'
            else:
                name = decode(v)
                match = re.fullmatch(r'gene_panel(\d+)', name or '')
                text = match.group(1) if match else 'unknown'
        ann['panel_size'] = text
        text, v = one('batch')
        if text is None and decode is not None and v != 0:
            name = decode(v)
            ann['batch_value_ok'] = name == s
            if name != s:
                mismatched.append((s, name))
        else:
            # not decodable, padding (no batch token), mixed or absent
            ann['batch_value_ok'] = None
        out[s] = ann
    return out, mismatched, mixed


def read_section_table(path, columns):
    """
    {section: {column: value}} of a TSV (CSV by extension) keyed by a
    'section' or 'batch_key' column, or 'dataset_id' + 'batch'; values that
    differ between rows of a section are 'mixed'.
    """
    delimiter = ',' if path.lower().endswith('.csv') else '\t'
    try:
        with open(path, newline='') as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            fields = list(reader.fieldnames or [])
            if 'section' in fields:
                key_cols = ('section',)
            elif 'batch_key' in fields:
                key_cols = ('batch_key',)
            elif 'dataset_id' in fields and 'batch' in fields:
                key_cols = ('dataset_id', 'batch')
            else:
                raise Failure(
                    f"--section_table '{path}' has no section, batch_key or "
                    f'dataset_id and batch columns (columns: {fields}).')
            chosen = list(columns) if columns else [
                c for c in fields if c not in key_cols]
            missing = [c for c in chosen if c not in fields]
            if missing:
                raise Failure(f"--section_table '{path}' has no columns "
                              f'{missing} (columns: {fields}).')
            seen = {}
            for row in reader:
                key = '_'.join(str(row[c]) for c in key_cols)
                for c in chosen:
                    seen.setdefault(key, {}).setdefault(c, set()).add(
                        _tsv_cell(row[c]) if row[c] is not None else '')
    except OSError as e:
        raise Failure(f"--section_table '{path}': {e}") from None
    table = {k: {c: (next(iter(v)) if len(v) == 1 else 'mixed')
                 for c, v in cols.items()} for k, cols in seen.items()}
    return table, chosen


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _n_ranges(rows):
    return 0 if len(rows) == 0 else 1 + int(np.count_nonzero(
        np.diff(rows) != 1))


def _write_json(path, obj):
    write_atomic(path, lambda f: f.write(
        (json.dumps(obj, indent=2) + '\n').encode()))


def _code_commit(folder, top, record_file):
    """The commit of the code in `folder`: the first word of
    <top>/<record_file> in a `git archive` export (no .git), else git."""
    record = os.path.join(top, record_file)
    if not os.path.exists(os.path.join(top, '.git')) and os.path.isfile(
            record):
        with open(record) as f:
            words = f.read().split()
        if words:
            return words[0]
    return git_head(folder)


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _evenly_spaced(n, k=N_READ_BACK):
    """The positions train()'s checks use: up to k evenly spaced of n."""
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    return np.unique(np.linspace(0, n - 1, num=min(k, n), dtype=np.int64))


def _cell_ids_at(ds, rows):
    """The cell ids of corpus rows (TERRA's reader, with its read-ahead
    where it has one)."""
    rows = [int(r) for r in rows]
    try:
        from terra.datasets.utils import _cell_ids_at as terra_cell_ids_at
    except ImportError:
        terra_cell_ids_at = None
    if terra_cell_ids_at is not None:
        return list(terra_cell_ids_at(ds, rows))
    return list(ds.select_columns(['cell_id']).select(rows)[:]['cell_id'])


def _split_reader():
    """TERRA's reader of a split and its record (with the identity check);
    older TERRA: load_precomputed_split plus the raw record."""
    import terra.datasets.utils as tu
    reader = getattr(tu, '_read_precomputed_split', None)
    if reader is not None:
        return reader

    def read(path, dataset):
        indices = tu.load_precomputed_split(path, dataset)
        with open(path, 'rb') as f:
            raw = pickle.load(f)
        return indices, raw if isinstance(raw, dict) else None
    return read


def _rows_array(indices, what):
    if isinstance(indices, np.ndarray):
        if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
            raise Failure(f'{what} does not hold one list of row numbers.')
        return indices.astype(np.int64)
    if indices and isinstance(indices[0], (list, tuple, np.ndarray)):
        raise Failure(f'{what} holds one list of rows per epoch; give a '
                      'single split.')
    if indices and type(indices[0]) is bool:
        raise Failure(f'{what} holds booleans, not row numbers.')
    try:
        return np.frombuffer(array.array('q', indices), dtype=np.int64).copy()
    except (TypeError, OverflowError):
        raise Failure(f'{what} does not hold integer row numbers.') from None


def _read_list(path):
    """A pickled array.array('i') lengths list: (int32 array, sha256)."""
    try:
        with open(path, 'rb') as f:
            data = f.read()
    except OSError as e:
        raise Failure(f"'{path}': {e}") from None
    digest = _sha256_bytes(data)
    try:
        obj = pickle.loads(data)
    except Exception as e:   # truncated, or not a pickle
        raise Failure(f"'{path}' cannot be unpickled ({type(e).__name__}: "
                      f'{e}).') from None
    del data
    if not isinstance(obj, array.array) or obj.typecode != 'i' or \
            obj.itemsize != 4:
        raise Failure(f"'{path}' is not a pickled array.array('i') of 4-byte "
                      'items (save_layout_n_nonzero_tokens.py).')
    return np.frombuffer(obj, dtype=np.int32), digest


def _int_list(values):
    out = array.array('i')
    if out.itemsize != 4:
        raise Failure(f"array.array('i') has {out.itemsize} bytes per item "
                      'here.')
    out.frombytes(np.ascontiguousarray(values, dtype=np.int32).tobytes())
    return out


def _fmt(value, digits):
    return '' if value is None else f'{value:.{digits}f}'


def _is_subset(small, large):
    """Whether every entry of the ascending array `small` is in the
    ascending array `large`."""
    if len(small) == 0:
        return True
    if len(large) == 0:
        return False
    at = np.searchsorted(large, small)
    return bool(np.all(at < len(large)) and np.array_equal(
        large[np.minimum(at, len(large) - 1)], small))


def _row_problems(rows, total, quotas, parent_rows, stratum_of_code,
                  sec_all, excluded_code, min_per_section, kept=None):
    """
    What is wrong with the corpus rows `rows` of a subset (empty if
    nothing): their number, order and range, membership in the parent
    split, rows of excluded batches, and the cells per section recounted
    from the rows' own sections (the scan's, by corpus row) against the
    quotas. `kept` (a screened population: per parent section, whether it
    is kept) restricts the sections that need cells to the kept ones and
    adds rows of screened-out sections as a problem.
    """
    problems = []
    if len(rows) != total:
        problems.append(f'{len(rows):,} rows, expected {total:,}')
    if len(rows) and (rows[0] < 0 or rows[-1] >= len(sec_all)
                      or np.any(np.diff(rows) <= 0)):
        problems.append('rows not strictly increasing within the corpus')
        return problems
    if not _is_subset(rows, parent_rows):
        problems.append('rows outside the parent split')
    codes = sec_all[rows]
    if np.any(excluded_code[codes]):
        problems.append('rows of excluded batches')
    strata = stratum_of_code[codes]
    if np.any(strata < 0):
        problems.append('rows of sections without parent rows')
    recount = np.bincount(strata[strata >= 0], minlength=len(quotas))
    if recount.tolist() != list(quotas):
        problems.append('the cells per section are not the quotas')
    if kept is None:
        if min_per_section >= 1 and np.any(recount == 0):
            problems.append('sections without cells')
        return problems
    kept = np.asarray(kept, dtype=bool)
    if min_per_section >= 1 and np.any(recount[kept] == 0):
        problems.append('sections without cells')
    if np.any(recount[~kept] > 0):
        problems.append('rows of screened-out sections')
    return problems


def _read_json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError) as e:
        raise Failure(f"'{path}': {e}") from None


def _tsv_cell(value):
    """A table cell: tabs and line breaks (e.g. from --section_table
    values) would shift the columns."""
    return re.sub(r'[\t\r\n]+', ' ', str(value))


def _verify_written_list(path, expected, split_path, split_sha256,
                         split_size, layout, subset_ds, check):
    """
    Read a written lengths list and its record back: the list must hold
    `expected`, its record name the split file (path, size, sha256), the
    layout and the number of cells, and the list pass `check` (TERRA's
    check_n_nonzero_tokens, as train() runs it with a given list) on
    `subset_ds`, the corpus at the rows read back from the split file.
    """
    back, _ = _read_list(path)
    if not np.array_equal(back, expected):
        raise Failure(f"'{path}' does not read back as the written lengths.")
    rec = _read_json(path + '.json')
    problems = []
    if rec.get('format') != LENGTHS_FORMAT:
        problems.append(f"format {rec.get('format')!r}")
    if os.path.realpath(str(rec.get('precomputed_split'))) != \
            os.path.realpath(split_path):
        problems.append(f"precomputed_split {rec.get('precomputed_split')}")
    if rec.get('split_sha256') != split_sha256 or \
            rec.get('split_size_bytes') != split_size:
        problems.append('split_sha256 / split_size_bytes are not those of '
                        'the split file')
    if rec.get('n_cells') != len(back):
        problems.append(f"n_cells {rec.get('n_cells')}, the list has "
                        f'{len(back):,} entries')
    recorded_layout = rec.get('layout') or {}
    if any(recorded_layout.get(k) != layout[k] for k in LAYOUT_KEYS):
        problems.append(f'layout {recorded_layout}')
    if problems:
        raise Failure(f"'{path}.json', read back: " + '; '.join(problems))
    try:
        check(back, subset_ds, **layout_kwargs(layout))
    except ValueError as e:
        raise Failure(f"'{path}', read back: {e}") from None


def _verify_written_tables(composition_path, summary_path, sections, sizes,
                           fraction):
    """Read the composition table and the summary back: one row per parent
    section, in order, with its parent cells and quota; the summary's
    split and total. Lines are split at '\\n' only, as written (splitlines
    would also split at other characters a --section_table value may
    hold)."""
    with open(composition_path, encoding='utf-8', newline='') as fh:
        lines = [line for line in fh.read().split('\n')
                 if line and not line.startswith('#')]
    header = lines[0].split('\t') if lines else []
    table = [dict(zip(header, line.split('\t'))) for line in lines[1:]]
    try:
        ok = (all(len(line.split('\t')) == len(header) for line in lines)
              and [r.get('section') for r in table] == list(sections)
              and [int(r['N_parent']) for r in table] == list(sizes)
              and [int(r['n']) for r in table] == list(fraction['quotas']))
    except (KeyError, ValueError):
        ok = False
    if not ok:
        raise Failure(f"'{composition_path}' does not read back as the "
                      "sections, their parent cells and quotas.")
    summary = _read_json(summary_path)
    if summary.get('split') != fraction['split'] or \
            summary.get('T') != fraction['total']:
        raise Failure(f"'{summary_path}' does not read back as the summary "
                      f"of {fraction['split']}.")


# ---------------------------------------------------------------------------
# Screened populations (--exclude_sections)
# ---------------------------------------------------------------------------

def _listing(items, limit=MAX_LISTED):
    """Up to `limit` items, one per line (indented), and how many more."""
    items = [str(i) for i in items]
    text = '\n  '.join(items[:limit])
    if len(items) > limit:
        text += f'\n  ... and {len(items) - limit} more'
    return text


def read_decisions(path):
    """
    The decisions TSV of screen_corpus_sections.py decide (--exclude_sections),
    read and checked without the corpus, so that a bad file stops the job
    before the corpus is read: UTF-8; lines split at '\\n' (one trailing
    '\\r' removed, empty lines skipped); no comment line; a header holding
    DECISION_COLUMNS (other columns are ignored) and as many fields on every
    line; a section without surrounding spaces, a decision, split and source
    of their vocabularies, cells as decimal digits, a reason without a tab or
    '\\r'; then no duplicated section, no review row, keep / exclude rows only
    with split train, held_out rows never with split train. A dataset_id
    other than the section's prefix warns (only section, split, cells and
    decision are used).

    Returns {path (absolute), sha256, size_bytes, header, rows, warnings}:
    rows maps each section to its DECISION_COLUMNS values (cells as an int)
    and its line number.
    """
    path = os.path.abspath(path)
    what = f"--exclude_sections '{path}'"
    try:
        with open(path, 'rb') as fh:
            data = fh.read()
    except OSError as e:
        raise Failure(f'{what}: {e}') from None
    digest, size = _sha256_bytes(data), len(data)
    try:
        text = data.decode('utf-8')
    except UnicodeDecodeError as e:
        raise Failure(f'{what} is not UTF-8 text ({e}): give the decisions '
                      'TSV of screen_corpus_sections.py decide.') from None
    lines = []
    for number, line in enumerate(text.split('\n'), start=1):
        if line.endswith('\r'):
            line = line[:-1]
        if not line:
            continue
        if line.startswith('#'):
            raise Failure(
                f'{what}, line {number}: comment lines are not part of the '
                'decisions format (one header line, then one row per '
                'section): give the decisions TSV of screen_corpus_sections.py '
                'decide.')
        lines.append((number, line))
    if not lines:
        raise Failure(f'{what} is empty: it needs a header line and one row '
                      'per section.')
    header = lines[0][1].split('\t')
    missing = [c for c in DECISION_COLUMNS if c not in header]
    twice = [c for c in DECISION_COLUMNS if header.count(c) > 1]
    if missing or twice:
        raise Failure(
            f'{what}: its header does not hold each decisions column once '
            f'(missing columns {missing}, repeated columns {twice}; needed: '
            f"{', '.join(DECISION_COLUMNS)}; header: {header}).")
    column = {c: header.index(c) for c in DECISION_COLUMNS}
    problems, rows = [], []
    for number, line in lines[1:]:
        fields = line.split('\t')
        if len(fields) != len(header):
            problems.append(f'line {number}: {len(fields)} fields, the header '
                            f'has {len(header)}')
            continue
        row = {c: fields[column[c]] for c in DECISION_COLUMNS}
        bad = []
        section = row['section']
        if not section or section != section.strip():
            bad.append(f'section {section!r} (empty, or with surrounding '
                       'spaces)')
        if row['decision'] not in DECISION_VALUES:
            bad.append(f"decision {row['decision']!r} (use "
                       f"{', '.join(DECISION_VALUES)})")
        if row['split'] not in DECISION_SPLITS:
            bad.append(f"split {row['split']!r} (use "
                       f"{', '.join(DECISION_SPLITS)})")
        if not re.fullmatch(r'[0-9]+', row['cells']):
            bad.append(f"cells {row['cells']!r} (decimal digits)")
        if row['source'] not in DECISION_SOURCES:
            bad.append(f"source {row['source']!r} (use "
                       f"{', '.join(DECISION_SOURCES)})")
        if '\t' in row['reason'] or '\r' in row['reason']:
            bad.append('a reason with a tab or carriage return')
        if bad:
            problems.append(f'line {number} ({section!r}): ' + '; '.join(bad))
            continue
        row['cells'] = int(row['cells'])
        row['line'] = number
        rows.append(row)
    if problems:
        raise Failure(f'{what}: {len(problems)} lines are not valid decision '
                      'rows:\n  ' + _listing(problems))
    lines_of = collections.defaultdict(list)
    for row in rows:
        lines_of[row['section']].append(row['line'])
    refusals = []
    duplicated = sorted((s for s, n in lines_of.items() if len(n) > 1),
                        key=natural_key)
    if duplicated:
        refusals.append(
            'duplicated sections (one row per section):\n  ' + _listing(
                f"{s} (lines {', '.join(str(n) for n in lines_of[s])})"
                for s in duplicated))
    review = [row for row in rows if row['decision'] == 'review']
    if review:
        refusals.append(
            'the decisions still hold review rows; decide writes '
            'decisions.tsv only after the review (give the final '
            f'<prefix>_decisions.tsv, not the proposed one) ({len(review)} '
            'review rows, with their reasons):\n  ' + '\n  '.join(
                f"{row['section']}: {row['reason'] or '(no reason)'}"
                for row in review))
    not_train = [row for row in rows if row['decision'] in ('keep', 'exclude')
                 and row['split'] != 'train']
    if not_train:
        refusals.append(
            'keep/exclude rows of sections whose split is not train (only '
            'training sections are screened; held-out sections are '
            'held_out):\n  ' + _listing(
                f"{row['section']}: {row['decision']}, split {row['split']}"
                for row in not_train))
    held_train = [row for row in rows if row['decision'] == 'held_out'
                  and row['split'] == 'train']
    if held_train:
        refusals.append(
            'held_out rows whose split is train (a training section is keep '
            'or exclude):\n  ' + _listing(row['section']
                                          for row in held_train))
    if refusals:
        raise Failure(f'{what}:\n- ' + '\n- '.join(refusals))
    warnings = [f"{row['section']}: dataset_id {row['dataset_id']!r}, the "
                f"section's prefix is {row['section'].split('_')[0]!r}"
                for row in rows
                if row['dataset_id'] != row['section'].split('_')[0]]
    if warnings:
        logger.warning(f'{what}: {len(warnings)} rows whose dataset_id is not '
                       'the prefix of their section (only section, split, '
                       'cells and decision are used):\n  '
                       + _listing(warnings))
    return {'path': path, 'sha256': digest, 'size_bytes': size,
            'header': header, 'rows': {row['section']: row for row in rows},
            'warnings': warnings}


def apply_decisions(decisions, sections, sizes, corpus_counts, excluded_ids,
                    allow_mismatch):
    """
    The decisions (read_decisions) against the parent split, after the
    scan: `sections` / `sizes` are the parent's sections and rows,
    `corpus_counts` the corpus rows of every corpus section (by name) and
    `excluded_ids` the parent's excluded batch ids. Every parent section
    needs a keep or exclude row; a row for another section must be held_out
    and name an excluded batch id; no parent section may be held_out; at
    least one is kept; the cells of keep / exclude rows must equal the
    section's parent rows (with allow_mismatch: a warning, the rows listed
    in info); a held_out row whose cells are not its corpus rows warns, and
    so do decisions that exclude nothing.

    Returns (kept_mask, info): kept_mask is a bool array over `sections`;
    info = {kept, excluded (sections), cell_count_mismatches (section,
    cells, parent_rows), heldout_cell_count_mismatches (section, cells,
    corpus_rows)}.
    """
    rows = decisions['rows']
    what = f"--exclude_sections '{decisions['path']}'"
    parent = {s: int(n) for s, n in zip(sections, sizes)}
    missing = [s for s in sections if s not in rows]
    if missing:
        raise Failure(f'{what} has no row for {len(missing)} sections of the '
                      'parent split (each needs keep or exclude):\n  '
                      + _listing(missing))
    excluded_set = set(excluded_ids)
    others = [s for s in sorted(rows, key=natural_key) if s not in parent
              and not (rows[s]['decision'] == 'held_out'
                       and s in excluded_set)]
    if others:
        raise Failure(
            f'{what}: decision rows for sections the parent split does not '
            'hold (only held_out rows of its excluded batch ids may name '
            'other sections):\n  ' + _listing(
                f"{s}: {rows[s]['decision']}, split {rows[s]['split']}"
                + ('' if s in excluded_set else
                   ', not an excluded batch id of the parent split')
                for s in others))
    held = [s for s in sections if rows[s]['decision'] == 'held_out']
    if held:
        raise Failure(f'{what}: held_out rows for sections of the parent '
                      'split (they are training sections: keep or '
                      'exclude):\n  ' + _listing(held))
    other = [s for s in sections
             if rows[s]['decision'] not in ('keep', 'exclude')]
    if other:
        raise Failure(f'{what}: parent sections without a keep or exclude '
                      'decision:\n  ' + _listing(
                          f"{s}: {rows[s]['decision']}" for s in other))
    kept_mask = np.array([rows[s]['decision'] == 'keep' for s in sections],
                         dtype=bool)
    if not kept_mask.any():
        raise Failure(f'{what} keeps no section of the parent split: there '
                      'is no population to sample.')
    mismatches = [{'section': s, 'cells': rows[s]['cells'],
                   'parent_rows': parent[s]}
                  for s in sections if rows[s]['cells'] != parent[s]]
    if mismatches:
        text = _listing(f"{m['section']}: cells {m['cells']:,}, corpus rows "
                        f"{m['parent_rows']:,}" for m in mismatches)
        if not allow_mismatch:
            raise Failure(
                f'{what}: {len(mismatches)} keep/exclude rows whose cells are '
                "not the section's rows in the corpus (the screen measured "
                'other silver data than the corpus was tokenized from?); '
                '--allow_cell_count_mismatch goes on with a warning:\n  '
                + text)
        logger.warning(f'{what}: {len(mismatches)} keep/exclude rows whose '
                       "cells are not the section's rows in the corpus "
                       '(--allow_cell_count_mismatch: recorded in the subset '
                       'records):\n  ' + text)
    heldout_mismatches = [
        {'section': s, 'cells': rows[s]['cells'],
         'corpus_rows': int(corpus_counts.get(s, 0))}
        for s in sorted(rows, key=natural_key)
        if rows[s]['decision'] == 'held_out'
        and rows[s]['cells'] != int(corpus_counts.get(s, 0))]
    if heldout_mismatches:
        logger.warning(f'{what}: {len(heldout_mismatches)} held_out rows whose '
                       'cells are not their corpus rows (not used):\n  '
                       + _listing(f"{m['section']}: cells {m['cells']:,}, "
                                  f"corpus rows {m['corpus_rows']:,}"
                                  for m in heldout_mismatches))
    if kept_mask.all():
        logger.warning(f'{what}: the decisions exclude no section: the '
                       'population is the whole parent split (the quotas and '
                       'cells of a run without --exclude_sections; only the '
                       'names differ).')
    info = {'kept': [s for s, k in zip(sections, kept_mask) if k],
            'excluded': [s for s, k in zip(sections, kept_mask) if not k],
            'cell_count_mismatches': mismatches,
            'heldout_cell_count_mismatches': heldout_mismatches}
    return kept_mask, info


def _check_decisions_unchanged(decisions, split):
    """The decisions file must still be the one read at the start (its
    sha256) when a subset record names it."""
    try:
        with open(decisions['path'], 'rb') as fh:
            digest = _sha256_bytes(fh.read())
    except OSError as e:
        digest = f'unreadable ({e})'
    if digest != decisions['sha256']:
        raise Failure(f"the decisions file '{decisions['path']}' changed while "
                      'the job ran (its sha256 is not that of the file read at '
                      f'the start): {split} is left without its record '
                      '(incomplete); run again with --overwrite.')


def _source_text(request):
    """Where a total comes from, for tables and logs."""
    if request.get('matched'):
        matched = request['matched']
        return 'matched to ' + str(matched.get('split') or os.path.basename(
            matched['path']))
    return 'given with --totals'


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
                   help='Folder of the parent split and its lengths lists '
                        '(<corpus name>_precomputed_split_<split>.pkl, '
                        '<corpus name>_n_nonzero_tokens_<split>_<layout>'
                        '.pkl).')
    p.add_argument('--split', default='train',
                   help='The parent split (default: train).')
    p.add_argument('--output_folder_path', default=None,
                   help='Default: --tokenizer_folder_path.')
    p.add_argument('--fractions', nargs='+', default=None,
                   metavar='F',
                   help='Fractions of the parent split (of the screened '
                        'population with --exclude_sections), plain decimals '
                        '0 < F <= 1 (default: '
                        f"{' '.join(DEFAULT_FRACTIONS)}, unless --totals or "
                        '--match_records is given: then none).')
    p.add_argument('--exclude_sections', default=None, metavar='DECISIONS',
                   help='Decisions TSV of screen_corpus_sections.py decide '
                        '(<prefix>_decisions.tsv): the population becomes the '
                        'parent rows of its keep sections, and the names get '
                        '--population_tag (e.g. train_qc_sub10pct).')
    p.add_argument('--population_tag', default=None, metavar='TAG',
                   help='Name tag of the screened population (default '
                        f'{DEFAULT_POPULATION_TAG}; only with '
                        '--exclude_sections): a lower-case letter, then up to '
                        '15 lower-case letters or digits, not starting with '
                        "'sub' and not 'n' plus digits.")
    p.add_argument('--totals', nargs='+', default=None, metavar='N',
                   help='Subsets of exactly N rows each (whole numbers >= 1, '
                        'each once), named <parent>[_<tag>]_n<N>.')
    p.add_argument('--match_records', nargs='+', default=None,
                   metavar='RECORD',
                   help='Subset records (<corpus name>_precomputed_split_'
                        '<split>.pkl.json) of this corpus and parent split: '
                        "subsets with each one's number of rows (e.g. the "
                        'screened subsets of the sizes of train_sub1pct and '
                        'train_sub10pct).')
    p.add_argument('--allow_cell_count_mismatch', action='store_true',
                   help='A keep / exclude row whose cells differ from the '
                        "section's rows in the corpus warns (and is recorded) "
                        'instead of stopping the job.')
    p.add_argument('--seed', type=int, default=0,
                   help='Seed of the cell keys and the tie order (default 0; '
                        'another seed gives other cells).')
    p.add_argument('--min_per_section', type=int, default=1,
                   help='Cells every section keeps at least (all of a smaller '
                        'section; default 1, 0 = strictly proportional).')
    p.add_argument('--allocation', choices=('proportional', 'tempered'),
                   default='proportional',
                   help='Quotas proportional to the section sizes N_s '
                        '(default), or to N_s ** alpha (tempered: more cells '
                        'for small sections; not self-weighting).')
    p.add_argument('--alpha', default=None,
                   help='Exponent of --allocation tempered, 0 <= alpha <= 1 '
                        f'(default {DEFAULT_TEMPERED_ALPHA}).')
    p.add_argument('--layouts', nargs='+', default=list(DEFAULT_LAYOUTS),
                   metavar='NxG',
                   help='<neighbours>x<genes> layouts whose parent lengths '
                        'lists are subset (default: '
                        f"{' '.join(DEFAULT_LAYOUTS)}); ignored for padded "
                        'corpora.')
    p.add_argument('--no_lengths', action='store_true',
                   help='Write no lengths lists (training on a subset of a '
                        'compact corpus without its list reads every corpus '
                        'row at start-up).')
    p.add_argument('--token_dictionary', default=None,
                   help='Token dictionary that decodes the special values '
                        '(default: <tokenizer folder>/'
                        f'{DEFAULT_TOKEN_DICTIONARY} if present; used only if '
                        "its sha256 is the corpus record's).")
    p.add_argument('--section_table', default=None,
                   help='Optional TSV (CSV by extension) of section '
                        'annotations, keyed by section, batch_key or '
                        'dataset_id + batch (e.g. the gene panel registry '
                        'batches.tsv or the cohort statistics CSV).')
    p.add_argument('--section_table_columns', nargs='+', default=None,
                   metavar='COLUMN',
                   help='Columns of --section_table to add (default: all '
                        'other columns).')
    p.add_argument('--workers', type=int, default=32,
                   help='Processes scanning the arrow files (default 32; 1 '
                        'scans in this process).')
    p.add_argument('--overwrite', action='store_true',
                   help='Replace existing outputs (each file atomically).')
    p.add_argument('--dry_run', action='store_true',
                   help='Run every step and check, write nothing; log what '
                        'would be written.')
    return p.parse_args(argv)


def _population_tag(args):
    """The name tag of a screened population: --population_tag (default
    DEFAULT_POPULATION_TAG) with --exclude_sections, else None (refused
    without --exclude_sections). Attributes are read with getattr, so that
    Namespaces without the screening options work."""
    tag = getattr(args, 'population_tag', None)
    if not getattr(args, 'exclude_sections', None):
        if tag is not None:
            raise Failure('--population_tag names a screened population: '
                          'give it together with --exclude_sections.')
        return None
    tag = DEFAULT_POPULATION_TAG if tag is None else str(tag)
    if (not re.fullmatch(POPULATION_TAG_PATTERN, tag)
            or tag.startswith('sub') or re.fullmatch(r'n\d+', tag)):
        raise Failure(
            f'--population_tag {tag!r}: use a lower-case letter, then up to '
            '15 lower-case letters or digits, not starting with "sub" (the '
            'fraction subsets) and not "n" plus digits (the totals), e.g. '
            f'{DEFAULT_POPULATION_TAG}.')
    return tag


def _total_requests(args, tag, alpha):
    """
    The subsets of given sizes, before the overwrite guard (no corpus):
    --totals (whole numbers >= 1) and the n_rows of each --match_records
    record (small JSON files; checked against the corpus and the parent
    split once they are read). A total listed twice is refused. Each request:
    {kind 'total', text, split, total, source ('totals' or 'match_records'),
    matched ({path, sha256, split, n_rows, terra_commit} or None), record
    (the matched record or None), warnings}.
    """
    requests = []
    for text in getattr(args, 'totals', None) or []:
        text = str(text)
        if not re.fullmatch(r'[0-9]+', text.strip()) or int(text) < 1:
            raise Failure(f'--totals {text!r}: give whole numbers of rows >= '
                          '1, e.g. 9603194.')
        requests.append({'kind': 'total', 'text': text.strip(),
                         'total': int(text), 'source': 'totals',
                         'matched': None, 'record': None, 'warnings': []})
    for path in getattr(args, 'match_records', None) or []:
        path = os.path.abspath(path)
        rec = _read_json(path)
        n_rows = rec.get('n_rows') if isinstance(rec, dict) else None
        if type(n_rows) is not int or n_rows < 1:
            raise Failure(f"--match_records '{path}': not a subset record with "
                          f'a number of rows (n_rows {n_rows!r}); give the '
                          '.pkl.json record of a subset of this parent split.')
        requests.append({
            'kind': 'total', 'text': str(n_rows), 'total': n_rows,
            'source': 'match_records',
            'matched': {'path': path, 'sha256': sha256(path),
                        'split': rec.get('split'), 'n_rows': n_rows,
                        'terra_commit': rec.get('terra_commit')},
            'record': rec, 'warnings': []})
    values = [r['total'] for r in requests]
    twice = sorted({v for v in values if values.count(v) > 1})
    if twice:
        raise Failure('a total is listed twice (--totals and the n_rows of '
                      f'--match_records): {twice}; every subset needs its own '
                      'total.')
    for r in requests:
        r['split'] = subset_split_name(args.split, None, alpha,
                                       args.min_per_section, args.seed,
                                       tag=tag, total=r['total'])
    return requests


def _match_record_problems(rec, name, n_corpus_rows, parent_split,
                           parent_sha256, n_parent_rows):
    """Why a --match_records record is not a subset record of this corpus
    and parent split (empty if it is)."""
    def part(key):
        value = rec.get(key)
        return value if isinstance(value, dict) else {}
    corpus, parent, sampling = part('corpus'), part('parent'), part('sampling')
    problems = []
    if rec.get('format') != RECORD_FORMAT:
        problems.append(f"format {rec.get('format')!r}, not {RECORD_FORMAT!r}")
    if corpus.get('name') != name:
        problems.append(f"corpus name {corpus.get('name')!r}, this corpus is "
                        f'{name!r}')
    if corpus.get('n_rows') != n_corpus_rows:
        problems.append(f"corpus n_rows {corpus.get('n_rows')!r}, this corpus "
                        f'has {n_corpus_rows:,}')
    if parent.get('split') != parent_split:
        problems.append(f"parent split {parent.get('split')!r}, not "
                        f'{parent_split!r}')
    if parent.get('sha256') != parent_sha256:
        problems.append(f"parent sha256 {str(parent.get('sha256'))[:12]}..., "
                        f'the parent split is {parent_sha256[:12]}... now')
    if parent.get('n_rows') != n_parent_rows:
        problems.append(f"parent n_rows {parent.get('n_rows')!r}, the parent "
                        f'split has {n_parent_rows:,}')
    if rec.get('n_rows') != sampling.get('T'):
        problems.append(f"n_rows {rec.get('n_rows')!r} is not its sampling T "
                        f"{sampling.get('T')!r}")
    return problems


def _settings(args):
    """The checked settings: fractions (ascending), names, allocation. The
    fractions default to DEFAULT_FRACTIONS unless totals are requested; a
    screened population inserts its tag into the names."""
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.split or ''):
        raise Failure(f'--split {args.split!r}: use letters, digits, _ . -.')
    if args.split.startswith('eval_'):
        raise Failure(f"--split {args.split!r}: the names eval_* are "
                      'evaluation splits (save_eval_splits.py).')
    if not 0 <= args.seed < 2 ** 63:
        raise Failure(f'--seed {args.seed}: use 0 <= seed < 2**63.')
    if args.min_per_section < 0:
        raise Failure(f'--min_per_section {args.min_per_section}: use 0 or '
                      'more.')
    if args.workers < 1:
        raise Failure(f'--workers {args.workers}: use 1 or more.')
    alpha = None
    if args.allocation == 'tempered':
        text = DEFAULT_TEMPERED_ALPHA if args.alpha is None else args.alpha
        try:
            alpha = decimal.Decimal(str(text).strip())
        except decimal.InvalidOperation:
            raise Failure(f'--alpha {text!r}: give a decimal number.') \
                from None
        if not alpha.is_finite() or not 0 <= alpha <= 1:
            raise Failure(f'--alpha {text!r}: use 0 <= alpha <= 1.')
    elif args.alpha is not None:
        raise Failure('--alpha is the exponent of --allocation tempered.')
    if getattr(args, 'allow_cell_count_mismatch', False) and not getattr(
            args, 'exclude_sections', None):
        raise Failure('--allow_cell_count_mismatch applies to the decisions '
                      'of --exclude_sections.')
    tag = _population_tag(args)
    sized = bool(getattr(args, 'totals', None)
                 or getattr(args, 'match_records', None))
    texts = getattr(args, 'fractions', None)
    if texts is None:
        texts = [] if sized else list(DEFAULT_FRACTIONS)
    if not texts and not sized:
        raise Failure('--fractions: give at least one fraction.')
    parsed = [(parse_fraction(t), str(t)) for t in texts]
    values = [v for v, _ in parsed]
    if len(set(values)) != len(values):
        raise Failure(f'--fractions {texts}: a fraction is given twice.')
    parsed.sort(key=lambda p: p[0])
    fractions = []
    for value, text in parsed:
        name = subset_split_name(args.split, value, alpha,
                                 args.min_per_section, args.seed, tag=tag)
        fractions.append({'kind': 'fraction', 'value': value, 'text': text,
                          'split': name, 'exact': Fraction(value)})
    if len({f['split'] for f in fractions}) != len(fractions):
        raise Failure(f'--fractions {texts}: two fractions have one name.')
    return fractions, alpha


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

    fractions, alpha = _settings(args)
    tag = _population_tag(args)
    totals = _total_requests(args, tag, alpha)
    exclude_path = getattr(args, 'exclude_sections', None)
    # read and checked before the overwrite guard (no corpus needed)
    decisions = read_decisions(exclude_path) if exclude_path else None
    allow_mismatch = bool(getattr(args, 'allow_cell_count_mismatch', False))
    screened = decisions is not None
    # new keys and columns appear only with the screening / totals options
    extended = screened or bool(totals)
    # every subset of the call (sorted by T once the population is known)
    requests = fractions + totals
    corpus = os.path.abspath(args.tokenized_data_folder_path.rstrip('/'))
    name = os.path.basename(corpus).removesuffix('.dataset')
    tok_dir = os.path.abspath(args.tokenizer_folder_path)
    out_dir = os.path.abspath(args.output_folder_path or tok_dir)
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
    if storage_format == 'compact' and not args.no_lengths:
        if (record.get('tokenizer') != 'CellGraphTokenizer' or not n_neighs
                or not model_input_size):
            raise Failure(
                f"'{corpus}' is compact, but its record has no k-NN layout "
                f"(tokenizer {record.get('tokenizer')!r}, n_neighs "
                f'{n_neighs!r}, model_input_size {model_input_size!r}): give '
                '--no_lengths to write no lengths lists.')
        try:
            layouts = [parse_layout(t, int(n_neighs), stride)
                       for t in args.layouts]
        except ValueError as e:
            raise Failure(str(e)) from None
        if len({lay['name'] for lay in layouts}) != len(layouts):
            raise Failure('--layouts lists a layout twice.')
    if layouts:
        neighbour_counts = sorted({lay['n_segments'] - 1 for lay in layouts},
                                  reverse=True)
    else:
        neighbour_counts = [int(n_neighs)] if n_neighs else []

    # ---- outputs; nothing is read before the overwrite guard
    parent_path = os.path.join(
        tok_dir, f'{name}_precomputed_split_{args.split}.pkl')
    parent_lists = {lay['name']: os.path.join(
        tok_dir, f"{name}_n_nonzero_tokens_{args.split}_{lay['name']}.pkl")
        for lay in layouts}
    for f in requests:
        split = f['split']
        f['paths'] = {
            'split': os.path.join(out_dir,
                                  f'{name}_precomputed_split_{split}.pkl'),
            'lengths': {lay['name']: os.path.join(
                out_dir, f"{name}_n_nonzero_tokens_{split}_{lay['name']}.pkl")
                for lay in layouts},
            'composition': os.path.join(
                out_dir, f'{name}_subsample_{split}_composition.tsv'),
            'summary': os.path.join(
                out_dir, f'{name}_subsample_{split}_summary.json'),
        }
        f['paths']['record'] = f['paths']['split'] + '.json'
    outputs = [p for f in requests for p in (
        f['paths']['split'], f['paths']['record'], f['paths']['composition'],
        f['paths']['summary'],
        *[q for p in f['paths']['lengths'].values()
          for q in (p, p + '.json')])]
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
        raise Failure('outputs exist (--overwrite replaces them):\n  '
                      + '\n  '.join(existing))
    if os.path.realpath(parent_path) in {os.path.realpath(p)
                                         for p in outputs}:
        raise Failure('an output would replace the parent split.')
    output_set = {os.path.realpath(p) for p in outputs}
    replaced = [f['matched']['path'] for f in totals if f['matched']
                and os.path.realpath(f['matched']['path']) in output_set]
    if decisions is not None and os.path.realpath(
            decisions['path']) in output_set:
        replaced.append(decisions['path'])
    if replaced:
        raise Failure(f'outputs of this run would replace its inputs: '
                      f'{replaced}.')
    if not os.path.isfile(parent_path):
        raise Failure(f"the parent split '{parent_path}' does not exist.")
    missing = [k for k, p in parent_lists.items()
               if not (os.path.isfile(p) and os.path.isfile(p + '.json'))]
    if missing:
        present = sorted(
            n[len(f'{name}_n_nonzero_tokens_{args.split}_'):-len('.pkl')]
            for n in os.listdir(tok_dir)
            if n.startswith(f'{name}_n_nonzero_tokens_{args.split}_')
            and n.endswith('.pkl'))
        raise Failure(f'the parent split has no lengths list (+ .json) of '
                      f'the layouts {missing} in {tok_dir} (lists there: '
                      f'{present}); --layouts narrows the set, --no_lengths '
                      'writes none.')
    table, table_columns = (read_section_table(args.section_table,
                                               args.section_table_columns)
                            if args.section_table else ({}, []))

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
    value_columns = [f'{n}_value' for n in SPECIAL_NAMES
                     if f'{n}_value' in ds.column_names]
    logger.info(f'{len(ds):,} rows in {len(files):,} files '
                f'({time.time() - t0:.0f} s); special-value columns: '
                f'{value_columns or "none"}')

    # ---- the parent lists' records (no corpus pass)
    parent_size = os.path.getsize(parent_path)
    parent_sha256 = sha256(parent_path)
    corpus_record_path = os.path.join(corpus, TOKENIZER_PARAMS_FILE)
    corpus_record_sha256 = (sha256(corpus_record_path)
                            if os.path.isfile(corpus_record_path) else None)
    other_corpus_record = []
    parent_list_records = {}
    for lay in layouts:
        key = lay['name']
        with open(parent_lists[key] + '.json') as fh:
            try:
                rec = json.load(fh)
            except ValueError as e:
                raise Failure(f"'{parent_lists[key]}.json': {e}") from None
        problems = []
        if rec.get('format') != LENGTHS_FORMAT:
            problems.append(f"format {rec.get('format')!r}")
        if os.path.realpath(str(rec.get('tokenized_data_folder_path'))) \
                != os.path.realpath(corpus):
            problems.append(f"corpus {rec.get('tokenized_data_folder_path')}")
        if rec.get('corpus_n_rows') not in (None, len(ds)):
            problems.append(f"corpus_n_rows {rec.get('corpus_n_rows')}, the "
                            f'corpus has {len(ds):,} rows')
        recorded = str(rec.get('precomputed_split'))
        if not (os.path.realpath(recorded) == os.path.realpath(parent_path)
                or os.path.basename(recorded) == os.path.basename(
                    parent_path)):
            problems.append(f'split {recorded}')
        # the recorded file: by split_sha256, else split_size_bytes (as
        # validate_split.py checks a list against its split)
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
                          'corpus, parent split and layout:\n  '
                          + '\n  '.join(problems))
        if (rec.get('corpus_record_sha256') and corpus_record_sha256
                and rec['corpus_record_sha256'] != corpus_record_sha256):
            other_corpus_record.append(key)
        parent_list_records[key] = rec
    if other_corpus_record:
        # A warning, not a refusal: the record can change without the rows
        # (the lists are checked against the corpus rows below)
        logger.warning(
            f'the records of the parent lists {other_corpus_record} name '
            f"another {TOKENIZER_PARAMS_FILE} of the corpus (their "
            'corpus_record_sha256; the corpus has '
            f'{corpus_record_sha256[:12]}...): the corpus record changed '
            'after the lists were counted. They are checked against the '
            'corpus at 1,000 rows each; if the rows were re-tokenized, '
            'recount the lists (save_layout_n_nonzero_tokens.py) first.')

    # ---- the parent split, through TERRA (identity record vs the corpus)
    t0 = time.time()
    reader = _split_reader()
    what = f"the parent split '{parent_path}'"
    try:
        indices, parent_record = reader(parent_path, ds)
    except ValueError as e:
        raise Failure(f'{what} does not fit the corpus: {e}') from None
    except Exception as e:   # truncated, or not a pickle
        raise Failure(f'{what} cannot be read ({type(e).__name__}: {e}).') \
            from None
    if parent_record is None:
        raise Failure(f'{what} is a bare list (no TERRA record): rebuild it '
                      'with split_dataset.py.')
    parent_record = {k: v for k, v in parent_record.items()
                     if k != 'indices'}
    parent_rows = _rows_array(indices, what)
    del indices
    excluded_ids = parent_record.get('excluded_batch_ids')
    if excluded_ids is None:
        raise Failure(f'{what} records no excluded_batch_ids: the subsets '
                      'need the held-out batches it excludes (training then '
                      'trusts the record instead of scanning every cell id).')
    excluded_ids = sorted(str(b) for b in excluded_ids)
    n_par = len(parent_rows)
    if n_par == 0:
        raise Failure(f'{what} has no rows.')
    if parent_rows[0] < 0 or parent_rows[-1] >= len(ds) or np.any(
            np.diff(parent_rows) <= 0):
        raise Failure(f'{what}: its rows are not strictly increasing within '
                      'the corpus.')
    logger.info(f'parent split {parent_path}: {n_par:,} rows, '
                f'{len(excluded_ids)} excluded batch ids '
                f'({time.time() - t0:.0f} s)')
    # ---- the match records against this corpus and parent split
    matched = [f for f in totals if f['matched']]
    if matched:
        terra_dir = os.path.dirname(os.path.abspath(
            sys.modules['terra'].__file__))
        run_terra_commit = _code_commit(terra_dir, os.path.dirname(
            os.path.dirname(terra_dir)), 'TERRA_COMMIT')
        for f in matched:
            rec, path = f['record'], f['matched']['path']
            problems = _match_record_problems(rec, name, len(ds), args.split,
                                              parent_sha256, n_par)
            if problems:
                raise Failure(f"--match_records '{path}' is not a subset "
                              'record of this corpus and parent split:\n  '
                              + '\n  '.join(problems))
            corpus_part = rec.get('corpus') if isinstance(
                rec.get('corpus'), dict) else {}
            if corpus_part.get('record_sha256') != corpus_record_sha256:
                # as for the parent lists: the record can change without the
                # rows, which the parent sha256 and n_rows pin
                f['warnings'].append(
                    'its corpus record_sha256 '
                    f"{str(corpus_part.get('record_sha256'))[:12]}... is not "
                    f"the corpus's {TOKENIZER_PARAMS_FILE} "
                    f'({str(corpus_record_sha256)[:12]}...): the corpus record '
                    'changed after the matched subset was made')
            if rec.get('terra_commit') != run_terra_commit:
                f['warnings'].append(
                    f"the matched subset was made with TERRA "
                    f"{rec.get('terra_commit')}, this run uses "
                    f'{run_terra_commit}: set TERRA_SRC to the same export')
            for warning in f['warnings']:
                logger.warning(f"--match_records '{path}': {warning}")
            logger.info(f"--match_records '{path}': {f['total']:,} rows "
                        f"({f['matched']['split']}) -> {f['split']}")
    heldout_note = None
    try:
        from heldout_batch_ids import TEST_BATCH_IDS, VAL_BATCH_IDS
        heldout = set(VAL_BATCH_IDS) | set(TEST_BATCH_IDS)
        heldout_note = heldout <= set(excluded_ids)
        if not heldout_note:
            logger.warning(
                f'{what} does not exclude all {len(heldout)} held-out batch '
                'ids of heldout_batch_ids.py (VAL + TEST; e.g. '
                f'{sorted(heldout - set(excluded_ids))[:5]}): a training '
                'config whose val_batch_ids / test_batch_ids are not all '
                'among the excluded ids makes every rank scan every cell id '
                'at start-up.')
    except ImportError:
        pass

    # ---- the parent lists, before the scan (a damaged list stops the job
    # here, not after it): one entry per parent row, the sum of the record,
    # and the check train() runs on a given list, at the parent's rows
    parent_list_stats = {}
    if layouts:
        t0 = time.time()
        check = _evenly_spaced(n_par)
        check_ds = ds.select(parent_rows[check].tolist())
        for lay in layouts:
            key = lay['name']
            full, digest = _read_list(parent_lists[key])
            rec = parent_list_records[key]
            if not len(full) == n_par == rec.get('n_cells'):
                raise Failure(f"'{parent_lists[key]}' has {len(full):,} "
                              f"entries (record: n_cells "
                              f"{rec.get('n_cells')}), the parent split "
                              f'{n_par:,} rows.')
            total_tokens = int(full.sum(dtype=np.int64))
            if rec.get('sum') not in (None, total_tokens):
                raise Failure(f"'{parent_lists[key]}': its entries sum to "
                              f'{total_tokens}, its record says '
                              f"{rec['sum']}.")
            try:
                check_n_nonzero_tokens(full[check].tolist(), check_ds,
                                       n_check=len(check),
                                       **layout_kwargs(lay))
            except ValueError as e:
                raise Failure(f"'{parent_lists[key]}': {e}") from None
            parent_list_stats[key] = {'sha256': digest, 'sum': total_tokens,
                                      'mean': float(full.mean())}
            del full
        del check_ds
        logger.info(f'{len(layouts)} parent lengths lists read and checked '
                    f'({time.time() - t0:.0f} s): '
                    + ', '.join(lay['name'] for lay in layouts))

    # ---- one pass over the cell ids, the files in parallel
    t0 = time.time()
    tasks = [(i, f, value_columns) for i, f in enumerate(files)]
    results = [None] * len(files)
    step = max(1, len(files) // 40)
    done = rows_done = 0
    with scanner(args.workers) as imap:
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
    per_file = np.array([r['seconds'] for r in results])
    logger.info(f'cell ids scanned in {time.time() - t0:.0f} s with '
                f'{args.workers} workers (per file: median '
                f'{np.median(per_file):.1f} s, max {per_file.max():.1f} s)')
    bad = [r for r in results if r['n_null'] or r['n_no_separator']]
    if bad:
        raise Failure(
            'cell ids without a batch id (null, or no "_"): '
            + '; '.join(f"{os.path.basename(r['path'])}: {r['n_null']} null,"
                        f" {r['n_no_separator']} without '_' "
                        f"{r['examples']}" for r in bad[:5]))

    # ---- assemble in corpus row order (files in the order of the corpus)
    offsets = np.cumsum([0] + [r['n_rows'] for r in results])
    if int(offsets[-1]) != len(ds):
        raise Failure(f'the files hold {int(offsets[-1]):,} rows, the corpus '
                      f'{len(ds):,}.')
    names = sorted(set().union(*(r['names'] for r in results)),
                   key=natural_key)
    code_of = {s: i for i, s in enumerate(names)}
    sec_all = np.empty(len(ds), dtype=np.int32)
    id_all = np.empty(len(ds), dtype=np.uint64)
    raw_values = {}
    for i, r in enumerate(results):
        a, b = int(offsets[i]), int(offsets[i + 1])
        local = np.array([code_of[s] for s in r['names']], dtype=np.int32)
        sec_all[a:b] = local[r['codes']] if b > a else 0
        id_all[a:b] = r['id64']
        for code, cols in r['values'].items():
            target = raw_values.setdefault(r['names'][code], {})
            for col, vals in cols.items():
                target.setdefault(col, set()).update(vals)
        results[i] = None
    del results
    # The scan's cells at the rows TERRA has just checked against the
    # parent's identity record (guards the assembly order)
    positions = np.asarray(parent_record['identity_positions'],
                           dtype=np.int64)
    if not np.array_equal(id_all[positions],
                          id64_many(parent_record['identity_cell_ids'])):
        raise Failure('the scan does not hold the corpus cells at the rows '
                      "of the parent's identity record (file order?).")

    # ---- the population: parent rows == rows outside the excluded batches
    excluded_set = set(excluded_ids)
    name_excluded = np.array([s in excluded_set for s in names], dtype=bool)
    unmatched = sorted(excluded_set - set(names))
    if unmatched:
        logger.warning(f'{len(unmatched)} excluded batch ids match no corpus '
                       f'row: {unmatched[:10]}')
    expected_rows = np.flatnonzero(~name_excluded[sec_all])
    if not np.array_equal(expected_rows, parent_rows):
        extra = np.setdiff1d(parent_rows, expected_rows, assume_unique=True)
        missing_rows = np.setdiff1d(expected_rows, parent_rows,
                                    assume_unique=True)

        def first(rows):
            return sorted({names[c] for c in sec_all[rows[:1000]]})[:5]
        raise Failure(
            f'{what} is not the corpus rows outside its excluded batch ids: '
            f'{len(extra):,} of its rows are in excluded batches (e.g. '
            f'{first(extra)}), {len(missing_rows):,} rows of other batches '
            f'are missing (e.g. {first(missing_rows)}).')
    del expected_rows

    # ---- strata: the parent's sections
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
    # row ranges per section, in corpus row order
    run_start = np.flatnonzero(np.r_[True, (sec[1:] != sec[:-1])
                                     | (np.diff(parent_rows) != 1)])
    run_sec = sec[run_start]
    n_row_ranges = np.bincount(run_sec, minlength=n_sec)
    _, first_run = np.unique(run_sec, return_index=True)
    first_row = parent_rows[run_start[first_run]]
    logger.info(f'{n_par:,} parent rows in {n_sec} sections (of '
                f'{len(names)} corpus sections; {int(name_excluded.sum())} '
                f'excluded); section sizes {min(sizes):,}-{max(sizes):,}, '
                f'median {int(np.median(sizes)):,}')

    # ---- the population: the parent sections the decisions keep (all of
    # them without --exclude_sections)
    screen_info = None
    if screened:
        corpus_counts = dict(zip(names, np.bincount(
            sec_all, minlength=len(names)).tolist()))
        kept_mask, screen_info = apply_decisions(
            decisions, sections, sizes, corpus_counts, excluded_ids,
            allow_mismatch)
        del corpus_counts
    else:
        kept_mask = np.ones(n_sec, dtype=bool)
    pop = [s for s in range(n_sec) if kept_mask[s]]
    screened_out = [s for s in range(n_sec) if not kept_mask[s]]
    sizes_pop = [sizes[s] for s in pop]
    n_pop = sum(sizes_pop)
    screened_out_names = {sections[s] for s in screened_out}
    if screened:
        logger.info(f'screened population: {n_pop:,} rows in {len(pop)} kept '
                    f'sections; {len(screened_out)} sections '
                    f'({n_par - n_pop:,} rows) screened out by '
                    f"{os.path.basename(decisions['path'])}")

    # ---- keys and the order within each section
    t0 = time.time()
    keys = row_keys(id_all[parent_rows], args.seed)
    order = np.lexsort((keys, sec))
    sorted_sec = sec[order]
    sorted_keys = keys[order]
    duplicate_keys = int(np.count_nonzero(
        (sorted_keys[1:] == sorted_keys[:-1])
        & (sorted_sec[1:] == sorted_sec[:-1])))
    del sorted_keys, keys
    if duplicate_keys:
        logger.warning(f'{duplicate_keys} cells share a key with another '
                       'cell of their section (duplicate cell ids?); they are '
                       'ordered by row.')
    starts = np.zeros(n_sec, dtype=np.int64)
    np.cumsum(np.asarray(sizes[:-1], dtype=np.int64), out=starts[1:])
    rank = np.empty(n_par, dtype=np.int32)
    rank[order] = np.arange(n_par, dtype=np.int64) - starts[sorted_sec]
    del order, sorted_sec
    logger.info(f'keys and ranks of {n_par:,} rows in '
                f'{time.time() - t0:.0f} s')

    # ---- quotas (Webster with floors, caps and the seeded tie order)
    weights = section_weights(sizes, alpha)
    floors = [min(args.min_per_section, n) for n in sizes]
    tie_keys = [tie_key(s, args.seed) for s in sections]
    tie_rank = [0] * n_sec
    for r, s in enumerate(sorted(range(n_sec),
                                 key=lambda s: (tie_keys[s], sections[s]))):
        tie_rank[s] = r
    # the population's: weights and floors per section; tie ranks dense over
    # the kept sections in the order of the full tie order (all sections
    # kept: the full ranks, hence the same quotas)
    weights_pop = [weights[s] for s in pop]
    floors_pop = [floors[s] for s in pop]
    tie_rank_pop = [0] * len(pop)
    for r, i in enumerate(sorted(range(len(pop)),
                                 key=lambda i: tie_rank[pop[i]])):
        tie_rank_pop[i] = r
    population = ('screened population' if screened else 'parent split')
    for f in requests:
        if f['kind'] == 'fraction':
            total = target_total(f['exact'], n_pop)
            if total < sum(floors_pop):
                raise Failure(
                    f"fraction {f['text']}: {total:,} cells are fewer than "
                    f'the {sum(floors_pop):,} that the minimum of '
                    f'{args.min_per_section} per section takes from the '
                    f'{len(pop)} sections; give a larger fraction or a '
                    'smaller --min_per_section (0: strictly proportional).')
            if total == 0:
                raise Failure(f"fraction {f['text']}: {f['text']} of "
                              f'{n_pop:,} rows rounds to no row.')
            f['total'] = total
            continue
        total = f['total']
        what = f"total {total:,} ({_source_text(f)})"
        if total > n_pop:
            raise Failure(f'{what}: more than the {n_pop:,} rows of the '
                          f'{population}.')
        if total < sum(floors_pop):
            raise Failure(
                f'{what}: fewer than the {sum(floors_pop):,} cells that the '
                f'minimum of {args.min_per_section} per section takes from '
                f'the {len(pop)} sections; give a larger total or a smaller '
                '--min_per_section (0: strictly proportional).')
        if total <= 0:
            raise Failure(f'{what}: a subset needs at least one row.')
        # the exact fraction of a total, wherever a fraction is used
        f['exact'] = Fraction(total, n_pop)
    # nested in the order of T (stable: fractions stay in their order)
    requests.sort(key=lambda f: f['total'])
    if totals:
        for a, b in zip(requests, requests[1:]):
            if a['total'] == b['total']:
                raise Failure(f"identical subsets: {a['split']} and "
                              f"{b['split']} both have {a['total']:,} rows; "
                              'drop one of the requests.')
    previous = None
    for f in requests:
        quotas_pop, info_pop = webster(sizes_pop, weights_pop, floors_pop,
                                       f['total'], tie_rank_pop)
        labels_pop = quota_labels(sizes_pop, weights_pop, floors_pop,
                                  quotas_pop, info_pop)
        # back to the parent sections: screened-out sections get no cell
        quotas = [0] * n_sec
        labels = ['excluded'] * n_sec
        for i, s in enumerate(pop):
            quotas[s] = quotas_pop[i]
            labels[s] = labels_pop[i]
        info = {'lambda': info_pop['lambda'],
                'tied': [pop[i] for i in info_pop['tied']],
                'tie_in': [pop[i] for i in info_pop['tie_in']]}
        if previous is not None and any(a > b for a, b in zip(previous,
                                                              quotas)):
            raise AssertionError('quotas not nested across fractions.')
        previous = quotas
        f.update(quotas=quotas, info=info, labels=labels)

    # ---- the subsets and their checks
    t0 = time.time()

    def row_problems(rows, f):
        # recounted from the rows' own sections (not from the positions
        # that selected them)
        return _row_problems(rows, f['total'], f['quotas'], parent_rows,
                             remap, sec_all, name_excluded,
                             args.min_per_section,
                             kept=kept_mask if screened else None)
    for f in requests:
        pos = np.flatnonzero(rank < np.asarray(f['quotas'],
                                               dtype=np.int32)[sec])
        rows = parent_rows[pos]
        problems = row_problems(rows, f)
        if problems:
            label = (f"fraction {f['text']}" if f['kind'] == 'fraction'
                     else f"total {f['total']:,}")
            raise Failure(f'{label}: ' + '; '.join(problems))
        f.update(pos=pos, rows=rows)
    for small, large in zip(requests, requests[1:]):
        if not _is_subset(small['rows'], large['rows']):
            raise Failure(f"the {small['split']} rows are not all in "
                          f"{large['split']}.")
    del rank
    # Read-back through the corpus: the cells of evenly spaced subset rows
    for f in requests:
        check = f['rows'][_evenly_spaced(len(f['rows']))]
        ids = _cell_ids_at(ds, check)
        if not np.array_equal(id64_many(ids), id_all[check]):
            raise Failure(f"{f['split']}: the corpus rows read back do not "
                          'hold the cells the scan found.')
        back = [str(b) for b in _batch_ids_from_cell_ids(
            np.asarray(ids, dtype='U'))]
        if back != [names[c] for c in sec_all[check]] or any(
                b in excluded_set for b in back):
            raise Failure(f"{f['split']}: the sections of the rows read back "
                          'are not those of the scan, or excluded.')
        if any(b in screened_out_names for b in back):
            raise Failure(f"{f['split']}: rows read back belong to sections "
                          'the decisions screen out.')
    logger.info(f'subsets selected and checked in {time.time() - t0:.0f} s: '
                + ', '.join(f"{f['split']} {f['total']:,} rows"
                            for f in requests))

    # ---- lengths lists: the parent's at the subsets' positions
    tokens = {}
    parent_tokens = {}
    pop_tokens = {}
    derived_from = {}
    pop_pos = np.flatnonzero(kept_mask[sec]) if screened else None
    for lay in layouts:
        t1 = time.time()
        key = lay['name']
        full, digest = _read_list(parent_lists[key])
        stats = parent_list_stats[key]
        if digest != stats['sha256']:
            raise Failure(f"'{parent_lists[key]}' changed while the job ran "
                          '(its sha256 is not that of the list checked '
                          'before the scan).')
        rec = parent_list_records[key]
        parent_tokens[key] = {'sum': stats['sum'], 'mean': stats['mean']}
        if screened:
            # the population's tokens (the parent list at its rows)
            pop_list = full[pop_pos]
            pop_tokens[key] = {'sum': int(pop_list.sum(dtype=np.int64)),
                               'mean': float(pop_list.mean())}
            del pop_list
        derived_from[key] = {'path': parent_lists[key],
                             'size_bytes': os.path.getsize(parent_lists[key]),
                             'sha256': digest, 'created': rec.get('created')}
        for f in requests:
            sub = full[f['pos']]
            # the check train() runs on a given list, at its rows
            check = _evenly_spaced(len(sub))
            try:
                check_n_nonzero_tokens(
                    sub[check].tolist(),
                    ds.select(f['rows'][check].tolist()),
                    n_check=len(check), **layout_kwargs(lay))
            except ValueError as e:
                raise Failure(f"{f['split']}, layout {key}: {e}") from None
            f.setdefault('lengths', {})[key] = sub
            tokens.setdefault(f['split'], {})[key] = np.bincount(
                sec[f['pos']], weights=sub.astype(np.float64),
                minlength=n_sec).astype(np.int64)
        del full
        logger.info(f'{key}: subsets sliced from the parent list (read '
                    f'again, unchanged) and checked ({time.time() - t1:.0f} '
                    's)')

    # ---- annotations
    annotations_source = 'none'
    decode = None
    registry_panels = bool(record.get('gene_panel_registry_sha256'))
    if value_columns:
        annotations_source = 'raw_values'
        dict_path = args.token_dictionary or os.path.join(
            tok_dir, DEFAULT_TOKEN_DICTIONARY)
        if args.token_dictionary and not os.path.isfile(dict_path):
            raise Failure(f"--token_dictionary '{dict_path}' does not "
                          'exist.')
        if os.path.isfile(dict_path):
            expected = record.get('token_dictionary_sha256')
            if expected and sha256(dict_path) == expected:
                with open(dict_path, 'rb') as fh:
                    decode = special_value_decoder(pickle.load(fh))
                annotations_source = ('token_dictionary' if decode is not None
                                      else 'raw_values')
            else:
                logger.warning(
                    f"the token dictionary '{dict_path}' is not the one the "
                    f"corpus was tokenized with (record: "
                    f'token_dictionary_sha256 {expected!r}): special values '
                    'are reported raw.')
        else:
            logger.warning(f"no token dictionary at '{dict_path}': special "
                           'values are reported raw.')
    annotations, mismatched, mixed = section_annotations(
        raw_values, sections, decode, registry_panels)
    if mismatched:
        logger.warning(f'{len(mismatched)} sections whose batch value is not '
                       f'their batch id: {mismatched[:5]}')
    if mixed:
        logger.warning(f'{len(mixed)} section columns with several values '
                       f'(mixed): {mixed[:5]}')
    if table:
        no_rows = sorted(set(table) - set(sections))
        if no_rows:
            logger.info(f'--section_table: {len(no_rows)} keys without parent '
                        f'rows (e.g. {no_rows[:3]})')
        absent = [s for s in sections if s not in table]
        if absent:
            logger.warning(f'--section_table: no row for {len(absent)} '
                           f'sections (e.g. {absent[:3]})')

    # ---- per fraction: composition, summary, exposure (every quantity of
    # the population: the parent without --exclude_sections; screened-out
    # sections stay in the table with no cell)
    group_columns = ['dataset_id'] + list(ANNOTATIONS) + [
        f'table_{c}' for c in table_columns]
    for f in requests:
        quotas, labels, lam = f['quotas'], f['labels'], f['info']['lambda']
        exact = f['exact']
        rows_tsv = []
        sec_tokens = tokens.get(f['split'], {})
        exp = {k: exposure(sizes, quotas, k) for k in neighbour_counts}
        for s, section in enumerate(sections):
            n_s, q = sizes[s], quotas[s]
            out_s = not kept_mask[s]
            row = collections.OrderedDict()
            row['section'] = section
            row['dataset_id'] = section.split('_')[0]
            for c in ANNOTATIONS:
                row[c] = annotations[section][c]
            ok = annotations[section]['batch_value_ok']
            row['batch_value_ok'] = '' if ok is None else str(ok).lower()
            for c in table_columns:
                row[f'table_{c}'] = table.get(section, {}).get(c, '')
            row['N_parent'] = n_s
            row['n'] = q
            row['n_over_N'] = _fmt(q / n_s, 6)
            row['ideal'] = _fmt(0.0 if out_s else float(exact * n_s), 3)
            row['weight'] = 0 if out_s else weights[s]
            row['webster_quotient'] = ('' if out_s else
                                       _fmt(float(lam * weights[s]), 4))
            row['rule'] = labels[s]
            row['design_weight'] = _fmt(n_s / q, 4) if q else ''
            row['first_row'] = int(first_row[s])
            row['n_row_ranges'] = int(n_row_ranges[s])
            for key in sec_tokens:
                row[f'tokens_{key}'] = int(sec_tokens[key][s])
            for k in neighbour_counts:
                row[f'exposure_k{k}'] = _fmt(exp[k][s], 4)
            if screened:
                d = decisions['rows'][section]
                row['decision'] = d['decision']
                row['decision_reason'] = d['reason']
                row['decision_source'] = d['source']
            rows_tsv.append(row)
        f['composition'] = rows_tsv
        n_cov = sum(n for n, q in zip(sizes, quotas) if q)
        f['label_counts'] = dict(sorted(collections.Counter(labels).items()))
        dev = max(abs(q - exact * n) for n, q, k in zip(sizes, quotas,
                                                        kept_mask) if k)
        exposure_summary = {}
        for k in neighbour_counts:
            exposed = sum(n * e for n, e in zip(sizes, exp[k]))
            exposure_summary[f'k{k}'] = {
                'neighbours': k,
                'exposed_share_bound': round(exposed / n_pop, 6),
                'expected_exposed_cells_bound': int(round(exposed)),
                'context_only_share_bound': round(
                    exposed / n_pop - f['total'] / n_pop, 6),
                'simple_bound': round(1 - (1 - float(exact)) ** (k + 1), 6),
            }
            if screened:
                exposure_summary[f'k{k}']['exposed_share_bound_of_parent'] = \
                    round(exposed / n_par, 6)
        token_summary = {}
        for key in sec_tokens:
            sub_sum = int(sec_tokens[key].sum())
            parent_sum = parent_tokens[key]['sum']
            entry = {'subset_sum': sub_sum, 'parent_sum': parent_sum}
            if screened:
                pop_sum = pop_tokens[key]['sum']
                entry['population_sum'] = pop_sum
                entry['ratio'] = (round(sub_sum / pop_sum, 6) if pop_sum
                                  else None)
                entry['ratio_parent'] = (round(sub_sum / parent_sum, 6)
                                         if parent_sum else None)
            else:
                entry['ratio'] = (round(sub_sum / parent_sum, 6)
                                  if parent_sum else None)
            entry['subset_mean'] = round(float(f['lengths'][key].mean()), 4)
            entry['parent_mean'] = round(parent_tokens[key]['mean'], 4)
            if screened:
                entry['population_mean'] = round(pop_tokens[key]['mean'], 4)
            token_summary[key] = entry
        groups = {}
        for column in group_columns:
            agg = collections.OrderedDict()
            for s, row in enumerate(rows_tsv):
                v = str(row[column])
                g = agg.setdefault(v, {'n_sections': 0, 'N_parent': 0,
                                       'n': 0, 'sections_floor': 0,
                                       'sections_whole': 0,
                                       'tokens': collections.Counter(),
                                       'n_sections_excluded': 0,
                                       'N_population': 0})
                if kept_mask[s]:
                    g['n_sections'] += 1
                    g['N_population'] += row['N_parent']
                else:
                    g['n_sections_excluded'] += 1
                g['N_parent'] += row['N_parent']
                g['n'] += row['n']
                g['sections_floor'] += row['rule'] == 'floor'
                g['sections_whole'] += row['rule'] == 'whole'
                for key in sec_tokens:
                    g['tokens'][key] += row[f'tokens_{key}']
            out = []
            for v in sorted(agg, key=natural_key):
                g = agg[v]
                share_parent = g['N_parent'] / n_par
                share_subset = g['n'] / f['total'] if f['total'] else 0.0
                entry = {'value': v, 'n_sections': g['n_sections']}
                if screened:
                    entry['n_sections_excluded'] = g['n_sections_excluded']
                entry['N_parent'] = g['N_parent']
                entry['share_parent'] = round(share_parent, 6)
                if screened:
                    share_pop = g['N_population'] / n_pop
                    entry['N_population'] = g['N_population']
                    entry['share_population'] = round(share_pop, 6)
                entry['n'] = g['n']
                entry['share_subset'] = round(share_subset, 6)
                if screened:
                    entry['ratio'] = (round(share_subset / share_pop, 4)
                                      if share_pop else None)
                    entry['ratio_parent'] = round(share_subset / share_parent,
                                                  4)
                else:
                    entry['ratio'] = round(share_subset / share_parent, 4)
                entry['sections_floor'] = g['sections_floor']
                entry['sections_whole'] = g['sections_whole']
                for key in sec_tokens:
                    sub_sum = token_summary[key]['subset_sum']
                    entry[f'tokens_{key}_share'] = round(
                        g['tokens'][key] / sub_sum, 6) if sub_sum else None
                out.append(entry)
            groups[column] = out
        summary = {'format': SUMMARY_FORMAT, 'split': f['split']}
        if f['kind'] == 'fraction':
            summary['fraction'] = f['text']
            summary['fraction_exact'] = (f'{exact.numerator}/'
                                         f'{exact.denominator}')
        else:
            summary.update(fraction=None, fraction_exact=None,
                           total=f['total'], total_source=f['source'])
        summary['T'] = f['total']
        summary['N'] = n_pop
        if screened:
            summary['N_parent'] = n_par
        summary['n_sections'] = len(pop)
        if screened:
            summary['n_sections_parent'] = n_sec
            summary['n_sections_excluded'] = len(screened_out)
            summary['screen'] = {
                'decisions_file': decisions['path'],
                'decisions_sha256': decisions['sha256'],
                'population_tag': tag}
        summary.update({
            'allocation': args.allocation,
            'alpha': None if alpha is None else str(alpha),
            'min_per_section': args.min_per_section, 'seed': args.seed,
            'lambda': f"{lam.numerator}/{lam.denominator}",
            'lambda_float': float(lam),
            'kish_deff': kish_deff(sizes_pop, [quotas[s] for s in pop]),
            'max_abs_n_minus_fN': round(float(dev), 6),
            'sections_covered_share': round(n_cov / n_pop, 6),
            'tied_sections': len(f['info']['tied']),
            'tie_in_sections': len(f['info']['tie_in']),
            'rules': f['label_counts'],
            'exposure': exposure_summary,
            'exposure_note': (
                'Upper bounds (every in-degree = K) of the share of parent '
                'cells read at least once, as index cell or as one of the K '
                'neighbours of a selected row, over a run; with '
                'mask.sample_segments one epoch reads fewer neighbours.'
                if not screened else
                'Upper bounds (every in-degree = K) of the share of the '
                "screened population's cells read at least once, as index "
                'cell or as one of the K neighbours of a selected row, over '
                'a run (exposed_share_bound_of_parent: the same cells over '
                'the parent split; the k-NN graph is built per section '
                'file, so screened-out sections give no neighbours); with '
                'mask.sample_segments one epoch reads fewer neighbours.'),
            'tokens': token_summary,
            'annotations_source': annotations_source,
            'groups': groups,
        })
        f['summary'] = summary
        logger.info(
            f"{f['split']}: {f['total']:,} of {n_pop:,} rows, lambda "
            f'{float(lam):.6f}, rules {f["label_counts"]}, Kish deff '
            f"{_fmt(f['summary']['kish_deff'], 6)}, max |n - fN| "
            f'{float(dev):.2f}'
            + ''.join(f"; exposure K={e['neighbours']} <= "
                      f"{e['exposed_share_bound']:.4f}"
                      for e in exposure_summary.values())
            + ''.join(f'; tokens {k} {v["ratio"]}' for k, v in
                      token_summary.items()))
        for column in ('assay',):
            for g in groups.get(column, []):
                if screened:
                    # the population's cells and share
                    logger.info(
                        f"  {column} {g['value']}: {g['n_sections']} kept "
                        f"sections, {g['N_population']:,} -> {g['n']:,} "
                        f"cells (share {g['share_population']:.4f} -> "
                        f"{g['share_subset']:.4f})")
                    continue
                logger.info(f"  {column} {g['value']}: {g['n_sections']} "
                            f"sections, {g['N_parent']:,} -> {g['n']:,} "
                            f"cells (share {g['share_parent']:.4f} -> "
                            f"{g['share_subset']:.4f})")

    # ---- write; per fraction the subset record last
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec='seconds')
    script_dir = os.path.dirname(os.path.abspath(__file__))
    terra_dir = os.path.dirname(os.path.abspath(sys.modules['terra'].__file__))
    provenance = {
        'created': now, 'host': platform.node(),
        'lsf_job_id': os.environ.get('LSB_JOBID'),
        'terra_commit': _code_commit(terra_dir, os.path.dirname(
            os.path.dirname(terra_dir)), 'TERRA_COMMIT'),
        'script_commit': _code_commit(script_dir, os.path.dirname(
            os.path.dirname(script_dir)), 'REPRO_COMMIT'),
    }
    corpus_info = {
        'tokenized_data_folder_path': corpus, 'name': name,
        'n_rows': len(ds), 'n_files': len(files),
        'storage_format': storage_format, 'n_neighs': n_neighs,
        'model_input_size': model_input_size, 'segment_length': stride,
        'record_sha256': (sha256(os.path.join(corpus, TOKENIZER_PARAMS_FILE))
                          if os.path.isfile(os.path.join(
                              corpus, TOKENIZER_PARAMS_FILE)) else None),
        'state_sha256': (sha256(os.path.join(corpus, 'state.json'))
                         if os.path.isfile(os.path.join(corpus, 'state.json'))
                         else None),
    }
    parent_info = {
        'split': args.split, 'path': parent_path, 'size_bytes': parent_size,
        'sha256': parent_sha256, 'n_rows': n_par, 'n_sections': n_sec,
        'excluded_batch_ids': excluded_ids,
        'excludes_heldout_batch_ids_py': heldout_note,
    }
    quotas_lines = {}
    for f in requests:
        quotas_lines[f['split']] = hashlib.sha256(''.join(
            f'{s}\t{n}\t{q}\n' for s, n, q in zip(sections, sizes,
                                                  f['quotas'])).encode()
                                                  ).hexdigest()
    if screened:
        # the screened-out sections in natural order (the parent's order)
        excluded_sections = [
            {'section': sections[s], 'cells': sizes[s],
             'reason': decisions['rows'][sections[s]]['reason'],
             'source': decisions['rows'][sections[s]]['source']}
            for s in screened_out]
        screen_block = {
            'decisions_file': decisions['path'],
            'decisions_sha256': decisions['sha256'],
            'decisions_size_bytes': decisions['size_bytes'],
            'population_tag': tag,
            'n_sections_parent': n_sec, 'n_sections_kept': len(pop),
            'n_sections_excluded': len(screened_out),
            'n_rows_parent': n_par, 'n_rows_kept': n_pop,
            'n_rows_excluded': n_par - n_pop,
            'excluded_sections': excluded_sections,
            'excluded_sections_sha256': hashlib.sha256(''.join(
                e['section'] + '\n' for e in excluded_sections).encode()
                ).hexdigest(),
            'n_held_out_sections': len(excluded_ids),
            'cell_count_mismatches': screen_info['cell_count_mismatches'],
            'allow_cell_count_mismatch': allow_mismatch,
        }
    summary_lines = []
    for i, f in enumerate(requests):
        paths = f['paths']
        rows = f['rows']
        if f['kind'] == 'fraction':
            of_rows = (f"({f['text']} of {n_pop:,} screened rows)"
                       if screened else f"({f['text']} of {n_par:,})")
        else:
            of_rows = (f'({_source_text(f)}) of {n_pop:,} '
                       + ('screened rows' if screened else 'rows'))
        summary_lines.append(
            f"{f['split']}: {f['total']:,} rows {of_rows}, "
            f"{len(paths['lengths'])} lengths lists\n    {paths['split']}")
        if args.dry_run:
            logger.info(f"[dry run] would write {paths['split']} (+ .json), "
                        f"{paths['composition']}, {paths['summary']} and "
                        f"{len(paths['lengths'])} lengths lists: "
                        f"{list(paths['lengths'].values())}")
            continue
        t0 = time.time()
        if os.path.lexists(paths['record']):
            # (--overwrite) the fraction is complete once its record is
            # written again
            os.remove(paths['record'])
        tmp = f"{paths['split']}.tmp-{os.getpid()}"
        try:
            save_precomputed_split(ds, rows.tolist(), tmp,
                                   excluded_batch_ids=list(excluded_ids))
            os.replace(tmp, paths['split'])
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        # read back as train() reads it (identity record vs the corpus); the
        # file must hold exactly the rows that passed the checks above (row
        # checks, nesting), so they hold for the file
        try:
            back, back_record = reader(paths['split'], ds)
        except Exception as e:   # truncated, not a pickle, another dataset
            raise Failure(f"'{paths['split']}', read back: "
                          f'{type(e).__name__}: {e}') from None
        back = _rows_array(back, f"'{paths['split']}'")
        if not np.array_equal(back, rows):
            raise Failure(f"'{paths['split']}' does not read back as the "
                          'written rows.')
        for k in ('format', 'n_rows', 'identity_positions',
                  'identity_cell_ids'):
            if (back_record or {}).get(k) != parent_record.get(k):
                raise Failure(f"'{paths['split']}': its {k} is not the "
                              "parent split's.")
        if (back_record or {}).get('excluded_batch_ids') != excluded_ids:
            raise Failure(f"'{paths['split']}': its excluded_batch_ids are "
                          "not the parent split's.")
        split_size = os.path.getsize(paths['split'])
        split_sha256 = sha256(paths['split'])
        subsample = {'fraction': (f['text'] if f['kind'] == 'fraction'
                                  else None),
                     'seed': args.seed,
                     'key_version': KEY_VERSION,
                     'allocation_version': ALLOCATION_VERSION,
                     'record': os.path.basename(paths['record'])}
        if extended:
            subsample.update({
                'population_tag': tag if screened else None,
                'decisions_sha256': (decisions['sha256'] if screened
                                     else None),
                'total': f['total'] if f['kind'] == 'total' else None})
        for lay in layouts:
            key = lay['name']
            sub = f['lengths'][key]
            out_list = _int_list(sub)
            path = paths['lengths'][key]
            write_atomic(path, lambda fh: pickle.dump(
                out_list, fh, protocol=pickle.HIGHEST_PROTOCOL))
            list_record = dict(parent_list_records[key])
            list_record.update({
                'precomputed_split': paths['split'],
                'split': f['split'],
                'split_size_bytes': split_size,
                'split_sha256': split_sha256,
                **provenance,
                'n_cells': len(sub), 'sum': int(sub.sum(dtype=np.int64)),
                'mean': float(sub.mean()), 'min': int(sub.min()),
                'max': int(sub.max()),
                'derived_from': derived_from[key],
                'subsample': subsample,
            })
            _write_json(path + '.json', list_record)
        if not extended:
            header = (f"# {os.path.basename(paths['record'])}: "
                      f"{f['split']}, {f['total']} of the {n_par} rows of "
                      f'{os.path.basename(parent_path)}\n')
        else:
            count = (f"{f['total']}" if f['kind'] == 'fraction'
                     else f"{f['total']} rows ({_source_text(f)})")
            if screened:
                of = (f'the {n_pop} rows of the screened population ({n_par} '
                      f'rows of {os.path.basename(parent_path)}, '
                      f'{len(screened_out)} sections screened out by '
                      f"{os.path.basename(decisions['path'])})")
            else:
                of = f'the {n_par} rows of {os.path.basename(parent_path)}'
            header = (f"# {os.path.basename(paths['record'])}: "
                      f"{f['split']}, {count} of {of}\n")
        columns = list(f['composition'][0].keys())

        def write_tsv(fh, f=f, header=header, columns=columns):
            text = header + '\t'.join(columns) + '\n' + ''.join(
                '\t'.join(_tsv_cell(row[c]) for c in columns) + '\n'
                for row in f['composition'])
            fh.write(text.encode('utf-8'))
        write_atomic(paths['composition'], write_tsv)
        _write_json(paths['summary'], f['summary'])
        # Read back what was written: each list (and its record) as train()
        # checks it, with the rows read back from the split; the tables
        if layouts:
            subset_ds = ds.select(back)
            for lay in layouts:
                _verify_written_list(
                    paths['lengths'][lay['name']], f['lengths'][lay['name']],
                    paths['split'], split_sha256, split_size, lay, subset_ds,
                    check_n_nonzero_tokens)
            del subset_ds
        _verify_written_tables(paths['composition'], paths['summary'],
                               sections, sizes, f)
        contains = [{'split': g['split'], 'checked': True}
                    for g in requests[:i]]
        nested_in = [{'split': g['split'], 'checked': True}
                     for g in requests[i + 1:]]
        sel_ids = np.sort(id_all[rows]).astype('<u8')
        info = f['info']
        if f['kind'] == 'fraction':
            sampling = {
                'fraction': f['text'],
                'fraction_exact': (f"{f['exact'].numerator}/"
                                   f"{f['exact'].denominator}")}
        else:
            sampling = {'fraction': None, 'fraction_exact': None,
                        'total': f['total'], 'total_source': f['source'],
                        'matched_record': (
                            dict(f['matched'], warnings=list(f['warnings']))
                            if f['matched'] else None)}
        sampling['T'] = f['total']
        if extended:
            sampling['N'] = n_pop
        sampling.update({
            'seed': args.seed,
            'key_version': KEY_VERSION, 'section_rule': SECTION_RULE,
            'allocation': {
                'version': ALLOCATION_VERSION,
                'method': args.allocation,
                'alpha': None if alpha is None else str(alpha),
                'weight_scale_bits': (WEIGHT_SCALE_BITS
                                      if alpha is not None else None),
                'min_per_section': args.min_per_section,
                'lambda': (f"{info['lambda'].numerator}/"
                           f"{info['lambda'].denominator}"),
                'lambda_float': float(info['lambda']),
                'rules': f['label_counts'],
                'tied_sections': [sections[s] for s in info['tied']],
                'tie_in_sections': [sections[s] for s in info['tie_in']],
                'tie_rule': TIE_RULE,
            },
            'quotas_sha256': quotas_lines[f['split']],
            'duplicate_keys': duplicate_keys,
        })
        subset_record = {
            'format': RECORD_FORMAT,
            'split': f['split'],
            'split_file': os.path.basename(paths['split']),
            'split_sha256': split_sha256,
            'split_size_bytes': split_size,
            'split_format': PRECOMPUTED_SPLIT_FORMAT,
            'n_rows': len(rows),
            'first_row': int(rows[0]), 'last_row': int(rows[-1]),
            'n_row_ranges': _n_ranges(rows),
            'rows_sha256': _sha256_bytes(rows.astype('<i8').tobytes()),
            'cell_set_sha256': _sha256_bytes(sel_ids.tobytes()),
            'parent': parent_info,
            'corpus': corpus_info,
            'sampling': sampling,
        }
        if screened:
            subset_record['screen'] = screen_block
        subset_record.update({
            'nesting': {'contains': contains, 'nested_in': nested_in},
            'results': {
                'kish_deff': f['summary']['kish_deff'],
                'max_abs_n_minus_fN': f['summary']['max_abs_n_minus_fN'],
                'exposure': f['summary']['exposure'],
                'tokens': f['summary']['tokens'],
                'lengths': {k: os.path.basename(p)
                            for k, p in paths['lengths'].items()},
                'composition_file': os.path.basename(paths['composition']),
                'summary_file': os.path.basename(paths['summary']),
                'annotations_source': annotations_source,
            },
            **provenance,
            'command': command,
            'versions': {'python': platform.python_version(),
                         'numpy': np.__version__,
                         'datasets': datasets.__version__},
        })
        if screened:
            # the record names the decisions file: it must still be the one
            # the population was taken from (else no record: incomplete)
            _check_decisions_unchanged(decisions, f['split'])
        _write_json(paths['record'], subset_record)
        # the record, read back, names the split file as it is now
        record_back = _read_json(paths['record'])
        if (record_back.get('split_sha256') != sha256(paths['split'])
                or record_back.get('n_rows') != f['total']):
            os.remove(paths['record'])
            raise Failure(f"'{paths['record']}' does not read back as the "
                          'record of the split file (removed: the fraction '
                          'is incomplete).')
        logger.info(f"{f['split']}: wrote {paths['split']} (+ .json), the "
                    f"tables and {len(paths['lengths'])} lengths lists, and "
                    f'read them back ({time.time() - t0:.0f} s)')
    print(('\n[dry run: nothing written]\n' if args.dry_run else '\n')
          + 'Subsets of ' + os.path.basename(parent_path) + ':\n  '
          + '\n  '.join(summary_lines))
    if requests:
        f = requests[-1]
        # the list of the TERRA-96M recipe's layout, if there is one
        example = f['paths']['lengths'].get('10x256') or next(
            iter(f['paths']['lengths'].values()), None)
        print('\nTrain on a subset: give the model config its split and the '
              'lengths list of its layout, e.g.\n'
              '  make_test_run_configs.py ... --precomputed_split '
              f"{f['paths']['split']}"
              + (f' --precomputed_n_nonzero_tokens {example}' if example
                 else '')
              + '\nIterations per epoch at 8 GPUs x 256: '
              + ', '.join(f"{g['split']} {-(-g['total'] // 8) // 256:,}"
                          for g in requests)
              + ' (schedules count in epochs: README, Data Preparation).')
    result = {'name': name, 'sections': sections, 'sizes': sizes,
              'parent_rows': parent_rows, 'excluded_batch_ids': excluded_ids,
              'annotations': annotations, 'annotations_source':
              annotations_source, 'batch_mismatches': mismatched,
              'duplicate_keys': duplicate_keys,
              # every subset of the call, fractions and totals, in T order
              'fractions': {f['split']: f for f in requests},
              # the sampled population (the parent without --exclude_sections)
              'population': {
                  'kept': [sections[s] for s in pop],
                  'excluded': [sections[s] for s in screened_out],
                  'N_pop': n_pop,
                  'decisions_sha256': (decisions['sha256'] if screened
                                       else None)}}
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
