#!/usr/bin/env python
"""
Independent check of the cluster-stratified subsets that
cluster_stratified_split.py wrote into a tokenizer folder. It reads only the
split pickles (as dicts), the lengths lists and their .json records, the
subset's record, tables and summary, the baseline's composition table
(subsample_train_split.py) and the cluster label files: no corpus pass, no
TERRA, and no code shared with the job (the keys, the tempered weights and
the Webster allocation are implemented again here, seat by seat with exact
fractions).

Per subset (--splits, default: every subset in the folder whose record has
the job's format, i.e. every complete one):
- the record names the split file (sha256, size, rows, rows_sha256), the
  parent and baseline splits as they are now (sha256, rows) and the labels'
  manifest (sha256), and every output file has the sha256 the record gives;
- the split's TERRA record (format, n_rows, identity rows and cell ids,
  excluded batch ids) is the parent's; the rows of the subset and of the
  baseline are strictly ascending rows of the parent; as many as the
  baseline's;
- the sections table lists the baseline composition table's sections with
  their N_parent and quotas (Q = n), none of them an excluded batch id; its
  row ranges partition the parent rows (with the composition table's
  first_row and n_row_ranges); the rows of the subset and of the baseline
  recounted per section from the ranges are Q, and their overlap recounted
  per section is the sections table's;
- the label files: every section in the manifest, the npz sha256 = the
  json's = the manifest's, the npz cluster sizes = the json's, the cells =
  N_parent, id64 strictly ascending, the json's section and cluster medians
  those of the npz's total_counts and n_genes (the low-quality flags read
  them), and the record's sections_sha256;
- the allocation of every section, recomputed from the label jsons (sizes,
  medians) and the record's settings (alpha, max_boost, low_quality_ratio,
  seed): low-quality flags, n_F, caps (and whether they were dropped), the
  Webster weights and the cells per cluster equal the clusters table;
- the cells, recomputed from the label files alone (a cell's key depends
  only on its id64 and the seed, and the label files hold every cell's id64
  and cluster): the n smallest keys of every cluster are the subset's cells
  (the record's cell_set_sha256), which ties the clusters the job gave the
  rows to the label files; when the baseline has a record of the same key
  version, the Q smallest keys of each section with its seed are the
  baseline's cells (its record's cell_set_sha256, computed from the corpus:
  this ties the label files to the corpus cells), and the clusters table's
  n_baseline and n_overlap, recounted per cluster from both sets;
- the clusters table's baseline cells add up to Q per section, its overlaps
  to the sections table's (and are min(n, n_baseline) when the record says
  the subsets are coupled);
- each lengths list is the parent's list at the subset rows, its record
  names the subset split (path, size, sha256), the cells, the sum, the
  parent list's layout and the parent list (sha256); the tokens per section
  of the sections table (new and baseline) recounted from the lists;
- the summary's split, rows, overlap and the new shares of rare and
  low-quality clusters.

Prints one PASS or FAIL line per check (a subset whose files cannot be read
gets a FAIL line, and the other subsets are still checked), then RESULT:
PASS or RESULT: FAIL; exits 1 on any FAIL (2 on bad arguments). Memory: the
parent split of hst_corpus_110m (96M rows) is read as Python ints, about
3.5 GB, plus one parent lengths list (0.4 GB) at a time: run it on a compute
node (e.g. bsub -Is -G team361 -q normal -M 16G
-R "select[mem>16G] rusage[mem=16G]" bash).

usage:
  python analysis/data_preparation/checks/check_cluster_split.py \\
      --tokenizer_folder_path <folder> --name <corpus name> \\
      [--splits train_sub1pct_cs_a0p5] [--labels_folder_path <labels>]
"""
import argparse
import csv
import decimal
import hashlib
import heapq
import json
import os
import pickle
import sys
from fractions import Fraction

import numpy as np

RECORD_FORMAT = 'terra_cluster_strat_split_v1'
LIST_FORMAT = 'terra_layout_n_nonzero_tokens_v1'
ALLOCATION_VERSION = 'cluster-webster-v1'
KEY_VERSION = 'blake2b64-splitmix64-v1'
SPLIT_KEYS = ('format', 'n_rows', 'identity_positions', 'identity_cell_ids',
              'excluded_batch_ids')
# The keys of the specification (subsample_train_split.py: personalized
# blake2b-64 ids, SplitMix64 mixing; the cluster tie order of
# cluster_stratified_split.py)
MASK64 = (1 << 64) - 1
MIX1 = 0xBF58476D1CE4E5B9
MIX2 = 0x94D049BB133111EB
PERSON = b'terra-subsample'
DOMAIN = int.from_bytes(b'corpsubs', 'big')
STREAM_ROW = 0xD1B54A32D192ED03
STREAM_CLUSTER_TIE = 0x9E3779B97F4A7C15
WEIGHT_SCALE = 1 << 20
RARE = Fraction(1, 100)
# The json medians are those of the npz arrays (cluster_sections.py writes
# both from the same values); a relative tolerance far above float rounding
MEDIAN_RTOL = 1e-5
FAILED = []


def check(ok, what):
    print(('PASS ' if ok else 'FAIL ') + what, flush=True)
    if not ok:
        FAILED.append(what)
    return ok


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 24), b''):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    with open(path, 'rb') as fh:
        return pickle.load(fh)


def read_json(path):
    with open(path) as fh:
        return json.load(fh)


def rows_of(split):
    """The rows of a split dict, removed from it (a 96M-row list of Python
    ints takes about 3.5 GB)."""
    return np.asarray(split.pop('indices'), dtype=np.int64)


def lengths_of(path):
    obj = load(path)
    if getattr(obj, 'typecode', None) != 'i' or obj.itemsize != 4:
        raise ValueError(f"'{path}' is not an array.array('i').")
    return np.frombuffer(obj, dtype=np.int32)


def ascending(rows):
    return bool(np.all(np.diff(rows) > 0))


def is_within(small, large):
    """Every entry of the ascending `small` is in the ascending `large`."""
    if len(small) == 0:
        return True
    at = np.minimum(np.searchsorted(large, small), len(large) - 1)
    return bool(len(large) and np.array_equal(large[at], small))


def read_table(path, comments=False):
    """The rows of a tab-separated table (lines split at '\\n'; with
    `comments`, lines starting with '#' are skipped)."""
    with open(path, encoding='utf-8', newline='') as fh:
        lines = [line for line in fh.read().split('\n')
                 if line and not (comments and line.startswith('#'))]
    return list(csv.DictReader(lines, delimiter='\t',
                               quoting=csv.QUOTE_NONE))


# ---- the specification, implemented again

def mix64(z):
    z &= MASK64
    z = ((z ^ (z >> 30)) * MIX1) & MASK64
    z = ((z ^ (z >> 27)) * MIX2) & MASK64
    return z ^ (z >> 31)


def cell_keys(ids, seed):
    """The selection key of each cell (a uint64 array of id64): mix64(id64 ^
    mix64(seed_key ^ STREAM_ROW)), seed_key = mix64(mix64(DOMAIN ^ seed)),
    as numpy uint64 array operations (they wrap modulo 2**64)."""
    u = np.uint64
    x = np.asarray(ids, dtype=np.uint64) ^ u(
        mix64(mix64(mix64(DOMAIN ^ seed)) ^ STREAM_ROW))
    x ^= x >> u(30)
    x *= u(MIX1)
    x ^= x >> u(27)
    x *= u(MIX2)
    x ^= x >> u(31)
    return x


def uint64_ids(ids):
    """The id64 array of an npz as uint64 (int64 arrays are viewed)."""
    return ids.view(np.uint64) if ids.dtype == np.int64 else np.asarray(
        ids, dtype=np.uint64)


def section_arrays(labels_dir, section):
    """id64 (uint64) and cluster (int64) of a section's npz."""
    with np.load(os.path.join(labels_dir, 'sections', f'{section}.npz'),
                 allow_pickle=False) as z:
        return uint64_ids(z['id64']), z['cluster'].astype(np.int64)


def smallest_keys(keys, cluster, n):
    """Whether each cell is among the n[c] smallest keys of its cluster c
    (keys are distinct within a section: unique id64, a bijective mix)."""
    order = np.lexsort((keys, cluster))
    sizes = np.bincount(cluster, minlength=len(n))
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    rank = np.empty(len(keys), dtype=np.int64)
    rank[order] = np.arange(len(keys), dtype=np.int64) - starts[
        cluster[order]]
    return rank < np.asarray(n, dtype=np.int64)[cluster]


def close(a, b):
    return abs(float(a) - float(b)) <= MEDIAN_RTOL * max(1.0, abs(float(b)))


def medians_match(info, cluster, qc):
    """Whether the json's section and cluster medians are those of the npz's
    total_counts and n_genes (`qc`)."""
    if set(qc) != {'total_counts', 'n_genes'}:
        return False
    k = len(info['clusters'])
    order = np.argsort(cluster, kind='stable')
    bounds = np.cumsum(np.bincount(cluster, minlength=k))[:-1]
    for key, column in (('median_total_counts', 'total_counts'),
                        ('median_n_genes', 'n_genes')):
        values = qc[column].astype(np.float64)
        if values.shape != cluster.shape or not close(np.median(values),
                                                      info[key]):
            return False
        for c, part in enumerate(np.split(values[order], bounds)):
            if not len(part) or not close(np.median(part),
                                          info['clusters'][c][key]):
                return False
    return True


def id64(text):
    return int.from_bytes(hashlib.blake2b(
        text.encode('utf-8'), digest_size=8, person=PERSON).digest(),
        'little')


def tie_ranks(section, k, seed):
    """Rank of each cluster in the seeded tie order (key, then cluster)."""
    stream = mix64(mix64(mix64(DOMAIN ^ seed)) ^ STREAM_CLUSTER_TIE)
    keys = [mix64(id64(f'{section}|{c}') ^ stream) for c in range(k)]
    ranks = [0] * k
    for r, c in enumerate(sorted(range(k), key=lambda c: (keys[c], c))):
        ranks[c] = r
    return ranks


def tempered_weight(n, alpha):
    """round(N ** alpha x 2**20), half to even, from a 60-digit decimal
    power; at least 1."""
    context = decimal.Context(prec=60, rounding=decimal.ROUND_HALF_EVEN)
    w = context.multiply(context.power(decimal.Decimal(n), alpha),
                         decimal.Decimal(WEIGHT_SCALE))
    return max(1, int(w.to_integral_value(rounding=decimal.ROUND_HALF_EVEN)))


def seats(caps, weights, total, ranks):
    """Webster seat by seat: the next seat to the smallest (2 n + 1) / (2 W),
    ties by rank, among the members below their cap."""
    n = [0] * len(caps)
    heap = [(Fraction(1, 2 * w), r, i)
            for i, (w, r, cap) in enumerate(zip(weights, ranks, caps)) if cap]
    heapq.heapify(heap)
    for _ in range(total):
        if not heap:
            raise ValueError('more seats than the caps hold')
        _, r, i = heapq.heappop(heap)
        n[i] += 1
        if n[i] < caps[i]:
            heapq.heappush(heap, (Fraction(2 * n[i] + 1, 2 * weights[i]), r,
                                  i))
    return n


def allocation(quota, sizes, low, alpha, max_boost, ranks):
    """The cells per cluster of a section: (n, weights, caps (None for
    low-quality clusters), caps dropped, n_F)."""
    total = sum(sizes)
    f = [c for c in range(len(sizes)) if low[c]]
    b = [c for c in range(len(sizes)) if not low[c]]
    n_f_cells = sum(sizes[c] for c in f)
    x = Fraction(quota * n_f_cells, total) + Fraction(1, 2)
    n_f = min(n_f_cells, x.numerator // x.denominator)
    n, weights, caps = [0] * len(sizes), [0] * len(sizes), [None] * len(sizes)
    for c, v in zip(f, seats([sizes[c] for c in f], [sizes[c] for c in f],
                             n_f, [ranks[c] for c in f])):
        n[c], weights[c] = v, sizes[c]
    b_caps = []
    for c in b:
        y = max_boost * quota * sizes[c] / total
        b_caps.append(min(sizes[c], -((-y.numerator) // y.denominator)))
    dropped = sum(b_caps) < quota - n_f
    b_weights = [tempered_weight(sizes[c], alpha) for c in b]
    for i, (c, v) in enumerate(zip(b, seats(
            [sizes[c] for c in b] if dropped else b_caps, b_weights,
            quota - n_f, [ranks[c] for c in b]))):
        n[c], weights[c], caps[c] = v, b_weights[i], b_caps[i]
    return n, weights, caps, dropped, n_f


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tokenizer_folder_path', required=True)
    p.add_argument('--name', required=True,
                   help='Corpus name (its folder name without .dataset).')
    p.add_argument('--splits', nargs='+', default=None,
                   help='Default: every complete cluster-stratified subset.')
    p.add_argument('--labels_folder_path', default=None,
                   help="Default: the labels folder of the subset's record.")
    args = p.parse_args()
    tok, name = args.tokenizer_folder_path, args.name

    def path(tail):
        return os.path.join(tok, name + tail)

    splits = args.splits
    if splits is None:
        head = f'{name}_precomputed_split_'
        splits = []
        for n in sorted(os.listdir(tok)):
            if n.startswith(head) and n.endswith('.pkl.json'):
                try:
                    rec = read_json(os.path.join(tok, n))
                except ValueError:
                    continue
                if isinstance(rec, dict) and rec.get(
                        'format') == RECORD_FORMAT:
                    splits.append(rec.get('split'))
    if not splits:
        print(f'ERROR: no cluster-stratified subset of {name} in {tok}.')
        sys.exit(2)
    print(f'subsets: {splits}', flush=True)

    def check_subset(split):
        record_path = path(f'_precomputed_split_{split}.pkl.json')
        split_path = path(f'_precomputed_split_{split}.pkl')
        if not check(os.path.isfile(record_path) and os.path.isfile(
                split_path), f'{split}: split file and record exist'):
            return
        rec = read_json(record_path)
        sub = load(split_path)
        rows = rows_of(sub)
        check(rec.get('format') == RECORD_FORMAT and rec.get('split') == split
              and rec.get('split_file') == os.path.basename(split_path)
              and rec.get('split_sha256') == sha256(split_path)
              and rec.get('split_size_bytes') == os.path.getsize(split_path)
              and rec.get('n_rows') == len(rows)
              and rec.get('rows_sha256') == hashlib.sha256(
                  rows.astype('<i8').tobytes()).hexdigest(),
              f'{split}: the record names this split file (sha256, size, '
              'rows, rows_sha256)')
        inputs, settings = rec['inputs'], rec['settings']
        parent_name = inputs['parent']['split']
        base_name = inputs['baseline']['split']
        parent_path = path(f'_precomputed_split_{parent_name}.pkl')
        base_path = path(f'_precomputed_split_{base_name}.pkl')
        parent = load(parent_path)
        parent_rows = rows_of(parent)
        base = load(base_path)
        base_rows = rows_of(base)
        check(inputs['parent'].get('sha256') == sha256(parent_path)
              and inputs['parent'].get('n_rows') == len(parent_rows),
              f'{split}: the record names {parent_name} as it is now '
              '(sha256, rows)')
        base_sha256 = sha256(base_path)
        check(inputs['baseline'].get('sha256') == base_sha256
              and inputs['baseline'].get('n_rows') == len(base_rows),
              f'{split}: the record names {base_name} as it is now '
              '(sha256, rows)')
        check(all(sub.get(k) == parent.get(k) for k in SPLIT_KEYS),
              f'{split}: TERRA record (format, n_rows, identity rows and cell '
              f'ids, excluded batch ids) equals that of {parent_name}')
        within = ascending(rows) and is_within(rows, parent_rows)
        base_within = ascending(base_rows) and is_within(base_rows,
                                                         parent_rows)
        check(within and base_within,
              f'{split}: rows strictly ascending, all rows of {parent_name}; '
              f'so are those of {base_name}')
        check(len(rows) == len(base_rows),
              f'{split}: {len(rows):,} rows, as many as {base_name} '
              f'({len(base_rows):,})')
        check(settings.get('allocation_version') == ALLOCATION_VERSION
              and settings.get('key_version') == KEY_VERSION,
              f'{split}: settings of the versions this check implements '
              f'({ALLOCATION_VERSION}, {KEY_VERSION})')

        # ---- the record's output files
        outputs = rec['outputs']
        entries = [outputs['split'], outputs['sections_table'],
                   outputs['clusters_table'], outputs['summary']]
        for e in outputs['lengths'].values():
            entries += [e, {'file': e['record_file'],
                            'sha256': e['record_sha256']}]
        mismatched = [e['file'] for e in entries
                      if not os.path.isfile(os.path.join(tok, e['file']))
                      or sha256(os.path.join(tok, e['file'])) != e['sha256']]
        check(not mismatched, f'{split}: output files have the sha256 of the '
              'record' + (f' (not: {mismatched})' if mismatched else ''))

        # ---- the sections table against the baseline composition table
        sections = read_table(path(f'_clusterstrat_{split}_sections.tsv'))
        names = [r['section'] for r in sections]
        quotas = [int(r['Q']) for r in sections]
        sizes = [int(r['N_parent']) for r in sections]
        composition_path = path(f'_subsample_{base_name}_composition.tsv')
        if not check(os.path.isfile(composition_path),
                     f'{split}: the baseline composition table '
                     f'{os.path.basename(composition_path)} exists'):
            return
        composition = read_table(composition_path, comments=True)
        check([r['section'] for r in composition] == names
              and [int(r['N_parent']) for r in composition] == sizes
              and [int(r['n']) for r in composition] == quotas
              and sum(sizes) == len(parent_rows)
              and sum(quotas) == len(base_rows),
              f'{split}: sections table = the baseline composition table '
              f'({len(names)} sections, N_parent, Q = n)')
        excluded = set(parent.get('excluded_batch_ids') or [])
        check(len(set(names)) == len(names) and not set(names) & excluded,
              f'{split}: sections unique, none an excluded batch id of '
              f'{parent_name}')
        spans = []
        for s, r in enumerate(sections):
            for text in r['row_ranges'].split(';'):
                a, b = (int(x) for x in text.split(':'))
                spans.append((a, b, s))
        spans.sort()
        starts = np.array([a for a, _, _ in spans], dtype=np.int64)
        ends = np.array([b for _, b, _ in spans], dtype=np.int64)
        span_sec = np.array([s for _, _, s in spans], dtype=np.int64)
        held = np.searchsorted(parent_rows, ends) - np.searchsorted(
            parent_rows, starts)
        per_section = np.bincount(span_sec, weights=ends - starts,
                                  minlength=len(names))
        first = {}
        for a, _, s in spans:
            first.setdefault(s, a)
        check(bool(np.all(ends > starts)) and bool(np.all(
            starts[1:] >= ends[:-1])) and bool(np.all(held == ends - starts))
              and int((ends - starts).sum()) == len(parent_rows)
              and per_section.astype(np.int64).tolist() == sizes
              and [first.get(s) for s in range(len(names))] == [
                  int(r['first_row']) for r in composition]
              and [int(r['n_row_ranges']) for r in sections] == [
                  int(r['n_row_ranges']) for r in composition],
              f'{split}: the row ranges of the sections table partition the '
              f'rows of {parent_name} (N_parent; first_row and n_row_ranges '
              'of the baseline composition table)')

        def section_of(r):
            """The section of each of the (parent) rows `r`."""
            at = np.searchsorted(starts, r, side='right') - 1
            if len(r) and (np.any(at < 0) or np.any(r >= ends[np.maximum(
                    at, 0)])):
                raise ValueError('rows outside the row ranges')
            return span_sec[at]

        new_sec = section_of(rows) if within else None
        base_sec = section_of(base_rows) if base_within else None
        both = np.intersect1d(rows, base_rows, assume_unique=True)
        overlap = np.bincount(section_of(both), minlength=len(names)) \
            if within else None
        check(within and base_within
              and np.bincount(new_sec, minlength=len(names)).tolist()
              == quotas
              and np.bincount(base_sec, minlength=len(names)).tolist()
              == quotas,
              f'{split}: rows per section, recounted from the row ranges, = '
              f'Q = the baseline composition table\'s n, for {split} and '
              f'{base_name}')
        check(overlap is not None and overlap.tolist() == [
            int(r['n_overlap']) for r in sections],
            f'{split}: overlap with {base_name} per section (recounted) = '
            'the sections table')

        # ---- the label files
        labels_dir = args.labels_folder_path or inputs['labels']['path']
        manifest_path = os.path.join(labels_dir, 'manifest.json')
        check(os.path.isfile(manifest_path) and sha256(manifest_path)
              == inputs['labels'].get('manifest_sha256'),
              f'{split}: the record names the labels manifest as it is now '
              '(sha256)')
        manifest = read_json(manifest_path)
        problems, infos, lines, unusable = [], {}, [], set()
        for s, n_s in zip(names, sizes):
            entry = (manifest.get('sections') or {}).get(s)
            if entry is None:
                problems.append(f'{s}: not in the manifest')
                continue
            json_path = os.path.join(labels_dir, 'sections', f'{s}.json')
            npz_path = os.path.join(labels_dir, 'sections', f'{s}.npz')
            info = read_json(json_path)
            digest = sha256(npz_path)
            lines.append(f'{s}\t{digest}\t{sha256(json_path)}\n')
            with np.load(npz_path, allow_pickle=False) as z:
                cluster, ids = z['cluster'], uint64_ids(z['id64'])
                qc = {c: z[c] for c in ('total_counts', 'n_genes')
                      if c in z.files}
            k = len(info['clusters'])
            found = len(problems)
            if not info.get('npz_sha256') == digest == entry.get(
                    'npz_sha256'):
                problems.append(f'{s}: npz sha256')
            elif (np.bincount(cluster, minlength=k).tolist()
                  != [c['size'] for c in info['clusters']]
                  or [c['cluster'] for c in info['clusters']]
                  != list(range(k)) or len(ids) != n_s
                  or info.get('n_cells') != n_s):
                problems.append(f'{s}: cluster sizes or cells')
            elif len(ids) > 1 and not bool(np.all(ids[1:] > ids[:-1])):
                problems.append(f'{s}: id64 not strictly ascending')
            if len(problems) > found:   # (no cells recomputed from them)
                unusable.add(s)
            elif len(qc) < 2:
                problems.append(f'{s}: no total_counts or n_genes in the npz '
                                '(the json medians cannot be recomputed)')
            elif not medians_match(info, cluster, qc):
                problems.append(f'{s}: the json medians are not those of '
                                'the npz')
            infos[s] = info
        check(not problems and hashlib.sha256(''.join(lines).encode())
              .hexdigest() == inputs['labels'].get('sections_sha256'),
              f'{split}: label files: every section in the manifest, npz '
              'sha256 = json = manifest, npz cluster sizes = json, cells = '
              'N_parent, id64 ascending, json medians = npz, sections_sha256 '
              'of the record' + (f' (not: {problems[:5]})' if problems else ''))
        # the baseline's keys: those of its record (subsample_train_split.py)
        base_record_path = base_path + '.json'
        base_rec = (read_json(base_record_path)
                    if os.path.isfile(base_record_path) else None)
        sampling = (base_rec or {}).get('sampling') or {}
        base_seed = sampling.get('seed') if (
            sampling.get('key_version') == KEY_VERSION
            and isinstance(sampling.get('seed'), int)) else None
        if base_seed is None:
            print(f'INFO {split}: {base_name} has no record of '
                  f'{KEY_VERSION} keys: its cells and the clusters table\'s '
                  'n_baseline and n_overlap are not recomputed', flush=True)

        # ---- the allocation, recomputed
        alpha = decimal.Decimal(settings['alpha'])
        max_boost = Fraction(decimal.Decimal(settings['max_boost']))
        ratio = Fraction(decimal.Decimal(settings['low_quality_ratio']))
        seed = int(settings['seed'])
        clusters_table = read_table(
            path(f'_clusterstrat_{split}_clusters.tsv'))
        by_section = {}
        for r in clusters_table:
            by_section.setdefault(r['section'], []).append(r)
        mismatches, base_mismatches, not_recomputed = [], [], []
        new_ids, base_ids = [], []
        low_n = rare_n = 0
        for r in sections:
            s, q, n_s = r['section'], int(r['Q']), int(r['N_parent'])
            info = infos.get(s)
            table = by_section.get(s, [])
            if info is None:
                mismatches.append(f'{s}: no labels')
                not_recomputed.append(s)
                continue
            clusters = info['clusters']
            k = len(clusters)
            c_sizes = [c['size'] for c in clusters]
            genes = ratio * Fraction(info['median_n_genes'])
            counts = ratio * Fraction(info['median_total_counts'])
            low = [Fraction(c['median_n_genes']) < genes
                   or Fraction(c['median_total_counts']) < counts
                   for c in clusters]
            n, weights, caps, dropped, n_f = allocation(
                q, c_sizes, low, alpha, max_boost, tie_ranks(s, k, seed))
            expected = [(c, c_sizes[c], 'true' if low[c] else 'false',
                         weights[c], '' if caps[c] is None else str(caps[c]),
                         n[c]) for c in range(k)]
            found = [(int(t['cluster']), int(t['size']), t['low_quality'],
                      int(t['weight']), t['cap'], int(t['n']))
                     for t in table]
            if (found != expected
                    or r['caps_dropped'] != ('true' if dropped else 'false')
                    or int(r['n_F']) != n_f
                    or int(r['n_low_quality']) != sum(low)
                    or int(r['n_clusters']) != k):
                bad = [e[0] for e, f in zip(expected, found) if e != f]
                mismatches.append(f'{s} (clusters {bad[:5]})' if bad
                                  else s)
            low_n += sum(v for v, f in zip(n, low) if f)
            rare_n += sum(v for v, size in zip(n, c_sizes)
                          if size * RARE.denominator < n_s * RARE.numerator)
            # the cells: the n smallest keys of every cluster; the baseline's,
            # the Q smallest keys of the section
            if s in unusable:
                not_recomputed.append(s)
                continue
            ids, cluster = section_arrays(labels_dir, s)
            keys = cell_keys(ids, seed)
            new = smallest_keys(keys, cluster, n)
            new_ids.append(ids[new])
            if base_seed is not None:
                base_keys = keys if base_seed == seed else cell_keys(
                    ids, base_seed)
                in_base = np.zeros(len(ids), dtype=bool)
                in_base[np.argsort(base_keys, kind='stable')[:q]] = True
                base_ids.append(ids[in_base])
                n_base = np.bincount(cluster[in_base], minlength=k)
                n_both = np.bincount(cluster[in_base & new], minlength=k)
                if {int(t['cluster']): (int(t['n_baseline']),
                                        int(t['n_overlap'])) for t in table} \
                        != {c: (int(n_base[c]), int(n_both[c]))
                            for c in range(k)}:
                    base_mismatches.append(s)
        check(not mismatches, f'{split}: allocation recomputed from the '
              'labels and the settings (exact, seat by seat) = the clusters '
              'table' + (f': {mismatches[:5]}' if mismatches else ''))
        cell_set = np.sort(np.concatenate(new_ids)) if new_ids else \
            np.zeros(0, dtype=np.uint64)
        skipped = (f' (not recomputed for {not_recomputed[:5]})'
                   if not_recomputed else '')
        check(not not_recomputed and hashlib.sha256(cell_set.astype(
            '<u8').tobytes()).hexdigest() == rec.get('cell_set_sha256'),
              f'{split}: the cells of every cluster, recomputed from the '
              f'label files (its n smallest keys of seed {seed}), are the '
              "subset's (cell_set_sha256 of the record)" + skipped)
        if base_seed is not None:
            base_set = np.sort(np.concatenate(base_ids)) if base_ids else \
                np.zeros(0, dtype=np.uint64)
            check(not not_recomputed
                  and (inputs['baseline'].get('record') or {}).get(
                      'sha256') == sha256(base_record_path)
                  and base_rec.get('split_sha256') == base_sha256
                  and hashlib.sha256(base_set.astype('<u8').tobytes())
                  .hexdigest() == base_rec.get('cell_set_sha256'),
                  f"{split}: {base_name}'s cells, recomputed from the label "
                  f'files (the Q smallest keys of each section, seed '
                  f'{base_seed}), are those of its record (cell_set_sha256; '
                  "the record the subset's record names, of the split file "
                  'as it is now)' + skipped)
            check(not not_recomputed and not base_mismatches,
                  f"{split}: the clusters table's n_baseline and n_overlap = "
                  f'those recounted per cluster from these cells'
                  + (f' (not: {base_mismatches[:5]})' if base_mismatches
                     else '') + skipped)
        coupled = bool(rec['results']['overlap'].get('coupled'))
        consistent = all(
            sum(int(t['n_baseline']) for t in by_section.get(r['section'],
                                                             [])) == int(r['Q'])
            and sum(int(t['n_overlap']) for t in by_section.get(
                r['section'], [])) == int(r['n_overlap'])
            for r in sections) and (not coupled or all(
                int(t['n_overlap']) == min(int(t['n']), int(t['n_baseline']))
                for t in clusters_table))
        check(consistent, f'{split}: clusters table: baseline cells per '
              'section = Q, overlaps per section = the sections table'
              + (', min(n, n_baseline) per cluster (coupled)' if coupled
                 else ''))

        # ---- the lengths lists
        positions = np.searchsorted(parent_rows, rows) if within else None
        base_positions = (np.searchsorted(parent_rows, base_rows)
                          if base_within else None)
        names_lengths = sorted(outputs['lengths'])
        print(f'INFO {split}: lengths lists {names_lengths or "none"}',
              flush=True)
        for layout in names_lengths:
            entry = outputs['lengths'][layout]
            list_path = os.path.join(tok, entry['file'])
            parent_list = path(f'_n_nonzero_tokens_{parent_name}_{layout}.pkl')
            full = lengths_of(parent_list)
            full_sha = sha256(parent_list)
            full_rec = read_json(parent_list + '.json')
            values = lengths_of(list_path)
            check(within and len(full) == len(parent_rows)
                  and np.array_equal(values, full[positions]),
                  f'{split} {layout}: the list is the parent list at the '
                  'subset rows')
            lrec = read_json(list_path + '.json')
            named = str(lrec.get('precomputed_split'))
            check(lrec.get('format') == LIST_FORMAT
                  and (os.path.realpath(named) == os.path.realpath(split_path)
                       or os.path.basename(named) == os.path.basename(
                           split_path))
                  and lrec.get('split_sha256') == rec.get('split_sha256')
                  and lrec.get('split_size_bytes') == os.path.getsize(
                      split_path)
                  and lrec.get('n_cells') == len(rows)
                  and lrec.get('sum') == int(values.sum(dtype=np.int64))
                  and lrec.get('layout') == full_rec.get('layout')
                  and (lrec.get('derived_from') or {}).get('sha256')
                  == full_sha == (inputs.get('parent_lists') or {}).get(
                      layout, {}).get('sha256'),
                  f'{split} {layout}: list record names the subset split '
                  '(path, size, sha256), the cells, the sum, the layout and '
                  'the parent list (sha256)')
            ok = within and base_within and len(values) == len(rows)
            if ok:
                new_tokens = np.bincount(new_sec, weights=values.astype(
                    np.float64), minlength=len(names)).astype(np.int64)
                base_tokens = np.bincount(base_sec, weights=full[
                    base_positions].astype(np.float64),
                    minlength=len(names)).astype(np.int64)
                ok = (new_tokens.tolist() == [
                    int(r[f'tokens_{layout}']) for r in sections]
                      and base_tokens.tolist() == [
                    int(r[f'tokens_{layout}_baseline']) for r in sections])
            check(ok, f'{split} {layout}: tokens per section (recounted) = '
                  'the sections table (new and baseline)')

        # ---- the summary
        summary = read_json(path(f'_clusterstrat_{split}_summary.json'))
        check(summary.get('split') == split
              and summary.get('n_rows') == len(rows)
              and summary.get('n_parent_rows') == len(parent_rows)
              and (summary.get('overlap') or {}).get('rows') == len(both)
              and (summary.get('low_quality') or {}).get('new_share')
              == round(low_n / len(rows), 6)
              and (summary.get('rare_clusters') or {}).get('new_share')
              == round(rare_n / len(rows), 6),
              f'{split}: summary (split, rows, parent rows, overlap, new '
              'shares of low-quality and rare clusters)')

    for split in splits:
        try:
            check_subset(split)
        except Exception as e:   # unreadable or malformed files
            check(False, f'{split}: its files cannot be checked '
                  f'({type(e).__name__}: {e})')
    print('RESULT: ' + ('PASS' if not FAILED else
                        f'FAIL ({len(FAILED)}): ' + '; '.join(FAILED)),
          flush=True)
    sys.exit(1 if FAILED else 0)


if __name__ == '__main__':
    main()
