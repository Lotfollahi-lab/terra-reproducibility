#!/usr/bin/env python
"""
Independent check of the subsets that subsample_train_split.py wrote next to
their parent split (default: train) in a tokenizer folder. It reads only the
split pickles, the lengths lists, their .json records and the tables: no
corpus pass, no TERRA, and no code shared with the job.

Per subset (--splits, default: every <name>_precomputed_split_<parent>_sub*
with a subset record, i.e. every complete subset in the folder):
- the subset record has the job's format and names the split file (sha256,
  size, rows, rows_sha256) and the parent split file as it is now (sha256);
- the rows: exactly T = floor(f N + 1/2) (f from the record, exact), strictly
  ascending and all rows of the parent split;
- the split's TERRA record (format, n_rows, identity rows and cell ids,
  excluded batch ids) equals the parent's, and the parent excludes exactly
  the held-out batch ids of heldout_batch_ids.py (VAL + TEST; with
  --no_heldout_file, the held-out ids are the parent's excluded ids);
- each lengths list the record names: the parent's list (one entry per parent
  row) at the subset's rows; its record names the subset split (path, size,
  sha256), the number of cells, the sum, the layout of the parent's list and
  the parent list (sha256);
- the composition table: unique sections, none held out, N_parent summing to
  N and n to T, min(m, N_parent) <= n <= N_parent (m = the minimum per
  section), and the record's quotas_sha256 recomputed from it; the summary's
  split, T and N;
- nesting: subsets with the same parent, seed, allocation and minimum hold
  each other's rows and quotas in the order of their fractions.

The lists are compared with the parent's lists, which the job also sliced:
an error already in a parent list is found only by recounting a list from
the corpus (save_layout_n_nonzero_tokens.py --split <subset>).

Prints one PASS or FAIL line per check (a subset whose files cannot be read
gets a FAIL line, and the other subsets are still checked), then RESULT: PASS
or RESULT: FAIL; exits 1 on any FAIL (2 on bad arguments).

usage:
  python analysis/data_preparation/checks/check_subsample_split.py \\
      --tokenizer_folder_path <folder> --name <corpus name> \\
      [--splits train_sub1pct train_sub10pct] [--parent train]
"""
import argparse
import csv
import hashlib
import json
import os
import pickle
import sys
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RECORD_FORMAT = 'terra_subsample_split_v1'
LIST_FORMAT = 'terra_layout_n_nonzero_tokens_v1'
SPLIT_KEYS = ('format', 'n_rows', 'identity_positions', 'identity_cell_ids',
              'excluded_batch_ids')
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


def rows_of(split):
    """The rows of a split dict, removed from it (a 96M-row list of Python
    ints takes about 3.5 GB)."""
    return np.asarray(split.pop('indices'), dtype=np.int64)


def lengths_of(path):
    obj = load(path)
    if getattr(obj, 'typecode', None) != 'i' or obj.itemsize != 4:
        raise ValueError(f"'{path}' is not an array.array('i').")
    return np.frombuffer(obj, dtype=np.int32)


def is_within(small, large):
    """Every entry of the ascending `small` is in the ascending `large`."""
    if len(small) == 0:
        return True
    at = np.minimum(np.searchsorted(large, small), len(large) - 1)
    return bool(len(large) and np.array_equal(large[at], small))


def read_composition(path):
    """The rows of a composition table (its first line is a comment)."""
    with open(path, encoding='utf-8', newline='') as fh:
        lines = [line for line in fh.read().split('\n')
                 if line and not line.startswith('#')]
    reader = csv.DictReader(lines, delimiter='\t', quoting=csv.QUOTE_NONE)
    return list(reader)


def heldout_ids():
    sys.path.insert(0, os.path.dirname(HERE))
    from heldout_batch_ids import TEST_BATCH_IDS, VAL_BATCH_IDS
    return set(VAL_BATCH_IDS) | set(TEST_BATCH_IDS)


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tokenizer_folder_path', required=True)
    p.add_argument('--name', required=True,
                   help='Corpus name (its folder name without .dataset).')
    p.add_argument('--parent', default='train')
    p.add_argument('--splits', nargs='+', default=None,
                   help='Default: every complete subset of the parent.')
    p.add_argument('--no_heldout_file', action='store_true',
                   help='Take the held-out ids from the parent split, not '
                        'from heldout_batch_ids.py (e.g. a test corpus).')
    args = p.parse_args()
    tok, name = args.tokenizer_folder_path, args.name

    def path(tail):
        return os.path.join(tok, name + tail)

    parent_path = path(f'_precomputed_split_{args.parent}.pkl')
    if not os.path.isfile(parent_path):
        print(f"ERROR: no parent split '{parent_path}'.")
        sys.exit(2)
    splits = args.splits
    if splits is None:
        head = f'{name}_precomputed_split_{args.parent}_sub'
        splits = []
        for n in sorted(os.listdir(tok)):
            if n.startswith(head) and n.endswith('.pkl.json'):
                with open(os.path.join(tok, n)) as fh:
                    rec = json.load(fh)
                if (rec.get('parent') or {}).get('split') == args.parent:
                    splits.append(rec.get('split'))
    if not splits:
        print(f"ERROR: no subset of '{parent_path}' in {tok}.")
        sys.exit(2)
    print(f'subsets: {splits}', flush=True)

    # ---- the parent split
    parent = load(parent_path)
    parent_rows = rows_of(parent)
    n_par = len(parent_rows)
    parent_sha = sha256(parent_path)
    check(bool(np.all(np.diff(parent_rows) > 0)),
          f'{args.parent}: {n_par:,} rows, strictly ascending')
    excluded = set(parent.get('excluded_batch_ids') or [])
    if args.no_heldout_file:
        heldout = excluded
        check(bool(heldout), f'{args.parent}: records {len(heldout)} '
              'excluded batch ids (held out)')
    else:
        heldout = heldout_ids()
        check(excluded == heldout, f'{args.parent}: excludes exactly the '
              f'{len(heldout)} held-out batch ids of heldout_batch_ids.py')

    parent_lists = {}
    groups = {}
    def check_subset(split):
        """The checks of one subset; its rows and quotas join their
        group for the nesting checks."""
        record_path = path(f'_precomputed_split_{split}.pkl.json')
        split_path = path(f'_precomputed_split_{split}.pkl')
        if not check(os.path.isfile(record_path) and os.path.isfile(
                split_path), f'{split}: split file and subset record exist'):
            return
        with open(record_path) as fh:
            rec = json.load(fh)
        sampling = rec.get('sampling') or {}
        allocation = sampling.get('allocation') or {}
        sub = load(split_path)
        rows = rows_of(sub)
        fraction = Fraction(sampling.get('fraction_exact', '0'))
        total = int((fraction * n_par + Fraction(1, 2)) // 1)
        check(rec.get('format') == RECORD_FORMAT
              and rec.get('split') == split
              and rec.get('split_file') == os.path.basename(split_path)
              and rec.get('split_sha256') == sha256(split_path)
              and rec.get('split_size_bytes') == os.path.getsize(split_path)
              and rec.get('n_rows') == len(rows),
              f'{split}: the subset record names this split file (sha256, '
              'size, rows)')
        check((rec.get('parent') or {}).get('sha256') == parent_sha
              and (rec.get('parent') or {}).get('n_rows') == n_par,
              f'{split}: the subset record names the parent split as it is '
              'now (sha256, rows)')
        check(len(rows) == total == sampling.get('T'),
              f'{split}: {len(rows):,} rows = floor(f N + 1/2), f = '
              f'{fraction}, N = {n_par:,}')
        within = is_within(rows, parent_rows)
        check(bool(np.all(np.diff(rows) > 0)) and within,
              f'{split}: rows strictly ascending, all rows of {args.parent}')
        check(rec.get('rows_sha256') == hashlib.sha256(
            rows.astype('<i8').tobytes()).hexdigest(),
            f'{split}: rows_sha256 of the record')
        check(all(sub.get(k) == parent.get(k) for k in SPLIT_KEYS),
              f'{split}: TERRA record (format, n_rows, identity rows and cell '
              f'ids, excluded batch ids) equals that of {args.parent}')

        # ---- the lengths lists (positions only of rows within the parent)
        positions = np.searchsorted(parent_rows, rows) if within else None
        lengths = (rec.get('results') or {}).get('lengths') or {}
        names = sorted(lengths) or 'none (a subset made with --no_lengths)'
        print(f'INFO {split}: lengths lists {names}', flush=True)
        for layout, base in sorted(lengths.items()):
            list_path = os.path.join(tok, base)
            parent_list = path(f'_n_nonzero_tokens_{args.parent}_{layout}.pkl')
            if layout not in parent_lists:
                full = lengths_of(parent_list)
                check(len(full) == n_par, f'{args.parent} {layout}: parent '
                      f'list, one entry per row ({len(full):,})')
                with open(parent_list + '.json') as fh:
                    parent_lists[layout] = (full, sha256(parent_list),
                                            json.load(fh))
            full, full_sha, full_rec = parent_lists[layout]
            values = lengths_of(list_path)
            check(within and len(full) == n_par
                  and np.array_equal(values, full[positions]),
                  f'{split} {layout}: the list is the parent list at the '
                  'subset rows')
            with open(list_path + '.json') as fh:
                lrec = json.load(fh)
            named = str(lrec.get('precomputed_split'))
            check(lrec.get('format') == LIST_FORMAT
                  # the folder may have been copied: the name and the sha256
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
                  == full_sha,
                  f'{split} {layout}: list record names the subset split '
                  '(path, size, sha256), the cells, the sum, the layout and '
                  'the parent list (sha256)')

        # ---- the tables
        composition = path(f'_subsample_{split}_composition.tsv')
        summary_path = path(f'_subsample_{split}_summary.json')
        table = read_composition(composition)
        sections = [r['section'] for r in table]
        sizes = [int(r['N_parent']) for r in table]
        quotas = [int(r['n']) for r in table]
        m = int(allocation.get('min_per_section', 1))
        check(len(set(sections)) == len(sections)
              and not set(sections) & heldout
              and sum(sizes) == n_par and sum(quotas) == len(rows)
              and all(min(m, n) <= q <= n for n, q in zip(sizes, quotas)),
              f'{split}: composition table, {len(sections)} sections, none '
              'held out; N_parent sums to N, n to T, min(m, N) <= n <= N')
        quota_text = ''.join(f'{s}\t{n}\t{q}\n'
                             for s, n, q in zip(sections, sizes, quotas))
        check(hashlib.sha256(quota_text.encode()).hexdigest()
              == sampling.get('quotas_sha256'),
              f'{split}: quotas_sha256 of the record, recomputed from the '
              'table')
        with open(summary_path) as fh:
            summary = json.load(fh)
        check(summary.get('split') == split and summary.get('T') == len(rows)
              and summary.get('N') == n_par,
              f'{split}: summary (split, T, N)')
        key = (args.parent, sampling.get('seed'), allocation.get('method'),
               allocation.get('alpha'), m, sampling.get('key_version'),
               allocation.get('version'))
        groups.setdefault(key, []).append(
            (fraction, split, rows, dict(zip(sections, quotas))))

    for split in splits:
        try:
            check_subset(split)
        except Exception as e:   # unreadable or malformed files
            check(False, f'{split}: its files cannot be checked '
                  f'({type(e).__name__}: {e})')

    # ---- nesting, per seed, allocation and minimum
    for members in groups.values():
        members.sort(key=lambda g: g[0])
        for (_, a, rows_a, q_a), (_, b, rows_b, q_b) in zip(members,
                                                            members[1:]):
            check(is_within(rows_a, rows_b)
                  and set(q_a) == set(q_b)
                  and all(q_a[s] <= q_b[s] for s in q_a),
                  f'{a} is nested in {b} (rows and quotas)')
    print('RESULT: ' + ('PASS' if not FAILED else
                        f'FAIL ({len(FAILED)}): ' + '; '.join(FAILED)),
          flush=True)
    sys.exit(1 if FAILED else 0)


if __name__ == '__main__':
    main()
