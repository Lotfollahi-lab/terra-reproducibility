#!/usr/bin/env python
"""
Independent check of the subsets that subsample_train_split.py wrote next to
their parent split (default: train) in a tokenizer folder. It reads only the
split pickles, the lengths lists, their .json records and the tables: no
corpus pass, no TERRA, and no code shared with the job.

Per subset (--splits, default: every <name>_precomputed_split_<parent>_sub*
with a subset record whose parent is <parent>, and every other
<name>_precomputed_split_<parent>_* record of the job's format whose parent is
<parent> (the screened and totals subsets below), i.e. every complete subset
of the parent in the folder; a subset of another subset, whose record names
that split as its parent, is not checked against <parent>):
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

Subsets of a screened population (subsample_train_split.py
--exclude_sections: the record holds a screen block) and subsets of a given
size (--totals / --match_records: sampling.total_source) are checked the same
way, with these differences:
- the rows: a fraction subset of a screened population has exactly
  T = floor(f N + 1/2) rows with N = the screened population (the N_parent of
  the composition's keep rows); a totals subset has exactly the requested
  total (sampling.total = T);
- the composition table holds every parent section with its decision (keep
  or exclude): N_parent sums to the parent's N; a screened-out section has
  n = 0 and the rule excluded, a kept one min(m, N) <= n <= N;
- the summary: N is the screened population, N_parent the parent's;
- the decisions file (--decisions, default: the recorded path, else
  <folder>/<its name>) has the recorded sha256; the screened-out sections are
  the exclude rows of the decisions file, those of the composition and those
  of the record (and its excluded_sections_sha256, recomputed); the
  population N is the sum of the kept sections' N_parent, the summary's N and
  the record's sampling.N;
- the cells of every keep and exclude row of the decisions file (the
  screen's own count of the section) equal the section's N_parent in the
  composition (the job's count of its parent rows), so that N does not rest
  on the job's tables alone; exempt are the mismatches that the record lists
  (screen.cell_count_mismatches, written with --allow_cell_count_mismatch),
  each of which must name both counts, and an INFO line lists them;
- the matched subset record of --match_records (its recorded path, else
  <folder>/<its name>) still holds T rows and its recorded sha256 (INFO if it
  is not found; INFO if it was made with another TERRA commit);
- nesting: subsets of one screened population (one excluded_sections_sha256)
  form their own group, ordered by T (a fraction before a total of the same
  size), so that fraction and totals subsets of one call are nested in the
  order of their sizes.

--corpus_path <corpus .dataset folder> adds an independent recount, one line
per subset (old ones included): one pass over the corpus's arrow files (in
the order of its state.json, with pyarrow only), taking the cell ids at every
subset's rows; the batch id of a cell id is its first two '_' fields. The
rows per section must be the composition's n, and no row may belong to a
held-out or a screened-out section. It reads the cell-id column of the whole
corpus: run it as a farm job for a large corpus.

The lists are compared with the parent's lists, which the job also sliced:
an error already in a parent list is found only by recounting a list from
the corpus (save_layout_n_nonzero_tokens.py --split <subset>).

Prints one PASS or FAIL line per check (a subset whose files cannot be read
gets a FAIL line, and the other subsets are still checked; so does a subset
record that cannot be read while the subsets are found, even if it is the
only one), then RESULT: PASS or RESULT: FAIL; exits 1 on any FAIL (2 on bad
arguments).

usage:
  python analysis/data_preparation/checks/check_subsample_split.py \\
      --tokenizer_folder_path <folder> --name <corpus name> \\
      [--splits train_sub1pct train_sub10pct] [--parent train] \\
      [--decisions <decisions.tsv>] [--corpus_path <corpus .dataset>]
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import pickle
import re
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


def read_decision_rows(path, column='decision'):
    """section -> the value in `column` (default: decision) of a decisions
    TSV (header with the columns section and `column`; tab-separated; one
    trailing '\\r' per line removed; empty lines skipped)."""
    with open(path, encoding='utf-8', newline='') as fh:
        lines = [line[:-1] if line.endswith('\r') else line
                 for line in fh.read().split('\n')]
    lines = [line for line in lines if line]
    header = lines[0].split('\t')
    i, j = header.index('section'), header.index(column)
    rows = {}
    for line in lines[1:]:
        fields = line.split('\t')
        if fields[i] in rows:
            raise ValueError(f"'{path}': section {fields[i]} has two rows.")
        rows[fields[i]] = fields[j]
    return rows


def batch_id(cell_id):
    """The batch id of a cell id: its first two '_' fields."""
    return '_'.join(str(cell_id).split('_')[:2])


def corpus_batch_counts(corpus_path, subsets):
    """
    One pass over the arrow files of a datasets folder, in the order of its
    state.json (_data_files), each file opened once (memory-mapped IPC
    stream): per subset (split -> ascending rows), the number of its rows per
    batch id and the number of its rows found; and the corpus's rows.
    """
    import pyarrow as pa
    with open(os.path.join(corpus_path, 'state.json')) as fh:
        state = json.load(fh)
    files = [os.path.join(corpus_path, f['filename'])
             for f in state['_data_files']]
    counts = {split: collections.Counter() for split in subsets}
    found = dict.fromkeys(subsets, 0)
    offset = 0
    for file_path in files:
        with pa.memory_map(file_path) as source:
            for batch in pa.ipc.open_stream(source):
                n = batch.num_rows
                column = batch.schema.get_field_index('cell_id')
                if column < 0:
                    raise ValueError(f"'{file_path}' has no cell_id column.")
                ids = batch.column(column)
                for split, rows in subsets.items():
                    a, b = np.searchsorted(rows, [offset, offset + n])
                    if b > a:
                        local = pa.array(rows[a:b] - offset, type=pa.int64())
                        counts[split].update(
                            batch_id(c) for c in ids.take(local).to_pylist())
                        found[split] += int(b - a)
                offset += n
    return counts, found, offset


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
    p.add_argument('--decisions', default=None,
                   help='The decisions TSV of screened subsets (default: '
                        'the path their record names, else the file of '
                        'that name in --tokenizer_folder_path).')
    p.add_argument('--corpus_path', default=None,
                   help='The corpus (.dataset folder): recount every '
                        "subset's rows per section from its cell ids, in "
                        'one pass over its arrow files (a farm job for a '
                        'large corpus).')
    args = p.parse_args()
    tok, name = args.tokenizer_folder_path, args.name
    if args.corpus_path and not os.path.isfile(
            os.path.join(args.corpus_path, 'state.json')):
        print(f"ERROR: --corpus_path '{args.corpus_path}' has no state.json "
              '(give the .dataset folder of the corpus).')
        sys.exit(2)

    def path(tail):
        return os.path.join(tok, name + tail)

    parent_path = path(f'_precomputed_split_{args.parent}.pkl')
    if not os.path.isfile(parent_path):
        print(f"ERROR: no parent split '{parent_path}'.")
        sys.exit(2)
    splits = args.splits
    unreadable = []
    if splits is None:
        head = f'{name}_precomputed_split_{args.parent}_sub'
        # screened and totals subsets (train_qc_sub1pct, train_n5000000,
        # ...): any name after the parent, a record of the job's format
        other_head = f'{name}_precomputed_split_{args.parent}_'
        splits = []
        for n in sorted(os.listdir(tok)):
            if not (n.startswith(other_head) and n.endswith('.pkl.json')):
                continue
            # both rules read the record in one try: a record that cannot
            # be read is a FAIL line (below), and the others are checked
            try:
                with open(os.path.join(tok, n)) as fh:
                    rec = json.load(fh)
            except (OSError, ValueError) as e:
                unreadable.append(f'{n}: a record that cannot be read '
                                  f'({type(e).__name__}: {e})')
                continue
            # the old rule: the name (a subset of the parent by name); the
            # new rule: a record of the job's format
            old_rule = n.startswith(head)
            ours = old_rule or (isinstance(rec, dict)
                                and rec.get('format') == RECORD_FORMAT)
            if not isinstance(rec, dict):
                problem = f'not a JSON object but a {type(rec).__name__}'
            elif not isinstance(rec.get('parent') or {}, dict):
                problem = 'its parent is not a JSON object'
            else:
                problem = None
            if problem:
                if ours:
                    unreadable.append(f'{n}: a record that cannot be read '
                                      f'({problem})')
                continue
            if ours and (rec.get('parent') or {}).get('split') == args.parent:
                splits.append(rec.get('split'))
    if not splits and not unreadable:
        print(f"ERROR: no subset of '{parent_path}' in {tok}.")
        sys.exit(2)
    print(f'subsets: {splits}', flush=True)
    for what in unreadable:
        check(False, what)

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
    recount = {}   # split -> (ascending rows, n per section, screened out)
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
        # a subset of a screened population (a screen block) or of a given
        # size (sampling.total_source); other records: the original checks
        screen = rec.get('screen')
        screened = screen is not None
        is_total = 'total_source' in sampling
        sub = load(split_path)
        rows = rows_of(sub)
        composition = path(f'_subsample_{split}_composition.tsv')
        summary_path = path(f'_subsample_{split}_summary.json')
        table = read_composition(composition) if screened else None
        # (a totals subset has no fraction: its fraction_exact is None)
        fraction = (None if is_total
                    else Fraction(sampling.get('fraction_exact', '0')))
        if screened:
            # the screened population: the kept sections' parent rows
            n_pop = sum(int(r['N_parent']) for r in table
                        if r.get('decision') == 'keep')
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
        if is_total:
            check(len(rows) == sampling.get('total') == sampling.get('T'),
                  f'{split}: {len(rows):,} rows = the requested total '
                  f"({sampling.get('total_source')})")
        elif screened:
            total = int((fraction * n_pop + Fraction(1, 2)) // 1)
            check(len(rows) == total == sampling.get('T'),
                  f'{split}: {len(rows):,} rows = floor(f N + 1/2), f = '
                  f'{fraction}, N = {n_pop:,} (screened population)')
        else:
            total = int((fraction * n_par + Fraction(1, 2)) // 1)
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
        if table is None:
            table = read_composition(composition)
        sections = [r['section'] for r in table]
        sizes = [int(r['N_parent']) for r in table]
        quotas = [int(r['n']) for r in table]
        m = int(allocation.get('min_per_section', 1))
        if screened:
            decided = [r.get('decision') for r in table]
            out = [d == 'exclude' for d in decided]
            check(len(set(sections)) == len(sections)
                  and not set(sections) & heldout
                  and all(d in ('keep', 'exclude') for d in decided)
                  and sum(sizes) == n_par and sum(quotas) == len(rows)
                  and all((q == 0 and r.get('rule') == 'excluded') if o
                          else min(m, n) <= q <= n
                          for r, n, q, o in zip(table, sizes, quotas, out)),
                  f'{split}: composition table, {len(sections)} sections '
                  f'({sum(out)} screened out), none held out; N_parent sums '
                  f'to {args.parent} N, n to T; screened out: n = 0, rule '
                  'excluded; kept: min(m, N) <= n <= N')
        else:
            check(len(set(sections)) == len(sections)
                  and not set(sections) & heldout
                  and sum(sizes) == n_par and sum(quotas) == len(rows)
                  and all(min(m, n) <= q <= n for n, q in zip(sizes,
                                                              quotas)),
                  f'{split}: composition table, {len(sections)} sections, '
                  'none held out; N_parent sums to N, n to T, min(m, N) <= '
                  'n <= N')
        quota_text = ''.join(f'{s}\t{n}\t{q}\n'
                             for s, n, q in zip(sections, sizes, quotas))
        check(hashlib.sha256(quota_text.encode()).hexdigest()
              == sampling.get('quotas_sha256'),
              f'{split}: quotas_sha256 of the record, recomputed from the '
              'table')
        with open(summary_path) as fh:
            summary = json.load(fh)
        if screened:
            check(summary.get('split') == split
                  and summary.get('T') == len(rows)
                  and summary.get('N') == n_pop
                  and summary.get('N_parent') == n_par,
                  f'{split}: summary (split, T, N = screened population, '
                  'N_parent)')
            check_screen(split, screen, sampling, summary, table, n_pop)
        else:
            check(summary.get('split') == split
                  and summary.get('T') == len(rows)
                  and summary.get('N') == n_par,
                  f'{split}: summary (split, T, N)')
        matched = sampling.get('matched_record') if is_total else None
        if isinstance(matched, dict):
            check_matched(split, rec, matched, len(rows))
        key = (args.parent, sampling.get('seed'), allocation.get('method'),
               allocation.get('alpha'), m, sampling.get('key_version'),
               allocation.get('version'),
               # one group per screened population
               (screen or {}).get('excluded_sections_sha256'))
        recorded_total = sampling.get('T')
        groups.setdefault(key, []).append(
            ((recorded_total if isinstance(recorded_total, int)
              else len(rows)), fraction, split, rows,
             dict(zip(sections, quotas))))
        screened_out = {r['section'] for r in table
                        if r.get('decision') == 'exclude'}
        screened_out |= {str(e.get('section')) for e in
                         (screen or {}).get('excluded_sections') or []
                         if isinstance(e, dict)}
        recount[split] = (np.sort(rows), dict(zip(sections, quotas)),
                          screened_out)

    def decisions_path(screen):
        """--decisions, else the recorded decisions file, else the file of
        its name in the tokenizer folder."""
        if args.decisions:
            return args.decisions
        recorded = str(screen.get('decisions_file') or '')
        if recorded and os.path.isfile(recorded):
            return recorded
        return os.path.join(tok, os.path.basename(recorded))

    def check_screen(split, screen, sampling, summary, table, n_pop):
        """The decisions file, the screened-out sections and the population
        of a screened subset."""
        dec_path = decisions_path(screen)
        dec_sha = sha256(dec_path) if os.path.isfile(dec_path) else None
        check(dec_sha is not None
              and dec_sha == screen.get('decisions_sha256')
              == (summary.get('screen') or {}).get('decisions_sha256'),
              f'{split}: decisions file {os.path.basename(dec_path)} has the '
              'recorded sha256')
        decisions = read_decision_rows(dec_path) if dec_sha else None
        excluded = [r['section'] for r in table
                    if r.get('decision') == 'exclude']
        rows_excluded = sum(int(r['N_parent']) for r in table
                            if r.get('decision') == 'exclude')
        listed = [e for e in screen.get('excluded_sections') or []
                  if isinstance(e, dict)]
        cells = {r['section']: int(r['N_parent']) for r in table}
        check(decisions is not None
              and set(excluded) == set(
                  s for s, d in decisions.items() if d == 'exclude')
              == set(e.get('section') for e in listed)
              and [e.get('section') for e in listed] == excluded
              and all(e.get('cells') == cells[e['section']] for e in listed)
              and all(decisions.get(r['section']) == r.get('decision')
                      for r in table)
              and hashlib.sha256(''.join(s + '\n' for s in excluded)
                                 .encode()).hexdigest()
              == screen.get('excluded_sections_sha256')
              and screen.get('n_sections_excluded') == len(excluded)
              and screen.get('n_rows_excluded') == rows_excluded,
              f'{split}: screened-out sections = the exclude rows of the '
              f'decisions ({len(excluded)} sections, {rows_excluded:,} parent '
              'rows)')
        check(n_pop == summary.get('N') == sampling.get('N')
              == screen.get('n_rows_kept')
              and n_pop + rows_excluded == n_par == screen.get('n_rows_parent'),
              f'{split}: population N = {n_pop:,} = sum of N_parent of kept '
              'sections = summary N = record sampling.N')
        check_cells(split, screen, dec_path, dec_sha, decisions, cells)

    def check_cells(split, screen, dec_path, dec_sha, decisions, cells):
        """N_parent of every keep and exclude row (cells: section ->
        N_parent of the composition) = the cells of the decisions file, the
        screen's own count, so that the population N does not rest on the
        job's tables alone; a mismatch that the record lists (the job's
        --allow_cell_count_mismatch) is exempt if it names both counts, and
        an INFO line lists it."""
        try:
            dec_cells = (read_decision_rows(dec_path, 'cells')
                         if dec_sha else None)
        except (ValueError, IndexError):   # no cells column, a short row
            dec_cells = None

        def counted(s):
            text = (dec_cells or {}).get(s)
            return (int(text) if text is not None
                    and re.fullmatch('[0-9]+', text) else None)
        # the table's sections, then keep / exclude rows of the decisions
        # for sections that the table does not hold
        rows = list(cells) + [s for s, d in (decisions or {}).items()
                              if d in ('keep', 'exclude') and s not in cells]
        differ = [s for s in rows if dec_cells is not None
                  and (counted(s) is None or counted(s) != cells.get(s))]
        listed = screen.get('cell_count_mismatches') or []
        if not isinstance(listed, list):
            listed = [listed]
        recorded, wrong = {}, []
        for m in listed:
            s = m.get('section') if isinstance(m, dict) else None
            if (s in differ and s in cells and s not in recorded
                    and counted(s) is not None
                    and m.get('cells') == counted(s)
                    and m.get('parent_rows') == cells[s]):
                recorded[s] = m
            else:
                wrong.append(str(s))
        unexplained = [s for s in differ if s not in recorded]
        # the job records mismatches only with --allow_cell_count_mismatch
        allowed = not listed or screen.get('allow_cell_count_mismatch') is True

        def listing(names, text, limit=5):
            return ', '.join(text(s) for s in names[:limit]) + (
                f', +{len(names) - limit} more' if len(names) > limit else '')
        detail = ''
        if not dec_sha:
            detail += '; no decisions file'
        elif dec_cells is None:
            detail += ('; the decisions file has no cells column, or a row '
                       'without a cells field')
        if unexplained:
            detail += '; differ: ' + listing(unexplained, lambda s: (
                f"{s} (cells {(dec_cells or {}).get(s, 'none')}, N_parent "
                f"{cells.get(s, 'none')})"))
        if wrong:
            detail += ('; recorded mismatches that do not name the cells '
                       'and N_parent of a differing section: '
                       + listing(wrong, str))
        if not allowed:
            detail += ('; mismatches recorded without '
                       'allow_cell_count_mismatch')
        check(dec_cells is not None and not unexplained and not wrong
              and allowed,
              f'{split}: N_parent of every keep and exclude row = its cells '
              f'in the decisions (recorded mismatches: {len(recorded)})'
              + detail)
        if recorded:
            print(f'INFO {split}: cell count mismatches recorded by the job '
                  '(--allow_cell_count_mismatch; the cells of the decisions '
                  'against N_parent): ' + listing(
                      list(recorded), lambda s: (
                          f"{s} (cells {recorded[s]['cells']}, N_parent "
                          f"{recorded[s]['parent_rows']})"), limit=10),
                  flush=True)

    def check_matched(split, rec, matched, n_rows):
        """The subset record whose size a totals subset matched."""
        recorded = str(matched.get('path') or '')
        candidate = (recorded if recorded and os.path.isfile(recorded)
                     else os.path.join(tok, os.path.basename(recorded)))
        if os.path.isfile(candidate):
            with open(candidate) as fh:
                other = json.load(fh)
            check(sha256(candidate) == matched.get('sha256')
                  and other.get('n_rows') == matched.get('n_rows') == n_rows,
                  f'{split}: matched record {os.path.basename(candidate)} '
                  f'holds {n_rows:,} rows (sha256)')
        else:
            print(f'INFO {split}: matched record not found, not checked',
                  flush=True)
        if matched.get('terra_commit') != rec.get('terra_commit'):
            print(f"INFO {split}: TERRA commit {rec.get('terra_commit')} "
                  "differs from the matched record's "
                  f"{matched.get('terra_commit')}", flush=True)

    for split in splits:
        try:
            check_subset(split)
        except Exception as e:   # unreadable or malformed files
            check(False, f'{split}: its files cannot be checked '
                  f'({type(e).__name__}: {e})')

    # ---- nesting, per seed, allocation, minimum and screened population;
    # in the order of T (a fraction before a total of the same size), which
    # for fraction subsets alone is the order of their fractions
    for members in groups.values():
        members.sort(key=lambda g: (g[0], 0 if g[1] is not None else 1,
                                    g[1] if g[1] is not None else 0, g[2]))
        for (_, _, a, rows_a, q_a), (_, _, b, rows_b, q_b) in zip(
                members, members[1:]):
            check(is_within(rows_a, rows_b)
                  and set(q_a) == set(q_b)
                  and all(q_a[s] <= q_b[s] for s in q_a),
                  f'{a} is nested in {b} (rows and quotas)')

    # ---- an independent recount from the corpus's cell ids (one pass)
    if args.corpus_path:
        try:
            counts, found, n_corpus = corpus_batch_counts(
                args.corpus_path, {s: v[0] for s, v in recount.items()})
            print(f'INFO corpus {args.corpus_path}: {n_corpus:,} rows read '
                  'once', flush=True)
        except Exception as e:   # unreadable arrow files, no cell ids
            check(False, f'corpus recount from {args.corpus_path} '
                  f'({type(e).__name__}: {e})')
            counts = None
        for split in (splits if counts is not None else []):
            if split not in recount:
                continue   # its files could not be checked (a FAIL above)
            rows, table_n, screened_out = recount[split]
            counted = counts[split]
            check(found[split] == len(rows)
                  and set(counted) <= set(table_n)
                  and all(counted.get(s, 0) == n for s, n in table_n.items())
                  and not set(counted) & (screened_out | heldout),
                  f'{split}: rows recounted from the corpus cell ids: n per '
                  'section = the table, no row of a screened-out or held-out '
                  'section')
    print('RESULT: ' + ('PASS' if not FAILED else
                        f'FAIL ({len(FAILED)}): ' + '; '.join(FAILED)),
          flush=True)
    sys.exit(1 if FAILED else 0)


if __name__ == '__main__':
    main()
