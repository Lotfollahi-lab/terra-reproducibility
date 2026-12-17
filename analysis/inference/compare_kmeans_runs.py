#!/usr/bin/env python
"""
Compare the k-means scores of a run's evaluated checkpoints with two
evaluations of the released TERRA-96M (01112025_081731_614, ep2).

It reads the files test_model_checkpoint.py writes with --clustering kmeans
(repro 323a52cc and later). For each dataset it uses only the embedding the
dataset is scored on: cell for xhk1007 and xhb1002, neighbourhood for the
others.

  <folder>/<epoch>_<dataset>_<emb>_emb_kmeans.json     k-means record: cluster_key, k, n_cells
  <folder>/<epoch>_<dataset>_<cluster_key>_metrics.csv  NMI and ARI
  <folder>/<epoch>_<dataset>_test_set.json             the evaluated cells (cell_ids_sha256),
                                                        corpus and training genes

It prints, in this order:
  - warnings for scores that are not like-for-like with B;
  - an NMI table and an ARI table;
  - the cells and k behind each score.

The tables have these columns:
  - the references A and B;
  - every evaluated checkpoint of the run (or the --epochs given);
  - the last checkpoint with results minus B, and minus A.
Each table ends with a mean row.

A  hst_corpus_110m/01112025_081731_614_rescore: the released checkpoint on
   the 2025 corpus, the inputs it was trained on. Its model and its corpus
   both differ from a new run's.
B  hst_corpus_110m/01112025_081731_614_rescore_newtok: the same checkpoint
   on the tie-break corpus, with the evaluation inputs that runs on the new
   corpus are scored on, and with all genes. It is the like-for-like
   reference.

How to read the output:
  - A run checkpoint is checked against B's score of the same dataset. It
    gets a WARNING line, and a ' <-' after the dataset's cells / k, if any of
    these differ: k, the number of cells, the evaluated cells
    (cell_ids_sha256), the training genes given to the model (an evaluation
    with TRAINING_GENES=auto restricts the inputs to the run's
    training_genes.json; B used all genes) or the corpus. A check whose
    information is missing on either side is skipped. When B has no score
    for a dataset, the run checkpoints are compared with each other.
  - The mean row averages only the datasets that have a value in every
    column with results. When that is fewer than all six, the row is
    labelled 'mean*' and a footnote lists the datasets.
  - Compare k-means scores only with k-means scores, never with the
    paper's Leiden scores.

Evaluations that do not use the run's default training genes get a suffix
on the dataset name (_allgenes, _traingenes<sha8>). Show those with
--run_suffix; the script names any it finds.

The script only reads files and needs nothing outside the standard library.
On the farm (any node):
  cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && git cat-file -e <commit>^{commit} && git show <commit>:analysis/inference/compare_kmeans_runs.py | /nfs/team361/sb75/.venvs/terra/bin/python -I - --run <run id>
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys

# test_model_checkpoint.py's datasets and the embedding each is scored on
# (as in kmeans_row_order.py's CLUSTERED)
DATASETS = (
    ('xhs49-1b_1p', 'neighborhood'),
    ('xhs1000-39b_1p', 'neighborhood'),
    ('xhk1007-41b_1p', 'cell'),
    ('xhb1002-75b_3p', 'cell'),
    ('chl59-8b_1p', 'neighborhood'),
    ('chr78-11b_1p', 'neighborhood'),
)
EMBEDDING = dict(DATASETS)
METRICS = ('NMI', 'ARI')
DEFAULT_ARTIFACTS = '/nfs/team361/sb75/terra-reproducibility/artifacts'
REFERENCE_RUN = '01112025_081731_614'
REFERENCE_COHORT = 'hst_corpus_110m'
HEADER_KEYS = ('precomputed_split', 'epochs', 'warmup', 'batch_size', 'lr', 'ema')
# The suffix test_model_checkpoint.py adds to the dataset name of an
# evaluation without the run's default training genes
# (eval_utils.training_genes_suffix)
SUFFIX = r'_allgenes|_traingenes[0-9a-f]{8}'
RESULT_FILE = re.compile(
    r'^ep(?P<epoch>[0-9]+(?:_[0-9]+)?)_(?P<dataset>'
    + '|'.join(re.escape(d) for d, _ in DATASETS)
    + r')(?P<suffix>' + SUFFIX + r')?_(?P<emb>cell|neighborhood)_emb_kmeans'
    r'(?:\.json|_k[0-9]+_metrics\.csv)$')


def short(dataset: str) -> str:
    return dataset.split('-')[0]


def epoch_tag(epoch: str) -> str:
    """'49', 'ep49' -> '49'; mid-epoch tags such as '0_3' stay as they are."""
    epoch = str(epoch).strip()
    tag = epoch[2:] if epoch.startswith('ep') else epoch
    if not re.fullmatch(r'[0-9]+(?:_[0-9]+)?', tag):
        raise ValueError(f'epoch {epoch!r}: expected a checkpoint epoch '
                         'such as 49, ep49 or 0_3')
    return tag


def output_suffix(suffix: str) -> str:
    """'' (default names), 'allgenes' or '_allgenes', 'traingenes<sha8>'."""
    suffix = (suffix or '').strip()
    if not suffix:
        return ''
    suffix = suffix if suffix.startswith('_') else '_' + suffix
    if not re.fullmatch(SUFFIX, suffix):
        raise ValueError(f'suffix {suffix!r}: expected _allgenes or '
                         '_traingenes<first 8 hex digits of the list sha256>')
    return suffix


def epoch_order(tag: str) -> tuple:
    """Checkpoint order: ep0_1 < ep0_3 < ep0 < ep1_1 < ep1 < ... < ep10."""
    main, _, sub = tag.partition('_')
    return (int(main), int(sub) if sub else float('inf'))


def read_json(path: str) -> dict:
    """A JSON object, or {} for a missing or unreadable file."""
    if not os.path.isfile(path):
        return {}
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def read_metrics(path: str) -> dict:
    """NMI / ARI of a metrics file; values that are empty, not numbers or NaN
    count as missing."""
    if not path or not os.path.isfile(path):
        return {}
    scores = {}
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            if row.get('metric') not in METRICS:
                continue
            try:
                value = float(row.get('value'))
            except (TypeError, ValueError):
                continue
            if value == value:   # not NaN
                scores[row['metric']] = value
    return scores


def test_set_facts(record: dict) -> dict:
    """
    From an <epoch>_<dataset>_test_set.json: the evaluated cells
    (cell_ids_sha256), the corpus folder's name and the training genes the
    model was given ('all genes' for a record without them, as
    eval_utils.earlier_restrictions reads it). {} without a record.
    """
    if not record:
        return {}
    genes = record.get('training_genes') or {}
    corpus = record.get('tokenized_data_folder_path')
    return {
        'cells_sha': record.get('cell_ids_sha256'),
        'corpus': os.path.basename(os.path.normpath(corpus)) if corpus else None,
        'genes': (f"training-gene list {str(genes.get('list_sha256', ''))[:8]}"
                  if genes.get('applied') else 'all genes'),
    }


def read_score(folder: str, epoch: str, dataset: str, suffix: str = '') -> dict:
    """
    NMI / ARI of `dataset` (output names <dataset><suffix>) at checkpoint
    `epoch` in `folder`, with the k and number of cells of its k-means record
    and the facts of its test-set record: {} when there is neither a k-means
    record nor a metrics file. Without a record (the evaluation writes one
    before the metrics), the one metrics file of the dataset's embedding is
    read and its k is taken from the file name; the number of cells is then
    unknown (None).
    """
    name = dataset + suffix
    stem = f'{folder}/ep{epoch}_{name}_{EMBEDDING[dataset]}_emb_kmeans'
    record = read_json(stem + '.json')
    if record.get('cluster_key'):
        metrics_path = f'{folder}/ep{epoch}_{name}_{record["cluster_key"]}_metrics.csv'
    else:
        found = [p for p in glob.glob(glob.escape(stem) + '_k*_metrics.csv')
                 if re.search(r'_k[0-9]+_metrics\.csv$', p)]
        metrics_path = found[0] if len(found) == 1 else ''
    score = read_metrics(metrics_path)
    if not score and not record:
        return {}
    k = record.get('k')
    if k is None and metrics_path:
        k = int(re.search(r'_k([0-9]+)_metrics\.csv$', metrics_path).group(1))
    score.update(k=k, n=record.get('n_cells'))
    score.update(test_set_facts(read_json(f'{folder}/ep{epoch}_{name}_test_set.json')))
    return score


def evaluated_epochs(folder: str) -> dict:
    """
    {suffix: checkpoints} of the k-means results of the scored embeddings
    in `folder`, per output-name suffix ('' = default names).
    """
    found = {}
    if not os.path.isdir(folder):
        return found
    for name in os.listdir(folder):
        m = RESULT_FILE.match(name)
        if m and m.group('emb') == EMBEDDING[m.group('dataset')]:
            found.setdefault(m.group('suffix') or '', set()).add(m.group('epoch'))
    return {s: sorted(tags, key=epoch_order) for s, tags in found.items()}


def find_run(run: str, artifacts: str) -> str:
    """A run folder given as a path, or by id as <artifacts>/<cohort>/<id> or
    <artifacts>/<cohort>/<sub>/<id>."""
    name = run.rstrip(os.sep) or run
    if os.sep in name or name.startswith('.'):
        if os.path.isdir(name):
            return os.path.abspath(name)
        raise SystemExit(f'error: no run folder {run}')
    found = sorted(p for p in glob.glob(f'{glob.escape(artifacts)}/*/{glob.escape(name)}')
                   + glob.glob(f'{glob.escape(artifacts)}/*/*/{glob.escape(name)}')
                   if os.path.isdir(p))
    if len(found) != 1:
        raise SystemExit(f'error: need exactly one run folder {artifacts}/<cohort>/{name} '
                         f'(or <cohort>/<sub>/{name}), found {len(found)}'
                         + ''.join(f'\n  {p}' for p in found))
    return os.path.abspath(found[0])


def params_values(path: str) -> dict:
    """
    The first value of each of HEADER_KEYS in a params.yaml, read as text
    (no YAML library): scalars without comments or quotes, block lists
    ('- x' lines) as [x, y]. '?' for a missing key or file.
    """
    values = {k: '?' for k in HEADER_KEYS}
    if not os.path.isfile(path):
        return values
    with open(path) as f:
        lines = f.read().splitlines()
    for key in HEADER_KEYS:
        for i, line in enumerate(lines):
            text = line.strip()
            if not text.startswith(key + ':'):
                continue
            value = text.split(':', 1)[1]
            value = re.sub(r'\s+#.*$', '', value).strip().strip('\'"')
            if not value:
                items = []
                for item in lines[i + 1:]:
                    item = item.strip()
                    if not item.startswith('- '):
                        break
                    items.append(re.sub(r'\s+#.*$', '', item[2:]).strip().strip('\'"'))
                value = '[' + ', '.join(items) + ']'
            if key == 'precomputed_split':
                value = os.path.basename(value)
            values[key] = value
            break
    return values


def fmt(x) -> str:
    return '-' if x is None else f'{x:.4f}'


def fmt_diff(x, y) -> str:
    return '-' if x is None or y is None else f'{x - y:+.4f}'


def fmt_count(x) -> str:
    if x is None:
        return '?'
    return f'{x:,}' if isinstance(x, int) else str(x)


def scored(s: dict) -> bool:
    """A score with NMI or ARI (not only a k-means record)."""
    return any(m in s for m in METRICS)


def differences(s: dict, ref: dict) -> list:
    """
    How the score `s` was computed differently from `ref`: k, the number of
    cells, the evaluated cells, the training genes and the corpus. Facts
    missing on either side are not compared.
    """
    out = []
    if s.get('k') != ref.get('k'):
        out.append(f"k {fmt_count(s.get('k'))} vs {fmt_count(ref.get('k'))}")
    if None not in (s.get('n'), ref.get('n')) and s.get('n') != ref.get('n'):
        out.append(f"{fmt_count(s['n'])} vs {fmt_count(ref['n'])} cells")
    for key, label in (('cells_sha', 'other cells (cell_ids_sha256)'),
                       ('genes', None), ('corpus', None)):
        a, b = s.get(key), ref.get(key)
        if None in (a, b) or a == b:
            continue
        out.append(label or f'{key}: {a} vs {b}')
    return out


def like_for_like(scores: dict, run_names: list) -> dict:
    """
    Per dataset: ({run checkpoint: differences}, compared with B). The run
    checkpoints are compared with B's score or, without one, with the first
    run checkpoint that has a score.
    """
    flags = {}
    for d, _ in DATASETS:
        runs = [c for c in run_names if scored(scores[c][d])]
        if scored(scores['B'][d]):
            ref, others, vs_b = scores['B'][d], runs, True
        elif runs:
            ref, others, vs_b = scores[runs[0]][d], runs[1:], False
        else:
            flags[d] = ({}, False)
            continue
        found = {c: differences(scores[c][d], ref) for c in others}
        flags[d] = ({c: r for c, r in found.items() if r}, vs_b)
    return flags


def report(run_folder: str, a: str, b: str, epochs=None, reference_epoch='2',
           artifacts=DEFAULT_ARTIFACTS, suffix='', out=None) -> None:
    out = out or sys.stdout

    def say(*parts):
        print(*parts, file=out)

    reference_epoch = epoch_tag(reference_epoch)
    suffix = output_suffix(suffix)
    run_folder = os.path.abspath(run_folder)
    run_id = os.path.basename(run_folder)
    rel = os.path.relpath(os.path.dirname(run_folder), os.path.abspath(artifacts))
    cohort = '' if rel.startswith('..') else f' (cohort {rel})'
    p = params_values(os.path.join(run_folder, 'params.yaml'))
    say(f'run {run_id}{cohort}: ' + ', '.join(f'{k} {p[k]}' for k in HEADER_KEYS))
    if suffix:
        say(f'run columns: the outputs named <dataset>{suffix}')
    say(f'A = {os.path.basename(os.path.normpath(a))}: released TERRA-96M '
        f'ep{reference_epoch} on the 2025 corpus (model and corpus differ from the run)')
    say(f'B = {os.path.basename(os.path.normpath(b))}: the same checkpoint on the '
        'corpus and evaluation inputs the run is scored on, all genes (like-for-like)')
    for name, folder in (('A', a), ('B', b)):
        if not os.path.isdir(folder):
            say(f'missing folder {name}: {folder}')

    available = evaluated_epochs(run_folder)
    tags = sorted({epoch_tag(e) for e in epochs}, key=epoch_order) if epochs \
        else available.get(suffix, [])
    columns = [('A', a, reference_epoch, ''), ('B', b, reference_epoch, '')] \
        + [(f'ep{t}', run_folder, t, suffix) for t in tags]
    scores = {c: {d: read_score(f, e, d, s) for d, _ in DATASETS} for c, f, e, s in columns}
    names = [c for c, _, _, _ in columns]
    run_names = names[2:]

    def has(c, m=None):
        return any((m in scores[c][d]) if m else scored(scores[c][d]) for d, _ in DATASETS)

    for name, folder in (('A', a), ('B', b)):
        if os.path.isdir(folder) and not has(name):
            say(f'no k-means results in {name} for ep{reference_epoch}')
    others = {s: t for s, t in available.items() if s != suffix}
    last = next((c for c in reversed(run_names) if has(c)), None)
    if last is None:
        which = (f' for {" ".join(run_names)}' if run_names
                 else ' under these output names' if others else ' yet')
        say(f'no k-means results of {run_id}{which}')
    for s, t in others.items():
        listed = ' '.join('ep' + x for x in t)
        if s:
            say(f'note: the run also has k-means results named <dataset>{s} for {listed}: '
                f'show them with --run_suffix {s}')
        else:
            say(f'note: the run also has k-means results with the default names for '
                f'{listed}: show them without --run_suffix')
    if (os.path.isfile(os.path.join(run_folder, 'training_genes.json'))
            and not any(scores[c][d].get('genes') for c in run_names for d, _ in DATASETS
                        if scored(scores[c][d]))):
        say('note: the run folder has a training_genes.json, but no test-set record says '
            'which genes its evaluations used (B used all genes)')
    refs = [r for r in ('B', 'A') if last and has(r)]

    # before the tables: scores that are not like-for-like with B
    flags = like_for_like(scores, run_names)
    vs_b, vs_runs = {}, {}
    for d, (found, against_b) in flags.items():
        for c, reasons in found.items():
            for r in reasons:
                group = (vs_b if against_b else vs_runs).setdefault(r, ([], []))
                if short(d) not in group[0]:
                    group[0].append(short(d))
                if c not in group[1]:
                    group[1].append(c)
    for r, (ds, cs) in vs_b.items():
        say(f'WARNING: not like-for-like with B: {r}, for {" ".join(ds)} in {" ".join(cs)}')
    if vs_b:
        say('WARNING: those scores, their -B deltas and the means that include them are '
            'not like-for-like (cells / k at the end)')
    for r, (ds, cs) in vs_runs.items():
        say(f'WARNING: no B score, and the run checkpoints differ from the first one: '
            f'{r}, for {" ".join(ds)} in {" ".join(cs)}')

    for m in METRICS:
        with_results = [c for c in names if has(c, m)]
        shared = [d for d, _ in DATASETS if all(m in scores[c][d] for c in with_results)]

        def mean(c):
            if not shared or not all(m in scores[c][d] for d in shared):
                return None
            return sum(scores[c][d][m] for d in shared) / len(shared)

        say('')
        say(f'{m} (k-means, k = labels present; cell embedding for xhk1007 and '
            'xhb1002, neighborhood for the others)')
        say(f'{"dataset":<9}' + ''.join(f'{c:>9}' for c in names)
            + ''.join(f'{last + "-" + r:>10}' for r in refs))
        for d, _ in DATASETS:
            say(f'{short(d):<9}' + ''.join(f'{fmt(scores[c][d].get(m)):>9}' for c in names)
                + ''.join(f'{fmt_diff(scores[last][d].get(m), scores[r][d].get(m)):>10}'
                          for r in refs))
        label = 'mean' if len(shared) == len(DATASETS) else 'mean*'
        say(f'{label:<9}' + ''.join(f'{fmt(mean(c)):>9}' for c in names)
            + ''.join(f'{fmt_diff(mean(last), mean(r)):>10}' for r in refs))
        if len(shared) < len(DATASETS):
            say('* mean over ' + (' '.join(short(d) for d in shared) or 'no dataset')
                + ' (the datasets with a value in every column that has results)')

    say('')
    say('cells / k (' + ' | '.join(names) + '); <- = a run checkpoint not like-for-like '
        'with B (without a B score: with the first run checkpoint), see the warnings')
    for d, _ in DATASETS:
        found, against_b = flags[d]
        flag = ' <-' if found else ''
        if not against_b and any(scored(scores[c][d]) for c in run_names):
            flag += ' (no B score)'
        cells = ' | '.join(fmt_count(scores[c][d].get('n')) if scored(scores[c][d]) else '-'
                           for c in names)
        ks = ' | '.join(fmt_count(scores[c][d].get('k')) if scored(scores[c][d]) else '-'
                        for c in names)
        say(f'{short(d):<9} cells {cells} / k {ks}{flag}')


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', required=True,
                        help='Run id (folder name in <artifacts>/<cohort>/ or '
                             '<artifacts>/<cohort>/<sub>/) or a path to a run folder.')
    parser.add_argument('--epochs', nargs='*', default=None,
                        help='Checkpoints to show (49 59 69, ep49 or 0_3; default: '
                             'every checkpoint with k-means results).')
    parser.add_argument('--run_suffix', default='',
                        help='Read the run outputs named <dataset><suffix>: _allgenes '
                             '(evaluated with all genes although the run has a '
                             'training-gene list) or _traingenes<sha8> (default: the '
                             'default names).')
    parser.add_argument('--artifacts', default=DEFAULT_ARTIFACTS,
                        help=f'Artifacts folder (default {DEFAULT_ARTIFACTS}).')
    parser.add_argument('--a', default=None,
                        help=f'Reference A (default <artifacts>/{REFERENCE_COHORT}/'
                             f'{REFERENCE_RUN}_rescore).')
    parser.add_argument('--b', default=None,
                        help=f'Reference B (default <artifacts>/{REFERENCE_COHORT}/'
                             f'{REFERENCE_RUN}_rescore_newtok).')
    parser.add_argument('--reference_epoch', default='2',
                        help='Checkpoint epoch of A and B (default 2).')
    args = parser.parse_args(argv)
    try:
        # '49 59 69' or '49,59' given as one argument count as several
        epochs = [epoch_tag(t) for e in (args.epochs or []) for t in re.split(r'[\s,]+', e) if t]
        epochs = epochs or None
        epoch_tag(args.reference_epoch)
        suffix = output_suffix(args.run_suffix)
    except ValueError as e:
        parser.error(str(e))
    artifacts = os.path.normpath(args.artifacts)
    a = args.a or f'{artifacts}/{REFERENCE_COHORT}/{REFERENCE_RUN}_rescore'
    b = args.b or f'{artifacts}/{REFERENCE_COHORT}/{REFERENCE_RUN}_rescore_newtok'
    run_folder = find_run(args.run, artifacts)
    report(run_folder, a, b, epochs=epochs, reference_epoch=args.reference_epoch,
           artifacts=artifacts, suffix=suffix)


if __name__ == '__main__':
    main()
