"""
Gene panel registry of a corpus (TERRA format terra_gene_panel_registry_v1).

TERRA's tokenizer keys the gene_panel metatoken by the number of var rows of a
file (round-4 A-1): panels of equal size share a value, and sizes missing from
the token dictionary become 0 (padding). With a gene panel registry, every
panel of the corpus gets a value of its own. A panel is the set of a batch's
genes that the tokenizer can tokenize (the var['ensembl_id'] values that are
vocabulary genes of the token dictionary). Equal sets are one panel, and sets
whose Jaccard index reaches --jaccard_threshold are merged (complete linkage:
every pair of sets in a panel reaches it). Panel values follow the spv_ block
of the token dictionary, so they never collide with the species, tissue,
assay, batch and size-keyed gene panel values the corpus stores. TERRA's cell
datasets give the rows of an existing corpus their panel value through the
row's batch value (data.gene_panel_registry_path); new data are matched to the
registry when they are tokenized.

The script reads var['ensembl_id'] and uns (dataset_id, batch, assay, tissue,
species) of every silver file of the cohort with h5py, never X; the gene sets,
panels, values, the registry itself and what the report lists about them come
from TERRA's terra.tokenizers.gene_panels, the code that reads the registry.
It writes, next to the token dictionary unless --output_file_path is given:

    gene_panel_registry_<cohort>.json         the registry
    gene_panel_registry_<cohort>_report.md    panels, merges, pairs that were
                                              not merged, what the size rule
                                              gave each batch, checks
    gene_panel_registry_<cohort>_batches.tsv  one row per silver file
    gene_panel_registry_<cohort>_pairs.tsv    gene set pairs with a Jaccard
                                              index of at least the threshold
                                              minus 0.05

With --tokenized_data_folder_path it also checks the tokenized corpus: every
batch value of the corpus needs a registry panel (training refuses rows
without one), and the stored gene_panel values should be the size-rule values
of the silver files (a difference means the silver files changed after
tokenization).

Existing outputs are never replaced without --overwrite; this is checked before
any input is read. --dry_run computes everything, prints the whole report and
writes nothing. Error-level findings (missing folders, folders without files,
unreadable files, batches without vocabulary genes, a batch key with two gene
sets, corpus batches without a panel) are listed, nothing is written and the
exit code is 1; apart from missing or empty folders, the whole report of the
other files is printed too.

Needs TERRA with terra.tokenizers.gene_panels: TERRA's
feat/compact-tokenized-data once the gene panel registry is merged into it,
before that origin/review/gene-panel-training-genes (build_gene_panel_registry.lsf
exports a TERRA commit with TERRA_REF or TERRA_SRC, so that the shared TERRA
checkout is not switched).

The registry's provenance records the commits of this script and of TERRA:
of their git checkouts, or, for `git archive` exports (no .git), the commit
in REPRO_COMMIT at the top of the terra-reproducibility export and in
TERRA_COMMIT at the top of the TERRA export (next to its src folder), written
when the export is made: `git rev-parse <ref> > <export>/REPRO_COMMIT`
(build_gene_panel_registry.lsf writes TERRA_COMMIT for TERRA_REF).
"""

import argparse
import datetime
import os
import pickle
import re
import shlex
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
try:
    from anndata.io import read_elem
except ImportError:  # anndata < 0.11
    from anndata.experimental import read_elem

from heldout_batch_ids import TEST_BATCH_IDS, VAL_BATCH_IDS

SCRIPT_PATH = 'analysis/data_preparation/build_gene_panel_registry.py'
DEFAULT_DATA_DIRECTORY_PATH = '/lustre/scratch126/cellgen/lotfollahi/DATASETS/'
DEFAULT_COHORT_DATASET_NAMES_FILE_PATH = (
    '/nfs/team361/sb75/terra-reproducibility/analysis/data_preparation/'
    'hst_corpus_110m/hst_corpus_110m_dataset_names.txt')
TERRA_HINT = (
    "needs TERRA with terra.tokenizers.gene_panels: origin/review/"
    "gene-panel-training-genes, or feat/compact-tokenized-data once merged. "
    "Put an export of it first on PYTHONPATH (build_gene_panel_registry.lsf: "
    "TERRA_REF=origin/review/gene-panel-training-genes, or TERRA_SRC) rather "
    "than switching the shared TERRA checkout")
PROGRESS_EVERY = 100
# Rows of the tokenized corpus read at once by the corpus check
CORPUS_BLOCK_ROWS = 1 << 24
# Items shown in one cell of a report table
SHOW = 5


# ---------------------------------------------------------------------------
# Inputs and outputs
# ---------------------------------------------------------------------------

def import_terra():
    """
    TERRA's gene panel helpers and token dictionary layout; exits with a hint
    when the environment's TERRA predates them.
    """
    try:
        from terra.datasets.special_values import spv_layout
        from terra.tokenizers import gene_panels
    except ImportError as error:
        sys.exit(f'build_gene_panel_registry.py {TERRA_HINT}: {error}')
    return gene_panels, spv_layout


def output_paths(args) -> dict:
    """The registry and the three files written next to it."""
    registry = Path(args.output_file_path) if args.output_file_path else (
        Path(args.token_dictionary_file_path).parent
        / f'gene_panel_registry_{args.cohort_name}.json')
    if registry.suffix != '.json':
        sys.exit(f'--output_file_path must end in .json: {registry}')
    stem = str(registry.with_suffix(''))
    return {'registry': registry,
            'report': Path(f'{stem}_report.md'),
            'batches': Path(f'{stem}_batches.tsv'),
            'pairs': Path(f'{stem}_pairs.tsv')}


def check_outputs(paths: dict, overwrite: bool):
    """
    Refuse existing outputs without --overwrite and an output folder that
    cannot be written, before any input is read.
    """
    existing = [str(p) for p in paths.values() if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f'{", ".join(existing)} exist(s). Pass --overwrite to replace '
            'them, or another --output_file_path.')
    folder = paths['registry'].parent.absolute()
    while not folder.exists():
        folder = folder.parent
    if not folder.is_dir() or not os.access(folder, os.W_OK | os.X_OK):
        raise PermissionError(
            f'Cannot write into {folder}. Pass an --output_file_path in a '
            'writable folder (e.g. under terra-reproducibility/artifacts/'
            'data/<cohort>/) and point data.gene_panel_registry_path there.')


def write_atomic(path: Path, write):
    """Write through `write(tmp_path)` and rename, so no partial file stays."""
    tmp = path.with_name(path.name + '.tmp')
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def read_folder_names(path) -> tuple[list[str], list[str]]:
    """
    Silver folders of the cohort, read as compute_cohort_norm_factors.py reads
    them; repeated names are kept once and returned separately.
    """
    names = [str(name) for name in pd.read_csv(
        path, index_col=0, header=None).index]
    repeated = sorted(n for n, c in Counter(names).items() if c > 1)
    return list(dict.fromkeys(names)), repeated


def discover_files(silver_path: Path, folder_names) -> tuple[dict, list, list]:
    """
    Files of each folder in the tokenizer's order (sorted '**/*.h5ad', TERRA
    CellBaseTokenizer._iter_file_dicts), and the folders that are missing or
    hold no file.
    """
    files, missing, empty = {}, [], []
    for name in folder_names:
        folder = silver_path / name
        if not folder.is_dir():
            missing.append(name)
            continue
        found = sorted(folder.glob('**/*.h5ad'))
        if not found:
            empty.append(name)
            continue
        files[name] = found
    return files, missing, empty


def read_silver_metadata(file_path) -> dict:
    """
    var['ensembl_id'], the uns keys of the special tokens and the number of
    cells of a silver file, read with h5py (X is never read). The batch key
    is formatted as the tokenizer formats it (cell_tokenizers.py
    _special_token_values), from the values read_h5ad would give.
    """
    with h5py.File(file_path, 'r') as f:
        if 'var' not in f or 'ensembl_id' not in f['var']:
            raise ValueError("no var['ensembl_id']")
        ensembl_ids = np.asarray(read_elem(f['var/ensembl_id']), dtype=object)
        uns = f['uns'] if 'uns' in f else {}
        for key in ('dataset_id', 'batch'):
            if key not in uns:
                raise ValueError(f"no uns['{key}']")
        dataset_id = read_elem(uns['dataset_id'])
        batch = read_elem(uns['batch'])
        optional = {key: (str(read_elem(uns[key])) if key in uns else None)
                    for key in ('assay', 'tissue', 'species')}
        obs = f['obs']
        index_key = obs.attrs.get('_index')
        if isinstance(index_key, bytes):
            index_key = index_key.decode()
        if index_key is None or index_key not in obs:
            raise ValueError('obs has no index dataset')
        n_cells = int(obs[index_key].shape[0])
    return dict(batch_key=f'{dataset_id}_{batch}', ensembl_ids=ensembl_ids,
                n_cells=n_cells, **optional)


def git_state(path: Path) -> tuple[str | None, bool | None]:
    """HEAD of the repository holding `path`, and whether `path` differs."""
    folder = path if path.is_dir() else path.parent
    try:
        head = subprocess.run(
            ['git', '-C', str(folder), 'rev-parse', 'HEAD'],
            capture_output=True, text=True, check=True).stdout.strip()
        status = subprocess.run(
            ['git', '-C', str(folder), 'status', '--porcelain', '--',
             str(path)], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return head, bool(status.strip())


def code_state(path: Path, root: Path,
               record_file: str) -> tuple[str | None, bool | None]:
    """
    Commit of the code at `path` in the repository (or export) whose top
    folder is `root`, and whether `path` differs from it. A `git archive`
    export (no .git; the farm runs this script and TERRA from exports, so
    the shared checkouts are not switched) has no git state: its commit is
    the first word of `root`/`record_file`, written when the export is made
    (`git rev-parse <ref> > <export>/<record_file>`), and whether the files
    differ from it is unknown (None).
    """
    record = root / record_file
    if not (root / '.git').exists() and record.is_file():
        words = record.read_text().split()
        if words:
            return words[0], None
    return git_state(path)


def terra_state() -> tuple[str | None, str | None]:
    """
    TERRA's version and commit: of its checkout, or the TERRA_COMMIT file of
    an export (src/terra imported from <export>/src; None if neither).
    """
    import terra
    package = Path(terra.__file__).resolve().parent
    commit, _ = code_state(package, package.parents[1], 'TERRA_COMMIT')
    return getattr(terra, '__version__', None), commit


# ---------------------------------------------------------------------------
# Silver files
# ---------------------------------------------------------------------------

def scan_silver(files_by_folder: dict, gene_panels, token_dict: dict,
                layout) -> tuple[list[dict], list[str]]:
    """
    One record per silver file: batch key, gene set (TERRA
    tokenizable_gene_ids), counts, the size-rule value and the batch value
    the tokenizer stores. Unreadable files and files without vocabulary genes
    are returned as errors.
    """
    vocabulary = gene_panels.vocabulary_gene_ids(token_dict)
    records, errors = [], []
    n_files = sum(len(files) for files in files_by_folder.values())
    start, done = time.time(), 0
    for folder, files in files_by_folder.items():
        for file_path in files:
            done += 1
            if done % PROGRESS_EVERY == 0 or done == n_files:
                print(f'{done}/{n_files} files read '
                      f'({time.time() - start:.0f} s).', flush=True)
            try:
                meta = read_silver_metadata(file_path)
            except Exception as error:  # listed with the file, not fatal
                errors.append(f'{file_path}: cannot be read '
                              f'({type(error).__name__}: {error}).')
                continue
            ensembl_ids = meta.pop('ensembl_ids')
            genes = gene_panels.tokenizable_gene_ids(ensembl_ids, vocabulary)
            n_var_rows = len(ensembl_ids)
            if not genes:
                errors.append(
                    f"{file_path}: no var['ensembl_id'] is a vocabulary gene "
                    f"of the token dictionary ({n_var_rows} var rows).")
                continue
            in_vocabulary = [e for e in ensembl_ids
                             if isinstance(e, str) and e in vocabulary]
            batch_token_id = token_dict.get(f"spv_{meta['batch_key']}")
            records.append(dict(
                meta, folder=folder, file=str(file_path), genes=genes,
                sha256=gene_panels.gene_list_sha256(genes),
                n_var_rows=n_var_rows,
                n_rows_outside_vocabulary=n_var_rows - len(in_vocabulary),
                n_duplicate_ids=len(in_vocabulary) - len(genes),
                legacy_value=gene_panels.legacy_gene_panel_value(
                    n_var_rows, token_dict, layout),
                batch_value=(None if batch_token_id is None
                             else int(batch_token_id) - layout.subtract)))
    return records, errors


def to_batch_genes(gene_panels, records: list[dict]) -> list:
    """The records as TERRA BatchGenes, the input of build_registry."""
    return [gene_panels.BatchGenes(
        batch_key=r['batch_key'], gene_ids=r['genes'],
        n_var_rows=r['n_var_rows'], n_cells=r['n_cells'],
        dataset=r['folder'], file=r['file'], assay=r['assay'],
        tissue=r['tissue'], n_duplicate_ids=r['n_duplicate_ids'])
        for r in records]


def conflict_errors(gene_panels, conflicts: dict, threshold: str,
                    silver_path: Path) -> list[str]:
    """
    Batch keys whose files have different gene sets (TERRA
    batch_key_conflicts): TERRA's cell datasets look a row's panel up by its
    batch value, so such files cannot be told apart. The message gives the
    Jaccard index of each pair of their gene sets, for deciding what to do.
    """
    limit = gene_panels.parse_threshold(threshold)
    errors = []
    for key, files in conflicts.items():
        sets = sorted({b.gene_ids for b in files}, key=lambda s: (len(s), s))
        pairs = []
        for n, a in enumerate(sets):
            for b in sets[n + 1:]:
                intersection, union = gene_panels.jaccard_counts(
                    frozenset(a), frozenset(b))
                reached = gene_panels.reaches(intersection, union, limit)
                pairs.append(f'{len(a)} vs {len(b)} genes: '
                             f'{jaccard_text(intersection, union)} ('
                             + ('reaches' if reached else 'below')
                             + f' the threshold {threshold})')
        errors.append(
            f'Batch key {key} has {len(sets)} different gene sets in '
            f'{len(files)} files: '
            + '; '.join(f'{os.path.relpath(b.file, silver_path)} '
                        f'({len(b.gene_ids)} genes, {b.n_cells} cells)'
                        for b in files)
            + '. Jaccard index of the gene sets: ' + '; '.join(pairs)
            + '. Give the files distinct batch keys; the report leaves them '
            'out.')
    return errors


def split_labels(batch_keys) -> tuple[dict, list[str]]:
    """
    Split of each batch key by the held-out ids of heldout_batch_ids.py
    (validation before test, as split_dataset.py), and held-out ids that
    match no batch.
    """
    val, test = set(VAL_BATCH_IDS), set(TEST_BATCH_IDS)
    labels = {key: ('val' if key in val else 'test' if key in test
                    else 'train') for key in batch_keys}
    return labels, sorted((val | test) - set(batch_keys))


def validated_registry_sha256(gene_panels, registry: dict, token_dict: dict
                              ) -> str:
    """
    sha256 of the registry as write_registry writes it (what models record),
    after TERRA loaded it back (GenePanelRegistry.load validates it); nothing
    is written to the outputs.
    """
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'gene_panel_registry.json'
        gene_panels.write_registry(registry, path)
        return gene_panels.GenePanelRegistry.load(path, token_dict).sha256


# ---------------------------------------------------------------------------
# Tokenized corpus
# ---------------------------------------------------------------------------

def first_values(column, name: str) -> np.ndarray:
    """One value per row of a special value column (a list of one value)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    if pa.types.is_list(column.type) or pa.types.is_large_list(column.type):
        lengths = pc.min_max(pc.list_value_length(column)).as_py()
        if column.null_count or lengths['min'] != 1 or lengths['max'] != 1:
            raise ValueError(f'{name}: rows do not hold exactly one value.')
        column = pc.list_flatten(column)
    values = np.asarray(column.to_numpy(), dtype=np.int64)
    if values.size and values.min() < 0:
        raise ValueError(f'{name}: negative values.')
    return values


def scan_corpus(path: str) -> dict:
    """
    Rows per (batch_value, gene_panel_value) of a tokenized corpus, read
    column by column in blocks (two int32 columns of the compact format), and
    its tokenizer record.
    """
    import datasets
    from terra.tokenizers.params import read_tokenizer_params
    dataset = datasets.load_from_disk(path)
    if not isinstance(dataset, datasets.Dataset):
        raise ValueError(f'{path} is not a single dataset.')
    if getattr(dataset, '_indices', None) is not None:
        raise ValueError(f'{path} has an indices mapping.')
    table = dataset.data
    table = getattr(table, 'table', table)
    missing = [c for c in ('batch_value', 'gene_panel_value')
               if c not in table.column_names]
    pairs = Counter()
    start_time = time.time()
    for start in range(0, table.num_rows, CORPUS_BLOCK_ROWS):
        if missing:
            break
        batch = first_values(
            table.column('batch_value').slice(start, CORPUS_BLOCK_ROWS),
            'batch_value')
        panel = first_values(
            table.column('gene_panel_value').slice(start, CORPUS_BLOCK_ROWS),
            'gene_panel_value')
        keys, counts = np.unique((batch << 32) | panel, return_counts=True)
        for key, count in zip(keys.tolist(), counts.tolist()):
            pairs[(key >> 32, key & 0xFFFFFFFF)] += count
        print(f'Corpus check: {min(start + CORPUS_BLOCK_ROWS, table.num_rows)}'
              f'/{table.num_rows} rows ({time.time() - start_time:.0f} s).',
              flush=True)
    return dict(n_rows=table.num_rows, missing=missing, pairs=pairs,
                record=read_tokenizer_params(path))


def check_corpus(corpus: dict, registry: dict, records: list[dict],
                 token_dict: dict, layout, token_dictionary_sha256: str
                 ) -> dict:
    """
    Corpus rows whose batch value has no registry panel (errors), stored
    values that differ from the size rule of the silver files (warnings),
    and registry batches the corpus does not hold (information).
    """
    errors, warnings, info = [], [], []
    result = dict(errors=errors, warnings=warnings, info=info,
                  n_batch_values=len({b for b, _ in corpus['pairs']}),
                  panel_rows=Counter())
    if corpus['missing']:
        errors.append(
            f"The corpus has no {' / '.join(corpus['missing'])} column: it "
            'was tokenized without special token values, so no gene panel '
            'value can be read or replaced.')
        return result
    recorded = (corpus['record'] or {}).get('token_dictionary_sha256')
    if recorded is None:
        info.append('The corpus has no tokenizer record of its token '
                    'dictionary; its batch values are read with the given '
                    'one.')
    elif recorded != token_dictionary_sha256:
        errors.append(
            f'The corpus was tokenized with another token dictionary '
            f'(sha256 {recorded[:12]}, given {token_dictionary_sha256[:12]}): '
            'its batch values cannot be read with this dictionary.')
        return result
    key_of = {int(token_id) - layout.subtract: key[len('spv_'):]
              for key, token_id in token_dict.items()
              if key.startswith('spv_')}
    panel_of_key = {key: panel for panel in registry['panels']
                    for key in panel['batches']}
    base = registry['value_scheme']['base']
    n_panels = registry['value_scheme']['n_panels']
    legacy_of_key = defaultdict(set)
    for r in records:
        legacy_of_key[r['batch_key']].add(r['legacy_value'])

    unmapped, without_panel = Counter(), Counter()
    other_registry, mismatched = Counter(), defaultdict(Counter)
    for (batch_value, stored), count in sorted(corpus['pairs'].items()):
        key = key_of.get(batch_value) if batch_value else None
        if key is None:
            unmapped[batch_value] += count
            continue
        panel = panel_of_key.get(key)
        if panel is None:
            without_panel[key] += count
            continue
        result['panel_rows'][panel['id']] += count
        if base <= stored < base + n_panels:
            if stored != panel['value']:
                other_registry[(key, stored, panel['value'])] += count
        elif stored not in legacy_of_key[key]:
            mismatched[key][stored] += count

    if unmapped:
        errors.append(
            f'{sum(unmapped.values())} corpus rows have no batch key: '
            + ', '.join(
                ('batch value 0 (tokenized without batch values)' if v == 0
                 else f'batch value {v} (no spv_ key of the token dictionary)')
                + f': {n} rows' for v, n in sorted(unmapped.items())[:20])
            + '.')
    if without_panel:
        errors.append(
            f'{sum(without_panel.values())} corpus rows of '
            f'{len(without_panel)} batches have no registry panel (training '
            'refuses them): '
            + ', '.join(f'{k}: {n} rows'
                        for k, n in sorted(without_panel.items())[:20])
            + (' ...' if len(without_panel) > 20 else '') + '.')
    if other_registry:
        errors.append(
            'Corpus rows hold panel values that differ from this registry '
            '(tokenized with another registry; such values are kept at load '
            'time): ' + ', '.join(
                f'{k}: stored {s}, registry {v} ({n} rows)'
                for (k, s, v), n in sorted(other_registry.items())[:20]) + '.')
    for key, stored in sorted(mismatched.items()):
        warnings.append(
            f'{key}: stored gene_panel values '
            + ', '.join(f'{v} ({n} rows)' for v, n in sorted(stored.items()))
            + ', size rule of the silver files '
            + ', '.join(str(v) for v in sorted(legacy_of_key[key])) + '.')
    corpus_keys = {key_of[v] for v, _ in corpus['pairs'] if v in key_of}
    absent = sorted(set(panel_of_key) - corpus_keys)
    if absent:
        info.append(f'{len(absent)} registry batches are not in the corpus: '
                    + shorten(absent, 20) + '.')
    return result


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def shorten(items, n: int = SHOW) -> str:
    items = [str(i) for i in items]
    if len(items) <= n:
        return ', '.join(items)
    return f"{', '.join(items[:n])} ... ({len(items)})"


def table(header: list[str], rows: list) -> str:
    if not rows:
        return 'None.'
    lines = ['| ' + ' | '.join(header) + ' |',
             '|' + '|'.join('---' for _ in header) + '|']
    lines += ['| ' + ' | '.join(str(c).replace('|', '/') for c in row) + ' |'
              for row in rows]
    return '\n'.join(lines)


def jaccard_text(intersection: int, union: int) -> str:
    return f'{intersection}/{union} = {intersection / union:.4f}'


def panel_index(registry: dict) -> tuple[dict, dict]:
    """Panel id of each member set (by sha256), and each panel by id."""
    panel_of, panels = {}, {}
    for panel in registry['panels']:
        panels[panel['id']] = panel
        for member in panel['member_sets']:
            panel_of[member['sha256']] = panel['id']
    return panel_of, panels


def value_scheme_lines(registry: dict, token_dict: dict) -> list[str]:
    s = registry['value_scheme']
    subtract = s['spv_idx_subtract']
    lines = [
        f"- Stored values of the spv_ keys of the token dictionary (species, "
        f"tissue, assay, spv_gene_panel<N>, batch): {s['spv_value_min']} to "
        f"{s['spv_value_max']} (value = token id - {subtract}; "
        f"{s['n_cls_tokens']} CLS tokens).",
        f"- Panel values: {s['base']} to {s['max_value']} "
        f"({s['n_panels']} panels); 0 = padding / unknown panel.",
        f"- **A model that reads the panel (counts / combined with "
        f"data.nz_spc) needs a special value table of at least "
        f"{s['min_special_value_table_rows']} rows: data.n_special_values >= "
        f"{s['min_n_special_values']}.**"]
    # For information: rank models carry a value as token id value + offset
    # (rank_special_value_offset, equal to spv_idx_subtract for the released
    # dictionaries); TERRA refuses a registry for rank models
    keys_at = defaultdict(list)
    for key, token_id in token_dict.items():
        keys_at[int(token_id)].append(key)
    first, last = s['base'] + subtract, s['max_value'] + subtract
    keys = [k for i in range(first, last + 1) for k in keys_at.get(i, [])]
    beyond = sum(1 for i in range(first, last + 1) if i not in keys_at)
    lines.append(
        f'- For information (rank models; TERRA refuses a registry for them): '
        f'token ids {first} to {last}, keys there: {shorten(keys) or "none"}'
        + (f', {beyond} ids beyond the dictionary' if beyond else '') + '.')
    shared = sorted(i for i, keys in keys_at.items() if len(keys) > 1)
    if shared:
        lines.append(
            '- Token ids shared by several keys (batch keys repeated when '
            f'the dictionary was built, round-5 B-5): {len(shared)}, e.g. '
            + '; '.join(' = '.join(sorted(keys_at[i])) for i in shared[:3])
            + '.')
    return lines


def render_report(ctx: dict) -> str:
    args, build, records = ctx['args'], ctx['build'], ctx['records']
    registry, audit = build.registry, build.legacy_audit
    panel_of, panels = panel_index(registry)
    scheme, prov = registry['value_scheme'], registry['provenance']
    labels = ctx['labels']
    record_of_file = {r['file']: r for r in records}
    out = [f'# Gene panel registry of {args.cohort_name}', '']
    if ctx['errors']:
        out += ['## Errors (nothing was written)', '',
                'The sections below leave out the files named here.', '']
        out += [f'- {e}' for e in ctx['errors']] + ['']

    # 1. Inputs and provenance
    out += ['## 1. Inputs and provenance', '',
            f"- Silver folders: {args.cohort_dataset_names_file_path} "
            f"({ctx['n_folders']} folders)",
            f"- Silver root: {ctx['silver_path']}",
            f"- Token dictionary: {args.token_dictionary_file_path} "
            f"({registry['token_dictionary']['vocab_size']} keys, "
            f"{registry['token_dictionary']['n_vocabulary_genes']} vocabulary "
            f"genes, sha256 {ctx['token_dictionary_sha256'][:12]})",
            '- Tokenized corpus: '
            f"{args.tokenized_data_folder_path or 'not checked'}",
            f"- Registry: {ctx['paths']['registry']} (sha256 "
            f"{ctx['registry_sha256'] or 'none: TERRA refused it'}; models "
            'record it as data.gene_panel_registry_sha256)',
            f"- Jaccard threshold {registry['merge']['jaccard_threshold']}, "
            f"{registry['merge']['linkage']} linkage",
            f"- Script commit {prov.get('script_commit')} (script changed: "
            f"{prov.get('script_dirty')}); TERRA {prov.get('terra_version')}, "
            f"commit {prov.get('terra_commit')}; created "
            f"{prov.get('created_utc')}",
            f"- Command: `{prov.get('command')}`", '']

    # 2. Summary
    other = ctx['other']
    out += ['## 2. Summary', '', table(['', ''], [
        ['Folders', ctx['n_folders']],
        ['Files', len(records)],
        ['Batch keys', len({r['batch_key'] for r in records})],
        ['Cells', sum(r['n_cells'] for r in records)],
        ['Distinct gene sets',
         sum(len(p['member_sets']) for p in registry['panels'])],
        ['Panels', scheme['n_panels']],
        ['Merges', len(registry['merges'])],
        ['Near misses (Jaccard below the threshold by at most 0.05)',
         len(build.near_misses)],
        ['Pairs above the threshold kept apart by complete linkage',
         len(build.blocked)],
        [f"Panels with {other['linkage']} linkage (comparison)",
         other['n_panels']],
    ]), '']
    out += value_scheme_lines(registry, ctx['token_dict'])
    if other['joined']:
        out += [f"- {other['linkage'].capitalize()} linkage would join: "
                + '; '.join(' + '.join(ids) for ids in other['joined']) + '.']
    out += ['']

    # 3. Panels
    out += ['## 3. Panels', '',
            'In value order. Member sets: distinct gene sets of the panel; '
            'legacy values: what the size rule stored for its files.', '',
            table(['value', 'id', 'genes', 'member sets', 'batches', 'cells',
                   'assays', 'tissues', 'folders', 'legacy values'],
                  [[p['value'], p['id'], p['n_genes'], len(p['member_sets']),
                    len(p['batches']), p['n_cells'], shorten(p['assays']),
                    shorten(p['tissues']), shorten(p['datasets']),
                    shorten(sorted({v for m in p['member_sets']
                                    for v in m['legacy_values']}))]
                   for p in registry['panels']]), '']

    # 4. Merges
    out += ['## 4. Merges', '',
            'Panels of several gene sets: the panel gene list (the set with '
            'the most batches, then cells, then genes), the other gene sets '
            'against it, and the merges in the order made.', '']
    merges_of = defaultdict(list)
    for merge in registry['merges']:
        merges_of[merge['panel']].append(merge)
    for panel in registry['panels']:
        if len(panel['member_sets']) < 2:
            continue
        out += [f"- {panel['id']} (value {panel['value']}, "
                f"{len(panel['member_sets'])} gene sets)"]
        for n, member in enumerate(panel['member_sets']):
            changes = [f'{name} {shorten(member[name], 10)}'
                       for name in ('added', 'removed') if member[name]]
            out += [f"  - {member['sha256'][:12]}: "
                    + ('panel gene list, ' if n == 0 else '')
                    + f"{member['n_genes']} genes; batches "
                    f"{shorten(member['batches'])}"
                    + ''.join(f'; {c}' for c in changes)]
        out += [f"  - merge {' + '.join(s[:12] for s in m['member_sets'])}: "
                f"{jaccard_text(**m['pair'])} (smallest pair of the merged "
                f"panel {jaccard_text(*m['min_intersection_over_union'])})"
                for m in merges_of[panel['id']]]
    if not registry['merges']:
        out += ['None.']
    out += ['']

    # 5. Not merged
    folders_of = defaultdict(set)
    for r in records:
        folders_of[r['sha256']].add(r['folder'])

    def folders(sha):
        return shorten(sorted(folders_of[sha]), 3)

    out += ['## 5. Not merged', '',
            '### Near misses (Jaccard below the threshold by at most 0.05)',
            '',
            table(['set a', 'set b', 'panel a', 'panel b', 'genes a',
                   'genes b', 'Jaccard', 'folders a', 'folders b'],
                  [[p['member_sets'][0][:12], p['member_sets'][1][:12],
                    *p['panels'], *p['n_genes'],
                    jaccard_text(p['intersection'], p['union']),
                    folders(p['member_sets'][0]), folders(p['member_sets'][1])]
                   for p in build.near_misses]), '',
            '### Above the threshold, kept apart by complete linkage', '',
            table(['set a', 'set b', 'panel a', 'panel b', 'Jaccard',
                   'blocking pair', 'blocking Jaccard', 'folders a',
                   'folders b'],
                  [[p['member_sets'][0][:12], p['member_sets'][1][:12],
                    *p['panels'], jaccard_text(p['intersection'], p['union']),
                    ' - '.join(
                        s[:12] for s in p['blocking_pair']['member_sets']),
                    jaccard_text(p['blocking_pair']['intersection'],
                                 p['blocking_pair']['union']),
                    folders(p['member_sets'][0]), folders(p['member_sets'][1])]
                   for p in build.blocked]), '']

    # 6. Legacy size rule
    legacy_files = [e for files in audit['batches'].values() for e in files]
    rows = []
    for value, ids in sorted(audit['collisions'].items()):
        files = [e for e in legacy_files if e['legacy_value'] == value]
        rows.append([value, shorten(sorted({e['legacy_key'] for e in files})),
                     shorten(ids, 10),
                     shorten(sorted({record_of_file[e['file']]['folder']
                                     for e in files})),
                     len({record_of_file[e['file']]['batch_key']
                          for e in files}),
                     sum(record_of_file[e['file']]['n_cells'] for e in files)])
    out += ['## 6. Legacy size rule (spv_gene_panel<N>)', '',
            'What models trained with the gene_panel metatoken saw: the value '
            'of the key of the number of var rows of a file.', '',
            '### Collisions (one value, several panels)', '',
            table(['legacy value', 'key', 'panels', 'folders', 'batches',
                   'cells'], rows), '',
            '### Padding (no spv_gene_panel<N> key: value 0)', '',
            table(['batch', 'folder', 'var rows', 'missing key', 'panel',
                   'cells'],
                  [[record_of_file[e['file']]['batch_key'],
                    record_of_file[e['file']]['folder'], e['n_var_rows'],
                    e['legacy_key'], e['panel_id'],
                    record_of_file[e['file']]['n_cells']]
                   for e in legacy_files if e['legacy_value'] == 0]), '',
            '### Splits (one panel, several values)', '',
            'Through rows outside the vocabulary (same gene set, another '
            'number of var rows), merged gene sets of other sizes, or sizes '
            'missing from the dictionary (0).', '']
    rows = []
    for panel_id, values in sorted(audit['splits'].items()):
        cells = []
        for value in values:
            files = [e for e in legacy_files if e['panel_id'] == panel_id
                     and e['legacy_value'] == value]
            cells.append(f'{value}: ' + shorten(
                [f"{record_of_file[e['file']]['batch_key']} "
                 f"({e['n_var_rows']} rows)" for e in files], 3))
        rows.append([panel_id, panels[panel_id]['value'], '; '.join(cells)])
    out += [table(['panel', 'value', 'legacy values: batches (var rows)'],
                  rows), '']

    # 7. Folder names
    panels_of_folder = defaultdict(set)
    for r in records:
        panels_of_folder[r['folder']].add(panel_of[r['sha256']])
    rows = []
    for folder, ids in sorted(panels_of_folder.items()):
        match = re.search(r'_(\d+)p$', folder)
        if match and int(match.group(1)) != len(ids):
            rows.append([folder, int(match.group(1)), len(ids),
                         shorten(sorted(ids))])
    out += ['## 7. Folder names', '',
            "Folders whose '_<m>p' suffix differs from the number of panels "
            'of their files.', '',
            table(['folder', 'suffix panels', 'registry panels', 'panels'],
                  rows), '']

    # 8. Panels by split
    rows, heldout_only = [], []
    for panel in registry['panels']:
        recs = [r for r in records if panel_of[r['sha256']] == panel['id']]
        train = [r for r in recs if labels[r['batch_key']] == 'train']
        held = [r for r in recs if labels[r['batch_key']] != 'train']
        rows.append([panel['value'], panel['id'],
                     len({r['batch_key'] for r in train}),
                     sum(r['n_cells'] for r in train),
                     len({r['batch_key'] for r in held}),
                     sum(r['n_cells'] for r in held)])
        if held and not train:
            heldout_only.append(
                f"- {panel['id']} (value {panel['value']}, {panel['n_genes']} "
                'genes): '
                f"{shorten(sorted({r['batch_key'] for r in held}), 10)}"
                f"; {sum(r['n_cells'] for r in held)} cells")
    out += ['## 8. Panels by split', '',
            'Held-out batch ids of heldout_batch_ids.py: '
            f'{len(VAL_BATCH_IDS)} validation, {len(TEST_BATCH_IDS)} test. '
            'The registry does not '
            'depend on the split.', '']
    if ctx['unmatched_heldout']:
        out += [f"- Warning: {len(ctx['unmatched_heldout'])} held-out ids "
                f"match no batch: {shorten(ctx['unmatched_heldout'], 20)}.",
                '']
    out += [f'Panels only in held-out batches ({len(heldout_only)}): a model '
            'trained on this split never sees them (they are not among its '
            'data.gene_panel_training_panel_ids), so inference pads all '
            'metatokens of their cells.', '']
    out += heldout_only or ['None.']
    out += ['', table(['value', 'id', 'train batches', 'train cells',
                       'held-out batches', 'held-out cells'], rows), '']

    # 9. Data checks
    repeated = build.repeated_batch_keys
    missing_keys = sorted({r['batch_key'] for r in records
                           if r['batch_value'] is None})
    duplicated = [r for r in records if r['n_duplicate_ids']]
    outside = sorted((r for r in records if r['n_rows_outside_vocabulary']),
                     key=lambda r: -r['n_rows_outside_vocabulary'])

    def relative(file):
        return os.path.relpath(file, ctx['silver_path'])

    out += ['## 9. Data checks', '',
            f'- Repeated batch keys with one gene set ({len(repeated)}): '
            + ('; '.join(
                f"{k}: {shorten([relative(f) for f in v], 3)}"
                for k, v in sorted(repeated.items())) or 'none') + '.',
            f'- Batch keys without spv_<key> in the token dictionary '
            f'({len(missing_keys)}; no corpus tokenized with batch values '
            f'holds them): {shorten(missing_keys, 20) or "none"}.',
            '- Files with vocabulary ids in several var rows (the tokenizer '
            'keeps every column; the panel counts the gene once), with the '
            f'number of repeated rows ({len(duplicated)}): ' + (shorten(
                [f"{relative(r['file'])} ({r['n_duplicate_ids']})"
                 for r in duplicated], 10) or 'none') + '.',
            f"- Var rows outside the vocabulary: "
            f"{sum(r['n_rows_outside_vocabulary'] for r in records)}, in "
            f'{len(outside)} of {len(records)} files; most: ' + (shorten(
                [f"{relative(r['file'])} "
                 f"({r['n_rows_outside_vocabulary']} of "
                 f"{r['n_var_rows']})" for r in outside], 10) or 'none')
            + '.']
    out += [f'- Warning: {w}' for w in ctx['warnings']] + ['']

    # 10. Corpus check
    out += ['## 10. Corpus check', '']
    corpus, check = ctx['corpus'], ctx['corpus_check']
    if corpus is None:
        out += ['Not run (no --tokenized_data_folder_path).', '']
    else:
        out += [f"- Rows: {corpus['n_rows']}; batch values: "
                f"{check['n_batch_values']}."]
        out += [f'- Error: {e}' for e in check['errors']]
        out += [f'- {i}' for i in check['info']]
        if check['warnings']:
            out += ['- Stored gene_panel values that differ from the size '
                    'rule of the silver files (the files changed after '
                    'tokenization, or the file discovery differs):']
            out += [f'  - {w}' for w in check['warnings']]
        elif not check['errors']:
            out += ['- Stored gene_panel values equal the size rule of the '
                    'silver files.']
        if check['panel_rows']:
            out += ['', table(['value', 'id', 'corpus rows'], [
                [p['value'], p['id'], check['panel_rows'].get(p['id'], 0)]
                for p in registry['panels']])]
        out += ['']

    # 11. Usage
    out += ['## 11. Usage', '',
            'Model config of a model that reads the gene_panel metatoken '
            "(special_tokens with 'gene_panel', or a correction mechanism "
            'with the key gene_panel_value):', '', '```yaml', 'data:',
            f"  gene_panel_registry_path: '{ctx['paths']['registry']}'",
            f"  n_special_values: {scheme['min_n_special_values']}  "
            '# at least; counts / combined models with nz_spc', '```', '',
            'train() copies the registry into the run folder and records its '
            'path, its sha256 and the panels of its training rows '
            '(data.gene_panel_training_panel_ids) in params.yaml; inference '
            'reads the copy in the model folder.', '']
    return '\n'.join(out)


def batches_frame(ctx: dict) -> pd.DataFrame:
    panel_of, panels = panel_index(ctx['build'].registry)
    legacy = {e['file']: e for files in
              ctx['build'].legacy_audit['batches'].values() for e in files}
    rows = []
    for r in ctx['records']:
        panel = panels[panel_of[r['sha256']]]
        entry = legacy[r['file']]
        rows.append(dict(
            batch_key=r['batch_key'], folder=r['folder'], file=r['file'],
            n_cells=r['n_cells'], n_var_rows=r['n_var_rows'],
            n_vocab_genes=len(r['genes']),
            n_duplicate_ids=r['n_duplicate_ids'], member_sha256=r['sha256'],
            panel_id=panel['id'], panel_value=panel['value'],
            legacy_key=entry['legacy_key'], legacy_value=entry['legacy_value'],
            legacy_status=entry['status'], split=ctx['labels'][r['batch_key']],
            batch_value='' if r['batch_value'] is None else r['batch_value'],
            assay=r['assay'], tissue=r['tissue']))
    return pd.DataFrame(rows)


def pairs_frame(build) -> pd.DataFrame:
    blocking = {tuple(p['member_sets']): p['blocking_pair']
                for p in build.blocked}
    rows = []
    for p in build.pairs:
        reason = p['reason']
        block = blocking.get(tuple(p['member_sets']))
        if block is not None:
            reason += (': ' + ' - '.join(s[:12] for s in block['member_sets'])
                       + ' has ' + jaccard_text(block['intersection'],
                                                block['union']))
        rows.append(dict(
            sha_a=p['member_sets'][0], sha_b=p['member_sets'][1],
            panel_a=p['panels'][0], panel_b=p['panels'][1],
            n_a=p['n_genes'][0], n_b=p['n_genes'][1],
            intersection=p['intersection'], union=p['union'],
            jaccard=f"{p['intersection'] / p['union']:.6f}",
            merged=p['merged'], reason=reason))
    return pd.DataFrame(rows, columns=[
        'sha_a', 'sha_b', 'panel_a', 'panel_b', 'n_a', 'n_b', 'intersection',
        'union', 'jaccard', 'merged', 'reason'])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args) -> int:
    data_directory_path = Path(args.data_directory_path)
    if args.token_dictionary_file_path is None:
        args.token_dictionary_file_path = str(
            data_directory_path / 'tokenizer'
            / 'token_dictionary_homo_sapiens.pkl')

    # 1. Outputs, before any input is read
    paths = output_paths(args)
    if not args.dry_run:
        check_outputs(paths, args.overwrite)

    # 2.-3. TERRA and the token dictionary
    gene_panels, spv_layout = import_terra()
    try:
        gene_panels.parse_threshold(args.jaccard_threshold)
    except (ValueError, ZeroDivisionError) as error:
        sys.exit(f'--jaccard_threshold: {error}')
    with open(args.token_dictionary_file_path, 'rb') as file:
        token_dict = pickle.load(file)
    token_dictionary_sha256 = gene_panels.file_sha256(
        args.token_dictionary_file_path)
    layout = spv_layout(token_dict)
    print(f'Token dictionary: {len(token_dict)} keys, spv values up to '
          f'{layout.value_max}.')

    # 4.-5. Silver folders and their files
    folder_names, repeated_names = read_folder_names(
        args.cohort_dataset_names_file_path)
    silver_path = data_directory_path / 'silver'
    files_by_folder, missing, empty = discover_files(silver_path, folder_names)
    if missing or empty:
        for name in missing:
            print(f'ERROR: missing silver folder {silver_path / name}')
        for name in empty:
            print(f'ERROR: no .h5ad file in {silver_path / name}')
        print(f'{len(missing)} folders are missing and {len(empty)} hold no '
              'file; nothing was written.')
        return 1
    print(f'{len(folder_names)} folders, '
          f'{sum(len(f) for f in files_by_folder.values())} files.',
          flush=True)

    # 6.-7. Gene sets of the files; checks. Files with errors are left out,
    # so that the report shows everything else (nothing is written)
    records, errors = scan_silver(files_by_folder, gene_panels, token_dict,
                                  layout)
    batches = to_batch_genes(gene_panels, records)
    conflicts = gene_panels.batch_key_conflicts(batches)
    if conflicts:
        errors += conflict_errors(gene_panels, conflicts,
                                  args.jaccard_threshold, silver_path)
        records = [r for r in records if r['batch_key'] not in conflicts]
        batches = [b for b in batches if b.batch_key not in conflicts]
    for error in errors:
        print(f'ERROR: {error}', flush=True)
    if not records:
        print(f'{len(errors)} errors and no file left; nothing was written.')
        return 1
    labels, unmatched_heldout = split_labels({r['batch_key'] for r in records})
    warnings = [f'{name} is listed more than once in '
                f'{args.cohort_dataset_names_file_path} (read once).'
                for name in repeated_names]

    # 8. Registry, and the other linkage for comparison
    # The script's commit: of the checkout, or the REPRO_COMMIT file at the
    # top of an export (analysis/data_preparation/<script>)
    script_path = Path(__file__).resolve()
    script_commit, script_dirty = code_state(
        script_path, script_path.parents[2], 'REPRO_COMMIT')
    terra_version, terra_commit = terra_state()
    build_kwargs = dict(
        cohort=args.cohort_name, jaccard_threshold=args.jaccard_threshold,
        token_dictionary_file_path=args.token_dictionary_file_path,
        provenance={
            'created_utc': datetime.datetime.now(
                datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
            'script': SCRIPT_PATH,
            'script_commit': script_commit,
            'script_dirty': script_dirty,
            'terra_version': terra_version,
            'terra_commit': terra_commit,
            'data_directory_path': str(data_directory_path),
            'dataset_names_file_path': str(
                args.cohort_dataset_names_file_path),
            'dataset_names_sha256': gene_panels.file_sha256(
                args.cohort_dataset_names_file_path),
            'n_files': len(records),
            'command': shlex.join([sys.executable] + sys.argv),
        })
    build = gene_panels.build_registry(batches, token_dict,
                                       linkage=args.linkage, **build_kwargs)
    other_linkage = 'single' if args.linkage == 'complete' else 'complete'
    other = gene_panels.build_registry(batches, token_dict,
                                       linkage=other_linkage, **build_kwargs)
    panel_of, _ = panel_index(build.registry)
    joined = defaultdict(set)
    for sha, other_id in panel_index(other.registry)[0].items():
        joined[other_id].add(panel_of[sha])

    # 9. Corpus check
    corpus = corpus_check = None
    if args.tokenized_data_folder_path:
        print(f'Checking the corpus {args.tokenized_data_folder_path}.',
              flush=True)
        try:
            corpus = scan_corpus(args.tokenized_data_folder_path)
        except (OSError, ValueError) as error:
            errors.append(f'The corpus cannot be read: {error}')
        else:
            corpus_check = check_corpus(
                corpus, build.registry, records, token_dict, layout,
                token_dictionary_sha256)
            errors += corpus_check['errors']

    try:
        registry_sha256 = validated_registry_sha256(
            gene_panels, build.registry, token_dict)
    except ValueError as error:
        errors.append(f'TERRA refuses the registry: {error}')
        registry_sha256 = None
    ctx = dict(
        args=args, build=build, records=records, labels=labels,
        unmatched_heldout=unmatched_heldout, warnings=warnings, errors=errors,
        corpus=corpus, corpus_check=corpus_check, paths=paths,
        silver_path=silver_path, n_folders=len(folder_names),
        token_dict=token_dict, token_dictionary_sha256=token_dictionary_sha256,
        registry_sha256=registry_sha256,
        other=dict(linkage=other_linkage,
                   n_panels=len(other.registry['panels']),
                   joined=sorted(sorted(ids) for ids in joined.values()
                                 if len(ids) > 1)))
    report = render_report(ctx)

    # 10.-11. Outputs: nothing on errors or with --dry_run
    if errors or args.dry_run:
        print(report)
        if errors:
            print(f'{len(errors)} errors; nothing was written.')
            return 1
        print('Dry run: nothing was written.')
        return 0
    paths['registry'].parent.mkdir(parents=True, exist_ok=True)
    gene_panels.write_registry(build.registry, paths['registry'],
                               overwrite=args.overwrite)
    write_atomic(paths['report'],
                 lambda p: p.write_text(report + '\n', encoding='utf-8'))
    write_atomic(paths['batches'], lambda p: batches_frame(ctx).to_csv(
        p, sep='\t', index=False))
    write_atomic(paths['pairs'], lambda p: pairs_frame(build).to_csv(
        p, sep='\t', index=False))
    scheme = build.registry['value_scheme']
    print(f"{len(records)} files, {scheme['n_panels']} panels (values "
          f"{scheme['base']} to {scheme['max_value']}), "
          f"{len(build.registry['merges'])} merges, "
          f'{len(build.near_misses)} near misses. Models that read the panel '
          f"need data.n_special_values >= {scheme['min_n_special_values']} "
          '(counts / combined with nz_spc).')
    print(f'Registry sha256: {registry_sha256}.')
    for name, path in paths.items():
        print(f'Wrote {name}: {path}')
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Build the gene panel registry of a corpus '
                    '(TERRA terra_gene_panel_registry_v1) from its silver '
                    'files.')
    parser.add_argument('--cohort_name',
                        type=str,
                        default='hst_corpus_110m',
                        help='Name of the cohort; recorded in the registry '
                             'and part of the default output name.')
    parser.add_argument('--cohort_dataset_names_file_path',
                        type=str,
                        default=DEFAULT_COHORT_DATASET_NAMES_FILE_PATH,
                        help='Silver folders of the cohort, one per line '
                             '(as compute_cohort_norm_factors.py reads it).')
    parser.add_argument('--data_directory_path',
                        type=str,
                        default=DEFAULT_DATA_DIRECTORY_PATH,
                        help='Data directory: the silver files are read from '
                             '<data directory>/silver/<folder>, as the corpus '
                             'was tokenized.')
    parser.add_argument('--token_dictionary_file_path',
                        type=str,
                        default=None,
                        help='Token dictionary the corpus was tokenized with. '
                             'Default: <data directory>/tokenizer/'
                             'token_dictionary_homo_sapiens.pkl.')
    parser.add_argument('--output_file_path',
                        type=str,
                        default=None,
                        help='Registry (.json); the report and the two TSV '
                             'files are written next to it. Default: '
                             '<token dictionary folder>/'
                             'gene_panel_registry_<cohort>.json.')
    parser.add_argument('--jaccard_threshold',
                        type=str,
                        default='0.99',
                        help='Gene sets whose Jaccard index reaches this '
                             'value are merged into one panel; read as a '
                             'decimal and compared exactly.')
    parser.add_argument('--linkage',
                        choices=('complete', 'single'),
                        default='complete',
                        help='complete: every pair of gene sets of a panel '
                             'reaches the threshold (default). single: for '
                             'comparison only (with --dry_run).')
    parser.add_argument('--tokenized_data_folder_path',
                        type=str,
                        default=None,
                        help='Tokenized corpus (.dataset) to check: every '
                             'batch value needs a registry panel, and the '
                             'stored gene_panel values are compared with the '
                             'size rule of the silver files.')
    parser.add_argument('--overwrite',
                        action='store_true',
                        help='Replace existing outputs.')
    parser.add_argument('--dry_run',
                        action='store_true',
                        help='Compute and print the report; write nothing.')
    return parser.parse_args(argv)


if __name__ == '__main__':
    sys.exit(main(parse_args()))
