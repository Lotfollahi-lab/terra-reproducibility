"""
Cell sets of the metatoken integration test (FARM_metatoken.md, section 8): the fixed rows that every embedding job
embeds, written once per cell set on a CPU node (build_metatoken_cellsets.lsf) and shared by all runs and modes.

For each cell set of registry.yaml (xhs1022, h2, town on the corpus; cervilla on the Cervilla dataset):
1. the rows of its sections (section table rows with embed_cap > 0) from the tokenized dataset as loaded from disk,
   with TERRA's batch-id rule (`_batch_id_masks`, one pass over the corpus for all sets and the REF / MATCH / SWAP
   target sections; never prepare_dataset, whose test set of one contiguous section has no indices mapping), and
   `metatoken_modes.check_section_values` on every row of these sections and of the targets;
2. town: the index rows of the 0.1 % training subset dropped (their number per section must be the composition
   table's n); held-out sets: no index row, every section in the subset record's excluded_batch_ids;
3. labels and coordinates from the silver files (found by their uns dataset_id / batch under the silver folder,
   links followed, copies deduplicated by real path; joined by cell_id; Cervilla cells are never joined to corpus
   data by cell id: their ids reuse borrowed slot names);
4. the eligible cells (a quota label, i.e. not null / Unassigned; not excluded, e.g. CosMx fov_edge), and per
   (section, quota label, eligibility values) the embed_cap cells with the smallest selection keys (the registered
   key `selection_keys`: blake2b-64 of '<seed>:<cell id>', personal b'terra-mtk-cells', uint64), so that the metric
   job's per-stratum selection nests in it;
5. MI_ROOT/cellsets/<set>/: split.pkl (TERRA save_precomputed_split of the rows, ascending), rows.parquet (one row per
   embedded cell, schema 6.1 of the spec), meta/<set>-meta/<set>.h5ad (infer()'s metadata stub: cell_id and spatial),
   check_split.pkl + check_rows.parquet (sets named by a check of the registry modes: the check_rows selected rows with
   the smallest keys), modes.json (the keep-mode lookups, `metatoken_modes.build_lookups`) and split.pkl.json (the
   record, format terra_metatoken_cellset_v1, written last).

Every run except --dry_run refuses a registry whose status is not registered or calibrated: the R1 outcomes (H2
label, town labels, REF list, MATCH) shape the sets. --dry_run prints the sections, their counts and the storage
estimate and writes nothing (any status). An existing set is kept unless --overwrite is given, and only if it is still
the set the current registry and section tables give (split.pkl.json records, per section, the table values its rows
were built from): after an R1 amendment the run refuses and names the fix, --overwrite (the rows change) or
--modes_only. --modes_only rewrites modes.json (after an R1 amendment of REF / MATCH that leaves the rows unchanged),
then split.pkl.json with its new sha256; it refuses if the rows would change, if a new token target was not
value-checked at the build, or if a keep-mode embedding of the set used another modes.json (with --dry_run it only
reports).

Usage (TERRA f025864e on PYTHONPATH; the runbook's line passes the env file's values):
    python metatoken_cellsets.py --registry metatoken_testbeds/registry.yaml --mi_root $MI_ROOT \
        --cell_sets xhs1022 h2 town [cervilla] --manifest_file_path $ARTIFACT_FOLDER_PATH/manifest.tsv \
        --corpus_dataset_path $CORPUS_DATASET_PATH --subset_split_file_path $SUBSET_SPLIT_FILE_PATH \
        --composition_file_path $COMPOSITION_FILE_PATH [--silver_folder_path <default: the runs' raw data folder>] \
        [--cervilla_dataset_path ... --cervilla_silver_folder_path ... --cervilla_sections_json ...] \
        [--modes_only] [--dry_run] [--overwrite]
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import logging
import os
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metatoken_modes as mm  # noqa: E402

logger = logging.getLogger('metatoken_cellsets')

# The registered selection key (spec section 3.6); KEY_SEED is registry selection.key_seed
KEY_SEED = 0
KEY_PERSON = b'terra-mtk-cells'
KEY_TEST_VECTORS = {'1000_batch0_0': 15538228964688331942, '1009_batch12_17': 17091275944649750019,
                    '1022_batch38_5': 6297170203581843338, '1022_batch0_123': 5795771312398867497}
SPLIT_RECORD_FORMAT = 'terra_metatoken_cellset_v1'
REGISTRY_FORMAT = 'terra_metatoken_registry_v1'
CELL_SET_ORDER = ('xhs1022', 'h2', 'town', 'cervilla')
RUNNABLE_STATUSES = ('registered', 'calibrated')
CORPUS_LABELS = ('niche_type', 'cell_type')
CERVILLA_LABELS = ('cell_class', 'niche_class')
CERVILLA_FLAGS = ('fov_edge', 'in_shared_area')
UNASSIGNED = 'Unassigned'
CORPUS_PLATFORM = 'xenium'
# Section table columns copied into rows.parquet per cell set (spec section 6.1), after 'role'
TABLE_COLUMNS = {'xhs1022': ('donor', 'state', 'disease', 'panel', 'tech_group', 'tech_batch'),
                 'h2': ('donor', 'timepoint', 'panel', 'match_token_section'),
                 'town': ('donor', 'state', 'panel', 'pair_id', 'swap_token_section'),
                 'cervilla': ('panel', 'platform', 'tumour', 'match_token_section')}
ROW_COLUMN_ORDER = ('source_row', 'cell_id', 'dataset', 'batch_id', 'section', 'spv_key', 'batch_value', 'role',
                    'niche_type', 'cell_type', 'cell_class', 'niche_class', 'donor', 'state', 'disease', 'timepoint',
                    'panel', 'platform', 'tumour', 'tech_group', 'tech_batch', 'pair_id', 'swap_token_section',
                    'match_token_section', 'fov_edge', 'in_shared_area', 'x_um', 'y_um', 'sel_key')
# Bytes per embedded cell and mode: two fp16 embeddings of 768 dimensions (the storage estimate of --dry_run)
EMBEDDING_BYTES_PER_CELL = 2 * 768 * 2
CORPUS_EVAL_CHECK_FILE = 'corpus_eval_check.json'
TOKENIZER_RECORD_FILE = 'terra_tokenizer_params.json'
# What to do about a built set that the current registry / section tables no longer give
OVERWRITE_HINT = 'rebuild it with --overwrite (EXTRA_ARGS=--overwrite for build_metatoken_cellsets.lsf)'
MODES_ONLY_HINT = 'rewrite its modes.json with --modes_only (EXTRA_ARGS=--modes_only for build_metatoken_cellsets.lsf)'


# ----------------------------------------------------------------------------------------------------- utilities

def selection_keys(cell_ids, seed: int = KEY_SEED) -> np.ndarray:
    """The registered selection key of each cell id (spec section 3.6): blake2b-64 of '<seed>:<cell id>' with the
    personalization b'terra-mtk-cells', little-endian, as uint64. Independent of row order and of the other cells, so
    the same cells are selected after any rebuild; sort it as uint64 (never through an int64 view: keys >= 2**63)."""
    data = b''.join(hashlib.blake2b(f'{int(seed)}:{c}'.encode('utf-8'), digest_size=8, person=KEY_PERSON).digest()
                    for c in cell_ids)
    return np.frombuffer(data, dtype='<u8').astype(np.uint64)


def file_sha256(path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            digest.update(block)
    return digest.hexdigest()


def file_md5(path, chunk: int = 1 << 24) -> str:
    digest = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            digest.update(block)
    return digest.hexdigest()


def sha256_lines(lines) -> str:
    """sha256 of '\\n'-joined strings (cell_ids_sha256, as eval_utils.selection_summary)."""
    return hashlib.sha256('\n'.join(map(str, lines)).encode('utf-8')).hexdigest()


def write_json_atomic(path: Path, obj):
    """JSON written under a temporary name and renamed (a reader sees the old or the new file, never a part)."""
    path = Path(path)
    tmp = path.with_name(f'.{path.name}.tmp-{os.getpid()}')
    try:
        tmp.write_text(json.dumps(obj, indent=1, default=str, sort_keys=False) + '\n')
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_parquet_atomic(frame: pd.DataFrame, path: Path):
    path = Path(path)
    tmp = path.with_name(f'.{path.name}.tmp-{os.getpid()}')
    try:
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def repro_commit() -> str:
    """The exported commit (REPRO_COMMIT at the export root, FARM_metatoken.md section 0), else the checkout's HEAD."""
    path = HERE.parents[1] / 'REPRO_COMMIT'
    if path.is_file():
        return path.read_text().strip()
    try:
        out = subprocess.run(['git', '-C', str(HERE), 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=20)
        return out.stdout.strip() + ' (checkout)' if out.returncode == 0 and out.stdout.strip() else ''
    except (OSError, subprocess.SubprocessError):
        return ''


def section_sort_key(section: str):
    head, _, batch = str(section).partition('_batch')
    try:
        return (0, int(head), int(batch), str(section))
    except ValueError:
        return (1, 0, 0, str(section))


class Refusal(Exception):
    """A check of the inputs failed: nothing (more) is written."""


def refusing(function, *args, **kwargs):
    """`function`'s result; its ValueError / KeyError (a check of the inputs, e.g. check_section_values or
    build_lookups) becomes a Refusal."""
    try:
        return function(*args, **kwargs)
    except (ValueError, KeyError) as error:
        raise Refusal(str(error)) from error


# ---------------------------------------------------------------------------------------- registry, tables, runs

def load_registry(path) -> dict:
    import yaml

    registry = yaml.safe_load(Path(path).read_text())
    if not isinstance(registry, dict) or registry.get('format') != REGISTRY_FORMAT:
        raise Refusal(f'{path} is not a {REGISTRY_FORMAT} registry.')
    return registry


def table_path(registry_path, registry: dict, cell_set: str) -> Path:
    spec = (registry.get('cell_sets') or {}).get(cell_set)
    if not spec:
        raise Refusal(f'The registry has no cell set {cell_set!r} '
                      f'(cell_sets: {sorted(registry.get("cell_sets") or {})}).')
    return Path(registry_path).resolve().parent / spec['sections_table']


def read_table(path) -> pd.DataFrame:
    """A section table (TSV, every column as text; embed_cap as int), indexed by section."""
    frame = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
    if 'section' not in frame or frame['section'].duplicated().any():
        raise Refusal(f'{path}: no section column, or a section listed twice.')
    for column in ('role', 'embed_cap', 'in_contrasts'):
        if column not in frame:
            raise Refusal(f'{path}: no {column} column (regenerate it with build_section_tables.py).')
    frame['embed_cap'] = frame['embed_cap'].replace('', '0').astype(int)
    return frame.set_index('section', drop=False)


def load_section_tables(registry_path, registry: dict, cell_sets) -> dict:
    return {s: read_table(table_path(registry_path, registry, s)) for s in cell_sets}


def dataset_names(registry_path) -> dict:
    """dataset_id -> dataset name (dataset_label_keys.tsv next to the registry)."""
    path = Path(registry_path).resolve().parent / 'dataset_label_keys.tsv'
    if not path.is_file():
        return {}
    frame = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    return dict(zip(frame['dataset_id'], frame['dataset_name']))


def read_manifests(paths) -> list:
    rows = []
    for path in paths:
        with open(path, newline='') as f:
            for row in csv.DictReader(f, delimiter='\t'):
                rows.append({**row, 'manifest_file_path': str(path)})
    return rows


def arm_of_variant(registry: dict) -> dict:
    return {variant: arm for arm, variant in (registry['runs']['arms'] or {}).items()}


def registered_runs(registry: dict, manifest_rows: list) -> list:
    """The registered runs: per arm (registry runs.arms) and seed (runs.seeds for A0 and A2, runs.base_seeds for A1)
    exactly one manifest row of the corpus source with that variant and seed 1000 x replicate. Raises Refusal."""
    runs, problems = [], []
    seeds = {'A0': registry['runs']['seeds'], 'A1': registry['runs'].get('base_seeds', registry['runs']['seeds']),
             'A2': registry['runs']['seeds']}
    for arm, variant in registry['runs']['arms'].items():
        for seed in seeds[arm]:
            hits = [r for r in manifest_rows if r.get('variant') == variant and r.get('source', 'corpus') == 'corpus'
                    and str(r.get('seed')) == str(seed)]
            if len(hits) != 1:
                problems.append(f'{variant} seed {seed}: {len(hits)} manifest rows')
                continue
            row = hits[0]
            if int(row['replicate']) * 1000 != int(seed):
                problems.append(f"{row['run_id']}: seed {seed} is not 1000 x replicate {row['replicate']}")
            runs.append({**row, 'arm': arm, 'seed': int(seed), 'replicate': int(row['replicate'])})
    if problems:
        raise Refusal('Manifest: ' + '; '.join(problems))
    return runs


def read_params(run_folder) -> dict:
    """The run's params.yaml as TERRA reads it (create_params_from_YAML_wandb_config, env variables expanded)."""
    from terra.utils.config import create_params_from_YAML_wandb_config

    path = Path(run_folder) / 'params.yaml'
    if not path.is_file():
        raise Refusal(f'{path} does not exist.')
    return create_params_from_YAML_wandb_config(str(path), logger)


def check_sets(cell_sets, registry) -> list:
    unknown = [s for s in cell_sets if s not in (registry.get('cell_sets') or {})]
    if unknown:
        raise Refusal(f'Unknown cell sets {unknown} (registry: {sorted(registry.get("cell_sets") or {})}).')
    return [s for s in CELL_SET_ORDER if s in cell_sets] + [s for s in cell_sets if s not in CELL_SET_ORDER]


def check_set_names(registry: dict) -> dict:
    """{cell set: check name} of the registry's checks (modes.<phase>.check: MONCHECK -> h2, IDCHECK -> town)."""
    out = {}
    for spec in (registry.get('modes') or {}).values():
        for name, cell_set in ((spec or {}).get('check') or {}).items():
            out[str(cell_set)] = str(name)
    return out


def target_sections(registry: dict, tables: dict, resolve: bool) -> dict:
    """{section: [uses]} of the token target sections of the sets in `tables`: the REF rows, the MATCH targets and
    the SWAP targets of the keep modes. Aliases are resolved with r1 (`resolve`), else left out."""
    targets = collections.defaultdict(list)
    for s in ((registry.get('r1') or {}).get('ref_list') or []):
        targets[str(s)].append('REF')
    for cell_set, table in tables.items():
        for column, kind in (('match_token_section', 'MATCH'), ('swap_token_section', 'SWAP')):
            if column not in table:
                continue
            for section, value in zip(table['section'], table[column]):
                if not value or table.loc[section, 'embed_cap'] <= 0:
                    continue
                try:
                    target = mm.resolve_token_section(value, registry)
                except ValueError:
                    if resolve:
                        raise
                    continue
                targets[target].append(f'{kind} {cell_set}')
    return dict(targets)


def table_values(cell_set: str, table: pd.DataFrame, registry: dict, section: str, resolve: bool = True) -> dict:
    """The section-table values that the rows of `section` are built from and that rows.parquet copies: role,
    embed_cap, the batch slot of a table with a batch_id column (Cervilla) and the set's TABLE_COLUMNS,
    match_token_section with its R1 alias resolved (as rows.parquet holds it; an alias that cannot be resolved yet is
    kept unless `resolve`)."""
    row = table.loc[section]
    values = {'role': str(row['role']), 'embed_cap': int(row['embed_cap'])}
    if 'batch_id' in row.index:
        values['batch_id'] = str(row['batch_id'])
    for column in TABLE_COLUMNS[cell_set]:
        value = str(row[column]) if column in row.index else ''
        if column == 'match_token_section' and value:
            try:
                value = mm.resolve_token_section(value, registry)
            except ValueError:
                if resolve:
                    raise
        values[column] = value
    return values


def selection_spec(registry: dict, cell_set: str) -> dict:
    """The registry settings that shape a set's selection (recorded in split.pkl.json selection): the key seed, the
    quota label, the eligibility columns, the excluded cells and the index-row rule."""
    spec = registry['cell_sets'][cell_set]
    return {'key_seed': int((registry.get('selection') or {}).get('key_seed', KEY_SEED)),
            'quota_label': spec['quota_label'], 'eligibility': list(spec.get('eligibility') or []),
            'exclude': dict(spec.get('exclude') or {}), 'drop_index_rows': bool(spec.get('drop_index_rows'))}


def stale_set_problems(record: dict, cell_set: str, table: pd.DataFrame, registry: dict) -> list:
    """Why a built set (its split.pkl.json) is not the set that the current section table and registry give, e.g.
    after an R1 amendment: other embedded sections, other table values of a section (role, embed_cap, a column that
    rows.parquet copies, a resolved match_token_section) or other selection settings. [] if it is current; otherwise
    the rows would change and the set must be rebuilt (--overwrite)."""
    if record.get('format') != SPLIT_RECORD_FORMAT or record.get('cell_set') != cell_set:
        return ['the record is of another format or cell set']
    problems, changed = [], []
    built = record.get('sections') or {}
    sections = [s for s in table['section'] if table.loc[s, 'embed_cap'] > 0]
    if set(sections) != set(built):
        problems.append(f'embedded sections {sorted(set(sections) ^ set(built), key=section_sort_key)} differ')
    for section in sorted(set(sections) & set(built), key=section_sort_key):
        recorded = built[section].get('table_values')
        try:
            now = table_values(cell_set, table, registry, section)
        except ValueError as error:
            problems.append(f'{section}: {error}')
            continue
        if recorded is None:
            problems.append(f'{section}: the record holds no table values (an older builder)')
        elif recorded != now:
            keys = sorted(k for k in set(now) | set(recorded) if now.get(k) != recorded.get(k))
            changed.append(f"{section} {', '.join(f'{k} {recorded.get(k)!r} -> {now.get(k)!r}' for k in keys)}")
    if changed:
        problems.append('section table values changed: ' + '; '.join(changed))
    selection = record.get('selection') or {}
    for key, value in selection_spec(registry, cell_set).items():
        if selection.get(key) != value:
            problems.append(f'selection {key} {selection.get(key)!r} -> {value!r}')
    return problems


# ------------------------------------------------------------------------------------------- rows of the datasets

def rows_of_sections(dataset, id_sets: list) -> list:
    """For each set of batch ids, the rows (ascending int64) of `dataset` (as loaded from disk, no indices mapping)
    whose cell id has that batch id, with the rule and code prepare_dataset applies to data.test_batch_ids
    (terra.datasets.utils: '<a>_<b>' of '<a>_<b>_...', exact match; one pass over the Arrow cell ids for all sets, else
    numpy)."""
    from terra.datasets.utils import _batch_id_masks, _batch_ids_from_cell_ids

    if getattr(dataset, '_indices', None) is not None:
        raise ValueError('give the dataset as loaded from disk (no indices mapping)')
    masks = _batch_id_masks(dataset, [set(ids) for ids in id_sets])
    if masks is None:
        batch_ids = _batch_ids_from_cell_ids(np.asarray(dataset['cell_id'], dtype='U'))
        masks = [np.isin(batch_ids, np.asarray(sorted(ids), dtype=batch_ids.dtype)) if ids
                 else np.zeros(len(dataset), dtype=bool) for ids in id_sets]
    return [np.flatnonzero(mask).astype(np.int64) for mask in masks]


def read_rows(dataset, rows: np.ndarray) -> pd.DataFrame:
    """cell_id, batch_id (TERRA's rule) and batch_value of the given rows of a dataset with special-token columns."""
    from terra.datasets.utils import _batch_ids_from_cell_ids

    if 'batch_value' not in dataset.column_names:
        raise Refusal('The dataset has no batch_value column (tokenized without special tokens).')
    table = dataset.select(rows).select_columns(['cell_id', 'batch_value']).with_format('arrow')[:]
    cell_ids = np.asarray(table.column('cell_id').to_pylist(), dtype=object)
    raw = table.column('batch_value').to_pylist()
    if any(not isinstance(v, list) or len(v) != 1 for v in raw):
        raise Refusal('batch_value holds rows with other than one value.')
    batch_ids = (_batch_ids_from_cell_ids(cell_ids.astype('U')).astype(object) if len(cell_ids)
                 else np.asarray([], dtype=object))
    return pd.DataFrame({'source_row': rows.astype(np.int64), 'cell_id': cell_ids.astype(str),
                         'batch_id': batch_ids.astype(str), 'batch_value': np.asarray([v[0] for v in raw],
                                                                                       dtype=np.int32)})


def read_index_rows(subset_split_path, corpus):
    """Corpus rows of the 0.1 % training subset (SUBSET_SPLIT_FILE_PATH: TERRA's save_precomputed_split of the
    subset rows, ascending) and its record, read with TERRA's identity check against the corpus."""
    from terra.datasets.utils import _read_precomputed_split

    indices, record = _read_precomputed_split(str(subset_split_path), corpus, as_arrays=True)
    if record is None:
        raise Refusal(f'{subset_split_path} is a bare list: no identity record to check it against the corpus.')
    if len(indices) and isinstance(indices[0], (list, np.ndarray)):
        raise Refusal(f'{subset_split_path} holds one list per epoch, not the subset rows.')
    return np.asarray(indices, dtype=np.int64), record


def read_composition(path) -> pd.DataFrame:
    """The subset's composition table (a comment line, then section, N_parent, n, ...), indexed by section."""
    frame = pd.read_csv(path, sep='\t', skiprows=1, quoting=3, dtype=str, keep_default_na=False)
    for column in ('section', 'n'):
        if column not in frame:
            raise Refusal(f'{path}: no {column} column.')
    frame['n'] = frame['n'].astype(int)
    return frame.set_index('section', drop=False)


# ------------------------------------------------------------------------------------------------------- silver

def _read_elem():
    try:
        from anndata.io import read_elem
    except ImportError:  # anndata < 0.11
        from anndata.experimental import read_elem
    return read_elem


def silver_uns(path) -> dict:
    import h5py

    read_elem = _read_elem()
    out = {}
    with h5py.File(path, 'r') as f:
        for key in ('dataset_id', 'batch', 'section', 'platform'):
            if 'uns' in f and key in f['uns']:
                value = read_elem(f['uns'][key])
                value = value.item() if hasattr(value, 'item') else value
                out[key] = value.decode() if isinstance(value, bytes) else str(value)
    return out


def silver_index(folder, dataset_ids) -> dict:
    """(dataset_id, batch) -> [real paths] of the .h5ad files under `folder` (links followed, copies deduplicated by
    real path) of the given dataset ids. A file is opened (its uns read) only in folders whose last path part, up to
    its first '-', contains one of the ids (TERRA's collect_adata_from_folder rule)."""
    index, seen = collections.defaultdict(list), set()
    ids = [str(i) for i in dataset_ids]
    for subdir, _, files in os.walk(str(folder), followlinks=True):
        name = Path(subdir).name.split('-')[0]
        if ids and not any(i in name for i in ids):
            continue
        for file in sorted(files):
            if not file.endswith('.h5ad'):
                continue
            real = os.path.realpath(os.path.join(subdir, file))
            if real in seen:
                continue
            seen.add(real)
            uns = silver_uns(real)
            if 'dataset_id' in uns and 'batch' in uns:
                index[(uns['dataset_id'], uns['batch'])].append(real)
    return dict(index)


def read_silver(path, columns, obsm_keys=('spatial',)) -> dict:
    """obs (cell_id and `columns` if present) and obsm arrays of an h5ad file, read with h5py (no matrix)."""
    import h5py

    read_elem = _read_elem()
    with h5py.File(path, 'r') as f:
        obs = f['obs']
        index = np.asarray(read_elem(obs[obs.attrs.get('_index', '_index')])).astype(str)
        data = {}
        for column in ('cell_id',) + tuple(columns):
            if column in obs:
                data[column] = read_elem(obs[column])
        frame = pd.DataFrame(data, index=pd.Index(index))
        if 'cell_id' not in frame:
            frame['cell_id'] = index
        frame['cell_id'] = frame['cell_id'].astype(str)
        arrays = {key: np.asarray(read_elem(f['obsm'][key])) for key in obsm_keys if 'obsm' in f and key in f['obsm']}
    return {'obs': frame, 'obsm': arrays}


def label_values(series, unassigned=None) -> np.ndarray:
    """A label column as object values with None for missing, '' and the unassigned label."""
    values = pd.Series(series).astype(object).where(pd.Series(series).notna(), None).to_numpy(dtype=object)
    return np.asarray([None if v is None or (isinstance(v, float) and np.isnan(v)) or str(v) == ''
                       or (unassigned is not None and str(v) == unassigned) else str(v) for v in values], dtype=object)


def silver_for_section(section, files, wanted_cell_ids, columns, obsm_keys, md5=False) -> tuple:
    """The silver obs of one section, indexed by cell_id (refuses several files with other cell ids and dataset
    cells missing from the silver file) and its record."""
    if not files:
        raise Refusal(f'{section}: no silver file.')
    tables = [read_silver(path, columns, obsm_keys) for path in sorted(files)]
    first = tables[0]['obs']['cell_id'].to_numpy()
    for path, table in zip(sorted(files)[1:], tables[1:]):
        if not np.array_equal(table['obs']['cell_id'].to_numpy(), first):
            raise Refusal(f'{section}: the silver files {sorted(files)} hold other cell ids.')
    table = tables[0]
    obs = table['obs']
    if obs['cell_id'].duplicated().any():
        raise Refusal(f'{section}: duplicate cell ids in {sorted(files)[0]}.')
    for key in obsm_keys:
        if key not in table['obsm'] or len(table['obsm'][key]) != len(obs):
            raise Refusal(f'{section}: no obsm[{key!r}] for every cell in {sorted(files)[0]}.')
    position = pd.Index(obs['cell_id'])
    missing = np.setdiff1d(np.asarray(wanted_cell_ids, dtype=str), position.to_numpy(dtype=str))
    if len(missing):
        raise Refusal(f'{section}: {len(missing)} dataset cells are not in the silver file {sorted(files)[0]} '
                      f'(e.g. {list(missing[:3])}).')
    path = sorted(files)[0]
    stat = os.stat(path)
    record = {'silver_file': path, 'silver_size': int(stat.st_size), 'silver_mtime': int(stat.st_mtime),
              'silver_md5': file_md5(path) if md5 else None, 'silver_copies': len(files),
              'n_silver_cells': int(len(obs)), 'n_silver_cells_without_row': int(len(obs) - len(
                  np.intersect1d(position.to_numpy(dtype=str), np.asarray(wanted_cell_ids, dtype=str))))}
    return obs.set_index('cell_id', drop=False), table['obsm'], record


# ----------------------------------------------------------------------------------------------------- selection

def select_smallest_keys(frame: pd.DataFrame, caps: dict, group_cols) -> np.ndarray:
    """Boolean mask: per group of `group_cols` (section first), the caps[section] rows with the smallest uint64
    `sel_key`."""
    keep = np.zeros(len(frame), dtype=bool)
    if not len(frame):
        return keep
    positions = np.arange(len(frame))
    for group, part in frame.assign(_position=positions).groupby(list(group_cols), sort=False, observed=True,
                                                                  dropna=False):
        section = group[0] if isinstance(group, tuple) else group
        cap = int(caps[section])
        order = np.argsort(part['sel_key'].to_numpy(dtype=np.uint64), kind='stable')
        keep[part['_position'].to_numpy()[order[:cap]]] = True
    return keep


def check_split_rows(rows: pd.DataFrame, n: int) -> pd.DataFrame:
    """The n rows with the smallest selection keys (uint64 order), in ascending source_row (the check rows)."""
    order = np.argsort(rows['sel_key'].to_numpy(dtype=np.uint64), kind='stable')[:int(n)]
    return rows.iloc[np.sort(order)].reset_index(drop=True)


# ------------------------------------------------------------------------------------------------------ building

def build_set_frame(cell_set: str, kind: str, base: pd.DataFrame, table: pd.DataFrame, silver: dict,
                    registry: dict, names: dict, dataset_name: str, resolve: bool) -> pd.DataFrame:
    """rows.parquet columns (spec 6.1) of every dataset row of the set (before the selection): the dataset's rows
    joined with the silver obs (by cell_id, per section) and the section table (by section)."""
    parts = []
    for section, part in base.groupby('section', sort=False):
        obs = silver[section]['obs'].loc[part['cell_id'].to_numpy()]
        # Positions of the cells in the silver file (its obsm rows)
        positions = silver[section]['position'].loc[part['cell_id'].to_numpy()].to_numpy(dtype=np.int64)
        values = table_values(cell_set, table, registry, section, resolve)
        frame = part.copy()
        frame['dataset'] = (dataset_name if kind == 'cervilla'
                            else names.get(str(part['batch_id'].iloc[0]).split('_')[0], ''))
        frame['role'] = values['role']
        for column in TABLE_COLUMNS[cell_set]:
            frame[column] = values[column]
        if kind == 'cervilla':
            for column in CERVILLA_LABELS:
                frame[column] = label_values(obs[column].to_numpy() if column in obs else [None] * len(obs),
                                             UNASSIGNED)
            for column in CERVILLA_FLAGS:
                if column not in obs:
                    raise Refusal(f'{section}: the Cervilla silver file has no obs {column}.')
                frame[column] = obs[column].to_numpy(dtype=bool)
            xy = silver[section]['obsm']['spatial_um'][positions]
        else:
            for column in CORPUS_LABELS:
                frame[column] = label_values(obs[column].to_numpy() if column in obs else [None] * len(obs))
            frame['platform'] = CORPUS_PLATFORM
            for column in CERVILLA_FLAGS:
                frame[column] = False
            xy = silver[section]['obsm']['spatial'][positions]
        xy = np.asarray(xy, dtype=np.float64)
        frame['x_um'], frame['y_um'] = xy[:, 0], xy[:, 1]
        frame['_stub_spatial_row'] = positions
        parts.append(frame)
    frame = pd.concat(parts, ignore_index=True) if parts else base.iloc[:0].copy()
    frame['spv_key'] = 'spv_' + frame['batch_id'].astype(str)
    frame['sel_key'] = selection_keys(frame['cell_id'].tolist(), registry.get('selection', {}).get('key_seed',
                                                                                                  KEY_SEED))
    return frame.sort_values('source_row', kind='stable').reset_index(drop=True)


def ordered_columns(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [c for c in ROW_COLUMN_ORDER if c in frame.columns]
    out = frame[columns].copy()
    out['source_row'] = out['source_row'].astype(np.int64)
    out['batch_value'] = out['batch_value'].astype(np.int32)
    out['sel_key'] = out['sel_key'].astype(np.uint64)
    for column in CERVILLA_FLAGS:
        out[column] = out[column].astype(bool)
    for column in ('x_um', 'y_um'):
        out[column] = out[column].astype(np.float64)
    return out


def caps_by_role(table: pd.DataFrame) -> dict:
    out = {}
    for role, part in table.groupby('role'):
        caps = sorted(set(int(c) for c in part['embed_cap']))
        out[str(role)] = caps[0] if len(caps) == 1 else caps
    return out


def write_meta_stub(folder: Path, cell_set: str, cell_ids, spatial: np.ndarray):
    """meta/<set>-meta/<set>.h5ad: obs cell_id and obsm spatial, no genes (infer()'s metadata after inference)."""
    import anndata as ad

    stub = folder / 'meta' / f'{cell_set}-meta'
    stub.mkdir(parents=True, exist_ok=True)
    path = stub / f'{cell_set}.h5ad'
    tmp = stub / f'.{cell_set}.h5ad.tmp-{os.getpid()}'
    cell_ids = np.asarray(cell_ids, dtype=str)
    ad.AnnData(obs=pd.DataFrame({'cell_id': cell_ids}, index=cell_ids),
               obsm={'spatial': np.asarray(spatial, dtype=np.float64)}).write_h5ad(tmp)
    os.replace(tmp, path)
    return path


def write_split(dataset, source_rows, path: Path):
    from terra.datasets.utils import save_precomputed_split

    tmp = path.with_name(f'.{path.name}.tmp-{os.getpid()}')
    try:
        save_precomputed_split(dataset, [int(r) for r in source_rows], str(tmp))
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def modes_json_bytes(cell_set: str, modes: dict, registry_path, rows_sha256: str, token_dict_sha256: str) -> bytes:
    """modes.json (format terra_metatoken_modes_v1): the set's keep-mode lookups under 'modes' ({name: {kind, lookup,
    sha256}}), with the rows and dictionary they were derived from. Its bytes change only when a lookup (or the rows)
    changes, not with other registry edits (R2), so --modes_only and the embeddings compare lookups."""
    document = {'format': mm.MODES_FORMAT, 'cell_set': cell_set, 'rows_sha256': rows_sha256,
                'token_dictionary_sha256': token_dict_sha256, 'modes': mm.modes_document(modes)}
    return (json.dumps(document, indent=1, sort_keys=True) + '\n').encode('utf-8')


def write_bytes_atomic(path: Path, data: bytes):
    tmp = path.with_name(f'.{path.name}.tmp-{os.getpid()}')
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def embeddings_with_other_modes(mi_root: Path, cell_set: str, modes_sha256: str) -> list:
    """Keep-mode embeddings of the set (record.json of any run) made with another modes.json."""
    found = []
    for record_path in sorted((Path(mi_root) / 'embeddings').glob(f'*/{cell_set}/*/record.json')):
        try:
            record = json.loads(record_path.read_text())
        except (OSError, ValueError):
            continue
        if (record.get('mode') or {}).get('kind') in mm.KEEP_MODE_KINDS and (
                (record.get('code') or {}).get('modes_json_sha256') != modes_sha256):
            found.append(str(record_path))
    return found


def mode_count(registry: dict, cell_set: str, runs: list) -> int:
    """Embeddings of the set over the registered runs and both phases (REF counted as 3 before R1)."""
    total = 0
    for run in runs:
        for phase in ('1a', '1b'):
            spec = ((registry.get('modes') or {}).get(phase) or {}).get(run['arm']) or {}
            for name in list(spec.get('all') or []) + list(spec.get(cell_set) or []):
                total += len((registry.get('r1') or {}).get('ref_list') or [None] * 3) if name == 'REF' else 1
    return total


# ---------------------------------------------------------------------------------------------------------- main

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--registry', required=True, help='metatoken_testbeds/registry.yaml')
    parser.add_argument('--mi_root', required=True, help='Output root (MI_ROOT of metatoken_integration.env).')
    parser.add_argument('--cell_sets', nargs='+', required=True, help='Cell sets of the registry to build.')
    parser.add_argument('--manifest_file_path', action='append', required=True,
                        help='Campaign manifest.tsv; give it again for each further manifest (Phase-2 seeds).')
    parser.add_argument('--corpus_dataset_path', required=True,
                        help="The tokenized corpus (must be the runs' data.tokenized_data_folder_path).")
    parser.add_argument('--subset_split_file_path', required=True,
                        help='The 0.1 %% training subset split (SUBSET_SPLIT_FILE_PATH): index rows.')
    parser.add_argument('--composition_file_path', required=True, help="The subset's composition table.")
    parser.add_argument('--silver_folder_path', default=None,
                        help="Silver folder of the corpus sections (default: the runs' data.raw_data_folder_path).")
    parser.add_argument('--cervilla_dataset_path', default=None, help='Cervilla dataset (cervilla set only).')
    parser.add_argument('--cervilla_silver_folder_path', default=None, help='Its silver folder.')
    parser.add_argument('--cervilla_sections_json', default=None,
                        help='cervilla_xc_3p_sections.json of the Cervilla prep (shared_area_applied, alignment_qc).')
    parser.add_argument('--modes_only', action='store_true',
                        help='Rewrite modes.json of existing sets (after an R1 amendment of REF / MATCH that leaves '
                             'the rows unchanged), then their split.pkl.json.')
    parser.add_argument('--dry_run', action='store_true',
                        help='Write nothing: print the counts and the storage estimate (any registry status); with '
                             '--modes_only, what it would rewrite.')
    parser.add_argument('--overwrite', action='store_true',
                        help='Rebuild sets that exist already (needed after an R1 amendment that changes the rows).')
    return parser.parse_args(argv)


def load_token_dictionary(path) -> dict:
    import pickle

    with open(path, 'rb') as f:
        return pickle.load(f)


def derived_modes(folder: Path, record: dict, cell_set: str, registry_path, registry: dict, tables: dict) -> tuple:
    """The keep-mode lookups of a built set re-derived from its rows and the current registry and tables: (modes,
    the modes.json bytes they give). Refuses a rows.parquet or token dictionary other than the record's."""
    rows_path = folder / 'rows.parquet'
    rows_sha256 = (record.get('totals') or {}).get('rows_sha256')
    if not rows_path.is_file() or file_sha256(rows_path) != rows_sha256:
        raise Refusal(f'{cell_set}: rows.parquet is not the one its record names.')
    dictionary = record.get('token_dictionary') or {}
    if not dictionary.get('path') or not Path(dictionary['path']).is_file() or file_sha256(
            dictionary['path']) != dictionary.get('sha256'):
        raise Refusal(f"{cell_set}: the token dictionary {dictionary.get('path')} changed since the set was built.")
    modes = refusing(mm.build_lookups, pd.read_parquet(rows_path), tables, registry,
                     load_token_dictionary(dictionary['path']), cell_set)
    return modes, modes_json_bytes(cell_set, modes, registry_path, rows_sha256, dictionary['sha256'])


def built_set_problems(folder: Path, cell_set: str, registry_path, registry: dict, tables: dict) -> tuple:
    """(problems, what to do) of an existing set against the current registry and section tables: its rows, the
    table values and selection they were built from (stale_set_problems; rebuild with --overwrite), then modes.json
    and its sha256 in the record against the lookups the registry gives (rewrite with --modes_only)."""
    record = json.loads((folder / 'split.pkl.json').read_text())
    stale = stale_set_problems(record, cell_set, tables[cell_set], registry)
    if stale:
        return stale, OVERWRITE_HINT
    try:
        _, data = derived_modes(folder, record, cell_set, registry_path, registry, tables)
    except Refusal as error:
        return [str(error)], OVERWRITE_HINT
    current = (folder / 'modes.json').read_bytes() if (folder / 'modes.json').is_file() else None
    if current != data or record.get('modes_json_sha256') != hashlib.sha256(data).hexdigest():
        return ['modes.json (or its sha256 in the record) is not the one the registry gives (REF / MATCH '
                'amended?)'], MODES_ONLY_HINT
    return [], ''


def modes_only(args, registry_path, registry, tables, cell_sets) -> int:
    """--modes_only: modes.json of built sets re-derived from the current registry and tables (after an R1
    amendment of REF / MATCH that leaves the rows unchanged), then split.pkl.json rewritten last with the new
    modes_json_sha256, the amended registry and the set's token targets. Refused if the amendment changes the rows
    (stale_set_problems, e.g. a resolved match_token_section), if a new token target was not value-checked at the
    build, or if keep-mode embeddings of the set used another modes.json. --dry_run reports and writes nothing."""
    mi_root = Path(args.mi_root)
    for cell_set in cell_sets:
        folder = mi_root / 'cellsets' / cell_set
        record_path = folder / 'split.pkl.json'
        if not record_path.is_file():
            raise Refusal(f'{cell_set}: no {record_path} (build the set first).')
        record = json.loads(record_path.read_text())
        stale = stale_set_problems(record, cell_set, tables[cell_set], registry)
        if stale:
            raise Refusal(f'{cell_set}: the amendment changes the rows, not only modes.json ({"; ".join(stale)}): '
                          f'{OVERWRITE_HINT}.')
        modes, data = derived_modes(folder, record, cell_set, registry_path, registry, tables)
        targets = target_sections(registry, {cell_set: tables[cell_set]}, True)
        checked = record.get('full_value_check') or {}
        unchecked = sorted(set(targets) - set(checked), key=section_sort_key)
        if unchecked:
            raise Refusal(f'{cell_set}: the token target sections {unchecked} were not value-checked when the set was '
                          f'built (check_section_values on all their rows): {OVERWRITE_HINT}.')
        sha = hashlib.sha256(data).hexdigest()
        current = (folder / 'modes.json').read_bytes() if (folder / 'modes.json').is_file() else None
        if current == data and record.get('modes_json_sha256') == sha:
            print(f'{cell_set}: modes.json unchanged ({", ".join(modes) or "no keep modes"}; sha256 {sha[:12]})')
            continue
        others = embeddings_with_other_modes(mi_root, cell_set, sha)
        if others:
            raise Refusal(f'{cell_set}: {len(others)} keep-mode embeddings used another modes.json (e.g. {others[0]}); '
                          'refusing to change it.')
        if args.dry_run:
            print(f'{cell_set}: would write modes.json ({", ".join(modes) or "no keep modes"}; sha256 {sha[:12]}) and '
                  'update split.pkl.json (dry run: nothing written)')
            continue
        write_bytes_atomic(folder / 'modes.json', data)
        table_file = table_path(registry_path, registry, cell_set)
        batch_ids = [entry['batch_id'] for entry in (record.get('sections') or {}).values()]
        update = {'updated': datetime.now().isoformat(timespec='seconds'), 'host': socket.gethostname(),
                  'repro_commit': repro_commit(), 'previous_modes_json_sha256': record.get('modes_json_sha256'),
                  'previous_registry_sha256': record.get('registry_sha256'),
                  'previous_registry_status': record.get('registry_status'),
                  'previous_sections_table_sha256': record.get('sections_table_sha256')}
        record.update({
            'registry_path': str(registry_path), 'registry_sha256': file_sha256(registry_path),
            'registry_status': registry.get('status'), 'sections_table': str(table_file),
            'sections_table_sha256': file_sha256(table_file), 'modes_json_sha256': sha,
            'full_value_check': {s: checked[s] for s in sorted(set(batch_ids) | set(targets), key=section_sort_key)
                                 if s in checked},
            'token_targets': {s: targets[s] for s in sorted(targets, key=section_sort_key)},
            'modes_only_updates': list(record.get('modes_only_updates') or []) + [update]})
        write_json_atomic(record_path, record)
        print(f'{cell_set}: wrote modes.json ({", ".join(modes) or "no keep modes"}; sha256 {sha[:12]}) and '
              'split.pkl.json')
    return 0


def build(args) -> int:
    t_start = time.time()
    registry_path = Path(args.registry).resolve()
    registry = load_registry(registry_path)
    status = registry.get('status')
    if not args.dry_run and status not in RUNNABLE_STATUSES:
        raise Refusal(f'The registry status is {status!r}: cell sets are built from a registered registry (R1); '
                      'use --dry_run before R1.')
    cell_sets = check_sets(args.cell_sets, registry)
    tables = load_section_tables(registry_path, registry, cell_sets)
    if args.modes_only:
        return modes_only(args, registry_path, registry, tables, cell_sets)
    resolve = not args.dry_run
    mi_root = Path(args.mi_root)
    todo = []
    for cell_set in cell_sets:
        folder = mi_root / 'cellsets' / cell_set
        if (folder / 'split.pkl.json').is_file() and not args.overwrite and not args.dry_run:
            # Kept only if the current registry and section table still give it (an R1 amendment may have changed it)
            problems, hint = built_set_problems(folder, cell_set, registry_path, registry, tables)
            if problems:
                raise Refusal(f'{cell_set}: the built set {folder} is not the one the current registry and section '
                              f'table give ({"; ".join(problems)}): {hint}.')
            print(f'{cell_set}: exists and is current ({folder}); kept (--overwrite rebuilds it).')
            continue
        todo.append(cell_set)
    if not todo:
        return 0

    # 1. Runs and dictionary
    import terra  # noqa: F401  (gtfparse configures logging on import)
    logging.basicConfig(format='%(asctime)s %(levelname)s %(name)s: %(message)s', level=logging.INFO, force=True)
    from datasets import load_from_disk

    runs = registered_runs(registry, read_manifests(args.manifest_file_path))
    params = {run['run_id']: read_params(run['run_folder_path']) for run in runs}
    # The top-level seed of each run's params.yaml is 1000 x replicate (generate_corpus_ablation_runs.py)
    wrong_seeds = [f"{run['run_id']} (params seed {params[run['run_id']].get('seed')!r}, expected {run['seed']})"
                   for run in runs if str(params[run['run_id']].get('seed')) != str(run['seed'])]
    if wrong_seeds:
        raise Refusal('Run seeds: ' + '; '.join(wrong_seeds))
    shared = {}
    for key in ('token_dict_folder_path', 'tokenized_data_folder_path', 'raw_data_folder_path'):
        values = {str(p['data'].get(key)) for p in params.values()}
        if len(values) != 1:
            raise Refusal(f'The runs differ in data.{key}: {sorted(values)}.')
        shared[key] = values.pop()
    corpus_path = str(args.corpus_dataset_path)
    if os.path.realpath(corpus_path) != os.path.realpath(shared['tokenized_data_folder_path']):
        raise Refusal(f"--corpus_dataset_path {corpus_path} is not the runs' tokenized_data_folder_path "
                      f"{shared['tokenized_data_folder_path']}.")
    token_dict_path = shared['token_dict_folder_path']
    token_dict_sha256 = file_sha256(token_dict_path)
    corpus_record_path = Path(corpus_path) / TOKENIZER_RECORD_FILE
    if not corpus_record_path.is_file():
        raise Refusal(f'{corpus_path} has no {TOKENIZER_RECORD_FILE}.')
    corpus_record = json.loads(corpus_record_path.read_text())
    if corpus_record.get('token_dictionary_sha256') != token_dict_sha256:
        raise Refusal(f"The runs' token dictionary {token_dict_path} (sha256 {token_dict_sha256[:12]}) is not the one "
                      f"the corpus was tokenized with ({str(corpus_record.get('token_dictionary_sha256'))[:12]}).")
    token_dict = load_token_dictionary(token_dict_path)
    subtract = mm.spv_subtract(token_dict)
    names = dataset_names(registry_path)
    print(f'{len(runs)} registered runs; token dictionary {token_dict_path} (sha256 {token_dict_sha256[:12]}, '
          f'subtract {subtract}); corpus {corpus_path}')

    corpus_sets = [s for s in todo if registry['cell_sets'][s]['dataset'] == 'corpus']
    cervilla_sets = [s for s in todo if registry['cell_sets'][s]['dataset'] == 'cervilla']
    unknown_kind = [s for s in todo if s not in corpus_sets + cervilla_sets]
    if unknown_kind:
        raise Refusal(f'Cell sets of an unknown dataset kind: {unknown_kind}.')
    if cervilla_sets and not (args.cervilla_dataset_path and args.cervilla_silver_folder_path
                              and args.cervilla_sections_json):
        raise Refusal('The cervilla set needs --cervilla_dataset_path, --cervilla_silver_folder_path and '
                      '--cervilla_sections_json.')
    set_sections = {s: [x for x in tables[s]['section'] if tables[s].loc[x, 'embed_cap'] > 0] for s in todo}
    targets = target_sections(registry, {s: tables[s] for s in todo}, resolve)

    # 2. Corpus rows: one pass for every corpus set and the token targets; the values of all their rows
    corpus = load_from_disk(corpus_path)
    t0 = time.time()
    id_sets = [set(set_sections[s]) for s in corpus_sets] + [set(targets)]
    found_rows = rows_of_sections(corpus, id_sets)
    print(f'Corpus rows of {sum(len(v) for v in id_sets)} sections found in {time.time() - t0:.0f} s')
    target_rows = found_rows[-1]
    full_value_check = {}
    checked = np.unique(np.concatenate(found_rows)) if found_rows else np.zeros(0, dtype=np.int64)
    if len(checked):
        full_value_check = refusing(mm.check_section_values, corpus.select(checked.tolist()), token_dict)
    missing_targets = sorted(set(targets) - set(full_value_check))
    if missing_targets:
        raise Refusal(f'Token target sections without corpus rows: {missing_targets}.')
    print(f'Stored batch values checked on {len(checked):,} rows of {len(full_value_check)} sections '
          f'(targets {len(targets)}, {len(target_rows):,} rows).')

    # 3. Index rows of the training subset
    index_rows, subset_record = read_index_rows(args.subset_split_file_path, corpus)
    composition = read_composition(args.composition_file_path)
    excluded = set(subset_record.get('excluded_batch_ids') or [])

    # 4. Silver of the corpus sets
    silver_folder = args.silver_folder_path or shared['raw_data_folder_path']
    corpus_needed = sorted({x for s in corpus_sets for x in set_sections[s]}, key=section_sort_key)
    index = silver_index(silver_folder, sorted({x.split('_')[0] for x in corpus_needed})) if corpus_needed else {}

    outcomes = []
    for cell_set, rows in zip(corpus_sets, found_rows[:-1]):
        outcomes.append(build_corpus_set(args, cell_set, registry_path, registry, tables[cell_set], corpus, rows,
                                         token_dict, token_dict_path, token_dict_sha256, subtract, names, index,
                                         index_rows, subset_record, composition, excluded, corpus_record_path,
                                         full_value_check, targets, runs, resolve))
    for cell_set in cervilla_sets:
        outcomes.append(build_cervilla_set(args, cell_set, registry_path, registry, tables[cell_set], corpus_path,
                                           token_dict, token_dict_path, token_dict_sha256, subtract,
                                           full_value_check, targets, runs, resolve))
    total = sum(o['n_rows'] for o in outcomes)
    storage = sum(o['storage_bytes'] for o in outcomes)
    print(f'\nTOTAL {total:,} cells in {len(outcomes)} cell sets; embeddings about {storage / 1e9:.1f} GB '
          f'({EMBEDDING_BYTES_PER_CELL:,} B per cell and mode); {time.time() - t_start:.0f} s'
          + (' (dry run: nothing written)' if args.dry_run else ''))
    return 0


def print_sections(cell_set: str, report: dict, quota: str):
    print(f'\n{cell_set}: {"section":<16} {"rows":>8} {"index":>6} {"eligible":>9} {"selected":>9}  '
          f'{quota} counts (selected)')
    for section, entry in report.items():
        counts = ', '.join(f'{k}:{v}' for k, v in sorted(entry['label_counts_selected'].items()))
        print(f"{'':<{len(cell_set) + 2}}{section:<16} {entry['n_rows_dataset']:>8,} "
              f"{entry['n_index_rows_dropped']:>6,} {entry['n_eligible']:>9,} {entry['n_selected']:>9,}  {counts}")


def select_set(cell_set: str, frame: pd.DataFrame, table: pd.DataFrame, registry: dict, exclude: dict) -> tuple:
    """The eligible cells (non-null quota label, not excluded) and the capped selection; returns the selected rows
    and the per-section counts."""
    spec = registry['cell_sets'][cell_set]
    quota = spec['quota_label']
    eligibility = list(spec.get('eligibility') or [])
    if quota not in frame:
        raise Refusal(f'{cell_set}: no quota label column {quota!r} in the joined rows.')
    eligible = frame[quota].notna().to_numpy()
    for column, value in (exclude or {}).items():
        eligible &= ~(frame[column].to_numpy() == value)
    candidates = frame[eligible]
    caps = {s: int(table.loc[s, 'embed_cap']) for s in candidates['section'].unique()}
    keep = select_smallest_keys(candidates, caps, ['section', quota] + eligibility)
    selected = candidates[keep]
    counts = {}
    for section in frame['section'].unique():
        sel = selected[selected['section'] == section]
        counts[section] = {'n_eligible': int((candidates['section'] == section).sum()),
                           'n_selected': int(len(sel)),
                           'label_counts_selected': {str(k): int(v) for k, v in
                                                     sel[quota].value_counts().sort_index().items()}}
    return selected.sort_values('source_row', kind='stable').reset_index(drop=True), counts, quota, eligibility


def finish_set(args, cell_set, kind, registry_path, registry, table, dataset, dataset_path, frame, selected,
               sections_report, quota, eligibility, token_dict, token_dict_path, token_dict_sha256, subtract,
               full_value_check, runs, resolve, extra_record, spatial_lookup):
    """Print the set, then (unless --dry_run) write its files and record."""
    extra_record = dict(extra_record)
    dataset_extra = extra_record.pop('dataset_extra', {})
    # The table values each section's rows are built from (stale_set_problems compares them after an amendment)
    for section in sections_report:
        sections_report[section]['table_values'] = table_values(cell_set, table, registry, section, resolve)
    print_sections(cell_set, sections_report, quota)
    n_modes = mode_count(registry, cell_set, runs)
    storage = int(len(selected)) * EMBEDDING_BYTES_PER_CELL * n_modes
    print(f'{cell_set}: {len(selected):,} cells of {len(frame):,} dataset rows; {n_modes} embeddings over the '
          f'registered runs -> about {storage / 1e9:.2f} GB')
    out = {'cell_set': cell_set, 'n_rows': int(len(selected)), 'storage_bytes': storage}
    if args.dry_run:
        return out
    if not len(selected):
        raise Refusal(f'{cell_set}: no cell selected.')
    rows = ordered_columns(selected)
    folder = Path(args.mi_root) / 'cellsets' / cell_set
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'split.pkl.json').unlink(missing_ok=True)
    modes = refusing(mm.build_lookups, rows, {cell_set: table}, registry, token_dict, cell_set)
    write_split(dataset, rows['source_row'].to_numpy(), folder / 'split.pkl')
    write_parquet_atomic(rows, folder / 'rows.parquet')
    rows_sha256 = file_sha256(folder / 'rows.parquet')
    stub = write_meta_stub(folder, cell_set, rows['cell_id'].to_numpy(), spatial_lookup(selected))
    check = None
    check_name = check_set_names(registry).get(cell_set)
    if check_name:
        n_check = min(int(registry['inference'].get('check_rows', 2048)), len(rows))
        check_rows = check_split_rows(rows, n_check)
        write_split(dataset, check_rows['source_row'].to_numpy(), folder / 'check_split.pkl')
        write_parquet_atomic(check_rows, folder / 'check_rows.parquet')
        check = {'check': check_name, 'n_rows': int(len(check_rows)),
                 'sha256': file_sha256(folder / 'check_split.pkl'),
                 'rows_sha256': file_sha256(folder / 'check_rows.parquet')}
    modes_bytes = modes_json_bytes(cell_set, modes, registry_path, rows_sha256, token_dict_sha256)
    # The value check of this set: its sections (Cervilla: their borrowed batch slots) and its own token targets
    batch_ids = [entry['batch_id'] for entry in sections_report.values()]
    own_targets = target_sections(registry, {cell_set: table}, resolve)
    others = embeddings_with_other_modes(Path(args.mi_root), cell_set, hashlib.sha256(modes_bytes).hexdigest())
    if others:
        logger.warning(f'{cell_set}: {len(others)} keep-mode embeddings were made with another modes.json; their '
                       'mode lookups differ now, so the embedding job redoes them.')
    write_bytes_atomic(folder / 'modes.json', modes_bytes)
    record = {
        'format': SPLIT_RECORD_FORMAT, 'cell_set': cell_set, 'created': datetime.now().isoformat(timespec='seconds'),
        'host': socket.gethostname(), 'repro_commit': repro_commit(), 'registry_path': str(registry_path),
        'registry_sha256': file_sha256(registry_path), 'registry_status': registry.get('status'),
        'sections_table': str(table_path(registry_path, registry, cell_set)),
        'sections_table_sha256': file_sha256(table_path(registry_path, registry, cell_set)),
        'dataset': {'kind': kind, 'path': str(dataset_path), 'n_rows': int(len(dataset)),
                    'record_sha256': file_sha256(Path(dataset_path) / TOKENIZER_RECORD_FILE), **dataset_extra},
        'token_dictionary': {'path': str(token_dict_path), 'sha256': token_dict_sha256, 'subtract': int(subtract),
                             'n_rows_table': mm.N_TABLE_ROWS},
        'selection': {**selection_spec(registry, cell_set), 'key_person': KEY_PERSON.decode(),
                      'caps_by_role': caps_by_role(table)},
        'sections': sections_report,
        'meta_stub': str(stub),
        'totals': {'n_rows': int(len(rows)),
                   'batch_counts': {str(k): int(v) for k, v in rows.groupby('section').size().items()},
                   'cell_ids_sha256': sha256_lines(rows['cell_id'].tolist()), 'rows_sha256': rows_sha256,
                   'split_sha256': file_sha256(folder / 'split.pkl'), 'check_split': check},
        'modes_json_sha256': hashlib.sha256(modes_bytes).hexdigest(),
        'full_value_check': {s: full_value_check[s] for s in sorted(
            set(batch_ids) | set(own_targets), key=section_sort_key) if s in full_value_check},
        'token_targets': {s: own_targets[s] for s in sorted(own_targets, key=section_sort_key)},
        **extra_record}
    write_json_atomic(folder / 'split.pkl.json', record)
    print(f'{cell_set}: wrote {folder} (rows sha256 {rows_sha256[:12]}, modes {list(modes) or "-"})')
    return out


def build_corpus_set(args, cell_set, registry_path, registry, table, corpus, rows, token_dict, token_dict_path,
                     token_dict_sha256, subtract, names, index, index_rows, subset_record, composition, excluded,
                     corpus_record_path, full_value_check, targets, runs, resolve):
    sections = [s for s in table['section'] if table.loc[s, 'embed_cap'] > 0]
    base = read_rows(corpus, rows)
    base['section'] = base['batch_id']
    found = set(base['section'])
    if found != set(sections):
        raise Refusal(f'{cell_set}: sections without corpus rows: {sorted(set(sections) - found)}.')
    unnamed = sorted({s.split('_')[0] for s in sections} - set(names))
    if unnamed:
        raise Refusal(f'{cell_set}: dataset ids {unnamed} are not in dataset_label_keys.tsv (dataset names).')
    in_index = np.isin(base['source_row'].to_numpy(), index_rows)
    drop_index = bool(registry['cell_sets'][cell_set].get('drop_index_rows'))
    report = {}
    for section in sorted(sections, key=section_sort_key):
        n_rows = int((base['section'] == section).sum())
        n_index = int(in_index[(base['section'] == section).to_numpy()].sum())
        if drop_index:
            expected = int(composition.loc[section, 'n']) if section in composition.index else 0
            if n_index != expected:
                raise Refusal(f'{cell_set}/{section}: {n_index} index rows in the corpus, the composition table '
                              f'gives {expected}.')
        elif n_index:
            raise Refusal(f'{cell_set}/{section}: {n_index} rows of a held-out set are index rows of the subset.')
        elif section not in excluded:
            raise Refusal(f"{cell_set}/{section}: not in the subset record's excluded_batch_ids.")
        report[section] = {'batch_id': section, 'spv_key': f'spv_{section}', 'stored_value': int(
            full_value_check[section]['value']), 'n_rows_dataset': n_rows, 'n_index_rows_dropped': n_index if
            drop_index else 0}
    base = base[~in_index] if drop_index else base
    silver = {}
    for section in sorted(sections, key=section_sort_key):
        dataset_id, batch = section.split('_', 1)
        files = index.get((dataset_id, batch), [])
        part = base[base['section'] == section]
        obs, obsm, silver_record = silver_for_section(section, files, part['cell_id'].to_numpy(),
                                                      CORPUS_LABELS, ('spatial',))
        silver[section] = {'obs': obs, 'obsm': obsm,
                           'position': pd.Series(np.arange(len(obs)), index=obs['cell_id'].to_numpy())}
        report[section].update(silver_record)
    frame = build_set_frame(cell_set, 'corpus', base, table, silver, registry, names, '', resolve)
    selected, counts, quota, eligibility = select_set(cell_set, frame, table, registry,
                                                      registry['cell_sets'][cell_set].get('exclude'))
    for section in report:
        report[section].update(counts.get(section, {'n_eligible': 0, 'n_selected': 0, 'label_counts_selected': {}}))

    def spatial(selected_rows):
        out = np.zeros((len(selected_rows), 2), dtype=np.float64)
        for section, positions in selected_rows.groupby('section').indices.items():
            out[positions] = silver[section]['obsm']['spatial'][
                selected_rows['_stub_spatial_row'].to_numpy()[positions]][:, :2]
        return out
    subset_info = {'subset_split': {'path': str(args.subset_split_file_path),
                                    'sha256': file_sha256(args.subset_split_file_path),
                                    'n_index_rows': int(len(index_rows)),
                                    'excluded_batch_ids': len(excluded)},
                   'composition': {'path': str(args.composition_file_path),
                                   'sha256': file_sha256(args.composition_file_path)}}
    return finish_set(args, cell_set, 'corpus', registry_path, registry, table, corpus, str(args.corpus_dataset_path),
                      frame, selected, report, quota, eligibility, token_dict, token_dict_path, token_dict_sha256,
                      subtract, full_value_check, runs, resolve, subset_info, spatial)


def build_cervilla_set(args, cell_set, registry_path, registry, table, corpus_path, token_dict, token_dict_path,
                       token_dict_sha256, subtract, corpus_value_check, targets, runs, resolve):
    from datasets import load_from_disk

    dataset_path = str(args.cervilla_dataset_path)
    if os.path.realpath(dataset_path) == os.path.realpath(corpus_path):
        raise Refusal(f'The Cervilla dataset {dataset_path} is the corpus.')
    check_path = Path(dataset_path) / CORPUS_EVAL_CHECK_FILE
    if not check_path.is_file():
        raise Refusal(f'{dataset_path} has no {CORPUS_EVAL_CHECK_FILE} (its corpus-layout check has not passed).')
    silver_files = sorted(str(p) for p in Path(args.cervilla_silver_folder_path).glob('*.h5ad'))
    if not silver_files:
        raise Refusal(f'No .h5ad file in {args.cervilla_silver_folder_path}.')
    sys.path.insert(0, str(HERE.parent / 'ablation' / 'ablation_pipeline'))
    from evaluate_ablation_run import input_file_problem
    problem = input_file_problem(dataset_path, silver_files)
    if problem is not None:
        raise Refusal(problem)
    sections_json = json.loads(Path(args.cervilla_sections_json).read_text())
    dataset = load_from_disk(dataset_path)
    sections = [s for s in table['section'] if table.loc[s, 'embed_cap'] > 0]
    if 'batch_id' not in table:
        raise Refusal(f'{cell_set}: the section table has no batch_id column.')
    slot_of = {s: str(table.loc[s, 'batch_id']) for s in sections}
    if len(set(slot_of.values())) != len(slot_of):
        raise Refusal(f'{cell_set}: two sections share a batch slot: {slot_of}.')
    rows = rows_of_sections(dataset, [set(slot_of.values())])[0]
    base = read_rows(dataset, rows)
    section_of = {v: k for k, v in slot_of.items()}
    base['section'] = base['batch_id'].map(section_of)
    if set(base['batch_id']) != set(slot_of.values()):
        raise Refusal(f'{cell_set}: batch slots without rows: {sorted(set(slot_of.values()) - set(base["batch_id"]))}.')
    value_check = refusing(mm.check_section_values, dataset.select(rows.tolist()), token_dict)
    by_slot = collections.defaultdict(list)
    for path in silver_files:
        uns = silver_uns(path)
        by_slot[f"{uns.get('dataset_id')}_{uns.get('batch')}"].append((path, uns))
    report, silver = {}, {}
    for section in sorted(sections, key=lambda s: slot_of[s]):
        slot = slot_of[section]
        hits = by_slot.get(slot, [])
        if any(uns.get('section') not in (None, section) for _, uns in hits):
            raise Refusal(f'{cell_set}/{slot}: the silver uns section is not {section}.')
        part = base[base['section'] == section]
        obs, obsm, silver_record = silver_for_section(section, [p for p, _ in hits], part['cell_id'].to_numpy(),
                                                      CERVILLA_LABELS + CERVILLA_FLAGS, ('spatial', 'spatial_um'),
                                                      md5=True)
        silver[section] = {'obs': obs, 'obsm': obsm,
                           'position': pd.Series(np.arange(len(obs)), index=obs['cell_id'].to_numpy())}
        report[section] = {'batch_id': slot, 'spv_key': f'spv_{slot}', 'stored_value': int(value_check[slot]['value']),
                           'n_rows_dataset': int(len(part)), 'n_index_rows_dropped': 0, **silver_record}
    frame = build_set_frame(cell_set, 'cervilla', base, table, silver, registry, {},
                            Path(args.cervilla_silver_folder_path).name, resolve)
    selected, counts, quota, eligibility = select_set(cell_set, frame, table, registry,
                                                      registry['cell_sets'][cell_set].get('exclude'))
    for section in report:
        report[section].update(counts.get(section, {'n_eligible': 0, 'n_selected': 0, 'label_counts_selected': {}}))

    def spatial(selected_rows):
        out = np.zeros((len(selected_rows), 2), dtype=np.float64)
        for section, positions in selected_rows.groupby('section').indices.items():
            out[positions] = silver[section]['obsm']['spatial'][
                selected_rows['_stub_spatial_row'].to_numpy()[positions]][:, :2]
        return out
    full_check = {**{s: v for s, v in corpus_value_check.items() if s in targets}, **value_check}
    extra = {'dataset_extra': {'corpus_eval_check_sha256': file_sha256(check_path), 'provenance_md5_ok': True},
             'subset_split': None, 'composition': None,
             'shared_area_applied': sections_json.get('shared_area_applied'),
             'alignment_qc': sections_json.get('alignment_qc'),
             'cervilla_sections_json': {'path': str(args.cervilla_sections_json),
                                        'sha256': file_sha256(args.cervilla_sections_json)}}
    return finish_set(args, cell_set, 'cervilla', registry_path, registry, table, dataset, dataset_path, frame,
                      selected, report, quota, eligibility, token_dict, token_dict_path, token_dict_sha256, subtract,
                      full_check, runs, resolve, extra, spatial)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        return build(args)
    except Refusal as error:
        print(f'REFUSED: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
