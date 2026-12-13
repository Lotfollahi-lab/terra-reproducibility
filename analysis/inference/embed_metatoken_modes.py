"""
Embedding job of the metatoken integration test (FARM_metatoken.md, sections 9 and 12): one run of the metatoken
arms (no_metatk / base / metatoken_dropout), every cell set of the registry that is built (MI_ROOT/cellsets/<set>/),
the modes of its arm in one phase (registry modes: 1a NONE for A0 and PAD for A1/A2; 1b the keep modes REF-<section>,
OWN, SWAP, MATCH of the token arms), with the eval TERRA f025864e on one pinned GPU (embed_metatoken_modes.lsf,
submitted by submit_metatoken_embeddings.sh).

Flow:
1. Refusals: the registry status (registered or calibrated) and its inference.gpu_model (set at R1, equal to
   --expected_gpu), the manifest row (one of the three variants, seed 1000 x replicate, a registered seed), TERRA
   (TERRA_COMMIT next to the export's src equals --expected_terra_commit and terra.__file__ lies inside the export)
   and the GPU (the normalized CUDA device name equals --expected_gpu).
2. The run's params.yaml (gt_type combined, count_encoding mlp, data.nz_spc, n_special_values 1448, the arm's special
   tokens and pad ratio; keep modes are refused for special_tokens []), its token dictionary (sha256 equal to the
   corpus record's and to each cell set's), training genes ('auto': eval_utils.resolve_eval_training_genes), the
   checkpoint (identity + sha256) and, for token runs, its trained special_value_embed rows.
3. Per cell set (xhs1022, h2, town, cervilla; sets without split.pkl.json are skipped): its record, rows and
   modes.json verified, and the set still the one the current section table and registry give (the per-section table
   values and selection settings it was built from; else rebuild it). Per mode: keep-mode lookups re-derived
   (metatoken_modes.build_lookups) and compared with modes.json, refused on an untrained target, an untrained OWN
   source or a trained held-out source; a complete mode (record.json present and matching the current inputs, spec
   6.4) is skipped.
4. Every set with work is set up before anything is written (a refusal leaves no output): the evaluation params
   (eval_params: the run's params with data.precomputed_test_split = the set's split, the metadata stub as raw data
   folder), for Cervilla the layout check (TERRA's _layout_mismatches) and eval_utils.check_eval_tokenization against
   the run's corpus, TERRA's prepare_dataset (never eval_utils.prepare_eval_dataset, which drops
   data.precomputed_test_split) and the stored values of the rows; then the free space (twice the expected output).
5. The check, on the check rows of a cell set (2,048 rows with the smallest keys): MONCHECK in phase 1a (h2: plain
   infer twice, then the monitored PAD / NONE call), IDCHECK in phase 1b (town: plain keep twice, then OWN with the
   identity hook). It passes if the hooked call equals the first plain call bit for bit when the two plain calls are
   equal, else if its largest difference is within theirs. A failure exits 3 and writes nothing; IDCHECK outputs are
   never written.
6. The job record job_<LSB_JOBID>.json (its MONCHECK / IDCHECK result under that name, status running), written as
   soon as the check has passed, so that every record.json, which names its job in lsf_job_id, has it even if the job
   stops part-way; rewritten after every mode (written, timings) and at the end (status complete, or failed with the
   error).
7. Per mode: one infer() inside metatoken_modes.metatoken_mode with the kwargs of the xhs1022 scoring (dataset_ids
   None, obs_cols [] with the stub), the hook record checked (cells n, calls ceil(n / 128), the expected histograms),
   and written: MI_ROOT/embeddings/<run_id>/<set>/<MODE>/{neighborhood_emb_layer_3,cell_emb_layer_3}.f16.npy,
   obs.parquet (a copy of rows.parquet), record.json (written last). A mode stopped part-way has no record.json and is
   embedded again by the next job.

--dry_run lists the incomplete (set, mode) pairs and exits 0, writing nothing (no GPU needed; TERRA is imported only
when a record exists to compare with). Exit codes: 0 done, 2 refused, 3 check failed.

Usage (TERRA f025864e first on PYTHONPATH, TERRA_SRC naming its src folder; the .lsf passes these):
    python embed_metatoken_modes.py --registry metatoken_testbeds/registry.yaml --mi_root $MI_ROOT \
        --manifest_file_path $ARTIFACT_FOLDER_PATH/manifest.tsv --run_id <run_id> --phase 1a|1b \
        [--cell_sets xhs1022 h2 town cervilla] --expected_gpu $GPU_MODEL \
        --expected_terra_commit $EXPECTED_TERRA_COMMIT [--overwrite] [--dry_run]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import logging
import math
import os
import shutil
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metatoken_cellsets as mc  # noqa: E402
import metatoken_modes as mm  # noqa: E402

logger = logging.getLogger('embed_metatoken_modes')

RECORD_FORMAT = 'terra_metatoken_embedding_v1'
JOB_RECORD_FORMAT = 'terra_metatoken_embedding_job_v1'
PHASES = ('1a', '1b')
EMBEDDINGS = ('neighborhood_emb', 'cell_emb')
EXIT_REFUSED = 2
EXIT_CHECK_FAILED = 3
# Keys of the run's data config that must not reach prepare_dataset / infer in an evaluation of a fixed row set
# (test_model_checkpoint.py 231-234 and 897-903 drop or reset the same ones)
DROPPED_DATA_KEYS = ('test_batch_ids', 'val_batch_ids', 'precomputed_epoch_n_nonzero_tokens',
                     'precomputed_epoch_splits', 'precomputed_n_nonzero_tokens', 'precomputed_test_n_nonzero_tokens')
# special_tokens and special_token_pad_ratio of the three variants (generate_corpus_ablation_runs.py, ablation_plan)
VARIANT_SETTINGS = {'no_metatk': ([], None), 'base': (['batch'], 0.0), 'metatoken_dropout': (['batch'], 0.5)}
# The training distribution of what each mode feeds the model (record mode.distribution)
DISTRIBUTION = {'NONE': 'IN', 'OWN': 'IN', 'REF': 'token-IN-pairing-OUT', 'SWAP': 'token-IN-pairing-OUT',
                'MATCH': 'token-IN-pairing-OUT'}
# Largest fp16 rounding error of a written embedding relative to its largest absolute value (fp16: 2**-11)
FP16_MAX_RELATIVE_ERROR = 1e-3
# Inference keys of a record that the completeness rule compares (training genes: the restriction, not the counts)
TRAINING_GENES_KEYS = ('choice', 'applied', 'list_sha256')
CODE_FILES = ('embed_metatoken_modes.py', 'metatoken_modes.py', 'metatoken_cellsets.py', 'eval_utils.py')
# Outside LSF (tests, interactive runs) the job id is 'local-<time>-<pid>': one job record per job, as LSB_JOBID gives


class CheckFailed(Exception):
    """MONCHECK / IDCHECK failed: nothing is written."""


# ----------------------------------------------------------------------------------------------------- helpers

def file_sha1(path) -> str:
    digest = hashlib.sha1()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def device_name() -> str:
    """Name of the CUDA device the job runs on ('cpu' without one)."""
    import torch
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'


def terra_export(expected_commit: str) -> dict:
    """The TERRA export in use: its src folder ($TERRA_SRC, else the parent of the terra package found on the path,
    without importing it), its TERRA_COMMIT and the package file. Refuses another commit or a package outside the
    export (e.g. the venv's install taking precedence over PYTHONPATH)."""
    spec = importlib.util.find_spec('terra')
    if spec is None or not spec.origin:
        raise mc.Refusal('TERRA is not importable (put the src folder of the f025864e export first on PYTHONPATH).')
    package_file = os.path.realpath(spec.origin)
    src = os.environ.get('TERRA_SRC') or str(Path(package_file).parent.parent)
    if not package_file.startswith(os.path.realpath(src) + os.sep):
        raise mc.Refusal(f"'import terra' resolves to {package_file}, not to the export {src}.")
    commit_path = Path(os.path.abspath(src)).parent / 'TERRA_COMMIT'
    commit = commit_path.read_text().strip() if commit_path.is_file() else ''
    if commit != expected_commit:
        raise mc.Refusal(f"{commit_path} gives {commit or 'nothing'!r}, expected {expected_commit} (the eval TERRA).")
    return {'path': package_file, 'src': os.path.abspath(src), 'commit': commit}


def read_params_plain(run_folder) -> dict:
    """params.yaml with environment variables expanded (the dry run: no TERRA import)."""
    import yaml

    def expand(value):
        if isinstance(value, dict):
            return {k: expand(v) for k, v in value.items()}
        if isinstance(value, list):
            return [expand(v) for v in value]
        return os.path.expandvars(value) if isinstance(value, str) else value
    path = Path(run_folder) / 'params.yaml'
    if not path.is_file():
        raise mc.Refusal(f'{path} does not exist.')
    return expand(yaml.safe_load(path.read_text()))


def check_params(params: dict, variant: str, run: dict, keep_modes: bool) -> list:
    """Problems of the run's params (spec 7.3 step 2)."""
    meta, data, mask = params.get('meta') or {}, params.get('data') or {}, params.get('mask') or {}
    problems = []
    if meta.get('gt_type') != 'combined':
        problems.append(f"meta.gt_type {meta.get('gt_type')!r} (expected 'combined')")
    if meta.get('count_encoding') != 'mlp':
        problems.append(f"meta.count_encoding {meta.get('count_encoding')!r} (expected 'mlp')")
    if data.get('nz_spc') is not True:
        problems.append(f"data.nz_spc {data.get('nz_spc')!r} (expected true)")
    if data.get('n_special_values') != mm.N_SPECIAL_VALUES:
        problems.append(f"data.n_special_values {data.get('n_special_values')!r} (expected {mm.N_SPECIAL_VALUES})")
    tokens, ratio = VARIANT_SETTINGS[variant]
    if list(meta.get('special_tokens') or []) != tokens:
        problems.append(f"meta.special_tokens {meta.get('special_tokens')!r} (expected {tokens})")
    if ratio is not None and abs(float(mask.get('special_token_pad_ratio') or 0.0) - ratio) > 1e-12:
        problems.append(f"mask.special_token_pad_ratio {mask.get('special_token_pad_ratio')!r} (expected {ratio})")
    if int(params.get('seed', -1)) != int(run['seed']):
        problems.append(f"seed {params.get('seed')!r} (expected {run['seed']})")
    if keep_modes and not tokens:
        problems.append('keep modes are refused for a run without metatokens (special_tokens [])')
    return problems


def eval_params(params: dict, read_checkpoint: str, batch_size: int, split_path, meta_folder,
                dataset_path=None) -> dict:
    """The run's params.yaml with the overrides of an evaluation of a fixed row set (a deep copy)."""
    params = copy.deepcopy(params)
    data = params['data']
    data['batch_size'] = int(batch_size)                       # test_model_checkpoint.py:193 (default 128)
    params['state']['read_checkpoint'] = read_checkpoint       # :195-196
    params['state']['load_checkpoint'] = True                  # :197-198
    for key in DROPPED_DATA_KEYS:
        data.pop(key, None)
    data['precomputed_split'] = False                          # :897 (the run's 0.1 % training split is not read)
    data['precomputed_test_split'] = str(split_path)           # TERRA datasets/utils.py:518-536 (early out)
    data['raw_data_folder_path'] = str(meta_folder).rstrip('/')  # metadata stub (cell_id + spatial), :265-266
    if dataset_path is not None:
        data['tokenized_data_folder_path'] = str(dataset_path)
    return params


def prepare_cell_set(params: dict, rows: pd.DataFrame):
    """TERRA's prepare_dataset on the fixed split (no scan of the corpus' cell ids) and the check that the selected
    rows are the rows table's cells, in its order. Returns the test dataset and its selection summary."""
    from terra.datasets import prepare_dataset

    t0 = time.time()
    train, val, test = prepare_dataset(copy.deepcopy(params))
    if train is not None or val is not None:
        raise mc.Refusal('prepare_dataset ignored data.precomputed_test_split (TERRA without it?)')
    cell_ids = test.select_columns(['cell_id']).with_format('arrow')[:].column('cell_id').to_pylist()
    if cell_ids != rows['cell_id'].astype(str).tolist():
        raise mc.Refusal('the split selects other cells (or another order) than the rows table')
    return test, {'n_cells': len(cell_ids), 'cell_ids_sha256': mc.sha256_lines(cell_ids),
                  'seconds_selection': round(time.time() - t0, 1)}


def infer_call(params: dict, test, run_folder, keep: bool, infer_kwargs: dict):
    """infer() with the kwargs of the xhs1022 scoring (test_model_checkpoint.py:369-381) and the stub metadata."""
    from terra.inference import infer

    return infer(copy.deepcopy(params), test, load_folder_path=str(run_folder), dataset_ids=None, obs_cols=[],
                 agg_type='avg', masked_tokens=None, agg_excluded_genes=None, cell_gene_ids=[],
                 neighborhood_gene_ids=[], keep_special_tokens=keep, **infer_kwargs)


def run_mode(params: dict, test, run_folder, mode: mm.Mode, n_special_tokens: int, infer_kwargs: dict):
    """One infer() call of `mode` inside metatoken_mode; returns the AnnData, the hook / load record, the seconds."""
    t0 = time.time()
    with mm.metatoken_mode(mode, mm.N_TABLE_ROWS, n_special_tokens) as state:
        adata = infer_call(params, test, run_folder, mode.keep, infer_kwargs)
    hook = state['hook']
    record = {'modules': state['modules'], 'loads': state['loads'], 'loaded_epoch': state['epoch'], **hook.record()}
    return adata, record, round(time.time() - t0, 1)


def embedding_matrix(adata, layer: int) -> np.ndarray:
    return np.concatenate([np.asarray(adata.obsm[f'{name}_layer_{layer}'], dtype=np.float32) for name in EMBEDDINGS],
                          axis=1)


def hook_problems(hook: dict, mode: mm.Mode, rows: pd.DataFrame, batch_size: int) -> list:
    """Why a hook record is not the expected output of `mode` on `rows` (cells n, calls ceil(n / batch size), the
    input and output histograms of metatoken_modes.expected_histograms, one model load)."""
    n = len(rows)
    expected_in, expected_out = mm.expected_histograms(mode, rows)
    problems = []
    if hook['loads'] != 1:
        problems.append(f"{hook['loads']} model loads")
    if hook['cells'] != n:
        problems.append(f"the hook saw {hook['cells']} cells, the rows are {n}")
    if hook['calls'] != math.ceil(n / batch_size):
        problems.append(f"{hook['calls']} hooked calls, expected {math.ceil(n / batch_size)}")
    if hook['input_histogram'] != expected_in:
        problems.append(f"input histogram {hook['input_histogram']} != {expected_in}")
    if hook['output_histogram'] != expected_out:
        problems.append(f"output histogram {hook['output_histogram']} != {expected_out}")
    return problems


def write_npy_atomic(path: Path, array: np.ndarray):
    tmp = path.with_name(f'.{path.stem}.tmp-{os.getpid()}.npy')
    try:
        np.save(tmp, array)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_mode(out_dir: Path, adata, rows: pd.DataFrame, rows_path: Path, rows_sha256: str, layer: int,
               record: dict) -> dict:
    """fp16 embeddings (rows in the rows table's order), obs.parquet (the bytes of rows.parquet) and record.json
    (written last, with inference.seconds_write: the fp16 checks and the writes before it)."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'record.json').unlink(missing_ok=True)
    if list(map(str, adata.obs_names)) != rows['cell_id'].astype(str).tolist():
        raise RuntimeError('infer() returned other cells or another order than the rows table')
    outputs = {}
    for name in EMBEDDINGS:
        x = np.asarray(adata.obsm[f'{name}_layer_{layer}'], dtype=np.float32)
        if x.shape[0] != len(rows) or not np.isfinite(x).all():
            raise RuntimeError(f'{name}: shape {x.shape} or non-finite values')
        half = x.astype(np.float16)
        if not np.isfinite(half).all():
            raise RuntimeError(f'{name}: values beyond float16')
        max_abs = float(np.abs(x).max()) if x.size else 0.0
        error = float(np.abs(half.astype(np.float32) - x).max()) if x.size else 0.0
        if error > FP16_MAX_RELATIVE_ERROR * max(max_abs, 1e-30):
            raise RuntimeError(f'{name}: fp16 error {error:.3g} above {FP16_MAX_RELATIVE_ERROR} x {max_abs:.3g}')
        path = out_dir / f'{name}_layer_{layer}.f16.npy'
        write_npy_atomic(path, half)
        outputs[path.name] = {'shape': list(half.shape), 'dtype': 'float16', 'sha256': mc.file_sha256(path),
                              'max_abs_fp32': max_abs, 'max_abs_fp16_error': error}
    obs_path = out_dir / 'obs.parquet'
    tmp = out_dir / f'.obs.parquet.tmp-{os.getpid()}'
    shutil.copyfile(rows_path, tmp)
    os.replace(tmp, obs_path)
    if mc.file_sha256(obs_path) != rows_sha256:
        raise RuntimeError('obs.parquet is not a copy of rows.parquet')
    outputs[obs_path.name] = {'n_rows': len(rows), 'sha256': rows_sha256}
    record = {'format': RECORD_FORMAT, **record, 'outputs': outputs}
    record['inference'] = {**record['inference'], 'seconds_write': round(time.time() - t0, 1)}
    mc.write_json_atomic(out_dir / 'record.json', record)
    return record


def lookup_core(lookup) -> list:
    return [{key: entry.get(key) for key in mm.LOOKUP_KEYS} for entry in (lookup or [])]


def incomplete_reason(record_path: Path, mode: mm.Mode, current: dict, lazy: dict) -> str:
    """'' if the (run, set, mode) is complete (record.json present, its outputs present and every compared input
    equal to the current one: checkpoint sha256, split and rows sha256, the mode lookup, the TERRA commit, the batch
    size, the training genes and the expected GPU), else why not. `lazy` computes the checkpoint sha256 and the
    training genes only when a record has to be compared."""
    if not record_path.is_file():
        return 'no record'
    try:
        record = json.loads(record_path.read_text())
    except (OSError, ValueError) as error:
        return f'unreadable record ({error})'
    out_dir = record_path.parent
    if record.get('format') != RECORD_FORMAT or not (record.get('hook') or {}).get('expected_output_ok'):
        return 'record of another format or without expected_output_ok'
    missing = [name for name in (record.get('outputs') or {}) if not (out_dir / name).is_file()]
    if missing or not record.get('outputs'):
        return f'outputs missing: {missing}'
    comparisons = [
        ('cell set split', (record.get('cell_set') or {}).get('split_sha256'), current['split_sha256']),
        ('cell set rows', (record.get('cell_set') or {}).get('rows_sha256'), current['rows_sha256']),
        ('mode', ((record.get('mode') or {}).get('name'), lookup_core((record.get('mode') or {}).get('lookup'))),
         (mode.name, mode.lookup_record())),
        ('TERRA commit', (record.get('terra') or {}).get('commit'), current['terra_commit']),
        ('batch size', (record.get('inference') or {}).get('batch_size'), current['batch_size']),
        ('expected GPU', mm.normalize_gpu_name((record.get('terra') or {}).get('expected_gpu')),
         mm.normalize_gpu_name(current['expected_gpu']))]
    for label, recorded, now in comparisons:
        if recorded != now:
            return f'{label} changed'
    if ((record.get('run') or {}).get('checkpoint') or {}).get('sha256') != lazy['checkpoint_sha256']():
        return 'checkpoint changed'
    genes = (record.get('inference') or {}).get('training_genes') or {}
    if {k: genes.get(k) for k in TRAINING_GENES_KEYS} != lazy['training_genes']():
        return 'training genes changed'
    return ''


class Lazy:
    """A value computed once, on first use."""

    def __init__(self, function):
        self.function, self.done, self.value = function, False, None

    def __call__(self):
        if not self.done:
            self.value, self.done = self.function(), True
        return self.value


def free_bytes(path: Path) -> int:
    path = Path(path)
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


# ------------------------------------------------------------------------------------------------- the cell sets

def load_cell_set(mi_root: Path, cell_set: str, table: pd.DataFrame, registry: dict, token_dict_sha256: str) -> dict:
    """A built cell set: its record (split.pkl.json), rows and modes.json, verified: rows, split and modes.json are
    the ones the record names, the token dictionary is the run's, and the set is still the one the current section
    table and registry give (metatoken_cellsets.stale_set_problems: embedded sections, the per-section table values
    the rows copy, the selection settings). None if not built."""
    folder = Path(mi_root) / 'cellsets' / cell_set
    record_path = folder / 'split.pkl.json'
    if not record_path.is_file():
        return None
    record = json.loads(record_path.read_text())
    problems = []
    rows_path, split_path, modes_path = folder / 'rows.parquet', folder / 'split.pkl', folder / 'modes.json'
    rows_sha256 = mc.file_sha256(rows_path) if rows_path.is_file() else None
    if rows_sha256 != (record.get('totals') or {}).get('rows_sha256'):
        problems.append('rows.parquet is not the one its record names')
    split_sha256 = mc.file_sha256(split_path) if split_path.is_file() else None
    if split_sha256 != (record.get('totals') or {}).get('split_sha256'):
        problems.append('split.pkl is not the one its record names')
    modes_sha256 = mc.file_sha256(modes_path) if modes_path.is_file() else None
    if modes_sha256 != record.get('modes_json_sha256'):
        problems.append('modes.json is not the one its record names (an unfinished --modes_only? run it again)')
    if (record.get('token_dictionary') or {}).get('sha256') != token_dict_sha256:
        problems.append("the set was built with another token dictionary than the run's")
    stale = mc.stale_set_problems(record, cell_set, table, registry)
    if stale:
        problems.append('the current registry and section table give another set ('
                        + '; '.join(stale) + f'): {mc.OVERWRITE_HINT}')
    if problems:
        raise mc.Refusal(f'{cell_set}: ' + '; '.join(problems))
    rows = pd.read_parquet(rows_path)
    return {'name': cell_set, 'folder': folder, 'record': record, 'rows': rows, 'rows_path': rows_path,
            'rows_sha256': rows_sha256, 'split_path': split_path, 'split_sha256': split_sha256,
            'modes_json': json.loads(modes_path.read_text()) if modes_sha256 else None,
            'modes_json_sha256': modes_sha256,
            'meta_folder': folder / 'meta', 'dataset_path': record['dataset']['path'],
            'kind': record['dataset']['kind']}


def set_modes(cell_set: dict, names: list, tables: dict, registry: dict, token_dict: dict, arm: str) -> list:
    """Mode objects of the set's mode names: NONE / PAD, and keep modes from the lookups re-derived from the rows,
    the tables and the registry, which must equal modes.json."""
    keep_names = [n for n in names if n.split('-', 1)[0] in mm.KEEP_MODE_KINDS]
    derived = {}
    if keep_names:
        derived = mc.refusing(mm.build_lookups, cell_set['rows'], tables, registry, token_dict, cell_set['name'])
        stored = (cell_set['modes_json'] or {}).get('modes') or {}
        for name in keep_names:
            if name not in derived:
                raise mc.Refusal(f"{cell_set['name']}: no lookup for {name}.")
            if name not in stored or stored[name].get('lookup') != derived[name].lookup_record():
                raise mc.Refusal(f"{cell_set['name']}: the lookup of {name} differs from modes.json (rebuild it with "
                                 'metatoken_cellsets.py --modes_only after an R1 amendment).')
    out = []
    for name in names:
        out.append(derived[name] if name in derived else mm.Mode(name, False))
    return out


# --------------------------------------------------------------------------------------------------------- main

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--registry', required=True, help='metatoken_testbeds/registry.yaml')
    parser.add_argument('--mi_root', required=True, help='MI_ROOT (cell sets in, embeddings out).')
    parser.add_argument('--manifest_file_path', action='append', required=True,
                        help='Campaign manifest.tsv; give it again for each further manifest (Phase-2 seeds).')
    parser.add_argument('--run_id', required=True, help='The run (manifest run_id = run folder name).')
    parser.add_argument('--phase', required=True, choices=PHASES, help='1a: NONE / PAD; 1b: the keep modes.')
    parser.add_argument('--cell_sets', nargs='+', default=list(mc.CELL_SET_ORDER),
                        help='Cell sets to embed (default: all four; sets that are not built are skipped).')
    parser.add_argument('--expected_gpu', required=True,
                        help='GPU_MODEL (as lshosts -gpu -w prints it; compared with the CUDA device name, '
                             'normalized).')
    parser.add_argument('--expected_terra_commit', required=True, help='Full sha of the eval TERRA (f025864e).')
    parser.add_argument('--overwrite', action='store_true', help='Embed complete modes again.')
    parser.add_argument('--dry_run', action='store_true',
                        help='List the incomplete (set, mode) pairs and exit 0, writing nothing.')
    return parser.parse_args(argv)


def run(args) -> int:
    t_job = time.time()
    registry_path = Path(args.registry).resolve()
    registry = mc.load_registry(registry_path)
    if registry.get('status') not in mc.RUNNABLE_STATUSES:
        raise mc.Refusal(f"The registry status is {registry.get('status')!r}: embeddings need a registered registry "
                         '(R1).')
    if args.expected_terra_commit != registry['inference']['terra_commit']:
        raise mc.Refusal(f"--expected_terra_commit {args.expected_terra_commit} is not the registry's "
                         f"{registry['inference']['terra_commit']}.")
    batch_size = int(registry['inference']['batch_size'])
    gpu_model = registry['inference'].get('gpu_model')
    if not gpu_model:
        raise mc.Refusal(f"The registry ({registry.get('status')}) has no inference.gpu_model: R1 (I-4) pins the GPU "
                         'model of every embedding job.')
    if mm.normalize_gpu_name(gpu_model) != mm.normalize_gpu_name(args.expected_gpu):
        raise mc.Refusal(f"--expected_gpu {args.expected_gpu} is not the registry's gpu_model {gpu_model}.")
    # The manifest row
    rows = [r for r in mc.read_manifests(args.manifest_file_path) if r.get('run_id') == args.run_id]
    if len(rows) != 1:
        raise mc.Refusal(f'{len(rows)} manifest rows with run_id {args.run_id}.')
    run_row = rows[0]
    variant = run_row.get('variant')
    if variant not in VARIANT_SETTINGS:
        raise mc.Refusal(f'{args.run_id}: variant {variant!r} is not one of {list(VARIANT_SETTINGS)}.')
    if run_row.get('source', 'corpus') != 'corpus':
        raise mc.Refusal(f"{args.run_id}: source {run_row.get('source')!r} (the test embeds the corpus runs only).")
    arm = mc.arm_of_variant(registry).get(variant)
    seed, replicate = int(run_row['seed']), int(run_row['replicate'])
    if seed != 1000 * replicate:
        raise mc.Refusal(f'{args.run_id}: seed {seed} is not 1000 x replicate {replicate}.')
    registered = registry['runs']['base_seeds'] if arm == 'A1' else registry['runs']['seeds']
    if seed not in [int(s) for s in registered]:
        raise mc.Refusal(f'{args.run_id}: seed {seed} is not a registered seed of {arm} ({registered}).')
    run = {**run_row, 'arm': arm, 'seed': seed, 'replicate': replicate}
    run_folder = Path(run_row['run_folder_path'])
    if run_folder.name != args.run_id:
        raise mc.Refusal(f'{args.run_id}: the run folder {run_folder} is not named after the run id.')
    # TERRA and the GPU
    terra_info = terra_export(args.expected_terra_commit)
    gpu_name = None
    if not args.dry_run:
        gpu_name = device_name()
        if mm.normalize_gpu_name(gpu_name) != mm.normalize_gpu_name(args.expected_gpu):
            raise mc.Refusal(f'The job runs on {gpu_name!r}, not on the pinned {args.expected_gpu!r}.')
    # Modes of this arm and phase per set
    cell_sets = mc.check_sets(args.cell_sets, registry)
    tables = mc.load_section_tables(registry_path, registry, cell_sets)
    names_by_set = {s: mc.refusing(mm.phase_modes, registry, args.phase, arm, s) for s in cell_sets}
    keep_modes = any(n.split('-', 1)[0] in mm.KEEP_MODE_KINDS for names in names_by_set.values() for n in names)
    if not any(names_by_set.values()):
        raise mc.Refusal(f'{args.run_id} ({arm}, {variant}) has no modes in phase {args.phase} (no_metatk runs '
                         'NONE only, in phase 1a).')
    # Params, dictionary
    if args.dry_run:
        params = read_params_plain(run_folder)
    else:
        import terra  # noqa: F401  (gtfparse configures logging on import)
        logging.basicConfig(format='%(asctime)s %(levelname)s %(name)s: %(message)s', level=logging.INFO, force=True)
        params = mc.read_params(run_folder)
    problems = check_params(params, variant, run, keep_modes)
    if problems:
        raise mc.Refusal(f'{args.run_id}: ' + '; '.join(problems))
    n_special_tokens = len(VARIANT_SETTINGS[variant][0])
    read_checkpoint = registry['runs'].get('read_checkpoint', 'terra-latest.pth.tar')
    checkpoint_path = run_folder / read_checkpoint
    if not checkpoint_path.is_file():
        raise mc.Refusal(f'{checkpoint_path} does not exist.')
    token_dict_path = params['data']['token_dict_folder_path']
    corpus_path = params['data']['tokenized_data_folder_path']
    token_dict_sha256 = mc.file_sha256(token_dict_path)
    corpus_record_path = Path(corpus_path) / mc.TOKENIZER_RECORD_FILE
    corpus_record = json.loads(corpus_record_path.read_text()) if corpus_record_path.is_file() else {}
    if corpus_record.get('token_dictionary_sha256') != token_dict_sha256:
        raise mc.Refusal(f"The run's token dictionary {token_dict_path} is not the one its corpus {corpus_path} was "
                         'tokenized with (sha256).')
    token_dict = mc.load_token_dictionary(token_dict_path)
    subtract = mm.spv_subtract(token_dict)
    layer = int(params['meta']['enc_depth'])
    if [layer] != list(registry['inference']['emb_layers']):
        raise mc.Refusal(f'meta.enc_depth {layer} is not the registered emb_layers '
                         f"{registry['inference']['emb_layers']}.")

    # Cell sets (built ones only) and their modes
    sets = {}
    for name in cell_sets:
        if not names_by_set[name]:
            continue
        loaded = load_cell_set(Path(args.mi_root), name, tables[name], registry, token_dict_sha256)
        if loaded is None:
            print(f'{name}: not built (no split.pkl.json): skipped')
            continue
        loaded['modes'] = set_modes(loaded, names_by_set[name], tables, registry, token_dict, arm)
        sets[name] = loaded

    # Completeness (lazy: the checkpoint sha256 and the training genes only when a record is compared)
    def resolve_genes():
        import eval_utils
        return eval_utils.resolve_eval_training_genes(registry['inference'].get('training_genes', 'auto'),
                                                      str(run_folder), params, logger)
    genes_lazy = Lazy(resolve_genes)
    lazy = {'checkpoint_sha256': Lazy(lambda: mc.file_sha256(checkpoint_path)),
            'training_genes': Lazy(lambda: {k: genes_lazy().record().get(k) for k in TRAINING_GENES_KEYS})}
    out_root = Path(args.mi_root) / 'embeddings' / args.run_id
    todo, skipped = [], []
    for name, cell_set in sets.items():
        current = {'split_sha256': cell_set['split_sha256'], 'rows_sha256': cell_set['rows_sha256'],
                   'terra_commit': terra_info['commit'], 'batch_size': batch_size, 'expected_gpu': args.expected_gpu}
        for mode in cell_set['modes']:
            reason = ('--overwrite' if args.overwrite
                      else incomplete_reason(out_root / name / mode.name / 'record.json', mode, current, lazy))
            (todo if reason else skipped).append((name, mode, reason))
    for name, mode, reason in todo:
        print(f'incomplete: {name} {mode.name} ({reason})')
    for name, mode, _ in skipped:
        print(f'complete: {name} {mode.name}')
    if args.dry_run:
        print(f'DRY_RUN {args.run_id} phase {args.phase}: {len(todo)} incomplete, {len(skipped)} complete')
        return 0
    if not todo:
        print(f'{args.run_id} phase {args.phase}: every (set, mode) is complete; nothing to do.')
        return 0

    # The checkpoint, training genes, trained rows
    import torch
    import eval_utils
    eval_genes = genes_lazy()
    eval_genes.check_vocabulary(token_dict)
    identity = eval_utils.checkpoint_identity(str(checkpoint_path))
    checkpoint_sha256 = lazy['checkpoint_sha256']()
    trained = None
    if n_special_tokens:
        trained = mm.trained_rows(torch.load(str(checkpoint_path), map_location='cpu', weights_only=False),
                                  mm.N_TABLE_ROWS)
    for name, mode, _ in todo:
        problems = mm.check_trainedness(mode, trained, name) if mode.keep else []
        if problems:
            raise mc.Refusal(f'{args.run_id} {name}: ' + '; '.join(problems))

    # Every cell set with work is set up before anything is written, so that a refusal leaves no output: the
    # evaluation params, for Cervilla the layout and tokenization checks, TERRA's selection of the rows, their values
    prepared = {}
    for name, cell_set in sets.items():
        work = [mode for set_name, mode, _ in todo if set_name == name]
        if not work:
            continue
        params_e = eval_params(params, read_checkpoint, batch_size, cell_set['split_path'], cell_set['meta_folder'],
                               cell_set['dataset_path'])
        extra = check_cervilla(params_e, corpus_path) if cell_set['kind'] == 'cervilla' else {}
        test, selection = prepare_cell_set(params_e, cell_set['rows'])
        mc.refusing(mm.check_section_values, test, token_dict)
        prepared[name] = {'params': params_e, 'test': test, 'selection': selection, 'extra': extra, 'work': work}

    # Free space
    dim = int(params['meta']['enc_emb_dim'])
    expected_bytes = sum(len(sets[name]['rows']) * dim * 2 * len(EMBEDDINGS) + os.path.getsize(
        sets[name]['rows_path']) for name, _, _ in todo)
    free = free_bytes(out_root)
    if free < 2 * expected_bytes:
        raise mc.Refusal(f'{free / 1e9:.1f} GB free under {out_root}, the job writes about '
                         f'{expected_bytes / 1e9:.1f} GB (twice that is required).')

    # The check first
    check = run_check(args.phase, registry, Path(args.mi_root), run, run_folder, params, read_checkpoint, batch_size,
                      tables, token_dict, trained, n_special_tokens, eval_genes, arm, layer)

    # The job record: written as soon as the check has passed, again after every mode and at the end, so that the
    # job record that every record.json names (lsf_job_id) holds that check even if the job stops part-way
    gpu = {'gpu_name': gpu_name, 'gpu_name_normalized': mm.normalize_gpu_name(gpu_name),
           'expected_gpu': args.expected_gpu}
    code = {'repro_commit': mc.repro_commit(), **{f'{f}_sha1': file_sha1(HERE / f) for f in CODE_FILES}}
    job_id = os.environ.get('LSB_JOBID') or f"local-{datetime.now().strftime('%Y%m%dT%H%M%S%f')}-{os.getpid()}"
    used = sorted({e['stored'] for _, m, _ in todo for e in m.lookup_record()} | {
        e['fed'] for _, m, _ in todo for e in m.lookup_record()})
    job_path = out_root / f'job_{job_id}.json'
    job = {'format': JOB_RECORD_FORMAT, 'status': None, 'phase': args.phase,
           'created': datetime.now().isoformat(timespec='seconds'), 'updated': None, 'host': socket.gethostname(),
           'lsf_job_id': job_id, 'run_id': args.run_id, 'variant': variant, 'arm': arm, 'seed': seed, **gpu,
           'terra': {**terra_info, 'torch': torch.__version__, 'cuda': torch.version.cuda},
           'code': code,
           'trained_rows': (None if trained is None else
                            {'n_trained': int(np.sum(trained)),
                             'rows_used': {str(v): bool(trained[v]) for v in used}}),
           check['check']: check, 'planned': [f'{name}/{mode.name}' for name, mode, _ in todo],
           'written': [], 'timings': [], 'skipped': [f'{name}/{mode.name}' for name, mode, _ in skipped],
           'seconds': None}

    def save_job(status: str, error: str = None):
        job.update(status=status, updated=datetime.now().isoformat(timespec='seconds'),
                   seconds=round(time.time() - t_job, 1))
        if error is not None:
            job['error'] = error
        mc.write_json_atomic(job_path, job)

    out_root.mkdir(parents=True, exist_ok=True)
    save_job('running')
    stored_trained = (lambda v: None if trained is None else bool(trained[int(v)]))
    try:
        for name, item in prepared.items():
            cell_set, params_e, test, selection = sets[name], item['params'], item['test'], item['selection']
            rows = cell_set['rows']
            n_cells = rows.groupby('section').size().to_dict()
            for mode in item['work']:
                adata, hook, seconds_infer = run_mode(params_e, test, run_folder, mode, n_special_tokens,
                                                      eval_genes.infer_kwargs())
                problems = hook_problems(hook, mode, rows, batch_size)
                if problems:
                    raise RuntimeError(f'{args.run_id} {name} {mode.name}: ' + '; '.join(problems))
                lookup = [{**entry, 'stored_trained': stored_trained(entry['stored']), 'fed_trained':
                           stored_trained(entry['fed']), 'n_cells': int(n_cells.get(entry['section'], 0))}
                          for entry in mode.lookup_record()]
                distribution = ('IN' if arm == 'A2' else 'OUT') if mode.kind == 'PAD' else DISTRIBUTION[mode.kind]
                record = {
                    'created': datetime.now().isoformat(timespec='seconds'), 'host': socket.gethostname(),
                    'lsf_job_id': job_id,
                    'code': {**code, 'modes_json_sha256': cell_set['modes_json_sha256']},
                    'terra': {'path': terra_info['path'], 'commit': terra_info['commit'], 'torch': torch.__version__,
                              'cuda': torch.version.cuda, **gpu},
                    'run': {'run_id': args.run_id, 'manifest_index': run_row.get('index'), 'variant': variant,
                            'arm': arm, 'replicate': replicate, 'seed': seed, 'run_folder': str(run_folder),
                            'special_tokens': list(params['meta'].get('special_tokens') or []),
                            'special_token_pad_ratio': (params.get('mask') or {}).get('special_token_pad_ratio'),
                            'epochs': (params.get('optimization') or {}).get('epochs'),
                            'read_checkpoint': read_checkpoint,
                            'checkpoint': {'identity': identity, 'sha256': checkpoint_sha256},
                            'loaded_epoch': hook['loaded_epoch']},
                    'cell_set': {'name': name, 'dataset_path': cell_set['dataset_path'],
                                 'split_sha256': cell_set['split_sha256'], 'rows_sha256': cell_set['rows_sha256'],
                                 'n_cells': selection['n_cells'],
                                 'batch_counts': {str(k): int(v) for k, v in sorted(n_cells.items())},
                                 'cell_ids_sha256': selection['cell_ids_sha256'],
                                 'seconds_selection': selection['seconds_selection'], **item['extra']},
                    'token_dictionary': {'path': str(token_dict_path), 'sha256': token_dict_sha256,
                                         'subtract': int(subtract), 'n_rows': mm.N_TABLE_ROWS},
                    'mode': {'name': mode.name, 'kind': mode.kind, 'keep_special_tokens': mode.keep,
                             'distribution': distribution, 'lookup': lookup},
                    'hook': {**{key: hook[key] for key in ('modules', 'loads', 'calls', 'zero_calls', 'cells',
                                                           'input_histogram', 'output_histogram')},
                             'expected_output_ok': True},
                    'inference': {'batch_size': batch_size, 'num_workers': params['data'].get('num_workers'),
                                  'emb_layers': [layer], 'use_bfloat16': params['meta'].get('use_bfloat16'),
                                  'attention_backend': params['meta'].get('attention_backend'),
                                  'training_genes': eval_genes.record(adata), 'seconds_infer': seconds_infer}}
                record = write_mode(out_root / name / mode.name, adata, rows, cell_set['rows_path'],
                                    cell_set['rows_sha256'], layer, record)
                job['timings'].append({'cell_set': name, 'mode': mode.name, 'n_cells': len(rows),
                                       'seconds_infer': seconds_infer,
                                       'seconds_write': record['inference']['seconds_write']})
                job['written'].append(f'{name}/{mode.name}')
                save_job('running')
                shown = hook['output_histogram'] if len(hook['output_histogram']) < 6 else '...'
                print(f'{name} {mode.name}: {len(rows):,} cells embedded in {seconds_infer:.1f} s (hook: '
                      f"{hook['calls']} calls, output {shown})")
    except BaseException as error:  # also KeyboardInterrupt: LSF sends SIGINT first when it kills a job
        save_job('failed', f'{type(error).__name__}: {error}')
        raise
    save_job('complete')
    print(f"{args.run_id} phase {args.phase}: wrote {len(job['written'])} modes, skipped {len(skipped)} complete; "
          f'{time.time() - t_job:.0f} s')
    return 0


def check_cervilla(params_e: dict, corpus_path) -> dict:
    """The layout check (TERRA's _layout_mismatches of the run's data config with the Cervilla record) and
    eval_utils.check_eval_tokenization against the run's corpus; the dataset must carry its corpus-layout check."""
    import eval_utils
    from terra.tokenizers.params import _layout_mismatches, read_tokenizer_params

    path = params_e['data']['tokenized_data_folder_path']
    check_path = Path(path) / mc.CORPUS_EVAL_CHECK_FILE
    if not check_path.is_file():
        raise mc.Refusal(f'{path} has no {mc.CORPUS_EVAL_CHECK_FILE} (its corpus-layout check has not passed).')
    recorded = read_tokenizer_params(path)
    if recorded is None:
        raise mc.Refusal(f'{path} has no tokenizer record: its layout cannot be checked.')
    mismatches = _layout_mismatches(params_e['data'], recorded)
    if mismatches:
        raise mc.Refusal(f'The run does not read {path} with its layout: ' + '; '.join(mismatches))
    try:
        eval_utils.check_eval_tokenization(params_e['data'], logger, trained_tokenized_data_folder_path=corpus_path)
    except ValueError as error:
        raise mc.Refusal(str(error)) from error
    return {'corpus_eval_check_sha256': mc.file_sha256(check_path)}


def run_check(phase, registry, mi_root, run, run_folder, params, read_checkpoint, batch_size, tables, token_dict,
              trained, n_special_tokens, eval_genes, arm, layer) -> dict:
    """MONCHECK (phase 1a) or IDCHECK (phase 1b) on the check rows of the set the registry names: plain infer twice
    without a hook, then the hooked call (PAD / NONE monitor; OWN identity). Raises CheckFailed."""
    checks = (registry['modes'][phase] or {}).get('check') or {}
    if len(checks) != 1:
        raise mc.Refusal(f'Phase {phase} registers {len(checks)} checks (expected one).')
    name, cell_set = next(iter(checks.items()))
    folder = Path(mi_root) / 'cellsets' / cell_set
    record_path = folder / 'split.pkl.json'
    if not record_path.is_file():
        raise mc.Refusal(f'{name} needs the {cell_set} cell set (not built).')
    record = json.loads(record_path.read_text())
    check = (record.get('totals') or {}).get('check_split') or {}
    split_path, rows_path = folder / 'check_split.pkl', folder / 'check_rows.parquet'
    if not split_path.is_file() or mc.file_sha256(split_path) != check.get('sha256') or mc.file_sha256(
            rows_path) != check.get('rows_sha256'):
        raise mc.Refusal(f'{name}: the check split of {cell_set} is missing or not the one its record names.')
    rows = pd.read_parquet(rows_path)
    params_c = eval_params(params, read_checkpoint, batch_size, split_path, folder / 'meta',
                           record['dataset']['path'])
    test, _ = prepare_cell_set(params_c, rows)
    if name == 'MONCHECK':
        mode, keep = mm.Mode('PAD' if n_special_tokens else 'NONE', False), False
    elif name == 'IDCHECK':
        stored = sorted(set(int(v) for v in rows['batch_value']))
        entries = [{'section': s, 'spv_key': f'spv_{b}', 'stored': int(v), 'fed': int(v), 'fed_key': f'spv_{b}'}
                   for s, b, v in rows.groupby('section')[['batch_id', 'batch_value']].first().itertuples()]
        mode, keep = mm.Mode('OWN', True, {v: v for v in stored}, entries=entries), True
        problems = mm.check_trainedness(mode, trained, cell_set)
        if problems:
            raise mc.Refusal('IDCHECK: ' + '; '.join(problems))
    else:
        raise mc.Refusal(f'Unknown check {name}.')
    kwargs = eval_genes.infer_kwargs()
    t0 = time.time()
    plain1 = embedding_matrix(infer_call(params_c, test, run_folder, keep, kwargs), layer)
    plain2 = embedding_matrix(infer_call(params_c, test, run_folder, keep, kwargs), layer)
    adata, hook, _ = run_mode(params_c, test, run_folder, mode, n_special_tokens, kwargs)
    hooked = embedding_matrix(adata, layer)
    repeat = float(np.abs(plain2 - plain1).max()) if plain1.size else 0.0
    difference = float(np.abs(hooked - plain1).max()) if plain1.size else 0.0
    plain_bitwise = bool(np.array_equal(plain1, plain2))
    hooked_bitwise = bool(np.array_equal(hooked, plain1))
    passed = hooked_bitwise if plain_bitwise else difference <= repeat
    problems = hook_problems(hook, mode, rows, batch_size)
    result = {'check': name, 'cell_set': cell_set, 'mode': mode.name, 'rows': int(len(rows)),
              'plain_repeat_max_abs': repeat, 'hooked_vs_plain_max_abs': difference, 'bitwise': hooked_bitwise,
              'plain_repeat_bitwise': plain_bitwise, 'hook_problems': problems,
              'pass': bool(passed and not problems), 'seconds': round(time.time() - t0, 1)}
    print(f"{name} {'pass' if result['pass'] else 'FAIL'} ({'bitwise' if hooked_bitwise else 'not bitwise'}; "
          f'{len(rows)} rows of {cell_set}; plain repeat max |diff| {repeat:.3g}, hooked vs plain {difference:.3g})')
    if not result['pass']:
        raise CheckFailed(f'{name} failed: {json.dumps(result)}')
    return result


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except mc.Refusal as error:
        print(f'REFUSED: {error}', file=sys.stderr)
        return EXIT_REFUSED
    except CheckFailed as error:
        print(f'CHECK FAILED: {error}', file=sys.stderr)
        return EXIT_CHECK_FAILED


if __name__ == '__main__':
    sys.exit(main())
