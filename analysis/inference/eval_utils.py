"""
Helpers of test_model_checkpoint.py: the precomputed evaluation inputs that
analysis/data_preparation/save_eval_splits.py writes once per corpus, and the
clustering of an embedding that the niche / cell-type metrics are computed on
(k-means by default, or a capped Leiden resolution search).

Evaluation inputs: for each benchmark dataset, save_eval_splits.py writes the
rows of its batches (an evaluation split in TERRA's precomputed split format)
and, for compact corpora, the cells' lengths per layout, each with a .json
record. With a TERRA that reads them (data.precomputed_test_split and
data.precomputed_test_n_nonzero_tokens), prepare_dataset then returns the
split's rows as the test set instead of finding them from the cell ids of
every corpus row, and infer() reads the lengths instead of deriving them from
the rows. Both give the same rows and lengths, so the embeddings and metrics
do not change. The files are found by content, not by name: the corpus
(name, hashes of its tokenizer record and state.json), the set of test
batches and the model's layout must match their records; anything else falls
back to finding the rows from the cell ids, with a warning.

Clustering: k-means (scikit-learn KMeans) of the embedding the Leiden graph
is built from, with as many clusters as there are distinct labels among the
evaluated cells, or test_model_checkpoint.py's former Leiden resolution
search, capped (--clustering leiden), which reproduces past results.

Training genes: the training-gene list an evaluation gives the model
(--training_genes, `resolve_eval_training_genes`; by default the run's
training_genes.json), the output-name suffix of a choice other than the
run's default, the check of cached inference results and the side file of
the genes left out. The list composes with the evaluation inputs: the split
selects the rows, the list drops genes within them (see the section at the
end).
"""
from __future__ import annotations

import dataclasses
import glob
import hashlib
import inspect
import json
import logging
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

EVAL_SPLIT_FORMAT = 'terra_eval_split_v1'
LENGTHS_FORMAT = 'terra_layout_n_nonzero_tokens_v1'
# The record of the test set of one evaluation (prepare_eval_dataset)
TEST_SET_FORMAT = 'terra_eval_test_set_v1'
LEIDEN_SEARCH_FORMAT = 'terra_leiden_search_v1'
KMEANS_FORMAT = 'terra_kmeans_clustering_v1'
CLUSTERING_METHODS = ('kmeans', 'leiden')
# k-means defaults (the user's choice, 2026-11-30)
KMEANS_N_INIT = 10
KMEANS_RANDOM_STATE = 0
# OpenMP threads of k-means. scikit-learn's Lloyd iterations add the threads'
# partial sums of the new centres (and of the inertia) in the order the
# threads finish: two partial sums add the same in either order, three or
# more need not, so with 3 or more threads reruns can move cells near a
# cluster boundary and change the labels and NMI / ARI. 2 threads keep
# reruns identical.
KMEANS_THREADS = 2
# Calls of the Leiden resolution search before it keeps the closest count
LEIDEN_MAX_ITERATIONS = 50
EVAL_FILES_MODES = ('auto', 'require', 'off')
# The TERRA config keys the evaluation inputs are given with
SPLIT_KEY = 'precomputed_test_split'
LENGTHS_KEY = 'precomputed_test_n_nonzero_tokens'
# Files of a tokenized dataset folder that bind the inputs to the corpus
TOKENIZER_PARAMS_FILE = 'terra_tokenizer_params.json'
STATE_FILE = 'state.json'
BUILD_HINT = ('build them with analysis/data_preparation/save_eval_splits.lsf '
              '(once per corpus)')

logger = logging.getLogger(__name__)


def _sha256(path, chunk=1 << 24):
    """sha256 of a file, None if it does not exist."""
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def _read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def default_eval_folder(corpus_path) -> str | None:
    """
    <D>/tokenizer for a corpus <D>/gold/cell-graph-tokenizer/<cohort>/
    <name>.dataset (the folder of its training split pickles), else None.
    """
    path = Path(os.path.abspath(str(corpus_path).rstrip('/')))
    if (path.name.endswith('.dataset') and len(path.parents) >= 4
            and path.parents[1].name == 'cell-graph-tokenizer'
            and path.parents[2].name == 'gold'):
        return str(path.parents[3] / 'tokenizer')
    return None


def eval_folders(corpus_path, folder=None) -> list[str]:
    """
    Folders searched for the evaluation inputs: `folder` if given, else the
    default folder of the corpus path and of its real path (when the corpus
    is reached through a link from another DATASETS root).
    """
    if folder:
        return [str(folder)]
    folders = []
    for path in (corpus_path, os.path.realpath(str(corpus_path).rstrip('/'))):
        candidate = default_eval_folder(path)
        if candidate and candidate not in folders:
            folders.append(candidate)
    return folders


def model_layout(data_config, row_length=None) -> dict:
    """
    The layout in which TERRA's infer() reads the cell-graph rows for a model
    config's `data` section: seq_len_cell genes of each of n_segments =
    int((seq_len_cell + seq_len_neighborhood) / seq_len_cell) segments (as
    CellBaseDataset), segments of tokenized_seq_len_cell entries (else
    seq_len_cell; model_input_size // (n_neighs + 1) when
    tokenized_seq_len_cell is set and model_input_size is the rows' length
    `row_length`, as TERRA's _truncation_settings), and truncate_neighbors.
    Its name is <neighbours>x<genes>, as save_eval_splits.py names layouts.
    """
    seq_len_cell = int(data_config['seq_len_cell'])
    n_segments = int((seq_len_cell + int(data_config['seq_len_neighborhood']))
                     / seq_len_cell)
    tokenized = data_config.get('tokenized_seq_len_cell')
    model_input_size = data_config.get('model_input_size')
    n_neighs = data_config.get('n_neighs')
    if (tokenized is not None
            and data_config.get('tokenizer_type') == 'cell_graph'
            and model_input_size and n_neighs and row_length
            and int(model_input_size) == int(row_length)):
        tokenized = int(model_input_size) // (int(n_neighs) + 1)
    return {'name': f'{n_segments - 1}x{seq_len_cell}',
            'seq_len_cell': seq_len_cell, 'n_segments': n_segments,
            'tokenized_seq_len_cell': int(tokenized or seq_len_cell),
            'truncate_neighbors': bool(data_config.get('truncate_neighbors',
                                                       False))}


def _truncates(layout, n_neighs) -> bool:
    """Whether a layout reads fewer segments than the rows hold (truncating
    to all n_neighs + 1 segments reads the same lengths as not truncating)."""
    return bool(layout.get('truncate_neighbors')) and (
        n_neighs is None or int(layout['n_segments']) < int(n_neighs) + 1)


@dataclasses.dataclass
class EvalInputs:
    split_path: str
    split_record: dict
    lengths_path: str | None = None
    lengths_record: dict | None = None
    layout: dict | None = None        # the model's layout (compact corpora)
    notes: list = dataclasses.field(default_factory=list)     # why the
    # lengths are not used, if so
    warnings: list = dataclasses.field(default_factory=list)  # e.g. several
    # matching splits


def _binding_problem(record, split_path, record_sha256, state_sha256):
    """Why an evaluation split record does not belong to the corpus as it
    is now (or its pickle is not the recorded one); None if it does."""
    corpus = record.get('corpus') or {}
    if corpus.get('record_sha256') != record_sha256:
        return (f'{TOKENIZER_PARAMS_FILE} of the corpus differs from the one '
                'the files were made from (corpus.record_sha256)')
    if corpus.get('state_sha256') != state_sha256:
        return (f'{STATE_FILE} of the corpus differs from the one the files '
                'were made from (corpus.state_sha256: the corpus was saved '
                'again)')
    if not os.path.isfile(split_path):
        return f"the split '{split_path}' does not exist"
    if _sha256(split_path) != record.get('split_sha256'):
        return f"the split '{split_path}' is not the recorded one (split_sha256)"
    return None


def _lengths_problem(path, split_record, layout):
    """Why the lengths list `path` is not that of the split and the model's
    layout (with its record), else (None, record)."""
    record = _read_json(path + '.json')
    if not os.path.isfile(path) or record is None:
        return (f"no lengths list for layout {layout['name']} ('{path}' with "
                'its .json record)'), None
    corpus = split_record.get('corpus') or {}
    n_neighs = corpus.get('n_neighs')
    recorded = record.get('layout') or {}
    if record.get('format') != LENGTHS_FORMAT:
        return f"'{path}.json' is not a lengths record ({LENGTHS_FORMAT})", None
    if record.get('split_sha256') != split_record.get('split_sha256'):
        return (f"the lengths list '{path}' was made for another split "
                '(split_sha256)'), None
    if (recorded.get('seq_len_cell') != layout['seq_len_cell']
            or recorded.get('n_segments') != layout['n_segments']):
        return (f"the lengths list '{path}' holds layout "
                f"{recorded.get('name')!r}, the model reads "
                f"{layout['name']}"), None
    if (recorded.get('tokenized_seq_len_cell') != corpus.get('segment_length')
            or layout['tokenized_seq_len_cell']
            != corpus.get('segment_length')):
        return (f"segments of {layout['tokenized_seq_len_cell']} entries "
                f"(model), {recorded.get('tokenized_seq_len_cell')} (lengths "
                f"list) and {corpus.get('segment_length')} (corpus) "
                'differ'), None
    if _truncates(recorded, n_neighs) != _truncates(layout, n_neighs):
        return (f"the lengths list '{path}' was made with truncate_neighbors "
                f"{recorded.get('truncate_neighbors')}, the model reads "
                f"truncate_neighbors {layout['truncate_neighbors']}"), None
    if record.get('n_cells') != split_record.get('n_rows'):
        return (f"the lengths list '{path}' has {record.get('n_cells')} cells, "
                f"the split {split_record.get('n_rows')}"), None
    return None, record


def find_eval_inputs(corpus_path, batch_ids, data_config,
                     folder=None) -> tuple[EvalInputs | None, str]:
    """
    The precomputed evaluation inputs of save_eval_splits.py for the corpus
    `corpus_path`, the test batches `batch_ids` and the model config's `data`
    section, searched in `folder` (default: see `eval_folders`), or None and
    the reason why there are none.

    The split must be recorded for a corpus of this name, exactly these
    batches, and the corpus's tokenizer record and state.json as they are
    now; its pickle must be the recorded one. TERRA then checks the split's
    identity record against the corpus, and check_eval_selection the
    selected cells. For compact corpora, the lengths list of the model's
    layout is added when its record fits the split and the layout; otherwise
    `notes` says why it is not.
    """
    corpus = os.path.abspath(str(corpus_path).rstrip('/'))
    name = os.path.basename(corpus).removesuffix('.dataset')
    wanted = set(batch_ids or [])
    if not wanted:
        return None, 'no test batch ids are set'
    folders = eval_folders(corpus, folder)
    if not folders:
        return None, (
            f"the folder of the evaluation files cannot be derived from the "
            f"corpus path '{corpus}' (not <D>/gold/cell-graph-tokenizer/"
            '<cohort>/<name>.dataset): pass --eval_files_folder_path')
    candidates = []
    for f in folders:
        pattern = os.path.join(glob.escape(f), glob.escape(name)
                               + '_precomputed_split_eval_*.pkl.json')
        for json_path in sorted(glob.glob(pattern)):
            record = _read_json(json_path)
            if (isinstance(record, dict)
                    and record.get('format') == EVAL_SPLIT_FORMAT
                    and (record.get('corpus') or {}).get('name') == name
                    and set(record.get('batch_ids') or []) == wanted
                    and record.get('split_file')):
                candidates.append((json_path, record))
    if not candidates:
        return None, (
            f"no evaluation split for corpus '{name}' and the batches "
            f"{sorted(wanted)} in {folders}; {BUILD_HINT}")
    record_sha256 = _sha256(os.path.join(corpus, TOKENIZER_PARAMS_FILE))
    state_sha256 = _sha256(os.path.join(corpus, STATE_FILE))
    valid, problems = [], []
    for json_path, record in candidates:
        split_path = os.path.join(os.path.dirname(json_path),
                                  record['split_file'])
        problem = _binding_problem(record, split_path, record_sha256,
                                   state_sha256)
        if problem:
            problems.append(f"'{json_path}': {problem}")
        else:
            valid.append((record.get('created') or '', split_path, record))
    if not valid:
        return None, (
            'the corpus or the split changed since the evaluation files were '
            'made (' + '; '.join(problems) + '); rebuild them with '
            'save_eval_splits.py --overwrite')
    valid.sort(key=lambda v: v[0])
    _, split_path, record = valid[-1]
    inputs = EvalInputs(split_path=split_path, split_record=record)
    if len(valid) > 1:
        inputs.warnings.append(
            f'{len(valid)} evaluation splits match; using the newest, '
            f"'{split_path}'")
    corpus_record = record.get('corpus') or {}
    if corpus_record.get('storage_format') == 'compact':
        try:
            inputs.layout = model_layout(
                data_config, row_length=corpus_record.get('model_input_size'))
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as e:
            inputs.notes.append(
                'the layout the model reads cannot be derived from its '
                f'config ({type(e).__name__}: {e}): the lengths are derived '
                'from the rows')
            return inputs, ''
        lengths_path = os.path.join(
            os.path.dirname(split_path),
            f"{name}_n_nonzero_tokens_eval_{record['dataset']}_"
            f"{inputs.layout['name']}.pkl")
        problem, lengths_record = _lengths_problem(lengths_path, record,
                                                   inputs.layout)
        if problem:
            inputs.notes.append(
                f'{problem}: the lengths are derived from the rows (for more '
                'than 100,000 cells a pass over every corpus row without '
                "TERRA's start-up speed-ups); add --layouts "
                f"{inputs.layout['name']} to save_eval_splits.py")
        else:
            inputs.lengths_path = lengths_path
            inputs.lengths_record = lengths_record
    return inputs, ''


def terra_reads_eval_inputs() -> bool | None:
    """
    Whether the TERRA in use reads data.precomputed_test_split (its
    prepare_dataset module names the key; the same TERRA change added
    data.precomputed_test_n_nonzero_tokens to infer), None if its source
    cannot be read.
    """
    try:
        from terra.datasets import utils
        return SPLIT_KEY in inspect.getsource(utils)
    except (ImportError, OSError, TypeError):
        return None


def _terra_location():
    try:
        import terra
        return os.path.dirname(os.path.abspath(terra.__file__))
    except ImportError:
        return '<terra not importable>'


def _old_terra_message(label):
    return (f'[eval inputs] {label}: the TERRA in use ({_terra_location()}) '
            f'does not read data.{SPLIT_KEY} and data.{LENGTHS_KEY}, which '
            "TERRA's commit 'feat: evaluate on a precomputed test split with "
            "precomputed lengths' added: run with a TERRA that has it (a git "
            'pull helps only once the branch of the checkout has it; else '
            'put an export of a branch with it first on PYTHONPATH). The rows '
            'of the test batches are found from the cell ids of every corpus '
            'row instead.')


def apply_eval_inputs(params, mode, folder, logger,
                      label) -> EvalInputs | None:
    """
    Give the precomputed evaluation inputs of the current dataset block to
    TERRA through `params` (mode 'auto': when they exist, else today's path
    with a warning; 'require': raise without them; 'off': never use them).
    Always sets or removes both data.precomputed_test_split and
    data.precomputed_test_n_nonzero_tokens, so that the files of one
    dataset never reach the next block, and logs which path is taken
    ('[eval inputs] ...'). Returns the inputs used, or None.
    """
    if mode not in EVAL_FILES_MODES:
        raise ValueError(f'--eval_files {mode!r}: use one of '
                         f'{EVAL_FILES_MODES}.')
    data = params['data']
    data.pop(SPLIT_KEY, None)
    data.pop(LENGTHS_KEY, None)
    if mode == 'off':
        logger.info(f'[eval inputs] {label}: off (--eval_files off): the '
                    'rows are found from the cell ids of every corpus row')
        return None
    inputs, reason = find_eval_inputs(data['tokenized_data_folder_path'],
                                      data.get('test_batch_ids'), data,
                                      folder)
    if inputs is None:
        message = (f'[eval inputs] {label}: {reason}. The rows of the test '
                   'batches are found from the cell ids of every corpus row '
                   "instead (slow on the compact corpus without TERRA's "
                   'start-up speed-ups).')
        if mode == 'require':
            raise RuntimeError(message + ' (--eval_files require)')
        logger.warning(message)
        return None
    if terra_reads_eval_inputs() is False:
        # Checked before the slow path is taken, not after
        if mode == 'require':
            raise RuntimeError(_old_terra_message(label)
                               + ' (--eval_files require)')
        logger.warning(_old_terra_message(label))
        return None
    for warning in inputs.warnings:
        logger.warning(f'[eval inputs] {label}: {warning}')
    if inputs.notes and mode == 'require':
        raise RuntimeError(f'[eval inputs] {label}: '
                           + '; '.join(inputs.notes)
                           + ' (--eval_files require)')
    record = inputs.split_record
    data[SPLIT_KEY] = inputs.split_path
    if inputs.lengths_path:
        data[LENGTHS_KEY] = inputs.lengths_path
        lengths = (f"lengths {inputs.lengths_path} "
                   f"({inputs.layout['name']})")
    elif (record.get('corpus') or {}).get('storage_format') != 'compact':
        lengths = ('no lengths list (padded corpus: the stored '
                   'n_nonzero_tokens of the selected rows are read)')
    else:
        lengths = 'lengths derived from the rows'
    logger.info(f"[eval inputs] {label}: precomputed evaluation split "
                f"{inputs.split_path} ({record['n_rows']:,} rows of "
                f"{len(record['batch_ids'])} batches); {lengths}")
    for note in inputs.notes:
        logger.warning(f'[eval inputs] {label}: {note}')
    return inputs


def selection_summary(test_dataset) -> dict:
    """
    The cells of a test set: their number, their batches (TERRA's
    _batch_ids_from_cell_ids) with their cell counts, and the sha256 of
    their cell ids in order ('\\n'-joined, as save_eval_splits.py records
    them in cell_ids_sha256). Reads only the cell_id column of the selected
    rows.
    """
    from terra.datasets.utils import _batch_ids_from_cell_ids

    table = test_dataset.select_columns(['cell_id']).with_format('arrow')[:]
    cell_ids = table.column('cell_id').to_pylist()
    counts = {}
    if cell_ids:
        batch_ids = _batch_ids_from_cell_ids(np.asarray(cell_ids, dtype='U'))
        uniq, n = np.unique(batch_ids, return_counts=True)
        counts = {str(u): int(c) for u, c in zip(uniq, n)}
    return {'n_cells': len(cell_ids), 'batch_counts': counts,
            'cell_ids_sha256': hashlib.sha256(
                '\n'.join(cell_ids).encode('utf-8')).hexdigest()}


def check_eval_selection(test_dataset, inputs, logger) -> dict:
    """
    Raise unless the cells that TERRA selected with the evaluation split are
    the recorded ones: their number, their batches (TERRA's
    _batch_ids_from_cell_ids) and per-batch counts, and the sha256 of their
    cell ids in order. Returns their `selection_summary`.
    """
    record = inputs.split_record
    summary = selection_summary(test_dataset)
    counts = summary['batch_counts']
    expected = {b: int(c) for b, c in record['batch_counts'].items() if c}
    problems = []
    if summary['n_cells'] != record['n_rows']:
        problems.append(f"{summary['n_cells']:,} cells, recorded "
                        f"{record['n_rows']:,}")
    if counts != expected:
        problems.append(f'cells per batch {counts}, recorded {expected}')
    if summary['cell_ids_sha256'] != record.get('cell_ids_sha256'):
        problems.append('the cell ids (in order) are not the recorded ones '
                        '(cell_ids_sha256)')
    if problems:
        raise RuntimeError(
            f"The precomputed evaluation split '{inputs.split_path}' does not "
            'select the recorded cells: ' + '; '.join(problems) + '. Rebuild '
            'it with save_eval_splits.py --overwrite.')
    logger.info(f"[eval inputs] the {summary['n_cells']:,} selected cells are "
                f'the recorded ones (batches {sorted(counts)})')
    return summary


def prepare_eval_dataset(prepare_dataset, params, mode, folder, logger,
                         label, record=None):
    """
    The test set of a dataset block of test_model_checkpoint.py: TERRA's
    `prepare_dataset(params)` for the block's data.test_batch_ids, given the
    block's precomputed evaluation inputs when they are used (see
    `apply_eval_inputs`; then the selected cells are checked against the
    split's record with `check_eval_selection`). The rows (and their order)
    are those of the test batches either way.

    With a dict `record`, it is filled with a record of the test set
    (format TEST_SET_FORMAT): the path taken ('precomputed_split', or
    'cell_ids': the rows found from the cell ids of every corpus row), the
    files used, the selected cells (`selection_summary`, read after the
    timing for today's path) and the seconds the selection took.
    """
    t0 = time.time()
    inputs = apply_eval_inputs(params, mode, folder, logger, label)
    train_part, _, test_dataset = prepare_dataset(params)
    summary = None
    if inputs is not None:
        if train_part is not None:
            # This TERRA ignored data.precomputed_test_split (it found the
            # rows from the cell ids); infer() is not given the list either
            params['data'].pop(SPLIT_KEY, None)
            params['data'].pop(LENGTHS_KEY, None)
            if mode == 'require':
                raise RuntimeError(_old_terra_message(label)
                                   + ' (--eval_files require)')
            logger.warning(_old_terra_message(label))
            inputs = None
        else:
            summary = check_eval_selection(test_dataset, inputs, logger)
    # The rest of the corpus (today's path) is not kept through inference
    del train_part
    seconds = time.time() - t0
    if record is not None:
        from terra.datasets.compact import is_compact

        if summary is None:
            summary = selection_summary(test_dataset)
        data = params['data']
        split = inputs.split_record if inputs is not None else {}
        record.update({
            'format': TEST_SET_FORMAT,
            'dataset': label,
            'eval_files': mode,
            'path': 'precomputed_split' if inputs is not None else 'cell_ids',
            'tokenized_data_folder_path': data.get(
                'tokenized_data_folder_path'),
            'storage_format': ('compact' if is_compact(test_dataset)
                               else 'padded'),
            'test_batch_ids': list(data.get('test_batch_ids') or []),
            'split_path': inputs.split_path if inputs is not None else None,
            'split_record': {k: split.get(k) for k in (
                'n_rows', 'batch_counts', 'cell_ids_sha256', 'split_sha256',
                'created')} if inputs is not None else None,
            'lengths_path': (inputs.lengths_path if inputs is not None
                             else None),
            'layout': inputs.layout if inputs is not None else None,
            'notes': list(inputs.notes) if inputs is not None else [],
            **summary,
            'seconds_selection': round(seconds, 1),
            'terra': _terra_location(),
        })
    return test_dataset


def leiden_search(adata, emb_key, obs_col, resolution,
                  max_iterations) -> tuple[str, dict]:
    """
    Leiden clusterings of the embedding `emb_key` (its neighbors graph) until
    the number of clusters equals the number of labels in `obs_col`, at most
    `max_iterations` of them.

    Up to the cap this is test_model_checkpoint.py's former loop, line by
    line: the same counts (`len(value_counts() < 100)`, which counts every
    category), prints, resolution steps, jitter from the global `random`
    module for a repeated resolution, and cluster keys, so a search that
    matched within the cap gives the same clustering. At the cap it keeps the
    tried resolution whose number of clusters is closest to the number of
    labels (the earliest on a tie), with a warning.

    Returns the key of the chosen clustering in adata.obs and a record of
    the search.
    """
    import scanpy as sc

    if int(max_iterations) < 1:
        raise ValueError(f'max_iterations must be at least 1, got '
                         f'{max_iterations!r}.')
    t0 = time.time()
    latent_leiden_resolution = resolution
    latent_leiden_resolutions = []
    tried = []  # (resolution, cluster key, number of clusters), in order
    # Perform clustering until number of ground truth niches is matched
    n_unique_vals = len(adata.obs[obs_col].value_counts() < 100)
    print(f'Target number of unique values: {n_unique_vals}.')
    n_latent_clusters = 0
    while (n_latent_clusters != n_unique_vals):
        if latent_leiden_resolution in latent_leiden_resolutions:
            latent_leiden_resolution += random.uniform(0.0001, 0.001)
        latent_leiden_resolutions.append(latent_leiden_resolution)
        print(f'Leiden resolution: {latent_leiden_resolution}.')
        latent_cluster_key = f'{emb_key}_emb_leiden_res{str(latent_leiden_resolution).replace(".", "_")}'
        sc.tl.leiden(adata,
                     neighbors_key=emb_key,
                     key_added=latent_cluster_key,
                     resolution=latent_leiden_resolution)

        n_latent_clusters = len(adata.obs[latent_cluster_key].value_counts() < 100)
        print(f"Number of latent clusters {n_latent_clusters}.")
        tried.append((latent_leiden_resolution, latent_cluster_key,
                      n_latent_clusters))
        if n_latent_clusters == n_unique_vals:
            break
        elif len(tried) >= max_iterations:
            break
        elif n_latent_clusters < (n_unique_vals - 8):
            latent_leiden_resolution += 0.1
        elif n_latent_clusters < (n_unique_vals - 5):
            latent_leiden_resolution += 0.05
        elif n_latent_clusters < (n_unique_vals - 3):
            latent_leiden_resolution += 0.02
        elif n_latent_clusters < n_unique_vals:
            latent_leiden_resolution += 0.001
        elif n_latent_clusters > (n_unique_vals + 8):
            latent_leiden_resolution -= 0.1
        elif n_latent_clusters > (n_unique_vals + 5):
            latent_leiden_resolution -= 0.05
        elif n_latent_clusters > (n_unique_vals + 3):
            latent_leiden_resolution -= 0.02
        else:
            latent_leiden_resolution -= 0.001
    if not tried:
        raise ValueError(
            f"adata.obs['{obs_col}'] has no labels: there is no number of "
            'clusters to match.')
    matched = tried[-1][2] == n_unique_vals
    if matched:
        chosen = tried[-1]
        print(f'Leiden search: matched at resolution {chosen[0]} after '
              f'{len(tried)} calls.')
    else:
        # the first of the closest counts (min keeps the earliest)
        chosen = min(tried, key=lambda t: abs(t[2] - n_unique_vals))
        print(f'Leiden search: not matched within {max_iterations} calls '
              f'(target {n_unique_vals}): using resolution {chosen[0]} with '
              f'{chosen[2]} clusters.')
        logger.warning(
            f'Leiden search on the {emb_key} embedding did not match the '
            f'{n_unique_vals} labels of {obs_col} within {max_iterations} '
            f'calls: scoring resolution {chosen[0]} with {chosen[2]} '
            'clusters (--leiden_max_iterations).')
    search = {
        'format': LEIDEN_SEARCH_FORMAT,
        'method': 'leiden',
        'emb_key': emb_key,
        'neighbors_key': emb_key,
        'obs_col': obs_col,
        # the former count rule: every category of obs_col
        'n_labels': int(n_unique_vals),
        'n_labels_rule': 'len(adata.obs[obs_col].value_counts() < 100)',
        'start_resolution': resolution,
        'max_iterations': int(max_iterations),
        'n_iterations': len(tried),
        'matched': bool(matched),
        'resolution': chosen[0],
        'cluster_key': chosen[1],
        'n_clusters': int(chosen[2]),
        'tried': [{'resolution': r, 'n_clusters': int(n)}
                  for r, _, n in tried],
        'seconds': round(time.time() - t0, 1),
    }
    return chosen[1], search


def n_labels_present(adata, obs_col) -> int:
    """The number of distinct labels of `obs_col` among the cells (missing
    values and categories without cells are not counted)."""
    return int(adata.obs[obs_col].nunique(dropna=True))


def kmeans_clusters(adata, emb_key, use_rep, obs_col,
                    n_init=KMEANS_N_INIT, random_state=KMEANS_RANDOM_STATE,
                    n_threads=KMEANS_THREADS) -> tuple[str, dict]:
    """
    k-means clustering of the cells' embedding `adata.obsm[use_rep]` (the
    representation the Leiden neighbors graph of `emb_key` is built from, not
    a UMAP) into as many clusters as there are distinct labels of `obs_col`
    among the cells (`n_labels_present`): scikit-learn's KMeans (k-means++,
    Lloyd) on float32 input with `n_init` initializations and
    `random_state`.

    The labels are stored as the categorical column
    `adata.obs['<emb_key>_emb_kmeans_k<k>']` with categories '0', '1', ...
    (as scanpy's leiden stores clusters; the key cannot be taken for a
    Leiden key '<emb_key>_emb_leiden_res<resolution>'), and the parameters
    and inertia in `adata.uns[key]['params']`.

    It runs on `n_threads` OpenMP threads (default KMEANS_THREADS = 2). With
    1 or 2 threads, reruns with the same embedding and seed on the same
    machine and software give the same clusters, inertia and metrics. With 3
    or more (faster; a warning), they need not: scikit-learn adds the
    threads' partial sums of the new centres in the order the threads
    finish, and with three or more partial sums that order changes the last
    bits, which can move cells near a cluster boundary and change the labels
    and NMI / ARI between reruns. The number of threads also sets the
    summation order, so runs on different numbers of threads differ
    slightly.

    Returns the key and a record of the clustering.
    """
    import sklearn
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

    threads = int(n_threads)
    if threads < 1:
        raise ValueError(f'k-means needs at least 1 thread, got {n_threads!r}.')
    # reruns give the same result (see above)
    deterministic = threads <= 2
    k = n_labels_present(adata, obs_col)
    if k < 1:
        raise ValueError(
            f"adata.obs['{obs_col}'] has no labels: there is no number of "
            'clusters for k-means.')
    X = np.ascontiguousarray(adata.obsm[use_rep], dtype=np.float32)
    if X.ndim != 2 or X.shape[0] != adata.n_obs:
        raise ValueError(f"adata.obsm['{use_rep}'] has shape {X.shape}, "
                         f'expected ({adata.n_obs}, n_features).')
    if X.shape[0] < k:
        raise ValueError(f'{X.shape[0]} cells cannot form {k} k-means '
                         f"clusters (the labels of '{obs_col}').")
    print(f'k-means: {k} clusters (the {k} labels of {obs_col}) of the '
          f'{X.shape[1]}-d {use_rep} embedding of {X.shape[0]:,} cells '
          f'(n_init {n_init}, random_state {random_state}, threads '
          f'{threads}).')
    if not deterministic:
        logger.warning(
            f'k-means on {threads} threads: reruns can give other clusters '
            "and NMI / ARI (scikit-learn adds the threads' partial sums of "
            'the centres in the order the threads finish); 1 or 2 threads '
            'give the same result every time (--kmeans_threads).')
    t0 = time.time()
    with threadpool_limits(limits=threads, user_api='openmp'):
        km = KMeans(n_clusters=k, n_init=n_init,
                    random_state=random_state).fit(X)
    seconds = time.time() - t0
    labels = np.asarray(km.labels_)
    present = np.unique(labels)
    key = f'{emb_key}_emb_kmeans_k{k}'
    adata.obs[key] = pd.Categorical(labels.astype(str),
                                    categories=[str(c) for c in present])
    params = {'method': 'kmeans', 'use_rep': use_rep, 'obs_col': obs_col,
              'n_clusters': int(k), 'n_init': int(n_init),
              'random_state': int(random_state), 'threads': threads,
              'inertia': float(km.inertia_), 'n_iter': int(km.n_iter_)}
    adata.uns[key] = {'params': params}
    print(f'k-means: {len(present)} clusters, inertia {km.inertia_:.6g} after '
          f'{km.n_iter_} iterations of the best of {n_init} initializations '
          f'({seconds:.0f} s).')
    record = {
        'format': KMEANS_FORMAT,
        'method': 'kmeans',
        'emb_key': emb_key,
        'use_rep': use_rep,
        'obs_col': obs_col,
        'n_cells': int(X.shape[0]),
        'n_features': int(X.shape[1]),
        'input_dtype': 'float32',
        # the distinct labels among the evaluated cells
        'n_labels': int(k),
        'n_labels_rule': 'adata.obs[obs_col].nunique(dropna=True)',
        'k': int(k),
        'n_clusters': int(len(present)),
        'n_init': int(n_init),
        'random_state': int(random_state),
        'init': str(km.init),
        'algorithm': str(km.algorithm),
        'max_iter': int(km.max_iter),
        'tol': float(km.tol),
        'inertia': float(km.inertia_),
        'n_iter': int(km.n_iter_),
        'threads': threads,
        # 1 or 2 threads: reruns give the same clusters (see above)
        'deterministic': deterministic,
        'seconds': round(seconds, 1),
        'cluster_key': key,
        'sklearn_version': sklearn.__version__,
    }
    return key, record


def cluster_embedding(adata, emb_key, use_rep, obs_col, method='kmeans',
                      leiden_resolution=1.0,
                      leiden_max_iterations=LEIDEN_MAX_ITERATIONS,
                      kmeans_n_init=KMEANS_N_INIT,
                      kmeans_random_state=KMEANS_RANDOM_STATE,
                      kmeans_threads=KMEANS_THREADS,
                      ) -> tuple[str, dict]:
    """
    The clustering of the embedding `emb_key` that test_model_checkpoint.py
    scores against the labels `obs_col`: 'kmeans' (`kmeans_clusters` of
    `adata.obsm[use_rep]`) or 'leiden' (`leiden_search` on the neighbors
    graph `emb_key`, starting at `leiden_resolution`). Returns the key of the
    clusters in adata.obs and a record of how they were made.
    """
    if method == 'kmeans':
        return kmeans_clusters(adata, emb_key, use_rep, obs_col,
                               n_init=kmeans_n_init,
                               random_state=kmeans_random_state,
                               n_threads=kmeans_threads)
    if method == 'leiden':
        return leiden_search(adata, emb_key, obs_col, leiden_resolution,
                             max_iterations=leiden_max_iterations)
    raise ValueError(f'clustering {method!r}: use one of '
                     f'{CLUSTERING_METHODS}.')


def clustering_record_name(emb_key, method) -> str:
    """The name part of a clustering record's file:
    <emb_key>_emb_leiden_search or <emb_key>_emb_kmeans."""
    if method == 'leiden':
        return f'{emb_key}_emb_leiden_search'
    return f'{emb_key}_emb_{method}'


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f'{type(value).__name__} is not JSON serializable')


def write_json(path, obj):
    """Write `obj` as JSON to `path` atomically (a temporary file, then
    os.replace)."""
    tmp = f'{path}.tmp-{os.getpid()}'
    try:
        with open(tmp, 'w') as f:
            json.dump(obj, f, indent=2, default=_json_default)
            f.write('\n')
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# ------------------------------------------------------------ training genes
#
# The genes the model is given in an evaluation (--training_genes). TERRA's
# infer() leaves out the genes outside a training-gene list (a run's
# training_genes.json, terra.tokenizers.training_genes): it removes them from
# each stored segment of the rows it reads and moves the segment's other
# stored genes up (a compact 16 x 512 corpus read as 10 x 256 refills the
# segment). It composes with the precomputed evaluation inputs above: the
# evaluation split selects the rows, the list drops genes within them. The
# lengths list holds the lengths of the stored (unrestricted) rows in the
# model's layout, as the cell dataset derives them without the list:
# TERRA's check_n_nonzero_tokens compares it with the stored rows, so a list
# is accepted or refused regardless of the training genes, and infer() reads
# the cells in their order without grouping them by length, so the lengths
# (which still count the dropped genes) do not change the embeddings.

TRAINING_GENES_UNS_KEY = 'terra_training_genes'
TRAINING_GENES_FILE = 'training_genes.json'


def training_genes_argument(value):
    """
    TERRA's `training_genes` argument for a --training_genes value: 'auto'
    (the run folder's training_genes.json, if the run has one), None
    ('none': all genes) or the path of a list file.
    """
    if value is None or str(value).lower() == 'none':
        return None
    return 'auto' if str(value) == 'auto' else str(value)


def _terra_resolve_training_genes():
    """TERRA's resolve_training_genes, None for a TERRA without
    training-gene lists."""
    try:
        from terra.tokenizers.training_genes import resolve_training_genes
    except ImportError:
        return None
    return resolve_training_genes


# The run's default list could not be resolved (e.g. params.yaml records a
# list whose file is gone): every explicit choice gets a suffix
UNKNOWN_DEFAULT = 'unknown'


def training_genes_suffix(default, effective) -> str:
    """
    Suffix of the output names (the dataset name) for the training-gene list
    an evaluation uses: '' when it is the run's default (no list, or the
    run's own list), so that default evaluations keep their names;
    '_traingenes<sha256[:8]>' for another list; '_allgenes' for all genes
    when the run has a list (or its default is `UNKNOWN_DEFAULT`).
    `default` and `effective` are TERRA `TrainingGenes` (or None).
    """
    if isinstance(default, str) and default == UNKNOWN_DEFAULT:
        return ('_allgenes' if effective is None
                else f'_traingenes{effective.sha256[:8]}')
    if effective is None:
        return '' if default is None else '_allgenes'
    if default is not None and default.sha256 == effective.sha256:
        return ''
    return f'_traingenes{effective.sha256[:8]}'


def cached_restriction(adata) -> dict:
    """
    The training-gene restriction an inference result was computed with:
    {'applied': bool, 'list_sha256': str}. A result without TERRA's record
    (adata.uns['terra_training_genes']: TERRA before training-gene lists, or
    a run without a list) used all genes.
    """
    record = adata.uns.get(TRAINING_GENES_UNS_KEY)
    applied = bool(record is not None and record.get('applied', False))
    return {'applied': applied,
            'list_sha256': (str(record.get('list_sha256', '')) if applied
                            else '')}


def _h5ad_restriction(path) -> dict:
    """
    `cached_restriction` of an h5ad, read from its uns with h5py (the
    matrices are not read).
    """
    import h5py
    with h5py.File(path, 'r') as file:
        group = file.get('uns', {}).get(TRAINING_GENES_UNS_KEY) if (
            'uns' in file) else None
        if group is None or 'applied' not in group:
            return {'applied': False, 'list_sha256': ''}
        applied = bool(np.asarray(group['applied'][()]).item())
        sha256 = group['list_sha256'][()] if 'list_sha256' in group else b''
        if isinstance(sha256, bytes):
            sha256 = sha256.decode()
        return {'applied': applied,
                'list_sha256': str(sha256) if applied else ''}


def earlier_restrictions(folder_path, dataset_name):
    """
    (epoch tag, restriction) of the evaluations of `dataset_name` in a run
    folder: from <epoch>_<dataset>_test_set.json ('training_genes'; without
    it, all genes) or, without that file, from adata_<epoch>_<dataset>.h5ad.
    """
    import re
    folder = Path(folder_path)
    if not folder.is_dir():
        return []
    # Epoch tags are the read_checkpoint without 'terra-' and '.pth.tar',
    # e.g. ep3, ep0_1 or latest
    pattern_json = re.compile(rf'(.+)_{re.escape(dataset_name)}'
                              r'_test_set\.json')
    pattern_h5ad = re.compile(rf'adata_(.+)_{re.escape(dataset_name)}'
                              r'\.h5ad')
    states = {}
    for path in folder.iterdir():
        match = pattern_json.fullmatch(path.name)
        if match:
            try:
                with open(path) as file:
                    record = json.load(file).get('training_genes') or {}
            except (OSError, ValueError):
                continue
            states[match.group(1)] = {
                'applied': bool(record.get('applied', False)),
                'list_sha256': (str(record.get('list_sha256', ''))
                                if record.get('applied', False) else '')}
    for path in folder.iterdir():
        match = pattern_h5ad.fullmatch(path.name)
        if match and match.group(1) not in states:
            try:
                states[match.group(1)] = _h5ad_restriction(path)
            except OSError:
                continue
    return sorted(states.items())


@dataclasses.dataclass
class EvalTrainingGenes:
    """
    The training-gene list of an evaluation (`resolve_eval_training_genes`).

    genes: TERRA `TrainingGenes` the model is given, None for all genes.
    default: the run's default list ('auto'), None if it has none.
    choice: the --training_genes value as TERRA's argument ('auto', None or
    a path). reason: why no list applies ('' with a list). supported: the
    TERRA in use has training-gene lists (else infer() is called as before).
    """
    genes: object = None
    default: object = None
    choice: object = 'auto'
    reason: str = ''
    supported: bool = True

    @property
    def suffix(self) -> str:
        """Output name suffix (`training_genes_suffix`)."""
        return training_genes_suffix(self.default, self.genes)

    def expected(self) -> dict:
        """The restriction as `cached_restriction` reads it from a result."""
        return {'applied': self.genes is not None,
                'list_sha256': (self.genes.sha256 if self.genes is not None
                                else '')}

    def infer_kwargs(self) -> dict:
        """Keyword arguments of TERRA's infer(): the list (or None: all
        genes), nothing with a TERRA without training-gene lists."""
        return {'training_genes': self.genes} if self.supported else {}

    def describe(self, state=None) -> str:
        state = self.expected() if state is None else state
        if not state['applied']:
            return 'all genes'
        return f"the training-gene list {state['list_sha256'][:12]}"

    def check_cache(self, adata, path) -> None:
        """
        Refuse a cached inference result (adata_<epoch>_<dataset>.h5ad)
        computed with another restriction than this evaluation's, e.g. one
        written before a training-gene list was added to the run folder.
        """
        cached = cached_restriction(adata)
        if cached != self.expected():
            raise ValueError(
                f'{path} was computed with {self.describe(cached)}, but this '
                f'evaluation uses {self.describe()} (e.g. a training-gene '
                'list was added to the run folder after the file was '
                'written). Move the file away to recompute it.')

    def check_run_outputs(self, folder_path, dataset_name,
                          epoch_tag) -> None:
        """
        Refuse to evaluate when the run folder holds outputs of the same
        dataset name (other epochs) computed with another restriction:
        their metric files share the names of this evaluation's, e.g.
        epochs evaluated with all genes before a training-gene list was
        added to the run folder (make_training_gene_list.py) and epochs
        evaluated with the list after. The restriction of an earlier
        evaluation is read from its <epoch>_<dataset>_test_set.json
        ('training_genes'; files without it used all genes) or, for older
        evaluations, from the uns of its adata_<epoch>_<dataset>.h5ad (TERRA's
        record, read with h5py; none: all genes). The current epoch is left
        to `check_cache`.
        """
        expected = self.expected()
        found = {}
        for tag, state in earlier_restrictions(folder_path, dataset_name):
            if tag != epoch_tag and state != expected:
                found[tag] = state
        if not found:
            return
        listed = ', '.join(f'{tag} ({self.describe(state)})'
                           for tag, state in sorted(found.items())[:10])
        if len(found) > 10:
            listed += f', ... ({len(found)} epochs)'
        raise ValueError(
            f'The run folder {folder_path} holds evaluations of '
            f'{dataset_name} computed with another training-gene restriction '
            f'than this one ({self.describe()}): {listed}. Their metric files '
            'have the names of this evaluation\'s, so the epochs would not be '
            'comparable (e.g. a training-gene list was added to the run '
            'folder after they were evaluated). Re-evaluate those epochs with '
            'this restriction (move their outputs adata_<epoch>_'
            f'{dataset_name}.h5ad, <epoch>_{dataset_name}_* away first), or '
            'evaluate with their restriction (--training_genes none for all '
            'genes, whose outputs are named with the suffix _allgenes when '
            'the run has a list).')

    def check_vocabulary(self, token_dict) -> None:
        """
        Refuse a list without a gene of the model's vocabulary (e.g. a CSV or
        a file of another model) before any data are read, with TERRA's
        check (a TERRA without it checks when infer() applies the list).
        """
        if self.genes is None:
            return
        try:
            from terra.tokenizers.gene_panels import vocabulary_gene_ids
            from terra.tokenizers.training_genes import check_training_genes
        except ImportError:
            return
        check_training_genes(self.genes, vocabulary_gene_ids(token_dict))

    def write_excluded_genes(self, adata, h5ad_path) -> str | None:
        """
        The genes the list left out of the evaluation data (TERRA's record in
        adata.uns) as a TSV (ensembl_id, gene_name, n_cells) next to the
        h5ad: <h5ad stem>_excluded_genes.tsv. Nothing without a list or
        without left-out genes. Returns the path written, or None.
        """
        record = adata.uns.get(TRAINING_GENES_UNS_KEY)
        if record is None or not record.get('applied', False):
            return None
        genes = [str(gene) for gene in record.get('excluded_genes', [])]
        if not genes:
            return None
        n_cells = [int(n) for n in record.get('excluded_genes_n_cells', [])]
        path = str(h5ad_path)
        path = (path[:-len('.h5ad')] if path.endswith('.h5ad')
                else path) + '_excluded_genes.tsv'
        pd.DataFrame({'ensembl_id': genes, 'gene_name': [''] * len(genes),
                      'n_cells': n_cells}).to_csv(path, sep='\t', index=False)
        return path

    def record(self, adata=None) -> dict:
        """
        The restriction for the record of the test set (<ep>_<dataset>_
        test_set.json): the choice, the list and, with the inference result,
        TERRA's counts of the genes it left out.
        """
        genes = self.genes
        out = {'choice': ('none' if self.choice is None
                          else str(self.choice)),
               'applied': genes is not None,
               'suffix': self.suffix,
               'reason': self.reason,
               'list_path': getattr(genes, 'path', '') if genes else '',
               'list_sha256': genes.sha256 if genes is not None else '',
               'list_source': getattr(genes, 'source', '') if genes else '',
               'n_training_genes': genes.n_genes if genes is not None else 0}
        uns = (adata.uns.get(TRAINING_GENES_UNS_KEY) if adata is not None
               else None)
        if uns is not None:
            for key in ('stage', 'n_dataset_genes', 'n_excluded_genes',
                        'n_rows', 'n_read_segments',
                        'n_read_segments_changed', 'n_read_segments_short',
                        'mean_genes_per_read_window_before',
                        'mean_genes_per_read_window_after',
                        'n_rows_cell_emptied', 'n_rows_all_emptied'):
                if key in uns:
                    value = uns[key]
                    out[key] = (value.item() if hasattr(value, 'item')
                                else value)
        return out


def resolve_eval_training_genes(value, folder_path, params,
                                logger) -> EvalTrainingGenes:
    """
    The training-gene list of an evaluation of the run folder `folder_path`
    (its params.yaml as `params`) for a --training_genes value: 'auto' (the
    run's training_genes.json, written by train() or added with
    make_training_gene_list.py; runs without one use all genes), 'none' (all
    genes) or a list file. A choice other than the run's default gives the
    output names a suffix (`training_genes_suffix`). With a TERRA without
    training-gene lists, only 'auto' without a list in the run folder and
    'none' run (as before); anything else is an error.
    """
    choice = training_genes_argument(value)
    resolve = _terra_resolve_training_genes()
    if resolve is None:
        if choice is not None and (choice != 'auto' or os.path.exists(
                os.path.join(folder_path, TRAINING_GENES_FILE))):
            raise ValueError(
                f'--training_genes {value}: the TERRA in use '
                f'({_terra_location()}) has no training-gene lists '
                '(terra.tokenizers.training_genes): update it, or pass '
                '--training_genes none (all genes).')
        logger.info('Training genes: the TERRA in use has no training-gene '
                    'lists; all genes are used.')
        return EvalTrainingGenes(choice=choice, supported=False,
                                 reason='TERRA without training-gene lists')
    # The requested choice first: 'none' or a list file must work also when
    # the run's own list cannot be resolved (e.g. its recorded file is gone)
    genes, reason = resolve(choice, folder_path, params)
    if choice == 'auto':
        default = genes
    else:
        try:
            default, _ = resolve('auto', folder_path, params)
        except (ValueError, OSError) as error:
            logger.warning(
                f"Training genes: the run's own list cannot be resolved "
                f'({error}); the outputs of this choice get a suffix.')
            default = UNKNOWN_DEFAULT
    resolved = EvalTrainingGenes(genes=genes, default=default, choice=choice,
                                 reason=reason)
    if genes is None:
        logger.info(f'Training genes: {reason}.')
    else:
        logger.info(
            f'Training genes: {genes.n_genes:,} genes ({genes.source}, '
            f"'{genes.path}', sha256 {genes.sha256[:12]}); infer() leaves the "
            'other genes out of the evaluation data.')
    if resolved.suffix:
        logger.info(f"Output names get the suffix '{resolved.suffix}' (not "
                    "the run's default genes).")
    return resolved


# ---------------------------------------------------- ablation evaluation set
#
# xhs1022-55b_1p (Xenium human skin, 5K panel; eczema and psoriasis) for
# scoring ablation runs on data that no benchmark of test_model_checkpoint.py
# uses (the benchmark datasets are the validation batches of xhs49, xhs1000,
# xhk1007, xhb1002, chl59 and chr78). Its sections are corpus test batches,
# apart from 20 and 21 (healthy), which are training batches. Checked on the
# silver files on 5 Dec 2026: batches 0-19 (psoriasis, 231,451 cells) and
# 22-37 (eczema, 333,681 cells) have a niche_type for every cell; 38-54
# (eczema) have none. These 36 sections are the evaluation set; it must stay
# out of the benchmarks.
XHS1022_DATASET_NAME = 'xhs1022-55b_1p'
XHS1022_NICHE_KEY = 'niche_type'
XHS1022_GROUPS = {'psoriasis': tuple(range(0, 20)),
                  'eczema': tuple(range(22, 38))}
XHS1022_BATCH_IDS = [f'1022_batch{batch}'
                     for batches in XHS1022_GROUPS.values() for batch in batches]


def _same_path(first, second) -> bool:
    return os.path.normpath(str(first)) == os.path.normpath(str(second))


def evaluates_other_tokenized_data(override, used, trained) -> bool:
    """
    Whether an evaluation reads another tokenized dataset than the run's
    training data: --overwrite_tokenized_data_folder_path (`override`) is
    given, is the dataset in use (`used`, data.tokenized_data_folder_path
    after the overrides; test_model_checkpoint.py applies it only with
    --aws_run) and is not the training dataset `trained` (params.yaml; None:
    unknown). An --aws_run rewrite of the training path (empty override) is
    the training data in another place, not another dataset.
    """
    if not override:
        return False
    if used is None or not _same_path(used, override):
        return False
    return trained is None or not _same_path(trained, override)


# Keys of TERRA tokenizer records that the comparison of an evaluation
# dataset's record with the training dataset's leaves out: the TERRA version
# string and file paths (keys ending in _file_path: the same file can sit at
# another path; the records compare the files by sha256)
RECORD_KEYS_NOT_COMPARED = ('terra_version',)
RECORD_KEY_SUFFIX_NOT_COMPARED = '_file_path'
# Keys of the Seurat v3 / Pearson residual statistics of other files (TERRA's
# CellGraphTokenizer file_statistics_folder_path; recorded only with it):
# each dataset records its own statistics folder and record (a mini-corpus
# training dataset those of its full source sections, the evaluation set
# those of its sections), so their values differ by design and only whether
# a record has them is compared
RECORD_KEYS_PRESENCE_COMPARED = ('file_statistics_folder_path',
                                 'file_statistics_record_sha256')
_ABSENT = object()


def tokenizer_record_differences(recorded, trained) -> dict:
    """
    The keys whose values differ between two TERRA tokenizer records (a key
    only one of them has differs), leaving out RECORD_KEYS_NOT_COMPARED and
    keys ending in RECORD_KEY_SUFFIX_NOT_COMPARED: key -> (value in
    `recorded`, value in `trained`; '<absent>' for a missing key). The keys
    of RECORD_KEYS_PRESENCE_COMPARED differ only when one record has them and
    the other not ('<present>' for a value).
    """
    differences = {}
    for key in sorted(set(recorded) | set(trained)):
        if (key in RECORD_KEYS_NOT_COMPARED
                or key.endswith(RECORD_KEY_SUFFIX_NOT_COMPARED)):
            continue
        first, second = recorded.get(key, _ABSENT), trained.get(key, _ABSENT)
        if key in RECORD_KEYS_PRESENCE_COMPARED:
            if (first is _ABSENT) != (second is _ABSENT):
                differences[key] = tuple(
                    '<absent>' if value is _ABSENT else '<present>'
                    for value in (first, second))
            continue
        if first != second:
            differences[key] = tuple('<absent>' if value is _ABSENT else value
                                     for value in (first, second))
    return differences


def check_eval_tokenization(data_config, logger,
                            trained_tokenized_data_folder_path=None,
                            read_record=None, reconcile=None) -> dict:
    """
    Refuse to score a run on a tokenized dataset other than its training data
    unless that dataset was tokenized exactly as the training data, e.g. a
    mini-corpus run of the corpus ablation campaign scored on xhs1022
    tokenized with the run's tokenization (submit_xhs1022_ablation_eval.py:
    TOKENIZED_DATA). The dataset must have a tokenizer record, and TERRA's
    `reconcile_tokenizer_params` must accept the run's `data` config with it:
    tokenizer type, normalization methods, the optional settings the config
    states (tie-break, gcrd constants, ...), the norm-factor and pf-target
    files by sha256, the gene panel registry and the layout the model reads.
    When the training dataset `trained_tokenized_data_folder_path` has a
    tokenizer record too, the two records must also agree key by key
    (`tokenizer_record_differences`: everything but file paths and the TERRA
    version), e.g. in the token dictionary (sha256), the tokenizer,
    model_input_size and n_neighs, which reconcile_tokenizer_params does not
    compare for every tokenizer; of the statistics of other files (TERRA's
    file_statistics_folder_path: a mini-corpus training dataset normalized
    with those of its full source sections, the evaluation set with those of
    its sections) both records must have them or neither. Every error names
    both datasets.
    `data_config` (with the evaluation dataset as tokenized_data_folder_path)
    is not changed. Returns the evaluation dataset's record.
    """
    import copy

    if read_record is None or reconcile is None:
        from terra.tokenizers.params import (read_tokenizer_params,
                                             reconcile_tokenizer_params)
        read_record = read_record or read_tokenizer_params
        reconcile = reconcile or reconcile_tokenizer_params
    dataset_path = data_config.get('tokenized_data_folder_path')
    trained_path = trained_tokenized_data_folder_path
    recorded = read_record(dataset_path) if dataset_path else None
    if recorded is None:
        raise ValueError(
            f"The evaluation dataset '{dataset_path}' has no tokenizer record "
            f'({TOKENIZER_PARAMS_FILE}), so it cannot be checked against the '
            f"run's training data '{trained_path}'. Score the run on its "
            'training data, or on a dataset tokenized with its tokenization '
            'by a TERRA that writes the record.')
    try:
        # Raises a ValueError that names every setting that differs
        reconcile(copy.deepcopy(data_config))
    except ValueError as error:
        raise ValueError(
            f"The evaluation dataset '{dataset_path}' is not tokenized as the "
            f"run's training data '{trained_path}' (TERRA's "
            f"reconcile_tokenizer_params with the run's data config): {error}"
        ) from error
    trained = read_record(trained_path) if trained_path else None
    if trained is None:
        logger.warning(
            f"The run's training data '{trained_path}' have no tokenizer "
            f"record: the evaluation dataset '{dataset_path}' is checked "
            "against the run's data config only.")
    else:
        differences = tokenizer_record_differences(recorded, trained)
        if differences:
            raise ValueError(
                f"The evaluation dataset '{dataset_path}' is not tokenized as "
                f"the run's training data '{trained_path}': their tokenizer "
                f'records ({TOKENIZER_PARAMS_FILE}) differ in '
                f'{sorted(differences)} ('
                + '; '.join(f'{key}: evaluation {first!r}, training '
                            f'{second!r}'
                            for key, (first, second) in differences.items())
                + ').')
    logger.info(f"The evaluation dataset '{dataset_path}' is tokenized as the "
                f"run's training data '{trained_path}' (its tokenizer record "
                "matches the run's data config"
                + (" and the training data's record)." if trained is not None
                   else ').'))
    return recorded


def raw_data_h5ad(folder, dataset_ids) -> str | None:
    """
    The first .h5ad file that TERRA's collect_adata_from_folder
    (terra.utils.embedding), which infer() calls after inference for the
    cells' metadata, reads from `folder` for `dataset_ids`: it walks the
    folder following links and reads the .h5ad files of the folders whose
    last path part, up to its first '-', contains one of the ids (all
    folders without ids). None if it reads none (it would then fail with
    'No objects to concatenate'), e.g. for a folder given with a trailing
    '/' that holds the files itself, or for the run's own metadata folder
    of a mini-corpus run.
    """
    if not folder:
        return None
    for subdir, _, files in os.walk(str(folder), followlinks=True):
        if dataset_ids and not any(
                dataset_id in subdir.split('/')[-1].split('-')[0]
                for dataset_id in dataset_ids):
            continue
        for file in sorted(files):
            if file.endswith('.h5ad'):
                return os.path.join(subdir, file)
    return None


def check_raw_data_folder(folder, dataset_ids, logger=None) -> str:
    """
    Refuse a metadata folder (data.raw_data_folder_path) from which
    `raw_data_h5ad` finds no file, before inference instead of after it.
    Returns the first file found.
    """
    found = raw_data_h5ad(folder, dataset_ids)
    if found is None:
        raise ValueError(
            f"The metadata folder '{folder}' (data.raw_data_folder_path, or "
            '--overwrite_raw_data_folder_path / RAW_DATA) holds no .h5ad file '
            f'that TERRA reads for the dataset ids {sorted(dataset_ids)}: '
            "collect_adata_from_folder reads the cells' labels after inference "
            'from the .h5ad files of folders whose last path part, up to its '
            "first '-', contains a dataset id (links followed), and would "
            'find none. For a mini-corpus run of a corpus ablation campaign, '
            'RAW_DATA is the silver folder of its evaluation dataset '
            '(submit_xhs1022_ablation_eval.py sets it).')
    if logger is not None:
        logger.info(f"Metadata of the evaluated cells: '{folder}' (e.g. "
                    f'{found}).')
    return found


def checkpoint_identity(path) -> dict | None:
    """
    The checkpoint file `path` resolves to (links followed): its real path,
    size in bytes and modification time (local time, ISO 8601 in seconds),
    as the xhs1022 scores record keeps it (record['checkpoint']) and
    submit_xhs1022_ablation_eval.py / summarize_xhs1022_ablation.py compare
    it with the run's last checkpoint. None if the file does not exist.
    """
    from datetime import datetime

    real_path = os.path.realpath(str(path))
    if not os.path.isfile(real_path):
        return None
    stat = os.stat(real_path)
    return {'path': real_path, 'bytes': int(stat.st_size),
            'mtime': datetime.fromtimestamp(stat.st_mtime).isoformat(
                timespec='seconds'),
            # Seconds since the epoch: the same on hosts in other time zones
            'mtime_epoch': int(stat.st_mtime)}


def _checkpoint_key(record) -> tuple:
    try:
        size = int(record.get('bytes'))
    except (TypeError, ValueError):
        size = None
    return size, str(record.get('mtime'))


def same_checkpoint(first, second) -> bool:
    """Whether two `checkpoint_identity` records name the same file contents:
    the same size and modification time (the path can differ, e.g. another
    mount). The time is compared as seconds since the epoch when both records
    hold them (independent of the hosts' time zones), else as the local time
    of the records written before they did."""
    if not (isinstance(first, dict) and isinstance(second, dict)):
        return False
    if first.get('mtime_epoch') is not None and second.get('mtime_epoch') is not None:
        try:
            return (_checkpoint_key(first)[0] == _checkpoint_key(second)[0]
                    and int(first['mtime_epoch']) == int(second['mtime_epoch']))
        except (TypeError, ValueError):
            return False
    return _checkpoint_key(first) == _checkpoint_key(second)


# Entries of a cached inference result's uns (adata_<epoch>_<dataset>.h5ad)
# that name what it was computed from
CACHE_DATA_UNS_KEY = 'tokenized_data_folder_path'
CACHE_CHECKPOINT_UNS_KEY = 'checkpoint'


def cache_inputs(tokenized_data_folder_path, checkpoint) -> dict:
    """The uns entries of an inference result that name its inputs: the
    tokenized dataset and the checkpoint (`checkpoint_identity`)."""
    inputs = {CACHE_DATA_UNS_KEY: str(tokenized_data_folder_path)}
    if checkpoint is not None:
        inputs[CACHE_CHECKPOINT_UNS_KEY] = dict(checkpoint)
    return inputs


def cached_inputs_problem(uns, tokenized_data_folder_path,
                          checkpoint) -> str | None:
    """
    Why a cached inference result cannot be reused for an evaluation of
    `tokenized_data_folder_path` with `checkpoint` (`checkpoint_identity`):
    its uns (`cache_inputs`) names another tokenized dataset or another
    checkpoint (bytes, mtime). None when it names the same, or names none (a
    result cached before they were recorded is reused, as before).
    """
    cached_path = uns.get(CACHE_DATA_UNS_KEY)
    if cached_path is not None and not _same_path(cached_path,
                                                  tokenized_data_folder_path):
        return (f"computed from the tokenized data '{cached_path}', not "
                f"'{tokenized_data_folder_path}'")
    cached_checkpoint = uns.get(CACHE_CHECKPOINT_UNS_KEY)
    if (cached_checkpoint is not None and checkpoint is not None
            and not same_checkpoint(cached_checkpoint, checkpoint)):
        size, mtime = (_checkpoint_key(cached_checkpoint)
                       if isinstance(cached_checkpoint, dict)
                       else (None, None))
        return (f'computed with a checkpoint of {size} bytes from {mtime}, '
                f"not {checkpoint['bytes']} bytes from {checkpoint['mtime']}")
    return None

# The Leiden protocol of the benchmarks: for each k of the grid, the lowest
# resolution 0.01, 0.02, ... that gives exactly k clusters; scores per k and
# their mean over the grid
LEIDEN_K_GRID = (3, 5, 10, 15, 20)
LEIDEN_K_GRID_FORMAT = 'terra_leiden_k_grid_v1'
LEIDEN_K_GRID_STEP = 0.01
LEIDEN_K_GRID_MAX_RESOLUTION = 5.0
LEIDEN_K_GRID_STOP_AFTER = 10
# Worker processes of the scan (leiden_k_grid n_jobs; 1: the scan runs in this
# process). Each resolution's Leiden clustering is deterministic (scanpy's
# seed 0), so the workers give the clusterings the sequential scan gives
LEIDEN_K_GRID_JOBS = 1
# An idle worker takes the next resolution, up to this many per worker beyond
# the next one the scan takes, so that a slow resolution does not leave the
# other workers idle
LEIDEN_K_GRID_AHEAD = 4
# Seconds in which the workers used no CPU time while a resolution was
# pending, after which they count as hung and the scan goes on in this process
# (None: no limit). The CPU time is read from /proc, so only on Linux, and
# the seconds are counted in readings LEIDEN_K_GRID_POLL apart, so that a
# suspended job (LSF bstop) does not count as hung when it resumes
LEIDEN_K_GRID_STALL_TIMEOUT = 1800
# Seconds between two readings of the workers' CPU time
LEIDEN_K_GRID_POLL = 60
# A progress line every this many resolutions of the scan
LEIDEN_K_GRID_PROGRESS_EVERY = 25
# The graph of the parallel scan, inherited by its forked worker processes:
# (AnnData with the neighbors graph only, its neighbors key)
_K_GRID_GRAPH = None
# scanpy warns once per process that its default Leiden backend will change;
# the workers do not repeat it
_LEIDEN_BACKEND_WARNING = 'In the future, the default backend for leiden'


def _k_grid_graph(adata, emb_key):
    """An AnnData with only the cells and the neighbors graph `emb_key` of
    `adata` (uns entry and graph matrices): what sc.tl.leiden reads."""
    import anndata as ad
    graph = ad.AnnData(obs=pd.DataFrame(index=adata.obs_names.copy()))
    neighbors = dict(adata.uns[emb_key])
    for key in ('connectivities_key', 'distances_key'):
        if neighbors.get(key) in adata.obsp:
            graph.obsp[neighbors[key]] = adata.obsp[neighbors[key]]
    graph.uns[emb_key] = neighbors
    return graph


def _k_grid_leiden(resolution: float) -> tuple:
    """Worker of the parallel k-grid scan: scanpy's Leiden clustering of the
    inherited graph at `resolution`, called as the sequential scan calls it, as
    (cluster names, code per cell)."""
    import scanpy as sc
    graph, emb_key = _K_GRID_GRAPH
    sc.tl.leiden(graph, neighbors_key=emb_key, key_added='_k_grid_scan',
                 resolution=resolution)
    clusters = graph.obs['_k_grid_scan']
    return list(clusters.cat.categories), clusters.cat.codes.to_numpy()


def _k_grid_worker(connection, inherited) -> None:
    """A worker process of the parallel scan: clusters each resolution it
    receives through `connection` (`_k_grid_leiden`) and sends back
    ('clusters', clustering) or ('error', traceback), until the scan closes
    the pipe. `inherited`: the scan's ends of the pipes, closed here so that
    a worker sees the end of its pipe when the scan's process ends. An
    interrupt (Ctrl-C, LSF bkill) is left to the scan, which kills the
    workers."""
    import signal
    import traceback
    import warnings
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    for other in inherited:
        other.close()
    warnings.filterwarnings('ignore', category=FutureWarning,
                            message=_LEIDEN_BACKEND_WARNING)
    while True:
        try:
            resolution = connection.recv()
        except (EOFError, OSError):
            return
        try:
            reply = ('clusters', _k_grid_leiden(resolution))
        except Exception:  # noqa: BLE001 (sent to the scan, which goes on in its process)
            reply = ('error', traceback.format_exc())
        try:
            connection.send(reply)
        except (OSError, ValueError):
            return


def _start_k_grid_workers(n_workers: int) -> list:
    """`n_workers` forked worker processes of the parallel scan, each with a
    pipe of its own (so a worker that dies holds no lock the others need), as
    [process, the scan's end of its pipe, index of the resolution it is
    clustering or None]."""
    import multiprocessing
    import signal
    import threading
    context = multiprocessing.get_context('fork')
    workers = []
    # A SIGINT during a fork would be raised in CPython's at-fork callbacks
    # (logging's), which swallow it, or end a worker before it ignores
    # SIGINT: while forking, the main thread only records it, and the
    # handler it had gets it afterwards
    interrupted = []
    handler = (signal.getsignal(signal.SIGINT)
               if threading.current_thread() is threading.main_thread()
               else None)
    if callable(handler):
        signal.signal(signal.SIGINT, lambda *_: interrupted.append(True))
    try:
        try:
            for _ in range(n_workers):
                connection, child_end = context.Pipe()
                inherited = [connection] + [worker[1] for worker in workers]
                try:
                    process = context.Process(
                        target=_k_grid_worker, daemon=True,
                        args=(child_end, inherited))
                    process.start()
                except BaseException:
                    connection.close()
                    raise
                finally:
                    child_end.close()
                workers.append([process, connection, None])
        finally:
            if callable(handler):
                signal.signal(signal.SIGINT, handler)
        if interrupted:
            handler(signal.SIGINT, None)
    except BaseException:
        _stop_k_grid_workers(workers)
        raise
    return workers


def _stop_k_grid_workers(workers: list) -> None:
    """Kill the worker processes of the parallel scan and close their pipes."""
    for process, _, _ in workers:
        process.kill()
    for process, connection, _ in workers:
        process.join()
        process.close()
        connection.close()


def _cpu_seconds(processes) -> float | None:
    """User and system CPU seconds the `processes` have used, from /proc; None
    where /proc cannot be read (not Linux)."""
    try:
        ticks = os.sysconf('SC_CLK_TCK')
        total = 0
        for process in processes:
            with open(f'/proc/{process.pid}/stat') as handle:
                fields = handle.read().rsplit(')', 1)[1].split()
            total += int(fields[11]) + int(fields[12])
    except (OSError, ValueError, IndexError):
        return None
    return total / ticks


def _scan_in_workers(adata, emb_key, resolutions, n_jobs, take,
                     stall_timeout, poll) -> tuple:
    """
    Cluster `resolutions` in `n_jobs` forked worker processes and pass the
    clusterings to `take` in order until it stops the scan. An idle worker
    gets the next resolution, up to LEIDEN_K_GRID_AHEAD per worker beyond the
    next one to take. Returns (rest, finished, reason): ([], {}, None) when
    the scan ended here; otherwise the workers stopped for `reason` (a worker
    died or failed, they used no CPU time for `stall_timeout` seconds while a
    resolution was pending, or they could not be started; each is printed as
    a WARNING), and the caller scans `rest` in its process, reusing
    `finished` (resolution -> clustering the workers had finished). The
    workers are killed when the scan ends either way.
    """
    global _K_GRID_GRAPH
    from multiprocessing.connection import wait
    if not resolutions:
        return [], {}, None
    finished = {}
    index = 0

    def stopped(reason):
        print(f'WARNING Leiden k-grid: {reason}; the scan goes on in this '
              f'process from resolution {resolutions[index]}, reusing the '
              f'clusterings the workers finished', flush=True)
        return (resolutions[index:],
                {resolutions[i]: clusters for i, clusters in finished.items()},
                reason)

    _K_GRID_GRAPH = (_k_grid_graph(adata, emb_key), emb_key)
    workers = []
    try:
        try:
            workers = _start_k_grid_workers(min(n_jobs, len(resolutions)))
        except OSError as error:
            return stopped(f'the worker processes could not be started '
                           f'({error})')
        limit = n_jobs * LEIDEN_K_GRID_AHEAD
        sent = 0
        cpu, idle_readings = None, 0
        while index < len(resolutions):
            if index in finished:
                if take(resolutions[index], finished.pop(index)):
                    return [], {}, None
                index += 1
                continue
            for worker in workers:
                if (worker[2] is None
                        and sent < min(len(resolutions), index + limit)):
                    try:
                        worker[1].send(resolutions[sent])
                    except OSError as error:
                        return stopped(f'worker process {worker[0].pid} '
                                       f'ended ({error})')
                    worker[2], sent = sent, sent + 1
            ready = wait([worker[1] for worker in workers
                          if worker[2] is not None]
                         + [worker[0].sentinel for worker in workers],
                         timeout=poll)
            for worker in workers:
                if worker[2] is None or worker[1] not in ready:
                    continue
                resolution = resolutions[worker[2]]
                try:
                    kind, value = worker[1].recv()
                except (EOFError, OSError):
                    return stopped(f'worker process {worker[0].pid} ended '
                                   f'while clustering resolution '
                                   f'{resolution}')
                if kind == 'error':
                    return stopped(f'clustering resolution {resolution} '
                                   f'failed in worker process '
                                   f'{worker[0].pid}:\n{value.rstrip()}')
                names, codes = value
                finished[worker[2]] = pd.Categorical.from_codes(
                    codes, categories=names)
                worker[2] = None
                cpu, idle_readings = None, 0
            dead = [worker[0].pid for worker in workers
                    if worker[0].sentinel in ready]
            if dead:
                return stopped(f'worker process {dead[0]} ended')
            if ready or stall_timeout is None:
                continue
            # Readings without CPU progress are counted, not the time since the
            # last progress, so a suspended job does not count as hung
            used = _cpu_seconds([worker[0] for worker in workers])
            if used is None or cpu is None or used > cpu:
                cpu, idle_readings = used, 0
            else:
                idle_readings += 1
                if idle_readings * poll >= stall_timeout:
                    return stopped(f'the worker processes used no CPU time '
                                   f'for {stall_timeout:.0f} s')
        return [], {}, None
    finally:
        _stop_k_grid_workers(workers)
        _K_GRID_GRAPH = None


def leiden_k_grid(adata, emb_key, obs_col, k_grid=LEIDEN_K_GRID,
                  step=LEIDEN_K_GRID_STEP,
                  max_resolution=LEIDEN_K_GRID_MAX_RESOLUTION,
                  stop_after=LEIDEN_K_GRID_STOP_AFTER, leiden=None,
                  n_jobs=LEIDEN_K_GRID_JOBS,
                  stall_timeout=LEIDEN_K_GRID_STALL_TIMEOUT,
                  poll=LEIDEN_K_GRID_POLL) -> dict:
    """
    For each k of `k_grid`, the Leiden clustering of the neighbors graph
    `emb_key` at the lowest resolution step, 2 step, ... that gives exactly
    k clusters (scanpy's sc.tl.leiden with its defaults, as leiden_search
    calls it), scored against `adata.obs[obs_col]` (NMI arithmetic, ARI),
    and the mean of the scores over the matched k. The scan goes upwards
    until every k is matched, the number of clusters has been above
    max(k_grid) for `stop_after` resolutions in a row, or `max_resolution`.
    A k that no resolution of the scan gives exactly (the count jumps over
    it) is reported with the closest counts tried and no score, and the
    means are over the matched k (n_matched). The matched clusterings are
    kept as adata.obs['<emb_key>_emb_leiden_k<k>']. `leiden(adata,
    resolution, key)` replaces the scanpy call (tests; the scan then runs in
    this process). With `n_jobs` > 1, the resolutions are clustered in
    `n_jobs` forked worker processes (each with the graph only and a pipe of
    its own; an idle worker takes the next resolution) and taken in order,
    so the record and the kept clusterings are those of the sequential scan
    (each resolution's clustering is deterministic); clusterings past the
    end of the scan are discarded. If a worker dies or fails, the workers
    use no CPU time for `stall_timeout` seconds while a resolution is
    pending (checked every `poll` seconds, on Linux), or they cannot be
    started, the rest of the scan runs in this process, reusing the
    clusterings the workers finished (record: fallback_reason, and
    in_process_from, the first resolution clustered here, None when the
    workers' clusterings ended the scan). Prints a progress line every
    LEIDEN_K_GRID_PROGRESS_EVERY resolutions. Returns a record.
    """
    from sklearn.metrics.cluster import (adjusted_rand_score,
                                         normalized_mutual_info_score)
    grid = sorted({int(k) for k in k_grid})
    if not grid or grid[0] < 2:
        raise ValueError(f'The k grid needs numbers of clusters of at least 2, '
                         f'got {list(k_grid)!r}.')
    if int(n_jobs) < 1:
        raise ValueError(f'n_jobs must be at least 1, got {n_jobs!r}.')
    parallel = leiden is None and int(n_jobs) > 1
    if leiden is None:
        import scanpy as sc

        def leiden(data, resolution, key):
            sc.tl.leiden(data, neighbors_key=emb_key, key_added=key,
                         resolution=resolution)
    t0 = time.time()
    labels = adata.obs[obs_col].astype(str).to_numpy()
    scan_key = f'{emb_key}_emb_leiden_kgrid_scan'
    resolutions = [round(i * step, 6)
                   for i in range(1, int(round(max_resolution / step)) + 1)]
    found, tried = {}, []
    above = 0

    def take(resolution, clusters) -> bool:
        """One resolution of the scan, in order (`clusters`: its clustering,
        one category per cell); True when the scan stops."""
        nonlocal above
        n_clusters = int(pd.Series(clusters).nunique())
        tried.append((resolution, n_clusters))
        if n_clusters in grid and n_clusters not in found:
            cluster_key = f'{emb_key}_emb_leiden_k{n_clusters}'
            adata.obs[cluster_key] = clusters
            predicted = np.asarray(clusters).astype(str)
            found[n_clusters] = {
                'k': n_clusters, 'resolution': resolution,
                'cluster_key': cluster_key,
                'NMI': float(normalized_mutual_info_score(
                    labels, predicted, average_method='arithmetic')),
                'ARI': float(adjusted_rand_score(labels, predicted))}
        if len(tried) % LEIDEN_K_GRID_PROGRESS_EVERY == 0:
            print(f'Leiden k-grid: {len(tried)} resolutions (to {resolution}),'
                  f' {n_clusters} clusters, matched k {sorted(found)}, '
                  f'{time.time() - t0:.0f} s', flush=True)
        if len(found) == len(grid):
            return True
        above = above + 1 if n_clusters > grid[-1] else 0
        return above >= stop_after

    remaining, finished, reason = resolutions, {}, None
    if parallel:
        remaining, finished, reason = _scan_in_workers(
            adata, emb_key, resolutions, int(n_jobs), take, stall_timeout,
            poll)
    in_process_from = None
    for resolution in remaining:
        clusters = finished.pop(resolution, None)
        if clusters is None:
            if in_process_from is None:
                in_process_from = resolution
            leiden(adata, resolution, scan_key)
            clusters = adata.obs[scan_key].values
        if take(resolution, clusters):
            break
    if scan_key in adata.obs:
        del adata.obs[scan_key]
    per_k = []
    for k in grid:
        if k in found:
            per_k.append(found[k])
        else:
            closest = sorted(tried, key=lambda entry: (abs(entry[1] - k),
                                                       entry[0]))[:3]
            per_k.append({'k': k, 'resolution': None, 'cluster_key': None,
                          'NMI': None, 'ARI': None,
                          'closest': [{'resolution': resolution,
                                       'n_clusters': n}
                                      for resolution, n in closest]})
    matched = [entry for entry in per_k if entry['resolution'] is not None]
    return {
        'format': LEIDEN_K_GRID_FORMAT,
        'k_grid': grid,
        'step': step,
        'max_resolution': max_resolution,
        'stop_after': stop_after,
        'n_calls': len(tried),
        'last_resolution': tried[-1][0] if tried else None,
        'seconds': round(time.time() - t0, 1),
        'n_jobs': int(n_jobs) if parallel else 1,
        'in_process_from': in_process_from if parallel else None,
        'fallback_reason': reason,
        'per_k': per_k,
        'n_matched': len(matched),
        'NMI_mean': (float(np.mean([entry['NMI'] for entry in matched]))
                     if matched else None),
        'ARI_mean': (float(np.mean([entry['ARI'] for entry in matched]))
                     if matched else None),
    }


def score_niches(adata, emb_key, use_rep, obs_col, method='kmeans',
                 groups=None, batch_key='batch', cluster=None, k_grid=None,
                 k_grid_kwargs=None, **cluster_kwargs) -> list[dict]:
    """
    NMI (arithmetic) and ARI of a clustering of `adata.obsm[use_rep]` against
    `adata.obs[obs_col]`, as test_model_checkpoint.py scores the benchmark
    datasets (`cluster_embedding`, same arguments): for all cells (scope
    'all') and, for each group of `groups` (name -> batch numbers, as in
    `adata.obs[batch_key]`), for the group's cells clustered on their own,
    so that every scope has as many clusters as labels among its cells. With
    method 'leiden' the neighbors graph `emb_key` of `use_rep` is built for
    each group from its own cells (and for all cells if missing; a graph
    `adata` already has is used for all cells only). `cluster` replaces
    `cluster_embedding` (tests). With `k_grid` (e.g. LEIDEN_K_GRID), each
    scope is also scored with the benchmarks' Leiden protocol on the same
    graph (`leiden_k_grid`, with `k_grid_kwargs`). Returns one record per
    scope, in order: scope, n_cells, n_labels, cluster_key, NMI, ARI,
    clustering (the record of the clustering) and, with `k_grid`,
    leiden_k_grid (its record).
    """
    from sklearn.metrics.cluster import (adjusted_rand_score,
                                         normalized_mutual_info_score)
    cluster = cluster or cluster_embedding
    batches = pd.to_numeric(adata.obs[batch_key], errors='raise').astype(int)
    scopes = [('all', None)]
    scopes += [(name, {int(batch) for batch in members})
               for name, members in (groups or {}).items()]
    records = []
    for scope, members in scopes:
        if members is None:
            subset = adata
        else:
            mask = batches.isin(members).to_numpy()
            if not mask.any():
                raise ValueError(f'No evaluated cell is in the {scope} batches '
                                 f'{sorted(members)}.')
            subset = adata[mask].copy()
            # The copy carries the graph of all cells (the 'all' scope's),
            # cut to the group: the group gets its own graph instead
            for graph_key in (f'{emb_key}_connectivities',
                              f'{emb_key}_distances'):
                if graph_key in subset.obsp:
                    del subset.obsp[graph_key]
            subset.uns.pop(emb_key, None)
        if ((method == 'leiden' or k_grid)
                and f'{emb_key}_connectivities' not in subset.obsp):
            import scanpy as sc
            sc.pp.neighbors(subset, n_neighbors=15, use_rep=use_rep,
                            key_added=emb_key)
        key, record = cluster(subset, emb_key, use_rep=use_rep,
                              obs_col=obs_col, method=method, **cluster_kwargs)
        labels = subset.obs[obs_col].astype(str).to_numpy()
        predicted = subset.obs[key].astype(str).to_numpy()
        scope_record = {
            'scope': scope,
            'n_cells': int(subset.n_obs),
            'n_labels': int(len(set(labels))),
            'cluster_key': key,
            'NMI': float(normalized_mutual_info_score(
                labels, predicted, average_method='arithmetic')),
            'ARI': float(adjusted_rand_score(labels, predicted)),
            'clustering': record,
        }
        if k_grid:
            scope_record['leiden_k_grid'] = leiden_k_grid(
                subset, emb_key, obs_col, k_grid=k_grid,
                **(k_grid_kwargs or {}))
        records.append(scope_record)
    return records
