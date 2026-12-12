"""
Submits the evaluations of a corpus ablation campaign's runs on the ablation evaluation set xhs1022
(test_model_checkpoint_epochs.lsf with DATASET_FLAGS=--include_xhs1022: the 36 held-out sections of xhs1022-55b_1p
with niche labels; summarize_xhs1022_ablation.py collects the scores). One GPU job per run on the inference queue,
named xhs1022_<run id>, for every selected manifest row that is trained (training_complete), has no current scores
with the clustering method and is not queued or running (bjobs states PEND, PROV, WAIT, RUN, PSUSP, USUSP, SSUSP,
UNKWN and ZOMBI, as submit_corpus_ablation_array.sh).

- Corpus rows (manifest source 'corpus') read the 36 sections from their training data, the tokenized corpus.
- Mini-corpus rows (source 'minicorpus') were trained on a re-tokenized mini-corpus that does not hold xhs1022. They
  read the sections tokenized with their tokenization: TOKENIZED_DATA = the run's tokenized_data_folder_path with
  the mini-corpus name replaced by --eval_dataset_name (terra-reproducibility review/minicorpus:
  prepare_xhs1022_eval_silver.py and submit_tokenization.sh with datasets/xhs1022_eval_minicorpus.env), and the cells'
  labels from RAW_DATA = <data directory>/silver/<eval dataset name> (the links to the sections' silver files). A row
  waits until that dataset is complete. Before submitting, its ablation_provenance.json must give the training
  dataset's code version, tokenization, token dictionary, norm factors and gcrd constants, have file statistics
  (file_statistics: the Seurat v3 / Pearson residual statistics of other files, ablation_pipeline/tokenize_dataset.py;
  their folders differ by design) exactly if the training dataset's has, and name exactly the linked sections; the
  cells per section of the silver record (xhs1022_eval_silver.json, n_cells) must be the corpus rows of the sections,
  i.e. the batch_counts of the test set record (<run>/ep<epoch>_xhs1022-55b_1p_test_set.json) of the first corpus row
  of the manifest that has one (without one, the cells are not compared: the script says so). In the job,
  test_model_checkpoint.py checks the TERRA tokenizer records (eval_utils.check_eval_tokenization).

States of a row:
- evaluated: <run>/ep<epoch>_xhs1022-55b_1p_niche_scores_<clustering>.json holds the scores of the run's last
  checkpoint (the record's checkpoint bytes and mtime are those of the file <write_tag>-latest.pth.tar resolves to;
  records without a checkpoint are taken as current) and, for a mini-corpus row, of its evaluation dataset;
- stale scores: to submit: the scores record names another checkpoint or, for a mini-corpus row, another tokenized
  dataset than the one computed now;
- evaluated without k-grid (legacy file name): to submit: only the older ep<epoch>_xhs1022-55b_1p_niche_scores.json
  (no Leiden k-grid; summarize_xhs1022_ablation.py uses it in the k-means tables until it is replaced);
- queued or running;
- failed (job N, log <path>): the script submitted the row (<run>/xhs1022_ep<epoch>_<clustering>_submitted.json),
  the job is no longer queued and wrote no scores after that; submitted again only with --resubmit_failed;
- to submit;
- waiting for evaluation data (mini-corpus rows, with the reason);
- not trained.

The run folder's last checkpoint is read as epoch --epoch (link <write_tag>-ep<epoch>.pth.tar ->
<write_tag>-latest.pth.tar, made when a job is submitted; the run's optimization.epochs must be --epoch + 1).
Job settings: per row COHORT_NAME, LOAD_TIMESTAMP, WRITE_TAG, TOKENIZED_DATA and RAW_DATA; for every row EPOCHS,
DATASET_FLAGS, EVAL_FILES, CLUSTERING, TERRA_SRC (--terra_src, absolute), ARTIFACTS_FOLDER (--artifacts_root,
absolute), EXTRA_FLAGS (--extra_flags) and TERRA_REF='', TRAINING_GENES=auto, EVAL_FILES_FOLDER='', KMEANS_THREADS=2,
LEIDEN_MAX_ITERATIONS=50, LEIDEN_K_GRID_JOBS=10 (worker processes of the Leiden k-grid scan, same results as one at a
time), so that no variable of the job script comes from the submitting shell. Logs:
../../logs/inference/test_model_checkpoint/xhs1022_<run id>_<job id>.out and .err.
--dry_run prints the job settings and the state of every selected row, and submits and links nothing. Run it from
anywhere on the head node of the GPU cluster; jobs are submitted from this folder (the job script's relative log and
script paths).

Usage:
```bash
python submit_xhs1022_ablation_eval.py \
    --artifact_folder_path /nfs/team361/sb75/terra-reproducibility/artifacts/corpus0p1_ablation \
    --terra_src /nfs/team361/sb75/retok_checks/review_panel_subsampling/terra_f025864e/src \
    [--select base,masking_ratio | --select 1-21,68] [--clustering kmeans] [--max_submit 16] [--resubmit_failed] \
    [--extra_flags=--cache_adata] [--dry_run]
```
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from eval_utils import checkpoint_identity, same_checkpoint, write_json

HERE = Path(__file__).resolve().parent
JOB_SCRIPT = 'test_model_checkpoint_epochs.lsf'
LOG_FOLDER = Path('../../logs/inference/test_model_checkpoint')
DATASET_NAME = 'xhs1022-55b_1p'
DEFAULT_ARTIFACTS_ROOT = '/nfs/team361/sb75/terra-reproducibility/artifacts'
DEFAULT_MINICORPUS_NAME = 'hst_corpus_110m_train_sub0p1pct_knn10'
DEFAULT_EVAL_DATASET_NAME = 'xhs1022_heldout36'
EVAL_SILVER_RECORD = 'xhs1022_eval_silver.json'
PROVENANCE_FILE_NAME = 'ablation_provenance.json'
TOKENIZER_PARAMS_FILE = 'terra_tokenizer_params.json'
# Provenance keys a mini-corpus run's evaluation dataset must share with its training dataset
SHARED_PROVENANCE_KEYS = ('code_version', 'tokenization', 'token_dictionary_md5', 'norm_factor_md5', 'gcrd_constants')
# Provenance key of a dataset tokenized with the Seurat v3 / Pearson residual statistics of other files (the folder and
# record of the statistics: of the full source sections for a mini-corpus training dataset, of the sections themselves
# for the evaluation set): an evaluation dataset must have one exactly if the run's training dataset has
FILE_STATISTICS_KEY = 'file_statistics'
XHS1022_SECTIONS = [f'1022_batch{batch}' for batch in list(range(0, 20)) + list(range(22, 38))]
# bjobs states of an unfinished job (as submit_corpus_ablation_array.sh): a job in UNKWN or ZOMBI may still run
QUEUED_STATES = ('PEND', 'PROV', 'WAIT', 'RUN', 'PSUSP', 'USUSP', 'SSUSP', 'UNKWN', 'ZOMBI')
# Variables of the job script that no row sets, pinned to its defaults so that none comes from the submitting shell
# (EXTRA_FLAGS: --extra_flags)
PINNED_JOB_SETTINGS = {'TERRA_REF': '', 'TRAINING_GENES': 'auto', 'EVAL_FILES_FOLDER': '', 'KMEANS_THREADS': '2',
                       'LEIDEN_MAX_ITERATIONS': '50', 'LEIDEN_K_GRID_JOBS': '10'}
SUBMISSION_FORMAT = 'terra_xhs1022_submission_v1'

EVALUATED = 'evaluated'
QUEUED = 'queued or running'
TO_SUBMIT = 'to submit'
STALE = 'stale scores: to submit'
LEGACY = 'evaluated without k-grid (legacy file name): to submit'
FAILED = 'failed'
RESUBMIT = 'failed: to submit again'
WAITING = 'waiting for evaluation data'
NOT_TRAINED = 'not trained'
SUBMITTED = 'submitted'
SUBMITTABLE = (TO_SUBMIT, STALE, LEGACY, RESUBMIT)
STATES = (EVALUATED, QUEUED, TO_SUBMIT, STALE, LEGACY, RESUBMIT, FAILED, WAITING, NOT_TRAINED)


def job_name(run_id: str) -> str:
    return f'xhs1022_{run_id}'


def parse_selection(spec: str) -> tuple[set, set]:
    """'1-8,12,base,masking_ratio' -> ({1, ..., 8, 12}, {'base', 'masking_ratio'}): row numbers and names."""
    numbers, names = set(), set()
    for part in (part.strip() for part in spec.split(',') if part.strip()):
        first, dash, last = part.partition('-')
        if first.isdigit() and (not dash or last.isdigit()):
            numbers.update(range(int(first), int(last or first) + 1))
        else:
            names.add(part)
    return numbers, names


def select_rows(rows: list[dict], spec: str) -> list[dict]:
    """The manifest rows whose row number, category or variant is in `spec` (all rows for an empty spec)."""
    if not spec.strip():
        return rows
    numbers, names = parse_selection(spec)
    known = {row['category'] for row in rows} | {row['variant'] for row in rows}
    unknown = sorted(names - known)
    if unknown:
        raise ValueError(f'--select names no category or variant {unknown} of the manifest.')
    selected = [row for row in rows if int(row['index']) in numbers or row['category'] in names
                or row['variant'] in names]
    if not selected:
        raise ValueError(f'--select {spec!r} selects no manifest row.')
    return selected


def read_manifest(manifest_file_path: Path) -> list[dict]:
    with open(manifest_file_path) as file:
        rows = list(csv.DictReader(file, delimiter='\t'))
    required = ('index', 'run_id', 'category', 'variant', 'run_folder_path', 'source')
    missing = [column for column in required if column not in (rows[0] if rows else {})]
    if not rows or missing:
        raise ValueError(f'{manifest_file_path} has no rows or lacks the columns {missing}.')
    return rows


def queued_job_names() -> set | None:
    """Names of the user's unfinished LSF jobs (array suffixes removed); None without bjobs."""
    if shutil.which('bjobs') is None:
        return None
    result = subprocess.run(['bjobs', '-o', 'job_name stat', '-noheader'], capture_output=True, text=True)
    output = result.stdout + result.stderr
    if result.returncode != 0 and 'No unfinished job found' not in output:
        raise RuntimeError(f'bjobs failed ({result.returncode}): {output.strip()[-500:]}')
    names = set()
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1] in QUEUED_STATES:
            names.add(parts[0].split('[', 1)[0])
    return names


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


# Shared with summarize_xhs1022_ablation.py: the scores of a row and whether they are current

def scores_file_names(epoch_tag: str, clustering: str, dataset_name: str = DATASET_NAME) -> tuple[str, str]:
    """The scores record of test_model_checkpoint.py --include_xhs1022 per clustering method, and the older name
    without the method (no Leiden k-grid)."""
    return (f'{epoch_tag}_{dataset_name}_niche_scores_{clustering}.json',
            f'{epoch_tag}_{dataset_name}_niche_scores.json')


def read_scores(run_folder_path: Path, epoch_tag: str, clustering: str,
                dataset_name: str = DATASET_NAME) -> tuple[dict | None, Path | None, bool]:
    """The run's scores record of this clustering method, its file and whether the file has the older name (read
    only if its record has this method); (None, None, False) without one."""
    for legacy, name in enumerate(scores_file_names(epoch_tag, clustering, dataset_name)):
        path = Path(run_folder_path) / name
        if path.is_file():
            record = json.loads(path.read_text())
            if record.get('dataset') != dataset_name:
                raise ValueError(f"{path} holds the scores of {record.get('dataset')!r}, not {dataset_name!r}.")
            if record.get('clustering') == clustering:
                return record, path, bool(legacy)
    return None, None, False


def read_params(run_folder_path: Path) -> dict:
    with open(Path(run_folder_path) / 'params.yaml') as file:
        return yaml.safe_load(file) or {}


def write_tag_of(params: dict) -> str:
    return (params.get('state') or {}).get('write_tag') or 'terra'


def eval_dataset_path(trained_path: Path, minicorpus_name: str, eval_dataset_name: str) -> Path:
    """<D>/gold/<tokenizer>/<mini>/<mini>_<tokenization>.dataset -> <D>/gold/<tokenizer>/<eval>/<eval>_<...>.dataset"""
    if (trained_path.parent.name != minicorpus_name or not trained_path.name.startswith(f'{minicorpus_name}_')
            or trained_path.parents[2].name != 'gold'):
        raise ValueError(f"The run's tokenized data '{trained_path}' is not a dataset of the mini-corpus "
                         f"{minicorpus_name!r} (<data directory>/gold/<tokenizer>/{minicorpus_name}/"
                         f"{minicorpus_name}_<tokenization>.dataset).")
    return (trained_path.parents[1] / eval_dataset_name
            / f'{eval_dataset_name}{trained_path.name[len(minicorpus_name):]}')


def eval_data_of(row: dict, params: dict, minicorpus_name: str, eval_dataset_name: str) -> dict | None:
    """The evaluation data of a mini-corpus row: {'trained': its training data, 'tokenized': TOKENIZED_DATA, 'silver':
    RAW_DATA}; None for a corpus row (its training data and metadata folder)."""
    source = row.get('source') or 'corpus'
    if source == 'corpus':
        return None
    if source != 'minicorpus':
        raise ValueError(f"Row {row['index']} has the source {source!r}: corpus or minicorpus.")
    value = (params.get('data') or {}).get('tokenized_data_folder_path')
    trained_path = Path(os.path.expandvars(str(value)))
    if value is None or not trained_path.is_absolute():
        raise ValueError(f"Row {row['index']}: the run's tokenized data '{value}' is not an absolute path.")
    return {'trained': trained_path,
            'tokenized': eval_dataset_path(trained_path, minicorpus_name, eval_dataset_name),
            'silver': trained_path.parents[3] / 'silver' / eval_dataset_name}


def stale_reasons(record: dict, run_folder_path: Path, write_tag: str,
                  expected_tokenized_data: Path | None = None) -> list[str]:
    """Why a scores record does not hold the scores of the run's last checkpoint and evaluation data (empty: it
    does). Its checkpoint (bytes, mtime) must be the file <write_tag>-latest.pth.tar resolves to (a record without a
    checkpoint, or a run folder without that file, is not compared); with `expected_tokenized_data` (mini-corpus rows:
    the dataset computed now), its data.tokenized_data_folder_path must be that dataset."""
    reasons = []
    recorded = record.get('checkpoint')
    current = checkpoint_identity(Path(run_folder_path) / f'{write_tag}-latest.pth.tar')
    if recorded is not None and current is not None and not same_checkpoint(recorded, current):
        recorded = recorded if isinstance(recorded, dict) else {}
        reasons.append(f"scored with a checkpoint of {recorded.get('bytes')} bytes from {recorded.get('mtime')}, but "
                       f"{write_tag}-latest.pth.tar is {current['bytes']} bytes from {current['mtime']}")
    if expected_tokenized_data is not None:
        used = (record.get('data') or {}).get('tokenized_data_folder_path')
        if used is None or os.path.normpath(str(used)) != os.path.normpath(str(expected_tokenized_data)):
            reasons.append(f'scored on the tokenized data {used}, not on {expected_tokenized_data}')
    return reasons


def corpus_cell_counts(rows: list[dict], epoch_tag: str,
                       dataset_name: str = DATASET_NAME) -> tuple[dict | None, Path | None]:
    """Cells per section of the evaluation set among the corpus rows: the batch_counts of the test set record
    (<run>/<epoch>_<dataset>_test_set.json, written by the evaluation) of the first corpus row of the manifest whose
    record was read from its training data, and that file; (None, None) without one."""
    for row in rows:
        if (row.get('source') or 'corpus') != 'corpus':
            continue
        run_folder_path = Path(row['run_folder_path'])
        path = run_folder_path / f'{epoch_tag}_{dataset_name}_test_set.json'
        record = read_json(path)
        counts = (record or {}).get('batch_counts')
        if not isinstance(counts, dict) or not counts:
            continue
        params = read_params(run_folder_path) if (run_folder_path / 'params.yaml').is_file() else {}
        trained = (params.get('data') or {}).get('tokenized_data_folder_path')
        used = record.get('tokenized_data_folder_path')
        if trained is None or used is None or (os.path.normpath(os.path.expandvars(str(trained)))
                                               != os.path.normpath(str(used))):
            continue
        return {str(batch): int(n) for batch, n in counts.items()}, path
    return None, None


def cell_count_problems(silver_record: dict, counts: dict | None, counts_path: Path | None) -> list[str]:
    """The sections whose cells in the silver record (n_cells: the cells passing the filter) are not the corpus rows of
    the section (`corpus_cell_counts`); nothing to compare without `counts`."""
    if counts is None:
        return []
    differing = []
    for section in XHS1022_SECTIONS:
        n_silver = (silver_record['sections'].get(section) or {}).get('n_cells')
        n_corpus = counts.get(section, 0)
        if n_silver is None or int(n_silver) != int(n_corpus):
            differing.append(f'{section} {n_silver} (corpus {n_corpus})')
    if not differing:
        return []
    return [f"{len(differing)} linked sections hold other cells (n_cells of {EVAL_SILVER_RECORD}) than the corpus rows "
            f"of the sections (batch_counts of {counts_path}): {', '.join(differing[:5])}"
            + (', ...' if len(differing) > 5 else '')]


def eval_data_problems(trained_path: Path, dataset_path: Path, silver_folder_path: Path,
                       reference: tuple = (None, None)) -> list[str]:
    """Why the evaluation dataset of a mini-corpus run cannot be used yet (empty: it can). `reference`: the corpus
    rows' cells per section (`corpus_cell_counts`)."""
    silver_record = read_json(silver_folder_path / EVAL_SILVER_RECORD)
    if silver_record is None:
        return [f'no {silver_folder_path / EVAL_SILVER_RECORD} (prepare_xhs1022_eval_silver.py)']
    if sorted(silver_record.get('sections', {})) != sorted(XHS1022_SECTIONS):
        return [f'{silver_folder_path} links other sections than the 36 of the evaluation set']
    problems = cell_count_problems(silver_record, *reference)
    if not dataset_path.is_dir():
        return problems + [f'no {dataset_path} (submit_tokenization.sh with datasets/xhs1022_eval_minicorpus.env)']
    provenance = read_json(dataset_path / PROVENANCE_FILE_NAME)
    if provenance is None or not (dataset_path / TOKENIZER_PARAMS_FILE).is_file():
        return problems + [f'{dataset_path} has no {PROVENANCE_FILE_NAME} or {TOKENIZER_PARAMS_FILE}']
    linked = sorted(f'{section}.h5ad' for section in silver_record['sections'])
    if sorted(provenance.get('silver_file_md5s', {})) != linked:
        problems.append(f'{dataset_path} was not tokenized from the {len(linked)} linked sections')
    trained_provenance = read_json(trained_path / PROVENANCE_FILE_NAME)
    if trained_provenance is None:
        problems.append(f"the run's training data {trained_path} have no {PROVENANCE_FILE_NAME} to compare with")
    else:
        differing = [key for key in SHARED_PROVENANCE_KEYS if provenance.get(key) != trained_provenance.get(key)]
        if differing:
            problems.append(f"{dataset_path} differs from the run's training data in {differing}: not tokenized "
                            'as the training data')
        with_statistics = bool(provenance.get(FILE_STATISTICS_KEY))
        if with_statistics != bool(trained_provenance.get(FILE_STATISTICS_KEY)):
            problems.append(f"{dataset_path} was tokenized {'with' if with_statistics else 'without'} file statistics "
                            f"({FILE_STATISTICS_KEY} of {PROVENANCE_FILE_NAME}), the run's training data "
                            f"{'without' if with_statistics else 'with'} them: not tokenized as the training data")
    return problems


def cohort_of(run_folder_path: Path, artifacts_root: str) -> str:
    """COHORT_NAME of a run folder: its parent relative to the artifacts root (as written, else resolved)."""
    for parent, root in ((os.path.abspath(run_folder_path.parent), os.path.abspath(artifacts_root)),
                         (run_folder_path.parent.resolve(), Path(artifacts_root).resolve())):
        try:
            return str(Path(parent).relative_to(root))
        except ValueError:
            continue
    raise ValueError(f'{run_folder_path} is not below --artifacts_root {artifacts_root}, where '
                     'test_model_checkpoint.py reads the runs.')


def job_settings(args) -> dict:
    """The job script's variables that are the same for every row (all that no row sets)."""
    return {'EPOCHS': str(args.epoch), 'DATASET_FLAGS': '--include_xhs1022', 'EVAL_FILES': 'auto',
            'CLUSTERING': args.clustering, 'TERRA_SRC': args.terra_src, 'ARTIFACTS_FOLDER': args.artifacts_root,
            **PINNED_JOB_SETTINGS, 'EXTRA_FLAGS': args.extra_flags}


def submission_path(run_folder_path: Path, epoch: int, clustering: str) -> Path:
    """The record of the row's last submission by this script."""
    return Path(run_folder_path) / f'xhs1022_ep{epoch}_{clustering}_submitted.json'


def log_arguments(run_id: str) -> tuple[str, str]:
    """bsub -o / -e of a row's job (relative to this folder; %J: the job id)."""
    return (str(LOG_FOLDER / f'xhs1022_{run_id}_%J.out'), str(LOG_FOLDER / f'xhs1022_{run_id}_%J.err'))


def row_state(row: dict, args, queued: set, reference: tuple = (None, None)) -> dict:
    """The state of a manifest row and, for a row to submit, its job's settings."""
    run_folder_path = Path(row['run_folder_path'])
    state = {'row': row, 'state': None, 'label': '', 'detail': '', 'env': None}
    if not (run_folder_path / 'training_complete').is_file():
        return {**state, 'state': NOT_TRAINED}
    params = read_params(run_folder_path)
    write_tag = write_tag_of(params)
    data = eval_data_of(row, params, args.minicorpus_name, args.eval_dataset_name)
    record, scores_path, legacy = read_scores(run_folder_path, f'ep{args.epoch}', args.clustering)
    stale = (stale_reasons(record, run_folder_path, write_tag, data['tokenized'] if data else None)
             if record is not None else [])
    if record is not None and not stale and not legacy:
        return {**state, 'state': EVALUATED}
    if job_name(row['run_id']) in queued:
        return {**state, 'state': QUEUED}
    # Submitted by this script, no longer queued, and no scores written since: the job failed
    submission = read_json(submission_path(run_folder_path, args.epoch, args.clustering))
    failed = submission is not None and (
        scores_path is None or scores_path.stat().st_mtime < float(submission.get('submitted_epoch_seconds') or 0))
    if failed:
        state['label'] = (f"failed (job {submission.get('job_id') or '?'}, log "
                          f"{submission.get('stderr_log') or '?'})")
        if not args.resubmit_failed:
            return {**state, 'state': FAILED, 'detail': 'submitted again only with --resubmit_failed'}
        state['label'] += ': to submit again'

    epochs = (params.get('optimization') or {}).get('epochs')
    if epochs is not None and int(epochs) != args.epoch + 1:
        raise ValueError(f"Row {row['index']} ({row['run_id']}) was trained for {epochs} epochs: its last checkpoint "
                         f'is not epoch {args.epoch} (--epoch).')
    if not (run_folder_path / f'{write_tag}-latest.pth.tar').exists():
        raise FileNotFoundError(f'{run_folder_path} is trained but has no {write_tag}-latest.pth.tar.')
    env = {'COHORT_NAME': cohort_of(run_folder_path, args.artifacts_root), 'LOAD_TIMESTAMP': run_folder_path.name,
           'WRITE_TAG': write_tag, **job_settings(args), 'TOKENIZED_DATA': '', 'RAW_DATA': ''}
    details = list(stale)
    if data is not None:
        problems = eval_data_problems(data['trained'], data['tokenized'], data['silver'], reference)
        if problems:
            return {**state, 'state': WAITING, 'label': '', 'detail': '; '.join(problems)}
        env.update(TOKENIZED_DATA=str(data['tokenized']), RAW_DATA=str(data['silver']))
        details.append(str(data['tokenized']))
    kind = RESUBMIT if failed else STALE if stale else LEGACY if legacy else TO_SUBMIT
    return {**state, 'state': kind, 'detail': '; '.join(details), 'env': env, 'write_tag': write_tag}


def link_checkpoint(run_folder_path: Path, write_tag: str, epoch: int):
    """<write_tag>-ep<epoch>.pth.tar -> <write_tag>-latest.pth.tar (a checkpoint file of that name is kept)."""
    link_path = run_folder_path / f'{write_tag}-ep{epoch}.pth.tar'
    if link_path.exists() and not link_path.is_symlink():
        return
    if link_path.is_symlink():
        link_path.unlink()
    os.symlink(f'{write_tag}-latest.pth.tar', link_path)


def submit(state: dict, args) -> str:
    """bsub of a row's job (job settings in the environment, logs named with the run id), then the record of the
    submission in the run folder (job id, time, logs, settings)."""
    row = state['row']
    run_folder_path = Path(row['run_folder_path'])
    link_checkpoint(run_folder_path, state['write_tag'], args.epoch)
    out_log, err_log = log_arguments(row['run_id'])
    submitted_at = time.time()
    with open(HERE / JOB_SCRIPT) as job_script:
        result = subprocess.run(['bsub', '-J', f"{job_name(row['run_id'])}[1]", '-o', out_log, '-e', err_log],
                                stdin=job_script, env={**os.environ, **state['env']}, cwd=HERE,
                                capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"bsub failed for row {row['index']} ({row['run_id']}): "
                           f'{(result.stdout + result.stderr).strip()[-500:]}')
    output = result.stdout.strip()
    match = re.search(r'Job <(\d+)>', output)
    job_id = match.group(1) if match else None
    write_json(submission_path(run_folder_path, args.epoch, args.clustering), {
        'format': SUBMISSION_FORMAT, 'job_id': job_id, 'job_name': job_name(row['run_id']), 'row': row['index'],
        'run_id': row['run_id'], 'epoch': args.epoch, 'clustering': args.clustering,
        'submitted': datetime.fromtimestamp(submitted_at, timezone.utc).isoformat(timespec='seconds'),
        'submitted_epoch_seconds': submitted_at,
        'stdout_log': os.path.normpath(HERE / out_log.replace('%J', job_id or '%J')),
        'stderr_log': os.path.normpath(HERE / err_log.replace('%J', job_id or '%J')),
        'env': state['env'], 'bsub_output': output})
    return output


def main(args):
    artifact_folder_path = Path(args.artifact_folder_path)
    manifest = read_manifest(Path(args.manifest_file_path or artifact_folder_path / 'manifest.tsv'))
    rows = select_rows(manifest, args.select)
    # Absolute: the jobs run in this folder, whatever the caller's
    args.artifacts_root = os.path.abspath(args.artifacts_root)
    args.terra_src = os.path.abspath(args.terra_src) if args.terra_src else ''
    if not args.terra_src:
        terra_problem = ("--terra_src is empty: give the src folder of the TERRA export the jobs evaluate with (the "
                         "jobs would use the venv's TERRA)")
    elif not (Path(args.terra_src) / 'terra' / '__init__.py').is_file():
        terra_problem = f"--terra_src '{args.terra_src}' holds no terra package (the src folder of a TERRA export)"
    else:
        terra_problem = ''
    if terra_problem and not args.dry_run:
        raise FileNotFoundError(terra_problem + '.')
    print('Job settings of every row: ' + ' '.join(f'{key}={shlex.quote(value)}'
                                                   for key, value in job_settings(args).items())
          + ' (per row: COHORT_NAME, LOAD_TIMESTAMP, WRITE_TAG, TOKENIZED_DATA, RAW_DATA)')
    if terra_problem:
        print(f'({terra_problem}; needed to submit)')
    queued = queued_job_names()
    if queued is None:
        if not args.dry_run:
            raise RuntimeError('bjobs is not available: run this on the head node of the GPU cluster.')
        print('(bjobs is not available: queued jobs are not recognized)')
        queued = set()
    reference = corpus_cell_counts(manifest, f'ep{args.epoch}')
    if any((row.get('source') or 'corpus') == 'minicorpus' for row in rows):
        if reference[0] is None:
            print(f'(no corpus row has a test set record ep{args.epoch}_{DATASET_NAME}_test_set.json yet: the cells '
                  'of the evaluation sections are not compared with the corpus rows of the sections)')
        else:
            print(f'(cells of the evaluation sections compared with the corpus rows of {reference[1]})')
    states = [row_state(row, args, queued, reference) for row in rows]

    submitted = 0
    if not args.dry_run:
        (HERE / LOG_FOLDER).mkdir(parents=True, exist_ok=True)
    for state in states:
        row = state['row']
        if state['state'] in SUBMITTABLE and not args.dry_run:
            if args.max_submit and submitted >= args.max_submit:
                state['detail'] = f'not submitted: --max_submit {args.max_submit}'
            else:
                state.update(state=SUBMITTED, label='', detail=submit(state, args))
                submitted += 1
        print(f"{row['index']:>4}  {row['run_id']:<44} {row['category']:<22} {row.get('source') or 'corpus':<10} "
              f"{state['label'] or state['state']}{': ' + state['detail'] if state['detail'] else ''}")
    counts = {}
    for state in states:
        counts[state['state']] = counts.get(state['state'], 0) + 1
    print('\n' + ', '.join(f'{name}: {counts[name]}' for name in (SUBMITTED,) + STATES if name in counts)
          + (' (dry run: nothing submitted)' if args.dry_run else ''))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Submit the xhs1022 evaluations of a corpus ablation campaign.')
    parser.add_argument('--artifact_folder_path', type=str, required=True,
                        help='Artifact folder of the campaign (manifest.tsv, runs/).')
    parser.add_argument('--manifest_file_path', type=str, default='',
                        help='Manifest (default: <artifact folder>/manifest.tsv).')
    parser.add_argument('--artifacts_root', type=str, default=DEFAULT_ARTIFACTS_ROOT,
                        help="Folder of the runs (the jobs' ARTIFACTS_FOLDER, test_model_checkpoint.py's "
                             '--artifacts_folder_path): run folders are <this>/<COHORT_NAME>/<LOAD_TIMESTAMP>.')
    parser.add_argument('--terra_src', type=str, default='',
                        help='src folder of the TERRA export the jobs evaluate with (TERRA_SRC of the job script; '
                             'needed to submit).')
    parser.add_argument('--select', type=str, default='',
                        help='Rows: numbers, ranges, categories or variants, e.g. 1-21,68 or base,masking_ratio '
                             '(default: all).')
    parser.add_argument('--epoch', type=int, default=299, help='Epoch of the last checkpoint (scores: ep<epoch>_...).')
    parser.add_argument('--clustering', type=str, default='kmeans', choices=['kmeans', 'leiden'],
                        help='CLUSTERING of the job script (the Leiden k-grid is scored with either).')
    parser.add_argument('--minicorpus_name', type=str, default=DEFAULT_MINICORPUS_NAME,
                        help='Dataset name of the mini-corpus the mini-corpus rows were trained on.')
    parser.add_argument('--eval_dataset_name', type=str, default=DEFAULT_EVAL_DATASET_NAME,
                        help='Dataset name of xhs1022 tokenized with the mini-corpus tokenizations.')
    parser.add_argument('--extra_flags', type=str, default='',
                        help="EXTRA_FLAGS of the job script: options added to test_model_checkpoint.py's command, "
                             "e.g. --extra_flags=--cache_adata (with '='; default none).")
    parser.add_argument('--max_submit', type=int, default=0, help='Submit at most this many jobs (0: no limit).')
    parser.add_argument('--resubmit_failed', action='store_true',
                        help='Also submit the rows whose last job from this script ended without scores.')
    parser.add_argument('--dry_run', action='store_true', help='Print the states; submit and link nothing.')
    cli = parser.parse_args()
    try:
        main(cli)
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        sys.exit(f'ERROR: {error}')
