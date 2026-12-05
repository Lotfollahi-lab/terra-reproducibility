"""
Submits the evaluations of a corpus ablation campaign's runs on the ablation evaluation set xhs1022
(test_model_checkpoint_epochs.lsf with DATASET_FLAGS=--include_xhs1022: the 36 held-out sections of xhs1022-55b_1p
with niche labels; summarize_xhs1022_ablation.py collects the scores). One GPU job per run on the inference queue,
named xhs1022_<run id>, for every selected manifest row that is trained (training_complete), not yet scored with the
clustering method and not queued or running.

- Corpus rows (manifest source 'corpus') read the 36 sections from their training data, the tokenized corpus.
- Mini-corpus rows (source 'minicorpus') were trained on a re-tokenized mini-corpus that does not hold xhs1022. They
  read the sections tokenized with their tokenization: TOKENIZED_DATA = the run's tokenized_data_folder_path with
  the mini-corpus name replaced by --eval_dataset_name (terra-reproducibility review/minicorpus:
  prepare_xhs1022_eval_silver.py and submit_tokenization.sh with datasets/xhs1022_eval_minicorpus.env), and the cells'
  labels from RAW_DATA = <data directory>/silver/<eval dataset name> (the links to the sections' silver files). A row
  waits until that dataset is complete. Before submitting, its ablation_provenance.json must give the training
  dataset's code version, tokenization, token dictionary, norm factors and gcrd constants, and name exactly the
  linked sections; in the job, test_model_checkpoint.py checks the TERRA tokenizer records
  (eval_utils.check_eval_tokenization).

The run folder's last checkpoint is read as epoch --epoch (link <write_tag>-ep<epoch>.pth.tar ->
<write_tag>-latest.pth.tar, made when a job is submitted; the run's optimization.epochs must be --epoch + 1).
--dry_run prints the state of every selected row and submits nothing. Run it from anywhere on the head node of the
GPU cluster; jobs are submitted from this folder (the job script's relative log and script paths).

Usage:
```bash
python submit_xhs1022_ablation_eval.py \
    --artifact_folder_path /nfs/team361/sb75/terra-reproducibility/artifacts/corpus0p1_ablation \
    --terra_src /nfs/team361/sb75/retok_checks/review_panel_subsampling/terra_f025864e/src \
    [--select base,masking_ratio | --select 1-21,68] [--clustering kmeans] [--max_submit 16] [--dry_run]
```
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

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
XHS1022_SECTIONS = [f'1022_batch{batch}' for batch in list(range(0, 20)) + list(range(22, 38))]
STATES = ('evaluated', 'queued or running', 'to submit', 'waiting for evaluation data', 'not trained')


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
        if len(parts) >= 2 and parts[1] in ('PEND', 'RUN', 'PSUSP', 'USUSP', 'SSUSP', 'WAIT'):
            names.add(parts[0].split('[', 1)[0])
    return names


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def eval_dataset_path(trained_path: Path, minicorpus_name: str, eval_dataset_name: str) -> Path:
    """<D>/gold/<tokenizer>/<mini>/<mini>_<tokenization>.dataset -> <D>/gold/<tokenizer>/<eval>/<eval>_<...>.dataset"""
    if (trained_path.parent.name != minicorpus_name or not trained_path.name.startswith(f'{minicorpus_name}_')
            or trained_path.parents[2].name != 'gold'):
        raise ValueError(f"The run's tokenized data '{trained_path}' is not a dataset of the mini-corpus "
                         f"{minicorpus_name!r} (<data directory>/gold/<tokenizer>/{minicorpus_name}/"
                         f"{minicorpus_name}_<tokenization>.dataset).")
    return (trained_path.parents[1] / eval_dataset_name
            / f'{eval_dataset_name}{trained_path.name[len(minicorpus_name):]}')


def eval_data_problems(trained_path: Path, dataset_path: Path, silver_folder_path: Path) -> list[str]:
    """Why the evaluation dataset of a mini-corpus run cannot be used yet (empty: it can)."""
    silver_record = read_json(silver_folder_path / EVAL_SILVER_RECORD)
    if silver_record is None:
        return [f'no {silver_folder_path / EVAL_SILVER_RECORD} (prepare_xhs1022_eval_silver.py)']
    if sorted(silver_record.get('sections', {})) != sorted(XHS1022_SECTIONS):
        return [f'{silver_folder_path} links other sections than the 36 of the evaluation set']
    if not dataset_path.is_dir():
        return [f'no {dataset_path} (submit_tokenization.sh with datasets/xhs1022_eval_minicorpus.env)']
    provenance = read_json(dataset_path / PROVENANCE_FILE_NAME)
    if provenance is None or not (dataset_path / TOKENIZER_PARAMS_FILE).is_file():
        return [f'{dataset_path} has no {PROVENANCE_FILE_NAME} or {TOKENIZER_PARAMS_FILE}']
    problems = []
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


def row_state(row: dict, args, queued: set) -> dict:
    """The state of a manifest row and, for a row to submit, its job's settings."""
    run_folder_path = Path(row['run_folder_path'])
    state = {'row': row, 'state': None, 'detail': '', 'env': None}
    scores_name = f'ep{args.epoch}_{DATASET_NAME}_niche_scores_{args.clustering}.json'
    if not (run_folder_path / 'training_complete').is_file():
        state['state'] = 'not trained'
    elif (run_folder_path / scores_name).is_file():
        state['state'] = 'evaluated'
    elif job_name(row['run_id']) in queued:
        state['state'] = 'queued or running'
    if state['state'] is not None:
        return state

    with open(run_folder_path / 'params.yaml') as file:
        params = yaml.safe_load(file)
    write_tag = (params.get('state') or {}).get('write_tag') or 'terra'
    epochs = (params.get('optimization') or {}).get('epochs')
    if epochs is not None and int(epochs) != args.epoch + 1:
        raise ValueError(f"Row {row['index']} ({row['run_id']}) was trained for {epochs} epochs: its last checkpoint "
                         f'is not epoch {args.epoch} (--epoch).')
    if not (run_folder_path / f'{write_tag}-latest.pth.tar').exists():
        raise FileNotFoundError(f'{run_folder_path} is trained but has no {write_tag}-latest.pth.tar.')
    cohort_name = cohort_of(run_folder_path, args.artifacts_root)
    env = {'COHORT_NAME': cohort_name, 'LOAD_TIMESTAMP': run_folder_path.name, 'WRITE_TAG': write_tag,
           'EPOCHS': str(args.epoch), 'DATASET_FLAGS': '--include_xhs1022', 'EVAL_FILES': 'auto',
           'CLUSTERING': args.clustering, 'TERRA_SRC': args.terra_src, 'TOKENIZED_DATA': '', 'RAW_DATA': ''}
    source = row.get('source') or 'corpus'
    if source == 'minicorpus':
        trained_path = Path(os.path.expandvars(str(params['data']['tokenized_data_folder_path'])))
        if not trained_path.is_absolute():
            raise ValueError(f"Row {row['index']}: the run's tokenized data '{trained_path}' is not an absolute path.")
        dataset_path = eval_dataset_path(trained_path, args.minicorpus_name, args.eval_dataset_name)
        silver_folder_path = trained_path.parents[3] / 'silver' / args.eval_dataset_name
        problems = eval_data_problems(trained_path, dataset_path, silver_folder_path)
        if problems:
            state.update(state='waiting for evaluation data', detail='; '.join(problems))
            return state
        env.update(TOKENIZED_DATA=str(dataset_path), RAW_DATA=str(silver_folder_path))
        state['detail'] = str(dataset_path)
    elif source != 'corpus':
        raise ValueError(f"Row {row['index']} has the source {source!r}: corpus or minicorpus.")
    state.update(state='to submit', env=env, write_tag=write_tag)
    return state


def link_checkpoint(run_folder_path: Path, write_tag: str, epoch: int):
    """<write_tag>-ep<epoch>.pth.tar -> <write_tag>-latest.pth.tar (a checkpoint file of that name is kept)."""
    link_path = run_folder_path / f'{write_tag}-ep{epoch}.pth.tar'
    if link_path.exists() and not link_path.is_symlink():
        return
    if link_path.is_symlink():
        link_path.unlink()
    os.symlink(f'{write_tag}-latest.pth.tar', link_path)


def submit(state: dict, epoch: int) -> str:
    row = state['row']
    link_checkpoint(Path(row['run_folder_path']), state['write_tag'], epoch)
    with open(HERE / JOB_SCRIPT) as job_script:
        result = subprocess.run(['bsub', '-J', f"{job_name(row['run_id'])}[1]"], stdin=job_script,
                                env={**os.environ, **state['env']}, cwd=HERE, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"bsub failed for row {row['index']} ({row['run_id']}): "
                           f'{(result.stdout + result.stderr).strip()[-500:]}')
    return result.stdout.strip()


def main(args):
    artifact_folder_path = Path(args.artifact_folder_path)
    rows = select_rows(read_manifest(Path(args.manifest_file_path or artifact_folder_path / 'manifest.tsv')),
                       args.select)
    if not args.dry_run and not (Path(args.terra_src) / 'terra' / '__init__.py').is_file():
        raise FileNotFoundError(f"--terra_src '{args.terra_src}' holds no terra package (the src folder of a TERRA "
                                'export).')
    queued = queued_job_names()
    if queued is None:
        if not args.dry_run:
            raise RuntimeError('bjobs is not available: run this on the head node of the GPU cluster.')
        print('(bjobs is not available: queued jobs are not recognized)')
        queued = set()
    states = [row_state(row, args, queued) for row in rows]

    submitted = 0
    if not args.dry_run:
        (HERE / LOG_FOLDER).mkdir(parents=True, exist_ok=True)
    for state in states:
        row = state['row']
        if state['state'] == 'to submit' and not args.dry_run:
            if args.max_submit and submitted >= args.max_submit:
                state['detail'] = f'not submitted: --max_submit {args.max_submit}'
            else:
                state.update(state='submitted', detail=submit(state, args.epoch))
                submitted += 1
        print(f"{row['index']:>4}  {row['run_id']:<44} {row['category']:<22} {row.get('source') or 'corpus':<10} "
              f"{state['state']}{': ' + state['detail'] if state['detail'] else ''}")
    counts = {}
    for state in states:
        counts[state['state']] = counts.get(state['state'], 0) + 1
    print('\n' + ', '.join(f'{name}: {counts[name]}' for name in ('submitted',) + STATES if name in counts)
          + (' (dry run: nothing submitted)' if args.dry_run else ''))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Submit the xhs1022 evaluations of a corpus ablation campaign.')
    parser.add_argument('--artifact_folder_path', type=str, required=True,
                        help='Artifact folder of the campaign (manifest.tsv, runs/).')
    parser.add_argument('--manifest_file_path', type=str, default='',
                        help='Manifest (default: <artifact folder>/manifest.tsv).')
    parser.add_argument('--artifacts_root', type=str, default=DEFAULT_ARTIFACTS_ROOT,
                        help="test_model_checkpoint.py's --artifacts_folder_path: run folders are "
                             '<this>/<COHORT_NAME>/<LOAD_TIMESTAMP>.')
    parser.add_argument('--terra_src', type=str, default='',
                        help='src folder of the TERRA export the jobs evaluate with (TERRA_SRC of the job script).')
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
    parser.add_argument('--max_submit', type=int, default=0, help='Submit at most this many jobs (0: no limit).')
    parser.add_argument('--dry_run', action='store_true', help='Print the states; submit and link nothing.')
    cli = parser.parse_args()
    try:
        main(cli)
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        sys.exit(f'ERROR: {error}')
