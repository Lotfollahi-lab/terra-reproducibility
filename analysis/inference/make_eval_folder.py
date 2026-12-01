#!/usr/bin/env python
"""
Make an evaluation folder for a trained checkpoint on a corpus of another
layout, e.g. the released TERRA-96M (run 01112025_081731_614, trained on the
2025 hst_corpus_110m knn_10 corpus) on the re-tokenized corpus (16
neighbours x 512 genes, compact rows, stable rank ties), read as the 10
neighbours x 256 genes the model was trained with.

The folder <artifacts>/<cohort>/<name> is a run folder for
test_model_checkpoint.py (test_model_checkpoint_epochs.lsf with
LOAD_TIMESTAMP=<name>). It holds:

  params.yaml   the source run's params.yaml with the corpus keys of a TERRA
                corpus config swapped in as make_test_run_configs.py swaps
                them into a training recipe (its swap_layout_keys: the keys
                of LAYOUT_KEYS - corpus, train split, silver folder, token
                dictionary, norm factors, n_neighs / model_input_size of the
                corpus, n_segments, tokenized_seq_len_cell,
                truncate_neighbors, held-out ids - and TERRA's tokenizer
                settings; DROP_KEYS and precomputed_epoch_* dropped). ${VAR}s
                are expanded (the evaluation jobs do not source the TERRA
                checkout's scripts/cluster_env.sh) and the state section is
                that of an evaluation of this folder (folder_path this
                folder, load_checkpoint true, read_checkpoint the first
                checkpoint). Everything else (meta, mask, optimization, ...)
                is the source run's. A header comment names the corpus the
                model was trained on: test_model_checkpoint.py logs the corpus
                of params.yaml as 'Model trained on tokenized data'.
  <checkpoint>  a link to each --checkpoint of the source folder (its real
                path)
  training_genes.json  a link to the source run's training-gene list, if it
                has one (--training_genes auto then gives the model the same
                genes as in the source folder)
  eval_folder.json  the record: source folder and the sha256 of its
                params.yaml, the checkpoints (real path, size, sha256), the
                corpus config (path, sha256, commit of its TERRA checkout),
                the commits of this script and of the TERRA the checks
                imported, every changed key (old -> new), the checks and the
                creation time.

The folder must not exist or must be empty: test_model_checkpoint.py scores
the cached inference results of a run folder (adata_<epoch>_<dataset>.h5ad)
without reading any corpus. Nothing is written unless every check passes
(exit 1); the folder is written under a temporary name, then renamed.

Checks:
  swap        the corpus config has make_test_run_configs.py's
              REQUIRED_LAYOUT_KEYS, and the model reads its layout
              (seq_len_cell, seq_len_neighborhood, n_segments)
  paths       no ${VAR} is left, the data section's paths are absolute, and
              the corpus, silver folder, token dictionary and norm factors
              exist
  corpus      TERRA's check of a config against the corpus's tokenizer
              record (reconcile_tokenizer_params: tokenizer settings,
              norm-factor sha256, layout), test_model_checkpoint.py's own
              layout check (its layout_mismatches), and a TERRA that reads
              compact rows if the corpus has them; TERRA's inference-layout
              warning is printed
  dictionary  the token dictionaries of the new and of the source
              params.yaml, the corpus record's (token_dictionary_sha256: the
              token ids of its rows) and each --model_token_dictionary are
              one file (sha256)
  model       TERRA's init_model_from_config builds the same encoder and
              predictor (names, shapes and dtypes of the parameters and
              buffers) from both params.yaml, on CPU
  checkpoint  (--check_checkpoint) each checkpoint loads on CPU (weights only
              and memory-mapped where torch can), its target_encoder, encoder
              and predictor have the names and shapes of that model, and the
              target encoder loads strictly, as infer() loads it
Reported: whether the precomputed evaluation split and lengths list of each
benchmark dataset exist for this corpus and layout (eval_utils.
find_eval_inputs) and whether the TERRA in use reads them; the printed
submit commands then use EVAL_FILES=require, else auto. They run
test_model_checkpoint_epochs.lsf from this script's terra-reproducibility
tree, with TERRA_SRC the TERRA the checks imported: k-means (the default
clustering), and optionally the Leiden search as before its cap; CLUSTERING
and an empty TOKENIZED_DATA are set explicitly, so that values exported in
the shell do not reach the jobs.

Needs PyYAML, torch and a TERRA with init_model_from_config
(feat/compact-tokenized-data or later; put an export first on PYTHONPATH
rather than switching a shared checkout). Python >= 3.10.

Farm (head node; TS and R are the TERRA and repro exports of RUN_ORDER.md):
  source /nfs/team361/sb75/.venvs/terra/bin/activate
  PYTHONPATH="$TS/src" python "$R/analysis/inference/make_eval_folder.py" \\
      --source 01112025_081731_614 --checkpoint terra-ep2.pth.tar \\
      --name 01112025_081731_614_rescore_newtok --check_checkpoint \\
      --model_token_dictionary /nfs/team361/sb75/terra-reproducibility/artifacts/models/01112025_081731_614/token_dictionary.pkl
"""
from __future__ import annotations

import argparse
import ast
import copy
import datetime
import importlib.util
import os
import pickle
import platform
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import eval_utils  # noqa: E402

SCRIPT_PATH = 'analysis/inference/make_eval_folder.py'
MTC_PATH = REPO / 'analysis' / 'model_training' / 'make_test_run_configs.py'
SES_PATH = REPO / 'analysis' / 'data_preparation' / 'save_eval_splits.py'
TMC_PATH = HERE / 'test_model_checkpoint.py'
LSF = 'test_model_checkpoint_epochs.lsf'
FORMAT = 'terra_eval_folder_v1'
RECORD_FILE = 'eval_folder.json'
# Defaults of test_model_checkpoint.py / test_model_checkpoint_epochs.lsf
DEFAULT_ARTIFACTS = '/nfs/team361/sb75/terra-reproducibility/artifacts'
DEFAULT_COHORT = 'hst_corpus_110m'
DEFAULT_TERRA_DIR = '/nfs/team361/sb75/terra'
DEFAULT_CORPUS_CONFIG = ('configs/model/hst_corpus_110m/'
                         'hst_corpus_110m_knn10_seq256.yaml')
N_DATASETS = 6   # array jobs per epoch of test_model_checkpoint_epochs.lsf
# The Leiden cap that reproduces the former uncapped search (TERRA-96M's
# searches of Nov 2025 needed up to 79 calls; the .lsf default is 50)
LEIDEN_UNCAPPED = 100000
# <tag>-ep<epoch>.pth.tar, as test_model_checkpoint_epochs.lsf names them
CHECKPOINT_NAME = re.compile(r'(?P<tag>.+)-ep(?P<epoch>\d+(?:_\d+)?)'
                             r'\.pth\.tar')
# Data keys that hold paths (must be absolute)
PATH_KEY = re.compile(r'.*_path|precomputed_split')
VARIABLE = re.compile(r'\$(\w+|\{[^}]*\})', re.ASCII)


class Refused(Exception):
    """A check failed: nothing is written (exit 1)."""


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def script_function(path, name):
    """A top-level function of a script, compiled on its own (the script's
    module-level imports are not run)."""
    tree = ast.parse(Path(path).read_text(), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            namespace = {}
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path),
                         'exec'), namespace)
            return namespace[name]
    raise Refused(f"'{path}' has no function {name}.")


def expand(obj, env):
    """${VAR} / $VAR expanded from `env` as os.path.expandvars does it
    (unknown variables are kept)."""
    if isinstance(obj, dict):
        return {k: expand(v, env) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand(v, env) for v in obj]
    if isinstance(obj, str):
        return VARIABLE.sub(
            lambda m: env.get(m.group(1).strip('{}'), m.group(0)), obj)
    return obj


def leaves(obj, prefix=''):
    """{dotted key: value} of the values of nested dicts."""
    out = {}
    for key, value in obj.items():
        if isinstance(value, dict) and value:
            out.update(leaves(value, f'{prefix}{key}.'))
        else:
            out[f'{prefix}{key}'] = value
    return out


def changed_keys(old, new):
    """[(dotted key, old, new)] of the values that differ ('<absent>')."""
    a, b = leaves(old), leaves(new)
    return [(k, a.get(k, '<absent>'), b.get(k, '<absent>'))
            for k in sorted(set(a) | set(b))
            if a.get(k, '<absent>') != b.get(k, '<absent>')]


def short(value):
    if isinstance(value, list) and len(value) > 4:
        return f'[{len(value)} items: {value[0]!r}, {value[1]!r}, ...]'
    return repr(value)


def code_state(path, root, record_file):
    """
    Commit of the code at `path` and whether `path` differs from it: of its
    git checkout, or, for a `git archive` export (no .git), the first word
    of `root`/`record_file`, written when the export is made (RUN_ORDER.md:
    REPRO_COMMIT, TERRA_COMMIT; differences unknown).
    """
    record = Path(root) / record_file
    if not (Path(root) / '.git').exists() and record.is_file():
        words = record.read_text().split()
        if words:
            return words[0], None
    folder = path if Path(path).is_dir() else Path(path).parent
    try:
        head = subprocess.run(['git', '-C', str(folder), 'rev-parse', 'HEAD'],
                              capture_output=True, text=True,
                              check=True).stdout.strip()
        status = subprocess.run(['git', '-C', str(folder), 'status',
                                 '--porcelain', '--', str(path)],
                                capture_output=True, text=True,
                                check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return head, bool(status.strip())


def terra_location():
    try:
        import terra
        return str(Path(terra.__file__).resolve().parent)
    except ImportError:
        return '<terra not importable>'


# ------------------------------------------------------------- the checks

def check_target(target, source):
    """Why the evaluation folder cannot be made at `target` (None if it
    can): it must be new or empty, and not the source folder."""
    if target.is_symlink():
        return f"'{target}' is a symbolic link: use a new --name."
    if target.exists():
        if not target.is_dir():
            return f"'{target}' exists and is not a folder: use a new --name."
        content = sorted(p.name for p in target.iterdir())
        cached = [n for n in content if n.startswith('adata_')]
        listed = ', '.join((cached or content)[:4]) + (
            ', ...' if len(cached or content) > 4 else '')
        if cached:
            return (f"'{target}' holds cached inference results ({listed}), "
                    'which test_model_checkpoint.py would score instead of '
                    'reading the corpus: use a new --name.')
        if content:
            return (f"'{target}' exists and is not empty ({listed}): use a "
                    'new --name.')
    real = Path(os.path.realpath(target))
    if real == source or source in real.parents or real in source.parents:
        return f"'{target}' is or holds the source folder '{source}'."
    if not target.parent.is_dir():
        return (f"the cohort folder '{target.parent}' does not exist "
                '(--artifacts_folder_path, --cohort_name).')
    return None


def make_params(source_params, corpus_config, config_path, env, target,
                read_checkpoint):
    """The evaluation params.yaml: make_test_run_configs.py's swap of the
    corpus keys, the state of an evaluation of `target`, ${VAR}s expanded
    from `env`."""
    from terra.tokenizers.params import NORM_METHOD_KEYS, OPTIONAL_KEYS
    mtc = load_module('make_test_run_configs', MTC_PATH)
    try:
        params = mtc.swap_layout_keys(source_params, corpus_config,
                                      NORM_METHOD_KEYS, OPTIONAL_KEYS,
                                      str(config_path))
    except (ValueError, KeyError, TypeError) as e:
        raise Refused("the corpus keys cannot be swapped into the source "
                      f"run's params.yaml (the 'recipe' of the message): {e}"
                      ) from e
    state = dict(params.get('state') or {})
    state.update({'folder_path': str(target), 'load_checkpoint': True,
                  'read_checkpoint': read_checkpoint})
    params['state'] = state
    params = expand(params, env)
    left = sorted(k for k, v in leaves(params).items()
                  if isinstance(v, str) and '$' in v)
    if left:
        raise Refused(f'variables are left in {left}: pass --terra_data_dir, '
                      "or source the TERRA checkout's scripts/cluster_env.sh.")
    data = params['data']
    relative = sorted(k for k, v in data.items() if PATH_KEY.fullmatch(k)
                      and isinstance(v, str) and v and not os.path.isabs(v))
    if relative:
        raise Refused(f'data keys with relative paths: {relative}.')
    for key, exists in (('tokenized_data_folder_path', os.path.isdir),
                        ('raw_data_folder_path', os.path.isdir),
                        ('token_dict_folder_path', os.path.isfile),
                        ('norm_factor_file_path', os.path.isfile)):
        value = data.get(key)
        if value is None and key == 'norm_factor_file_path':
            continue
        if value is None or not exists(value):
            raise Refused(f'data.{key} {value!r} does not exist.')
    return params


def check_corpus(data):
    """The corpus record, and the checks of the data section against it
    (TERRA's, test_model_checkpoint.py's); returns (record, report)."""
    from terra.tokenizers.params import (_inference_layout_warning,
                                         read_tokenizer_params,
                                         reconcile_tokenizer_params)
    corpus = data['tokenized_data_folder_path']
    record = read_tokenizer_params(corpus)
    if record is None:
        raise Refused(f"the corpus '{corpus}' has no tokenizer record: the "
                      'layout the model reads cannot be checked.')
    work = copy.deepcopy(data)
    try:
        reconcile_tokenizer_params(work)
    except ValueError as e:
        raise Refused('TERRA (reconcile_tokenizer_params, the check of '
                      f"train()'s start-up): {e}") from e
    mismatches = script_function(TMC_PATH, 'layout_mismatches')(data, record)
    if mismatches:
        raise Refused('test_model_checkpoint.py would refuse the layout:\n  '
                      + '\n  '.join(mismatches))
    if record.get('storage_format') == 'compact':
        try:
            import terra.datasets.compact  # noqa: F401
        except ImportError as e:
            raise Refused('the corpus has compact rows, which the TERRA in use '
                          f'({terra_location()}) cannot read: use an export of '
                          'feat/compact-tokenized-data or later.') from e
    report = {
        'record': {k: record.get(k) for k in (
            'tokenizer', 'n_neighs', 'model_input_size', 'storage_format',
            'stable_rank_ties', 'rank_tie_break_norm_factor',
            'pad_empty_neighbors', 'eliminate_stored_zeros',
            'norm_factor_sha256', 'token_dictionary_sha256')},
        'reconcile_tokenizer_params': 'passed',
        'keys_reconcile_would_add': {k: work[k] for k in work
                                     if k not in data},
        'test_model_checkpoint_layout_check': 'passed',
        'layout_read': eval_utils.model_layout(
            data, row_length=record.get('model_input_size')),
        'inference_layout_warning': _inference_layout_warning(data, record)}
    return record, report


def check_token_dictionaries(files, recorded):
    """{label: path} must all be the file whose sha256 the corpus record
    holds (`recorded`); returns {label: {path, sha256}}."""
    if recorded is None:
        raise Refused('the corpus record has no token_dictionary_sha256: the '
                      'token ids of its rows cannot be checked.')
    hashes = {}
    for label, path in files.items():
        sha = eval_utils._sha256(path) if path else None
        if sha is None:
            raise Refused(f'{label} {path!r} does not exist.')
        hashes[label] = {'path': str(path), 'sha256': sha}
    hashes['corpus record (token_dictionary_sha256)'] = {'sha256': recorded}
    if len({h['sha256'] for h in hashes.values()}) != 1:
        raise Refused('the token dictionaries differ (the corpus rows hold the '
                      "token ids of the record's dictionary):\n  "
                      + '\n  '.join(f"{label}: {h['sha256'][:16]} "
                                    f"{h.get('path', '')}".rstrip()
                                    for label, h in hashes.items()))
    return hashes


def build_model(params, token_dict):
    """Encoder and predictor of `params` as TERRA rebuilds trained models
    (init_model_from_config), on CPU."""
    import torch
    try:
        from terra.utils.helper import init_model_from_config
    except ImportError as e:
        raise Refused(f'the TERRA in use ({terra_location()}) has no '
                      'init_model_from_config: put an export of feat/compact-'
                      'tokenized-data (or later) first on PYTHONPATH.') from e
    torch.manual_seed(0)
    try:
        return init_model_from_config(params, token_dict, 'cpu')
    except Exception as e:  # e.g. a model trained with meta.add_cls
        raise Refused('TERRA cannot build the model of the params.yaml '
                      f'(init_model_from_config: {type(e).__name__}: {e}).'
                      ) from e


def module_table(module):
    """{(kind, name): (shape, dtype)} of a module's parameters and buffers."""
    table = {('parameter', n): (tuple(p.shape), str(p.dtype))
             for n, p in module.named_parameters()}
    table.update({('buffer', n): (tuple(b.shape), str(b.dtype))
                  for n, b in module.named_buffers()})
    return table


def compare_models(source_params, source_dict, new_params, new_dict):
    """The models built from both params must be the same; returns a report
    and the new model (encoder, predictor)."""
    built = [build_model(source_params, source_dict),
             build_model(new_params, new_dict)]
    report = {}
    for i, what in enumerate(('encoder', 'predictor')):
        a, b = module_table(built[0][i]), module_table(built[1][i])
        if a != b:
            diff = [f'{kind} {name}: source {a.get((kind, name))}, new '
                    f'{b.get((kind, name))}' for kind, name in sorted(set(a)
                                                                      | set(b))
                    if a.get((kind, name)) != b.get((kind, name))]
            raise Refused(f'the {what} of the new params.yaml differs from the '
                          f"source run's ({len(diff)} entries):\n  "
                          + '\n  '.join(diff[:5]))
        report[what] = {'entries': len(b), 'parameters': sum(
            p.numel() for p in built[1][i].parameters())}
    report['encoder_trainable_parameters'] = sum(
        p.numel() for p in built[1][0].parameters() if p.requires_grad)
    return report, built[1]


def load_checkpoint_cpu(path):
    """torch.load on CPU, memory-mapped and weights only where possible;
    returns the checkpoint and the options it loaded with."""
    import torch
    errors = []
    for mmap in (True, False):          # mmap needs the zip format
        for weights_only in (True, False):
            try:
                return (torch.load(path, map_location='cpu', mmap=mmap,
                                   weights_only=weights_only),
                        {'mmap': mmap, 'weights_only': weights_only})
            except Exception as e:  # format, pickled objects
                errors.append(f'mmap {mmap}, weights_only {weights_only}: '
                              f'{type(e).__name__}: {e}')
    raise Refused(f"cannot load '{path}': " + '; '.join(errors))


def check_checkpoint(path, encoder, predictor):
    """The checkpoint's state dicts against the model built from the new
    params.yaml (names and shapes; the target encoder loaded strictly, as
    infer() loads it)."""
    from terra.utils.helper import strip_ddp_prefix
    checkpoint, how = load_checkpoint_cpu(path)
    if not isinstance(checkpoint, dict) or 'target_encoder' not in checkpoint:
        raise Refused(f"'{path}' holds no target_encoder.")
    report = {'loaded_with': how}
    for key, module in (('target_encoder', encoder), ('encoder', encoder),
                        ('predictor', predictor)):
        if key not in checkpoint:
            report[key] = 'absent'
            continue
        want = {n: tuple(t.shape) for n, t in module.state_dict().items()}
        have = {n: tuple(t.shape) for n, t in
                strip_ddp_prefix(checkpoint[key]).items()}
        if want != have:
            diff = [f'{n}: model {want.get(n)}, checkpoint {have.get(n)}'
                    for n in sorted(set(want) | set(have))
                    if want.get(n) != have.get(n)]
            raise Refused(f"'{path}' {key} does not fit the model of the new "
                          f'params.yaml ({len(diff)} entries): '
                          + '; '.join(diff[:5]))
        report[key] = f'{len(have)} entries as the model'
    encoder.load_state_dict(strip_ddp_prefix(checkpoint['target_encoder']))
    epoch = checkpoint.get('epoch')
    if (epoch is not None and 'zero_epoch_tracking' in checkpoint
            and 'iter_number' not in checkpoint):
        epoch = int(epoch) + 1   # as TERRA's load_checkpoint reports it
    report['epoch_reported_by_terra'] = epoch
    return report


def eval_files_report(corpus, data, datasets=None):
    """For each benchmark dataset (default: save_eval_splits.py's, those of
    test_model_checkpoint.py), 'found: ...' or why its evaluation files are
    not used; whether the TERRA in use reads them; and the EVAL_FILES mode
    to submit with."""
    if datasets is None:
        datasets = load_module('save_eval_splits', SES_PATH).EVAL_DATASETS
    report = {}
    for dataset, batches in datasets.items():
        inputs, reason = eval_utils.find_eval_inputs(corpus, batches, data)
        if inputs is None or inputs.notes:
            report[dataset] = reason or '; '.join(inputs.notes)
        else:
            report[dataset] = 'found: ' + ', '.join(
                os.path.basename(p) for p in (inputs.split_path,
                                              inputs.lengths_path) if p)
    reads = eval_utils.terra_reads_eval_inputs()
    found = all(v.startswith('found: ') for v in report.values())
    return report, reads, 'require' if (found and reads) else 'auto'


def submit_commands(repo, cohort, name, checkpoints, eval_files, terra_src):
    """The bsub commands of test_model_checkpoint_epochs.lsf for the folder
    (k-means; the Leiden search as before its cap), and notes."""
    notes, groups = [], {}
    for checkpoint in checkpoints:
        match = CHECKPOINT_NAME.fullmatch(checkpoint)
        if match is None:
            notes.append(f"'{checkpoint}' is not named <tag>-ep<epoch>.pth.tar"
                         ': evaluate it with test_model_checkpoint.py '
                         f'--load_timestamp {name} --read_checkpoint '
                         f'{checkpoint}.')
        else:
            groups.setdefault(match['tag'], []).append(match['epoch'])
    start = (f'cd {shlex.quote(str(Path(repo) / "analysis" / "inference"))} '
             '&& mkdir -p ../../logs/inference/test_model_checkpoint && ')
    commands = []
    for tag, epochs in groups.items():
        settings = (([f'COHORT_NAME={shlex.quote(cohort)}']
                     if cohort != DEFAULT_COHORT else [])
                    + [f'LOAD_TIMESTAMP={shlex.quote(name)}',
                       f'WRITE_TAG={shlex.quote(tag)}',
                       'EPOCHS=' + shlex.quote(' '.join(epochs))])
        tail = (f'TERRA_SRC={shlex.quote(terra_src)} bsub -J '
                f'"test_model_checkpoint_epochs[1-{N_DATASETS * len(epochs)}]"'
                f' < {LSF}')
        # CLUSTERING and TOKENIZED_DATA explicit: a value exported in the
        # shell would otherwise reach the jobs
        commands.append(('k-means, the default clustering', start + ' '.join(
            settings + [f'EVAL_FILES={eval_files}', 'CLUSTERING=kmeans',
                        'TOKENIZED_DATA=', tail])))
        commands.append((
            'optional, once those jobs have finished: the Leiden search as '
            'before its cap, on their cached embeddings', start + ' '.join(
                settings + ['CLUSTERING=leiden',
                            f'LEIDEN_MAX_ITERATIONS={LEIDEN_UNCAPPED}',
                            'TOKENIZED_DATA=', tail])))
    return commands, notes


# ------------------------------------------------------------- the folder

def write_folder(target, source, params, header, links, record):
    """params.yaml, the links and the record, under a temporary name in the
    cohort folder, then renamed to `target` (still new or empty)."""
    tmp = target.parent / f'.{target.name}.tmp-{os.getpid()}'
    tmp.mkdir()
    try:
        with open(tmp / 'params.yaml', 'w') as f:
            f.write(header)
            yaml.safe_dump(params, f, sort_keys=False, width=1000)
        for name, link_target in links.items():
            os.symlink(link_target, tmp / name)
        record['params_yaml_sha256'] = eval_utils._sha256(tmp / 'params.yaml')
        eval_utils.write_json(str(tmp / RECORD_FILE), record)
        problem = check_target(target, source)
        if problem:
            raise Refused(problem)
        if target.exists():
            target.rmdir()   # empty (checked)
        os.rename(tmp, target)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', required=True,
                   help='The run folder of the checkpoint: a name under '
                        '<artifacts>/<cohort> (e.g. 01112025_081731_614) or a '
                        'path. Its params.yaml is the farm one (absolute '
                        'paths), not a Hub model_config.yaml.')
    p.add_argument('--checkpoint', action='append', required=True,
                   dest='checkpoints', metavar='FILE',
                   help='Checkpoint file of the source folder to link, e.g. '
                        'terra-ep2.pth.tar (repeatable).')
    p.add_argument('--name', required=True,
                   help='The new folder under <artifacts>/<cohort> (the '
                        'LOAD_TIMESTAMP of the evaluation jobs).')
    p.add_argument('--artifacts_folder_path', default=DEFAULT_ARTIFACTS,
                   help='Default: %(default)s (as test_model_checkpoint.py).')
    p.add_argument('--cohort_name', default=DEFAULT_COHORT)
    p.add_argument('--terra_dir', default=DEFAULT_TERRA_DIR,
                   help='TERRA checkout (or full export) of the corpus config; '
                        'only read (default %(default)s).')
    p.add_argument('--corpus_config', default=DEFAULT_CORPUS_CONFIG,
                   help="TERRA config that reads the corpus in the model's "
                        'layout, relative to --terra_dir unless absolute '
                        '(default %(default)s).')
    p.add_argument('--terra_data_dir', default=None,
                   help='${TERRA_DATA_DIR} of the configs (default: its value '
                        "after the --terra_dir checkout's scripts/"
                        "cluster_env.sh, else the environment's).")
    p.add_argument('--model_token_dictionary', action='append', default=[],
                   metavar='FILE',
                   help="Another file that must be the model's token "
                        "dictionary, e.g. the Hub model folder's "
                        'token_dictionary.pkl (repeatable).')
    p.add_argument('--check_checkpoint', action='store_true',
                   help='Load each checkpoint on CPU and check its state dicts '
                        'against the model of the new params.yaml.')
    p.add_argument('--dry_run', action='store_true',
                   help='Run every check, write nothing.')
    return p.parse_args(argv)


def run(args, argv):
    try:
        import terra
    except ImportError as e:
        raise Refused(f'TERRA is not importable ({e}): put an export first on '
                      'PYTHONPATH, or activate the TERRA venv.') from e

    # ---- the folders and the checkpoints
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', args.name) or set(args.name) == {'.'}:
        raise Refused(f'--name {args.name!r}: use letters, digits, _ . - only.')
    artifacts = Path(os.path.abspath(args.artifacts_folder_path))
    cohort_folder = artifacts / args.cohort_name
    given = Path(os.path.abspath(
        args.source if (os.sep in args.source or os.path.isabs(args.source))
        else cohort_folder / args.source))
    if not (given / 'params.yaml').is_file():
        raise Refused(f"'{given}' has no params.yaml (--source).")
    source = Path(os.path.realpath(given))
    target = cohort_folder / args.name
    problem = check_target(target, source)
    if problem:
        raise Refused(problem)
    if len(set(args.checkpoints)) != len(args.checkpoints):
        raise Refused('a --checkpoint is given twice.')
    for name in args.checkpoints:
        if os.sep in name or not (given / name).is_file():
            raise Refused(f"'{given / name}' is not a checkpoint file of the "
                          'source folder (--checkpoint takes its file name).')

    # ---- the params.yaml
    terra_dir = Path(os.path.abspath(args.terra_dir))
    config_path = Path(args.corpus_config)
    if not config_path.is_absolute():
        config_path = terra_dir / config_path
    if not config_path.is_file():
        raise Refused(f"the corpus config '{config_path}' does not exist "
                      '(--terra_dir, --corpus_config).')
    with open(given / 'params.yaml') as f:
        source_params = yaml.safe_load(f)
    with open(config_path) as f:
        corpus_config = yaml.safe_load(f)
    mtc = load_module('make_test_run_configs', MTC_PATH)
    env = mtc.submit_environment(str(terra_dir))
    if args.terra_data_dir:
        env['TERRA_DATA_DIR'] = os.path.abspath(args.terra_data_dir)
    params = make_params(source_params, corpus_config, config_path, env,
                         target, args.checkpoints[0])
    data = params['data']
    corpus = data['tokenized_data_folder_path']

    # ---- the corpus, the token dictionary, the model, the checkpoints
    record, corpus_report = check_corpus(data)
    source_expanded = expand(source_params, env)
    source_data = source_expanded['data']
    files = {'data.token_dict_folder_path (new params.yaml)':
             data['token_dict_folder_path'],
             'data.token_dict_folder_path (source params.yaml)':
             source_data.get('token_dict_folder_path')}
    files.update({f'--model_token_dictionary {path}': path
                  for path in args.model_token_dictionary})
    hashes = check_token_dictionaries(files,
                                      record.get('token_dictionary_sha256'))
    with open(data['token_dict_folder_path'], 'rb') as f:
        token_dict = pickle.load(f)
    # (the source's dictionary is the same file: checked above)
    model_report, (encoder, predictor) = compare_models(
        source_expanded, token_dict, params, token_dict)
    checkpoints = []
    for name in args.checkpoints:
        real = os.path.realpath(given / name)
        entry = {'name': name, 'source_path': str(given / name),
                 'link_target': real, 'size_bytes': os.path.getsize(real),
                 'sha256': eval_utils._sha256(real)}
        if args.check_checkpoint:
            entry['check'] = check_checkpoint(real, encoder, predictor)
        checkpoints.append(entry)
    links = {e['name']: e['link_target'] for e in checkpoints}
    genes = given / eval_utils.TRAINING_GENES_FILE
    if genes.is_file():
        links[genes.name] = os.path.realpath(genes)
    eval_files, terra_reads, eval_mode = eval_files_report(corpus, data)

    # ---- the record
    terra_package = Path(terra.__file__).resolve().parent
    terra_commit, terra_dirty = code_state(terra_package,
                                           terra_package.parents[1],
                                           'TERRA_COMMIT')
    config_commit, config_dirty = code_state(config_path, terra_dir,
                                             'TERRA_COMMIT')
    repro_commit, repro_dirty = code_state(Path(__file__).resolve(), REPO,
                                           'REPRO_COMMIT')
    trained_on = source_data.get('tokenized_data_folder_path')
    changes = changed_keys(source_params, params)
    record_json = {
        'format': FORMAT,
        'created': datetime.datetime.now(datetime.timezone.utc).strftime(
            '%Y-%m-%dT%H:%M:%SZ'),
        'host': platform.node(),
        'lsf_job_id': os.environ.get('LSB_JOBID'),
        'command': [sys.executable, str(Path(__file__).resolve()), *argv],
        'folder': str(target),
        'source': {'folder': str(given), 'real_path': str(source),
                   'params_yaml_sha256': eval_utils._sha256(
                       given / 'params.yaml'),
                   'trained_on': trained_on, 'checkpoints': checkpoints,
                   'training_genes': links.get(eval_utils.TRAINING_GENES_FILE)},
        'corpus_config': {'path': str(config_path),
                          'sha256': eval_utils._sha256(config_path),
                          'terra_dir': str(terra_dir), 'commit': config_commit,
                          'differs_from_commit': config_dirty},
        'terra_data_dir': env.get('TERRA_DATA_DIR'),
        'evaluated_corpus': corpus,
        'terra': {'path': str(terra_package),
                  'version': getattr(terra, '__version__', None),
                  'commit': terra_commit, 'differs_from_commit': terra_dirty},
        'script': {'path': SCRIPT_PATH, 'commit': repro_commit,
                   'differs_from_commit': repro_dirty},
        'changed_keys': [{'key': k, 'old': old, 'new': new}
                         for k, old, new in changes],
        'checks': {'swap': 'passed', 'paths': 'passed',
                   'corpus': corpus_report,
                   'token_dictionary': {'n_entries': len(token_dict),
                                        'files': hashes},
                   'model': model_report,
                   'checkpoints': ('checked' if args.check_checkpoint
                                   else 'not loaded (--check_checkpoint)')},
        'eval_files': {'terra_reads_them': terra_reads, 'mode': eval_mode,
                       'datasets': eval_files},
    }
    header = (
        f'# Evaluation folder written by terra-reproducibility {SCRIPT_PATH}'
        f' ({RECORD_FILE}):\n# the params.yaml of {given}\n# with the corpus '
        f'keys of {config_path}\n# swapped in (make_test_run_configs.py '
        'swap_layout_keys) and the state of an evaluation.\n# The model was '
        f'trained on {trained_on}; test_model_checkpoint.py logs\n# the corpus '
        "below as 'Model trained on tokenized data'.\n")

    # ---- what was checked
    layout = corpus_report['layout_read']
    n_seg = int(record['n_neighs']) + 1
    print(f'Source: {given}, trained on {trained_on}')
    print(f"Corpus config: {config_path} (commit {config_commit or 'unknown'}"
          f"{', differs from it' if config_dirty else ''})")
    print(f"TERRA: {terra_package} (commit {terra_commit or 'unknown'})")
    print(f"Evaluated corpus: {corpus}\n  rows of {record['n_neighs']} "
          f"neighbours x {int(record['model_input_size']) // n_seg} genes "
          f"({record.get('storage_format', 'padded')}), read as "
          f"{layout['name']}: {layout['n_segments']} segments of "
          f"{layout['seq_len_cell']} genes, stride "
          f"{layout['tokenized_seq_len_cell']}, truncate_neighbors "
          f"{layout['truncate_neighbors']}")
    print('Changed keys (source run -> evaluation folder):')
    for key, old, new in changes:
        print(f'  {key}: {short(old)} -> {short(new)}')
    print('Checks passed: swap; paths; TERRA reconcile_tokenizer_params; '
          'test_model_checkpoint.py layout check')
    if corpus_report['keys_reconcile_would_add']:
        print('  keys TERRA would add from the record: '
              f"{corpus_report['keys_reconcile_would_add']}")
    if corpus_report['inference_layout_warning']:
        print(f"  WARNING (TERRA): {corpus_report['inference_layout_warning']}")
    print(f"  token dictionary: one file ({len(token_dict):,} entries, sha256 "
          f"{record['token_dictionary_sha256'][:16]}): " + '; '.join(hashes))
    print(f"  model: the same encoder ({model_report['encoder']['entries']} "
          f"entries, {model_report['encoder_trainable_parameters']:,} "
          f"trainable parameters) and predictor "
          f"({model_report['predictor']['entries']} entries) from both "
          'params.yaml')
    for e in checkpoints:
        check = e.get('check')
        print(f"  checkpoint {e['name']} -> {e['link_target']} "
              f"({e['size_bytes']:,} bytes, sha256 {e['sha256'][:16]})"
              + (f": target encoder loads strictly; epoch "
                 f"{check['epoch_reported_by_terra']} as TERRA reports it"
                 if check else ': not loaded (--check_checkpoint)'))
    print(f'Evaluation files (the TERRA in use reads them: {terra_reads}):')
    for dataset, text in eval_files.items():
        print(f'  {dataset}: {text}')
    if eval_utils.TRAINING_GENES_FILE in links:
        print(f'WARNING: the source run has a training-gene list, which the '
              f'folder links ({eval_utils.TRAINING_GENES_FILE} -> '
              f'{links[eval_utils.TRAINING_GENES_FILE]}): with '
              'TRAINING_GENES=auto (the default of the evaluation jobs) the '
              'model gets only those genes, while a folder without the list '
              "(e.g. one made with 'cp params.yaml' and a checkpoint link) "
              'gives it all genes. Evaluate folders that are compared with '
              'the same TRAINING_GENES.')
    if args.dry_run:
        print(f'Dry run: nothing written to {target}.')
        return 0

    write_folder(target, source, params, header, links, record_json)
    print(f"Wrote {target}: params.yaml, {RECORD_FILE} and links "
          f"{', '.join(links)}")
    commands, notes = submit_commands(
        REPO, args.cohort_name, args.name, args.checkpoints, eval_mode,
        str(terra_package.parent))
    if os.path.realpath(artifacts) != os.path.realpath(DEFAULT_ARTIFACTS):
        notes.append(f'{LSF} reads run folders under {DEFAULT_ARTIFACTS}: '
                     'evaluate this folder with test_model_checkpoint.py '
                     f'--artifacts_folder_path {artifacts} instead.')
    if eval_mode == 'auto':
        notes.append('EVAL_FILES=auto: a dataset without evaluation files '
                     'finds its rows from the cell ids of every corpus row '
                     "(slow without TERRA's start-up speed-ups).")
    for note in notes:
        print(f'NOTE: {note}')
    for label, command in commands:
        print(f'Submit ({label}), on the tiger head node:\n  {command}')
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parse_args(argv)
    try:
        return run(args, argv)
    except Refused as e:
        print(f'ERROR: {e}\nNothing written.', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
