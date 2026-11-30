#!/usr/bin/env python
"""
Write a copy of a TERRA training job, on one node, that reads the
re-tokenized hst_corpus_110m corpus (16 neighbours x 512 genes, compact
rows), e.g. to test the TERRA-96M recipe on one GPU or to run it on one node
of 8 GPUs.

Reads a job config (the format of the TERRA checkout's
scripts/bsub_submit_tiger.sh) and the model config it names (the recipe:
model, masking, optimization, batch size), and writes both new configs into
the TERRA checkout (--terra_dir, default $TERRA_REPO_DIR), under one name
(--config_name, default <job config name>_test<gpus>gpu), as the committed
configs are kept:

  configs/model/<dataset_name>/<config_name>.yaml
      the recipe, with the data keys that describe the corpus and how the
      model reads it taken from --layout_config, a committed config that reads
      the new corpus in the recipe's layout: corpus, train split, norm
      factors, token dictionary, silver folder, layout keys (n_neighs /
      model_input_size of the corpus, n_segments, tokenized_seq_len_cell,
      truncate_neighbors), tokenizer settings and the 219 held-out batch ids.
      The recipe's precomputed_n_nonzero_tokens, precomputed_epoch_* and
      pf_targets_file_path are dropped (they belong to the old corpus;
      shifted_log reads no pf targets). --precomputed_n_nonzero_tokens gives
      the list of the new corpus for the recipe's layout, written by
      analysis/data_preparation/save_layout_n_nonzero_tokens.py; it is checked
      against its .json record (corpus, split, layout). Without a list, every
      rank computes the lengths at start-up from every corpus row (about
      2 h 50 min on Lustre at TERRA 7abf568). A new run folder is used
      (state.folder_path null, no resume) and, by default, no mid-epoch
      checkpoint is written (--checkpoint_freq_iter).
  configs/job/<dataset_name>/<config_name>.yaml
      the job config with one node of --gpus GPUs, --cores cores and --mem_gb
      GB, RUN_NAME <run_name> (also the wandb run id with EXPERIMENT_NAME),
      CONFIG_FILE the new model config (as ${TERRA_REPO_DIR}/configs/...,
      which the launcher resolves) and, with --gpu_model, GPU_MODEL (below).
      Only these six values (seven with --gpu_model) change; the rest of the
      file is kept as it is, a GPU_MODEL of the job config included.

Existing files are not replaced (--overwrite replaces them), and the source
configs are never written to.

GPU model: GPU_MODEL in a job config (under job_requirement), a model name as
`lshosts -gpu -w` prints it (e.g. NVIDIAH200), makes the TERRA checkout's
scripts/bsub_script_tiger*.sh start the job only on GPUs of that model. They
take it from the job config only, not from the environment, read null, ~,
false or an empty value as no GPU model, and stop before bsub if
`lshosts -gpu -w` shows no host with the model. --gpu_model sets it: it
replaces the job config's value, or is added after NUM_GPUS_NODE. Without
--gpu_model, a GPU_MODEL of the job config is kept (the output says so).
Without a GPU model the job can land on any GPU with 80 GB (A100 / H100 80 GB
or H200), and the TERRA-96M recipe at batch 256 per GPU does not fit in 80 GB
(test run 2, 26 Nov 2026). With a GPU model, the TERRA checkout's submit
script must read it (checked here). The reservation scripts
(bsub_submit_tiger_*_reservation.sh) apply it too, but there only the
reservation's hosts qualify: they check that one of them has the model (on
26 Nov 2026 neither lab reservation held an H200).

The recipe must read the layout of the layout config (same seq_len_cell and
seq_len_neighborhood): the default, hst_corpus_110m_knn10_seq256.yaml, reads
10 neighbours x 256 genes, as TERRA-96M does.

Before writing anything, the new model config's data section goes through the
check that train() runs at start-up (terra.tokenizers.params.
reconcile_tokenizer_params: tokenizer settings, norm-factor sha256 and layout
against the corpus record), so that a mismatch shows here and not after the
GPU job has started. Run it with the TERRA venv, after sourcing the TERRA
checkout's scripts/cluster_env.sh (the TERRA_* paths the configs use).

Example (farm), a test on one H200:
  source /nfs/team361/sb75/terra/scripts/cluster_env.sh
  source /nfs/team361/sb75/.venvs/terra/bin/activate
  python analysis/model_training/make_test_run_configs.py \\
      --job_config /nfs/team361/sb75/terra/configs/job/hst_corpus_110m/hst_corpus_110m_terra96m.yaml \\
      --run_name terra96m_corpus16x512_test1gpu_2 --gpu_model NVIDIAH200 \\
      --precomputed_n_nonzero_tokens '${TERRA_DATA_DIR}/tokenizer/hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_16_8704_n_nonzero_tokens_train_10x256.pkl'
  cd /nfs/team361/sb75/terra && bash scripts/bsub_submit_tiger.sh \\
      configs/job/hst_corpus_110m/hst_corpus_110m_terra96m_test1gpu.yaml

Full run on one node of 8 H200s, with a checkpoint every 10,000 iterations:
  python analysis/model_training/make_test_run_configs.py \\
      --job_config /nfs/team361/sb75/terra/configs/job/hst_corpus_110m/hst_corpus_110m_terra96m.yaml \\
      --run_name terra96m_corpus16x512_run_1 \\
      --config_name hst_corpus_110m_terra96m_corpus16x512 \\
      --gpus 8 --cores 64 --mem_gb 1024 --gpu_model NVIDIAH200 \\
      --checkpoint_freq_iter 10000 \\
      --precomputed_n_nonzero_tokens '${TERRA_DATA_DIR}/tokenizer/hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_16_8704_n_nonzero_tokens_train_10x256.pkl'
  cd /nfs/team361/sb75/terra && bash scripts/bsub_submit_tiger.sh \\
      configs/job/hst_corpus_110m/hst_corpus_110m_terra96m_corpus16x512.yaml
"""

import argparse
import copy
import json
import os
import re
import sys

import yaml

# Data keys taken from the layout config: what the corpus is and how the model
# reads it (the tokenizer settings come from TERRA's own lists below)
LAYOUT_KEYS = (
    'dataset_name', 'tokenizer_type', 'model_input_size', 'n_neighs',
    'seq_len_cell', 'seq_len_neighborhood', 'n_segments',
    'tokenized_seq_len_cell', 'truncate_neighbors',
    'raw_data_folder_path', 'token_dict_folder_path',
    'tokenized_data_folder_path', 'norm_factor_file_path',
    'precomputed_split', 'val_batch_ids', 'test_batch_ids')
# Must be in the layout config
REQUIRED_LAYOUT_KEYS = (
    'tokenized_data_folder_path', 'precomputed_split', 'norm_factor_file_path',
    'seq_len_cell', 'seq_len_neighborhood', 'n_segments',
    'tokenized_seq_len_cell', 'truncate_neighbors')
# Dropped from the recipe's data section
DROP_KEYS = ('precomputed_n_nonzero_tokens', 'pf_targets_file_path')
# Job config values this script sets
JOB_KEYS = ('NUM_NODES', 'NUM_GPUS_NODE', 'NUM_PROCESSES_NODE', 'MEM_NODE',
            'RUN_NAME', 'CONFIG_FILE')
# Record format of analysis/data_preparation/save_layout_n_nonzero_tokens.py
LENGTHS_FORMAT = 'terra_layout_n_nonzero_tokens_v1'
# GPU_MODEL as the TERRA submit scripts (scripts/bsub_script_tiger*.sh) read
# it: an LSF GPU model name; YAML null or false (as parse_config prints them,
# in any case) mean no GPU model, and YAML true is refused
GPU_MODEL_PATTERN = r'[A-Za-z0-9_.-]+'
GPU_MODEL_NONE = ('', 'none', 'null', '~', 'false', 'no', 'off')
GPU_MODEL_TRUE = ('true', 'yes', 'on')
SUBMIT_SCRIPT = os.path.join('scripts', 'bsub_script_tiger.sh')


def fail(message):
    print(f'ERROR: {message}', file=sys.stderr)
    sys.exit(1)


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def expand(obj):
    """${VAR} expansion as TERRA's config loader does it (terra.utils.config)."""
    if isinstance(obj, dict):
        return {k: expand(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand(v) for v in obj]
    if isinstance(obj, str):
        return os.path.expandvars(obj)
    return obj


def find_key(obj, key):
    """Values of `key` anywhere in a nested dict."""
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                found.append(v)
            found += find_key(v, key)
    return found


def resolved_path(value, what):
    path = os.path.expandvars(str(value))
    if '$' in path:
        fail(f"{what} '{value}' needs variables that are not set: source the "
             "TERRA checkout's scripts/cluster_env.sh first.")
    return path


def short(value):
    if isinstance(value, list) and len(value) > 4:
        return f'[{len(value)} items: {value[0]!r}, {value[1]!r}, ...]'
    return repr(value)


def check_lengths_list(path, data):
    """
    The record (<list>.json) of a per-cell lengths list written by
    save_layout_n_nonzero_tokens.py, if the list was made for the corpus,
    split and layout of `data` (an expanded data section); fails otherwise.
    """
    if not os.path.isfile(path):
        fail(f"--precomputed_n_nonzero_tokens '{path}' does not exist.")
    record_path = path + '.json'
    if not os.path.isfile(record_path):
        fail(f"'{record_path}' does not exist: give a list written by "
             'analysis/data_preparation/save_layout_n_nonzero_tokens.py.')
    with open(record_path) as f:
        record = json.load(f)
    if record.get('format') != LENGTHS_FORMAT:
        fail(f"'{record_path}' is not a {LENGTHS_FORMAT} record.")

    def same(a, b):
        return os.path.realpath(str(a)) == os.path.realpath(str(b))

    problems = []
    if not same(record['tokenized_data_folder_path'],
                data['tokenized_data_folder_path']):
        problems.append(f"corpus: list {record['tokenized_data_folder_path']}"
                        f", config {data['tokenized_data_folder_path']}")
    if not same(record['precomputed_split'], data['precomputed_split']):
        problems.append(f"split: list {record['precomputed_split']}, config "
                        f"{data['precomputed_split']}")
    elif record.get('split_size_bytes') != os.path.getsize(
            data['precomputed_split']):
        problems.append(f"split: '{data['precomputed_split']}' has changed "
                        'since the list was made (other size)')
    # the layout CellBaseDataset reads (n_segments as it computes it)
    seq_len_cell = int(data['seq_len_cell'])
    n_segments = int((seq_len_cell + int(data['seq_len_neighborhood']))
                     / seq_len_cell)
    stride = int(data.get('tokenized_seq_len_cell') or seq_len_cell)
    layout = record['layout']
    for key, value in (('seq_len_cell', seq_len_cell),
                       ('n_segments', n_segments),
                       ('tokenized_seq_len_cell', stride)):
        if int(layout[key]) != value:
            problems.append(f'{key}: list {layout[key]}, config {value}')
    if problems:
        fail(f"'{path}' was made for another corpus, split or layout:\n  "
             + '\n  '.join(problems))
    return record


def set_job_values(text, values):
    """Replace the values of the given (unique, capital) keys in the job
    config's text, keeping its layout and comments."""
    lines = text.split('\n')
    for key, value in values.items():
        pattern = re.compile(
            rf'^(\s*{key}:[ \t]*)("[^"]*"|\'[^\']*\'|[^#\s]+)(.*)$')
        hits = [i for i, line in enumerate(lines) if pattern.match(line)]
        if len(hits) != 1:
            fail(f'the job config has {len(hits)} lines with a value for {key} '
                 '(expected 1).')
        new = f'"{value}"' if isinstance(value, str) else str(value)
        lines[hits[0]] = pattern.sub(lambda m: m.group(1) + new + m.group(3),
                                     lines[hits[0]])
    return '\n'.join(lines)


def set_or_add_job_value(text, key, value, after_key, comment):
    """Set `key` in the job config's text, or, if the file has no line for it,
    add one after the `after_key` line (same indentation, so same section)."""
    lines = text.split('\n')
    if any(re.match(rf'^\s*{key}:[ \t]*(#.*)?$', line) for line in lines):
        fail(f'the job config has a {key} line without a value: give it a '
             'value, or delete the line (this script then adds one).')
    if any(re.match(rf'^\s*{key}:', line) for line in lines):
        return set_job_values(text, {key: value})
    anchor = re.compile(rf'^(\s*){after_key}:')
    hits = [i for i, line in enumerate(lines) if anchor.match(line)]
    if len(hits) != 1:
        fail(f'the job config has {len(hits)} lines with a value for '
             f'{after_key} (expected 1).')
    indent = anchor.match(lines[hits[0]]).group(1)
    new = f'"{value}"' if isinstance(value, str) else str(value)
    lines.insert(hits[0] + 1, f'{indent}{key}: {new}  # {comment}')
    return '\n'.join(lines)


def gpu_model_value(value, what):
    """The GPU model a GPU_MODEL value pins the job to, as the TERRA submit
    scripts read it: None for no GPU model; fails for a value they refuse."""
    text = '' if value is None else str(value)
    if text.lower() in GPU_MODEL_NONE:
        return None
    if text.lower() in GPU_MODEL_TRUE or not re.fullmatch(GPU_MODEL_PATTERN,
                                                          text):
        fail(f'{what} {text!r} is not a GPU model name (use the name '
             '`lshosts -gpu -w` prints, e.g. NVIDIAH200); the TERRA submit '
             'scripts would refuse it.')
    return text


def main(args):
    from terra.tokenizers.params import (NORM_METHOD_KEYS, OPTIONAL_KEYS,
                                         reconcile_tokenizer_params)

    # ---- the job config and the recipe it names
    with open(args.job_config) as f:
        job_text = f.read()
    job = yaml.safe_load(job_text)
    config_files = find_key(job, 'CONFIG_FILE')
    run_names = find_key(job, 'RUN_NAME')
    if len(config_files) != 1 or len(run_names) != 1:
        fail(f"'{args.job_config}' needs exactly one CONFIG_FILE and one "
             'RUN_NAME.')
    if args.run_name == run_names[0]:
        fail(f'--run_name {args.run_name!r} is the RUN_NAME of the job config: '
             'wandb would append the test to that run. Use a new name.')
    # ---- the GPU model: --gpu_model, else the job config's GPU_MODEL (kept,
    # and read as the TERRA submit scripts read it)
    source_gpu_models = find_key(job, 'GPU_MODEL')
    if len(source_gpu_models) > 1:
        fail(f"'{args.job_config}' has {len(source_gpu_models)} GPU_MODEL "
             'keys: keep one, under job_requirement.')
    if args.gpu_model is not None:
        if (args.gpu_model.lower() in GPU_MODEL_NONE + GPU_MODEL_TRUE
                or not re.fullmatch(GPU_MODEL_PATTERN, args.gpu_model)):
            fail(f'--gpu_model {args.gpu_model!r} is not a GPU model name '
                 '(use the name `lshosts -gpu -w` prints, e.g. NVIDIAH200). '
                 'For no GPU model, leave out --gpu_model (and remove '
                 'GPU_MODEL from the job config, if it has one).')
        gpu_model = args.gpu_model
    elif source_gpu_models:
        gpu_model = gpu_model_value(source_gpu_models[0],
                                    "the job config's GPU_MODEL")
    else:
        gpu_model = None
    recipe_path = resolved_path(config_files[0], 'CONFIG_FILE')
    recipe = load_yaml(recipe_path)
    layout_path = resolved_path(args.layout_config, '--layout_config')
    layout = load_yaml(layout_path)
    r_data, l_data = recipe['data'], layout['data']

    missing = [k for k in REQUIRED_LAYOUT_KEYS if k not in l_data]
    if missing:
        fail(f"the layout config '{layout_path}' lacks {missing}.")
    # ---- the recipe must read the layout config's layout
    for key in ('seq_len_cell', 'seq_len_neighborhood'):
        if r_data.get(key) != l_data[key]:
            fail(f'the recipe reads data.{key} = {r_data.get(key)!r}, the '
                 f'layout config {l_data[key]!r}. Use a layout config with the '
                 "recipe's layout (configs/model/hst_corpus_110m/"
                 'hst_corpus_110m_knn<neighbours>_seq<genes>.yaml).')
    if 'n_segments' in r_data and r_data['n_segments'] != l_data['n_segments']:
        fail(f"the recipe's data.n_segments is {r_data['n_segments']!r}, the "
             f"layout config's {l_data['n_segments']!r}.")

    # ---- the test model config
    test = copy.deepcopy(recipe)
    data = test['data']
    dropped = [k for k in data
               if k in DROP_KEYS or k.startswith('precomputed_epoch')
               or k in OPTIONAL_KEYS]
    for k in dropped:
        del data[k]
    for k in LAYOUT_KEYS + tuple(NORM_METHOD_KEYS) + tuple(OPTIONAL_KEYS):
        if k in l_data:
            data[k] = copy.deepcopy(l_data[k])
    if args.precomputed_split:
        data['precomputed_split'] = args.precomputed_split
    lengths_record = None
    if args.precomputed_n_nonzero_tokens:
        lengths_record = check_lengths_list(
            resolved_path(args.precomputed_n_nonzero_tokens,
                          '--precomputed_n_nonzero_tokens'),
            expand(copy.deepcopy(data)))
        data['precomputed_n_nonzero_tokens'] = (
            args.precomputed_n_nonzero_tokens)
    state = test.setdefault('state', {})
    state.update({'folder_path': None, 'load_checkpoint': False,
                  'read_checkpoint': None,
                  'checkpoint_freq_iter': args.checkpoint_freq_iter})
    if args.log_freq is not None:
        state['log_freq'] = args.log_freq
    if args.epochs is not None:
        test['optimization']['epochs'] = args.epochs

    # ---- train()'s start-up check of the data section against the corpus
    check = expand(copy.deepcopy(data))
    for key in ('tokenized_data_folder_path', 'precomputed_split',
                'token_dict_folder_path', 'norm_factor_file_path'):
        if '$' in str(check[key]) or not os.path.exists(check[key]):
            fail(f"data.{key} '{check[key]}' does not exist (are the TERRA_* "
                 'variables set?).')
    try:
        reconcile_tokenizer_params(check)
    except ValueError as e:
        fail(f'the test config does not fit the corpus (the check train() '
             f'runs at start-up):\n{e}')

    meta = test.get('meta') or {}
    if meta.get('count_encoding') == 'value_bins' and not data.get('nz_spc'):
        print('WARNING: count_encoding value_bins with data.nz_spc false '
              'takes the code path of MD-1: at TERRA 7abf568 a batch without '
              'padding crashes or hangs DDP. Use a TERRA checkout with the '
              'MD-1 fix, or count_encoding mlp.')

    # ---- where the test configs go: the TERRA checkout's configs folders,
    # one name for the model and the job config
    terra_dir = os.path.abspath(resolved_path(args.terra_dir, '--terra_dir'))
    if not os.path.isdir(os.path.join(terra_dir, 'configs')):
        fail(f"'{terra_dir}' has no configs folder (--terra_dir is the TERRA "
             'checkout).')
    if gpu_model is not None:
        # An older submit script ignores GPU_MODEL: the job would run anywhere
        submit_script = os.path.join(terra_dir, SUBMIT_SCRIPT)
        if not os.path.isfile(submit_script):
            fail(f"'{submit_script}' does not exist: --terra_dir is not a "
                 'TERRA checkout with the tiger submit scripts.')
        with open(submit_script) as f:
            script = f.read()
        if 'GPU_MODEL' not in script or 'gmodel=' not in script:
            fix = ('leave out --gpu_model' if args.gpu_model is not None
                   else 'remove GPU_MODEL from the job config')
            fail(f"'{submit_script}' does not turn GPU_MODEL into an LSF "
                 'gmodel requirement, so the job could run on any GPU: pull '
                 f'the TERRA checkout first (git pull), or {fix}.')
    config_name = args.config_name or (
        os.path.splitext(os.path.basename(args.job_config))[0]
        + f'_test{args.gpus}gpu')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', config_name):
        fail(f'--config_name {config_name!r}: use letters, digits, _ . - only.')
    rel_model = f"configs/model/{data['dataset_name']}/{config_name}.yaml"
    rel_job = f"configs/job/{data['dataset_name']}/{config_name}.yaml"
    model_out = os.path.join(terra_dir, rel_model)
    job_out = os.path.join(terra_dir, rel_job)
    sources = {os.path.realpath(p)
               for p in (args.job_config, recipe_path, layout_path)}
    for path in (model_out, job_out):
        if os.path.realpath(path) in sources:
            fail(f"'{path}' is one of the source configs: choose another "
                 '--config_name.')
        if os.path.exists(path) and not args.overwrite:
            fail(f"'{path}' exists (--overwrite replaces it).")
    # CONFIG_FILE as the committed job configs give it (the launcher resolves
    # ${TERRA_REPO_DIR} at submission)
    env_repo = os.environ.get('TERRA_REPO_DIR')
    if env_repo and os.path.realpath(env_repo) == os.path.realpath(terra_dir):
        config_file = '${TERRA_REPO_DIR}/' + rel_model
    else:
        config_file = model_out

    # ---- the test job config
    new_values = {'NUM_NODES': 1, 'NUM_GPUS_NODE': args.gpus,
                  'NUM_PROCESSES_NODE': args.cores, 'MEM_NODE': args.mem_gb,
                  'RUN_NAME': args.run_name, 'CONFIG_FILE': config_file}
    job_test_text = set_job_values(job_text, new_values)
    if args.gpu_model is not None:
        job_test_text = set_or_add_job_value(
            job_test_text, 'GPU_MODEL', args.gpu_model, 'NUM_GPUS_NODE',
            'GPU model (lshosts -gpu -w): the job starts only on GPUs of this '
            'model')
        new_values['GPU_MODEL'] = args.gpu_model
    job_test = yaml.safe_load(job_test_text)
    for key, value in new_values.items():
        if find_key(job_test, key) != [value]:
            fail(f'could not set {key} in the job config '
                 f'(got {find_key(job_test, key)}).')
    if args.gpu_model is not None and (
            (job_test.get('job_requirement') or {}).get('GPU_MODEL')
            != args.gpu_model):
        fail('GPU_MODEL did not end up under job_requirement: the job config '
             'has GPU_MODEL or NUM_GPUS_NODE in another section.')

    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    os.makedirs(os.path.dirname(job_out), exist_ok=True)
    written_by = ('(written by terra-reproducibility analysis/model_training/'
                  'make_test_run_configs.py)')
    gpus_text = f'1 node x {args.gpus} GPU(s)' + (
        f' {gpu_model}' if gpu_model is not None else '')
    with open(model_out, 'w') as f:
        f.write(f'# Copy of {recipe_path}\n'
                f'# with the data keys of {layout_path}\n# {written_by}\n')
        yaml.safe_dump(test, f, sort_keys=False, width=1000)
    with open(job_out, 'w') as f:
        f.write(f'# Copy of {args.job_config}: {gpus_text}, RUN_NAME '
                f'{args.run_name}\n# {written_by}\n' + job_test_text)

    # ---- what changed
    print(f'Recipe: {recipe_path}')
    print(f'Layout: {layout_path}')
    print('Data keys changed:')
    for k in sorted(set(r_data) | set(data)):
        old, new = r_data.get(k, '<absent>'), data.get(k, '<absent>')
        if old != new:
            print(f'  {k}: {short(old)} -> {short(new)}')
    print('State: ' + ', '.join(
        f'{k} {state.get(k)!r}' for k in (
            'folder_path', 'load_checkpoint', 'read_checkpoint',
            'checkpoint_freq_iter', 'log_freq')))
    print(f"Epochs: {test['optimization']['epochs']}, batch size per GPU: "
          f"{data.get('batch_size')}")
    job_items = [f'{k} {v}' for k, v in new_values.items()]
    if args.gpu_model is None and gpu_model is not None:
        job_items.append(f'GPU_MODEL {gpu_model} (kept from the job config)')
    elif args.gpu_model is not None and source_gpu_models:
        old = '' if source_gpu_models[0] is None else str(source_gpu_models[0])
        if old.lower() not in GPU_MODEL_NONE and old != args.gpu_model:
            job_items[-1] += f' (replaces {old} of the job config)'
    print('Job: ' + ', '.join(job_items))
    if gpu_model is None:
        print('NOTE: no GPU model (no --gpu_model, and the job config sets '
              'none): the job can land on any GPU with 80 GB (A100 / H100 80 '
              'GB or H200). A recipe that needs more than 80 GB per GPU, such '
              'as TERRA-96M at batch 256, runs out of GPU memory on the 80 GB '
              'cards.')
    if lengths_record is not None:
        print(f"Per-cell lengths: {lengths_record['n_cells']:,} cells of "
              f"layout {lengths_record['layout'].get('name')} (made "
              f"{lengths_record.get('created')}); start-up does not read "
              'every corpus row for them.')
    else:
        print('NOTE: no --precomputed_n_nonzero_tokens: at start-up every '
              'rank reads every corpus row for the per-cell lengths (about '
              '2 h 50 min on Lustre at TERRA 7abf568). Make the lists with '
              'analysis/data_preparation/save_layout_n_nonzero_tokens.lsf.')
    print('Check against the corpus record (as train() runs it): passed')
    print(f'Wrote {model_out}')
    print(f'Wrote {job_out}')
    print(f'Submit: cd {terra_dir} && bash scripts/bsub_submit_tiger.sh '
          f'{rel_job}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--job_config', required=True,
                   help='Job config of the recipe (it names the model config).')
    p.add_argument('--layout_config',
                   default='${TERRA_REPO_DIR}/configs/model/hst_corpus_110m/'
                           'hst_corpus_110m_knn10_seq256.yaml',
                   help='Committed model config that reads the new corpus in '
                        "the recipe's layout (default: 10 neighbours x 256 "
                        'genes).')
    p.add_argument('--terra_dir', default='${TERRA_REPO_DIR}',
                   help='TERRA checkout whose configs/model and configs/job '
                        'folders get the new configs (default: '
                        '$TERRA_REPO_DIR).')
    p.add_argument('--config_name', default=None,
                   help='File name (without .yaml) of both new configs '
                        '(default: <job config name>_test<gpus>gpu).')
    p.add_argument('--run_name', required=True,
                   help='New RUN_NAME (the wandb run id with EXPERIMENT_NAME).')
    p.add_argument('--gpus', type=int, default=1)
    p.add_argument('--cores', type=int, default=24)
    p.add_argument('--mem_gb', type=int, default=128)
    p.add_argument('--checkpoint_freq_iter', type=int, default=10**9,
                   help='Mid-epoch checkpoint every N iterations (default: '
                        'none; each is about 0.6 GB).')
    p.add_argument('--log_freq', type=int, default=None,
                   help="Default: the recipe's.")
    p.add_argument('--epochs', type=int, default=None,
                   help="Default: the recipe's.")
    p.add_argument('--precomputed_split', default=None,
                   help="Another split pickle of the corpus (default: the "
                        "layout config's train split).")
    p.add_argument('--precomputed_n_nonzero_tokens', default=None,
                   help='Per-cell lengths list of the new corpus for the '
                        "recipe's layout, written by analysis/data_preparation/"
                        'save_layout_n_nonzero_tokens.py (may use '
                        "${TERRA_DATA_DIR}; quote it). Checked against its "
                        '.json record.')
    p.add_argument('--gpu_model', default=None,
                   help='Run only on GPUs of this model, as `lshosts -gpu -w` '
                        'names it (e.g. NVIDIAH200): sets GPU_MODEL in the '
                        "job config, which the TERRA checkout's scripts/"
                        'bsub_script_tiger*.sh turn into an LSF gmodel '
                        "requirement. Default: the job config's GPU_MODEL, if "
                        'it has one; otherwise any GPU with 80 GB.')
    p.add_argument('--overwrite', action='store_true')
    main(p.parse_args())
