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

Other recipe values (--set SECTION.KEY=YAML_VALUE, repeatable): each sets one
key of the new model config, e.g. --set data.panel_subsample=true or
--set optimization.lr=4.0e-05 (seed, the top-level key, as --set seed=1). The
value is read with yaml.safe_load, as TERRA reads the config (write 1.0e-05 or
1.0e+05: 1e-05 and 1.0e5 are strings to YAML and refused; null for no
value). They are set
after the layout keys and --epochs, before the check below, and are listed in
the new model config's header comment and in the output. A new key is added
at the end of its section; a section must exist in the recipe (nested keys:
SECTION.KEY.SUBKEY, every key but the last an existing mapping). Refused,
since the configs written here must read the corpus as the layout config
describes it and start a new run: the layout keys (LAYOUT_KEYS below), the
tokenizer settings (TERRA's NORM_METHOD_KEYS and OPTIONAL_KEYS), the dropped
keys (DROP_KEYS), data.precomputed_* (use --precomputed_split and
--precomputed_n_nonzero_tokens), the values with their own option
(optimization.epochs, state.log_freq, state.checkpoint_freq_iter) and the
resume keys (state.folder_path, state.load_checkpoint, state.read_checkpoint).

Gene-panel subsampling (TERRA terra.datasets.panel_subsampling; data keys
panel_subsample, panel_subsample_prob, panel_subsample_min_ratio,
panel_subsample_max_ratio, panel_subsample_min_index_genes): when the new
model config has a key named like them (panel_subsampl..., in any section),
TERRA checks it as train() checks it at start-up (keys outside the data
section, unknown keys, value ranges), with the config's seed (absent: 0).
With the option on, train()'s refusals of other options are checked too
(_check_panel_subsampling: tokenizer_type cell_graph, no sampling_strategy, no
gene_panel metatoken or enabled correction reading gene_panel_value, no
normalization by sums over a cell's genes). The TERRA this script imports
must have the module (before the merge: an export of the review branch first
on PYTHONPATH; see the README, "Model Training"). The job trains with the
TERRA of its job config's TRAINING_SCRIPT_PATH
(${TERRA_REPO_DIR}/src/terra/training/main.py, expanded as the submit script
expands it; on the farm the job's venv has that checkout installed in
editable mode). A TERRA without gene-panel subsampling ignores the keys and
trains without it: if the job's TERRA has no module, the configs are written
for the dry run only, and a warning replaces the Submit line. The
analysis/model_training/check_panel_subsampling.py dry run checks such a
config on the corpus rows before GPU time is spent.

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

The same run with gene-panel subsampling (a pilot arm: the baseline's options,
another run and config name, and the subsampling keys; a diff of the two model
configs without comments shows only the set keys):
  python analysis/model_training/make_test_run_configs.py \\
      --job_config /nfs/team361/sb75/terra/configs/job/hst_corpus_110m/hst_corpus_110m_terra96m.yaml \\
      --run_name terra96m_corpus16x512_psub_a \\
      --config_name hst_corpus_110m_terra96m_corpus16x512_psub_a \\
      --gpus 8 --cores 64 --mem_gb 1024 --gpu_model NVIDIAH200 \\
      --checkpoint_freq_iter 10000 \\
      --precomputed_n_nonzero_tokens '${TERRA_DATA_DIR}/tokenizer/hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_16_8704_n_nonzero_tokens_train_10x256.pkl' \\
      --set data.panel_subsample=true --set data.panel_subsample_prob=0.5 \\
      --set data.panel_subsample_min_ratio=0.25 \\
      --set data.panel_subsample_max_ratio=1.0 \\
      --set data.panel_subsample_min_index_genes=10 \\
      --set data.derive_training_genes=false
"""

import argparse
import copy
import json
import math
import os
import re
import subprocess
import sys
import warnings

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
# Keys --set refuses besides the data keys of the corpus (layout, tokenizer
# settings, dropped and precomputed files): the values set with an option of
# this script, and the resume keys (the configs written here start a new run)
SET_OPTION_KEYS = {
    ('optimization', 'epochs'): '--epochs',
    ('state', 'log_freq'): '--log_freq',
    ('state', 'checkpoint_freq_iter'): '--checkpoint_freq_iter',
}
SET_RESUME_KEYS = ('folder_path', 'load_checkpoint', 'read_checkpoint')
# Gene-panel subsampling (TERRA): train()'s start-up check refuses the keys
# named with this prefix that are misspelt or outside the data section (the
# prefix of terra.datasets.panel_subsampling; a test pins the two together)
PANEL_SUBSAMPLE_PREFIX = 'panel_subsampl'
PANEL_SUBSAMPLING_FILE = os.path.join('src', 'terra', 'datasets',
                                      'panel_subsampling.py')
# The module, relative to the folder of the training script (terra/training)
PANEL_SUBSAMPLING_FROM_TRAINING = os.path.join('..', 'datasets',
                                               'panel_subsampling.py')
# The job config's ${TERRA_*} variables, as the submit script expands them
TERRA_VARIABLE = re.compile(r'\$\{(TERRA_[A-Z_]+)\}')
ABSENT = '<absent>'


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


def swap_layout_keys(recipe, layout, norm_method_keys, optional_keys,
                     layout_path):
    """
    A copy of the model config `recipe` that reads the corpus of the layout
    config `layout` (read from `layout_path`, named in the messages) in its
    layout: the recipe's DROP_KEYS, precomputed_epoch_* keys and tokenizer
    settings `optional_keys` are dropped, then every key of LAYOUT_KEYS and
    of the tokenizer settings (TERRA's NORM_METHOD_KEYS and OPTIONAL_KEYS,
    passed in) that the layout config has is copied from it. The other keys
    and sections stay the recipe's. Raises ValueError when the layout config
    lacks a REQUIRED_LAYOUT_KEYS key or the recipe reads another layout
    (seq_len_cell, seq_len_neighborhood, n_segments).

    Also used by analysis/inference/make_eval_folder.py, which swaps the
    corpus keys into a trained run's params.yaml for an evaluation.
    """
    r_data, l_data = recipe['data'], layout['data']
    missing = [k for k in REQUIRED_LAYOUT_KEYS if k not in l_data]
    if missing:
        raise ValueError(f"the layout config '{layout_path}' lacks {missing}.")
    # the recipe must read the layout config's layout
    for key in ('seq_len_cell', 'seq_len_neighborhood'):
        if r_data.get(key) != l_data[key]:
            raise ValueError(
                f'the recipe reads data.{key} = {r_data.get(key)!r}, the '
                f'layout config {l_data[key]!r}. Use a layout config with the '
                "recipe's layout (configs/model/hst_corpus_110m/"
                'hst_corpus_110m_knn<neighbours>_seq<genes>.yaml).')
    if 'n_segments' in r_data and r_data['n_segments'] != l_data['n_segments']:
        raise ValueError(
            f"the recipe's data.n_segments is {r_data['n_segments']!r}, the "
            f"layout config's {l_data['n_segments']!r}.")
    config = copy.deepcopy(recipe)
    data = config['data']
    dropped = [k for k in data
               if k in DROP_KEYS or k.startswith('precomputed_epoch')
               or k in optional_keys]
    for k in dropped:
        del data[k]
    for k in LAYOUT_KEYS + tuple(norm_method_keys) + tuple(optional_keys):
        if k in l_data:
            data[k] = copy.deepcopy(l_data[k])
    return config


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


def yaml_text(value):
    """`value` as YAML on one line (flow style), as --set takes it."""
    text = yaml.safe_dump(value, default_flow_style=True, width=10**9,
                          sort_keys=False).strip()
    # A plain scalar ends with the document end marker
    return text[:-4].rstrip() if text.endswith('\n...') else text


def parse_override(text):
    """The key path and value of one --set SECTION.KEY=YAML_VALUE."""
    name, sep, raw = text.partition('=')
    path = tuple(name.strip().split('.'))
    if not sep or not all(re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', part)
                          for part in path):
        fail(f'--set {text!r}: give SECTION.KEY=YAML_VALUE, e.g. '
             '--set data.panel_subsample=true.')
    if not raw.strip():
        fail(f'--set {text!r}: no value (write null for an empty one).')
    try:
        value = yaml.safe_load(raw)
    except yaml.YAMLError as e:
        fail(f'--set {text!r}: the value is not YAML ({e}).')
    number = number_read_as_string(raw, value)
    if number is not None:
        fail(f'--set {text!r}: YAML reads {raw.strip()} as a string, as TERRA '
             'would read it from the config; '
             + ('write the number with a dot and a signed exponent (e.g. '
                '1.0e-05 or 1.0e+05).' if math.isfinite(number) else
                'write .inf, -.inf or .nan.'))
    return path, value


def number_read_as_string(raw, value):
    """
    The number that the text `raw` of a --set value is to Python, if YAML
    reads it as the string `value` (YAML 1.1 floats need a dot and a signed
    exponent: 1e-05 and 1.0e5 are strings); None otherwise (also for a
    quoted string).
    """
    if not isinstance(value, str):
        return None
    try:
        return float(raw.strip())
    except ValueError:
        return None


def override_refusal(path, norm_method_keys, optional_keys):
    """Why --set may not set the key `path` (None if it may)."""
    if path in SET_OPTION_KEYS:
        return f'set it with {SET_OPTION_KEYS[path]}'
    if len(path) == 2 and path[0] == 'state' and path[1] in SET_RESUME_KEYS:
        return ('the configs written here start a new run (state.folder_path '
                'null, no resume)')
    if path[0] != 'data' or len(path) < 2:
        return None
    key = path[1]
    if key.startswith('precomputed_'):
        return ('a precomputed file of the corpus: give the split with '
                '--precomputed_split and the lengths with '
                '--precomputed_n_nonzero_tokens')
    if key in LAYOUT_KEYS:
        return ('a key of the corpus and the layout the model reads: it comes '
                'from --layout_config')
    if key in norm_method_keys or key in optional_keys:
        return ('a tokenizer setting of the corpus: it comes from '
                '--layout_config and must match the corpus record')
    if key in DROP_KEYS:
        return ("a file of the recipe's corpus, which is dropped (shifted_log "
                'reads no pf targets)')
    return None


def apply_override(config, path, value):
    """
    Set the key `path` of the model config `config` to `value` (a key of a
    section, or the top-level seed); returns the value it replaces (ABSENT
    for a new key). Fails for a section the recipe lacks, a key that is not
    a mapping where one is needed and a whole section.
    """
    dotted = '.'.join(path)
    if len(path) == 1 and path[0] != 'seed' and (
            path[0] not in config or isinstance(config[path[0]], dict)):
        sections = ', '.join(k for k, v in config.items()
                             if isinstance(v, dict))
        fail(f'--set {dotted}: give SECTION.KEY (sections of the recipe: '
             f'{sections}; the only top-level key that may be added is '
             'seed).')
    node = config
    for i, part in enumerate(path[:-1]):
        child = node.get(part)
        if not isinstance(child, dict):
            where = '.'.join(path[:i + 1])
            fail(f'--set {dotted}: the recipe has no section {where}.'
                 if child is None else
                 f'--set {dotted}: {where} is not a section of the recipe '
                 f'(it holds {short(child)}).')
        node = child
    old = node.get(path[-1], ABSENT)
    if isinstance(old, dict):
        fail(f'--set {dotted} would replace a whole section: set its keys '
             'one by one.')
    node[path[-1]] = copy.deepcopy(value)
    return old


def panel_subsample_keys(data):
    """Keys of a data section named like the gene-panel subsampling keys."""
    return [k for k in data if str(k).startswith(PANEL_SUBSAMPLE_PREFIX)]


def panel_subsample_paths(config, path=''):
    """
    Dotted paths of the keys of a model config (at any depth) named like the
    gene-panel subsampling keys: those of the data section and those
    elsewhere, which TERRA's train() refuses.
    """
    found = []
    if isinstance(config, dict):
        for key, value in config.items():
            name = f'{path}.{key}' if path else str(key)
            if str(key).startswith(PANEL_SUBSAMPLE_PREFIX):
                found.append(name)
            found += panel_subsample_paths(value, name)
    elif isinstance(config, (list, tuple)):
        for value in config:
            found += panel_subsample_paths(value, path)
    return found


def check_panel_subsampling(data, config, paths):
    """
    The gene-panel subsampler that TERRA's train() builds from the expanded
    data section `data` of the expanded model config `config` (None when the
    option is off), with train()'s start-up checks: where the keys are
    (check_key_placement), the keys (panel_subsampler_from_config) and, with
    the option on, the options it refuses (train._check_panel_subsampling).
    Fails with TERRA's message, or when the TERRA in use has no gene-panel
    subsampling (`paths`: the config's keys named like its keys); prints
    TERRA's warnings.
    """
    import terra
    try:
        from terra.datasets.panel_subsampling import (
            check_key_placement, panel_subsampler_from_config)
        from terra.training.train import _check_panel_subsampling
    except ImportError as e:
        fail(f'the config sets {paths}, but the TERRA in use '
             f'({os.path.dirname(os.path.abspath(terra.__file__))}) has no '
             f'gene-panel subsampling ({e}): its train() would ignore these '
             'keys. Run this script with a TERRA that has it first on '
             'PYTHONPATH: before it is merged, a git archive export of the '
             'review branch (git -C <TERRA checkout> archive '
             'origin/review/panel-subsampling src | tar -x -C <folder>, then '
             'PYTHONPATH=<folder>/src); after the merge, the venv of the '
             'pulled checkout. Do not switch a shared TERRA checkout to the '
             'review branch: jobs pending on it would start with that code.')
    seed = config.get('seed')
    seed = 0 if seed is None else int(seed)   # as train()'s resolve_seed
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            check_key_placement(config)
            subsampler = panel_subsampler_from_config(
                data, seed=seed, seq_len_cell=int(data['seq_len_cell']))
            if subsampler is not None:
                _check_panel_subsampling(
                    config, data.get('tokenizer_type'),
                    data.get('sampling_strategy'),
                    bool(data.get('use_sampler', False)))
        except ValueError as e:
            fail(f'gene-panel subsampling (the check train() runs at '
                 f'start-up): {e}')
    for w in caught:
        print(f'WARNING: {w.message}')
    return subsampler


def submit_environment(terra_dir):
    """
    The environment in which the TERRA submit script of `terra_dir`
    (scripts/bsub_script_tiger.sh) expands the job config's ${TERRA_*}: this
    shell's, after the tree's git-ignored scripts/cluster_env.sh, which the
    script sources when the tree has one.
    """
    script = os.path.join(terra_dir, 'scripts', 'cluster_env.sh')
    if not os.path.isfile(script):
        return dict(os.environ)
    result = subprocess.run(
        ['bash', '-c', '. "$1" > /dev/null 2>&1; exec "$2" -c "import json, '
         'os, sys; sys.stdout.write(json.dumps(dict(os.environ)))"', '_',
         script, sys.executable], capture_output=True, text=True)
    if result.returncode != 0:
        fail(f"could not source '{script}' (as the TERRA submit script does): "
             f'{result.stderr.strip()}')
    return json.loads(result.stdout)


def job_panel_subsampling_file(job_config, terra_dir):
    """
    The file of TERRA's gene-panel subsampling module in the TERRA the job
    runs, and the training script it is found from: the job config's
    TRAINING_SCRIPT_PATH (.../terra/training/main.py) with ${TERRA_*}
    expanded as the submit script of `terra_dir` expands them, or, without a
    resolvable TRAINING_SCRIPT_PATH, `terra_dir`'s.
    """
    scripts = find_key(job_config, 'TRAINING_SCRIPT_PATH')
    if len(scripts) == 1 and isinstance(scripts[0], str):
        env = submit_environment(terra_dir)
        script = TERRA_VARIABLE.sub(
            lambda m: env.get(m.group(1), m.group(0)), scripts[0])
        if '$' not in script:
            return (os.path.normpath(os.path.join(
                os.path.dirname(script), PANEL_SUBSAMPLING_FROM_TRAINING)),
                script)
    return os.path.join(terra_dir, PANEL_SUBSAMPLING_FILE), None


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

    # ---- the --set values: syntax and refused keys, before anything is read
    overrides = [parse_override(text) for text in args.overrides]
    seen = set()
    for path, _ in overrides:
        dotted = '.'.join(path)
        if path in seen:
            fail(f'--set {dotted} is given twice.')
        seen.add(path)
        reason = override_refusal(path, NORM_METHOD_KEYS, OPTIONAL_KEYS)
        if reason:
            fail(f'--set {dotted} is refused: {reason}.')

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
    r_data = recipe['data']

    # ---- the test model config: the recipe reading the layout config's
    # corpus in its layout
    try:
        test = swap_layout_keys(recipe, layout, NORM_METHOD_KEYS,
                                OPTIONAL_KEYS, layout_path)
    except ValueError as e:
        fail(str(e))
    data = test['data']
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
    # ---- the --set values (after the layout keys and --epochs)
    applied = [(path, value, apply_override(test, path, value))
               for path, value in overrides]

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
    # ---- gene-panel subsampling: train()'s start-up check of its keys
    panel_keys = panel_subsample_keys(data)
    panel_paths = panel_subsample_paths(test)
    panel_subsampler = (check_panel_subsampling(check, expand(
        copy.deepcopy(test)), panel_paths) if panel_paths else None)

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
    # ---- with gene-panel subsampling, the TERRA the job trains with must
    # have it: a TERRA without it ignores the keys and trains without it
    job_module, job_script = (
        job_panel_subsampling_file(job_test, terra_dir)
        if panel_subsampler is not None else (None, None))
    job_lacks_module = (job_module is not None
                        and not os.path.isfile(job_module))

    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    os.makedirs(os.path.dirname(job_out), exist_ok=True)
    written_by = ('(written by terra-reproducibility analysis/model_training/'
                  'make_test_run_configs.py)')
    gpus_text = f'1 node x {args.gpus} GPU(s)' + (
        f' {gpu_model}' if gpu_model is not None else '')
    set_lines = ''.join(f"# and --set {'.'.join(path)}={yaml_text(value)}\n"
                        for path, value, _ in applied)
    with open(model_out, 'w') as f:
        f.write(f'# Copy of {recipe_path}\n'
                f'# with the data keys of {layout_path}\n{set_lines}'
                f'# {written_by}\n')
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
    if applied:
        print('Set with --set:')
        for path, value, old in applied:
            print(f"  {'.'.join(path)}: "
                  f"{ABSENT if old is ABSENT else short(old)} -> "
                  f'{short(value)}')
        # (keys named like the gene-panel subsampling keys were checked by
        # TERRA above)
        added = ['.'.join(path) for path, _, old in applied
                 if old is ABSENT and not (
                     path[0] == 'data' and len(path) == 2
                     and path[1].startswith(PANEL_SUBSAMPLE_PREFIX))]
        if added:
            print('NOTE: keys the recipe does not have (added; check their '
                  f"spelling): {', '.join(added)}.")
    if panel_subsampler is not None:
        settings = ', '.join(f'{k} {v!r}' for k, v in
                             panel_subsampler.as_data_keys().items())
        print(f'Gene-panel subsampling: on ({settings}); checked as train() '
              'checks it at start-up, which records these values in '
              'params.yaml. Check the config on the corpus rows with '
              'check_panel_subsampling.lsf before the GPU job.')
    elif panel_keys:
        print('Gene-panel subsampling: off (data.panel_subsample is not '
              f"true); train() ignores {', '.join(panel_keys)}.")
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
    if job_lacks_module:
        source = (f'the job config\'s TRAINING_SCRIPT_PATH {job_script}'
                  if job_script is not None else f'--terra_dir {terra_dir}')
        print(f'WARNING: not for the GPU job yet: the job would train with the '
              f'TERRA of {source}, which has no {job_module}. That TERRA '
              'ignores the panel_subsample keys and would train without '
              'gene-panel subsampling. The configs are written for the dry run '
              '(check_panel_subsampling.lsf, with TERRA_REF set to a commit '
              'that has it). Submit the job only once that TERRA has gene-panel '
              'subsampling (after the merge and a git pull of the checkout, '
              'when no job is pending on it), and run this script again for '
              'the Submit line.')
    else:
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
    p.add_argument('--set', dest='overrides', action='append', default=[],
                   metavar='SECTION.KEY=YAML_VALUE',
                   help='Set one key of the new model config (repeatable; '
                        'the value is read with yaml.safe_load), e.g. '
                        '--set data.panel_subsample=true. Keys of the corpus '
                        'layout and tokenization, precomputed files, keys '
                        'with their own option and the resume keys are '
                        'refused (see above).')
    p.add_argument('--overwrite', action='store_true')
    main(p.parse_args())
