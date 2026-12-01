"""
Tests of the terra-reproducibility tools of TERRA's gene-panel subsampling
(terra.datasets.panel_subsampling, data.panel_subsample):

- analysis/model_training/make_test_run_configs.py --set SECTION.KEY=VALUE:
  the new model config differs from the one without --set by exactly the
  set keys (also in its text, comments aside), which its header comment and
  the output list; refused keys (corpus layout and tokenization, precomputed
  files, keys with their own option, resume keys), malformed values (also
  numbers that YAML reads as strings) and sections fail before anything is
  written; keys named like the gene-panel subsampling keys (TERRA's prefix,
  also misspelt or outside the data section) are checked as train() checks
  them at start-up (values, typos, placement, the options it refuses,
  TERRA's warnings); a TERRA without gene-panel subsampling is refused, and
  a job that would train with one (the TERRA of its TRAINING_SCRIPT_PATH,
  expanded as the submit script does) gets a warning instead of the Submit
  line;
- analysis/panel_robustness/panel_training.py: the panel models' gene-panel
  subsampling follows the recipe, never the reference model;
- analysis/model_training/check_panel_subsampling.py (the dry run) on a
  synthetic compact corpus (5 stored segments of 32 genes read as 3 x 16,
  as the 17 x 512 corpus is read as 11 x 256) with the generated config:
  PASS of its consistency and token-use gates, its report; it detects a
  subsampler that draws other rows' sub-panels and one without the
  index-cell floor; it refuses a config without the option; its token-use
  model gives the trimmed lists of TERRA's BlockMaskCollator and its sampler
  model the batches of TERRA's length-grouped sampler;
- the job script check_panel_subsampling.lsf.

TERRA must be importable (a commit with gene-panel subsampling):

  local:   PYTHONPATH=<terra>/src python -m pytest analysis/checks/test_panel_subsampling_tools.py -q
  farm22:  give this file by its absolute path to analysis/checks/run_terra_tests.lsf
           (pytest runs in the TERRA export of TERRA_REF). Before the merge, from a
           git archive export of this repository's review branch (the shared
           checkouts stay on their branch; the export needs the four folders of the
           archive line), with TERRA's review branch:
    cd /nfs/team361/sb75/terra && git fetch origin && cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && R=/nfs/team361/sb75/retok_checks/review_panel_subsampling/repro_$(git rev-parse --short=8 origin/review/panel-subsampling) && if [ ! -d "$R/analysis" ]; then mkdir -p "$R" && git archive origin/review/panel-subsampling analysis/checks analysis/model_training analysis/data_preparation analysis/panel_robustness | tar -x -C "$R"; fi && cd "$R/analysis/checks" && mkdir -p ../../logs/checks/run_terra_tests && TERRA_REF=origin/review/panel-subsampling PYTEST_ARGS="-q -p no:cacheprovider $R/analysis/checks/test_panel_subsampling_tools.py" bsub < run_terra_tests.lsf
           After the merge, from the shared checkout:
    cd /nfs/team361/sb75/terra && git fetch origin && cd /nfs/team361/sb75/terra-reproducibility && git pull && cd analysis/checks && mkdir -p ../../logs/checks/run_terra_tests && TERRA_REF=origin/feat/compact-tokenized-data PYTEST_ARGS="-q -p no:cacheprovider $PWD/test_panel_subsampling_tools.py" bsub < run_terra_tests.lsf
"""

import copy
import difflib
import hashlib
import importlib.util
import json
import os
import pickle
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

yaml = pytest.importorskip('yaml')
datasets = pytest.importorskip('datasets')
torch = pytest.importorskip('torch')
pytest.importorskip('terra')
ps = pytest.importorskip('terra.datasets.panel_subsampling')

from terra.datasets.compact import (compact_features,  # noqa: E402
                                    segment_length_dtype)
from terra.datasets.special_values import spv_layout  # noqa: E402
from terra.datasets.utils import save_precomputed_split  # noqa: E402
from terra.tokenizers.params import TOKENIZER_PARAMS_FILE  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
TRAINING = REPO / 'analysis' / 'model_training'
GENERATOR = TRAINING / 'make_test_run_configs.py'
CHECK = TRAINING / 'check_panel_subsampling.py'
CHECK_LSF = TRAINING / 'check_panel_subsampling.lsf'
SAVE_LENGTHS = (REPO / 'analysis' / 'data_preparation'
                / 'save_layout_n_nonzero_tokens.py')

# The toy corpus: 5 stored segments (cell + 4 neighbours) of 32 entries,
# read as 3 x 16 (cell + 2 neighbours), as 17 x 512 is read as 11 x 256
N_NEIGHS, STRIDE = 4, 32
MIS = (N_NEIGHS + 1) * STRIDE
SEQ_LEN_CELL, N_SEGMENTS = 16, 3
GENE0, N_GENES = 10, 200            # gene token ids 10..209
ROWS_PER_BATCH = 70
# batch -> panel: three batches of a large panel (cells with up to 60 genes:
# refilled and strict-prefix segments), three of a targeted one
BATCH_PANEL = {0: 'large', 1: 'large', 2: 'large', 3: 'small', 4: 'small',
               5: 'small'}
HELDOUT = '900_batch5'
# Their gene_panel values: the legacy spv_gene_panel<N> tokens of the ~5K
# and 300-599 classes of the dry run's report
PANEL_LABEL = {'large': 5000, 'small': 300}
NAME = 'toy_compact_knn_4'
PANEL_SET = ('data.panel_subsample=true', 'data.panel_subsample_prob=0.5',
             'data.panel_subsample_min_ratio=0.25',
             'data.panel_subsample_max_ratio=1.0',
             'data.panel_subsample_min_index_genes=10',
             'data.derive_training_genes=false')
PANEL_VALUES = {'panel_subsample': True, 'panel_subsample_prob': 0.5,
                'panel_subsample_min_ratio': 0.25,
                'panel_subsample_max_ratio': 1.0,
                'panel_subsample_min_index_genes': 10,
                'derive_training_genes': False}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cps = _load('check_panel_subsampling', CHECK)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _token_dict():
    token_dict = {'<pad>': 0, '<mask>': 1}
    for key in ('spv_gene_panel300', 'spv_gene_panel5000', 'spv_assay_x',
                'spv_species_y', 'spv_tissue_z'):
        token_dict[key] = len(token_dict)
    for i in range(N_GENES):
        token_dict[f'ENSG{i:011d}'] = GENE0 + i
    return token_dict


def _rows(token_dict):
    """Compact rows of the toy corpus, in its row order."""
    rng = np.random.default_rng(2026)
    tie = rng.uniform(0.1, 2.0, GENE0 + N_GENES)
    genes = GENE0 + rng.permutation(N_GENES)
    panels = {'large': genes[:150], 'small': genes[150:190]}
    sizes = {'large': (10, 60), 'small': (10, 22)}
    subtract = spv_layout(token_dict).subtract
    rows = []
    for b, kind in BATCH_PANEL.items():
        panel_value = (token_dict[f'spv_gene_panel{PANEL_LABEL[kind]}']
                       - subtract)
        for i in range(ROWS_PER_BATCH):
            tokens, values, lengths = [], [], []
            for s in range(N_NEIGHS + 1):
                # a few empty stored neighbours (pad_empty_neighbors)
                n = (0 if s > 0 and rng.random() < 0.03
                     else int(rng.integers(*sizes[kind], endpoint=True)))
                cell = rng.choice(panels[kind], n, replace=False)
                counts = 1 + rng.geometric(0.45, n)
                order = np.lexsort((cell, tie[cell], -counts))
                tokens.append(cell[order][:STRIDE])
                values.append(np.log1p(counts[order][:STRIDE]))
                lengths.append(min(n, STRIDE))
            coords = np.concatenate([[0.0], rng.normal(0, 20, N_NEIGHS)])
            rows.append({
                'rel_x_coord': coords.astype(np.float32),
                'rel_y_coord': coords[::-1].astype(np.float32),
                'cell_id': f'900_batch{b}_c{i}',
                'batch_value': np.array([3 + b], np.int32),
                'gene_panel_value': np.array([panel_value], np.int32),
                'assay_value': np.array([2], np.int32),
                'species_value': np.array([1], np.int32),
                'tissue_value': np.array([7], np.int32),
                'gene_tokens': np.concatenate(tokens).astype(np.int16),
                'gene_expr': np.concatenate(values).astype(np.float32),
                'n_nonzero_tokens': np.int32(sum(lengths)),
                'segment_lengths': np.array(
                    lengths, segment_length_dtype(MIS)),
                'model_input_size': np.int32(MIS),
            })
    return rows


DATA_KEYS = {
    'rank_cell_norm_method': None, 'rank_gene_norm_method': None,
    'rank_count_norm_method': None, 'count_cell_norm_method': None,
    'count_gene_norm_method': None, 'count_count_norm_method': 'shifted_log',
    'stable_rank_ties': True, 'rank_tie_break_norm_factor': 'tie_break_mean',
    'eliminate_stored_zeros': True, 'pad_empty_neighbors': True,
    'zero_expr_from_raw_counts': False,
    'gcrd_basis_target_read_depth': 153.4768,
    'gcrd_target_read_depth_per_gene': 0.0487, 'seurat_loess_span': 0.75}


@pytest.fixture(scope='module')
def toy(tmp_path_factory):
    """
    The toy corpus with its tokenizer record, train split (the held-out
    batch excluded) and lengths lists (save_layout_n_nonzero_tokens.py:
    2x16, the layout read, and 2x32, the full stored segments), under
    ${TOY_DATA_DIR}; a TERRA checkout stand-in (configs and the gene-panel
    subsampling module file) with a layout config, a recipe and its job
    config.
    """
    root = tmp_path_factory.mktemp('panel_subsampling_tools')
    data_dir = root / 'data'
    tok = data_dir / 'tokenizer'
    tok.mkdir(parents=True)
    token_dict = _token_dict()
    with open(tok / 'token_dictionary.pkl', 'wb') as f:
        pickle.dump(token_dict, f)
    norm_factors = data_dir / 'norm_factors.csv'
    norm_factors.write_text('gene_id,tie_break_mean\nENSG00000000000,1.0\n')
    corpus = data_dir / 'gold' / f'{NAME}.dataset'
    features = compact_features(np.dtype(np.int16), MIS,
                                include_special_tokens=True,
                                add_neigh_cell_ids=False)
    datasets.Dataset.from_list(_rows(token_dict), features=features
                               ).save_to_disk(str(corpus), num_shards=2)
    record = {
        'tokenizer': 'CellGraphTokenizer', 'terra_version': None,
        'model_input_size': MIS, 'n_neighs': N_NEIGHS,
        'include_zero_expr_genes': False, 'include_special_tokens': True,
        'special_tokens': None, **DATA_KEYS, 'storage_format': 'compact',
        'pf_targets_file_path': None, 'pf_targets_sha256': None,
        'uses_pf_targets': False,
        'norm_factor_file_path': str(norm_factors),
        'norm_factor_sha256': _sha256(norm_factors),
        'uses_norm_factors': True,
        'token_dictionary_sha256': _sha256(tok / 'token_dictionary.pkl')}
    (corpus / TOKENIZER_PARAMS_FILE).write_text(json.dumps(record, indent=2))
    ds = datasets.load_from_disk(str(corpus))
    batch_of = np.array(['_'.join(c.split('_')[:2]) for c in ds['cell_id']])
    train_rows = np.flatnonzero(batch_of != HELDOUT)
    split = tok / f'{NAME}_precomputed_split_train.pkl'
    save_precomputed_split(ds, train_rows.tolist(), str(split),
                           excluded_batch_ids=[HELDOUT])
    result = subprocess.run(
        [sys.executable, str(SAVE_LENGTHS), '--tokenized_data_folder_path',
         str(corpus), '--tokenizer_folder_path', str(tok),
         '--precomputed_split', str(split), '--layouts', '2x16', '2x32',
         '--workers', '1'], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr

    terra_dir = root / 'terra'
    (terra_dir / 'configs' / 'model' / 'toy').mkdir(parents=True)
    (terra_dir / 'configs' / 'job' / 'toy').mkdir(parents=True)
    module = terra_dir / 'src' / 'terra' / 'datasets' / 'panel_subsampling.py'
    module.parent.mkdir(parents=True)
    module.write_text('# stand-in: the checkout has gene-panel subsampling\n')
    var = '${TOY_DATA_DIR}'
    layout = {'seed': 0, 'data': {
        'dataset_name': 'toy', 'tokenizer_type': 'cell_graph',
        'model_input_size': MIS, 'n_neighs': N_NEIGHS,
        'seq_len_cell': SEQ_LEN_CELL,
        'seq_len_neighborhood': (N_SEGMENTS - 1) * SEQ_LEN_CELL,
        'n_segments': N_SEGMENTS, 'tokenized_seq_len_cell': STRIDE,
        'truncate_neighbors': True, **DATA_KEYS,
        'raw_data_folder_path': f'{var}/silver',
        'token_dict_folder_path': f'{var}/tokenizer/token_dictionary.pkl',
        'tokenized_data_folder_path': f'{var}/gold/{NAME}.dataset',
        'norm_factor_file_path': f'{var}/norm_factors.csv',
        'precomputed_split': f'{var}/tokenizer/{split.name}',
        'val_batch_ids': [HELDOUT], 'test_batch_ids': []}}
    recipe = {
        'seed': 0,
        'data': {
            'dataset_name': 'toy', 'tokenizer_type': 'cell_graph',
            'seq_len_cell': SEQ_LEN_CELL,
            'seq_len_neighborhood': (N_SEGMENTS - 1) * SEQ_LEN_CELL,
            'n_segments': N_SEGMENTS,
            'tokenized_data_folder_path': '/old/corpus.dataset',
            'precomputed_n_nonzero_tokens': '/old/lengths.pkl',
            'pf_targets_file_path': '/old/pf_targets.csv',
            'sampling_strategy': None, 'batch_size': 8, 'num_workers': 2,
            'pin_memory': False, 'sep_gene_tokens_neb': False,
            'use_sampler': True, 'n_special_values': 10, 'nz_spc': False,
            'mega_batch_mult_max': 1000},
        'meta': {'api_version': 'v3', 'add_cls': False, 'gt_type': 'combined',
                 'count_encoding': 'mlp', 'n_value_bins': 20,
                 'cell_pos_enc': 'coord', 'enc_depth': 1, 'enc_emb_dim': 16,
                 'pred_depth': 1, 'pred_emb_dim': 8, 'num_heads': 2,
                 'mlp_ratio': 4, 'special_tokens': [], 'pos_learnable': False,
                 'use_bfloat16': False, 'use_flash_attention': False,
                 'use_layer_norm': True, 'predict_gene': True},
        'mask': {'n_contexts': 1, 'n_targets': 1, 'block_masking': True,
                 'cell_masking': False, 'targets_list': None,
                 'context_mask_size': 200, 'target_mask_size': 50,
                 'per_block_mask_ratio': 0.8, 'sample_segments': True,
                 'special_token_pad_ratio': 0.0,
                 'restrict_special_attention': False},
        'optimization': {'warmup': 1, 'epochs': 5, 'ema': [0.9995, 1.0],
                         'start_lr': 1.0e-06, 'lr': 6.0e-05,
                         'final_lr': 1.0e-06, 'weight_decay': 0.04,
                         'final_weight_decay': 0.4, 'ipe_scale': 1.0,
                         'clip_grad': 2.0},
        'state': {'log_freq': 20, 'checkpoint_freq': 1,
                  'checkpoint_freq_iter': 5000, 'write_tag': 'terra',
                  'folder_path': None, 'load_checkpoint': False,
                  'read_checkpoint': None}}
    layout_path = terra_dir / 'configs' / 'model' / 'toy' / 'toy_layout.yaml'
    layout_path.write_text(yaml.safe_dump(layout, sort_keys=False))
    recipe_path = terra_dir / 'configs' / 'model' / 'toy' / 'toy_recipe.yaml'
    recipe_path.write_text(yaml.safe_dump(recipe, sort_keys=False))
    job_path = terra_dir / 'configs' / 'job' / 'toy' / 'toy_recipe.yaml'
    job_path.write_text(
        '# toy job config\njob_requirement:\n  NUM_NODES: 4\n'
        '  NUM_GPUS_NODE: 8  # GPUs per node\n  NUM_PROCESSES_NODE: 64\n'
        '  MEM_NODE: 1024\nartifact:\n  RUN_NAME: "toy_run_1"\n'
        f'runner_script:\n  CONFIG_FILE: "{recipe_path}"\n')
    return {'root': root, 'data_dir': data_dir, 'tok': tok, 'corpus': corpus,
            'split': split, 'terra_dir': terra_dir, 'module': module,
            'layout': layout_path, 'recipe': recipe_path, 'job': job_path,
            'lengths': f'{var}/tokenizer/{NAME}_n_nonzero_tokens_train_2x16.pkl',
            's_lengths': tok / f'{NAME}_n_nonzero_tokens_train_2x32.pkl',
            'n_train': len(train_rows)}


def _env(toy):
    env = {k: v for k, v in os.environ.items() if k != 'TERRA_REPO_DIR'}
    env['TOY_DATA_DIR'] = str(toy['data_dir'])
    return env


def _argv(toy, name, *extra, terra_dir=None):
    return ['--job_config', str(toy['job']), '--layout_config',
            str(toy['layout']), '--terra_dir',
            str(terra_dir or toy['terra_dir']), '--run_name', f'{name}_1',
            '--config_name', name, '--gpus', '8', '--cores', '64',
            '--mem_gb', '1024', '--checkpoint_freq_iter', '10000',
            '--precomputed_n_nonzero_tokens', toy['lengths'], *extra]


def _sets(*values):
    return [x for v in values for x in ('--set', v)]


def _outputs(toy, name):
    return (toy['terra_dir'] / 'configs' / 'model' / 'toy' / f'{name}.yaml',
            toy['terra_dir'] / 'configs' / 'job' / 'toy' / f'{name}.yaml')


def _generate(toy, name, *extra, terra_dir=None):
    """The generator as a program: (return code, stdout, stderr)."""
    result = subprocess.run(
        [sys.executable, str(GENERATOR),
         *_argv(toy, name, *extra, terra_dir=terra_dir)],
        capture_output=True, text=True, env=_env(toy))
    return result.returncode, result.stdout, result.stderr


@pytest.fixture
def generate_here(toy, monkeypatch, capsys):
    """The generator in this process (fast; refusals and patched TERRA):
    (return code, stdout, stderr)."""
    monkeypatch.delenv('TERRA_REPO_DIR', raising=False)
    monkeypatch.setenv('TOY_DATA_DIR', str(toy['data_dir']))

    def run(name, *extra, terra_dir=None):
        capsys.readouterr()
        monkeypatch.setattr(sys, 'argv', [str(GENERATOR), *_argv(
            toy, name, *extra, terra_dir=terra_dir)])
        try:
            runpy.run_path(str(GENERATOR), run_name='__main__')
            code = 0
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 1
        out = capsys.readouterr()
        return code, out.out, out.err
    return run


@pytest.fixture(scope='module')
def configs(toy):
    """The model configs without and with the pilot's --set keys."""
    out = {}
    for name, extra in (('toy_base', []), ('toy_psub', _sets(*PANEL_SET))):
        code, stdout, stderr = _generate(toy, name, *extra)
        assert code == 0, stdout + stderr
        out[name] = (*_outputs(toy, name), stdout)
    return out


# ------------------------------------------- make_test_run_configs.py --set

def _body(path):
    """The config's lines without comment lines."""
    return [line for line in Path(path).read_text().splitlines()
            if not line.lstrip().startswith('#')]


def test_set_adds_exactly_the_set_keys(toy, configs):
    base_model, base_job, _ = configs['toy_base']
    model, job, stdout = configs['toy_psub']
    base = yaml.safe_load(base_model.read_text())
    psub = yaml.safe_load(model.read_text())
    # The values, and nothing else changed
    assert {k: psub['data'][k] for k in PANEL_VALUES} == PANEL_VALUES
    without = copy.deepcopy(psub)
    for key in PANEL_VALUES:
        del without['data'][key]
    assert without == base
    # In the text (comments aside): the set keys, added at the end of the
    # data section, are the only difference
    diff = [line for line in difflib.ndiff(_body(base_model), _body(model))
            if line[:2] in ('- ', '+ ')]
    assert diff == [f'+   {k}: {yaml.safe_dump(v).splitlines()[0]}'
                    for k, v in PANEL_VALUES.items()]
    # The header comment and the output list them
    header = model.read_text().splitlines()[:len(PANEL_SET) + 3]
    for text in PANEL_SET:
        assert f'# and --set {text}' in header
    assert not any('--set' in line
                   for line in base_model.read_text().splitlines())
    assert 'Set with --set:' in stdout
    assert '  data.panel_subsample: <absent> -> True' in stdout
    assert '  data.panel_subsample_min_index_genes: <absent> -> 10' in stdout
    assert ('NOTE: keys the recipe does not have (added; check their '
            'spelling): data.derive_training_genes.') in stdout
    assert 'ignores keys' not in stdout
    assert ("Gene-panel subsampling: on (panel_subsample True, "
            "panel_subsample_prob 0.5, panel_subsample_min_ratio 0.25, "
            "panel_subsample_max_ratio 1.0, panel_subsample_min_index_genes "
            "10, panel_subsample_rng 'splitmix64-v1')") in stdout
    # The data keys the recipe's corpus had are replaced or dropped as before
    assert 'precomputed_n_nonzero_tokens' in psub['data']
    assert 'pf_targets_file_path' not in psub['data']
    # The job configs differ in RUN_NAME and CONFIG_FILE only
    diff = [line for line in difflib.ndiff(_body(base_job), _body(job))
            if line[:2] in ('- ', '+ ')]
    assert len(diff) == 4 and all(
        'RUN_NAME' in line or 'CONFIG_FILE' in line for line in diff)


def test_set_other_keys(toy, generate_here):
    code, out, err = generate_here(
        'toy_other', *_sets('optimization.lr=4.0e-05', 'seed=3',
                            'mask.sample_segments=false',
                            'optimization.ema=[0.999, 1.0]',
                            'data.batch_size=4', 'data.new_key=null'))
    assert code == 0, out + err
    config = yaml.safe_load(_outputs(toy, 'toy_other')[0].read_text())
    assert config['optimization']['lr'] == 4.0e-05
    assert config['optimization']['ema'] == [0.999, 1.0]
    assert config['seed'] == 3 and config['mask']['sample_segments'] is False
    assert config['data']['batch_size'] == 4
    assert 'new_key' in config['data'] and config['data']['new_key'] is None
    assert '  optimization.lr: 6e-05 -> 4e-05' in out
    assert '  seed: 0 -> 3' in out
    assert ('NOTE: keys the recipe does not have (added; check their '
            'spelling): data.new_key.') in out
    assert 'Gene-panel subsampling' not in out
    text = _outputs(toy, 'toy_other')[0].read_text()
    assert '# and --set optimization.ema=[0.999, 1.0]\n' in text
    assert '# and --set data.new_key=null\n' in text


@pytest.mark.parametrize('value, message', [
    ('data.seq_len_cell=8', 'comes from --layout_config'),
    ('data.truncate_neighbors=false', 'comes from --layout_config'),
    ('data.tokenized_data_folder_path=/x', 'comes from --layout_config'),
    ('data.count_count_norm_method=log1p', 'tokenizer setting'),
    ('data.stable_rank_ties=false', 'tokenizer setting'),
    ('data.precomputed_split=/x.pkl', '--precomputed_split'),
    ('data.precomputed_n_nonzero_tokens=/x.pkl',
     '--precomputed_n_nonzero_tokens'),
    ('data.precomputed_epoch_splits=/x.pkl', 'precomputed file'),
    ('data.pf_targets_file_path=/x.csv', 'dropped'),
    ('optimization.epochs=2', 'set it with --epochs'),
    ('state.log_freq=5', 'set it with --log_freq'),
    ('state.checkpoint_freq_iter=5', 'set it with --checkpoint_freq_iter'),
    ('state.folder_path=/run', 'start a new run'),
    ('state.load_checkpoint=true', 'start a new run'),
    ('state.read_checkpoint=x.pth.tar', 'start a new run'),
])
def test_set_refused_keys(toy, generate_here, value, message):
    code, out, err = generate_here('toy_refused', '--set', value)
    assert code == 1 and 'is refused' in err and message in err, out + err
    assert not any(p.exists() for p in _outputs(toy, 'toy_refused'))


@pytest.mark.parametrize('values, message', [
    (['data.panel_subsample'], 'give SECTION.KEY=YAML_VALUE'),
    (['data.panel subsample=true'], 'give SECTION.KEY=YAML_VALUE'),
    (['data.panel_subsample='], 'no value (write null'),
    (['optimization.lr=1e-05'], 'write the number with a dot'),
    (['optimization.lr=1.0e5'], 'write the number with a dot and a signed '
     'exponent (e.g. 1.0e-05 or 1.0e+05)'),
    (['optimization.lr=-2.5E3'], 'YAML reads -2.5E3 as a string'),
    (['data.batch_size=inf'], 'write .inf, -.inf or .nan'),
    (['data.x=[1'], 'is not YAML'),
    (['datta.panel_subsample=true'], 'no section datta'),
    (['optimization.ema.x=1'], 'optimization.ema is not a section'),
    (['data=1'], 'give SECTION.KEY'),
    (['sed=1'], 'give SECTION.KEY'),
    (['meta=1'], 'give SECTION.KEY'),
    (['data.batch_size=4', 'data.batch_size=8'], 'is given twice'),
])
def test_set_malformed(toy, generate_here, values, message):
    code, out, err = generate_here('toy_malformed', *_sets(*values))
    assert code == 1 and message in err, out + err
    assert not any(p.exists() for p in _outputs(toy, 'toy_malformed'))


@pytest.mark.parametrize('values, message', [
    (['data.panel_subsample=true', 'data.panel_subsample_prob=0'],
     'data.panel_subsample_prob must be in (0, 1]'),
    (['data.panel_subsample=true', 'data.panel_subsample_prob=1.5'],
     'data.panel_subsample_prob must be in (0, 1]'),
    (['data.panel_subsample=true', 'data.panel_subsample_prob=true'],
     'data.panel_subsample_prob must be a number'),
    (['data.panel_subsample=true', 'data.panel_subsample_min_ratio=0.6',
      'data.panel_subsample_max_ratio=0.5'],
     'data.panel_subsample_max_ratio must be in'),
    (['data.panel_subsample=true', 'data.panel_subsample_min_index_genes=17'],
     'data.panel_subsample_min_index_genes must be in [1, 16]'),
    (['data.panel_subsample=true', 'data.panel_subsample_min_index_genes=2.5'],
     'data.panel_subsample_min_index_genes must be an integer'),
    (['data.panel_subsample="on"'], 'data.panel_subsample must be true or false'),
    (['data.panel_subsample=true', 'data.panel_subsample_rng=other-v2'],
     'data.panel_subsample_rng is'),
    # a misspelt key, also with the option off
    (['data.panel_subsample_probb=0.5'], 'Unknown data key'),
    (['data.panel_subsample=true', 'data.panel_subsample_max_ration=0.9'],
     'Unknown data key'),
    # the options train() refuses gene-panel subsampling with
    (['data.panel_subsample=true', 'data.sampling_strategy=rand_sampling'],
     'data.sampling_strategy'),
    (['data.panel_subsample=true', 'meta.special_tokens=[gene_panel]'],
     'gene panel as a model input'),
])
def test_set_panel_values_checked_as_train_does(toy, generate_here, values,
                                                message):
    code, out, err = generate_here('toy_bad_panel', *_sets(*values))
    assert code == 1 and message in err, out + err
    assert 'the check train() runs at start-up' in err
    assert not any(p.exists() for p in _outputs(toy, 'toy_bad_panel'))


def test_set_panel_warnings(toy, generate_here):
    # Off with other keys: TERRA's warning, nothing checked further
    code, out, err = generate_here(
        'toy_off', *_sets('data.panel_subsample=false',
                          'data.panel_subsample_prob=0.7'))
    assert code == 0, out + err
    assert ('WARNING: data.panel_subsample is off, so '
            'data.panel_subsample_prob is ignored.') in out
    assert ('Gene-panel subsampling: off (data.panel_subsample is not true); '
            'train() ignores panel_subsample, panel_subsample_prob.') in out
    # Without the length-grouped sampler: TERRA's warning
    code, out, err = generate_here(
        'toy_no_sampler', *_sets('data.panel_subsample=true',
                                 'data.use_sampler=false'))
    assert code == 0, out + err
    assert 'WARNING: data.panel_subsample with data.use_sampler false' in out


def test_set_needs_terra_with_panel_subsampling(toy, generate_here,
                                                monkeypatch, tmp_path):
    # A TERRA without the module (as before the feature): refused; the
    # message points to an export, never to switching a shared checkout
    with monkeypatch.context() as m:
        m.setitem(sys.modules, 'terra.datasets.panel_subsampling', None)
        code, out, err = generate_here('toy_old_terra',
                                       *_sets('data.panel_subsample=true'))
    assert code == 1 and 'has no gene-panel subsampling' in err, out + err
    assert "train() would ignore these keys" in err
    assert 'git archive export of the review branch' in err
    assert 'Do not switch a shared TERRA checkout' in err
    assert 'Pull a TERRA' not in err
    # The job's TERRA (here --terra_dir: the job config has no
    # TRAINING_SCRIPT_PATH) without it: the configs are written for the dry
    # run, and a warning replaces the Submit line
    other = tmp_path / 'terra_without'
    (other / 'configs').mkdir(parents=True)
    code, out, err = generate_here('toy_old_checkout',
                                   *_sets('data.panel_subsample=true'),
                                   terra_dir=other)
    assert code == 0, out + err
    assert ('WARNING: not for the GPU job yet: the job would train with the '
            f'TERRA of --terra_dir {other}, which has no '
            f'{other / "src" / "terra" / "datasets" / "panel_subsampling.py"}'
            ) in out
    assert 'after the merge and a git pull of the checkout' in out
    assert 'Submit:' not in out
    assert len(list((other / 'configs').rglob('*.yaml'))) == 2
    # ... and the Submit line when off
    code, out, err = generate_here('toy_old_checkout_off',
                                   *_sets('data.panel_subsample=false'),
                                   terra_dir=other)
    assert code == 0, out + err
    assert 'Submit: cd' in out and 'WARNING: not for the GPU job' not in out


def _job_config_with_script(toy, tmp_path):
    """The toy job config with the committed configs' TRAINING_SCRIPT_PATH."""
    job = tmp_path / 'job_with_script.yaml'
    job.write_text(toy['job'].read_text().replace(
        'runner_script:\n', 'runner_script:\n  TRAINING_SCRIPT_PATH: '
        '"${TERRA_REPO_DIR}/src/terra/training/main.py"  # the script\n'))
    assert 'TRAINING_SCRIPT_PATH' in job.read_text()
    return job


def _terra_tree(root, module=True, cluster_env=None):
    """A TERRA tree stand-in: configs, the training script, the module."""
    (root / 'configs').mkdir(parents=True)
    training = root / 'src' / 'terra' / 'training'
    training.mkdir(parents=True)
    (training / 'main.py').write_text('# stand-in\n')
    if module:
        (root / 'src' / 'terra' / 'datasets').mkdir()
        (root / 'src' / 'terra' / 'datasets' / 'panel_subsampling.py'
         ).write_text('# stand-in\n')
    if cluster_env is not None:
        (root / 'scripts').mkdir()
        (root / 'scripts' / 'cluster_env.sh').write_text(cluster_env)
    return root


def test_set_checks_the_terra_the_job_trains_with(toy, generate_here,
                                                  monkeypatch, tmp_path):
    """
    The job runs ${TERRA_REPO_DIR}/src/terra/training/main.py (the job
    config's TRAINING_SCRIPT_PATH, expanded as the submit script expands it):
    configs written into a TERRA export with gene-panel subsampling are not
    for the GPU job while that TERRA has none.
    """
    job = _job_config_with_script(toy, tmp_path)
    export = _terra_tree(tmp_path / 'export')
    checkout = _terra_tree(tmp_path / 'checkout', module=False)
    pilot = _sets('data.panel_subsample=true')
    # TERRA_REPO_DIR (this shell's: the export has no cluster_env.sh) is a
    # checkout without the module
    monkeypatch.setenv('TERRA_REPO_DIR', str(checkout))
    code, out, err = generate_here('toy_job_old', *pilot, '--job_config',
                                   str(job), terra_dir=export)
    assert code == 0, out + err
    assert ("the TERRA of the job config's TRAINING_SCRIPT_PATH "
            f"{checkout}/src/terra/training/main.py, which has no "
            f"{checkout}/src/terra/datasets/panel_subsampling.py") in out
    assert 'Submit:' not in out
    # ... a checkout with it: the Submit line
    monkeypatch.setenv('TERRA_REPO_DIR', str(export))
    code, out, err = generate_here('toy_job_new', *pilot, '--job_config',
                                   str(job), terra_dir=export)
    assert code == 0, out + err
    assert f'Submit: cd {export} && bash scripts/bsub_submit_tiger.sh' in out
    assert 'WARNING: not for the GPU job' not in out
    # The submit script sources the tree's cluster_env.sh, which sets the
    # TERRA_REPO_DIR the job runs from
    sourcing = _terra_tree(tmp_path / 'sourcing', cluster_env=(
        f'export TERRA_REPO_DIR="{checkout}"\necho sourced\n'))
    code, out, err = generate_here('toy_job_env', *pilot, '--job_config',
                                   str(job), terra_dir=sourcing)
    assert code == 0, out + err
    assert f'{checkout}/src/terra/datasets/panel_subsampling.py' in out
    assert 'Submit:' not in out


def test_generator_prefix_is_terras():
    """The generator checks the keys TERRA's start-up check refuses."""
    generator = _load('make_test_run_configs_module', GENERATOR)
    assert generator.PANEL_SUBSAMPLE_PREFIX == ps._KEY_PREFIX
    config = {'data': {'panel_subsampling': True, 'batch_size': 4},
              'mask': {'panel_subsample': True}, 'seed': 0}
    assert generator.panel_subsample_paths(config) == [
        'data.panel_subsampling', 'mask.panel_subsample']
    assert generator.panel_subsample_keys(config['data']) == [
        'panel_subsampling']


@pytest.mark.parametrize('value, message', [
    ('data.panel_subsampling=true', 'Unknown data key panel_subsampling'),
    ('mask.panel_subsample=true', 'mask.panel_subsample: the gene-panel '
     'subsampling keys'),
    ('meta.panel_subsample_prob=0.5', 'meta.panel_subsample_prob: the '
     'gene-panel subsampling keys'),
])
def test_set_misspelt_or_misplaced_panel_keys(toy, generate_here, value,
                                              message):
    """Keys train() refuses at start-up are refused before anything is
    written (they were written, with a NOTE that TERRA ignores them)."""
    code, out, err = generate_here('toy_typo', '--set', value)
    assert code == 1 and message in err, out + err
    assert 'the check train() runs at start-up' in err
    assert not any(p.exists() for p in _outputs(toy, 'toy_typo'))


def test_set_quoted_numbers_stay_strings(toy, generate_here):
    code, out, err = generate_here('toy_quoted',
                                   *_sets('data.new_text="1.0e5"'))
    assert code == 0, out + err
    config = yaml.safe_load(_outputs(toy, 'toy_quoted')[0].read_text())
    assert config['data']['new_text'] == '1.0e5'


# ----------------------------------------------- panel_training.py configs

def _panel_training_config(recipe_data, reference_data):
    pt = _load('panel_training',
               REPO / 'analysis' / 'panel_robustness' / 'panel_training.py')
    recipe = {'data': dict(recipe_data), 'meta': {'special_tokens': []},
              'mask': {}, 'optimization': {'epochs': 5}, 'state': {}}
    reference = {'data': dict(reference_data)}
    # prepare_data records the reference folder's data section
    record = {'tokenizer_data_config': dict(reference_data)}
    tcfg = {'name': 'toy', 'data_root': '/data', 'training_folder_path':
            '/train', 'reference_model_folder_path': '/ref',
            'silver_folder_path': '/silver', 'dataset_name': 'toy'}
    model = {'panel': 'random_1000_r0', 'seed': 0,
             'model_id': 'random_1000_r0_s0'}
    args = type('Args', (), {'batch_size': None, 'epochs': None,
                             'checkpoint_freq': 1,
                             'checkpoint_freq_iter': None})()
    config, _ = pt.training_model_config(recipe, reference, tcfg, model,
                                         record, args)
    return pt, config, reference


def test_panel_training_takes_subsampling_from_the_recipe():
    """
    The models of the panel-training arm subsample their rows only if the
    recipe turns gene-panel subsampling on, never because the reference model
    (whose params.yaml records the keys) was trained with it.
    """
    tokenizer = {'tokenizer_type': 'cell_graph', 'seq_len_cell': 16,
                 'count_count_norm_method': 'shifted_log',
                 'pad_empty_neighbors': True}
    loader = {'batch_size': 8, 'use_sampler': True,
              'sampling_strategy': None}
    psub = ps.PanelSubsampler(seed=0).as_data_keys()
    # A reference trained with it, a recipe without: off
    pt, config, reference = _panel_training_config(
        {**tokenizer, **loader}, {**tokenizer, **psub})
    assert not any(k.startswith('panel_subsampl') for k in config['data'])
    assert ps.panel_subsampler_from_config(config['data'],
                                           seq_len_cell=16) is None
    assert 'which the model does not inherit' in pt.panel_subsampling_note(
        config, reference)
    # A recipe with it (e.g. a pilot run's params.yaml), a reference without:
    # on, with the recipe's values
    recipe_keys = {**psub, 'panel_subsample_prob': 1.0}
    pt, config, reference = _panel_training_config(
        {**tokenizer, **loader, **recipe_keys}, tokenizer)
    assert {k: v for k, v in config['data'].items()
            if k.startswith('panel_subsampl')} == recipe_keys
    assert ps.panel_subsampler_from_config(
        config['data'], seq_len_cell=16).prob == 1.0
    assert 'gene-panel subsampling ON' in pt.panel_subsampling_note(
        config, reference)
    # Neither: nothing to say
    pt, config, reference = _panel_training_config({**tokenizer, **loader},
                                                   tokenizer)
    assert pt.panel_subsampling_note(config, reference) == ''


# ------------------------------------------------- check_panel_subsampling

def _check(toy, config, *extra, workers=0):
    """The dry run in this process: (return code, report)."""
    out_json = toy['root'] / f'report_{Path(config).stem}_{len(extra)}.json'
    threads = torch.get_num_threads()
    old = os.environ.get('TOY_DATA_DIR')
    os.environ['TOY_DATA_DIR'] = str(toy['data_dir'])
    try:
        code = cps.main(['--config', str(config), '--max_rows', '400',
                         '--spot_check_rows', '200', '--timing_rows', '10',
                         '--world_size', '2', '--num_workers', str(workers),
                         '--output_json', str(out_json), *extra])
    finally:
        torch.set_num_threads(threads)
        if old is None:
            os.environ.pop('TOY_DATA_DIR', None)
        else:
            os.environ['TOY_DATA_DIR'] = old
    return code, json.loads(out_json.read_text())


def test_dry_run_end_to_end(toy, configs, tmp_path):
    """The dry run as a program, with worker processes, on the generated
    pilot config: every consistency check passes."""
    model = configs['toy_psub'][0]
    out_json = tmp_path / 'report.json'
    result = subprocess.run(
        [sys.executable, str(CHECK), '--config', str(model),
         '--max_rows', '400', '--epochs', '0', '1', '--num_workers', '2',
         '--spot_check_rows', '150', '--timing_rows', '20',
         '--world_size', '2', '--baseline_s_per_it', '1000',
         '--s_lengths_list', str(toy['s_lengths']),
         '--output_json', str(out_json)],
        capture_output=True, text=True, env=_env(toy))
    report = json.loads(out_json.read_text())
    gates = {g['name']: g['status'] for g in report['gates']}
    # The CPU gate depends on this machine's load: the other gates decide
    assert gates['floor and consistency'] == 'PASS', result.stdout
    assert gates['token use'] == 'PASS', result.stdout
    assert gates['batch time'] == 'PASS', result.stdout
    assert result.returncode == (1 if 'FAIL' in gates.values() else 0), (
        result.stdout + result.stderr)
    assert f"RESULT: {report['result']}" in result.stdout
    assert report['split_rows'] == report['sample_rows'] == toy['n_train']
    assert report['settings'] == {**{k: v for k, v in PANEL_VALUES.items()
                                     if k != 'derive_training_genes'},
                                  'panel_subsample_rng': 'splitmix64-v1'}
    c = report['consistency']
    assert c['floor_violations'] == 0
    assert c['min_index_genes_read_applied'] >= 10
    assert c['spot_check_items'] == 2 * 150
    assert c['spot_check_subsampled'] > 0 and c['spot_check_not_subsampled'] > 0
    for key in ('spot_check_subsampled_differences',
                'spot_check_not_subsampled_differences', 'stale_epoch_items',
                'draws_item_vs_vectorized_mismatches',
                'sampler_keys_vs_formula_mismatches',
                'lengths_list_vs_rows_mismatches',
                'lengths_list_vs_read_genes_before_mismatches',
                's_lengths_list_mismatches'):
        assert c[key] == 0, key
    stats = report['statistics']
    for epoch in ('0', '1'):
        assert 0.35 < stats['per_epoch'][epoch]['applied'] < 0.65
        assert 0.25 <= stats['per_epoch'][epoch]['keep_fraction'] <= 1.0
    everything = stats['per_epoch']['all']
    assert everything['rows'] == 2 * toy['n_train']
    assert everything['read_genes_kept'] < 1
    assert everything['floor_raised'] > 0      # targeted cells of 10-22 genes
    assert everything['short_segments'] > 0    # large cells of > 32 genes
    assert everything['mean_genes_read_on'] < everything['mean_genes_read_off']
    assert set(stats['by_panel_class']) == {'~5K', '300-599'}
    assert stats['by_panel_class']['~5K']['short_segments'] > 0
    assert stats['by_panel_class']['300-599']['short_segments'] == 0
    use = report['token_use']['mean']
    assert set(use['k_all']) == set(use['sample_segments']) == {
        'off', 'a', 'b', 'c', 'd'}
    for mode in ('k_all', 'sample_segments'):
        assert all(0 < v <= 1 for v in use[mode].values())
    # Sorting by the subsampled lengths helps trimmed masks
    assert use['k_all']['b'] > use['k_all']['a']
    # The whole split is read: the sampler as in training
    sim = report['token_use']['simulation']
    assert sim['production_like'] and sim['batches_per_epoch'] > 0
    assert (sim['world_size'], sim['megabatch_rows']) == (
        2, sim['training_megabatch_rows'])
    assert report['cpu']['us_per_item_on'] > 0
    for e in ('0', '1'):
        assert 0 < report['sampler_keys'][e]['split_keys_keep'] < 1
    assert 'Gene-panel subsampling dry run' in result.stdout
    assert 'By panel class' in result.stdout


def test_dry_run_detects_other_draws(toy, configs, monkeypatch):
    """A subsampler that drops another row's sub-panel (and so subsamples
    other rows) fails the consistency gate."""
    original = ps.PanelSubsampler.apply

    def other_row(self, item, row, epoch, **kwargs):
        return original(self, item, row + 1, epoch, **kwargs)
    monkeypatch.setattr(ps.PanelSubsampler, 'apply', other_row)
    code, report = _check(toy, configs['toy_psub'][0])
    c = report['consistency']
    assert code == 1 and report['result'] == 'FAIL'
    assert c['spot_check_subsampled_differences'] > 0
    assert c['draws_item_vs_vectorized_mismatches'] > 0
    assert report['gates'][0]['status'] == 'FAIL'


def test_dry_run_detects_a_missing_floor(toy, configs, monkeypatch):
    """A subsampler without the index-cell floor fails the floor check."""
    original = ps.PanelSubsampler.apply

    def no_floor(self, item, row, epoch, **kwargs):
        floor, self.min_index_genes = self.min_index_genes, 0
        try:
            return original(self, item, row, epoch, **kwargs)
        finally:
            self.min_index_genes = floor
    monkeypatch.setattr(ps.PanelSubsampler, 'apply', no_floor)
    code, report = _check(toy, configs['toy_psub'][0])
    c = report['consistency']
    assert code == 1 and c['floor_violations'] > 0
    assert c['min_index_genes_read_applied'] < 10
    assert c['spot_check_subsampled_differences'] > 0


def test_dry_run_quick_run_leaves_token_use_out(toy, configs):
    """Too few rows for batches like training's: the token-use gate is not
    evaluated (it says how many rows it needs); the other checks run."""
    code, report = _check(toy, configs['toy_psub'][0], '--max_rows', '20')
    gates = {g['name']: g for g in report['gates']}
    assert report['sample_rows'] == 20
    assert not report['token_use']['simulation']['production_like']
    assert gates['token use']['status'] == 'NOT EVALUATED'
    # training: 2 ranks x 8 rows of megabatches of 80 rows (a share of 0.2)
    assert 'read at least 40 rows' in gates['token use']['detail']
    assert gates['floor and consistency']['status'] == 'PASS'
    assert code == (1 if any(g['status'] == 'FAIL' for g in gates.values())
                    else 0)


def test_dry_run_refuses_a_config_without_the_option(toy, configs):
    with pytest.raises(SystemExit) as e:
        _check(toy, configs['toy_base'][0])
    assert e.value.code == 2


def test_dry_run_refuses_keys_outside_the_data_section(toy, configs,
                                                       tmp_path, caplog):
    """As train() at start-up: a key named like the option outside data."""
    config = yaml.safe_load(configs['toy_psub'][0].read_text())
    config['mask']['panel_subsample_prob'] = 1.0
    path = tmp_path / 'misplaced.yaml'
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    with pytest.raises(SystemExit) as e:
        _check(toy, path)
    assert e.value.code == 2
    assert 'mask.panel_subsample_prob: the gene-panel subsampling keys' in (
        caplog.text)


def test_token_use_matches_the_collator():
    """
    The token-use model gives the trimmed context and target lists of
    TERRA's BlockMaskCollator (ratios, several targets, a context floor).
    """
    from terra.masks.block_masking import BlockMaskCollator
    rng = np.random.default_rng(0)
    n_blocks, width = 3, 16
    for n_targets, ratio, min_context in ((1, 0.8, 0), (2, 0.6, 0),
                                          (1, 0.6, 3), (3, 0.7, 1)):
        collator = BlockMaskCollator(
            n_targets=n_targets, n_contexts=1, n_segments=n_blocks,
            seq_len_cell=width, seq_len_neighborhood=(n_blocks - 1) * width,
            n_special_tokens=0, per_block_mask_ratio=ratio,
            sample_segments=False, sample_gene_masks=True,
            min_context_genes=min_context)
        for _ in range(6):
            blocks = rng.integers(0, width + 1, size=(8, n_blocks))
            blocks[0] = rng.integers(0, 3, n_blocks)   # a short cell
            items = []
            for row in blocks:
                tokens = torch.zeros(n_blocks * width, dtype=torch.long)
                for s, k in enumerate(row):
                    tokens[s * width:s * width + k] = torch.arange(5, 5 + k)
                items.append({'tokens': tokens})
            out = collator(items)
            context, targets = out[1], out[2]
            expected = len(items) * (context.shape[-1] + n_targets
                                     * targets.shape[-1]) / blocks.sum()
            got = cps.token_use(blocks, np.arange(len(items))[None, :],
                                {n_blocks: 1.0}, {ratio: 1.0}, n_targets,
                                min_context)
            assert got == pytest.approx(expected, abs=1e-12)


def test_collator_draws():
    """The cells kept and the mask ratios, as BlockMaskCollator draws them."""
    from terra.masks.block_masking import BlockMaskCollator
    collator = BlockMaskCollator(
        n_targets=1, n_contexts=1, n_segments=11, seq_len_cell=4,
        seq_len_neighborhood=40, n_special_tokens=0,
        per_block_mask_ratio=[0.4, 0.8], sample_segments=True)
    k_probs, ratio_probs = cps.collator_draws(collator, True)
    assert sorted(k_probs) == list(range(1, 12))
    assert k_probs[1] == pytest.approx(1 / 11)
    assert k_probs[2] == pytest.approx((1 - 1 / 11) / 10)
    assert sum(k_probs.values()) == pytest.approx(1)
    assert sorted(ratio_probs) == pytest.approx([0.4, 0.5, 0.6, 0.7, 0.8])
    assert sum(ratio_probs.values()) == pytest.approx(1)
    collator.per_block_mask_ratio = 0.8
    assert cps.collator_draws(collator, False) == ({11: 1.0}, {0.8: 1.0})
    # The expectation over k: k = 1 batches read only the index cells
    blocks = np.array([[4, 6], [2, 8]])
    batches = np.array([[0, 1]])
    one = cps.token_use(blocks, batches, {1: 1.0}, {0.5: 1.0}, 1, 0)
    both = cps.token_use(blocks, batches, {2: 1.0}, {0.5: 1.0}, 1, 0)
    # K = 4, 2: targets 2, 1 -> 1; contexts 2, 1 -> 1: 2 x 2 of 6
    assert one == pytest.approx(4 / 6)
    # K = 10, 10: targets 5, contexts 5: all 20
    assert both == pytest.approx(1.0)
    mixed = cps.token_use(blocks, batches, {1: 0.25, 2: 0.75}, {0.5: 1.0},
                          1, 0)
    assert mixed == pytest.approx((0.25 * 4 + 0.75 * 20) / (0.25 * 6
                                                            + 0.75 * 20))


def test_sampler_simulation_scales_the_ranks():
    """
    A sample smaller than a training megabatch is sorted for fewer ranks, so
    that a step spans the share of a sorted megabatch it spans in training.
    """
    n_split = 96_031_937     # the TERRA-96M recipe: 8 x 256, 256,000 rows
    batch, world, mega, training, share, sim_share = (
        cps.sampler_simulation(300_000, n_split, 256, 8, 1000))
    assert (batch, world, mega, training) == (256, 8, 256_000, 256_000)
    assert share == sim_share == pytest.approx(0.008)
    batch, world, mega, training, share, sim_share = (
        cps.sampler_simulation(200_000, n_split, 256, 8, 1000))
    assert (batch, world, mega, training) == (256, 6, 200_000, 256_000)
    assert sim_share == pytest.approx(6 * 256 / 200_000)
    assert sim_share <= cps.SPAN_TOLERANCE * share
    # 32,000 rows: one rank; 5,000: too few rows for training's share
    assert cps.sampler_simulation(32_000, n_split, 256, 8, 1000)[1] == 1
    *_, share, sim_share = cps.sampler_simulation(5_000, n_split, 256, 8,
                                                  1000)
    assert sim_share > cps.SPAN_TOLERANCE * share


def test_sampler_model_matches_the_sampler():
    """The sampler model gives the batches of TERRA's length-grouped
    sampler (sorting by the epoch keys of the cell dataset)."""
    from terra.datasets.dataloaders import (
        CustomDistributedLengthGroupedSampler)

    class Lengths:
        def __init__(self, lengths, keys):
            self.n_nz_tokens, self.keys, self.epoch = lengths, keys, 0

        def __len__(self):
            return len(self.n_nz_tokens)

        def sampler_lengths(self, epoch):
            return self.keys

    rng = np.random.default_rng(1)
    n, batch, world, seed = 1003, 8, 3, 5
    lengths = rng.integers(1, 200, n).astype(np.int32)
    keys = (lengths * rng.uniform(0.2, 1.0, n)).astype(np.int32)
    dataset = Lengths(lengths, keys)
    megabatch = min(n // (batch * 4), 1000) * batch
    for epoch in (0, 2):
        dataset.epoch = epoch
        expected = []
        for rank in range(world):
            sampler = CustomDistributedLengthGroupedSampler(
                dataset, batch_size=batch, num_replicas=world, rank=rank,
                seed=seed)
            sampler.set_epoch(epoch)
            indices = list(iter(sampler))
            expected += [indices[i:i + batch]
                         for i in range(0, len(indices) - batch + 1, batch)]
        got = cps.sampler_batches(keys, seed, epoch, world, batch, megabatch)
        assert got.tolist() == expected


def test_dry_run_job_script():
    subprocess.run(['bash', '-n', str(CHECK_LSF)], check=True)
    text = CHECK_LSF.read_text()
    for line in ('#BSUB -G team361', '#BSUB -q normal',
                 '#BSUB -o ../../logs/model_training/check_panel_subsampling/'
                 'check_panel_subsampling_%J.out',
                 '#BSUB -e ../../logs/model_training/check_panel_subsampling/'
                 'check_panel_subsampling_%J.err'):
        assert line in text
    assert ('cd analysis/model_training && mkdir -p '
            '../../logs/model_training/check_panel_subsampling && ') in text
    assert 'bsub < check_panel_subsampling.lsf' in text
    assert 'python check_panel_subsampling.py' in text
    assert '--config "$CONFIG"' in text
