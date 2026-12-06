"""
Tests of analysis/inference/make_eval_folder.py (an evaluation folder for a
trained checkpoint on a corpus of another layout) and of the TERRA_SRC /
TERRA_REF block of analysis/inference/test_model_checkpoint_epochs.lsf.

Toy setup: the tiny TERRA-96M-like model of TERRA's tests (no metatoken, MLP
counts, coordinate positions; 3 neighbours x 16 genes), a source run folder
(its params.yaml names an older corpus; checkpoint terra-ep2.pth.tar), and a
compact corpus of 5 neighbours x 32 genes that TERRA tokenized with stable
rank ties (tie_break_mean), eliminate_stored_zeros and pad_empty_neighbors,
with its tokenizer record, read as 3 x 16 through a corpus config written
like TERRA's configs/model/hst_corpus_110m/hst_corpus_110m_knn10_seq256.yaml.

- make_test_run_configs.swap_layout_keys: the swap and refusals of
  make_test_run_configs.py (the same messages), now importable.
- The folder: params.yaml (the swapped keys, absolute paths, the state of an
  evaluation, the source's other sections), the links, eval_folder.json
  (sources, hashes, commits, changed keys, checks) and the printed submit
  commands; the CLI as the farm runs it.
- Refusals, with nothing written: a folder that is not new or empty (cached
  adata_* named), the source folder, checkpoints, the swap, ${VAR}s left,
  the corpus record (norm factors, the script's own layout check), the token
  dictionaries, the model and the checkpoint checks.
- The evaluation files: EVAL_FILES=require only when every dataset has them.
- End to end: the folder's params.yaml, read as test_model_checkpoint.py
  reads it, gives the embeddings of the source params.yaml with only the
  corpus and the two keys of the read layout changed, bit for bit.
- The .lsf: unset, the job runs as before; TERRA_SRC / TERRA_REF go first on
  PYTHONPATH with the 'import terra' check; mutations of the block (no
  PYTHONPATH line, no import check) are caught.

TERRA must be importable (the commit under test) with its tests folder next
to its src folder (the tiny model comes from tests/test_inference/conftest.py).

  local:   PYTHONPATH=<terra>/src python -m pytest analysis/checks/test_make_eval_folder.py -q
  farm22:  as the other tests of this folder, through run_terra_tests.lsf with
           PYTEST_ARGS="-q -p no:cacheprovider $R/analysis/checks/test_make_eval_folder.py"
"""

import ast
import copy
import importlib.util
import json
import logging
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import yaml  # noqa: E402

torch = pytest.importorskip('torch')
terra = pytest.importorskip('terra')

from terra import harmonize_adata, infer  # noqa: E402
from terra.datasets import prepare_dataset  # noqa: E402
from terra.tokenizers.cell_tokenizers import CellGraphTokenizer  # noqa: E402
from terra.tokenizers.params import (NORM_METHOD_KEYS,  # noqa: E402
                                     OPTIONAL_KEYS, TOKENIZER_PARAMS_FILE)
from terra.utils.config import create_params_from_YAML_wandb_config  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
INFERENCE = REPO / 'analysis' / 'inference'
SCRIPT = INFERENCE / 'make_eval_folder.py'
LSF = INFERENCE / 'test_model_checkpoint_epochs.lsf'
TINY_CONFTEST = (Path(terra.__file__).resolve().parents[2] / 'tests'
                 / 'test_inference' / 'conftest.py')
LOGGER = logging.getLogger('test_make_eval_folder')


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


mef = _load('make_eval_folder', SCRIPT)
mtc = _load('make_test_run_configs', REPO / 'analysis' / 'model_training'
            / 'make_test_run_configs.py')
eval_utils = sys.modules['eval_utils']
ses = _load('save_eval_splits', REPO / 'analysis' / 'data_preparation'
            / 'save_eval_splits.py')

if not TINY_CONFTEST.is_file():
    pytest.skip(f'no TERRA tests folder next to {terra.__file__} (the tiny '
                'model fixture)', allow_module_level=True)
_tiny_conftest = _load('terra_tiny_conftest_eval_folder', TINY_CONFTEST)
tiny = _tiny_conftest.tiny  # the fixture

# Sections of the toy corpus (batch id: cells): xhs49's batch, xhb1002's three
# and one other
SECTIONS = {'49_batch0': 24, '1002_batch3': 14, '1002_batch15': 12,
            '1002_batch27': 10, '8_batch0': 12}
NICHES = ['a', 'b', 'c', 'd']
CORPUS = 'toy_knn_5_192'
OLD_CORPUS = 'toy_knn_3_64'
CKPT = 'terra-ep2.pth.tar'
NAME = 'run_released_rescore_newtok'
# The tokenizer defaults that the corpus config states (as TERRA's)
TOKENIZER_DEFAULTS = {'zero_expr_from_raw_counts': False,
                      'gcrd_basis_target_read_depth': 153.4768,
                      'gcrd_target_read_depth_per_gene': 0.0487,
                      'seurat_loess_span': 0.75}


def _sha256(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope='module')
def toy(tiny, tmp_path_factory):
    """
    <root>/DATASETS (TERRA_DATA_DIR): tokenizer/token_dictionary.pkl, the
    silver sections, the compact corpus gold/cell-graph-tokenizer/toy/
    toy_knn_5_192.dataset; <root>/norm: the norm factors it was tokenized
    with; <root>/terra/configs/model/toy/toy_knn3_seq16.yaml: the corpus
    config (${TERRA_DATA_DIR} paths); <root>/artifacts/toy/run_released: the
    source run folder; <root>/model: a Hub-like model folder.
    """
    root = tmp_path_factory.mktemp('eval_folder')
    bundle = tiny.bundle('96M')
    D = root / 'DATASETS'
    (D / 'tokenizer').mkdir(parents=True)
    token_dict_path = D / 'tokenizer' / 'token_dictionary.pkl'
    shutil.copy(bundle / 'token_dictionary.pkl', token_dict_path)
    with open(token_dict_path, 'rb') as f:
        genes = [g for g in pickle.load(f) if g.startswith('ENSG')]
    norm = root / 'norm' / 'toy_train_norm_factors.csv'
    norm.parent.mkdir()
    rng = np.random.default_rng(7)
    pd.DataFrame({'gene_id': genes,
                  'mean': rng.uniform(0.1, 5, len(genes)),
                  'nonzero_mean': rng.uniform(1, 6, len(genes)),
                  'tie_break_mean': rng.uniform(0.1, 5, len(genes)),
                  'n_nonzero_cells': rng.integers(1, 1000, len(genes))}
                 ).to_csv(norm, index=False)
    silver = D / 'silver' / 'toy'
    for k, (batch, n_cells) in enumerate(SECTIONS.items()):
        dataset_id, batch_name = batch.split('_')
        adata = tiny.adata(n_cells=n_cells, seed=k,
                           uns=dict(tiny.uns, dataset_id=dataset_id,
                                    batch=batch_name))
        cell_ids = [f'{batch}_c{i}' for i in range(n_cells)]
        adata.obs_names = cell_ids
        adata.obs['cell_id'] = cell_ids
        adata.obs['niche_name'] = pd.Categorical(
            [NICHES[(i + k) % len(NICHES)] for i in range(n_cells)])
        harmonized = harmonize_adata(
            adata,
            gene_mapping_dict_file_path=str(bundle / 'ensembl_dictionary.pkl'),
            min_genes_per_cell=0, min_cells_per_gene=0)
        folder = silver / f'{dataset_id}-toy'
        folder.mkdir(parents=True, exist_ok=True)
        harmonized.write_h5ad(folder / f'{batch}.h5ad')
    gold = D / 'gold' / 'cell-graph-tokenizer' / 'toy'
    gold.mkdir(parents=True)
    CellGraphTokenizer(
        nproc=1, processing_mode='sequential', model_input_size=192,
        include_zero_expr_genes=False, n_neighs=5,
        rank_cell_norm_method=None, rank_gene_norm_method=None,
        rank_count_norm_method=None, count_cell_norm_method=None,
        count_gene_norm_method=None, count_count_norm_method='shifted_log',
        norm_factor_file_path=str(norm),
        token_dictionary_file_path=str(token_dict_path),
        include_special_tokens=False, stable_rank_ties=True,
        rank_tie_break_norm_factor='tie_break_mean',
        eliminate_stored_zeros=True, pad_empty_neighbors=True,
        storage_format='compact',
    ).tokenize_data(input_directory=silver, output_directory=gold,
                    output_file_prefix=CORPUS,
                    cache_directory_path=str(root / 'cache'), num_shards=2)
    corpus = gold / f'{CORPUS}.dataset'
    record = json.loads((corpus / TOKENIZER_PARAMS_FILE).read_text())
    assert (record['n_neighs'], record['model_input_size'],
            record['storage_format']) == (5, 192, 'compact')

    # The corpus config: the corpus read as 3 neighbours x 16 genes, with
    # other meta / mask / optimization values than the model's (not copied)
    config = {
        'seed': 0,
        'data': {
            'dataset_name': 'toy', 'tokenizer_type': 'cell_graph',
            'model_input_size': 192, 'n_neighs': 5, 'seq_len_cell': 16,
            'seq_len_neighborhood': 48, 'n_segments': 4,
            'tokenized_seq_len_cell': 32, 'truncate_neighbors': True,
            **{k: None for k in NORM_METHOD_KEYS},
            'count_count_norm_method': 'shifted_log',
            'stable_rank_ties': True,
            'rank_tie_break_norm_factor': 'tie_break_mean',
            'eliminate_stored_zeros': True, 'pad_empty_neighbors': True,
            **TOKENIZER_DEFAULTS,
            'raw_data_folder_path': '${TERRA_DATA_DIR}/silver/toy',
            'token_dict_folder_path':
                '${TERRA_DATA_DIR}/tokenizer/token_dictionary.pkl',
            'tokenized_data_folder_path':
                '${TERRA_DATA_DIR}/gold/cell-graph-tokenizer/toy/'
                f'{CORPUS}.dataset',
            'norm_factor_file_path': str(norm),
            'precomputed_split':
                f'${{TERRA_DATA_DIR}}/tokenizer/{CORPUS}_precomputed_split_'
                'train.pkl',
            'batch_size': 99, 'n_special_values': 1000, 'nz_spc': False,
            'val_batch_ids': ['8_batch0'],
            'test_batch_ids': ['49_batch0', '1002_batch3', '1002_batch15',
                               '1002_batch27', '8_batch0']},
        'meta': {'count_encoding': 'value_bins', 'attention_backend': 'flash',
                 'zero_fully_masked_attention_rows': True},
        'mask': {'per_block_mask_ratio': 0.6},
        'optimization': {'lr': 3.67e-05},
        'state': {'folder_path': None, 'load_checkpoint': False},
    }
    config_path = root / 'terra' / 'configs' / 'model' / 'toy' / \
        'toy_knn3_seq16.yaml'
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))

    # The source run folder: the model's config, its 3 x 16 corpus of 2025
    # and that corpus's split and lengths list
    run = root / 'artifacts' / 'toy' / 'run_released'
    run.mkdir(parents=True)
    source = copy.deepcopy(tiny.configs['96M'])
    source['data'].update({
        'tokenized_data_folder_path': str(gold / f'{OLD_CORPUS}.dataset'),
        'token_dict_folder_path': str(token_dict_path),
        'raw_data_folder_path': str(silver),
        'precomputed_split': str(D / 'tokenizer'
                                 / f'{OLD_CORPUS}_precomputed_split_train.pkl'),
        'precomputed_n_nonzero_tokens': str(
            D / 'tokenizer' / f'{OLD_CORPUS}_n_nonzero_tokens_train.pkl'),
        'precomputed_epoch_splits': str(D / 'tokenizer' / 'epochs.pkl'),
        'batch_size': 8, 'num_workers': 0, 'pin_memory': False,
        'use_sampler': True, 'val_batch_ids': ['49_batch0'],
        'test_batch_ids': ['49_batch0']})
    source['optimization'] = {'epochs': 5, 'lr': 2.0e-05, 'warmup': 0}
    source['state'] = {'folder_path': str(run), 'load_checkpoint': True,
                       'read_checkpoint': CKPT, 'read_timestamp': run.name,
                       'write_tag': 'terra', 'log_freq': 20}
    (run / 'params.yaml').write_text(yaml.safe_dump(source))
    checkpoint = torch.load(bundle / 'model_checkpoint.pt',
                            weights_only=False)
    checkpoint.update(epoch=2, zero_epoch_tracking=True, opt={}, loss=0.25)
    torch.save(checkpoint, run / CKPT)
    model = root / 'model'
    model.mkdir()
    shutil.copy(token_dict_path, model / 'token_dictionary.pkl')
    return {'root': root, 'D': D, 'bundle': bundle, 'corpus': corpus,
            'config': config_path, 'run': run, 'model': model,
            'norm': norm, 'silver': silver, 'source': source,
            'artifacts': root / 'artifacts'}


def _argv(toy, name=NAME, *extra):
    return ['--source', 'run_released', '--checkpoint', CKPT, '--name', name,
            '--artifacts_folder_path', str(toy['artifacts']),
            '--cohort_name', 'toy', '--terra_dir', str(toy['root'] / 'terra'),
            '--corpus_config', 'configs/model/toy/toy_knn3_seq16.yaml',
            '--terra_data_dir', str(toy['D']), *extra]


def _main(toy, *extra, name=NAME, capsys=None):
    code = mef.main(_argv(toy, name, *extra))
    out = capsys.readouterr() if capsys is not None else None
    return code, out


def _cleanup(toy, name=NAME):
    target = toy['artifacts'] / 'toy' / name
    if target.is_dir() and not target.is_symlink():
        shutil.rmtree(target)


@pytest.fixture
def made(toy, capsys):
    """A folder made by the script (removed afterwards)."""
    _cleanup(toy)
    code, out = _main(toy, '--check_checkpoint', '--model_token_dictionary',
                      str(toy['model'] / 'token_dictionary.pkl'),
                      capsys=capsys)
    assert code == 0, out.out[-3000:] + out.err[-3000:]
    yield toy['artifacts'] / 'toy' / NAME, out
    _cleanup(toy)


# ------------------------------------------ make_test_run_configs swap


def test_swap_layout_keys(toy):
    config = yaml.safe_load(toy['config'].read_text())
    swapped = mtc.swap_layout_keys(toy['source'], config, NORM_METHOD_KEYS,
                                   OPTIONAL_KEYS, 'toy.yaml')
    data, source = swapped['data'], toy['source']['data']
    for key in (mtc.LAYOUT_KEYS + tuple(NORM_METHOD_KEYS)
                + tuple(OPTIONAL_KEYS)):
        if key in config['data']:
            assert data[key] == config['data'][key], key
    # Dropped: the lengths list and the epoch files of the old corpus
    assert 'precomputed_n_nonzero_tokens' not in data
    assert 'precomputed_epoch_splits' not in data
    # Kept: the source's other data keys and sections (not the config's)
    assert data['batch_size'] == 8 and 'nz_spc' not in data
    for section in ('meta', 'mask', 'optimization', 'state'):
        assert swapped[section] == toy['source'][section]
    assert toy['source']['data'] == source  # not modified
    # The refusals of make_test_run_configs.py, with its messages
    missing = copy.deepcopy(config)
    del missing['data']['truncate_neighbors']
    with pytest.raises(ValueError, match=r"the layout config 'toy.yaml' "
                       r"lacks \['truncate_neighbors'\]\."):
        mtc.swap_layout_keys(toy['source'], missing, NORM_METHOD_KEYS,
                             OPTIONAL_KEYS, 'toy.yaml')
    other = copy.deepcopy(config)
    other['data']['seq_len_cell'] = 32
    with pytest.raises(ValueError, match='the recipe reads data.seq_len_cell '
                       '= 16, the layout config 32'):
        mtc.swap_layout_keys(toy['source'], other, NORM_METHOD_KEYS,
                             OPTIONAL_KEYS, 'toy.yaml')
    other = copy.deepcopy(config)
    other['data']['n_segments'] = 3
    with pytest.raises(ValueError, match="the recipe's data.n_segments is 4, "
                       "the layout config's 3."):
        mtc.swap_layout_keys(toy['source'], other, NORM_METHOD_KEYS,
                             OPTIONAL_KEYS, 'toy.yaml')


# ------------------------------------------------------------- the folder


def test_folder(made, toy):
    target, out = made
    assert sorted(p.name for p in target.iterdir()) == sorted(
        ['params.yaml', CKPT, mef.RECORD_FILE])
    # The checkpoint: a link to the source's file (its real path)
    link = target / CKPT
    assert link.is_symlink()
    assert os.readlink(link) == os.path.realpath(toy['run'] / CKPT)
    # params.yaml: the corpus keys of the config, ${TERRA_DATA_DIR} expanded
    text = (target / 'params.yaml').read_text()
    assert text.startswith('# Evaluation folder written by '
                           'terra-reproducibility '
                           'analysis/inference/make_eval_folder.py')
    assert f"trained on {toy['source']['data']['tokenized_data_folder_path']}" \
        in text
    params = yaml.safe_load(text)
    config = yaml.safe_load(toy['config'].read_text())
    D = str(toy['D'])
    for key in (mtc.LAYOUT_KEYS + tuple(NORM_METHOD_KEYS)
                + tuple(OPTIONAL_KEYS)):
        if key in config['data']:
            value = config['data'][key]
            if isinstance(value, str):
                value = value.replace('${TERRA_DATA_DIR}', D)
            assert params['data'][key] == value, key
    assert params['data']['tokenized_data_folder_path'] == str(toy['corpus'])
    assert '$' not in text
    for key in ('precomputed_n_nonzero_tokens', 'precomputed_epoch_splits'):
        assert key not in params['data']
    # Everything else is the source run's: data keys, meta, mask, ...
    source = toy['source']
    for key, value in source['data'].items():
        if key not in config['data'] and not key.startswith('precomputed_'):
            assert params['data'][key] == value, key
    assert params['data']['batch_size'] == 8
    assert 'n_special_values' not in params['data']
    for section in ('meta', 'mask', 'optimization'):
        assert params[section] == source[section], section
    # The state of an evaluation of this folder
    assert params['state'] == dict(source['state'], folder_path=str(target),
                                   load_checkpoint=True,
                                   read_checkpoint=CKPT)
    # The record
    record = json.loads((target / mef.RECORD_FILE).read_text())
    assert record['format'] == 'terra_eval_folder_v1'
    assert record['folder'] == str(target)
    assert record['source']['folder'] == str(toy['run'])
    assert record['source']['params_yaml_sha256'] == _sha256(
        toy['run'] / 'params.yaml')
    assert record['source']['trained_on'] == \
        source['data']['tokenized_data_folder_path']
    [entry] = record['source']['checkpoints']
    assert entry['name'] == CKPT and entry['sha256'] == _sha256(
        toy['run'] / CKPT)
    assert entry['size_bytes'] == (toy['run'] / CKPT).stat().st_size
    assert entry['check']['epoch_reported_by_terra'] == 3
    assert entry['check']['loaded_with']['mmap'] is True
    assert record['corpus_config']['path'] == str(toy['config'])
    assert record['corpus_config']['sha256'] == _sha256(toy['config'])
    assert record['terra_data_dir'] == D
    assert record['evaluated_corpus'] == str(toy['corpus'])
    assert record['params_yaml_sha256'] == _sha256(target / 'params.yaml')
    assert record['terra']['path'] == str(
        Path(terra.__file__).resolve().parent)
    assert record['script']['path'] == 'analysis/inference/make_eval_folder.py'
    changes = {c['key']: (c['old'], c['new']) for c in record['changed_keys']}
    assert changes['data.n_neighs'] == (3, 5)
    assert changes['data.model_input_size'] == (64, 192)
    assert changes['data.tokenized_seq_len_cell'] == ('<absent>', 32)
    assert changes['data.truncate_neighbors'] == ('<absent>', True)
    assert changes['data.stable_rank_ties'] == ('<absent>', True)
    assert changes['data.tokenized_data_folder_path'] == (
        source['data']['tokenized_data_folder_path'], str(toy['corpus']))
    assert changes['data.precomputed_n_nonzero_tokens'][1] == '<absent>'
    assert changes['state.folder_path'] == (str(toy['run']), str(target))
    assert not any(k.startswith(('meta.', 'mask.', 'optimization.'))
                   for k in changes)
    checks = record['checks']
    assert checks['corpus']['layout_read']['name'] == '3x16'
    assert checks['corpus']['layout_read']['tokenized_seq_len_cell'] == 32
    assert checks['corpus']['inference_layout_warning'] is None
    assert checks['token_dictionary']['n_entries'] == len(
        pickle.loads((toy['model'] / 'token_dictionary.pkl').read_bytes()))
    assert len(checks['token_dictionary']['files']) == 4
    assert checks['model']['encoder']['entries'] > 0
    assert record['eval_files']['mode'] == 'auto'
    # The printed commands: this tree, the TERRA of the checks, k-means and
    # the Leiden search as before its cap
    terra_src = str(Path(terra.__file__).resolve().parents[1])
    start = (f'cd {INFERENCE} && mkdir -p '
             '../../logs/inference/test_model_checkpoint && ')
    lines = [line.strip() for line in out.out.splitlines()]
    assert (start + f'COHORT_NAME=toy LOAD_TIMESTAMP={NAME} WRITE_TAG=terra '
            f'EPOCHS=2 EVAL_FILES=auto CLUSTERING=kmeans TOKENIZED_DATA= '
            f'TERRA_SRC={terra_src} bsub -J '
            '"test_model_checkpoint_epochs[1-6]" < '
            'test_model_checkpoint_epochs.lsf') in lines
    assert (start + f'COHORT_NAME=toy LOAD_TIMESTAMP={NAME} WRITE_TAG=terra '
            f'EPOCHS=2 CLUSTERING=leiden LEIDEN_MAX_ITERATIONS=100000 '
            f'TOKENIZED_DATA= TERRA_SRC={terra_src} bsub -J '
            '"test_model_checkpoint_epochs[1-6]" < '
            'test_model_checkpoint_epochs.lsf') in lines
    assert 'test_model_checkpoint_epochs.lsf reads run folders under' in out.out


def test_cli(toy, tmp_path):
    """The script as the farm runs it (its own process), and --dry_run."""
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(
        [str(Path(terra.__file__).resolve().parents[1])]
        + [p for p in [env.get('PYTHONPATH')] if p])
    env.pop('TERRA_DATA_DIR', None)
    name = 'run_released_cli'
    target = toy['artifacts'] / 'toy' / name
    try:
        result = subprocess.run(
            [sys.executable, str(SCRIPT), *_argv(toy, name, '--dry_run')],
            env=env, capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, result.stdout[-3000:] + result.stderr
        assert f'Dry run: nothing written to {target}.' in result.stdout
        assert not target.exists()
        result = subprocess.run(
            [sys.executable, str(SCRIPT), *_argv(toy, name)], env=env,
            capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, result.stdout[-3000:] + result.stderr
        assert (target / 'params.yaml').is_file()
        assert 'not loaded (--check_checkpoint)' in result.stdout
        record = json.loads((target / mef.RECORD_FILE).read_text())
        assert record['command'][1:] == [str(SCRIPT), *_argv(toy, name)]
        # A second run refuses the folder it made
        result = subprocess.run(
            [sys.executable, str(SCRIPT), *_argv(toy, name)], env=env,
            capture_output=True, text=True, timeout=600)
        assert result.returncode == 1
        assert 'exists and is not empty' in result.stderr
        assert 'Nothing written.' in result.stderr
    finally:
        _cleanup(toy, name)


# ------------------------------------------------------------- refusals


def _config_variant(toy, tmp_path, change):
    config = yaml.safe_load(toy['config'].read_text())
    change(config['data'])
    path = tmp_path / 'variant.yaml'
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return str(path)


def _other_norm_factors(toy, tmp_path):
    table = pd.read_csv(toy['norm'])
    table.loc[0, 'tie_break_mean'] += 1.0
    path = tmp_path / 'other_norm_factors.csv'
    table.to_csv(path, index=False)
    return str(path)


REFUSALS = {
    'not_empty': (lambda t, p: (t['artifacts'] / 'toy' / NAME / 'notes.txt')
                  .touch(), [], 'exists and is not empty (notes.txt)'),
    'cached_results': (
        lambda t, p: (t['artifacts'] / 'toy' / NAME
                      / 'adata_ep2_xhs49-1b_1p.h5ad').touch(), [],
        'holds cached inference results (adata_ep2_xhs49-1b_1p.h5ad)'),
    'bad_name': (None, ['--name', 'a/b'], 'use letters, digits'),
    'no_checkpoint': (None, ['--checkpoint', 'terra-ep9.pth.tar'],
                      'is not a checkpoint file of the source folder'),
    'twice': (None, ['--checkpoint', CKPT], 'a --checkpoint is given twice'),
    'no_source': (None, ['--source', 'run_missing'], 'has no params.yaml'),
    'no_config': (None, ['--corpus_config', 'configs/missing.yaml'],
                  'does not exist (--terra_dir, --corpus_config)'),
    'config_lacks_key': (
        lambda t, p: ['--corpus_config', _config_variant(
            t, p, lambda d: d.pop('tokenized_seq_len_cell'))], None,
        "lacks ['tokenized_seq_len_cell']"),
    'other_layout': (
        lambda t, p: ['--corpus_config', _config_variant(
            t, p, lambda d: d.update(seq_len_cell=32))], None,
        'the recipe reads data.seq_len_cell = 16, the layout config 32'),
    'relative_path': (
        lambda t, p: ['--corpus_config', _config_variant(
            t, p, lambda d: d.update(raw_data_folder_path='silver/toy'))],
        None, "data keys with relative paths: ['raw_data_folder_path']"),
    'missing_corpus': (lambda t, p: ['--terra_data_dir', str(p)], None,
                       'data.tokenized_data_folder_path'),
    # the labels and spatial data are read from the silver folder after
    # inference: a missing one is refused before anything is written
    'missing_silver': (
        lambda t, p: ['--corpus_config', _config_variant(
            t, p, lambda d: d.update(
                raw_data_folder_path='${TERRA_DATA_DIR}/silver/missing'))],
        None, "data.raw_data_folder_path '"),
    'other_norm_factors': (
        lambda t, p: ['--corpus_config', _config_variant(
            t, p, lambda d: d.update(
                norm_factor_file_path=_other_norm_factors(t, p)))], None,
        'norm_factor_file_path: config'),
    'other_tie_order': (
        lambda t, p: ['--corpus_config', _config_variant(
            t, p, lambda d: d.update(stable_rank_ties=False))], None,
        'stable_rank_ties: config False, dataset True'),
    # TERRA's check passes (stride from tokenized_seq_len_cell), the
    # script's does not (192 // (3 + 1) = 48 per segment)
    'half_swap': (
        lambda t, p: ['--corpus_config', _config_variant(
            t, p, lambda d: d.update(n_neighs=3))], None,
        'test_model_checkpoint.py would refuse the layout'),
    'other_dictionary': (
        lambda t, p: ['--model_token_dictionary', str(
            _write_dictionary(t, p))], None,
        'the token dictionaries differ'),
}


def _write_dictionary(toy, folder, extra=1):
    """The toy token dictionary with `extra` more entries, in `folder`."""
    token_dict = pickle.loads((toy['model'] / 'token_dictionary.pkl')
                              .read_bytes())
    for i in range(extra):
        token_dict[f'ENSGX{i:010d}'] = len(token_dict)
    path = folder / 'token_dictionary_other.pkl'
    path.write_bytes(pickle.dumps(token_dict))
    return path


@pytest.mark.parametrize('case', sorted(REFUSALS))
def test_refusals(toy, tmp_path, capsys, case):
    prepare, extra, message = REFUSALS[case]
    _cleanup(toy)
    target = toy['artifacts'] / 'toy' / NAME
    if case in ('not_empty', 'cached_results'):
        target.mkdir()
    if extra is None:
        extra = prepare(toy, tmp_path)
    elif prepare is not None:
        prepare(toy, tmp_path)
    before = sorted(p.name for p in target.iterdir()) if target.exists() \
        else None
    argv = _argv(toy)
    for option, value in zip(extra[::2], extra[1::2]):
        if option in argv and option not in ('--checkpoint',
                                              '--model_token_dictionary'):
            argv[argv.index(option) + 1] = value
        else:
            argv += [option, value]
    try:
        code = mef.main(argv)
        out = capsys.readouterr()
        assert code == 1, out.out[-2000:]
        assert message in out.err, out.err
        assert 'Nothing written.' in out.err
        after = sorted(p.name for p in target.iterdir()) if target.exists() \
            else None
        assert after == before
        assert not list(target.parent.glob(f'.{NAME}.tmp-*'))
    finally:
        _cleanup(toy)


def test_variables_left(toy, capsys, monkeypatch):
    monkeypatch.delenv('TERRA_DATA_DIR', raising=False)
    argv = _argv(toy)
    i = argv.index('--terra_data_dir')
    del argv[i:i + 2]
    assert mef.main(argv) == 1
    err = capsys.readouterr().err
    assert 'variables are left in' in err and 'data.raw_data_folder_path' in err
    assert not (toy['artifacts'] / 'toy' / NAME).exists()
    # The environment's value is used (as after sourcing cluster_env.sh)
    monkeypatch.setenv('TERRA_DATA_DIR', str(toy['D']))
    try:
        assert mef.main(argv + ['--dry_run']) == 0
    finally:
        _cleanup(toy)


# ------------------------------------------------- the token dictionary


def _source_variant(toy, tmp_path, change=None, checkpoint=None):
    """A copy of the source run folder in the cohort folder, with its
    params.yaml changed by `change` and another checkpoint file."""
    run = toy['artifacts'] / 'toy' / f'run_variant_{tmp_path.name}'
    run.mkdir()
    params = copy.deepcopy(toy['source'])
    if change is not None:
        change(params)
    (run / 'params.yaml').write_text(yaml.safe_dump(params))
    if checkpoint is None:
        shutil.copy(toy['run'] / CKPT, run / CKPT)
    else:
        torch.save(checkpoint, run / CKPT)
    return run


def test_token_dictionary_files(toy, tmp_path, capsys):
    """Every dictionary must be the corpus record's: the source run's, a
    model folder's, the record itself (the token ids of the rows)."""
    try:
        # The source params.yaml names another dictionary
        other = _write_dictionary(toy, tmp_path)
        run = _source_variant(toy, tmp_path, lambda p: p['data'].update(
            token_dict_folder_path=str(other)))
        argv = _argv(toy) + ['--dry_run']
        argv[argv.index('--source') + 1] = run.name
        assert mef.main(argv) == 1
        err = capsys.readouterr().err
        assert 'the token dictionaries differ' in err
        assert f'(source params.yaml): ' in err and str(other) in err
        # ... a dictionary that does not exist
        shutil.rmtree(run)
        run = _source_variant(toy, tmp_path, lambda p: p['data'].update(
            token_dict_folder_path=str(tmp_path / 'missing.pkl')))
        assert mef.main(argv) == 1
        assert 'missing.pkl' in capsys.readouterr().err
        # A copy of the dictionary is the same file
        copied = tmp_path / 'copy.pkl'
        shutil.copy(toy['model'] / 'token_dictionary.pkl', copied)
        assert mef.main(_argv(toy) + ['--dry_run', '--model_token_dictionary',
                                      str(copied)]) == 0
    finally:
        if run.exists():
            shutil.rmtree(run)
    # A corpus tokenized with another dictionary (its record's sha256)
    D = tmp_path / 'DATASETS'
    shutil.copytree(toy['D'], D)
    corpus = D / 'gold' / 'cell-graph-tokenizer' / 'toy' / f'{CORPUS}.dataset'
    record = json.loads((corpus / TOKENIZER_PARAMS_FILE).read_text())
    record['token_dictionary_sha256'] = '0' * 64
    (corpus / TOKENIZER_PARAMS_FILE).write_text(json.dumps(record))
    argv = _argv(toy) + ['--dry_run']
    argv[argv.index('--terra_data_dir') + 1] = str(D)
    capsys.readouterr()
    assert mef.main(argv) == 1
    err = capsys.readouterr().err
    assert 'the token dictionaries differ' in err
    assert 'corpus record (token_dictionary_sha256): 0000000000000000' in err


# --------------------------------------------- the model and checkpoints


def test_compare_models(toy, tmp_path):
    source = copy.deepcopy(toy['source'])
    config = yaml.safe_load(toy['config'].read_text())
    new = mtc.swap_layout_keys(source, config, NORM_METHOD_KEYS,
                               OPTIONAL_KEYS, 'toy.yaml')
    token_dict = pickle.loads((toy['model'] / 'token_dictionary.pkl')
                              .read_bytes())
    report, (encoder, predictor) = mef.compare_models(source, token_dict, new,
                                                      token_dict)
    assert report['encoder']['entries'] == len(mef.module_table(encoder))
    assert report['encoder_trainable_parameters'] == sum(
        p.numel() for p in encoder.parameters() if p.requires_grad)
    # Another vocabulary gives another token embedding
    other = pickle.loads(_write_dictionary(toy, tmp_path).read_bytes())
    with pytest.raises(mef.Refused, match='token_embed') as e:
        mef.compare_models(source, token_dict, new, other)
    assert 'the encoder of the new params.yaml differs' in str(e.value)
    # n_special_values is inert for this model (MLP counts, no nz_spc) ...
    new['data']['n_special_values'] = 99
    mef.compare_models(source, token_dict, new, token_dict)
    # ... the sequence length is not (the position table)
    new['data'].update(seq_len_neighborhood=32, n_segments=3)
    with pytest.raises(mef.Refused, match='pos_embed'):
        mef.compare_models(source, token_dict, new, token_dict)


def _checkpoint(toy, **change):
    checkpoint = torch.load(toy['run'] / CKPT, weights_only=False)
    checkpoint.update(change)
    return checkpoint


def test_checkpoint_check(toy, tmp_path, capsys):
    """--check_checkpoint: a checkpoint without a target encoder is refused;
    legacy files and pickled objects load."""
    checkpoint = {k: v for k, v in _checkpoint(toy).items()
                  if k != 'target_encoder'}
    run = _source_variant(toy, tmp_path, checkpoint=checkpoint)
    argv = _argv(toy) + ['--dry_run', '--check_checkpoint']
    argv[argv.index('--source') + 1] = run.name
    try:
        assert mef.main(argv) == 1
        assert 'holds no target_encoder' in capsys.readouterr().err
    finally:
        shutil.rmtree(run)
    # The legacy (not zip) format cannot be memory-mapped; a pickled object
    # needs weights_only=False
    legacy = tmp_path / 'legacy.pth.tar'
    torch.save(_checkpoint(toy), legacy, _use_new_zipfile_serialization=False)
    _, how = mef.load_checkpoint_cpu(legacy)
    assert how == {'mmap': False, 'weights_only': True}
    pickled = tmp_path / 'pickled.pth.tar'
    torch.save(_checkpoint(toy, args=argparse_namespace()), pickled)
    _, how = mef.load_checkpoint_cpu(pickled)
    assert how == {'mmap': True, 'weights_only': False}
    (tmp_path / 'broken.pth.tar').write_bytes(b'not a checkpoint')
    with pytest.raises(mef.Refused, match='cannot load'):
        mef.load_checkpoint_cpu(tmp_path / 'broken.pth.tar')


def argparse_namespace():
    import argparse
    return argparse.Namespace(lr=1e-4)


@pytest.mark.parametrize('part', ['encoder', 'predictor'])
def test_checkpoint_parts(toy, tmp_path, capsys, part):
    """--check_checkpoint compares the checkpoint's encoder and predictor
    with the model too, not only its target encoder."""
    checkpoint = _checkpoint(toy)
    state = dict(checkpoint[part])
    name = next(n for n in sorted(state) if state[n].ndim >= 1)
    shape = tuple(state[name].shape)
    state[name] = torch.zeros((shape[0] + 1,) + shape[1:])
    checkpoint[part] = state
    run = _source_variant(toy, tmp_path, checkpoint=checkpoint)
    argv = _argv(toy) + ['--dry_run', '--check_checkpoint']
    argv[argv.index('--source') + 1] = run.name
    try:
        assert mef.main(argv) == 1
        err = capsys.readouterr().err
        assert f'{part} does not fit the model of the new params.yaml' in err
        assert name.replace('module.', '') in err
    finally:
        shutil.rmtree(run)


def test_module_table_buffers():
    """The model comparison covers buffers too (TERRA-96M has none; models
    with ALiBi slopes or 2-D RoPE frequencies have them)."""
    table = mef.module_table(torch.nn.BatchNorm1d(3))
    assert table[('buffer', 'running_mean')] == ((3,), 'torch.float32')
    assert table[('parameter', 'weight')] == ((3,), 'torch.float32')


def test_other_model_checkpoint(toy, tiny, tmp_path, capsys):
    """The checkpoint of another architecture (the tiny TERRA-112M-like
    model) does not fit the model of the params.yaml."""
    other = torch.load(tiny.bundle('112M') / 'model_checkpoint.pt',
                       weights_only=False)
    run = _source_variant(toy, tmp_path, checkpoint=other)
    argv = _argv(toy) + ['--dry_run', '--check_checkpoint']
    argv[argv.index('--source') + 1] = run.name
    try:
        assert mef.main(argv) == 1
        assert 'target_encoder does not fit the model of the new params.yaml' \
            in capsys.readouterr().err
        # Without the option the checkpoint is linked, not loaded
        assert mef.main(argv[:-1]) == 0
    finally:
        shutil.rmtree(run)


def test_training_genes_linked(toy, tmp_path, capsys):
    """A source run's training-gene list is linked into the folder, with a
    warning (a folder made without it gives the model all genes)."""
    run = _source_variant(toy, tmp_path)
    (run / 'training_genes.json').write_text('{"genes": []}\n')
    argv = _argv(toy)
    argv[argv.index('--source') + 1] = run.name
    try:
        assert mef.main(argv) == 0
        out = capsys.readouterr().out
        target = toy['artifacts'] / 'toy' / NAME
        link = target / 'training_genes.json'
        assert os.readlink(link) == os.path.realpath(run / 'training_genes.json')
        record = json.loads((target / mef.RECORD_FILE).read_text())
        assert record['source']['training_genes'] == os.readlink(link)
        assert ('WARNING: the source run has a training-gene list, which the '
                'folder links (training_genes.json -> '
                f"{os.readlink(link)})") in out
        assert (f'Wrote {target}: params.yaml, eval_folder.json and links '
                f'{CKPT}, training_genes.json') in out
    finally:
        shutil.rmtree(run)
        _cleanup(toy)
    # Without a list: no warning, only the checkpoint is linked
    try:
        assert mef.main(_argv(toy)) == 0
        out = capsys.readouterr().out
        assert 'training-gene list' not in out
        assert [line for line in out.splitlines()
                if line.startswith('Wrote ')] == [
            f"Wrote {toy['artifacts'] / 'toy' / NAME}: params.yaml, "
            f'eval_folder.json and links {CKPT}']
    finally:
        _cleanup(toy)


def test_two_checkpoints(toy, tmp_path, capsys):
    """Two checkpoints: each is linked to its real file (a symbolic link in
    the source folder is followed), read_checkpoint is the first one given,
    and the submit lines evaluate both epochs (6 array jobs each)."""
    run = _source_variant(toy, tmp_path)
    (run / CKPT).unlink()
    (run / CKPT).symlink_to(toy['run'] / CKPT)
    shutil.copy(toy['run'] / CKPT, run / 'terra-ep0.pth.tar')
    argv = _argv(toy) + ['--checkpoint', CKPT]
    argv[argv.index('--source') + 1] = run.name
    argv[argv.index('--checkpoint') + 1] = 'terra-ep0.pth.tar'
    target = toy['artifacts'] / 'toy' / NAME
    try:
        assert mef.main(argv) == 0
        out = capsys.readouterr().out
        assert os.readlink(target / CKPT) == os.path.realpath(toy['run'] / CKPT)
        assert os.readlink(target / 'terra-ep0.pth.tar') == os.path.realpath(
            run / 'terra-ep0.pth.tar')
        params = yaml.safe_load((target / 'params.yaml').read_text())
        assert toy['source']['state']['read_checkpoint'] == CKPT
        assert params['state']['read_checkpoint'] == 'terra-ep0.pth.tar'
        record = json.loads((target / mef.RECORD_FILE).read_text())
        assert [(e['name'], e['source_path'], e['link_target'])
                for e in record['source']['checkpoints']] == [
            ('terra-ep0.pth.tar', str(run / 'terra-ep0.pth.tar'),
             os.path.realpath(run / 'terra-ep0.pth.tar')),
            (CKPT, str(run / CKPT), os.path.realpath(toy['run'] / CKPT))]
        submit = [line.strip() for line in out.splitlines()
                  if 'bsub -J' in line]
        assert len(submit) == 2
        for line in submit:
            assert "EPOCHS='0 2'" in line
            assert '"test_model_checkpoint_epochs[1-12]"' in line
    finally:
        shutil.rmtree(run)
        _cleanup(toy)


def test_source_with_variables(toy, tmp_path, capsys):
    """A source params.yaml with ${TERRA_DATA_DIR} paths: they are expanded
    before its token dictionary is compared."""
    run = _source_variant(toy, tmp_path, lambda p: p['data'].update(
        token_dict_folder_path='${TERRA_DATA_DIR}/tokenizer/'
                               'token_dictionary.pkl'))
    argv = _argv(toy) + ['--dry_run']
    argv[argv.index('--source') + 1] = run.name
    try:
        code = mef.main(argv)
        assert code == 0, capsys.readouterr().err
    finally:
        shutil.rmtree(run)


def test_target_refusals(toy, tmp_path, capsys):
    """The target: a symbolic link (dangling, or to an empty folder), a
    folder of a missing cohort and the source folder itself are refused,
    with nothing written."""
    target = toy['artifacts'] / 'toy' / NAME
    _cleanup(toy)
    empty = tmp_path / 'empty'
    empty.mkdir()
    for link_to in (tmp_path / 'nowhere', empty):
        target.symlink_to(link_to)
        try:
            assert mef.main(_argv(toy)) == 1
            err = capsys.readouterr().err
            assert f"'{target}' is a symbolic link: use a new --name." in err
            assert 'Nothing written.' in err
            assert not list(empty.iterdir())
            assert not list(target.parent.glob(f'.{NAME}.tmp-*'))
        finally:
            target.unlink()
    # A missing cohort folder (the source given as a path)
    argv = _argv(toy)
    argv[argv.index('--source') + 1] = str(toy['run'])
    argv[argv.index('--cohort_name') + 1] = 'missing_cohort'
    assert mef.main(argv) == 1
    err = capsys.readouterr().err
    assert (f"the cohort folder '{toy['artifacts'] / 'missing_cohort'}' does "
            'not exist') in err
    assert not (toy['artifacts'] / 'missing_cohort').exists()
    # The source folder itself (defensive: a source holds params.yaml, so
    # from the command line the 'not empty' refusal comes first)
    assert mef.check_target(empty, empty) == (
        f"'{empty}' is or holds the source folder '{empty}'.")
    argv = _argv(toy, 'run_released')
    assert mef.main(argv) == 1
    assert 'exists and is not empty (params.yaml' in capsys.readouterr().err


def test_write_folder_rechecks(toy):
    """The target is checked again right before the rename: a folder that
    was filled meanwhile is refused, and the temporary folder is removed."""
    target = toy['artifacts'] / 'toy' / 'run_recheck'
    target.mkdir()
    (target / 'notes.txt').write_text('meanwhile\n')
    try:
        with pytest.raises(mef.Refused, match='exists and is not empty'):
            mef.write_folder(target, toy['run'], {'data': {}}, '# header\n',
                             {}, {})
        assert sorted(p.name for p in target.iterdir()) == ['notes.txt']
        assert not list(target.parent.glob('.run_recheck.tmp-*'))
    finally:
        shutil.rmtree(target)


# ------------------------------------------------ the evaluation files


def test_eval_files(toy, tmp_path):
    """EVAL_FILES=require only when every dataset has its split and the
    lengths list of the model's layout (save_eval_splits.py)."""
    D = tmp_path / 'DATASETS'
    shutil.copytree(toy['D'], D)
    corpus = str(D / 'gold' / 'cell-graph-tokenizer' / 'toy'
                 / f'{CORPUS}.dataset')
    datasets = {k: ses.EVAL_DATASETS[k] for k in ('xhs49-1b_1p',
                                                  'xhb1002-75b_3p')}
    params = yaml.safe_load(toy['config'].read_text())
    data = mef.expand(params['data'], {'TERRA_DATA_DIR': str(D)})
    report, reads, mode = mef.eval_files_report(corpus, data, datasets)
    assert reads is True and mode == 'auto'
    assert all(v.startswith('no evaluation split') for v in report.values())
    # Splits and a lengths list of another layout: not enough
    argv = ['--tokenized_data_folder_path', corpus,
            '--output_folder_path', str(D / 'tokenizer'),
            '--datasets', *datasets, '--workers', '1']
    ses.run(ses.parse_args(argv + ['--layouts', '3x32']),
            ['save_eval_splits.py', *argv])
    report, reads, mode = mef.eval_files_report(corpus, data, datasets)
    assert mode == 'auto'
    assert all('no lengths list for layout 3x16' in v for v in report.values())
    # The model's layout too
    ses.run(ses.parse_args(argv + ['--layouts', '3x16', '--overwrite']),
            ['save_eval_splits.py', *argv])
    report, reads, mode = mef.eval_files_report(corpus, data, datasets)
    assert mode == 'require', report
    assert report['xhs49-1b_1p'] == (
        f'found: {CORPUS}_precomputed_split_eval_xhs49-1b_1p.pkl, '
        f'{CORPUS}_n_nonzero_tokens_eval_xhs49-1b_1p_3x16.pkl')
    # Not with a TERRA that does not read them
    with pytest.MonkeyPatch.context() as m:
        m.setattr(eval_utils, 'terra_reads_eval_inputs', lambda: False)
        assert mef.eval_files_report(corpus, data, datasets)[2] == 'auto'
    # By default the six datasets of test_model_checkpoint.py
    report, _, mode = mef.eval_files_report(corpus, data)
    assert list(report) == list(ses.EVAL_DATASETS) and mode == 'auto'


# ----------------------------------------------------------- end to end


def _tmc_function(name, **namespace):
    """A top-level function of test_model_checkpoint.py with `namespace` as
    its globals."""
    path = INFERENCE / 'test_model_checkpoint.py'
    node = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'),
         namespace)
    return namespace[name]


def _embed(folder, params, label='xhs49-1b_1p'):
    """test_model_checkpoint.py's steps up to infer() for xhs49: its edits
    of params.yaml (defaults: --aws_run, the empty
    --overwrite_tokenized_data_folder_path of the .lsf), its layout check,
    the block's test batch, the test set, infer()."""
    from terra.tokenizers.params import read_tokenizer_params
    layout_mismatches = _tmc_function('layout_mismatches')
    check_layout = _tmc_function('check_layout',
                                 read_tokenizer_params=read_tokenizer_params,
                                 layout_mismatches=layout_mismatches)
    params['data']['batch_size'] = 8
    params['state'].update(read_checkpoint=CKPT, load_checkpoint=True)
    for key in ('test_batch_ids', 'val_batch_ids'):
        params['data'].pop(key, None)
    check_layout(params['data'], LOGGER)
    params['data'].update(precomputed_split=False,
                          test_batch_ids=['49_batch0'], val_batch_ids=None)
    for key in ('precomputed_epoch_n_nonzero_tokens',
                'precomputed_epoch_splits'):
        params['data'].pop(key, None)
    record = {}
    test = eval_utils.prepare_eval_dataset(prepare_dataset, params, 'off',
                                           None, LOGGER, label, record=record)
    adata = infer(params, test, load_folder_path=str(folder),
                  dataset_ids=['49'], obs_cols=['niche_name'], agg_type='avg',
                  masked_tokens=None, agg_excluded_genes=None,
                  cell_gene_ids=[], neighborhood_gene_ids=[])
    return adata, record


def test_end_to_end(made, toy, tmp_path):
    """The folder's params.yaml, read as test_model_checkpoint.py reads it,
    evaluates the new corpus in the model's layout: the embeddings equal
    those of the source params.yaml with only the corpus and the two keys
    of the read layout changed, bit for bit. The source params.yaml alone
    on the new corpus is refused."""
    target, _ = made
    adata, record = _embed(target, create_params_from_YAML_wandb_config(
        str(target / 'params.yaml'), LOGGER))
    assert record['tokenized_data_folder_path'] == str(toy['corpus'])
    assert record['n_cells'] == SECTIONS['49_batch0']
    assert list(adata.obs_names) == [f'49_batch0_c{i}' for i in
                                     range(SECTIONS['49_batch0'])]
    keys = sorted(k for k in adata.obsm if '_emb_layer_' in k)
    assert keys and all(np.isfinite(adata.obsm[k]).all() for k in keys)
    # The source params.yaml with the corpus and the read layout only
    other = tmp_path / 'artifacts' / 'toy' / 'minimal'
    other.mkdir(parents=True)
    os.symlink(os.path.realpath(toy['run'] / CKPT), other / CKPT)
    minimal = copy.deepcopy(toy['source'])
    minimal['data'].update(tokenized_data_folder_path=str(toy['corpus']),
                           tokenized_seq_len_cell=32, truncate_neighbors=True)
    reference, _ = _embed(other, minimal)
    assert list(reference.obs_names) == list(adata.obs_names)
    pd.testing.assert_frame_equal(reference.obs, adata.obs)
    assert sorted(reference.obsm) == sorted(adata.obsm)
    for key in adata.obsm:
        a, b = np.asarray(adata.obsm[key]), np.asarray(reference.obsm[key])
        assert a.dtype == b.dtype and np.array_equal(a, b), key
    # Without the two keys, the source params.yaml misreads the new corpus:
    # refused before inference
    unchanged = copy.deepcopy(toy['source'])
    unchanged['data']['tokenized_data_folder_path'] = str(toy['corpus'])
    with pytest.raises(ValueError, match='inference would misread its rows'):
        _embed(other, unchanged)


# ------------------------------- test_model_checkpoint_epochs.lsf: TERRA

VENV_LINE = 'source /nfs/team361/sb75/.venvs/terra/bin/activate'
BLOCK_START = '# TERRA to evaluate with (see the header).'
BLOCK_END = '\n# Run your Python script'
EXPORT_LINE = '    export PYTHONPATH="$EXPECTED${PYTHONPATH:+:$PYTHONPATH}"\n'
CHECK = '''    case "$TERRA_FILE" in
        "$EXPECTED"/*) ;;
        *) echo "ERROR: 'import terra' resolves to $TERRA_FILE, not to the exported TERRA in $EXPECTED (the venv's install takes precedence over PYTHONPATH)." >&2
           exit 2 ;;
    esac
'''
STUB = '''import json, os, sys
try:
    import terra
    where = os.path.realpath(terra.__file__)
except ImportError:
    where = None
print('STUB ' + json.dumps({'argv': sys.argv[1:], 'terra': where,
                            'pythonpath': os.environ.get('PYTHONPATH')}))
'''
# The options the job passes (the .lsf's defaults) for EPOCHS=2, index 1
ARGV = ['--artifacts_folder_path', '/nfs/team361/sb75/terra-reproducibility/artifacts',
        '--cohort_name', 'hst_corpus_110m', '--load_timestamp', 'run1',
        '--read_checkpoint', 'terra-ep2.pth.tar', '--datasets_path',
        '/nfs/team361/sb75/DATASETS', '--overwrite_tokenized_data_folder_path',
        '', '--overwrite_raw_data_folder_path', '',
        '--eval_files', 'auto', '--eval_files_folder_path', '',
        '--clustering', 'kmeans', '--kmeans_threads', '2',
        '--leiden_max_iterations', '50', '--training_genes', 'auto',
        '--include_xhs49']


def _without_block(text):
    """The job script without the TERRA block (as before it was added)."""
    start = text.index(BLOCK_START)
    return text[:start] + text[text.index(BLOCK_END, start) + 1:]


@pytest.fixture
def job(tmp_path):
    """test_model_checkpoint_epochs.lsf as a job runs it: in a copy of
    analysis/inference with a stub test_model_checkpoint.py (it prints its
    options and where 'import terra' resolves), a venv whose activate puts
    this Python first, a TERRA package of the 'venv' on PYTHONPATH and a
    TERRA export (src, TERRA_COMMIT)."""
    folder = tmp_path / 'repro' / 'analysis' / 'inference'
    folder.mkdir(parents=True)
    (folder / 'test_model_checkpoint.py').write_text(STUB)
    venv = tmp_path / 'venv'
    (venv / 'bin').mkdir(parents=True)
    (venv / 'bin' / 'activate').write_text(
        f'export PATH="{Path(sys.executable).parent}:$PATH"\n')
    packages = {}
    for name, folder_name in (('venv', 'venv_site'), ('export', 'export/src')):
        package = tmp_path / folder_name / 'terra'
        package.mkdir(parents=True)
        (package / '__init__.py').write_text(f'MARK = {name!r}\n')
        packages[name] = package.resolve()
    (tmp_path / 'export' / 'TERRA_COMMIT').write_text('0123abcd\n')

    def run(text=None, **settings):
        text = LSF.read_text() if text is None else text
        assert text.count(VENV_LINE) == 1
        (folder / LSF.name).write_text(
            text.replace(VENV_LINE, f'source {venv}/bin/activate'))
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(('TERRA_', 'LSB_', 'PYTHON'))}
        env.update(LSB_JOBINDEX='1', LOAD_TIMESTAMP='run1', EPOCHS='2',
                   PYTHONPATH=str(packages['venv'].parent),
                   TMPDIR=str(tmp_path))
        env.update(settings)
        result = subprocess.run(['bash', LSF.name], cwd=folder, env=env,
                                capture_output=True, text=True, timeout=300)
        stub = [json.loads(line[5:]) for line in result.stdout.splitlines()
                if line.startswith('STUB ')]
        return result, (stub[0] if stub else None)

    run.packages = packages
    run.tmp = tmp_path
    return run


def test_lsf_unset_as_before(job):
    """Without TERRA_SRC and TERRA_REF the job runs exactly as the script
    without the block: same output, options and TERRA."""
    result, stub = job()
    before, stub_before = job(_without_block(LSF.read_text()))
    assert result.returncode == before.returncode == 0, result.stderr
    assert (result.stdout, result.stderr) == (before.stdout, before.stderr)
    assert stub == stub_before
    assert stub['argv'] == ARGV
    assert stub['terra'] == str(job.packages['venv'] / '__init__.py')
    assert stub['pythonpath'] == str(job.packages['venv'].parent)
    assert result.stdout.splitlines()[0] == (
        'Evaluating run1 terra-ep2.pth.tar on --include_xhs49')
    # An index out of range, as before
    result, _ = job(LSB_JOBINDEX='7')
    before, _ = job(_without_block(LSF.read_text()), LSB_JOBINDEX='7')
    assert result.returncode == before.returncode == 1
    assert 'LSB_JOBINDEX=7 out of range' in result.stderr
    subprocess.run(['bash', '-n', str(LSF)], check=True)


def test_lsf_terra_src(job):
    export = job.packages['export'].parent
    result, stub = job(TERRA_SRC=str(export))
    assert result.returncode == 0, result.stderr
    assert (f'TERRA commit: 0123abcd, exported to {export} (TERRA_SRC)'
            in result.stdout)
    assert f"TERRA imported from {export / 'terra' / '__init__.py'}" \
        in result.stdout
    assert stub['terra'] == str(export / 'terra' / '__init__.py')
    assert stub['pythonpath'] == (f'{export}{os.pathsep}'
                                  f"{job.packages['venv'].parent}")
    assert stub['argv'] == ARGV
    # Without TERRA_COMMIT; and a relative path (from analysis/inference)
    (export.parent / 'TERRA_COMMIT').unlink()
    relative = os.path.relpath(export, job.tmp / 'repro' / 'analysis'
                               / 'inference')
    result, stub = job(TERRA_SRC=relative)
    assert result.returncode == 0, result.stderr
    assert f'TERRA from {export} (TERRA_SRC)' in result.stdout
    assert stub['terra'] == str(export / 'terra' / '__init__.py')
    # A folder without a terra package: refused before anything runs
    result, stub = job(TERRA_SRC=str(job.tmp / 'venv'))
    assert result.returncode == 2 and stub is None
    assert 'holds no terra package' in result.stderr


def _precedence(job):
    """A sitecustomize on PYTHONPATH that puts the venv's TERRA before
    everything, as an editable install's import hook can."""
    site = job.tmp / 'hook'
    site.mkdir()
    (site / 'sitecustomize.py').write_text(
        'import sys\n'
        f"sys.path.insert(0, {str(job.packages['venv'].parent)!r})\n")
    return f"{site}{os.pathsep}{job.packages['venv'].parent}"


def test_lsf_import_check(job):
    """'import terra' must resolve to the export: a venv TERRA that takes
    precedence over PYTHONPATH stops the job before the script runs."""
    export = job.packages['export'].parent
    pythonpath = _precedence(job)
    result, stub = job(TERRA_SRC=str(export), PYTHONPATH=pythonpath)
    assert result.returncode == 2 and stub is None
    assert ("'import terra' resolves to "
            f"{job.packages['venv'] / '__init__.py'}, not to the exported "
            f'TERRA in {export}') in result.stderr


def test_lsf_mutations(job):
    """The tests above catch mutations of the block: without the PYTHONPATH
    line the job stops (the venv's TERRA is imported), and without the
    import check the precedence case runs with the wrong TERRA."""
    text = LSF.read_text()
    export = job.packages['export'].parent
    assert text.count(EXPORT_LINE) == 1 and text.count(CHECK) == 1
    result, stub = job(text.replace(EXPORT_LINE, ''), TERRA_SRC=str(export))
    assert result.returncode == 2 and stub is None
    assert "'import terra' resolves to" in result.stderr
    pythonpath = _precedence(job)
    result, stub = job(text.replace(CHECK, ''), TERRA_SRC=str(export),
                       PYTHONPATH=pythonpath)
    assert result.returncode == 0
    assert stub['terra'] == str(job.packages['venv'] / '__init__.py')


def _terra_repo(tmp):
    """A git checkout with a terra package under src; (repo, git command,
    commit sha)."""
    repo = tmp / 'terra_checkout'
    (repo / 'src' / 'terra').mkdir(parents=True)
    (repo / 'src' / 'terra' / '__init__.py').write_text("MARK = 'ref'\n")
    git = ['git', '-C', str(repo), '-c', 'user.name=t', '-c',
           'user.email=t@example.org']
    subprocess.run(git[:3] + ['init', '-q'], check=True)
    subprocess.run(git + ['add', '.'], check=True)
    subprocess.run(git + ['commit', '-q', '-m', 'terra'], check=True)
    commit = subprocess.run(git[:3] + ['rev-parse', 'HEAD'], check=True,
                            capture_output=True, text=True).stdout.strip()
    return repo, git, commit


def test_lsf_terra_ref(job):
    """TERRA_REF: the job exports the commit to node scratch (removed at
    exit) and imports TERRA from there. Only a full sha is taken (a branch
    name would be resolved by each task of the array when it starts); a sha
    that is not a commit of the checkout, or both settings, are refused."""
    repo, _, commit = _terra_repo(job.tmp)
    result, stub = job(TERRA_REF=commit, TERRA_CHECKOUT=str(repo))
    assert result.returncode == 0, result.stderr
    line = next(line for line in result.stdout.splitlines()
                if line.startswith('TERRA commit:'))
    assert line.startswith(f'TERRA commit: {commit} ({commit}), exported to ')
    work = Path(line.split('exported to ')[1].split(' (TERRA_REF)')[0])
    assert stub['terra'] == str(work / 'terra' / '__init__.py')
    assert stub['argv'] == ARGV
    assert not work.exists()   # removed at exit
    for ref in ('HEAD', commit[:8], 'no/such/ref', commit.upper()):
        result, stub = job(TERRA_REF=ref, TERRA_CHECKOUT=str(repo))
        assert result.returncode == 2 and stub is None, ref
        assert (f"TERRA_REF='{ref}' is not a full commit sha: resolve it at "
                'submission') in result.stderr
    result, stub = job(TERRA_REF='0' * 40, TERRA_CHECKOUT=str(repo))
    assert result.returncode == 2 and stub is None
    assert f"'{'0' * 40}' is not a commit of" in result.stderr
    result, stub = job(TERRA_REF=commit, TERRA_CHECKOUT=str(repo),
                       TERRA_SRC=str(job.packages['export'].parent))
    assert result.returncode == 2 and stub is None
    assert 'set TERRA_SRC or TERRA_REF, not both' in result.stderr


def test_lsf_terra_ref_work_folder(job):
    """TERRA_REF's work folder and export. The job has no 'set -e': a
    mktemp that fails must stop it (exit 2) and leave the job's own folder
    alone (an empty WORK is the job's folder, which the trap would remove);
    a TMPDIR reached through a symbolic link works (its canonical path is
    compared with Python's); an export that fails (a commit without src)
    stops the job."""
    repo, git, commit = _terra_repo(job.tmp)
    folder = job.tmp / 'repro' / 'analysis' / 'inference'
    result, stub = job(TERRA_REF=commit, TERRA_CHECKOUT=str(repo),
                       TMPDIR=str(job.tmp / 'missing'))
    assert result.returncode == 2 and stub is None
    assert (f"cannot make a work folder in {job.tmp / 'missing'}"
            in result.stderr)
    assert sorted(p.name for p in folder.iterdir()) == sorted(
        [LSF.name, 'test_model_checkpoint.py'])
    real = job.tmp / 'real_tmp'
    real.mkdir()
    (job.tmp / 'link_tmp').symlink_to(real)
    result, stub = job(TERRA_REF=commit, TERRA_CHECKOUT=str(repo),
                       TMPDIR=str(job.tmp / 'link_tmp'))
    assert result.returncode == 0, result.stderr
    assert stub['terra'].startswith(str(real.resolve()) + os.sep)
    assert not list(real.iterdir())   # removed at exit
    subprocess.run(git + ['rm', '-q', '-r', 'src'], check=True)
    (repo / 'README').write_text('no src\n')
    subprocess.run(git + ['add', 'README'], check=True)
    subprocess.run(git + ['commit', '-q', '-m', 'no src'], check=True)
    without_src = subprocess.run(git[:3] + ['rev-parse', 'HEAD'], check=True,
                                 capture_output=True,
                                 text=True).stdout.strip()
    result, stub = job(TERRA_REF=without_src, TERRA_CHECKOUT=str(repo))
    assert result.returncode == 2 and stub is None
    assert f'ERROR: exporting {without_src} of {repo}' in result.stderr
    assert 'failed (git archive ' in result.stderr
    # a src folder without the terra package
    (repo / 'src').mkdir()
    (repo / 'src' / 'README').write_text('no package\n')
    subprocess.run(git + ['add', 'src'], check=True)
    subprocess.run(git + ['commit', '-q', '-m', 'src, no terra'], check=True)
    no_package = subprocess.run(git[:3] + ['rev-parse', 'HEAD'], check=True,
                                capture_output=True,
                                text=True).stdout.strip()
    result, stub = job(TERRA_REF=no_package, TERRA_CHECKOUT=str(repo))
    assert result.returncode == 2 and stub is None
    assert 'ERROR: no exported TERRA package in ' in result.stderr


def test_python_310_grammar():
    """The new and changed scripts parse with Python 3.10's grammar (the farm
    venv)."""
    for path in (SCRIPT, REPO / 'analysis' / 'model_training'
                 / 'make_test_run_configs.py', Path(__file__)):
        ast.parse(path.read_text(), filename=str(path), feature_version=(3, 10))
