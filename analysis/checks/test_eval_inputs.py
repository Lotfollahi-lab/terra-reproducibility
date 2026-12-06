"""
Tests of the precomputed evaluation inputs of test_model_checkpoint.py
(analysis/data_preparation/save_eval_splits.py, analysis/inference/
eval_utils.py) and of the clustering its metrics are computed on (k-means by
default, or the capped Leiden resolution search), on synthetic corpora and a
tiny model.

- save_eval_splits: the rows of each dataset's batches are those of TERRA's
  prepare_dataset with data.test_batch_ids, the lengths those TERRA derives
  for the selection in each layout, for compact and padded corpora in 3
  files, with 1 and 3 worker processes; records, hashes, the overwrite
  guard, the dry run and the refusals.
- The evaluation inputs are found by content (corpus, batches, layout) and
  every reason not to use them falls back with a warning ('auto'), raises
  ('require') or is skipped ('off'); infer() gives the same AnnData, bit for
  bit, with and without them; a split of other cells is refused.
- k-means gives as many clusters as labels, on 2 threads by default, with
  which reruns give the same clusters on overlapping clusters too; the
  Leiden search equals the former loop within the cap and keeps the closest
  count at the cap; the script's compute_latent_clusters writes the metrics,
  records and figures under the expected names for both.
- validate_split.py accepts the evaluation files (and other per-layout
  lengths lists with their .json records) in the tokenizer folder and still
  fails on lists that do not fit their split.
- The real-data check eval_precomputed_check.py, on the script's own steps
  (run_inference, the similarity table, the k-means clusters) in its scratch
  run folders, with and without the evaluation files: PASS on both corpora;
  FAIL for other embeddings, lengths, cells, metrics or a run that took the
  other path; it runs the script per run and dataset with the expected
  options in folders that link to the run folder, and refuses to reuse an
  output folder; its job script runs it with a TERRA export (TERRA_SRC).

TERRA must be importable (the commit under test) with its tests folder next
to its src folder (a checkout, or the export that run_terra_tests.lsf makes):
the tiny model comes from tests/test_inference/conftest.py.

  local:   PYTHONPATH=<terra>/src python -m pytest analysis/checks/test_eval_inputs.py -q
  farm22:  analysis/checks/run_terra_tests.lsf runs pytest in an export of
           TERRA_REF, so give this file by its absolute path ($PWD below).
           From the checkout, once this file is on its branch:
    cd /nfs/team361/sb75/terra && git fetch origin && cd /nfs/team361/sb75/terra-reproducibility && git pull && cd analysis/checks && mkdir -p ../../logs/checks/run_terra_tests && PYTEST_ARGS="-q -p no:cacheprovider $PWD/test_eval_inputs.py" bsub < run_terra_tests.lsf
           Before that, from an export of the branch under review (here
           review/eval-precomputed of both repositories), so that the
           checkouts stay on their branch:
    cd /nfs/team361/sb75/terra && git fetch origin && cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && R=/nfs/team361/sb75/retok_checks/review_eval_precomputed/repro_$(git rev-parse --short=8 origin/review/eval-precomputed) && mkdir -p "$R" && git archive origin/review/eval-precomputed analysis/checks analysis/inference analysis/data_preparation utils | tar -x -C "$R" && cd "$R/analysis/checks" && mkdir -p ../../logs/checks/run_terra_tests && TERRA_REF=origin/review/eval-precomputed PYTEST_ARGS="-q -p no:cacheprovider $PWD/test_eval_inputs.py" bsub < run_terra_tests.lsf
"""

import array
import ast
import copy
import hashlib
import importlib.util
import json
import logging
import os
import pickle
import random
import shutil
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

datasets = pytest.importorskip('datasets')
terra = pytest.importorskip('terra')

from terra import harmonize_adata, infer, tokenize_adata  # noqa: E402
from terra.datasets import prepare_dataset  # noqa: E402
from terra.datasets.compact import is_compact, layout_n_nonzero_tokens  # noqa: E402
from terra.tokenizers import cell_tokenizers  # noqa: E402
from terra.tokenizers.params import TOKENIZER_PARAMS_FILE  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
INFERENCE = REPO / 'analysis' / 'inference'
DATA_PREPARATION = REPO / 'analysis' / 'data_preparation'
SCRIPT = INFERENCE / 'test_model_checkpoint.py'
TINY_CONFTEST = (Path(terra.__file__).resolve().parents[2] / 'tests'
                 / 'test_inference' / 'conftest.py')


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


eval_utils = _load('eval_utils', INFERENCE / 'eval_utils.py')
ses = _load('save_eval_splits', DATA_PREPARATION / 'save_eval_splits.py')
cell_datasets = importlib.import_module('terra.datasets.cell_datasets')

if not TINY_CONFTEST.is_file():
    pytest.skip(f'no TERRA tests folder next to {terra.__file__} (the tiny '
                'model fixture)', allow_module_level=True)
_tiny_conftest = _load('terra_tiny_conftest', TINY_CONFTEST)
tiny = _tiny_conftest.tiny  # the fixture

# The corpus's sections in its row order (batch id: cells). '1002_batch1' is
# a prefix of the evaluated '1002_batch15' and '78_batch3' is not evaluated.
SECTIONS = {'1002_batch15': 24, '78_batch3': 18, '1002_batch1': 30,
            '49_batch0': 20, '1002_batch3': 16, '1002_batch27': 12}
EVALUATED = ['xhs49-1b_1p', 'xhb1002-75b_3p']
# Toy equivalents of the five layouts of the 16 x 512 corpus on the 3 x 16
# rows of the tiny model: full rows, fewer genes, fewer neighbours, both
TOY_LAYOUTS = ['3x16', '3x8', '2x16', '2x8', '1x8']
NICHES = ['a', 'b', 'c', 'd']
# A model reading 2 neighbours x 8 genes of the 3 x 16 rows
SLICED = {'model_input_size': 24, 'n_neighs': 2, 'seq_len_cell': 8,
          'seq_len_neighborhood': 16, 'n_segments': 3,
          'truncate_neighbors': True, 'tokenized_seq_len_cell': 16}
LOGGER = logging.getLogger('test_eval_inputs')


class _CompactCellGraphTokenizer(cell_tokenizers.CellGraphTokenizer):
    def __init__(self, **kwargs):
        super().__init__(storage_format='compact', **kwargs)


def _batch_id(cell_id):
    return '_'.join(cell_id.split('_')[:2])


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope='module')
def corpora(tiny, tmp_path_factory):
    """
    The sections tokenized for the tiny 112M model, concatenated in the
    order of SECTIONS and saved in 3 files with a tokenizer record, padded
    and compact, at <D>/gold/cell-graph-tokenizer/toy/<name>.dataset; the
    harmonized sections (with a 'niche' label) in <root>/raw/<dataset id>-toy/
    for infer()'s metadata; an empty <D>/tokenizer.
    """
    root = tmp_path_factory.mktemp('eval_inputs')
    bundle = tiny.bundle('112M')
    raw = root / 'raw'
    harmonized = {}
    for k, (batch, n_cells) in enumerate(SECTIONS.items()):
        dataset_id, batch_name = batch.split('_')
        adata = tiny.adata(n_cells=n_cells, seed=k,
                           uns=dict(tiny.uns, dataset_id=dataset_id,
                                    batch=batch_name))
        cell_ids = [f'{batch}_c{i}' for i in range(n_cells)]
        adata.obs_names = cell_ids
        adata.obs['cell_id'] = cell_ids
        adata.obs['niche'] = pd.Categorical(
            [NICHES[(i + k) % len(NICHES)] for i in range(n_cells)])
        harmonized[batch] = harmonize_adata(
            adata,
            gene_mapping_dict_file_path=str(bundle / 'ensembl_dictionary.pkl'),
            min_genes_per_cell=0, min_cells_per_gene=0)
        folder = raw / f'{dataset_id}-toy'
        folder.mkdir(parents=True, exist_ok=True)
        harmonized[batch].write_h5ad(folder / f'{batch}.h5ad')
    gold = root / 'DATASETS' / 'gold' / 'cell-graph-tokenizer' / 'toy'
    gold.mkdir(parents=True)
    (root / 'DATASETS' / 'tokenizer').mkdir()
    config = tiny.configs['112M']['data']
    out = {'root': root, 'raw': raw, 'bundle': bundle}
    for fmt in ('padded', 'compact'):
        parts = []
        for batch, adata in harmonized.items():
            with pytest.MonkeyPatch.context() as m:
                if fmt == 'compact':
                    m.setattr(cell_tokenizers, 'CellGraphTokenizer',
                              _CompactCellGraphTokenizer)
                parts.append(tokenize_adata(
                    adata.copy(), model_folder_path=str(bundle),
                    cache_directory_path=str(root / f'cache_{fmt}_{batch}'),
                    nproc=1, processing_mode='sequential').with_format(None))
        path = gold / f'toy_{fmt}_knn_3.dataset'
        datasets.concatenate_datasets(parts).save_to_disk(str(path),
                                                          num_shards=3)
        record = {'tokenizer': 'CellGraphTokenizer',
                  'model_input_size': config['model_input_size'],
                  'n_neighs': config['n_neighs']}
        if fmt == 'compact':
            record['storage_format'] = 'compact'
        (path / TOKENIZER_PARAMS_FILE).write_text(json.dumps(record))
        corpus = datasets.load_from_disk(str(path))
        assert is_compact(corpus) == (fmt == 'compact')
        assert len(corpus.cache_files) == 3
        out[fmt] = path
    return out


def _run_job(corpus, out, *extra, workers=1, layouts=TOY_LAYOUTS,
             names=EVALUATED):
    argv = ['--tokenized_data_folder_path', str(corpus),
            '--output_folder_path', str(out), '--datasets', *names,
            '--layouts', *layouts, '--workers', str(workers), *extra]
    return ses.run(ses.parse_args(argv), ['save_eval_splits.py', *argv])


@pytest.fixture(scope='module')
def written(corpora):
    """The job's outputs for both corpora in <D>/tokenizer."""
    out = corpora['root'] / 'DATASETS' / 'tokenizer'
    for fmt in ('padded', 'compact'):
        _run_job(corpora[fmt], out)
    return out


def _name(corpus):
    return Path(corpus).name.removesuffix('.dataset')


def _expected_rows(corpus_path, batches):
    corpus = datasets.load_from_disk(str(corpus_path))
    return [i for i, c in enumerate(corpus['cell_id'])
            if _batch_id(c) in set(batches)]


def _plain(dataset):
    """Every column of every row, as Python objects."""
    return dataset.with_format(None)[:]


# ---------------------------------------------------------------- the job

@pytest.mark.parametrize('fmt', ['compact', 'padded'])
def test_job_rows_lengths_and_records(corpora, tmp_path, fmt):
    corpus_path = corpora[fmt]
    corpus = datasets.load_from_disk(str(corpus_path))
    outputs = {}
    for workers in (1, 3):
        out = tmp_path / f'w{workers}'
        out.mkdir()
        _run_job(corpus_path, out, workers=workers)
        outputs[workers] = out
    out = outputs[1]
    name = _name(corpus_path)
    tokenizer_record = corpus_path / TOKENIZER_PARAMS_FILE
    for d in EVALUATED:
        batches = ses.EVAL_DATASETS[d]
        split_path = out / f'{name}_precomputed_split_eval_{d}.pkl'
        record = json.loads(Path(f'{split_path}.json').read_text())
        rows = _expected_rows(corpus_path, batches)
        # The rows: those of the batches, ascending (not '1002_batch1')
        with open(split_path, 'rb') as f:
            split = pickle.load(f)
        assert split['format'] == 'terra_precomputed_split_v1'
        assert split['indices'] == rows and split['n_rows'] == len(corpus)
        # TERRA's test set of data.test_batch_ids, and that of the split
        args = {'data': {'tokenized_data_folder_path': str(corpus_path),
                         'test_batch_ids': list(batches)},
                'meta': {'cell_pos_enc': 'coord'}}
        _, _, expected = prepare_dataset(copy.deepcopy(args))
        args['data']['precomputed_test_split'] = str(split_path)
        train, _, test = prepare_dataset(args)
        assert train is None
        assert _plain(test) == _plain(expected)
        assert test['cell_id'] == [corpus['cell_id'][r] for r in rows]
        # The split's record
        counts = {b: sum(_batch_id(c) == b for c in test['cell_id'])
                  for b in batches}
        assert record['format'] == 'terra_eval_split_v1'
        assert record['dataset'] == d and record['batch_ids'] == batches
        assert record['batch_counts'] == counts
        assert all(counts.values())
        assert record['n_rows'] == len(rows)
        assert (record['first_row'], record['last_row']) == (rows[0],
                                                             rows[-1])
        assert record['n_row_ranges'] == 1 + int(np.sum(np.diff(rows) != 1))
        assert record['cell_ids_sha256'] == hashlib.sha256(
            '\n'.join(test['cell_id']).encode()).hexdigest()
        assert record['split_file'] == split_path.name
        assert record['split_sha256'] == _sha256(split_path)
        assert record['split_format'] == 'terra_precomputed_split_v1'
        c = record['corpus']
        assert (c['name'], c['n_rows'], c['n_files']) == (name, len(corpus),
                                                          3)
        assert c['storage_format'] == fmt and c['n_neighs'] == 3
        assert c['segment_length'] == 16
        assert c['record_sha256'] == _sha256(tokenizer_record)
        assert c['state_sha256'] == _sha256(corpus_path / 'state.json')
        for key in ('created', 'host', 'lsf_job_id', 'terra_commit',
                    'script_commit', 'command'):
            assert key in record
        # The lengths lists (compact corpora only)
        layouts = TOY_LAYOUTS if fmt == 'compact' else []
        assert sorted(record['lengths']) == sorted(layouts)
        for text in layouts:
            layout = ses.parse_layout(text, 3, 16)
            path = out / f'{name}_n_nonzero_tokens_eval_{d}_{text}.pkl'
            assert record['lengths'][text] == path.name
            with open(path, 'rb') as f:
                lengths = pickle.load(f)
            assert isinstance(lengths, array.array)
            assert lengths.typecode == 'i'
            derived = layout_n_nonzero_tokens(corpus.select(rows),
                                              **ses.layout_kwargs(layout))
            assert list(lengths) == derived.tolist()
            lrecord = json.loads(Path(f'{path}.json').read_text())
            assert lrecord['format'] == 'terra_layout_n_nonzero_tokens_v1'
            assert lrecord['split_sha256'] == record['split_sha256']
            assert lrecord['dataset'] == d
            assert lrecord['batch_ids'] == batches
            assert lrecord['split'] == f'eval_{d}'
            assert lrecord['n_cells'] == len(rows)
            assert lrecord['sum'] == int(derived.sum())
            assert lrecord['min'] == int(derived.min())
            assert lrecord['max'] == int(derived.max())
            assert lrecord['layout'] == dict(
                ses.layout_kwargs(layout), name=text,
                n_neighs=layout['n_segments'] - 1)
            assert lrecord['corpus_record_sha256'] == c['record_sha256']
        if fmt == 'padded':
            assert not list(out.glob('*_n_nonzero_tokens_*'))
    # 1 and 3 worker processes write the same files
    files = sorted(p.name for p in out.iterdir())
    assert files == sorted(p.name for p in outputs[3].iterdir())
    provenance = {'created', 'host', 'lsf_job_id', 'command',
                  'precomputed_split', 'terra_commit', 'script_commit'}
    for file in files:
        a, b = out / file, outputs[3] / file
        if file.endswith('.json'):
            ja, jb = (json.loads(p.read_text()) for p in (a, b))
            assert ({k: v for k, v in ja.items() if k not in provenance}
                    == {k: v for k, v in jb.items() if k not in provenance})
        else:
            assert a.read_bytes() == b.read_bytes(), file


def test_job_overwrite_guard_dry_run_and_refusals(corpora, tmp_path,
                                                  monkeypatch):
    corpus_path = corpora['compact']
    out = tmp_path / 'out'
    out.mkdir()
    # Dry run: every check, nothing written
    found = _run_job(corpus_path, out, '--dry_run')
    assert not list(out.iterdir())
    assert len(found['xhb1002-75b_3p']['rows']) == 52
    _run_job(corpus_path, out, layouts=['3x16'])
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert len(before) == 2 * 4
    # Existing outputs are kept without --overwrite
    with pytest.raises(ses.Failure, match='outputs exist'):
        _run_job(corpus_path, out, layouts=['3x16'])
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    # --overwrite replaces them (atomically, no temporary files left)
    _run_job(corpus_path, out, '--overwrite', layouts=['3x16'])
    after = {p.name: p.read_bytes() for p in out.iterdir()}
    assert sorted(after) == sorted(before)
    assert all(after[k] == before[k] for k in after if k.endswith('.pkl'))
    # A batch without cells stops the job before anything is written
    empty = tmp_path / 'empty'
    empty.mkdir()
    monkeypatch.setitem(ses.EVAL_DATASETS, 'toy-2b',
                        ['1002_batch3', '1002_batch99'])
    with pytest.raises(ses.Failure, match="no cells of batch '1002_batch99'"):
        _run_job(corpus_path, empty, names=['xhs49-1b_1p', 'toy-2b'])
    assert not list(empty.iterdir())
    # A batch listed under two datasets, unknown datasets and layouts that
    # do not fit the corpus are refused before reading it
    with pytest.raises(ses.Failure, match='listed under'):
        _run_job(corpus_path, empty, names=['xhb1002-75b_3p', 'toy-2b'])
    with pytest.raises(ses.Failure, match='unknown datasets'):
        _run_job(corpus_path, empty, names=['nope'])
    with pytest.raises(ses.Failure, match='neighbours per cell'):
        _run_job(corpus_path, empty, layouts=['4x16'])
    with pytest.raises(ses.Failure, match='genes per segment'):
        _run_job(corpus_path, empty, layouts=['3x32'])
    assert not list(empty.iterdir())


def _leading_literal(node):
    """The literal of `'<name>'`, or of its start in `'<name>' + suffix`."""
    while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        node = node.left
    return ast.literal_eval(node)


def test_eval_datasets_table_is_the_script_one():
    """EVAL_DATASETS: the (dataset_name, test_batch_ids) of the script's
    dataset blocks, in their order."""
    tree = ast.parse(SCRIPT.read_text())
    main = next(n for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == 'main')
    pairs = []
    for block in main.body:
        if not (isinstance(block, ast.If)
                and ast.unparse(block.test).startswith('args.include_')):
            continue
        # The ablation evaluation set (xhs1022) is no benchmark dataset of
        # save_eval_splits.py
        if ast.unparse(block.test) == 'args.include_xhs1022':
            continue
        name = batches = None
        for stmt in block.body:
            if not isinstance(stmt, ast.Assign):
                continue
            target = ast.unparse(stmt.targets[0])
            if target == 'dataset_name':
                name = _leading_literal(stmt.value)
            elif target == "params['data']['test_batch_ids']":
                batches = ast.literal_eval(stmt.value)
        pairs.append((name, batches))
    assert len(pairs) == 6
    assert pairs == list(ses.EVAL_DATASETS.items())


def test_lsf_files():
    checks = REPO / 'analysis' / 'checks' / 'eval_precomputed_check.lsf'
    for path in (DATA_PREPARATION / 'save_eval_splits.lsf',
                 INFERENCE / 'test_model_checkpoint_epochs.lsf', checks):
        subprocess.run(['bash', '-n', str(path)], check=True)
    text = checks.read_text()
    for line in ('#BSUB -G s10396', '#BSUB -q inference',
                 '#BSUB -gpu "num=1:mode=exclusive_process"',
                 'mkdir -p ../../logs/checks/eval_precomputed_check',
                 '../../logs/checks/eval_precomputed_check/'
                 'eval_precomputed_check_%J.out',
                 'python eval_precomputed_check.py'):
        assert line in text
    text = (DATA_PREPARATION / 'save_eval_splits.lsf').read_text()
    assert '#BSUB -G team361' in text and '#BSUB -q normal' in text
    assert 'mkdir -p ../../logs/data_preparation/save_eval_splits' in text
    # one worker process per job slot
    assert '--workers "${LSB_DJOB_NUMPROC:-32}"' in text
    epochs = (INFERENCE / 'test_model_checkpoint_epochs.lsf').read_text()
    for option in ('--eval_files "$EVAL_FILES"',
                   '--eval_files_folder_path "$EVAL_FILES_FOLDER"',
                   '--clustering "$CLUSTERING"',
                   '--kmeans_threads "$KMEANS_THREADS"',
                   'KMEANS_THREADS=${KMEANS_THREADS:-2}',
                   '--leiden_max_iterations "$LEIDEN_MAX_ITERATIONS"',
                   'export PYTHONUNBUFFERED=1'):
        assert option in epochs


# --------------------------------------------------- finding the inputs

def _params(corpus_path, batches, data=None, raw=None, bundle=None):
    config = copy.deepcopy(_tiny_conftest.CONFIG_112M)
    config['data'].update(data or {})
    config['data'].update({
        'tokenized_data_folder_path': str(corpus_path),
        'precomputed_split': False, 'test_batch_ids': list(batches),
        'val_batch_ids': None})
    if bundle is not None:
        config['data'].update({
            'token_dict_folder_path': str(bundle / 'token_dictionary.pkl'),
            'raw_data_folder_path': str(raw), 'batch_size': 8,
            'pin_memory': False, 'num_workers': 0})
        config['state'] = {'read_checkpoint': 'model_checkpoint.pt',
                           'write_tag': 'terra'}
    return config


def _copy_datasets(corpora, tmp_path):
    """A copy of <D> (corpora and evaluation files) to change files in."""
    target = tmp_path / 'DATASETS'
    shutil.copytree(corpora['root'] / 'DATASETS', target)
    gold = target / 'gold' / 'cell-graph-tokenizer' / 'toy'
    return target, {fmt: gold / corpora[fmt].name
                    for fmt in ('padded', 'compact')}


def test_default_eval_folder(tmp_path):
    D = tmp_path / 'DATASETS'
    corpus = D / 'gold' / 'cell-graph-tokenizer' / 'cohort' / 'x.dataset'
    assert eval_utils.default_eval_folder(corpus) == str(D / 'tokenizer')
    assert eval_utils.default_eval_folder(f'{corpus}/') == str(
        D / 'tokenizer')
    assert eval_utils.default_eval_folder(tmp_path / 'x.dataset') is None
    assert eval_utils.default_eval_folder(
        D / 'silver' / 'cell-graph-tokenizer' / 'c' / 'x.dataset') is None
    # A corpus reached through a link from another root: both folders
    corpus.parent.mkdir(parents=True)
    corpus.mkdir()
    other = tmp_path / 'NFS' / 'gold' / 'cell-graph-tokenizer' / 'cohort'
    other.mkdir(parents=True)
    (other / 'x.dataset').symlink_to(corpus)
    assert eval_utils.eval_folders(other / 'x.dataset') == [
        str(tmp_path / 'NFS' / 'tokenizer'), str(D / 'tokenizer')]
    assert eval_utils.eval_folders(other / 'x.dataset', '/f') == ['/f']


def test_model_layout():
    data = _tiny_conftest.CONFIG_112M['data']
    assert eval_utils.model_layout(data) == {
        'name': '3x16', 'seq_len_cell': 16, 'n_segments': 4,
        'tokenized_seq_len_cell': 16, 'truncate_neighbors': False}
    sliced = dict(data, **SLICED)
    assert eval_utils.model_layout(sliced, row_length=64) == {
        'name': '2x8', 'seq_len_cell': 8, 'n_segments': 3,
        'tokenized_seq_len_cell': 16, 'truncate_neighbors': True}
    # The released models' layout of the 16 x 512 corpus: the stride is the
    # corpus's when the config's model_input_size is the row length
    released = {'seq_len_cell': 256, 'seq_len_neighborhood': 2560,
                'tokenized_seq_len_cell': 256, 'truncate_neighbors': True,
                'model_input_size': 8704, 'n_neighs': 16,
                'tokenizer_type': 'cell_graph'}
    layout = eval_utils.model_layout(released, row_length=8704)
    assert layout['name'] == '10x256'
    assert layout['tokenized_seq_len_cell'] == 512
    assert eval_utils.model_layout(released, row_length=4352)[
        'tokenized_seq_len_cell'] == 256


def test_inputs_are_found_by_content(corpora, written, caplog):
    caplog.set_level(logging.INFO)
    batches = ses.EVAL_DATASETS['xhb1002-75b_3p']
    name = _name(corpora['compact'])
    # The model's layout: its lengths list
    params = _params(corpora['compact'], batches)
    inputs = eval_utils.apply_eval_inputs(params, 'auto', None, LOGGER,
                                          'xhb1002-75b_3p_traingenes0a1b')
    assert inputs.split_path == str(
        written / f'{name}_precomputed_split_eval_xhb1002-75b_3p.pkl')
    assert params['data']['precomputed_test_split'] == inputs.split_path
    assert params['data']['precomputed_test_n_nonzero_tokens'] == str(
        written / f'{name}_n_nonzero_tokens_eval_xhb1002-75b_3p_3x16.pkl')
    assert '[eval inputs] xhb1002-75b_3p_traingenes0a1b: precomputed ' \
           'evaluation split' in caplog.text
    # Another layout: its own list; the batch order does not matter
    params = _params(corpora['compact'], batches[::-1], data=SLICED)
    eval_utils.apply_eval_inputs(params, 'require', None, LOGGER, 'x')
    assert params['data']['precomputed_test_n_nonzero_tokens'].endswith(
        '_xhb1002-75b_3p_2x8.pkl')
    # Truncating to all 4 segments reads the full rows: the 3x16 list
    params = _params(corpora['compact'], batches,
                     data={'truncate_neighbors': True})
    eval_utils.apply_eval_inputs(params, 'require', None, LOGGER, 'x')
    assert params['data']['precomputed_test_n_nonzero_tokens'].endswith(
        '_xhb1002-75b_3p_3x16.pkl')
    # Padded corpus: the split, no list
    params = _params(corpora['padded'], ses.EVAL_DATASETS['xhs49-1b_1p'])
    inputs = eval_utils.apply_eval_inputs(params, 'require', None, LOGGER,
                                          'x')
    assert params['data']['precomputed_test_split'].endswith(
        '_precomputed_split_eval_xhs49-1b_1p.pkl')
    assert 'precomputed_test_n_nonzero_tokens' not in params['data']
    assert inputs.layout is None and not inputs.notes
    # off: neither key, whatever the params held before
    params['data']['precomputed_test_n_nonzero_tokens'] = 'stale.pkl'
    assert eval_utils.apply_eval_inputs(params, 'off', None, LOGGER,
                                        'x') is None
    assert 'precomputed_test_split' not in params['data']
    assert 'precomputed_test_n_nonzero_tokens' not in params['data']


def _assert_falls_back(params, match, caplog, folder=None):
    """'auto' warns and clears both keys; 'require' raises."""
    params['data']['precomputed_test_split'] = 'stale.pkl'
    params['data']['precomputed_test_n_nonzero_tokens'] = 'stale.pkl'
    caplog.clear()
    assert eval_utils.apply_eval_inputs(params, 'auto', folder, LOGGER,
                                        'x') is None
    assert 'precomputed_test_split' not in params['data']
    assert 'precomputed_test_n_nonzero_tokens' not in params['data']
    assert any(r.levelno == logging.WARNING and match in r.getMessage()
               for r in caplog.records), caplog.text
    with pytest.raises(RuntimeError, match='--eval_files require'):
        eval_utils.apply_eval_inputs(params, 'require', folder, LOGGER, 'x')


def test_inputs_fall_back(corpora, written, tmp_path, caplog, monkeypatch):
    batches = ses.EVAL_DATASETS['xhb1002-75b_3p']
    # No folder can be derived from the corpus path
    outside = tmp_path / 'elsewhere' / corpora['compact'].name
    shutil.copytree(corpora['compact'], outside)
    _assert_falls_back(_params(outside, batches), 'cannot be derived', caplog)
    # ... unless it is given
    params = _params(outside, batches)
    eval_utils.apply_eval_inputs(params, 'require', str(written), LOGGER, 'x')
    assert params['data']['precomputed_test_split']
    # No split of these batches (the next block: no keys leak into it)
    params = _params(corpora['compact'], batches)
    eval_utils.apply_eval_inputs(params, 'require', None, LOGGER, 'x')
    params['data']['test_batch_ids'] = ['78_batch3']
    _assert_falls_back(params, 'no evaluation split', caplog)
    params['data']['test_batch_ids'] = batches[:2]
    _assert_falls_back(params, 'no evaluation split', caplog)
    # The corpus or the split changed since the files were made
    D, copied = _copy_datasets(corpora, tmp_path / 'state')
    (copied['compact'] / 'state.json').write_text(
        (copied['compact'] / 'state.json').read_text() + ' ')
    _assert_falls_back(_params(copied['compact'], batches), 'state.json',
                       caplog)
    D, copied = _copy_datasets(corpora, tmp_path / 'record')
    (copied['compact'] / TOKENIZER_PARAMS_FILE).write_text(json.dumps(
        {'tokenizer': 'CellGraphTokenizer', 'model_input_size': 64,
         'n_neighs': 3, 'storage_format': 'compact', 'other': 1}))
    _assert_falls_back(_params(copied['compact'], batches),
                       'record_sha256', caplog)
    D, copied = _copy_datasets(corpora, tmp_path / 'pickle')
    split_path = (D / 'tokenizer' / f"{_name(copied['compact'])}_"
                  'precomputed_split_eval_xhb1002-75b_3p.pkl')
    split_path.write_bytes(split_path.read_bytes() + b'\0')
    _assert_falls_back(_params(copied['compact'], batches), 'split_sha256',
                       caplog)
    # A TERRA that does not read the keys: checked before the slow path
    monkeypatch.setattr(eval_utils, 'terra_reads_eval_inputs', lambda: False)
    _assert_falls_back(_params(corpora['compact'], batches),
                       'does not read data.precomputed_test_split', caplog)


def test_lengths_fall_back(corpora, written, tmp_path, caplog):
    """The split is used; the lengths are derived, with a warning."""
    batches = ses.EVAL_DATASETS['xhb1002-75b_3p']
    D, copied = _copy_datasets(corpora, tmp_path)
    tok = D / 'tokenizer'
    name = _name(copied['compact'])

    def check(data, match):
        params = _params(copied['compact'], batches, data=data)
        caplog.clear()
        inputs = eval_utils.apply_eval_inputs(params, 'auto', None, LOGGER,
                                              'x')
        assert params['data']['precomputed_test_split'] == inputs.split_path
        assert 'precomputed_test_n_nonzero_tokens' not in params['data']
        assert any(match in r.getMessage() for r in caplog.records
                   if r.levelno == logging.WARNING), caplog.text
        with pytest.raises(RuntimeError, match='--eval_files require'):
            eval_utils.apply_eval_inputs(params, 'require', None, LOGGER,
                                         'x')

    # No list of the model's layout
    (tok / f'{name}_n_nonzero_tokens_eval_xhb1002-75b_3p_2x8.pkl').unlink()
    check(SLICED, 'no lengths list for layout 2x8')
    # A list of another split
    path = tok / f'{name}_n_nonzero_tokens_eval_xhb1002-75b_3p_3x16.pkl.json'
    record = json.loads(path.read_text())
    path.write_text(json.dumps(dict(record, split_sha256='0' * 64)))
    check({}, 'made for another split')
    # A list of another layout under the model's layout name
    path.write_text(json.dumps(dict(record, layout=dict(
        record['layout'], seq_len_cell=8))))
    check({}, 'holds layout')
    path.write_text(json.dumps(dict(record, layout=dict(
        record['layout'], truncate_neighbors=True, n_segments=3))))
    check({}, 'holds layout')
    path.write_text(json.dumps(dict(record, n_cells=1)))
    check({}, 'has 1 cells')
    # A config whose layout cannot be derived: the split, no list
    params = _params(copied['compact'], batches)
    del params['data']['seq_len_neighborhood']
    caplog.clear()
    with caplog.at_level(logging.INFO):
        inputs = eval_utils.apply_eval_inputs(params, 'auto', None, LOGGER,
                                              'x')
    assert params['data']['precomputed_test_split'] == inputs.split_path
    assert 'precomputed_test_n_nonzero_tokens' not in params['data']
    assert inputs.layout is None
    assert 'cannot be derived from its config (KeyError' in caplog.text
    # (not 'padded corpus')
    assert '; lengths derived from the rows' in caplog.text


def test_newest_of_several_splits(corpora, written, tmp_path, caplog):
    batches = ses.EVAL_DATASETS['xhs49-1b_1p']
    D, copied = _copy_datasets(corpora, tmp_path)
    tok = D / 'tokenizer'
    name = _name(copied['padded'])
    original = tok / f'{name}_precomputed_split_eval_xhs49-1b_1p.pkl.json'
    record = json.loads(original.read_text())
    # The same split under another dataset name, older
    shutil.copy(tok / record['split_file'], tok / f'{name}_old.pkl')
    (tok / f'{name}_precomputed_split_eval_old.pkl.json').write_text(
        json.dumps(dict(record, split_file=f'{name}_old.pkl',
                        created='2000-01-01T00:00:00+00:00')))
    params = _params(copied['padded'], batches)
    inputs = eval_utils.apply_eval_inputs(params, 'require', None, LOGGER,
                                          'x')
    assert inputs.split_path == str(tok / record['split_file'])
    assert '2 evaluation splits match' in caplog.text


# ------------------------------------------------- end to end, infer()

def _infer(params, test, bundle):
    return infer(params, test, load_folder_path=str(bundle),
                 dataset_ids=sorted({b.split('_')[0] for b in
                                     params['data']['test_batch_ids']}),
                 obs_cols=['niche'], agg_type='avg', masked_tokens=None,
                 agg_excluded_genes=None, cell_gene_ids=[],
                 neighborhood_gene_ids=[])


def _assert_same_adata(a, b):
    assert list(a.obs_names) == list(b.obs_names)
    pd.testing.assert_frame_equal(a.obs, b.obs)
    assert list(a.obsm) == list(b.obsm)
    for key in a.obsm:
        x, y = np.asarray(a.obsm[key]), np.asarray(b.obsm[key])
        assert x.dtype == y.dtype and x.shape == y.shape, key
        assert np.array_equal(x, y), key


@pytest.mark.parametrize('fmt', ['compact', 'padded'])
def test_infer_equal_with_and_without_eval_files(corpora, written,
                                                 monkeypatch, fmt):
    bundle, raw = corpora['bundle'], corpora['raw']
    batches = ses.EVAL_DATASETS['xhb1002-75b_3p']

    def run(mode):
        params = _params(corpora[fmt], batches, raw=raw, bundle=bundle)
        test = eval_utils.prepare_eval_dataset(
            prepare_dataset, params, mode, None, LOGGER, 'xhb1002-75b_3p')
        return params, test, _infer(params, test, bundle)

    off_params, off_test, off = run('off')
    if fmt == 'compact':
        # With the list, the lengths of the selection are not derived
        def derived(*args, **kwargs):
            raise AssertionError('the lengths were derived from the rows')
        monkeypatch.setattr(cell_datasets, 'layout_n_nonzero_tokens',
                            derived)
    params, test, adata = run('require')
    assert 'precomputed_test_split' not in off_params['data']
    assert params['data']['precomputed_test_split']
    assert (('precomputed_test_n_nonzero_tokens' in params['data'])
            == (fmt == 'compact'))
    assert _plain(test) == _plain(off_test)
    rows = _expected_rows(corpora[fmt], batches)
    assert len(adata) == len(rows) == 52
    assert set(adata.obs['niche']) == set(NICHES)
    _assert_same_adata(adata, off)


def test_selection_check_refuses_other_cells(corpora, written, tmp_path):
    batches = ses.EVAL_DATASETS['xhb1002-75b_3p']
    D, copied = _copy_datasets(corpora, tmp_path)
    tok = D / 'tokenizer'
    name = _name(copied['compact'])
    split_path = tok / f'{name}_precomputed_split_eval_xhb1002-75b_3p.pkl'
    with open(split_path, 'rb') as f:
        split = pickle.load(f)
    # The last row replaced by a cell of '1002_batch1', the record updated
    # (as after an inconsistent write): TERRA's identity check passes (the
    # corpus is the same), the selection check does not
    corpus = datasets.load_from_disk(str(copied['compact']))
    other = _expected_rows(copied['compact'], ['1002_batch1'])[0]
    split['indices'] = sorted(split['indices'][:-1] + [other])
    with open(split_path, 'wb') as f:
        pickle.dump(split, f)
    record_path = Path(f'{split_path}.json')
    record = json.loads(record_path.read_text())
    record_path.write_text(json.dumps(dict(record,
                                           split_sha256=_sha256(split_path))))
    assert corpus['cell_id'][other].startswith('1002_batch1_')
    params = _params(copied['compact'], batches)
    with pytest.raises(RuntimeError, match='does not select the recorded'):
        eval_utils.prepare_eval_dataset(prepare_dataset, params, 'auto', None,
                                        LOGGER, 'x')


# ------------------------- the script's run_inference with training genes

def _cache_names():
    """main()'s names with which run_inference records and compares the
    inputs of a cached result (the checkpoint, the tokenized dataset)."""
    return dict(checkpoint_identity=eval_utils.checkpoint_identity,
                cache_inputs=eval_utils.cache_inputs,
                cached_inputs_problem=eval_utils.cached_inputs_problem)


def _run_inference_with(corpora, folder, mode, eval_genes, fmt='compact'):
    """
    test_model_checkpoint.py's run_inference for xhb1002 in the run folder
    `folder` (the tiny model's checkpoint and params) with --eval_files
    `mode` and main()'s training genes `eval_genes`.
    """
    import scanpy as sc
    bundle, raw = corpora['bundle'], corpora['raw']
    params = _params(corpora[fmt], ses.EVAL_DATASETS[CHECKED], raw=raw,
                     bundle=bundle)
    params['state']['read_checkpoint'] = CKPT
    if not (folder / CKPT).exists():
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy(bundle / 'model_checkpoint.pt', folder / CKPT)
    namespace = dict(
        sc=sc, os=os, time=__import__('time'), logger=LOGGER,
        args=Namespace(eval_files=mode, eval_files_folder_path=''),
        folder_path=str(folder), write_json=eval_utils.write_json,
        prepare_eval_dataset=eval_utils.prepare_eval_dataset,
        prepare_dataset=prepare_dataset, infer=infer, eval_genes=eval_genes,
        **_cache_names())
    return _script_function('run_inference', namespace)(
        CHECKED, params, CKPT, obs_cols=['niche'], write_to_disk=True)


def test_run_inference_with_training_genes(corpora, written, tmp_path):
    """
    The evaluation split selects the rows and the run's training-gene list
    drops genes within them: with and without the evaluation files, the
    script's run_inference gives the same AnnData and record of the left-out
    genes, writes them next to the h5ad and into the test-set record, and
    refuses a cached result computed with other genes.
    """
    from terra.tokenizers.training_genes import (UNS_KEY,
                                                 write_training_genes)
    genes = [f'ENSG{i + 1:011d}' for i in range(60) if i % 3 != 1]
    params = _params(corpora['compact'], ses.EVAL_DATASETS[CHECKED])
    runs = {}
    for mode in ('require', 'off'):
        folder = tmp_path / mode
        folder.mkdir()
        write_training_genes(folder / 'training_genes.json', genes,
                             source={'method': 'explicit'})
        eval_genes = eval_utils.resolve_eval_training_genes(
            'auto', str(folder), params, LOGGER)
        assert eval_genes.genes is not None and eval_genes.suffix == ''
        runs[mode] = (folder, eval_genes, _run_inference_with(
            corpora, folder, mode, eval_genes))
    (folder, eval_genes, adata), (_, _, off) = runs['require'], runs['off']
    _assert_same_adata(adata, off)
    record = adata.uns[UNS_KEY]
    assert record['applied'] and record['stage'] == 'dataset'
    assert record['list_sha256'] == eval_genes.genes.sha256
    n_excluded = int(record['n_excluded_genes'])
    assert n_excluded > 0
    # The same record but for the path of the run folder's list
    assert record['list_path'] == str(folder / 'training_genes.json')
    for key in set(record) - {'list_path'}:
        assert np.array_equal(np.asarray(record[key]),
                              np.asarray(off.uns[UNS_KEY][key])), key
    # The left-out genes next to the h5ad and in the test-set record
    tsv = pd.read_csv(folder / f'adata_ep3_{CHECKED}_excluded_genes.tsv',
                      sep='\t')
    assert tsv.columns.tolist() == ['ensembl_id', 'gene_name', 'n_cells']
    assert tsv['ensembl_id'].tolist() == list(record['excluded_genes'])
    assert not set(tsv['ensembl_id']) & set(genes)
    test_set = json.loads((folder / f'ep3_{CHECKED}_test_set.json')
                          .read_text())
    assert test_set['path'] == 'precomputed_split'
    assert test_set['lengths_path'].endswith(f'_eval_{CHECKED}_3x16.pkl')
    assert test_set['training_genes'] == dict(
        test_set['training_genes'], choice='auto', applied=True, suffix='',
        list_sha256=eval_genes.genes.sha256, n_training_genes=len(genes),
        n_excluded_genes=n_excluded, stage='dataset')
    # All genes ('none', against the run's list): other embeddings and
    # names; a cached result of the run's list is refused for them
    every = eval_utils.resolve_eval_training_genes('none', str(folder),
                                                   params, LOGGER)
    assert every.genes is None and every.suffix == '_allgenes'
    with pytest.raises(ValueError, match='was computed with the '
                       'training-gene list'):
        _run_inference_with(corpora, folder, 'require', every)
    all_genes = _run_inference_with(corpora, tmp_path / 'all', 'require',
                                    every)
    assert UNS_KEY not in all_genes.uns
    assert not np.array_equal(adata.obsm['cell_emb_layer_2'],
                              all_genes.obsm['cell_emb_layer_2'])
    assert not list((tmp_path / 'all').glob('*_excluded_genes.tsv'))
    # The cached result of the run's list is reused with it (the h5ad keeps
    # the obsm keys sorted)
    cached = _run_inference_with(corpora, folder, 'off', eval_genes)
    assert list(cached.obs_names) == list(adata.obs_names)
    assert sorted(cached.obsm) == sorted(adata.obsm)
    for key in adata.obsm:
        assert np.array_equal(np.asarray(cached.obsm[key]),
                              np.asarray(adata.obsm[key])), key
    assert cached.uns[UNS_KEY]['list_sha256'] == record['list_sha256']


# ------------------------------------------ validate_split.py's stale check

def _validate_split(corpus_path, folder):
    """analysis/data_preparation/checks/validate_split.py --splits full on
    the corpus and the tokenizer folder `folder`."""
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(
        [str(Path(terra.__file__).resolve().parents[1])]
        + [p for p in [env.get('PYTHONPATH')] if p])
    return subprocess.run(
        [sys.executable,
         str(DATA_PREPARATION / 'checks' / 'validate_split.py'),
         '--tokenized_data_folder_path', str(corpus_path),
         '--tokenizer_folder_path', str(folder), '--splits', 'full',
         '--no_n_nonzero_lists'],
        env=env, capture_output=True, text=True, timeout=600)


def _stale_lines(output):
    return [line for line in output.splitlines() if '] stale:' in line]


def test_validate_split_accepts_the_eval_files(corpora, written, tmp_path):
    """
    The evaluation files in the tokenizer folder are not stale files for
    validate_split.py: it reads their .json records as records, not as
    pickles, and accepts a per-layout lengths list (save_eval_splits.py, and
    save_layout_n_nonzero_tokens.py's training lists) whose record names a
    split that fits the dataset, the recorded split file, one entry per
    split row and, at the checked rows, the layout's lengths. A list that
    does not fit its split still fails.
    """
    from terra.datasets.utils import save_precomputed_split
    corpus_path = corpora['compact']
    name = _name(corpus_path)
    folder = tmp_path / 'tokenizer'
    folder.mkdir()
    for path in written.glob(f'{name}_*'):
        shutil.copy(path, folder / path.name)
    corpus = datasets.load_from_disk(str(corpus_path))
    full = folder / f'{name}_precomputed_split_full.pkl'
    save_precomputed_split(corpus, list(range(len(corpus))), str(full))
    # A training list as save_layout_n_nonzero_tokens.py writes it: its
    # record names the split's path where it was made and its size
    layout = ses.parse_layout('2x8', 3, 16)
    lengths = layout_n_nonzero_tokens(corpus, **ses.layout_kwargs(layout))
    train_list = folder / f'{name}_n_nonzero_tokens_full_2x8.pkl'
    with open(train_list, 'wb') as f:
        pickle.dump(array.array('i', lengths.tolist()), f)
    train_record = {
        'format': 'terra_layout_n_nonzero_tokens_v1',
        'tokenized_data_folder_path': str(corpus_path),
        'corpus_n_rows': len(corpus),
        'precomputed_split': f'/elsewhere/{full.name}',
        'split': 'full', 'split_size_bytes': full.stat().st_size,
        'layout': dict(ses.layout_kwargs(layout), name='2x8', n_neighs=2),
        'n_cells': len(lengths)}
    Path(f'{train_list}.json').write_text(json.dumps(train_record))
    lists = sorted(folder.glob(f'{name}_n_nonzero_tokens_*.pkl'))
    assert len(lists) == len(EVALUATED) * len(TOY_LAYOUTS) + 1
    result = _validate_split(corpus_path, folder)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-3000:]
    stale = _stale_lines(result.stdout)
    assert not [line for line in stale if line.startswith('[FAIL]')], stale
    fits = '[INFO] stale: extra per-layout n_nonzero list fits its split'
    assert sum(line.startswith(fits) for line in stale) == len(lists)
    assert sum(line.startswith('[INFO] stale: extra split file fits this '
                               'dataset') for line in stale) == len(EVALUATED)
    assert '[PASS] stale: no legacy or stale split / n_nonzero pickle' in \
        result.stdout

    # Lists that do not fit their split: other entries (the full rows'
    # lengths for the 2x8 layout); a record of another split; a split that
    # changed since (sha256); a record whose split does not exist
    xhs49 = f'{name}_n_nonzero_tokens_eval_xhs49-1b_1p'
    with open(train_list, 'wb') as f:
        pickle.dump(array.array('i', corpus['n_nonzero_tokens']), f)
    record = json.loads(Path(folder / f'{xhs49}_3x8.pkl.json').read_text())
    Path(folder / f'{xhs49}_3x8.pkl.json').write_text(json.dumps(dict(
        record, precomputed_split=str(full))))
    record = json.loads(Path(folder / f'{xhs49}_2x8.pkl.json').read_text())
    Path(folder / f'{xhs49}_2x8.pkl.json').write_text(json.dumps(dict(
        record, split_sha256='0' * 64)))
    record = json.loads(Path(folder / f'{xhs49}_1x8.pkl.json').read_text())
    Path(folder / f'{xhs49}_1x8.pkl.json').write_text(json.dumps(dict(
        record, precomputed_split='/elsewhere/missing.pkl')))
    result = _validate_split(corpus_path, folder)
    assert result.returncode == 1
    failed = sorted({line for line in _stale_lines(result.stdout)
                     if line.startswith('[FAIL] stale: per-layout')})
    assert len(failed) == 4, _stale_lines(result.stdout)
    for path, reason in ((train_list, 'lengths of layout 2x8'),
                         (f'{xhs49}_3x8.pkl', 'entries'),
                         (f'{xhs49}_2x8.pkl', 'split_sha256'),
                         (f'{xhs49}_1x8.pkl', 'does not exist')):
        assert any(Path(path).name in line and reason in line
                   for line in failed), (path, failed)


# -------------------------------------------------------- clustering

def _blobs(n_per=150, k=4, d=12, seed=0, spread=8.0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, spread, (k, d))
    truth = np.repeat(np.arange(k), n_per)
    X = centers[truth] + rng.normal(0, 1, (len(truth), d))
    return X, truth


def _adata(X, truth, emb='neighborhood'):
    import anndata as ad
    n = len(truth)
    adata = ad.AnnData(X=np.zeros((n, 1), dtype=np.float32))
    adata.obs_names = [f'4_batch{i % 2}_c{i}' for i in range(n)]
    adata.obs['niche'] = pd.Categorical(
        [NICHES[t] for t in truth], categories=NICHES + ['unused'])
    adata.obs['batch'] = [str(i % 2) for i in range(n)]
    adata.obsm[f'{emb}_emb_layer_2'] = X
    rng = np.random.default_rng(1)
    adata.obsm[f'{emb}_umap'] = rng.normal(size=(n, 2))   # no structure
    adata.obsm['spatial'] = rng.uniform(0, 100, (n, 2))
    return adata


def _neighbors(adata, emb, n_neighbors=15):
    """The neighbors graph `emb` of the embedding, as sc.pp.neighbors
    stores it (its connectivities from a symmetric kNN graph)."""
    from sklearn.neighbors import kneighbors_graph
    X = adata.obsm[f'{emb}_emb_layer_2']
    distances = kneighbors_graph(X, n_neighbors, mode='distance')
    connectivities = kneighbors_graph(X, n_neighbors, mode='connectivity')
    connectivities = ((connectivities + connectivities.T) > 0).astype(
        np.float32)
    adata.obsp[f'{emb}_distances'] = distances.tocsr()
    adata.obsp[f'{emb}_connectivities'] = connectivities.tocsr()
    adata.uns[emb] = {'connectivities_key': f'{emb}_connectivities',
                      'distances_key': f'{emb}_distances',
                      'params': {'n_neighbors': n_neighbors,
                                 'method': 'umap'}}


def test_kmeans_clusters():
    from sklearn.metrics import normalized_mutual_info_score
    X, truth = _blobs()
    adata = _adata(X, truth)
    # A missing label is not a label (the categories hold one without cells)
    adata.obs.loc[adata.obs_names[0], 'niche'] = np.nan
    assert len(adata.obs['niche'].value_counts() < 100) == 5
    key, record = eval_utils.kmeans_clusters(
        adata, 'neighborhood', 'neighborhood_emb_layer_2', 'niche',
        n_threads=1)
    assert key == 'neighborhood_emb_kmeans_k4' and 'leiden' not in key
    clusters = adata.obs[key]
    assert list(clusters.cat.categories) == ['0', '1', '2', '3']
    assert clusters.nunique() == 4
    # The embedding, not the UMAP
    assert normalized_mutual_info_score(truth, clusters) > 0.99
    assert record['k'] == record['n_labels'] == record['n_clusters'] == 4
    assert record['format'] == 'terra_kmeans_clustering_v1'
    assert record['method'] == 'kmeans'
    assert (record['n_init'], record['random_state']) == (10, 0)
    assert record['input_dtype'] == 'float32' and record['threads'] == 1
    assert record['use_rep'] == 'neighborhood_emb_layer_2'
    assert record['n_cells'] == len(truth) and record['n_features'] == 12
    assert record['inertia'] > 0 and record['n_iter'] >= 1
    assert adata.uns[key]['params']['inertia'] == record['inertia']
    # The same seed: the same clusters and inertia
    again = _adata(X, truth)
    again.obs.loc[again.obs_names[0], 'niche'] = np.nan
    _, record2 = eval_utils.kmeans_clusters(
        again, 'neighborhood', 'neighborhood_emb_layer_2', 'niche',
        n_threads=1)
    assert again.obs[key].tolist() == clusters.tolist()
    assert record2['inertia'] == record['inertia']
    # ... also with the default threads (several chunks of 256 cells)
    X, truth = _blobs(n_per=800, k=4, d=8, spread=3.0)
    labels = []
    for _ in range(2):
        adata = _adata(X, truth)
        key, record = eval_utils.kmeans_clusters(
            adata, 'cell', 'neighborhood_emb_layer_2', 'niche')
        labels.append(adata.obs[key].tolist())
    assert key == 'cell_emb_kmeans_k4'
    assert record['threads'] == 2 and record['deterministic'] is True
    assert labels[0] == labels[1]
    # float32 input: a float64 and a float32 embedding cluster alike
    adata32 = _adata(X.astype(np.float32), truth)
    eval_utils.kmeans_clusters(adata32, 'cell', 'neighborhood_emb_layer_2',
                               'niche')
    assert adata32.obs[key].tolist() == labels[0]
    # Labels of a categorical column without missing values or unused
    # categories: k is their number
    adata = _adata(X, truth)
    adata.obs['niche'] = adata.obs['niche'].cat.remove_unused_categories()
    assert eval_utils.n_labels_present(adata, 'niche') == 4
    with pytest.raises(ValueError, match='clustering'):
        eval_utils.cluster_embedding(adata, 'cell', 'x', 'niche',
                                     method='louvain')
    adata.obs['niche'] = pd.Categorical([np.nan] * adata.n_obs,
                                        categories=['a'])
    with pytest.raises(ValueError, match='no labels'):
        eval_utils.kmeans_clusters(adata, 'cell', 'neighborhood_emb_layer_2',
                                   'niche')


def _overlapping(n=20_000, k=12, d=16, spread=0.35, seed=1):
    """Overlapping clusters, as real niches: many cells near cluster
    boundaries and many Lloyd iterations."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, spread, (k, d))
    truth = rng.integers(0, k, n)
    X = (centers[truth] + rng.normal(0, 1, (n, d))).astype(np.float32)
    return X, truth


def test_kmeans_threads(monkeypatch, caplog):
    """k-means runs on 2 OpenMP threads unless told otherwise, whatever the
    job's slots: scikit-learn adds the threads' partial sums of the centres
    in the order the threads finish, which with 3 or more threads can change
    the clusters between reruns (on overlapping clusters under load: 2 of 6
    reruns on 8 threads)."""
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_info
    monkeypatch.setenv('LSB_DJOB_NUMPROC', '12')
    seen = []
    fit = KMeans.fit

    def spy(self, *args, **kwargs):
        # the OpenMP threads scikit-learn's Lloyd iterations get
        seen.append(sorted({info['num_threads'] for info in threadpool_info()
                            if info['user_api'] == 'openmp'}))
        return fit(self, *args, **kwargs)

    monkeypatch.setattr(KMeans, 'fit', spy)
    X, truth = _blobs(n_per=40)
    _, record = eval_utils.kmeans_clusters(
        _adata(X, truth), 'cell', 'neighborhood_emb_layer_2', 'niche')
    assert record['threads'] == 2 and record['deterministic'] is True
    assert seen == [[2]]
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _, record = eval_utils.kmeans_clusters(
            _adata(X, truth), 'cell', 'neighborhood_emb_layer_2', 'niche',
            n_threads=3)
    assert record['threads'] == 3 and record['deterministic'] is False
    assert seen[-1] == [3]
    assert any(r.levelno == logging.WARNING
               and 'reruns can give other clusters' in r.getMessage()
               for r in caplog.records)
    # The script's --kmeans_threads reaches k-means
    adata = _adata(X, truth)
    key, record = eval_utils.cluster_embedding(
        adata, 'cell', 'neighborhood_emb_layer_2', 'niche', kmeans_threads=1)
    assert record['threads'] == 1 and seen[-1] == [1]
    assert adata.uns[key]['params']['threads'] == 1
    with pytest.raises(ValueError, match='at least 1 thread'):
        eval_utils.kmeans_clusters(_adata(X, truth), 'cell',
                                   'neighborhood_emb_layer_2', 'niche',
                                   n_threads=0)


def test_kmeans_reruns_identical_on_overlapping_clusters(monkeypatch):
    """With the default threads, reruns on overlapping clusters give the
    same clusters, inertia and iterations."""
    import anndata as ad
    monkeypatch.setenv('LSB_DJOB_NUMPROC', '12')
    X, truth = _overlapping()
    runs = []
    for _ in range(3):
        adata = ad.AnnData(X=np.zeros((len(truth), 1), dtype=np.float32))
        adata.obs['niche'] = pd.Categorical([f'l{t}' for t in truth])
        adata.obsm['emb'] = X
        key, record = eval_utils.kmeans_clusters(adata, 'cell', 'emb',
                                                 'niche')
        runs.append((adata.obs[key].to_numpy(), record['inertia'],
                     record['n_iter']))
    assert record['k'] == 12 and record['threads'] == 2
    assert record['n_iter'] > 10  # many Lloyd iterations
    for labels, inertia, n_iter in runs[1:]:
        assert np.array_equal(labels, runs[0][0])
        assert (inertia, n_iter) == runs[0][1:]


def _former_loop(adata, emb_key, obs_col, latent_leiden_resolution):
    """test_model_checkpoint.py's Leiden loop before the cap, verbatim."""
    import scanpy as sc
    latent_leiden_resolutions = []
    # Perform clustering until number of ground truth niches is matched
    i = 0
    n_unique_vals = len(adata.obs[obs_col].value_counts() < 100)
    print(f'Target number of unique values: {n_unique_vals}.')
    n_latent_clusters = 0
    while (n_latent_clusters != n_unique_vals):
        if latent_leiden_resolution in latent_leiden_resolutions:
            latent_leiden_resolution += random.uniform(0.0001, 0.001)
        latent_leiden_resolutions.append(latent_leiden_resolution)
        print(f'Leiden resolution: {latent_leiden_resolution}.')
        latent_cluster_key = f'{emb_key}_emb_leiden_res{str(latent_leiden_resolution).replace(".", "_")}'
        i += 1
        sc.tl.leiden(adata,
                     neighbors_key=emb_key,
                     key_added=latent_cluster_key,
                     resolution=latent_leiden_resolution)

        n_latent_clusters = len(adata.obs[latent_cluster_key].value_counts() < 100)
        print(f"Number of latent clusters {n_latent_clusters}.")
        if n_latent_clusters == n_unique_vals:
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
    return latent_cluster_key


class _ScriptedLeiden:
    """sc.tl.leiden giving the scripted numbers of clusters, call by call."""

    def __init__(self, counts):
        self.counts, self.calls = list(counts), []

    def __call__(self, adata, neighbors_key, key_added, resolution):
        n = self.counts[min(len(self.calls), len(self.counts) - 1)]
        self.calls.append((neighbors_key, key_added, resolution))
        adata.obs[key_added] = pd.Categorical(
            [str(i % n) for i in range(adata.n_obs)])


def _labelled(n_labels, n_cells=60):
    import anndata as ad
    adata = ad.AnnData(X=np.zeros((n_cells, 1), dtype=np.float32))
    adata.obs['niche'] = pd.Categorical(
        [f'l{i % n_labels}' for i in range(n_cells)])
    return adata


@pytest.mark.parametrize('target,counts', [
    (8, [3, 5, 6, 7, 9, 9, 8]),          # matches after 7 calls
    (12, [12]),                          # at once
    (20, [5, 35, 19, 20]),               # back to a tried resolution: jitter
    (14, [30, 25, 20, 18, 17, 16, 15, 15, 16, 14]),
])
def test_leiden_search_equals_the_former_loop(monkeypatch, capsys, target,
                                              counts):
    import scanpy as sc
    outputs = []
    for search in ('former', 'capped'):
        scripted = _ScriptedLeiden(counts)
        monkeypatch.setattr(sc.tl, 'leiden', scripted)
        adata = _labelled(target)
        random.seed(7)
        if search == 'former':
            key = _former_loop(adata, 'neighborhood', 'niche', 1.0)
            record = None
        else:
            key, record = eval_utils.leiden_search(adata, 'neighborhood',
                                                   'niche', 1.0, 50)
        printed = capsys.readouterr().out
        outputs.append((key, scripted.calls, list(adata.obs.columns),
                        printed, random.random(), record))
    (key, calls, columns, printed, after, _), (key2, calls2, columns2,
                                               printed2, after2,
                                               record) = outputs
    assert (key2, calls2, columns2, after2) == (key, calls, columns, after)
    # The former prints, then one line on the search
    assert printed2.startswith(printed)
    assert printed2[len(printed):].startswith('Leiden search: matched at')
    assert record['matched'] and record['n_iterations'] == len(calls)
    assert record['cluster_key'] == key and record['n_clusters'] == target
    assert [t['resolution'] for t in record['tried']] == [c[2] for c in calls]
    if target == 20:
        assert len({c[2] for c in calls}) == len(calls)
        assert calls[2][2] != 1.0 and abs(calls[2][2] - 1.0) < 0.001


def test_leiden_search_cap(monkeypatch, caplog):
    import scanpy as sc
    # Target 10, never matched: 13, 12 (closest, first), 8, 12, ... 9 ...
    scripted = _ScriptedLeiden([13, 12, 8, 12, 12, 9, 13])
    monkeypatch.setattr(sc.tl, 'leiden', scripted)
    adata = _labelled(10)
    random.seed(0)
    key, record = eval_utils.leiden_search(adata, 'cell', 'niche', 0.4, 7)
    assert len(scripted.calls) == 7 and record['n_iterations'] == 7
    assert not record['matched']
    # The closest counts are 12 (call 2), 8 (call 3), 12, 12, 9 (call 6):
    # |9 - 10| = 1 is the closest; the earliest of equals would win
    assert key == scripted.calls[5][1]
    assert record['n_clusters'] == 9 and record['resolution'] == \
        scripted.calls[5][2]
    assert key in adata.obs and adata.obs[key].nunique() == 9
    assert record['max_iterations'] == 7 and record['n_labels'] == 10
    assert record['format'] == 'terra_leiden_search_v1'
    assert record['method'] == 'leiden'
    assert [t['n_clusters'] for t in record['tried']] == [13, 12, 8, 12, 12,
                                                         9, 13]
    assert any(r.levelno == logging.WARNING and 'did not match' in
               r.getMessage() for r in caplog.records)
    # Ties: the earliest
    scripted = _ScriptedLeiden([12, 8, 12])
    monkeypatch.setattr(sc.tl, 'leiden', scripted)
    key, record = eval_utils.leiden_search(_labelled(10), 'cell', 'niche',
                                           0.4, 3)
    assert key == scripted.calls[0][1] and record['n_clusters'] == 12
    with pytest.raises(ValueError, match='at least 1'):
        eval_utils.leiden_search(_labelled(10), 'cell', 'niche', 0.4, 0)


def test_leiden_search_with_leidenalg():
    pytest.importorskip('leidenalg')
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    X, truth = _blobs(n_per=120, k=4)
    adata = _adata(X, truth)
    _neighbors(adata, 'neighborhood')
    adata.obs['niche'] = adata.obs['niche'].cat.remove_unused_categories()
    key, record = eval_utils.cluster_embedding(
        adata, 'neighborhood', 'neighborhood_emb_layer_2', 'niche',
        method='leiden', leiden_resolution=0.4, leiden_max_iterations=50)
    assert key.startswith('neighborhood_emb_leiden_res') and key in adata.obs
    assert record['n_iterations'] <= 50
    assert record['matched'] == (adata.obs[key].nunique() == 4)
    nmi = normalized_mutual_info_score(adata.obs['niche'], adata.obs[key])
    ari = adjusted_rand_score(adata.obs['niche'], adata.obs[key])
    assert 0 <= nmi <= 1 and -1 <= ari <= 1


# ------------------------------- the script's compute_latent_clusters

def _script_function(name, namespace):
    """A function defined in the script's main(), compiled on its own with
    `namespace` as its globals (main's names it uses)."""
    tree = ast.parse(SCRIPT.read_text())
    main = next(n for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == 'main')
    function = next(n for n in main.body
                    if isinstance(n, ast.FunctionDef) and n.name == name)
    module = ast.Module(body=[function], type_ignores=[])
    exec(compile(module, str(SCRIPT), 'exec'), namespace)
    return namespace[name]


@pytest.mark.parametrize('method', ['kmeans', 'leiden'])
def test_compute_latent_clusters(tmp_path, request, method):
    if method == 'leiden':
        pytest.importorskip('leidenalg')
    import scanpy as sc
    from matplotlib import pyplot as plt
    from sklearn.metrics.cluster import (adjusted_rand_score,
                                         normalized_mutual_info_score)
    sys.path.insert(0, str(REPO / 'utils'))
    try:
        analysis_utils = importlib.import_module('analysis_utils')
    finally:
        sys.path.remove(str(REPO / 'utils'))
    folder = tmp_path / 'run'
    (folder / 'figures').mkdir(parents=True)
    # scanpy's settings.figdir is a property of the settings class, which
    # monkeypatch cannot restore (it deletes what is not in the class dict)
    figdir = sc.settings.figdir
    request.addfinalizer(lambda: setattr(sc.settings, 'figdir', figdir))
    sc.settings.figdir = folder / 'figures'
    args = Namespace(clustering=method, leiden_max_iterations=50,
                     kmeans_n_init=10, kmeans_random_state=0,
                     kmeans_threads=2)
    namespace = dict(
        sc=sc, plt=plt, np=np, pd=pd, os=os, args=args, layer=2,
        folder_path=str(folder), spot_sizes=[20, 20],
        custom_palette=analysis_utils.custom_palette,
        normalized_mutual_info_score=normalized_mutual_info_score,
        adjusted_rand_score=adjusted_rand_score,
        cluster_embedding=eval_utils.cluster_embedding,
        clustering_record_name=eval_utils.clustering_record_name,
        write_json=eval_utils.write_json)
    compute_latent_clusters = _script_function('compute_latent_clusters',
                                               namespace)
    X, truth = _blobs(n_per=60, k=4)
    adata = _adata(X, truth)
    adata.obs['niche'] = adata.obs['niche'].cat.remove_unused_categories()
    _neighbors(adata, 'neighborhood')
    adata = compute_latent_clusters(adata, 'toy', 'terra-ep3.pth.tar',
                                    emb_keys=['neighborhood'],
                                    obs_col='niche',
                                    write_to_disk=True)
    # The script's file names start with the checkpoint's 'ep<epoch>'
    prefix = 'ep3_toy'
    if method == 'kmeans':
        record_file = folder / f'{prefix}_neighborhood_emb_kmeans.json'
    else:
        record_file = folder / f'{prefix}_neighborhood_emb_leiden_search.json'
    record = json.loads(record_file.read_text())
    key = record['cluster_key']
    if method == 'kmeans':
        assert key == 'neighborhood_emb_kmeans_k4'
        assert (record['k'], record['n_init'], record['random_state'],
                record['threads']) == (4, 10, 0, 2)
    else:
        assert key.startswith('neighborhood_emb_leiden_res')
        assert record['matched'] == (adata.obs[key].nunique() == 4)
        assert record['resolution'] in [t['resolution']
                                        for t in record['tried']]
    assert record['method'] == method and key in adata.obs
    assert record['dataset'] == 'toy'
    assert record['read_checkpoint'] == 'terra-ep3.pth.tar'
    # The metrics as before, on the chosen clusters
    metrics = pd.read_csv(folder / f'{prefix}_{key}_metrics.csv')
    assert metrics['metric'].tolist() == ['NMI', 'ARI']
    assert metrics['value'].tolist() == pytest.approx([
        normalized_mutual_info_score(adata.obs['niche'], adata.obs[key],
                                     average_method='arithmetic'),
        adjusted_rand_score(adata.obs['niche'], adata.obs[key])])
    assert len(list(folder.glob('*_metrics.csv'))) == 1
    figures = {p.name for p in (folder / 'figures').iterdir()}
    assert f'{prefix}_{key}_umap.svg' in figures
    assert f'{prefix}_{key}_batch_0.svg' in figures
    assert f'{prefix}_{key}_batch_1.svg' in figures
    assert f'{prefix}_neighborhood_emb_niche_umap.svg' in figures
    written = sc.read_h5ad(folder / f'adata_{prefix}.h5ad')
    assert written.obs[key].tolist() == adata.obs[key].tolist()
    if method == 'kmeans':
        assert written.uns[key]['params']['n_clusters'] == 4
        assert written.uns[key]['params']['random_state'] == 0


@pytest.mark.parametrize('refused', ['leiden_max_iterations',
                                     'kmeans_threads'])
def test_script_options(refused):
    """The script imports and parses its options (an unknown option would
    be refused before the check below), and refuses a Leiden cap or k-means
    threads below 1 before anything runs."""
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(
        [str(Path(terra.__file__).resolve().parents[1])]
        + [p for p in [env.get('PYTHONPATH')] if p])
    options = {'leiden_max_iterations': '5', 'kmeans_threads': '2'}
    options[refused] = '0'
    result = subprocess.run(
        [sys.executable, SCRIPT.name, '--eval_files', 'require',
         '--eval_files_folder_path', '/nowhere', '--clustering', 'leiden',
         '--artifacts_folder_path', '/nowhere',
         '--kmeans_n_init', '3', '--kmeans_random_state', '1',
         '--kmeans_threads', options['kmeans_threads'],
         '--leiden_max_iterations', options['leiden_max_iterations']],
        cwd=INFERENCE, env=env, capture_output=True, text=True, timeout=600)
    assert result.returncode == 2, result.stderr[-3000:]
    assert f'--{refused} must be at least 1' in result.stderr


# ------------------------------- the real-data check eval_precomputed_check

check = _load('eval_precomputed_check', REPO / 'analysis' / 'checks'
              / 'eval_precomputed_check.py')
CKPT = 'terra-ep3.pth.tar'
CHECKED = 'xhb1002-75b_3p'
STUB = '''
import json, os, shutil, sys
argv = sys.argv[1:]
def opt(name):
    return argv[argv.index(name) + 1]
artifacts = opt('--artifacts_folder_path')
folder = os.path.join(artifacts, opt('--cohort_name'), opt('--load_timestamp'))
for name in ('params.yaml', opt('--read_checkpoint')):
    assert os.path.islink(os.path.join(folder, name)), name
include = [a for a in argv if a.startswith('--include_')]
with open(os.path.join(folder, f'argv{include[0]}.json'), 'w') as f:
    json.dump({'argv': argv, 'cwd': os.getcwd()}, f)
if opt('--eval_files') == os.environ.get('STUB_FAIL'):
    print('[eval inputs] stub failure')
    sys.exit(3)
source = os.path.join(os.environ['STUB_SOURCE'], os.path.basename(artifacts),
                      opt('--cohort_name'), opt('--load_timestamp'))
for name in os.listdir(source):
    path = os.path.join(source, name)
    if os.path.isfile(path) and not os.path.islink(path):
        shutil.copy2(path, folder)
print('Inference took 1.0 s for 52 cells (52.0 cells/s)')
'''


def _check_runs(corpora, root, fmt):
    """
    test_model_checkpoint.py's steps for xhb1002 (run_inference, the cosine
    similarity table, the k-means clusters; a kNN graph and a fixed UMAP in
    place of scanpy's) with --eval_files require and off, each in a scratch
    run folder of eval_precomputed_check.py that links to the run folder's
    params.yaml and checkpoint (the tiny model), as the check runs them.
    """
    import scanpy as sc
    import yaml
    from matplotlib import pyplot as plt
    from sklearn.metrics.cluster import (adjusted_rand_score,
                                         normalized_mutual_info_score)
    sys.path.insert(0, str(REPO / 'utils'))
    try:
        analysis_utils = importlib.import_module('analysis_utils')
    finally:
        sys.path.remove(str(REPO / 'utils'))
    bundle, raw = corpora['bundle'], corpora['raw']
    params = _params(corpora[fmt], ses.EVAL_DATASETS[CHECKED], raw=raw,
                     bundle=bundle)
    params['state']['read_checkpoint'] = CKPT
    run = root / 'artifacts' / 'toy' / 'run1'
    run.mkdir(parents=True)
    (run / 'params.yaml').write_text(
        yaml.safe_dump(json.loads(json.dumps(params))))
    shutil.copy(bundle / 'model_checkpoint.pt', run / CKPT)
    out = root / 'out'
    folders = check.arm_folders(out, ['require', 'off'], 'toy', 'run1')
    figdir = sc.settings.figdir
    try:
        for (artifacts, scratch), mode in zip(folders, ['require', 'off']):
            check.make_scratch_run_folder(run, scratch, CKPT)
            (scratch / 'figures').mkdir()
            sc.settings.figdir = scratch / 'figures'
            args = Namespace(eval_files=mode, eval_files_folder_path='',
                             clustering='kmeans', leiden_max_iterations=50,
                             kmeans_n_init=10, kmeans_random_state=0,
                             kmeans_threads=2)
            namespace = dict(
                sc=sc, plt=plt, np=np, pd=pd, os=os, time=__import__('time'),
                args=args, layer=2, folder_path=str(scratch), logger=LOGGER,
                spot_sizes=[30] * 3,
                custom_palette=analysis_utils.custom_palette,
                compute_similarity_stats=analysis_utils.compute_similarity_stats,
                plot_similarity_heatmaps=analysis_utils.plot_similarity_heatmaps,
                normalized_mutual_info_score=normalized_mutual_info_score,
                adjusted_rand_score=adjusted_rand_score,
                cluster_embedding=eval_utils.cluster_embedding,
                clustering_record_name=eval_utils.clustering_record_name,
                write_json=eval_utils.write_json,
                prepare_eval_dataset=eval_utils.prepare_eval_dataset,
                prepare_dataset=prepare_dataset, infer=infer, **_cache_names(),
                # main()'s training genes of the run (--training_genes auto:
                # the tiny model has no list)
                eval_genes=eval_utils.resolve_eval_training_genes(
                    'auto', str(scratch), params, LOGGER))
            adata = _script_function('run_inference', namespace)(
                CHECKED, copy.deepcopy(params), CKPT, obs_cols=['niche'],
                write_to_disk=True)
            _script_function('compute_embedding_similarity', namespace)(
                adata, CHECKED, CKPT, emb_keys=['cell'], label='niche',
                write_to_disk=True)
            plt.close('all')
            _neighbors(adata, 'cell')
            adata.obsm['cell_umap'] = np.random.default_rng(1).normal(
                size=(adata.n_obs, 2))
            _script_function('compute_latent_clusters', namespace)(
                adata, CHECKED, CKPT, emb_keys=['cell'], obs_col='niche',
                write_to_disk=True)
            plt.close('all')
            (artifacts / f'{CHECKED}.log').write_text(
                'Inference took 1.0 s for 52 cells (52.0 cells/s)\n')
    finally:
        sc.settings.figdir = figdir
    return {'run': run, 'out': out, 'folders': folders}


@pytest.fixture(scope='module')
def check_runs(corpora, written, tmp_path_factory):
    """The runs of _check_runs per corpus format (made on first use)."""
    made = {}

    def get(fmt):
        if fmt not in made:
            made[fmt] = _check_runs(
                corpora, tmp_path_factory.mktemp(f'check_{fmt}'), fmt)
        return made[fmt]
    return get


def _check_argv(run, out, *extra):
    return ['--run_folder_path', str(run), '--read_checkpoint', CKPT,
            '--output_folder_path', str(out), '--cohort_name', 'toy',
            '--datasets', 'xhb1002', *extra]


def _statuses(out):
    report = json.loads((Path(out) / 'report.json').read_text())
    return report, {c['check']: c['status'] for c in report['checks']}


def test_check_helpers():
    assert check.DATASETS == tuple(ses.EVAL_DATASETS)
    assert set(check.DEFAULT_DATASETS) <= set(check.DATASETS)
    assert check.dataset_name('xhs49') == 'xhs49-1b_1p'
    assert check.dataset_name('chr78-11b_1p') == 'chr78-11b_1p'
    with pytest.raises(check.SetupError):
        check.dataset_name('xhs4')
    assert check.include_flag('xhs1000-39b_1p') == '--include_xhs1000'
    assert check.epoch_tag('terra-ep0_1.pth.tar') == 'ep0_1'
    assert check.epoch_tag(CKPT) == 'ep3'
    for key in ('cell_emb_layer_12', 'neighborhood_emb_layer_2', 'spatial'):
        assert check.EXACT_OBSM.search(key)
    for key in ('cell_umap', 'X_umap', 'neighborhood_umap'):
        assert not check.EXACT_OBSM.search(key)


def test_test_set_records(check_runs):
    """run_inference writes the record of its test set: the path taken, the
    files, the same cells (and the split's) with both paths, the times."""
    runs = check_runs('compact')
    records = [json.loads((scratch / f'ep3_{CHECKED}_test_set.json')
                          .read_text()) for _, scratch in runs['folders']]
    require, off = records
    assert require['format'] == off['format'] == eval_utils.TEST_SET_FORMAT
    assert (require['path'], off['path']) == ('precomputed_split', 'cell_ids')
    assert (require['eval_files'], off['eval_files']) == ('require', 'off')
    assert require['storage_format'] == off['storage_format'] == 'compact'
    assert require['n_cells'] == off['n_cells'] == 52
    assert require['cell_ids_sha256'] == off['cell_ids_sha256'] == require[
        'split_record']['cell_ids_sha256']
    assert require['batch_counts'] == off['batch_counts'] == {
        '1002_batch15': 24, '1002_batch3': 16, '1002_batch27': 12}
    assert require['lengths_path'].endswith(f'_eval_{CHECKED}_3x16.pkl')
    assert off['split_path'] is off['lengths_path'] is None
    for record in records:
        assert record['read_checkpoint'] == CKPT
        assert record['seconds_selection'] >= 0
        assert record['seconds_inference'] > 0
        assert record['test_batch_ids'] == ses.EVAL_DATASETS[CHECKED]
        assert record['terra'] == os.path.dirname(os.path.abspath(
            terra.__file__))


@pytest.mark.parametrize('fmt', ['compact', 'padded'])
def test_check_passes(check_runs, capsys, fmt):
    runs = check_runs(fmt)
    out = runs['out']
    assert check.main(_check_argv(runs['run'], out, '--compare_only')) == 0
    report, statuses = _statuses(out)
    assert report['result'] == 'PASS'
    assert statuses == {
        'selection': 'PASS',
        'lengths': 'PASS' if fmt == 'compact' else 'INFO',
        'embeddings': 'PASS', 'umap/graphs': 'INFO', 'kmeans': 'PASS',
        'cos_sim': 'INFO', 'run folder': 'PASS'}
    text = capsys.readouterr().out
    assert 'RESULT: PASS' in text
    assert 'obsm [\'cell_emb_layer_2\', \'neighborhood_emb_layer_2\', ' \
           '\'spatial\'] bit for bit equal' in text
    if fmt == 'compact':
        assert '52 entries of' in text
    rows = {r['mode']: r for r in report['timings']}
    assert rows['require']['path'] == 'precomputed_split'
    assert rows['off']['path'] == 'cell_ids'
    assert rows['require']['inference_loop'] == '1.0 s'
    assert rows['require']['seconds_kmeans'] >= 0
    # the run folder holds only what it held
    assert sorted(p.name for p in runs['run'].iterdir()) == sorted(
        ['params.yaml', CKPT])


def _change_h5ad(path, change):
    """Rewrite the AnnData at `path` as `change` returns it."""
    import anndata as ad
    change(ad.read_h5ad(path)).write_h5ad(path)


def _edit_json(json_path, /, **fields):
    record = json.loads(Path(json_path).read_text())
    record.update(fields)
    Path(json_path).write_text(json.dumps(record))


@pytest.mark.parametrize('change,failed', [
    ('embedding', 'embeddings'), ('order', 'embeddings'),
    ('lengths', 'lengths'), ('cells', 'selection'), ('path', 'selection'),
    ('metrics', 'kmeans'), ('inertia', 'kmeans'), ('run folder', 'run folder')])
def test_check_fails(check_runs, tmp_path, change, failed):
    runs = check_runs('compact')
    out = tmp_path / 'out'
    shutil.copytree(runs['out'], out, symlinks=True)
    (_, require), (_, off) = check.arm_folders(out, ['require', 'off'], 'toy',
                                               'run1')
    if change == 'embedding':
        def flip(adata):
            x = adata.obsm['cell_emb_layer_2'].copy()
            x[5, 3] = np.nextafter(x[5, 3], np.inf)
            adata.obsm['cell_emb_layer_2'] = x
            return adata
        _change_h5ad(off / f'adata_ep3_{CHECKED}.h5ad', flip)
    elif change == 'order':
        _change_h5ad(off / f'adata_ep3_{CHECKED}.h5ad',
                     lambda adata: adata[::-1].copy())
    elif change == 'lengths':
        record = json.loads((require / f'ep3_{CHECKED}_test_set.json')
                            .read_text())
        with open(record['lengths_path'], 'rb') as f:
            lengths = pickle.load(f)
        lengths[7] += 1
        changed = tmp_path / 'lengths.pkl'
        with open(changed, 'wb') as f:
            pickle.dump(lengths, f)
        _edit_json(require / f'ep3_{CHECKED}_test_set.json',
                   lengths_path=str(changed))
    elif change == 'cells':
        _edit_json(off / f'ep3_{CHECKED}_test_set.json',
                   cell_ids_sha256='0' * 64)
    elif change == 'path':
        _edit_json(require / f'ep3_{CHECKED}_test_set.json', path='cell_ids')
    elif change == 'metrics':
        [path] = off.glob(f'ep3_{CHECKED}_*_metrics.csv')
        table = pd.read_csv(path, float_precision='round_trip')
        table.loc[0, 'value'] = np.nextafter(table.loc[0, 'value'], 2.0)
        table.to_csv(path, index=False)
    elif change == 'inertia':
        [path] = off.glob(f'ep3_{CHECKED}_*_emb_kmeans.json')
        record = json.loads(path.read_text())
        _edit_json(path, inertia=record['inertia'] * (1 + 1e-12))
    if change == 'run folder':
        # an output of the dataset appears in the run folder during the check
        snapshot = check.run_folder_snapshot
        calls = []

        def snapshot_after_a_write(run_folder, tag, datasets):
            calls.append(1)
            if len(calls) == 2:
                (Path(run_folder) / f'{tag}_{CHECKED}_x.csv').write_text('x')
            return snapshot(run_folder, tag, datasets)
        with pytest.MonkeyPatch.context() as m:
            m.setattr(check, 'run_folder_snapshot', snapshot_after_a_write)
            code = check.main(_check_argv(runs['run'], out, '--compare_only'))
        (runs['run'] / f'ep3_{CHECKED}_x.csv').unlink()
    else:
        code = check.main(_check_argv(runs['run'], out, '--compare_only'))
    assert code == 1
    report, statuses = _statuses(out)
    assert report['result'] == 'FAIL'
    assert statuses[failed] == 'FAIL'
    assert [c for c in report['checks'] if c['status'] == 'FAIL'
            and c['check'] != failed] == []
    detail = ' '.join(c['detail'] for c in report['checks']
                      if c['status'] == 'FAIL')
    expected = {'embedding': 'obsm cell_emb_layer_2: max abs difference',
                'order': 'obs_names differ',
                'lengths': '1 of 52 entries differ (first at 7',
                'cells': 'selected other cells than run 1',
                'path': "took the path 'cell_ids', expected "
                        "'precomputed_split'",
                'metrics': 'metrics of cell_emb_kmeans_k4',
                'inertia': 'inertia',
                'run folder': f'ep3_{CHECKED}_x.csv'}[change]
    assert expected in detail


def test_check_runs_the_script(check_runs, tmp_path, monkeypatch, capsys):
    """Without --compare_only the check runs the script once per run and
    dataset, with the run's --eval_files, in a scratch run folder that links
    to the run folder (a stub script here, which copies the outputs of
    check_runs), and compares; it refuses a used output folder and a run
    folder without the checkpoint."""
    runs = check_runs('compact')
    stub = tmp_path / 'stub' / 'test_model_checkpoint.py'
    stub.parent.mkdir()
    stub.write_text(STUB)
    monkeypatch.setenv('STUB_SOURCE', str(runs['out']))
    out = tmp_path / 'out'
    argv = _check_argv(runs['run'], out, '--script', str(stub),
                       '--kmeans_threads', '2', '--batch_size', '64')
    assert check.main(argv) == 0
    report, statuses = _statuses(out)
    assert report['result'] == 'PASS' and statuses['kmeans'] == 'PASS'
    for (k, mode), (artifacts, scratch) in zip(
            enumerate(['require', 'off'], 1),
            check.arm_folders(out, ['require', 'off'], 'toy', 'run1')):
        assert artifacts.name == f'{k}_{mode}'
        called = json.loads((scratch / 'argv--include_xhb1002.json')
                            .read_text())
        argv_run = called['argv']
        assert called['cwd'] == str(stub.parent)
        for option, value in (('--artifacts_folder_path', str(artifacts)),
                              ('--eval_files', mode),
                              ('--load_timestamp', 'run1'),
                              ('--cohort_name', 'toy'),
                              ('--read_checkpoint', CKPT),
                              ('--clustering', 'kmeans'),
                              ('--kmeans_threads', '2'),
                              ('--batch_size', '64'),
                              ('--overwrite_tokenized_data_folder_path', ''),
                              ('--datasets_path', '/nfs/team361/sb75/DATASETS')):
            assert argv_run[argv_run.index(option) + 1] == value, option
        for name in ('params.yaml', CKPT):
            assert os.readlink(scratch / name) == str(runs['run'] / name)
        assert 'Inference took' in (artifacts / f'{CHECKED}.log').read_text()
    walls = [r['seconds_wall'] for r in report['timings']]
    assert len(walls) == 2 and all(w is not None for w in walls)
    assert 'RESULT: PASS' in capsys.readouterr().out
    # an output folder that is not empty is refused
    assert check.main(argv) == 2
    assert 'is not empty' in capsys.readouterr().err
    # a run folder without the checkpoint is refused
    empty = tmp_path / 'run2'
    empty.mkdir()
    (empty / 'params.yaml').write_text('{}')
    assert check.main(_check_argv(empty, tmp_path / 'out2')) == 2
    assert 'has no checkpoint' in capsys.readouterr().err
    assert not (tmp_path / 'out2').exists()
    # a failed run fails the check, and the dataset's other runs are skipped
    monkeypatch.setenv('STUB_FAIL', 'require')
    out3 = tmp_path / 'out3'
    assert check.main(argv[:5] + [str(out3)] + argv[6:]) == 1
    report, statuses = _statuses(out3)
    assert statuses == {'run 1 (require)': 'FAIL', 'run folder': 'PASS'}
    assert 'exit code 3' in report['checks'][0]['detail']
    assert 'stub failure' in report['checks'][0]['detail']
    assert not list((out3 / '2_off').rglob('argv*.json'))
    # with a TERRA that does not read the evaluation inputs, nothing runs
    monkeypatch.setattr(eval_utils, 'terra_reads_eval_inputs', lambda: False)
    out4 = tmp_path / 'out4'
    assert check.main(argv[:5] + [str(out4)] + argv[6:]) == 2
    assert 'does not read data.precomputed_test_split' in (
        capsys.readouterr().err)
    assert not out4.exists()


def test_check_lsf(check_runs, tmp_path):
    """eval_precomputed_check.lsf as the job runs it (with COMPARE_ONLY=1 on
    the runs of check_runs, in a venv whose activate script puts this Python
    first): TERRA from an export given as TERRA_SRC, first on PYTHONPATH and
    its commit printed, and the check's PASS; a TERRA_SRC without TERRA, a
    missing checkpoint name and a TERRA_REF that is not a commit are
    refused before anything runs."""
    runs = check_runs('compact')
    out = tmp_path / 'out'
    shutil.copytree(runs['out'], out, symlinks=True)
    venv = tmp_path / 'venv'
    (venv / 'bin').mkdir(parents=True)
    (venv / 'bin' / 'activate').write_text(
        f'export PATH="{Path(sys.executable).parent}:$PATH"\n')
    export = tmp_path / 'terra_export'
    shutil.copytree(Path(terra.__file__).resolve().parents[1],
                    export / 'src',
                    ignore=shutil.ignore_patterns('__pycache__'))
    (export / 'TERRA_COMMIT').write_text('0123abcd\n')
    lsf = REPO / 'analysis' / 'checks' / 'eval_precomputed_check.lsf'

    def run(**settings):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(('TERRA_', 'LSB_'))}
        env.update(RUN_FOLDER=str(runs['run']), READ_CHECKPOINT=CKPT,
                   COHORT_NAME='toy', DATASETS='xhb1002',
                   OUTPUT_FOLDER=str(out), COMPARE_ONLY='1', VENV=str(venv),
                   TERRA_SRC=str(export / 'src'))
        env.update(settings)
        return subprocess.run(['bash', str(lsf)], cwd=lsf.parent, env=env,
                              capture_output=True, text=True, timeout=600)

    result = run()
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    assert ('TERRA commit: 0123abcd, exported to '
            f"{(export / 'src').resolve()} (TERRA_SRC)") in result.stdout
    assert ('TERRA imported from '
            f"{(export / 'src' / 'terra' / '__init__.py').resolve()}"
            in result.stdout)
    assert 'RESULT: PASS' in result.stdout
    report, statuses = _statuses(out)
    assert report['result'] == 'PASS'
    assert report['environment']['terra'] == str(
        (export / 'src' / 'terra').resolve())
    result = run(TERRA_SRC=str(tmp_path / 'venv'))
    assert result.returncode == 2
    assert 'holds no terra package' in result.stderr
    result = run(READ_CHECKPOINT='')
    assert result.returncode == 2
    assert 'set READ_CHECKPOINT' in result.stderr
    result = run(TERRA_SRC='', TERRA_REF='no/such/ref',
                 TERRA_CHECKOUT=str(REPO))
    assert result.returncode == 2
    assert "'no/such/ref' is not a commit of" in result.stderr
