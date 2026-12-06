"""
Tests of the training-gene lists in terra-reproducibility (TERRA's
terra.tokenizers.training_genes): the evaluation helpers of
test_model_checkpoint.py (analysis/inference/eval_utils.py: --training_genes,
the output-name suffix, the check of cached results, the side file and the
test-set record), the script's option and job scripts,
analysis/data_preparation/make_training_gene_list.py and the model folders
of panel_training.py and package_run.py. The evaluation itself with a list
(run_inference, with and without the precomputed evaluation inputs) is
tested in test_eval_inputs.py.

TERRA must be importable (a commit with training-gene lists):

  local:   PYTHONPATH=<terra>/src python -m pytest analysis/checks/test_training_genes_eval.py -q
  farm22:  give this file by its absolute path to analysis/checks/run_terra_tests.lsf
           (PYTEST_ARGS="-q -p no:cacheprovider $PWD/test_training_genes_eval.py"), as for
           test_eval_inputs.py.
"""

import ast
import importlib.util
import json
import logging
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ad = pytest.importorskip('anndata')
yaml = pytest.importorskip('yaml')
pytest.importorskip('terra')
training_genes = pytest.importorskip('terra.tokenizers.training_genes')

from terra.tokenizers.gene_panels import vocabulary_gene_ids  # noqa: E402

UNS_KEY = training_genes.UNS_KEY
GeneExclusionReport = training_genes.GeneExclusionReport
TrainingGenes = training_genes.TrainingGenes
derive_training_genes = training_genes.derive_training_genes
genes_sha256 = training_genes.genes_sha256
read_training_genes = training_genes.read_training_genes
write_training_genes = training_genes.write_training_genes

REPO = Path(__file__).resolve().parents[2]
INFERENCE = REPO / 'analysis' / 'inference'
SCRIPT = INFERENCE / 'test_model_checkpoint.py'
MAKE_LIST = (REPO / 'analysis' / 'data_preparation'
             / 'make_training_gene_list.py')
LOGGER = logging.getLogger('test_training_genes_eval')


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


eval_utils = (sys.modules.get('eval_utils')
              or _load('eval_utils', INFERENCE / 'eval_utils.py'))
package_run = _load('package_run_tg', REPO / 'analysis' / 'ablation'
                    / 'ablation_pipeline' / 'package_run.py')


def gene(i):
    return f'ENSG{i:011d}'


def _listed(genes, path=''):
    return TrainingGenes(genes=frozenset(genes), sha256=genes_sha256(genes),
                         path=str(path))


# ------------------------------------------------ eval_utils: the helpers

def test_training_genes_argument():
    assert eval_utils.training_genes_argument('auto') == 'auto'
    assert eval_utils.training_genes_argument('none') is None
    assert eval_utils.training_genes_argument('None') is None
    assert eval_utils.training_genes_argument(None) is None
    assert eval_utils.training_genes_argument('/x/list.txt') == '/x/list.txt'


def test_training_genes_suffix():
    a, b = _listed([gene(1), gene(2)]), _listed([gene(3)])
    suffix = eval_utils.training_genes_suffix
    assert suffix(None, None) == ''
    assert suffix(a, a) == ''
    assert suffix(a, _listed([gene(2), gene(1)])) == ''
    assert suffix(a, None) == '_allgenes'
    assert suffix(None, b) == f'_traingenes{b.sha256[:8]}'
    assert suffix(a, b) == f'_traingenes{b.sha256[:8]}'


def _adata(record=None):
    adata = ad.AnnData(X=np.zeros((3, 2), dtype=np.float32))
    if record is not None:
        adata.uns[UNS_KEY] = record
    return adata


def test_check_cache_side_file_and_record(tmp_path):
    listed = _listed([gene(1), gene(2)], tmp_path / 'list.json')
    with_list = eval_utils.EvalTrainingGenes(genes=listed, default=listed)
    every = eval_utils.EvalTrainingGenes(default=listed, choice=None,
                                         reason='off')
    # A cache without a record used all genes
    every.check_cache(_adata(), 'cache.h5ad')
    with pytest.raises(ValueError, match='computed with all genes'):
        with_list.check_cache(_adata(), 'cache.h5ad')
    report = GeneExclusionReport(
        applied=True, stage='dataset', list_sha256=listed.sha256,
        n_training_genes=2, n_dataset_genes=3, excluded_genes=(gene(5),),
        excluded_genes_n_cells=(4,), excluded_gene_names=('',),
        segments={'n_rows': 3, 'n_read_segments': 9,
                  'n_read_segments_short': 1,
                  'mean_genes_per_read_window_after': 1.5,
                  'n_rows_cell_emptied': 1, 'n_rows_all_emptied': 0})
    # Written to and read from an h5ad
    _adata(report.to_uns()).write_h5ad(tmp_path / 'cache.h5ad')
    cached = ad.read_h5ad(tmp_path / 'cache.h5ad')
    with_list.check_cache(cached, 'cache.h5ad')
    with pytest.raises(ValueError, match='uses all genes'):
        every.check_cache(cached, 'cache.h5ad')
    other = eval_utils.EvalTrainingGenes(genes=_listed([gene(9)]),
                                         default=listed)
    with pytest.raises(ValueError, match='training-gene list'):
        other.check_cache(cached, 'cache.h5ad')
    # A not-applied record (the run's list turned off) counts as all genes
    off = _adata(GeneExclusionReport.not_applied('off').to_uns())
    every.check_cache(off, 'cache.h5ad')
    # The side file next to the h5ad, only with left-out genes
    path = with_list.write_excluded_genes(cached,
                                          str(tmp_path / 'x.h5ad'))
    assert path == str(tmp_path / 'x_excluded_genes.tsv')
    assert Path(path).read_text().splitlines() == [
        'ensembl_id\tgene_name\tn_cells', f'{gene(5)}\t\t4']
    assert with_list.write_excluded_genes(off, tmp_path / 'y.h5ad') is None
    nothing = GeneExclusionReport(applied=True, list_sha256=listed.sha256)
    assert with_list.write_excluded_genes(
        _adata(nothing.to_uns()), tmp_path / 'z.h5ad') is None
    assert not list(tmp_path.glob('[yz]_excluded_genes.tsv'))
    # The test-set record: the list and TERRA's counts (JSON-writable)
    record = with_list.record(cached)
    assert record == {
        'choice': 'auto', 'applied': True, 'suffix': '', 'reason': '',
        'list_path': str(tmp_path / 'list.json'),
        'list_sha256': listed.sha256, 'list_source': 'explicit',
        'n_training_genes': 2, 'stage': 'dataset', 'n_dataset_genes': 3,
        'n_excluded_genes': 1, 'n_rows': 3, 'n_read_segments': 9,
        'n_read_segments_short': 1, 'mean_genes_per_read_window_after': 1.5,
        'n_rows_cell_emptied': 1, 'n_rows_all_emptied': 0}
    json.dumps(record)
    assert every.record() == {
        'choice': 'none', 'applied': False, 'suffix': '_allgenes',
        'reason': 'off', 'list_path': '', 'list_sha256': '',
        'list_source': '', 'n_training_genes': 0}
    # TERRA's argument; nothing for a TERRA without training-gene lists
    assert with_list.infer_kwargs() == {'training_genes': listed}
    assert every.infer_kwargs() == {'training_genes': None}
    assert eval_utils.EvalTrainingGenes(supported=False).infer_kwargs() == {}


def test_resolve_eval_training_genes(tmp_path, monkeypatch, caplog):
    run = tmp_path / 'run'
    run.mkdir()
    params = {'data': {}}
    resolve = eval_utils.resolve_eval_training_genes
    # A run without a list: all genes, no suffix ('auto' and 'none')
    for value in ('auto', 'none'):
        resolved = resolve(value, str(run), params, LOGGER)
        assert resolved.genes is None and resolved.suffix == ''
        assert resolved.supported
    # A list file for a run without one: '_traingenes<sha>'
    other = tmp_path / 'other.txt'
    other.write_text(f'{gene(3)}\n{gene(4)}\n')
    resolved = resolve(str(other), str(run), params, LOGGER)
    assert resolved.genes.sha256 == genes_sha256([gene(3), gene(4)])
    assert resolved.suffix == f'_traingenes{resolved.genes.sha256[:8]}'
    # A run with a list: 'auto' uses it, 'none' gets '_allgenes', the
    # run's own list passed as a file keeps the names
    content = write_training_genes(run / 'training_genes.json',
                                   [gene(1), gene(2)],
                                   source={'method': 'explicit'})
    with caplog.at_level(logging.INFO, logger=LOGGER.name):
        resolved = resolve('auto', str(run), params, LOGGER)
    assert resolved.genes.sha256 == content['genes_sha256']
    assert resolved.suffix == '' and 'Training genes: 2 genes' in caplog.text
    assert resolve('none', str(run), params, LOGGER).suffix == '_allgenes'
    copy = tmp_path / 'copy.txt'
    copy.write_text(f'{gene(2)}\n{gene(1)}\n')
    assert resolve(str(copy), str(run), params, LOGGER).suffix == ''
    # A list the params record but the run folder lacks: TERRA's error
    (run / 'training_genes.json').unlink()
    recorded = {'data': {'training_genes': {
        'status': 'written', 'sha256': content['genes_sha256'],
        'path': str(tmp_path / 'gone.json')}}}
    with pytest.raises(ValueError, match='trained with a training-gene list'):
        resolve('auto', str(run), recorded, LOGGER)
    # 'none' and a list file still run, with a suffix (the run's default is
    # unknown)
    resolved = resolve('none', str(run), recorded, LOGGER)
    assert resolved.genes is None and resolved.suffix == '_allgenes'
    resolved = resolve(str(other), str(run), recorded, LOGGER)
    assert resolved.suffix == f'_traingenes{resolved.genes.sha256[:8]}'
    # A TERRA without training-gene lists: as before for 'auto' without a
    # list and for 'none', an error otherwise
    monkeypatch.setattr(eval_utils, '_terra_resolve_training_genes',
                        lambda: None)
    for value in ('auto', 'none'):
        resolved = resolve(value, str(run), params, LOGGER)
        assert not resolved.supported and resolved.genes is None
        assert resolved.infer_kwargs() == {} and resolved.suffix == ''
    with pytest.raises(ValueError, match='no training-gene lists'):
        resolve(str(other), str(run), params, LOGGER)
    write_training_genes(run / 'training_genes.json', [gene(1)],
                         source={'method': 'explicit'})
    with pytest.raises(ValueError, match='no training-gene lists'):
        resolve('auto', str(run), params, LOGGER)


def test_earlier_outputs_of_other_genes_are_refused(tmp_path):
    run = tmp_path / 'run'
    run.mkdir()
    listed = _listed([gene(1), gene(2)], run / 'training_genes.json')
    with_list = eval_utils.EvalTrainingGenes(genes=listed, default=listed)
    every = eval_utils.EvalTrainingGenes(default=None, choice='auto')
    name = 'xhs49-1b_1p'
    # Nothing evaluated yet
    with_list.check_run_outputs(run, name, 'ep3')
    # ep0 evaluated with all genes (a test-set record without training
    # genes) and ep1 by an older script (an h5ad without TERRA's record)
    (run / f'ep0_{name}_test_set.json').write_text(json.dumps({'n_cells': 3}))
    _adata().write_h5ad(run / f'adata_ep1_{name}.h5ad')
    every.check_run_outputs(run, name, 'ep3')
    with pytest.raises(ValueError, match=(
            r'holds evaluations of xhs49-1b_1p computed with another '
            r'training-gene restriction .* ep0 \(all genes\), ep1 \(all '
            r'genes\)')):
        with_list.check_run_outputs(run, name, 'ep3')
    # Outputs of the same restriction (record in the test set, or the h5ad
    # uns), other dataset names and the current epoch are not in the way
    for path in run.iterdir():
        path.unlink()
    report = GeneExclusionReport(applied=True, stage='dataset',
                                 list_sha256=listed.sha256)
    _adata(report.to_uns()).write_h5ad(run / f'adata_ep0_1_{name}.h5ad')
    (run / f'ep2_{name}_test_set.json').write_text(json.dumps(
        {'training_genes': {'applied': True,
                            'list_sha256': listed.sha256}}))
    (run / f'ep2_{name}_allgenes_test_set.json').write_text('{}')
    (run / f'ep2_xhk1007-41b_1p_test_set.json').write_text('{}')
    with_list.check_run_outputs(run, name, 'ep3')
    assert dict(eval_utils.earlier_restrictions(run, name)) == {
        'ep0_1': with_list.expected(), 'ep2': with_list.expected()}
    with pytest.raises(ValueError, match=r'ep0_1 \(the training-gene list'):
        every.check_run_outputs(run, name, 'ep2')
    every.check_run_outputs(run, f'{name}_allgenes', 'ep3')


def test_check_vocabulary(tmp_path):
    token_dict = {'<pad>': 0, gene(1): 1, gene(2): 2}
    eval_utils.EvalTrainingGenes().check_vocabulary(token_dict)
    eval_utils.EvalTrainingGenes(
        genes=_listed([gene(1), 'CD3E'])).check_vocabulary(token_dict)
    with pytest.raises(ValueError, match="no gene of the model's "
                                         'vocabulary'):
        eval_utils.EvalTrainingGenes(
            genes=_listed(['CD3E', 'MS4A1'])).check_vocabulary(token_dict)


# ------------------------------------------- the script and its job files

def test_script_option():
    tree = ast.parse(SCRIPT.read_text())
    options = {}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and ast.unparse(node.func) == 'parser.add_argument'
                and node.args and isinstance(node.args[0], ast.Constant)):
            options[node.args[0].value] = {
                k.arg: ast.unparse(k.value) for k in node.keywords}
    assert options['--training_genes']['default'] == "'auto'"
    text = SCRIPT.read_text()
    assert ('eval_genes = resolve_eval_training_genes(args.training_genes, '
            'folder_path,') in text
    # Every dataset name gets the suffix of a non-default choice: the six
    # benchmark datasets and the ablation evaluation set xhs1022
    assert text.count(" + dataset_name_suffix\n") == 7


def test_job_files_pass_the_choice():
    for name in ('test_model_checkpoint_epochs.lsf',
                 'test_model_checkpoint_all_datasets.lsf',
                 'test_model_checkpoint_selected_datasets.lsf'):
        path = INFERENCE / name
        subprocess.run(['bash', '-n', str(path)], check=True)
        text = path.read_text()
        assert 'TRAINING_GENES=${TRAINING_GENES:-auto}' in text, name
        assert '--training_genes "$TRAINING_GENES"' in text, name


# --------------------------------------------- make_training_gene_list.py

def _inputs(tmp_path, record=True, n_cells=100,
            excluded=('49_batch0', '75_batch1')):
    token_dict = {'<pad>': 0, '<mask>': 1}
    token_dict.update({gene(i): 2 + i for i in range(30)})
    token_dict['spv_x'] = len(token_dict)
    with open(tmp_path / 'td.pkl', 'wb') as f:
        pickle.dump(token_dict, f)
    rows = []
    for i in range(34):   # 30-33 outside the vocabulary
        expressed = i % 3 != 0
        probed = i < 25 or i >= 30
        rows.append({'gene_id': gene(i),
                     'n_cells': 9 if expressed and probed else 0,
                     'n_nonzero_cells': 4 if expressed and probed else 0,
                     'n_probing_cells': 9 if probed else 0,
                     'tie_break_mean': 0.3 if expressed and probed else 7.0})
    path = tmp_path / 'cohort_train_norm_factors.csv'
    pd.DataFrame(rows).to_csv(path, index=False)
    if record:
        path.with_suffix('.json').write_text(json.dumps({
            'n_cells': n_cells, 'excluded_batch_ids': list(excluded),
            'tie_break_mean_fill': 7.0}))
    expected = sorted(gene(i) for i in range(25) if i % 3 != 0)
    return path, tmp_path / 'td.pkl', token_dict, expected


# The batches the record of _inputs leaves out
HELDOUT = ['49_batch0', '75_batch1']


def _run(*args, env=None, check=True):
    result = subprocess.run([sys.executable, str(MAKE_LIST), *map(str, args)],
                            capture_output=True, text=True,
                            env={**os.environ, **(env or {})})
    if check and result.returncode != 0:
        raise AssertionError(result.stdout + result.stderr)
    return result


def test_dry_run_writes_nothing(tmp_path):
    nf, td, _, expected = _inputs(tmp_path)
    result = _run('--norm_factor_file_path', nf,
                  '--token_dictionary_file_path', td,
                  '--heldout_batch_ids', '49_batch0', '75_batch1')
    assert (f'Expressed in >= 1 cell (the list): {len(expected)}'
            in result.stdout)
    assert 'Vocabulary genes: 30' in result.stdout
    assert 'Probed in the cells of the norm factors: 25' in result.stdout
    assert 'Nothing written' in result.stdout
    assert list(tmp_path.glob('*training_genes*')) == []


def test_written_list_equals_terras_derivation(tmp_path):
    nf, td, token_dict, expected = _inputs(tmp_path)
    out = tmp_path / 'run' / 'training_genes.json'
    out.parent.mkdir()
    _run('--norm_factor_file_path', nf, '--token_dictionary_file_path', td,
         '--heldout_batch_ids', '49_batch0', '75_batch1',
         '--n_training_cells', 100, '--output', out)
    listed = read_training_genes(out)
    genes, _ = derive_training_genes(nf, vocabulary_gene_ids(token_dict),
                                     heldout_batch_ids=HELDOUT,
                                     n_training_rows=100)
    assert sorted(listed.genes) == genes == expected
    assert listed.record['source']['created_with'] == (
        'terra-reproducibility make_training_gene_list.py')
    # Overwrite guard
    result = _run('--norm_factor_file_path', nf,
                  '--token_dictionary_file_path', td,
                  '--heldout_batch_ids', *HELDOUT, '--output', out,
                  check=False)
    assert result.returncode != 0 and 'exists' in result.stderr
    _run('--norm_factor_file_path', nf, '--token_dictionary_file_path', td,
         '--heldout_batch_ids', *HELDOUT, '--output', out, '--overwrite')
    # The norm factors leave out batches the run trains on (no held-out
    # batches given, e.g. a run on all cells): refused
    result = _run('--norm_factor_file_path', nf,
                  '--token_dictionary_file_path', td, check=False)
    assert result.returncode != 0
    assert 'leave out 2 batches that the model does not hold out' in (
        result.stderr)


def test_params_mode(tmp_path):
    nf, td, _, expected = _inputs(tmp_path)
    run = tmp_path / 'run'
    run.mkdir()
    params = {'data': {'norm_factor_file_path': '${NF_DIR}/' + nf.name,
                       'token_dict_folder_path': str(td),
                       'val_batch_ids': ['49_batch0'],
                       'test_batch_ids': ['75_batch1']}}
    env = {'NF_DIR': str(tmp_path)}
    (run / 'params.yaml').write_text(yaml.safe_dump(params))
    _run('--params', run / 'params.yaml', '--n_training_cells', 90,
         '--output', run / 'training_genes.json', env=env)
    listed = read_training_genes(run / 'training_genes.json')
    assert sorted(listed.genes) == expected
    assert any('never saw' in note
               for note in listed.record['source']['notes'])
    # A held-out batch the norm factors include: refused
    params['data']['test_batch_ids'] = ['1000_batch11']
    (run / 'params.yaml').write_text(yaml.safe_dump(params))
    result = _run('--params', run / 'params.yaml', env=env, check=False)
    assert result.returncode != 0 and 'did not train on' in result.stderr
    # More training rows than cells: refused
    params['data']['test_batch_ids'] = ['75_batch1']
    (run / 'params.yaml').write_text(yaml.safe_dump(params))
    result = _run('--params', run / 'params.yaml', '--n_training_cells', 101,
                  env=env, check=False)
    assert result.returncode != 0 and 'more than' in result.stderr
    # params.yaml records another list
    params['data']['training_genes'] = {'status': 'written',
                                        'sha256': 'f' * 64}
    (run / 'params.yaml').write_text(yaml.safe_dump(params))
    result = _run('--params', run / 'params.yaml', env=env, check=False)
    assert (result.returncode != 0
            and 'records another training-gene list' in result.stderr)
    params['data']['training_genes']['sha256'] = genes_sha256(expected)
    (run / 'params.yaml').write_text(yaml.safe_dump(params))
    _run('--params', run / 'params.yaml', env=env)


def test_params_records_of_train(tmp_path):
    nf, td, _, expected = _inputs(tmp_path)
    run = tmp_path / 'run'
    run.mkdir()
    params = {'data': {'norm_factor_file_path': str(nf),
                       'token_dict_folder_path': str(td),
                       'val_batch_ids': ['49_batch0'],
                       'test_batch_ids': ['75_batch1']}}
    out = run / 'training_genes.json'
    # train() could not derive a list, or was told not to: refused
    for status in ('unavailable', 'disabled'):
        params['data']['training_genes'] = {'status': status,
                                            'reason': 'why not'}
        (run / 'params.yaml').write_text(yaml.safe_dump(params))
        result = _run('--params', run / 'params.yaml', '--output', out,
                      check=False)
        assert result.returncode != 0
        assert f'wrote no training-gene list for this run ({status}' in (
            result.stderr)
        assert '--force' in result.stderr and not out.exists()
    result = _run('--params', run / 'params.yaml', '--output', out,
                  '--force')
    assert 'Warning' in result.stdout and out.exists()
    out.unlink()
    # A resumed run that got none (not_written): the purpose of the script
    params['data']['training_genes'] = {'status': 'not_written',
                                        'reason': 'resumed'}
    (run / 'params.yaml').write_text(yaml.safe_dump(params))
    result = _run('--params', run / 'params.yaml', '--output', out)
    assert 'not_written' in result.stdout
    assert sorted(read_training_genes(out).genes) == expected
    # A run on all cells (no held-out batches) with train-only norm
    # factors: refused (genes of the left-out batches would be missing)
    out.unlink()
    del params['data']['val_batch_ids'], params['data']['test_batch_ids']
    del params['data']['training_genes']
    (run / 'params.yaml').write_text(yaml.safe_dump(params))
    result = _run('--params', run / 'params.yaml', '--output', out,
                  check=False)
    assert result.returncode != 0 and 'does not hold out' in result.stderr
    assert not out.exists()


def test_output_warns_about_earlier_evaluations(tmp_path):
    nf, td, _, _ = _inputs(tmp_path)
    run = tmp_path / 'run'
    run.mkdir()
    (run / 'ep3_xhs49-1b_1p_test_set.json').write_text('{}')
    result = _run('--norm_factor_file_path', nf,
                  '--token_dictionary_file_path', td,
                  '--heldout_batch_ids', *HELDOUT,
                  '--output', run / 'training_genes.json')
    assert 'holds 1 evaluation outputs computed before this list' in (
        result.stdout)
    assert (run / 'training_genes.json').exists()


def test_legacy_all_cells_file(tmp_path):
    nf, td, _, expected = _inputs(tmp_path, record=False)
    result = _run('--norm_factor_file_path', nf,
                  '--token_dictionary_file_path', td, check=False)
    assert result.returncode != 0 and '19bf480e' in result.stderr
    _run('--norm_factor_file_path', nf, '--token_dictionary_file_path', td,
         '--legacy_all_cells_file', '--output', tmp_path / 'list.json')
    assert sorted(read_training_genes(tmp_path / 'list.json').genes) == (
        expected)


# ------------------------------------------------------- model folders

def test_package_run_training_gene_list(tmp_path):
    run = tmp_path / 'run'
    run.mkdir()
    links = package_run.training_gene_list_links
    assert links(run, {'data': {}}) == {}
    assert links(run, {'data': {'training_genes': {
        'status': 'unavailable'}}}) == {}
    content = write_training_genes(run / 'training_genes.json',
                                   [gene(2), gene(1)],
                                   source={'method': 'explicit'})
    elsewhere = tmp_path / 'elsewhere' / 'training_genes.json'
    params = {'data': {'training_genes': {
        'status': 'written', 'sha256': content['genes_sha256'],
        'path': str(elsewhere)}}}
    assert links(run, params) == {}
    # The run folder without the list: link the recorded path
    elsewhere.parent.mkdir()
    (run / 'training_genes.json').rename(elsewhere)
    assert links(run, params) == {'training_genes.json': elsewhere}
    params['data']['training_genes']['sha256'] = genes_sha256([gene(3)])
    with pytest.raises(ValueError, match='trained with the training-gene'):
        links(run, params)
    elsewhere.unlink()
    with pytest.raises(FileNotFoundError):
        links(run, params)


def test_panel_training_copies_the_list():
    source = (REPO / 'analysis' / 'panel_robustness'
              / 'panel_training.py').read_text()
    assert ("RUN_FILES = ('gene_panel_registry.json', "
            "'training_genes.json')") in source
