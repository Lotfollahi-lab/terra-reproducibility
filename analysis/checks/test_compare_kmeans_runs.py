"""
Tests of analysis/inference/compare_kmeans_runs.py, which prints the k-means
NMI / ARI of a run's checkpoints next to the references A (_rescore) and B
(_rescore_newtok). The run and reference folders are synthetic, with files
named and formatted as test_model_checkpoint.py --clustering kmeans writes
them (repro 323a52cc):
- the k-means record ep<E>_<dataset>_<emb>_emb_kmeans.json (eval_utils.kmeans_clusters:
  cluster_key <emb>_emb_kmeans_k<k>, k, n_cells);
- ep<E>_<dataset>_<cluster_key>_metrics.csv;
- the test-set record ep<E>_<dataset>_test_set.json (eval_utils.prepare_eval_dataset
  and EvalTrainingGenes.record: cell_ids_sha256, tokenized_data_folder_path,
  training_genes);
- <dataset> with the suffix _allgenes or _traingenes<sha8> for evaluations
  without the run's default training genes.

  local:   python -m pytest analysis/checks/test_compare_kmeans_runs.py -q
"""

import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / 'analysis' / 'inference' / 'compare_kmeans_runs.py'

spec = importlib.util.spec_from_file_location('compare_kmeans_runs', SCRIPT)
ckr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ckr)

DATASETS = [d for d, _ in ckr.DATASETS]
EMB = dict(ckr.DATASETS)
REF = '01112025_081731_614'
RUN = '16122026_111224_329'
K = {'xhs49-1b_1p': 8, 'xhs1000-39b_1p': 12, 'xhk1007-41b_1p': 5,
     'xhb1002-75b_3p': 14, 'chl59-8b_1p': 12, 'chr78-11b_1p': 21}
N = {d: 10000 * (i + 1) for i, d in enumerate(DATASETS)}
A_NMI = {'xhs49-1b_1p': .4486, 'xhs1000-39b_1p': .6425, 'xhk1007-41b_1p': .5857,
         'xhb1002-75b_3p': .2781, 'chl59-8b_1p': .4752, 'chr78-11b_1p': .3565}
CORPUS = '/lustre/x/tokenizer/hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_16_8704.dataset'
LIST_SHA = 'abcdef12' + '0' * 56

PARAMS = """data:
  batch_size: 288
  precomputed_split: ${TERRA_DATA_DIR}/tokenizer/hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_16_8704_precomputed_split_train_sub1pct.pkl
mask:
  ratio: 0.8
optimization:
  ema:
  - 0.995
  - 1.0
  epochs: 200
  final_lr: 1.0e-06
  lr: 6.0e-05
  start_lr: 1.0e-06
  warmup: 20
state:
  write_tag: terra
"""


def write_score(folder, epoch, dataset, nmi, ari, k=None, n=None, emb=None,
                record=True, suffix='', test_set=None):
    """The files test_model_checkpoint.py writes for one k-means score;
    test_set: dict of test-set record fields to write (None: no record)."""
    folder.mkdir(parents=True, exist_ok=True)
    emb = emb or EMB[dataset]
    k = K[dataset] if k is None else k
    n = N[dataset] if n is None else n
    key = f'{emb}_emb_kmeans_k{k}'
    name = dataset + suffix
    if record:
        (folder / f'ep{epoch}_{name}_{emb}_emb_kmeans.json').write_text(json.dumps(
            {'format': 'x', 'method': 'kmeans', 'emb_key': emb, 'n_cells': n, 'k': k,
             'n_clusters': k, 'seconds': 1.0, 'cluster_key': key}))
    (folder / f'ep{epoch}_{name}_{key}_metrics.csv').write_text(
        f'metric,value\nNMI,{nmi}\nARI,{ari}\n')
    if test_set is not None:
        (folder / f'ep{epoch}_{name}_test_set.json').write_text(json.dumps(test_set))


def make_test_set(dataset, genes=None, cells=None, corpus=CORPUS):
    """A test-set record: all genes (genes=None) or a training-gene list."""
    return {'format': 'x', 'dataset': dataset, 'eval_files': 'require',
            'path': 'precomputed_split', 'tokenized_data_folder_path': corpus,
            'n_cells': N[dataset] + 5, 'cell_ids_sha256': cells or f'sha-{dataset}',
            'training_genes': {'choice': 'auto', 'applied': genes is not None,
                               'suffix': '', 'list_sha256': genes or ''}}


def write_all(folder, epoch, nmi, ari, skip=(), **kw):
    for d in DATASETS:
        if d not in skip:
            write_score(folder, epoch, d, nmi(d) if callable(nmi) else nmi,
                        ari(d) if callable(ari) else ari, **kw)


@pytest.fixture
def farm(tmp_path):
    """artifacts/ with A and B (all six datasets) and a run with three
    checkpoints, written out of order."""
    art = tmp_path / 'artifacts'
    a = art / 'hst_corpus_110m' / f'{REF}_rescore'
    b = art / 'hst_corpus_110m' / f'{REF}_rescore_newtok'
    run = art / 'hst_corpus_110m' / RUN
    write_all(a, 2, lambda d: A_NMI[d], .30)
    write_all(b, 2, lambda d: A_NMI[d] - .01, .29)
    run.mkdir(parents=True)
    (run / 'params.yaml').write_text(PARAMS)
    for e, x in ((59, .41), (9, .30), (49, .40)):
        write_all(run, e, x, x / 2)
    return art


def with_test_sets(art, run_genes=None):
    """Test-set records for B (all genes) and the run's checkpoints."""
    b = art / 'hst_corpus_110m' / f'{REF}_rescore_newtok'
    run = art / 'hst_corpus_110m' / RUN
    for d in DATASETS:
        (b / f'ep2_{d}_test_set.json').write_text(json.dumps(make_test_set(d)))
        for e in (9, 49, 59):
            (run / f'ep{e}_{d}_test_set.json').write_text(
                json.dumps(make_test_set(d, genes=run_genes)))


def run_report(art, run=RUN, epochs=None, **kw):
    out = io.StringIO()
    ckr.report(ckr.find_run(run, str(art)),
               kw.pop('a', str(art / 'hst_corpus_110m' / f'{REF}_rescore')),
               kw.pop('b', str(art / 'hst_corpus_110m' / f'{REF}_rescore_newtok')),
               epochs=epochs, artifacts=str(art), out=out, **kw)
    return out.getvalue()


def table(text, metric):
    """{row label: [cells]} of the metric's table."""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith(metric + ' (k-means'))
    rows = {}
    for line in lines[start + 1:]:
        if not line.strip() or line.startswith('*'):
            break
        cells = line.split()
        rows[cells[0]] = cells[1:]
    return rows


def cells_lines(text):
    """{dataset: line} of the cells / k block at the end."""
    return {l.split()[0]: l for l in text.splitlines()[-6:]}


def warnings_before_tables(text):
    lines = text.splitlines()
    first_table = next(i for i, l in enumerate(lines) if l.startswith('NMI (k-means'))
    return [l for l in lines[:first_table] if l.startswith('WARNING')]


def test_all_evaluated_checkpoints_in_order_with_deltas(farm):
    with_test_sets(farm)
    text = run_report(farm)
    assert text.splitlines()[0] == (
        f'run {RUN} (cohort hst_corpus_110m): precomputed_split '
        'hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_16_8704_'
        'precomputed_split_train_sub1pct.pkl, epochs 200, warmup 20, batch_size 288, '
        'lr 6.0e-05, ema [0.995, 1.0]')
    nmi = table(text, 'NMI')
    assert nmi['dataset'] == ['A', 'B', 'ep9', 'ep49', 'ep59', 'ep59-B', 'ep59-A']
    assert nmi['xhs49'] == ['0.4486', '0.4386', '0.3000', '0.4000', '0.4100',
                            '-0.0286', '-0.0386']
    mean_a = sum(A_NMI.values()) / 6
    assert nmi['mean'][0] == f'{mean_a:.4f}'
    assert nmi['mean'][1] == f'{mean_a - .01:.4f}'
    assert nmi['mean'][5] == f'{.41 - (mean_a - .01):+.4f}'
    assert nmi['mean'][6] == f'{.41 - mean_a:+.4f}'
    ari = table(text, 'ARI')
    assert ari['chr78'] == ['0.3000', '0.2900', '0.1500', '0.2000', '0.2050',
                            '-0.0850', '-0.0950']
    assert 'mean*' not in text and 'no k-means' not in text and 'note:' not in text
    assert 'WARNING' not in text
    assert not [l for l in text.splitlines() if l.endswith(' <-')]


def test_other_embedding_is_ignored(farm):
    run = farm / 'hst_corpus_110m' / RUN
    # the cell embedding of a neighbourhood-scored dataset: not the score,
    # and an epoch that only has such files is not an evaluated checkpoint
    write_score(run, 59, 'xhs49-1b_1p', .99, .99, emb='cell')
    write_score(run, 99, 'xhs49-1b_1p', .99, .99, emb='cell')
    nmi = table(run_report(farm), 'NMI')
    assert nmi['dataset'][:5] == ['A', 'B', 'ep9', 'ep49', 'ep59']
    assert 'ep99' not in nmi['dataset']
    assert nmi['xhs49'][4] == '0.4100'


def test_missing_dataset_gives_starred_mean_over_the_others(farm):
    run = farm / 'hst_corpus_110m' / RUN
    for f in run.glob('ep59_xhb1002-75b_3p_*'):
        f.unlink()
    text = run_report(farm)
    nmi = table(text, 'NMI')
    assert nmi['xhb1002'][4] == '-' and nmi['xhb1002'][5] == '-'
    five = [d for d in DATASETS if d != 'xhb1002-75b_3p']
    mean_a5 = sum(A_NMI[d] for d in five) / 5
    assert 'mean' not in nmi and nmi['mean*'][0] == f'{mean_a5:.4f}'
    assert nmi['mean*'][4] == '0.4100'
    assert ('* mean over xhs49 xhs1000 xhk1007 chl59 chr78 (the datasets with a value '
            'in every column that has results)') in text


def test_b_missing(farm):
    b = farm / 'hst_corpus_110m' / f'{REF}_rescore_newtok'
    for f in b.iterdir():
        f.unlink()
    b.rmdir()
    text = run_report(farm)
    assert f'missing folder B: {b}' in text
    nmi = table(text, 'NMI')
    assert nmi['dataset'] == ['A', 'B', 'ep9', 'ep49', 'ep59', 'ep59-A']
    assert nmi['xhs49'][1] == '-'
    # B has no results, so it does not shrink the mean
    assert nmi['mean'][0] == f'{sum(A_NMI.values()) / 6:.4f}' and nmi['mean'][1] == '-'
    # the run checkpoints agree with each other: no warning
    assert 'WARNING' not in text
    assert all(l.endswith(' (no B score)') for l in cells_lines(text).values())


def test_b_without_results(farm):
    b = farm / 'hst_corpus_110m' / f'{REF}_rescore_newtok'
    for f in b.iterdir():
        f.unlink()
    text = run_report(farm)
    assert 'no k-means results in B for ep2' in text
    assert table(text, 'NMI')['dataset'][-1] == 'ep59-A'


def test_no_run_results(farm):
    run = farm / 'hst_corpus_110m' / RUN
    for f in run.glob('ep*'):
        f.unlink()
    text = run_report(farm)
    assert f'no k-means results of {RUN} yet' in text
    nmi = table(text, 'NMI')
    assert nmi['dataset'] == ['A', 'B']
    assert nmi['mean'] == [f'{sum(A_NMI.values()) / 6:.4f}',
                           f'{sum(A_NMI.values()) / 6 - .01:.4f}']
    assert 'B-B' not in text


def test_explicit_epochs(farm):
    text = run_report(farm, epochs=['59', '49'])
    assert table(text, 'NMI')['dataset'] == ['A', 'B', 'ep49', 'ep59', 'ep59-B', 'ep59-A']
    text = run_report(farm, epochs=['49', '69'])
    # ep69 has no results: the deltas are of ep49, the last one with results
    assert table(text, 'NMI')['dataset'] == ['A', 'B', 'ep49', 'ep69', 'ep49-B', 'ep49-A']
    text = run_report(farm, epochs=['69'])
    assert f'no k-means results of {RUN} for ep69' in text


def test_main_parses_epoch_forms(farm, capsys):
    ckr.main(['--run', RUN, '--artifacts', str(farm), '--epochs', 'ep59', '9,49'])
    nmi = table(capsys.readouterr().out, 'NMI')
    assert nmi['dataset'][2:5] == ['ep9', 'ep49', 'ep59']
    ckr.main(['--run', RUN, '--artifacts', str(farm), '--epochs', '49 59'])
    assert table(capsys.readouterr().out, 'NMI')['dataset'][2:4] == ['ep49', 'ep59']
    for bad in (['--epochs', 'latest'], ['--run_suffix', 'genes'],
                ['--reference_epoch', 'x']):
        with pytest.raises(SystemExit):
            ckr.main(['--run', RUN, '--artifacts', str(farm)] + bad)


def test_flags_other_cells_or_k(farm):
    run = farm / 'hst_corpus_110m' / RUN
    write_score(run, 59, 'chr78-11b_1p', .3, .1, k=20)
    for f in run.glob('ep59_chr78-11b_1p_*_k21_*'):
        f.unlink()
    write_score(run, 49, 'chl59-8b_1p', .3, .1, n=N['chl59-8b_1p'] - 7)
    text = run_report(farm)
    lines = cells_lines(text)
    assert lines['chr78'].endswith(' <-') and '/ k 21 | 21 | 21 | 21 | 20 <-' in lines['chr78']
    assert lines['chl59'].endswith(' <-') and '50,000 | 50,000 | 50,000 | 49,993 | 50,000' \
        in lines['chl59']
    assert not lines['xhs49'].endswith('<-')
    assert warnings_before_tables(text) == [
        'WARNING: not like-for-like with B: 49,993 vs 50,000 cells, for chl59 in ep49',
        'WARNING: not like-for-like with B: k 20 vs 21, for chr78 in ep59',
        'WARNING: those scores, their -B deltas and the means that include them are '
        'not like-for-like (cells / k at the end)']


def test_training_genes_of_the_run_are_flagged(farm):
    """TRAINING_GENES=auto with a run's training_genes.json: default output
    names, but the model was given fewer genes than B."""
    with_test_sets(farm, run_genes=LIST_SHA)
    text = run_report(farm)
    assert warnings_before_tables(text)[0] == (
        'WARNING: not like-for-like with B: genes: training-gene list abcdef12 vs all '
        'genes, for xhs49 xhs1000 xhk1007 xhb1002 chl59 chr78 in ep9 ep49 ep59')
    assert all(l.endswith(' <-') for l in cells_lines(text).values())
    # the numbers are still printed
    assert table(text, 'NMI')['xhs49'][4] == '0.4100'


def test_other_cells_and_corpus_are_flagged(farm):
    with_test_sets(farm)
    run = farm / 'hst_corpus_110m' / RUN
    (run / 'ep59_chl59-8b_1p_test_set.json').write_text(
        json.dumps(make_test_set('chl59-8b_1p', cells='other')))
    (run / 'ep49_xhs49-1b_1p_test_set.json').write_text(
        json.dumps(make_test_set('xhs49-1b_1p', corpus='/x/hst_corpus_110m_knn_10.dataset/')))
    found = warnings_before_tables(run_report(farm))
    assert 'WARNING: not like-for-like with B: other cells (cell_ids_sha256), for chl59 ' \
           'in ep59' in found
    assert ('WARNING: not like-for-like with B: corpus: hst_corpus_110m_knn_10.dataset vs '
            'hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_16_8704.dataset, '
            'for xhs49 in ep49') in found


def test_checks_without_records_are_skipped(farm):
    with_test_sets(farm, run_genes=LIST_SHA)
    b = farm / 'hst_corpus_110m' / f'{REF}_rescore_newtok'
    for f in b.glob('*_test_set.json'):
        f.unlink()
    # B's genes are unknown: not compared
    assert 'WARNING' not in run_report(farm)


def test_training_genes_json_without_records(farm):
    run = farm / 'hst_corpus_110m' / RUN
    (run / 'training_genes.json').write_text('{}')
    text = run_report(farm)
    assert ('note: the run folder has a training_genes.json, but no test-set record says '
            'which genes its evaluations used (B used all genes)') in text
    with_test_sets(farm, run_genes=LIST_SHA)
    text = run_report(farm)
    assert 'training_genes.json' not in text and 'genes: training-gene list' in text


def test_no_b_score_compares_run_checkpoints(farm):
    b = farm / 'hst_corpus_110m' / f'{REF}_rescore_newtok'
    for f in b.glob('ep2_xhb1002-75b_3p_*'):
        f.unlink()
    run = farm / 'hst_corpus_110m' / RUN
    write_score(run, 59, 'xhb1002-75b_3p', .3, .1, n=39000)
    text = run_report(farm)
    lines = cells_lines(text)
    assert lines['xhb1002'].endswith(' <- (no B score)')
    assert warnings_before_tables(text) == [
        'WARNING: no B score, and the run checkpoints differ from the first one: 39,000 '
        'vs 40,000 cells, for xhb1002 in ep59']
    assert not lines['xhs49'].endswith(')')


def test_record_without_metrics_and_bad_values(farm):
    run = farm / 'hst_corpus_110m' / RUN
    for f in run.glob('ep59_chl59-8b_1p_*_metrics.csv'):
        f.unlink()
    for f in run.glob('ep49_xhs49-1b_1p_*_metrics.csv'):
        f.write_text('metric,value\nNMI,\nARI,nan\n')
    text = run_report(farm)
    nmi = table(text, 'NMI')
    assert nmi['chl59'][4] == '-' and nmi['xhs49'][3] == '-'
    lines = cells_lines(text)
    assert 'cells 50,000 | 50,000 | 50,000 | 50,000 | -' in lines['chl59']
    assert 'cells 10,000 | 10,000 | 10,000 | - | 10,000' in lines['xhs49']
    assert 'WARNING' not in text


def test_reference_epoch_label(farm):
    assert 'released TERRA-96M ep2 on' in run_report(farm, reference_epoch='ep2')


def test_suffixed_outputs(farm):
    run = farm / 'hst_corpus_110m' / RUN
    for f in run.glob('ep*'):
        f.unlink()
    for e in (49, 69):
        write_all(run, e, .5, .25, suffix='_allgenes')
    text = run_report(farm)
    assert f'no k-means results of {RUN} under these output names' in text
    assert ('note: the run also has k-means results named <dataset>_allgenes for ep49 '
            'ep69: show them with --run_suffix _allgenes') in text
    text = run_report(farm, suffix='allgenes')
    assert 'run columns: the outputs named <dataset>_allgenes' in text
    assert table(text, 'NMI')['dataset'] == ['A', 'B', 'ep49', 'ep69', 'ep69-B', 'ep69-A']
    assert 'note:' not in text
    write_all(run, 9, .3, .15)
    assert ('note: the run also has k-means results with the default names for ep9: '
            'show them without --run_suffix') in run_report(farm, suffix='_allgenes')


def test_mid_epoch_checkpoints_sort_before_their_epoch(farm):
    run = farm / 'hst_corpus_110m' / RUN
    for e in ('0_3', '0', '1_1', '10', '0_1'):
        write_all(run, e, .2, .1)
    nmi = table(run_report(farm), 'NMI')
    assert nmi['dataset'][2:10] == ['ep0_1', 'ep0_3', 'ep0', 'ep1_1', 'ep9', 'ep10',
                                    'ep49', 'ep59']


def test_metrics_without_record(farm):
    run = farm / 'hst_corpus_110m' / RUN
    write_score(run, 69, 'xhs49-1b_1p', .5, .25, record=False)
    text = run_report(farm)
    nmi = table(text, 'NMI')
    assert nmi['dataset'][5] == 'ep69' and nmi['xhs49'][5] == '0.5000'
    assert cells_lines(text)['xhs49'] == (
        'xhs49     cells 10,000 | 10,000 | 10,000 | 10,000 | 10,000 | ? '
        '/ k 8 | 8 | 8 | 8 | 8 | 8')


def test_run_lookup(farm, monkeypatch, capsys):
    nested = farm / 'corpus0p1_ablation' / 'runs' / 'base_s1000'
    write_all(nested, 299, .2, .1)
    assert ckr.find_run('base_s1000', str(farm)) == str(nested)
    assert 'cohort corpus0p1_ablation/runs' in run_report(farm, run='base_s1000')
    path = str(farm / 'hst_corpus_110m' / RUN)
    assert ckr.find_run(path + '/', str(farm)) == path
    assert ckr.find_run(RUN + '/', str(farm)) == path
    # a relative path, from the cohort folder
    monkeypatch.chdir(farm / 'hst_corpus_110m')
    for run in ('./' + RUN, RUN + '/', RUN):
        ckr.main(['--run', run, '--artifacts', str(farm)])
        out = capsys.readouterr().out
        assert out.startswith(f'run {RUN} (cohort hst_corpus_110m):')
    (farm / 'other_cohort' / RUN).mkdir(parents=True)
    with pytest.raises(SystemExit, match='found 2'):
        ckr.find_run(RUN, str(farm))
    with pytest.raises(SystemExit, match='found 0'):
        ckr.find_run('nope', str(farm))


def test_params_header_forms(tmp_path):
    p = tmp_path / 'params.yaml'
    p.write_text("data:\n  batch_size: 224  # CHANGED\n  precomputed_split: '/x/y/z_train.pkl'\n"
                 "optimization:\n  ema: [0.9995, 1.0]\n  lr: \"6.0e-05\"\n  start_lr: 1.0e-06\n")
    v = ckr.params_values(str(p))
    assert v == {'precomputed_split': 'z_train.pkl', 'epochs': '?', 'warmup': '?',
                 'batch_size': '224', 'lr': '6.0e-05', 'ema': '[0.9995, 1.0]'}
    assert set(ckr.params_values(str(tmp_path / 'none.yaml')).values()) == {'?'}


def test_runs_from_stdin_as_on_the_farm(farm):
    """git show <commit>:<path> | python -I - --run <id>: no __file__,
    standard library only."""
    proc = subprocess.run(
        [sys.executable, '-I', '-', '--run', RUN, '--artifacts', str(farm)],
        input=SCRIPT.read_text(), capture_output=True, text=True, check=True)
    assert table(proc.stdout, 'ARI')['dataset'][-2:] == ['ep59-B', 'ep59-A']
    proc = subprocess.run([sys.executable, '-I', '-', '--run', 'nope', '--artifacts',
                           str(farm)], input=SCRIPT.read_text(), capture_output=True,
                          text=True)
    assert proc.returncode == 1 and 'found 0' in proc.stderr
