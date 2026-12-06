"""
Tests of analysis/inference/kmeans_row_order.py (the row-order noise of the
k-means scores, from cached embeddings) and its job script, on synthetic
cached h5ad files:

- the 'stored' order gives the NMI / ARI of the evaluation's own k-means
  (eval_utils.kmeans_clusters on the h5ad as test_model_checkpoint.py
  clusters it); the other orders are the cell-id order and the seeded
  permutations, summarized by their mean and sd; the h5ad files are only
  read;
- two folders: the cell-id overlap, and the same cells in the same orders
  give the same scores when the embeddings are equal (differences 0); on
  order-sensitive data, 'stored' is the evaluation's order and each
  difference is B - A; the cell and neighbourhood embeddings of the shared
  cells are compared row by row;
- the dataset table is test_model_checkpoint.py's (embedding and labels of
  each dataset block);
- the .lsf (farm22) runs the script per dataset.

  local:   python -m pytest analysis/checks/test_kmeans_row_order.py -q
"""

import ast
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ad = pytest.importorskip('anndata')
pytest.importorskip('sklearn')
pytest.importorskip('h5py')

REPO = Path(__file__).resolve().parents[2]
INFERENCE = REPO / 'analysis' / 'inference'
SCRIPT = INFERENCE / 'kmeans_row_order.py'
LSF = INFERENCE / 'kmeans_row_order.lsf'


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


kro = _load('kmeans_row_order', SCRIPT)
eval_utils = sys.modules['eval_utils']
DATASET = 'xhs49-1b_1p'
KEY = 'neighborhood_emb_layer_2'


def _cells(n=240, k=4, d=8, seed=0):
    """Overlapping blobs: cell ids, labels and embeddings."""
    rng = np.random.default_rng(seed)
    truth = np.arange(n) % k
    centres = rng.normal(scale=2.0, size=(k, d))
    X = (centres[truth] + rng.normal(size=(n, d))).astype(np.float32)
    ids = np.array([f'49_batch0_c{i}' for i in range(n)])
    return ids, np.array(list('abcd'))[truth], X


def _write(folder, ids, labels, X, order, cell=None):
    """A run folder with params.yaml (enc_depth 2) and the cached h5ad of
    the cells in `order`, as test_model_checkpoint.py leaves it (the cell
    embedding: `cell`, by default X reversed; False: none)."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'params.yaml').write_text('meta:\n  enc_depth: 2\n')
    obsm = {KEY: X[order], 'neighborhood_emb_layer_1': X[order] * 0}
    if cell is not False:
        cell = X[:, ::-1] if cell is None else cell
        obsm['cell_emb_layer_2'] = np.ascontiguousarray(cell[order])
    adata = ad.AnnData(
        obs=pd.DataFrame({'niche_name': pd.Categorical(labels[order]),
                          'batch': '0'}, index=ids[order]),
        obsm=obsm)
    path = folder / f'adata_ep2_{DATASET}.h5ad'
    adata.write_h5ad(path)
    return path


def _run(*argv):
    kro.run(kro.parse_args([*argv, '--datasets', DATASET,
                            '--permutations', '3', '--kmeans_n_init', '2']))


def _evaluation_scores(path):
    """NMI / ARI of the evaluation's k-means on the h5ad as stored."""
    from sklearn.metrics.cluster import (adjusted_rand_score,
                                         normalized_mutual_info_score)
    adata = ad.read_h5ad(path)
    key, _ = eval_utils.kmeans_clusters(adata, 'neighborhood', KEY,
                                        'niche_name', n_init=2,
                                        random_state=0, n_threads=2)
    return (normalized_mutual_info_score(adata.obs['niche_name'],
                                         adata.obs[key],
                                         average_method='arithmetic'),
            adjusted_rand_score(adata.obs['niche_name'], adata.obs[key]))


def _state(path):
    return hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns


def test_one_folder(tmp_path):
    ids, labels, X = _cells()
    order = np.random.default_rng(5).permutation(len(ids))
    path = _write(tmp_path / 'run_a', ids, labels, X, order)
    before = _state(path)
    _run('--folders', str(tmp_path / 'run_a'))
    assert _state(path) == before   # only read
    stem = tmp_path / 'run_a' / f'ep2_{DATASET}_neighborhood_emb_kmeans_row_orders'
    record = json.loads(Path(f'{stem}.json').read_text())
    table = pd.read_csv(f'{stem}.csv')
    assert record['format'] == 'terra_kmeans_row_orders_v1'
    assert (record['use_rep'], record['obs_col']) == (KEY, 'niche_name')
    assert table['order'].tolist() == ['stored', 'cell_id', 'perm0', 'perm1',
                                       'perm2']
    assert set(table['n_cells']) == {len(ids)} and set(table['k']) == {4}
    rows = {r['order']: r for r in record['rows']}
    # 'stored' is the evaluation's own clustering
    assert (rows['stored']['nmi'], rows['stored']['ari']) == \
        _evaluation_scores(path)
    perms = [rows[f'perm{i}']['nmi'] for i in range(3)]
    assert record['summary']['nmi']['mean'] == pytest.approx(np.mean(perms))
    assert record['summary']['nmi']['sd'] == pytest.approx(
        np.std(perms, ddof=1))
    # The permutations and the cell-id order do not depend on the stored
    # order: the same cells stored in another order give the same scores
    _write(tmp_path / 'run_b', ids, labels, X, np.arange(len(ids)))
    _run('--folders', str(tmp_path / 'run_b'))
    other = json.loads(Path(str(stem).replace('run_a', 'run_b')
                            + '.json').read_text())
    for row in other['rows'][1:]:
        assert (row['nmi'], row['ari']) == (rows[row['order']]['nmi'],
                                            rows[row['order']]['ari'])


def test_two_folders(tmp_path):
    ids, labels, X = _cells()
    # A: every cell; B: 200 of them and 20 others, in another order, with
    # other embeddings for the extra cells and one label changed
    a = _write(tmp_path / 'run_a', ids, labels, X, np.arange(len(ids)))
    ids_b = np.concatenate([ids[:200], [f'49_batch0_x{i}' for i in range(20)]])
    labels_b = np.concatenate([labels[:200], labels[:20]])
    labels_b[0] = 'd' if labels_b[0] != 'd' else 'a'
    X_b = np.concatenate([X[:200], X[:20] + 1]).astype(np.float32)
    order_b = np.random.default_rng(3).permutation(len(ids_b))
    b = _write(tmp_path / 'run_b', ids_b, labels_b, X_b, order_b)
    states = [_state(a), _state(b)]
    out = tmp_path / 'out'
    out.mkdir()
    _run('--folders', str(tmp_path / 'run_a'), str(tmp_path / 'run_b'),
         '--output_folder_path', str(out))
    assert [_state(a), _state(b)] == states
    assert not list((tmp_path / 'run_a').glob('*row_orders*'))
    name = f'ep2_{DATASET}_neighborhood_emb_kmeans'
    assert (out / f'run_a_{name}_row_orders.json').is_file()
    assert (out / f'run_b_{name}_row_orders.json').is_file()
    record = json.loads((out / f'run_a_{name}_shared_run_b.json').read_text())
    assert record['overlap'] == {
        'n_cells': [240, 220], 'n_shared': 200, 'n_only': [40, 20],
        'n_shared_labels_differ': 1, 'shared_in_the_same_stored_order': False}
    rows = pd.DataFrame(record['rows'])
    assert set(rows['n_cells']) == {200}
    assert rows.groupby('folder')['order'].apply(list).to_dict() == {
        f: ['stored', 'cell_id', 'perm0', 'perm1', 'perm2']
        for f in ('run_a', 'run_b')}
    assert [d['order'] for d in record['summary']['difference_rows']] == \
        ['stored', 'cell_id', 'perm0', 'perm1', 'perm2']
    assert set(record['summary']) == {'run_a', 'run_b', 'difference',
                                      'difference_rows'}


def test_identical_folders_differ_only_in_stored_order(tmp_path):
    ids, labels, X = _cells(seed=1)
    _write(tmp_path / 'run_a', ids, labels, X, np.arange(len(ids)))
    _write(tmp_path / 'run_b', ids, labels, X,
           np.random.default_rng(2).permutation(len(ids)))
    _run('--folders', str(tmp_path / 'run_a'), str(tmp_path / 'run_b'))
    record = json.loads((tmp_path / 'run_a' / (
        f'ep2_{DATASET}_neighborhood_emb_kmeans_shared_run_b.json'))
        .read_text())
    for row in record['summary']['difference_rows']:
        if row['order'] != 'stored':
            assert (row['nmi'], row['ari']) == (0.0, 0.0), row
    assert record['summary']['difference']['nmi'] == {
        'mean': 0.0, 'sd': 0.0, 'min': 0.0, 'max': 0.0}


def _overlapping(n=2000, k=4, d=8, seed=3, scale=0.6):
    """Strongly overlapping blobs, on which k-means depends on the row order
    (on _cells' well separated blobs every order gives the same clusters,
    so the order handling would go untested)."""
    rng = np.random.default_rng(seed)
    truth = np.arange(n) % k
    centres = rng.normal(scale=scale, size=(k, d))
    X = (centres[truth] + rng.normal(size=(n, d))).astype(np.float32)
    ids = np.array([f'49_batch0_c{i:05d}' for i in range(n)])
    return ids, np.array(list('abcd'))[truth], X


def test_orders_matter(tmp_path):
    """On an order-sensitive toy: 'stored' is the evaluation's own k-means
    (not the cell-id order), the orders give different scores, and the
    summary is the mean and sample sd of the permutations."""
    ids, labels, X = _overlapping()
    order = np.random.default_rng(5).permutation(len(ids))
    path = _write(tmp_path / 'run_a', ids, labels, X, order)
    _run('--folders', str(tmp_path / 'run_a'))
    record = json.loads((tmp_path / 'run_a' / (
        f'ep2_{DATASET}_neighborhood_emb_kmeans_row_orders.json')).read_text())
    rows = {r['order']: r for r in record['rows']}
    assert (rows['stored']['nmi'], rows['stored']['ari']) == \
        _evaluation_scores(path)
    perms = [rows[f'perm{i}']['nmi'] for i in range(3)]
    # the toy is order sensitive, else the assertions prove nothing
    assert len({rows['stored']['nmi'], rows['cell_id']['nmi'], *perms}) > 2
    assert record['summary']['nmi']['mean'] == pytest.approx(np.mean(perms))
    assert record['summary']['nmi']['sd'] == pytest.approx(
        np.std(perms, ddof=1))
    assert record['summary']['nmi']['sd'] > 0
    assert (record['summary']['nmi']['min'], record['summary']['nmi']['max']) \
        == (min(perms), max(perms))


def test_difference_is_b_minus_a(tmp_path):
    """Two folders with other embeddings of the same cells: each difference
    row is B - A in the same order, and the summary is that of the
    permutation rows."""
    ids, labels, X = _overlapping()
    _write(tmp_path / 'run_a', ids, labels, X, np.arange(len(ids)))
    noise = np.random.default_rng(9).normal(scale=0.3, size=X.shape)
    _write(tmp_path / 'run_b', ids, labels, (X + noise).astype(np.float32),
           np.random.default_rng(2).permutation(len(ids)))
    _run('--folders', str(tmp_path / 'run_a'), str(tmp_path / 'run_b'))
    record = json.loads((tmp_path / 'run_a' / (
        f'ep2_{DATASET}_neighborhood_emb_kmeans_shared_run_b.json'))
        .read_text())
    by = {(r['folder'], r['order']): r for r in record['rows']}
    diffs = {d['order']: d for d in record['summary']['difference_rows']}
    assert list(diffs) == ['stored', 'cell_id', 'perm0', 'perm1', 'perm2']
    for order, d in diffs.items():
        for metric in ('nmi', 'ari'):
            assert d[metric] == pytest.approx(
                by['run_b', order][metric] - by['run_a', order][metric])
    assert any(abs(d['nmi']) > 0 for d in diffs.values())
    perms = [diffs[f'perm{i}']['nmi'] for i in range(3)]
    assert record['summary']['difference']['nmi']['mean'] == pytest.approx(
        np.mean(perms))
    assert record['summary']['difference']['nmi']['sd'] == pytest.approx(
        np.std(perms, ddof=1))


def test_embedding_agreement(tmp_path):
    """Two folders of the same cells: the cell and the neighbourhood
    embeddings of the shared cells are compared row by row in the same
    (cell-id) order, whatever the stored orders; an embedding missing in a
    file is reported as such."""
    ids, labels, X = _cells(seed=4)
    cell = np.random.default_rng(6).normal(size=X.shape).astype(np.float32)
    _write(tmp_path / 'run_a', ids, labels, X, np.arange(len(ids)), cell=cell)
    # B: the same cell embedding, another neighbourhood embedding, other
    # stored order, and 10 cells fewer
    noise = np.random.default_rng(7).normal(scale=0.5, size=X.shape)
    keep = np.random.default_rng(8).permutation(len(ids))[:-10]
    _write(tmp_path / 'run_b', ids, labels, (X + noise).astype(np.float32),
           keep, cell=cell)
    _run('--folders', str(tmp_path / 'run_a'), str(tmp_path / 'run_b'))
    record = json.loads((tmp_path / 'run_a' / (
        f'ep2_{DATASET}_neighborhood_emb_kmeans_shared_run_b.json'))
        .read_text())
    same, other = record['embeddings']['cell'], record['embeddings'][
        'neighborhood']
    assert same['n_cells'] == other['n_cells'] == len(ids) - 10
    assert same['identical'] is True and same['max_abs_difference'] == 0.0
    assert same['cosine_min'] == pytest.approx(1.0)
    assert same['share_cosine_above_0.9999'] == 1.0
    assert other['identical'] is False and other['max_abs_difference'] > 0
    # the expected cosines of the shared cells, matched by cell id
    a, b = X[np.sort(keep)], (X + noise).astype(np.float32)[np.sort(keep)]
    cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    assert other['cosine_median'] == pytest.approx(np.median(cos), rel=1e-6)
    assert other['cosine_min'] == pytest.approx(cos.min(), rel=1e-6)
    # an embedding that one file lacks
    _write(tmp_path / 'run_c', ids, labels, X, np.arange(len(ids)),
           cell=False)
    _run('--folders', str(tmp_path / 'run_a'), str(tmp_path / 'run_c'))
    record = json.loads((tmp_path / 'run_a' / (
        f'ep2_{DATASET}_neighborhood_emb_kmeans_shared_run_c.json'))
        .read_text())
    assert record['embeddings']['cell'] is None
    assert record['embeddings']['neighborhood']['identical'] is True


def test_no_shared_cells(tmp_path):
    ids, labels, X = _cells()
    _write(tmp_path / 'run_a', ids, labels, X, np.arange(len(ids)))
    _write(tmp_path / 'run_b', np.char.add('other_', ids), labels, X,
           np.arange(len(ids)))
    with pytest.raises(SystemExit, match='the two folders share no cell id'):
        _run('--folders', str(tmp_path / 'run_a'), str(tmp_path / 'run_b'))


def test_missing_and_options(tmp_path):
    with pytest.raises(SystemExit, match='no adata_ep2_xhs49-1b_1p.h5ad'):
        _run('--folders', str(tmp_path))
    with pytest.raises(SystemExit):
        kro.parse_args(['--folders', 'a', 'b', 'c'])
    with pytest.raises(SystemExit):
        kro.parse_args(['--folders', 'a', '--kmeans_threads', '0'])


def test_dataset_table_is_the_script_one():
    """CLUSTERED is test_model_checkpoint.py's: in each dataset block, the
    embedding (emb_keys) and labels (obs_col) of compute_latent_clusters."""
    tree = ast.parse((INFERENCE / 'test_model_checkpoint.py').read_text())
    main = next(n for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == 'main')
    found = {}
    for block in main.body:
        if not (isinstance(block, ast.If)
                and ast.unparse(block.test).startswith('args.include_')):
            continue
        # The ablation evaluation set (xhs1022) clusters with score_niches,
        # not compute_latent_clusters
        if ast.unparse(block.test) == 'args.include_xhs1022':
            continue
        names, call = {}, None
        for stmt in block.body:
            if isinstance(stmt, ast.Assign) and isinstance(
                    stmt.targets[0], ast.Name):
                value = stmt.value
                if isinstance(value, ast.BinOp):   # name + suffix
                    value = value.left
                if isinstance(value, ast.Constant):
                    names[stmt.targets[0].id] = value.value
                if (isinstance(value, ast.Call)
                        and ast.unparse(value.func) == 'compute_latent_clusters'):
                    call = value
        keywords = {k.arg: k.value for k in call.keywords}
        emb = ast.literal_eval(keywords['emb_keys'])
        found[names['dataset_name']] = (emb[0],
                                        names[keywords['obs_col'].id])
    assert found == kro.CLUSTERED


def test_lsf(tmp_path):
    """The job script runs the script for its array index's dataset."""
    subprocess.run(['bash', '-n', str(LSF)], check=True)
    text = LSF.read_text()
    for line in ('#BSUB -G team361', '#BSUB -q normal',
                 '#BSUB -J kmeans_row_order[1-6]',
                 'mkdir -p ../../logs/inference/kmeans_row_order'):
        assert line in text
    ids, labels, X = _cells()
    _write(tmp_path / 'toy' / 'run_a', ids, labels, X, np.arange(len(ids)))
    venv = tmp_path / 'venv'
    (venv / 'bin').mkdir(parents=True)
    (venv / 'bin' / 'activate').write_text(
        f'export PATH="{Path(sys.executable).parent}:$PATH"\n')
    env = {k: v for k, v in os.environ.items() if not k.startswith('LSB_')}
    env.update(LSB_JOBINDEX='1', FOLDERS='run_a', COHORT_NAME='toy',
               ARTIFACTS=str(tmp_path), VENV=str(venv), PERMUTATIONS='1',
               OUTPUT_FOLDER=str(tmp_path))

    def run(**settings):
        return subprocess.run(['bash', str(LSF)], cwd=INFERENCE,
                              env=dict(env, **settings), capture_output=True,
                              text=True, timeout=600)

    result = run()
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr
    assert (tmp_path / f'run_a_ep2_{DATASET}_neighborhood_emb_kmeans_'
            'row_orders.csv').is_file()
    result = run(LSB_JOBINDEX='2')   # xhs1000: not cached
    assert result.returncode != 0
    assert 'no adata_ep2_xhs1000-39b_1p.h5ad' in result.stderr
    assert run(LSB_JOBINDEX='7').returncode == 1
    assert run(FOLDERS='').returncode == 2


def test_python_310_grammar():
    for path in (SCRIPT, Path(__file__)):
        ast.parse(path.read_text(), filename=str(path), feature_version=(3, 10))
