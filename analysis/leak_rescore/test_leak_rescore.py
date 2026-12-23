"""Tests of the skin niche-kNN re-score scripts on small mock inputs (pytest; farm venv)."""
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_skin_knn as C  # noqa: E402
import embed_skin_cohort as E  # noqa: E402
import skin_niche_knn as K  # noqa: E402


def np_knn(features_train, labels_train, features_test, labels_test, k=20, batch_size=None):
    """Cosine top-k with a first-seen majority vote, like terra.evaluation.knn_classifier."""
    a = features_train / np.linalg.norm(features_train, axis=1, keepdims=True)
    b = features_test / np.linalg.norm(features_test, axis=1, keepdims=True)
    sim = b @ a.T
    idx = np.argsort(-sim, axis=1, kind='stable')[:, :k]
    nl = labels_train[idx]
    return np.array([Counter(r.tolist()).most_common(1)[0][0] for r in nl])


def _ids(section, n, start=0):
    return [f'{section}_{i}' for i in range(start, start + n)]


def make_task(tmp, rng, n_classes=3, dim=8):
    """One outer fold: train sections 1000_batch1/2, test 1022_batch0 (S8, S5) and 1000_batch3."""
    task, lab = tmp / 'task', tmp / 'labels'
    names = np.array([f'niche{j}' for j in range(n_classes)], dtype=object)
    centers = rng.normal(size=(n_classes, dim)) * 3
    tr_ids = _ids('1000_batch1', 60) + _ids('1000_batch2', 60)
    te_ids = _ids('1022_batch0', 30) + _ids('1000_batch3', 30)
    all_ids = tr_ids + te_ids + _ids('1000_batch9', 5)          # emb rows also for cells in no fold
    y_all = rng.integers(0, n_classes, size=len(all_ids))
    emb = centers[y_all] + rng.normal(size=(len(all_ids), dim))
    perm = rng.permutation(len(all_ids))                       # embedding rows in another order
    emb_ids = np.array(all_ids, dtype=object)[perm]
    emb = emb[perm].astype(np.float32)
    y_of = dict(zip(all_ids, y_all))
    fd = task / 'outer-fold_1'
    (fd / 'inner-fold_1').mkdir(parents=True)
    (lab / 'outer-fold_1').mkdir(parents=True)
    np.save(fd / 'train_cell_ids.npy', np.array(tr_ids, dtype=object))
    np.save(fd / 'test_cell_ids.npy', np.array(te_ids, dtype=object))
    np.save(fd / 'train_labels.npy', names[[y_of[c] for c in tr_ids]])
    np.save(fd / 'test_labels.npy', names[[y_of[c] for c in te_ids]])
    np.save(fd / 'inner-fold_1' / 'train_cell_ids.npy', np.array(_ids('1000_batch1', 60), dtype=object))
    np.save(fd / 'inner-fold_1' / 'val_cell_ids.npy', np.array(_ids('1000_batch2', 60), dtype=object))
    np.save(lab / 'outer-fold_1' / 'label_mapping.npy', names)
    np.save(lab / 'outer-fold_1' / 'train_labels.npy', np.array([y_of[c] for c in tr_ids], dtype=np.int64))
    np.save(lab / 'outer-fold_1' / 'test_labels.npy', np.array([y_of[c] for c in te_ids], dtype=np.int64))
    pos = {c: j for j, c in enumerate(emb_ids)}
    np.save(lab / 'outer-fold_1' / 'train_features.npy', emb[[pos[c] for c in tr_ids]])
    np.save(lab / 'outer-fold_1' / 'test_features.npy', emb[[pos[c] for c in te_ids]])
    return task, lab, emb, emb_ids


def test_sections_encode_choose_k():
    assert K.sections_of(['1022_batch17_5', '75_batch0_0']).tolist() == ['1022_batch17', '75_batch0']
    with pytest.raises(ValueError):
        K.sections_of(['cell_5'])
    assert K.encode(['b', 'a', 'b'], ['a', 'b']).tolist() == [1, 0, 1]
    with pytest.raises(ValueError):
        K.encode(['c'], ['a', 'b'])
    assert K.choose_k({4: 0.7, 8: 0.8, 12: 0.8, 16: 0.6}) == 8      # first maximum
    assert set(K.S5) < set(K.S8) and len(K.S8) == 8


def test_run_fold_outputs_and_reference(tmp_path):
    rng = np.random.default_rng(0)
    task, lab, emb, emb_ids = make_task(tmp_path, rng)
    pos = {c: j for j, c in enumerate(emb_ids)}
    out = tmp_path / 'out'
    res = K.run_fold(1, task, lab, emb, pos, [4, 8, 12], None, out, None, False, np_knn)
    od = out / 'outer-fold_1'
    z = np.load(od / 'test_predictions.npz')
    assert z['cell_id'].tolist() == _ids('1022_batch0', 30) + _ids('1000_batch3', 30)
    assert res['groups']['S8']['n'] == 30 and res['groups']['S5']['n'] == 30
    assert res['groups']['other']['n'] == 30 and res['groups']['all']['n'] == 60
    assert (od / f"test_cls_report_k={res['k']}.csv").is_file()
    assert (od / 'cv_results_outer_fold_1.csv').is_file()
    # the chosen k is the first best on the validation set
    accs = {k: res['inner'][0][f'k_{k}_val_acc'] for k in (4, 8, 12)}
    assert res['k'] == max(accs, key=accs.get)
    # accuracy of the 'all' group equals the saved predictions
    assert abs(res['groups']['all']['accuracy'] - float((z['pred'] == z['label']).mean())) < 1e-12
    # a second run against the first as reference reproduces it exactly, features included
    for f in od.iterdir():
        if f.suffix == '.csv':
            (lab / 'outer-fold_1' / f.name).write_bytes(f.read_bytes())
    res2 = K.run_fold(1, task, lab, emb, pos, [4, 8, 12], None, tmp_path / 'out2', lab, True, np_knn)
    chk = res2['reference_check']
    assert chk['k'][0] == chk['k'][1] and chk['val_acc_max_abs_diff'] == 0.0
    assert chk['report']['max_abs_diff'] == 0.0 and chk['report']['same_rows']
    fc = res2['feature_check']
    assert fc['train_features.npy']['equal_rows'] == 120 and fc['test_features.npy']['equal_rows'] == 60


def test_run_fold_refuses_wrong_placed_labels(tmp_path):
    rng = np.random.default_rng(1)
    task, lab, emb, emb_ids = make_task(tmp_path, rng)
    y = np.load(lab / 'outer-fold_1' / 'test_labels.npy')
    y[0] = (y[0] + 1) % 3
    np.save(lab / 'outer-fold_1' / 'test_labels.npy', y)
    pos = {c: j for j, c in enumerate(emb_ids)}
    with pytest.raises(ValueError, match='encoded labels differ'):
        K.run_fold(1, task, lab, emb, pos, [4], None, tmp_path / 'o', None, False, np_knn)


def test_np_knn_matches_terra_knn():
    terra_knn = pytest.importorskip('terra.evaluation').knn_classifier
    rng = np.random.default_rng(2)
    Xtr = rng.normal(size=(300, 16)).astype(np.float32)
    ytr = rng.integers(0, 5, 300)
    Xte = rng.normal(size=(100, 16)).astype(np.float32)
    yte = rng.integers(0, 5, 100)
    for k in (4, 20):
        a = np.asarray(terra_knn(Xtr, ytr, Xte, yte, k=k, batch_size=None))
        b = np.asarray(terra_knn(Xtr, ytr, Xte, yte, k=k, batch_size=7))
        c = np_knn(Xtr, ytr, Xte, yte, k=k)
        assert (a == b).all() and (a == c).all()


def _mock_run(d, folds, tag):
    """A skin_niche_knn.py output folder with the given per-fold (sections, labels, preds)."""
    d.mkdir(parents=True)
    fl = []
    for i, (sec, y, p) in folds.items():
        od = d / f'outer-fold_{i}'
        od.mkdir()
        ids = np.array([f'{s}_{j}' for j, s in enumerate(sec)])
        np.savez_compressed(od / 'test_predictions.npz', cell_id=ids, section=np.array(sec),
                            label=np.array(y, np.int16), pred=np.array(p, np.int16),
                            label_mapping=np.array(['a', 'b']))
        y, p, sec = np.array(y), np.array(p), np.array(sec)
        in8 = np.isin(sec, K.S8)
        g = {'all': K.group_metrics(y, p, np.ones(len(y), bool)), 'S8': K.group_metrics(y, p, in8),
             'other': K.group_metrics(y, p, ~in8), 'S5': K.group_metrics(y, p, np.isin(sec, K.S5))}
        fl.append({'fold': i, 'k': 20, 'groups': g,
                   'sections': {s: K.group_metrics(y, p, sec == s) for s in sorted(set(sec.tolist()))}})
    with open(d / 'summary.json', 'w') as f:
        json.dump({'tag': tag, 'folds': fl, 'S8': list(K.S8), 'S5': list(K.S5),
                   'section_patient': {'1022_batch0': ['CE4'], '1000_batch3': ['CE4']}}, f)


def test_compare_diff_in_diff(tmp_path, capsys):
    sec = ['1022_batch0'] * 10 + ['1000_batch3'] * 10 + ['1000_batch4'] * 10
    y = [0] * 30
    pa = [0] * 10 + [0] * 8 + [1] * 2 + [0] * 9 + [1]          # A: S8 acc 1.0, others 0.8 / 0.9
    pb = [0] * 6 + [1] * 4 + [0] * 8 + [1] * 2 + [0] * 9 + [1]  # B: S8 acc 0.6, others the same
    _mock_run(tmp_path / 'a', {2: (sec, y, pa)}, 'released')
    _mock_run(tmp_path / 'b', {2: (sec, y, pb)}, 'retrain')
    assert C.main(['--a', str(tmp_path / 'a'), '--b', str(tmp_path / 'b'), '--n_perm', '200']) == 0
    r = json.load(open(tmp_path / 'b' / 'compare.json'))
    assert abs(r['diff_in_diff']['2']['acc'] - 0.4) < 1e-12
    assert r['paired_cells']['2']['S8'] == {'a_only': 4, 'b_only': 0, 'n': 10}
    assert r['same_patient']['CE4']['S8'][1] == pytest.approx(0.4)
    assert r['permutation']['observed_mean_d_acc_S8'] == pytest.approx(0.4)
    rows = {x['section']: x for x in r['sections']}
    assert rows['1022_batch0']['rank_d_acc'] == 1


def test_compare_refuses_different_cells(tmp_path):
    sec = ['1022_batch0'] * 4
    _mock_run(tmp_path / 'a', {2: (sec, [0, 1, 0, 1], [0, 1, 0, 1])}, 'a')
    _mock_run(tmp_path / 'b', {2: (sec, [0, 1, 1, 1], [0, 1, 0, 1])}, 'b')
    with pytest.raises(ValueError, match='label differ'):
        C.main(['--a', str(tmp_path / 'a'), '--b', str(tmp_path / 'b'), '--n_perm', '10'])


def test_reorder_to():
    assert E.reorder_to(['a', 'b', 'c'], ['c', 'a', 'b']) == [2, 0, 1]
    with pytest.raises(ValueError):
        E.reorder_to(['a', 'b'], ['a'])
    with pytest.raises(ValueError):
        E.reorder_to(['a', 'b'], ['a', 'x'])
    with pytest.raises(ValueError):
        E.reorder_to(['a', 'a'], ['a', 'a'])


def _write_emb(d, ids, cell, nbr):
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / 'terra_cell_ids.npy', np.array(ids, dtype=object))
    np.save(d / 'terra_cell_emb.npy', cell.astype(np.float32))
    np.save(d / 'terra_nbr_emb.npy', nbr.astype(np.float32))


def test_compare_outputs(tmp_path):
    rng = np.random.default_rng(3)
    ids = [f'1000_batch1_{i}' for i in range(10)]
    c, n = rng.normal(size=(10, 4)), rng.normal(size=(10, 4))
    _write_emb(tmp_path / 'ref', ids, c, n)
    _write_emb(tmp_path / 'same', ids, c, n + 1e-8)
    assert E.compare_outputs(tmp_path / 'same', tmp_path / 'ref', 1e-6)[0]
    _write_emb(tmp_path / 'off', ids, c, n + np.eye(10, 4) * 1e-3)
    assert not E.compare_outputs(tmp_path / 'off', tmp_path / 'ref', 1e-6)[0]
    _write_emb(tmp_path / 'part', ids[:4], c[:4], n[:4])               # a --limit run
    assert E.compare_outputs(tmp_path / 'part', tmp_path / 'ref', 1e-6)[0]
    _write_emb(tmp_path / 'perm', ids[::-1], c[::-1], n[::-1])
    assert not E.compare_outputs(tmp_path / 'perm', tmp_path / 'ref', 1e-6)[0]


def test_architecture_check_and_model_folder(tmp_path):
    torch = pytest.importorskip('torch')
    sd = {'module.w': torch.zeros(3, 4), 'module.b': torch.zeros(4)}
    torch.save({'target_encoder': sd, 'epoch': 2}, tmp_path / 'a.pt')
    torch.save({'target_encoder': {'w': torch.ones(3, 4), 'b': torch.ones(4)}, 'epoch': 0}, tmp_path / 'b.pt')
    torch.save({'target_encoder': {'w': torch.ones(3, 5), 'b': torch.ones(4)}}, tmp_path / 'c.pt')
    torch.save({'target_encoder': {'w': torch.ones(3, 4)}}, tmp_path / 'd.pt')
    r = E.check_same_architecture(tmp_path / 'b.pt', tmp_path / 'a.pt')
    assert r['n_tensors'] == 2 and r['n_parameters'] == 16
    for bad in ('c.pt', 'd.pt'):
        with pytest.raises(ValueError):
            E.check_same_architecture(tmp_path / bad, tmp_path / 'a.pt')
    ref = tmp_path / 'ref'
    ref.mkdir()
    for name in E.FOLDER_FILES:
        (ref / name).write_text(name)
    f = E.build_model_folder(tmp_path / 'out', tmp_path / 'b.pt', ref)
    assert os.path.realpath(f / 'model_checkpoint.pt') == os.path.realpath(tmp_path / 'b.pt')
    assert all((f / n).read_text() == n for n in E.FOLDER_FILES)
    f = E.build_model_folder(tmp_path / 'out', tmp_path / 'a.pt', ref)     # rebuilt: link replaced
    assert os.path.realpath(f / 'model_checkpoint.pt') == os.path.realpath(tmp_path / 'a.pt')


def test_embed_main_order_with_mock_embedding(tmp_path, monkeypatch):
    """main() reorders to --order_ids, writes am84's file names, and its compare passes on itself."""
    torch = pytest.importorskip('torch')
    datasets = pytest.importorskip('datasets')
    pytest.importorskip('terra.inference.embed')
    import terra.inference.embed as TE
    ids = [f'1000_batch1_{i}' for i in range(12)]
    rng = np.random.default_rng(4)
    ds = datasets.Dataset.from_dict({'cell_id': ids, 'gene_tokens': [[int(x)] for x in rng.integers(0, 9, 12)]})
    ds.save_to_disk(str(tmp_path / 'cohort.dataset'))
    order = ids[5:] + ids[:5]
    np.save(tmp_path / 'order.npy', np.array(order, dtype=object))
    sd = {'w': torch.zeros(2, 2)}
    ref = tmp_path / 'ref_folder'
    ref.mkdir()
    for name in E.FOLDER_FILES:
        (ref / name).write_text(name)
    torch.save({'target_encoder': sd, 'epoch': 2}, ref / 'model_checkpoint.pt')
    torch.save({'target_encoder': sd, 'epoch': 2}, tmp_path / 'ckpt.pt')

    def fake_embed(dataset, model_folder_path, **kw):
        assert kw['include_spatial_cell_emb'] is False and kw['batch_size'] == 128
        got = [str(c) for c in dataset['cell_id']]
        v = np.array([[int(c.rsplit('_', 1)[1]), 0.5] for c in got], dtype=np.float32)
        return {'cell_emb': v, 'neighborhood_emb': v * 2}

    monkeypatch.setattr(TE, 'embed_dataset', fake_embed)
    out = tmp_path / 'out'
    rc = E.main(['--dataset', str(tmp_path / 'cohort.dataset'), '--order_ids', str(tmp_path / 'order.npy'),
                 '--checkpoint', str(tmp_path / 'ckpt.pt'), '--reference_folder', str(ref), '--out', str(out)])
    assert rc == 0
    assert np.load(out / 'terra_cell_ids.npy', allow_pickle=True).astype(str).tolist() == order
    assert np.load(out / 'terra_cell_emb.npy')[:, 0].tolist() == [float(c.rsplit('_', 1)[1]) for c in order]
    rc = E.main(['--dataset', str(tmp_path / 'cohort.dataset'), '--order_ids', str(tmp_path / 'order.npy'),
                 '--checkpoint', str(tmp_path / 'ckpt.pt'), '--reference_folder', str(ref),
                 '--out', str(tmp_path / 'out2'), '--limit', '5', '--compare', str(out)])
    assert rc == 0
    info = json.load(open(tmp_path / 'out2' / 'embed_info.json'))
    assert info['compare']['passed'] and info['n_rows'] == 5
