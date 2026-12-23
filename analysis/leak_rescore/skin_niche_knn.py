#!/usr/bin/env python
"""Re-score the Fig. 2b niche-transfer kNN (TERRA zero-shot) with per-cell predictions.

This replicates analysis/finetune/zeroshot-transfer_outer-fold.py (terra-reproducibility branch
human-niche-benchmark 241fb597, config config/finetuning/terra-zeroshot_xhs_niche-transfer.yaml) on the
neighbourhood embedding of a TERRA model.

Inputs and rules:
- **Task folder, lightweight format.** outer-fold_<i>/{train,test}_cell_ids.npy and _labels.npy, plus
  outer-fold_<i>/inner-fold_<j>/{train,val}_cell_ids.npy. am84's is
  /nfs/team361/am84/TERRA/tasks/xhs_niche-transfer, read only.
- **Features.** The rows of the embedding at the fold's cell ids, in the fold's order. am84's
  model_artifacts/terra-zeroshot/outer-fold_<i>/*_features.npy were placed this way: they equal
  terra_nbr_emb exactly in float32 (checked 2026-12-23).
- **Labels.** Integers through --label_dir/outer-fold_<i>/label_mapping.npy, checked against the
  integer labels placed in --label_dir.
- **k per inner fold.** Chosen on validation accuracy over --k_values, taking the first maximum, as
  max(d, key=d.get) does.
- **k for the outer fold.** The most common inner choice (Counter.most_common, first seen on ties).
- **Test predictions.** terra.evaluation.knn_classifier (cosine top-k, majority vote) against the whole
  outer training set at that k, with --knn_batch_size (am84: 10000).
- **Report.** sklearn classification_report(zero_division=0) of the test set, saved as
  outer-fold_<i>/test_cls_report_k=<k>.csv and cv_results_outer_fold_<i>.csv, under the original names.

Added, because the original does not save them:
- the per-cell test predictions, in outer-fold_<i>/test_predictions.npz;
- accuracy and macro-F1 per cell group, in summary.json:
  - all test cells;
  - the S8 sections: test sections whose cells, or a re-imaging of them, are in the October-2025
    training split;
  - the other sections;
  - S5, the identical-cell copies only;
  - every section, with its patient when --cohort_h5ad is given.

--reference DIR (am84's model_artifacts/terra-zeroshot) compares, per fold, the chosen k, the validation
accuracies and the test report with DIR's files. --check_features also compares the placed features
with DIR's, on every row.
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

# One knn_classifier call holds a (knn_batch_size x n_train) float32 block (24-33 GiB at 10000 rows);
# freed blocks of another size fragment the cache (an L40S ran out at the second k, 2026-12-23).
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import numpy as np

S5 = ('1022_batch0', '1022_batch1', '1022_batch2', '1022_batch3', '1010_batch25')
S8 = S5 + ('1022_batch17', '1022_batch14', '1022_batch15')
_SECTION = re.compile(r'^(\d+_batch\d+)_\d+$')


def sections_of(cell_ids):
    out = []
    for c in cell_ids:
        m = _SECTION.match(c)
        if m is None:
            raise ValueError(f'cell id {c!r} is not of the form <dataset>_batch<b>_<i>')
        out.append(m.group(1))
    return np.asarray(out)


def encode(labels, mapping):
    code = {lab: j for j, lab in enumerate(mapping)}
    missing = sorted(set(labels) - set(code))
    if missing:
        raise ValueError(f'labels not in label_mapping.npy: {missing[:5]}')
    return np.fromiter((code[x] for x in labels), dtype=np.int64, count=len(labels))


def place(emb, emb_pos, cell_ids):
    try:
        idx = np.fromiter((emb_pos[c] for c in cell_ids), dtype=np.int64, count=len(cell_ids))
    except KeyError as e:
        raise ValueError(f'cell id {e.args[0]!r} has no embedding') from None
    return np.asarray(emb[idx], dtype=np.float32)


def choose_k(val_acc):
    """First maximum, as max(d, key=d.get) in the original."""
    return max(val_acc, key=val_acc.get)


def group_metrics(y, p, mask):
    from sklearn.metrics import accuracy_score, f1_score
    n = int(mask.sum())
    if n == 0:
        return {'n': 0, 'accuracy': None, 'macro_f1': None}
    return {'n': n, 'accuracy': float(accuracy_score(y[mask], p[mask])),
            'macro_f1': float(f1_score(y[mask], p[mask], average='macro', zero_division=0))}


def report_frame(y, p, k):
    import pandas as pd
    from sklearn.metrics import classification_report
    rep = classification_report(y, p, output_dict=True, zero_division=0, digits=4)
    df = pd.DataFrame(rep).transpose()
    df['k'] = k
    df.index.name = 'class'
    return df


def compare_report(mine, ref_csv):
    """Max |difference| over the report's numeric cells, and the overall accuracy / macro-F1 of both."""
    import pandas as pd
    ref = pd.read_csv(ref_csv, index_col=0)
    mine = mine.copy()
    mine.index = mine.index.astype(str)
    ref.index = ref.index.astype(str)
    same_rows = sorted(mine.index) == sorted(ref.index)
    common = [i for i in mine.index if i in ref.index]
    cols = [c for c in ('precision', 'recall', 'f1-score', 'support') if c in ref.columns]
    d = (mine.loc[common, cols].astype(float) - ref.loc[common, cols].astype(float)).abs()
    acc_m = float(mine.loc['accuracy', 'precision'])
    acc_r = float(ref.loc['accuracy', 'precision'])
    f1_m = float(mine.loc['macro avg', 'f1-score'])
    f1_r = float(ref.loc['macro avg', 'f1-score'])
    return {'same_rows': same_rows, 'max_abs_diff': float(np.nanmax(d.values)) if d.size else None,
            'accuracy': [acc_m, acc_r], 'macro_f1': [f1_m, f1_r]}


def run_fold(i, task_dir, label_dir, emb, emb_pos, k_values, knn_batch_size, out, reference,
             check_features, knn_classifier):
    from sklearn.metrics import accuracy_score
    fd = task_dir / f'outer-fold_{i}'
    ld = label_dir / f'outer-fold_{i}'
    od = out / f'outer-fold_{i}'
    od.mkdir(parents=True, exist_ok=True)
    res = {'fold': i}

    tr_ids = np.load(fd / 'train_cell_ids.npy', allow_pickle=True).astype(str)
    te_ids = np.load(fd / 'test_cell_ids.npy', allow_pickle=True).astype(str)
    mapping = np.load(ld / 'label_mapping.npy', allow_pickle=True).astype(str).tolist()
    ytr = encode(np.load(fd / 'train_labels.npy', allow_pickle=True).astype(str).tolist(), mapping)
    yte = encode(np.load(fd / 'test_labels.npy', allow_pickle=True).astype(str).tolist(), mapping)
    for name, y in (('train_labels.npy', ytr), ('test_labels.npy', yte)):
        placed = np.load(ld / name, allow_pickle=True)
        if placed.shape != y.shape or not (placed.astype(np.int64) == y).all():
            raise ValueError(f'fold {i}: encoded labels differ from {ld / name}')
    if len(set(tr_ids)) != len(tr_ids) or len(set(te_ids)) != len(te_ids) or set(tr_ids) & set(te_ids):
        raise ValueError(f'fold {i}: duplicate ids, or ids in train and test')
    Xtr = place(emb, emb_pos, tr_ids)
    Xte = place(emb, emb_pos, te_ids)
    res.update(n_train=len(tr_ids), n_test=len(te_ids), n_classes=len(mapping))

    if check_features and reference is not None:
        rd = reference / f'outer-fold_{i}'
        feat = {}
        for name, X in (('train_features.npy', Xtr), ('test_features.npy', Xte)):
            R = np.load(rd / name, mmap_mode='r')
            if R.shape != X.shape:
                feat[name] = {'equal_rows': 0, 'rows': len(X), 'shape': [list(X.shape), list(R.shape)]}
                continue
            eq = 0
            for s in range(0, len(X), 200_000):
                eq += int((np.asarray(R[s:s + 200_000]) == X[s:s + 200_000]).all(axis=1).sum())
            feat[name] = {'equal_rows': eq, 'rows': len(X)}
        res['feature_check'] = feat
        print(f'  fold {i} placed features vs reference: {feat}', flush=True)

    pos = {c: j for j, c in enumerate(tr_ids)}
    inner = []
    for inner_dir in sorted(fd.glob('inner-fold_*')):
        j = int(inner_dir.name.split('_')[-1])
        v_ids = np.load(inner_dir / 'val_cell_ids.npy', allow_pickle=True).astype(str)
        t_ids = np.load(inner_dir / 'train_cell_ids.npy', allow_pickle=True).astype(str)
        vi = np.fromiter((pos[c] for c in v_ids), dtype=np.int64, count=len(v_ids))
        ti = np.fromiter((pos[c] for c in t_ids), dtype=np.int64, count=len(t_ids))
        acc = {}
        for k in k_values:
            pv = knn_classifier(features_train=Xtr[ti], labels_train=ytr[ti], features_test=Xtr[vi],
                                labels_test=ytr[vi], k=k, batch_size=knn_batch_size)
            acc[k] = float(accuracy_score(ytr[vi], pv))
            print(f'  fold {i} inner {j} k={k}: val_acc={acc[k]:.6f}', flush=True)
        best = choose_k(acc)
        inner.append({'outer_fold': i, 'inner_fold': j, 'best_k': best, 'val_accuracy': acc[best],
                      **{f'k_{k}_val_acc': acc[k] for k in k_values}, 'n_val': len(vi), 'n_train_inner': len(ti)})
    if not inner:
        raise ValueError(f'fold {i}: no inner folds in {fd}')
    k_star = Counter(r['best_k'] for r in inner).most_common(1)[0][0]

    t0 = time.time()
    pte = np.asarray(knn_classifier(features_train=Xtr, labels_train=ytr, features_test=Xte,
                                    labels_test=yte, k=k_star, batch_size=knn_batch_size)).astype(np.int64)
    res['seconds_test'] = round(time.time() - t0, 1)
    test_acc = float(accuracy_score(yte, pte))
    print(f'  fold {i}: k={k_star}, test accuracy {test_acc:.6f}', flush=True)

    import pandas as pd
    rep = report_frame(yte, pte, k_star)
    rep.to_csv(od / f'test_cls_report_k={k_star}.csv')
    for r in inner:
        r.update(aggregated_best_k=k_star, test_accuracy=test_acc,
                 avg_val_accuracy=float(np.mean([x['val_accuracy'] for x in inner])))
    pd.DataFrame(inner).to_csv(od / f'cv_results_outer_fold_{i}.csv', index=False)

    sec = sections_of(te_ids)
    np.savez_compressed(od / 'test_predictions.npz', cell_id=te_ids, section=sec,
                        label=yte.astype(np.int16), pred=pte.astype(np.int16), label_mapping=np.asarray(mapping))
    in8 = np.isin(sec, S8)
    in5 = np.isin(sec, S5)
    res.update(k=k_star, inner=inner, test_accuracy=test_acc,
               groups={'all': group_metrics(yte, pte, np.ones(len(yte), bool)),
                       'S8': group_metrics(yte, pte, in8), 'other': group_metrics(yte, pte, ~in8),
                       'S5': group_metrics(yte, pte, in5)},
               sections={s: group_metrics(yte, pte, sec == s) for s in sorted(set(sec.tolist()))})

    if reference is not None:
        rd = reference / f'outer-fold_{i}'
        ref_reports = sorted(rd.glob('test_cls_report_k=*.csv'))
        ref_cv = rd / f'cv_results_outer_fold_{i}.csv'
        chk = {}
        if ref_cv.is_file():
            rcv = pd.read_csv(ref_cv)
            chk['k'] = [int(k_star), int(rcv['aggregated_best_k'].iloc[0])]
            chk['val_acc_max_abs_diff'] = float(max(
                abs(r[f'k_{k}_val_acc'] - float(rcv[f'k_{k}_val_acc'].iloc[n]))
                for n, r in enumerate(inner) for k in k_values if f'k_{k}_val_acc' in rcv))
        ref_csv = rd / f'test_cls_report_k={k_star}.csv'
        if ref_csv.is_file():
            chk['report'] = compare_report(rep, ref_csv)
        chk['reference_reports'] = [p.name for p in ref_reports]
        res['reference_check'] = chk
        print(f'  fold {i} vs reference: {chk}', flush=True)
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--task_dir', required=True, help="task folder (am84's xhs_niche-transfer), read only")
    p.add_argument('--label_dir', required=True,
                   help="folder with outer-fold_<i>/label_mapping.npy and placed integer labels "
                        "(am84's model_artifacts/terra-zeroshot)")
    p.add_argument('--emb', required=True, help='neighbourhood embedding npy (rows = --emb_ids)')
    p.add_argument('--emb_ids', required=True, help='cell ids npy of --emb')
    p.add_argument('--out', required=True)
    p.add_argument('--folds', type=int, nargs='+', default=[1, 2, 3, 4])
    p.add_argument('--k_values', type=int, nargs='+', default=[4, 8, 12, 16, 20])
    p.add_argument('--knn_batch_size', type=int, default=10000)
    p.add_argument('--reference', default=None, help="am84's model_artifacts/terra-zeroshot, to compare with")
    p.add_argument('--check_features', action='store_true')
    p.add_argument('--cohort_h5ad', default=None, help="cohort h5ad, for the patient of each section")
    p.add_argument('--tag', default='', help='free text stored in summary.json')
    a = p.parse_args(argv)

    from terra.evaluation import knn_classifier as terra_knn
    import terra
    import torch

    def knn_classifier(**kw):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()     # release the previous call's similarity blocks
        return terra_knn(**kw)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    info = {'argv': sys.argv, 'tag': a.tag, 'terra_file': terra.__file__,
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'S8': list(S8), 'S5': list(S5), 'k_values': a.k_values, 'knn_batch_size': a.knn_batch_size,
            'PYTORCH_CUDA_ALLOC_CONF': os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}
    print(f'device {info["device"]} {info["gpu"] or ""}; terra {terra.__file__}', flush=True)

    emb = np.load(a.emb, mmap_mode='r')
    emb_ids = np.load(a.emb_ids, allow_pickle=True).astype(str)
    if emb.shape[0] != len(emb_ids):
        raise ValueError(f'{a.emb} has {emb.shape[0]} rows, {a.emb_ids} {len(emb_ids)} ids')
    emb_pos = {c: j for j, c in enumerate(emb_ids)}
    if len(emb_pos) != len(emb_ids):
        raise ValueError(f'{a.emb_ids} holds duplicate ids')
    emb = np.asarray(emb, dtype=np.float32)
    info['emb'] = {'path': a.emb, 'shape': list(emb.shape)}

    reference = Path(a.reference) if a.reference else None
    folds = [run_fold(i, Path(a.task_dir), Path(a.label_dir), emb, emb_pos, a.k_values, a.knn_batch_size,
                      out, reference, a.check_features, knn_classifier) for i in a.folds]
    info['folds'] = folds
    info['mean_over_folds'] = {
        g: {m: (float(np.mean([f['groups'][g][m] for f in folds]))
                if all(f['groups'][g][m] is not None for f in folds) else None)
            for m in ('accuracy', 'macro_f1')} for g in ('all', 'other')}

    if a.cohort_h5ad:
        import anndata as ad
        obs = ad.read_h5ad(a.cohort_h5ad, backed='r').obs
        sec = sections_of(obs['cell_id'].astype(str).tolist())
        pat = obs['Patient ID'].astype(str).to_numpy()
        pairs = {}
        for s, q in zip(sec.tolist(), pat.tolist()):
            pairs.setdefault(s, set()).add(q)
        info['section_patient'] = {s: sorted(v) for s, v in sorted(pairs.items())}

    info['seconds_total'] = round(time.time() - t_start, 1)
    with open(out / 'summary.json', 'w') as f:
        json.dump(info, f, indent=1, default=str)
    for f in folds:
        g = f['groups']
        print(f"fold {f['fold']} k={f['k']}: all acc {g['all']['accuracy']:.4f} F1 {g['all']['macro_f1']:.4f}"
              f" | S8 n={g['S8']['n']} acc {g['S8']['accuracy'] if g['S8']['n'] else float('nan'):.4f}"
              f" | other acc {g['other']['accuracy']:.4f} F1 {g['other']['macro_f1']:.4f}")
    m = info['mean_over_folds']['all']
    print(f"mean over folds: accuracy {m['accuracy']:.4f}, macro-F1 {m['macro_f1']:.4f}")
    print(f'wrote {out}/summary.json')
    return 0


if __name__ == '__main__':
    sys.exit(main())
