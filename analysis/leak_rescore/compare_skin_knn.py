#!/usr/bin/env python
"""Compare two skin niche-kNN re-scores from skin_niche_knn.py: A (released TERRA-96M) vs B (retrain).

Both runs must cover the same folds, test cells and labels; this is checked. The outputs (A - B is the
released model's advantage):

1. **Group table.** Per fold and as the mean over folds: accuracy and macro-F1 of A and B, with A - B,
   on all test cells, the S8 cells, the other cells and the S5 cells.
2. **Difference in differences.** Computed within each fold that holds S8 test cells:
   (A - B on its S8 cells) - (A - B on its other cells).
3. **Paired cell counts.** Per group, the number of cells right in A only and right in B only.
4. **Per section.** The accuracy of A and B, A - B, the fold, the S8 mark and the patient (taken from
   A's summary, if present). Also each S8 section's rank of A - B among all test sections.
5. **Same-patient check.** For each patient with an S8 section: the mean A - B over its S8 sections
   and over its other sections.
6. **Stratified permutation.** The mean A - B over the S8 sections, against the means of --n_perm
   random section sets of the same size per fold (sections drawn without replacement within each
   fold; seed --seed). It reports the share of random sets whose mean is at least the S8 mean.

The outputs are descriptive: they are numbers to discuss, not a test of a pre-registered hypothesis.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

GROUPS = ('all', 'S8', 'other', 'S5')


def load(run_dir):
    d = Path(run_dir)
    with open(d / 'summary.json') as f:
        s = json.load(f)
    preds = {}
    for fold in s['folds']:
        z = np.load(d / f"outer-fold_{fold['fold']}" / 'test_predictions.npz', allow_pickle=False)
        preds[fold['fold']] = {k: z[k] for k in ('cell_id', 'section', 'label', 'pred')}
    return s, preds


def check_same_cells(pa, pb):
    if sorted(pa) != sorted(pb):
        raise ValueError(f'folds differ: {sorted(pa)} vs {sorted(pb)}')
    for i in pa:
        for k in ('cell_id', 'label'):
            if pa[i][k].shape != pb[i][k].shape or not (pa[i][k] == pb[i][k]).all():
                raise ValueError(f'fold {i}: {k} differ between the runs')


def fmt(x, nd=4):
    return '-' if x is None else f'{x:.{nd}f}'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--a', required=True, help='re-score folder of model A (released)')
    p.add_argument('--b', required=True, help='re-score folder of model B (retrain)')
    p.add_argument('--out', default=None, help='folder for compare.json and sections.tsv (default: --b)')
    p.add_argument('--n_perm', type=int, default=20000)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args(argv)

    sa, pa = load(a.a)
    sb, pb = load(a.b)
    check_same_cells(pa, pb)
    fa = {f['fold']: f for f in sa['folds']}
    fb = {f['fold']: f for f in sb['folds']}
    folds = sorted(fa)
    res = {'a': a.a, 'b': a.b, 'a_tag': sa.get('tag'), 'b_tag': sb.get('tag'), 'folds': {}}

    print(f"A = {a.a} ({sa.get('tag')})\nB = {a.b} ({sb.get('tag')})\n")
    print('1. accuracy / macro-F1 by group (A - B = released advantage)')
    print(f"{'fold':<6}{'group':<7}{'n':>9}{'k A/B':>8}{'acc A':>9}{'acc B':>9}{'A-B':>9}"
          f"{'F1 A':>9}{'F1 B':>9}{'A-B':>9}")
    for i in folds:
        row = {'k': [fa[i]['k'], fb[i]['k']], 'groups': {}}
        for g in GROUPS:
            ga, gb = fa[i]['groups'][g], fb[i]['groups'][g]
            if not ga['n']:
                continue
            d_acc = ga['accuracy'] - gb['accuracy']
            d_f1 = ga['macro_f1'] - gb['macro_f1']
            row['groups'][g] = {'n': ga['n'], 'acc': [ga['accuracy'], gb['accuracy'], d_acc],
                                'f1': [ga['macro_f1'], gb['macro_f1'], d_f1]}
            print(f"{i:<6}{g:<7}{ga['n']:>9,}{str(fa[i]['k']) + '/' + str(fb[i]['k']):>8}"
                  f"{fmt(ga['accuracy']):>9}{fmt(gb['accuracy']):>9}{d_acc:>+9.4f}"
                  f"{fmt(ga['macro_f1']):>9}{fmt(gb['macro_f1']):>9}{d_f1:>+9.4f}")
        res['folds'][i] = row
    mean = {}
    for g in ('all', 'other'):
        va = [fa[i]['groups'][g] for i in folds]
        vb = [fb[i]['groups'][g] for i in folds]
        mean[g] = {m: [float(np.mean([x[m] for x in va])), float(np.mean([x[m] for x in vb]))]
                   for m in ('accuracy', 'macro_f1')}
        print(f"{'mean':<6}{g:<7}{'':>9}{'':>8}{mean[g]['accuracy'][0]:>9.4f}{mean[g]['accuracy'][1]:>9.4f}"
              f"{mean[g]['accuracy'][0] - mean[g]['accuracy'][1]:>+9.4f}{mean[g]['macro_f1'][0]:>9.4f}"
              f"{mean[g]['macro_f1'][1]:>9.4f}{mean[g]['macro_f1'][0] - mean[g]['macro_f1'][1]:>+9.4f}")
    res['mean_over_folds'] = mean

    print('\n2. difference in differences, folds with S8 test cells: (A-B on S8) - (A-B on other)')
    did = {}
    for i in folds:
        gr = res['folds'][i]['groups']
        if 'S8' not in gr:
            continue
        did[i] = {'acc': gr['S8']['acc'][2] - gr['other']['acc'][2],
                  'f1': gr['S8']['f1'][2] - gr['other']['f1'][2]}
        print(f"fold {i}: accuracy {did[i]['acc']:+.4f}, macro-F1 {did[i]['f1']:+.4f}")
    res['diff_in_diff'] = did

    print('\n3. paired cells: right in A only / right in B only')
    pairs = {}
    for i in folds:
        P = pa[i]
        ra = pa[i]['pred'] == P['label']
        rb = pb[i]['pred'] == P['label']
        in8 = np.isin(P['section'], sa['S8'])
        in5 = np.isin(P['section'], sa['S5'])
        masks = {'all': np.ones(len(ra), bool), 'S8': in8, 'other': ~in8, 'S5': in5}
        pairs[i] = {}
        for g, m in masks.items():
            if not m.any():
                continue
            pairs[i][g] = {'a_only': int((ra & ~rb & m).sum()), 'b_only': int((rb & ~ra & m).sum()),
                           'n': int(m.sum())}
        print(f"fold {i}: " + '; '.join(f"{g} {v['a_only']:,}/{v['b_only']:,} of {v['n']:,}"
                                        for g, v in pairs[i].items()))
    res['paired_cells'] = pairs

    sp = sa.get('section_patient', {})
    rows = []
    for i in folds:
        for s, ma in fa[i]['sections'].items():
            mb = fb[i]['sections'][s]
            rows.append({'section': s, 'fold': i, 'n': ma['n'], 'S8': s in sa['S8'], 'S5': s in sa['S5'],
                         'patient': ','.join(sp.get(s, [])) or '-', 'acc_a': ma['accuracy'],
                         'acc_b': mb['accuracy'], 'd_acc': ma['accuracy'] - mb['accuracy'],
                         'f1_a': ma['macro_f1'], 'f1_b': mb['macro_f1'],
                         'd_f1': ma['macro_f1'] - mb['macro_f1']})
    order = sorted(rows, key=lambda r: -r['d_acc'])
    for rank, r in enumerate(order, 1):
        r['rank_d_acc'] = rank
    print(f'\n4. per section ({len(rows)} test sections; rank 1 = largest released advantage in accuracy)')
    print(f"{'section':<14}{'fold':>5}{'n':>8}{'patient':>9}{'S8':>4}{'acc A':>8}{'acc B':>8}{'A-B':>8}{'rank':>6}")
    for r in sorted(rows, key=lambda r: (not r['S8'], r['rank_d_acc'])):
        if r['S8']:
            print(f"{r['section']:<14}{r['fold']:>5}{r['n']:>8,}{r['patient']:>9}{'*':>4}{r['acc_a']:>8.4f}"
                  f"{r['acc_b']:>8.4f}{r['d_acc']:>+8.4f}{r['rank_d_acc']:>6}")
    non = np.array([r['d_acc'] for r in rows if not r['S8']])
    s8 = np.array([r['d_acc'] for r in rows if r['S8']])
    if len(non):
        print(f"other sections: n {len(non)}, mean A-B {non.mean():+.4f}, sd {non.std(ddof=1):.4f}, "
              f"min {non.min():+.4f}, max {non.max():+.4f}")
    if len(s8):
        print(f"S8 sections: n {len(s8)}, mean A-B {s8.mean():+.4f}")

    print('\n5. same patient: mean A-B over S8 sections vs other sections of the patient')
    same = {}
    for q in sorted({r['patient'] for r in rows if r['S8']}):
        x8 = [r['d_acc'] for r in rows if r['patient'] == q and r['S8']]
        xo = [r['d_acc'] for r in rows if r['patient'] == q and not r['S8']]
        same[q] = {'S8': [len(x8), float(np.mean(x8))], 'other': [len(xo), float(np.mean(xo)) if xo else None]}
        print(f"{q}: S8 {len(x8)} sections, mean {np.mean(x8):+.4f}; other {len(xo)} sections, "
              f"mean {fmt(float(np.mean(xo)) if xo else None)}")
    res['same_patient'] = same

    print(f'\n6. stratified permutation ({a.n_perm:,} sets, seed {a.seed})')
    rng = np.random.default_rng(a.seed)
    by_fold = {i: np.array([r['d_acc'] for r in rows if r['fold'] == i]) for i in folds}
    n8 = {i: sum(1 for r in rows if r['fold'] == i and r['S8']) for i in folds}
    if sum(n8.values()):
        obs = float(s8.mean())
        draws = np.zeros(a.n_perm)
        for i in folds:
            if n8[i]:
                v = by_fold[i]
                draws += np.array([rng.choice(v, n8[i], replace=False).sum() for _ in range(a.n_perm)])
        draws /= sum(n8.values())
        share = float((draws >= obs).mean())
        res['permutation'] = {'observed_mean_d_acc_S8': obs, 'n_perm': a.n_perm, 'seed': a.seed,
                              'share_at_least_observed': share, 'per_fold_counts': n8}
        print(f"S8 mean A-B {obs:+.4f}; random sets with mean >= it: {share:.4f} "
              f"(per-fold counts {n8})")

    out = Path(a.out or a.b)
    out.mkdir(parents=True, exist_ok=True)
    res['sections'] = rows
    with open(out / 'compare.json', 'w') as f:
        json.dump(res, f, indent=1)
    cols = ['section', 'fold', 'n', 'patient', 'S8', 'S5', 'acc_a', 'acc_b', 'd_acc', 'f1_a', 'f1_b', 'd_f1',
            'rank_d_acc']
    with open(out / 'sections.tsv', 'w') as f:
        f.write('\t'.join(cols) + '\n')
        for r in sorted(rows, key=lambda r: (r['fold'], r['section'])):
            f.write('\t'.join(str(r[c]) for c in cols) + '\n')
    print(f'\nwrote {out}/compare.json and {out}/sections.tsv')
    return 0


if __name__ == '__main__':
    sys.exit(main())
