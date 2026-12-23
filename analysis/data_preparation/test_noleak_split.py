"""Tests of make_noleak_split.py and check_noleak_split.py on a small mock corpus.

Run with TERRA importable (PYTHONPATH=<terra>/src) from this folder:
  python -m pytest -q test_noleak_split.py
"""
import json
import os
import pickle
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
datasets = pytest.importorskip('datasets')
import make_noleak_split as mk  # noqa: E402
import check_noleak_split as ck  # noqa: E402

NAME = 'mock'
# (section, rows, split); sections are contiguous blocks, as in the corpus
LAYOUT = [('10_batch0', 7, 'train'), ('10_batch1', 5, 'validation'),
          ('10_batch2', 6, 'train'), ('75_batch0', 3, 'train'),
          ('75_batch1', 2, 'train'), ('1011_batch12', 4, 'train'),
          ('1022_batch0', 3, 'test'), ('20_batch0', 9, 'train'),
          ('20_batch1', 4, 'test')]


def _write(tmp_path, layout=LAYOUT, lengths_off_by=0, train_order=None,
           n_shards=6, nnz_off_at=None):
    cell_ids, owner = [], []
    for sec, n, split in layout:
        cell_ids += [f'{sec}_{i}' for i in range(n)]
        owner += [split] * n
    rows = {s: [i for i, o in enumerate(owner) if o == s]
            for s in ('train', 'validation', 'test')}
    if train_order is not None:
        rows['train'] = train_order(rows['train'])
    lengths = [100 + i for i in range(len(rows['train']) + lengths_off_by)]
    # the corpus's own n_nonzero_tokens column agrees with the October lengths
    # list at the train rows (nnz_off_at: one train-list position where not)
    nnz = [50] * len(cell_ids)
    for p, r in enumerate(rows['train']):
        nnz[r] = lengths[p] if p < len(lengths) else 50
    if nnz_off_at is not None:
        nnz[rows['train'][nnz_off_at]] += 1
    ds = datasets.Dataset.from_dict({'cell_id': cell_ids,
                                     'tokens': [[1] * 3] * len(cell_ids),
                                     'n_nonzero_tokens': nnz})
    corpus = tmp_path / f'{NAME}.dataset'
    ds.save_to_disk(str(corpus), num_shards=n_shards)
    tok = tmp_path / 'tok'
    tok.mkdir()
    for s, r in rows.items():
        with open(tok / f'{NAME}_precomputed_split_{s}_old.pkl', 'wb') as f:
            pickle.dump(r, f)
    with open(tok / f'{NAME}_n_nonzero_tokens_train_old.pkl', 'wb') as f:
        pickle.dump(lengths, f)
    return corpus, tok, rows, lengths


def _args(corpus, tok, *extra, exclude=('1011_batch12', '75_batch0', '75_batch1')):
    return (['--corpus', str(corpus), '--tokenizer_dir', str(tok),
             '--name', NAME, '--expect_train_rows', '0', '--exclude', *exclude]
            + list(extra))


def test_build_and_check(tmp_path):
    corpus, tok, rows, lengths = _write(tmp_path)
    assert mk.main(_args(corpus, tok, '--expect', '1011_batch12=4', '75_batch0=3',
                         '75_batch1=2', '--expect_removed', '9')) == 0
    with open(tok / f'{NAME}_precomputed_split_train_oct2025_noleak.pkl', 'rb') as f:
        rec = pickle.load(f)
    kept = [r for r in rows['train'] if not (12 + 6 <= r < 18 + 3 + 2 + 4)]
    assert rec['format'] == 'terra_precomputed_split_v1'
    assert rec['indices'] == kept
    assert set(rec['excluded_batch_ids']) == {'10_batch1', '1022_batch0', '20_batch1',
                                              '1011_batch12', '75_batch0', '75_batch1'}
    with open(tok / f'{NAME}_n_nonzero_tokens_train_oct2025_noleak.pkl', 'rb') as f:
        new_len = pickle.load(f)
    pos = [rows['train'].index(r) for r in kept]
    assert new_len == [lengths[p] for p in pos]
    with open(str(tok / f'{NAME}_precomputed_split_train_oct2025_noleak.pkl') + '.json') as f:
        summ = json.load(f)
    assert summ['removed_rows'] == 9 and summ['rows'] == len(kept)
    assert summ['excluded_sections'] == {'1011_batch12': 4, '75_batch0': 3, '75_batch1': 2}
    ck.RESULTS.clear()
    assert ck.main(['--corpus', str(corpus), '--tokenizer_dir', str(tok), '--name', NAME,
                    '--exclude', '1011_batch12', '75_batch0', '75_batch1']) == 0
    # TERRA's loader accepts it and refuses another build of the corpus
    from datasets import load_from_disk
    from terra.datasets.utils import load_precomputed_split
    f_split = str(tok / f'{NAME}_precomputed_split_train_oct2025_noleak.pkl')
    assert load_precomputed_split(f_split, load_from_disk(str(corpus))) == kept
    other = datasets.Dataset.from_dict(
        {'cell_id': list(reversed(load_from_disk(str(corpus))['cell_id']))})
    with pytest.raises(ValueError):
        load_precomputed_split(f_split, other)


def test_dry_run_writes_nothing(tmp_path):
    corpus, tok, _, _ = _write(tmp_path)
    before = sorted(os.listdir(tok))
    assert mk.main(_args(corpus, tok, '--dry_run')) == 0
    assert sorted(os.listdir(tok)) == before


def test_refuses_overwrite(tmp_path):
    corpus, tok, _, _ = _write(tmp_path)
    assert mk.main(_args(corpus, tok)) == 0
    with pytest.raises(SystemExit):
        mk.main(_args(corpus, tok))


def test_refuses_heldout_or_unknown_section(tmp_path):
    corpus, tok, _, _ = _write(tmp_path)
    with pytest.raises(SystemExit, match='not October training sections'):
        mk.main(_args(corpus, tok, '--dry_run', exclude=('1022_batch0',)))
    with pytest.raises(SystemExit, match='not in the corpus'):
        mk.main(_args(corpus, tok, '--dry_run', exclude=('99_batch0',)))


def test_refuses_wrong_expectations(tmp_path):
    corpus, tok, _, _ = _write(tmp_path)
    with pytest.raises(SystemExit, match='expected'):
        mk.main(_args(corpus, tok, '--dry_run', '--expect', '75_batch0=4'))
    with pytest.raises(SystemExit, match='expected'):
        mk.main(_args(corpus, tok, '--dry_run', '--expect_removed', '8'))
    with pytest.raises(SystemExit, match='expected'):
        mk.main(['--corpus', str(corpus), '--tokenizer_dir', str(tok), '--name', NAME,
                 '--expect_train_rows', '5', '--dry_run'])


def test_refuses_partial_sections(tmp_path):
    layout = list(LAYOUT)
    corpus, tok, rows, _ = _write(tmp_path, layout=layout)
    # move one row of 20_batch0 (train) to the test list
    moved = rows['train'][-1]
    tr = [r for r in rows['train'] if r != moved]
    te = sorted(rows['test'] + [moved])
    with open(tok / f'{NAME}_precomputed_split_train_old.pkl', 'wb') as f:
        pickle.dump(tr, f)
    with open(tok / f'{NAME}_precomputed_split_test_old.pkl', 'wb') as f:
        pickle.dump(te, f)
    with open(tok / f'{NAME}_n_nonzero_tokens_train_old.pkl', 'wb') as f:
        pickle.dump([1] * len(tr), f)
    with pytest.raises(SystemExit, match='part of sections'):
        mk.main(_args(corpus, tok, '--dry_run'))


def test_refuses_lengths_mismatch_and_unsorted_train(tmp_path):
    corpus, tok, _, _ = _write(tmp_path, lengths_off_by=1)
    with pytest.raises(SystemExit, match='lengths list'):
        mk.main(_args(corpus, tok, '--dry_run'))
    b = tmp_path / 'b'
    b.mkdir()
    corpus2, tok2, _, _ = _write(b, train_order=lambda r: list(reversed(r)))
    with pytest.raises(SystemExit, match='strictly increasing'):
        mk.main(_args(corpus2, tok2, '--dry_run'))


def test_refuses_overlapping_lists(tmp_path):
    corpus, tok, rows, _ = _write(tmp_path)
    with open(tok / f'{NAME}_precomputed_split_test_old.pkl', 'wb') as f:
        pickle.dump(rows['test'] + rows['validation'][:1], f)
    with pytest.raises(SystemExit):
        mk.main(_args(corpus, tok, '--dry_run'))


def test_steps_per_epoch_matches_released_run():
    # the released checkpoints record 20,843 steps per epoch at 32 x 144
    assert mk.steps_per_epoch(96_048_116, 32, 144) == 20_843
    assert mk.steps_per_epoch(96_031_937, 32, 144) == 20_840  # the Jan list
    assert mk.steps_per_epoch(96_048_116 - 97_506, 16, 288) == 20_822


def test_checker_fails_on_a_leaked_row(tmp_path):
    corpus, tok, rows, lengths = _write(tmp_path)
    assert mk.main(_args(corpus, tok)) == 0
    f_split = tok / f'{NAME}_precomputed_split_train_oct2025_noleak.pkl'
    with open(f_split, 'rb') as f:
        rec = pickle.load(f)
    rec['indices'] = sorted(rec['indices'] + [18])  # a row of 75_batch0
    with open(f_split, 'wb') as f:
        pickle.dump(rec, f)
    ck.RESULTS.clear()
    assert ck.main(['--corpus', str(corpus), '--tokenizer_dir', str(tok), '--name', NAME,
                    '--exclude', '1011_batch12', '75_batch0', '75_batch1']) == 1


def test_corpus_pass_reads_sections_and_lengths(tmp_path):
    corpus, _, _, _ = _write(tmp_path)
    from datasets import load_from_disk
    from terra.datasets.utils import _batch_ids_from_cell_ids
    ds = load_from_disk(str(corpus))
    codes, nnz, names = ck.corpus_pass(ds, _batch_ids_from_cell_ids)
    assert names.tolist() == sorted({sec for sec, _, _ in LAYOUT})
    assert [names[c] for c in codes] == [sec for sec, n, _ in LAYOUT for _ in range(n)]
    assert nnz.tolist() == ds['n_nonzero_tokens']


def test_checker_fails_on_lengths_that_disagree_with_the_corpus(tmp_path):
    # train-list position 0 is row 0 of 10_batch0, a kept section
    corpus, tok, _, _ = _write(tmp_path, nnz_off_at=0)
    assert mk.main(_args(corpus, tok)) == 0
    ck.RESULTS.clear()
    assert ck.main(['--corpus', str(corpus), '--tokenizer_dir', str(tok), '--name', NAME,
                    '--exclude', '1011_batch12', '75_batch0', '75_batch1']) == 1
    assert ck.RESULTS.count(False) == 1
