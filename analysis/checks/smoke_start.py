#!/usr/bin/env python
"""
Start-up data path of a training config on CPU, as main.py and train() run
it: the config, prepare_dataset in train mode (split identity and held-out
checks), the lengths-list check, the cell dataset, and the distributed
length-grouped sampler and loader of rank 0. Then it compares the
non-padding gene tokens of random items with their lengths-list entries.

usage: smoke_start.py MODEL_CONFIG --world_size 16 [--expect_rows N]
       [--expect_loader N] [--n_items 3000]
Prints 'SMOKE OK rows cell_rows loader_len' when every check passes.
"""
import argparse
import logging
import pickle
import sys

import numpy as np

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s %(levelname)s %(name)s %(message)s')
log = logging.getLogger('smoke')


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('config')
    p.add_argument('--world_size', type=int, required=True)
    p.add_argument('--expect_rows', type=int, default=None)
    p.add_argument('--expect_loader', type=int, default=None)
    p.add_argument('--n_items', type=int, default=3000)
    a = p.parse_args(argv)

    from terra.utils.config import create_params_from_YAML_wandb_config
    from terra.datasets.utils import prepare_dataset
    from terra.training.train import _check_n_nonzero_lengths, resolve_seed
    from terra.datasets.cell_datasets import init_cell_dataset
    from terra.datasets.dataloaders import init_dataloader_and_sampler

    params = create_params_from_YAML_wandb_config(a.config, log)
    d, m = params['data'], params['meta']
    log.info('split %s | lengths %s | batch %s | mega_batch_mult_max %s',
             d['precomputed_split'], d['precomputed_n_nonzero_tokens'],
             d['batch_size'], d.get('mega_batch_mult_max'))
    train_dataset, _, _ = prepare_dataset(params, train_mode=True)
    log.info('train rows %d', len(train_dataset))
    ok = True
    if a.expect_rows is not None and len(train_dataset) != a.expect_rows:
        log.error('expected %d rows', a.expect_rows)
        ok = False
    with open(d['precomputed_n_nonzero_tokens'], 'rb') as f:
        n = pickle.load(f)
    _check_n_nonzero_lengths([n], [train_dataset], d['precomputed_n_nonzero_tokens'])
    with open(d['token_dict_folder_path'], 'rb') as f:
        token_dict = pickle.load(f)
    log.info('token dict %d entries', len(token_dict))
    cd = init_cell_dataset(
        dataset=train_dataset, vocab_size=len(token_dict),
        seq_len_cell=d['seq_len_cell'],
        seq_len_neighborhood=d['seq_len_neighborhood'],
        tokenizer_type=d['tokenizer_type'], gt_type=m['gt_type'],
        cell_pos_enc=m.get('cell_pos_enc', 'segment'),
        special_tokens=m['special_tokens'],
        sampling_strategy=d['sampling_strategy'], n_nonzero_tokens_list=n,
        include_cell_id=False,
        sep_gene_tokens_neb=d.get('sep_gene_tokens_neb', False),
        nz_spc=d.get('nz_spc', False),
        truncate_neighbors=d.get('truncate_neighbors', False),
        tokenized_seq_len_cell=d.get('tokenized_seq_len_cell', None))
    log.info('cell dataset %d rows', len(cd))
    rng = np.random.default_rng(0)
    picks = sorted(set([0, len(cd) // 2, len(cd) - 1]
                       + rng.integers(0, len(cd), a.n_items).tolist()))
    bad = []
    for k in picks:
        item = cd[k]
        got = int((item['tokens'] != 0).sum())
        if got != int(n[k]):
            bad.append((k, got, int(n[k])))
    log.info('lengths check: %d items, %d differ %s', len(picks), len(bad), bad[:5])
    ok = ok and not bad
    item = cd[0]
    log.info('item 0 keys %s, tokens shape %s', sorted(item.keys()),
             tuple(item['tokens'].shape))
    loader, sampler = init_dataloader_and_sampler(
        cell_dataset=cd, batch_size=d['batch_size'],
        distributed=d.get('use_sampler', False), world_size=a.world_size,
        rank=0, mega_batch_mult_max=d.get('mega_batch_mult_max', 1000),
        seed=resolve_seed(params), drop_last=True, num_workers=0)
    log.info('Length of train loader at %d ranks: %d (sampler %s)',
             a.world_size, len(loader), type(sampler).__name__)
    if a.expect_loader is not None and len(loader) != a.expect_loader:
        log.error('expected loader length %d', a.expect_loader)
        ok = False
    if not ok:
        print('SMOKE FAIL', flush=True)
        return 1
    print('SMOKE OK', len(train_dataset), len(cd), len(loader), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
