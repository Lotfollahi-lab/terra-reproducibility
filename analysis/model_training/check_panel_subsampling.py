#!/usr/bin/env python
"""
Dry run of gene-panel subsampling on the corpus rows, before GPU time is
spent on a run with it (a model config with data.panel_subsample: true, e.g.
written by make_test_run_configs.py --set data.panel_subsample=true ...).

TERRA's gene-panel subsampling (terra.datasets.panel_subsampling) removes a
random sub-panel of the genes from a training row per epoch, in the cell and
its neighbours alike, before the layout cut. This job builds the training
cell dataset exactly as train() builds it (prepare_dataset with
train_mode=True, the per-cell lengths list, init_cell_dataset with train()'s
keywords and the config's subsampler), reads --max_rows evenly spaced
positions of the training split (default 200,000) at --epochs (default 0 1)
with DataLoader worker processes (as training reads them: the epoch is set
before the workers start) and reports:

- overall, per epoch and by panel class (from gene_panel_value, the
  spv_gene_panel<N> token: < 300, 300-599, ~1K, ~5K, 6K genes): the share of
  rows subsampled, the share of those whose index-cell floor raised the
  threshold, the keep fraction, the read gene tokens kept, emptied neighbours
  and short (strict-prefix) segments per subsampled row;
- consistency: no subsampled row reads fewer index-cell genes than the floor
  (min(panel_subsample_min_index_genes, its genes)); on --spot_check_rows
  rows (default 2,000) every subsampled item equals the same row with the
  dropped genes removed statically (a lookup table from the per-gene hash,
  through the cell dataset's drop_gene_tokens hook: drop_tokens_compact on
  compact rows), every other item equals the row read without the option;
  the items carry the epoch they were drawn at; the lengths list holds the
  lengths the rows are read with; the per-item draws equal the vectorized
  ones and the sampler keys their formula;
- CPU per item with 1 thread, without and with the option (--timing_rows
  items, default 2,000), and the batch time it projects for the training
  loader (batch size x time per item / data.num_workers);
- token use under trimmed masks (the share of the read gene tokens that
  become context or target), for all segments (k = 11 of the 10 x 256
  layout) and with mask.sample_segments, of the rows read without the option
  and of the subsampled rows sorted by (a) the full-panel lengths, (b) the
  sampler keys round(r * L) (TERRA's sampler_lengths, what training uses),
  (c) min(round(r * S), L) with S the lengths of the full stored segments
  (the 10 x 512 layout; computed from the sampled rows, or --s_lengths_list)
  and (d) the realized lengths (oracle). The batches are those of the
  length-grouped sampler on the sample, with the config's batch size: as in
  training (--world_size ranks, megabatches of the sampler's size for the
  split) when the sample holds a training megabatch, else one megabatch of
  the sample sorted for fewer ranks, so that a step spans the share of a
  sorted megabatch it spans in training (0.8% for 8 x 256 rows of 256,000),
  which sets how alike the lengths of a batch are. A sample too small for
  that (fewer than batch size / share rows, about 32,000 for the TERRA-96M
  recipe) leaves the token-use gate NOT EVALUATED.

Gates (DESIGN section 6.2), each PASS / FAIL / NOT EVALUATED, and RESULT:
  - 0 floor violations and 0 consistency differences;
  - token use with sample_segments and keys (b) >= 0.85 x the value without
    the option (else revisit the masks or the sampler keys);
  - CPU per item: <= 30% more than without the option;
  - projected batch time <= half of the baseline run's measured s/it
    (--baseline_s_per_it, from wandb; NOT EVALUATED without it);
  - keys (c) are adopted only if they beat (b) by >= 0.03 (a decision,
    reported, not a gate).
The exit code is 1 if a gate fails, 0 otherwise. --output_json writes every
number.

Run it with the TERRA (venv / PYTHONPATH) the run will train with, after
sourcing the TERRA checkout's scripts/cluster_env.sh (the ${TERRA_*} paths of
the config); on the farm: check_panel_subsampling.lsf. A quick run of the
consistency checks: --max_rows 5000 (token use not evaluated).
"""

import argparse
import array
import datetime
import json
import logging
import math
import os
import pickle
import platform
import re
import sys
import time

import numpy as np

logger = logging.getLogger('check_panel_subsampling')

# Panel classes by the gene count N of a row's gene_panel_value (its
# spv_gene_panel<N> token): targeted panels, CosMx 1K, Xenium 5K, CosMx 6K
PANEL_CLASSES = (('<300', 0, 300), ('300-599', 300, 600),
                 ('~1K', 600, 2000), ('~5K', 2000, 5500), ('6K', 5500, None))
UNKNOWN_CLASS = 'unknown'
# Gates of DESIGN.md section 6.2
USE_GATE = 0.85     # token use (sample_segments, keys (b)) >= 0.85 x off
CPU_GATE = 0.30     # per-item time increase
BATCH_GATE = 0.5    # projected batch time <= 0.5 x the baseline's s/it
S_KEYS_GAIN = 0.03  # keys (c) adopted if they beat (b) by this much
# The simulated batches are like training's if a step spans at most this
# many times training's share of a sorted megabatch
SPAN_TOLERANCE = 1.5
# Rows read in one task of a worker process
CHUNK_ROWS = 256
# layout_n_nonzero_tokens reads only the selected rows up to this many
FEW_ROWS = 100_000
KEY_VARIANTS = ('a', 'b', 'c', 'd')
KEY_NAMES = {'off': 'without the option (full-panel lengths)',
             'a': '(a) full-panel lengths L',
             'b': '(b) round(r * L) (training)',
             'c': '(c) min(round(r * S), L)',
             'd': '(d) realized lengths (oracle)'}


def fail(message):
    logger.error(message)
    sys.exit(2)


def resolve_seed(params):
    """train()'s seed: the top-level `seed`, else 0."""
    seed = params.get('seed')
    return 0 if seed is None else int(seed)


def panel_class(n_genes):
    if n_genes is None:
        return UNKNOWN_CLASS
    for name, lo, hi in PANEL_CLASSES:
        if n_genes >= lo and (hi is None or n_genes < hi):
            return name
    return UNKNOWN_CLASS


def panel_sizes(token_dict):
    """{gene_panel_value: N} of the legacy spv_gene_panel<N> tokens."""
    try:
        from terra.datasets.special_values import spv_layout
        subtract = spv_layout(token_dict).subtract
    except (ImportError, ValueError):
        return {}
    sizes = {}
    for key, token_id in token_dict.items():
        match = re.fullmatch(r'spv_gene_panel(\d+)', str(key))
        if match:
            sizes[int(token_id) - subtract] = int(match.group(1))
    return sizes


# --------------------------------------------------------------- the datasets

def cell_dataset_kwargs(params, vocab_size, n_nonzero_tokens):
    """The keywords train() builds the training cell dataset with."""
    data, meta = params['data'], params['meta']
    tokenizer_type = data['tokenizer_type']
    special_tokens = list(meta['special_tokens'] or [])
    if meta.get('add_cls'):
        special_tokens = ([f'cls_{i}' for i in range(data['n_segments'])]
                          if tokenizer_type == 'cell_graph'
                          else ['cls_0', 'cls_1']) + special_tokens
    return dict(
        tokenizer_type=tokenizer_type,
        vocab_size=vocab_size,
        seq_len_cell=data['seq_len_cell'],
        seq_len_neighborhood=data['seq_len_neighborhood'],
        gt_type=meta['gt_type'],
        cell_pos_enc=meta.get('cell_pos_enc', 'segment'),
        special_tokens=special_tokens,
        sampling_strategy=data['sampling_strategy'],
        n_nonzero_tokens_list=n_nonzero_tokens,
        include_cell_id=False,
        sep_gene_tokens_neb=data.get('sep_gene_tokens_neb', False),
        nz_spc=data.get('nz_spc', False),
        truncate_neighbors=data.get('truncate_neighbors', False),
        tokenized_seq_len_cell=data.get('tokenized_seq_len_cell', None),
        # gene-panel subsampling refuses models that read the gene panel,
        # whose lookup this would be
        gene_panel_lookup=None)


def gene_bits(ps, key, tokens):
    """The per-gene hash values of `tokens` (int64; they have 53 bits)."""
    return np.asarray(ps.gene_bits(key, np.asarray(tokens, dtype=np.int64)),
                      dtype=np.uint64).astype(np.int64)


class StaticDrop:
    """
    `drop_gene_tokens(index, row)` of a cell dataset: the lookup table of the
    genes that the subsampler drops from the row at `epoch`, from its draw
    and the per-gene hash, with the index-cell floor written out here
    (threshold raised to keep min(m, index genes) of the index cell's stored
    genes), independently of PanelSubsampler.apply. Through the hook the
    genes leave the row as drop_tokens_compact / drop_tokens_padded remove
    them.
    """

    def __init__(self, subsampler, min_index_genes, compact, stride):
        self.subsampler = subsampler
        self.min_index_genes = int(min_index_genes)
        self.compact = bool(compact)
        self.stride = int(stride)
        self.epoch = 0

    def __call__(self, index, row):
        from terra.datasets import panel_subsampling as ps
        from terra.datasets.gene_filter import token_lut
        key, threshold = self.subsampler.draw(int(index), self.epoch)
        if threshold is None:
            return None
        tokens = np.asarray(row['gene_tokens']).astype(np.int64)
        n0 = (int(np.asarray(row['segment_lengths'])[0]) if self.compact
              else self.stride)
        index_genes = tokens[:n0][tokens[:n0] != 0]
        t_eff = int(threshold)
        m = min(self.min_index_genes, int(index_genes.size))
        if m > 0:
            bits0 = np.sort(gene_bits(ps, key, index_genes))
            t_eff = max(t_eff, int(bits0[m - 1]) + 1)
        genes = np.unique(tokens[tokens != 0])
        if genes.size == 0:
            return None
        dropped = genes[gene_bits(ps, key, genes) >= t_eff]
        if dropped.size == 0:
            return None
        return token_lut(dropped, int(genes.max()) + 1)


def block_counts(tokens, n_special, n_blocks, seq_len_cell):
    """Gene tokens of each slot of seq_len_cell positions (cell first)."""
    t = np.asarray(tokens)[n_special:n_special + n_blocks * seq_len_cell]
    return (t.reshape(n_blocks, seq_len_cell) != 0).sum(1)


def item_differences(a, b):
    """Keys whose values differ between two items (tensors bit for bit)."""
    import torch
    out = []
    for key in sorted(set(a) | set(b)):
        if key not in a or key not in b:
            out.append(key)
            continue
        x, y = a[key], b[key]
        if isinstance(x, torch.Tensor) or isinstance(y, torch.Tensor):
            if not (isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor)
                    and x.dtype == y.dtype and x.shape == y.shape
                    and torch.equal(x, y)):
                out.append(key)
        elif x != y:
            out.append(key)
    return out


class Measure:
    """
    A map-style dataset over chunks of the sampled split positions: per row,
    the subsampling statistics of the item, the gene tokens per slot with
    and without the option, the row's panel value and, for the spot-check
    rows, whether the item equals the expected one.
    """

    def __init__(self, cd_on, cd_off, cd_static, static, rows, chunks, spot,
                 stats_names):
        self.cd_on, self.cd_off, self.cd_static = cd_on, cd_off, cd_static
        self.static = static
        self.rows, self.chunks, self.spot = rows, chunks, spot
        self.stats_names = list(stats_names)
        self.applied_col = self.stats_names.index('applied')
        self.n_special = len(cd_on.special_tokens)
        self.seq_len_cell = int(cd_on.seq_len_cell)
        self.n_blocks = int(round(cd_on.n_segments))
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        self.cd_on.set_epoch(epoch)
        self.static.epoch = int(epoch)

    def __len__(self):
        return len(self.chunks)

    def _blocks(self, item):
        return block_counts(item['tokens'], self.n_special, self.n_blocks,
                            self.seq_len_cell)

    def __getitem__(self, j):
        positions = self.chunks[j]
        n = len(positions)
        out = {'positions': np.asarray(positions, dtype=np.int64),
               'stats': np.zeros((n, len(self.stats_names)), np.float64),
               'blocks_on': np.zeros((n, self.n_blocks), np.int32),
               'blocks_off': np.zeros((n, self.n_blocks), np.int32),
               'panel': np.full(n, -1, np.int64),
               # 0: not checked, 1: as expected, 2: differs
               'spot': np.zeros(n, np.int8),
               'spot_applied': np.zeros(n, bool),
               'spot_diff': []}
        for i, pos in enumerate(positions):
            row = int(self.rows[pos])
            on = self.cd_on[row]
            stats = on.pop('panel_subsample_stats')
            out['stats'][i] = np.asarray(stats, dtype=np.float64)
            out['blocks_on'][i] = self._blocks(on)
            applied = out['stats'][i, self.applied_col] == 1
            check = bool(self.spot[pos])
            off = self.cd_off[row] if (applied or check) else None
            out['blocks_off'][i] = (self._blocks(off) if off is not None
                                    else out['blocks_on'][i])
            if 'gene_panel_value' in on:
                out['panel'][i] = int(on['gene_panel_value'])
            if check:
                expected = self.cd_static[row] if applied else off
                diff = item_differences(on, expected)
                out['spot'][i] = 2 if diff else 1
                out['spot_applied'][i] = applied
                if diff:
                    out['spot_diff'].append((row, self.epoch, diff))
        return out


def _keep(sample):
    return sample


def read_items(measure, epoch, num_workers):
    """Every chunk at `epoch`, with worker processes started after the
    epoch is set (fork on Linux, as train())."""
    import torch
    measure.set_epoch(epoch)
    context = (None if num_workers == 0 or sys.platform in ('darwin', 'win32')
               else 'fork')
    loader = torch.utils.data.DataLoader(
        measure, batch_size=None, shuffle=False, num_workers=num_workers,
        collate_fn=_keep, multiprocessing_context=context)
    parts = list(loader)
    out = {key: np.concatenate([p[key] for p in parts])
           for key in parts[0] if key != 'spot_diff'}
    out['spot_diff'] = [d for p in parts for d in p['spot_diff']]
    if not np.array_equal(out['positions'], np.arange(len(measure.rows))):
        raise RuntimeError('the worker results are out of order')
    return out


# -------------------------------------------------------------- token use

def mask_counts(K, ratio, n_targets, min_context_genes):
    """
    Target entries per target mask ([..., n_targets]) and context entries of
    cells with K gene tokens, as BlockMaskCollator._sample_gene_mask draws
    them (the gene tokens split into n_targets blocks, ceil(ratio * size)
    targets per block within the budget of min_context_genes).
    """
    K = np.asarray(K, dtype=np.int64)
    ratio = np.asarray(ratio, dtype=np.float64)
    mcg = int(min_context_genes)
    budget = (np.where(K > mcg, K - mcg, K) if mcg > 0 else K.copy())
    q, r = np.divmod(K, n_targets)
    targets = []
    for j in range(n_targets):
        size = q + (j < r)
        num = np.minimum(np.minimum(
            np.floor(size * ratio + 0.9999).astype(np.int64), size), budget)
        budget = budget - num
        targets.append(num)
    targets = np.stack(targets, axis=-1)
    return targets, K - targets.sum(-1)


def token_counts(blocks, batches, k, ratio, n_targets, min_context_genes):
    """
    The context and target entries of gene tokens under trimmed masks (every
    cell keeps the batch's shortest context and target lists) and the gene
    tokens, summed over the batches (rows of `batches`, items of `blocks`,
    the gene tokens per slot), when every batch keeps the first k slots
    (cells) and masks with `ratio`.
    """
    K = np.cumsum(blocks, axis=1)[batches, k - 1]
    targets, context = mask_counts(K, ratio, n_targets, min_context_genes)
    used = batches.shape[1] * (context.min(axis=1)
                               + n_targets * targets.min(axis=(1, 2)))
    return float(used.sum()), float(K.sum())


def token_use(blocks, batches, k_probs, ratio_probs, n_targets,
              min_context_genes):
    """
    The share of the gene tokens of the batches that become context or
    target entries under trimmed masks, expected over the collator's draws
    per batch: the cells kept ({k: probability}) and the mask ratio
    ({ratio: probability}).
    """
    if len(batches) == 0:
        return float('nan')
    used = total = 0.0
    for k, p_k in k_probs.items():
        for ratio, p_ratio in ratio_probs.items():
            u, t = token_counts(blocks, batches, int(k), float(ratio),
                                n_targets, min_context_genes)
            used += p_k * p_ratio * u
            total += p_k * p_ratio * t
    return used / total if total else float('nan')


def collator_draws(collator, sample_segments):
    """
    The distributions of the collator's draws per batch: the cells kept (all
    without sample_segments; else 1 with cell_segment_sampling_ratio, 2 ..
    n_segments uniformly otherwise) and the mask ratio (a list [min, max]:
    uniform on its grid of 0.1 steps, as BlockMaskCollator draws it).
    """
    import torch
    n_segments = int(collator.n_segments)
    if sample_segments:
        p1 = float(collator.cell_segment_sampling_ratio)
        k_probs = {1: p1, **{k: (1 - p1) / (n_segments - 1)
                             for k in range(2, n_segments + 1)}}
    else:
        k_probs = {n_segments: 1.0}
    ratio = collator.per_block_mask_ratio
    if isinstance(ratio, list):
        lo, hi = ratio
        steps = int(round((hi - lo) / 0.1)) + 1
        grid = [float(x) for x in torch.linspace(lo, hi, steps=steps)]
        ratio_probs = {}
        for x in grid:
            ratio_probs[x] = ratio_probs.get(x, 0.0) + 1 / steps
    else:
        ratio_probs = {float(ratio): 1.0}
    return k_probs, ratio_probs


def sorted_order(perm, keys, megabatch_size):
    """The sampler's order (TERRA's _sorted_megabatches)."""
    try:
        from terra.datasets.dataloaders import _sorted_megabatches
    except ImportError:
        _sorted_megabatches = None
    if _sorted_megabatches is not None:
        return _sorted_megabatches(perm, keys, megabatch_size)
    order = np.empty(len(perm), dtype=np.int64)
    for s in range(0, len(perm), megabatch_size):
        mb = perm[s:s + megabatch_size]
        order[s:s + len(mb)] = mb[np.argsort(-keys[mb], kind='stable')]
    return order


def sampler_simulation(n, n_split, batch_size, world, mult_max):
    """
    How to sort the n sampled rows as training sorts the n_split rows of the
    split. The sampler sorts megabatches of rows by length (training:
    min(n_split // (4 batch), mult_max) batches) and a step's batches
    (world x batch_size rows) come from consecutive rows of a sorted
    megabatch, so the share of a megabatch a step spans sets how alike the
    lengths of a batch are, which sets the share of gene tokens trimmed masks
    keep. The batch size stays (the trim is a minimum over the batch); a
    sample smaller than a training megabatch is one megabatch, sorted for as
    many ranks as keep training's share.

    Returns
    ----------
    batch_size, world, megabatch_rows, training_megabatch_rows,
    training_share, share
    """
    training = max(1, min(n_split // (batch_size * 4), mult_max)) * batch_size
    share = world * batch_size / training
    if n >= training:
        return batch_size, world, training, training, share, share
    ranks = max(1, int(share * n / batch_size + 0.5))
    return batch_size, ranks, n, training, share, ranks * batch_size / n


def sampler_batches(keys, seed, epoch, world, batch_size, megabatch_size):
    """
    The batches of the length-grouped sampler on the sample: a permutation
    (seed + epoch), megabatches sorted by descending key, rank r taking
    every world-th position, full batches of batch_size per rank.
    """
    import torch
    g = torch.Generator()
    g.manual_seed(int(seed) + int(epoch))
    perm = torch.randperm(len(keys), generator=g).numpy()
    order = sorted_order(perm, np.asarray(keys, dtype=np.int64),
                         megabatch_size)
    total = -(-len(order) // world) * world
    if total > len(order):
        order = np.concatenate([order, order[:total - len(order)]])
    out = []
    for rank in range(world):
        local = order[rank:total:world]
        nb = len(local) // batch_size
        out.append(local[:nb * batch_size].reshape(nb, batch_size))
    return np.concatenate(out)


# -------------------------------------------------------------- the report

def gate(name, status, detail):
    return {'name': name, 'status': status, 'detail': detail}


def summarize(ps, stats, blocks_on, blocks_off):
    """
    Subsampling statistics of a set of rows: the means training logs
    (panel_subsample/*, PanelStatsTotals) and the mean gene tokens read per
    row without and with the option.
    """
    totals = ps.PanelStatsTotals()
    totals.add(stats)
    n = len(stats)
    return {'rows': n, **totals.means(),
            'mean_genes_read_off': float(blocks_off.sum(1).mean()) if n else 0.,
            'mean_genes_read_on': float(blocks_on.sum(1).mean()) if n else 0.}


def fmt(x, digits=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return '-'
    return f'{x:.{digits}f}'


def print_table(title, rows, columns):
    print(f'\n{title}')
    head = ['', *[c[0] for c in columns]]
    lines = [[name, *[fmt(row.get(key), d) if not isinstance(row.get(key), int)
                      else f'{row.get(key):,}' for _, key, d in columns]]
             for name, row in rows]
    widths = [max(len(str(x)) for x in col) for col in zip(head, *lines)]
    for line in [head, *lines]:
        print('  ' + '  '.join(str(x).rjust(w) if i else str(x).ljust(w)
                               for i, (x, w) in enumerate(zip(line, widths))))


SUMMARY_COLUMNS = (('rows', 'rows', 0), ('applied', 'applied', 3),
                   ('floor raised', 'floor_raised', 3),
                   ('keep fraction', 'keep_fraction', 3),
                   ('read kept', 'read_genes_kept', 3),
                   ('emptied/row', 'emptied_neighbours', 4),
                   ('short/row', 'short_segments', 3),
                   ('genes off', 'mean_genes_read_off', 1),
                   ('genes on', 'mean_genes_read_on', 1))


def json_ready(obj):
    if isinstance(obj, dict):
        return {str(k): json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_ready(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        obj = float(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, np.ndarray):
        return json_ready(obj.tolist())
    return obj


# -------------------------------------------------------------------- main

def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(name)s %(message)s')
    import torch
    torch.set_num_threads(1)
    import terra
    from terra.utils.config import create_params_from_YAML_wandb_config
    try:
        from terra.datasets import panel_subsampling as ps
        from terra.training.train import _check_panel_subsampling
    except ImportError as e:
        fail(f'the TERRA in use ({os.path.dirname(terra.__file__)}) has no '
             f'gene-panel subsampling ({e}). Run it with a TERRA commit that '
             'has it (check_panel_subsampling.lsf: TERRA_REF, e.g. '
             'origin/review/panel-subsampling before the merge).')
    from terra.datasets.cell_datasets import init_cell_dataset
    from terra.datasets.compact import layout_n_nonzero_tokens
    from terra.datasets.utils import prepare_dataset
    from terra.masks.block_masking import BlockMaskCollator
    t_start = time.time()

    # ---- the config, its subsampler and the options train() refuses
    params = create_params_from_YAML_wandb_config(args.config, logger)
    data, mask = params['data'], params['mask']
    seed = resolve_seed(params)
    try:
        ps.check_key_placement(params)
        subsampler = ps.panel_subsampler_from_config(
            data, seed=seed, seq_len_cell=int(data['seq_len_cell']))
        if subsampler is not None:
            _check_panel_subsampling(params, data.get('tokenizer_type'),
                                     data.get('sampling_strategy'),
                                     bool(data.get('use_sampler', False)))
    except ValueError as e:
        fail(f'gene-panel subsampling of {args.config} (the check train() '
             f'runs at start-up): {e}')
    if subsampler is None:
        fail(f'{args.config} does not turn gene-panel subsampling on '
             '(data.panel_subsample: true).')
    settings = subsampler.as_data_keys()
    m_floor = int(settings['panel_subsample_min_index_genes'])
    stats_names = list(ps.STATS)
    for name in ('applied', 'floor_raised', 'keep_fraction',
                 'read_genes_before', 'read_genes_after',
                 'emptied_neighbours', 'short_segments', 'epoch'):
        if name not in stats_names:
            fail(f'terra.datasets.panel_subsampling.STATS has no {name!r} '
                 f'({stats_names}).')
    if data.get('precomputed_epoch_splits'):
        fail('data.precomputed_epoch_splits (one split per epoch) is not '
             'supported here; give a config with data.precomputed_split.')
    if not mask.get('block_masking', True):
        fail('only block masking (mask.block_masking) is modelled here.')

    # ---- the training split and cell datasets, as train() builds them
    t0 = time.time()
    train_ds, _, _ = prepare_dataset(params, train_mode=True)
    n_split = len(train_ds)
    lengths_path = data.get('precomputed_n_nonzero_tokens')
    n_nonzero_tokens = None
    if lengths_path:
        with open(lengths_path, 'rb') as f:
            n_nonzero_tokens = pickle.load(f)
        if len(n_nonzero_tokens) != n_split:
            fail(f"the lengths list '{lengths_path}' has "
                 f'{len(n_nonzero_tokens):,} entries, the training split '
                 f'{n_split:,} rows (train() refuses it).')
    else:
        logger.warning('No data.precomputed_n_nonzero_tokens: the cell '
                       'datasets compute the lengths from every row of the '
                       'split (hours on the full corpus).')
    with open(data['token_dict_folder_path'], 'rb') as f:
        token_dict = pickle.load(f)
    kwargs = cell_dataset_kwargs(params, len(token_dict), n_nonzero_tokens)
    cd_on = init_cell_dataset(dataset=train_ds, panel_subsampler=subsampler,
                              **kwargs)
    # The other datasets get the same lengths (not computed again); the cell
    # datasets test a list with `if list:`, which a numpy array fails
    lengths = cd_on.n_nz_tokens
    if isinstance(lengths, np.ndarray):
        lengths = array.array('i', np.ascontiguousarray(
            lengths, dtype=np.int32).tobytes())
    kwargs['n_nonzero_tokens_list'] = lengths
    cd_off = init_cell_dataset(dataset=train_ds, **kwargs)
    stride = int(cd_off.tokenized_seq_len_cell)
    static = StaticDrop(subsampler, m_floor, cd_off.compact, stride)
    cd_static = init_cell_dataset(dataset=train_ds, drop_gene_tokens=static,
                                  **kwargs)
    t_setup = time.time() - t0
    lengths_all = np.asarray(cd_on.n_nz_tokens)
    seq_len_cell = int(data['seq_len_cell'])
    n_segments = int(round(cd_on.n_segments))
    n_special = len(cd_on.special_tokens)
    logger.info(f'training split: {n_split:,} rows; cell datasets built in '
                f'{t_setup:.0f} s')

    # ---- the sample: evenly spaced split positions
    n = min(int(args.max_rows), n_split)
    rows = np.unique(np.linspace(0, n_split - 1, num=n, dtype=np.int64))
    n = len(rows)
    spot = np.zeros(n, bool)
    spot[np.unique(np.linspace(0, n - 1, num=min(args.spot_check_rows, n),
                               dtype=np.int64))] = True
    chunks = np.array_split(np.arange(n), max(1, -(-n // CHUNK_ROWS)))
    measure = Measure(cd_on, cd_off, cd_static, static, rows, chunks, spot,
                      stats_names)
    L = lengths_all[rows].astype(np.int64)
    # S: the lengths of the full stored segments of the cells read (the
    # n_segments x stride layout, e.g. 10 x 512), for the keys (c)
    S, s_source = None, None
    if cd_on.compact:
        t0 = time.time()
        S = np.concatenate([layout_n_nonzero_tokens(
            train_ds, seq_len_cell=stride, n_segments=n_segments,
            tokenized_seq_len_cell=stride,
            truncate_neighbors=bool(data.get('truncate_neighbors', False)),
            rows=rows[s:s + FEW_ROWS]) for s in range(0, n, FEW_ROWS)
        ]).astype(np.int64)
        s_source = (f'{n_segments - 1} x {stride} lengths of the sampled '
                    f'rows ({time.time() - t0:.0f} s)')
    s_list_mismatches = None
    if args.s_lengths_list:
        with open(args.s_lengths_list, 'rb') as f:
            s_list = pickle.load(f)
        if len(s_list) != n_split:
            fail(f"--s_lengths_list '{args.s_lengths_list}' has "
                 f'{len(s_list):,} entries, the training split {n_split:,}.')
        s_from_list = np.asarray(s_list)[rows].astype(np.int64)
        if S is not None:
            s_list_mismatches = int((s_from_list != S).sum())
        else:
            S = s_from_list
        s_source = f'--s_lengths_list {args.s_lengths_list}'

    # ---- every sampled row at every epoch
    per_epoch = {}
    for epoch in args.epochs:
        t0 = time.time()
        res = read_items(measure, epoch, args.num_workers)
        res['seconds'] = time.time() - t0
        per_epoch[epoch] = res
        logger.info(f'epoch {epoch}: {n:,} rows read in {res["seconds"]:.0f} s '
                    f'with {args.num_workers} worker processes')

    col = {name: i for i, name in enumerate(stats_names)}
    report = {
        'config': os.path.abspath(args.config),
        'terra': os.path.dirname(os.path.abspath(terra.__file__)),
        'created': datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec='seconds'),
        'host': platform.node(), 'lsf_job_id': os.environ.get('LSB_JOBID'),
        'seed': seed, 'settings': settings,
        'layout': {'seq_len_cell': seq_len_cell, 'n_segments': n_segments,
                   'stride': stride, 'compact': bool(cd_on.compact),
                   'n_special_tokens': n_special},
        'split_rows': n_split, 'sample_rows': n, 'epochs': list(args.epochs),
        'spot_check_rows': int(spot.sum()), 'setup_seconds': t_setup,
    }

    # ---- statistics: per epoch, by panel class
    sizes = panel_sizes(token_dict)
    summaries, classes = {}, {}
    for epoch, res in per_epoch.items():
        summaries[epoch] = summarize(ps, res['stats'], res['blocks_on'],
                                     res['blocks_off'])
    pooled = {key: np.concatenate([res[key] for res in per_epoch.values()])
              for key in ('stats', 'blocks_on', 'blocks_off', 'panel')}
    summaries['all'] = summarize(ps, pooled['stats'], pooled['blocks_on'],
                                 pooled['blocks_off'])
    class_of = np.array([panel_class(sizes.get(int(v)))
                         for v in pooled['panel']])
    for name in [c[0] for c in PANEL_CLASSES] + [UNKNOWN_CLASS]:
        sel = class_of == name
        if sel.any():
            classes[name] = summarize(ps, pooled['stats'][sel],
                                      pooled['blocks_on'][sel],
                                      pooled['blocks_off'][sel])
            classes[name]['share_of_rows'] = float(sel.mean())
    report['statistics'] = {'per_epoch': summaries, 'by_panel_class': classes}

    # ---- consistency
    applied_all = pooled['stats'][:, col['applied']] == 1
    index_read = pooled['blocks_on'][:, 0]
    index_stored = pooled['blocks_off'][:, 0]
    floor_violations = int((applied_all & (
        index_read < np.minimum(m_floor, index_stored))).sum())
    consistency = {
        'floor_violations': floor_violations,
        'min_index_genes_read_applied': (int(index_read[applied_all].min())
                                         if applied_all.any() else None),
        'applied_rows_index_below_floor': int(
            (applied_all & (index_stored < m_floor)).sum()),
    }
    spot_checked = spot_static = spot_static_diff = 0
    spot_identity = spot_identity_diff = 0
    stale = draws_mismatch = keys_formula_mismatch = 0
    lengths_rows_mismatch = lengths_stats_mismatch = 0
    spot_examples = []
    keys = {}
    for epoch, res in per_epoch.items():
        checked = res['spot'] > 0
        spot_checked += int(checked.sum())
        static_rows = checked & res['spot_applied']
        spot_static += int(static_rows.sum())
        spot_static_diff += int((static_rows & (res['spot'] == 2)).sum())
        identity_rows = checked & ~res['spot_applied']
        spot_identity += int(identity_rows.sum())
        spot_identity_diff += int((identity_rows & (res['spot'] == 2)).sum())
        spot_examples += res['spot_diff'][:5]
        stale += int((res['stats'][:, col['epoch']] != epoch).sum())
        applied, T = subsampler.epoch_draws(rows, epoch)
        applied = np.asarray(applied, dtype=bool)
        T = np.asarray(T, dtype=np.int64)
        draws_mismatch += int((applied != (res['stats'][:, col['applied']]
                                           == 1)).sum())
        lengths_rows_mismatch += int((res['blocks_off'].sum(1) != L).sum())
        lengths_stats_mismatch += int(
            (res['stats'][:, col['read_genes_before']] != L).sum())
        # the sampler keys of the whole split (as training sorts it)
        t0 = time.time()
        full = np.asarray(cd_on.sampler_lengths(epoch))
        t_keys = time.time() - t0
        key_b = full[rows].astype(np.int64)
        formula = np.where(applied, (L * (T >> 21) + (1 << 31)) >> 32, L)
        keys_formula_mismatch += int((key_b != formula).sum())
        key_c = (np.where(applied, np.minimum(
            (S * (T >> 21) + (1 << 31)) >> 32, L), L)
            if S is not None else None)
        realized = res['blocks_on'].sum(1).astype(np.int64)
        app = applied & (key_b > 0)
        ratio = realized[app] / key_b[app]
        keys[epoch] = {
            'L': L, 'b': key_b, 'c': key_c, 'd': realized,
            'split_keys_keep': float(full.sum(dtype=np.int64)
                                     / max(int(lengths_all.sum(
                                         dtype=np.int64)), 1)),
            'split_keys_seconds': t_keys,
            'realized_over_key_b': (
                [float(ratio.mean()), float(np.quantile(ratio, 0.05)),
                 float(np.quantile(ratio, 0.95))] if ratio.size else None)}
    consistency.update({
        'spot_check_items': spot_checked,
        'spot_check_subsampled': spot_static,
        'spot_check_subsampled_differences': spot_static_diff,
        'spot_check_not_subsampled': spot_identity,
        'spot_check_not_subsampled_differences': spot_identity_diff,
        'spot_check_examples': [{'row': int(r), 'epoch': int(e), 'keys': d}
                                for r, e, d in spot_examples],
        'stale_epoch_items': stale,
        'draws_item_vs_vectorized_mismatches': draws_mismatch,
        'sampler_keys_vs_formula_mismatches': keys_formula_mismatch,
        'lengths_list_vs_rows_mismatches': lengths_rows_mismatch,
        'lengths_list_vs_read_genes_before_mismatches': lengths_stats_mismatch,
        's_lengths_list_mismatches': s_list_mismatches,
        's_lengths_source': s_source,
    })
    report['consistency'] = consistency
    report['sampler_keys'] = {
        str(e): {k: v for k, v in keys[e].items()
                 if k in ('split_keys_keep', 'split_keys_seconds',
                          'realized_over_key_b')} for e in keys}

    # ---- token use under trimmed masks
    collator = BlockMaskCollator(
        n_targets=mask['n_targets'], n_contexts=mask['n_contexts'],
        n_segments=data['n_segments'], seq_len_cell=seq_len_cell,
        seq_len_neighborhood=data['seq_len_neighborhood'],
        n_special_tokens=n_special,
        per_block_mask_ratio=mask['per_block_mask_ratio'],
        sample_segments=mask.get('sample_segments', False),
        sample_gene_masks=True,
        restrict_special_attention=mask.get('restrict_special_attention',
                                            False),
        special_token_pad_ratio=mask.get('special_token_pad_ratio', 0.0),
        pad_masks_to_batch_max=mask.get('pad_masks_to_batch_max', False),
        min_context_genes=int(mask.get('min_context_genes', 0)))
    batch_size = int(data['batch_size'])
    world = int(args.world_size)
    mult_max = int(data.get('mega_batch_mult_max', 1000))
    sim_batch, sim_world, megabatch, production_megabatch, span, sim_span = (
        sampler_simulation(n, n_split, batch_size, world, mult_max))
    production_like = sim_span <= SPAN_TOLERANCE * span
    draws = {'k_all': collator_draws(collator, False),
             'sample_segments': collator_draws(collator, True)}
    use = {'k_all': {}, 'sample_segments': {}}
    n_batches = 0
    for epoch, res in per_epoch.items():
        variants = {'off': (res['blocks_off'], keys[epoch]['L'])}
        for v in KEY_VARIANTS:
            key = keys[epoch]['L' if v == 'a' else v]
            if key is not None:
                variants[v] = (res['blocks_on'], key)
        for name, (blocks, key) in variants.items():
            batches = sampler_batches(key, seed, epoch, sim_world, sim_batch,
                                      megabatch)
            n_batches = len(batches)
            for mode, (k_probs, ratio_probs) in draws.items():
                use[mode].setdefault(name, []).append(token_use(
                    blocks, batches, k_probs, ratio_probs, collator.n_targets,
                    collator.min_context_genes))
    use_mean = {mode: {name: float(np.mean(v)) for name, v in table.items()}
                for mode, table in use.items()}
    report['token_use'] = {
        'per_epoch': use, 'mean': use_mean,
        'simulation': {'batch_size': sim_batch, 'world_size': sim_world,
                       'megabatch_rows': megabatch,
                       'training_world_size': world,
                       'training_megabatch_rows': production_megabatch,
                       'training_step_share_of_megabatch': span,
                       'step_share_of_megabatch': sim_span,
                       'production_like': bool(production_like),
                       'batches_per_epoch': n_batches,
                       'sample_segments': bool(collator.sample_segments),
                       'per_block_mask_ratio': collator.per_block_mask_ratio,
                       'n_targets': int(collator.n_targets),
                       'min_context_genes': int(collator.min_context_genes),
                       'config_pads_masks': bool(
                           collator.pad_masks_to_batch_max)}}

    # ---- CPU per item, 1 thread
    timing_rows = rows[np.unique(np.linspace(
        0, n - 1, num=min(args.timing_rows, n), dtype=np.int64))]
    cd_on.set_epoch(args.epochs[0])
    for cd in (cd_off, cd_on):     # warm the page cache
        for row in timing_rows:
            cd[int(row)]
    rounds = {'off': [], 'on': []}
    for _ in range(3):
        for name, cd in (('off', cd_off), ('on', cd_on)):
            t0 = time.perf_counter()
            for row in timing_rows:
                cd[int(row)]
            rounds[name].append((time.perf_counter() - t0)
                                / len(timing_rows) * 1e6)
    us_off, us_on = (float(np.median(rounds['off'])),
                     float(np.median(rounds['on'])))
    loader_workers = max(int(data.get('num_workers') or 1), 1)
    batch_seconds = batch_size * us_on * 1e-6 / loader_workers
    report['cpu'] = {'items': int(len(timing_rows)), 'us_per_item_off': us_off,
                     'us_per_item_on': us_on,
                     'increase': us_on / us_off - 1 if us_off else None,
                     'rounds_us': rounds, 'loader_workers': loader_workers,
                     'projected_batch_seconds': batch_seconds,
                     'baseline_s_per_it': args.baseline_s_per_it}

    # ---- gates
    gates = []
    differences = (floor_violations + spot_static_diff + spot_identity_diff
                   + stale + draws_mismatch + keys_formula_mismatch
                   + lengths_rows_mismatch + lengths_stats_mismatch
                   + (s_list_mismatches or 0))
    gates.append(gate(
        'floor and consistency', 'PASS' if differences == 0 else 'FAIL',
        f'{floor_violations} floor violations, {spot_static_diff} of '
        f'{spot_static} subsampled and {spot_identity_diff} of '
        f'{spot_identity} other spot-check items differ, {stale} stale '
        f'epochs, {draws_mismatch} draw / {keys_formula_mismatch} sampler-key '
        f'/ {lengths_rows_mismatch + lengths_stats_mismatch} lengths '
        f'mismatches' + (f', {s_list_mismatches} --s_lengths_list mismatches'
                         if s_list_mismatches else '')))
    # The recipe's masks: with sample_segments, else all cells
    mode = 'sample_segments' if collator.sample_segments else 'k_all'
    mode_text = ('with sample_segments' if collator.sample_segments
                 else 'all cells (no sample_segments)')
    off_ss, b_ss = use_mean[mode].get('off'), use_mean[mode].get('b')
    if off_ss is None or b_ss is None or not np.isfinite(off_ss + b_ss):
        gates.append(gate('token use', 'NOT EVALUATED',
                          'too few rows for one batch'))
    elif not production_like:
        gates.append(gate(
            'token use', 'NOT EVALUATED',
            f'{n:,} rows cannot form batches of {sim_batch} as alike as '
            f"training's (a step spans {sim_span:.2%} of a sorted megabatch, "
            f'training {span:.2%}): read at least '
            f'{math.ceil(sim_batch / span):,} rows (--max_rows); keys (b) '
            f'{mode_text} {b_ss:.3f}, without the option {off_ss:.3f}'))
    else:
        gates.append(gate(
            'token use', 'PASS' if b_ss >= USE_GATE * off_ss else 'FAIL',
            f'keys (b) {mode_text} {b_ss:.3f} vs {USE_GATE} x '
            f'{off_ss:.3f} = {USE_GATE * off_ss:.3f} without the option'))
    increase = report['cpu']['increase']
    gates.append(gate(
        'CPU per item', 'PASS' if increase <= CPU_GATE else 'FAIL',
        f'{us_off:.0f} -> {us_on:.0f} us per item ({increase:+.1%}; at most '
        f'{CPU_GATE:+.0%})'))
    if args.baseline_s_per_it:
        limit = BATCH_GATE * args.baseline_s_per_it
        gates.append(gate(
            'batch time', 'PASS' if batch_seconds <= limit else 'FAIL',
            f'{batch_size} x {us_on:.0f} us / {loader_workers} workers = '
            f'{batch_seconds:.3f} s per batch vs {BATCH_GATE} x '
            f'{args.baseline_s_per_it} s/it = {limit:.3f} s'))
    else:
        gates.append(gate(
            'batch time', 'NOT EVALUATED',
            f'projected {batch_seconds:.3f} s per batch; give '
            "--baseline_s_per_it (the baseline run's s/it in wandb)"))
    c_ss = use_mean[mode].get('c')
    if c_ss is None or b_ss is None or not np.isfinite(c_ss + b_ss):
        decision = 'keep keys (b): no S lengths for keys (c)'
    elif c_ss - b_ss >= S_KEYS_GAIN:
        decision = (f'adopt keys (c): {c_ss:.3f} vs {b_ss:.3f} {mode_text} '
                    f'(+{c_ss - b_ss:.3f} >= {S_KEYS_GAIN})')
    else:
        decision = (f'keep keys (b): (c) gives {c_ss:.3f} vs {b_ss:.3f} '
                    f'{mode_text} ({c_ss - b_ss:+.3f} < +{S_KEYS_GAIN})')
    report['gates'] = gates
    report['sampler_keys_decision'] = decision
    failed = [g for g in gates if g['status'] == 'FAIL']
    report['result'] = 'FAIL' if failed else 'PASS'
    report['seconds'] = time.time() - t_start

    # ---- print
    print('\nGene-panel subsampling dry run')
    print(f'  config: {report["config"]}')
    print(f'  TERRA: {report["terra"]}')
    print('  settings: ' + ', '.join(f'{k}={v}' for k, v in settings.items())
          + f', seed {seed}')
    print(f'  training split: {n_split:,} rows; sample: {n:,} evenly spaced '
          f'positions, epochs {list(args.epochs)}; layout {n_segments} x '
          f'{seq_len_cell} of segments of {stride} '
          f"({'compact' if cd_on.compact else 'padded'} rows)")
    print_table('Subsampling statistics (applied: share of rows; floor raised, '
                'keep fraction, emptied and short: per subsampled row; read '
                'kept: gene tokens read with / without; genes: mean gene '
                'tokens read per row)',
                [(f'epoch {e}', summaries[e]) for e in per_epoch]
                + [('all', summaries['all'])], SUMMARY_COLUMNS)
    print_table('By panel class (gene_panel_value; epochs pooled)',
                [(f"{name} ({classes[name]['share_of_rows']:.1%})",
                  classes[name]) for name in classes], SUMMARY_COLUMNS)
    print('\nConsistency')
    print(f"  floor violations: {floor_violations} (minimum index-cell genes "
          f"read in a subsampled row: "
          f"{consistency['min_index_genes_read_applied']}; floor "
          f"min({m_floor}, the cell's genes))")
    print(f'  spot check ({int(spot.sum()):,} rows per epoch): {spot_static_diff}'
          f' of {spot_static:,} subsampled items differ from the row with the '
          f'dropped genes removed statically; {spot_identity_diff} of '
          f'{spot_identity:,} other items differ from the row read without '
          'the option')
    for example in consistency['spot_check_examples']:
        print(f"    differs: row {example['row']}, epoch {example['epoch']}: "
              f"{example['keys']}")
    print(f'  items with another epoch than the dataset\'s: {stale}; '
          f'per-item vs vectorized draws: {draws_mismatch} mismatches; '
          f'sampler keys vs round(r * L): {keys_formula_mismatch}')
    print(f'  lengths list vs the rows read: {lengths_rows_mismatch}, vs '
          f'read_genes_before: {lengths_stats_mismatch} mismatches'
          + (f'; --s_lengths_list vs the rows: {s_list_mismatches}'
             if s_list_mismatches is not None else ''))
    for epoch in per_epoch:
        k = keys[epoch]
        ratio = k['realized_over_key_b']
        print(f"  epoch {epoch}: the training sampler keys keep "
              f"{k['split_keys_keep']:.3f} of the read gene tokens of the "
              f"split ({k['split_keys_seconds']:.1f} s)"
              + (f'; realized / key (b) of subsampled rows: mean '
                 f'{ratio[0]:.3f}, 5% {ratio[1]:.3f}, 95% {ratio[2]:.3f}'
                 if ratio else ''))
    print(f'\nCPU per item (1 thread, {len(timing_rows):,} items, median of '
          f'3 rounds): {us_off:.0f} us without, {us_on:.0f} us with the '
          f'option ({increase:+.1%}); projected batch time {batch_size} x '
          f'{us_on:.0f} us / {loader_workers} workers = {batch_seconds:.3f} s')
    sim = report['token_use']['simulation']
    print(f"\nToken use under trimmed masks (share of the read gene tokens "
          f"that are context or target; mean over epochs). The sampler on "
          f"the sample: batches of {sim_batch} x {sim_world} ranks from "
          f"megabatches of {megabatch:,} rows (a step spans {sim_span:.2%} of "
          f"a sorted megabatch); training: {world} ranks, megabatches of "
          f"{production_megabatch:,} rows ({span:.2%})"
          + ('' if production_like else
             ' -- NOT like training: read more rows')
          + (' -- the config pads masks instead (every gene token is used)'
             if sim['config_pads_masks'] else ''))
    if span > 1:
        print('  NOTE: a training step spans more than one sorted megabatch '
              '(a small split for this batch size and rank count), so the '
              'length-grouped sampler cannot group rows of similar length.')
    print(f"  {'sort keys':<48}{'all cells':>10}{'sample_segments':>17}")
    for name in ['off', *KEY_VARIANTS]:
        if name in use_mean['k_all']:
            label = (KEY_NAMES[name] if name == 'off'
                     else f'with the option, {KEY_NAMES[name]}')
            print(f"  {label:<48}{use_mean['k_all'][name]:>10.3f}"
                  f"{use_mean['sample_segments'][name]:>17.3f}")
    if S is not None:
        print(f'  S: {s_source}')
    print('\nGates')
    for g in gates:
        print(f"  [{g['status']}] {g['name']}: {g['detail']}")
    print(f'  sampler keys: {decision}')
    print(f"\nRESULT: {report['result']} ({len(failed)} of "
          f"{sum(g['status'] != 'NOT EVALUATED' for g in gates)} evaluated "
          f"gates failed; {report['seconds']:.0f} s)")
    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)),
                    exist_ok=True)
        with open(args.output_json, 'w') as f:
            json.dump(json_ready(report), f, indent=1)
        print(f'Wrote {args.output_json}')
    return 1 if failed else 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True,
                   help='Model config of the run (data.panel_subsample: true).')
    p.add_argument('--max_rows', type=int, default=200_000,
                   help='Evenly spaced positions of the training split read '
                        '(default 200,000; e.g. 5,000 for a quick run).')
    p.add_argument('--epochs', type=int, nargs='+', default=[0, 1],
                   help='Epochs to draw the sub-panels of (default 0 1).')
    p.add_argument('--spot_check_rows', type=int, default=2000,
                   help='Rows whose items are compared with the expected '
                        'ones, per epoch (default 2,000).')
    p.add_argument('--timing_rows', type=int, default=2000,
                   help='Items timed without and with the option (default '
                        '2,000).')
    p.add_argument('--num_workers', type=int,
                   default=min(16, os.cpu_count() or 1),
                   help='Worker processes reading the rows (default: '
                        'min(16, CPUs); 0: this process).')
    p.add_argument('--world_size', type=int, default=8,
                   help='Ranks (GPUs) of the training run, for the sampler '
                        'simulation (default 8).')
    p.add_argument('--baseline_s_per_it', type=float, default=None,
                   help="The baseline run's measured seconds per iteration "
                        '(wandb), for the batch-time gate.')
    p.add_argument('--s_lengths_list', default=None,
                   help='Lengths list of the full stored segments of the '
                        'cells read (e.g. ..._n_nonzero_tokens_train_10x512.'
                        'pkl), for the keys (c); checked against the sampled '
                        'rows (compact corpora) or used instead of them.')
    p.add_argument('--output_json', default=None,
                   help='Write the report (every number) to this file.')
    args = p.parse_args(argv)
    if args.max_rows < 1 or args.spot_check_rows < 0 or args.timing_rows < 1:
        p.error('--max_rows and --timing_rows must be >= 1, '
                '--spot_check_rows >= 0.')
    if args.num_workers < 0 or args.world_size < 1:
        p.error('--num_workers must be >= 0 and --world_size >= 1.')
    if len(set(args.epochs)) != len(args.epochs) or min(args.epochs) < 0:
        p.error('--epochs: distinct epochs >= 0.')
    return args


if __name__ == '__main__':
    sys.exit(main())
