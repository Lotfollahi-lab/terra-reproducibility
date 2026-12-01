"""
Collect the SSL fine-tuning sweep (terra_ssl_sweep.py) into one table and per-epoch plots.

For every config: collapse statistics (mean pairwise cosine, effective rank, 15-NN cell-type accuracy on 1000 cells)
of the EMA target encoder and the context encoder at every evaluated epoch, relative to the pretrained model
(epoch 0). A config counts as collapsed when, on the held-out section and for either encoder at the last epoch,
the mean pairwise cosine is at least 0.9 or the 15-NN accuracy is more than 0.1 below the pretrained model.

Writes to <sweep folder>/summary/: sweep_metrics.csv (all rows), sweep_summary.csv (one row per config, epoch 20,
held-out cells) and sweep_{cell_emb,spatial_cell_emb}.png (cosine, rank, accuracy per epoch; held-out cells).

Usage (any environment with pandas and matplotlib):
    python collect_ssl_sweep.py [--sweep /lustre/scratch126/cellgen/lotfollahi/$USER/ssl_sweep]
"""
import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

MAX_COS = 0.9
ACC_DROP = 0.1
STATS = [('mean_cos', 'Mean pairwise cosine'), ('eff_rank', 'Effective rank'), ('knn15_acc', '15-NN cell-type acc.')]


def load(sweep):
    frames, settings = [], {}
    for d in sorted(sweep.glob('lr*')):
        if d.name.endswith('_smoke') or not (d / 'metrics.csv').exists():
            continue
        frames.append(pd.read_csv(d / 'metrics.csv'))
        settings[d.name] = json.load(open(d / 'settings.json')) if (d / 'settings.json').exists() else {}
    return pd.concat(frames, ignore_index=True), settings


def summarise(df, embedding):
    held = df[(df['cells'] == 'held_out') & (df['embedding'] == embedding)]
    rows = []
    for config, g in held.groupby('config', sort=False):
        base = g[g['encoder'] == 'pretrained'].iloc[0]
        last_epoch = g['epoch'].max()
        row = dict(config=config, last_epoch=last_epoch, pretrained_cos=base['mean_cos'],
                   pretrained_rank=base['eff_rank'], pretrained_acc=base['knn15_acc'])
        stable = True
        for enc in ['ema', 'context']:
            last = g[(g['encoder'] == enc) & (g['epoch'] == last_epoch)].iloc[0]
            row.update({f'{enc}_cos': last['mean_cos'], f'{enc}_rank': last['eff_rank'],
                        f'{enc}_acc': last['knn15_acc'],
                        f'{enc}_min_rank': g[g['encoder'] == enc]['eff_rank'].min()})
            stable &= (last['mean_cos'] < MAX_COS and last['knn15_acc'] >= base['knn15_acc'] - ACC_DROP)
        row['stable'] = stable
        rows.append(row)
    return pd.DataFrame(rows)


def plot(df, summary, embedding, path):
    held = df[(df['cells'] == 'held_out') & (df['embedding'] == embedding)]
    lrs = sorted(held['config'].str.extract(r'lr([^_]+)_')[0].astype(float).unique(), reverse=True)
    fig, axes = plt.subplots(len(lrs), 6, figsize=(20, 3.0 * len(lrs)), sharex=True, squeeze=False)
    stable = set(summary.loc[summary['stable'], 'config'])
    for r, lr in enumerate(lrs):
        sub = held[held['config'].str.startswith(f'lr{lr:g}_') | held['config'].str.startswith(f'lr{lr}_')]
        for c, (enc, (stat, label)) in enumerate([(e, s) for e in ['ema', 'context'] for s in STATS]):
            ax = axes[r, c]
            for config, g in sub.groupby('config', sort=True):
                base = g[g['encoder'] == 'pretrained']
                run = pd.concat([base, g[g['encoder'] == enc]]).sort_values('epoch')
                name = config.split('_', 1)[1]
                ax.plot(run['epoch'], run[stat], marker='o', markersize=2.5,
                        linewidth=1.8 if config in stable else 0.9,
                        linestyle='-' if config in stable else '--', label=name + (' (stable)' if config in stable else ''))
            ax.set_title(f'lr {lr:g}, {enc} enc.: {label}', fontsize=8)
            if r == len(lrs) - 1:
                ax.set_xlabel('Epoch (0 = pretrained)')
            ax.tick_params(labelsize=7)
            for side in ['top', 'right']:
                ax.spines[side].set_visible(False)
        axes[r, -1].legend(fontsize=6, frameon=False, bbox_to_anchor=(1.02, 1), loc='upper left')
    fig.suptitle(f'TERRA SSL fine-tuning sweep, eczema, held-out section ({embedding}); '
                 'solid = stable, dashed = collapsed', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sweep', type=Path,
                        default=Path(f"/lustre/scratch126/cellgen/lotfollahi/{os.environ['USER']}/ssl_sweep"))
    args = parser.parse_args()
    df, _ = load(args.sweep)
    out = args.sweep / 'summary'
    out.mkdir(exist_ok=True)
    df.to_csv(out / 'sweep_metrics.csv', index=False)
    summaries = []
    for embedding in ['cell_emb', 'spatial_cell_emb']:
        s = summarise(df, embedding)
        plot(df, s, embedding, out / f'sweep_{embedding}.png')
        summaries.append(s.assign(embedding=embedding))
    summary = pd.concat(summaries, ignore_index=True)
    summary.round(4).to_csv(out / 'sweep_summary.csv', index=False)
    cols = ['config', 'pretrained_rank', 'ema_rank', 'context_rank', 'pretrained_acc', 'ema_acc', 'context_acc',
            'ema_cos', 'context_cos', 'stable']
    for embedding, s in zip(['cell_emb', 'spatial_cell_emb'], summaries):
        print(f'\n== {embedding} (held-out section, epoch {s["last_epoch"].max()})')
        print(s.sort_values('context_acc', ascending=False)[cols].round(3).to_string(index=False))
    print(f'\nWrote {out}')


if __name__ == '__main__':
    main()
