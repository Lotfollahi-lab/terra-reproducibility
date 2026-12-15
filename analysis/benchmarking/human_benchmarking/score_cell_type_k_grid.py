"""
Cell-type identification scored with the k-grid protocol of the niche benchmark.

Same clustering as human_niche_benchmark/score_k_grid.py (scoring.scan_resolutions + score_k_grid.select): 15-NN graph
on the embedding (random_state 0), Leiden flavor igraph, n_iterations 2, random_state 0; upward scan on the 0.01
resolution grid (refined at 0.001, down to 1e-6 if the lowest resolution overshoots); per k the lowest resolution
giving exactly k clusters with > 100 cells, else the closest count (flagged, '‡' in the figure). NMI/ARI against the
cell-type label of the benchmark (cell_type_scoring.DATASETS: cell_type_key), on all labelled cells of the dataset.

k grid: K_GRID = 5, 10, 15, 20, 25. The datasets have 10-19 cell types with > 100 cells (Xenium eczema 19, CosMx NSCLC
10, Xenium pancreas 16, STARmap placenta 13), so the grid brackets every target from about half to about twice it,
with the same number of points (5) and spacing as the niche grid (3, 5, 10, 15, 20), shifted up by one step.

Embeddings (read only; the files of the cell-type benchmark):
    TERRA                  sb75 NicheJEPA/<d>_embedded_cell_type_01112025_081731_614.h5ad, cell_emb
    TERRA SSL fine-tuned   a16 recipe (lr 1e-3, LoRA alpha 16, EMA 0.996; selected by the niche benchmark's
                           configuration sweep on its non-paper datasets), no labels, fine-tuned on all cells of the
                           dataset; cell_emb. xhs1000-39b_1p, chl59-8b_1p: the niche benchmark's terra_ssl_a16 (same
                           cells); xhp1016-18b_1p, shp75-4b_1p: terra_ssl_cell_type.py (placenta: capped at 20 epochs like the
                           niche runs; the uncapped 66-epoch run is a diagnostic). The lr1e-5 recipe's runs are
                           kept as diagnostics (not plotted).
    CellPLM                sb75 CellPLM/<d>_embedded.h5ad, emb
    Nicheformer            sb75 nicheformer/<d>_embedded.h5ad, X_niche_embeddings
    scGPT-spatial          sb75 scGPT-spatial/<d>_embedded.h5ad, X
    scVI                   human_cell_type/scvi/<d>_scvi_embedded.h5ad, X_scVI (trained on the dataset, no labels)
Labels come from the TERRA file and every method is scored on its cells, so all methods see the same cells. The
TERRA pipeline drops 9 of the 203,316 labelled xhp1016-18b_1p cells, which the other methods embed; those 9 are left
out (n_cells_not_in_terra). Otherwise the cell sets are identical.

Writes artifacts/benchmarking/human_cell_type/k_grid/<dataset>_<method>_k_grid_{scan,scores}.csv; --plot writes
figures/cell_type_k_grid_{nmi,ari}.{svg,png,pdf} and cell_type_k_grid_scores.csv (bar = mean over the k grid, dots =
the 5 k).
    python score_cell_type_k_grid.py --index i     # one (method, dataset) pair, banksy environment (farm array 1-24)
    python score_cell_type_k_grid.py --plot
"""
import argparse
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE))
sys.path.append(str(HERE.parent / 'human_niche_benchmark'))
from cell_type_scoring import DATASETS as CT_DATASETS  # noqa: E402
import nature_style  # noqa: E402

K_GRID = [5, 10, 15, 20, 25]
REPO = HERE.parents[2]
CT_DIR = REPO / 'artifacts' / 'benchmarking' / 'human_cell_type'
OUT = CT_DIR / 'k_grid'
SB75 = Path('/nfs/team361/sb75/terra-reproducibility/artifacts/benchmarking')
NICHE = REPO / 'artifacts' / 'benchmarking' / 'human'
DATASETS = OrderedDict([('xhs1000-39b_1p', 'Xenium\n Eczema'), ('chl59-8b_1p', 'NanoString\n CosMx\n NSCLC'),
                        ('xhp1016-18b_1p', 'Xenium\n Developing\n Pancreas\n'),
                        ('shp75-4b_1p', 'STARmap\n Healthy\n Placenta\n')])
TERRA_FILE = SB75 / 'NicheJEPA' / '{d}_embedded_cell_type_01112025_081731_614.h5ad'


def ssl_file(d):
    if d in ('xhs1000-39b_1p', 'chl59-8b_1p'):
        return NICHE / 'terra_ssl_a16' / f'{d}_terra_ssl_a16_embedded_clustered.h5ad'
    if d == 'shp75-4b_1p':   # capped at 20 epochs, like the niche benchmark's runs (uncapped: 66 epochs, diagnostic)
        return CT_DIR / 'terra_ssl_a16_max20ep' / f'{d}_embedded.h5ad'
    return CT_DIR / 'terra_ssl_a16' / f'{d}_embedded.h5ad'


def ssl_context_file(d):
    if d in ('xhs1000-39b_1p', 'chl59-8b_1p'):
        return NICHE / 'terra_ssl_a16_context' / f'{d}_terra_ssl_a16_context_embedded_clustered.h5ad'
    return CT_DIR / 'terra_ssl_a16' / f'{d}_context_embedded.h5ad'


def ssl_lr1e5_file(d):
    if d in ('xhs1000-39b_1p', 'chl59-8b_1p'):   # the niche benchmark's runs (same cells)
        return NICHE / 'terra_ssl_lr1e-5' / f'{d}_terra_ssl_lr1e-5_embedded_clustered.h5ad'
    return CT_DIR / 'terra_ssl_lr1e-5' / f'{d}_embedded.h5ad'


# method slug, label, file (from dataset), obsm key
METHODS = [('terra', 'TERRA', lambda d: TERRA_FILE.with_name(TERRA_FILE.name.format(d=d)), 'cell_emb'),
           ('terra_ssl_lr1e-5', 'TERRA SSL fine-tuned (lr 1e-5)', ssl_lr1e5_file, 'cell_emb'),   # diagnostic (sweep)
           ('cellplm', 'CellPLM', lambda d: SB75 / 'CellPLM' / f'{d}_embedded.h5ad', 'emb'),
           ('nicheformer', 'Nicheformer', lambda d: SB75 / 'nicheformer' / f'{d}_embedded.h5ad', 'X_niche_embeddings'),
           ('scgpt-spatial', 'scGPT-spatial', lambda d: SB75 / 'scGPT-spatial' / f'{d}_embedded.h5ad', 'X'),
           ('scvi', 'scVI', lambda d: CT_DIR / 'scvi' / f'{d}_scvi_embedded.h5ad', 'X_scVI'),
           # diagnostic only (indices 25-28), not in the figures: the context encoder of the same fine-tuned models
           ('terra_ssl_a16_context', 'TERRA SSL fine-tuned (a16), context encoder', ssl_context_file, 'cell_emb')]
# diagnostic placenta runs of terra_ssl_cell_type.py (a16 seeds): indices 29-30, placenta only
DIAGNOSTIC_RUNS = [(f'terra_ssl_{r}', f'TERRA SSL fine-tuned ({r})', f'shp75-4b_1p') for r in ['a16_seed1', 'a16_seed2']]
DIAGNOSTIC = ({'TERRA SSL fine-tuned (lr 1e-5)', 'TERRA SSL fine-tuned (a16), context encoder'}
              | {label for _, label, _ in DIAGNOSTIC_RUNS})
# HEIST (indices 31-34): the niche benchmark's HEIST embeddings for eczema and NSCLC (same cells), and
# run_heist_cell_type.py for pancreas and placenta; not in the main figures, only in the separate
# figures/with_heist/ version (--plot --with_heist)
def heist_file(d):
    if d in ('xhs1000-39b_1p', 'chl59-8b_1p'):
        return NICHE / 'heist' / f'{d}_heist_embedded_clustered.h5ad'
    return CT_DIR / 'heist' / f'{d}_heist_embedded.h5ad'


HEIST = ('heist', 'HEIST', heist_file, 'X_heist')
# Colours: the original figure's Set2 order (TERRA, CellPLM, Nicheformer, scGPT-spatial, scVI), fine-tuned TERRA added
COLORS = {'HEIST': '#b3b3b3',
          'TERRA': '#66c2a5', 'TERRA SSL fine-tuned': '#1f7a5c', 'CellPLM': '#fc8d62', 'Nicheformer': '#8da0cb',
          'scGPT-spatial': '#e78ac3', 'scVI': '#a6d854'}
PAIRS = [(m, d) for m in METHODS for d in DATASETS]
PAIRS += [((slug, label, lambda d, slug=slug: CT_DIR / slug / f'{d}_embedded.h5ad', 'cell_emb'), d)
          for slug, label, d in DIAGNOSTIC_RUNS]
PAIRS += [(HEIST, d) for d in DATASETS]


# TERRA SSL fine-tuned, figure version (indices 35-38): a16 recipe, selected by the niche benchmark's configuration
# sweep (highest mean k-grid NMI on its 4 non-paper datasets; rule fixed before the results)
SSL = ('terra_ssl_a16', 'TERRA SSL fine-tuned', ssl_file, 'cell_emb')
PAIRS += [(SSL, d) for d in DATASETS]
# diagnostic (index 39): the placenta a16 run without the 20-epoch cap (66 epochs, 7,392 steps), the plotted placenta
# SSL model before the cap was added; its scores are the ones computed for index 38 at the time
SSL_66EP = ('terra_ssl_a16_66ep', 'TERRA SSL fine-tuned (a16, 66 epochs)',
            lambda d: CT_DIR / 'terra_ssl_a16' / f'{d}_embedded.h5ad', 'cell_emb')
PAIRS += [(SSL_66EP, 'shp75-4b_1p')]
DIAGNOSTIC = DIAGNOSTIC | {SSL_66EP[1]}
# label of each result file's slug (files written before a relabelling carry the old label)
SLUG_LABEL = {m[0]: m[1] for m in METHODS + [HEIST, SSL, SSL_66EP]} | {slug: label for slug, label, _ in DIAGNOSTIC_RUNS}

# Supplementary fine-label panel (--fine): the finest annotation of the two datasets that have one, 35-36 types with
# > 100 cells each; k grid 10-50 brackets that from about a quarter to about 1.4 times. Eczema 'Nonspecific' cells
# (2,516; no cell type) are left out. Methods: the plotted ones (and HEIST, --with_heist). Results in k_grid_fine/.
FINE = {'xhs1000-39b_1p': ('cell_type', ['Nonspecific']), 'xhp1016-18b_1p': ('annotation_fine5', [])}
FINE_K_GRID = [10, 20, 30, 40, 50]
FINE_PAIRS = [(m, d) for m, d in PAIRS if d in FINE and m[1] not in DIAGNOSTIC]
FINE_MODE = False


def use_fine_labels():
    global K_GRID, OUT, DATASETS, PAIRS, FINE_MODE
    K_GRID, OUT, FINE_MODE = FINE_K_GRID, CT_DIR / 'k_grid_fine', True
    DATASETS = OrderedDict((d, lab) for d, lab in DATASETS.items() if d in FINE)
    PAIRS = FINE_PAIRS


def cell_ids(a):
    return (a.obs['cell_id'] if 'cell_id' in a.obs else a.obs_names.to_series()).astype(str).values


def score(index):
    import anndata as ad
    import scanpy as sc
    import scoring
    from score_k_grid import select
    scoring.check_environment()
    (slug, label, path_of, key), dataset = PAIRS[index - 1]
    path = path_of(dataset)
    if not path.exists():
        print(f'{label} / {dataset}: {path} missing, skipped.')
        return
    ref = ad.read_h5ad(TERRA_FILE.with_name(TERRA_FILE.name.format(d=dataset)), backed='r')
    label_key, excluded = FINE[dataset] if FINE_MODE else (CT_DATASETS[dataset]['cell_type_key'], [])
    labels = pd.Series(ref.obs[label_key].astype(str).values, index=cell_ids(ref))
    ref.file.close()
    labels = labels[~labels.isin(excluded)]
    if labels.isin(['nan', 'None']).any() or labels.index.duplicated().any():
        raise ValueError(f'{dataset}: unlabelled or duplicated cells in the TERRA file.')
    a = ad.read_h5ad(path, backed='r')
    ids = cell_ids(a)
    if not set(labels.index) <= set(ids) or len(set(ids)) != len(ids):
        raise ValueError(f'{label} / {dataset}: {len(ids)} cells, TERRA file {len(labels)}; TERRA cells missing.')
    keep = np.isin(ids, labels.index)   # the TERRA cells (xhp1016-18b_1p: the other methods have 9 more)
    n_dropped = int((~keep).sum())
    emb = np.asarray(a.obsm[key], dtype=np.float32)[keep]
    ids = ids[keep]
    a.file.close()
    adata = sc.AnnData(obs=pd.DataFrame({'niche_gt': labels.loc[ids].values}, index=ids), obsm={key: emb})
    n_target = int((adata.obs['niche_gt'].value_counts() > scoring.MIN_CLUSTER_CELLS).sum())
    print(f'{label} / {dataset}: {adata.n_obs} cells, {key} {emb.shape[1]}-d, {n_target} types with > '
          f'{scoring.MIN_CLUSTER_CELLS} cells', flush=True)
    sc.pp.neighbors(adata, n_neighbors=scoring.N_LATENT_NEIGHBORS, use_rep=key, key_added='nn', random_state=0)
    scan = scoring.scan_resolutions(adata, 'nn', K_GRID)
    selected = select(scan, K_GRID)
    for df in (scan, selected):
        df.insert(0, 'method', label)
        df.insert(1, 'dataset', dataset)
        df['n_target'] = n_target
        df['n_cells'] = adata.n_obs
        df['n_cells_not_in_terra'] = n_dropped
    OUT.mkdir(parents=True, exist_ok=True)
    scan.to_csv(OUT / f'{dataset}_{slug}_k_grid_scan.csv', index=False)
    selected.to_csv(OUT / f'{dataset}_{slug}_k_grid_scores.csv', index=False)
    print(selected[['k', 'leiden_resolution', 'n_niches', 'n_clusters_all', 'NMI', 'ARI', 'matched']].round(3)
          .to_string(index=False))


def plot(with_heist=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.lines import Line2D
    frames = []
    for p in sorted(OUT.glob('*_k_grid_scores.csv')):
        d = next(d for d in DATASETS if p.name.startswith(d + '_'))
        slug = p.name[len(d) + 1:-len('_k_grid_scores.csv')]
        frames.append(pd.read_csv(p).assign(method=SLUG_LABEL[slug]))
    df = pd.concat(frames, ignore_index=True)
    diagnostic = df[df["method"].isin(DIAGNOSTIC)]
    df = df[~df["method"].isin(DIAGNOSTIC | (set() if with_heist else {'HEIST'}))].copy()
    order = [m[1] for m in METHODS[:1] + [SSL] + METHODS[1:] + [HEIST] if m[1] in set(df['method'])]
    df['dataset_label'] = pd.Categorical(df['dataset'].map(DATASETS), categories=list(DATASETS.values()))
    df['method'] = pd.Categorical(df['method'], categories=order)
    fig_dir = CT_DIR / 'figures' / (('fine_labels' if FINE_MODE else '') + ('_' if FINE_MODE and with_heist else '')
                                    + ('with_heist' if with_heist else ''))
    fig_dir.mkdir(parents=True, exist_ok=True)
    df.drop(columns='dataset_label').to_csv(fig_dir / 'cell_type_k_grid_scores.csv', index=False)
    means = df.groupby(['dataset', 'method'], observed=True)[['NMI', 'ARI']].mean().unstack('method').round(3)
    print(means.to_string())
    if len(diagnostic):
        print("Diagnostic (not plotted):")
        print(diagnostic.groupby(["dataset", "method"])[["NMI", "ARI"]].mean().round(3).to_string())
    unmatched = df[~df['matched'].astype(bool)]
    if len(unmatched):
        print('Not reached exactly (closest count scored):')
        print(unmatched[['method', 'dataset', 'k', 'n_niches']].to_string(index=False))
    palette = {m: COLORS[m] for m in order}
    sns.set(style='white')
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.linewidth': 0.8, 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'svg.fonttype': 'none'})
    for metric in ['NMI', 'ARI']:
        fig, ax = plt.subplots(figsize=(6.2, 2.4))
        sns.barplot(x='dataset_label', y=metric, hue='method', data=df, palette=palette, dodge=True, errorbar=None,
                    width=0.8, edgecolor='black', linewidth=0.85, ax=ax)
        sns.stripplot(x='dataset_label', y=metric, hue='method', data=df, dodge=True, jitter=False, size=2.5,
                      marker='o', edgecolor='black', linewidth=0.45, alpha=0.75, palette=palette, ax=ax)
        if ax.legend_ is not None:
            ax.legend_.remove()
        handles = [Line2D([0], [0], marker='o', linestyle='', color='w', label=m, markerfacecolor=palette[m],
                          markeredgecolor='black', markersize=4.5) for m in order]
        ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.42), ncol=len(handles),
                  frameon=False, handletextpad=0.4, columnspacing=1.0)
        ax.set_title(f'{metric} per Dataset (k-grid: k = {", ".join(map(str, K_GRID))})', pad=3)
        ax.set_xlabel('')
        for i in range(len(DATASETS) - 1):
            ax.axvline(i + 0.5, color='black', linestyle='--', linewidth=0.9, zorder=0)
        missing = [(m, d) for m in order for d in DATASETS if not ((df['method'] == m) & (df['dataset'] == d)).any()]
        note = 'Bar: mean over the k grid; dots: the 5 k (Leiden, clusters with > 100 cells counted).'
        if FINE_MODE:
            note += (' Fine labels: eczema cell_type (40 types, Nonspecific cells left out), pancreas '
                     'annotation_fine5 (40 types); 35 and 36 with > 100 cells.')
        if with_heist:
            note += (' HEIST: the niche benchmark runs for eczema and NSCLC (same cells); pancreas and placenta '
                     'run on the cell-type sections (613 of the 946 placenta genes in its vocabulary).')
        if missing:
            note += ' Not yet scored: ' + ', '.join(f'{m} ({d})' for m, d in missing) + '.'
        import textwrap
        ax.text(0.5, -0.62, '\n'.join(textwrap.wrap(note, 150)), fontsize=6, color='0.35', ha='center', va='top',
                transform=ax.transAxes)
        sns.despine(ax=ax, top=True, right=True)
        ax.set_xlim(-0.45, len(DATASETS) - 0.55)
        plt.tight_layout(pad=0.01)
        plt.subplots_adjust(bottom=0.36)
        for ext in ('svg', 'png', 'pdf'):
            nature_style.finalize(plt.gcf())
            plt.savefig(fig_dir / f'cell_type_k_grid_{metric.lower()}.{ext}', dpi=300, bbox_inches='tight')
        plt.close(fig)
    print(f'Wrote {fig_dir}/cell_type_k_grid_{{nmi,ari}}.svg/.png/.pdf')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    p.add_argument('--index', type=int, help=f'1-based (method, dataset) pair, 1-{len(PAIRS)}.')
    p.add_argument('--plot', action='store_true')
    p.add_argument('--with_heist', action='store_true', help='separate figure with HEIST (figures/with_heist/)')
    p.add_argument('--fine', action='store_true', help='fine-label panel (eczema, pancreas; k_grid_fine/, '
                   f'figures/fine_labels/; --index 1-{len(FINE_PAIRS)})')
    a = p.parse_args()
    if a.fine:
        use_fine_labels()
    plot(a.with_heist) if a.plot else score(a.index)
