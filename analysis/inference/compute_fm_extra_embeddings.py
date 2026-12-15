"""
CIFM, SToFM, AIDO.Tissue and TERRA SSL embeddings of the held-out xhs AnnData (eczema + psoriasis Xenium) for the
xhs tasks (niche label transfer), with the human niche benchmark's own method scripts, unchanged
(analysis/benchmarking/human_niche_benchmark/run_{cifm,stofm,aido_tissue,terra_ssl}.py on branch
human-niche-benchmark), so each method runs exactly as in the niche benchmark.

The benchmark scripts read their data with bench_utils.load_benchmark_dataset and map gene symbols to Ensembl IDs
with bench_utils.ensembl_ids. Both are replaced in the method's module by functions for the held-out AnnData:

- cells: every cell of the held-out AnnData, raw counts (X), spatial coordinates in micrometres (obsm['spatial']);
  section = sample_id (79 samples), as in compute_baseline_embeddings.py (no cell gets neighbours from another
  sample); obs_names = cell_id; niche19 as obs['niche_gt'] (only used for the run info, never by the methods).
- Ensembl IDs: from the eczema benchmark files (xhs1000-39b_1p silver var, as for the niche benchmark), else from
  TERRA-96M's ensembl_dictionary.pkl; genes in neither get a placeholder that matches no model gene (reported).

Embedding key: the one scored in the niche benchmark (X_cifm, X_stofm, X_aido_tissue, neighborhood_emb).
TERRA SSL: self-supervised fine-tuning on all held-out cells without labels (transductive, as in the niche
benchmark), recipe given with --recipe.

--part i --n_parts N embeds only the samples of part i (samples assigned largest first to the part with the fewest
cells), for methods that need longer than the queue walltime on all cells (AIDO.Tissue); every method processes
sections independently, so parts give the same embedding. --merge concatenates the parts.

Output, as for the other baselines (compute_baseline_embeddings.py):
  <output_dir>/<name>_emb.npy and <output_dir>/<name>_cell_ids.npy (cells in the order of the source AnnData),
  name = cifm, stofm, aido-tissue, terra-ssl; sliced into the task folds with
  analysis/finetune/transfer_embeddings_between_splits.py.

Usage (in the method's environment, GPU; see compute_fm_extra_embeddings.sh):
    python analysis/inference/compute_fm_extra_embeddings.py --method cifm
    python analysis/inference/compute_fm_extra_embeddings.py --method aido_tissue --part 1 --n_parts 4
    python analysis/inference/compute_fm_extra_embeddings.py --method aido_tissue --merge --n_parts 4
    python analysis/inference/compute_fm_extra_embeddings.py --method terra_ssl --recipe a16
"""

import argparse
import importlib
import json
import os
import pickle
import sys
from pathlib import Path

NICHE_BENCHMARK_DIR = '/nfs/team361/me13/terra-reproducibility/analysis/benchmarking/human_niche_benchmark'
SOURCE = '/nfs/team361/am84/TERRA/data/xhs/xhs_harmonized_nemo_heldout.h5ad'
WORK_DIR = '/lustre/scratch126/cellgen/lotfollahi/me13/xhs_task_embeddings'
OUTPUT_DIR = '/nfs/team361/me13/TERRA/data/xhs'
TERRA_ENSEMBL = '/nfs/team361/sb75/terra-reproducibility/artifacts/models/01112025_081731_614/ensembl_dictionary.pkl'
GENE_SOURCE_DATASET = 'xhs1000-39b_1p'
DATASET = 'xhs_heldout'
METHODS = {  # method -> (benchmark script module, output name, embedding key)
    'cifm': ('run_cifm', 'cifm', 'X_cifm'),
    'stofm': ('run_stofm', 'stofm', 'X_stofm'),
    'aido_tissue': ('run_aido_tissue', 'aido-tissue', 'X_aido_tissue'),
    'terra_ssl': ('run_terra_ssl', 'terra-ssl', 'neighborhood_emb'),
}
SAMPLE_KEY = 'sample_id'
LABEL_KEY = 'niche19'
PATIENT_KEY = 'Sanger patient ID'


def dataset_name(args):
    return DATASET + (f'_part{args.part}of{args.n_parts}' if args.part else '')


def part_samples(obs, n_parts):
    """{sample: part (1-based)}: largest sample first into the part with the fewest cells."""
    sizes = obs[SAMPLE_KEY].astype(str).value_counts()
    load = [0] * n_parts
    out = {}
    for sample, n in sorted(sizes.items(), key=lambda x: (-x[1], x[0])):
        p = min(range(n_parts), key=lambda i: (load[i], i))
        out[sample] = p + 1
        load[p] += int(n)
    return out


EDGE_OFFSET_UM = 100.0
MIN_TERRA_CELLS = 11   # TERRA's tokenization: 10 spatial neighbours per cell, so at least 11 cells per section


def merge_small_samples(adata, section_key):
    """A sample with fewer than MIN_TERRA_CELLS cells (the held-out AnnData has one, BK30_Lesional
    Baseline, 1 cell) joins the largest sample of its slide (cell_id prefix <dataset_id>_batch<k>: same coordinate
    system), so its neighbours are the cells around it on that slide; all other samples stay their own section.
    If no other sample is on its slide (the case for BK30_Lesional Baseline, the only cell of dataset 1010), it joins
    the largest sample of the same patient, placed 100 um beyond that sample's upper bounding-box corner (in memory
    only): outside the tissue, so it is unlikely to enter real cells' neighbourhoods, while the sample's spatial extent
    (which SToFM's sub-slice grid depends on) barely changes. Used for the methods that need several cells per section
    (TERRA SSL and AIDO.Tissue: 11 for their 10 neighbours; SToFM: PCA on the section's cells). Applied after the
    AIDO.Tissue part split, which assigns parts from the original samples (BK30_Lesional Baseline and BK30_Day 14 are
    both in part 2 of 4)."""
    import numpy as np
    import pandas as pd
    sections = adata.obs[section_key].astype(str)
    slides = adata.obs['cell_id'].astype(str).str.split('_').str[:2].str.join('_')
    patients = adata.obs[PATIENT_KEY].astype(str)
    counts = sections.value_counts()
    small = counts.index[counts < MIN_TERRA_CELLS]
    if not len(small):
        return
    merged = sections.copy()
    for s in small:
        mask = (sections == s).values
        slide = slides[mask].iloc[0]
        on_slide = sections[(slides == slide) & ~sections.isin(small)].value_counts()
        if len(on_slide):
            target = on_slide.index[0]
            how = f'slide {slide}'
        else:
            patient = patients[mask].iloc[0]
            same_patient = sections[(patients == patient) & ~sections.isin(small)].value_counts()
            if not len(same_patient):
                raise ValueError(f'Sample {s} has no other sample on its slide or of its patient.')
            target = same_patient.index[0]
            xy = adata.obsm['spatial']
            corner = xy[(sections == target).values].max(axis=0) + EDGE_OFFSET_UM
            xy[mask] = corner + 10.0 * np.arange(mask.sum())[:, None]
            how = f'patient {patient}; no other sample on slide {slide}; placed at {corner.round(1)} beside {target}'
        merged[mask] = target
        print(f'Small sample {s} ({counts[s]} cells) joins {target} ({how})', flush=True)
    adata.obs[section_key] = pd.Categorical(merged)
    left = adata.obs[section_key].value_counts()
    if (left < MIN_TERRA_CELLS).any():
        raise ValueError(f'Sections still below {MIN_TERRA_CELLS} cells: {dict(left[left < MIN_TERRA_CELLS])}')


def make_loader(args, bench_utils):
    import anndata as ad
    import numpy as np
    import pandas as pd

    def load(name, subsample=None, seed=0):
        adata = ad.read_h5ad(SOURCE)
        for key in list(adata.layers):
            del adata.layers[key]
        for key in [k for k in adata.obsm if k != 'spatial']:
            del adata.obsm[key]
        adata.obs_names = adata.obs['cell_id'].astype(str).values
        if not adata.obs_names.is_unique:
            raise ValueError('cell_id is not unique.')
        if args.part:
            parts = part_samples(adata.obs, args.n_parts)
            keep = adata.obs[SAMPLE_KEY].astype(str).map(parts).values == args.part
            adata = adata[keep].copy()
            print(f'Part {args.part} of {args.n_parts}: {adata.obs[SAMPLE_KEY].nunique()} samples, '
                  f'{adata.n_obs} cells', flush=True)
        adata.obs[bench_utils.SECTION_KEY] = pd.Categorical(adata.obs[SAMPLE_KEY].astype(str))
        adata.obs['niche_gt'] = pd.Categorical(adata.obs[LABEL_KEY].astype(str))
        adata.obsm['spatial'] = np.asarray(adata.obsm['spatial'], dtype=float)
        if subsample is not None and subsample < adata.n_obs:   # smoke tests only
            rng = np.random.default_rng(seed)
            adata = adata[np.sort(rng.choice(adata.n_obs, subsample, replace=False))].copy()
        if args.method in ('terra_ssl', 'stofm', 'aido_tissue'):
            merge_small_samples(adata, bench_utils.SECTION_KEY)
        adata.uns['benchmark'] = dict(dataset_name=name, niche_key=LABEL_KEY,
                                      n_target_clusters=bench_utils.n_target_clusters(adata), spot_size=20)
        return adata
    return load


def make_ensembl_ids(bench_utils, report):
    import numpy as np
    silver = {}
    names = None

    def ensembl_ids(_dataset_name, gene_names):
        nonlocal silver, names
        if not silver:
            folder = Path(bench_utils.SILVER_FOLDER_PATH) / GENE_SOURCE_DATASET
            silver = {g: e for g, e in zip(*_silver_var(folder, bench_utils))}
        with open(TERRA_ENSEMBL, 'rb') as f:
            terra = pickle.load(f)
        out, sources = [], {'benchmark files': 0, 'TERRA dictionary': 0, 'unmapped': []}
        for g in gene_names:
            if g in silver:
                out.append(silver[g]); sources['benchmark files'] += 1
            elif g in terra:
                out.append(terra[g]); sources['TERRA dictionary'] += 1
            else:
                out.append(f'UNMAPPED_{g}'); sources['unmapped'].append(g)
        report.update(sources)
        print(f'Ensembl IDs: {sources["benchmark files"]} from the benchmark files, {sources["TERRA dictionary"]} '
              f'from the TERRA dictionary, {len(sources["unmapped"])} unmapped {sources["unmapped"]}', flush=True)
        return np.array(out)
    return ensembl_ids


def _silver_var(folder, bench_utils):
    import anndata as ad
    cfg = bench_utils.DATASETS[GENE_SOURCE_DATASET]
    genes, ids = [], []
    for file in sorted(folder.glob('*.h5ad')):
        if any(p in file.name for p in cfg['file_patterns']):
            var = ad.read_h5ad(file, backed='r').var
            genes += var.index.astype(str).tolist()
            ids += var['ensembl_id'].astype(str).tolist()
    return genes, ids


def run(args):
    os.environ['BENCH_FINAL_OUTPUT_DIR'] = WORK_DIR
    os.environ.pop('BENCH_OUTPUT_DIR', None)
    sys.path.insert(0, NICHE_BENCHMARK_DIR)
    import bench_utils
    module_name, _, _ = METHODS[args.method]
    module = importlib.import_module(module_name)
    report = {}
    module.load_benchmark_dataset = make_loader(args, bench_utils)
    module.ensembl_ids = make_ensembl_ids(bench_utils, report)
    name = dataset_name(args)
    if args.method == 'terra_ssl':
        ns = argparse.Namespace(dataset=name, batch_size=128, model_dir=None, encoder='target', recipe=args.recipe,
                                ssl_batch_size=module.BATCH_SIZE, max_epochs=module.MAX_EPOCHS, smoke=args.subsample or 0)
    else:
        ns = argparse.Namespace(dataset=name, subsample=args.subsample)
        if args.method == 'cifm':
            ns.max_tile_cells = module.MAX_TILE_CELLS
        elif args.method == 'stofm':
            ns.batch_size = module.BATCH_SIZE
        elif args.method == 'aido_tissue':
            ns.num_workers = module.NUM_WORKERS
    print(f'{args.method}: {module.__file__} with {vars(ns)}', flush=True)
    module.main(ns)
    if args.method != 'terra_ssl' or not args.subsample:
        export(args, extra=dict(ensembl_sources={k: (v if isinstance(v, int) else len(v)) for k, v in report.items()},
                                unmapped_genes=report.get('unmapped', [])))


def embedded_file(args, name):
    method_dir = Path(WORK_DIR) / _method_dir(args)
    name = name + (f'_sub{args.subsample}' if args.subsample and args.method != 'terra_ssl' else '')
    return method_dir / f'{name}_{_method_dir(args)}_embedded.h5ad'


def _method_dir(args):
    if args.method == 'terra_ssl':
        return f'terra_ssl_{args.recipe}' if args.recipe != 'repo' else 'terra_ssl'
    return args.method


def export(args, extra=None):
    """<name>_emb.npy / <name>_cell_ids.npy in the order of the source AnnData (all parts merged)."""
    import anndata as ad
    import numpy as np
    _, out_name, emb_key = METHODS[args.method]
    if args.part:   # parts are merged by --merge
        return
    names = ([dataset_name(argparse.Namespace(part=i, n_parts=args.n_parts)) for i in range(1, args.n_parts + 1)]
             if args.merge else [dataset_name(args)])
    embs, ids = [], []
    for n in names:
        a = ad.read_h5ad(embedded_file(args, n), backed='r')
        embs.append(np.asarray(a.obsm[emb_key], dtype=np.float32))
        ids.append(a.obs_names.astype(str).to_numpy())
    emb, cell_ids = np.concatenate(embs), np.concatenate(ids)
    src_ids = ad.read_h5ad(SOURCE, backed='r').obs['cell_id'].astype(str).to_numpy()
    if args.subsample:
        src_ids = src_ids[np.isin(src_ids, cell_ids)]
    if len(cell_ids) != len(src_ids) or set(cell_ids) != set(src_ids):
        raise ValueError(f'Embedded cells ({len(cell_ids)}) differ from the source cells ({len(src_ids)}).')
    pos = {c: i for i, c in enumerate(cell_ids)}
    order = np.array([pos[c] for c in src_ids])
    out_dir = Path(args.output_dir)
    suffix = f'_sub{args.subsample}' if args.subsample else ''
    np.save(out_dir / f'{out_name}{suffix}_emb.npy', emb[order])
    np.save(out_dir / f'{out_name}{suffix}_cell_ids.npy', src_ids.astype(object), allow_pickle=True)
    info = dict(method=args.method, recipe=args.recipe if args.method == 'terra_ssl' else None, emb_key=emb_key,
                n_cells=int(len(src_ids)), dim=int(emb.shape[1]), source=SOURCE, parts=names,
                embedded_files=[str(embedded_file(args, n)) for n in names], **(extra or {}))
    with open(out_dir / f'{out_name}{suffix}_emb_info.json', 'w') as f:
        json.dump(info, f, indent=2)
    print(f'Wrote {out_dir / f"{out_name}{suffix}_emb.npy"} {emb.shape}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', required=True, choices=list(METHODS))
    parser.add_argument('--recipe', default=None, help='TERRA SSL recipe (run_terra_ssl.RECIPES).')
    parser.add_argument('--part', type=int, default=None)
    parser.add_argument('--n_parts', type=int, default=None)
    parser.add_argument('--merge', action='store_true', help='Only concatenate the parts and export.')
    parser.add_argument('--subsample', type=int, default=None, help='Random subset of cells (smoke tests only).')
    parser.add_argument('--output_dir', default=OUTPUT_DIR)
    args = parser.parse_args()
    if args.method == 'terra_ssl' and not args.recipe:
        parser.error('--recipe is required for terra_ssl')
    if (args.part or args.merge) and not args.n_parts:
        parser.error('--part/--merge need --n_parts')
    if args.merge:
        os.environ['BENCH_FINAL_OUTPUT_DIR'] = WORK_DIR
        export(args)
    else:
        run(args)
