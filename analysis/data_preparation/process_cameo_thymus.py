"""
This script converts CAMEO-Thymus (theislab/CAMEO-Thymus, downloaded by download_cameo_data.py) into silver-tier
AnnData files, one per Visium sample, with the full transcriptome of the original data (Yayon et al., Nature 2024;
per-sample CELLxGENE objects downloaded by download_thymus_yayon.py).

CAMEO-Thymus pairs 224 x 224 px H&E patches with one Visium spot each: the raw counts of 2000 genes (no gene names),
the spot position within the patch only, and the cortico-medullary axis (CMA) region of the spot as label.

1. Spots. CAMEO holds every in-tissue spot of each sample, in the order of the original object: CAMEO row i is the
   i-th in-tissue spot. This is checked per sample (same number of spots; CAMEO's 2000 counts of every row are a
   sub-multiset of its spot's counts) and, for all spots at once, by step 2. Matching spots by their counts alone
   does not work: a spot with few counts fits many original spots.
2. Genes (check). Over all matched spots, CAMEO column j is gene g if their counts are identical in every spot (exact,
   one-to-one); this recovers CAMEO's 2000 genes, stored as var['cameo_gene'], and confirms the spot matching.
3. Output. Counts of all genes of the original object for the matched spots; coordinates in microns (full-resolution
   pixels / uns['visium_ppm'], pixels per micron); niche = CAMEO's CMA region, 'unassigned' -> none. The CMA region
   of the original object (manual_bin_cma_v2) is compared with CAMEO's label and the agreement is printed.

Output: `<output_directory_path>/<dataset_name>/adata_batch<k>.h5ad` (samples in alphabetical order) and `samples.csv`.

Usage:
```bash
bsub < process_cameo_thymus.lsf
```
"""

import argparse
import collections
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow as pa
import scipy.sparse as sp

NO_LABEL = 'unassigned'
OBS_COLUMNS = ['in_tissue', 'array_row', 'array_col', 'donor_id', 'development_stage', 'sex', 'cma_v2',
               'manual_bin_cma_v2', 'annotations_level_0', 'total_counts']


def read_cameo(cameo_path):
    """CAMEO spots per sample: 2000-gene counts and label."""
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    label_names = None
    for file in sorted(Path(cameo_path).glob('data-*.arrow')):
        with pa.memory_map(str(file)) as source:
            table = pa.ipc.open_stream(source).read_all()
        if label_names is None:
            label_names = json.loads(table.schema.metadata[b'huggingface'])['info']['features']['annotation']['names']
        for name, label, counts in zip(*(table.column(c).to_pylist() for c in ['name', 'annotation', 'gexp'])):
            out[name]['X'].append(np.asarray(counts, dtype=np.float64).ravel())
            out[name]['label'].append(label)
        print(f'{file.name}: {table.num_rows} spots', flush=True)
    data = {}
    for name, d in out.items():
        X = np.vstack(d['X'])
        if not np.array_equal(X, np.round(X)):
            raise ValueError(f'{name}: CAMEO counts are not integers.')
        data[name] = dict(X=X.astype(np.int64), label=np.array(d['label']))
    return data, label_names


def value_counts(row_values):
    return collections.Counter(row_values[row_values > 0].tolist())


def align_spots(X_cameo, orig):
    """Index (in orig) of the spot of each CAMEO row: the in-tissue spots in order, checked by counts."""
    spots = np.flatnonzero(orig.obs['in_tissue'].astype(int).values == 1)
    if len(spots) != len(X_cameo):
        raise ValueError(f'{len(X_cameo)} CAMEO spots, {len(spots)} in-tissue spots.')
    X = sp.csr_matrix(orig.X[spots])
    for r, i in enumerate(spots):
        have = collections.Counter(X.data[X.indptr[r]:X.indptr[r + 1]].astype(np.int64).tolist())
        if any(have[v] < n for v, n in value_counts(X_cameo[r]).items()):
            raise ValueError(f'CAMEO row {r}: counts are not a sub-multiset of in-tissue spot {i}.')
    return spots


def column_keys(X):
    """Hashable key of each column of a (spots x genes) matrix: its nonzero positions and values."""
    X = sp.csc_matrix(X)
    return [(X.indices[X.indptr[j]:X.indptr[j + 1]].tobytes(), X.data[X.indptr[j]:X.indptr[j + 1]].astype(np.int64)
             .tobytes()) for j in range(X.shape[1])]


def main(args):
    output_path = Path(args.output_directory_path) / args.dataset_name
    output_path.mkdir(parents=True, exist_ok=True)
    cameo, label_names = read_cameo(args.cameo_path)
    samples = sorted(cameo)
    print(f'{len(samples)} CAMEO samples, {sum(len(d["X"]) for d in cameo.values())} spots; labels {label_names}',
          flush=True)

    # 1. Spots
    originals, matched, var = {}, {}, None
    for sample in samples:
        orig = ad.read_h5ad(Path(args.original_path) / f'{sample}.h5ad')
        if var is None:
            var = orig.var
        elif not orig.var_names.equals(var.index):
            raise ValueError(f'{sample}: genes differ from the first sample.')
        orig.X = sp.csr_matrix(orig.X)
        if not np.array_equal(orig.X.data, np.round(orig.X.data)):
            raise ValueError(f'{sample}: original counts are not integers.')
        originals[sample], matched[sample] = orig, align_spots(cameo[sample]['X'], orig)
        print(f'{sample}: {len(matched[sample])} CAMEO spots = in-tissue spots, counts consistent', flush=True)

    # 2. Genes: CAMEO column j == original gene g over all matched spots
    C = np.vstack([cameo[s]['X'][matched[s] >= 0] for s in samples])
    O = sp.vstack([originals[s].X[matched[s][matched[s] >= 0]] for s in samples])
    orig_index = collections.defaultdict(list)
    for g, key in enumerate(column_keys(O)):
        orig_index[key].append(g)
    genes = [orig_index.get(key, []) for key in column_keys(C)]
    bad = [j for j, g in enumerate(genes) if len(g) != 1]
    if bad:
        raise ValueError(f'{len(bad)} CAMEO columns without a unique identical gene, e.g. {bad[:10]}.')
    genes = np.array([g[0] for g in genes])
    if len(set(genes.tolist())) != len(genes):
        raise ValueError('CAMEO columns map to the same gene more than once.')
    print(f'CAMEO genes recovered from {len(C)} spots: {len(genes)} distinct genes; in the original gene order: '
          f'{bool(np.all(np.diff(genes) > 0))}; e.g. {var["feature_name"].values[genes[:10]].tolist()}', flush=True)

    gene_names = var['feature_name'].astype(str).values
    out_var = pd.DataFrame({'gene_name': gene_names, 'ensembl_id': var.index.values,
                            'feature_type': var['feature_type'].astype(str).values,
                            'cameo_gene': np.isin(np.arange(len(var)), genes)})
    out_var.index = ad.utils.make_index_unique(pd.Index(gene_names))
    out_var.index.name = None

    # 3. Output
    summary, agree = [], []
    for k, sample in enumerate(samples):
        orig, match, labels = originals[sample], matched[sample], cameo[sample]['label']
        ok = match >= 0
        spots, inverse = np.unique(match[ok], return_inverse=True)
        n_labels = np.zeros(len(spots), dtype=int)
        lab = np.full(len(spots), -1)
        for spot, label in set(zip(inverse.tolist(), labels[ok].tolist())):
            n_labels[spot] += 1
            lab[spot] = label
        niche = np.array([label_names[l] for l in lab], dtype=object)
        niche[(n_labels > 1) | (niche == NO_LABEL)] = np.nan

        o = orig.obs.iloc[spots]
        obs = pd.DataFrame({'cell_id': [f'{args.dataset_id}_batch{k}_{i}' for i in range(len(spots))],
                            'sample': sample, 'barcode': o.index.values, 'niche': pd.Categorical(niche),
                            'n_patches': np.bincount(inverse, minlength=len(spots)),
                            'conflicting_patch_labels': n_labels > 1})
        for column in OBS_COLUMNS:
            if column in o:
                obs[column] = o[column].values
        obs.index = obs['cell_id'].values
        single = n_labels == 1
        agree.append(pd.DataFrame({'cameo': np.array([label_names[l] for l in lab])[single],
                                   'original': o['manual_bin_cma_v2'].astype(str).values[single]}))

        adata = ad.AnnData(X=orig.X[spots].astype(np.int64), obs=obs, var=out_var.copy())
        adata.layers['counts'] = adata.X.copy()
        ppm = float(np.asarray(orig.uns['visium_ppm']).ravel()[0])
        adata.obsm['spatial'] = np.asarray(orig.obsm['spatial'], dtype=float)[spots] / ppm
        adata.uns.update(dataset_id=args.dataset_id, assay='Visium', species='human', tissue='thymus',
                         source=f'theislab/{Path(args.cameo_path).name}; Yayon et al. 2024 (CELLxGENE)',
                         sample=sample, visium_pixels_per_micron=ppm)
        adata.write_h5ad(output_path / f'adata_batch{k}.h5ad', compression='gzip')
        xy = adata.obsm['spatial']
        nn = np.sort(np.sqrt(((xy[:200, None] - xy[None]) ** 2).sum(-1)), 1)[:, 1]
        summary.append(dict(batch=k, sample=sample, n_cameo_spots=len(match), n_unmatched=int((~ok).sum()),
                            n_spots=len(spots), n_labelled=int(obs['niche'].notna().sum()),
                            n_conflicting=int((n_labels > 1).sum()),
                            n_unassigned=int((single & (lab == label_names.index(NO_LABEL))).sum()),
                            median_nn_um=round(float(np.median(nn)), 1)))
        print(summary[-1], flush=True)

    agree = pd.concat(agree)
    print(f'CAMEO label == original manual_bin_cma_v2: {(agree.cameo == agree.original).mean():.4f} of '
          f'{len(agree)} spots', flush=True)
    print(pd.crosstab(agree.cameo, agree.original).to_string(), flush=True)
    summary = pd.DataFrame(summary)
    summary.to_csv(output_path / 'samples.csv', index=False)
    print(summary.sum(numeric_only=True).to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Convert CAMEO-Thymus to silver-tier AnnData files.')
    parser.add_argument('--cameo_path', type=str, default='/nfs/team361/sb75/DATASETS/bronze/cameo/CAMEO-Thymus')
    parser.add_argument('--original_path', type=str,
                        default='/lustre/scratch126/cellgen/lotfollahi/me13/DATASETS/bronze/thymus_yayon',
                        help='Per-sample CELLxGENE objects (<sample>.h5ad), from download_thymus_yayon.py.')
    parser.add_argument('--output_directory_path', type=str, default='/nfs/team361/me13/DATASETS/silver')
    parser.add_argument('--dataset_name', type=str, default='vht3006-22b_1p')
    parser.add_argument('--dataset_id', type=str, default='3006')
    main(parser.parse_args())
