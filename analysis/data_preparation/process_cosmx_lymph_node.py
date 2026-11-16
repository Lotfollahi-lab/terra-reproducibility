"""
This script converts the annotated CosMx (6K panel) human lymph node section into a silver-tier AnnData file for niche
benchmarking.

- Cells: all cells of the input (one section); niche = `obs['niche']` (B cell zone, T cell zone, medulla, germinal
  center); `obs['cell_type']` is kept.
- Counts: raw integer counts from `.raw` (the input's X is log-normalized), restricted to the genes: the SystemControl
  and Negative probes are removed.
- Genes: `var['ensembl_id']` from the corpus gene-name dictionary; multi-gene probes and names without an entry
  (e.g. `HBA1/2`) keep an empty ID.
- Coordinates: `obsm['spatial']` is in CosMx pixels; it is converted to microns with --microns_per_pixel (0.12028, the
  CosMx 6K / AtoMx pixel size).

Output: `<output_directory_path>/<dataset_name>/adata_batch0.h5ad`.

Usage:
```bash
python process_cosmx_lymph_node.py
```
"""

import argparse
import pickle
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


def main(args):
    output_path = Path(args.output_directory_path) / args.dataset_name
    output_path.mkdir(parents=True, exist_ok=True)
    adata = ad.read_h5ad(args.input_path)
    print(adata, flush=True)

    raw = adata.raw.to_adata()
    is_probe = raw.var_names.str.startswith(('SystemControl', 'Negative'))
    genes = raw.var_names[~is_probe]
    X = sp.csr_matrix(raw[:, genes].X)
    if not np.all(X.data == np.round(X.data)):
        raise ValueError('raw.X does not hold integer counts.')
    print(f'Removed {is_probe.sum()} control probes; {len(genes)} genes.', flush=True)

    with open(args.gene_dictionary_path, 'rb') as f:
        name_to_ensembl = pickle.load(f)
    var = pd.DataFrame({'gene_name': genes.values,
                        'ensembl_id': [name_to_ensembl.get(g, '') for g in genes]}, index=genes.values)
    var.index.name = None
    print(f'{(var["ensembl_id"] == "").sum()} genes without an Ensembl ID.', flush=True)

    obs = pd.DataFrame({
        'cell_id': [f'{args.dataset_id}_batch0_{i}' for i in range(adata.n_obs)],
        'original_cell_id': adata.obs_names.astype(str).values,
        'total_counts': np.asarray(X.sum(1)).ravel(),
        'cell_type': adata.obs['cell_type'].values,
        'niche': adata.obs['niche'].values})
    obs.index = obs['cell_id'].values

    out = ad.AnnData(X=X.astype(np.int64), obs=obs, var=var)
    out.layers['counts'] = out.X.copy()
    out.obsm['spatial'] = np.asarray(adata.obsm['spatial'], dtype=float) * args.microns_per_pixel
    out.uns.update(dataset_id=args.dataset_id, assay='CosMx', species='human', tissue='lymph node',
                   microns_per_pixel=args.microns_per_pixel, source=str(args.input_path))
    out.write_h5ad(output_path / 'adata_batch0.h5ad', compression='gzip')
    print(out, flush=True)
    print(obs['niche'].value_counts(dropna=False).to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Convert the CosMx lymph node section to a silver-tier AnnData file.')
    parser.add_argument('--input_path', type=str,
                        default='/nfs/team361/me13/playground/cosmx_lymph_node/lymph_node_niche_annotated.h5ad')
    parser.add_argument('--gene_dictionary_path', type=str,
                        default='/lustre/scratch126/cellgen/lotfollahi/DATASETS/genes/'
                                'homo_sapiens_gene_name_to_ensembl_id_dict.pkl')
    parser.add_argument('--microns_per_pixel', type=float, default=0.12028)
    parser.add_argument('--output_directory_path', type=str, default='/nfs/team361/me13/DATASETS/silver')
    parser.add_argument('--dataset_name', type=str, default='chln3004-1b_1p')
    parser.add_argument('--dataset_id', type=str, default='3004')
    main(parser.parse_args())
