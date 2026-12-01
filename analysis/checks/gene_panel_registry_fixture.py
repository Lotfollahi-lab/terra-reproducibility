"""
Synthetic silver tree, token dictionary, norm factors and tokenized corpus for
testing analysis/data_preparation/build_gene_panel_registry.py
(test_build_gene_panel_registry.py builds it once per test session with the
TERRA it imports; the legacy gene_panel values of its corpus are those of any
TERRA tokenizing without a gene panel registry). To build it by hand:

    python gene_panel_registry_fixture.py <root>

Panels (vocabulary g0..g999 = ENSG%011d):
  7_b0, 7_b1  A  = g0..g99                     100
  8_b0        B  = g200..g299                  100 (legacy collision with A)
  9_b0        A+ = A + g950                    101 -> merged into A; size 101 missing (padding)
  10_b0       C  = g100..g198                   99
  11_b0       C' = g100..g197 + g199            99 J(C, C') = 98/100: separate (near miss)
  12_b0       E1 = g500..g598                   99 J(E1, E2) = 99/100: merged (boundary)
  12_b1       E2 = g500..g599                  100
  13_b0       X  = g600..g699                  100 chain X-Y-Z: complete linkage keeps X out
  13_b1       Y  = X + g900                    101 (padding)
  13_b2       Z  = Y + g901                    102
  14_b0       D  = g300..g349                   50
  14_b1       D + 4 rows outside the vocabulary + 1 duplicated id (55 rows): legacy split
  15_b0       F  = g400..g449 (folder not in the names file; only in corpus_extra)
"""

import pickle
import shutil
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

N_VOCAB = 1000
N_NEIGHS = 4
SEQ = 16
MIS = SEQ * (N_NEIGHS + 1)


def gene(i):
    return f'ENSG{i:011d}'


A = [gene(i) for i in range(100)]
SETS = {
    'A': A,
    'B': [gene(i) for i in range(200, 300)],
    'A+': A + [gene(950)],
    'C': [gene(i) for i in range(100, 199)],
    "C'": [gene(i) for i in range(100, 198)] + [gene(199)],
    'E1': [gene(i) for i in range(500, 599)],
    'E2': [gene(i) for i in range(500, 600)],
    'X': [gene(i) for i in range(600, 700)],
    'Y': [gene(i) for i in range(600, 700)] + [gene(900)],
    'Z': [gene(i) for i in range(600, 700)] + [gene(900), gene(901)],
    'D': [gene(i) for i in range(300, 350)],
    # D + 4 ids outside the vocabulary + a second row of gene(300)
    'D55': ([gene(i) for i in range(300, 350)]
            + [gene(100000 + k) for k in range(4)] + [gene(300)]),
    'F': [gene(i) for i in range(400, 450)],
}

# folder -> list of (relative file path, dataset_id, batch, set name, assay, tissue)
FOLDERS = {
    'fx7-2b_1p': [('7_b0.h5ad', 7, 'b0', 'A', 'xenium', 'lung'),
                  ('7_b1.h5ad', 7, 'b1', 'A', 'xenium', 'lung')],
    'fx8-1b_1p': [('8_b0.h5ad', 8, 'b0', 'B', 'xenium', 'lung')],
    'fx9-1b_1p': [('9_b0.h5ad', 9, 'b0', 'A+', 'xenium', 'skin')],
    'fx10-1b_1p': [('10_b0.h5ad', 10, 'b0', 'C', 'merfish', 'lung')],
    'fx11-1b_1p': [('11_b0.h5ad', 11, 'b0', "C'", 'merfish', 'lung')],
    'fx12-2b_2p': [('12_b0.h5ad', 12, 'b0', 'E1', 'xenium', 'skin'),
                   ('12_b1.h5ad', 12, 'b1', 'E2', 'xenium', 'skin')],
    # sub-folders; dataset_id stored as a string here
    'fx13-3b_2p': [('part1/13_b0.h5ad', '13', 'b0', 'X', 'xenium', 'lung'),
                   ('part2/13_b1.h5ad', '13', 'b1', 'Y', 'xenium', 'lung'),
                   ('13_b2.h5ad', '13', 'b2', 'Z', 'xenium', 'lung')],
    'fx14-2b_1p': [('14_b0.h5ad', 14, 'b0', 'D', 'merfish', 'skin'),
                   ('14_b1.h5ad', 14, 'b1', 'D55', 'merfish', 'skin')],
}
EXTRA_FOLDERS = {
    'fx15-1b_1p': [('15_b0.h5ad', 15, 'b0', 'F', 'xenium', 'lung')],
}

TOKENIZER_SETTINGS = dict(
    rank_cell_norm_method=None, rank_gene_norm_method=None,
    rank_count_norm_method=None, count_count_norm_method='shifted_log',
    stable_rank_ties=True, rank_tie_break_norm_factor='tie_break_mean',
    eliminate_stored_zeros=True, pad_empty_neighbors=True,
    model_input_size=MIS, n_neighs=N_NEIGHS, storage_format='compact',
    include_special_tokens=True, special_tokens=None)


def all_files(folders):
    for folder, files in folders.items():
        for entry in files:
            yield folder, entry


def write_silver(root: Path, folders: dict, seed: int = 0):
    for k, (folder, (rel, dataset_id, batch, set_name, assay, tissue)) in \
            enumerate(all_files(folders)):
        rng = np.random.default_rng(seed + k)
        genes = SETS[set_name]
        n_cells = 40 + (7 * k) % 21
        counts = rng.poisson(0.8, (n_cells, len(genes)))
        counts[np.arange(n_cells), rng.integers(0, 50, n_cells)] += 1
        adata = ad.AnnData(X=sp.csr_matrix(counts.astype(np.int64)))
        adata.var_names = [f'gene_{i}' for i in range(len(genes))]
        adata.var['ensembl_id'] = genes
        adata.obs_names = [f'{dataset_id}_{batch}_{c}' for c in range(n_cells)]
        adata.obs['cell_id'] = list(adata.obs_names)
        adata.obsm['spatial'] = rng.uniform(0, 200, (n_cells, 2))
        adata.uns.update(dataset_id=dataset_id, batch=batch, assay=assay,
                         species='homo_sapiens', tissue=tissue)
        path = root / 'silver' / folder / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        adata.write_h5ad(path)


def token_dictionary(folders: dict) -> dict:
    """Corpus layout of build_token_dictionary.py (no size-101 key)."""
    token_dict = {'<pad>': 0, '<mask>': 1}
    token_dict.update({f'<cls_{i}>': i + 2 for i in range(100)})
    n = len(token_dict)
    token_dict.update({'spt_species': n, 'spt_tissue': n + 1,
                       'spt_assay': n + 2, 'spt_gene_panel': n + 3,
                       'spt_batch': n + 4})
    keys = [gene(i) for i in range(N_VOCAB)]
    species, tissues, assays, sizes, batches = (
        ['spv_homo_sapiens'], [], [], [], [])
    for folder, (rel, dataset_id, batch, set_name, assay, tissue) in \
            all_files(folders):
        if f'spv_{tissue}' not in tissues:
            tissues.append(f'spv_{tissue}')
        if f'spv_{assay}' not in assays:
            assays.append(f'spv_{assay}')
        size = len(SETS[set_name])
        if size != 101 and f'spv_gene_panel{size}' not in sizes:
            sizes.append(f'spv_gene_panel{size}')
        batches.append(f'spv_{dataset_id}_{batch}')
    for block in (keys, species, tissues, assays, sizes, batches):
        n = len(token_dict)
        token_dict.update({key: n + i for i, key in enumerate(block)})
    n = len(token_dict)
    token_dict.update({f'dummy_{i}': n + i for i in range(1000)})
    return token_dict


def tokenize(root: Path, folder: str, name: str, token_dict_path: Path,
             norm_factor_path: Path, **settings):
    import datasets
    from terra.tokenizers import CellGraphTokenizer
    tk = CellGraphTokenizer(token_dictionary_file_path=token_dict_path,
                            norm_factor_file_path=norm_factor_path,
                            **{**TOKENIZER_SETTINGS, **settings})
    out = root / 'gold'
    out.mkdir(exist_ok=True)
    tk.tokenize_data(root / 'silver' / folder, out, name, use_generator=True,
                     cache_directory_path=str(root / 'cache' / name))
    return datasets.load_from_disk(str(out / f'{name}.dataset'))


def corpus(root: Path, parts: dict, folders: list[str], name: str) -> Path:
    """The parts of `folders` concatenated and saved in 3 shards, with the
    record of a part (as concatenate_datasets.py)."""
    import datasets
    from terra.tokenizers.params import TOKENIZER_PARAMS_FILE
    path = root / f'{name}.dataset'
    datasets.concatenate_datasets([parts[f] for f in folders]).save_to_disk(
        str(path), num_shards=3)
    shutil.copy(root / 'gold' / f'part_{folders[0]}.dataset'
                / TOKENIZER_PARAMS_FILE, path / TOKENIZER_PARAMS_FILE)
    return path


def build(root: Path):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    folders = {**FOLDERS, **EXTRA_FOLDERS}
    write_silver(root, folders)
    token_dict = token_dictionary(folders)
    (root / 'tokenizer').mkdir(exist_ok=True)
    token_dict_path = root / 'tokenizer' / 'token_dictionary.pkl'
    with open(token_dict_path, 'wb') as f:
        pickle.dump(token_dict, f)
    rng = np.random.default_rng(1)
    norm_factor_path = root / 'norm_factors.csv'
    pd.DataFrame({'gene_id': [gene(i) for i in range(N_VOCAB)],
                  'tie_break_mean': rng.uniform(0.1, 2, N_VOCAB)}).to_csv(
        norm_factor_path, index=False)
    (root / 'names.txt').write_text('\n'.join(FOLDERS) + '\n')
    parts = {f: tokenize(root, f, f'part_{f}', token_dict_path,
                         norm_factor_path) for f in folders}
    corpus(root, parts, list(FOLDERS), 'corpus')
    corpus(root, parts, list(FOLDERS) + list(EXTRA_FOLDERS), 'corpus_extra')
    # the corpus in the padded storage format (int64 value lists)
    padded = {f: tokenize(root, f, f'padded_{f}', token_dict_path,
                          norm_factor_path, storage_format='padded')
              for f in FOLDERS}
    import datasets
    datasets.concatenate_datasets([padded[f] for f in FOLDERS]).save_to_disk(
        str(root / 'corpus_padded.dataset'), num_shards=2)
    shutil.copy(root / 'gold' / f'padded_{next(iter(FOLDERS))}.dataset'
                / 'terra_tokenizer_params.json',
                root / 'corpus_padded.dataset' / 'terra_tokenizer_params.json')
    # one folder without batch values, and one without special token values
    for name, settings in (
            ('corpus_nobatch', dict(special_tokens=['assay', 'gene_panel'])),
            ('corpus_nospecial', dict(include_special_tokens=False))):
        tokenize(root, 'fx8-1b_1p', name, token_dict_path, norm_factor_path,
                 **settings)
        shutil.move(str(root / 'gold' / f'{name}.dataset'),
                    str(root / f'{name}.dataset'))
    # the extra folder stays in the silver tree but not in names.txt
    return root


if __name__ == '__main__':
    build(Path(sys.argv[1]))
