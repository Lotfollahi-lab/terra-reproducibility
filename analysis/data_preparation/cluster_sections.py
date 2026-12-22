#!/usr/bin/env python
"""
Expression clusters within the training sections of a corpus, for the cluster-stratified training subset
(rebuttal/cluster_strat_2026-12-20/DESIGN.md). Each section's cells, as the corpus tokenizer read them from the
silver files, are clustered on their raw counts. Every cell's cluster label is written keyed by the id64 of its
cell id (subsample_train_split.id64, the hash the subset builder keys cells by). Another script turns the labels
into the subset: quotas per cluster within the baseline subset's quota per section.

Three subcommands work on one labels folder (--labels_folder_path):

plan     Maps every section of the baseline subset's composition table (subsample_train_split.py's
         <corpus>_subsample_<split>_composition.tsv: section, N_parent, n) to its silver file(s). Every .h5ad file
         below the silver folders of the corpus datasets (--corpus_dataset_names_file_path; Path.glob('**/*.h5ad'),
         the tokenizer's rule) belongs to the section '<uns dataset_id>_<uns batch>'. A section stored in several
         files (47_batch0 of hst_corpus_110m, in two dataset folders) gets all of them, in path order. Give the
         silver root the corpus was tokenized from ($D/silver for hst_corpus_110m, not $D/silver/hst_corpus_110m,
         which holds copies of or links to its dataset folders).
         Checks (exit 1, nothing written): the composition has unique, file-safe section names with integer
         N_parent >= 1 and 0 <= n <= N_parent; every dataset folder exists and is named once; every file has
         uns dataset_id and batch and is reached once; every section has files; their cells add up to N_parent
         (the cells TERRA's filter_cells keeps: obs filter_pass == 1 if that column exists, else all); its files
         have obs cell_id; the files of a section share genes (aligned by var ensembl_id); paths fit the
         tab-separated plan; no plan exists yet (--overwrite replaces it).
         Writes plan.tsv (task_index, section, n_parent, n_vars, tier, files), tasks_small.txt and tasks_large.txt
         (one section per line, largest first: LSF array index k runs line k; a section of more than
         --large_threshold cells is 'large'), then plan.json (inputs with sha256, settings, the sha256 of the
         other three files, provenance), last: a plan without plan.json is incomplete.

run      Clusters sections: line --task_index of tasks_<--tier>.txt (one LSF array element), or --sections.
         Per section: reads the cells of all its files (concatenated in plan order; genes aligned by id), checks
         that each file still holds the section, the cell and gene counts are the plan's, every cell id is a
         string of the section (TERRA's batch id '<field 1>_<field 2>' of the id), no cell id repeats and no two
         share an id64, and the counts are finite and >= 0. Then, with scanpy (the leiden_log1pnorm_res-1 recipe
         of the xhb1002 benchmark labels): genes without counts dropped; normalize_total (median target); log1p;
         the --n_top_genes most variable genes (flavor 'seurat' on the log data; scanpy keeps every gene tied at
         the cut-off) if there are more; PCA, min(--n_comps, genes - 1, cells - 1) components, arpack, seed
         --seed; neighbours, min(--n_neighbors, cells - 1), UMAP connectivities on the PCA, seed --seed; Leiden,
         --resolution, flavor 'igraph', --n_iterations, seed --seed, undirected. A section of fewer than
         --min_cells cells (or fewer than 2 genes with counts, or highly variable genes) is one cluster, with the
         reason in its json. Labels are renumbered 0..K-1 by decreasing cluster size, ties by the Leiden
         label. Writes sections/<section>.npz, then sections/<section>.json (both atomically, the json last). A
         done section is skipped unless --overwrite; an invalid result (see status) is redone. A section that fails
         leaves sections/<section>.failed (why; removed when it succeeds); the job exits 1 after its other sections.
         --threads (default: LSF's slots) sets the OpenMP, MKL, OpenBLAS and numba threads before numpy loads and
         scanpy's n_jobs. The labels of a section are one fixed partition: a rerun reproduces them only with the
         same thread count, software and CPU type (numpy's SIMD paths, e.g. float32 log1p with or without
         AVX-512, OpenBLAS's kernels and numba's compiled code depend on the CPU). Another thread count changes
         the PCA (multithreaded BLAS) of a section of any size, and for sections of 8,192 cells or more scanpy's
         kNN search (pynndescent) can find another graph: the labels can then differ substantially (a large
         population split another way). The json records the threads, the CPU and the BLAS. Do not redo sections
         once a subset has been built from the labels; archive the labels folder with its manifest.json (the
         subset's record names its sha256).

status   Checks every section of the plan and prints the done, missing and failed counts, the sections that are
         not done and their array elements per tier, with the bsub command of each tier (its options, so its
         thread count: TIER_BSUB_OPTIONS) to resubmit them; it cannot tell a missing section from one whose element
         is still pending or running. A section is done if its json is valid: its format and section, the plan's
         files and cell count, an npz whose sha256 is the json's npz_sha256, holding the four arrays (dtypes as
         below, n_cells each, id64 strictly ascending, labels 0..K-1 with the json's cluster sizes,
         non-increasing). It is failed if its result is invalid, or it has no result and its last run failed. When
         every section is done with the same settings (compared without the recipe text), writes manifest.json
         (exit 0); else exit 3 without it (and a stale manifest.json is removed).

Outputs in the labels folder:
  plan.tsv, tasks_small.txt, tasks_large.txt, plan.json      (plan)
  sections/<section>.npz     id64 (uint64, ascending), cluster (int32), total_counts (float64: raw counts of the
                             section's genes), n_genes (int32: genes with counts) of every cell; an uncompressed
                             npz with fixed zip timestamps, so equal arrays give equal bytes
  sections/<section>.json    format terra_cluster_sections_v1: files, counts, the effective PCA and kNN sizes,
                             per-cluster size and median QC, section medians, npz_sha256, settings, threads,
                             the CPU and BLAS (platform), timings, provenance
  sections/<section>.failed  JSON: the error of the last failed run of the section
  manifest.json              (status) per section: n_cells, n_clusters, npz_sha256; the common settings
Writing a section removes manifest.json (it no longer describes the sections), as does a new plan.

usage (farm22, the TERRA venv): see cluster_sections.lsf
"""
import argparse
import collections
import datetime
import io
import json
import logging
import os
import platform
import re
import sys
import time
import traceback
import zipfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
# subsample_train_split.py and save_layout_n_nonzero_tokens.py (this folder) and checks/count_genes_per_cell.py are
# imported inside the functions that use them: they import numpy, which must not load before `run` has set the
# thread counts
for _folder in (os.path.join(HERE, 'checks'), HERE):
    if _folder not in sys.path:
        sys.path.insert(0, _folder)


def _add_getnnz_to_sparse_arrays():
    """
    Compatibility shim, guarded. scanpy 1.11 calls d.getnnz(axis=1) on the kNN distance matrix of sc.pp.neighbors
    for 8,192 cells or more (scanpy.neighbors._common, the pynndescent path). pynndescent >= 0.7 returns that
    matrix as a scipy sparse array (csr_array; 0.6.0, the farm's, returns a csr_matrix), and scipy's sparse
    arrays have no public getnnz (scipy 1.15.3, the farm's, and 1.17; spmatrix has it). This adds it, as
    spmatrix.getnnz defines it (stored values, explicit zeros included, in all or per row / column), only to
    array classes that lack it, so also on the farm's scipy (where pynndescent 0.6.0 does not need it). Returns
    the classes it changed.
    """
    import scipy.sparse as sp

    def getnnz(self, axis=None):
        return self._getnnz(axis=axis)
    added = []
    for name in ('csr_array', 'csc_array', 'coo_array'):
        cls = getattr(sp, name, None)
        if cls is not None and not hasattr(cls, 'getnnz') and hasattr(cls, '_getnnz'):
            cls.getnnz = getnnz
            added.append(name)
    return added


logger = logging.getLogger('cluster_sections')
logger.setLevel(logging.INFO)

PLAN_FORMAT = 'terra_cluster_sections_plan_v1'
SECTION_FORMAT = 'terra_cluster_sections_v1'
MANIFEST_FORMAT = 'terra_cluster_sections_manifest_v1'
FAILURE_FORMAT = 'terra_cluster_sections_failure_v1'
PLAN_COLUMNS = ('task_index', 'section', 'n_parent', 'n_vars', 'tier', 'files')
TIERS = ('small', 'large')
# the arrays of a section's npz, in file order, with their dtypes
NPZ_DTYPES = collections.OrderedDict([('id64', '<u8'), ('cluster', '<i4'), ('total_counts', '<f8'),
                                      ('n_genes', '<i4')])
NPZ_DATE_TIME = (1980, 1, 1, 0, 0, 0)
DEFAULT_LARGE_THRESHOLD = 600_000
DEFAULTS = {'n_top_genes': 2000, 'n_comps': 50, 'n_neighbors': 15, 'resolution': 1.0, 'n_iterations': 2,
            'seed': 0, 'min_cells': 50}
# Recorded in the settings, but not compared (compared_settings): rewording it changes no label
RECIPE = ('genes with counts; normalize_total (median target); log1p; highly_variable_genes (seurat) if more '
          'than n_top_genes; pca (arpack); neighbors (umap connectivities, euclidean, on X_pca); leiden (igraph, '
          'undirected); labels by decreasing size, ties by the leiden label')
# bsub options of each tier beyond the #BSUB lines of cluster_sections.lsf (-n 4, 48 GB, 6 h). Peak memory is
# about 0.5 GB + 26 B per stored value of X (the large tier of hst_corpus_110m needs at most about 26 GB). Keep a
# tier's -n when redoing its sections: the labels depend on the thread count.
TIER_BSUB_OPTIONS = {'small': '', 'large': '-n 8 -M 64G -R "select[mem>64G] rusage[mem=64G] span[hosts=1]" -W 12:00'}
THREAD_VARIABLES = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS',
                    'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')
VERSION_PACKAGES = ('numpy', 'scipy', 'pandas', 'anndata', 'h5py', 'scanpy', 'scikit-learn', 'leidenalg',
                    'igraph', 'pynndescent', 'umap-learn', 'numba')
SAFE_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*')
NNZ_BLOCK = 1 << 24        # stored values per block of the float64 row sums (~130 MB of temporaries)
EXIT_FAILED = 1
EXIT_INCOMPLETE = 3


class Failure(Exception):
    """A refused input or a failed check: the command (or the section) stops with this message."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sts():
    """subsample_train_split.py (id64_many, natural_key, _code_commit)."""
    import subsample_train_split
    return subsample_train_split


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def _provenance():
    return {'created': _now(), 'host': platform.node(),
            'lsf_job_id': os.environ.get('LSB_JOBID'), 'lsf_job_index': os.environ.get('LSB_JOBINDEX'),
            'code_commit': _sts()._code_commit(HERE, os.path.dirname(os.path.dirname(HERE)), 'REPRO_COMMIT')}


def package_versions():
    from importlib.metadata import PackageNotFoundError, version
    out = {'python': platform.python_version()}
    for name in VERSION_PACKAGES:
        out[name] = None
        for dist in ((name, 'python-igraph') if name == 'igraph' else (name,)):
            try:
                out[name] = version(dist)
                break
            except PackageNotFoundError:
                pass
    return out


def host_platform():
    """
    The CPU and BLAS of this process, on which labels depend at a fixed thread count and software: the CPU model
    (/proc/cpuinfo, else platform.processor()), numpy's dispatch flags AVX2, AVX512F and AVX512_SKX (None where
    numpy does not know them), and the BLAS and OpenMP libraries threadpoolctl finds (call it after the
    clustering, when they are loaded). Never fails: None for what cannot be read.
    """
    out = {'machine': platform.machine(), 'cpu_model': None, 'numpy_cpu_features': None, 'threadpools': None}
    try:
        with open('/proc/cpuinfo') as fh:
            out['cpu_model'] = next((line.split(':', 1)[1].strip() for line in fh
                                     if line.startswith('model name')), None)
    except OSError:
        pass
    out['cpu_model'] = out['cpu_model'] or platform.processor() or None
    try:
        try:
            from numpy._core._multiarray_umath import __cpu_features__ as features
        except ImportError:   # numpy < 2
            from numpy.core._multiarray_umath import __cpu_features__ as features
        out['numpy_cpu_features'] = {k: features.get(k) for k in ('AVX2', 'AVX512F', 'AVX512_SKX')}
    except Exception:   # (provenance only)
        pass
    try:
        from threadpoolctl import threadpool_info
        out['threadpools'] = [{k: d.get(k) for k in ('user_api', 'internal_api', 'version', 'architecture',
                                                     'threading_layer', 'num_threads')}
                              for d in threadpool_info()]
    except Exception:   # (provenance only)
        pass
    return out


def _write_json(path, obj):
    from save_layout_n_nonzero_tokens import write_atomic
    write_atomic(path, lambda fh: fh.write((json.dumps(obj, indent=2) + '\n').encode()))


def _read_json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError) as e:
        raise Failure(f"'{path}': {e}") from None


def _remove(path):
    """Remove a file if it exists; True if it did."""
    try:
        os.remove(path)
        return True
    except FileNotFoundError:
        return False


def _natural(names):
    return sorted(names, key=_sts().natural_key)


def plan_paths(labels):
    return {'tsv': os.path.join(labels, 'plan.tsv'), 'json': os.path.join(labels, 'plan.json'),
            'tasks': {tier: os.path.join(labels, f'tasks_{tier}.txt') for tier in TIERS},
            'sections': os.path.join(labels, 'sections'), 'manifest': os.path.join(labels, 'manifest.json')}


def section_paths(labels, section):
    folder = plan_paths(labels)['sections']
    return {name: os.path.join(folder, f'{section}.{name}') for name in ('npz', 'json', 'failed')}


def _remove_manifest(labels, why):
    path = plan_paths(labels)['manifest']
    if _remove(path):
        logger.info(f'removed {path}: {why}')


# ---------------------------------------------------------------------------
# Silver files
# ---------------------------------------------------------------------------

def anndata_io():
    """`read_elem` and `sparse_dataset` of the installed anndata (anndata.io since 0.11, before
    anndata.experimental)."""
    try:
        from anndata.io import read_elem, sparse_dataset
    except ImportError:
        from anndata.experimental import read_elem, sparse_dataset
    return read_elem, sparse_dataset


def _h5():
    """h5py and checks/count_genes_per_cell.py, whose readers handle plain, categorical, nullable and legacy
    obs / var columns (_read_column, _read_str_array) and both X encodings (_n_obs)."""
    import count_genes_per_cell
    import h5py
    return h5py, count_genes_per_cell


def _uns_text(value, key, path):
    """A uns entry (str, bytes, numpy scalar or one-element array) as str."""
    import numpy as np
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise Failure(f"'{path}': uns['{key}'] holds {value.size} values, not one.")
        value = value.reshape(-1)[0]
    if isinstance(value, bytes):
        value = value.decode()
    return str(value)


def section_of_open_file(f, path):
    """The section of an open silver file, '<uns dataset_id>_<uns batch>': the tokenizer's batch special value and
    the batch id of its cell ids."""
    read_elem, _ = anndata_io()
    uns = f.get('uns')
    if uns is None or 'dataset_id' not in uns or 'batch' not in uns:
        raise Failure(f"'{path}' has no uns['dataset_id'] and uns['batch'] (the section of its cells).")
    return (_uns_text(read_elem(uns['dataset_id']), 'dataset_id', path) + '_'
            + _uns_text(read_elem(uns['batch']), 'batch', path))


def passing_rows(values, n_obs, path):
    """
    The rows TERRA's filter_cells keeps: obs['filter_pass'] == 1, as checks/count_genes_per_cell.py reads the
    column (a string '1' does not pass); None (all rows) for a file without the column.
    """
    import numpy as np
    if values is None:
        return None
    values = np.asarray(values)
    if len(values) != n_obs:
        raise Failure(f"'{path}': obs['filter_pass'] has {len(values)} values for {n_obs} cells.")
    if values.dtype.kind in 'biuf':
        keep = values == 1
    else:
        keep = np.fromiter((isinstance(v, (bool, int, float, np.number)) and v == 1 for v in values.tolist()),
                           dtype=bool, count=len(values))
    return np.flatnonzero(keep)


def _n_vars(f, h5py):
    x = f['X']
    if isinstance(x, h5py.Dataset):
        return int(x.shape[1])
    shape = x.attrs['shape'] if 'shape' in x.attrs else x.attrs['h5sparse_shape']
    return int(shape[1])


def var_gene_ids(f, cg):
    """var['ensembl_id'] of an open silver file (the var index if it has no such column), as str."""
    ids = cg._read_column(f, 'var', 'ensembl_id')
    if ids is None:
        var = f['var']
        name = var.attrs.get('_index', '_index')
        ids = cg._read_str_array(var[name.decode() if isinstance(name, bytes) else name])
    return [str(g) for g in ids.tolist()]


def has_column(f, frame, name):
    """Whether obs / var of an open h5ad file has the column (group-based dataframes and legacy compound
    datasets), without reading it."""
    import h5py
    node = f[frame]
    if isinstance(node, h5py.Dataset):
        return name in (node.dtype.names or ())
    return name in node


def describe_file(path):
    """A silver file's section, cells (all, and those TERRA's filter keeps), genes and whether obs has cell_id
    (plan)."""
    h5py, cg = _h5()
    try:
        with h5py.File(path, 'r') as f:
            section = section_of_open_file(f, path)
            n_obs = cg._n_obs(f)
            rows = passing_rows(cg._read_column(f, 'obs', 'filter_pass'), n_obs, path)
            n_vars = _n_vars(f, h5py)
            cell_id = has_column(f, 'obs', 'cell_id')
    except (OSError, KeyError, ValueError) as e:
        raise Failure(f"'{path}' cannot be read as an h5ad file ({type(e).__name__}: {e}).") from None
    return {'path': path, 'section': section, 'n_obs': n_obs, 'n_cells': n_obs if rows is None else len(rows),
            'filter_pass': rows is not None, 'n_vars': n_vars, 'cell_id': cell_id}


def file_genes(path):
    h5py, cg = _h5()
    with h5py.File(path, 'r') as f:
        return var_gene_ids(f, cg)


def shared_genes(gene_lists, section, paths):
    """
    The genes the cells of a section's files are compared on: the first file's genes in its order. If the files'
    genes are the same list, mode 'identical'; the same set in another order, 'reordered' (columns aligned by gene
    id); else only the genes every file has, 'shared' (with a warning). Refuses duplicated gene ids (no alignment
    by id) and files without a gene in common.
    """
    first = gene_lists[0]
    if all(genes == first for genes in gene_lists[1:]):
        return list(first), 'identical'
    for genes, path in zip(gene_lists, paths):
        if len(set(genes)) != len(genes):
            raise Failure(f'section {section}: its files have other genes, and {path} repeats gene ids, so their '
                          'columns cannot be aligned by gene id.')
    sets = [set(genes) for genes in gene_lists]
    common = set.intersection(*sets)
    if all(s == sets[0] for s in sets[1:]):
        return list(first), 'reordered'
    shared = [g for g in first if g in common]
    if not shared:
        raise Failure(f'section {section}: its files {paths} have no gene in common.')
    logger.warning(f'section {section}: its files differ in genes ({[len(g) for g in gene_lists]}); its cells are '
                   f'clustered on the {len(shared)} genes all its files have')
    return shared, 'shared'


def read_x(x_node, rows, path):
    """
    Raw counts of the rows (None: all) of a silver file's X as CSR float32, without stored zeros, canonical
    (sorted indices, no duplicates). Refuses non-finite and negative values.
    """
    import h5py
    import numpy as np
    import scipy.sparse as sp
    read_elem, sparse_dataset = anndata_io()
    if isinstance(x_node, h5py.Group):
        if rows is None:
            x = read_elem(x_node)
        else:
            try:
                x = sparse_dataset(x_node)[rows]
            # (AttributeError: backed row selection of anndata 0.12.2 with scipy 1.17)
            except (AttributeError, TypeError, ValueError, IndexError, NotImplementedError):
                x = read_elem(x_node)[rows]
    else:
        x = x_node[...] if rows is None else x_node[rows, :]
    x = sp.csr_matrix(x)
    if x.dtype != np.float32:
        x = x.astype(np.float32, copy=False)
    if x.nnz and not (np.isfinite(x.data).all() and (x.data >= 0).all()):
        raise Failure(f"'{path}': X holds negative or non-finite values (raw counts expected).")
    x.eliminate_zeros()
    x.sum_duplicates()
    return x


def read_section(section, files):
    """
    The section's cells from its silver files, in the order of `files` (the plan's): raw counts (read_x), cell ids
    and how the files' genes were aligned ('single_file' or shared_genes' mode). Checks per file: it still holds
    the section (uns), obs has cell_id, X has one row per kept cell and one column per gene.
    """
    import numpy as np
    import scipy.sparse as sp
    h5py, cg = _h5()
    parts, ids, gene_lists = [], [], []
    for path in files:
        with h5py.File(path, 'r') as f:
            found = section_of_open_file(f, path)
            if found != section:
                raise Failure(f"'{path}' holds section {found}, not {section}: the silver files changed after the "
                              'plan (plan again).')
            n_obs = cg._n_obs(f)
            cell_ids = cg._read_column(f, 'obs', 'cell_id')
            if cell_ids is None:
                raise Failure(f"'{path}' has no obs['cell_id'].")
            if len(cell_ids) != n_obs:
                raise Failure(f"'{path}': obs['cell_id'] has {len(cell_ids)} values for {n_obs} cells.")
            rows = passing_rows(cg._read_column(f, 'obs', 'filter_pass'), n_obs, path)
            genes = var_gene_ids(f, cg)
            x = read_x(f['X'], rows, path)
        expected = (n_obs if rows is None else len(rows), len(genes))
        if x.shape != expected:
            raise Failure(f"'{path}': X has shape {x.shape}, the kept cells and genes are {expected}.")
        parts.append(x)
        ids.append(np.asarray(cell_ids, dtype=object) if rows is None
                   else np.asarray(cell_ids, dtype=object)[rows])
        gene_lists.append(genes)
    if len(parts) == 1:
        return parts[0], ids[0], 'single_file'
    genes, mode = shared_genes(gene_lists, section, files)
    if mode != 'identical':
        for i, file_genes_ in enumerate(gene_lists):
            position = {g: j for j, g in enumerate(file_genes_)}
            parts[i] = parts[i][:, np.asarray([position[g] for g in genes], dtype=np.int64)]
    x = sp.csr_matrix(sp.vstack(parts, format='csr'))
    del parts
    x.sum_duplicates()
    return x, np.concatenate(ids), mode


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------

def read_composition(path):
    """
    section -> {'N_parent', 'n'} of subsample_train_split.py's composition table, read as that script documents it
    (the first line is a comment; quote characters are text). Checks: the columns section, N_parent and n; unique,
    file-safe section names; integer N_parent >= 1 and 0 <= n <= N_parent.
    """
    import numpy as np
    import pandas as pd
    try:
        table = pd.read_csv(path, sep='\t', skiprows=1, quoting=3, dtype={'section': str})
    except (OSError, ValueError) as e:
        raise Failure(f"--composition_file_path '{path}': {e}") from None
    missing = [c for c in ('section', 'N_parent', 'n') if c not in table.columns]
    if missing:
        raise Failure(f"--composition_file_path '{path}' has no columns {missing} (columns: "
                      f'{list(table.columns)}): give the composition table of subsample_train_split.py.')
    if not len(table):
        raise Failure(f"--composition_file_path '{path}' lists no sections.")
    sections = table['section'].tolist()
    bad = [s for s in sections if not isinstance(s, str) or not SAFE_NAME.fullmatch(s)]
    if bad:
        raise Failure(f"--composition_file_path '{path}': section names that are empty or not file-safe "
                      f'(letters, digits, _ . -): {bad[:5]}')
    repeated = sorted({s for s in sections if sections.count(s) > 1})
    if repeated:
        raise Failure(f"--composition_file_path '{path}' lists sections twice: {repeated[:5]}")
    out = collections.OrderedDict()
    for column in ('N_parent', 'n'):
        values = pd.to_numeric(table[column], errors='coerce').to_numpy(dtype=np.float64)
        wrong = [s for s, v in zip(sections, values) if not np.isfinite(v) or v != np.floor(v) or v < 0]
        if wrong:
            raise Failure(f"--composition_file_path '{path}': column {column} is not a count for {wrong[:5]}")
        table[column] = values.astype(np.int64)
    for s, n_parent, n in zip(sections, table['N_parent'].tolist(), table['n'].tolist()):
        if n_parent < 1 or n > n_parent:
            raise Failure(f"--composition_file_path '{path}': section {s} has N_parent {n_parent} and n {n} "
                          '(N_parent >= 1 and n <= N_parent expected).')
        out[s] = {'N_parent': int(n_parent), 'n': int(n)}
    return out


def read_dataset_names(path):
    """The corpus datasets (silver folder names), one per line, blank lines skipped. Refuses an empty list,
    names that are not plain folder names and names given twice."""
    try:
        with open(path) as fh:
            names = [line.strip() for line in fh if line.strip()]
    except OSError as e:
        raise Failure(f"--corpus_dataset_names_file_path '{path}': {e}") from None
    if not names:
        raise Failure(f"--corpus_dataset_names_file_path '{path}' names no dataset.")
    bad = [n for n in names if '/' in n or n in ('.', '..')]
    if bad:
        raise Failure(f"--corpus_dataset_names_file_path '{path}': not folder names: {bad[:5]}")
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise Failure(f"--corpus_dataset_names_file_path '{path}' names datasets twice: {repeated[:5]}")
    return names


def cmd_plan(args, command):
    """The plan subcommand (see the module docstring)."""
    from save_layout_n_nonzero_tokens import sha256, write_atomic
    started = time.time()
    labels = os.path.abspath(args.labels_folder_path)
    paths = plan_paths(labels)
    if args.large_threshold < 1:
        raise Failure(f'--large_threshold {args.large_threshold}: use 1 or more cells.')
    outputs = [paths['tsv'], paths['json'], *paths['tasks'].values()]
    existing = [p for p in outputs if os.path.lexists(p)]
    if existing and not args.overwrite:
        raise Failure('a plan exists (--overwrite replaces it):\n  ' + '\n  '.join(existing))
    composition = read_composition(args.composition_file_path)
    names = read_dataset_names(args.corpus_dataset_names_file_path)
    silver = os.path.abspath(args.silver_directory_path)
    if not os.path.isdir(silver):
        raise Failure(f"--silver_directory_path '{silver}' is not a folder.")
    missing = [n for n in names if not os.path.isdir(os.path.join(silver, n))]
    if missing:
        raise Failure(f'{len(missing)} of the {len(names)} corpus datasets have no folder in {silver}: '
                      f'{missing[:10]}')

    # every silver file of the corpus datasets, by section
    described, empty = [], []
    for name in names:
        files = sorted(os.path.abspath(str(p)) for p in Path(silver, name).glob('**/*.h5ad'))
        if not files:
            empty.append(name)
        described += [describe_file(p) for p in files]
    if empty:
        logger.warning(f'{len(empty)} dataset folders hold no .h5ad file: {empty[:10]}')
    real = collections.Counter(os.path.realpath(d['path']) for d in described)
    twice = sorted(p for p, k in real.items() if k > 1)
    if twice:
        raise Failure(f'{len(twice)} silver files are reached through two dataset folders (links?): {twice[:5]}')
    by_section = collections.defaultdict(list)
    for d in described:
        by_section[d['section']].append(d)
    logger.info(f'{len(described):,} silver files of {len(names)} datasets hold {len(by_section):,} sections '
                f'({time.time() - started:.0f} s)')
    without = [s for s in composition if s not in by_section]
    if without:
        raise Failure(f'{len(without)} sections of the composition have no silver file: {without[:10]}')

    # sections: their files, cells and genes
    rows, mismatched, unsafe, no_cell_id = [], [], [], []
    multi_file, differing = {}, {}
    for section, entry in composition.items():
        files = sorted(by_section[section], key=lambda d: d['path'])
        n_cells = sum(d['n_cells'] for d in files)
        if n_cells != entry['N_parent']:
            mismatched.append(f"{section}: N_parent {entry['N_parent']:,}, its files hold {n_cells:,} cells ("
                              + '; '.join(f"{d['path']}: {d['n_cells']:,} of {d['n_obs']:,}"
                                          + (' pass filter_pass' if d['filter_pass'] else '') for d in files)
                              + ')')
        unsafe += [d['path'] for d in files if re.search(r'[\t\n\r;]', d['path'])]
        no_cell_id += [d['path'] for d in files if not d['cell_id']]
        n_vars = files[0]['n_vars']
        if len(files) > 1:
            file_paths = [d['path'] for d in files]
            genes, mode = shared_genes([file_genes(p) for p in file_paths], section, file_paths)
            n_vars = len(genes)
            multi_file[section] = {'files': file_paths, 'n_vars': [d['n_vars'] for d in files], 'genes': mode}
            if mode == 'shared':
                differing[section] = n_vars
        rows.append({'section': section, 'n_parent': entry['N_parent'], 'n_vars': n_vars,
                     'files': [d['path'] for d in files]})
    if mismatched:
        raise Failure(f'{len(mismatched)} sections hold other cell counts in their silver files than in the '
                      'composition (N_parent):\n  ' + '\n  '.join(mismatched[:10]))
    if unsafe:
        raise Failure(f"silver paths with a tab, line break or ';' cannot be written to plan.tsv: {unsafe[:5]}")
    if no_cell_id:
        raise Failure(f"{len(no_cell_id)} silver files of planned sections have no obs['cell_id'] (the cells' keys): "
                      f'{no_cell_id[:5]}')
    if any(r['n_vars'] < 1 for r in rows):
        raise Failure(f"sections without genes: {[r['section'] for r in rows if r['n_vars'] < 1][:5]}")

    # tiers and task indices: largest first, then by name
    key = _sts().natural_key
    tasks = {}
    for tier in TIERS:
        members = [r for r in rows if (r['n_parent'] > args.large_threshold) == (tier == 'large')]
        members.sort(key=lambda r: (-r['n_parent'], key(r['section'])))
        for k, r in enumerate(members, 1):
            r.update(tier=tier, task_index=k)
        tasks[tier] = [r['section'] for r in members]
    planned = set(composition)
    not_planned = _natural(s for s in by_section if s not in planned)

    # write: plan.json last (a plan without it is incomplete)
    os.makedirs(paths['sections'], exist_ok=True)
    if _remove(paths['json']):
        logger.info(f"removed the old {paths['json']}")
    _remove_manifest(labels, 'a new plan')
    lines = ['\t'.join(PLAN_COLUMNS)]
    for tier in TIERS:   # small tasks, then large tasks, each by task_index
        for r in sorted((r for r in rows if r['tier'] == tier), key=lambda r: r['task_index']):
            lines.append('\t'.join([str(r['task_index']), r['section'], str(r['n_parent']), str(r['n_vars']),
                                    r['tier'], ';'.join(r['files'])]))
    write_atomic(paths['tsv'], lambda fh: fh.write(('\n'.join(lines) + '\n').encode()))
    for tier in TIERS:
        text = ''.join(f'{s}\n' for s in tasks[tier])
        write_atomic(paths['tasks'][tier], lambda fh, text=text: fh.write(text.encode()))
    prov = _provenance()
    tier_stats = {tier: {'n_sections': len(tasks[tier]),
                         'n_cells': sum(r['n_parent'] for r in rows if r['tier'] == tier),
                         'max_cells': max((r['n_parent'] for r in rows if r['tier'] == tier), default=0)}
                  for tier in TIERS}
    _write_json(paths['json'], {
        'format': PLAN_FORMAT,
        'inputs': {
            'composition_file_path': os.path.abspath(args.composition_file_path),
            'composition_sha256': sha256(args.composition_file_path),
            'corpus_dataset_names_file_path': os.path.abspath(args.corpus_dataset_names_file_path),
            'corpus_dataset_names_sha256': sha256(args.corpus_dataset_names_file_path),
            'silver_directory_path': silver,
            'n_datasets': len(names), 'n_silver_files': len(described),
            'n_silver_sections': len(by_section),
        },
        'settings': {'large_threshold': args.large_threshold,
                     'tier_rule': 'large if n_parent > large_threshold, else small',
                     'task_order': 'per tier by decreasing n_parent, then section name',
                     'cells': 'obs filter_pass == 1 if the column exists, else all (TERRA filter_cells)'},
        'n_sections': len(rows),
        'n_cells': sum(r['n_parent'] for r in rows),
        'tiers': tier_stats,
        'multi_file_sections': multi_file,
        'sections_with_differing_genes': differing,
        'silver_sections_not_planned': {'n': len(not_planned), 'sections': not_planned},
        'dataset_folders_without_files': empty,
        'outputs': {os.path.basename(p): sha256(p) for p in (paths['tsv'], *paths['tasks'].values())},
        **prov,
        'command': command,
        'versions': package_versions(),
    })
    logger.info(f'plan: {len(rows)} sections, {sum(r["n_parent"] for r in rows):,} cells; '
                + '; '.join(f"{tier}: {s['n_sections']} sections, {s['n_cells']:,} cells (max {s['max_cells']:,})"
                            for tier, s in tier_stats.items())
                + f'; {len(multi_file)} sections in several files; {len(not_planned)} silver sections not in '
                f'the composition; wrote {labels} in {time.time() - started:.0f} s')
    print(f'Plan written to {labels}: '
          + ', '.join(f"{s['n_sections']} {tier} sections" for tier, s in tier_stats.items())
          + ' (array sizes: ' + ', '.join(f'tasks_{tier}.txt {s["n_sections"]}' for tier, s in tier_stats.items())
          + ').')
    return 0


def read_plan(labels):
    """
    The plan of a labels folder: {'rows': section -> row of plan.tsv, 'tasks': tier -> sections, 'json': plan.json}.
    Checks: plan.json exists (a complete plan) with its format; plan.tsv and the task lists are the files it
    records (sha256); plan.tsv has its columns and valid values; line k of tasks_<tier>.txt is the section with
    that tier and task_index k, every section once.
    """
    from save_layout_n_nonzero_tokens import sha256
    paths = plan_paths(labels)
    if not os.path.isfile(paths['json']):
        raise Failure(f"no plan in '{labels}' (plan.json is missing): run the plan subcommand first.")
    record = _read_json(paths['json'])
    if record.get('format') != PLAN_FORMAT:
        raise Failure(f"'{paths['json']}' has format {record.get('format')!r}, not {PLAN_FORMAT!r}.")
    recorded = record.get('outputs') or {}
    for path in (paths['tsv'], *paths['tasks'].values()):
        if not os.path.isfile(path) or recorded.get(os.path.basename(path)) != sha256(path):
            raise Failure(f"'{path}' is missing or not the file plan.json records (edited after the plan?): plan "
                          'again (--overwrite).')
    with open(paths['tsv'], encoding='utf-8') as fh:
        lines = fh.read().split('\n')
    if tuple(lines[0].split('\t')) != PLAN_COLUMNS:
        raise Failure(f"'{paths['tsv']}': its columns are not {list(PLAN_COLUMNS)}.")
    rows = collections.OrderedDict()
    for number, line in enumerate(lines[1:], 2):
        if not line:
            continue
        fields = line.split('\t')
        try:
            row = dict(zip(PLAN_COLUMNS, fields))
            row.update(task_index=int(row['task_index']), n_parent=int(row['n_parent']),
                       n_vars=int(row['n_vars']), files=row['files'].split(';'))
            ok = (len(fields) == len(PLAN_COLUMNS) and row['tier'] in TIERS and row['task_index'] >= 1
                  and row['n_parent'] >= 1 and row['n_vars'] >= 1 and all(row['files'])
                  and row['section'] not in rows and SAFE_NAME.fullmatch(row['section']))
        except (KeyError, ValueError):
            ok = False
        if not ok:
            raise Failure(f"'{paths['tsv']}', line {number}: not a valid plan row: {line[:200]!r}")
        rows[row['section']] = row
    tasks = {}
    for tier in TIERS:
        with open(paths['tasks'][tier], encoding='utf-8') as fh:
            tasks[tier] = [line.strip() for line in fh.read().split('\n') if line.strip()]
        expected = [r['section'] for r in sorted((r for r in rows.values() if r['tier'] == tier),
                                                 key=lambda r: r['task_index'])]
        indices = [r['task_index'] for r in rows.values() if r['tier'] == tier]
        if tasks[tier] != expected or sorted(indices) != list(range(1, len(indices) + 1)):
            raise Failure(f"'{paths['tasks'][tier]}' does not list the {tier} sections of plan.tsv by task_index.")
    return {'rows': rows, 'tasks': tasks, 'json': record}


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

def compared_settings(settings):
    """The settings as run and status compare them: all but the free-text 'recipe' (rewording it changes no
    label). A change of the computation must change or add a key of clustering_settings, so that sections
    clustered before and after it count as clustered with other settings."""
    if isinstance(settings, dict):
        return {k: v for k, v in settings.items() if k != 'recipe'}
    return settings


def clustering_settings(args):
    """The clustering settings of a run (checked); recorded in every section's json and in the manifest. While a
    labels folder is in use, keep the keys and values: status writes no manifest for sections clustered with
    other settings (compared_settings)."""
    problems = []
    if args.n_top_genes < 2:
        problems.append('--n_top_genes: use 2 or more')
    if args.n_comps < 1:
        problems.append('--n_comps: use 1 or more')
    if args.n_neighbors < 2:
        problems.append('--n_neighbors: use 2 or more')
    if not args.resolution > 0:
        problems.append('--resolution: use a value > 0')
    if args.n_iterations == 0:
        problems.append('--n_iterations: use 1 or more (or a negative value: until stable)')
    if not 0 <= args.seed < 2 ** 31:
        problems.append('--seed: use 0 <= seed < 2**31')
    if args.min_cells < 3:
        problems.append('--min_cells: use 3 or more')
    if problems:
        raise Failure('; '.join(problems))
    return {'recipe': RECIPE, 'n_top_genes': args.n_top_genes, 'hvg_flavor': 'seurat',
            'max_comps': args.n_comps, 'svd_solver': 'arpack', 'max_neighbors': args.n_neighbors,
            'neighbors_method': 'umap', 'metric': 'euclidean', 'resolution': float(args.resolution),
            'n_iterations': args.n_iterations, 'leiden_flavor': 'igraph', 'directed': False, 'seed': args.seed,
            'min_cells': args.min_cells}


def selected_sections(args, plan):
    """The sections a run clusters: --sections (in the given order, each once), or line --task_index of
    tasks_<--tier>.txt."""
    if args.sections and (args.tier or args.task_index is not None):
        raise Failure('give --sections, or --tier with --task_index, not both.')
    if args.sections:
        unknown = [s for s in args.sections if s not in plan['rows']]
        if unknown:
            raise Failure(f'sections not in the plan: {unknown[:10]}')
        return list(dict.fromkeys(args.sections))
    if not args.tier or args.task_index is None:
        raise Failure('give --sections, or --tier and --task_index (an LSF array element).')
    tasks = plan['tasks'][args.tier]
    if not 1 <= args.task_index <= len(tasks):
        raise Failure(f'--task_index {args.task_index}: tasks_{args.tier}.txt lists {len(tasks)} sections (1 to '
                      f'{len(tasks)}).')
    return [tasks[args.task_index - 1]]


def batch_ids_of(cell_ids):
    """The batch ids '<part0>_<part1>' of cell ids '<part0>_<part1>_...' (a numpy str array), as TERRA's
    terra.datasets.utils._batch_ids_from_cell_ids parses them."""
    import numpy as np
    p1 = np.char.partition(cell_ids, '_')
    p2 = np.char.partition(p1[:, 2], '_')
    return np.char.add(np.char.add(p1[:, 0], '_'), p2[:, 0])


def cell_id64(section, cell_ids):
    """
    The id64 (subsample_train_split.id64_many) of every cell id. Checks: each id is a string whose batch id (TERRA's
    parse) is the section, so that the corpus rows of the section are these cells; no id repeats; no two ids share
    an id64 (the subset builder finds cells by id64).
    """
    import numpy as np
    import pandas as pd
    values = cell_ids.tolist()
    not_text = [v for v in values if not isinstance(v, str)]
    if not_text:
        raise Failure(f'section {section}: {len(not_text):,} cell ids are not strings (e.g. {not_text[:3]}).')
    if values:
        batches = batch_ids_of(np.asarray(values, dtype=str))
        wrong = np.flatnonzero(batches != section)
        if len(wrong):
            raise Failure(f'section {section}: {len(wrong):,} cell ids are not of the section (their batch id, the '
                          f'first two _-fields, differs; e.g. {[values[i] for i in wrong[:3]]}).')
    index = pd.Index(values)
    if index.has_duplicates:
        repeated = index[index.duplicated()].unique()
        raise Failure(f'section {section}: {len(repeated):,} cell ids occur more than once (e.g. '
                      f'{repeated[:3].tolist()}); cells must be unique within a section.')
    ids = _sts().id64_many(values)
    unique, counts = np.unique(ids, return_counts=True)
    if (counts > 1).any():
        shared = set(unique[counts > 1].tolist())
        examples = [v for v, i in zip(values, ids.tolist()) if i in shared][:4]
        raise Failure(f'section {section}: {int((counts > 1).sum())} id64 values are shared by different cell '
                      f'ids (e.g. {examples}); the subset builder could not tell these cells apart.')
    return ids


def count_qc(x):
    """
    Per cell (rows of x, CSR without stored zeros): total counts (float64 sums over blocks of rows of at most
    NNZ_BLOCK stored values, so the temporaries stay small for any panel) and detected genes (stored values);
    whether every count is an integer; x restricted to the genes with counts (in their order).
    """
    import numpy as np
    n_cells = x.shape[0]
    indptr = x.indptr.astype(np.int64)
    total = np.zeros(n_cells, dtype=np.float64)
    integer = True
    a = 0
    while a < n_cells:
        # rows a..b-1: those whose values end within NNZ_BLOCK of row a's first value (at least one row)
        b = int(np.searchsorted(indptr, indptr[a] + NNZ_BLOCK, side='right')) - 1
        b = min(max(b, a + 1), n_cells)
        lo, hi = int(indptr[a]), int(indptr[b])
        data = x.data[lo:hi].astype(np.float64)
        integer = integer and bool(np.all(data == np.floor(data)))
        cumulative = np.concatenate(([0.0], np.cumsum(data)))
        total[a:b] = cumulative[indptr[a + 1:b + 1] - lo] - cumulative[indptr[a:b] - lo]
        a = b
    n_genes = np.diff(indptr).astype(np.int32)
    detected = np.bincount(x.indices, minlength=x.shape[1]) > 0
    if not detected.all():
        x = x[:, np.flatnonzero(detected)]
    return total, n_genes, integer, x


def _import_scanpy(threads):
    """scanpy, quiet, with its n_jobs; adds the getnnz shim where scipy's sparse arrays lack it."""
    import scipy
    added = _add_getnnz_to_sparse_arrays()
    if added:
        logger.info(f'scipy compatibility shim: getnnz added to {added} (scipy {scipy.__version__})')
    import scanpy as sc
    sc.settings.verbosity = 1
    sc.settings.n_jobs = threads
    return sc


def cluster_counts(x, settings, threads, steps):
    """
    Leiden labels of the cells (rows) of x, the raw counts of the genes with counts (CSR float32, normalized in
    place: the caller's x changes), with the settings' recipe; one cluster (all 0) for fewer than min_cells cells,
    fewer than 2 genes or fewer than 2 highly variable genes. Returns (labels, info): clustering ('leiden' or
    'single_cluster'), the reason for a single cluster, n_genes_used, hvg, n_comps and n_neighbors (0: not
    computed). Timings go to `steps`.
    """
    import numpy as np
    n_cells, n_genes = x.shape
    reason = None
    if n_cells < settings['min_cells']:
        reason = f"fewer than {settings['min_cells']} cells"
    elif n_genes < 2:
        reason = 'fewer than 2 genes with counts'
    if reason:
        logger.info(f'  one cluster: {reason}')
        return np.zeros(n_cells, dtype=np.int64), {
            'clustering': 'single_cluster', 'single_cluster_reason': reason, 'n_genes_used': 0, 'hvg': False,
            'n_comps': 0, 'n_neighbors': 0}
    import anndata as ad
    sc = _import_scanpy(threads)
    seed = settings['seed']
    adata = ad.AnnData(X=x)
    del x
    t = time.time()
    sc.pp.normalize_total(adata, target_sum=None)
    sc.pp.log1p(adata)
    steps['normalize_log1p'] = time.time() - t
    hvg = n_genes > settings['n_top_genes']
    if hvg:
        t = time.time()
        sc.pp.highly_variable_genes(adata, n_top_genes=settings['n_top_genes'], flavor='seurat')
        keep = adata.var['highly_variable'].to_numpy(dtype=bool)
        adata = adata[:, keep].copy()
        steps['hvg'] = time.time() - t
    n_used = adata.n_vars
    logger.info(f"  normalize_total + log1p {steps['normalize_log1p']:.1f} s"
                + (f"; HVG (seurat) {n_used:,} of {n_genes:,} genes {steps['hvg']:.1f} s" if hvg else
                   f'; all {n_genes:,} genes (<= n_top_genes)'))
    if n_used < 2:   # (scanpy keeps no gene of undefined dispersion; PCA needs 2 genes for one component)
        reason = f'fewer than 2 highly variable genes ({n_used})'
        logger.warning(f'  one cluster: {reason}')
        return np.zeros(n_cells, dtype=np.int64), {
            'clustering': 'single_cluster', 'single_cluster_reason': reason, 'n_genes_used': int(n_used),
            'hvg': True, 'n_comps': 0, 'n_neighbors': 0}
    n_comps = min(settings['max_comps'], n_used - 1, n_cells - 1)
    t = time.time()
    sc.pp.pca(adata, n_comps=n_comps, svd_solver='arpack', random_state=seed, mask_var=None)
    adata.X = None
    steps['pca'] = time.time() - t
    n_neighbors = min(settings['max_neighbors'], n_cells - 1)
    t = time.time()
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, use_rep='X_pca', random_state=seed)
    steps['neighbors'] = time.time() - t
    t = time.time()
    sc.tl.leiden(adata, resolution=settings['resolution'], flavor='igraph', n_iterations=settings['n_iterations'],
                 random_state=seed, directed=False)
    steps['leiden'] = time.time() - t
    labels = adata.obs['leiden'].astype(str).astype(np.int64).to_numpy()
    logger.info(f"  PCA {n_comps} comps {steps['pca']:.1f} s; neighbours k={n_neighbors} "
                f"{steps['neighbors']:.1f} s; Leiden {steps['leiden']:.1f} s")
    return labels, {'clustering': 'leiden', 'single_cluster_reason': None, 'n_genes_used': int(n_used),
                    'hvg': bool(hvg), 'n_comps': int(n_comps), 'n_neighbors': int(n_neighbors)}


def relabel_by_size(labels):
    """Labels 0..K-1 by decreasing cluster size, ties by the original label (as numbers), as int32."""
    import numpy as np
    unique, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    order = np.lexsort((unique, -counts))
    new = np.empty(len(unique), dtype=np.int32)
    new[order] = np.arange(len(unique), dtype=np.int32)
    return new[np.asarray(inverse).reshape(-1)]


def cluster_qc(cluster, total_counts, n_genes):
    """Per cluster (0..K-1): size, median total counts and median detected genes."""
    import numpy as np
    out = []
    for c in range(int(cluster.max()) + 1 if len(cluster) else 0):
        member = cluster == c
        out.append({'cluster': c, 'size': int(member.sum()),
                    'median_total_counts': float(np.median(total_counts[member])),
                    'median_n_genes': float(np.median(n_genes[member]))})
    return out


def npz_bytes(arrays):
    """An uncompressed .npz of the arrays (np.load reads it), in their order, with fixed zip timestamps: equal
    arrays give equal bytes (and sha256), unlike np.savez."""
    import numpy as np
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for name, value in arrays.items():
            info = zipfile.ZipInfo(f'{name}.npy', date_time=NPZ_DATE_TIME)
            info.external_attr = 0o644 << 16
            with zf.open(info, 'w', force_zip64=True) as fh:
                np.lib.format.write_array(fh, np.ascontiguousarray(value), allow_pickle=False)
    return buffer.getvalue()


def cluster_one_section(labels, section, row, settings, threads, command):
    """Reads, checks and clusters one section (see the module docstring) and writes its npz, then its json."""
    import hashlib

    import numpy as np
    from save_layout_n_nonzero_tokens import sha256, write_atomic
    started = time.time()
    steps = {}
    logger.info(f"{section}: {len(row['files'])} file(s), {row['n_parent']:,} cells x {row['n_vars']:,} genes "
                'planned')
    t = time.time()
    x, cell_ids, genes_mode = read_section(section, row['files'])
    steps['read'] = time.time() - t
    n_cells, n_vars = x.shape
    if n_cells != row['n_parent']:
        raise Failure(f"section {section}: its files hold {n_cells:,} cells, plan.tsv {row['n_parent']:,}: the "
                      'silver files changed after the plan (plan again).')
    if n_vars != row['n_vars']:
        raise Failure(f"section {section}: its files hold {n_vars:,} genes, plan.tsv {row['n_vars']:,}: the "
                      'silver files changed after the plan (plan again).')
    t = time.time()
    ids = cell_id64(section, cell_ids)
    del cell_ids
    total_counts, n_genes, integer, x = count_qc(x)
    steps['ids_qc'] = time.time() - t
    n_detected = int(x.shape[1])
    logger.info(f"  read {steps['read']:.1f} s ({genes_mode}); {n_cells:,} cells, {n_detected:,} of {n_vars:,} "
                f'genes with counts; median total counts {np.median(total_counts):.0f}, median genes '
                f'{np.median(n_genes):.0f}' + ('' if integer else '; counts are not all integers'))
    raw_labels, info = cluster_counts(x, settings, threads, steps)
    del x
    cluster = relabel_by_size(raw_labels)
    order = np.argsort(ids, kind='stable')
    arrays = collections.OrderedDict([
        ('id64', ids[order].astype(NPZ_DTYPES['id64'])),
        ('cluster', cluster[order].astype(NPZ_DTYPES['cluster'])),
        ('total_counts', total_counts[order].astype(NPZ_DTYPES['total_counts'])),
        ('n_genes', n_genes[order].astype(NPZ_DTYPES['n_genes']))])
    clusters = cluster_qc(arrays['cluster'], arrays['total_counts'], arrays['n_genes'])
    payload = npz_bytes(arrays)
    digest = hashlib.sha256(payload).hexdigest()
    paths = section_paths(labels, section)
    prov = _provenance()
    record = {
        'format': SECTION_FORMAT, 'section': section, 'files': list(row['files']),
        'n_cells': int(n_cells), 'n_vars': int(n_vars), 'n_genes_detected': n_detected,
        'n_genes_used': info['n_genes_used'], 'hvg': info['hvg'], 'n_comps': info['n_comps'],
        'n_neighbors': info['n_neighbors'], 'resolution': settings['resolution'],
        'n_iterations': settings['n_iterations'], 'seed': settings['seed'],
        'n_clusters': len(clusters), 'clusters': clusters,
        'median_total_counts': float(np.median(total_counts)), 'median_n_genes': float(np.median(n_genes)),
        'npz_sha256': digest,
        'seconds': None,   # set below
        'versions': package_versions(),
        'code_commit': prov['code_commit'], 'created': prov['created'], 'host': prov['host'],
        'lsf_job_id': prov['lsf_job_id'],
        # beyond the interface contract
        'lsf_job_index': prov['lsf_job_index'],
        'clustering': info['clustering'], 'single_cluster_reason': info['single_cluster_reason'],
        'genes_of_files': genes_mode, 'counts_integer': integer,
        'settings': settings, 'threads': threads,
        'platform': host_platform(),   # (after the clustering: its libraries are loaded)
        'step_seconds': {k: round(v, 2) for k, v in steps.items()},
        'command': command,
    }
    # the section reads as missing (not done) while its files are replaced
    _remove_manifest(labels, f'section {section} is (re)written')
    if _remove(paths['json']):
        logger.info(f'  replacing the earlier result of {section}')
    write_atomic(paths['npz'], lambda fh: fh.write(payload))
    if sha256(paths['npz']) != digest:
        raise Failure(f"'{paths['npz']}' does not read back as the bytes written.")
    record['seconds'] = round(time.time() - started, 1)
    _write_json(paths['json'], record)
    _remove(paths['failed'])
    sizes = [c['size'] for c in clusters]
    logger.info(f"  {len(clusters)} clusters ({info['clustering']}; sizes {sizes[:6]}"
                + (' ...' if len(sizes) > 6 else '') + f"); wrote {paths['npz']} (+ .json) in "
                f"{record['seconds']:.1f} s")
    return record


def _write_failure(labels, section, error):
    path = section_paths(labels, section)['failed']
    try:
        _write_json(path, {'format': FAILURE_FORMAT, 'section': section,
                           'error': f'{type(error).__name__}: {error}',
                           'traceback': traceback.format_exc(), 'created': _now(), 'host': platform.node(),
                           'lsf_job_id': os.environ.get('LSB_JOBID'),
                           'lsf_job_index': os.environ.get('LSB_JOBINDEX')})
    except OSError as e:
        logger.error(f"could not write '{path}': {e}")


def cmd_run(args, command):
    """The run subcommand (see the module docstring); exit 1 if a section failed."""
    settings = clustering_settings(args)
    labels = os.path.abspath(args.labels_folder_path)
    plan = read_plan(labels)
    sections = selected_sections(args, plan)
    os.makedirs(plan_paths(labels)['sections'], exist_ok=True)
    logger.info(f'run: {len(sections)} section(s) of {labels} with {args.threads} thread(s); settings '
                + json.dumps({k: v for k, v in settings.items() if k != 'recipe'}))
    failed = []
    for i, section in enumerate(sections, 1):
        row = plan['rows'][section]
        state, detail = section_result(labels, section, row)
        if state == 'done' and not args.overwrite:
            note = ('' if compared_settings(detail.get('settings')) == compared_settings(settings) else
                    f' (with other settings: {compared_settings(detail.get("settings"))})')
            logger.info(f'[{i}/{len(sections)}] {section}: done{note}; skipped (--overwrite redoes it)')
            if note:
                logger.warning(f"{section} was clustered with other settings than this run's; status reports "
                               'mixed settings until it is redone with --overwrite')
            continue
        if state == 'failed' and os.path.exists(section_paths(labels, section)['json']):
            logger.warning(f'{section}: its result is invalid ({detail}); it is redone')
        logger.info(f'[{i}/{len(sections)}] {section}')
        try:
            cluster_one_section(labels, section, row, settings, args.threads, command)
        except Exception as e:   # one section's failure: recorded, the others still run
            logger.error(f'{section} failed: {type(e).__name__}: {e}')
            if not isinstance(e, Failure):
                logger.error(traceback.format_exc())
            _write_failure(labels, section, e)
            failed.append(section)
    if failed:
        logger.error(f'{len(failed)} of {len(sections)} sections failed: {failed[:10]} (their .failed files say '
                     'why)')
        return EXIT_FAILED
    logger.info(f'run: {len(sections)} section(s) done')
    return 0


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------

def npz_problems(path, record):
    """
    What is wrong with a section's arrays (empty if nothing): the four arrays and no other, their dtypes, n_cells
    entries each, id64 strictly ascending, labels 0..K-1 (K = n_clusters) whose sizes are the json's clusters and
    do not increase.
    """
    import numpy as np
    try:
        with np.load(path, allow_pickle=False) as z:
            if sorted(z.files) != sorted(NPZ_DTYPES):
                return [f'its npz holds {sorted(z.files)}, not {list(NPZ_DTYPES)}']
            arrays = {k: z[k] for k in NPZ_DTYPES}
    except (OSError, ValueError, zipfile.BadZipFile) as e:
        return [f'its npz cannot be read ({type(e).__name__}: {e})']
    problems = []
    n = record.get('n_cells')
    for k, dtype in NPZ_DTYPES.items():
        if arrays[k].dtype != np.dtype(dtype) or arrays[k].shape != (n,):
            problems.append(f'npz {k}: {arrays[k].dtype} {arrays[k].shape}, expected {dtype} ({n},)')
    if problems:
        return problems
    if n and np.any(np.diff(arrays['id64']) <= 0):
        problems.append('npz id64 is not strictly ascending')
    cluster = arrays['cluster']
    k = record.get('n_clusters')
    if n and (cluster.min() < 0 or cluster.max() >= (k or 0)):
        problems.append(f'npz cluster labels outside 0..{k}-1')
    else:
        sizes = np.bincount(cluster, minlength=k or 0).tolist()
        recorded = [c.get('size') for c in record.get('clusters') or []]
        if sizes != recorded:
            problems.append(f"npz cluster sizes {sizes[:5]}... are not the json's {recorded[:5]}...")
        elif any(a < b for a, b in zip(sizes, sizes[1:])):
            problems.append('cluster labels are not in decreasing order of size')
    return problems


def section_result(labels, section, row):
    """
    ('done', json record) if the section's json is valid for the plan row: its format and section, the plan's files
    and n_cells, its npz present with the json's npz_sha256 and valid arrays (npz_problems); ('failed', reason) if
    its json is invalid, or there is no json and its last run failed; ('missing', None) otherwise.
    """
    from save_layout_n_nonzero_tokens import sha256
    paths = section_paths(labels, section)
    if not os.path.exists(paths['json']):
        if os.path.exists(paths['failed']):
            try:
                error = _read_json(paths['failed']).get('error')
            except Failure as e:
                error = str(e)
            return 'failed', f'its last run failed: {error}'
        return 'missing', None
    try:
        record = _read_json(paths['json'])
    except Failure as e:
        return 'failed', str(e)
    problems = []
    if record.get('format') != SECTION_FORMAT or record.get('section') != section:
        problems.append(f"its json has format {record.get('format')!r} and section {record.get('section')!r}")
    if record.get('files') != row['files']:
        problems.append("its files are not the plan's")
    if record.get('n_cells') != row['n_parent']:
        problems.append(f"{record.get('n_cells')} cells, the plan has {row['n_parent']}")
    if not os.path.isfile(paths['npz']):
        problems.append('its npz is missing')
    elif sha256(paths['npz']) != record.get('npz_sha256'):
        problems.append("its npz's sha256 is not the json's npz_sha256")
    elif not problems:
        problems += npz_problems(paths['npz'], record)
    if problems:
        return 'failed', '; '.join(problems)
    return 'done', record


# the log folder of cluster_sections.lsf's #BSUB -o/-e lines, relative to the data_preparation folder of the export
LSF_LOG_FOLDER = '../../logs/data_preparation/cluster_sections'


def resubmit_command(labels, tier, elements):
    """The bsub command of array elements of a tier (an LSF index list), from the data_preparation folder of the
    export, with the tier's options (TIER_BSUB_OPTIONS). It first creates the log folder of the job script's #BSUB -o/-e
    lines, which a fresh export does not have."""
    import shlex
    options = TIER_BSUB_OPTIONS[tier]
    return (f'mkdir -p {LSF_LOG_FOLDER} && LABELS={shlex.quote(labels)} TIER={tier} '
            f'bsub -J "cluster_sections_{tier}[{elements}]"' + (f' {options}' if options else '')
            + ' < cluster_sections.lsf')


def lsf_index_list(indices):
    """Task indices as an LSF array index list, runs of consecutive indices as ranges: [7, 1, 2, 3] -> '1-3,7'."""
    indices = sorted(set(indices))
    parts, start = [], None
    for i, k in enumerate(indices):
        if start is None:
            start = k
        if i + 1 == len(indices) or indices[i + 1] != k + 1:
            parts.append(str(start) if start == k else f'{start}-{k}')
            start = None
    return ','.join(parts)


def cmd_status(args, command):
    """The status subcommand (see the module docstring): exit 0 with manifest.json, else 3."""
    from save_layout_n_nonzero_tokens import sha256, write_atomic
    labels = os.path.abspath(args.labels_folder_path)
    paths = plan_paths(labels)
    plan = read_plan(labels)
    done, failed, missing = collections.OrderedDict(), collections.OrderedDict(), []
    for section in _natural(plan['rows']):
        state, detail = section_result(labels, section, plan['rows'][section])
        if state == 'done':
            done[section] = detail
        elif state == 'failed':
            failed[section] = detail
        else:
            missing.append(section)
    n_planned = len(plan['rows'])
    print(f"{labels}: {n_planned} sections planned ({len(plan['tasks']['small'])} small, "
          f"{len(plan['tasks']['large'])} large), {sum(r['n_parent'] for r in plan['rows'].values()):,} cells")
    print(f'done: {len(done)}, missing: {len(missing)}, failed: {len(failed)}')
    if missing:
        print(f'missing ({len(missing)}): ' + ' '.join(missing))
    for section, reason in failed.items():
        print(f'failed: {section}: {reason}')
    if missing or failed:
        # (a rerun without --overwrite redoes failed sections; the tier's bsub options keep its thread count)
        elements = {tier: lsf_index_list(plan['rows'][s]['task_index'] for s in (*missing, *failed)
                                         if plan['rows'][s]['tier'] == tier) for tier in TIERS}
        print('array elements to (re)submit: ' + '; '.join(
            f'{tier} [{text}]' for tier, text in elements.items() if text))
        print('  (a missing section may still be pending or running: resubmit only elements that bjobs no longer '
              'lists; from the data_preparation folder of the export)')
        for tier, text in elements.items():
            if text:
                print('  ' + resubmit_command(labels, tier, text))
    stale = [s for s in done if os.path.exists(section_paths(labels, s)['failed'])]
    if stale:
        print(f'note: {len(stale)} done sections still have a .failed file of an earlier run: {stale[:5]}')
    leftovers = sorted(p.name for p in Path(paths['sections']).glob('*.tmp-*')) if os.path.isdir(
        paths['sections']) else []
    if leftovers:
        print(f'note: {len(leftovers)} temporary files of interrupted writes (safe to delete): {leftovers[:3]}')
    settings_used = collections.defaultdict(list)
    for section, record in done.items():
        settings_used[json.dumps(compared_settings(record.get('settings')), sort_keys=True)].append(section)
    if len(settings_used) > 1:
        print(f'mixed settings: the done sections were clustered with {len(settings_used)} settings:')
        for text, sections in settings_used.items():
            print(f'  {len(sections)} sections (e.g. {sections[:3]}): {text}')
    if done:
        n_clusters = sorted(r['n_clusters'] for r in done.values())
        single = collections.Counter(r.get('single_cluster_reason') for r in done.values()
                                     if r.get('clustering') == 'single_cluster')
        print(f'clusters per done section: min {n_clusters[0]}, median {n_clusters[len(n_clusters) // 2]}, max '
              f'{n_clusters[-1]}; {sum(single.values())} sections are one cluster'
              + (' (' + '; '.join(f'{k}: {v}' for k, v in sorted(single.items(), key=str)) + ')' if single else ''))
        # (labels depend on the thread count and the CPU type: see run)
        threads = collections.Counter(r.get('threads') for r in done.values())
        print('threads of the done sections: ' + ', '.join(f'{t} ({n} sections)'
                                                         for t, n in sorted(threads.items(), key=str)))
        cpus = collections.Counter((r.get('platform') or {}).get('cpu_model') or 'not recorded'
                                   for r in done.values())
        print('CPUs of the done sections: ' + ', '.join(f'{c} ({n} sections)' for c, n in sorted(cpus.items())))
    if len(done) < n_planned or len(settings_used) > 1:
        if _remove(paths['manifest']):
            print(f"removed the stale {paths['manifest']}")
        print(f'incomplete: no manifest (exit {EXIT_INCOMPLETE})')
        return EXIT_INCOMPLETE
    manifest = {
        'format': MANIFEST_FORMAT,
        'n_sections': len(done),
        'n_cells': sum(r['n_cells'] for r in done.values()),
        'settings': next(iter(done.values())).get('settings'),
        'sections': collections.OrderedDict(
            (s, {'n_cells': r['n_cells'], 'n_clusters': r['n_clusters'], 'npz_sha256': r['npz_sha256']})
            for s, r in done.items()),
        # beyond the interface contract (no timestamp: an unchanged set of sections gives the same file)
        'n_clusters': sum(r['n_clusters'] for r in done.values()),
        'plan_tsv_sha256': sha256(paths['tsv']),
        'plan_json_sha256': sha256(paths['json']),
    }
    text = json.dumps(manifest, indent=2) + '\n'
    current = None
    if os.path.isfile(paths['manifest']):
        with open(paths['manifest']) as fh:
            current = fh.read()
    if current == text:
        print(f"complete: {paths['manifest']} is up to date")
    else:
        write_atomic(paths['manifest'], lambda fh: fh.write(text.encode()))
        print(f"complete: wrote {paths['manifest']} ({manifest['n_sections']} sections, "
              f"{manifest['n_cells']:,} cells, {manifest['n_clusters']:,} clusters)")
    return 0


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------

def _default_threads():
    try:
        return max(1, int(os.environ.get('LSB_DJOB_NUMPROC', '1')))
    except ValueError:
        return 1


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)

    plan = sub.add_parser('plan', help='map the sections to their silver files; write the plan and task lists')
    plan.add_argument('--composition_file_path', required=True,
                      help="The baseline subset's composition table (subsample_train_split.py, "
                           '<corpus>_subsample_<split>_composition.tsv).')
    plan.add_argument('--silver_directory_path', required=True,
                      help="The silver root holding the corpus datasets' folders, the files the corpus was tokenized "
                           'from (hst_corpus_110m: $D/silver, not $D/silver/hst_corpus_110m).')
    plan.add_argument('--corpus_dataset_names_file_path', required=True,
                      help='The corpus datasets (silver folder names), one per line, e.g. '
                           'hst_corpus_110m/hst_corpus_110m_dataset_names.txt.')
    plan.add_argument('--labels_folder_path', required=True, help='Output folder (created if missing).')
    plan.add_argument('--large_threshold', type=int, default=DEFAULT_LARGE_THRESHOLD,
                      help='Sections of more cells than this are in the large tier (default '
                           f'{DEFAULT_LARGE_THRESHOLD:,}).')
    plan.add_argument('--overwrite', action='store_true', help='Replace an existing plan.')

    run = sub.add_parser('run', help='cluster sections of the plan')
    run.add_argument('--labels_folder_path', required=True)
    run.add_argument('--tier', choices=TIERS, help='With --task_index: line K of tasks_<tier>.txt.')
    run.add_argument('--task_index', type=int, help='1-based line of tasks_<tier>.txt (the LSF array index).')
    run.add_argument('--sections', nargs='+', metavar='SECTION', help='Sections to cluster (instead of a task).')
    run.add_argument('--threads', type=int, default=_default_threads(),
                     help='Threads (OpenMP, MKL, OpenBLAS, numba, scanpy n_jobs; default: LSB_DJOB_NUMPROC or 1).')
    run.add_argument('--overwrite', action='store_true', help='Redo sections that are done.')
    run.add_argument('--n_top_genes', type=int, default=DEFAULTS['n_top_genes'],
                     help=f"Highly variable genes kept if a section has more genes (default "
                          f"{DEFAULTS['n_top_genes']}).")
    run.add_argument('--n_comps', type=int, default=DEFAULTS['n_comps'],
                     help=f"Principal components, at most (default {DEFAULTS['n_comps']}).")
    run.add_argument('--n_neighbors', type=int, default=DEFAULTS['n_neighbors'],
                     help=f"Neighbours of the kNN graph, at most (default {DEFAULTS['n_neighbors']}).")
    run.add_argument('--resolution', type=float, default=DEFAULTS['resolution'],
                     help=f"Leiden resolution (default {DEFAULTS['resolution']}).")
    run.add_argument('--n_iterations', type=int, default=DEFAULTS['n_iterations'],
                     help=f"Leiden iterations (default {DEFAULTS['n_iterations']}).")
    run.add_argument('--seed', type=int, default=DEFAULTS['seed'],
                     help=f"Seed of PCA, kNN and Leiden (default {DEFAULTS['seed']}).")
    run.add_argument('--min_cells', type=int, default=DEFAULTS['min_cells'],
                     help=f"Sections of fewer cells are one cluster (default {DEFAULTS['min_cells']}).")

    status = sub.add_parser('status', help='check the sections; write manifest.json once all are done')
    status.add_argument('--labels_folder_path', required=True)
    return p


def main(argv=None):
    """Runs a subcommand; returns the exit code (0, 1 on a refused input or a failed section, 3: status
    incomplete)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == 'run':
        if args.threads < 1:
            parser.error('--threads: use 1 or more.')
        # before numpy, scipy, numba or scanpy load (all are imported inside functions)
        for key in THREAD_VARIABLES:
            os.environ[key] = str(args.threads)
    # HDF5's file locks fail on some network file systems; the files are only read
    os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', stream=sys.stdout)
    command = [os.path.basename(__file__)] + argv
    try:
        if args.command == 'plan':
            return cmd_plan(args, command)
        if args.command == 'run':
            return cmd_run(args, command)
        return cmd_status(args, command)
    except Failure as e:
        logger.error(str(e))
        return EXIT_FAILED


if __name__ == '__main__':
    sys.exit(main())
