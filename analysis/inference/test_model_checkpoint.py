import argparse
import sys
sys.path.append("../../utils")

import logging
import math
import os
import re
import warnings
import pickle
import random
import time
from collections import defaultdict
from datetime import datetime
from itertools import chain, compress
from pathlib import Path

import anndata as ad
import torch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scib_metrics
import seaborn as sns
import squidpy as sq
from datasets import concatenate_datasets, load_from_disk
from scipy.sparse import csr_matrix
from sklearn.metrics.cluster import adjusted_rand_score, normalized_mutual_info_score
from sklearn.model_selection import train_test_split

from terra.inference import get_average_gene_embed, get_gene_embed, infer
from terra.datasets import prepare_dataset
from terra.tokenizers.params import read_tokenizer_params
from terra.utils.config import create_params_from_YAML_wandb_config
from terra.utils.distributed import init_distributed
from terra.utils.embedding import collect_adata_from_folder
from terra.utils.evaluation import clustering_metrics, classification_metrics

from analysis_utils import *
from eval_utils import (XHS1022_BATCH_IDS, XHS1022_DATASET_NAME,
                        XHS1022_GROUPS, XHS1022_NICHE_KEY,
                        cache_inputs, cached_inputs_problem,
                        check_eval_tokenization, check_raw_data_folder,
                        checkpoint_identity,
                        cluster_embedding, clustering_record_name,
                        evaluates_other_tokenized_data,
                        prepare_eval_dataset, resolve_eval_training_genes,
                        score_niches, write_json)


def layout_mismatches(data_config, recorded):
    """
    Settings of a model config's `data` section with which inference does not
    read the rows of the cell-graph dataset with tokenizer record `recorded`.

    The rows hold n_neighs + 1 segments of int(model_input_size /
    (n_neighs + 1)) entries (the stride). Inference reads the first
    seq_len_cell entries of each segment with the stride TERRA's
    `_truncation_settings` (inference/embed.py) gives: tokenized_seq_len_cell,
    else seq_len_cell, but the config's model_input_size // (n_neighs + 1)
    when tokenized_seq_len_cell is set and the config's model_input_size is
    the row length. It reads fewer segments than stored only with
    truncate_neighbors. Several mismatches misread the rows without an error,
    e.g. a model reading 256 genes per cell (the released models) of the
    16 x 512 corpus without tokenized_seq_len_cell. The rules are those of
    TERRA's `_layout_mismatches` (tokenizers/params.py, branch
    feat/compact-tokenized-data), which train() applies but inference does
    not. Records of other tokenizers, or without n_neighs, give no mismatch.
    """
    if (recorded.get('tokenizer') != 'CellGraphTokenizer'
            or data_config.get('tokenizer_type') != 'cell_graph'
            or recorded.get('n_neighs') is None
            or not recorded.get('model_input_size')):
        return []
    n_seg = int(recorded['n_neighs']) + 1
    row_length = int(recorded['model_input_size'])
    stride = int(row_length / n_seg)
    seq_len_cell = data_config.get('seq_len_cell')
    tokenized_seq_len_cell = data_config.get('tokenized_seq_len_cell')
    model_input_size = data_config.get('model_input_size')
    n_neighs = data_config.get('n_neighs')
    n_segments = data_config.get('n_segments')
    seq_len_neighborhood = data_config.get('seq_len_neighborhood')
    if (tokenized_seq_len_cell is not None and model_input_size and n_neighs
            and int(model_input_size) == row_length):
        read_stride = int(model_input_size) // (int(n_neighs) + 1)
    else:
        read_stride = tokenized_seq_len_cell or seq_len_cell
    mismatches = []
    if read_stride is not None and int(read_stride) != stride:
        mismatches.append(
            f'stride: inference reads segments of {read_stride} entries '
            f'(tokenized_seq_len_cell {tokenized_seq_len_cell!r}, seq_len_cell '
            f'{seq_len_cell!r}, model_input_size {model_input_size!r}, '
            f'n_neighs {n_neighs!r}), the dataset holds segments of {stride}; '
            f'data.tokenized_seq_len_cell: {stride} reads them')
    if seq_len_cell is not None and int(seq_len_cell) > stride:
        mismatches.append(
            f'seq_len_cell: config {seq_len_cell!r}, more than the {stride} '
            'entries per segment of the dataset')
    if n_segments is not None:
        if int(n_segments) > n_seg:
            mismatches.append(
                f"n_segments: config {n_segments!r}, more than the dataset's "
                f'{n_seg} segments')
        elif (int(n_segments) < n_seg
              and not data_config.get('truncate_neighbors', False)):
            mismatches.append(
                f"n_segments: config {n_segments!r}, fewer than the dataset's "
                f'{n_seg} segments without data.truncate_neighbors: true')
    if (None not in (n_segments, seq_len_cell, seq_len_neighborhood)
            and int(seq_len_neighborhood)
            != (int(n_segments) - 1) * int(seq_len_cell)):
        mismatches.append(
            f'seq_len_neighborhood: config {seq_len_neighborhood!r}, expected '
            '(n_segments - 1) * seq_len_cell = '
            f'{(int(n_segments) - 1) * int(seq_len_cell)}')
    return mismatches


def check_layout(data_config, logger):
    """
    Refuse to evaluate when the model reads the evaluation dataset with
    another layout than it holds (see `layout_mismatches`), e.g. a model
    trained on the 10 x 256 corpus pointed at the 16 x 512 one with
    --overwrite_tokenized_data_folder_path. Datasets without a tokenizer
    record cannot be checked (warning).
    """
    dataset_path = data_config.get('tokenized_data_folder_path')
    recorded = read_tokenizer_params(dataset_path) if dataset_path else None
    if recorded is None:
        logger.warning(
            f"The evaluation dataset '{dataset_path}' has no tokenizer record, "
            'so the layout the model reads (seq_len_cell, n_segments, '
            'tokenized_seq_len_cell, truncate_neighbors) is not checked '
            'against its rows.')
        return
    mismatches = layout_mismatches(data_config, recorded)
    if mismatches:
        raise ValueError(
            f"The model does not read the evaluation dataset '{dataset_path}' "
            f"({recorded['n_neighs']} neighbours per cell, rows of "
            f"{recorded['model_input_size']} entries) with its layout, so "
            'inference would misread its rows:\n  ' + '\n  '.join(mismatches))


def main(args):
    ### Define paths ###
    global artifacts_folder_path
    global folder_path
    artifacts_folder_path = args.artifacts_folder_path.rstrip('/')
    datasets_folder_path = '/nfs/team361/sb75/DATASETS'
    token_dict_path = f'{datasets_folder_path}/tokenizer/token_dictionary_homo_sapiens.pkl'
    folder_path = f'{artifacts_folder_path}/{args.cohort_name}/{args.load_timestamp}'
    ####################

    ### Set up figure params ###
    os.makedirs(f'{folder_path}/figures', exist_ok=True)
    plt.rcParams['font.size'] = 5
    plt.rcParams['text.usetex'] = False
    plt.rcParams['svg.fonttype'] = 'none'

    # Improve reproducibility of UMAP and Leiden
    os.environ['NUMBA_CPU_NAME'] = 'generic'

    sc.settings.figdir = f'{folder_path}/figures'

    sc.settings.set_figure_params(
        dpi=300,
        dpi_save=300,
        figsize=(6, 4),
        facecolor='white',
        fontsize=10
    )
    ############################


    ### Set up logger ###
    rank=0
    logging.basicConfig(format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    logger = logging.getLogger()
    logger.setLevel(logging.INFO if rank == 0 else logging.ERROR)
    #####################


    ### Load config ###
    params = create_params_from_YAML_wandb_config(
        f'{folder_path}/params.yaml', logger)
    trained_tokenized_data_folder_path = params['data'].get(
        'tokenized_data_folder_path')

    params['data']['batch_size'] = args.batch_size

    if args.read_checkpoint:
        params['state']['read_checkpoint'] = args.read_checkpoint
    if args.load_timestamp:
        params['state']['load_checkpoint'] = True
    if args.aws_run:
        # The n_nonzero lists may be absent or null (training on compact
        # tokenized data derives the lengths instead)
        if params['data'].get('precomputed_epoch_n_nonzero_tokens'):
            params['data']['precomputed_epoch_n_nonzero_tokens'] = params['data']['precomputed_epoch_n_nonzero_tokens'].replace(
                f'/fsx-shared/s3/{args.cohort_name}', f'{args.datasets_path}/tokenizer'
            )
        elif params['data'].get('precomputed_n_nonzero_tokens'):
            params['data']['precomputed_n_nonzero_tokens'] = params['data']['precomputed_n_nonzero_tokens'].replace(
                f'/fsx-shared/s3/{args.cohort_name}', f'{args.datasets_path}/tokenizer'
            )
        if params['data'].get('precomputed_epoch_splits'):
            params['data']['precomputed_epoch_splits'] = params['data']['precomputed_epoch_splits'].replace(
                f'/fsx-shared/s3/{args.cohort_name}', f'{args.datasets_path}/tokenizer'
            )
        elif params['data'].get('precomputed_split'):
            params['data']['precomputed_split'] = params['data']['precomputed_split'].replace(
                f'/fsx-shared/s3/{args.cohort_name}', f'{args.datasets_path}/tokenizer'
            )
        params['data']['token_dict_folder_path'] = params['data']['token_dict_folder_path'].replace(
            '/fsx-shared/s3', f'{args.datasets_path}/tokenizer'
        )
        if args.overwrite_tokenized_data_folder_path:
            params['data']['tokenized_data_folder_path'] = args.overwrite_tokenized_data_folder_path
        else:
            params['data']['tokenized_data_folder_path'] = params['data']['tokenized_data_folder_path'].replace(
                '/fsx-shared/s3', f'{args.datasets_path}/gold/cell-graph-tokenizer'
            ).replace(
                'hst_corpus_80m', 'hst_corpus_110m'
            ).replace(
                'hst_corpus_90m', 'hst_corpus_110m'
            )
        if 'test_batch_ids' in params['data']:
            del(params['data']['test_batch_ids'])
        if 'val_batch_ids' in params['data']:
            del(params['data']['val_batch_ids'])

    #params['data']['precomputed_n_nonzero_tokens'] = f'{args.datasets_path}/tokenizer/{params['data']['tokenized_data_folder_path'].split('/')[-1].split('.dataset')[0]}_n_nonzero_tokens_train.pkl"
    # The model must be evaluated on data tokenized exactly like its training
    # data (normalization, kNN, ...). With --aws_run the tokenized dataset is
    # replaced by --overwrite_tokenized_data_folder_path, whose default is one
    # specific tokenization, so make any mismatch visible.
    used_tokenized_data_folder_path = params['data']['tokenized_data_folder_path']
    logger.info(f'Model trained on tokenized data: {trained_tokenized_data_folder_path}')
    logger.info(f'Evaluating on tokenized data: {used_tokenized_data_folder_path}')
    if (trained_tokenized_data_folder_path is not None
            and Path(str(trained_tokenized_data_folder_path).rstrip('/')).name
            != Path(str(used_tokenized_data_folder_path).rstrip('/')).name):
        logger.warning(
            'Evaluation dataset differs from the training dataset; results are '
            'only meaningful if both use the same tokenization and number of '
            'neighbours. Pass an empty --overwrite_tokenized_data_folder_path to '
            'evaluate on the training dataset unless intended.')
    # Another tokenized dataset than the run's training data: the override is
    # given, in use and not the training path (an --aws_run rewrite of the
    # training path is the training data in another place). --include_xhs1022
    # checks such a dataset against the training data and does not reuse a
    # cached inference result for it.
    evaluates_other_data = evaluates_other_tokenized_data(
        args.overwrite_tokenized_data_folder_path,
        used_tokenized_data_folder_path,
        trained_tokenized_data_folder_path)
    # The cells' metadata (labels, coordinates) of another evaluation dataset,
    # e.g. the xhs1022 silver links of a mini-corpus run (--include_xhs1022);
    # without a trailing '/', which TERRA's collect_adata_from_folder would
    # skip the folder's own files for
    if args.overwrite_raw_data_folder_path:
        params['data']['raw_data_folder_path'] = args.overwrite_raw_data_folder_path.rstrip('/')
        logger.info(f"Metadata of the evaluated cells from: {params['data']['raw_data_folder_path']}")
    # A layout that does not fit the rows is misread without an error
    check_layout(params['data'], logger)

    # The genes the model is given (--training_genes): by default the run's
    # training-gene list (training_genes.json in the run folder, written by
    # train() or added with make_training_gene_list.py); runs without one
    # use all genes. infer() leaves the other genes out of the rows of the
    # test set (after the evaluation split selected them). An evaluation
    # with another choice than the run's default writes its outputs under
    # the dataset name + '_allgenes' or '_traingenes<sha>'.
    eval_genes = resolve_eval_training_genes(args.training_genes, folder_path,
                                             params, logger)
    dataset_name_suffix = eval_genes.suffix

    global layer
    layer = params['meta']['enc_depth']
    ###################


    ### Load token dict ###
    with open(token_dict_path, 'rb') as f:
        token_dict = pickle.load(f)
    # A training-gene list without a gene of the model is refused now,
    # before any data are read
    eval_genes.check_vocabulary(token_dict)

    token_dict_reverse =  {value: key for key, value in token_dict.items()}

    spv_dict = {
        k: v for k, v in token_dict.items() if k.startswith('spv_')}
    spv_start_idx = min(spv_dict.values())
    max_cls_tokens = sum(1 for key in token_dict if "cls" in key)
    spv_idx_subtract = spv_start_idx - 2 - max_cls_tokens
    #######################


    ### Define functions ###
    def run_inference(dataset_name,
                      params,
                      read_checkpoint,
                      obs_cols,
                      rerun_inference=False,
                      write_to_disk=True,
                      reuse_cache=True):
        adata_file_path = f'{folder_path}/adata_{read_checkpoint.split("-")[1].split(".")[0]}_{dataset_name}.h5ad'
        # The run folder's evaluations of other epochs under this dataset
        # name must have used the same training-gene restriction (e.g. not
        # all genes before a list was added to the run folder)
        eval_genes.check_run_outputs(folder_path, dataset_name,
                                     read_checkpoint.split("-")[1].split(".")[0])
        # Load inference results if they exist (computed with the same
        # training-gene restriction), unless they were computed from another
        # tokenized dataset or checkpoint than this evaluation's (the inputs
        # recorded in their uns; results cached before they were recorded
        # are reused, as before), or reuse_cache is False (--include_xhs1022
        # of other tokenized data than the run's training data)
        checkpoint = checkpoint_identity(f'{folder_path}/{read_checkpoint}')
        adata = None
        if os.path.exists(adata_file_path) and not rerun_inference:
            if not reuse_cache:
                logger.info(f'{adata_file_path} is not reused: this '
                            'evaluation reads other tokenized data than the '
                            "run's training data.")
            else:
                cached = sc.read_h5ad(adata_file_path)
                problem = cached_inputs_problem(
                    cached.uns, params['data']['tokenized_data_folder_path'],
                    checkpoint)
                if problem is None:
                    eval_genes.check_cache(cached, adata_file_path)
                    adata = cached
                else:
                    logger.warning(f'{adata_file_path} is recomputed: it was '
                                   f'{problem}.')
                del cached
        if adata is None:
            # Load data: the rows of the test batches, from the dataset's
            # precomputed evaluation split and lengths list when they exist
            # for this corpus and layout (--eval_files), else from the cell
            # ids of every corpus row
            test_set = {}
            test_dataset = prepare_eval_dataset(prepare_dataset,
                                                params,
                                                args.eval_files,
                                                args.eval_files_folder_path or None,
                                                logger,
                                                dataset_name,
                                                record=test_set)
            # No test row: the run's tokenized data do not hold these
            # batches (e.g. a mini-corpus run of a corpus ablation campaign
            # with --include_xhs1022); stop before the model is loaded
            if len(test_dataset) == 0:
                raise ValueError(
                    f"{dataset_name}: no row of the test batches "
                    f"{params['data']['test_batch_ids'][:3]}... is in "
                    f"'{params['data']['tokenized_data_folder_path']}', the "
                    "run's training data. Only runs trained on data that hold "
                    "these batches (the corpus) can be scored on them.")

            # Run model inference
            t_infer = time.time()
            adata = infer(params,
                          test_dataset,
                          load_folder_path=folder_path,
                          dataset_ids=list(set([batch_id.split('_')[0] for batch_id in params['data']['test_batch_ids']])),
                          obs_cols=obs_cols,
                          agg_type='avg',
                          masked_tokens=None,
                          agg_excluded_genes=None,
                          cell_gene_ids=[],
                          neighborhood_gene_ids=[],
                          # The genes it is given (the run's training-gene
                          # list by default; nothing for an older TERRA)
                          **eval_genes.infer_kwargs())
            # The inputs of the result, for a later reuse of its cache
            adata.uns.update(cache_inputs(
                params['data']['tokenized_data_folder_path'], checkpoint))
            # Record of the test set: the path taken, the selected cells, the
            # training genes and the time of the selection and of infer()
            # (which includes the cell dataset's lengths)
            test_set.update(read_checkpoint=read_checkpoint,
                            seconds_inference=round(time.time() - t_infer, 1),
                            training_genes=eval_genes.record(adata))
            write_json(f'{folder_path}/{read_checkpoint.split("-")[1].split(".")[0]}_{dataset_name}_test_set.json',
                       test_set)
            logger.info(f"[timing] {dataset_name}: test set of {test_set['n_cells']:,} cells "
                        f"({test_set['path']}) in {test_set['seconds_selection']:.0f} s, "
                        f"infer() in {test_set['seconds_inference']:.0f} s")

        # Extract batch from cell ID
        adata.obs["batch"] = [cell_id.split('_')[1].replace('batch', '') for cell_id in adata.obs.index.tolist()]
        
        # Remove missing ground truth
        for obs_col in obs_cols:
            adata = adata[~adata.obs[obs_col].isna()]

        if write_to_disk:
            # Save adata
            adata.write(adata_file_path)
            # The genes the training-gene list left out, next to it
            eval_genes.write_excluded_genes(adata, adata_file_path)

        return adata

    def compute_embedding_similarity(adata,
                                    dataset_name,
                                    read_checkpoint,
                                    emb_keys=['cell', 'neighborhood'],
                                    label='niche_type',
                                    write_to_disk=True):
        for emb_key in emb_keys:
            similarity_stats = compute_similarity_stats(
                adata,
                n_samples=None,
                type_key=label,
                embedding_key=f'{emb_key}_emb_layer_{layer}')

            avg_cos_sim = np.mean(similarity_stats["Mean Similarity"])
        
            cosine_df = pd.DataFrame({
                'metric': [f'avg_{label}_cos_sim'],
                'value': [avg_cos_sim]
            })
            print(f'Average {label} cosine similarity is {avg_cos_sim}.')
            cosine_df.to_csv(f'{folder_path}/{read_checkpoint.split("-")[1].split(".")[0]}_{dataset_name}_avg_{label}_cos_sim.csv',
                            index=False)
            
            plot_similarity_heatmaps(
                similarity_stats,
                save_file_path=f'{folder_path}/figures/{read_checkpoint.split("-")[1].split(".")[0]}_{dataset_name}_{emb_key}_emb_{label}_cos_sim.svg')

    def compute_neighborhood_umap(adata,
                                  dataset_name,
                                  read_checkpoint,
                                  write_to_disk=True):
        if 'neighborhood_connectivities' not in adata.obsp.keys():
            # Compute UMAP representation for (aggregated) neighborhood gene embeddings
            sc.pp.neighbors(adata,
                            n_neighbors=15,
                            use_rep=f'neighborhood_emb_layer_{layer}',
                            key_added='neighborhood')
        if 'neighborhood_umap' not in adata.obsm.keys():
            sc.tl.umap(adata,
                    neighbors_key='neighborhood',
                    key_added='neighborhood_umap')
        
            if write_to_disk:
                # Save adata
                adata.write(f'{folder_path}/adata_{read_checkpoint.split("-")[1].split(".")[0]}_{dataset_name}.h5ad')
        
        if 'cell_connectivities' not in adata.obsp.keys():
            # Compute UMAP representation for (aggregated) cell gene embeddings
            sc.pp.neighbors(adata,
                            n_neighbors=15,
                            use_rep=f'cell_emb_layer_{layer}',
                            key_added='cell')
        if 'cell_umap' not in adata.obsm.keys():
            sc.tl.umap(adata,
                    neighbors_key='cell',
                    key_added='cell_umap')

            if write_to_disk:
                # Save adata
                adata.write(f'{folder_path}/adata_{read_checkpoint.split("-")[1].split(".")[0]}_{dataset_name}.h5ad')

        return adata

    def compute_latent_clusters(adata,
                                dataset_name,
                                read_checkpoint,
                                emb_keys=['cell', 'neighborhood'],
                                obs_col='niche_type',
                                latent_leiden_resolution_cell=1.0,
                                latent_leiden_resolution_neighborhood=0.4,
                                write_to_disk=True):
        for emb_key in emb_keys:
            if emb_key == 'cell':
                latent_leiden_resolution = latent_leiden_resolution_cell
            elif emb_key == 'neighborhood':
                latent_leiden_resolution = latent_leiden_resolution_neighborhood
            adata.obsm['X_umap'] = adata.obsm[f'{emb_key}_umap']
            # Cluster the embedding (--clustering): k-means into as many
            # clusters as there are labels among the cells (default), or
            # Leiden clusterings of its neighbors graph until their number
            # matches the labels, at most --leiden_max_iterations of them
            latent_cluster_key, clustering = cluster_embedding(
                adata,
                emb_key,
                use_rep=f'{emb_key}_emb_layer_{layer}',
                obs_col=obs_col,
                method=args.clustering,
                leiden_resolution=latent_leiden_resolution,
                leiden_max_iterations=args.leiden_max_iterations,
                kmeans_n_init=args.kmeans_n_init,
                kmeans_random_state=args.kmeans_random_state,
                kmeans_threads=args.kmeans_threads)
            write_json(f'{folder_path}/{read_checkpoint.split("-")[1].split(".")[0]}_{dataset_name}_{clustering_record_name(emb_key, args.clustering)}.json',
                       dict(clustering, dataset=dataset_name, read_checkpoint=read_checkpoint))

            # Compute metrics and store to disk
            labels = adata.obs[obs_col]
            labels_pred = adata.obs[latent_cluster_key]
            nmi = normalized_mutual_info_score(labels, labels_pred, average_method="arithmetic")
            ari = adjusted_rand_score(labels, labels_pred)
            print(f'NMI is {nmi}. ARI is {ari}.')
            metrics_df = pd.DataFrame({
                'metric': ['NMI', 'ARI'],
                'value': [nmi, ari]
            })
            metrics_df.to_csv(f'{folder_path}/{read_checkpoint.split("-")[1].split(".")[0]}_{dataset_name}_{latent_cluster_key}_metrics.csv',
                            index=False)
            
            # Plot UMAPs
            os.makedirs(f'{folder_path}/figures', exist_ok=True)
            labels = ['batch', obs_col, latent_cluster_key]
            # Plot (aggregated) neighborhood gene embeddings, colored by labels
            for label in labels:
                if len(np.unique(adata.obs[label])) > 1:
                    sc.pl.umap(adata,
                            neighbors_key=emb_key,
                            title=(emb_key + "_emb_" + label if emb_key not in label else label),
                            color=label,
                            palette=(custom_palette if label == latent_cluster_key else None),
                            show=False)
                    plt.savefig(f'{folder_path}/figures/{read_checkpoint.split("-")[1].split(".")[0]}_{dataset_name}{"_" + emb_key + "_emb" if emb_key not in label else ""}_{label}_umap.svg',
                                dpi=300,
                                bbox_inches='tight')
            
            # Plot niches in tissue
            batch_ids = adata.obs['batch'].unique().tolist()
            for i, batch_id in enumerate(batch_ids):
                adata_batch = adata[adata.obs['batch'] == batch_id]
                sc.pl.spatial(adata_batch,
                            color=latent_cluster_key,
                            palette=custom_palette,
                            spot_size=spot_sizes[i],
                            save=f'{read_checkpoint.split("-")[1].split(".")[0]}_{dataset_name}_{latent_cluster_key}_batch_{batch_id}.svg')
                os.rename(f'{folder_path}/figures/show{read_checkpoint.split("-")[1].split(".")[0]}_{dataset_name}_{latent_cluster_key}_batch_{batch_id}.svg',
                        f'{folder_path}/figures/{read_checkpoint.split("-")[1].split(".")[0]}_{dataset_name}_{latent_cluster_key}_batch_{batch_id}.svg'.replace("show", ""))
        
            if write_to_disk:
                # Save adata
                adata.write(f'{folder_path}/adata_{read_checkpoint.split("-")[1].split(".")[0]}_{dataset_name}.h5ad')
        
        return adata


    print(f'Load timestamp: {args.load_timestamp}.')
    print(f'Read checkpoint: {args.read_checkpoint}.')


    ### Run inference for xhs49-1b_1p ###
    if args.include_xhs49:
        # Set test batch IDs
        params['data']['precomputed_split'] = False
        params['data']['test_batch_ids'] = [
            '49_batch0']
        params['data']['val_batch_ids'] = None
        if 'precomputed_epoch_n_nonzero_tokens' in params['data'].keys():
            del(params['data']['precomputed_epoch_n_nonzero_tokens'])
        if 'precomputed_epoch_splits' in params['data'].keys():
            del(params['data']['precomputed_epoch_splits'])

        # Set dataset params
        dataset_name = 'xhs49-1b_1p' + dataset_name_suffix
        niche_key = 'niche_name'
        latent_leiden_resolution_cell = 1.0
        latent_leiden_resolution_neighborhood = 0.4
        spot_sizes = [20] * len(params['data']['test_batch_ids'])

        # Run model inference
        adata = run_inference(dataset_name,
                              params,
                              args.read_checkpoint,
                              obs_cols=[niche_key],
                              write_to_disk=True)

        # Plot embedding similiarity stats
        compute_embedding_similarity(adata,
                                     dataset_name,
                                     args.read_checkpoint,
                                     emb_keys=['neighborhood'],
                                     label=niche_key,
                                     write_to_disk=True)

        # Identify niches & cell types
        adata = compute_neighborhood_umap(adata,
                                          dataset_name,
                                          args.read_checkpoint,
                                          write_to_disk=True)

        adata = compute_latent_clusters(adata,
                                        dataset_name,
                                        args.read_checkpoint,
                                        emb_keys=['neighborhood'],
                                        obs_col=niche_key,
                                        latent_leiden_resolution_cell=latent_leiden_resolution_cell,
                                        latent_leiden_resolution_neighborhood=latent_leiden_resolution_neighborhood,
                                        write_to_disk=True)
    #####################################


    ### Run inference for xhs1000-39b_1p ###
    if args.include_xhs1000:
        # Set test batch IDs
        params['data']['precomputed_split'] = False
        params['data']['test_batch_ids'] = [
            '1000_batch11',
            '1000_batch19',
            '1000_batch32']
        params['data']['val_batch_ids'] = None
        if 'precomputed_epoch_n_nonzero_tokens' in params['data'].keys():
            del(params['data']['precomputed_epoch_n_nonzero_tokens'])
        if 'precomputed_epoch_splits' in params['data'].keys():
            del(params['data']['precomputed_epoch_splits'])

        # Set dataset params
        dataset_name = 'xhs1000-39b_1p' + dataset_name_suffix
        niche_key = 'niche_type'
        batch_key = 'sample'
        latent_leiden_resolution_cell = 1.0
        latent_leiden_resolution_neighborhood = 0.4
        spot_sizes = [20] * len(params['data']['test_batch_ids'])

        # Run model inference
        adata = run_inference(dataset_name,
                              params,
                              args.read_checkpoint,
                              obs_cols=[niche_key],
                              write_to_disk=True)
                            
        # Plot embedding similarity stats
        compute_embedding_similarity(adata,
                                     dataset_name,
                                     args.read_checkpoint,    
                                     emb_keys=['neighborhood'],
                                     label=niche_key,
                                     write_to_disk=True)

        # Identify niches & cell types
        adata = compute_neighborhood_umap(adata,
                                          dataset_name,
                                          args.read_checkpoint,
                                          write_to_disk=True)

        adata = compute_latent_clusters(adata,
                                        dataset_name,
                                        args.read_checkpoint,
                                        emb_keys=['neighborhood'],
                                        obs_col=niche_key,
                                        latent_leiden_resolution_cell=latent_leiden_resolution_cell,
                                        latent_leiden_resolution_neighborhood=latent_leiden_resolution_neighborhood,
                                        write_to_disk=True)
    ########################################


    ### Run inference for xhk1007-41b_1p ###
    if args.include_xhk1007:
        # Set test batch IDs
        params['data']['precomputed_split'] = False
        params['data']['test_batch_ids'] = [
            '1007_batch1',
            '1007_batch14'
        ]
        params['data']['val_batch_ids'] = None
        if 'precomputed_epoch_n_nonzero_tokens' in params['data'].keys():
            del(params['data']['precomputed_epoch_n_nonzero_tokens'])
        if 'precomputed_epoch_splits' in params['data'].keys():
            del(params['data']['precomputed_epoch_splits'])

        # Set dataset params
        dataset_name = 'xhk1007-41b_1p' + dataset_name_suffix
        cell_type_key = 'level_1_cell_type'
        batch_key = 'batch'
        latent_leiden_resolution_cell = 0.75
        latent_leiden_resolution_neighborhood = 0.2
        spot_sizes = [30] * len(params['data']['test_batch_ids'])

        # Run model inference
        adata = run_inference(dataset_name,
                              params,
                              args.read_checkpoint,
                              obs_cols=[cell_type_key],
                              write_to_disk=True)

        # Plot embedding similarity stats
        compute_embedding_similarity(adata,
                                     dataset_name,
                                     args.read_checkpoint,
                                     emb_keys=['cell'],
                                     label=cell_type_key,
                                     write_to_disk=True)

        # Identify niches & cell types
        adata = compute_neighborhood_umap(adata,
                                          dataset_name,
                                          args.read_checkpoint,
                                          write_to_disk=True)

        adata = compute_latent_clusters(adata,
                                        dataset_name,
                                        args.read_checkpoint,
                                        emb_keys=['cell'],
                                        obs_col=cell_type_key,
                                        latent_leiden_resolution_cell=latent_leiden_resolution_cell,
                                        latent_leiden_resolution_neighborhood=latent_leiden_resolution_neighborhood,
                                        write_to_disk=True)  
    ########################################


    ### Run inference for xhb1002-75b_3p ###
    if args.include_xhb1002:
        # Set test batch IDs
        params['data']['precomputed_split'] = False
        params['data']['test_batch_ids'] = [
            '1002_batch3',
            '1002_batch15',
            '1002_batch27']
        params['data']['val_batch_ids'] = None
        if 'precomputed_epoch_n_nonzero_tokens' in params['data'].keys():
            del(params['data']['precomputed_epoch_n_nonzero_tokens'])
        if 'precomputed_epoch_splits' in params['data'].keys():
            del(params['data']['precomputed_epoch_splits'])

        # Set dataset params
        dataset_name = 'xhb1002-75b_3p' + dataset_name_suffix
        cell_type_key = 'leiden_log1pnorm_res-1'
        batch_key = 'batch'
        latent_leiden_resolution_cell = 1.0
        latent_leiden_resolution_neighborhood = 0.4
        spot_sizes = [30] * len(params['data']['test_batch_ids'])

        # Run model inference
        adata = run_inference(dataset_name,
                              params,
                              args.read_checkpoint,
                              obs_cols=[cell_type_key],
                              write_to_disk=True)

        # Plot embedding similarity stats
        compute_embedding_similarity(adata,
                                     dataset_name,
                                     args.read_checkpoint,
                                     emb_keys=['cell'],
                                     label=cell_type_key,
                                     write_to_disk=True)

        # Identify niches & cell types
        adata = compute_neighborhood_umap(adata,
                                          dataset_name,
                                          args.read_checkpoint,
                                          write_to_disk=True)

        adata = compute_latent_clusters(adata,
                                        dataset_name,
                                        args.read_checkpoint,
                                        emb_keys=['cell'],
                                        obs_col=cell_type_key,
                                        latent_leiden_resolution_cell=latent_leiden_resolution_cell,
                                        latent_leiden_resolution_neighborhood=latent_leiden_resolution_neighborhood,
                                        write_to_disk=True)

    ########################################


    ### Run inference for chl59-8b_1p ###
    if args.include_chl59:
        # Set test batch IDs
        params['data']['precomputed_split'] = False
        params['data']['test_batch_ids'] = [
            '59_batch0',
            #'59_batch3', # unannotated
            '59_batch6',
            '59_batch7',
            #'59_batch2', # unannotated
            '59_batch4',
            '59_batch1',
            '59_batch5']
        params['data']['val_batch_ids'] = None
        if 'precomputed_epoch_n_nonzero_tokens' in params['data'].keys():
            del(params['data']['precomputed_epoch_n_nonzero_tokens'])
        if 'precomputed_epoch_splits' in params['data'].keys():
            del(params['data']['precomputed_epoch_splits'])

        # Set dataset params
        dataset_name = 'chl59-8b_1p' + dataset_name_suffix
        niche_key = 'niche'
        batch_key = 'batch'
        latent_leiden_resolution_cell = 1.0
        latent_leiden_resolution_neighborhood = 0.6
        spot_sizes = [80] * len(params['data']['test_batch_ids'])

        # Run model inference
        adata = run_inference(dataset_name,
                              params,
                              args.read_checkpoint,
                              obs_cols=[niche_key],
                              write_to_disk=True)

        # Plot embedding similarity stats
        compute_embedding_similarity(adata,
                                     dataset_name,
                                     args.read_checkpoint,
                                     emb_keys=['neighborhood'],
                                     label=niche_key,
                                     write_to_disk=True)

        # Identify niches & cell types
        adata = compute_neighborhood_umap(adata,
                                          dataset_name,
                                          args.read_checkpoint,
                                          write_to_disk=True)

        adata = compute_latent_clusters(adata,
                                        dataset_name,
                                        args.read_checkpoint,
                                        emb_keys=['neighborhood'],
                                        obs_col=niche_key,
                                        latent_leiden_resolution_cell=latent_leiden_resolution_cell,
                                        latent_leiden_resolution_neighborhood=latent_leiden_resolution_neighborhood,
                                        write_to_disk=True)
    #####################################


    ### Run inference for chr78-11b_1p ###
    if args.include_chr78:
        # Set test batch IDs
        params['data']['precomputed_split'] = False
        params['data']['test_batch_ids'] = [
            '78_batch3',
            '78_batch10',
            '78_batch1',
            '78_batch0',
            '78_batch2',
            '78_batch6',
            '78_batch7',
            '78_batch9',
            '78_batch8',
            '78_batch4',
            '78_batch5']
        params['data']['val_batch_ids'] = None
        if 'precomputed_epoch_n_nonzero_tokens' in params['data'].keys():
            del(params['data']['precomputed_epoch_n_nonzero_tokens'])
        if 'precomputed_epoch_splits' in params['data'].keys():
            del(params['data']['precomputed_epoch_splits'])

        # Set dataset params
        dataset_name = 'chr78-11b_1p' + dataset_name_suffix
        niche_key = 'broad_anatomy'
        batch_key = 'batch'
        latent_leiden_resolution_cell = 1.0
        latent_leiden_resolution_neighborhood = 0.4
        spot_sizes = [1920 * 0.093] * len(params['data']['test_batch_ids'])

        # Run model inference
        adata = run_inference(dataset_name,
                              params,
                              args.read_checkpoint,
                              obs_cols=[niche_key],
                              write_to_disk=True)

        # Plot embedding similarity stats
        compute_embedding_similarity(adata,
                                     dataset_name,
                                     args.read_checkpoint,
                                     emb_keys=['neighborhood'],
                                     label=niche_key,
                                     write_to_disk=True)

        # Identify niches & cell types
        adata = compute_neighborhood_umap(adata,
                                          dataset_name,
                                          args.read_checkpoint,
                                          write_to_disk=True)

        adata = compute_latent_clusters(adata,
                                        dataset_name,
                                        args.read_checkpoint,
                                        emb_keys=['neighborhood'],
                                        obs_col=niche_key,
                                        latent_leiden_resolution_cell=latent_leiden_resolution_cell,
                                        latent_leiden_resolution_neighborhood=latent_leiden_resolution_neighborhood,
                                        write_to_disk=True)
    ######################################

    ### Ablation evaluation set: xhs1022-55b_1p (not a benchmark dataset) ###
    if args.include_xhs1022:
        # Its 36 held-out sections with niche labels (eval_utils
        # XHS1022_GROUPS: psoriasis 0-19, eczema 22-37)
        params['data']['precomputed_split'] = False
        params['data']['test_batch_ids'] = list(XHS1022_BATCH_IDS)
        params['data']['val_batch_ids'] = None
        if 'precomputed_epoch_n_nonzero_tokens' in params['data'].keys():
            del(params['data']['precomputed_epoch_n_nonzero_tokens'])
        if 'precomputed_epoch_splits' in params['data'].keys():
            del(params['data']['precomputed_epoch_splits'])

        # Set dataset params
        dataset_name = XHS1022_DATASET_NAME + dataset_name_suffix
        niche_key = XHS1022_NICHE_KEY
        epoch_tag = args.read_checkpoint.split("-")[1].split(".")[0]

        # Another dataset than the run's training data (a mini-corpus run: the
        # sections tokenized with its tokenization, TOKENIZED_DATA): it must
        # be tokenized exactly as the training data, else stop (an --aws_run
        # rewrite of the training path is not another dataset)
        if evaluates_other_data:
            check_eval_tokenization(params['data'], logger,
                                    trained_tokenized_data_folder_path)
        # The cells' labels are read from the metadata folder after
        # inference: stop now if TERRA would find no file of xhs1022 there
        # (e.g. a mini-corpus run without RAW_DATA)
        check_raw_data_folder(
            params['data'].get('raw_data_folder_path'),
            sorted({batch_id.split('_')[0] for batch_id in params['data']['test_batch_ids']}),
            logger)

        # Run model inference. Only the scores follow: no UMAPs, cosine
        # similarities or plots for 565,132 cells, and the adata (about
        # 3.5 GB) is written only with --cache_adata
        adata = run_inference(dataset_name,
                              params,
                              args.read_checkpoint,
                              obs_cols=[niche_key],
                              write_to_disk=args.cache_adata,
                              # Not a cached result for other tokenized data
                              reuse_cache=not evaluates_other_data)

        # The clustering of the benchmark datasets (--clustering) of the
        # neighborhood embedding against the niches, and the benchmarks'
        # Leiden k-grid protocol (--leiden_k_grid): all cells, then each
        # disease on its own
        k_grid = tuple(int(k) for k in args.leiden_k_grid.split(',') if k.strip())
        scores = score_niches(adata,
                              'neighborhood',
                              use_rep=f'neighborhood_emb_layer_{layer}',
                              obs_col=niche_key,
                              method=args.clustering,
                              groups=XHS1022_GROUPS,
                              k_grid=k_grid,
                              leiden_resolution=0.4,
                              leiden_max_iterations=args.leiden_max_iterations,
                              kmeans_n_init=args.kmeans_n_init,
                              kmeans_random_state=args.kmeans_random_state,
                              kmeans_threads=args.kmeans_threads,
                              k_grid_kwargs={'n_jobs': args.leiden_k_grid_jobs})
        for score in scores:
            scope_name = (dataset_name if score['scope'] == 'all'
                          else f"{dataset_name}_{score['scope']}")
            write_json(f'{folder_path}/{epoch_tag}_{scope_name}_{clustering_record_name("neighborhood", args.clustering)}.json',
                       dict(score['clustering'], dataset=scope_name, read_checkpoint=args.read_checkpoint))
            pd.DataFrame({'metric': ['NMI', 'ARI'],
                          'value': [score['NMI'], score['ARI']]}).to_csv(
                f"{folder_path}/{epoch_tag}_{scope_name}_{score['cluster_key']}_metrics.csv",
                index=False)
            print(f"{scope_name}: {score['n_cells']:,} cells, {score['n_labels']} niche labels, "
                  f"{score['cluster_key']}: NMI {score['NMI']:.4f}, ARI {score['ARI']:.4f}")
            if 'leiden_k_grid' in score:
                grid_record = score['leiden_k_grid']
                grid_rows = [{'k': entry['k'], 'resolution': entry['resolution'],
                              'NMI': entry['NMI'], 'ARI': entry['ARI']} for entry in grid_record['per_k']]
                grid_rows.append({'k': 'mean', 'resolution': None,
                                  'NMI': grid_record['NMI_mean'], 'ARI': grid_record['ARI_mean']})
                pd.DataFrame(grid_rows).to_csv(
                    f'{folder_path}/{epoch_tag}_{scope_name}_neighborhood_emb_leiden_kgrid_metrics.csv',
                    index=False)
                unmatched = [entry['k'] for entry in grid_record['per_k'] if entry['resolution'] is None]
                print(f"{scope_name}: Leiden k-grid {grid_record['k_grid']} in {grid_record['n_calls']} calls "
                      f"({grid_record['seconds']:.0f} s): mean NMI {grid_record['NMI_mean']}, mean ARI "
                      f"{grid_record['ARI_mean']} over {grid_record['n_matched']} k"
                      + (f'; no resolution gives exactly k = {unmatched}' if unmatched else ''))
        # Written last: the scores of every scope (summarize_xhs1022_ablation.py),
        # per clustering method; with the checkpoint file the link resolved to
        # and the metatoken setting (infer() pads metatokens: out of the
        # training distribution for runs trained with special_token_pad_ratio 0)
        # (path, bytes, mtime: eval_utils.checkpoint_identity, which
        # submit_xhs1022_ablation_eval.py and summarize_xhs1022_ablation.py
        # compare with the run's last checkpoint)
        write_json(f'{folder_path}/{epoch_tag}_{dataset_name}_niche_scores_{args.clustering}.json',
                   dict(dataset=dataset_name,
                        read_checkpoint=args.read_checkpoint,
                        checkpoint=checkpoint_identity(f'{folder_path}/{args.read_checkpoint}'),
                        label=niche_key,
                        emb_key='neighborhood',
                        layer=layer,
                        clustering=args.clustering,
                        metatokens=dict(special_tokens=params['meta'].get('special_tokens'),
                                        special_token_pad_ratio=params.get('mask', {}).get('special_token_pad_ratio'),
                                        padded_at_inference=True),
                        groups={name: list(batches) for name, batches in XHS1022_GROUPS.items()},
                        # The tokenized dataset the cells were read from (the
                        # run's training data, or the sections tokenized with
                        # its tokenization) and the metadata folder
                        data=dict(tokenized_data_folder_path=params['data']['tokenized_data_folder_path'],
                                  trained_tokenized_data_folder_path=trained_tokenized_data_folder_path,
                                  raw_data_folder_path=params['data'].get('raw_data_folder_path')),
                        scores=[{key: value for key, value in score.items() if key != 'clustering'}
                                for score in scores]))
    ######################################


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Processing command line arguments...')
    parser.add_argument('--load_timestamp',
                        type=str,
                        default='28092025_173911_891',
                        help='Model load timestamp.')
    parser.add_argument('--read_checkpoint',
                        type=str,
                        default='terra-ep3.pth.tar',
                        help='Model read checkpoint.')
    parser.add_argument("--aws_run",
                        action=argparse.BooleanOptionalAction,
                        default=True,
                        help='Flag whether the model was trained on AWS.')    
    parser.add_argument('--cohort_name',
                        type=str,
                        default='hst_corpus_110m',
                        help='Name of data cohort.')
    parser.add_argument('--artifacts_folder_path',
                        type=str,
                        default='/nfs/team361/sb75/terra-reproducibility/artifacts',
                        help='Folder of the runs: the run folder is <this>/<cohort_name>/<load_timestamp> '
                             '(params.yaml and checkpoints are read there, outputs written there).')
    parser.add_argument('--datasets_path',
                        type=str,
                        default='/lustre/scratch126/cellgen/lotfollahi/DATASETS',
                        help='Path to the DATASETS folder.')
    parser.add_argument("--include_xhs49",
                        action=argparse.BooleanOptionalAction,
                        default=False,
                        help='Flag whether to run inference on xhs49.')
    parser.add_argument("--include_xhs1000",
                        action=argparse.BooleanOptionalAction,
                        default=False,
                        help='Flag whether to run inference on xhs1000.')
    parser.add_argument("--include_xhk1007",
                        action=argparse.BooleanOptionalAction,
                        default=False,
                        help='Flag whether to run inference on xhk1007.')
    parser.add_argument("--include_xhb1002",
                        action=argparse.BooleanOptionalAction,
                        default=False,
                        help='Flag whether to run inference on xhb1002.') 
    parser.add_argument("--include_chl59",
                        action=argparse.BooleanOptionalAction,
                        default=False,
                        help='Flag whether to run inference on chl59.') 
    parser.add_argument("--include_chr78",
                        action=argparse.BooleanOptionalAction,
                        default=False,
                        help='Flag whether to run inference on chr78.')
    parser.add_argument("--include_xhs1022",
                        action=argparse.BooleanOptionalAction,
                        default=False,
                        help='Ablation evaluation set, not a benchmark: the 36 held-out sections of xhs1022 '
                             'with niche labels (psoriasis 0-19, eczema 22-37; eval_utils.XHS1022_GROUPS). '
                             'Scores (NMI, ARI of --clustering against niche_type) for all cells and per '
                             'disease; no UMAPs, similarities or plots. The rows are read from the run\'s '
                             'training data (runs trained on the corpus), or from another tokenized dataset '
                             'given with --overwrite_tokenized_data_folder_path and its metadata folder with '
                             '--overwrite_raw_data_folder_path (the mini-corpus rows of a corpus ablation '
                             'campaign: submit_xhs1022_ablation_eval.py), which is checked against the training '
                             'data before inference (eval_utils.check_eval_tokenization).')
    parser.add_argument('--leiden_k_grid',
                        type=str,
                        default='3,5,10,15,20',
                        help='--include_xhs1022 also scores the benchmarks\' Leiden protocol: for each k, the '
                             'lowest resolution 0.01, 0.02, ... giving exactly k clusters (15-NN graph of the '
                             'neighborhood embedding, scanpy\'s leiden defaults), NMI and ARI per k and their '
                             'mean. Comma-separated k; empty to skip.')
    parser.add_argument('--leiden_k_grid_jobs',
                        type=int,
                        default=10,
                        help='Worker processes of the Leiden k-grid scan (--leiden_k_grid): this many '
                             'resolutions at a time, with the same clusterings and scores as one at a time '
                             '(eval_utils.leiden_k_grid); 1 scans in the job\'s process.')
    parser.add_argument("--cache_adata",
                        action=argparse.BooleanOptionalAction,
                        default=False,
                        help='Write the inference adata of --include_xhs1022 to the run folder (about '
                             '3.5 GB per run; the benchmark datasets always write theirs).')
    parser.add_argument('--batch_size',
                        type=int,
                        default=128,
                        help='Batch size.')
    parser.add_argument('--eval_files',
                        choices=['auto', 'require', 'off'],
                        default='auto',
                        help='Precomputed evaluation split and lengths list of each dataset '
                             '(analysis/data_preparation/save_eval_splits.lsf, once per corpus). '
                             'auto: use them when they exist for this corpus, these test batches '
                             'and the layout the model reads, else find the rows from the cell ids '
                             'of every corpus row (slow on the compact corpus without TERRA\'s '
                             'start-up speed-ups) with a warning; require: fail without them; '
                             'off: never use them. Both paths select the same cells.')
    parser.add_argument('--eval_files_folder_path',
                        type=str,
                        default='',
                        help='Folder of the evaluation files (default: <D>/tokenizer of a corpus '
                             '<D>/gold/cell-graph-tokenizer/<cohort>/<name>.dataset).')
    parser.add_argument('--clustering',
                        choices=['kmeans', 'leiden'],
                        default='kmeans',
                        help='Clustering scored against the labels (NMI, ARI). kmeans: '
                             'scikit-learn KMeans of the embedding (the representation the '
                             'neighbors graph is built from) into as many clusters as there are '
                             'distinct labels among the evaluated cells; clusters '
                             '<emb>_emb_kmeans_k<k>. leiden: the former Leiden resolution search '
                             'on the neighbors graph until the number of clusters matches the '
                             'number of label categories, capped by --leiden_max_iterations; '
                             'clusters <emb>_emb_leiden_res<resolution>, as before. A JSON record '
                             'of the clustering is written next to the metrics.')
    parser.add_argument('--kmeans_n_init',
                        type=int,
                        default=10,
                        help='k-means initializations (k-means++); the best is kept.')
    parser.add_argument('--kmeans_random_state',
                        type=int,
                        default=0,
                        help='k-means random state (seed).')
    parser.add_argument('--kmeans_threads',
                        type=int,
                        default=2,
                        help='OpenMP threads of k-means. With 1 or 2, reruns give the same '
                             'clusters and metrics; with more (faster, with a warning) they can '
                             'differ slightly, as scikit-learn adds the threads\' partial sums '
                             'of the centres in the order the threads finish.')
    parser.add_argument('--leiden_max_iterations',
                        type=int,
                        default=50,
                        help='Leiden calls of the resolution search (--clustering leiden). A '
                             'search that matches within them is unchanged; otherwise the tried '
                             'resolution whose number of clusters is closest to the number of '
                             'labels (the earliest on a tie) is scored, with a warning.')
    parser.add_argument('--training_genes',
                        type=str,
                        default='auto',
                        help="Genes the model is given: 'auto' (default) the run folder's "
                             'training_genes.json (runs trained with a training-gene list, or '
                             'with a list added by make_training_gene_list.py; runs without one '
                             "use all genes), 'none' all genes, or the path of a list file (e.g. "
                             "for a released model). infer() leaves the other genes out of the "
                             'rows of the test set; the genes it left out are written next to the '
                             "h5ad (<h5ad stem>_excluded_genes.tsv). A choice other than the run's "
                             "default adds '_allgenes' or '_traingenes<sha>' to the output names.")
    parser.add_argument('--overwrite_raw_data_folder_path',
                        type=str,
                        default='',
                        help='Folder of the silver files the evaluated cells\' metadata (labels, coordinates) are '
                             'read from, if not the run\'s data.raw_data_folder_path: with a tokenized dataset of '
                             'another dataset, e.g. the xhs1022 links of a mini-corpus run (submit_xhs1022_ablation_eval.py).')
    parser.add_argument('--overwrite_tokenized_data_folder_path',
                        type=str,
                        default='/lustre/scratch126/cellgen/lotfollahi/DATASETS/gold/cell-graph-tokenizer/hst_corpus_110m/hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_10.dataset',
                        help='Path to the tokenized data folder if different than model config.')
    args = parser.parse_args()
    if args.leiden_max_iterations < 1:
        parser.error('--leiden_max_iterations must be at least 1.')
    if args.leiden_k_grid_jobs < 1:
        parser.error('--leiden_k_grid_jobs must be at least 1.')
    if args.kmeans_n_init < 1:
        parser.error('--kmeans_n_init must be at least 1.')
    if args.kmeans_threads < 1:
        parser.error('--kmeans_threads must be at least 1.')
    
    main(args)