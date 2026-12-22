# terra-reproducibility

## Datasets

List of datasets: https://docs.google.com/spreadsheets/d/1bfdBZ1MZEVKz2-4Ge89zwe5jVT4qnXAndStmXmJehTo/edit?gid=1836124407#gid=1836124407

`/lustre/scratch126/cellgen/team361/DATASETS/` houses all the data across experiments. An experiment is defined as a collection of anndata objects that may be from the same or different datasets, species, tissues, gene panels, and batches. 
- `silver` -- contains preprocessed AnnData files
- `gold` -- contains tokenized datasets
- `tokenizer` -- contains intermediate tokenizer files such as token dictionaries

### Preparing Semi-Real Experiment data comprising of Multiple Gene Panels:
For each batch of AnnData in the input directory, this script creates `n_gene_panels` new batches of AnnData, one per new gene panel. The new gene panels are created by randomly selecting genes from the original gene list according to the following procedure:
1. A fixed number of genes are shared between all gene panels.
2. The remaining genes are divided into `n_gene_panels` subsets according to the `subset_ratios` parameter.
3. The shared genes and the genes in each subset are concatenated to form the gene panels.

Usage:
```
python analysis/data_simulation/create_semi-synthetic-data_multiple-gene-panels.py --config_file [CONFIG-FILE]
```
To create `mmb0-300k-2b_2p` from `mmb0-300k-2b_1p`, use `config/multiple-gene-panels/multiple-gene-panels_mmb0-300k-2b_1p_to_mmb0-300k-2b_2p.yaml`
- `mmb0-300k-2b_1p` -- Merfish Mouse Brain | Batches 217, 218 | 1 gene panel
- `mmb0-300k-2b_2p` -- Merfish Mouse Brain | Batches 217, 218 | 2 gene panel (semi-real)


### Preparing Semi-Real Experiment data comprising of Multiple Assays with Shared Genes:
"""
For each batch of AnnData in the input directory, this script creates a list of shared gene symbols across all batches. It then creates a new batch of AnnData for each batch in the input directory with only the shared genes. The new batches are saved in the output directory.

Usage:
```
python create_semi-synthetic-data_multiple-assays.py --config_file [CONFIG-FILE]
```

To create `mmb0-1b_smb1-1b_1p` from `mmb0-1b_smb1-1b_2p`, use `config/multiple-assays/multiple-assays_mmb0-1b_smb1-1b_2p_to_mmb0-1b_smb1-1b_1p.yaml`
- `mmb0-1b_smb1-1b_2p` -- Merfish Mouse Brain | Batch 82 | Starmap Plus Mouse CNS | Batch 15 | 2 gene panels
- `mmb0-1b_smb1-1b_1p` -- Merfish Mouse Brain | Batch 82 | Starmap Plus Mouse CNS | Batch 15 | 1 gene panels (semi-real, shared genes only)
Use `config/multiple-assays/mmb70-1b_smb71-1b_smb13-1b_3p_to_mmb70-1b_smb71-1b_smb13-1b_1p.yaml` for creating a shared gene panel from the following three datasets (CAST paper):
- `mmb70-1b` -- Merfish Mouse Brain | co1_slice37 in co1_sample13
- `smb71-1b` -- STARmap plus Mouse Brain | S1–S8, S64_1 and S64_2 from SCP1375
- `smb13-1b` -- Slide-seq Mouse Brain | Puck/Slice 42

## Tokenization

### CellNeighborhoodTokenizer:

Execute the following to create a Hugging Face dataset created using the Cell Neighborhood Tokenization from a preprocessed `anndata` object:
```
python analysis/tokenization/create_cell_tokenized_dataset.py --config_file [CONFIG-FILE] --override [OPTIONS]
```
Sample config file is available at `config/cell-neighborhood-tokenizer/cell-neighborhood-tokenizer_sss2-1b_1p`. The override flag allows you to override `overwrite` parameter which is set to `True` by default in the config files. The `overwrite` parameter controls whether a previously created token dictionary should be reused or if it should be recreated from scratch.

If you are on `farm22`, then the easier alternative is to simply use the wrapper script as follows:
```
./scripts/wrapper_create_cell_neighborhood_tokenized_dataset.sh [EXPERIMENT-NAME]
```
This will create an LSF job with the appropriate requirements and fetch the corresponding config file. Currently, the following experiment names are supported:
- `mmb0-100k-1b_1p` -- Merfish Mouse Brain | Batch 224 | 1 gene panel
- `mmb0-300k-2b_1p` -- Merfish Mouse Brain | Batches 217, 218 | 1 gene panel
- `mmb0-300k-2b_2p` -- Merfish Mouse Brain | Batches 217, 218 | 2 gene panel (semi-real)
- `mmb0-239b_1p` -- Merfish Mouse Brain | All Batches 1-239 | 1 gene panel
- `mmb0-1b_smb1-1b_1p` -- Merfish Mouse Brain | Batch 82 | Starmap Plus Mouse CNS | Batch 15 | 1 gene panels (semi-real, shared genes only)
- `mmb0-1b_smb1-1b_2p` -- Merfish Mouse Brain | Batch 82 | Starmap Plus Mouse CNS | Batch 15 | 2 gene panels
- `smb1-20b_1p` -- Starmap Plus Mouse CNS | Batches 1-20 | 1 gene panel
- `sss2-1b_1p` -- Simulated 10k | Batch 1 | 1 gene panel
- `sss3-1b_1p` -- Simulated 100k | Batch 1 | 1 gene panel
- `xhs1000-39b_1p` -- Xenium Human Skin | Batch 39 | 1 gene panel


### Adding A New Experiment:
To tokenize a new experiment, follow the steps below:
1. Choose an `[EXPERIMENT-NAME]` (e.g.`mmb0-8b_1p`)
2. Create a folder at the following location: `/lustre/scratch126/cellgen/team361/DATASETS/silver/[EXPERIMENT-NAME]`. Add the appropriate (harmonized) AnnData batch files.
3. Create a config file at the following location with this naming convention: `config/cell-neighborhood-tokenizer/cell-neighborhood-tokenizer_[EXPERIMENT-NAME].yaml`
4. Update the `experiment_name`, `experiment_description`, and potentially `num_shards`. Ideally, you shouldn't need to update any of the other parameters here if you just want to repeat the same tokenization pipeline on a new experiment.
5. Update `scripts/wrapper_create_cell_neighborhood_tokenized_dataset.sh` by adding the `RAM`, `TIME`, `CORES`, and `QUEUE` as LSF job parameters as a new case titled `[EXPERIMENT-NAME]`.


### CellGraphTokenizer:

Executing Cell Graph Tokenization from a preprocessed `anndata` object occurs in exactly the same way as the Cell Neighborhood Tokenization described above:
```
python analysis/tokenization/create_cell_tokenized_dataset.py --config_file [CONFIG-FILE] --override [OPTIONS]
```
The only difference is that the config files are stored in `config/cell-graph-tokenizer`.
The corresponding wrapper script is available at `scripts/wrapper_create_cell_graph_tokenized_dataset.sh`.


## Analysis

### Compute Cohort Statistics:
Execute the following to compute batchwise statistics of a collection of datasets comprising of one or more `anndata` objects:
```
python analysis/statistics/collect_cohort_statistics.py --cohort_name [COHORT_NAME]
```

`COHORT_NAME` can be any folder in the `silver` directory (e.g. `human_cohort1_50m`, `sss2-1b_1p`, etc.). The output will be stored in `analysis/statistics/results/[COHORT_NAME]_statistics.csv`. 
This can also be achieved by an LSF job using `./scripts/collect_cohort_statistics.sh [COHORT_NAME]`.


### Tokenization
Set tokenization configs for each dataset.
```
python analysis/tokenization/set_tokenization_config_params.py \
--cohort_dataset_names_file_path '/lustre/scratch126/cellgen/team361/sb75/terra-reproducibility/analysis/data_preparation/hst_corpus_70m/hst_corpus_70m_dataset_names.txt' \
--tokenizer "cell-graph-tokenizer" \
--model_input_size 1792 \
--rank_cell_norm_method None \
--rank_gene_norm_method None \
--rank_count_norm_method None \
--count_cell_norm_method None \
--count_gene_norm_method None \
--count_count_norm_method 'shifted_log' \
--include_zero_expr_genes \
--n_neighs 6
```

Run tokenizers
```
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh mhb14-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh mhc15-2b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh mhl16-2b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh mhl17-2b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh mhm18-2b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh mho19-4b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh mhp20-2b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh mhu21-3b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh mhh22-3b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb23-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb24-2b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb25-2b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb26-2b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb27-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhl28-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhl29-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhp30-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhs31-2b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhh32-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhln33-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhp34-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhp35-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhs36-2b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb37-3b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhc38-4b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhk39-2b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhl40-2b_2p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhl41-2b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb42-3b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xht43-2b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhsc44-6b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhc45-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhl46-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xho47-S1-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xho47-S2-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhp48-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xho50-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhc51-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhd52-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhl53-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xho54-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhc55-3b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh chb56-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh chl57-2b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh chl59-8b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh chp60-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh chc61-9b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhs62-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh mhl63-10b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh shp75-4b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb76-16b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh  chr78-11b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhk79-4b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh mhl80-8b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb81-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhl82-2b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh mhb83-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhc1001-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb1002-AT3-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb1002-AT4-3b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb1002-AT5-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb1002-AT6-1-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb1002-AT6-2-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb1002-AT6-3-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb1002-AT6-4-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb1002-AT9-6b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb1002-AT10-7b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb1002-AT12-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb1002-AT13-2b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb1002-AT14-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb1002-AT15-10b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb1002-AT16-15b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb1002-AT17-2b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb1002-AT18-2b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb1002-AT19-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb1002-AT20-2b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb1002-AT21-2b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb1002-AT23-9b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb1002-AT101-6b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhb1003-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhln1004-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhl1005-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhsc1006-2b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhk1007-CV1-41b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhk1007-CV2-41b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhk1007-CV3-41b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhk1007-CV4-41b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhk1007-CV5-41b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhk1007-CV6-41b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhk1007-CV7-41b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhk1007-CV8-41b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhk1007-CV9-41b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhe1008-1-20b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhe1008-2-20b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhe1008-3-20b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhe1008-4-20b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhe1008-5-20b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhe1008-6-20b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhe1008-7-20b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhe1008-8-20b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhe1008-9-20b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhe1008-10-20b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhs49-1b_1p
./analysis/tokenization/wrapper_create_cell_graph_tokenized_dataset.sh xhs1000-39b_1p
```

Check which datasets have been tokenized
```
for dir in */; do
  if ! find "$dir" -type d -name "*None_None_None_shifted_log_knn_6_1792_incl_zero_expr*" | grep -q .; then
    echo "$dir"
  fi
done
```

### Data Preparation
Split dataset
```
python analysis/data_preparation/split_dataset.py \
--tokenized_data_folder_path '/lustre/scratch126/cellgen/team361/DATASETS/gold/cell-graph-tokenizer/hst_corpus_70m/hst_corpus_70m_32_gene_corrected_read_depth_nonzero_mean_None_None_None_shifted_log_knn_6.dataset' \
--cohort_name "hst_corpus_70m"
```

Build the gene panel registry of a corpus (TERRA `data.gene_panel_registry_path`: the gene_panel metatoken keyed by the panel's genes instead of the number of genes; needs TERRA with `terra.tokenizers.gene_panels`, i.e. `origin/review/gene-panel-training-genes` until it is merged into `feat/compact-tokenized-data`). It reads the var and uns of the silver files (never `X`), writes `gene_panel_registry_<cohort>.json` with a report and two TSV files next to the token dictionary, and checks the tokenized corpus. `--dry_run` prints the report and writes nothing. On the farm, from `analysis/data_preparation` (the .lsf exports the TERRA commit `TERRA_REF` to node scratch, so the shared TERRA checkout is not switched; `OVERWRITE=1` and `OUTPUT=<file>` as in its header): `mkdir -p ../../logs/data_preparation/build_gene_panel_registry && TERRA_REF=origin/review/gene-panel-training-genes DRY_RUN=1 bsub < build_gene_panel_registry.lsf`. Run from a `git archive` export of a review branch, write its commit to `REPRO_COMMIT` at the export's top folder (`git rev-parse <ref> > <export>/REPRO_COMMIT`), so that the registry's provenance records the script's commit (exports have no .git). Tests: `analysis/checks/test_build_gene_panel_registry.py`.
```
python analysis/data_preparation/build_gene_panel_registry.py \
--cohort_name "hst_corpus_110m" \
--cohort_dataset_names_file_path 'analysis/data_preparation/hst_corpus_110m/hst_corpus_110m_dataset_names.txt' \
--data_directory_path '/lustre/scratch126/cellgen/lotfollahi/DATASETS/' \
--tokenized_data_folder_path '/lustre/scratch126/cellgen/lotfollahi/DATASETS/gold/cell-graph-tokenizer/hst_corpus_110m/hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_16_8704.dataset' \
--dry_run
```

Make the training-gene list of a run folder created before TERRA wrote one (TERRA `terra.tokenizers.training_genes`: the vocabulary genes expressed in >= 1 training cell, from the train-only norm factors and their `.json` record; inference then leaves the other genes out by default, and `test_model_checkpoint.py --training_genes auto` uses it). Without `--output` it prints the numbers and writes nothing; with `--output` into a run folder that holds earlier evaluations it warns (test_model_checkpoint.py then refuses to mix outputs with and without the list under one name). A run whose `params.yaml` records that train() could not derive a list (`unavailable`) or was told not to (`disabled`) is refused unless `--force`. Runs on a head node with a TERRA that has `terra.tokenizers.training_genes`: until the merge, an export of `origin/review/gene-panel-training-genes` first on `PYTHONPATH` (`git -C $TERRA_CHECKOUT archive origin/review/gene-panel-training-genes src | tar -x -C <dir>`, then `PYTHONPATH=<dir>/src python ...`), not a switch of the shared checkout.
```
python analysis/data_preparation/make_training_gene_list.py \
--params [RUN_FOLDER]/params.yaml \
--n_training_cells 96031937 \
--output [RUN_FOLDER]/training_genes.json
```

Save number of nonzero tokens
```
python analysis/data_preparation/save_dataset_n_nonzero_tokens.py \
--tokenized_data_folder_path '/lustre/scratch126/cellgen/team361/DATASETS/gold/cell-graph-tokenizer/hst_corpus_70m/hst_corpus_70m_32_gene_corrected_read_depth_nonzero_mean_None_None_None_shifted_log_knn_6.dataset' \
--cohort_name "hst_corpus_70m"
```

Screen the corpus sections before sampling (`analysis/data_preparation/screen_corpus_sections.py`): a read-only quality screen of the silver files that hst_corpus_110m was tokenized from (158 dataset folders, 636 files, 635 sections: `47_batch0` is two files), which writes the decisions file that `subsample_train_split.py --exclude_sections` reads. Nothing is deleted or re-tokenized, and only training sections can be excluded: the 219 held-out sections are measured as peers and always get `held_out`.
- `measure` (`screen_corpus_sections_measure.lsf`: one LSF array element per dataset folder, 40 at a time) reads `X` (the counts the tokenizer read, Ensembl-mapped genes only), `obs` and `obsm['spatial']` of every file with h5py, and writes per file into `<OUT>/shards/` (a TSV, an NPZ and the record per element, with the seconds and peak memory per file): depth and detection (transcripts and vocabulary genes per cell, the share of cells at the 10-gene floor, singletons, top genes), X value checks (negative, non-finite and non-integer values), coordinates (non-finite, (0, 0), duplicated, degenerate, spacing), dead tiles and FOVs, provider QC where present (control share, cell area), checks that `obs` and `X` rows are aligned, a 64-bit hash of every cell's (gene, count) vector, and a downsample of at most 50,000 cells for the maps.
- `decide` (`screen_corpus_sections_decide.lsf`, one job) pools the files of each section and compares each section with its peers: its dataset unit (dataset id, assay and gene sets merged at Jaccard 0.9), its gene panel (TERRA's registry rule, Jaccard 0.99) and its panel-size bin. It joins the overlay audit (the per-file TSV of `audit_corpus_overlays.py` from review/corpus-overlay-audit, farm22 job 33170) and the cell hashes (copies and duplicate rows across sections, near copies), and checks the cells per section against a composition TSV of the sampler (`--corpus_sections`). It writes `<prefix>_sections.tsv`, `_files.tsv`, `_datasets.tsv`, `_section_pairs.tsv`, `_near_copies.tsv`, `_gene_coverage.tsv`, `_summary.json`, `_report.txt`, maps and metric plots in `_plots/`, and `_decisions_proposed.tsv` (prefix default `<OUT>/decide/corpus_screen`). A training section is `exclude` only for a defect (an audit overlay, broken coordinates, 5 % or more duplicate rows, a copy of another section), as a clear depth outlier within a dataset unit of at least 5 sections that passes every gate (expression profile, condition, cell size, unit mass), or when at least half of its cells have only 10-19 genes (`floor_share_absolute`; `--floor_share_exclude`, default 0.5, `none` disables it; a held-out section gets a note). Everything else that stands out is `review`, except effects that whole datasets share: obs columns misaligned with X (`obs_misaligned`), and provider counts that disagree with rows whose cell ids all equal the provider's (`provider_count_mismatch`, the relabel of the provider parts when the original-id share is 1), are review only when fewer than `--align_dataset_share` (default 0.5) of the dataset's evaluable sections show them, else a note (`_dataset_wide`, or `_no_siblings` for a dataset with fewer than two evaluable sections); top-gene domination and cell loss are review only against the section's own dataset unit, else a note (`top_gene_vs_<basis>`, `cell_loss_vs_<basis>`); gene dropouts are a note. Report section 9 ("Information only (no decision)") lists these dataset-wide and cross-dataset effects once per dataset, the gene dropouts, the near copies, the chance-classed pairs and the notes by kind, and section 2 counts the training sections that the rules could not judge.
- Nothing is excluded without a review. `<prefix>_decisions.tsv`, the only file the sampler reads, is written only by a second decide pass with `--overrides` and `--guard_sign_off`, with the overlay audit and without `--allow_partial` or unresolved failed files. The overrides are a TSV with the columns `section`, `decision` (keep or exclude) and `reason`: a row for every review section, or a `dataset:<id>` row for the review sections of a dataset, which never covers a row whose first-pass reasons (`rule_reasons`) hold a copy or leak tag (`possible_copy`, `shares_heldout_cells`, `shares_cells`, `duplicate_few_eligible`, `duplicate_of`): such a row needs its own section row (report section 7 prints the lines to paste and marks those rows "section line required"). A `shares_cells` or `duplicate_few_eligible` tag that only the manual pass adds (its partner kept by hand, or freed by a manual exclude) is not covered: section 7 shows it in the row's reason without a mark, a dataset row can resolve that row, and the next pass's report section 6 lists the keep under "manual keeps of rows with a copy or leak tag". The sign-offs are the report's tokens of the triggered groups of the composition guard, e.g. `dataset=1004 tissue=lymph_node`. A group triggers when more than 25 % of an assay's, tissue's or condition's training cells are excluded, half or more of a dataset's, or more than 25 % of a gene's coverage. The guard counts manual excludes too, so the overrides pass can trigger groups that no earlier report lists (excluding every training section of a dataset, or half or more of its cells, adds `dataset=<id>`): take the tokens and shares from that pass's own report section 4 (or `guard.triggered` in the summary) and rerun; a token signed earlier also accepts a larger loss, so check the shares. Rows whose decision the manual pass changed without a row of their own get the note `decision_changed_by_manual_pass`, and the column `rule_reasons` keeps the first-pass reasons. Otherwise decide still exits 0, and its last lines are "DECISIONS NOT WRITTEN:" and the reasons. The thresholds are options, recorded in the summary, and not yet calibrated on the real distributions.

On farm22, from `analysis/data_preparation` of a `git archive` export with its commit in `REPRO_COMMIT` (settings in the .lsf headers), a smoke run into its own folder first: `mkdir -p ../../logs/data_preparation/screen_corpus_sections && OUT=<smoke folder> DATASETS=1011,57,14,1004,47,xhb1002-AT15-10b_1p bsub -J screen_measure_smoke < screen_corpus_sections_measure.lsf`. Then the array, `OUT=$SCREEN bsub < screen_corpus_sections_measure.lsf`, and when its 158 elements are done, `OUT=$SCREEN OVERLAY_TSV=<audit TSV> CORPUS_SECTIONS=$TOK/<corpus>_subsample_train_sub10pct_composition.tsv bsub < screen_corpus_sections_decide.lsf` (the report, the maps and the proposal). After the review, run the same with `OVERRIDES=$SCREEN/decide/overrides.tsv GUARD_SIGN_OFF="<tokens from the report>" OVERWRITE=1`, and again with the tokens of its own report section 4 if that lists groups not yet signed off; the .out ends with "decisions.tsv WRITTEN". Further decide options go in `DECIDE_ARGS` (e.g. `DECIDE_ARGS="--floor_share_exclude none"`; the summary records the settings); `--out_prefix` and `--screen_dir` are refused there (exit 2; the last line of the .out reads `${OUT_PREFIX}_decisions.tsv`): set `OUT_PREFIX` / `OUT` instead. Measure every shard with the same script: decide compares the shards' inputs by content and refuses shards of different measuring scripts unless `--allow_mixed_scripts`; `DATASETS` is for a single job, and an array element refuses it. The screened subsets then come from `subsample_train_split.lsf` with `EXCLUDE_SECTIONS=$SCREEN/decide/corpus_screen_decisions.tsv` (below). Tests: `analysis/checks/test_screen_corpus_sections.py` (`SCREEN_REAL_AUDIT_TSV=<job-33170 TSV>` adds the full audit table, `SCREEN_STRESS_DIR=<folder>` a stress file of 1,617,614 cells).
```
python analysis/data_preparation/screen_corpus_sections.py measure \
--out_dir [SCREEN_FOLDER] \
--token_dict '/lustre/scratch126/cellgen/lotfollahi/DATASETS/tokenizer/token_dictionary_homo_sapiens.pkl' \
--datasets 1011
python analysis/data_preparation/screen_corpus_sections.py decide \
--screen_dir [SCREEN_FOLDER] \
--overlay_tsv '/nfs/team361/sb75/review_exports/corpus_overlay_audit/out/corpus_overlay_audit_33170_sections.tsv' \
--allow_partial
```

Subsample the training split: section-stratified, nested random subsets (default 1 % and 10 % of the 96,031,937 training cells of hst_corpus_110m) for cheap pilots and paired comparisons, e.g. both arms of a gene-panel subsampling pilot on the 10 % subset (`analysis/data_preparation/subsample_train_split.py`). Nothing of the corpus is copied: a subset is a split file in TERRA's format plus the per-layout lengths lists, cut from the parent split's lists.
- Population: the rows of `<corpus>_precomputed_split_train.pkl`, which must be exactly the corpus rows outside the batch ids its record excludes (the 219 held-out batches); validation, test and evaluation files are untouched. Strata: sections, the batch ids `<dataset_id>_<batch>` of the cell ids (TERRA's rule), found in one pass over the cell ids.
- Quotas: proportional to a section's training cells, with exact totals `T = floor(f * N + 1/2)` (960,319 and 9,603,194 rows) and at least `--min_per_section` cells per section (default 1, so every section, dataset and panel stays in). They follow the sequential Webster (Sainte-Laguë) method with floors, caps and a seeded tie order rather than largest-remainder rounding, which can take a cell from a section when the total grows (the Alabama paradox) and so break nesting. `--allocation tempered --alpha 0.5` weighs sections by `N_s ** alpha` instead (more cells for small sections; the subset is then not self-weighting).
- Within a section: the cells with the smallest keys, a 64-bit hash of the cell id mixed with `--seed` (simple random sampling without replacement). The selection does not depend on the worker count or the row order, the same seed selects the same cells after a rebuild of the corpus from the same silver files, and subsets are nested: the 1 % subset lies in the 10 % one, also when they come from separate calls with the same seed, allocation and minimum. Another seed gives other cells (replicates).
- Outputs, next to the parent's files in the tokenizer folder, per fraction (SPLIT = `train_sub1pct`, `train_sub10pct`; `_a<alpha>`, `_min<m>` and `_seed<seed>` are appended for non-default settings): `<corpus>_precomputed_split_SPLIT.pkl`, `<corpus>_n_nonzero_tokens_SPLIT_<layout>.pkl` (+ `.json`, the five layouts of the full-train lists), `<corpus>_subsample_SPLIT_composition.tsv` (per section: dataset, assay, species, tissue and panel size decoded from the corpus's special-value columns, parent and subset cells, quota rule, tokens per layout, exposure), `<corpus>_subsample_SPLIT_summary.json` (totals, allocation, exposure, tokens, composition by dataset, assay, species, tissue and panel size) and the subset record `<corpus>_precomputed_split_SPLIT.pkl.json`, written last: a fraction without it is incomplete. Everything is checked before anything is written and read back after writing (exit 1 otherwise); existing outputs are kept unless `--overwrite`; `--dry_run` writes nothing.
- Screened populations and matched sizes: `--exclude_sections <corpus_screen_decisions.tsv>` (from `screen_corpus_sections.py decide`, above) samples only the parent rows of the sections the decisions keep. Fractions are then taken of that population N_pop, and the subsets are named `train_qc_sub1pct`, `train_qc_sub10pct`, ... (`--population_tag`, default `qc`). The decisions must have a keep or exclude row for every parent section, cells equal to its parent rows (else the job stops; `--allow_cell_count_mismatch` warns instead) and no review row: the proposed decisions are refused. `--totals N ...` and `--match_records <subset record> ...` make subsets of exactly N rows: `train_qc_n9603194`, or `train_n<N>` without screening. With the unscreened `train_sub1pct` and `train_sub10pct` records, `--match_records` gives screened subsets of the same sizes (960,319 and 9,603,194 rows), for runs paired with the unscreened ones at equal steps per epoch. The subsets of one call are nested in order of size: `train_qc_sub1pct` ⊂ `train_qc_n960319` ⊂ `train_qc_sub10pct` ⊂ `train_qc_n9603194` (if the decisions exclude nothing, a fraction and a matched total have the same size, and the job refuses the pair). The composition table keeps the screened-out sections with n = 0, rule `excluded`, and their decision, reason and source; the summary and the records name the decisions file and its sha256, and the job stops if that file changes while it runs. The TERRA split's `excluded_batch_ids` stay the held-out ids: training reads the screened subsets as any subset. Without these options the outputs are byte-identical to those of the job before they existed (a28925fb). LSF settings: `EXCLUDE_SECTIONS`, `POPULATION_TAG`, `TOTALS`, `MATCH_RECORDS` and `ALLOW_CELL_COUNT_MISMATCH=1`; set `FRACTIONS=""` for totals only. The two screened pairs: `EXCLUDE_SECTIONS=$SCREEN/decide/corpus_screen_decisions.tsv MATCH_RECORDS="$TOK/<corpus>_precomputed_split_train_sub1pct.pkl.json $TOK/<corpus>_precomputed_split_train_sub10pct.pkl.json" DRY_RUN=1 bsub < subsample_train_split.lsf`, then without `DRY_RUN=1`.

On farm22, from `analysis/data_preparation` (one process per job slot; the dry run on hst_corpus_110m took about 7 min and 24 GB on 2 Dec 2026, the scan 176 s with 32 processes, and found 416 training sections of 3,885 to 1,617,614 cells): `mkdir -p ../../logs/data_preparation/subsample_train_split && DRY_RUN=1 bsub < subsample_train_split.lsf`, then the same without `DRY_RUN=1` (settings such as `FRACTIONS`, `SEED`, `MIN_PER_SECTION`, `ALPHA` and `TERRA_SRC` in its header). Run from a `git archive` export with its commit in `REPRO_COMMIT`, as for the gene panel registry, so that the records name the script's commit; with `TERRA_SRC` an export's `src`, write the export's TERRA commit to `TERRA_COMMIT` at its top, so that the records name it too. Tests: `analysis/checks/test_subsample_train_split.py`.
```
python analysis/data_preparation/subsample_train_split.py \
--tokenized_data_folder_path '/lustre/scratch126/cellgen/lotfollahi/DATASETS/gold/cell-graph-tokenizer/hst_corpus_110m/hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_16_8704.dataset' \
--tokenizer_folder_path '/lustre/scratch126/cellgen/lotfollahi/DATASETS/tokenizer' \
--fractions 0.01 0.1 \
--dry_run
```
Check the written subsets without a corpus pass and without TERRA (`analysis/data_preparation/checks/check_subsample_split.py`: totals, rows within the parent and nested, records, lists equal to the parent's lists at the subset rows, the tables; RESULT: PASS):
```
python analysis/data_preparation/checks/check_subsample_split.py \
--tokenizer_folder_path '/lustre/scratch126/cellgen/lotfollahi/DATASETS/tokenizer' \
--name hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_16_8704
```
The check also finds the screened and totals subsets (records of the job's format; a record that cannot be read is a FAIL line, and the other subsets are still checked). For screened subsets it compares the screened-out sections with the exclude rows of the decisions file (sha256), checks the population N, and compares N_parent of every keep and exclude row with its cells in the decisions file (a mismatch passes only if the record lists it, as `--allow_cell_count_mismatch` does, and is printed as INFO); for totals subsets, the requested total and the matched record. Give `--decisions <path>` if the decisions file has moved. `--corpus_path <corpus .dataset>` adds an independent recount of every subset per section from the corpus cell ids, in one pass over the arrow files: run that one as a farm job (`bsub -G team361 -q normal -n 1 -M 16G -R "select[mem>16G] rusage[mem=16G]" -W 4:00 -o ../../logs/data_preparation/subsample_train_split/check_corpus_%J.out "<venv>/bin/python checks/check_subsample_split.py --tokenizer_folder_path $TOK --name <corpus> --corpus_path <corpus .dataset>"`, from `analysis/data_preparation`).

Training on a subset: give the model config the subset split and the subset's lengths list of its layout (10x256 for the TERRA-96M recipe), and keep its `val_batch_ids` and `test_batch_ids` (`train()` then trusts the split's record and skips the held-out scan). With `make_test_run_configs.py` (Model Training), which checks the list against the split: `--precomputed_split '${TERRA_DATA_DIR}/tokenizer/hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_16_8704_precomputed_split_train_sub10pct.pkl' --precomputed_n_nonzero_tokens '${TERRA_DATA_DIR}/tokenizer/hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_16_8704_n_nonzero_tokens_train_sub10pct_10x256.pkl' --set data.derive_training_genes=false`. Always give the list: without it every rank derives the lengths at start-up from the segment lengths of nearly every corpus row, as for the full split (a subset's rows are spread over all row groups).
- Training genes: with TERRA's training-gene lists (`data.derive_training_genes`, on by default after the gene-panel branches are merged), a run writes the list of the full-train norm factors, and inference then leaves out the other genes (9,570 vocabulary genes occur only in held-out files); a subset run also warns that the list may hold genes the subset never showed. The full-corpus TERRA-96M runs were trained without a list and are evaluated with every gene: give every subset run `--set data.derive_training_genes=false`, so that subset runs, pilot arms and full-corpus runs are evaluated on the same genes.
- Schedules count in epochs of the run's own split: at 8 GPUs x 256 an epoch is 468 iterations at 1 %, 4,689 at 10 % and 46,890 for the full split. For a budget of S steps, set `--epochs` to about S / iterations per epoch and the warmup in epochs of the subset (`--set optimization.warmup=...`; fractions are allowed), and keep the checkpoint count small (`--set state.checkpoint_freq=...`, about epochs / 5; a `--checkpoint_freq_iter` of 10000 never fires within a subset epoch).
- The warmup, the cosine LR and weight decay and the EMA ramp scale with the epoch, but the EMA momentum is applied per step, and inference uses the EMA (target) encoder: an epoch-matched subset run is much shorter, so scale `1 - ema[0]` by the step ratio, e.g. `--set 'optimization.ema=[0.995,1.0]'` for 5 epochs of the 10 % subset (23,445 steps) and `[0.95,1.0]` for a 5-epoch 1 % smoke test (2,340 steps). With an EMA of `[0.9995, 1.0]`, about half of the target encoder of that 1 % run would still be its random initialization.
- Compare arms on the same subset with the same seed, not against a full-corpus run. Evaluation (`test_model_checkpoint.py`) does not use the training split and is unchanged.
- A 1 / 10 / 100 % series: every section stays in at every fraction (`--min_per_section` 1), so the series varies the cells per section (depth), not the sections, datasets or panels (breadth; for that, sample whole sections). Declare its budget: epoch-matched points (e.g. 5 epochs each: compute grows with f, EMA scaled as above) or step-matched points (the baseline's 234,450 steps: 50 epochs at 10 % and 500 at 1 %, warmup and `state.checkpoint_freq` scaled by the same factor, EMA unchanged; each point costs a full run). Report per point the index fraction, the context exposure (below) and the tokens processed, add training seeds (`--set seed=1`, `--set seed=2`), and, to tell subset-to-subset variance from training noise, a second pair of subsets (`SEED=1`: other cells, nested in each other but not in the seed-0 subsets). Keep tempered subsets out of any series and of any stand-in for full-corpus runs: their mixture is not the corpus's and changes with f.

Context exposure: each training row also carries its neighbours' tokens (10 in the 10x256 layout), so a subset of a fraction f of the index cells exposes up to about `1 - (1 - f) ** (K + 1)` of the training cells over a run, 10.5 % at 1 % and 68.6 % at 10 % for K = 10 (an upper bound; the summary gives it per section and for the corpus, since the corpus does not store which cells the neighbours are; the farm22 dry run gave 0.1047 and 0.6862). With `mask.sample_segments`, as in the TERRA-96M recipe, a batch keeps only its first m neighbours (m uniform in 0..10), so a run reads fewer: about 5.8 / 9.2 / 10.5 % of the training cells after 1 / 5 / 50 epochs at 1 %, and 46.3 / 63.6 / 68.6 % at 10 % (a mean-field estimate, `1 - (1 - f) * prod_{r=1..10} (1 - f * (1 - (r / 11) ** E))` after E epochs; not measured on the corpus's graphs, whose spread of in-degrees only lowers it). This does not matter for compute savings and paired comparisons, but it is the wrong denominator for data-scaling claims: report the exposure beside the fraction, or select whole sections or spatial blocks.

### Model Training
Write the model and job config of a training run from a job config (the recipe it names) and a layout config of the corpus, into the TERRA checkout (`analysis/model_training/make_test_run_configs.py`; it checks the data section against the corpus record as `train()` does at start-up). `--set SECTION.KEY=YAML_VALUE` (repeatable) changes other recipe values, e.g. the keys of a pilot arm; the new model config then differs from the one without `--set` by exactly these keys. Keys of the corpus layout and tokenization, precomputed files, keys with their own option and the resume keys are refused. A gene-panel subsampling arm (TERRA `data.panel_subsample`, which needs TERRA with `terra.datasets.panel_subsampling`) is checked as `train()` checks it:
```
python analysis/model_training/make_test_run_configs.py \
--job_config /nfs/team361/sb75/terra/configs/job/hst_corpus_110m/hst_corpus_110m_terra96m.yaml \
--run_name terra96m_corpus16x512_psub_a --config_name hst_corpus_110m_terra96m_corpus16x512_psub_a \
--gpus 8 --cores 64 --mem_gb 1024 --checkpoint_freq_iter 10000 --gpu_model NVIDIAH200 \
--precomputed_n_nonzero_tokens '${TERRA_DATA_DIR}/tokenizer/hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_16_8704_n_nonzero_tokens_train_10x256.pkl' \
--set data.panel_subsample=true --set data.panel_subsample_prob=0.5 \
--set data.panel_subsample_min_ratio=0.25 --set data.panel_subsample_max_ratio=1.0 \
--set data.panel_subsample_min_index_genes=10 --set data.derive_training_genes=false
```

Before the GPU job of a gene-panel subsampling run, its dry run on the corpus rows (`analysis/model_training/check_panel_subsampling.py`): the subsampling statistics overall and by panel class, the floor and consistency checks, the CPU time per item and the gene tokens trimmed masks keep with the sampler keys, with PASS/FAIL gates. On farm22, from `analysis/model_training`: `mkdir -p ../../logs/model_training/check_panel_subsampling && CONFIG=[MODEL_CONFIG] BASELINE_S_PER_IT=[S_PER_IT] bsub < check_panel_subsampling.lsf`. The job's TERRA must have gene-panel subsampling: the generator prints a warning instead of the Submit line when the TERRA of the job config's `TRAINING_SCRIPT_PATH` has none (it would ignore the keys and train without subsampling).

Before gene-panel subsampling is merged into the branch of the farm checkouts, they have neither the option nor these tools. Do not switch them to the review branch (jobs pending on the TERRA checkout would start with its code): run the generator from git archive exports of both review branches (`$TS`, `$R`), with the TERRA export first on `PYTHONPATH`:
```
cd /nfs/team361/sb75/terra && git fetch origin && TS=/nfs/team361/sb75/retok_checks/review_panel_subsampling/terra_$(git rev-parse --short=8 origin/review/panel-subsampling) && if [ ! -d "$TS/src" ]; then mkdir -p "$TS" && git archive origin/review/panel-subsampling src | tar -x -C "$TS" && git rev-parse origin/review/panel-subsampling > "$TS/TERRA_COMMIT"; fi && cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && R=/nfs/team361/sb75/retok_checks/review_panel_subsampling/repro_$(git rev-parse --short=8 origin/review/panel-subsampling) && if [ ! -d "$R/analysis" ]; then mkdir -p "$R" && git archive origin/review/panel-subsampling analysis/checks analysis/model_training analysis/data_preparation analysis/panel_robustness | tar -x -C "$R"; fi && cd "$R" && source /nfs/team361/sb75/terra/scripts/cluster_env.sh && source /nfs/team361/sb75/.venvs/terra/bin/activate && PYTHONPATH="$TS/src" python analysis/model_training/make_test_run_configs.py [the options above]
```
It writes the configs into the TERRA checkout (`$TERRA_REPO_DIR`) and, since the checkout's TERRA has no gene-panel subsampling yet, prints a warning instead of the Submit line: the model config is for the dry run, submitted from `$R/analysis/model_training` with `TERRA_REF=origin/review/panel-subsampling` (header of `check_panel_subsampling.lsf`; the header of `analysis/checks/test_panel_subsampling_tools.py` runs the tests of these tools from the same export). After the merge and a pull of both checkouts (when no job is pending on the TERRA checkout), run the generator again from the shared checkout for the Submit line.
