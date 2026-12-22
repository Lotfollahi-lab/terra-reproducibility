# Corpus build checks

Read-only checks and validators for building a tokenized corpus (hst_corpus_110m:
16 neighbours x 512 genes per cell, `model_input_size` 8704, compact rows). Run
them from the terra-reproducibility root in the TERRA venv. Every script prints
its full usage with `--help`. Exit code 0 means pass, and 1 means a check failed.

| When | Script | What it checks |
|---|---|---|
| Before tokenizing | `check_silver_csr.py` | `X` of every silver file is canonical sparse (sorted, no duplicate genes) |
| Before tokenizing | `silver_layout_check.py --n_neighs 16` | Every dataset has files, no nested files, no duplicate or shared cell ids, no file with 16 or fewer cells (the kNN graph needs 17), and every held-out id matches cells |
| Before tokenizing | `count_low_gene_cells.py` | Cells below 10 vocabulary genes (the corpus floor) |
| Before tokenizing | `count_genes_per_cell.py` (+ `count_genes_per_cell.lsf`, one dataset per array element) | Vocabulary genes per cell, per file, per dataset and overall; the mean filled 256 / 512 segment |
| Before tokenizing | `tokenization_memory.py` | Estimated job memory per dataset against the tokenization wrapper's resource table (needs only the silver metadata; more precise with `--gpc_per_file` from `count_genes_per_cell.py`) |
| After the norm factors | `validate_norm_factors.py --full` | `compute_cohort_norm_factors.py` outputs recomputed from silver: held-out batches excluded, a row and a finite `tie_break_mean` for every vocabulary gene |
| After each tokenization job | `check_tokenized_part.py` | A written part: compact record and columns, segment lengths and n_nonzero_tokens, unique cell ids, and on sampled rows gene tokens, values, ranking by count and the tie-break order; genes per cell, empty neighbour segments, size per row, dropped cells (`--silver_dir`) |
| Pilot dataset | `verify_compact_corpus.py` | Padded and compact tokenizations of one dataset give bit-identical model inputs (items, collator batches, inference loaders) at the stored and the sliced layouts |
| After split / n_nonzero | `validate_split.py` | Splits load in TERRA, are disjoint, cover every row and hold out exactly the listed batches; the record exists and has the expected settings (`--expect_param storage_format=compact` ...); the rows equal the cells the norm factors counted (`--norm_factor_json`) and, per batch, the cells of `silver_layout_check.py --table` (`--batch_table`), so a dataset missing from the corpus fails; n_nonzero lists, if any (`--no_n_nonzero_lists` for compact corpora) |
| Before a screened subset | `../screen_corpus_sections.py` (+ `screen_corpus_sections_measure.lsf`, one dataset folder per array element, and `screen_corpus_sections_decide.lsf`; both in `analysis/data_preparation`) | A per-section quality screen of the silver files (read-only): depth and detection against the section's peers, X values, coordinates, dead tiles and FOVs, provider QC, obs alignment, copies and duplicate rows across sections (cell hashes), the overlay audit joined per file. Excludes defects, clear depth outliers within a dataset unit and sections with at least half of their cells at 10-19 genes (`--floor_share_exclude`, default 0.5); obs misalignment and provider-count mismatches (relabelled `provider_count_mismatch` when the cell ids prove the alignment) are review only when fewer than `--align_dataset_share` (0.5) of the dataset's evaluable sections show them, top-gene domination and cell loss only within the dataset unit, and gene dropouts, dataset-wide and cross-dataset effects are information (report section 9). Writes a report, tables, maps and the proposed decisions; the decisions file of `subsample_train_split.py --exclude_sections` only after a reviewed `--overrides` pass (a `dataset:<id>` row never covers a row with a copy or leak tag in its first-pass reasons) with the composition guard signed off, rerun if that pass triggers new groups; refuses shards of different measuring scripts unless `--allow_mixed_scripts` (README, Data Preparation) |
| After `subsample_train_split.py` | `check_subsample_split.py` | The subsets of the training split without a corpus pass and without TERRA: exact totals, rows within the parent and nested across fractions, the split's identity record and excluded ids equal to the parent's, each lengths list equal to the parent's list at the subset rows, the records (sha256, sizes, cells), the composition table and its quotas_sha256, no held-out section; screened subsets (`--exclude_sections`): screened-out sections = the exclude rows of the decisions file (sha256), population N, N_parent of every section = its cells in the decisions file (a mismatch passes only if the record lists it, as `--allow_cell_count_mismatch` does, and is printed as INFO); totals subsets (`--totals`, `--match_records`): the requested total and the matched record (sha256); `--corpus_path`: rows recounted per section from the corpus cell ids in one pass (a farm job for hst_corpus_110m) |

Example invocations on the farm (`D=/lustre/scratch126/cellgen/lotfollahi/DATASETS`,
`NAMES=analysis/data_preparation/hst_corpus_110m/hst_corpus_110m_dataset_names.txt`,
`NF=/nfs/team361/sb75/terra-reproducibility/artifacts/data/hst_corpus_110m/hst_corpus_110m_train_norm_factors.csv`,
`C=$D/gold/cell-graph-tokenizer/hst_corpus_110m/hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_16_8704.dataset`):

```bash
export HDF5_USE_FILE_LOCKING=FALSE
python analysis/data_preparation/checks/silver_layout_check.py --names $NAMES --silver $D/silver \
    --heldout analysis/data_preparation/heldout_batch_ids.py --n_neighs 16 --table batch_table.tsv
python analysis/data_preparation/checks/tokenization_memory.py --names $NAMES --silver $D/silver
python analysis/data_preparation/checks/validate_norm_factors.py --norm_factor_csv $NF \
    --data_directory_path $D --cohort_dataset_names_file_path $NAMES \
    --token_dictionary_file_path $D/tokenizer/token_dictionary_homo_sapiens.pkl --full
python analysis/data_preparation/checks/validate_split.py --tokenized_data_folder_path $C \
    --tokenizer_folder_path $D/tokenizer --splits both --no_n_nonzero_lists \
    --norm_factor_csv $NF --norm_factor_json ${NF%.csv}.json \
    --token_dictionary_file_path $D/tokenizer/token_dictionary_homo_sapiens.pkl \
    --expect_param storage_format=compact --expect_param n_neighs=16 \
    --expect_param model_input_size=8704 --expect_param count_count_norm_method=shifted_log \
    --batch_table batch_table.tsv
```

`validate_split.py` fails when the corpus rows differ from the norm-factor json's `n_cells` /
`n_cells_excluded` (a dataset left out of the concatenation, a silver copy other than the one
the norm factors were computed from, or cells with `obs['filter_pass'] != 1`, which the tokenizer
drops and `compute_cohort_norm_factors.py` counts). `--batch_table` (the `--table` output of
`silver_layout_check.py` on the silver the parts were tokenized from, with `filter_pass` applied)
names the batches and dataset folders without rows. Pass `--allow_fewer_rows_than_json` only
once the missing rows are explained, e.g. by the `filter_pass` cells or by datasets left out on
purpose.

`concatenate_datasets.py` refuses parts without `terra_tokenizer_params.json` (a tokenization job
killed after writing the rows, or a part copied by hand): `rm -rf` such a part and re-tokenize it.

`compute_cohort_norm_factors.py` reads `<data_directory_path>/silver/<dataset>/*.h5ad`. Its
default data root is `/nfs/team361/sb75/DATASETS`, while the tokenizer configs read
`/lustre/scratch126/cellgen/lotfollahi/DATASETS/silver`. Pass the data root that the norm
factors were computed from as `--data_directory_path` to `validate_norm_factors.py`. The
`json` checks there compare the cell counts with that silver.
