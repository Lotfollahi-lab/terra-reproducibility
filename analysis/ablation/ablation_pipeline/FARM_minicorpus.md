# Mini-corpus of the corpus0p1 campaign on the farm (rows 68-139)

The 72 runs whose tokenizations the corpus does not hold (21 normalization arms and the cell-neighborhood tokenizer,
22 tokenizations) train on a mini-corpus: per training section, the index cells of the 0.1 % subset and their 10
nearest neighbours. Steps: build it (one farm22 job), tokenize it (`submit_tokenization.sh`, 22 jobs), write the
index-cell splits and check the shifted_log rows against the corpus (one job), then submit rows 68-139 on tiger.
Sections 8 and 9 score them on the ablation evaluation set xhs1022. Section 10 tokenizes the 6 Seurat v3 / Pearson
residual tokenizations (18 rows) again with the statistics of the full sections, as a corpus-scale tokenization computes
them. Design and checks: README.md (Mini-corpus) and the docstrings of `build_minicorpus.py`,
`prepare_xhs1022_eval_silver.py` and `compute_minicorpus_file_statistics.py`.

- **Branch:** terra-reproducibility `review/minicorpus` (on `review/corpus-ablation` 715ff04d). Jobs run from its
  export `E=/nfs/team361/sb75/review_exports/minicorpus`; the shared checkout is only fetched, never pulled.
- **Needs first** (the corpus rows' steps): the 0.1 % subset in the tokenizer folder (`..._precomputed_split_train_sub0p1pct.pkl`
  and `..._subsample_train_sub0p1pct_composition.tsv`), the pinned code (`setup_code.sh datasets/corpus_sub0p1pct.env`,
  `/nfs/team361/sb75/terra_corpus_ablation`), and the campaign's configs (`generate_corpus_ablation_runs.py`; its
  manifest rows 68-139 point at the mini-corpus datasets and splits).
- **Disk:** the 21 cell-graph datasets are padded (int64 tokens, float64 values; ~11 KB per cell at 704 tokens), about
  10-12 GB each for up to ~1M cells: about 250 GB on Lustre in all (estimate). Check the team quota first.
- Every command is one line with single spaces; values with spaces are set as `VAR="..." bsub -env "all,..."`.
- Not run on the farm yet: runtimes and memory below are estimates (UNVERIFIED).

## 0. Export the branch (head node, seconds)

```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && E=/nfs/team361/sb75/review_exports/minicorpus && mkdir -p $E && git archive origin/review/minicorpus analysis/ablation/ablation_pipeline | tar -x -C $E && git rev-parse origin/review/minicorpus > $E/REPRO_COMMIT && echo "exported $(cat $E/REPRO_COMMIT)"
```

## 1. Tests (optional, farm22, about 5 min)

The end-to-end test on synthetic data with the pinned TERRA and the farm venv (Python 3.10), and the tests of the
xhs1022 evaluation set (step 8):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/ablation/minicorpus && bsub -G team361 -q normal -n 2 -M 16G -R "select[mem>16G] rusage[mem=16G]" -W 1:00 -o ../../../logs/ablation/minicorpus/test_%J.out -e ../../../logs/ablation/minicorpus/test_%J.err "PYTHONPATH=/nfs/team361/sb75/terra_corpus_ablation/src /nfs/team361/sb75/.venvs/terra/bin/python test_minicorpus.py && PYTHONPATH=/nfs/team361/sb75/terra_corpus_ablation/src /nfs/team361/sb75/.venvs/terra/bin/python test_corpus_ablation.py --corpus_config /nfs/team361/sb75/terra_corpus_ablation/configs/model/hst_corpus_110m/hst_corpus_110m_knn10_seq256.yaml && /nfs/team361/sb75/.venvs/terra/bin/python test_xhs1022_eval_silver.py"
```
**Expected:** the `.out` ends with `All 58 checks passed.` (test_minicorpus.py; with the pinned TERRA it prints
`SKIP the file statistics tests: ...`, which section 10 runs with its export), `All 49 checks passed.`
(test_corpus_ablation.py) and `All 36 checks passed.` (test_xhs1022_eval_silver.py).

## 2. Dry run of the build (optional, farm22, about 10-20 min, writes nothing)

Reads the subset's cell ids from the corpus, maps the 416 sections to their silver files, checks the norm factors of
every probed gene and builds the 3 smallest sections in memory:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/ablation/minicorpus && BUILD_OPTIONS="--dry_run" bsub -env "all,DATASET_ENV_FILE_PATH=datasets/minicorpus_sub0p1pct.env" < build_minicorpus.lsf
```

## 3. The build (farm22, 16 cores, about 1 h)

```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/ablation/minicorpus && bsub -env "all,DATASET_ENV_FILE_PATH=datasets/minicorpus_sub0p1pct.env" < build_minicorpus.lsf
```

Read the log (also for the dry run):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && L=$(ls -t /nfs/team361/sb75/review_exports/minicorpus/logs/ablation/minicorpus/build_minicorpus_*.out | head -n 1) && echo "$L" && grep -a -E "index cells in|Mapped|Norm factors|Filling|mini-corpus cells;|Wrote|Dry run|Error|ERROR|Successfully completed|Exited with|Max Memory|Run time" "$L" "${L%.out}.err" | cut -c1-400
```

**Expected:**
- `96,032 index cells in 416 sections.`, `Mapped the sections to silver files of 158 corpus datasets.`;
- `Section 47_batch0 is stored in 2 silver files: .../xho47-S1-1b_1p/...: N passing cells, n index cells; .../xho47-S2-1b_1p/...: ...`
  (and the same for any other section stored in several files): the corpus tokenized each of these files on its own,
  so each file with index cells becomes its own mini-corpus file `<section>__part<k>of<n>.h5ad`. The build stops if
  their cell ids repeat across the files or their passing cells do not add up to the section's corpus rows;
- `Norm factors: ... probed genes, columns ['gene_corrected_read_depth_mean', 'gene_corrected_read_depth_nonzero_mean', 'mean', 'nonzero_mean', 'tie_break_mean']: all finite and positive.`;
- per section file `[k/<files>] <section>: N cells (n index cells of M); neighbour mismatches 0 (set) / 0 (order)`
  (`<section> (part k of n)` for a section stored in several files);
- `96,032 index cells, ~0.9-1.06M mini-corpus cells; 0 index cells whose neighbours differ ... (allowed: 96)`; a
  few mismatches are distance ties at the 10th neighbour (allowed up to 0.1 %);
- `Wrote 417 section files (416 sections), minicorpus_index_cells.tsv and minicorpus_provenance.json to .../silver/hst_corpus_110m_train_sub0p1pct_knn10, and the norm factors to .../tokenizer/hst_corpus_110m_train_sub0p1pct_knn10_norm_factors.csv (+ .done)`
  (one file more per further file with index cells of a section stored in several files).

**If it stops on factors** (`N probed genes lack a finite positive factor ... never detected in the training cells`):
those genes are probed but never detected in any training cell (NaN factors). Fill them in the copy, then regenerate
the mini-corpus configs (section 7), before step 4:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && BUILD_OPTIONS="--overwrite --fill_undetected_factors" bsub -env "all,DATASET_ENV_FILE_PATH=datasets/minicorpus_sub0p1pct.env" < build_minicorpus.lsf
```
Any other stop (a section without its silver file, passing cells != N_parent, index cells not found, cells without
vocabulary genes, too many neighbour mismatches): report the ERROR line; do not work around it. A rerun after a
crash needs `BUILD_OPTIONS="--overwrite"`.

## 4. Tokenization (farm22, 22 jobs of 200 GB, 6 at a time)

`submit_tokenization.sh` refuses until the build's `.done` exists. With the env file's derived plan it submits only
the 22 mini-corpus tokenizations, with the corpus norm factor copy and the corpus gcrd constants:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && bash submit_tokenization.sh datasets/minicorpus_sub0p1pct.env standard
```
**Expected:** `Tokenizations (standard): 1,2,...,22; gene sets: all_genes` and one array
`corpus0p1mini_tokenize_standard[1-22]%6`. Logs: `/nfs/team361/sb75/terra-reproducibility/artifacts/corpus0p1_ablation/minicorpus/logs/tokenize_<job>_<index>.out`.
A failed element is resubmitted by rerunning the line (finished datasets are skipped, made from the same inputs). The
Seurat v3 and Pearson residual tokenizations (9, 10, 15, 16, 21, 22) normalize here with the statistics of each
mini-corpus file; section 10 makes them again with those of the full sections (after it, their elements of this array
stop on the datasets it made: do not resubmit them here).

## 5. Index-cell splits and the check (farm22, after the tokenization)

Submit right after step 4; it waits for the array:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/ablation/minicorpus && bsub -w "ended(corpus0p1mini_tokenize_standard)" -env "all,DATASET_ENV_FILE_PATH=datasets/minicorpus_sub0p1pct.env" < minicorpus_splits.lsf
```
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && L=$(ls -t /nfs/team361/sb75/review_exports/minicorpus/logs/ablation/minicorpus/minicorpus_splits_*.out | head -n 1) && echo "$L" && grep -a -E "Index splits written|index rows of|Mini-corpus shifted_log|PASS|FAIL|Error|Successfully completed|Exited with|Run time" "$L" "${L%.out}.err" | cut -c1-400
```
**Expected:** `Index splits written: 22, kept: 0, datasets not tokenized yet: 0.` (after section 10:
`Index splits written: 6, kept: 16, ...`) and
`PASS: N rows identical, M differ only by equidistant neighbours, R only by float32 rounding of values (at most 2 ULP).`
with N + M + R = 96,032 and M, R small. The rounding rows have the cells, genes and coordinates of the corpus rows;
some values differ in the last bit because numpy's float32 log1p rounds differently on different CPUs, and the corpus
and the mini-corpus were tokenized on different farm nodes. If tokenizations were still missing, rerun step 5 (without
-w) after resubmitting them: existing splits are kept.

A `FAIL` with `values of segment k` outcomes (from a check before the rounding rule): show the differing values of
the check's example cells (farm22, one small job, minutes), then read its log:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/ablation/minicorpus && source datasets/minicorpus_sub0p1pct.env && L=$(ls -t /nfs/team361/sb75/review_exports/minicorpus/logs/ablation/minicorpus/minicorpus_splits_*.out | head -n 1) && echo "check log: $L" && bsub -G team361 -q normal -n 1 -M 16G -R "select[mem>16G] rusage[mem=16G]" -W 1:00 -o ../../../logs/ablation/minicorpus/diagnose_values_%J.out -e ../../../logs/ablation/minicorpus/diagnose_values_%J.err "PYTHONPATH=${CODE_PATH}/src ${ENV_PATH}/bin/python diagnose_minicorpus_values.py --corpus_dataset_path ${CORPUS_DATASET_PATH} --plan_file_path ${PLAN_FILE_PATH} --data_directory_path ${DATA_DIRECTORY_PATH} --minicorpus_name ${DATASET_NAME} --check_log_file_path ${L}"
```
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && L=$(ls -t /nfs/team361/sb75/review_exports/minicorpus/logs/ablation/minicorpus/diagnose_values_*.out | head -n 1) && echo "$L" && grep -a -E "values differ|ULP|other gene tokens|no value differs|ERROR|Traceback|Error:|Successfully completed|Exited with" "$L" "${L%.out}.err" | cut -c1-300
```
**Expected:** per example cell a line `<cell> segment k: n of 64 values differ, at most 1 ULP` with its values, and a
last line `... at most 1 ULP apart (within 2 ULP: float32 log1p rounding).` Anything `beyond rounding` or `other gene
tokens`: report it before training.

## 6. Training of rows 68-139 (tiger head node)

Until section 10 is done, submit the 54 rows outside the Seurat v3 / Pearson residual tokenizations only. Their 18
rows (78, 79, 84, 85, 90, 91, 102, 103, 108, 109, 114, 115, 126, 127, 132, 133, 138, 139) are made again in section 10:
the 9 Pearson residual rows have a dataset and split now, made with the statistics of the mini-corpus files, so a
`68-139` submission would start them on these.
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && MAX_CONCURRENT=16 DRY_RUN=1 bash submit_corpus_ablation_array.sh datasets/corpus_sub0p1pct.env 68-77,80-83,86-89,92-101,104-107,110-113,116-125,128-131,134-137
```
**Expected:** `trained: 0, queued or running: 0, waiting for data: 0, to submit: 54` (rows already trained or queued
are counted as such) and `DRY_RUN: bsub -J corpus0p1_train\[68-77\,80-83\,86-89\,92-101\,104-107\,110-113\,116-125\,128-131\,134-137\]%16 ...`. Then the same line
without `DRY_RUN=1`. The submit script skips rows queued or running in any array of the campaign. Each array has its
own limit, so the GPUs of all arrays add up: choose MAX_CONCURRENT so that the total stays within the allowance
(`bmod -G s10396 -J "%4" <job id>` lowers a running array's limit).

Only after section 10 (all 22 tokenizations with their splits), the whole range submits what is left of the 72 rows:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && MAX_CONCURRENT=16 DRY_RUN=1 bash submit_corpus_ablation_array.sh datasets/corpus_sub0p1pct.env 68-139
```
**Expected (after section 10):** the rows not yet trained or queued as `to submit`, none `waiting for data`.

## 7. Only after a factor fill (step 3): regenerate the mini-corpus configs

The filled copy differs from the corpus factors, and TERRA's train() compares the config's factor file (sha256) with
the one the dataset was tokenized with. Regenerate with the copy for the mini-corpus rows; corpus rows keep their
configs and run ids (checked by the last command), and the generator writes atomically, so running corpus jobs are
not disturbed:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && source datasets/corpus_sub0p1pct.env && cp "${ARTIFACT_FOLDER_PATH}/manifest.tsv" "${ARTIFACT_FOLDER_PATH}/manifest_before_fill.tsv" && bash generate_corpus_ablation_runs.sh datasets/corpus_sub0p1pct.env --minicorpus_norm_factor_file_path "${DATA_DIRECTORY_PATH}/tokenizer/${MINICORPUS_NAME}_norm_factors.csv" && diff <(head -n 68 "${ARTIFACT_FOLDER_PATH}/manifest_before_fill.tsv" | cut -f1-2) <(head -n 68 "${ARTIFACT_FOLDER_PATH}/manifest.tsv" | cut -f1-2) && echo "corpus rows unchanged"
```

## 8. xhs1022 evaluation set for rows 68-139 (farm22, after step 3)

Rows 68-139 are scored on the ablation evaluation set like the corpus rows (xhs1022-55b_1p, its 36 held-out sections
with niche labels; terra-reproducibility `review/xhs1022-eval`). The corpus rows read those sections from the corpus;
these rows read them tokenized with their own tokenization, with the plan, factor copy, gcrd constants, token
dictionary and pinned code of the mini-corpus (`datasets/xhs1022_eval_minicorpus.env`), so every dataset gets the
settings of the training data. Seurat v3 and Pearson residuals compute statistics per file: here from the full
sections. Their training datasets normalize with the statistics of the full source sections too (section 10, which
also makes their 6 datasets of this step again, with the TERRA and file statistics of the training datasets).
Needs step 3 (the plan, the factor copy with its `.done` and the build record). Disk: about 6 GB per tokenization
(565,132 cells), about 130 GB in all (estimate).

First the silver folder `<DATA>/silver/xhs1022_heldout36` (farm22, one small job, minutes). It holds one file per
section: a link to the section's silver file, or a cleaned copy if the kept cells store explicit zeros in X. A copy
holds the kept cells, with X in canonical CSR without stored zeros, as in the mini-corpus files. The tokenizer runs
with TERRA's defaults, as for the training data, and would tokenize stored zeros as genes. `REF` is the test set of a
scored corpus row: each section's kept cells must be as many as that row was scored on. The job stops before writing
anything if:
- the cell counts differ from `REF`;
- a kept cell has no niche label;
- a kept cell has no detected gene of the token dictionary (the corpus kept such cells only as padding);
- a probed gene has no finite, positive factor in a column the tokenizations read;
- the factor file is not the copy named in the mini-corpus build record.
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/ablation/minicorpus && source datasets/xhs1022_eval_minicorpus.env && REF=$(ls /nfs/team361/sb75/terra-reproducibility/artifacts/corpus0p1_ablation/runs/*/ep299_xhs1022-55b_1p_test_set.json | head -n 1) && test -n "$REF" && echo "reference: $REF" && bsub -G team361 -q normal -n 1 -M 16G -R "select[mem>16G] rusage[mem=16G]" -W 1:00 -o ../../../logs/ablation/minicorpus/xhs1022_eval_silver_%J.out -e ../../../logs/ablation/minicorpus/xhs1022_eval_silver_%J.err "PYTHONPATH=${CODE_PATH}/src ${ENV_PATH}/bin/python prepare_xhs1022_eval_silver.py --data_directory_path ${DATA_DIRECTORY_PATH} --plan_file_path ${PLAN_FILE_PATH} --norm_factor_file_path ${NORM_FACTOR_FILE_PATH} --token_dictionary_file_path ${TOKEN_DICTIONARY_FILE_PATH} --minicorpus_name ${MINICORPUS_NAME} --reference_test_set_file_path ${REF}"
```
If `ls` finds no scored corpus row yet (nothing is submitted), use this line without the reference. Then compare the
total with `n_cells` in a scored row's test set later:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/ablation/minicorpus && source datasets/xhs1022_eval_minicorpus.env && bsub -G team361 -q normal -n 1 -M 16G -R "select[mem>16G] rusage[mem=16G]" -W 1:00 -o ../../../logs/ablation/minicorpus/xhs1022_eval_silver_%J.out -e ../../../logs/ablation/minicorpus/xhs1022_eval_silver_%J.err "PYTHONPATH=${CODE_PATH}/src ${ENV_PATH}/bin/python prepare_xhs1022_eval_silver.py --data_directory_path ${DATA_DIRECTORY_PATH} --plan_file_path ${PLAN_FILE_PATH} --norm_factor_file_path ${NORM_FACTOR_FILE_PATH} --token_dictionary_file_path ${TOKEN_DICTIONARY_FILE_PATH} --minicorpus_name ${MINICORPUS_NAME}"
```
Read the log (farm22):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && L=$(ls -t /nfs/team361/sb75/review_exports/minicorpus/logs/ablation/minicorpus/xhs1022_eval_silver_*.out | head -n 1) && echo "$L" && grep -a -E "sections of dataset|Reference test set|Norm factors|Factor copy|-> copy|cleaned copy|WARNING|Wrote|is complete|Error|ERROR|Successfully completed|Exited with|Max Memory|Run time" "$L" "${L%.out}.err" | cut -c1-400
```
**Expected:**
- `36 sections of dataset 1022 found in silver/xhs1022-[0-9]*-55b_1p.`;
- `Reference test set .../ep299_xhs1022-55b_1p_test_set.json: the 36 sections' 565,132 cells agree.`;
- `Norm factors: ... probed genes, columns [...]: all finite and positive.`;
- `Factor copy: the one of the mini-corpus build record .../silver/hst_corpus_110m_train_sub0p1pct_knn10/minicorpus_provenance.json; probed genes with filled factors or never detected in the training cells: 0.`;
- `Wrote 36 section files (36 links, 0 cleaned copies) and xhs1022_eval_silver.json to .../silver/xhs1022_heldout36: 565,132 cells, ...`.
  A section whose kept cells store zeros shows `[k/36] 1022_batch<b>: ... n stored zeros, ... -> copy` and
  `1022_batch<b>: wrote a cleaned copy (n stored zeros removed).`; the `Wrote` line counts it among the cleaned
  copies.

A `WARNING` about counts in genes with filled factors can only follow a factor fill in step 3. It is recorded in
`xhs1022_eval_silver.json` and does not stop the job; report it with the scores. Report any ERROR; do not work around
it. A rerun after a crash needs ` --overwrite` added inside the quotes.

Then the 22 tokenizations (farm22, as step 4; a rerun skips finished datasets):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && bash submit_tokenization.sh datasets/xhs1022_eval_minicorpus.env standard
```
**Expected:** `Tokenizations (standard): 1,2,...,22; gene sets: all_genes` and one array
`corpus0p1xhs1022mini_tokenize_standard[1-22]%6`. Until the folder's `xhs1022_eval_silver.json` exists, it stops with
`SILVER_FILE_PATHS is empty`. Logs: `/nfs/team361/sb75/terra-reproducibility/artifacts/corpus0p1_ablation/eval_xhs1022/tokenization/logs/`.
It may run while step 4's array runs (each array runs 6 jobs at a time). After the array (farm22):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && D=/nfs/team361/sb75/terra-reproducibility/artifacts/corpus0p1_ablation/eval_xhs1022/tokenization/logs && echo "datasets: $(ls -d /lustre/scratch126/cellgen/lotfollahi/DATASETS/gold/*/xhs1022_heldout36/xhs1022_heldout36_*.dataset | grep -c -v _incomplete)" && echo "failed elements: $(grep -l 'Exited with' $D/tokenize_*.out | wc -l)" && echo "stored-zero warnings: $(cat $D/tokenize_*.out $D/tokenize_*.err | grep -c 'explicit zeros')"
```
**Expected:** `datasets: 22` (decisive) and `stored-zero warnings: 0`. TERRA warns `adata.X stores N explicit zeros`
for a file with stored zeros; the cleaned copies have none. `failed elements` counts every log of an element that
exited, also of attempts resubmitted since (their logs stay in the folder): `0` on a first pass; after a resubmission
it stays above 0 even when all 22 datasets exist. Resubmit failed elements by rerunning the submit line.

## 9. Scoring on xhs1022 (tiger head node, after steps 6 and 8)

`submit_xhs1022_ablation_eval.py` of the `review/xhs1022-eval` export (`analysis/inference`) submits one GPU job per
trained, unscored row that is not queued (job name `xhs1022_<run id>`), corpus and mini-corpus rows alike. A
mini-corpus row waits until its xhs1022 dataset of step 8 is complete and was tokenized as its training data (its
docstring has the details). Export the branch with `utils` (tiger head node, seconds): the jobs'
`test_model_checkpoint.py` imports `analysis_utils` from `../../utils`, which the dry run below does not import:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && E=/nfs/team361/sb75/review_exports/xhs1022_eval && mkdir -p $E && git archive origin/review/xhs1022-eval analysis/inference utils | tar -x -C $E && git rev-parse origin/review/xhs1022-eval > $E/REPRO_COMMIT && echo "exported $(cat $E/REPRO_COMMIT)"
```
Check that the jobs' imports resolve in the export, with their venv and TERRA (tiger head node, about a minute; it
loads the modules, torch among them, and submits nothing):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/xhs1022_eval/analysis/inference && PYTHONPATH=/nfs/team361/sb75/retok_checks/review_panel_subsampling/terra_f025864e/src /nfs/team361/sb75/.venvs/terra/bin/python test_model_checkpoint.py --help > /dev/null && echo "test_model_checkpoint.py imports: OK"
```
**Expected:** `test_model_checkpoint.py imports: OK` (warnings before it do not matter). Otherwise the error names the
module that does not resolve: do not submit; report it.

Dry run of rows 68-139 (tiger head node; prints the state of every row, submits nothing):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/xhs1022_eval/analysis/inference && /nfs/team361/sb75/.venvs/terra/bin/python submit_xhs1022_ablation_eval.py --artifact_folder_path /nfs/team361/sb75/terra-reproducibility/artifacts/corpus0p1_ablation --terra_src /nfs/team361/sb75/retok_checks/review_panel_subsampling/terra_f025864e/src --select 68-139 --dry_run
```
**Expected:** one line per row, then the counts. A row shows one of these states (the script's docstring explains
each):
- `not trained`, `evaluated` or `queued or running`;
- `waiting for evaluation data: ...`, while its dataset or the folder's record is missing. If it says the dataset
  differs from the run's training data, report it;
- `to submit: <its xhs1022 dataset>`; a row with older scores shows `stale scores: to submit` (scores of another
  checkpoint or dataset) or `evaluated without k-grid (legacy file name): to submit` instead;
- `failed (job N, log <path>)`: the script submitted the row and its job ended without scores. Read that log and
  report the error; once its cause is fixed, add `--resubmit_failed` to submit the row again.

Then run the same line without `--dry_run`. Add `--max_submit 16` to cap the GPU jobs. Rerun it as more rows finish;
evaluated, queued and failed rows are skipped. Without `--select` it also submits the trained, unscored corpus rows. It
skips those queued by the earlier one-liner loop, which uses the same job names.

Collect the scores (tiger head node):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/xhs1022_eval/analysis/inference && /nfs/team361/sb75/.venvs/terra/bin/python summarize_xhs1022_ablation.py --artifact_folder_path /nfs/team361/sb75/terra-reproducibility/artifacts/corpus0p1_ablation
```
**Expected:** the variant tables, and `runs.tsv`, `variants.tsv` and `status.tsv` in
`/nfs/team361/sb75/terra-reproducibility/artifacts/corpus0p1_ablation/eval_xhs1022`. If it warns that runs were
scored on different numbers of cells, report it.

## 10. Seurat v3 and Pearson residuals with the statistics of the full sections (18 rows)

Six tokenizations normalize with statistics of the file they tokenize: Seurat v3 (`seurat_no_norm_rank`, `seurat`,
`no_norm_seurat_rank`: gene means and variances, LOESS fit of the log variances on the log means) and analytic Pearson
residuals (`pearson_residuals_no_norm_rank`, `pearson_residuals`, `no_norm_pearson_residuals_rank`: gene sums, total
count, clip at sqrt(cells)). Step 4 computed them per mini-corpus file (about 1 % of a section, sometimes 11 cells): the
3 Seurat v3 tokenizations failed (skmisc `There are other near singularities as well`) and the 3 Pearson residual
datasets hold the statistics of the mini-corpus files. Here the statistics are computed on the full source file of each
mini-corpus file (the section, or each silver file of a section stored in several, as the corpus tokenizer read them)
and the 6 tokenizations are made again with them, so the index cells' rows are those a corpus-scale tokenization gives
them; their xhs1022 datasets (step 8) are made again the same way (statistics of the sections themselves, the same
TERRA). Their 18 training rows wait for this section: 78, 79, 84, 85, 90, 91, 102, 103, 108, 109, 114, 115, 126, 127,
132, 133, 138, 139. The other 54 mini-corpus rows, their datasets, splits, configs and run ids are not touched.
- **Env files:** `datasets/minicorpus_sub0p1pct_file_statistics.env` and
  `datasets/xhs1022_eval_minicorpus_file_statistics.env`: the mini-corpus and evaluation set values with the plan of
  the 6 tokenizations (`minicorpus_file_statistics_plan.yaml`; the same dataset names, so the run configs stay valid),
  the statistics folders `<DATA>/silver/<dataset>_file_statistics`, TERRA exp/minicorpus-file-statistics (`854945f`)
  exported to `/nfs/team361/sb75/terra_corpus_ablation_stats`, and job names of their own
  (`corpus0p1ministats_*`, `corpus0p1xhs1022ministats_*`). The campaign's pinned code
  (`/nfs/team361/sb75/terra_corpus_ablation`, 3a620d7) is not changed: training reads the new datasets with it.
- **Needs first:** TERRA `exp/minicorpus-file-statistics` (854945f) pushed to Lotfollahi-lab/terra; this branch pushed
  to `review/minicorpus` and exported again (step 0); for 10h, the file statistics fix of `review/xhs1022-eval` exported
  (section 9's export line).
- Not run on the farm yet: runtimes and memory are estimates (UNVERIFIED).

### 10a. Export the TERRA with file statistics (farm22 head node, minutes)

```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && bash setup_code.sh datasets/minicorpus_sub0p1pct_file_statistics.env
```
**Expected:** `854945f31051a0eb9061784fe95bfb55a215e714 is not in /nfs/team361/sb75/terra; fetching it from
https://github.com/Lotfollahi-lab/terra.git...` (or `Using ... from /nfs/team361/sb75/terra.`), the environment
check and `Pinned TERRA code at /nfs/team361/sb75/terra_corpus_ablation_stats: terra 854945f31051a0eb9061784fe95bfb55a215e714`.
A rerun only checks the environment. `fatal: ... not our ref` means the TERRA branch is not pushed yet.

Optional, once: numpy of the farm venv reduces as the blocked statistics assume, so they equal those of the dense path
bit for bit (farm22 head node, seconds; the smallest xhs1022 section, 200 genes):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && PYTHONPATH=/nfs/team361/sb75/terra_corpus_ablation_stats/src /nfs/team361/sb75/.venvs/terra/bin/python -c "import glob,os,numpy as np,anndata as ad;from terra.preprocessors.normalizers import seurat_v3_statistics as s,normalize_by_seurat as n;f=min(glob.glob('/lustre/scratch126/cellgen/lotfollahi/DATASETS/silver/xhs1022_heldout36/**/*.h5ad',recursive=True),key=os.path.getsize);x=ad.read_h5ad(f).X[:,:200];a=s(x,0.3,block_bytes=x.shape[0]*x.dtype.itemsize*7);print(f,x.shape,x.dtype,'numpy',np.__version__,'blocked statistics equal the dense path:',np.array_equal(n(x,0.3,statistics=a),n(x,0.3)))"
```
**Expected:** the line ends with `True`. `False`: the statistics differ from the dense path in the last bits; report
it before 10b.

Optional: the end-to-end test with the export (farm22, about 15 min): the statistics, the removal line of 10c as
written, the 6 tokenizations, the index cells' rows against full sections, and the 18 run configs with the pinned
TERRA:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/ablation/minicorpus && bsub -G team361 -q normal -n 2 -M 16G -R "select[mem>16G] rusage[mem=16G]" -W 1:00 -o ../../../logs/ablation/minicorpus/test_file_statistics_%J.out -e ../../../logs/ablation/minicorpus/test_file_statistics_%J.err "PYTHONPATH=/nfs/team361/sb75/terra_corpus_ablation_stats/src /nfs/team361/sb75/.venvs/terra/bin/python test_minicorpus.py --pinned_terra_src /nfs/team361/sb75/terra_corpus_ablation/src"
```
**Expected:** the `.out` ends with `All 115 checks passed.` and has no `SKIP the file statistics tests`.

### 10b. The statistics (farm22: two jobs, about 1 h and minutes)

`compute_minicorpus_file_statistics.lsf` computes, with the exported TERRA (`compute_file_statistics`), the statistics
of every mini-corpus file's source silver file (417 files of the build record), resp. of each xhs1022 section file
itself, writes them as `<stem>.npz` and the folder record `terra_file_statistics.json` last, and writes the plan of the
6 tokenizations. A LOESS fit that fails on a full section stops the job after all files, with the list of the files
(no record; no fallback): report it.
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/ablation/minicorpus && bsub -o ../../../logs/ablation/minicorpus/file_statistics_minicorpus_%J.out -e ../../../logs/ablation/minicorpus/file_statistics_minicorpus_%J.err -env "all,DATASET_ENV_FILE_PATH=datasets/minicorpus_sub0p1pct_file_statistics.env" < compute_minicorpus_file_statistics.lsf
```
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/ablation/minicorpus && bsub -o ../../../logs/ablation/minicorpus/file_statistics_xhs1022_%J.out -e ../../../logs/ablation/minicorpus/file_statistics_xhs1022_%J.err -env "all,DATASET_ENV_FILE_PATH=datasets/xhs1022_eval_minicorpus_file_statistics.env" < compute_minicorpus_file_statistics.lsf
```
Read both logs:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && D=/nfs/team361/sb75/review_exports/minicorpus/logs/ablation/minicorpus && for L in $(ls -t $D/file_statistics_minicorpus_*.out | head -n 1) $(ls -t $D/file_statistics_xhs1022_*.out | head -n 1); do echo "== $L"; grep -a -E "File statistics plan|files of|LOESS|is complete|Wrote the statistics|Error|ERROR|Successfully completed|Exited with|Max Memory|Run time" "$L" "${L%.out}.err" | cut -c1-400; done
```
**Expected** (per log):
- `File statistics plan .../corpus0p1_ablation/minicorpus/minicorpus_file_statistics_plan.yaml: 6 tokenizations (seurat_no_norm_rank, pearson_residuals_no_norm_rank, seurat, pearson_residuals, no_norm_seurat_rank, no_norm_pearson_residuals_rank); Seurat v3 LOESS span 0.3.`;
- `417 files of .../silver/hst_corpus_110m_train_sub0p1pct_knn10 (minicorpus: statistics of their source files); TERRA terra 854945f31051a0eb9061784fe95bfb55a215e714.`,
  resp. `36 files of .../silver/xhs1022_heldout36 (sections: statistics of the files themselves); ...`;
- `Wrote the statistics of 417 files (416 sections; ...-... cells each) and terra_file_statistics.json (sha256 ...) to .../silver/hst_corpus_110m_train_sub0p1pct_knn10_file_statistics in ... s.`,
  resp. `Wrote the statistics of 36 files (36 sections; ...) ... to .../silver/xhs1022_heldout36_file_statistics ...`;
- no `LOESS FAILED`, `Error` or `ERROR` line, `Successfully completed.`; `Max Memory` below the 200 GB of the job.
The per-file lines (`[k/417] <section>: N cells, G genes (<dtype>) of <source file> -> <stem>.npz`) are not shown;
a failed fit shows as `[k/417] <section>: LOESS FAILED on <source file>`. A rerun with a complete folder only reports
it (`is complete`). After a crash or an out-of-memory kill (files without a record), submit the job of that log again
with `--overwrite` and 4 files at a time instead of 8 (farm22 head node), the mini-corpus resp. the evaluation set:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/ablation/minicorpus && STATISTICS_OPTIONS="--overwrite" bsub -n 4 -o ../../../logs/ablation/minicorpus/file_statistics_minicorpus_%J.out -e ../../../logs/ablation/minicorpus/file_statistics_minicorpus_%J.err -env "all,DATASET_ENV_FILE_PATH=datasets/minicorpus_sub0p1pct_file_statistics.env" < compute_minicorpus_file_statistics.lsf
```
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/ablation/minicorpus && STATISTICS_OPTIONS="--overwrite" bsub -n 4 -o ../../../logs/ablation/minicorpus/file_statistics_xhs1022_%J.out -e ../../../logs/ablation/minicorpus/file_statistics_xhs1022_%J.err -env "all,DATASET_ENV_FILE_PATH=datasets/xhs1022_eval_minicorpus_file_statistics.env" < compute_minicorpus_file_statistics.lsf
```

### 10c. Remove the 6 + 6 stale datasets (farm22 head node, seconds)

First, on the tiger head node: none of the 18 rows may be queued, running or trained (the removal script's bjobs check
on farm22 cannot see tiger's training arrays). The dry run of the submit script shows their states and submits
nothing:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && DRY_RUN=1 bash submit_corpus_ablation_array.sh datasets/corpus_sub0p1pct.env 78,79,84,85,90,91,102,103,108,109,114,115,126,127,132,133,138,139
```
**Expected:** 9 Pearson residual rows `to submit` and 9 Seurat v3 rows `waiting for data`; no `queued or running` and
no `trained`. Do not submit them now. A row `queued or running`: `bkill` its element first (`bjobs -w -J
"corpus0p1_train*"` names it); a row `trained` or with a run folder: report it before going on.

List the datasets of the 6 tokenizations in the mini-corpus and the evaluation set (removes nothing):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && source datasets/minicorpus_sub0p1pct_file_statistics.env && ${ENV_PATH}/bin/python file_statistics_datasets.py --plan_file_path ${PLAN_FILE_PATH} --data_directory_path ${DATA_DIRECTORY_PATH} --dataset_names ${DATASET_NAME} xhs1022_heldout36
```
**Expected:** both statistics folders with a record, one line per dataset, and
`12 datasets: file statistics 0, other file statistics 0, stale 9, missing 3; index split files of stale or missing datasets: 3.`
(stale: the 3 Pearson residual mini-corpus datasets and the 6 xhs1022 datasets, made without file statistics; missing:
the 3 Seurat v3 mini-corpus datasets; split files: those of the 3 Pearson residual datasets).

Then remove them. The line refuses while a tokenization job of the mini-corpus or the evaluation set, or an index split
job (step 5), is not finished (or bjobs fails), and the script refuses while one of the 18 rows has a run folder or is
queued (training on a stale dataset); then it removes exactly the stale datasets and their index split files:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && source datasets/minicorpus_sub0p1pct_file_statistics.env && if { for N in corpus0p1mini_tokenize corpus0p1xhs1022mini_tokenize corpus0p1ministats_tokenize corpus0p1xhs1022ministats_tokenize minicorpus_splits; do bjobs -o stat -noheader -J "$N*" 2>&1 || true; done; } | grep -q -v -E "^(DONE|EXIT)$|is not found|No unfinished job|^$"; then echo "REFUSED: a tokenization or index split job of the mini-corpus or the evaluation set is not finished, or bjobs failed; nothing removed"; else ${ENV_PATH}/bin/python file_statistics_datasets.py --plan_file_path ${PLAN_FILE_PATH} --data_directory_path ${DATA_DIRECTORY_PATH} --dataset_names ${DATASET_NAME} xhs1022_heldout36 --campaign_folder_path ${CAMPAIGN_ARTIFACT_FOLDER_PATH} --experiment_tag ${CAMPAIGN_EXPERIMENT_TAG} --remove_stale; fi
```
**Expected:** the listing again, then `Removed 9 stale datasets and 3 index split files: ...`. `REFUSED: ...`: wait for
the job, or report the rows it names; nothing was removed.

### 10d. Tokenization (farm22, 2 arrays of 6 jobs of 200 GB)

`submit_tokenization.sh` refuses until the folder's record of 10b exists, and unless the export of 10a is at the env
file's commit (its `CODE_VERSION`). Each job tokenizes with the exported TERRA and the statistics folder; it stops on a
dataset that was not removed in 10c:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && bash submit_tokenization.sh datasets/minicorpus_sub0p1pct_file_statistics.env standard
```
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && bash submit_tokenization.sh datasets/xhs1022_eval_minicorpus_file_statistics.env standard
```
**Expected:** `Tokenizations (standard): 1,2,3,4,5,6; gene sets: all_genes` and the arrays
`corpus0p1ministats_tokenize_standard[1-6]%6` resp. `corpus0p1xhs1022ministats_tokenize_standard[1-6]%6`. Logs (as
steps 4 and 8): `.../corpus0p1_ablation/minicorpus/logs/` and `.../corpus0p1_ablation/eval_xhs1022/tokenization/logs/`,
each with `Tokenization k (<name>) of <dataset>: ...; code terra 854945f...; Seurat v3 / Pearson residual statistics of
<folder> (record sha256 ...).` and `Saved tokenized dataset to ...`. A failed element is resubmitted by rerunning the
line.

### 10e. After the arrays (farm22 head node)

The listing of 10c (the first line there) is decisive:
**Expected:** `12 datasets: file statistics 12, other file statistics 0, stale 0, missing 0; index split files of stale or missing datasets: 0.`
`missing`: an element failed (its log); `stale`: a dataset was made with the mini-corpus env file of step 4 or 8.

### 10f. Index-cell splits (farm22, after 10e)

The step-5 job with the mini-corpus env file (all 22 tokenizations; existing splits are kept):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/ablation/minicorpus && bsub -env "all,DATASET_ENV_FILE_PATH=datasets/minicorpus_sub0p1pct.env" < minicorpus_splits.lsf
```
Read its log with the step-5 line. **Expected:** `Index splits written: 6, kept: 16, datasets not tokenized yet: 0.`
and the shifted_log check's `PASS: ...` as in step 5.

### 10g. Training of the 18 rows (tiger head node)

As step 6 (lower the running arrays' limits first to keep 8 GPUs in all):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && MAX_CONCURRENT=4 DRY_RUN=1 bash submit_corpus_ablation_array.sh datasets/corpus_sub0p1pct.env 78,79,84,85,90,91,102,103,108,109,114,115,126,127,132,133,138,139
```
**Expected:** `trained: 0, queued or running: 0, waiting for data: 0, to submit: 18`,
`Rows: 78-79,84-85,90-91,102-103,108-109,114-115,126-127,132-133,138-139 (at most 4 at a time, one GPU each)` and the
`DRY_RUN: bsub ...` line. Then the same line without `DRY_RUN=1`. Rows waiting for data: their dataset or split is
missing (10e, 10f).

### 10h. Scoring on xhs1022 (tiger head node, after 10g)

Section 9, from the export of `review/xhs1022-eval` with the file statistics fix (its evaluation jobs compare the
tokenizer records of training and evaluation data without the statistics folder and record, which differ by design;
both must have them). Dry run of the 18 rows:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/xhs1022_eval/analysis/inference && /nfs/team361/sb75/.venvs/terra/bin/python submit_xhs1022_ablation_eval.py --artifact_folder_path /nfs/team361/sb75/terra-reproducibility/artifacts/corpus0p1_ablation --terra_src /nfs/team361/sb75/retok_checks/review_panel_subsampling/terra_f025864e/src --select 78,79,84,85,90,91,102,103,108,109,114,115,126,127,132,133,138,139 --dry_run
```
**Expected:** trained rows `to submit: <its xhs1022 dataset>`. `waiting for evaluation data: ... differs from the run's
training data in ['code_version']` or `... was tokenized without file statistics ...`: its xhs1022 dataset was not made
in 10d; report it. Then the line without `--dry_run`; the summary (section 9) no longer flags these rows as per-file
statistics.
