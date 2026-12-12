# Mini-corpus of the corpus0p1 campaign on the farm (rows 68-139)

The 72 runs whose tokenizations the corpus does not hold (21 normalization arms and the cell-neighborhood tokenizer,
22 tokenizations) train on a mini-corpus: per training section, the index cells of the 0.1 % subset and their 10
nearest neighbours. Steps: build it (one farm22 job), tokenize it (`submit_tokenization.sh`, 22 jobs), write the
index-cell splits and check the shifted_log rows against the corpus (one job), then submit rows 68-139 on tiger.
Design, checks and approximations: README.md (Mini-corpus) and the docstring of `build_minicorpus.py`.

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

The end-to-end test on synthetic data with the pinned TERRA and the farm venv (Python 3.10):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/ablation/minicorpus && bsub -G team361 -q normal -n 2 -M 16G -R "select[mem>16G] rusage[mem=16G]" -W 1:00 -o ../../../logs/ablation/minicorpus/test_%J.out -e ../../../logs/ablation/minicorpus/test_%J.err "PYTHONPATH=/nfs/team361/sb75/terra_corpus_ablation/src /nfs/team361/sb75/.venvs/terra/bin/python test_minicorpus.py && PYTHONPATH=/nfs/team361/sb75/terra_corpus_ablation/src /nfs/team361/sb75/.venvs/terra/bin/python test_corpus_ablation.py --corpus_config /nfs/team361/sb75/terra_corpus_ablation/configs/model/hst_corpus_110m/hst_corpus_110m_knn10_seq256.yaml"
```
**Expected:** the `.out` ends with `All 38 checks passed.` (test_minicorpus.py) and `All 32 checks passed.`
(test_corpus_ablation.py).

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
A failed element is resubmitted by rerunning the line (finished datasets are skipped, made from the same inputs).

## 5. Index-cell splits and the check (farm22, after the tokenization)

Submit right after step 4; it waits for the array:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/ablation/minicorpus && bsub -w "ended(corpus0p1mini_tokenize_standard)" -env "all,DATASET_ENV_FILE_PATH=datasets/minicorpus_sub0p1pct.env" < minicorpus_splits.lsf
```
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && L=$(ls -t /nfs/team361/sb75/review_exports/minicorpus/logs/ablation/minicorpus/minicorpus_splits_*.out | head -n 1) && echo "$L" && grep -a -E "Index splits written|index rows of|Mini-corpus shifted_log|PASS|FAIL|Error|Successfully completed|Exited with|Run time" "$L" "${L%.out}.err" | cut -c1-400
```
**Expected:** `Index splits written: 22, kept: 0, datasets not tokenized yet: 0.` and
`PASS: N rows identical, M differ only by equidistant neighbours.` with N + M = 96,032 and M small. If tokenizations
were still missing, rerun step 5 (without -w) after resubmitting them: existing splits are kept.

## 6. Training of rows 68-139 (tiger head node)

From this export: its submit script skips rows already queued or running in any array of the campaign, so it can
submit rows 68-139 while the corpus array (rows 1-67) runs. Each array has its own limit: to keep 8 GPUs in all,
lower the running corpus array's limit first (`bmod -J "%4" <its job id>`) and submit these with 4:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && MAX_CONCURRENT=4 DRY_RUN=1 bash submit_corpus_ablation_array.sh datasets/corpus_sub0p1pct.env 68-139
```
**Expected:** `trained: 0, queued or running: 0, waiting for data: 0, to submit: 72` and
`DRY_RUN: bsub -J corpus0p1_train\[68-139\]%4 ...`. Then the same line without `DRY_RUN=1`. (Rows whose dataset or
split is missing are reported as waiting for data and left out.)

## 7. Only after a factor fill (step 3): regenerate the mini-corpus configs

The filled copy differs from the corpus factors, and TERRA's train() compares the config's factor file (sha256) with
the one the dataset was tokenized with. Regenerate with the copy for the mini-corpus rows; corpus rows keep their
configs and run ids (checked by the last command), and the generator writes atomically, so running corpus jobs are
not disturbed:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/minicorpus/analysis/ablation/ablation_pipeline && source datasets/corpus_sub0p1pct.env && cp "${ARTIFACT_FOLDER_PATH}/manifest.tsv" "${ARTIFACT_FOLDER_PATH}/manifest_before_fill.tsv" && bash generate_corpus_ablation_runs.sh datasets/corpus_sub0p1pct.env --minicorpus_norm_factor_file_path "${DATA_DIRECTORY_PATH}/tokenizer/${MINICORPUS_NAME}_norm_factors.csv" && diff <(head -n 68 "${ARTIFACT_FOLDER_PATH}/manifest_before_fill.tsv" | cut -f1-2) <(head -n 68 "${ARTIFACT_FOLDER_PATH}/manifest.tsv" | cut -f1-2) && echo "corpus rows unchanged"
```
