# Evaluation of the corpus0p1 campaign on held-out lung data (farm)

The finished runs of the corpus ablation campaign are evaluated on the Vannan et al. (2025) lung fibrosis Xenium sections
(`xhl_gse250346_1p`: 9 TMA cores, 360,709 cells, pathologist region types; not one of the corpus datasets), stage by
stage as runs finish. Steps: export the branch, tokenize the lung data once in the corpus layout and check it (one
farm22 job), then submit the evaluation of the trained rows on tiger, then summarize. Design and caveats: README.md
(Corpus campaign, Evaluation on held-out lung data).

- **Branch:** terra-reproducibility `review/corpus-eval` (on `review/minicorpus` 0123314b). Jobs run from its export
  `/nfs/team361/sb75/review_exports/corpus_eval`; the shared checkout is only fetched, never pulled.
- **Needs first:** the lung silver files (`prepare_lung_data.lsf`, datasets/lung.env; done), the campaign's pinned code
  (`/nfs/team361/sb75/terra_corpus_ablation`, feat 3a620d7) and its manifest (`generate_corpus_ablation_runs.sh`).
- **Corpus rows (1-67)** read one lung dataset in the corpus layout (16 x 512 compact rows) with their packaged configs
  unchanged. **Mini-corpus rows (68-139)** need the 22 mini-corpus tokenizations of the lung data (section 7, later);
  until then the submit script lists them as waiting for evaluation data.
- Every command is one line with single spaces.
- Not run on the farm yet: runtimes and memory are estimates (UNVERIFIED); read `Max Memory` and `Run time` in the
  first logs.

## 0. Export the branch (head node, seconds)

What the jobs need: the ablation pipeline, `create_tokenized_dataset.py` and the two tokenizer configs (the lung config
and the corpus config it is checked against):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && E=/nfs/team361/sb75/review_exports/corpus_eval && mkdir -p $E && git archive origin/review/corpus-eval analysis/ablation/ablation_pipeline analysis/tokenization/create_tokenized_dataset.py config/cell-graph-tokenizer/cell-graph-tokenizer_xhl_gse250346_1p.yaml config/cell-graph-tokenizer/cell-graph-tokenizer_xhl1020-1-16b_1p.yaml | tar -x -C $E && git rev-parse origin/review/corpus-eval > $E/REPRO_COMMIT && echo "exported $(cat $E/REPRO_COMMIT)"
```
**Expected:** `exported <commit>` (the head of `origin/review/corpus-eval`).

## 1. Lung data in the corpus layout (farm22 head node, 8 cores, 128 GB, estimated under 1 h)

`tokenize_corpus_eval_data.lsf` checks the tokenizer config, the factors and the label files, saves the md5 of the 9
silver files, tokenizes them with `create_tokenized_dataset.py` and the campaign's pinned TERRA, records what the
dataset was made from (`corpus_eval_provenance.json`, written last: TERRA's record holds only settings), then checks the
dataset against the corpus record, the trained corpus runs and the label files as they are now, and marks it as checked
(`corpus_eval_check.json`). The line submits only if bjobs on farm22 lists no unfinished job of that name (in any
state) and refuses if bjobs fails:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/corpus_eval/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/ablation/corpus_eval && if { bjobs -o stat -noheader -J tokenize_corpus_eval_data 2>&1 || true; } | grep -q -v -E "^(DONE|EXIT)$|is not found|No unfinished job|^$"; then echo "a tokenize_corpus_eval_data job is unfinished (or bjobs failed): wait"; else bsub -env "all,EVAL_ENV_FILE_PATH=datasets/corpus_eval_xhl_gse250346_1p.env" < tokenize_corpus_eval_data.lsf; fi
```
**Expected:** `Job <ID> is submitted to queue <normal>.`

Read the log once it has ended (`bjobs <ID>` no longer lists it as PEND or RUN):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && L=$(ls -t /nfs/team361/sb75/review_exports/corpus_eval/logs/ablation/corpus_eval/tokenize_corpus_eval_data_*.out | head -n 1) && echo "$L" && grep -a -E "^TERRA|^terra |PASS|FAIL|REPORT|untrained|no factor row|no finite positive|CONFIG_ONLY|Saved the md5|Recorded the input files|Already tokenized|Written dataset|storage format|corpus_eval_check|Error|ERROR|Successfully completed|Exited with|Max Memory|Run time" "$L" "${L%.out}.err" | cut -c1-400
```
**Expected:**
- `TERRA ... /nfs/team361/sb75/terra_corpus_ablation/src/terra/__init__.py` and `terra 3a620d7ae1f70525aafa596aab367f7648d053c0`;
- `PASS config: ... has the tokenization of the corpus config cell-graph-tokenizer_xhl1020-1-16b_1p.yaml ... and writes .../gold/cell-graph-tokenizer/xhl_gse250346_1p/xhl_gse250346_1p_32_None_None_None_None_None_shifted_log_knn_16_8704.dataset`;
- `PASS tie-break factors: every vocabulary gene of the label files has a finite tie_break_mean`;
- `REPORT gene coverage: 339 genes in the 9 label files; N in the token dictionary ...; M of the tokenized genes were never detected in the training split of the corpus ... x% of the detected (cell, gene) entries ...`, then one `untrained:` line per such gene (record N, M and x: these genes enter every corpus run with untrained token embeddings; M is a lower bound, since the runs trained only on the 0.1 % subset and its top-ranked genes);
- once the mini-corpus is built: `REPORT mini-corpus factors (...)` with the genes the 22 mini-corpus tokenizations cannot normalize (`no factor row:` and `no finite positive <column>:` lines; needed for section 7);
- `PASS: configuration and factors checked.`, `Saved the md5 of the 9 label files ...`, then `Written dataset: ...` with `storage format: compact (columns and record)` and `Recorded the input files of ... (9 silver files, code terra 3a620d7...) in corpus_eval_provenance.json.`;
- `PASS (a) tokenizer record: equal to the corpus record ...`, `PASS (b) reconcile_tokenizer_params: the configs of 8 packaged corpus runs fit the dataset (...: 11 x 64; ...)` (one entry per trained corpus row), `PASS (c) cells: 360709 rows, exactly the cells of the 9 label files`, `PASS (e) input files: corpus_eval_provenance.json records the 9 label files as they are now (md5)`, `Wrote .../corpus_eval_check.json.` and `PASS: .../xhl_gse250346_1p_32_None_None_None_None_None_shifted_log_knn_16_8704.dataset checked.`;
- `Successfully completed.`

Any `FAIL`: report the lines. A first run that fails writes no `corpus_eval_check.json`, so the dataset is not
evaluated. A rerun of the line above only checks an existing complete dataset: the check file of an earlier pass stays
while it runs (evaluations that start meanwhile still find it), is replaced if every check passes and removed if a
check of the full check fails. A `FAIL` of the job's first step (the configuration and factor checks, run with
`--config_only`) ends the job before the full check and leaves the earlier check file; corpus rows still wait if the
label files changed (their md5s decide). A re-check killed
before it ends (`TERM_MEMLIMIT`, `TERM_RUNLIMIT`, `bkill`) can leave the old file; that is harmless for evaluations (it
is bound to the records and label files it checked, and every element checks the data against its run), but the
removal line below refuses a dataset with a check file, so a re-check must run to completion (a `FAIL` of the full
check removes the file; after a `FAIL` of the first step, fix its cause and rerun, or delete
`<dataset>/corpus_eval_check.json` by hand) before the dataset can be removed. Remove the dataset with the line below (farm22 head node; it refuses while
bjobs lists an unfinished tokenize_corpus_eval_data job or fails, and refuses a dataset that passed its check) and rerun
the line above in two cases: the job stopped with `exists without corpus_eval_provenance.json` (an interrupted
tokenization, e.g. `TERM_MEMLIMIT`), or `FAIL (e) input files` says the dataset was tokenized from other silver files
(prepare_lung_data.py was rerun since):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && D=/lustre/scratch126/cellgen/lotfollahi/DATASETS/gold/cell-graph-tokenizer/xhl_gse250346_1p/xhl_gse250346_1p_32_None_None_None_None_None_shifted_log_knn_16_8704.dataset && if { bjobs -o stat -noheader -J tokenize_corpus_eval_data 2>&1 || true; } | grep -q -v -E "^(DONE|EXIT)$|is not found|No unfinished job|^$"; then echo "a tokenize_corpus_eval_data job is unfinished (or bjobs failed): wait"; elif [ -f $D/corpus_eval_check.json ]; then echo "$D passed its check (corpus_eval_check.json): not removed"; else rm -rf $D && echo "removed $D"; fi
```
After `TERM_MEMLIMIT`, resubmit with more memory (farm22 head node):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/corpus_eval/analysis/ablation/ablation_pipeline && if { bjobs -o stat -noheader -J tokenize_corpus_eval_data 2>&1 || true; } | grep -q -v -E "^(DONE|EXIT)$|is not found|No unfinished job|^$"; then echo "a tokenize_corpus_eval_data job is unfinished (or bjobs failed): wait"; else bsub -M 256GB -R "select[mem>256GB] rusage[mem=256GB] span[hosts=1]" -env "all,EVAL_ENV_FILE_PATH=datasets/corpus_eval_xhl_gse250346_1p.env" < tokenize_corpus_eval_data.lsf; fi
```

## 2. Tests (optional, farm22, about 20 min)

Offline tests of this evaluation (end to end on synthetic data with the pinned TERRA and the farm venv, Python 3.10)
and of the campaign scripts. The unit tests compare the lung config with all 158 corpus configs, so the line first adds
them (and the corpus dataset list) to the export, from the exported commit:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && E=/nfs/team361/sb75/review_exports/corpus_eval && git archive $(cat $E/REPRO_COMMIT) config/cell-graph-tokenizer analysis/data_preparation/hst_corpus_110m | tar -x -C $E && cd $E/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/ablation/corpus_eval && bsub -G team361 -q normal -n 2 -M 16G -R "select[mem>16G] rusage[mem=16G]" -W 2:00 -o ../../../logs/ablation/corpus_eval/test_%J.out -e ../../../logs/ablation/corpus_eval/test_%J.err "PYTHONPATH=/nfs/team361/sb75/terra_corpus_ablation/src /nfs/team361/sb75/.venvs/terra/bin/python test_corpus_eval.py --corpus_config /nfs/team361/sb75/terra_corpus_ablation/configs/model/hst_corpus_110m/hst_corpus_110m_knn10_seq256.yaml && PYTHONPATH=/nfs/team361/sb75/terra_corpus_ablation/src /nfs/team361/sb75/.venvs/terra/bin/python test_corpus_ablation.py --corpus_config /nfs/team361/sb75/terra_corpus_ablation/configs/model/hst_corpus_110m/hst_corpus_110m_knn10_seq256.yaml"
```
**Expected:** the `.out` ends with `All 130 checks passed.` (test_corpus_eval.py) and `All 49 checks passed.`
(test_corpus_ablation.py), then `Successfully completed.`

## 3. Dry run of stage 1 (tiger head node, seconds)

Stage 1 is `base,masking_ratio` (21 rows); only rows with `training_complete` and checked evaluation data are
submitted, and rows pending or running in an evaluation array of the campaign are skipped:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/corpus_eval/analysis/ablation/ablation_pipeline && DRY_RUN=1 bash submit_corpus_evaluation_array.sh datasets/corpus_eval_xhl_gse250346_1p.env base,masking_ratio
```
**Expected** (with the 8 runs trained on 2026-12-05): the table of the 21 rows, then
`not trained: 13, queued or running: 0, evaluated: 0, waiting for eval data: 0, to evaluate: 8`,
`Rows: 1,12-17,28 (at most 8 at a time, one GPU each; inference, group s10396; job corpus0p1_eval_xhl_gse250346_1p)` and
`DRY_RUN: bsub -J corpus0p1_eval_xhl_gse250346_1p\[1\,12-17\,28\]%8 -q inference -G s10396 -n 12 -M 128G ... < evaluate_corpus_ablation_array.lsf`.
If more stage-1 runs have finished, they are among the rows to evaluate. `waiting for eval data` above 0 for corpus
rows comes with a line `Waiting for the evaluation data ...: <reason>`: section 1 has not finished, or its check failed.
A label file that differs from the check only in size or modification time (copied, touched, or written again with
the same contents) is compared by md5 and does not hold the rows back (a `Note: ...` line says so). If the reason is
`corpus_eval_check.json was written for other label files than LABEL_FILE_PATHS (...)` right after section 1 passed,
and prepare_lung_data.py was not rerun, run this line on the farm22 head node and again on the tiger head node, and
report any difference between the two outputs (path, size and modification time of each label file as that cluster
sees it) together with the reason:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/corpus_eval/analysis/ablation/ablation_pipeline && bash -c 'source "$1" && stat -c "%n %s %Y" $LABEL_FILE_PATHS' _ datasets/corpus_eval_xhl_gse250346_1p.env
```

## 4. Submit stage 1 (tiger head node)

The same line without `DRY_RUN=1`:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/corpus_eval/analysis/ablation/ablation_pipeline && bash submit_corpus_evaluation_array.sh datasets/corpus_eval_xhl_gse250346_1p.env base,masking_ratio
```
**Expected:** `Job <ID> is submitted to queue <inference>.` Each element embeds the 360,709 cells on one GPU (bf16, as in
training; the metatoken removed) and computes the metrics on 12 cores: estimated well under 1 h for the 64-gene runs
(UNVERIFIED; the metrics took 10 min off the farm, the 128- and 256-gene arms of stage 4 embed longer). Watch:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && bjobs -w -J "corpus0p1_eval_xhl_gse250346_1p*"
```
Read an element's log (index 1 here):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && L=$(ls -t /nfs/team361/sb75/terra-reproducibility/artifacts/corpus0p1_ablation/eval_xhl_gse250346_1p/logs/eval_*_1.out | head -n 1) && echo "$L" && grep -a -E "^Run |Evaluation data|checked against the run|tokenized cells of|Batch integration over|Embedding with|iLISI:|ASW batch|Saved metrics|Wrote|Already evaluated|not ready|Refusing|Error|ERROR|Successfully completed|Exited with|Max Memory|Run time" "$L" "${L%.out}.err" | cut -c1-300
```
**Expected:** `Evaluation data: .../xhl_gse250346_1p_32_..._knn_16_8704.dataset; output: .../eval_xhl_gse250346_1p/base/base_rep1_<hash>`,
`Evaluation data .../xhl_gse250346_1p_32_..._knn_16_8704.dataset checked against the run (terra_tokenizer_record, input_files).`,
`360709 tokenized cells of 360709 cells in the label files; ...`, `Batch integration over the N labelled cells ...`, one
`Embedding with the metatoken removed at inference (bf16)...`, `Wrote .../evaluation_complete.` and
`Successfully completed.`; a UserWarning that the metatoken is padded at inference (out of the training distribution
for runs trained with it) is expected. An element that reports `not ready`, `Refusing ...` or `The model config does
not match ...` stopped before any evaluation: report it. Note `Max Memory` of the first elements: the jobs reserve
128 GB (the metrics needed 5.8 GB off the farm); if it stays far below 64 GB, pass `EVAL_MEMORY=64G` in later stages.

## 5. Summary (head node, under a minute)

The line runs the summary through bash (the env file finds the campaign's env file by `BASH_SOURCE`), with the current
label files and unassigned label, so that runs evaluated on other data or labels are left out:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/corpus_eval/analysis/ablation/ablation_pipeline && bash -c 'source "$1" && "$ENV_PATH/bin/python" summarize_corpus_evaluation.py --artifact_folder_path "$ARTIFACT_FOLDER_PATH" --eval_artifact_folder_path "$EVAL_ARTIFACT_FOLDER_PATH" --eval_name "$EVAL_NAME" --label_keys $LABEL_KEYS --label_file_paths $LABEL_FILE_PATHS --unassigned_label "$UNASSIGNED_LABEL" --plan_file_path "$PLAN_FILE_PATH" --data_directory_path "$DATA_DIRECTORY_PATH" --eval_corpus_dataset_path "$EVAL_CORPUS_DATASET_PATH" --metatoken_modes $METATOKEN_MODES' _ datasets/corpus_eval_xhl_gse250346_1p.env
```
**Expected:** `Manifest rows: 139; evaluated: 8, not trained: ...`, the rows left out (all listed: not evaluated,
evaluated on other data, incomplete outputs, not trained), `Wrote runs.csv (8 runs), variants.csv, variants_overview.csv
and run_status.csv to .../eval_xhl_gse250346_1p/results, and 1 figures to .../results/figures` (stage 1:
`ablation_masking_ratio_drop.png/.pdf`), then the overview table (NMI, ARI, AMI over the resolution means and at the
best resolution, iLISI_relative, ASW; differences to the base mean). A `WARNING: the evaluations differ in gpu` means
runs were embedded on different GPU models (bf16 numerics; pin `GPU_MODEL` for the rest if so). `WARNING: no base run is
evaluated in drop mode` means the figures have no base yet (e.g. a base element failed or is still running).

## 6. Later stages and reruns

As more runs finish, rerun sections 3-5 with the stage's names (e.g. `metatoken`, `spatial_encoding`,
`sequence_length`) or without ROWS for every trained row: evaluated rows and rows queued in an evaluation array are left
out. Options on the command line (before `bash`):
- `MAX_CONCURRENT=4` (each array has its own limit; `bmod -G s10396 -J "%4" <job id>` changes a running one);
- `RECHECK=1`: also submit evaluated rows; each element re-evaluates its run only if the evaluation is stale (changed
  evaluation code, TERRA version, checkpoint, embedding precision, label files or their contents, or evaluation data
  tokenized again from other silver files) and stops at once otherwise;
- `FORCE_EVAL=1`: evaluate the selected rows again whatever `evaluation_complete` records;
- `EVAL_MEMORY=64G`, `EVAL_CORES=8`, `GPU_MODEL=NVIDIAL40S` (as `lshosts -gpu -w` prints it), `RUN_LIMIT=4:00`,
  `RESERVATION=...`, `EVAL_FP32=1` (fp32 instead of bf16 autocast; alone it applies only to rows not evaluated yet:
  `RECHECK=1 EVAL_FP32=1` evaluates the evaluated rows again in fp32).

If the held-out data change (prepare_lung_data.py rerun: other cells, genes or labels in the silver files), nothing is
evaluated on them until they are tokenized again (files written again with the same contents change nothing: the
readiness test then compares md5s). The submit script lists the corpus rows as waiting for evaluation data
(`corpus_eval_check.json was written for other label files ...`, with the files that differ) and likewise the
mini-corpus rows whose section-7 dataset was made from the old files (`tokenized from other silver files than
LABEL_FILE_PATHS ...`); an evaluation job stops before evaluating (`not ready: ...`, or from evaluate_ablation_run.py
`were tokenized from other silver files`); the summary lists the evaluated rows as `evaluated on other data`. Then, on
the farm22 head node: rerun section 1 (its check fails with `FAIL (e) input files` and removes the check file; let it
run to completion, since a killed re-check can leave the old check file and the removal line refuses the dataset while
it has one), remove the dataset with the removal line of section 1 (farm22 head node), and rerun section 1 (it
tokenizes again); for the mini-corpus rows, remove their datasets made from the old files with the removal line of
section 7 (farm22 head node) and rerun section 7. Then submit sections 3-4 on the tiger head node with `RECHECK=1`:
every evaluated row is evaluated again (`evaluation_complete` records the md5 of the label files and of the dataset's
record of its input files).

## 7. Later: the mini-corpus rows (68-139) (farm22 head node, 22 jobs of 200 GB, 6 at a time)

Once the mini-corpus is built and tokenized (FARM_minicorpus.md, steps 3-5), the lung data are tokenized with the same
22 mini-corpus tokenizations (plan, factor copy, gcrd constants, pinned code: datasets/corpus_eval_xhl_gse250346_1p_minicorpus.env).
First get the mini-corpus factor report: the job of section 1 with `CONFIG_ONLY=1` runs only the config check and the
reports, and leaves the dataset and its check file as they are (a few minutes):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/corpus_eval/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/ablation/corpus_eval && bsub -n 2 -M 32GB -R "select[mem>32GB] rusage[mem=32GB] span[hosts=1]" -W 2:00 -env "all,EVAL_ENV_FILE_PATH=datasets/corpus_eval_xhl_gse250346_1p.env,CONFIG_ONLY=1" < tokenize_corpus_eval_data.lsf
```
Read its log with the log line of section 1 once it has ended: the `REPORT mini-corpus factors` lines (and the `no
factor row:` and `no finite positive <column>:` lines) list the genes of the lung panel without a factor row, which stop
the factor-normalized tokenizations, and those with NaN factors, which give NaN values (the evaluation then stops on
non-finite embeddings); decide on a fill before tokenizing. The jobs share `DATA/cache/xhl_gse250346_1p/<tokenization>`
with the lung ablation campaign's tokenization, and two arrays of this line would delete each other's files, so the
line submits only if bjobs on farm22 lists no unfinished lung_tokenize or corpus0p1evalmini_tokenize job (in any state)
and refuses if bjobs fails. To resubmit failed elements, rerun the line once the array has ended; finished datasets are
skipped:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/corpus_eval/analysis/ablation/ablation_pipeline && if { bjobs -o stat -noheader -J "lung_tokenize*" 2>&1 || true; } | grep -q -v -E "^(DONE|EXIT)$|is not found|No unfinished job|^$" || { bjobs -o stat -noheader -J "corpus0p1evalmini_tokenize*" 2>&1 || true; } | grep -q -v -E "^(DONE|EXIT)$|is not found|No unfinished job|^$"; then echo "a lung_tokenize or corpus0p1evalmini_tokenize job is unfinished (or bjobs failed): wait"; else bash submit_tokenization.sh datasets/corpus_eval_xhl_gse250346_1p_minicorpus.env standard; fi
```
**Expected:** `Tokenizations (standard): 1,2,...,22; gene sets: all_genes` and one array
`corpus0p1evalmini_tokenize_standard[1,2,...,22]%6` (logs in `.../eval_xhl_gse250346_1p/minicorpus_tokenization/logs`). The
datasets are named `.../xhl_gse250346_1p_32_<norm methods>_knn_10_<size>_tiesbytie_break_mean_detected[...].dataset`,
next to the lung campaign's `..._tiesbymean_...` datasets. When they exist and the mini-corpus rows are trained, sections
3-5 evaluate them like the corpus rows (the submit script and each element check that the silver files the dataset's
ablation_provenance.json records are the label files as they are now; each element also checks the dataset's TERRA
record and ablation_provenance.json against the run's mini-corpus dataset).

If the silver files change after this section (section 6), the rows of the datasets made from the old files wait for
their evaluation data, and a rerun of the line above stops on those datasets (`exists, but was not made from the
current inputs`). The line below (farm22 head node) removes exactly those of the 22 datasets whose recorded silver
files are not the label files as they are now (evaluate_ablation_run.input_file_problem; the paths come from the
evaluation-data rule, so the lung campaign's datasets and the corpus-layout dataset are never touched), and refuses
while bjobs lists an unfinished corpus0p1evalmini_tokenize job or fails; then rerun the line above:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/corpus_eval/analysis/ablation/ablation_pipeline && if { bjobs -o stat -noheader -J "corpus0p1evalmini_tokenize*" 2>&1 || true; } | grep -q -v -E "^(DONE|EXIT)$|is not found|No unfinished job|^$"; then echo "a corpus0p1evalmini_tokenize job is unfinished (or bjobs failed): wait"; else bash -c 'source "$1" && "$ENV_PATH/bin/python" -c "import csv, shutil, sys; from corpus_ablation_utils import eval_dataset_paths; from evaluate_ablation_run import input_file_problem; labels = sys.argv[6:] or sys.exit(\"ERROR: LABEL_FILE_PATHS is empty: nothing removed\"); rows = [row for row in csv.DictReader(open(sys.argv[1]), delimiter=\"\t\") if row[\"source\"] == \"minicorpus\"]; paths = sorted(set(eval_dataset_paths(rows, *sys.argv[2:6]).values())); stale = [path for path in paths if path.is_dir() and input_file_problem(path, labels) is not None]; [(print(\"removing\", path, \"(made from other silver files)\"), shutil.rmtree(path)) for path in stale]; print(len(paths), \"mini-corpus datasets of the lung data,\", len(stale), \"removed\")" "$ARTIFACT_FOLDER_PATH/manifest.tsv" "$PLAN_FILE_PATH" "$DATA_DIRECTORY_PATH" "$EVAL_NAME" "$EVAL_CORPUS_DATASET_PATH" $LABEL_FILE_PATHS' _ datasets/corpus_eval_xhl_gse250346_1p.env; fi
```
**Expected:** a `removing ...` line per removed dataset, then `22 mini-corpus datasets of the lung data, N removed`.
