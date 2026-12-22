# Pre-registered metatoken integration test (farm)

Does training TERRA with the batch metatoken make the embeddings of new sections integrate better? The test embeds
fixed cell sets with the 9 corpus0p1 checkpoints of the metatoken category (no_metatk = A0, base = A1,
metatoken_dropout = A2; seeds 1000/2000/3000) under registered inference modes, scores them with registered metrics and
answers two claims with one primary test each: X (cross-assay: Cervilla et al. CosMx 1K vs Xenium Multi-Tissue, contrast
`cervilla_cosmx_vs_mt`) and P (within Xenium, cross-panel: held-out xhs1000 Prime 5K vs xhs1009 256-gene sections,
`h2_5k_vs_256`). The design, the rules and every interface are in `metatoken_testbeds/registry.yaml` (and the
pre-registration commits R0, R1, R2 that set its status); this file is the order of the farm steps.

- **Branch:** terra-reproducibility `review/metatoken-integration`. Jobs run from its export
  `/nfs/team361/sb75/review_exports/metatoken_integration` (`E` below); the shared checkout is only fetched, never pulled.
- **Clusters:** GPU jobs on tiger (`-q inference -G s10396`), CPU jobs on farm22 (`-q normal -G team361`). LSF cannot
  chain jobs across the two clusters: completeness files (`record.json`, `complete_<stage>.json`) and submit scripts
  that submit only what is ready replace job dependencies.
- **Reading rule:** no A1/A2 metric value is looked at before R2. The metric logs of token runs print no values, and
  the verdict stage refuses before `status: calibrated`.
- **Values:** every shell step reads `analysis/inference/metatoken_integration.env` (MI_ROOT, REGISTRY_FILE_PATH,
  MANIFEST_FILE_PATHS, the corpus and Cervilla paths, TERRA_EVAL_SRC, EXPECTED_TERRA_COMMIT, GPU_MODEL; it sources
  `datasets/corpus_sub0p1pct.env`).
- Every command is one line with single spaces. Not run on the farm yet: runtimes, memory and storage are estimates
  (UNVERIFIED); read `Run time` and `Max Memory` in the first logs. On `TERM_MEMLIMIT`, resubmit with double memory.

## 0. Export the branch (head node, seconds)

```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && E=/nfs/team361/sb75/review_exports/metatoken_integration && mkdir -p $E && git archive origin/review/metatoken-integration analysis/inference analysis/ablation/ablation_pipeline analysis/data_preparation analysis/tokenization/create_tokenized_dataset.py config/cell-graph-tokenizer | tar -x -C $E && git rev-parse origin/review/metatoken-integration > $E/REPRO_COMMIT && echo "exported $(cat $E/REPRO_COMMIT)"
```
**Expected:** `exported <commit>` (the head of `origin/review/metatoken-integration`). Rerun this line after every
registration commit (R0, R1, R2) before the next step: the jobs record `REPRO_COMMIT`.

## 1. Phase-0 checks (read-only; before R1)

**Farm checks** (farm22, interactive, 8 cores, 32 GB; the corpus scan takes minutes with 8 workers, UNVERIFIED):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && E=/nfs/team361/sb75/review_exports/metatoken_integration && bsub -Is -G team361 -q normal -n 8 -M 32000 -R "select[mem>32000] rusage[mem=32000] span[hosts=1]" /nfs/team361/sb75/.venvs/terra/bin/python -B $E/analysis/inference/metatoken_farm_checks.py --scan_workers 8 --report_json $E/farm_checks_report.json
```
**Expected:** per check a block of facts, then the R1 proposal block (`r1:` with `h2_label_key`, `town_labelled_sections`,
`town_embed_cap_zero`, `ref_list`, `h2_match`, ...), the SUMMARY and `Report: .../farm_checks_report.json (sha256 ...)`:
- `GO terra` (the f025864e export with `inference/infer.py`, I-1);
- `GO runs` (9 runs with the expected tokens, pad ratios, seeds, epochs; I-2: gt_type combined, count_encoding mlp,
  nz_spc, n_special_values 1448; the I-2 settings line and `training_genes.json in the run folder: none`);
- `GO dictionaries` twice (the runs' dictionary is the corpus record's; I-3 prints the three sha256, the corpus record's
  include_special_tokens True, special_tokens, storage_format compact, n_neighs 16, model_input_size 8704, spt_batch 106,
  subtract and the value range); a `WARN dictionaries` about the /nfs copy is informative (the new jobs use the runs'
  dictionary);
- `GO composition`, `GO tokens` (P0-1: T-own / REF / MATCH rows trained, H1 / H2 / borrowed rows untrained), `GO borrow`
  (C0: the 12 Cervilla slots `spv_1022_batch38..49` untrained in all 6 token runs), `GO labels` (P0-3, P0-6),
  `GO slides` (P0-5), `GO corpus` (P0-10: batch_value `List(int32)`), `GO rows`;
- `regions` (P0-13), as in the regions run below: the outcome for the xhs1000 sections with repeated cell ids or
  duplicated rows and for any testbed section to verify first (an overlay without close pairs, a metadata conflict, two
  outputs side by side, close pairs alone); the proposal block lists the exclusions under `regions_exclusions` and the
  sections to plot first under `regions_to_verify`. The regions run on the R0 tables (job 470563,
  `r1.regions_report_sha256`) gave `FAIL regions` for the H2 primaries 1009_batch8/9, `WARN regions` with an R1
  proposal for 1022_batch30 and the town bridges 1011_batch12/13, and a `WARN` to verify for 1009_batch2. On the R1
  tables (an export of the R1 candidate or later) the sections that R1 took out of the testbeds (amendments B1, B2,
  B5) are INFO without a proposal, and 1009_batch2 stays a `WARN` to verify (the MATCH_256 token of 1009_batch6/7,
  kept by B4);
- WARN lines are decisions (e.g. P0-7 duplication `CONFIRMED`, unlabelled T-own D3/D14 sections, `pending: R1-f
  Cervilla` until the Cervilla data exist); `FAIL packages` if harmonypy is missing (open question U1).

**Regions** (P0-13; farm22, interactive, 2 cores, 8 GB: one section at a time, it reads only a few obs columns, the
obs names and `obsm['spatial']` of the 159 silver sections, never X; it builds one 16-neighbour graph for a section
with several regions or repeated cell ids, and every other section gets an 8-nearest-neighbour query for the close
pairs. A synthetic 300,000-cell section took 1.7 s with one region and 2.3 s with 150,000 repeated cell ids overlaid,
0.7 GB, locally; the queries of the 2.5 M cells of the 159 sections take seconds; on the farm a few minutes in all,
mostly reading the files, UNVERIFIED). It runs alone, without the runs, the corpus scan or any other check, and writes
its own report. The check is not in the R0 export (317626bb: `unknown checks ['regions']`): once the regions commit
is on `origin/review/metatoken-integration`, rerun step 0 first. The line prints the exported and the branch commit
and stops there if the export lacks the check:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && E=/nfs/team361/sb75/review_exports/metatoken_integration && echo "export $(cat $E/REPRO_COMMIT), branch $(git rev-parse origin/review/metatoken-integration)" && grep -q "def check_regions" $E/analysis/inference/metatoken_farm_checks.py && bsub -Is -G team361 -q normal -n 2 -M 8000 -R "select[mem>8000] rusage[mem=8000] span[hosts=1]" /nfs/team361/sb75/.venvs/terra/bin/python -B $E/analysis/inference/metatoken_farm_checks.py --checks regions --report_json $E/farm_checks_regions.json
```
**Expected:** `export <commit>, branch <commit>` (the same commit), then the `regions (P0-13)` block, then a line per
dataset: the usable acquisition keys, the evidence its sections were audited by, where the cell ids come from, how many
sections repeat ids and how many hold duplicated rows (and how many rows), the sections with 1 / 2 / 3+ regions and the
strays:
- xhs1022, xhs1010, xhs1011: the obs names `XETG<n>__<slide>__<region folder>` (`audited by the output folder in the
  obs names`); xhs1010 / 1011 also `xenium_id` and `Xenium slide number` + `Xenium region number2`, unless these hold
  placeholders such as `nan` / `MISSING` (the xhs1011 bronze object has them), which count as missing;
- xhs1000: no obs-name key, because its names are `<Xenium cell id>_<sample>` without the output folder. Only
  `xenium_id`, `Xenium slide number` + `Xenium region number2` and the repeated cell ids (`original_cell_id`) decide:
  `audited by metadata columns + repeated cell ids 39` (a section whose sheet columns hold only placeholders is listed
  as unauditable instead, with its count of repeated ids). The columns come from the sample sheet, one value per sample:
  a second Xenium output filed under the sample shows the same value, and only its repeated cell ids (Xenium numbers
  the cells of every output from the start) show it;
- xhs1009: the `slide_id` / `section_id` columns (and the obs names if they carry the output folder).

Duplicated rows come first: a row at the position of an earlier row (every coordinate equal), or a copy of a repeated
cell id within 1 um of its first copy. TERRA's graph holds such a cell twice. They have their own verdict and never
count as an overlay: >= 1 % of the rows of an H2 primary FAIL, of another testbed section WARN, with the proposal
`drop its <n> duplicated rows (rebuild the silver section with one row per position), or exclude: ...`; fewer, or
outside the testbeds, are INFO. A section's `duplicated rows:` line says how many repeat the earlier row's cell id and
which acquisition values differ from the earlier row's (other sheet values on every copy: a per-cell join of the
sample sheet, not a second region). Everything else uses the distinct rows only. The output folder in the obs names
outranks the sheet columns: where it shows no overlay, a sheet column that says overlay (e.g. `xenium_id` split into
interleaved values inside one output) is a metadata conflict, `WARN regions <section> (<roles>): metadata conflict:
...` (verify; no proposal). The copies of repeated cell ids are counted within one value of the acquisition keys that
split a section, so two outputs that the obs names tell apart (each numbering its cells from the start) form no copy
groups, whatever the row order of the file (INFO `across the values of obs_names only`).

Each dataset line is followed by its close pairs, which need no metadata:
`xhs<d> close pairs: s <spacing> (<n> sections with coordinates, <k> not comparable); close share median .., 90th
percentile .., max .. (<section>); geometry outliers ..; clusters ..; not comparable ..`. s is the dataset's usual
spacing: the median over its sections of the section median nearest-neighbour distance d1, in the unit of the
coordinates (about 10 for micrometres, UNVERIFIED); a cell is close if another cell lies within 0.25 s. A section is
comparable with its dataset only if its own spacing (the median distance to its 8th nearest cell, which an overlay of
two tissues moves by about 1/sqrt(2)) is 0.5-2 x the dataset's; outside that range its coordinates are in another
unit (e.g. 4.7 x: Xenium pixels instead of um) or its tissue is far denser or sparser, and its close pairs say nothing
either way (`close pairs not comparable`; a testbed section WARNs: verify its coordinates). Real cell centroids never
nearly coincide, so the median close share should be near 0 (UNVERIFIED). A second tissue laid over the first in one
frame gives the cells where they overlap a close partner at a rate of a few percent (1 - exp(-rho pi r^2) for the
foreign density rho and r = 0.25 s). A geometry outlier (a section, one region of a key, or the mixed cells of a key)
has >= 5 close cells and a close share >= 0.01 and >= 4 x its dataset's median. A cluster is a disc of 15 s around a
close cell with >= 20 close cells and a close share >= 0.02 (and >= 4 x the median). Detection floor (UNVERIFIED on real
tissue): the whole-section share flags an overlay of roughly 10-20 % of the cells or more, a cluster a compact second
output of a few hundred cells over one part; a thin second output spread over the whole frame below both stays
unseen. If s exceeds about 16 um, 0.25 s exceeds the 4-5 um between the nuclei of dense tissue, so a dense infiltrate
can make close pairs too: plot such a section before reading it as an overlay.

Then a line per section worth a look (several regions, repeated cell ids, duplicated rows, a conflict, border contact,
strays, unauditable, a slide hint that splits it, close pairs: an outlier, a cluster, not comparable) with its status
and its findings (e.g. `WARN (overlay, duplicated rows)`), each with a `close pairs:` line (its close share and close
cells against the dataset median, its median d1 in units of s, its spacing against the dataset's, a cluster; for an
overlaid section also the close pairs of the deciding key's mixed cells, those with >= 25 % foreign neighbours, and of
its best region, and the corroboration), the `R1 proposal (P0-13)` and `verify (P0-13)` lines, the SUMMARY and
`Report: .../farm_checks_regions.json (sha256 ...)`. How to read them:
- The foreign-neighbour fraction is, for an acquisition key, the share of a cell's 16 graph neighbours (those with a
  region) that lie in another region, averaged over the cells. For the cell ids it is the same among the cells of the
  copy groups only (a cell with a unique id stays out: its output is unknown), so it is printed with their number and
  their share of the section: `foreign-neighbour fraction 0.344 among the 600 cells of the copy groups, 66.7% of the
  section's 900 cells`.
- `close pairs corroborate`: the section, the deciding key's mixed cells or one of its regions (any copy group,
  whatever the row order of the file) is a geometry outlier: cells sit on cells of another tissue, so the overlay is
  real, and only then the verdict says `its neighbourhoods mix tissues`.
- `close pairs do NOT corroborate (...)`: the key says overlay, but none of its >= 500 mixed cells has a close pair,
  so an overlay is unlikely. The section WARNs to verify (never FAILs; the R1 proposal applies only if the plot
  confirms an overlay). For the cell ids the hint is two outputs side by side, mixed by the row order of the file (copy
  1 / copy 2 follow the rows, not the outputs); for an acquisition key, interlocking or side-by-side pieces whose core
  boxes overlap. Plot the section coloured by the key.
- `close pairs cannot judge (<m> mixed cells, fewer than 500)` and `close pairs not comparable (...)`: the core-box
  rule alone decides (FAIL / WARN as an overlay); plot it before deciding.
- A border contact (core-box overlap < 0.3) whose mixed cells are close-pair outliers is a partial overlay: `(below
  0.3), but the cells where they mix sit on cells of the other region: a partial overlay`, FAIL / WARN as an overlay.
- Repeated cell ids whose copy groups lie apart are two outputs side by side. In a testbed section where they hold
  >= 10 % of the cells: `WARN regions <section> (<roles>): two Xenium outputs side by side ...: verify that both outputs
  belong to the sample` (claim P is donor-matched: another region or donor changes the cells the section holds), no
  proposal; otherwise INFO.
- A geometry outlier or a cluster without metadata evidence in a testbed section is
  `WARN regions <section> (<roles>): geometry suggests overlaid tissue: verify (...)` with no exclusion proposal; plot
  it. Outside the testbeds it is INFO.
- 1022_batch30: 2 regions under obs_names (slides 0056853 and 0056865, about 22,069 and 19,248 cells), a core-box
  overlap near 1, a foreign-neighbour fraction far above the 0.01 threshold (0.276 on the farm), `close pairs
  corroborate` (1,510 close of 20,696 mixed cells on the farm) and the labels per region. On the R0 tables it was
  `WARN regions` with the line
  `R1 proposal (P0-13): 1022_batch30: exclude: embed_cap 0 in xhs1022_sections.tsv; drop it from xhs1022_tg4`; R1
  applied it (amendment B2), so on the R1 tables it is INFO among the contaminated sections outside the testbeds
  (`xhs1022 excluded`), without a proposal.
- xhs1000: the harmonization of its bronze object logged duplicate obs names in 11 samples, so expect repeated cell ids
  in 1000_batch2 and 1000_batch6 (H2 primaries), 1000_batch8, 10, 14, 20, 25, 33 (town), 1000_batch22 and 30 (h2
  descriptive, embed_cap 0) and 1000_batch32 (no role). The `copy pairs:` of the cell-ids line say what they are: at
  the same position = duplicated rows (the verdict above: below 1 % of the rows they are INFO, so a few duplicates do
  not FAIL 1000_batch2 / 1000_batch6), apart = a second Xenium output. Its copy groups overlaid give `FAIL regions` for
  1000_batch2 / 1000_batch6 if the close pairs corroborate or cannot judge (report it before R1), `WARN` to verify if
  they do NOT corroborate (1000_batch6 is BK18's only 5K primary section: plot it first), `WARN regions` with an R1
  proposal for the town sections, and INFO for 22, 30 and 32; copy groups apart give the side-by-side verdict above.
  1000_batch22 holds 32,597 cells, about twice the usual: a second output whose ids do not repeat the first's shows only
  in its close pairs (INFO: h2 descriptive). The run on the R0 tables (job 470563) found all 39 xhs1000 sections clean,
  one `xenium_id` region each: the repeated cell ids are 1-5 stray cells of other outputs per section (1000_batch6
  none).
- `INFO regions` lists contaminated sections outside the testbeds, duplicated rows below 1 % (or outside the testbeds),
  conflicts and close pairs outside the testbeds, border contact (regions that touch: a fraction >= 0.01 with a core-box
  overlap < 0.3 and no close pairs among the mixed cells), repeated cell ids without an overlay (with the share of the
  cells in copy groups and the close share), stray cells (e.g. 1022_batch23 and 1022_batch26: a few cells named after
  other regions), and slide-hint columns that split sections, with the testbed sections and their roles named
  (reported only, never decisive, e.g. an anatomical `region`).
- The unauditable sections are one WARN line, testbed sections first, each with its roles and close pairs.
- A town bridge (town_role bridge_conditional) counts as a testbed section: an overlay there WARNs with an R1 proposal
  (drop the bridge, replace its SWAP token). The R0 tables had two, 1011_batch12 / 13 (xhs1022 0-3 confirmed as their
  halves), and both WARNed as overlays of two regions of slide 0056918; R1 ended both bridges (amendment B5), so the R1
  tables have none and 1011_batch12 / 13 are INFO.
- The 12 Cervilla sections are not in this silver index. prepare_cervilla_data.py builds each from one source (a
  Xenium bundle or one CosMx slide), so each holds one acquisition frame; the step-5 overlap check is a different test
  (copies of corpus files).

Meaning: GO = no testbed section holds overlaid acquisition regions, duplicated rows of >= 1 % or a metadata conflict,
and none needs a plot (the GO line says how many sections rest on metadata columns and repeated cell ids only, and the
detection floor of the close pairs); WARN = a testbed section holds an overlay or duplicated rows (decide at R1: the
proposal line names the exclusion or the fix), needs a plot first (`verify`: an overlay without close pairs, a conflict,
two outputs side by side, close pairs alone or not comparable; no proposal; the R1 block lists them under
`regions_to_verify`), or sections cannot be audited from their metadata (listed); FAIL = an H2 primary section (claim P
data) holds an overlay (corroborated, or the close pairs cannot judge) or >= 1 % duplicated rows: report it before R1;
INFO = recorded, no decision. Report the SUMMARY lines, the close-pairs line of each dataset and the sha256.

**I-4** (tiger head node): the GPU models of the inference queue (pick one for all 15 jobs) and the free space for
about 60 GB of fp16 embeddings (UNVERIFIED):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && bqueues -l inference | grep -A2 -E "^HOSTS|^ *HOSTS"; lshosts -gpu -w 2>/dev/null | awk 'NR==1 || /NVIDIA/' | head -60; df -h /nfs/team361 | tail -1
```
**P0-9** (any head node): the package versions of the farm venv, and a harmonypy smoke test if it is installed:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && /nfs/team361/sb75/.venvs/terra/bin/python -c "import importlib.metadata as m; names = {d.metadata['Name'].lower().replace('_', '-') for d in m.distributions()}; print({d: (m.version(d) if d in names else 'MISSING') for d in ('scib-metrics', 'harmonypy', 'scvi-tools', 'jax', 'jaxlib', 'pynndescent', 'scanpy', 'anndata', 'torch', 'datasets', 'numpy')})" && /nfs/team361/sb75/.venvs/terra/bin/python -c "import numpy as np, pandas as pd, harmonypy as hp; x = np.random.default_rng(0).normal(size=(200, 10)); x[100:] += 3; h = hp.run_harmony(x, pd.DataFrame({'b': ['a'] * 100 + ['c'] * 100}), ['b'], random_state=0); print('harmonypy ok', np.asarray(h.Z_corr).shape)"
```
**Expected:** the versions (scib-metrics at most 0.5.6 on Python 3.10), then `harmonypy ok (10, 200)` or `(200, 10)`; a
`ModuleNotFoundError: harmonypy` instead is open question U1. Report all four outputs for R1.

## 2. Tests (optional, farm22, about 10 min each, UNVERIFIED)

The offline tests with the farm venv (Python 3.10). A: TERRA f025864e on PYTHONPATH (end to end on a tiny fixture it
builds); B: no TERRA; C: the campaign's TERRA 3a620d7 for the tokenization part:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && E=/nfs/team361/sb75/review_exports/metatoken_integration && git archive $(cat $E/REPRO_COMMIT) config/bronze_to_silver | tar -x -C $E && cd $E/analysis/inference && mkdir -p ../../logs/inference/metatoken_integration && bsub -G team361 -q normal -n 4 -M 16G -R "select[mem>16G] rusage[mem=16G] span[hosts=1]" -W 2:00 -o ../../logs/inference/metatoken_integration/test_A_%J.out -e ../../logs/inference/metatoken_integration/test_A_%J.err "PYTHONPATH=/nfs/team361/sb75/retok_checks/review_panel_subsampling/terra_f025864e/src /nfs/team361/sb75/.venvs/terra/bin/python test_metatoken_inference.py"
```
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/inference && mkdir -p ../../logs/inference/metatoken_integration && bsub -G team361 -q normal -n 4 -M 16G -R "select[mem>16G] rusage[mem=16G] span[hosts=1]" -W 2:00 -o ../../logs/inference/metatoken_integration/test_B_%J.out -e ../../logs/inference/metatoken_integration/test_B_%J.err "/nfs/team361/sb75/.venvs/terra/bin/python test_metatoken_metrics.py && /nfs/team361/sb75/.venvs/terra/bin/python test_metatoken_decision.py"
```
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/inference/metatoken_integration && bsub -G team361 -q normal -n 4 -M 16G -R "select[mem>16G] rusage[mem=16G] span[hosts=1]" -W 2:00 -o ../../../logs/inference/metatoken_integration/test_C_%J.out -e ../../../logs/inference/metatoken_integration/test_C_%J.err "PYTHONPATH=/nfs/team361/sb75/terra_corpus_ablation/src /nfs/team361/sb75/.venvs/terra/bin/python ../../data_preparation/test_cervilla_platform_data.py && PYTHONPATH=/nfs/team361/sb75/terra_corpus_ablation/src /nfs/team361/sb75/.venvs/terra/bin/python test_prepare_cervilla_data.py --corpus_config /nfs/team361/sb75/terra_corpus_ablation/configs/model/hst_corpus_110m/hst_corpus_110m_knn10_seq256.yaml && PYTHONPATH=/nfs/team361/sb75/terra_corpus_ablation/src /nfs/team361/sb75/.venvs/terra/bin/python test_corpus_eval.py --corpus_config /nfs/team361/sb75/terra_corpus_ablation/configs/model/hst_corpus_110m/hst_corpus_110m_knn10_seq256.yaml"
```
**Expected:** each `.out` ends with `All N checks passed.` (one line per script) and `Successfully completed.`: A 306;
B 159, then 70; C 51, 80, then 140 (as run locally on Python 3.11; the counts can only differ by SKIP lines). The A
test's farm-check part needs `config/bronze_to_silver` (added to the export by its line). Report a FAIL line.

## 3. Cervilla download (C2; farm22 head node, long queue, unattended)

It downloads 34.45 GB from Zenodo (11 zips, md5-checked, resumable; HTTP 403/429 stop the run: rerun later):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && E=/nfs/team361/sb75/review_exports/metatoken_integration && cd $E/analysis/data_preparation && mkdir -p ../../logs/data_preparation/download_cervilla_platform_data && bsub < download_cervilla_platform_data.lsf
```
**Expected:** `Job <ID> is submitted to queue <long>.`; the log ends with the md5 of each zip OK, the extracted members
and `Successfully completed.` (UNVERIFIED: hours). Report `Zenodo refused (HTTP ...)` or an md5 mismatch.

## 4. Inspect (C3; farm22 head node, about 15 min, UNVERIFIED)

```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/data_preparation && bsub -G team361 -q normal -n 2 -M 32G -R "select[mem>32G] rusage[mem=32G] span[hosts=1]" -W 2:00 -o ../../logs/data_preparation/download_cervilla_platform_data/inspect_%J.out -e ../../logs/data_preparation/download_cervilla_platform_data/inspect_%J.err "/nfs/team361/sb75/.venvs/terra/bin/python -u download_cervilla_platform_data.py --output_directory_path /nfs/team361/sb75/DATASETS/bronze/cervilla_platforms --inspect"
```
**Expected:** `inspect/inspect_report.{txt,json}` and `inspect/cosmx_fov_table.tsv` under the bronze folder: per Xenium
section the panel design (hMulti_v1 x6, hAtlas_v1.1 x3), cells, genes, segmentation; per CosMx slide the px -> mm slope
(0.00012028; off by more than 1 % is listed as a px -> mm problem) and intercept, the FOV -> tumour table (40-58 FOVs per
tumour, problems listed) and the FOVs to review (assigned to one rule but partly in the area of an overlapping one; not
blocking); the shared-area QC per tumour, with the CosMx reference minimum of the tumour's rule (as in the authors'
alignment), the minimum of its assigned FOVs and their offset. The user reviews `cosmx_fov_table.tsv` and, if needed,
writes the override TSV for step 5.

## 5. Prep, labels, overlap check (C4; farm22 head node; job 730153 ran 66 min)

The labels are fixed here, before any model output is read:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/ablation/corpus_eval && bsub -env "all,EVAL_ENV_FILE_PATH=datasets/corpus_eval_cervilla_xc_3p.env" < prepare_cervilla_data.lsf
```
**Expected:** the 12 silver files `silver/cervilla_xc_3p/cervilla_xc_3p_<section>.h5ad`, `cervilla_xc_3p_sections.json`,
`cervilla_xc_3p_label_qc.tsv`, `cervilla_xc_3p_overlap_check.tsv` (no flags) and `cervilla_xc_3p.done` last. The user
reviews the label QC and the overlap TSV; its first row (section `*`, not a flag) notes that the CosMx sections are
tumour subsets of whole slides, so a slide-level corpus copy would fall outside the size window. An overlap flag exits 1
without `.done`: report it. If step 4 needed an
override TSV of the FOV -> tumour assignment, the prep line passes it instead:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/ablation/corpus_eval && bsub -env "all,EVAL_ENV_FILE_PATH=datasets/corpus_eval_cervilla_xc_3p.env,COSMX_FOV_OVERRIDES=/nfs/team361/sb75/DATASETS/bronze/cervilla_platforms/inspect/cosmx_fov_overrides.tsv" < prepare_cervilla_data.lsf
```
A prep job that ended during the overlap check (e.g. `TERM_RUNLIMIT`) resumes with the check only:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/ablation/corpus_eval && bsub -q long -W 48:00 -env "all,EVAL_ENV_FILE_PATH=datasets/corpus_eval_cervilla_xc_3p.env,PREP_EXTRA_ARGS=--overlap_only" < prepare_cervilla_data.lsf
```
The reader (head node, seconds): the status of the newest prep job, its prep lines and `.err` tail, the outputs, the
sections JSON (cells, genes, shared area, the R1-c and R1-d inputs), the label QC in full and a summary of the overlap
TSV. It reads no silver `.h5ad` file:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && bash -c "$(git show origin/review/metatoken-integration:analysis/inference/read_cervilla_prep.sh)"
```
The label-QC diagnostic (head node, read-only; about 5 min: job 905746 ran 288 s, 1.6 GB), for the label decision
before step 6 (SPEC 9.4: at most one documented revision, from QC only; made on 2026-12-17, below) and, after the
revision, as its check. `diagnose_cervilla_labels.py` recomputes the labels from the silver counts with the label
functions of the export (V0 self-check with the export's rule, named in the V0 line: the per-cell call if
`cervilla_labels.py` has `final_classes` (amendment B7), else the R0 cluster majority; exit 3 if the stored labels or
their provenance do not reproduce), decomposes the Unassigned cells, reports marker detection and the stored Leiden
clusters, and counts the strata of the four Cervilla contrasts with the builder's selection, for the stored labels (D)
and the candidate revisions (E). It reads no model output and writes only to
`/nfs/team361/sb75/review_exports/metatoken_label_diagnostic` (the two fetched files, `FETCHED_COMMIT`, `logs/` and a
JSON per job). The line copies the script and its `.lsf` from the fetched branch into that folder and submits from
there:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && if { bjobs -o stat -noheader -J diagnose_cervilla_labels 2>&1 || true; } | grep -q -v -E "^(DONE|EXIT)$|is not found|No unfinished job|^$"; then echo "a diagnose_cervilla_labels job is unfinished (or bjobs failed): wait"; else T=/nfs/team361/sb75/review_exports/metatoken_label_diagnostic && C=$(git rev-parse origin/review/metatoken-integration) && mkdir -p $T/logs && git show $C:analysis/ablation/ablation_pipeline/diagnose_cervilla_labels.py > $T/diagnose_cervilla_labels.py && git show $C:analysis/ablation/ablation_pipeline/diagnose_cervilla_labels.lsf > $T/diagnose_cervilla_labels.lsf && echo $C > $T/FETCHED_COMMIT && cd $T && echo "fetched $C into $T (export REPRO_COMMIT $(cat /nfs/team361/sb75/review_exports/metatoken_integration/REPRO_COMMIT))" && bsub < diagnose_cervilla_labels.lsf; fi
```
Its reader (seconds; rerun until it shows `Successfully completed.` and the `=== END DIAGNOSE CERVILLA LABELS` line):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && T=/nfs/team361/sb75/review_exports/metatoken_label_diagnostic && echo "fetched commit $(cat $T/FETCHED_COMMIT 2>/dev/null)" && { bjobs -a -J diagnose_cervilla_labels 2>&1 | tail -n 3; O=$(ls -t $T/logs/diagnose_cervilla_labels_*.out 2>/dev/null | head -n 1); if [ -z "$O" ]; then echo "no diagnose_cervilla_labels .out in $T/logs yet"; else echo "== $O"; grep -E "^FETCHED_COMMIT|Successfully completed|Exited with|TERM_|Max Memory|Run time" "$O"; sed -n "/^=== DIAGNOSE CERVILLA LABELS/,/^=== END DIAGNOSE CERVILLA LABELS/p" "$O"; echo "== ${O%.out}.err (last 25 lines)"; tail -n 25 "${O%.out}.err"; fi; }
```
**Outcome (job 905746, 2026-12-17, on the export of e9a73020; no model output read):** V0 SELF-CHECK PASS on 2,619,061
cells, exit 0. D (the R0 labels): `cervilla_cosmx_vs_mt` 3 of 3 [Breast 6, Colorectal 5, Lung 8], 19 strata, 29,640
scored cells; E R1 (call-only): 3 of 3 [Breast 6, Colorectal 6, Lung 8], 20 strata, 28,008 scored cells, testable. The
rule the user approved before the report was read (exit 3: stop; else call-only if E R1 is testable with at least as
many strata as D; else keep the R0 labels) adopted call-only: registry amendment B7, the one revision of SPEC 9.4
(`cell_class` = the per-cell call; the Leiden clusters are stored for QC only). It reruns the prep (below) and the
tokenization (step 6), in this order:

a. Back up the reviewed step-5 side outputs of job 730153 (2026-12-16): the sections JSON, the label QC, the overlap
TSV and `.done` (done on 2026-12-17). It must run before the prep rerun, which removes `.done` first and overwrites the
other outputs. The rerun also replaces the 12 R0 silver files; their md5s stay in the backed-up `.done`:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && D=/nfs/team361/sb75/review_exports/metatoken_label_diagnostic && K=$D/reviewed_r0_labels && if [ -e $K/cervilla_xc_3p.done ]; then echo "backup exists in $K: not overwritten"; else mkdir -p $K && cd /lustre/scratch126/cellgen/lotfollahi/DATASETS/silver && cp -p cervilla_xc_3p_sections.json cervilla_xc_3p_label_qc.tsv cervilla_xc_3p_overlap_check.tsv cervilla_xc_3p.done $K/ && echo "copied to $K"; fi && cd $K && sha256sum cervilla_xc_3p_sections.json cervilla_xc_3p_label_qc.tsv cervilla_xc_3p_overlap_check.tsv cervilla_xc_3p.done $D/diagnose_cervilla_labels_905746.json
```
**Expected:** `copied to .../reviewed_r0_labels` on 2026-12-17; any rerun prints `backup exists in ...: not
overwritten`; then always the same five sums:
`53783d171699abe33b227a5bac28f18d48a5a539dd2b8d639a08a632ed8071c7` cervilla_xc_3p_sections.json,
`98109129f422abf18c72a65b4a4e3442e8c5e31eef1392a1d8fe847dae1108b8` cervilla_xc_3p_label_qc.tsv,
`91109bafa138de1136b76d77cf905f41f579a79dc29879e34640349d45b0ca6a` cervilla_xc_3p_overlap_check.tsv,
`70a21f639506c962ae2a52ca106a3e515cea1dc84ab372cfb50c6044e1c3b4ad` cervilla_xc_3p.done,
`86eccc4a99a20fc5619f1e3f9ae6d5947eddac79675ff639e6ecdda665b73b25` diagnose_cervilla_labels_905746.json.

b. Re-export the branch with the revision (the step-0 line):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && E=/nfs/team361/sb75/review_exports/metatoken_integration && mkdir -p $E && git archive origin/review/metatoken-integration analysis/inference analysis/ablation/ablation_pipeline analysis/data_preparation analysis/tokenization/create_tokenized_dataset.py config/cell-graph-tokenizer | tar -x -C $E && git rev-parse origin/review/metatoken-integration > $E/REPRO_COMMIT && echo "exported $(cat $E/REPRO_COMMIT)"
```
**Expected:** `exported <commit>` (the revision commit or later).

c. The prep rerun (about 66 min as job 730153, 49 min of it the overlap check), run once. It refuses without the
backup, on an export without `final_classes`, once the silver outputs are a completed prep of the export's
`cervilla_labels.py` (`.done` present and the code record of the sections JSON = its sha1: a second run would rewrite
the outputs that steps 6 and 7 use, with new sums and possibly other Leiden clusters; a failed run, without `.done`, can
be resubmitted) and while a prep or tokenize job is unfinished:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/ablation/corpus_eval && echo "export $(cat ../../../REPRO_COMMIT)" && if [ ! -e /nfs/team361/sb75/review_exports/metatoken_label_diagnostic/reviewed_r0_labels/cervilla_xc_3p.done ]; then echo "no backup of the reviewed step-5 outputs: run the backup line first"; elif ! grep -q "^def final_classes" cervilla_labels.py; then echo "this export predates the label revision: re-export (step 0) first"; elif [ -e /lustre/scratch126/cellgen/lotfollahi/DATASETS/silver/cervilla_xc_3p.done ] && grep -qF "\"cervilla_labels.py\": \"$(sha1sum cervilla_labels.py | cut -d' ' -f1)\"" /lustre/scratch126/cellgen/lotfollahi/DATASETS/silver/cervilla_xc_3p_sections.json; then echo "the silver outputs are already those of this export's cervilla_labels.py (.done present): not rerun"; elif { { bjobs -o stat -noheader -J prepare_cervilla_data 2>&1 || true; }; { bjobs -o stat -noheader -J tokenize_corpus_eval_data 2>&1 || true; }; } | grep -q -v -E "^(DONE|EXIT)$|is not found|No unfinished job|^$"; then echo "a prepare_cervilla_data or tokenize_corpus_eval_data job is unfinished (or bjobs failed): wait"; else bsub -env "all,EVAL_ENV_FILE_PATH=datasets/corpus_eval_cervilla_xc_3p.env" < prepare_cervilla_data.lsf; fi
```
**Expected:** `export <commit>` (that of b), then `Job <ID> is submitted to queue <normal>.`; pasted again after the job
completed: `the silver outputs are already those of this export's cervilla_labels.py (.done present): not rerun`.

d. The step-5 reader (the line above), once the job has ended:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && bash -c "$(git show origin/review/metatoken-integration:analysis/inference/read_cervilla_prep.sh)"
```
**Expected:** as in job 730153 (cells, genes, shared area, FOVs, 0 overlap flags, `.done` with 12 + 3 lines) except
what the revised labels and the rerun change: the sections JSON's `created` and code record (`repro_commit` of b), its
per-section `cell_class` / `niche_class` counts and the R1-c `labelled` shares of xmt1 (1 minus the new cell_class
Unassigned share: about .30 / .62 / .83 for Breast / Lung / Colorectal), and the label QC. In the label QC the
`call_<name>` shares stay those of job 730153 and the `cell_class_<name>` shares equal them, so the cell_class
Unassigned shares (as the TSV prints them, 4 decimals) are job 730153's call_Unassigned: cosmx_breast 0.9578,
cosmx_lung 0.684, cosmx_colorectal 0.2695, xmt1_breast 0.6954, xmt1_lung 0.3755, xmt1_colorectal 0.1656, xmt2_breast
0.752, xmt2_lung 0.4225, xmt2_colorectal 0.1965, x5k_breast 0.9533, x5k_lung 0.8283, x5k_colorectal 0.5214. The
niche_class Unassigned shares match job 905746's E1 column R1 (3 decimals, so to +-0.001), in the same order: 1.000,
.803, .165, .849, .258, .108, .886, .332, .137, .999, .979, .482. The Leiden QC fields (n_clusters,
call_vs_cluster_agreement) are recomputed and only reported.

e. The diagnostic again (about 5 min): the diagnostic line above with guards for the prep rerun. It refuses on an
export without `final_classes`, unless the prep rerun has completed (`.done` present and the code record of the
sections JSON = the sha1 of the export's `cervilla_labels.py`), and while a prepare_cervilla_data or
diagnose_cervilla_labels job is unfinished (or bjobs fails); then its reader (the reader line above, unchanged):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && X=/nfs/team361/sb75/review_exports/metatoken_integration/analysis/ablation/ablation_pipeline && S=/lustre/scratch126/cellgen/lotfollahi/DATASETS/silver && if ! grep -q "^def final_classes" $X/cervilla_labels.py; then echo "the export predates the label revision: re-export (b) first"; elif [ ! -e $S/cervilla_xc_3p.done ] || ! grep -qF "\"cervilla_labels.py\": \"$(sha1sum $X/cervilla_labels.py | cut -d' ' -f1)\"" $S/cervilla_xc_3p_sections.json; then echo "no completed prep of the export's cervilla_labels.py (.done, code record of the sections JSON): c first, and wait for it to end"; elif { { bjobs -o stat -noheader -J prepare_cervilla_data 2>&1 || true; }; { bjobs -o stat -noheader -J diagnose_cervilla_labels 2>&1 || true; }; } | grep -q -v -E "^(DONE|EXIT)$|is not found|No unfinished job|^$"; then echo "a prepare_cervilla_data or diagnose_cervilla_labels job is unfinished (or bjobs failed): wait"; else T=/nfs/team361/sb75/review_exports/metatoken_label_diagnostic && C=$(git rev-parse origin/review/metatoken-integration) && mkdir -p $T/logs && git show $C:analysis/ablation/ablation_pipeline/diagnose_cervilla_labels.py > $T/diagnose_cervilla_labels.py && git show $C:analysis/ablation/ablation_pipeline/diagnose_cervilla_labels.lsf > $T/diagnose_cervilla_labels.lsf && echo $C > $T/FETCHED_COMMIT && cd $T && echo "fetched $C into $T (export REPRO_COMMIT $(cat /nfs/team361/sb75/review_exports/metatoken_integration/REPRO_COMMIT))" && bsub < diagnose_cervilla_labels.lsf; fi
```
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && T=/nfs/team361/sb75/review_exports/metatoken_label_diagnostic && echo "fetched commit $(cat $T/FETCHED_COMMIT 2>/dev/null)" && { bjobs -a -J diagnose_cervilla_labels 2>&1 | tail -n 3; O=$(ls -t $T/logs/diagnose_cervilla_labels_*.out 2>/dev/null | head -n 1); if [ -z "$O" ]; then echo "no diagnose_cervilla_labels .out in $T/logs yet"; else echo "== $O"; grep -E "^FETCHED_COMMIT|Successfully completed|Exited with|TERM_|Max Memory|Run time" "$O"; sed -n "/^=== DIAGNOSE CERVILLA LABELS/,/^=== END DIAGNOSE CERVILLA LABELS/p" "$O"; echo "== ${O%.out}.err (last 25 lines)"; tail -n 25 "${O%.out}.err"; fi; }
```
**Expected:** `exit 0` and
`V0 SELF-CHECK PASS (label rule: call, final_classes of the export (amendment B7); ...`,
A1 `resc` = `ovw` = .000 on all 12 sections, D's primary line
`units with a qualifying stratum 3 of 3 [Breast 6, Colorectal 6, Lung 8]; strata 20; scored cells 28,008`
and its niche line
`units with a qualifying stratum 2 of 3 [Breast 0, Colorectal 3, Lung 4]; strata 7; scored cells 8,524`
(= job 905746's E R1 line). On any difference: stop and report. Then step 6.

**Outcome (2026-12-18, on the export of 638245c2; no model output read):** b:
`exported 638245c2735571f5a17c32b26443814d33ebd945`. c: prep job 70450 (12:20-13:14 GMT, 3,241 s, 9.2 GB) on
node-10-4-1, lshosts model Intel_Platinum (an Intel Xeon Platinum node; AVX-512 inferred from that model). d: as
expected (sections JSON `repro_commit` 638245c2, 0 overlap flags of 1,781 pairs, `.done` with 12 + 3 lines, R1-c
`labelled` .305 / .624 / .834, `cell_class_<name>` = `call_<name>` in every section) except the x5k_colorectal row:
myeloid .0070 -> .0071 and Unassigned .5214 -> .5213 (19 cells), and its Leiden QC (n_clusters 4339 -> 4334,
call_vs_cluster_agreement .99034 -> .98896; QC only). e: diagnostic job 125394 (17:33-17:39 GMT, 340 s, 1.8 GB) on
node-14-27, lshosts model EPYC7713 (AMD EPYC 7713, no AVX-512), exit 3: V0 SELF-CHECK FAIL only on x5k_colorectal
(`self-check mismatches x5k_colorectal: {'cell_class_call': 19, 'cell_class': 19, 'niche_class': 7} q []`; the
provenance, the 8 scores (at their stored float32 precision), nn10 and the label gene counts equal), otherwise as
expected (A1 `resc` = `ovw` = .000 on all 12 sections; D's primary and niche lines above). The 19 calls follow the CPU
path, shown at the level of counts: the same code on the same inputs with no randomness, and only the node type differs
(the AMD recomputation differs from the stored calls in exactly these cells; its myeloid count 2,197 is that of the R0
prep 730153, also on an AMD node). The mechanism is inferred, consistent with the counts but not checked on the 19
cells: float64 `np.log1p` of the farm venv (numpy 2.2.6) differs in the last bit between the AVX-512 dispatch and the
path without it (farm22-head1: 183,704 of 3,000,000 synthetic inputs), and the 19 cells lie exactly on a boundary of
the myeloid call. In x5k_colorectal S = 8 and the 5 myeloid q99 are log1p(8), so a myeloid score is exactly
`call_min_score` 0.20 when its 5 y sum to 1 (prod(1 + 8 c_k / s) = 9 over the markers, e.g. s = 8 with 2 and 2 counts
on two markers): a computed sum of 1 scores 0.2 (myeloid), one of 1 - 2^-52 scores 0.19999999999999996 (Unassigned).
The user kept the stored labels of job 70450 ("Keep, then step 6", 2026-12-18 at about 17:44 GMT): R1 registers them
with the 19 calls (`r1.cervilla_labels`). They enter only the secondary `cervilla_mt_vs_5k`; steps 6 and 8 read the
stored labels.

A later V0 recheck (the two e lines again) is expected, not yet tested, to reproduce the registered labels only on an
AVX-512 node with the farm venv, the CPU path inferred for the prep (node-10-4-1, lshosts model Intel_Platinum): there
expect `exit 0` and the PASS line above. On an AMD EPYC 7713 node (no AVX-512; jobs 905746 and 125394 ran on such
nodes) expect exit 3 with exactly the 19 x5k_colorectal mismatches of job 125394 (its mismatches line above) and the
rest as expected; anything else: stop and report. The e line selects no host model: the report header names the node
(`host`), and `lshosts -w <node>` gives its model. On an export of R1 or later the provenance line shows a
REPRO_COMMIT other than the prep record's 638245c2 (`DIFFERENT`, reported, not checked); the `cervilla_labels.py` sha1
must still equal the prep record.

## 6. Tokenize and check (C5; farm22 head node, 3-6 h, 256 GB, UNVERIFIED)

After step 5 with its label revision (a-e), so that the tokenization reads the revised silver files (check (e) requires
the silver files the dataset recorded to be the current ones, by md5). The line refuses on an export without the label
revision (`final_classes`), unless the silver outputs are a completed prep of the export's `cervilla_labels.py`
(`.done` present and the code record of the sections JSON = its sha1), and while bjobs on farm22 lists an unfinished
prepare_cervilla_data or tokenize_corpus_eval_data job (or fails):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/ablation/ablation_pipeline && mkdir -p ../../../logs/ablation/corpus_eval && if ! grep -q "^def final_classes" cervilla_labels.py; then echo "this export predates the label revision: step 5 (a-e) first"; elif [ ! -e /lustre/scratch126/cellgen/lotfollahi/DATASETS/silver/cervilla_xc_3p.done ] || ! grep -qF "\"cervilla_labels.py\": \"$(sha1sum cervilla_labels.py | cut -d' ' -f1)\"" /lustre/scratch126/cellgen/lotfollahi/DATASETS/silver/cervilla_xc_3p_sections.json; then echo "the silver outputs are not a completed prep of this export's cervilla_labels.py: step 5 (a-e) first"; elif { { bjobs -o stat -noheader -J prepare_cervilla_data 2>&1 || true; }; { bjobs -o stat -noheader -J tokenize_corpus_eval_data 2>&1 || true; }; } | grep -q -v -E "^(DONE|EXIT)$|is not found|No unfinished job|^$"; then echo "a prepare_cervilla_data or tokenize_corpus_eval_data job is unfinished (or bjobs failed): wait"; else bsub -M 256GB -R "select[mem>256GB] rusage[mem=256GB] span[hosts=1]" -env "all,EVAL_ENV_FILE_PATH=datasets/corpus_eval_cervilla_xc_3p.env" < tokenize_corpus_eval_data.lsf; fi
```
**Expected:** `PASS (a)` ... `PASS (e)`, `PASS (f) special token values`, `Wrote .../corpus_eval_check.json.` and
`Successfully completed.`. The Cervilla cell set (step 8) requires `corpus_eval_check.json` and
`corpus_eval_provenance.json` in the dataset.

## 7. R1 (registration of the farm outcomes; before any embedding)

First the builder's dry run with the draft registry (counts per section and the storage estimate, nothing written;
job 718162 ran 1,808 s with 3.7 GB, most of it the corpus pass). It is submitted from the farm22 head node as a batch
job of build_metatoken_cellsets.lsf (the TERRA export check and the env file of every builder run), not as the
interactive job the spec names, so that no terminal has to stay open through the corpus pass:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/inference && mkdir -p ../../logs/inference/metatoken_integration && CELL_SETS="xhs1022 h2 town" EXTRA_ARGS=--dry_run bsub -env all < build_metatoken_cellsets.lsf
```
Read its log once it has ended:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && L=$(ls -t /nfs/team361/sb75/review_exports/metatoken_integration/logs/inference/metatoken_integration/cellsets_*.out | head -n 1) && echo "$L" && sed -n '/registered runs/,/^TOTAL/p' "$L" | cut -c1-300 && grep -a -E "^TERRA|REFUSED|Error|ERROR|Successfully completed|Exited with|Max Memory|Run time" "$L" "${L%.out}.err" | cut -c1-300
```
**Expected:** the cell-set part of the log from `9 registered runs; token dictionary ...` to `TOTAL ... cells in 3
cell sets; embeddings about ... GB` (`Stored batch values checked on N rows of M sections`, then per cell set the section
table: rows, index rows dropped, eligible, selected, label counts; and its line `<set>: N cells of M dataset rows`),
then `TERRA commit: f025864ed030338767e6261f46f663baf6355010 ...` and `Successfully completed.`. Report the totals.

Inputs of R1: the farm check report (its sha256), the I-4 output, P0-9, the dry-run totals, the user's answers to the
open questions and, for amendment B7 (`r1.cervilla_labels`), the prep rerun job (step 5 c), the export commit it ran
from (`repro_commit` of the revised sections JSON; printed by steps 5 c and d), the diagnostic rerun (step 5 e: its job
and outcome) and the sums of the revised step-5 outputs, of the newest diagnostic JSON and of the label code, from this
line (head node, seconds; it prints the `repro_commit` line of the sections JSON too):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /lustre/scratch126/cellgen/lotfollahi/DATASETS/silver && sha256sum cervilla_xc_3p_sections.json cervilla_xc_3p_label_qc.tsv cervilla_xc_3p_overlap_check.tsv cervilla_xc_3p.done && grep -F '"repro_commit"' cervilla_xc_3p_sections.json && ls -t /nfs/team361/sb75/review_exports/metatoken_label_diagnostic/diagnose_cervilla_labels_*.json | head -n 1 | xargs -r sha256sum && sha1sum /nfs/team361/sb75/review_exports/metatoken_integration/analysis/ablation/ablation_pipeline/cervilla_labels.py
```
I make the registry commit (r1 filled, the rule outcomes applied to `contrasts`, `cell_sets` and the section tables,
`GPU_MODEL` in metatoken_integration.env equal to `inference.gpu_model`, `status: registered`) and push it once step 6
has passed; then re-export (step 0) and step 8.

**Outcome (before any embedding job of this test, with none of its embeddings or metrics read; the P0 farm checks of
step 1 read model-derived facts: P0-1 the trained special_value_embed rows, P0-12 the corpus-ablation NMI / ARI in
runs.tsv):** the dry run, job 718162 (2026-12-16) on the export of e9a73020 (the R1 tables, draft registry),
`Successfully completed.`: xhs1022 33 sections and 141,922 cells, h2 17 and 205,676, town 34 and 114,951; TOTAL
462,549 cells in 3 cell sets, embeddings about 46.4 GB. The registry commit (`status: registered`, `r2` empty) records
the farm check and regions report sums, I-4 (`gpu_model`), P0-9, the answers, R1-a's recheck on the 17 primaries that
B1 leaves (job 718168: niche_type 3, cell_type 15 labels, so cell_type stays; its report sum), R1-c `xmt1` and R1-d
`true` (steps 4-5; the Cervilla contrasts stay as registered at R0), R1-f's Cervilla MATCH (`match_token_section` of
`cervilla_sections.tsv` = `r1.cervilla_match`; the table's sum in `r1.match_tables_sha256`) and `r1.cervilla_labels`
(B7: prep 70450 from the export of 638245c2, the sums that the line above printed on 2026-12-18 at 17:45 GMT, the label
code sha1, the diagnostic rerun 125394 with its 19 CPU-dependent calls, the user's decision to keep them; step 5). It
records no step-6 result. What follows, in this order: step 6 (job 126662, submitted after the decision) has to pass
(its expected lines above); then the R1 commit is pushed, the branch is re-exported (step 0) and step 8 builds the cell
sets.

## 8. Cell sets (farm22 head node; after R1)

The line submits only if no build_metatoken_cellsets job is unfinished (and refuses if bjobs fails); it writes
`MI_ROOT/cellsets/<set>/` with `modes.json` and the record `split.pkl.json` last (UNVERIFIED: under 2 h):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/inference && mkdir -p ../../logs/inference/metatoken_integration && if { bjobs -o stat -noheader -J build_metatoken_cellsets 2>&1 || true; } | grep -q -v -E "^(DONE|EXIT)$|is not found|No unfinished job|^$"; then echo "a build_metatoken_cellsets job is unfinished (or bjobs failed): wait"; else CELL_SETS="xhs1022 h2 town" bsub -env all < build_metatoken_cellsets.lsf; fi
```
**Expected** (log line of step 7): `xhs1022: wrote .../cellsets/xhs1022 (rows sha256 ..., modes [...])`, the same for h2
and town, `TOTAL ...` and `Successfully completed.`. A `REFUSED: ...` line names the input that failed a check (e.g. a
section's index rows differ from the composition table, a held-out section with index rows, a stored value that is not
the dictionary's): report it. Then the strata report (farm22, interactive; reads only the rows and the registry):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/inference && bsub -Is -G team361 -q normal -n 2 -M 8000 -R "select[mem>8000] rusage[mem=8000]" bash -c 'source ./metatoken_integration.env && "$ENV_PATH/bin/python" metatoken_integration_metrics.py --registry "$REGISTRY_FILE_PATH" --mi_root "$MI_ROOT" --strata_report'
```
**Expected:** per contrast and unit the qualifying strata (at least 100 cells per batch), m and the cells. A primary
contrast with fewer than 2 qualifying units is UNTESTABLE (registered). Report the numbers: they may still prompt an R1
amendment, since nothing has been embedded yet. After step 6 has passed, first the sums line of step 7 again: the four
step-5 output sums must equal `r1.cervilla_labels.outputs_sha256` and the `cervilla_labels.py` sha1 its
`label_code_sha1` (the builder does not check them; a prep rerun on another CPU path changes 19 x5k_colorectal calls,
step 5); on any difference stop and report. Then the same build line with `CELL_SETS=cervilla`.

After an R1 amendment (and the re-export of step 0) the build line refuses a set that the amended registry or section
table no longer gives (`REFUSED: <set>: the built set ... is not the one the current registry and section table give
(...): <fix>`), and so do the embedding jobs and their submit script. The message names the fix. If the rows change (a
section, its role, embed_cap or a column that rows.parquet copies, a resolved match_token_section, the quota label), the
fix is `--overwrite`: rebuild the refused sets (`CELL_SETS`, here h2):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/inference && mkdir -p ../../logs/inference/metatoken_integration && if { bjobs -o stat -noheader -J build_metatoken_cellsets 2>&1 || true; } | grep -q -v -E "^(DONE|EXIT)$|is not found|No unfinished job|^$"; then echo "a build_metatoken_cellsets job is unfinished (or bjobs failed): wait"; else CELL_SETS="h2" EXTRA_ARGS=--overwrite bsub -env all < build_metatoken_cellsets.lsf; fi
```
If only the REF / MATCH lookups of modes.json change, the fix is `--modes_only` (it rewrites modes.json, then
split.pkl.json; it refuses when the rows would change, when a new token target was not value-checked at the build, or
when keep modes were already embedded with the old modes.json):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/inference && mkdir -p ../../logs/inference/metatoken_integration && if { bjobs -o stat -noheader -J build_metatoken_cellsets 2>&1 || true; } | grep -q -v -E "^(DONE|EXIT)$|is not found|No unfinished job|^$"; then echo "a build_metatoken_cellsets job is unfinished (or bjobs failed): wait"; else CELL_SETS="h2" EXTRA_ARGS=--modes_only bsub -env all < build_metatoken_cellsets.lsf; fi
```
**Expected:** `<set>: wrote ...` (rebuild) or `<set>: wrote modes.json (...) and split.pkl.json` (`--modes_only`), then
`Successfully completed.`.

## 9. Phase 1a embeddings (tiger head node; 9 jobs, one GPU each)

The submit script submits one job per run with an incomplete (cell set, mode) (`embed_metatoken_modes.py --dry_run`),
pinned to `GPU_MODEL`, and refuses a run whose `mtk_embed_<run_name>_1a` job is unfinished (or if bjobs fails). First
the dry run (it prints the bsub lines; it imports TERRA once per run that has records, about 15 s each):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/inference && DRY_RUN=1 bash submit_metatoken_embeddings.sh metatoken_integration.env 1a
```
**Expected:** per run `<run name>: 3 incomplete (cell set, mode) pairs` (4 once the Cervilla set exists) and a
`DRY_RUN: CELL_SETS="xhs1022 h2 town cervilla" bsub -J mtk_embed_<run name>_1a -q inference -G s10396 -n 12 -M 64G -R
"select[mem>64G] rusage[mem=64G] span[hosts=1]" -W 6:00 -gpu "num=1:gmodel=<GPU_MODEL>:mode=exclusive_process:block=yes"
-env "all,MI_ENV_FILE_PATH=...,RUN_ID=...,PHASE=1a" < ...` line (the resources are the `EMBED_*` values of
`metatoken_integration.env`, which override the `#BSUB` lines of `embed_metatoken_modes.lsf`), then
`Phase 1a: submitted 9 (DRY_RUN: printed only), complete 0, refused 0`. Then the same line without `DRY_RUN=1`:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/inference && bash submit_metatoken_embeddings.sh metatoken_integration.env 1a
```
**Expected:** 9 times `Job <ID> is submitted to queue <inference>.` (UNVERIFIED: 10-30 min per job). The resources
of the bsub line override the `#BSUB` lines of the .lsf (IBM documents it; not yet seen on tiger): check them on the
newest embedding job, now and after a resubmission with other `EMBED_*` values:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && J=$(bjobs -o jobid -noheader -J "mtk_embed_*" | awk '$1 ~ /^[0-9]+$/ {print $1}' | sort -n | tail -n 1) && if [ -n "$J" ]; then bjobs -l "$J"; else echo "no unfinished mtk_embed job"; fi
```
**Expected** (UNVERIFIED display): `Requested Resources <select[mem>64G] rusage[mem=64G] span[hosts=1]>`, `RUNLIMIT`
360.0 min and `MEMLIMIT` 64 G. The `Command <...>` part, like `Your job looked like` in the log, shows the `#BSUB`
lines of the .lsf unchanged. Other values: `bkill` the new jobs and report the output. Read a job's log:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && L=$(ls -t /nfs/team361/sb75/review_exports/metatoken_integration/logs/inference/metatoken_integration/embed_*.out | head -n 1) && echo "$L" && grep -a -E "^Embedding|^TERRA|MONCHECK|IDCHECK|cells embedded|incomplete:|complete:|wrote|REFUSED|CHECK FAILED|Error|ERROR|Successfully completed|Exited with|Max Memory|Run time" "$L" "${L%.out}.err" | cut -c1-300
```
**Expected:** `TERRA commit: f025864e...`, `MONCHECK pass (bitwise; 2048 rows of h2; ...)`, one
`<set> PAD: N cells embedded ...` (`NONE` for no_metatk) line per cell set, `<run id> phase 1a: wrote ... modes` and
`Successfully completed.`. `MONCHECK pass (not bitwise; ...)` is allowed only when the plain repeat is not bitwise
itself (U10). Exit 3 (`CHECK FAILED`) wrote nothing: report it. A job that stops part-way (`TERM_RUNLIMIT`,
`TERM_MEMLIMIT`, an error after the check) keeps the modes it wrote: their job record `job_<ID>.json` in
`MI_ROOT/embeddings/<run id>/` holds the passed check (`status` failed, or running after a kill); report the log, then
rerun the submit line, which embeds only the missing modes. After `TERM_MEMLIMIT`, rerun it with double memory:
`EMBED_MEMORY` set on the line wins over the 64G of `metatoken_integration.env` and goes to bsub as `-M` and `-R` (after
`TERM_RUNLIMIT` likewise `EMBED_RUN_LIMIT=12:00`, as `-W`). Complete runs are skipped and runs with an unfinished job
refused, so only the stopped runs are submitted again (`1b` in step 12):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/inference && EMBED_MEMORY=128G bash submit_metatoken_embeddings.sh metatoken_integration.env 1a
```
**Expected:** `Job <ID> is submitted to queue <inference>.` per stopped run; with `DRY_RUN=1` in front, its bsub line
reads `-M 128G -R "select[mem>128G] rusage[mem=128G] span[hosts=1]"`, and the bjobs line above then shows
`select[mem>128G] rusage[mem=128G] span[hosts=1]` and `MEMLIMIT` 128 G. Once the Cervilla set exists, rerun the submit
line: only the missing cervilla modes are embedded.

## 10. A0 metrics and calibration (farm22 head node)

```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/inference && bash submit_metatoken_metrics.sh metatoken_integration.env a0
```
Once the 3 A0 jobs have ended (`complete_a0.json` in `MI_ROOT/metrics/<run id>/`), the calibration (interactive):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/inference && bsub -Is -G team361 -q normal -n 1 -M 4000 -R "select[mem>4000] rusage[mem=4000]" bash -c 'source ./metatoken_integration.env && M=(); for F in $MANIFEST_FILE_PATHS; do M+=(--manifest_file_path "$F"); done && "$ENV_PATH/bin/python" summarize_metatoken_integration.py --registry "$REGISTRY_FILE_PATH" --mi_root "$MI_ROOT" "${M[@]}" --stage calibrate'
```
**Expected:** `calibration.json` / `calibration.tsv` under `MI_ROOT/summary` with, per contrast, G per seed and its
mean, dB, testable, the offset control (`offset_verdict`, `offset_ok`: the A0 offset added to the anchor space, Harmony
or centring, controls.json `offset_anchor`, judged against the anchor; it must read HURTS_BATCH or HURTS_BOTH;
`(B_anchor <= dB)` marks an anchor that barely mixes the batches itself: the control cannot pass there, and the verdict
waives it for a verdict without a B call, UNTESTABLE or HURTS_BIOLOGY, with flag `offset_control_waived_at_floor`, so
such a testbed reads UNTESTABLE for its Harmony gap instead of INVALID), `offset_at_floor` (the same offset on A0 itself
against A0, descriptive; `(B_A0 <= dB)` marks an A0 so far from mixed that B cannot fall by dB there), the noise
control, the pseudo-batch reference (also for xhs1022_tg3 / tg4) and nmi_random; the gate result of the two primaries
(`<claim> skipped (not testable: ...)` for a primary that is not testable: only harm can be called there, so more seeds
cannot help and its gate never fires) and the R2 text to commit. `calibration.json` also pins `rule_sha1`
(metatoken_decision.py), `summary_sha1` (summarize_metatoken_integration.py) and `registry_rules_sha256` (the registry
without status and r2) for the verdict. Report `calibration.tsv` and the gate. `REFUSED: ... no offset control on the
<anchor> anchor` means a controls.json made before the registered offset control or for another anchor: report it.

## 11. R2, then the Phase 1a metrics and the verdict

R2: I commit r2 (the calibration sha256, the seeds decision or the user's gate override, and the user's records) with
`status: calibrated` and push it; re-export (step 0). R2 changes nothing that the calibration pins: `calibration.json`
pins `metatoken_decision.py` (`rule_sha1`), `summarize_metatoken_integration.py` (`summary_sha1`: its verdict rules and
answer texts) and the registry without status and r2 (`registry_rules_sha256`), and the verdict refuses a change of any
of them (`REFUSED: ... is not the decision rule ...`, `... is not the summary ...` or `... the registry changed after
the registered calibration ...`: report it; a fix to either script after the calibration means calibrating and
registering R2 again). If the seed gate extends to seeds 4000/5000, the 4 extra no_metatk and metatoken_dropout runs
need a separate plan and manifest (not on this branch yet; I add it then), and before the verdict their Phase 1a
embeddings, for the dropout runs also Phase 1b (step 12), and their a0 / 1a / 1b metrics, so that every A2 contrast is
scored on all 5 seeds.

After the R2 re-export (step 0), and before the Phase 1a metric jobs, check that the export carries the metric and
summary code of the calibration (farm22 head node; `metatoken_r2_code.sha1`, added by R2, lists their sha1 at R1: the
calibration pins only the decision rule and the summary script, and the metric files record the code only as
provenance, with the commit, so step 11 prints `NOTE: mixed code versions` for the A0 files of R1 and the Phase 1a
files of R2 whether the code changed or not):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration && sha1sum -c --strict analysis/inference/metatoken_r2_code.sha1
```
**Expected:** 11 `<path>: OK` lines, one per listed file. A `FAILED` line means other code than the calibration's: stop
and report it. `No such file or directory` for `metatoken_r2_code.sha1` itself means an export from before R2: rerun
step 0.

Then the package versions of the shared venv, which the metric files record (farm22 head node, seconds):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/inference && bash -c 'source ./metatoken_integration.env && "$ENV_PATH/bin/python" -B -c "import importlib.metadata as im, metatoken_integration_metrics as m, scanpy; print(m.package_versions(), scanpy.__name__, im.version(scanpy.__name__))"'
```
**Expected:** `{'numpy': '2.2.6', 'scipy': '1.15.3', 'sklearn': '1.7.2', 'scib_metrics': '0.5.6', 'jax': '0.6.2',
'pynndescent': '0.6.0', 'harmonypy': '0.0.10', 'pandas': '2.3.3'} scanpy 1.11.5`: the versions record of the A0 metric
files (jobs 331815-331817), then scanpy, which the metric code imports (evaluate_ablation_run.py) but no endpoint uses
(not recorded; 1.11.5 in the venv on 2026-12-14). Another version of a recorded package: stop and report it (the Phase
1a metrics would not be comparable with A0); another scanpy version: report it.

Then (farm22 head node) the Phase 1a metric jobs and, once they have ended, the verdict. The metric line and the
verdict line repeat the code check quietly and run only if it passes (otherwise they print the `FAILED` or `No such
file or directory` lines and submit nothing):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration && sha1sum -c --strict --quiet analysis/inference/metatoken_r2_code.sha1 && cd analysis/inference && bash submit_metatoken_metrics.sh metatoken_integration.env 1a
```
Before the verdict, check that every metric job recorded the same code and package versions (the line prints only the
`code` record, without the commit, and the `versions` record of the completion markers
`MI_ROOT/metrics/<run id>/complete_<stage>.json`, which hold no metric values):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/inference && bash -c 'source ./metatoken_integration.env && "$ENV_PATH/bin/python" -B -c "import collections, glob, json, os, sys; c = collections.Counter(json.dumps([{k: v for k, v in d[\"code\"].items() if k != \"repro_commit\"}, d[\"versions\"]], sort_keys=True) for d in (json.load(open(p)) for p in glob.glob(os.path.join(sys.argv[1], \"metrics\", \"*\", \"complete_*.json\")))); [print(n, r) for r, n in sorted(c.items())]; sys.exit(len(c) != 1)" "$MI_ROOT"'
```
**Expected:** one line, `9 [{"metatoken_integration_metrics.py": "aabd134b16e1d6e42ca8ae6bfb143745f23c5d98",
"metatoken_metrics_core.py": "0072119fec1b244ed617a31a507ac1be804fbba0"}, {"harmonypy": "0.0.10", "jax": "0.6.2",
"numpy": "2.2.6", "pandas": "2.3.3", "pynndescent": "0.6.0", "scib_metrics": "0.5.6", "scipy": "1.15.3", "sklearn":
"1.7.2"}]`: the 3 A0 and the 6 Phase 1a markers. More than one line (exit code 1) means a job with other code or
versions: stop and report it.
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration && sha1sum -c --strict --quiet analysis/inference/metatoken_r2_code.sha1 && cd analysis/inference && bsub -Is -G team361 -q normal -n 1 -M 4000 -R "select[mem>4000] rusage[mem=4000]" bash -c 'source ./metatoken_integration.env && M=(); for F in $MANIFEST_FILE_PATHS; do M+=(--manifest_file_path "$F"); done && "$ENV_PATH/bin/python" summarize_metatoken_integration.py --registry "$REGISTRY_FILE_PATH" --mi_root "$MI_ROOT" "${M[@]}" --stage verdict'
```
**Expected:** `verdicts.tsv`, `claims.json`, `summary_record.json` and the registered answer text of claims X and P
(primary C2 = A2 PAD - A0 NONE) and C1. The first verdict also writes `summary/verdict_lock.json` (`... and
verdict_lock.json (reading 1: first reading of calibration ...)`), which keeps one reading per calibration a verdict
was read with: its calibration sha256, seeds, answers and label. A verdict on a calibration not read before (e.g. seeds
added after an INCONCLUSIVE reading: optional stopping, design section 10.4) is refused (`REFUSED: a verdict was already
read with calibration ...`) unless that new registration carries `r2.post_reading_registration: "<why>"` with a label
no earlier reading used (`REFUSED: ... already labels an earlier reading ...` otherwise); the verdict then adds the
reading and prints `POST-READING REGISTRATION: <why>; not the pre-registered answer; earlier readings: ...` with every
answer.

## 12. Phase 1b (keep modes), its metrics, the verdict again, the figure

Phase 1b may run any time after R1 (tiger head node; the 6 token runs: IDCHECK, REF x3, OWN and SWAP on town, MATCH on
h2 and cervilla; UNVERIFIED: 0.5-1.5 h per job):
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/inference && DRY_RUN=1 bash submit_metatoken_embeddings.sh metatoken_integration.env 1b
```
then the same line without `DRY_RUN=1`. **Expected** per job: `IDCHECK pass (bitwise; 2048 rows of town; ...)`, one
line per (set, mode) and `Successfully completed.`. A `REFUSED: ... target ... is untrained` or `... held-out section
... is trained` line means a lookup breaks the registered trainedness rules: report it. Then (farm22 head node)
the versions line of step 11 again (the same **Expected**) and the Phase 1b metric jobs, which check the code first as
in step 11:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration && sha1sum -c --strict --quiet analysis/inference/metatoken_r2_code.sha1 && cd analysis/inference && bash submit_metatoken_metrics.sh metatoken_integration.env 1b
```
Once they have ended, the record check of step 11 again (**Expected:** the same line with 15: the 3 A0, 6 Phase 1a and
6 Phase 1b markers), the verdict line of step 11 again (it checks the code first; the calibration of the step-11
reading: the read lock passes and is unchanged; the primary answers stay those of step 11), the figure and, optionally,
the descriptive baselines:
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/inference && bsub -Is -G team361 -q normal -n 1 -M 4000 -R "select[mem>4000] rusage[mem=4000]" bash -c 'source ./metatoken_integration.env && "$ENV_PATH/bin/python" plot_metatoken_integration.py --mi_root "$MI_ROOT"'
```
```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && cd /nfs/team361/sb75/review_exports/metatoken_integration/analysis/inference && mkdir -p ../../logs/inference/metatoken_integration && bsub -env "all,MI_ENV_FILE_PATH=$PWD/metatoken_integration.env" < metatoken_integration_baselines.lsf
```
**Expected:** `MI_ROOT/summary/figures/metatoken_integration.{pdf,png}` and `MI_ROOT/baselines/<contrast>/*.json`. A
contrast the baselines refuse (`REFUSED: <contrast> ...`, e.g. a primary without a qualifying stratum) does not stop the
others, which are written; the job then ends with exit code 2 and `Refused contrasts: ...; baselines done (written or
kept) for: ...` (`none` if every contrast was refused): report it.

## 13. Disk and cleanup

```bash
cd /nfs/team361/sb75/terra-reproducibility && git fetch origin && bash -c 'source "$1" && du -sh "$MI_ROOT" "$MI_ROOT"/*' _ /nfs/team361/sb75/review_exports/metatoken_integration/analysis/inference/metatoken_integration.env
```
**Expected:** about 60 GB in all (UNVERIFIED: 8.9 GB per token run, 1.8 GB per A0 run). The Cervilla zips (34.45 GB)
may be deleted after the label freeze (user decision U6). Never delete a run folder or anything outside `MI_ROOT`;
`infer()` creates an empty `extracted_features/` folder in each run folder, which is expected.
