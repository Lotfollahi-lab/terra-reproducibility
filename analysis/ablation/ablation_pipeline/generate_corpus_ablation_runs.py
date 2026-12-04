"""
This script generates the training configs and the run manifest of the corpus ablation campaign: the variants of the
ablation plan (`ablation_plan.yaml`, base model `base_config.yaml`) trained on a small section-stratified subset of the
TERRA-96M corpus training split (`subsample_train_split.py`, e.g. 0.1 %: about 96,000 index cells from all 416
training sections) instead of one dataset, to be evaluated later on labelled held-out data. The configs follow
`generate_ablation_runs.py` (same plan, base model, seeds 1000 x replicate, overrides, training options, run folder
`runs/<run name>_<config hash>` resumed from `terra-latest.pth.tar`, only the latest checkpoint kept), with these
differences:

- Corpus rows (`source` corpus): the variants whose tokenization the corpus holds (`CORPUS_SEQ_LEN_CELL`: the base
  tokenization and the four sequence-length arms; 67 of the 139 runs). They read the tokenized corpus (compact rows
  of 16 neighbours x 512 ranked genes, TERRA feat) as the cell and its 10 nearest neighbours with seq_len_cell genes
  each (`truncate_neighbors`, `tokenized_seq_len_cell`), restricted to the subset by `precomputed_split`. The data keys
  come from the corpus model config (`--corpus_config_file_path`, TERRA's hst_corpus_110m_knn10_seq256.yaml), so the
  corpus tokenization replaces the plan's base tokenization: ranks of raw counts with ties broken by the corpus
  `tie_break_mean`, values shifted-log (the plan's base: raw-count values, ties by the dataset's `mean`). TERRA derives
  the per-cell lengths of the layout it reads from compact rows, so no lengths list is needed.
- Mini-corpus rows (`source` minicorpus): the other variants (normalization arms, cell-neighborhood tokenizer). They
  read the subset's mini-corpus (each index cell with its 10 nearest neighbours, `--minicorpus_name`) tokenized with
  their tokenization of the plan, ties broken by the corpus `tie_break_mean` (`corpus_ablation_utils`), restricted to
  the index cells by the split file next to each dataset. Their configs are written now; the submit script launches a
  row only when its dataset and split file exist.
- One GPU per run (`--batch_size` on that GPU is the global batch; default 128 = the mouse runs' 4 GPUs x 32). The
  optimizer schedule can be set for the whole campaign (`--start_lr`, `--lr`, `--final_lr`, `--ema`; default: the
  base config's, i.e. the mouse runs'); no variant of the plan changes these keys. datasets/corpus_sub0p1pct.env uses
  the TERRA-96M recipe: batch 288 (its per-GPU batch on the farm, 8 or 16 GPUs x 288; one GPU here, so the global
  batch is 288 instead of 2,304-4,608), lr 1e-6 -> 6e-5 -> 1e-6 with 20 % warmup
  (60 of 300 epochs), EMA [0.9995, 1.0], weight decay 0.04 -> 0.4 and ipe_scale 1.25 (the base config's), so that
  the schedules end where the recipe's do (last step: lr 8.875e-06, weight decay 0.3656, EMA 0.9999); 300 epochs of
  333 steps for 0.1 %.
- `n_special_values` must cover every batch special value of the token dictionary (the subset has cells of every
  training section; the batch metatoken of the base config marks the section).
- The coordinate arm encodes positions in fp32 (`meta.fp32_position_encoding`), as decided for the reruns in the round
  4 review.

Writes `<artifact folder>/configs/<run id>.yaml`, `manifest.tsv` (corpus rows first; within each group replicate 1 of
every variant, then replicate 2, then 3, each in the plan's launch order; the columns of the ablation manifest plus
`source`) and `campaign.env` (the values the job array reads, with
md5 sums of the plan, base config and corpus config, which the submit script compares with the current files).

Usage: `bash generate_corpus_ablation_runs.sh datasets/corpus_sub0p1pct.env` passes every value of the env file;
by hand (`source datasets/corpus_sub0p1pct.env` first):
```bash
python generate_corpus_ablation_runs.py --plan_file_path "${PLAN_FILE_PATH}" \
    --base_config_file_path "${BASE_CONFIG_FILE_PATH}" --corpus_config_file_path "${CORPUS_CONFIG_FILE_PATH}" \
    --data_directory_path "${DATA_DIRECTORY_PATH}" --subset_split_file_path "${SUBSET_SPLIT_FILE_PATH}" \
    --minicorpus_name "${MINICORPUS_NAME}" --token_dictionary_file_path "${TOKEN_DICTIONARY_FILE_PATH}" \
    --norm_factor_file_path "${NORM_FACTOR_FILE_PATH}" --artifact_folder_path "${ARTIFACT_FOLDER_PATH}" \
    --experiment_tag "${EXPERIMENT_TAG}" --epochs "${EPOCHS}" --warmup "${WARMUP}" --batch_size "${BATCH_SIZE}" \
    --start_lr "${START_LR}" --lr "${LR}" --final_lr "${FINAL_LR}" --ema ${EMA} \
    --num_workers "${NUM_WORKERS}" --n_special_values "${N_SPECIAL_VALUES}" --code_path "${CODE_PATH}"
```
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import os
import pickle
import re
import shlex
from pathlib import Path

import yaml

from ablation_utils import NORM_METHOD_KEYS, TOKENIZER_OPTION_DEFAULTS, file_md5, get_runs, load_plan
from corpus_ablation_utils import (CORPUS_DATA_KEYS, CORPUS_SEQ_LEN_CELL, N_SEGMENTS, data_source, index_split_path,
                                   max_batch_special_value, minicorpus_dataset_path, minicorpus_tokenizations)
from generate_ablation_runs import MANIFEST_COLUMNS, read_code_version, set_key, validate_config

CORPUS_MANIFEST_COLUMNS = MANIFEST_COLUMNS + ["source"]
# Overrides of this campaign on top of the plan's variant overrides (keys new to the base config)
CAMPAIGN_OVERRIDES = {"coord_aligned": {"meta.fp32_position_encoding": True}}


def validate_model(config: dict, run_name: str):
    """The model and mask checks of `generate_ablation_runs.validate_config` (corpus rows read another token layout
    than the plan's tokenizations, so its sequence-length check does not apply)."""
    meta, mask = config["meta"], config["mask"]
    for key in ["enc_emb_dim", "pred_emb_dim"]:
        if meta[key] % meta["num_heads"]:
            raise ValueError(f"{run_name}: {key} {meta[key]} is not divisible by num_heads {meta['num_heads']}.")
    if meta.get("restrict_special_attention", False) != mask.get("restrict_special_attention", False):
        raise ValueError(f"{run_name}: meta.restrict_special_attention and mask.restrict_special_attention differ.")
    if not 0.0 <= mask.get("special_token_pad_ratio", 0.0) <= 1.0:
        raise ValueError(f"{run_name}: mask.special_token_pad_ratio must be in [0, 1].")
    if meta.get("zero_fully_masked_attention_rows") is not True:
        raise ValueError(f"{run_name}: meta.zero_fully_masked_attention_rows must be true (base config).")


def expand_data_directory(value, data_directory_path: str):
    """Replace TERRA's `${TERRA_DATA_DIR}` site variable, so that the configs hold absolute paths."""
    return value.replace("${TERRA_DATA_DIR}", data_directory_path) if isinstance(value, str) else value


def corpus_data(corpus_data_config: dict,
                seq_len_cell: int,
                args) -> dict:
    """Data keys of a corpus run: the corpus and its tokenization, read as the cell and its N_SEGMENTS - 1 nearest
    neighbours with seq_len_cell genes each, restricted to the subset."""
    missing = [key for key in CORPUS_DATA_KEYS if key not in corpus_data_config]
    if missing:
        raise KeyError(f"The corpus config lacks the data keys {missing}.")
    data = {key: expand_data_directory(copy.deepcopy(corpus_data_config[key]), args.data_directory_path)
            for key in CORPUS_DATA_KEYS}
    data.update({"token_dict_folder_path": args.token_dictionary_file_path,
                 "norm_factor_file_path": args.norm_factor_file_path,
                 "precomputed_split": args.subset_split_file_path,
                 "precomputed_n_nonzero_tokens": None,
                 "n_segments": N_SEGMENTS,
                 "seq_len_cell": seq_len_cell,
                 "seq_len_neighborhood": (N_SEGMENTS - 1) * seq_len_cell})
    if data["tokenizer_type"] != "cell_graph" or not data["truncate_neighbors"]:
        raise ValueError("The corpus config must be a cell-graph corpus read with truncate_neighbors.")
    if N_SEGMENTS - 1 > data["n_neighs"] or seq_len_cell > data["tokenized_seq_len_cell"]:
        raise ValueError(f"The corpus ({data['n_neighs']} neighbours x {data['tokenized_seq_len_cell']} genes) cannot "
                         f"be read as {N_SEGMENTS - 1} x {seq_len_cell}.")
    if data["model_input_size"] != (data["n_neighs"] + 1) * data["tokenized_seq_len_cell"]:
        raise ValueError("The corpus config's model_input_size is not its stored layout.")
    return data


def minicorpus_data(tokenization: dict,
                    args) -> dict:
    """Data keys of a mini-corpus run: its tokenized mini-corpus dataset (all cells of the mini sections), restricted
    to the index cells by the split file next to it."""
    dataset_path = minicorpus_dataset_path(tokenization, args.data_directory_path, args.minicorpus_name)
    # The factors the mini-corpus was tokenized with: the corpus file, or a copy with filled factors
    # (build_minicorpus.py --fill_undetected_factors); TERRA's train() compares their sha256 with the dataset's record
    norm_factor_file_path = getattr(args, "minicorpus_norm_factor_file_path", None) or args.norm_factor_file_path
    data = {"dataset_name": args.minicorpus_name,
            "raw_data_folder_path": str(Path(args.data_directory_path) / "silver" / args.minicorpus_name),
            "token_dict_folder_path": args.token_dictionary_file_path,
            "norm_factor_file_path": norm_factor_file_path,
            "tokenized_data_folder_path": str(dataset_path),
            "precomputed_split": str(index_split_path(dataset_path)),
            "precomputed_n_nonzero_tokens": None,
            "val_batch_ids": None,
            "test_batch_ids": None,
            "model_input_size": tokenization["model_input_size"],
            "n_neighs": tokenization["n_neighs"]}
    for key in NORM_METHOD_KEYS:
        data[key] = tokenization[key]
    for key in TOKENIZER_OPTION_DEFAULTS:
        if key != "seq_len_cell":
            data[key] = tokenization[key]
    return data


def make_run_config(base_config: dict,
                    run: dict,
                    data: dict,
                    tokenization: dict,
                    source: str,
                    args) -> dict:
    config = copy.deepcopy(base_config)
    config["data"].update(data)
    config["data"]["batch_size"] = args.batch_size
    config["data"]["num_workers"] = args.num_workers
    config["data"]["n_special_values"] = args.n_special_values
    config["data"]["vocab_size"] = args.vocab_size
    config["optimization"]["epochs"] = args.epochs
    config["optimization"]["warmup"] = args.warmup
    # Campaign-wide optimizer schedule (unset: the base config's); before the variant settings, none of which sets
    # these keys
    for key in ("start_lr", "lr", "final_lr"):
        if getattr(args, key, None) is not None:
            config["optimization"][key] = float(getattr(args, key))
    if getattr(args, "ema", None) is not None:
        config["optimization"]["ema"] = [float(value) for value in args.ema]
    config["state"]["folder_path"] = None
    config["state"]["load_checkpoint"] = True
    config["state"]["read_checkpoint"] = f"{config['state']['write_tag']}-latest.pth.tar"
    config["state"]["checkpoint_freq"] = args.epochs + 1  # never write epoch snapshots, only the latest checkpoint
    config["seed"] = run["seed"]
    config["code_version"] = args.code_version
    for key, value in run["training_options"].items():
        set_key(config, key, value, allow_new=True)
    for key, value in run["overrides"].items():
        set_key(config, key, value)
    for key, value in CAMPAIGN_OVERRIDES.get(run["variant"], {}).items():
        set_key(config, key, value, allow_new=True)
    if source == "corpus":
        data = config["data"]
        if data["seq_len_neighborhood"] != (data["n_segments"] - 1) * data["seq_len_cell"]:
            raise ValueError(f"{run['run_name']}: seq_len_neighborhood {data['seq_len_neighborhood']} is not "
                             f"{data['n_segments'] - 1} x seq_len_cell {data['seq_len_cell']}.")
        if data["seq_len_cell"] != CORPUS_SEQ_LEN_CELL[run["tokenization"]]:
            raise ValueError(f"{run['run_name']}: seq_len_cell {data['seq_len_cell']} is not the layout of "
                             f"{run['tokenization']}.")
        validate_model(config, run["run_name"])
    else:
        validate_config(config, tokenization, run["run_name"])
    return config


def write_text_atomic(file_path: Path, text: str):
    """Write a file under a temporary name and rename it: a job that reads it meanwhile (a regeneration while runs
    start) sees the old or the new file, never a partial one."""
    file_path = Path(file_path)
    temporary_file_path = file_path.with_name(f".{file_path.name}.tmp")
    temporary_file_path.write_text(text)
    os.replace(temporary_file_path, file_path)


def write_campaign_env(args, campaign_env_file_path: Path):
    """Campaign-level values of the job array (sourced by run_corpus_ablation_array.lsf and the submit script)."""
    values = {"EXPERIMENT_TAG": args.experiment_tag,
              "CODE_PATH": args.code_path,
              "CODE_VERSION": args.code_version,
              "DATA_DIRECTORY_PATH": args.data_directory_path,
              "SUBSET_SPLIT_FILE_PATH": args.subset_split_file_path,
              "MINICORPUS_NAME": args.minicorpus_name,
              "TOKEN_DICTIONARY_FILE_PATH": args.token_dictionary_file_path,
              "NORM_FACTOR_FILE_PATH": args.norm_factor_file_path,
              "PLAN_MD5": file_md5(args.plan_file_path),
              "BASE_CONFIG_MD5": file_md5(args.base_config_file_path),
              "CORPUS_CONFIG_MD5": file_md5(args.corpus_config_file_path)}
    write_text_atomic(campaign_env_file_path,
                      "# Written by generate_corpus_ablation_runs.py: campaign-level values, sourced by every element of\n"
                      "# run_corpus_ablation_array.lsf and by submit_corpus_ablation_array.sh (regenerate instead of "
                      "editing).\n" + "".join(f"{key}={shlex.quote(str(value))}\n" for key, value in values.items()))


def main(args):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.experiment_tag):
        raise ValueError(f"--experiment_tag {args.experiment_tag!r} may only contain letters, digits, '_' and '-'.")
    if not os.path.isabs(args.data_directory_path):
        raise ValueError("--data_directory_path must be absolute.")
    if not 0 <= args.warmup < args.epochs:
        raise ValueError(f"--warmup {args.warmup} must be at least 0 and below --epochs {args.epochs}.")
    lr_values = {key: getattr(args, key, None) for key in ("start_lr", "lr", "final_lr")}
    if any(value is not None and not value > 0 for value in lr_values.values()):
        raise ValueError(f"Learning rates must be positive: {lr_values}.")
    ema = getattr(args, "ema", None)
    if ema is not None and not 0 < ema[0] <= ema[1] <= 1:
        raise ValueError(f"--ema {ema} must be two momenta with 0 < start <= end <= 1.")
    args.code_version = read_code_version(args.code_path)
    with open(args.token_dictionary_file_path, "rb") as file:
        token_dict = pickle.load(file)
    args.vocab_size = len(token_dict)
    max_batch_value = max_batch_special_value(token_dict)
    if args.n_special_values < max_batch_value - 1:
        raise ValueError(f"--n_special_values {args.n_special_values} < {max_batch_value - 1}: the batch special value "
                         f"{max_batch_value} of the token dictionary would not fit.")
    tokenizations, variants = load_plan(args.plan_file_path)
    for name, seq_len_cell in CORPUS_SEQ_LEN_CELL.items():
        if tokenizations[name]["model_input_size"] != N_SEGMENTS * seq_len_cell:
            raise ValueError(f"Tokenization {name} of the plan is not {N_SEGMENTS} x {seq_len_cell} tokens.")
    minicorpus_toks = minicorpus_tokenizations(tokenizations)
    with open(args.base_config_file_path) as file:
        base_config = yaml.safe_load(file)
    with open(args.corpus_config_file_path) as file:
        corpus_data_config = yaml.safe_load(file)["data"]
    corpus_name = Path(expand_data_directory(corpus_data_config["tokenized_data_folder_path"],
                                             args.data_directory_path)).name.removesuffix(".dataset")
    if not Path(args.subset_split_file_path).name.startswith(f"{corpus_name}_precomputed_split_train_sub"):
        raise ValueError(f"--subset_split_file_path {args.subset_split_file_path} is not a training subset of the "
                         f"corpus {corpus_name}.")

    artifact_folder_path = Path(args.artifact_folder_path)
    config_folder_path = artifact_folder_path / "configs"
    os.makedirs(config_folder_path, exist_ok=True)
    # Corpus rows first; within each group replicate 1 of every variant first (a complete first pass early with 8 runs
    # at a time), each replicate in the plan's launch order
    runs = get_runs(variants)
    runs = sorted(runs, key=lambda run: (data_source(run["tokenization"]) != "corpus", run["replicate"]))
    rows = []
    for index, run in enumerate(runs, start=1):
        source = data_source(run["tokenization"])
        if source == "corpus":
            data = corpus_data(corpus_data_config, CORPUS_SEQ_LEN_CELL[run["tokenization"]], args)
            tokenization = tokenizations[run["tokenization"]]
        else:
            tokenization = minicorpus_toks[run["tokenization"]]
            data = minicorpus_data(tokenization, args)
        # Run ids carry a hash of the config (without the run folder, which contains the id)
        config = make_run_config(base_config, run, data, tokenization, source, args)
        config_hash = hashlib.sha1(yaml.dump(config, sort_keys=True).encode()).hexdigest()[:8]
        run_id = f"{run['run_name']}_{config_hash}"
        run_folder_path = artifact_folder_path / "runs" / run_id
        config["state"]["folder_path"] = str(run_folder_path)
        config_file_path = config_folder_path / f"{run_id}.yaml"
        write_text_atomic(config_file_path, yaml.dump(config, sort_keys=False))
        rows.append({"index": index, "run_id": run_id,
                     **{key: run[key] for key in ["run_name", "variant", "category", "label", "replicate", "seed"]},
                     "code_version": args.code_version, "config_file_path": config_file_path,
                     "run_folder_path": run_folder_path,
                     "eval_folder_path": artifact_folder_path / "eval" / run["variant"] / run_id, "source": source})
    for row in rows:
        for column in CORPUS_MANIFEST_COLUMNS:
            value = str(row[column])
            if not value.strip() or any(character in value for character in "\t\n\r"):
                raise ValueError(f"Manifest row {row['index']}: {column} {value!r} is empty or holds a tab/newline.")
    manifest_file_path = artifact_folder_path / "manifest.tsv"
    write_text_atomic(manifest_file_path, "\t".join(CORPUS_MANIFEST_COLUMNS) + "\n" + "".join(
        "\t".join(str(row[column]) for column in CORPUS_MANIFEST_COLUMNS) + "\n" for row in rows))
    write_campaign_env(args, artifact_folder_path / "campaign.env")
    n_corpus = sum(row["source"] == "corpus" for row in rows)
    print(f"Wrote {len(rows)} run configs to {config_folder_path}, the manifest to {manifest_file_path} and "
          f"{artifact_folder_path / 'campaign.env'} (code version: {args.code_version}).")
    print(f"Rows 1-{n_corpus}: corpus ({len({row['variant'] for row in rows[:n_corpus]})} variants), reading "
          f"{corpus_name} restricted to {Path(args.subset_split_file_path).name}; rows {n_corpus + 1}-{len(rows)}: "
          f"mini-corpus {args.minicorpus_name} (launchable once its tokenized datasets and split files exist).")
    optimization = yaml.safe_load(open(rows[0]["config_file_path"]))["optimization"]
    print(f"Schedule: {args.epochs} epochs, {args.warmup} warmup, batch {args.batch_size} on one GPU; lr "
          f"{optimization['start_lr']:g} -> {optimization['lr']:g} -> {optimization['final_lr']:g}, EMA "
          f"{optimization['ema']}, weight decay {optimization['weight_decay']:g} -> "
          f"{optimization['final_weight_decay']:g}, ipe_scale {optimization['ipe_scale']:g}; n_special_values "
          f"{args.n_special_values} (largest batch special value {max_batch_value}); vocabulary {args.vocab_size} "
          "tokens.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Processing command line arguments...')
    parser.add_argument('--plan_file_path', type=str, required=True, help='ablation_plan.yaml')
    parser.add_argument('--base_config_file_path', type=str, required=True, help='base_config.yaml')
    parser.add_argument('--corpus_config_file_path', type=str, required=True,
                        help="TERRA model config of the corpus (its data keys), e.g. hst_corpus_110m_knn10_seq256.yaml")
    parser.add_argument('--data_directory_path', type=str, required=True, help='DATASETS root (absolute).')
    parser.add_argument('--subset_split_file_path', type=str, required=True,
                        help='Subset split of the corpus training split (subsample_train_split.py).')
    parser.add_argument('--minicorpus_name', type=str, required=True,
                        help='Dataset name of the mini-corpus of the subset (silver and gold folders).')
    parser.add_argument('--token_dictionary_file_path', type=str, required=True, help='Human token dictionary.')
    parser.add_argument('--norm_factor_file_path', type=str, required=True,
                        help='Norm factors of the corpus training split (tie_break_mean, mean, nonzero_mean, ...).')
    parser.add_argument('--minicorpus_norm_factor_file_path', type=str, default=None,
                        help='Only if build_minicorpus.py filled factors (--fill_undetected_factors): its factor copy, '
                             'for the mini-corpus rows (default: --norm_factor_file_path; corpus rows always use it).')
    parser.add_argument('--artifact_folder_path', type=str, required=True, help='Folder of the campaign.')
    parser.add_argument('--experiment_tag', type=str, required=True, help='Prefix of the wandb run ids.')
    parser.add_argument('--epochs', type=int, required=True, help='Training epochs (e.g. 300).')
    parser.add_argument('--warmup', type=int, required=True, help='Warmup epochs (e.g. 3).')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size on the one GPU (global batch).')
    parser.add_argument('--start_lr', type=float, default=None,
                        help='Learning rate at the start of the warmup (default: the base config\'s).')
    parser.add_argument('--lr', type=float, default=None, help='Peak learning rate (default: the base config\'s).')
    parser.add_argument('--final_lr', type=float, default=None,
                        help='Learning rate the cosine decay ends at (default: the base config\'s).')
    parser.add_argument('--ema', type=float, nargs=2, default=None, metavar=('START', 'END'),
                        help='Target-encoder EMA momentum at the start and end of the schedule (default: the base '
                             'config\'s).')
    parser.add_argument('--num_workers', type=int, default=12, help='DataLoader workers per run.')
    parser.add_argument('--n_special_values', type=int, required=True,
                        help='Rows of the special value embedding; must cover the batch special values.')
    parser.add_argument('--code_path', type=str, required=True,
                        help='Pinned TERRA code (setup_code.sh with TERRA_COMMIT); its CODE_VERSION goes into the configs.')
    args = parser.parse_args()

    main(args)
