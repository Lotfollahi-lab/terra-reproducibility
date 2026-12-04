"""
Offline tests of the corpus ablation campaign: generate_corpus_ablation_runs.py (configs of the corpus and mini-corpus
rows, run ids, refusals) and submit_corpus_ablation_array.sh (row selection and refusals, as a dry run with stub
bjobs/md5sum). Needs pyyaml; the corpus config is TERRA's hst_corpus_110m_knn10_seq256.yaml (--corpus_config, e.g.
from the pinned code folder of the campaign).

Usage:
```bash
python test_corpus_ablation.py --corpus_config /nfs/team361/sb75/terra_corpus_ablation/configs/model/hst_corpus_110m/hst_corpus_110m_knn10_seq256.yaml
```
"""

import argparse
import contextlib
import io
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generate_corpus_ablation_runs as gen  # noqa: E402
from ablation_utils import get_runs, load_plan  # noqa: E402
from corpus_ablation_utils import (CORPUS_SEQ_LEN_CELL, index_split_path, minicorpus_dataset_path,  # noqa: E402
                                   minicorpus_tokenizations)

N_PASS = 0


def check(condition, message):
    global N_PASS
    if not condition:
        raise AssertionError(message)
    N_PASS += 1
    print(f"PASS {message}")


def raises(function, exception, text=""):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            function()
    except exception as e:
        return text in str(e)
    return False


def setup(root: Path, corpus_config: Path):
    code_path = root / "terra_corpus_ablation"
    (code_path / "configs/model/hst_corpus_110m").mkdir(parents=True)
    (code_path / "CODE_VERSION").write_text("terra 3a620d7ae1f70525aafa596aab367f7648d053c0\n")
    shutil.copy(corpus_config, code_path / "configs/model/hst_corpus_110m/hst_corpus_110m_knn10_seq256.yaml")
    data_directory = root / "DATASETS"
    (data_directory / "tokenizer").mkdir(parents=True)
    token_dict = {"<pad>": 0, "<cls>": 1, **{f"ENSG{i:011d}": 2 + i for i in range(100)}, "spt_batch": 102}
    for i, key in enumerate(["spv_xenium", "spv_homo_sapiens", "spv_lung"] + [f"spv_{d}_batch{k}" for d in (1020, 1022)
                                                                                for k in range(40)]):
        token_dict[key] = 103 + i
    token_dict_path = data_directory / "tokenizer" / "token_dictionary_homo_sapiens.pkl"
    token_dict_path.write_bytes(pickle.dumps(token_dict))
    norm_factors = root / "hst_corpus_110m_train_norm_factors.csv"
    norm_factors.write_text("gene_id,mean,tie_break_mean\n")
    corpus_name = "hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_16_8704"
    # Copies, as the test edits the plan
    shutil.copy(HERE / "ablation_plan.yaml", root / "ablation_plan.yaml")
    shutil.copy(HERE / "base_config.yaml", root / "base_config.yaml")
    return types.SimpleNamespace(
        plan_file_path=str(root / "ablation_plan.yaml"), base_config_file_path=str(root / "base_config.yaml"),
        corpus_config_file_path=str(code_path / "configs/model/hst_corpus_110m/hst_corpus_110m_knn10_seq256.yaml"),
        data_directory_path=str(data_directory),
        subset_split_file_path=str(data_directory / "tokenizer" / f"{corpus_name}_precomputed_split_train_sub0p1pct.pkl"),
        minicorpus_name="hst_corpus_110m_train_sub0p1pct_knn10", token_dictionary_file_path=str(token_dict_path),
        norm_factor_file_path=str(norm_factors), artifact_folder_path=str(root / "artifacts" / "corpus0p1_ablation"),
        experiment_tag="corpus0p1", epochs=300, warmup=3, batch_size=128, num_workers=12, n_special_values=1448,
        code_path=str(code_path)), corpus_name


def read_manifest(path: Path):
    lines = path.read_text().splitlines()
    header = lines[0].split("\t")
    return [dict(zip(header, line.split("\t"))) for line in lines[1:]]


def test_generator(root: Path, corpus_config: Path):
    args, corpus_name = setup(root, corpus_config)
    with contextlib.redirect_stdout(io.StringIO()) as log:
        gen.main(argparse.Namespace(**vars(args)))
    artifact = Path(args.artifact_folder_path)
    rows = read_manifest(artifact / "manifest.tsv")
    tokenizations, variants = load_plan(args.plan_file_path)
    runs = get_runs(variants)
    n_corpus = sum(run["tokenization"] in CORPUS_SEQ_LEN_CELL for run in runs)
    check(len(rows) == len(runs) == 139 and n_corpus == 67, f"139 rows, 67 corpus rows ({log.getvalue().splitlines()[1]})")
    check([row["source"] for row in rows] == ["corpus"] * 67 + ["minicorpus"] * 72, "corpus rows come first")
    configs = {row["variant"] + "_" + row["replicate"]: yaml.safe_load(open(row["config_file_path"])) for row in rows}
    base = configs["base_1"]
    corpus_path = f"{args.data_directory_path}/gold/cell-graph-tokenizer/hst_corpus_110m/{corpus_name}.dataset"
    check(base["data"]["tokenized_data_folder_path"] == corpus_path and "${" not in yaml.dump(base),
          "corpus rows read the corpus (site variables expanded)")
    check(base["data"]["precomputed_split"] == args.subset_split_file_path
          and base["data"]["precomputed_n_nonzero_tokens"] is None, "restricted to the subset; lengths derived")
    check((base["data"]["seq_len_cell"], base["data"]["seq_len_neighborhood"], base["data"]["n_segments"],
           base["data"]["n_neighs"], base["data"]["tokenized_seq_len_cell"], base["data"]["truncate_neighbors"],
           base["data"]["model_input_size"]) == (64, 640, 11, 16, 512, True, 8704), "base reads 10 x 64 of 16 x 512")
    check(base["data"]["count_count_norm_method"] == "shifted_log"
          and base["data"]["rank_tie_break_norm_factor"] == "tie_break_mean", "base uses the corpus tokenization")
    check((base["data"]["batch_size"], base["optimization"]["epochs"], base["optimization"]["warmup"],
           base["data"]["n_special_values"], base["state"]["checkpoint_freq"]) == (128, 300, 3, 1448, 301),
          "batch 128, 300 epochs, warmup 3, only the latest checkpoint")
    check(base["data"]["vocab_size"] == len(pickle.load(open(args.token_dictionary_file_path, "rb"))), "vocab size")
    for variant, length in [("combined_16_seq_len", 16), ("combined_32_seq_len", 32), ("combined_128_seq_len", 128),
                            ("combined_256_seq_len", 256)]:
        data = configs[f"{variant}_1"]["data"]
        check((data["seq_len_cell"], data["seq_len_neighborhood"], data["tokenized_data_folder_path"])
              == (length, 10 * length, corpus_path), f"{variant} reads 10 x {length} of the corpus")
    check(configs["coord_aligned_1"]["meta"]["cell_pos_enc"] == "coord"
          and configs["coord_aligned_1"]["meta"]["fp32_position_encoding"] is True
          and "fp32_position_encoding" not in configs["base_1"]["meta"], "coordinate arm in fp32 only")
    check(configs["no_metatk_1"]["meta"]["special_tokens"] == []
          and configs["metatoken_dropout_1"]["mask"]["special_token_pad_ratio"] == 0.5, "metatoken arms")
    check([configs[f"base_{r}"]["seed"] for r in (1, 2, 3)] == [1000, 2000, 3000], "replicate seeds")
    mini_toks = minicorpus_tokenizations(tokenizations)
    for variant, tokenization_name in [("mean", "mean"), ("cell_neigh_tokenizer_rank", "cell_neigh"),
                                       ("pearson_residuals", "pearson_residuals")]:
        data = configs[f"{variant}_1"]["data"]
        dataset_path = minicorpus_dataset_path(mini_toks[tokenization_name], args.data_directory_path,
                                               args.minicorpus_name)
        check(data["tokenized_data_folder_path"] == str(dataset_path)
              and data["precomputed_split"] == str(index_split_path(dataset_path))
              and "tiesbytie_break_mean" in dataset_path.name and data["rank_tie_break_norm_factor"] == "tie_break_mean"
              and data["dataset_name"] == args.minicorpus_name, f"{variant}: mini-corpus dataset and index split")
    check(configs["cell_neigh_tokenizer_rank_1"]["data"]["tokenizer_type"] == "cell_neigh"
          and configs["cell_neigh_tokenizer_rank_1"]["data"]["model_input_size"] == 128, "cell-neighborhood arm")
    run_ids = [row["run_id"] for row in rows]
    with contextlib.redirect_stdout(io.StringIO()):
        gen.main(argparse.Namespace(**vars(args)))
    check([row["run_id"] for row in read_manifest(artifact / "manifest.tsv")] == run_ids, "run ids are stable")
    campaign = (artifact / "campaign.env").read_text()
    check("PLAN_MD5=" in campaign and "CODE_VERSION='terra 3a620d7" in campaign, "campaign.env")
    small = argparse.Namespace(**{**vars(args), "n_special_values": 10})
    check(raises(lambda: gen.main(small), ValueError, "would not fit"), "too few special values are refused")
    wrong = argparse.Namespace(**{**vars(args), "subset_split_file_path": "/x/other_precomputed_split_train_sub1.pkl"})
    check(raises(lambda: gen.main(wrong), ValueError, "not a training subset"), "a split of another corpus is refused")
    return args, rows


def test_submit(root: Path, args, rows):
    bin_folder = root / "bin"
    bin_folder.mkdir()
    (bin_folder / "bjobs").write_text("#!/bin/bash\nif [ -n \"${BJOBS_ERROR:-}\" ]; then echo \"${BJOBS_ERROR}\" >&2; "
                                      "exit 255; fi\ncat \"${BJOBS_OUTPUT:-/dev/null}\"\n")
    md5 = shutil.which("md5sum")
    (bin_folder / "md5sum").write_text("#!/bin/bash\n" + (f'exec {md5} "$@"\n' if md5 else
                                                          'printf "%s  %s\\n" "$(md5 -q "$1")" "$1"\n'))
    for path in bin_folder.iterdir():
        path.chmod(0o755)
    env_file = root / "test.env"
    env_file.write_text("\n".join([
        f'EXPERIMENT_TAG="{args.experiment_tag}"', f'ARTIFACT_FOLDER_PATH="{args.artifact_folder_path}"',
        f'PLAN_FILE_PATH="{args.plan_file_path}"', f'BASE_CONFIG_FILE_PATH="{args.base_config_file_path}"',
        f'CORPUS_CONFIG_FILE_PATH="{args.corpus_config_file_path}"', f'CODE_PATH="{args.code_path}"',
        f'ENV_PATH="{Path(sys.executable).parent.parent}"', "MAX_CONCURRENT=8", 'RUN_LIMIT=""', 'RESERVATION=""',
        'GPU_MODEL=""']) + "\n")

    def submit(*extra, env=None):
        result = subprocess.run(["bash", str(HERE / "submit_corpus_ablation_array.sh"), str(env_file), *extra],
                                capture_output=True, text=True,
                                env={**os.environ, "PATH": f"{bin_folder}:{os.environ['PATH']}", "DRY_RUN": "1",
                                     **(env or {})})
        return result.returncode, result.stdout + result.stderr

    status, out = submit()
    check(status == 0 and "Nothing to submit" in out and "waiting for data: 139" in out, "no data: nothing submitted")
    # The corpus dataset and the subset split appear
    corpus_dataset = yaml.safe_load(open(rows[0]["config_file_path"]))["data"]["tokenized_data_folder_path"]
    Path(corpus_dataset).mkdir(parents=True)
    Path(args.subset_split_file_path).write_bytes(b"")
    for row in rows[:2]:  # two corpus runs are trained
        Path(row["run_folder_path"]).mkdir(parents=True)
        (Path(row["run_folder_path"]) / "training_complete").write_text("trained\n")
    status, out = submit()
    check(status == 0 and "DRY_RUN: bsub -J corpus0p1_train\\[3-67\\]%8" in out and "trained: 2" in out
          and "waiting for data: 72" in out, "corpus rows not trained are submitted, 8 at a time")
    check("training-parallel" not in out and "-gpu" not in out, "queue and GPU from the job script by default")
    status, out = submit("1-10,60-70", env={"GPU_MODEL": "NVIDIAH200", "RESERVATION": "lotfollahi-training-parallel"})
    check(status == 0 and "[3-10,60-67]" in out.replace("\\", ""), "a row selection is honoured")
    check("gmodel=NVIDIAH200" in out and "-U lotfollahi-training-parallel" in out, "GPU model and reservation options")

    # Rows by ablation category or variant (stages of one ablated component at a time)
    def ranges(indices):
        indices, parts = sorted(indices), []
        for index in indices:
            if parts and parts[-1][1] == index - 1:
                parts[-1][1] = index
            else:
                parts.append([index, index])
        return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in parts)

    trained = {int(row["index"]) for row in rows[:2]}
    for spec, members in [("base,masking_ratio", lambda row: row["category"] in ("base", "masking_ratio")),
                          ("08_mask", lambda row: row["variant"] == "08_mask"),
                          ("1-3,metatoken", lambda row: int(row["index"]) <= 3 or row["category"] == "metatoken")]:
        expected = {int(row["index"]) for row in rows if members(row)} - trained
        status, out = submit(spec)
        check(status == 0 and f"[{ranges(expected)}]" in out.replace("\\", ""),
              f"rows selected by {spec!r}: [{ranges(expected)}]")
    check("category" in out and "metatoken_dropout" in out and "to submit" in out, "the dry run lists the selected runs")
    status, out = submit("masking")
    check(status != 0 and "neither a row range nor a category" in out and "masking_ratio" in out,
          "an unknown name is refused, with the categories")
    bjobs_output = root / "bjobs.txt"
    bjobs_output.write_text("corpus0p1_train[5] RUN\ncorpus0p1_train[7] PEND\ncorpus0p1_train[8] UNKWN\n"
                            "corpus0p1_train[9] DONE\ncorpus0p1_train[10] EXIT\nother_train[11] RUN\n"
                            "corpus0p1_train_x[12] RUN\n")
    status, out = submit(env={"BJOBS_OUTPUT": str(bjobs_output)})
    check(status == 0 and "queued or running: 3" in out and "[3-4,6,9-67]" in out.replace("\\", ""),
          "rows pending, running or unknown in an array of the campaign are skipped, finished or failed ones submitted")
    status, out = submit(env={"BJOBS_ERROR": "Job <corpus0p1_train*> is not found"})
    check(status == 0 and "queued or running: 0" in out, "no job of the campaign in bjobs: nothing is skipped")
    status, out = submit(env={"BJOBS_ERROR": "LSF is down. Please wait ..."})
    check(status != 0 and "bjobs failed" in out, "refuses when bjobs fails (queued rows unknown)")
    with open(args.plan_file_path, "a") as file:
        file.write("\n# changed\n")
    try:
        status, out = submit()
        check(status != 0 and "changed since the configs were generated" in out, "refuses configs of an older plan")
    finally:
        text = Path(args.plan_file_path).read_text()
        Path(args.plan_file_path).write_text(text.removesuffix("\n# changed\n"))


def test_schedule(root: Path, args):
    """The campaign-wide optimizer schedule (--start_lr/--lr/--final_lr/--ema), the env file's values and the wrapper
    generate_corpus_ablation_runs.sh (in their own artifact folders: the submit tests use the first manifest)."""
    schedule = {"batch_size": 288, "warmup": 60, "start_lr": 1e-06, "lr": 6e-05, "final_lr": 1e-06, "ema": [0.9995, 1.0]}
    direct = argparse.Namespace(**{**vars(args), **schedule,
                                   "artifact_folder_path": str(root / "artifacts" / "schedule_direct")})
    with contextlib.redirect_stdout(io.StringIO()) as log:
        gen.main(direct)
    rows = read_manifest(Path(direct.artifact_folder_path) / "manifest.tsv")
    configs = {row["variant"] + "_" + row["replicate"]: yaml.safe_load(open(row["config_file_path"])) for row in rows}
    base_config = yaml.safe_load(open(args.base_config_file_path))["optimization"]
    for name in ("base_1", "combined_256_seq_len_1", "mean_1", "cell_neigh_tokenizer_rank_1"):
        optimization, data = configs[name]["optimization"], configs[name]["data"]
        check((data["batch_size"], optimization["warmup"], optimization["start_lr"], optimization["lr"],
               optimization["final_lr"], optimization["ema"]) == (288, 60, 1e-06, 6e-05, 1e-06, [0.9995, 1.0])
              and all(optimization[key] == base_config[key]
                      for key in ("weight_decay", "final_weight_decay", "ipe_scale", "clip_grad", "epochs")),
              f"{name}: the campaign schedule, the rest of the base config's optimization")
    check("lr 1e-06 -> 6e-05 -> 1e-06, EMA [0.9995, 1.0]" in log.getvalue(), "the schedule is printed")
    for bad, text in [({"warmup": 300}, "below --epochs"), ({"ema": [0.999, 0.99]}, "start <= end"),
                      ({"lr": 0.0}, "must be positive")]:
        check(raises(lambda: gen.main(argparse.Namespace(**{**vars(direct), **bad})), ValueError, text),
              f"refuses {bad}")
    # The repository's env file holds this schedule
    env_path = HERE / "datasets" / "corpus_sub0p1pct.env"
    values = subprocess.run(["bash", "-c", 'source "$1" && echo "$BATCH_SIZE|$WARMUP|$START_LR|$LR|$FINAL_LR|$EMA|$EPOCHS"',
                             "bash", str(env_path)], capture_output=True, text=True, check=True).stdout.strip()
    check(values == "288|60|1.0e-06|6.0e-05|1.0e-06|0.9995 1.0|300", f"datasets/corpus_sub0p1pct.env schedule: {values}")
    # The wrapper passes every value of an env file: the same run ids as the direct call
    env_file = root / "schedule.env"
    env_file.write_text("\n".join([
        f'EXPERIMENT_TAG="{args.experiment_tag}"',
        f'ARTIFACT_FOLDER_PATH="{root / "artifacts" / "schedule_wrapper"}"',
        f'PLAN_FILE_PATH="{args.plan_file_path}"', f'BASE_CONFIG_FILE_PATH="{args.base_config_file_path}"',
        f'CORPUS_CONFIG_FILE_PATH="{args.corpus_config_file_path}"', f'DATA_DIRECTORY_PATH="{args.data_directory_path}"',
        f'SUBSET_SPLIT_FILE_PATH="{args.subset_split_file_path}"', f'MINICORPUS_NAME="{args.minicorpus_name}"',
        f'TOKEN_DICTIONARY_FILE_PATH="{args.token_dictionary_file_path}"',
        f'NORM_FACTOR_FILE_PATH="{args.norm_factor_file_path}"', f'CODE_PATH="{args.code_path}"',
        f'ENV_PATH="{Path(sys.executable).parent.parent}"', "EPOCHS=300", "WARMUP=60", "BATCH_SIZE=288",
        "START_LR=1.0e-06", "LR=6.0e-05", "FINAL_LR=1.0e-06", 'EMA="0.9995 1.0"', "NUM_WORKERS=12",
        "N_SPECIAL_VALUES=1448"]) + "\n")
    result = subprocess.run(["bash", str(HERE / "generate_corpus_ablation_runs.sh"), str(env_file)],
                            capture_output=True, text=True)
    check(result.returncode == 0, f"the wrapper runs ({result.stderr.strip()[-300:]})")
    wrapper_rows = read_manifest(root / "artifacts" / "schedule_wrapper" / "manifest.tsv")
    check([row["run_id"] for row in wrapper_rows] == [row["run_id"] for row in rows],
          "the wrapper writes the configs of the direct call (same run ids)")
    # Without the schedule values: the base config's (the defaults of the direct call)
    env_file.write_text("\n".join(line for line in env_file.read_text().splitlines()
                                  if not line.startswith(("START_LR=", "LR=", "FINAL_LR=", "EMA="))) + "\n")
    result = subprocess.run(["bash", str(HERE / "generate_corpus_ablation_runs.sh"), str(env_file)],
                            capture_output=True, text=True)
    unset = yaml.safe_load(open(read_manifest(root / "artifacts" / "schedule_wrapper" / "manifest.tsv")[0]
                                ["config_file_path"]))["optimization"]
    check(result.returncode == 0 and (unset["start_lr"], unset["lr"], unset["final_lr"], unset["ema"])
          == (base_config["start_lr"], base_config["lr"], base_config["final_lr"], base_config["ema"]),
          "an env file without the schedule keeps the base config's")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus_config", required=True)
    parser.add_argument("--scratch", default=None)
    cli = parser.parse_args()
    root = Path(cli.scratch or tempfile.mkdtemp(prefix="test_corpus_ablation_")).resolve()
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    args, rows = test_generator(root, Path(cli.corpus_config))
    test_schedule(root, args)
    test_submit(root, args, rows)
    print(f"\nAll {N_PASS} checks passed.")


if __name__ == "__main__":
    main()
