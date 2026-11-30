"""
This script checks whether an ablation run has finished training and, if so, packages its run folder for
`harmonize_tokenize_embed_pipeline`, which expects `model_config.yaml`, `model_checkpoint.pt`, `token_dictionary.pkl`
and `norm_factors.csv` in the model folder (the mouse model folders held copies; here they are symlinks to the training
params, the latest checkpoint, the token dictionary and the normalization factors).

A run trained with a gene panel registry (TERRA records `data.gene_panel_registry_path` and
`data.gene_panel_registry_sha256` in params.yaml) is embedded with the registry copy `gene_panel_registry.json` that
`train()` writes into the run folder; packaging checks that it has the recorded sha256, and links the recorded path
into a run folder that has no copy. Likewise for the training-gene list `training_genes.json` of a run trained with
one (TERRA records `data.training_genes` with the sha256 of its genes), which inference applies by default.

A run is finished when its latest checkpoint (`<state.write_tag>-latest.pth.tar`, i.e. `terra-latest.pth.tar`) was saved
at the end of the last epoch (`epoch == epochs - 1` without `iter_number`; mid-epoch saves carry `iter_number`). It is
packaged only if the weights of its target encoder (the encoder the evaluation embeds with) are finite.

Exit codes: 0 finished (and packaged unless --check_only), 3 not finished.

Usage:
```bash
python package_run.py --run_folder_path [RUN_FOLDER] --norm_factor_file_path [NORM_FACTORS] [--check_only]
```
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import yaml

NOT_FINISHED_EXIT_CODE = 3
# Registry copy in a run or model folder (TERRA terra.tokenizers.gene_panels.REGISTRY_FILE_NAME)
GENE_PANEL_REGISTRY_FILE_NAME = "gene_panel_registry.json"
# Training-gene list in a run or model folder (TERRA terra.tokenizers.training_genes.TRAINING_GENES_FILE)
TRAINING_GENES_FILE_NAME = "training_genes.json"


def gene_panel_registry_links(run_folder_path: Path, params: dict) -> dict:
    """
    Nothing for a run trained without a gene panel registry or whose run folder holds the copy that train() writes;
    a link to `data.gene_panel_registry_path` for a run folder without the copy. The file used must have the sha256
    that params.yaml records (TERRA refuses to embed with another registry).
    """
    recorded_sha256 = params["data"].get("gene_panel_registry_sha256")
    if not recorded_sha256:
        return {}
    copy_path = run_folder_path / GENE_PANEL_REGISTRY_FILE_NAME
    recorded_path = params["data"].get("gene_panel_registry_path")
    registry_file_path = copy_path if copy_path.exists() else (Path(recorded_path) if recorded_path else None)
    if registry_file_path is None or not registry_file_path.is_file():
        raise FileNotFoundError(f"{run_folder_path} was trained with the gene panel registry {recorded_sha256[:12]}, "
                                f"but neither {copy_path.name} in the run folder nor data.gene_panel_registry_path "
                                f"({recorded_path}) exists.")
    sha256 = hashlib.sha256(registry_file_path.read_bytes()).hexdigest()
    if sha256 != recorded_sha256:
        raise ValueError(f"{registry_file_path} has sha256 {sha256[:12]}, but {run_folder_path} was trained with the "
                         f"gene panel registry {recorded_sha256[:12]}.")
    return {} if registry_file_path == copy_path else {GENE_PANEL_REGISTRY_FILE_NAME: registry_file_path}


def training_gene_list_links(run_folder_path: Path, params: dict) -> dict:
    """
    Nothing for a run trained without a training-gene list or whose run folder holds the list that train() writes; a
    link to the recorded path (`data.training_genes.path`) for a run folder without it. The list used must have the
    genes whose sha256 params.yaml records (TERRA refuses another list).
    """
    record = params["data"].get("training_genes")
    if not isinstance(record, dict) or record.get("status") != "written":
        return {}
    copy_path = run_folder_path / TRAINING_GENES_FILE_NAME
    recorded_path = record.get("path")
    list_file_path = copy_path if copy_path.exists() else (Path(recorded_path) if recorded_path else None)
    if list_file_path is None or not list_file_path.is_file():
        raise FileNotFoundError(f"{run_folder_path} was trained with the training-gene list "
                                f"{record.get('sha256', '')[:12]}, but neither {copy_path.name} in the run folder nor "
                                f"data.training_genes.path ({recorded_path}) exists.")
    genes = json.loads(list_file_path.read_text())["genes"]
    # TERRA's genes_sha256: the sorted unique gene ids joined by newlines
    sha256 = hashlib.sha256("\n".join(sorted(set(genes))).encode("utf-8")).hexdigest()
    if sha256 != record.get("sha256"):
        raise ValueError(f"{list_file_path} holds genes with sha256 {sha256[:12]}, but {run_folder_path} was trained "
                         f"with the training-gene list {record.get('sha256', '')[:12]}.")
    return {} if list_file_path == copy_path else {TRAINING_GENES_FILE_NAME: list_file_path}


def main(args):
    run_folder_path = Path(args.run_folder_path)
    params_file_path = run_folder_path / "params.yaml"
    if not params_file_path.exists():
        print(f"{run_folder_path} has no params.yaml yet.")
        sys.exit(NOT_FINISHED_EXIT_CODE)
    with open(params_file_path) as file:
        params = yaml.safe_load(file)
    checkpoint_file_path = run_folder_path / f"{params['state']['write_tag']}-latest.pth.tar"
    if not checkpoint_file_path.exists():
        print(f"{run_folder_path} has no latest checkpoint ({checkpoint_file_path.name}) yet.")
        sys.exit(NOT_FINISHED_EXIT_CODE)

    checkpoint = torch.load(checkpoint_file_path, map_location="cpu", weights_only=False)
    epochs = params["optimization"]["epochs"]
    if checkpoint["epoch"] != epochs - 1 or "iter_number" in checkpoint:
        print(f"{run_folder_path} is not finished: latest checkpoint is epoch {checkpoint['epoch']} "
              f"(iter_number {checkpoint.get('iter_number')}) of {epochs} epochs.")
        sys.exit(NOT_FINISHED_EXIT_CODE)
    print(f"{run_folder_path} finished {epochs} epochs (final loss {checkpoint.get('loss')}).")
    if args.check_only:
        return
    non_finite = [name for name, tensor in checkpoint["target_encoder"].items()
                  if torch.is_floating_point(tensor) and not torch.isfinite(tensor).all()]
    if non_finite:
        raise ValueError(f"{checkpoint_file_path}: {len(non_finite)} target encoder tensors are not finite, e.g. "
                         f"{non_finite[:3]}.")

    links = {"model_config.yaml": params_file_path,
             "model_checkpoint.pt": checkpoint_file_path,
             "token_dictionary.pkl": Path(params["data"]["token_dict_folder_path"]),
             "norm_factors.csv": Path(args.norm_factor_file_path),
             **gene_panel_registry_links(run_folder_path, params),
             **training_gene_list_links(run_folder_path, params)}
    for link_name, target_path in links.items():
        if not target_path.exists():
            raise FileNotFoundError(f"{target_path} does not exist.")
        link_path = run_folder_path / link_name
        link_path.unlink(missing_ok=True)
        link_path.symlink_to(target_path)
    print(f"Packaged {run_folder_path} for evaluation.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Processing command line arguments...')
    parser.add_argument('--run_folder_path',
                        type=str,
                        required=True,
                        help='Run folder (state.folder_path of the run config).')
    parser.add_argument('--norm_factor_file_path',
                        type=str,
                        required=True,
                        help='Per-gene normalization factors of the dataset (linked into the run folder).')
    parser.add_argument('--check_only',
                        action='store_true',
                        help='Only check whether training has finished.')
    args = parser.parse_args()

    main(args)
