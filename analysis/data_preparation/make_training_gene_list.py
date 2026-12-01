"""
Training-gene list of a model: the vocabulary genes with a raw count > 0 in
at least one training cell (TERRA terra.tokenizers.training_genes), from a
norm factor file of compute_cohort_norm_factors.py.

TERRA's train() writes this list into the run folder (training_genes.json)
for runs started with training-gene lists. Run folders created before (e.g.
a retrain launched on TERRA 88a04b8, which TERRA leaves without a list also
when the run is resumed: params.yaml then records data.training_genes status
'not_written') and released models have none, so inference uses all genes
for them; this script makes the list for them. It prints the list's numbers
and writes the file only with --output. A run whose params.yaml records that
train() could not derive a list ('unavailable', e.g. norm factors that do not
cover its training cells) or was told not to ('disabled') is refused unless
--force is given.

Adding a list changes how the run is evaluated from then on
(test_model_checkpoint.py --training_genes auto applies it); with --output in
a run folder that already holds evaluation outputs computed without a list,
the script warns, and test_model_checkpoint.py refuses to mix the two under
the same output names.

The norm factors must cover the model's training cells:
- the train-only file (<cohort>_train_norm_factors.csv with its .json record,
  written since terra-reproducibility 19bf480e) for a run with held-out
  batches: the record's excluded batches must include the run's
  data.val_batch_ids / data.test_batch_ids, and --n_training_cells (the
  number of rows of the training split) is compared with the record's cells;
- an all-cell file for a model trained on all cells (e.g. TERRA-112M): a file
  with a record (--no-exclude_heldout_batches), or a file written before
  19bf480e with --legacy_all_cells_file, which reads column n_cells (its
  n_nonzero_cells column overstates the genes expressed).

Light (a CSV and the token dictionary); runs on a head node with TERRA's
environment and a TERRA with terra.tokenizers.training_genes: until it is
merged into feat/compact-tokenized-data, an export of
origin/review/gene-panel-training-genes first on PYTHONPATH (do not switch
the shared TERRA checkout, which queued training jobs read):

    git -C $TERRA_CHECKOUT fetch origin
    git -C $TERRA_CHECKOUT archive origin/review/gene-panel-training-genes src | tar -x -C <dir>
    PYTHONPATH=<dir>/src python make_training_gene_list.py ...

Usage:
```bash
# A run folder created before training-gene lists (reads params.yaml)
python make_training_gene_list.py --params [RUN_FOLDER]/params.yaml \
    --n_training_cells 96031937 --output [RUN_FOLDER]/training_genes.json
# Explicit files
python make_training_gene_list.py --norm_factor_file_path [NORM_FACTORS_CSV] \
    --token_dictionary_file_path [TOKEN_DICT_PKL] --heldout_batch_ids 49_batch0 ...
```
"""

import argparse
import os
import pickle
import sys
from pathlib import Path

import yaml

try:
    from terra.tokenizers.gene_panels import vocabulary_gene_ids
    from terra.tokenizers.training_genes import (
        TRAINING_GENES_FILE, TrainingGenesUnavailable, derive_training_genes,
        genes_sha256, write_training_genes)
except ImportError as error:  # pragma: no cover
    sys.exit(f'This TERRA has no training-gene lists ({error}): put an export '
             'of a TERRA with terra.tokenizers.training_genes first on '
             'PYTHONPATH (origin/review/gene-panel-training-genes, or '
             'feat/compact-tokenized-data once merged; see the docstring).')

# Files of test_model_checkpoint.py's evaluations in a run folder
EVALUATION_OUTPUTS = ('adata_*.h5ad', '*_test_set.json', '*_metrics.csv')


def expand(path):
    """A path with environment variables (e.g. ${TERRA_DATA_DIR}) and ~ expanded."""
    return None if path is None else os.path.expanduser(os.path.expandvars(str(path)))


def inputs_of(args):
    """
    Norm factor file, token dictionary and held-out batches of the run, and
    the record of the list its params.yaml holds ({} if none).
    """
    norm_factor_file_path = args.norm_factor_file_path
    token_dictionary_file_path = args.token_dictionary_file_path
    heldout = list(args.heldout_batch_ids or [])
    record = {}
    if args.params:
        with open(args.params) as file:
            params = yaml.safe_load(file)
        data = params.get('data') or {}
        if isinstance(data.get('training_genes'), dict):
            record = data['training_genes']
        norm_factor_file_path = norm_factor_file_path or data.get('norm_factor_file_path')
        token_dictionary_file_path = token_dictionary_file_path or data.get('token_dict_folder_path')
        heldout += [b for key in ('val_batch_ids', 'test_batch_ids') for b in (data.get(key) or [])]
    if not norm_factor_file_path or not token_dictionary_file_path:
        raise SystemExit('Give --params, or --norm_factor_file_path and --token_dictionary_file_path.')
    return (expand(norm_factor_file_path), expand(token_dictionary_file_path), sorted(set(heldout)),
            record)


def evaluation_outputs(folder):
    """Evaluation outputs of test_model_checkpoint.py in a run folder."""
    return sorted({path.name for pattern in EVALUATION_OUTPUTS for path in Path(folder).glob(pattern)})


def main(args):
    norm_factor_file_path, token_dictionary_file_path, heldout, record = inputs_of(args)
    status = record.get('status')
    recorded_sha256 = record.get('sha256') if status == 'written' else None
    if status in ('unavailable', 'disabled'):
        message = (f"{args.params} records that train() wrote no training-gene list for this run ({status}: "
                   f"{record.get('reason') or status}). A list made from these inputs may not describe its training "
                   'data (e.g. genes it trained on would be left out at inference).')
        if not args.force:
            raise SystemExit(f'{message} Pass --force to make one anyway.')
        print(f'Warning: {message} --force: continuing.')
    elif status == 'not_written':
        print(f'{args.params} records that train() wrote no list when the run resumed (status not_written): '
              'this script makes it.')
    with open(token_dictionary_file_path, 'rb') as file:
        token_dict = pickle.load(file)
    vocabulary = vocabulary_gene_ids(token_dict)
    column = 'n_cells' if args.legacy_all_cells_file else 'n_nonzero_cells'
    try:
        genes, source = derive_training_genes(
            norm_factor_file_path, vocabulary, heldout_batch_ids=heldout,
            n_training_rows=args.n_training_cells, column=column,
            require_record=not args.legacy_all_cells_file)
    except TrainingGenesUnavailable as error:
        raise SystemExit(f'No training-gene list: {error}.')
    source['created_with'] = 'terra-reproducibility make_training_gene_list.py'
    print(f'Norm factors: {norm_factor_file_path} (column {column})')
    print(f'Token dictionary: {token_dictionary_file_path}')
    print(f'Held-out batches checked: {len(heldout)}')
    print(f"Vocabulary genes: {source['n_vocabulary_genes']:,}")
    if 'n_vocabulary_genes_probed' in source:
        print(f"Probed in the cells of the norm factors: {source['n_vocabulary_genes_probed']:,}")
    print(f'Expressed in >= 1 cell (the list): {len(genes):,}, sha256 {genes_sha256(genes)[:12]}')
    if 'n_training_cells' in source:
        print(f"Cells of the norm factors: {source['n_training_cells']:,}")
    for note in source.get('notes', []):
        print(f'Note: {note}')
    if recorded_sha256 and recorded_sha256 != genes_sha256(genes):
        # Inference refuses a list other than the one params.yaml records
        raise SystemExit(f'{args.params} records another training-gene list ({recorded_sha256[:12]}): the run '
                         'trained with that list; copy its training_genes.json instead.')
    if not args.output:
        print(f'Nothing written (pass --output, e.g. <run folder>/{TRAINING_GENES_FILE}).')
        return genes
    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise SystemExit(f'{output} exists; pass --overwrite to replace it.')
    existing = evaluation_outputs(output.parent)
    if existing and output.name == TRAINING_GENES_FILE:
        print(f'Warning: {output.parent} holds {len(existing)} evaluation outputs computed before this list (e.g. '
              f"{', '.join(existing[:3])}). test_model_checkpoint.py --training_genes auto applies the list from now "
              'on and refuses to evaluate a dataset whose earlier epochs used other genes under the same names: '
              're-evaluate those epochs with the list (move their outputs away), or keep all genes with '
              '--training_genes none.')
    write_training_genes(output, genes, source, token_dict=token_dict,
                         created_by='terra-reproducibility make_training_gene_list.py',
                         overwrite=args.overwrite)
    print(f'Wrote {output}.')
    return genes


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--params', type=str, default=None,
                        help="A run's params.yaml: its data.norm_factor_file_path, data.token_dict_folder_path "
                             'and held-out batches (data.val_batch_ids / data.test_batch_ids).')
    parser.add_argument('--norm_factor_file_path', type=str, default=None,
                        help='Norm factor CSV (with its .json record next to it); overrides --params.')
    parser.add_argument('--token_dictionary_file_path', type=str, default=None,
                        help="The model's token dictionary (.pkl); overrides --params.")
    parser.add_argument('--heldout_batch_ids', type=str, nargs='*', default=[],
                        help='Further batches the model did not train on (<dataset_id>_<batch>).')
    parser.add_argument('--n_training_cells', type=int, default=None,
                        help='Number of training rows of the model (e.g. the rows of its training split): more '
                             "than the record's cells is refused, fewer gives a superset (with a note).")
    parser.add_argument('--legacy_all_cells_file', action='store_true',
                        help='The norm factors are an all-cell file without a record (written before '
                             'terra-reproducibility 19bf480e): read column n_cells (for models trained on all '
                             'cells, e.g. TERRA-112M).')
    parser.add_argument('--output', type=str, default=None,
                        help=f'File to write (e.g. <run folder>/{TRAINING_GENES_FILE}); without it nothing is '
                             'written.')
    parser.add_argument('--overwrite', action='store_true',
                        help='Replace an existing --output file.')
    parser.add_argument('--force', action='store_true',
                        help="Make a list for a run whose params.yaml records that train() wrote none because it "
                             "could not derive one ('unavailable') or was told not to ('disabled').")
    main(parser.parse_args())
