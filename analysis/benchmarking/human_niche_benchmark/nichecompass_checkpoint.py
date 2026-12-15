"""Per-epoch checkpoints for NicheCompass training, so a run cut by the queue walltime continues in the next job.

NicheCompass' Trainer has no resume, and its source is not edited here. Two points of it are wrapped instead:

* ``Trainer.is_early_stopping`` runs at the end of every epoch, after the epoch logs and the best model state are
  updated. After it returns, the full training state is written to ``<dir>/checkpoint.pt`` (temporary file, then
  renamed, so a job killed while writing leaves the previous checkpoint intact).
* The epoch loop is ``for self.epoch in range(n_epochs)`` in ``nichecompass.train.trainer``, entered right after
  the optimizer is built. ``range`` is shadowed in that module by a function that, the first time it is called
  after ``Trainer.train`` starts (no other ``range`` call lies between the two), loads the checkpoint into the
  trainer and returns ``range(last_epoch + 1, n_epochs)``. Every other call is the builtin ``range``.

Saved: model weights and the dynamic decoder masks (non-persistent buffers), optimizer state (incl. learning-rate
reductions), epoch logs, early-stopping state, best model state/masks/epoch, training time, RNG states, and
whether early stopping had already stopped training. The train/validation split is seeded in the Trainer, so a
resumed run uses the same split. A checkpoint is only loaded when its run settings equal the current ones.
"""
import builtins
import copy
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from nichecompass.train import trainer as trainer_module
from nichecompass.train.trainer import Trainer
from nichecompass.train.utils import _restore_buffers

MASK_TAG = 'dynamic_decoder_mask'


def _masks(model):
    return {n: b.detach().clone() for n, b in model.named_buffers() if MASK_TAG in n}


def enable(checkpoint_dir, settings: dict):
    """Patch the Trainer to save after every epoch and resume from ``checkpoint_dir``.

    settings: run settings that must match for a checkpoint to be reused (dataset, genes, hyperparameters).
    """
    path = Path(checkpoint_dir) / 'checkpoint.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    state = dict(trainer=None, armed=False, stopped=False)
    orig_train, orig_is_early_stopping = Trainer.train, Trainer.is_early_stopping

    def train(self, *args, **kwargs):
        state.update(trainer=self, armed=True, stopped=False)
        try:
            return orig_train(self, *args, **kwargs)
        finally:
            state['armed'] = False

    def is_early_stopping(self):
        stop = orig_is_early_stopping(self)
        save(self, stop)
        return stop

    def save(tr, stop):
        ckpt = dict(
            settings=settings, epoch=tr.epoch, stopped=bool(stop),
            model=tr.model.state_dict(), masks=_masks(tr.model), optimizer=tr.optimizer.state_dict(),
            epoch_logs=dict(tr.epoch_logs), early_stopping=copy.deepcopy(vars(tr.early_stopping)),
            best_model_state_dict=tr.best_model_state_dict, best_model_dynamic_masks=tr.best_model_dynamic_masks,
            best_epoch=getattr(tr, 'best_epoch', None), training_time=tr.training_time,
            rng=dict(numpy=np.random.get_state(), torch=torch.get_rng_state(),
                     cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None))
        tmp = path.with_suffix('.pt.tmp')
        torch.save(ckpt, tmp)
        os.replace(tmp, path)
        print(f'Checkpoint saved after epoch {tr.epoch + 1} -> {path}', flush=True)

    def load(tr):
        if not path.exists():
            print(f'No checkpoint at {path}; training from the start.', flush=True)
            return 0
        ckpt = torch.load(path, map_location=tr.device, weights_only=False)
        if ckpt['settings'] != settings:
            raise ValueError(f'Checkpoint {path} was written with other settings:\n  {ckpt["settings"]}\n'
                             f'  now: {settings}\nUse another --checkpoint_dir.')
        tr.model.load_state_dict(ckpt['model'])
        _restore_buffers(tr.model, ckpt['masks'])
        tr.model.update_reconstructed_features()
        tr.optimizer.load_state_dict(ckpt['optimizer'])
        tr.epoch_logs = defaultdict(list, ckpt['epoch_logs'])
        vars(tr.early_stopping).update(ckpt['early_stopping'])
        tr.best_model_state_dict = ckpt['best_model_state_dict']
        tr.best_model_dynamic_masks = ckpt['best_model_dynamic_masks']
        tr.best_epoch = ckpt['best_epoch']
        tr.training_time = ckpt['training_time']
        np.random.set_state(ckpt['rng']['numpy'])
        torch.set_rng_state(ckpt['rng']['torch'].cpu())   # map_location moves it to the GPU
        if ckpt['rng']['cuda'] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt['rng']['cuda']])
        state['stopped'] = ckpt['stopped']
        lr = tr.optimizer.param_groups[0]['lr']
        print(f'Resumed from {path}: {ckpt["epoch"] + 1} epochs done, lr {lr:g}, '
              f'early stopping had {"" if ckpt["stopped"] else "not "}stopped training.', flush=True)
        return ckpt['epoch'] + 1

    def epoch_range(*args):
        if state['armed']:
            state['armed'] = False
            (n_epochs,) = args
            start = load(state['trainer'])
            if state['stopped']:
                start = n_epochs   # finished in an earlier job: go straight to the best-model reload
            return builtins.range(start, n_epochs)
        return builtins.range(*args)

    trainer_module.range = epoch_range
    Trainer.train = train
    Trainer.is_early_stopping = is_early_stopping
    return path
