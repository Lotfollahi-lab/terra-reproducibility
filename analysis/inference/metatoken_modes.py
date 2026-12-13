"""
Inference modes of the batch metatoken for the pre-registered metatoken integration test (FARM_metatoken.md,
metatoken_testbeds/registry.yaml).

Which special_value_embed row the metatoken of each cell reads at inference is set by a forward pre-hook on the
special_value_embed module of the model that TERRA's infer() builds and loads (TERRA f025864e: one EMA target
encoder, EncoderMultiMaskWrapper -> backbone.special_value_embed). No checkpoint copy and no TERRA change.

- infer() binds load_checkpoint at module level (terra/inference/infer.py:24-26) and calls it once
  (infer.py:485-493). `metatoken_mode` swaps that module attribute for a wrapper that calls the original and then
  registers the hook on the loaded target encoder. The module object must come from importlib: the package
  terra.inference re-exports the FUNCTION infer under the same name, so `import terra.inference.infer as m` gives
  the function, and `from terra.inference import infer` is the torch.inference_mode wrapper whose __globals__ are
  torch's (its __wrapped__.__globals__ are the module dict).
- The campaign models (combined, count_encoding mlp, data.nz_spc true) call the table once per batch in
  return_layer_emb: special_value_embed(batch['values'][:, :n_special_tokens].int()) (gene_transformers.py:2706-2712),
  an int32 (B, n_special_tokens) tensor. The stored batch_value reaches values[:, 0] as float32 (exact below 2**24).
  value_bins models also call it with a 0-d tensor 0 (the zero-count row, :2687): passed through, counted.
- PAD (keep_special_tokens False) and NONE (special_tokens []) get a monitor hook that changes nothing and raises
  if an id is not 0 (PAD) or if any id is fed at all (NONE): the token-free paths never see a remap.
- Keep modes (REF-<section>, OWN, SWAP, MATCH) map stored values through a lookup (identity by default) and raise on
  any id outside the lookup's sources, so a section that carries another section's (or a borrowed) value cannot pass
  silently. Their lookups come from the section tables and the registry (`build_lookups`, modes.json of a cell set)
  and are refused when a target row is untrained, an OWN source is untrained, or a held-out source is trained
  (`check_trainedness`).
"""
from __future__ import annotations

import collections
import contextlib
import dataclasses
import hashlib
import importlib
import json
import re

import numpy as np

INFER_MODULE = 'terra.inference.infer'
HOOKED_NAME = 'special_value_embed'
TOKEN_FREE_MODES = ('NONE', 'PAD')
KEEP_MODE_KINDS = ('OWN', 'REF', 'SWAP', 'MATCH')
# The campaign's special value table: n_special_values 1448 (datasets/corpus_sub0p1pct.env N_SPECIAL_VALUES), so
# special_value_embed has 2 + 1448 rows (row 0 = padding); stored and fed values lie in 1..1449
N_SPECIAL_VALUES = 1448
N_TABLE_ROWS = N_SPECIAL_VALUES + 2
# Cell sets of held-out sections (and of borrowed slots): their stored rows must be untrained in every token run
HELDOUT_CELL_SETS = ('xhs1022', 'h2', 'cervilla')
# R1 aliases of the section tables (h2_sections.tsv match_token_section): the registered REF rows r1.ref_list[i]
REF_ALIASES = {'REF_a': 0, 'REF_b': 1, 'REF_c': 2}
# Lookup entry keys that define a mode (modes.json, record.json; the completeness rule compares these)
LOOKUP_KEYS = ('section', 'spv_key', 'stored', 'fed', 'fed_key')
MODES_FORMAT = 'terra_metatoken_modes_v1'


# ----------------------------------------------------------------------------------------------- values and rows

def spv_subtract(token_dict: dict) -> int:
    """Token id minus stored value of the spv_ block: min(spv id) - 2 - (number of keys containing 'cls'), as
    the tokenizer (cell_tokenizers.py:723-726 [f025864e], :621-624 [3a620d7]), test_model_checkpoint.py:296-300 and
    terra.datasets.special_values.spv_layout compute it ('cls' anywhere in the key, not startswith)."""
    spv_ids = [int(v) for k, v in token_dict.items() if str(k).startswith('spv_')]
    if not spv_ids:
        raise ValueError("The token dictionary has no 'spv_' keys.")
    n_cls = sum(1 for k in token_dict if 'cls' in str(k))
    return min(spv_ids) - 2 - n_cls


def spv_value(token_dict: dict, spv_key: str, subtract: int | None = None) -> int:
    """Stored value (= special_value_embed row) of an spv_ key, e.g. 'spv_1022_batch20'."""
    if spv_key not in token_dict:
        raise KeyError(f'{spv_key} is not in the token dictionary.')
    return int(token_dict[spv_key]) - (spv_subtract(token_dict) if subtract is None else int(subtract))


def section_value(token_dict: dict, section: str, subtract: int | None = None) -> int:
    """Stored value of a section '<dataset_id>_<batch>' (the batch id of its cell ids): spv_<section>."""
    return spv_value(token_dict, f'spv_{section}', subtract)


def stored_values_by_section(dataset) -> dict:
    """{section: {stored batch_value: rows}} of the rows a dataset reads (cell_id and batch_value only)."""
    from terra.datasets.utils import _batch_ids_from_cell_ids

    if 'batch_value' not in dataset.column_names:
        raise ValueError('The dataset has no batch_value column (tokenized without special tokens): keep modes '
                         'cannot run on it.')
    table = dataset.select_columns(['cell_id', 'batch_value']).with_format('arrow')[:]
    cell_ids = np.asarray(table.column('cell_id').to_pylist(), dtype='U')
    raw = table.column('batch_value').to_pylist()
    values = np.asarray([v[0] if isinstance(v, list) and len(v) == 1 else v for v in raw])
    if values.dtype == object:
        raise ValueError('batch_value holds rows with other than one value.')
    sections = _batch_ids_from_cell_ids(cell_ids) if len(cell_ids) else np.asarray([], dtype='U')
    out = collections.defaultdict(collections.Counter)
    for section, value in zip(sections.tolist(), values.tolist()):
        out[str(section)][int(value)] += 1
    return {s: dict(c) for s, c in out.items()}


def check_section_values(dataset, token_dict: dict, spv_keys: dict | None = None) -> dict:
    """Critique issue 9: every row of every section stores the value of the section's own spv_ key
    (spv_<section>; for a dataset with borrowed slots, the key given in `spv_keys`). Raises on a missing key, a
    section with another or several values, or value 0. Returns {section: {key, value, rows}}."""
    subtract = spv_subtract(token_dict)
    stored = stored_values_by_section(dataset)
    report, problems = {}, []
    for section, counts in sorted(stored.items()):
        key = (spv_keys or {}).get(section, f'spv_{section}')
        try:
            expected = spv_value(token_dict, key, subtract)
        except KeyError as error:
            problems.append(f'{section}: {error}')
            continue
        if set(counts) != {expected} or expected == 0:
            problems.append(f'{section}: stored {sorted(counts)} ({sum(counts.values())} rows), expected {expected} '
                            f'({key})')
        report[section] = {'key': key, 'value': expected, 'rows': int(sum(counts.values()))}
    if problems:
        raise ValueError('Stored batch values differ from the token dictionary: ' + '; '.join(problems))
    return report


def trained_rows(checkpoint: dict, n_rows: int) -> np.ndarray:
    """Rows of special_value_embed that got a gradient in training (P0-1): the rows of the optimizer's exp_avg_sq
    of shape (n_rows, D) with a non-zero sum. Raises unless exactly one such state exists."""
    weight = [v for k, v in checkpoint['target_encoder'].items() if k.endswith(f'{HOOKED_NAME}.weight')]
    if len(weight) != 1 or weight[0].shape[0] != n_rows:
        raise ValueError(f'expected one {HOOKED_NAME}.weight with {n_rows} rows in target_encoder')
    states = [s['exp_avg_sq'] for s in ((checkpoint.get('opt') or {}).get('state') or {}).values()
              if 'exp_avg_sq' in s and tuple(s['exp_avg_sq'].shape) == tuple(weight[0].shape)]
    if len(states) != 1:
        raise ValueError(f'{len(states)} optimizer states of shape {tuple(weight[0].shape)}: cannot tell the '
                         'special value table apart')
    return (states[0].float().sum(1) > 0).cpu().numpy()


def normalize_gpu_name(name) -> str:
    """GPU names compared across LSF and CUDA spellings: lowercase letters and digits only, so that 'NVIDIA L40S'
    (torch.cuda.get_device_name) equals 'NVIDIAL40S' (lshosts -gpu -w, bsub gmodel)."""
    return re.sub('[^a-z0-9]', '', str(name or '').lower())


def canonical_sha256(obj) -> str:
    """sha256 of the canonical JSON of `obj` (sorted keys, no spaces): the identity of a lookup or a definition."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), default=str)
                          .encode('utf-8')).hexdigest()


# ------------------------------------------------------------------------------------------------------- modes

@dataclasses.dataclass
class Mode:
    """name: 'NONE' | 'PAD' | 'OWN' | 'REF-<section>' | 'SWAP' | 'MATCH' (or a suffixed repeat, e.g. 'PAD-r2').
    keep: keep_special_tokens of infer(). lookup: stored value -> fed value (keep modes; identity entries allowed).
    entries: the per-section lookup of a cell set ({section, spv_key, stored, fed, fed_key}, `build_lookups`)."""
    name: str
    keep: bool
    lookup: dict | None = None
    entries: list | None = None

    def __post_init__(self):
        kind = self.kind
        if kind in TOKEN_FREE_MODES:
            if self.keep or self.lookup is not None:
                raise ValueError(f'{self.name}: a token-free mode has keep False and no lookup.')
        elif kind in KEEP_MODE_KINDS:
            if not self.keep or not self.lookup:
                raise ValueError(f'{self.name}: a keep mode needs keep True and a non-empty lookup.')
        else:
            raise ValueError(f'unknown mode {self.name!r}')

    @property
    def kind(self) -> str:
        return self.name.split('-', 1)[0]

    def lookup_record(self) -> list:
        """The per-section lookup as modes.json and record.json hold it (LOOKUP_KEYS; [] for NONE and PAD)."""
        return [{key: entry[key] for key in LOOKUP_KEYS} for entry in (self.entries or [])]

    def sha256(self) -> str:
        return canonical_sha256(self.lookup_record())


class SpecialValueHook:
    """Forward pre-hook of special_value_embed: remaps (keep modes) or only watches (NONE, PAD) the ids."""

    def __init__(self, mode: Mode, n_rows: int, n_special_tokens: int):
        import torch

        self.mode, self.n_rows, self.n_special_tokens = mode, int(n_rows), int(n_special_tokens)
        if mode.kind == 'NONE' and self.n_special_tokens != 0:
            raise ValueError('NONE is the mode of models without metatokens (special_tokens []).')
        if mode.kind != 'NONE' and self.n_special_tokens != 1:
            raise ValueError(f'{mode.name}: expected one metatoken, the model has {self.n_special_tokens}.')
        self.lut = torch.arange(self.n_rows, dtype=torch.long)
        self.allowed = torch.zeros(self.n_rows, dtype=torch.bool)
        if mode.lookup is not None:
            for source, target in mode.lookup.items():
                for value in (source, target):
                    if not 0 < int(value) < self.n_rows:
                        raise ValueError(f'{mode.name}: value {value} outside 1..{self.n_rows - 1}')
                self.lut[int(source)] = int(target)
                self.allowed[int(source)] = True
        self._device = None
        self.calls = self.zero_calls = self.cells = 0
        self.inputs, self.outputs = collections.Counter(), collections.Counter()

    def _on(self, device):
        if self._device != device:
            self.lut, self.allowed, self._device = self.lut.to(device), self.allowed.to(device), device

    @staticmethod
    def _histogram(ids, counter):
        import torch
        if ids.numel():
            values, counts = torch.unique(ids, return_counts=True)
            counter.update(dict(zip(values.cpu().tolist(), counts.cpu().tolist())))

    def __call__(self, module, args):
        ids = args[0]
        if ids.dim() == 0:  # value_bins + nz_spc: the zero-count row, special_value_embed(torch.tensor(0))
            if int(ids) != 0:
                raise RuntimeError(f'{self.mode.name}: 0-d special value call with id {int(ids)}')
            self.zero_calls += 1
            return None
        if ids.dim() != 2 or ids.shape[1] != self.n_special_tokens:
            raise RuntimeError(f'{self.mode.name}: special value ids of shape {tuple(ids.shape)}, expected '
                               f'(batch, {self.n_special_tokens})')
        self.calls += 1
        self.cells += int(ids.shape[0])
        self._histogram(ids, self.inputs)
        kind = self.mode.kind
        if kind == 'NONE':
            if ids.numel():
                raise RuntimeError('NONE: the model was fed metatoken values')
            return None
        if kind == 'PAD':
            if bool((ids != 0).any()):
                raise RuntimeError(f'PAD: non-zero metatoken ids {sorted(set(ids.flatten().tolist()) - {0})}')
            self._histogram(ids, self.outputs)
            return None
        self._on(ids.device)
        long_ids = ids.long()
        if bool((long_ids < 0).any()) or bool((long_ids >= self.n_rows).any()):
            raise RuntimeError(f'{self.mode.name}: ids outside the table of {self.n_rows} rows')
        unknown = ~self.allowed[long_ids]
        if bool(unknown.any()):
            raise RuntimeError(f'{self.mode.name}: stored metatoken values {sorted(set(long_ids[unknown].tolist()))} '
                               'are not in the lookup')
        fed = self.lut[long_ids].to(ids.dtype)
        self._histogram(fed, self.outputs)
        return (fed,)

    def record(self) -> dict:
        return {'calls': self.calls, 'zero_calls': self.zero_calls, 'cells': self.cells,
                'input_histogram': {str(k): int(v) for k, v in sorted(self.inputs.items())},
                'output_histogram': {str(k): int(v) for k, v in sorted(self.outputs.items())}}


@contextlib.contextmanager
def metatoken_mode(mode: Mode, n_rows: int, n_special_tokens: int):
    """Within the block, every infer() call loads its target encoder through a wrapper of load_checkpoint that
    registers a SpecialValueHook for `mode` on its one special_value_embed (n_rows rows). Yields a dict that holds
    the hook and the load record; on a normal exit it raises unless exactly one model was loaded and hooked."""
    import torch
    from terra.utils import helper

    module = importlib.import_module(INFER_MODULE)
    original = module.load_checkpoint
    if original is not helper.load_checkpoint:
        raise RuntimeError(f'{INFER_MODULE}.load_checkpoint is not terra.utils.helper.load_checkpoint (patched '
                           'already, or another TERRA): refusing to hook.')
    hook = SpecialValueHook(mode, n_rows, n_special_tokens)
    state = {'hook': hook, 'loads': 0, 'modules': [], 'epoch': None, 'handles': []}

    def load_and_hook(*args, **kwargs):
        out = original(*args, **kwargs)
        target_encoder = out[2]
        found = [(name, sub) for name, sub in target_encoder.named_modules()
                 if name.rsplit('.', 1)[-1] == HOOKED_NAME]
        if len(found) != 1 or not isinstance(found[0][1], torch.nn.Embedding):
            raise RuntimeError(f'expected one nn.Embedding {HOOKED_NAME} in the target encoder, found '
                               f'{[name for name, _ in found]}')
        name, embedding = found[0]
        if embedding.num_embeddings != n_rows:
            raise RuntimeError(f'{name} has {embedding.num_embeddings} rows, expected {n_rows}')
        state['handles'].append(embedding.register_forward_pre_hook(hook))
        state['modules'].append(name)
        state['loads'] += 1
        state['epoch'] = out[5]
        return out

    module.load_checkpoint = load_and_hook
    try:
        yield state
    finally:
        module.load_checkpoint = original
        for handle in state['handles']:
            handle.remove()
    if state['loads'] != 1 or hook.calls == 0:
        raise RuntimeError(f'{mode.name}: {state["loads"]} model loads and {hook.calls} hooked calls in the '
                           'block (expected one infer() call that reached the table)')


def expected_histograms(mode: Mode, rows) -> tuple[dict, dict]:
    """The input and output histograms the hook must record when it embeds `rows` (rows.parquet: section,
    batch_value) in `mode`: PAD {0: n} both; NONE empty; keep modes the stored values x rows per section and the
    lookup's image of them."""
    n = int(len(rows))
    if mode.kind == 'NONE':
        return {}, {}
    if mode.kind == 'PAD':
        return ({'0': n}, {'0': n}) if n else ({}, {})
    stored = collections.Counter(int(v) for v in rows['batch_value'].tolist())
    fed = collections.Counter()
    for value, count in stored.items():
        fed[int(mode.lookup[value])] += count
    return ({str(k): int(v) for k, v in sorted(stored.items())},
            {str(k): int(v) for k, v in sorted(fed.items())})


# ------------------------------------------------------------------------------------------- lookups (modes.json)

def resolve_token_section(name: str, registry: dict) -> str:
    """A section key of the section tables, with the R1 aliases REF_a/b/c resolved to r1.ref_list[0/1/2]."""
    name = str(name or '').strip()
    if name in REF_ALIASES:
        refs = list(((registry.get('r1') or {}).get('ref_list') or []))
        index = REF_ALIASES[name]
        if len(refs) <= index:
            raise ValueError(f'{name}: the registry has {len(refs)} r1.ref_list sections (R1 not applied?).')
        return str(refs[index])
    return name


def ref_sections(registry: dict) -> list:
    """The registered REF rows (r1.ref_list, R1 rule R1-e); ValueError before R1."""
    refs = [str(s) for s in ((registry.get('r1') or {}).get('ref_list') or [])]
    if not refs:
        raise ValueError('The registry has no r1.ref_list (the REF rows are fixed at R1).')
    return refs


def phase_modes(registry: dict, phase: str, arm: str, cell_set: str) -> list:
    """Mode names of a run of `arm` (A0/A1/A2) on `cell_set` in `phase` (registry modes): its 'all' entries, then
    the set's own; 'REF' expands to REF-<section> for every registered REF row."""
    spec = ((registry.get('modes') or {}).get(str(phase)) or {}).get(arm) or {}
    names = []
    for name in list(spec.get('all') or []) + list(spec.get(cell_set) or []):
        expanded = [f'REF-{s}' for s in ref_sections(registry)] if name == 'REF' else [str(name)]
        names += [n for n in expanded if n not in names]
    return names


def keep_mode_names(registry: dict, cell_set: str) -> list:
    """The keep modes of `cell_set` in any token arm (phase 1b): the modes of its modes.json."""
    names = []
    for arm in ('A1', 'A2'):
        for name in phase_modes(registry, '1b', arm, cell_set):
            if name.split('-', 1)[0] in KEEP_MODE_KINDS and name not in names:
                names.append(name)
    return names


def build_lookups(rows, tables, registry: dict, token_dict: dict, cell_set: str) -> dict:
    """The keep modes of `cell_set` (registry modes, phase 1b) as Mode objects with their per-section lookups
    (modes.json, section 6.3 of the spec): sources are the stored values of the sections in `rows` (rows.parquet:
    section, spv_key, batch_value), targets spv_value(fed_key) with fed_key
      REF-<s>: spv_<s>;  OWN: the section's own key;  SWAP: spv_<swap_token_section>;
      MATCH: spv_<match_token_section> (aliases REF_a/b/c resolved to r1.ref_list).
    `tables`: {cell set: its section table as a DataFrame indexed by section} (the swap/match targets). Every source
    and target must lie in 1..N_TABLE_ROWS-1, a section must store one value, and a lookup must be a function of the
    stored value. The lookups depend only on the dictionary, the section tables and the registry."""
    subtract = spv_subtract(token_dict)
    names = keep_mode_names(registry, cell_set)
    if not names:
        return {}
    sections = {}
    for section, part in rows.groupby('section', sort=True):
        values = sorted(set(int(v) for v in part['batch_value'].tolist()))
        keys = sorted(set(str(k) for k in part['spv_key'].tolist()))
        if len(values) != 1 or len(keys) != 1:
            raise ValueError(f'{cell_set}/{section}: stored values {values}, keys {keys} (expected one each).')
        sections[str(section)] = (values[0], keys[0], int(len(part)))
    table = tables.get(cell_set) if isinstance(tables, dict) else tables
    modes = {}
    for name in names:
        kind = name.split('-', 1)[0]
        entries, lookup, problems = [], {}, []
        for section, (stored, spv_key, n_cells) in sections.items():
            try:
                if kind == 'OWN':
                    fed_key = spv_key
                elif kind == 'REF':
                    fed_key = f"spv_{name.split('-', 1)[1]}"
                else:
                    column = 'swap_token_section' if kind == 'SWAP' else 'match_token_section'
                    if table is None or section not in table.index or column not in table.columns:
                        raise ValueError(f'no {column} for {section} in the section table')
                    target = resolve_token_section(table.loc[section, column], registry)
                    if not target:
                        raise ValueError(f'{column} of {section} is empty')
                    fed_key = f'spv_{target}'
                fed = spv_value(token_dict, fed_key, subtract)
            except (KeyError, ValueError) as error:
                problems.append(f'{section}: {error}')
                continue
            for label, value in (('source', stored), ('target', fed)):
                if not 0 < int(value) < N_TABLE_ROWS:
                    problems.append(f'{section}: {label} {value} outside 1..{N_TABLE_ROWS - 1}')
            if kind == 'OWN' and fed != stored:
                problems.append(f'{section}: stores {stored}, its key {spv_key} has the value {fed}')
            if lookup.get(stored, fed) != fed:
                problems.append(f'{section}: stored value {stored} maps to {lookup[stored]} and {fed}')
            lookup[stored] = fed
            entries.append({'section': section, 'spv_key': spv_key, 'stored': int(stored), 'fed': int(fed),
                            'fed_key': fed_key, 'n_cells': n_cells})
        if kind == 'SWAP' and len(set(e['fed'] for e in entries)) != len(entries):
            problems.append('SWAP gives two sections the same token (not a permutation)')
        if problems:
            raise ValueError(f'{cell_set} {name}: ' + '; '.join(problems))
        modes[name] = Mode(name, True, lookup, entries=entries)
    return modes


def modes_document(modes: dict) -> dict:
    """{mode name: {kind, lookup, sha256}} of a modes.json."""
    return {name: {'kind': mode.kind, 'lookup': mode.lookup_record(), 'sha256': mode.sha256()}
            for name, mode in modes.items()}


def check_trainedness(mode: Mode, trained, cell_set: str) -> list:
    """Problems of a keep mode on a run with trained rows `trained` (bool per table row, `trained_rows`); the caller
    refuses on any: REF/SWAP/MATCH targets must be trained, OWN sources must be trained, and the sources of the
    held-out sets (HELDOUT_CELL_SETS: borrowed slots and held-out rows) must be untrained."""
    if mode.kind in TOKEN_FREE_MODES:
        return []
    trained = np.asarray(trained, dtype=bool)

    def is_trained(value):
        return 0 <= int(value) < len(trained) and bool(trained[int(value)])
    problems = []
    for entry in mode.entries or [{'section': '?', 'spv_key': '?', 'stored': s, 'fed': f, 'fed_key': '?'}
                                  for s, f in (mode.lookup or {}).items()]:
        if mode.kind in ('REF', 'SWAP', 'MATCH') and not is_trained(entry['fed']):
            problems.append(f"{mode.name}: target {entry['fed_key']} (row {entry['fed']}) of {entry['section']} is "
                            'untrained')
        if mode.kind == 'OWN' and not is_trained(entry['stored']):
            problems.append(f"{mode.name}: source {entry['spv_key']} (row {entry['stored']}) of {entry['section']} "
                            'is untrained')
        if cell_set in HELDOUT_CELL_SETS and is_trained(entry['stored']):
            problems.append(f"{mode.name}: source {entry['spv_key']} (row {entry['stored']}) of the held-out section "
                            f"{entry['section']} is trained (held-out rows and borrowed slots must be untrained)")
    return problems
