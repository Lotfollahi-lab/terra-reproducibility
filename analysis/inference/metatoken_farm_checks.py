#!/usr/bin/env python
"""
Phase-0 farm checks of the metatoken integration test (FARM_metatoken.md, section 1; read-only).

One script for the P0 checks of the design (synthesis/phase0_farm_checks.txt, the critique) and the inference checks
I-1 to I-3, run in the farm venv on an interactive CPU node. It reads, never writes (except the --report_json file):
checkpoints (torch.load, mmap), token dictionaries, the 0.1 % subset's composition table, silver h5ad files
(obs/var/uns/obsm through h5py), the corpus's arrow files (pyarrow memory map), runs.tsv. Python byte-code writing is
switched off. Prints a compact report, the R1 proposal block and a GO / WARN / FAIL summary; the exit status is 1 if
any FAIL. Each check is guarded: a crash is a FAIL line and the other checks still run.

Checks (--checks / --skip; default: all; `rows` scans the corpus's cell ids, a few minutes with 8 workers):
  packages      scib_metrics, harmonypy, scvi, jax, pynndescent, ... in this interpreter (versions; imported)
  terra         I-1: the eval TERRA export (--terra_src): TERRA_COMMIT is f025864e, inference/infer.py present
  runs          the 9 ep299 checkpoints of base / no_metatk / metatoken_dropout x the registered replicates: manifest
                row, run folder, training_complete, params (special_tokens, pad ratio, seed, epochs, split, dictionary;
                I-2: gt_type combined, count_encoding mlp, data.nz_spc, n_special_values 1448, the raw data folder,
                training_genes.json), checkpoint epoch; scoring records of xhs1022 (seconds, cached adata)
  dictionaries  the campaign's token dictionary vs test_model_checkpoint.py's hard-coded one (md5, spv_ values,
                value offset spv_idx_subtract, spt_batch = 106 as cell_datasets.py hard-codes); I-3: sha256 of the
                runs' dictionary, the /nfs copy and the corpus record's token_dictionary_sha256, the corpus record's
                include_special_tokens, special_tokens, storage_format, n_neighs, model_input_size, the value range
  composition   index cells per section of the 0.1 % subset (T-own, REF, MATCH rows), batch_value_ok, held-out
                sections absent, Cervilla MATCH candidates (assay x panel x tissue)
  tokens        special_value_embed tables of every run: trained rows (Adam exp_avg_sq > 0), norms (target encoder),
                trained set == the composition's sections, T-own / REF / MATCH rows trained, H1 / H2 / borrow-slot rows
                untrained; REF proposal
  labels        T-own / H2 / H1 silver files: sample names against the tables, niche_type / cell_type coverage, label
                sets and overlaps (H2 shared labels and donor x label strata with >= --min_cells per panel, T-own
                pairs, niche12 / niche19 vs NICHE_NAMES), shared genes 5K vs 256
  slides        xhs1022 (and xhs1011 siblings) Xenium instrument:slide from obs_names (XETG<n>__<slide>__)
  duplication   xhs1022 batch0-3 vs the training sections xhs1011 batch12/13 (obs_names, slide+cell id, xy)
  regions       P0-13: every silver section of the five skin datasets audited for several acquisition regions filed
                under one section in one coordinate frame (1022_batch30 holds the BK22 C1 region of another slide): its
                duplicated rows (a row at the position of an earlier row, or a copy of a cell id on its first copy:
                their own verdict, >= 1 % of the rows decide); on its distinct rows, per key (obs_names
                instrument:slide:region folder, which outranks the sheet columns; xenium_id; Xenium slide + region
                number; slide / section ids; placeholders such as 'nan' / 'MISSING' count as missing) the regions
                (>= 50 cells and >= 0.5 %) and strays, and the copies of repeated Xenium cell ids within one value of
                the acquisition keys (a second output filed under the section repeats ids of the first, also where the
                obs names carry no output folder, as in xhs1000); on TERRA's graph (16 nearest neighbours on obsm
                spatial, self excluded, per section) the foreign-neighbour fraction; an overlay (fraction >= 0.01 and
                the regions' boxes overlapping by >= 0.3; touching pieces are border contact) in an H2 primary section
                FAILs, in another testbed section WARNs with an R1 exclusion proposal; close pairs, from the
                coordinates alone (every section): the share of cells whose nearest neighbour lies within 0.25 x the
                dataset's spacing (real cell centroids never nearly coincide; overlaid tissue does) corroborates an
                overlay or not (without them, a large overlay is verified instead of FAILed), turns a border contact
                whose mixed cells coincide into a partial overlay, and alone (the section, or a cluster of close cells
                in one part of it) WARNs a testbed section to verify (alone: fast, --checks regions)
  corpus        the corpus's features (batch_value present, type) without opening its arrow files
  rows          scan of the corpus's cell_id and *_value columns (--scan_workers processes): stored batch_value ==
                spv_<section> - spv_idx_subtract for every row of the five skin datasets (heavy: minutes)
  seeds         seed SD of the xhs1022 NMI / ARI from <artifact>/eval_xhs1022/runs.tsv (pooled within variants)
  cost          free space
  (with tokens) borrow: C0, the 12 borrowed Cervilla slots (cervilla_sections.tsv borrowed_slot, else
                spv_1022_batch38..49) have keys, are held out and untrained in every token run
  proposals     the rules of registry.yaml applied to these facts (R1-a H2 label, R1-b town labels, R1-e REF list,
                R1-f MATCH: the h2 part, the Cervilla part with match_candidates.tsv once the Cervilla data exist):
                the R1 proposal block; --report_json writes every line and the proposals (its sha256 goes into r1)

usage (farm, interactive CPU job, e.g. bsub -Is -q normal -n 8 -M 32000 -R "select[mem>32000] rusage[mem=32000]" bash):
  /nfs/team361/sb75/.venvs/terra/bin/python -B metatoken_farm_checks.py [--checks rows,...] [--scan_workers 8] \
      [--report_json <path>]
  (the regions check alone, 2 cores and 8 GB: --checks regions --report_json <path>)
"""
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import csv  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import pickle  # noqa: E402
import re  # noqa: E402
import shlex  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import Counter, OrderedDict, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

ARTIFACT_FOLDER = '/nfs/team361/sb75/terra-reproducibility/artifacts/corpus0p1_ablation'
DATA_DIRECTORY = '/lustre/scratch126/cellgen/lotfollahi/DATASETS'
# test_model_checkpoint.py:153-154 reads this dictionary (the campaign trained with campaign.env's)
EVAL_TOKEN_DICTIONARY = '/nfs/team361/sb75/DATASETS/tokenizer/token_dictionary_homo_sapiens.pkl'
SILVER_ROOTS = (f'{DATA_DIRECTORY}/silver', '/nfs/team361/sb75/DATASETS/silver',
                '/lustre/scratch126/cellgen/team361/DATASETS/silver')
CORPUS_COHORT = 'hst_corpus_110m'
ARMS = OrderedDict([('base', (['batch'], 0.0)), ('no_metatk', ([], None)), ('metatoken_dropout', (['batch'], 0.5))])
DATASET_IDS = ('1000', '1009', '1010', '1011', '1022')
SPT_BATCH_HARDCODED = 106          # TERRA datasets/cell_datasets.py:608 item['batch_token'] = 106
XENIUM_SLIDE = re.compile(r'(XETG\d+)__(\d+)__')
LABEL_COLUMNS = ('niche_type', 'cell_type', 'NICHE_NAMES', 'Annotation', 'niche12', 'lvl5_annotation', 'niche19',
                 'lvl5_annotation_all', 'disease_overall', 'Site_status', 'Timepoint')
SAMPLE_COLUMNS = ('sample', 'sample_id')
SLIDE_COLUMN_HINTS = ('slide', 'xenium_id', 'region', 'run')
ID_COLUMNS = ('cell_id', 'original_cell_id')
# Xenium cell metadata kept by the silver files of the 5K skin data (a fingerprint of a cell that survives renaming and
# coordinate transforms: raw centroid, transcript count, cell area)
FINGERPRINT_COLUMNS = ('x_centroid', 'y_centroid', 'transcript_counts', 'cell_area')
CERVILLA_TISSUE = re.compile(r'breast|lung|colon|colorectal|intestin|bowel|rect', re.I)
CERVILLA_PLATFORMS = OrderedDict([('cosmx_1k', ('cosmx', 900, 1100)), ('xenium_mt377', ('xenium', 350, 420)),
                                  ('xenium_prime5k', ('xenium', 4500, 10 ** 6))])
ALL_CHECKS = ('packages', 'terra', 'runs', 'dictionaries', 'composition', 'tokens', 'labels', 'slides', 'duplication',
              'regions', 'corpus', 'rows', 'seeds', 'cost', 'proposals')
DEFAULT_SKIP = ()
# I-1: the eval TERRA export of the xhs1022 scoring (submit_xhs1022_ablation_eval.py), the embedding jobs' TERRA
TERRA_EVAL_SRC = '/nfs/team361/sb75/retok_checks/review_panel_subsampling/terra_f025864e/src'
EXPECTED_TERRA_COMMIT = 'f025864ed030338767e6261f46f663baf6355010'
# I-2: the run settings the embedding job requires (embed_metatoken_modes.check_params)
N_SPECIAL_VALUES = 1448
# C0: the borrowed Cervilla slots when cervilla_sections.tsv is not in the tables folder
DEFAULT_BORROWED_SLOTS = tuple(f'1022_batch{b}' for b in range(38, 50))
# The registered rules (registry.yaml rules R1-a, R1-b, R1-e) and the H2 MATCH alias
H2_MIN_LABELS, H2_MIN_CELLS = 5, 100
TOWN_MIN_LABELLED = 0.5
REF_RANGE = (0.5, 2.0)
REF_K = 3
REPORT_FORMAT = 'terra_metatoken_farm_checks_v1'
# P0-13 regions. TERRA's tokenizer (3a620d7 CellGraphTokenizer, the corpus record's n_neighs 16, delaunay and radius
# off) builds one graph per section file: squidpy's generic kNN on obsm['spatial'] (every column), the cell itself
# excluded, after filter_cells (filter_pass == 1 where the column exists)
REGION_NAME = re.compile(r'XETG(\d+)__(\d+)__(.*?)(?:__(\d{8})__|$)')   # instrument, slide, region folder, date
# The acquisition keys of the obs columns, each usable alone (a combined key needs all its columns)
ACQUISITION_KEYS = OrderedDict([('xenium_id', ('xenium_id',)),
                                ('Xenium slide number+Xenium region number2', ('Xenium slide number',
                                                                               'Xenium region number2')),
                                ('slide_and_section_id', ('slide_and_section_id',)),
                                ('slide_id+section_id', ('slide_id', 'section_id')),
                                ('slide_id', ('slide_id',))])
REGION_COLUMNS = (tuple(OrderedDict.fromkeys(c for cs in ACQUISITION_KEYS.values() for c in cs))
                  + ('niche_type', 'cell_type', 'x_centroid', 'y_centroid', 'filter_pass') + SAMPLE_COLUMNS
                  + ID_COLUMNS)
REGION_K = 16                  # neighbours per cell (TERRA's corpus graph)
REGION_COVERAGE = 0.95         # a key is usable if >= 95 % of the cells have a value (obs_names: the pattern matches)
REGION_MIN_CELLS, REGION_MIN_FRACTION = 50, 0.005   # a region: >= 50 cells and >= 0.5 % of the section; else strays
REGION_MAX_STRAYS = 0.05       # more stray cells than this: a fragmented key (not an acquisition region), not usable
REGION_CONTAMINATED = 0.01     # mean foreign-neighbour fraction of a contaminated section (with an overlay)
REGION_OVERLAY = 0.3           # an overlay: two regions' core boxes overlap by >= 0.3 of the smaller (else border contact)
REGION_CORE = (0.01, 0.99)     # the quantiles of a region's core box (a few far debris cells do not stretch it)
REGION_FOREIGN_CELL = 0.25     # a cell with >= 25 % of its neighbours in another region (the share is reported)
# Values of the sample-sheet columns that mean "no value" (any case; the xhs1011 bronze has 'nan' and 'MISSING')
REGION_PLACEHOLDERS = frozenset({'', 'nan', 'none', 'null', 'na', 'n/a', '<na>', 'missing', 'unknown'})
# The Xenium cell id: original_cell_id (harmonize_batch keeps the bronze cell_id there), else cell_id unless it is the
# silver id <dataset>_batch<b>_<i>, else the obs name up to '_output-' or its first '_'
HARMONIZED_ID = re.compile(r'^\d+_batch\d+_\d+$')
CELL_ID_COLUMNS = ('original_cell_id', 'cell_id')
REGION_SAME_POSITION = 1.0     # a later copy of a repeated cell id this close to its first copy (um): the same cell
REGION_DEGENERATE = 0.05       # distinct positions < 5 % of the cells (e.g. all at (0, 0)): no usable coordinates
# Duplicated rows: a row at the position of an earlier row (every coordinate equal), or a later copy of a repeated cell
# id within REGION_SAME_POSITION of its first copy. TERRA's graph holds such a cell twice; the overlay rules score the
# distinct rows only (a cell beside its own copy is no second tissue), and the duplicated rows get their own verdict
REGION_DUPLICATED = 0.01       # duplicated rows of >= 1 % of a section's rows decide (FAIL / WARN); fewer are INFO
REGION_BASIS = OrderedDict([('obs_names', 'the output folder in the obs names'),
                            ('columns+ids', 'metadata columns + repeated cell ids'),
                            ('columns', 'metadata columns only'), ('ids', 'repeated cell ids only'),
                            ('none', 'nothing')])
# Close pairs (no metadata needed). Real Xenium cell centroids never nearly coincide (nuclei do not overlap), so few
# cells of a section have a neighbour within a small fraction of the usual spacing; a second tissue laid over the
# first in one frame gives a Poisson-like share of the cells such a foreign neighbour (1 - exp(-rho pi r^2) for the
# foreign density rho and radius r: a few percent at r = 0.25 x the usual median nearest-neighbour distance). Scored on
# the distinct rows (duplicated rows are reported apart, never as close pairs)
REGION_CLOSE = 0.25            # a close cell: nearest-neighbour distance d1 < 0.25 x s, the dataset's spacing (the
                               # median over its sections of the section median d1: unit-free, pixels or micrometres)
REGION_CLOSE_SHARE, REGION_CLOSE_FACTOR = 0.01, 4   # a geometry outlier: close share >= 0.01 and >= 4 x dataset median
REGION_CLOSE_MIN_CELLS = 5     # and >= 5 close cells (a section, a region or the mixed cells of a key: not noise)
REGION_SPACING_K = 8           # a section's spacing: the median distance to its 8th nearest cell (an overlay of two
                               # tissues moves it by about 1 / sqrt(2), another coordinate unit by the unit's factor)
REGION_COMPARABLE = (0.5, 2.0) # close pairs compare with the dataset's only at a spacing of 0.5-2 x the dataset's (else
                               # another coordinate unit or a far denser / sparser tissue: not comparable)
REGION_JUDGE_CELLS = 500       # an overlay by the core boxes whose >= 500 mixed cells (>= 25 % foreign) have no close
                               # pairs is unlikely (a real overlay gives them a few percent): verify instead of FAIL
REGION_SCAN_RADIUS = 15        # cluster scan: discs of 15 s around every close cell (a second output over a part)
REGION_SCAN_CELLS, REGION_SCAN_SHARE = 20, 0.02     # a cluster: >= 20 close cells, >= 2 % (and >= 4 x median) of a disc
REGION_SCAN_MAX = 20000        # at most this many disc centres per section (a fixed random subset of its close cells)
REGION_SECOND_OUTPUT = 0.1     # copy groups apart holding >= 10 % of a testbed section's cells: verify both outputs
REGION_CORROBORATE = 'close pairs corroborate'
REGION_NOT_CORROBORATE = OrderedDict([
    ('ids', 'close pairs do NOT corroborate (no cells coincide where the copy groups mix: two outputs side by side, '
            'mixed by the row order of the file? plot it)'),
    ('acquisition', 'close pairs do NOT corroborate (no cells coincide where the regions mix: interlocking or '
                    'side-by-side pieces whose core boxes overlap? plot it)')])
REGION_CANNOT_JUDGE = 'close pairs cannot judge'
REGION_NOT_COMPARABLE = 'close pairs not comparable'
REGION_GEOMETRY_WARN = 'geometry suggests overlaid tissue: verify'


# ------------------------------------------------------------------------------------------------------------ report
class Report:
    def __init__(self):
        self.items = []   # (status, check, text)

    @staticmethod
    def line(text=''):
        print(text, flush=True)

    def head(self, title):
        print(f'\n=== {title}', flush=True)

    def add(self, status, check, text):
        self.items.append((status, check, text))
        print(f'  [{status}] {text}', flush=True)

    def to_json(self):
        return [{'status': s, 'check': c, 'text': t} for s, c, t in self.items]

    def summary(self):
        print('\n=== SUMMARY (GO = as expected; WARN = decide; FAIL = fix before Phase 1; INFO = recorded, no '
              'decision)', flush=True)
        for status in ('FAIL', 'WARN', 'GO', 'INFO'):
            for s, check, text in self.items:
                if s == status:
                    print(f'  {s:<4} {check:<12} {text}', flush=True)
        return any(s == 'FAIL' for s, _, _ in self.items)


def fmt(x, digits=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return 'NA'
    if isinstance(x, float):
        return f'{x:.{digits}f}'
    return str(x)


def short(items, n=8):
    items = list(items)
    return ', '.join(map(str, items[:n])) + (f' ... (+{len(items) - n})' if len(items) > n else '')


def section_key(section):
    d, b = section.split('_batch')
    return int(d), int(b)


# ------------------------------------------------------------------------------------------------------------ inputs
def read_env(path):
    """KEY=value lines (shell-quoted) of campaign.env."""
    values = {}
    if not path or not os.path.isfile(path):
        return values
    for line in open(path):
        m = re.match(r'^([A-Z_][A-Z0-9_]*)=(.*)$', line.strip())
        if m:
            parts = shlex.split(m.group(2)) if m.group(2) else ['']
            values[m.group(1)] = parts[0] if parts else ''
    return values


def read_tsv(path):
    with open(path, newline='') as fh:
        return list(csv.DictReader(fh, delimiter='\t'))


def load_tables(folder):
    folder = Path(folder)
    names = ('xhs1022_sections', 'h2_sections', 'town_sections', 'ref_candidates', 'dataset_label_keys')
    missing = [n for n in names if not (folder / f'{n}.tsv').is_file()]
    if missing:
        raise SystemExit(f'ERROR: {folder} lacks {missing} (--tables_dir: the folder of the section tables)')
    t = {n: read_tsv(folder / f'{n}.tsv') for n in names}
    x22 = t['xhs1022_sections']
    sets = {
        'H1': [r['section'] for r in x22 if r['tech_group'] or r['h1_role'].startswith('descriptive')],
        'H1_TG': {g: [r['section'] for r in x22 if r['tech_group'] == g] for g in ('TG1', 'TG2', 'TG3', 'TG4')},
        'BORROW': [r['section'] for r in x22 if r['section_kind'] == 'validation'],
        'H2': [r['section'] for r in t['h2_sections']],
        'H2_PRIMARY': [r['section'] for r in t['h2_sections'] if r['h2_role'].startswith('primary')],
        'TOWN': [r['section'] for r in t['town_sections']],
        'TOWN_PRIMARY': [r['section'] for r in t['town_sections'] if r['town_role'] == 'primary'],
        'REF': [r['section'] for r in sorted((r for r in t['ref_candidates'] if r['ref_preference']),
                                             key=lambda r: int(r['ref_preference']))],
        'REF_ALL': [r['section'] for r in t['ref_candidates']],
        'MATCH256': [r['section'] for r in t['ref_candidates'] if r['match_role']],
    }
    pairs = defaultdict(list)
    for r in t['town_sections']:
        if r['pair_id']:
            pairs[r['pair_id']].append(r['section'])
    sets['PAIRS'] = dict(pairs)
    # The borrowed Cervilla slots (C0): cervilla_sections.tsv (the Cervilla data side) if present, else the default
    cervilla_table = folder / 'cervilla_sections.tsv'
    if cervilla_table.is_file():
        t['cervilla_sections'] = read_tsv(cervilla_table)
        sets['CERVILLA_SLOTS'] = [r.get('batch_id') or r['borrowed_slot'].replace('spv_', '', 1)
                                  for r in t['cervilla_sections']]
    else:
        sets['CERVILLA_SLOTS'] = list(DEFAULT_BORROWED_SLOTS)
    rows = {}
    for name in ('xhs1022_sections', 'h2_sections', 'town_sections', 'ref_candidates'):
        for r in t[name]:
            rows.setdefault(r['section'], {}).update({k: v for k, v in r.items() if v != ''})
    return t, sets, rows


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def spv_offset(td):
    """spv_idx_subtract of the tokenizers: min(spv id) - 2 - number of keys containing 'cls'."""
    spv = [int(i) for k, i in td.items() if str(k).startswith('spv_')]
    return min(spv) - 2 - sum('cls' in str(k) for k in td)


# ------------------------------------------------------------------------------------------------------------ silver
def _read_elem():
    try:
        from anndata.io import read_elem
    except ImportError:
        from anndata.experimental import read_elem
    return read_elem


def silver_index(roots):
    """(dataset_id, batch) -> [h5ad paths] of the five skin datasets' silver folders (first root first)."""
    index, seen = defaultdict(list), set()
    for root in roots:
        for base in (root, os.path.join(root, CORPUS_COHORT)):
            for folder in sorted(glob.glob(os.path.join(base, 'xhs10[0-2][0-9]-*'))):
                m = re.match(r'^xhs(\d+)-', os.path.basename(folder))
                if not m or m.group(1) not in DATASET_IDS or not os.path.isdir(folder):
                    continue
                files = sorted(glob.glob(os.path.join(folder, '*.h5ad'))) or sorted(
                    glob.glob(os.path.join(folder, '**', '*.h5ad'), recursive=True))
                for f in files:
                    real = os.path.realpath(f)
                    if real in seen:
                        continue
                    seen.add(real)
                    mb = re.search(r'batch(\d+)\.h5ad$', os.path.basename(f))
                    if mb:
                        index[(int(m.group(1)), int(mb.group(1)))].append(real)
    return index


def read_silver(path, columns=LABEL_COLUMNS + SAMPLE_COLUMNS + ID_COLUMNS, spatial=False, var=True):
    """obs (selected columns + names), all obs column names, var ids, uns scalars, optional obsm spatial."""
    import h5py
    import numpy as np
    import pandas as pd
    out = {'path': path}
    try:
        read_elem = _read_elem()
        with h5py.File(path, 'r') as f:
            g = f['obs']
            names = read_elem(g[g.attrs.get('_index', '_index')])
            all_columns = [str(c) for c in g.attrs.get('column-order', [])] or [k for k in g.keys() if k != '_index']
            hints = [c for c in all_columns if any(h in c.lower() for h in SLIDE_COLUMN_HINTS)]
            data = {c: read_elem(g[c]) for c in list(columns) + hints if c in g}
            out['obs'] = pd.DataFrame(data, index=pd.Index(np.asarray(names).astype(str)))
            out['obs_columns'] = all_columns
            out['slide_columns'] = hints
            if var:
                v = f['var']
                ids = read_elem(v['ensembl_id']) if 'ensembl_id' in v else read_elem(v[v.attrs.get('_index', '_index')])
                out['var_ids'] = set(np.asarray(ids).astype(str))
            out['uns'] = {}
            for key in ('dataset_id', 'batch', 'condition', 'assay', 'tissue'):
                if 'uns' in f and key in f['uns']:
                    value = read_elem(f['uns'][key])
                    out['uns'][key] = value.item() if hasattr(value, 'item') else value
            if spatial and 'obsm' in f and 'spatial' in f['obsm']:
                out['spatial'] = np.asarray(read_elem(f['obsm']['spatial']))
    except Exception as error:  # old encodings: anndata's own reader
        import anndata as ad
        a = ad.read_h5ad(path, backed='r')
        out['obs'] = a.obs[[c for c in a.obs.columns if c in columns or any(
            h in c.lower() for h in SLIDE_COLUMN_HINTS)]].copy()
        out['obs'].index = a.obs_names.astype(str)
        out['obs_columns'] = list(a.obs.columns)
        out['slide_columns'] = [c for c in a.obs.columns if any(h in c.lower() for h in SLIDE_COLUMN_HINTS)]
        out['var_ids'] = set(a.var['ensembl_id'].astype(str)) if 'ensembl_id' in a.var else set(a.var_names)
        out['uns'] = {k: a.uns[k] for k in ('dataset_id', 'batch', 'condition', 'assay', 'tissue') if k in a.uns}
        if spatial and 'spatial' in a.obsm:
            out['spatial'] = np.asarray(a.obsm['spatial'])
        out['note'] = f'read with anndata ({type(error).__name__}: {error})'
        a.file.close()
    return out


class Silver:
    def __init__(self, roots):
        self.roots = roots
        self.index = silver_index(roots)
        self.cache = {}

    def paths(self, section):
        return self.index.get(section_key(section), [])

    def get(self, section, spatial=False):
        key = (section, spatial)
        if key not in self.cache:
            paths = self.paths(section)
            columns = LABEL_COLUMNS + SAMPLE_COLUMNS + ID_COLUMNS + (FINGERPRINT_COLUMNS if spatial else ())
            self.cache[key] = read_silver(paths[0], columns=columns, spatial=spatial) if paths else None
        return self.cache[key]


# ------------------------------------------------------------------------------------------------------------ checks
def check_packages(rep, args, ctx):
    rep.head('packages (P0-9): this interpreter')
    import importlib
    import importlib.metadata as md
    import importlib.util as util
    rep.line(f'  python {sys.version.split()[0]} at {sys.executable}')
    dists = ('scib-metrics', 'harmonypy', 'scvi-tools', 'jax', 'jaxlib', 'pynndescent', 'scikit-learn', 'scanpy',
             'anndata', 'datasets', 'pyarrow', 'torch', 'numba', 'numpy', 'pandas', 'scipy', 'h5py', 'PyYAML',
             'igraph', 'leidenalg')
    versions = {}
    for d in dists:
        for name in (d, 'python-igraph') if d == 'igraph' else (d,):
            try:
                versions[d] = md.version(name)
                break
            except md.PackageNotFoundError:
                versions[d] = None
    rep.line('  ' + ', '.join(f'{d} {v or "MISSING"}' for d, v in versions.items()))
    ctx['harmonypy_version'], ctx['scib_metrics_version'] = versions['harmonypy'], versions['scib-metrics']
    missing = [m for m, d in (('scib_metrics', 'scib-metrics'), ('harmonypy', 'harmonypy'), ('scvi', 'scvi-tools'),
                              ('jax', 'jax'), ('pynndescent', 'pynndescent')) if versions[d] is None]
    imported = {}
    if not args.no_import:
        for m in ('scib_metrics', 'harmonypy', 'pynndescent', 'jax', 'scvi'):
            if util.find_spec(m) is None:
                continue
            t0 = time.time()
            try:
                importlib.import_module(m)
                imported[m] = f'ok {time.time() - t0:.1f} s'
            except Exception as error:
                imported[m] = f'IMPORT ERROR {type(error).__name__}: {str(error)[:120]}'
        rep.line('  imports: ' + ', '.join(f'{m} {s}' for m, s in imported.items()))
        if 'jax' in imported and imported['jax'].startswith('ok'):
            try:
                import jax
                rep.line(f'  jax devices: {jax.devices()}')
            except Exception as error:
                rep.line(f'  jax devices: {type(error).__name__}: {error}')
    spec = util.find_spec('terra')
    if spec and spec.origin:
        folder = Path(spec.origin).resolve().parent
        commit = ''
        try:
            commit = subprocess.run(['git', '-C', str(folder), 'rev-parse', '--short', 'HEAD'], capture_output=True,
                                    text=True, timeout=20).stdout.strip()
        except Exception:
            pass
        rep.line(f'  terra importable from {folder} (git {commit or "?"}; the eval code is f025864e, set by the '
                 'job, not by the venv)')
    broken = [m for m, s in imported.items() if not s.startswith('ok')]
    # scib_metrics / pynndescent / jax: the endpoint B and the graphs; harmonypy: the registered SESOI (G = B(Harmony on
    # PCA_k of no_metatk) - B(PCA_k)); scvi: a descriptive baseline only
    required = ('scib_metrics', 'pynndescent', 'jax', 'harmonypy')
    if missing or broken:
        status = 'FAIL' if any(m in missing + broken for m in required) else 'WARN'
        rep.add(status, 'packages', f'missing {missing or "-"}; import errors {broken or "-"} (required: '
                                    f'{", ".join(required)}; scvi is a baseline only)')
    else:
        rep.add('GO', 'packages', 'scib_metrics, harmonypy, scvi, jax, pynndescent present and importable')


def check_terra(rep, args, ctx):
    rep.head('terra (I-1): the eval TERRA export the embedding jobs use')
    src = Path(args.terra_src)
    commit_path = src.parent / 'TERRA_COMMIT'
    commit = commit_path.read_text().strip() if commit_path.is_file() else ''
    infer_path = src / 'terra' / 'inference' / 'infer.py'
    rep.line(f'  {src}: TERRA_COMMIT {commit or "MISSING"}; {infer_path.name} '
             f'{"present" if infer_path.is_file() else "MISSING"}')
    ctx['terra_commit'] = commit
    problems = []
    if commit != EXPECTED_TERRA_COMMIT:
        problems.append(f'TERRA_COMMIT {commit or "missing"} (expected {EXPECTED_TERRA_COMMIT})')
    if not infer_path.is_file():
        problems.append(f'no {infer_path}')
    if problems:
        rep.add('FAIL', 'terra', f'{src}: ' + '; '.join(problems))
    else:
        rep.add('GO', 'terra', f'{src} is the f025864e export with inference/infer.py')


def manifest_rows(args):
    path = args.manifest or os.path.join(args.artifact_folder_path, 'manifest.tsv')
    if not os.path.isfile(path):
        return None, path
    return read_tsv(path), path


def check_runs(rep, args, ctx):
    rep.head('runs (P0-4): checkpoints of the metatoken arms')
    rows, path = manifest_rows(args)
    env = ctx['env']
    if rows is None:
        rep.add('FAIL', 'runs', f'no manifest at {path}')
        ctx['runs'] = []
        return
    import yaml
    runs, problems = [], []
    for variant, (tokens, ratio) in ARMS.items():
        for r in args.replicates:
            hits = [row for row in rows if row.get('variant') == variant and str(row.get('replicate')) == str(r)
                    and row.get('source', 'corpus') == 'corpus']
            if len(hits) != 1:
                problems.append(f'{variant} rep{r}: {len(hits)} manifest rows')
                continue
            row = hits[0]
            folder = Path(row['run_folder_path'])
            run = {'variant': variant, 'replicate': r, 'index': row.get('index'), 'run_id': row['run_id'],
                   'folder': folder, 'tokens': tokens, 'ok': True}
            params = {}
            if (folder / 'params.yaml').is_file():
                params = yaml.safe_load(open(folder / 'params.yaml')) or {}
            run['params'] = params
            meta, data, mask = params.get('meta') or {}, params.get('data') or {}, params.get('mask') or {}
            opt = params.get('optimization') or {}
            write_tag = (params.get('state') or {}).get('write_tag') or 'terra'
            ckpt = folder / f'{write_tag}-latest.pth.tar'
            run['ckpt'] = ckpt
            issues = []
            if not params:
                issues.append('no params.yaml')
            if not ckpt.is_file():
                issues.append(f'no {ckpt.name}')
            if not (folder / 'training_complete').is_file():
                issues.append('no training_complete')
            got_tokens = list(meta.get('special_tokens') or [])
            if got_tokens != tokens:
                issues.append(f'special_tokens {got_tokens} (expected {tokens})')
            got_ratio = mask.get('special_token_pad_ratio')
            if ratio is not None and (got_ratio is None or abs(float(got_ratio) - ratio) > 1e-9):
                issues.append(f'special_token_pad_ratio {got_ratio} (expected {ratio})')
            if params and int(params.get('seed', -1)) != 1000 * int(r):
                issues.append(f"seed {params.get('seed')} (expected {1000 * int(r)})")
            if params and int(opt.get('epochs', -1)) != args.epoch + 1:
                issues.append(f"epochs {opt.get('epochs')} (expected {args.epoch + 1})")
            split = data.get('precomputed_split')
            if env.get('SUBSET_SPLIT_FILE_PATH') and split and os.path.realpath(split) != os.path.realpath(
                    env['SUBSET_SPLIT_FILE_PATH']):
                issues.append(f'precomputed_split {split} is not campaign.env SUBSET_SPLIT_FILE_PATH')
            # I-2: the settings the embedding job requires (embed_metatoken_modes.check_params)
            if params:
                for key, got, want in (('meta.gt_type', meta.get('gt_type'), 'combined'),
                                       ('meta.count_encoding', meta.get('count_encoding'), 'mlp'),
                                       ('data.nz_spc', data.get('nz_spc'), True),
                                       ('data.n_special_values', data.get('n_special_values'), N_SPECIAL_VALUES)):
                    if got != want:
                        issues.append(f'{key} {got!r} (expected {want!r})')
            raw = data.get('raw_data_folder_path')
            run['raw'] = raw
            run['training_genes_json'] = (folder / 'training_genes.json').is_file()
            run['settings'] = {k: (meta.get(k) if k in meta else data.get(k)) for k in (
                'api_version', 'use_bfloat16', 'attention_backend', 'enc_depth', 'num_workers', 'seq_len_cell',
                'n_segments', 'tokenized_seq_len_cell', 'truncate_neighbors')}
            if params and (not raw or not os.path.isdir(str(raw))):
                issues.append(f'data.raw_data_folder_path {raw!r} is not a folder')
            run['token_dict_path'] = data.get('token_dict_folder_path')
            run['nz_spc'], run['gt_type'] = data.get('nz_spc'), meta.get('gt_type')
            run['n_special_values'] = data.get('n_special_values')
            run['tokenized'] = data.get('tokenized_data_folder_path')
            stat = ckpt.stat() if ckpt.is_file() else None
            ckpt_text = 'MISSING'
            if stat:
                ckpt_text = f"{stat.st_size / 1e9:.2f} GB {time.strftime('%d %b %H:%M', time.localtime(stat.st_mtime))}"
            test_set = folder / f'ep{args.epoch}_xhs1022-55b_1p_test_set.json'
            ts = json.load(open(test_set)) if test_set.is_file() else {}
            cached = sorted(p.name for p in folder.glob(f'adata_ep{args.epoch}_xhs1022-55b_1p*.h5ad'))
            rep.line(f"  {variant:<18} rep{r} row {row.get('index'):>3} {row['run_id']:<34} ckpt {ckpt_text:<22} "
                     f"tokens {got_tokens} pad {got_ratio} seed {params.get('seed')} nz_spc {data.get('nz_spc')} "
                     f"n_special_values {data.get('n_special_values')} | xhs1022 scoring: selection "
                     f"{ts.get('seconds_selection')} s, infer {ts.get('seconds_inference')} s, {ts.get('n_cells')} "
                     f"cells ({ts.get('path', '-')}); cached adata {cached or '-'}")
            if issues:
                run['ok'] = False
                problems.append(f"{variant} rep{r}: {'; '.join(issues)}")
            runs.append(run)
    ctx['runs'] = runs
    paths = sorted({str(r['token_dict_path']) for r in runs if r.get('token_dict_path')})
    rep.line(f'  dictionaries named by the runs: {paths}')
    ctx['run_dict_paths'] = paths
    settings = sorted({json.dumps(r.get('settings', {}), sort_keys=True) for r in runs})
    rep.line(f'  I-2 settings of the runs ({len(settings)} distinct): ' + ' | '.join(settings))
    raws = sorted({str(r.get('raw')) for r in runs})
    rep.line(f'  raw data folders: {raws}')
    with_genes = [f"{r['variant']}_rep{r['replicate']}" for r in runs if r.get('training_genes_json')]
    rep.line(f"  training_genes.json in the run folder: {with_genes or 'none (all genes are used)'}")
    if problems:
        rep.add('FAIL', 'runs', f'{len(problems)} problem(s): ' + ' | '.join(problems))
    else:
        rep.add('GO', 'runs', f'{len(runs)} runs (3 arms x replicates {args.replicates}) complete with the expected '
                              'tokens, pad ratios, seeds, epochs and the settings the embedding job requires')
    if with_genes:
        rep.add('WARN', 'runs', f'training_genes.json in {with_genes}: the embeddings use it (registry '
                                'training_genes auto); the campaign runs were expected to have none')
    if len(raws) > 1:
        rep.add('WARN', 'runs', f'the runs name {len(raws)} raw data folders: {raws}')


def check_dictionaries(rep, args, ctx):
    rep.head('dictionaries: campaign vs evaluation (test_model_checkpoint.py:153-154)')
    env = ctx['env']
    campaign = args.token_dictionary or env.get('TOKEN_DICTIONARY_FILE_PATH') or (
        f'{DATA_DIRECTORY}/tokenizer/token_dictionary_homo_sapiens.pkl')
    paths = OrderedDict([('campaign', campaign), ('eval_script', args.eval_token_dictionary)])
    for i, p in enumerate(ctx.get('run_dict_paths') or []):
        if os.path.realpath(p) not in {os.path.realpath(q) for q in paths.values()}:
            paths[f'run_params_{i}'] = p
    loaded = OrderedDict()
    for name, p in paths.items():
        if not p or not os.path.isfile(p):
            rep.line(f'  {name}: {p} MISSING')
            continue
        td = pickle.load(open(p, 'rb'))
        loaded[name] = td
        spv = {k: v for k, v in td.items() if str(k).startswith('spv_')}
        rep.line(f'  {name}: {p} md5 {md5(p)} | {len(td):,} keys, {len(spv):,} spv_, offset {spv_offset(td)}, '
                 f"spt_batch {td.get('spt_batch')}, largest batch value "
                 f"{max(v for k, v in spv.items() if '_batch' in str(k)) - spv_offset(td)}")
    if 'campaign' not in loaded:
        rep.add('FAIL', 'dictionaries', f'campaign dictionary {campaign} not readable')
        return
    td = loaded['campaign']
    ctx['td'], ctx['offset'] = td, spv_offset(td)
    ctx['value_of'] = lambda section: (td[f'spv_{section}'] - ctx['offset']) if f'spv_{section}' in td else None
    differ = []
    for name, other in loaded.items():
        if name == 'campaign':
            continue
        a = {k: v - ctx['offset'] for k, v in td.items() if str(k).startswith('spv_')}
        b = {k: v - spv_offset(other) for k, v in other.items() if str(k).startswith('spv_')}
        if a != b or td.get('spt_batch') != other.get('spt_batch'):
            changed = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
            differ.append(f"{name}: {len(changed)} spv_ values differ (e.g. {short(changed, 4)}), spt_batch "
                          f"{other.get('spt_batch')}")
    # I-3: the dictionaries by sha256, against the corpus record (the embedding jobs use the runs' dictionary and
    # require its sha256 to be the record's)
    shas = OrderedDict((name, sha256(p)) for name, p in paths.items() if p and os.path.isfile(p))
    rep.line('  sha256: ' + ', '.join(f'{name} {s[:16]}' for name, s in shas.items()))
    corpus = ctx.get('corpus') or ''
    record_path = os.path.join(corpus, 'terra_tokenizer_params.json')
    record = json.load(open(record_path)) if os.path.isfile(record_path) else None
    spv_values = [v - ctx['offset'] for k, v in td.items() if str(k).startswith('spv_')]
    rep.line(f"  spt_batch {td.get('spt_batch')}, subtract {ctx['offset']}, spv value range {min(spv_values)}-"
             f'{max(spv_values)} (table rows {max(spv_values) + 1})')
    if record is None:
        rep.add('FAIL', 'dictionaries', f'no corpus record {record_path} (I-3)')
    else:
        keys = ('include_special_tokens', 'special_tokens', 'storage_format', 'n_neighs', 'model_input_size',
                'token_dictionary_sha256')
        rep.line('  corpus record: ' + ', '.join(f'{k} {record.get(k)!r}' for k in keys))
        ctx['corpus_record'] = record
        recorded = record.get('token_dictionary_sha256')
        run_shas = {p: sha256(p) for p in (ctx.get('run_dict_paths') or []) if os.path.isfile(p)}
        bad = [p for p, s in run_shas.items() if s != recorded]
        if bad or not run_shas:
            rep.add('FAIL', 'dictionaries', f"the runs' dictionaries {bad or '(none readable)'} are not the corpus "
                                            f'record\'s (token_dictionary_sha256 {str(recorded)[:16]})')
        else:
            rep.add('GO', 'dictionaries', f"the runs' dictionary is the corpus record's (sha256 {recorded[:16]}); "
                                          f"include_special_tokens {record.get('include_special_tokens')}, "
                                          f"special_tokens {record.get('special_tokens')}")
        if 'eval_script' in shas and shas['eval_script'] != recorded:
            rep.add('WARN', 'dictionaries', f"the /nfs copy {paths['eval_script']} differs from the corpus record's "
                                            'dictionary by sha256 (test_model_checkpoint.py reads it; the embedding '
                                            "jobs use the runs' dictionary)")
        if record.get('include_special_tokens') is not True:
            rep.add('FAIL', 'dictionaries', 'the corpus record has include_special_tokens '
                                            f"{record.get('include_special_tokens')!r}: no batch_value column")
    if td.get('spt_batch') != SPT_BATCH_HARDCODED:
        rep.add('FAIL', 'dictionaries', f"spt_batch is {td.get('spt_batch')}, but cell_datasets.py hard-codes "
                                        f'{SPT_BATCH_HARDCODED}')
    if differ:
        rep.add('FAIL', 'dictionaries', 'metatoken values differ between dictionaries: ' + ' | '.join(differ)
                + ' (the hook must compute row ids with the campaign dictionary)')
    elif len(loaded) < len(paths):
        rep.add('WARN', 'dictionaries', 'a dictionary is missing (see above)')
    else:
        rep.add('GO', 'dictionaries', f'{len(loaded)} dictionaries give the same spv_ values (offset {ctx["offset"]}, '
                                      f"spt_batch {td.get('spt_batch')})")


def composition_path(args, env):
    if args.composition:
        return args.composition
    split = env.get('SUBSET_SPLIT_FILE_PATH', '')
    if split:
        candidate = split.replace('_precomputed_split_', '_subsample_').replace('.pkl', '_composition.tsv')
        if os.path.isfile(candidate):
            return candidate
    hits = sorted(glob.glob(f'{DATA_DIRECTORY}/tokenizer/*_subsample_train_sub0p1pct_composition.tsv'))
    return hits[0] if hits else ''


def numeric_panel(text):
    try:
        return int(str(text))
    except ValueError:
        return None


def check_composition(rep, args, ctx):
    rep.head('composition (P0-2): index cells per section in the 0.1 % subset')
    import pandas as pd
    path = composition_path(args, ctx['env'])
    if not path or not os.path.isfile(path):
        rep.add('FAIL', 'composition', f'no composition table ({path or "not found"})')
        return
    ctx['composition_path'] = path
    comp = pd.read_csv(path, sep='\t', skiprows=1, quoting=3, dtype=str, keep_default_na=False)
    comp['n'] = comp['n'].astype(int)
    comp['N_parent'] = comp['N_parent'].astype(int)
    comp = comp.set_index('section')
    ctx['comp'] = comp
    sets = ctx['sets']
    rep.line(f'  {path}: {len(comp)} sections, {comp.n.sum():,} index cells; n per section: '
             f"min {comp.n.min()}, median {comp.n.median():.0f}, max {comp.n.max()}")
    skin5k = comp[comp.index.str.match(r'^(1000|1009|1010|1011|1022)_')]
    if 'tissue' in comp:
        skin5k = skin5k[skin5k['tissue'] == 'skin']
    rep.line(f'  skin sections of the 5 datasets: {len(skin5k)}, n median {skin5k.n.median():.0f} '
             f'(range {skin5k.n.min()}-{skin5k.n.max()})' if len(skin5k) else '  no skin rows found')

    def show(label, sections):
        rows = []
        for s in sections:
            if s in comp.index:
                c = comp.loc[s]
                rows.append(f"{s}:{c['n']}/{c['N_parent']}" + ('' if c.get('batch_value_ok', 'true') == 'true'
                                                               else f"(batch_value_ok {c.get('batch_value_ok')})"))
            else:
                rows.append(f'{s}:ABSENT')
        rep.line(f'  {label} (n/N_parent): ' + ', '.join(rows))
    show('T-own', sets['TOWN'])
    show('REF candidates', sets['REF_ALL'])
    bad = comp[comp['batch_value_ok'].astype(str).str.lower() == 'false'] if 'batch_value_ok' in comp else comp.iloc[:0]
    held_in = [s for s in sets['H1'] + sets['H2'] + sets['BORROW'] if s in comp.index]
    town_absent = [s for s in sets['TOWN'] if s not in comp.index]
    ref_absent = [s for s in sets['REF_ALL'] if s not in comp.index]
    town_n = comp.loc[[s for s in sets['TOWN_PRIMARY'] if s in comp.index], 'n']
    ctx['town_n'] = town_n
    if len(town_n):
        rep.line(f'  T-own primary: {len(town_n)} sections, index cells median {town_n.median():.0f} '
                 f'(range {town_n.min()}-{town_n.max()}): each token was trained on about this many neighbourhoods')
    # Cervilla MATCH candidates
    if {'assay', 'tissue', 'panel_size'} <= set(comp.columns):
        comp_num = comp.assign(panel=comp['panel_size'].map(numeric_panel))
        groups = comp_num.groupby(['assay', 'tissue', 'panel_size']).agg(sections=('n', 'size'), n=('n', 'sum'))
        rep.line(f'  assay x tissue x panel groups: {len(groups)}; Cervilla MATCH candidates (training sections):')
        found = {}
        for platform, (assay, lo, hi) in CERVILLA_PLATFORMS.items():
            sel = comp_num[(comp_num['assay'] == assay) & comp_num['panel'].between(lo, hi)]
            tissue_hit = sel[sel['tissue'].str.contains(CERVILLA_TISSUE)]
            found[platform] = list(tissue_hit.sort_values('n', ascending=False).index)
            g = sel.groupby(['tissue', 'panel_size'])['n'].agg(['size', 'sum'])
            listing = '; '.join(f'{t}/{p}: {a} sec, {b} idx' for (t, p), (a, b) in g.iterrows()) or 'none'
            rep.line(f'    {platform:<15} {len(sel)} sections ({listing})')
            if len(tissue_hit):
                named = [f"{s}({tissue_hit.loc[s, 'tissue']},{tissue_hit.loc[s, 'n']})" for s in found[platform]]
                rep.line(f'      tissue-matched: {short(named, 10)}')
        ctx['cervilla_match'] = found
        ctx['comp_num'] = comp_num
        if not all(found.values()):
            rep.add('WARN', 'composition', 'no tissue-matched trained section for Cervilla MATCH on '
                    + ', '.join(p for p, v in found.items() if not v) + ' (MATCH falls back to any tissue)')
    if len(bad):
        rep.add('FAIL', 'composition', f'batch_value_ok false for {len(bad)} sections: {short(bad.index)}')
    if held_in:
        rep.add('FAIL', 'composition', f'held-out testbed sections in the training subset: {short(held_in)}')
    if town_absent or ref_absent:
        rep.add('FAIL', 'composition', f'training sections absent from the subset: T-own {town_absent or "-"}, '
                                       f'REF/MATCH {ref_absent or "-"}')
    if not len(bad) and not held_in and not town_absent and not ref_absent:
        span = f'{town_n.min()}-{town_n.max()}' if len(town_n) else 'NA'
        rep.add('GO', 'composition', f'T-own / REF / MATCH sections all in the subset (T-own primary index cells '
                                     f'{span}); no held-out testbed section in it; batch_value_ok everywhere')


def load_checkpoint(path):
    import torch
    try:
        return torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    except Exception:
        return torch.load(path, map_location='cpu', weights_only=False)


def special_tables(ck):
    out = OrderedDict()
    for part in ('encoder', 'target_encoder', 'predictor'):
        sd = ck.get(part) or {}
        for k, v in sd.items():
            if str(k).endswith('special_value_embed.weight'):
                out[f'{part}.{k}'] = v
    return out


def check_tokens(rep, args, ctx):
    rep.head('tokens (P0-1): special_value_embed rows per run')
    import torch
    runs = ctx.get('runs') or []
    value_of = ctx.get('value_of')
    if not runs or value_of is None:
        rep.add('FAIL', 'tokens', 'needs the runs and dictionaries checks')
        return
    sets, comp = ctx['sets'], ctx.get('comp')
    groups = OrderedDict([('T-own', sets['TOWN']), ('T-own primary', sets['TOWN_PRIMARY']),
                          ('REF', sets['REF']), ('MATCH256', sets['MATCH256']), ('H1', sets['H1']),
                          ('H2', sets['H2']), ('borrow', sets['BORROW'])])
    rows_of = {g: [value_of(s) for s in secs] for g, secs in groups.items()}
    no_key = sorted({s for secs in groups.values() for s in secs if value_of(s) is None})
    if no_key:
        rep.add('FAIL', 'tokens', f'no spv_ key in the dictionary for {short(no_key)}')
    expected = None
    if comp is not None:
        expected = {value_of(s) for s in comp.index if value_of(s) is not None}
    trained_by_run, problems = OrderedDict(), []
    for run in runs:
        name = f"{run['variant']}_rep{run['replicate']}"
        if not Path(run['ckpt']).is_file():
            problems.append(f'{name}: no checkpoint')
            continue
        ck = load_checkpoint(run['ckpt'])
        epoch = ck.get('epoch')
        tables = special_tables(ck)
        if not tables:
            rep.line(f'  {name}: no special_value_embed table (epoch {epoch})')
            if run['tokens']:
                problems.append(f'{name}: no table')
            continue
        target_key = [k for k in tables if k.startswith('target_encoder.')]
        W = tables[target_key[0] if target_key else list(tables)[0]].float()
        states = [s for s in (ck.get('opt') or {}).get('state', {}).values()
                  if isinstance(s, dict) and 'exp_avg_sq' in s and tuple(s['exp_avg_sq'].shape) == tuple(W.shape)]
        outside = sorted({s for g, secs in groups.items() for s in secs
                          if value_of(s) is not None and value_of(s) >= W.shape[0]})
        if outside:
            problems.append(f'{name}: values outside the {W.shape[0]}-row table for {short(outside, 5)}')
        if run['tokens'] and not states:
            rep.line(f'  {name}: epoch {epoch}, tables {list(tables)} {tuple(W.shape)}: NO optimizer state of this '
                     'shape, trained rows unknown')
            problems.append(f'{name}: no optimizer state for special_value_embed')
            del ck
            continue
        trained = torch.zeros(W.shape[0], dtype=torch.bool)
        for s in states:
            trained |= s['exp_avg_sq'].float().sum(1) > 0
        norms = W.norm(dim=1)
        enc_key = [k for k in tables if k.startswith('encoder.')]
        enc_norms = tables[enc_key[0]].float().norm(dim=1) if enc_key else None
        t_set = set(torch.nonzero(trained).flatten().tolist())
        trained_by_run[name] = t_set
        untrained_rows = [i for i in range(2, W.shape[0]) if i not in t_set]
        line = (f"  {name:<22} epoch {epoch} | tables {list(tables)} {tuple(W.shape)} | opt states of this shape "
                f"{len(states)} | trained rows {len(t_set)} (row0 {0 in t_set}, row1 {1 in t_set}) | norm trained "
                f"{fmt(norms[list(t_set)].mean().item() if t_set else float('nan'), 2)}, untrained rows>=2 "
                f"{fmt(norms[untrained_rows].mean().item() if untrained_rows else float('nan'), 2)}")
        if enc_norms is not None and t_set:
            line += f" (encoder table: trained {fmt(enc_norms[list(t_set)].mean().item(), 2)})"
        rep.line(line)
        detail = []
        for g, rows in rows_of.items():
            rows = [r for r in rows if r is not None and r < W.shape[0]]
            if not rows:
                continue
            n_tr = sum(r in t_set for r in rows)
            detail.append(f'{g} {n_tr}/{len(rows)} trained, norm {fmt(norms[rows].mean().item(), 2)}')
        rep.line('      ' + ' | '.join(detail))
        if run['tokens']:
            prim = [r for r in rows_of['T-own primary'] if r is not None]
            if len(prim) > 1:
                X = torch.nn.functional.normalize(W[prim], dim=1)
                C = (X @ X.T).abs()
                mean_cos = ((C.sum() - len(prim)) / (len(prim) * (len(prim) - 1))).item()
                rep.line(f'      T-own primary rows: mean |cos| {fmt(mean_cos)} (random 768-d codes: about 0.029)')
            ref_detail = [(s, value_of(s), value_of(s) in t_set, fmt(norms[value_of(s)].item(), 1))
                          for s in sets['REF'] if value_of(s) is not None and value_of(s) < W.shape[0]]
            rep.line(f'      REF rows (section, row, trained, norm): {ref_detail}')
            if expected is not None:
                miss, extra = sorted(expected - t_set), sorted(t_set - expected)
                rep.line(f'      trained rows vs the subset composition ({len(expected)} sections): '
                         f'missing {len(miss)} {short(miss, 5) if miss else ""}, extra {len(extra)} '
                         f'{short(extra, 5) if extra else ""}')
                if miss or extra:
                    problems.append(f'{name}: trained rows != composition sections (missing {len(miss)}, extra '
                                    f'{len(extra)})')
            for g, must in (('T-own', True), ('REF', True), ('MATCH256', True), ('H1', False), ('H2', False),
                            ('borrow', False)):
                bad = [s for s, r in zip(groups[g], rows_of[g]) if r is not None and (r in t_set) != must]
                if bad:
                    problems.append(f"{name}: {g} rows {'untrained' if must else 'TRAINED'}: {short(bad, 5)}")
            if epoch is not None and int(epoch) != args.epoch:
                problems.append(f'{name}: checkpoint epoch {epoch} (expected {args.epoch})')
        elif t_set:
            problems.append(f'{name}: no_metatk run with {len(t_set)} trained rows')
        del ck
    ctx['trained'] = trained_by_run
    token_runs = [n for n in trained_by_run if not n.startswith('no_metatk')]
    if token_runs:
        same = all(trained_by_run[n] == trained_by_run[token_runs[0]] for n in token_runs)
        rep.line(f'  the {len(token_runs)} token runs train the same rows: {same}')
    if problems:
        rep.add('FAIL', 'tokens', ' | '.join(problems))
    else:
        rep.add('GO', 'tokens', 'T-own / REF / MATCH rows trained in every token run; H1 / H2 / borrow-slot rows '
                                'untrained; trained rows = the subset\'s sections')


def propose_refs(ctx) -> dict:
    """Rule R1-e: the first REF_K sections of ref_candidates.tsv in ref_preference order that are trained in every
    token run, store batch_value == dictionary value on every row (the rows check; batch_value_ok of the composition
    table) and have index cells within REF_RANGE x the median over the T-own primary sections."""
    comp, trained, sets = ctx.get('comp'), ctx.get('trained'), ctx['sets']
    if comp is None:
        return {'chosen': [], 'rejected': ['no composition table'], 'median': None, 'complete': False}
    value_of = ctx.get('value_of')
    token_runs = [n for n in (trained or {}) if not n.startswith('no_metatk')]
    town_n = ctx.get('town_n')
    median = float(town_n.median()) if town_n is not None and len(town_n) else float(comp.n.median())
    lo, hi = REF_RANGE[0] * median, REF_RANGE[1] * median
    rows_ok = ctx.get('rows_ok')
    chosen, reasons, complete = [], [], bool(token_runs) and rows_ok is not None
    for s in sets['REF']:
        why = []
        if s not in comp.index:
            why.append('not in subset')
        else:
            if str(comp.loc[s].get('batch_value_ok', 'true')).lower() != 'true':
                why.append('batch_value_ok false')
            if not lo <= comp.loc[s, 'n'] <= hi:
                why.append(f"{comp.loc[s, 'n']} index cells outside [{lo:.0f}, {hi:.0f}]")
        if token_runs and value_of is not None:
            untrained = [n for n in token_runs if value_of(s) not in trained[n]]
            if untrained:
                why.append(f'untrained in {untrained}')
        if rows_ok is not None and s not in rows_ok:
            why.append('rows store another batch_value')
        (reasons.append(f'{s}: {"; ".join(why)}') if why else chosen.append(s))
        if len(chosen) == REF_K:
            break
    return {'chosen': chosen, 'rejected': reasons, 'median': median, 'complete': complete,
            'range': [lo, hi]}


def label_summary(obs, column):
    if obs is None or column not in obs:
        return None, 0, 0.0
    s = obs[column]
    return s, int(s.dropna().astype(str).nunique()), float(s.notna().mean())


def check_labels(rep, args, ctx):
    rep.head('labels (P0-3, P0-6): T-own, H2 and H1 silver files')
    import pandas as pd
    silver, sets, rows = ctx['silver'], ctx['sets'], ctx['rows']
    sections = list(OrderedDict.fromkeys(sets['TOWN'] + sets['H2'] + sets['H1'] + ['1022_batch20', '1022_batch21',
                                                                                     '1010_batch20', '1000_batch29']))
    found, missing, mismatch, dup = {}, [], [], []
    per_dataset_columns = {}
    for s in sections:
        paths = silver.paths(s)
        if not paths:
            missing.append(s)
            continue
        if len(paths) > 1:
            dup.append(f'{s} x{len(paths)}')
        meta = silver.get(s)
        found[s] = meta
        obs = meta['obs']
        d, b = section_key(s)
        per_dataset_columns.setdefault(d, meta['obs_columns'])
        uns = meta['uns']
        sample_col = next((c for c in SAMPLE_COLUMNS if c in obs), None)
        samples = sorted(obs[sample_col].astype(str).unique()) if sample_col else []
        expected = rows.get(s, {}).get('sample_name')
        uns_ok = str(uns.get('dataset_id')) == str(d) and str(uns.get('batch')).replace('batch', '') == str(b)
        if (expected and samples and samples != [expected]) or not uns_ok:
            mismatch.append(f"{s}: samples {samples[:2]} vs table {expected!r}; uns {uns.get('dataset_id')}/"
                            f"{uns.get('batch')}")
        meta['samples'] = samples
    rep.line(f'  {len(found)} of {len(sections)} sections found in {args.silver_roots}; duplicates (first root used): '
             f'{short(dup, 6) if dup else "-"}')
    differing = []
    for s in sections:
        paths = silver.paths(s)
        if len(paths) > 1:
            import h5py
            sizes = []
            for q in paths:
                with h5py.File(q, 'r') as f:
                    g = f['obs']
                    sizes.append(int(g[g.attrs.get('_index', '_index')].shape[0]))
            if len(set(sizes)) > 1:
                differing.append(f"{s}: {dict(zip(paths, sizes))}")
    if differing:
        rep.add('WARN', 'labels', f'silver copies of a section differ in cell number (the first is used): '
                + ' | '.join(differing[:4]))
    for d, cols in sorted(per_dataset_columns.items()):
        rep.line(f'  xhs{d} obs columns: {short(cols, 40)}')
    # per-section coverage
    by_group = OrderedDict([('T-own', sets['TOWN']), ('H2', sets['H2']), ('H1', sets['H1'])])
    coverage = {}
    for g, secs in by_group.items():
        parts = []
        for s in secs:
            if s not in found:
                parts.append(f'{s}:MISSING')
                continue
            obs = found[s]['obs']
            _, n_niche, f_niche = label_summary(obs, 'niche_type')
            _, n_ct, f_ct = label_summary(obs, 'cell_type')
            coverage[s] = (f_niche, n_niche)
            parts.append(f"{s.replace('_batch', '_')}:{len(obs)}c,{len(found[s]['var_ids'])}g,niche "
                         f"{f_niche:.2f}/{n_niche},ct {f_ct:.2f}/{n_ct}")
        rep.line(f'  {g} (cells, genes, niche_type labelled fraction/labels, cell_type): ' + '; '.join(parts))
    ctx['label_coverage'] = coverage
    ctx['silver_found'] = found

    def labelled(s, thr=0.5):
        return s in coverage and coverage[s][0] >= thr and coverage[s][1] >= 2

    def counts(sections, column='niche_type'):
        c = Counter()
        for s in sections:
            if s in found and column in found[s]['obs']:
                c.update(found[s]['obs'][column].dropna().astype(str))
        return c
    # T-own
    town_prim = [s for s in sets['TOWN_PRIMARY'] if labelled(s)]
    unl = [s for s in sets['TOWN_PRIMARY'] if s in found and not labelled(s)]
    pairs_ok = [p for p, secs in sets['PAIRS'].items() if all(labelled(s) for s in secs)]
    rep.line(f'  T-own primary labelled: {len(town_prim)}/{len(sets["TOWN_PRIMARY"])}; unlabelled '
             f'{short(unl, 12) or "-"}; pairs with both sections labelled: {pairs_ok}')
    pair_labels = {}
    for p, secs in sorted(sets['PAIRS'].items()):
        if all(s in found for s in secs):
            ca, cb = counts([secs[0]]), counts([secs[1]])
            least = args.min_cells // 2
            shared = sorted(k for k in set(ca) & set(cb) if ca[k] >= least and cb[k] >= least)
            pair_labels[p] = len(shared)
            rep.line(f'    pair {p} {secs}: {len(shared)} labels with >= {args.min_cells // 2} cells on both')
    # H2
    h2p = [s for s in sets['H2_PRIMARY'] if s in found]
    c5k = counts([s for s in h2p if s.startswith('1000_')])
    c256 = counts([s for s in h2p if s.startswith('1009_')])
    # Per label key, the label counts of the 5K and the 256-gene primary sections (rule R1-a)
    ctx['h2_counts'] = {key: (counts([s for s in h2p if s.startswith('1000_')], key),
                              counts([s for s in h2p if s.startswith('1009_')], key))
                        for key in ('niche_type', 'cell_type')}
    shared = sorted(set(c5k) & set(c256))
    ok_labels = [k for k in shared if c5k[k] >= args.min_cells and c256[k] >= args.min_cells]
    rep.line(f'  H2 primary niche_type: 5K {len(c5k)} labels, 256 {len(c256)}, shared {len(shared)}, with >= '
             f'{args.min_cells} cells on both panels {len(ok_labels)}')
    rep.line('    ' + '; '.join(f'{k}: {c5k[k]}|{c256[k]}' for k in sorted(set(c5k) | set(c256))))
    strata = Counter({rows.get(s, {}).get('donor', ''): 0 for s in h2p})
    if h2p:
        donor_of = {s: rows.get(s, {}).get('donor', '') for s in h2p}
        per = defaultdict(Counter)
        for s in h2p:
            panel = '5k' if s.startswith('1000_') else '256'
            obs = found[s]['obs']
            if 'niche_type' in obs:
                for k, n in obs['niche_type'].dropna().astype(str).value_counts().items():
                    per[(donor_of[s], k)][panel] += int(n)
        half = Counter({d: 0 for d in strata})
        for (donor, k), c in per.items():
            if c['5k'] >= args.min_cells and c['256'] >= args.min_cells:
                strata[donor] += 1
            if c['5k'] >= args.min_cells // 2 and c['256'] >= args.min_cells // 2:
                half[donor] += 1
        rep.line(f'    donor x label strata with >= {args.min_cells} cells per panel: {dict(sorted(strata.items()))} '
                 f'(>= {args.min_cells // 2}: {dict(sorted(half.items()))})')
        g5 = set().union(*[found[s]['var_ids'] for s in h2p if s.startswith('1000_')] or [set()])
        g256 = set().union(*[found[s]['var_ids'] for s in h2p if s.startswith('1009_')] or [set()])
        rep.line(f'    genes: 5K {len(g5)}, 256-panel {len(g256)}, shared {len(g5 & g256)}')
    # other label sets
    c1010 = counts([s for s in sets['TOWN'] if s.startswith('1010_')] + ['1010_batch20'])
    c1022 = counts(sets['H1'])
    cnn = counts([s for s in sets['TOWN'] + sets['H2'] if s.startswith(('1000_', '1009_'))])
    rep.line(f'  niche12 (xhs1010) labels {len(c1010)}: shared with NICHE_NAMES {sorted(set(c1010) & set(cnn))}')
    rep.line(f'  niche19 (xhs1022 H1) labels {len(c1022)}: shared with NICHE_NAMES {sorted(set(c1022) & set(cnn))}, '
             f'with niche12 {sorted(set(c1022) & set(c1010))}')
    h1_unl = [s for s in sets['H1'] if s in found and not labelled(s, 0.99)]
    for s in ('1022_batch20', '1022_batch21'):
        if s in found:
            fraction, n_labels = coverage.get(s, (0.0, 0))
            rep.line(f'  {s}: niche_type labelled fraction {fraction:.3f}, {n_labels} labels')
    # verdicts
    if missing:
        rep.add('FAIL' if any(s in sets['H2_PRIMARY'] or s in sets['TOWN_PRIMARY'] for s in missing) else 'WARN',
                'labels', f'no silver file for {short(missing)}')
    if mismatch:
        rep.add('FAIL', 'labels', f'sample names / uns differ from the tables: {" | ".join(mismatch[:6])}')
    rep.add('GO' if len(ok_labels) >= 5 else 'FAIL', 'labels',
            f'H2: {len(ok_labels)} shared niche labels with >= {args.min_cells} cells per panel (go needs >= 5); '
            f'donor x label strata {dict(strata)}')
    pair_text = f'pair labels with >= {args.min_cells // 2} cells on both sections {pair_labels}'
    if len(pairs_ok) == len(sets['PAIRS']) and not unl:
        rep.add('GO', 'labels', f'T-own: all {len(town_prim)} primary sections labelled, {len(pairs_ok)} pairs; '
                + pair_text)
    else:
        states = sorted({rows.get(s, {}).get('state', '') for s in town_prim})
        rep.add('WARN', 'labels', f'T-own: {len(town_prim)}/{len(sets["TOWN_PRIMARY"])} primary sections labelled '
                f'(states {states}), {len(pairs_ok)}/{len(sets["PAIRS"])} pairs; unlabelled sections keep only their '
                'role as SWAP token sources; fallback / addition: xhs1010 training (niche12); ' + pair_text)
    secondary = {s: coverage.get(s, (0.0, 0))[0] for s in ('1022_batch20', '1022_batch21') if s in found}
    if secondary:
        rep.add('GO' if all(v >= 0.5 for v in secondary.values()) else 'WARN', 'labels',
                'xhs1022 20/21 (T-own secondary) niche_type labelled fraction '
                + ', '.join(f'{k} {v:.2f}' for k, v in secondary.items()))
    if h1_unl:
        rep.add('WARN', 'labels', f'H1 sections not fully labelled: {short(h1_unl)}')


def slide_counts(meta):
    names = meta['obs'].index
    hits = Counter()
    for n in names:
        m = XENIUM_SLIDE.search(n)
        hits[f'{m.group(1)}:{m.group(2)}' if m else 'NA'] += 1
    return hits


def check_slides(rep, args, ctx):
    rep.head('slides (P0-5): Xenium instrument:slide of xhs1022 and the xhs1011 siblings')
    silver, sets, rows = ctx['silver'], ctx['sets'], ctx['rows']
    x22 = [r['section'] for r in ctx['tables']['xhs1022_sections']]
    sibs = sorted({s for r in ctx['tables']['xhs1022_sections']
                   for s in re.findall(r'1011_batch\d+', r['xhs1011_sibling'])} | {'1011_batch12', '1011_batch13'},
                  key=section_key)
    slides, example, hint_values = {}, {}, {}
    for s in x22 + sibs + ['1010_batch20', '1000_batch29']:
        if not silver.paths(s):
            continue
        meta = silver.get(s)
        slides[s] = slide_counts(meta)
        example[s] = meta['obs'].index[0] if len(meta['obs']) else ''
        hint_values[s] = {c: list(meta['obs'][c].astype(str).unique()[:3]) for c in meta.get('slide_columns', [])}
    if not slides:
        rep.add('FAIL', 'slides', 'no xhs1022 silver file found')
        return
    first = next(iter(slides))
    rep.line(f'  obs_name example ({first}): {example[first]!r}; slide-like obs columns: {hint_values[first] or "-"}')
    if args.bronze_xhs1022 and os.path.isfile(args.bronze_xhs1022):
        # FC1 of campaign_cheap: the bronze object's sample_id -> instrument:slide (obs names), as a cross-check
        import h5py
        import numpy as np
        read_elem = _read_elem()
        with h5py.File(args.bronze_xhs1022, 'r') as f:
            g = f['obs']
            names = np.asarray(read_elem(g[g.attrs.get('_index', '_index')])).astype(str)
            sample = np.asarray(read_elem(g['sample_id'])).astype(str) if 'sample_id' in g else None
        if sample is not None:
            per = defaultdict(Counter)
            for n, s in zip(names, sample):
                m = XENIUM_SLIDE.search(n)
                per[s][f'{m.group(1)}:{m.group(2)}' if m else 'NA'] += 1
            rep.line(f'  bronze {args.bronze_xhs1022}: {len(names):,} cells, {len(per)} samples')
            for s, c in sorted(per.items()):
                rep.line(f'    {s[:60]:<60} {dict(c.most_common(3))}')
    for s in x22 + sibs + ['1010_batch20', '1000_batch29']:
        if s in slides:
            r = rows.get(s, {})
            rep.line(f"  {s:<13} {r.get('tech_group', ''):<4} {dict(slides[s].most_common(3))} "
                     f"{r.get('sample_name', '')[:40]}")
    na = [s for s in slides if slides[s].get('NA', 0) == sum(slides[s].values())]
    if na:
        rep.add('WARN', 'slides', f'no XETG<n>__<slide>__ in the obs_names of {short(na)} (pass --bronze_xhs1022 or '
                                  'read the slide columns above)')

    def main_slides(secs):
        return {slides[s].most_common(1)[0][0] for s in secs if s in slides}
    tg = sets['H1_TG']
    for g, run_a in (('TG1', ['1022_batch0', '1022_batch2']), ('TG2', ['1022_batch1', '1022_batch3'])):
        a, b = main_slides(run_a), main_slides([s for s in tg[g] if s not in run_a])
        status = 'GO' if a and b and not (a & b) and 'NA' not in a | b else 'WARN'
        rep.add(status, 'slides', f'{g}: run_A {sorted(a)} vs run_B {sorted(b)}'
                + ('' if status == 'GO' else ' (no cross-slide contrast: batch key = section)'))
    for g in ('TG3', 'TG4'):
        sl = Counter()
        for s in tg[g]:
            sl.update(slides.get(s, {}))
        rep.add('GO' if len([k for k in sl if k != 'NA']) == 1 else 'WARN', 'slides',
                f'{g}: slides {dict(sl.most_common(4))} (one slide = no-technical-effect reference; several = '
                'slide becomes the batch key)')


def check_duplication(rep, args, ctx):
    rep.head('duplication (P0-7): xhs1022 batch0-3 vs the training sections xhs1011 batch12/13')
    import numpy as np
    silver = ctx['silver']
    A = ['1022_batch0', '1022_batch1', '1022_batch2', '1022_batch3']
    B = ['1011_batch12', '1011_batch13']
    controls = [('1022_batch15', '1011_batch12'), ('1022_batch14', '1011_batch13')]
    keys = {}
    for s in A + B + [c[0] for c in controls]:
        if not silver.paths(s):
            continue
        meta = silver.get(s, spatial=True)
        names = list(meta['obs'].index)
        cell = [n.split('_output-')[0] if '_output-' in n else n for n in names]
        sl = [(lambda m: f'{m.group(1)}:{m.group(2)}' if m else 'NA')(XENIUM_SLIDE.search(n)) for n in names]
        xy = set()
        if meta.get('spatial') is not None:
            xy = set(map(tuple, np.round(np.asarray(meta['spatial'])[:, :2].astype(float), 1).tolist()))
        obs = meta['obs']
        finger = set()
        if all(c in obs for c in FINGERPRINT_COLUMNS):
            finger = set(zip(np.round(obs['x_centroid'].astype(float), 2), np.round(obs['y_centroid'].astype(float), 2),
                             obs['transcript_counts'].astype(int), np.round(obs['cell_area'].astype(float), 2)))
        keys[s] = {'n': len(names), 'names': set(names), 'slide_cell': set(zip(sl, cell)), 'xy': xy,
                   'finger': finger}
    missing = [s for s in A + B if s not in keys]
    if missing:
        rep.add('WARN', 'duplication', f'no silver file for {missing}')
        if any(s in missing for s in B) or len(missing) == len(A):
            return
    covered = {}
    for a in A:
        for b in B:
            if a in keys and b in keys:
                ka, kb = keys[a], keys[b]
                same = (len(ka['names'] & kb['names']), len(ka['slide_cell'] & kb['slide_cell']),
                        len(ka['xy'] & kb['xy']), len(ka['finger'] & kb['finger']))
                covered[(a, b)] = max(same) / max(ka['n'], 1)
                finger = (same[3] if ka['finger'] and kb['finger']
                          else 'n/a (no x/y_centroid, transcript_counts, cell_area)')
                rep.line(f'  {a} ({ka["n"]} cells) vs {b} ({kb["n"]}): same obs_names {same[0]}, same slide+cell '
                         f'id {same[1]}, same xy {same[2]}, same Xenium fingerprint {finger} -> {covered[(a, b)]:.1%} '
                         f'of {a}')
    for a, b in controls:
        if a in keys and b in keys:
            ka, kb = keys[a], keys[b]
            rep.line(f'  control {a} vs {b}: same obs_names {len(ka["names"] & kb["names"])}, same xy '
                     f'{len(ka["xy"] & kb["xy"])}, same fingerprint {len(ka["finger"] & kb["finger"])} (another '
                     'serial section: expect 0)')
    expected = {('1022_batch0', '1011_batch12'), ('1022_batch2', '1011_batch12'), ('1022_batch1', '1011_batch13'),
                ('1022_batch3', '1011_batch13')}
    dup = {k for k, v in covered.items() if v >= 0.95}
    union = {}
    for b in B:
        if b in keys:
            halves = [a for a in A if (a, b) in dup]
            best = 0.0
            for measure in ('names', 'slide_cell', 'xy', 'finger'):
                got = set().union(*[keys[a][measure] for a in halves]) if halves else set()
                best = max(best, len(got & keys[b][measure]) / max(keys[b]['n'], 1))
            union[b] = best
    if dup == expected:
        rep.add('WARN', 'duplication', 'CONFIRMED: xhs1022 0/2 are cells of xhs1011 12 and 1/3 of 13 (coverage of the '
                                       f'training sections {", ".join(f"{b} {fmt(v)}" for b, v in union.items())}): '
                                       'TG1/TG2 run_A sections are training cells (own tokens trained); use them as '
                                       'the T-own bridge and keep TG1/TG2 descriptive or score them knowing this')
    elif not dup:
        rep.add('GO', 'duplication', 'xhs1022 0-3 share no cells with xhs1011 12/13: TG1/TG2 are held out')
    else:
        rep.add('WARN', 'duplication', f'partial overlap {sorted(dup)}: inspect the lines above')


# ------------------------------------------------------------------------------------------------- regions (P0-13)
def num(x, digits=4):
    """A float for the JSON report (None for NaN / None)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(float(x), digits)


def knn_query(coords, k):
    """cKDTree query of every cell's min(k + 1, n) nearest cells (the cell itself, or another cell at its position,
    first): (indices, sorted distances), both (n, min(k + 1, n)); (n, 0) arrays with fewer than 2 cells."""
    import numpy as np
    from scipy.spatial import cKDTree
    coords = np.asarray(coords, dtype=float)
    n = len(coords)
    k_query = min(k + 1, n)
    if k_query < 2:
        return np.zeros((n, 0), dtype=np.int64), np.zeros((n, 0))
    distances, idx = cKDTree(coords).query(coords, k=k_query)
    return (np.asarray(idx, dtype=np.int64).reshape(n, k_query),
            np.asarray(distances, dtype=float).reshape(n, k_query))


def knn_neighbours(coords, k=REGION_K, d1=False, query=None):
    """The k nearest neighbours of every cell, the cell itself excluded, as TERRA's graph (squidpy's generic kNN:
    sklearn kneighbors without a query set). Where duplicate coordinates keep a cell out of its own k + 1 nearest, the
    farthest of them is dropped instead. An (n, min(k, n - 1)) array of cell indices; with d1 also every cell's
    nearest-neighbour distance from the same query (the second of its sorted distances, the first being the cell itself
    or a duplicate: 0 where another cell has the same coordinates; NaN without another cell). `query`: a knn_query of
    the same coordinates with >= k neighbours, reused."""
    import numpy as np
    n = len(coords)
    k_query = min(k + 1, n)
    if k_query < 2:
        empty = np.zeros((n, 0), dtype=np.int64)
        return (empty, np.full(n, np.nan)) if d1 else empty
    idx, distances = query if query is not None else knn_query(coords, k)
    idx = idx[:, :k_query]
    drop = idx == np.arange(n)[:, None]
    drop[~drop.any(axis=1), -1] = True
    neighbours = idx[~drop].reshape(n, k_query - 1)
    if not d1:
        return neighbours
    return neighbours, distances[:, 1]


def close_pairs(d1, spacing):
    """The close pairs of nearest-neighbour distances d1 against a spacing, the cells at the position of another cell
    (d1 == 0: duplicated rows, reported apart) left out: (close share: d1 < REGION_CLOSE x spacing; close cells; median
    d1 / spacing); (None, 0, None) without distances or without a spacing > 0."""
    import numpy as np
    if d1 is None or spacing is None or not np.isfinite(spacing) or spacing <= 0:
        return None, 0, None
    d1 = np.asarray(d1, dtype=float)
    d1 = d1[d1 > 0]
    if not len(d1):
        return None, 0, None
    close = d1 < REGION_CLOSE * spacing
    return float(close.mean()), int(close.sum()), float(np.median(d1) / spacing)


def geometry_outlier(close, median_close, close_cells):
    """The close-pair rule (for a section, a region, or the mixed cells of a key): >= REGION_CLOSE_MIN_CELLS close
    cells and a close share >= REGION_CLOSE_SHARE and >= REGION_CLOSE_FACTOR x the dataset median."""
    median = 0.0 if median_close is None or math.isnan(median_close) else median_close
    return bool(close is not None and close_cells >= REGION_CLOSE_MIN_CELLS and close >= REGION_CLOSE_SHARE
                and close >= REGION_CLOSE_FACTOR * median)


def foreign_fraction(codes, neighbours):
    """Per cell of a region (code >= 0) with neighbours in a region: the share of those neighbours that lie in another
    region (stray and unkeyed neighbours are left out, so strays alone never make a section contaminated; for the cell
    ids the cells with a unique id are left out too: the fraction is among the cells of the copy groups); NaN for the
    other cells. (per-cell fractions, their mean, the share of the scored cells with >= REGION_FOREIGN_CELL, their
    number)."""
    import numpy as np
    codes = np.asarray(codes, dtype=np.int64)
    fraction = np.full(len(codes), np.nan)
    if neighbours.shape[1] == 0:
        return fraction, float('nan'), float('nan'), 0
    near = codes[neighbours]
    valid = near >= 0
    n_valid = valid.sum(axis=1)
    use = (codes >= 0) & (n_valid > 0)
    if not use.any():
        return fraction, float('nan'), float('nan'), 0
    fraction[use] = (valid & (near != codes[:, None]))[use].sum(axis=1) / n_valid[use]
    scored = fraction[use]
    return fraction, float(scored.mean()), float((scored >= REGION_FOREIGN_CELL).mean()), int(use.sum())


def key_values(column, placeholders=None):
    """An obs column as a positional Series of strings, NaN where missing: NaN, None, an empty string or a placeholder
    string of REGION_PLACEHOLDERS in any case ('nan', 'None', 'MISSING': sample sheets write them, and a key of
    placeholders would split or join cells on no information). `placeholders` (a Counter) collects the placeholder
    strings found."""
    import numpy as np
    import pandas as pd
    raw = pd.Series(np.asarray(column, dtype=object))
    text = raw.astype(str).str.strip()
    placeholder = ~raw.isna() & text.str.lower().isin(REGION_PLACEHOLDERS)
    if placeholders is not None:
        placeholders.update(text[placeholder & (text != '')].tolist())
    return text.where(~(raw.isna() | placeholder), np.nan)


def region_keys(obs, slide_columns):
    """The candidate region keys of a section's cells, name -> (kind, columns, positional Series of str with NaN,
    Counter of the placeholder strings found): (a) obs_names, XETG<instrument>:<slide>:<region folder> of the Xenium
    output folder in the name; (b) the acquisition columns of ACQUISITION_KEYS (kind 'acquisition', as (a)); (c) the
    other slide-hint columns (kind 'hint': reported only, some may be anatomical annotations)."""
    import numpy as np
    import pandas as pd
    keys = OrderedDict()
    match = pd.Series(np.asarray(obs.index).astype(str)).str.extract(REGION_NAME)
    hit = match[0].notna()
    values = pd.Series(np.nan, index=match.index, dtype=object)
    values[hit] = 'XETG' + match.loc[hit, 0] + ':' + match.loc[hit, 1] + ':' + match.loc[hit, 2].fillna('')
    keys['obs_names'] = ('acquisition', [], values, Counter())
    for name, columns in ACQUISITION_KEYS.items():
        if all(c in obs.columns for c in columns):
            found = Counter()
            parts = [key_values(obs[c], found) for c in columns]
            keys[name] = ('acquisition', list(columns),
                          parts[0] if len(parts) == 1 else parts[0].str.cat(parts[1:], sep='|'), found)
    acquisition_columns = {c for cs in ACQUISITION_KEYS.values() for c in cs}
    for c in slide_columns:
        if c not in acquisition_columns and c in obs.columns:
            found = Counter()
            keys[c] = ('hint', [c], key_values(obs[c], found), found)
    return keys


def cell_ids(obs):
    """The Xenium cell id of every cell (a positional Series of str, NaN where missing) and its source: the column
    original_cell_id (harmonize_batch keeps the bronze cell_id there), else cell_id unless it holds the silver id
    <dataset>_batch<b>_<i>, else the obs name up to '_output-' (the Xenium output folder) or its first '_' (xhs1000
    names are '<cell id>_<sample>'). A column needs values for REGION_COVERAGE of the cells and mostly distinct values
    (at most 5 cells per id on average: not a constant). Xenium ids are unique within one output only, so a second
    output filed under the section usually repeats ids of the first."""
    import numpy as np
    import pandas as pd
    for column in CELL_ID_COLUMNS:
        if column in obs.columns:
            values = key_values(obs[column])
            present = values.dropna()
            if (len(present) >= REGION_COVERAGE * len(values) and present.nunique() >= 0.2 * len(present)
                    and not (len(present) and present.str.match(HARMONIZED_ID).mean() > 0.5)):
                return column, values
    names = pd.Series(np.asarray(obs.index).astype(str))
    return 'obs names', names.str.replace(r'_output-.*$', '', regex=True).str.split('_', n=1).str[0]


def copy_labels(ids, partition=None):
    """'copy <k>' for the k-th cell (in file order) of an id that several cells hold within one value of `partition`
    (a positional Series of str: the values of the acquisition keys that split the section; None: the whole section),
    NaN for a unique or missing id; and the number of such ids. The copies of the ids form the groups of a key: if the
    outputs were concatenated, copy 1 holds the first output's cells of the repeated ids and copy 2 the second's. Cells
    with a unique id stay out (their output is unknown), so two outputs side by side do not look mixed; within one
    value of the partition, ids that repeat only across values (outputs that an acquisition key tells apart, each
    numbering its cells from the start) form no copies, whatever the row order of the file."""
    import numpy as np
    import pandas as pd
    labels = pd.Series(np.nan, index=ids.index, dtype=object)
    group = ids if partition is None else partition + '\x1f' + ids
    present = group.dropna()
    repeated = present[present.duplicated(keep=False)]
    if len(repeated):
        labels[repeated.index] = 'copy ' + (repeated.groupby(repeated.to_numpy()).cumcount() + 1).astype(str)
    return labels, int(repeated.nunique())


def duplicated_rows(coords, ids):
    """The duplicated rows of a section, in file order: a row at the position of an earlier row (every coordinate
    equal), or a later copy of a repeated cell id within REGION_SAME_POSITION of the id's first copy. (a boolean array,
    the earlier row that each duplicated row repeats: -1 for the other rows)."""
    import numpy as np
    import pandas as pd
    coords = np.asarray(coords, dtype=float)
    n = len(coords)
    rows = np.arange(n)
    _, first, inverse = np.unique(coords, axis=0, return_index=True, return_inverse=True)
    earlier = np.asarray(first)[np.asarray(inverse).reshape(-1)]
    dup = earlier != rows
    codes = pd.factorize(ids)[0]
    if (codes >= 0).any():
        first_copy = np.full(codes.max() + 1, n)
        np.minimum.at(first_copy, codes[codes >= 0], rows[codes >= 0])
        later = rows[(codes >= 0) & ~dup]
        later = later[first_copy[codes[later]] != later]
        if len(later):
            origin = first_copy[codes[later]]
            near = np.sqrt(((coords[later] - coords[origin]) ** 2).sum(axis=1)) <= REGION_SAME_POSITION
            dup[later[near]] = True
            earlier[later[near]] = origin[near]
    earlier[~dup] = -1
    return dup, earlier


def twin_distances(ids, labels, xy):
    """The distance between copy 1 and copy 2 of every repeated id."""
    import numpy as np
    import pandas as pd
    position = np.arange(len(ids))
    first, second = (labels == 'copy 1').to_numpy(), (labels == 'copy 2').to_numpy()
    pairs = pd.concat([pd.Series(position[first], index=ids.to_numpy()[first]),
                       pd.Series(position[second], index=ids.to_numpy()[second])], axis=1, join='inner').to_numpy()
    if not len(pairs):
        return np.zeros(0)
    return np.hypot(*(xy[pairs[:, 0]] - xy[pairs[:, 1]]).T)


def region_table(values, xy):
    """The regions of a key, largest first: values with >= REGION_MIN_CELLS cells (all cells in a smaller section) and
    >= REGION_MIN_FRACTION of the section, with their bounding boxes [x_min, x_max, y_min, y_max] and core boxes (the
    REGION_CORE quantiles; None without coordinates); the other values are strays. (regions, stray cells, the 5
    largest stray values, values)."""
    import numpy as np
    counts = values.value_counts()
    n = len(values)
    threshold = max(min(REGION_MIN_CELLS, n), REGION_MIN_FRACTION * n)
    array = values.to_numpy()
    regions = []
    for value, count in counts[counts >= threshold].items():
        box = core = None
        if xy is not None:
            p = xy[array == value]
            box = [round(float(p[:, 0].min()), 1), round(float(p[:, 0].max()), 1), round(float(p[:, 1].min()), 1),
                   round(float(p[:, 1].max()), 1)]
            q = np.quantile(p[:, :2], REGION_CORE, axis=0)
            core = [round(float(q[0, 0]), 1), round(float(q[1, 0]), 1), round(float(q[0, 1]), 1),
                    round(float(q[1, 1]), 1)]
        regions.append({'value': str(value), 'n': int(count), 'bbox': box, 'core': core})
    small = counts[counts < threshold]
    return regions, int(small.sum()), {str(k): int(v) for k, v in small.head(5).items()}, int(len(counts))


def bbox_overlap(a, b):
    """Intersection area of two boxes [x_min, x_max, y_min, y_max] over the smaller box's area (NaN: a box without
    area)."""
    smaller = min((a[1] - a[0]) * (a[3] - a[2]), (b[1] - b[0]) * (b[3] - b[2]))
    if smaller <= 0:
        return float('nan')
    width = min(a[1], b[1]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[2], b[2])
    return max(width, 0.0) * max(height, 0.0) / smaller


def mark_overlay(fact):
    """A scored key's verdict: contaminated (an overlay: foreign-neighbour fraction >= REGION_CONTAMINATED and two of its
    regions' core boxes overlapping by >= REGION_OVERLAY) or border contact (the fraction alone, from regions that
    touch: two tissue pieces side by side mix only along their border)."""
    overlaps = [o[2] for o in fact['overlap'] if o[2] is not None]
    fact['overlay'] = max(overlaps) if overlaps else None
    mixed = fact['foreign_mean'] is not None and fact['foreign_mean'] >= REGION_CONTAMINATED
    fact['contaminated'] = bool(mixed and fact['overlay'] is not None and fact['overlay'] >= REGION_OVERLAY)
    fact['contact'] = bool(mixed and not fact['contaminated'])


def region_labels(obs, values, regions):
    """The 3 most frequent niche_type / cell_type labels of each region of a key (values: positional, as obs)."""
    import numpy as np
    labels = OrderedDict()
    for r in regions:
        selected = (values == r['value']).to_numpy()
        labels[r['value']] = OrderedDict(
            (c, [[str(k), int(v)] for k, v in key_values(np.asarray(obs[c], dtype=object)[selected])
                 .value_counts().head(3).items()]) for c in ('niche_type', 'cell_type') if c in obs.columns)
    return labels


def audit_regions(path):
    """The P0-13 facts of one silver section file: its cells as TERRA tokenizes them (filter_pass == 1 where the column
    exists) and their coordinates; its duplicated rows (duplicated: how many, how many repeat the earlier row's cell
    id, the acquisition values that differ from the earlier row's). Then, on the distinct rows only: every candidate
    key with its regions and strays; the copies of the repeated cell ids within one value of the acquisition keys that
    split the section (key 'cell ids', kind 'ids'); on one kNN graph, built only if a usable key has two or more
    regions, each such key's foreign-neighbour fraction, mixed cells (>= REGION_FOREIGN_CELL foreign) and overlay
    verdict (mark_overlay; where the output folder in the obs names shows no overlay, an acquisition column that says
    overlay is a conflict, not an overlay); the evidence the section was audited by (basis), the deciding key (an
    acquisition key before the cell ids, then the highest fraction), contamination and the labels per region of an
    overlaid or touching key. For the close pairs (close_pair_facts scores them against the dataset): every distinct
    cell's nearest-neighbour distance (_d1: from the graph's query where the section needs the graph, else from a query
    of the REGION_SPACING_K nearest), its median d1_median, the section's spacing (the median distance to the
    REGION_SPACING_K-th nearest cell), the coordinates (_xy), and per scored key the distances of its mixed cells and of
    each region's cells (_key_d1). The keys that start with '_' hold arrays and stay out of the report."""
    import numpy as np
    import pandas as pd
    meta = read_silver(path, columns=REGION_COLUMNS, spatial=True, var=False)
    obs = meta['obs']
    facts = OrderedDict([('path', path), ('cells_in_file', int(len(obs))), ('notes', [])])
    if meta.get('note'):
        facts['notes'].append(meta['note'])
    keep = np.ones(len(obs), dtype=bool)
    if 'filter_pass' in obs.columns:
        keep = np.asarray(obs['filter_pass']) == 1
        if not keep.all():
            facts['notes'].append(f'filter_pass: {int((~keep).sum())} cells left out (as TERRA filter_cells)')
    coords, facts['coordinates'] = None, 'none'
    spatial = meta.get('spatial')
    if spatial is not None and len(spatial) == len(obs) and np.asarray(spatial).ndim == 2 and np.shape(spatial)[1] >= 2:
        coords, facts['coordinates'] = np.asarray(spatial, dtype=float), 'obsm spatial'
    elif 'x_centroid' in obs.columns and 'y_centroid' in obs.columns:
        coords = np.column_stack([pd.to_numeric(obs['x_centroid'], errors='coerce'),
                                  pd.to_numeric(obs['y_centroid'], errors='coerce')]).astype(float)
        facts['coordinates'] = 'x_centroid/y_centroid (no obsm spatial)'
    if coords is not None:
        finite = np.isfinite(coords).all(axis=1)
        if not finite[keep].all():
            facts['notes'].append(f'{int((keep & ~finite).sum())} cells without finite coordinates left out')
        keep &= finite
        coords = coords[keep]
    obs = obs[keep]
    n = int(len(obs))
    facts['n'] = n
    positions = len(np.unique(coords, axis=0)) if coords is not None and n else 0
    if coords is not None and n and positions < max(3, REGION_DEGENERATE * n):  # e.g. all cells at (0, 0)
        facts['notes'].append(f'degenerate coordinates: {positions} positions for {n} cells')
        facts['coordinates'] += ' (degenerate: not used)'
        coords = None
    sample_column = next((c for c in SAMPLE_COLUMNS if c in obs.columns), None)
    facts['samples'] = ({str(k): int(v) for k, v in key_values(obs[sample_column]).value_counts().head(3).items()}
                        if sample_column else {})
    keys_all = region_keys(obs, meta.get('slide_columns', []))
    id_source, ids_all = cell_ids(obs)
    ids_all = ids_all.reset_index(drop=True)
    # Duplicated rows (their own verdict); everything else on the distinct rows
    dup, earlier = (duplicated_rows(coords, ids_all) if coords is not None and n else
                    (np.zeros(n, dtype=bool), np.full(n, -1)))
    distinct = ~dup
    m = int(distinct.sum())
    facts['n_distinct'] = m
    duplicated = OrderedDict([('rows', int(dup.sum())), ('share', num(dup.sum() / n) if n else None),
                              ('same_id', 0), ('other_values', OrderedDict())])
    if dup.any():
        rows, origin = np.flatnonzero(dup), earlier[dup]
        duplicated['same_id'] = int((pd.Series(ids_all.to_numpy()[rows]) ==
                                     pd.Series(ids_all.to_numpy()[origin])).sum())
        for name, (kind, _, values, _) in keys_all.items():
            if kind != 'acquisition':
                continue
            a, b = values.to_numpy()[rows], values.to_numpy()[origin]
            differ = ~((pd.Series(a) == pd.Series(b)).to_numpy() | (pd.isna(a) & pd.isna(b)))
            if differ.any():
                top = pd.Series(a[differ]).value_counts(dropna=False).head(3)
                duplicated['other_values'][name] = OrderedDict([('rows', int(differ.sum())),
                                                                ('values', {str(k): int(v) for k, v in top.items()})])
    facts['duplicated'] = duplicated
    keys = OrderedDict((name, (kind, columns, values[distinct].reset_index(drop=True), found))
                       for name, (kind, columns, values, found) in keys_all.items())
    xy_all = coords[:, :2] if coords is not None else None
    obs, ids = obs[distinct], ids_all[distinct].reset_index(drop=True)
    coords = coords[distinct] if coords is not None else None
    xy = coords[:, :2] if coords is not None else None
    facts['keys'], codes = OrderedDict(), OrderedDict()

    def score(name, fact, values):
        """A usable key with one region (or copy groups below the region size) shows no overlay; with two or more,
        its regions are coded for the graph and their core boxes compared."""
        regions = fact['regions']
        if fact['usable'] and len(regions) < 2 and (regions or fact['kind'] == 'ids'):
            fact['foreign_mean'], fact['foreign_share'] = 0.0, 0.0
        elif fact['usable'] and len(regions) >= 2:
            code_of = {r['value']: i for i, r in enumerate(regions)}
            codes[name] = values.map(code_of).fillna(-1).to_numpy().astype(np.int64)
            if xy is not None:
                fact['overlap'] = [[a['value'], b['value'], num(bbox_overlap(a['core'], b['core']))]
                                   for i, a in enumerate(regions) for b in regions[i + 1:]]
        facts['keys'][name] = fact
    for name, (kind, columns, values, placeholders) in keys.items():
        valid = int(values.notna().sum())
        coverage = valid / m if m else 0.0
        regions, n_strays, strays, n_values = region_table(values, xy)
        usable, reason = True, ''
        if coverage < REGION_COVERAGE:
            usable, reason = False, f'values for {coverage:.1%} of the cells' + (
                f' (placeholders {dict(placeholders.most_common(3))} count as missing)' if placeholders else '')
        elif n_strays > REGION_MAX_STRAYS * valid:
            usable, reason = False, f'fragmented: {n_values} values, {n_strays / valid:.1%} of the cells in strays'
        fact = OrderedDict([('kind', kind), ('columns', columns), ('coverage', num(coverage)), ('usable', usable),
                            ('reason', reason), ('n_values', n_values), ('regions', regions), ('n_strays', n_strays),
                            ('strays', strays), ('foreign_mean', None), ('foreign_share', None), ('overlap', [])])
        if placeholders:
            fact['placeholders'] = dict(placeholders.most_common(5))
        score(name, fact, values)
    # (d) the repeated cell ids: their copies (distinct rows, within one value of the acquisition keys that split the
    # section) are the groups of the key 'cell ids'; its coverage is that of the ids
    split = [k for k, f in facts['keys'].items() if f['kind'] == 'acquisition' and f['usable'] and f['n_values'] >= 2]
    partition = None
    for k in split:
        part = keys[k][2].fillna('').astype(str)
        partition = part if partition is None else partition + '\x1f' + part
    copies_all, n_repeated = copy_labels(ids_all)  # every row, the whole section: what the file holds
    n_repeated_distinct = copy_labels(ids)[1]
    copies, n_scored = copy_labels(ids, partition)
    valid = int(ids.notna().sum())
    coverage = valid / m if m else 0.0
    regions, n_strays, strays, n_values = region_table(copies, xy)
    usable, reason = True, ''
    if coverage < REGION_COVERAGE:
        usable, reason = False, f'values for {coverage:.1%} of the cells'
    elif ids.nunique() < 0.2 * valid:  # e.g. an obs-name prefix that is no cell id
        usable, reason = False, f'not per-cell ids: {ids.nunique()} distinct values for {valid} cells'
    fact = OrderedDict([('kind', 'ids'), ('columns', [id_source]), ('coverage', num(coverage)), ('usable', usable),
                        ('reason', reason), ('n_values', n_values), ('regions', regions), ('n_strays', n_strays),
                        ('strays', strays), ('foreign_mean', None), ('foreign_share', None), ('overlap', []),
                        ('repeated_ids', n_repeated), ('repeated_distinct', n_repeated_distinct),
                        ('repeated_scored', n_scored), ('partition', split or None),
                        ('cells_in_copies', int(copies.notna().sum())),
                        ('example', str(ids.dropna().iloc[0]) if ids.notna().any() else None), ('twins', 0),
                        ('twins_same_position', None), ('twin_distance_median', None), ('twin_apart_median', None),
                        ('copies', None)])
    if n_repeated and xy_all is not None:
        distances = twin_distances(ids_all, copies_all, xy_all)
        if len(distances):
            same = distances <= REGION_SAME_POSITION
            fact.update(twins=int(len(distances)), twins_same_position=num(float(same.mean())),
                        twin_distance_median=num(float(np.median(distances)), 1),
                        twin_apart_median=num(float(np.median(distances[~same])), 1) if (~same).any() else None,
                        copies='duplicated rows' if same.mean() >= 0.5 else 'several outputs')
    score('cell ids', fact, copies)
    # TERRA's graph on the distinct rows (only if a key has two or more regions); its query, or a query of the
    # REGION_SPACING_K nearest, gives the nearest-neighbour distances and the spacing of the close pairs
    query, key_d1 = None, OrderedDict()
    if coords is not None and m >= 2:
        query = knn_query(coords, max(REGION_K, REGION_SPACING_K) if codes else REGION_SPACING_K)
    if codes and query is not None:
        neighbours = knn_neighbours(coords, query=query)
        facts['graph'] = f'{neighbours.shape[1]} neighbours per cell'
        for name, c in codes.items():
            fraction, mean, share, scored = foreign_fraction(c, neighbours)
            mixed = np.nan_to_num(fraction, nan=0.0) >= REGION_FOREIGN_CELL
            facts['keys'][name].update(foreign_mean=num(mean), foreign_share=num(share), cells_scored=scored,
                                       mixed_cells=int(mixed.sum()))
            key_d1[name] = {'mixed': query[1][mixed, 1],
                            'regions': [query[1][c == i, 1] for i in range(len(facts['keys'][name]['regions']))]}
    facts['d1_median'] = facts['spacing'] = None
    if query is not None and np.isfinite(query[1]).all():
        d1 = query[1][:, 1]
        facts['_d1'], facts['_xy'], facts['_key_d1'] = d1, xy, key_d1
        facts['d1_median'] = float(f'{float(np.median(d1)):.4g}')
        facts['spacing'] = float(f'{float(np.median(query[1][:, min(REGION_SPACING_K, query[1].shape[1] - 1)])):.4g}')
    for fact in facts['keys'].values():
        mark_overlay(fact)
    # The output folder in the obs names (one per Xenium output: one frame) outranks the sheet columns: where it shows
    # no overlay, an acquisition column that says overlay is a metadata conflict (verify), not an overlay
    names = facts['keys']['obs_names']
    facts['conflicts'] = []
    if names['usable'] and not names['contaminated']:
        for k, f in facts['keys'].items():
            if f['kind'] == 'acquisition' and k != 'obs_names' and f['contaminated']:
                f.update(contaminated=False, contact=False, conflict=True)
                facts['conflicts'].append(k)
    acquisition = [k for k, f in facts['keys'].items() if f['kind'] == 'acquisition' and f['usable']]
    id_fact = facts['keys']['cell ids']
    evidence = acquisition + (['cell ids'] if id_fact['usable'] else [])
    scored = [k for k in evidence if facts['keys'][k]['foreign_mean'] is not None]
    facts['usable_keys'] = acquisition
    facts['n_regions'] = max((len(facts['keys'][k]['regions']) for k in acquisition), default=0)
    facts['n_strays'] = max((facts['keys'][k]['n_strays'] for k in acquisition), default=0)
    facts['repeated_ids'] = id_fact['repeated_ids'] if id_fact['usable'] else 0
    facts['basis'] = ('obs_names' if facts['keys']['obs_names']['usable'] else
                      ('columns+ids' if id_fact['usable'] else 'columns') if acquisition else
                      'ids' if id_fact['usable'] else 'none')
    hits = [k for k in scored if facts['keys'][k]['contaminated']]
    facts['contaminated'] = bool(hits)
    if hits or scored:  # a conflict key decides nothing
        key = max(hits or [k for k in scored if not facts['keys'][k].get('conflict')] or scored,
                  key=lambda k: (facts['keys'][k]['kind'] == 'acquisition', facts['keys'][k]['foreign_mean'],
                                 len(facts['keys'][k]['regions'])))
        facts['key'] = key
        for field in ('foreign_mean', 'foreign_share', 'overlay'):
            facts[field] = facts['keys'][key][field]
    facts['contacts'] = [k for k in scored if facts['keys'][k]['contact']]
    if not facts['contaminated']:
        unscored = [k for k in evidence if k not in scored]
        if not acquisition:
            reasons = [f"{k}: {f['reason']}" for k, f in facts['keys'].items() if f['kind'] == 'acquisition']
            if len(reasons) == 1:  # obs_names only
                reasons.append('no acquisition column')
            facts['unauditable'] = 'no usable acquisition key (' + '; '.join(reasons) + ')' + (
                f"; repeated cell ids ({id_source}): {id_fact['repeated_ids']}" if id_fact['usable'] else '')
        elif unscored:
            facts['unauditable'] = (f"several regions under {', '.join(unscored)} but no usable coordinates "
                                    f"({facts['coordinates']})")
    for k in hits + facts['contacts']:  # a touching key can turn out a partial overlay (close_pair_facts)
        facts['keys'][k]['labels'] = region_labels(obs, copies if k == 'cell ids' else keys[k][2],
                                                   facts['keys'][k]['regions'])
    if facts['contaminated']:
        facts['labels'] = facts['keys'][facts['key']]['labels']
    return facts


def region_roles(section, ctx, registry, cervilla_sections, cervilla_candidates):
    """The testbed roles of a section: (roles, fail reason, active, R1 exclusion actions). fail: H2 primary (claim P
    data) or a Cervilla section (claim X data); active: embedded (embed_cap > 0), in a contrast (in_contrasts, or a
    registry contrast's batches), a town bridge (town_role bridge_conditional, xhs1011 12/13: its condition, xhs1022
    0-3 being their halves, is confirmed, so the bridge stands although Phase 1 does not embed it), a REF / MATCH
    candidate or the MATCH / SWAP token of an embedded section or a bridge."""
    tables, sets = ctx['tables'], ctx['sets']
    roles, caps, contrasts, tokens, bridges = [], [], [], [], []

    def bridge(r):
        return (r.get('town_role') or '').startswith('bridge_conditional')
    for name in ('xhs1022_sections', 'h2_sections', 'town_sections'):
        for r in tables[name]:
            if r['section'] == section:
                roles.append(' '.join(x for x in (name.replace('_sections', ''), r.get('role', ''),
                                                   r.get('tech_group', '')) if x))
                if int(r.get('embed_cap') or 0) > 0:
                    caps.append(f'{name}.tsv')
                if name == 'town_sections' and bridge(r):
                    roles[-1] += ', bridge_conditional (the halves are confirmed)'
                    bridges.append('drop it as a town bridge (town_role bridge_conditional)')
                contrasts += [c.strip() for c in (r.get('in_contrasts') or '').split(',') if c.strip()]
    for name, contrast in ((registry or {}).get('contrasts') or {}).items():
        if section in [str(b) for b in (contrast or {}).get('batches') or []]:
            contrasts.append(name)
    contrasts = list(OrderedDict.fromkeys(contrasts))
    if section in sets['REF']:
        roles.append('REF candidate')
        tokens.append('drop it from the REF candidates (R1-e takes the next)')
    if section in sets['MATCH256']:
        roles.append('MATCH_256 target')
        tokens.append('drop it as a MATCH_256 target')
    for table, column, what in (('h2_sections', 'match_token_section', 'MATCH'),
                                ('town_sections', 'swap_token_section', 'SWAP')):
        users = [r['section'] for r in tables[table]
                 if r.get(column) == section and (int(r.get('embed_cap') or 0) > 0 or bridge(r))]
        if users:
            roles.append(f'{what} token of {short(users, 4)}')
            tokens.append(f'replace it as {column} of {short(users, 6)}')
    if cervilla_candidates.get(section):
        roles.append(f'Cervilla MATCH candidate ({short(cervilla_candidates[section], 3)})')
        tokens.append(f'drop it from the Cervilla MATCH candidates ({short(cervilla_candidates[section], 3)})')
    fail = ('H2 primary, claim P' if section in sets['H2_PRIMARY'] else
            'Cervilla section, claim X' if section in cervilla_sections else '')
    actions = ([f"embed_cap 0 in {', '.join(caps)}"] if caps else []) + (
        [f"drop it from {', '.join(contrasts)}"] if contrasts else []) + bridges + tokens
    return roles, fail, bool(caps or contrasts or bridges or tokens), actions


def region_text(facts, key=None):
    """'<key>: <k> regions: <value> <n> [x .., y ..], ...; largest core-box overlap ..; foreign .., cells >= 25 %
    foreign .. (<m> mixed cells)' (for the cell ids: the ids held by several rows and the distance of their copies,
    those repeated among the distinct rows within one value of the acquisition keys and the share of the cells in their
    copy groups, then the copy groups) and the verdict of the key (overlay, partial overlay, conflict, border
    contact)."""
    key = key or facts.get('key')
    f = facts['keys'][key]
    boxes = ', '.join(f"{r['value']} {r['n']}" + (f" [x {r['bbox'][0]:.0f}-{r['bbox'][1]:.0f}, y {r['bbox'][2]:.0f}-"
                                                  f"{r['bbox'][3]:.0f}]" if r['bbox'] else '') for r in f['regions'])
    if f['kind'] == 'ids':  # the section's close pairs follow on their own line (check_regions)
        text = f"cell ids ({f['columns'][0]}): {f['repeated_ids']} ids held by several rows"
        if f.get('twins'):
            same = int(round((f['twins_same_position'] or 0) * f['twins']))
            text += (f" (copy pairs: {same} at the same position, {f['twins'] - same} apart"
                     + (f", a median {fmt(f['twin_apart_median'], 1)} apart" if f.get('twin_apart_median') is not None
                        else '') + ')')
        if f['repeated_scored'] != f['repeated_ids']:
            text += (f"; {f['repeated_scored']} repeated among the distinct rows"
                     + (f" within one value of {' + '.join(f['partition'])}" if f.get('partition') else ''))
        text += f"; copy groups {f['cells_in_copies']} cells" + (
            f" ({f['cells_in_copies'] / facts['n_distinct']:.1%} of the cells)" if facts.get('n_distinct') else '')
        if len(f['regions']) < 2:  # copy groups smaller than a region (or none): not scored
            return text + ('; below the region size, not scored' if f['cells_in_copies'] else '; not scored')
        text += f": {boxes}"
    else:
        text = f"{key}: {len(f['regions'])} region{'s' if len(f['regions']) != 1 else ''}: {boxes}"
    if f.get('overlay') is not None:
        text += f"; largest core-box overlap {fmt(f['overlay'], 2)}"
    text += (f"; foreign {fmt(f['foreign_mean'])}" + (' (among the copy groups)' if f['kind'] == 'ids' else '')
             + f", cells >= {REGION_FOREIGN_CELL:.0%} foreign {fmt(f['foreign_share'])}"
             + (f" ({f['mixed_cells']} mixed cells)" if f.get('mixed_cells') else ''))
    if f['kind'] == 'hint':  # reported only: no verdict (an anatomical annotation mixes in the graph by nature)
        return text
    return text + (' -> partial overlay' if f.get('partial') else ' -> overlay' if f.get('contaminated') else
                   ' -> conflict with the obs names, not an overlay' if f.get('conflict') else
                   ' -> border contact, no overlay' if f.get('contact') else '')


def overlay_what(facts, entry):
    """The verdict phrase of a contaminated section: what its deciding key shows (for the cell ids, the fraction among
    the cells of the copy groups and the share of the section they hold) and, where the close pairs corroborate, what
    TERRA's graph then holds."""
    f = facts['keys'][entry['key']]
    mix = ': its neighbourhoods mix tissues' if facts.get('corroboration') == REGION_CORROBORATE else ''
    overlap = f"core-box overlap {fmt(entry['overlay'], 2)}"
    if f['kind'] == 'ids':
        share = f"{f['cells_in_copies'] / facts['n_distinct']:.1%}" if facts.get('n_distinct') else 'NA'
        return (f"{f['repeated_scored']} cell ids repeated ({f['columns'][0]}; copies a median "
                f"{fmt(f.get('twin_apart_median'), 0)} apart): a second Xenium output in one frame (foreign-neighbour "
                f"fraction {fmt(entry['foreign_mean'])} among the {f['cells_in_copies']} cells of the copy groups, "
                f"{share} of the section's {facts['n_distinct']} cells; {overlap}; no acquisition key shows it){mix}")
    what = (f"{len(entry['regions'])} acquisition regions in one frame under {entry['key']} ("
            + ', '.join(f"{r['value']} {r['n']}" for r in entry['regions'])
            + f"; foreign-neighbour fraction {fmt(entry['foreign_mean'])}, {overlap}")
    if facts.get('partial'):
        what += (f" (below {REGION_OVERLAY}), but the cells where they mix sit on cells of the other region: a "
                 'partial overlay')
    return what + ')' + mix


def judge_overlay(f, spacing, median_close):
    """The close pairs of a section's overlaid and touching keys (a comparable section of a dataset of spacing s and
    median close share): per key, the close share of its mixed cells (mixed_close_share, mixed_close_cells;
    mixed_corroborate by geometry_outlier) and its region with the highest close share that passes geometry_outlier
    (best_group: the overlaid cells may sit in any copy group or region); a border contact whose mixed cells corroborate
    is a partial overlay (the key and the section turn contaminated, partial); the corroboration of a contaminated
    section: REGION_CORROBORATE if the section, the deciding key's mixed cells or one of its regions is a geometry
    outlier (a small overlay is diluted in the section's share); REGION_NOT_CORROBORATE of the key's kind if none is
    although the key has >= REGION_JUDGE_CELLS mixed cells (judged_not: an overlay is unlikely, verify); else
    REGION_CANNOT_JUDGE."""
    for k, kd in f.get('_key_d1', {}).items():
        kf = f['keys'][k]
        if kf['kind'] == 'hint' or not (kf.get('contaminated') or kf.get('contact')):
            continue
        share, cells, _ = close_pairs(kd['mixed'], spacing)
        kf['mixed_close_share'], kf['mixed_close_cells'] = num(share), cells
        kf['mixed_corroborate'] = geometry_outlier(share, median_close, cells)
        best = None
        for r, d in zip(kf['regions'], kd['regions']):
            share_r, cells_r, _ = close_pairs(d, spacing)
            if geometry_outlier(share_r, median_close, cells_r) and (best is None or share_r > best[1]):
                best = (r['value'], share_r, cells_r)
        kf['best_group'] = (OrderedDict([('value', best[0]), ('close_share', num(best[1])), ('close_cells', best[2])])
                            if best else None)
    if not f['contaminated']:
        partial = [k for k in f['contacts'] if f['keys'][k].get('mixed_corroborate')]
        if partial:  # border contact by the core boxes, but the mixed cells sit on cells of the other region
            for k in partial:
                f['keys'][k].update(contaminated=True, contact=False, partial=True)
            key = max(partial, key=lambda k: (f['keys'][k]['kind'] == 'acquisition', f['keys'][k]['foreign_mean'],
                                              len(f['keys'][k]['regions'])))
            kf = f['keys'][key]
            f.update(contaminated=True, partial=True, key=key, foreign_mean=kf['foreign_mean'],
                     foreign_share=kf['foreign_share'], overlay=kf['overlay'], labels=kf.get('labels'),
                     contacts=[k for k in f['contacts'] if k not in partial])
            f.pop('unauditable', None)
    if f['contaminated']:
        kf = f['keys'][f['key']]
        if f['geometry_outlier'] or kf.get('mixed_corroborate') or kf.get('best_group'):
            f['corroboration'] = REGION_CORROBORATE
        elif (kf.get('mixed_cells') or 0) >= REGION_JUDGE_CELLS:
            f['corroboration'], f['judged_not'] = REGION_NOT_CORROBORATE[kf['kind']], True
        else:
            f['corroboration'] = (f"{REGION_CANNOT_JUDGE} ({kf.get('mixed_cells') or 0} mixed cells, fewer than "
                                  f"{REGION_JUDGE_CELLS})")


def close_cluster(xy, close, spacing, median_close):
    """The densest cluster of close cells in a section (a second output over a part of it, too small for the section's
    share): around each close cell (at most REGION_SCAN_MAX of them, a fixed random subset), the close cells and all
    cells within REGION_SCAN_RADIUS x spacing. The disc with the most close cells among those with >=
    REGION_SCAN_CELLS close cells and a close share >= max(REGION_SCAN_SHARE, REGION_CLOSE_FACTOR x the dataset median)
    (found), else the disc with the most close cells (not found): OrderedDict(found, centre, radius, cells,
    close_cells, close_share, threshold); None without close cells."""
    import numpy as np
    from scipy.spatial import cKDTree
    centres = np.flatnonzero(close)
    if not len(centres):
        return None
    if len(centres) > REGION_SCAN_MAX:
        centres = np.sort(np.random.default_rng(0).choice(centres, REGION_SCAN_MAX, replace=False))
    radius = REGION_SCAN_RADIUS * spacing
    cells = np.asarray(cKDTree(xy).query_ball_point(xy[centres], radius, return_length=True))
    near = np.asarray(cKDTree(xy[close]).query_ball_point(xy[centres], radius, return_length=True))
    share = near / np.maximum(cells, 1)
    median = 0.0 if median_close is None or math.isnan(median_close) else median_close
    threshold = max(REGION_SCAN_SHARE, REGION_CLOSE_FACTOR * median)
    passing = np.flatnonzero((near >= REGION_SCAN_CELLS) & (share >= threshold))
    i = passing[np.argmax(near[passing])] if len(passing) else int(np.argmax(near))
    centre = xy[centres[i]]
    return OrderedDict([('found', bool(len(passing))), ('centre', [round(float(centre[0]), 1),
                                                                   round(float(centre[1]), 1)]),
                        ('radius', float(f'{radius:.4g}')), ('cells', int(cells[i])), ('close_cells', int(near[i])),
                        ('close_share', num(float(share[i]))), ('threshold', num(threshold))])


def close_pair_facts(facts):
    """The close pairs of the audited sections (check_regions), from the distinct cells' nearest-neighbour distances
    (_d1 of audit_regions). Per dataset: the spacing s (the median over its sections of the section median d1), the
    reference spacing (the median of the section spacings), the sections that are not comparable (a spacing outside
    REGION_COMPARABLE x the reference: another coordinate unit, or a far denser / sparser tissue), the median / 90th
    percentile / max of the comparable sections' close shares, their geometry outliers (geometry_outlier) and clusters
    (close_cluster). Per section: close_share (d1 < REGION_CLOSE x s), close_cells, d1_median_rel (median d1 / s),
    spacing_rel, comparable, geometry_outlier, cluster (None, None and False without usable coordinates); for a
    comparable section, judge_overlay (a partial overlay; the corroboration of a contaminated section); a contaminated
    section that is not comparable gets REGION_NOT_COMPARABLE. Returns the per-dataset facts."""
    import numpy as np
    for f in facts.values():
        f.update(close_share=None, close_cells=None, d1_median_rel=None, spacing_rel=None, comparable=None,
                 geometry_outlier=False, cluster=None)
        if f.get('contaminated'):
            f['corroboration'] = 'close pairs not computed (no usable coordinates)'
    block = OrderedDict()
    for d in DATASET_IDS:
        secs = [s for s in facts if s.startswith(f'{d}_') and facts[s].get('_d1') is not None]
        if not secs:
            continue
        spacing = float(np.median([np.median(facts[s]['_d1']) for s in secs]))
        reference = float(np.median([facts[s]['spacing'] for s in secs]))
        close = {}
        for s in secs:
            f = facts[s]
            close[s], f['close_cells'], rel = close_pairs(f['_d1'], spacing)
            ratio = f['spacing'] / reference if reference > 0 else float('nan')
            f.update(close_share=num(close[s]), d1_median_rel=num(rel, 3), spacing_rel=num(ratio, 3),
                     comparable=bool(REGION_COMPARABLE[0] <= ratio <= REGION_COMPARABLE[1]))
        comparable = [s for s in secs if facts[s]['comparable']]
        shares = np.array([close[s] for s in comparable if close[s] is not None], dtype=float)
        median_close = float(np.median(shares)) if len(shares) else float('nan')
        for s in secs:
            f = facts[s]
            if not f['comparable']:
                if f['contaminated']:
                    f['corroboration'] = f"{REGION_NOT_COMPARABLE} (spacing {fmt(f['spacing_rel'], 2)} x xhs{d}'s)"
                continue
            f['geometry_outlier'] = geometry_outlier(close[s], median_close, f['close_cells'])
            judge_overlay(f, spacing, median_close)
            if not f['geometry_outlier'] and not f['contaminated']:
                f['cluster'] = close_cluster(f['_xy'], (f['_d1'] > 0) & (f['_d1'] < REGION_CLOSE * spacing), spacing,
                                             median_close)
        top = max(comparable, key=lambda s: -1.0 if close[s] is None else close[s]) if comparable else None
        block[d] = OrderedDict([
            ('spacing', float(f'{spacing:.4g}')), ('reference_spacing', float(f'{reference:.4g}')),
            ('sections', len(secs)), ('not_comparable', [s for s in secs if not facts[s]['comparable']]),
            ('close_share_median', num(median_close, 5)),
            ('close_share_p90', num(float(np.percentile(shares, 90)), 5) if len(shares) else None),
            ('close_share_max', num(float(shares.max()), 5) if len(shares) else None),
            ('max_section', top if top and close[top] else None),
            ('outliers', [s for s in comparable if facts[s]['geometry_outlier']]),
            ('clusters', [s for s in comparable if (facts[s]['cluster'] or {}).get('found')])])
    return block


def check_regions(rep, args, ctx):
    """P0-13: every silver section of the five skin datasets audited for several acquisition regions filed under one
    section in one coordinate frame (1022_batch30: the BK22 C1 region of slide 0056853 under the BK25 D2 section of
    slide 0056865), which mixes two tissues in TERRA's neighbourhoods. Evidence: the acquisition keys (obs_names, which
    outranks the sheet columns of ACQUISITION_KEYS) and the repeated Xenium cell ids (a second output filed under one
    section repeats ids of the first: the only per-cell sign where the obs names carry no output folder and the columns
    come from a sample sheet, as in xhs1000), on the distinct rows; slide-hint columns are reported only. An overlay
    (mark_overlay) in an H2 primary (or Cervilla) section FAILs, in another testbed section WARNs with an R1 exclusion
    proposal; a section outside the testbeds (or already excluded) is INFO; a section without a usable acquisition key
    (or coordinates) WARNs as unauditable; border contact, repeated ids without an overlay, strays and slide-hint splits
    are INFO. Duplicated rows have their own verdict (>= REGION_DUPLICATED of the rows: FAIL / WARN with an R1 proposal
    to drop them; fewer: INFO). Testbed sections WARN to verify (no exclusion proposal) for: an overlay whose many mixed
    cells have no close pairs (judge_overlay), a metadata conflict (a sheet column against the obs names), two outputs
    side by side holding >= REGION_SECOND_OUTPUT of the cells (copy groups apart), and the close pairs alone (a geometry
    outlier, a cluster of close cells, or close pairs not comparable with the dataset's: close_pair_facts); outside the
    testbeds these are INFO."""
    import yaml
    rep.head(f'regions (P0-13): acquisition regions per silver section (TERRA graph: {REGION_K} nearest neighbours on '
             'obsm spatial, per section)')
    t0 = time.time()
    silver, tables = ctx['silver'], ctx['tables']
    registry_path = Path(args.tables_dir) / 'registry.yaml'
    registry = yaml.safe_load(registry_path.read_text()) if registry_path.is_file() else {}
    cervilla_rows = tables.get('cervilla_sections', [])
    cervilla_sections = {r['section'] for r in cervilla_rows}
    candidates_path = Path(args.match_candidates or Path(args.tables_dir) / 'match_candidates.tsv')
    cervilla_candidates = defaultdict(list)
    if candidates_path.is_file():
        for (platform, tumour), entries in read_match_candidates(candidates_path).items():
            for _, secs in entries:
                for s in secs:
                    cervilla_candidates[s].append(f'{platform}/{tumour}')
    sections = [f'{d}_batch{b}' for d, b in sorted(silver.index)]
    rep.line(f'  {len(sections)} sections of datasets {", ".join(DATASET_IDS)}; acquisition keys: obs_names, '
             f"{', '.join(ACQUISITION_KEYS)}; the repeated Xenium cell ids ({', '.join(CELL_ID_COLUMNS)}, else the "
             'obs names); other slide-hint columns are reported only')
    rep.line(f'  duplicated rows (a row at the position of an earlier row, or a copy of a cell id within '
             f'{REGION_SAME_POSITION} of its first copy) are reported apart (>= {REGION_DUPLICATED:.0%} of the rows '
             'decide) and left out of everything else; region: a key value with >= '
             f'{REGION_MIN_CELLS} cells and >= {REGION_MIN_FRACTION:.1%} of the section (else strays); usable key: '
             f'values for >= {REGION_COVERAGE:.0%} of the cells (placeholders such as nan / MISSING count as '
             f'missing), <= {REGION_MAX_STRAYS:.0%} strays; the copies of repeated cell ids are counted within one '
             'value of the acquisition keys; overlay (contaminated): mean foreign-neighbour fraction >= '
             f"{REGION_CONTAMINATED} and two regions' core boxes ({REGION_CORE[0]:.0%}-{REGION_CORE[1]:.0%} "
             f'quantiles) overlapping by >= {REGION_OVERLAY} of the smaller; the fraction alone is border contact; '
             'where the obs names show no overlay, a sheet column that says overlay is a conflict')
    rep.line(f'  close pairs (no metadata, every section with coordinates, distinct rows): a close cell has another '
             f"cell within {REGION_CLOSE} x s (s: the dataset's spacing, the median over its sections of the section "
             'median nearest-neighbour distance d1, coordinate units); real cell centroids never nearly coincide, '
             'overlaid tissue does; a section compares with its dataset only at a spacing (median distance to the '
             f'{REGION_SPACING_K}th nearest cell) of {REGION_COMPARABLE[0]}-{REGION_COMPARABLE[1]} x the dataset\'s; '
             f'geometry outlier (a section, a region or the mixed cells of a key): >= {REGION_CLOSE_MIN_CELLS} close '
             f'cells, close share >= {REGION_CLOSE_SHARE} and >= {REGION_CLOSE_FACTOR} x the dataset median; it '
             f'corroborates an overlay (none among >= {REGION_JUDGE_CELLS} mixed cells: verify instead of FAIL) and '
             'turns border contact into a partial overlay; alone, or as a cluster (>= '
             f'{REGION_SCAN_CELLS} close cells and >= {REGION_SCAN_SHARE} within {REGION_SCAN_RADIUS} s of one), it '
             'WARNs a testbed section to verify')
    if cervilla_rows:
        sources = [r.get('cosmx_slide') or r.get('zip') or '' for r in cervilla_rows]
        missing = [r['section'] for r, src in zip(cervilla_rows, sources) if not src]
        rep.line(f'  the {len(cervilla_rows)} Cervilla sections (claim X) are not in this silver index: '
                 'prepare_cervilla_data.py builds each from one source, a Xenium bundle or one CosMx slide '
                 f'(cervilla_sections.tsv zip / cosmx_slide: {len(set(s for s in sources if s))} sources), so each '
                 'holds one acquisition frame'
                 + (f'; NO source listed for {short(missing)}' if missing else '')
                 + ' (the overlap check of FARM_metatoken.md step 5 is another test: copies of corpus files)')
    if not sections:
        rep.add('FAIL', 'regions', f'no silver section of datasets {DATASET_IDS} in {args.silver_roots}')
        return
    facts = OrderedDict()
    for i, s in enumerate(sections, 1):
        path = silver.paths(s)[0]
        try:
            facts[s] = audit_regions(path)
        except Exception as error:
            facts[s] = OrderedDict([('path', path), ('n', None), ('n_distinct', None), ('notes', []), ('keys', {}),
                                    ('usable_keys', []), ('n_regions', 0), ('n_strays', 0), ('repeated_ids', 0),
                                    ('basis', 'none'), ('contacts', []), ('conflicts', []), ('contaminated', False),
                                    ('duplicated', {}),
                                    ('unauditable', f'unreadable: {type(error).__name__}: {str(error)[:160]}')])
        if i % 20 == 0 or i == len(sections):
            rep.line(f'    {i}/{len(sections)} sections read ({time.time() - t0:.0f} s)')
    close_block = close_pair_facts(facts)
    flagged, unauditable, outside, stray_sections, contacts, repeated = [], [], [], [], [], []
    duplicated, conflicts, side, geometry, verify = [], [], [], [], []
    hints, proposals = defaultdict(list), OrderedDict()
    rank = {'FAIL': 5, 'WARN': 4, 'UNAUDITABLE': 3, 'INFO': 2, 'CLEAN': 1}

    def propose(s, severity, reason, action):
        """An R1 proposal (one entry per section: a contaminated section with duplicated rows gets both actions)."""
        entry = proposals.setdefault(s, OrderedDict([('section', s), ('severity', severity), ('reason', []),
                                                     ('action', [])]))
        entry['severity'] = max(entry['severity'], severity, key=rank.get)
        entry['reason'].append(reason)
        entry['action'].append(action)

    def to_verify(s, kind, action=None):
        verify.append(OrderedDict([('section', s), ('kind', kind), ('roles', facts[s]['roles'])]
                                  + ([('action_if_confirmed', action)] if action else [])))
    for s, f in facts.items():
        roles, fail, active, actions = region_roles(s, ctx, registry, cervilla_sections, cervilla_candidates)
        f['roles'], f['fail_reason'], f['active'] = roles, fail, bool(fail or active)
        testbed, findings = f['active'], []
        exclude = 'exclude: ' + ('; '.join(actions) if actions else 'drop it from every testbed table')
        if f.get('unauditable'):
            f['severity'] = 'UNAUDITABLE'
            unauditable.append(s)
        elif f['contaminated']:
            if f.get('judged_not'):  # an overlay by the core boxes that the close pairs make unlikely: verify
                f['severity'] = 'WARN' if testbed else 'INFO'
            else:
                f['severity'] = 'FAIL' if fail else 'WARN' if active else 'INFO'
            entry = OrderedDict([('section', s), ('severity', f['severity']), ('key', f['key']),
                                 ('foreign_mean', f['foreign_mean']), ('foreign_share', f['foreign_share']),
                                 ('overlay', f['overlay']), ('partial', bool(f.get('partial'))),
                                 ('regions', f['keys'][f['key']]['regions']),
                                 ('overlap', f['keys'][f['key']]['overlap']), ('roles', roles),
                                 ('close_share', f.get('close_share')),
                                 ('mixed_close_share', f['keys'][f['key']].get('mixed_close_share')),
                                 ('best_group', f['keys'][f['key']].get('best_group')),
                                 ('corroboration', f.get('corroboration')), ('verify', bool(f.get('judged_not')))])
            flagged.append(entry)
            findings.append((f['severity'], 'overlay'))
            if f['severity'] == 'INFO':
                outside.append(s)
            elif f.get('judged_not'):
                f['action'] = exclude
                to_verify(s, 'overlay without close pairs', exclude)
            else:
                f['action'] = exclude
                propose(s, f['severity'], fail or '; '.join(roles), exclude)
        else:
            f['severity'] = 'CLEAN'
        # Duplicated rows: >= REGION_DUPLICATED of the rows decide (FAIL / WARN), fewer are INFO
        dup = f.get('duplicated') or {}
        f['duplicated_severity'] = None
        if dup.get('rows'):
            f['duplicated_severity'] = (('FAIL' if fail else 'WARN' if active else 'INFO')
                                        if dup['share'] >= REGION_DUPLICATED else 'INFO')
            duplicated.append(s)
            findings.append((f['duplicated_severity'], 'duplicated rows'))
            if f['duplicated_severity'] != 'INFO':
                f['duplicated_action'] = (f"drop its {dup['rows']} duplicated rows (rebuild the silver section with "
                                          f"one row per position), or {exclude}")
                propose(s, f['duplicated_severity'], 'duplicated rows', f['duplicated_action'])
        # A sheet column that says overlay where the obs names show none: a metadata conflict (verify)
        f['conflict_severity'] = None
        if f.get('conflicts'):
            f['conflict_severity'] = 'WARN' if testbed else 'INFO'
            conflicts.append(s)
            findings.append((f['conflict_severity'], 'conflict'))
            if testbed:
                to_verify(s, 'metadata conflict')
        # Two outputs side by side (copy groups apart) holding a large share of the cells: verify both belong
        ids = f.get('keys', {}).get('cell ids')
        f['side_severity'] = None
        if (not f['contaminated'] and ids and ids['usable'] and len(ids['regions']) >= 2
                and ids['foreign_mean'] is not None and f.get('n_distinct')
                and ids['cells_in_copies'] >= REGION_SECOND_OUTPUT * f['n_distinct']):
            f['side_severity'] = 'WARN' if testbed else 'INFO'
            side.append(s)
            findings.append((f['side_severity'], 'outputs side by side'))
            if testbed:
                to_verify(s, 'two outputs side by side')
        # The close pairs without metadata evidence: a geometry outlier, a cluster, or not comparable
        f['geometry_severity'] = f['geometry_kind'] = None
        if f.get('geometry_outlier') and f['contaminated']:
            f['geometry_severity'] = 'CORROBORATES'
        elif not f['contaminated']:
            f['geometry_kind'] = ('outlier' if f.get('geometry_outlier') else
                                  'cluster' if (f.get('cluster') or {}).get('found') else
                                  'not comparable' if f.get('comparable') is False else None)
            if f['geometry_kind']:
                f['geometry_severity'] = 'WARN' if testbed else 'INFO'
                geometry.append(s)
                findings.append((f['geometry_severity'], f"close pairs: {f['geometry_kind']}"))
                if testbed:
                    to_verify(s, f"close pairs: {f['geometry_kind']}")
        if f.get('n_strays'):
            stray_sections.append(s)
        if f.get('contacts') and not f['contaminated']:
            contacts.append(s)
        if (ids and ids['usable'] and ids.get('repeated_distinct') and not f['contaminated']
                and f['side_severity'] != 'WARN'):  # repeats beyond duplicated rows, not in a verdict of their own
            repeated.append(s)
        for k, kf in f.get('keys', {}).items():
            if kf['kind'] == 'hint' and len(kf['regions']) >= 2 and kf['foreign_mean'] is not None:
                hints[k].append(s)
        f['findings'] = [OrderedDict([('status', st), ('kind', k)]) for st, k in findings]
        f['status'] = max([f['severity']] + [st for st, _ in findings], key=rank.get)

    def role_text(s):
        return '; '.join(facts[s]['roles']) or 'no testbed role'

    def dataset_of(s):
        return close_block.get(s.split('_')[0], {})

    def median_text(s):
        return f"xhs{s.split('_')[0]} median {fmt(dataset_of(s).get('close_share_median'), 4)}"

    def cluster_text(s):
        c = facts[s].get('cluster') or {}
        return (f"{c.get('close_cells')} of the {c.get('cells')} cells within {REGION_SCAN_RADIUS} s of "
                f"({c['centre'][0]:.0f}, {c['centre'][1]:.0f}) are close ({fmt(c.get('close_share'), 3)})"
                if c.get('centre') else '-')

    def close_text(s):
        """The close pairs of a section against its dataset, and their verdict."""
        f = facts[s]
        text = (f"{fmt(f['close_share'], 4)} of the cells within {REGION_CLOSE} s of another cell ({f['close_cells']} "
                f"cells; {median_text(s)}), median d1 {fmt(f['d1_median_rel'], 2)} s, spacing "
                f"{fmt(f['spacing_rel'], 2)} x the dataset's")
        if f.get('comparable') is False:
            return text + (f' -> {REGION_NOT_COMPARABLE} (another coordinate unit or a far denser / sparser '
                           'tissue)' + ('' if f['contaminated'] else ': ' + ('verify its coordinates' if f['active']
                                                                            else 'outside the testbeds (INFO)')))
        if (f.get('cluster') or {}).get('found'):
            text += f'; cluster: {cluster_text(s)}'
        if f['contaminated']:
            kf = f['keys'][f['key']]
            best = kf.get('best_group')
            return (text + f"; mixed cells {fmt(kf.get('mixed_close_share'), 4)} ({kf.get('mixed_close_cells')} close "
                    f"of {kf.get('mixed_cells')})" + (f"; group {best['value']} {fmt(best['close_share'], 4)} "
                                                       f"({best['close_cells']} close cells)" if best else '')
                    + f" -> {f.get('corroboration')}")
        if f.get('geometry_outlier') or (f.get('cluster') or {}).get('found'):
            return text + (' -> geometry outlier: ' if f.get('geometry_outlier') else ' -> close-pair cluster: ') + (
                REGION_GEOMETRY_WARN if f['active'] else 'outside the testbeds (INFO)')
        return text

    def corroboration_text(s):
        f = facts[s]
        kf = f['keys'][f['key']]
        best = kf.get('best_group')
        rows = (f.get('duplicated') or {}).get('rows')
        mixed = (f"mixed cells {fmt(kf['mixed_close_share'], 4)}, {kf['mixed_close_cells']} close of "
                 f"{kf.get('mixed_cells')}; " if kf.get('mixed_close_cells') is not None else '')
        return (f"close pairs {fmt(f.get('close_share'), 4)} ({mixed}"
                + (f"group {best['value']} {fmt(best['close_share'], 4)}; " if best else '')
                + median_text(s) + (f'; {rows} duplicated rows left out' if rows else '')
                + f"): {f.get('corroboration')}")

    def duplicated_text(s):
        f = facts[s]
        dup = f['duplicated']
        other = '; '.join(f"other {'output folder' if k == 'obs_names' else k} than the earlier row: {v['rows']} "
                          f"({', '.join(v['values'])})" for k, v in dup['other_values'].items())
        sheet = [k for k in dup['other_values'] if k != 'obs_names']
        return (f"{dup['rows']} duplicated rows ({dup['share']:.2%} of its {f['n']} rows: at the position of an "
                f"earlier row, or a copy of a cell id on its first copy; {dup['same_id']} repeat the earlier row's "
                'cell id' + (f'; {other}' if other else '')
                + ('; a per-cell join of the sample sheet?' if sheet else '') + ')')

    def evidence_text(s):
        f = facts[s]
        return ('no usable acquisition key: unauditable' if f.get('unauditable') else
                f"no overlay under {REGION_BASIS[f['basis']]}")

    def geometry_text(s):
        f = facts[s]
        if f['geometry_kind'] == 'not comparable':
            return (f"{REGION_NOT_COMPARABLE}: its spacing is {fmt(f['spacing_rel'], 2)} x xhs{s.split('_')[0]}'s "
                    f"(median d1 {fmt(f['d1_median_rel'], 2)} s): another coordinate unit or a far denser / sparser "
                    f"tissue, so the close pairs cannot vouch for it ({evidence_text(s)}): verify its coordinates")
        where = (f"a cluster in one part: {cluster_text(s)} vs {median_text(s)}; the whole section "
                 f"{fmt(f['close_share'], 4)}" if f['geometry_kind'] == 'cluster' else
                 f"close pairs {fmt(f['close_share'], 4)} of the cells vs {median_text(s)}")
        return (f"{REGION_GEOMETRY_WARN} ({where}, median d1 {fmt(f['d1_median_rel'], 2)} s, spacing "
                f"{fmt(f['spacing_rel'], 2)} x the dataset's; {evidence_text(s)}); no exclusion proposal from "
                'geometry alone')
    # Per dataset: the evidence the sections were audited by, the keys used, regions per section, ids, strays, close
    # pairs
    datasets = OrderedDict()
    for d in DATASET_IDS:
        secs = [s for s in facts if s.startswith(f'{d}_')]
        if not secs:
            continue
        audited = [s for s in secs if not facts[s].get('unauditable')]
        regions = Counter(min(facts[s]['n_regions'], 3) for s in audited)
        g = close_block.get(d, {})
        datasets[d] = OrderedDict([
            ('sections', len(secs)), ('keys_used', dict(Counter(k for s in secs for k in facts[s]['usable_keys']))),
            ('audit_basis', dict(Counter(facts[s]['basis'] for s in audited))),
            ('coordinates', dict(Counter(facts[s].get('coordinates', 'unreadable') for s in secs))),
            ('cell_id_source', dict(Counter(facts[s]['keys']['cell ids']['columns'][0] for s in secs
                                            if 'cell ids' in facts[s]['keys'] and facts[s]['keys']['cell ids']['usable']))),
            ('regions_1', regions[1]), ('regions_2', regions[2]), ('regions_3_or_more', regions[3]),
            ('unauditable', [s for s in secs if s in unauditable]),
            ('stray_sections', [s for s in secs if s in stray_sections]),
            ('stray_cells', sum(facts[s]['n_strays'] for s in secs)),
            ('repeated_id_sections', [s for s in secs if facts[s].get('repeated_ids')]),
            ('duplicated_sections', [s for s in secs if s in duplicated]),
            ('duplicated_rows', sum((facts[s].get('duplicated') or {}).get('rows', 0) for s in secs)),
            ('contaminated', [s for s in secs if facts[s]['contaminated']]),
            ('conflicts', [s for s in secs if s in conflicts]),
            ('spacing', g.get('spacing')), ('close_share_median', g.get('close_share_median')),
            ('close_share_p90', g.get('close_share_p90')), ('close_share_max', g.get('close_share_max')),
            ('geometry_outliers', g.get('outliers', [])), ('clusters', g.get('clusters', [])),
            ('not_comparable', g.get('not_comparable', []))])
        x = datasets[d]
        basis = ', '.join(f'{REGION_BASIS[b]} {x["audit_basis"][b]}' for b in REGION_BASIS if b in x['audit_basis'])
        rep.line(f"  xhs{d}: {x['sections']} sections; coordinates {x['coordinates']}; usable acquisition keys "
                 f"{x['keys_used'] or '-'}; audited by {basis or '-'}; cell ids from {x['cell_id_source'] or '-'}, "
                 f"repeated in {len(x['repeated_id_sections'])} sections; duplicated rows in "
                 f"{len(x['duplicated_sections'])} sections ({x['duplicated_rows']} rows); regions per section 1: "
                 f"{x['regions_1']}, 2: {x['regions_2']}, 3+: {x['regions_3_or_more']}; unauditable "
                 f"{len(x['unauditable'])}; strays in {len(x['stray_sections'])} sections ({x['stray_cells']} cells); "
                 f"contaminated {short(x['contaminated'], 6) or '-'}")
        if g:
            rep.line(f"  xhs{d} close pairs: s {g['spacing']} ({g['sections']} sections with coordinates, "
                     f"{len(g['not_comparable'])} not comparable); close share median "
                     f"{fmt(g['close_share_median'], 4)}, 90th percentile {fmt(g['close_share_p90'], 4)}, max "
                     f"{fmt(g['close_share_max'], 4)} ({g['max_section'] or '-'}); geometry outliers "
                     f"{short(g['outliers'], 8) or '-'}; clusters {short(g['clusters'], 8) or '-'}; not comparable "
                     f"{short(g['not_comparable'], 8) or '-'}")
        else:
            rep.line(f'  xhs{d} close pairs: no section with usable coordinates')
    # The sections worth a look: contaminated, several regions, repeated ids, duplicated rows, conflicts, contact,
    # strays, unauditable, hint splits, close pairs (outlier, cluster, not comparable)
    for s, f in facts.items():
        several = [k for k in f['usable_keys'] if len(f['keys'][k]['regions']) >= 2]
        if f.get('repeated_ids'):
            several.append('cell ids')
        split = [k for k, kf in f['keys'].items() if kf['kind'] == 'hint' and len(kf['regions']) >= 2
                 and (kf['foreign_mean'] or 0) >= REGION_CONTAMINATED]
        if not (f['contaminated'] or several or split or f.get('n_strays') or f.get('unauditable')
                or f.get('findings')):
            continue
        sample = ', '.join(f.get('samples', {})) or '-'
        kinds = list(OrderedDict.fromkeys(x['kind'] for x in f['findings']))
        rep.line(f"  {s} {f['status']}{' (' + ', '.join(kinds) + ')' if kinds else ''} | {role_text(s)} | "
                 f"{fmt(f['n'])} cells ({f.get('coordinates', '-')}; "
                 f"{'evidence' if f.get('unauditable') else 'audited by'} {REGION_BASIS[f['basis']]}) | sample "
                 f"{sample[:60]}")
        if f.get('unauditable'):
            rep.line(f"      unauditable: {f['unauditable']}")
        if (f.get('duplicated') or {}).get('rows'):
            rep.line(f'      duplicated rows: {duplicated_text(s)}')
        for k in ([f['key']] if f.get('key') in several else []) + [k for k in several if k != f.get('key')]:
            rep.line(f'      {region_text(f, k)}')
        for k in split:
            rep.line(f'      slide hint (reported only) {region_text(f, k)}')
        for k in f['usable_keys']:
            if f['keys'][k]['n_strays']:
                rep.line(f"      strays of {k}: {f['keys'][k]['n_strays']} cells {f['keys'][k]['strays']}")
        if f.get('close_share') is not None:
            rep.line(f'      close pairs: {close_text(s)}')
        for value, per in (f.get('labels') or {}).items():
            listed = [f"{c} {', '.join(f'{lab} ({cnt})' for lab, cnt in top)}" for c, top in per.items() if top]
            if listed:
                rep.line(f"      labels of {value}: {'; '.join(listed)}")
        if f.get('notes'):
            rep.line(f"      notes: {'; '.join(f['notes'])}")
        if s in proposals:
            rep.line(f"      R1 proposal (P0-13): {s}: {' | '.join(proposals[s]['action'])}")
        for v in verify:
            if v['section'] == s:
                rep.line(f"      verify (P0-13): {s}: {v['kind']}" + (
                    f"; if confirmed: {v['action_if_confirmed']}" if v.get('action_if_confirmed') else ''))
    # Verdicts
    for e in flagged:
        s = e['section']
        f = facts[s]
        what = f"{overlay_what(f, e)}; {corroboration_text(s)}"
        if e['severity'] == 'FAIL':
            rep.add('FAIL', 'regions', f"{s} ({f['fail_reason']}): {what}; decide before R1: {f['action']} "
                                       '(a change of the primary data), or rebuild the section from one region')
        elif e['severity'] == 'WARN' and f.get('judged_not'):
            rep.add('WARN', 'regions', f"{s} ({role_text(s)}): {what}: verify (plot the section coloured by "
                                       f"{e['key']}); if it is an overlay, R1 proposal: {f['action']}" + (
                                           '; if two outputs side by side, verify that both belong to the sample'
                                           if f['keys'][e['key']]['kind'] == 'ids' else ''))
        elif e['severity'] == 'WARN':
            rep.add('WARN', 'regions', f"{s} ({'; '.join(e['roles'])}): {what}: R1 proposal: {f['action']}")
    for s in duplicated:
        f = facts[s]
        if f['duplicated_severity'] == 'FAIL':
            rep.add('FAIL', 'regions', f"{s} ({f['fail_reason']}): {duplicated_text(s)}: TERRA's graph holds these "
                                       f"cells twice; decide before R1: {f['duplicated_action']} (a change of the "
                                       'primary data)')
        elif f['duplicated_severity'] == 'WARN':
            rep.add('WARN', 'regions', f"{s} ({role_text(s)}): {duplicated_text(s)}: TERRA's graph holds these cells "
                                       f"twice: R1 proposal: {f['duplicated_action']}")
    for s in conflicts:
        f = facts[s]
        if f['conflict_severity'] == 'WARN':
            names = f['keys']['obs_names']
            outputs = len(names['regions'])
            rep.add('WARN', 'regions', f"{s} ({role_text(s)}): metadata conflict: the output folder in the obs names "
                                       f"shows {outputs} output{'s' if outputs != 1 else ''} without an overlay, but "
                                       + '; '.join(region_text(f, k) for k in f['conflicts'])
                                       + ': a per-cell join of the sheet column? verify (the obs names decide); no '
                                       'exclusion proposal from a conflict')
    for s in side:
        f = facts[s]
        if f['side_severity'] == 'WARN':
            kf = f['keys']['cell ids']
            boxes = ', '.join(f"{r['value']} {r['n']}" + (
                f" [x {r['bbox'][0]:.0f}-{r['bbox'][1]:.0f}, y {r['bbox'][2]:.0f}-{r['bbox'][3]:.0f}]"
                if r['bbox'] else '') for r in kf['regions'])
            rep.add('WARN', 'regions', f"{s} ({role_text(s)}): two Xenium outputs side by side under one section "
                                       f"({kf['repeated_scored']} cell ids repeated, copies a median "
                                       f"{fmt(kf.get('twin_apart_median'), 0)} apart; copy groups {boxes}: "
                                       f"{kf['cells_in_copies'] / f['n_distinct']:.1%} of the cells; foreign "
                                       f"{fmt(kf['foreign_mean'])}): verify that both outputs belong to the sample "
                                       '(another region or donor changes the cells the section holds); no exclusion '
                                       'proposal')
    for s in geometry:
        if facts[s]['geometry_severity'] == 'WARN':
            rep.add('WARN', 'regions', f'{s} ({role_text(s)}): {geometry_text(s)}')
    if unauditable:
        why = {s: ('no key' if facts[s]['unauditable'].startswith('no usable') else 'unreadable'
                   if facts[s]['unauditable'].startswith('unreadable') else 'no coordinates') for s in unauditable}

        def unauditable_text(s):
            f = facts[s]
            close = ('no close pairs' if f.get('close_share') is None else
                     f"close pairs {fmt(f['close_share'], 4)}" + (', geometry outlier' if f.get('geometry_outlier')
                                                                  else ', cluster' if (f.get('cluster') or {}).get(
                                                                      'found') else ', not comparable'
                                                                  if f.get('comparable') is False else ''))
            return f'{s} ({why[s]}; {role_text(s)}; {close})'
        listed = sorted(unauditable, key=lambda s: not facts[s]['active'])
        rep.add('WARN', 'regions', f'{len(unauditable)} sections cannot be audited from their metadata (no usable '
                                   'acquisition key, or no coordinates; testbed sections first; see the lines above): '
                + short([unauditable_text(s) for s in listed], 12))
    blocking = ([e['section'] for e in flagged if e['severity'] in ('FAIL', 'WARN')]
                + [s for s in duplicated if facts[s]['duplicated_severity'] in ('FAIL', 'WARN')]
                + [s for s in conflicts if facts[s]['conflict_severity'] == 'WARN']
                + [s for s in side if facts[s]['side_severity'] == 'WARN']
                + [s for s in geometry if facts[s]['geometry_severity'] == 'WARN'])
    if not blocking:
        audited = [s for s in sections if s not in unauditable]
        basis = Counter(facts[s]['basis'] for s in audited)
        weak = basis['columns'] + basis['columns+ids'] + basis['ids']
        with_coordinates = sum(g['sections'] for g in close_block.values())
        not_comparable = sum(len(g['not_comparable']) for g in close_block.values())
        rep.add('GO', 'regions', f'{len(audited)} of {len(sections)} sections audited ('
                + ', '.join(f'{REGION_BASIS[b]} {basis[b]}' for b in REGION_BASIS if basis[b]) + '): no testbed '
                f'section holds overlaid acquisition regions, duplicated rows of >= {REGION_DUPLICATED:.0%} or a '
                'metadata conflict'
                + (f'; {weak} of them without an output folder in the obs names: their metadata columns can be joined '
                   'per sample (a second output filed under the sample shows one value), and repeated cell ids catch '
                   'a second output only where its ids repeat the first' if weak else '')
                + f"; close pairs ({with_coordinates} sections with coordinates, {not_comparable} not comparable): no "
                  'testbed section is a geometry outlier, holds a cluster of close pairs or is not comparable '
                  f'(detection floor, UNVERIFIED on real tissue: a whole-section close share >= {REGION_CLOSE_SHARE}, '
                  'about an overlay of 10-20 % of the cells or more; a cluster of >= '
                  f'{REGION_SCAN_CELLS} close cells within {REGION_SCAN_RADIUS} s, a compact patch of a few hundred '
                  'overlaid cells)')
    if outside:
        rep.add('INFO', 'regions', 'contaminated sections outside the testbeds (no testbed role, or already excluded: '
                                   'embed_cap 0, no contrast, no token role): ' + short(
                                       [f"{s} ({facts[s]['key']} foreign {fmt(facts[s]['foreign_mean'])}; "
                                        f"{facts[s].get('corroboration')}; {role_text(s)})" for s in outside], 6))
    minor = [s for s in duplicated if facts[s]['duplicated_severity'] == 'INFO']
    if minor:
        rep.add('INFO', 'regions', f'duplicated rows below {REGION_DUPLICATED:.0%} of the rows, or outside the '
                                   'testbeds (at the position of an earlier row, or a copy of a cell id on its first '
                                   'copy; TERRA\'s graph holds them twice): ' + short(
                                       [f"{s} {facts[s]['duplicated']['rows']} ({facts[s]['duplicated']['share']:.2%}; "
                                        f"same cell id {facts[s]['duplicated']['same_id']}; {role_text(s)})"
                                        for s in minor], 10))
    quiet = [s for s in conflicts if facts[s]['conflict_severity'] == 'INFO']
    if quiet:
        rep.add('INFO', 'regions', 'metadata conflicts outside the testbeds (a sheet column says overlay where the '
                                   'obs names show none): ' + short(
                                       [f"{s} ({', '.join(facts[s]['conflicts'])}; {role_text(s)})" for s in quiet], 8))
    quiet = [s for s in geometry if facts[s]['geometry_severity'] == 'INFO']
    if quiet:
        rep.add('INFO', 'regions', 'close pairs outside the testbeds (no metadata key shows an overlay; no testbed '
                                   'role, or already excluded): ' + short(
                                       [f"{s} ({facts[s]['geometry_kind']}: close pairs "
                                        f"{fmt(facts[s]['close_share'], 4)}, spacing {fmt(facts[s]['spacing_rel'], 2)} "
                                        f"x; {role_text(s)})" for s in quiet], 8))
    if contacts:
        rep.add('INFO', 'regions', f'regions that touch without an overlay (foreign >= {REGION_CONTAMINATED}, core-box '
                                   f'overlap < {REGION_OVERLAY} and the mixed cells without close pairs: border '
                                   'contact, not contaminated): ' + short(
                                       [f"{s} ({', '.join(facts[s]['contacts'])}: foreign "
                                        f"{fmt(facts[s]['keys'][facts[s]['contacts'][0]]['foreign_mean'])}, overlap "
                                        f"{fmt(facts[s]['keys'][facts[s]['contacts'][0]]['overlay'], 2)}; "
                                        f"{role_text(s)})" for s in contacts], 8))
    if repeated:
        def repeated_text(s):
            f = facts[s]
            kf = f['keys']['cell ids']
            state = (f"across the values of {' + '.join(kf['partition'])} only (outputs each numbering from the start)"
                     if not kf['repeated_scored'] and kf.get('partition') else
                     'below the region size' if len(kf['regions']) < 2 else 'border contact' if kf['contact']
                     else 'copy groups apart' if kf['foreign_mean'] is not None else 'not scored')
            involved = (f"; {kf['cells_in_copies'] / f['n_distinct']:.1%} of the cells in copy groups"
                        if f.get('n_distinct') else '')
            return (f"{s} {kf['repeated_ids']} ids ({kf.get('copies') or '-'}; {state}{involved}; close pairs "
                    f"{fmt(f.get('close_share'), 4)}; {role_text(s)})")
        rep.add('INFO', 'regions', 'repeated cell ids without an overlay (a few stray cells of another output, two '
                                   'outputs side by side, or outputs that an acquisition key tells apart): '
                + short([repeated_text(s) for s in repeated], 8))
    if stray_sections:
        rep.add('INFO', 'regions', f'stray cells (a key value of < {REGION_MIN_CELLS} cells or < '
                                   f'{REGION_MIN_FRACTION:.1%}) in {len(stray_sections)} sections: ' + short(
                                       [f"{s} {facts[s]['n_strays']}" for s in stray_sections], 10))
    if hints:
        parts = []
        for k, secs in hints.items():
            values = [facts[s]['keys'][k]['foreign_mean'] for s in secs]
            mixed = [s for s in secs if facts[s]['keys'][k]['foreign_mean'] >= REGION_CONTAMINATED]
            testbed = [s for s in mixed if facts[s]['active']]
            parts.append(f'{k} in {len(secs)} sections (foreign {fmt(min(values), 2)}-{fmt(max(values), 2)})'
                         + (f"; testbed sections with foreign >= {REGION_CONTAMINATED}: " + short(
                             [f"{s} {fmt(facts[s]['keys'][k]['foreign_mean'], 2)} ({role_text(s)})"
                              for s in testbed], 8) if testbed else '')
                         + (f"; other sections: {short([s for s in mixed if s not in testbed], 8)}"
                            if len(mixed) > len(testbed) else ''))
        rep.add('INFO', 'regions', 'slide-hint columns with several values (reported only, never decisive; some are '
                                   'anatomical annotations; a hint that splits a testbed section into overlaid groups '
                                   'is worth a look): ' + ' | '.join(parts))
    def geometry_entry(s):
        return OrderedDict([('section', s), ('dataset', s.split('_')[0]), ('severity', facts[s]['geometry_severity']),
                            ('kind', facts[s]['geometry_kind'] or 'outlier'),
                            ('contaminated', facts[s]['contaminated']),
                            ('close_share', facts[s]['close_share']), ('d1_median_rel', facts[s]['d1_median_rel']),
                            ('spacing_rel', facts[s]['spacing_rel']), ('cluster', facts[s]['cluster']),
                            ('corroboration', facts[s].get('corroboration')), ('roles', facts[s]['roles'])])
    outliers_json = [geometry_entry(s) for s in facts if facts[s].get('geometry_outlier')]
    findings_json = [geometry_entry(s) for s in geometry]
    for f in facts.values():  # the distance and coordinate arrays stay out of the report
        for k in [k for k in f if k.startswith('_')]:
            del f[k]
    exclusions = [OrderedDict([('section', e['section']), ('severity', e['severity']),
                               ('reason', '; '.join(e['reason'])), ('action', ' | '.join(e['action']))])
                  for e in proposals.values()]
    ctx['regions'] = OrderedDict([
        ('fact', 'P0-13'), ('seconds', round(time.time() - t0, 1)),
        ('graph', OrderedDict([('k', REGION_K), ('coordinates', "obsm['spatial'] (x/y_centroid if missing)"),
                               ('self', 'excluded'), ('cells', 'filter_pass == 1 where the column exists'),
                               ('rows', 'the distinct rows (duplicated rows left out)')])),
        ('thresholds', OrderedDict([('region_min_cells', REGION_MIN_CELLS), ('region_min_fraction', REGION_MIN_FRACTION),
                                    ('key_coverage', REGION_COVERAGE), ('key_max_strays', REGION_MAX_STRAYS),
                                    ('contaminated_foreign_mean', REGION_CONTAMINATED),
                                    ('overlay_core_box_overlap', REGION_OVERLAY), ('core_box_quantiles', REGION_CORE),
                                    ('same_position', REGION_SAME_POSITION), ('foreign_cell', REGION_FOREIGN_CELL),
                                    ('placeholders', sorted(REGION_PLACEHOLDERS)),
                                    ('duplicated_rows_share', REGION_DUPLICATED),
                                    ('close_pair_spacing_fraction', REGION_CLOSE),
                                    ('geometry_outlier_share', REGION_CLOSE_SHARE),
                                    ('geometry_outlier_factor', REGION_CLOSE_FACTOR),
                                    ('geometry_outlier_min_close_cells', REGION_CLOSE_MIN_CELLS),
                                    ('judge_min_mixed_cells', REGION_JUDGE_CELLS),
                                    ('spacing_neighbour', REGION_SPACING_K), ('comparable_spacing', REGION_COMPARABLE),
                                    ('cluster_radius', REGION_SCAN_RADIUS),
                                    ('cluster_min_close_cells', REGION_SCAN_CELLS),
                                    ('cluster_share', REGION_SCAN_SHARE),
                                    ('second_output_share', REGION_SECOND_OUTPUT)])),
        ('n_sections', len(sections)), ('flagged', flagged),
        ('unauditable', [OrderedDict([('section', s), ('reason', facts[s]['unauditable'])]) for s in unauditable]),
        ('proposed_exclusions', exclusions), ('to_verify', verify),
        ('duplicated_rows', OrderedDict((s, OrderedDict([('rows', facts[s]['duplicated']['rows']),
                                                         ('share', facts[s]['duplicated']['share']),
                                                         ('severity', facts[s]['duplicated_severity'])]))
                                        for s in duplicated)),
        ('conflicts', {s: facts[s]['conflicts'] for s in conflicts}), ('side_by_side', side),
        ('strays', {s: facts[s]['n_strays'] for s in stray_sections}),
        ('contacts', {s: facts[s]['contacts'] for s in contacts}),
        ('repeated_ids', {s: facts[s]['repeated_ids'] for s in facts if facts[s].get('repeated_ids')}),
        ('hint_splits', {k: v for k, v in hints.items()}),
        ('audit_basis', dict(Counter(facts[s]['basis'] for s in sections if s not in unauditable))),
        ('close_pairs', OrderedDict([
            ('rule', f'distinct rows; close cell: nearest-neighbour distance d1 < {REGION_CLOSE} x s (s: the median '
                     "over the dataset's sections of the section median d1); comparable: a section spacing (median "
                     f'distance to the {REGION_SPACING_K}th nearest cell) of {REGION_COMPARABLE[0]}-'
                     f"{REGION_COMPARABLE[1]} x the dataset's; geometry outlier (a section, a region, the mixed cells "
                     f'of a key): >= {REGION_CLOSE_MIN_CELLS} close cells, close share >= {REGION_CLOSE_SHARE} and >= '
                     f'{REGION_CLOSE_FACTOR} x the dataset median; a contaminated section is corroborated by its own, '
                     "its deciding key's mixed cells' or one region's geometry outlier, judged not to be an overlay "
                     f'(verify) without one among >= {REGION_JUDGE_CELLS} mixed cells; a cluster: >= '
                     f'{REGION_SCAN_CELLS} close cells and >= max({REGION_SCAN_SHARE}, {REGION_CLOSE_FACTOR} x median) '
                     f'within {REGION_SCAN_RADIUS} s of a close cell'),
            ('datasets', close_block)])),
        ('geometry_outliers', outliers_json), ('close_pair_findings', findings_json),
        ('datasets', datasets), ('sections', facts)])


def check_corpus(rep, args, ctx):
    rep.head('corpus (P0-10): columns of the tokenized corpus')
    path = ctx['corpus']
    info_path = os.path.join(path, 'dataset_info.json')
    if not os.path.isfile(info_path):
        rep.add('FAIL', 'corpus', f'no dataset_info.json in {path}')
        return
    info = json.load(open(info_path))
    features = info.get('features') or {}
    rep.line(f'  {path}: columns {list(features)}')
    bv = features.get('batch_value')
    rep.line(f'  batch_value: {json.dumps(bv)}')
    state_path = os.path.join(path, 'state.json')
    state = json.load(open(state_path)) if os.path.isfile(state_path) else {}
    rep.line(f"  arrow files: {len(state.get('_data_files', []))}")
    if bv is None:
        rep.add('FAIL', 'corpus', 'no batch_value column: keep modes (REF/OWN/SWAP/MATCH) cannot run')
    else:
        rep.add('GO', 'corpus', f'batch_value present ({json.dumps(bv)[:80]})')


def arrow_files(corpus):
    state_path = os.path.join(corpus, 'state.json')
    if os.path.isfile(state_path):
        files = [os.path.join(corpus, f['filename']) for f in json.load(open(state_path)).get('_data_files', [])]
        if files:
            return files
    return sorted(glob.glob(os.path.join(corpus, '*.arrow')))


def _values_per_row(column):
    """One value per row of a <name>_value column (list or scalar); -1 for rows without exactly one value."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    if isinstance(column, pa.ChunkedArray):
        column = column.combine_chunks()
    if pa.types.is_list(column.type) or pa.types.is_large_list(column.type) or pa.types.is_fixed_size_list(column.type):
        lengths = np.asarray(pc.fill_null(pc.list_value_length(column), 0).to_numpy(zero_copy_only=False))
        flat = np.asarray(pc.fill_null(pc.list_flatten(column), -1).to_numpy(zero_copy_only=False)).astype(np.int64)
        out = np.full(len(lengths), -1, dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
        one = lengths == 1
        out[one] = flat[starts[one]]
        return out
    return np.asarray(pc.fill_null(column, -1).to_numpy(zero_copy_only=False)).astype(np.int64)


def scan_arrow_file(task):
    """Per section of the five skin datasets: rows and counts of each *_value column's values in one arrow file."""
    path, dataset_ids = task
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    t0 = time.time()
    with pa.memory_map(path, 'r') as source:
        try:
            table = pa.ipc.open_stream(source).read_all()
        except pa.ArrowInvalid:
            table = pa.ipc.open_file(source).read_all()
    ids = table.column('cell_id').combine_chunks()
    if pa.types.is_dictionary(ids.type):
        ids = ids.dictionary_decode()
    # TERRA's batch id rule (_batch_ids_from_cell_ids): '<a>_<b>_...' -> '<a>_<b>'; only the five skin datasets
    pattern = '^(?P<s>(?:' + '|'.join(dataset_ids) + ')_[^_]*)'
    sec = pc.struct_field(pc.extract_regex(ids, pattern=pattern), [0])
    mask = pc.is_valid(sec)
    n_match = int(pc.sum(mask).as_py() or 0)
    out = {'path': path, 'rows': table.num_rows, 'matched': n_match, 'values': {}, 'seconds': 0.0}
    if n_match:
        secs = np.asarray(sec.filter(mask).to_numpy(zero_copy_only=False)).astype(str)
        for column in [c for c in table.column_names if c.endswith('_value')]:
            vals = _values_per_row(table.column(column).filter(mask))
            per = out['values'].setdefault(column, {})
            for (s, v), c in Counter(zip(secs.tolist(), vals.tolist())).items():
                per.setdefault(s, Counter())[int(v)] += int(c)
    out['seconds'] = time.time() - t0
    return out


def check_rows(rep, args, ctx):
    rep.head('rows (critique issue 9): stored batch_value per section == spv_<section> - offset (corpus scan)')
    value_of = ctx.get('value_of')
    if value_of is None:
        rep.add('FAIL', 'rows', 'needs the dictionaries check')
        return
    files = arrow_files(ctx['corpus'])
    if not files:
        rep.add('FAIL', 'rows', f"no arrow files in {ctx['corpus']}")
        return
    import multiprocessing as mp
    t0 = time.time()
    tasks = [(f, DATASET_IDS) for f in files]
    merged, total, matched = defaultdict(lambda: defaultdict(Counter)), 0, 0
    if args.scan_workers > 1:
        pool = mp.get_context('spawn').Pool(args.scan_workers)
        results = pool.imap_unordered(scan_arrow_file, tasks, chunksize=4)
    else:
        pool, results = None, map(scan_arrow_file, tasks)
    try:
        for i, res in enumerate(results, 1):
            total += res['rows']
            matched += res['matched']
            for column, per in res['values'].items():
                for s, c in per.items():
                    merged[column][s].update(c)
            if i % max(1, len(files) // 10) == 0:
                rep.line(f'    {i}/{len(files)} files, {total:,} rows, {matched:,} of the 5 datasets '
                         f'({time.time() - t0:.0f} s)')
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    batch = merged.get('batch_value', {})
    rep.line(f'  scanned {len(files)} files, {total:,} rows in {time.time() - t0:.0f} s; {len(batch)} sections of '
             f'datasets {DATASET_IDS}')
    wanted = set(ctx['sets']['H1'] + ctx['sets']['H2'] + ctx['sets']['TOWN'] + ctx['sets']['REF_ALL']
                 + ctx['sets']['BORROW'])
    bad, absent, malformed = [], sorted(s for s in wanted if s not in batch), []
    for s, counts in sorted(batch.items(), key=lambda kv: section_key(kv[0]) if '_batch' in kv[0] else (0, 0)):
        expected = value_of(s)
        if -1 in counts:
            malformed.append(f'{s}: {counts[-1]} rows')
        if set(counts) - {-1} != {expected}:
            bad.append(f'{s}: stored {dict(counts.most_common(3))} expected {expected}')
    ctx['corpus_rows'] = {s: sum(c.values()) for s, c in batch.items()}
    # For the REF / MATCH rules: the sections whose every row stores its own dictionary value
    ctx['rows_ok'] = {s for s, counts in batch.items() if set(counts) == {value_of(s)}}
    found = ctx.get('silver_found') or {}
    diff = [f'{s}: corpus {ctx["corpus_rows"][s]} silver {len(found[s]["obs"])}' for s in sorted(wanted)
            if s in found and s in ctx['corpus_rows'] and ctx['corpus_rows'][s] != len(found[s]['obs'])]
    if diff:
        rep.line(f'  corpus rows != silver cells: {short(diff, 6)}')
    for column in ('assay_value', 'gene_panel_value'):
        per = merged.get(column, {})
        decode = {v - ctx['offset']: k[4:] for k, v in ctx['td'].items() if str(k).startswith('spv_')}
        summary = Counter()
        for s, c in per.items():
            if s in wanted:
                summary[tuple(sorted(decode.get(v, str(v)) for v in c))] += 1
        rep.line(f'  {column} of the testbed sections: {dict(summary)}')
    if malformed:
        rep.add('FAIL', 'rows', f'rows without exactly one batch_value: {short(malformed)}')
    if absent:
        rep.add('FAIL', 'rows', f'testbed sections without corpus rows: {short(absent)}')
    if bad:
        rep.add('FAIL', 'rows', f'{len(bad)} sections store another batch_value than their dictionary value: '
                + ' | '.join(bad[:6]))
    if not (malformed or absent or bad):
        rep.add('GO', 'rows', f'every row of the {len(batch)} skin sections stores its own dictionary value')


def check_seeds(rep, args, ctx):
    rep.head('seeds (P0-12): seed SD of the xhs1022 k-means NMI / ARI (runs.tsv)')
    import pandas as pd
    path = args.runs_tsv or os.path.join(args.artifact_folder_path, 'eval_xhs1022', 'runs.tsv')
    if not os.path.isfile(path):
        rep.add('WARN', 'seeds', f'no runs.tsv ({path}): run summarize_xhs1022_ablation.py first')
        return
    t = pd.read_csv(path, sep='\t')
    rep.line(f"  {path} ({time.strftime('%d %b %H:%M', time.localtime(os.path.getmtime(path)))}): {len(t)} lines, "
             f"{t['run_id'].nunique()} runs")
    t = t[t['scope'] == 'all']
    if 'clustering' in t:
        t = t[t['clustering'].fillna('kmeans') == 'kmeans']
    metrics = [m for m in ('NMI', 'ARI', 'NMI_kgrid', 'ARI_kgrid') if m in t]

    def pooled(frame, metric):
        num = den = 0.0
        for _, g in frame.groupby('variant'):
            v = pd.to_numeric(g[metric], errors='coerce').dropna()
            if len(v) >= 2:
                num += (len(v) - 1) * v.var(ddof=1)
                den += len(v) - 1
        return (math.sqrt(num / den) if den else float('nan')), int(den)
    corpus_rows = t[t['source'] == 'corpus'] if 'source' in t else t
    for label, frame in (('all variants', t), ('corpus rows', corpus_rows),
                         ('metatoken arms', t[t['variant'].isin(list(ARMS))])):
        parts = []
        for m in metrics:
            sd, df = pooled(frame, m)
            parts.append(f'{m} s_p {fmt(sd, 4)} (df {df}, 2.5 s_p {fmt(2.5 * sd, 4)})')
        rep.line(f'  {label}: ' + '; '.join(parts))
    arms = t[t['variant'].isin(list(ARMS))]
    for variant in ARMS:
        g = arms[arms['variant'] == variant].sort_values('replicate')
        rep.line(f'  {variant:<18} ' + ' | '.join(f"rep{int(r['replicate'])} NMI {fmt(r['NMI'])} ARI {fmt(r['ARI'])}"
                                                   for _, r in g.iterrows()))
    sd, df = pooled(t, 'NMI')
    have = {(v, int(r)) for v, r in zip(arms['variant'], arms['replicate'])}
    lacking = [f'{v} rep{r}' for v in ARMS for r in args.replicates if (v, int(r)) not in have]
    rep.add('GO' if not lacking else 'WARN', 'seeds',
            f'pooled seed SD of the xhs1022 NMI {fmt(sd, 4)} (df {df}); guard margin proxy 2.5 s_p = {fmt(2.5 * sd, 4)}'
            + (f'; not evaluated yet: {lacking}' if lacking else ''))


def check_cost(rep, args, ctx):
    rep.head('cost (P0-8): free space')
    for p in (args.artifact_folder_path, '/nfs/team361', DATA_DIRECTORY):
        if os.path.exists(p):
            u = shutil.disk_usage(p)
            rep.line(f'  {p}: {u.free / 1e12:.2f} TB free of {u.total / 1e12:.2f} TB')


def check_borrow(rep, args, ctx):
    """C0: the batch slots borrowed for the Cervilla sections (cervilla_sections.tsv, else spv_1022_batch38..49):
    distinct dictionary keys of held-out, unlabelled sections, outside the training subset, untrained in every token
    run (keep modes still remap them through the hook)."""
    rep.head('borrow (C0): the batch slots borrowed for the Cervilla sections')
    sets, value_of = ctx['sets'], ctx.get('value_of')
    if value_of is None:
        rep.add('FAIL', 'borrow', 'needs the dictionaries check')
        return
    slots = sets['CERVILLA_SLOTS']
    trained = ctx.get('trained') or {}
    token_runs = [n for n in trained if not n.startswith('no_metatk')]
    comp = ctx.get('comp')
    rows = {s: value_of(s) for s in slots}
    rep.line(f'  {len(slots)} slots: {short([f"{s}:{r}" for s, r in rows.items()], 12)}')
    problems = []
    missing = [s for s, r in rows.items() if r is None]
    if missing:
        problems.append(f'no dictionary key for {short(missing)}')
    duplicates = sorted(s for s, c in Counter(slots).items() if c > 1)
    if duplicates:
        problems.append(f'slots listed twice: {duplicates}')
    in_subset = [s for s in slots if comp is not None and s in comp.index]
    if in_subset:
        problems.append(f'training sections (in the subset): {short(in_subset)}')
    labelled = [s for s in slots if s in sets['H1'] or s in sets['H2'] or s in sets['TOWN']]
    if labelled:
        problems.append(f'testbed sections: {short(labelled)}')
    trained_in = {s: [n for n in token_runs if rows[s] is not None and rows[s] in trained[n]] for s in slots}
    trained_slots = {s: runs for s, runs in trained_in.items() if runs}
    rep.line(f'  trained in a token run: {sum(1 for v in trained_in.values() if v)} of {len(slots)} (must be 0) '
             f'over {len(token_runs)} token runs')
    if trained_slots:
        problems.append('trained: ' + ', '.join(f'{s} in {runs}' for s, runs in trained_slots.items()))
    if problems:
        rep.add('FAIL', 'borrow', '; '.join(problems))
    elif not token_runs:
        rep.add('WARN', 'borrow', 'the trained rows are unknown (tokens check not run)')
    else:
        rep.add('GO', 'borrow', f'{len(slots)} borrowed slots: held out, distinct, untrained in all {len(token_runs)} '
                                'token runs (keep modes still remap them through the hook)')


def read_match_candidates(path):
    """match_candidates.tsv (rule R1-f, Cervilla part): per (cervilla_platform, cervilla_tumour) and priority, the
    candidate corpus sections in order (candidate_sections, comma-separated section keys)."""
    out = defaultdict(list)
    for r in read_tsv(path):
        sections = [x.strip() for x in str(r.get('candidate_sections', '')).split(',') if x.strip()]
        out[(r['cervilla_platform'], r['cervilla_tumour'])].append((int(r['priority']), sections))
    return {k: sorted(v) for k, v in out.items()}


def check_proposals(rep, args, ctx):
    """The rules of registry.yaml applied to the facts of the other checks: the R1 proposal block."""
    import yaml
    rep.head('proposals: the R1 rules of registry.yaml applied to these facts (applied by the R1 commit)')
    sets, tables = ctx['sets'], ctx['tables']
    value_of = ctx.get('value_of')
    trained = ctx.get('trained') or {}
    token_runs = [n for n in trained if not n.startswith('no_metatk')]
    comp = ctx.get('comp')
    rows_ok = ctx.get('rows_ok')
    proposal, pending = OrderedDict(), []

    def trained_everywhere(section):
        return bool(token_runs) and value_of is not None and value_of(section) is not None and all(
            value_of(section) in trained[n] for n in token_runs)

    def value_ok(section):
        # batch_value_ok of the composition table; the rows check (which scans the five skin datasets) where it applies
        comp_ok = comp is not None and section in comp.index and str(
            comp.loc[section].get('batch_value_ok', 'true')).lower() == 'true'
        scanned = rows_ok is not None and section.split('_')[0] in DATASET_IDS
        return comp_ok and (not scanned or section in rows_ok)

    # R1-a: the H2 label
    counts = ctx.get('h2_counts')
    if counts is None:
        pending.append('R1-a: needs the labels check')
    else:
        chosen, detail = None, {}
        for key in ('niche_type', 'cell_type'):
            c5k, c256 = counts[key]
            ok = sorted(k for k in set(c5k) & set(c256) if c5k[k] >= H2_MIN_CELLS and c256[k] >= H2_MIN_CELLS)
            detail[key] = len(ok)
            if chosen is None and len(ok) >= H2_MIN_LABELS:
                chosen = key
        proposal['h2_label_key'] = chosen or 'UNTESTABLE'
        rep.line(f'  R1-a H2 label: labels with >= {H2_MIN_CELLS} cells on both panels {detail} (needs '
                 f'>= {H2_MIN_LABELS}) -> {proposal["h2_label_key"]}')
        if args.min_cells != H2_MIN_CELLS:
            rep.line(f'  (--min_cells {args.min_cells} changes the labels report only; R1-a uses the registered '
                     f'{H2_MIN_CELLS})')
    # R1-b: the town sections in label-based readouts
    coverage = ctx.get('label_coverage')
    if coverage is None:
        pending.append('R1-b: needs the labels check')
    else:
        town = {r['section']: r for r in tables['town_sections'] if int(r.get('embed_cap') or 0) > 0}
        labelled = [s for s in town if coverage.get(s, (0.0, 0))[0] >= TOWN_MIN_LABELLED]
        unlabelled = [s for s in town if s not in labelled]
        dropped_pairs = sorted(p for p, secs in sets['PAIRS'].items() if any(s in unlabelled for s in secs))
        cap_zero = [s for s in unlabelled if town[s].get('role') != 'pair']
        proposal['town_labelled_sections'] = labelled
        proposal['town_embed_cap_zero'] = cap_zero
        proposal['town_pairs_dropped'] = dropped_pairs
        rep.line(f'  R1-b town: {len(labelled)} of {len(town)} embedded sections have >= {TOWN_MIN_LABELLED:.0%} '
                 f'niche_type; embed_cap 0 for {short(cap_zero, 20) or "-"}; pairs with an unlabelled member '
                 f'{dropped_pairs or "-"}')
    # R1-e: the REF list
    refs = propose_refs(ctx)
    proposal['ref_list'] = refs['chosen']
    rep.line(f"  R1-e REF: order {sets['REF']}; index cells within {REF_RANGE} x the T-own primary median "
             f"({fmt(refs['median'], 0)}) -> {refs['chosen']}" + (f"; rejected {' | '.join(refs['rejected'])}"
                                                                   if refs['rejected'] else ''))
    if not refs['complete']:
        pending.append('R1-e: needs the tokens and rows checks')
    # R1-f, h2 part: 256 sections get the table's match_token_section (donor cycle), 5K sections REF_b
    h2_match, bad_targets = OrderedDict(), []
    for r in tables['h2_sections']:
        if int(r.get('embed_cap') or 0) <= 0 or not r.get('match_token_section'):
            continue
        target = r['match_token_section']
        if target in ('REF_a', 'REF_b', 'REF_c'):
            index = {'REF_a': 0, 'REF_b': 1, 'REF_c': 2}[target]
            target = refs['chosen'][index] if len(refs['chosen']) > index else f'{target} (no REF)'
        h2_match[r['section']] = target
        if not (trained_everywhere(target) and value_ok(target)):
            bad_targets.append(target)
    proposal['h2_match'] = h2_match
    rep.line(f'  R1-f h2 MATCH: {len(h2_match)} sections; targets {sorted(set(h2_match.values()))}'
             + (f'; NOT trained in every token run or batch_value not ok: {sorted(set(bad_targets))}'
                if bad_targets else ''))
    # R1-f, Cervilla part (after C5): per (platform, tumour) the first priority whose candidates pass, most index
    # cells first
    path = Path(args.match_candidates or Path(args.tables_dir) / 'match_candidates.tsv')
    cervilla_match = OrderedDict()
    if 'cervilla_sections' not in tables or not path.is_file():
        pending.append('R1-f Cervilla: needs cervilla_sections.tsv and match_candidates.tsv (after C5)')
    else:
        candidates = read_match_candidates(path)
        for r in tables['cervilla_sections']:
            key = (r['platform'], r['tumour'])
            pick = None
            for priority, sections in candidates.get(key, []):
                passing = [s for s in sections if trained_everywhere(s) and value_ok(s)]
                if passing:
                    pick = max(passing, key=lambda s: (int(comp.loc[s, 'n']) if comp is not None else 0,
                                                       -sections.index(s)))
                    break
            cervilla_match[r['section']] = pick or 'NONE PASSES'
        proposal['cervilla_match'] = cervilla_match
        rep.line(f'  R1-f Cervilla MATCH: {dict(cervilla_match)}')
    # P0-13: testbed sections holding overlaid acquisition regions (the regions check; R1 decides, no registered rule)
    regions = ctx.get('regions')
    if regions is None:
        pending.append('P0-13 regions: needs the regions check')
    else:
        proposal['regions_exclusions'] = OrderedDict((e['section'], e['action'])
                                                     for e in regions['proposed_exclusions'])
        proposal['regions_to_verify'] = OrderedDict()
        for e in regions.get('to_verify', []):  # plot first; a confirmed overlay takes its action_if_confirmed
            proposal['regions_to_verify'].setdefault(e['section'], []).append(e['kind'])
        rep.line(f"  P0-13 regions: exclusions proposed for {sorted(proposal['regions_exclusions']) or '-'}; to "
                 f"verify first (plot): {sorted(proposal['regions_to_verify']) or '-'}")
    # Facts that R1 records as they are
    proposal['composition_file_path'] = ctx.get('composition_path')
    proposal['terra_commit'] = ctx.get('terra_commit')
    proposal['sesoi_anchor'] = ('harmony' if ctx.get('harmonypy_version') else
                                'harmonypy missing: user decision U1 (install it, or register the centring anchor)')
    proposal['harmonypy_version'] = ctx.get('harmonypy_version')
    proposal['scib_metrics_version'] = ctx.get('scib_metrics_version')
    proposal['gpu_model'] = 'I-4 on the tiger head node (lshosts -gpu -w)'
    ctx['proposals'] = proposal
    rep.line('  R1 proposal block (registry.yaml r1; the farm check report sha256 is printed at the end):')
    for line in yaml.safe_dump({'r1': json.loads(json.dumps(proposal))}, sort_keys=False, width=200).splitlines():
        rep.line(f'    {line}')
    if proposal.get('h2_label_key') == 'UNTESTABLE':
        rep.add('WARN', 'proposals', 'R1-a: claim P is UNTESTABLE (too few shared H2 labels)')
    elif proposal.get('h2_label_key') == 'cell_type':
        rep.add('WARN', 'proposals', 'R1-a: the H2 label falls back to cell_type (registry label and quota label)')
    if len(refs['chosen']) < REF_K:
        rep.add('WARN', 'proposals', f"R1-e: only {len(refs['chosen'])} REF rows pass ({refs['chosen']})")
    if bad_targets:
        rep.add('WARN', 'proposals', f'R1-f: h2 MATCH targets not usable: {sorted(set(bad_targets))}')
    if pending:
        rep.add('WARN', 'proposals', 'pending: ' + ' | '.join(pending))
    if (not pending and len(refs['chosen']) >= REF_K and not bad_targets
            and proposal.get('h2_label_key') == 'niche_type'):
        rep.add('GO', 'proposals', f"R1 proposal: REF {refs['chosen']}, H2 label niche_type, "
                                   f"{len(proposal.get('town_labelled_sections', []))} labelled town sections")


# -------------------------------------------------------------------------------------------------------------- main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent
    default_tables = here / 'metatoken_testbeds' if (here / 'metatoken_testbeds').is_dir() else here
    p.add_argument('--artifact_folder_path', default=ARTIFACT_FOLDER,
                   help='The corpus0p1 campaign folder (manifest.tsv, campaign.env, runs/).')
    p.add_argument('--manifest', default='', help='default <artifact>/manifest.tsv')
    p.add_argument('--campaign_env', default='', help='default <artifact>/campaign.env')
    p.add_argument('--token_dictionary', default='', help="default campaign.env's TOKEN_DICTIONARY_FILE_PATH")
    p.add_argument('--eval_token_dictionary', default=EVAL_TOKEN_DICTIONARY,
                   help='The dictionary test_model_checkpoint.py hard-codes (the /nfs copy; I-3 compares it).')
    p.add_argument('--composition', default='', help='default from campaign.env SUBSET_SPLIT_FILE_PATH')
    p.add_argument('--corpus', default='', help="default the runs' data.tokenized_data_folder_path")
    p.add_argument('--silver_roots', nargs='+', default=list(SILVER_ROOTS),
                   help='Folders searched (recursively, links followed) for the silver h5ad files.')
    p.add_argument('--runs_tsv', default='', help='default <artifact>/eval_xhs1022/runs.tsv')
    p.add_argument('--tables_dir', default=str(default_tables),
                   help='The section tables and registry (default: metatoken_testbeds next to this script).')
    p.add_argument('--replicates', default='1,2,3', help='registered replicates (seed 1000 r)')
    p.add_argument('--epoch', type=int, default=299, help='The epoch of terra-latest.pth.tar every run must hold.')
    p.add_argument('--min_cells', type=int, default=100,
                   help='labels check: cells per label and panel for a shared H2 label in its report. The R1-a '
                        f'proposal always uses the registered {H2_MIN_CELLS} (H2_MIN_CELLS).')
    p.add_argument('--checks', default=','.join(c for c in ALL_CHECKS if c not in DEFAULT_SKIP),
                   help='Comma-separated checks to run (default: all; see the list above).')
    p.add_argument('--skip', default='', help='Comma-separated checks to leave out.')
    p.add_argument('--scan_workers', type=int, default=8, help='rows: processes scanning the arrow files.')
    p.add_argument('--no_import', action='store_true', help='packages: versions only, no imports')
    p.add_argument('--bronze_xhs1022', default='/nfs/team361/sb75/DATASETS/bronze/xhs1022-55b_1p/'
                                                'adata_psoriasis_validation_3d.h5ad',
                   help="slides: the bronze object's sample_id -> slide as a cross-check ('' to skip)")
    p.add_argument('--terra_src', default=TERRA_EVAL_SRC, help='terra (I-1): the src folder of the eval TERRA export')
    p.add_argument('--match_candidates', default='',
                   help='proposals (R1-f, Cervilla part): default <tables_dir>/match_candidates.tsv')
    p.add_argument('--report_json', default='',
                   help='Write every report line and the R1 proposals to this JSON file (its sha256 goes into r1).')
    args = p.parse_args(argv)
    args.replicates = [int(r) for r in args.replicates.split(',') if r.strip()]
    wanted = [c.strip() for c in args.checks.split(',') if c.strip()]
    unknown = [c for c in wanted + args.skip.split(',') if c and c not in ALL_CHECKS]
    if unknown:
        p.error(f'unknown checks {unknown}; choose from {ALL_CHECKS}')
    args.run = [c for c in ALL_CHECKS if c in wanted and c not in args.skip.split(',')]
    return args


def guarded(rep, name, function, *args):
    """Run one check; a crash is reported as FAIL and the other checks still run."""
    try:
        function(rep, *args)
    except Exception as error:
        import traceback
        traceback.print_exc()
        rep.add('FAIL', name, f'check crashed: {type(error).__name__}: {str(error)[:200]}')


def corpus_path(args, ctx, env):
    return args.corpus or next((r['tokenized'] for r in ctx.get('runs', []) if r.get('tokenized')), '') or (
        f"{env.get('DATA_DIRECTORY_PATH', DATA_DIRECTORY)}/gold/cell-graph-tokenizer/{CORPUS_COHORT}/"
        'hst_corpus_110m_32_None_None_None_None_None_shifted_log_knn_16_8704.dataset')


def write_report(args, rep, ctx):
    """--report_json: every report line, the R1 proposals and the facts they rest on (written atomically)."""
    report = {'format': REPORT_FORMAT, 'created': time.strftime('%Y-%m-%dT%H:%M:%S'), 'host': os.uname().nodename,
              'checks': args.run, 'tables_dir': str(args.tables_dir), 'items': rep.to_json(),
              'proposals': ctx.get('proposals'), 'terra_commit': ctx.get('terra_commit'),
              'corpus': ctx.get('corpus'), 'composition': ctx.get('composition_path'),
              'corpus_record': ctx.get('corpus_record'), 'regions': ctx.get('regions')}
    path = Path(args.report_json)
    tmp = path.with_name(f'.{path.name}.tmp-{os.getpid()}')
    tmp.write_text(json.dumps(report, indent=1, default=str) + '\n')
    os.replace(tmp, path)
    print(f'\nReport: {path} (sha256 {sha256(path)})', flush=True)


def main(argv=None):
    args = parse_args(argv)
    rep = Report()
    tables, sets, rows = load_tables(args.tables_dir)
    env = read_env(args.campaign_env or os.path.join(args.artifact_folder_path, 'campaign.env'))
    ctx = {'tables': tables, 'sets': sets, 'rows': rows, 'env': env}
    print(f"metatoken farm checks {time.strftime('%Y-%m-%d %H:%M')} on {os.uname().nodename}; checks {args.run}; "
          f"tables {args.tables_dir}")
    shown = ('TOKEN_DICTIONARY_FILE_PATH', 'SUBSET_SPLIT_FILE_PATH', 'CODE_VERSION')
    print('campaign.env: ' + (', '.join(f'{k}={v}' for k, v in env.items() if k in shown) or 'not found'))
    run = set(args.run)
    if 'packages' in run:
        guarded(rep, 'packages', check_packages, args, ctx)
    if 'terra' in run:
        guarded(rep, 'terra', check_terra, args, ctx)
    if {'runs', 'tokens', 'dictionaries', 'proposals'} & run or ({'corpus', 'rows'} & run and not args.corpus):
        guarded(rep, 'runs', check_runs, args, ctx)
    ctx['corpus'] = corpus_path(args, ctx, env)
    if {'dictionaries', 'tokens', 'rows', 'composition', 'proposals'} & run:
        guarded(rep, 'dictionaries', check_dictionaries, args, ctx)
    if {'composition', 'tokens', 'proposals'} & run:
        guarded(rep, 'composition', check_composition, args, ctx)
    if 'tokens' in run:
        guarded(rep, 'tokens', check_tokens, args, ctx)
        guarded(rep, 'borrow', check_borrow, args, ctx)
    if {'labels', 'slides', 'duplication', 'regions', 'rows', 'proposals'} & run:
        ctx['silver'] = Silver(args.silver_roots)  # an index of file names only
        rep.line(f"\nsilver index: {sum(len(v) for v in ctx['silver'].index.values())} files of "
                 f"{len(ctx['silver'].index)} sections in {args.silver_roots}")
    if 'labels' in run:
        guarded(rep, 'labels', check_labels, args, ctx)
    if 'slides' in run:
        guarded(rep, 'slides', check_slides, args, ctx)
    if 'duplication' in run:
        guarded(rep, 'duplication', check_duplication, args, ctx)
    if 'regions' in run:
        guarded(rep, 'regions', check_regions, args, ctx)
    if 'corpus' in run:
        guarded(rep, 'corpus', check_corpus, args, ctx)
    if 'rows' in run:
        guarded(rep, 'rows', check_rows, args, ctx)
    if 'seeds' in run:
        guarded(rep, 'seeds', check_seeds, args, ctx)
    if 'cost' in run:
        guarded(rep, 'cost', check_cost, args, ctx)
    if 'proposals' in run:
        guarded(rep, 'proposals', check_proposals, args, ctx)
    failed = rep.summary()
    if args.report_json:
        write_report(args, rep, ctx)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
