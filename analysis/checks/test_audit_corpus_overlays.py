"""
Tests of analysis/checks/audit_corpus_overlays.py (silver sections of the corpus whose cells come from two acquisitions
laid over each other in one frame) and its job script, on synthetic silver roots. Tissues are jittered lattices, so no
two cells of one tissue nearly coincide (as real centroids); an overlay lays a second, turned lattice over the first.

- 9001 (Xenium-like, root 1; a clean copy of its folder in root 2 must not be read; a link in root 1's cohort folder
  must not count twice): clean sections; two output folders overlaid (overlay by obs_names); two tissues overlaid
  without metadata (close_pairs, a geometry outlier); a small second tissue over a corner (close_pairs, a cluster); two
  outputs overlaid whose obs names carry no folder but whose cell ids repeat (overlay by the cell ids); duplicated rows
  (duplicated_rows); pixel coordinates (not_comparable); an interlocking anatomical column (key_not_corroborated); a
  uns batch that disagrees with the silver cell ids (the cell ids name the section, with a note)
- 9002 (CosMx-like, root 3): FOV-local coordinates (fov_local; test split) and global ones (clean)
- 9003: an unreadable file and a file without coordinates
- 9004 (only in the additional names file): a partial overlay by slide_id / section_id whose section close share stays
  below 0.01 while its mixed cells corroborate, beside an interlocking 'region' column; an interlocking column alone
- 9006 (in no names file, found through the split file); 9005 (listed, no folder); 9007 (split file only, no folder)
- hard-core test: 9008, one section of two overlaid tumours named by a 'Histology' column (no key token) beside a
  random 'cell_type' (overlay by Histology, although the one-section dataset sets its own close-pair baseline); 9009,
  three overlaid samples two of which share a Histology value (the third is the separate layer); 9010, a near-duplicate
  patch (cells segmented twice keep their cell_type: enriched, not separable); the overlay without metadata
  (9001_batch3) gets a random cell_type that must not be separable; 9011, a clean section whose 110 scattered
  artifact pairs always join two segmentation methods stays clean (below the 0.1 % floor the test does not run;
  without the floor the artifacts would name 'layers')
- X is deleted from every file: the audit never reads it

  local:  python -m pytest analysis/checks/test_audit_corpus_overlays.py -q
          (or, without pytest: python test_audit_corpus_overlays.py)
  farm:   /nfs/team361/sb75/.venvs/terra/bin/python -B test_audit_corpus_overlays.py
"""
import ast
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / 'audit_corpus_overlays.py'
LSF = HERE / 'audit_corpus_overlays.lsf'

spec = importlib.util.spec_from_file_location('audit_corpus_overlays', SCRIPT)
aco = importlib.util.module_from_spec(spec)
sys.modules['audit_corpus_overlays'] = aco  # the worker pool pickles audit_section by its module name
spec.loader.exec_module(aco)

_STATE = {}


# ---------------------------------------------------------------------------------------------- synthetic silver
def tissue(n, box, seed, jitter=0.25, angle=0.0):
    """n cell centroids on a lattice filling box [x0, x1, y0, y1], each moved by up to jitter x the lattice constant,
    turned by angle (radians) about the box centre."""
    rng = np.random.default_rng(seed)
    x0, x1, y0, y1 = box
    columns = max(1, int(np.ceil(np.sqrt(n * (x1 - x0) / (y1 - y0)))))
    rows = max(1, int(np.ceil(n / columns)))
    ax, ay = (x1 - x0) / columns, (y1 - y0) / rows
    i = np.arange(n)
    xy = np.column_stack([x0 + (i % columns + 0.5) * ax, y0 + (i // columns + 0.5) * ay])
    xy = xy + (rng.uniform(size=(n, 2)) - 0.5) * 2 * jitter * min(ax, ay)
    if angle:
        centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        xy = (xy - centre) @ turn.T + centre
    return xy


def xenium_id(i):
    return ''.join('abcdefghijklmnop'[(i >> (4 * k)) & 15] for k in range(7, -1, -1)) + '-1'


def write_section(path, xy, obs, dataset_id, batch, assay='xenium', uns_batch=None, spatial=True, extra_obsm=None):
    """A silver file as harmonize_batch writes it (obs cell_id <dataset_id>_batch<b>_<i>, obsm spatial float32, uns
    dataset_id / batch / assay / tissue), then X deleted."""
    import anndata as ad
    import h5py
    import pandas as pd
    import scipy.sparse as sp
    n = len(obs)
    obs = obs.copy()
    obs['cell_id'] = [f'{dataset_id}_batch{batch}_{i}' for i in range(n)]
    adata = ad.AnnData(X=sp.csr_matrix((n, 3), dtype=np.float32), obs=obs,
                       var=pd.DataFrame(index=['g1', 'g2', 'g3']))
    if spatial:
        adata.obsm['spatial'] = np.asarray(xy, dtype=np.float32)
    for key, value in (extra_obsm or {}).items():
        adata.obsm[key] = np.asarray(value, dtype=np.float32)
    adata.uns['dataset_id'] = str(dataset_id)
    adata.uns['batch'] = uns_batch or f'batch{batch}'
    adata.uns['assay'] = assay
    adata.uns['tissue'] = 'skin'
    path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(path)
    with h5py.File(path, 'a') as f:
        del f['X']


def plain_obs(n, prefix='cell'):
    import pandas as pd
    return pd.DataFrame(index=[f'{prefix}{i}' for i in range(n)])


def folder_names(ids, folder):
    return [f'{i}_output-XETG00100__0011111__{folder}__20250101__120000' for i in ids]


def build(root):
    """Three silver roots, names files and a split file under root; returns the paths."""
    import pandas as pd
    roots = [root / 'r1' / 'silver', root / 'r2' / 'silver', root / 'r3' / 'silver']
    for r in roots:
        r.mkdir(parents=True)
    a = roots[0] / 'xht9001-9b_1p'
    # 9001_batch0: clean, one output folder in the obs names
    xy = tissue(3000, (0, 550, 0, 550), 1)
    obs = pd.DataFrame(index=folder_names([xenium_id(i) for i in range(3000)], 'RegionA'))
    write_section(a / 'adata_batch0.h5ad', xy, obs, 9001, 0)
    # 9001_batch1: clean, an interlocking anatomical column
    xy = tissue(3000, (0, 550, 0, 550), 2)
    obs = plain_obs(3000)
    obs['region'] = pd.Categorical(np.where((xy[:, 0] // 50) % 2 == 0, 'dermis', 'epidermis'))
    write_section(a / 'adata_batch1.h5ad', xy, obs, 9001, 1)
    # 9001_batch2: two output folders overlaid
    xy = np.vstack([tissue(2500, (0, 500, 0, 500), 3), tissue(2000, (50, 450, 50, 450), 4, angle=0.5)])
    names = folder_names([xenium_id(i) for i in range(2500)], 'RegionA') + folder_names(
        [xenium_id(i) for i in range(2000)], 'RegionB')
    write_section(a / 'adata_batch2.h5ad', xy, pd.DataFrame(index=names), 9001, 2)
    # 9001_batch3: two tissues overlaid, no metadata
    xy = np.vstack([tissue(2500, (0, 500, 0, 500), 5), tissue(2000, (50, 450, 50, 450), 6, angle=0.5)])
    obs = plain_obs(4500)
    obs['cell_type'] = pd.Categorical(np.random.default_rng(50).choice(['T', 'B', 'KC', 'FB', 'EC', 'MC'], 4500))
    write_section(a / 'adata_batch3.h5ad', xy, obs, 9001, 3)
    # 9001_batch4: a small second tissue over one corner of a large section (below 1 % of the section's cells close)
    xy = np.vstack([tissue(20000, (0, 1414, 0, 1414), 7), tissue(300, (100, 270, 100, 270), 8, angle=0.4)])
    write_section(a / 'adata_batch4.h5ad', xy, plain_obs(20300), 9001, 4)
    # 9001_batch5: 100 duplicated rows (the position and cell id of an earlier row)
    base = tissue(3000, (0, 550, 0, 550), 9)
    pick = np.random.default_rng(10).choice(3000, 100, replace=False)
    xy = np.vstack([base, base[pick]])
    obs = plain_obs(3100)
    obs['original_cell_id'] = [xenium_id(i) for i in range(3000)] + [xenium_id(int(i)) for i in pick]
    write_section(a / 'adata_batch5.h5ad', xy, obs, 9001, 5)
    # 9001_batch6: two outputs overlaid, obs names '<cell id>_<sample>' without the folder; ids repeat
    xy = np.vstack([tissue(2500, (0, 500, 0, 500), 11), tissue(2000, (50, 450, 50, 450), 12, angle=0.5)])
    ids = [xenium_id(i) for i in range(2500)] + [xenium_id(i) for i in range(2000)]
    obs = pd.DataFrame(index=[f'{i}_SAMPLE6' for i in ids])
    obs['original_cell_id'] = ids
    obs['sample'] = pd.Categorical(['SAMPLE6'] * 4500)
    write_section(a / 'adata_batch6.h5ad', xy, obs, 9001, 6)
    # 9001_batch7: a clean section in pixels (4.7 x the unit of the others)
    write_section(a / 'adata_batch7.h5ad', 4.7 * tissue(3000, (0, 550, 0, 550), 13), plain_obs(3000), 9001, 7)
    # 9001_batch8: clean, its uns batch disagrees with its cell ids
    write_section(a / 'adata_batch8.h5ad', tissue(3000, (0, 550, 0, 550), 14), plain_obs(3000), 9001, 8,
                  uns_batch='batch80')
    # A clean copy of the folder in root 2 (not read: root 1 comes first) and a link in root 1's cohort folder
    write_section(roots[1] / 'xht9001-9b_1p' / 'adata_batch0.h5ad', tissue(3000, (0, 550, 0, 550), 15),
                  plain_obs(3000), 9001, 0)
    (roots[0] / 'hst_corpus_110m').mkdir()
    os.symlink('../xht9001-9b_1p', roots[0] / 'hst_corpus_110m' / 'xht9001-9b_1p')
    # 9002 (CosMx-like, root 3): 9 FOVs of 600 cells in 1000 x 1000 px
    c = roots[2] / 'chx9002-2b_1p'
    for batch, local in ((0, True), (1, False)):
        parts, rows = [], []
        for fov in range(9):
            lxy = tissue(600, (0, 1000, 0, 1000), 100 + 10 * batch + fov)
            gxy = lxy + np.array([1000.0 * (fov % 3), 1000.0 * (fov // 3)]) + 20000.0
            parts.append((lxy, gxy))
            rows += [(fov + 1, i + 1) for i in range(600)]
        lxy, gxy = np.vstack([p[0] for p in parts]), np.vstack([p[1] for p in parts])
        obs = pd.DataFrame(index=[f'{fov}_{cid}' for fov, cid in rows])
        obs['fov'] = [fov for fov, _ in rows]
        obs['cell_ID'] = [cid for _, cid in rows]
        obs['CenterX_local_px'], obs['CenterY_local_px'] = lxy[:, 0], lxy[:, 1]
        obs['CenterX_global_px'], obs['CenterY_global_px'] = gxy[:, 0], gxy[:, 1]
        write_section(c / f'adata_batch{batch}.h5ad', lxy if local else gxy, obs, 9002, batch, assay='cosmx')
    # 9003: an unreadable file, a file without coordinates
    z = roots[0] / 'xhz9003-2b_1p'
    z.mkdir()
    (z / 'adata_batch0.h5ad').write_bytes(b'not an h5ad file' * 100)
    write_section(z / 'adata_batch1.h5ad', None, plain_obs(500), 9003, 1, spatial=False)
    # 9004: a partial overlay by slide / section columns beside an interlocking 'region' column; the column alone
    d = roots[0] / 'xhd9004-3b_1p'
    xy = np.vstack([tissue(20000, (0, 1414, 0, 1414), 20), tissue(600, (200, 445, 200, 445), 21, angle=0.3)])
    obs = plain_obs(20600)
    obs['slide_id'] = pd.Categorical(['S1'] * 20000 + ['S2'] * 600)
    obs['section_id'] = pd.Categorical(['sec1'] * 20000 + ['sec2'] * 600)
    obs['slide_and_section_id'] = pd.Categorical(['S1_sec1'] * 20000 + ['S2_sec2'] * 600)
    obs['region'] = pd.Categorical(np.where((xy[:, 0] // 60) % 2 == 0, 'dermis', 'epidermis'))
    write_section(d / 'adata_batch0.h5ad', xy, obs, 9004, 0)
    xy = tissue(4000, (0, 630, 0, 630), 22)
    obs = plain_obs(4000)
    obs['slide_id'] = pd.Categorical(['S1'] * 4000)
    obs['region'] = pd.Categorical(np.where((xy[:, 0] // 50) % 2 == 0, 'dermis', 'epidermis'))
    write_section(d / 'adata_batch1.h5ad', xy, obs, 9004, 1)
    write_section(d / 'adata_batch2.h5ad', tissue(3000, (0, 550, 0, 550), 23), plain_obs(3000), 9004, 2)
    # 9006: in no names file, held out in the split file (root 2)
    write_section(roots[1] / 'xhq9006-1b_1p' / 'adata_batch0.h5ad', tissue(2000, (0, 450, 0, 450), 24),
                  plain_obs(2000), 9006, 0)
    # 9008: two tumours overlaid in one single-section dataset, named by Histology only (+ a random cell_type)
    xy = np.vstack([tissue(3000, (0, 550, 0, 550), 30), tissue(2400, (40, 520, 30, 500), 31, angle=0.4)])
    obs = plain_obs(5400)
    obs['Histology'] = pd.Categorical(['Adenocarcinoma'] * 3000 + ['Squamous cell carcinoma'] * 2400)
    obs['cell_type'] = pd.Categorical(np.random.default_rng(32).choice(['T', 'B', 'tumour', 'FB', 'EC'], 5400))
    write_section(roots[0] / 'xhh9008-1b_1p' / 'adata_batch0.h5ad', xy, obs, 9008, 0)
    # 9009: three samples overlaid, two of them labelled alike (the third is the separate layer)
    xy = np.vstack([tissue(6000, (0, 775, 0, 775), 33), tissue(6000, (20, 795, 10, 785), 34, angle=0.5),
                    tissue(5000, (40, 747, 40, 747), 35, angle=1.1)])
    obs = plain_obs(17000)
    obs['Histology'] = pd.Categorical(['Squamous'] * 12000 + ['Adenocarcinoma'] * 5000)
    write_section(roots[0] / 'xhh9009-1b_1p' / 'adata_batch0.h5ad', xy, obs, 9009, 0)
    # 9010: a clean section; a section with 250 cells segmented twice (0.3 apart, same cell_type)
    d = roots[0] / 'xhm9010-2b_1p'
    types = np.random.default_rng(36).choice(['T', 'B', 'KC', 'FB', 'EC', 'MC'], 20000)
    obs = plain_obs(20000)
    obs['cell_type'] = pd.Categorical(types)
    write_section(d / 'adata_batch0.h5ad', tissue(20000, (0, 1414, 0, 1414), 37), obs, 9010, 0)
    base = tissue(20000, (0, 1414, 0, 1414), 38)
    twice = np.flatnonzero((base[:, 0] < 300) & (base[:, 1] < 300))[:250]
    xy = np.vstack([base, base[twice] + np.array([0.3, 0.0])])
    obs = plain_obs(20000 + len(twice))
    obs['cell_type'] = pd.Categorical(np.concatenate([types, types[twice]]))
    write_section(d / 'adata_batch1.h5ad', xy, obs, 9010, 1)
    # 9011: a clean section whose 110 scattered artifact pairs (0.09 % of the cells close, below the 0.1 % floor)
    # always join two segmentation methods: the test does not run, so no overlay (the 47_batch0 case)
    base = tissue(250000, (0, 5000, 0, 5000), 39)
    method = np.random.default_rng(40).choice(['boundary stain', 'interior stain', 'nucleus expansion'], 250000)
    pick = np.sort(np.random.default_rng(41).choice(np.flatnonzero(method == 'boundary stain'), 110, replace=False))
    xy = np.vstack([base, base[pick] + np.array([0.4, 0.0])])
    obs = plain_obs(250110)
    obs['segmentation_method'] = pd.Categorical(np.concatenate([method, ['nucleus expansion'] * 110]))
    write_section(roots[0] / 'xhb9011-1b_1p' / 'adata_batch0.h5ad', xy, obs, 9011, 0)
    names = root / 'names.txt'
    names.write_text('xht9001-9b_1p\nchx9002-2b_1p\nxhz9003-2b_1p\nxhm9005-1b_1p\nxhh9008-1b_1p\nxhh9009-1b_1p\n'
                     'xhm9010-2b_1p\nxhb9011-1b_1p\n')
    additional = root / 'names_additional.txt'
    additional.write_text('hst_corpus_90m\nxhd9004-3b_1p\n')
    split = root / 'split.txt'
    split.write_text("val_batch_ids: [\n    '9001_batch1',\n    ]\ntest_batch_ids: [\n    '9002_batch0',\n"
                     "    '9001_batch99',\n    '9006_batch0',\n    '9007_batch0'\n    ]\n")
    return roots, [names, additional], split


def setup_run(workers=2):
    """Build the synthetic roots once and run the audit (cached per worker count)."""
    if 'root' not in _STATE:
        _STATE['root'] = Path(tempfile.mkdtemp(prefix='audit_overlays_'))
        _STATE['inputs'] = build(_STATE['root'])
    if workers not in _STATE:
        roots, names, split = _STATE['inputs']
        out = _STATE['root'] / f'out_w{workers}' / 'audit'
        argv = ['--silver_roots'] + [str(r) for r in roots] + ['--dataset_names'] + [str(n) for n in names] + [
            '--split_file', str(split), '--out_prefix', str(out), '--workers', str(workers)]
        assert aco.main(argv) == 0
        summary = json.loads(Path(f'{out}_summary.json').read_text())
        import csv
        with open(f'{out}_sections.tsv', newline='') as fh:
            rows = {r['section']: r for r in csv.DictReader(fh, delimiter='\t')}
        _STATE[workers] = (summary, rows)
    return _STATE[workers]


def teardown_module(module=None):
    if 'root' in _STATE:
        shutil.rmtree(_STATE['root'], ignore_errors=True)


# --------------------------------------------------------------------------------------------------------- tests
def test_key_kind():
    acquisition = ['Xenium slide number', 'Xenium region number2', 'xenium_id', 'slide_id', 'slideID', 'section_id',
                   'slide_and_section_id', 'sample', 'sample_id', 'library_id', 'Run_Tissue_name', 'tma_core', 'batch',
                   'region', 'patient', 'donor_id', 'ROI']
    fov = ['fov', 'FOV', 'fov_id', 'FOV_name', 'field_of_view', 'tile', 'tile_id']
    none = ['CenterX_local_px', 'CenterY_global_px', 'x_FOV_px', 'fov_x', 'score', 'niche_type', 'region_type',
            'cell_type', 'cell_id', 'original_cell_id', 'filter_pass', 'transcript_counts', 'cell_area', 'Annotation',
            'x_slide_mm', 'leiden']
    assert [c for c in acquisition if aco.key_kind(c) != 'acquisition'] == []
    assert [c for c in fov if aco.key_kind(c) != 'fov'] == []
    assert [c for c in none if aco.key_kind(c) is not None] == []


def test_names_and_split(tmp_path):
    names = tmp_path / 'a.txt'
    names.write_text('xhs1000-39b_1p\n\nchl59-8b_1p\nxhs1000-39b_1p\n')
    extra = tmp_path / 'b.txt'
    extra.write_text('hst_corpus_90m\nxhs1022-1-55b_1p\n')
    listed, cohorts = aco.read_names([names, extra])
    assert listed == ['xhs1000-39b_1p', 'chl59-8b_1p', 'xhs1022-1-55b_1p'] and cohorts == ['hst_corpus_90m']
    assert [aco.folder_dataset_id(n) for n in ('xhb1002-AT3-1b_1p', 'chl59-8b_1p', 'mhl63-10b_1p', 'xhs1022-1-55b_1p',
                                               'shp75-4b_1p')] == ['1002', '59', '63', '1022', '75']
    split = tmp_path / 's.txt'
    split.write_text("val_batch_ids: [\n '49_batch0',\n '1000_batch11'\n]\ntest_batch_ids: ['1009_batch8']\n")
    assert dict(aco.read_split(split)) == {'49_batch0': 'validation', '1000_batch11': 'validation',
                                           '1009_batch8': 'test'}
    # The repository's own split file is the TERRA-96M one (heldout_batch_ids.py)
    sys.path.insert(0, str(aco.REPO / 'analysis' / 'data_preparation'))
    import heldout_batch_ids as h
    real = aco.read_split(aco.DEFAULT_SPLIT)
    assert {s for s, v in real.items() if v == 'validation'} == set(h.VAL_BATCH_IDS)
    assert {s for s, v in real.items() if v == 'test'} == set(h.TEST_BATCH_IDS)


def test_affine_match_and_frames():
    import pandas as pd
    rng = np.random.default_rng(0)
    g = rng.uniform(0, 5000, size=(500, 2))
    assert aco.affine_match(g * 0.12 + 7, g) is True
    local = g % 1000
    assert aco.affine_match(local, g) is False
    obs = pd.DataFrame({'CenterX_local_px': local[:, 0], 'CenterY_local_px': local[:, 1],
                        'CenterX_global_px': g[:, 0], 'CenterY_global_px': g[:, 1]})
    assert aco.coordinate_frame(obs, local, None)[0] == 'local'
    assert aco.coordinate_frame(obs, g, None)[0] == 'global'
    assert aco.coordinate_frame(obs, g + rng.normal(0, 50, size=g.shape), None)[0] == 'neither'
    assert aco.coordinate_frame(pd.DataFrame(index=range(500)), local, g)[0] == 'neither'
    assert aco.coordinate_frame(pd.DataFrame(index=range(500)), local, None) == (None, {})


def test_verdicts():
    summary, rows = setup_run(workers=2)
    verdict = {s: r['verdict'] for s, r in rows.items()}
    expected = {'9001_batch0': 'clean', '9001_batch1': 'key_not_corroborated', '9001_batch2': 'overlay',
                '9001_batch3': 'close_pairs', '9001_batch4': 'close_pairs', '9001_batch5': 'duplicated_rows',
                '9001_batch6': 'overlay', '9001_batch7': 'not_comparable', '9001_batch8': 'clean',
                '9002_batch0': 'fov_local', '9002_batch1': 'clean', '9003_batch0': 'unreadable',
                '9003_batch1': 'no_coordinates', '9004_batch0': 'overlay', '9004_batch1': 'key_not_corroborated',
                '9004_batch2': 'clean', '9006_batch0': 'clean', '9008_batch0': 'overlay', '9009_batch0': 'overlay',
                '9010_batch0': 'clean', '9010_batch1': 'close_pairs', '9011_batch0': 'clean'}
    assert verdict == expected, {s: (verdict.get(s), v) for s, v in expected.items() if verdict.get(s) != v}
    flagged = {e['section'] for e in summary['flagged']}
    assert flagged == {'9001_batch2', '9001_batch3', '9001_batch4', '9001_batch6', '9002_batch0', '9004_batch0',
                       '9008_batch0', '9009_batch0', '9010_batch1'}


def test_deciding_evidence():
    summary, rows = setup_run(workers=2)
    r = rows['9001_batch2']
    assert r['key'] == 'obs_names' and r['corroboration'] == aco.mfc.REGION_CORROBORATE
    assert 'XETG00100:0011111:RegionA:2500' in r['key_regions'] and 'RegionB:2000' in r['key_regions']
    assert float(r['core_overlap']) > 0.9 and float(r['foreign_mean']) >= 0.01
    assert rows['9001_batch6']['key'] == 'cell ids'
    # 1009_batch8 pattern: the section's close share stays below 0.01, its mixed cells corroborate; the skin column key
    # decides, not the interlocking 'region' column
    r = rows['9004_batch0']
    assert float(r['close_share']) < 0.01 and r['geometry_outlier'] == 'false'
    assert r['key'] in ('slide_and_section_id', 'slide_id+section_id', 'slide_id'), r['key']
    assert float(r['mixed_close_share']) >= 0.01
    # geometry alone: a whole-section outlier and a cluster in one corner
    assert rows['9001_batch3']['geometry_outlier'] == 'true' and rows['9001_batch3']['key'] == ''
    r = rows['9001_batch4']
    assert r['geometry_outlier'] == 'false' and r['cluster_found'] == 'true' and float(r['close_share']) < 0.01
    assert 100 <= float(r['cluster_x']) <= 270 and 100 <= float(r['cluster_y']) <= 270
    # CosMx: FOV-local stacked FOV boxes and the local columns; the global section is tiled
    r = rows['9002_batch0']
    assert r['fov_key'] == 'fov' and r['fovs'] == '9' and float(r['fov_stacking']) > 5 and r['frame'] == 'local'
    r = rows['9002_batch1']
    assert r['fovs'] == '9' and float(r['fov_stacking']) < 1.5 and r['frame'] == 'global'
    # duplicated rows, pixel units, the section-id note
    r = rows['9001_batch5']
    assert r['duplicated_rows'] == '100' and r['cells'] == '3100' and r['cells_distinct'] == '3000'
    assert rows['9001_batch7']['comparable'] == 'false' and float(rows['9001_batch7']['spacing_rel']) > 3
    assert 'section ids disagree' in rows['9001_batch8']['notes'] and 'uns 9001_batch80' in rows['9001_batch8']['notes']
    # Clean sections have no close pairs
    for s in ('9001_batch0', '9001_batch8', '9004_batch2', '9006_batch0'):
        assert float(rows[s]['close_share']) == 0.0, s
    entry = {e['section']: e for e in summary['flagged']}['9004_batch0']
    assert entry['split'] == 'train' and entry['cells'] == 20600 and entry['findings'][0]['kind'] == 'overlay'
    assert 'slide' in entry['findings'][0]['text']


def test_inputs_split_and_totals():
    summary, rows = setup_run(workers=2)
    assert rows['9001_batch1']['split'] == 'validation' and rows['9002_batch0']['split'] == 'test'
    assert rows['9002_batch0']['held_out'] == 'true' and rows['9001_batch2']['split'] == 'train'
    assert rows['9006_batch0']['split'] == 'test'
    inputs = summary['inputs']
    assert inputs['names_without_folder'] == ['xhm9005-1b_1p']
    assert inputs['split_datasets_without_folder'] == ['9007']
    assert inputs['cohort_references_skipped'] == ['hst_corpus_90m']
    audited = {x['folder']: x for x in inputs['folders_audited']}
    assert audited['xht9001-9b_1p']['root'].endswith('r1/silver') and audited['xht9001-9b_1p']['files'] == 9
    assert audited['xht9001-9b_1p']['also_in'][0].endswith('r2/silver')
    assert audited['xhq9006-1b_1p']['origin'] == 'split file'
    assert audited['chx9002-2b_1p']['root'].endswith('r3/silver')
    assert set(summary['split_sections_not_found']) == {'9001_batch99', '9007_batch0'}
    assert summary['repeated_section_ids'] == [] and len(rows) == 22
    t = summary['totals']
    assert t['flagged_sections'] == 9 and t['flagged_train_sections'] == 8
    flagged_train = sum(int(rows[s]['cells']) for s in ('9001_batch2', '9001_batch3', '9001_batch4', '9001_batch6',
                                                        '9004_batch0', '9008_batch0', '9009_batch0', '9010_batch1'))
    assert t['flagged_train_cells'] == flagged_train
    d = summary['datasets']['9001']
    assert d['geometry_outliers'] == ['9001_batch2', '9001_batch3', '9001_batch6'] and d['clusters'] == ['9001_batch4']
    assert d['not_comparable'] == ['9001_batch7'] and d['close_share_median'] < 0.005 and not d['dataset_wide']
    assert 5 < d['spacing'] < 12
    assert summary['datasets']['9002']['fov_local'] == ['9002_batch0']
    assert {u['section'] for u in summary['unauditable']} == {'9003_batch0', '9003_batch1'}
    assert summary['provenance']['helpers'].endswith('metatoken_farm_checks.py')


def test_hardcore_statistic():
    rng = np.random.default_rng(0)
    n = 4000
    close = np.ones(n, dtype=bool)
    # two overlaid samples: every close partner comes from the other sample
    codes = np.r_[np.zeros(2000, dtype=np.int64), np.ones(2000, dtype=np.int64)]
    nn = np.r_[rng.integers(2000, 4000, 2000), rng.integers(0, 2000, 2000)]
    r = aco.hardcore_test(codes, ['A', 'B'], nn, close)
    assert r['separable'] and r['same'] == 0 and r['depletion'] == 0.0 and r['cover'] == 1.0
    assert [v[0] for v in r['separate']] == ['A', 'B']
    # an annotation independent of the partner's: depletion near 1, not separable
    codes = rng.integers(0, 5, n)
    r = aco.hardcore_test(codes, list('abcde'), rng.integers(0, n, n), close)
    assert not r['separable'] and 0.8 < r['depletion'] < 1.2
    # a cell segmented twice keeps its annotation: enriched, not separable
    nn = np.arange(n) ^ 1
    codes = np.repeat(rng.integers(0, 5, n // 2), 2)
    r = aco.hardcore_test(codes, list('abcde'), nn, close)
    assert not r['separable'] and r['depletion'] > 3
    # one value laid over two others that share a label: adeno pairs only with squamous, squamous with either
    codes = np.r_[np.zeros(1000, dtype=np.int64), np.ones(3000, dtype=np.int64)]
    nn = np.r_[rng.integers(1000, 4000, 1000),
               np.where(rng.random(3000) < 0.5, rng.integers(0, 1000, 3000), rng.integers(1000, 4000, 3000))]
    r = aco.hardcore_test(codes, ['adeno', 'squamous'], nn, close)
    assert r['separable'] and [v[0] for v in r['separate']] == ['adeno'] and 0.2 < r['depletion'] < 0.9
    # too few close pairs, values missing on one side
    assert aco.hardcore_test(codes, ['a', 'b'], nn, np.arange(n) < 10) is None
    codes[::2] = -1
    r = aco.hardcore_test(codes, ['a', 'b'], np.arange(n) ^ 1, close)
    assert r is None


def test_hardcore_verdicts():
    summary, rows = setup_run(workers=2)
    # 1005 pattern: a one-section dataset (it sets its own close-pair baseline) named by Histology only
    r = rows['9008_batch0']
    assert r['key'] == 'Histology' and r['hardcore_key'] == 'Histology' and 'hard-core test' in r['corroborated_by']
    assert float(r['hardcore_depletion']) < 0.1 and r['geometry_outlier'] == 'false'
    assert 'Adenocarcinoma' in r['hardcore_separate'] and 'cell_type' not in r['hardcore_key']
    # 1004 pattern: two of three samples share a value; the third is the separate layer
    r = rows['9009_batch0']
    assert r['key'] == 'Histology' and r['hardcore_separate'].startswith('Adenocarcinoma:')
    # annotations of overlaid tissue and duplicated cells are no layers
    for s in ('9001_batch3', '9010_batch1'):
        assert rows[s]['hardcore_key'] == '' and int(rows[s]['hardcore_tested']) >= 1, s
    # artifact pairs at the baseline rate: not tested (the 47_batch0 case), whatever their pattern
    r = rows['9011_batch0']
    assert r['verdict'] == 'clean' and r['hardcore_tested'] == '0' and int(r['close_cells_own']) == 220
    entry = {e['section']: e for e in summary['flagged']}['9008_batch0']
    assert list(entry['hardcore']) == ['Histology'] and entry['hardcore']['Histology']['separable']
    assert 'hard-core test' in entry['findings'][0]['text']
    assert 'hardcore' in summary['rules']


def test_hardcore_floor():
    setup_run(workers=2)
    roots = _STATE['inputs'][0]
    task = OrderedDict([('path', str(roots[0] / 'xhb9011-1b_1p' / 'adata_batch0.h5ad')), ('folder', 'xhb9011-1b_1p'),
                        ('dataset_id', '9011'), ('root', str(roots[0]))])
    assert aco.audit_section(task)['hardcore_tested'] == 0
    floor = aco.HARDCORE_MIN_SHARE
    try:  # without the floor the cross-method artifact pairs pass the test: the floor is what keeps 9011 clean
        aco.HARDCORE_MIN_SHARE = 0.0
        result = aco.audit_section(task)['hardcore']['segmentation_method']
        assert result['separable'] and result['same'] == 0 and result['close_pairs'] == 220
    finally:
        aco.HARDCORE_MIN_SHARE = floor


def test_sequential_run_agrees():
    _, parallel = setup_run(workers=2)
    _, sequential = setup_run(workers=1)
    columns = ('verdict', 'close_share', 'close_cells', 'key', 'foreign_mean', 'cluster_found', 'fov_stacking', 'split')
    assert {s: [r[c] for c in columns] for s, r in sequential.items()} == {
        s: [r[c] for c in columns] for s, r in parallel.items()}


def test_dataset_filter(tmp_path):
    setup_run(workers=2)
    roots, names, split = _STATE['inputs']
    out = tmp_path / 'one'
    argv = ['--silver_roots'] + [str(r) for r in roots] + ['--dataset_names'] + [str(n) for n in names] + [
        '--split_file', str(split), '--out_prefix', str(out), '--workers', '1', '--datasets', '9002,xhd9004-3b_1p']
    assert aco.main(argv) == 0
    summary = json.loads(Path(f'{out}_summary.json').read_text())
    assert sorted(summary['datasets']) == ['9002', '9004']
    assert summary['split_sections_not_found'] == []


def test_lsf():
    text = LSF.read_text()
    for needle in ('#BSUB -G team361', '#BSUB -q normal', '#BSUB -n 8', 'span[hosts=1]', '-B audit_corpus_overlays.py',
                   '--out_prefix', '--workers', '/nfs/team361/sb75/.venvs/terra', 'OMP_NUM_THREADS=1',
                   '../../logs/checks/audit_corpus_overlays/'):
        assert needle in text, needle
    if shutil.which('bash'):
        subprocess.run(['bash', '-n', str(LSF)], check=True)


def test_python310_grammar():
    for path in (SCRIPT, Path(__file__)):
        ast.parse(path.read_text(), filename=str(path), feature_version=(3, 10))


if __name__ == '__main__':
    import inspect
    failed = 0
    tests = [(name, fn) for name, fn in globals().items() if name.startswith('test_') and callable(fn)]
    try:
        for name, fn in tests:
            try:
                if 'tmp_path' in inspect.signature(fn).parameters:
                    with tempfile.TemporaryDirectory() as tmp:
                        fn(Path(tmp))
                else:
                    fn()
                print(f'PASS {name}', flush=True)
            except Exception as error:
                failed += 1
                import traceback
                traceback.print_exc()
                print(f'FAIL {name}: {type(error).__name__}: {error}', flush=True)
    finally:
        teardown_module()
    print(f'{len(tests) - failed} passed, {failed} failed', flush=True)
    sys.exit(1 if failed else 0)
