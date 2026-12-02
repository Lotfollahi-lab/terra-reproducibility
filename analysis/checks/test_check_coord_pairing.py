"""
Tests of analysis/checks/check_coord_pairing.py (are a corpus's neighbour
coordinates paired with their gene segments?) and its job script, on
synthetic sections tokenized the ways the tokenizers did:

- padded 11 x 256 rows, coordinates in ascending cell-index order (before
  TERRA 272c455), one per token (2025 parts) or one per segment (after
  fix_dataset): INDEX ORDER, and the silver test finds the index order;
- the same rows with coordinates in distance order (272c455 and later, or
  the Sept 2025 radius sort): ALIGNED;
- the nearest neighbour's genes dropped and the last segment empty, the
  coordinates in distance order (ecddc34): SHIFTED BY ONE SEGMENT;
- compact rows of 16 neighbours (segment_lengths; the first 256 genes of the
  first 11 segments are read): ALIGNED;
- provenance (data files of state.json and on disk), the --prefix
  selection, SHARDS: input, and the .lsf.

  local:   python -m pytest analysis/checks/test_check_coord_pairing.py -q
"""

import ast
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

datasets = pytest.importorskip('datasets')
ad = pytest.importorskip('anndata')
pytest.importorskip('sklearn')

REPO = Path(__file__).resolve().parents[2]
CHECKS = REPO / 'analysis' / 'checks'
SCRIPT = CHECKS / 'check_coord_pairing.py'
LSF = CHECKS / 'check_coord_pairing.lsf'

spec = importlib.util.spec_from_file_location('check_coord_pairing', SCRIPT)
ccp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ccp)


def _section(batch, n=90, seed=0):
    """Cell ids, silver positions, each cell's ranked genes (distinct sets)
    and its 16 nearest neighbours (distance order, ties by index)."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, 100, size=(n, 2))
    ids = np.array([f'49_batch{batch}_c{i:03d}' for i in range(n)])
    genes = [rng.choice(np.arange(10, 3000), size=int(rng.integers(5, 40)),
                        replace=False) for _ in range(n)]
    d = np.hypot(*(pos[:, None, :] - pos[None, :, :]).transpose(2, 0, 1))
    np.fill_diagonal(d, np.inf)
    nbrs = np.array([np.lexsort((np.arange(n), d[i]))[:16] for i in range(n)])
    return ids, pos, genes, nbrs


def _padded(section, coords, per_token=False, shift=False, seg_len=256):
    """Rows of the padded 2025 layout (11 segments of seg_len entries; a
    cell's genes beyond seg_len are cut, as the tokenizer cuts them)."""
    ids, pos, genes, nbrs = section
    rows = {'cell_id': [], 'gene_tokens': [], 'rel_x_coord': [],
            'rel_y_coord': []}
    for i in range(len(ids)):
        nb = nbrs[i][:10]
        segs = [genes[i]] + [genes[k] for k in (nb[1:] if shift else nb)]
        tokens = np.zeros(11 * seg_len, dtype=np.int64)
        for s, g in enumerate(segs):
            g = g[:seg_len]
            tokens[s * seg_len:s * seg_len + len(g)] = g
        if coords == 'index':
            nb = np.sort(nb)
        off = np.vstack([[0.0, 0.0], pos[nb] - pos[i]])
        x, y = off[:, 0], off[:, 1]
        if per_token:
            x, y = np.repeat(x, seg_len), np.repeat(y, seg_len)
        rows['cell_id'].append(ids[i])
        rows['gene_tokens'].append(tokens.tolist())
        rows['rel_x_coord'].append(x.tolist())
        rows['rel_y_coord'].append(y.tolist())
    return rows


def _compact(section):
    """Rows of the compact layout: 16 neighbours, stored entries only."""
    ids, pos, genes, nbrs = section
    rows = {'cell_id': [], 'gene_tokens': [], 'segment_lengths': [],
            'model_input_size': [], 'rel_x_coord': [], 'rel_y_coord': []}
    for i in range(len(ids)):
        segs = [genes[i]] + [genes[k] for k in nbrs[i]]
        off = np.vstack([[0.0, 0.0], pos[nbrs[i]] - pos[i]]).astype(np.float32)
        rows['cell_id'].append(ids[i])
        rows['gene_tokens'].append(np.concatenate(segs).tolist())
        rows['segment_lengths'].append([len(g) for g in segs])
        rows['model_input_size'].append(17 * 512)
        rows['rel_x_coord'].append(off[:, 0].tolist())
        rows['rel_y_coord'].append(off[:, 1].tolist())
    return rows


def _save(path, *row_sets):
    """The rows in a shuffled order (a section's rows are not contiguous,
    as in a corpus)."""
    rows = {k: sum((r[k] for r in row_sets), []) for k in row_sets[0]}
    order = np.random.default_rng(11).permutation(len(rows['cell_id']))
    rows = {k: [v[i] for i in order] for k, v in rows.items()}
    datasets.Dataset.from_dict(rows).save_to_disk(str(path))
    return str(path)


def _silver(folder, section):
    ids, pos, _, _ = section
    folder.mkdir(parents=True)
    adata = ad.AnnData(obs={'cell_id': ids}, obsm={'spatial': pos})
    adata.obs_names = [str(i) for i in range(len(ids))]
    adata.write_h5ad(folder / 'section.h5ad')


@pytest.fixture(scope='module')
def corpora(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('corpora')
    sec, other = _section(0), _section(1, n=40, seed=1)
    out = {
        'index_per_token': _save(tmp / 'index_per_token',
                                 _padded(sec, 'index', per_token=True),
                                 _padded(other, 'distance')),
        'index': _save(tmp / 'index', _padded(sec, 'index')),
        'distance': _save(tmp / 'distance', _padded(sec, 'distance')),
        'shifted': _save(tmp / 'shifted',
                         _padded(sec, 'distance', shift=True)),
        'compact': _save(tmp / 'compact', _compact(sec)),
        # 11 segments of 8 entries (a toy layout): shorter segments
        'index_8': _save(tmp / 'index_8', _padded(sec, 'index', seg_len=8)),
        'distance_8': _save(tmp / 'distance_8',
                            _padded(sec, 'distance', per_token=True,
                                    seg_len=8)),
    }
    _silver(tmp / 'silver', sec)
    return tmp, out


def _run(capsys, *argv):
    assert ccp.main(list(argv)) == 0
    return capsys.readouterr().out


def _verdict(out):
    return next(line for line in out.splitlines()
                if line.startswith('VERDICT: '))


def _files(folder):
    return sorted((p.name, p.stat().st_mtime_ns) for p in Path(folder).iterdir())


def test_index_order(corpora, capsys):
    tmp, c = corpora
    before = _files(c['index_per_token'])
    out = _run(capsys, '--corpus', c['index_per_token'], '--silver_dir',
               str(tmp / 'silver'))
    assert _files(c['index_per_token']) == before   # nothing written there
    assert _verdict(out).startswith('VERDICT: INDEX ORDER')
    assert "rows with cell_id prefix '49_batch0_': 90" in out
    silverfree = next(line for line in out.splitlines()
                      if line.startswith('silver-free: '))
    assert '"rows": 90' in silverfree and '"index_cell_zero": 90' in silverfree
    assert '"neighbour_segments_identified": 900' in silverfree
    silver = next(line for line in out.splitlines()
                  if line.startswith('silver: '))
    assert '"rows_checked": 90' in silver
    assert '"coords_ascending_index_order": 90' in silver
    assert '"coords_distance_order": 0' in silver
    assert '"gene_segments_in_distance_order": 90' in silver
    # one coordinate per segment (after fix_dataset): the same verdict
    out = _run(capsys, '--corpus', c['index'])
    assert _verdict(out).startswith('VERDICT: INDEX ORDER')


@pytest.mark.parametrize('name', ['distance', 'compact'])
def test_aligned(corpora, capsys, name):
    tmp, c = corpora
    out = _run(capsys, '--corpus', c[name], '--silver_dir',
               str(tmp / 'silver'))
    assert _verdict(out).startswith('VERDICT: ALIGNED')
    assert _verdict(out).endswith(
        '[radius-monotone rows 1.000; antisymmetric mutual pairs 1.000]')
    assert f'compact {name == "compact"}' in out
    silver = next(line for line in out.splitlines()
                  if line.startswith('silver: '))
    assert '"coords_distance_order": 90' in silver
    assert '"gene_segments_in_distance_order": 90' in silver


def test_segment_length_from_the_rows(corpora, capsys):
    """Padded rows of another segment length (88 entries = 11 x 8): the
    segments are cut at model_input_size / 11, with one coordinate per
    segment or per token."""
    _, c = corpora
    # one coordinate per segment: the verdict alone would also follow from
    # unread gene segments (no pair identified, so none antisymmetric)
    out = _run(capsys, '--corpus', c['index_8'])
    assert _verdict(out).startswith('VERDICT: INDEX ORDER')
    assert '"neighbour_segments_identified": 900' in out
    out = _run(capsys, '--corpus', c['distance_8'])
    assert _verdict(out).startswith('VERDICT: ALIGNED')
    assert '"neighbour_segments_identified": 900' in out


def test_shifted(corpora, capsys):
    _, c = corpora
    out = _run(capsys, '--corpus', c['shifted'])
    assert _verdict(out).startswith('VERDICT: SHIFTED BY ONE SEGMENT')
    assert '"rows_last_segment_empty": 90' in out


def test_provenance_prefix_and_shards(corpora, capsys):
    _, c = corpora
    out = _run(capsys, '--corpus', c['distance'], '--corpus',
               c['index_per_token'], '--prefix', '49_batch1_')
    assert out.count('provenance: ') == 2
    assert '"state_of_N": ["00001.arrow"]' in out
    assert '"arrow_files_on_disk_by_of_N": {"00001.arrow": 1}' in out
    # the distance corpus has no batch1 rows; the other has 40, aligned
    assert 'VERDICT: NO ROWS of that prefix' in out
    assert "rows with cell_id prefix '49_batch1_': 40" in out
    assert _verdict(out.split('VERDICT: NO ROWS')[1]).startswith(
        'VERDICT: ALIGNED')
    out = _run(capsys, '--corpus',
               f"SHARDS:{c['index']}/data-*-of-00001.arrow")
    assert 'reading 1 shard files directly' in out
    assert 'provenance: ' not in out
    assert _verdict(out).startswith('VERDICT: INDEX ORDER')


def test_lsf(corpora, tmp_path):
    """The job script passes its settings to the script."""
    subprocess.run(['bash', '-n', str(LSF)], check=True)
    text = LSF.read_text()
    for line in ('#BSUB -G team361', '#BSUB -q normal',
                 'mkdir -p ../../logs/checks/check_coord_pairing'):
        assert line in text
    _, c = corpora
    venv = tmp_path / 'venv'
    (venv / 'bin').mkdir(parents=True)
    (venv / 'bin' / 'activate').write_text(
        f'export PATH="{Path(sys.executable).parent}:$PATH"\n')
    env = {k: v for k, v in os.environ.items() if not k.startswith('LSB_')}
    env.update(VENV=str(venv), CORPORA=f"{c['index']} {c['compact']}",
               MAX_ROWS='50')
    result = subprocess.run(['bash', str(LSF)], cwd=CHECKS, env=env,
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr
    verdicts = [line for line in result.stdout.splitlines()
                if line.startswith('VERDICT: ')]
    assert [v.split(':')[1].strip() for v in verdicts] == [
        'INDEX ORDER', 'ALIGNED']
    assert "rows with cell_id prefix '49_batch0_': 50" in result.stdout


def test_python_310_grammar():
    for path in (SCRIPT, Path(__file__)):
        ast.parse(path.read_text(), filename=str(path), feature_version=(3, 10))
