"""
HEIST embeddings for the cell-type datasets that are not niche-benchmark datasets (xhp1016-18b_1p, shp75-4b_1p).

xhs1000-39b_1p and chl59-8b_1p use the niche-benchmark HEIST runs (same sections, same labelled cells). This wrapper
runs human_niche_benchmark/run_heist.py unchanged on the cell-type sections: the dataset is registered in
bench_utils.DATASETS for this process only, with the cell-type sections and label key of cell_type_scoring.DATASETS
(cells without a label are dropped, as in cell_type_scoring.load; HEIST itself uses no labels). The label key fills
the niche slot only so that the loader runs. Coordinates keep their units: HEIST's tiles (by cell count) and Delaunay
cell graph do not depend on them.

Writes human_cell_type/heist/<d>_heist_embedded.h5ad (X_heist) and <d>_heist_run_info.json; score with
score_cell_type_k_grid.py. Run in the heist environment on a GPU (run_heist_cell_type.lsf).
"""

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
os.environ['BENCH_FINAL_OUTPUT_DIR'] = str(REPO / 'artifacts' / 'benchmarking' / 'human_cell_type')
os.environ.pop('BENCH_OUTPUT_DIR', None)
sys.path.insert(0, str(HERE.parent / 'human_niche_benchmark'))
sys.path.insert(0, str(HERE))

import bench_utils  # noqa: E402
from cell_type_scoring import DATASETS as CT_DATASETS  # noqa: E402

DATASETS = ['xhp1016-18b_1p', 'shp75-4b_1p']


def register(dataset):
    cfg = CT_DATASETS[dataset]
    bench_utils.DATASETS[dataset] = dict(label=dataset, file_patterns=cfg['batches'],
                                         niche_key=cfg['cell_type_key'], drop_unlabeled=True,
                                         coord_scale=1.0, spot_size=20)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=DATASETS, default=None)
    parser.add_argument('--index', type=int, default=None, help='1-based index into DATASETS (LSF array)')
    parser.add_argument('--subsample', type=int, default=None)
    args = parser.parse_args()
    dataset = args.dataset or DATASETS[args.index - 1]
    register(dataset)
    import run_heist  # noqa: E402  (after the output folder is set)
    run_heist.main(argparse.Namespace(dataset=dataset, subsample=args.subsample, keep_cache=False,
                                      cache_dir=None))
