"""
Leiden k-grid scores of the xhs1022 evaluation, compared over the k two runs share.

A run's k-grid mean (runs.tsv NMI_kgrid, ARI_kgrid; eval_utils.leiden_k_grid) averages the k of the grid 3, 5, 10, 15,
20 that its resolution scan matched (runs.tsv kgrid_matched). A k that no resolution step gives exactly is skipped, and
which k are skipped differs from run to run. The scores rise with k, so the means of runs that matched other k are not
comparable. A difference between two runs is therefore taken over the k both matched: the mean over those k of the
per-k differences (runs.tsv NMI_k<k>, ARI_k<k>), which equals the difference of the two runs' means over the same k.
Two runs without a shared k have no difference.

Used by summarize_xhs1022_ablation.py (the differences to the base in variants.tsv) and plot_xhs1022_ablation.py (the
paired-differences figure and table of the k-grid protocol). A line is a runs.tsv line as a dict or a pandas Series.
"""

from __future__ import annotations

import math

# k-grid mean column -> its per-k score (NMI_k<k>, ARI_k<k>)
K_GRID_COLUMNS = {'NMI_kgrid': 'NMI', 'ARI_kgrid': 'ARI'}


def parse_k(value) -> tuple:
    """The k of a runs.tsv k list ('3,10,15'; pandas reads a column of single k as numbers, 15 or 15.0), sorted;
    () for an empty value, None or NaN."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ()
    ks = set()
    for part in str(value).split(','):
        part = part.strip()
        if not part or part.lower() in ('nan', 'none'):
            continue
        number = float(part)
        if not number.is_integer():
            raise ValueError(f'{value!r} is not a list of k (whole numbers).')
        ks.add(int(number))
    return tuple(sorted(ks))


def format_k(ks) -> str:
    return ','.join(str(k) for k in ks)


def per_k_score(line, metric: str, k: int) -> float:
    """A line's `metric` ('NMI' or 'ARI') at k (runs.tsv NMI_k<k>, ARI_k<k>); NaN without one."""
    try:
        return float(line.get(f'{metric}_k{k}'))
    except (TypeError, ValueError):
        return math.nan


def matched_k(line) -> tuple:
    """The k a line's scan matched (kgrid_matched) that have a finite NMI and ARI score."""
    return tuple(k for k in parse_k(line.get('kgrid_matched'))
                 if math.isfinite(per_k_score(line, 'NMI', k)) and math.isfinite(per_k_score(line, 'ARI', k)))


def shared_k(line, other) -> tuple:
    """The k both lines matched (matched_k)."""
    return tuple(sorted(set(matched_k(line)) & set(matched_k(other))))


def shared_k_difference(line, other, metric: str) -> tuple:
    """(line minus other in `metric`, 'NMI' or 'ARI', averaged over the k both matched; those k). (NaN, ()) without a
    shared k."""
    ks = shared_k(line, other)
    if not ks:
        return math.nan, ()
    return sum(per_k_score(line, metric, k) - per_k_score(other, metric, k) for k in ks) / len(ks), ks
