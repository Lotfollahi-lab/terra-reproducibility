"""Nature figure guidelines for matplotlib figures, applied just before saving.

``finalize(fig)`` makes a finished figure meet the journal's artwork rules, checked on the saved SVG:
- at most 183 mm wide (double column; 89 mm single column) including everything ``bbox_inches='tight'`` adds:
  a wider figure is shrunk as a whole, with its fonts, line widths and markers scaled by the same factor, so the
  layout keeps its proportions;
- text 5-7 pt (after scaling, every font size is clipped to that range), sans-serif (Arial, Helvetica);
- line widths at least 0.25 pt;
- editable text in SVG and PDF (``svg.fonttype = 'none'``, ``pdf.fonttype = 42``).

Calling it again on the same figure changes nothing. Usage, before ``savefig``:
    import nature_style
    nature_style.finalize(fig)                   # or finalize(fig, max_width_mm=89) for one column
"""
import textwrap

import matplotlib
from matplotlib.collections import Collection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text

MM = 1 / 25.4
DOUBLE_COLUMN_MM = 183
SINGLE_COLUMN_MM = 89
MIN_PT, MAX_PT = 5.0, 7.0
MIN_LINE_PT = 0.25
FONT = ['Arial', 'Helvetica', 'DejaVu Sans']

matplotlib.rcParams.update({'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42,
                            'font.family': 'sans-serif', 'font.sans-serif': FONT})


def _tight_width_in(fig):
    fig.canvas.draw()
    return fig.get_tightbbox(fig.canvas.get_renderer()).width


def _scale(fig, factor):
    for t in fig.findobj(Text):
        t.set_fontsize(min(MAX_PT, max(MIN_PT, t.get_fontsize() * factor)))
        t.set_fontfamily(FONT)
    for ln in fig.findobj(Line2D):
        ln.set_linewidth(max(MIN_LINE_PT, ln.get_linewidth() * factor) if ln.get_linewidth() > 0 else 0)
        ln.set_markersize(ln.get_markersize() * factor)
        if ln.get_markeredgewidth():
            ln.set_markeredgewidth(max(MIN_LINE_PT, ln.get_markeredgewidth() * factor))
    for p in fig.findobj(Patch):
        if p.get_linewidth() > 0:
            p.set_linewidth(max(MIN_LINE_PT, p.get_linewidth() * factor))
    for c in fig.findobj(Collection):
        lw = c.get_linewidths()
        if len(lw):
            c.set_linewidths([max(MIN_LINE_PT, w * factor) if w > 0 else 0 for w in lw])
        if hasattr(c, 'get_sizes') and len(c.get_sizes()) and factor != 1:
            c.set_sizes(c.get_sizes() * factor ** 2)
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                for line in (tick.tick1line, tick.tick2line):
                    line.set_markersize(line.get_markersize() * factor)


def _wrap_figure_texts(fig, max_in):
    """Re-wrap figure-level notes (fig.text) wider than the figure or than ``max_in``, so a long note does not set
    the figure's width (a one-line note can be wider than the page even at 5 pt)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w = min(fig.get_size_inches()[0], max_in) * fig.dpi
    for t in fig.texts:
        w = t.get_window_extent(renderer).width
        if w <= fig_w * 1.001 or not t.get_text():
            continue
        lines = t.get_text().split('\n')
        chars = max(len(line) for line in lines)
        width = max(20, int(chars * fig_w / w * 0.98))
        t.set_text('\n'.join(textwrap.fill(line, width) if len(line) > width else line for line in lines))


def finalize(fig, max_width_mm=DOUBLE_COLUMN_MM):
    """Shrink ``fig`` to at most ``max_width_mm`` (tight bounding box) and bring its text to 5-7 pt (see module)."""
    # savefig(bbox_inches='tight') adds savefig.pad_inches on each side
    max_in = max_width_mm * MM - 2 * matplotlib.rcParams['savefig.pad_inches']
    _scale(fig, 1.0)                     # clip fonts and line widths, set the font
    for _ in range(8):                   # clipped fonts can keep the box slightly wide: shrink again
        _wrap_figure_texts(fig, max_in)
        width = _tight_width_in(fig)
        if width <= max_in:
            break
        factor = 0.99 * max_in / width
        w, h = fig.get_size_inches()
        fig.set_size_inches(w * factor, h * factor)
        _scale(fig, factor)
    return fig
