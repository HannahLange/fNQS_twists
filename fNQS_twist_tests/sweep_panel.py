"""One scalar per parameter point, drawn over the sweep the run actually did.

Several pages end with the same picture: a number measured at every point of a
foundation sweep, which is a *line* when the run varies one coupling and a
*plane* when it varies two.  ``plot_hd_plane.py`` had that figure first, for
C(pi, pi); the bond kinetic energy and the fitted pair gap want exactly the same
thing, so it lives here and all three ask for it rather than each drawing its
own.

The layout itself -- which coupling is across and which is up -- is
``sweep_layout.py``'s; this only turns ``{(i, j): (value, error)}`` into a panel.

    one parameter   a line with its error bars, the sampled values ticked, zero
                    ruled in only when the data straddle it (a quantity that
                    never changes sign has no baseline at zero, and including it
                    would flatten the trend the panel exists for)
    two parameters  a heatmap with the value printed in each cell, interpolated
                    between the points unless `smooth` is off, and the typical
                    error quoted on the colourbar -- 121 cells cannot each carry
                    an error bar, and what the reader needs is whether two
                    neighbouring cells differ at all
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plotstyle import (DIV, GRID, INK, INK_MUTED, MARKERS, SEQ, SURFACE, cat_colors, cell_grid,
                       grid_interpolation, style, style_colorbar)


def scalar_panel(fig, cell, values, x_axis, y_axis, label, smooth=True, fmt="{:.4f}",
                 cmap=SEQ, zero_line=None, clip=100.0, ax=None):
    """draw `values` -- {(column, row): (value, error)} -- over the sweep; returns the axes.

    `x_axis` and `y_axis` are ``sweep_layout.grid_shape``'s, either of which may be
    None for a run that does not vary that many couplings.  `cell` is a gridspec
    slot of `fig`, ignored when an `ax` is passed instead.  `fmt` formats the
    printed cell values and the quoted typical error; `zero_line` forces the
    horizontal rule of the one-parameter case on or off, the default deciding by
    whether the error bars reach zero.
    """
    ax = ax if ax is not None else fig.add_subplot(cell)
    xs = x_axis[2] if x_axis else [None]
    ys = y_axis[2] if y_axis else [None]

    if y_axis is None:
        have = [i for i in range(len(xs)) if (i, 0) in values]
        x = [xs[i] for i in have]
        y = [values[(i, 0)][0] for i in have]
        e = [0.0 if values[(i, 0)][1] is None or not np.isfinite(values[(i, 0)][1])
             else values[(i, 0)][1] for i in have]
        ax.errorbar(x, y, yerr=e, color=cat_colors(1)[0], lw=1.8, marker=MARKERS[0], ms=7,
                    mew=1.2, capsize=3, elinewidth=1.2)
        straddles = (min(np.subtract(y, e), default=1.0) <= 0
                     <= max(np.add(y, e), default=-1.0))
        if zero_line or (zero_line is None and straddles):
            ax.axhline(0, color=GRID, lw=1.2)
        # the ticks mark the parameter values the sweep actually sampled, which the
        # line between them interpolates over exactly as the plane's cells do
        ax.set_xticks(list(x))
        ax.grid(axis="both", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        if x_axis:
            ax.set_xlabel(x_axis[1])
        ax.set_ylabel(label)
        style(ax)
        return ax

    grid = np.full((len(ys), len(xs)), np.nan)
    for (i, j), (v, _) in values.items():
        grid[j, i] = v
    finite = grid[np.isfinite(grid)]
    # a diverging scale is centred on zero, where its neutral colour means "nothing
    # here"; a sequential one is left to the data
    if cmap is DIV and finite.size:
        vmax = float(np.percentile(np.abs(finite), clip))
        vmin = -vmax
    elif finite.size:
        vmin = float(np.percentile(finite, 100.0 - clip))
        vmax = float(np.percentile(finite, clip))
    else:
        vmin, vmax = 0.0, 1.0
    im = ax.imshow(grid, origin="lower", cmap=cmap, aspect="auto",
                   interpolation=grid_interpolation(grid, smooth), vmin=vmin, vmax=vmax)
    for (j, i), v in np.ndenumerate(grid):
        if np.isfinite(v):
            r, g, b, _ = im.cmap(im.norm(v))
            ax.text(i, j, fmt.format(v), ha="center", va="center", fontsize=6.0,
                    color=INK if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.55 else SURFACE)
        else:
            ax.add_patch(plt.Rectangle((i - .5, j - .5), 1, 1, fill=False, hatch="////",
                                       lw=0, edgecolor=INK_MUTED, alpha=0.5))
    ax.set_xticks(range(len(xs)), [f"{v:g}" for v in xs], fontsize=7.5)
    ax.set_yticks(range(len(ys)), [f"{v:g}" for v in ys], fontsize=7.5)
    ax.set_xlabel(x_axis[1]), ax.set_ylabel(y_axis[1])
    ax.xaxis.label.set_color(INK_MUTED), ax.yaxis.label.set_color(INK_MUTED)
    ax.grid(False)
    style(ax)
    # the sample points, drawn over the interpolation so it is clear where the run measured
    cell_grid(ax, len(xs), len(ys))
    cb = style_colorbar(fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02))
    errs = [e for _, e in values.values() if e is not None and np.isfinite(e)]
    typical = f"   (typical error $\\pm${fmt.format(float(np.median(errs)))})" if errs else ""
    cb.set_label(f"{label}{typical}", color=INK_MUTED, fontsize=9)
    return ax
