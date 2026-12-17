#!/usr/bin/env python
# --------------------------------------------------------------------------- #
# A copy of ~/FH+V_AFQMC/fNQS/plotting_scripts/plot_pairing_map.py, taken on 2026-12-14, so
# that this directory draws its own figures without that tree on sys.path.  Here
# the scripts' HERE is fNQS_twists/ -- its own states/, results/ and figures/ --
# and HERE.parent is Tachys/, which carries plotstyle.py and NQS/plot_nqs.py.
# The two copies are independent from here on: a change wanted in both has to be
# made in both.
# --------------------------------------------------------------------------- #
"""The long-range pairing order parameter over whatever a foundation run sweeps.

Phi = sqrt(<C_p>) averaged over the shells |r| >= L/2, the same quantity and the
same shell machinery ``NQS/plot_nqs.py`` quotes for the single-system runs -- a
correlation that has saturated at long distance rather than decayed is the
condensate fraction, and Phi is its amplitude.

A foundation run writes each parameter point's observables under that point's own
``run_nqs.py`` stem, so this reads them with the NQS code unchanged and only has
to arrange the answers.  Two swept parameters (``hopping``) give the t' x t_n
plane as maps; one (``V``, ``Vd``) gives a line plot against that coupling, which
shows the error bars a heatmap of a single row would hide.  Points the run has not reached yet are left
blank rather than interpolated: this is meant to be read while the job is still
writing.

One panel per symmetry channel plus one, because a map of Phi alone cannot be read on
its own:
  * Phi_d          -- the d-wave amplitude, the channel this is all about
  * Phi_d / sigma  -- how much of it is above its own error bar
  * Phi_s          -- extended s, the singlet control.  It has no reason to order here,
                      so wherever it is as large as Phi_d, neither is pairing.
  * Phi_px, Phi_py -- the two p-wave components.  Their bond form factor is odd, so with
                      the c_up c_dn pair operator ``calculate_paircorrs`` measures they
                      are the S_z = 0 spin *triplet*, not a second singlet: a channel the
                      repulsive Hubbard model has no reason to order in either, but one
                      that a nearest-neighbour attraction can in principle favour, which
                      is why the V and V^d sweeps are where to look at them.  On a square
                      lattice p_x and p_y are degenerate by C_4, so the two panels are
                      also a consistency check: they should agree within their error bars
                      unless the state has gone nematic.

Phi is sqrt of the *signed* <C_p>, so a channel with no order has no Phi rather than
a small positive one; those points are blank, which is the control doing its job.

Below those, wherever the sweep contains the plain Hubbard point (t' = t_n = V = V^d
= 0), a second row of the same three panels read as the change away from it --
(X - X0)/|X0| for the two channels and the change in units of its own error bar in
between -- so what a coupling *did* is separated from how large the quantity is.

    python plot_pairing_map.py                  # the newest hopping run
    python plot_pairing_map.py --run '*Ne62*'
"""
import argparse
import fnmatch
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

SCRIPTS = Path(__file__).resolve().parent     # this folder: the sibling plotting scripts
HERE = SCRIPTS.parent                         # fNQS/: states/, results/ and figures/ live there
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "NQS"))
from plotstyle import (DIV, GRID, INK, INK_MUTED, MARKERS, SEQ, SEQ_HI, SURFACE, cat_colors,
                       cell_grid, grid_interpolation, legend, seq_colors, style,
                       style_colorbar)
from plot_nqs import (CP_FACTOR, Run, order_parameter, pair_correlation, shell_profile,
                      shell_table)
from sweep_layout import cell_of, find_run, grid_shape, sweep_axes


#: the pair symmetry channels ``observables.PAIR_CHANNELS`` measures, as
#: key -> (file prefix, panel name, TeX subscript, norm, swap, nn shell).
#:
#: `norm` is the factor that makes the channels comparable: p_x and p_y are nonzero on two
#: of the four bonds where s and d are nonzero on all four, and calculate_paircorrs
#: normalises per bond, so their amplitude carries an extra sum_d f(d)^2 / 4 = 1/2 that the
#: 2.0 undoes.  This is the same table as ``NQS/plot_nqs.PAIR_CHANNELS``, kept here because
#: the panels need the subscript and the name separately.
#:
#: `swap` is whether the x <-> y reflection maps the channel onto itself, i.e. whether the
#: shells may be averaged across it.  It does for s and d; it maps p_x onto p_y instead, so
#: those two read their profiles off the unsymmetrised shell table or the reflection would
#: average the channel against the one it is being compared with.
#:
#: `nn shell` is the (|r_x|, |r_y|) that --at nn reads, or None for "the first |r| = 1
#: shell there is".  Leaving it None is right only when the x <-> y reflection has already
#: merged the two: for p_x and p_y it has not, and the first shell in distance order is
#: (0,1) for both, which would read p_y along its own bonds and p_x across them -- two
#: different correlations under one panel title.  Naming the shell each channel's bonds
#: point along makes the panels the comparison they claim to be, and C_4 says the two are
#: the same number for an unbroken state.
CHANNELS = {
    "d":  ("dwave",   r"$d_{x^2-y^2}$",           r"_d",     1.0, True,  None),
    "s":  ("swave",   r"extended $s$ (control)",  r"_{s^*}", 1.0, True,  None),
    "px": ("pwave_x", r"$p_x$ (triplet)",         r"_{p_x}", 2.0, False, (1, 0)),
    "py": ("pwave_y", r"$p_y$ (triplet)",         r"_{p_y}", 2.0, False, (0, 1)),
    # Delta_0 = c_up c_dn on ONE site (observables.calculate_onsite_paircorrs): the
    # attractive-U order parameter.  Only runs measured with the `pair_onsite` group
    # have it.  It is read WITHOUT --cp_factor (see `decay`), so its Phi is |<c_dn c_up>|
    # itself and |U| Phi is the BCS gap
    "os": ("onsite",  r"on-site $s$",             r"_{s_0}", 1.0, True,  None),
}

#: channels whose operator is already the full singlet, so C_p = P with no --cp_factor
UNFACTORED = {"os"}

#: spellings accepted besides the keys themselves, so the older --decays values still work
_ALIAS = {"dwave": "d", "swave": "s", "pwave_x": "px", "pwave_y": "py", "onsite": "os",
          "both": "d,s", "p": "px,py", "pwave": "px,py"}


def parse_channels(text):
    """the channel keys named by a --channels / --decays string, in the order given."""
    text = text.strip()
    if text in ("none", ""):
        return []
    if text == "all":
        return list(CHANNELS)
    keys = []
    for name in text.split(","):
        for key in _ALIAS.get(name.strip(), name.strip()).split(","):
            if key not in CHANNELS:
                raise SystemExit(f"unknown pair channel {key!r}: pick from "
                                 + ", ".join(CHANNELS) + ", or 'all' / 'none'")
            if key not in keys:
                keys.append(key)
    return keys


def build_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--states", type=Path, default=HERE / "states")
    p.add_argument("--results", type=Path, default=HERE / "results")
    p.add_argument("--run", default="*", metavar="PATTERN",
                   help="the foundation run to map (default: the newest one)")
    p.add_argument("--pair", choices=("connected", "raw"), default="connected")
    p.add_argument("--cp_factor", type=float, default=CP_FACTOR)
    p.add_argument("--at", choices=tuple(AT), default="long",
                   help="what the summary panels quote: 'long' the order parameter Phi off the "
                        "|r| >= L/2 shells, 'nn' the nearest-neighbour pair correlation "
                        "<Delta^dag_i Delta_{i+x}> itself (default: long)")
    p.add_argument("--channels", default="d,s,px,py", metavar="LIST",
                   help="which pair symmetry channels the summary panels quote, as a comma "
                        "list of " + ", ".join(CHANNELS) + " (or 'all').  The first is the lead "
                        "channel: it gets the significance panel and sets the colour scale the "
                        "others are read against (default: d,s,px,py)")
    p.add_argument("--decays", default="d", metavar="LIST",
                   help="which of those channels to draw as C_p(|r|) decay panels below the "
                        "summary, same spelling, or 'none' (default: d).  One sheet per channel, "
                        "so asking for all four makes a tall page; the decay is the thing the "
                        "points are compared on, which is why it is drawn instead of the sheet "
                        "of P(r) displacement maps this used to put there")
    p.add_argument("--ncols", type=int, default=0,
                   help="decay panels per row (default: 4 on a plane, 1 on a single sweep)")
    p.add_argument("--phi_cmap", choices=("high", "blue"), default="high",
                   help="colour ramp of the Phi panels: 'high' is perceptually uniform and runs "
                        "dark to bright, so the strongly paired cells stand out and a blank cell "
                        "cannot be read as a small one; 'blue' is the one-hue house ramp the "
                        "other magnitude maps use (default: high)")
    p.add_argument("--phi_floor", type=float, default=0.01,
                   help="Phi below this counts as no order: those cells are left white in the "
                        "summary and their decay curve is drawn faint, and the line plot "
                        "starts here "
                        "(default: 0.01).  --phi_floor 0 draws everything")
    p.add_argument("--overlay", nargs="*", default=[], metavar="PATTERN",
                   help="extra run(s) to draw on the SAME line plot as --run, for a sweep "
                        "with one swept coupling.  Each channel keeps its colour and each "
                        "run gets its own marker, so a channel can be read across fillings "
                        "without the colour changing under it: "
                        "--run '*Ne50*V*' --overlay '*Ne112*V*'.  A run that sweeps a "
                        "different coupling, or a plane rather than a line, is skipped with "
                        "a note rather than drawn on an axis that is not its own")
    p.add_argument("--smooth", action=argparse.BooleanOptionalAction, default=True,
                   help="interpolate the summary panels between their parameter points instead "
                        "of drawing hard-edged cells, so a plane whose cell-to-cell scatter is "
                        "mostly error does not read as a pattern (default: on).  A panel with an "
                        "empty cell is drawn hard-edged anyway, and the printed per-cell numbers "
                        "are the exact values either way")
    # summary_pdf.py collects the figures this run opened and writes them as PDF
    # pages, so it asks for them to be left open rather than closed
    p.add_argument("--keep_open", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--png", action=argparse.BooleanOptionalAction, default=True,
                   help="also write this figure as its own PNG.  summary_pdf.py turns it off: there the "
                        "figure becomes a page of the run's summary PDF and a PNG "
                        "beside it would be a second copy to keep in step (default: on)")
    p.add_argument("--outdir", type=Path, default=HERE / "figures")
    p.add_argument("--dpi", type=int, default=200)
    return p


def decay(run, channel, args, tables):
    """(|r|, C_p, error, labels): a channel's radial profile, one point per shell.

    This is what Phi is read off, so the two come from the same call: Phi is the square
    root of the mean of `cp` over the far shells, and nothing else is averaged on the way.

    `tables` holds the shell table both ways round, keyed by `swap`; the channel picks the
    one its own symmetry allows (see CHANNELS), and brings its own normalisation with it."""
    name, _, _, norm, swap, _ = CHANNELS[channel]
    value, err = pair_correlation(run, name, args.pair, norm)
    dist, y, e, labels = shell_profile(value, err, tables[swap])
    # the cp_factor of 2 is there because a BOND pair operator c_up(r) c_dn(r+d) is not
    # symmetrised in spin; the on-site c_up(r) c_dn(r) is the singlet already
    factor = 1.0 if channel in UNFACTORED else args.cp_factor
    return dist, factor * y, factor * e, labels


#: what the summary panels quote, by --at: (axis label, colourbar label, title, format).
#: `long` is the order parameter: a correlation that has saturated out at |r| >= L/2.
#: `nn` is the nearest-neighbour pair correlation itself -- <Delta^dag_i Delta_{i+x}> on
#: the closest pair of sites -- which is not an order parameter but the amplitude of a
#: local singlet, and an order of magnitude larger.  A state can have plenty of the second
#: and none of the first; that is the ordinary case, and why they are two pages and not
#: two curves on one.
AT = {
    "long": (r"$\Phi$", r"$\Phi{}$",
             r"$\Phi = \sqrt{\langle C_p\rangle}$ over the shells $|r| \geq L/2$", "{:.3f}"),
    # the colourbar label takes the channel as a subscript, so it has to go *inside* p's
    # subscript group -- "C_p_d" is a double subscript and mathtext refuses it.  The
    # doubled braces are str.format's escape and come out as the single ones TeX wants.
    "nn":   (r"$C_p(r=1)$", r"$C_{{p{}}}(r=1)$",
             r"$C_p(r=1) = 2\,\langle \Delta^\dagger_i \Delta_{i+x}\rangle$, "
             r"nearest-neighbour sites", "{:.4f}"),
}


def phi(run, channel, args, tables):
    """(value, error) of one channel of one parameter point, or (nan, nan)

    With --at long this is Phi.  C_p keeps the sign of P(r), so a point whose far
    shells average negative has no Phi at all and is left blank rather than being
    given the positive number |P| would have produced.  A gap is that, not a missing
    run.  With --at nn it is C_p on the nearest-neighbour shell, signed and quoted as
    it stands -- no square root, because it is a correlation and not an amplitude."""
    dist, cp, cp_err, labels = decay(run, channel, args, tables)
    if args.at == "nn":
        shell = CHANNELS[channel][5]
        want = None if shell is None else f"({shell[0]},{shell[1]})"
        k = (labels.index(want) if want in labels
             else int(np.argmin(np.abs(np.asarray(dist) - 1.0))))
        return float(cp[k]), float(cp_err[k])
    p, p_err, *_ = order_parameter(dist, cp, cp_err, run.shape, args.cp_factor)
    if p is None or not np.isfinite(p):
        return np.nan, np.nan
    return p, (np.nan if p_err is None else p_err)


def panel(fig, cell, grid, tps, tns, title, label, cmap, vmin=None, vmax=None, fmt="{:.3f}",
          blank=None, smooth=True, x_label=r"$t'$", y_label=r"$t_n$"):
    """one map on the plane: t' across, t_n up, missing points hatched

    `blank` marks cells that were measured but carry no order -- Phi below the floor.
    They are already nan in `grid`, so they draw as the white background; what the mask
    does is keep the "not reached yet" hatch off them, so an empty cell that is a result
    stays distinct from an empty cell that is a gap.

    A fully measured plane is interpolated between its points (`smooth`, see
    `plotstyle.grid_interpolation`): Phi moves smoothly in t' and t_n, so hard cell edges
    draw the error bar as if it were structure.  One empty cell turns it off for that
    panel, since interpolating would fill the gap with a number no run produced.  The
    values printed in the cells are exact either way."""
    ax = fig.add_subplot(cell)
    blank = np.zeros(grid.shape, dtype=bool) if blank is None else blank
    finite = grid[np.isfinite(grid)]
    # a sequential ramp starts at zero, a diverging one is centred on it; the panels pass
    # vmin explicitly, so this only covers a caller that does not.  A plane with no finite
    # cell at all -- every point below the floor, which is what a half-filled run looks
    # like -- has nothing to scale from, so it falls back to a unit range and draws as the
    # empty thing it is; the caller's own scales do the same (see `top` in main)
    if vmin is None:
        vmin = (-np.abs(finite).max() if len(finite) else -1.0) if cmap is DIV else 0.0
    if vmax is None:
        vmax = finite.max() if len(finite) else 1.0
    im = ax.imshow(grid, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax,
                   aspect="auto", interpolation=grid_interpolation(grid, smooth))
    for (j, i), v in np.ndenumerate(grid):
        if np.isfinite(v):
            # the label's colour follows the luminance of the cell it sits on, rather than a
            # fixed position on the scale: these ramps do not agree about which end is dark,
            # so "below the middle means dark text" holds for one of them and not the other
            r, g, b, _ = im.cmap(im.norm(v))
            ax.text(i, j, fmt.format(v), ha="center", va="center", fontsize=6.5,
                    color=INK if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.55 else SURFACE)
        elif not blank[j, i]:
            ax.add_patch(plt.Rectangle((i - .5, j - .5), 1, 1, fill=False, hatch="////",
                                       lw=0, edgecolor=INK_MUTED, alpha=0.5))
    ax.set_xticks(range(len(tps)), [f"{v:g}" for v in tps], fontsize=7.5)
    ax.set_yticks(range(len(tns)), [f"{v:g}" for v in tns], fontsize=7.5)
    ax.set_xlabel(x_label), ax.set_ylabel(y_label)
    ax.xaxis.label.set_color(INK_MUTED), ax.yaxis.label.set_color(INK_MUTED)
    ax.set_title(title, fontsize=9.5, color=INK, pad=6)
    ax.grid(False)
    style(ax)
    # the sample points, drawn over the interpolation so it is clear where the run measured
    cell_grid(ax, len(tps), len(tns))
    cb = style_colorbar(fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03))
    cb.set_label(label, color=INK_MUTED, fontsize=9)
    return ax


def baseline_cell(tps, tns):
    """(i, j) of the point where every swept coupling is zero, or None if the run has none.

    That point is the plain Hubbard model -- t' = t_n = V = V^d = 0 -- so it is what the
    rest of the sweep is a change *from*, and the second row of the summary is read
    against it.  A sweep that does not contain it has nothing to compare to and gets no
    second row rather than a row measured from an arbitrary corner."""
    def zero_index(values):
        # a single-parameter sweep has no second axis; its one row is the baseline row
        return next((k for k, v in enumerate(values)
                     if v is None or abs(float(v)) < 1e-12), None)
    i, j = zero_index(tps), zero_index(tns)
    return None if i is None or j is None else (i, j)


def relative(values, errors, base):
    """((X - X0)/|X0|, its error, (X - X0)/sigma_diff) against the baseline cell `base`.

    The relative change rather than the difference, because Phi_d and the nn correlation
    differ by an order of magnitude between runs and a fractional change is the thing that
    carries over.  The third array is the change in units of its own error bar -- the two
    points are independent measurements, so the errors add in quadrature -- which is what
    says whether a colour in the first panel is a result or scatter."""
    i0, j0 = base
    v0, e0 = values[j0, i0], errors[j0, i0]
    if not np.isfinite(v0) or v0 == 0:
        return None, None, None
    rel = (values - v0) / abs(v0)
    rel_err = np.sqrt(errors ** 2 + (values * e0 / v0) ** 2) / abs(v0)
    sigma = np.sqrt(errors ** 2 + e0 ** 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (values - v0) / np.where(sigma > 0, sigma, np.nan)
    return rel, rel_err, z


def decay_block(fig, spec, profiles, faint, x_axis, y_axis, label, ncols, title, r_min):
    """C_p(|r|) for every parameter point, one panel per value of the x parameter.

    A map of P(r) showed the shape of the correlation at one point and left the
    comparison between points to the eye; the quantity actually being compared is the
    decay, so the sheet draws that instead.  On the two-parameter plane each panel holds
    one t' and every t_n at once, coloured along t_n, which puts the comparison that
    matters -- does the tail lift as t_n is turned? -- inside a single panel.

    `faint` marks points with no order; they are drawn thin and pale rather than dropped,
    because a decay curve is where one *sees* that a tail went into the noise, and the
    summary above already says which they are.

    Every panel shares one y range and one symlog threshold, so a tail that sits higher
    really is higher.  The dotted line is |r| = L/2, where Phi starts averaging."""
    values_x, values_y = x_axis[2], (y_axis[2] if y_axis else [None])
    nrows = int(np.ceil(len(values_x) / ncols))
    # The colourbar is attached to the panels rather than given a cell of this grid: a
    # subplot spanning every row of a constrained-layout gridspec is handed the full height
    # and the panels beside it are squeezed to a tenth of theirs.  `aspect` keeps it thin.
    gs = spec.subgridspec(nrows, ncols, hspace=0.3, wspace=0.1)
    colours = seq_colors(len(values_y))

    finite = np.concatenate([cp for (_, cp, _) in profiles.values()]) if profiles else np.array([0.])
    bars = np.concatenate([e for (_, _, e) in profiles.values()]) if profiles else np.array([1e-5])
    typical_bar = float(np.median(bars)) or 1e-5
    top = float(np.nanmax(np.abs(finite))) or 1.0
    r_max = max((d.max() for (d, _, _) in profiles.values()), default=1.0)
    # |C_p| on a log axis, with the sign carried by the marker.  A symlog axis spends its
    # middle on a linear band around zero, which is where the noise is and where nothing
    # needs resolving; this way the decades the tail actually lives in get the whole axis.
    # The bottom stops half a typical error bar below: under that the magnitude is noise and
    # its sign is a coin toss, so drawing it would only add a tail of meaningless points.
    bottom = max(typical_bar * 0.5, 1e-7)

    axes = []
    for k, x_value in enumerate(values_x):
        ax = fig.add_subplot(gs[k // ncols, k % ncols])
        axes.append(ax)
        for j in range(len(values_y)):
            entry = profiles.get((k, j))
            if entry is None:
                continue
            dist, cp, cp_err = entry
            pale = faint.get((k, j), False)
            mag, alpha = np.abs(cp), (0.35 if pale else 1.0)
            z = 1.5 if pale else 2.2
            ax.plot(dist, mag, color=colours[j], lw=0.8 if pale else 1.5, alpha=alpha,
                    zorder=z, solid_capstyle="round")
            # filled = C_p > 0, the sign a condensate has; open = C_p < 0, which at long
            # range is the correlation having gone into the noise rather than saturated
            for keep, face in ((cp >= 0, colours[j]), (cp < 0, SURFACE)):
                if not keep.any():
                    continue
                ax.errorbar(dist[keep], mag[keep], yerr=None if pale else cp_err[keep],
                            ls="none", marker="o", ms=2.5 if pale else 4.5,
                            color=colours[j], mfc=face, mec=colours[j], mew=1.1,
                            alpha=alpha, capsize=0 if pale else 2, elinewidth=0.9, zorder=z)
        ax.set_yscale("log")
        ax.set_ylim(bottom, top * 2.2)
        ax.set_xlim(0.7, r_max * 1.05)
        ax.axvline(r_min, color=INK_MUTED, lw=0.9, ls=(0, (2, 3)))
        if x_value is not None:
            ax.set_title(f"{x_axis[1]} = {x_value:g}", fontsize=8.5, color=INK, pad=4)
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7)
        if k % ncols:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel(label, fontsize=8.5)
        if k + ncols >= len(values_x):
            ax.set_xlabel(r"$|r|$", fontsize=8.5)
        style(ax)

    if y_axis:
        sm = plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(min(values_y), max(values_y)))
        cb = style_colorbar(fig.colorbar(sm, ax=axes, fraction=0.015, pad=0.01, aspect=60))
        cb.set_label(y_axis[1], color=INK_MUTED, fontsize=9)
    axes[0].set_title(f"{title}      " + axes[0].get_title(), fontsize=8.5, color=INK, pad=4)
    return typical_bar


def filling_of(manifest):
    """N_e of a run, from the manifest if it records it and from a stem if not.

    A coupling-sweep manifest carries the couplings per system but not the electron
    count, which is the same for the whole run and sits in every stem.
    """
    if manifest.get("Ne") is not None:
        return int(manifest["Ne"])
    stem = manifest["systems"][0]["stem"]
    for part in stem.split("_"):
        if part.startswith("Ne"):
            try:
                return int(part[2:])
            except ValueError:
                return None
    return None


def gather(systems, args, channels, lead, want, shape, x_axis, y_axis):
    """Phi, its error and the decay profiles for every system of one run.

    Factored out of `main` so that ``--overlay`` reads its runs through exactly this
    path: two lines on one axis must not be able to differ because they were read
    differently.  ``want`` is the channels whose decay profiles are needed, which an
    overlay does not have -- it contributes a line to the summary and no sheet of
    its own -- so it passes an empty list and pays nothing for them.

    Returns (value, error, touched, profiles, done, L_half).  `touched` marks the
    cells a pair file was actually read for, which an undefined Phi does not.
    """
    value = {c: np.full(shape, np.nan) for c in channels}
    error = {c: np.full(shape, np.nan) for c in channels}
    profiles = {c: {} for c in want}
    touched = {c: np.zeros(shape, dtype=bool) for c in channels}

    tables, done, L_half = None, 0, None
    for s in systems:
        run = Run(s["stem"], args.results, args.states)
        if not run.has(f"{CHANNELS[lead][0]}_pair"):
            continue
        if tables is None:
            # both orientations of the shell table: s and d may average across the x <-> y
            # reflection, p_x and p_y may not (CHANNELS)
            tables = {swap: shell_table(*run.shape, swap=swap) for swap in (True, False)}
        i, j = cell_of(s, x_axis, y_axis)
        for c in channels:
            if not run.has(f"{CHANNELS[c][0]}_pair"):
                continue
            value[c][j, i], error[c][j, i] = phi(run, c, args, tables)
            touched[c][j, i] = True
            if c in want:
                profiles[c][(i, j)] = decay(run, c, args, tables)[:3]
        done += 1
        L_half = max(run.shape) / 2.0
    return value, error, touched, profiles, done, L_half


def read_overlays(args, channels, lead, x_axis):
    """[(label, x values, value, error)] for the runs named by ``--overlay``.

    Only for a one-axis sweep, and only for a run that sweeps the *same* coupling:
    drawing a t_n sweep on a V axis would put two different x meanings on one axis.
    """
    out = []
    for pattern in args.overlay:
        try:
            other_dir, other = find_run(args.states, pattern)
        except SystemExit as exc:
            print(f"  overlay {pattern!r}: {exc}")
            continue
        ox, oy = grid_shape(sweep_axes(other["systems"]))
        if ox is None or oy is not None or ox[0] != x_axis[0]:
            print(f"  overlay {other_dir.name}: sweeps "
                  + ("nothing" if ox is None else
                     f"{ox[1]}" + (" x " + oy[1] if oy else ""))
                  + f", not {x_axis[1]} alone -- skipped")
            continue
        shape = (1, len(ox[2]))
        value, error, _, _, done, _ = gather(other["systems"], args, channels, lead,
                                             [], shape, ox, None)
        if not done:
            print(f"  overlay {other_dir.name}: no pair file measured yet -- skipped")
            continue
        ne = filling_of(other)
        label = (f"$N_e = {ne}$" if ne is not None else other_dir.name)
        print(f"  overlay {other_dir.name}: {done} point(s), drawn as {label}")
        out.append((label, ox[2], value, error))
    return out


def main(args):
    model_dir, manifest = find_run(args.states, args.run)
    systems = manifest["systems"]
    x_axis, y_axis = grid_shape(sweep_axes(systems))
    if x_axis is None:
        raise SystemExit(f"{model_dir.name} sweeps nothing; there is no axis to map")
    tps = x_axis[2]
    tns = y_axis[2] if y_axis else [None]
    shape = (len(tns), len(tps))
    channels = parse_channels(args.channels)
    if not channels:
        raise SystemExit("--channels selected nothing to draw")
    #: the lead channel -- the one the significance panel and the relative row are about.
    #: The others are drawn beside it on its scale, as the controls they are
    lead = channels[0]
    # a decay sheet for a channel the summary does not quote would have no verdict above it
    # to be the evidence for, so the decays are taken from the channels drawn
    want = [c for c in parse_channels(args.decays) if c in channels]
    #: `touched` marks cells a pair file was actually read for, per channel.  Needed
    #: apart from the Phi values because an undefined Phi -- <C_p> <= 0 -- is a measured
    #: point with no order, not a point the run has yet to reach, and the two must not
    #: draw the same.
    value, error, touched, profiles, done, L_half = gather(
        systems, args, channels, lead, want, shape, x_axis, y_axis)

    #: Phi as measured, before the floor empties anything.  The line plot draws these:
    #: a control channel's *small* Phi is the evidence that it is a control, so hiding
    #: it there would throw away the comparison the panel exists to make.  The maps
    #: below still use the blanked `value`, where a near-zero cell on a colour ramp
    #: really would read as a small order parameter rather than as none.
    raw_value = {c: value[c].copy() for c in channels}
    overlays = read_overlays(args, channels, lead, x_axis) if y_axis is None else []
    if args.overlay and y_axis is not None:
        print("  --overlay is for a one-axis sweep; this run is a plane, so it is ignored")

    if not done:
        raise SystemExit(f"no {CHANNELS[lead][0]} pair file for any system of "
                         f"{model_dir.name} yet")

    # Phi below the floor is not a small order parameter, it is no order: a correlation
    # that has decayed into the noise rather than saturated.  Those cells are emptied --
    # in the summary, in the significance (the significance of a non-order says nothing)
    # and in the P(r) sheet below, so a map is only ever drawn where there is something
    # for it to be a map of.  `measured` keeps them apart from points the run never
    # reached, which stay hatched.
    #: --at nn quotes a correlation, not an amplitude, and a negative one is a result: the
    #: p-wave form factor is odd, so C_p(r=1) is negative there by construction.  The floor
    #: is a statement about long-range *order* and has nothing to say at r = 1, so nothing
    #: is blanked on that page and its panels are drawn on a diverging scale instead.
    signed = args.at == "nn"
    #: >= is false for nan, so this catches the undefined Phi as well as the small one
    below = {c: (np.zeros(shape, dtype=bool) if signed
                 else touched[c] & ~(value[c] >= args.phi_floor)) for c in channels}
    for c in channels:
        value[c] = np.where(below[c], np.nan, value[c])
    with np.errstate(invalid="ignore", divide="ignore"):
        significance = np.where(below[lead], np.nan, value[lead] / error[lead])
    # in the decay panels a below-floor point is drawn faint rather than dropped: the
    # curve is the evidence for the verdict the summary above has already given, and a
    # tail that has gone into the noise is worth seeing go.  Each channel is marked by its
    # own verdict, so a faint p-wave curve says the p-wave tail died, not the d-wave one
    faint = {c: {k: bool(below[c][k[1], k[0]]) for k in profiles[c]} for c in want}
    blanked = sum(int(below[c].sum()) for c in channels)

    # the same quantities again, as the change away from the plain Hubbard point: the
    # absolute row says what a state does, this one says what the coupling did to it
    base = baseline_cell(tps, tns)
    rel = {c: (relative(value[c], error[c], base) if base else (None, None, None))
           for c in channels}
    has_rel = rel[lead][0] is not None
    if not has_rel:
        print("no second row: " + ("this sweep has no point with every coupling at zero"
                                   if base is None else
                                   "the zero-coupling point carries no order to compare to"))
    base_label = (f"{x_axis[1]} = {y_axis[1]} = 0" if y_axis else f"{x_axis[1]} = 0")

    # the summary on top, then one sheet of C_p(|r|) panels per channel asked for
    blocks = [c for c in want if profiles[c]]
    ncols = args.ncols or (1 if y_axis is None else min(4, len(tps)))
    block_rows = int(np.ceil(len(tps) / ncols)) if y_axis else 1
    #: inches per row of decay panels.  Each panel carries a title and the bottom row an
    #: axis label, and constrained layout takes those out of the row before the axes get
    #: what is left, so a row has to be well over the height wanted for the axes themselves.
    summary_h, block_h = 5.0, 2.9 * block_rows + 0.5
    summary_rows = [summary_h] * (2 if has_rel else 1)
    #: the summary row is one panel per channel plus the significance of the lead one, so
    #: the figure has to grow sideways with --channels rather than squeeze them into 16.5
    #: inches: the printed per-cell numbers are what the panels are for
    summary_cols = len(channels) + 1
    width = (max(7.6, 1.25 * len(tps) + 2.0) if y_axis is None
             else max(16.5, 4.9 * summary_cols))
    fig = plt.figure(figsize=(width, sum(summary_rows) + block_h * len(blocks)),
                     layout="constrained", facecolor=SURFACE)
    outer = fig.add_gridspec(len(summary_rows) + len(blocks), 1,
                             height_ratios=summary_rows + [block_h] * len(blocks))

    if y_axis is None:
        # a single swept parameter: a line against it carries the error bars, which
        # a one-row heatmap would have to put in the cell labels or lose
        ax = fig.add_subplot(outer[0])
        colours = cat_colors(len(channels))
        #: colour is the channel and marker is the run, never the other way round: an
        #: overlay exists to read one channel across two fillings, so the channel has to
        #: keep its colour as the filling changes or the comparison is unreadable.
        this = filling_of(manifest)
        series = ([(f"$N_e = {this}$" if this is not None else model_dir.name,
                    tps, raw_value, error)] + overlays)
        for m, (lab, xs, val, err) in enumerate(series):
            marker = MARKERS[m % len(MARKERS)]
            for k, c in enumerate(channels):
                ax.errorbar(xs, val[c][0], yerr=err[c][0], color=colours[k], lw=1.8,
                            marker=marker, ms=7, mew=1.2, capsize=3, elinewidth=1.2,
                            ls="-" if m == 0 else (0, (4, 2)), alpha=1.0 if m == 0 else 0.85)
        # the axis is NOT clipped at the floor: the control channels sit below it by
        # construction, and cutting them off would hide exactly the smallness that makes
        # them controls.  The floor is drawn as a line instead, so a curve can still be
        # read against it, and zero is drawn because Phi may legitimately reach it
        ax.axhline(0, color=GRID, lw=1.2)
        if args.phi_floor > 0:
            ax.axhline(args.phi_floor, color=INK_MUTED, lw=1.0, ls=(0, (2, 3)))
        # Phi = sqrt of a positive <C_p>, so no *value* is ever below zero and the only
        # thing down there is the lower half of an error bar.  One badly determined
        # control point would otherwise set the scale for the whole panel and squeeze
        # every curve into its top third, so the axis keeps a strip below zero -- enough
        # to see a bar heading off -- and lets the rest run past the edge
        # ... but only where the quantity really is non-negative.  --at nn quotes
        # C_p(r=1), whose p-wave values are negative by construction (odd form factor),
        # and clamping there would hide the very points the panel is drawn for
        drawn_vals = np.concatenate([val[c][0] for _, _, val, _ in series for c in channels])
        drawn_vals = drawn_vals[np.isfinite(drawn_vals)]
        if not signed and drawn_vals.size and drawn_vals.max() > 0:
            ax.set_ylim(bottom=-0.12 * float(drawn_vals.max()))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel(x_axis[1]), ax.set_ylabel(AT[args.at][0])
        ax.set_title(AT[args.at][2], fontsize=9.5, color=INK, pad=6)
        style(ax)
        # two legends, because the plot carries two keys: colour -> channel and, once
        # there is more than one run on the axis, marker -> run.  One combined legend
        # would need a handle per (channel, run) pair and say the same things twice
        channel_keys = [Line2D([], [], color=colours[k], lw=1.8, label=CHANNELS[c][1])
                        for k, c in enumerate(channels)]
        if len(series) > 1:
            run_keys = [Line2D([], [], color=INK_MUTED, lw=1.8,
                               marker=MARKERS[m % len(MARKERS)], ms=7,
                               ls="-" if m == 0 else (0, (4, 2)), label=lab)
                        for m, (lab, *_) in enumerate(series)]
            ax.add_artist(legend(ax, handles=channel_keys, loc="lower left"))
            legend(ax, handles=run_keys, loc="upper right", title=None)
        else:
            legend(ax, handles=channel_keys, loc="lower left")
    else:
        gs = outer[0].subgridspec(1, summary_cols)
        drawn = np.concatenate([value[c][np.isfinite(value[c])] for c in channels])
        top = float(drawn.max()) if drawn.size else 1.0
        # the colour scale starts at the floor, not at zero: nothing below it is drawn, so
        # a range that began at zero would spend its light end on cells that are white
        bottom = args.phi_floor if args.phi_floor > 0 else 0.0
        phi_cmap = SEQ_HI if args.phi_cmap == "high" else SEQ
        if signed:
            # a signed quantity on a sequential ramp reads every negative cell as the
            # smallest positive one; centred on zero, the sign is the first thing seen
            top = float(np.abs(drawn).max()) if drawn.size else 1.0
            bottom, phi_cmap = -top, DIV
        bar, fmt = AT[args.at][1], AT[args.at][3]
        panel(fig, gs[0, 0], value[lead], tps, tns, CHANNELS[lead][1],
              bar.format(CHANNELS[lead][2]), phi_cmap,
              bottom, top, fmt=fmt, blank=below[lead], smooth=args.smooth)
        panel(fig, gs[0, 1], significance, tps, tns, r"significance",
              bar.format(CHANNELS[lead][2]) + r"$/\sigma$", DIV,
              fmt="{:.0f}", blank=below[lead], smooth=args.smooth)
        # every control keeps the lead panel's ramp and its scale: the comparison the
        # panels are there to make is only readable if a colour means the same in all
        for k, c in enumerate(channels[1:]):
            panel(fig, gs[0, 2 + k], value[c], tps, tns, CHANNELS[c][1],
                  bar.format(CHANNELS[c][2]), phi_cmap, bottom, top, fmt=fmt,
                  blank=below[c], smooth=args.smooth)

    # the second row: the same quantities as a change away from the zero-coupling point.
    # It is drawn on a diverging scale centred on no change, so the sign -- does turning
    # the coupling on help or hurt -- is the first thing read off it
    if has_rel and y_axis is None:
        ax = fig.add_subplot(outer[1])
        colours = cat_colors(len(channels))
        for k, c in enumerate(channels):
            if rel[c][0] is None:
                continue
            ax.errorbar(tps, rel[c][0][0], yerr=rel[c][1][0], color=colours[k], lw=1.8,
                        marker=MARKERS[k % len(MARKERS)], ms=7, mew=1.2, capsize=3,
                        elinewidth=1.2, label=CHANNELS[c][1])
        ax.axhline(0, color=GRID, lw=1.2)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel(x_axis[1])
        ax.set_ylabel(r"$(X - X_0)\,/\,|X_0|$")
        ax.set_title(f"relative change of {AT[args.at][0]} from {base_label}",
                     fontsize=9.5, color=INK, pad=6)
        style(ax)
        legend(ax)
    elif has_rel:
        gs = outer[1].subgridspec(1, summary_cols)
        # one scale for every channel, as in the row above: a control is only a control if
        # a colour means the same change in it as in the lead panel
        span = max([float(np.nanmax(np.abs(rel[c][0]))) for c in channels
                    if rel[c][0] is not None and np.isfinite(rel[c][0]).any()] or [1.0])
        span = span if np.isfinite(span) and span > 0 else 1.0
        rel_bar = r"$(X - X_0)/|X_0|$"
        panel(fig, gs[0, 0], rel[lead][0], tps, tns,
              CHANNELS[lead][1] + ", relative to " + base_label, rel_bar, DIV,
              -span, span, fmt="{:+.0%}", blank=below[lead], smooth=args.smooth)
        panel(fig, gs[0, 1], rel[lead][2], tps, tns, r"significance of the change",
              r"$(X - X_0)/\sigma$", DIV, fmt="{:+.1f}",
              blank=below[lead], smooth=args.smooth)
        # each control has its own baseline, and a channel with no order at the
        # zero-coupling point has nothing to be a change from: then the panel is drawn
        # empty and says so, rather than hatching every cell as if the run had not
        # reached them
        for k, c in enumerate(channels[1:]):
            got = rel[c][0] is not None
            panel(fig, gs[0, 2 + k], rel[c][0] if got else np.full(shape, np.nan), tps, tns,
                  CHANNELS[c][1] + (", relative to " + base_label if got else
                                    ": no order at " + base_label + " to compare to"),
                  rel_bar, DIV, -span, span, fmt="{:+.0%}",
                  blank=below[c] if got else np.ones(shape, dtype=bool), smooth=args.smooth)

    # one swept parameter has no second axis to colour along, so the roles swap: a single
    # panel, one curve per value of the swept parameter, which is the same picture the
    # plane's panels show for one t' and reads the same way
    if y_axis is None:
        panel_axis, curve_axis = (None, "", [None]), x_axis
        profiles = {c: {(0, i): v for (i, _), v in profiles[c].items()} for c in profiles}
        faint = {c: {(0, i): v for (i, _), v in faint[c].items()} for c in faint}
    else:
        panel_axis, curve_axis = x_axis, y_axis

    scales = {}
    for k, channel in enumerate(blocks):
        name = CHANNELS[channel][1]
        sym = r"$C_p = %g\,P%s$" % (args.cp_factor, CHANNELS[channel][2])
        scales[channel] = decay_block(fig, outer[len(summary_rows) + k],
                                      profiles[channel], faint[channel],
                                      panel_axis, curve_axis, sym, ncols, name, L_half)

    fig.suptitle(
        f"{model_dir.name}   |   {done} of {len(systems)} points measured"
        + ("" if done == len(systems) else " (the job is still writing; hatched = not reached)")
        + ("" if not (args.phi_floor > 0) else
           (f"   |   dotted: the no-order floor $\\Phi = {args.phi_floor:g}$.  Nothing is "
            "hidden below it here -- a control channel is small by construction, which is "
            "the point of drawing it"
            if y_axis is None else
            f"   |   white = no order: $\\Phi < {args.phi_floor:g}$ or "
            "$\\langle C_p\\rangle \\leq 0$"
            + (f" ({blanked} cell(s))" if blanked else "")))
        + ("" if not has_rel else
           f"   |   second row: the same, relative to the {base_label} point "
           r"$(X - X_0)/|X_0|$, diverging scale centred on no change")
        + "   |   " + AT[args.at][2]
        + rf",  $C_p = {args.cp_factor:g}P(\mathbf{{r}})$, {args.pair}"
        # the p channels are the S_z = 0 triplet, and at r = 1 each is read along its own
        # bonds -- (1,0) for p_x, (0,1) for p_y -- so C_4 makes the two panels agree
        + ("" if not any(c in channels for c in ("px", "py")) else
           r"   |   $p_x, p_y$: the $S_z = 0$ triplet, degenerate under $C_4$"
           + (r", read at $r = (1,0)$ and $(0,1)$ respectively" if signed else ""))
        + ("" if not blocks else
           "   |   below, the decay $\\Phi$ is read off: one panel per "
           + (x_axis[1] if y_axis else "channel")
           + ", every curve a "
           + ((y_axis[1] + ", ") if y_axis else (x_axis[1] + ", "))
           + r"shared log scale on $|C_p|$, open marker $= C_p < 0$, "
           + "dotted line at $|r| = L/2$, faint = no order")
        + "   |   "
        f"$L={manifest['systems'][0]['L'] if 'L' in manifest['systems'][0] else 8}$, "
        f"$N_e={Run(systems[0]['stem'], args.results, args.states).Ne}$, "
        f"{manifest['N_mc_measure']} chains per point",
        fontsize=8.5, color=INK_MUTED, y=1.0 + 3.5 / fig.get_figheight() / 10)

    prefix = "pairing_map" if args.at == "long" else f"pair_{args.at}"
    out = args.outdir / f"{prefix}_{model_dir.name}.png"
    if args.png:
        args.outdir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=args.dpi, facecolor=SURFACE, bbox_inches="tight")
    ranges = []
    for c in channels:
        got = value[c][np.isfinite(value[c])]
        ranges.append(f"{c} in [{got.min():.4f}, {got.max():.4f}]" if got.size
                      else f"{c}: no order anywhere")
    print(f"{done}/{len(systems)} points,  {AT[args.at][0].strip('$')}:  "
          + ",  ".join(ranges))
    print("Pairing map:", out if args.png else "(PDF page only)")
    return out


if __name__ == "__main__":
    main(build_args().parse_args())
