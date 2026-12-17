#!/usr/bin/env python
"""Phi against the attraction, every doping on one figure, V beside V^d.

The per-run summaries answer "what does this sweep do"; this answers the question
across them -- whether the pair order parameter grows with the attraction the same
way at every doping, and whether the bond attraction V and the doublon attraction
V^d do the same thing.  Those are the two comparisons a single run cannot make, so
they get a figure of their own rather than another page of each run's PDF.

One row per symmetry channel and one column per coupling, every doping a curve:

  * d_{x^2-y^2}  -- the channel this is about
  * extended s   -- the singlet control.  It has no reason to order here, so a
                    doping where it rises with the attraction as fast as d is a
                    doping where nothing is pairing
  * p_x, p_y     -- the S_z = 0 triplet (the pair operator is c_up c_dn and the bond
                    form factor is odd).  Drawn in one row, p_x solid and p_y dashed:
                    C_4 makes them the same number, so the pair is also a check that
                    the state has not gone nematic.  A nearest-neighbour *attraction*
                    is the one place these can order, which is why they are here

Phi = sqrt(<C_p>) over the shells |r| >= L/2 -- `plot_pairing_map.py`'s quantity,
read through its own code, so a point on this figure is the point that run's page
shows.  C_p is signed, so a channel whose far shells average negative has no Phi at
all: that point is drawn as a cross on the floor line, which says "measured, no
order" and not "not measured".  Both are different from a gap in the curve.

The V = 0 end of both columns is the same state, and in fact the same file: a
baseline system's stem carries no coupling, so the V and V^d sweeps of one doping
write it to one name (`compare_runs.py` flags this).  It is drawn hollow in both
columns as a reminder that the two columns meet there by construction.

Further pages carry the same dopings and couplings as *maps*, a row per doping and
coupling and a column per |V|, each page on one colour scale:

  * the hole-doublon asymmetry <n^h n^h>_c - <n^d n^d>_c -- the particle-hole
    asymmetry of the doped state.  --no-maps drops it
  * the spin correlation <S_i . S_{i+r}> -- the antiferromagnet the attraction is
    eating into, which is the other half of the story a pairing curve tells: a
    doping where Phi rises while the staggered pattern is still there is not the
    same state as one where it rises after it has gone.  --no-spin-maps drops it

Phi is one number per state and says whether it pairs; the maps say what the
state's correlations look like while it does, and the pages are read together.

Writes figures/summary_V.pdf.  A PNG is written only if asked for with --png: the
PDF is the deliverable and a PNG beside it would be a second copy to keep in step.

    python plot_V_phi.py
    python plot_V_phi.py --at nn            # the same panels read at r = 1
    python plot_V_phi.py --share row        # one y scale per channel, not one overall
    python plot_V_phi.py --map_scale row    # a colour scale per sweep, not one page-wide
    python plot_V_phi.py --spin full        # the spin page with the flip part put back
    python plot_V_phi.py --no-maps          # Phi and the spin page alone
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
from matplotlib.backends.backend_pdf import PdfPages

SCRIPTS = Path(__file__).resolve().parent     # this folder: the sibling plotting scripts
HERE = SCRIPTS.parent                         # fNQS/: states/, results/ and figures/ live there
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "NQS"))
from plotstyle import (DIV, GRID, INK, INK_MUTED, MARKERS, NOISE_SIGMA, SURFACE, cat_colors,
                       dead_fraction, deadzone, legend, noise_floor, style, style_colorbar)
from plot_nqs import CP_FACTOR, Run, centered, mask_origin, shell_table
from plot_hd_plane import DEFAULT_NOISE, QUANTITIES, symmetrize, symmetrize_err
from plot_pairing_map import AT, CHANNELS, phi

#: the rows, as (channel keys drawn together, row title).  d and s are one channel each;
#: the two p components share a row because C_4 makes them one number with a check in it.
ROWS = [(("d",),        r"$d_{x^2-y^2}$"),
        (("s",),        r"extended $s$  (control)"),
        (("px", "py"),  r"$p_x$ (solid), $p_y$ (dashed)  --  $S_z=0$ triplet")]

#: the sweeps this draws, as mode -> (manifest field, axis label, panel title).  A run's
#: mode says which of the two couplings it turned on, and the field is where each system
#: records it.  Both are attractions, i.e. negative, and are drawn against their magnitude
#: so the axis runs from the plain Hubbard point outwards (see `magnitudes`).
MODES = {"V":  ("V",  r"$|V|/t$",     r"$V$"),
         "Vd": ("Vd", r"$|V^{d}|/t$", r"$V^{d}$")}

#: the map pages, as (`plot_hd_plane.QUANTITIES` key, page name, the flag that drops it,
#: the suffix of its --png file).  Each is drawn with that module's own measuring
#: function, so a cell here is the cell that run's own page shows.
MAP_PAGES = [("hd",   "hole-doublon maps", "maps",      "_hd"),
             ("spin", "spin maps",         "spin_maps", "_spin")]

#: the page title's lead-in, per quantity: the symbol in QUANTITIES is the formula, this
#: is what to call it
MAP_TITLE = {"hd": "hole-doublon asymmetry", "spin": "spin correlation",
             "charge": "charge correlation"}


def build_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--states", type=Path, default=HERE / "states")
    p.add_argument("--results", type=Path, default=HERE / "results")
    p.add_argument("--run", default="*", metavar="PATTERN",
                   help="restrict to the V/V^d runs whose name matches (default: all of them)")
    p.add_argument("--pair", choices=("connected", "raw"), default="connected")
    p.add_argument("--cp_factor", type=float, default=CP_FACTOR)
    p.add_argument("--at", choices=tuple(AT), default="long",
                   help="what the curves quote: 'long' the order parameter Phi off the "
                        "|r| >= L/2 shells, 'nn' the nearest-neighbour pair correlation "
                        "itself (default: long)")
    p.add_argument("--phi_floor", type=float, default=0.01,
                   help="Phi below this counts as no order: the y axis starts here and the "
                        "line is drawn at it (default: 0.01).  --phi_floor 0 draws everything. "
                        "Ignored with --at nn, which quotes a signed correlation and not an "
                        "amplitude")
    p.add_argument("--share", choices=("all", "row", "none"), default="all",
                   help="which panels share a y scale: 'all' puts every channel and both "
                        "couplings on one, so d can be read against its controls directly; "
                        "'row' gives each channel its own, which magnifies a control that is "
                        "only noise; 'none' lets every panel autoscale (default: all)")
    p.add_argument("--maps", action=argparse.BooleanOptionalAction, default=True,
                   help="the hole-doublon displacement map page, one sheet with a row per "
                        "doping and coupling (default: on)")
    p.add_argument("--spin_maps", "--spin-maps", action=argparse.BooleanOptionalAction,
                   default=True, dest="spin_maps",
                   help="the spin correlation map page, laid out the same way: what the "
                        "antiferromagnet is doing while Phi moves (default: on)")
    p.add_argument("--spin", choices=("full", "zz"), default="zz",
                   help="the spin page's estimator: 'zz' is 3 <S^z S^z> over every reference "
                        "site, 'full' adds the spin-flip part, which is measured for the four "
                        "centre references alone and is much noisier (default: %(default)s)")
    p.add_argument("--subtract", choices=("fixed_n", "plain"), default="fixed_n",
                   help="how the disconnected part of each species correlation is taken, as in "
                        "plot_hd_plane.py (default: fixed_n)")
    p.add_argument("--symmetrize", choices=("c4v", "reflections", "none"), default="none",
                   help="symmetry the maps are averaged over.  The default is none, which is "
                        "what the V and V^d sweeps are read with everywhere else: the question "
                        "is what the interaction does to the shape of the correlations, and a "
                        "rotation average is exactly what would hide it")
    p.add_argument("--noise", type=float, default=None, metavar="SIGMA",
                   help="width of the neutral band a map colour scale holds around zero, in "
                        "units of that sheet's typical error bar; 0 turns it off.  The default "
                        "is the quantity's own, as in plot_hd_plane.py: "
                        f"{DEFAULT_NOISE!r}, falling back to {NOISE_SIGMA:g}")
    p.add_argument("--clip", type=float, default=100.0,
                   help="percentile of |value| the map colour scale saturates at; lower it if "
                        "one outlying point flattens every other cell")
    p.add_argument("--map_scale", choices=("all", "row"), default="all",
                   help="which maps share a colour scale: 'all' puts every doping and both "
                        "couplings on one, so a paler map really is a smaller asymmetry "
                        "across the whole page; 'row' gives each sweep its own scale and its "
                        "own colourbar, which shows a sweep's own trend at the cost of the "
                        "comparison between them (default: all)")
    # summary_pdf.py-style flags, so this can become a page of a bundle later
    p.add_argument("--keep_open", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--png", action=argparse.BooleanOptionalAction, default=False,
                   help="also write the figure as its own PNG beside the PDF (default: off -- "
                        "the PDF is the deliverable and a PNG would be a second copy)")
    p.add_argument("--out", type=Path, default=None,
                   help="the PDF to write (default: <outdir>/summary_V.pdf)")
    p.add_argument("--outdir", type=Path, default=HERE / "figures")
    p.add_argument("--dpi", type=int, default=200)
    return p


def pick_runs(args):
    """{(L, Ne): {mode: (dir, manifest)}} -- the V and V^d sweep of every doping measured.

    A doping redone at a bigger budget leaves two runs of the same mode behind, and the
    abandoned one is usually the shorter: the one kept is the one with the most points
    that actually have a pair file, with the chain count as the tie-break."""
    found = {}
    for path in sorted(args.states.glob("fNQS_*/foundation.json")):
        name = path.parent.name
        if not (fnmatch.fnmatch(name, args.run) or fnmatch.fnmatch(name, f"*{args.run}*")):
            continue
        manifest = json.loads(path.read_text())
        mode = manifest.get("mode")
        if mode not in MODES:
            continue
        runs = [Run(s["stem"], args.results, args.states) for s in manifest["systems"]]
        measured = sum(r.has(f"{CHANNELS['d'][0]}_pair") for r in runs)
        if not measured:
            print(f"  {name}: no pair file for any of its {len(runs)} points -- skipped")
            continue
        key = (runs[0].L, runs[0].Ne)
        rank = (measured, manifest.get("N_mc_per_system", 0))
        if rank > found.get(key, {}).get(mode, (None, None, (-1, -1)))[2]:
            found.setdefault(key, {})[mode] = (path.parent, manifest, rank)
    return found


def magnitudes(x, mode):
    """the sweep's coupling as the strength |V| it is, increasing away from zero.

    Every sweep here is an *attraction*, so the signed values run 0, -0.1, ... -1 and a
    plot against them reads right to left.  |V| turns that round without changing a
    number.  A sweep that ever carries both signs is a different figure -- the two
    branches would land on top of each other -- so there the signed value is kept."""
    nonzero = x[x != 0.0]
    if nonzero.size and (nonzero > 0).any() and (nonzero < 0).any():
        print(f"  {mode}: both signs in the sweep -- drawn against the signed coupling, "
              "not |V|, so the two branches stay apart")
        return x, False
    return np.abs(x), True


def curve(manifest, mode, args):
    """(couplings, {channel: (values, errors)}, baseline mask) of one sweep.

    The values are read through `plot_pairing_map.phi`, so they are the numbers that
    run's own page carries and there is one implementation of Phi."""
    field = MODES[mode][0]
    # ordered by what is plotted, so the line joins the points along the axis and not
    # along the signed coupling it was swept as
    folded, _ = magnitudes(np.array([s[field] for s in manifest["systems"]], dtype=float), mode)
    systems = [s for _, s in sorted(zip(folded, manifest["systems"]), key=lambda p: p[0])]
    x = np.sort(folded)
    #: a baseline system has every coupling at zero, so its stem carries none and the two
    #: sweeps of one doping share the file.  Marked, not dropped: it is a real point.
    base = np.array([all(s[f] == 0.0 for f in ("tprime", "tn", "V", "Vd")) for s in systems])
    keys = [k for row in ROWS for k in row[0]]
    value = {c: np.full(x.size, np.nan) for c in keys}
    error = {c: np.full(x.size, np.nan) for c in keys}
    #: points a pair file was read for.  An undefined Phi is a measured point with no
    #: order, which must not draw the same as a point the job has not reached.
    seen = np.zeros(x.size, dtype=bool)
    tables = None
    for i, s in enumerate(systems):
        run = Run(s["stem"], args.results, args.states)
        if not run.has(f"{CHANNELS['d'][0]}_pair"):
            continue
        if tables is None:
            # both orientations of the shell table: s and d may be averaged across the
            # x <-> y reflection, p_x and p_y may not (plot_pairing_map.CHANNELS)
            tables = {swap: shell_table(*run.shape, swap=swap) for swap in (True, False)}
        seen[i] = True
        for c in keys:
            if run.has(f"{CHANNELS[c][0]}_pair"):
                value[c][i], error[c][i] = phi(run, c, args, tables)
    return x, value, error, base, seen


def quantity_maps(manifest, mode, args, quantity):
    """(couplings, [map or None], [error or None]) -- one sweep's sheet of one correlation.

    The map is `plot_hd_plane`'s, whichever quantity is asked for -- the hole-doublon
    asymmetry or the spin correlation -- centred with r = 0 blanked and measured by that
    module's own function, so a cell here is the cell that run's page shows.  A point
    whose files are missing comes back as None rather than as a zero map, which would
    draw as a resolved absence of correlation."""
    field = MODES[mode][0]
    folded, _ = magnitudes(np.array([s[field] for s in manifest["systems"]], dtype=float), mode)
    systems = [s for _, s in sorted(zip(folded, manifest["systems"]), key=lambda p: p[0])]
    x = np.sort(folded)
    needs, measure = QUANTITIES[quantity][0], QUANTITIES[quantity][1]
    maps, errors, table = [], [], None
    for s in systems:
        run = Run(s["stem"], args.results, args.states)
        if not all(run.has(name) for name in needs):
            maps.append(None), errors.append(None)
            continue
        if table is None:
            table = shell_table(*run.shape, swap=args.symmetrize == "c4v")
        value, err, _, _ = measure(run, args)
        if args.symmetrize != "none":
            value, err = symmetrize(value, table), symmetrize_err(err, table)
        maps.append(centered(mask_origin(value)))
        errors.append(err)
    return x, maps, errors


def map_sheet(found, dopings, modes, args, quantity):
    """a map page: a row of one correlation's maps per doping and coupling.

    The rows are the comparison this page is for -- the same correlation at two dopings
    and under the two attractions -- so by default they share one colour scale and one
    neutral band, and a paler map is a weaker correlation wherever it sits on the page.

    There is deliberately no (pi, pi) panel over the sheet, for either quantity: the
    sheets are here to be read against the Phi page and against each other, and the
    staggered sums over these sweeps are `plot_hd_plane.py`'s own figure, where the
    sweep's layout and the per-cell errors are what that panel is built on."""
    rows = [(key, mode) for key in dopings for mode in modes if mode in found[key]]
    sheets = {r: quantity_maps(found[r[0]][r[1]][1], r[1], args, quantity) for r in rows}
    sigma = args.noise if args.noise is not None else DEFAULT_NOISE.get(quantity, NOISE_SIGMA)
    # the columns are |V|, shared by every row: the sweeps are the same grid, and a column
    # that meant a different coupling strength in each row could not be read down
    columns = sorted({round(float(v), 6) for x, _, _ in sheets.values() for v in x})
    if not columns:
        return None

    #: scale group -> the rows on it.  One group over the page, or one per row.
    groups = ([rows] if args.map_scale == "all" else [[r] for r in rows])
    scale, group_of = {}, {}
    for gi, group in enumerate(groups):
        group_of.update({r: gi for r in group})
        stack = [m for r in group for m in sheets[r][1] if m is not None]
        errs = [e for r in group for e in sheets[r][2] if e is not None]
        if not stack:
            continue
        # flattened, not stacked: the dopings on this page need not share a lattice
        # size -- an L=8 run sits beside an L=12 one -- and the percentile is over
        # every cell of every map either way, so this is the same number when they do
        vmax = float(np.nanpercentile(
            np.concatenate([np.abs(np.asarray(m)).ravel() for m in stack]),
            args.clip)) or 1.0
        # the band the statistics cannot resolve, painted flat so it does not read as
        # structure.  It is built into the colormap, so the colourbar stays linear
        dead = noise_floor(np.concatenate([e.ravel() for e in errs]), sigma)
        for r in group:
            scale[r] = (vmax, deadzone(DIV, *dead_fraction(dead, -vmax, vmax, 0.0)), dead)

    fig = plt.figure(figsize=(1.3 * len(columns) + 3.4, 1.3 * len(rows) + 1.9),
                     layout="constrained", facecolor=SURFACE)
    fig.set_constrained_layout_pads(hspace=0.015, wspace=0.015)
    gs = fig.add_gridspec(len(rows), len(columns), hspace=0.015, wspace=0.015)
    bars, missing = {}, 0
    for r, row in enumerate(rows):
        (L, Ne), mode = row
        x, maps, _ = sheets[row]
        vmax, cmap, _ = scale.get(row, (1.0, DIV, 0.0))
        at = {round(float(v), 6): m for v, m in zip(x, maps)}
        for c, value in enumerate(columns):
            ax = fig.add_subplot(gs[r, c])
            ax.set_xticks([]), ax.set_yticks([])
            for side in ax.spines.values():
                side.set(color="#d8d7d3", linewidth=0.6)
            m = at.get(value)
            if m is None:
                ax.set_facecolor(SURFACE)
                missing += 1
                continue
            im = ax.imshow(m.T, origin="lower", cmap=cmap, vmin=-vmax, vmax=vmax,
                           interpolation="nearest")
            bars.setdefault(group_of[row], (im, []))[1].append(ax)
            if r == len(rows) - 1:
                ax.set_xlabel(f"{value:g}", fontsize=8, color=INK_MUTED, labelpad=4)
            if c == 0:
                ax.set_ylabel(f"$L={L}$, $N_e={Ne}$\n{MODES[mode][2]}", fontsize=8.5,
                              color=INK, rotation=0, ha="right", va="center", labelpad=10)
    # one colourbar per scale group: shared, that is one for the page
    for im, axs in bars.values():
        cb = style_colorbar(fig.colorbar(im, ax=axs, fraction=0.03, pad=0.01, shrink=0.75))
        cb.set_label(QUANTITIES[quantity][2], color=INK_MUTED, fontsize=10)
    fig.supxlabel(r"$|V|/t$ resp. $|V^{d}|/t$  --  each row's own coupling",
                  fontsize=10, color=INK)
    _, _, dead = scale.get(rows[0], (1.0, DIV, 0.0))
    fig.suptitle(
        MAP_TITLE.get(quantity, quantity) + "   |   " + QUANTITIES[quantity][2]
        + ("" if quantity != "spin" else
           (r"   |   $3\langle S^zS^z\rangle$, every reference" if args.spin == "zz"
            else r"   |   full $\langle\mathbf{S}\cdot\mathbf{S}\rangle$, 4 centre references"))
        + r"   |   each cell is one point's displacement map, $r=0$ blanked, "
        r"$r_x$ across and $r_y$ up within a cell"
        + ("   |   not symmetrized" if args.symmetrize == "none" else
           f"   |   averaged over {args.symmetrize}")
        + (f"   |   one colour scale for the page" if args.map_scale == "all" else
           "   |   a colour scale per row: paler is smaller only *within* a row")
        + ("" if not (sigma and dead) else
           f"   |   flat band $\\pm{dead:.1e}$ = {sigma:g}$\\sigma$, "
           "what the chains cannot resolve")
        + ("" if not missing else f"   |   {missing} point(s) not measured (empty)"),
        fontsize=8.5, color=INK_MUTED, y=1.0 + 2.0 / fig.get_figheight() / 10)
    return fig


def main(args):
    found = pick_runs(args)
    if not found:
        raise SystemExit(f"no V or V^d foundation run under {args.states} has a pair file yet")
    dopings = sorted(found, key=lambda k: (1.0 - k[1] / k[0] ** 2, k))
    modes = [m for m in MODES if any(m in found[d] for d in dopings)]
    floor = args.phi_floor if args.at == "long" else 0.0

    data = {}
    for key in dopings:
        for mode in modes:
            if mode in found[key]:
                data[key, mode] = curve(found[key][mode][1], mode, args)

    # Colour is the *doping*, marker is the run: L=8 N_e=50 and L=12 N_e=112 are the
    # same doping to three decimals (delta = 0.219 and 0.222), and what the pair is
    # here to show is the finite-size comparison at that doping.  Giving them one
    # colour and two markers puts that comparison in front of the eye; giving them two
    # colours would hide it among the other dopings.
    delta_of = lambda key: round(1.0 - key[1] / key[0] ** 2, 2)
    deltas = sorted({delta_of(k) for k in dopings})
    palette = cat_colors(len(deltas))
    colour_of = {k: palette[deltas.index(delta_of(k))] for k in dopings}
    marker_of = {}
    for d in deltas:
        for i, k in enumerate([k for k in dopings if delta_of(k) == d]):
            marker_of[k] = MARKERS[i % len(MARKERS)]
    fig, axes = plt.subplots(len(ROWS), len(modes), squeeze=False,
                             figsize=(5.4 * len(modes), 3.5 * len(ROWS)),
                             layout="constrained", facecolor=SURFACE)
    no_order = 0
    for r, (keys, row_title) in enumerate(ROWS):
        for m, mode in enumerate(modes):
            ax = axes[r][m]
            for k, key in enumerate(dopings):
                if (key, mode) not in data:
                    continue
                L, Ne = key
                x, value, error, base, seen = data[key, mode]
                label = rf"$L={L}$, $N_e={Ne}$  ($\delta={1.0 - Ne / L ** 2:.3f}$)"
                for j, c in enumerate(keys):
                    y, e = value[c], error[c]
                    ax.errorbar(x, y, yerr=e, color=colour_of[key], lw=1.7,
                                ls="-" if j == 0 else (0, (4, 2)),
                                marker=marker_of[key], ms=6.5, mew=1.3,
                                capsize=3, elinewidth=1.1,
                                # one legend for the figure, in the first panel: the curves
                                # are the same dopings in every panel, and the row title
                                # already says which line style is which p component
                                label=label if (r, m, j) == (0, 0, 0) else None)
                    # the baseline point drawn hollow over its own marker: the two columns
                    # meet there because it is literally one file, not because they agree
                    ax.plot(x[base], y[base], ls="none", marker=marker_of[key],
                            ms=6.5, mfc=SURFACE, mec=colour_of[key], mew=1.3, zorder=5)
                    # measured, but <C_p> came out non-positive: no order, not no run
                    gone = seen & ~np.isfinite(y)
                    no_order += int(gone.sum())
                    ax.plot(x[gone], np.full(gone.sum(), floor), ls="none", marker="x",
                            ms=5.5, mew=1.3, color=colour_of[key], alpha=0.85, zorder=4)
            if floor > 0:
                ax.axhline(floor, color=INK_MUTED, lw=1.0, ls=(0, (2, 3)))
            else:
                ax.axhline(0, color=GRID, lw=1.2)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.set_title(row_title + "   |   " + MODES[mode][2],
                         fontsize=9.5, color=INK, pad=6)
            if r == len(ROWS) - 1:
                ax.set_xlabel(MODES[mode][1])
            if m == 0:
                ax.set_ylabel(AT[args.at][0])
            style(ax)

    # one y scale, so the controls are read against d rather than magnified into a signal
    # of their own.  The bottom is *not* the floor: a control channel lives below it by
    # construction, so starting the axis there cuts off the very points the s and p rows
    # exist to show, and leaves them as a row of arrows along the bottom edge.  Phi is
    # the square root of a positive <C_p>, so no value is below zero and a small strip
    # under it is enough to show the floor crosses and a bar on its way down.
    #
    # The top is taken from the points rather than from matplotlib's autoscale, which
    # would hand the whole figure to a single bar: a control channel can come back with
    # sigma an order of magnitude over its own value -- that bar says the point is noise,
    # not that Phi reaches there -- so an error bar is only allowed to set the scale as
    # far as its own value. The bars themselves are drawn in full; they just run off.
    def extent(ax_keys):
        top = 0.0
        for (key, mode), (x, value, error, base, seen) in data.items():
            if mode not in modes:
                continue
            for c in ax_keys:
                v, e = value[c], np.nan_to_num(error[c])
                ok = np.isfinite(v)
                top = max([top, *(v[ok] + np.minimum(e[ok], v[ok]))])
        return top * 1.12 if top > 0 else 1.0

    if args.share == "all":
        groups = [(axes.ravel().tolist(), [k for row in ROWS for k in row[0]])]
    elif args.share == "row":
        groups = [(list(axes[r]), ROWS[r][0]) for r in range(len(ROWS))]
    else:
        groups = []
    for group, ax_keys in groups:
        hi = extent(ax_keys)
        for ax in group:
            # one bottom for the whole group, not each axis's own autoscale: the point
            # of --share is that every panel is on one scale, and Phi >= 0 means the
            # strip below zero only ever has to hold the floor crosses.  The bars that
            # reach past it run off, as the ones past `hi` already do
            ax.set_ylim(-0.04 * hi, hi)

    legend(axes[0][0], loc="upper left", ncol=1)

    chains = {found[key][mode][1]["N_mc_measure"] for key in dopings
              for mode in modes if mode in found[key]}
    fig.suptitle(
        f"{len(dopings)} doping(s) x {len(modes)} coupling(s)   |   " + AT[args.at][2]
        + rf",  $C_p = {args.cp_factor:g}P(\mathbf{{r}})$, {args.pair}"
        + ("" if not (floor > 0) else
           f"   |   dotted line = the no-order floor $\\Phi = {floor:g}$")
        + ("" if not no_order else
           f"   |   x on that line = measured, $\\langle C_p\\rangle \\leq 0$: no order "
           f"({no_order} point(s))")
        + "   |   hollow marker = the $V = V^d = 0$ baseline, one shared file in both columns"
        + ("   |   " + ", ".join(f"{c} chains per point" for c in sorted(chains))),
        fontsize=8.5, color=INK_MUTED, y=1.0 + 2.5 / fig.get_figheight() / 10)

    # the map pages: the same dopings and couplings as maps rather than as one number each
    pages = [("phi", fig, "")]
    for quantity, name, flag, suffix in MAP_PAGES:
        if not getattr(args, flag):
            continue
        sheet = map_sheet(found, dopings, modes, args, quantity)
        if sheet is None:
            print(f"no {name} page: no run has the files it needs yet")
        else:
            pages.append((name, sheet, suffix))

    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.out or args.outdir / "summary_V.pdf"
    with PdfPages(out) as pdf:
        for _, page, _ in pages:
            pdf.savefig(page, dpi=args.dpi, facecolor=SURFACE, bbox_inches="tight")
    print(f"-> {out}  ({len(pages)} page(s): {', '.join(n for n, _, _ in pages)})")
    if args.png:
        for _, page, suffix in pages:
            png = out.with_name(out.stem + suffix + ".png")
            page.savefig(png, dpi=args.dpi, facecolor=SURFACE, bbox_inches="tight")
            print(f"-> {png}")
    if not args.keep_open:
        for _, page, _ in pages:
            plt.close(page)

    for key in dopings:
        L, Ne = key
        print(f"L={L}, Ne={Ne}  (delta={1.0 - Ne / L ** 2:.3f})")
        for mode in modes:
            if (key, mode) not in data:
                print(f"  {mode:2s}: no run")
                continue
            x, value, error, base, seen = data[key, mode]
            print(f"  {mode:2s}: {int(seen.sum())}/{x.size} points measured")
            for i in np.argsort(x):
                if not seen[i]:
                    continue
                cells = "  ".join(
                    f"{c}=" + ("  none  " if not np.isfinite(value[c][i])
                               else f"{value[c][i]:.4f}+-{error[c][i]:.4f}")
                    for c in [k for row in ROWS for k in row[0]])
                print(f"    |{MODES[mode][0]}|={x[i]:.1f}{'  (baseline)' if base[i] else '':12s}"
                      f"  {cells}")
    return out


if __name__ == "__main__":
    main(build_args().parse_args())
