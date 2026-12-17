#!/usr/bin/env python
# --------------------------------------------------------------------------- #
# A copy of ~/FH+V_AFQMC/fNQS/plotting_scripts/plot_hole_spin.py, taken on 2026-12-14, so
# that this directory draws its own figures without that tree on sys.path.  Here
# the scripts' HERE is fNQS_twists/ -- its own states/, results/ and figures/ --
# and HERE.parent is Tachys/, which carries plotstyle.py and NQS/plot_nqs.py.
# The two copies are independent from here on: a change wanted in both has to be
# made in both.
# --------------------------------------------------------------------------- #
"""The hole-conditioned spin correlations across a foundation sweep.

``observables.py`` measures four hole-spin geometries at every parameter point --
the two one-hole ones (``nhSS_d11``, ``nhSS_d10``) and the two two-hole ones
(``nhnhSS_1``, ``nhnhSS_2``) -- but nothing in ``fNQS`` drew them: the figure that
does, ``NQS/plot_nqs.hole_spin_figure``, compares a handful of separate runs at
one Hamiltonian each.  This is the sweep version, laid out the way
``plot_hd_plane.py`` lays out its maps: one column per geometry, and within a
column the run's own sweep -- a line along the swept parameter for a one-parameter
run (``V``, ``Vd``), a heatmap of the plane for a two-parameter one (``hopping``).

The estimator is ``plot_nqs.hole_spin`` itself, not a copy of it, so a geometry is
reduced here exactly as it is there.  Both rows drawn here are *per hole*: the
hole-spin correlation divided by the density factor of its own geometry, which is
<n_h> for the one-hole geometries and <n_h1 n_h2> for the two-hole ones,

    bare       <n_h S_i.S_j> / <n_h>          the bond seen only where the hole
                                              (or the hole pair) is sitting
    connected  <n_h S_i.S_j>_c / <n_h>        the same, with the trivial density
                                              factors taken back out -- for one
                                              hole <n_h S.S> - <n_h><S.S>, for two
                                              the full four-point cumulant

Dividing by the density factor is what makes a point comparable to its neighbours
in the sweep: the raw correlation carries <n_h>, which moves with the parameter on
its own, so an undivided cumulant mixes how much the hole changes the bond with
how often the geometry occurs at all.  The unconditioned <S_i.S_j> is not drawn --
it is the ``spin`` page's quantity, and at these statistics it would only set the
scale of a panel whose point is the ratio.

Why it is worth a page of the summary
    This is the magnetic-polaron question across the sweep.  A hole in an
    antiferromagnet frustrates the bonds it touches, so the conditioned bond is
    normally *weaker* than the bare one and the cumulant is positive (less
    negative <S.S>).  Where an attraction binds the holes instead, the two-hole
    geometries can come out stronger than the bare bond, because a bound pair
    keeps its frustration out of the spin background -- so the sign of the
    two-hole cumulant, read along V or across the (t', t_n) plane, is a direct
    read of whether the holes are pairing or merely sitting next to each other.
    The one-hole geometries are the reference the two-hole ones are read against.

Each file holds one entry per placement of the geometry on the lattice, which on
the torus are the same number measured many times; ``hole_spin`` averages them,
and averages their errors rather than adding them in quadrature, because the
placements share the Monte Carlo samples.

    python plot_hole_spin.py                      # the newest run
    python plot_hole_spin.py --run '*Vd*Ne56*'
    python plot_hole_spin.py --rows connected
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPTS = Path(__file__).resolve().parent     # this folder: the sibling plotting scripts
HERE = SCRIPTS.parent                         # fNQS/: states/, results/ and figures/ live there
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "NQS"))
from plotstyle import (DIV, GRID, INK, INK_MUTED, MARKERS, NOISE_SIGMA, SEQ, SURFACE, cat_colors,
                       cell_grid, dead_fraction, deadzone, grid_interpolation, noise_floor,
                       style, style_colorbar)
from plot_nqs import HOLE_SPIN, Run, hole_spin, line_panel
from sweep_layout import cell_of, find_run, grid_shape, sweep_axes

#: row key -> (index into ``ratios``' pair, the numerator's symbol).  The denominator is
#: the geometry's own density factor, written <n_h> here for both: for the two-hole
#: geometries it is really <n_h1 n_h2>, which the panel titles already distinguish.
ROWS = {
    "bare": (0, r"$\langle @n@\,\mathbf{S}_i\!\cdot\!\mathbf{S}_j\rangle /"
                r"\langle @n@\rangle$"),
    "connected": (1, r"$\langle @n@\,\mathbf{S}_i\!\cdot\!\mathbf{S}_j\rangle_c /"
                     r"\langle @n@\rangle$"),
}
DEFAULT_ROWS = list(ROWS)

#: the density a geometry conditions on, by hole count -- what ``@n@`` stands for in ROWS.
#: A label is written with the factor its own panels actually carry, so the two-hole
#: columns say <n_h1 n_h2> rather than borrowing the one-hole <n_h>.
DENSITY = {1: r"n_h", 2: r"n_{h_1} n_{h_2}"}

#: the dead band these maps default to, in typical error bars -- wider than the
#: ``NOISE_SIGMA`` the other pages use.  A hole-conditioned bond is a ratio of two noisy
#: four-point estimators, so its cell-to-cell scatter is larger than a density map's at
#: the same number of chains; at 2 sigma enough of that scatter still takes a colour to
#: read as structure.  A more generous band says plainly where the chains have nothing.
HOLE_SPIN_SIGMA = 3.0


def row_symbol(key, holes):
    """the row's quantity, written with the density factor of a geometry of `holes` holes"""
    return ROWS[key][1].replace("@n@", DENSITY[holes])


#: geometry -> (hole sites, spin sites) on the integer lattice: one placement of the
#: geometry, which is what the sketch above each column draws.  Every placement on the
#: torus is equivalent and ``hole_spin`` averages over all of them; this is simply the
#: representative, written with the two-hole ones' holes on the x axis and on the
#: plaquette diagonal respectively.
CONFIGURATIONS = {
    "nhSS_d11": ([(0, 0)], [(1, 0), (0, 1)]),
    "nhSS_d10": ([(0, 0)], [(1, 0), (1, 1)]),
    "nhnhSS_1": ([(0, 0), (3, 0)], [(1, 0), (2, 0)]),
    "nhnhSS_2": ([(0, 0), (1, 1)], [(1, 0), (0, 1)]),
}

#: the squared distances ``observables.py``'s masks impose, as (a, b, d^2) over each
#: geometry's own ``holes + spins`` list -- so the indices are (h, s1, s2) for the
#: one-hole geometries and (h1, h2, s1, s2) for the two-hole ones, exactly the axis
#: numbering ``calculate_holeholespinspincorrs`` uses.  ``verify_configurations``
#: checks the sketches against these, so a sketch that drifts away from the estimator
#: is an error rather than a convincing picture of the wrong thing.
CONSTRAINTS = {
    "nhSS_d11": ((0, 1, 1), (0, 2, 1), (1, 2, 2)),
    "nhSS_d10": ((0, 1, 1), (0, 2, 2), (1, 2, 1)),
    "nhnhSS_1": ((0, 1, 9), (2, 3, 1), (2, 0, 1), (3, 1, 1), (2, 1, 4), (3, 0, 4)),
    "nhnhSS_2": ((0, 1, 2), (2, 3, 2), (2, 0, 1), (3, 1, 1), (2, 1, 1), (3, 0, 1)),
}


def verify_configurations():
    """every sketched placement really does satisfy its geometry's distance mask"""
    for name, (holes, spins) in CONFIGURATIONS.items():
        pts = holes + spins
        for a, b, d2 in CONSTRAINTS[name]:
            got = (pts[a][0] - pts[b][0]) ** 2 + (pts[a][1] - pts[b][1]) ** 2
            if got != d2:
                raise AssertionError(f"{name}: sketch has |p{a} - p{b}|^2 = {got}, "
                                     f"but observables.py asks for {d2}")


def sketch_panel(ax, name, colour):
    """the geometry itself: the lattice patch it lives on, its holes and its measured bond.

    An open circle is a hole -- a hole is an absence, so it is drawn as one -- and the
    two filled circles joined by the heavy line are the spins whose <S_i.S_j> the column
    measures.  The patch is the geometry's bounding box with one site of margin, so the
    four sketches are drawn to the same scale and the two-hole ones really do look
    further apart than the one-hole ones.
    """
    holes, spins = CONFIGURATIONS[name]
    pts = holes + spins
    x0, x1 = min(p[0] for p in pts) - 1, max(p[0] for p in pts) + 1
    y0, y1 = min(p[1] for p in pts) - 1, max(p[1] for p in pts) + 1
    for x in range(x0, x1 + 1):
        ax.plot([x, x], [y0, y1], color=GRID, lw=0.9, zorder=0, solid_capstyle="round")
    for y in range(y0, y1 + 1):
        ax.plot([x0, x1], [y, y], color=GRID, lw=0.9, zorder=0, solid_capstyle="round")
    ax.plot([spins[0][0], spins[1][0]], [spins[0][1], spins[1][1]],
            color=colour, lw=2.6, zorder=2, solid_capstyle="round")
    ax.scatter([p[0] for p in spins], [p[1] for p in spins], s=80, color=colour,
               edgecolor=SURFACE, linewidth=1.0, zorder=3)
    ax.scatter([p[0] for p in holes], [p[1] for p in holes], s=110, facecolor=SURFACE,
               edgecolor=INK, linewidth=1.7, zorder=3)
    ax.set_xlim(x0 - 0.35, x1 + 0.35), ax.set_ylim(y0 - 0.35, y1 + 0.35)
    ax.set_aspect("equal")
    ax.set_axis_off()


def density_factor(run, name, holes):
    """(<n_h>, its error) for a geometry -- <n_h1 n_h2> for the two-hole ones.

    The row ``hole_spin`` divides by to make its conditioned bond, read off the
    same file and reduced the same way (the placements averaged, their errors
    averaged rather than added), so that dividing the cumulant by it here is
    consistent with the conditioned ratio drawn beside it.
    """
    a = run.array(name)
    if holes == 1:                      # [v, v_var, n_h, n_h_var, SS, SS_var]
        return float(a[2].mean()), float(run.err(a[3]).mean())
    res, var = a                        # row 1 is <n_h1 n_h2>
    return float(res[1].mean()), float(run.err(var[1]).mean())


def ratios(run, name, holes):
    """((bare, err), (connected, err)) -- both per hole, i.e. divided by <n_h>.

    ``hole_spin`` already returns the bare ratio; the cumulant comes back
    undivided, so it is normalised here with the same first-order propagation for
    a ratio that ``hole_spin`` uses, treating numerator and denominator as
    independent.  They are not -- they are two estimators on one set of samples --
    so this is the scale of the error rather than the error, as everywhere here.
    """
    _, bare, conn = hole_spin(run, name, holes)
    nh, nh_err = density_factor(run, name, holes)
    value = conn[0] / nh
    err = np.sqrt(conn[1] ** 2 / nh ** 2 + conn[0] ** 2 * nh_err ** 2 / nh ** 4)
    return bare, (value, float(err))


def collect(systems, results, states, x_axis, y_axis):
    """{geometry: {cell: (bare, connected)}}, the electron count, and the points read.

    A geometry whose file is missing for a system is simply absent from that
    system's entry, so a run still being measured draws the points it has -- the
    same rule the rest of these scripts follow.
    """
    data = {name: {} for name, _, _ in HOLE_SPIN}
    Ne, L, seen = None, None, set()
    for s in systems:
        run = Run(s["stem"], results, states)
        for name, holes, _ in HOLE_SPIN:
            if not run.has(name):
                continue
            data[name][cell_of(s, x_axis, y_axis)] = ratios(run, name, holes)
            Ne, L, _ = run.Ne, run.L, seen.add(s["stem"])
    return {k: v for k, v in data.items() if v}, Ne, L, len(seen)


def scale_for(values, errs, noise):
    """(colormap, vmin, vmax, dead band) for one row of heatmaps, shared by its geometries.

    A row whose values straddle zero gets the diverging map centred on zero, with
    the neutral band ``plot_hd_plane`` uses: a cell inside the typical error bar is
    painted as zero rather than left to form a pattern the chains do not support.
    A row that keeps one sign -- the conditioned bond usually does, an
    antiferromagnet's <S.S> being negative everywhere -- gets the sequential map
    over its own range instead, since half a diverging scale would be spent on
    values that do not occur.
    """
    lo, hi = float(min(values)), float(max(values))
    if not lo < 0 < hi:
        return SEQ, lo, hi, 0.0
    vmax = max(abs(lo), abs(hi))
    dead = noise_floor(np.asarray(errs, dtype=float), noise)
    return deadzone(DIV, *dead_fraction(dead, -vmax, vmax, 0.0)), -vmax, vmax, dead


def plane_panel(ax, values, tps, tns, x_axis, y_axis, cmap, vmin, vmax, smooth=True):
    """one geometry's sweep as a heatmap of the (x, y) plane, with the value in every cell.

    The twin of ``plot_hd_plane.peak_panel``'s two-parameter branch: 121 error bars
    are not a readable surface, so the per-cell numbers are printed and the typical
    error is quoted once on the row's colorbar.
    """
    grid = np.full((len(tns), len(tps)), np.nan)
    for (i, j), (v, _) in values.items():
        grid[j, i] = v
    im = ax.imshow(grid, origin="lower", cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax,
                   interpolation=grid_interpolation(grid, smooth))
    for (j, i), v in np.ndenumerate(grid):
        if np.isfinite(v):
            r, g, b, _ = im.cmap(im.norm(v))
            ax.text(i, j, f"{v:+.3f}", ha="center", va="center", fontsize=5.5,
                    color=INK if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.55 else SURFACE)
        else:
            ax.add_patch(plt.Rectangle((i - .5, j - .5), 1, 1, fill=False, hatch="////",
                                       lw=0, edgecolor=INK_MUTED, alpha=0.5))
    ax.set_xticks(range(len(tps)), [f"{v:g}" for v in tps], fontsize=7)
    ax.set_yticks(range(len(tns)), [f"{v:g}" for v in tns], fontsize=7)
    ax.set_xlabel(x_axis[1]), ax.set_ylabel(y_axis[1])
    ax.xaxis.label.set_color(INK_MUTED), ax.yaxis.label.set_color(INK_MUTED)
    ax.grid(False)
    style(ax)
    cell_grid(ax, len(tps), len(tns))
    return im


def report(data, tps, tns, x_axis, y_axis):
    """the numbers behind the figure, one line per geometry per point"""
    print("hole-conditioned spin correlations:")
    for name, holes, label in HOLE_SPIN:
        if name not in data:
            continue
        print(f"  {name} ({label.replace(chr(10), ', ')}):")
        for (i, j), (bare, conn) in sorted(data[name].items()):
            where = ((f"{x_axis[0]}={tps[i]:g}" if x_axis else "")
                     + (f", {y_axis[0]}={tns[j]:g}" if y_axis else ""))
            print(f"    {where:28} bare/n {bare[0]:+.5f} +- {bare[1]:.5f},  "
                  f"connected/n {conn[0]:+.6f} +- {conn[1]:.6f}")


def build_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--states", type=Path, default=HERE / "states")
    p.add_argument("--results", type=Path, default=HERE / "results")
    p.add_argument("--run", default="*", metavar="PATTERN",
                   help="the foundation run to draw (default: the newest one)")
    p.add_argument("--rows", nargs="+", choices=list(ROWS), default=DEFAULT_ROWS,
                   help="which quantities get a row, in this order: 'bare' is "
                        "<n_h S.S>/<n_h>, the bond seen where the hole (or the pair) is, "
                        "'connected' is its cumulant over the same <n_h> (default: both)")
    p.add_argument("--noise", type=float, default=HOLE_SPIN_SIGMA, metavar="SIGMA",
                   help="width of the neutral band a diverging colour scale holds around zero, "
                        "in units of the row's typical error bar (default: %(default)g, wider "
                        f"than the {NOISE_SIGMA:g} the other pages use); 0 turns it off.  "
                        "Line panels carry their error bars and are not affected")
    p.add_argument("--smooth", action=argparse.BooleanOptionalAction, default=True,
                   help="interpolate a plane between its parameter points rather than drawing "
                        "hard-edged cells (default: on); the printed numbers are exact either way")
    # summary_pdf.py collects the figures this run opened and writes them as PDF
    # pages, so it asks for them to be left open rather than closed
    p.add_argument("--keep_open", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--png", action=argparse.BooleanOptionalAction, default=True,
                   help="also write this figure as its own PNG (default: on)")
    p.add_argument("--outdir", type=Path, default=HERE / "figures")
    p.add_argument("--dpi", type=int, default=170)
    return p


def main(args):
    model_dir, manifest = find_run(args.states, args.run)
    systems = manifest["systems"]
    x_axis, y_axis = grid_shape(sweep_axes(systems))
    tps = x_axis[2] if x_axis else [None]
    tns = y_axis[2] if y_axis else [None]

    data, Ne, L, n_points = collect(systems, args.results, args.states, x_axis, y_axis)
    if not data:
        raise SystemExit(f"no nhSS/nhnhSS file for any system of {model_dir.name} yet")
    present = [g for g in HOLE_SPIN if g[0] in data]
    report(data, tps, tns, x_axis, y_axis)

    verify_configurations()
    nrows, ncols = len(args.rows), len(present)
    plane = y_axis is not None
    colour = cat_colors(1)[0]

    # a header row of sketches: four columns of error bars all look alike, and the titles
    # alone do not say which geometry is which, so each column is drawn before it is plotted
    panel_h = 0.30 * len(tns) + 2.6 if plane else 3.6
    sketch_h = 1.15
    fig = plt.figure(figsize=(4.6 * ncols, sketch_h + panel_h * nrows),
                     layout="constrained", facecolor=SURFACE)
    gs = fig.add_gridspec(nrows + 1, ncols, height_ratios=[sketch_h] + [panel_h] * nrows)
    for c, (name, _, label) in enumerate(present):
        ax = fig.add_subplot(gs[0, c])
        sketch_panel(ax, name, colour)
        ax.set_title(label.replace("\n", ",  "), fontsize=9, color=INK, pad=4)

    for r, key in enumerate(args.rows):
        idx, _ = ROWS[key]
        if plane:
            # one scale per hole number rather than one for the whole row: the one-hole
            # ratio is <n_h S.S>/<n_h> and the two-hole one <n_h1 n_h2 S.S>/<n_h1 n_h2>,
            # and the two live on different scales, so a common range spends itself on
            # whichever is larger and flattens the other to a single shade.  Within a
            # group the scale is still shared, so a paler geometry there really is a
            # smaller effect than its neighbour.
            scales = {}
            for holes in sorted({h for _, h, _ in present}):
                flat = [(v[idx][0], v[idx][1]) for g in present if g[1] == holes
                        for v in data[g[0]].values()]
                scales[holes] = (*scale_for([v for v, _ in flat], [e for _, e in flat],
                                            args.noise),
                                 float(np.median([e for _, e in flat])))
        axes, ims = {}, {}
        for c, (name, holes, label) in enumerate(present):
            ax = fig.add_subplot(gs[r + 1, c])     # row 0 is the sketches
            axes.setdefault(holes, []).append(ax)
            if plane:
                cmap, vmin, vmax, _, _ = scales[holes]
                ims[holes] = plane_panel(ax, {k: v[idx] for k, v in data[name].items()},
                                         tps, tns, x_axis, y_axis, cmap, vmin, vmax,
                                         args.smooth)
            else:
                cells = sorted(data[name])
                symbol = row_symbol(key, holes)
                entries = [dict(label=symbol, color=colour, marker=MARKERS[0],
                                x=[tps[i] for i, _ in cells],
                                y=[data[name][k][idx][0] for k in cells],
                                yerr=[data[name][k][idx][1] for k in cells])]
                line_panel(ax, entries, x_axis[1] if x_axis else "", symbol)
                # one series per panel now that the bare bond is gone, and the y label already
                # names it, so the legend would only repeat itself; `line_panel` always draws
                # one, so it is taken off here rather than by giving the series no label (which
                # would leave matplotlib warning about a legend with nothing in it)
                ax.get_legend().remove()
                ax.set_xticks([tps[i] for i, _ in cells])
        if plane:
            # one bar per group, placed beside that group's own columns, so each carries
            # the range and the typical error of the geometries it actually describes
            for holes, group in axes.items():
                _, _, _, dead, typical = scales[holes]
                cb = style_colorbar(fig.colorbar(ims[holes], ax=group, fraction=0.03,
                                                 pad=0.01, shrink=0.85))
                hole_word = "hole" if holes == 1 else "holes"
                cb.set_label(f"{row_symbol(key, holes)}, {holes} {hole_word}   "
                             f"(typical error $\\pm${typical:.4f})",
                             color=INK_MUTED, fontsize=9)
                if dead:
                    cb.ax.set_title(f"flat within\n$\\pm${dead:.1e}", fontsize=6.5,
                                    color=INK_MUTED)

    fig.suptitle(
        f"{model_dir.name}   |   hole-conditioned spin correlations, per hole   |   "
        "sketch: open circle a hole, the filled pair joined by the heavy "
        "line the spins whose bond is measured   |   "
        f"preliminary: {n_points} of {len(systems)} points measured"
        + ("   |   each panel is the (t', t_n) plane, value printed per cell"
           if plane else "   |   each panel is the sweep, with its error bars")
        + f"   |   $L={L}$, $N_e={Ne}$, {manifest['N_mc_measure']} chains per point",
        fontsize=9, color=INK_MUTED, y=1.015)

    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / f"hole_spin_{model_dir.name}.png"
    if args.png:
        fig.savefig(out, dpi=args.dpi, facecolor=SURFACE, bbox_inches="tight")
    print("hole-spin:", out if args.png else "(PDF page only)")
    return out


if __name__ == "__main__":
    main(build_args().parse_args())
