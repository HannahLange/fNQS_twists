#!/usr/bin/env python
# --------------------------------------------------------------------------- #
# A copy of ~/FH+V_AFQMC/fNQS/plotting_scripts/plot_hd_plane.py, taken on 2026-12-14, so
# that this directory draws its own figures without that tree on sys.path.  Here
# the scripts' HERE is fNQS_twists/ -- its own states/, results/ and figures/ --
# and HERE.parent is Tachys/, which carries plotstyle.py and NQS/plot_nqs.py.
# The two copies are independent from here on: a change wanted in both has to be
# made in both.
# --------------------------------------------------------------------------- #
"""A correlation's displacement map at every parameter point, laid out on the run's sweep.

Each cell is one point's displacement map of the quantity ``--quantity`` picks:

    hd      <n^h_i n^h_{i+r}>_c - <n^d_i n^d_{i+r}>_c   (the default)
    spin    <S_i . S_{i+r}>
    charge  <n_i n_{i+r}>_c

-- the same quantities ``NQS/plot_nqs.py`` draws for a single run -- placed at that
point's position in the sweep, so the panel grid *is* the sweep.  A two-parameter
run (``hopping``) becomes a plane with t' across and t_n up; a one-parameter run
(``V``, ``Vd``) becomes a single row, the arrangement ``plot_pairing_map.py``
uses.  ``sweep_layout`` reads which it is off the run's own manifest.

The colour scale is shared by every cell, so a paler map really is a smaller
asymmetry and the plane can be read as one picture.  r = 0 is the on-site value
rather than a correlation at a distance and is blanked, as it is everywhere else.
Points the run has not reached yet are left empty.

Above the sheet, the same correlation summed to its antiferromagnetic corner,

    C(pi, pi) / N = (1/N) sum_r (-1)^(r_x + r_y) C(r)

over the sweep: a line with error bars when one parameter is swept, a heatmap of
the plane when two are, with the value printed in every cell.  It is the one
number the sheet of maps is hard to read off -- a map shows how far the staggered
pattern reaches, this shows what it adds up to -- and for ``spin`` it is the
structure factor peak S(pi, pi) itself, per site.  The 1/N makes it intensive, so
a row at one filling can be read against a row at another; it is one power of N
below the bare sum ``NQS/plot_nqs.py`` plots as S(q).  --no-peak drops the panel.

That scale holds one flat colour over a band --noise sigma wide (2 by default)
around zero, taking sigma from the sheet's own typical error bar.  A cell inside
the band is not resolved by the statistics, so it is painted as zero instead of
being left to form a pattern across the plane that the chains do not support.
The band is built into the colormap, so the colorbar stays linear in the data and
shows it.  --noise 0 turns it off.

Why these quantities
    hd      both terms are connected correlations of a *projected* density, so
            neither is fixed by <n n>_c, and the difference is the particle-hole
            asymmetry of the doped state.  It vanishes identically at half filling
            with particle-hole symmetry, so on this plane it is driven by t' and
            t_n -- which is what breaks that symmetry -- and by the doping.
    spin    the antiferromagnet the plane is a sweep around: the staggered sign
            and how far out it survives are what t', t_n or V move.
    charge  the density correlation the hole-doublon map averages over, and the
            channel a near-neighbour attraction acts on directly.

``spin`` is 3 <S^z_i S^z_{i+r}> over every reference site by default (--spin zz),
not the full <S.S>: the spin-flip half is measured only for the four centre
references, so at the 64 chains a foundation point gets, the full estimator's
noise would swallow a plane that the S^z one can still be read off.  --spin full
puts the flip part back.  The two agree for an SU(2)-symmetric state, which
``NQS/plot_nqs.py`` checks per run.

    python plot_hd_plane.py                           # hole-doublon, the newest hopping run
    python plot_hd_plane.py --quantity spin
    python plot_hd_plane.py --quantity spin --run '*Vd*Ne56*'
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

SCRIPTS = Path(__file__).resolve().parent     # this folder: the sibling plotting scripts
HERE = SCRIPTS.parent                         # fNQS/: states/, results/ and figures/ live there
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "NQS"))
from plotstyle import (DIV, GRID, INK, INK_MUTED, MARKERS, NOISE_SIGMA, SEQ, SURFACE, cat_colors,
                       cell_grid, dead_fraction, deadzone, grid_interpolation, noise_floor,
                       style, style_colorbar)
from plot_nqs import (Run, centered, connected_correlation, mask_origin, shell_table,
                      spin_correlation, translational_map)
from sweep_layout import cell_of, find_run, grid_shape, sweep_axes
from sweep_panel import scalar_panel


def species_correlation(run, name, fixed_n):
    """<q_i q_{i+r}>_c for one projected species, its error, and the disconnected-part factor.

    ``plain`` subtracts <q_i><q_j>.  ``fixed_n`` subtracts
    ``S/(S-1) * (N-1)/N * <q_i><q_j>`` instead, with S sites and N = sum_i <q_i>:
    the finite-size form for a species whose total number is *fixed*, where
    sum_{j != i} <q_i q_j> = (N-1)<q_i> exactly for a projector.

    On this lattice the two references are collapsed over every site and every
    displacement wraps, because an 8x8 torus is translationally invariant in both
    directions.  The cylinder version this follows restricts the reference sites
    to the two central columns and skips pairs that leave the open x edge; neither
    applies here, and keeping the restriction would only throw away a factor of
    L/2 in statistics.
    """
    res, var = run.array(name)
    q_i = res[..., 1]
    q_j = np.transpose(q_i, (2, 3, 0, 1))
    factor = 1.0
    if fixed_n:
        n = q_i[:, :, 0, 0]
        N, S = float(n.sum()), float(n.size)
        factor = S / (S - 1) * (N - 1) / N
    # the error is the pair estimator's alone, as in plot_nqs.connected_correlation: the
    # disconnected part is a product of one-body means and is far better determined
    return (translational_map(res[..., 0] - factor * q_i * q_j),
            run.err(translational_map(var[..., 0])), factor)


def sum_rule(run, name, factor):
    """sum_{j != i} [<q_i q_j> - factor <q_i><q_j>], which the right factor sends to zero"""
    res, _ = run.array(name)
    q_i = res[..., 1]
    q_j = np.transpose(q_i, (2, 3, 0, 1))
    off = np.ones(res.shape[:4], dtype=bool)
    L1, L2 = res.shape[:2]
    off[np.arange(L1)[:, None], np.arange(L2)[None, :],
        np.arange(L1)[:, None], np.arange(L2)[None, :]] = False
    return float((res[..., 0] * off).sum() - factor * (q_i * q_j * off).sum())


def symmetrize(m, table):
    """average a displacement map over a point group: every r replaced by its orbit mean.

    ``shell_table`` groups the displacements by (|r_x|, |r_y|) in the minimum
    image -- the orbit of the two axis reflections r_x -> -r_x, r_y -> -r_y -- and
    with ``swap=True`` also across x <-> y, which closes the group under the C4
    rotations as well.  So ``shell_table(L1, L2)`` gives the full C4v orbits and
    ``shell_table(L1, L2, swap=False)`` the reflections-only ones, and in either
    case the orbit mean is the symmetrized map.

    This is legitimate when the Hamiltonian has the symmetry being averaged over:
    the exact correlation then has it too, and anything breaking it in the
    measured map is Monte Carlo noise.  A generic C4v orbit has eight members, so
    a generic cell gets a sqrt(8) ~ 2.8x better error; reflections alone give
    orbits of four and sqrt(4) = 2x.  The on-axis, diagonal and L/2 displacements
    sit in smaller orbits and gain less.  (This is a *displacement* map on a
    torus, not a site-resolved density map -- those are left raw.)"""
    out = np.array(m, dtype=float)
    for _, _, idx in table:
        out[idx[:, 0], idx[:, 1]] = m[idx[:, 0], idx[:, 1]].mean()
    return out


def symmetrize_err(e, table):
    """the error of `symmetrize`'s orbit mean, treating the orbit's members as independent.

    The same assumption the averaging itself rests on - that what differs across an orbit of the
    symmetric Hamiltonian is noise - so the mean of n members has error sqrt(sum e^2)/n.  They do
    share Monte Carlo samples, so this is a floor on the true error rather than the true error;
    it is used only to set the colour scale's dead band, where a floor is the safe side."""
    out = np.array(e, dtype=float)
    for _, _, idx in table:
        members = e[idx[:, 0], idx[:, 1]]
        out[idx[:, 0], idx[:, 1]] = np.sqrt(np.sum(members ** 2)) / len(members)
    return out


#: mode -> the symmetry its maps are averaged over by default.  Averaging is only
#: a noise reduction and costs the structure it averages away, so it is the
#: mode's call and not one default for all of them: the ``Vd`` and ``V`` sweeps
#: are read for what the interaction does to the shape of the correlations, which
#: a rotation average over x <-> y is exactly what would hide, so their maps are
#: drawn raw.  ``hopping`` is read as a plane of 121 cells at 64 chains apiece,
#: where the noise is what stops a cell being read at all, and t' and t_n keep
#: the full C4v symmetry of the Hamiltonian, so there the average is free.
#: Override per figure with --symmetrize.
#: The U sweeps follow V and Vd and not ``hopping``: ``U`` has as few systems as the
#: interaction sweeps, so the noise is not what limits them, and ``UV``/``UVd``
#: carry the same neighbour interaction whose effect on the *shape* of the
#: correlations a rotation average would be exactly what hides.
DEFAULT_SYMMETRIZE = {"V": "none", "Vd": "none", "hopping": "c4v",
                      "U": "none", "UV": "none", "UVd": "none"}
FALLBACK_SYMMETRIZE = "none"


def hole_doublon(run, args):
    """the particle-hole asymmetry, and the one-time report of its subtraction factors"""
    fixed_n = args.subtract == "fixed_n"
    h, h_err, f_h = species_correlation(run, "nhnh", fixed_n)
    d, d_err, f_d = species_correlation(run, "ndnd", fixed_n)
    note = "\n".join(
        f"  {species:8} factor {f:.4f},  off-diagonal sum rule {sum_rule(run, nm, f):+8.4f}"
        f"  (plain: {sum_rule(run, nm, 1.0):+8.4f})"
        for species, nm, f in (("hole", "nhnh", f_h), ("doublon", "ndnd", f_d)))
    return h - d, np.hypot(h_err, d_err), (f_h, f_d), note


def spin(run, args):
    value, err = spin_correlation(run, args.spin)
    source = "3 <S^z S^z>, every reference" if args.spin == "zz" else "<S.S>, 4 centre references"
    return value, err, (), f"  spin correlation from {source}"


def charge(run, args):
    value, err = connected_correlation(run, "nn")
    return value, err, (), "  connected density correlation, plain subtraction"


#: key -> (what every point needs, how to measure it, the symbol, the figure's stem,
#: the symbol of its (pi, pi) structure factor).  Each measure returns
#: (map, error, extras for the suptitle, a line to print once).
QUANTITIES = {
    "hd": (("nhnh", "ndnd"), hole_doublon,
           r"$\langle n^h_i n^h_{i+\mathbf{r}}\rangle_c - "
           r"\langle n^d_i n^d_{i+\mathbf{r}}\rangle_c$", "hole_doublon_plane",
           r"$[N^h(\pi,\pi) - N^d(\pi,\pi)]/N$"),
    "spin": (("SS",), spin, r"$\langle \mathbf{S}_i\cdot\mathbf{S}_{i+\mathbf{r}}\rangle$",
             "spin_plane", r"$S(\pi,\pi)/N$"),
    "charge": (("nn",), charge, r"$\langle n_i n_{i+\mathbf{r}}\rangle_c$", "charge_plane",
               r"$N(\pi,\pi)/N$"),
}


def staggered_sum(value, err):
    """C(pi, pi) / N = (1/N) sum_r (-1)^(r_x+r_y) C(r), and its error, off the uncentered map.

    Per site, so the number is intensive: a figure can be read against another filling, another
    lattice size or the single-system runs without the factor of N in the way.  Note this is one
    power of N below ``plot_nqs.structure_factor``, which is the bare sum.

    This is ``plot_nqs.structure_factor`` evaluated at one q, written as the sum it is because
    only the antiferromagnetic corner is wanted.  The sign depends on r_x + r_y only through its
    parity, which minimum-image wrapping preserves on an even lattice, so the uncentered map can
    be summed as it stands.  The error treats the displacements as independent, which they are
    not - they share the run's samples - so it is the scale of the error, as everywhere here.

    Symmetrizing the map does not move this number: every member of a C4v orbit has the same
    r_x + r_y parity, so the orbit mean keeps the orbit's signed sum.  It *would* shrink the
    error below, so the raw map and raw errors are what this is handed.
    """
    L1, L2 = value.shape
    sites = L1 * L2
    signs = (-1.0) ** (np.arange(L1)[:, None] + np.arange(L2)[None, :])
    return (float((signs * value).sum()) / sites,
            float(np.sqrt(np.sum(np.asarray(err) ** 2))) / sites)


def peak_panel(fig, cell, peaks, tps, tns, x_axis, y_axis, label, smooth=True):
    """how the (pi, pi) structure factor moves across the sweep.

    One swept parameter gives a line with its error bars, which is the honest picture of a row
    of eleven numbers; two give a heatmap over the plane with the value printed in every cell,
    since a surface of 121 error bars is not readable and the map beneath carries the detail.
    That heatmap is interpolated between its points unless `smooth` is off - see
    `plotstyle.grid_interpolation` - and the printed numbers stay exact either way.

    The panel itself is `sweep_panel.scalar_panel`, which is this figure's own panel made
    general: the bond-kinetic and pair-gap pages draw a scalar over the same sweep and now
    draw it the same way.  All this adds is the title, which is about S(pi, pi) alone.
    """
    ax = scalar_panel(fig, cell, peaks, x_axis, y_axis, label, smooth=smooth)
    ax.set_title(label + r"$\; = \frac{1}{N}\sum_\mathbf{r} (-1)^{r_x+r_y} C(\mathbf{r})$",
                 fontsize=9.5, color=INK, pad=6)
    return ax


#: quantity -> whether its (pi, pi) overview is drawn by default.
#: `hd` is off: the staggered sum of a *difference* of two projected densities is not a
#: structure factor of anything -- there is no state whose order it measures, and the two
#: species' own peaks have already cancelled in it -- so the panel invited a reading the
#: quantity does not support.  Spin and charge keep it: S(pi,pi) and N(pi,pi) are the
#: order parameters of antiferromagnetism and of a checkerboard charge order.
#: --peak / --no-peak overrides this per figure.
DEFAULT_PEAK = {"hd": False, "spin": True, "charge": True}

#: quantity -> the width of the neutral band, in units of the sheet's typical error bar.
#: `hd` gets a narrower one than the rest: it is a *difference* of two correlations that
#: have already largely cancelled, so its values sit much closer to its errors than spin or
#: charge do, and at the common 2 sigma the band swallows most of the plane and the sheet
#: stops saying anything.  At 1 sigma a painted cell is only one error bar from zero, which
#: is a weaker claim than the other two pages make -- read the hd sheet for the shape of
#: the pattern, not for the significance of a single cell.  --noise overrides this.
DEFAULT_NOISE = {"hd": 0.5}


def build_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--states", type=Path, default=HERE / "states")
    p.add_argument("--results", type=Path, default=HERE / "results")
    p.add_argument("--run", default="*", metavar="PATTERN",
                   help="the foundation run to draw (default: the newest one)")
    p.add_argument("--quantity", choices=tuple(QUANTITIES), default="hd",
                   help="the correlation each cell maps: 'hd' the hole-doublon asymmetry, 'spin' "
                        "<S.S>, 'charge' <n n>_c (default: %(default)s)")
    p.add_argument("--spin", choices=("full", "zz"), default="zz",
                   help="--quantity spin only: 'zz' is 3 <S^z S^z> over every reference site, "
                        "'full' adds the spin-flip part, which is measured for the four centre "
                        "references alone and is much noisier (default: %(default)s)")
    p.add_argument("--subtract", choices=("fixed_n", "plain"), default="fixed_n",
                   help="--quantity hd only: 'fixed_n' scales the disconnected part by "
                        "S/(S-1) (N-1)/N, the form for a species of fixed total number; "
                        "'plain' subtracts <q_i><q_j>")
    p.add_argument("--symmetrize", choices=("c4v", "reflections", "none"), default=None,
                   help="symmetry each map is averaged over: 'c4v' the full point group "
                        "(rotations and reflections, orbits of up to 8), 'reflections' only "
                        "r_x -> -r_x and r_y -> -r_y (orbits of up to 4, keeps any x/y "
                        "anisotropy), 'none' leaves the raw map.  The default is the mode's "
                        f"(see DEFAULT_SYMMETRIZE): {DEFAULT_SYMMETRIZE!r}, falling back to "
                        f"{FALLBACK_SYMMETRIZE!r}")
    p.add_argument("--clip", type=float, default=100.0,
                   help="percentile of |value| the shared colour scale saturates at; lower it "
                        "if one outlying point flattens every other cell")
    p.add_argument("--noise", type=float, default=None, metavar="SIGMA",
                   help="width of the neutral band the colour scale holds around zero, in units "
                        "of the sheet's typical error bar.  A cell inside it is not resolved by "
                        "the statistics, so it is painted as zero rather than left to look like "
                        "structure; 0 turns the band off.  The default is the quantity's (see "
                        f"DEFAULT_NOISE): {DEFAULT_NOISE}, falling back to {NOISE_SIGMA:g}")
    p.add_argument("--peak", action=argparse.BooleanOptionalAction, default=None,
                   help="draw the (pi, pi) structure factor across the sweep above the sheet: a "
                        "line with error bars along a one-parameter row, a heatmap over a plane. "
                        f"The default is the quantity's (see DEFAULT_PEAK): {DEFAULT_PEAK}")
    p.add_argument("--smooth", action=argparse.BooleanOptionalAction, default=True,
                   help="interpolate the (pi, pi) overview between its parameter points instead "
                        "of drawing hard-edged cells, so a plane whose cell-to-cell scatter is "
                        "mostly error does not read as a pattern (default: on).  The printed "
                        "per-cell numbers are the exact values either way")
    # summary_pdf.py collects the figures this run opened and writes them as PDF
    # pages, so it asks for them to be left open rather than closed
    p.add_argument("--keep_open", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--png", action=argparse.BooleanOptionalAction, default=True,
                   help="also write this figure as its own PNG.  summary_pdf.py turns it off: there the "
                        "figure becomes a page of the run's summary PDF and a PNG "
                        "beside it would be a second copy to keep in step (default: on)")
    p.add_argument("--outdir", type=Path, default=HERE / "figures")
    p.add_argument("--dpi", type=int, default=170)
    return p


def main(args):
    model_dir, manifest = find_run(args.states, args.run)
    systems = manifest["systems"]
    if args.symmetrize is None:
        args.symmetrize = DEFAULT_SYMMETRIZE.get(manifest.get("mode"), FALLBACK_SYMMETRIZE)
    x_axis, y_axis = grid_shape(sweep_axes(systems))
    tps = x_axis[2] if x_axis else [None]
    tns = y_axis[2] if y_axis else [None]

    needs, measure, symbol, stem, peak_symbol = QUANTITIES[args.quantity]
    if args.peak is None:
        args.peak = DEFAULT_PEAK.get(args.quantity, True)
    if args.noise is None:
        args.noise = DEFAULT_NOISE.get(args.quantity, NOISE_SIGMA)

    cells, errs, peaks, Ne, L, table, factors, reported = {}, [], {}, None, None, None, (), False
    for s in systems:
        run = Run(s["stem"], args.results, args.states)
        if not all(run.has(name) for name in needs):
            continue
        Ne, L = run.Ne, run.L
        if table is None:
            table = shell_table(*run.shape, swap=args.symmetrize == "c4v")
        value, err, factors_here, note = measure(run, args)
        if not reported:
            factors, reported = factors_here, True
            print(note)
        # off the raw map, before any symmetrizing or blanking: the sum runs over every r,
        # r = 0 included, exactly as plot_nqs's S(q) does
        peaks[cell_of(s, x_axis, y_axis)] = staggered_sum(value, err)
        if args.symmetrize != "none":
            value, err = symmetrize(value, table), symmetrize_err(err, table)
        cells[cell_of(s, x_axis, y_axis)] = centered(mask_origin(value))
        errs.append(err)
    if not cells:
        raise SystemExit(f"no {'/'.join(needs)} file for any system of {model_dir.name} yet")

    stack = np.array([m for m in cells.values()])
    vmax = float(np.nanpercentile(np.abs(stack), args.clip))
    # one colour scale for the whole sheet, so one dead band for it too: the typical error bar
    # over every cell of every point, which is what the sheet as a whole can resolve
    dead = noise_floor(np.concatenate([e.ravel() for e in errs]), args.noise)
    cmap = deadzone(DIV, *dead_fraction(dead, -vmax, vmax, 0.0))

    nrows, ncols = len(tns), len(tps)
    sheet_h = 1.25 * nrows + 1.2
    peak_h = (0.0 if not args.peak else
              3.4 if y_axis is None else max(3.4, 0.38 * nrows + 1.6))
    fig = plt.figure(figsize=(1.25 * ncols + 1.6, sheet_h + peak_h),
                     layout="constrained", facecolor=SURFACE)
    fig.set_constrained_layout_pads(hspace=0.015, wspace=0.015)
    if args.peak:
        outer = fig.add_gridspec(2, 1, height_ratios=[peak_h, sheet_h])
        peak_panel(fig, outer[0], peaks, tps, tns, x_axis, y_axis, peak_symbol,
                   smooth=args.smooth)
        gs = outer[1].subgridspec(nrows, ncols, hspace=0.015, wspace=0.015)
    else:
        gs = fig.add_gridspec(nrows, ncols)

    im, sheet_axes = None, []
    for j, tn in enumerate(tns):
        for i, tp in enumerate(tps):
            ax = fig.add_subplot(gs[nrows - 1 - j, i])     # t_n upward
            sheet_axes.append(ax)
            ax.set_xticks([]), ax.set_yticks([])
            for side in ax.spines.values():
                side.set(color="#d8d7d3", linewidth=0.6)
            m = cells.get((i, j))
            if m is not None:
                im = ax.imshow(m.T, origin="lower", cmap=cmap, vmin=-vmax, vmax=vmax,
                               interpolation="nearest")
            else:
                ax.set_facecolor(SURFACE)
            # the plane's own axes live on the edge of the sheet, not on every cell
            if i == 0 and y_axis:
                ax.set_ylabel(f"{tn:g}", fontsize=8, color=INK_MUTED, rotation=0,
                              ha="right", va="center", labelpad=8)
            if j == 0 and x_axis:
                ax.set_xlabel(f"{tp:g}", fontsize=8, color=INK_MUTED, labelpad=4)

    # supxlabel sits at the foot of the figure, which is the foot of the sheet either way; the
    # y one would land beside the peak panel when there is one, so there the panel names t_n
    if x_axis:
        fig.supxlabel(x_axis[1], fontsize=11, color=INK)
    if y_axis and not args.peak:
        fig.supylabel(y_axis[1], fontsize=11, color=INK)
    cb = style_colorbar(fig.colorbar(im, ax=sheet_axes, fraction=0.03, pad=0.01, shrink=0.6))
    cb.set_label(symbol, color=INK_MUTED, fontsize=10)

    fig.suptitle(
        f"{model_dir.name}   |   preliminary: {len(cells)} of {len(systems)} points measured "
        f"(empty = not reached yet)   |   each cell is one point's displacement map, "
        rf"$r=0$ blanked, $r_x$ across and $r_y$ up within a cell"
        + {"c4v": "   |   averaged over the rotations and reflections of the point group",
           "reflections": r"   |   averaged over the reflections $r_x\to-r_x$, $r_y\to-r_y$ only",
           "none": "   |   not symmetrized"}[args.symmetrize]
        + ("" if args.quantity != "hd" else
           (rf"   |   disconnected part scaled by $\frac{{S}}{{S-1}}\frac{{N-1}}{{N}}$ "
            rf"({factors[0]:.3f} hole, {factors[1]:.3f} doublon)"
            if args.subtract == "fixed_n"
            else r"   |   plain $\langle q_i\rangle\langle q_j\rangle$ subtraction"))
        + ("" if args.quantity != "spin" else
           (r"   |   $3\langle S^zS^z\rangle$, every reference" if args.spin == "zz"
            else r"   |   $\langle\mathbf{S}\cdot\mathbf{S}\rangle$, 4 centre references"))
        + "   |   "
        f"shared scale $\\pm${vmax:.1e}"
        + (f", flat within $\\pm${dead:.1e} ({args.noise:g}$\\sigma$)" if dead else "")
        + f"   |   $L={L}$, $N_e={Ne}$, "
        f"{manifest['N_mc_measure']} chains per point",
        fontsize=9, color=INK_MUTED, y=1.015)

    args.outdir.mkdir(parents=True, exist_ok=True)
    # the spin estimator goes in the name: zz and full are the same quantity only for a state
    # that is a singlet, so the two figures are not interchangeable and must not overwrite
    if args.quantity == "spin":
        stem = f"{stem}_{args.spin}"
    out = args.outdir / f"{stem}_{model_dir.name}.png"
    if args.png:
        fig.savefig(out, dpi=args.dpi, facecolor=SURFACE, bbox_inches="tight")
    nn = {k: m[m.shape[0] // 2 + 1, m.shape[1] // 2] for k, m in cells.items()}
    lo, hi = min(nn.values()), max(nn.values())
    print(f"{len(cells)}/{len(systems)} points,  shared scale +-{vmax:.3e}"
          + (f",  flat within +-{dead:.3e}" if dead else ""))
    print(f"  nearest-neighbour value spans [{lo:.3e}, {hi:.3e}]")
    if peaks and args.peak:
        best = max(peaks, key=lambda c: peaks[c][0])
        worst = min(peaks, key=lambda c: peaks[c][0])
        def where(c):
            return (f"{x_axis[0]}={tps[c[0]]:g}" if x_axis else "") \
                   + (f", {y_axis[0]}={tns[c[1]]:g}" if y_axis else "")
        print(f"  (pi,pi)/N spans [{peaks[worst][0]:.4f} +- {peaks[worst][1]:.4f} "
              f"at {where(worst)}, "
              f"{peaks[best][0]:.4f} +- {peaks[best][1]:.4f} at {where(best)}]")
    print(f"{args.quantity} plane:", out if args.png else "(PDF page only)")
    return out


if __name__ == "__main__":
    main(build_args().parse_args())
