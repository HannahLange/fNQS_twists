#!/usr/bin/env python
# --------------------------------------------------------------------------- #
# A copy of ~/FH+V_AFQMC/fNQS/plotting_scripts/plot_bondkin.py, taken on 2026-12-14, so
# that this directory draws its own figures without that tree on sys.path.  Here
# the scripts' HERE is fNQS_twists/ -- its own states/, results/ and figures/ --
# and HERE.parent is Tachys/, which carries plotstyle.py and NQS/plot_nqs.py.
# The two copies are independent from here on: a change wanted in both has to be
# made in both.
# --------------------------------------------------------------------------- #
"""The bond kinetic energy, and the hopping the state actually feels, over the sweep.

``observables.calculate_bondkinetic`` measures the two pieces of the kinetic energy
of the t-t_n model on every nearest-neighbour bond, summed over spin,

    K_t  = < sum_s (c^dag_is c_js + h.c.) >
    K_tn = < sum_s (n_{i,-s} + n_{j,-s}) (c^dag_is c_js + h.c.) >

and the bond term of H is ``-(t K_t + t_n K_tn)``.  This draws, as one panel each
over the run's own sweep, what those two add up to:

    kin    E_kin/N = -sum_dir (t K_t + t_n K_tn), the kinetic energy per site [t]
    K_t    the bare bond amplitude, averaged over the x and y bonds
    K_tn   the density-assisted one, likewise
    teff   t_eff = t + t_n K_tn/K_t, the hopping the state feels: the mean-field
           <n> of the t_n model replaced by what was measured
    dteff  the same minus its own mean-field value t_eff^MF = t + t_n n, i.e.
           t_n (K_tn/K_t - n): what the correlations add on top of the uniform
           density.  Zero where the hop-weighted opposite-spin bond occupancy is
           exactly the average density; its sign says whether the carriers seek
           each other out or avoid each other, read through the sign of t_n
    rho    rho_bare, the same ratio read in the bare frame (see below)

A run that sweeps one coupling gets a line with error bars, one that sweeps two a
heatmap of the plane -- ``sweep_panel.scalar_panel``, the same panel the (pi, pi)
overview of ``plot_hd_plane.py`` is drawn with.

Frames.  ``System.create`` stores the *simulated* hopping ``t_rule = t - 2 t_n`` for
an attractive t_n, so part of what is physically density-assisted hopping already
sits in the bare hopping; under the particle-hole transformation that undoes this,
``rho -> 2 - rho``.  ``kin`` and ``teff`` are frame independent and are quoted as
measured; ``rho`` is the bare-frame ratio ``rho_bare``, which is the one that says
how much the density assistance adds -- see ``observables.effective_hopping``, whose
arithmetic this repeats off the stem so that no manifest is needed.

Only a run measured with ``--observables bonds`` has these files; a run without them
says so and draws nothing.

    python plot_bondkin.py                       # the newest run that has them
    python plot_bondkin.py --run '*hopping*Ne50*'
    python plot_bondkin.py --quantities kin teff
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.append(str(HERE.parent / "NQS"))
from plotstyle import DIV, INK, INK_MUTED, SEQ, SURFACE
from plot_nqs import Run
from sweep_layout import cell_of, find_run, grid_shape, sweep_axes
from sweep_panel import scalar_panel

#: key -> (panel title, colourbar label, printf format).  The title is short enough to
#: sit over a panel; the label carries the definition, and goes on the colourbar (a
#: plane) or the y axis (a line), where there is room for it.  The colour scale is
#: chosen per panel by `main`: diverging when the values straddle zero, where the
#: neutral colour then means "nothing here", sequential when they do not and half a
#: diverging scale would be spent on values that cannot occur.
QUANTITIES = {
    "kin":  (r"$E_{\mathrm{kin}}/N$",
             r"$E_{\mathrm{kin}}/N = -\sum_{\rm dir}(t K_t + t_n K_{t_n})$  $[t]$", "{:.3f}"),
    "K_t":  (r"$K_t$", r"$K_t$", "{:.3f}"),
    "K_tn": (r"$K_{t_n}$", r"$K_{t_n}$", "{:.3f}"),
    "teff": (r"$t_{\mathrm{eff}}$", r"$t_{\mathrm{eff}} = t + t_n K_{t_n}/K_t$  $[t]$", "{:.3f}"),
    "rho":  (r"$\rho_{\mathrm{bare}}$",
             r"$\rho_{\mathrm{bare}} = K_{t_n}/K_t$, bare frame", "{:.3f}"),
    "dteff": (r"$t_{\mathrm{eff}} - t_{\mathrm{eff}}^{\mathrm{MF}}$",
              r"$t_{\mathrm{eff}} - t_{\mathrm{eff}}^{\mathrm{MF}}"
              r" = t_n(K_{t_n}/K_t - n)$  $[t]$", "{:+.4f}"),
}

DEFAULT_QUANTITIES = ("kin", "teff", "dteff", "K_t", "K_tn")

#: the quantities that are statements about the *density-assisted* hopping.  They are
#: measured wherever `bonds` is measured -- the estimator does not know the coupling is
#: zero -- but a scan with no t_n != 0 point anywhere has nothing for them to be about:
#: K_tn multiplies zero throughout, t_eff is t identically, and rho_bare is a ratio of a
#: correlator that never acts.  That is the whole of a V or V^d sweep, so the page is
#: skipped there rather than drawn as a flat line at t_eff = t.
#:
#: Within a sweep that *does* vary t_n -- the `hopping` plane -- the t_n = 0 points are
#: drawn like any other: they are the baseline the rest of the plane is read against,
#: and blanking them would punch a hole through the middle of it.
TN_DEPENDENT = ("K_tn", "teff", "rho", "dteff")


def bond_values(run):
    """{key: (value, error)} for one system, off its bondkin file.

    The file holds [mean, var] of shape (2, direction x|y, K_t|K_tn), bond-averaged
    within a direction.  The two directions are averaged here -- on a torus with no
    anisotropic coupling they measure the same number -- and their spread is reported
    by `main` rather than drawn, since a difference between them is either a broken
    sampling or a genuinely anisotropic run (V^d), not something a sweep panel shows.

    Errors treat the directions, and K_t and K_tn, as independent, which they are not:
    they share the run's samples.  As everywhere here that is the scale of the error.
    """
    res, var = run.array("bondkin")
    err = run.err(var)
    K = res.mean(axis=0)                                  # (K_t, K_tn)
    K_err = np.sqrt((err ** 2).sum(axis=0)) / 2
    t, tn = run.t, run.tn                                 # as simulated: t = t_rule

    # the bond term of H, per site: one bond per site per direction, and `res` is
    # already the per-bond average of its direction
    kin = -float((t * res[:, 0] + tn * res[:, 1]).sum())
    kin_err = float(np.sqrt(((t * err[:, 0]) ** 2 + (tn * err[:, 1]) ** 2).sum()))

    rho = K[1] / K[0] if K[0] else np.nan
    rho_err = abs(rho) * np.hypot(K_err[1] / K[1] if K[1] else np.nan,
                                  K_err[0] / K[0] if K[0] else np.nan)
    # t_eff is frame independent; rho_bare is rho read after the particle-hole flip
    # that puts the 2|t_n| sitting in t_rule back with the density assistance
    rho_bare = 2.0 - rho if tn < 0 else rho
    # the mean-field reference, in the same (simulated) frame as `rho`: a bond whose two
    # sites each carry the average density of one opposite spin, <n_{i,-s} + n_{j,-s}> = n
    n = run.Ne / (run.L * run.L)
    return {"kin":  (kin, kin_err),
            "K_t":  (float(K[0]), float(K_err[0])),
            "K_tn": (float(K[1]), float(K_err[1])),
            "teff": (float(t + tn * rho), float(abs(tn) * rho_err)),
            "rho":  (float(rho_bare), float(rho_err)),
            "dteff": (float(tn * (rho - n)), float(abs(tn) * rho_err))}


def build_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--states", type=Path, default=HERE / "states")
    p.add_argument("--results", type=Path, default=HERE / "results")
    p.add_argument("--run", default="*", metavar="PATTERN",
                   help="the foundation run to draw (default: the newest one)")
    p.add_argument("--quantities", nargs="+", choices=tuple(QUANTITIES),
                   default=list(DEFAULT_QUANTITIES),
                   help="which panels, in this order (default: "
                        + ", ".join(DEFAULT_QUANTITIES) + ")")
    p.add_argument("--ncols", type=int, default=2,
                   help="panels per row (default: 2)")
    p.add_argument("--force", action="store_true",
                   help="draw even for a scan whose every point has t_n = 0, where the "
                        "density-assisted quantities (K_tn, t_eff, rho) say nothing and "
                        "are dropped; only E_kin and K_t are left")
    p.add_argument("--smooth", action=argparse.BooleanOptionalAction, default=True,
                   help="interpolate a two-parameter panel between its points instead of "
                        "drawing hard-edged cells (default: on).  The printed per-cell "
                        "numbers are the exact values either way")
    p.add_argument("--keep_open", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--png", action=argparse.BooleanOptionalAction, default=True,
                   help="also write this figure as its own PNG.  summary_pdf.py turns it off: "
                        "there the figure becomes a page of the run's summary PDF and a PNG "
                        "beside it would be a second copy to keep in step (default: on)")
    p.add_argument("--outdir", type=Path, default=HERE / "figures")
    p.add_argument("--dpi", type=int, default=170)
    return p


def main(args):
    model_dir, manifest = find_run(args.states, args.run)
    systems = manifest["systems"]
    x_axis, y_axis = grid_shape(sweep_axes(systems))

    cells, anisotropy, Ne, L = {}, [], None, None
    tn_of = {}
    for s in systems:
        run = Run(s["stem"], args.results, args.states)
        if not run.has("bondkin"):
            continue
        Ne, L = run.Ne, run.L
        cell = cell_of(s, x_axis, y_axis)
        cells[cell] = bond_values(run)
        tn_of[cell] = run.tn
        res, _ = run.array("bondkin")
        anisotropy.append(abs(res[0, 0] - res[1, 0]))
    if not cells:
        raise SystemExit(f"no bondkin file for any system of {model_dir.name} yet "
                         "(measure with --observables bonds)")

    # a scan that never switches t_n on has no density-assisted hopping to report on;
    # see TN_DEPENDENT.  This is the V and V^d sweeps, which measure `bonds` all the
    # same, and the page they would get is t_eff = t drawn flat across the sweep
    if not any(tn_of.values()) and not args.force:
        raise SystemExit(f"{model_dir.name} has t_n = 0 at every point, so there is no "
                         "density-assisted hopping for this page to be about "
                         "(--force draws K_t and E_kin anyway)")

    quantities = [q for q in args.quantities if q in QUANTITIES]
    if not any(tn_of.values()):                       # --force: drop what cannot be read
        quantities = [q for q in quantities if q not in TN_DEPENDENT]
        if not quantities:
            raise SystemExit(f"{model_dir.name} has t_n = 0 throughout, so "
                             f"{', '.join(args.quantities)} would all be empty; "
                             "ask for kin or K_t instead")
    ncols = max(1, min(args.ncols, len(quantities)))
    nrows = -(-len(quantities) // ncols)
    line = y_axis is None
    fig = plt.figure(figsize=(5.2 * ncols, (3.4 if line else 3.0) * nrows + 0.8),
                     layout="constrained", facecolor=SURFACE)
    gs = fig.add_gridspec(nrows, ncols)
    for n, key in enumerate(quantities):
        title, label, fmt = QUANTITIES[key]
        values = {c: v[key] for c, v in cells.items()}
        finite = [v for v, _ in values.values() if np.isfinite(v)]
        straddles = finite and min(finite) < 0 < max(finite)
        ax = scalar_panel(fig, gs[n // ncols, n % ncols], values, x_axis, y_axis, label,
                          smooth=args.smooth, fmt=fmt, cmap=DIV if straddles else SEQ)
        ax.set_title(title, fontsize=9.5, color=INK, pad=6)

    fig.suptitle(
        f"{model_dir.name}   |   bond kinetic energy: {len(cells)} of {len(systems)} points "
        f"measured (hatched = not measured)   |   $x$ and $y$ bonds averaged"
        + f"   |   $L={L}$, $N_e={Ne}$, {manifest.get('N_mc_measure', '?')} chains per point",
        fontsize=9, color=INK_MUTED, y=1.01)

    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / f"bondkin_{model_dir.name}.png"
    if args.png:
        fig.savefig(out, dpi=args.dpi, facecolor=SURFACE, bbox_inches="tight")
    for key in quantities:
        vals = [v[key][0] for v in cells.values() if np.isfinite(v[key][0])]
        if not vals:                                   # every point blanked above
            print(f"  {key:5}: nothing to span (no t_n != 0 point)")
            continue
        print(f"  {key:5}: spans [{min(vals):+.4f}, {max(vals):+.4f}]")
    # a torus with isotropic couplings has none; a sizeable one is worth knowing about
    # before any of the numbers above are read, which is why it is printed and not drawn
    print(f"  |K_t(x) - K_t(y)| at most {max(anisotropy):.4f} over the sweep")
    print("bond kinetics:", out if args.png else "(PDF page only)")
    if not args.keep_open:
        plt.close(fig)
    return out


if __name__ == "__main__":
    main(build_args().parse_args())
