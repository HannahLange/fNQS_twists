#!/usr/bin/env python
# --------------------------------------------------------------------------- #
# A copy of ~/FH+V_AFQMC/fNQS/plotting_scripts/plot_paircond.py, taken on 2026-12-14, so
# that this directory draws its own figures without that tree on sys.path.  Here
# the scripts' HERE is fNQS_twists/ -- its own states/, results/ and figures/ --
# and HERE.parent is Tachys/, which carries plotstyle.py and NQS/plot_nqs.py.
# The two copies are independent from here on: a change wanted in both has to be
# made in both.
# --------------------------------------------------------------------------- #
"""Bond kinetic energy resolved by the separation of two dopants, over the sweep.

``observables.calculate_paircond`` measures, for the hole projector and the doublon
projector ``q``, the pair weight and the two kinetic pieces conditioned on it,

    W_q(R)      = 1/N sum_i q_i q_{i+R}
    <W_q K_t>,  <W_q K_tn>

so that ``K(R) = <W_q K> / <W_q>`` is the kinetic energy of the configurations in
which a q pair sits at separation R.  What this draws is the drop from far apart to
adjacent,

    dK(R=1) = K(R=1) - K(R=L/2),

the kinetic energy a pair gives up by binding: a self-trapped pair pays a lot, a
mobile one little.  The same ratio built from the density-assisted piece,

    rho(R=1) = K_tn(R=1) / K_t(R=1),

says how much density-assisted hopping a *bound* pair enjoys, which is the process
Jiang, Scalapino and White's argument turns on -- magnitude 2 t_n for a doped hole
and nothing for an electron -- so the hole-minus-doublon difference of either column
is that argument as a number, and is drawn as its own panel.

    dKt_h   dK_t for holes          dKt_d   for doublons     dKt_hd   hole - doublon
    rho_h   rho(R=1) for holes      rho_d   for doublons     rho_hd   hole - doublon
    W1_h    <W>(R=1) for holes      W1_d    for doublons

``W1`` is not physics but a reliability flag: it is how often the pair being
conditioned on actually occurs, and at these fillings the doublon one is small
(order 1e-3), so the doublon column rests on far fewer configurations than the hole
column does.  It is printed for every run and can be drawn with --quantities.

A run that sweeps one coupling gets a line with error bars, one that sweeps two a
heatmap of the plane -- the same ``sweep_panel.scalar_panel`` the rest of the
summary is drawn with.

Directions.  R = 1 is averaged over the (1,0) and (0,1) displacements and R = L/2
over (L/2,0) and (0,L/2); on a torus with no anisotropic coupling those measure the
same number, and their spread is printed rather than drawn.  ``calculate_paircond``
prints only the x displacement while it runs, so its line and these panels differ by
that average.

Errors.  Numerator and denominator are stored separately because the error of a
ratio of two correlated sample means is neither variance; they are propagated here
as if independent, which they are not -- they share the run's samples, positively
correlated, so this overstates the bar rather than hiding anything.

Only a run measured with ``--measure_only ... paircond`` has these files; a run
without them says so and draws nothing.

    python plot_paircond.py                        # the newest run that has them
    python plot_paircond.py --run '*hopping*Ne50*'
    python plot_paircond.py --quantities dKt_h dKt_hd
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

#: key -> (panel title, colourbar label, printf format), as in plot_bondkin.py
QUANTITIES = {
    "dKt_h":  (r"$\Delta K_t$ (hole)",
               r"$K_t(R{=}1) - K_t(R{=}L/2)$, holes  $[t]$", "{:.4f}"),
    "dKt_d":  (r"$\Delta K_t$ (doublon)",
               r"$K_t(R{=}1) - K_t(R{=}L/2)$, doublons  $[t]$", "{:.4f}"),
    "dKt_hd": (r"$\Delta K_t$ hole $-$ doublon",
               r"$\Delta K_t^{\rm hole} - \Delta K_t^{\rm doublon}$  $[t]$", "{:.4f}"),
    "rho_h":  (r"$\rho(R{=}1)$ (hole)",
               r"$\rho(R{=}1) = K_{t_n}(R{=}1)/K_t(R{=}1)$, holes", "{:.3f}"),
    "rho_d":  (r"$\rho(R{=}1)$ (doublon)",
               r"$\rho(R{=}1) = K_{t_n}(R{=}1)/K_t(R{=}1)$, doublons", "{:.3f}"),
    "rho_hd": (r"$\rho(R{=}1)$ hole $-$ doublon",
               r"$\rho^{\rm hole}(R{=}1) - \rho^{\rm doublon}(R{=}1)$", "{:.3f}"),
    "W1_h":   (r"$\langle W\rangle(R{=}1)$ (hole)",
               r"$\langle W\rangle(R{=}1)$, holes: how often the pair occurs", "{:.4f}"),
    "W1_d":   (r"$\langle W\rangle(R{=}1)$ (doublon)",
               r"$\langle W\rangle(R{=}1)$, doublons: how often the pair occurs", "{:.4f}"),
}

DEFAULT_QUANTITIES = ("dKt_h", "dKt_d", "rho_h", "rho_hd")

#: the quantities built from K_tn, as in plot_bondkin.TN_DEPENDENT.  rho = K_tn/K_t is a
#: ratio of a correlator that does not act unless t_n does, so on a scan whose every
#: point has t_n = 0 -- a V or V^d sweep -- these are dropped and the Delta K_t panels,
#: which are about the bare hopping a bound pair gives up and are honest at t_n = 0, are
#: drawn alone.  A scan that varies t_n keeps all of them, t_n = 0 points included.
TN_DEPENDENT = ("rho_h", "rho_d", "rho_hd")

#: axis order of the stored array: [mean|var, hole|doublon, <W K_t>|<W K_tn>|<W>, Rx, Ry]
HOLE, DOUBLON = 0, 1
WKT, WKTN, W = 0, 1, 2


def _ratio(a, a_err, b, b_err):
    """a/b and its error, propagated as if the two were independent (they are not)."""
    if not b:
        return np.nan, np.nan
    r = a / b
    rel = np.hypot(a_err / a if a else np.nan, b_err / b)
    return float(r), float(abs(r) * rel)


def paircond_values(run):
    """{key: (value, error)} for one system, off its paircond file."""
    res, var = run.array("paircond")
    err = run.err(var)
    L = res.shape[-1]
    far = max(res.shape[-2], L) // 2

    def at(arr, s, c, d):
        """channel c of species s at displacement d, averaged over x and y"""
        return 0.5 * (arr[s, c, d, 0] + arr[s, c, 0, d])

    def at_err(s, c, d):
        return 0.5 * np.hypot(err[s, c, d, 0], err[s, c, 0, d])

    out, per_species = {}, {}
    for s, tag in ((HOLE, "h"), (DOUBLON, "d")):
        # K(R) = <W K> / <W>, at R = 1 and at the far reference
        k1, k1e = _ratio(at(res, s, WKT, 1), at_err(s, WKT, 1),
                         at(res, s, W, 1),   at_err(s, W, 1))
        kf, kfe = _ratio(at(res, s, WKT, far), at_err(s, WKT, far),
                         at(res, s, W, far),   at_err(s, W, far))
        rho, rhoe = _ratio(at(res, s, WKTN, 1), at_err(s, WKTN, 1),
                           at(res, s, WKT, 1),  at_err(s, WKT, 1))
        out[f"dKt_{tag}"] = (k1 - kf, float(np.hypot(k1e, kfe)))
        out[f"rho_{tag}"] = (rho, rhoe)
        out[f"W1_{tag}"] = (float(at(res, s, W, 1)), float(at_err(s, W, 1)))
        per_species[tag] = (k1 - kf, float(np.hypot(k1e, kfe)), rho, rhoe)

    (dh, dhe, rh, rhe), (dd, dde, rd, rde) = per_species["h"], per_species["d"]
    out["dKt_hd"] = (dh - dd, float(np.hypot(dhe, dde)))
    out["rho_hd"] = (rh - rd, float(np.hypot(rhe, rde)))
    return out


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
    p.add_argument("--ncols", type=int, default=2, help="panels per row (default: 2)")
    p.add_argument("--smooth", action=argparse.BooleanOptionalAction, default=True,
                   help="interpolate a two-parameter panel between its points instead of "
                        "drawing hard-edged cells (default: on)")
    p.add_argument("--keep_open", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--png", action=argparse.BooleanOptionalAction, default=True,
                   help="also write this figure as its own PNG.  summary_pdf.py turns it "
                        "off: there the figure is a page of the run's summary PDF")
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
        if not run.has("paircond"):
            continue
        Ne, L = run.Ne, run.L
        cells[cell_of(s, x_axis, y_axis)] = paircond_values(run)
        tn_of[cell_of(s, x_axis, y_axis)] = run.tn
        res, _ = run.array("paircond")
        anisotropy.append(abs(res[HOLE, WKT, 1, 0] - res[HOLE, WKT, 0, 1]))
    if not cells:
        raise SystemExit(f"no paircond file for any system of {model_dir.name} yet "
                         "(measure with --measure_only paircond)")

    quantities = [q for q in args.quantities if q in QUANTITIES]
    if not any(tn_of.values()):                        # see TN_DEPENDENT
        dropped = [q for q in quantities if q in TN_DEPENDENT]
        quantities = [q for q in quantities if q not in TN_DEPENDENT]
        if dropped:
            print(f"  t_n = 0 at every point, so {', '.join(dropped)} say nothing "
                  "and are not drawn")
        if not quantities:
            raise SystemExit(f"{model_dir.name} has t_n = 0 at every point, so "
                             f"{', '.join(args.quantities)} would all be empty; "
                             "ask for dKt_h or dKt_d instead")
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
        straddles = bool(finite) and min(finite) < 0 < max(finite)
        ax = scalar_panel(fig, gs[n // ncols, n % ncols], values, x_axis, y_axis, label,
                          smooth=args.smooth, fmt=fmt, cmap=DIV if straddles else SEQ)
        ax.set_title(title, fontsize=9.5, color=INK, pad=6)

    fig.suptitle(
        f"{model_dir.name}   |   pair-conditioned kinetic energy: {len(cells)} of "
        f"{len(systems)} points measured (hatched = not measured)   |   "
        f"$R{{=}}1$ and $R{{=}}L/2$ averaged over $x$ and $y$"
        + f"   |   $L={L}$, $N_e={Ne}$, {manifest.get('N_mc_measure', '?')} chains per point",
        fontsize=9, color=INK_MUTED, y=1.01)

    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / f"paircond_{model_dir.name}.png"
    if args.png:
        fig.savefig(out, dpi=args.dpi, facecolor=SURFACE, bbox_inches="tight")
    for key in quantities:
        vals = [v[key][0] for v in cells.values() if np.isfinite(v[key][0])]
        if vals:
            print(f"  {key:7}: spans [{min(vals):+.4f}, {max(vals):+.4f}]")
    # how often the conditioned pair actually occurs: the doublon one is small at
    # these fillings, so its column rests on far fewer configurations
    for tag, name in (("h", "hole"), ("d", "doublon")):
        w = [v[f"W1_{tag}"][0] for v in cells.values()]
        print(f"  <W>(R=1) {name:8}: {min(w):.5f} .. {max(w):.5f}")
    print(f"  |<W K_t>(1,0) - <W K_t>(0,1)| at most {max(anisotropy):.5f} over the sweep")
    print("pair-conditioned kinetics:", out if args.png else "(PDF page only)")
    if not args.keep_open:
        plt.close(fig)
    return out


if __name__ == "__main__":
    main(build_args().parse_args())
