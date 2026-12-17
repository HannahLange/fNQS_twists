#!/usr/bin/env python
# --------------------------------------------------------------------------- #
# A copy of ~/FH+V_AFQMC/fNQS/plotting_scripts/plot_translation.py, taken on 2026-12-14, so
# that this directory draws its own figures without that tree on sys.path.  Here
# the scripts' HERE is fNQS_twists/ -- its own states/, results/ and figures/ --
# and HERE.parent is Tachys/, which carries plotstyle.py and NQS/plot_nqs.py.
# The two copies are independent from here on: a change wanted in both has to be
# made in both.
# --------------------------------------------------------------------------- #
"""Is the trained state translation invariant?  <T_d> over the sweep, and where it is not.

``observables.calculate_translation`` measures the expectation of every lattice
translation,

    <T_d> = < sign(perm_d) psi(T_{-d} x) / psi(x) >,

one number per displacement d, saved as [mean, var] of shape (2, L, L).  A state
that is an exact eigenstate of every T_d with eigenvalue 1 -- a K = 0 state -- has
<T_d> = 1 for all d.  The SBP (pairing) ansatz is one by construction, for any
parameters; a determinant head is *not*, because its orbitals are free to pick out
sites, so this is the page that says whether the det runs broke the symmetry or kept
it.  It is a property of the ansatz and the sampling, not of the Hamiltonian, which
is why the interesting reading is how the deviation moves over the sweep.

Three panels:

    dev    max_d |<T_d> - 1| over the L*L - 1 non-trivial translations: the worst
           violation at that point of the sweep, in absolute terms
    sigma  the same maximum, each deviation first divided by its own error bar:
           how much of `dev` is a real violation and how much is Monte Carlo noise.
           Under ~2 the state is invariant as far as these samples can tell
    nK0    n(K = 0) = (1/N) sum_d <T_d>, the weight the state carries in the zero
           momentum sector.  1 for a K = 0 state; less than 1 says the weight has
           leaked into other K, and *that* is what makes a momentum projection or a
           momentum reading of the run meaningless

...then, beside them, the full <T_d> map of the single worst point, so a violation
that is one rogue displacement is told apart from one spread over the whole lattice.

Only a run measured with ``--observables translation`` has these files; a run
without them says so and draws nothing.

    python plot_translation.py                        # the newest run that has them
    python plot_translation.py --run '*det*' --states ../fNQS_det/states \\
        --results ../fNQS_det/results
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
sys.path.append(str(HERE.parent / "NQS"))
from plotstyle import DIV, GRID, INK, INK_MUTED, SEQ, SURFACE, style_colorbar
from plot_nqs import Run, centered
from sweep_layout import cell_of, find_run, grid_shape, sweep_axes
from sweep_panel import scalar_panel

#: key -> (panel title, colourbar label, printf format)
QUANTITIES = {
    "dev":   (r"$\max_d |\langle T_d\rangle - 1|$",
              r"$\max_{d \neq 0} |\langle T_d\rangle - 1|$", "{:.0e}"),
    "sigma": (r"$\max_d |\langle T_d\rangle - 1| / \sigma_d$",
              r"worst deviation in units of its own error bar", "{:.1f}"),
    # the *deficit*, not n(K = 0) itself: the number is 1 to four decimal places
    # wherever the ansatz works, and a panel of 121 cells reading "1.000" says nothing.
    # What the page is about is how far from 1 it is, which is this
    "nK0":   (r"$1 - n(K = 0)$",
              r"$1 - n(K=0)$,  $n(K=0) = \frac{1}{N}\sum_d \langle T_d\rangle$",
              "{:.0e}"),
}

DEFAULT_QUANTITIES = ("dev", "sigma", "nK0")

#: a deviation under this many error bars is noise, not a broken symmetry.  It is the
#: line the summary sentence is written against, and the contour drawn on the `sigma`
#: panel; 2 sigma on one of L*L - 1 displacements is not much of a claim either way,
#: which is why the headline number is `dev` and this only qualifies it.
NOISE_SIGMA = 2.0

#: and how large a deviation has to be before it matters at all, whatever its
#: significance.  <T_d> = 1 +- 1e-4 is a translation invariant state by any use the
#: rest of this work makes of the symmetry -- even where the samples resolve the 1e-4.
ABS_TOL = 1e-3


def translation_values(run):
    """``(dev, sigma, nK0, T, T_err)`` for one system, off its translation file.

    ``T`` is the full (L, L) map of <T_d> and ``T_err`` its error; the three scalars
    are what the sweep panels draw.  d = 0 is the identity, whose <T_0> = 1 exactly
    and carries no information -- it is excluded from the two maxima and kept in the
    n(K = 0) sum, where it belongs.
    """
    res, var = run.array("translation")
    err = run.err(var)
    off = np.ones(res.shape, dtype=bool)
    off[0, 0] = False                                   # the identity
    dev = np.abs(res - 1.0)
    # the error of <T_0> is zero, so the ratio there would be a division by zero even
    # with the deviation itself zero: the mask keeps it out of both maxima
    with np.errstate(invalid="ignore", divide="ignore"):
        sig = np.where(err > 0, dev / err, np.where(dev > 0, np.inf, 0.0))
    # the error of each panel's own number: of the one <T_d> the maximum picked out,
    # and of the mean over d for n(K = 0).  `sigma` is already in units of an error
    # bar and has none of its own, which `nan` is how a sweep panel is told
    worst = np.unravel_index(int(np.argmax(np.where(off, dev, -1.0))), dev.shape)
    nK0_err = float(np.sqrt((err ** 2).sum())) / err.size
    return ((float(dev[off].max()), float(err[worst])),
            (float(sig[off].max()), float("nan")),
            (float(1.0 - res.mean()), nK0_err), res, err)


def worst_map(ax, T, T_err, label):
    """the full <T_d> map of one system, d = 0 at the centre, on a diverging scale

    Centred on 1, not on 0: the quantity's null hypothesis is <T_d> = 1 everywhere,
    so the neutral colour has to mean "invariant" and the two wings the two ways of
    failing.  The half-width is the largest deviation on the map, so the scale is as
    tight as the data and a clean run reads as a flat, neutral square rather than as
    a map of its own noise.
    """
    m = centered(T)
    half = max(float(np.abs(m - 1.0).max()), 1e-6)
    im = ax.imshow(m.T, origin="lower", cmap=DIV, vmin=1 - half, vmax=1 + half)
    L1, L2 = T.shape
    ax.set_xticks(range(m.shape[0]), [str(x) for x in range(-(L1 // 2), L1 // 2 + 1)],
                  fontsize=7)
    ax.set_yticks(range(m.shape[1]), [str(y) for y in range(-(L2 // 2), L2 // 2 + 1)],
                  fontsize=7)
    ax.set_xlabel("$d_x$", fontsize=8.5, color=INK_MUTED)
    ax.set_ylabel("$d_y$", fontsize=8.5, color=INK_MUTED)
    ax.set_title(label, fontsize=9.5, color=INK, pad=6)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.tick_params(colors=INK_MUTED, length=0)
    cb = style_colorbar(ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03))
    cb.set_label(r"$\langle T_d\rangle$", color=INK_MUTED, fontsize=8)
    # the worst cell named on the map itself: a violation at d = (1, 0) and one at
    # d = (L/2, L/2) mean different things, and a colour alone does not say which
    off = np.abs(T - 1.0)
    off[0, 0] = -1.0
    dx, dy = np.unravel_index(int(np.argmax(off)), T.shape)
    ax.annotate(f"worst: $d = ({dx}, {dy})$,  "
                rf"$\langle T_d\rangle - 1 = {T[dx, dy] - 1:+.2e} \pm "
                rf"{T_err[dx, dy]:.1e}$",
                xy=(0.5, -0.17), xycoords="axes fraction", ha="center", va="top",
                fontsize=8, color=INK_MUTED)


def build_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--states", type=Path, default=HERE / "states")
    p.add_argument("--results", type=Path, default=HERE / "results")
    p.add_argument("--run", default="*", metavar="PATTERN",
                   help="the foundation run to draw (default: the newest one)")
    p.add_argument("--quantities", nargs="+", choices=tuple(QUANTITIES),
                   default=list(DEFAULT_QUANTITIES),
                   help="which sweep panels, in this order (default: "
                        + ", ".join(DEFAULT_QUANTITIES) + ")")
    p.add_argument("--map", action=argparse.BooleanOptionalAction, default=True,
                   help="also draw the full <T_d> map of the worst point (default: on)")
    p.add_argument("--smooth", action=argparse.BooleanOptionalAction, default=True,
                   help="interpolate a two-parameter panel between its points instead "
                        "of drawing hard-edged cells (default: on)")
    p.add_argument("--keep_open", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--png", action=argparse.BooleanOptionalAction, default=True,
                   help="also write this figure as its own PNG (summary_pdf.py turns "
                        "it off: there the figure is a page of the run's PDF)")
    p.add_argument("--outdir", type=Path, default=HERE / "figures")
    p.add_argument("--dpi", type=int, default=170)
    return p


def main(args):
    model_dir, manifest = find_run(args.states, args.run)
    systems = manifest["systems"]
    x_axis, y_axis = grid_shape(sweep_axes(systems))

    cells, maps, Ne, L = {}, {}, None, None
    for s in systems:
        run = Run(s["stem"], args.results, args.states)
        if not run.has("translation"):
            continue
        Ne, L = run.Ne, run.L
        cell = cell_of(s, x_axis, y_axis)
        dev, sig, nK0, T, T_err = translation_values(run)
        cells[cell] = {"dev": dev, "sigma": sig, "nK0": nK0}
        maps[cell] = (s["label"], T, T_err)
    if not cells:
        raise SystemExit(f"no translation file for any system of {model_dir.name} yet "
                         "(measure with --observables translation)")

    quantities = [q for q in args.quantities if q in QUANTITIES]
    worst = max(cells, key=lambda c: cells[c]["dev"][0])
    panels = len(quantities) + (1 if args.map else 0)
    ncols = min(panels, 4)
    nrows = -(-panels // ncols)
    line = y_axis is None
    fig = plt.figure(figsize=(5.2 * ncols, (3.4 if line else 3.0) * nrows + 0.8),
                     layout="constrained", facecolor=SURFACE)
    gs = fig.add_gridspec(nrows, ncols)
    for n, key in enumerate(quantities):
        title, label, fmt = QUANTITIES[key]
        values = {c: v[key] for c, v in cells.items()}
        ax = scalar_panel(fig, gs[n // ncols, n % ncols], values, x_axis, y_axis, label,
                          smooth=args.smooth, fmt=fmt, cmap=SEQ)
        ax.set_title(title, fontsize=9.5, color=INK, pad=6)
    if args.map:
        n = len(quantities)
        worst_map(fig.add_subplot(gs[n // ncols, n % ncols]), maps[worst][1],
                  maps[worst][2], f"worst point: {maps[worst][0]}")

    devs = [v["dev"][0] for v in cells.values()]
    sigs = [v["sigma"][0] for v in cells.values()]
    # The verdict, in the title, so the page answers its own question without being read.
    # Two thresholds and not one: with 7744 chains the error on <T_d> is ~1e-5, so a
    # deviation of 1e-4 is ten sigma and still nothing -- significance alone would
    # condemn a state that is invariant to four decimal places.  The absolute size is
    # the verdict; sigma only says whether what is left is resolved or is noise.
    worst_dev, worst_sig = max(devs), max(sigs)
    if worst_dev < ABS_TOL:
        resolved = ("resolved but negligible" if worst_sig >= NOISE_SIGMA
                    else "and that is within the Monte Carlo error")
        verdict = (rf"invariant: $\max_d |\langle T_d\rangle - 1| = {worst_dev:.1e}$ "
                   rf"over the whole sweep ({worst_sig:.0f}$\sigma$, {resolved})")
    else:
        verdict = (f"{sum(d >= ABS_TOL for d in devs)} of {len(cells)} points break it by "
                   rf"more than {ABS_TOL:g}: worst $\max_d |\langle T_d\rangle - 1| = "
                   rf"{worst_dev:.4f}$ ({worst_sig:.1f}$\sigma$)")
    fig.suptitle(
        f"{model_dir.name}   |   translation invariance: {len(cells)} of {len(systems)} "
        f"points measured (hatched = not measured)   |   {verdict}"
        f"   |   $L={L}$, $N_e={Ne}$, {manifest.get('N_mc_measure', '?')} chains per point",
        fontsize=9, color=INK_MUTED, y=1.06 if nrows == 1 else 1.01)

    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / f"translation_{model_dir.name}.png"
    if args.png:
        fig.savefig(out, dpi=args.dpi, facecolor=SURFACE, bbox_inches="tight")
    deficits = [v["nK0"][0] for v in cells.values()]
    print(f"  max_d |<T_d> - 1|: spans [{min(devs):.2e}, {max(devs):.2e}] over the sweep")
    print(f"  the same over its error bar: spans [{min(sigs):.1f}, {max(sigs):.1f}] sigma")
    print(f"  1 - n(K=0): spans [{min(deficits):+.2e}, {max(deficits):+.2e}]  "
          "(0 for a K = 0 state)")
    print(f"  worst point: {maps[worst][0]}, max |<T_d> - 1| = {cells[worst]['dev'][0]:.2e} "
          f"({cells[worst]['sigma'][0]:.1f} sigma)")
    print("translation:", out if args.png else "(PDF page only)")
    if not args.keep_open:
        plt.close(fig)
    return out


if __name__ == "__main__":
    main(build_args().parse_args())
