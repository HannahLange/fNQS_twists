#!/usr/bin/env python
# --------------------------------------------------------------------------- #
# A copy of ~/FH+V_AFQMC/fNQS/plotting_scripts/plot_gap.py, taken on 2026-12-14, so
# that this directory draws its own figures without that tree on sys.path.  Here
# the scripts' HERE is fNQS_twists/ -- its own states/, results/ and figures/ --
# and HERE.parent is Tachys/, which carries plotstyle.py and NQS/plot_nqs.py.
# The two copies are independent from here on: a change wanted in both has to be
# made in both.
# --------------------------------------------------------------------------- #
"""p(k) by the mixed estimator, and the BCS gap Delta_k fitted to it, over the sweep.

``observables.calculate_mixed`` measures the momentum-space pair amplitude p(k) of
Roth, Chen, Sengupta and Georges, *Superconductivity in the two-dimensional Hubbard
model revealed by neural quantum states* (arXiv:2511.07566), their Eqs. 13-14: the
rank-one piece of ``M_{kk'} = <p^dag_k p_k'> - delta_{kk'} <n_{k,up}><n_{-k,dn}>``,
contracted on one index with the d-wave form factor and normalised by the condensate
density ``Cbar_p``.  The file is what that routine leaves behind; the fit it says is
"left to the plotting layer" is here, done the way their Appendix B.2 does it.

The extraction, Appendix B.  Decoupling the separable d-wave interaction
``V_{kk'} = -(V/N) g_k g_k'`` gives a self-consistent field proportional to the form
factor -- their Eq. B5 -- so the gap is a *single number* times the form factor,

    Delta_k = Delta g_k,   g_k = (cos k_y - cos k_x)/2

and the mean-field solution of the bilinear Hamiltonian, their Eq. B6, is

    p(k) = <p_k> = Delta_k / ( 2 [ (eps_k - mu)^2 + Delta_k^2 ]^{1/2} ).

(g_k here is this repo's: ``observables`` builds it from its own d-wave bond signs,
which is minus the paper's.  The sign cancels in Cbar_p and p(k) is fixed only up to
a sign by the square root in Eq. 13, so a fitted Delta is signed and only |Delta|
means anything; the Delta_k map is drawn with the same sign as the p(k) beside it.)

(Delta, mu) are then fitted to the measured p(k) as in their Appendix B.2,

    argmin  sum_k [ (p(k) - p_BCS(k; Delta, mu)) / sigma_p(k) ]^2
            + lambda [ n - n_BCS(Delta, mu) ]^2,     lambda very large

the second term being the number equation B8,

    n = (1/2N) sum_k [ 1 - (eps_k - mu) / ((eps_k - mu)^2 + Delta^2 g_k^2)^{1/2} ],

which fixes mu to the filling the run was actually done at rather than leaving it
free.  ``lambda`` very large is implemented as the constraint it stands for: for
each Delta, mu is *solved* from B8 at n = N_e/2N, and the fit is then one
dimensional in Delta.  That removes the one thing a two-parameter fit of this form
gets wrong -- a mu that drifts to a Fermi surface the system does not have.

One deliberate difference: the paper's fit is SNR weighted by sigma_p(k), because
p(k) is noisier outside the Fermi surface.  ``calculate_mixed`` stores no
per-sample variance for p(k) -- its variance slot is nan throughout -- so the fit
here is *unweighted*, which gives the noisy region outside the Fermi surface more
weight than the paper's does.  Measure sigma_p(k) and this becomes a one-line
change (pass ``weights`` to ``bcs_fit``).

What the page draws.  Above, over the run's own sweep: |Delta|, the condensate
amplitude ``sqrt(Cbar_p) = (1/N) sum_k g_k p(k)`` -- the cross-check against the Phi
of the pairing page -- and the fit residual.  Below, a sheet of maps per point,
``--maps`` choosing which:

    delta   Delta_k = Delta g_k, the extracted gap over the Brillouin zone
    p       the measured p(k)
    bcs     p_BCS(k) at the fitted (Delta, mu) -- the paper's Fig. 6c-d comparison
    resid   p(k) - p_BCS(k), where the form fails

Read Delta with the residual beside it.  A state with no pairing still has a p(k)
and the fit still returns a number; what says whether that number is a gap is
whether the BCS form describes the measured p(k) at all.  Above a residual of ~0.5
it does not, and Delta is a parametrisation.  (The paper fits at U = 2 and says the
fit "unsurprisingly degrades in quality" already at U = 4 and 6; these runs are at
U = 8 and above.)

Two caveats on the band.  ``eps_k = -2t(cos k_x + cos k_y) - 4t' cos k_x cos k_y``
is the *bare* band of the simulated (t, t'): U and t_n renormalise it, so mu is an
effective chemical potential in that band, not the interacting one.  And a point's
p(k) is nan wherever ``Cbar_p`` came out non-positive -- no order to normalise by --
which is a result and not missing data; those points are left empty, as Phi is.

    python plot_gap.py                          # the newest run that measured `mixed`
    python plot_gap.py --run '*hopping*Ne50*'
    python plot_gap.py --maps delta p bcs       # the paper's side-by-side, plus the gap
    python plot_gap.py --no-maps                # the fitted scales alone
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq, least_squares

SCRIPTS = Path(__file__).resolve().parent     # this folder: the sibling plotting scripts
HERE = SCRIPTS.parent                         # fNQS/: states/, results/ and figures/ live there
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.append(str(HERE.parent / "NQS"))
from plotstyle import DIV, INK, INK_MUTED, SEQ, SURFACE, style_colorbar
from plot_nqs import Run
from sweep_layout import cell_of, find_run, grid_shape, sweep_axes
from sweep_panel import scalar_panel

#: key -> (panel title, label, format).  The three numbers the sheet below is hard to
#: read off: the gap, the condensate amplitude, and whether the form fits at all.
OVERVIEWS = {
    "delta": (r"$|\Delta|$", r"$|\Delta|$  $[t]$, BCS fit (Eq. B6, $\mu$ from B8)", "{:.3f}"),
    "mu":    (r"$\mu$", r"$\mu$  $[t]$, from the number equation", "{:.2f}"),
    "phi":   (r"$\sqrt{\bar{C}_p}$",
              r"$\sqrt{\bar{C}_p} = \frac{1}{N}\sum_k g_k\, p(k)$", "{:.4f}"),
    "resid": (r"fit residual", r"RMS residual / RMS $p(k)$", "{:.2f}"),
}

DEFAULT_OVERVIEWS = ("delta", "phi", "resid")

#: key -> (what to draw per point, colourbar label).  `delta` is the extracted gap over
#: the Brillouin zone; `p` and `bcs` are the paper's Fig. 6c-d side by side.
MAPS = {
    "delta": r"$\Delta_k = \Delta\, g_k$  $[t]$",
    "p":     r"$p(k)$, measured",
    "bcs":   r"$p_{\mathrm{BCS}}(k)$ at the fitted $(\Delta, \mu)$",
    "resid": r"$p(k) - p_{\mathrm{BCS}}(k)$",
}

DEFAULT_MAPS = ("delta", "p")


def form_factor(L1, L2):
    """g_k = (cos k_y - cos k_x)/2, in ``observables``' sign convention"""
    kx = 2 * np.pi * np.arange(L1) / L1
    ky = 2 * np.pi * np.arange(L2) / L2
    return (np.cos(ky)[None, :] - np.cos(kx)[:, None]) / 2


def dispersion(L1, L2, t, tp):
    """eps_k of the bare (t, t') band, with this repo's sign conventions for H"""
    kx = 2 * np.pi * np.arange(L1) / L1
    ky = 2 * np.pi * np.arange(L2) / L2
    cx, cy = np.cos(kx)[:, None], np.cos(ky)[None, :]
    return -2 * t * (cx + cy) - 4 * tp * cx * cy


def bcs_p(delta, mu, g, eps):
    """p_BCS(k) = Delta_k / 2 sqrt((eps_k - mu)^2 + Delta_k^2), their Eq. B6"""
    gap = delta * g
    return gap / (2 * np.sqrt((eps - mu) ** 2 + gap ** 2) + 1e-30)


def filling(delta, mu, g, eps):
    """n(Delta, mu) of the number equation B8: electrons per site per spin"""
    gap = delta * g
    E = np.sqrt((eps - mu) ** 2 + gap ** 2)
    # at Delta = 0 exactly on the Fermi level, (eps - mu)/E is 0/0; the BCS value there
    # is half occupation, which is what np.where gives by taking the ratio to be 0
    ratio = np.where(E > 0, (eps - mu) / np.where(E > 0, E, 1.0), 0.0)
    return float(np.mean(1.0 - ratio) / 2)


def chemical_potential(delta, g, eps, n_target):
    """mu solving the number equation at this Delta -- the lambda -> infinity constraint.

    n(mu) is non-decreasing, so this is a bracketed root and not a fit: it is bisected
    over a bracket a band width wider than the band on each side, which covers any
    filling the equation can reach.  A target outside the open interval (0, 1) -- the
    empty and the full band -- has no finite root, and nan is returned.
    """
    if not 0 < n_target < 1:
        return np.nan
    lo, hi = float(eps.min()) - 2 * float(np.ptp(eps)) - 1, float(eps.max()) + 2 * float(np.ptp(eps)) + 1
    f_lo, f_hi = filling(delta, lo, g, eps) - n_target, filling(delta, hi, g, eps) - n_target
    if f_lo > 0 or f_hi < 0:
        return np.nan
    return float(brentq(lambda m: filling(delta, m, g, eps) - n_target, lo, hi, xtol=1e-10))


def bcs_fit(p_k, t, tp, Ne, weights=None, starts=(0.01, 0.05, 0.2, 1.0)):
    """(Delta, mu, relative residual, p_BCS map) of the Appendix B.2 fit to one p(k).

    One free parameter, Delta: mu follows from it through the number equation at the
    run's own filling, which is the paper's lambda -> infinity constraint done exactly.
    The one-dimensional minimisation is still started from several magnitudes of Delta
    -- `starts`, in units of the system's own t, of either sign -- since the residual is
    flat in Delta wherever the gap is far below the level spacing of the finite cluster
    and can hold a shallow local minimum there.

    `weights` is 1/sigma_p(k), the paper's SNR weighting; None (the default, and all
    that these files support) weights every k point equally.
    """
    L1, L2 = p_k.shape
    g, eps = form_factor(L1, L2), dispersion(L1, L2, t, tp)
    finite = np.isfinite(p_k)
    if finite.sum() < 4:
        return np.nan, np.nan, np.nan, np.full_like(p_k, np.nan)
    w = np.ones_like(p_k) if weights is None else np.asarray(weights)
    scale = float(np.sqrt(np.mean(p_k[finite] ** 2)))
    n_target = Ne / (2 * L1 * L2)

    def residual(params):
        delta = float(params[0])
        mu = chemical_potential(delta, g, eps, n_target)
        if not np.isfinite(mu):
            return np.full(int(finite.sum()), 1e3)
        return ((bcs_p(delta, mu, g, eps) - p_k) * w)[finite]

    best = None
    for d0 in starts:
        for sign in (1.0, -1.0):
            fit = least_squares(residual, [sign * d0 * t], method="lm", max_nfev=2000)
            if best is None or fit.cost < best.cost:
                best = fit
    delta = float(best.x[0])
    mu = chemical_potential(delta, g, eps, n_target)
    rms = float(np.sqrt(np.mean(best.fun ** 2)))
    return delta, mu, (rms / scale if scale else np.nan), bcs_p(delta, mu, g, eps)


def point_values(run):
    """(maps, {overview key: (value, error)}) for one system, off its mixed file.

    The mixed file's variance slot is nan throughout -- p(k) is built from a Fourier
    transform of the measured H(w) and the one-body densities, and no per-sample
    variance of the combination is kept -- so these numbers carry no error bar and the
    panels show none.  The residual stands in for one: it is what the fit could not
    account for, which on 64 k-points is dominated by the Monte Carlo noise once the
    form fits at all.
    """
    res, _ = run.array("mixed")
    p_k = res[0]
    if not np.isfinite(p_k).any():
        return None, None          # Cbar_p was non-positive: no order to normalise by
    delta, mu, resid, p_bcs = bcs_fit(p_k, run.t, run.tp, run.Ne)
    # p = c_m / sqrt(Cbar) and (1/N) sum_k g_k c_m = Cbar, so this recovers sqrt(Cbar):
    # the same condensate density Phi^2 measures, from the file alone
    phi = float(np.sum(form_factor(*p_k.shape) * p_k) / p_k.size)
    maps = {"delta": delta * form_factor(*p_k.shape), "p": p_k, "bcs": p_bcs,
            "resid": p_k - p_bcs}
    return maps, {"delta": (abs(delta), None), "mu": (mu, None),
                  "phi": (phi, None), "resid": (resid, None)}


def build_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--states", type=Path, default=HERE / "states")
    p.add_argument("--results", type=Path, default=HERE / "results")
    p.add_argument("--run", default="*", metavar="PATTERN",
                   help="the foundation run to draw (default: the newest one)")
    p.add_argument("--overviews", nargs="+", choices=tuple(OVERVIEWS),
                   default=list(DEFAULT_OVERVIEWS),
                   help="which panels above the sheets, in this order (default: "
                        + ", ".join(DEFAULT_OVERVIEWS) + ")")
    p.add_argument("--maps", nargs="+", choices=tuple(MAPS), default=list(DEFAULT_MAPS),
                   help="which sheet(s) of Brillouin-zone maps below them, in this order: "
                        "'delta' the extracted gap, 'p' the measured amplitude, 'bcs' the "
                        "fitted one, 'resid' their difference (default: "
                        + ", ".join(DEFAULT_MAPS) + ")")
    p.add_argument("--no-maps", dest="maps", action="store_const", const=[],
                   help="no sheets: the fitted scales alone")
    p.add_argument("--clip", type=float, default=100.0,
                   help="percentile of |value| a sheet's shared colour scale saturates at")
    p.add_argument("--overview_clip", type=float, default=90.0, metavar="PCT",
                   help="percentile the colour scale of an overview panel saturates at. A "
                        "fit that runs away at one point of the sweep -- which the residual "
                        "panel is there to catch -- would otherwise take the whole scale and "
                        "leave every other cell the same colour. The printed numbers are the "
                        "measured ones either way (default: %(default)s)")
    p.add_argument("--smooth", action=argparse.BooleanOptionalAction, default=True,
                   help="interpolate a two-parameter overview between its points "
                        "(default: on); the printed numbers are exact either way")
    p.add_argument("--keep_open", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--png", action=argparse.BooleanOptionalAction, default=True,
                   help="also write this figure as its own PNG.  summary_pdf.py turns it off: "
                        "there the figure becomes a page of the run's summary PDF and a PNG "
                        "beside it would be a second copy to keep in step (default: on)")
    p.add_argument("--outdir", type=Path, default=HERE / "figures")
    p.add_argument("--dpi", type=int, default=170)
    return p


def draw_sheet(fig, cell, maps, xs, ys, x_axis, y_axis, label, clip, bottom):
    """one sheet of Brillouin-zone maps, laid out as the sweep; k = 0 at a cell's centre"""
    nrows, ncols = len(ys), len(xs)
    gs = cell.subgridspec(nrows, ncols, hspace=0.015, wspace=0.015)
    stack = np.array([m for m in maps.values()])
    vmax = float(np.nanpercentile(np.abs(stack), clip)) or 1.0
    im, axes = None, []
    for j in range(nrows):
        for i in range(ncols):
            ax = fig.add_subplot(gs[nrows - 1 - j, i])            # second coupling upward
            axes.append(ax)
            ax.set_xticks([]), ax.set_yticks([])
            for side in ax.spines.values():
                side.set(color="#d8d7d3", linewidth=0.6)
            m = maps.get((i, j))
            if m is not None:
                im = ax.imshow(np.fft.fftshift(m).T, origin="lower", cmap=DIV,
                               vmin=-vmax, vmax=vmax, interpolation="nearest")
            else:
                ax.set_facecolor(SURFACE)
            if i == 0 and y_axis:
                ax.set_ylabel(f"{ys[j]:g}", fontsize=8, color=INK_MUTED, rotation=0,
                              ha="right", va="center", labelpad=8)
            if j == 0 and x_axis and bottom:
                ax.set_xlabel(f"{xs[i]:g}", fontsize=8, color=INK_MUTED, labelpad=4)
    if im is not None:
        cb = style_colorbar(fig.colorbar(im, ax=axes, fraction=0.03, pad=0.01, shrink=0.6))
        cb.set_label(label, color=INK_MUTED, fontsize=10)
    return axes


def main(args):
    model_dir, manifest = find_run(args.states, args.run)
    systems = manifest["systems"]
    x_axis, y_axis = grid_shape(sweep_axes(systems))
    xs = x_axis[2] if x_axis else [None]
    ys = y_axis[2] if y_axis else [None]

    maps, scalars, unordered, Ne, L = {}, {}, 0, None, None
    for s in systems:
        run = Run(s["stem"], args.results, args.states)
        if not run.has("mixed"):
            continue
        Ne, L = run.Ne, run.L
        point_maps, values = point_values(run)
        if point_maps is None:
            unordered += 1
            continue
        maps[cell_of(s, x_axis, y_axis)] = point_maps
        scalars[cell_of(s, x_axis, y_axis)] = values
    if not scalars:
        raise SystemExit(
            f"no usable mixed file for any system of {model_dir.name} yet "
            f"(measure with --observables mixed)" if not unordered else
            f"{unordered} system(s) of {model_dir.name} have a mixed file, but every one of "
            "them came out with Cbar_p <= 0: there is no p(k) to fit")

    overviews = [q for q in args.overviews if q in OVERVIEWS]
    sheets = [m for m in args.maps if m in MAPS]
    nrows, ncols = len(ys), len(xs)
    sheet_h = 1.25 * nrows + 1.2
    over_h = (3.4 if y_axis is None else max(3.4, 0.38 * nrows + 1.6))
    fig = plt.figure(figsize=(max(1.25 * ncols + 1.6, 5.0 * len(overviews)),
                              over_h + sheet_h * len(sheets)),
                     layout="constrained", facecolor=SURFACE)
    fig.set_constrained_layout_pads(hspace=0.015, wspace=0.015)
    outer = fig.add_gridspec(1 + len(sheets), 1,
                             height_ratios=[over_h] + [sheet_h] * len(sheets))
    top = outer[0].subgridspec(1, len(overviews))
    for n, key in enumerate(overviews):
        title, label, fmt = OVERVIEWS[key]
        values = {c: v[key] for c, v in scalars.items()}
        ax = scalar_panel(fig, top[0, n], values, x_axis, y_axis, label,
                          smooth=args.smooth, fmt=fmt, cmap=SEQ, clip=args.overview_clip)
        ax.set_title(title, fontsize=9.5, color=INK, pad=6)

    for n, key in enumerate(sheets):
        draw_sheet(fig, outer[1 + n], {c: m[key] for c, m in maps.items()}, xs, ys,
                   x_axis, y_axis, MAPS[key], args.clip, bottom=(n == len(sheets) - 1))
    if x_axis and sheets:
        fig.supxlabel(x_axis[1], fontsize=11, color=INK)

    fig.suptitle(
        f"{model_dir.name}   |   pair amplitude by the mixed estimator: {len(scalars)} of "
        f"{len(systems)} points fitted"
        + (f", {unordered} with $\\bar{{C}}_p\\leq 0$ (no order to normalise by)"
           if unordered else "")
        + r"   |   arXiv:2511.07566 App. B: $\Delta_k = \Delta g_k$, "
          r"$p_{\rm BCS}(k) = \Delta_k/2\sqrt{(\epsilon_k-\mu)^2+\Delta_k^2}$, "
          r"$\mu$ from the number equation at $n = N_e/2N$"
        + (r"   |   each cell is one point's Brillouin zone, $k=0$ at the centre"
           if sheets else "")
        + f"   |   $L={L}$, $N_e={Ne}$, {manifest.get('N_mc_measure', '?')} chains per point",
        fontsize=9, color=INK_MUTED, y=1.01)

    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / f"pair_gap_{model_dir.name}.png"
    if args.png:
        fig.savefig(out, dpi=args.dpi, facecolor=SURFACE, bbox_inches="tight")
    for key in ("delta", "mu", "phi", "resid"):
        vals = [v[key][0] for v in scalars.values() if np.isfinite(v[key][0])]
        if vals:
            print(f"  {key:5}: spans [{min(vals):+.4f}, {max(vals):+.4f}]")
    worst = max(scalars.values(), key=lambda v: v["resid"][0] if np.isfinite(v["resid"][0]) else 0)
    print(f"  worst fit: residual {worst['resid'][0]:.2f} of RMS p(k)"
          "   (above ~0.5 the BCS form is not describing the data)")
    print("pair gap:", out if args.png else "(PDF page only)")
    if not args.keep_open:
        plt.close(fig)
    return out


if __name__ == "__main__":
    main(build_args().parse_args())
