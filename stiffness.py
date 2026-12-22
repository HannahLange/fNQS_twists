#!/usr/bin/env python
"""The superfluid stiffness from the curvature of E(theta) at zero flux.

A small uniform charge twist ``theta`` is a phase gradient imposed on the
condensate.  The energy it costs is quadratic,

    E(theta) = E(0) + 1/2 * (d2E/dtheta2) theta^2 + O(theta^4),

and that curvature *is* the stiffness: a state that can relax the gradient pays
nothing and a rigid one pays the full price.  Two normalisations are quoted,
because both are in use and they differ by L^2:

    D_theta = (1/N) d2E/dtheta2          theta = the twist across the whole torus
    rho_s   = (1/N) d2E/dphi2 = L^2 D_theta    phi = theta/L, the phase per bond,
                                               i.e. the vector potential

Three scales are quoted beside it -- the bare ``t``, ``t_eff = t + t_n n`` and
``t_eff = t + t_n`` (n = 1), the last being the unit the U/t rescaling of a t_n sweep
is defined in -- because ``rho_s`` is an energy and a sweep that moves ``t`` with
``t_n`` cannot be read in bare units.

``rho_s`` is the one to compare between sizes: it is the response to a field, not
to a boundary condition, so it has a thermodynamic limit while ``D_theta`` falls
off as 1/L^2.  The effective mass follows from it as ``n/m* = rho_s`` with
``n = Ne/N``, so

    m*/m = n / rho_s,

in units where the free band gives ``rho_s = 2 t n`` at low density -- the number
printed beside it, so that a stiffness can be read as a fraction of the free one
rather than as a bare energy.

What the fit is
---------------
Least squares of ``E = a + b theta + c theta^2 (+ d theta^4)``, weighted by each
twist's own error bar, over the twists of a 'flux' run.  ``b`` is not dropped: it
must be zero by time reversal, so the fit reports it, and a ``b`` that is not zero
within its error is the run telling you that the sampling or the phase head has a
bias the curvature inherits.  The quartic term is included when there are enough
points, because leaving a real quartic out biases ``c``.

What `current_full` adds
------------------------
``<dH/dtheta>`` is dE/dtheta only for a stationary state.  Measuring the run with
``--measure_groups current_full`` also gives the response term

    R = 2 Re < (O_theta - <O_theta>)* (E_loc - E) >,   O_theta = d log psi/d theta,

so that the fitted slope is the derivative of the variational curve rather than its
Hellmann-Feynman part.  Three pages come out of it, and they are separate because
they answer separate questions: ``current_full`` (is HF right here?), ``fit`` (what
slope do those points give?) and ``stiffness`` (what does that slope mean, across the
sweep?).  Each skips itself with a printed line where the files are not there.

    python stiffness.py                                # every flux run here -> four PNGs
    python stiffness.py --figures energy               # E(theta) instead, as stiffness_energy.png
    python stiffness.py --figures current_full fit stiffness   # the three current_full pages
    python stiffness.py --run 'fNQS_flux_*tn-0.5*'     # a selection
    python stiffness.py --states ../fNQS_k/states --results ../fNQS_k/results

Rectangles, and twists along y
------------------------------
A run on an Lx x Ly torus (``run_fnqs.py --Lx --Ly``) twists x and y in one batch
(``--flux_axes xy``): the x cut (theta, 0) and the y cut (0, theta).  Every run is
read once per axis that has a cut of at least three twists through theta = 0, and
each axis is a row of its own -- its own E(theta_a), its own current component
dE/dtheta_a (slot a of the ``current``/``current_full`` files), its own fit and

    rho_s^a = (L_a^2 / N) d2E/dtheta_a^2,     N = Lx Ly,

against the U = 0 band's own curvature along that axis.  On a square x-only run this
is exactly the single row it always was.  A run read along both axes is drawn in one
colour per run, the y row darker, and labelled by axis.  ``--axis`` picks one.
"""
import argparse
import fnmatch
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_hex, to_rgb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from plotstyle import (AFQMC_C, CATEGORICAL, GRID, INK, INK_MUTED, MARKERS, REF_C,
                       SURFACE, legend, style)
sys.path.append(str(HERE.parent / "NQS"))   # append: NQS/ must not shadow fNQS/ modules
from plot_nqs import obs_path

sys.path.insert(0, str(HERE))
from hamiltonian import lattice_dims, lattice_name

#: an axis index as it is named in labels
AXIS_NAMES = ("x", "y")


def dims_of(manifest):
    """(Lx, Ly) of a run: the manifest's Lx/Ly, or its L for a square run written before
    rectangles existed"""
    if manifest.get("Lx") is not None and manifest.get("Ly") is not None:
        return int(manifest["Lx"]), int(manifest["Ly"])
    return lattice_dims(manifest["L"])


def axis_of(manifest):
    """which twist axis a row of `found` reads: 0 (x) or 1 (y).  Set by `collect` on its
    per-row copy of the manifest; a manifest straight from disk reads as x"""
    return int(manifest.get("_axis", 0))


def _on_axis(entry, axis):
    """the charge twist of manifest entry `entry` along `axis`, or None if it is off
    that cut (its other charge component is nonzero).

    The spin twist is not looked at: a flux run's twists all share one spin flux
    (the README's rectangle plan puts the charge window about a fixed theta_s), so it
    does not separate the cuts."""
    tx, ty = float(entry.get("theta_x", 0.0)), float(entry.get("theta_y", 0.0))
    along, across = (tx, ty) if axis == 0 else (ty, tx)
    return along if across == 0.0 else None


def measured(results, stem, name):
    """One observable file of one stem, in either results/ layout, or None.

    ``obs_path`` reads both the flat ``results/<name>_<stem>.npy`` and the
    per-network ``results/<network>/<name>/<name>_<stem>.npy`` run_fnqs.py writes."""
    path = obs_path(results, name, stem)
    return np.load(path) if path.exists() else None


def curve_value(model_dir, entry, window):
    """(E/N, Var(E_loc)/N) from the tail of one twist's training curve, or (nan, nan)."""
    path = (model_dir if isinstance(model_dir, JointSlice) else Path(model_dir)) / entry["energy_file"]
    if not path.exists():
        return np.nan, np.nan
    rows = np.load(path)
    tail = rows[-min(window, len(rows)):]
    return float(np.mean(tail[:, 1])), float(np.nanmean(tail[:, 2]))


def build_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--states", type=Path, default=HERE / "states")
    p.add_argument("--results", type=Path, default=HERE / "results",
                   help="where the measured files (energy_meas_*) are")
    p.add_argument("--window", type=int, default=200,
                   help="training-curve steps averaged for a twist with no measured file; "
                        "such a twist carries no error bar and is only used if --curve")
    p.add_argument("--curve", action="store_true",
                   help="fall back to the tail of the training curve where a twist has no "
                        "measured energy.  Off by default: a curve mean has no error bar, so "
                        "it enters the weighted fit with an invented weight")
    p.add_argument("--run", default="*flux*", metavar="PATTERN",
                   help="which twisted runs to read (default: every flux run). A coupling "
                        "sweep that happens to match is skipped, not read")
    p.add_argument("--all_lr", action="store_true",
                   help="keep every run that matches.  By default, of runs whose names "
                        "differ only in their _lr<eta> suffix -- a flux run retrained at "
                        "another step size -- only the one at the SMALLEST eta is read, and "
                        "the others are named as dropped")
    p.add_argument("--axis", choices=("x", "y", "both"), default="both",
                   help="which twist axis to fit: each run is read once per axis that has "
                        "a cut of >= 3 twists through theta = 0 (default: both, which on an "
                        "x-only run is x alone)")
    p.add_argument("--quartic", action=argparse.BooleanOptionalAction, default=True,
                   help="include a theta^4 term when there are enough twists (default: on)")
    p.add_argument("--trim", action=argparse.BooleanOptionalAction, default=True,
                   help="where the current fit of a run has a cubic term nonzero beyond "
                        "2 sigma (dE/dtheta curves at large theta), refit it without the "
                        "twists at the largest |theta| (both signs, so the window stays "
                        "symmetric).  One cut, decided on J_HF + R (on J_HF where there "
                        "is no current_full), applied to every current fit of that run "
                        "and axis; the excluded twists stay on the figures, crossed out "
                        "(default: on)")
    p.add_argument("--figures", nargs="+", choices=list(FIGURES),
                   default=["current", "current_full", "fit", "stiffness"],
                   help="which figures to draw.  `current` (the default, written as "
                        "stiffness.png) is J = dE/dtheta against theta, every twisted run on "
                        "one axes, whose slope at theta = 0 is the stiffness; `energy` is the "
                        "same fit seen as E(theta) with the stiffness beside it, written as "
                        "stiffness_energy.png.  The three pages of a current_full run are "
                        "`current_full` (J_hf against J_hf + R, as measured, "
                        "stiffness_current_full.png), `fit` (the weighted slope and its "
                        "pulls, stiffness_fit.png) and `stiffness` (rho_s and m*/m across "
                        "the sweep, from both estimators, stiffness_rho.png); each skips "
                        "itself where the files are missing")
    p.add_argument("--png", action=argparse.BooleanOptionalAction, default=True,
                   help="write the figure as a PNG (default: on; summary bundles turn it off)")
    p.add_argument("--keep_open", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--outdir", type=Path, default=HERE / "figures")
    p.add_argument("--dpi", type=int, default=200)
    return p


class JointSlice:
    """one U of a joint U x twist run (``run_fnqs.py --flux_U``), standing in for a run
    directory: ``/`` and ``.name`` behave like the directory's, and ``manifest`` is the
    on-disk one cut down to this U -- its twists only, and ``system`` its own -- so
    every reader here sees an ordinary single-U flux run."""

    def __init__(self, path, U, manifest):
        self.path, self.U = Path(path), float(U)
        self.name = f"{self.path.name}[U={self.U:g}]"
        systems = [e for e in manifest["systems"] if abs(float(e["U"]) - self.U) < 1e-9]
        self.manifest = dict(manifest, systems=systems, system=dict(systems[0]["system"]),
                             _joint=True)

    def __truediv__(self, other):
        return self.path / other

    def __str__(self):
        return f"{self.path}#U{self.U:g}"

    def __repr__(self):
        return f"JointSlice({self.name})"

    def __lt__(self, other):
        return str(self) < str(other)


def load_manifest(run_dir):
    """the manifest of a run directory, or of a JointSlice its own cut-down one"""
    if isinstance(run_dir, JointSlice):
        return run_dir.manifest
    return json.loads((Path(run_dir) / "foundation.json").read_text())


def expand_joint(runs, pattern):
    """`runs` with each joint U x twist run replaced by one JointSlice per U.

    A joint run is read only when the pattern names it ('Uflux'): its directory also
    matches the patterns the per-U pages use ('*flux_L8_Ne50_*'), and it must not
    slip onto those pages as extra points at U values they already have."""
    out = []
    for run in runs:
        manifest = load_manifest(run)
        if not manifest.get("joint_U"):
            out.append(run)
            continue
        if "Uflux" not in pattern:
            continue
        out += [JointSlice(run, u, manifest) for u in manifest["joint_U"]]
    return out


def read_run(run_dir, args, axis=0):
    """(manifest, theta, E, err) of one twisted run along `axis`, ordered by theta.

    Only the twists on that axis' cut through the origin are read -- theta_y = 0 for
    x, theta_x = 0 for y -- and theta is the twist along it, in units of pi.

    The energies are the *measured* ones, ``results/energy_meas_<stem>.npy``, so a
    point here is the point that run's page shows.  Those carry ``Var(E_loc)`` and the chain count, hence a real error bar,
    which is what weights the fit.  A twist the run has not measured is dropped
    unless ``--curve`` asks for the training-curve tail instead.
    """
    manifest = load_manifest(run_dir)
    Lx, Ly = dims_of(manifest)
    N = Lx * Ly
    rows = []
    for entry in manifest["systems"]:
        th = _on_axis(entry, axis)
        if th is None:
            continue
        got = measured(args.results, entry["stem"], "energy_meas")
        if got is not None:
            # (E/N, Var(E_loc)/N, N_mc, ...): the error of the mean of E/N is
            # sqrt(Var(E_loc)/N_mc)/N = sqrt((Var(E_loc)/N) / (N * N_mc)), as
            # plot_curves.measured_energy has it.  Until 2026-12-18 this left out the
            # 1/N inside the root, so every E(theta) bar was sqrt(N) too large (8 on L8,
            # 12 on L12) and the energy fits came out at chi2/dof ~ 0
            e = float(got[0])
            err = float(np.sqrt(max(float(got[1]), 0.0) / (N * float(got[2]))))
        elif args.curve:
            e, _ = curve_value(run_dir, entry, args.window)
            err = np.nan
            if not np.isfinite(e):
                continue
        else:
            continue
        # per site in the files, total here: the curvature formulas are extensive
        rows.append((th, e * N, err * N))
    if not rows:
        return manifest, None, None, None
    rows.sort()
    theta, E, err = (np.array(c, dtype=float) for c in zip(*rows))
    if not np.isfinite(err).all():
        # one invented weight would quietly dominate; give the unmeasured twists the
        # largest measured bar instead, and say so
        big = np.nanmax(err[np.isfinite(err)]) if np.isfinite(err).any() else 1.0
        print(f"  {run_dir.name}: {int((~np.isfinite(err)).sum())} twist(s) from the training "
              f"curve, given the largest measured error bar ({big:.2e}) as their weight")
        err = np.where(np.isfinite(err), err, big)
    return manifest, theta, E, err


def fit(theta, E, err, quartic=True):
    """{'c': curvature d2E/dtheta2 and its error, 'b': the linear term, ...}

    theta is in units of pi here and converted to radians first, so the curvature
    comes out per radian^2 -- which is what the stiffness formulas want.
    """
    x = np.pi * np.asarray(theta, dtype=float)
    w = 1.0 / np.where(np.asarray(err) > 0, np.asarray(err), 1.0)
    powers = [0, 1, 2] + ([4] if quartic and x.size >= 5 else [])
    A = np.stack([x ** k for k in powers], axis=1) * w[:, None]
    coef, *_ = np.linalg.lstsq(A, np.asarray(E) * w, rcond=None)
    # the covariance of a weighted least squares, with the weights already the
    # inverse error bars: no extra scaling by the residual, because the error bars
    # are measured and not fitted
    cov = np.linalg.pinv(A.T @ A)
    sigma = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    out = {"powers": powers, "coef": coef, "sigma": sigma,
           "E0": coef[0], "E0_err": sigma[0],
           "b": coef[1], "b_err": sigma[1],
           # E = ... + c x^2, so d2E/dtheta2 = 2c
           "d2E": 2.0 * coef[2], "d2E_err": 2.0 * sigma[2]}
    resid = np.asarray(E) - (A / w[:, None]) @ coef
    dof = max(x.size - len(powers), 1)
    out["chi2_per_dof"] = float(np.sum((resid / np.where(np.asarray(err) > 0, err, 1)) ** 2) / dof)
    return out


def read_current(run_dir, args, axis=0):
    """(theta_a, J_a, error) of one run along `axis`, from ``results/current_<stem>.npy``.

    ``observables_twist.calculate_current`` saves ``[J_x, J_y, var_x, var_y, N_mc]``,
    ``dE/dtheta`` for the whole lattice, per radian -- exactly the first derivative
    whose slope is wanted here.  Axis a reads slot a on the cut theta_other = 0.
    """
    manifest = load_manifest(run_dir)
    rows = []
    for entry in manifest["systems"]:
        th = _on_axis(entry, axis)
        if th is None:
            continue
        got = measured(args.results, entry["stem"], "current")
        if got is None:
            continue
        rows.append((th, float(got[axis]),
                     float(np.sqrt(max(float(got[2 + axis]), 0.0) / float(got[4])))))
    if len(rows) < 2:
        return None, None, None
    rows.sort()
    return (np.array(c, dtype=float) for c in zip(*rows))


def fit_current(theta, J, err, cubic=True):
    """the curvature from the *slope of the current*, which is the better estimator.

    ``J = dE/dtheta`` is measured directly, with its own error bar, so the second
    derivative is a *first* derivative of measured data rather than a second one.
    Differencing energies to get a curvature divides the energy error by theta^2;
    this divides the current error by theta, and the current's error does not
    shrink with theta the way the energy difference does.  At the flux windows that
    keep the quartic term small the first route is worth one to two orders of
    magnitude in the error bar -- which is the difference between measuring the
    stiffness and not measuring it.

    J is odd in theta, so the fit is ``J = j0 + kappa x (+ d x^3)`` with x in
    radians and ``j0`` reported as the check it is: a nonzero intercept is a bias
    in the sampled current, and the slope carries it.
    """
    x = np.pi * np.asarray(theta, dtype=float)
    w = 1.0 / np.where(np.asarray(err) > 0, np.asarray(err), 1.0)
    powers = [0, 1] + ([3] if cubic and x.size >= 4 else [])
    A = np.stack([x ** k for k in powers], axis=1) * w[:, None]
    coef, *_ = np.linalg.lstsq(A, np.asarray(J) * w, rcond=None)
    cov = np.linalg.pinv(A.T @ A)
    sigma = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    resid = np.asarray(J) - (A / w[:, None]) @ coef
    dof = max(x.size - len(powers), 1)
    return {"powers": powers, "coef": coef, "sigma": sigma,
            "j0": coef[0], "j0_err": sigma[0],
            "d2E": coef[1], "d2E_err": sigma[1],
            "chi2_per_dof": float(np.sum((resid / np.where(np.asarray(err) > 0, err, 1)) ** 2)
                                  / dof)}


def cubic_pull(f):
    """|cubic coefficient| / its error of a current fit, 0 where it has no cubic term"""
    if f is None or 3 not in f["powers"]:
        return 0.0
    k = f["powers"].index(3)
    return float(abs(f["coef"][k]) / f["sigma"][k]) if f["sigma"][k] > 0 else 0.0


#: a current fit whose cubic term is further than this from zero (in sigma) is refit
#: without its largest twists, when --trim is on
TRIM_SIGMA = 2.0


def _keep(theta, cut):
    """the mask of the twists a trimmed fit uses: |theta| below the cut (all if None)"""
    theta = np.asarray(theta, dtype=float)
    return np.ones(theta.shape, bool) if cut is None else np.abs(theta) < cut - 1e-9


def fit_current_kept(theta, J, err, cut, cubic=True):
    """`fit_current` on the twists with |theta| < cut, carrying the cut and the mask
    over the full arrays, so the figures can draw what was left out"""
    keep = _keep(theta, cut)
    f = fit_current(np.asarray(theta)[keep], np.asarray(J)[keep], np.asarray(err)[keep],
                    cubic=cubic)
    f["cut"], f["keep"] = cut, keep
    return f


def mark_excluded(ax, theta, y, f, zorder=6):
    """a cross over each point the fit `f` left out (the --trim cut), nothing otherwise"""
    if f is None or f.get("cut") is None:
        return
    out = ~f["keep"]
    name = r"$\times$ left out of the fit ($\mathrm{d}E/\mathrm{d}\theta$ curves there)"
    first = name not in ax.get_legend_handles_labels()[1]
    ax.plot(np.asarray(theta)[out], np.asarray(y)[out], ls="none", marker="x", ms=9,
            mew=1.6, color=INK, zorder=zorder, label=name if first else None)


def fit_grid(theta, f, n=200):
    """the theta range a fit curve is drawn over: the twists it was fitted to"""
    theta = np.asarray(theta, dtype=float)
    if f is not None and f.get("keep") is not None:
        theta = theta[f["keep"]]
    return np.linspace(theta.min(), theta.max(), n)


def read_current_full(run_dir, args, axis=0):
    """the full ``dE/dtheta_axis`` of one run, the two contributions kept apart, or None.

    ``observables_twist.calculate_current_full`` saves, per twist,

        [J_hf_x, J_hf_y, R_x, R_y, var_hf_x, var_hf_y, var_R_x, var_R_y, E, var_E, N_mc]

    where ``J_hf = <dH/dtheta>`` is what ``calculate_current`` measures and
    ``R = 2 Re <(O - <O>)* (E_loc - E)>``, ``O = d log psi/d theta``, is the response
    of the state -- the term Hellmann-Feynman drops.  Their sum is the derivative of
    the variational energy along the family the run actually used; ``R`` on its own is
    a convergence diagnostic, identically zero for an eigenstate and for a state that
    is stationary in its parameters.

    The error on the sum adds the two in quadrature.  They come from one batch and are
    correlated, so that bar is approximate -- it weights a fit and labels a diagnostic,
    and nothing else divides by it.

    Returns a dict (theta, J_hf, J_hf_err, R, R_err, J, J_err) or None where fewer than
    two twists have been measured, which is not enough for a slope.
    """
    manifest = load_manifest(run_dir)
    rows = []
    for entry in manifest["systems"]:
        th = _on_axis(entry, axis)
        if th is None:
            continue
        got = measured(args.results, entry["stem"], "current_full")
        if got is None:
            continue
        n_mc = float(got[10])
        e_hf = float(np.sqrt(max(float(got[4 + axis]), 0.0) / n_mc))
        e_r = float(np.sqrt(max(float(got[6 + axis]), 0.0) / n_mc))
        rows.append((th, float(got[axis]), e_hf, float(got[2 + axis]), e_r))
    if len(rows) < 2:
        return None
    rows.sort()
    theta, J_hf, e_hf, R, e_R = (np.array(c, dtype=float) for c in zip(*rows))
    return {"theta": theta, "J_hf": J_hf, "J_hf_err": e_hf, "R": R, "R_err": e_R,
            "J": J_hf + R, "J_err": np.hypot(e_hf, e_R)}


def free_stiffness(L, Ne, t, tprime=0.0, tol=1e-9, axis=0, theta_s=(0.0, 0.0)):
    """``(rho_s, closed)`` of the U = 0, t_n = 0 band at this size and filling, along `axis`.

    ``L`` is an int (L x L) or ``(Lx, Ly)``.  ``theta_s`` (units of pi) is the spin twist the
    charge window sits on: ``(1, 1)`` for a ``--spin_apbc`` run, whose up band is
    eps(k - pi/L) and down band its mirror image, so both give the same curvature sum.

    The honest reference for a measured stiffness: the *same* lattice, the same
    particle number and the same (t, t'), with the interactions switched off, so
    that the fraction quoted beside rho_s is what correlations cost and not what
    the band structure was always going to give.

    NOT ``2 t n``, which this used to quote.  That is the dilute limit, where the
    band is parabolic; at n = 0.78 on an 8 x 8 it is 1.5625 t against the band's
    own 0.791 t, so it overstates the reference by a factor two and makes every
    state look as though it had lost half its stiffness.

    At a closed shell the occupied set does not move under a small twist, so the
    curvature is exactly the sum of the band's own curvatures over the occupied k,

        d2E/dtheta_a^2 = (2/L_a^2) sum_occ [ 2t cos k_a + 4t' cos k_x cos k_y ]

    (the 2 is the spin sum, the 1/L_a^2 the chain rule of k_a -> k_a + theta_a/L_a),
    so rho_s^a = (L_a^2/N) d2E/dtheta_a^2 = (2/N) sum_occ [...].

    ``closed`` is False, and the stiffness ``nan``, when a level sits at the Fermi
    energy: an open shell has no free curvature to compare against, because the
    twist splits the degenerate level and the second derivative diverges as the
    splitting closes.  That is a property of the filling, not a failure -- Ne = 62
    on an 8 x 8 is such a case, where Ne = 50 is closed with a 0.586 t gap.
    """
    Lx, Ly = lattice_dims(L)
    N = Lx * Ly
    m = Ne // 2
    if 2 * m != Ne or not 0 < m < N:
        return float("nan"), False
    kx, ky = np.meshgrid(np.arange(Lx) * 2.0 * np.pi / Lx, np.arange(Ly) * 2.0 * np.pi / Ly,
                         indexing="ij")
    if any(theta_s):
        # the up species' grid, shifted by its bond flux; the periodic case is untouched
        kx, ky = kx - np.pi * theta_s[0] / Lx, ky - np.pi * theta_s[1] / Ly
    band = (-2.0 * t * (np.cos(kx) + np.cos(ky))
            - 4.0 * tprime * np.cos(kx) * np.cos(ky)).ravel()
    k_axis = (kx, ky)[axis]
    curv = (2.0 * t * np.cos(k_axis) + 4.0 * tprime * np.cos(kx) * np.cos(ky)).ravel()
    order = np.argsort(band)
    if band[order[m]] - band[order[m - 1]] <= tol:
        return float("nan"), False
    L_a = (Lx, Ly)[axis]
    d2E = 2.0 * curv[order[:m]].sum() / L_a ** 2
    # the same reduction rho_s = L_a^2 (d2E/dtheta_a^2) / N that `stiffness` applies
    return float(d2E * L_a ** 2 / N), True


def stiffness(manifest, f):
    """the stiffness and mass numbers of one fitted run, along the row's own axis

    ``rho_s = L_a^2 D_theta`` with ``L_a`` the side the twist winds around: L on a
    square, Lx for an x twist and Ly for a y twist on a rectangle.  ``"L"`` in the
    result is that side; ``"N"`` is the number of sites, the per-site divisor."""
    Lx, Ly = dims_of(manifest)
    axis = axis_of(manifest)
    L = (Lx, Ly)[axis]
    Ne = int(manifest["Ne"])
    N = Lx * Ly
    system = manifest.get("system", {})
    t = float(system.get("t", manifest.get("bare_t", 1.0)))
    tprime = float(system.get("tprime", 0.0))
    tn = float(system.get("tn", 0.0))
    n = Ne / N
    D_theta, D_theta_err = f["d2E"] / N, f["d2E_err"] / N
    rho, rho_err = D_theta * L * L, D_theta_err * L * L
    # the U = 0 band at this filling, which is what the state is a fraction of
    # a --spin_apbc run's window sits on the spin twist theta_s, so its band does too
    theta_s = tuple(manifest.get("theta_s", (0.0, 0.0))) if manifest.get("spin_apbc") \
        else (0.0, 0.0)
    free, closed = free_stiffness((Lx, Ly), Ne, t, tprime, axis=axis, theta_s=theta_s)
    # a t_n run's carriers do not hop with t but with t_eff = t + t_n <n>, the
    # mean-field hopping of Jiang/Scalapino/White's downfolding, so its band
    # reference is that band.  Reported beside the bare one, never instead of it:
    # which of the two a number should be read against is a physics question
    t_eff = t + tn * n
    free_eff, closed_eff = (free_stiffness((Lx, Ly), Ne, t_eff, tprime, axis=axis,
                                           theta_s=theta_s) if tn
                            else (free, closed))
    # the *other* mean-field hopping in use here: t + t_n at n = 1, which is the
    # convention the U/t rescaling of a t_n sweep is built on (it holds U/(t + t_n)
    # fixed, exactly at half filling, so the runs of a sweep are the same
    # dimensionless model only in these units).  Quoted beside the n-dependent one
    # because a number compared across a sweep must use the sweep's own scale
    t_eff1 = t + tn
    free_eff1, closed_eff1 = (free_stiffness((Lx, Ly), Ne, t_eff1, tprime, axis=axis,
                                             theta_s=theta_s) if tn
                              else (free, closed))
    return {"L": L, "Lx": Lx, "Ly": Ly, "N": N, "axis": axis,
            "Ne": Ne, "n": n, "t": t, "tn": tn, "t_eff": t_eff,
            "t_eff1": t_eff1,
            "D_theta": D_theta, "D_theta_err": D_theta_err,
            "rho_s": rho, "rho_s_err": rho_err,
            "rho_over_t": rho / t, "rho_over_t_err": rho_err / t,
            "free": free, "closed_shell": closed,
            "fraction": rho / free if free else float("nan"),
            "free_eff": free_eff, "closed_shell_eff": closed_eff,
            "fraction_eff": rho / free_eff if free_eff else float("nan"),
            # the band-mass renormalisation: the same carriers moving in the same
            # band, so m*/m is the ratio of the stiffnesses.  NOT n/rho_s, which
            # is the dilute relation n/m* = rho_s and gives m* < m -- impossible
            # for a repulsive model -- wherever the band is not parabolic.
            # Against the *bare* band, so that it is a number in the run's own
            # energy units and not a ratio to a t_eff that is itself a choice
            "m_star": (free / rho if rho > 0 and np.isfinite(free) else float("nan")),
            "m_star_err": (free * rho_err / rho ** 2
                           if rho > 0 and np.isfinite(free) else float("nan")),
            # The same two numbers read against t_eff instead of t.  rho_s itself is a
            # measured energy and does not change; what changes is the scale it is quoted
            # in, and the band whose mass it is compared with.  For a t_n run that is the
            # honest comparison -- its carriers hop with t_eff, so a stiffness that looks
            # small against the bare band may be ordinary against the band they are
            # actually in -- and for t_n = 0, t_eff = t and these repeat the columns above.
            "rho_over_teff": rho / t_eff if t_eff else float("nan"),
            "rho0_over_teff": free_eff / t_eff if t_eff else float("nan"),
            "rho_over_teff_err": rho_err / t_eff if t_eff else float("nan"),
            "m_star_eff": (free_eff / rho
                           if rho > 0 and np.isfinite(free_eff) else float("nan")),
            "m_star_eff_err": (free_eff * rho_err / rho ** 2
                               if rho > 0 and np.isfinite(free_eff) else float("nan")),
            # and once more in t_eff(n=1) = t + t_n, the rescaling's own unit
            "free_eff1": free_eff1, "closed_shell_eff1": closed_eff1,
            "fraction_eff1": rho / free_eff1 if free_eff1 else float("nan"),
            "rho_over_teff1": rho / t_eff1 if t_eff1 else float("nan"),
            "rho0_over_teff1": free_eff1 / t_eff1 if t_eff1 else float("nan"),
            "rho_over_teff1_err": rho_err / t_eff1 if t_eff1 else float("nan"),
            "m_star_eff1": (free_eff1 / rho
                            if rho > 0 and np.isfinite(free_eff1) else float("nan")),
            "m_star_eff1_err": (free_eff1 * rho_err / rho ** 2
                                if rho > 0 and np.isfinite(free_eff1) else float("nan"))}


#: which hue a twisted run is drawn in: the reference one colour, and then one hue per
#: parameter that is switched on, so that the eye separates "which knob" from "which
#: value".  The values of one knob are shades of its hue -- see `run_colours`.
FAMILY_HUE = {"base": AFQMC_C,        # t' = t_n = 0, the reference
              "tprime": "#eb6834",    # a t' run
              "tn": "#6a4ce2",        # a t_n run
              "both": "#009479"}      # both at once, which no run here is yet


def _shade(colour, f):
    """`colour` mixed toward white (f > 0) or black (f < 0) by |f|"""
    rgb = np.array(to_rgb(colour))
    target = np.ones(3) if f > 0 else np.zeros(3)
    return to_hex(rgb + (target - rgb) * abs(f))


#: family -> where its runs sit in the legend and in the table
FAMILY_ORDER = {"base": 0, "tprime": 1, "tn": 2, "both": 3}


def family_of(manifest):
    """('base'|'tprime'|'tn'|'both', the value that orders the shades) of one run"""
    sysd = manifest.get("system", {})
    tp, tn = float(sysd.get("tprime", 0.0)), float(sysd.get("tn", 0.0))
    fam = ("base" if not tp and not tn else
           "tprime" if not tn else "tn" if not tp else "both")
    return fam, tp + tn


def _runs_once(found):
    """`found` with each run's first row only, and for every row the index of that row:
    the colours are chosen per *run*, then shared by its x and y rows"""
    first, index = {}, []
    for row in found:
        key = str(row[0])
        first.setdefault(key, len(first))
        index.append(first[key])
    unique = [None] * len(first)
    for row in found:
        unique[first[str(row[0])]] = unique[first[str(row[0])]] or row
    return unique, index


def _per_axis(colours_of_runs, found):
    """one colour per row: its run's colour, darkened on the y row of a run that has
    both, so the two cuts of one run read as a pair and still apart"""
    unique, index = _runs_once(found)
    paired = {str(r[0]) for r in found if axis_of(r[1]) == 0} & \
             {str(r[0]) for r in found if axis_of(r[1]) == 1}
    return [_shade(colours_of_runs[index[k]], -0.45)
            if axis_of(row[1]) == 1 and str(row[0]) in paired else colours_of_runs[index[k]]
            for k, row in enumerate(found)]


def run_colours(found):
    """one colour per row: `_run_colours` per run, the y row of a run darker"""
    unique, _ = _runs_once(found)
    return _per_axis(_run_colours(unique), found)


def _run_colours(found):
    """one colour per run: a hue per family, a shade per value within it.

    `cat_colors` gives six unrelated hues, which says nothing about the runs: on this
    figure the t' pair and the t_n pair are two *sweeps*, and the reference is neither.
    So the reference is the house blue, each swept parameter owns a hue, and its values
    are shades of that hue from dark (most negative) to light (most positive) -- which
    is readable as an ordering, and still distinguishes the runs.
    """
    keys = [family_of(manifest) for _, manifest, *_rest in found]
    shades = {}
    for fam in dict.fromkeys(f for f, _ in keys):
        values = sorted({v for f, v in keys if f == fam})
        # one value: the hue itself.  Several: spread over the same dark->light band,
        # so that the two members of a pair are always the same two shades
        steps = [0.0] if len(values) == 1 else np.linspace(-0.32, 0.28, len(values))
        shades.update({(fam, v): _shade(FAMILY_HUE[fam], f)
                       for v, f in zip(values, steps)})
    return [shades[k] for k in keys]


def label_of(manifest):
    s = manifest.get("system", {})
    bits = [f"$t'={s.get('tprime', 0.0):g}$", f"$t_n={s.get('tn', 0.0):g}$"]
    label = ", ".join(bits) + f"   [$U={s.get('U', 0):g}$, $t={s.get('t', 1):g}$]"
    Lx, Ly = dims_of(manifest)
    if Lx != Ly:
        label = rf"${Lx}\times{Ly}$, " + label
    # the axis is named on a rectangle, and wherever the run twisted anything but x
    if Lx != Ly or manifest.get("flux_axes", "x") != "x" or axis_of(manifest):
        label += rf"   $\theta_{AXIS_NAMES[axis_of(manifest)]}$"
    return label


def theta_symbol(found):
    """'x', 'y' or 'a' (either): the subscript the shared theta axis of a page is labelled with"""
    axes = {axis_of(row[1]) for row in found}
    return AXIS_NAMES[axes.pop()] if len(axes) == 1 else "a"


_LR_SUFFIX = re.compile(r"_lr([0-9.eE+-]+)$")


def supersede_lr(runs, results=None):
    """of runs that differ only in their `_lr<eta>` suffix, the one at the smallest eta

    A run retrained at a smaller step size (job_retrain_L12_flux.sh: L12 U = -2, -3 at
    lr 0.002 after the lr 0.005 runs failed the stationarity checks) lands in a new
    directory beside the old one, and both match any pattern for that lattice.  Read
    together they would put two points at the same U; the retrain is the one to show.
    Runs without the suffix are kept as they are.  --all_lr turns this off.

    With `results`, a run whose energy is not measured at EVERY member of its manifest
    yet (a job that died, one still training, or one half way through its measurement)
    never supersedes one that is complete.  Added 2026-12-21, after the 8x10 U = -0.1
    lr 0.002 job died on its first step and its empty directory knocked the measured
    lr 0.005 run off every page; tightened 2026-12-22 from "any file" to "every member",
    when the U = -2 lr 0.002 run was read with 2 of its 13 twists measured.
    """
    def measured(run):
        if results is None:
            return True
        d = Path(results) / run.name / "energy_meas"
        if not d.is_dir():
            return False
        try:
            stems = [e["stem"] for e in load_manifest(run)["systems"]]
        except (OSError, KeyError, ValueError):
            return any(d.glob("*.npy"))
        return bool(stems) and all((d / f"energy_meas_{stem}.npy").exists() for stem in stems)

    groups = {}
    for run in runs:
        m = _LR_SUFFIX.search(run.name)
        key = run.name[:m.start()] if m else run.name
        eta = float(m.group(1)) if m else float("inf")
        groups.setdefault(key, []).append((eta, run))
    kept = []
    for members in groups.values():
        members.sort(key=lambda er: (not measured(er[1]), er[0]))
        kept.append(members[0][1])
        for eta, dropped in members[1:]:
            why = ("measured; this one is not"
                   if measured(members[0][1]) and not measured(dropped) else "smaller lr")
            print(f"  {dropped.name}: superseded by {members[0][1].name} ({why}) "
                  "-- skipped; --all_lr reads both")
    return sorted(kept)


def collect(args):
    """every twisted run that matches, read and fitted: the input of both figures

    both layouts: fNQS's own `fNQS_flux_*` and fNQS_k's `fNQS_k_flux_*`, which
    write the same manifest keys
    """
    runs = sorted(p.parent for p in args.states.glob("fNQS*/foundation.json")
                  if fnmatch.fnmatch(p.parent.name, args.run)
                  or fnmatch.fnmatch(p.parent.name, f"*{args.run}*"))
    if not runs:
        raise SystemExit(f"no twisted run in {args.states} matches {args.run!r}")
    if not getattr(args, "all_lr", False):
        runs = supersede_lr(runs, getattr(args, "results", None))
    runs = expand_joint(runs, args.run)

    wanted_axes = {"x": (0,), "y": (1,), "both": (0, 1)}[getattr(args, "axis", "both")]
    found = []
    for run_dir, axis in ((r, a) for r in runs for a in wanted_axes):
        # the mode first: the glob also reaches the coupling sweeps, whose manifests
        # have no twists and no L, so read_run would raise on them
        on_disk = load_manifest(run_dir)
        if on_disk.get("mode") != "flux":
            continue
        cut = [e for e in on_disk["systems"] if _on_axis(e, axis) is not None]
        if len({_on_axis(e, axis) for e in cut}) < 3:
            # a run with no cut along this axis (every x-only run, along y) is not a
            # run that failed; say nothing unless it was the axis asked for
            if len(wanted_axes) == 1:
                print(f"  {run_dir.name}: no twist cut along {AXIS_NAMES[axis]} -- skipped")
            continue
        manifest, theta, E, err = read_run(run_dir, args, axis)
        # the row's own copy, carrying its axis: everything downstream (stiffness,
        # labels, colours) reads the axis from here
        manifest = dict(manifest, _axis=axis)
        # the one-batch curvature at every twist of the cut that measured it (the opt-in
        # `curvature` group), carried on the row's manifest copy like the axis; None
        # where no twist has the file, which is every run measured before 2026-12-21
        manifest["_curvature"] = read_curvature_cut(run_dir, args, axis)
        # E(theta) - E(0) reweighted from the theta = 0 samples (the `reweight` group)
        manifest["_reweight"] = read_reweight_cut(run_dir, args, axis)
        if theta is None or theta.size < 3:
            print(f"  {run_dir.name} [{AXIS_NAMES[axis]}]: "
                  f"{0 if theta is None else theta.size} measured twist(s), "
                  "a curvature needs 3 -- skipped")
            continue
        f_E = fit(theta, E, err, quartic=args.quartic)
        th_j, J, J_err = read_current(run_dir, args, axis)
        full = read_current_full(run_dir, args, axis)
        if full is not None and th_j is None:
            # a run measured with `current_full` and not `current` still has the
            # Hellmann-Feynman current -- it is the first column of that file
            th_j, J, J_err = full["theta"], full["J_hf"], full["J_hf_err"]

        def fit_all(cut):
            # the same fit three times: the full derivative (the estimator), the
            # Hellmann-Feynman part alone (the comparison) and the response alone,
            # whose slope is the systematic error the HF route makes on the curvature.
            # One cut for all of them, so the two estimators stay on one window
            if full is not None:
                for name, y, e in (("fit", "J", "J_err"), ("fit_hf", "J_hf", "J_hf_err"),
                                   ("fit_R", "R", "R_err")):
                    full[name] = fit_current_kept(full["theta"], full[y], full[e], cut,
                                                  cubic=args.quartic)
            return (None if th_j is None else
                    fit_current_kept(th_j, J, J_err, cut, cubic=args.quartic))

        f_J = fit_all(None)
        # dE/dtheta curving at large theta: the cubic term of the estimator (J_HF + R,
        # or J_HF where R is unmeasured) away from zero.  Refit without the largest
        # twists, both signs -- once, not until it passes
        ref = full["fit"] if full is not None else f_J
        thetas = full["theta"] if full is not None else th_j
        if (getattr(args, "trim", False) and ref is not None
                and cubic_pull(ref) > TRIM_SIGMA
                and np.sum(_keep(thetas, np.abs(thetas).max())) >= 4):
            pull_before = cubic_pull(ref)
            f_J = fit_all(float(np.abs(thetas).max()))
            for f_ in ([f_J] + ([full["fit"], full["fit_hf"], full["fit_R"]]
                                if full is not None else [])):
                if f_ is not None:
                    f_["cubic_pull_untrimmed"] = pull_before
        # the current slope is the estimator where it exists; the energy curvature
        # stays as the cross-check, and the two disagreeing is a result
        f = f_J if f_J is not None else f_E
        found.append((run_dir, manifest, theta, E, err, f, stiffness(manifest, f),
                      f_E, f_J, th_j, J, J_err, full))
    if not found:
        raise SystemExit("no run had a small-flux batch with enough measured twists")
    # reading order, which is also the order of the legend and of the table rows: the
    # t' = t_n = 0 reference first, then the t' runs, then the t_n ones, each sweep
    # from its most negative value to its most positive.  Alphabetical by directory
    # name put t_n = 0.5 above the reference and the two halves of a sweep apart
    # ... and within one family by |U|, so a U sweep reads 2, 3, 4, ... and not in the
    # directory names' string order (-10, -12, -2, ...)
    found.sort(key=lambda row: (FAMILY_ORDER[family_of(row[1])[0]], family_of(row[1])[1],
                                abs(float(row[1].get("system", {}).get("U", 0.0))),
                                str(row[0]), axis_of(row[1])))
    # one sweep of one coupling (every run the same family, the coupling varying) is
    # coloured as shades of one hue along that coupling, not from the palette, so any
    # number of its runs can share a figure -- the L = 8 U sweep has seven (2026-12-16)
    one_sweep = (len({family_of(row[1])[0] for row in found}) == 1
                 and np.ptp(swept_axis(found)[0]) > 0)
    if len({str(row[0]) for row in found}) > len(CATEGORICAL) and not one_sweep:
        # one axes, one colour per run: past the palette there is no honest way to tell
        # the curves apart.  SystemExit rather than ValueError so that a summary bundle
        # skips the page with this sentence instead of dying on it
        raise SystemExit(f"{len(found)} twisted runs match {args.run!r}, and the "
                         f"palette has {len(CATEGORICAL)} slots -- narrow --run "
                         "(e.g. by '*_L8_Ne50_*')")
    return found


#: the formulas the table and the current figure are read with, stated on the figure
#: itself so that a page of a summary PDF carries its own definitions
FORMULAS = (r"$\rho_s = (L_a^2/N)\,\mathrm{d}^2E/\mathrm{d}\theta_a^2$ ($L_a$: the side "
            r"the twist winds around), "
            r"measured as $\mathrm{d}J/\mathrm{d}\theta$ with "
            r"$J(\theta) = \langle \mathrm{d}H/\mathrm{d}\theta \rangle$"
            "\n"
            r"$\rho_s^{\,0}$: the same quantity for the $U = 0$, $t_n = 0$ band at this "
            r"$L$, $N_e$, $t$, $t'$"
            "\n"
            r"$m^*/m = \rho_s^{\,0}/\rho_s$"
            "\n"
            r"$t_{\mathrm{eff}} = t + t_n\,n$: the mean-field hopping a $t_n$ run's carriers "
            r"move with"
            "\n"
            r"$t_{\mathrm{eff}}^{\,n=1} = t + t_n$: the unit the $U/t$ rescaling of a $t_n$ "
            r"sweep is defined in, hence the one to compare a sweep across"
            "\n"
            r"the lower two tables are the same measured $\rho_s$ in those units, against "
            r"the band at that hopping (all three coincide where $t_n = 0$)")


def fmt(value, err=None, digits=4):
    """a number for the table, or an em dash where there is none to print"""
    if not np.isfinite(value):
        return "--"
    if err is None or not np.isfinite(err):
        return f"{value:.{digits}f}"
    return f"{value:.{digits}f} ± {err:.{digits}f}"


def _draw_table(ax, rows, col_labels, widths, bbox, colours):
    """one table of the panel, placed by `bbox` in axes coordinates.

    Factored out because the panel draws the same table twice -- once in units of the
    run's bare t, once in units of t_eff -- and the only thing that differs is the
    numbers in it.  Widths are explicit: matplotlib does not shrink text to fit a cell,
    so a "value ± error" wider than its column simply runs into the next one."""
    table = ax.table(cellText=rows, colLabels=col_labels, cellLoc="center",
                     colLoc="center", bbox=bbox)
    table.auto_set_font_size(False)
    table.set_fontsize(7.4)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_facecolor(SURFACE)
        cell.get_text().set_color(
            INK_MUTED if row == 0 else (colours[row - 1] if col == 0 else INK))
        cell.set_width(widths[col])
        if col == 0:
            cell.get_text().set_fontsize(6.8)
    return table


def stiffness_table(ax, found):
    """the numbers behind the fits, as two tables: one per energy scale.

    The same measured rho_s is in both.  What differs is the hopping it is quoted in
    and the band it is compared with:

      * the upper table uses the run's own bare ``t`` and the ``t_n = 0`` band;
      * the middle one uses ``t_eff = t + t_n n``, the mean-field hopping a ``t_n``
        run's carriers actually move with, and the band at that hopping;
      * the lower one uses ``t_eff = t + t_n`` -- the same thing at n = 1, which is
        the convention the ``U/t`` rescaling of a ``t_n`` sweep is built on.  Two runs
        of such a sweep are the same dimensionless model only in *these* units, so
        this is the table to read a sweep across; the middle one is the honest band
        the carriers of a single run sit in.  They differ by ``t_n (1 - n)``.

    Three tables rather than one wide one because they are three readings, not twelve
    columns of one: a row of the lower two is only interesting where ``t_n != 0``, and
    for ``t_n = 0`` each repeats the upper one exactly -- which is the control, and is
    worth being able to see at a glance.

    An open shell has no free band to compare against, so its ``rho_s^0`` and the
    masses are an em dash rather than a number -- see ``free_stiffness``.
    """
    ax.axis("off")
    colours = run_colours(found)
    label = lambda m: label_of(m).replace("$", "").replace("   [", "  [")
    bare, eff, eff1 = [], [], []
    for _, manifest, theta, E, err, f, s, *_rest in found:
        bare.append([label(manifest),
                     fmt(s["rho_s"], s["rho_s_err"]),
                     fmt(s["free"]),
                     fmt(s["fraction"], None, 3),
                     fmt(s["m_star"], s["m_star_err"], 3)])
        eff.append([label(manifest),
                    fmt(s["t_eff"], None, 3),
                    fmt(s["rho_over_teff"], s["rho_over_teff_err"], 3),
                    fmt(s["rho0_over_teff"], None, 3),
                    fmt(s["fraction_eff"], None, 3),
                    fmt(s["m_star_eff"], s["m_star_eff_err"], 3)])
        eff1.append([label(manifest),
                     fmt(s["t_eff1"], None, 3),
                     fmt(s["rho_over_teff1"], s["rho_over_teff1_err"], 3),
                     fmt(s["rho0_over_teff1"], None, 3),
                     fmt(s["fraction_eff1"], None, 3),
                     fmt(s["m_star_eff1"], s["m_star_eff1_err"], 3)])

    widths_bare = (0.34, 0.22, 0.15, 0.14, 0.15)
    widths_eff = (0.30, 0.10, 0.20, 0.13, 0.13, 0.14)
    n = len(found)
    # Laid out in inches and converted, not in axes fractions: this panel is as tall as
    # the figure when it sits beside two stacked plots, and a row measured as a fraction
    # of *that* would be an inch of white space around 7pt text.  One row per run plus
    # the header, capped so that six runs still leave the formula block its room.
    fig_h = ax.figure.get_size_inches()[1]
    ax_h = max(ax.get_position().height * fig_h, 1e-6)
    h = min(0.21 * (n + 1), 0.33 * ax_h) / ax_h       # one table
    gap = 0.36 / ax_h                                  # between tables
    head = 0.21 / ax_h                                 # its heading over a table

    labels_eff = lambda scale: [r"run", scale, rf"$\rho_s$  $[{scale[1:-1]}]$",
                                rf"$\rho_s^{{\,0}}$  $[{scale[1:-1]}]$",
                                r"$\rho_s/\rho_s^{\,0}$", r"$m^*/m$"]

    ax.text(0.0, 0.995, r"in the run's own bare $t$", transform=ax.transAxes,
            fontsize=8.5, color=INK, va="top")
    first = 0.995 - head
    _draw_table(ax, bare,
                [r"run", r"$\rho_s$  $[t]$", r"$\rho_s^{\,0}$  $[t]$",
                 r"$\rho_s/\rho_s^{\,0}$", r"$m^*/m$"],
                widths_bare, [0.0, first - h, 1.0, h], colours)

    top = first - h - gap
    ax.text(0.0, top + head, r"in $t_{\mathrm{eff}} = t + t_n n$   "
                              r"(the band this run's carriers are in)",
            transform=ax.transAxes, fontsize=8.5, color=INK, va="top")
    _draw_table(ax, eff, labels_eff(r"$t_{\mathrm{eff}}$"),
                widths_eff, [0.0, top - h, 1.0, h], colours)

    top = top - h - gap
    ax.text(0.0, top + head,
            r"in $t_{\mathrm{eff}}^{\,n=1} = t + t_n$   "
            r"(the unit the $U/t$ rescaling of the sweep is defined in)",
            transform=ax.transAxes, fontsize=8.5, color=INK, va="top")
    _draw_table(ax, eff1, labels_eff(r"$t_{\mathrm{eff}}^{\,n=1}$"),
                widths_eff, [0.0, top - h, 1.0, h], colours)

    ax.text(0.0, top - h - 0.6 * gap, FORMULAS, transform=ax.transAxes, fontsize=7.2,
            color=INK_MUTED, va="top", ha="left", linespacing=1.5)
    ax.set_title("the fits as numbers", fontsize=9.5, color=INK, pad=6)


def energy_panel(ax, found, colours):
    """[E(theta) - E(0)]/N and its fit for every run on one axes.

    The quantity the stiffness is defined from, drawn as measured: a *second*
    derivative of these points is what `current_panel` gets as a first derivative
    of the measured current, which is why the two panels of one page disagree in
    precision by two orders of magnitude and not in value.
    """
    for k, (run_dir, manifest, theta, E, err, f, s, f_E, f_J, th_j, J, J_err,
            full) in enumerate(found):
        E0 = f_E["E0"]
        ax.errorbar(theta, (E - E0) / s["N"], yerr=err / s["N"],
                    color=colours[k], ls="none", marker=MARKERS[k % len(MARKERS)],
                    ms=6, capsize=3, label=label_of(manifest))
        grid = np.linspace(theta.min(), theta.max(), 200)
        A = np.stack([(np.pi * grid) ** p for p in f_E["powers"]], axis=1)
        ax.plot(grid, (A @ f_E["coef"] - E0) / s["N"], color=colours[k], lw=1.5, alpha=0.8)

    ax.axhline(0.0, color=GRID, lw=1.0)
    ax.axvline(0.0, color=GRID, lw=1.0)
    ax.set_xlabel(rf"$\theta_{theta_symbol(found)}/\pi$")
    ax.set_ylabel(r"$[E(\theta) - E(0)]\,/\,N$   $[t]$")
    legend(ax)
    style(ax)
    return ax


def energy_figure(found):
    """E(theta) - E(0) with its fit, and the stiffness that fit implies beside it."""
    colours = run_colours(found)
    fig, (ax_e, ax_s) = plt.subplots(1, 2, figsize=(12.4, 4.6), layout="constrained",
                                     facecolor=SURFACE)
    energy_panel(ax_e, found, colours)
    ax_e.set_title(r"the flux costs energy: the curvature is the stiffness",
                   fontsize=9.5, color=INK, pad=6)
    stiffness_table(ax_s, found)
    fig.suptitle(
        r"superfluid stiffness from a small charge flux:  "
        r"$E(\theta) = E_0 + \frac{1}{2}\,(\mathrm{d}^2E/\mathrm{d}\theta^2)\,\theta^2$, "
        r"$\rho_s = L^2 (\mathrm{d}^2E/\mathrm{d}\theta^2)/N$,  $m^*/m = \rho_s^{\,0}/\rho_s$"
        "   |   the two panels share the fit; the right one is its curvature alone",
        fontsize=8.5, color=INK_MUTED, y=1.0 + 2.0 / fig.get_figheight() / 10)
    return fig


def current_panel(ax, have, colours, scale=None, unit=r"$[t]$"):
    """J(theta)/N and its fit for every run on one axes, each divided by ``scale[k]``.

    ``scale`` is the energy unit each run is quoted in -- all ones for the bare-t
    panel, each run's ``t_eff(n=1) = t + t_n`` for the other.  The division is of the
    *whole* curve, so the slope of a scaled curve is rho_s in that unit and the panels
    differ only by what a vertical distance means: in bare t a sweep that moved t with
    t_n is comparing energies of two different Hamiltonians, and in t_eff(n=1) -- the
    unit the U/t rescaling is defined in -- the curves are comparable by construction.
    """
    scale = np.ones(len(have)) if scale is None else np.asarray(scale, dtype=float)
    for k, row in enumerate(have):
        manifest, f_J, theta, J, J_err = row[1], row[8], row[9], row[10], row[11]
        s = stiffness(manifest, f_J)
        norm = s["N"] * scale[k]
        ax.errorbar(theta, J / norm, yerr=J_err / norm, color=colours[k], ls="none",
                    marker=MARKERS[k % len(MARKERS)], ms=6, capsize=3,
                    label=f"{label_of(manifest)}" + "\n"
                          + rf"      $\rho_s = {s['rho_s'] / scale[k]:+.4f} \pm "
                          + rf"{s['rho_s_err'] / scale[k]:.4f}$ " + unit + ", "
                          + rf"$\chi^2/\mathrm{{dof}} = {f_J['chi2_per_dof']:.2f}$")
        mark_excluded(ax, theta, J / norm, f_J)
        grid = fit_grid(theta, f_J)
        A = np.stack([(np.pi * grid) ** power for power in f_J["powers"]], axis=1)
        ax.plot(grid, (A @ f_J["coef"]) / norm, color=colours[k], lw=1.5, alpha=0.8)
    ax.axhline(0.0, color=GRID, lw=1.0)
    ax.axvline(0.0, color=GRID, lw=1.0)
    a = theta_symbol(have)
    ax.set_xlabel(rf"$\theta_{a}/\pi$")
    ax.set_ylabel(rf"$\langle \mathrm{{d}}H/\mathrm{{d}}\theta_{a} \rangle \,/\, N$   " + unit)
    legend(ax)
    style(ax)
    return ax


def current_figure(found):
    """dE/dtheta against theta, every twisted run on one axes.

    The current is odd in theta, so at a flux window small enough for the cubic term
    to be negligible all a stiff state does here is tilt: the slope *is*
    d2E/dtheta2, read off data that was measured rather than differenced.  A state
    that can relax the phase gradient stays flat.  Plotted per site, so the runs are
    on the same scale as the energy figure, with each run's own linear-plus-cubic fit
    drawn through it and the stiffness it gives in the legend.

    The right panel is ``stiffness_table``: the stiffness those slopes imply, the band
    mass it gives and the U = 0 band it is a fraction of, as numbers rather than as a
    column of points, with the formulas under them.  Everything there is in the run's
    own energy units -- nothing divided by t or by t_eff -- because a stiffness is an
    energy and dividing it by a t that the reparametrisation chose hides more than it
    normalises.

    A run with no ``current_*`` file is left out and said so; with none at all the
    page has nothing to draw and says that instead.
    """
    have = [row for row in found if row[8] is not None]
    for run_dir, *rest in (row for row in found if row[8] is None):
        print(f"  {run_dir.name}: no current file, left off the dE/dtheta figure "
              "(measure with --observables current)")
    if not have:
        raise SystemExit("no twisted run has a current file yet "
                         "(measure with --observables current)")

    colours = run_colours(have)
    fig = plt.figure(figsize=(14.6, 12.2), layout="constrained", facecolor=SURFACE)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.2, 1.0])
    # E(theta) first, because it is the definition, and the two current panels under it,
    # because they are the estimator actually used -- the page reads top to bottom as
    # "here is the quantity, here is how it was measured"
    ax_e = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[1, 0])
    ax_eff = fig.add_subplot(gs[2, 0])
    ax_s = fig.add_subplot(gs[:, 1])

    energy_panel(ax_e, have, colours)
    ax_e.set_title(r"the flux costs energy: $E(\theta)$, whose curvature is the stiffness",
                   fontsize=9.5, color=INK, pad=6)
    current_panel(ax, have, colours)
    ax.set_title(r"the current the flux drives: its slope at $\theta = 0$ is the stiffness",
                 fontsize=9.5, color=INK, pad=6)
    # the same data over each run's own t + t_n.  A sweep that moved t with t_n has no
    # common vertical axis in bare t, and this is the one it does have: here a steeper
    # line is a stiffer state and not a bigger hopping
    teff1 = [stiffness(row[1], row[8])["t_eff1"] for row in have]
    current_panel(ax_eff, have, colours, scale=teff1,
                  unit=r"$[t_{\mathrm{eff}}^{\,n=1}]$")
    ax_eff.set_title(r"the same current in units of $t_{\mathrm{eff}}^{\,n=1} = t + t_n$: "
                     r"these slopes compare directly",
                     fontsize=9.5, color=INK, pad=6)

    # The stiffness those slopes imply, as a table: four numbers per run -- rho_s, the
    # band mass, the free band and the ratio -- where the column of points carried one,
    # and the formulas beside them, so the panel says what it is quoting.
    stiffness_table(ax_s, have)
    fig.suptitle(
        r"$J(\theta) = \langle \mathrm{d}H/\mathrm{d}\theta \rangle$ against the twist:  "
        r"$\mathrm{d}J/\mathrm{d}\theta = \mathrm{d}^2E/\mathrm{d}\theta^2$, "
        r"$\rho_s = L^2 (\mathrm{d}J/\mathrm{d}\theta)/N$,  "
        r"$m^*/m = \rho_s^{\,0}/\rho_s$"
        "   |   a first derivative of measured data, where the energy curvature is a second "
        "one of differences",
        fontsize=8.5, color=INK_MUTED, y=1.0 + 2.0 / fig.get_figheight() / 10)
    return fig


# --------------------------------------------------------------------------- #
#  The three pages of a current_full run: the data, the fit, the stiffness     #
# --------------------------------------------------------------------------- #
#
# They answer three different questions and are deliberately not one page:
#
#   1. `current_full`  is Hellmann-Feynman right here?   J_hf against J_hf + R, as
#                      measured, no line through them.
#   2. `fit`           what slope do those points give?  the weighted fit, with the
#                      residuals under it, because a slope is only as good as the
#                      window it was taken in.
#   3. `stiffness`     what does that slope mean?        rho_s and m*/m against the
#                      swept coupling, both estimators, against the U = 0 band.


def per_site(row):
    """N = Lx Ly of a run: the divisor that turns a lattice current into a density"""
    Lx, Ly = dims_of(row[1])
    return float(Lx * Ly)


#: which system parameter a set of runs sweeps, and how its axis is labelled.  The
#: order is the order they are looked for in; the first one that is not constant wins.
SWEPT_AXES = (("U", r"$U/t$"), ("V", r"$V/t$"), ("Vd", r"$V_d/t$"),
              ("tprime", r"$t'/t$"), ("tn", r"$t_n/t$"), ("t", r"$t$"))


def swept_axis(found):
    """``(x, label)``: the one system parameter that differs between these runs.

    A stiffness page compares runs, and what it compares them *along* is whatever the
    batch swept -- usually U here.  An attractive sweep is drawn as |U| so that it
    reads left to right with the rest of the figures in this directory.  With nothing
    varying (a single run) the runs are simply numbered, which is honest: there is no
    curve to read, only points.
    """
    systems = [row[1].get("system", {}) for row in found]
    for key, label in SWEPT_AXES:
        values = np.array([float(d.get(key, 0.0)) for d in systems])
        if values.min() != values.max():
            if key == "U" and values.max() <= 0.0:
                return np.abs(values), r"$|U|/t$"
            return values, label
    # numbered by run, not by row: the x and y rows of one run sit at one position
    return np.asarray(_runs_once(found)[1], dtype=float), "run"


def page_colours(found):
    """one colour per row on the three pages below: `_page_colours` per run, and the
    y row of a run that has both axes in a darker shade of its x row's colour."""
    unique, _ = _runs_once(found)
    return _per_axis(_page_colours(unique), found)


def _page_colours(found):
    """one colour per run on the three pages below.

    ``run_colours`` separates runs by *which* parameter is switched on.  That is the
    right reading for the t'/t_n batches it was written for and says nothing at all
    about a sweep of a single coupling: every run of a U sweep is the same family and
    they would all come out the same blue.  So where the families do not separate the
    runs, shade the family's hue along the swept axis instead -- light to dark as the
    coupling grows, which reads as an ordering rather than as unrelated hues.
    """
    base = _run_colours(found)
    if len(set(base)) == len(found):
        return base
    x, _ = swept_axis(found)
    if x.min() == x.max():
        return [CATEGORICAL[k % len(CATEGORICAL)] for k in range(len(found))]
    hue = FAMILY_HUE[family_of(found[0][1])[0]]
    steps = np.linspace(0.35, -0.45, len(found))
    out = [None] * len(found)
    for rank, k in enumerate(np.argsort(x)):
        out[int(k)] = _shade(hue, steps[rank])
    return out


def rho_of(row, use_full):
    """the stiffness numbers of one run from one of the two estimators, or None.

    ``use_full`` picks the fit of ``J_hf + R`` over the fit of ``J_hf`` alone.  Both
    are the same ``stiffness()`` arithmetic on a different slope, which is the whole
    point of drawing them together: any gap between them is the Hellmann-Feynman
    error, not a different definition.
    """
    full = row[12]
    f = (full["fit"] if use_full else full["fit_hf"]) if full is not None else None
    if f is None and not use_full:
        f = row[8]                      # a run measured with `current` but not `current_full`
    return None if f is None else stiffness(row[1], f)


def current_full_panel(ax, have, colours, ax_r=None):
    """``J_hf`` and ``J_hf + R`` of every run on one axes, as measured -- no fit.

    Filled markers are the Hellmann-Feynman current alone, open markers the full
    derivative of the variational energy.  Where the two lie on top of each other the
    state is stationary and Hellmann-Feynman is exact there; where they separate, the
    slope of the filled series is not the stiffness and the page says so by showing
    both.  ``ax_r`` gets ``R`` by itself against zero -- the same statement with the
    large common part removed, which is the only way to see a small response at all.
    """
    for k, row in enumerate(have):
        full, N = row[12], per_site(row)
        marker = MARKERS[k % len(MARKERS)]
        ax.errorbar(full["theta"], full["J_hf"] / N, yerr=full["J_hf_err"] / N,
                    color=colours[k], ls="none", marker=marker, ms=6, capsize=3,
                    label=label_of(row[1]))
        ax.errorbar(full["theta"], full["J"] / N, yerr=full["J_err"] / N,
                    color=colours[k], ls="none", marker=marker, ms=6, capsize=3,
                    mfc=SURFACE)
        mark_excluded(ax, full["theta"], full["J_hf"] / N, full["fit"])
        mark_excluded(ax, full["theta"], full["J"] / N, full["fit"])
        if ax_r is not None:
            ax_r.errorbar(full["theta"], full["R"] / N, yerr=full["R_err"] / N,
                          color=colours[k], ls="none", marker=marker, ms=6, capsize=3,
                          label=label_of(row[1]))
    for axes in (ax, ax_r):
        if axes is None:
            continue
        axes.axhline(0.0, color=GRID, lw=1.0)
        axes.axvline(0.0, color=GRID, lw=1.0)
        legend(axes)
        style(axes)
    # the panels share x, so the label belongs under the lower one only
    a = theta_symbol(have)
    (ax_r or ax).set_xlabel(rf"$\theta_{a}/\pi$")
    ax.set_ylabel(rf"$\mathrm{{d}}E/\mathrm{{d}}\theta_{a} \,/\, N$   $[t]$")
    if ax_r is not None:
        ax_r.set_ylabel(r"$R \,/\, N$   $[t]$")
    return ax


def current_full_figure(found):
    """plot 1: the measured current with and without the response term.

    No fit is drawn here on purpose.  This page is the question "is the number I am
    about to differentiate the right number", and a line through the points answers a
    different one.
    """
    have = [row for row in found if row[12] is not None]
    for run_dir, *_rest in (row for row in found if row[12] is None):
        print(f"  {run_dir.name}: no current_full file, left off the J_hf vs J_hf+R page "
              "(measure with --measure_groups current_full)")
    if not have:
        print("  no twisted run has a current_full file yet: the J_hf vs J_hf+R page is "
              "skipped (measure with --measure_groups current_full)")
        return None

    colours = page_colours(have)
    fig, (ax, ax_r) = plt.subplots(2, 1, figsize=(9.6, 9.0), layout="constrained",
                                   facecolor=SURFACE, sharex=True,
                                   height_ratios=[1.45, 1.0])
    current_full_panel(ax, have, colours, ax_r=ax_r)
    ax.set_title(r"the two estimators of $\mathrm{d}E/\mathrm{d}\theta$ at each twist:  "
                 r"filled $J_{\mathrm{HF}}$,  open $J_{\mathrm{HF}} + R$",
                 fontsize=9.5, color=INK, pad=6)
    ax_r.set_title(r"the response term alone: zero for a stationary state, so its size "
                   r"is the Hellmann-Feynman error", fontsize=9.5, color=INK, pad=6)
    fig.suptitle(
        r"$\mathrm{d}E/\mathrm{d}\theta = \langle \mathrm{d}H/\mathrm{d}\theta \rangle"
        r" + R$,   $R = 2\,\mathrm{Re}\,\langle (O_\theta - \langle O_\theta \rangle)^*"
        r"\,(E_{\mathrm{loc}} - E) \rangle$,   $O_\theta = \partial \ln\psi/"
        r"\partial\theta$"
        "\n"
        r"Hellmann-Feynman keeps only the first term, which is exact for an eigenstate "
        r"and for a variational state only where $R$ vanishes",
        fontsize=8.5, color=INK_MUTED)
    return fig


def fit_panel(ax, have, colours, ax_res=None):
    """the full current with its weighted fit, and the pulls under it.

    ``J`` is odd in ``theta``, so the fit is ``j0 + kappa x (+ d x^3)`` with x in
    radians and ``kappa = d2E/dtheta2``.  The fit of ``J_hf`` alone is drawn dashed in
    the same colour: two lines that differ in *slope* and not merely in offset are a
    stiffness that Hellmann-Feynman would have got wrong.

    The lower axes is the pull, ``(J - fit)/sigma``, which is what says whether the
    flux window was small enough.  A systematic arc there is a missing cubic term, and
    the curvature is reading it as slope.
    """
    for k, row in enumerate(have):
        full, N = row[12], per_site(row)
        f, hf = full["fit"], full["fit_hf"]
        marker = MARKERS[k % len(MARKERS)]
        s, s_hf = stiffness(row[1], f), stiffness(row[1], hf)
        ax.errorbar(full["theta"], full["J"] / N, yerr=full["J_err"] / N,
                    color=colours[k], ls="none", marker=marker, ms=6, capsize=3,
                    mfc=SURFACE,
                    label=label_of(row[1]) + "\n"
                          + rf"      $\rho_s = {s['rho_s']:+.4f} \pm {s['rho_s_err']:.4f}$"
                          + rf" $[t]$,  $\chi^2/\mathrm{{dof}} = {f['chi2_per_dof']:.2f}$"
                          + "\n"
                          + rf"      HF only: ${s_hf['rho_s']:+.4f} \pm "
                          + rf"{s_hf['rho_s_err']:.4f}$ (dashed)")
        mark_excluded(ax, full["theta"], full["J"] / N, f)
        grid = fit_grid(full["theta"], f)
        design = np.stack([(np.pi * grid) ** p for p in f["powers"]], axis=1)
        ax.plot(grid, (design @ f["coef"]) / N, color=colours[k], lw=1.6, alpha=0.9)
        design_hf = np.stack([(np.pi * grid) ** p for p in hf["powers"]], axis=1)
        ax.plot(grid, (design_hf @ hf["coef"]) / N, color=colours[k], lw=1.2, ls="--",
                alpha=0.55)
        if ax_res is not None:
            x = np.pi * full["theta"]
            at_points = np.stack([x ** p for p in f["powers"]], axis=1) @ f["coef"]
            bar = np.where(full["J_err"] > 0, full["J_err"], np.nan)
            ax_res.plot(full["theta"], (full["J"] - at_points) / bar, color=colours[k],
                        ls="none", marker=marker, ms=6, label=label_of(row[1]))
    ax.axhline(0.0, color=GRID, lw=1.0)
    ax.axvline(0.0, color=GRID, lw=1.0)
    ax.set_ylabel(r"$(J_{\mathrm{HF}} + R) \,/\, N$   $[t]$")
    legend(ax)
    style(ax)
    if ax_res is not None:
        for level in (-1.0, 0.0, 1.0):
            ax_res.axhline(level, color=GRID, lw=1.0,
                           ls="-" if level == 0.0 else ":")
        ax_res.axvline(0.0, color=GRID, lw=1.0)
        ax_res.set_ylabel(r"pull   $(J - \mathrm{fit})/\sigma$")
        legend(ax_res)
        style(ax_res)
    # shared x: one label, under whichever axes is the lower one
    (ax_res or ax).set_xlabel(rf"$\theta_{theta_symbol(have)}/\pi$")
    return ax


def fit_figure(found):
    """plot 2: the slope extraction itself, with its residuals."""
    have = [row for row in found if row[12] is not None]
    if not have:
        print("  no twisted run has a current_full file yet: the fit page is skipped "
              "(measure with --measure_groups current_full)")
        return None

    colours = page_colours(have)
    fig, (ax, ax_res) = plt.subplots(2, 1, figsize=(9.6, 9.4), layout="constrained",
                                     facecolor=SURFACE, sharex=True,
                                     height_ratios=[1.7, 1.0])
    fit_panel(ax, have, colours, ax_res=ax_res)
    ax.set_title(r"the weighted fit $J = j_0 + \kappa\,\theta_\mathrm{rad} "
                 r"(+ d\,\theta_\mathrm{rad}^3)$, whose slope at the origin is "
                 r"$\mathrm{d}^2E/\mathrm{d}\theta^2$", fontsize=9.5, color=INK, pad=6)
    ax_res.set_title("the pulls: a trend here is a flux window too wide for the fitted "
                     "powers, and the slope has absorbed it",
                     fontsize=9.5, color=INK, pad=6)
    fig.suptitle(
        r"$\mathrm{d}^2E/\mathrm{d}\theta^2$ as the slope of the measured current:  "
        r"$\rho_s = L^2 (\mathrm{d}J/\mathrm{d}\theta)/N$"
        "   |   solid: the full derivative; dashed: Hellmann-Feynman alone"
        "\n"
        r"$j_0$ must vanish by time reversal -- it is fitted rather than imposed, so "
        r"that a biased current shows up as an intercept instead of hiding in $\kappa$",
        fontsize=8.5, color=INK_MUTED)
    return fig


#: the two estimators as they are drawn on the stiffness page: (label, use_full,
#: colour, marker, face).  The Hellmann-Feynman series is open and the full one filled,
#: because the full one is the answer and the other is the check.
RHO_SERIES = ((r"$J_{\mathrm{HF}}$ only (Hellmann-Feynman)", False, AFQMC_C, "o"),
              (r"$J_{\mathrm{HF}} + R$ (full derivative)", True, INK, "s"))

#: two more routes to the same rho_s, drawn on the rho_s panel only where a run measured
#: their group (2026-12-22): (label, `rho_extra` key, colour, marker).  Neither uses a
#: fit across independently measured twists of the current
RHO_EXTRA = ((r"$E(\theta) - E(0)$, reweighted from $\theta = 0$", "reweight",
              CATEGORICAL[1], "D"),
             (r"$\mathrm{d}^2E/\mathrm{d}\theta^2$ at $\theta = 0$, one batch", "curvature",
              CATEGORICAL[2], "v"))
#: how far the RHO_EXTRA series are moved sideways, in units of the x axis, so that
#: they do not hide under the current-fit points they agree with (said on the page)
RHO_EXTRA_SHIFT = 0.12


def stiffness_panel(ax, found, x, xlabel, key="rho_s", err_key="rho_s_err",
                    reference="free", ylabel=None):
    """one of the two numbers on the stiffness page, against the swept coupling.

    Both estimators are drawn, and the U = 0 band of the *same* L, Ne, t, t' as the
    reference -- the honest one, because it is what the stiffness would be with the
    interaction switched off and nothing else changed.  A reference that is nan (an
    open shell) is simply not drawn.
    """
    # one series per estimator and per twist axis: rho_s^x and rho_s^y of a rectangle
    # are different numbers and must not be joined into one line.  The y series is
    # darker and dash-dotted; an x-only page draws exactly what it always did
    axes_here = sorted({axis_of(row[1]) for row in found})
    named = len(axes_here) > 1
    for axis in axes_here:
        rows = [(k, row) for k, row in enumerate(found) if axis_of(row[1]) == axis]
        suffix = rf"  ($\theta_{AXIS_NAMES[axis]}$)" if named else ""
        for label, use_full, colour, marker in RHO_SERIES:
            got = [(x[k], rho_of(row, use_full)) for k, row in rows]
            got = [(xv, s) for xv, s in got if s is not None and np.isfinite(s[key])]
            if not got:
                continue
            xs = np.array([xv for xv, _ in got])
            ys = np.array([s[key] for _, s in got])
            es = np.array([s[err_key] for _, s in got])
            order = np.argsort(xs)
            c = _shade(colour, -0.45) if axis == 1 and named else colour
            ax.errorbar(xs[order], ys[order], yerr=es[order], color=c,
                        marker=marker if axis == 0 else MARKERS[2], ms=6, capsize=3, lw=1.4,
                        ls="-" if axis == 0 else "-.",
                        mfc=SURFACE if not use_full else c, label=label + suffix)
        # the reweighted and one-batch-curvature routes, on the rho_s panel only
        for j, (label, which, colour, marker) in enumerate(RHO_EXTRA if key == "rho_s"
                                                           else ()):
            shift = (2 * j - 1) * RHO_EXTRA_SHIFT * (np.ptp(x) / 12.0 if np.ptp(x) else 1.0)
            got = [(x[k] + shift, rho_extra(row, which)) for k, row in rows]
            got = [(xv, s) for xv, s in got if s is not None and np.isfinite(s[key])]
            if not got:
                continue
            xs = np.array([xv for xv, _ in got])
            ys = np.array([s[key] for _, s in got])
            es = np.array([s[err_key] for _, s in got])
            order = np.argsort(xs)
            c = _shade(colour, -0.45) if axis == 1 and named else colour
            ax.errorbar(xs[order], ys[order], yerr=es[order], color=c, marker=marker,
                        ms=5, mec=INK, mew=0.8, capsize=3, lw=1.1,
                        ls="-" if axis == 0 else "-.", zorder=4, label=label + suffix)
        if reference:
            ref = []
            for k, row in rows:
                s = rho_of(row, True) or rho_of(row, False)
                if s is not None and np.isfinite(s.get(reference, np.nan)):
                    ref.append((x[k], s[reference]))
            if ref:
                xs = np.array([xv for xv, _ in ref])
                ys = np.array([yv for _, yv in ref])
                order = np.argsort(xs)
                ax.plot(xs[order], ys[order], color=REF_C, lw=1.4,
                        ls="--" if axis == 0 else ":",
                        label=r"$U = 0$ band, same $L$, $N_e$, $t$, $t'$" + suffix)
    ax.axhline(0.0, color=GRID, lw=1.0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel or r"$\rho_s$   $[t]$")
    legend(ax)
    style(ax)
    return ax


def stiffness_figure(found):
    """plot 3: the stiffness and the band mass the slopes imply, across the sweep."""
    x, xlabel = swept_axis(found)
    if not any(rho_of(row, True) or rho_of(row, False) for row in found):
        print("  no run has a current fit: the stiffness page is skipped")
        return None

    fig, (ax_rho, ax_m) = plt.subplots(1, 2, figsize=(12.6, 4.8), layout="constrained",
                                       facecolor=SURFACE)
    stiffness_panel(ax_rho, found, x, xlabel)
    ax_rho.set_title(r"the superfluid stiffness $\rho_s = L^2 (\mathrm{d}^2E/"
                     r"\mathrm{d}\theta^2)/N$", fontsize=9.5, color=INK, pad=6)
    stiffness_panel(ax_m, found, x, xlabel, key="m_star", err_key="m_star_err",
                    reference=None, ylabel=r"$m^*/m$")
    ax_m.axhline(1.0, color=REF_C, lw=1.4, ls="--")
    ax_m.set_title(r"the band mass it implies, $m^*/m = \rho_s^{\,0}/\rho_s$   "
                   r"(dashed: the free band)", fontsize=9.5, color=INK, pad=6)
    fig.suptitle(
        "the stiffness of the sweep, from both estimators"
        "   |   filled: the full $\\mathrm{d}E/\\mathrm{d}\\theta$; "
        "open: Hellmann-Feynman alone"
        "\n"
        "where the two series separate, the gap is the error Hellmann-Feynman makes on "
        "a state that is not stationary -- not a different definition of the stiffness",
        fontsize=8.5, color=INK_MUTED)
    return fig


#: name -> (what draws it, what its PNG is called).  --figures names these.
#:
#: ``current`` owns ``stiffness.png`` and is the default: J = dE/dtheta is the quantity
#: this page is about, and it is a *first* derivative of data that was measured, where the
#: energy curvature is a second derivative of differences.  It also carries its own free
#: checks -- J(0) = 0 by time reversal, and equal-and-opposite slopes about it -- which the
#: energy parabola does not.  The energy view is still available as ``stiffness_energy.png``.
#:
#: ``current_full``, ``fit`` and ``stiffness`` are the three pages of a run measured
#: with ``--measure_groups current_full``: the data, the slope, and what the slope
#: means.  They skip themselves with a printed line where the files are not there, so
#: that having them in the default list costs nothing on an older run.
FIGURES = {"current": (current_figure, "stiffness.png"),
           "energy": (energy_figure, "stiffness_energy.png"),
           "current_full": (current_full_figure, "stiffness_current_full.png"),
           "fit": (fit_figure, "stiffness_fit.png"),
           "stiffness": (stiffness_figure, "stiffness_rho.png")}


def draw(found, args):
    """the figures --figures asked for, saved as PNGs unless the caller said not to"""
    args.outdir.mkdir(parents=True, exist_ok=True)
    written = []
    for name in args.figures:
        make, filename = FIGURES[name]
        fig = make(found)
        if fig is None:
            continue              # the page said why, and there is nothing to save
        out = args.outdir / filename
        if args.png:
            fig.savefig(out, dpi=args.dpi, facecolor=SURFACE, bbox_inches="tight")
            print(f"-> {out}")
            written.append(out)
        if not args.keep_open:
            plt.close(fig)
    return written[0] if written else None


def read_reweight_cut(run_dir, args, axis=0):
    """E(theta) - E(0) on the cut along `axis`, reweighted from the theta = 0 member's
    own samples (``observables_twist.calculate_reweight``), or None.

    The file belongs to the theta = 0 member's stem and holds one row per twist of the
    run, ``[theta_x, theta_y, dE, var_dE, E, ess, N_mc]`` for the whole lattice.
    Returned as arrays over the twists on the cut, ordered by theta: theta (units of pi
    along `axis`), dE, dE_err (= sqrt(var_dE / N_mc)), ess -- whole lattice, as saved.
    """
    manifest = load_manifest(run_dir)
    origin = [e for e in manifest["systems"]
              if float(e.get("theta_x", 0.0)) == 0.0 and float(e.get("theta_y", 0.0)) == 0.0]
    if not origin:
        return None
    got = measured(args.results, origin[0]["stem"], "energy_rw")
    if got is None:
        return None
    got = np.atleast_2d(got)
    along, across = (got[:, 0], got[:, 1]) if axis == 0 else (got[:, 1], got[:, 0])
    keep = across == 0.0
    if keep.sum() < 2:
        return None
    order = np.argsort(along[keep])
    rows = got[keep][order]
    return {"theta": along[keep][order], "dE": rows[:, 2],
            "dE_err": np.sqrt(np.clip(rows[:, 3], 0.0, None) / rows[:, 6]), "ess": rows[:, 5]}


def read_curvature_cut(run_dir, args, axis=0):
    """the one-batch ``d2E/dtheta_axis^2`` at every twist of one run's cut, or None.

    ``observables_twist.calculate_curvature`` saves, per twist,

        [d2E_x, d2E_y, hf_x, hf_y, dia_x, dia_y, var x 6 in the same order, N_mc]

    for the whole lattice, per radian^2.  Returned as a dict of arrays over the twists
    on the cut through theta = 0 along `axis` that have the file, ordered by theta:
    theta (units of pi), and d2E, hf, dia with their ``_err`` -- whole lattice, per
    radian^2, as saved (divide by N for per site, times L_a^2 / N for rho_s).  None
    where no twist of the cut has one (the group is opt-in).
    """
    manifest = load_manifest(run_dir)
    rows = []
    for entry in manifest["systems"]:
        th = _on_axis(entry, axis)
        if th is None:
            continue
        got = measured(args.results, entry["stem"], "curvature")
        if got is None:
            continue
        n_mc = float(got[12])
        vals = [th]
        for k in range(3):
            vals += [float(got[2 * k + axis]),
                     float(np.sqrt(max(float(got[6 + 2 * k + axis]), 0.0) / n_mc))]
        rows.append(tuple(vals))
    if not rows:
        return None
    rows.sort()
    cols = [np.array(c, dtype=float) for c in zip(*rows)]
    keys = ("theta", "d2E", "d2E_err", "hf", "hf_err", "dia", "dia_err")
    return dict(zip(keys, cols))


def read_curvature(run_dir, args, axis=0):
    """the one-twist ``d2E/dtheta_axis^2`` at theta = 0 of one run, or None.

    ``observables_twist.calculate_curvature`` saves, per twist,

        [d2E_x, d2E_y, hf_x, hf_y, dia_x, dia_y, var x 6 in the same order, N_mc]

    for the whole lattice, per radian^2.  Returned as {name: (rho, err)} in stiffness
    units, rho = (L_axis^2 / N) d2E, for the twist on the origin of the run.
    """
    manifest = load_manifest(run_dir)
    Lx, Ly = dims_of(manifest)
    for entry in manifest["systems"]:
        if float(entry.get("theta_x", 0.0)) or float(entry.get("theta_y", 0.0)):
            continue
        got = measured(args.results, entry["stem"], "curvature")
        if got is None:
            return None
        scale = (Lx, Ly)[axis] ** 2 / (Lx * Ly)
        n_mc = float(got[12])
        return {name: (scale * float(got[2 * k + axis]),
                       scale * float(np.sqrt(max(float(got[6 + 2 * k + axis]), 0.0) / n_mc)))
                for k, name in enumerate(("d2E", "hf", "dia"))}
    return None


def fit_reweight(rw):
    """d2E/dtheta2 of the reweighted E(theta) - E(0) cut (`read_reweight_cut`), or None.

    ``dE = b x + c x^2 (+ q x^4)``, x in radians, through the origin: dE(0) = 0 by
    construction (the theta = 0 row is its own reference and carries no error), so it
    is left out and there is no constant.  The linear term is the time-reversal check,
    as in `fit`; the quartic is fitted where there are 5 or more points, as there.
    Points with an effective sample fraction below 0.5 are left out.

    **The error bar is an upper bound.**  Every twist is reweighted from one batch, so
    the points are correlated and the file keeps only their variances.  For the fitted
    curvature, a linear combination sum_i w_i dE_i, the error is at most
    sum_i |w_i| sigma_i (the fully correlated case, Cauchy-Schwarz); that is what is
    quoted.  The uncorrelated sqrt(sum_i (w_i sigma_i)^2) is kept as ``d2E_err_diag``.
    """
    if rw is None:
        return None
    keep = (rw["theta"] != 0.0) & (rw["ess"] >= 0.5) & (rw["dE_err"] > 0)
    if keep.sum() < 3:
        return None
    x = np.pi * rw["theta"][keep]
    y, e = rw["dE"][keep], rw["dE_err"][keep]
    powers = [1, 2] + ([4] if x.size >= 5 else [])
    A = np.stack([x ** k for k in powers], axis=1) / e[:, None]
    W = np.linalg.pinv(A) / e[None, :]          # coef = W @ y
    coef = W @ y
    k = powers.index(2)
    resid = y - np.stack([x ** p for p in powers], axis=1) @ coef
    dof = max(x.size - len(powers), 1)
    return {"powers": powers, "coef": coef, "n": int(x.size),
            "b": coef[0], "b_err": float(np.sum(np.abs(W[0]) * e)),
            "d2E": 2.0 * coef[k], "d2E_err": 2.0 * float(np.sum(np.abs(W[k]) * e)),
            "d2E_err_diag": 2.0 * float(np.sqrt(np.sum((W[k] * e) ** 2))),
            "chi2_per_dof": float(np.sum((resid / e) ** 2) / dof)}


def curvature_at_origin(cv):
    """the one-batch full d2E/dtheta2 at theta = 0 from the `curvature` cut
    (`read_curvature_cut`), as a fit-shaped dict for `stiffness`, or None: one twist,
    one batch, no fit across twists."""
    if cv is None or not np.any(cv["theta"] == 0.0):
        return None
    i = int(np.flatnonzero(cv["theta"] == 0.0)[0])
    return {"d2E": float(cv["d2E"][i]), "d2E_err": float(cv["d2E_err"][i]),
            "hf": float(cv["hf"][i]), "hf_err": float(cv["hf_err"][i])}


def rho_extra(row, which):
    """the stiffness numbers of one run from the reweighted E(theta) - E(0) fit
    (``which="reweight"``) or the one-batch d2E/dtheta2 at theta = 0
    (``which="curvature"``), or None where the run did not measure that group."""
    f = (fit_reweight(row[1].get("_reweight")) if which == "reweight"
         else curvature_at_origin(row[1].get("_curvature")))
    return None if f is None else stiffness(row[1], f)


def report(found, args=None):
    """the numbers behind the figures, one block per run"""
    print(f"\n{'=' * 92}")
    for (run_dir, manifest, theta, E, err, f, s, f_E, f_J, th_j, J, J_err,
         full) in found:
        a = AXIS_NAMES[s["axis"]]
        print(f"{run_dir.name}   [theta_{a}]")
        print(f"  {theta.size} twists along {a}, |theta_{a}| <= {np.abs(theta).max():g} pi,  "
              f"{s['Lx']}x{s['Ly']} (L_{a} = {s['L']}), Ne={s['Ne']} (n={s['n']:.4f}), "
              f"t={s['t']:g}")
        print(f"  energy fit, powers {f_E['powers']},  chi2/dof = {f_E['chi2_per_dof']:.2f}")
        print(f"    linear term b = {f_E['b']:+.3e} +- {f_E['b_err']:.1e}  "
              + ("(zero within error, as time reversal requires)"
                 if abs(f_E["b"]) <= 2 * f_E["b_err"] else
                 "  <- NOT zero within 2 sigma, the curvature inherits it"))
        print(f"    d2E/dtheta2 = {f_E['d2E']:+.5f} +- {f_E['d2E_err']:.5f}   [t]")
        ref = full["fit"] if full is not None else f_J
        if ref is not None and ref.get("cut") is not None:
            print(f"  TRIMMED: the cubic term was {ref['cubic_pull_untrimmed']:.1f} sigma "
                  f"from zero on |theta_{a}| <= {ref['cut']:g} pi; every current fit "
                  f"below leaves out theta_{a} = +-{ref['cut']:g} pi "
                  f"({int(np.sum(ref['keep']))} of {ref['keep'].size} twists)")
        if f_J is None:
            print("  no current file: the stiffness below is the energy curvature, which "
                  "at a small flux window has by far the larger error bar")
        else:
            print(f"  current fit, {int(np.sum(f_J['keep']))} twists, powers {f_J['powers']},  "
                  f"chi2/dof = {f_J['chi2_per_dof']:.2f}   <- the estimator used")
            print(f"    intercept j0 = {f_J['j0']:+.3e} +- {f_J['j0_err']:.1e}  "
                  + ("(zero within error, as it must be)"
                     if abs(f_J["j0"]) <= 2 * f_J["j0_err"] else
                     "  <- NOT zero within 2 sigma: a biased current"))
            print(f"    dJ/dtheta   = {f_J['d2E']:+.5f} +- {f_J['d2E_err']:.5f}   [t]")
            gap = f_J["d2E"] - f_E["d2E"]
            bar = np.hypot(f_J["d2E_err"], f_E["d2E_err"])
            print(f"    the two routes differ by {gap:+.4f} +- {bar:.4f}"
                  + ("  (consistent)" if abs(gap) <= 2 * bar else
                     "  <- 2 sigma apart: do not trust either until this is understood"))
        if full is None:
            print("  no current_full file: the response term R is unmeasured, so the "
                  "numbers below assume Hellmann-Feynman is exact here")
        else:
            f_F, f_H, f_R = full["fit"], full["fit_hf"], full["fit_R"]
            s_F, s_H = stiffness(manifest, f_F), stiffness(manifest, f_H)
            worst = int(np.argmax(np.abs(full["R"])))
            print(f"  full current fit (J_hf + R), {int(np.sum(f_F['keep']))} twists, "
                  f"powers {f_F['powers']},  chi2/dof = {f_F['chi2_per_dof']:.2f}")
            print(f"    intercept j0 = {f_F['j0']:+.3e} +- {f_F['j0_err']:.1e}  "
                  + ("(zero within error, as it must be)"
                     if abs(f_F["j0"]) <= 2 * f_F["j0_err"] else
                     "  <- NOT zero within 2 sigma: a biased current"))
            # R(0) must vanish by time reversal at the symmetric point, and the cubic
            # term must be small: either failing means the state is not stationary
            # (unconverged, biased phase head, or a level crossing near theta = 0)
            i0 = int(np.argmin(np.abs(full["theta"])))
            if abs(full["theta"][i0]) < 1e-9 and full["R_err"][i0] > 0:
                r0, r0e = full["R"][i0], full["R_err"][i0]
                print(f"    R(0)         = {r0:+.3e} +- {r0e:.1e}  "
                      + ("(zero within error, as time reversal requires)"
                         if abs(r0) <= 2 * r0e else
                         "  <- NOT zero within 2 sigma: the state is not stationary at "
                         "theta = 0, do not trust the stiffness"))
            if 3 in f_F["powers"]:
                k3 = f_F["powers"].index(3)
                c3, c3e = f_F["coef"][k3], f_F["sigma"][k3]
                print(f"    cubic term   = {c3:+.3e} +- {c3e:.1e}  "
                      + ("(zero within error)" if abs(c3) <= 2 * c3e else
                         "  <- NOT zero within 2 sigma: J is not linear over the window "
                         "(non-stationary twists or a nearby level crossing)"))
            print(f"    dJ/dtheta   = {f_F['d2E']:+.5f} +- {f_F['d2E_err']:.5f}   [t]"
                  f"   (HF alone: {f_H['d2E']:+.5f} +- {f_H['d2E_err']:.5f})")
            print(f"    dR/dtheta   = {f_R['d2E']:+.5f} +- {f_R['d2E_err']:.5f}   [t]  "
                  + ("(zero within error: Hellmann-Feynman is exact here)"
                     if abs(f_R["d2E"]) <= 2 * f_R["d2E_err"] else
                     "  <- the curvature HF misses; the full fit is the one to quote"))
            print(f"    largest |R| over the twists: {abs(full['R'][worst]):.5f} at "
                  f"theta = {full['theta'][worst]:+g} pi, against "
                  f"|J_hf| = {abs(full['J_hf'][worst]):.5f} there "
                  f"({abs(full['R'][worst]) / max(abs(full['J_hf'][worst]), 1e-12):.1%})")
            print(f"    rho_s from the full derivative = {s_F['rho_s']:+.5f} +- "
                  f"{s_F['rho_s_err']:.5f}   [t]   (HF alone: {s_H['rho_s']:+.5f} +- "
                  f"{s_H['rho_s_err']:.5f})")
        print(f"  d2E/dtheta2  = {f['d2E']:+.5f} +- {f['d2E_err']:.5f}   [t]")
        print(f"  rho_s^{a}      = {s['rho_s']:+.5f} +- {s['rho_s_err']:.5f}   [t]  "
              f"= {s['rho_over_t']:+.5f} t")
        f_rw = fit_reweight(manifest.get("_reweight"))
        if f_rw is not None:
            s_rw = stiffness(manifest, f_rw)
            print(f"  reweighted E(theta) - E(0), {f_rw['n']} twists, powers "
                  f"{f_rw['powers']}:  rho_s = {s_rw['rho_s']:+.5f} +- "
                  f"{s_rw['rho_s_err']:.5f} (bound; uncorrelated "
                  f"{s_rw['rho_s_err'] * f_rw['d2E_err_diag'] / f_rw['d2E_err']:.5f})   "
                  f"linear {f_rw['b']:+.2e} +- {f_rw['b_err']:.1e},  "
                  f"chi2/dof {f_rw['chi2_per_dof']:.2f}")
        one = read_curvature(run_dir, args, s["axis"]) if args is not None else None
        if one is not None:
            print("  one twist (theta = 0, d2E/dtheta2 measured directly):  "
                  f"full {one['d2E'][0]:+.5f} +- {one['d2E'][1]:.5f}   "
                  f"HF {one['hf'][0]:+.5f} +- {one['hf'][1]:.5f}   "
                  f"diamagnetic {one['dia'][0]:+.5f} +- {one['dia'][1]:.5f}   [t]")
        if s["closed_shell"]:
            print(f"    U=0 band at this filling: {s['free']:.4f} t   "
                  f"({s['fraction']:+.3f} of it)")
        else:
            print(f"    U=0 band at this filling: undefined -- Ne = {s['Ne']} is an open "
                  f"shell on the {s['Lx']}x{s['Ly']}, where the free curvature diverges")
        if s["tn"] and np.isfinite(s["free_eff"]):
            print(f"    the same band at the mean-field t_eff = t + t_n n = "
                  f"{s['t_eff']:.4f}: {s['free_eff']:.4f} t   ({s['fraction_eff']:+.3f} of it)"
                  "   <- the reference for a t_n run")
        if s["tn"] and np.isfinite(s["free_eff1"]):
            print(f"    and at t_eff(n=1) = t + t_n = {s['t_eff1']:.4f}: "
                  f"{s['free_eff1']:.4f} t   ({s['fraction_eff1']:+.3f} of it)"
                  "   <- the unit the U/t rescaling is defined in")
            print(f"    rho_s / t_eff = {s['rho_over_teff']:+.4f}, "
                  f"rho_s / t_eff(n=1) = {s['rho_over_teff1']:+.4f}")
        if np.isfinite(s["m_star"]):
            print(f"  m*/m         = {s['m_star']:.4f} +- {s['m_star_err']:.4f}   "
                  "(band mass: the free stiffness above over the measured one)")
            if s["tn"]:
                print(f"    against the t_eff band: {s['m_star_eff']:.4f} +- "
                      f"{s['m_star_eff_err']:.4f};   against the t_eff(n=1) band: "
                      f"{s['m_star_eff1']:.4f} +- {s['m_star_eff1_err']:.4f}")
        else:
            print("  m*/m         = undefined: no positive stiffness, or no free band "
                  "to compare against at this filling")


def main(args):
    found = collect(args)
    out = draw(found, args)
    report(found, args)
    return out


if __name__ == "__main__":
    main(build_args().parse_args())
