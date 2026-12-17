#!/usr/bin/env python
"""Three estimates of the pairing gap Delta of the attractive Hubbard model, and T_pair.

T_c in 2D is min(T_theta, T_pair): the stiffness gives the phase-ordering scale, and
this module gives the pair-formation scale through the gap, T_pair ~ Delta / 1.764 (the
weak-coupling BCS ratio for an s-wave gap; at strong |U| the gap measures pair *binding*
and T_pair is a crossover, not a transition).  The three estimates:

  1. ``onsite_gap`` -- the order-parameter plateau.  The on-site pair correlation
     P_0(R) = <Delta_0^dag(r+R) Delta_0(r)>, Delta_0 = c_up c_dn, saturates at
     |<c_dn c_up>|^2, and the BCS decoupling of -|U| n_up n_dn gives
         Delta = |U| sqrt(P_0(R -> inf)).
     Read off the ``onsite_pair`` file of ``observables.calculate_onsite_paircorrs``, over
     the same |r| >= L/2 shells Phi is (``plot_nqs.order_parameter``).  Good at weak and
     intermediate |U|; at strong |U| the amplitude saturates near sqrt(n(2-n))/2 while the
     true gap is ~|U|/2, so it OVERESTIMATES there by construction.

  2. ``fit_nk`` -- a BCS fit to the momentum distribution.  Pairing smears the Fermi
     step over a width Delta:
         n_sigma(k) = 1/2 (1 - xi_k / E_k),  xi_k = eps_k - mu,  E_k = sqrt(xi_k^2 + Delta^2)
     with eps_k the BARE band (the Hartree shift -|U| n/2 is a constant and goes into mu).
     Fitted two ways: ``bcs`` (Delta, mu), and ``bcs_z`` (Delta, mu, Z) with
         n_sigma(k) = Z v_k^2 + (1 - Z) n_sigma,
     a quasiparticle weight with its incoherent part spread flat, so that smearing by
     correlations is not all charged to the gap.  Z and Delta both flatten the step and
     the 8 x 8 zone has few k near k_F, so the two can trade off: the spread between the
     two fits is part of the error bar.  n(k) is the transform of slot 1 of a pair file,
     so this needs no new measurement -- but needs the FULL displacement map.

  3. ``bcs_mean_field`` -- the T = 0 mean-field gap at the same density on a large
     lattice, solved self-consistently.  Not a measurement: the reference the other two
     are read against.  Mean field overestimates the gap at intermediate |U| (no
     fluctuations) and its own T_c ~ Delta/1.764 is the textbook T_pair.

    python gap_estimates.py                       # every U run here: the table, all three
    python gap_estimates.py --run '*L8*'
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, least_squares

SCRIPTS = Path(__file__).resolve().parent
HERE = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "NQS"))
import free_fermion
from plot_nqs import Run, order_parameter, shell_profile, shell_table

#: Delta(0) / k_B T_c of weak-coupling BCS, s-wave: pi / e^gamma
BCS_RATIO = np.pi / np.exp(np.euler_gamma)          # 1.764


# --------------------------------------------------------------------------- #
#  3. the mean-field reference                                                #
# --------------------------------------------------------------------------- #
def _band(L, t=1.0, tp=0.0):
    k = 2.0 * np.pi * np.arange(L) / L
    kx, ky = np.meshgrid(k, k, indexing="ij")
    return (-2.0 * t * (np.cos(kx) + np.cos(ky)) - 4.0 * tp * np.cos(kx) * np.cos(ky)).ravel()


def bcs_mean_field(n, U, t=1.0, tp=0.0, L=512):
    """(Delta, mu) of T = 0 BCS mean field for -|U| n_up n_dn at total density n.

    Number:  n = 1/N sum_k (1 - xi_k / E_k);   gap: 1 = |U|/N sum_k 1 / (2 E_k).
    mu here includes the Hartree shift.  On an L x L grid, so a gap far below the k
    spacing at the Fermi surface (~ 4 pi t / L) is not resolved: (0, nan) is returned
    when the gap equation has no root above 1e-4 t -- which on L = 512 means |U| ~< 1.
    """
    U = abs(U)
    if U == 0.0:
        return 0.0, np.nan
    eps = _band(L, t, tp)
    lo, hi = eps.min() - 10.0 * U - 10.0, eps.max() + 10.0 * U + 10.0

    def mu_of(delta):
        f = lambda mu: np.mean(1.0 - (eps - mu) / np.hypot(eps - mu, delta)) - n
        return brentq(f, lo, hi, xtol=1e-12)

    def gap(delta):
        mu = mu_of(delta)
        return U * np.mean(0.5 / np.hypot(eps - mu, delta)) - 1.0

    d_lo, d_hi = 1e-4, 4.0 * U + 4.0 * abs(t)
    if gap(d_lo) <= 0.0:
        return 0.0, np.nan
    delta = brentq(gap, d_lo, d_hi, xtol=1e-10)
    return float(delta), float(mu_of(delta))


# --------------------------------------------------------------------------- #
#  1. the plateau                                                             #
# --------------------------------------------------------------------------- #
def onsite_gap(run, mode="connected", table=None):
    """(Delta, error, sqrt(P_inf), n far shells) from a run's onsite_pair file, or None.

    The plateau is the mean of P_0 over the |r| >= L/2 shells, exactly as Phi is formed
    for the bond channels -- with factor 1, not ``CP_FACTOR``: Delta_0 = c_up c_dn on one
    site is already the whole singlet, so its plateau is |<c_dn c_up>|^2 as it stands.
    Delta is nan where the far shells average non-positive (no order)."""
    if not run.has("onsite_pair"):
        return None
    res, var = run.array("onsite_pair")
    col = 3 if mode == "connected" else 0
    table = table or shell_table(*run.shape, swap=True)
    dist, y, e, _ = shell_profile(res[..., col], run.err(var[..., col]), table)
    phi, phi_err, *_, n = order_parameter(dist, y, e, run.shape, factor=1.0)
    if phi is None or not np.isfinite(phi):
        return np.nan, np.nan, np.nan, n
    U = abs(run.U)
    return U * phi, (np.nan if phi_err is None else U * phi_err), phi, n


# --------------------------------------------------------------------------- #
#  2. the n(k) fit                                                            #
# --------------------------------------------------------------------------- #
def momentum_distribution(g):
    """n_sigma(k) on the unshifted k grid from g(R) = 1/N sum_r <c^dag(r+R) c(r)>.

    The same transform as ``plot_V_phi.momentum_distribution`` (the inverse FFT times N,
    because g is stored as <c^dag(r + R) c(r)>)."""
    return np.real(np.fft.ifft2(g)) * g.size


def one_body(run):
    """(g, g_err) on the displacement grid: slot 1 of the d-wave pair file, or None.

    None when the map is partial (a `cheap` pair run): n(k) needs every displacement."""
    if not run.has("dwave_pair"):
        return None
    res, var = run.array("dwave_pair")
    g = np.asarray(res[..., 1], dtype=float)
    if not np.isfinite(g).all():
        return None
    return g, run.err(np.asarray(var[..., 1], dtype=float))


def bcs_vk2(eps, delta, mu):
    xi = eps - mu
    return 0.5 * (1.0 - xi / np.hypot(xi, max(delta, 1e-12)))


def fit_nk(run, t=None, tp=None):
    """{'bcs': fit, 'bcs_z': fit, 'eps', 'nk', 'nk_err'} for one run, or None.

    A fit is a dict of Delta, mu (and Z), their errors, and chi2 per degree of freedom.
    The n(k) error is the quadrature sum of the g(R) errors -- the same at every k, and
    an overestimate of independence the reduced chi2 corrects: the parameter errors are
    scaled by sqrt(chi2_red) where it exceeds 1.  Every k of the zone enters, so a
    symmetry star is weighted by its size, which is what the zone sum does too."""
    ob = one_body(run)
    if ob is None:
        return None
    g, g_err = ob
    L = run.L
    t = run.t if t is None else t
    tp = run.tp if tp is None else tp
    nk = momentum_distribution(g).ravel()
    sigma = float(np.sqrt(np.sum(g_err ** 2)))
    sigma = sigma if sigma > 0 else 1e-6        # the exact free point carries no error
    eps = _band(L, t, tp)
    n_sigma = run.Ne / (2.0 * L * L)
    # mu starts at the free Fermi level, Delta at a tenth of the bandwidth
    mu0 = float(np.sort(eps)[run.Ne // 2 - 1])

    def fit(model):
        if model == "bcs":
            f = lambda p: (bcs_vk2(eps, p[0], p[1]) - nk) / sigma
            p0, lo, hi = [0.5, mu0], [0.0, -30.0], [30.0, 30.0]
            names = ("Delta", "mu")
        else:
            f = lambda p: (p[2] * bcs_vk2(eps, p[0], p[1]) + (1 - p[2]) * n_sigma - nk) / sigma
            p0, lo, hi = [0.5, mu0, 0.9], [0.0, -30.0, 0.0], [30.0, 30.0, 1.0]
            names = ("Delta", "mu", "Z")
        best = None
        # two starts: the step can be fitted from either side of a shell gap
        for d0 in (0.05, 0.5, 2.0):
            p0[0] = d0
            r = least_squares(f, p0, bounds=(lo, hi), x_scale="jac")
            if best is None or r.cost < best.cost:
                best = r
        dof = max(nk.size - len(p0), 1)
        chi2 = 2.0 * best.cost / dof
        try:
            cov = np.linalg.inv(best.jac.T @ best.jac) * max(chi2, 1.0)
            err = np.sqrt(np.clip(np.diag(cov), 0.0, None))
        except np.linalg.LinAlgError:
            err = np.full(len(p0), np.nan)
        # a parameter pinned on its bound has no curvature to read an error from (U = 0:
        # Delta = 0 and a step that does not move under it)
        err = np.where((best.x <= np.array(lo) + 1e-6) | (best.x >= np.array(hi) - 1e-6),
                       np.nan, err)
        out = {k: float(v) for k, v in zip(names, best.x)}
        out.update({k + "_err": float(e) for k, e in zip(names, err)})
        out["chi2"] = float(chi2)
        return out

    return {"bcs": fit("bcs"), "bcs_z": fit("bcs_z"), "eps": eps, "nk": nk,
            "nk_err": sigma, "n_sigma": n_sigma}


# --------------------------------------------------------------------------- #
#  the table                                                                  #
# --------------------------------------------------------------------------- #
def estimates(manifest, results, states, mode="connected", free_exact=False):
    """one row per system of a U sweep, sorted by |U|: every estimate of Delta."""
    import plot_nqs
    if free_exact:
        plot_nqs.EXACT_FREE = True
    rows = []
    for s in sorted(manifest["systems"], key=lambda s: abs(s["U"])):
        run = Run(s["stem"], results, states)
        n = run.Ne / run.L ** 2
        row = {"U": abs(s["U"]), "L": run.L, "Ne": run.Ne, "stem": s["stem"]}
        og = onsite_gap(run, mode)
        if og is not None:
            row.update(onsite=og[0], onsite_err=og[1], onsite_phi=og[2])
        nk = fit_nk(run)
        if nk is not None:
            row["nk"] = nk
        row["mf"], row["mf_mu"] = bcs_mean_field(n, s["U"], run.t, run.tp)
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--states", type=Path, default=HERE / "states")
    p.add_argument("--results", type=Path, default=HERE / "results")
    p.add_argument("--run", default="fNQS_U_*", metavar="PATTERN")
    p.add_argument("--pair", choices=("connected", "raw"), default="connected")
    p.add_argument("--free_exact", action="store_true",
                   help="read the U = 0 point from Wick's theorem, as figures_U.sh does")
    args = p.parse_args()
    for path in sorted(args.states.glob(f"{args.run}/foundation.json")):
        manifest = json.loads(path.read_text())
        if manifest.get("mode") != "U":
            continue
        print(f"\n{path.parent.name}")
        print(f"  {'|U|':>4}  {'Delta_MF':>9}  {'|U|sqrt(P0)':>14}  "
              f"{'BCS n(k)':>14} {'chi2':>6}  {'BCS+Z n(k)':>14} {'Z':>5} {'chi2':>6}"
              f"   T_pair = Delta/{BCS_RATIO:.3f}")
        for r in estimates(manifest, args.results, args.states, args.pair, args.free_exact):
            fmt = lambda v, e: ("      --      " if v is None or not np.isfinite(v)
                                else f"{v:6.3f}+-{e:5.3f}")
            on = fmt(r.get("onsite"), r.get("onsite_err"))
            if "nk" in r:
                b, z = r["nk"]["bcs"], r["nk"]["bcs_z"]
                nk = (f"{fmt(b['Delta'], b['Delta_err'])} {b['chi2']:6.2f}  "
                      f"{fmt(z['Delta'], z['Delta_err'])} {z['Z']:5.2f} {z['chi2']:6.2f}")
            else:
                nk = "no full one-body map"
            print(f"  {r['U']:4.1f}  {r['mf']:9.4f}  {on:>14}  {nk}")


if __name__ == "__main__":
    main()
