#!/usr/bin/env python
"""The flux machinery against exact diagonalization, on a 1D ring of L = 8.

What is being checked, and why a 1D ring: the stiffness is read off an 8x8 torus,
where the interacting ground state cannot be had exactly, so the machinery is
tested where it can be -- a ring small enough to diagonalize and large enough to
have a real shell structure.  Three independent things are checked:

  1. the gauge.  At U = 0 the ED energy must equal the free-fermion sum
     ``sum_occ -2t cos(k + theta/L)``, which fixes the Peierls convention
     ``phi = theta / L`` per bond.
  2. Hellmann-Feynman.  ``<dH/dtheta>``, measured with the same current operator
     the production runs use, must equal ``dE/dtheta`` of the exact ground state.
     This is what `observables_twist.calculate_current` reports and what
     `stiffness.py` fits, so it is the step the whole stiffness rests on.
  3. the fit.  `stiffness.fit_current`, handed exact E(theta) and <J> on the grid
     `job_stiffness.sh` actually uses (7 twists over +-0.1 pi), must return the
     exact curvature.

The fourth panel is the failure the first three do not show.  Hellmann-Feynman
says nothing about a *degenerate* ground state, and a 1D ring at N_sigma even is
exactly that: the shells of an L = 8 ring close at N_sigma = 1, 3, 5, 7 and are
open at 2, 4, 6, so half filling (Ne = 8) is open.  There E(theta) has its
*maximum* at theta = 0 -- the ring prefers a twist -- the curvature is large and
negative, and <J> at theta = 0 is whatever vector the solver happened to return
out of the degenerate manifold.  The fitted intercept j0 is what catches it, which
is the diagnostic `fit_current` documents.

The production filling is a closed shell -- 8x8 at N_sigma = 25 fills a 4-fold
level completely -- so the first three panels are the relevant ones and the fourth
is there to show what a run that was *not* a closed shell would look like.

    python benchmark_flux.py              # figure + the printed table
    python benchmark_flux.py --no-png     # for summary_pdf
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import jax.numpy as jnp
import scipy.sparse.linalg

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from tachys.lattice.exact_diag import build_sparse_hamiltonian, fermions_hilbert_space
from tachys.lattice.fermions.fermion_state import FermionState
from tachys.lattice.lattice_database import square

from hamiltonian import System, _hop, _density_hop, onsite_U, bond_density_density
from exact import pack
from stiffness import fit_current
from plotstyle import GRID, INK, INK_MUTED, MARKERS, SURFACE, cat_colors, legend, style

PI = np.pi

#: the cases drawn, as (Ne, U, shell, note).  Ne = 6 is N_sigma = 3, a closed shell;
#: Ne = 8 is N_sigma = 4, an open one, and also half filling.
CASES = [
    (6, 0.0, "closed", "free"),
    (6, 8.0, "closed", "$U=8$"),
    # open at U = 0 and gapped by the interaction: the Mott insulator, whose stiffness
    # should come back at essentially zero, and which is non-degenerate so the machinery
    # applies to it after all
    (8, 8.0, "gapped", "half filling, $U=8$"),
    (8, 0.0, "OPEN",   "half filling, free"),
]


# --------------------------------------------------------------------------- #
#  the 1D ring, in the production conventions                                 #
# --------------------------------------------------------------------------- #
def sparse_of(op, L, Ne):
    states = fermions_hilbert_space(L, Ne)
    states = states[states[:, :L].sum(1) == Ne // 2]          # S^z = 0
    full = FermionState(occupations=jnp.asarray(states),
                        lattice=square(shape=(L, 1)), Ne=Ne)
    return build_sparse_hamiltonian(full, op, pack)[0]


def chain_H(L, theta, s):
    """H(theta) of the ring: phi = theta / L per bond, delta = +1, as `hamiltonian` does."""
    p = np.exp(1j * theta / L)
    H = None
    for i in range(L):
        j = (i + 1) % L
        for term in (onsite_U(s.U, i), _hop(s.t * p, s.t * p, i, j)):
            H = term if H is None else H + term
        if s.tn:
            H = H + _density_hop(s.tn * p, s.tn * p, i, j)
        if s.V:
            H = H + bond_density_density(s.V, i, j)
    return H


def chain_J(L, theta, s):
    """dH/dtheta: ``i (delta/L) * amplitude * e^{i p}``, the `current_operator` rule."""
    p = np.exp(1j * theta / L)
    J = None
    for i in range(L):
        j = (i + 1) % L
        term = _hop(1j * s.t * p / L, 1j * s.t * p / L, i, j)
        J = term if J is None else J + term
        if s.tn:
            J = J + _density_hop(1j * s.tn * p / L, 1j * s.tn * p / L, i, j)
    return J + onsite_U(0.0, 0)          # build_sparse_hamiltonian wants a diagonal


def ground_state(L, Ne, theta, s, gap=False):
    """(E, <J>, gap) of the exact ground state at this twist"""
    M = sparse_of(chain_H(L, theta, s), L, Ne)
    k = 2 if gap else 1
    if k >= M.shape[0]:
        w, v = np.linalg.eigh(M.toarray())
    else:
        w, v = scipy.sparse.linalg.eigsh(M, k=k, which="SA")
        o = np.argsort(w)
        w, v = w[o], v[:, o]
    psi = v[:, 0]
    cur = float(np.real(np.conj(psi) @ (sparse_of(chain_J(L, theta, s), L, Ne) @ psi)))
    return float(w[0]), cur, (float(w[1] - w[0]) if gap and w.size > 1 else np.nan)


def free_energy(L, Ne, theta):
    """U = 0 reference: the filled levels of eps(k) = -2t cos(k + theta/L)"""
    k = 2 * np.pi * np.arange(L) / L
    return 2.0 * np.sort(-2 * np.cos(k + theta / L))[: Ne // 2].sum()


def curvature(L, Ne, s, h=1e-3):
    """the exact d2E/dtheta2 at theta = 0, by a 5-point stencil"""
    p = [ground_state(L, Ne, m * h, s)[0] for m in (-2, -1, 0, 1, 2)]
    return (-p[0] + 16 * p[1] - 30 * p[2] + 16 * p[3] - p[4]) / (12 * h * h)


# --------------------------------------------------------------------------- #
def collect(L, n_side, flux_max, fine):
    """every number the figure needs, per case"""
    out = []
    for Ne, U, shell, note in CASES:
        s = System(U=U, t=1.0, tprime=0.0, tn=0.0, V=0.0, Vd=0.0)
        # the production grid: what job_stiffness.sh runs, in units of pi
        grid = [j * flux_max / n_side for j in range(-n_side, n_side + 1)]
        E, J, gaps, slope = [], [], [], []
        for th in grid:
            e, c, g = ground_state(L, Ne, th * PI, s, gap=True)
            E.append(e), J.append(c), gaps.append(g)
            # dE/dtheta by a central difference tight enough that its own truncation
            # error (~h^2 = 1e-8) is well below the agreement being tested
            h = 1e-4
            slope.append((ground_state(L, Ne, th * PI + h, s)[0]
                          - ground_state(L, Ne, th * PI - h, s)[0]) / (2 * h))
        # a finer curve, for the E(theta) panel only
        fine_th = np.linspace(-flux_max, flux_max, fine)
        fine_E = np.array([ground_state(L, Ne, th * PI, s)[0] for th in fine_th])
        exact = curvature(L, Ne, s)
        f = fit_current(grid, J, np.full(len(J), 1e-12), cubic=True)
        x = PI * np.array(grid)
        c_e = np.linalg.lstsq(np.stack([x ** 0, x, x ** 2, x ** 4], 1), np.array(E),
                              rcond=None)[0]
        free_err = (abs(E[-1] - free_energy(L, Ne, grid[-1] * PI)) if U == 0 else np.nan)
        out.append(dict(Ne=Ne, U=U, shell=shell, note=note, grid=np.array(grid),
                        E=np.array(E), J=np.array(J), gap=np.array(gaps),
                        slope=np.array(slope),
                        fine_th=fine_th, fine_E=fine_E, exact=exact,
                        fit=f["d2E"], fit_j0=f["j0"], energy_fit=2 * c_e[2],
                        free_err=free_err))
    return out


def draw(data, L, flux_max):
    fig = plt.figure(figsize=(14.4, 7.4), layout="constrained", facecolor=SURFACE)
    gs = fig.add_gridspec(2, 2)
    colours = cat_colors(len(data))

    # (a) E(theta) - E(0): quadratic for a closed shell, a maximum for an open one
    ax = fig.add_subplot(gs[0, 0])
    for k, d in enumerate(data):
        dE = d["fine_E"] - d["fine_E"][len(d["fine_th"]) // 2]
        scale = np.abs(dE).max() or 1.0
        # each curve on its own scale: the open shell's response is 20x the others, and
        # this panel is about the *shape* -- a minimum at theta = 0 or a maximum.  The
        # sizes are panel (c)'s business, and each is printed in the legend
        ax.plot(d["fine_th"], dE / scale, color=colours[k], lw=1.8,
                ls="-" if d["shell"] != "OPEN" else (0, (4, 2)),
                label=f"$N_e={d['Ne']}$, {d['note']} [{d['shell']}]"
                      rf"   $\Delta E_{{\rm max}}={scale:.1e}\,t$")
    ax.axhline(0, color=GRID, lw=1.2)
    ax.set_xlabel(r"$\theta\ [\pi]$")
    ax.set_ylabel(r"$[E(\theta) - E(0)]\ /\ \max|E(\theta) - E(0)|$")
    ax.set_title(r"(a) the twist response, each on its own scale: a minimum at "
                 r"$\theta=0$ at a closed shell, a maximum at an open one",
                 fontsize=9, color=INK, pad=6)
    style(ax), legend(ax, loc="center left")

    # (b) Hellmann-Feynman: <dH/dtheta> against the slope of the exact E(theta)
    ax = fig.add_subplot(gs[0, 1])
    for k, d in enumerate(data):
        resid = np.abs(d["J"] - d["slope"])
        ax.plot(d["grid"], np.maximum(resid, 1e-18), color=colours[k], lw=1.6,
                marker=MARKERS[k % len(MARKERS)], ms=7, mew=1.2,
                label=f"$N_e={d['Ne']}$, {d['note']}")
    ax.set_yscale("log")
    ax.axhspan(1e-18, 1e-8, color=GRID, alpha=0.35, lw=0)
    ax.set_xlabel(r"$\theta\ [\pi]$")
    ax.set_ylabel(r"$|\langle dH/d\theta\rangle - dE/d\theta|$  $[t]$")
    ax.set_title(r"(b) Hellmann-Feynman, as its residual: the measured current against "
                 r"$dE/d\theta$ of the exact $E(\theta)$" + "\n"
                 + r"grey $=$ below the finite-difference truncation.  The open shell's "
                   r"spike at $\theta=0$ is degenerate, so its size is whatever vector "
                   "the solver returned;\nthat it is there at all is the point",
                 fontsize=9, color=INK, pad=6)
    style(ax), legend(ax, loc="lower left")

    # (c) how well the production fitter recovers the exact curvature
    ax = fig.add_subplot(gs[1, 0])
    idx = np.arange(len(data))
    rel = lambda got, want: abs(got - want) / max(abs(want), 1e-30)
    ax.bar(idx - 0.19, [rel(d["fit"], d["exact"]) for d in data], 0.36,
           color=colours[0], label=r"$\mathtt{fit\_current}$ (the production route)")
    ax.bar(idx + 0.19, [rel(d["energy_fit"], d["exact"]) for d in data], 0.36,
           color=colours[1], label=r"curvature of $E(\theta)$")
    ax.set_yscale("log")
    ax.set_xticks(idx)
    ax.set_xticklabels([f"$N_e={d['Ne']}$\n{d['note']}\n[{d['shell']}]" for d in data],
                       fontsize=7.5)
    ax.set_ylabel(r"$|{\rm fit} - {\rm exact}|\,/\,|{\rm exact}|$")
    ax.set_title(r"(c) the fitted $d^2E/d\theta^2$ against the exact one, on the grid "
                 f"$job\\_stiffness.sh$ uses ({len(data[0]['grid'])} twists over "
                 rf"$\pm{flux_max:g}\pi$)", fontsize=9, color=INK, pad=6)
    style(ax), legend(ax, loc="upper left")

    # (d) the diagnostic that catches the open shell: the gap, and the fitted intercept
    ax = fig.add_subplot(gs[1, 1])
    for k, d in enumerate(data):
        ax.plot(d["grid"], np.maximum(d["gap"], 1e-16), color=colours[k], lw=1.8,
                marker=MARKERS[k % len(MARKERS)], ms=6,
                label=f"$N_e={d['Ne']}$, {d['note']}:  "
                      rf"$j_0={d['fit_j0']:+.1e}$")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\theta\ [\pi]$"), ax.set_ylabel(r"gap to the first excited state  $[t]$")
    ax.set_title(r"(d) why (c) fails at the open shell: the state is degenerate at "
                 r"$\theta=0$, and the fitted $j_0$ says so",
                 fontsize=9, color=INK, pad=6)
    style(ax), legend(ax, loc="lower right")

    free = [d for d in data if np.isfinite(d["free_err"])]
    fig.suptitle(
        f"the flux machinery against exact diagonalization  |  1D ring, $L={L}$, "
        r"$S^z=0$, the production $\mathtt{hamiltonian}$ and $\mathtt{stiffness}$ code"
        + (("  |  gauge check: $|E_{\\rm ED} - E_{\\rm free}|$ at $U=0$ is at most "
            f"{max(d['free_err'] for d in free):.0e}") if free else "")
        + r"  |  shells of an $L=8$ ring close at $N_\sigma$ odd, so $N_e=8$ is open; "
          r"the production $8\times8$ at $N_\sigma=25$ is closed"
,
        fontsize=9, color=INK_MUTED, y=1.02)
    return fig


def build_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--L", type=int, default=8, help="ring length (default: 8)")
    p.add_argument("--n_twist", type=int, default=3,
                   help="twists per side, as job_stiffness.sh (default: 3, so 7)")
    p.add_argument("--flux_max", type=float, default=0.1,
                   help="half the twist window, in units of pi (default: 0.1)")
    p.add_argument("--fine", type=int, default=41,
                   help="points on the drawn E(theta) curve (default: 41)")
    p.add_argument("--outdir", type=Path, default=HERE / "figures")
    p.add_argument("--dpi", type=int, default=160)
    p.add_argument("--png", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--keep_open", action="store_true")
    return p


def main(args):
    data = collect(args.L, args.n_twist, args.flux_max, args.fine)
    print(f"1D ring L={args.L}, {2 * args.n_twist + 1} twists over "
          f"+-{args.flux_max:g} pi\n")
    print(f"  {'case':28} {'shell':7} {'exact d2E':>12} {'fit_current':>12} "
          f"{'rel err':>10} {'j0':>11} {'gap(0)':>10}")
    for d in data:
        print(f"  Ne={d['Ne']}, U={d['U']:<4g} {d['note']:<16} {d['shell']:7} "
              f"{d['exact']:>12.6f} {d['fit']:>12.6f} "
              f"{abs(d['fit'] - d['exact']) / max(abs(d['exact']), 1e-30):>10.1e} "
              f"{d['fit_j0']:>+11.1e} {d['gap'][len(d['gap']) // 2]:>10.1e}")
    for d in data:
        if np.isfinite(d["free_err"]):
            print(f"  gauge, Ne={d['Ne']}: |E_ED - E_free| at the edge twist = "
                  f"{d['free_err']:.1e}")

    fig = draw(data, args.L, args.flux_max)
    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / "benchmark_flux.png"
    if args.png:
        fig.savefig(out, dpi=args.dpi, facecolor=SURFACE, bbox_inches="tight")
    if not args.keep_open:
        plt.close(fig)
    print("\nflux benchmark:", out if args.png else "(PDF page only)")
    return fig


if __name__ == "__main__":
    main(build_args().parse_args())
