"""Is the spin-APBC pair measurement gauge covariant?  An exact check of
``observables.pair_dressing``, the Peierls phases ``calculate_paircorrs`` multiplies in
under ``--spin_apbc`` (2026-12-21).

The spin APBC (theta_up = (pi, pi), theta_dn = (-pi, -pi), uniform gauge) and the
charge APBC (theta_up = theta_dn = (pi, pi)) are the same physics: they differ by the
single-valued gauge transformation c_{r,dn} -> e^{i (2 pi / L) . r} c_{r,dn}.  A raw
correlator that moves a down electron sees that transformation, so the raw pair
correlations of the two ground states differ; the dressed ones must not.  A wrong sign
or a wrong displacement in the dressing gives two different answers, so agreement to
machine precision is the test, and the size of the raw disagreement says how much the
dressing matters.

Everything is exact (no sampling): the ground state by ED of
``hamiltonian.hubbard_square_twisted``, and every expectation value from the very
operator functions, bond tables, channel weights and dressing that
``observables.calculate_paircorrs`` uses, contracted the same way.  The matrix elements
come from the operators' own ``(connected state, mask, matrix element)`` output, the
row convention of the local estimator, so ED sees exactly what the measurement sees.

Checked per channel (s, d, p_x, p_y) and slot (pair, up, down, connected), at every
displacement:
  1  dressed spin APBC == dressed charge APBC            (the gauge covariance)
  2  the dressed values are real                         (time reversal)
  3  how far apart the RAW values of the two gauges are  (what the dressing fixes)
and, as a regression on the untwisted path, that bond_phase = ((0, 0), (0, 0)) changes
nothing (all phases exactly 1).

    python check_spin_apbc_pair.py               # 3x4, Ne = 6, U = -4
    python check_spin_apbc_pair.py --Lx 4 --Ly 2 --U -2
    python check_spin_apbc_pair.py --save gs.npz # also keep the dressed values for B
"""
import argparse
import time

import numpy as np
import jax
import jax.numpy as jnp
import scipy.sparse.linalg as sla

jax.config.update("jax_enable_x64", True)

from tachys.lattice.fermions.fermion_state import FermionState
from tachys.lattice.lattice_database import square

import exact
import observables as ob
from hamiltonian import System, hubbard_square_twisted
from twist import Twist


def ground_state(L, Ne, twist):
    """(psi in exact.basis order, E0, gap) of the twisted Hamiltonian, S^z = 0"""
    states = exact.basis(L, Ne, sz0=True)
    H = exact.sparse_matrix(L, Ne, hubbard_square_twisted(L, twist))
    E, V = sla.eigsh(H, k=2, which="SA")
    order = np.argsort(E)
    # eigsh's vector is in sorted-pack order; put it back in basis-row order
    packed = exact.pack(states)
    psi = V[:, order[0]][np.searchsorted(np.sort(packed), packed)]
    return states, psi, E[order[0]], E[order[1]] - E[order[0]]


def expectations(op, full, packed, psi):
    """<psi| term_k |psi> for every term k of a vectorized operator, (n_terms,)

    The operator's own output on every basis row x: the connected state x', its mask
    and <x|O|x'>, so <psi|O|psi> = sum_x psi(x)* <x|O|x'> psi(x') -- the local-estimator
    convention, O_L(x) = sum_x' <x|O|x'> psi(x') / psi(x)."""
    res = op(full)
    cols_p = exact.pack(res.connected_states)               # (n_terms, dim)
    order = np.argsort(packed)
    where = np.clip(np.searchsorted(packed[order], cols_p), 0, len(packed) - 1)
    col = order[where]
    vals = np.asarray(res.mask * res.matrix_element)
    vals = np.where(packed[col] == cols_p, vals, 0.0)       # masked / not in the sector
    return np.einsum("x,kx,kx->k", np.conj(psi), vals, psi[col])


def raw_blocks(L, Ne, twist):
    """{(dx, dy): (up, pair[16], down[16])} -- the exact expectation of every term group
    calculate_paircorrs evaluates, raw (undressed), plus (E0, gap).  The operators are
    evaluated one (d1, d2) block at a time: packing every connected state of all 16 N
    terms at once is gigabytes on a 10^5-state basis."""
    L1, L2 = L
    states, psi, E0, gap = ground_state(L, Ne, twist)
    full = FermionState(occupations=jnp.asarray(states), lattice=square(shape=L), Ne=Ne)
    packed = exact.pack(states)
    N = L1 * L2
    cx, cy = ob._grid(full.lattice, L1, L2)
    site_at = {(int(x), int(y)): s for s, (x, y) in enumerate(zip(cx, cy))}
    nb = len(ob._BOND_STEPS)
    neighbors = np.empty((nb, N), dtype=np.int64)
    for d, (dx, dy) in enumerate(ob._BOND_STEPS):
        for s, (x, y) in enumerate(zip(cx, cy)):
            neighbors[d, s] = site_at[((x + dx) % L1, (y + dy) % L2)]
    d1, d2 = np.meshgrid(np.arange(nb), np.arange(nb), indexing="ij")
    d1, d2 = d1.ravel(), d2.ravel()            # group g = (d1[g], d2[g]), d1 outer
    origins = np.arange(N)
    c = jnp.full(N, 1.0 / N)

    blocks = {}
    for dx in range(L1):
        for dy in range(L2):
            targets = np.array([site_at[((x + dx) % L1, (y + dy) % L2)]
                                for x, y in zip(cx, cy)])
            up = expectations(ob._pair_up_operator(jnp.asarray(targets),
                                                   jnp.asarray(origins), c),
                              full, packed, psi).sum()
            pair_g, down_g = np.zeros(nb * nb, complex), np.zeros(nb * nb, complex)
            for g in range(nb * nb):
                a, b = neighbors[d1[g], origins], neighbors[d2[g], targets]
                pair_g[g] = expectations(ob._pair_pair_operator(
                    jnp.asarray(b), jnp.asarray(targets), jnp.asarray(origins),
                    jnp.asarray(a), c), full, packed, psi).sum()
                down_g[g] = expectations(ob._pair_down_operator(
                    jnp.asarray(b), jnp.asarray(a), c), full, packed, psi).sum()
            blocks[dx, dy] = (up, pair_g, down_g)
    return blocks, E0, gap


def contract(blocks, L, bond_phase):
    """{channel: (L1, L2, 4) complex}: calculate_paircorrs' four slots from the raw
    blocks, dressed with `bond_phase` (None: raw), contracted with its own weights"""
    L1, L2 = L
    nb = len(ob._BOND_STEPS)
    out = {name: np.zeros((L1, L2, 4), dtype=complex) for name in ob.PAIR_CHANNELS}
    for (dx, dy), (up, pair_g, down_g) in blocks.items():
        if bond_phase is not None:
            up_ph, down_ph, pair_ph = ob.pair_dressing(L1, L2, dx, dy, bond_phase)
            up, down_g, pair_g = up * up_ph, down_g * down_ph, pair_g * pair_ph
        for name, f in ob.PAIR_CHANNELS.items():
            w = np.outer(f, f).ravel() / nb ** 2
            P, D = w @ pair_g, w @ down_g
            out[name][dx, dy] = P, up, D, P - up * D
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--Lx", type=int, default=3)
    p.add_argument("--Ly", type=int, default=4)
    p.add_argument("--Ne", type=int, default=6)
    p.add_argument("--U", type=float, default=-4.0)
    p.add_argument("--save", default=None, help="write the dressed spin-APBC tables here")
    args = p.parse_args()
    L = (args.Lx, args.Ly)
    s = System(U=args.U, t=1.0, tprime=0.0, tn=0.0, V=0.0, Vd=0.0)
    gauges = {"spin APBC": Twist(system=s, theta_sx=1.0, theta_sy=1.0),
              "charge APBC": Twist(system=s, theta_x=1.0, theta_y=1.0)}

    tables = {}
    for name, tw in gauges.items():
        t0 = time.time()
        phase = (tw.flux_of(L, +1), tw.flux_of(L, -1))
        blocks, E0, gap = raw_blocks(L, args.Ne, tw)
        tables[name] = (contract(blocks, L, phase), contract(blocks, L, None))
        print(f"{name:12s}: E0 = {E0:.10f}, gap = {gap:.4f}, phases up {phase[0]}, "
              f"dn {phase[1]}  ({time.time() - t0:.0f} s)")

    (ds, rs), (dc, rc) = tables["spin APBC"], tables["charge APBC"]
    slots = ("pair", "up", "down", "connected")
    print(f"\n{args.Lx}x{args.Ly}, Ne = {args.Ne}, U = {args.U}: max over displacements")
    print(f"{'channel':8s} {'slot':10s} {'|dressed spin - charge|':>24s} "
          f"{'max |Im dressed|':>18s} {'|raw spin - charge|':>20s} {'max |value|':>12s}")
    worst_cov, worst_im = 0.0, 0.0
    for ch in ob.PAIR_CHANNELS:
        for k, slot in enumerate(slots):
            cov = np.max(np.abs(ds[ch][..., k] - dc[ch][..., k]))
            im = max(np.max(np.abs(ds[ch][..., k].imag)), np.max(np.abs(dc[ch][..., k].imag)))
            raw = np.max(np.abs(rs[ch][..., k] - rc[ch][..., k]))
            size = np.max(np.abs(ds[ch][..., k]))
            worst_cov, worst_im = max(worst_cov, cov), max(worst_im, im)
            print(f"{ch:8s} {slot:10s} {cov:24.2e} {im:18.2e} {raw:20.2e} {size:12.4f}")
    ok = worst_cov < 1e-10 and worst_im < 1e-10
    print(f"\ngauge covariance: worst {worst_cov:.1e};  reality: worst {worst_im:.1e}   "
          + ("PASS" if ok else "FAIL"))

    # the untwisted path: zero phases must be the identity
    zero = ((0.0, 0.0), (0.0, 0.0))
    ident = all(np.all(np.concatenate([np.atleast_1d(x) for x in
                                       ob.pair_dressing(args.Lx, args.Ly, dx, dy, zero)]) == 1)
                for dx in range(args.Lx) for dy in range(args.Ly))
    print(f"zero bond phase is the identity: {'PASS' if ident else 'FAIL'}")
    if args.save:
        np.savez(args.save, **{f"{ch}": ds[ch].real for ch in ob.PAIR_CHANNELS})
        print(f"-> {args.save}")
    raise SystemExit(0 if ok and ident else 1)


if __name__ == "__main__":
    main()
