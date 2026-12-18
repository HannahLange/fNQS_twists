"""Exact diagonalization of the fNQS Hamiltonian, for lattices small enough to afford it.

``tachys.lattice.exact_diag`` builds the sparse matrix of any tachys operator in a
basis you hand it, so the Hamiltonian diagonalized here is *the very operator the
foundation model is trained on* -- ``hamiltonian.hubbard_square_pbc``, the
single-system version of what ``combine_systems`` stitches together.  Nothing is
re-derived, so a discrepancy against the network is variational error and not a
difference of convention.

That the convention is in fact the project's own is checked against the ED result
the repo already stores, computed by ``ED/exact_diagonalization.py`` from a
completely separate Hamiltonian build:

    ED/results/L2x2_pbc-pbc_N1-1_t1.0_U8.0_Vd-1.0.json   E = -7.148468499274307

which this module reproduces to ~4e-15 (see ``check_reference``).

The SBP ansatz has N_up = N_dn = Ne/2, so the sector to compare it against is
S^z = 0.  ``ground_state`` returns both that and the unrestricted minimum, since a
global ground state in another sector is something the comparison has to say out
loud rather than hide.
"""
import numpy as np
import jax.numpy as jnp
import scipy.sparse.linalg

from tachys.lattice.exact_diag import build_sparse_hamiltonian, fermions_hilbert_space
from tachys.lattice.fermions.fermion_state import FermionState
from tachys.lattice.lattice_database import square

from hamiltonian import System, hubbard_square_pbc, hubbard_square_twisted, lattice_dims

#: the stored repo ED value this module is checked against
REFERENCE = {"L": 2, "Ne": 2, "U": 8.0, "t": 1.0, "Vd": -1.0, "E": -7.148468499274307,
             "source": "ED/results/L2x2_pbc-pbc_N1-1_t1.0_U8.0_Vd-1.0.json"}


def pack(state):
    """Occupation bits -> one integer per configuration, for any leading batch shape.

    ``build_sparse_hamiltonian`` calls this both on the basis itself, (dim, 2 Ns),
    and on the connected states of every off-diagonal term, (n_terms, dim, 2 Ns),
    so the reduction has to be over the last axis only.
    """
    occ = np.asarray(getattr(state, "occupations", state), dtype=np.int64)
    return (occ * (1 << np.arange(occ.shape[-1], dtype=np.int64))).sum(-1)


def basis(L, Ne, sz0=True):
    """Every configuration of Ne electrons on an L x L (or ``L = (Lx, Ly)``) lattice, (dim, 2 Ns).

    ``sz0`` keeps only N_up = N_dn = Ne/2, the sector the SBP ansatz spans.
    """
    Lx, Ly = lattice_dims(L)
    Ns = Lx * Ly
    states = fermions_hilbert_space(Ns, Ne)
    if sz0:
        states = states[states[:, :Ns].sum(1) == Ne // 2]
    return states


def sparse_matrix(L, Ne, operator, sz0=True):
    """Any tachys operator on the (S^z = 0) Ne-electron space of the lattice, as a sparse matrix."""
    states = basis(L, Ne, sz0=sz0)
    full = FermionState(occupations=jnp.asarray(states), lattice=square(shape=lattice_dims(L)),
                        Ne=Ne)
    matrix, _ = build_sparse_hamiltonian(full, operator, pack)
    return matrix


def spectrum(L, Ne, system, k=1, sz0=True, twist=None):
    """The lowest ``k`` eigenvalues of ``system``'s Hamiltonian, ascending.

    ``twist`` (a ``twist.Twist`` over ``system``) diagonalizes the twisted operator
    ``hubbard_square_twisted`` instead of the PBC one."""
    op = hubbard_square_pbc(L, system) if twist is None else hubbard_square_twisted(L, twist)
    matrix = sparse_matrix(L, Ne, op, sz0=sz0)
    dim = matrix.shape[0]
    if k >= dim:                                  # eigsh needs k < dim; just densify
        return np.sort(np.linalg.eigvalsh(matrix.toarray()))[:k], dim
    return np.sort(scipy.sparse.linalg.eigsh(matrix, k=k, which="SA")[0]), dim


def ground_state(L, Ne, system, gap=True):
    """``system``'s exact ground state energy, in the S^z = 0 sector and overall.

    Returns a dict with ``E`` (the S^z = 0 ground state, what the ansatz is
    compared against), ``E_all_sz``, ``gap`` (to the first excited state within
    S^z = 0, or None) and the two sector dimensions.
    """
    k = 2 if gap else 1
    sz0, dim_sz0 = spectrum(L, Ne, system, k=k, sz0=True)
    allsz, dim_all = spectrum(L, Ne, system, k=1, sz0=False)
    return {"E": float(sz0[0]),
            "E_all_sz": float(allsz[0]),
            "gap": float(sz0[1] - sz0[0]) if gap and len(sz0) > 1 else None,
            "dim_sz0": int(dim_sz0), "dim_all_sz": int(dim_all)}


def check_reference(atol=1e-10):
    """Reproduce the repo's stored ED value; returns (ok, computed, reference)."""
    r = REFERENCE
    system = System(U=r["U"], t=r["t"], tprime=0.0, tn=0.0, V=0.0, Vd=r["Vd"])
    computed = ground_state(r["L"], r["Ne"], system, gap=False)["E"]
    return abs(computed - r["E"]) < atol, computed, r["E"]


if __name__ == "__main__":
    ok, computed, reference = check_reference()
    print(f"tachys ED of the fNQS Hamiltonian : {computed:.12f}")
    print(f"{REFERENCE['source']:33s} : {reference:.12f}")
    print(f"difference                        : {computed - reference:+.2e}   "
          f"{'OK' if ok else 'MISMATCH'}")
