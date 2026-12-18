"""Does the spin APBC (theta_up = (pi, pi), theta_dn = (-pi, -pi), uniform gauge) need a
modified pairing kernel?  Four checks; only the committed fNQS_twists code is imported.

  A  free fermions, 8x10 / 12x15 / 16x20 at n = 0.8: the best energy ANY real wavefunction
     can reach, against the exact ground-state energy.  For real psi, <psi|H|psi> only sees
     Re H (Im H is antisymmetric), so the bound is the lowest eigenvalue of Re H -- which is
     the same Hubbard model with every hopping amplitude multiplied by cos(phi . delta) and
     no flux (periodic boundaries).
  B  exact diagonalisation, 3x4 and 4x4, Ne = 8, U = 0 ... -12: the same bound, plus the
     best overlap any real wavefunction can have with the ground state,
     max |<phi_real|psi>|^2 = (1 + |sum_x psi(x)^2|) / 2.
  C  the committed PairingHead with complex=True (W + i W_imag) reproduces the free closed
     shell exactly when its table is set to the free pair function; with complex=False and
     the real part of that table it does not.
  D  the committed foundation_spin_token_sbp(complex=True), random weights: log psi is
     complex and <T_d> = 1 (K = 0) holds configuration by configuration.

usage: python check_spin_apbc_kernel.py [SRC]   (SRC: a checkout of fNQS_twists, default ..)
"""
import itertools, os, sys
import numpy as np
import scipy.sparse as sp, scipy.sparse.linalg as sla

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.abspath(SRC))
TPS = (-0.2, 0.0, 0.2)


# --------------------------------------------------------------------------- A
def free_levels(Lx, Ly, th, tp, real_part=False):
    """single-particle energies of one species, uniform gauge, twist th (radians)."""
    n, m = [a.ravel() for a in np.meshgrid(np.arange(Lx), np.arange(Ly), indexing="ij")]
    kx, ky = 2*np.pi*n/Lx, 2*np.pi*m/Ly
    px, py = th[0]/Lx, th[1]/Ly
    if real_part:      # Re H: amplitude t cos(phi.delta) on every bond, no flux
        e = (-2*(np.cos(px)*np.cos(kx) + np.cos(py)*np.cos(ky))
             - 2*tp*(np.cos(px+py)*np.cos(kx+ky) + np.cos(px-py)*np.cos(kx-ky)))
    else:
        e = (-2*(np.cos(kx-px) + np.cos(ky-py))
             - 2*tp*(np.cos(kx-px+ky-py) + np.cos(kx-px-ky+py)))
    return np.sort(e)

def part_A():
    print("A  free fermions: best real-wavefunction energy vs exact (per site, U = 0)")
    print("   lattice  t'     E0/N        E_real/N    (E_real-E0)/N")
    for Lx, Ly, Ne in ((8, 10, 64), (12, 15, 144), (16, 20, 256)):
        Ns, N = Ne//2, Lx*Ly
        for tp in TPS:
            up = free_levels(Lx, Ly, (np.pi, np.pi), tp)[:Ns].sum()
            dn = free_levels(Lx, Ly, (-np.pi, -np.pi), tp)[:Ns].sum()
            re = 2*free_levels(Lx, Ly, (np.pi, np.pi), tp, real_part=True)[:Ns].sum()
            print(f"   {Lx}x{Ly:<3} {tp:+.1f}  {(up+dn)/N:+.6f}  {re/N:+.6f}  {(re-up-dn)/N:.2e}")


# --------------------------------------------------------------------------- B
class ED:
    """H = H_up (x) 1 + 1 (x) H_dn + U sum n_up n_dn, species sigma twisted by sigma*(pi, pi)."""
    def __init__(self, Lx, Ly, Nup, tp=0.0):
        self.Lx, self.Ly, self.N = Lx, Ly, Lx*Ly
        self.cfgs = [sum(1 << s for s in c) for c in itertools.combinations(range(self.N), Nup)]
        self.idx = {c: i for i, c in enumerate(self.cfgs)}
        self.bonds = [((1, 0), 1.0), ((0, 1), 1.0), ((1, 1), tp), ((1, -1), tp)]
        occ = np.array([[c >> s & 1 for s in range(self.N)] for c in self.cfgs], float)
        self.double = (occ @ occ.T).ravel()
        self.I = sp.identity(len(self.cfgs), format="csr")

    def hop(self, theta):
        Lx, Ly, N = self.Lx, self.Ly, self.N
        phi = np.array(theta)/[Lx, Ly]; rows, cols, vals = [], [], []
        for c in self.cfgs:
            for i in range(N):
                if not c >> i & 1:
                    continue
                x, y = i % Lx, i // Lx
                for d, t in self.bonds:
                    if t == 0:
                        continue
                    for dd, w in ((d, t*np.exp(1j*phi @ d)), ((-d[0], -d[1]), t*np.exp(-1j*phi @ d))):
                        j = ((y+dd[1]) % Ly)*Lx + (x+dd[0]) % Lx       # -w c^dag_j c_i
                        if c >> j & 1:
                            continue
                        lo, hi = min(i, j), max(i, j)
                        sgn = (-1)**bin(c & (((1 << hi)-1) ^ ((1 << (lo+1))-1))).count("1")
                        rows.append(self.idx[c ^ (1 << i) ^ (1 << j)]); cols.append(self.idx[c])
                        vals.append(-w*sgn)
        D = len(self.cfgs)
        return sp.csr_matrix((vals, (rows, cols)), shape=(D, D))

    def H(self, U):
        up, dn = self.hop((np.pi, np.pi)), self.hop((-np.pi, -np.pi))
        return (sp.kron(up, self.I) + sp.kron(self.I, dn) + U*sp.diags(self.double)).tocsr()

def part_B():
    print("\nB  exact diagonalisation, spin APBC, Ne = 8, t' = 0")
    print("   lattice  U      E0           E_real       E_real-E0   gap(E1-E0)  best real overlap^2")
    for Lx, Ly in ((3, 4), (4, 4)):
        ed = ED(Lx, Ly, 4)
        for U in (0.0, -1.0, -2.0, -4.0, -6.0, -8.0, -12.0):
            H = ed.H(U)
            vals, vecs = sla.eigsh(H, k=2, which="SA")
            o = np.argsort(vals); vals, psi = vals[o], vecs[:, o[0]]
            psi = psi/np.linalg.norm(psi)
            ereal = sla.eigsh(H.real.tocsr(), k=1, which="SA")[0][0]
            fid = 0.5*(1 + abs(np.sum(psi*psi)))
            print(f"   {Lx}x{Ly}     {U:+5.1f}  {vals[0]:+.6f}  {ereal:+.6f}  {ereal-vals[0]:9.4f}"
                  f"   {vals[1]-vals[0]:9.4f}   {fid:.4f}", flush=True)


# --------------------------------------------------------------------------- C, D
def one_body(L, theta, tp=0.0):
    N = L*L; H = np.zeros((N, N), complex); phi = np.array(theta)/L
    for y in range(L):
        for x in range(L):
            i = y*L + x
            for (dx, dy), a in (((1, 0), 1.0), ((0, 1), 1.0), ((1, 1), tp), ((-1, 1), tp)):
                if a == 0:
                    continue
                j = ((y+dy) % L)*L + (x+dx) % L; w = a*np.exp(1j*(phi @ [dx, dy]))
                H[j, i] -= w; H[i, j] -= np.conj(w)
    return H

def part_C(rng):
    import jax, jax.numpy as jnp
    from tachys.lattice.lattice_database import square
    from tachys_architectures.geometry import cell_geometry
    from tachys_architectures.output import PairingHead
    print("\nC  committed PairingHead, kernel set to the free pair function (spin APBC, t' = 0)")
    for L, Ne in ((4, 8), (8, 24)):
        N, n, d, M = L*L, Ne//2, 8, 60
        r = np.stack([np.arange(N) % L, np.arange(N)//L], 1)
        Hu, Hd = one_body(L, (np.pi, np.pi)), one_body(L, (-np.pi, -np.pi))
        eu, Pu = np.linalg.eigh(Hu); ed_, Pd = np.linalg.eigh(Hd)
        assert eu[n]-eu[n-1] > 1e-6 and ed_[n]-ed_[n-1] > 1e-6, "not a closed shell"
        # occupied up momenta S (plane waves are the eigenvectors; the shell is closed)
        ks = 2*np.pi*r/L
        ek = np.array([np.real(np.exp(-1j*(r @ k)) @ Hu @ np.exp(1j*(r @ k)))/N for k in ks])
        S = ks[np.argsort(ek)[:n]]
        # F[s, t] = sum_{k in S} e^{ik r_s} e^{-ik r_t}: depends on t - s only
        F = np.exp(1j*(r @ S.T)) @ np.exp(-1j*(S @ r.T))
        lat = square(shape=(L, L)); geo = cell_geometry(lat, jnp.float64)
        table = np.asarray(geo.pair_class)
        Fc = np.zeros(table.max()+1, complex); Fc[table.ravel()] = F.ravel()
        assert np.abs(Fc[table] - F).max() < 1e-10, "F is not a function of the class"
        occ = np.zeros((M, 2*N), np.int32)
        for m in range(M):
            occ[m, rng.choice(N, n, replace=False)] = 1
            occ[m, N + rng.choice(N, n, replace=False)] = 1
        y = jnp.ones((M, 2*N, d))
        exact = []
        for o in occ:
            Ru, Rd = np.flatnonzero(o[:N]), np.flatnonzero(o[N:])
            s1, l1 = np.linalg.slogdet(Pu[Ru][:, :n]); s2, l2 = np.linalg.slogdet(Pd[Rd][:, :n])
            exact.append(l1 + l2 + np.log(s1*s2))
        exact = np.array(exact)
        ok = exact.real > exact.real.max() - 15           # skip near-nodal configurations
        for cplx in (True, False):
            head = PairingHead(d_model=d, Ne=Ne, geometry=geo, complex=cplx)
            p = head.init(jax.random.key(0), y, jnp.asarray(occ))["params"]
            ncl = p["W"].shape[-1]
            W = np.zeros(p["W"].shape); W[:, 0, 0, :] = Fc.real*ncl/d
            q = {**p, "W": jnp.asarray(W), "alpha": jnp.zeros_like(p["alpha"])}
            if cplx:
                Wi = np.zeros(p["W"].shape); Wi[:, 0, 0, :] = Fc.imag*ncl/d
                q["W_imag"] = jnp.asarray(Wi)
            lp = np.asarray(head.apply({"params": q}, y, jnp.asarray(occ))).astype(complex)
            dd = (lp - exact)[ok]; dd = dd - dd[0]
            err = np.abs(dd.real + 1j*np.angle(np.exp(1j*dd.imag))).max()
            print(f"   {L}x{L} Ne={Ne:<3} complex={str(cplx):5}: max |log psi_head - log psi_exact"
                  f" - const| = {err:.1e}   ({ok.sum()} configs)")

def part_D(rng):
    import jax, jax.numpy as jnp
    from tachys.lattice.lattice_database import square
    from tachys.lattice.foundation.foundation_state import FermionFoundationState
    from foundation_sbp import foundation_spin_token_sbp
    from observables import _permutation_signs
    print("\nD  committed foundation_spin_token_sbp(complex=True), random weights, 4x4 Ne=8")
    L, Ne, M = 4, 8, 64; N, n = L*L, Ne//2
    lat = square(shape=(L, L)); table = np.array([[-4.0, 0.0], [-2.0, 0.0]])
    model = foundation_spin_token_sbp(lat, Ne, num_layers=2, d_model=16, num_heads=4,
                                      coupling_table=table, complex=True,
                                      dtype=jnp.float64, param_dtype=jnp.float64)
    occ = np.zeros((M, 2*N), np.int32)
    for m in range(M):
        occ[m, rng.choice(N, n, replace=False)] = 1; occ[m, N + rng.choice(N, n, replace=False)] = 1
    def st(o):
        return FermionFoundationState(occupations=jnp.asarray(o), lattice=lat, Ne=Ne, n_systems=2,
                                      system_couplings=jnp.broadcast_to(jnp.asarray(table[0]), (len(o), 2)),
                                      system_ids=jnp.zeros(len(o), jnp.int32))
    p = model.init(jax.random.key(1), st(occ[:1]))
    p = jax.tree.map(lambda a: a + 0.3*jax.random.normal(jax.random.key(2), a.shape, a.dtype), p)
    lp = np.asarray(model.apply(p, st(occ)))
    print(f"   log psi dtype {lp.dtype}; spread of Im log psi over samples: {np.ptp(lp.imag):.2f}")
    worst = 0.0
    for dx, dy in ((1, 0), (0, 1), (1, 1), (2, 3)):
        x, y = np.arange(N) % L, np.arange(N)//L
        tgt = ((y+dy) % L)*L + (x+dx) % L
        site_map = np.concatenate([tgt, tgt+N]); perm = np.empty(2*N, int); perm[site_map] = np.arange(2*N)
        moved = occ[:, perm]
        sgn = np.asarray(_permutation_signs(jnp.asarray(occ), site_map))
        ratio = sgn*np.exp(np.asarray(model.apply(p, st(moved))) - lp)
        worst = max(worst, np.abs(ratio - 1).max())
    print(f"   max |psi(T_d x) sgn / psi(x) - 1| over 4 translations x {M} configs: {worst:.1e}")


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    part_A()
    part_B()
    import jax
    jax.config.update("jax_enable_x64", True)
    part_C(rng)
    part_D(rng)
