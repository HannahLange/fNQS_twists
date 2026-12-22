"""Observables of a trained fermionic NQS, ported from quantax_FH/observables.py.

Every function draws fresh samples first (like quantax's ``sampler.sweep()``),
reports for each observable its sample mean and the variance
<|O_L|^2> - |<O_L>|^2 of its local estimator (quantax's ``return_var=True``),
saves to ``ext + "results/..."`` with the same file names and array layouts,
and returns the sampled state as well, so the chain can be continued.

Diagonal observables (densities, S^z S^z, hole numbers) are read off the
sampled occupations directly. The spin-flip part 1/2 (S^+_i S^-_j + S^-_i S^+_j)
is built from tachys' fermion operators, which carry the Jordan-Wigner signs,
and its local estimator is evaluated for many site pairs at once. A diagonal
factor D on the left of an operator O has the local estimator D(x) O_L(x), so
n_h(h) S_i.S_j and friends reuse the per-sample S_i.S_j estimators.
"""
import os

import numpy as np
import jax
import jax.numpy as jnp
from jax import shard_map
from jax.sharding import PartitionSpec as P

from tachys.montecarlo import sample
from tachys.parallel import mesh
from tachys.utils import _cast_floating_to
from tachys.lattice.operator.local_estimator import (_offdiagonal_terms, _operator_in_spec,
                                                     compute_expectation)
from tachys.lattice.foundation.operators import combine_systems

# hamiltonian.py imports nothing from here, so this is not a cycle
from hamiltonian import hubbard_square_pbc
from tachys.lattice.fermions.fermion_operators import Cup, Cdn, Cup_dag, Cdn_dag


#: How many pooled sample batches the *diagonal* observables are measured on.  They
#: never evaluate the network, so a batch of them costs only its Monte Carlo sweeps --
#: a rounding error next to the off-diagonal observables, which stay at one batch.
#: Five batches buys sqrt(5) ~ 2.2x on every density error bar for that price.
#:
#: The variance a diagonal observable *stores* is divided by this, because the only
#: thing any reader does with the stored variance is ``plot_nqs.Run.err``, which forms
#: ``sqrt(var / N_mc)`` from the one chain count in the file stem.  Dividing here is
#: what makes that the error of the pooled mean; thirteen call sites across fNQS/ and
#: NQS/ would otherwise each have to learn which observables were pooled, and a missed
#: one is a silently overstated error bar.  So the stored number is the variance that
#: belongs with the stem's N_mc, not the per-sample local-estimator variance -- read it
#: back as ``var * diagonal_repeats`` (the manifest records the count) if you want that.
DIAGONAL_REPEATS = 5


# --------------------------------------------------------------------------- #
#  Helpers                                                                    #
# --------------------------------------------------------------------------- #
def _fresh_samples(state, wf, action, key, nsweeps):
    mc_keys = jax.random.split(key, state.occupations.shape[0])
    state, log_amps, _ = sample(nsweeps, state, action, mc_keys, wf)
    return state, log_amps


def _occupations(state):
    """n_up, n_down, S^z and hole number per site, each of shape (N, N_mc)."""
    N = state.lattice.Ns
    occ = jnp.asarray(state.occupations, dtype=jnp.float64).T
    n_u, n_d = occ[:N], occ[N:]
    return n_u, n_d, 0.5 * (n_u - n_d), (1 - n_u) * (1 - n_d)


def _stats(O):
    """Mean and variance <|O|^2> - |<O>|^2 over the last (sample) axis."""
    mean = jnp.mean(O, axis=-1)
    var = jnp.mean(jnp.abs(O)**2, axis=-1) - jnp.abs(mean)**2
    return np.asarray(jnp.real(mean)), np.asarray(var)


def _pool(batches):
    """Pool (mean, var) pairs measured on equal-sized sample batches into one pair.

    ``_stats`` and ``_diagonal_corr`` both return ``var = <|O|^2> - |<O>|^2``, so
    ``<|O|^2> = var + |mean|^2`` is recoverable per batch; averaging the two moments
    over batches and subtracting the pooled mean again gives exactly what measuring
    the whole pool at once would have given.  Equal batch sizes are what makes the
    plain average the right weight, which is why the repeats below reuse one walker
    set rather than resizing it.
    """
    means = [mean for mean, _ in batches]
    squares = [var + np.abs(mean)**2 for mean, var in batches]
    mean = sum(means) / len(means)
    return mean, sum(squares) / len(squares) - np.abs(mean)**2


def _diagonal_corr(q):
    """Mean and variance of q_i q_j for every site pair, with q shaped (N, N_mc)."""
    N_mc = q.shape[-1]
    corr = q @ q.T / N_mc
    corr_sq = (q**2) @ (q**2).T / N_mc
    return np.asarray(corr), np.asarray(corr_sq - corr**2)


def _grid(lattice, L1, L2):
    """(x, y) cell of every site. site_coords[s] = (i, j, b): i along a2 (y), j along a1 (x)."""
    return lattice.site_coords[:, 1] % L1, lattice.site_coords[:, 0] % L2


def _dist2(lattice, L1, L2):
    """Squared minimum-image distance between all pairs of sites, (N, N) integers."""
    cx, cy = _grid(lattice, L1, L2)
    dx = np.abs(cx[:, None] - cx[None, :])
    dy = np.abs(cy[:, None] - cy[None, :])
    dx = np.minimum(dx, L1 - dx)
    dy = np.minimum(dy, L2 - dy)
    return dx**2 + dy**2


def _save(run, ext, name, filename, arr):
    """``results/<run>/<name>/<name>_<filename>.npy``: one directory per network, and
    under it one per observable, so every file a given fNQS produced sits together.

    ``run`` is the name of the network's directory under ``states/`` -- the one thing a
    file stem does not carry, which is why a V and a Vd sweep used to overwrite each
    other's V = 0 baseline.  An empty ``run`` keeps the old flat
    ``results/<name>_<filename>.npy``, which is what NQS/'s single-system runs write."""
    d = os.path.join(ext + "results", run, name) if run else ext + "results"
    os.makedirs(d, exist_ok=True)
    jnp.save(os.path.join(d, name + "_" + filename + ".npy"), arr)


@jax.jit
def _offdiag_local(operator, wf, state, log_amps):
    """Unsummed local estimator of every term of an off-diagonal operator, (N_terms, N_mc)."""
    wf, state = _cast_floating_to((wf, state), wf.dtype)

    def _body(operator, wf, state, log_amps):
        matrix_element, mask, psi_ratio = _offdiagonal_terms(operator(state), wf, log_amps)
        return matrix_element * mask * psi_ratio

    return shard_map(
        _body,
        mesh=mesh,
        in_specs=(_operator_in_spec(operator), P(), P('i'), P('i')),
        out_specs=P(None, 'i'),
        check_vma=False,
    )(operator, wf, state, log_amps)


def _chunk_indices(term_count, chunk):
    """Term indices padded up to a whole number of chunks, and the 0/1 weight of each slot.

    The padding repeats term 0, so its slots are given weight 0: without that the repeated
    term would be counted once more for every padding slot.  Only bites when ``chunk`` does
    not divide ``term_count`` (for the pair terms that is 16 N, and N = L1 L2, so it is a
    whole number of chunks whenever L is a multiple of 4).
    """
    indices = np.arange(term_count)
    padding = (-term_count) % chunk
    if padding:
        indices = np.concatenate([indices, np.repeat(indices[:1], padding)])
    keep = np.ones(len(indices))
    keep[term_count:] = 0.0
    return indices, keep


def _sum_offdiag_terms(operator_fn, site_arrays, couplings, state, wf, log_amps, chunk):
    """Sum chunked local estimators for one vectorized off-diagonal operator."""
    indices, keep = _chunk_indices(len(couplings), chunk)

    total = jnp.zeros(state.occupations.shape[0], dtype=jnp.complex128)
    for start in range(0, len(indices), chunk):
        take = indices[start:start + chunk]
        sites = [jnp.asarray(values[take]) for values in site_arrays]
        coupling = jnp.asarray(couplings[take] * keep[start:start + chunk])
        operator = operator_fn(*sites, coupling)
        total = total + jnp.sum(_offdiag_local(operator, wf, state, log_amps), axis=0)
    return total


def _group_offdiag_terms(operator_fn, site_arrays, couplings, group_of_term, n_groups,
                         state, wf, log_amps, chunk):
    """``_sum_offdiag_terms`` keeping one partial sum per group instead of one total.

    ``group_of_term[k]`` is the group term k belongs to; the result has shape
    (n_groups, N_mc).  Terms are still evaluated ``chunk`` at a time, so the peak memory
    is that of ``_sum_offdiag_terms`` plus the (n_groups, N_mc) accumulator.
    """
    indices, keep = _chunk_indices(len(couplings), chunk)
    groups = jnp.asarray(group_of_term)

    total = jnp.zeros((n_groups, state.occupations.shape[0]), dtype=jnp.complex128)
    for start in range(0, len(indices), chunk):
        take = indices[start:start + chunk]
        sites = [jnp.asarray(values[take]) for values in site_arrays]
        coupling = jnp.asarray(couplings[take] * keep[start:start + chunk])
        operator = operator_fn(*sites, coupling)
        total = total.at[groups[take]].add(_offdiag_local(operator, wf, state, log_amps))
    return total


#: nearest-neighbour bond steps, the order the form factors below index
_BOND_STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1))        # +x, -x, +y, -y

#: bond form factors f(d) of the pair channels, on _BOND_STEPS.
#:
#: The pair operator Delta_f(r) = 1/4 sum_d f(d) c_up(r) c_dn(r + delta_d) is NOT symmetrized
#: in spin, so the symmetry of f fixes the spin channel: f even under inversion (s, d) picks out
#: the spin singlet, f odd (p) the S_z = 0 spin triplet.  Equal-spin triplet pairing would need
#: c_up c_up operators and is not measured here.
PAIR_CHANNELS = {
    "swave":   np.array([1.0, 1.0, 1.0, 1.0]),          # extended s, A1g
    "dwave":   np.array([-1.0, -1.0, 1.0, 1.0]),        # d_{x2-y2}, B1g
    "pwave_x": np.array([1.0, -1.0, 0.0, 0.0]),         # p_x, Eu
    "pwave_y": np.array([0.0, 0.0, 1.0, -1.0]),         # p_y, Eu
}


def _pair_pair_operator(b, target, origin, a, coupling):
    """Delta^dag(target, b) Delta(origin, a) = c^dag_dn(b) c^dag_up(target) c_up(origin) c_dn(a)."""
    one = jnp.ones_like(coupling)
    return (Cdn_dag(site=b, coupling=coupling) * Cup_dag(site=target, coupling=one)
            * Cup(site=origin, coupling=one) * Cdn(site=a, coupling=one))


def _pair_up_operator(target, origin, coupling):
    """c^dag_up(target) c_up(origin), the up one-body density matrix."""
    return Cup_dag(site=target, coupling=coupling) * Cup(site=origin, coupling=jnp.ones_like(coupling))


def _pair_down_operator(b, a, coupling):
    """c^dag_dn(b) c_dn(a) between the two bond partners."""
    return Cdn_dag(site=b, coupling=coupling) * Cdn(site=a, coupling=jnp.ones_like(coupling))


def pair_dressing(L1, L2, dx, dy, bond_phase):
    """The Peierls phases that make the pair measurement at displacement (dx, dy) gauge
    covariant: ``(up, down[16], pair[16])``, the last two per (d1, d2) bond block in the
    order ``calculate_paircorrs`` groups its terms (d1 outer).

    In a twisted Hamiltonian (``hamiltonian.hubbard_square_twisted``) species s hops
    along delta with amplitude ``t e^{i phi_s . delta}``, so a raw correlator
    ``<c^dag_{i+R,s} c_{i,s}>`` carries ``e^{-i phi_s . R}`` on top of the physical one
    (the one of the gauge in which every bulk bond is real).  Multiplying by
    ``e^{+i phi_s . R}`` removes it.  In the pair blocks the up electron moves by R and
    the down electron by ``R + delta_d2 - delta_d1``, so

        up    e^{i phi_up . R}
        down  e^{i phi_dn . (R + delta_d2 - delta_d1)}
        pair  their product = e^{i (phi_up + phi_dn) . R} e^{i phi_dn . (delta_d2 - delta_d1)}

    and ``connected = pair - up * down`` stays consistent.  Under the spin APBC
    ``phi_dn = -phi_up``: the pair factor no longer depends on R at all, only on the two
    bond directions -- and it is not small (pi/8 per bond at L = 8), so without it an
    extended-s or d correlation is rotated partly into p.

    R is taken in the minimum image (dx > L1 // 2 -> dx - L1; L1/2 itself stays +L1/2).
    The pair factor does not care which image (the R terms cancel when phi_up + phi_dn
    = 0); the separate up and down slots flip sign between the two images of an
    antiperiodic axis, which is the APBC itself and not a choice made here.

    ``bond_phase = (phi_up, phi_dn)``, each ``(phi_x, phi_y)`` in radians per bond:
    ``Twist.flux_of((L1, L2), +1)`` and ``(.., -1)``.
    """
    (ux, uy), (vx, vy) = bond_phase
    Rx = dx - L1 if dx > L1 // 2 else dx
    Ry = dy - L2 if dy > L2 // 2 else dy
    steps = np.asarray(_BOND_STEPS, dtype=float)
    d1, d2 = np.meshgrid(np.arange(len(_BOND_STEPS)), np.arange(len(_BOND_STEPS)),
                         indexing="ij")
    rdn = np.array([Rx, Ry], dtype=float) + steps[d2.ravel()] - steps[d1.ravel()]
    up = np.exp(1j * (ux * Rx + uy * Ry))
    down = np.exp(1j * (vx * rdn[:, 0] + vy * rdn[:, 1]))
    return up, down, up * down


def _spin_flip_local(pairs, state, wf, log_amps, chunk=16, phase=None):
    """Local estimator of 1/2 (S^+_i S^-_j + S^-_i S^+_j) for pairs (i, j), i != j.

    S^+_i = c^dag_{i,up} c_{i,dn}, S^-_i = c^dag_{i,dn} c_{i,up}. Returns shape
    (len(pairs), N_mc). The pairs are evaluated `chunk` at a time, since every
    pair holds N_mc connected configurations in memory.

    ``phase`` (one complex number per pair, or None) dresses the two terms as
    1/2 (phase S^+_i S^-_j + phase* S^-_i S^+_j): the gauge phase a spin flip carries
    under the spin APBC (``spin_flip_dressing``).  None is the old, undressed path.
    """
    pairs = np.asarray(pairs).reshape(-1, 2)
    n = len(pairs)
    if n == 0:      # e.g. a geometry that does not fit on a small lattice
        return jnp.zeros((0, state.occupations.shape[0]), dtype=jnp.complex128)
    # pad to a whole number of chunks, so _offdiag_local compiles only once
    padded = np.concatenate([pairs, np.repeat(pairs[:1], (-n) % chunk, axis=0)])
    one = jnp.ones(chunk)

    out = []
    for k in range(0, len(padded), chunk):
        I, J = jnp.asarray(padded[k:k+chunk, 0]), jnp.asarray(padded[k:k+chunk, 1])
        S_pm = (Cup_dag(site=I, coupling=one) * Cdn(site=I, coupling=one)
                * Cdn_dag(site=J, coupling=one) * Cup(site=J, coupling=one))
        S_mp = (Cdn_dag(site=I, coupling=one) * Cup(site=I, coupling=one)
                * Cup_dag(site=J, coupling=one) * Cdn(site=J, coupling=one))
        if phase is None:
            out.append(0.5 * (_offdiag_local(S_pm, wf, state, log_amps)
                              + _offdiag_local(S_mp, wf, state, log_amps)))
        else:
            ph = jnp.asarray(np.concatenate([phase, np.repeat(phase[:1], (-n) % chunk)])
                             [k:k+chunk])[:, None]
            out.append(0.5 * (ph * _offdiag_local(S_pm, wf, state, log_amps)
                              + jnp.conj(ph) * _offdiag_local(S_mp, wf, state, log_amps)))
    return jnp.concatenate(out, axis=0)[:n]


def spin_flip_dressing(L1, L2, dx, dy, spin_phase):
    """e^{i s (phi_up - phi_dn) . R} for S^+_i S^-_j, R = r_j - r_i = (dx, dy) in the
    minimum image, with ``spin_phase`` = (phi_up - phi_dn) per axis (the bond phases of
    the run's Twist) and s the sign fixed by the ED check (check_spin_flip_dressing.py).
    S^+_i S^-_j moves an up electron j -> i and a down electron i -> j, so a gauge
    transformation of the down spins alone, which is what separates the spin APBC from
    the charge APBC, shows up as a phase linear in R."""
    dx = dx - L1 if dx > L1 // 2 else dx
    dy = dy - L2 if dy > L2 // 2 else dy
    return np.exp(SPIN_FLIP_SIGN * 1j * (spin_phase[0] * dx + spin_phase[1] * dy))


#: the sign s of ``spin_flip_dressing``, fixed against ED (scratch check, 2026-12-21,
#: 3x4 Ne = 8 U = -4): with s = -1 the dressed spin-APBC 1/2 <S^+_i S^-_j + h.c.> equals
#: the charge-APBC one to 1.2e-16 for every pair; with s = +1 they differ by 6.4e-2, and
#: the raw (undressed) ones by 3.2e-2
SPIN_FLIP_SIGN = -1


def _SdotS_local(pairs, sz, state, wf, log_amps, chunk=16):
    """Local estimator of S_i . S_j for pairs (i, j), i != j, shape (len(pairs), N_mc)."""
    pairs = np.asarray(pairs).reshape(-1, 2)
    return (sz[pairs[:, 0]] * sz[pairs[:, 1]]
            + _spin_flip_local(pairs, state, wf, log_amps, chunk=chunk))


# --------------------------------------------------------------------------- #
#  Observables                                                                #
# --------------------------------------------------------------------------- #
#: ``name: (correlated quantity, one-point density channels)`` for every diagonal
#: correlation ``calculate_densitycorrs`` measures, as functions of (n_up, n_down).
_DENSITY_CHANNELS = {
    "nhnh": (lambda u, d: (1 - u) * (1 - d),
             [lambda u, d: (1 - u) * (1 - d), lambda u, d: u, lambda u, d: d]),
    "nn":   (lambda u, d: u + d,     [lambda u, d: u + d]),
    "ndnd": (lambda u, d: u * d,     [lambda u, d: u * d]),
}


def calculate_densitycorrs(L1, L2, state, wf, action, key, filename, ext="", run="", nsweeps=1,
                           repeats=DIAGONAL_REPEATS):
    """Calculate density fields and hole, total-density, and doublon correlations.

    Saves the existing spin-resolved ``density`` and ``nhnh`` outputs, plus ``nn`` and
    ``ndnd``. Each correlation output stores ``[res, res_var]`` on the site-pair grid.
    ``nhnh`` keeps its four channels (hole-hole, hole density, up density, down
    density); ``nn`` and ``ndnd`` store (correlation, corresponding one-point density).
    Density channels are repeated over the second site index; transpose the pair grid
    for the second endpoint when constructing a connected correlation.

    Every estimator here is diagonal in the configuration basis -- it reads the sampled
    occupations and never touches the network -- so samples are the whole cost, and
    ``repeats`` of them are pooled (see ``_pool``) instead of one.  The chain is
    advanced by ``nsweeps`` between repeats, so the batches are as decorrelated from
    each other as successive measurements of a run are, and the error bar falls like
    1/sqrt(repeats).  The off-diagonal observables cannot afford this, which is why
    they are left at one batch and why the density maps are the cleanest thing a run
    produces.

    Returns ((n_up, n_down), {name: (res, res_var)}, state).
    """
    lattice = state.lattice
    N = lattice.Ns
    cx, cy = _grid(lattice, L1, L2)

    repeats = max(int(repeats), 1)
    spin_batches, corr_batches = [], {name: [] for name in _DENSITY_CHANNELS}
    for _ in range(repeats):
        key, sub = jax.random.split(key)
        state, _ = _fresh_samples(state, wf, action, sub, nsweeps)
        n_u, n_d, _, _ = _occupations(state)
        spin_batches.append((_stats(n_u), _stats(n_d)))
        for name, (q_of, density_channels) in _DENSITY_CHANNELS.items():
            corr_batches[name].append(
                [_diagonal_corr(q_of(n_u, n_d))]
                + [_stats(channel(n_u, n_d)) for channel in density_channels])

    # every stored variance is the pooled one over `repeats`, so that the error the
    # readers form as sqrt(var / N_mc) is the error of the pooled mean -- see
    # DIAGONAL_REPEATS for why the scaling lives here and not at the call sites
    def pooled(batches):
        mean, var = _pool(batches)
        return mean, var / repeats

    (mean_u, var_u), (mean_d, var_d) = (pooled([b[s] for b in spin_batches])
                                        for s in (0, 1))
    maps = [jnp.zeros((L1, L2), dtype=jnp.float32).at[cx, cy].set(x.astype(np.float32))
            for x in (mean_u, mean_d, var_u, var_d)]
    res_u, res_d = maps[0], maps[1]
    _save(run, ext, "density", filename, jnp.array(maps))

    correlations = {}
    I, J = (cx[:, None], cy[:, None]), (cx[None, :], cy[None, :])
    for name, batches in corr_batches.items():
        channels = [pooled([b[c] for b in batches]) for c in range(len(batches[0]))]
        # the correlation channel is already on the site-pair grid; the one-point
        # densities are vectors and get repeated over the second site index
        channels = [channels[0]] + [(np.repeat(mean[:, None], N, axis=1),
                                     np.repeat(var[:, None], N, axis=1))
                                    for mean, var in channels[1:]]

        res = np.zeros((L1, L2, L1, L2, len(channels)))
        res_var = np.zeros_like(res)
        for channel, (mean, var) in enumerate(channels):
            res[I[0], I[1], J[0], J[1], channel] = mean
            res_var[I[0], I[1], J[0], J[1], channel] = var
        correlations[name] = (res, res_var)
        _save(run, ext, name, filename, jnp.array([res, res_var]))

    return (res_u, res_d), correlations, state


def cheap_displacements(L1, L2):
    """The displacements a ``cheap`` pair measurement keeps: the two axes and the diagonal.

    ``(d, 0)``, ``(0, d)`` and ``(d, d)`` for every ``d``, on the uncentered 0..L-1
    grid, so under PBC this is both directions of each line -- ``(L-1, 0)`` is the
    -x neighbour and ``(L-1, L-1)`` the -x-y one.  The anti-diagonal is NOT in it;
    it falls in the same distance shells as the main diagonal, so the shells it
    would have contributed to are covered, with fewer members.

    At L = 8 that is 22 displacements of 64.
    """
    out = {(0, 0)}
    out.update((d, 0) for d in range(L1))
    out.update((0, d) for d in range(L2))
    out.update((d, d) for d in range(min(L1, L2)))
    return sorted(out)


def calculate_paircorrs(L1, L2, state, wf, action, key, filename,
                        ext="", run="", nsweeps=1, chunk=16, channels=None, cheap=True,
                        bond_phase=None):
    """Translationally averaged pair-pair correlations in every symmetry channel.

    The pair operator on bond d of site r is Delta(r, d) = c_up(r) c_dn(r + delta_d), and a
    channel with bond form factor f uses Delta_f(r) = 1/4 sum_d f(d) Delta(r, d).  For each
    displacement R the saved quantities are

        pair       1/N sum_r <Delta_f^dag(r + R) Delta_f(r)>
        up         1/N sum_r <c^dag_up(r + R) c_up(r)>
        down       1/16N sum_r sum_{d1,d2} f(d1) f(d2) <c^dag_dn(r+R+delta_d2) c_dn(r+delta_d1)>
        connected  pair - up * down

    f(d1) f(d2) enters only as a weight on the (d1, d2) bond-direction pair, so the local
    estimators - which are what costs - are evaluated once, resolved by (d1, d2), and every
    channel is a different contraction of the same 4x4 block.  Adding a channel is free.

    All channels share the 1/4 per pair operator of ``PAIR_CHANNELS``, i.e. 1/16 on the
    (d1, d2) block, so the d-wave numbers are those this function has always produced.  That
    is a per-bond and not a per-channel normalisation: p_x and p_y are nonzero on two of the
    four bonds, so their amplitudes carry an extra factor sum_d f(d)^2 / 4 = 1/2 relative to
    s and d.  Multiply them by 2 to compare channel strengths directly.

    The connected variance is the pair-pair local-estimator variance; the mean-field
    subtraction is constant across the sampled configurations.

    ``cheap`` (the default) measures only the displacements of
    ``cheap_displacements`` -- the x axis, the y axis and the diagonal, 22 of 64 at
    L = 8 -- and leaves the rest **NaN**.  The cost of this function is the loop over
    displacements, each of which evaluates N x 16 off-diagonal local estimators, so
    that is very nearly a factor 3 off the most expensive group a plain run measures.
    NaN and not zero: a zero would pass silently into the shell averages and pull the
    order parameter down, where a NaN is skipped by ``plot_nqs.shell_profile`` and
    cannot be mistaken for a measurement.  Pass ``cheap=False`` for the full map.
    Slot 1, the one-body g(R) = <c^dag_up(r + R) c_up(r)>, is measured at EVERY
    displacement either way: n(k) needs all of them and it is a few per cent of the cost.

    The shells the radial profile is built from survive this: a shell is a set of
    symmetry-equivalent displacements, and every shell on an axis or a diagonal keeps
    at least one measured member.  Shells made only of general ``(a, b)`` do drop out,
    so a cheap run's Phi averages over fewer shells than a full one's -- comparable
    between cheap runs, and worth redoing at ``cheap=False`` before a number goes in a
    paper.

    ``bond_phase = (phi_up, phi_dn)``: the bond phases of a twisted Hamiltonian (the
    spin APBC).  Every slot is then dressed with the Peierls phase of the electrons it
    moves (``pair_dressing``), so the file holds the gauge-covariant correlations -- the
    ones of the gauge in which the bulk bonds are real -- and not raw numbers that
    carry the gauge.  The dressed means are real up to sampling noise (time reversal);
    the largest imaginary part is printed, and the real part is stored (``_stats``
    keeps the real part, as it always has).  None (the
    default) is the untwisted measurement exactly as before.

    Saves [res, res_var] of shape (2, L1, L2, 4) per channel to
    results/<channel>_pair_<filename>.npy, the d-wave one exactly where it used to go, and
    returns ({channel: res}, {channel: res_var}, state).
    """
    channels = PAIR_CHANNELS if channels is None else channels
    state, log_amps = _fresh_samples(state, wf, action, key, nsweeps)
    lattice = state.lattice
    N = lattice.Ns
    if N != L1 * L2:
        raise ValueError("pair correlations require one site per (L1, L2) cell")

    cx, cy = _grid(lattice, L1, L2)
    site_at = {(int(x), int(y)): site for site, (x, y) in enumerate(zip(cx, cy))}
    if len(site_at) != N:
        raise ValueError("pair correlations require unique sites on the (L1, L2) grid")

    n_bonds = len(_BOND_STEPS)
    neighbors = np.empty((n_bonds, N), dtype=np.int64)
    for direction, (dx, dy) in enumerate(_BOND_STEPS):
        for site, (x, y) in enumerate(zip(cx, cy)):
            neighbors[direction, site] = site_at[((x + dx) % L1, (y + dy) % L2)]

    d1, d2 = np.meshgrid(np.arange(n_bonds), np.arange(n_bonds), indexing="ij")
    d1, d2 = d1.ravel(), d2.ravel()
    n_groups = n_bonds * n_bonds
    origins = np.arange(N)
    origin_terms = np.tile(origins, n_groups)
    d1_terms, d2_terms = np.repeat(d1, N), np.repeat(d2, N)
    # term k belongs to the bond-direction pair (d1, d2); the form factors are applied to the
    # grouped result afterwards, so one evaluation serves every channel
    group_of_term = np.repeat(np.arange(n_groups), N)
    bond_couplings = np.full(n_groups * N, 1.0 / N)
    up_couplings = np.full(N, 1.0 / N)
    a = neighbors[d1_terms, origin_terms]               # independent of the displacement

    # weight of the (d1, d2) block in each channel, f(d1) f(d2) / n_bonds^2
    weights = {name: jnp.asarray(np.outer(f, f).ravel() / n_bonds**2, dtype=jnp.complex128)
               for name, f in channels.items()}

    # NaN, not zero: an unmeasured displacement must not look like a measured zero
    res = {name: np.full((L1, L2, 4), np.nan) for name in channels}
    res_var = {name: np.full((L1, L2, 4), np.nan) for name in channels}
    every = [(dx, dy) for dx in range(L1) for dy in range(L2)]
    paired = set(cheap_displacements(L1, L2) if cheap else every)
    if cheap:
        # the one-body g(R) (slot 1) is still measured at EVERY displacement: n(k), and
        # with it the BCS gap fit, needs the full map, and it is N single hops per
        # displacement against the pair blocks' 2 n_bonds^2 N -- a few per cent of them
        print(f"  pair: cheap -- pair terms at {len(paired)} of {L1 * L2} displacements "
              "(x axis, y axis, diagonal; the rest NaN); one-body g(R) at all of them",
              flush=True)
    worst_imag = 0.0
    for dx, dy in every:
        targets = np.array([
            site_at[((x + dx) % L1, (y + dy) % L2)] for x, y in zip(cx, cy)
        ])
        up_local = _sum_offdiag_terms(
            _pair_up_operator, [targets, origins], up_couplings,
            state, wf, log_amps, chunk)
        if bond_phase is not None:
            up_phase, down_phase, pair_phase = pair_dressing(L1, L2, dx, dy, bond_phase)
            up_local = up_local * up_phase
        up_mean, up_var = _stats(up_local[None, :])
        if bond_phase is not None:
            # _stats keeps the real part; the imaginary part is the check, read here
            worst_imag = max(worst_imag, float(abs(jnp.imag(jnp.mean(up_local)))))
        if (dx, dy) not in paired:
            for name in channels:
                res[name][dx, dy, 1], res_var[name][dx, dy, 1] = up_mean[0], up_var[0]
            continue

        target_terms = np.tile(targets, n_groups)
        b = neighbors[d2_terms, target_terms]

        pair_block = _group_offdiag_terms(
            _pair_pair_operator, [b, target_terms, origin_terms, a],
            bond_couplings, group_of_term, n_groups, state, wf, log_amps, chunk)
        down_block = _group_offdiag_terms(
            _pair_down_operator, [b, a],
            bond_couplings, group_of_term, n_groups, state, wf, log_amps, chunk)

        for name, weight in weights.items():
            if bond_phase is None:
                pair_mean, pair_var = _stats((weight @ pair_block)[None, :])
                down_mean, down_var = _stats((weight @ down_block)[None, :])
            else:
                # the phases are constant over the samples, so they ride on the weights
                pair_local = (weight * jnp.asarray(pair_phase)) @ pair_block
                down_local = (weight * jnp.asarray(down_phase)) @ down_block
                pair_mean, pair_var = _stats(pair_local[None, :])
                down_mean, down_var = _stats(down_local[None, :])
                worst_imag = max(worst_imag, float(abs(jnp.imag(jnp.mean(pair_local)))),
                                 float(abs(jnp.imag(jnp.mean(down_local)))))
            res[name][dx, dy] = pair_mean[0], up_mean[0], down_mean[0], 0.0
            res_var[name][dx, dy] = pair_var[0], up_var[0], down_var[0], pair_var[0]

    if bond_phase is not None:
        print(f"  pair: dressed with the bond phases {bond_phase}; largest imaginary "
              f"part of a dressed mean {worst_imag:.2e} (zero up to noise)", flush=True)
    for name in channels:
        # NaN * anything is NaN, so the unmeasured displacements stay NaN here too
        res[name][..., 3] = res[name][..., 0] - res[name][..., 1] * res[name][..., 2]
        _save(run, ext, name + "_pair", filename, jnp.array([res[name], res_var[name]]))
    return res, res_var, state


def calculate_onsite_paircorrs(L1, L2, state, wf, action, key, filename,
                               ext="", run="", nsweeps=1, chunk=16, cheap=False):
    """Translationally averaged ON-SITE s-wave pair-pair correlation.

    The on-site pair operator is Delta_0(r) = c_up(r) c_dn(r) -- the order parameter of
    the attractive Hubbard model, which the bond channels of ``calculate_paircorrs`` do
    not contain (extended s is its nearest-neighbour cousin, not it).  For each
    displacement R the saved quantities are

        pair       1/N sum_r <Delta_0^dag(r + R) Delta_0(r)>
                   = 1/N sum_r <c^dag_dn(r+R) c^dag_up(r+R) c_up(r) c_dn(r)>
        up         1/N sum_r <c^dag_up(r + R) c_up(r)>
        down       1/N sum_r <c^dag_dn(r + R) c_dn(r)>
        connected  pair - up * down

    in the layout of ``calculate_paircorrs`` -- [res, res_var] of shape (2, L1, L2, 4) --
    to results/<run>/onsite_pair/onsite_pair_<filename>.npy, so ``plot_nqs.Run`` reads it
    as one more channel.  There is no form factor and no 1/4: the operator is a single
    c_up c_dn, so its long-distance plateau is |<c_dn c_up>|^2 itself and the BCS gap
    of the decoupled -|U| n_up n_dn is Delta = |U| sqrt(plateau).  R = 0 is
    <n_up n_dn>, the double occupancy, and is a check against the ``ndnd`` file.

    Each displacement costs 3 N off-diagonal local estimators against the 33 N of the bond
    channels, so the full map (``cheap=False``, the default) costs less than a third of a
    cheap bond measurement, and the plateau is averaged over every far shell.

    Returns (res, res_var, state).
    """
    state, log_amps = _fresh_samples(state, wf, action, key, nsweeps)
    lattice = state.lattice
    N = lattice.Ns
    if N != L1 * L2:
        raise ValueError("pair correlations require one site per (L1, L2) cell")
    cx, cy = _grid(lattice, L1, L2)
    site_at = {(int(x), int(y)): site for site, (x, y) in enumerate(zip(cx, cy))}
    if len(site_at) != N:
        raise ValueError("pair correlations require unique sites on the (L1, L2) grid")

    origins = np.arange(N)
    couplings = np.full(N, 1.0 / N)
    res = np.full((L1, L2, 4), np.nan)
    res_var = np.full((L1, L2, 4), np.nan)
    wanted = cheap_displacements(L1, L2) if cheap else [(dx, dy) for dx in range(L1)
                                                        for dy in range(L2)]
    for dx, dy in wanted:
        targets = np.array([site_at[((x + dx) % L1, (y + dy) % L2)] for x, y in zip(cx, cy)])
        # Delta_0^dag(t) Delta_0(o) = c^dag_dn(t) c^dag_up(t) c_up(o) c_dn(o): the bond
        # operator with both bonds collapsed onto their own site (b = t, a = o)
        pair_local = _sum_offdiag_terms(
            _pair_pair_operator, [targets, targets, origins, origins], couplings,
            state, wf, log_amps, chunk)
        up_local = _sum_offdiag_terms(
            _pair_up_operator, [targets, origins], couplings, state, wf, log_amps, chunk)
        down_local = _sum_offdiag_terms(
            _pair_down_operator, [targets, origins], couplings, state, wf, log_amps, chunk)
        for slot, local in enumerate((pair_local, up_local, down_local)):
            mean, var = _stats(local[None, :])
            res[dx, dy, slot], res_var[dx, dy, slot] = mean[0], var[0]
        res_var[dx, dy, 3] = res_var[dx, dy, 0]

    res[..., 3] = res[..., 0] - res[..., 1] * res[..., 2]
    print(f"  onsite pair: <n_up n_dn> = {res[0, 0, 0]:.5f}, "
          f"P(R_max) = {res[L1 // 2, L2 // 2, 0]:+.3e}", flush=True)
    _save(run, ext, "onsite_pair", filename, jnp.array([res, res_var]))
    return res, res_var, state


def calculate_spincorrs(L1, L2, state, wf, action, key, filename, ext="", run="", nsweeps=1, chunk=16):
    """
        Calculates the spin correlations <S^z_i S^z_j> for all pairs of sites and
        <1/2 (S^+_i S^-_j + S^-_i S^+_j)> for i one of the 4 central sites
        (L1//2 - 1, L2//2 - 1), ..., (L1//2, L2//2) and all j.

    The spin-flip part needs the wavefunction on every connected configuration,
    so it is evaluated only for the central i; it is symmetric in i and j, so
    those rows are mirrored into the columns, and every other entry of channel 1
    is left at 0. S^z S^z is read off the samples and costs nothing extra, so
    it is kept for all pairs.

    Saves [res, res_var], each of shape (L1, L2, L1, L2, 2), to results/SS_<filename>.npy.
    """
    state, log_amps = _fresh_samples(state, wf, action, key, nsweeps)
    lattice = state.lattice
    N = lattice.Ns
    N_mc = state.occupations.shape[0]
    cx, cy = _grid(lattice, L1, L2)
    n_u, n_d, sz, _ = _occupations(state)

    # S^z S^z is diagonal: all pairs at once
    SzSz = np.asarray(sz @ sz.T / N_mc)
    SzSz_var = np.asarray((sz**2) @ (sz**2).T / N_mc) - SzSz**2

    # spin flip, only for i among the 4 central sites:
    # 1/2 (n_up (1 - n_dn) + n_dn (1 - n_up)) on the diagonal, and the same
    # operator for (i, j) and (j, i), so each unordered pair is evaluated once
    central = np.flatnonzero(np.isin(cx, [L1//2 - 1, L1//2]) & np.isin(cy, [L2//2 - 1, L2//2]))
    SpSm, SpSm_var = np.zeros((N, N)), np.zeros((N, N))
    d_mean, d_var = _stats(0.5 * (n_u * (1 - n_d) + n_d * (1 - n_u))[central])
    SpSm[central, central], SpSm_var[central, central] = d_mean, d_var

    pairs = np.array(sorted({(min(i, j), max(i, j)) for i in central for j in range(N) if j != i}))
    block = 16 * chunk      # reduce block by block to keep memory bounded
    for k in range(0, len(pairs), block):
        p = pairs[k:k+block]
        mean, var = _stats(_spin_flip_local(p, state, wf, log_amps, chunk=chunk))
        SpSm[p[:, 0], p[:, 1]] = SpSm[p[:, 1], p[:, 0]] = mean
        SpSm_var[p[:, 0], p[:, 1]] = SpSm_var[p[:, 1], p[:, 0]] = var

    res = np.zeros((L1,L2,L1,L2,2))
    res_var = np.zeros((L1,L2,L1,L2,2))
    I, J = (cx[:, None], cy[:, None]), (cx[None, :], cy[None, :])
    res[I[0], I[1], J[0], J[1], 0] = SzSz
    res[I[0], I[1], J[0], J[1], 1] = SpSm
    res_var[I[0], I[1], J[0], J[1], 0] = SzSz_var
    res_var[I[0], I[1], J[0], J[1], 1] = SpSm_var

    _save(run, ext, "SS", filename, jnp.array([res, res_var]))
    print("SS", res, res.shape)
    return res, res_var, state


def calculate_spin_structure(L1, L2, state, wf, action, key, filename, ext="", run="",
                             nsweeps=1, repeats=1, chunk=16, spin_phase=None):
    """The spin structure factor S(q) = <S_q . S_-q>/N at every lattice momentum, per sample.

        S(q) = S_zz(q) + T(q),    S_zz(q) = <|S^z_q|^2>/N,
        T(q) = sum_R e^{-i q.R} <1/2 (S^+_0 S^-_R + S^-_0 S^+_R)>,   q = 2 pi (m/L1, n/L2)

    S_zz is read off the samples over every pair of sites (|FFT of the S^z map|^2 / N).
    The transverse T needs amplitude ratios, so it is taken from the 4 central origins of
    ``calculate_spincorrs`` against every site (the R = 0 term is the diagonal
    1/2 (n_up (1 - n_dn) + n_dn (1 - n_up))) and averaged over them; the ansatz is an
    exact K = 0 eigenstate, so every origin gives the same expectation.  Both are summed
    per sample, so the stored variance is that of S(q) itself -- unlike ``spin``, whose
    per-pair variances cannot give it.  ``repeats`` > 1 pools re-sampled batches as in
    ``calculate_densitycorrs``; the default is one, since the spin flips evaluate the
    network (it is not a DIAGONAL group).

    For a singlet T = 2 S_zz; the ratio is a check of the spin of the state.

    Under the spin APBC ``spin_phase`` = (phi_up - phi_dn) per axis dresses the spin
    flips (``spin_flip_dressing``): S^z is gauge invariant, S^+_i S^-_j is not.

    Saves [res, res_var], each (L1, L2, 3) with channels (S, S_zz, T), to
    results/<run>/Sq/Sq_<filename>.npy.
    """
    lattice = state.lattice
    N = lattice.Ns
    cx, cy = _grid(lattice, L1, L2)
    central = np.flatnonzero(np.isin(cx, [L1//2 - 1, L1//2]) & np.isin(cy, [L2//2 - 1, L2//2]))
    pairs = np.array([(i, j) for i in central for j in range(N) if j != i])
    phase = None
    if spin_phase is not None:
        phase = np.array([spin_flip_dressing(L1, L2, (cx[j] - cx[i]) % L1,
                                             (cy[j] - cy[i]) % L2, spin_phase)
                          for i, j in pairs])
    # e^{-i q.R} of every (origin, target) pair, R = r_j - r_i, for all q at once
    qx = 2 * np.pi * np.arange(L1) / L1
    qy = 2 * np.pi * np.arange(L2) / L2

    def fourier(i, j):
        Rx, Ry = (cx[j] - cx[i]) % L1, (cy[j] - cy[i]) % L2
        return np.exp(-1j * (qx[:, None, None] * Rx + qy[None, :, None] * Ry))  # (L1, L2, n)

    repeats = max(int(repeats), 1)
    batches = []
    for _ in range(repeats):
        key, sub = jax.random.split(key)
        state, log_amps = _fresh_samples(state, wf, action, sub, nsweeps)
        n_u, n_d, sz, _ = _occupations(state)                     # (N, N_mc)
        N_mc = sz.shape[1]
        grid = jnp.zeros((L1, L2, N_mc), dtype=sz.dtype).at[cx, cy].set(sz)
        Szz = jnp.abs(jnp.fft.fft2(grid, axes=(0, 1))) ** 2 / N   # (L1, L2, N_mc)

        T = jnp.zeros((L1, L2, N_mc), dtype=jnp.complex128)
        diag = 0.5 * (n_u * (1 - n_d) + n_d * (1 - n_u))          # R = 0, every origin
        T = T + jnp.mean(diag[central], axis=0)[None, None, :]
        block = 16 * chunk
        for k in range(0, len(pairs), block):
            p = pairs[k:k+block]
            local = _spin_flip_local(p, state, wf, log_amps, chunk=chunk,
                                     phase=None if phase is None else phase[k:k+block])
            T = T + jnp.einsum("abn,nm->abm", jnp.asarray(fourier(p[:, 0], p[:, 1])),
                               local) / len(central)
        batches.append([_stats(x) for x in (Szz + T, Szz, T)])
    pooled = [_pool([b[c] for b in batches]) for c in range(3)]
    res = np.stack([m for m, _ in pooled], axis=-1)
    res_var = np.stack([v / repeats for _, v in pooled], axis=-1)
    _save(run, ext, "Sq", filename, jnp.array([res, res_var]))
    if L1 % 2 == 0 and L2 % 2 == 0:
        Q = (L1 // 2, L2 // 2)
        err = np.sqrt(res_var[Q] / N_mc)
        print(f"  S(pi,pi) = {res[Q][0]:.5f} +- {err[0]:.5f}   (S_zz {res[Q][1]:.5f}, "
              f"T {res[Q][2]:.5f}, T / 2 S_zz = {res[Q][2] / (2 * res[Q][1]):.3f})",
              flush=True)
    return res, res_var, state


def calculate_holecorrs(L1, L2, state, wf, action, key, filename, ext="", run="", nsweeps=1):
    """Compatibility wrapper for the hole-correlation output."""
    _, correlations, state = calculate_densitycorrs(
        L1, L2, state, wf, action, key, filename, ext=ext, run=run, nsweeps=nsweeps)
    res, res_var = correlations["nhnh"]
    return res, res_var, state


def calculate_holespinspincorrs(L1, L2, state, wf, action, key, filename, ext="", run="", nsweeps=1, chunk=16):
    """
        Calculates <n_h(h) S_i.S_j>, <n_h(h)> and <S_i.S_j> for triples (h, i, j) with
          d11: |h - i| = |h - j| = 1, |i - j| = sqrt(2)   (i, j both neighbours of h)
          d10: |h - i| = 1, |h - j| = sqrt(2), |i - j| = 1
        in the same order as the quantax loops over h, i, j.

    Saves [v, v_var, n_h, n_h_var, SS, SS_var] to results/nhSS_d11_<filename>.npy
    and results/nhSS_d10_<filename>.npy.
    """
    state, log_amps = _fresh_samples(state, wf, action, key, nsweeps)
    lattice = state.lattice
    _, _, sz, nh = _occupations(state)
    D2 = _dist2(lattice, L1, L2)

    # D2[h, i], D2[h, j], D2[i, j] on an (h, i, j) grid; nonzero keeps the h, i, j loop order
    geometries = {
        "nhSS_d11": (D2[:, :, None] == 1) & (D2[:, None, :] == 1) & (D2[None, :, :] == 2),
        "nhSS_d10": (D2[:, :, None] == 1) & (D2[:, None, :] == 2) & (D2[None, :, :] == 1),
    }
    out = {}
    for name, mask in geometries.items():
        h, i, j = np.nonzero(mask)
        SS = _SdotS_local(np.stack([i, j], axis=1), sz, state, wf, log_amps, chunk=chunk)
        v1, v1var = _stats(nh[h] * SS)
        v2, v2var = _stats(nh[h])
        v3, v3var = _stats(SS)
        out[name] = np.array([v1, v1var, v2, v2var, v3, v3var])
        _save(run, ext, name, filename, jnp.array(out[name]))
    return out["nhSS_d11"], out["nhSS_d10"], state


def calculate_holeholespinspincorrs(L1, L2, state, wf, action, key, filename, ext="", run="", nsweeps=1, chunk=16):
    """
        Calculates the hole-hole-spin-spin correlations for quadruples (h1, h2, s1, s2), h1 < h2:
          1: |h1 - h2| = 3,       |s1 - s2| = 1,       |s1 - h1| = |s2 - h2| = 1, |s1 - h2| = |s2 - h1| = 2
          2: |h1 - h2| = sqrt(2), |s1 - s2| = sqrt(2), all four |s - h| = 1
        in the same order as the quantax loops over h1, h2, s1, s2, and with fresh
        samples for each geometry.

    Rows of res (and resvar): <n_h1 n_h2 SS>, <n_h1 n_h2>, <SS>, <n_h1 SS>, <n_h2 SS>,
    <n_h1>, <n_h2>, with SS = S_s1.S_s2. Saves [res, resvar] to
    results/nhnhSS_1_<filename>.npy and results/nhnhSS_2_<filename>.npy; as in
    quantax, the columns are padded with zeros to L1*L2*2 and L1*L2*4.
    """
    D2 = _dist2(state.lattice, L1, L2)
    N = state.lattice.Ns
    hh = np.triu(np.ones((N, N), dtype=bool), k=1)[:, :, None, None]

    def d2(a, b):
        """D2 between two of the axes (h1, h2, s1, s2) = (0, 1, 2, 3), broadcast to 4D."""
        shape = [1, 1, 1, 1]
        shape[a], shape[b] = N, N
        return D2.reshape(shape)    # D2 is symmetric, so the axis order does not matter

    geometries = [
        ("nhnhSS_1", L1*L2*2, (d2(0, 1) == 9) & (d2(2, 3) == 1) & (d2(2, 0) == 1)
                             & (d2(3, 1) == 1) & (d2(2, 1) == 4) & (d2(3, 0) == 4) & hh),
        ("nhnhSS_2", L1*L2*4, (d2(0, 1) == 2) & (d2(2, 3) == 2) & (d2(2, 0) == 1)
                             & (d2(3, 1) == 1) & (d2(2, 1) == 1) & (d2(3, 0) == 1) & hh),
    ]
    out = []
    for name, size, mask in geometries:
        key, subkey = jax.random.split(key)
        state, log_amps = _fresh_samples(state, wf, action, subkey, nsweeps)
        _, _, sz, nh = _occupations(state)

        h1, h2, s1, s2 = np.nonzero(mask)
        SS = _SdotS_local(np.stack([s1, s2], axis=1), sz, state, wf, log_amps, chunk=chunk)
        nA, nB = nh[h1], nh[h2]
        estimators = [nA * nB * SS, nA * nB, SS, nA * SS, nB * SS, nA, nB]

        res = np.zeros((7, max(size, len(h1))))
        resvar = np.zeros((7, max(size, len(h1))))
        for r, O in enumerate(estimators):
            res[r, :len(h1)], resvar[r, :len(h1)] = _stats(O)
        _save(run, ext, name, filename, jnp.array([res, resvar]))
        out.append((res, resvar))

    #conn_mean = (v[0] - vA[0]*vBC[0] - vB[0]*vAC[0] - vss[0]*vnn[0] + 2*vA[0]*vB[0]*vss[0])
    return out[0], out[1], state


def calculate_density(L1, L2, state, wf, action, key, filename, ext="", run="", nsweeps=1):
    """
        Calculates the local density.

    Stores <n_up(i)>, <n_down(i)> and their variances on the (L1, L2) grid.
    Saves [res_u, res_d, var_u, var_d] to results/density_<filename>.npy.
    """
    state, _ = _fresh_samples(state, wf, action, key, nsweeps)
    cx, cy = _grid(state.lattice, L1, L2)
    n_u, n_d, _, _ = _occupations(state)

    # n is diagonal, so its local estimator is the occupation itself
    mean_u, var_u = (x.astype(np.float32) for x in _stats(n_u))
    mean_d, var_d = (x.astype(np.float32) for x in _stats(n_d))

    res_u = jnp.zeros((L1, L2), dtype=jnp.float32).at[cx, cy].set(mean_u)
    res_d = jnp.zeros((L1, L2), dtype=jnp.float32).at[cx, cy].set(mean_d)
    var_u = jnp.zeros((L1, L2), dtype=jnp.float32).at[cx, cy].set(var_u)
    var_d = jnp.zeros((L1, L2), dtype=jnp.float32).at[cx, cy].set(var_d)

    # save: [res_u, res_d, var_u, var_d]
    _save(run, ext, "density", filename, jnp.array([res_u, res_d, var_u, var_d]))
    print((res_u,res_d), np.sum(res_u))
    return res_u, res_d, state


#: the two independent nearest-neighbour bond directions, (dx, dy)
_KIN_DIRECTIONS = (("x", (1, 0)), ("y", (0, 1)))


def _bond_targets(lattice, L1, L2, step):
    """For every site a, the site b = a + step on the periodic lattice."""
    # _grid's first axis is a1 (x, the `col` of hubbard_square_pbc), its second a2 (y);
    # the dict inverts the lattice's own site ordering rather than assuming row * L + col
    cx, cy = _grid(lattice, L1, L2)
    key = {(int(x), int(y)): s for s, (x, y) in enumerate(zip(cx, cy))}
    dx, dy = step
    return np.array([key[(int((x + dx) % L1), int((y + dy) % L2))]
                     for x, y in zip(cx, cy)], dtype=np.int64)


def _hop_local(A, B, state, wf, log_amps, chunk=16):
    """Local estimators of the two spin-resolved bond hops, each (len(A), N_mc).

    Returns (up, down), where up = <c^dag_up(b) c_up(a) + c^dag_up(a) c_up(b)> term by
    term.  Both directions of the hop are measured rather than one doubled: they are
    equal only for a real wavefunction, and that is an assumption worth not making.
    """
    A, B = np.asarray(A), np.asarray(B)
    n = len(A)
    pad = (-n) % chunk
    A = np.concatenate([A, np.repeat(A[:1], pad)])
    B = np.concatenate([B, np.repeat(B[:1], pad)])
    one = jnp.ones(chunk)

    up, dn = [], []
    for k in range(0, len(A), chunk):
        a, b = jnp.asarray(A[k:k + chunk]), jnp.asarray(B[k:k + chunk])
        up.append(_offdiag_local(_pair_up_operator(b, a, one), wf, state, log_amps)
                  + _offdiag_local(_pair_up_operator(a, b, one), wf, state, log_amps))
        dn.append(_offdiag_local(_pair_down_operator(b, a, one), wf, state, log_amps)
                  + _offdiag_local(_pair_down_operator(a, b, one), wf, state, log_amps))
    return (jnp.concatenate(up, axis=0)[:n], jnp.concatenate(dn, axis=0)[:n])


def _hop_pieces(L1, L2, state, wf, log_amps, chunk):
    """Per-direction (K_t, K_tn) local estimators, each (N_mc,) after the bond average.

    ``n_{i,-s}`` commutes with the hop of spin s, so it is a diagonal factor on the left
    of an off-diagonal operator: its local estimator is the occupation of the sampled
    configuration times the hop's own estimator, term by term.
    """
    n_u, n_d, _, _ = _occupations(state)
    out = []
    for name, step in _KIN_DIRECTIONS:
        B = _bond_targets(state.lattice, L1, L2, step)
        A = np.arange(len(B))
        up, dn = _hop_local(A, B, state, wf, log_amps, chunk=chunk)
        # one bond per site per direction, so the per-bond average is the mean over terms
        out.append((jnp.mean(up + dn, axis=0),
                    jnp.mean((n_d[A] + n_d[B]) * up + (n_u[A] + n_u[B]) * dn, axis=0)))
    return out


def bare_frame(system):
    """(t_bare, t_n) of a run, undoing ``effective_parameters``' reparametrisation.

    ``System.create`` stores the *simulated* hopping ``t_rule = t - 2 t_n`` for t_n < 0,
    so for an attractive t_n a piece ``2 |t_n|`` of what is physically density-assisted
    hopping has been moved into the bare hopping.  That is not bookkeeping: on the square
    lattice the particle-hole transformation c -> (-1)^i d^dag maps

        t -> t + 2 t_n,      t_n -> -t_n,      U -> U,      n -> 2 - n

    on every nearest-neighbour bond, so a simulated (t_rule, t_n < 0) run *is* the
    particle-hole image of a model with hopping ``t_rule + 2 t_n`` and density-assisted
    hopping ``|t_n|``, at the mirrored filling.  ``t_bare = t_rule + 2 min(t_n, 0)``
    recovers that hopping for either sign.

    Returns (t_bare, t_n, flipped), ``flipped`` saying whether the frame was changed.
    """
    if system is None:
        return None, None, False
    return system.t + 2 * min(system.tn, 0.0), system.tn, system.tn < 0


def effective_hopping(res_t, res_tn, system):
    """(t_bare, rho, rho_bare, t_eff) from measured (K_t, K_tn), per direction.

    ``rho = K_tn / K_t`` is the raw ratio in the frame that was simulated.  Under the
    transformation in ``bare_frame`` the hop operator is invariant on a NN bond while
    the density-assisted one picks up ``(n_i + n_j) -> 2 - (n_i + n_j)``, so

        K_t  -> K_t,        K_tn -> 2 K_t - K_tn,        i.e.  rho -> 2 - rho

    and the density-assisted enhancement in the bare frame is ``|t_n| rho_bare`` with
    ``rho_bare = 2 - rho`` for t_n < 0 and ``rho`` for t_n >= 0.  Either way

        t_eff = t_rule + t_n rho = t_bare + |t_n| rho_bare

    is the same number -- it is frame independent, as it must be -- but only the second
    form separates the bare hopping from what the density assistance adds.  Reading
    ``rho`` alone on the t_n < 0 branch understates the enhancement by exactly the
    ``2 |t_n|`` already sitting in ``t_rule``.
    """
    t_bare, tn, flipped = bare_frame(system)
    rho = np.divide(res_tn, res_t, out=np.full(np.shape(res_t), np.nan), where=res_t != 0)
    if system is None:
        return None, rho, None, None
    rho_bare = 2.0 - rho if flipped else rho
    return t_bare, rho, rho_bare, system.t + tn * rho


def calculate_energy(L1, L2, state, wf, action, key, filename, ext="", run="", nsweeps=1,
                     system=None):
    """E/N and Var(E_loc)/N on the *measurement* chains.

    The run's energy curves are a training diagnostic: ``PerSystemEnergy`` splits each
    optimization step's batch into one block per system, so a 121-system sweep gives
    each point 64 walkers a step, and ``plot_curves.converged`` quotes the mean over
    the last 200 steps with the scatter of that window as its error -- which measures
    how settled the optimization is, not how far the state is from the truth, and is
    taken over correlated steps.

    This measures the same two numbers the way every other observable here is
    measured: once, on the full measurement batch (``--N_mc_measure``, ~8000 chains),
    against the system's own Hamiltonian.  Its error *is* a Monte Carlo error, so E
    becomes comparable with the observables it sits beside and with a reference
    energy, which the curve value never was.

    Saves [E/N, Var(E_loc)/N, N_mc] to results/energy_meas_<filename>.npy.  The walker
    count is stored so the error, sqrt(Var(E_loc)/N / N_mc) * sqrt(N), is recoverable
    from the file alone.  Per site in both cases, matching the curves' convention.
    """
    if system is None:
        raise ValueError("calculate_energy needs the System to build its Hamiltonian")
    state, log_amps = _fresh_samples(state, wf, action, key, nsweeps)
    N = state.lattice.Ns
    N_mc = state.occupations.shape[0]
    H = combine_systems([hubbard_square_pbc((L1, L2), system)], N_mc)
    out = compute_expectation(H, wf, state, log_amps)
    E_L = out[0] if isinstance(out, tuple) else out

    mean, var = _stats(jnp.asarray(E_L).reshape(-1))
    res = np.array([float(mean) / N, float(var) / N, float(N_mc)])
    _save(run, ext, "energy_meas", filename, jnp.asarray(res))
    err = float(np.sqrt(max(float(var), 0.0) / N_mc)) / N
    print(f"  E/N = {res[0]:+.6f} +- {err:.6f}   Var(E_loc)/N = {res[1]:.4f}"
          f"   ({N_mc} chains)", flush=True)
    return res, None, state


def calculate_bondkinetic(L1, L2, state, wf, action, key, filename, ext="", run="", nsweeps=1,
                          chunk=16, system=None):
    """The bare and the density-assisted nearest-neighbour bond amplitudes.

    Per bond direction and summed over spin,

        K_t    = < sum_s  (c^dag_{i,s} c_{j,s} + h.c.) >
        K_tn   = < sum_s  (n_{i,-s} + n_{j,-s}) (c^dag_{i,s} c_{j,s} + h.c.) >

    the two pieces of the kinetic energy of the t-t_n model: the bond term of H is
    ``-(t K_t + t_n K_tn)``, so ``t_eff = t + t_n K_tn/K_t`` is the hopping the state
    actually feels, with ``K_tn/K_t`` the measured replacement for the mean-field <n>.
    That makes the density-assisted enhancement an observable rather than an assumption:
    Jiang, Scalapino and White argue it is doping-asymmetric (magnitude 2 t_n for a doped
    hole, nothing on the electron-doped side), and this ratio is where that has to show up.

    Pass ``system`` to have the bare-frame decomposition printed as well; see
    ``effective_hopping``, which is where the ``t_n < 0`` branch's ``2 |t_n|`` of
    density-assisted hopping is put back where it belongs.  What is *saved* is the raw
    K_t and K_tn, which do not depend on the frame; the stem carries ``t`` and ``t_n``,
    so the plotting layer can redo the decomposition without the manifest.

    Saves [res, res_var] of shape (2, 2, 2) -- (mean/var, direction x|y, K_t|K_tn),
    averaged over the bonds of a direction -- to results/bondkin_<filename>.npy.
    """
    state, log_amps = _fresh_samples(state, wf, action, key, nsweeps)

    res, var = np.zeros((2, 2)), np.zeros((2, 2))
    for k, pieces in enumerate(_hop_pieces(L1, L2, state, wf, log_amps, chunk)):
        for q, O in enumerate(pieces):
            res[k, q], var[k, q] = _stats(O)

    t_bare, rho, rho_bare, t_eff = effective_hopping(res[:, 0], res[:, 1], system)
    for k, (name, _) in enumerate(_KIN_DIRECTIONS):
        line = (f"  bond {name}: K_t = {res[k, 0]:+.5f}, K_tn = {res[k, 1]:+.5f}, "
                f"rho = {rho[k]:+.4f}")
        if system is not None:
            line += (f"   |  bare frame: t = {t_bare:g}, t_n = {abs(system.tn):g}, "
                     f"rho_bare = {rho_bare[k]:+.4f}, t_eff = {t_eff[k]:+.4f}")
        print(line, flush=True)

    _save(run, ext, "bondkin", filename, np.stack([res, var]))
    return res, var, state


def calculate_translation(L1, L2, state, wf, action, key, filename, ext="", run="", nsweeps=1):
    """<T_d> for every lattice translation: the state's momentum content.

    T_d permutes the sites, so its local estimator is the fermionic reordering sign of
    that permutation times psi(T_{-d} x) / psi(x).  The weight the state carries in
    momentum sector K is

        n(K) = (1/N) sum_d e^{i K.d} <T_d>

    and for an ansatz that is *exactly* translation symmetric -- which the SBP
    wavefunction is, by construction, for any parameters -- every <T_d> is 1, n(K) is
    a delta at K = 0, and projecting onto any other K gives the zero vector rather
    than a small one.  This measures that instead of assuming it: a deviation means
    either the architecture lost the symmetry or the sampling is broken, and in
    neither case is a momentum projection meaningful.

    Saves [res, res_var] of shape (2, L1, L2) to results/translation_<filename>.npy.
    """
    state, log_amps = _fresh_samples(state, wf, action, key, nsweeps)
    N = state.lattice.Ns
    # left on the device: the sample axis is sharded over the processes srun started, so
    # pulling the configurations to the host would raise.  Everything below indexes and
    # contracts along the *orbital* axis, which is not sharded, and _stats does the
    # reduction over the samples at the end.
    occ = jnp.asarray(state.occupations)                     # (N_mc, 2N)
    cx, cy = _grid(state.lattice, L1, L2)
    key_of = {(int(x), int(y)): s for s, (x, y) in enumerate(zip(cx, cy))}

    res, var = np.zeros((L1, L2)), np.zeros((L1, L2))
    for dx in range(L1):
        for dy in range(L2):
            tgt = np.array([key_of[(int((x + dx) % L1), int((y + dy) % L2))]
                            for x, y in zip(cx, cy)], dtype=np.int64)
            # site_map[p] is where orbital p goes; perm gathers the translated config
            site_map = np.concatenate([tgt, tgt + N])
            perm = np.empty(2 * N, dtype=np.int64)
            perm[site_map] = np.arange(2 * N)
            moved = occ[:, perm]

            res[dx, dy], var[dx, dy] = _stats(
                _permutation_signs(occ, site_map)
                * _amplitude_ratio(wf, state, moved, log_amps))

    print("  <T_d>, rows d_x and columns d_y (1 everywhere for a K = 0 ansatz):", flush=True)
    for row in res:
        print("   " + " ".join(f"{v:+.4f}" for v in row), flush=True)
    _save(run, ext, "translation", filename, np.stack([res, var]))
    return res, var, state


def _permutation_signs(occ, site_map):
    """Fermionic sign of relabelling every sampled configuration by ``site_map``, (N_mc,).

    c^dag_{p_1} ... c^dag_{p_n} |0> with p ascending becomes, orbital by orbital,
    c^dag_{pi(p_1)} ... c^dag_{pi(p_n)} |0>, and putting that back in ascending order
    costs the parity of the permutation -- the number of pairs p < p' whose images are
    out of order.  That count is a *fixed* quadratic form in the occupations,

        inversions(x) = sum_{p, p'} x_p M_{p p'} x_{p'},
        M_{p p'} = 1 if p < p' and pi(p) > pi(p'),

    so one (2N, 2N) matrix does every sample at once.  The per-sample loop this
    replaces is O(N_mc Ne^2) in Python and costs minutes per system at L = 8.

    The contraction stays on the device.  ``occ`` carries the sample axis, which srun
    shards across processes, and M is the same small replicated matrix everywhere, so
    the signs come back sharded the same way as the amplitude ratio they multiply.
    """
    order = np.arange(len(site_map))
    M = ((order[:, None] < order[None, :]) & (site_map[:, None] > site_map[None, :]))
    x = jnp.asarray(occ, dtype=jnp.int64)
    return 1.0 - 2.0 * (jnp.einsum("mp,mp->m", x @ jnp.asarray(M, dtype=jnp.int64), x) % 2)


def _amplitude_ratio(wf, state, occupations, log_amps):
    """psi(x') / psi(x) for one permuted configuration per sample.

    The wavefunction is evaluated exactly as ``_offdiag_local`` evaluates it -- cast to
    ``wf.dtype`` first -- so a ratio from here and one from a local estimator are the
    same number computed the same way.
    """
    wf_c, moved = _cast_floating_to((wf, state.replace(occupations=occupations)), wf.dtype)
    return jnp.exp(jnp.asarray(wf_c.apply_fn(wf_c.params, moved)) - jnp.asarray(log_amps))


#: the dopant species a conditional kinetic energy is resolved by
_SPECIES = ("hole", "doublon")


def calculate_paircond(L1, L2, state, wf, action, key, filename, ext="", run="", nsweeps=1,
                       chunk=16, system=None, repeats=1):
    """Bond kinetic energy resolved by the separation of two dopants.

    The question a static ground state *can* answer about pair mobility is whether a
    bound pair still moves.  With ``q_i`` the hole (or doublon) projector of site i,

        W_q(R)   = 1/N sum_i q_i q_{i+R}                 how often a q pair sits at R
        <W_q K>  with K the bond kinetic estimator of ``calculate_bondkinetic``

    so that ``<W_q K> / <W_q>`` is the kinetic energy of the configurations in which a
    q pair sits at separation R.  Its drop from R large to R = 1,

        Delta K = K(R = 1) - K(R -> L/2),

    is the kinetic energy a pair gives up by binding: a self-trapped pair pays a lot, a
    mobile one little.  The same ratio built from K_tn says how much density-assisted
    hopping a *bound* pair enjoys, which is exactly the process Jiang, Scalapino and
    White's argument turns on (magnitude 2 t_n for a doped hole, nothing for an
    electron), and the hole-minus-doublon difference is that argument as a number.

    ``q`` is diagonal, so the local estimator is the sampled occupation weight times the
    bond estimator -- no new off-diagonal work beyond ``calculate_bondkinetic``'s.

    Both species are measured here rather than relying on the particle-hole mapping of
    ``bare_frame``: that map sends holes to doublons as well as t_n to -t_n, so on the
    t_n < 0 branch the hole-conditioned quantity *is* the doublon-conditioned one of the
    bare-frame model, and having both measured directly avoids having to track which.

    Numerator and denominator are saved separately, not their ratio, because the error
    of a ratio of two correlated sample means is not either variance.  Saves
    [res, res_var] of shape (2, 2, 3, L1, L2) -- (mean/var, hole|doublon,
    <W K_t> | <W K_tn> | <W>, R) -- to results/paircond_<filename>.npy.

    ``repeats`` pools that many independent sample batches, exactly as the diagonal
    groups do, and divides the stored variance by the count so that a reader forming
    ``sqrt(var / N_mc)`` still gets the error of the pooled mean.  Unlike them this is
    NOT free: ``W`` is diagonal but ``K`` is not, so every batch re-evaluates the
    network through ``_hop_pieces`` and a repeat costs what the group costs.  It earns
    that back where the conditioning is rare -- <W>(R=1) for a doublon pair is of order
    1e-3 at these fillings, so the doublon column is the error bar that needs it.
    """
    repeats = max(int(repeats), 1)
    cx, cy = _grid(state.lattice, L1, L2)
    site_at = {(int(x), int(y)): s for s, (x, y) in enumerate(zip(cx, cy))}
    # the site relabelling of every displacement, built once: it depends on the
    # lattice alone, so the repeats below reuse it
    shifts = {(dx, dy): np.array([site_at[((x + dx) % L1, (y + dy) % L2)]
                                  for x, y in zip(cx, cy)])
              for dx in range(L1) for dy in range(L2)}

    batches = [[[[] for _ in range(L1 * L2)] for _ in range(3)] for _ in range(2)]
    for _ in range(repeats):
        key, sub = jax.random.split(key)
        state, log_amps = _fresh_samples(state, wf, action, sub, nsweeps)
        n_u, n_d, _, nh = _occupations(state)
        nd = n_u * n_d
        # the bond estimators, summed over the two directions: one K per sample.
        # This is the off-diagonal work, and it is why a repeat here is not free.
        pieces = _hop_pieces(L1, L2, state, wf, log_amps, chunk)
        K_t = sum(p[0] for p in pieces)
        K_tn = sum(p[1] for p in pieces)
        for s, q in enumerate((nh, nd)):
            for d, ((dx, dy), shifted) in enumerate(shifts.items()):
                W = jnp.mean(q * q[shifted], axis=0)        # (N_mc,), the 1/N sum over i
                for c, O in enumerate((W * K_t, W * K_tn, W)):
                    batches[s][c][d].append(_stats(O))

    res = np.zeros((2, 3, L1, L2))
    var = np.zeros((2, 3, L1, L2))
    for s in range(2):
        for c in range(3):
            for d, (dx, dy) in enumerate(shifts):
                mean, v = _pool(batches[s][c][d])
                # as for the diagonal groups: store the variance that belongs with the
                # stem's N_mc, so sqrt(var / N_mc) is the error of the pooled mean
                res[s, c, dx, dy], var[s, c, dx, dy] = mean, v / repeats

    far = max(L1, L2) // 2
    for s, name in enumerate(_SPECIES):
        near, bulk = res[s, :, 1, 0], res[s, :, far, 0]
        if near[2] > 0 and bulk[2] > 0:
            print(f"  {name} pair: K_t(R=1) = {near[0] / near[2]:+.5f}, "
                  f"K_t(R={far}) = {bulk[0] / bulk[2]:+.5f}, "
                  f"rho(R=1) = {near[1] / near[0] if near[0] else np.nan:+.4f}", flush=True)

    _save(run, ext, "paircond", filename, np.stack([res, var]))
    return res, var, state


#: d-wave bond signs on ``_BOND_STEPS`` = (+x, -x, +y, -y), i.e. sign(delta) of
#: d(x) = 1/4 sum_delta sign(delta) c_up(x) c_dn(x + delta)
_DWAVE_SIGNS = PAIR_CHANNELS["dwave"]


def _one_body(L1, L2, state, wf, log_amps, chunk):
    """g_up(r), g_dn(r) = <c^dag_{0,s} c_{r,s}>, translation averaged, each (L1, L2)."""
    N = state.lattice.Ns
    cx, cy = _grid(state.lattice, L1, L2)
    site_at = {(int(x), int(y)): s for s, (x, y) in enumerate(zip(cx, cy))}
    origins = np.arange(N)
    couplings = np.full(N, 1.0 / N)

    g = np.zeros((2, L1, L2), dtype=complex)
    for dx in range(L1):
        for dy in range(L2):
            shifted = np.array([site_at[((x + dx) % L1, (y + dy) % L2)]
                                for x, y in zip(cx, cy)])
            # <c^dag(r) c(r + R)>, so target = r and origin = r + R
            up = _sum_offdiag_terms(_pair_up_operator, [origins, shifted], couplings,
                                    state, wf, log_amps, chunk)
            dn = _sum_offdiag_terms(_pair_down_operator, [origins, shifted], couplings,
                                    state, wf, log_amps, chunk)
            # reduced over the sample axis on the device, as _stats does it.  Under srun
            # there is one JAX process per GPU and the sample axis is sharded across all
            # of them, so these are global arrays whose buffers are mostly not addressable
            # here: np.asarray before the mean raises instead of fetching them.
            g[0, dx, dy] = np.asarray(jnp.mean(up))
            g[1, dx, dy] = np.asarray(jnp.mean(dn))
    return g


def calculate_mixed(L1, L2, state, wf, action, key, filename, ext="", run="", nsweeps=1,
                    chunk=16, origins=4):
    """p(k), the momentum-space d-wave pair amplitude, by the mixed estimator.

    Roth, Chen, Sengupta and Georges (arXiv:2511.07566) Eqs. 12-14.  With
    ``p_k = c_{k,up} c_{-k,dn}`` and ``d = 1/N sum_x d(x)`` the uniform d-wave pair
    operator, superconductivity is the statement that

        M_{k k'} = <p^dag_k p_k'> - delta_{k k'} <n_{k,up}> <n_{-k,dn}>

    becomes rank one, ``M_{k k'} -> p(k) p(k')``.  Contracting one index of M with the
    d-wave form factor ``g_k = (cos k_x - cos k_y) / 2`` -- which is what takes that index
    to real space, and is the "mixed" in mixed estimator -- gives their Eq. 14,

        c_m(k) = <d^dag p_k> - (1/N) g_k <n_{k,up}> <n_{-k,dn}>,

    and then Eq. 13, ``p(k) = c_m(k) / ( (1/N) sum_k g_k c_m(k) )^{1/2}``.  The
    denominator is ``sqrt(Cbar_p)`` with ``Cbar_p = (1/N) sum_x C_p(x)`` their Eq. 10,
    the same condensate density ``Phi^2`` measures, so this routine also prints Cbar_p
    as a cross-check against the d-wave channel of ``calculate_paircorrs``.  Where
    Cbar_p <= 0 there is no order to normalise by and p(k) is returned as nan, which is
    the convention ``plot_nqs.order_parameter`` already uses for Phi.

    What it buys that C_p(r) does not: ``p(x) = (1/N) sum_k e^{i k x} p(k)`` is the pair
    *wavefunction*, whose spatial extent is the pair size -- the structural half of the
    binding-versus-mobility question.  Fitting p(k) to the BCS form
    ``Delta_k / 2 sqrt((eps_k - mu)^2 + Delta_k^2)`` (their Eq. 28) gives a gap scale;
    that fit is left to the plotting layer, since it needs mu and the band.

    *Translation invariance* is what makes this affordable.  Writing y = x + u and
    z = x + v and using <d^dag(x) O(x + .)> independent of x,

        <d^dag p_k> = (1/N) sum_w e^{-i k w} H(w),   H(w) = sum_v F(v + w, v),
        F(u, v) = <d^dag(0) c_{u,up} c_{v,dn}>,

    so one 2D FFT of a single function of the *difference* w replaces the double sum over
    (u, v), and the sum over the origin x collapses to a single term.  That is 4 N^2 local
    estimators instead of 4 N^3 -- a quarter of what ``calculate_paircorrs`` already
    costs.  ``origins`` buys variance reduction back at a proportional price: the mean is
    exact for any one origin, averaging several only narrows the error bar.  The default
    of 4 puts the cost at ``calculate_paircorrs``'s.

    Saves [res, res_var] of shape (2, 4, L1, L2) -- (mean/var, p(k) | c_m(k) | n_up(k) |
    n_dn(k), k) -- to results/mixed_<filename>.npy; the variance slot carries the
    per-sample variance of c_m's own estimator and nan where a quantity is derived.
    """
    state, log_amps = _fresh_samples(state, wf, action, key, nsweeps)
    N = state.lattice.Ns
    if N != L1 * L2:
        raise ValueError("the mixed estimator requires one site per (L1, L2) cell")
    cx, cy = _grid(state.lattice, L1, L2)
    site_at = {(int(x), int(y)): s for s, (x, y) in enumerate(zip(cx, cy))}
    shift = {(dx, dy): np.array([site_at[((x + dx) % L1, (y + dy) % L2)]
                                 for x, y in zip(cx, cy)])
             for dx in range(L1) for dy in range(L2)}

    # the origins x the d^dag(x) is placed on.  Spread over the lattice rather than
    # adjacent, so what averaging there is sees as little of the same neighbourhood
    # as possible.
    n_o = max(1, min(int(origins), N))
    x0 = np.asarray(np.round(np.linspace(0, N, n_o, endpoint=False)), dtype=np.int64)

    n_bonds = len(_BOND_STEPS)
    neighbors = np.empty((n_bonds, N), dtype=np.int64)
    for direction, step in enumerate(_BOND_STEPS):
        neighbors[direction] = shift[step[0] % L1, step[1] % L2]

    # displacements, indexed so that v and v + w are both table lookups
    disp = [(vx, vy) for vx in range(L1) for vy in range(L2)]
    SH = np.stack([shift[d] for d in disp])            # SH[v, s] = s + disp[v]
    index_of = {d: i for i, d in enumerate(disp)}
    ADD = np.array([[index_of[((vx + wx) % L1, (vy + wy) % L2)]
                     for (wx, wy) in disp] for (vx, vy) in disp])

    # terms of H(w): one per (delta, v, origin); grouped by delta so the d-wave signs
    # are applied once to the grouped result
    d_terms = np.repeat(np.arange(n_bonds), N * n_o)
    v_terms = np.tile(np.repeat(np.arange(N), n_o), n_bonds)
    o_terms = np.tile(x0, n_bonds * N)
    # H(w) sums over v (coupling 1) and averages over origins (coupling 1/n_o); the
    # 1/4 of d(x) is folded into the d-wave weights below
    couplings = np.full(n_bonds * N * n_o, 1.0 / n_o)
    target = o_terms                                   # c^dag_up sits on the origin
    b = neighbors[d_terms, o_terms]                    # c^dag_dn on the bond partner
    a = SH[v_terms, o_terms]                           # c_dn on x0 + v

    weight = jnp.asarray(_DWAVE_SIGNS / n_bonds, dtype=jnp.complex128)
    H = np.zeros((L1, L2), dtype=complex)
    for w, (dx, dy) in enumerate(disp):
        up_site = SH[ADD[v_terms, w], o_terms]         # c_up on x0 + v + w
        block = _group_offdiag_terms(
            _pair_pair_operator, [b, target, up_site, a], couplings,
            d_terms, n_bonds, state, wf, log_amps, chunk)
        # the d-wave contraction leaves the sample axis, so the mean is taken on the
        # device: that axis is sharded over the processes srun started (see _one_body)
        H[dx, dy] = np.asarray(jnp.mean(weight @ block))

    A = np.fft.fft2(H) / N                              # <d^dag p_k>
    g = _one_body(L1, L2, state, wf, log_amps, chunk)
    n_k = np.fft.fft2(g, axes=(1, 2))                   # <n_{k,s}>
    n_mk_dn = n_k[1][(-np.arange(L1)) % L1][:, (-np.arange(L2)) % L2]

    # g_k is the Fourier transform of this file's own d-wave bond signs,
    # (1/4) sum_delta f(delta) e^{-i k delta} with f = PAIR_CHANNELS["dwave"] =
    # (-1, -1, +1, +1) on (+x, -x, +y, -y).  That is minus the paper's
    # (cos k_x - cos k_y)/2; the overall sign cancels in Cbar_p, which is quadratic,
    # and p(k) is fixed only up to a sign anyway (Eq. 13 takes a square root), but it
    # must match _DWAVE_SIGNS or d = (1/N) sum_k g_k p_k is simply false.
    kx = 2 * np.pi * np.arange(L1) / L1
    ky = 2 * np.pi * np.arange(L2) / L2
    g_k = (np.cos(ky)[None, :] - np.cos(kx)[:, None]) / 2

    c_m = A - g_k * n_k[0] * n_mk_dn / N
    Cbar = float(np.real(np.sum(g_k * c_m) / N))
    p_k = c_m / np.sqrt(Cbar) if Cbar > 0 else np.full_like(c_m, np.nan)

    print(f"  sum_k <n_k,up> = {np.real(np.sum(n_k[0])):.3f} (should be N_up), "
          f"sum_k <n_k,dn> = {np.real(np.sum(n_k[1])):.3f}", flush=True)
    print(f"  Cbar_p = (1/N) sum_k g_k c_m(k) = {Cbar:+.6f}"
          + (f"   ->  sqrt = {np.sqrt(Cbar):.5f}, compare Phi" if Cbar > 0
             else "   ->  non-positive: no order to normalise by, p(k) is nan"),
          flush=True)

    res = np.stack([np.real(p_k), np.real(c_m), np.real(n_k[0]), np.real(n_k[1])])
    _save(run, ext, "mixed", filename, np.stack([res, np.full_like(res, np.nan)]))
    return res, Cbar, state
