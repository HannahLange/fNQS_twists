"""The two observables that need the twist: the energy, and ``dE/dtheta``.

Everything else a run measures -- densities, spin and pair correlations, the
hole-resolved maps, <T_d> -- is twist-blind and is taken straight from
``observables.py``: it reads occupations and amplitude
ratios, both of which the twist leaves alone.  What cannot be reused is anything
built from a *hopping amplitude*, because that is exactly what the twist changes:

* ``calculate_energy`` builds ``hamiltonian.hubbard_square_pbc``, the
  untwisted operator.  ``calculate_twist_energy`` below builds
  ``hamiltonian.hubbard_square_twisted`` instead; it writes the same file, with
  the same layout, so the plotting reads it unchanged.
* ``calculate_bondkinetic`` and ``calculate_paircond`` measure
  ``<c^dag_i c_j + h.c.>`` without the Peierls phase.  At a twist that is not the
  bond energy (which is ``-2t Re(e^{i phi} <c^dag_j c_i>)``) and it is not the
  current either; it is half of each.  They are therefore *not* in the run's
  observable set -- see ``run_fnqs_k.OBSERVABLES``.

The new quantity is the current.  By Hellmann-Feynman the exact ground state has

    dE/dtheta_a = <dH/dtheta_a>,

which ``hamiltonian.current_operator`` is: the slope of the dispersion that the
twist resolves, measured on one state rather than by differencing two runs.  For
a variational state the identity is not exact -- it holds to first order in the
error of the state -- so the two ways of getting the slope, the operator here and
a finite difference of the measured E(theta) across the batch, are *different*
estimators, and their disagreement is a diagnostic.  ``fNQS_k/plot_fnqs_k.py`` draws
both, and ``stiffness.py`` fits each.
"""
import numpy as np
import jax
import jax.numpy as jnp
from jax import shard_map
from jax.sharding import PartitionSpec as P

from observables import _fresh_samples, _save, _stats

from tachys.lattice.foundation.operators import combine_systems
from tachys.lattice.operator.local_estimator import compute_expectation
from tachys.parallel import mesh
from tachys.utils import _cast_floating_to

from hamiltonian import current_operator, hubbard_square_twisted, lattice_dims


def _expectation(operator, state, wf, log_amps):
    """<O> and Var(O_L) of one operator on the measurement batch."""
    out = compute_expectation(operator, wf, state, log_amps)
    O_L = out[0] if isinstance(out, tuple) else out
    return _stats(jnp.asarray(O_L).reshape(-1))


def calculate_twist_energy(L1, L2, state, wf, action, key, filename, ext="", run="", nsweeps=1,
                           twist=None):
    """E/N and Var(E_loc)/N of the *twisted* Hamiltonian, on the measurement chains.

    The twisted counterpart of ``observables.calculate_energy``, and it
    writes that function's file: ``results/energy_meas_<filename>.npy`` holding
    ``[E/N, Var(E_loc)/N, N_mc]``, per site in both cases, with the walker count
    stored so that the error ``sqrt(Var/N / N_mc) * sqrt(N)`` is recoverable from
    the file alone.

    The energy curves a run writes during training are a convergence
    diagnostic measured on one twist's block of each step's batch; this is the
    number to quote, measured once on the full measurement batch with a Monte
    Carlo error of its own.
    """
    if twist is None:
        raise ValueError("calculate_twist_energy needs the Twist to build its Hamiltonian")
    state, log_amps = _fresh_samples(state, wf, action, key, nsweeps)
    N = state.lattice.Ns
    N_mc = state.occupations.shape[0]
    H = combine_systems([hubbard_square_twisted((L1, L2), twist)], N_mc)
    mean, var = _expectation(H, state, wf, log_amps)

    res = np.array([float(mean) / N, float(var) / N, float(N_mc)])
    _save(run, ext, "energy_meas", filename, jnp.asarray(res))
    err = float(np.sqrt(max(float(var), 0.0) / N_mc)) / N
    print(f"  E/N = {res[0]:+.6f} +- {err:.6f}   Var(E_loc)/N = {res[1]:.4f}"
          f"   ({N_mc} chains)", flush=True)
    return res, None, state


def calculate_current(L1, L2, state, wf, action, key, filename, ext="", run="", nsweeps=1,
                      twist=None):
    """``<dH/dtheta_x>`` and ``<dH/dtheta_y>``: the slope of E(theta), per twist.

    Saves ``[dE/dtheta_x, dE/dtheta_y, var_x, var_y, N_mc]`` to
    ``results/current_<filename>.npy``.  The derivative is per radian and for the
    whole lattice, not per site -- divide by ``L1 * L2`` for the current density
    -- and its error is ``sqrt(var / N_mc)``, as everywhere else here.  ``L1`` is
    Lx and ``L2`` Ly, so on a rectangle theta_x is spread over Lx bonds and theta_y
    over Ly.

    Both components are always measured, including the one that is zero by
    symmetry: that zero is the cheapest check there is that the twist went in
    along the axis the run thinks it did.
    """
    if twist is None:
        raise ValueError("calculate_current needs the Twist to build its operator")
    state, log_amps = _fresh_samples(state, wf, action, key, nsweeps)
    N_mc = state.occupations.shape[0]

    means, variances = [], []
    for axis in (0, 1):
        J = combine_systems([current_operator((L1, L2), twist, axis)], N_mc)
        mean, var = _expectation(J, state, wf, log_amps)
        means.append(float(mean))
        variances.append(float(var))

    res = np.array(means + variances + [float(N_mc)])
    _save(run, ext, "current", filename, jnp.asarray(res))
    errs = [np.sqrt(max(v, 0.0) / N_mc) for v in variances]
    print(f"  dE/dtheta = ({means[0]:+.5f} +- {errs[0]:.5f}, "
          f"{means[1]:+.5f} +- {errs[1]:.5f})   ({N_mc} chains)", flush=True)
    return res, None, state


# --------------------------------------------------------------------------- #
#  The *full* dE/dtheta: Hellmann-Feynman plus the response of the state       #
# --------------------------------------------------------------------------- #
#
# ``calculate_current`` measures <dH/dtheta>, which is dE/dtheta only for an
# eigenstate.  For a variational state the exact derivative of the energy along
# the family actually used is
#
#     dE/dtheta = <dH/dtheta>  +  2 Re < (O_theta - <O_theta>)* (E_loc - E) >,
#     O_theta(x) = d log psi(x; theta) / d theta,
#
# and in a flux run the second term is not small by assumption: the network is
# *conditioned* on the twist (``twist.Twist.couplings``), so psi depends on theta
# explicitly and the response term is exactly the gap between the Hellmann-Feynman
# current and the slope of the measured E(theta) curve.  It vanishes identically
# where E_loc is constant, i.e. for an eigenstate, which is the zero-variance
# statement behind Hellmann-Feynman in the first place.
#
# The derivative of log psi is taken with forward-mode AD along one tangent -- the
# conditioning vector's own derivative, which is analytic -- so it costs about one
# extra forward pass and no Jacobian is ever formed.  Note what is *not* here: the
# optimizer's path, dp/dtheta.  A conditioned network has no such path (one set of
# parameters serves every twist), and for per-twist runs that term is zero at a
# stationary point and inaccessible otherwise.

def dcouplings_dtheta(twist, L, axis, channel="charge", conditioning="flux",
                      n_couplings=None):
    """``dc/dtheta_axis``: the tangent of the conditioning vector, analytically.

    ``c`` is ``twist.Twist.couplings`` and the derivative is with respect to the
    twist **in radians**, so that it pairs with ``current_operator``, which is also
    per radian.  Mind the two conversions that live in ``twist.py``: ``theta`` is
    stored in units of pi, and the conditioning is built from the *bond* flux
    ``phi_a = theta_a / L_a``.  ``L`` is an int or ``(Lx, Ly)``; on a rectangle the
    chain-rule factor is the side along ``axis``.

        'flux'   c = (cos phi_x, sin phi_x, cos phi_y, sin phi_y, cos phi_sx, ...)
                 dc/dtheta_a = (-sin phi_a, cos phi_a) / L_a in that axis' slot
        'angle'  c = (theta_x/pi, theta_y/pi, theta_sx/pi, theta_sy/pi)
                 dc/dtheta_a = 1/pi in that slot

    ``channel`` picks which twist is differentiated, exactly as in
    ``hamiltonian.current_operator``: 'charge' moves both species together (slots
    0..3 of the flux vector), 'spin' moves them oppositely (slots 4..7).
    """
    if axis not in (0, 1):
        raise ValueError(f"axis must be 0 (x) or 1 (y), got {axis!r}")
    if channel not in ("charge", "spin"):
        raise ValueError(f"channel must be 'charge' or 'spin', got {channel!r}")
    c = np.asarray(twist.couplings(L, conditioning), dtype=np.float64)
    tangent = np.zeros_like(c)
    if conditioning == "flux":
        L_axis = lattice_dims(L)[axis]
        flux = twist.flux(L) if channel == "charge" else twist.spin_flux(L)
        slot = (0 if channel == "charge" else 4) + 2 * axis
        tangent[slot] = -np.sin(flux[axis]) / L_axis
        tangent[slot + 1] = np.cos(flux[axis]) / L_axis
    elif conditioning == "angle":
        tangent[(0 if channel == "charge" else 2) + axis] = 1.0 / np.pi
    else:
        raise ValueError(f"conditioning must be 'flux' or 'angle', got {conditioning!r}")
    if n_couplings is not None and len(tangent) != n_couplings:
        raise ValueError(
            f"the model was built for {n_couplings} couplings per system but this "
            f"twist's conditioning vector has {len(tangent)}; the run's `conditioning` "
            f"is not {conditioning!r}")
    return tangent


def _dlogpsi(wf, state, tangent):
    """``d log psi / d theta`` per walker, by one forward-mode pass along `tangent`.

    `tangent` is ``dc/dtheta`` for one twist, broadcast over the batch: every walker
    of a flux run carries its own conditioning row, and in a batch of several twists
    the rows differ -- which is why the caller measures one twist's block at a time,
    exactly as the energy is measured.

    Sharding and the float cast mirror ``tachys.experimental.fidelity.log_amplitudes``:
    this evaluates the same network on the same walkers, only along a tangent.
    """
    def _body(wf, state, tangent):
        wf, state = _cast_floating_to((wf, state), wf.dtype)
        couplings = state.system_couplings
        tan = jnp.broadcast_to(jnp.asarray(tangent, dtype=couplings.dtype),
                               couplings.shape)

        def logpsi(c):
            return wf.apply_fn(wf.params, state.replace(system_couplings=c))

        _, O = jax.jvp(logpsi, (couplings,), (tan,))
        return jnp.asarray(O, dtype=jnp.complex128)

    return shard_map(_body, mesh=mesh, in_specs=(P(), P('i'), P()), out_specs=P('i'),
                     check_vma=False)(wf, state, jnp.asarray(tangent))


def calculate_current_full(L1, L2, state, wf, action, key, filename, ext="", run="",
                           nsweeps=1, twist=None, channel="charge",
                           conditioning="flux"):
    """The full ``dE/dtheta``, with its two contributions stored separately.

    Measures, for both axes, on one batch:

        J_hf = <dH/dtheta_a>                                   (Hellmann-Feynman)
        R    = 2 Re < (O_theta - <O_theta>)* (E_loc - E) >     (state response)

    and ``dE/dtheta_a = J_hf + R``.  The two are kept apart in the file rather than
    added: their sum is the derivative of the variational curve, while J_hf alone is
    what Hellmann-Feynman would give, and the *difference between them* is the
    convergence diagnostic -- a run whose R is comparable with its J_hf has not
    converged that twist, whatever its energy curve looks like.

    O_theta is centred before the covariance.  It does not change the mean --
    <E_loc - E> = 0 by construction -- and it takes the leading noise out, which
    matters because O_theta is the larger of the two factors near theta = 0.

    Saves to ``results/current_full_<filename>.npy``::

        [J_hf_x, J_hf_y, R_x, R_y,
         var_hf_x, var_hf_y, var_R_x, var_R_y,
         E, var_E, N_mc]

    per radian and for the whole lattice, as ``calculate_current`` is, with every
    error recoverable as ``sqrt(var / N_mc)``.  ``var_R`` is the variance of the
    per-walker estimator ``2 Re[(O - <O>)* (E_loc - E)]``, whose mean is R; E is
    subtracted from the same batch, so that error is very slightly optimistic in the
    usual way of a covariance estimated on its own sample.

    ``channel`` and ``conditioning`` must be the run's own: the first picks the
    charge or the spin twist (as in ``hamiltonian.current_operator``), the second
    says how the twist was handed to the network, and a mismatch is caught by the
    length of the conditioning vector rather than quietly differentiated along the
    wrong direction.
    """
    if twist is None:
        raise ValueError("calculate_current_full needs the Twist to build its operator")
    state, log_amps = _fresh_samples(state, wf, action, key, nsweeps)
    N_mc = state.occupations.shape[0]
    # .shape, not np.asarray(...).shape: system_couplings is a (N_mc, n_couplings)
    # array sharded over every process, and asking numpy for it fetches the whole
    # thing to this host -- which a multi-process run cannot do and dies trying.
    # The shape is metadata and needs no fetch.
    n_couplings = int(state.system_couplings.shape[-1])

    # the local energy of this twist's own Hamiltonian, per walker: the same object
    # calculate_twist_energy averages, kept unsummed for the covariance below
    H = combine_systems([hubbard_square_twisted((L1, L2), twist)], N_mc)
    out = compute_expectation(H, wf, state, log_amps)
    E_loc = jnp.asarray(out[0] if isinstance(out, tuple) else out).reshape(-1)
    E = jnp.mean(E_loc)
    dE = E_loc - E

    hf_means, hf_vars, resp_means, resp_vars = [], [], [], []
    for axis in (0, 1):
        J = combine_systems([current_operator((L1, L2), twist, axis, channel=channel)],
                            N_mc)
        mean, var = _expectation(J, state, wf, log_amps)
        hf_means.append(float(mean))
        hf_vars.append(float(var))

        tangent = dcouplings_dtheta(twist, (L1, L2), axis, channel=channel,
                                    conditioning=conditioning, n_couplings=n_couplings)
        O = _dlogpsi(wf, state, tangent).reshape(-1)
        r = 2.0 * jnp.real(jnp.conj(O - jnp.mean(O)) * dE)
        mean, var = _stats(r[None, :])
        resp_means.append(float(mean[0]))
        resp_vars.append(float(var[0]))

    E_mean, E_var = _stats(E_loc[None, :])
    res = np.array(hf_means + resp_means + hf_vars + resp_vars
                   + [float(E_mean[0]), float(E_var[0]), float(N_mc)])
    _save(run, ext, "current_full", filename, jnp.asarray(res))

    def err(v):
        return float(np.sqrt(max(float(v), 0.0) / N_mc))

    for axis, name in enumerate("xy"):
        total = hf_means[axis] + resp_means[axis]
        print(f"  dE/dtheta_{name} = {total:+.5f}   "
              f"= HF {hf_means[axis]:+.5f} +- {err(hf_vars[axis]):.5f}   "
              f"+ response {resp_means[axis]:+.5f} +- {err(resp_vars[axis]):.5f}",
              flush=True)
    return res, None, state


def check_dlogpsi(L, twist, state, wf, axis=0, channel="charge", conditioning="flux",
                  delta=1e-4):
    """``(jvp, finite difference, max |jvp - fd|)`` of ``d log psi / d theta``.

    The one piece of ``calculate_current_full`` that is new machinery rather than
    physics is the tangent: the chain through ``theta`` in units of pi, the bond
    flux ``theta/L``, and the standardiser inside the model.  A sign or a factor L
    there would pass every other check in this file silently, so this compares the
    forward-mode derivative with a central difference of ``log psi`` itself, taken
    by handing the network the conditioning vector of the twists at ``theta +- delta``
    (radians) on the *same* walkers.  Agreement to ~delta^2 says the tangent is right.

    It samples nothing and changes nothing; call it once on a loaded checkpoint.
    SINGLE PROCESS ONLY: it pulls per-walker arrays to the host to compare them, which
    is exactly what a multi-process run cannot do.  Run it on one task.
    """
    import dataclasses

    def shifted(sign):
        step = sign * delta / np.pi          # Twist stores theta in units of pi
        field = (("theta_x", "theta_y") if channel == "charge"
                 else ("theta_sx", "theta_sy"))[axis]
        moved = dataclasses.replace(twist, **{field: getattr(twist, field) + step})
        return np.asarray(moved.couplings(L, conditioning), dtype=np.float64)

    tangent = dcouplings_dtheta(twist, L, axis, channel=channel,
                               conditioning=conditioning)
    jvp = np.asarray(_dlogpsi(wf, state, tangent)).reshape(-1)

    def logpsi_at(c):
        rows = jnp.broadcast_to(jnp.asarray(c, dtype=state.system_couplings.dtype),
                                state.system_couplings.shape)
        return np.asarray(wf.apply_fn(wf.params, state.replace(system_couplings=rows)))

    fd = (logpsi_at(shifted(+1)) - logpsi_at(shifted(-1))) / (2.0 * delta)
    gap = float(np.max(np.abs(jvp - fd.reshape(-1))))
    print(f"  d log psi / d theta_{'xy'[axis]} ({channel}): "
          f"max |jvp - finite difference| = {gap:.3e}  "
          f"(scale |jvp| ~ {float(np.max(np.abs(jvp))):.3e}, delta = {delta:g})",
          flush=True)
    return jvp, fd.reshape(-1), gap
