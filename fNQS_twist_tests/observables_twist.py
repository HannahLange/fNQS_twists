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
import jax.numpy as jnp

from observables import _fresh_samples, _save, _stats

from tachys.lattice.foundation.operators import combine_systems
from tachys.lattice.operator.local_estimator import compute_expectation

from hamiltonian import current_operator, hubbard_square_twisted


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
    H = combine_systems([hubbard_square_twisted(L1, twist)], N_mc)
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
    -- and its error is ``sqrt(var / N_mc)``, as everywhere else here.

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
        J = combine_systems([current_operator(L1, twist, axis)], N_mc)
        mean, var = _expectation(J, state, wf, log_amps)
        means.append(float(mean))
        variances.append(float(var))

    res = np.array(means + variances + [float(N_mc)])
    _save(run, ext, "current", filename, jnp.asarray(res))
    errs = [np.sqrt(max(v, 0.0) / N_mc) for v in variances]
    print(f"  dE/dtheta = ({means[0]:+.5f} +- {errs[0]:.5f}, "
          f"{means[1]:+.5f} +- {errs[1]:.5f})   ({N_mc} chains)", flush=True)
    return res, None, state
