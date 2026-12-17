"""Reading one foundation batch as the several systems it actually holds.

The walkers of a foundation batch are laid out in contiguous blocks, system i
owning ``[i * M, (i + 1) * M)`` for ``M = N_mc // n_systems`` -- that is how
``combine_systems`` concatenates the per-system couplings, and the Markov chain
never reorders walkers, so the layout holds for the whole run.  Everything here
rests on that:

``PerSystemEnergy``  the energy estimator ``train`` takes, which is the default
                     |psi|^2 one plus a per-system breakdown reported through
                     the metrics channel (printed every step, and picked up by
                     ``CheckpointRun`` for the per-system energy curves).
``measurement_state`` the whole batch on one system, for measuring that system
``system_state``     block i of a batch, as a one-system state the unmodified
                     ``NQS/observables.py`` can measure.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np

from tachys.lattice.operator.local_estimator import compute_expectation


@functools.partial(jax.jit, static_argnums=(1,))
def _block_moments(E_L, n_systems):
    """Per-system <E_L> and <|E_L|^2> of a block-contiguous batch, (n_systems,) each."""
    blocks = jnp.reshape(E_L, (n_systems, -1))
    return jnp.mean(jnp.real(blocks), axis=-1), jnp.mean(jnp.abs(blocks) ** 2, axis=-1)


class PerSystemEnergy:
    """``train``'s estimator protocol: the plain expectation, plus a per-system split.

    ``estimator(keys, H, wf, state, log_amps) -> (state, E_L, None, e_mean, e2_mean, metrics)``

    The returned moments are exactly ``compute_expectation``'s, so training is
    bit-for-bit what it would be with ``estimator=None``; only ``metrics`` is
    added.  It holds ``E{i}``, system i's energy per site, which ``train`` prints
    on every line and passes to the run logger, and ``V{i}``, its variance per
    site, which the logger needs for the per-system energy curves.
    """

    def __init__(self, n_systems, Ns, variance=True):
        self.n_systems = n_systems
        self.Ns = Ns
        self.variance = variance

    def __call__(self, keys, H, wf, state, log_amps):
        E_L, e_mean, e2_mean = compute_expectation(H, wf, state, log_amps)
        e, e2 = _block_moments(E_L, self.n_systems)
        e, e2 = np.asarray(e), np.asarray(e2)
        metrics = {f"E{i}": float(e[i]) / self.Ns for i in range(self.n_systems)}
        if self.variance:
            metrics.update({f"V{i}": float(e2[i] - e[i] ** 2) / self.Ns
                            for i in range(self.n_systems)})
        return state, E_L, None, e_mean, e2_mean, metrics


def system_state(state, i, n_mc_per_system):
    """Block i of a foundation batch, as a batch of one system.

    Every data leaf is sliced -- occupations, couplings and ids alike -- and the
    result is relabelled as a single-system state (``system_ids`` all zero,
    ``n_systems = 1``) so that any per-system centring downstream is consistent
    with what the slice actually contains.  The wavefunction still reads the same
    ``system_couplings``, so it evaluates system i's ansatz, which is the point.
    """
    block = slice(i * n_mc_per_system, (i + 1) * n_mc_per_system)
    return state.replace(
        occupations=state.occupations[block],
        system_couplings=state.system_couplings[block],
        system_ids=jnp.zeros(n_mc_per_system, dtype=state.system_ids.dtype),
        n_systems=1,
    )


def measurement_state(state, couplings_row, n_mc):
    """The whole batch put on one system, for measuring that system's observables.

    ``system_state`` hands a system the block of the batch it was trained on,
    which is ``N_mc / n_systems`` chains.  This instead relabels *every* chain as
    the one system, so each parameter point is measured on the full ``N_mc`` --
    the error of every observable is ``sqrt(var / chains)``, and a sweep that is
    wide enough to be interesting is exactly the one whose blocks are too thin.

    The occupations are reused as starting configurations only: most of them were
    equilibrated against a *different* system's |psi|^2, so the caller must burn
    the chains in against this one before measuring.  They are tiled or truncated
    if ``n_mc`` is not the batch width.
    """
    occupations = state.occupations
    if n_mc != occupations.shape[0]:
        reps = -(-n_mc // occupations.shape[0])
        occupations = jnp.tile(occupations, (reps,) + (1,) * (occupations.ndim - 1))[:n_mc]
    row = jnp.asarray(couplings_row, dtype=state.system_couplings.dtype)
    return state.replace(
        occupations=occupations,
        system_couplings=jnp.broadcast_to(row, (n_mc, row.shape[-1])),
        system_ids=jnp.zeros(n_mc, dtype=state.system_ids.dtype),
        n_systems=1,
    )
