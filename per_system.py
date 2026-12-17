"""Reading one foundation batch as the several systems it actually holds.

The walkers of a foundation batch are laid out in contiguous blocks, system i
owning ``[i * M, (i + 1) * M)`` for ``M = N_mc // n_systems`` -- that is how
``combine_systems`` concatenates the per-system couplings, and the Markov chain
never reorders walkers, so the layout holds for the whole run.  Everything here
rests on that:

``PerSystemEnergy``  the energy estimator ``train`` takes, which is the default
                     |psi|^2 one plus a per-system breakdown reported through
                     the metrics channel (printed every step, and picked up by
                     ``CheckpointRun`` for the per-system energy curves).  It can
                     also drop named systems from the gradient while leaving them
                     in the batch -- see ``exclude``.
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


@functools.partial(jax.jit, static_argnums=(1, 2))
def _flatten_blocks(E_L, n_systems, excluded):
    """``E_L`` with each excluded system's block replaced by that block's own mean.

    This is how a system is dropped from the *gradient* without being dropped from
    the batch.  ``tachys.optimizer._center_eloc`` centres a FoundationState's local
    energies per system (``grouped_mean`` over ``system_ids``), so a block that is
    already constant centres to zero and contributes nothing to the force vector
    ``eps = 2 conj(E_L - <E_L>_block) / sqrt(N_mc)``.  Up to the rounding of a mean
    over identical values, of order 1e-16 of E, that is exact.

    What it does NOT do is remove those walkers from the metric: ``compute_ntk``
    still sees their rows, so the update is the SR solution of a force with no
    component from them, preconditioned by the whole batch's NTK.  tachys refuses
    per-walker ``weights`` on a FoundationState, which would be the other way, and
    the blocks have to stay in the batch regardless -- dropping one would change
    ``foundation_sbp.standardiser`` (and so what every *other* system's conditioning
    vector means) and would not match the checkpointed sampler state.
    """
    blocks = jnp.reshape(E_L, (n_systems, -1))
    frozen = jnp.broadcast_to(jnp.mean(blocks, axis=-1, keepdims=True), blocks.shape)
    drop = jnp.asarray([i in excluded for i in range(n_systems)])[:, None]
    return jnp.reshape(jnp.where(drop, frozen, blocks), E_L.shape)


class PerSystemEnergy:
    """``train``'s estimator protocol: the plain expectation, plus a per-system split.

    ``estimator(keys, H, wf, state, log_amps) -> (state, E_L, None, e_mean, e2_mean, metrics)``

    With ``exclude`` empty the returned moments are exactly
    ``compute_expectation``'s, so training is bit-for-bit what it would be with
    ``estimator=None``; only ``metrics`` is added.  It holds ``E{i}``, system i's
    energy per site, which ``train`` prints on every line and passes to the run
    logger, and ``V{i}``, its variance per site, which the logger needs for the
    per-system energy curves.

    ``exclude`` is a set of system indices to leave out of the gradient while
    keeping them in the batch (see ``_flatten_blocks``).  Their walkers are still
    sampled and their energies still reported -- the curve of an excluded system
    goes on being written, which is what makes it readable as the diagnostic it is
    -- but the optimizer no longer descends them.  The batch-wide energy and
    variance returned to ``train`` are then means over the systems that are
    actually being trained, so that the run's own curve says what it is minimising;
    the per-system metrics are always the true ones.
    """

    def __init__(self, n_systems, Ns, variance=True, exclude=()):
        self.n_systems = n_systems
        self.Ns = Ns
        self.variance = variance
        self.exclude = tuple(sorted(set(int(i) for i in exclude)))
        if any(not 0 <= i < n_systems for i in self.exclude):
            raise ValueError(f"exclude={self.exclude} out of range for {n_systems} systems")
        if len(self.exclude) >= n_systems:
            raise ValueError("exclude leaves no system to train on")
        self.kept = np.array([i for i in range(n_systems) if i not in self.exclude])

    def __call__(self, keys, H, wf, state, log_amps):
        E_L, e_mean, e2_mean = compute_expectation(H, wf, state, log_amps)
        e, e2 = _block_moments(E_L, self.n_systems)
        e, e2 = np.asarray(e), np.asarray(e2)
        metrics = {f"E{i}": float(e[i]) / self.Ns for i in range(self.n_systems)}
        if self.variance:
            metrics.update({f"V{i}": float(e2[i] - e[i] ** 2) / self.Ns
                            for i in range(self.n_systems)})
        if self.exclude:
            E_L = _flatten_blocks(E_L, self.n_systems, self.exclude)
            # the batch mean over the trained systems only; every block is the same
            # width, so the plain mean over the kept blocks is that mean
            e_mean = jnp.asarray(e[self.kept].mean())
            e2_mean = jnp.asarray(e2[self.kept].mean())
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


def measurement_state(state, couplings_row, n_mc, occupations=None):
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

    ``occupations``, if given, are used instead of the batch's -- the stacked snapshots
    of one system's own block in run_fnqs's batch layout, already equilibrated for it.
    """
    occupations = state.occupations if occupations is None else occupations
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
