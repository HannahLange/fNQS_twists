"""Ground state of the extended t-t'-t_n-U-V Hubbard model with a *foundation* SBP
wavefunction: one network, trained at once on a batch that mixes several
Hamiltonians and tells them apart by the couplings it is conditioned on.

This is ``NQS/run_nqs.py`` with the single system replaced by a list of them.  The
mode chooses what the batch varies:

    --mode hopping  the hoppings t' and t_n together  (U, t, V, V^d fixed)
    --mode V        the isotropic interaction V       (V^d = 0, hoppings fixed)
    --mode Vd       the d-wave interaction V^d        (V   = 0, hoppings fixed)
    --mode U        the on-site interaction U alone   (V = V^d = 0, hoppings fixed)
    --mode UV       U and the isotropic V together, as a plane
    --mode UVd      U and the d-wave V^d together, as a plane
    --mode flux     a small boundary twist theta, at ONE fixed point of the phase
                    diagram: the superfluid stiffness (see below)

The two interactions get a foundation model each rather than sharing one batch:
at the attractive sign they are not the same physics -- on the torus V < 0 phase-
separates where V^d < 0 does not -- so a single network covering both would have
to carry two unrelated phases and interpolate across the boundary between them.
The hoppings do share a batch, as t' and t_n deform the same state continuously.
U shares a batch with either one: U/t is already a component of the conditioning
vector, and raising U does not move the system across the boundary that keeps V
and V^d apart, so ``UV`` and ``UVd`` stay one phase each just as ``V`` and ``Vd``
do.  ``U`` on its own is the cheapest of the sweeps and the natural baseline to
read the others against.

A mode's parameters are swept over ``--values_a`` (and ``--values_b``, for the
two-parameter ``hopping``, ``UV`` and ``UVd`` modes), combined by ``--grid``
('axes': one parameter off zero at a time, baseline included; 'product'; 'zip').
Each mode has its own default grid (hamiltonian.DEFAULT_GRID): 'axes' for the
hopping and neighbour-interaction sweeps, 'zip' for ``U`` (the value list taken
literally) and 'product' for ``UV``/``UVd`` (the full plane).  'axes' is *refused*
for a mode that varies U, since it would insert the U = 0 free model into the
batch.  A run that sweeps U names no single U, so its states/ directory drops the
``_U...`` part of the stem.

Every system gets ``--N_mc_per_system`` walkers, so the batch is ``n_systems *
N_mc_per_system`` chains wide and ``combine_systems`` gives the Hamiltonian one
coupling column per chain.

What is shared and what is not follows ``tachys.lattice.ansatz.rbm_foundation``:
the pairing head is system-independent, the transformer trunk is modulated by the
couplings (see ``foundation_sbp``).

There is ONE network, so there is ONE directory under states/, named for the run,
and everything the run produces lives in it:

    states/fNQS_<mode>_L..._Ne..._U..._t..._<arch>/
        checkpoints/              the shared model -- one checkpoint, replaced
                                  every 10 steps, never a step-numbered series
        energy.npy                the total: the batch-wide curve the optimizer
                                  descends, (step, E/N, Var(E)/N)
        energy_<parameters>.npy   one per system, same three columns, named by
                                  that system's parameters, e.g.
                                  energy_U8.0_t1.0_tp0.0_tn0.0_Vd-1.0.npy
        foundation.json           what the batch was: the systems, their file
                                  stems, their energy files, their couplings

The observables live outside the model directory, grouped by the network that
produced them and then by observable:

    results/<model directory name>/<obs>/<obs>_<per-system stem>.npy

e.g. results/fNQS_V_L8_Ne56_U8.0_t1.0_Nmc736_sbp16_4_6_lr0.005/density/.  The file
names are still run_nqs.py's, so plot_nqs.py parses them unchanged; only the two
directory levels are new.  They matter because a stem carries the *system*, not the
sweep: a V and a Vd sweep share their V = 0 member, and in one flat directory the
second run silently overwrote the first's baseline.  ``plot_fnqs.py`` reads
foundation.json to pair each stem with its curve in here.

so ``NQS/plot_nqs.py --results fNQS/results --states fNQS/states`` reads a
foundation run with no changes at all, and its panels sit beside the
single-system runs'.

    python run_fnqs.py --L 8 --Ne 56 --mode V       --values_a -1 -0.75 -0.5 -0.25
    python run_fnqs.py --L 8 --Ne 56 --mode Vd      --values_a -1 -0.75 -0.5 -0.25
    python run_fnqs.py --L 8 --Ne 56 --mode hopping --values_a -0.2 0.2 --values_b -0.5 0.5
    python run_fnqs.py --L 8 --Ne 56 --mode U       --values_a 2 4 6 8 10 12
    python run_fnqs.py --L 8 --Ne 56 --mode UV      --values_a 4 6 8 10 \\
                                                    --values_b 0 -0.25 -0.5 -0.75 -1

The stiffness: --mode flux
--------------------------
``--mode flux`` is the odd one out, and deliberately so.  The three sweeps above
vary a *coupling* and ask how the state changes; this one holds the Hamiltonian
fixed -- ``--U --t --tprime --tn --V --Vd`` name one point and every member of the
batch is that point -- and varies the **boundary twist** instead,

    psi(r + L e_x) = e^{i theta_x} psi(r),

put in as a uniform vector potential (``hamiltonian.hubbard_square_twisted``:
Peierls phase ``theta/L`` on every bond, so ``[H, T_d] = 0`` is untouched).  The
energy a small twist costs is the superfluid stiffness,

    E(theta) = E(0) + 1/2 (d2E/dtheta2) theta^2,   rho_s = L^2 (d2E/dtheta2) / N,
    m*/m = n / rho_s,

and ``stiffness.py`` fits it -- in practice off the *slope of the current*
``<dH/dtheta>``, which is the same number with a far smaller error bar.

Two things come with it.  The wavefunction is **complex**: a twisted Hamiltonian
has a current in its ground state and a real state cannot carry one, so
``foundation_sbp.twisted_foundation_sbp`` adds a zero-initialised phase head and
the optimizer runs in ``mode="complex"``.  And the run is **warm started**:
``--from_phase_diagram RUN --at 'tprime=0.0,tn=0.5'`` takes the state a trained
sweep already learned at that point and folds its FiLM conditioning into the bias
(``warmstart.py``), so at step 0 every twist *is* that trained state and the steps
here go into the flux response alone.  Training from noise instead is allowed but
rarely what you want: the stiffness is a small difference between large energies.

A twist run measures only ``energy`` and ``current``: E(theta) and dE/dtheta are what
the stiffness is fitted from, and a correlation function at a small twist is the same
one the untwisted sweep already has.  ``--measure_groups`` asks for more if a question
ever needs it (``TWIST_DEFAULT_GROUPS``).

    python run_fnqs.py --L 8 --Ne 50 --U 8 --t 1 --tprime 0.2 --mode flux \\
        --n_twist 3 --flux_max 0.05 \\
        --from_phase_diagram states/fNQS_hopping_L8_Ne50_U8.0_t1.0_Nmc64_sbp16_4_6_lr0.005 \\
        --at 'tprime=0.2,tn=0.0'
    python stiffness.py

Rectangles: --Lx/--Ly
---------------------
``--Lx 8 --Ly 10`` replaces ``--L`` for an Lx x Ly torus (sites s = y Lx + x, as
tachys' ``square(shape=(Lx, Ly))`` orders them).  Everything named after the lattice
says ``L8x10`` where a square says ``L8``, so no square run changes its name.  The
twist is spread over the bonds that wind around its own direction: theta_x / Lx on
every x bond, theta_y / Ly on every y bond, and the network is conditioned on those
two bond fluxes.

On a rectangle the x and y stiffnesses are different numbers, so a flux run twists
both: ``--flux_axes xy`` (the default when Lx != Ly) puts the window along x and along
y in ONE batch -- (delta, 0) and (0, delta), sharing theta = 0 -- so one network learns
both responses.  ``current`` and ``current_full`` measure dE/dtheta_x and dE/dtheta_y
at every twist, and ``stiffness.py`` fits each axis on its own cut,
rho_s^a = (L_a^2 / N) d2E/dtheta_a^2.  The run directory carries ``_twxy``.

    python run_fnqs.py --Lx 8 --Ly 10 --Ne 64 --U -4 --mode flux --n_twist 3 \\
        --flux_max 0.05 --from_phase_diagram states/fNQS_U_L8x10_Ne64_... --at 'U=-4.0'
"""
import argparse
import dataclasses
import fnmatch
import json
import os

import numpy as np
import jax
import jax.numpy as jnp

from tachys.lattice.bond_exchange import BondExchange
from tachys.lattice.fermions.fermion_state import init_config_spinful
from tachys.lattice.foundation.foundation_state import FermionFoundationState
from tachys.lattice.foundation.operators import combine_systems, extract_system_couplings
from tachys.lattice.lattice_database import square
from tachys.montecarlo import sample
from tachys.wavefunction import WaveFunction
from tachys.optimizer import MARCH
from tachys.ground_state_training import train
from tachys.checkpoint import get_last_step, load_checkpoint
from tachys.parallel import MASTER, mesh, n_devices, rank
from jax.sharding import NamedSharding, PartitionSpec as P

#: chains per system when neither --N_mc_per_system nor --N_mc is given
DEFAULT_N_MC_PER_SYSTEM = 1024

from tachys_architectures import dwave_form_factor

import warmstart
from hamiltonian import (DEFAULT_GRID, MODES, TERM_GROUPS, System, build_systems, hubbard_square_pbc,
                         hubbard_square_twisted, lattice_name, required_terms)
from twist import FLUX_AXES, Twist, build_twists
from foundation_sbp import foundation_spin_token_sbp, twisted_foundation_sbp

#: the head this run's file stems are named after.  ``fNQS_det/run_fnqs_det.py``
#: reuses this whole script with a different output layer and sets it to "det", so
#: that a determinant run and an SBP run of the same mode can never share a stem
#: (the collision ``compare_runs.py`` was written to catch).
HEAD_TAG = "sbp"
from observables_twist import (calculate_current, calculate_current_full,
                               calculate_curvature, calculate_reweight,
                               calculate_twist_energy)
from per_system import PerSystemEnergy, measurement_state
from observables import (DIAGONAL_REPEATS, calculate_bondkinetic, calculate_densitycorrs,
                         calculate_energy,
                         calculate_holespinspincorrs, calculate_holeholespinspincorrs,
                         calculate_mixed, calculate_onsite_paircorrs, calculate_paircond,
                         calculate_paircorrs, calculate_spincorrs, calculate_spin_structure,
                         calculate_translation)

#: measurement group -> the function that writes it.  A run measures all of them;
#: --measure_only names a subset, so that an observable added after a run finished can
#: be measured on its checkpoint without retraining it and without rewriting the rest.
#: Insertion order is measurement order.
OBSERVABLES = {
    # E/N and Var(E_loc)/N on the measurement batch, not on the 1/n_systems block a
    # training step gives each point: the curves are a convergence diagnostic whose
    # error bar is the scatter of the optimization window, this one has a Monte Carlo
    # error and is measured on the same samples as everything below it
    "energy":        calculate_energy,
    "density":       calculate_densitycorrs,
    "holespin":      calculate_holespinspincorrs,
    "holeholespin":  calculate_holeholespinspincorrs,
    "spin":          calculate_spincorrs,
    "pair":          calculate_paircorrs,
    # <Delta_0^dag Delta_0>(R) with Delta_0 = c_up c_dn on ONE site: the attractive-U
    # order parameter, whose plateau gives the BCS gap Delta = |U| sqrt(P(R -> inf)).
    # Full map by default, at a third of a cheap `pair`; add it to a finished run with
    # --measure_only pair_onsite
    "pair_onsite":   calculate_onsite_paircorrs,
    # the two pieces of the bond kinetic energy: K_t and the density-assisted K_tn,
    # whose ratio is the measured t_eff / t of the t_n model
    "bonds":         calculate_bondkinetic,
    # the same two, resolved by how far apart a pair of dopants sits: the kinetic
    # energy a pair gives up by binding, which is what a ground state can say about
    # pair mobility
    "paircond":      calculate_paircond,
    # p(k) by the mixed estimator of arXiv:2511.07566 Eqs. 13-14, and with it the pair
    # wavefunction and the pair size.  The expensive one: leave it out of a sweep.
    "mixed":         calculate_mixed,
    # <T_d>: a check that the ansatz really is the exact K = 0 eigenstate it is built
    # to be. Cheap, and the thing a momentum projection would have needed to fail.
    "translation":   calculate_translation,
    # S(q) = <S_q . S_-q>/N of the full spin, per sample (S^z S^z over all pairs, the
    # spin flips from 4 origins).  Measured under --spin_apbc too, with the spin flips
    # dressed by their gauge phase.  Opt-in (OPT_IN): last in the order, and off by
    # default, so no existing run's RNG stream moves
    "szq":           calculate_spin_structure,
}

#: ``--mode flux``'s observable set: ``OBSERVABLES`` with the twist put back into
#: the two groups that are built from a *hopping amplitude*, and the current added.
#:
#: NOT here, deliberately: ``bonds`` and ``paircond``.  Both measure
#: ``<c^dag_i c_j + h.c.>`` without the Peierls phase, which at a twist is neither
#: the bond energy (``-2t Re(e^{i phi} <c^dag_j c_i>)``) nor the current but a
#: mixture of the two.  Measuring them would write files that look like the
#: untwisted ones and mean something else.  Everything that survives reads
#: occupations and amplitude ratios, which a gauge phase does not touch.
TWIST_OBSERVABLES = {
    # E/N and Var(E_loc)/N of the *twisted* Hamiltonian, on the measurement batch
    "energy":        calculate_twist_energy,
    # <dH/dtheta>: the slope of E(theta), which is what the twists are for
    "current":       calculate_current,
    # ... and the *full* dE/dtheta: that term plus the response of the conditioned
    # state to the twist, stored beside it rather than summed into it.  It repeats
    # the Hellmann-Feynman term, so it is `current` and more; ask for one or the
    # other.  Opt-in: `current` is what the finished flux runs carry and what
    # stiffness.py fits, and a default that changed under them would make two
    # vintages of run that cannot be read together
    "current_full":  calculate_current_full,
    # d2E/dtheta2 at the theta = 0 twist only (since 2026-12-22; the others skip it): the
    # derivative of current_full's estimator, on the same
    # kind of batch (observables_twist.calculate_curvature).  Opt-in, like current_full
    "curvature":     calculate_curvature,
    # E(theta_k) - E(0) for every twist of the run, on the theta = 0 member's own samples
    # reweighted by |psi_k / psi_0|^2: the energy differences without the independent
    # noise of separate batches (observables_twist.calculate_reweight).  Does its work at
    # the theta = 0 member only; the others skip it
    "reweight":      calculate_reweight,
    "density":       calculate_densitycorrs,
    "holespin":      calculate_holespinspincorrs,
    "holeholespin":  calculate_holeholespinspincorrs,
    "spin":          calculate_spincorrs,
    "pair":          calculate_paircorrs,
    "pair_onsite":   calculate_onsite_paircorrs,
    "mixed":         calculate_mixed,
    # <T_d> = 1 is the check that the gauge has not leaked into the ansatz: in the
    # Peierls gauge the state must stay an exact K = 0 eigenstate at every twist
    "translation":   calculate_translation,
    "szq":           calculate_spin_structure,
}

#: what a ``--mode flux`` run measures unless it is told otherwise: the energy and the
#: current, and nothing else.  A twist run exists to give E(theta) and dE/dtheta -- the
#: stiffness is fitted from those two and from nothing else in the set -- and every other
#: group is a correlation function at a twist nobody reads, paid for on the measurement
#: batch (8192 chains in job_stiffness.sh), where `mixed` and `pair` are the bulk of the
#: cost.  The rest of ``TWIST_OBSERVABLES`` stays defined and stays measurable: ask for it
#: with ``--measure_groups`` on a new run, or add it to a finished one with
#: ``--measure_only`` on its checkpoint.  ``translation`` is kept with them: it is the
#: check that the Peierls gauge has not leaked into the ansatz -- <T_d> must stay 1 at
#: every twist -- and it never evaluates the network, so it is nearly free.
TWIST_DEFAULT_GROUPS = ("energy", "current", "translation")

#: groups of ``TWIST_OBSERVABLES`` that need the ``Twist`` itself, to build their
#: twisted operator
NEEDS_TWIST = {"energy", "current", "current_full", "curvature", "reweight"}

#: groups that must be told how the twist was handed to the network, because they
#: differentiate *through* that encoding (see observables_twist.dcouplings_dtheta)
NEEDS_CONDITIONING = {"current_full", "curvature", "reweight"}

#: groups that need the System itself, to undo the t_n reparametrisation of
#: ``hamiltonian.effective_parameters`` when they report an effective hopping
NEEDS_SYSTEM = {"energy", "bonds", "paircond"}

#: groups a plain run does *not* measure, because they cost more than the rest put
#: together; ask for them with --measure_only on a finished run
EXPENSIVE = {"mixed"}

#: groups a sweep measures only when asked (--measure_only / --measure_groups), not
#: because they are expensive but because they were added after the production runs.
#: Empty since 2026-12-22: `szq` (the full-spin S(q)) is in the default set of every new
#: sweep.  It is measured last, so the groups before it keep their RNG stream
OPT_IN = set()

#: groups whose estimators are diagonal in the configuration basis, so that samples are
#: their only cost and --diagonal_repeats batches of them can be pooled.  The spin
#: groups do not qualify: 1/2 (S^+_i S^-_j + h.c.) needs amplitude ratios.
DIAGONAL = {"density"}

#: ``--spin_apbc``: the spin twist theta_s (units of pi) that makes the boundaries
#: antiperiodic, theta_up = +theta_s and theta_dn = -theta_s.  Gauge-equivalent to charge
#: APBC, but the up sea sits at +phi and the down sea at -phi, so the pairs are (k, -k)
#: and the displacement-indexed pairing kernel can build them (with an imaginary part).
SPIN_APBC = (1.0, 1.0)

#: groups that move one spin species alone (S^+S^-, bond amplitudes, ...).  Under the
#: spin APBC their estimators pick up e^{+-i phi.R}, so they are not measured; density,
#: on-site pairs, translation, the energy and the currents move nothing or an up-down
#: pair together and are unaffected.
#:
#: `pair` (extended s, d, p and its one-body slots) is NOT in this set since 2026-12-21:
#: it is measured with the Peierls phases dressed in (`observables.pair_dressing`,
#: ``bond_phase`` below), which makes it the gauge-covariant correlation.  Checked
#: against ED in two gauges of the same physics by check_spin_apbc_pair.py.
SPIN_APBC_GAUGE_DEPENDENT = {"holespin", "holeholespin", "spin", "bonds", "paircond",
                             "mixed"}


def spin_apbc_twist(system):
    """``system`` at the spin APBC, as the ``Twist`` its Hamiltonian is built from."""
    return Twist(system=system, theta_sx=SPIN_APBC[0], theta_sy=SPIN_APBC[1])


def spin_apbc_shell_gap(Lx, Ly, Ne, t, tprime):
    """The free single-particle gap at the Fermi level of one species at the spin APBC.

    Both species have the same spectrum (the down one is the mirror image), so this is
    the closed-shell gap of the whole state; 0 means an open shell."""
    m = Ne // 2
    kx, ky = np.meshgrid((2 * np.arange(Lx) - SPIN_APBC[0]) * np.pi / Lx,
                         (2 * np.arange(Ly) - SPIN_APBC[1]) * np.pi / Ly, indexing="ij")
    band = np.sort((-2.0 * t * (np.cos(kx) + np.cos(ky))
                    - 4.0 * tprime * np.cos(kx) * np.cos(ky)).ravel())
    return float(band[m] - band[m - 1])


# --------------------------------------------------------------------------- #
#  Run bookkeeping                                                            #
# --------------------------------------------------------------------------- #
class CheckpointRun:
    """Stand-in for a wandb run so that train() checkpoints to disk.

    ``NQS/run_nqs.py``'s CheckpointRun, extended for a batch of systems.  One
    network means one directory, and everything the run produces lives in it:

        energy.npy              the total: the batch-wide (step, E/N, Var(E)/N)
                                the optimizer actually descends
        energy_<parameters>.npy one per system, same three columns, from the
                                ``E{i}`` / ``V{i}`` metrics ``PerSystemEnergy``
                                reports -- <parameters> is that system's
                                ``System.tag``, e.g. U8.0_t1.0_tp0.0_tn0.0_Vd-1.0
        checkpoints/            params, state, opt_state and key, written by
                                train() every ``every`` steps and on the last one

    ``keep`` is the number of checkpoint steps retained, and it is 1: one network
    means one checkpoint, so each save replaces the last rather than piling up a
    step-numbered series.  ``system_files`` names the per-system files, in system
    order.
    """

    TOTAL_FILE = "energy.npy"

    def __init__(self, dir, every, N_steps, system_files=(), keep=1, resume=False):
        self.dir = dir
        self.every = every
        self.N_steps = N_steps
        self.system_files = list(system_files)
        self.config = {"checkpoint_every": every, "checkpoint_keep": keep}
        self.summary = {}
        self.tags = ()
        os.makedirs(dir, exist_ok=True)
        self.energies = self._load(dir, self.TOTAL_FILE) if resume else []
        self.system_energies = [self._load(dir, name) if resume else []
                                for name in self.system_files]

    @staticmethod
    def _load(dir, name):
        path = os.path.join(dir, name)
        return np.load(path).tolist() if os.path.exists(path) else []

    def log(self, metrics, step):
        self.energies.append((step, metrics["energy"], metrics["variance_per_site"]))
        for i in range(len(self.system_files)):
            e, v = metrics.get(f"E{i}"), metrics.get(f"V{i}")
            if e is not None:
                self.system_energies[i].append((step, e, v if v is not None else np.nan))
        if (step + 1) % self.every == 0 or step + 1 == self.N_steps:
            self._save()

    def _save(self):
        np.save(os.path.join(self.dir, self.TOTAL_FILE), np.array(self.energies))
        for name, rows in zip(self.system_files, self.system_energies):
            if rows:
                np.save(os.path.join(self.dir, name), np.array(rows))

    def finish(self):
        self._save()


def build_args():
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="the file stems, and so the figures, are those of NQS/run_nqs.py")

    g = p.add_argument_group("lattice and the parameters every system shares")
    g.add_argument("--L", type=int, default=8, help="linear size of the L x L square lattice")
    g.add_argument("--Lx", type=int, default=None,
                   help="a rectangle instead: its side along x (a1).  Give --Lx and --Ly "
                        "together; they override --L.  Names carry L{Lx}x{Ly} (a square "
                        "keeps L{L}), sites are s = y Lx + x, and the twist theta_x is "
                        "spread over the Lx bonds of a row, theta_y over the Ly of a column")
    g.add_argument("--Ly", type=int, default=None, help="the rectangle's side along y (a2)")
    g.add_argument("--Ne", type=int, default=56, help="number of electrons")
    g.add_argument("--U", type=float, default=8.0,
                   help="on-site interaction, when --mode does not vary it")
    g.add_argument("--t", type=float, default=1.0, help="nearest-neighbour hopping t")
    g.add_argument("--tprime", type=float, default=0.0,
                   help="next-nearest-neighbour hopping t', when --mode does not vary it")
    g.add_argument("--tn", type=float, default=0.0,
                   help="density-assisted hopping, when --mode does not vary it")
    g.add_argument("--V", type=float, default=0.0,
                   help="isotropic nearest-neighbour interaction, when --mode does not vary it")
    g.add_argument("--Vd", type=float, default=0.0,
                   help="d-wave nearest-neighbour interaction (+Vd on the x bonds, -Vd on the y "
                        "bonds), when --mode does not vary it")

    g = p.add_argument_group("the batch of systems")
    g.add_argument("--mode", choices=sorted(MODES) + ["flux"], default="V",
                   help="'hopping' trains one network across t' and t_n together; 'V' and 'Vd' "
                        "each train one across their own interaction, with the other held at 0 -- "
                        "the two interactions get a foundation model each, not a shared one. "
                        "'U' trains one across the on-site interaction alone (--U is then only a "
                        "default, not the run's U), and 'UV' / 'UVd' train one across the full "
                        "U x V (or U x V^d) plane. The U modes are not swept on the 'axes' grid: "
                        "see --grid. "
                        "'flux' varies no coupling at all: it holds the Hamiltonian at the one "
                        "point named by --U/--t/--tprime/--tn/--V/--Vd and sweeps a small "
                        "boundary twist instead, for the superfluid stiffness (see the module "
                        "docstring, and stiffness.py)")
    g.add_argument("--values_a", type=float, nargs="*", default=None,
                   help="values of the mode's first parameter (t' for 'hopping', V or V^d for the "
                        "interaction modes, U for 'U'/'UV'/'UVd'); default: the mode's own")
    g.add_argument("--values_b", type=float, nargs="*", default=None,
                   help="values of the mode's second parameter (t_n for 'hopping', V or V^d for "
                        "'UV'/'UVd'); two-parameter modes only")
    g.add_argument("--grid", choices=("axes", "product", "zip"), default=None,
                   help="'axes' sweeps one parameter off zero at a time and keeps the origin once, "
                        "'product' is the full Cartesian product, 'zip' pairs the lists elementwise "
                        "(with one parameter: the value list as given). Default: the mode's own -- "
                        "'axes' for the hopping and neighbour-interaction sweeps, 'zip' for 'U' and "
                        "'product' for 'UV'/'UVd', since 'axes' would put U = 0 in the batch and is "
                        "refused for a mode that varies U")
    me = g.add_mutually_exclusive_group()
    me.add_argument("--N_mc_per_system", type=int, default=None,
                    help=f"Markov chains per system; the batch is n_systems times this, and it "
                         f"must be a multiple of the number of devices (default: "
                         f"{DEFAULT_N_MC_PER_SYSTEM})")
    g.add_argument("--N_mc_measure", type=int, default=None,
                   help="chains used to measure each parameter point's observables at the end "
                        "(default: the whole batch, N_mc).  Training splits the batch over the "
                        "systems; measurement does not have to, and a block of N_mc/n_systems "
                        "makes the error bars sqrt(n_systems) worse than the run paid for")
    me.add_argument("--N_mc", type=int, default=None,
                    help="chains in the whole batch instead, split evenly over the systems; it "
                         "must divide by the number of systems, and the quotient by the number "
                         "of devices.  Use this to fix the cost of a run: the number of systems "
                         "is a property of the mode and its value lists, so a fixed "
                         "--N_mc_per_system makes a wider sweep cost proportionally more")
    g = p.add_argument_group("--mode flux: the twist, and the state it starts from")
    g.add_argument("--n_twist", type=int, default=3, metavar="N",
                   help="twists per side of zero: the batch is 2N+1 of them, evenly spaced "
                        "over [-flux_max, +flux_max] (default: 3, so 7 twists).  Symmetric on "
                        "purpose -- E(theta) is even under time reversal, so the fitted linear "
                        "term is a free check that the sampling and the phase head are unbiased")
    g.add_argument("--flux_U", type=float, nargs="+", default=None, metavar="U",
                   help="a JOINT U x twist batch: every twist of the window at each of these "
                        "U (the other couplings from --t/--tprime/--tn/--V/--Vd), on one "
                        "network conditioned on the System's couplings followed by the "
                        "twist's (twist.Twist.with_system).  Written to fNQS_Uflux_... .  "
                        "With --from_phase_diagram the whole sweep is the warm start and "
                        "--at is not given: warmstart.transfer_joint carries every U at once")
    g.add_argument("--flux_max", type=float, default=0.1, metavar="THETA",
                   help="the largest twist, in units of pi (default: 0.1, an 18 degree twist "
                        "across the whole lattice).  Small because the stiffness is the "
                        "curvature *at* theta = 0; large enough that the current slope is "
                        "resolved.  stiffness.py's docstring has the error table")
    g.add_argument("--flux_axes", choices=FLUX_AXES, default=None,
                   help="which twist the window is put along: 'x', 'y', or 'xy' for both in "
                        "one batch -- the x cut (delta, 0) and the y cut (0, delta), sharing "
                        "theta = 0, so 2(2N+1)-1 twists.  Both components of dE/dtheta are "
                        "measured at every twist either way, and stiffness.py fits each axis "
                        "off its own cut.  Default: 'x' on a square lattice (by symmetry the "
                        "y response is the same, and every earlier run is this), 'xy' on a "
                        "rectangle, whose x and y stiffnesses differ.  Anything but 'x' is "
                        "named in the run directory (_twxy, _twy)")
    g.add_argument("--conditioning", choices=("flux", "angle"), default="flux",
                   help="what the network is told the twist is: 'flux' is (cos, sin) of the "
                        "per-bond flux (theta_x/Lx, theta_y/Ly), 'angle' the bare theta/pi")
    g.add_argument("--from_phase_diagram", type=str, default=None, metavar="RUN_DIR",
                   help="warm start from a trained foundation run: its directory, the one "
                        "holding foundation.json -- e.g. a --mode hopping sweep over the t'/t_n "
                        "plane.  Needs --at.  Unlike --load_checkpoint this is not a resume: "
                        "the step counter starts at 0 and the batch is this run's twists; it "
                        "copies the trained state into this network and folds the FiLM "
                        "conditioning at --at into the bias, so every twist starts as the "
                        "trained state at that point (see warmstart.py)")
    g.add_argument("--at", type=str, default=None, metavar="SPEC",
                   help="which point of that sweep, as name=value pairs, e.g. "
                        "'tprime=0.0,tn=0.5'.  Only the couplings named are matched, and the "
                        "match must be unique.  The run's own --U/--t/--tprime/--tn/--V/--Vd "
                        "have to agree with it: a trained state of another Hamiltonian is not "
                        "a warm start")
    g.add_argument("--from_step", type=int, default=None,
                   help="which checkpoint step of --from_phase_diagram to take "
                        "(default: the last)")
    g.add_argument("--transfer_from", type=str, default=None, metavar="RUN_DIR",
                   help="start a coupling SWEEP from a trained sweep on ANOTHER lattice "
                        "size (transfer learning, e.g. 12x15 from 8x10): every leaf is "
                        "copied, the displacement-indexed ones (attention alpha, pairing W) "
                        "re-indexed by displacement with the kernels kept exact up to the "
                        "source's reach and zero beyond, the FiLM input re-standardised to "
                        "this run's couplings (warmstart.transfer_lattice).  A new run: "
                        "step 0, fresh optimizer.  Same architecture and --spin_apbc as the "
                        "source; Ne and the lattice may differ")
    g.add_argument("--transfer_step", type=int, default=None,
                   help="which checkpoint step of --transfer_from (default: the last)")

    g = p.add_argument_group("the batch of systems, continued")
    g.add_argument("--terms", nargs="+", default=None, metavar="GROUP",
                   help="term groups the Hamiltonian template emits: "
                        + ", ".join(sorted(TERM_GROUPS)) + ". The default is every group "
                        "with a nonzero parameter SOMEWHERE IN THE BATCH, which is what "
                        "makes a V or Vd sweep stop paying for the t' and t_n hops it "
                        "holds at zero -- an off-diagonal term costs a wavefunction "
                        "evaluation per sample whether or not its coupling vanishes. "
                        "Batch-wide and not per-system because combine_systems needs every "
                        "member to have identical operator structure. Leaving out a group "
                        "the batch actually uses is refused")
    g.add_argument("--couplings", choices=("physical", "auto"), default="physical",
                   help="what the network is conditioned on: 'physical' is the dimensionless "
                        "(U, t', t_n, V, V^d)/t of every system, 'auto' is whatever "
                        "extract_system_couplings finds varying in the combined Hamiltonian")

    g = p.add_argument_group("network")
    g.add_argument("--nhead", type=int, default=16, help="number of transformer heads")
    g.add_argument("--f", type=int, default=4, help="head width; d_model = nhead * f")
    g.add_argument("--num_layers", type=int, default=6, help="number of transformer layers")
    g.add_argument("--film_hidden", type=int, default=64,
                   help="width of the MLP that reads a system's couplings")
    g.add_argument("--film_every_layer", type=int, default=0,
                   help="1: modulate the stream before every encoder block, not only the input")
    g.add_argument("--phase_hidden", type=int, default=0,
                   help="--mode flux only: width of the per-token phase MLP (0: d_model). The "
                        "phase head is what makes log psi complex; it is zero-initialised, so "
                        "the run starts at the real untwisted state whatever this is")
    g.add_argument("--complex_pairing", type=int, default=0,
                   help="--mode flux only: 1 also gives the pairing kernel an imaginary part "
                        "(W + i W_imag). Off by default -- W_imag is not zero-initialised, so "
                        "the state would be complex from step 0 and the run would no longer "
                        "start at the trained state")
    g.add_argument("--spin_apbc", action="store_true",
                   help="antiperiodic boundaries as a spin twist: theta_up = (pi, pi), theta_dn "
                        "= (-pi, -pi) in the uniform gauge, the same physics as charge APBC "
                        "(they differ by a 2 pi gauge twist of the down spins) but with "
                        "(k, -k) pairs, which the displacement-indexed pairing kernel can "
                        "build.  A sweep then uses the twisted Hamiltonian, a complex "
                        "pairing kernel (--complex_pairing 1, implied) and the complex "
                        "optimizer; a flux run puts its charge twists on top of the spin "
                        "APBC and warm starts only from a --spin_apbc sweep.  Observables "
                        "that move one spin species alone carry the gauge phase and are "
                        "not measured (see SPIN_APBC_GAUGE_DEPENDENT).  Names carry _sapbc. "
                        "See fNQS_twist_tests/notes/spin_apbc_pairing_kernel.md")
    g.add_argument("--add_pairing_bias", type=int, default=0, help="add the d-wave pairing bias if 1")

    g = p.add_argument_group("optimization and measurement")
    g.add_argument("--N_steps", type=int, default=None,
                   help="number of optimization steps (default: 1000 for --mode flux, "
                        "3000 otherwise; the flux default since 2026-12-22)")
    g.add_argument("--eta", type=float, default=None,
                   help="learning rate (default: 0.002 for --mode flux, 0.005 otherwise; "
                        "the flux default since 2026-12-22)")
    g.add_argument("--nsweeps", type=int, default=1,
                   help="MC sweeps per optimization step (one sweep = Ns proposals)")
    g.add_argument("--n_burn", type=int, default=15,
                   help="burn-in sweeps, before training and again before measuring EACH "
                        "system (default: 15).  The measurement relabels the whole batch as "
                        "one system, so 12 of 13 chains start equilibrated for another "
                        "coupling; 2 sweeps (the old default) left a 1024-chain measurement "
                        "at |U| = 6 with <n_up n_dn> 0.295 against 0.310, and 20 sweeps "
                        "closed it")
    g.add_argument("--seed", type=int, default=0, help="PRNG seed")
    g.add_argument("--measure_seed", type=int, default=None, metavar="K",
                   help="fold K into the PRNG key AFTER --load_checkpoint restores it, so a "
                        "--measure_only pass draws a fresh batch instead of replaying the "
                        "checkpoint's key (which --seed cannot change: the checkpoint "
                        "overrides it).  For re-measuring a twist with independent samples. "
                        "Default: off, and then nothing changes")
    g.add_argument("--load_checkpoint", type=str, default=None,
                   help="checkpoint directory to resume from")
    g.add_argument("--skip_observables", action="store_true",
                   help="train only; do not measure the observables afterwards")
    g.add_argument("--measure_only", nargs="+",
                   choices=tuple(dict.fromkeys((*OBSERVABLES, *TWIST_OBSERVABLES))) + ("all",),
                   default=None, metavar="GROUP",
                   help="skip training entirely and measure only these groups on the "
                        "checkpoint given by --load_checkpoint, which is then required. "
                        "Groups: " + ", ".join(OBSERVABLES) + ", or 'all'. Use it to add "
                        "an observable to a finished run without retraining it and "
                        "without overwriting the files of the groups left out")
    g.add_argument("--measure_groups", nargs="+",
                   choices=tuple(dict.fromkeys((*OBSERVABLES, *TWIST_OBSERVABLES))),
                   default=None, metavar="GROUP",
                   help="measure only these groups after training.  Unlike --measure_only "
                        "this does NOT skip training: it is for a run that trains and then "
                        "wants a measurement other than the default set -- e.g. a --mode flux "
                        "run that does want the correlations, since by default it measures "
                        "only " + " and ".join(TWIST_DEFAULT_GROUPS) + ".  Ignored when "
                        "--measure_only is given, which names its own groups")
    g.add_argument("--pair_cheap", action=argparse.BooleanOptionalAction, default=None,
                   help="measure the bond pair correlations only along the x axis, the y "
                        "axis and the diagonal (22 displacements of 64 at L=8), leaving the "
                        "rest NaN; the one-body g(R) -- what n(k) and the BCS gap fit need -- "
                        "is measured at every displacement either way. Default: cheap at every "
                        "size since 2026-12-22 (before: cheap only for N = Lx Ly > 64). The displacement "
                        "loop is what 'pair' costs and it grows as N^2: about 5 min of a "
                        "~6.5 min system at L=8, ~1 h per system at L=12 on 4 H100s. Phi "
                        "survives cheap, over fewer shells; --no-pair_cheap forces the full "
                        "map, --pair_cheap forces cheap")
    g.add_argument("--diagonal_repeats", type=int, default=DIAGONAL_REPEATS,
                   help="sample batches pooled for the diagonal observables (%s). They "
                        "never evaluate the network, so the extra batches cost only "
                        "their MC sweeps and the error bars fall like 1/sqrt of this"
                        % ", ".join(sorted(DIAGONAL)))
    g.add_argument("--paircond_repeats", type=int, default=1,
                   help="sample batches pooled for `paircond`.  It is not a diagonal "
                        "group -- the W is, but the bond estimator K is not -- so a "
                        "repeat re-evaluates the network and costs what the group "
                        "costs, unlike --diagonal_repeats.  Worth it for the doublon "
                        "column, whose <W>(R=1) is of order 1e-3 (default: 1)")
    g.add_argument("--measure_layout", choices=("batch", "relabel"), default="batch",
                   help="how each system's samples are drawn.  'batch' (default) keeps the "
                        "batch exactly as training left it -- every chain under its own "
                        "system's conditioning, already equilibrated -- sweeps it "
                        "--measure_nsweeps between R = N_mc_measure / N_mc_per_system "
                        "snapshots, and measures system i on its own block stacked over the "
                        "R snapshots.  No burn-in, and one sweep advances every system at "
                        "once.  'relabel' is the old path: the whole batch relabelled as "
                        "system i and burnt in for --n_burn sweeps, once per system")
    g.add_argument("--measure_nsweeps", type=int, default=10,
                   help="--measure_layout batch: sweeps of the whole batch between two "
                        "snapshots.  The snapshots of one chain are correlated; the lag-1 "
                        "autocorrelation of the double occupancy across them is printed per "
                        "system, with the factor sqrt((1+rho)/(1-rho)) by which the stored "
                        "error bars are then too small.  At 2 sweeps that was rho ~ 0.2 "
                        "(x1.2) on the L = 8 U sweep up to |U| = 12, where single-electron "
                        "moves are accepted ~7%% of the time; 10 makes the snapshots close to "
                        "independent and still costs fewer sweeps than the old per-system "
                        "burn-in: R x 10 sweeps of the batch for ALL systems together, "
                        "against 15 sweeps per system (default: 10)")
    g.add_argument("--only_systems", nargs="+", default=None, metavar="WHICH",
                   help="measure only these systems of the batch: indices, or 'axes' for "
                        "those with at most one of the mode's parameters away from zero "
                        "(the cuts through the origin of a 'product' grid). The batch "
                        "itself is still built in full, which is the point: the FiLM "
                        "conditioning is standardised against the whole coupling table "
                        "(see foundation_sbp.standardiser), so dropping systems from the "
                        "batch would rescale it and measure a different wavefunction. "
                        "Training ignores this flag")
    g.add_argument("--exclude_training", nargs="+", default=None, metavar="WHICH",
                   help="leave these systems out of the GRADIENT while keeping them in the "
                        "batch: indices, or glob patterns matched against a system's tag "
                        "(e.g. 'U0.0_*').  Their walkers are still sampled and their energy "
                        "curves still written -- only the optimizer stops descending them, "
                        "and the batch-wide curve becomes the mean over the rest.  Use it to "
                        "go on training a sweep without one member that will not converge, as "
                        "a noisy U = 0 point of an attractive sweep is.  Dropping that member "
                        "from --values_a instead is NOT the same thing and is wrong on a "
                        "resume: it rescales the FiLM standardiser (so every other system's "
                        "conditioning vector changes meaning), it changes the observable stems "
                        "through N_mc, and the checkpointed sampler state no longer fits the "
                        "narrower batch.  See per_system._flatten_blocks for what is and is "
                        "not removed -- the metric still sees these walkers, only the force "
                        "does not")
    return p


def excluded_systems(tags, patterns):
    """Indices named by --exclude_training: a bare index, or a glob over the tags.

    Refuses a pattern that matches nothing, which would otherwise be a silent typo
    that goes on training the member the run was told to leave out.
    """
    if not patterns:
        return ()
    out = set()
    for pattern in patterns:
        if pattern.isdigit():
            index = int(pattern)
            if not 0 <= index < len(tags):
                raise SystemExit(f"--exclude_training {pattern}: no system with that index "
                                 f"in a batch of {len(tags)}")
            out.add(index)
            continue
        hit = {i for i, tag in enumerate(tags) if fnmatch.fnmatch(tag, pattern)}
        if not hit:
            raise SystemExit(f"--exclude_training {pattern!r} matches none of the batch's "
                             f"tags: {', '.join(tags)}")
        out |= hit
    if len(out) >= len(tags):
        raise SystemExit("--exclude_training names every system of the batch, so there would "
                         "be nothing left to train on")
    return tuple(sorted(out))


def selected_systems(systems, only, names):
    """Indices of `systems` named by --only_systems, in batch order.

    `names` are the mode's own parameters (MODES[mode][0]).  They are what 'axes'
    counts, not every field that differs across the batch: a nonzero t_n renormalises
    U and t as well (System.create), so U and t vary too and are nonzero everywhere.
    """
    if not only:
        return list(range(len(systems)))
    if len(only) == 1 and only[0] == "axes":
        if not names:
            raise SystemExit("--only_systems axes names the cuts through the origin of a "
                             "coupling sweep; --mode flux has no such cuts, so give twist "
                             "indices instead")
        if "U" in names:
            raise SystemExit("--only_systems axes counts the parameters a system holds away "
                             "from zero, and U is away from zero in every system of a U sweep, "
                             "so there is no cut through the origin to name; give indices "
                             "instead (the run prints them with its batch)")
        return [i for i, s in enumerate(systems)
                if sum(getattr(s, name) != 0 for name in names) <= 1]
    try:
        chosen = sorted({int(w) for w in only})
    except ValueError:
        raise SystemExit("--only_systems takes integer indices or the word 'axes', "
                         f"got {' '.join(only)}")
    if chosen and not (0 <= chosen[0] and chosen[-1] < len(systems)):
        raise SystemExit(f"--only_systems index out of range for {len(systems)} systems")
    return chosen


def main():
    args = build_args().parse_args()
    flux = args.mode == "flux"
    # --grid defaults to the mode's own (hamiltonian.DEFAULT_GRID), resolved here and
    # not in argparse so that the manifest records the grid the batch was actually
    # built on rather than a None.  --mode flux builds twists and has no grid at all.
    if args.grid is None:
        args.grid = DEFAULT_GRID.get(args.mode, "axes")
    # the lattice: --L for a square, --Lx/--Ly for a rectangle.  Both or neither, so a
    # lone --Ly cannot quietly pair itself with --L's default of 8
    if (args.Lx is None) != (args.Ly is None):
        raise SystemExit("--Lx and --Ly go together: a rectangle needs both sides "
                         "(use --L alone for a square)")
    Lx, Ly = (args.L, args.L) if args.Lx is None else (args.Lx, args.Ly)
    dims, lname = (Lx, Ly), lattice_name((Lx, Ly))
    # --flux_axes unset: x on a square (the response is isotropic, and every earlier flux
    # run is x only), both on a rectangle, where the two stiffnesses differ
    if args.flux_axes is None:
        args.flux_axes = "x" if Lx == Ly else "xy"
    elif args.mode != "flux":
        raise SystemExit("--flux_axes says where --mode flux puts its twists; a coupling "
                         "sweep has none")
    # --pair_cheap unset: cheap at every size since 2026-12-22 (before: above 8 x 8 only,
    # where the full map's N^2 cost runs to an hour per system); resolved here so the
    # manifest records what was measured.  --no-pair_cheap for the full map
    if args.pair_cheap is None:
        args.pair_cheap = True
    # --eta / --N_steps unset: the flux runs' own defaults (2026-12-22), the sweeps' as before
    if args.eta is None:
        args.eta = 0.002 if flux else 0.005
    if args.N_steps is None:
        args.N_steps = 1000 if flux else 3000
    joint = bool(args.flux_U)
    if joint and args.mode != "flux":
        raise SystemExit("--flux_U is a twist batch: it goes with --mode flux")
    if joint and args.spin_apbc:
        raise SystemExit("--flux_U with --spin_apbc is not implemented")
    if joint and args.at:
        raise SystemExit("--flux_U warm-starts every U of the sweep at once: drop --at")
    if args.from_phase_diagram and not args.at and not joint:
        raise SystemExit("--from_phase_diagram needs --at: a sweep holds many trained points "
                         "and the twisted run sits at exactly one of them, e.g. "
                         "--at 'tprime=0.0,tn=0.5'")
    if args.at and not args.from_phase_diagram:
        raise SystemExit("--at only means something with --from_phase_diagram")
    if args.from_phase_diagram and args.load_checkpoint:
        raise SystemExit("--from_phase_diagram and --load_checkpoint are two different things: "
                         "the first starts a NEW run from a trained state of another run, the "
                         "second continues this one.  Pick one")
    if args.from_phase_diagram and not flux:
        raise SystemExit("--from_phase_diagram is for --mode flux: a coupling sweep trains its "
                         "own conditioning, and starting it from one point of another sweep "
                         "would fold that point's conditioning into every system of this one")
    if args.transfer_from:
        if flux:
            raise SystemExit("--transfer_from starts a coupling sweep; a flux run warm-starts "
                             "from its own lattice's sweep with --from_phase_diagram")
        if args.from_phase_diagram or args.load_checkpoint:
            raise SystemExit("--transfer_from starts a NEW sweep; it does not combine with "
                             "--from_phase_diagram or --load_checkpoint (to continue a "
                             "transferred run, --load_checkpoint alone)")
    elif args.transfer_step is not None:
        raise SystemExit("--transfer_step only means something with --transfer_from")
    if flux:
        if args.values_b is not None:
            raise SystemExit("--mode flux takes one window, --values_a, and puts it along "
                             "--flux_axes; --values_b has nothing to sweep")
        if args.couplings != "physical":
            raise SystemExit("--mode flux conditions the network on the twist, not on couplings "
                             "extracted from the Hamiltonian; --couplings auto does not apply")
        if not args.from_phase_diagram:
            print("\n  NOTE: no --from_phase_diagram, so this flux run starts from noise.  The "
                  "stiffness is a\n        small difference between large energies; starting "
                  "from the trained state at this\n        point of the phase diagram is "
                  "normally what you want (see warmstart.py).\n", flush=True)
    elif args.phase_hidden or (args.complex_pairing and not args.spin_apbc):
        raise SystemExit("--phase_hidden and --complex_pairing belong to the complex wavefunction "
                         "of --mode flux; a coupling sweep's state is real")
    if args.spin_apbc:
        # the spin-APBC ground state is complex in the uniform gauge and no real pairing
        # kernel can hold it (spin_apbc_pairing_kernel.md), so the imaginary part is on
        if not args.complex_pairing:
            print("  --spin_apbc: the pairing kernel is complex (--complex_pairing 1)", flush=True)
        args.complex_pairing = 1
        if args.couplings != "physical":
            raise SystemExit("--spin_apbc conditions on the physical couplings; --couplings auto "
                             "reads them off a real operator template and does not apply")
    if args.measure_only:
        if not args.load_checkpoint:
            raise SystemExit("--measure_only needs --load_checkpoint: there is nothing to "
                             "measure without a trained network")
        if args.skip_observables:
            raise SystemExit("--measure_only and --skip_observables ask for opposite things")

    Ne, N = args.Ne, Lx * Ly
    d_model = args.nhead * args.f

    # ---- the batch -----------------------------------------------------------
    # `systems` is the batch, one member per block of walkers.  In the coupling
    # sweeps those members are ``System``s; in --mode flux they are ``Twist``s over
    # a single System, and `tags` / `labels` / `energy_tags` are what the rest of
    # the run uses so that it does not have to care which.
    if flux:
        # System.create, not System: a nonzero t_n renormalises U and t, and the
        # command line carries the bare values (hamiltonian.effective_parameters).
        system = System.create(U=args.U, t=args.t, tprime=args.tprime, tn=args.tn,
                               V=args.V, Vd=args.Vd)
        if joint:
            # the U x twist product, U-major: one block of twists per U, each member
            # conditioned on its own System's couplings as well as on its twist
            if len(set(args.flux_U)) != len(args.flux_U):
                raise SystemExit(f"--flux_U names a U twice: {args.flux_U}")
            u_systems = [System.create(U=u, t=args.t, tprime=args.tprime, tn=args.tn,
                                       V=args.V, Vd=args.Vd) for u in args.flux_U]
            systems = [dataclasses.replace(tw, with_system=True)
                       for s_u in u_systems
                       for tw in build_twists(s_u, "flux", values_a=args.values_a,
                                              n_twist=args.n_twist, flux_max=args.flux_max,
                                              flux_axes=args.flux_axes)]
        else:
            u_systems = [system]
            systems = build_twists(system, "flux", values_a=args.values_a,
                                   n_twist=args.n_twist, flux_max=args.flux_max,
                                   flux_axes=args.flux_axes)
        if args.spin_apbc:
            # the charge window sits on top of the spin APBC: theta_s is the same for
            # every twist, so the standardiser maps its conditioning slots to 0
            systems = [dataclasses.replace(tw, theta_sx=SPIN_APBC[0], theta_sy=SPIN_APBC[1])
                       for tw in systems]
        varied = ()
        # the stem is the fNQS/NQS one with the twist inserted after the Hamiltonian,
        # so everything before _Nmc still names the physics; the per-twist training
        # curve is named by the twist alone, the Hamiltonian being the directory's
        tags = [f"{tw.system.tag}_{tw.tag}" for tw in systems]
        # one directory holds every U of a joint batch, so its curves name the U too
        energy_tags = tags if joint else [tw.tag for tw in systems]
    else:
        varied, defaults = MODES[args.mode]
        given = [args.values_a, args.values_b][:len(varied)]
        if len(varied) == 1 and args.values_b is not None:
            raise SystemExit(f"--mode {args.mode} varies only {varied[0]}, so --values_b has "
                             "nothing to sweep; give the values to --values_a.")
        values = [d if g is None else g for g, d in zip(given, defaults)]
        fixed = {k: v for k, v in dict(U=args.U, t=args.t, tprime=args.tprime, tn=args.tn,
                                       V=args.V, Vd=args.Vd).items() if k not in varied}
        systems = build_systems(args.mode, values, grid=args.grid, **fixed)
        tags = energy_tags = [s.tag for s in systems]
    # the coupling sweeps name their varied parameters (System.label uses it for U,
    # which is nonzero in every system and so is named only when it is the sweep);
    # a twist's label takes no argument
    labels = [m.label() for m in systems] if flux else [m.label(varied) for m in systems]
    if args.spin_apbc:
        # the point of the spin APBC is a closed shell; an open one is refused here
        hoppings = sorted({(m.system.t, m.system.tprime) if flux else (m.t, m.tprime)
                           for m in systems})
        for t_, tp_ in hoppings:
            gap = spin_apbc_shell_gap(Lx, Ly, Ne, t_, tp_)
            print(f"  spin APBC: free shell gap {gap:.4f} at t = {t_:g}, t' = {tp_:g}", flush=True)
            if not gap > 1e-9:
                raise SystemExit(f"--spin_apbc: Ne = {Ne} on {Lx} x {Ly} is an open shell at "
                                 f"t = {t_:g}, t' = {tp_:g} (free gap {gap:.1e})")

    tr_manifest = None
    if args.transfer_from:
        tr_manifest = warmstart.load_manifest(args.transfer_from)
        tr_dims, tr_Ne = warmstart.lattice_of(tr_manifest)
        if tr_manifest.get("mode") == "flux" or tr_dims is None or tr_Ne is None:
            raise SystemExit(f"--transfer_from {args.transfer_from}: not a coupling sweep with "
                             "a known lattice (its manifest has mode "
                             f"{tr_manifest.get('mode')!r}, lattice {tr_dims}, Ne {tr_Ne})")
        if bool(tr_manifest.get("spin_apbc", False)) != args.spin_apbc:
            raise SystemExit("--spin_apbc must match the --transfer_from run: it "
                             + ("has" if tr_manifest.get("spin_apbc") else "does not have")
                             + " the spin APBC, this run "
                             + ("does" if args.spin_apbc else "does not"))
        print(f"\ntransfer: {args.transfer_from}\n  {tr_dims[0]} x {tr_dims[1]}, Ne = {tr_Ne} "
              f"(n = {tr_Ne / (tr_dims[0] * tr_dims[1]):.3f})  ->  {dims[0]} x {dims[1]}, "
              f"Ne = {Ne} (n = {Ne / (dims[0] * dims[1]):.3f});  source U = "
              + ", ".join(f"{s_['U']:g}" for s_ in tr_manifest["systems"]), flush=True)

    # The warm start is validated HERE, before a single array is allocated: loading
    # the manifest costs milliseconds and building the model costs minutes, and a
    # mismatched command line should cost the first, not the second (nor ten hours
    # of a queued job).  check_matches raises on every disagreement it finds.
    src_manifest = src_system = None
    if args.from_phase_diagram:
        src_manifest = warmstart.load_manifest(args.from_phase_diagram)
        if joint:
            # every U of the batch must be a trained point of the sweep, matched exactly
            for s_u in u_systems:
                src_u = warmstart.pick_system(src_manifest, {"U": s_u.U, "t": s_u.t,
                                                             "tprime": s_u.tprime,
                                                             "tn": s_u.tn})
                warmstart.check_matches(src_manifest, src_u, s_u, dims, Ne)
            src_system = {"U": float("nan"), **{k: getattr(system, k)
                                                for k in ("t", "tprime", "tn", "V", "Vd")}}
        else:
            src_system = warmstart.pick_system(src_manifest, warmstart.parse_at(args.at))
            warmstart.check_matches(src_manifest, src_system, system, dims, Ne)
        if bool(src_manifest.get("spin_apbc", False)) != args.spin_apbc:
            raise SystemExit("--spin_apbc must match the trained state: the source run "
                             + ("has" if src_manifest.get("spin_apbc") else "does not have")
                             + " the spin APBC, this run "
                             + ("does" if args.spin_apbc else "does not"))
        print(f"\nwarm start: {args.from_phase_diagram}")
        if joint:
            print(f"  at every U of --flux_U ({', '.join(f'{u:g}' for u in args.flux_U)}) "
                  "-- each matches a trained point", flush=True)
        else:
            print("  at " + ", ".join(f"{k}={src_system[k]:g}" for k in
                                      ("U", "t", "tprime", "tn", "V", "Vd") if k in src_system)
                  + "  -- matches this run", flush=True)

    n_systems = len(systems)
    if args.N_mc is not None:
        if args.N_mc % n_systems:
            raise SystemExit(
                f"--N_mc = {args.N_mc} does not divide evenly over the {n_systems} system(s) of "
                f"mode {args.mode!r}: every system carries the same number of chains, so the "
                f"total has to be a multiple of {n_systems} "
                f"({n_systems * (args.N_mc // n_systems)} or "
                f"{n_systems * (args.N_mc // n_systems + 1)} would do).")
        M = args.N_mc // n_systems
    else:
        M = DEFAULT_N_MC_PER_SYSTEM if args.N_mc_per_system is None else args.N_mc_per_system
    N_mc = n_systems * M
    if M % n_devices:
        chains = "--N_mc_per_system" if args.N_mc is None else f"--N_mc / {n_systems} systems"
        raise SystemExit(f"{chains} = {M} must be a multiple of the {n_devices} device(s): "
                         "the observables are measured one system at a time, on that system's "
                         "block of the batch, and a block is sharded across all devices.")

    # The run-wide suffix of every file stem, exactly as run_nqs.py builds it, so
    # that plot_nqs.py parses the names and the panels sit beside the single-system runs.
    ext = "+pb" if args.add_pairing_bias == 1 else ""
    # the complex wavefunction of --mode flux is a different architecture, so it is
    # named: a flux run and a sweep must never share a stem
    phase = f"_ph{args.phase_hidden}" if (flux and args.phase_hidden) else ""
    cpx = "_cpx" if (flux and args.complex_pairing == 1) else ""
    # the spin APBC is a different boundary condition, so it is named: such a run
    # must never share a directory or a stem with the periodic one
    sapbc = "_sapbc" if args.spin_apbc else ""
    suffix = (f"{sapbc}_Nmc{M}_{HEAD_TAG}{ext}{args.nhead}_{args.f}_{args.num_layers}"
              f"{phase}{cpx}_lr{args.eta}")
    # The Nmc an observable file stem carries is the number of chains that file was
    # *measured* on, because that is what plot_nqs.py turns the stored variances
    # into error bars with (sqrt(var / Nmc)).  Training uses M per system; the
    # measurement uses N_mc_measure, so the stems carry that one and the model
    # directory, which describes the training, keeps M.
    M_measure = N_mc if args.N_mc_measure is None else args.N_mc_measure
    if M_measure % n_devices:
        raise SystemExit(f"--N_mc_measure = {M_measure} must be a multiple of the {n_devices} "
                         "device(s) the measurement is sharded across.")
    # tachys' mc_step rebatches the connected states at int(0.25 * chains-per-task)
    # and asserts that this divides their number, so the chains on one task have to
    # be a multiple of four.  It is cheaper to say so here than to have the job die
    # on an AssertionError deep in local_estimator a minute after it starts.
    for name, chains in (("the batch", N_mc), ("the measurement", M_measure)):
        local = chains // n_devices
        if local % 4:
            raise SystemExit(
                f"{name} is {chains} chains, {local} per task on {n_devices} device(s), and "
                f"tachys needs that to be a multiple of 4: it rebatches at "
                f"int(0.25 * {local}) = {int(0.25 * local)}, which does not divide {local}. "
                f"Use {4 * n_devices * (local // 4)} or {4 * n_devices * (local // 4 + 1)} "
                f"chains instead.")
    # a joint U x twist run names itself in every stem: readers find a file by its stem
    # across all of results/ (plot_nqs.obs_path), and without the marker a joint stem
    # is the per-U flux run's stem whenever the two measured on the same N_mc
    joint_tag = "_Uflux" if joint else ""
    obs_suffix = (f"{sapbc}{joint_tag}_Nmc{M_measure}_{HEAD_TAG}{ext}"
                  f"{args.nhead}_{args.f}_{args.num_layers}{phase}{cpx}_lr{args.eta}")
    stems = [f"{lname}_Ne{Ne}_{tag}{obs_suffix}" for tag in tags]

    # One network, one directory, named for the run and not for any of its
    # systems.  Everything the run produces goes in it: the shared checkpoint, the
    # total energy curve, one energy curve per system (named by that system's
    # parameters) and foundation.json describing the batch.
    # ``_U{args.U}`` names the one U every system shares -- which a mode that sweeps U
    # does not have, and where --U is only argparse's default.  Those runs drop it
    # from the directory name rather than stamping a value that is not the run's.
    # runs.py's ``run_dir`` mirrors this, so change both together.
    shared_U = "" if "U" in varied else f"_U{args.U}"
    # a flux run along anything but x says so: an x-only and an xy run of the same
    # Hamiltonian are different batches and must not share a directory
    axes_tag = "" if (not flux or args.flux_axes == "x") else f"_tw{args.flux_axes}"
    model_dir = os.path.join(
        "states",
        f"fNQS_Uflux_{lname}_Ne{Ne}_t{system.t}_tp{system.tprime}_tn{system.tn}"
        f"{axes_tag}{suffix}" if joint else
        f"fNQS_flux_{lname}_Ne{Ne}_{system.tag}{axes_tag}{suffix}" if flux else
        f"fNQS_{args.mode}_{lname}_Ne{Ne}{shared_U}_t{args.t}{suffix}")
    energy_files = [f"energy_{tag}.npy" for tag in energy_tags]

    # which members the optimizer is to leave alone.  Resolved here, against the tags
    # the batch actually built, so a pattern that names nothing stops the run before it
    # trains 1000 steps on the member it was told to skip.
    frozen = excluded_systems(tags, args.exclude_training)
    if frozen:
        print("\nexcluded from the gradient (still sampled, still measured, curves still "
              "written):")
        for i in frozen:
            print(f"  {i}  {tags[i]}")

    member = "twists" if flux else "systems"
    print(f"\n--- foundation batch: {n_systems} {member}, {M} walkers each, {N_mc} in all; "
          f"observables measured on {M_measure} per {member[:-1]} ---")
    if flux:
        if joint:
            print(f"  {len(u_systems)} Hamiltonians, U = "
                  + ", ".join(f"{s_u.U:g}" for s_u in u_systems)
                  + f"  (t={system.t:g}, t'={system.tprime:g}, t_n={system.tn:g}), "
                  f"{len(systems) // len(u_systems)} twists each")
        else:
            print(f"  one Hamiltonian: {system.label()}  (U={system.U:g}, t={system.t:g})")
        if system.renormalised:
            print(f"    a nonzero t_n renormalised it off the bare U={args.U:g}, t={args.t:g}")
    print(f"  lattice {Lx} x {Ly} (N = {N}), Ne = {Ne}"
          + (f";  twists along {args.flux_axes}" if flux else ""))
    print(f"  one shared network, in {model_dir}")
    for i, (label, stem) in enumerate(zip(labels, stems)):
        print(f"  {i}: {label:<46} {stem}")
    if not flux and any(s.renormalised for s in systems):
        print(f"\n  a nonzero t_n renormalises U and t off the bare U={args.U:g}, t={args.t:g}:")
        print(f"    {'t_n':>7}  {'U_eff':>7}  {'t_eff':>7}   (t_eff = t - 2 t_n for t_n < 0, "
              "else t; U_eff = U (t_eff + t_n))")
        for i, s in enumerate(systems):
            mark = " *" if s.renormalised else ""
            print(f"  {i} {s.tn:7.3f}  {s.U:7.3f}  {s.t:7.3f}{mark}")
    print("-" * 60, flush=True)

    # ---- Hamiltonian ---------------------------------------------------------
    # One operator per system, all from the same template (hubbard_square_pbc emits
    # every term whatever its amplitude), stitched into one whose coupling carries a
    # column per walker.
    # One set of term groups for the WHOLE batch: combine_systems needs every member
    # to have identical operator structure, so a group is dropped only where it is zero
    # in every system.  This is the difference between a V sweep paying for the t_n
    # hops it never uses and not paying for them (hamiltonian.required_terms).
    batch = [tw.system for tw in systems] if flux else systems
    terms = required_terms(batch) if args.terms is None else set(args.terms)
    dropped = sorted(set(TERM_GROUPS) - terms)
    print(f"template terms emitted in every {member[:-1]}: {', '.join(sorted(terms))}"
          + (f"   (dropped, zero throughout: {', '.join(dropped)})" if dropped else ""),
          flush=True)
    # --spin_apbc: a sweep's systems sit at the spin APBC, which is a twist of the
    # template with every hopping complex; a flux run's twists already carry it
    H = combine_systems([hubbard_square_twisted(dims, tw, terms=terms) for tw in systems]
                        if flux else
                        [hubbard_square_twisted(dims, spin_apbc_twist(s), terms=terms)
                         for s in systems] if args.spin_apbc else
                        [hubbard_square_pbc(dims, s, terms=terms) for s in systems], M)

    if flux:
        # the network is conditioned on the twist, not on the couplings: every member
        # of this batch has the same Hamiltonian and only the boundary condition moves
        per_system = np.stack([tw.couplings(dims, args.conditioning) for tw in systems])
        coupling_names = Twist.coupling_names(args.conditioning, with_system=joint)
        system_couplings = jnp.asarray(np.repeat(per_system, M, axis=0))
    elif args.couplings == "physical":
        per_system = np.stack([s.couplings for s in systems])
        coupling_names = System.COUPLING_NAMES
        system_couplings = jnp.asarray(np.repeat(per_system, M, axis=0))
    else:
        system_couplings = extract_system_couplings(H)
        per_system = np.asarray(system_couplings)[::M]
        if per_system.shape[1] == 0:
            raise SystemExit("--couplings auto found nothing varying across the batch, so the "
                             "network would have no way to tell its systems apart. Sweep a "
                             "parameter, or use --couplings physical.")
        coupling_names = tuple(f"c{k}" for k in range(per_system.shape[1]))
    system_ids = jnp.repeat(jnp.arange(n_systems), M)

    print(f"conditioning vector per {member[:-1]}:")
    print("    " + "  ".join(f"{name:>7}" for name in coupling_names))
    for i, row in enumerate(per_system):
        print(f"  {i} " + "  ".join(f"{v:7.3f}" for v in row))
    print(flush=True)

    # ---- state, model, sampler ----------------------------------------------
    key = jax.random.key(args.seed)
    lattice = square(shape=(Lx, Ly))

    key, subkey = jax.random.split(key)
    initial_occupations, *_ = init_config_spinful(key=subkey, Ne=Ne, Ns=N, N_mc=N_mc)
    state = FermionFoundationState(occupations=initial_occupations, lattice=lattice, Ne=Ne,
                                   system_couplings=system_couplings, system_ids=system_ids,
                                   n_systems=n_systems)

    # --mode flux adds a zero-initialised phase head: a twisted Hamiltonian has a
    # current in its ground state and a real state cannot carry one.  Zero-
    # initialised, so the model still *starts* as the real one (foundation_sbp).
    builder = twisted_foundation_sbp if flux else foundation_spin_token_sbp
    model = builder(
        lattice, Ne,
        num_layers=args.num_layers, d_model=d_model, num_heads=args.nhead,
        coupling_table=per_system,
        pair_form=dwave_form_factor(lattice) if args.add_pairing_bias == 1 else None,
        film_hidden=args.film_hidden, film_every_layer=bool(args.film_every_layer),
        **({"phase_hidden": args.phase_hidden or None,
            "complex_pairing": bool(args.complex_pairing)} if flux else {}),
        # a spin-APBC sweep: the plain foundation model with the complex kernel
        **({"complex": True} if (args.spin_apbc and not flux) else {}),
        # Precision, as in Emery_Project/phase_diagram/main.py.  Only two things
        # are float32 there: `dtype`, which sets the geometric constants and the
        # pairing prior, and `WaveFunction.dtype` below -- `sample` and
        # `compute_expectation` cast the parameters to it, so sampling and the
        # local estimators evaluate in float32.  The parameters themselves stay
        # float64 (`param_dtype`), as do the optimizer's Jacobians and NTK, so
        # checkpoints stay interchangeable with earlier runs.
        dtype=jnp.float32, param_dtype=jnp.float64,
    )

    # Initialise on a ONE-WALKER slice: init only traces the forward pass, so the
    # full batch would be wasted work.
    key, subkey = jax.random.split(key)
    params = model.init(subkey, jax.tree.map(lambda x: x[:1], state))
    wf = WaveFunction(params=params, apply_fn=model.apply, dtype=jnp.float32)

    action = BondExchange.create(lattice, max_dist=1, Nbands=2)
    lr_schedule = lambda step: args.eta
    # mode="complex" under --mode flux: log psi has a phase there and the optimizer
    # has to differentiate both of its parts.  The parameters stay real either way.
    optimizer = MARCH(diag_shift=1e-4, mode="complex" if (flux or args.spin_apbc) else "real",
                      dtype=jnp.float64)

    # ---- resume, or burn in --------------------------------------------------
    start_step, opt_state, remaining_steps = 0, None, args.N_steps
    transferred = None          # --transfer_from: where this run's step-0 weights came from
    if args.load_checkpoint:
        checkpoint_dir = os.path.abspath(args.load_checkpoint)
        start_step = get_last_step(checkpoint_dir)
        if start_step is None:
            raise SystemExit(f"no checkpoint found in {checkpoint_dir}")
        params, opt_state, state, key = load_checkpoint(
            checkpoint_dir, state, optimizer.init(wf.params),
            params_template=wf.params, step=start_step)
        wf = WaveFunction(params=params, apply_fn=model.apply, dtype=jnp.float32)
        if args.measure_seed is not None:
            # a fresh measurement batch: the restored key would replay the samples the
            # first measurement drew (same walkers, same key)
            key = jax.random.fold_in(key, args.measure_seed)
            print(f"--measure_seed {args.measure_seed}: key folded after the restore",
                  flush=True)
        remaining_steps = 0 if args.measure_only else max(args.N_steps - start_step, 0)
        # Keep writing beside the checkpoint that was handed to us, wherever it sits.
        model_dir = os.path.dirname(checkpoint_dir)
        print(f"resuming from step {start_step}; {remaining_steps} steps remaining", flush=True)
    else:
        if args.transfer_from:
            # a new sweep on this lattice from a trained sweep on another: see
            # warmstart.transfer_lattice for what is copied, re-indexed and rescaled
            tr_model, tr_table = warmstart.source_model(
                tr_manifest, tr_dims, tr_Ne, num_layers=args.num_layers, d_model=d_model,
                num_heads=args.nhead, film_hidden=args.film_hidden,
                film_every_layer=bool(args.film_every_layer),
                pair_form=(dwave_form_factor(square(shape=tuple(tr_dims)))
                           if args.add_pairing_bias == 1 else None),
                **({"complex": True} if args.spin_apbc else {}))
            tr_params, tr_step = warmstart.load_params(
                args.transfer_from, tr_model, tr_table, tr_dims, tr_Ne, step=args.transfer_step)
            params, report = warmstart.transfer_lattice(wf.params, tr_params, tuple(tr_dims),
                                                        tuple(dims), tr_table, per_system)
            if report["mismatched"]:
                raise SystemExit(
                    "transfer refused: leaves of the wrong shape, so the architectures "
                    "differ.  Match --nhead/--f/--num_layers/--film_hidden/--film_every_layer/"
                    "--add_pairing_bias to the run being transferred from.\n  "
                    + "\n  ".join(f"{k}: {a} vs {b}" for k, a, b in report["mismatched"]))
            wf = WaveFunction(params=params, apply_fn=model.apply, dtype=jnp.float32)
            for line in warmstart.describe_lattice(report, args.transfer_from, tr_step,
                                                   tr_dims, dims):
                print(line, flush=True)
            transferred = {"run": args.transfer_from, "step": int(tr_step),
                           "Lx": int(tr_dims[0]), "Ly": int(tr_dims[1]), "Ne": int(tr_Ne)}
        if args.from_phase_diagram:
            # Not a resume: a new run whose parameters start at a trained state of
            # another run rather than at noise.  The step counter stays at 0 and the
            # batch is this run's twists; only the weights come from there, and
            # warmstart.py says exactly what is and is not taken.
            src_model, src_table = warmstart.source_model(
                src_manifest, dims, Ne, num_layers=args.num_layers, d_model=d_model,
                num_heads=args.nhead, film_hidden=args.film_hidden,
                film_every_layer=bool(args.film_every_layer),
                pair_form=dwave_form_factor(lattice) if args.add_pairing_bias == 1 else None,
                # a spin-APBC sweep was trained with the complex kernel (W_imag), which
                # transfer() then copies into this run's own complex kernel
                **({"complex": True} if args.spin_apbc else {}))
            src_params, src_step = warmstart.load_params(
                args.from_phase_diagram, src_model, src_table, dims, Ne, step=args.from_step)
            if joint:
                params, report = warmstart.transfer_joint(wf.params, src_params, src_table,
                                                          per_system)
            else:
                params, report = warmstart.transfer(
                    wf.params, src_params, warmstart.conditioning_at(src_table, src_system))
            if report["mismatched"]:
                raise SystemExit(
                    "warm start refused: a leaf that is not a FiLM input kernel has the wrong "
                    "shape, so the architectures differ.  Match --nhead/--f/--num_layers/"
                    "--film_hidden/--film_every_layer to the run being started from.\n  "
                    + "\n  ".join(f"{k}: {a} vs {b}" for k, a, b in report["mismatched"]))
            wf = WaveFunction(params=params, apply_fn=model.apply, dtype=jnp.float32)
            for line in warmstart.describe(report, src_manifest, src_system,
                                           args.from_phase_diagram, src_step):
                print(line, flush=True)
        # The initial configurations are random, not |psi|^2-distributed; burn in
        # before the first gradient is taken.
        key, subkey = jax.random.split(key)
        state, _, burn_acc = sample(args.n_burn, state, action, jax.random.split(subkey, N_mc), wf)
        print(f"burn-in ({args.n_burn} sweeps) acceptance per move: {np.asarray(burn_acc)}", flush=True)

    # What the batch was, beside the one network that was trained on it. This is
    # also what plot_fnqs.py reads to map a results/ file stem onto the training
    # curve of the same system, since the curves live here and not in a directory
    # of their own.
    os.makedirs(model_dir, exist_ok=True)
    manifest = {"note": "One foundation run: a single wavefunction trained on every system "
                           "listed below at once. checkpoints/ is that one network, energy.npy "
                           "is the batch-wide curve it was optimized on, and each system's own "
                           "curve is its energy_file here.",
                   "mode": args.mode, "grid": args.grid,
                   # "L" only for a square, so that a reader not yet taught about
                   # rectangles fails loudly on one instead of using the wrong side;
                   # "Lx"/"Ly" always (hamiltonian.lattice_dims reads either)
                   **({"L": Lx} if Lx == Ly else {}), "Lx": Lx, "Ly": Ly, "Ne": Ne,
                   "n_systems": n_systems, "N_mc_per_system": M, "N_mc": N_mc,
                   **({"transferred_from": transferred} if transferred else {}),
                   "N_mc_measure": M_measure,
                   # how the measurement samples were drawn (see --measure_layout): 'batch'
                   # stacks each system's own block over N_mc_measure / N_mc_per_system
                   # snapshots taken measure_nsweeps apart, with no burn-in and no pooling
                   # of diagonal_repeats (recorded as 1 below for that reason)
                   "measure_layout": args.measure_layout,
                   "measure_nsweeps": (args.measure_nsweeps if args.measure_layout == "batch"
                                       else None),
                   "n_burn_measure": args.n_burn if args.measure_layout == "relabel" else 0,
                   # systems kept in the batch but left out of the gradient, as indices
                   # and as the tags they name: a later reader of these curves has to be
                   # able to see that one member stopped being optimized partway through
                   "excluded_training": list(frozen),
                   "excluded_training_tags": [tags[i] for i in frozen],
                   # the diagonal groups were measured on this many pooled batches of
                   # N_mc_measure chains, and their stored variance was divided by it
                   # so that sqrt(var / N_mc_measure) is still their error
                   "diagonal_repeats": (args.diagonal_repeats
                                        if args.measure_layout == "relabel" else 1),
                   "diagonal_groups": sorted(DIAGONAL),
                   # which groups the Hamiltonian template emitted; the rest were zero
                   # in every member of the batch and were not built at all
                   "terms": sorted(terms),
                   # paircond pools too, but pays the network cost per batch, so it
                   # has its own count rather than joining DIAGONAL
                   "paircond_repeats": args.paircond_repeats,
                   # which pair displacements were measured; a cheap map has NaN
                   # everywhere off the axes and the diagonal
                   "pair_cheap": bool(args.pair_cheap),
                   "bare_U": args.U, "bare_t": args.t,
                   "coupling_names": list(coupling_names),
                   "checkpoint": "checkpoints",
                   "energy_total": CheckpointRun.TOTAL_FILE,
                   # the spin APBC, only when on, so that a periodic run's manifest is
                   # what it always was
                   **({"spin_apbc": True, "theta_s": list(SPIN_APBC)} if args.spin_apbc else {}),
                   # --mode flux: the batch is twists over ONE Hamiltonian, so the
                   # Hamiltonian is named once here and each entry carries its twist.
                   # stiffness.py reads these keys; so does fNQS_k's own flux run,
                   # which writes the same ones.
                   **({"kind": "twist", "conditioning": args.conditioning,
                       "complex_pairing": bool(args.complex_pairing),
                       "flux_max": args.flux_max, "n_twist": args.n_twist,
                       "flux_axes": args.flux_axes,
                       "warm_start": args.from_phase_diagram, "warm_start_at": args.at,
                       "system": {f.name: getattr(system, f.name)
                                  for f in dataclasses.fields(system)},
                       "system_label": system.label(), "system_tag": system.tag,
                       # a joint U x twist batch: "system" above is only the shared
                       # hoppings (its U is --U's default and means nothing); each entry
                       # carries its own U and System below
                       **({"joint_U": [s_u.U for s_u in u_systems]} if joint else {}),
                       } if flux else {}),
                   # "systems" whether they are systems or twists: the plotting reads
                   # a manifest by that key, and a twist is this run's batch member
                   "systems": [{"index": i, "stem": stem, "energy_file": energy_file,
                                "label": label, "tag": tag,
                                **({"theta_x": m.theta_x, "theta_y": m.theta_y,
                                    **({"theta_sx": m.theta_sx, "theta_sy": m.theta_sy}
                                       if args.spin_apbc else {}),
                                    **({"U": m.system.U, "system_tag": m.system.tag,
                                        "system": {f.name: getattr(m.system, f.name)
                                                   for f in dataclasses.fields(m.system)}}
                                       if joint else {})} if flux else
                                   {f.name: getattr(m, f.name) for f in dataclasses.fields(m)}),
                                "couplings": list(map(float, row))}
                               for i, (m, label, tag, stem, energy_file, row)
                               in enumerate(zip(systems, labels, tags, stems, energy_files,
                                                per_system))]}
    # A --measure_only pass describes a run that already exists, so it must not rewrite that
    # run's manifest into something the finished files no longer match.  Two ways it did:
    #   * a different --N_mc_measure changes every stem, and the readers -- which find a
    #     system's files through the stems listed here -- then lose the production files
    #     (a 2048-chain test on a twist run dropped that U from the stiffness page);
    #   * it has no --from_phase_diagram, so it blanked the warm-start record.
    #   * every process read and rewrote it at the same moment, so one could read the file
    #     another had just truncated: the manifest is the master's alone (a --measure_only
    #     L=8 twist run lost a process right at this point, 2026-12-15)
    path = os.path.join(model_dir, "foundation.json")
    if rank == MASTER and manifest.get("transferred_from") is None and os.path.exists(path):
        # a resumed or re-measured transfer run keeps the record of where it started
        with open(path) as fh:
            was = json.load(fh).get("transferred_from")
        if was is not None:
            manifest["transferred_from"] = was
    if rank != MASTER:
        manifest = None
    elif args.measure_only and os.path.exists(path):
        with open(path) as fh:
            old_manifest = json.load(fh)
        for k in ("warm_start", "warm_start_at"):
            if manifest.get(k) is None and old_manifest.get(k) is not None:
                manifest[k] = old_manifest[k]
        old_stems = [s_.get("stem") for s_ in old_manifest.get("systems", [])]
        if old_stems and old_stems != list(stems):
            manifest = None
            print(f"foundation.json NOT rewritten: this --measure_only pass writes stems like "
                  f"{stems[0]}, the manifest lists {old_stems[0]} -- its files stay the ones "
                  "the plots read, and these results are written beside them under their own "
                  "stems", flush=True)
    if manifest is not None:
        with open(path, "w") as fh:
            json.dump(manifest, fh, indent=2)

    # ---- train ---------------------------------------------------------------
    # keep=1: one network, one checkpoint. Each save every 10 steps replaces the
    # last, so the run leaves a single checkpoint behind rather than a series.
    # --measure_only never opens a CheckpointRun: it would reopen the energy files of a
    # finished run to append nothing to them, and the point of the flag is to leave
    # everything the run already wrote exactly as it is.
    if not args.measure_only:
        run = CheckpointRun(model_dir, every=10, N_steps=args.N_steps,
                            system_files=energy_files, keep=1,
                            resume=bool(args.load_checkpoint))
        if remaining_steps:
            train_key = key
            if not args.load_checkpoint:
                key, train_key = jax.random.split(key)
            key, state, wf, opt_state, history = train(
                train_key, H, state, wf, optimizer, action, remaining_steps, lr_schedule, N_mc,
                wandb_run=run, nsweeps=args.nsweeps, opt_state=opt_state, start_step=start_step,
                estimator=PerSystemEnergy(n_systems, N, exclude=frozen),
            )
        run.finish()

    if args.skip_observables:
        return

    # ---- observables, one parameter point (or twist) at a time ----------------
    # Every point is measured on M_measure samples as a batch of one system, so
    # NQS/observables.py measures it exactly as it measures a single-system run and
    # writes the same file names.  Where the samples come from is --measure_layout:
    #
    #   batch    (default) the training batch as it stands: each block is already
    #            equilibrated under its own system's conditioning, so the whole batch
    #            is swept measure_nsweeps between R = M_measure / M snapshots, and
    #            point i is measured on its own block stacked over them.  No burn-in,
    #            and one sweep serves every point -- twists included.
    #   relabel  the whole batch relabelled as point i, n_burn sweeps of burn-in, once
    #            per point.  12 of 13 chains start in another point's distribution,
    #            which at strong coupling (acceptance ~7% at |U| = 10) 2 sweeps did
    #            not undo.
    groups = TWIST_OBSERVABLES if flux else OBSERVABLES
    if args.spin_apbc:
        # in the spin-APBC gauge a group that moves one species alone reads a gauge
        # phase e^{+-i phi.R}, not the physical correlation: those are not measured, and
        # the sweep's energy is that of its own (twisted) Hamiltonian
        refused = (set(args.measure_only or ()) | set(args.measure_groups or ())) \
            & SPIN_APBC_GAUGE_DEPENDENT
        if refused:
            raise SystemExit(f"{sorted(refused)} move one spin species alone and carry the "
                             "spin-APBC gauge phase; they are not measured under --spin_apbc")
        groups = {name: (calculate_twist_energy if (name == "energy" and not flux) else fn)
                  for name, fn in groups.items() if name not in SPIN_APBC_GAUGE_DEPENDENT}
    # a sweep measures everything but the expensive group; a twist run measures the two
    # groups its stiffness is fitted from -- see TWIST_DEFAULT_GROUPS
    wanted = ([name for name in groups if name in TWIST_DEFAULT_GROUPS] if flux else
              [name for name in groups if name not in EXPENSIVE | OPT_IN])
    if args.measure_only:
        # keep OBSERVABLES' order, not the order they were asked for on the command line;
        # "all" here does mean all, the expensive ones included, since asking for them
        # is the point of the flag
        wanted = ([name for name in groups if name in args.measure_only]
                  if "all" not in args.measure_only else list(groups))
        asked = set(args.measure_only) - {"all"} - set(groups)
        if asked:
            raise SystemExit(f"{sorted(asked)} is not measured by --mode {args.mode}: its "
                             "groups are " + ", ".join(groups))
    elif args.measure_groups:
        # the same narrowing, but after a run that trained: --measure_only would have
        # skipped the training this run exists to do
        wanted = [name for name in groups if name in args.measure_groups]
        asked = set(args.measure_groups) - set(groups)
        if asked:
            raise SystemExit(f"{sorted(asked)} is not measured by --mode {args.mode}: its "
                             "groups are " + ", ".join(groups))
    print(f"\n=== observables: {M_measure} chains per {'twist' if flux else 'parameter point'} "
          f"({'the whole batch' if M_measure == N_mc else f'of the {N_mc} in the batch'}) ===")
    print(f"    measuring: {', '.join(wanted)}", flush=True)
    if (args.measure_layout == "relabel" and args.diagonal_repeats > 1
            and any(name in DIAGONAL for name in wanted)):
        print(f"    diagonal groups ({', '.join(n for n in wanted if n in DIAGONAL)}) "
              f"pool {args.diagonal_repeats} sample batches", flush=True)
    if args.measure_layout == "relabel" and args.paircond_repeats > 1 and "paircond" in wanted:
        print(f"    paircond pools {args.paircond_repeats} sample batches "
              f"(each one re-evaluates the network)", flush=True)
    chosen = selected_systems(systems, args.only_systems, varied)
    if len(chosen) < len(systems):
        print(f"    only {len(chosen)} of the {len(systems)} {member}: "
              f"{', '.join(labels[i] for i in chosen)}", flush=True)
    chosen = set(chosen)

    def measure(i, sub, key, stacked):
        """every wanted group of system i, on `sub`; `stacked` = fixed samples (batch layout)"""
        s, stem = systems[i], stems[i]
        for name in wanted:
            key, subkey = jax.random.split(key)
            if flux:
                extra = {"twist": s} if name in NEEDS_TWIST else {}
                if name in NEEDS_CONDITIONING:
                    extra["conditioning"] = args.conditioning
                if name == "reweight":
                    extra["twists"] = systems       # the targets, filtered there by family
            elif args.spin_apbc and name == "energy":
                extra = {"twist": spin_apbc_twist(s)}
            else:
                extra = {"system": s} if name in NEEDS_SYSTEM else {}
            if stacked:
                # the samples are the stacked snapshots and must not move: sample(0, ...)
                # only evaluates log psi.  A pooled repeat would re-measure the same
                # configurations, so the pooling groups get one batch -- the snapshots
                # are what their repeats used to be
                extra["nsweeps"] = 0
                if name in DIAGONAL or name == "paircond":
                    extra["repeats"] = 1
            else:
                if name in DIAGONAL:
                    extra["repeats"] = args.diagonal_repeats
                if name == "paircond" and args.paircond_repeats > 1:
                    extra["repeats"] = args.paircond_repeats
            if name == "szq" and args.spin_apbc:
                # the spin flips' gauge phase, e^{-i (phi_up - phi_dn) . R}; see
                # observables.spin_flip_dressing
                tw = s if flux else spin_apbc_twist(s)
                extra["spin_phase"] = tuple(np.subtract(tw.flux_of((Lx, Ly), +1),
                                                        tw.flux_of((Lx, Ly), -1)))
            if name == "pair":
                extra["cheap"] = args.pair_cheap
                if args.spin_apbc:
                    # the bond phases this system's Hamiltonian carries (a flux run's
                    # twist already holds the spin APBC); see observables.pair_dressing
                    tw = s if flux else spin_apbc_twist(s)
                    extra["bond_phase"] = (tw.flux_of((Lx, Ly), +1),
                                           tw.flux_of((Lx, Ly), -1))
            # run=: the network's own directory name, so the file lands in
            # results/<this network>/<observable>/ and never in a sweep's way
            *_, sub = groups[name](Lx, Ly, sub, wf, action, subkey, filename=stem,
                                   run=os.path.basename(model_dir), **extra)
        return key

    if args.measure_layout == "relabel":
        for i in range(len(systems)):
            if i not in chosen:
                continue
            print(f"\n=== observables: {member[:-1]} {i}, {labels[i]} ===", flush=True)
            sub = measurement_state(state, per_system[i], M_measure)
            key, subkey = jax.random.split(key)
            sub, _, acc = sample(args.n_burn, sub, action,
                                 jax.random.split(subkey, M_measure), wf)
            print(f"  burn-in ({args.n_burn} sweeps) acceptance {float(jnp.mean(acc)):.3f}",
                  flush=True)
            key = measure(i, sub, key, stacked=False)
        return

    # ---- batch layout: the training batch as it stands, snapshotted R times ----------
    # Block i of the batch (chains i*M .. (i+1)*M) has been sampled under system i's own
    # conditioning for the whole of training, so it is equilibrated for system i already.
    # R snapshots, measure_nsweeps apart, give system i R*M samples -- N_mc_measure of
    # them, the number its file stem carries, so every reader's sqrt(var / N_mc) keeps
    # its meaning up to the autocorrelation between snapshots printed below.
    if M_measure % M:
        raise SystemExit(f"--measure_layout batch: --N_mc_measure = {M_measure} must be a "
                         f"multiple of the {M} chains per {member[:-1]}")
    R = M_measure // M
    print(f"    batch layout: {R} snapshot(s) of the whole batch, {args.measure_nsweeps} "
          f"sweep(s) apart, no burn-in; each {member[:-1]} measured on its own {M} chains "
          f"x {R} = {M_measure} samples", flush=True)
    if M_measure % n_devices:
        raise SystemExit(f"--measure_layout batch: --N_mc_measure = {M_measure} must be a "
                         f"multiple of the {n_devices} devices")
    # The batch is sharded over the chain axis across every device of every process
    # (P('i')), and system i's block straddles device boundaries.  So the snapshots stay
    # global jax.Arrays and are cut up under jit -- np.asarray of a multi-process array
    # is not possible; only the small, replicated statistics come back to the host.
    snaps, accs = [], []
    for _ in range(R):
        key, subkey = jax.random.split(key)
        state, _, acc = sample(args.measure_nsweeps, state, action,
                               jax.random.split(subkey, N_mc), wf)
        snaps.append(state.occupations)
        accs.append(float(jnp.mean(acc)))
    snaps = jax.jit(lambda *xs: jnp.stack(xs),
                    out_shardings=NamedSharding(mesh, P(None, 'i')))(*snaps)   # (R, N_mc, 2N)
    print(f"    snapshot sweeps: acceptance {np.mean(accs):.3f}", flush=True)

    # how correlated a chain's successive snapshots are, per system, on the slowest
    # thing the sampler moves at strong coupling: the double occupancy of the chain
    n_sys = len(systems)

    def _lag1(snaps):
        Ns = snaps.shape[-1] // 2
        d = jnp.sum(snaps[..., :Ns] * snaps[..., Ns:], -1).astype(jnp.float64)
        d = d.reshape(R, n_sys, M)
        x = d - d.mean(axis=(0, 2), keepdims=True)
        return (jnp.mean(x[1:] * x[:-1], axis=(0, 2)) if R > 1 else jnp.zeros(n_sys),
                jnp.mean(x * x, axis=(0, 2)))

    num, den = jax.jit(_lag1, out_shardings=NamedSharding(mesh, P()))(snaps)
    num, den = np.asarray(num), np.asarray(den)
    inflation = {}
    for i in range(n_sys):
        rho = float(num[i] / den[i]) if R > 1 and den[i] > 0 else 0.0
        rho = min(max(rho, 0.0), 0.99)
        inflation[i] = np.sqrt((1 + rho) / (1 - rho))
        if i in chosen:
            print(f"    {labels[i]}: lag-1 autocorrelation of D across snapshots "
                  f"{rho:.2f} -> error bars low by x{inflation[i]:.2f}", flush=True)

    take_block = jax.jit(lambda snaps, i: jax.lax.dynamic_slice_in_dim(snaps, i * M, M, axis=1)
                         .reshape(R * M, snaps.shape[-1]),
                         out_shardings=NamedSharding(mesh, P('i')))
    for i in range(n_sys):
        if i not in chosen:
            continue
        print(f"\n=== observables: {member[:-1]} {i}, {labels[i]} ===", flush=True)
        block = take_block(snaps, i)                     # (R*M, 2N), sharded like a batch
        sub = measurement_state(state, per_system[i], R * M, occupations=block)
        key = measure(i, sub, key, stacked=True)

if __name__ == "__main__":
    main()
