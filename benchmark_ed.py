"""Benchmark the foundation SBP against exact diagonalization, one mode at a time.

For each mode the batch of systems is built exactly as ``run_fnqs.py`` builds it,
one network is trained across all of them at once, and every system's converged
variational energy is compared with the exact ground state of *the same operator*
(``exact.py`` diagonalizes ``hamiltonian.hubbard_square_pbc``, not a re-derivation
of it).  What the comparison measures is therefore the ansatz and the
optimization, nothing else.

The variational energy is not read off the tail of the training curve -- that
still carries the optimizer's drift -- but measured afterwards with
``tachys.ground_state_training.compute_observables``, which walks the chain at
fixed parameters and gives a mean with an honest Monte Carlo error bar.

    python benchmark_ed.py                      # V, Vd and hopping at 2x2, Ne=2
    python benchmark_ed.py --modes V --N_steps 5000

A 2x2 torus is geometrically degenerate: +x and -x are the same neighbour, so
every bond is traversed twice and the two diagonals coincide.  Both the network
and the ED see the identical Hamiltonian, so the comparison is still exact -- but
the *physics* at 2x2, especially of t' and t_n, is not representative of a larger
lattice.  This is a correctness check, not a physics result.
"""
import argparse
import json
import os
import time

import numpy as np
import jax
import jax.numpy as jnp

from pathlib import Path

HERE = Path(__file__).resolve().parent

from tachys.lattice.bond_exchange import BondExchange
from tachys.lattice.fermions.fermion_state import init_config_spinful
from tachys.lattice.foundation.foundation_state import FermionFoundationState
from tachys.lattice.foundation.operators import combine_systems
from tachys.lattice.lattice_database import square
from tachys.montecarlo import sample
from tachys.wavefunction import WaveFunction
from tachys.optimizer import MARCH
from tachys.ground_state_training import train
from tachys.lattice.operator.local_estimator import compute_expectation
from tachys.parallel import n_devices

from hamiltonian import DEFAULT_GRID, MODES, build_systems, hubbard_square_pbc
from foundation_sbp import foundation_spin_token_sbp
from per_system import PerSystemEnergy, system_state
import exact


def build_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modes", nargs="*", default=list(MODES), choices=list(MODES),
                   help="the modes to benchmark (default: all of them)")
    p.add_argument("--L", type=int, default=2, help="linear size; ED must be affordable")
    p.add_argument("--Ne", type=int, default=2, help="number of electrons")
    p.add_argument("--U", type=float, default=8.0, help="bare on-site interaction")
    p.add_argument("--t", type=float, default=1.0, help="bare nearest-neighbour hopping")
    p.add_argument("--N_mc_per_system", type=int, default=256, help="Markov chains per system")
    p.add_argument("--N_steps", type=int, default=3000, help="optimization steps")
    p.add_argument("--eta", type=float, default=0.01, help="learning rate")
    p.add_argument("--nhead", type=int, default=8, help="transformer heads")
    p.add_argument("--f", type=int, default=4, help="head width; d_model = nhead * f")
    p.add_argument("--num_layers", type=int, default=3, help="transformer layers")
    p.add_argument("--film_hidden", type=int, default=64, help="width of the coupling MLP")
    p.add_argument("--film_every_layer", type=int, default=1,
                   help="1: modulate before every encoder block")
    p.add_argument("--n_measure", type=int, default=200,
                   help="measurement steps for the final energy of each system")
    p.add_argument("--nsweeps", type=int, default=1, help="MC sweeps per step")
    p.add_argument("--n_burn", type=int, default=4, help="burn-in sweeps")
    p.add_argument("--seed", type=int, default=0, help="PRNG seed")
    p.add_argument("--out", default=str(HERE / "results" / "benchmark" / "benchmark_ed.json"),
                   help="where the results go; plot_benchmark.py reads this path by default")
    return p


def measure(key, system_H, wf, sub, action, M, n_measure, nsweeps):
    """One system's variational energy at fixed parameters: mean, error, Var(E_loc).

    ``Var(E_loc) = <|E_L|^2> - <E_L>^2`` is the convergence diagnostic that
    matters: it vanishes for an exact eigenstate.  The batch-wide ``var/N`` that
    ``train`` prints does not, however well converged the run is -- it also
    carries the spread of energies *between* the systems of the batch, which is
    physics and not error.  So it has to be taken per system, here.
    """
    e_samples, e2_samples = [], []
    for _ in range(n_measure):
        key, subkey = jax.random.split(key)
        sub, log_amps, _ = sample(nsweeps, sub, action, jax.random.split(subkey, M), wf)
        _, e_mean, e2_mean = compute_expectation(system_H, wf, sub, log_amps)
        e_samples.append(float(jnp.real(e_mean)))
        e2_samples.append(float(jnp.real(e2_mean)))
    e, e2 = np.array(e_samples), np.array(e2_samples)
    E = float(e.mean())
    # The chain is autocorrelated, so this is a lower bound on the true error.
    err = float(e.std(ddof=1) / np.sqrt(len(e)))
    return key, sub, E, err, float(e2.mean() - E ** 2)


def run_mode(mode, args):
    """Train one foundation model across ``mode``'s batch and compare it with ED."""
    varied, defaults = MODES[mode]
    fixed = {k: v for k, v in dict(U=args.U, t=args.t, tprime=0.0, tn=0.0,
                                   V=0.0, Vd=0.0).items() if k not in varied}
    # the mode's own grid: 'axes' for the hopping and neighbour-interaction sweeps,
    # and not 'axes' for the ones that vary U, which refuse it (hamiltonian.DEFAULT_GRID)
    systems = build_systems(mode, defaults, grid=DEFAULT_GRID.get(mode, "axes"), **fixed)

    L, Ne = args.L, args.Ne
    N = L * L
    n_systems, M = len(systems), args.N_mc_per_system
    N_mc = n_systems * M
    if M % n_devices:
        raise SystemExit(f"--N_mc_per_system must be a multiple of {n_devices}")

    print(f"\n{'=' * 78}\n  mode {mode}: {n_systems} systems, {M} walkers each\n{'=' * 78}")

    # ---- exact ---------------------------------------------------------------
    print("  exact diagonalization:")
    exact_results = []
    for s in systems:
        t0 = time.perf_counter()
        ed = exact.ground_state(L, Ne, s)
        exact_results.append(ed)
        flag = "" if abs(ed["E"] - ed["E_all_sz"]) < 1e-9 else "  <- global GS is NOT in Sz=0"
        print(f"    {s.label(varied):<34} E = {ed['E']:14.10f}  gap = {ed['gap']:.4f}  "
              f"(dim {ed['dim_sz0']}, {time.perf_counter() - t0:.1f}s){flag}")

    # ---- the batch, exactly as run_fnqs.py builds it -------------------------
    H = combine_systems([hubbard_square_pbc(L, s) for s in systems], M)
    per_system = np.stack([s.couplings for s in systems])
    key = jax.random.key(args.seed)
    lattice = square(shape=(L, L))

    key, subkey = jax.random.split(key)
    occupations, *_ = init_config_spinful(key=subkey, Ne=Ne, Ns=N, N_mc=N_mc)
    state = FermionFoundationState(
        occupations=occupations, lattice=lattice, Ne=Ne,
        system_couplings=jnp.asarray(np.repeat(per_system, M, axis=0)),
        system_ids=jnp.repeat(jnp.arange(n_systems), M), n_systems=n_systems)

    model = foundation_spin_token_sbp(
        lattice, Ne, num_layers=args.num_layers, d_model=args.nhead * args.f,
        num_heads=args.nhead, coupling_table=per_system, film_hidden=args.film_hidden,
        film_every_layer=bool(args.film_every_layer), dtype=jnp.float32, param_dtype=jnp.float64)
    key, subkey = jax.random.split(key)
    wf = WaveFunction(params=model.init(subkey, jax.tree.map(lambda x: x[:1], state)),
                      apply_fn=model.apply, dtype=jnp.float32)

    action = BondExchange.create(lattice, max_dist=1, Nbands=2)
    # The precision of run_fnqs.py, so that the benchmark measures the setup that
    # is actually run: float32 forward pass, float64 parameters and optimizer.
    optimizer = MARCH(diag_shift=1e-4, mode="real", dtype=jnp.float64)

    key, subkey = jax.random.split(key)
    state, _, _ = sample(args.n_burn, state, action, jax.random.split(subkey, N_mc), wf)

    key, train_key = jax.random.split(key)
    t0 = time.perf_counter()
    key, state, wf, _, _ = train(train_key, H, state, wf, optimizer, action, args.N_steps,
                                 lambda step: args.eta, N_mc, nsweeps=args.nsweeps,
                                 estimator=PerSystemEnergy(n_systems, N))
    train_time = time.perf_counter() - t0

    # ---- the converged energy of each system, measured at fixed parameters ---
    print(f"\n  measuring each system over {args.n_measure} steps at fixed parameters:")
    rows = []
    for i, (s, ed) in enumerate(zip(systems, exact_results)):
        sub = system_state(state, i, M)
        key, sub, E, err, var = measure(key, hubbard_square_pbc(L, s), wf, sub, action,
                                        M, args.n_measure, args.nsweeps)
        rows.append({"index": i, "label": s.label(varied), "tag": s.tag,
                     "U": s.U, "t": s.t, "tprime": s.tprime, "tn": s.tn, "V": s.V, "Vd": s.Vd,
                     "E_nqs": E, "E_nqs_err": err, "var_E_loc": var,
                     **{f"ed_{k}": v for k, v in ed.items()},
                     "dE": E - ed["E"], "rel": abs(E - ed["E"]) / abs(ed["E"])})
        print(f"    {s.label(varied):<34} E = {E:14.10f} +- {err:.2e}   "
              f"ED = {ed['E']:14.10f}   dE = {E - ed['E']:+.2e}   "
              f"rel = {rows[-1]['rel']:.2e}   Var(E_loc) = {var:.2e}")

    return {"mode": mode, "n_systems": n_systems, "N_mc_per_system": M, "N_mc": N_mc,
            "N_steps": args.N_steps, "train_seconds": train_time, "systems": rows}


def main():
    args = build_args().parse_args()

    ok, computed, reference = exact.check_reference()
    print("ED convention check against the repo's own exact_diagonalization.py:")
    print(f"  tachys ED of the fNQS Hamiltonian : {computed:.12f}")
    print(f"  {exact.REFERENCE['source']:33s} : {reference:.12f}")
    print(f"  difference                        : {computed - reference:+.2e}  "
          f"{'OK' if ok else 'MISMATCH'}")
    if not ok:
        raise SystemExit("the fNQS Hamiltonian does not match the repo's ED; benchmark aborted")

    results = [run_mode(mode, args) for mode in args.modes]

    print(f"\n{'=' * 78}\n  SUMMARY: variational energy vs exact, {args.L}x{args.L}, "
          f"Ne={args.Ne}\n{'=' * 78}")
    print(f"  {'mode':<8} {'system':<34} {'E_fNQS':>15} {'E_exact':>15} {'rel. error':>11}")
    for result in results:
        for row in result["systems"]:
            print(f"  {result['mode']:<8} {row['label']:<34} {row['E_nqs']:15.9f} "
                  f"{row['ed_E']:15.9f} {row['rel']:11.2e}")
    worst = max((row["rel"] for r in results for row in r["systems"]), default=0.0)
    print(f"\n  worst relative error over every system of every mode: {worst:.2e}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"L": args.L, "Ne": args.Ne, "bare_U": args.U, "bare_t": args.t,
                   "N_steps": args.N_steps, "N_mc_per_system": args.N_mc_per_system,
                   "eta": args.eta, "n_measure": args.n_measure,
                   "architecture": {"nhead": args.nhead, "f": args.f,
                                    "num_layers": args.num_layers,
                                    "film_hidden": args.film_hidden,
                                    "film_every_layer": bool(args.film_every_layer)},
                   "ed_reference_check": {"computed": computed, "reference": reference,
                                          "source": exact.REFERENCE["source"]},
                   "worst_relative_error": worst,
                   "modes": results}, fh, indent=2)
    print(f"  written to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
