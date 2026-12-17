"""Submit the foundation runs: one job per mode, each covering a whole sweep.

``NQS/runs.py`` submits one job per (V, V^d) point.  Here one job covers a whole
sweep, because the sweep is the batch: ``--mode V`` trains a single network across
every V at once, and ``--mode Vd`` does the same for V^d.  The two interactions get
a model each rather than sharing one batch -- see run_fnqs.py's docstring for why.
``--mode U`` sweeps the on-site interaction on its own, and ``--mode UV`` / ``--mode
UVd`` sweep it crossed with one of the two neighbour interactions, as a plane.

Nothing is submitted until you say so: run with --submit (and look at what it
prints first).

    python runs.py                 # show the sbatch commands
    python runs.py --submit        # submit them
    python runs.py --modes V Vd    # only these
    python runs.py --modes U       # the U scan alone
    python runs.py --modes UV UVd  # the two U x V planes
"""
import argparse
import os
from pathlib import Path
from math import lcm

#: tachys' ``mc_step`` rebatches the connected states at ``int(0.25 * N_mc_local)``
#: and asserts that this divides ``N_terms * N_mc_local``, where ``N_mc_local`` is
#: the chains on one task.  Four is the smallest factor that makes it hold for
#: every N_terms, so the chains per task have to be a multiple of it -- on top of
#: the batch splitting evenly over the systems.  Jobs 7613282 and 7613284 died on
#: that assertion in seconds: 11 systems x 744 chains is 1023 per task, and
#: int(0.25 * 1023) = 255 divides nothing.
CHAINS_PER_TASK_MULTIPLE = 4

# physical parameters shared by every run
L  = 12
U  = 8.0
t  = 1.0
Ne = 112 #int(0.8 * L**2) // 2 * 2       # number of electrons, must be even

# network parameters
nhead        = 16
f            = 4
num_layers   = 6
film_hidden  = 64
pairing_bias = 0

# optimization
N_steps = 5000
eta     = 0.005

#: chains in the whole batch, split evenly over a mode's systems -- a cost budget
#: rather than a per-system count, because the number of systems is a property of
#: the mode: the interaction sweeps have 11, `hopping` has 21 (see n_systems).
#: It is a target, not a hard number: `total` rounds it per mode to the closest
#: value that divides evenly, so any number can be put here.  11088 happens to
#: need no rounding at 4 tasks, and gives 1008 and 528 chains per system.
N_mc = 8192 

#: mode -> (values of its first parameter, values of its second or None, grid).
#: 'hopping' varies two parameters, so it takes both value lists; the interaction
#: modes vary one and take only the first.
#: t_n renormalises U and t (see the README): at the bare U, t below, t_n = -+0.5
#: are the (U_eff, t_eff) = (12, 2) and (12, 1) points NQS/states already holds.
#: The interaction modes use the 'axes' grid, which adds the origin itself and so
#: does not need a 0.0 in the list.  'hopping' trains on the full t' x t_n plane
#: with 'product', which is literally every pair of the two lists: 0.0 has to be
#: in them for the t_n = 0 and t' = 0 axes -- and the (0, 0) baseline every other
#: system is read against -- to be in the grid at all, and the system count is the
#: product of the list lengths, not their sum.
#: The U sweeps are the odd ones out and deliberately so.  U is never zero and
#: never small, so neither of the two things the other sweeps rely on holds: there
#: is no origin to put in the batch (grid 'axes' is refused for a mode that varies
#: U -- it would add the U = 0 free model) and there is no "switch the coupling on"
#: baseline.  ``U`` is therefore swept on grid 'zip', which with one parameter is
#: the list exactly as written, and ``UV``/``UVd`` on 'product', the full plane,
#: with V = 0 in the list as the per-U baseline column.
#:
#: Keep the planes small.  'product' makes the system count the *product* of the
#: list lengths, not their sum: _U_PLANE x _V_PLANE below is 5 x 5 = 25 systems,
#: against 11 for the interaction sweeps, so the same N_mc buys each of them less
#: than half the chains.
_PLANE = ["-0.5", "-0.4", "-0.3", "-0.2", "-0.1", "0.0", "0.1", "0.2", "0.3", "0.4", "0.5"]
_ATTRACTIVE = ["-1.0", "-0.9", "-0.8", "-0.7", "-0.6", "-0.5", "-0.4", "-0.3", "-0.2", "-0.1"]
#: U = 0 ... 8: from the free model up to the bare U the rest of this project runs
#: at.  U = 0 is a legitimate end of a *U* sweep -- it is the point the sweep is
#: measuring the approach to -- which is a different thing from the origin that
#: grid 'axes' would insert; see DEFAULT_GRID.
_U_SCAN = ["0.0", "1.0", "2.0", "3.0", "4.0", "5.0", "6.0", "7.0", "8.0"]
_U_PLANE = ["0.0", "2.0", "4.0", "6.0", "8.0"]
_V_PLANE = ["0.0", "-0.25", "-0.5", "-0.75", "-1.0"]
SWEEPS = {
    "V":       (_ATTRACTIVE, None, "axes"),
    "Vd":      (_ATTRACTIVE, None, "axes"),
    "hopping": (_PLANE, _PLANE, "product"),
    "U":       (_U_SCAN, None, "zip"),
    "UV":      (_U_PLANE, _V_PLANE, "product"),
    "UVd":     (_U_PLANE, _V_PLANE, "product"),
}


#: the modes whose first swept parameter is U.  Mirrors ``hamiltonian.MODES``,
#: which this script does not import (see n_systems): U is then not a run-wide
#: constant, so ``--U`` is not passed and the states/ stem carries no ``_U...``.
U_MODES = {"U", "UV", "UVd"}


def n_systems(mode):
    """how many systems a mode's sweep builds -- mirrors ``hamiltonian._axes``
    and ``build_systems``' 'product' branch.

    Kept as a handful of lines here rather than imported, because ``hamiltonian`` pulls in
    tachys and this script has to run wherever you submit from.  If the grid in
    ``hamiltonian.py`` ever changes, this is the thing that goes stale."""
    values_a, values_b, grid = SWEEPS[mode]
    if grid == "product":
        return len(values_a) * len(values_b)
    if grid == "zip":
        # the lists taken elementwise; with one parameter, the list as written --
        # no origin inserted, which is the whole point for a U sweep
        return len(values_a)
    if values_b is None:
        return len({0.0, *map(float, values_a)})
    return len({(0.0, 0.0), *((float(a), 0.0) for a in values_a),
                *((0.0, float(b)) for b in values_b)})


def total(mode, tasks, budget=None):
    """``N_mc`` rounded to the closest total this mode can actually run.

    Every system carries the same number of chains, and each system's block is
    sharded across all tasks when its observables are measured, so a runnable
    total is a multiple of ``n_systems * tasks``.  Rather than reject a budget
    that does not land on one, round to the nearest multiple: it is never more
    than half a step away -- 22 chains for the interaction sweeps at 4 tasks, 42
    for ``hopping`` -- which is far below the Monte Carlo noise it buys.

    The step also carries ``CHAINS_PER_TASK_MULTIPLE``: a total that merely splits
    over the systems is not enough, the chains *per task* have to be a multiple of
    four as well, so the step is ``tasks * lcm(n_systems, 4)``.

    Ties round up, and the result is never zero, so a budget smaller than one
    step still gives every system one task's worth of chains.

    ``run_fnqs.py`` does *not* do this: an explicit ``--N_mc`` typed by hand is a
    request and is rejected if it cannot be met, while ``N_mc`` here is a budget.
    """
    budget = N_mc if budget is None else budget
    step = max(tasks, 1) * lcm(n_systems(mode), CHAINS_PER_TASK_MULTIPLE)
    return max(step, step * ((budget + step // 2) // step))


def job_tasks(template):
    """nodes x ntasks-per-node of the job script, or 0 if it does not say"""
    import re
    def directive(name):
        found = re.findall(rf"^#SBATCH\s+--{name}[= ]\s*(\d+)", template, re.M)
        return int(found[0]) if found else 0
    return directive("nodes") * directive("ntasks-per-node")


def run_dir(mode, n_mc, L, Ne):
    """the states/ directory run_fnqs.py writes for this sweep, whose checkpoints/ a
    measurement job resumes from.  Mirrors run_fnqs.py's own stem, so it goes stale
    with it -- the job fails loudly on a missing checkpoint rather than silently.

    A mode that sweeps U has no single U to name, so run_fnqs.py leaves ``_U...``
    out of the stem; this does the same."""
    shared_U = "" if mode in U_MODES else f"_U{U}"
    return (f"states/fNQS_{mode}_L{L}_Ne{Ne}{shared_U}_t{t}"
            f"_Nmc{n_mc // n_systems(mode)}_sbp{nhead}_{f}_{num_layers}_lr{eta}")


def command(mode, n_mc, L, Ne, measure_only=None, only_systems=None):
    """the run_fnqs.py invocation for this sweep, training or measuring.

    A measurement job must rebuild the batch *exactly* as training did -- same mode,
    same value lists, same grid, same N_mc -- even when --only_systems narrows what is
    measured: foundation_sbp.standardiser takes the FiLM conditioning scale from the
    whole coupling table and it is not a stored parameter, so a batch built from fewer
    systems conditions the network differently and measures a different wavefunction.
    That is why this shares one builder with the training command instead of having
    its own.
    """
    values_a, values_b, grid = SWEEPS[mode]
    # --U only when the mode does not sweep it: run_fnqs.py drops a swept parameter
    # from the fixed ones, so passing it would be ignored, but it would read as if
    # the batch ran at that U
    shared_U = "" if mode in U_MODES else f" --U {U}"
    cmd = (f"run_fnqs.py --L {L} --Ne {Ne}{shared_U} --t {t} --mode {mode}"
           f" --values_a {' '.join(values_a)}")
    if values_b is not None:
        cmd += f" --values_b {' '.join(values_b)}"
    cmd += f" --grid {grid}"
    cmd += (f" --N_mc {n_mc} --nhead {nhead} --f {f} --num_layers {num_layers}"
            f" --film_hidden {film_hidden} --add_pairing_bias {pairing_bias}")
    if not measure_only:
        return cmd + f" --N_steps {N_steps} --eta {eta}"
    # --eta is still passed: run_fnqs.py builds the optimizer before it looks at
    # --measure_only, and the stem carries lr, so a different one would not resolve
    cmd += f" --eta {eta} --load_checkpoint {run_dir(mode, n_mc, L, Ne)}/checkpoints"
    cmd += " --measure_only " + " ".join(measure_only)
    if only_systems:
        cmd += " --only_systems " + " ".join(only_systems)
    return cmd


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modes", nargs="*", default=list(SWEEPS), choices=list(SWEEPS),
                   help="the modes to submit (default: all of them)")
    p.add_argument("--submit", action="store_true", help="actually sbatch the jobs")
    p.add_argument("--measure_only", nargs="+", default=None, metavar="GROUP",
                   help="submit measurement jobs instead of training ones: resume each "
                        "sweep's checkpoint and measure only these observable groups "
                        "(run_fnqs.py's own flag -- energy, density, holespin, "
                        "holeholespin, spin, pair, bonds, paircond, mixed, translation, "
                        "or 'all'). Name the groups you are missing rather than 'all': "
                        "'all' re-measures everything the run already has")
    p.add_argument("--only_systems", nargs="+", default=None, metavar="WHICH",
                   help="with --measure_only: measure only these systems -- indices, or "
                        "'axes' for the cuts through the origin of a product grid. The "
                        "batch is still built in full, which is required")
    p.add_argument("--L", type=int, default=L, help=f"lattice size (default {L})")
    p.add_argument("--Ne", type=int, default=Ne, help=f"electrons (default {Ne})")
    p.add_argument("--N_mc", type=int, default=N_mc,
                   help=f"chain budget, rounded per mode (default {N_mc})")
    args = p.parse_args()
    if args.only_systems and not args.measure_only:
        raise SystemExit("--only_systems applies to --measure_only jobs")

    os.makedirs("log_output", exist_ok=True)
    with open("job.sh") as fh:
        template = fh.read()
    tasks = job_tasks(template)

    for mode in args.modes:
        n_mc = total(mode, tasks, args.N_mc)
        kind = "measure" if args.measure_only else "fNQS"
        # L and Ne are in the file name, not only in the job name: submitting the same
        # mode at two lattices or two fillings in one go otherwise writes both commands
        # to one file, and sbatch reads the file when it runs, so the second overwrite
        # would silently submit the wrong batch for the first job too.
        script = (f"job_{'measure' if args.measure_only else 'fnqs'}_{mode}"
                  f"_L{args.L}_Ne{args.Ne}.sh")
        with open(script, "w") as fh:
            fh.write(template.replace("run_fnqs.py",
                                      command(mode, n_mc, args.L, args.Ne,
                                              args.measure_only, args.only_systems)))
        sbatch = f"sbatch --job-name={kind}_{mode}_L{args.L}_Ne{args.Ne} {script}"
        print(f"{sbatch}\n    {n_systems(mode)} systems x {n_mc // n_systems(mode)} chains "
              f"= {n_mc} in all" + (f", {tasks} task(s)" if tasks else "")
              + ("" if n_mc == args.N_mc else f"   (rounded from N_mc = {args.N_mc})"))
        if args.measure_only:
            checkpoint = Path(run_dir(mode, n_mc, args.L, args.Ne)) / "checkpoints"
            print(f"    measuring {', '.join(args.measure_only)}"
                  + (f" on {' '.join(args.only_systems)}" if args.only_systems else "")
                  + f"\n    resuming {checkpoint}"
                  + ("" if checkpoint.exists() else
                     "   *** NOT FOUND -- check --L/--Ne/--N_mc against the run ***"))
        if args.submit:
            os.system(sbatch)

    if not args.submit:
        print("\nnothing submitted; rerun with --submit")


if __name__ == "__main__":
    main()
