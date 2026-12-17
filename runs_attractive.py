"""Submit the attractive-U scans: 8x8 and 12x12, U = 0 down to -12, at ~20% doping.

This is ``runs.py`` narrowed to one question.  ``runs.py`` sweeps the repulsive U
and the two neighbour interactions at one lattice size; here the sweep is the
*attractive* on-site interaction, U <= 0, and the batch is run twice, once per
lattice size, so that the 8x8 and the 12x12 can be read against each other at the
same filling.  Mode and grid are the ones ``runs.py --modes U`` uses -- ``--mode U``
on grid ``zip``, which takes the value list exactly as written and inserts nothing --
so the only new things here are the value list, the two sizes, and the shell check.

Filling.  The ask is ~20% doping, but a *closed* shell: the free dispersion's
occupied set has to be gapped at the Fermi level, or the twist response and every
free-band reference (``stiffness.free_stiffness``) is undefined, and the sampler is
asked to resolve a degenerate manifold it has no reason to pick within.  The two
fillings below are the closed shells nearest n = 0.8 on each lattice:

    8x8    Ne = 50   n = 0.781   doping 21.9%   shell gap 0.586 t
    12x12  Ne = 114  n = 0.792   doping 20.8%   shell gap 0.464 t

Nothing else is that close: on the 8x8 the next closed shells are Ne = 42
(n = 0.656) and Ne = 58 (n = 0.906), and on the 12x12, Ne = 98 and Ne = 122.  The
check is not hardcoded -- ``shell`` below recomputes it from (L, Ne, t, tprime) and
the script refuses to submit an open shell -- so changing --Ne or --tprime tells you
what you have rather than quietly running it.

U = 0 is deliberately in the list.  For a repulsive sweep it would be the free model
masquerading as a baseline, which is why ``runs.py``'s U scan starts at 2 and why
grid 'axes' is refused for a U mode; for an attractive one it is the physical end of
the scan -- the non-interacting Fermi sea the pairing grows out of -- and it is
exactly solvable, so it is also the batch's own check on the network.

add_pairing_bias stays 0.  The bias in the code is the d-wave one, which is the
wrong symmetry here: attractive U pairs in s-wave, and a d-wave bias would be a
headwind the optimizer has to undo at every point of the scan.

Nothing is submitted until you say so:

    python runs_attractive.py                  # show the sbatch commands
    python runs_attractive.py --submit         # submit them
    python runs_attractive.py --sizes 8        # only the 8x8
    python runs_attractive.py --values 0.0 -2.0 -4.0 -6.0 -8.0 -10.0 -12.0
    python runs_attractive.py --measure_only energy pair paircond
"""
import argparse
import os
import re
from math import lcm
from pathlib import Path

import numpy as np

# the mechanics that are not specific to a sweep.  CHAINS_PER_TASK_MULTIPLE is
# tachys' rebatching constraint and job_tasks just reads #SBATCH directives;
# `total`, `command` and `run_dir` are NOT imported, because runs.py's take their
# sweep from its module-level SWEEPS/L/Ne and this script's sweep is a different one.
from runs import CHAINS_PER_TASK_MULTIPLE, job_tasks

MODE = "U"          # the on-site interaction as the swept parameter
GRID = "zip"        # the value list exactly as written: no origin inserted

#: the scan itself, as strings so that what is submitted is what is printed.
#: argparse reads a leading-dash token as a value, not a flag, when it looks like a
#: negative number -- which "-12.0" does and "-12." does not, so keep the decimals.
VALUES = ["0.0", "-1.0", "-2.0", "-3.0", "-4.0", "-5.0", "-6.0",
          "-7.0", "-8.0", "-9.0", "-10.0", "-11.0", "-12.0"]

#: L -> (Ne, nodes, ntasks-per-node, walltime).  Ne is the closed shell nearest
#: 20% doping on that lattice (see the module docstring); the resources are
#: job.sh's, scaled down for the 8x8, which is a quarter the sites of the 12x12.
SIZES = {
    8:  dict(Ne=50,  nodes=1, ntasks=4, time="12:00:00"),
    12: dict(Ne=114, nodes=2, ntasks=4, time="24:00:00"),
}

# parameters shared by every system of every batch
t      = 1.0
tprime = 0.0        # plain Hubbard: the shell structure above is the t' = 0 one

# network
nhead        = 16
f            = 4
num_layers   = 6
film_hidden  = 64
pairing_bias = 0    # d-wave bias, wrong symmetry for attractive U -- see docstring

# optimization
N_steps = 5000
eta     = 0.005

#: chains in the whole batch, split evenly over the systems -- a budget, rounded
#: per size by `total` to something that actually divides.  13 systems at 8 tasks
#: rounds 8192 to 8320, i.e. 640 chains each.
N_mc = 8192


def shell(L, Ne, t=1.0, tprime=0.0, tol=1e-9):
    """``(n, doping, gap)`` of this filling in the free band; gap 0.0 if open.

    The same band and the same test as ``stiffness.free_stiffness``, which is what
    decides whether a measured stiffness has a reference at all: fill the L x L
    PBC dispersion to Ne/2 levels per spin and look at the gap across the Fermi
    level.  Duplicated rather than imported because stiffness.py pulls in the
    analysis stack and this script has to run wherever you submit from; it is a
    dispersion and a sort, and if it ever disagrees with stiffness.py the honest
    fix is to make this match that one.
    """
    m = Ne // 2
    if 2 * m != Ne or not 0 < m < L * L:
        return Ne / L ** 2, 1 - Ne / L ** 2, 0.0
    k = np.arange(L) * 2.0 * np.pi / L
    kx, ky = np.meshgrid(k, k, indexing="ij")
    band = np.sort((-2.0 * t * (np.cos(kx) + np.cos(ky))
                    - 4.0 * tprime * np.cos(kx) * np.cos(ky)).ravel())
    gap = float(band[m] - band[m - 1])
    n = Ne / L ** 2
    return n, 1 - n, gap if gap > tol else 0.0


def total(n_systems, tasks, budget):
    """``budget`` rounded to the closest batch width this run can actually use.

    runs.py's `total`, with the system count passed in rather than read off a mode.
    Every system carries the same number of chains and each system's block is
    sharded over all tasks, so a runnable total is a multiple of
    ``tasks * lcm(n_systems, 4)`` -- the 4 being tachys' rebatching constraint,
    which bites on the chains *per task*, not on the total.
    """
    step = max(tasks, 1) * lcm(n_systems, CHAINS_PER_TASK_MULTIPLE)
    return max(step, step * ((budget + step // 2) // step))


def run_dir(L, Ne, n_mc, n_systems):
    """the states/ directory run_fnqs.py writes for this sweep.

    Mirrors run_fnqs.py's own stem (and runs.py's `run_dir`), so it goes stale with
    them -- a measurement job then fails on a missing checkpoint rather than
    silently resuming the wrong one.  A mode that sweeps U has no single U to name,
    so the stem carries no ``_U...``.
    """
    return (f"states/fNQS_{MODE}_L{L}_Ne{Ne}_t{t}"
            f"_Nmc{n_mc // n_systems}_sbp{nhead}_{f}_{num_layers}_lr{eta}")


def command(L, Ne, values, n_mc, measure_only=None, only_systems=None):
    """the run_fnqs.py invocation for this size, training or measuring.

    A measurement job rebuilds the batch exactly as training did -- same mode, same
    values, same grid, same N_mc -- even when --only_systems narrows what is
    measured: foundation_sbp.standardiser takes the FiLM conditioning scale from the
    whole coupling table, so a batch built from fewer systems conditions the network
    differently and measures a different wavefunction.  Hence one builder for both.

    ``--U`` is not passed: the mode sweeps U, run_fnqs.py drops a swept parameter
    from the fixed ones, and passing it would read as if the batch ran at that U.
    """
    cmd = (f"run_fnqs.py --L {L} --Ne {Ne} --t {t} --tprime {tprime}"
           f" --mode {MODE} --values_a {' '.join(values)} --grid {GRID}"
           f" --N_mc {n_mc} --nhead {nhead} --f {f} --num_layers {num_layers}"
           f" --film_hidden {film_hidden} --add_pairing_bias {pairing_bias}")
    if not measure_only:
        return cmd + f" --N_steps {N_steps} --eta {eta}"
    # --eta is still passed: run_fnqs.py builds the optimizer before it looks at
    # --measure_only, and the stem carries lr, so a different one would not resolve
    cmd += (f" --eta {eta}"
            f" --load_checkpoint {run_dir(L, Ne, n_mc, len(values))}/checkpoints"
            f" --measure_only " + " ".join(measure_only))
    if only_systems:
        cmd += " --only_systems " + " ".join(only_systems)
    return cmd


def job_script(template, nodes, ntasks, time):
    """job.sh with this size's resources substituted in.

    --gres is rewritten alongside --ntasks-per-node: tachys needs one task per GPU,
    and job.sh's own comment says to keep them equal.
    """
    for pattern, value in ((r"(--nodes=)\d+", nodes),
                           (r"(--ntasks-per-node=)\d+", ntasks),
                           (r"(--gres=gpu:)\d+", ntasks),
                           (r"(--time=)[\d:]+", time)):
        template, n = re.subn(pattern, lambda m: f"{m.group(1)}{value}", template)
        if not n:
            raise SystemExit(f"job.sh has no {pattern.strip('()')} directive to set; "
                             "the template changed -- fix job_script()")
    return template


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", nargs="+", type=int, default=sorted(SIZES),
                   choices=sorted(SIZES), help="lattice sizes to submit (default: both)")
    p.add_argument("--values", nargs="+", default=VALUES, metavar="U",
                   help=f"the U values of the scan (default: {' '.join(VALUES)})")
    p.add_argument("--Ne", type=int, default=None,
                   help="override the closed-shell filling, for every size submitted")
    p.add_argument("--N_mc", type=int, default=N_mc,
                   help=f"chain budget, rounded per size (default {N_mc})")
    p.add_argument("--open_shell", action="store_true",
                   help="submit even if the filling is an open shell (it will have no "
                        "free-band reference and a divergent twist response)")
    p.add_argument("--measure_only", nargs="+", default=None, metavar="GROUP",
                   help="submit measurement jobs instead of training ones: resume each "
                        "scan's checkpoint and measure only these observable groups "
                        "(run_fnqs.py's own flag -- energy, density, holespin, "
                        "holeholespin, spin, pair, bonds, paircond, mixed, translation, "
                        "or 'all'). Name the groups you are missing rather than 'all'")
    p.add_argument("--only_systems", nargs="+", default=None, metavar="WHICH",
                   help="with --measure_only: measure only these systems, by index. The "
                        "batch is still built in full, which is required")
    p.add_argument("--submit", action="store_true", help="actually sbatch the jobs")
    args = p.parse_args()
    if args.only_systems and not args.measure_only:
        raise SystemExit("--only_systems applies to --measure_only jobs")

    os.makedirs("log_output", exist_ok=True)
    with open("job.sh") as fh:
        base = fh.read()

    n_systems = len(args.values)
    for L in args.sizes:
        spec = SIZES[L]
        Ne = spec["Ne"] if args.Ne is None else args.Ne
        n, doping, gap = shell(L, Ne, t, tprime)
        if not gap and not args.open_shell:
            raise SystemExit(
                f"L = {L}, Ne = {Ne} is an OPEN shell of the t = {t:g}, t' = {tprime:g} "
                f"band: a level sits at the Fermi energy, so the free stiffness diverges "
                f"and the state has no band reference. Pick a closed shell "
                f"(the ones near 20% doping are {SIZES[L]['Ne']} on the {L}x{L}), or pass "
                f"--open_shell if you mean it.")

        template = job_script(base, spec["nodes"], spec["ntasks"], spec["time"])
        tasks = job_tasks(template)
        n_mc = total(n_systems, tasks, args.N_mc)
        kind = "measure" if args.measure_only else "attrU"
        script = f"job_{kind}_L{L}.sh"
        with open(script, "w") as fh:
            fh.write(template.replace(
                "run_fnqs.py",
                command(L, Ne, args.values, n_mc, args.measure_only, args.only_systems)))

        sbatch = f"sbatch --job-name={kind}_L{L}_Ne{Ne} {script}"
        print(f"{sbatch}\n"
              f"    U = {args.values[0]} ... {args.values[-1]}, {n_systems} systems"
              f" x {n_mc // n_systems} chains = {n_mc} in all"
              f"   ({tasks} task(s): {spec['nodes']} x {spec['ntasks']}, {spec['time']})"
              + ("" if n_mc == args.N_mc else f"   [rounded from N_mc = {args.N_mc}]")
              + f"\n    Ne = {Ne}: n = {n:.4f}, doping {100 * doping:.1f}%, "
              + (f"closed shell, gap {gap:.3f} t" if gap else "*** OPEN SHELL ***"))
        if args.measure_only:
            checkpoint = Path(run_dir(L, Ne, n_mc, n_systems)) / "checkpoints"
            print(f"    measuring {', '.join(args.measure_only)}"
                  + (f" on {' '.join(args.only_systems)}" if args.only_systems else "")
                  + f"\n    resuming {checkpoint}"
                  + ("" if checkpoint.exists() else
                     "   *** NOT FOUND -- check --Ne/--N_mc/--values against the run ***"))
        if args.submit:
            os.system(sbatch)

    if not args.submit:
        print("\nnothing submitted; rerun with --submit")


if __name__ == "__main__":
    main()
