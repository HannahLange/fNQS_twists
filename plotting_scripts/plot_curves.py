#!/usr/bin/env python
# --------------------------------------------------------------------------- #
# A copy of ~/FH+V_AFQMC/fNQS/plotting_scripts/plot_curves.py, taken on 2026-12-14, so
# that this directory draws its own figures without that tree on sys.path.  Here
# the scripts' HERE is fNQS_twists/ -- its own states/, results/ and figures/ --
# and HERE.parent is Tachys/, which carries plotstyle.py and NQS/plot_nqs.py.
# The two copies are independent from here on: a change wanted in both has to be
# made in both.
# --------------------------------------------------------------------------- #
"""The optimization curve of every system of a foundation run, against NQS where it exists.

A foundation run trains one network on many Hamiltonians at once, and writes one
curve per system next to the batch-wide curve it was actually optimized on.  This
draws them: a panel per system, in sweep order, each with the converged energy of
the matching single-system ``NQS/`` run as a horizontal line.

The match is on the *physical* system and not on the file stem.  Both codes build
the stem as ``L{L}_Ne{Ne}_{tag}_Nmc{...}_sbp{...}``, so everything before
``_Nmc`` is the Hamiltonian and everything after it is how the run was done -- the
foundation run has its own walker count, architecture and learning rate, and
comparing it only with an NQS run that happened to share all three would compare
almost nothing.  A system with no NQS counterpart is drawn without a line and
said so in its panel.

What the comparison is and is not: the NQS line is itself variational, not exact,
so a foundation curve *below* it is a better state and not an error.  The two
carry different Monte Carlo noise, and the line's band is the spread of its own
trace over the averaging window, not a variational error bar.

Beside that figure it draws a second one: Var(E_loc)/N, averaged over the last
steps of the run, as a *map* over the parameters the sweep varies -- the t'-t_n
plane for the `hopping` mode, a strip for the one-parameter interaction sweeps.
The per-system variance is the convergence diagnostic, and a panel each is only
readable for a sweep of a few; the map takes the whole sweep at once and says
which corner of it the shared network is fitting worst.  It covers every system,
including the ones with no NQS counterpart that the curve figure leaves out.

    python plot_curves.py                        # every foundation run in states/
    python plot_curves.py --run '*Vd*'           # one of them
    python plot_curves.py --systems '*Vd-1.0*'   # a few of its systems
    python plot_curves.py --no-varmap            # curves only
"""
import argparse
import fnmatch
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

SCRIPTS = Path(__file__).resolve().parent     # this folder: the sibling plotting scripts
HERE = SCRIPTS.parent                         # fNQS/: states/, results/ and figures/ live there
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.append(str(HERE.parent / "NQS"))   # append: NQS/ must not shadow fNQS/ modules
from plotstyle import (AFQMC_C, GRID, INK, INK_MUTED, REF_C, SEQ, SURFACE, TRIAL_C,
                       cat_colors, style, style_colorbar)
import free_fermion
from plot_nqs import obs_path

try:
    from hamiltonian import MODES
except ImportError as exc:      # noqa: F401 -- see below
    # `MODES` is metadata: which System fields each mode sweeps.  Reading it pulls in
    # hamiltonian.py, and with it tachys and jax -- the solver's dependencies, which a
    # plotting-only environment has no reason to carry and which take a GPU on import.
    # So the import is allowed to fail and the sweep's parameters are read off the
    # systems themselves instead (`varying_fields`); every other figure is unaffected.
    print(f"  hamiltonian.py not importable ({exc}); the swept parameters are read "
          "off the manifest instead")
    MODES = {}

#: the System fields a sweep can be built on, x axis first -- the order MODES declares
#: for the one mode that has two, `hopping`.  Only used when MODES could not be imported
#: or does not know the mode.
SWEEP_FIELDS = ("tprime", "tn", "U", "V", "Vd")


def varying_fields(systems):
    """the sweep's parameters, read off the systems: the fields that are not constant.

    MODES is the authority on what a mode sweeps; this is the fallback for when it is
    not importable.  It cannot invent an axis that is not in the data, and a run whose
    systems vary in one field gives exactly that field, so the one-parameter sweeps --
    V, V^d, U -- come out right without the solver being loaded."""
    return tuple(f for f in SWEEP_FIELDS
                 if f in systems[0] and len({float(s[f]) for s in systems}) > 1)

NQS_STATES = HERE.parent / "NQS" / "states"

#: (key, column of the energy file, axis label, log axis, value format).  The
#: files run_fnqs.py and run_nqs.py write are (step, E/N, Var(E_loc)/N), and the
#: variance is the convergence diagnostic -- it goes to zero for an exact
#: eigenstate -- so it spans decades and gets a log axis and its own figure
#: rather than a second scale crammed onto the energy panel.
#: The last field says whether the converged value excludes outliers first: the
#: variance does and the energy does not, see `converged`.
QUANTITIES = (
    ("curves",   1, r"$E/N$  $[t]$",                        False, "{:.4f}", False),
    ("variance", 2, r"$\mathrm{Var}(E_{loc})/N$  $[t^2]$",  True,  "{:.3e}", True),
)

#: every system's curve, in one colour.  A panel holds a single system, named in
#: its own title, so a hue per system carried no information -- it only suggested
#: a grouping that is not there.  The one distinction a panel does make is fNQS
#: against the NQS reference, and that is this colour against REF_C.
CURVE_C = AFQMC_C

#: the second ansatz, where --overlay draws one.  The third categorical slot, because
#: the other three are taken and all three are in the same panel: slot 1 is this run's
#: curve, slot 2 (TRIAL_C) is MEAS_C below, and REF_C is the NQS line.
OTHER_C = cat_colors(3)[2]

#: the exact level, where a system has one (the free-fermion point).  Ink, not a fourth
#: hue: it is not one more estimate to be told apart from the others, it is the answer
#: they are all approximating, and the dashes say it was computed and not sampled.
EXACT_C = INK


def build_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--states", type=Path, default=HERE / "states",
                   help="where the foundation runs are")
    p.add_argument("--nqs_states", type=Path, default=NQS_STATES,
                   help="the single-system runs the horizontal lines come from")
    p.add_argument("--run", default="*", metavar="PATTERN",
                   help="which foundation run(s) to draw (default: all of them)")
    p.add_argument("--overlay", default=None, metavar="PATTERN",
                   help="a second foundation run drawn into every panel, energy and "
                        "variance alike: the same sweep trained with a different ansatz. "
                        "Systems are matched on the Hamiltonian `tag` of the manifest, not "
                        "on the stem, because the stem carries the head and the walker "
                        "count -- which is exactly what differs.  Use it to put the SBP "
                        "(BCS) head beside the determinant one")
    p.add_argument("--overlay_states", type=Path, default=HERE / "states",
                   help="where --overlay is looked up (default: fNQS/states, so that a run "
                        "drawn out of fNQS_det/states can be compared with the pairing-head "
                        "run of the same sweep)")
    p.add_argument("--overlay_label", default=None, metavar="NAME",
                   help="what to call the overlay in the panels (default: read off its "
                        "directory name -- `sbp` is BCS, `det` is det)")
    p.add_argument("--systems", nargs="+", default=["*"], metavar="PATTERN",
                   help="which systems of the run to draw, matched against their stem; "
                        "several patterns draw their union, e.g. --systems '*tp0.2_tn0.0*' "
                        "'*tp0.0_tn0.5*'.  Naming systems also lifts the NQS filter: the "
                        "systems asked for are the systems drawn, whether or not they have "
                        "a single-system run to compare against")
    p.add_argument("--keep_open", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--png", action=argparse.BooleanOptionalAction, default=True,
                   help="also write this figure as its own PNG.  summary_pdf.py turns it off: there the "
                        "figure becomes a page of the run's summary PDF and a PNG "
                        "beside it would be a second copy to keep in step (default: on)")
    p.add_argument("--all_systems", action="store_true",
                   help="draw a panel for every system, not only those with an NQS run to "
                        "compare against (the default is the comparable ones plus the total)")
    p.add_argument("--total", choices=("auto", "batch", "drawn"), default="auto",
                   help="what the last panel holds.  batch: the batch-wide curve the run "
                        "was optimized on, every system of the sweep in it.  drawn: the "
                        "mean over the per-system curves this figure draws, which is that "
                        "objective restricted to them -- what to look at when a system has "
                        "been left out with --systems and its trace would otherwise come "
                        "back in through the total.  auto (default): drawn when --systems "
                        "left some of the sweep out, batch when the figure holds all of it")
    p.add_argument("--varmap", action=argparse.BooleanOptionalAction, default=True,
                   help="also draw the converged Var(E_loc)/N as a map over the swept "
                        "parameters -- the one view of the diagnostic that stays readable "
                        "for a sweep too wide to give a panel each (default: on)")
    p.add_argument("--clip", type=float, default=3.0, metavar="SIGMA",
                   help="exclude a step from every converged Var(E_loc) -- the map's and "
                        "the curve panels' alike -- when it lies more than this many "
                        "MAD-estimated sigmas from its window's median. Var(E_loc) spikes "
                        "upward whenever a walker lands in a tiny-amplitude configuration, "
                        "and one such step in a hundred otherwise sets a system's whole "
                        "value; the energies are never clipped, their scatter being "
                        "symmetric. 0 averages everything (default: 3)")
    p.add_argument("--varmap_window", type=int, default=100, metavar="N",
                   help="steps at the end of the run the variance map averages over. "
                        "Var(E_loc) is a Monte Carlo estimate off one step's walkers and "
                        "scatters from step to step by more than it varies across the "
                        "sweep, so a single step would map noise (default: 100)")
    p.add_argument("--var_source", choices=("auto", "trace"), default="auto",
                   help="where the variance map reads Var(E_loc)/N. 'auto' prefers the "
                        "energy_meas file -- measured at fixed parameters on the full "
                        "measurement batch -- and falls back to the optimization trace "
                        "per system where it is missing; 'trace' always uses the trace, "
                        "which is the smaller sample and is averaged over correlated "
                        "steps (default: auto)")
    p.add_argument("--window", type=int, default=200,
                   help="steps at the end of a run the converged energy averages over")
    p.add_argument("--ncols", type=int, default=0,
                   help="panels per row (default: roughly square)")
    p.add_argument("--results", type=Path, default=HERE / "results",
                   help="where the measured-energy files (energy_meas_<stem>.npy) are")
    p.add_argument("--outdir", type=Path, default=HERE / "figures", help="where the figures go")
    p.add_argument("--dpi", type=int, default=160, help="raster resolution")
    return p


#: median absolute deviation -> standard deviation, for a normal distribution
MAD_TO_SIGMA = 1.4826


def mad_keep(values, clip):
    """mask of the entries within `clip` MAD-estimated sigmas of the median.

    The median and the MAD are used rather than the mean and the standard
    deviation because they are themselves unaffected by the outliers: an interval
    built from the mean would be widened by the very points it is meant to catch.
    Everything is kept when the window is tiny, when `clip <= 0`, or when more than
    half of it is one value (MAD = 0, so the interval has no width).
    """
    v = np.asarray(values, dtype=float)
    if clip <= 0 or v.size < 4:
        return np.ones(v.shape, dtype=bool)
    median = np.median(v)
    sigma = MAD_TO_SIGMA * np.median(np.abs(v - median))
    if sigma <= 0:
        return np.ones(v.shape, dtype=bool)
    return np.abs(v - median) <= clip * sigma


def converged(series, window, clip=0.0):
    """(mean, standard error) of a curve over its last `window` steps.

    This is the scatter of the optimization trace, not a Monte Carlo error bar:
    it says how settled the run is, not how far the state is from the truth.

    `clip > 0` drops outliers first (see `mad_keep`).  It is used for Var(E_loc)
    and not for the energy: the per-step variance is a second moment off finitely
    many walkers and is strongly skewed -- over these runs its window mean sits
    about one robust sigma above its median -- while the energy's own scatter is
    symmetric to within a hundredth of a sigma, so clipping it would remove nothing
    and stop the quoted number being a plain average.
    """
    last = np.asarray(series)[-window:]
    last = last[np.isfinite(last)]
    if last.size < 2:
        return (float(last[0]) if last.size else float("nan")), 0.0
    keep = mad_keep(last, clip)
    if np.count_nonzero(keep) >= 2:
        last = last[keep]
    return float(last.mean()), float(last.std(ddof=1) / np.sqrt(len(last)))


def nqs_match(stem, nqs_states):
    """[(path, N_mc)] of the single-system runs for the same Hamiltonian as `stem`.

    Everything before ``_Nmc`` is the Hamiltonian; what follows is the run.  More
    than one NQS run can share a Hamiltonian (a different walker count or
    architecture), so all of them are returned, most-sampled first."""
    prefix = stem.split("_Nmc")[0]
    out = []
    for path in sorted(nqs_states.glob(f"{prefix}_Nmc*")):
        curve = path / "energy.npy"
        if not curve.exists():
            continue
        tail = path.name[len(prefix) + len("_Nmc"):]
        out.append((curve, int(tail.split("_")[0])))
    return sorted(out, key=lambda e: -e[1])


def varying(systems, names):
    """the indices of the couplings that are not the same for every system"""
    table = np.array([s["couplings"] for s in systems], dtype=float)
    return [i for i in range(table.shape[1]) if np.ptp(table[:, i]) > 1e-12]


#: colour of the measured level -- slot 2, so it is neither the fNQS curve (slot 1)
#: nor the NQS reference (neutral ink)
MEAS_C = TRIAL_C


def measured_energy(results_dir, stem, sites):
    """(E/N, error of E/N, Var(E_loc)/N, N_mc) from the run's energy_meas file.

    None when the run predates the `energy` group or it was not measured.  The file
    stores Var(E_loc)/N, so the error of the mean of E/N is
    sqrt(Var(E_L)/N_mc)/N = sqrt((Var(E_loc)/N) / (N * N_mc)) -- a Monte Carlo error,
    unlike the curve's, which is the scatter of the optimization window.
    """
    path = obs_path(results_dir, "energy_meas", stem)
    if not path.exists():
        return None
    try:
        e, var, n_mc = (float(x) for x in np.load(path))
    except (ValueError, OSError):
        return None
    if not (sites > 0 and n_mc > 0):
        return None
    return e, float(np.sqrt(max(var, 0.0) / (sites * n_mc))), var, n_mc


def sites_of(stem):
    """N from a stem that starts L{L}_Ne{Ne}_... (L*L) or L{Lx}x{Ly}_Ne{Ne}_... (Lx*Ly),
    or None if it does not."""
    m = re.match(r"L(\d+)(?:x(\d+))?_", str(stem))
    if not m:
        return None
    return int(m.group(1)) * int(m.group(2) or m.group(1))


def free_energy(manifest, system):
    """E/N of the non-interacting ground state of this system, or None if it has none.

    At U = V = V^d = t_n = 0 the model is a tight-binding band and its ground state
    energy is exact, so that one point of a sweep has something to be read against that
    is not itself variational.  The band and the filling are `free_fermion.py`'s -- the
    same module the exact observables come from -- so the line and those values are one
    state and not two conventions.

    None where there is nothing to draw: an interacting system, an odd N_e, or a
    degenerate Fermi level, where the free ground state is an open shell rather than one
    determinant and no single energy is "the" free answer.
    """
    if any(float(system.get(f, 0.0)) for f in ("U", "V", "Vd", "tn")):
        return None
    L, Ne = int(manifest.get("L", 0)), int(manifest.get("Ne", 0))
    if not L or not Ne:
        return None
    try:
        return free_fermion.energy(L, L, Ne, float(system.get("t", 1.0)),
                                   float(system.get("tprime", 0.0)))
    except ValueError as exc:                # odd N_e, or an open shell
        print(f"  no exact line for {system.get('label', '?')}: {exc}")
        return None


def draw_panel(ax, step, value, label, window, reference, colour, log=False, fmt="{:.4f}",
               clip=0.0, measured=None, other=None, other_label="other",
               this_label="fNQS", exact=None):
    """one system: its curve, its converged level, the NQS line and the measured level

    `measured` is (value, error or None): the same quantity measured once on the full
    measurement batch rather than read off the training trace.  It is the number to
    quote -- the curve level is an average over correlated optimization steps whose
    band says only how settled the run is -- so it is drawn solid and the curve level
    stays dotted.
    """
    ax.plot(step, value, color=colour, lw=1.2, alpha=0.95)
    mean, err = converged(value, window, clip)
    ax.axhline(mean, color=colour, lw=1.0, ls=(0, (1, 2)))

    note = [(f"{this_label:<5} " + fmt.format(mean), colour)]
    # the same sweep with the other ansatz: the whole trace, not only its level, because
    # which head converges *faster* is as much of the answer as where it lands
    other_mean = None
    if other is not None:
        # under this run's curve: the panel belongs to the run it is a panel of, and two
        # traces of the same width fight for the same pixels wherever they agree
        ax.plot(other[:, 0], other[:, 1], color=OTHER_C, lw=1.0, alpha=0.75, zorder=1.9)
        other_mean, _ = converged(other[:, 1], window, clip)
        ax.axhline(other_mean, color=OTHER_C, lw=1.0, ls=(0, (1, 2)))
        note.append((f"{other_label:<5} " + fmt.format(other_mean), OTHER_C))
    if measured is not None:
        meas, meas_err = measured
        ax.axhline(meas, color=MEAS_C, lw=1.4)
        if meas_err:
            ax.axhspan(meas - meas_err, meas + meas_err, color=MEAS_C, alpha=0.25, lw=0)
        note.append(("meas  " + fmt.format(meas), MEAS_C))
    # the exact level, where the system has one: a solid line with no band, because it
    # carries no Monte Carlo error.  It is drawn before the NQS line so that the
    # variational lines sit on top of it
    if exact is not None:
        ax.axhline(exact, color=EXACT_C, lw=1.4, ls=(0, (5, 2)), zorder=1.95)
        note.append(("free  " + fmt.format(exact), EXACT_C))
        note.append((f"$\\Delta$ = {mean - exact:+.4f}  (vs free)", INK))
    if reference is not None:
        ref_mean, ref_err, n_mc = reference
        ax.axhline(ref_mean, color=REF_C, lw=1.4)
        ax.axhspan(ref_mean - ref_err, ref_mean + ref_err, color=REF_C, alpha=0.25, lw=0)
        note.append(("NQS   " + fmt.format(ref_mean) + f"  ($N_{{mc}}={n_mc}$)", REF_C))
        # a difference is the readable comparison on a linear quantity and a ratio
        # on one that spans decades
        gap = (f"ratio = {mean / ref_mean:.2f}" if log and ref_mean
               else f"$\\Delta$ = {mean - ref_mean:+.4f}")
        note.append((gap, INK if abs(mean - ref_mean) > 5 * max(err, 1e-12) else INK_MUTED))
    else:
        note.append(("no NQS run", INK_MUTED))
    if other_mean is not None:
        gap = (f"ratio = {mean / other_mean:.2f}" if log and other_mean
               else f"$\\Delta$ = {mean - other_mean:+.4f}")
        note.append((f"{gap}  (vs {other_label})", INK))

    # the first steps fall by orders of magnitude; the y range is taken from the
    # last 90% so the comparison with the line is not squashed into a corner
    tail = np.asarray(value)[len(value) // 10:]
    lo, hi = float(np.min(tail)), float(np.max(tail))
    if other is not None:
        other_tail = other[len(other) // 10:, 1]
        lo, hi = min(lo, float(np.min(other_tail))), max(hi, float(np.max(other_tail)))
    if reference is not None:
        lo, hi = min(lo, reference[0]), max(hi, reference[0])
    if measured is not None:
        lo, hi = min(lo, measured[0]), max(hi, measured[0])
    if exact is not None:
        lo, hi = min(lo, exact), max(hi, exact)
    if log:
        lo = max(lo, 1e-12)
        ax.set_yscale("log")
        ax.set_ylim(lo / 1.6, hi * 1.6)
    else:
        pad = 0.08 * max(hi - lo, 1e-6)
        ax.set_ylim(lo - pad, hi + pad)

    if label:
        ax.set_title(label, fontsize=8.5, color=INK, pad=4)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    style(ax)
    note_box(ax, note)
    return mean, err


def note_box(ax, note, size=7):
    """the corner box of numbers, each line in the colour of the curve it is about.

    One Text per line, because a Text has one colour; the joined block is drawn first
    in no colour at all, which is what puts the single rounded box behind all of them
    instead of one box per line.
    """
    block = ax.text(0.97, 0.95, "\n".join(t for t, _ in note), transform=ax.transAxes,
                    ha="right", va="top", fontsize=size, color="none",
                    bbox=dict(boxstyle="round,pad=0.3", fc=SURFACE, ec=GRID, lw=0.7))
    for i, (text, colour) in enumerate(note):
        ax.annotate(text, xy=(0.97, 0.95), xycoords="axes fraction",
                    xytext=(0, -i * 1.3 * size), textcoords="offset points",
                    ha="right", va="top", fontsize=size, color=colour,
                    zorder=block.get_zorder() + 1)
    return block


#: the variance column of an energy file, named once so the map and the curves agree
VAR_COLUMN = 2

#: how a swept ``System`` field is written on an axis
AXIS_LABEL = {"tprime": r"$t'$", "tn": r"$t_n$", "V": r"$V$", "Vd": r"$V^{\mathrm{d}}$",
              "U": r"$U$"}

def robust_mean(values, clip=3.0):
    """(mean, kept, total) of `values` with outliers excluded.

    Var(E_loc) at one step is a Monte Carlo estimate off that step's walkers, and
    its distribution is heavy-tailed on the high side: a single walker that lands
    in a tiny-amplitude configuration gives a local energy far from the rest and
    throws a spike that is orders of magnitude above the trend.  Averaged plainly,
    one such step in a hundred sets the system's whole value, and the map then
    shows where the spikes fell rather than which systems are converged.

    Outliers are those more than `clip` MAD-estimated sigmas from the median -- the
    median and the MAD are themselves unaffected by the spikes, which is the point;
    an interval built from the mean and the standard deviation would be widened by
    the very points it is meant to catch.  `clip <= 0` averages everything.
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not v.size:
        return np.nan, 0, 0
    keep = mad_keep(v, clip)
    if np.count_nonzero(keep) < 2:      # nothing survives: the median is the estimate
        return float(np.median(v)), int(np.count_nonzero(keep)), int(v.size)
    return float(v[keep].mean()), int(np.count_nonzero(keep)), int(v.size)


def sweep_grid(manifest, systems, values):
    """`values`, one per system, laid out over the parameters the mode sweeps.

    Returns (grid, x_values, y_values, x_name, y_name); `y_values` is None for a
    one-parameter sweep, which becomes a single row.  The axes are the mode's own
    ``System`` fields rather than the conditioning vector, because a nonzero t_n
    renormalises t and the dimensionless tp/t, tn/t are then not on a grid at all
    even when the bare ones are.

    A two-parameter mode only makes a plane if its systems fill the full product:
    the default `axes` grid sweeps one parameter off zero at a time, so its systems
    lie on a cross and reshaping them would invent the corners.
    """
    names = MODES.get(manifest.get("mode"), ((),))[0] or varying_fields(systems)
    if not names or any(n not in systems[0] for n in names):
        return None
    if len(names) == 1:
        xs = sorted({float(s[names[0]]) for s in systems})
        if len(xs) != len(systems):
            return None
        grid = np.full((1, len(xs)), np.nan)
        for s, value in zip(systems, values):
            grid[0, xs.index(float(s[names[0]]))] = value
        return grid, xs, None, names[0], None
    # t' across and t_n up: the two axes of the hopping sweep, in the order the mode
    # declares them
    xs = sorted({float(s[names[0]]) for s in systems})
    ys = sorted({float(s[names[1]]) for s in systems})
    if len(xs) * len(ys) != len(systems):
        return None
    grid = np.full((len(ys), len(xs)), np.nan)
    for s, value in zip(systems, values):
        grid[ys.index(float(s[names[1]])), xs.index(float(s[names[0]]))] = value
    return grid, xs, ys, names[0], names[1]


def tick_subset(n, most=12):
    """indices of at most `most` ticks, evenly spread, always including the ends"""
    if n <= most:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, most).round().astype(int))


def sweep_variance(args, model_dir, manifest, systems, curves):
    """(have, values, laid_out, source) -- the converged Var(E_loc)/N over a sweep.

    The numbers behind the variance figure, without drawing it: the per-system
    variance, measured at fixed parameters where that file exists and read off the end
    of the optimization curve where it does not, laid out over the swept parameters.
    `plot_varmap` draws one run's; plot_V_phi.py asks for several and puts them on one
    axes, which is the comparison a single run's page cannot make.  Returns None, with
    the reason printed, when there is nothing to draw.
    """
    have = [(s, np.asarray(c)) for s, c in zip(systems, curves)
            if c is not None and len(np.asarray(c))]
    if not have:
        print(f"  {model_dir.name}: no per-system curve yet, no variance map")
        return None

    window = args.varmap_window
    stats = [robust_mean(np.asarray(c)[-window:, VAR_COLUMN], args.clip)
             for _, c in have]
    trace = np.array([mean for mean, _, _ in stats])
    kept = sum(k for _, k, _ in stats)
    seen = sum(n for _, _, n in stats)

    # The trace column is Var(E_loc) off one optimization step's walkers, at the
    # training budget and still drifting; `energy_meas` is the same quantity measured
    # afterwards at fixed parameters on the measurement batch, which is the larger
    # sample and the number to quote.  Prefer it per system, so a sweep measured only
    # in part still draws every cell rather than none.
    chains = [None] * len(have)
    if getattr(args, "var_source", "auto") != "trace":
        for i, (s_i, _) in enumerate(have):
            meas = measured_energy(args.results, s_i["stem"], sites_of(s_i["stem"]) or 0)
            if meas is not None:
                trace[i], chains[i] = meas[2], meas[3]
    values = trace
    n_meas = sum(c is not None for c in chains)
    laid_out = sweep_grid(manifest, [s for s, _ in have], values)
    if laid_out is None:
        print(f"  {model_dir.name}: the systems do not fill a grid of the swept "
              f"parameters, no variance map (an 'axes' sweep of two parameters lies "
              f"on a cross, not a plane)")
        return None

    excluded = (f", {seen - kept} outlier point(s) of {seen} dropped"
                if args.clip > 0 else "")
    fallback = f"mean of the last {window} steps{excluded}"
    if n_meas == len(have):
        budgets = sorted({int(c) for c in chains if c is not None})
        source = ("measured at fixed parameters on "
                  + "/".join(str(b) for b in budgets) + " chains")
    elif n_meas:
        source = f"measured for {n_meas} of {len(have)} systems, else the {fallback}"
    else:
        source = fallback
    return have, values, laid_out, source


def plot_varmap(args, model_dir, manifest, systems, curves):
    """one run's converged Var(E_loc)/N over its sweep: a curve, or a map on a plane.

    The per-system variance is the convergence diagnostic -- it goes to zero for an
    exact eigenstate, unlike the batch-wide one, which also carries the spread of
    energies *between* the systems.  As a panel per system it is only readable for a
    sweep of a few; over the swept parameters it says in one look which corner of the
    sweep the shared network is fitting worst.

    Every system is drawn, including the ones with no NQS counterpart that the curve
    figure leaves out: the question here is about the batch as a whole.
    """
    got = sweep_variance(args, model_dir, manifest, systems, curves)
    if got is None:
        return None
    have, values, laid_out, source = got
    grid, xs, ys, x_name, y_name = laid_out

    # a log scale: the variance spans decades across a sweep, as it does along a run.
    # A non-positive value is a Monte Carlo artefact of a nearly converged system
    # (Var = <E^2> - <E>^2 off finitely many bins) and is left blank, not clipped.
    finite = grid[np.isfinite(grid) & (grid > 0)]
    if not finite.size:
        print(f"  {model_dir.name}: every variance is non-positive, no map")
        return None
    masked = np.ma.masked_invalid(np.where(grid > 0, grid, np.nan))

    # A one-parameter sweep is a *curve*: the variance spans decades across it, and on
    # one row of colour cells those decades are a shade each -- the reader cannot see
    # that U = 0 sits two orders above its neighbours, only that it is darker.  Drawn
    # against the coupling on a log axis, the same numbers are read off directly.  The
    # colour map stays for the two-parameter sweeps, where there is no axis left to put
    # the value on.
    one_row = ys is None
    fig = plt.figure(figsize=(7.4, 3.6 if one_row else 6.4),
                     layout="constrained", facecolor=SURFACE)
    ax = fig.add_subplot(111)
    im = None
    if one_row:
        # the grid's own row, so the points are in sweep order and a non-positive
        # variance is the gap `masked` already made of it
        ax.plot(xs, masked[0], color=TRIAL_C, lw=1.6, marker="o", ms=5.5,
                mfc=SURFACE, mew=1.4, zorder=3)
        ax.set_yscale("log")
        ax.set_ylabel(r"$\mathrm{Var}(E_{loc})/N$  $[t^2]$")
        ax.set_xlabel(AXIS_LABEL.get(x_name, x_name) + "  $[t]$")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        style(ax)
    else:
        im = ax.imshow(masked, cmap=SEQ, norm=LogNorm(vmin=float(finite.min()),
                                                      vmax=float(finite.max())),
                       origin="lower", interpolation="nearest", aspect="equal")
        xt = tick_subset(len(xs))
        ax.set_xticks(xt)
        ax.set_xticklabels([f"{xs[i]:g}" for i in xt], fontsize=8)
        ax.set_xlabel(AXIS_LABEL.get(x_name, x_name) + "  $[t]$")
        yt = tick_subset(len(ys))
        ax.set_yticks(yt)
        ax.set_yticklabels([f"{ys[i]:g}" for i in yt], fontsize=8)
        ax.set_ylabel(AXIS_LABEL.get(y_name, y_name) + "  $[t]$")
    ax.set_title(r"$\mathrm{Var}(E_{loc})/N$, " + source,
                 fontsize=9.5, color=INK, pad=5)
    if im is not None:
        for spine in ax.spines.values():
            spine.set_color(GRID)
        ax.tick_params(colors=INK_MUTED)
        cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.045)
        style_colorbar(cb)
        cb.set_label(r"$\mathrm{Var}(E_{loc})/N$  $[t^2]$", color=INK_MUTED, fontsize=8)

    worst, best = int(np.argmax(values)), int(np.argmin(values))
    labels = [s["label"] for s, _ in have]
    steps = int(have[0][1][-1, 0])
    fig.suptitle(
        f"{model_dir.name}   |   {len(have)} systems, {steps} steps   |   "
        + ("log scale" if one_row else "log colour")
        + f"\nworst {labels[worst]}: {values[worst]:.2e}      "
        f"best {labels[best]}: {values[best]:.2e}",
        fontsize=8.5, color=INK_MUTED, linespacing=1.6,
        y=1.0 + 0.62 / fig.get_figheight())

    out = args.outdir / f"varmap_{model_dir.name}.png"
    if args.png:
        args.outdir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=args.dpi, facecolor=SURFACE, bbox_inches="tight")
    if not getattr(args, "keep_open", False):
        plt.close(fig)
    print("  Variance map:", out if args.png else "(PDF page only)")
    return out


def tag_of(system):
    """the Hamiltonian tag of a manifest entry, from the entry or from its file name.

    ``tag`` is what the newer manifests carry; an older one has only ``energy_file``,
    which is ``energy_<tag>.npy`` and says the same thing."""
    if system.get("tag"):
        return system["tag"]
    return Path(system["energy_file"]).stem.removeprefix("energy_")


def head_of(name):
    """the ansatz a run's directory name says it used: the head, not the trunk"""
    if "_sbp" in name:
        return "BCS"
    if "_det" in name:
        return "det"
    return "other"


def overlay_curves(args, model_dir):
    """``(label, {tag: curve})`` of the run ``--overlay`` names, or ``(None, {})``.

    Keyed on the manifest's ``tag`` -- ``U12.0_t2.0_tp-0.5_tn-0.5`` -- which is the
    Hamiltonian and nothing else, so two runs of one sweep match however their head,
    walker count or learning rate differ.  A run that matches the pattern but is a
    different sweep simply shares no tags and overlays nothing.
    """
    if not args.overlay:
        return None, {}, None
    mode = json.loads((model_dir / "foundation.json").read_text()).get("mode")
    hits = sorted(p.parent for p in args.overlay_states.glob("fNQS*/foundation.json")
                  if (fnmatch.fnmatch(p.parent.name, args.overlay)
                      or fnmatch.fnmatch(p.parent.name, f"*{args.overlay}*"))
                  and p.parent != model_dir
                  # the same sweep or nothing: a V run matching the pattern shares no
                  # tag with a hopping one and would overlay an empty figure
                  and json.loads(p.read_text()).get("mode") == mode)
    if not hits:
        print(f"  no run in {args.overlay_states} matches --overlay {args.overlay!r}")
        return None, {}, None
    if len(hits) > 1:
        print(f"  --overlay {args.overlay!r} matches {len(hits)} runs; taking {hits[0].name}")
    other = hits[0]
    manifest = json.loads((other / "foundation.json").read_text())
    curves = {}
    for s in manifest["systems"]:
        path = other / s["energy_file"]
        if path.exists():
            curves[tag_of(s)] = np.load(path)
    # the batch-wide curve too: it is the objective the two heads were actually
    # optimized on, over the same 121 systems, so it is the one comparison of them
    # that is a single number per step rather than one per system
    total = other / manifest.get("energy_total", "energy.npy")
    total_curve = np.load(total) if total.exists() else None
    print(f"  overlay: {other.name}, {len(curves)} of {len(manifest['systems'])} curves"
          + ("" if total_curve is not None else ", no batch-wide curve"))
    return (args.overlay_label or head_of(other.name)), curves, total_curve


def plot_run(args, model_dir):
    """both figures of one foundation run: the energies, then the variances"""
    manifest = json.loads((model_dir / "foundation.json").read_text())
    patterns = [args.systems] if isinstance(args.systems, str) else list(args.systems)
    systems = [s for s in manifest["systems"]
               if any(fnmatch.fnmatch(s["stem"], pattern)
                      or fnmatch.fnmatch(s["stem"], f"*{pattern}*") for pattern in patterns)]
    if not systems:
        print(f"  {model_dir.name}: no system matches {patterns}")
        return None
    # systems named explicitly are systems wanted, NQS counterpart or not
    named = patterns != ["*"]

    # sweep order rather than training order: the grid then reads like the sweep
    axes_idx = varying(manifest["systems"], manifest["coupling_names"])
    systems.sort(key=lambda s: tuple(s["couplings"][i] for i in axes_idx))

    curves, nqs = [], []
    for s in systems:
        path = model_dir / s["energy_file"]
        curves.append(np.load(path) if path.exists() else None)
        hits = nqs_match(s["stem"], args.nqs_states)
        nqs.append((np.load(hits[0][0]), hits[0][1]) if hits else None)

    # A panel without an NQS line is a curve with nothing to read it against, and a sweep
    # has far more of those than of the other kind -- `hopping` draws 121 of them, which
    # is a sheet nobody can look at.  So by default only the systems that can be compared
    # are drawn, next to the batch-wide curve; the rest of the sweep's converged values
    # are in summary.py's table, which is where a number without a comparison belongs.
    total_systems = len(systems)
    # the map is of the whole sweep: it keeps the systems the NQS filter below drops and
    # also the ones --systems did not ask for a panel of, because which points get a panel
    # is a question about readability and the map is the view that needs no panels.  It is
    # drawn after the curves, so that it is the page that follows them.
    # ... and the systems named with --systems are the systems this figure is about,
    # the variance one included: a sweep point left off the panels would otherwise come
    # back as a cell of the map beside them
    sweep_systems = sorted(manifest["systems"] if not named else systems,
                           key=lambda s: tuple(s["couplings"][i] for i in axes_idx))
    sweep = (sweep_systems,
             [np.load(model_dir / s["energy_file"])
              if (model_dir / s["energy_file"]).exists() else None for s in sweep_systems])
    if not args.all_systems and not named:
        keep = [k for k, hit in enumerate(nqs) if hit is not None]
        systems = [systems[k] for k in keep]
        curves = [curves[k] for k in keep]
        nqs = [nqs[k] for k in keep]
        if not systems:
            print(f"  {model_dir.name}: no system has an NQS counterpart; "
                  f"only the batch-wide curve is drawn (--all_systems draws them all)")

    total = model_dir / manifest.get("energy_total", "energy.npy")
    other_label, other_curves, other_total = overlay_curves(args, model_dir)
    out = [plot_figure(args, model_dir, manifest, systems, curves, nqs, total,
                       total_systems, other_label, other_curves, other_total)]
    if args.varmap:
        varmap = plot_varmap(args, model_dir, manifest, *sweep)
        if varmap:
            out.append(varmap)
    return out


def mean_curve(curves):
    """the mean over several per-system curves, or None if there is nothing to average.

    The batch-wide curve a run writes is the mean of E_loc over all its walkers, and the
    systems hold equally many, so the mean over the per-system curves *is* that objective
    restricted to the systems averaged -- not a different quantity, a sum over fewer
    terms.  Curves of unequal length are cut to the shortest: a run still going writes
    its systems a step apart.
    """
    have = [np.asarray(c) for c in curves if c is not None and len(np.asarray(c))]
    if not have:
        return None
    n = min(len(c) for c in have)
    stack = np.stack([c[:n] for c in have])
    out = stack[0].copy()
    out[:, 1:] = stack[:, :, 1:].mean(axis=0)      # the step column is shared
    return out


def plot_figure(args, model_dir, manifest, systems, curves, nqs, total, total_systems,
                other_label=None, other_curves=None, other_total=None):
    """one figure holding both quantities for every drawn system, and the batch-wide curve"""
    panels = len(systems) + (1 if total.exists() else 0)
    # one row of E/N across every system and one row of Var(E_loc)/N under it, so each
    # quantity reads straight across as a line and the two stay aligned column by column.
    # --ncols wraps into further pairs of rows, which is what --all_systems needs.
    ncols = args.ncols or panels
    blocks = int(np.ceil(panels / ncols))

    fig = plt.figure(figsize=(3.5 * ncols, 4.4 * blocks), layout="constrained",
                     facecolor=SURFACE)
    gs = fig.add_gridspec(2 * blocks, ncols, hspace=0.12)

    def cell_axes(k):
        """(E axes, Var axes) of the k-th system: same column, the two rows of its block"""
        block, col = k // ncols, k % ncols
        top = fig.add_subplot(gs[2 * block, col])
        return top, fig.add_subplot(gs[2 * block + 1, col], sharex=top)

    tables = {key: [] for key, *_ in QUANTITIES}
    other_curves = other_curves or {}
    # with a second ansatz in the panel the first one needs naming too: "fNQS" would
    # describe both of them
    this_label = head_of(model_dir.name) if other_curves else "fNQS"
    for k, (s, history) in enumerate(zip(systems, curves)):
        if history is None:
            ax = fig.add_subplot(gs[2 * (k // ncols), k % ncols])
            ax.set_axis_off()
            ax.text(0.5, 0.5, f"{s['label']}\nno curve yet", ha="center", va="center",
                    fontsize=8, color=INK_MUTED, transform=ax.transAxes)
            continue
        axes = cell_axes(k)
        for ax, (key, column, ylabel, log, fmt, robust) in zip(axes, QUANTITIES):
            hit = nqs[k]
            # the reference is averaged exactly as the curve is, or the comparison
            # would be between two different estimators
            clip = args.clip if robust else 0.0
            reference = None if hit is None else converged(hit[0][:, column],
                                                           args.window, clip) + (hit[1],)
            # measured_energy returns (E/N, error of E/N, Var(E_loc)/N, N_mc), while
            # QUANTITIES' column is 1 for the energy and 2 for the variance.  Only the
            # energy carries a Monte Carlo error -- the error of a variance estimate is
            # not stored -- so the variance level is drawn as a bare line
            meas = measured_energy(args.results, s["stem"], sites_of(s["stem"]) or 0)
            measured = None if meas is None else (
                (meas[0], meas[1]) if column == 1 else (meas[2], None))
            twin = other_curves.get(tag_of(s))
            other = None if twin is None else np.column_stack((twin[:, 0], twin[:, column]))
            # only the energy has an exact value to be read against; the variance of
            # the exact state is zero, which is not a line on a log axis
            exact = free_energy(manifest, s) if column == 1 else None
            mean, _ = draw_panel(ax, history[:, 0], history[:, column],
                                 s["label"] if ax is axes[0] else "", args.window,
                                 reference, CURVE_C, log=log, fmt=fmt, clip=clip,
                                 measured=measured, other=other,
                                 other_label=other_label or "other",
                                 this_label=this_label, exact=exact)
            if k % ncols == 0:
                ax.set_ylabel(ylabel)
            tables[key].append((s["label"], mean, reference, measured))
        axes[0].tick_params(labelbottom=False)
        axes[1].set_xlabel("optimization step")

    if total.exists():
        axes = cell_axes(panels - 1)
        # the panel is the objective; which systems are in it is the question --total
        # answers.  A figure that leaves a system out of the panels and then shows a
        # total with it still inside is showing that system twice over.
        swept = len(manifest.get("systems", ())) or total_systems
        drawn = (args.total == "drawn"
                 or (args.total == "auto" and len(systems) < swept))
        history = mean_curve(curves) if drawn else None
        if history is None:
            drawn, history = False, np.load(total)
        for ax, (key, column, _, log, fmt, robust) in zip(axes, QUANTITIES):
            ax.plot(history[:, 0], history[:, column], color=INK, lw=1.2)
            tail = history[len(history) // 10:, column]
            clip = args.clip if robust else 0.0
            note = []
            if drawn:
                mine, _ = converged(history[:, column], args.window, clip)
                note = [(f"{this_label:<5} " + fmt.format(mine), INK)]
            if other_total is not None and not drawn:
                # the same objective with the other head, on the same batch: this is the
                # comparison the per-system panels can only make one system at a time,
                # and the only one the 120 systems without an NQS counterpart enter
                ax.plot(other_total[:, 0], other_total[:, column], color=OTHER_C,
                        lw=1.1, alpha=0.8, zorder=1.9)
                other_tail = other_total[len(other_total) // 10:, column]
                tail = np.concatenate((tail, other_tail))
                mine, _ = converged(history[:, column], args.window, clip)
                theirs, _ = converged(other_total[:, column], args.window, clip)
                gap = (f"ratio = {mine / theirs:.2f}" if log and theirs
                       else f"$\\Delta$ = {mine - theirs:+.4f}")
                note = [(f"{this_label:<5} " + fmt.format(mine), INK),
                        (f"{other_label or 'other':<5} " + fmt.format(theirs), OTHER_C),
                        (f"{gap}  (vs {other_label or 'other'})", INK)]
            if log:
                ax.set_yscale("log")
                ax.set_ylim(max(float(tail.min()), 1e-12) / 1.6, float(tail.max()) * 1.6)
            else:
                pad = 0.08 * max(float(np.ptp(tail)), 1e-6)
                ax.set_ylim(float(tail.min()) - pad, float(tail.max()) + pad)
            ax.grid(axis="y", color=GRID, lw=0.7)
            ax.set_axisbelow(True)
            style(ax)
            if note:
                note_box(ax, note)
        # the batch-wide variance never goes to zero however converged the run is:
        # it also carries the spread of energies *between* the systems, which is
        # physics and not error.  Only the per-system panels are a diagnostic.
        axes[0].set_title(
            f"mean over the {len(systems)} systems drawn   "
            f"(of {swept} optimized)" if drawn else
            "batch-wide curve (what was optimized)", fontsize=8.5, color=INK, pad=4)
        axes[0].tick_params(labelbottom=False)
        axes[1].set_xlabel("optimization step")

    for key, _, _, _, fmt, _robust in QUANTITIES:
        print(f"  {model_dir.name}  [{key}]")
        print(f"    {'system':34}{'fNQS curve':>14}{'measured':>14}"
              f"{'NQS':>14}{'fNQS/NQS':>11}{'NQS N_mc':>10}")
        for label, mean, reference, measured in tables[key]:
            cell = fmt.format(mean)
            meas = "-" if measured is None else fmt.format(measured[0])
            if reference is None:
                print(f"    {label:34}{cell:>14}{meas:>14}{'-':>14}{'-':>11}{'-':>10}")
            else:
                print(f"    {label:34}{cell:>14}{meas:>14}{fmt.format(reference[0]):>14}"
                      f"{mean / reference[0]:11.3f}{reference[2]:10d}")

    steps = max((len(c) for c in curves if c is not None), default=0)
    matched = sum(r is not None for r in nqs)
    # runs made before --N_mc_measure existed have no such key, and were measured
    # on the block they trained on; say which it was rather than assume
    measure = manifest.get("N_mc_measure", manifest["N_mc_per_system"])
    fig.suptitle(
        f"{model_dir.name}   |   mode {manifest['mode']}, grid {manifest['grid']},  "
        f"{manifest['n_systems']} systems x {manifest['N_mc_per_system']} chains "
        f"= {manifest['N_mc']} in all,  observables on {measure}/point   |   "
        f"{steps} steps so far"
        # two lines: on one row of panels the title is wider than the figure and runs
        # straight through the panel titles underneath it
        "\n"
        "top row $E/N$, bottom row $\\mathrm{Var}(E_{loc})/N$, a column per system   |   "
        + ("" if args.all_systems else
           f"drawn: the {matched} of {total_systems} systems with an NQS run, "
           "and the total (--all_systems for the rest)   |   ")
        + f"grey line: that run's converged value, band = its spread over "
          f"the last {args.window} steps"
        + (f";  orange line: E measured once on the {measure} measurement chains, "
           "band = its Monte Carlo error -- the dotted level above it is an average "
           "over correlated optimization steps and its band is not an error bar"
           if any(m is not None for _, _, _, m in tables[QUANTITIES[0][0]]) else "")
        + ("" if args.clip <= 0 else
           f";  the Var(E_loc) averages drop steps over {args.clip:g} MAD-sigmas "
           "from their median, the energies are plain means"),
        # the offset is an absolute half inch, not a fixed fraction: a figure with two
        # rows of panels is twice as tall and a fraction that clears the panel titles on
        # one of them leaves a gap on the other
        fontsize=8.5, color=INK_MUTED, linespacing=1.6,
        y=1.0 + 0.55 / fig.get_figheight())

    out = args.outdir / f"curves_{model_dir.name}.png"
    if args.png:
        args.outdir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=args.dpi, facecolor=SURFACE, bbox_inches="tight")
    # summary_pdf.py collects the figures this run opened and writes them as PDF pages,
    # so it asks for them to be left open; on the command line they are closed as before
    if not getattr(args, "keep_open", False):
        plt.close(fig)
    print("  Curves:", out if args.png else "(PDF page only)")
    return out


def main(args):
    runs = sorted(p.parent for p in args.states.glob("fNQS_*/foundation.json")
                  if fnmatch.fnmatch(p.parent.name, args.run)
                  or fnmatch.fnmatch(p.parent.name, f"*{args.run}*"))
    if not runs:
        raise SystemExit(f"no foundation run in {args.states} matches {args.run!r}")
    print(f"{len(runs)} foundation run(s):")
    for model_dir in runs:
        plot_run(args, model_dir)


if __name__ == "__main__":
    main(build_args().parse_args())
