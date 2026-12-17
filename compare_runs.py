#!/usr/bin/env python
"""One Hamiltonian, every run that solved it: are the solutions the same state?

The same physical system turns up in several runs -- the baseline
t' = t_n = V = V^d = 0 point sits in *every* foundation sweep, because each sweep
is built around it, and often in a single-system ``NQS/`` run as well.  Those are
independently optimized networks of the same ground state, so what they disagree
about is not physics: it is how far each optimization got, and how much the batch
it was trained in pulled it around.  This draws them against each other.

What is compared, and why those:
  * the training curve -- E/N and Var(E_loc)/N.  The energy says which state is
    the better variational one and the variance says how close any of them is to
    an eigenstate; a run can win on energy and lose on variance.
  * Phi over the four pair channels, the quantity the sweeps are read for.  If
    the runs disagree here while agreeing on the energy, the figure the sweeps
    are read off is resolution-limited by the optimization and not by N_mc.
    Phi is sqrt of the *signed* <C_p>, so a channel with no order has no Phi at
    all and its cell is empty, rather than holding the positive number |P(r)|
    would have produced.  An empty cell is a result.
  * the spin and d-wave profiles against |r|, which is where a disagreement
    shows up as a shape rather than as a single number.

Runs that share a file stem share their observable files, and the one that ran
last is the one on disk.  That is reported as a collision rather than quietly
compared, because the two columns would be the same measurement twice.

    python compare_runs.py                             # the Ne=50 baseline
    python compare_runs.py --system L8_Ne56_U8.0_t1.0_tp0.0_tn0.0
    python compare_runs.py --list                      # Hamiltonians to choose from
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "NQS"))
from plotstyle import GRID, INK, INK_MUTED, MARKERS, SURFACE, cat_colors, legend, style
from plot_nqs import (CP_FACTOR, PAIR_CHANNELS, Run, connected_correlation, densities,
                      order_parameter, pair_correlation, shell_profile, shell_table,
                      spin_correlation, stagger)

#: the physical part of a stem: everything before ``_Nmc``.  run_nqs.py and
#: run_fnqs.py both build the stem as Hamiltonian + how the run was done, so this
#: split is what lets a foundation system and a single-system run be recognised
#: as the same physics.
def hamiltonian_of(stem):
    return stem.split("_Nmc")[0]


class Source:
    """one run's answer for this Hamiltonian: where its curve is, where its observables are"""

    def __init__(self, label, kind, stem, curve, results, states):
        self.label, self.kind, self.stem = label, kind, stem
        self.curve, self.results, self.states = curve, results, states
        self.run = Run(stem, results, states)

    def energy(self):
        """(step, E/N, Var/N) or None -- the run's own per-system curve"""
        return np.load(self.curve) if self.curve and self.curve.exists() else None


def foundation_sources(states_dir, results_dir, hamiltonian):
    """every foundation run holding this Hamiltonian, as one Source each"""
    out = []
    for manifest_path in sorted(Path(states_dir).glob("fNQS_*/foundation.json")):
        try:
            manifest = json.loads(manifest_path.read_text())
        except (OSError, ValueError) as exc:
            print(f"  {manifest_path}: unreadable, left out ({exc})")
            continue
        for system in manifest.get("systems", []):
            stem = system.get("stem", "")
            if hamiltonian_of(stem) != hamiltonian:
                continue
            # the label has to separate two runs of the *same* mode -- a sweep is
            # often redone at a bigger walker budget -- so it carries the shape of
            # the batch, systems x chains each, and not the mode alone
            mode = manifest.get("mode", "?")
            n, per = manifest.get("n_systems", "?"), manifest.get("N_mc_per_system", "?")
            out.append(Source(f"fNQS {mode} {n}x{per}", "fNQS", stem,
                              manifest_path.parent / system.get("energy_file", ""),
                              Path(results_dir), Path(states_dir)))
    return out


def nqs_sources(states_dir, results_dir, hamiltonian):
    """every single-system NQS run of the same Hamiltonian, newest-first by walker count"""
    out = []
    for path in sorted(Path(results_dir).glob(f"density_{hamiltonian}_Nmc*.npy")):
        stem = path.name[len("density_"):-len(".npy")]
        n_mc = stem[len(hamiltonian) + len("_Nmc"):].split("_")[0]
        out.append(Source(f"NQS single {n_mc}", "NQS", stem,
                          Path(states_dir) / stem / "energy.npy",
                          Path(results_dir), Path(states_dir)))
    return out


def phi(run, channel, norm, table, factor):
    """(Phi, error) of one pair channel, the quantity plot_pairing_map.py maps"""
    if not run.has(f"{channel}_pair"):
        return np.nan, np.nan
    value, err = pair_correlation(run, channel, "connected", norm)
    dist, y, e, _ = shell_profile(value, err, shell_table(*run.shape, swap=table))
    p, p_err, *_ = order_parameter(dist, factor * y, factor * e, run.shape, factor)
    if p is None or not np.isfinite(p):
        return np.nan, np.nan
    return p, (np.nan if p_err is None else p_err)


def summary(source, window, factor):
    """every scalar the table quotes for one run"""
    run, row = source.run, {"label": source.label, "stem": source.stem}
    curve = source.energy()
    if curve is not None:
        tail = curve[-window:]
        row["steps"] = int(curve[-1, 0])
        row["E"] = float(tail[:, 1].mean())
        row["E_err"] = float(tail[:, 1].std(ddof=1) / np.sqrt(len(tail))) if len(tail) > 1 else 0.0
        row["Var"] = float(tail[:, 2].mean())
    row["N_mc"] = run.nmc
    row["arch"] = run.arch

    for channel, _, _, norm, swap in PAIR_CHANNELS:
        row[f"phi_{channel}"], row[f"phi_{channel}_err"] = phi(run, channel, norm, swap, factor)

    if run.has("density"):
        d = densities(run)
        n = d["n"][0]
        row["n_mean"] = float(n.mean())
        row["n_spread"] = float(np.abs(n - n.mean()).max())
    if run.has("SS"):
        s, s_err = spin_correlation(run, "zz")
        row["S_nn"] = float(s[1, 0] + s[0, 1]) / 2.0
        row["S_nn_err"] = float(s_err[1, 0] + s_err[0, 1]) / 2.0
        dist, y, _, _ = shell_profile(s, None, shell_table(*run.shape), sign=stagger)
        row["S_pipi"] = float(np.fft.fft2(s).real[run.L // 2, run.L // 2])
    if run.has("nhnh") and run.has("ndnd"):
        h, _ = connected_correlation(run, "nhnh")
        dd, _ = connected_correlation(run, "ndnd")
        row["hd_nn"] = float((h - dd)[1, 0] + (h - dd)[0, 1]) / 2.0
    return row


def profile(run, kind, factor):
    """(|r|, y, err) of one run's radial profile: staggered spin, or the d-wave C_p"""
    if kind == "spin":
        if not run.has("SS"):
            return None
        value, err = spin_correlation(run, "zz")
        dist, y, e, _ = shell_profile(value, err, shell_table(*run.shape), sign=stagger)
        return dist, y, e
    if not run.has("dwave_pair"):
        return None
    value, err = pair_correlation(run, "dwave", "connected", 1.0)
    dist, y, e, _ = shell_profile(value, err, shell_table(*run.shape))
    return dist, factor * y, factor * e


def collisions(sources):
    """stems more than one run writes, which therefore hold one run's observables"""
    counts = Counter(s.stem for s in sources)
    return {stem: [s.label for s in sources if s.stem == stem]
            for stem, n in counts.items() if n > 1}


def print_table(rows, shared):
    #: wide enough for the widest label and for "-0.91647 +- 0.0002", with a gap
    w = max(20, *(len(r["label"]) + 2 for r in rows))

    def line(name, key, fmt, err_key=None, scale=1.0):
        cells = []
        for r in rows:
            if key not in r or not np.isfinite(r.get(key, np.nan)):
                cells.append(f"{'-':>{w}}")
                continue
            text = fmt.format(r[key] * scale)
            if err_key and np.isfinite(r.get(err_key, np.nan)):
                text += f" ± {r[err_key] * scale:.4f}"
            cells.append(f"{text:>{w}}")
        print(f"  {name:<22}" + "".join(cells))

    print(f"\n  {'':<22}" + "".join(f"{r['label']:>{w}}" for r in rows))
    print(f"  {'':<22}" + "".join("-" * w for _ in rows))
    line("steps", "steps", "{:.0f}")
    line("N_mc (measure)", "N_mc", "{:.0f}")
    line("E/N  [t]", "E", "{:.5f}", "E_err")
    line("Var(E_loc)/N", "Var", "{:.4e}")
    for channel, _, name, _, _ in PAIR_CHANNELS:
        line(f"Phi {name}", f"phi_{channel}", "{:.4f}", f"phi_{channel}_err")
    line("<n>", "n_mean", "{:.4f}")
    line("max |n_i - <n>|", "n_spread", "{:.4f}")
    line("S(r=nn)", "S_nn", "{:+.4f}", "S_nn_err")
    line("S(pi,pi)", "S_pipi", "{:.3f}")
    line("hole-doublon nn", "hd_nn", "{:+.4e}")
    print()
    for r in rows:
        print(f"  {r['label']:<22} {r['stem']}   [{r['arch']}]")
    if shared:
        print("\n  WARNING: one set of observable files is shared by several runs --")
        for stem, labels in shared.items():
            print(f"    {stem}\n      written by: {', '.join(labels)}")
        print("    their observable columns are the same measurement, by whichever ran last;\n"
              "    only the energy curves below are genuinely per-run.")


def draw(rows, sources, hamiltonian, args):
    colours = cat_colors(len(sources))
    fig = plt.figure(figsize=(14.0, 8.4), layout="constrained", facecolor=SURFACE)
    gs = fig.add_gridspec(2, 3)

    # --- the two training curves
    for k, (col, label, log) in enumerate(((1, r"$E/N$  $[t]$", False),
                                           (2, r"$\mathrm{Var}(E_{loc})/N$  $[t^2]$", True))):
        ax = fig.add_subplot(gs[k, 0])
        for s, colour in zip(sources, colours):
            curve = s.energy()
            if curve is None:
                continue
            ax.plot(curve[:, 0], curve[:, col], color=colour, lw=1.2, alpha=0.9, label=s.label)
        if log:
            ax.set_yscale("log")
        else:
            finite = [r["E"] for r in rows if np.isfinite(r.get("E", np.nan))]
            if finite:
                span = max(0.004, (max(finite) - min(finite)) * 3)
                ax.set_ylim(min(finite) - span, min(finite) + span)
        ax.set_xlabel("optimization step"), ax.set_ylabel(label)
        ax.grid(color=GRID, lw=0.8), ax.set_axisbelow(True)
        style(ax)
        if k == 0:
            legend(ax)

    # --- Phi, every channel, every run
    ax = fig.add_subplot(gs[0, 1:])
    width = 0.8 / max(len(rows), 1)
    for i, (r, colour) in enumerate(zip(rows, colours)):
        x = np.arange(len(PAIR_CHANNELS)) + (i - (len(rows) - 1) / 2) * width
        y = [r.get(f"phi_{c}", np.nan) for c, *_ in PAIR_CHANNELS]
        e = [r.get(f"phi_{c}_err", np.nan) for c, *_ in PAIR_CHANNELS]
        ax.bar(x, y, width * 0.9, color=colour, label=r["label"])
        ax.errorbar(x, y, yerr=e, fmt="none", ecolor=INK, elinewidth=1.1, capsize=3)
    # the same floor the pairing maps blank below: a bar under it is not a small order
    # parameter.  Drawn as a line rather than by cutting the axis, because a bar chart
    # whose baseline is not zero misreads the bars that are above it.
    if args.phi_floor > 0:
        ax.axhline(args.phi_floor, color=INK_MUTED, lw=1.0, ls=(0, (2, 3)))
        ax.annotate(rf"no order below $\Phi={args.phi_floor:g}$", (0.995, args.phi_floor),
                    xycoords=("axes fraction", "data"), ha="right", va="bottom",
                    fontsize=7.5, color=INK_MUTED)
    ax.set_xticks(np.arange(len(PAIR_CHANNELS)))
    ax.set_xticklabels([name for _, _, name, _, _ in PAIR_CHANNELS])
    ax.set_ylabel(r"$\Phi$")
    ax.set_title(r"$\Phi = \sqrt{\langle C_p \rangle}$ over the shells $|r| \geq L/2$",
                 fontsize=9.5, color=INK, pad=6)
    ax.grid(axis="y", color=GRID, lw=0.8), ax.set_axisbelow(True)
    style(ax), legend(ax)

    # --- the two radial profiles
    for k, (kind, label, symlog) in enumerate(
            (("spin", r"$(-1)^{r_x+r_y}\,\langle S_i \cdot S_{i+r}\rangle$", False),
             ("dwave", r"$C_p(|r|) = %g\,P_d(r)$" % args.cp_factor, True))):
        ax = fig.add_subplot(gs[1, 1 + k])
        bars = []
        for s, colour, marker in zip(sources, colours, MARKERS * 4):
            p = profile(s.run, kind, args.cp_factor)
            if p is None:
                continue
            dist, y, e = p
            bars.append(e)
            ax.errorbar(dist, y, yerr=e, color=colour, lw=1.3, marker=marker, ms=5,
                        capsize=2.5, elinewidth=1.0, label=s.label)
        if symlog and bars:
            # C_p is signed and still spans decades: symlog keeps them and passes
            # through zero linearly below the typical error bar, the scale at which
            # the sign of a point stops meaning anything
            ax.set_yscale("symlog", linthresh=float(np.median(np.concatenate(bars))))
            ax.axhline(0, color=GRID, lw=1.2)
        ax.axvline(min(s.run.L for s in sources) / 2.0, color=INK_MUTED, lw=1.0,
                   ls=(0, (2, 3)))
        ax.set_xlabel(r"$|r|$"), ax.set_ylabel(label)
        ax.grid(color=GRID, lw=0.8), ax.set_axisbelow(True)
        style(ax)
        if k == 0:
            legend(ax)

    note = (f"{hamiltonian}   |   {len(sources)} run(s) of the same Hamiltonian, independently "
            f"optimized   |   E/N and Var averaged over the last {args.window} steps"
            f"   |   dashed line: the |r| >= L/2 shells $\\Phi$ is read from")
    fig.suptitle(note, fontsize=9, color=INK_MUTED, x=0.01, ha="left")
    out = Path(args.outdir) / f"compare_{hamiltonian}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, facecolor=SURFACE)
    plt.close(fig)
    return out


def build_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", default="L8_Ne50_U8.0_t1.0_tp0.0_tn0.0", metavar="HAMILTONIAN",
                   help="the stem up to _Nmc (default: the Ne=50 baseline)")
    p.add_argument("--list", action="store_true",
                   help="list the Hamiltonians more than one run has solved, and exit")
    p.add_argument("--states", type=Path, default=HERE / "states")
    p.add_argument("--results", type=Path, default=HERE / "results")
    p.add_argument("--nqs_states", type=Path, default=HERE.parent / "NQS" / "states")
    p.add_argument("--nqs_results", type=Path, default=HERE.parent / "NQS" / "results")
    p.add_argument("--window", type=int, default=200,
                   help="optimization steps at the end of a run the quoted E/N averages over")
    p.add_argument("--cp_factor", type=float, default=CP_FACTOR)
    p.add_argument("--phi_floor", type=float, default=0.01,
                   help="Phi below this counts as no order; marked by a line on the Phi panel, "
                        "the same floor plot_pairing_map.py blanks below (default: 0.01)")
    p.add_argument("--outdir", type=Path, default=HERE / "figures")
    p.add_argument("--dpi", type=int, default=180)
    return p


def all_sources(args, hamiltonian):
    return (foundation_sources(args.states, args.results, hamiltonian)
            + nqs_sources(args.nqs_states, args.nqs_results, hamiltonian))


def main(args):
    if args.list:
        seen = Counter()
        for manifest_path in sorted(Path(args.states).glob("fNQS_*/foundation.json")):
            manifest = json.loads(manifest_path.read_text())
            for system in manifest.get("systems", []):
                seen[hamiltonian_of(system["stem"])] += 1
        for path in sorted(Path(args.nqs_results).glob("density_*.npy")):
            seen[hamiltonian_of(path.name[len("density_"):-len(".npy")])] += 1
        for name, n in sorted(seen.items(), key=lambda e: (-e[1], e[0])):
            if n > 1:
                print(f"  {n:3d} runs   {name}")
        return

    sources = all_sources(args, args.system)
    if not sources:
        raise SystemExit(f"no run holds {args.system} -- try --list")
    print(f"{args.system}: {len(sources)} run(s)")
    rows = [summary(s, args.window, args.cp_factor) for s in sources]
    print_table(rows, collisions(sources))
    print(f"\nComparison: {draw(rows, sources, args.system, args)}")


if __name__ == "__main__":
    main(build_args().parse_args())
