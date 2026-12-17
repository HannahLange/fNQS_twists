#!/usr/bin/env python
"""Every system of every run, one row each, in one file.

The figures each answer one question about one sweep.  This is the other half: a
single table holding what was measured, so a number can be looked up, sorted or
plotted elsewhere without opening a figure or re-reading a .npy.  One row per
(run, system) -- the same system solved by two runs is two rows, because they are
two independently optimized states and averaging them would hide exactly the
disagreement worth seeing.

What a row holds: which run it came from and the Hamiltonian it solves, the
converged E/N and Var(E_loc)/N off that run's own curve, Phi and its error in the
four pair channels, and the density, spin and hole-doublon scalars.  Phi is the
signed quantity -- `ordered_d` says whether the d channel cleared the floor, and
an empty phi_dwave means <C_p> came out non-positive, which is a result and not a
gap.

    python summary.py                    # writes summary_observables.csv
    python summary.py --out table.csv
    python summary.py --sort phi_dwave --top 20      # also print the best rows
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "NQS"))
from plot_nqs import CP_FACTOR, PAIR_CHANNELS, Run
from compare_runs import Source, hamiltonian_of, summary

#: short name -> pair channel, for the `ordered_*` flags: whether that channel's Phi came
#: out finite and above the floor, i.e. whether the state has long-range order in it.  The
#: two p-wave entries are the S_z = 0 triplet; they have no reason to be ordered in the
#: repulsive Hubbard model, which is exactly why a run that flags them is worth seeing.
_ORDERED = {"d": "dwave", "s": "swave", "px": "pwave_x", "py": "pwave_y"}

#: the columns, in order.  Kept explicit rather than taken from the first row's keys:
#: a row whose run never measured a given observable simply has no such key, so the
#: header has to come from somewhere that knows the whole set.
COLUMNS = (
    ["run", "mode", "kind", "stem", "hamiltonian", "label",
     "L", "Ne", "filling", "U", "t", "tp", "tn", "V", "Vd",
     "N_mc", "arch", "steps", "E", "E_err", "Var"]
    + [f"phi_{c}{suffix}" for c, *_ in PAIR_CHANNELS for suffix in ("", "_err")]
    + [f"ordered_{k}" for k in _ORDERED]
    + ["n_mean", "n_spread", "S_nn", "S_nn_err", "S_pipi", "hd_nn", "shared_stem"]
)


def foundation_rows(states_dir, results_dir):
    """a Source for every system of every foundation run under `states_dir`"""
    for manifest_path in sorted(Path(states_dir).glob("fNQS_*/foundation.json")):
        try:
            manifest = json.loads(manifest_path.read_text())
        except (OSError, ValueError) as exc:
            print(f"  {manifest_path}: unreadable, left out ({exc})")
            continue
        mode = manifest.get("mode", "?")
        for system in manifest.get("systems", []):
            stem = system.get("stem")
            if not stem:
                continue
            source = Source(manifest_path.parent.name, "fNQS", stem,
                            manifest_path.parent / system.get("energy_file", ""),
                            Path(results_dir), Path(states_dir))
            source.mode, source.system_label = mode, system.get("label", "")
            yield source


def nqs_rows(states_dir, results_dir):
    """a Source for every single-system NQS run that has observables"""
    for path in sorted(Path(results_dir).glob("density_*.npy")):
        stem = path.name[len("density_"):-len(".npy")]
        try:
            source = Source(stem, "NQS", stem, Path(states_dir) / stem / "energy.npy",
                            Path(results_dir), Path(states_dir))
        except AttributeError:          # a stem that is not a run_nqs.py name
            continue
        source.mode, source.system_label = "single", ""
        yield source


def row_of(source, args, shared):
    """one source's row: its identity, then every scalar compare_runs measures"""
    run = source.run
    row = summary(source, args.window, args.cp_factor)
    row.update(
        run=source.label, mode=source.mode, kind=source.kind, stem=source.stem,
        hamiltonian=hamiltonian_of(source.stem), label=source.system_label,
        L=run.L, Ne=run.Ne, filling=round(run.Ne / run.L ** 2, 6),
        U=run.U, t=run.t, tp=run.tp, tn=run.tn, V=run.V, Vd=run.Vd,
        shared_stem=len(shared.get(source.stem, ())) or "",
    )
    for key, channel in _ORDERED.items():
        phi = row.get(f"phi_{channel}", np.nan)
        row[f"ordered_{key}"] = bool(np.isfinite(phi) and phi >= args.phi_floor)
    return row


def write(rows, path):
    """the table, with a blank wherever a run did not measure that observable"""
    def cell(value):
        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            return ""
        return f"{value:.6g}" if isinstance(value, float) else value

    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: cell(row.get(k)) for k in COLUMNS})


def build_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--states", type=Path, default=HERE / "states")
    p.add_argument("--results", type=Path, default=HERE / "results")
    p.add_argument("--nqs_states", type=Path, default=HERE.parent / "NQS" / "states")
    p.add_argument("--nqs_results", type=Path, default=HERE.parent / "NQS" / "results")
    p.add_argument("--out", type=Path, default=HERE / "summary_observables.csv")
    p.add_argument("--window", type=int, default=200,
                   help="optimization steps at the end of a run E/N and Var average over")
    p.add_argument("--cp_factor", type=float, default=CP_FACTOR)
    p.add_argument("--phi_floor", type=float, default=0.01,
                   help="Phi at or above this sets the ordered_* flags, one per pair "
                        "channel (default: 0.01)")
    p.add_argument("--fnqs_only", action="store_true", help="leave out the single-system runs")
    p.add_argument("--sort", default=None, metavar="COLUMN",
                   help="also print the rows, best first by this column")
    p.add_argument("--top", type=int, default=15, help="rows to print with --sort")
    return p


def main(args):
    sources = list(foundation_rows(args.states, args.results))
    if not args.fnqs_only:
        sources += list(nqs_rows(args.nqs_states, args.nqs_results))
    if not sources:
        raise SystemExit(f"no runs under {args.states} or {args.nqs_results}")

    # two runs that write the same stem share their observable files, so the columns
    # measured off disk are one run's for both of them; the row says so rather than
    # presenting them as two measurements
    counts = Counter(s.stem for s in sources)
    shared = {stem: [s.label for s in sources if s.stem == stem]
              for stem, n in counts.items() if n > 1}

    rows, skipped = [], 0
    for source in sources:
        try:
            rows.append(row_of(source, args, shared))
        except (OSError, ValueError, KeyError) as exc:
            skipped += 1
            print(f"  {source.stem}: left out ({exc})")

    write(rows, args.out)
    runs = len({r["run"] for r in rows})
    print(f"{len(rows)} system(s) from {runs} run(s) -> {args.out}"
          + (f"   ({skipped} left out)" if skipped else ""))
    print(f"  ordered (Phi >= {args.phi_floor:g}):  "
          + ",  ".join(f"{sum(r[f'ordered_{k}'] for r in rows)} {k}" for k in _ORDERED))
    if shared:
        print(f"  {len(shared)} stem(s) written by more than one run; their observable "
              f"columns are shared (see shared_stem)")

    if args.sort:
        key = args.sort
        have = [r for r in rows if isinstance(r.get(key), (int, float))
                and np.isfinite(r.get(key))]
        have.sort(key=lambda r: -r[key])
        print(f"\n  top {min(args.top, len(have))} by {key}:")
        print(f"    {'run':46}{'system':26}{key:>12}")
        for r in have[:args.top]:
            label = r["label"] or r["stem"][:24]
            print(f"    {r['run'][:44]:46}{label[:24]:26}{r[key]:12.4g}")


if __name__ == "__main__":
    main(build_args().parse_args())
