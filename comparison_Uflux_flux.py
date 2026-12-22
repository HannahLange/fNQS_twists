#!/usr/bin/env python
"""The joint U x twist run (fNQS_Uflux_*) against the bare per-U flux runs (fNQS_flux_*),
on one page: how they optimise, the currents they measure, and the stiffness and band
mass those currents give.

Both kinds of run warm-start from the same U sweep checkpoint (step 6000 on L = 8), so at
step 0 every twist of either run is the sweep's state at that U, and the sweep's measured
E(theta = 0)/N is the common zero of the energy row.

Rows 1-3 have one column per U that both kinds of run have:
  1. the training E(theta = 0)/N minus the sweep's measured E/N at that U, as a running
     mean over --window steps; the diamonds at the right end are the measured
     E(theta = 0)/N of each run, with error bars
  2. the training Var(E_loc)/N at theta = 0 (running mean), with the sweep's measured value
     dashed.  A mean, not a median, although the per-step variance has single-step spikes:
     its distribution is skewed, more so on the joint run's 96 chains than on the per-U
     runs' 512, so a median reads the joint run low (U = -4: means 2.60e-3 / 2.70e-3,
     medians 2.32e-3 / 2.00e-3)
  3. the measured current dE/dtheta / N against theta: J_HF + R filled, J_HF alone open,
     and the weighted fit of J_HF + R (the stiffness estimator) as a line.  The fit is the
     one stiffness.collect makes, so --trim applies: where its cubic term is beyond
     2 sigma the twists at the largest |theta| are left out (crossed, line shortened),
     and the bottom row's numbers are from that trimmed fit
The bottom row is against |U|: rho_s from both estimators with the U = 0 band, and
m*/m = rho_s^0 / rho_s from J_HF + R.  The joint run has every U of the sweep, so it has
points where the per-U runs have none -- except the U it excluded from training
(``excluded_training_tags`` in its manifest; U = 0 on L8): those members are the sweep's
state with the twist rows of the conditioning at their zero init, never optimised in theta,
so their R and hence their J_HF + R slope mean nothing (rho_s ~ 29 at U = 0).  They are
left off the bottom row and named in the output.

    python comparison_Uflux_flux.py      # L8 Ne50 -> figures/comparison_Uflux_flux.{pdf,png}
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from plotstyle import AFQMC_C, GRID, INK, REF_C, SURFACE, TRIAL_C, legend, style
import stiffness as S
from compare_uflux import sweep_reference

#: (key, pattern template, colour, label)
KINDS = (("per_u", "*flux_{lattice}_*", AFQMC_C, "per-U flux runs"),
         ("joint", "*Uflux_{lattice}_*", TRIAL_C, r"joint $U\times\theta$ run"))


def build_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--states", type=Path, default=HERE / "states")
    p.add_argument("--results", type=Path, default=HERE / "results")
    p.add_argument("--lattice", default="L8_Ne50", help="the L..._Ne... part of the run names")
    p.add_argument("--window", type=int, default=50,
                   help="running-mean window of the training curves, in steps")
    p.add_argument("--outdir", type=Path, default=HERE / "figures")
    p.add_argument("--name", default="comparison_Uflux_flux")
    return p


def collect(args, pattern):
    """{U: the stiffness.collect row} of every flux run (or joint slice) matching `pattern`"""
    sargs = S.build_args().parse_args(["--states", str(args.states), "--results",
                                       str(args.results), "--run", pattern, "--no-png",
                                       "--axis", "x"])
    return {float(row[1]["system"]["U"]): row for row in S.collect(sargs)}


def curve_at_zero(row):
    """(step, E/N, Var/N) training curve of the theta = 0 member of one run row"""
    run_dir, manifest = row[0], row[1]
    entry = next(e for e in manifest["systems"]
                 if float(e.get("theta_x", 0.0)) == 0.0 and float(e.get("theta_y", 0.0)) == 0.0)
    a = np.load(run_dir / entry["energy_file"])
    return a[:, 0], a[:, 1], a[:, 2]


def measured_at_zero(args, row):
    """(E/N, err, Var/N) measured at theta = 0 for one run row"""
    manifest = row[1]
    N = S.per_site(row)
    entry = next(e for e in manifest["systems"]
                 if float(e.get("theta_x", 0.0)) == 0.0 and float(e.get("theta_y", 0.0)) == 0.0)
    got = S.measured(args.results, entry["stem"], "energy_meas")
    if got is None:
        return np.nan, np.nan, np.nan
    return (float(got[0]), float(np.sqrt(max(float(got[1]), 0.0) / (N * float(got[2])))),
            float(got[1]))


def running_mean(step, y, window):
    if len(y) < window:
        return step, y
    k = np.ones(window) / window
    return np.convolve(step, k, mode="valid"), np.convolve(y, k, mode="valid")


def untrained(rows):
    """the U of a run whose theta members were all excluded from training"""
    out = set()
    for u, row in rows.items():
        manifest = S.load_manifest(row[0].path if isinstance(row[0], S.JointSlice) else row[0])
        tags = set(manifest.get("excluded_training_tags", []))
        if tags and all(e["tag"] in tags for e in row[1]["systems"]):
            out.add(u)
    return out


def series(ax, rows, us, key, colour, label, marker, filled):
    pts = []
    for u in us:
        s = S.rho_of(rows[u], use_full=filled)
        if s is not None and np.isfinite(s[key]):
            pts.append((abs(u), s[key], s[key + "_err"]))
    if not pts:
        return
    x, y, e = map(np.array, zip(*sorted(pts)))
    ax.errorbar(x, y, yerr=e, color=colour, marker=marker, ms=6, capsize=3, lw=1.3,
                mfc=colour if filled else SURFACE, mec=INK if filled else colour, label=label)


def main(args):
    rows = {k: collect(args, pat.format(lattice=args.lattice)) for k, pat, *_ in KINDS}
    sweep = sweep_reference(args)
    both = sorted(set(rows["per_u"]) & set(rows["joint"]), key=abs)
    if not both:
        raise SystemExit("no U has both a per-U flux run and a joint-run slice")
    names = {k: next(iter(rows[k].values()))[0].name.split("[")[0] for k, *_ in KINDS}

    ncol = len(both)
    fig = plt.figure(figsize=(2.55 * ncol + 0.8, 15.0), layout="constrained",
                     facecolor=SURFACE)
    top, bottom = fig.subfigures(2, 1, height_ratios=[3.0, 1.35])
    grid = top.subplots(3, ncol, sharex="row", squeeze=False)
    ax_rho, ax_m = bottom.subplots(1, 2)

    print(f"\n{'U':>6} | {'per-U: dE0/N':>14} {'Var/N':>8} | {'joint: dE0/N':>14} {'Var/N':>8}")
    for c, u in enumerate(both):
        ax_e, ax_v, ax_j = grid[0, c], grid[1, c], grid[2, c]
        ref = sweep.get(u)
        line = [f"{u:6g}"]
        for key, _, colour, label in KINDS:
            row = rows[key][u]
            step, E, V = curve_at_zero(row)
            sx, sE = running_mean(step, E, args.window)
            _, sV = running_mean(step, V, args.window)
            e0 = ref[0] if ref else 0.0
            ax_e.plot(sx, (sE - e0) * 1e4, color=colour, lw=1.2, label=label)
            ax_v.plot(sx, sV, color=colour, lw=1.2, label=label)
            Em, Eerr, Vm = measured_at_zero(args, row)
            if np.isfinite(Em):
                ax_e.errorbar([step[-1]], [(Em - e0) * 1e4],
                              yerr=[np.hypot(Eerr, ref[1] if ref else 0.0) * 1e4],
                              color=colour, marker="D", ms=6, capsize=3, mec=INK, zorder=5)
                ax_v.plot([step[-1]], [Vm], color=colour, marker="D", ms=6, mec=INK, ls="none",
                          zorder=5)
            line.append(f"{(Em - e0):+14.2e} {Vm:8.5f}")
            # the currents, per site, with the J_HF + R fit
            full, N = row[12], S.per_site(row)
            if full is not None:
                ax_j.errorbar(full["theta"], full["J"] / N, yerr=full["J_err"] / N,
                              color=colour, ls="none", marker="D", ms=5, capsize=2.5, mec=INK,
                              label=label + r", $J_{\mathrm{HF}}+R$")
                ax_j.errorbar(full["theta"], full["J_hf"] / N, yerr=full["J_hf_err"] / N,
                              color=colour, ls="none", marker="o", ms=5, capsize=2.5,
                              mfc=SURFACE, mec=colour, label=label + r", $J_{\mathrm{HF}}$")
                # the fit stiffness.collect chose: trimmed of |theta| = max where its
                # cubic term was beyond 2 sigma (stiffness --trim, on by default); the
                # line spans the twists it used and the others are crossed out
                f = full["fit"]
                S.mark_excluded(ax_j, full["theta"], full["J"] / N, f)
                S.mark_excluded(ax_j, full["theta"], full["J_hf"] / N, f)
                th = S.fit_grid(full["theta"], f)
                x = np.pi * th
                ax_j.plot(th, sum(cf * x ** p for cf, p in zip(f["coef"], f["powers"])) / N,
                          color=colour, lw=1.0)
        print(" | ".join([line[0], line[1], line[2]]))
        if ref:
            ax_v.axhline(ref[2], color=REF_C, ls="--", lw=1.1, label=r"sweep, measured")
        ax_e.axhline(0.0, color=GRID, lw=1.0)
        ax_v.set_yscale("log")
        ax_j.axhline(0.0, color=GRID, lw=0.8)
        ax_j.axvline(0.0, color=GRID, lw=0.8)
        ax_e.set_title(rf"$U = {u:g}$", fontsize=11, color=INK, pad=4)
        ax_v.set_xlabel("step after warm start")
        ax_j.set_xlabel(r"$\theta_x/\pi$")
        for ax in (ax_e, ax_v, ax_j):
            style(ax)
    grid[0, 0].set_ylabel(r"$[E(\theta{=}0) - E_{\mathrm{sweep}}]/N$   $[10^{-4}\,t]$")
    grid[1, 0].set_ylabel(r"$\mathrm{Var}(E_{\mathrm{loc}})/N$ at $\theta = 0$")
    grid[2, 0].set_ylabel(r"$\mathrm{d}E/\mathrm{d}\theta_x \,/\, N$   $[t]$")
    for r in range(2):
        legend(grid[r, 0], fontsize=7)
    # the current panel: J is odd, so the lower-right quadrant is empty; short labels
    handles, labels = grid[2, 0].get_legend_handles_labels()
    short = {lab: lab.replace(" flux runs", "").replace(r" $U\times\theta$ run", "")
             for lab in labels}
    short.update({lab: "not fitted" for lab in labels if "left out" in lab})
    legend(grid[2, 0], handles=handles, labels=[short[lab] for lab in labels], fontsize=7,
           loc="lower right")
    top.suptitle(
        rf"optimisation and currents, {args.lattice}:  per-U runs (blue, {names['per_u']}) "
        rf"vs joint run (vermillion, {names['joint']})"
        "\n"
        rf"training curves at $\theta = 0$, running mean over {args.window} steps;  "
        r"diamonds at the end: measured;  currents: filled $J_{\mathrm{HF}}+R$ with its fit, "
        r"open $J_{\mathrm{HF}}$;  $\times$: left out of the fit (cubic term $> 2\sigma$)",
        fontsize=9.5, color=INK)

    # bottom row: rho_s and m*/m against |U|, every U each kind of run has
    for key, _, colour, label in KINDS:
        skip = untrained(rows[key])
        if skip:
            print(f"  {names[key]}: U = {sorted(skip, key=abs)} excluded from training "
                  "-- left off the rho_s / m* panels")
        us = sorted((u for u in rows[key] if u not in skip), key=abs)
        series(ax_rho, rows[key], us, "rho_s", colour, label + r", $J_{\mathrm{HF}}$",
               "o", False)
        series(ax_rho, rows[key], us, "rho_s", colour, label + r", $J_{\mathrm{HF}}+R$",
               "D", True)
        series(ax_m, rows[key], us, "m_star", colour, label + r", $J_{\mathrm{HF}}+R$",
               "D", True)
    free = [S.rho_of(r, True) for r in rows["joint"].values()]
    free = [s["free"] for s in free if s is not None and np.isfinite(s["free"])]
    if free:
        ax_rho.axhline(free[0], color=REF_C, ls="--", lw=1.2, label=r"$U = 0$ band")
    ax_m.axhline(1.0, color=REF_C, ls="--", lw=1.2, label="free band")
    ax_rho.set_ylabel(r"$\rho_s$   $[t]$")
    ax_m.set_ylabel(r"$m^*/m = \rho_s^{\,0}/\rho_s$")
    ax_rho.set_title(r"superfluid stiffness $\rho_s = (L^2/N)\,\mathrm{d}J/\mathrm{d}\theta$",
                     fontsize=10, color=INK, pad=4)
    ax_m.set_title(r"band mass from $J_{\mathrm{HF}}+R$", fontsize=10, color=INK, pad=4)
    if any(untrained(rows[k]) for k, *_ in KINDS):
        ax_rho.text(0.02, 0.04, "joint run: U excluded from training (U = 0) not shown",
                    transform=ax_rho.transAxes, fontsize=8, color=REF_C)
    for ax in (ax_rho, ax_m):
        ax.set_xlabel(r"$|U|/t$")
        legend(ax, fontsize=8)
        style(ax)

    print(f"\n{'U':>6} | {'rho_s HF+R per-U':>17} {'joint':>17} | {'m*/m per-U':>14} "
          f"{'joint':>14}")
    for u in sorted(set(rows["per_u"]) | set(rows["joint"]), key=abs):
        cells = []
        for k in ("rho_s", "m_star"):
            for kind in ("per_u", "joint"):
                s = S.rho_of(rows[kind][u], True) if u in rows[kind] else None
                cells.append(f"{s[k]:.4f}({s[k + '_err']:.4f})" if s and np.isfinite(s[k])
                             else "-")
        print(f"{u:6g} | {cells[0]:>17} {cells[1]:>17} | {cells[2]:>14} {cells[3]:>14}")

    args.outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        path = args.outdir / f"{args.name}.{ext}"
        fig.savefig(path, dpi=150)
        print(f"-> {path}")


if __name__ == "__main__":
    main(build_args().parse_args())
