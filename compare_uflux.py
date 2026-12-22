#!/usr/bin/env python
"""The joint U x twist run against the per-U flux runs: does one network trained on
every (U, theta) give the same stiffness, and is it closer to the ground state?

Both kinds of run start from the same U sweep checkpoint (step 6000 on L = 8), so that
sweep is the common reference.  Four panels, against |U|:

  (a) rho_s from J_HF (open) and J_HF + R (filled): per-U runs and the joint run, with
      the U = 0 band dashed
  (b) E(theta = 0)/N minus the sweep's measured E/N at that U: which run went lower
  (c) R(0) in units of its error bar: time reversal wants 0, and |R(0)| > 2 sigma is
      the stationarity check stiffness.py prints failing
  (d) Var(E_loc)/N averaged over the 7 twists, with the sweep's at theta = 0: the
      eigenstate measure, 0 for an exact eigenstate

    python compare_uflux.py                  # L8 Ne50 -> figures/uflux_L8_Ne50.{pdf,png}
    python compare_uflux.py --lattice L4_Ne10 --states ... --results ...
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


def build_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--states", type=Path, default=HERE / "states")
    p.add_argument("--results", type=Path, default=HERE / "results")
    p.add_argument("--lattice", default="L8_Ne50", help="the L..._Ne... part of the run names")
    p.add_argument("--outdir", type=Path, default=HERE / "figures")
    return p


def rows_of(args, pattern):
    """{U: numbers} for every flux row stiffness.collect finds under `pattern`"""
    sargs = S.build_args().parse_args(["--states", str(args.states), "--results",
                                       str(args.results), "--run", pattern, "--no-png"])
    try:
        found = S.collect(sargs)
    except SystemExit as exc:
        print(f"  {pattern}: {exc}")
        return {}
    out = {}
    for row in found:
        run_dir, manifest, theta, E, err, full = row[0], row[1], row[2], row[3], row[4], row[12]
        U = float(manifest["system"]["U"])
        N = S.per_site(row)
        d = {"run": run_dir.name}
        for name, use_full in (("hf", False), ("full", True)):
            s = S.rho_of(row, use_full)
            d[name] = (s["rho_s"], s["rho_s_err"]) if s else (np.nan, np.nan)
            d["free"] = s["free"] if s else d.get("free", np.nan)
        at0 = np.flatnonzero(np.isclose(theta, 0.0))
        d["E0"] = (E[at0[0]] / N, err[at0[0]] / N) if at0.size else (np.nan, np.nan)
        if full is not None:
            k = np.flatnonzero(np.isclose(full["theta"], 0.0))
            d["R0"] = (full["R"][k[0]], full["R_err"][k[0]]) if k.size else (np.nan, np.nan)
            f = full["fit"]
            d["cubic"] = ((f["coef"][2], f["sigma"][2]) if 3 in f["powers"]
                          else (np.nan, np.nan))
            d["chi2"] = f["chi2_per_dof"]
        var = []
        for entry in manifest["systems"]:
            got = S.measured(args.results, entry["stem"], "energy_meas")
            if got is not None:
                var.append(float(got[1]))
        d["var"] = float(np.mean(var)) if var else np.nan
        out[U] = d
    return out


def sweep_reference(args):
    """{U: (E/N, err, Var/N)} of the sweep both kinds of run started from, measured"""
    runs = sorted(args.states.glob(f"fNQS_U_{args.lattice}_*"))
    runs = [r for r in runs if "sapbc" not in r.name]
    if not runs:
        return {}
    manifest = S.load_manifest(runs[0])
    Lx, Ly = S.dims_of(manifest)
    N = Lx * Ly
    out = {}
    for entry in manifest["systems"]:
        got = S.measured(args.results, entry["stem"], "energy_meas")
        if got is None:
            continue
        out[float(entry["U"])] = (float(got[0]),
                                  float(np.sqrt(max(float(got[1]), 0.0) / (N * float(got[2])))),
                                  float(got[1]))
    print(f"  sweep reference: {runs[0].name}, {len(out)} measured U")
    return out


def series(ax, rows, key, colour, marker, label, filled=True, ref=None, sigma_units=False):
    Us = sorted(u for u in rows if key in rows[u])
    x, y, e = [], [], []
    for u in Us:
        v = rows[u][key]
        val, err = (v, 0.0) if np.isscalar(v) else v
        if ref is not None:
            if u not in ref:
                continue
            val, err = val - ref[u][0], np.hypot(err, ref[u][1])
        if sigma_units:
            val, err = (val / err if err > 0 else np.nan), 1.0
        if np.isfinite(val):
            x.append(abs(u)), y.append(val), e.append(err)
    if not x:
        return
    ax.errorbar(x, y, yerr=None if sigma_units else e, color=colour, marker=marker, ms=6,
                capsize=3, lw=1.2, mfc=colour if filled else SURFACE, mec=INK if filled else colour,
                label=label)


def main(args):
    per_u = rows_of(args, f"*flux_{args.lattice}_*")
    joint = rows_of(args, f"*Uflux_{args.lattice}_*")
    if not joint:
        raise SystemExit(f"no joint run (fNQS_Uflux_{args.lattice}_*) with measured files")
    sweep = sweep_reference(args)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6), layout="constrained",
                             facecolor=SURFACE)
    (ax_r, ax_e), (ax_R, ax_v) = axes
    for rows, c, name in ((per_u, AFQMC_C, "per-U runs"), (joint, TRIAL_C, "joint run")):
        series(ax_r, rows, "hf", c, "o", name + r", $J_{\mathrm{HF}}$", filled=False)
        series(ax_r, rows, "full", c, "D", name + r", $J_{\mathrm{HF}}+R$")
        series(ax_e, rows, "E0", c, "D", name, ref=sweep)
        series(ax_R, rows, "R0", c, "D", name, sigma_units=True)
        series(ax_v, rows, "var", c, "D", name + ", mean over twists")
    free = sorted((abs(u), d["free"]) for u, d in joint.items() if np.isfinite(d["free"]))
    if free:
        ax_r.axhline(free[0][1], color=REF_C, ls="--", lw=1.2, label=r"$U=0$ band")
    if sweep:
        su = sorted(sweep)
        ax_v.plot([abs(u) for u in su], [sweep[u][2] for u in su], color=REF_C, ls="--",
                  marker="s", ms=4, mfc=SURFACE, label=r"sweep, $\theta=0$")
    ax_e.axhline(0.0, color=GRID, lw=1.0)
    for lev in (-2, 0, 2):
        ax_R.axhline(lev, color=GRID, lw=1.0, ls="-" if lev == 0 else ":")
    ax_r.set_ylabel(r"$\rho_s$   $[t]$")
    ax_e.set_ylabel(r"$[E(\theta=0) - E_{\mathrm{sweep}}]/N$   $[t]$")
    ax_R.set_ylabel(r"$R(0)/\sigma_R$")
    ax_v.set_ylabel(r"$\mathrm{Var}(E_{\mathrm{loc}})/N$")
    for ax, title in ((ax_r, "(a) superfluid stiffness"),
                      (ax_e, "(b) energy at zero twist, against the starting sweep"),
                      (ax_R, r"(c) stationarity: $R(0)$ in error bars ($|\cdot| < 2$ passes)"),
                      (ax_v, "(d) local-energy variance")):
        ax.set_xlabel(r"$|U|/t$")
        ax.set_title(title, fontsize=10, color=INK, pad=6)
        legend(ax, fontsize=7.5)
        style(ax)
    jname = next(iter(joint.values()))["run"].split("[")[0]
    fig.suptitle(f"joint U x twist run vs per-U flux runs, {args.lattice}:   {jname}",
                 fontsize=9, color=INK)

    print(f"\n{'U':>6} | {'rho_s HF  per-U':>17} {'joint':>17} | {'rho_s HF+R per-U':>17} "
          f"{'joint':>17} | {'R(0)/sig per-U':>14} {'joint':>6} | {'dE0/N per-U':>12} {'joint':>10}")
    for u in sorted(set(per_u) | set(joint), key=abs):
        a, b = per_u.get(u, {}), joint.get(u, {})

        def rho(d, k):
            v = d.get(k, (np.nan, np.nan))
            return f"{v[0]:.4f}({v[1]:.4f})" if np.isfinite(v[0]) else "-"

        def rs(d):
            v = d.get("R0", (np.nan, np.nan))
            return f"{v[0] / v[1]:+.1f}" if np.isfinite(v[0]) and v[1] > 0 else "-"

        def de(d):
            v = d.get("E0", (np.nan, np.nan))
            return f"{v[0] - sweep[u][0]:+.2e}" if u in sweep and np.isfinite(v[0]) else "-"
        print(f"{u:6g} | {rho(a, 'hf'):>17} {rho(b, 'hf'):>17} | {rho(a, 'full'):>17} "
              f"{rho(b, 'full'):>17} | {rs(a):>14} {rs(b):>6} | {de(a):>12} {de(b):>10}")

    args.outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        path = args.outdir / f"uflux_{args.lattice}.{ext}"
        fig.savefig(path, dpi=150)
        print(f"-> {path}")


if __name__ == "__main__":
    main(build_args().parse_args())
