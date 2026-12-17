#!/usr/bin/env python
# --------------------------------------------------------------------------- #
# A copy of ~/FH+V_AFQMC/fNQS/plotting_scripts/plot_benchmark.py, taken on 2026-12-14, so
# that this directory draws its own figures without that tree on sys.path.  Here
# the scripts' HERE is fNQS_twists/ -- its own states/, results/ and figures/ --
# and HERE.parent is Tachys/, which carries plotstyle.py and NQS/plot_nqs.py.
# The two copies are independent from here on: a change wanted in both has to be
# made in both.
# --------------------------------------------------------------------------- #
"""One summary figure for the exact-diagonalization benchmark of ``benchmark_ed.py``.

The thing a benchmark figure has to show is not the energies -- when the agreement
is at machine precision the two curves lie on top of each other and the panel is
empty of information.  It is the *residual*: how far the variational energy sits
from the exact one, against the floor that double precision alone puts there.  So
the left panel carries the physics (what the couplings do to the ground-state
energy, which is the spread the one network has to cover) and the two right panels
carry the correctness: the relative error and the per-system variance of the local
energy, both on a log axis against the double-precision epsilon.

``Var(E_loc)`` is the stronger statement of the two.  An energy can land on the
exact value by accident; a local energy that is the same number on every sample
means the state is an eigenstate of the operator, not merely close in energy.

    python plot_benchmark.py                        # results/benchmark/benchmark_ed.json
    python plot_benchmark.py --json other.json --out other.png
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPTS = Path(__file__).resolve().parent     # this folder: the sibling plotting scripts
HERE = SCRIPTS.parent                         # fNQS/: states/, results/ and figures/ live there
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from plotstyle import GRID, INK, INK_MUTED, MARKERS, REF_C, SURFACE, cat_colors, legend, style

#: the floor of a double-precision calculation; nothing below this line is a measurement
EPS = np.finfo(float).eps


def build_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", type=Path, default=HERE / "results" / "benchmark" / "benchmark_ed.json",
                   help="the file benchmark_ed.py wrote")
    p.add_argument("--out", type=Path, default=None,
                   help="output image (default: the json's name with a .png suffix)")
    p.add_argument("--dpi", type=int, default=200, help="raster resolution")
    return p


def short(label):
    """the system label, shortened to what fits under a tick"""
    return "baseline" if label.startswith("baseline") else label.replace("$", "")


#: ``benchmark_ed.py`` writes the variational energy as E_nqs; ``benchmark_ed_det.py`` writes
#: the same quantity as E_det, since its head is a determinant rather than the SBP network.
#: Neither file names the other's key, so the first one present is the energy.
ENERGY_KEYS = (("E_nqs", "E_nqs_err"), ("E_det", "E_det_err"))


def energy_keys(systems):
    for mean, err in ENERGY_KEYS:
        if mean in systems[0]:
            return mean, err
    raise SystemExit(f"no energy in the benchmark systems; have {sorted(systems[0])}")


def method_label(data):
    """What the variational side of this benchmark is, for the legend and the title.

    ``head`` is written by benchmark_ed_det.py only ('determinant'/'det' or 'sbp'); the plain
    fNQS benchmark has no such key and is always the SBP network."""
    head = data.get("head", "sbp")
    return "fNQS det" if head.startswith("det") else "fNQS SBP"


def floored(values):
    """|v| for a log axis, with exact zeros lifted onto the epsilon line.

    A variance of exactly 0.0 is the best possible outcome and would be dropped
    silently by a log axis, so it is drawn at the floor with the rest."""
    v = np.abs(np.asarray(values, dtype=float))
    return np.where(v > 0, v, EPS)


def main(args):
    if not args.json.exists():
        raise SystemExit(f"{args.json} does not exist - run benchmark_ed.py first")
    data = json.loads(args.json.read_text())
    modes = data["modes"]
    colours = cat_colors(len(modes))

    fig = plt.figure(figsize=(15, 4.6), layout="constrained", facecolor=SURFACE)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1, 1])
    ax_e, ax_r, ax_v = (fig.add_subplot(gs[0, c]) for c in range(3))

    # the systems are laid out left to right in the order they were trained, with a gap
    # between the modes: a mode is one network, and nothing is shared across the gap
    method = method_label(data)
    pos, ticks, labels, bounds = 0, [], [], []
    for mode, colour, marker in zip(modes, colours, MARKERS):
        systems = mode["systems"]
        x = np.arange(pos, pos + len(systems))
        ticks += list(x)
        labels += [short(s["label"]) for s in systems]
        bounds.append((x[0], x[-1], mode["mode"], colour))

        emean, eerr = energy_keys(systems)
        kw = dict(color=colour, lw=1.6, marker=marker, ms=7, mew=1.2)
        ax_e.errorbar(x, [s[emean] for s in systems],
                      yerr=[s[eerr] for s in systems], capsize=3,
                      label=f"{method}, {mode['mode']}", **kw)
        ax_e.plot(x, [s["ed_E"] for s in systems], ls="none", marker=marker, ms=13,
                  mfc="none", mec=REF_C, mew=1.3,
                  label="ED" if mode is modes[0] else None)
        ax_r.plot(x, floored([s["rel"] for s in systems]), ls="-", **kw)
        ax_v.plot(x, floored([s["var_E_loc"] for s in systems]), ls="-", **kw)
        pos += len(systems) + 1

    for ax in (ax_e, ax_r, ax_v):
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.5)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        # a light band behind each mode, so the three networks are visibly three
        for lo, hi, name, colour in bounds:
            ax.axvspan(lo - 0.5, hi + 0.5, color=colour, alpha=0.05, lw=0)
            # the mode name goes just outside the frame: inside, it lands on the data
            ax.annotate(name, xy=((lo + hi) / 2, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(0, 3), textcoords="offset points", ha="center",
                        color=colour, fontsize=8.5)
        style(ax)

    ax_e.set_ylabel(r"$E_0$  $[t]$")
    ax_e.set_title("ground-state energy: one network per mode, all its systems at once",
                   fontsize=9, color=INK, pad=20)
    legend(ax_e, fontsize=7.5, ncol=2)

    for ax, values, name, title in (
            (ax_r, "rel", r"$|E_{var} - E_{ED}| \, / \, |E_{ED}|$", "relative error"),
            (ax_v, "var", r"$|\mathrm{Var}(E_{loc})|$", "variance of the local energy")):
        ax.set_yscale("log")
        ax.axhline(EPS, color=REF_C, lw=1.2, ls=(0, (4, 2)))
        ax.annotate(r"double precision $\epsilon$", xy=(0.02, EPS), xycoords=("axes fraction", "data"),
                    xytext=(0, 4), textcoords="offset points", color=REF_C, fontsize=7.5)
        ax.set_ylabel(name)
        ax.set_ylim(EPS / 4, None)
        ax.set_title(title, fontsize=9, color=INK, pad=20)

    worst = data["worst_relative_error"]
    check = data["ed_reference_check"]
    arch = data["architecture"]
    fig.suptitle(
        f"{method} vs exact diagonalization   |   "
        f"{data['L']}×{data['L']} torus,  $N_e={data['Ne']}$,  $U={data['bare_U']:g}$,  "
        f"$t={data['bare_t']:g}$   |   "
        f"{arch['nhead']}×{arch['f']}, {arch['num_layers']} layers, FiLM"
        + (" every layer" if arch["film_every_layer"] else "") + f" ({arch['film_hidden']})   |   "
        f"{data['N_steps']} steps, {data['N_mc_per_system']} chains/system, lr={data['eta']:g}\n"
        f"worst relative error over all "
        f"{sum(len(m['systems']) for m in modes)} systems: {worst:.1e}"
        + (f"   ({worst / EPS:.1f} $\\epsilon$)" if worst < 1e-9 else "") + "   |   "
        + f"convention checked against {Path(check['source']).name}: "
        f"{check['computed']:.12f}",
        fontsize=8.5, color=INK_MUTED, y=1.10)

    out = args.out or args.json.with_suffix(".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, facecolor=SURFACE, bbox_inches="tight")
    print("Benchmark:", out)
    return out


if __name__ == "__main__":
    main(build_args().parse_args())
