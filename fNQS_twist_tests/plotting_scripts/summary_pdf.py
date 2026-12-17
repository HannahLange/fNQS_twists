#!/usr/bin/env python
"""One PDF per foundation run: every figure that run has, in reading order.

The plotting scripts each write their own PNG, which is what you want while a job
is still going and you are watching one thing.  Once a run is finished the figures
belong together -- the energies say whether the states are converged, the pairing
summary and its decays say what they do, and the correlation planes say what the
state looks like -- so this builds them all and writes them as the pages of

    figures/summary_N{Ne}_{mode}.pdf

The pages are drawn by the scripts themselves, called in process rather than
copied: there is one implementation of each figure and this only decides which to
ask for and in what order.  They are asked not to write their own PNGs, so the PDF
is the one place a figure lives and there is no second copy to keep in step; run a
script directly when a single figure as a PNG is what you want.

    python summary_pdf.py                  # every run under states/
    python summary_pdf.py --run '*Ne50*'
    python summary_pdf.py --pages curves pairing hd charge
"""
import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

SCRIPTS = Path(__file__).resolve().parent     # this folder: the sibling plotting scripts
HERE = SCRIPTS.parent                         # fNQS/: states/, results/ and figures/ live there
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE))

import plot_bondkin
import plot_curves
import plot_gap
import plot_hd_plane
import plot_hole_spin
import plot_pair_binding
import plot_paircond
import plot_pairing_map
import plot_translation
import stiffness

#: page -> (module, extra command-line arguments).  Order is the order of the PDF:
#: first whether the optimization converged, then what the states pair like, then
#: what their correlations look like.  A page whose script finds nothing to draw is
#: skipped with its complaint printed, so a half-measured run still gets a PDF.
PAGES = {
    # two pages: E/N and Var(E_loc)/N as a cell per system, then the converged
    # Var(E_loc)/N as a map over the swept parameters, which covers the whole sweep
    # and not only the systems with an NQS run to compare against
    "curves":  (plot_curves, []),
    "pairing": (plot_pairing_map, []),
    # the same pair correlator as the page above but read at |r| = 1 instead of over the
    # far shells: C_p(r=1) = 2<Delta^dag_i Delta_{i+x}> is the local pairing amplitude, which
    # is finite whether or not the long-range order the first page measures survives.  It
    # sits directly under that page, so the long- and short-distance readings of one
    # correlator are turned to one after the other
    "nn":      (plot_pairing_map, ["--at", "nn", "--decays", "none", "--phi_floor", "0"]),
    # the same pairing, read in momentum space: p(k) by the mixed estimator and the
    # BCS gap scale fitted to it.  It follows the two C_p pages because it is the third
    # reading of one thing -- long range, short range, then the pair wavefunction --
    # and because its Cbar_p panel is the cross-check on the first page's Phi
    "gap":     (plot_gap, []),
    "hd":      (plot_hd_plane, ["--quantity", "hd"]),
    # the spin plane with the full estimator, not the zz one: they are the same quantity
    # only for a state that is an SU(2) singlet, so two pages of it would be two pages of
    # the same thing wherever the state is one and a puzzle wherever it is not
    "spin":    (plot_hd_plane, ["--quantity", "spin", "--spin", "full"]),
    # the spin bonds seen only where the holes are: the polaron/pairing reading of the same
    # spin background the `spin` page maps, so it follows it
    "holespin": (plot_hole_spin, []),
    # what the state does to the hopping itself: the bond kinetic energy and the
    # measured t_eff = t + t_n K_tn/K_t.  Only a run measured with `--observables bonds`
    # has it -- the t_n sweeps -- and the page is skipped for the rest
    "bonds":   (plot_bondkin, ["--quantities", "teff", "dteff"]),
    # the same bond kinetic energy, resolved by how far apart two dopants sit: the
    # kinetic energy a pair gives up by binding, and how much density-assisted hopping
    # a bound pair still enjoys.  It refines the page above, so it follows it, and like
    # that one it only draws for a run measured with `paircond`
    "paircond": (plot_paircond, []),
    # does the trained state still commute with the lattice translations?  <T_d> for
    # every displacement, over the sweep.  The SBP head is a K = 0 eigenstate for any
    # parameters, so there the page is a check on the sampling; the determinant head
    # is under no such constraint, and there it is a check on the ansatz.  Only a run
    # measured with `--observables translation` has the files
    "translation": (plot_translation, []),
    # the twisted runs' dE/dtheta, all of them on one axes: the response of these
    # states to a phase gradient, whose slope at theta = 0 is the superfluid
    # stiffness.  It is NOT about the run it is bundled with -- see GLOBAL_PAGES
    "flux":    (stiffness, ["--figures", "current"]),
    "charge":  (plot_hd_plane, ["--quantity", "charge"]),
    # whether the two dopant holes *bind*, which is a property of the spectrum and not of
    # the pair correlation above: it needs the half-filled sector to subtract and the
    # one-hole sector for E_b, so it only draws for an Ne = L*L - 2 run that has them
    # t' = +-0.2 and not the ends of the axis: that is the window the cuprate t'/t sits
    # in and the one the flux runs were taken at, so the maps are of the points the rest
    # of the work is about.  t_n keeps the ends, where its effect is largest.
    "binding": (plot_pair_binding,
                ["--points", "0,0 -0.2,0 0.2,0 0,-0.5 0,0.5 -0.2,-0.5 0.2,0.5"]),
}

#: the pages a summary gets unless asked otherwise.  Two are built but left out:
#: `charge` -- the <n_i n_j>_c plane -- because the charge correlation sums the hole,
#: doublon and cross channels, so the hole-doublon page already carries the part of it
#: that distinguishes these states; and `binding`, because it is about a single pair and
#: needs two more particle-number sectors, so it applies to an Ne = L*L - 2 run and says
#: nothing anywhere else.  Ask for either with --pages.
DEFAULT_PAGES = [page for page in PAGES if page not in ("charge", "paircond")]

#: page -> whether a run is one the page is about.  `binding` is a question about a
#: *single* pair of dopants -- the relative wavefunction |Phi(R)|^2, its ratio to two
#: independent dopants, and the pair size -- so it is built for an Ne = L*L - 2 run and
#: skipped, with its reason printed, for every other.  It used to be left out of
#: DEFAULT_PAGES for that reason, which also left it out of the one summary it belongs
#: in; the condition says where it belongs instead of excluding it everywhere.
APPLIES_TO = {"binding": (lambda L, ne: ne == L * L - 2,
                          "it is the two-dopant page, and this is not an Ne = L*L - 2 run")}

#: page -> the run modes it is built for.  These pages draw *other* runs than the one
#: being bundled, so they are given no ``--run`` of its own and would otherwise be
#: repeated, identically, in every PDF.  The twists were taken at points of the
#: (t', t_n) grid, so `flux` belongs with the hopping sweeps and nowhere else; a run
#: of another mode simply skips it.  They are still narrowed to the bundled run's
#: ``L`` and ``N_e`` -- see ``build`` -- so the N_e = 50 summary shows the twists taken
#: at half-filling-minus-14 and not, on the same axes, the ones at N_e = 62, and to
#: ``--states``, so a summary of another model shows that model's twists or no page.
GLOBAL_PAGES = {"flux": ("hopping",)}


def figures_of(module, run_name, extra, dirs=None):
    """the figures one script opens for one run, in the order it opened them.

    pyplot keeps every figure a script makes until someone closes it, so the new
    numbers after the call are exactly that script's output -- which saves having
    to give three scripts a second way of returning what they have already drawn.
    """
    before = set(plt.get_fignums())
    # --no-png: the figure is a page of this PDF, and a PNG beside it would be a second
    # copy that goes stale.  --keep_open: pyplot has to still hold the figure afterwards.
    # Both are passed only where the script declares them -- an unknown flag would make
    # argparse exit -- and then set on the namespace regardless, so a page whose script
    # grows a different spelling, or none at all, still cannot write a PNG behind us.
    parser = module.build_args()
    flags = {opt for action in parser._actions for opt in action.option_strings}
    # a global page draws its own set of runs: --run would send it looking for the
    # bundled run among them, which is not what it is there for
    argv = [*extra] if run_name is None else ["--run", run_name, *extra]
    # where this summary's runs and results live, for a page that can be told.  Without
    # it every page would look in fNQS/states however the summary was pointed, which is
    # what a summary of fNQS_det/ needs changed and nothing else does.
    for flag, value in (dirs or {}).items():
        if flag in flags and flag not in argv:
            argv += [flag, str(value)]
    argv += [f for f in ("--no-png", "--keep_open") if f in flags]
    args = parser.parse_args(argv)
    args.png, args.keep_open = False, True
    try:
        module.main(args)
    except SystemExit as exc:                # "no pair file yet" and the like
        print(f"    skipped: {exc}")
    return [plt.figure(n) for n in plt.get_fignums() if n not in before]


def name_of(run_dir):
    """(N_e, mode, chains per system) of a run -- what its PDF is named from"""
    manifest = json.loads((run_dir / "foundation.json").read_text())
    # a manifest records the couplings per system but not the electron count, which is
    # the same for the whole run and sits in every stem
    stem = manifest["systems"][0]["stem"]
    ne = next((part[2:] for part in stem.split("_") if part.startswith("Ne")), "?")
    return ne, manifest.get("mode", "run"), manifest.get("N_mc_per_system", 0)


def pdf_names(runs):
    """run -> file name, with the walker count added wherever two runs would collide.

    A sweep redone at a bigger budget has the same N_e and the same mode, so the name
    the PDF wants is not unique by itself -- and the shorter run is usually the
    abandoned one, which must not be what the name ends up pointing at."""
    parts = {run: name_of(run) for run in runs}
    clash = {(ne, mode) for ne, mode, _ in parts.values()
             if sum(1 for a, b, _ in parts.values() if (a, b) == (ne, mode)) > 1}
    names = {}
    for run, (ne, mode, per) in parts.items():
        tail = f"_Nmc{per}" if (ne, mode) in clash else ""
        names[run] = f"summary_N{ne}_{mode}{tail}.pdf"
    return names


def shape_of(run_name):
    """``(L, Ne)`` of a run from its directory name, or ``(0, 0)`` if it has neither"""
    L = re.search(r"_L(\d+)_", run_name)
    ne = re.search(r"_Ne(\d+)_", run_name)
    return (int(L.group(1)) if L else 0, int(ne.group(1)) if ne else 0)


def size_tag(run_name):
    """``L8 N50`` off a run directory name, for labelling a page with whose run it is"""
    L = re.search(r"_L(\d+)_", run_name)
    ne = re.search(r"_Ne(\d+)_", run_name)
    return " ".join(p for p in (f"L{L.group(1)}" if L else None,
                                f"N{ne.group(1)}" if ne else None) if p) or run_name


def page_figures(module, run_name, extra, page, dirs=None):
    """(labels, figures) for one page of one run"""
    figs = figures_of(module, run_name, extra, dirs)
    # plot_curves draws one figure per entry of its QUANTITIES, and they have better
    # names than "curves, curves"; every other script draws a single figure
    labels = [q[0] for q in getattr(module, "QUANTITIES", ())]
    if len(labels) != len(figs):
        labels = [page] * len(figs)
    return labels, figs


def build(run_dir, name, pages, outdir, dpi, overlay=(), also=(), dirs=None,
          page_extra=None):
    """one run's PDF; returns its path, or None if no page had anything to draw

    ``overlay`` is for the pages that can draw a second run on their own axes -- the
    one-coupling line plots -- and goes to them as ``--overlay``.  ``also`` is the same
    runs as directory names, for every other page: a sheet of displacement maps at
    another lattice size has no axis to share with this one, so the only way to put the
    two together is to put the two sheets together, one page after the other.  Each
    page is then labelled with the run it belongs to.
    """
    drawn = []
    mode = name_of(run_dir)[1]
    for page in pages:
        module, extra = PAGES[page]
        extra = list(extra) + list((page_extra or {}).get(page, ()))
        if page in GLOBAL_PAGES:
            if mode not in GLOBAL_PAGES[page]:
                continue
            print(f"  {page}:")
            # a global page draws runs other than the bundled one, but only at this
            # run's size and filling: a stiffness at another N_e answers a different
            # question, and one axes cannot hold every twisted run there is -- the
            # categorical palette stops at six, and past that the page simply died
            L, ne = shape_of(run_dir.name)
            size = ["--run", f"*_L{L}_Ne{ne}_*"] if L and ne else []
            # ... and from the directories this summary was pointed at: the page reads
            # its own set of runs, but they must be the bundled run's own model.  A
            # summary of fNQS_det/ then has no flux run to draw and skips the page,
            # which is right -- the BCS twists are not this ansatz's stiffness
            labels, figs = page_figures(module, None, [*extra, *size], page, dirs)
            drawn += list(zip(labels, figs))
            continue
        if page in APPLIES_TO:
            applies, why = APPLIES_TO[page]
            if not applies(*shape_of(run_dir.name)):
                print(f"  {page}: skipped -- {why}")
                continue
        print(f"  {page}:")
        # --overlay goes only to the pages that declare it: `figures_of` would make
        # argparse exit on a page that has never heard of the flag
        overlays = "--overlay" in {o for a in module.build_args()._actions
                                   for o in a.option_strings}
        if overlay and overlays:
            labels, figs = page_figures(module, run_dir.name,
                                        list(extra) + ["--overlay", *overlay], page, dirs)
        else:
            labels, figs = page_figures(module, run_dir.name, extra, page, dirs)
            if also:
                labels = [f"{x} [{size_tag(run_dir.name)}]" for x in labels]
                for other in also:
                    print(f"    and again for {other}:")
                    more_labels, more = page_figures(module, other, extra, page, dirs)
                    labels += [f"{x} [{size_tag(other)}]" for x in more_labels]
                    figs += more
        drawn += list(zip(labels, figs))
    if not drawn:
        print(f"  {run_dir.name}: nothing to draw")
        return None

    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / name
    with PdfPages(out) as pdf:
        for _, fig in drawn:
            pdf.savefig(fig, dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches="tight")
    for _, fig in drawn:
        plt.close(fig)
    print(f"  -> {out}  ({len(drawn)} pages: {', '.join(p for p, _ in drawn)})")
    return out


def build_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--states", type=Path, default=HERE / "states")
    p.add_argument("--run", default="*", metavar="PATTERN",
                   help="which foundation runs to bundle (default: all of them)")
    p.add_argument("--pages", nargs="+", choices=list(PAGES), default=DEFAULT_PAGES,
                   help="which pages, in this order (default: "
                        + ", ".join(DEFAULT_PAGES) + ")")
    p.add_argument("--overlay", nargs="*", default=[], metavar="PATTERN",
                   help="extra run(s) to draw on the same axes as the run being built, "
                        "wherever a page supports it (the pairing summary of a one-coupling "
                        "sweep).  Use it to put two fillings in one PDF: "
                        "--run '*Ne50*V_*' --overlay '*Ne112*V_*'")
    p.add_argument("--results", type=Path, default=HERE / "results",
                   help="where the measured files are.  With --states it is what points a "
                        "summary at another directory of runs, e.g. fNQS_det/")
    p.add_argument("--phi_floor", type=float, default=None, metavar="PHI",
                   help="the cutoff on the pairing page: a system whose Phi stays under "
                        "it is drawn as unordered (plot_pairing_map's own default is "
                        "0.01).  A head with a smaller order parameter needs a smaller "
                        "one -- 0.005 for the determinant runs")
    p.add_argument("--curves_overlay", default=None, metavar="PATTERN",
                   help="a second foundation run drawn into the energy and variance curves "
                        "of every system: the same sweep with a different ansatz.  It is "
                        "looked up in fNQS/states whatever --states says, so a summary of "
                        "fNQS_det/ can carry the pairing-head (BCS) curves: "
                        "--curves_overlay '*hopping*Ne50*sbp*'")
    p.add_argument("--curves_systems", nargs="+", default=None, metavar="PATTERN",
                   help="which systems of the sweep get a curve panel, matched against "
                        "their stem.  The default draws only the ones with an NQS run to "
                        "compare against, which on a 121-point sweep is one or two; name "
                        "the points of the sweep that matter instead, e.g. "
                        "--curves_systems '*tp0.0_tn0.0*' '*tp0.2_tn0.0*'")
    p.add_argument("--outdir", type=Path, default=HERE / "figures")
    p.add_argument("--dpi", type=int, default=160,
                   help="raster resolution of the images inside the PDF")
    return p


def _is_twist(manifest_path):
    """True for a --mode flux run, whose batch is twists over one Hamiltonian"""
    try:
        return json.loads(manifest_path.read_text()).get("kind") == "twist"
    except (OSError, ValueError):
        return False


def main(args):
    import fnmatch
    runs = sorted(m.parent for m in args.states.glob("fNQS_*/foundation.json")
                  if (fnmatch.fnmatch(m.parent.name, args.run)
                      or fnmatch.fnmatch(m.parent.name, f"*{args.run}*"))
                  # a --mode flux run's batch is twists, not couplings: these pages are
                  # built around a sweep, and its stiffness has a page of its own
                  # (stiffness.py).  Named explicitly, it is still built.
                  and not (args.run == "*" and _is_twist(m)))
    if not runs:
        raise SystemExit(f"no foundation run in {args.states} matches {args.run!r}")
    names = pdf_names(runs)
    print(f"{len(runs)} run(s):")
    for run_dir in runs:
        print(run_dir.name)
        # a run never overlays itself, however loosely the pattern was written
        overlay = [o for o in args.overlay if not fnmatch.fnmatch(run_dir.name, o)]
        # NOTE: never name this summary_<mode>.pdf -- that is plot_V_phi.py's file,
        # the cross-doping comparison, and this would overwrite it
        name = names[run_dir]
        # the same runs as directory names, for the pages that cannot overlay
        also = sorted({m.parent.name for o in overlay
                       for m in args.states.glob("fNQS_*/foundation.json")
                       if (fnmatch.fnmatch(m.parent.name, o)
                           or fnmatch.fnmatch(m.parent.name, f"*{o}*"))
                       and m.parent != run_dir})
        # where this run lives.  A global page draws runs of its own, but out of these
        # same directories -- see `build`
        dirs = {"--states": args.states, "--results": args.results}
        curves_extra = []
        if args.curves_overlay:
            curves_extra += ["--overlay", args.curves_overlay]
        if args.curves_systems:
            curves_extra += ["--systems", *args.curves_systems]
        page_extra = {"curves": curves_extra} if curves_extra else {}
        if args.phi_floor is not None:
            # `nn` sets its own floor of 0 and is left alone: the local amplitude is
            # finite whether or not the long-range order is
            page_extra["pairing"] = ["--phi_floor", str(args.phi_floor)]
        build(run_dir, name, args.pages, args.outdir, args.dpi,
              overlay=overlay, also=also, dirs=dirs, page_extra=page_extra)


if __name__ == "__main__":
    main(build_args().parse_args())
