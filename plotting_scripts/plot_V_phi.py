#!/usr/bin/env python
# --------------------------------------------------------------------------- #
# A copy of ~/FH+V_AFQMC/fNQS/plotting_scripts/plot_V_phi.py, taken on 2026-12-14, so
# that this directory draws its own figures without that tree on sys.path.  Here
# the scripts' HERE is fNQS_twists/ -- its own states/, results/ and figures/ --
# and HERE.parent is Tachys/, which carries plotstyle.py and NQS/plot_nqs.py.
# The two copies are independent from here on: a change wanted in both has to be
# made in both.
# --------------------------------------------------------------------------- #
"""Phi against the attraction, every doping on one figure, V beside V^d.

The per-run summaries answer "what does this sweep do"; this answers the question
across them -- whether the pair order parameter grows with the attraction the same
way at every doping, and whether the bond attraction V and the doublon attraction
V^d do the same thing.  Those are the two comparisons a single run cannot make, so
they get a figure of their own rather than another page of each run's PDF.

One row per symmetry channel and one column per coupling, every doping a curve:

  * d_{x^2-y^2}  -- the channel this is about
  * extended s   -- the singlet control.  It has no reason to order here, so a
                    doping where it rises with the attraction as fast as d is a
                    doping where nothing is pairing
  * p_x, p_y     -- the S_z = 0 triplet (the pair operator is c_up c_dn and the bond
                    form factor is odd).  Drawn in one row, p_x solid and p_y dashed:
                    C_4 makes them the same number, so the pair is also a check that
                    the state has not gone nematic.  A nearest-neighbour *attraction*
                    is the one place these can order, which is why they are here

Phi = sqrt(<C_p>) over the shells |r| >= L/2 -- `plot_pairing_map.py`'s quantity,
read through its own code, so a point on this figure is the point that run's page
shows.  C_p is signed, so a channel whose far shells average negative has no Phi at
all: that point is drawn as a cross on the floor line, which says "measured, no
order" and not "not measured".  Both are different from a gap in the curve.

The V = 0 end of both columns is the same state, and in fact the same file: a
baseline system's stem carries no coupling, so the V and V^d sweeps of one doping
write it to one name (`compare_runs.py` flags this).  It is drawn hollow in both
columns as a reminder that the two columns meet there by construction.

Further pages carry the same dopings and couplings as *maps*, a row per doping and
coupling and a column per |V|, each page on one colour scale:

  * the hole-doublon asymmetry <n^h n^h>_c - <n^d n^d>_c -- the particle-hole
    asymmetry of the doped state.  --no-maps drops it
  * the spin correlation <S_i . S_{i+r}> -- the antiferromagnet the attraction is
    eating into, which is the other half of the story a pairing curve tells: a
    doping where Phi rises while the staggered pattern is still there is not the
    same state as one where it rises after it has gone.  --no-spin-maps drops it
  * the momentum distribution n_sigma(k) over the Brillouin zone -- what is left of
    the Fermi surface while the pairing grows.  A sharp step is a Fermi liquid, a
    smeared one is not, and the free surface is drawn on every cell as the reference.
    It is the transform of the one-body factor `calculate_paircorrs` already measures
    for the non-interacting subtraction of its own correlation (slot 1 of a pair
    file), so it costs no measurement of its own -- but it needs that factor at EVERY
    displacement, which a `cheap` pair run does not measure.  --no-nk-maps drops it

Phi is one number per state and says whether it pairs; the maps say what the
state's correlations look like while it does, and the pages are read together.

A last page carries the superfluid stiffness, drawn by `stiffness.py` off the twisted
(`fNQS_flux_*`) runs under the same --states: rho_s from the curvature of E(theta), and
the band mass it implies.  Phi says the pairs are correlated at long range; this says
whether they carry a response.  The twists are their own runs, so that page need not
cover the same couplings as the sweep, and usually covers fewer.  --no-stiffness drops it.

Writes figures/summary_V.pdf (summary_U.pdf for a U sweep).  A PNG is written only if asked for with --png: the
PDF is the deliverable and a PNG beside it would be a second copy to keep in step.

    python plot_V_phi.py
    python plot_V_phi.py --at nn            # the same panels read at r = 1
    python plot_V_phi.py --share row        # one y scale per channel, not one overall
    python plot_V_phi.py --map_scale row    # a colour scale per sweep, not one page-wide
    python plot_V_phi.py --spin full        # the spin page with the flip part put back
    python plot_V_phi.py --no-maps          # Phi and the spin page alone
    python plot_V_phi.py --nk_scale page    # the n(k) page stretched to its own maximum
    python plot_V_phi.py --stiffness_figure fit    # the slope and its pulls, not rho_s
"""
import argparse
import fnmatch
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.backends.backend_pdf import PdfPages

SCRIPTS = Path(__file__).resolve().parent     # this folder: the sibling plotting scripts
HERE = SCRIPTS.parent                         # fNQS/: states/, results/ and figures/ live there
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "NQS"))
from plotstyle import (DIV, GRID, INK, INK_MUTED, MARKERS, NOISE_SIGMA, REF_C, SEQ,
                       SURFACE, cat_colors, dead_fraction, deadzone, legend, noise_floor,
                       style, style_colorbar)
import free_fermion
import plot_nqs
from plot_nqs import (CP_FACTOR, Run, centered, mask_origin, order_parameter,
                      shell_table)
from plot_hd_plane import DEFAULT_NOISE, QUANTITIES, symmetrize, symmetrize_err
from plot_pairing_map import AT, CHANNELS, decay, phi

#: the rows, as (channel keys drawn together, row title).  d and s are one channel each;
#: the two p components share a row because C_4 makes them one number with a check in it.
#: the on-site s-wave row, put in front of ROWS by `main` only when some run carries an
#: `onsite_pair` file: a row of empty panels would read as "measured, no order"
ONSITE_ROW = (("os",), r"on-site $s$  ($\Phi = |\langle c_\downarrow c_\uparrow\rangle|$, no factor 2)")

ROWS = [(("d",),        r"$d_{x^2-y^2}$"),
        (("s",),        r"extended $s$  (control)"),
        (("px", "py"),  r"$p_x$ (solid), $p_y$ (dashed)  --  $S_z=0$ triplet")]

#: the sweeps this draws, as mode -> (manifest field, axis label, panel title).  A run's
#: mode says which of the two couplings it turned on, and the field is where each system
#: records it.  Both are attractions, i.e. negative, and are drawn against their magnitude
#: so the axis runs from the plain Hubbard point outwards (see `magnitudes`).
MODES = {"V":  ("V",  r"$|V|/t$",     r"$V$"),
         "Vd": ("Vd", r"$|V^{d}|/t$", r"$V^{d}$"),
         #: the on-site attraction.  It is the same figure -- Phi against an attraction,
         #: every doping a curve -- swept on U instead of on a V, so it is a mode here and
         #: not a script of its own.  A run of it has no V run to sit beside, so it is
         #: drawn alone and its PDF is named after it (summary_U.pdf)
         "U":  ("U",  r"$|U|/t$",     r"$U$")}

#: the map pages, as (`plot_hd_plane.QUANTITIES` key, page name, the flag that drops it,
#: the suffix of its --png file).  Each is drawn with that module's own measuring
#: function, so a cell here is the cell that run's own page shows.
MAP_PAGES = [("hd",   "hole-doublon maps", "maps",      "_hd"),
             ("spin", "spin maps",         "spin_maps", "_spin")]

#: the page title's lead-in, per quantity: the symbol in QUANTITIES is the formula, this
#: is what to call it
MAP_TITLE = {"hd": "hole-doublon asymmetry", "spin": "spin correlation",
             "charge": "charge correlation"}


def build_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--states", type=Path, default=HERE / "states")
    p.add_argument("--results", type=Path, default=HERE / "results")
    p.add_argument("--run", default="*", metavar="PATTERN",
                   help="restrict to the V/V^d runs whose name matches (default: all of them)")
    p.add_argument("--pair", choices=("connected", "raw"), default="connected")
    p.add_argument("--cp_factor", type=float, default=CP_FACTOR)
    p.add_argument("--at", choices=tuple(AT), default="long",
                   help="what the curves quote: 'long' the order parameter Phi off the "
                        "|r| >= L/2 shells, 'nn' the nearest-neighbour pair correlation "
                        "itself (default: long)")
    p.add_argument("--phi_floor", type=float, default=0.01,
                   help="Phi below this counts as no order: the y axis starts here and the "
                        "line is drawn at it (default: 0.01).  --phi_floor 0 draws everything. "
                        "Ignored with --at nn, which quotes a signed correlation and not an "
                        "amplitude")
    p.add_argument("--share", choices=("all", "row", "none"), default="all",
                   help="which panels share a y scale: 'all' puts every channel and both "
                        "couplings on one, so d can be read against its controls directly; "
                        "'row' gives each channel its own, which magnifies a control that is "
                        "only noise; 'none' lets every panel autoscale (default: all)")
    p.add_argument("--maps", action=argparse.BooleanOptionalAction, default=True,
                   help="the hole-doublon displacement map page, one sheet with a row per "
                        "doping and coupling (default: on)")
    p.add_argument("--spin_maps", "--spin-maps", action=argparse.BooleanOptionalAction,
                   default=True, dest="spin_maps",
                   help="the spin correlation map page, laid out the same way: what the "
                        "antiferromagnet is doing while Phi moves (default: on)")
    p.add_argument("--nk_maps", "--nk-maps", action=argparse.BooleanOptionalAction,
                   default=True, dest="nk_maps",
                   help="the momentum distribution page: n_sigma(k) as a Brillouin-zone "
                        "map per point, laid out like the other map "
                        "sheets.  It is the one page that says whether the attraction has "
                        "eaten the Fermi surface -- a sharp step is a Fermi liquid, a "
                        "smeared one is not.  It is transformed from the one-body factor "
                        "the pair file already carries, so it costs no measurement of its "
                        "own -- but it needs the FULL displacement map, i.e. a run "
                        "measured with --no-pair_cheap (default: on, drawn for whatever "
                        "has it)")
    p.add_argument("--nk_scale", choices=("full", "page"), default="full",
                   help="the n(k) colour scale: 'full' is the physical range 0 to 1, so a "
                        "cell's colour is the occupation itself and reads the same on any "
                        "figure; 'page' stretches it to the page's own maximum, which "
                        "shows a weak sweep's trend at the cost of that absolute reading "
                        "(default: full)")
    p.add_argument("--nk_fermi", "--nk-fermi", action=argparse.BooleanOptionalAction,
                   default=True, dest="nk_fermi",
                   help="draw the non-interacting Fermi surface of each row's (L, N_e) on "
                        "its n(k) cells, as a thin line: the reference the smearing is "
                        "measured against (default: on)")
    p.add_argument("--gap", action=argparse.BooleanOptionalAction, default=True,
                   help="for a U sweep, a page of the pairing gap Delta against |U| after the "
                        "Phi page: |U| sqrt(P_0(inf)) off the on-site pair plateau, a BCS fit "
                        "to n(k), and the mean-field gap at the same density, with T_pair = "
                        "Delta/1.764 on the right axis (gap_estimates.py; default: on)")
    p.add_argument("--highlights_title", default=None, metavar="TEXT",
                   help="replace the highlights page's whole header line (the run summary "
                        "and the crossing notes) with TEXT, e.g. for a slide")
    p.add_argument("--highlights", action=argparse.BooleanOptionalAction, default=True,
                   help="a last page with the three numbers the sweep is for side by "
                        "side -- the extended-s Phi of every lattice, rho_s, and m*/m -- "
                        "and nothing else on it.  The other pages examine one quantity "
                        "each; this is the argument they add up to (default: on)")
    p.add_argument("--spin_docc", action=argparse.BooleanOptionalAction, default=True,
                   help="a last page with the double occupancy n_d and the staggered "
                        "spin structure factor S(pi,pi) of the full S.S against |U|, per "
                        "lattice (spin_docc_page; default: on)")
    p.add_argument("--two_scales", action=argparse.BooleanOptionalAction, default=True,
                   help="a page of the two temperature scales the gap and the stiffness "
                        "imply -- T* = Delta/1.764 (pair formation) and T_BKT = "
                        "(pi/8) rho_s (phase coherence) -- against |U|, with their "
                        "crossing and their ratio.  Needs a lattice whose U sweep and "
                        "twists share more than one coupling.  Both curves are T = 0 "
                        "bounds and the page says so (default: on)")
    p.add_argument("--stiffness", action=argparse.BooleanOptionalAction, default=True,
                   help="a stiffness page at the end, drawn by stiffness.py off the "
                        "twisted (`fNQS_flux_*`) runs under --states: rho_s and the band "
                        "mass it implies, across whatever couplings were twisted.  Phi "
                        "says the pairs are correlated at long range, this says whether "
                        "they flow (default: on, skipped with a printed line where there "
                        "is no twisted run or no stiffness.py)")
    p.add_argument("--geometry", choices=("all", "square", "rectangle"), default="all",
                   help="only the runs on square (L x L) or on rectangular (Lx != Ly) "
                        "lattices: the sweeps, and every lattice the stiffness, highlights "
                        "and two-scales pages collect.  With a geometry the default output "
                        "is summary_<modes>_<geometry>.pdf.  A geometry whose sweeps have "
                        "no pair observables (the spin-APBC rectangles) gets the twist pages "
                        "only: the sweeps' optimization curves, the stiffness page and "
                        "rho_s, m*/m (default: %(default)s)")
    p.add_argument("--stiffness_run", default="*flux*", metavar="PATTERN",
                   help="which twisted runs the stiffness page reads (default: every "
                        "flux run under --states)")
    p.add_argument("--stiffness_figure", choices=STIFFNESS_FIGURES, default="summary",
                   help="which stiffness page to carry.  'summary' is the composite built "
                        "here -- E(theta) and dE/dtheta (J_HF and J_HF + R separately) on "
                        "the top row, rho_s and m*/m under them, so the measurement and "
                        "what is inferred from it are on one sheet.  The rest are "
                        "stiffness.py's own single pages: 'stiffness' rho_s and m*/m "
                        "alone, 'current' J = dE/dtheta against theta, 'energy' the "
                        "E(theta) parabolas with the table, 'current_full' the "
                        "Hellmann-Feynman comparison with R below it, 'fit' the weighted "
                        "slope and its pulls (default: %(default)s)")
    p.add_argument("--spin", choices=("full", "zz"), default="zz",
                   help="the spin page's estimator: 'zz' is 3 <S^z S^z> over every reference "
                        "site, 'full' adds the spin-flip part, which is measured for the four "
                        "centre references alone and is much noisier (default: %(default)s)")
    p.add_argument("--subtract", choices=("fixed_n", "plain"), default="fixed_n",
                   help="how the disconnected part of each species correlation is taken, as in "
                        "plot_hd_plane.py (default: fixed_n)")
    p.add_argument("--symmetrize", choices=("c4v", "reflections", "none"), default="none",
                   help="symmetry the maps are averaged over.  The default is none, which is "
                        "what the V and V^d sweeps are read with everywhere else: the question "
                        "is what the interaction does to the shape of the correlations, and a "
                        "rotation average is exactly what would hide it")
    p.add_argument("--noise", type=float, default=None, metavar="SIGMA",
                   help="width of the neutral band a map colour scale holds around zero, in "
                        "units of that sheet's typical error bar; 0 turns it off.  The default "
                        "is the quantity's own, as in plot_hd_plane.py: "
                        f"{DEFAULT_NOISE!r}, falling back to {NOISE_SIGMA:g}")
    p.add_argument("--clip", type=float, default=100.0,
                   help="percentile of |value| the map colour scale saturates at; lower it if "
                        "one outlying point flattens every other cell")
    p.add_argument("--map_scale", choices=("all", "row"), default="all",
                   help="which maps share a colour scale: 'all' puts every doping and both "
                        "couplings on one, so a paler map really is a smaller asymmetry "
                        "across the whole page; 'row' gives each sweep its own scale and its "
                        "own colourbar, which shows a sweep's own trend at the cost of the "
                        "comparison between them (default: all)")
    p.add_argument("--curves", action=argparse.BooleanOptionalAction, default=False,
                   help="lead with the optimization curves -- E/N and Var(E_loc)/N against "
                        "the step, a panel per point, plus the converged-variance map -- of "
                        "every run drawn, so one file carries both whether the states are "
                        "converged and what they pair like.  Off by default: a V/V^d run "
                        "already has those pages in its own summary_N*.pdf, and repeating "
                        "them here would be a second copy to keep in step (default: off)")
    p.add_argument("--free_exact", action=argparse.BooleanOptionalAction, default=False,
                   help="at the non-interacting point of a sweep (U = V = V^d = t_n = 0), "
                        "draw the EXACT free-fermion values -- Wick's theorem on the "
                        "tight-binding ground state -- in place of the measured ones, for "
                        "every observable on every page.  The free state is a Slater "
                        "determinant and its correlations are closed forms, so this "
                        "replaces a sampled point by the answer; the pages say so in their "
                        "titles.  Use it where the shared network has not converged that "
                        "point (default: off)")
    p.add_argument("--curves_systems", nargs="+", default=None, metavar="PATTERN",
                   help="which systems get a panel on the curves page, matched against "
                        "their stem.  Use it to leave a point's optimization out of the "
                        "figure, e.g. --curves_systems '*_U-*' for the U sweep without its "
                        "U = 0 member")
    p.add_argument("--curves_ncols", type=int, default=5, metavar="N",
                   help="panels across on the curves page.  A 13-point sweep in one row is "
                        "unreadable, so the default wraps (default: 5)")
    # summary_pdf.py-style flags, so this can become a page of a bundle later
    p.add_argument("--keep_open", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--png", action=argparse.BooleanOptionalAction, default=False,
                   help="also write the figure as its own PNG beside the PDF (default: off -- "
                        "the PDF is the deliverable and a PNG would be a second copy)")
    p.add_argument("--out", type=Path, default=None,
                   help="the PDF to write (default: <outdir>/summary_<coupling>.pdf -- "
                        "summary_V.pdf for the V/V^d comparison, summary_U.pdf for a U sweep)")
    p.add_argument("--outdir", type=Path, default=HERE / "figures")
    p.add_argument("--dpi", type=int, default=200)
    return p


def _geometry_ok(manifest, geometry):
    """whether a run's lattice is of `geometry`: 'all', 'square' (Lx == Ly) or
    'rectangle' (Lx != Ly).  An old manifest without Lx/Ly is square (L x L)."""
    if geometry == "all":
        return True
    square = isinstance(_flux_size(manifest), int)
    return square if geometry == "square" else not square


def pick_runs(args):
    """{(L, Ne): {mode: (dir, manifest)}} -- the V and V^d sweep of every doping measured.

    A doping redone at a bigger budget leaves two runs of the same mode behind, and the
    abandoned one is usually the shorter: the one kept is the one with the most points
    that actually have a pair file, with the chain count as the tie-break."""
    found = {}
    for path in sorted(args.states.glob("fNQS_*/foundation.json")):
        name = path.parent.name
        if not (fnmatch.fnmatch(name, args.run) or fnmatch.fnmatch(name, f"*{args.run}*")):
            continue
        manifest = json.loads(path.read_text())
        mode = manifest.get("mode")
        if mode not in MODES:
            continue
        if not _geometry_ok(manifest, args.geometry):
            continue
        if manifest.get("spin_apbc"):
            # run_fnqs.py skips the pair groups under the spin APBC (they carry a gauge
            # phase), so there is nothing for this summary -- and the _sapbc / L8x10 stems
            # do not parse with plot_nqs.TAG_RE
            print(f"  {name}: spin-APBC run, no pair observables -- skipped")
            continue
        runs = [Run(s["stem"], args.results, args.states) for s in manifest["systems"]]
        measured = sum(r.has(f"{CHANNELS['d'][0]}_pair") for r in runs)
        if not measured:
            print(f"  {name}: no pair file for any of its {len(runs)} points -- skipped")
            continue
        key = (runs[0].L, runs[0].Ne)
        rank = (measured, manifest.get("N_mc_per_system", 0))
        if rank > found.get(key, {}).get(mode, (None, None, (-1, -1)))[2]:
            found.setdefault(key, {})[mode] = (path.parent, manifest, rank)
    return found


def magnitudes(x, mode):
    """the sweep's coupling as the strength |V| it is, increasing away from zero.

    Every sweep here is an *attraction*, so the signed values run 0, -0.1, ... -1 and a
    plot against them reads right to left.  |V| turns that round without changing a
    number.  A sweep that ever carries both signs is a different figure -- the two
    branches would land on top of each other -- so there the signed value is kept."""
    nonzero = x[x != 0.0]
    if nonzero.size and (nonzero > 0).any() and (nonzero < 0).any():
        print(f"  {mode}: both signs in the sweep -- drawn against the signed coupling, "
              "not |V|, so the two branches stay apart")
        return x, False
    return np.abs(x), True


def curve(manifest, mode, args):
    """(couplings, {channel: (values, errors)}, baseline mask) of one sweep.

    The values are read through `plot_pairing_map.phi`, so they are the numbers that
    run's own page carries and there is one implementation of Phi."""
    field = MODES[mode][0]
    # ordered by what is plotted, so the line joins the points along the axis and not
    # along the signed coupling it was swept as
    folded, _ = magnitudes(np.array([s[field] for s in manifest["systems"]], dtype=float), mode)
    systems = [s for _, s in sorted(zip(folded, manifest["systems"]), key=lambda p: p[0])]
    x = np.sort(folded)
    #: a baseline system has every coupling at zero, so its stem carries none and the two
    #: sweeps of one doping share the file.  Marked, not dropped: it is a real point.
    off = ("tprime", "tn", "V", "Vd") + (() if field in ("V", "Vd") else (field,))
    base = np.array([all(s[f] == 0.0 for f in off) for s in systems])
    keys = [k for row in ROWS for k in row[0]]
    value = {c: np.full(x.size, np.nan) for c in keys}
    error = {c: np.full(x.size, np.nan) for c in keys}
    #: points a pair file was read for.  An undefined Phi is a measured point with no
    #: order, which must not draw the same as a point the job has not reached.
    seen = np.zeros(x.size, dtype=bool)
    #: how many |r| >= L/2 shells each point's Phi is the mean of.  That is a property of
    #: the FILE and not of the lattice: `shell_profile` drops a shell no measured
    #: displacement falls in, so a point measured `cheap` -- the x axis, the y axis and
    #: the diagonal -- averages over only the shells those reach, and a point measured in
    #: full averages over all of them.  Both are honest, but they are not the same
    #: average, and a sweep that mixes the two has to say so rather than draw one curve.
    shells = np.zeros(x.size, dtype=int)
    tables = None
    for i, s in enumerate(systems):
        run = Run(s["stem"], args.results, args.states)
        if not run.has(f"{CHANNELS['d'][0]}_pair"):
            continue
        if tables is None:
            # both orientations of the shell table: s and d may be averaged across the
            # x <-> y reflection, p_x and p_y may not (plot_pairing_map.CHANNELS)
            tables = {swap: shell_table(*run.shape, swap=swap) for swap in (True, False)}
        seen[i] = True
        for c in keys:
            if run.has(f"{CHANNELS[c][0]}_pair"):
                value[c][i], error[c][i] = phi(run, c, args, tables)
        # read off d, the channel the page is about, and through the same two functions
        # Phi itself goes through, so the count is the one that produced the number
        dist, cp, cp_err, _ = decay(run, "d", args, tables)
        shells[i] = order_parameter(dist, cp, cp_err, run.shape, args.cp_factor)[4]
    return x, value, error, base, seen, shells


def quantity_maps(manifest, mode, args, quantity):
    """(couplings, [map or None], [error or None]) -- one sweep's sheet of one correlation.

    The map is `plot_hd_plane`'s, whichever quantity is asked for -- the hole-doublon
    asymmetry or the spin correlation -- centred with r = 0 blanked and measured by that
    module's own function, so a cell here is the cell that run's page shows.  A point
    whose files are missing comes back as None rather than as a zero map, which would
    draw as a resolved absence of correlation."""
    field = MODES[mode][0]
    folded, _ = magnitudes(np.array([s[field] for s in manifest["systems"]], dtype=float), mode)
    systems = [s for _, s in sorted(zip(folded, manifest["systems"]), key=lambda p: p[0])]
    x = np.sort(folded)
    needs, measure = QUANTITIES[quantity][0], QUANTITIES[quantity][1]
    maps, errors, table = [], [], None
    for s in systems:
        run = Run(s["stem"], args.results, args.states)
        if not all(run.has(name) for name in needs):
            maps.append(None), errors.append(None)
            continue
        if table is None:
            table = shell_table(*run.shape, swap=args.symmetrize == "c4v")
        value, err, _, _ = measure(run, args)
        if args.symmetrize != "none":
            value, err = symmetrize(value, table), symmetrize_err(err, table)
        maps.append(centered(mask_origin(value)))
        errors.append(err)
    return x, maps, errors


def matches(system, patterns):
    """whether a manifest entry is one of the systems `--curves_systems` names.

    plot_curves.py's own rule, so the two figures agree on what a pattern means: a stem
    matched outright or anywhere inside it.  No patterns means every system.
    """
    if not patterns:
        return True
    stem = system.get("stem", "")
    return any(fnmatch.fnmatch(stem, p) or fnmatch.fnmatch(stem, f"*{p}*")
               for p in patterns)


def one_body(run):
    """g(R) = 1/N sum_r <c^dag_up(r + R) c_up(r)> of one state, or None if it is partial.

    Slot 1 of a pair file.  ``observables.calculate_paircorrs`` measures it for its own
    sake -- it is the non-interacting factor the connected pair correlation is formed
    against, ``connected = pair - up * down`` -- so the one-body density matrix of these
    runs is already on disk and n(k) costs nothing further to read.  It is the same array
    in every channel (the form factor weights only the down-spin block, slot 2), so it is
    taken from d, the channel every run here measures.

    A `cheap` pair run measures the x axis, the y axis and the diagonal and leaves the
    rest NaN, and that is not enough: n(k) sums over every displacement at every k, so
    one missing R takes out the whole map and not a part of it.  Such a run comes back
    None rather than with the gaps filled, because nothing honest fills them -- the point
    group sends an axis to an axis and a diagonal to a diagonal, so a general (a, b) is
    not a measured displacement in disguise.  Since 2026-12-15 a cheap run measures g(R)
    at every displacement anyway (only the pair terms are cut), so this bites only on
    files from before that.
    """
    res, _ = run.array(f"{CHANNELS['d'][0]}_pair")
    g = np.asarray(res[..., 1], dtype=float)
    return g if np.isfinite(g).all() else None


def momentum_distribution(g):
    """n_sigma(k) from g(R), with sum_k n_sigma(k) = N_e / 2.

    c_k = N^{-1/2} sum_r e^{-i k r} c_r gives n_sigma(k) = sum_R e^{+i k R} g(R) with
    g the displacement average above, i.e. the *inverse* transform times N -- the
    opposite sign to `np.fft.fft2`, because g is stored as <c^dag(r + R) c(r)> and not
    as <c^dag(r) c(r + R)>.  It agrees with `observables.calculate_mixed`'s own n_k,
    which transforms the other ordering the other way.

    Real by construction on an inversion-symmetric state; the imaginary part is Monte
    Carlo noise and is dropped, having first been small."""
    return np.real(np.fft.ifft2(g)) * g.size


def nk_maps(manifest, mode, args):
    """(couplings, [n_sigma(k) map or None], [sum_k n_sigma(k) or nan]) -- one sweep's sheet.

    Gamma-centred (`fftshift`), so a cell is the whole Brillouin zone with k = 0 in the
    middle, k_x across and k_y up -- `plot_gap.py`'s convention for its p(k) sheets, so
    the momentum-space pages of one run are read in the same frame.

    Nothing is subtracted and nothing is normalised.  n_sigma(k) is the occupation of one
    momentum state by one spin and lives in [0, 1] by construction, which is a scale a
    colour can carry directly; the third return is sum_k n_sigma(k), which must come back
    as N_e / 2 and is the check that it did.

    A point whose one-body map is partial is None rather than a map with holes in it: an
    empty cell is "not measured", and there is no part of n(k) a cheap pair run does
    resolve."""
    field = MODES[mode][0]
    folded, _ = magnitudes(np.array([s[field] for s in manifest["systems"]], dtype=float), mode)
    systems = [s for _, s in sorted(zip(folded, manifest["systems"]), key=lambda p: p[0])]
    x = np.sort(folded)
    maps, totals = [], []
    for s in systems:
        run = Run(s["stem"], args.results, args.states)
        g = one_body(run) if run.has(f"{CHANNELS['d'][0]}_pair") else None
        if g is None:
            maps.append(None), totals.append(np.nan)
            continue
        n_k = momentum_distribution(g)
        maps.append(np.fft.fftshift(n_k))
        totals.append(float(np.sum(n_k)))
    return x, maps, totals


def fermi_surface(L, Ne, t, tp):
    """the non-interacting Fermi surface in a cell's own pixel coordinates, or None.

    An n(k) map is read against the step it would be at U = 0, so the free surface is
    drawn on top of every cell of a row.  `imshow` puts k-index i at pixel i, and
    `fftshift` sends the momentum 2 pi m / L to pixel i = m + L/2, i.e. pixel i carries
    k = 2 pi (i - L/2) / L.  The contour is evaluated on a fine grid in those pixel
    coordinates, so it lands on the image without a transform of its own.

    The level is the midpoint between the highest occupied and the lowest empty energy,
    not the Fermi energy itself: on a finite lattice a contour drawn exactly at
    eps_F runs *through* the outermost occupied k rather than between the filled and
    the empty ones, which is the boundary the line is there to show.  An open shell has
    no such midpoint and no single determinant behind it, so it gets no line."""
    try:
        occ = free_fermion.occupied(L, L, Ne, t, tp)
    except ValueError:
        return None
    eps = free_fermion.dispersion(L, L, t, tp)
    level = 0.5 * (float(eps[occ].max()) + float(eps[~occ].min()))
    fine = np.linspace(-0.5, L - 0.5, 24 * L + 1)
    k = 2.0 * np.pi * (fine - L / 2.0) / L
    KX, KY = np.meshgrid(k, k, indexing="ij")
    band = -2.0 * t * (np.cos(KX) + np.cos(KY)) - 4.0 * tp * np.cos(KX) * np.cos(KY)
    return fine, band, level


def nk_sheet(found, dopings, modes, args):
    """the momentum distribution page: a row of n(k) maps per doping and coupling.

    Laid out exactly as `map_sheet`'s pages -- the same rows, the same |V| columns -- so
    the three sheets of one figure stack and a column is one coupling strength all the
    way down.  What differs is the colour: n_sigma(k) is positive and bounded by 1, so it
    is drawn on a sequential scale from 0 rather than on a diverging one around it, and
    there is no neutral band -- a transform of the whole displacement map has no per-k
    error bar of its own to set one by."""
    rows = [(key, mode) for key in dopings for mode in modes if mode in found[key]]
    sheets = {r: nk_maps(found[r[0]][r[1]][1], r[1], args) for r in rows}
    columns = sorted({round(float(v), 6) for x, _, _ in sheets.values() for v in x})
    stack = [m for r in rows for m in sheets[r][1] if m is not None]
    if not columns or not stack:
        return None

    # the physical range by default: n_sigma(k) is the occupation of one momentum state
    # by one spin, so 0 and 1 are the empty and the full state and a colour means the
    # same thing on any figure drawn this way
    vmax = 1.0 if args.nk_scale == "full" else (
        float(np.nanmax([np.nanmax(m) for m in stack])) or 1.0)

    fig = plt.figure(figsize=(1.3 * len(columns) + 3.4, 1.3 * len(rows) + 1.9),
                     layout="constrained", facecolor=SURFACE)
    fig.set_constrained_layout_pads(hspace=0.015, wspace=0.015)
    gs = fig.add_gridspec(len(rows), len(columns), hspace=0.015, wspace=0.015)
    im, cells, missing, off = None, [], 0, 0.0
    for r, row in enumerate(rows):
        (L, Ne), mode = row
        x, maps, sums = sheets[row]
        # the sum rule, as the page's own check: sum_k n(k) = N_e point by point
        off = max([off, *(abs(total - Ne / 2) for total in sums if np.isfinite(total))])
        # t and t' are the row's, read off any one of its systems: a sweep varies the
        # coupling and not the band, so every point of a row has the same Fermi surface
        band_run = Run(found[row[0]][mode][1]["systems"][0]["stem"],
                       args.results, args.states)
        surface = fermi_surface(L, Ne, band_run.t, band_run.tp)
        at = {round(float(v), 6): m for v, m in zip(x, maps)}
        for c, value in enumerate(columns):
            ax = fig.add_subplot(gs[r, c])
            ax.set_xticks([]), ax.set_yticks([])
            for side in ax.spines.values():
                side.set(color="#d8d7d3", linewidth=0.6)
            # every cell, drawn or empty, so the colourbar spans the grid rather than
            # the few axes that happen to carry a map
            cells.append(ax)
            m = at.get(value)
            if m is None:
                ax.set_facecolor(SURFACE)
                missing += 1
            else:
                im = ax.imshow(m.T, origin="lower", cmap=SEQ, vmin=0.0, vmax=vmax,
                               interpolation="nearest")
                if args.nk_fermi and surface is not None:
                    fine, band, level = surface
                    # the line crosses from the filled side of the map to the empty one,
                    # i.e. from the dark end of the colour scale to the pale end, so one
                    # colour cannot be seen along its whole length.  Ink stroked with the
                    # surface colour reads against both
                    cs = ax.contour(fine, fine, band.T, levels=[level], colors=[INK],
                                    linewidths=0.8)
                    plt.setp(cs.collections if hasattr(cs, "collections") else [cs],
                             path_effects=[pe.withStroke(linewidth=2.0, foreground=SURFACE)])
                    ax.set_xlim(-0.5, L - 0.5), ax.set_ylim(-0.5, L - 0.5)
            if r == len(rows) - 1:
                ax.set_xlabel(f"{value:g}", fontsize=8, color=INK_MUTED, labelpad=4)
            if c == 0:
                ax.set_ylabel(f"$L={L}$, $N_e={Ne}$\n{MODES[mode][2]}", fontsize=8.5,
                              color=INK, rotation=0, ha="right", va="center", labelpad=10)
    cb = style_colorbar(fig.colorbar(im, ax=cells, fraction=0.03, pad=0.01, shrink=0.75))
    cb.set_label(r"$n_\sigma(\mathbf{k}) = \langle n_{\mathbf{k}\uparrow}\rangle$",
                 color=INK_MUTED, fontsize=10)
    drawn = [m for m in modes if any(m == r[1] for r in rows)]
    fig.supxlabel(" resp. ".join(MODES[m][1] for m in drawn)
                  + ("  --  each row's own coupling" if len(drawn) > 1 else ""),
                  fontsize=10, color=INK)
    fig.suptitle(
        "momentum distribution   |   "
        r"$n_\sigma(\mathbf{k}) = \sum_R e^{i\mathbf{k}\cdot R}\,"
        r"\frac{1}{N}\sum_r \langle c^\dagger_{r+R\uparrow} c_{r\uparrow}\rangle$, "
        r"the one-body slot of the pair file"
        r"   |   $\Gamma$ at each cell's centre, "
        r"$k_x$ across and $k_y$ up, both over $[-\pi, \pi)$"
        + (r"   |   line = the free Fermi surface at that $(L, N_e)$" if args.nk_fermi
           else "")
        + ("   |   colour scale 0 to 1, the range one spin's occupation can take"
           if args.nk_scale == "full" else
           f"   |   colour scale 0 to {vmax:.3g}, the page's own maximum")
        + f"   |   $\\sum_k n_\\sigma(k) = N_e/2$ to {off:.1e} at worst"
        + exact_note(args)
        + ("" if not missing else
           f"   |   {missing} point(s) left out (empty): a `cheap` pair run measures "
           "the axes and the diagonal only, and n(k) needs every displacement -- "
           "re-measure with --measure_only pair --no-pair_cheap"),
        fontsize=8.5, color=INK_MUTED, y=1.0 + 2.0 / fig.get_figheight() / 10)
    return fig


#: the pages `stiffness.py` can draw, by its own --figures name, with `summary` in
#: front for the composite below.  Repeated here rather than imported, because that
#: module sits beside the runs and not beside the plotting scripts: a copy of this file
#: in a tree without it must still parse its own arguments.
STIFFNESS_FIGURES = ("summary", "stiffness", "current", "energy", "current_full", "fit")


def _solid(line):
    """True for a line that is actually drawn as a line, not as bare markers"""
    return line.get_linestyle() not in ("None", "none", " ", "")


def _hollow(line):
    """True for the open-marker series: `current_full_panel` draws J_HF + R with the
    surface colour as the marker face, which is what tells the two estimators apart."""
    return to_rgba(line.get_markerfacecolor()) == to_rgba(SURFACE)


def integrated_current(f_J, grid):
    """[E(theta) - E(0)] that a current fit asserts, evaluated on theta/pi = `grid`.

    ``stiffness.fit_current`` fits dE/dtheta = sum_i c_i x^{p_i} with x = pi*theta and
    powers (0, 1) or (0, 1, 3), so the energy it asserts is the term-by-term integral

        E(theta) - E(0) = sum_i c_i x^{p_i + 1} / (p_i + 1)

    with no constant of integration: the curve passes through zero at theta = 0 by
    construction, which is where the energy points are referenced to as well.

    The *stiffness* is the x^1 coefficient alone -- i.e. the quadratic piece of this
    curve, rho_s = c_1, since `stiffness()` divides d2E by N and multiplies by L^2.
    The other two terms are drawn with it rather than dropped: the cubic is the
    quartic energy correction the fit carries, and the constant is the j0 bias the
    fit reports as a check, so a curve without them would not be the fit that
    produced the quoted number."""
    x = np.pi * np.asarray(grid, dtype=float)
    return sum(c * x ** (power + 1) / (power + 1)
               for c, power in zip(f_J["coef"], f_J["powers"]))


def measured_row(mod, found, ax_e, ax_j, tag=""):
    """the top row of the stiffness sheet for one lattice: E(theta) and dE/dtheta at
    each twist, one colour per run.  `tag` heads both titles, so a sheet with one
    such row per lattice says which lattice each row is."""
    # one colour per run for the whole sheet.  `page_colours` rather than `run_colours`:
    # every run of a single-coupling sweep is one family, which run_colours would draw
    # in one hue -- see its own note
    colours = mod.page_colours(found)
    pairs = [(c, row) for c, row in zip(colours, found) if row[12] is not None]
    have, have_colours = [r for _, r in pairs], [c for c, _ in pairs]

    # energy_panel draws its own fit -- a weighted fit to these energy points, whose
    # curvature is the energy route to rho_s.  It is taken off again here: at this
    # sampling it is not a measurement (its error is 60-470x the current route's on
    # these runs, and it comes out negative on two of them), so drawing it beside the
    # curve that does carry the number invites reading two estimates where there is
    # one.  The points stay, and the solid curve below is laid over them, which leaves
    # the panel saying what it can say -- do the energies sit on the parabola the
    # current slope claims?  `--stiffness_figure energy` still draws the energy fit,
    # with the table that quotes its error.
    before = set(ax_e.lines)
    mod.energy_panel(ax_e, found, colours)
    # collected first: removing from ax.lines while iterating it skips entries.  The
    # fit curves only -- markers carry linestyle 'None', and the two axis rules
    # energy_panel adds have two points where a fit is drawn on a 200-point grid
    for line in [ln for ln in ax_e.lines
                 if ln not in before and _solid(ln) and len(ln.get_xdata()) > 2]:
        line.remove()
    implied = 0
    for k, row in enumerate(found):
        full = row[12]
        f_J = full["fit"] if full is not None else row[8]
        if f_J is None:
            continue
        theta = row[2]
        grid = np.linspace(theta.min(), theta.max(), 200)
        ax_e.plot(grid, integrated_current(f_J, grid) / mod.per_site(row),
                  color=colours[k], lw=1.6, alpha=0.9, zorder=3)
        implied += 1
    ax_e.set_title(tag + r"$E(\theta) - E(0)$ per site;  curve: the "
                   + (r"$J_{\mathrm{HF}} + R$" if have else r"$J_{\mathrm{HF}}$")
                   + r" fit integrated",
                   fontsize=9.5, color=INK, pad=6)

    if ax_j is None:          # the energy panel alone
        return colours
    if have:
        mod.current_full_panel(ax_j, have, have_colours)
        # join each series: the twists are sorted in theta, so a line through them is
        # the eye's guide along one run and nothing is implied between the points that
        # the markers do not already say.  Solid under the filled markers and dashed
        # under the open ones, so the two estimators stay apart where they cross -- the
        # marker face alone is hard to follow once six runs overlap
        for line in ax_j.lines:
            if _solid(line) or line.get_marker() in ("", "None", None):
                continue
            line.set(ls=(0, (4, 2)) if _hollow(line) else "-", lw=1.0, alpha=0.7)
        ax_j.set_title(tag + r"$\mathrm{d}E/\mathrm{d}\theta$ at each twist:  "
                       r"filled/solid $J_{\mathrm{HF}}$,  "
                       r"open/dashed $J_{\mathrm{HF}} + R$",
                       fontsize=9.5, color=INK, pad=6)
    else:
        # a run measured with `current` but not `current_full` has the
        # Hellmann-Feynman series alone; drawn with its fit, and said so
        with_j = [(c, row) for c, row in zip(colours, found) if row[8] is not None]
        if with_j:
            mod.current_panel(ax_j, [r for _, r in with_j], [c for c, _ in with_j])
            for line in ax_j.lines:
                if not _solid(line) and line.get_marker() not in ("", "None", None):
                    line.set(ls="-", lw=1.0, alpha=0.7)   # one series: all filled
        ax_j.set_title(tag + r"$\langle \mathrm{d}H/\mathrm{d}\theta \rangle$ alone: no "
                       r"`current_full` file, so no $R$ to check it against",
                       fontsize=9.5, color=INK, pad=6)
    return colours


def _flux_size(manifest):
    """the lattice of a twisted run as its name says it: 8 for 8 x 8, '8x10' for 8 x 10"""
    if manifest.get("Lx") is not None and manifest.get("Ly") is not None:
        Lx, Ly = int(manifest["Lx"]), int(manifest["Ly"])
        return Lx if Lx == Ly else f"{Lx}x{Ly}"
    return int(manifest["L"])


def _lattice_order(item):
    """sort key of a `flux_groups` item: by site count, so 8 x 8 comes before 8 x 10 and
    12 x 12, whatever mix of square (int) and rectangle ('8x10') sizes is present"""
    (size, ne), _ = item
    sides = [int(v) for v in str(size).split("x")]
    return (sides[0] * sides[-1], str(size), ne)


def lattice_tag(found):
    """"$L = 8$, $N_e = 50$:  " for the first run of `found` ("$L = 8x10$" on a rectangle)"""
    man = found[0][1]
    return rf"$L = {_flux_size(man)}$, $N_e = {int(man['Ne'])}$:   "


def split_current_row(mod, lattices, axes):
    """J_HF and J_HF + R on separate axes, two per lattice: [J_HF, full] for the first
    lattice, then for the next.  The combined panel above overlays them, which hides
    the full series where the two agree and makes the Hellmann-Feynman one hard to
    read where they do not; apart, each is plain.  The two axes of one lattice share
    their y range, so a gap between them is a real gap and not a rescale."""
    for i, found in enumerate(lattices):
        ax_h, ax_f = axes[2 * i], axes[2 * i + 1]
        colours = mod.page_colours(found)
        tag = lattice_tag(found)
        for ax, key, name in ((ax_h, "J_hf", r"$J_{\mathrm{HF}}$"),
                              (ax_f, "J", r"$J_{\mathrm{HF}} + R$")):
            for k, row in enumerate(found):
                full = row[12]
                if full is None:
                    continue
                N = mod.per_site(row)
                ax.errorbar(full["theta"], full[key] / N, yerr=full[key + "_err"] / N,
                            color=colours[k], marker=MARKERS[k % len(MARKERS)], ms=5,
                            capsize=2.5, lw=1.0, alpha=0.85,
                            mfc=colours[k] if key == "J_hf" else SURFACE,
                            label=mod.label_of(row[1]))
                if hasattr(mod, "mark_excluded"):     # the --trim cut, crossed out
                    mod.mark_excluded(ax, full["theta"], full[key] / N, full["fit"])
            ax.axhline(0.0, color=GRID, lw=1.0)
            ax.axvline(0.0, color=GRID, lw=1.0)
            ax.set_xlabel(rf"$\theta_{mod.theta_symbol(found)}/\pi$")
            ax.set_title(tag + name, fontsize=9.5, color=INK, pad=6)
            style(ax)
        lo = min(ax_h.get_ylim()[0], ax_f.get_ylim()[0])
        hi = max(ax_h.get_ylim()[1], ax_f.get_ylim()[1])
        ax_h.set_ylim(lo, hi)
        ax_f.set_ylim(lo, hi)
        ax_h.set_ylabel(rf"$\mathrm{{d}}E/\mathrm{{d}}\theta_{mod.theta_symbol(found)} \,/\, N$   $[t]$")
        legend(ax_h, fontsize=6.5)


def derivative_of_current(f_J, grid):
    """d2E/dtheta2 that a current fit asserts, on theta/pi = `grid`: the fit
    dE/dtheta = sum_i c_i x^{p_i} (x = pi theta) differentiated term by term,
    sum_i p_i c_i x^{p_i - 1}.  At theta = 0 it is the fitted slope -- the d2E the
    quoted rho_s is made from -- and away from it the cubic term bends it."""
    x = np.pi * np.asarray(grid, dtype=float)
    return sum(power * c * x ** (power - 1)
               for c, power in zip(f_J["coef"], f_J["powers"]) if power > 0)


def has_reweight(lattices):
    """True where some run of some lattice has a `reweight` measurement"""
    return any(row[1].get("_reweight") is not None for found in lattices for row in found)


def reweight_row(mod, lattices, axes):
    """E(theta) - E(0) per site on the theta = 0 member's own samples, reweighted to each
    twist (`observables_twist.calculate_reweight`, the `reweight` group), one panel per
    lattice, with the J_HF + R fit integrated as in the row above.

    The row above measures each twist on its own batch, so a difference carries two
    batches' noise; here one batch serves every twist and its noise cancels in the
    difference.  A point whose effective sample fraction is below 0.5 is drawn open:
    there the reweighting is not to be trusted.  A lattice without the measurement says
    so in its panel."""
    for ax, found in zip(axes, lattices):
        colours = mod.page_colours(found)
        tag = lattice_tag(found)
        drawn = 0
        for k, row in enumerate(found):
            rw = row[1].get("_reweight")
            if rw is None:
                continue
            N = mod.per_site(row)
            marker = MARKERS[k % len(MARKERS)]
            ok = rw["ess"] >= 0.5
            ax.errorbar(rw["theta"], rw["dE"] / N, yerr=rw["dE_err"] / N, color=colours[k],
                        marker=marker, ms=5, capsize=2.5, lw=0, elinewidth=1.0,
                        label=mod.label_of(row[1]))
            if (~ok).any():
                ax.plot(rw["theta"][~ok], rw["dE"][~ok] / N, ls="none", marker=marker,
                        ms=5, mfc=SURFACE, mec=colours[k], zorder=5)
            f = row[12]["fit"] if row[12] is not None else row[8]
            if f is not None:
                theta = row[12]["theta"] if row[12] is not None else row[9]
                grid = np.linspace(np.min(theta), np.max(theta), 200)
                ax.plot(grid, integrated_current(f, grid) / N, color=colours[k], lw=1.6,
                        alpha=0.9, zorder=3)
            drawn += 1
        if not drawn:
            ax.text(0.5, 0.5, "no `reweight` measurement on this lattice",
                    transform=ax.transAxes, ha="center", va="center", fontsize=9,
                    color=INK_MUTED)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(tag.rstrip(": "), fontsize=9.5, color=INK, pad=6)
            continue
        ax.axhline(0.0, color=GRID, lw=1.0)
        ax.axvline(0.0, color=GRID, lw=1.0)
        ax.set_xlabel(rf"$\theta_{mod.theta_symbol(found)}/\pi$")
        ax.set_ylabel(r"$[E(\theta) - E(0)]\,/\,N$   $[t]$")
        ax.set_title(tag + r"$E(\theta) - E(0)$ per site, reweighted from the $\theta = 0$ "
                     r"samples", fontsize=9.5, color=INK, pad=6)
        legend(ax, fontsize=6.5)
        style(ax)


def has_curvature(lattices):
    """True where some run of some lattice has a `curvature` measurement"""
    return any(row[1].get("_curvature") is not None for found in lattices for row in found)


def curvature_row(mod, lattices, axes):
    """d2E/dtheta2 per site at each twist, one panel per lattice: the one-batch
    curvature (`observables_twist.calculate_curvature`, the opt-in `curvature` group),
    beside the current fit's own d2E.

    The marker convention is the dE/dtheta row's: filled is the Hellmann-Feynman part
    (d<J_HF>/dtheta), open the full derivative of the variational energy.  The solid
    curve is the J_HF + R fit of the row above, differentiated -- the slope the quoted
    rho_s is read from, at theta = 0 -- so a point on its curve says the two routes
    agree, and the one-batch number needs no fit across twists at all.  A lattice with
    no curvature file says so in its panel."""
    for ax, found in zip(axes, lattices):
        colours = mod.page_colours(found)
        tag = lattice_tag(found)
        drawn = 0
        for k, row in enumerate(found):
            cv = row[1].get("_curvature")
            N = mod.per_site(row)
            if cv is not None:
                marker = MARKERS[k % len(MARKERS)]
                ax.errorbar(cv["theta"], cv["hf"] / N, yerr=cv["hf_err"] / N,
                            color=colours[k], marker=marker, ms=5, capsize=2.5, lw=1.0,
                            alpha=0.85, label=mod.label_of(row[1]))
                ax.errorbar(cv["theta"], cv["d2E"] / N, yerr=cv["d2E_err"] / N,
                            color=colours[k], marker=marker, ms=5, capsize=2.5, lw=1.0,
                            ls=(0, (4, 2)), alpha=0.85, mfc=SURFACE)
                drawn += 1
            f = row[12]["fit"] if row[12] is not None else row[8]
            if cv is not None and f is not None:
                theta = row[12]["theta"] if row[12] is not None else row[9]
                grid = mod.fit_grid(theta, f) if hasattr(mod, "fit_grid") else \
                    np.linspace(np.min(theta), np.max(theta), 200)
                ax.plot(grid, derivative_of_current(f, grid) / N, color=colours[k],
                        lw=1.6, alpha=0.9, zorder=3)
        if not drawn:
            ax.text(0.5, 0.5, "no `curvature` measurement on this lattice",
                    transform=ax.transAxes, ha="center", va="center", fontsize=9,
                    color=INK_MUTED)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(tag.rstrip(": "), fontsize=9.5, color=INK, pad=6)
            continue
        ax.axhline(0.0, color=GRID, lw=1.0)
        ax.axvline(0.0, color=GRID, lw=1.0)
        ax.set_xlabel(rf"$\theta_{mod.theta_symbol(found)}/\pi$")
        ax.set_ylabel(rf"$\mathrm{{d}}^2E/\mathrm{{d}}\theta_{mod.theta_symbol(found)}^2"
                      r" \,/\, N$   $[t]$")
        ax.set_title(tag + r"$\mathrm{d}^2E/\mathrm{d}\theta^2$, one batch per twist",
                     fontsize=9.5, color=INK, pad=6)
        legend(ax, fontsize=6.5)
        style(ax)


def stiffness_summary_page(mod, found, extra=()):
    """the stiffness story on one sheet: what was measured, then what it means.

    The reading order is the argument, and it is why this is one page and not four:

      E(theta)      the energy the twist costs.  The definition, drawn as measured
      dE/dtheta     its derivative by both estimators -- J_HF filled, J_HF + R open --
                    so that the Hellmann-Feynman error is a visible gap between two
                    series rather than a number folded into a fit
      d2E/dtheta2   only where a run measured the `curvature` group: the second
                    derivative from one batch per twist, against the current fit's
                    own slope -- a route to rho_s with no fit across twists
      rho_s         the curvature of the second, per site and in L^2 units
      m*/m          the band mass that curvature implies (one lattice only; with
                    several the bottom row is rho_s per lattice instead)

    The top row is data and the bottom row is inference, so a reader who distrusts the
    bottom can check it against the top on the same sheet.  Every panel is
    `stiffness.py`'s own, so a point here is the point that module's standalone page
    shows; this only puts the four together and colours the runs once for all of them,
    which the separate pages cannot do.
    """
    # one row of measured E(theta) and dE/dtheta per lattice: the --stiffness_run
    # lattice first, then each `extra` one (L = 12 beside L = 8), and the inference
    # row last.  With one lattice that row is rho_s and m*/m; with more it is rho_s
    # alone, one panel per lattice under its own columns
    # then one row with J_HF and J_HF + R on separate axes, per lattice side by side,
    # so each estimator can be read without the other on top of it
    lattices = [found] + list(extra)
    nlat = len(lattices)
    # three rows: E(theta) of every lattice side by side, then J_HF and J_HF + R on
    # separate axes per lattice, then the inference.  The combined dE/dtheta panel the
    # middle row replaces overlaid the two estimators; apart they read plainly
    # two optional rows, each only where some run measured its group (2026-12-21):
    # E(theta) - E(0) reweighted from the theta = 0 samples (`reweight`) second, under the
    # independently measured E(theta) it is the low-noise version of, and d2E/dtheta2
    # (`curvature`) between the currents and the inference.  Without either the page is
    # the three rows it was
    rw = has_reweight(lattices)
    curv = has_curvature(lattices)
    nrow = 3 + rw + curv
    last = nrow - 1
    fig = plt.figure(figsize=(13.4, 4.7 * nrow), layout="constrained", facecolor=SURFACE)
    grid = fig.add_gridspec(nrow, 2 * nlat)
    r = 0
    for i, found_x in enumerate(lattices):
        measured_row(mod, found_x, fig.add_subplot(grid[r, 2 * i:2 * i + 2]), None,
                     lattice_tag(found_x) if extra else "")
    r += 1
    if rw:
        reweight_row(mod, lattices,
                     [fig.add_subplot(grid[r, 2 * i:2 * i + 2]) for i in range(nlat)])
        r += 1
    split_current_row(mod, lattices, [fig.add_subplot(grid[r, j]) for j in range(2 * nlat)])
    r += 1
    if curv:
        curvature_row(mod, lattices,
                      [fig.add_subplot(grid[r, 2 * i:2 * i + 2]) for i in range(nlat)])
    rho_title = (r"the superfluid stiffness $\rho_s = L^2 (\mathrm{d}^2E/"
                 r"\mathrm{d}\theta^2)/N$")
    if extra:
        # one rho_s panel per lattice, under that lattice's own columns, on one y
        # range so the two sizes read against each other (m*/m dropped here on
        # request, 2026-12-18; the standalone stiffness page still draws it)
        rho_axes = [fig.add_subplot(grid[last, 2 * i:2 * i + 2]) for i in range(nlat)]
        for ax, found_x in zip(rho_axes, lattices):
            x, xlabel = mod.swept_axis(found_x)
            mod.stiffness_panel(ax, found_x, x, xlabel)
            ax.set_title(lattice_tag(found_x) + rho_title, fontsize=9.5, color=INK, pad=6)
        lo = min(ax.get_ylim()[0] for ax in rho_axes)
        hi = max(ax.get_ylim()[1] for ax in rho_axes)
        xlo = min(ax.get_xlim()[0] for ax in rho_axes)
        xhi = max(ax.get_xlim()[1] for ax in rho_axes)
        for ax in rho_axes:
            ax.set_ylim(lo, hi)
            ax.set_xlim(xlo, xhi)
    else:
        ax_rho = fig.add_subplot(grid[last, :nlat])
        ax_m = fig.add_subplot(grid[last, nlat:])
        x, xlabel = mod.swept_axis(found)
        mod.stiffness_panel(ax_rho, found, x, xlabel)
        ax_rho.set_title(rho_title, fontsize=9.5, color=INK, pad=6)
        mod.stiffness_panel(ax_m, found, x, xlabel, key="m_star", err_key="m_star_err",
                            reference=None, ylabel=r"$m^*/m$")
        ax_m.axhline(1.0, color=REF_C, lw=1.4, ls="--")
        ax_m.set_title(r"the band mass it implies, $m^*/m = \rho_s^{\,0}/\rho_s$   "
                       r"(dashed: the free band)", fontsize=9.5, color=INK, pad=6)

    top = (r"top: $E(\theta)$" + ("" if not extra else ", one panel per lattice")
           + r"; middle: $J_{\mathrm{HF}}$ and $J_{\mathrm{HF}} + R$ apart")
    bottom = ("bottom row" if not extra else r"bottom row: $\rho_s$ per lattice")
    fig.suptitle(
        r"superfluid stiffness from a small charge flux:  "
        r"$E(\theta) = E_0 + \frac{1}{2}\,(\mathrm{d}^2E/\mathrm{d}\theta^2)\,"
        r"\theta^2$,   $\rho_s = L^2 (\mathrm{d}^2E/\mathrm{d}\theta^2)/N$"
        + ("" if extra else r",   $m^*/m = \rho_s^{\,0}/\rho_s$")
        + "\n"
        + top + ": what was measured, at each twist -- the solid curve on the left is "
        "the full-current fit integrated, not a second fit.\n" + bottom + ": what that "
        "curvature means, across the sweep -- filled is the full derivative, open "
        "Hellmann-Feynman alone"
        + (("\n" + r"second row: $E(\theta) - E(0)$ on the $\theta = 0$ member's own "
            r"samples, reweighted by $|\psi_\theta/\psi_0|^2$ (the `reweight` group): one "
            r"batch for every twist, so its noise cancels in the differences; open markers: "
            r"effective sample fraction $< 0.5$") if rw else "")
        + (("\n" + r"$\mathrm{d}^2E/\mathrm{d}\theta^2$ row: measured on one batch "
            r"per twist (the `curvature` group) -- filled its Hellmann-Feynman part, open "
            r"the full derivative; the curve is the $J_{\mathrm{HF}} + R$ fit "
            r"differentiated, whose value at $\theta = 0$ is the quoted $\rho_s$")
           if curv else "")
        + (("\n" + r"$\rho_s$ panel, where measured: "
            + (r"diamonds: $E(\theta) - E(0)$ reweighted, fitted "
               r"$b\theta + \frac{1}{2}\,(\mathrm{d}^2E/\mathrm{d}\theta^2)\,\theta^2 + q\theta^4$ "
               r"(error bar: the upper "
               r"bound for twists correlated through the one batch)" if rw else "")
            + (";\n" if rw and curv else "")
            + (r"down triangles: the one-batch full $\mathrm{d}^2E/\mathrm{d}\theta^2$ at "
               r"$\theta = 0$, no fit" if curv else "")
            + r" (both moved sideways by $\pm 0.12$ so they do not hide the current-fit points)")
           if rw or curv else "")
        + _trim_note(found, *extra),
        fontsize=8.5, color=INK_MUTED)
    return fig


def _trim_note(*lattices):
    """the subtitle line for the stiffness.py --trim cut, empty where no run was cut"""
    cut = []
    for found in lattices:
        for row in found:
            f = row[12]["fit"] if row[12] is not None else row[8]
            if f is not None and f.get("cut") is not None:
                cut.append(f["cut"])
    if not cut:
        return ""
    return ("\n" + r"$\times$: a twist left out of the current fits -- where "
            r"$\mathrm{d}E/\mathrm{d}\theta$ curves (cubic term $> 2\sigma$ on the full "
            rf"window) the twists at the largest $|\theta|$ are dropped ({len(cut)} "
            "run(s) and axes)")


def stiffness_page(args):
    """the superfluid stiffness of the twisted runs beside this sweep, or None.

    Phi says the state has pair correlations at long range; this says whether they
    carry a *response* -- E(theta) curving under a charge twist is what a condensate
    does and a set of correlated pairs that cannot flow does not.  The two belong in
    one file for that reason: they are the order parameter and the thing it is
    supposed to imply, measured on the same lattice and the same couplings.

    It is `stiffness.py`'s own figure, built through that module's `collect` and drawn
    by its own function, so a point here is the point its standalone PNG shows and
    there is one implementation of the fit.  The twists are a *separate* set of runs
    (`fNQS_flux_*`) from the sweep this figure is otherwise about, so they need not
    cover the same couplings, and where they do not the page simply has fewer points
    than the Phi page -- it is not a gap in the sweep.

    None, with a printed reason, when the module is not on this copy's path or no
    twisted run matches: the stiffness lives beside the runs, and a copy of this script
    in a tree without it must still draw every other page."""
    got = stiffness_data(args, "stiffness page")
    if got is None:
        return None
    stiffness, found = got
    if args.stiffness_figure == "summary":
        # every other lattice with twisted runs gets its own measured row under the
        # first one's; read one lattice at a time, as the highlights page does
        first = (_flux_size(found[0][1]), int(found[0][1]["Ne"]))
        extra = []
        for key, pattern in sorted(flux_groups(args.states, args.geometry).items(), key=_lattice_order):
            if key == first:
                continue
            got_x = stiffness_data(args, f"stiffness page, $L={key[0]}$", run=pattern)
            if got_x is not None:
                extra.append(got_x[1])
        return stiffness_summary_page(stiffness, found, extra)
    return stiffness.FIGURES[args.stiffness_figure][0](found)


def highlights_page(data, dopings, modes, args, colour_of, marker_of, runs=None):
    """the three numbers the sweep is for, on one sheet: pairing, stiffness, mass.

    Every other page of this file is one quantity examined; this is the argument the
    file makes, with nothing on it that is not the argument.  Left to right:

      Phi (s)            the pair order parameter, both lattices: extended s (filled,
                         solid) and on-site s (open, dashed) where measured.  The s channel and
                         not d: on these attractive-U runs it is the one that orders,
                         and a figure that led with d would be leading with the
                         control (see the ROWS note and the Phi page)
      rho_s              the superfluid stiffness: whether those pairs carry a current
      m*/m               the band mass the same curvature implies
      Delta              the pairing gap (U sweeps only): the BCS fit to n(k) with a
                         quasiparticle weight Z (filled, solid) and with Z = 1 (open,
                         dashed), the on-site plateau |U| sqrt(P_0) where measured, and
                         the T = 0 mean-field gap (thin grey) -- gap_estimates.py

    Read together they are one statement -- the pairs appear, and as they do the
    superfluid response is spent and the carriers get heavy -- which no one of the
    three panels makes on its own.

    The colours and markers are the Phi page's, so a lattice is the same lattice here
    as there.  The stiffness panels carry the FULL derivative alone (J_HF + R): the
    Hellmann-Feynman series is the check on it and lives on the stiffness page, and a
    summary that drew both would be asking the reader to adjudicate rather than to
    read.  They also cover whatever was twisted, which is fewer couplings and may be
    fewer lattices than the Phi panel -- the title says which, because two panels of
    different coverage side by side otherwise read as one sweep.
    """
    # `runs` is pick_runs' {lattice: {mode: run}}; the twisted runs are read further
    # down, one lattice at a time (see `flux_groups`)
    gap_keys = [k for k in dopings if runs is not None and "U" in modes
                and gap_rows(runs, k, args) is not None]
    # the last panel needs a lattice whose U sweep and twists share couplings, which is
    # stricter than either the gap panel or the stiffness panels on their own
    scales = two_scales_rows(dopings, modes, args, runs, "two-scales panel")
    n_panels = 3 + bool(gap_keys) + bool(scales)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.9 * n_panels, 4.6),
                             layout="constrained", facecolor=SURFACE)
    ax_phi, ax_rho, ax_m = axes[:3]
    spare = list(axes[3:])
    ax_gap = spare.pop(0) if gap_keys else None
    ax_T = spare.pop(0) if scales else None

    # --- the pairing, every lattice: extended s (filled, solid) and, where measured,
    # on-site s (open, dashed) on one axis -- the two s-wave channels side by side ---
    drawn_phi, drew_os = [], False
    for key in dopings:
        for mode in modes:
            if (key, mode) not in data:
                continue
            L, Ne = key
            x, value, error, base, seen, _ = data[key, mode]
            ax_phi.errorbar(x, value["s"], yerr=error["s"], color=colour_of[key],
                            lw=1.7, marker=marker_of[key], ms=6.0, mew=1.3,
                            capsize=3, elinewidth=1.1,
                            label=rf"$L={L}$, $N_e={Ne}$  "
                                  rf"($\delta={1.0 - Ne / L ** 2:.3f}$)")
            if "os" in value and np.isfinite(value["os"]).any():
                ax_phi.errorbar(x, value["os"], yerr=error["os"], color=colour_of[key],
                                lw=1.3, ls=(0, (4, 2)), marker=marker_of[key], ms=6.0,
                                mfc=SURFACE, mec=colour_of[key], mew=1.3,
                                capsize=3, elinewidth=1.1)
                drew_os = True
            drawn_phi.append(key)
    ax_phi.axhline(0.0, color=GRID, lw=1.2)
    ax_phi.set_ylim(bottom=0.0)
    ax_phi.set_ylabel(AT[args.at][0])
    if drew_os:
        # style key in ink, after the lattice entries: colour = lattice, fill = channel
        ax_phi.errorbar([], [], color=INK, lw=1.7, marker="D", ms=6.0, mew=1.3,
                        label=r"extended $s$")
        ax_phi.errorbar([], [], color=INK, lw=1.3, ls=(0, (4, 2)), marker="D", ms=6.0,
                        mfc=SURFACE, mec=INK, mew=1.3,
                        label=r"on-site $s$, $|\langle c_\downarrow c_\uparrow\rangle|$")
    ax_phi.set_title(r"pair order parameter, " + (r"on-site and extended $s$" if drew_os
                                                   else r"extended $s$"),
                     fontsize=9.5, color=INK, pad=6)
    # on-site s climbs out of the top left; the space under it on the right stays free
    legend(ax_phi, loc="center right" if drew_os else "upper left", ncol=1, fontsize=8)

    # --- the stiffness and the mass, from the twisted runs -----------------------
    # one collect per lattice, not one for all of them: see `flux_groups`
    by_lattice, free = {}, {}
    for key, pattern in sorted(flux_groups(args.states, args.geometry).items(), key=_lattice_order):
        got = stiffness_data(args, f"highlights page, $L={key[0]}$", run=pattern)
        if got is None:
            continue
        mod, found = got
        # |U| of each run's OWN Hamiltonian, as the Phi panel beside it is drawn against.
        # Not stiffness.swept_axis: with a single run nothing varies and it numbers the
        # runs 0, 1, ... instead -- which put the one L = 12 run (U = -2) at |U| = 0
        pts = []
        for row in found:
            values = mod.rho_of(row, True)        # the full derivative: J_HF + R
            if values is None:
                continue
            pts.append((abs(float(row[1].get("system", {}).get("U", np.nan))), values,
                        mod.axis_of(row[1])))
            free.setdefault(key, []).append(values["free"])
        # a lattice twisted at one coupling only is drawn too, as a lone marker at its
        # own |U| (it was left off for a while: it had been misplaced at |U| = 0)
        if pts:
            by_lattice[key] = sorted(pts, key=lambda q: (q[2], q[0]))

    if by_lattice:
        for key, pts in sorted(by_lattice.items(), key=_lattice_order):
            # one line per twist axis: a rectangle (8x10) is read along x AND y, and
            # joining the two into one line zigzagged between them at each |U|.  A lattice
            # twisted along x only is drawn as before, without an axis in its label
            axes = sorted({q[2] for q in pts})
            for axis in axes:
                on = [q for q in pts if q[2] == axis]
                xs = np.array([q[0] for q in on])
                tag = rf", $\theta_{'xy'[axis]}$" if len(axes) > 1 else ""
                for ax, name, err_name in ((ax_rho, "rho_s", "rho_s_err"),
                                           (ax_m, "m_star", "m_star_err")):
                    ax.errorbar(xs, [q[1][name] for q in on],
                                yerr=[q[1][err_name] for q in on],
                                color=colour_of.get(key, INK), lw=1.7,
                                ls="-" if axis == 0 else "-.",
                                marker=marker_of.get(key, MARKERS[0]), ms=6.0, mew=1.3,
                                mfc=None if axis == 0 else SURFACE,
                                capsize=3, elinewidth=1.1,
                                label=rf"$L={key[0]}$, $N_e={key[1]}${tag}")
        # no U = 0 band line on rho_s (removed 2026-12-15 on request): the free-band value
        # is still what m*/m is formed against, and the stiffness page draws it
        ax_m.axhline(1.0, color=REF_C, lw=1.4, ls="--", label="the free band")
        legend(ax_rho, loc="upper right", ncol=1, fontsize=8)
        legend(ax_m, loc="upper left", ncol=1, fontsize=8)
    else:
        for ax in (ax_rho, ax_m):
            ax.text(0.5, 0.5, "no twisted run measured yet", ha="center", va="center",
                    transform=ax.transAxes, fontsize=10, color=INK_MUTED)

    ax_rho.set_ylim(bottom=0.0)
    ax_rho.set_ylabel(r"$\rho_s$   $[t]$")
    ax_rho.set_title(r"superfluid stiffness $\rho_s = L^2(\mathrm{d}^2E/"
                     r"\mathrm{d}\theta^2)/N$", fontsize=9.5, color=INK, pad=6)
    ax_m.set_ylim(bottom=0.0)
    ax_m.set_ylabel(r"$m^*/m$")
    ax_m.set_title(r"band mass, $m^*/m = \rho_s^{\,0}/\rho_s$",
                   fontsize=9.5, color=INK, pad=6)

    # --- the gap, every lattice with a U sweep ------------------------------------
    if ax_gap is not None:
        mf_drawn = False
        for key in gap_keys:
            c, mk = colour_of[key], marker_of[key]
            L, Ne = key
            R = gap_rows(runs, key, args)
            U = np.array([r["U"] for r in R])
            if not mf_drawn:
                ax_gap.plot(U, [r["mf"] for r in R], color=REF_C, lw=1.0, ls="-",
                            alpha=0.8, label=r"mean field, $T=0$")
                mf_drawn = True
            fits = [r.get("nk") for r in R]
            if any(f is not None for f in fits):
                get = lambda m, q: np.array([f[m][q] if f is not None else np.nan
                                             for f in fits])
                ax_gap.errorbar(U, get("bcs_z", "Delta"), yerr=get("bcs_z", "Delta_err"),
                                color=c, marker=mk, ms=6.0, mew=0.9, lw=1.7, capsize=3,
                                label=rf"$L={L}$: $n(k)$ fit, $Z$ free")
                ax_gap.errorbar(U, get("bcs", "Delta"), yerr=get("bcs", "Delta_err"),
                                color=c, marker=mk, ms=6.0, mfc=SURFACE, mec=c, mew=1.3,
                                lw=1.3, ls=(0, (4, 2)), capsize=3,
                                label=rf"$L={L}$: $n(k)$ fit, $Z=1$")
            on = np.array([r.get("onsite", np.nan) for r in R], dtype=float)
            if np.isfinite(on).any():
                ax_gap.errorbar(U, on, yerr=[r.get("onsite_err", np.nan) for r in R],
                                color=c, marker="*", ms=9, lw=1.0, ls=":", capsize=3,
                                label=rf"$L={L}$: $|U|\sqrt{{P_0(\infty)}}$")
        ax_gap.set_ylim(bottom=0.0)
        ax_gap.set_ylabel(r"$\Delta$   $[t]$")
        ax_gap.set_title(r"pairing gap $\Delta$", fontsize=9.5, color=INK, pad=6)
        legend(ax_gap, loc="upper left", ncol=1, fontsize=8)

    # --- and what the gap and the stiffness say together: the two temperatures -------
    # The point of the panel is that neither number alone locates T_c.  Pairs form at
    # T* = Delta/1.764 and their phase orders at T_BKT = (pi/8) rho_s, T_c is the LOWER
    # of the two, and so the rise of one panel and the fall of the next meet here.  Both
    # are T = 0 bounds -- the two-scales page carries the full caveat
    crossings = []
    if ax_T is not None:
        crossings = draw_two_scales(ax_T, scales, colour_of, marker_of)
        ax_T.set_title(r"the two scales: $T_c$ is the lower (thick line)"
                       "\n" r"$T=0$ BOUNDS, not a phase diagram",
                       fontsize=9.5, color=INK, pad=6)
        legend(ax_T, loc="lower right", ncol=1, fontsize=8)

    for ax in [a for a in (ax_phi, ax_rho, ax_m, ax_gap, ax_T) if a is not None]:
        ax.set_xlabel(MODES[modes[0]][1] if len(modes) == 1 else "coupling")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        style(ax)


    lattices = ", ".join(rf"$L={L}$" for L, _ in sorted(set(drawn_phi)))
    twisted = ("none yet" if not by_lattice else
               ";  ".join(rf"$L={key[0]}$ at " + ", ".join(f"{u:g}" for u in sorted({q[0] for q in pts}))
                          for key, pts in sorted(by_lattice.items(), key=_lattice_order)))
    if args.highlights_title is not None:
        fig.suptitle(args.highlights_title, fontsize=11, color=INK,
                     y=1.0 + 2.0 / fig.get_figheight() / 10)
        return fig
    fig.suptitle(
        "what the sweep says   |   the pairs appear, and the superfluid response they "
        "carry is spent as they do"
        + f"   |   $\\Phi$: {lattices}, every coupling"
        + f"   |   $\\rho_s$, $m^*/m$: {twisted}"
        + r"   |   stiffness from the full $\mathrm{d}E/\mathrm{d}\theta$ "
          r"($J_{\mathrm{HF}} + R$); the Hellmann-Feynman check is on the "
          "stiffness page"
        + ("" if not crossings else
           "   |   " + ";  ".join(rf"$T^*$ and $T_{{\mathrm{{BKT}}}}$ cross at "
                                  rf"$|U| \approx {u:.1f}$, $T \approx {T:.2f}\,t$ "
                                  rf"($L={L}$)" for L, u, T in crossings))
        + exact_note(args),
        fontsize=8.5, color=INK_MUTED, y=1.0 + 2.0 / fig.get_figheight() / 10)
    return fig


#: k_B T_BKT = BKT_FACTOR * rho_s at the Nelson-Kosterlitz jump.  The textbook jump is
#: k_B T = (pi/2) Upsilon with Upsilon the helicity modulus OF THE ORDER PARAMETER, and
#: the order parameter here is a PAIR: it carries charge 2e, so its phase winds at twice
#: the single-particle phase `phi` that stiffness.py's rho_s is the curvature in.
#: theta_pair = 2 phi gives Upsilon = rho_s / 4, hence pi/8 and not pi/2.  Getting this
#: factor wrong is a factor of four in every temperature on the page.
BKT_FACTOR = np.pi / 8.0


def two_scales_rows(dopings, modes, args, runs, what):
    """{(L, Ne): {U, T_pair, T_bkt, their errors}} per lattice, or {} with a reason.

    A lattice qualifies as soon as its U sweep and its twists share ONE coupling.  "U",
    "T_pair", "T_bkt" hold the shared couplings only (the ratio, the envelope and the
    crossing need both scales); "U_all", "T_pair_all" hold T* at every coupling the sweep
    has a gap for, from the lattice's smallest twisted |U| up -- T* needs no twist, so a
    lattice twisted at one point (L = 12 at |U| = 2, 2026-12-16) still draws its T* curve.

    Shared by the two-scales page and the fifth panel of the highlights page, so that
    the same pair of curves drawn twice in one figure cannot drift apart.  `what` only
    names the caller in the printed reason.
    """
    gap_keys = [k for k in dopings if runs is not None and "U" in modes
                and gap_rows(runs, k, args) is not None]
    if not gap_keys:
        print(f"no {what}: no U sweep has a gap estimate")
        return {}

    import gap_estimates as ge          # for BCS_RATIO, the 1.764

    stiff = {}
    for key, pattern in sorted(flux_groups(args.states, args.geometry).items(), key=_lattice_order):
        got = stiffness_data(args, f"{what}, $L={key[0]}$", run=pattern)
        if got is None:
            continue
        mod, found = got
        for row in found:
            values = mod.rho_of(row, True)            # the full derivative: J_HF + R
            if values is None:
                continue
            U = abs(float(row[1].get("system", {}).get("U", np.nan)))
            if np.isfinite(U):
                stiff.setdefault(key, {})[round(U, 6)] = values

    out = {}
    for key in gap_keys:
        if key not in stiff:
            continue
        rows = {round(abs(float(r["U"])), 6): r for r in gap_rows(runs, key, args)}
        shared = sorted(set(rows) & set(stiff[key]))
        if not shared:
            continue
        rho = stiff[key]
        # the gap: the n(k) fit with Z free, which is the one the highlights page leads
        # with -- a Z = 1 fit charges the whole smearing of the step to the gap
        fits = [rows[u].get("nk") for u in shared]
        gap = np.array([f["bcs_z"]["Delta"] if f is not None else np.nan for f in fits])
        e_g = np.array([f["bcs_z"]["Delta_err"] if f is not None else np.nan
                        for f in fits])
        def tpair(us):
            f_ = [rows[u].get("nk") for u in us]
            return (np.array([f["bcs_z"]["Delta"] if f is not None else np.nan
                              for f in f_]) / ge.BCS_RATIO,
                    np.array([f["bcs_z"]["Delta_err"] if f is not None else np.nan
                              for f in f_]) / ge.BCS_RATIO)
        every = [u for u in sorted(rows) if u >= shared[0]]
        t_all, e_all = tpair(every)
        out[key] = {
            "U_all": np.array(every, dtype=float), "T_pair_all": t_all,
            "T_pair_all_err": e_all,
            "U": np.array(shared, dtype=float),
            "T_pair": gap / ge.BCS_RATIO, "T_pair_err": e_g / ge.BCS_RATIO,
            "T_bkt": np.array([BKT_FACTOR * rho[u]["rho_s"] for u in shared]),
            "T_bkt_err": np.array([BKT_FACTOR * rho[u]["rho_s_err"] for u in shared]),
        }
    if not out:
        print(f"no {what}: no lattice has both a gap and a stiffness at a shared "
              "coupling (twist a coupling that the U sweep also measured)")
    return out


def draw_two_scales(ax, scales, colour_of, marker_of):
    """both temperature scales of every lattice on ONE axes; returns its crossings.

    Each crossing gets a ring and no text: the |U| of it lands on the envelope line
    wherever it is put, and both figures that call this name it in their own banner
    out of the crossings returned here.

    T* filled and solid, T_BKT open and dashed -- the Phi and gap panels' convention for
    "the second reading of the same thing" -- and the lower envelope, which is the claim
    about T_c, as a thick pale line under both.  A log axis because T* runs over nearly
    two decades across a |U| sweep while T_BKT barely moves, and on a linear one the
    envelope is a few pixels along the bottom.
    """
    crossings, span = [], []
    for key, row in sorted(scales.items()):
        L, Ne = key
        c, mk = colour_of.get(key, INK), marker_of.get(key, MARKERS[0])
        U = row["U"]
        T_pair, e_pair = row["T_pair"], row["T_pair_err"]
        T_bkt, e_bkt = row["T_bkt"], row["T_bkt_err"]

        # T* wherever the sweep has a gap (it needs no twist); T_BKT where twisted
        ax.errorbar(row.get("U_all", U), row.get("T_pair_all", T_pair),
                    yerr=row.get("T_pair_all_err", e_pair), color=c, lw=1.7, marker=mk,
                    ms=6.0, mew=1.3, capsize=3, elinewidth=1.1,
                    label=rf"$L={L}$: $T^* = \Delta/1.764$")
        ax.errorbar(U, T_bkt, yerr=e_bkt, color=c, lw=1.3, ls=(0, (4, 2)), marker=mk,
                    ms=6.0, mfc=SURFACE, mec=c, mew=1.3, capsize=3, elinewidth=1.1,
                    label=rf"$L={L}$: $T_{{\mathrm{{BKT}}}} = (\pi/8)\rho_s$")
        # what is actually superfluid is below BOTH.  Drawn as a line and not only as
        # shading: min(T*, T_BKT) is the claim about T_c, and on a log axis a fill that
        # runs off the bottom does not read as a curve
        span += [v for v in np.concatenate((row.get("T_pair_all", T_pair), T_bkt))
                 if np.isfinite(v) and v > 0]
        if U.size < 2:
            continue            # one shared point: no envelope to draw, nothing to cross
        envelope = np.minimum(T_pair, T_bkt)
        ax.plot(U, envelope, color=c, lw=3.2, alpha=0.25, zorder=1,
                solid_capstyle="round")
        ax.fill_between(U, 1e-6, envelope, color=c, alpha=0.08, lw=0, zorder=0)

        # the crossing, by linear interpolation of the difference between the two
        d = T_pair - T_bkt
        ok = np.isfinite(d)
        sign = np.where(np.sign(d[ok][:-1]) != np.sign(d[ok][1:]))[0]
        if sign.size:
            i = sign[0]
            u0, u1 = U[ok][i], U[ok][i + 1]
            d0, d1 = d[ok][i], d[ok][i + 1]
            u_x = u0 - d0 * (u1 - u0) / (d1 - d0)
            T_x = float(np.interp(u_x, U, T_bkt))
            crossings.append((L, u_x, T_x))
            ax.plot([u_x], [T_x], marker="o", ms=11, mfc="none", mec=c, mew=1.6,
                    zorder=5)

    ax.set_yscale("log")
    if span:
        # a log axis has no natural floor, and the envelope fill runs to the bottom of
        # it: set the view from the data, or the fill's own base becomes the limit
        ax.set_ylim(0.55 * min(span), 2.2 * max(span))
    ax.set_ylabel(r"$T$   $[t]$")
    return crossings


def two_scales_page(data, dopings, modes, args, colour_of, marker_of, runs=None):
    """the two temperature scales of the attractive model against |U|, and their ratio.

    A paired fermion system has two temperatures, not one, and they come from the two
    quantities this directory now measures:

      T* = Delta / 1.764       pair FORMATION.  The gap divided by the weak-coupling BCS
                               ratio.  Above it there are no pairs to condense.
      T_BKT = (pi/8) rho_s     pair COHERENCE.  The Nelson-Kosterlitz jump of the
                               measured stiffness (see BKT_FACTOR for the pi/8).  Above
                               it the pairs exist but their phase is free.

    T_c is the LOWER of the two, and which one it is, is the whole content of the
    BCS-BEC crossover: at weak coupling pairs are the bottleneck (T* < T_BKT, pairs
    condense as soon as they form), at strong coupling phase order is (T_BKT << T*, pairs
    are bound well above the temperature at which they order -- the pseudogap regime).
    The crossing of the two curves is where T_c is highest.

    BOTH curves are bounds read off T = 0 data, and the page says so on its face:

      * (pi/8) rho_s(0) is an UPPER bound on T_BKT.  The jump condition is
        T_BKT = (pi/8) rho_s(T_BKT) and rho_s(T) only falls, so the true crossing with
        the straight line sits lower.  The bound is loose at weak coupling, where thermal
        quasiparticles across a small gap deplete rho_s fast, and tight at strong
        coupling, where the pairs are hard-core bosons and rho_s(T) is flat up to T_c.
      * Delta/1.764 is a weak-coupling relation.  At large |U| the gap measures the
        BINDING energy of a pair (~|U|/2), not a mean-field transition, so T* there is a
        crossover scale rescaled from |U| and not the temperature of anything sharp.

    So the figure is the standard crossover sketch drawn with measured numbers, not a
    computed finite-T phase diagram: it locates the optimum and names the regime either
    side of it, and the quantitative T_c would need rho_s(T).

    Left panel: both scales per lattice, with the region below both shaded -- that is
    where the state is a superfluid on the strength of these two numbers alone.  Right
    panel: T_BKT/T* on a log axis, whose crossing of 1 is the same crossing read as a
    ratio and is the thing to quote as "which side of the crossover".
    """
    scales = two_scales_rows(dopings, modes, args, runs, "two-scales page")
    if not scales:
        return None

    fig, (ax_T, ax_r) = plt.subplots(1, 2, figsize=(10.4, 4.9),
                                     layout="constrained", facecolor=SURFACE)
    crossings = draw_two_scales(ax_T, scales, colour_of, marker_of)
    ax_T.set_title(r"two scales; $T_c$ is the lower (thick line, shaded: superfluid)",
                   fontsize=9.5, color=INK, pad=6)
    legend(ax_T, loc="upper left", ncol=1, fontsize=8)

    for key, row in sorted(scales.items()):
        T_pair, T_bkt = row["T_pair"], row["T_bkt"]
        ratio = T_bkt / T_pair
        ax_r.errorbar(row["U"], ratio,
                      yerr=ratio * np.hypot(row["T_bkt_err"] / T_bkt,
                                            row["T_pair_err"] / T_pair),
                      color=colour_of.get(key, INK), lw=1.7,
                      marker=marker_of.get(key, MARKERS[0]), ms=6.0, mew=1.3, capsize=3,
                      elinewidth=1.1, label=rf"$L={key[0]}$, $N_e={key[1]}$")

    ax_r.axhline(1.0, color=REF_C, lw=1.4, ls="--")
    ax_r.set_yscale("log")
    ax_r.set_ylabel(r"$T_{\mathrm{BKT}} / T^*$")
    ax_r.set_title(r"the bottleneck:  $>1$ pairing (BCS),  $<1$ phase order (BEC)",
                   fontsize=9.5, color=INK, pad=6)
    legend(ax_r, loc="upper right", ncol=1, fontsize=8)

    for ax in (ax_T, ax_r):
        ax.set_xlabel(MODES[modes[0]][1] if len(modes) == 1 else "coupling")
        ax.grid(axis="y", color=GRID, lw=0.8, which="major")
        ax.set_axisbelow(True)
        style(ax)

    where = ("" if not crossings else
             "   |   " + ";  ".join(rf"$L={L}$ crosses at $|U| \approx {u:.1f}$, "
                                    rf"$T \approx {T:.2f}\,t$"
                                    for L, u, T in crossings))
    fig.suptitle(
        r"BOTH CURVES ARE BOUNDS FROM $T=0$ DATA, not a finite-$T$ phase diagram:  "
        r"$(\pi/8)\rho_s(0)$ is an UPPER bound on $T_{\mathrm{BKT}}$ "
        r"(the jump wants $\rho_s(T_{\mathrm{BKT}})$, and $\rho_s$ only falls), "
        r"loose at weak coupling;  "
        "\n" r"and $\Delta/1.764$ is weak-coupling BCS -- at large $|U|$ the gap is the "
        r"pair BINDING energy, so $T^*$ there is a crossover scale and not a transition"
        + where + exact_note(args),
        fontsize=8.0, color=INK_MUTED, y=1.0 + 5.0 / fig.get_figheight() / 10)
    return fig


def flux_groups(states, geometry="all"):
    """{(L, Ne): fnmatch pattern} for the twisted runs under `states`, one per lattice.

    `stiffness.collect` gives every run its own colour and refuses more runs than its
    palette holds.  That is the right rule for a page of per-run curves and the wrong
    one for the highlights page, which collapses every run of a lattice into ONE series
    against |U| and so is limited by lattices, not by runs.  Asking for one lattice at a
    time keeps each call inside that rule, and lets the page pick up a lattice as soon
    as its twists are measured rather than losing every lattice when a new run appears.
    """
    groups = {}
    for path in sorted(Path(states).glob("fNQS*flux*/foundation.json")):
        try:
            manifest = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if manifest.get("mode") != "flux" or not _geometry_ok(manifest, geometry):
            continue
        groups[(_flux_size(manifest), int(manifest["Ne"]))] = None
    return {key: f"*flux_L{key[0]}_Ne{key[1]}_*" for key in groups}


#: stiffness.collect per --run pattern: the highlights page asks twice (rho_s/m* and
#: the two-scales panel) and a re-read would re-fit every twist of every run
_STIFF = {}


def stiffness_data(args, what, run=None):
    """(the stiffness module, its `found`) for the twisted runs, or None with a reason.

    Shared by the stiffness page and the highlights page so that the twisted runs are
    read and fitted once per figure and both carry the same numbers.  `what` only
    names the caller in the printed reason."""
    key = (str(args.states), str(args.results), run or args.stiffness_run)
    if key in _STIFF:
        return _STIFF[key]
    try:
        import stiffness
    except ImportError as exc:
        print(f"no {what}: stiffness.py is not importable here ({exc})")
        return None
    argv = ["--states", str(args.states), "--results", str(args.results),
            "--run", run or args.stiffness_run, "--no-png"]
    sargs = stiffness.build_args().parse_args(argv)
    try:
        found = stiffness.collect(sargs)
    except SystemExit as exc:          # collect's own "no twisted run matches"
        print(f"no {what}: {exc}")
        _STIFF[key] = None
        return None
    _STIFF[key] = (stiffness, found)
    return _STIFF[key]


def exact_note(args):
    """the line a page carries when the non-interacting point was replaced by its exact
    value: a figure must not let a computed point pass for a measured one."""
    return ("" if not getattr(args, "free_exact", False) else
            "   |   the non-interacting point is EXACT (free fermions), not measured")


def _sites(L):
    """the site count of a lattice key: L for L x L (an int), or 'LxxLy' for a rectangle"""
    sides = [int(v) for v in str(L).split("x")]
    return sides[0] * sides[-1]


def variance_page(found, dopings, modes, args, colour_of, marker_of, reference=()):
    """the converged Var(E_loc)/N of every run drawn, all of them on one axes.

    plot_curves.py draws this per run, which answers "which corner of *this* sweep is
    the network fitting worst".  The question here is the other one -- whether the two
    lattices are converged to the same standard at the same coupling -- and that needs
    them on one axes, with the colours and markers of the Phi page so a curve is the
    same run on both.  The numbers are plot_curves.py's own (`sweep_variance`), so a
    point here is the point that run's own page carries.

    Log y: the variance spans decades across a sweep.  A sweep of two parameters has no
    single axis to draw against and is left to its own map page, with a note.

    `reference`: keys of `found` drawn thin and muted, as a scale to read the others
    against (the square lattices on the rectangle summary's page).
    """
    import plot_curves
    # plot_curves' own defaults for the window, the outlier clip and the preference for
    # the measured file over the end of the training curve -- this only points it at
    # the directories this summary was given
    cargs = plot_curves.build_args().parse_args(
        ["--states", str(args.states), "--results", str(args.results)])

    fig, ax = plt.subplots(figsize=(6.4, 4.0), layout="constrained", facecolor=SURFACE)
    drawn, sources, skipped = 0, set(), []
    for key in dopings:
        for mode in modes:
            if mode not in found[key]:
                continue
            run_dir, manifest, _ = found[key][mode]
            idx = plot_curves.varying(manifest["systems"], manifest["coupling_names"])
            # the same systems the curves pages hold: this page sits with them, and a
            # point left off those panels must not reappear here
            keep = [s for s in manifest["systems"] if matches(s, args.curves_systems)]
            systems = sorted(keep, key=lambda s: tuple(s["couplings"][i] for i in idx))
            curves = [np.load(run_dir / s["energy_file"])
                      if (run_dir / s["energy_file"]).exists() else None for s in systems]
            got = plot_curves.sweep_variance(cargs, run_dir, manifest, systems, curves)
            if got is None:
                continue
            have, values, (grid, xs, ys, x_name, _), source = got
            if ys is not None:
                skipped.append(run_dir.name)
                continue
            # the same axis as the Phi page: the attraction as the strength it is
            x, _ = magnitudes(np.array(xs, dtype=float), mode)
            order = np.argsort(x)
            y = np.ma.masked_invalid(np.where(grid[0] > 0, grid[0], np.nan))
            L, Ne = key
            ref = key in reference
            ax.plot(np.asarray(x)[order], y[order], color=colour_of[key],
                    lw=1.0 if ref else 1.7, alpha=0.75 if ref else 1.0,
                    marker=marker_of[key], ms=4.5 if ref else 6.0, mfc=SURFACE,
                    mew=1.0 if ref else 1.4, zorder=2 if ref else 3,
                    label=rf"$L={L}$, $N_e={Ne}$  ($\delta={1.0 - Ne / _sites(L):.3f}$)"
                          + (r",  PBC (reference)" if ref else ""))
            sources.add(source)
            drawn += 1
    if not drawn:
        plt.close(fig)
        return None

    ax.set_yscale("log")
    ax.set_xlabel(MODES[modes[0]][1] if len(modes) == 1 else "coupling")
    ax.set_ylabel(r"$\mathrm{Var}(E_{loc})/N$  $[t^2]$")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    style(ax)
    # upper right: the variance peaks at small |U| (upper left) and falls off from there
    legend(ax, loc="upper right", ncol=1)
    ax.set_title(r"converged $\mathrm{Var}(E_{loc})/N$ over the sweep   |   "
                 + ";  ".join(sorted(sources))
                 + ("" if not skipped else
                    f"   |   {len(skipped)} two-parameter run(s) left out"),
                 fontsize=9, color=INK, pad=6)
    return fig


def map_sheet(found, dopings, modes, args, quantity):
    """a map page: a row of one correlation's maps per doping and coupling.

    The rows are the comparison this page is for -- the same correlation at two dopings
    and under the two attractions -- so by default they share one colour scale and one
    neutral band, and a paler map is a weaker correlation wherever it sits on the page.

    There is deliberately no (pi, pi) panel over the sheet, for either quantity: the
    sheets are here to be read against the Phi page and against each other, and the
    staggered sums over these sweeps are `plot_hd_plane.py`'s own figure, where the
    sweep's layout and the per-cell errors are what that panel is built on."""
    rows = [(key, mode) for key in dopings for mode in modes if mode in found[key]]
    sheets = {r: quantity_maps(found[r[0]][r[1]][1], r[1], args, quantity) for r in rows}
    sigma = args.noise if args.noise is not None else DEFAULT_NOISE.get(quantity, NOISE_SIGMA)
    # the columns are |V|, shared by every row: the sweeps are the same grid, and a column
    # that meant a different coupling strength in each row could not be read down
    columns = sorted({round(float(v), 6) for x, _, _ in sheets.values() for v in x})
    if not columns:
        return None

    #: scale group -> the rows on it.  One group over the page, or one per row.
    groups = ([rows] if args.map_scale == "all" else [[r] for r in rows])
    scale, group_of = {}, {}
    for gi, group in enumerate(groups):
        group_of.update({r: gi for r in group})
        stack = [m for r in group for m in sheets[r][1] if m is not None]
        errs = [e for r in group for e in sheets[r][2] if e is not None]
        if not stack:
            continue
        # flattened, not stacked: the dopings on this page need not share a lattice
        # size -- an L=8 run sits beside an L=12 one -- and the percentile is over
        # every cell of every map either way, so this is the same number when they do
        vmax = float(np.nanpercentile(
            np.concatenate([np.abs(np.asarray(m)).ravel() for m in stack]),
            args.clip)) or 1.0
        # the band the statistics cannot resolve, painted flat so it does not read as
        # structure.  It is built into the colormap, so the colourbar stays linear
        dead = noise_floor(np.concatenate([e.ravel() for e in errs]), sigma)
        for r in group:
            scale[r] = (vmax, deadzone(DIV, *dead_fraction(dead, -vmax, vmax, 0.0)), dead)

    fig = plt.figure(figsize=(1.3 * len(columns) + 3.4, 1.3 * len(rows) + 1.9),
                     layout="constrained", facecolor=SURFACE)
    fig.set_constrained_layout_pads(hspace=0.015, wspace=0.015)
    gs = fig.add_gridspec(len(rows), len(columns), hspace=0.015, wspace=0.015)
    bars, missing = {}, 0
    for r, row in enumerate(rows):
        (L, Ne), mode = row
        x, maps, _ = sheets[row]
        vmax, cmap, _ = scale.get(row, (1.0, DIV, 0.0))
        at = {round(float(v), 6): m for v, m in zip(x, maps)}
        for c, value in enumerate(columns):
            ax = fig.add_subplot(gs[r, c])
            ax.set_xticks([]), ax.set_yticks([])
            for side in ax.spines.values():
                side.set(color="#d8d7d3", linewidth=0.6)
            m = at.get(value)
            if m is None:
                ax.set_facecolor(SURFACE)
                missing += 1
                continue
            im = ax.imshow(m.T, origin="lower", cmap=cmap, vmin=-vmax, vmax=vmax,
                           interpolation="nearest")
            bars.setdefault(group_of[row], (im, []))[1].append(ax)
            if r == len(rows) - 1:
                ax.set_xlabel(f"{value:g}", fontsize=8, color=INK_MUTED, labelpad=4)
            if c == 0:
                ax.set_ylabel(f"$L={L}$, $N_e={Ne}$\n{MODES[mode][2]}", fontsize=8.5,
                              color=INK, rotation=0, ha="right", va="center", labelpad=10)
    # one colourbar per scale group: shared, that is one for the page
    for im, axs in bars.values():
        cb = style_colorbar(fig.colorbar(im, ax=axs, fraction=0.03, pad=0.01, shrink=0.75))
        cb.set_label(QUANTITIES[quantity][2], color=INK_MUTED, fontsize=10)
    drawn = [m for m in modes if any(m == r[1] for r in rows)]
    fig.supxlabel(" resp. ".join(MODES[m][1] for m in drawn)
                  + ("  --  each row's own coupling" if len(drawn) > 1 else ""),
                  fontsize=10, color=INK)
    _, _, dead = scale.get(rows[0], (1.0, DIV, 0.0))
    fig.suptitle(
        MAP_TITLE.get(quantity, quantity) + "   |   " + QUANTITIES[quantity][2]
        + ("" if quantity != "spin" else
           (r"   |   $3\langle S^zS^z\rangle$, every reference" if args.spin == "zz"
            else r"   |   full $\langle\mathbf{S}\cdot\mathbf{S}\rangle$, 4 centre references"))
        + r"   |   each cell is one point's displacement map, $r=0$ blanked, "
        r"$r_x$ across and $r_y$ up within a cell"
        + ("   |   not symmetrized" if args.symmetrize == "none" else
           f"   |   averaged over {args.symmetrize}")
        + (f"   |   one colour scale for the page" if args.map_scale == "all" else
           "   |   a colour scale per row: paler is smaller only *within* a row")
        + ("" if not (sigma and dead) else
           f"   |   flat band $\\pm{dead:.1e}$ = {sigma:g}$\\sigma$, "
           "what the chains cannot resolve")
        + exact_note(args)
        + ("" if not missing else f"   |   {missing} point(s) not measured (empty)"),
        fontsize=8.5, color=INK_MUTED, y=1.0 + 2.0 / fig.get_figheight() / 10)
    return fig


#: gap_estimates.estimates per U run, computed once and shared by the gap and highlights
#: pages: the mean-field reference is a self-consistent solve per |U|, ~1 s each
_GAP_ROWS = {}


def gap_rows(found, key, args):
    """every Delta estimate of the U sweep of lattice `key`, or None if it has none"""
    if "U" not in found.get(key, {}):
        return None
    if key not in _GAP_ROWS:
        import gap_estimates as ge
        _GAP_ROWS[key] = ge.estimates(found[key]["U"][1], args.results, args.states, args.pair)
    return _GAP_ROWS[key]


def gap_page(found, dopings, args, colour_of, marker_of):
    """the pairing gap of every U sweep against |U|, three ways, and the n(k) it is fitted to.

    Top left: Delta / t, with T_pair = Delta / 1.764 read off the right axis --
      * filled, solid   |U| sqrt(P_0(R -> inf)), the on-site order-parameter plateau
                        (only runs measured with the `pair_onsite` group)
      * hollow, dashed  the BCS + Z fit to n(k): v_k^2 with a quasiparticle weight Z
      * small, dotted   the BCS fit with Z = 1, which charges all the smearing to Delta
      * thin line       T = 0 BCS mean field at the same density, 512 x 512
    Top right: what the n(k) fits are worth -- chi2 per degree of freedom (a BCS form
    that does not describe n(k) gives a Delta that means nothing) and Z.
    Bottom: n_sigma(k) against the bare eps_k for a handful of |U| per run, with the
    BCS + Z fit drawn through it: the step the gap is read off.

    None when there is no U sweep."""
    import gap_estimates as ge
    keys = [k for k in dopings if "U" in found[k]]
    if not keys:
        return None
    rows = {k: gap_rows(found, k, args) for k in keys}

    fig = plt.figure(figsize=(5.6 * max(len(keys), 2), 8.6), layout="constrained",
                     facecolor=SURFACE)
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.0, 1.0])
    ax_d, ax_q = top.subplots(1, 2, width_ratios=[1.6, 1.0])
    ax_z = ax_q.twinx()
    axes_nk = bottom.subplots(1, len(keys), squeeze=False)[0]

    have_onsite = False
    for key in keys:
        c, mk = colour_of[key], marker_of[key]
        L, Ne = key
        R = rows[key]
        U = np.array([r["U"] for r in R])
        mf = np.array([r["mf"] for r in R])
        ax_d.plot(U, mf, color=c, lw=1.0, alpha=0.7)
        on = np.array([r.get("onsite", np.nan) for r in R], dtype=float)
        on_e = np.array([r.get("onsite_err", np.nan) for r in R], dtype=float)
        if np.isfinite(on).any():
            have_onsite = True
            ax_d.errorbar(U, on, yerr=on_e, color=c, marker=mk, ms=6.5, lw=1.7, capsize=3,
                          label=rf"$L={L}$, $N_e={Ne}$: $|U|\sqrt{{P_0(\infty)}}$")
        fits = [r.get("nk") for r in R]
        ok = np.array([f is not None for f in fits])
        if ok.any():
            get = lambda m, q: np.array([f[m][q] if f is not None else np.nan for f in fits])
            ax_d.errorbar(U, get("bcs_z", "Delta"), yerr=get("bcs_z", "Delta_err"), color=c,
                          marker=mk, ms=6.5, mfc=SURFACE, mec=c, mew=1.3, lw=1.4, ls=(0, (4, 2)),
                          capsize=3, label=rf"$L={L}$: BCS$+Z$ fit to $n(k)$")
            ax_d.plot(U, get("bcs", "Delta"), color=c, marker=mk, ms=3.5, lw=1.0, ls=":",
                      label=rf"$L={L}$: BCS fit, $Z=1$")
            # U = 0 is left off: with --free_exact it is a computed step with no error
            # bar, and its chi2 of ~1e-16 would set the whole log axis
            fit_ = U > 0
            ax_q.plot(U[fit_], get("bcs_z", "chi2")[fit_], color=c, marker=mk, ms=5,
                      mfc=SURFACE, mec=c, ls=(0, (4, 2)), lw=1.2)
            ax_q.plot(U[fit_], get("bcs", "chi2")[fit_], color=c, marker=mk, ms=3, ls=":",
                      lw=1.0)
            ax_z.plot(U, get("bcs_z", "Z"), color=c, marker=mk, ms=5, lw=1.6, alpha=0.6)

        # the n(k) panel of this run: a handful of |U|, sequential in |U|
        ax = axes_nk[keys.index(key)]
        picks = [i for i, f in enumerate(fits) if f is not None]
        if len(picks) > 6:
            picks = [picks[j] for j in np.unique(np.linspace(0, len(picks) - 1, 6).round()
                                                  .astype(int))]
        shades = SEQ(np.linspace(0.35, 1.0, max(len(picks), 1)))
        for shade, i in zip(shades, picks):
            f = fits[i]
            ax.plot(f["eps"], f["nk"], ls="none", marker="o", ms=4.5, color=shade, mew=0.5)
            fine = np.linspace(f["eps"].min(), f["eps"].max(), 400)
            z = f["bcs_z"]
            ax.plot(fine, z["Z"] * ge.bcs_vk2(fine, z["Delta"], z["mu"])
                    + (1 - z["Z"]) * f["n_sigma"], color=shade, lw=1.3,
                    label=rf"$|U|={U[i]:g}$: $\Delta={z['Delta']:.2f}$, $Z={z['Z']:.2f}$")
        ax.set_xlabel(r"bare $\varepsilon_k/t$")
        ax.set_ylabel(r"$n_\sigma(k)$")
        ax.set_title(rf"$L={L}$, $N_e={Ne}$: $n_\sigma(k)$ (dots) and the BCS$+Z$ fit",
                     fontsize=9.5, color=INK)
        ax.grid(color=GRID, lw=0.8)
        style(ax)
        legend(ax, loc="upper right", fontsize=7)

    ax_d.plot([], [], color=INK_MUTED, lw=1.0, label=r"BCS mean field, $T=0$")
    ax_d.set_xlabel(r"$|U|/t$")
    ax_d.set_ylabel(r"$\Delta/t$")
    ax_d.set_ylim(bottom=0)
    ax_d.grid(color=GRID, lw=0.8)
    ax_d.set_title(r"pairing gap $\Delta$;  right axis $T_\mathrm{pair} = \Delta/1.764$"
                   + ("" if have_onsite else
                      "   (no on-site plateau yet: measure --measure_only pair_onsite)"),
                   fontsize=9.5, color=INK)
    sec = ax_d.secondary_yaxis("right", functions=(lambda d: d / ge.BCS_RATIO,
                                                   lambda T: T * ge.BCS_RATIO))
    sec.set_ylabel(r"$T_\mathrm{pair}/t$")
    style(ax_d)
    legend(ax_d, loc="upper left", fontsize=7, ncol=1)

    ax_q.set_yscale("log")
    ax_q.axhline(1.0, color=INK_MUTED, lw=1.0, ls=(0, (2, 3)))
    ax_q.set_xlabel(r"$|U|/t$")
    ax_q.set_ylabel(r"$\chi^2/\mathrm{dof}$ of the $n(k)$ fits (dashed $+Z$, dotted $Z=1$)")
    ax_z.set_ylabel(r"$Z$ (solid, faint)")
    ax_z.set_ylim(0, 1.05)
    ax_q.set_title(r"is $n(k)$ a BCS distribution?", fontsize=9.5, color=INK)
    style(ax_q)

    fig.suptitle(r"$\Delta$ three ways:  on-site plateau $|U|\sqrt{P_0(|r|\geq L/2)}$ "
                 rf"({args.pair})  |  BCS fit $n_\sigma(k)=Z v_k^2+(1-Z)n_\sigma$ on the bare "
                 r"band, $\mu$ free (absorbs Hartree)  |  mean field at the same density"
                 + exact_note(args), fontsize=8.5, color=INK_MUTED)
    for key in keys:
        print(f"gap: L={key[0]} Ne={key[1]}")
        for r in rows[key]:
            f = r.get("nk")
            print(f"    |U|={r['U']:4.1f}  MF {r['mf']:.3f}  "
                  f"plateau {r.get('onsite', np.nan):.3f}  "
                  + ("" if f is None else
                     f"BCS {f['bcs']['Delta']:.3f} (chi2 {f['bcs']['chi2']:.1f})  "
                     f"BCS+Z {f['bcs_z']['Delta']:.3f} Z={f['bcs_z']['Z']:.2f} "
                     f"(chi2 {f['bcs_z']['chi2']:.1f})"))
    return fig


def _geometry_suffix(args):
    return "" if args.geometry == "all" else f"_{args.geometry}"


def rect_variance_page(args, twisted):
    """Var(E_loc)/N against |U| for the sweeps of the lattices in `twisted` (the ones
    twist_summary draws), with the square lattices' sweeps under them as thin grey
    references: whether a rectangle is converged as well as the squares at the same
    coupling.  The same page and numbers as the square summary's variance page."""
    found = {}
    for path in sorted(args.states.glob("fNQS_*/foundation.json")):
        manifest = json.loads(path.read_text())
        key = (_flux_size(manifest), int(manifest["Ne"]))
        if manifest.get("mode") in MODES and _geometry_ok(manifest, args.geometry) \
                and key in twisted:
            found.setdefault(key, {})[manifest["mode"]] = (path.parent, manifest, None)
    if not found:
        return None
    own = sorted(found, key=lambda k: (_sites(k[0]), str(k[0])))
    others = {}
    if args.geometry != "square":
        ref_args = argparse.Namespace(**{**vars(args), "geometry": "square"})
        others = pick_runs(ref_args)
    ref = sorted(others, key=lambda k: (_sites(k[0]), str(k[0])))
    found.update(others)
    colours = cat_colors(len(own))
    colour_of = {**{k: colours[i] for i, k in enumerate(own)},
                 **{k: INK_MUTED for k in ref}}
    marker_of = {k: MARKERS[i % len(MARKERS)] for i, k in enumerate(own + ref)}
    modes = [m for m in MODES if any(m in found[k] for k in found)]
    return variance_page(found, ref + own, modes, args, colour_of, marker_of,
                         reference=set(ref))


def onsite_rows(run_dir, manifest, results):
    """[(|U|, Phi_os, err, Delta_os, err)] of one U sweep from its onsite_pair files.

    The on-site pair is gauge invariant under the spin APBC (it moves an up and a down
    electron together, and their twists are opposite), so it is the one pair channel a
    rectangle has.  Read here without `plot_nqs.Run`, whose stem pattern is square-only,
    but averaged exactly as `gap_estimates.onsite_gap` does: the connected column, shells
    in the minimum image (no x <-> y swap on a rectangle), plateau over |r| >= max(Lx,
    Ly)/2, factor 1 -- so Phi_os = |<c_dn c_up>| and Delta_os = |U| Phi_os."""
    from plot_nqs import shell_profile, shell_table
    rows = []
    for s_ in manifest["systems"]:
        U = abs(float(s_["U"]))
        path = Path(results) / run_dir.name / "onsite_pair" / f"onsite_pair_{s_['stem']}.npy"
        if U == 0 or not path.exists():
            continue
        res, var = np.load(path)
        nmc = int(re.search(r"_Nmc(\d+)_", s_["stem"]).group(1))
        err = np.sqrt(np.maximum(var[..., 3], 0.0) / nmc)
        Lx, Ly = res.shape[:2]
        dist, y, e, _ = shell_profile(res[..., 3], err, shell_table(Lx, Ly, swap=True))
        phi, phi_err, *_ = order_parameter(dist, y, e, (Lx, Ly), factor=1.0)
        if phi is None or not np.isfinite(phi):
            continue
        phi_err = np.nan if phi_err is None else phi_err
        rows.append((U, phi, phi_err, U * phi, U * phi_err))
    return sorted(rows)


def rect_highlights_page(args, twisted):
    """the rectangle summary's last page: Phi, rho_s, m*/m, Delta and the two
    temperatures against |U|, as the square summary's highlights page draws them, with
    what a spin-APBC sweep has:

      Phi      on-site s only, |<c_dn c_up>| -- the bond pair channels are not measured
               under the spin APBC (they carry the gauge phase)
      rho_s    J_HF + R, one line per twist axis (theta_y dash-dot, open markers)
      m*/m     the same, against the U = 0 band of that axis
      Delta    the on-site plateau |U| sqrt(P_0(inf)) only: the n(k) fit needs the
               one-body factor of the bond pair files.  On the squares the plateau is
               ~20% above the BCS+Z fit the square summary quotes, so the squares are
               drawn here with the SAME estimator, as thin grey references
      T        T* = Delta_os / 1.764 and T_BKT = (pi/8) rho_s per axis

    The square lattices are drawn thin and grey in the first four panels, all of them
    through the same readers, as a scale for the rectangle."""
    import gap_estimates as ge
    sweeps = {}
    for path in sorted(args.states.glob("fNQS_*/foundation.json")):
        manifest = json.loads(path.read_text())
        if manifest.get("mode") != "U":
            continue
        key = (_flux_size(manifest), int(manifest["Ne"]))
        rect = not isinstance(key[0], int)
        if rect and key in twisted and _geometry_ok(manifest, args.geometry):
            sweeps[key] = (path.parent, manifest)
    if not sweeps:
        return None
    ref_found = pick_runs(argparse.Namespace(**{**vars(args), "geometry": "square"}))
    refs = {k: (v["U"][0], v["U"][1]) for k, v in ref_found.items() if "U" in v}
    own = sorted(sweeps, key=lambda k: (_sites(k[0]), str(k[0])))
    ref = sorted(refs, key=lambda k: (_sites(k[0]), str(k[0])))
    colours = cat_colors(len(own))
    colour_of = {**{k: colours[i] for i, k in enumerate(own)}, **{k: INK_MUTED for k in ref}}
    marker_of = {k: MARKERS[i % len(MARKERS)] for i, k in enumerate(own + ref)}
    onsite = {k: onsite_rows(*({**sweeps, **refs}[k]), args.results) for k in own + ref}

    def lab(key, extra=""):
        L, Ne = key
        return (rf"$L={L}$, $N_e={Ne}$" + extra
                + (", PBC (reference)" if key in refs else ""))

    def thin(key):
        return dict(lw=1.0, alpha=0.75, ms=4.5, mew=1.0, zorder=2) if key in refs else \
            dict(lw=1.7, ms=6.0, mew=1.3, zorder=3)

    # the stiffness of every lattice drawn, per axis: {key: {axis: [(|U|, values)]}}
    stiff = {}
    for key, pattern in flux_groups(args.states, "all").items():
        if key not in own and key not in ref:
            continue
        got = stiffness_data(args, f"rectangle highlights, $L={key[0]}$", run=pattern)
        if got is None:
            continue
        mod, found = got
        for row in found:
            values = mod.rho_of(row, True)
            if values is None:
                continue
            U = abs(float(row[1].get("system", {}).get("U", np.nan)))
            stiff.setdefault(key, {}).setdefault(mod.axis_of(row[1]), []).append((U, values))

    fig, (ax_phi, ax_rho, ax_m, ax_gap, ax_T) = plt.subplots(
        1, 5, figsize=(4.9 * 5, 4.6), layout="constrained", facecolor=SURFACE)

    for key in ref + own:
        R = onsite[key]
        if not R:
            continue
        U, phi, phi_e, gap, gap_e = map(np.array, zip(*R))
        kw = thin(key)
        ax_phi.errorbar(U, phi, yerr=phi_e, color=colour_of[key], marker=marker_of[key],
                        mfc=SURFACE, capsize=3, elinewidth=1.1, label=lab(key), **kw)
        ax_gap.errorbar(U, gap, yerr=gap_e, color=colour_of[key], marker=marker_of[key],
                        capsize=3, elinewidth=1.1,
                        label=lab(key, r": $|U|\sqrt{P_0(\infty)}$"), **kw)
        if key in sweeps:
            L, Ne = key
            n = Ne / _sites(L)
            grid = np.linspace(0.0, 12.0, 49)[1:]
            mf = [ge.bcs_mean_field(n, -u, 1.0, 0.0)[0] for u in grid]
            ax_gap.plot(grid, mf, color=REF_C, lw=1.0, label=rf"mean field, $T=0$, $n={n:.2f}$")
            ok = np.isfinite(gap)
            ax_T.errorbar(U[ok], gap[ok] / ge.BCS_RATIO, yerr=gap_e[ok] / ge.BCS_RATIO,
                          color=colour_of[key], marker=marker_of[key], lw=1.7, ms=6.0,
                          mew=1.3, capsize=3, elinewidth=1.1,
                          label=lab(key, r": $T^* = \Delta_{\rm os}/1.764$"))

    for key in ref + own:
        for axis, pts in sorted(stiff.get(key, {}).items()):
            pts = sorted(pts, key=lambda q: q[0])
            U = np.array([q[0] for q in pts])
            many = len(stiff[key]) > 1
            tag = rf", $\theta_{'xy'[axis]}$" if many else ""
            ls = "-" if axis == 0 else "-."
            kw = thin(key)
            for ax, name in ((ax_rho, "rho_s"), (ax_m, "m_star")):
                ax.errorbar(U, [q[1][name] for q in pts],
                            yerr=[q[1][name + "_err"] for q in pts],
                            color=colour_of[key], marker=marker_of[key], ls=ls,
                            mfc=None if axis == 0 else SURFACE, capsize=3,
                            elinewidth=1.1, label=lab(key, tag), **kw)
            if key in sweeps:
                ax_T.errorbar(U, [BKT_FACTOR * q[1]["rho_s"] for q in pts],
                              yerr=[BKT_FACTOR * q[1]["rho_s_err"] for q in pts],
                              color=colour_of[key], marker=marker_of[key], ls=(0, (4, 2)) if axis == 0 else ":",
                              mfc=SURFACE, lw=1.4, ms=6.0, mew=1.3, capsize=3, elinewidth=1.1,
                              label=lab(key, rf": $T_{{\rm BKT}} = (\pi/8)\rho_s$" + tag))

    ax_m.axhline(1.0, color=REF_C, lw=1.4, ls="--", label="the free band")
    for ax, ylab, title in (
            (ax_phi, r"$\Phi_{\rm os} = |\langle c_\downarrow c_\uparrow\rangle|$",
             r"pair order parameter, on-site $s$ (the only pair channel under the spin APBC)"),
            (ax_rho, r"$\rho_s$   $[t]$",
             r"superfluid stiffness $\rho_s$, full derivative $J_{\rm HF} + R$"),
            (ax_m, r"$m^*/m$", r"band mass, $m^*/m = \rho_s^{\,0}/\rho_s$"),
            (ax_gap, r"$\Delta$   $[t]$",
             r"pairing gap, on-site plateau $|U|\sqrt{P_0(\infty)}$ (no $n(k)$ fit here)"),
            (ax_T, r"$T$   $[t]$", r"the two scales: $T^*$ and $T_{\rm BKT}$ (T=0 bounds)")):
        ax.set_xlabel(r"$|U|/t$")
        ax.set_ylabel(ylab)
        ax.set_ylim(bottom=0.0)
        ax.set_title(title, fontsize=9, color=INK, pad=6)
        style(ax)
    ax_T.set_yscale("log")
    ax_T.set_ylim(auto=True)
    legend(ax_phi, loc="lower right", ncol=1, fontsize=7.5)
    legend(ax_rho, loc="upper right", ncol=1, fontsize=7.5)
    legend(ax_m, loc="upper left", ncol=1, fontsize=7.5)
    legend(ax_gap, loc="upper left", ncol=1, fontsize=7.5)
    legend(ax_T, loc="lower right", ncol=1, fontsize=7.5)
    fig.suptitle(
        "the rectangle in one sheet   |   " + ", ".join(rf"$L={k[0]}$" for k in own)
        + " in colour, spin APBC;  the square lattices thin and grey (PBC), drawn through "
        "the same readers   |   T: the lower of the two is the T_c bound, both are T=0 "
        "estimates, not a phase diagram",
        fontsize=8.5, color=INK_MUTED)
    return fig


def spin_rows(run_dir, manifest, results):
    """[dict] per system of one U sweep: |U|, n_d and the full S(pi,pi).

      n_d    <n_up n_dn> per site: R = 0 of the onsite_pair file (its estimator is the
             site average, so the stored variance is that of n_d itself)
      S      S(Q) = (1/N) sum_ij e^{iQ.(r_i - r_j)} <S_i . S_j> at Q = (pi, pi), the full
             spin, S = S_zz + T:
             - the `Sq` file (channels S, S_zz, T, per-sample variances) where it exists;
             - else the `spin` group's SS file: S_zz from its S^z S^z channel (all pairs),
               T from its transverse channel 1/2 <S^+_i S^-_j + h.c.> (the 4 central
               origins i against every j, averaged).  The same means, but no error bar:
               the SS variances are per site pair.

    Members excluded from training (manifest `excluded_training_tags`) are skipped: the
    squares' U = 0 member has n_d 6-7% above the exact (n/2)^2."""
    rows = []
    skip = set(manifest.get("excluded_training_tags") or ())
    for s_ in manifest["systems"]:
        if s_.get("tag") in skip:
            continue        # left out of the gradient (U = 0 on the squares): untrained
        stem = s_["stem"]
        base = Path(results) / run_dir.name
        nmc = int(re.search(r"_Nmc(\d+)_", stem).group(1))
        onsite = base / "onsite_pair" / f"onsite_pair_{stem}.npy"
        if not onsite.exists():
            continue
        res, var = np.load(onsite)
        Lx, Ly = res.shape[:2]
        N = Lx * Ly
        nd, nd_e = float(res[0, 0, 0]), float(np.sqrt(max(var[0, 0, 0], 0.0) / nmc))
        S = S_e = Szz = T = np.nan
        source = None
        if Lx % 2 == 0 and Ly % 2 == 0:
            Q = (Lx // 2, Ly // 2)
            sq, ss = base / "Sq" / f"Sq_{stem}.npy", base / "SS" / f"SS_{stem}.npy"
            got = np.load(sq) if sq.exists() else None
            if got is not None and got.ndim == 4:                 # (2, Lx, Ly, 3)
                S, Szz, T = got[0][Q]
                S_e = float(np.sqrt(max(got[1][Q][0], 0.0) / nmc))
                source = "Sq"
            elif ss.exists():
                both = np.load(ss)[0]
                zz, tr = both[..., 0], both[..., 1]
                x, y = np.arange(Lx), np.arange(Ly)
                sign = np.cos(np.pi * (x[:, None] + y[None, :]))  # e^{iQ.r} at (pi, pi)
                Szz = float(np.einsum("ab,abcd,cd->", sign, zz, sign) / N)
                origins = [(a, b) for a in (Lx // 2 - 1, Lx // 2) for b in (Ly // 2 - 1, Ly // 2)]
                T = float(np.mean([sign[a, b] * (sign * tr[a, b]).sum() for a, b in origins]))
                S = Szz + T
                source = "SS"
        rows.append(dict(U=abs(float(s_["U"])), nd=nd, nd_e=nd_e, S=float(S), S_e=S_e,
                         Szz=Szz, T=T, source=source, n=float(manifest["Ne"]) / N))
    return sorted(rows, key=lambda r: r["U"])


def spin_docc_page(args, own, refs=None):
    """double occupancy and the staggered spin structure factor S(pi, pi) against |U|.

    `own` and `refs` are {(L, Ne): (run_dir, manifest)} of U sweeps; `refs` are drawn
    thin and grey (the squares under a rectangle, as on the other rectangle pages).
    S(pi, pi) is the Fourier transform of the full <S_i . S_j> (`spin_rows`)."""
    refs = refs or {}
    rows = {k: spin_rows(*v, args.results) for k, v in {**own, **refs}.items()}
    rows = {k: r for k, r in rows.items() if r}
    if not any(k in rows for k in own):
        return None
    order = sorted(rows, key=lambda k: (k in own, _sites(k[0]), str(k[0])))
    mine = [k for k in order if k in own]
    colours = cat_colors(len(mine))
    colour_of = {k: (colours[mine.index(k)] if k in own else INK_MUTED) for k in order}
    marker_of = {k: MARKERS[i % len(MARKERS)] for i, k in enumerate(order)}

    fig, (ax_d, ax_s) = plt.subplots(1, 2, figsize=(4.9 * 2, 4.6),
                                     layout="constrained", facecolor=SURFACE)
    no_error = set()
    for key in order:
        R = rows[key]
        U = np.array([r["U"] for r in R])
        kw = (dict(lw=1.0, alpha=0.75, ms=4.5, mew=1.0, zorder=2) if key in refs else
              dict(lw=1.7, ms=6.0, mew=1.3, zorder=3))
        L, Ne = key
        lab = rf"$L={L}$, $N_e={Ne}$" + (", PBC (reference)" if key in refs else "")
        common = dict(color=colour_of[key], marker=marker_of[key], capsize=3,
                      elinewidth=1.1, **kw)
        ax_d.errorbar(U, [r["nd"] for r in R], yerr=[r["nd_e"] for r in R],
                      label=lab, **common)
        if key in own:
            n = R[0]["n"]
            for value, ls, name in ((n**2 / 4, ":", r"$n^2/4$ (uncorrelated)"),
                                    (n / 2, "--", r"$n/2$ (all paired on site)")):
                ax_d.axhline(value, color=colour_of[key], lw=1.0, ls=ls, alpha=0.8,
                             label=name + (f", $n={n:.2f}$" if len(own) > 1 else ""))
        ok = np.array([np.isfinite(r["S"]) for r in R])
        if not ok.any():
            continue
        hollow = any(r["source"] == "SS" for r, o in zip(R, ok) if o)
        if hollow:
            no_error.add(key)
        ax_s.errorbar(U[ok], [r["S"] for r, o in zip(R, ok) if o],
                      yerr=[r["S_e"] if np.isfinite(r["S_e"]) else 0.0
                            for r, o in zip(R, ok) if o],
                      mfc=SURFACE if hollow else None, label=lab, **common)
    for ax, ylab, title in (
            (ax_d, r"$n_d = \langle n_{i\uparrow} n_{i\downarrow}\rangle$",
             "double occupancy"),
            (ax_s, r"$S(\pi,\pi)$",
             r"$S(\pi,\pi) = \frac{1}{N}\sum_{ij} e^{iQ\cdot(r_i - r_j)}"
             r"\langle \mathbf{S}_i\cdot\mathbf{S}_j\rangle$")):
        ax.set_xlabel(r"$|U|/t$")
        ax.set_ylabel(ylab)
        ax.set_ylim(bottom=0.0)
        ax.set_title(title, fontsize=9, color=INK, pad=6)
        style(ax)
    legend(ax_d, loc="lower right", ncol=1, fontsize=7.5)
    legend(ax_s, loc="upper right", ncol=1, fontsize=7.5)
    missing = [k for k in mine if not any(np.isfinite(r["S"]) for r in rows[k])]
    if missing:
        ax_s.text(0.04, 0.04, ", ".join(rf"$L={k[0]}$" for k in missing)
                  + ": no S.S measurement yet\n(run_fnqs.py --measure_only szq)",
                  transform=ax_s.transAxes, ha="left", va="bottom", fontsize=9,
                  color=INK_MUTED)
    fig.suptitle(
        "double occupancy and the staggered spin structure factor (full spin)"
        + ("   |   open markers: S(pi,pi) from the SS file, no error bar"
           if no_error else ""),
        fontsize=8.5, color=INK_MUTED)
    return fig


def sweep_lattices(args, twisted):
    """{(L, Ne)} whose U sweeps the rectangle summary's curves and variance pages draw.

    Every lattice with twisted runs, plus every sweep at least as large as the smallest
    of those: a production lattice whose sweep is trained but not yet twisted (12x15,
    2026-12-22) belongs on the convergence pages, while a small test sweep (4x5) does
    not.  Without twisted runs this is just `twisted` (empty)."""
    if not twisted:
        return set(twisted)
    floor = min(_sites(L) for L, _ in twisted)
    keep = set(twisted)
    for path in sorted(args.states.glob("fNQS_*/foundation.json")):
        try:
            manifest = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if manifest.get("mode") not in MODES or not _geometry_ok(manifest, args.geometry):
            continue
        key = (_flux_size(manifest), int(manifest["Ne"]))
        if _sites(key[0]) >= floor:
            keep.add(key)
    return keep


def flux_curves_page(args, key, sweep_dir, sweep_manifest):
    """the flux runs' training at theta = 0 on lattice `key` = (L, Ne): one column per U.

    The page that follows a sweep's own curves page.  Per U it draws the run the
    stiffness pages use (`stiffness.supersede_lr`: the smallest lr whose energy is
    measured at every twist), and only if that run is measured -- one curve per measured
    U, its theta = 0 member, since the twists of a run train together and differ by
    ~1e-4 per site.  Top row E/N, bottom row Var(E_loc)/N, as on the sweep's page:

      blue    the training curve; dotted, its mean over the last `window` steps
              (Var(E_loc) MAD-clipped, as plot_curves does)
      orange  theta = 0 measured once on the measurement chains (band: MC error)
      grey    the U sweep's measured value at that U, the state the run was warm-started
              from: a flux run that drifted away from it shows here first
    """
    import plot_curves as pc
    import stiffness
    runs = []
    for path in sorted(args.states.glob("fNQS*flux*/foundation.json")):
        try:
            m = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if m.get("mode") != "flux" or not _geometry_ok(m, args.geometry) \
                or not isinstance(m.get("system"), dict) or "Uflux" in path.parent.name:
            continue
        if (_flux_size(m), int(m["Ne"])) == key:
            runs.append(path.parent)
    if not runs:
        return None
    runs = stiffness.supersede_lr(runs, args.results)

    def meas_of(stem):
        return pc.measured_energy(args.results, stem, pc.sites_of(stem) or 0)

    sweep_at = {float(s_["U"]): s_ for s_ in sweep_manifest["systems"]}
    cols = []
    for run in runs:
        m = json.loads((run / "foundation.json").read_text())
        if not all(meas_of(s_["stem"]) is not None for s_ in m["systems"]):
            continue                    # not measured (yet): not one of "the measured U"
        zero = [s_ for s_ in m["systems"]
                if abs(float(s_.get("theta_x", 0.0))) < 1e-12
                and abs(float(s_.get("theta_y", 0.0))) < 1e-12]
        if not zero or not (run / zero[0]["energy_file"]).exists():
            continue
        U = float(m["system"]["U"])
        hist = np.load(run / zero[0]["energy_file"])
        ref = sweep_at.get(U)
        lr = re.search(r"_lr([0-9.eE+-]+)$", run.name)
        cols.append(dict(U=U, hist=hist, meas=meas_of(zero[0]["stem"]),
                         sweep=None if ref is None else meas_of(ref["stem"]),
                         lr=lr.group(1) if lr else "?", n_twist=len(m["systems"]),
                         n_mc=m.get("N_mc_measure")))
    if not cols:
        return None
    cols.sort(key=lambda c: abs(c["U"]))

    window, clip = 200, 3.0             # plot_curves' defaults (--window, --clip)
    n = len(cols)
    fig, axes = plt.subplots(2, n, figsize=(3.5 * n, 4.4), layout="constrained",
                             facecolor=SURFACE, sharex="col", squeeze=False)
    for j, c in enumerate(cols):
        step = c["hist"][:, 0]
        for i, (column, log, fmt) in enumerate(((1, False, "{:.5f}"), (2, True, "{:.2e}"))):
            ax = axes[i, j]
            value = c["hist"][:, column]
            ax.plot(step, value, color=pc.CURVE_C, lw=1.2, alpha=0.95)
            mean, _ = pc.converged(value, window, clip if log else 0.0)
            ax.axhline(mean, color=pc.CURVE_C, lw=1.0, ls=(0, (1, 2)))
            note = [("flux  " + fmt.format(mean), pc.CURVE_C)]
            lines = [mean]
            if c["meas"] is not None:
                level, err = (c["meas"][0], c["meas"][1]) if column == 1 else (c["meas"][2], None)
                ax.axhline(level, color=pc.MEAS_C, lw=1.4)
                if err:
                    ax.axhspan(level - err, level + err, color=pc.MEAS_C, alpha=0.25, lw=0)
                note.append(("meas  " + fmt.format(level), pc.MEAS_C))
                lines.append(level)
            if c["sweep"] is not None:
                level, err = (c["sweep"][0], c["sweep"][1]) if column == 1 else (c["sweep"][2], None)
                ax.axhline(level, color=REF_C, lw=1.4, ls=(0, (5, 2)))
                if err:
                    ax.axhspan(level - err, level + err, color=REF_C, alpha=0.25, lw=0)
                note.append(("sweep " + fmt.format(level), REF_C))
                lines.append(level)
                if column == 1 and c["meas"] is not None:
                    gap = c["meas"][0] - c["sweep"][0]
                    sig = np.hypot(c["meas"][1], c["sweep"][1])
                    note.append((rf"$\Delta$ = {gap:+.1e}  ({gap / sig:+.1f}$\sigma$)"
                                 if sig > 0 else rf"$\Delta$ = {gap:+.1e}", INK))
            tail = value[len(value) // 10:]
            tail = tail[np.isfinite(tail)]
            lo = min(float(tail.min()), *lines)
            hi = max(float(tail.max()), *lines)
            if log:
                ax.set_yscale("log")
                ax.set_ylim(max(lo, 1e-12) / 1.6, hi * 1.6)
            else:
                pad = 0.08 * max(hi - lo, 1e-6)
                ax.set_ylim(lo - pad, hi + pad)
            style(ax)
            pc.note_box(ax, note)
        axes[0, j].set_title(rf"$U={c['U']:g}$   (lr {c['lr']}, {len(step)} steps)",
                             fontsize=8.5, color=INK, pad=4)
        axes[0, j].tick_params(labelbottom=False)
        axes[1, j].set_xlabel("optimization step")
    axes[0, 0].set_ylabel(r"$E/N$  $[t]$")
    axes[1, 0].set_ylabel(r"$\mathrm{Var}(E_{loc})/N$  $[t^2]$")
    L, Ne = key
    fig.suptitle(
        rf"flux training at $\theta = 0$,  $L={L}$, $N_e={Ne}$   |   one column per measured "
        rf"$U$: the run the stiffness pages use ({cols[0]['n_twist']} twists trained "
        rf"together, the $\theta=0$ one drawn)   |   top row $E/N$, bottom row "
        r"$\mathrm{Var}(E_{loc})/N$" "\n"
        rf"blue: training curve, dotted: its mean over the last {window} steps "
        rf"(Var MAD-clipped at {clip:g}$\sigma$);  orange: $\theta=0$ measured once on "
        rf"{cols[0]['n_mc']} chains, band = MC error;  grey dashed: the U sweep's measured "
        r"value at that $U$ (the warm start);  $\Delta$ = measured flux $-$ sweep",
        fontsize=8.5, color=INK_MUTED, linespacing=1.6,
        y=1.0 + 0.55 / fig.get_figheight())
    return fig


def twist_summary(args):
    """the summary of a geometry whose sweeps carry no pair observables (the spin-APBC
    rectangles: run_fnqs.py skips the pair groups there), so there is no Phi, gap or
    map page to draw.  What is left is what the twists measured: the sweeps'
    optimization curves (--curves), the stiffness page, and rho_s with m*/m per lattice
    (stiffness.py's own page: per run and twist axis, against the swept coupling)."""
    pages, modes = [], []
    if args.curves:
        import plot_curves
        import summary_pdf
        dirs = {"--states": args.states, "--results": args.results}
        # the sweeps the twisted runs were started from (their lattice), and larger
        # sweeps not twisted yet (12x15); a small test sweep (4x5) is not part of this
        # summary (`sweep_lattices`)
        twisted = sweep_lattices(args, set(flux_groups(args.states, args.geometry)))
        # smallest lattice first (8x10 before 12x15), not by path name
        manifests = [(path, json.loads(path.read_text()))
                     for path in sorted(args.states.glob("fNQS_*/foundation.json"))]
        manifests.sort(key=lambda pm: _sites(_flux_size(pm[1])))
        for path, manifest in manifests:
            if manifest.get("mode") not in MODES or not _geometry_ok(manifest, args.geometry):
                continue
            if (_flux_size(manifest), int(manifest["Ne"])) not in twisted:
                continue
            modes.append(manifest["mode"])
            print(f"curves: {path.parent.name}")
            figs = summary_pdf.figures_of(
                plot_curves, path.parent.name,
                ["--all_systems", "--no-varmap", "--ncols", str(args.curves_ncols)]
                + (["--systems", *args.curves_systems] if args.curves_systems else []),
                dirs)
            pages += [(f"curves [{path.parent.name}]", f, f"_curves{len(pages) + i}")
                      for i, f in enumerate(figs)]
            flux = (flux_curves_page(args, (_flux_size(manifest), int(manifest["Ne"])),
                                     path.parent, manifest)
                    if manifest["mode"] == "U" else None)
            if flux is not None:
                pages.append((f"flux curves [{path.parent.name}]", flux,
                              f"_fluxcurves{len(pages)}"))
        page = rect_variance_page(args, twisted)
        if page is not None:
            pages.append(("variance", page, "_variance"))
    if args.stiffness:
        page = stiffness_page(args)
        if page is not None:
            pages.append((f"stiffness [{args.stiffness_figure}]", page, "_stiffness"))
    groups = flux_groups(args.states, args.geometry)
    if args.highlights and len(groups) > 1:
        # rho_s and m*/m per lattice: the highlights page proper needs Phi and the gap.
        # With ONE lattice the stiffness page's bottom row already is this page
        for key, pattern in sorted(groups.items(), key=_lattice_order):
            got = stiffness_data(args, f"stiffness rho page, $L={key[0]}$", run=pattern)
            if got is None:
                continue
            mod, found = got
            page = mod.stiffness_figure(found)
            if page is not None:
                pages.append((f"rho_s, m*/m [L={key[0]}]", page, f"_rho_L{key[0]}"))
    if args.highlights:
        # last, as on the square summary: the numbers together, after the pages behind them
        page = rect_highlights_page(args, groups)
        if page is not None:
            pages.append(("highlights", page, "_highlights"))
    if args.spin_docc:
        # the rectangles' U sweeps in colour, the squares thin and grey, as on the
        # highlights page
        own, refs = {}, {}
        for path in sorted(args.states.glob("fNQS_*/foundation.json")):
            manifest = json.loads(path.read_text())
            key = (_flux_size(manifest), int(manifest["Ne"]))
            if manifest.get("mode") == "U" and not isinstance(key[0], int) \
                    and key in groups and _geometry_ok(manifest, args.geometry):
                own[key] = (path.parent, manifest)
        sq = pick_runs(argparse.Namespace(**{**vars(args), "geometry": "square"}))
        refs = {k: v["U"][:2] for k, v in sq.items() if "U" in v}
        page = spin_docc_page(args, own, refs)
        if page is not None:
            pages.append(("n_d, S(pi,pi)", page, "_spin_docc"))
    if not pages:
        raise SystemExit(f"no {args.geometry} run has anything to draw yet")

    args.outdir.mkdir(parents=True, exist_ok=True)
    tag = "_".join(sorted(set(modes))) or "U"
    out = args.out or args.outdir / f"summary_{tag}{_geometry_suffix(args)}.pdf"
    with PdfPages(out) as pdf:
        for _, page, _ in pages:
            pdf.savefig(page, dpi=args.dpi, facecolor=SURFACE, bbox_inches="tight")
    print(f"-> {out}  ({len(pages)} page(s): {', '.join(n for n, _, _ in pages)})")
    if args.png:
        for _, page, suffix in pages:
            png = out.with_name(out.stem + suffix + ".png")
            page.savefig(png, dpi=args.dpi, facecolor=SURFACE, bbox_inches="tight")
            print(f"-> {png}")
    if not args.keep_open:
        for _, page, _ in pages:
            plt.close(page)
    return out


def main(args):
    global ROWS
    if args.free_exact:
        # every reader goes through plot_nqs.Run, so this one switch reaches the pair
        # channels, the maps and anything else a page asks a Run for
        plot_nqs.EXACT_FREE = True
    found = pick_runs(args)
    if not found and args.geometry != "all" and flux_groups(args.states, args.geometry):
        return twist_summary(args)
    if not found:
        raise SystemExit(f"no {'/'.join(MODES)} foundation run under {args.states} "
                         "has a pair file yet")
    onsite = any(Run(s["stem"], args.results, args.states).has("onsite_pair")
                 for runs in found.values() for _, manifest, _ in runs.values()
                 for s in manifest["systems"])
    if onsite and ONSITE_ROW not in ROWS:
        ROWS = [ONSITE_ROW] + ROWS
    dopings = sorted(found, key=lambda k: (1.0 - k[1] / k[0] ** 2, k))
    modes = [m for m in MODES if any(m in found[d] for d in dopings)]
    floor = args.phi_floor if args.at == "long" else 0.0

    data = {}
    for key in dopings:
        for mode in modes:
            if mode in found[key]:
                data[key, mode] = curve(found[key][mode][1], mode, args)

    # Colour is the *doping*, marker is the run: L=8 N_e=50 and L=12 N_e=112 are the
    # same doping to three decimals (delta = 0.219 and 0.222), and what the pair is
    # here to show is the finite-size comparison at that doping.  Giving them one
    # colour and two markers puts that comparison in front of the eye; giving them two
    # colours would hide it among the other dopings.
    delta_of = lambda key: round(1.0 - key[1] / key[0] ** 2, 2)
    deltas = sorted({delta_of(k) for k in dopings})
    palette = cat_colors(len(deltas))
    colour_of = {k: palette[deltas.index(delta_of(k))] for k in dopings}
    marker_of = {}
    for d in deltas:
        for i, k in enumerate([k for k in dopings if delta_of(k) == d]):
            marker_of[k] = MARKERS[i % len(MARKERS)]
    fig, axes = plt.subplots(len(ROWS), len(modes), squeeze=False,
                             figsize=(5.4 * len(modes), 3.5 * len(ROWS)),
                             layout="constrained", facecolor=SURFACE)
    no_order = 0
    for r, (keys, row_title) in enumerate(ROWS):
        for m, mode in enumerate(modes):
            ax = axes[r][m]
            for k, key in enumerate(dopings):
                if (key, mode) not in data:
                    continue
                L, Ne = key
                x, value, error, base, seen, _ = data[key, mode]
                label = rf"$L={L}$, $N_e={Ne}$  ($\delta={1.0 - Ne / L ** 2:.3f}$)"
                for j, c in enumerate(keys):
                    y, e = value[c], error[c]
                    ax.errorbar(x, y, yerr=e, color=colour_of[key], lw=1.7,
                                ls="-" if j == 0 else (0, (4, 2)),
                                marker=marker_of[key], ms=6.5, mew=1.3,
                                capsize=3, elinewidth=1.1,
                                # one legend for the figure, in the first panel: the curves
                                # are the same dopings in every panel, and the row title
                                # already says which line style is which p component
                                label=label if (r, m, j) == (0, 0, 0) else None)
                    # the baseline point drawn hollow over its own marker: the two columns
                    # meet there because it is literally one file, not because they agree
                    ax.plot(x[base], y[base], ls="none", marker=marker_of[key],
                            ms=6.5, mfc=SURFACE, mec=colour_of[key], mew=1.3, zorder=5)
                    # measured, but <C_p> came out non-positive: no order, not no run.
                    # It is marked on the floor line -- but only when there is one: with
                    # the cut at zero there is no height to put it at that is not itself
                    # a reading of Phi, so the point is simply left out
                    gone = seen & ~np.isfinite(y)
                    no_order += int(gone.sum())
                    if floor > 0:
                        ax.plot(x[gone], np.full(gone.sum(), floor), ls="none", marker="x",
                                ms=5.5, mew=1.3, color=colour_of[key], alpha=0.85, zorder=4)
            if floor > 0:
                ax.axhline(floor, color=INK_MUTED, lw=1.0, ls=(0, (2, 3)))
            else:
                ax.axhline(0, color=GRID, lw=1.2)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.set_title(row_title + "   |   " + MODES[mode][2],
                         fontsize=9.5, color=INK, pad=6)
            if r == len(ROWS) - 1:
                ax.set_xlabel(MODES[mode][1])
            if m == 0:
                ax.set_ylabel(AT[args.at][0])
            style(ax)

    # one y scale, so the controls are read against d rather than magnified into a signal
    # of their own.  The bottom is *not* the floor: a control channel lives below it by
    # construction, so starting the axis there cuts off the very points the s and p rows
    # exist to show, and leaves them as a row of arrows along the bottom edge.  Phi is
    # the square root of a positive <C_p>, so no value is below zero and a small strip
    # under it is enough to show the floor crosses and a bar on its way down.
    #
    # The top is taken from the points rather than from matplotlib's autoscale, which
    # would hand the whole figure to a single bar: a control channel can come back with
    # sigma an order of magnitude over its own value -- that bar says the point is noise,
    # not that Phi reaches there -- so an error bar is only allowed to set the scale as
    # far as its own value. The bars themselves are drawn in full; they just run off.
    def extent(ax_keys):
        top = 0.0
        for (key, mode), (x, value, error, base, seen, _) in data.items():
            if mode not in modes:
                continue
            for c in ax_keys:
                v, e = value[c], np.nan_to_num(error[c])
                ok = np.isfinite(v)
                top = max([top, *(v[ok] + np.minimum(e[ok], v[ok]))])
        return top * 1.12 if top > 0 else 1.0

    if args.share == "all":
        groups = [(axes.ravel().tolist(), [k for row in ROWS for k in row[0]])]
    elif args.share == "row":
        groups = [(list(axes[r]), ROWS[r][0]) for r in range(len(ROWS))]
    else:
        groups = []
    for group, ax_keys in groups:
        hi = extent(ax_keys)
        for ax in group:
            # one bottom for the whole group, not each axis's own autoscale: the point
            # of --share is that every panel is on one scale, and Phi >= 0 means the
            # strip below zero only ever has to hold the floor crosses.  The bars that
            # reach past it run off, as the ones past `hi` already do
            # ... and with no floor the axis starts at zero: a negative Phi is not a
            # reading, so the part of an error bar that reaches under it is cut off there
            ax.set_ylim(-0.04 * hi if floor > 0 else 0.0, hi)

    legend(axes[0][0], loc="upper left", ncol=1)

    chains = {found[key][mode][1]["N_mc_measure"] for key in dopings
              for mode in modes if mode in found[key]}
    # how many far shells went into each drawn point's Phi, per run.  Two runs on
    # different lattices have different numbers of |r| >= L/2 shells to begin with --
    # that is the lattice and not the measurement, and is nothing to warn about.  What
    # does need saying is ONE run whose own points disagree: there a `cheap` pair map
    # sits beside a full one and the curve joins points that are not the same average,
    # which no marker shows.
    per_run = {key: sorted({int(n) for n in sh[seen]})
               for (key, mode), (*_, seen, sh) in data.items()
               if mode in modes and seen.any()}
    mixed_run = any(len(c) > 1 for c in per_run.values())
    counts = sorted({n for c in per_run.values() for n in c})
    fig.suptitle(
        f"{len(dopings)} doping(s) x {len(modes)} coupling(s)   |   " + AT[args.at][2]
        + rf",  $C_p = {args.cp_factor:g}P(\mathbf{{r}})$, {args.pair}"
        + ("" if not (floor > 0) else
           f"   |   dotted line = the no-order floor $\\Phi = {floor:g}$")
        + ("" if not no_order else
           (f"   |   x on that line = measured, $\\langle C_p\\rangle \\leq 0$: no order "
            f"({no_order} point(s))" if floor > 0 else
            f"   |   cut at $\\Phi = 0$: {no_order} measured point(s) whose "
            f"$\\langle C_p\\rangle \\leq 0$ have no $\\Phi$ and are not drawn"))
        + exact_note(args)
        + ("   |   hollow marker = the $V = V^d = 0$ baseline, one shared file in both columns"
           if len(modes) > 1 else
           "   |   hollow marker = the baseline, every coupling off")
        + ("   |   " + ", ".join(f"{c} chains per point" for c in sorted(chains)))
        + ("" if not counts else
           (f"   |   averaged over {counts[0]}-{counts[-1]} far shells, NOT the same "
            "average at every point of a run: a `cheap` pair map reaches fewer of them"
            if mixed_run else
            "   |   averaged over "
            + ", ".join(f"{c[0]} far shells ($L={L}$)" for (L, Ne), c
                        in sorted(per_run.items(), key=lambda kv: kv[0]))
            if len(counts) > 1 else
            f"   |   averaged over {counts[0]} far shells")),
        fontsize=8.5, color=INK_MUTED, y=1.0 + 2.5 / fig.get_figheight() / 10)

    # the optimization curves of every run drawn, ahead of the Phi page: whether a point
    # converged is read before what it pairs like.  They are drawn by plot_curves.py
    # itself, through summary_pdf.py's collector, so there is one implementation of the
    # page and this only says which runs to ask for and where to put them.
    pages = []
    if args.curves:
        import plot_curves
        import summary_pdf
        dirs = {"--states": args.states, "--results": args.results}
        seen_runs = []
        for key in dopings:
            for mode in modes:
                if mode in found[key]:
                    seen_runs.append((key, mode, found[key][mode][0]))
        for key, mode, run_dir in seen_runs:
            print(f"curves: {run_dir.name}")
            # --no-varmap: the converged variance of every run goes on one axes
            # below, which is the comparison this figure is for
            figs = summary_pdf.figures_of(
                plot_curves, run_dir.name,
                ["--all_systems", "--no-varmap", "--ncols", str(args.curves_ncols)]
                + (["--systems", *args.curves_systems] if args.curves_systems else []),
                dirs)
            # a --png suffix per figure: without one they would all be written to the
            # Phi page's own file name
            pages += [(f"curves [{run_dir.name}]", f, f"_curves{len(pages) + i}")
                      for i, f in enumerate(figs)]
            # the flux runs warm-started from this sweep, right after its own page
            flux = (flux_curves_page(args, key, run_dir,
                                     json.loads((run_dir / "foundation.json").read_text()))
                    if mode == "U" else None)
            if flux is not None:
                pages.append((f"flux curves [{run_dir.name}]", flux,
                              f"_fluxcurves{len(pages)}"))

        variance = variance_page(found, dopings, modes, args, colour_of, marker_of)
        if variance is None:
            print("no variance page: no run laid out on a single coupling")
        else:
            pages.append(("variance", variance, "_variance"))

    # the map pages: the same dopings and couplings as maps rather than as one number each
    pages += [("phi", fig, "")]
    if args.gap and "U" in modes:
        page = gap_page(found, dopings, args, colour_of, marker_of)
        if page is not None:
            pages.append(("gap", page, "_gap"))
    for quantity, name, flag, suffix in MAP_PAGES:
        if not getattr(args, flag):
            continue
        sheet = map_sheet(found, dopings, modes, args, quantity)
        if sheet is None:
            print(f"no {name} page: no run has the files it needs yet")
        else:
            pages.append((name, sheet, suffix))

    # n(k) last: the correlation sheets say what the state looks like in real space,
    # and this one says what is left of the Fermi surface while they do
    if args.nk_maps:
        sheet = nk_sheet(found, dopings, modes, args)
        if sheet is None:
            print("no n(k) page: every run's pair map is `cheap`, and n(k) needs the "
                  "full one (re-measure with --measure_only pair --no-pair_cheap)")
        else:
            pages.append(("n(k) maps", sheet, "_nk"))

    # last: the sweep says what the state looks like, this says what it does under a
    # twist.  It is read after Phi, never instead of it.
    if args.stiffness:
        page = stiffness_page(args)
        if page is not None:
            pages.append((f"stiffness [{args.stiffness_figure}]", page, "_stiffness"))

    # the last word: the three numbers together, after every page that justifies them
    if args.highlights:
        page = highlights_page(data, dopings, modes, args, colour_of, marker_of, found)
        if page is not None:
            pages.append(("highlights", page, "_highlights"))

    # and the two temperatures those numbers imply, which is the reason for measuring
    # both of them: neither the gap nor the stiffness alone says where T_c is highest
    if args.two_scales:
        page = two_scales_page(data, dopings, modes, args, colour_of, marker_of, found)
        if page is not None:
            pages.append(("two scales", page, "_two_scales"))

    # n_d and S(pi, pi) of the full S.S: what the pairing does to the local moment and to the
    # spin response, per lattice of the U sweep
    if args.spin_docc and "U" in modes:
        own = {k: found[k]["U"][:2] for k in dopings if "U" in found[k]}
        page = spin_docc_page(args, own)
        if page is not None:
            pages.append(("n_d, S(pi,pi)", page, "_spin_docc"))

    args.outdir.mkdir(parents=True, exist_ok=True)
    # the V and V^d columns are one figure and keep the historic name; any other sweep
    # is a different figure and must not be written over it
    tag = "V" if {"V", "Vd"} & set(modes) else "_".join(modes)
    out = args.out or args.outdir / f"summary_{tag}{_geometry_suffix(args)}.pdf"
    with PdfPages(out) as pdf:
        for _, page, _ in pages:
            pdf.savefig(page, dpi=args.dpi, facecolor=SURFACE, bbox_inches="tight")
    print(f"-> {out}  ({len(pages)} page(s): {', '.join(n for n, _, _ in pages)})")
    if args.png:
        for _, page, suffix in pages:
            png = out.with_name(out.stem + suffix + ".png")
            page.savefig(png, dpi=args.dpi, facecolor=SURFACE, bbox_inches="tight")
            print(f"-> {png}")
    if not args.keep_open:
        for _, page, _ in pages:
            plt.close(page)

    for key in dopings:
        L, Ne = key
        print(f"L={L}, Ne={Ne}  (delta={1.0 - Ne / L ** 2:.3f})")
        for mode in modes:
            if (key, mode) not in data:
                print(f"  {mode:2s}: no run")
                continue
            x, value, error, base, seen, shells = data[key, mode]
            print(f"  {mode:2s}: {int(seen.sum())}/{x.size} points measured, "
                  f"Phi over {sorted(set(shells[seen].tolist()))} far shell(s)")
            for i in np.argsort(x):
                if not seen[i]:
                    continue
                cells = "  ".join(
                    f"{c}=" + ("  none  " if not np.isfinite(value[c][i])
                               else f"{value[c][i]:.4f}+-{error[c][i]:.4f}")
                    for c in [k for row in ROWS for k in row[0]])
                print(f"    |{MODES[mode][0]}|={x[i]:.1f}{'  (baseline)' if base[i] else '':12s}"
                      f"  {cells}")
    return out


if __name__ == "__main__":
    main(build_args().parse_args())
