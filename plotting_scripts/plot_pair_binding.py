#!/usr/bin/env python
# --------------------------------------------------------------------------- #
# A copy of ~/FH+V_AFQMC/fNQS/plotting_scripts/plot_pair_binding.py, taken on 2026-12-14, so
# that this directory draws its own figures without that tree on sys.path.  Here
# the scripts' HERE is fNQS_twists/ -- its own states/, results/ and figures/ --
# and HERE.parent is Tachys/, which carries plotstyle.py and NQS/plot_nqs.py.
# The two copies are independent from here on: a change wanted in both has to be
# made in both.
# --------------------------------------------------------------------------- #
"""Do the two dopant holes bind, and which correlation says so?

A pair correlation that saturates (``plot_pairing_map.py``) is the order parameter
of a superconductor.  Binding is a different question, about the spectrum of a
*single* pair:

    E_b = E(N-2) + E(N) - 2 E(N-1) < 0,

and the point of this page is which snapshot observable follows that sign.  The
answer, on the two-leg ladder where E_b can be tuned through zero in both
directions, is that the raw hole-hole g^(2) does not -- it is set by the
doublon-holon fluctuations and by the size of the box -- while the *pair size*
and the *bunching ratio* do.  This draws those quantities for an 8x8 run, as
closely as a torus at a single doping allows.

Everything here is a difference between particle-number sectors at the same
Hamiltonian, so it needs three foundation runs over the same sweep:

    N   = L*L   the half-filled reference   (--reference)
    N-1             one hole, for E_b and the bunching ratio  (--one_hole)
    N-2             the two-hole state this page is about     (--run)

with N-1 optional: without it there is no E_b and no R(l), and the pair size and
the relative wavefunction are drawn on their own.  A run without the half-filled
reference draws nothing at all: every quantity below is the two-hole state minus
that reference, and there is no substitute for it.

The quantities, all from `nn` (<n_i n_j> and <n_i> on the site-pair grid) and the
per-system energy curves:

  * |Phi(R)|^2 = [<q_i q_j>_{N-2} - <q_i q_j>_N] / norm, q_i = 1 - n_i, the
    relative coordinate of the dopant pair with the centre of mass integrated
    out.  q counts the *net* hole, so a virtual doublon-holon pair carries q = 0
    and drops out; this is why it is read off <n n> rather than off `nhnh`.
  * |Phi(R)|^2 / |Phi_indep(R)|^2, against two independent dopants with the same
    density profile, rho_i = <q_i>_{N-2} - <q_i>_N.  This is the g^(2) of the
    page, and the one quantity here that is *not* expected to follow E_b.
  * the pair size: the rms separation over |R| >= 2, as a ratio to the
    uncorrelated value, which is what takes the box out of it.  The separations
    below 2 are left out because that is where each dopant's own neutral cloud
    sits.  The ladder averages the column distance Dx, with its other, periodic
    axis summed over; on a torus whose axes are the same that throws away half
    the geometry, so the default here is the minimum-image |R| and --moment
    column is the ladder's own convention.
  * the bunching ratio R(l = L/2): the dopant charge variance in a strip of l
    columns, two holes against twice one hole.  Independent dopants give 1.

On a periodic 8x8 no separation exceeds |R| = 4 sqrt(2), so a pair that is loose
on this lattice cannot be told from an unbound one -- the ladder paper makes the
same point for L = 24 and |E_b| < 0.015.  The free-fermion reference
lines of the ladder figures are not drawn: there the box is a 2 x L strip with
open ends, here it is a torus, and the uncorrelated value (1 for both ratios) is
the reference that survives the change.

    python plot_pair_binding.py --run '*Ne62*'
    python plot_pair_binding.py --run '*Ne62*' --points '0,0 -0.5,0 0.5,0'
"""
import argparse
import fnmatch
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
sys.path.insert(0, str(HERE.parent / "NQS"))
from matplotlib.colors import BoundaryNorm, LogNorm
from matplotlib.ticker import FuncFormatter

from plotstyle import (DIV, GRID, INK, INK_MUTED, SEQ, SEQ_HI, SURFACE, cat_colors,
                       legend, style, style_colorbar)
from plot_nqs import Run, centered, shell_profile, shell_table, translational_map
from plot_curves import converged
from plot_pairing_map import panel
from sweep_layout import cell_of, find_run, grid_shape, sweep_axes

#: the couplings a system is identified by across the three runs.  The sectors differ in
#: electron number, so their stems differ; what has to match is the Hamiltonian.
KEYS = ("tprime", "tn", "V", "Vd")


def build_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--states", type=Path, default=HERE / "states")
    p.add_argument("--results", type=Path, default=HERE / "results")
    p.add_argument("--run", default="*Ne62*", metavar="PATTERN",
                   help="the two-hole foundation run (default: the newest Ne = L*L - 2 one)")
    p.add_argument("--reference", default=None, metavar="PATTERN",
                   help="the half-filled run the sectors are subtracted against (default: the "
                        "newest run of the same mode at Ne = L*L)")
    p.add_argument("--one_hole", default=None, metavar="PATTERN",
                   help="the one-hole run, which E_b and R(l) need (default: the newest run of "
                        "the same mode at Ne = L*L - 1, if there is one)")
    p.add_argument("--window", type=int, default=200,
                   help="steps at the end of each energy curve E(N) averages over (default: 200)")
    p.add_argument("--ell", type=int, default=0,
                   help="width in columns of the bunching window (default: L/2)")
    p.add_argument("--moment", choices=("radial", "column"), default="radial",
                   help="the separation the pair size averages: 'radial' the minimum-image |R| "
                        "of the square torus, 'column' the ladder's |Dx| with the other axis "
                        "summed over (default: radial)")
    p.add_argument("--dx_min", type=float, default=2.0,
                   help="smallest separation the pair size averages over; below this sits each "
                        "dopant's own doublon-holon cloud (default: 2)")
    # one quoted string rather than nargs="+": a point like -0.2,-0.2 begins with a dash,
    # which argparse reads as an option name however the list is spelled
    p.add_argument("--points", default=None, metavar="'A,B A,B ...'",
                   help="the parameter points drawn as maps and radial profiles, as 'x,y' in the "
                        "swept couplings, all in one quoted argument, e.g. "
                        "--points '0,0 -0.5,0.5' (default: the zero-coupling point, the ends of "
                        "each axis through it and two corners)")
    p.add_argument("--annotate", action=argparse.BooleanOptionalAction, default=None,
                   help="print the value in every cell of the displacement maps (default: only "
                        "while the panels are wide enough to read them)")
    p.add_argument("--levels", type=int, default=9, metavar="N",
                   help="colour the displacement maps in N discrete steps instead of a "
                        "continuous scale (default: 9; 0 for continuous).  A step wider than "
                        "the noise is what keeps the residual scatter from reading as "
                        "structure; the panels of a row share one scale, so they also become "
                        "comparable with each other")
    p.add_argument("--clip", type=float, default=98.0, metavar="PCT",
                   help="percentile of the values that sets the end of that shared scale, so "
                        "that one outlying cell cannot stretch it and flatten everything else "
                        "(default: 98; 100 for the full range)")
    p.add_argument("--symmetrize", action=argparse.BooleanOptionalAction, default=True,
                   help="average |Phi(R)|^2 and its reference over the eight rotations and "
                        "reflections of the square lattice, which the Hamiltonian is invariant "
                        "under (default: on).  --no-symmetrize draws the raw displacements, "
                        "which is where a spontaneously broken x/y symmetry would show")
    p.add_argument("--smooth", action=argparse.BooleanOptionalAction, default=True,
                   help="interpolate the plane panels between their parameter points (default: on)")
    p.add_argument("--keep_open", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--png", action=argparse.BooleanOptionalAction, default=True,
                   help="also write this figure as its own PNG (default: on)")
    p.add_argument("--outdir", type=Path, default=HERE / "figures")
    p.add_argument("--dpi", type=int, default=200)
    return p


# --- the three sectors ---------------------------------------------------------------------

def key_of(system):
    return tuple(round(float(system[field]), 6) for field in KEYS)


def ne_of(manifest):
    """the electron number of a foundation run, which only its stems carry"""
    stem = manifest["systems"][0]["stem"]
    return int(next(part[2:] for part in stem.split("_") if part.startswith("Ne")))


class Sector:
    """one foundation run read as a particle-number sector: its systems by coupling.

    The three sectors of a binding calculation are three separate runs that sweep the
    same couplings at different fillings, so a point is looked up by what defines its
    Hamiltonian rather than by the stem, which carries Ne."""

    def __init__(self, model_dir, manifest, results, states):
        self.dir, self.manifest = model_dir, manifest
        self.results, self.states = results, states
        self.systems = {key_of(s): s for s in manifest["systems"]}
        self.Ne = ne_of(manifest)

    def run(self, key):
        return Run(self.systems[key]["stem"], self.results, self.states)

    def has(self, key, name="nn"):
        return key in self.systems and self.run(key).has(name)

    def energy(self, key, window):
        """E of one system, as a total rather than per site: what E_b adds up"""
        system = self.systems.get(key)
        if system is None:
            return np.nan
        path = self.dir / system["energy_file"]
        if not path.exists():
            return np.nan
        curve = np.load(path)
        if curve.ndim != 2 or len(curve) == 0:
            return np.nan
        mean, _ = converged(curve[:, 1], window)
        return mean * Run(system["stem"], self.results, self.states).L ** 2


def find_sector(states, results, mode, ne, pattern, what):
    """the foundation run of `mode` at electron number `ne`, or None.

    Several runs of one mode and filling can exist (a sweep redone at a bigger budget);
    the newest is taken, which is how `sweep_layout.find_run` picks as well."""
    hits = []
    for path in sorted(states.glob("fNQS_*/foundation.json")):
        if pattern and not (fnmatch.fnmatch(path.parent.name, pattern)
                            or fnmatch.fnmatch(path.parent.name, f"*{pattern}*")):
            continue
        manifest = json.loads(path.read_text())
        if manifest.get("mode") != mode or ne_of(manifest) != ne:
            continue
        hits.append(Sector(path.parent, manifest, results, states))
    if not hits:
        print(f"  no {what} run: mode {mode!r} at Ne = {ne} in {states}"
              + (f" matching {pattern!r}" if pattern else ""))
        return None
    return hits[-1]


# --- the pair, from the difference of two sectors ------------------------------------------

def qq_map(run):
    """<q_i q_{i+R}>(R) and its error on the uncentered (L, L) displacement grid.

    q_i = 1 - n_i is the *net* hole: it is -1 on a doublon, so a virtual doublon-holon
    pair contributes nothing and the dopants are what is left.  <q q> follows from the
    density correlator alone, <q_i q_j> = 1 - <n_i> - <n_j> + <n_i n_j>, which is why
    this page needs no hole or doublon file of its own."""
    res, var = run.array("nn")
    n_ij = res[..., 0]
    n_i = res[..., 1]
    n_j = np.transpose(n_i, (2, 3, 0, 1))
    return translational_map(1.0 - n_i - n_j + n_ij), run.err(translational_map(var[..., 0]))


def q_density(run):
    """<q_i> = 1 - <n_i> on the (L, L) site grid"""
    res, _ = run.array("nn")
    return 1.0 - res[:, :, 0, 0, 1]


def blank_origin(m):
    """R = 0 is the on-site term, not a pair at a distance; it never enters anything here"""
    m = np.array(m, dtype=float)
    m[0, 0] = np.nan
    return m


#: the point group of the square lattice, C4v, as permutations of a displacement
#: ``(Rx, Ry)``: the identity, the three rotations, and the four reflections.  Written
#: as index maps on the *uncentered* periodic grid, where ``-R`` is ``(L - R) % L``.
def _orbit(L):
    a = np.arange(L)
    A, B = np.meshgrid(a, a, indexing="ij")
    mA, mB = (-A) % L, (-B) % L
    return [(A, B), (mB, A), (mA, mB), (B, mA),          # 1, C4, C2, C4^3
            (B, A), (mA, B), (mB, mA), (A, mB)]          # the four mirrors


def symmetrize(m, how="mean"):
    """average a displacement map over the eight symmetries of the square lattice.

    The Hamiltonians this page draws -- t, t', t_n on a square torus -- are invariant
    under the 90 degree rotations and the reflections, so the eight displacements of an
    orbit measure one number.  Averaging them is therefore exact for the quantity and
    worth up to a factor sqrt(8) in the noise, which is what makes a map of a two-dopant
    difference readable at all.

    It is NOT free of assumptions: a state that *spontaneously* breaks the symmetry --
    stripes picking an axis, a d-wave pair picking a sign between x and y -- has that
    broken symmetry averaged away here, and the raw map is the only place it shows.
    ``--no-symmetrize`` keeps the raw map for exactly that reason, and the difference
    between the two is itself the measurement of whether the state breaks it.

    ``how="err"`` averages error bars instead: the eight cells come from one set of
    samples and are correlated, so they are averaged without the sqrt(8) that
    independent bars would earn.  That overstates the bar rather than hiding anything,
    as everywhere else on this page.

    A normalised weight stays normalised: the orbit is a permutation of the grid, so
    the sum over R is unchanged.  NaN at R = 0 maps to itself and stays NaN.
    """
    if m is None:
        return None
    m = np.asarray(m, dtype=float)
    stack = np.stack([m[i, j] for i, j in _orbit(m.shape[0])])
    # plain mean, not nanmean: a cell whose symmetry partner was not measured has no
    # average to take, and a NaN there is the honest answer
    return np.mean(stack, axis=0)


def pair_weight(doped, ref):
    """(|Phi(R)|^2, its error) of the dopant pair, or (None, None).

    The difference of the two sectors' <q q> is the correlation the two dopants carry
    and nothing else: the half-filled background, doublon-holon cloud included, is the
    same in both and cancels.  Normalising it to sum to one over R != 0 makes it the
    distribution of the relative coordinate, which is what |Phi|^2 means here.

    A difference whose total weight is not positive is not a pair distribution at all --
    the two states have not been measured to the same precision, or the run is not
    converged -- and those points are left blank rather than normalised into a shape."""
    a, a_err = qq_map(doped)
    b, b_err = qq_map(ref)
    m, err = blank_origin(a - b), np.hypot(a_err, b_err)
    total = np.nansum(m)
    if not np.isfinite(total) or total <= 0:
        return None, None
    return m / total, blank_origin(err) / total


def independent_weight(doped, ref):
    """|Phi_indep(R)|^2: two dopants with the same density profile and no correlation.

    rho_i = <q_i>_{N-2} - <q_i>_N is the dopant density, which sums to 2; the pair
    distribution of two independent ones is rho_i rho_j / 2.  On a torus with a uniform
    state this is flat, and the ratio to it is the hole-hole g^(2) of the two dopants."""
    rho = q_density(doped) - q_density(ref)
    m = blank_origin(translational_map(0.5 * rho[:, :, None, None] * rho[None, None, :, :]))
    total = np.nansum(m)
    if not np.isfinite(total) or total == 0:
        return None
    return m / total


def distances(L, kind):
    """the separation of every displacement cell, on the uncentered (L, L) grid.

    'column' is the ladder's |Dx|, the distance along the open axis with the rungs summed
    over.  On a torus whose two axes are the same that choice throws half the geometry
    away and leaves L/2 + 1 = 5 values to average over, so 'radial' -- the minimum-image
    |R| -- is the default here: it is the same quantity the ladder means by the size of
    the pair, read on a lattice where no axis is special.  The minimum image is taken on
    the uncentered grid, so each displacement is counted once; centring first would put
    L/2 on both edges and double it."""
    rx = np.minimum(np.arange(L), L - np.arange(L))
    dx = np.repeat(rx[:, None], L, axis=1)
    if kind == "column":
        return dx.astype(float)
    return np.hypot(dx, dx.T).astype(float)


def rms(dist, weight, d_min):
    """sqrt(<d^2>) over the cells at d >= d_min, or nan where they carry no weight"""
    keep = (dist >= d_min) & np.isfinite(weight)
    w = np.asarray(weight)[keep]
    total = float(w.sum())
    if not np.isfinite(total) or total <= 0:
        return np.nan
    return float(np.sqrt((dist[keep] ** 2 * w).sum() / total))


def pair_size(phi2, kind, d_min):
    """the pair size as a ratio to the uncorrelated value.

    The absolute rms separation is mostly the box: on L = 8 two uncorrelated holes are
    already about 3 lattice spacings apart and no pair on this lattice can be much
    smaller than one.  The ratio is what says the pair is tighter than no correlation at
    all, and it is the quantity the ladder figures compare across lattice sizes.  The
    uncorrelated reference is the same average with every displacement equally likely,
    which on a torus is exactly flat."""
    dist = distances(phi2.shape[0], kind)
    free = np.ones_like(dist)
    free[0, 0] = np.nan                          # R = 0 is not a pair at a distance
    size = rms(dist, phi2, d_min)
    return size / rms(dist, free, d_min) if np.isfinite(size) else np.nan


# --- the charge variance in a window -------------------------------------------------------

def window_variance(run, ell):
    """sum over window positions of Var(N_l), N_l the charge in a strip of l columns.

    Var(N_l) = sum_{i,j in window} [<n_i n_j> - <n_i><n_j>], and the i = j term is the
    on-site variance: the stored correlator is sampled as n_i n_j, so its diagonal is
    <n_i^2> = <n_i> + 2<d_i> already and needs no doublon correction added by hand.

    Every window position is summed over, as on the ladder: one strip of a torus is as
    good as any other and averaging them is what the ladder's open chain cannot do."""
    res, _ = run.array("nn")
    L = run.L
    n_i = res[:, :, 0, 0, 1]
    cov = res[..., 0] - n_i[:, :, None, None] * n_i[None, None, :, :]
    rows = np.arange(L)
    total = 0.0
    for x0 in range(L):
        cols = (x0 + np.arange(ell)) % L
        total += float(cov[np.ix_(cols, rows, cols, rows)].sum())
    return total


def bunching_ratio(doped, one_hole, ref, ell):
    """R(l): the dopant charge variance of two holes against twice that of one hole.

    Subtracting the half-filled state leaves the variance the dopants carry; two
    independent ones carry twice one, so R = 1 is no correlation, R > 1 is charge moving
    in units of two -- a pair crossing the window edge together -- and R < 1 is the
    dopants keeping apart."""
    v2 = window_variance(doped, ell) - window_variance(ref, ell)
    v1 = window_variance(one_hole, ell) - window_variance(ref, ell)
    return np.nan if v1 == 0 else v2 / (2.0 * v1)


# --- drawing -------------------------------------------------------------------------------

def displacement_map(fig, cell, m, title, cmap, centre, span, fmt="{:+.3f}", label=None,
                     annotate=True, norm=None, cb_fmt=None):
    """one |Phi(R)|^2-style map, R = 0 at the middle and marked.

    `centre` is the value the colour scale is symmetric about: zero for a weight, one for
    a ratio against the independent pair, where the whole question is which side of it a
    cell sits on.  `norm` replaces that linear scale outright -- the ratio panels use a
    log one, where "twice the independent pair" and "half of it" are the same distance
    from the centre, which a linear scale cannot do."""
    ax = fig.add_subplot(cell)
    m = centered(m)
    Rx, Ry = (np.array(m.shape) - 1) // 2
    scale = {"norm": norm} if norm is not None else {"vmin": centre - span,
                                                     "vmax": centre + span}
    im = ax.imshow(m.T, cmap=cmap, origin="lower", **scale,
                   interpolation="nearest", extent=[-Rx - .5, Rx + .5, -Ry - .5, Ry + .5])
    for (a, b), v in np.ndenumerate(m):
        if annotate and np.isfinite(v):
            r, g, bl, _ = im.cmap(im.norm(v))
            ax.text(a - Rx, b - Ry, fmt.format(v).replace("0.", "."), ha="center", va="center",
                    fontsize=5.6,
                    color=INK if 0.2126 * r + 0.7152 * g + 0.0722 * bl > 0.55 else SURFACE)
    ax.plot(0, 0, marker="x", color=INK, ms=7, mew=1.6)
    ax.set_xticks(range(-Rx, Rx + 1)), ax.set_yticks(range(-Ry, Ry + 1))
    ax.set_xlabel("$R_x$"), ax.set_ylabel("$R_y$")
    ax.xaxis.label.set_color(INK_MUTED), ax.yaxis.label.set_color(INK_MUTED)
    ax.set_title(title, fontsize=8.5, color=INK, pad=5)
    ax.tick_params(colors=INK_MUTED, labelsize=7)
    ax.grid(False)
    cb = style_colorbar(fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03))
    if cb_fmt:
        # a stepped scale puts its own boundaries on the bar, and those are arbitrary
        # numbers: without this they print to five decimals and read as noise themselves
        cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: cb_fmt.format(v)))
    if label:
        cb.set_label(label, color=INK_MUTED, fontsize=8.5)
    return ax


def choose_points(x_axis, y_axis, requested):
    """[(i, j, label)] of the parameter points that get a map and a radial profile.

    121 points cannot each have a map, so the default is the shape of the sweep rather
    than a sample of it: the zero-coupling point the rest is a change from, the end of
    each axis through it, and the two corners where both are turned on together."""
    xs, ys = x_axis[2], (y_axis[2] if y_axis else [None])

    def nearest(values, want):
        return int(np.argmin([abs(float(v) - want) for v in values])) if values[0] is not None else 0

    if requested:
        out = []
        for text in requested.split():
            parts = [float(v) for v in text.replace("(", "").replace(")", "").split(",")]
            i = nearest(xs, parts[0])
            j = nearest(ys, parts[1]) if (y_axis and len(parts) > 1) else 0
            out.append((i, j))
    else:
        i0, j0 = nearest(xs, 0.0), nearest(ys, 0.0)
        out = [(i0, j0), (0, j0), (len(xs) - 1, j0)]
        if y_axis:
            out += [(i0, 0), (i0, len(ys) - 1), (0, 0), (len(xs) - 1, len(ys) - 1)]
    seen, picked = set(), []
    for i, j in out:
        if (i, j) not in seen:
            seen.add((i, j))
            label = f"{x_axis[1]} = {xs[i]:g}"
            if y_axis:
                label += f", {y_axis[1]} = {ys[j]:g}"
            picked.append((i, j, label))
    return picked


def radial_panel(ax, dist, phi2, err, dist_free, free, title, show_ylabel, show_xlabel):
    """|Phi(|R|)|^2 by shell, with the independent pair as the reference it is read against"""
    ax.errorbar(dist, np.abs(phi2), yerr=err, ls="none", marker="o", ms=4.5, mfc=SURFACE,
                mec=cat_colors(2)[0], mew=1.3, color=cat_colors(2)[0], capsize=0, elinewidth=0.9,
                label=r"$|\Phi(R)|^2$")
    ax.plot(dist, np.abs(phi2), color=cat_colors(2)[0], lw=1.0, alpha=0.5)
    if free is not None:
        ax.plot(dist_free, free, ls="none", marker=".", ms=5, color=INK_MUTED,
                label=r"$|\Phi_{\mathrm{indep}}(R)|^2$")
    ax.set_yscale("log")
    ax.set_title(title, fontsize=8.5, color=INK, pad=4)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7)
    if show_ylabel:
        ax.set_ylabel(r"$|\Phi(R)|^2$", fontsize=8.5)
    else:
        ax.tick_params(labelleft=False)
    if show_xlabel:
        ax.set_xlabel(r"$|R|$", fontsize=8.5)
    style(ax)


def scatter_panel(ax, eb, values, colour_by, label, reference, cb_label, fig):
    """one binding-energy proxy against E_b, a marker per parameter point.

    The ladder figure gives each point its own colour because it has a dozen; a plane has
    121, so the colour carries the first swept parameter instead and the question the
    panel answers is whether the cloud leaves the uncorrelated line as E_b goes negative."""
    good = np.isfinite(eb) & np.isfinite(values)
    sc = ax.scatter(eb[good], values[good], c=colour_by[good], cmap=SEQ_HI, s=26,
                    edgecolor=SURFACE, linewidth=0.4, zorder=3)
    ax.axhline(reference, color=INK_MUTED, lw=1.0, ls=(0, (2, 3)))
    ax.axvline(0.0, color=INK, lw=1.0)
    ax.set_xlabel(r"$E_b = E(N-2) + E(N) - 2E(N-1)$   $[t]$", fontsize=9)
    ax.set_ylabel(label, fontsize=9)
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    style(ax)
    cb = style_colorbar(fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.03))
    cb.set_label(cb_label, color=INK_MUTED, fontsize=9)


def main(args):
    model_dir, manifest = find_run(args.states, args.run)
    systems = manifest["systems"]
    L = Run(systems[0]["stem"], args.results, args.states).L
    doped = Sector(model_dir, manifest, args.results, args.states)
    if doped.Ne != L * L - 2:
        raise SystemExit(f"{model_dir.name} has Ne = {doped.Ne}, not {L * L - 2}: this page is "
                         f"the two-hole sector of an {L}x{L} lattice")
    mode = manifest.get("mode", "run")
    ref = find_sector(args.states, args.results, mode, L * L, args.reference, "half-filled")
    if ref is None:
        raise SystemExit(f"no half-filled (Ne = {L * L}) {mode} run to subtract: every quantity "
                         f"on this page is the two-hole state minus that reference")
    one = find_sector(args.states, args.results, mode, L * L - 1, args.one_hole, "one-hole")
    ell = args.ell or max(1, L // 2)

    x_axis, y_axis = grid_shape(sweep_axes(systems))
    if x_axis is None:
        raise SystemExit(f"{model_dir.name} sweeps nothing; there is no axis to map")
    xs = x_axis[2]
    ys = y_axis[2] if y_axis else [None]
    shape = (len(ys), len(xs))

    maps = {k: np.full(shape, np.nan) for k in ("size", "bunch", "eb", "g2")}
    touched = np.zeros(shape, dtype=bool)
    weights, errors, indep = {}, {}, {}
    done, missing = 0, 0

    for s in systems:
        key = key_of(s)
        i, j = cell_of(s, x_axis, y_axis)
        if not (doped.has(key) and ref.has(key)):
            missing += 1
            continue
        d_run, r_run = doped.run(key), ref.run(key)
        phi2, err = pair_weight(d_run, r_run)
        free = independent_weight(d_run, r_run)
        if args.symmetrize:
            # both of them, and before the ratio is taken: symmetrising numerator and
            # denominator separately is the average of the quantity, where symmetrising
            # the ratio would be the average of eight ratios and not the same number
            phi2, err = symmetrize(phi2), symmetrize(err, "err")
            free = symmetrize(free)
        touched[j, i] = True
        done += 1
        if phi2 is not None:
            weights[(i, j)], errors[(i, j)] = phi2, err
            indep[(i, j)] = free
            maps["size"][j, i] = pair_size(phi2, args.moment, args.dx_min)
            # the nearest-neighbour value of the ratio: the g^(2) of the ladder page, read
            # at |R| = 1, which is the one quantity here that need not follow E_b
            if free is not None and np.isfinite(free[1, 0]) and free[1, 0] != 0:
                maps["g2"][j, i] = phi2[1, 0] / free[1, 0]
        if one is not None and one.has(key):
            maps["bunch"][j, i] = bunching_ratio(d_run, one.run(key), r_run, ell)
            maps["eb"][j, i] = (doped.energy(key, args.window) + ref.energy(key, args.window)
                                - 2.0 * one.energy(key, args.window))

    if not done:
        raise SystemExit(f"no parameter point of {model_dir.name} has its `nn` file in both "
                         f"sectors yet ({len(systems)} points, {missing} unmeasured)")

    #: how the pair size is written in the panels: the ladder's Dx on a column average,
    #: the minimum-image |R| on the radial one this lattice asks for
    sym = r"\Delta x" if args.moment == "column" else "R"
    picked = choose_points(x_axis, y_axis, args.points)
    picked = [(i, j, label) for i, j, label in picked if (i, j) in weights]
    has_eb = np.isfinite(maps["eb"]).any()
    n_sel = max(1, len(picked))

    # the plane on top, then the selected points as maps, then their radial profiles, then
    # the proxies against E_b -- the order of the ladder paper's own figures
    width = 16.5 if y_axis else max(8.0, 1.3 * len(xs) + 2.0)
    # a displacement map is square, so its row is as tall as one panel is wide: a fixed
    # height would leave the row mostly empty as soon as there are several points
    map_h = min(4.2, width / n_sel + 1.1)
    rows = [4.6, map_h, map_h, 2.9] + ([4.4] if has_eb else [])
    # the cell numbers only fit while the panels are wide; past that the colour and the bar
    # are what the map is read on, and printing them anyway only makes a grey mesh
    annotate = args.annotate if args.annotate is not None else width / n_sel >= 4.0
    fig = plt.figure(figsize=(width, sum(rows)), layout="constrained", facecolor=SURFACE)
    outer = fig.add_gridspec(len(rows), 1, height_ratios=rows)
    labels = (x_axis[1], y_axis[1] if y_axis else "")

    # --- the plane.  A quantity the run cannot form -- E_b and R(l) without the one-hole
    # sector -- gets no panel rather than an empty one: a blank map reads as a measurement
    # that came out empty, which is not what happened
    plane = [("size", rf"pair size  ${sym}_{{\rm rms}}$ / uncorrelated",
              rf"${sym}_{{\rm rms}}/{sym}^{{\rm uncorr}}_{{\rm rms}}$", 1.0, "{:.2f}"),
             ("g2", r"$|\Phi|^2/|\Phi_{\rm indep}|^2$ at $|R| = 1$",
              r"$g^{(2)}(1,0)$", 1.0, "{:.2f}")]
    if has_eb:
        plane = [("eb", r"$E_b$  (bound $< 0$)", r"$E_b$  $[t]$", 0.0, "{:+.3f}"),
                 plane[0],
                 ("bunch", rf"bunching ratio  $R(\ell = {ell})$", rf"$R(\ell = {ell})$",
                  1.0, "{:.2f}"),
                 plane[1]]
    gs = outer[0].subgridspec(1, len(plane))
    for k, (key, title, bar, centre, fmt) in enumerate(plane):
        grid = maps[key]
        finite = grid[np.isfinite(grid)]
        span = float(np.nanmax(np.abs(finite - centre))) if len(finite) else 1.0
        span = span if span > 0 else 1.0
        panel(fig, gs[0, k], grid, xs, ys, title, bar, DIV, centre - span, centre + span,
              fmt=fmt, blank=~touched, smooth=args.smooth,
              x_label=labels[0], y_label=labels[1])

    # --- the selected points: |Phi(R)|^2 and its ratio to the independent pair
    dark = 0                      # ratio cells a log scale cannot show, reported below
    # The colormaps of the reference figures these panels are modelled on: YlGnBu for
    # the weight, which reads light-to-dark from zero, and RdBu_r about 1 for the ratio,
    # on a LOG scale so that 2x and 1/2x sit equally far from white.  A non-positive
    # ratio cell has no place on a log scale and is drawn in `bad`, counted below.
    weight_cmap = plt.get_cmap("YlGnBu").copy()
    ratio_cmap = plt.get_cmap("RdBu_r").copy()
    ratio_cmap.set_bad(GRID)

    # One scale per row, shared by every point, and built from a percentile rather than
    # from the extremes: a single outlying cell would otherwise set the range and press
    # the rest of the map into one colour.  The scale is then cut into `--levels` steps,
    # so a fluctuation smaller than a step does not read as structure -- which is what is
    # left to do about the residual noise once the eight symmetry partners are averaged.
    def shared_scales():
        all_phi = np.concatenate([weights[(i, j)][np.isfinite(weights[(i, j)])].ravel()
                                  for i, j, _ in picked]) if picked else np.array([1.0])
        ratios = []
        for i, j, _ in picked:
            free = indep[(i, j)]
            if free is None:
                continue
            r = np.where(np.isfinite(free) & (free != 0), weights[(i, j)] / free, np.nan)
            ratios.append(r[np.isfinite(r) & (r > 0)].ravel())
        all_ratio = np.concatenate(ratios) if ratios else np.array([1.0])
        q = min(max(args.clip, 50.0), 100.0)
        top = float(np.percentile(all_phi, q)) if all_phi.size else 1.0
        # symmetric in the ratio, so the percentile is taken of |log r|
        f = float(np.exp(np.percentile(np.abs(np.log(all_ratio)), q))) if all_ratio.size else 2.0
        return max(top, 1e-12), max(f, 1.2)

    top, f = shared_scales()
    n_levels = max(int(args.levels), 0)
    weight_norm = ratio_norm = None
    if n_levels:
        weight_norm = BoundaryNorm(np.linspace(0.0, top, n_levels + 1),
                                   weight_cmap.N, extend="max")
        ratio_norm = BoundaryNorm(np.geomspace(1.0 / f, f, n_levels + 1),
                                  ratio_cmap.N, extend="both")
    for row, (key, name, cmap, centre, fmt, bar) in enumerate(
            ((None, r"$|\Phi(R)|^2$", weight_cmap, None, "{:.3f}", r"$|\Phi|^2$"),
             (None, r"$|\Phi(R)|^2/|\Phi_{\rm indep}(R)|^2$", ratio_cmap, 1.0, "{:.2f}",
              r"$|\Phi|^2/|\Phi_{\rm indep}|^2$"))):
        gs = outer[1 + row].subgridspec(1, n_sel)
        for k, (i, j, label) in enumerate(picked):
            m = weights[(i, j)]
            if row:
                free = indep[(i, j)]
                if free is None:
                    continue
                m = np.where(np.isfinite(free) & (free != 0), m / free, np.nan)
            finite = m[np.isfinite(m)]
            mid = float(np.nanmax(finite)) / 2.0 if centre is None else centre
            span = float(np.nanmax(np.abs(finite - mid))) if len(finite) else 1.0
            if row:
                norm = ratio_norm or LogNorm(vmin=1.0 / f, vmax=f)
                dark += int((finite <= 0).sum())
            else:
                # the continuous fallback keeps the old per-panel range; with levels on,
                # every panel of the row is on the one scale the colorbar shows
                norm = weight_norm
            displacement_map(fig, gs[0, k], m, f"{name}\n{label}", cmap, mid, span or 1.0,
                             fmt=("{:.3f}" if centre is None else "{:.2f}"),
                             label=bar if k == len(picked) - 1 else None, annotate=annotate,
                             norm=norm, cb_fmt="{:.2f}" if row else "{:.3f}")

    # --- the radial profiles of the same points
    table = shell_table(L, L)
    gs = outer[3].subgridspec(1, n_sel)
    axes = []
    for k, (i, j, label) in enumerate(picked):
        ax = fig.add_subplot(gs[0, k])
        axes.append(ax)
        dist, value, err, _ = shell_profile(weights[(i, j)], errors[(i, j)], table)
        free = indep[(i, j)]
        d_free, v_free = (np.array([]), None)
        if free is not None:
            d_free, v_free, *_ = shell_profile(free, None, table)
        radial_panel(ax, dist, value, err, d_free, v_free, label, k == 0, True)
    if axes:
        legend(axes[0], fontsize=7)

    # --- the proxies against E_b, the plot the whole page is for
    if has_eb:
        gs = outer[4].subgridspec(1, 2)
        colour = np.broadcast_to(np.asarray([float(v) for v in xs]), shape).copy()
        for k, (key, label, reference) in enumerate(
                (("size", rf"${sym}_{{\rm rms}}/{sym}^{{\rm uncorr}}_{{\rm rms}}$  "
                          rf"(${sym} \geq {args.dx_min:g}$)", 1.0),
                 ("bunch", rf"bunching ratio  $R(\ell = {ell})$", 1.0))):
            ax = fig.add_subplot(gs[0, k])
            scatter_panel(ax, maps["eb"].ravel(), maps[key].ravel(), colour.ravel(), label,
                          reference, x_axis[1], fig)

    fig.suptitle(
        f"{model_dir.name}   |   two-hole sector $N_e = {doped.Ne}$ against the half-filled "
        f"{ref.dir.name}"
        + ("" if one is None else f" and the one-hole {one.dir.name}")
        + f"   |   {done} of {len(systems)} points in both sectors"
        + ("" if not missing else f" ({missing} not measured yet; hatched)")
        + ("" if one is not None else
           "   |   no one-hole run: no $E_b$ and no $R(\\ell)$, so the pair size stands alone")
        + "   |   "
        r"$|\Phi(R)|^2 \propto \langle q_i q_{i+R}\rangle_{N-2} - \langle q_i q_{i+R}\rangle_N$, "
        r"$q = 1 - n$, normalised over $R \neq 0$;  "
        rf"${sym}_{{\rm rms}}$ over ${sym} \geq {args.dx_min:g}$;  "
        r"dotted line / colour centre $= $ two uncorrelated dopants"
        + ("   |   maps averaged over the 8 rotations/reflections of the square"
           if args.symmetrize else "   |   raw displacements, NOT symmetrised"),
        fontsize=8.5, color=INK_MUTED, y=1.0 + 3.5 / fig.get_figheight() / 10)

    out = args.outdir / f"pair_binding_{model_dir.name}.png"
    if args.png:
        args.outdir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=args.dpi, facecolor=SURFACE, bbox_inches="tight")
    size, bunch = maps["size"], maps["bunch"]
    print(f"{done}/{len(systems)} points,  "
          f"{args.moment} size/uncorr in [{np.nanmin(size):.3f}, {np.nanmax(size):.3f}]"
          + ("" if not np.isfinite(bunch).any() else
             f",  R in [{np.nanmin(bunch):.3f}, {np.nanmax(bunch):.3f}]")
          + ("" if not has_eb else
             f",  E_b in [{np.nanmin(maps['eb']):.4f}, {np.nanmax(maps['eb']):.4f}]"))
    if dark:
        print(f"  {dark} ratio cell(s) at or below zero: no place on a log scale, drawn grey")
    print("Pair binding:", out if args.png else "(PDF page only)")
    if not args.keep_open:
        plt.close(fig)
    return out


if __name__ == "__main__":
    main(build_args().parse_args())
