#!/usr/bin/env python
# --------------------------------------------------------------------------- #
# A copy of ~/FH+V_AFQMC/fNQS/plotting_scripts/plot_fnqs.py, taken on 2026-12-14, so
# that this directory draws its own figures without that tree on sys.path.  Here
# the scripts' HERE is fNQS_twists/ -- its own states/, results/ and figures/ --
# and HERE.parent is Tachys/, which carries plotstyle.py and NQS/plot_nqs.py.
# The two copies are independent from here on: a change wanted in both has to be
# made in both.
# --------------------------------------------------------------------------- #
"""``NQS/plot_nqs.py`` and ``NQS/plot_maps.py``, pointed at this directory.

A foundation run writes one set of observables per system, under that system's own
``run_nqs.py`` file stem, so the NQS plotting scripts read those with no changes
at all -- they only need to be told where to look.

The training curves are the one thing that does need help.  ``plot_nqs.py`` reads
a run's curve from ``states/<stem>/energy.npy``, a directory per run; a foundation
run has a single directory for its single network, with the per-system curves
inside it as ``energy_<parameters>.npy``.  So this wrapper patches ``Run.energy``
to look there first, resolving stem -> curve through the run's foundation.json.
Everything else is untouched.

    python plot_fnqs.py                      # the figures of plot_nqs.py
    python plot_fnqs.py --list               # the systems found
    python plot_fnqs.py '*Vd-*'              # a selection
    python plot_fnqs.py --maps               # the figure of plot_maps.py instead

Every other flag is passed through untouched (``--spin zz``, ``--pair raw``, ...);
see ``python ../NQS/plot_nqs.py --help``.
"""
import json
import runpy
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent     # this folder: the sibling plotting scripts
HERE = SCRIPTS.parent                         # fNQS/: states/, results/ and figures/ live there
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))
NQS = HERE.parent / "NQS"


def foundation_curves(states_dir):
    """stem -> training-curve path, for every system of every foundation run found.

    Reads each ``states/fNQS_*/foundation.json``; a directory without one, or with
    one that does not parse, is skipped rather than allowed to break the figures.
    """
    curves = {}
    for manifest in sorted(Path(states_dir).glob("fNQS_*/foundation.json")):
        try:
            run = json.loads(manifest.read_text())
        except (OSError, ValueError) as exc:
            print(f"  {manifest}: unreadable, its curves are left out ({exc})")
            continue
        for system in run.get("systems", []):
            stem, energy_file = system.get("stem"), system.get("energy_file")
            if stem and energy_file:
                curves[stem] = manifest.parent / energy_file
    return curves


def patch_energy(plot_nqs):
    """Make ``Run.energy`` find a foundation run's per-system curve.

    Falls back on the original lookup -- ``states/<stem>/energy.npy`` -- so a
    states directory holding both single-system and foundation runs works.
    """
    original = plot_nqs.Run.energy
    cache = {}

    def energy(self):
        states = Path(self.states)
        if states not in cache:
            cache[states] = foundation_curves(states)
        path = cache[states].get(self.tag)
        if path is not None and path.exists():
            return np.load(path)
        return original(self)

    plot_nqs.Run.energy = energy


def main():
    argv = sys.argv[1:]
    maps = "--maps" in argv
    argv = [a for a in argv if a != "--maps"]

    # Where the two scripts read from is the same; where they write differs --
    # plot_nqs.py fills a directory, plot_maps.py writes one file.  Fill in this
    # directory's, unless they were given explicitly.
    defaults = [("--results", HERE / "results"), ("--states", HERE / "states")]
    defaults.append(("--out", HERE / "figures" / "maps.png") if maps
                    else ("--outdir", HERE / "figures"))
    for flag, default in defaults:
        if flag not in argv:
            argv += [flag, str(default)]

    if not (NQS / "plot_nqs.py").exists():
        raise SystemExit(f"{NQS / 'plot_nqs.py'} not found: plot_fnqs.py is a wrapper around "
                         "the NQS scripts and expects them next door, in ../NQS")

    sys.path.insert(0, str(NQS))
    import plot_nqs
    patch_energy(plot_nqs)

    if maps:
        # plot_maps.py parses its arguments at import and imports plot_nqs, which
        # is already in sys.modules and so keeps the patch.
        sys.argv = [str(NQS / "plot_maps.py"), *argv]
        runpy.run_path(str(NQS / "plot_maps.py"), run_name="__main__")
    else:
        plot_nqs.main(plot_nqs.build_args().parse_args(argv))


if __name__ == "__main__":
    main()
