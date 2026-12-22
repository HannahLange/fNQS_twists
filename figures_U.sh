#!/usr/bin/env bash
# The attractive-U summaries of this directory, one file per lattice geometry:
#
#   figures/summary_U_square.pdf     the L x L lattices (8x8 N_e=50, 12x12 N_e=114), PBC
#   figures/summary_U_rectangle.pdf  the Lx x Ly lattices with the spin APBC (8x10 N_e=64)
#
# They are split because the two are different set-ups (boundary condition, aspect
# ratio) and the rectangles have only the on-site pair observable: run_fnqs.py skips the
# bond pair groups under the spin APBC (they carry its gauge phase; the on-site pair does not).  So the rectangle file has only what the twists measured: the
# optimization curves of every sweep that has twisted runs (not the 4x5 tests), its
# converged Var(E_loc)/N against |U| (the square sweeps drawn thin and grey under it for
# scale), the stiffness page, whose bottom row is rho_s and m*/m per twist axis.  With more than one
# rectangle a rho_s, m*/m page per lattice follows.  Last, the highlights page: Phi
# (on-site s only), rho_s and m*/m per twist axis, Delta (on-site plateau |U| sqrt(P_0)
# only -- no n(k) fit without the bond pair files) and T* / T_BKT, with the squares
# drawn thin and grey through the same readers.  `--geometry` (plot_V_phi.py) does
# the split.
#
# Run it in tachys_arch_env: elsewhere stiffness.py does not import and every
# stiffness page is dropped with a printed line, not an error.
#
# The pages of the square file are, in order: the optimization curves and the converged-variance map of
# each run (L=12 N_e=114 first, then L=8 N_e=50), then Phi against |U| in the four pair
# channels, then the hole-doublon and spin displacement maps over the sweep, and last
# the momentum distribution n(k) over the Brillouin zone.
#
# The n(k) page costs no measurement of its own -- it transforms the one-body factor
# <c^dag_up(r+R) c_up(r)> that calculate_paircorrs already measures for the
# non-interacting subtraction of its own correlation (slot 1 of a pair file).  But it
# needs that factor at EVERY displacement.  Since 2026-12-15 a --pair_cheap run (the
# default above L = 8) measures it everywhere and cuts only the pair terms; a cheap file
# from before that has g(R) on the axes and diagonal only and gets an empty cell on the
# n(k) page -- re-measure it with `--measure_only pair` to fill it in.
#
# The figure scripts are in plotting_scripts/ beside this file, copied out of
# ~/FH+V_AFQMC/fNQS/plotting_scripts on 2026-12-14 so that this directory draws its own
# figures with nothing but Tachys/ on sys.path; each copy carries a header saying so.
# They are copies and not the originals, so a fix wanted in both has to be made twice.
# Set FNQS to a directory holding a plotting_scripts/ to draw with another copy -- the
# FH+V_AFQMC one, say -- without editing this file.  The command is written down here so
# that the non-default options this directory's figure needs sit beside the runs:
#
#   --phi_floor 0   cut the Phi panels at zero rather than at the 0.01 no-order floor,
#                   so a point whose <C_p> came out non-positive is simply not drawn
#   --curves        lead with the per-point optimization curves (these runs have no
#                   summary_N*.pdf of their own to carry them)
#   --free_exact    at U = 0 the model is free, so every observable there is drawn from
#                   Wick's theorem on the tight-binding ground state instead of from the
#                   measured files.  The 12x12 network never converged that point (see
#                   the variance page), and an exact value beats a bad sample
#   --curves_systems '*_U-*'
#                   ... and for the same reason its optimization is left off the curves
#                   page; the U = 0 training is not what any later page rests on
#   --stiffness_run '*flux_L8_Ne50_*'
#                   the stiffness page draws one colour per twisted run, and the palette
#                   has 6 slots: with the L = 12 twist run added there are 7 and the page
#                   was dropped.  It shows the L = 8 sweep of twists; the highlights page
#                   draws every lattice that has more than one
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FNQS="${FNQS:-$HERE}"

#   --stiffness_run '*flux_L8x10_*'
#                   (rectangle file) the lattice whose E(theta) leads the stiffness page;
#                   every other rectangle gets a row under it
COMMON=(--curves --curves_systems '*_U-*'
        --states "$HERE/states" --results "$HERE/results" --outdir "$HERE/figures")

python "$FNQS/plotting_scripts/plot_V_phi.py" --geometry square "${COMMON[@]}" \
    --phi_floor 0 --free_exact --stiffness_run '*flux_L8_Ne50_*' "$@"

python "$FNQS/plotting_scripts/plot_V_phi.py" --geometry rectangle "${COMMON[@]}" \
    --stiffness_run '*flux_L8x10_*' "$@"
