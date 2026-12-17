#!/bin/bash
#SBATCH --job-name=stiff_L8_Ne50
#SBATCH --partition=gpuxl,gpu
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --time=16:00:00
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4                              # should be the same as ntasks-per-node
#SBATCH --output=./log_output/%x.o%j              # Standard output
#SBATCH --error=./log_output/%x.o%j               # Standard error

# The whole stiffness campaign of the L = 8, N_e = 50 attractive-U sweep, in one job:
#
#   1. 1000 more optimization steps of the sweep (5000 -> 6000), with U = 0 taken out
#      of the gradient, appended to the curves it already has;
#   2. its observables measured again on fresh samples, --no-pair_cheap so that the
#      full pair map -- and with it n(k) -- is there;
#   3. a --mode flux run at U = -2, -4, -6, -8, -10, -12 -- every second point of the
#      sweep -- warm started from that state's 6000-step checkpoint, 1000 steps each,
#      measured for E(theta),
#      <dH/dtheta> and the full dE/dtheta, and nothing else.
#
# stiffness_pipeline.sh holds the stages and says why each is as it is.  Afterwards:
#   python stiffness.py --run '*flux_L8*'        -> the four stiffness pages
#   ./figures_U.sh                               -> summary_U.pdf, curves and n(k)
#
# TIME.  At the 3.5 s/step this sweep ran at (log_output/attrU_L8_Ne50.o7683439):
#   stage 1   1000 x 3.5 s                                  ~ 1.0 h
#   stage 2   13 systems, full pair map                     ~ 3 h   (job_pairfull_L8
#                                                                    asked 4 h for the
#                                                                    pair group alone)
#   stage 3   6 x (1000 steps x ~3.1 s + ~20 min measuring) ~ 7.1 h
#                      (3584 walkers against the sweep's 8112, but a complex
#                       wavefunction and a complex optimizer, so ~0.9x per step)
#   total                                                   ~ 11 h of the 16 asked.
# These are estimates from one measured step rate; treat the 24 h as the budget and
# not as the prediction.  If the job is killed at the wall, RESUBMIT IT: stage 1
# finds its checkpoint already at 6000 and goes straight to measuring, and stage 3
# skips every U that left a stamp in log_output/stamps/.  To split it by hand:
#   sbatch --export=ALL,STAGES=sweep job_stiffness_L8.sh
#   sbatch --export=ALL,STAGES=flux job_stiffness_L8.sh
# and to fill in the odd U afterwards, if the rho_s(|U|) curve asks for them:
#   sbatch --export=ALL,STAGES=flux,FLUX_U='-1.0 -3.0 -5.0 -7.0 -9.0 -11.0' job_stiffness_L8.sh

set -euo pipefail

L=8
NE=50
NMC_PER=624                                       # the sweep's own walkers per system
SWEEP=states/fNQS_U_L8_Ne50_t1.0_Nmc624_sbp16_4_6_lr0.005

# Slurm runs a COPY of this file out of /var/spool/slurmd/job<id>/, so BASH_SOURCE
# points there and not at this directory: the pipeline has to be found through
# SLURM_SUBMIT_DIR instead.  The cd is what the relative paths below -- states/,
# results/, log_output/ -- are relative to, and sbatch's own default cwd already, so
# it only matters when this file is run by hand.
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$HERE"

source ~/Emery_Project/tachys_arch_env/bin/activate
source "$HERE/stiffness_pipeline.sh"
