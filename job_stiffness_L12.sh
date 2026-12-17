#!/bin/bash
#SBATCH --job-name=stiff_L12_Ne114
#SBATCH --partition=gpuxl,gpu
#SBATCH -C h100
#SBATCH --nodes=2
#SBATCH --time=24:00:00
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4                              # should be the same as ntasks-per-node
#SBATCH --output=./log_output/%x.o%j              # Standard output
#SBATCH --error=./log_output/%x.o%j               # Standard error

# TWO nodes, eight GPUs, as job_attrU_L12.sh asked for and for the same reason: the
# optimizer's Jacobian is N_mc x n_params and it is sharded over the devices, so half
# the devices is twice the memory each.  On four this run dies asking for 70.83 GiB of
# an 80 GiB H100 before the first step completes.  The 8.7 s/step the time estimates
# below rest on is the rate of that eight-GPU run, so they only hold here.
#
# `-C h100`, as job_attrU_L12.sh has it.  Be aware of what it does NOT pin: it spans
# two node classes, and they cannot talk to each other.
#
#   workergpu151-169   icelake  h100-80gb  ib-h100p  ib
#   workergpu214       genoa    h100-sxm5            (no ib feature at all)
#
# attrU_L12 drew workergpu[163,169], both on the ib-h100p fabric, and ran.  Job 7690665
# drew workergpu[163,214], one of each, and every rank died building its NCCL
# communicator -- 'connect to 10.250.69.107 returned No route to host' -- about ten
# minutes in.  Which pair a two-node job gets is the luck of the allocation.
#
# If that happens again, the one-word fix (still H100s, just the ones on one fabric,
# which is what the SCC note on `-C ib-*` for multi-node jobs asks for) is:
#
#     #SBATCH -C "h100&ib-h100p"

# The whole stiffness campaign of the L = 12, N_e = 114 attractive-U sweep, in one
# job -- the same three stages as job_stiffness_L8.sh:
#
#   1. 1000 more optimization steps of the sweep (5000 -> 6000), with U = 0 taken out
#      of the gradient, appended to the curves it already has.  This matters more here
#      than on the 8x8: it is the 12x12's U = 0 that never converged, with
#      Var(E_loc)/N = 2.4e-1 against <= 3.9e-3 at every other U;
#   2. its observables measured again on fresh samples, --no-pair_cheap so that the
#      full pair map -- and with it n(k) -- is there;
#   3. a --mode flux run at U = -2, -4, -6, -8, -10, -12 -- every second point of the
#      sweep -- warm started from that state's 6000-step checkpoint, 1000 steps each,
#      measured for E(theta),
#      <dH/dtheta> and the full dE/dtheta, and nothing else.
#
# stiffness_pipeline.sh holds the stages and says why each is as it is.  Afterwards:
#   python stiffness.py --run '*flux_L12*'       -> the four stiffness pages
#   ./figures_U.sh                               -> summary_U.pdf, curves and n(k)
#
# TIME -- READ THIS BEFORE SUBMITTING.  At the 8.7 s/step this sweep ran at
# (log_output/attrU_L12_Ne114.o7683440):
#   stage 1   1000 x 8.7 s                                   ~ 2.4 h
#   stage 2   13 systems, full pair map (144 displacements
#             against the cheap 44)                          ~ 8 h   (job_pairfull_L12
#                                                                     asked 12 h for the
#                                                                     pair group alone)
#   stage 3   6 x (1000 steps x ~7.5 s + ~40 min measuring)  ~ 16.5 h
#   total                                                    ~ 27 h
#
# That does NOT fit the 24 h asked for, so SUBMIT THIS AS TWO JOBS.  It is safe either
# way -- the stages are restartable, so an overrun costs a resubmission and not the
# work: stage 1 finds its checkpoint already at 6000 and goes straight to measuring,
# and stage 3 skips every U that left a stamp in log_output/stamps/.  But the flux
# stage will not start at all until the sweep stage has written step 6000, so the two
# are ordered anyway and there is nothing to gain by asking for them together:
#   sbatch --export=ALL,STAGES=sweep job_stiffness_L12.sh
#   sbatch --export=ALL,STAGES=flux  job_stiffness_L12.sh
# and to fill in the odd U afterwards, if the rho_s(|U|) curve asks for them:
#   sbatch --export=ALL,STAGES=flux,FLUX_U='-1.0 -3.0 -5.0 -7.0 -9.0 -11.0' job_stiffness_L12.sh

set -euo pipefail

L=12
NE=114
NMC_PER=640                                       # the sweep's own walkers per system
SWEEP=states/fNQS_U_L12_Ne114_t1.0_Nmc640_sbp16_4_6_lr0.005

# Slurm runs a COPY of this file out of /var/spool/slurmd/job<id>/, so BASH_SOURCE
# points there and not at this directory: the pipeline has to be found through
# SLURM_SUBMIT_DIR instead.  The cd is what the relative paths below -- states/,
# results/, log_output/ -- are relative to, and sbatch's own default cwd already, so
# it only matters when this file is run by hand.
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$HERE"

source ~/Emery_Project/tachys_arch_env/bin/activate
source "$HERE/stiffness_pipeline.sh"
