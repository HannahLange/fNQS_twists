#!/bin/bash
#SBATCH --job-name=twist_L8_Ne50
#SBATCH --partition=gpuxl,gpu
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --time=10:00:00
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4                              # should be the same as ntasks-per-node
#SBATCH --output=./log_output/%x.o%j              # Standard output
#SBATCH --error=./log_output/%x.o%j               # Standard error

# Stage 3 alone for L = 8, N_e = 50: the twist runs, nothing else.
#
# Six --mode flux runs, at U = -2, -4, -6, -8, -10, -12.  Each is 7 twists over
# |theta| <= 0.05 pi, warm started from the attractive-U sweep's 6000-step checkpoint
# at that U, trained 1000 steps, and measured for `energy current current_full` only.
#
# This is job_stiffness_L8.sh with STAGES=flux, as its own file so that the stage
# cannot be got wrong: submitting job_stiffness_L8.sh without --export=ALL,STAGES=flux
# would re-run the sweep stage and spend three hours re-measuring what is already
# measured.  Everything else -- the twist grid, the chain counts, the warm start, the
# stamps -- lives in stiffness_pipeline.sh and is shared with it.
#
# It REFUSES TO START unless states/.../checkpoints/6000 exists, i.e. unless the sweep
# stage has finished training, so it is safe to queue while that job is still
# measuring: the checkpoint is written at the end of training, not at the end of the
# job.  ~7 h expected for the six (1000 steps x ~3.1 s + ~20 min measuring each).
#
# A U that finishes stamps log_output/stamps/ and is skipped if this is resubmitted.
# To do the other six U afterwards:
#   sbatch --export=ALL,FLUX_U='-1.0 -3.0 -5.0 -7.0 -9.0 -11.0' job_twist_L8.sh
# Afterwards:  python stiffness.py --run '*flux_L8*'

set -euo pipefail

L=8
NE=50
NMC_PER=624                                       # the sweep's own walkers per system
SWEEP=states/fNQS_U_L8_Ne50_t1.0_Nmc624_sbp16_4_6_lr0.005
STAGES=${STAGES:-flux}                            # the point of this file

HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$HERE"

source ~/Emery_Project/tachys_arch_env/bin/activate
source "$HERE/stiffness_pipeline.sh"
