#!/bin/bash
#SBATCH --job-name=twist_L12_Ne114
#SBATCH --partition=gpuxl,gpu
#SBATCH -C h100
#SBATCH --nodes=2
#SBATCH --time=20:00:00
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4                              # should be the same as ntasks-per-node
#SBATCH --output=./log_output/%x.o%j              # Standard output
#SBATCH --error=./log_output/%x.o%j               # Standard error

# Stage 3 alone for L = 12, N_e = 114: the twist runs, nothing else.
#
# Six --mode flux runs, at U = -2, -4, -6, -8, -10, -12.  Each is 7 twists over
# |theta| <= 0.05 pi, warm started from the attractive-U sweep's 6000-step checkpoint
# at that U, trained 1000 steps, and measured for `energy current current_full` only.
#
# This is job_stiffness_L12.sh with STAGES=flux, as its own file so that the stage
# cannot be got wrong: submitting job_stiffness_L12.sh without --export=ALL,STAGES=flux
# would re-run the sweep stage and spend three hours re-measuring what is already
# measured.  Everything else -- the twist grid, the chain counts, the warm start, the
# stamps -- lives in stiffness_pipeline.sh and is shared with it.
#
# It REFUSES TO START unless states/.../checkpoints/6000 exists, i.e. unless the sweep
# stage has finished training, so it is safe to queue while that job is still
# measuring: the checkpoint is written at the end of training, not at the end of the
# job.  ~16.5 h expected for the six (1000 steps x ~7.5 s + ~40 min measuring each).  Two
# nodes, as the sweep needed: the Jacobian does not fit four H100s at this size.
#
# A U that finishes stamps log_output/stamps/ and is skipped if this is resubmitted.
# To do the other six U afterwards:
#   sbatch --export=ALL,FLUX_U='-1.0 -3.0 -5.0 -7.0 -9.0 -11.0' job_twist_L12.sh
# Afterwards:  python stiffness.py --run '*flux_L12*'

set -euo pipefail

L=12
NE=114
NMC_PER=640                                       # the sweep's own walkers per system
SWEEP=states/fNQS_U_L12_Ne114_t1.0_Nmc640_sbp16_4_6_lr0.005
STAGES=${STAGES:-flux}                            # the point of this file

HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$HERE"

source ~/Emery_Project/tachys_arch_env/bin/activate
source "$HERE/stiffness_pipeline.sh"
