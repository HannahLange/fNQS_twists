#!/bin/bash
#SBATCH --job-name=remeas_L8_flux
#SBATCH --partition=gpuxl,gpu
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --time=4:00:00
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4                              # should be the same as ntasks-per-node
#SBATCH --output=./log_output/%x.o%j              # Standard output
#SBATCH --error=./log_output/%x.o%j               # Standard error

# The L = 8 twisted (flux) runs that job_remeasure_L8.sh (7704175) did not reach: it
# re-measured the U sweep and the U = -2 twist run with --measure_layout batch, then lost
# one of its four processes at the start of U = -4 (silent exit at the foundation.json
# step, which every process then rewrote at once -- master-only since 2026-12-15), and
# `set -e` took the remaining runs down with it.  Here a failed run is reported and the
# loop goes on.  ~25 min per run on 4 H100s.
set -uo pipefail
source ~/Emery_Project/tachys_arch_env/bin/activate

L=8
NE=50
NET="--nhead 16 --f 4 --num_layers 6 --film_hidden 64 --add_pairing_bias 0 --eta 0.005"
FLUX_U="-4.0 -6.0 -8.0 -10.0 -12.0"

failed=""
for U in $FLUX_U; do
    echo "======== flux L=$L Ne=$NE U=$U ========"
    srun python run_fnqs.py --L $L --Ne $NE --U $U --t 1.0 --tprime 0.0 --tn 0.0 \
        --mode flux --n_twist 3 --flux_max 0.05 \
        --N_mc_per_system 512 --N_mc_measure 8192 $NET \
        --load_checkpoint states/fNQS_flux_L${L}_Ne${NE}_U${U}_t1.0_tp0.0_tn0.0_Nmc512_sbp16_4_6_lr0.005/checkpoints \
        --measure_only energy current current_full \
        || { echo "!!!!!!!! flux U=$U FAILED -- going on"; failed="$failed $U"; }
done
[ -z "$failed" ] && echo "all flux runs done" || { echo "failed:$failed"; exit 1; }
