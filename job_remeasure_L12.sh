#!/bin/bash
#SBATCH --job-name=remeas_L12
#SBATCH --partition=gpuxl,gpu
#SBATCH -C h100
#SBATCH --nodes=1
#SBATCH --time=24:00:00
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4                              # should be the same as ntasks-per-node
#SBATCH --output=./log_output/%x.o%j              # Standard output
#SBATCH --error=./log_output/%x.o%j               # Standard error

# Re-measure L = 12, N_e = 114 -- the attractive-U sweep AND its twisted (flux) run -- on
# their final checkpoints with --measure_layout batch (the default since 2026-12-15): each
# system / twist on its own already-equilibrated block, snapshotted --measure_nsweeps (10)
# apart, instead of the whole batch relabelled and burnt in for 2 sweeps, which under-
# counted doublons at strong |U|.  The previous files are kept in
# results_backup_relabel_2026-12-15/ (with each run's foundation.json).
#
#   sweep: every group but `mixed`, plus the new on-site pair channel.  The bond pair map is
#          `cheap` (the default above L = 8 since 2026-12-15: axes + diagonal only, ~4x
#          faster -- the full map was ~1 h per system on 4 GPUs); the one-body g(R), which
#          n(k) and the BCS gap fit need, is measured at every displacement regardless.
#          --exclude_training only keeps the manifest's record of the U = 0 member truthful.
#   flux:  energy, current, current_full -- what stiffness.py fits, as stiffness_pipeline.sh
#          measures them.
#
# The sweep was trained and first measured on 2 nodes (8 GPUs); this runs on one node, so
# each GPU holds twice the chains (8320 / 4) -- the same batch, half the devices.
set -euo pipefail
source ~/Emery_Project/tachys_arch_env/bin/activate

L=12
NE=114
NET="--nhead 16 --f 4 --num_layers 6 --film_hidden 64 --add_pairing_bias 0 --eta 0.005"
U_VALUES="0.0 -1.0 -2.0 -3.0 -4.0 -5.0 -6.0 -7.0 -8.0 -9.0 -10.0 -11.0 -12.0"
FLUX_U="-2.0"

echo "======== sweep L=$L Ne=$NE ========"
srun python run_fnqs.py --L $L --Ne $NE --t 1.0 --tprime 0.0 --mode U \
    --values_a $U_VALUES --grid zip --N_mc 8320 $NET \
    --load_checkpoint states/fNQS_U_L12_Ne114_t1.0_Nmc640_sbp16_4_6_lr0.005/checkpoints \
    --exclude_training 'U0.0_*' \
    --measure_only energy density holespin holeholespin spin pair pair_onsite bonds paircond translation

for U in $FLUX_U; do
    echo "======== flux L=$L Ne=$NE U=$U ========"
    srun python run_fnqs.py --L $L --Ne $NE --U $U --t 1.0 --tprime 0.0 --tn 0.0 \
        --mode flux --n_twist 3 --flux_max 0.05 \
        --N_mc_per_system 512 --N_mc_measure 8192 $NET \
        --load_checkpoint states/fNQS_flux_L${L}_Ne${NE}_U${U}_t1.0_tp0.0_tn0.0_Nmc512_sbp16_4_6_lr0.005/checkpoints \
        --measure_only energy current current_full
done
