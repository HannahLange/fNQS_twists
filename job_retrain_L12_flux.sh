#!/bin/bash
#SBATCH --job-name=retrain_flux_L12
#SBATCH --partition=gpuxl,gpu
#SBATCH -C h100
#SBATCH --nodes=2
#SBATCH --time=10:00:00
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --output=./log_output/%x.o%j
#SBATCH --error=./log_output/%x.o%j

# The L = 12, N_e = 114 flux runs at U = -2 and -3 again, at a SMALLER STEP SIZE:
# warm started from the U sweep's 6000-step checkpoint -- exactly as the first flux
# runs were, not from those runs' own twist-trained checkpoints -- with eta = 0.002
# instead of 0.005.
#
# Why (2026-12-17): the lr = 0.005 runs fail the stationarity check in stiffness.py's
# report -- R(0) = +0.0070 +- 0.0011 (U=-2) and +0.0111 +- 0.0015 (U=-3), ~7 sigma
# from the zero time reversal requires, a cubic term in J_HF + R at ~4 sigma, chi2/dof
# 16 and 8 -- and over their 1000 steps the energy went UP from the warm start
# (U=-2, theta=0: -1.94528 -> -1.94500 per site, 200-step means) at flat variance.
# That reads as a step size too large for the twist training, not too few steps.
#
# The runs land in NEW directories (the name carries lr0.002), so the lr = 0.005 runs
# are left as they are and nothing needs backing up.
#
# Same layout as job_stiffness_L12.sh (two nodes, eight H100s: on four the Jacobian
# does not fit), pinned to the ib-h100p fabric so the two nodes can reach each other.
#   per U   FLUX_STEPS x ~7.5-8.7 s + ~40 min measuring
#   1000 steps -> ~3 h per U, ~6.5 h for both; 10 h asked.
#
#   sbatch job_retrain_L12_flux.sh
#   sbatch --export=ALL,FLUX_STEPS=2000 job_retrain_L12_flux.sh
set -euo pipefail

HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$HERE"
source ~/Emery_Project/tachys_arch_env/bin/activate

L=12; NE=114; T=1.0; TPRIME=0.0
RETRAIN_U=${RETRAIN_U:-"-2.0 -3.0"}
ETA=${ETA:-0.002}
FLUX_STEPS=${FLUX_STEPS:-1000}
SWEEP=states/fNQS_U_L12_Ne114_t1.0_Nmc640_sbp16_4_6_lr0.005
FROM_STEP=${FROM_STEP:-6000}
N_TWIST=3; FLUX_MAX=0.05; FLUX_NMC=512; FLUX_NMC_MEASURE=8192
NET_ARGS=(--nhead 16 --f 4 --num_layers 6 --film_hidden 64 --add_pairing_bias 0
          --eta "$ETA")

[ -d "$SWEEP/checkpoints/$FROM_STEP" ] || { echo "no step $FROM_STEP in $SWEEP" >&2; exit 1; }

for U in $RETRAIN_U; do
    run_dir="states/fNQS_flux_L${L}_Ne${NE}_U${U}_t${T}_tp${TPRIME}_tn0.0_Nmc${FLUX_NMC}_sbp16_4_6_lr${ETA}"
    if [ -d "$run_dir/checkpoints/$FLUX_STEPS" ]; then
        printf '\n========  flux U=%s eta %s: trained, measuring only  ========\n\n' "$U" "$ETA"
        srun python run_fnqs.py \
            --L "$L" --Ne "$NE" --U "$U" --t "$T" --tprime "$TPRIME" --tn 0.0 \
            --mode flux --n_twist "$N_TWIST" --flux_max "$FLUX_MAX" \
            --N_mc_per_system "$FLUX_NMC" --N_mc_measure "$FLUX_NMC_MEASURE" \
            "${NET_ARGS[@]}" \
            --load_checkpoint "$run_dir/checkpoints" \
            --measure_only energy current current_full
        continue
    elif [ -d "$run_dir/checkpoints" ]; then
        printf '\n========  flux U=%s eta %s: resuming a half-trained run  ========\n\n' "$U" "$ETA"
        srun python run_fnqs.py \
            --L "$L" --Ne "$NE" --U "$U" --t "$T" --tprime "$TPRIME" --tn 0.0 \
            --mode flux --n_twist "$N_TWIST" --flux_max "$FLUX_MAX" \
            --N_mc_per_system "$FLUX_NMC" --N_mc_measure "$FLUX_NMC_MEASURE" \
            --N_steps "$FLUX_STEPS" \
            "${NET_ARGS[@]}" \
            --load_checkpoint "$run_dir/checkpoints" \
            --measure_groups energy current current_full
        continue
    fi
    printf '\n========  flux U=%s: %s steps at eta %s, from %s step %s  ========\n\n' \
        "$U" "$FLUX_STEPS" "$ETA" "$SWEEP" "$FROM_STEP"
    srun python run_fnqs.py \
        --L "$L" --Ne "$NE" --U "$U" --t "$T" --tprime "$TPRIME" --tn 0.0 \
        --mode flux --n_twist "$N_TWIST" --flux_max "$FLUX_MAX" \
        --N_mc_per_system "$FLUX_NMC" --N_mc_measure "$FLUX_NMC_MEASURE" \
        --N_steps "$FLUX_STEPS" \
        "${NET_ARGS[@]}" \
        --from_phase_diagram "$SWEEP" --at "U=$U" --from_step "$FROM_STEP" \
        --measure_groups energy current current_full
done
printf '\n========  done.  python stiffness.py --run "*flux_L12*lr0.002*"  ========\n'
