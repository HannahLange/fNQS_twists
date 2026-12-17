#!/bin/bash
#SBATCH --job-name=fnqs
#SBATCH --partition=gpuxl,gpu
#SBATCH -C h100
#SBATCH --nodes=2
#SBATCH --time=15:00:00
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4                              # should be the same as ntasks-per-node
#SBATCH --output=./log_output/%x.o%j              # Standard output
#SBATCH --error=./log_output/%x.o%j               # Standard error

# Measures the trained 12x12, Ne=112 interaction sweeps; it trains nothing, so the
# checkpoint the mode names has to exist.  Give the mode as the argument, and the job a
# name so the log says which one it was (%x in --output is the job name):
#
#   sbatch -J measure_V_L12  job_measure_V12.sh V
#   sbatch -J measure_Vd_L12 job_measure_V12.sh Vd
#
# Every argument but --mode and the checkpoint matches job_fnqs_V.sh / job_fnqs_Vd.sh
# exactly -- otherwise the systems get different stems and the observables land beside
# the run instead of in it.  --N_steps is left out on purpose: --measure_only skips
# training whatever it says.
#
# These two runs have no results/ files at all yet, so this asks for every group.  The
# expensive one is `mixed` (p(k) by the mixed estimator); drop it from the list below
# if the job runs out of time, and measure it on its own afterwards -- the groups left
# out of a --measure_only pass keep their files.
#
# NOTE: the V = V^d = 0 baseline system is the same Hamiltonian in both sweeps and its
# stem carries no coupling, so whichever of the two jobs finishes second overwrites the
# other's baseline observables (compare_runs.py flags this).  It is the same state, so
# it only matters for the error bars.

MODE=${1:?usage: sbatch [-J <name>] job_measure_V12.sh <mode>, V or Vd}

# Batches pooled for the diagonal observables -- density, and with it nn, nhnh and
# ndnd.  They never evaluate the network, so extra batches cost only their MC sweeps.
REPEATS=${REPEATS:-20}
# `paircond` is not diagonal -- see job_measure_hopping.sh -- so each pooled batch
# re-evaluates the network.  These runs have only 11 systems, so 4 is affordable.
REPEATS_PC=${REPEATS_PC:-4}
case "$MODE" in V|Vd) ;; *) echo "mode must be V or Vd, not $MODE" >&2; exit 1 ;; esac
CKPT=states/fNQS_${MODE}_L12_Ne112_U8.0_t1.0_Nmc736_sbp16_4_6_lr0.005/checkpoints
[ -d "$CKPT" ] || { echo "no trained run to measure: $CKPT does not exist" >&2; exit 1; }

source ~/Emery_Project/tachys_arch_env/bin/activate
srun python run_fnqs.py --L 12 --Ne 112 --U 8.0 --t 1.0 --mode "$MODE" \
    --values_a -1.0 -0.9 -0.8 -0.7 -0.6 -0.5 -0.4 -0.3 -0.2 -0.1 \
    --grid axes --N_mc 8096 --nhead 16 --f 4 --num_layers 6 --film_hidden 64 \
    --add_pairing_bias 0 --eta 0.005 \
    --load_checkpoint "$CKPT" \
    --measure_only energy density holespin holeholespin spin pair bonds paircond \
    --pair_cheap --diagonal_repeats "$REPEATS" --paircond_repeats "$REPEATS_PC"
