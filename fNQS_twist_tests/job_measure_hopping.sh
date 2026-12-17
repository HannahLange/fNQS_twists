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

# A foundation run carries n_systems times the walkers of a single-system run at
# the same --N_mc_per_system, so it wants at least that factor more GPUs than
# NQS/job.sh asks for, or a smaller --N_mc_per_system.  tachys needs one task
# per GPU, and --N_mc_per_system must be a multiple of the total task count.
#
# Measures an already-trained hopping sweep; it trains nothing, so the checkpoint the
# filling names has to exist.  Give the filling as the argument, and the job a name so
# the log says which filling it was (%x in --output is the job name):
#
#   sbatch -J measure_hopping_L8_Ne64 job_measure_hopping.sh 64
#   sbatch -J measure_hopping_L8_Ne50 job_measure_hopping.sh 50
#   sbatch -J measure_hopping_L8_Ne62 job_measure_hopping.sh 62
#
# Every argument but --Ne and the checkpoint has to match the run that was trained, or
# the systems get different stems and the observables land beside the run instead of in
# it.  --measure_only all adds every observable group to the existing results.

NE=${1:?usage: sbatch [-J <name>] job_measure_hopping.sh <Ne>, e.g. 64, 62 or 50}

# The groups still to fill in.  `mixed` and `translation` are left out: both are
# unused here and `mixed` is the expensive one.  Ne 50 and 62 already have density,
# holespin, holeholespin, spin and pair complete for all 121 systems, so they ask
# only for the gaps -- plus `density`, which is re-measured for the REPEATS below.
# Ne 64 has one system of 121, so it asks for everything.
case "$NE" in
  64) OBS_GROUPS="energy density holespin holeholespin spin pair bonds paircond" ;;
  *)  OBS_GROUPS="energy density bonds paircond" ;;
esac
# NB: not GROUPS -- that is a bash special variable (the caller's group ids),
# assignment to it is silently ignored and it expands to a numeric gid.
OBS_GROUPS=${OBS_GROUPS_OVERRIDE:-$OBS_GROUPS}
# Batches pooled for the diagonal observables -- density, and with it nn, nhnh and
# ndnd.  They never evaluate the network, so extra batches cost only their MC
# sweeps; 20 against the default 5 is 4x the samples, halving those error bars.
REPEATS=${REPEATS:-20}
# `paircond` is NOT a diagonal group: its W is, but the bond estimator K is not, so
# every pooled batch re-evaluates the network and costs what the group costs.  4 is
# 2x better error bars on dK and on the doublon column, whose <W>(R=1) ~ 1e-3 is what
# makes that column the noisy one.  Raise it only with the wall clock in hand.
REPEATS_PC=${REPEATS_PC:-4}

# NO --only_systems: the whole 11 x 11 (t', t_n) grid, all 121 points, not the
# `axes` cross through the origin that the earlier measure passes used.
CKPT=states/fNQS_hopping_L8_Ne${NE}_U8.0_t1.0_Nmc64_sbp16_4_6_lr0.005/checkpoints
[ -d "$CKPT" ] || { echo "no trained run to measure: $CKPT does not exist" >&2; exit 1; }

source ~/Emery_Project/tachys_arch_env/bin/activate
srun python run_fnqs.py --L 8 --Ne "$NE" --U 8.0 --t 1.0 --mode hopping \
    --values_a -0.5 -0.4 -0.3 -0.2 -0.1 0.0 0.1 0.2 0.3 0.4 0.5 \
    --values_b -0.5 -0.4 -0.3 -0.2 -0.1 0.0 0.1 0.2 0.3 0.4 0.5 \
    --grid product --N_mc 7744 --nhead 16 --f 4 --num_layers 6 --film_hidden 64 \
    --add_pairing_bias 0 --eta 0.005 --load_checkpoint "$CKPT" \
    --measure_only $OBS_GROUPS --pair_cheap \
    --diagonal_repeats "$REPEATS" --paircond_repeats "$REPEATS_PC"
