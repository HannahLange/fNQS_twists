#!/bin/bash
#SBATCH --job-name=fnqs_measflux
#SBATCH --partition=gpuxl,gpu
#SBATCH -C h100
#SBATCH --nodes=2
#SBATCH --time=2:00:00
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4                              # should be the same as ntasks-per-node
#SBATCH --output=./log_output/%x.o%j              # Standard output
#SBATCH --error=./log_output/%x.o%j               # Standard error

# Measure a finished --mode flux run again, without retraining it.
#
# job_stiffness.sh trains the twists and measures them in one go; this is the same
# measurement alone, on the checkpoint that run left behind.  Use it when a twist was
# never measured (the job ran out of wall clock), or to add a group to a run that was
# measured with a narrower set.
#
#   sbatch -J measflux_tn+0.5 job_measure_flux.sh 12.0 1.0 0.0  0.5
#   NE=50 sbatch -J measflux_tn-0.5 job_measure_flux.sh 12.0 2.0 0.0 -0.5
#
# Spell the numbers as the run's directory name spells them -- 12.0, not 12: the stem
# below is pasted together from them, and the script stops rather than measure nothing
# if the checkpoint that spelling points at does not exist.
#
# U and t are the *renormalised* pair of the point, as in job_stiffness.sh: the t_n =
# +0.5 system is U = 12, t = 1 and the t_n = -0.5 one U = 12, t = 2.  They, and the
# twist window, have to match the run being measured -- they are what its stem is
# built from, and a mismatch would write files of a run that does not exist.

U=${1:?usage: sbatch [-J name] job_measure_flux.sh <U> <t> <tprime> <tn>}
T=${2:?need t}
TP=${3:?need tprime}
TN=${4:?need tn}

NE=${NE:-62}
# the twist window of the run being measured -- read it off its foundation.json
N_TWIST=${N_TWIST:-3}
FLUX_MAX=${FLUX_MAX:-0.05}
N_MC=${N_MC:-512}
N_MC_MEASURE=${N_MC_MEASURE:-8192}
# the groups to write.  The default is run_fnqs.py's TWIST_DEFAULT_GROUPS: E(theta),
# <dH/dtheta> and the <T_d> = 1 gauge check
OBS_GROUPS=${OBS_GROUPS:-energy current translation}

STEM="fNQS_flux_L8_Ne${NE}_U${U}_t${T}_tp${TP}_tn${TN}_Nmc${N_MC}_sbp16_4_6_lr0.005"
CKPT="states/${STEM}/checkpoints"
[ -d "$CKPT" ] || { echo "no trained flux run to measure: $CKPT does not exist" >&2; exit 1; }

source ~/Emery_Project/tachys_arch_env/bin/activate
srun python run_fnqs.py \
    --L 8 --Ne "$NE" --U "$U" --t "$T" --tprime "$TP" --tn "$TN" \
    --mode flux --n_twist "$N_TWIST" --flux_max "$FLUX_MAX" \
    --N_mc_per_system "$N_MC" --N_mc_measure "$N_MC_MEASURE" \
    --nhead 16 --f 4 --num_layers 6 --film_hidden 64 --add_pairing_bias 0 \
    --eta 0.005 --load_checkpoint "$CKPT" \
    --measure_only $OBS_GROUPS
