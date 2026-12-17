#!/bin/bash
#SBATCH --job-name=fnqs_stiff
#SBATCH --partition=gpuxl,gpu
#SBATCH -C h100
#SBATCH --nodes=2
#SBATCH --time=10:00:00
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4                              # should be the same as ntasks-per-node
#SBATCH --output=./log_output/%x.o%j              # Standard output
#SBATCH --error=./log_output/%x.o%j               # Standard error

# The superfluid stiffness at one point of a trained phase diagram.
#
# A small charge flux is applied and the curvature of E(theta) read off -- in
# practice off the *slope of the current*, which is the same number with a far
# smaller error bar (stiffness.py says why).  The network is not trained from
# scratch: --from_phase_diagram copies the state the sweep already learned at this
# point, so the steps here go into the flux response alone.
#
#   sbatch -J stiff_tp+0.2 job_stiffness.sh  8 1  0.2   0.0
#   sbatch -J stiff_tp-0.2 job_stiffness.sh  8 1 -0.2   0.0
#   sbatch -J stiff_tn-0.5 job_stiffness.sh 12 2  0.0  -0.5
#
# The first two arguments are U and t, and they are not decoration: the hopping
# sweep renormalises them so that mean-field U/t_eff is held fixed, so the t_n =
# -0.5 system *is* U = 12, t = 2 while the t' systems are U = 8, t = 1.  They have
# to match the system being started from -- run_fnqs.py refuses otherwise -- and
# the stiffness of the three is comparable only in units of each one's own t,
# which is what stiffness.py quotes.

U=${1:?usage: sbatch [-J name] job_stiffness.sh <U> <t> <tprime> <tn>}
T=${2:?need t}
TP=${3:?need tprime}
TN=${4:?need tn}

# the trained phase diagram the state comes from, and the filling
SOURCE=${SOURCE:-states/fNQS_hopping_L8_Ne62_U8.0_t1.0_Nmc64_sbp16_4_6_lr0.005}
NE=${NE:-62}

# 2*N_TWIST+1 twists over [-FLUX_MAX, FLUX_MAX] pi.  Small enough that the quartic
# term stays a correction, large enough that the current slope is resolved; see the
# error table in stiffness.py's docstring before changing it.
N_TWIST=${N_TWIST:-3}
FLUX_MAX=${FLUX_MAX:-0.05}
# per twist, and a multiple of the task count (8 here)
N_MC=${N_MC:-512}
# The measurement batch is what the stiffness is actually fitted from -- the
# per-step curves are only a convergence diagnostic -- and it is paid for once at
# the end rather than per step, so it is worth more than the training batch is.
# 8192 chains put sigma(dJ/dtheta) at roughly 0.03 against a signal of order 0.3,
# which is the error table in stiffness.py's docstring.
N_MC_MEASURE=${N_MC_MEASURE:-8192}
N_STEPS=${N_STEPS:-1000}

source ~/Emery_Project/tachys_arch_env/bin/activate
srun python run_fnqs.py \
    --L 8 --Ne "$NE" --U "$U" --t "$T" --tprime "$TP" --tn "$TN" \
    --mode flux --n_twist "$N_TWIST" --flux_max "$FLUX_MAX" \
    --N_mc_per_system "$N_MC" --N_mc_measure "$N_MC_MEASURE" \
    --N_steps "$N_STEPS" --eta 0.005 \
    --nhead 16 --f 4 --num_layers 6 --film_hidden 64 --add_pairing_bias 0 \
    --from_phase_diagram "$SOURCE" --at "tprime=$TP,tn=$TN"
