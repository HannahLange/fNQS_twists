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

source ~/Emery_Project/tachys_arch_env/bin/activate
srun python run_fnqs.py --L 8 --Ne 56 --U 8.0 --t 1.0 --mode V --values_a -1.0 -0.9 -0.8 -0.7 -0.6 -0.5 -0.4 -0.3 -0.2 -0.1 --grid axes --N_mc 8096 --nhead 16 --f 4 --num_layers 6 --film_hidden 64 --add_pairing_bias 0 --eta 0.005 --load_checkpoint states/fNQS_V_L8_Ne56_U8.0_t1.0_Nmc736_sbp16_4_6_lr0.005/checkpoints --measure_only energy bonds paircond mixed translation
