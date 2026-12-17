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
srun python run_fnqs.py
