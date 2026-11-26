#!/bin/bash -l

#SBATCH -D ./
#SBATCH -J mnist-lapl-sharp
#SBATCH --time=0-8:00:00

#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:1

srun uv run ./exps/mnist_1.sh lapl_sharp
