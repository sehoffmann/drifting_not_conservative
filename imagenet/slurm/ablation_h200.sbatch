#!/bin/bash -l

#SBATCH -D ./
#SBATCH -J abl-h200
#SBATCH --time=1-00:00:00

#SBATCH --nodes=1
#SBATCH --partition="gpu"
#SBATCH --ntasks-per-node=1

#SBATCH --gres=gpu:h200:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0

set -e

module purge

export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8

DATE="$(date '+%Y-%m-%d')"
CONFIG="${CONFIG:-configs/gen/latent_ablation_h200.yaml}"
WORKDIR="${WORKDIR:-runs/gen_latent_ablation_$DATE}"

export WORKDIR

# Train
srun uv run python main.py --gen --config $CONFIG --workdir "$WORKDIR"

# Evaluate
echo "Running inference..."
srun ./slurm/cfg_sweep_small.sh

# Collect metrics
uv run python slurm/collect_metrics.py --single "$WORKDIR"