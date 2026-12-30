#!/bin/bash
# Template: replace account and partition with the values of the host system.
#SBATCH --job-name=pathmil
#SBATCH --account=CHANGE_ME
#SBATCH --partition=CHANGE_ME
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
srun bash -c 'python scripts/extract_features.py data/slides data/features/$ENCODER \
  --encoder $ENCODER --shard $SLURM_PROCID --shards $SLURM_NTASKS'
