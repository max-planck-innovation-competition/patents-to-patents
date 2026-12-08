#!/usr/bin/env bash
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=92500
#SBATCH --time=1:00:00

set -euo pipefail

MODEL_NAME=$1
PYTHON=$2
PROJECT_ROOT=$SLURM_SUBMIT_DIR

# The test data path is read from config.toml
cd "$PROJECT_ROOT"

for pooling in cls mean; do
    srun "$PYTHON" -m src.main test-ranking \
        --test-model-path "$PROJECT_ROOT/pretrained_models/$MODEL_NAME" \
        --pooling "$pooling"
done
