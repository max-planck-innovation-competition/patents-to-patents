#!/usr/bin/env bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000
#SBATCH --time=1:00:00

set -euo pipefail

TEST_DATA_TYPE=$1
TEST_DATA_PATH=$2
PYTHON=$3

cd "$SLURM_SUBMIT_DIR"

srun "$PYTHON" -m src.main test-bm25 \
    --test-data-type "$TEST_DATA_TYPE" \
    --test-dataset-path "$TEST_DATA_PATH"
