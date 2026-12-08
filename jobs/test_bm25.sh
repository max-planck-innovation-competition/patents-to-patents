#!/usr/bin/env bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000
#SBATCH --time=1:00:00

set -euo pipefail

PYTHON=$1

# The test data path is read from config.toml
cd "$SLURM_SUBMIT_DIR"

srun "$PYTHON" -m src.main test-bm25
