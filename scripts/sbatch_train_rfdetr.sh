#!/bin/bash
#SBATCH -N 1
#SBATCH --constraint="gpu"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --account=PAS2699
#SBATCH --partition=quad
#SBATCH --clusters=ascend
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --job-name=rfdetr_sh17
#SBATCH --output=/users/PAS2699/pratham2210/ppe-compliance/outputs/slurm/rfdetr_sh17_%j.out

set -euo pipefail

PROJECT_ROOT="/users/PAS2699/pratham2210/ppe-compliance"
mkdir -p "${PROJECT_ROOT}/outputs/slurm"

cd "${PROJECT_ROOT}"
module load python/3.12
source .venv/bin/activate

echo "=== RF-DETR Large on SH17 ==="
echo "node: $(hostname)"
echo "start: $(date)"
nvidia-smi -L || true

python scripts/train_full.py \
  --dataset-dir data/sh17_rfdetr \
  --output-dir outputs/rfdetr_large \
  --epochs 50 \
  --batch-size 4 \
  --grad-accum-steps 4 \
  --lr 1e-4

echo "end: $(date)"
echo "checkpoints: ${PROJECT_ROOT}/outputs/rfdetr_large"
