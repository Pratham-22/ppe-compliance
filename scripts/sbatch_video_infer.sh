#!/bin/bash
#SBATCH -N 1
#SBATCH --constraint="gpu"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --account=PAS2699
#SBATCH --partition=quad
#SBATCH --clusters=ascend
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=ppe_infer
#SBATCH --output=/users/PAS2699/pratham2210/ppe-compliance/outputs/slurm/ppe_infer_%j.out

set -euo pipefail

PROJECT_ROOT="/users/PAS2699/pratham2210/ppe-compliance"
cd "${PROJECT_ROOT}"
module load python/3.12
source .venv/bin/activate

echo "=== PPE video inference ==="
echo "node: $(hostname)"
echo "start: $(date)"
nvidia-smi -L || true

python scripts/export_checkpoint.py \
  --last-ckpt outputs/rfdetr_large/last.ckpt \
  --template outputs/rfdetr_large/checkpoint_best_regular.pth \
  --output outputs/rfdetr_large/checkpoint_epoch44.pth

python scripts/video_infer.py \
  --video data/videos/factory_floor_demo.mp4 \
  --checkpoint outputs/rfdetr_large/checkpoint_epoch44.pth \
  --output-video outputs/inference/factory_floor_annotated.mp4 \
  --output-json outputs/inference/factory_floor_analytics.json \
  --device cuda

echo "end: $(date)"
