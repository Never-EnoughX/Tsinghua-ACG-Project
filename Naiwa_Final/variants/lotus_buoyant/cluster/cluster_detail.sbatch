#!/bin/bash
#SBATCH --job-name=lotus-detail
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=20G
#SBATCH --time=01:00:00
#SBATCH --output=detail-%j.log
set -eu
root=${NAIWA_CLUSTER_ROOT:-${SLURM_SUBMIT_DIR:?}}
cd "$root/canonical/Naiwa_Final/variants/lotus_buoyant"
export LD_LIBRARY_PATH="$root/tools/compat/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export OPTIX_CACHE_PATH="$root/tools/optix-cache" CUDA_CACHE_PATH="$root/tools/cuda-cache"
export OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
python="$root/env-offline/bin/python"
blender="$root/tools/blender-5.2.2-linux-x64/blender"
case "${1:?Choose preview, render or encode}" in
    preview)
        poses=(A B C)
        export NAIWA_DETAIL_POSE="${poses[${SLURM_ARRAY_TASK_ID:?}]}"
        exec "$python" cluster/cluster_detail.py preview --blender "$blender" ;;
    render)
        nvidia-smi --query-gpu=name --format=csv,noheader
        exec "$python" cluster/cluster_detail.py render --lane "${SLURM_ARRAY_TASK_ID:?}" --lanes "${2:-8}" --blender "$blender" ;;
    encode)
        exec "$python" cluster/cluster_detail.py encode --lanes "${2:-8}" --blender "$blender" --package "$root/detail-verified.zip" ;;
    *) exit 2 ;;
esac
