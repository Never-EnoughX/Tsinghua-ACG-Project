#!/bin/bash
#SBATCH --job-name=naiwa-cycles
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=18G
#SBATCH --time=04:00:00
#SBATCH --output=naiwa-%A-%a.log
# Submit from the cluster project root. Supply --gres=gpu:h100:1 on a GPU worker.
# The default release is canonical/. Override NAIWA_RELEASE for another copy.
set -euo pipefail
root=${NAIWA_CLUSTER_ROOT:-${SLURM_SUBMIT_DIR:?}}
release=${NAIWA_RELEASE:-"$root/canonical"}
queue=${NAIWA_QUEUE:-"$root/batches"}
python=${LOTUS_PYTHON:-"$root/env-offline/bin/python"}
export BLENDER=${LOTUS_BLENDER:-"$root/tools/blender-5.2.2-linux-x64/blender"}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-6}
export LD_LIBRARY_PATH="$root/tools/compat/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export OPTIX_CACHE_PATH="$root/tools/optix-cache" CUDA_CACHE_PATH="$root/tools/cuda-cache"
cd "$release/Naiwa_Final/variants/lotus_buoyant"
action=${1:?Choose prepare, worker, status or assemble}
shift
if [[ "$action" == worker ]]; then
    case "${1:-}" in
        gpu) unset NAIWA_CYCLES_CPU
             nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv ;;
        cpu) export NAIWA_CYCLES_CPU=1 ;;
        *) echo "Specify the worker device as cpu or gpu" >&2; exit 2 ;;
    esac
    shift
fi
exec "$python" cluster/render_queue.py "$action" --queue "$queue" "$@"
