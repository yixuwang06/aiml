#!/bin/bash
#SBATCH --job-name=gesture5090
#SBATCH --account=stu
#SBATCH --partition=Students
#SBATCH --qos=qos_stu_default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:RTX5090:1
#SBATCH --exclude=anode[16-23]
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=demo-%j.log
set -eu -o pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/miniconda3/envs/dl/bin:$PATH"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
umask 077
test -s runs/augmented/detector.ts && test -s runs/augmented/metadata.json || {
    echo "Missing exported runs/augmented/detector.ts or metadata.json" >&2
    exit 1
}
exec python demo_server.py --run runs/augmented --bind "$(hostname -s)" \
    --key-file "demo-$SLURM_JOB_ID.key"
