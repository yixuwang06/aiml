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
#SBATCH --output=slurm-%j.log
set -eu -o pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/miniconda3/envs/dl/bin:$PATH"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python - <<'PY'
import os, socket, torch
name = torch.cuda.get_device_name(0)
assert torch.cuda.device_count() == 1 and "5090" in name, name
print("job", os.environ["SLURM_JOB_ID"], socket.gethostname(), name, torch.__version__)
PY
python -u fetch_inputs.py --out inputs --workers 8
bash run_ready.sh
