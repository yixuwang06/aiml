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
model=augmented
if [[ -e runs/selected.txt ]]; then
    model=$(<runs/selected.txt)
fi
case "$model" in
    augmented|gated) ;;
    *) echo "Expected augmented or gated in runs/selected.txt" >&2; exit 1 ;;
esac
test -s "runs/$model/detector.ts" && test -s "runs/$model/metadata.json" || {
    echo "Missing exported detector.ts or metadata.json in runs/$model" >&2
    exit 1
}
for asset in runs/locator/{detector.ts,metadata.json} runs/roi/{classifier.ts,metadata.json}; do
    [[ -s "$asset" ]] || { echo "Missing two-stage camera asset: $asset" >&2; exit 1; }
done
exec python demo_server.py --run "runs/$model" --locator runs/locator --roi runs/roi --bind "$(hostname -s)" \
    --key-file "demo-$SLURM_JOB_ID.key"
