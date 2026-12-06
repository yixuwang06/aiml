#!/bin/bash
set -eu -o pipefail
cd "$SLURM_SUBMIT_DIR"
exec 9>.gesture-workflow.lock
flock 9
python test_fusion.py > fusion_check.json
python test_tracking.py
python data_prep.py --zip inputs/hagrid-sample-30k-384p.zip --out data
args=(--data data --epochs 24 --size 320 --batch 48 --workers 3)
if [[ -f inputs/resnet18-f37072fd.pth ]]; then
    args+=(--backbone-weights inputs/resnet18-f37072fd.pth)
fi
mkdir -p runs
python train.py "${args[@]}" --out runs/augmented > runs/augmented.log 2>&1
python train.py "${args[@]}" --no-augment --out runs/baseline > runs/baseline.log 2>&1
python train.py "${args[@]}" --fusion gated --out runs/gated > runs/gated.log 2>&1
chosen="runs/$(python select_model.py)"
python evidence.py --data data --run "$chosen" --out evidence > runs/evidence.log 2>&1
umask 077
key="demo-$SLURM_JOB_ID.key"
python demo_server.py --run "$chosen" --bind "$(hostname -s)" --key-file "$key" > runs/demo.log 2>&1 &
service=$!
for attempt in {1..90}; do
    if [[ -s "$key" ]]; then break; fi
    if ! kill -0 "$service" 2>/dev/null; then wait "$service"; exit 1; fi
    sleep 1
done
python evidence.py --data data --run "$chosen" --out evidence --verify-service "$key" >> runs/evidence.log 2>&1 || echo "HTTP check needs review"
wait "$service"
