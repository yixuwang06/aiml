#!/bin/bash
set -eu -o pipefail
cd "$SLURM_SUBMIT_DIR"
exec 9>.gesture-workflow.lock
flock 9
python test_fusion.py > fusion_check.json
python -m unittest test_tracking test_camera_detector
python data_prep.py --zip inputs/hagrid-sample-30k-384p.zip --out data
args=(--data data --epochs 24 --size 320 --batch 48 --workers 3
      --backbone-weights inputs/resnet18-f37072fd.pth)
mkdir -p runs
python train.py "${args[@]}" --out runs/augmented > runs/augmented.log 2>&1
python train.py "${args[@]}" --no-augment --out runs/baseline > runs/baseline.log 2>&1
python train.py "${args[@]}" --fusion gated --out runs/gated > runs/gated.log 2>&1
chosen="runs/$(python select_model.py)"
python evidence.py --data data --run "$chosen" --out evidence > runs/evidence.log 2>&1
python prepare_full.py --zip inputs/hagrid-sample-30k-384p.zip --existing data --out data_full
python train.py --data data_full --out runs/locator --hand-locator --init-detector "$chosen/best.pt" \
    --epochs 10 --epoch-samples 8192 --size 288 --batch 48 --workers 3 --lr .0006 > runs/locator.log 2>&1
python train_roi.py --data data_full --out runs/roi --backbone-weights inputs/resnet18-f37072fd.pth \
    --size 144 --epochs 12 --samples-per-epoch 8192 --batch 96 --workers 2 \
    --cache-dir "${SLURM_TMPDIR:-/tmp}/gesture_roi_$SLURM_JOB_ID" > runs/roi.log 2>&1
camera_args=(--run "$chosen" --locator runs/locator --roi runs/roi)
python evaluate_camera.py "${camera_args[@]}" --split val --out evidence/camera_eval_val.json
python evaluate_camera.py "${camera_args[@]}" --split test --out evidence/camera_eval.json
cp data/manifests/summary.json fusion_check.json runs/selection.json evidence/
cp data_full/manifests/summary.json evidence/full_summary.json
for name in baseline augmented gated locator roi; do
    mkdir -p "evidence/$name"
    cp "runs/$name/history.json" "runs/$name/metrics.json" "evidence/$name/"
done
umask 077
key="demo-$SLURM_JOB_ID.key"
python demo_server.py "${camera_args[@]}" --bind "$(hostname -s)" --key-file "$key" > runs/demo.log 2>&1 &
service=$!
for attempt in {1..90}; do
    if [[ -s "$key" ]]; then break; fi
    if ! kill -0 "$service" 2>/dev/null; then wait "$service"; exit 1; fi
    sleep 1
done
python evidence.py --data data --run "$chosen" --out evidence --verify-service "$key" >> runs/evidence.log 2>&1 || echo "HTTP check needs review"
wait "$service"
