"""Compare the deployed single-stage RGB and self-trained two-stage camera paths on a subject-held-out HaGRID split."""
import argparse
import hashlib
import io
import json
import os
import socket
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from demo_server import Detector, NEAR_SIDE, iou


NEUTRAL = ("dislike", "ok", "peace", "stop")
TARGET_FRACTION = 0.50


def camera_jpeg(image):
    size = tuple(max(1, round(x * min(1.0, 384 / max(image.size)))) for x in image.size)
    image = image.resize(size, Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=62)
    return buf.getvalue()


def zoom(image, box):
    width, height = image.size
    x1, y1, x2, y2 = np.array(box) * [width, height, width, height]
    side = max(1, min(width, height, round(max(x2-x1, y2-y1) / TARGET_FRACTION)))
    left = min(width-side, max(0, round((x1+x2-side)/2)))
    top = min(height-side, max(0, round((y1+y2-side)/2)))
    new_box = np.clip((np.array([x1, y1, x2, y2]) - [left, top, left, top]) / side, 0, 1)
    return image.crop((left, top, left+side, top+side)), new_box.tolist()


def dim_hand(image, box):
    x1, y1, x2, y2 = box
    row, col = np.ogrid[:image.height, :image.width]
    dx = ((col+0.5)/image.width - (x1+x2)/2) / max(x2-x1, 1e-6)
    dy = ((row+0.5)/image.height - (y1+y2)/2) / max(y2-y1, 1e-6)
    gain = 1 - 0.42 * np.exp(-2 * (dx**2 + dy**2))
    return Image.fromarray(np.uint8(np.asarray(image) * gain[:, :, None]))


def neutral_examples(rows, archive):
    examples = []
    with ZipFile(archive) as z:
        for group in NEUTRAL:
            annotations = json.loads(z.read(f"hagrid-sample-30k-384p/ann_train_val/{group}.json"))
            chosen = 0
            for row in rows:
                if row["labels"] or row["source_gesture"] != group:
                    continue
                uid = Path(row["image"]).stem.removeprefix(group+"_")
                entry = annotations[uid]
                boxes = [xywh for label, xywh in zip(entry["labels"], entry["bboxes"]) if label == group]
                if len(boxes) != 1:
                    continue
                x, y, w, h = boxes[0]
                box = [max(x, 0), max(y, 0), min(1, x+w), min(1, y+h)]
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                examples.append((row, group, box))
                chosen += 1
                if chosen == 20:
                    break
    return examples


def emitted(detector, jpeg):
    result = detector.infer_with_source(jpeg)
    return sorted(result["boxes"], key=lambda b: -b["score"]), result


def full_eval(root, rows, classes, detectors):
    from train import detection_metrics

    predictions = {name: [] for name in detectors}
    sources = {name: Counter() for name in detectors}
    for index, row in enumerate(rows, 1):
        with Image.open(root / row["image"]) as image:
            jpeg = camera_jpeg(image.convert("RGB"))
        for name, detector in detectors.items():
            boxes, result = emitted(detector, jpeg)
            sources[name][result["source"]] += 1
            predictions[name].append(np.array([
                [*b["box"], b["score"], classes.index(b["label"])] for b in boxes
            ], dtype=float).reshape(-1, 6))
        if index % 200 == 0:
            print(f"Full frames: {index}/{len(rows)}", flush=True)
    out = {}
    for name, preds in predictions.items():
        # Each Detector has applied its locked deployment thresholds. Count all emitted boxes.
        stats = detection_metrics(rows, preds, classes, fixed_threshold=0.0)
        negatives = [p for row, p in zip(rows, preds) if not row["labels"]]
        stats.update(negative_images=len(negatives), negative_images_activated=sum(len(p)>0 for p in negatives),
                     source_images=dict(sources[name]))
        out[name] = stats
    return out


def closeup_eval(root, examples, detectors, *, positive):
    out = {}
    for row, truth, original_box in examples:
        with Image.open(root / row["image"]) as source:
            close, box = zoom(source.convert("RGB"), original_box)
        for lighting, image in (("normal", close), ("shadow", dim_hand(close, box))):
            jpeg = camera_jpeg(image)
            for name, detector in detectors.items():
                emitted_boxes, result = emitted(detector, jpeg)
                best = emitted_boxes[0] if emitted_boxes else None
                label = best["label"] if best else "none"
                stats = out.setdefault(lighting, {}).setdefault(name, {}).setdefault(truth, {
                    "images": 0, "top_label_counts": Counter(), "source_images": Counter(), "roi_decisions": Counter(),
                    "activated": 0, **({"top_correct": 0, "top_correct_iou50": 0} if positive else {})})
                stats["images"] += 1
                stats["top_label_counts"][label] += 1
                stats["source_images"][result["source"]] += 1
                if name == "two_stage":
                    stats["roi_decisions"]["frames_without_locator_box"] += int(not result["locator_count"])
                    stats["roi_decisions"]["frames_without_near_proposal"] += int(not result["roi_hands"])
                    for hand in result["roi_hands"]:
                        stats["roi_decisions"]["from_"+hand["proposal_source"]] += 1
                        decision = hand["roi_label"] if hand["accepted"] else (
                            "rejected_other" if hand["roi_label"] == "other" else "rejected_low_score")
                        stats["roi_decisions"][decision] += 1
                stats["activated"] += int(best is not None)
                if positive:
                    stats["top_correct"] += int(label == truth)
                    stats["top_correct_iou50"] += int(label == truth and iou(best["box"], box) >= .50)
    return out


def diagnostic_counts(path, detectors):
    counts = {name: Counter() for name in detectors}
    for item in sorted(path.iterdir()):
        if not item.is_file() or item.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        with Image.open(item) as image:
            jpeg = camera_jpeg(image.convert("RGB"))
        for name, detector in detectors.items():
            boxes, _ = emitted(detector, jpeg)
            counts[name][boxes[0]["label"] if boxes else "none"] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--locator", type=Path, required=True)
    parser.add_argument("--roi", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=Path("inputs/hagrid-sample-30k-384p.zip"))
    parser.add_argument("--out", type=Path, help="Defaults to camera_eval_val.json for val, camera_eval.json for test")
    parser.add_argument("--diagnostic-dir", type=Path, help="Optional separate, unlabeled diagnostic folder; counts only")
    args = parser.parse_args()
    if args.out is None:
        args.out = Path("camera_eval_val.json" if args.split == "val" else "camera_eval.json")
    classes = json.loads((args.data/"manifests/classes.json").read_text())
    manifest = (args.data/"manifests"/f"{args.split}.jsonl").read_bytes()
    rows = sorted(map(json.loads, manifest.splitlines()), key=lambda r: r["image"])
    if args.split == "test" and len(rows) != 1189:
        raise ValueError("Expected the complete 1,189-image coursework test manifest")
    positives = []
    for index, name in enumerate(classes):
        eligible = [r for r in rows if r["labels"] == [index] and len(r["boxes"]) == 1]
        if len(eligible) < 50:
            raise ValueError(f"Fewer than 50 single-target images for {name}")
        positives.extend((r, name, r["boxes"][0]) for r in eligible[:50])
    neutral = neutral_examples(rows, args.archive)
    if {group for _, group, _ in neutral} != set(NEUTRAL):
        raise ValueError("Missing a prespecified non-command class")
    output = {
        "split": args.split, "images": len(rows),
        f"{args.split}_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "classes": classes, "run": args.run.name,
        "rgb_sha256": hashlib.sha256((args.run/"detector.ts").read_bytes()).hexdigest(),
        "locator_sha256": hashlib.sha256((args.locator/"detector.ts").read_bytes()).hexdigest(),
        "roi_sha256": hashlib.sha256((args.roi/"classifier.ts").read_bytes()).hexdigest(),
        "job": os.environ.get("SLURM_JOB_ID"), "node": socket.gethostname(),
        "protocol": {
            "camera": "RGB bilinear, longest edge <=384, JPEG quality 62 (Pillow approximation to browser encoder)",
            "full": f"{len(rows):,} subject-held-out course {args.split} images. AP50 is truncated at the respective deployment cutoffs; PR/F1 and negative-image activation count all emitted boxes.",
            "closeup": "First 50 single-target images in selected split per class, sorted by path. Center square crop on the annotated target; max target side aims at 50% of crop. Constrain crop to source image. GT boxes used only to construct and score this diagnostic, unavailable in live use.",
            "shadow": "Multiply pixels by 1 - 0.42 exp(-2 (dx^2+dy^2)); offsets from annotated center are divided by box width and height.",
            "neutral": "Up to first 20 negative images in selected split per prespecified source gesture with exactly one annotated source-gesture box; same zoom/shadow protocol. Activation is a frame-level FP, not a temporal command.",
        },
    }
    raw = Detector(args.run)
    two_stage = Detector(args.run, locator=args.locator, roi=args.roi)
    detectors = {"rgb": raw, "two_stage": two_stage}
    output.update(device=raw.gpu, rgb_score_threshold=raw.meta["score_threshold"],
                  locator_proposal_threshold=two_stage.loc_threshold,
                  roi_accept_threshold=two_stage.roi_meta["score_threshold"], near_side_threshold=NEAR_SIDE)
    output["full"] = full_eval(args.data, rows, classes, detectors)
    print(f"Full {args.split} complete; evaluating fixed close-up sets", flush=True)
    output["closeup"] = closeup_eval(args.data, positives, detectors, positive=True)
    output["neutral_closeup"] = closeup_eval(args.data, neutral, detectors, positive=False)
    if args.diagnostic_dir:
        output["unlabeled_diagnostic_top_class_counts"] = diagnostic_counts(args.diagnostic_dir, detectors)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix+".tmp")
    tmp.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")
    tmp.replace(args.out)
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
