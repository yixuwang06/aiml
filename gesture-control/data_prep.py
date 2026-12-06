"""Prepare subject-disjoint gesture detection manifests from the HaGRID 30k ZIP."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


ARCHIVE_SHA256 = "575efb79315ee0de1415bbbacb0ded975ad156cb7c43b1538f27a91c29134861"
SOURCE = "https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p"
REVISION = "40b00da827c57b98efb5bc73f5abf49307c713d4"
SPLITS = ("train", "val", "test")


def fraction(key):
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def subject_split(user_id):
    value = fraction("gesture-subject-v1/" + user_id)
    if value < 0.75:
        return "train"
    if value < 0.85:
        return "val"
    return "test"


def target_boxes(annotation, label_ids):
    if len(annotation["bboxes"]) != len(annotation["labels"]):
        raise ValueError("Unequal number of boxes and labels")
    boxes, labels = [], []
    for label, box in zip(annotation["labels"], annotation["bboxes"]):
        if label not in label_ids:
            continue
        x, y, width, height = box
        if not all(math.isfinite(c) for c in box):
            raise ValueError(f"Nonfinite box {box}")
        left, top, right, bottom = max(0, x), max(0, y), min(1, x + width), min(1, y + height)
        if left >= right or top >= bottom:
            raise ValueError(f"Empty box after clipping {box}")
        boxes.append([left, top, right, bottom])
        labels.append(label_ids[label])
    return boxes, labels


def prepare(archive_path, output, classes, negative_rate):
    if len(set(classes)) != len(classes) or not 0 <= negative_rate <= 1:
        raise ValueError("Provide distinct classes and a negative rate in [0, 1]")
    digest = hashlib.sha256()
    with archive_path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Archive SHA-256 differs from the pinned HaGRID 30k release")

    image_dir = output / "images"
    manifest_dir = output / "manifests"
    image_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    label_ids = {name: i for i, name in enumerate(classes)}
    records = {split: [] for split in SPLITS}
    with ZipFile(archive_path) as z:
        groups = {}
        for entry in z.namelist():
            path = PurePosixPath(entry)
            if path.suffix.lower() == ".jpg":
                group = path.parent.name.removeprefix("train_val_")
                groups.setdefault(group, []).append((path.stem, entry))
        if set(classes) - groups.keys():
            raise ValueError(f"Choose target gestures from {sorted(groups)}")

        for group, images in sorted(groups.items()):
            with z.open(f"hagrid-sample-30k-384p/ann_train_val/{group}.json") as f:
                annotations = json.load(f)
            for uid, entry in sorted(images):
                annotation = annotations[uid]
                subject = annotation["user_id"]
                if not subject:
                    raise ValueError(f"Missing subject ID for {uid}")
                boxes, labels = target_boxes(annotation, label_ids)
                if not boxes and fraction("gesture-negative-v1/" + uid) >= negative_rate:
                    continue
                relative_path = f"images/{group}_{uid}.jpg"
                (output / relative_path).write_bytes(z.read(entry))
                records[subject_split(subject)].append({
                    "image": relative_path,
                    "boxes": boxes,
                    "labels": labels,
                    "user_id": subject,
                    "source_gesture": group,
                })

    stats = {
        "source": SOURCE, "revision": REVISION, "archive_sha256": ARCHIVE_SHA256,
        "source_images": sum(map(len, groups.values())), "classes": classes,
        "negative_sample_rate": negative_rate, "subject_split_target": [0.75, 0.10, 0.15],
        "splits": {},
    }
    seen_subjects = set()
    for split, rows in records.items():
        subjects = {row["user_id"] for row in rows}
        if not seen_subjects.isdisjoint(subjects):
            raise ValueError("Subject overlap between splits")
        seen_subjects.update(subjects)
        counts = Counter(classes[i] for row in rows for i in row["labels"])
        if set(counts) != set(classes):
            raise ValueError(f"Missing class in {split}")
        stats["splits"][split] = {
            "images": len(rows), "subjects": len(subjects),
            "negative_images": sum(not row["boxes"] for row in rows),
            "boxes_by_class": dict(counts),
        }
        with (manifest_dir / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
    for name, data in [("classes", classes), ("summary", stats)]:
        (manifest_dir / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True, help="Pinned hagrid-sample-30k-384p.zip")
    parser.add_argument("--out", type=Path, required=True, help="Data root for images/ and manifests/")
    parser.add_argument("--classes", nargs="+", default=["palm", "fist", "like"])
    parser.add_argument("--negative-rate", type=float, default=0.08,
                        help="Deterministic retention probability for images with no target hand")
    args = parser.parse_args()
    prepare(args.zip, args.out, args.classes, args.negative_rate)
