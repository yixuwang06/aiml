"""Keep every annotated hand in the pinned HaGRID 30k release."""

import argparse
from collections import Counter, defaultdict
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from data_prep import ARCHIVE_SHA256, REVISION, SOURCE, SPLITS, subject_split, target_boxes


CLASSES = ["palm", "fist", "like", "other"]
NUM_IMAGES = 31_833


def ensure_image(archive, entry, existing, output):
    for candidate in (output, existing):
        if not candidate.is_file():
            continue
        if candidate.stat().st_size != entry.file_size:
            raise ValueError(f"Image size differs from source archive: {candidate}")
        if candidate == output:
            return "already_available"
        try:
            os.link(existing, output)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            output.symlink_to(os.path.relpath(existing.resolve(), output.parent.resolve()))
        return "reused"
    with NamedTemporaryFile(dir=output.parent, delete=False) as temp:
        temp.write(archive.read(entry))
    os.replace(temp.name, output)
    return "extracted"


def atomic_write(path, text):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        temp.write(text)
    os.replace(temp.name, path)


def prepare(zip_path, existing, output):
    digest = hashlib.sha256()
    with zip_path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Unexpected HaGRID archive SHA-256")
    (output / "images").mkdir(parents=True, exist_ok=True)
    manifests = output / "manifests"
    manifests.mkdir(exist_ok=True)
    rows = {s: [] for s in SPLITS}
    storage = Counter()
    with ZipFile(zip_path) as archive:
        groups = defaultdict(list)
        for entry in archive.infolist():
            path = PurePosixPath(entry.filename)
            if path.suffix.lower() == ".jpg":
                groups[path.parent.name.removeprefix("train_val_")].append((path.stem, entry))
        if len(groups) != 18 or sum(map(len, groups.values())) != NUM_IMAGES:
            raise ValueError("The archive must contain all 18 image groups and 31,833 images")
        label_ids = {label: 3 for label in [*groups, "no_gesture"]}
        label_ids.update({label: i for i, label in enumerate(CLASSES[:3])})
        for group, images in sorted(groups.items()):
            with archive.open(f"hagrid-sample-30k-384p/ann_train_val/{group}.json") as f:
                ann = json.load(f)
            for uid, entry in sorted(images, key=lambda item: item[0]):
                obj = ann[uid]
                subject, raw = obj["user_id"], obj["labels"]
                if not subject or any(label not in label_ids for label in raw):
                    raise ValueError(f"Missing subject or unrecognized annotation in {uid}")
                boxes, labels = target_boxes(obj, label_ids)
                relative = f"images/{group}_{uid}.jpg"
                status = ensure_image(archive, entry, existing / relative, output / relative)
                storage[status] += 1
                rows[subject_split(subject)].append(dict(image=relative, boxes=boxes, labels=labels,
                    raw_labels=raw, user_id=subject, source_gesture=group))
    stats = dict(source=SOURCE, revision=REVISION, archive_sha256=ARCHIVE_SHA256,
                 source_images=NUM_IMAGES, classes=CLASSES, subject_split_target=[0.75, 0.10, 0.15],
                 source_image_groups={k:len(v) for k,v in sorted(groups.items())},
                 storage=dict(storage), splits={})
    seen = set()
    total_boxes = 0
    for split, records in rows.items():
        subjects = {r["user_id"] for r in records}
        if not seen.isdisjoint(subjects):
            raise ValueError(f"Subject overlap in {split}")
        seen.update(subjects)
        raw_counts = Counter(v for r in records for v in r["raw_labels"])
        class_counts = Counter(CLASSES[i] for r in records for i in r["labels"])
        n_boxes = sum(class_counts.values())
        if n_boxes != sum(raw_counts.values()):
            raise ValueError(f"Lost raw hand annotations in {split}")
        total_boxes += n_boxes
        stats["splits"][split] = dict(images=len(records), subjects=len(subjects), boxes=n_boxes,
            empty_images=sum(not r["boxes"] for r in records),
            no_command_images=sum(not any(i < 3 for i in r["labels"]) for r in records),
            boxes_by_class=dict(class_counts), boxes_by_raw_label=dict(sorted(raw_counts.items())))
        lines = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
        atomic_write(manifests / f"{split}.jsonl", lines)
    stats.update(subjects=len(seen), boxes=total_boxes)
    atomic_write(manifests / "classes.json", json.dumps(CLASSES, indent=2) + "\n")
    atomic_write(manifests / "summary.json", json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--existing", default=Path("data"), type=Path)
    parser.add_argument("--out", default=Path("data_full"), type=Path)
    args = parser.parse_args()
    prepare(args.zip, args.existing, args.out)
