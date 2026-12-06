"""Train a four-class hand-crop classifier from ordinary ImageNet weights on HaGRID."""
import argparse
import hashlib
import io
import json
import os
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from roi_model import CLASSES, CONTEXT, PAD_RGB, ROIClassifier, square_crop


IMAGENET_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
BACKGROUND_RATE_WITHIN_OTHER = 0.12


def save_json(path, value):
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    part.replace(path)


def jitter(box, width, height):
    x1, y1, x2, y2 = box
    side = max((x2-x1)*width, (y2-y1)*height)
    dx, dy = random.uniform(-.08, .08)*side/width, random.uniform(-.08, .08)*side/height
    return [x1+dx, y1+dy, x2+dx, y2+dy]


def background_box(boxes, width, height):
    for _ in range(24):
        side = random.uniform(.10, .35) * min(width, height)
        w, h = side/width, side/height
        x, y = random.uniform(0., 1-w), random.uniform(0., 1-h)
        if all(x+w <= a or x >= c or y+h <= b or y >= d for a, b, c, d in boxes):
            return [x, y, x+w, y+h]
    return None


def augment(crop):
    if random.random() < .5:
        crop = ImageOps.mirror(crop)
    crop = crop.rotate(random.uniform(-14, 14), Image.Resampling.BILINEAR, fillcolor=PAD_RGB)
    crop = ImageEnhance.Color(crop).enhance(random.uniform(.7, 1.25))
    crop = ImageEnhance.Contrast(crop).enhance(random.uniform(.78, 1.22))
    if random.random() < .30:
        gamma, gain = random.uniform(1.15, 1.85), random.uniform(.75, 1.0)
    else:
        gamma, gain = random.uniform(.8, 1.2), random.uniform(.86, 1.17)
    curve = [min(255, round(255 * gain * (v/255)**gamma)) for v in range(256)]
    return crop.point(curve * 3)


class HandCrops(Dataset):
    def __init__(self, root, split, size, cache):
        self.train, self.size = split == "train", size
        self.rows, self.items = [], []
        self.groups = [[] for _ in CLASSES]
        self.cache = cache
        if cache:
            cache.mkdir(parents=True, exist_ok=True)
        for line in (root / "manifests" / (split + ".jsonl")).read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            src = root / row["image"]
            cache_path = (cache / (hashlib.sha256(str(src).encode()).hexdigest()+".img")) if cache else None
            row_id = len(self.rows)
            self.rows.append((src, cache_path, row["boxes"]))
            if len(row["boxes"]) != len(row["labels"]):
                raise ValueError(f"Missing crop label for {src}")
            for box_id, label in enumerate(row["labels"]):
                if not 0 <= label < len(CLASSES):
                    raise ValueError(f"Unknown ROI class {label} in {src}")
                self.groups[label].append(len(self.items))
                self.items.append((row_id, box_id, label))
        if not all(self.groups):
            raise ValueError(f"Missing class in {split}: {[len(g) for g in self.groups]}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        row_id, box_id, label = self.items[index]
        path, local, all_boxes = self.rows[row_id]
        source = path
        if local:
            if not local.exists():
                part = local.with_suffix(f".{os.getpid()}.tmp")
                part.write_bytes(path.read_bytes())
                part.replace(local)
            source = local
        with Image.open(source) as decoded:
            image = decoded.convert("RGB")
        box, context = all_boxes[box_id], CONTEXT
        if self.train:
            background = None
            if label == CLASSES.index("other") and random.random() < BACKGROUND_RATE_WITHIN_OTHER:
                background = background_box(all_boxes, *image.size)
            if background is not None:
                box, context = background, 1.0
            else:
                box = jitter(box, *image.size)
                context *= random.uniform(.88, 1.15)
        crop = square_crop(image, box, self.size, context)
        if self.train:
            crop = augment(crop)
        return torch.from_numpy(np.array(crop)).permute(2, 0, 1), label


class BalancedEpoch(Sampler):
    def __init__(self, groups, count, seed):
        self.groups, self.count, self.seed, self.epoch = groups, count, seed, 0

    def __len__(self):
        return self.count

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        n = len(self.groups)
        ids = np.concatenate([rng.choice(group, self.count//n + int(i < self.count % n), replace=True)
                              for i, group in enumerate(self.groups)])
        rng.shuffle(ids)
        return iter(ids.tolist())


def scores(targets, probabilities, threshold):
    predicted = probabilities.argmax(1)
    predicted[probabilities.max(1) < threshold] = CLASSES.index("other")
    n = len(CLASSES)
    cm = np.bincount(targets*n + predicted, minlength=n*n).reshape(n, n)
    tp = np.diag(cm)
    recall = tp / np.maximum(1, cm.sum(1))
    precision = tp / np.maximum(1, cm.sum(0))
    f1 = 2*tp / np.maximum(1, cm.sum(0) + cm.sum(1))
    by_class = {c: dict(support=int(cm[i].sum()), precision=float(precision[i]),
                        recall=float(recall[i]), f1=float(f1[i])) for i, c in enumerate(CLASSES)}
    return dict(macro_f1=float(f1.mean()), accuracy=float(tp.sum()/cm.sum()), n=int(cm.sum()),
                confusion_matrix=cm.tolist(), per_class=by_class)


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    predictions, labels = [], []
    for images, target in loader:
        images = images.to(device, dtype=torch.float32, non_blocking=True,
                           memory_format=torch.channels_last).div_(255)
        predictions.append(model(images).softmax(1).cpu().numpy())
        labels.append(target.numpy())
    return np.concatenate(labels), np.concatenate(predictions)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--backbone-weights", type=Path, required=True)
    cli.add_argument("--cache-dir", type=Path)
    cli.add_argument("--epochs", type=int, default=12)
    cli.add_argument("--samples-per-epoch", type=int, default=8192)
    cli.add_argument("--size", choices=(128, 144), type=int, default=144)
    cli.add_argument("--batch", type=int, default=96)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--seed", type=int, default=2026)
    args = cli.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or torch.cuda.device_count() != 1 or "5090" not in torch.cuda.get_device_name(0):
        cli.error("Run inside the allocated single RTX 5090 Slurm job")
    if args.epochs < 1 or args.samples_per_epoch < 4 or args.batch < 1 or args.workers < 0:
        cli.error("Invalid training budget")
    if (args.out/"best.pt").exists():
        cli.error("A checkpoint already exists at this output path; choose a fresh run directory")
    if json.loads((args.data/"manifests/classes.json").read_text()) != CLASSES:
        cli.error(f"Manifest class order must be {CLASSES}")
    args.out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    start = time.monotonic()
    root = args.data.resolve()
    train = HandCrops(root, "train", args.size, args.cache_dir)
    val = HandCrops(root, "val", args.size, args.cache_dir)
    loader_args = dict(batch_size=args.batch, num_workers=args.workers, pin_memory=True,
                       persistent_workers=args.workers > 0)
    sampler = BalancedEpoch(train.groups, args.samples_per_epoch, args.seed)
    training = DataLoader(train, sampler=sampler, generator=torch.Generator().manual_seed(args.seed),
                          **loader_args)
    validation = DataLoader(val, **loader_args)
    model = ROIClassifier()
    blob = args.backbone_weights.read_bytes()
    if hashlib.sha256(blob).hexdigest() != IMAGENET_SHA256:
        cli.error("Expected the official ResNet-18 ImageNet-1K weights with SHA-256 " + IMAGENET_SHA256)
    weights = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    for key in ("fc.weight", "fc.bias"):
        del weights[key]
    missing, unexpected = model.load_state_dict(weights, strict=False)
    missing_parameters = {key for key in missing if not key.endswith(".num_batches_tracked")}
    if missing_parameters != {"fc.weight", "fc.bias", "mean", "std"} or unexpected:
        raise RuntimeError(f"ImageNet backbone mismatch: {missing=}, {unexpected=}")
    del blob, weights
    model = model.to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW([{"params": [p for n,p in model.named_parameters() if not n.startswith("fc.")],
                                    "lr": 0.0003}, {"params": model.fc.parameters(), "lr": 0.001}],
                                  weight_decay=0.0002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.00001)
    best_f1, history = -1., []
    for epoch in range(1, args.epochs+1):
        begin = time.monotonic()
        model.train()
        total = torch.zeros((), device=device)
        for images, labels in training:
            pixels = images.to(device, dtype=torch.float32, non_blocking=True,
                               memory_format=torch.channels_last).div_(255)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(pixels), labels, label_smoothing=0.04)
            loss.backward()
            optimizer.step()
            total += loss.detach() * pixels.shape[0]
        targets, probs = predict(model, validation, device)
        stats = scores(targets, probs, 0.)
        point = dict(epoch=epoch, loss=float(total)/len(sampler), val=stats,
                     seconds=round(time.monotonic()-begin, 2))
        history.append(point)
        if stats["macro_f1"] > best_f1:
            best_f1 = stats["macro_f1"]
            checkpoint = dict(epoch=epoch, classes=CLASSES, input_size=args.size, model=model.state_dict())
            tmp = args.out/"checkpoint.tmp"
            torch.save(checkpoint, tmp)
            tmp.replace(args.out/"best.pt")
            best_targets, best_probs = targets, probs
        save_json(args.out/"history.json", history)
        scheduler.step()
        print(f"epoch={epoch} loss={point['loss']:.4f} val_macro_f1={stats['macro_f1']:.4f} "
              f"seconds={point['seconds']}", flush=True)
    del training, validation
    checkpoint = torch.load(args.out/"best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    threshold = max((i/100 for i in range(96)), key=lambda t: scores(best_targets, best_probs, t)["macro_f1"])
    meta = dict(classes=CLASSES, input_size=args.size, crop_context=CONTEXT, pad_rgb=list(PAD_RGB),
                score_threshold=threshold, architecture="resnet18_four_class_roi", output="logits",
                initialization="torchvision ResNet18 ImageNet-1K V1", initialization_sha256=IMAGENET_SHA256,
                threshold_rule="Four-class top1 softmax; scores below threshold become other")
    save_json(args.out/"metadata.json", meta)
    test = HandCrops(root, "test", args.size, args.cache_dir)
    test_labels, test_probs = predict(model, DataLoader(test, **loader_args), device)
    model.eval()
    with torch.inference_mode():
        sample = torch.rand((1, 3, args.size, args.size), device=device)
        traced = torch.jit.trace(model, sample)
        traced.save(str(args.out/"classifier.ts"))
        restored = torch.jit.load(str(args.out/"classifier.ts"), map_location=device)
        torch.testing.assert_close(restored(sample), model(sample), rtol=1.e-4, atol=1.e-5)
    settings = {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
    metrics = dict(settings=settings, best_epoch=checkpoint["epoch"], classes=CLASSES,
                   train_boxes_by_class={k: len(g) for k,g in zip(CLASSES, train.groups)},
                   train_sampling="equal class quota per epoch; with replacement",
                   background_probability_within_other=BACKGROUND_RATE_WITHIN_OTHER,
                   selection="validation top1 four-class macro-F1, before rejection calibration",
                   score_threshold=threshold, val_top1=scores(best_targets, best_probs, 0.),
                   val=scores(best_targets, best_probs, threshold), test_top1=scores(test_labels, test_probs, 0.),
                   test=scores(test_labels, test_probs, threshold), parameters=sum(p.numel() for p in model.parameters()),
                   device=torch.cuda.get_device_name(0), slurm_job=os.environ["SLURM_JOB_ID"],
                   seconds=round(time.monotonic()-start, 2))
    save_json(args.out/"metrics.json", metrics)
    print(f"best_epoch={checkpoint['epoch']} threshold={threshold:.2f} "
          f"test_macro_f1={metrics['test']['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
