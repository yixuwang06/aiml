import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageOps
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler

from model import DeploymentModel, GestureDetector


NMS_IOU = 0.45


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def augment_image(image, boxes, size, allow_flip):
    if allow_flip and random.random() < 0.5:
        image = ImageOps.mirror(image)
        boxes[:, [0, 2]] = 1.0 - boxes[:, [2, 0]]
    scale = random.uniform(0.84, 1.12)
    tx = (1 - scale) / 2 + random.uniform(-0.045, 0.045)
    ty = (1 - scale) / 2 + random.uniform(-0.045, 0.045)
    image = image.transform(
        (size, size), Image.Transform.AFFINE,
        (1 / scale, 0, -tx * size / scale, 0, 1 / scale, -ty * size / scale),
        Image.Resampling.BILINEAR, fillcolor=(117, 114, 106),
    )
    boxes = boxes * scale + np.array([tx, ty, tx, ty], dtype=np.float32)
    image = ImageEnhance.Brightness(image).enhance(random.uniform(0.75, 1.25))
    image = ImageEnhance.Color(image).enhance(random.uniform(0.75, 1.25))
    return image, boxes.clip(0, 1)


def center_targets(boxes, labels, grid, class_count):
    heat = np.zeros((class_count, grid, grid), dtype=np.float32)
    geometry = np.zeros((4, grid, grid), dtype=np.float32)
    occupied = np.zeros((1, grid, grid), dtype=np.float32)
    for (x1, y1, x2, y2), label in zip(boxes, labels):
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            continue
        cx, cy = (x1 + x2) * 0.5 * grid, (y1 + y2) * 0.5 * grid
        x, y = min(grid - 1, int(cx)), min(grid - 1, int(cy))
        radius = max(1, min(5, int(min(w, h) * grid * 0.20)))
        left, top = max(0, x - radius), max(0, y - radius)
        right, bottom = min(grid, x + radius + 1), min(grid, y + radius + 1)
        dy, dx = np.ogrid[top-y:bottom-y, left-x:right-x]
        gaussian = np.exp(-(dx**2 + dy**2) / (2 * ((2 * radius + 1) / 6)**2))
        patch = heat[label, top:bottom, left:right]
        np.maximum(patch, gaussian, out=patch)
        geometry[:, y, x] = [cx - x, cy - y, math.log(w), math.log(h)]
        occupied[0, y, x] = 1
    return heat, geometry, occupied


class GestureImages(Dataset):
    def __init__(self, root, split, classes, size, augment=False, hand_locator=False):
        self.root, self.classes, self.size = root, classes, size
        self.training, self.augment = split == "train", augment
        self.hand_locator = hand_locator
        # Flipping would exchange the meaning of a directional gesture.
        self.allow_flip = not any("left" in c.lower() or "right" in c.lower() for c in classes)
        lines = (root / "manifests" / (split + ".jsonl")).read_text().splitlines()
        self.rows = [json.loads(line) for line in lines if line.strip()]
        if hand_locator:
            for row in self.rows:
                row["labels"] = [0] * len(row["boxes"])
        if not self.rows:
            raise ValueError(f"Empty split: {split}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        boxes = np.asarray(row["boxes"], dtype=np.float32).reshape(-1, 4)
        labels = np.asarray(row["labels"], dtype=np.int64)
        with Image.open(self.root / row["image"]) as source:
            source.draft("RGB", (self.size, self.size))
            image = source.convert("RGB")
            if self.hand_locator and self.augment:
                from locator_data import locator_view
                image, boxes = locator_view(image, boxes, self.size)
                labels = np.zeros(len(boxes), dtype=np.int64)
            else:
                image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        if self.augment:
            image, boxes = augment_image(image, boxes, self.size, self.allow_flip)
        pixels = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)
        if self.training:
            return pixels, *center_targets(boxes, labels, self.size // 8, len(self.classes))
        return pixels, index


def losses(logits, geometry, heat, targets, mask):
    logits, geometry = logits.float(), geometry.float()
    prob = logits.sigmoid()
    pos = heat.eq(1)
    heat_loss = (F.softplus(-logits) * (1 - prob).square() * pos
                 + F.softplus(logits) * prob.square() * (1 - heat).pow(4) * (~pos))
    heat_loss = heat_loss.sum() / pos.sum().clamp(min=1)
    offset, log_size = geometry[:, :2].sigmoid(), geometry[:, 2:]
    weight = mask.sum().clamp(min=1)
    offset_loss = ((offset - targets[:, :2]).abs() * mask).sum() / weight
    size_loss = (F.smooth_l1_loss(log_size, targets[:, 2:], reduction="none", beta=0.15)
                 * mask).sum() / weight
    # Both centers use the same grid cell as origin, so the absolute cell index cancels.
    grid = geometry.shape[-1]
    half = 0.5 * log_size.clamp(-7, 1).exp()
    gold_half = 0.5 * targets[:, 2:].exp()
    low, high = offset / grid - half, offset / grid + half
    gold_low = targets[:, :2] / grid - gold_half
    gold_high = targets[:, :2] / grid + gold_half
    overlap = (torch.minimum(high, gold_high) - torch.maximum(low, gold_low)).clamp(min=0)
    intersection = overlap.prod(1, keepdim=True)
    union = (high - low).prod(1, keepdim=True) + (gold_high - gold_low).prod(1, keepdim=True) - intersection
    iou_loss = ((1 - intersection / union.clamp(min=1e-9)) * mask).sum() / weight
    return heat_loss + offset_loss + size_loss + iou_loss


def ious(box, boxes):
    overlap = np.maximum(np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2]), 0)
    inter = overlap.prod(1)
    area_a = np.maximum(box[2:] - box[:2], 0).prod()
    area_b = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(1)
    return inter / np.maximum(area_a + area_b - inter, 1.0e-10)


def suppress(candidates):
    # DeploymentModel already ranks the top 50 center peaks in descending order.
    remaining = candidates[candidates[:, 4] > 0]
    kept = []
    while len(remaining):
        head = remaining[0]
        kept.append(head)
        others = remaining[1:]
        other_class = others[:, 5] != head[5]
        remaining = others[other_class | (ious(head[:4], others[:, :4]) <= NMS_IOU)]
    return np.asarray(kept, dtype=np.float32).reshape(-1, 6)


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    predictions = [None] * len(loader.dataset)
    for images, indices in loader:
        batch = images.to(device, non_blocking=True).float().div_(255)
        detections = model(batch).cpu().numpy()
        for index, candidates in zip(indices.tolist(), detections):
            predictions[index] = suppress(candidates)
    return predictions


def detection_metrics(rows, predictions, classes, fixed_threshold=None):
    # At each image densities are small; score-ranked one-to-one matching is exact.
    matched = [[] for _ in classes]
    totals = np.zeros(len(classes), dtype=int)
    for row, pred in zip(rows, predictions):
        boxes = np.asarray(row["boxes"], dtype=np.float32).reshape(-1, 4)
        labels = np.asarray(row["labels"], dtype=int)
        totals += np.bincount(labels, minlength=len(classes))
        used = np.zeros(len(boxes), dtype=bool)
        for det in pred:
            label = int(det[5])
            possible = np.flatnonzero((labels == label) & ~used)
            success = False
            if possible.size:
                overlap = ious(det[:4], boxes[possible])
                best = overlap.argmax()
                if overlap[best] >= 0.5:
                    used[possible[best]] = True
                    success = True
            matched[label].append((float(det[4]), int(success)))
    all_dets = np.array([pair for group in matched for pair in group], dtype=float).reshape(-1, 2)
    def counts(detections, threshold):
        active = detections[detections[:, 0] >= threshold]
        return len(active), int(active[:, 1].sum())
    def f1(threshold):
        count, hits = counts(all_dets, threshold)
        return 2 * hits / max(1, count + totals.sum())
    if fixed_threshold is None:
        threshold = max((round(k / 100, 2) for k in range(1, 100)), key=lambda t: (f1(t), t))
    else:
        threshold = fixed_threshold
    per_class = {}
    for label, name in enumerate(classes):
        dets = np.array(sorted(matched[label], key=lambda x: -x[0]), dtype=float).reshape(-1, 2)
        hits = np.cumsum(dets[:, 1])
        precision = hits / np.arange(1, len(hits) + 1)
        recall = hits / max(totals[label], 1)
        precision = np.maximum.accumulate(np.r_[precision, 0][::-1])[::-1]
        positions = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
        ap = float(precision[positions].mean()) if totals[label] else None
        count, tp = counts(dets, threshold)
        per_class[name] = dict(ground_truth=int(totals[label]), detections=count, tp=tp,
                               ap50=ap, precision=tp / max(count, 1), recall=tp / max(int(totals[label]), 1))
    count, tp = counts(all_dets, threshold)
    aps = [v["ap50"] for v in per_class.values() if v["ap50"] is not None]
    return dict(images=len(rows), ground_truth=int(totals.sum()), detections=count, tp=tp,
                map50=float(np.mean(aps)) if aps else 0., precision=tp / max(count, 1),
                recall=tp / max(int(totals.sum()), 1), f1=float(f1(threshold)),
                score_threshold=threshold, per_class=per_class)


def save_examples(path, dataset, predictions, threshold):
    indices = np.linspace(0, len(dataset) - 1, min(8, len(dataset)), dtype=int)
    tile_w, tile_h = 300, 240
    sheet = Image.new("RGB", (tile_w * 2, math.ceil(len(indices) / 2) * tile_h), "#21242a")
    for k, idx in enumerate(indices):
        row = dataset.rows[idx]
        with Image.open(dataset.root / row["image"]) as src:
            tile = src.convert("RGB")
        tile.thumbnail((tile_w, tile_h - 30))
        draw = ImageDraw.Draw(tile)
        def draw_box(box, text, color, width):
            rect = tuple(int(v * d) for v, d in zip(box, (tile.width, tile.height) * 2))
            draw.rectangle(rect, outline=color, width=width)
            draw.text((rect[0]+1, max(0, rect[1]-12)), text, fill=color,
                      stroke_width=1, stroke_fill="black")
        for box, label in zip(row["boxes"], row["labels"]):
            draw_box(box, "GT " + dataset.classes[label], "#34e78c", 3)
        for det in predictions[idx]:
            if det[4] >= threshold:
                draw_box(det[:4], f"{dataset.classes[int(det[5])]} {det[4]:.2f}", "#ff9c38", 2)
        x = (k % 2) * tile_w
        y = (k // 2) * tile_h
        sheet.paste(tile, (x, y))
        ImageDraw.Draw(sheet).text((x+5, y+tile_h-20), f"test #{idx}", fill="white")
    sheet.save(path, quality=90)


@torch.inference_mode()
def export_model(model, out, size, device, onnx):
    model.eval()
    sample = torch.zeros((1, 3, size, size), device=device)
    traced = torch.jit.trace(model, sample)
    traced.save(str(out / "detector.ts"))
    loaded = torch.jit.load(str(out / "detector.ts"), map_location=device)
    torch.testing.assert_close(loaded(sample), model(sample))
    for _ in range(8):
        loaded(sample)
    milliseconds = []
    torch.cuda.synchronize()
    for _ in range(40):
        start = time.perf_counter()
        loaded(sample)
        torch.cuda.synchronize()
        milliseconds.append((time.perf_counter() - start) * 1000)
    if onnx:
        import inspect
        options = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
        torch.onnx.export(model, sample, str(out / "detector.onnx"), input_names=["image"],
                          output_names=["detections"], opset_version=17, **options)
    return dict(samples=40, warmup=8, batch=1, precision="float32",
                median_ms=float(np.median(milliseconds)), p95_ms=float(np.percentile(milliseconds, 95)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--fusion", choices=("sum", "gated"), default="sum")
    parser.add_argument("--backbone-weights", type=Path)
    parser.add_argument("--hand-locator", action="store_true", help="Learn one hand class from all annotated poses")
    parser.add_argument("--init-detector", type=Path, help="Initialize the hand locator from the course detector")
    parser.add_argument("--epoch-samples", type=int, help="Draw this many training images per epoch")
    parser.add_argument("--onnx", action="store_true")
    parser.add_argument("--time-minutes", type=float, help="Soft budget, including final evaluation and export")
    args = parser.parse_args()
    if args.size < 64 or args.size % 16 or args.epochs < 1:
        parser.error("size must be >= 64 and divisible by 16, and epochs must be positive")
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        parser.error("Run inside the single-RTX-5090 Slurm allocation")
    gpu = torch.cuda.get_device_name(0)
    if "5090" not in gpu:
        parser.error(f"Required RTX 5090, detected {gpu}")
    if (args.out / "best.pt").exists():
        parser.error("The output directory already contains a checkpoint. Choose a new directory.")
    args.out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(1)
    classes = json.loads((args.data / "manifests/classes.json").read_text())
    if args.hand_locator:
        classes = ["hand"]
    train = GestureImages(args.data, "train", classes, args.size, not args.no_augment, args.hand_locator)
    val = GestureImages(args.data, "val", classes, args.size, hand_locator=args.hand_locator)
    loader_kwargs = dict(batch_size=args.batch, num_workers=args.workers, pin_memory=True)
    if args.workers:
        loader_kwargs.update(persistent_workers=True, prefetch_factor=2)
    generator = torch.Generator().manual_seed(args.seed)
    sampler = RandomSampler(train, num_samples=args.epoch_samples, generator=generator) if args.epoch_samples else None
    train_loader = DataLoader(train, shuffle=sampler is None, sampler=sampler, generator=generator, **loader_kwargs)
    val_loader = DataLoader(val, **loader_kwargs)
    model = GestureDetector(len(classes), fusion=args.fusion).to(device, memory_format=torch.channels_last)
    if args.backbone_weights:
        weights = torch.load(args.backbone_weights, map_location="cpu", weights_only=True)
        # Official ImageNet files from older torch versions may lack num_batches_tracked.
        keep = {k: v for k, v in weights.items() if k in model.backbone.state_dict()}
        model.backbone.load_state_dict(keep, strict=True)
    if args.init_detector:
        if not args.hand_locator:
            parser.error("--init-detector is for a class-agnostic locator")
        weights = torch.load(args.init_detector, map_location="cpu", weights_only=True)["model"]
        weights["heat.1.weight"] = weights["heat.1.weight"].mean(0, keepdim=True)
        weights["heat.1.bias"] = weights["heat.1.bias"].mean().reshape(1)
        model.load_state_dict(weights)
    deploy = DeploymentModel(model)
    lr = args.lr
    parameters = [
        dict(params=model.backbone.parameters(), lr=lr * (0.25 if args.backbone_weights else 1.0)),
        dict(params=[p for n, p in model.named_parameters() if not n.startswith("backbone.")], lr=lr),
    ]
    optimizer = torch.optim.AdamW(parameters, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    start = time.monotonic()
    history = []
    best = -1
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.monotonic()
        model.train()
        loss_sum = torch.zeros((), device=device)
        for images, heat, targets, mask in train_loader:
            images = images.to(device, non_blocking=True, memory_format=torch.channels_last).float().div_(255)
            heat, targets, mask = [v.to(device, non_blocking=True) for v in (heat, targets, mask)]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, geometry = model(images)
            loss = losses(logits, geometry, heat, targets, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 8.)
            optimizer.step()
            loss_sum += loss.detach() * images.size(0)
        loss_value = float(loss_sum.item() / len(train_loader.sampler))
        if not math.isfinite(loss_value):
            raise FloatingPointError(f"Non-finite training loss in epoch {epoch}")
        validation = detection_metrics(val.rows, predict(deploy, val_loader, device), classes)
        point = dict(epoch=epoch, loss=loss_value, lr=optimizer.param_groups[-1]["lr"], val=validation,
                     seconds=round(time.monotonic() - epoch_start, 3))
        history.append(point)
        if validation["map50"] > best:
            best = validation["map50"]
            checkpoint = dict(model=model.state_dict(), classes=classes, input_size=args.size, epoch=epoch,
                              architecture=model.architecture, fusion=model.fusion)
            temp = args.out / "best.tmp"
            torch.save(checkpoint, temp)
            temp.replace(args.out / "best.pt")
            best_val = validation
        save_json(args.out / "history.json", history)
        print(f"epoch={epoch} train_loss={loss_value:.4f} val_map50={validation['map50']:.4f} "
              f"val_f1={validation['f1']:.4f} seconds={point['seconds']:.1f}", flush=True)
        scheduler.step()
        if args.time_minutes and time.monotonic() - start + point["seconds"] + 120 > args.time_minutes * 60:
            break
    del train_loader, val_loader
    checkpoint = torch.load(args.out / "best.pt", map_location="cpu", weights_only=True)
    model = GestureDetector.from_checkpoint(checkpoint).to(device, memory_format=torch.channels_last)
    deploy = DeploymentModel(model)
    threshold = best_val["score_threshold"]
    metadata = dict(classes=classes, input_size=args.size, score_threshold=threshold, nms_iou=NMS_IOU,
                    architecture=model.architecture, fusion=model.fusion,
                    input="RGB float32 [0,1], NCHW, bilinear resize", output="top 50 [x1,y1,x2,y2,score,class]")
    save_json(args.out / "metadata.json", metadata)
    test = GestureImages(args.data, "test", classes, args.size, hand_locator=args.hand_locator)
    test_predictions = predict(deploy, DataLoader(test, **loader_kwargs), device)
    test_metrics = detection_metrics(test.rows, test_predictions, classes, fixed_threshold=threshold)
    with (args.out / "test_predictions.jsonl").open("w") as output:
        for row, detections in zip(test.rows, test_predictions):
            output.write(json.dumps(dict(image=row["image"], boxes=row["boxes"], labels=row["labels"],
                                         detections=detections.tolist()), separators=(",", ":")) + "\n")
    save_examples(args.out / "test_examples.jpg", test, test_predictions, threshold)
    latency = export_model(deploy, args.out, args.size, device, args.onnx)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    metrics = dict(settings=settings, architecture=model.architecture, fusion=model.fusion,
                   best_epoch=checkpoint["epoch"], epochs_completed=len(history),
                   train_images=len(train), val=best_val, test=test_metrics, inference_latency=latency,
                   parameters=sum(p.numel() for p in model.parameters()), device=gpu, torch_version=str(torch.__version__),
                   cuda_version=torch.version.cuda, slurm_job=os.environ.get("SLURM_JOB_ID"),
                   elapsed_seconds=round(time.monotonic()-start, 2))
    save_json(args.out / "metrics.json", metrics)
    print(json.dumps({"best_epoch": checkpoint["epoch"], "test_map50": test_metrics["map50"],
                      "test_f1": test_metrics["f1"], "latency": latency}), flush=True)


if __name__ == "__main__":
    main()
