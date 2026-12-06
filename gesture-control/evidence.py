"""Summarize held-out detections and exercise the deployed HTTP endpoint."""
import argparse
import json
import os
import socket
import time
import zipfile
from pathlib import Path
from urllib.request import Request, ProxyHandler, build_opener

from PIL import Image, ImageDraw, ImageFont, ImageOps

from demo_server import iou


def read_json(path):
    return json.loads(path.read_text())


def predictions(run):
    threshold = read_json(run / "metadata.json")["score_threshold"]
    with (run / "test_predictions.jsonl").open() as source:
        for line in source:
            row = json.loads(line)
            row["active"] = [d for d in row.pop("detections") if d[4] >= threshold]
            yield row


def negative_counts(run):
    negatives = [row for row in predictions(run) if not row["labels"]]
    return {"images": len(negatives), "activated": sum(bool(r["active"]) for r in negatives)}


def example_rows(data, run):
    classes = read_json(run / "metadata.json")["classes"]
    manifest = {r["image"]: r for r in map(json.loads, (data / "manifests/test.jsonl").read_text().splitlines())}
    examples = {}
    for row in predictions(run):
        boxes, labels, active = row["boxes"], row["labels"], row["active"]
        if not labels:
            key = "false_alarm" if active else "quiet"
        elif not active:
            key = "miss"
        elif any(iou(active[0][:4], b) >= 0.5 and int(active[0][5]) == c for c, b in zip(labels, boxes)):
            key = classes[int(active[0][5])]
        else:
            key = "mismatch"
        if key not in examples:
            examples[key] = {**manifest[row["image"]], "active": active}
    return examples, classes


def draw_cases(data, out, examples, classes):
    selected = [k for k in [*classes, "quiet", "false_alarm", "miss", "mismatch"] if k in examples][:6]
    w, h = 390, 250
    sheet = Image.new("RGB", (3 * w, 2 * h), "#ffffff")
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16) if Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf").exists() else ImageFont.load_default()
    captions = []
    descriptions = {"quiet": "其他手势，模型保持静默", "false_alarm": "其他手势，被误检", "miss": "目标手势漏检", "mismatch": "最高分框的类别或位置错误"}
    translations = {"palm": "手掌", "fist": "握拳", "like": "竖拇指"}
    with zipfile.ZipFile("inputs/hagrid-sample-30k-384p.zip") as z:
        for i, key in enumerate(selected):
            row = examples[key]
            image = Image.open(data / row["image"]).convert("RGB")
            boxes = row["boxes"]
            group = row["source_gesture"]
            uid = Path(row["image"]).stem.removeprefix(group + "_")
            original = json.loads(z.read(f"hagrid-sample-30k-384p/ann_train_val/{group}.json"))[uid]
            target = boxes or [[x, y, x + width, y + height] for (x, y, width, height), label in zip(original["bboxes"], original["labels"]) if label != "no_gesture"]
            focus = target + [d[:4] for d in row["active"][:2]]
            if focus:
                left, top = min(b[0] for b in focus), min(b[1] for b in focus)
                right, bottom = max(b[2] for b in focus), max(b[3] for b in focus)
                pad = max((right-left)*image.width, (bottom-top)*image.height, 44) * 0.38
                crop = (max(0, int(left*image.width-pad)), max(0, int(top*image.height-pad)),
                        min(image.width, int(right*image.width+pad)+1), min(image.height, int(bottom*image.height+pad)+1))
            else:
                crop = (0, 0, image.width, image.height)
            mark = ImageDraw.Draw(image)
            for b, color in [(b, "#34e78c") for b in boxes] + [(d[:4], "#ff8935") for d in row["active"]]:
                mark.rectangle((b[0]*image.width, b[1]*image.height, b[2]*image.width, b[3]*image.height), outline=color, width=2 if color=="#ff8935" else 3)
            tile = ImageOps.contain(image.crop(crop), (w-8, h-32), Image.Resampling.LANCZOS)
            x, y = (i % 3)*w, (i//3)*h
            sheet.paste(tile, (x+(w-tile.width)//2, y+(h-30-tile.height)//2))
            pred = row["active"][0] if row["active"] else None
            truth = "/".join(classes[c] for c in row["labels"]) or "none"
            guess = f"{classes[int(pred[5])]} {pred[4]:.2f}" if pred else "none"
            ImageDraw.Draw(sheet).text((x+10, y+h-26), f"{chr(65+i)}   GT: {truth}    Pred: {guess}", font=font, fill="#132e46")
            captions.append(chr(65+i)+" "+(descriptions[key] if key in descriptions else translations[key]+"检测正确"))
    sheet.save(out / "cases.jpg", quality=93)
    return "。".join(captions)+"。绿框为标注，橙框为超过验证阈值的预测；图像在推理后裁切放大。"


def smoke_service(data, examples, out, key_file, port):
    endpoint = f"http://{socket.gethostname().split('.')[0]}:{port}"
    opener = build_opener(ProxyHandler({}))
    secret = key_file.read_text().strip()
    def post(path, body=b"", session=""):
        headers = {"X-Demo-Key": secret, "X-Demo-Session": session, "Content-Type": "image/jpeg"}
        with opener.open(Request(endpoint+path, data=body, headers=headers), timeout=12) as response:
            return json.load(response)
    started = post("/api/start")
    session = started["session"]
    audit = read_json(out / "audit.json")
    expected_fusion = "gated" if audit["selected"] == "gated" else "sum"
    if started["fusion"] != expected_fusion:
        raise RuntimeError("The HTTP service loaded a different model from the validation selection.")
    actions, times = [], []
    frames_per_gesture = 9
    for label in ("palm", "fist", "like"):
        jpeg = (data / examples[label]["image"]).read_bytes()
        for _ in range(frames_per_gesture):
            result = post("/api/frame", jpeg, session)
            times.append(result["server_ms"])
            if result["controls"]["action"]:
                actions.append(result["controls"]["action"])
            time.sleep(0.16)
    note = f"在单张 RTX 5090 上，通过部署服务的 HTTP 接口重复发送三张留出图像，共 {len(times)} 帧。"
    note += ("依次触发了下一页、上一页和收藏。" if actions == ["next","previous","bookmark"] else "记录到的指令为 "+str(actions)+"。")
    note += "该测试验证软件链路。真人操作及摄像端帧率须由摄像演示记录。"
    audit.update(deployment_note=note, http_actions=actions, http_server_ms=times, deployment_fusion=started["fusion"])
    (out/"audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify-service", type=Path, metavar="KEYFILE")
    parser.add_argument("--service-port", type=int, default=8765)
    a = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or "5090" not in os.popen("nvidia-smi --query-gpu=name --format=csv,noheader").read():
        raise SystemExit("Run on the allocated RTX 5090.")
    a.out.mkdir(exist_ok=True, parents=True)
    examples, classes = example_rows(a.data, a.run)
    if a.verify_service:
        return smoke_service(a.data, examples, a.out, a.verify_service, a.service_port)
    panels = draw_cases(a.data, a.out, examples, classes)
    counts = {name: negative_counts(a.run.parent / name) for name in ("baseline", "augmented", "gated")}
    audit = dict(selected=a.run.name, negative_images=counts[a.run.name]["images"],
                 negative_false_activations=counts[a.run.name]["activated"],
                 negatives_by_run=counts, cases_caption=panels,
                 examples={key: r["image"] for key, r in examples.items()},
                 deployment_note="摄像头演示程序随工程提供；真人视频需在实际环境中录制。")
    (a.out/"audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
