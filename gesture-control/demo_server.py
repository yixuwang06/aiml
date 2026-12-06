"""Run inside the single-RTX-5090 allocation; serve the camera UI through SSH forwarding."""
import argparse
import hashlib
import hmac
import io
import json
import math
import os
import secrets
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ACTIONS = {"palm": "next", "fist": "previous", "like": "bookmark"}
PAGE_COUNT = 4
MAX_BODY = 1_500_000


class Controls:
    def __init__(self):
        self.page = 0
        self.saved = set()
        self.candidate = self.latched = self.last_action = None
        self.since = self.count = self.last_frame = self.events = 0

    def observe(self, label, now, new_hand=False):
        if new_hand:
            self.candidate = self.latched = None
        if now - self.last_frame > 1.5 or label != self.candidate:
            self.candidate, self.since, self.count = label, now, 0
        self.last_frame = now
        self.count += 1
        action = None
        if label is None:
            if now - self.since >= 0.45:
                self.latched = None
        elif self.count >= 3 and now - self.since >= 0.35 and label != self.latched:
            action = ACTIONS[label]
            self.latched = label
            self.events += 1
            self.last_action = action
            if action == "next":
                self.page = (self.page + 1) % PAGE_COUNT
            elif action == "previous":
                self.page = (self.page - 1) % PAGE_COUNT
            else:
                self.saved.symmetric_difference_update({self.page})
        return {"page": self.page, "bookmark": self.page in self.saved,
                "events": self.events, "action": action, "last_action": self.last_action}


def iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, right - left) * max(0, bottom - top)
    area_a, area_b = (a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1])
    return inter / max(1e-9, area_a + area_b - inter)


class HandTracker:
    def __init__(self):
        self.box = None
        self.missing_since = None
        self.last_frame = None

    def affinity(self, candidate):
        """Spatial match score for one candidate, independent of the gesture label."""
        a, b = self.box, candidate["box"]
        aw, ah = a[2] - a[0], a[3] - a[1]
        bw, bh = b[2] - b[0], b[3] - b[1]
        if not 1 / 3 <= (bw * bh) / (aw * ah) <= 3:
            return None
        dx = (a[0] + a[2] - b[0] - b[2]) / 2
        dy = (a[1] + a[3] - b[1] - b[3]) / 2
        distance = math.hypot(dx, dy) / max(math.hypot(aw, ah), math.hypot(bw, bh))
        overlap = iou(a, b)
        if overlap < 0.20 and distance > 0.45:
            return None
        return 0.55 * overlap + 0.20 * max(0, 1 - distance) + 0.25 * candidate["score"]

    def choose(self, boxes, now):
        """Return the current box index (or None) and the tracking decision."""
        if self.last_frame is not None and now - self.last_frame > 1.5:
            self.box = self.missing_since = None
        self.last_frame = now
        candidates = [i for i, d in enumerate(boxes) if d["label"] in ACTIONS]
        if self.box is not None:
            best_index, best_score = None, -1.0
            for i in candidates:
                score = self.affinity(boxes[i])
                if score is not None and score > best_score:
                    best_index, best_score = i, score
            if best_index is not None:
                self.box, self.missing_since = boxes[best_index]["box"], None
                return best_index, "matched"
            if self.missing_since is None:
                self.missing_since = now
            if now - self.missing_since < 0.40:
                return None, "holding"
        if not candidates:
            self.box = self.missing_since = None
            return None, "lost"
        state = "switched" if self.box is not None else "initial"
        index = max(candidates, key=lambda i: boxes[i]["score"])
        self.box, self.missing_since = boxes[index]["box"], None
        return index, state


class DemoSession:
    def __init__(self, now):
        self.last_frame = now
        self.tracker = HandTracker()
        self.controls = Controls()

    def observe(self, boxes, now):
        self.last_frame = now
        index, state = self.tracker.choose(boxes, now)
        label = boxes[index]["label"] if index is not None else None
        control = self.controls.observe(label, now, new_hand=state in ("initial", "switched"))
        return {"controls": control, "tracking": {"selected": index, "state": state}}


def select_boxes(rows, classes, threshold, overlap):
    kept = []
    for x1, y1, x2, y2, score, cls in sorted(rows, key=lambda row: -row[4]):
        if score < threshold:
            break
        if not 0 <= cls < len(classes) or cls != int(cls):
            continue
        label = classes[int(cls)]
        box = [max(0.0, min(1.0, float(v))) for v in (x1, y1, x2, y2)]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        if any(item["label"] == label and iou(item["box"], box) > overlap for item in kept):
            continue
        kept.append({"label": label, "score": float(score), "box": box})
    return kept


NEAR_SIDE = 0.20


def roi_proposals(locator_boxes, rgb_boxes):
    def near(b):
        x1, y1, x2, y2 = b["box"]
        return max(x2-x1, y2-y1) >= NEAR_SIDE

    proposals = [dict(b, origin="locator") for b in locator_boxes if near(b)]
    distant = []
    for b in rgb_boxes:
        if any(iou(b["box"], p["box"]) >= .35 for p in proposals):
            continue
        if near(b):
            proposals.append(dict(b, origin="rgb"))
        else:
            distant.append(b)
    return proposals, distant


def classified_boxes(proposals, labels, probabilities, threshold):
    results, audit = [], []
    for proposal, label, probability in zip(proposals, labels, probabilities):
        accepted = label in ACTIONS and probability >= threshold
        audit.append({"box": proposal["box"], "proposal_source": proposal["origin"],
                      "proposal_score": proposal["score"], "roi_label": label,
                      "roi_score": probability, "accepted": accepted})
        if accepted:
            results.append({"box": proposal["box"], "label": label, "score": probability, "source": "roi"})
    return results, audit


class Detector:
    def __init__(self, run, locator=None, roi=None):
        import numpy as np
        import torch
        from PIL import Image

        if not os.environ.get("SLURM_JOB_ID") or torch.cuda.device_count() != 1:
            raise RuntimeError("Launch inside the Slurm allocation that exposes exactly one RTX 5090.")
        self.gpu = torch.cuda.get_device_name(0)
        if "5090" not in self.gpu:
            raise RuntimeError(f"Unexpected allocation device: {self.gpu}. Exiting.")
        self.torch, self.np, self.Image = torch, np, Image
        self.meta = json.loads((run / "metadata.json").read_text())
        self.fusion = self.meta.get("fusion", "sum")
        if not set(ACTIONS).issubset(self.meta["classes"]):
            raise ValueError("metadata.json must include palm, fist and like.")
        self.model = torch.jit.load(str(run / "detector.ts"), map_location="cuda:0").eval()
        if (locator is None) != (roi is None):
            raise ValueError("The locator and ROI classifier must be provided together.")
        self.locator = None
        self.backend = "two_stage" if locator is not None else "rgb"
        if locator is not None:
            from roi_model import square_crop
            self.crop = square_crop
            self.loc_meta = json.loads((locator / "metadata.json").read_text())
            self.roi_meta = json.loads((roi / "metadata.json").read_text())
            if self.loc_meta["classes"] != ["hand"] or self.roi_meta["classes"] != ["palm", "fist", "like", "other"]:
                raise ValueError("Unexpected locator or ROI classifier labels")
            self.loc_threshold = min(.20, self.loc_meta["score_threshold"])
            self.locator = torch.jit.load(str(locator / "detector.ts"), map_location="cuda:0").eval()
            self.classifier = torch.jit.load(str(roi / "classifier.ts"), map_location="cuda:0").eval()
            self.classify(Image.new("RGB", (144, 144)), [{"box": [0, 0, 1, 1]}])
        size = self.meta["input_size"]
        sample = io.BytesIO()
        Image.new("RGB", (size, size)).save(sample, format="JPEG")
        for _ in range(3):
            self.infer(sample.getvalue())

    def detect(self, image, model, meta, threshold):
        size = meta["input_size"]
        pixels = self.np.array(image.resize((size, size), self.Image.Resampling.BILINEAR))
        with self.torch.inference_mode():
            tensor = self.torch.from_numpy(pixels).permute(2, 0, 1)[None]
            tensor = tensor.to(device="cuda:0", dtype=self.torch.float32).div_(255)
            rows = model(tensor)[0].cpu().tolist()
        return select_boxes(rows, meta["classes"], threshold, meta["nms_iou"])

    def classify(self, image, proposals):
        crops = [self.np.asarray(self.crop(image, p["box"], self.roi_meta["input_size"],
                                           context=self.roi_meta["crop_context"])) for p in proposals]
        with self.torch.inference_mode():
            batch = self.torch.from_numpy(self.np.stack(crops)).permute(0, 3, 1, 2)
            batch = batch.to(device="cuda:0", dtype=self.torch.float32).div_(255)
            scores, indices = self.classifier(batch).float().softmax(1).max(1)
            labels = [self.roi_meta["classes"][i] for i in indices.cpu().tolist()]
            return labels, scores.cpu().tolist()

    def infer_with_source(self, jpeg):
        with self.Image.open(io.BytesIO(jpeg)) as image:
            if image.format != "JPEG" or image.width * image.height > 4_000_000:
                raise ValueError("Expected a camera JPEG of at most 4 megapixels.")
            rgb = image.convert("RGB")
        boxes = self.detect(rgb, self.model, self.meta, self.meta["score_threshold"])
        for b in boxes:
            b["source"] = "rgb"
        if self.locator is None:
            return {"source": "rgb", "boxes": boxes, "locator_count": 0, "roi_hands": []}
        located = self.detect(rgb, self.locator, self.loc_meta, self.loc_threshold)
        proposals, far = roi_proposals(located, boxes)
        if not proposals:
            return {"source": "rgb", "boxes": far, "locator_count": len(located), "roi_hands": []}
        labels, scores = self.classify(rgb, proposals)
        near, audit = classified_boxes(proposals, labels, scores, self.roi_meta["score_threshold"])
        return {"source": "roi_near", "boxes": sorted(near+far, key=lambda b: -b["score"]),
                "locator_count": len(located), "roi_hands": audit}

    def infer(self, jpeg):
        return self.infer_with_source(jpeg)["boxes"]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def reply(self, code, body, mime="application/json"):
        if mime == "application/json":
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        if code >= 400:
            self.close_connection = True
            self.send_header("Connection", "close")
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.reply(200, self.server.html, "text/html; charset=utf-8")
        elif self.path == "/health":
            info = {"ready": True, "device": self.server.detector.gpu, "backend": self.server.detector.backend, "fusion": self.server.detector.fusion,
                    "job": os.environ["SLURM_JOB_ID"], "node": socket.gethostname().split(".")[0]}
            nonce = self.headers.get("X-Demo-Challenge", "")
            if len(nonce) == 32 and all(ch in "0123456789abcdef" for ch in nonce):
                info["proof"] = hmac.new(self.server.key, nonce.encode(), hashlib.sha256).hexdigest()
            self.reply(200, info)
        else:
            self.reply(404, {"error": "Not found"})

    def do_POST(self):
        if self.headers.get("Transfer-Encoding") or (self.path != "/api/frame" and self.headers.get("Content-Length", "0") != "0"):
            return self.reply(400, {"error": "Unexpected request body"})
        if not hmac.compare_digest(self.headers.get("X-Demo-Key", "").encode(), self.server.key):
            return self.reply(403, {"error": "连接密钥有误。请打开服务启动时显示的完整链接。"})
        srv = self.server
        with srv.lock:
            if self.path == "/api/start":
                now = time.monotonic()
                srv.sessions = {key: val for key, val in srv.sessions.items()
                                if now - val.last_frame < 600}
                if len(srv.sessions) >= 8:
                    return self.reply(429, {"error": "演示会话已满，请先关闭其他会话。"})
                session = secrets.token_urlsafe(18)
                srv.sessions[session] = DemoSession(now)
                return self.reply(200, {"session": session, "device": srv.detector.gpu, "fusion": srv.detector.fusion,
                                        "threshold": srv.detector.meta["score_threshold"]})
            session = self.headers.get("X-Demo-Session", "")
            current_session = srv.sessions.get(session)
            if current_session is None:
                return self.reply(409, {"error": "会话已结束，请重新开启摄像头。"})
            if self.path == "/api/end":
                del srv.sessions[session]
                return self.reply(200, {})
            if self.path != "/api/frame":
                return self.reply(404, {"error": "Not found"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BODY:
                return self.reply(413, {"error": "摄像帧大小超出限制。"})
            if self.headers.get_content_type() != "image/jpeg":
                return self.reply(415, {"error": "Expected image/jpeg"})
            jpeg = self.rfile.read(size)
            with srv.lock:
                tic = time.monotonic()
                result = srv.inference_worker.submit(srv.detector.infer_with_source, jpeg).result()
                now = time.monotonic()
                state = current_session.observe(result["boxes"], now)
            self.reply(200, {**result, **state,
                             "server_ms": round(1000 * (now - tic), 1)})
        except (ValueError, OSError) as exc:
            if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
                return
            self.reply(400, {"error": str(exc)})
        except RuntimeError:
            self.reply(500, {"error": "GPU 推理失败，请查看计算作业日志。"})
            raise

    def log_request(self, code="-", size="-"):
        if str(code) != "200":
            super().log_request(code, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="directory with detector.ts and metadata.json")
    parser.add_argument("--locator", type=Path, help="self-trained hand locator run directory")
    parser.add_argument("--roi", type=Path, help="self-trained four-class ROI run directory")
    parser.add_argument("--bind", default="127.0.0.1", help="compute-node address reachable by the SSH forward")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--key-file", type=Path, help="write a fresh access key to this NEW private file")
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="gesture-infer") as worker:
        detector = worker.submit(Detector, args.run, args.locator, args.roi).result()
        with ThreadingHTTPServer((args.bind, args.port), Handler) as srv:
            serve(srv, args, detector, worker)


def serve(srv, args, detector, worker):
    srv.detector = detector
    srv.inference_worker = worker
    srv.sessions = {}
    srv.lock = threading.Lock()
    secret = secrets.token_urlsafe(24)
    srv.key = secret.encode()
    srv.html = Path(__file__).with_name("demo.html").read_bytes()
    if args.key_file:
        fd = os.open(args.key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as stream:
            stream.write(secret + "\n")
        print(f"After SSH forwarding, use http://localhost:{args.port}/ and the key in {args.key_file}", flush=True)
    else:
        print(f"After SSH forwarding, open http://localhost:{args.port}/#{secret}", flush=True)
    print(f"Serving on {args.bind}:{args.port} with {detector.gpu}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
