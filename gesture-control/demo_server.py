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


class Detector:
    def __init__(self, run):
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

    def infer(self, jpeg):
        Image = self.Image
        with Image.open(io.BytesIO(jpeg)) as image:
            if image.format != "JPEG" or image.width * image.height > 4_000_000:
                raise ValueError("Expected a camera JPEG of at most 4 megapixels.")
            size = self.meta["input_size"]
            rgb = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
            pixels = self.np.array(rgb)
        with self.torch.inference_mode():
            tensor = self.torch.from_numpy(pixels).permute(2, 0, 1)[None]
            tensor = tensor.to(device="cuda:0", dtype=self.torch.float32).div_(255)
            rows = self.model(tensor)[0].cpu().tolist()
        return select_boxes(rows, self.meta["classes"], self.meta["score_threshold"], self.meta["nms_iou"])


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, mime="application/json"):
        if mime == "application/json":
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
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
            info = {"ready": True, "device": self.server.detector.gpu, "fusion": self.server.detector.fusion,
                    "job": os.environ["SLURM_JOB_ID"], "node": socket.gethostname().split(".")[0]}
            nonce = self.headers.get("X-Demo-Challenge", "")
            if len(nonce) == 32 and all(ch in "0123456789abcdef" for ch in nonce):
                info["proof"] = hmac.new(self.server.key, nonce.encode(), hashlib.sha256).hexdigest()
            self.reply(200, info)
        else:
            self.reply(404, {"error": "Not found"})

    def do_POST(self):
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
                boxes = srv.detector.infer(jpeg)
                now = time.monotonic()
                state = current_session.observe(boxes, now)
            self.reply(200, {"boxes": boxes, **state,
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
    parser.add_argument("--bind", default="127.0.0.1", help="compute-node address reachable by the SSH forward")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--key-file", type=Path, help="write a fresh access key to this NEW private file")
    args = parser.parse_args()
    detector = Detector(args.run)
    srv = ThreadingHTTPServer((args.bind, args.port), Handler)
    srv.detector = detector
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
