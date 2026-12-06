"""Fetch the two pinned course inputs on the allocated GPU node."""

import argparse
import fcntl
import hashlib
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from data_prep import ARCHIVE_SHA256, REVISION


ZIP_NAME = "hagrid-sample-30k-384p.zip"
WEIGHTS_NAME = "resnet18-f37072fd.pth"
ZIP_PATH = f"/datasets/cj-mills/hagrid-sample-30k-384p/resolve/{REVISION}/{ZIP_NAME}"
WEIGHTS_PATH = f"/molinamarc/syntheva/resolve/e98076431c59e6875c29bde7f19cc0c78b01b526/{WEIGHTS_NAME}"
INPUTS = {
    "data": (ZIP_NAME, ARCHIVE_SHA256,
             ["https://hf-mirror.com" + ZIP_PATH, "https://huggingface.co" + ZIP_PATH]),
    "weights": (WEIGHTS_NAME, "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
                ["https://download.pytorch.org/models/" + WEIGHTS_NAME,
                 "https://hf-mirror.com" + WEIGHTS_PATH, "https://huggingface.co" + WEIGHTS_PATH]),
}


def file_digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(data)
    return hasher.hexdigest()


def range_response(url, start, end):
    # Distinct URLs keep proxies from replaying the response for a different Range.
    target = f"{url}?download=true&bytes={start}-{end}"
    request = Request(target, headers={
        "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity",
        "User-Agent": "gesture-coursework/1.0",
    })
    response = urlopen(request, timeout=18)
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
    if not (response.status == 206 and match and int(match[1]) == start and int(match[2]) == end
            and int(match[3]) > end and response.headers.get("Content-Encoding", "identity") == "identity"):
        response.close()
        raise OSError(f"invalid Range {start}-{end} response on {urlsplit(url).netloc} "
                      f"(HTTP {response.status}, {response.headers.get('Content-Range')})")
    return response, int(match[3])


def probe(url):
    response, size = range_response(url, 0, 0)
    with response:
        if len(response.read(2)) != 1:
            raise OSError("invalid one-byte probe")
    return size


def acquire_chunk(path, begin, end, size, urls):
    length = end - begin + 1
    for attempt in range(len(urls) * 4):
        offset = path.stat().st_size if path.exists() else 0
        if offset == length:
            return
        if offset > length:
            raise OSError(f"Invalid local chunk size in {path}")
        url = urls[attempt % len(urls)]
        try:
            response, received_size = range_response(url, begin + offset, end)
            with response, path.open("ab") as local:
                if received_size != size:
                    raise OSError("object size changed during download")
                while offset < length:
                    data = response.read(min(128 * 1024, length - offset))
                    if not data:
                        raise OSError(f"short Range at {begin + offset}")
                    local.write(data)
                    offset += len(data)
            return
        except (OSError, ValueError, HTTPException) as error:
            print(f"retry chunk {begin}-{end} via {urlsplit(url).netloc}: {type(error).__name__}: {error}",
                  flush=True)
            time.sleep(min(5, attempt + 1))
    raise OSError(f"Could not finish bytes {begin}-{end}. Run the same command to resume.")


def import_prefix(prefix, parts, size):
    # The older serial curl can keep writing; take a read-only snapshot of complete chunks.
    try:
        stream = prefix.open("rb")
    except FileNotFoundError:
        return
    copied = 0
    with stream:
        available = os.fstat(stream.fileno()).st_size
        if available > size:
            return
        for path, start, end in parts:
            if end >= available:
                break
            if path.exists():
                continue
            stream.seek(start)
            data = stream.read(end - start + 1)
            if len(data) != end - start + 1:
                break
            path.write_bytes(data)
            copied += len(data)
    if copied:
        print(f"reused {copied:,} serial download bytes", flush=True)


def fetch(out, spec, workers, chunk_size):
    name, sha, urls = spec
    dest = out / name
    if dest.is_file() and file_digest(dest) == sha:
        print(f"{name}: existing file verified", flush=True)
        return
    known_sizes = {}
    with ThreadPoolExecutor(max_workers=len(urls)) as pool:
        probes = {pool.submit(probe, u): u for u in urls}
        for job in as_completed(probes):
            url = probes[job]
            try:
                known_sizes[url] = job.result()
            except (OSError, ValueError, HTTPException) as err:
                print(f"{name}: {urlsplit(url).netloc} probe failed: {err}", flush=True)
    sources = [url for url in urls if url in known_sizes]
    if not sources or len(set(known_sizes.values())) != 1:
        raise OSError(f"No consistent HTTP Range source for {name}: {known_sizes}")
    size = known_sizes[sources[0]]
    print(f"{name}: {size:,} bytes, {workers} workers; sources "
          + ", ".join(urlsplit(u).netloc for u in sources), flush=True)
    stage = out / f".{name}.ranges-{sha[:12]}-{chunk_size}"
    for round_no in range(2):
        stage.mkdir(exist_ok=True)
        parts = [(stage / str(start), start, min(size, start + chunk_size) - 1)
                 for start in range(0, size, chunk_size)]
        if round_no == 0:
            import_prefix(out / (name + ".part"), parts, size)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tasks = [pool.submit(acquire_chunk, p, start, end, size, sources) for p, start, end in parts]
            for n, task in enumerate(as_completed(tasks), 1):
                task.result()
                if n % 8 == 0 or n == len(tasks):
                    print(f"{name}: {n}/{len(tasks)} chunks", flush=True)
        assembled = stage / "assembled"
        hasher = hashlib.sha256()
        with assembled.open("wb") as merged:
            for p, start, end in parts:
                chunk = p.read_bytes()
                if len(chunk) != end - start + 1:
                    raise OSError(f"Incorrect assembled span at {start}")
                merged.write(chunk)
                hasher.update(chunk)
        if hasher.hexdigest() == sha and assembled.stat().st_size == size:
            assembled.replace(dest)
            shutil.rmtree(stage)
            print(f"{name}: verified SHA-256 {sha}", flush=True)
            return
        stage.rename(stage.with_name(stage.name + f".failed-{time.time_ns()}"))
        print(f"{name}: SHA-256 mismatch. Isolated invalid chunks and retrying from network.", flush=True)
    raise OSError(f"SHA-256 mismatch for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("inputs"))
    parser.add_argument("--workers", type=int, choices=range(1, 11), default=8)
    parser.add_argument("--chunk-mib", type=int, choices=range(1, 33), default=4)
    parser.add_argument("--only", choices=["data", "weights"])
    args = parser.parse_args()
    import torch
    if not os.environ.get("SLURM_JOB_ID") or torch.cuda.device_count() != 1 or "5090" not in torch.cuda.get_device_name(0):
        parser.error("Run inside the single-RTX-5090 Slurm allocation")
    args.out.mkdir(parents=True, exist_ok=True)
    for key in [args.only] if args.only else INPUTS:
        with (args.out / f".fetch-{key}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            fetch(args.out, INPUTS[key], args.workers, args.chunk_mib * 1024**2)


if __name__ == "__main__":
    main()
