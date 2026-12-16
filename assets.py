"""Fetch and verify model data with cross-session resumable parallel Range downloads and fast local stamp."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
import zipfile

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "models.json"
MANIFEST_BYTES = MANIFEST_PATH.read_bytes()
MANIFEST_DIGEST = hashlib.sha256(MANIFEST_BYTES).hexdigest()
MANIFEST = json.loads(MANIFEST_BYTES)
NAME = "DinoYolo-models.zip"
URL = "https://github.com/Clacy2k15/DinoYolo/releases/download/v2.3.0/" + NAME
TARGET = Path(os.environ.get("DINOYOLO_MODELS", ROOT / "DinoYolo-models" / "models")).resolve()
STAMP = ".verified.json"
WORKERS = 8
CHUNK_SIZE = 8 * 1024 * 1024


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_stamp(directory=None):
    directory = Path(TARGET if directory is None else directory).resolve()
    entries = {}
    for key in MANIFEST["files"]:
        p = directory / key
        st = p.stat()
        entries[key] = [st.st_size, st.st_mtime_ns]
    data = {"manifest": MANIFEST_DIGEST, "files": entries}
    tmp = directory / (STAMP + ".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    tmp.replace(directory / STAMP)


def _stamp_valid(directory):
    stamp_path = directory / STAMP
    if not stamp_path.is_file():
        return False
    try:
        data = json.loads(stamp_path.read_bytes())
    except (OSError, ValueError):
        return False
    if data.get("manifest") != MANIFEST_DIGEST:
        return False
    files = data.get("files")
    if not isinstance(files, dict) or set(files) != set(MANIFEST["files"]):
        return False
    for key, expected in files.items():
        p = directory / key
        try:
            st = p.stat()
        except OSError:
            return False
        if not p.resolve().is_relative_to(directory) or [st.st_size, st.st_mtime_ns] != expected:
            return False
    return True


def verified(directory=None, *, fast=True):
    directory = Path(TARGET if directory is None else directory).resolve()
    if fast and _stamp_valid(directory):
        return True
    for key, expected in MANIFEST["files"].items():
        p = directory / key
        if not p.resolve().is_relative_to(directory) or not p.is_file() or digest(p) != expected:
            return False
    try:
        write_stamp(directory)
    except OSError:
        pass
    return True


def _resume_paths():
    tag = MANIFEST["sha256"][:12]
    part = TARGET.parent / f".{NAME}.{tag}.part"
    state = TARGET.parent / f".{NAME}.{tag}.state.json"
    single = TARGET.parent / f".{NAME}.{tag}.single.part"
    return part, state, single


def _load_state(part_path, state_path, total, chunk_size):
    if not part_path.is_file() or part_path.stat().st_size != total or not state_path.is_file():
        return set()
    try:
        data = json.loads(state_path.read_bytes())
    except (OSError, ValueError):
        return set()
    if (
        data.get("sha256") != MANIFEST["sha256"]
        or data.get("size") != total
        or data.get("chunk_size") != chunk_size
    ):
        return set()
    max_idx = (total + chunk_size - 1) // chunk_size
    return {int(i) for i in data.get("done", []) if isinstance(i, int) and 0 <= i < max_idx}


def _save_state(state_path, total, chunk_size, completed):
    payload = {
        "sha256": MANIFEST["sha256"],
        "size": total,
        "chunk_size": chunk_size,
        "done": sorted(completed),
    }
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    tmp.replace(state_path)


def _probe_range():
    """Return (resolved_url, supports_range). Raises OSError on network failure after retries."""
    last_exc = None
    for attempt in range(3):
        try:
            req = Request(URL, headers={"User-Agent": "DinoYolo/2.4", "Range": "bytes=0-0"})
            with urlopen(req, timeout=30) as resp:
                final_url = resp.url
                if not final_url.startswith("https://"):
                    raise ValueError("Download redirected away from HTTPS")
                if resp.status == 206:
                    cr = resp.headers.get("Content-Range", "")
                    if cr.startswith("bytes 0-0/") and int(cr.split("/", 1)[1]) == MANIFEST["size"]:
                        return final_url, True
            return URL, False
        except OSError as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(2**attempt)
    raise last_exc


def _download_single(single_path):
    """Single-stream fallback into its own file, never touching parallel .part/.state.json."""
    total = MANIFEST["size"]
    for attempt in range(3):
        try:
            start = single_path.stat().st_size if single_path.exists() else 0
            if start > total:
                single_path.unlink()
                start = 0
            if start == total and digest(single_path) == MANIFEST["sha256"]:
                return single_path
            if start == total:
                single_path.unlink()
                start = 0
            t0 = time.monotonic()
            session_bytes = 0
            headers = {"User-Agent": "DinoYolo/2.4"}
            if start:
                headers["Range"] = f"bytes={start}-"
                print(f"DinoYolo  Resuming from {start/1e6:.1f}/{total/1e6:.1f} MB ({start/total:.0%})", flush=True)
            with urlopen(Request(URL, headers=headers), timeout=120) as src:
                if not src.url.startswith("https://"):
                    raise ValueError("Download redirected away from HTTPS")
                if src.status != 206:
                    start = 0
                elif not src.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                    raise ValueError("Unexpected byte range")
                with single_path.open("ab" if start else "wb") as dst:
                    while block := src.read(2**20):
                        dst.write(block)
                        session_bytes += len(block)
                        done = dst.tell()
                        if done > total:
                            raise ValueError("Download exceeds expected size")
                        speed = session_bytes / max(time.monotonic() - t0, 0.1) / 1e6
                        print(f"\rDinoYolo  {done/total:4.0%}  {done/1e6:5.1f}/{total/1e6:.1f} MB  {speed:5.1f} MB/s", end="", flush=True)
            print()
            if single_path.stat().st_size == total and digest(single_path) == MANIFEST["sha256"]:
                return single_path
            if single_path.stat().st_size >= total:
                single_path.unlink()
            raise OSError("Incomplete or corrupt download")
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    raise OSError("Download failed")


def download(path, state_path, single_path):
    total = MANIFEST["size"]
    completed = _load_state(path, state_path, total, CHUNK_SIZE)
    num_chunks = (total + CHUNK_SIZE - 1) // CHUNK_SIZE

    # Fast-path if a previous run already finished downloading before extraction completed.
    if len(completed) == num_chunks and path.is_file() and path.stat().st_size == total:
        if digest(path) == MANIFEST["sha256"]:
            print("DinoYolo  Reusing verified downloaded archive.", flush=True)
            return path
        path.unlink(missing_ok=True)
        state_path.unlink(missing_ok=True)
        completed = set()
    if single_path.is_file() and single_path.stat().st_size == total and digest(single_path) == MANIFEST["sha256"]:
        print("DinoYolo  Reusing verified downloaded archive.", flush=True)
        return single_path

    try:
        resolved_url, supports_range = _probe_range()
    except OSError:
        # Network probe failed. Never wipe saved parallel chunk state!
        if completed:
            print(
                f"DinoYolo  Network unavailable; preserved {len(completed)}/{num_chunks} downloaded parts for resume.",
                flush=True,
            )
            raise
        supports_range = False
        resolved_url = URL

    if not supports_range or total < CHUNK_SIZE * 2:
        # Download into isolated single_path so existing parallel .part/.state.json are preserved if interrupted.
        return _download_single(single_path)

    ranges = [(i, s, min(s + CHUNK_SIZE - 1, total - 1)) for i, s in enumerate(range(0, total, CHUNK_SIZE))]
    if not completed:
        with path.open("wb") as f:
            f.truncate(total)
        _save_state(state_path, total, CHUNK_SIZE, completed)

    pending = [item for item in ranges if item[0] not in completed]
    resumed_bytes = sum(e - s + 1 for i, s, e in ranges if i in completed)
    if resumed_bytes:
        print(
            f"DinoYolo  Resuming download from {resumed_bytes/1e6:.1f}/{total/1e6:.1f} MB "
            f"({resumed_bytes/total:.0%}, {len(pending)} parts remaining)",
            flush=True,
        )

    lock = threading.Lock()
    done = [resumed_bytes]
    session_bytes = [0]
    t0 = time.monotonic()
    last_print = [0.0]

    def fetch_part(idx, start, end):
        expected = end - start + 1
        target_url = resolved_url
        for attempt in range(4):
            written = 0
            try:
                req = Request(target_url, headers={"User-Agent": "DinoYolo/2.4", "Range": f"bytes={start}-{end}"})
                with urlopen(req, timeout=60) as resp:
                    if not resp.url.startswith("https://"):
                        raise ValueError("Download redirected away from HTTPS")
                    if resp.status != 206:
                        raise OSError(f"Expected 206, got {resp.status}")
                    with path.open("r+b") as out:
                        out.seek(start)
                        while block := resp.read(256 * 1024):
                            out.write(block)
                            written += len(block)
                            with lock:
                                done[0] += len(block)
                                session_bytes[0] += len(block)
                                now = time.monotonic()
                                if now - last_print[0] >= 0.25 or done[0] >= total:
                                    last_print[0] = now
                                    speed = session_bytes[0] / max(now - t0, 0.1) / 1e6
                                    print(
                                        f"\rDinoYolo  {done[0]/total:4.0%}  {done[0]/1e6:5.1f}/{total/1e6:.1f} MB  {speed:5.1f} MB/s",
                                        end="",
                                        flush=True,
                                    )
                        out.flush()
                if written != expected:
                    raise OSError(f"Short read {written} != {expected}")
                with lock:
                    completed.add(idx)
                    _save_state(state_path, total, CHUNK_SIZE, completed)
                return
            except OSError:
                with lock:
                    done[0] -= written
                    session_bytes[0] = max(0, session_bytes[0] - written)
                if attempt == 3:
                    raise
                target_url = URL
                time.sleep(1.5**attempt)

    if pending:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = [pool.submit(fetch_part, i, s, e) for i, s, e in pending]
            for fut in as_completed(futures):
                fut.result()
        print()

    if path.stat().st_size != total or digest(path) != MANIFEST["sha256"]:
        path.unlink(missing_ok=True)
        state_path.unlink(missing_ok=True)
        raise OSError("Incomplete or corrupt parallel download")
    return path


def _cleanup_parts():
    for pattern in (
        f".{NAME}.*.part",
        f".{NAME}.*.single.part",
        f".{NAME}.*.state.json",
        f".{NAME}.*.state.tmp",
    ):
        for p in TARGET.parent.glob(pattern):
            p.unlink(missing_ok=True)


def ensure(*, full_check=False):
    if verified(fast=not full_check):
        _cleanup_parts()
        print("DinoYolo models verified.", flush=True)
        return
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    part_path, state_path, single_path = _resume_paths()
    with tempfile.TemporaryDirectory(dir=TARGET.parent) as tmp:
        tmp = Path(tmp)
        archive = ROOT / NAME
        stage = tmp / "models"
        legacy = os.environ.get("LOCALAPPDATA")
        old = Path(legacy) / "DinoYolo" / "v2" / "models" if legacy else None
        if old and not archive.exists() and not TARGET.exists() and verified(old, fast=False):
            for key in MANIFEST["files"]:
                dest = stage / key
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(old / key, dest)
            if not verified(stage, fast=False):
                raise ValueError("Model migration failed verification")
            stage.rename(TARGET)
            _cleanup_parts()
            print("Verified models copied into DinoYolo-models.", flush=True)
            return
        if not archive.exists():
            archive = download(part_path, state_path, single_path)
        elif digest(archive) != MANIFEST["sha256"]:
            raise ValueError("Invalid local model archive. Check or remove " + str(archive))
        with zipfile.ZipFile(archive) as z:
            if sorted(z.namelist()) != sorted(MANIFEST["files"]):
                raise ValueError("Unexpected model files")
            for key in MANIFEST["files"]:
                dest = stage / key
                if not dest.resolve().is_relative_to(stage):
                    raise ValueError(key)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.open(key) as src, dest.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 2**20)
        if not verified(stage, fast=False):
            raise ValueError("Model integrity check failed")
        if TARGET.exists():
            # Repair known entries only. Never delete an existing user directory.
            for key in MANIFEST["files"]:
                dest = TARGET / key
                if not dest.resolve().is_relative_to(TARGET):
                    raise ValueError(key)
                dest.parent.mkdir(parents=True, exist_ok=True)
                (stage / key).replace(dest)
            write_stamp(TARGET)
        else:
            stage.rename(TARGET)
    _cleanup_parts()
    print("DinoYolo models ready.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-check", action="store_true")
    args = parser.parse_args()
    ensure(full_check=args.full_check)
