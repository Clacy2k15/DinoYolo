"""Restore the versioned release payload locally using the bundled standard library."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from contextlib import contextmanager
import argparse
import hashlib
import json
import lzma
import os
import shutil
import struct
import sys
import tarfile
import tempfile
import threading
import time
import zlib
import zipfile

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "DinoYolo-models"
DATA = CACHE / "payload"
PACK = json.loads((ROOT / "offline.json").read_bytes())
MODELS_BYTES = (ROOT / "models.json").read_bytes()
MODELS_DIGEST = hashlib.sha256(MODELS_BYTES).hexdigest()
WEIGHTS = json.loads(MODELS_BYTES)["files"]


@contextmanager
def activity(label):
    done = threading.Event()
    start = time.monotonic()
    print(label, flush=True)

    def report():
        while not done.wait(12):
            print(f"  {label}　{int(time.monotonic() - start)} 秒", flush=True)

    thread = threading.Thread(target=report, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


def check(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"檔案校驗失敗，請重新下載 {path.name}")


def check_space(size):
    if shutil.disk_usage(CACHE).free < size + 128 * 1024**2:
        raise OSError(f"磁碟空間不足，請至少保留 {size/1e9 + .2:.1f} GB 後重試。")


def show(pct, old, prefix=""):
    if pct // 10 > old // 10:
        print(f"  {prefix}{pct:3d}%", flush=True)
    return pct


def _decode_block(item):
    length, payload = item
    raw = zlib.decompress(payload)
    if len(raw) != length:
        raise ValueError("模型資料不完整")
    value = bytearray(length)
    half = (length + 1) // 2
    value[0::2] = raw[:half]
    value[1::2] = raw[half:]
    return value


def _write_model_stamp(target):
    entries = {}
    for key in WEIGHTS:
        st = (target / key).stat()
        entries[key] = [st.st_size, st.st_mtime_ns]
    stamp = target / ".verified.json"
    tmp = target / ".verified.json.tmp"
    tmp.write_text(json.dumps({"manifest": MODELS_DIGEST, "files": entries}, separators=(",", ":")), encoding="utf-8")
    tmp.replace(stamp)


def unpack_models():
    target = CACHE / "models"
    if all((target / name).is_file() for name in WEIGHTS):
        return target
    package = DATA / "weights.bin"
    check(package, PACK["weights"]["sha256"])
    check_space(PACK["weights"]["size"])
    workers = min(8, max(2, os.cpu_count() or 2))
    pkg_size = package.stat().st_size
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp, package.open("rb") as src, \
            ThreadPoolExecutor(max_workers=workers) as pool:
        stage = Path(tmp)
        old = 0
        for key, digest in sorted(WEIGHTS.items()):
            dst = stage / key
            dst.parent.mkdir(exist_ok=True, parents=True)
            n, = struct.unpack("<Q", src.read(8))
            h = hashlib.sha256()
            with dst.open("wb") as out:
                while n:
                    batch = []
                    while n and len(batch) < workers * 2:
                        length, stored = struct.unpack("<II", src.read(8))
                        if not 0 < length <= min(n, 4*1024**2):
                            raise ValueError("模型資料長度異常")
                        batch.append((length, src.read(stored)))
                        n -= length
                    for value in pool.map(_decode_block, batch):
                        h.update(value)
                        out.write(value)
                    old = show(100 * src.tell() // pkg_size, old, "模型 ")
            if h.hexdigest() != digest:
                raise ValueError("模型校驗失敗 " + key)
        target.mkdir(exist_ok=True)
        for key in WEIGHTS:
            dst = target / key
            dst.parent.mkdir(parents=True, exist_ok=True)
            (stage / key).replace(dst)
        _write_model_stamp(target)
    return target


def package_dir(kind):
    return CACHE / (kind + "-" + PACK[kind]["id"])


def installed(kind):
    path = package_dir(kind)
    ready = path / ".ready"
    return ready.is_file() and ready.read_text("ascii") == PACK[kind]["id"]


def gpu_parts():
    if installed("nvidia"):
        return []
    names = [part["name"] for part in PACK["nvidia"]["parts"]]
    # Explorer may create an extra folder when extracting the main zip.
    folders = [ROOT, DATA, ROOT.parent, ROOT.parent.parent]
    files = [next((base / n for base in folders if (base / n).is_file()), None) for n in names]
    if not any(files):
        return None
    if not all(files):
        raise ValueError("加速套件不完整，請補齊 " + "、".join(n for n, f in zip(names, files) if not f)
                         + " 或改用 run_cpu.bat")
    return files


@contextmanager
def compressed_stream(path):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo("nvidia.tar.xz")
            with archive.open(info) as stream:
                yield stream, info.file_size
    else:
        with path.open("rb") as stream:
            yield stream, path.stat().st_size


def unpack(kind, paths=None):
    target = package_dir(kind)
    if installed(kind):
        return target
    info = PACK[kind]
    if paths is None:
        paths = [DATA / p["name"] for p in info["parts"]]
    check_space(info["size"])
    for spec, src in zip(info["parts"], paths, strict=True):
        check(src, spec["sha256"])
    if target.exists():
        raise RuntimeError(f"執行環境不完整，請將 {target.name} 重新命名後再啟動。")
    old = 0
    prefix = {"common": "依賴 ", "cpu": "CPU ", "nvidia": "GPU "}.get(kind, "")
    with compressed_stream(paths[0]) as (stream, total):
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            stage = Path(tmp) / kind
            stage.mkdir()
            with lzma.LZMAFile(stream) as decoded, tarfile.open(fileobj=decoded, mode="r|", bufsize=1024**2) as tar:
                for item in tar:
                    name = PurePosixPath(item.name)
                    if (not item.isfile() or name.is_absolute() or ".." in name.parts
                            or ":" in item.name or "\\" in item.name):
                        raise ValueError("無效的套件路徑")
                    dest = stage / name
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    with tar.extractfile(item) as source, dest.open("xb") as out:
                        while chunk := source.read(1024**2):
                            out.write(chunk)
                            old = show(100 * stream.tell() // total, old, prefix)
                while decoded.read(1024**2):
                    pass
            (stage / ".ready").write_text(info["id"], encoding="ascii")
            stage.rename(target)
    return target


def configure(cpu):
    for key, name in [("YOLO_CONFIG_DIR", "ultralytics"), ("HF_HOME", "huggingface"),
                      ("TORCH_HOME", "torch"), ("MPLCONFIGDIR", "matplotlib"),
                      ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("CUDA_CACHE_PATH", "cuda")]:
        os.environ[key] = str(CACHE / name)
    os.environ.update(HF_HUB_OFFLINE="1", YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                      DINOYOLO_DEVICE="cpu" if cpu else "auto", PYTHONNOUSERSITE="1")
    gpu = None if cpu else gpu_parts()
    kind = "cpu" if gpu is None else "nvidia"
    print("  " + ("CPU 相容模式" if kind == "cpu" else "NVIDIA 加速套件"), flush=True)
    need_models = not all((CACHE / "models" / name).is_file() for name in WEIGHTS)
    need_common = not installed("common")
    need_runtime = not installed(kind)
    total_needed = (
        (PACK["weights"]["size"] if need_models else 0)
        + (PACK["common"]["size"] if need_common else 0)
        + (PACK[kind]["size"] if need_runtime else 0)
    )
    if total_needed:
        check_space(total_needed)
    with activity("[1/3] 準備本機模型與離線執行環境"):
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_models = pool.submit(unpack_models)
            f_common = pool.submit(unpack, "common")
            f_runtime = pool.submit(unpack, kind, gpu)
            models_dir = f_models.result()
            common = f_common.result()
            runtime = f_runtime.result()
    os.environ["DINOYOLO_MODELS"] = str(models_dir)
    sys.path[:0] = [str(ROOT), str(runtime), str(common)]
    return kind


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--model", choices=["fast", "original"], default="fast")
    args = parser.parse_args()
    os.chdir(ROOT)
    print("DinoYolo　／　Windows 離線版　　首次解壓需要數分鐘，無須下載套件。", flush=True)
    import msvcrt
    with (CACHE / "prepare.lock").open("a+b") as handle:
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("另一個視窗正在準備環境，請稍後再試。") from exc
        kind = configure(args.cpu)
    with activity("[2/3] 載入影像處理套件與檢查裝置"):
        import torch
        if kind == "nvidia" and (not torch.cuda.is_available() or
                                 not (7, 5) <= torch.cuda.get_device_capability() < (10, 0)):
            raise RuntimeError("目前無法使用此 NVIDIA 套件。請更新驅動程式或啟動 run_cpu.bat。")
        import gui
    if args.prepare_only:
        if not gui.verified(fast=False):
            raise RuntimeError("模型校驗失敗")
        print("環境及模型檢查完成。", flush=True)
        return
    print("[3/3] 啟動網頁介面，模型將於背景完成暖機。", flush=True)
    sys.argv = ["gui.py", "--model", args.model] + (["--no-browser"] if args.no_browser else [])
    gui.main(startup=activity)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"啟動失敗　{exc}", file=sys.stderr)
        print("請完整解壓縮至較短的可寫入路徑，例如 C:\\DinoYolo。若加速套件無法使用，請嘗試 run_cpu.bat。", file=sys.stderr)
        raise
