"""Loopback-only Windows studio. One resident engine and one inference worker."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
import gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import shutil
import tempfile
import threading
import traceback
from urllib.parse import unquote
import webbrowser

from assets import verified
from studio import ALIASES, MODELS, DEVICE, EXT, Image, collect, cv2, gpu, load_model, native, np, run_batch, tick, torch

ROOT = Path(__file__).resolve().parent
VERSIONS = {key: (code, MODELS[code]) for key, code in ALIASES.items()}


def warm_image():
    # Procedural sample that exercises localization and classification without user data.
    x = np.full((800, 800, 3), 201, np.uint8)
    for radius, color in [(295, (40, 32, 27)), (226, (108, 90, 55)), (183, (51, 38, 25))]:
        cv2.circle(x, (400, 400), radius, color, -1)
    notch = np.array([[400, 20], [515, 240], [394, 300], [338, 160], [373, 172]])
    cv2.fillPoly(x, [notch], (217, 216, 218))
    return Image.fromarray(x)


def local_inputs(value, recursive):
    raw = value.strip().strip('"')
    path = Path(raw)
    if not raw or not path.is_absolute() or not re.fullmatch(r"[A-Za-z]:", path.drive):
        raise ValueError("請貼上本機完整路徑，例如 C:\\Images 或 C:\\Images\\01.png。")
    if ":" in raw[2:] or path.is_reserved() or path.resolve().drive.casefold() != path.drive.casefold():
        raise ValueError("請選擇本機磁碟中的檔案或資料夾。")
    paths = collect(path, recursive)
    if not paths:
        raise ValueError("資料夾內沒有支援的影像。")
    return [(p, p.name if path == p else str(p.relative_to(path))) for p in paths
            if p.resolve().drive.casefold() == path.drive.casefold()]


class Studio:
    def __init__(self, root, worker):
        self.root, self.worker = root, worker
        self.lock = threading.RLock()
        self.exit = ExitStack()
        self.stopping = threading.Event()
        self.engine = self.version = self.batch = None
        self.pending = []
        self.upload_id = None
        device = torch.cuda.get_device_name(0) + (" · BF16" if native else " · FP32") if gpu else "CPU · FP32"
        self.state = dict(device=device, model=None, busy=False, message="", error="", progress=0,
                          batch=None, rows=[])

    def update(self, **values):
        with self.lock:
            self.state.update(values)

    def release(self):
        self.engine = self.version = None
        self.exit.close()
        gc.collect()
        if gpu:
            torch.cuda.empty_cache()

    def warm(self, key):
        if key == self.version:
            return
        name, label = VERSIONS[key]
        self.update(model=None, message="載入並暖機中 · " + label)
        self.release()
        print(f"正在暖機 · {label} · {DEVICE}，CPU 模式可能需要數分鐘。", flush=True)
        self.engine = self.exit.enter_context(load_model(name))
        begin = tick()
        result = self.engine.predict(warm_image())
        elapsed = tick() - begin
        print(f"暖機完成 {elapsed/1000:.1f} s · 轉送 {result['decision']['forward']} · "
              f"實例 {len(result['items'])}", flush=True)
        self.version = key
        self.update(model=key, message="")

    def upload(self, filename, body, batch):
        with self.lock:
            if self.state["busy"]:
                raise ValueError("請等待目前的工作完成。")
            name = Path(filename).name
            if Path(name).suffix.lower() not in EXT or not body:
                raise ValueError("影像格式不支援或檔案為空。")
            if batch == "new":
                for old, _ in self.pending:
                    old.unlink(missing_ok=True)
                self.pending = []
                self.upload_id = secrets.token_hex(12)
            elif batch != self.upload_id:
                raise ValueError("上傳工作已變更，請重新選取影像。")
            path = self.root / ("upload-" + secrets.token_hex(12))
            path.write_bytes(body)
            self.pending.append((path, name))
            return self.upload_id

    def submit(self, data, warm_only):
        with self.lock:
            if self.stopping.is_set() or self.state["busy"]:
                raise ValueError("服務忙碌中，請稍後再試。")
            if data.get("model") not in VERSIONS:
                raise ValueError("請選取推論版本。")
            uploads = []
            if not warm_only and "upload" in data:
                if not self.pending or self.upload_id != data["upload"] or len(self.pending) != data.get("count"):
                    raise ValueError("影像上傳未完成，請重試。")
                uploads, self.pending, self.upload_id = self.pending, [], None
            self.update(busy=True, message="準備中", error="", progress=0)
            self.worker.submit(self.job, data, warm_only, uploads)

    def job(self, data, warm_only, uploads):
        stage = None
        try:
            key = data["model"]
            self.warm(key)
            if warm_only:
                return
            self.update(message="讀取影像清單")
            inputs = uploads or local_inputs(data.get("path", ""), data.get("recursive") is True)
            token = secrets.token_hex(10)
            stage = self.root / token
            out = stage / "results"

            def progress(i, n, source):
                if self.stopping.is_set():
                    raise InterruptedError()
                self.update(message=f"檢測中　{i} / {n}　{source}", progress=(i-1)/n)

            rows = run_batch(self.engine, inputs, out, progress, profile=True,
                             display_model=VERSIONS[key][1])
            if self.stopping.is_set():
                return
            self.update(message="整理結果", progress=1)
            shutil.make_archive(str(stage / "batch"), "zip", out)
            with self.lock:
                previous = self.batch
                self.batch, stage = stage, None
                self.update(batch=token, rows=rows)
            if previous:
                shutil.rmtree(previous, ignore_errors=True)
        except InterruptedError:
            pass
        except Exception as exc:
            traceback.print_exc()
            detail = str(exc) or "請確認影像可讀及裝置記憶體。"
            for code, label in MODELS.items():
                detail = detail.replace(code, label).replace(code.lower(), label)
            self.update(error="檢測未完成。"+detail)
            if self.version is None:
                self.release()
        finally:
            if stage:
                shutil.rmtree(stage, ignore_errors=True)
            for path, _ in uploads:
                path.unlink(missing_ok=True)
            self.update(busy=False, message="", progress=0)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Never log the session URL or user filenames.

    def setup(self):
        super().setup()
        self.connection.settimeout(60)

    def headers_for(self, code, mime, length, download=None):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; "
                         "base-uri 'none'; object-src 'none'; form-action 'none'; img-src 'self' blob: data:")
        if download:
            self.send_header("Content-Disposition", "attachment; filename*=UTF-8''" + download)
        self.end_headers()

    def reply(self, data, code=200):
        body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.headers_for(code, "application/json; charset=utf-8", len(body))
        self.wfile.write(body)

    def file(self, path, mime, download=None):
        with path.open("rb") as stream:
            self.headers_for(200, mime, path.stat().st_size, download)
            shutil.copyfileobj(stream, self.wfile)

    def route(self, post=False):
        server = self.server
        if self.headers.get("Host") != server.host or not self.path.startswith(server.prefix):
            return self.reply({}, 403)
        app = server.app
        endpoint = self.path[len(server.prefix):]
        if not post:
            files = {"": ("index.html", "text/html"), "style.css": ("style.css", "text/css"),
                     "app.js": ("app.js", "text/javascript")}
            if endpoint in files:
                name, mime = files[endpoint]
                return self.file(ROOT / "web" / name, mime + "; charset=utf-8")
            if endpoint == "state":
                with app.lock:
                    state = app.state.copy()
                return self.reply(state)
            with app.lock:
                stage = app.batch
                label = app.state["rows"][0]["model"] if stage else ""
            if stage and endpoint == stage.name + "/batch.zip":
                from urllib.parse import quote
                return self.file(stage / "batch.zip", "application/zip", quote(f"DinoYolo-{label}.zip"))
            if stage and re.fullmatch(stage.name + r"/[0-9]{4,}/(input|overlay|heat)\.png", endpoint):
                return self.file(stage / "results" / endpoint.split("/", 1)[1], "image/png")
            return self.reply({}, 404)

        if self.headers.get("Origin") != "http://" + server.host or self.headers.get("X-Studio") != "1":
            return self.reply({}, 403)
        size = int(self.headers.get("Content-Length", "-1"))
        if not 0 <= size <= (200*1024**2 if endpoint == "upload" else 65536):
            return self.reply({"error": "單張上傳上限為 200 MB。"}, 413)
        body = self.rfile.read(size)
        if len(body) != size:
            raise ValueError("檔案傳輸中斷。")
        if endpoint == "upload":
            token = app.upload(unquote(self.headers.get("X-Name", "")), body, self.headers.get("X-Batch"))
            return self.reply({"token": token})
        if endpoint in ("warm", "run"):
            app.submit(json.loads(body), endpoint == "warm")
            return self.reply({})
        if endpoint == "stop":
            app.stopping.set()
            try:
                self.reply({"stopping": True})
            finally:
                server.shutdown()
            return
        self.reply({}, 404)

    def dispatch(self, post):
        try:
            self.route(post)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            self.reply({"error": str(exc)}, 400)

    def do_GET(self):
        self.dispatch(False)

    def do_POST(self):
        self.dispatch(True)


def main(startup=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--model", choices=VERSIONS, default="fast")
    args = parser.parse_args()
    if not verified():
        raise RuntimeError("模型檔案未就緒，請執行 run_gui.bat。")
    with tempfile.TemporaryDirectory(prefix="dinoyolo-", ignore_cleanup_errors=True) as folder, \
            ThreadPoolExecutor(max_workers=1) as worker, \
            ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        app = server.app = Studio(Path(folder), worker)
        server.host = "127.0.0.1:" + str(server.server_port)
        server.prefix = "/" + secrets.token_urlsafe(24) + "/"
        url = "http://" + server.host + server.prefix
        try:
            label = "[4/4] 正在準備推論模型，CPU 暖機可能需要數分鐘"
            with startup(label) if startup else nullcontext():
                worker.submit(app.warm, args.model).result()
            print("DinoYolo " + url, flush=True)
            if not args.no_browser:
                webbrowser.open(url)
            server.serve_forever(poll_interval=0.15)
        except KeyboardInterrupt:
            pass
        finally:
            app.stopping.set()
            worker.submit(app.release).result()
            print("DinoYolo 已關閉。", flush=True)


if __name__ == "__main__":
    main()
