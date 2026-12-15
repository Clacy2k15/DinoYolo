"""Fetch only the model data. Never extract code or unlisted paths."""
from pathlib import Path
from urllib.request import Request, urlopen
import hashlib
import json
import os
import shutil
import tempfile
import time
import zipfile

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT/"models.json").read_bytes())
NAME = "DinoYolo-models.zip"
URL = "https://github.com/Clacy2k15/DinoYolo/releases/download/v2.0.0/"+NAME
TARGET = Path(os.environ.get("DINOYOLO_MODELS",ROOT/"DinoYolo-models"/"models")).resolve()

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def verified(directory=TARGET):
    for key,expected in MANIFEST["files"].items():
        p = directory/key
        if not p.resolve().is_relative_to(directory) or not p.is_file() or digest(p)!=expected:
            return False
    return True

def download(path):
    total = MANIFEST["size"]
    for attempt in range(3):
        try:
            start = path.stat().st_size if path.exists() else 0
            headers = {"User-Agent":"DinoYolo/2.0"}
            if start:
                headers["Range"] = f"bytes={start}-"
            with urlopen(Request(URL,headers=headers),timeout=120) as src:
                if src.status!=206:
                    start=0
                elif not src.headers.get("Content-Range","").startswith(f"bytes {start}-"):
                    raise ValueError("Unexpected byte range")
                with path.open("ab" if start else "wb") as dst:
                    while block:=src.read(2**20):
                        dst.write(block)
                        if dst.tell()>total:
                            raise ValueError("Download exceeds expected size")
                        print(f"\rDinoYolo  {dst.tell()/total:.0%}   {dst.tell()//2**20} MiB",end="",flush=True)
            print()
            if path.stat().st_size==total and digest(path)==MANIFEST["sha256"]:
                return
            if path.stat().st_size>=total:
                path.unlink()
            raise OSError("Incomplete or corrupt download")
        except OSError:
            if attempt==2:
                raise
            time.sleep(2**attempt)

def ensure():
    if verified():
        print("DinoYolo models verified.")
        return
    TARGET.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TARGET.parent) as tmp:
        tmp=Path(tmp)
        archive=ROOT/NAME
        stage=tmp/"models"
        legacy = os.environ.get("LOCALAPPDATA")
        old = Path(legacy)/"DinoYolo"/"v2"/"models" if legacy else None
        if old and not archive.exists() and not TARGET.exists() and verified(old):
            for key in MANIFEST["files"]:
                dest = stage/key
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(old/key, dest)
            if not verified(stage):
                raise ValueError("Model migration failed verification")
            stage.rename(TARGET)
            print("Verified models copied into DinoYolo-models.")
            return
        if not archive.exists():
            archive=tmp/NAME
            download(archive)
        elif digest(archive)!=MANIFEST["sha256"]:
            raise ValueError("Invalid local model archive. Check or remove "+str(archive))
        with zipfile.ZipFile(archive) as z:
            if sorted(z.namelist())!=sorted(MANIFEST["files"]):
                raise ValueError("Unexpected model files")
            for key in MANIFEST["files"]:
                dest=stage/key
                if not dest.resolve().is_relative_to(stage):
                    raise ValueError(key)
                dest.parent.mkdir(parents=True,exist_ok=True)
                with z.open(key) as src, dest.open("wb") as dst:
                    shutil.copyfileobj(src,dst,2**20)
        if not verified(stage):
            raise ValueError("Model integrity check failed")
        if TARGET.exists():
            # Repair known entries only. Never delete an existing user directory.
            for key in MANIFEST["files"]:
                dest=TARGET/key
                if not dest.resolve().is_relative_to(TARGET):
                    raise ValueError(key)
                dest.parent.mkdir(parents=True,exist_ok=True)
                (stage/key).replace(dest)
        else:
            stage.rename(TARGET)
    print("DinoYolo models ready.")

if __name__=="__main__":
    ensure()
