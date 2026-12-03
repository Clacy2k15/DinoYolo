# 安裝 D24 指定版本的 Dinomaly2，供首次建置推論環境使用。
"""Install the exact GitHub revision of Dinomaly2 used by D24."""

import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile


REVISION = "d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17"
SHA256 = "6effda1f4d7e320d9987e48c501c190cd90f319bad4eb8c3b5089d46800eccbb"
ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "Dinomaly2"


# 從固定提交取得上游程式，先在暫存目錄解包，再放入專案的 vendor 目錄。
def main():
    if all((VENDOR / file).is_file() for file in
           ("dinov3/hub/backbones.py", "models/vision_transformer.py", "optimizers/__init__.py")):
        return
    VENDOR.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dinomaly2-", dir=VENDOR.parent) as temp:
        work = Path(temp)
        archive = work / "upstream.zip"
        url = f"https://codeload.github.com/guojiajeremy/Dinomaly2/zip/{REVISION}"
        with urlopen(url, timeout=60) as source, archive.open("wb") as out:
            shutil.copyfileobj(source, out)
        with archive.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != SHA256:
                raise ValueError("Dinomaly2 archive SHA-256 mismatch")
        with ZipFile(archive) as source:
            source.extractall(work)
        checkout = work / f"Dinomaly2-{REVISION}"
        checkout.rename(VENDOR)


if __name__ == "__main__":
    main()
