# 從 GitHub Release 取得共用編碼器和所選折別，核對內容後安裝。
"""Download and verify offline Dinoyolo weights from GitHub Releases."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zipfile


REPO = "Clacy2k15/DinoYolo"
TAG = "weights-d24-v1"
ENCODER = "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
MANIFEST = "bundle_manifest.json"
HASH_PATTERN = re.compile(r"[0-9a-f]{64}")
ROUTES = ["E2_V2_Full", "B1_V2_Refiner", "E2_AB_Ref", "B1_AB_Ref"]
POLICIES = ["max_class_f1", "d10_fp_cap"]
CAPS = ["main", "0.005", "0.01", "0.02"]
FILES = {"runtime.json", "heads.json", "heads.npz", "A.pt", "B.pt", "head.pt",
         "p1.pt", "d5_head.pt", "L1.pt", "S_L1.pt", "refiner.pt",
         *(f"B0_Y{i}.pt" for i in (1, 2, 3)), *(f"S_{i}.pt" for i in (1, 2, 3))}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# 核對折別、路線、操作點及必要檔案，載入模型時也會逐檔比對 SHA-256。
def verify_bundle(directory, fold, *, hashes=True):
    card = read_json(directory / MANIFEST)
    if card["version"] != 1 or card["fold"] != fold:
        raise ValueError(f"Wrong bundle format or fold at {directory}")
    if (set(card["routes"]) != set(ROUTES) or set(card["policies"]) != set(POLICIES)
            or set(card["stage1_thresholds"]) != set(CAPS)):
        raise ValueError(f"Incomplete operating points at {directory}")
    if set(card["files"]) != FILES or not HASH_PATTERN.fullmatch(card["encoder_sha256"]):
        raise ValueError(f"Incomplete bundle manifest at {directory}")
    for name, checksum in card["files"].items():
        path = directory / name
        if not path.is_file() or not HASH_PATTERN.fullmatch(checksum):
            raise ValueError(f"Missing bundle entry or digest: {path}")
        if hashes and sha256(path) != checksum:
            raise ValueError(f"SHA-256 mismatch: {path}")
    return card


# 串流寫入暫存檔。暫時性的網路失敗會重試，權限或檔案不存在的錯誤直接回報。
def download(url, path, *, retries=3):
    headers = {"User-Agent": "DinoYolo-release-fetch/1"}
    for attempt in range(retries):
        try:
            with closing(urlopen(Request(url, headers=headers), timeout=60)) as response:
                if not response.url.startswith("https://"):
                    raise ValueError("GitHub download was redirected away from HTTPS")
                with path.open("wb") as out:
                    shutil.copyfileobj(response, out, length=1024 * 1024)
            return
        except (URLError, TimeoutError, ConnectionError) as exc:
            if attempt == retries - 1 or isinstance(exc, HTTPError) and exc.code in (401, 403, 404):
                raise
            time.sleep(2 ** attempt)


# 只解出清單明列的檔案，並拒絕重複的或非預期的 ZIP 項目。
def extract_bundle(zip_path, directory):
    with zipfile.ZipFile(zip_path) as archive:
        allowed = FILES | {MANIFEST}
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != allowed:
            raise ValueError(f"Unexpected or missing ZIP entries: {zip_path}")
        for name in names:
            with archive.open(name) as source, (directory / name).open("wb") as out:
                shutil.copyfileobj(source, out, length=1024 * 1024)


# 先核對已安裝的編碼器和折別。新權重驗證完成後，才移到正式部署目錄。
def fetch(weights, folds, repo, tag, *, deploy=None):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) or not re.fullmatch(r"[\w.-]+", tag):
        raise ValueError("Expected an owner/repo and a simple Release tag")
    if any(p in (".", "..") for p in PurePosixPath(repo).parts) or tag in (".", ".."):
        raise ValueError("Invalid Release URL")
    base = f"https://github.com/{repo}/releases/download/{tag}"
    weights.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".download-", dir=weights) as work:
        hot = Path(work)
        download(base + "/SHA256SUMS.json", hot / "SHA256SUMS.json")
        checksums = read_json(hot / "SHA256SUMS.json")

        def checked(name):
            checksum = checksums[name]
            if not HASH_PATTERN.fullmatch(checksum):
                raise ValueError(f"Invalid release SHA-256 for {name}")
            target = hot / name
            print(f"[Dinoyolo] Downloading {name}...", flush=True)
            download(f"{base}/{name}", target)
            if sha256(target) != checksum:
                raise ValueError(f"Release SHA-256 mismatch: {name}")
            return target

        encoder = weights / ENCODER
        if not encoder.is_file() or sha256(encoder) != checksums[ENCODER]:
            checked(ENCODER).replace(encoder)
        deploy = weights / "deploy" if deploy is None else deploy
        deploy.mkdir(exist_ok=True)
        for fold in folds:
            target = deploy / f"F{fold}"
            if target.exists():
                card = verify_bundle(target, fold)
                if card["encoder_sha256"] != checksums[ENCODER] or card.get("release_tag") != tag:
                    raise ValueError(f"Existing bundle {target} is from a different release")
                continue
            staged = hot / target.name
            staged.mkdir()
            asset = checked(f"dinoyolo-deploy-F{fold}.zip")
            extract_bundle(asset, staged)
            card = verify_bundle(staged, fold)
            if card["encoder_sha256"] != checksums[ENCODER] or card.get("release_tag") != tag:
                raise ValueError(f"Bundle F{fold} does not match release encoder or tag")
            staged.rename(target)
            asset.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--folds", nargs="+", type=int, choices=range(1, 6))
    select.add_argument("--all-folds", action="store_true")
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--tag", default=TAG)
    args = parser.parse_args()
    folds = range(1, 6) if args.all_folds else dict.fromkeys(args.folds or [4])
    try:
        fetch(args.weights_dir, folds, args.repo, args.tag)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Weight download failed: {exc}\n")


if __name__ == "__main__":
    main()
