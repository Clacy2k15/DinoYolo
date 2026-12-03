# Windows 啟動器用此模組檢查虛擬環境，並在需要時準備預設權重。
"""Check the inference environment and prepare default weights for the GUI."""

import argparse
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

from .fetch_weights import ENCODER, REPO, TAG, fetch


# 以 Python 版本、Dinomaly2 檔案與已安裝的套件版本判斷是否需重新安裝。
def environment_ready(root: Path) -> bool:
    if sys.version_info[:2] != (3, 12):
        return False
    vendor = root / "vendor" / "Dinomaly2"
    if not all((vendor / name).is_file() for name in (
        "dinov3/hub/backbones.py", "models/vision_transformer.py", "optimizers/__init__.py"
    )):
        return False
    try:
        from packaging.requirements import Requirement

        lines = (root / "requirements-infer.txt").read_text(encoding="utf-8").splitlines()
        packages = [Requirement(line) for raw in lines if (line := raw.strip()) and not line.startswith("#")]
        packages.extend(Requirement(name) for name in ("torch", "torchvision"))
        return all(req.specifier.contains(version(req.name)) for req in packages)
    except (ImportError, OSError, PackageNotFoundError, ValueError):
        return False


# 共用編碼器與任一可用折別齊備時即可啟動。首次安裝預設取得 F4。
def prepare_weights(weights: Path) -> None:
    from .engine import list_available_folds

    encoder = weights / ENCODER
    if encoder.is_file() and encoder.stat().st_size > 0 and list_available_folds(weights / "deploy"):
        return
    print("[Dinoyolo] Preparing default F4 weights. First download is about 1.2 GB.", flush=True)
    fetch(weights, [4], REPO, TAG)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-environment", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.check_environment:
        return 0 if environment_ready(root) else 1
    try:
        prepare_weights(root / "weights")
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"[Dinoyolo] Could not prepare weights: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
