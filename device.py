"""Device selection for both fixed deployment models."""
import hashlib
import os
from contextlib import nullcontext
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("DINOYOLO_MODELS", ROOT/"DinoYolo-models"/"models"))
mode = os.environ.get("DINOYOLO_DEVICE", "auto")
if mode not in ("auto","cpu","cuda","cuda-fp32"):
    raise ValueError("DINOYOLO_DEVICE must be auto, cpu, cuda or cuda-fp32")
gpu = mode != "cpu" and torch.cuda.is_available() and torch.cuda.get_device_capability() >= (7,5)
native = gpu and mode != "cuda-fp32" and torch.cuda.get_device_capability()[0] >= 8
if mode.startswith("cuda") and not gpu:
    raise RuntimeError("目前無法使用 CUDA，請改用自動模式或確認 NVIDIA 驅動程式及 GPU。")
DEVICE = torch.device("cuda" if gpu else "cpu")
FAST_DTYPE = torch.bfloat16 if native else torch.float32

def autocast_context():
    return torch.autocast("cuda", dtype=torch.bfloat16) if native else nullcontext()

def rng_devices():
    return [torch.cuda.current_device()] if gpu else []

def restore_rng(state):
    if gpu:
        torch.cuda.set_rng_state(state)
    else:
        # CUDA generator states have a different format. Derive a stable CPU seed per head.
        digest = hashlib.sha256(state.numpy().tobytes()).digest()
        torch.random.default_generator.manual_seed(int.from_bytes(digest[:8], "little"))
