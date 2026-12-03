# Dinomaly2 的固定架構、凍結 DINOv3 編碼、異常圖生成與訓練工具。
"""Pinned Dinomaly2 architecture, FP32-sensitive operations and encoder-only cache."""
import copy
import math
import random
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/Dinomaly2"))
from dinov3.hub.backbones import dinov3_vitb16
from models.vision_transformer import Block, LinearAttention2
from models.uad import Dinomaly
from optimizers import StableAdamW


def seed_all(seed=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def configure_precision():
    # PyTorch 2.9 precision API; do not mix with legacy allow_tf32 switches.
    torch.backends.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    torch.backends.cudnn.conv.fp32_precision = "tf32"


def worker_seed(_):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def loader(dataset, cfg, train=False, batch=None, generator=None):
    return DataLoader(dataset, batch_size=batch or cfg["train_batch" if train else "eval_batch"],
                      shuffle=train, drop_last=train, num_workers=cfg["workers"],
                      pin_memory=True, persistent_workers=True, prefetch_factor=cfg["prefetch_factor"],
                      worker_init_fn=worker_seed, generator=generator)


class Images(Dataset):
    def __init__(self, root, rows, cfg):
        self.root, self.rows = Path(root), rows
        self.transform = transforms.Compose([
            transforms.Resize((cfg["input_size"], cfg["input_size"])), transforms.ToTensor(),
            transforms.Normalize(cfg["normalize_mean"], cfg["normalize_std"])])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        with Image.open(self.root / self.rows[i]["image_path"]) as im:
            return self.transform(im.convert("RGB")), i


class Indices(Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return i


class Decoder(nn.Module):
    def __init__(self, bottleneck, decoder, groups, storage_tokens=4):
        super().__init__()
        self.bottleneck, self.decoder = bottleneck, decoder
        self.groups, self.storage_tokens = groups, storage_tokens

    def forward(self, features):
        # Cache contains all eight unmodified token sequences before dropout.
        layers = list(features.unbind(dim=1))
        x = torch.stack(layers, dim=1).mean(dim=1).detach()
        for block in self.bottleneck:
            x = block(x)
        decoded = []
        for block in self.decoder:
            x = block(x, attn_mask=None)
            decoded.append(x)
        decoded.reverse()
        # CAR/normalization and cosine-loss inputs explicitly retain FP32.
        with torch.autocast("cuda", enabled=False):
            en, de = [], []
            for group in self.groups:
                e = torch.stack([layers[i].float() for i in group], dim=1).mean(dim=1)
                d = torch.stack([decoded[i].float() for i in group], dim=1).mean(dim=1)
                e = F.layer_norm(e[:, 1 + self.storage_tokens:] - e[:, :1], (768,), eps=1e-8)
                d = d[:, 1 + self.storage_tokens:]
                en.append(e.transpose(1, 2).reshape(-1, 768, 28, 28).contiguous())
                de.append(d.transpose(1, 2).reshape(-1, 768, 28, 28).contiguous())
        return en, de


# 依設定建立共用編碼器和對應的異常重建模型。
def make_model(cfg, device="cuda"):
    encoder = dinov3_vitb16(pretrained=False)
    state = torch.load(ROOT / cfg["weight"], map_location="cpu", weights_only=True)
    encoder.load_state_dict(state, strict=True)
    del state
    encoder.requires_grad_(False).eval().to(device)
    bottleneck = nn.ModuleList([
        nn.Sequential(nn.Linear(768, 256), nn.Dropout(cfg["dropout"])),
        nn.Sequential(nn.Linear(256, 3072), nn.GELU(), nn.Dropout(cfg["dropout"]),
                      nn.Linear(3072, 768), nn.Dropout(cfg["dropout"]))])
    blocks = nn.ModuleList([
        Block(dim=768, num_heads=12, mlp_ratio=4., qkv_bias=True,
              norm_layer=partial(nn.LayerNorm, eps=1e-8), attn=partial(LinearAttention2, eps=1e-8))
        for _ in range(8)])
    reference = Dinomaly(encoder, bottleneck, blocks, target_layers=cfg["target_layers"],
                         fuse_layer_encoder=cfg["groups"], fuse_layer_decoder=cfg["groups"],
                         use_get_intermediate=True, remove_class_token=False,
                         context_aware_recenter=True)
    reference.init_weights()
    model = Decoder(bottleneck, blocks, cfg["groups"], encoder.n_storage_tokens).to(device)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    return encoder, model


# 集中執行編碼並選擇裝置支援的精度，供快取和線上推論使用。
@torch.no_grad()
def encode(encoder, images, cfg, dtype=torch.bfloat16):
    encoder.eval()
    with torch.autocast(images.device.type, dtype=dtype, enabled=images.is_cuda):
        layers = encoder._get_intermediate_layers_not_chunked(images, cfg["target_layers"])
    # This DINOv3 backbone uses bf16 layernorm; establish one shared BF16
    # interface for both cached and uncached paths, recorded in the manifest.
    features = torch.stack([x.to(dtype if images.is_cuda else torch.float32) for x in layers], dim=1)
    assert features.shape[1:] == (8, 789, 768), features.shape
    return features


def loose_loss(en, de, step, cfg, hook_counter=None):
    p = min(cfg["ll_ratio"] * step / cfg["ll_warmup_steps"], cfg["ll_ratio"])
    with torch.autocast("cuda", enabled=False):
        total = 0
        for a, b in zip(en, de):
            a, b = a.detach().float(), b.float()
            with torch.no_grad():
                dist = (1 - F.cosine_similarity(a, b)).unsqueeze(1)
                k = max(1, int(dist.numel() * (1 - p)))
                threshold = torch.topk(dist.reshape(-1), k=k)[0][-1]
                easy = dist < threshold
            total = total + (1 - F.cosine_similarity(a.flatten(1), b.flatten(1))).mean()

            def modify(grad, easy=easy):
                if hook_counter is not None:
                    hook_counter[0] += 1
                return torch.where(easy, grad * cfg["ll_factor"], grad)

            b.register_hook(modify)
        return total / len(en)


def optimizer_for(model, cfg):
    return StableAdamW([
        {"params": model.bottleneck[0].parameters(), "lr": cfg["learning_rates"][0]},
        {"params": model.bottleneck[1].parameters(), "lr": cfg["learning_rates"][1]},
        {"params": model.decoder.parameters(), "lr": cfg["learning_rates"][2]}],
        lr=0.002, betas=tuple(cfg["betas"]), eps=cfg["optimizer_eps"],
        weight_decay=cfg["weight_decay"], amsgrad=False)


def scheduler_for(optimizer, cfg):
    def coefficient(step):
        if step < cfg["lr_warmup_steps"]:
            return step / cfg["lr_warmup_steps"]
        progress = (step - cfg["lr_warmup_steps"]) / (cfg["max_steps"] - cfg["lr_warmup_steps"])
        return cfg["lr_final_ratio"] + (1 - cfg["lr_final_ratio"]) * 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, coefficient)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state_all(state["cuda"])


# 保存可重用的編碼器結果，降低訓練中重複讀圖和計算的成本。
def cache_features(encoder, dataset, cfg, device, announce):
    n = len(dataset)
    shape = (n, 8, 789, 768)
    size = math.prod(shape) * 2
    if device == "cuda" and size > cfg["gpu_cache_max_gib"] * 1024**3:
        device = "cpu"
    try:
        cache = torch.empty(shape, dtype=torch.bfloat16, device=device)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        device = "cpu"
        cache = torch.empty(shape, dtype=torch.bfloat16)
    if device == "cpu":
        cache.share_memory_()
    dl = loader(dataset, cfg)
    start = time.monotonic()
    for batch, ids in dl:
        features = encode(encoder, batch.cuda(non_blocking=True), cfg)
        cache[ids.to(cache.device)] = features.to(cache.device)
        if int(ids[-1]) % 512 < cfg["eval_batch"] or int(ids[-1]) == n - 1:
            announce("encoder_cache", count=int(ids[-1]) + 1, total=n, device=device,
                     gib=size / 1024**3, seconds=time.monotonic() - start)
    del dl
    return cache


# 比較編碼特徵與重建結果，整理各層產生的像素異常圖。
@torch.no_grad()
def anomaly_maps(en, de, cfg):
    with torch.autocast("cuda", enabled=False):
        maps = [F.interpolate((1 - F.cosine_similarity(a.float(), b.float()))[:, None],
                              (448, 448), mode="bilinear", align_corners=True) for a, b in zip(en, de)]
        result = torch.stack(maps).mean(0)
        xy = torch.arange(-2, 3, device=result.device, dtype=torch.float32)
        kernel = torch.exp(-(xy[:, None]**2 + xy[None, :]**2) / (2 * cfg["gaussian_sigma"]**2))
        kernel = (kernel / kernel.sum())[None, None]
        return F.conv2d(result, kernel, padding=2)[:, 0]


def optimization_step(forward, model, features, optimizer, scheduler, step, cfg, counter=None):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        en, de = forward(features)
    loss = loose_loss(en, de, step, cfg, counter)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    return loss.detach(), norm.detach()


def performance_probe(model, features, cfg, announce, remaining_steps=None):
    """Identical initial states/seeds for each path; restore them before step zero."""
    initial = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    initial_rng = rng_state()
    report = {}
    candidates = {"eager": model}
    try:
        candidates["compiled"] = torch.compile(model, **cfg["compile"])
    except Exception as exc:
        report["compile_setup_error"] = repr(exc)
    selected = model
    eager_output = None
    for label, forward in candidates.items():
        announce("performance_probe", path=label, phase="start")
        model.load_state_dict(initial)
        restore_rng(initial_rng)
        optimizer = optimizer_for(model, cfg)
        scheduler = scheduler_for(optimizer, cfg)
        model.eval()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = forward(features)
            signature = [x.detach().clone() for values in out for x in values]
            numerical_error = 0.
            if label == "eager":
                eager_output = signature
            else:
                numerical_error = max(float((a - b).abs().max()) for a, b in zip(signature, eager_output))
                for a, b in zip(signature, eager_output):
                    torch.testing.assert_close(a, b, rtol=0.02, atol=0.02)
            del out, signature
            model.train()
            hooks = [0]
            timed_losses = []
            for step in range(cfg["probe_warmup_steps"] + cfg["probe_timed_steps"]):
                if step == cfg["probe_warmup_steps"]:
                    torch.cuda.synchronize()
                    timing_start = time.monotonic()
                loss, norm = optimization_step(forward, model, features, optimizer, scheduler, step, cfg, hooks)
                timed_losses.append(loss)
                if (step + 1) % 50 == 0:
                    announce("performance_probe", path=label, steps=step + 1, loss=float(loss),
                             elapsed=time.monotonic() - start)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - timing_start
            total = time.monotonic() - start
            assert hooks[0] == 2 * (cfg["probe_warmup_steps"] + cfg["probe_timed_steps"])
            assert bool(torch.isfinite(torch.stack(timed_losses)).all())
            assert all(v.dtype == torch.float32 for state in optimizer.state.values()
                       for v in state.values() if isinstance(v, torch.Tensor))
            report[label] = dict(seconds_per_step=elapsed / cfg["probe_timed_steps"],
                                 total_seconds=total, overhead_seconds=max(0., total - (elapsed / cfg["probe_timed_steps"]) * 300),
                                 hooks=hooks[0], numerical_max_abs=numerical_error,
                                 peak_memory=torch.cuda.max_memory_allocated(), finite=True)
        except Exception as exc:
            if label == "eager":
                raise
            report[label] = dict(error=repr(exc), adopted=False)
            announce("performance_probe", path=label, fallback="eager", reason=repr(exc))
        finally:
            del optimizer, scheduler
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
    if "compiled" in report and "seconds_per_step" in report["compiled"]:
        # Earliest scheduled patience stop: step 10150 for this 145-step epoch.
        # Use the guaranteed minimum observation horizon, not all 40k steps.
        checks_to_start = math.ceil(cfg["early_stopping_start_step"] / (cfg["check_every_epochs"] * (2322 // 16)))
        conservative_steps = (checks_to_start + cfg["patience"]) * cfg["check_every_epochs"] * (2322 // 16)
        if remaining_steps is not None:
            conservative_steps = min(conservative_steps, remaining_steps)
        saved = (report["eager"]["seconds_per_step"] - report["compiled"]["seconds_per_step"]) * conservative_steps
        overhead = report["compiled"]["overhead_seconds"]
        adopted = saved > overhead and saved > 0
        report["compiled"].update(adopted=adopted, conservative_horizon=conservative_steps,
                                  expected_saving_seconds=saved, compile_overhead_seconds=overhead)
        if adopted:
            selected = candidates["compiled"]
    model.load_state_dict(initial)
    model.train()
    restore_rng(initial_rng)
    return selected, report


def resume_validation_probe(model, cache, cfg, checkpoint, source_run, announce):
    """Preserve the checkpoint's approved kernel path and validate restored updates.

    Re-selecting eager vs compiled at trained weights changes BF16 rounding and
    dropout RNG semantics. Resume the parent's mode, validating 300 actual next
    optimizer updates on inner-train OK only, then discard every probe update.
    """
    import ast
    import hashlib
    import json
    import tarfile
    with tarfile.open(ROOT / "stage1_setup.tar.gz", "r:gz") as tar:
        original = tar.extractfile("scripts/stage1_model.py").read()
    assert hashlib.sha256(original).hexdigest() == checkpoint["manifest"]["hashes"]["scripts/stage1_model.py"]
    before = {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(original).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    after = {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(Path(__file__).read_text()).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    unchanged = ("Decoder", "make_model", "encode", "loose_loss", "optimizer_for", "scheduler_for",
                 "optimization_step", "configure_precision", "loader", "Images", "Indices", "worker_seed")
    assert all(before[name] == after[name] for name in unchanged), "Training implementation differs from checkpoint"
    assert checkpoint["manifest"]["torch"] == torch.__version__
    assert checkpoint["manifest"]["cuda"] == torch.version.cuda
    assert checkpoint["manifest"]["gpu"] == torch.cuda.get_device_properties(0).name
    parent_probe = json.loads((source_run / "performance_probe.json").read_text())
    compiled = parent_probe.get("compiled", {}).get("adopted", False)
    forward = torch.compile(model, **cfg["compile"]) if compiled else model
    optimizer = optimizer_for(model, cfg)
    scheduler = scheduler_for(optimizer, cfg)
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    model.load_state_dict(checkpoint["model"])
    model.train()
    restore_rng(checkpoint["rng"])
    generator = torch.Generator()
    dl = loader(Indices(len(cache)), cfg, train=True, generator=generator)
    hooks = [0]
    steps = 0
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    try:
        for epoch in range(checkpoint["completed_epoch"], checkpoint["completed_epoch"] + 3):
            generator.manual_seed(cfg["seed"] + epoch)
            for ids in dl:
                if steps == cfg["probe_warmup_steps"]:
                    torch.cuda.synchronize()
                    timing_start = time.monotonic()
                features = cache[ids.to(cache.device)].cuda(non_blocking=True)
                loss, norm = optimization_step(forward, model, features, optimizer, scheduler,
                                               checkpoint["step"] + steps, cfg, hooks)
                steps += 1
                if steps % 50 == 0:
                    assert bool(torch.isfinite(loss))
                    announce("resume_validation_probe", path="compiled" if compiled else "eager",
                             probe_steps=steps, source_step=checkpoint["step"], loss=float(loss),
                             grad_norm=float(norm), seconds=time.monotonic() - start)
                if steps == cfg["probe_warmup_steps"] + cfg["probe_timed_steps"]:
                    break
            if steps == cfg["probe_warmup_steps"] + cfg["probe_timed_steps"]:
                break
        torch.cuda.synchronize()
        assert steps == 300 and hooks[0] == 600
        report = dict(parent_probe=parent_probe, checkpoint_execution_mode_preserved=True,
                      unchanged_training_source_ast=list(unchanged),
                      compiled=dict(adopted=compiled, seconds_per_step=(time.monotonic() - timing_start) / 200,
                                    peak_memory=torch.cuda.max_memory_allocated(), hooks=hooks[0],
                                    finite=True, restored_optimizer_validation_steps=steps),
                      probe_updates_discarded=True)
    finally:
        del dl, optimizer, scheduler
        model.zero_grad(set_to_none=True)
        model.load_state_dict(checkpoint["model"])
        restore_rng(checkpoint["rng"])
        torch.cuda.empty_cache()
    return forward, report
