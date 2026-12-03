# D13 的產品辨識與依產品分配的影像級分類頭。
"""D13 product routing and product-conditioned image classifiers."""

from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

import m2_d11_run as common
from m2_d12_run import checked_model, finish_model, load_state, save_state
from stage1_model import restore_rng, rng_state, seed_all


# 從影像的局部特徵取出供分類頭使用的彙整表示。
class GuidedPool(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.local = nn.Sequential(nn.LayerNorm(768), nn.Dropout(dropout), nn.Linear(768, 48), nn.GELU())
        self.whole = nn.Sequential(nn.LayerNorm(768), nn.Dropout(dropout), nn.Linear(768, 48))
        self.rank = nn.Linear(48, 1)

    def forward(self, cls, patch, heat):
        z = self.local(patch.float())
        top = self.rank(z).squeeze(-1).topk(8, dim=-1).values
        heat = heat.float()
        heat = (heat - heat.mean(-1, keepdim=True)) / (heat.std(-1, keepdim=True) + 1e-5)
        guided = torch.bmm(heat.softmax(-1)[:, None, :], z.float()).squeeze(1)
        return torch.cat((self.whole(cls.float()), top, guided), dim=1)


# 依產品資訊產生對應的異常分類分數。
class ProductHead(nn.Module):
    def __init__(self, routes, config):
        super().__init__()
        self.pool = nn.ModuleList(GuidedPool(config['head_feature_dropout']) for _ in routes)
        self.products = nn.Embedding(config['classes'], 32)
        self.project = nn.Linear(104 * len(routes), 96)
        self.film = nn.Linear(32, 192)
        self.residual = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 96), nn.GELU(), nn.Linear(96, 96))
        self.logit = nn.Linear(96, 1)

    def forward(self, product, *channels):
        x = self.project(torch.cat([pool(*group) for pool, group in zip(self.pool, channels)], dim=1))
        scale, shift = self.film(self.products(product)).chunk(2, dim=1)
        x = x * (1 + .10 * torch.tanh(scale)) + shift
        return self.logit(x + self.residual(x)).squeeze(1)


# 讀取已完成且可重用的分類頭訓練成果。
def load_finished(model, folder, expected):
    receipt = checked_model(folder)
    if not receipt or receipt['context'] != expected:
        raise RuntimeError(f'Invalid D13 finished head at {folder}')
    package = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True)
    assert package['context'] == expected and package['updates'] == receipt['updates']
    model.load_state_dict(package['model'])
    return receipt


def train(model, folder, sample_count, batch, target, context, config, report, classify_product=False):
    """Save the epoch, RNG and within-epoch batch cursor, including on a safe stop."""
    epochs = config['p1_epochs' if classify_product else 'head_epochs']
    size, seed = config['head_batch'], config['seed']
    steps = math.ceil(sample_count / size)
    done = checked_model(folder)
    if done:
        load_finished(model, folder, context)
        return done
    shadow = deepcopy(model).requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['head_lr'],
                                  weight_decay=config['head_weight_decay'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    saved, previous = load_state(torch, folder, context, ('model', 'optimizer', 'scheduler', 'ema', 'rng', 'sampler'))
    epoch, cursor, updates = 0, 0, 0
    if saved:
        epoch, cursor = saved['sampler']['epoch'], saved['sampler']['cursor']
        updates = saved['updates']
        assert updates == epoch * steps + cursor
        model.load_state_dict(saved['model'])
        shadow.load_state_dict(saved['ema'])
        optimizer.load_state_dict(saved['optimizer'])
        schedule.load_state_dict(saved['scheduler'])
        restore_rng(saved['rng'])
    else:
        seed_all(seed)
    target = target.cuda()
    if not classify_product:
        positives = target.sum()
        ratio = (len(target) - positives) / positives
    for e in range(epoch, epochs):
        order = torch.randperm(sample_count, generator=torch.Generator().manual_seed(seed + e))
        model.train()
        for index in range(cursor if e == epoch else 0, steps):
            subset = order[index * size:(index + 1) * size]
            expected = target[subset.cuda()]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                predictions = model(*batch(subset))
            if classify_product:
                loss = F.cross_entropy(predictions.float(), expected)
            else:
                smoothed = expected * (1 - config['head_label_smoothing']) + .5 * config['head_label_smoothing']
                weighting = torch.where(expected > .5, ratio, 1.)
                loss = F.binary_cross_entropy_with_logits(predictions.float(), smoothed, weight=weighting)
            if not bool(torch.isfinite(loss)):
                raise ValueError(f'Non-finite D13 head loss at {folder}/{e + 1}')
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(shadow.parameters()), list(model.parameters()), 1 - config['head_ema'])
            updates += 1
            if common.STOP:
                break
        if index + 1 == steps:
            schedule.step()
            sampler = dict(epoch=e + 1, cursor=0)
        else:
            sampler = dict(epoch=e, cursor=index + 1)
        data = dict(context=context, model=model.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=schedule.state_dict(), ema=shadow.state_dict(), rng=rng_state(),
                    sampler=sampler, updates=updates)
        previous = save_state(torch, folder, data, previous)
        report(epoch=e + 1, updates=updates, checkpoint=previous['sha256'])
        if common.STOP:
            raise InterruptedError()
    model.load_state_dict(shadow.state_dict())
    return finish_model(torch, folder, context, updates, model)
