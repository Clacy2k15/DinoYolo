# 依產品建立局部特徵庫，並支援位置感知的 PatchCore 查詢。
"""Per-product local and position-aware banks with image-level exclusion."""

import math

import torch
from torch.nn import functional as F


def parts(features, resolution):
    if resolution == 448:
        cls = features[:, -1, 0]
        patch = (features[:, 3, 5:].float() + features[:, 7, 5:].float()) * .5
        return cls, patch, None
    n = (resolution // 16) ** 2
    return features[:, 0], features[:, 1:1+n], features[:, 1+n:]


# 以貪婪選樣保留有代表性的局部特徵，控制特徵庫大小。
def greedy_coreset(patches, owners, size):
    if len(patches) <= size:
        return patches, owners
    chosen = torch.empty(size, dtype=torch.long, device=patches.device)
    centroid = F.normalize(patches.float().mean(0), dim=0).to(patches.dtype)
    idx = (patches @ centroid).argmax().reshape(1)
    closest = torch.full((len(patches),), float('inf'), device=patches.device)
    for position in range(size):
        chosen[position:position+1] = idx
        anchor = patches.index_select(0, idx)
        distance = 1. - (patches @ anchor.T).squeeze(1).float()
        closest = torch.minimum(closest, distance)
        closest.scatter_(0, idx, -1.)
        idx = closest.argmax().reshape(1)
    return patches[chosen], owners[chosen]


@torch.inference_mode()
def build_bank(cache, train_ok, image_indexes, resolution, plan):
    size = plan['coreset_limit']
    count = plan['coreset_patches_per_image']
    rng = torch.Generator().manual_seed(plan['seed'] + resolution)
    selected = torch.randperm(len(train_ok), generator=rng)[:plan['spatial_exemplar_images']].tolist()
    members = [train_ok[i] for i in selected]
    candidates = []
    owners = []
    for start in range(0, len(train_ok), 16):
        batch = train_ok[start:start + 16]
        _, _, vectors = parts(cache.batch(torch, batch), resolution)
        take = torch.stack([torch.randperm(vectors.size(1), generator=rng)[:count] for _ in batch]).cuda()
        patches = vectors.gather(1, take[..., None].expand(-1, -1, vectors.size(2)))
        candidates.append(patches.reshape(-1, patches.size(-1)).to(torch.float16))
        owners.extend([image_indexes[row['image_id']] for row in batch for _ in range(count)])
    bank, index = greedy_coreset(torch.cat(candidates), torch.tensor(owners, device='cuda'), size)
    spatial_data = []
    for start in range(0, len(members), 8):
        _, _, vectors = parts(cache.batch(torch, members[start:start+8]), resolution)
        spatial_data.append(vectors.to(torch.float16).cpu())
    spatial = torch.cat(spatial_data)
    ids = [image_indexes[row['image_id']] for row in members]
    return dict(local=bank.cpu(), local_ids=index.cpu(), spatial=spatial, spatial_ids=ids,
                training_ok_ids=[row['image_id'] for row in train_ok], resolution=resolution)


# 搜尋近鄰時可排除查詢影像本身，避免同一張影像成為自己的參照。
class Bank:
    def __init__(self, state, neighbors):
        self.local = state['local'].cuda().T.contiguous()
        self.local_ids = state['local_ids'].cuda()
        self.neighbors = neighbors
        source = state['spatial'].cuda()
        count, patches, dimensions = source.shape
        side = state['resolution'] // 16
        unfold = F.unfold(source.transpose(1, 2).reshape(count, dimensions, side, side), 3, padding=1)
        self.spatial = unfold.reshape(count, dimensions, 9, patches).permute(3, 1, 0, 2).reshape(
            patches, dimensions, count * 9).contiguous()
        self.spatial_ids = torch.tensor(state['spatial_ids'], device='cuda').repeat_interleave(9)
        valid = F.unfold(torch.ones(1, 1, side, side, device='cuda'), 3, padding=1)[0].T.bool()
        self.valid = valid.repeat(1, count)

    def __call__(self, patches, excluded=None):
        patches = F.normalize(patches.float(), dim=-1).to(torch.float16)
        sim = patches @ self.local
        if excluded is not None:
            sim.masked_fill_(excluded[:, None, None].eq(self.local_ids[None, None, :]), float('-inf'))
        closest = (1. - sim.topk(self.neighbors, dim=-1).values.float()).clamp_min_(0)
        nearest = closest[..., 0]
        weight = 1. - closest.softmax(dim=-1)[..., 0]
        local = nearest * weight
        position = torch.bmm(patches.transpose(0, 1).contiguous(), self.spatial)
        position.masked_fill_(~self.valid[:, None, :], float('-inf'))
        if excluded is not None:
            position.masked_fill_(excluded[None, :, None].eq(self.spatial_ids[None, None, :]), float('-inf'))
        best = (1. - position.amax(-1).T.float()).clamp_min_(0)
        return local, best


# 將局部異常圖轉成供影像級判決使用的統計量。
def heat_stats(heat, fractions):
    ordered = heat.sort(dim=-1, descending=True).values
    return torch.stack((ordered[:, 0], *(
        ordered[:, :max(1, math.ceil(ordered.size(1) * rate))].mean(-1) for rate in fractions
    )), dim=1)


def patch_scores(local, spatial):
    return torch.cat((heat_stats(local, (.001, .005, .01)),
                      heat_stats(spatial, (.005, .01))), dim=-1)
