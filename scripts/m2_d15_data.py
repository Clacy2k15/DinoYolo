# 為 D15 建立均衡樣本順序，並同步增強 RGB、框、遮罩與熱圖。
"""Balanced D15 draws and synchronized box, mask, RGB and heatmap augmentation."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

import m2_d11_run as common
from m2_d5_yolo import geometry
from m2_d15_signals import SIZE, cache, letterbox, resize_mask, tensor_image, truth
from m2_d15_stage import HOT


SEED = 1
MICRO_BATCH = 2
EFFECTIVE_BATCH = 16
EPOCHS = 60
UPDATES = 61
DRAWS = EFFECTIVE_BATCH * UPDATES
ROTATE = frozenset(('carpet', 'grid', 'hazelnut', 'leather', 'metal_nut', 'screw', 'tile', 'wood'))
FLIP = frozenset(('bottle', 'capsule', 'pill', 'toothbrush', 'zipper'))
ALIGNED = FLIP | {'cable', 'transistor'}


def rgb_cache(development):
    root = HOT / 'development_rgb1024'
    root.mkdir(parents=True, exist_ok=True)
    pixels_path = root / 'rgb.npy'
    dims_path = root / 'shapes.json'
    if dims_path.is_file():
        dimensions = common.read(dims_path)
        tiles = np.load(pixels_path, mmap_mode='r')
        assert len(dimensions) == len(tiles) == len(development)
        return tiles, dimensions
    tiles = np.lib.format.open_memmap(pixels_path, mode='w+', dtype=np.uint8,
                                     shape=(len(development), SIZE, SIZE, 3))
    dimensions = []

    def load(row):
        original = cache.load_rgb(row)
        return letterbox(original)[0], original.shape[:2]

    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(development), 16):
            for index, (padded, shape) in enumerate(pool.map(load, development[start:start+16]), start):
                tiles[index] = padded
                dimensions.append(list(shape))
    tiles.flush()
    common.save(dims_path, dimensions)
    return tiles, dimensions


# 整理訓練抽樣時的排列，讓批次組成可重現。
def sample_order(gate, rows, fold, epoch):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, fold, epoch]))
    ng = [i for i, r in enumerate(rows) if r['status'] == 'NG']
    ok = [i for i, r in enumerate(rows) if r['status'] == 'OK']
    ordered = sorted(ok, key=lambda i: (-gate[i], rows[i]['image_id']))
    cut = int(np.ceil(len(ok)*.2))
    count = DRAWS - 2*len(ng)
    hard = rng.choice(ordered[:cut], count//2, replace=False)
    random = rng.choice(ordered[cut:], count - len(hard), replace=False)
    entries = [(i, False) for i in ng] + [(i, True) for i in ng]
    entries += [(int(i), False) for i in np.concatenate((hard, random))]
    assert len(entries) == DRAWS
    return [entries[i] for i in rng.permutation(len(entries))]


def roi_bbox(row, shape):
    instances, originals = truth(row, shape)
    labels = [int(item['class_id']) for item in instances]
    areas = [item['area_pixels']/(shape[0]*shape[1]) for item in instances]
    return labels, areas, [resize_mask(mask) for mask in originals]


class Views:
    def __init__(self, development, store, rgb):
        self.rows, self.gate, self.product = (store[key] for key in ('rows', 'gate', 'product'))
        self.b, self.pc = store['b'], store['pc']
        lookup = {row['image_id']: i for i, row in enumerate(development)}
        self.lookup = [lookup[row['image_id']] for row in self.rows]
        self.tiles, self.shapes = rgb
        self.labels, self.areas, self.masks = [], [], []
        for i, row in enumerate(self.rows):
            labels, areas, masks = roi_bbox(row, self.shape(i))
            self.labels.append(labels)
            self.areas.append(areas)
            # Packed binary masks keep the worker processes below one gigabyte of shared targets.
            self.masks.append([np.packbits(mask) for mask in masks])

    def shape(self, index):
        return self.shapes[self.lookup[index]]

    def image(self, index, channels):
        shape = self.shape(index)
        nh, nw, top, left, _ = geometry(*shape, SIZE)
        heat = np.zeros((channels-3, SIZE, SIZE), dtype=np.float32)
        raw = (self.b[index], self.pc[index])
        for i in range(channels-3):
            heat[i, top:top+nh, left:left+nw] = cv2.resize(raw[i].astype(np.float32), (nw, nh),
                                                         interpolation=cv2.INTER_LINEAR)
        return np.array(self.tiles[self.lookup[index]], copy=True), heat

    def masks_for(self, index):
        return [np.unpackbits(mask).reshape(SIZE, SIZE) for mask in self.masks[index]]


def patch_position(rng, category, shape, rectangle):
    x, y, w, h = rectangle
    nh, nw, top, left, _ = geometry(*shape, SIZE)
    max_x, max_y = max(left, left+nw-w), max(top, top+nh-h)
    if category in ALIGNED:
        shift_x, shift_y = rng.uniform(-.05, .05, 2) * (nw, nh)
        return int(np.clip(round(x + shift_x), left, max_x)), int(np.clip(round(y + shift_y), top, max_y))
    return int(rng.integers(left, max_x+1)), int(rng.integers(top, max_y+1))


# 貼上瑕疵區域時同時更新影像與標註，維持幾何對齊。
def paste(rng, recipient, shape, category, donor):
    rgb, heat, masks, classes = recipient
    source_rgb, source_heat, source_mask, label = donor
    x, y, w, h = cv2.boundingRect(source_mask)
    # Keep the copied instance intact when its source aspect ratio differs from the recipient.
    nh, nw, _, _, _ = geometry(*shape, SIZE)
    if h > nh or w > nw:
        return False
    tx, ty = patch_position(rng, category, shape, (x, y, w, h))
    source = (slice(y, y+h), slice(x, x+w))
    target = (slice(ty, ty+h), slice(tx, tx+w))
    mask = source_mask[source]
    if any(np.any(old[target] & mask) for old in masks):
        return False
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0)[..., None]
    rgb[target] = np.rint(rgb[target]*(1-alpha) + source_rgb[source]*alpha).astype(np.uint8)
    dest = (slice(None), *target)
    source_heat = source_heat[(slice(None), *source)]
    np.maximum(heat[dest], source_heat, out=heat[dest], where=mask[None].astype(bool))
    full = np.zeros((SIZE, SIZE), dtype=np.uint8)
    full[target] = mask
    masks.append(full)
    classes.append(label)
    return True


# 把同一個空間變換用於影像和位置相關的標註。
def spatial(rng, category, rgb, heat, masks):
    # Transform every spatial target with the same pixel coordinates.
    scale = float(rng.uniform(.85, 1.15))
    shift = rng.uniform(-.08, .08, 2) * SIZE
    matrix = cv2.getRotationMatrix2D(((SIZE-1)/2, (SIZE-1)/2), 0, scale)
    matrix[:, 2] += shift
    transform = lambda x, border, mode: cv2.warpAffine(x, matrix, (SIZE, SIZE), flags=mode, borderValue=border)
    moved = [transform(mask, 0, cv2.INTER_NEAREST) for mask in masks]
    if all(mask.any() for mask in moved):
        rgb = transform(rgb, (114, 114, 114), cv2.INTER_LINEAR)
        heat = np.stack([transform(h, 0, cv2.INTER_LINEAR) for h in heat])
        masks = moved
    xflip = category in ROTATE|FLIP and rng.random() < .5
    yflip = category in ROTATE and rng.random() < .5
    turns = int(rng.integers(4)) if category in ROTATE else 0

    def orientation(value):
        if xflip:
            value = value[:, ::-1]
        if yflip:
            value = value[::-1]
        return np.rot90(value, turns)

    return np.ascontiguousarray(orientation(rgb)), np.stack([orientation(x) for x in heat]), [orientation(x) for x in masks]


def appearance(rng, rgb, heat):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-.015, .015)*180.) % 180.
    hsv[..., 1:] *= rng.uniform(.85, 1.15, 2)
    hsv[..., 2] = (hsv[..., 2] - 127.5) * rng.uniform(.95, 1.05) + 127.5
    rgb = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
    dropout, order = rng.random(2)
    if dropout < .25:
        heat.fill(0)
    elif len(heat) == 2 and dropout < .40:
        heat[int(order >= .5)].fill(0)
    heat *= rng.uniform(.7, 1.3, 2)[:len(heat), None, None].astype(np.float32)
    return rgb, heat


class TrainData(Dataset):
    def __init__(self, views, train, fold, epoch, channels, products, start_update):
        self.views, self.fold, self.epoch, self.channels, self.products = views, fold, epoch, channels, products
        self.offset = start_update*EFFECTIVE_BATCH
        self.draws = sample_order(views.gate, train, fold, epoch)
        self.targets, self.pool = defaultdict(list), defaultdict(list)
        frequency = Counter(k for labs in views.labels[:len(train)] for k in labs)
        for i, row in enumerate(train):
            name = row['category']
            self.targets[name].append(i)
            for j, label in enumerate(views.labels[i]):
                self.pool[name].append((i, j, label))
        self.weights = {}
        for p, pool in self.pool.items():
            self.weights[p] = np.asarray([(2 if views.areas[i][j] <= .01 else 1)/frequency[cls]
                                           for i, j, cls in pool])

    def __len__(self):
        return len(self.draws)-self.offset

    def copy_paste(self, rng, anchor, product):
        views = self.views
        pool, weights = self.pool[product], self.weights[product]
        # Every second draw includes the anchor NG image as a donor.
        own = np.flatnonzero([i == anchor for i, _, _ in pool])
        primary = int(rng.choice(own, p=weights[own]/weights[own].sum()))
        secondary = int(rng.choice(len(pool), p=weights/weights.sum())) if rng.random() < .5 else None
        targets = list(rng.permutation(self.targets[product]))
        for target in targets:
            rgb, heat = views.image(target, self.channels)
            masks, classes = views.masks_for(target), list(views.labels[target])
            recipient = (rgb, heat, masks, classes)
            for attempt in (primary, secondary):
                if attempt is None:
                    break
                i, j, cls = pool[attempt]
                source_rgb, source_heat = views.image(i, self.channels)
                original = views.masks_for(i)[j]
                if not paste(rng, recipient, views.shape(target), product, (source_rgb, source_heat, original, cls)) and attempt == primary:
                    break
            if len(masks) > len(views.labels[target]):
                return recipient
        raise RuntimeError(f'No aligned Copy-Paste target for {views.rows[anchor]["image_id"]}')

    def __getitem__(self, index):
        draw = index+self.offset
        i, augmented = self.draws[draw]
        views = self.views
        name = views.rows[i]['category']
        rng = np.random.default_rng(np.random.SeedSequence([SEED, self.fold, self.epoch, draw]))
        if augmented:
            rgb, heat, masks, classes = self.copy_paste(rng, i, name)
        else:
            rgb, heat = views.image(i, self.channels)
            masks, classes = views.masks_for(i), views.labels[i]
        rgb, heat, masks = spatial(rng, name, rgb, heat, masks)
        rgb, heat = appearance(rng, rgb, heat)
        semantic = np.zeros((SIZE//2, SIZE//2), dtype=np.int64)
        downsampled, boxes = [], []
        for mask, label in zip(masks, classes):
            x, y, w, h = cv2.boundingRect(mask)
            boxes.append(((x+w/2)/SIZE, (y+h/2)/SIZE, w/SIZE, h/SIZE))
            reduced = mask.reshape(SIZE//2, 2, SIZE//2, 2).max(axis=(1, 3))
            downsampled.append(reduced)
            semantic[reduced > 0] = label
        masks512 = np.asarray(downsampled, dtype=np.uint8).reshape(-1, SIZE//2, SIZE//2)
        return dict(img=tensor_image(rgb, heat), sem_masks=torch.from_numpy(semantic), masks=torch.from_numpy(masks512),
                    cls=torch.tensor(classes, dtype=torch.float32).reshape(-1, 1),
                    bboxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), batch_idx=[],
                    index=i, image_id=views.rows[i]['image_id'], original_shape=views.shape(i),
                    training_product_id=self.products[name], product_id=self.products[name])
