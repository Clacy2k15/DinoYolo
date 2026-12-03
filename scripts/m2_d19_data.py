# 重播 D5 資料流與影像幾何，把瑕疵標成 D19 的單一前景類別。
"""Replay the D5 stream, geometry and flip with class 0 targets."""

import hashlib

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from m2_d5_sampling import Stream
from m2_d5_yolo import geometry
from m2_d11_run import read


def source_image(rgb_root, data_root, row, *, image_reader=None):
    path = rgb_root / row['image_path']
    image = cv2.imread(str(path), cv2.IMREAD_COLOR) if image_reader is None else image_reader(row)
    assert image is not None, path
    samples = []
    if row['status'] == 'NG':
        annotation = read(data_root / row['annotation_path'])
        assert image.shape[:2] == (annotation['height'], annotation['width'])
        for item in annotation['instances']:
            pixels = cv2.imread(str(data_root / item['mask_path']), cv2.IMREAD_GRAYSCALE)
            assert pixels is not None and pixels.shape == image.shape[:2]
            mask = (pixels > 0).astype(np.uint8)
            assert int(mask.sum()) == item['area_pixels']
            samples.append((item, mask))
    return image, samples


# 將單張影像、框與遮罩整理成分割模型讀取的張量。
def tensor_sample(image, heat, size, flip=False):
    height, width = image.shape[:2]
    nh, nw, top, left, _ = geometry(height, width, size)
    rgb = np.full((size, size, 3), 114, dtype=np.uint8)
    rgb[top:top + nh, left:left + nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)[..., ::-1]
    rgb = rgb.transpose(2, 0, 1).astype(np.float32) / 255.
    amap = np.zeros((size, size), dtype=np.float32)
    amap[top:top + nh, left:left + nw] = cv2.resize(heat, (nw, nh), interpolation=cv2.INTER_LINEAR)
    tensor = np.concatenate((rgb, amap[None]))
    return torch.from_numpy(tensor[..., ::-1].copy() if flip else tensor)


class SegData(Dataset):
    def __init__(self, draws, source, settings, epoch, *, products=None, multiclass=False):
        self.draws, self.source, self.settings, self.epoch = draws, source, settings, epoch
        self.products, self.multiclass = products, multiclass

    def __len__(self):
        return len(self.draws)

    def __getitem__(self, index):
        row = self.draws[index]
        image, heat, samples, product = self.source(row)
        size = self.settings['size']
        seed = self.settings['yolo_seed']
        signature = hashlib.sha256(f'{seed}:{self.epoch}:{row["image_id"]}'.encode()).digest()
        flip = int.from_bytes(signature[:8], 'little') < 2**63
        height, width = image.shape[:2]
        nh, nw, top, left, _ = geometry(height, width, size)
        masks, boxes, classes = [], [], []
        semantic = np.zeros((size // 2, size // 2), dtype=np.int64 if self.multiclass else np.uint8)
        for item, original in samples:
            transformed = np.zeros((size, size), dtype=np.uint8)
            transformed[top:top + nh, left:left + nw] = cv2.resize(original, (nw, nh), interpolation=cv2.INTER_NEAREST)
            if flip:
                transformed = transformed[:, ::-1].copy()
            mask = cv2.resize(transformed, (size // 2, size // 2), interpolation=cv2.INTER_NEAREST)
            assert mask.any(), (row['image_id'], item['instance_id'])
            x, y, w, h = item['bbox_xywh']
            x0, x1 = left + x * nw / width, left + (x + w) * nw / width
            y0, y1 = top + y * nh / height, top + (y + h) * nh / height
            if flip:
                x0, x1 = size - x1, size - x0
            boxes.append(((x0 + x1) / (2 * size), (y0 + y1) / (2 * size),
                          (x1 - x0) / size, (y1 - y0) / size))
            masks.append(mask)
            class_id = item['class_id'] if self.multiclass else 0
            classes.append(class_id)
            if self.multiclass:
                semantic[mask > 0] = class_id
        return dict(img=tensor_sample(image, heat, size, flip),
                    masks=torch.from_numpy(np.asarray(masks, dtype=np.uint8).reshape(-1, size // 2, size // 2)),
                    sem_masks=torch.from_numpy(semantic),
                    cls=torch.tensor(classes, dtype=torch.float32).reshape(-1, 1),
                    bboxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                    index=index, image_id=row['image_id'], original_shape=(height, width),
                    product_id=product, training_product_id=product if self.products is None else self.products[row['category']])


# 記錄抽樣次序，供續跑重建既定資料流。
def order_manifest(rows, settings):
    effective = settings['effective_batch']
    assert effective == 16
    sizes = [min(effective, len(rows) - index) for index in range(0, len(rows), effective)]
    stream = Stream(rows, seed=settings['sampling_seed'])
    from copy import deepcopy

    epochs = []
    for epoch in range(settings['epochs']):
        start = deepcopy(stream.state)
        groups = [stream.group(epoch, index, size) for index, size in enumerate(sizes)]
        epochs.append(dict(start=start, groups=groups, end=deepcopy(stream.state)))
    return dict(sizes=sizes, epochs=epochs)


# 從已保存的進度重新建立當前抽樣位置。
def sampler_at(rows, settings, manifest, epoch, cursor):
    if epoch == settings['epochs']:
        assert cursor == 0
        return manifest['epochs'][-1]['end']
    record = manifest['epochs'][epoch]
    stream = Stream(rows, record['start'], seed=settings['sampling_seed'])
    assert 0 <= cursor <= len(record['groups'])
    for index in range(cursor):
        assert stream.group(epoch, index, manifest['sizes'][index]) == record['groups'][index]
    return stream.state
