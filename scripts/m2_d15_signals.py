# D15 的凍結影像閘門、產品路由熱圖和可續作的本機快取。
"""Frozen D15 gate, routed heatmaps, and resumable local inner caches."""

import copy
import pickle

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn

import m2_d11_run as common
from m2_d12_run import copy_checked, digest
import m2_d13_cache as cache
from m2_d13_heads import load_finished
from m2_d13_patchcore import Bank, parts
from m2_d13_policy import score
from m2_d15_stage import HOT, OUT, PROOF
import stage1_model as stage1


SIZE = 1024
BLOCK = 32
G1 = 'G1_A_d12head'
META = dict(independent_test_read=False)


# 以固定比例縮放及填補影像，保存能轉回原圖的座標資訊。
def letterbox(rgb, maps=()):
    from m2_d5_yolo import geometry

    nh, nw, top, left, _ = geometry(*rgb.shape[:2], SIZE)
    output = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
    output[top:top+nh, left:left+nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    heat = np.zeros((len(maps), SIZE, SIZE), dtype=np.float32)
    for i, value in enumerate(maps):
        heat[i, top:top+nh, left:left+nw] = cv2.resize(value.astype(np.float32, copy=False), (nw, nh),
                                                     interpolation=cv2.INTER_LINEAR)
    return output, heat


def tensor_image(rgb, heat):
    value = np.concatenate((rgb.transpose(2, 0, 1).astype(np.float32)/255., heat))
    return torch.from_numpy(value)


def truth(row, shape):
    if row['status'] == 'OK':
        return [], np.zeros((0, *shape), dtype=bool)
    ann = common.read(cache.DATA / row['annotation_path'])
    assert tuple(shape) == (ann['height'], ann['width'])
    items = ann['instances']
    masks = []
    for item in items:
        image = cv2.imread(str(cache.DATA / item['mask_path']), cv2.IMREAD_GRAYSCALE)
        assert image is not None and int((image > 0).sum()) == item['area_pixels']
        masks.append(image > 0)
    return items, np.stack(masks)


def resize_mask(mask):
    from m2_d5_yolo import geometry

    height, width = mask.shape
    nh, nw, top, left, _ = geometry(height, width, SIZE)
    canvas = np.zeros((SIZE, SIZE), dtype=np.uint8)
    canvas[top:top+nh, left:left+nw] = cv2.resize(mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
    return canvas


# 重用全圖特徵產生產品預測與後續候選使用的異常圖。
class Routing:
    def __init__(self, fold, config, source, encoder, decoder, development, tables):
        self.fold, self.cfg, self.encoder = fold, config, encoder
        self.products = source['products']
        self.names = {index: name for name, index in self.products.items()}
        self.indices = {row['image_id']: i for i, row in enumerate(development)}
        self.threshold = source['models'][str(fold)]['gate_threshold']
        target = HOT / f'weights/F{fold}'
        self.A, self.B = decoder, copy.deepcopy(decoder)
        for model, name in ((self.A, 'A'), (self.B, 'B')):
            saved = torch.load(target / f'{name}.pt', map_location='cpu', weights_only=False)
            expected = 14500 if name == 'A' else {2: 13050, 3: 14500}[fold]
            assert saved.get('step', saved.get('updates')) == expected
            model.load_state_dict(saved['model'])
            model.eval().requires_grad_(False)
        self.head = common.head_model(torch).cuda().eval().requires_grad_(False)
        self.head.load_state_dict(torch.load(target/'D12_head.pt', map_location='cpu', weights_only=True))
        self.pil = stage1.Images(cache.DATA, [], config).transform
        frozen = HOT / f'd13/F{fold}'
        with (frozen / 'fusion.pkl').open('rb') as stream:
            self.fusion = pickle.load(stream)[G1]
        self.p1 = nn.Linear(768, len(self.names)).cuda().eval().requires_grad_(False)
        identity = dict(fold=fold, run_id='151b97c621bb2fb0080f238245b5c31219451fb07abff1758f43c47c0b937a03',
                        work='p1_448', ids=digest(common.ids(tables['inner_train'])), **META)
        load_finished(self.p1, frozen / 'p1_448', identity)
        self.B_scale = source['models'][str(fold)]['B_norm']['scales']
        self.banks = {}
        for i, name in self.names.items():
            path = frozen / f'banks/672/{name}.pt'
            bank = torch.load(path, map_location='cpu', weights_only=True)
            own = [r['image_id'] for r in tables['inner_train'] if r['category'] == name and r['status'] == 'OK']
            assert bank['resolution'] == 672 and bank['training_ok_ids'] == own
            self.banks[i] = Bank(bank, 9)
        self.pc_scales = None

    @torch.inference_mode()
    def gate(self, rgb):
        value, features, _ = self.gate_with_heat(rgb)
        return value, features

    @torch.inference_mode()
    def gate_with_heat(self, rgb):
        features = stage1.encode(self.encoder, self.pil(Image.fromarray(rgb))[None].cuda(), self.cfg)
        anomaly = self.decoder_heat(self.A, features)
        heat = anomaly.ravel()
        top = float(np.partition(heat, -2008)[-2008:].mean(dtype=np.float32))
        head = float(self.head(*common.vectors(features)).item())
        value = float(score(self.fusion, np.asarray([[top, head]], dtype=np.float32), [0])[0])
        return value, features, anomaly

    @torch.inference_mode()
    def decoder_heat(self, model, features):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            en, de = model(features)
        return stage1.anomaly_maps(en, de, self.cfg)[0].cpu().numpy()

    @torch.inference_mode()
    def route(self, features):
        return int(self.p1(features[:, -1, 0].float()).argmax(dim=1).item())

    def b_map(self, features, product):
        value = np.maximum(self.decoder_heat(self.B, features), 0.)
        return value / (value + np.float32(self.B_scale[self.names[product]]))

    @torch.inference_mode()
    def pc_raw(self, rgb, product, owner=None):
        value = cache.encode(torch, self.encoder, cache.preprocess(torch, [rgb], 672, self.cfg), 672, self.cfg)
        excluded = None if owner is None else torch.tensor([owner], device='cuda')
        local, spatial = self.banks[product](parts(value, 672)[2], excluded)
        return torch.cat((local, spatial)).reshape(2, 42, 42).cpu().numpy()

    def pc_map(self, raw, product):
        scale = np.asarray(self.pc_scales[str(product)], dtype=np.float32)[:, None, None]
        return (raw / (raw + scale)).mean(axis=0, dtype=np.float32)


# 依影像資訊整理可供內折訓練與校準使用的快取列。
def staged_rows(routes, roles, source_sha, prepare_only=False):
    folder = HOT / f'F{routes.fold}/inner_maps'
    remote = OUT / f'F{routes.fold}/inner_maps'
    folder.mkdir(parents=True, exist_ok=True)
    rows = roles['inner_train'] + roles['inner_val']
    bfile = folder/'B.npy'
    ready = folder/'cache_ready.json'
    extra = folder/'gate_product_pc.npz'
    if ready.is_file():
        record = common.read(ready)
        assert record['identity']==source_sha and record['ids']==digest(common.ids(rows))
        assert common.sha(bfile)==record['B_sha256'] and common.sha(extra)==record['extra_sha256']
        routes.pc_scales = record['scales']
        with np.load(extra,allow_pickle=False) as packed:
            return dict(rows=rows,gate=packed['gate'].tolist(),product=packed['product'].tolist(),
                        b=np.load(bfile,mmap_mode='r'),pc=packed['pc'])
    scores, products, bblocks, pcblocks = [], [], [], []
    for offset in range(0, len(rows), BLOCK):
        if common.STOP:
            raise InterruptedError()
        selection = rows[offset:offset+BLOCK]
        name = f'{offset:05}.npz'
        source, target = remote/name, folder/name
        marker = source.with_suffix('.json')
        expected_ids = digest(common.ids(selection))
        if marker.is_file():
            meta = common.read(marker)
            assert (meta['source_lock_sha256'], meta['ids']) == (source_sha, expected_ids)
            copy_checked(source, target, meta['sha256'])
        else:
            g1, p1, b, pc = [], [], [], []
            for i, row in enumerate(selection, offset):
                rgb = cache.load_rgb(row)
                value, features = routes.gate(rgb)
                train = i < len(roles['inner_train'])
                product = routes.products[row['category']] if train else routes.route(features)
                owner = routes.indices[row['image_id']] if train and row['status'] == 'OK' else None
                g1.append(value)
                p1.append(product)
                b.append(routes.b_map(features, product))
                pc.append(routes.pc_raw(rgb, product, owner))
            common.atomic(target, lambda stream: np.savez(stream, b=np.asarray(b, dtype=np.float16),
                          pc=np.asarray(pc, dtype=np.float32), gate=g1, product=p1))
            signature = common.sha(target)
            copy_checked(target, source, signature)
            common.save(marker, dict(sha256=signature, source_lock_sha256=source_sha, ids=expected_ids,
                                    next_index=offset+len(selection), **META))
        with np.load(target, allow_pickle=False) as batch:
            scores.extend(batch['gate'].tolist())
            products.extend(batch['product'].tolist())
            pcblocks.append(batch['pc'])
        bblocks.append(target)
        if offset == 0 or (offset//BLOCK) % 4 == 0 or offset+len(selection) == len(rows):
            record = dict(fold=routes.fold,saved=offset+len(selection),total=len(rows),**META)
            if prepare_only:
                common.save(PROOF/'cache-progress.json',dict(stage='inner_heat_cache',**record))
                print(record,flush=True)
            else:
                common.status(OUT, 'inner_heat_cache', **record)
    raw = np.concatenate(pcblocks)
    scales = {}
    for category, product in routes.products.items():
        mask = np.array([i < len(roles['inner_train']) and r['category'] == category and r['status'] == 'OK'
                         for i, r in enumerate(rows)])
        q99 = np.quantile(raw[mask], .99, axis=(0, 2, 3))
        assert mask.sum() > 1 and np.all(q99 > 0)
        scales[str(product)] = q99.tolist()
    routes.pc_scales = scales
    common.save(remote.parent/'pc672_scales.json', dict(scales=scales, source_lock_sha256=source_sha, **META))
    pc = np.stack([routes.pc_map(value, p) for value, p in zip(raw, products)]).astype(np.float16)
    del raw, pcblocks
    b = np.lib.format.open_memmap(bfile, mode='w+', dtype=np.float16, shape=(len(rows), 448, 448))
    for offset, file in enumerate(bblocks):
        with np.load(file, allow_pickle=False) as shard:
            current = shard['b']
            b[offset*BLOCK:offset*BLOCK+len(current)] = current
    b.flush()
    common.atomic(extra,lambda stream:np.savez(stream,gate=np.asarray(scores),product=np.asarray(products),pc=pc))
    common.save(ready,dict(identity=source_sha,ids=digest(common.ids(rows)),B_sha256=common.sha(bfile),
                           extra_sha256=common.sha(extra),scales=scales,**META))
    return dict(rows=rows, gate=scores, product=products, b=b, pc=pc)
