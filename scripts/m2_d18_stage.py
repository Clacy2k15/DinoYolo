# 核對 D18 的凍結開發輸入，準備本機快取和訓練視圖。
"""Verify the frozen Development inputs and stage D18's local disk caches."""

from importlib.metadata import version
import os
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np

import m2_d11_run as common
from m2_d12_run import copy_checked, digest
import m2_d15_stage as prior
from m2_d15_signals import cache
from m2_d16_stage import verified


HOT = Path('/content/d18-cache')
OUT = cache.EXPERIMENTS / 'm2_d18_retrain'
PROOF = OUT / 'provenance'
META = dict(independent_test_read=False)
D16 = cache.EXPERIMENTS / 'm2_d16_ensemble'
D17 = cache.EXPERIMENTS / 'm2_d17_boost'


# 在啟動資料讀取前驗證權重、標註和來源清單。
def stage(settings, code, progress):
    from m2_d15_inventory import inventory
    from m2_d5_common import install_vendor_path
    inventory()
    prior.HOT = cache.HOT = HOT
    prior.OUT = OUT
    prior.META = dict(optimizer_updates=progress, **META)
    manifest = common.read(cache.ROOT / 'configs/m2_d18_sources.json')
    for name, sha in manifest['bundle_inputs'].items():
        assert common.sha(cache.ROOT / name) == sha, name
    paths = {14: prior.D14, 15: cache.EXPERIMENTS / 'm2_d15_yolo', 16: D16, 17: D17}
    receipts = {}
    for round_, path in paths.items():
        receipt = path / 'provenance/final_readback.json'
        assert common.sha(receipt) == manifest['receipts'][str(round_)], receipt
        receipts[round_] = common.read(receipt)
        assert receipts[round_]['independent_test_read'] is False
    source = common.read(verified(paths[15], receipts[15], 'provenance/input_lock.json'))
    anchor = common.read(verified(D16, receipts[16], 'provenance/source_lock.json'))
    assert anchor['d15_input_lock_sha256'] == receipts[15]['files']['provenance/input_lock.json']['sha256']
    release = common.read(verified(D16, receipts[16], 'outer_release.json'))
    assert release['source_sha256'] == receipts[16]['files']['provenance/source_lock.json']['sha256']
    base = common.read(cache.BASE)
    development = common.read_rows(cache.DATA / 'splits/development.csv')
    splits = common.splits(cache.DATA)
    common.status(OUT, 'staging_development', optimizer_updates=progress, **META)
    assert cache.stage_inputs(development, splits, base) == source['original']
    recovered = prior.RECOVERED / 'development-annotations-and-instance-masks.zip'
    label_meta = common.read(recovered.with_suffix('.json'))
    assert label_meta['development_ids'] == digest(common.ids(development))
    assert label_meta['sha256'] == source['labels']['sha256'] and label_meta['independent_test_read'] is False
    local = HOT / recovered.name
    copy_checked(recovered, local, label_meta['sha256'])
    with ZipFile(local) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names)) == source['labels']['files']
        assert set(names) == label_meta['files'].keys()
        for name in names:
            path = PurePosixPath(prior.safe(name))
            assert path.parts[:2] == cache.REL_DATA.parts and path.parts[2] in ('annotations', 'instance_masks')
        archive.extractall(cache.ROOT)

    snapshot = prior.Snapshot()
    try:
        for fold, tables in splits.items():
            tag = f'F{fold}'
            pinned = source['models'][str(fold)]
            selection = common.read(verified(prior.D14, receipts[14], f'{tag}/selection.json'))
            assert selection['routes']['C0_G1_ref']['threshold'] == pinned['gate_threshold']
            for leaf in ('fusion.pkl', 'p1_448/model.pt', 'p1_448/complete.json'):
                copy_checked(prior.D13 / tag / leaf, HOT / 'd13' / tag / leaf, pinned['d13_files'][leaf])
            weights = pinned['B']
            prior.stage_asset(snapshot, weights['checkpoint'], weights['checkpoint_sha256'], HOT / 'weights' / tag / 'B.pt')
            assert weights['checkpoint_sha256'] == pinned['B_norm']['checkpoint_sha256']
            for leaf in ('roi_v2.json', 'roi_v2.pkl', 'inner_selection.json'):
                verified(D16, receipts[16], f'{tag}/{leaf}', HOT / 'd16' / tag / leaf)
            inner_ids = digest(common.ids(tables['inner_train']))
            roi = common.read(HOT / 'd16' / tag / 'roi_v2.json')
            assert (roi['identity']['inner_train_ids'], roi['identity']['fold']) == (inner_ids, fold)
            assert release['folds'][str(fold)]['roi_sha256'] == common.sha(HOT / 'd16' / tag / 'roi_v2.json')
            assert common.sha(HOT / 'd16' / tag / 'roi_v2.pkl') == roi['sha256']
            assert release['folds'][str(fold)]['selection_sha256'] == common.sha(HOT / 'd16' / tag / 'inner_selection.json')
        assert prior.stage_legacy(snapshot) == source['legacy']
    finally:
        snapshot.close()
    install_vendor_path()
    packages = {name: version(name) for name in anchor['runtime_packages'] if name != 'ultralytics'}
    # The wheel is loaded by the frozen vendor import path, which can coexist with
    # the runtime's separately installed distribution metadata.
    import ultralytics
    import m2_d15_data
    import m2_d17_model

    packages['ultralytics'] = ultralytics.__version__
    assert packages == anchor['runtime_packages'], (packages, anchor['runtime_packages'])
    assert (cache.ROOT / '.vendor_m2_phase1') in Path(ultralytics.__file__).parents
    m2_d15_data.HOT = m2_d17_model.CACHE = HOT
    prior.lock(PROOF / 'source_lock.json', dict(code_sha256=code, receipts=manifest['receipts'],
               package_versions=packages, yolo_initial_sha256=source['legacy']['yolo_initial_weights_sha256'],
               settings=settings, **META))
    return base, development, splits, source, receipts, anchor


# 依指定切分建立訓練視圖，對齊影像和特徵來源。
def training_views(router, development, tables, rgb, fold, source_id):
    rows = tables['inner_train'] + tables['inner_val']
    directory = HOT / f'F{fold}'
    directory.mkdir(parents=True, exist_ok=True)
    meta, path = directory / 'signals.json', directory / 'b_float32.npy'
    identity = dict(source=source_id, ids=digest(common.ids(rows)), precision='float32')
    if not meta.is_file():
        temp = path.with_suffix('.tmp')
        scores, products = [], []
        for i, row in enumerate(rows):
            score, features = router.gate(cache.load_rgb(row))
            product = router.route(features)
            heat = router.b_map(features, product)
            assert heat.dtype == np.float32
            if i == 0:
                maps = np.lib.format.open_memmap(temp, mode='w+', dtype=np.float32, shape=(len(rows), *heat.shape))
            maps[i] = heat
            scores.append(score)
            products.append(product)
            if common.STOP:
                raise InterruptedError('D18 stopped while preparing training signals')
        maps.flush()
        del maps
        os.replace(temp, path)
        common.save(meta, dict(identity=identity, scores=scores, products=products, **META))
    values = common.read(meta)
    assert values['identity'] == identity
    return TrainingViews(development, rows, len(tables['inner_train']), rgb, values,
                         np.load(path, mmap_mode='r'), router.products)


class TrainingViews:
    def __init__(self, development, rows, train_count, rgb, values, heatmaps, products):
        from m2_d15_data import roi_bbox

        self.rows, self.products = rows, products
        self.gate, self.product = values['scores'], values['products']
        self.maps = heatmaps
        reference = {row['image_id']: i for i, row in enumerate(development)}
        self.lookup = [reference[row['image_id']] for row in rows]
        self.tiles, self.shapes = rgb
        self.labels, self.areas, self.masks = [], [], []
        for i, row in enumerate(rows[:train_count]):
            labels, areas, masks = roi_bbox(row, self.shape(i))
            self.labels.append(labels)
            self.areas.append(areas)
            self.masks.append([np.packbits(mask) for mask in masks])
        assert len(rows) == len(heatmaps) == len(self.gate) == len(self.product)

    def shape(self, index):
        return self.shapes[self.lookup[index]]

    def image(self, index, channels):
        from m2_d5_yolo import geometry
        from m2_d15_signals import SIZE

        assert channels == 4
        nh, nw, top, left, _ = geometry(*self.shape(index), SIZE)
        heat = np.zeros((1, SIZE, SIZE), dtype=np.float32)
        heat[0, top:top + nh, left:left + nw] = cv2.resize(self.maps[index], (nw, nh), interpolation=cv2.INTER_LINEAR)
        return np.array(self.tiles[self.lookup[index]], copy=True), heat

    def masks_for(self, index):
        from m2_d15_signals import SIZE

        return [np.unpackbits(mask).reshape(SIZE, SIZE) for mask in self.masks[index]]
