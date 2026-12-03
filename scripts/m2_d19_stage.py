# 準備 D19 所需的 F2 封存、D5 訓練輸入及已鎖定的評估來源。
"""Stage the F2 archive, authentic D5 training inputs and frozen evaluation anchors."""

from importlib.metadata import version
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from zipfile import ZipFile

import numpy as np

import m2_d11_run as common
from m2_d12_run import copy_checked, digest


DATA = 'datasets/MVTec-AD-FS-MultiTask'
D5_HEAD = 'experiments/m2_d5/contexts/R1_F2_T1/product/product_head.pt'
D5_MAP = 'experiments/m2_d5/contexts/R1_F2_T1/runtime/maps/R1_F2_T1/B_inner_train.npy'
D5_PREFIX = ('artifacts/m2_d5_report_20261117/experiments/m2_d5/contexts/R1_F2_T1/'
             'seeds/Y1/inner/R1_F2_T1/M2_prefix_015.json')
D5_POINTS = ('artifacts/m2_d5_report_20261117/experiments/m2_d5/contexts/R1_F2_T1/'
             'provenance/product_predictions.json')
WEIGHTS = 'weights/yolo26m-seg.pt'
FOLD_NAMES = {14: 'm2_d14_calibration', 15: 'm2_d15_yolo', 16: 'm2_d16_ensemble', 18: 'm2_d18_retrain'}


def event(output, phase, fields):
    common.status(output, phase, **dict(fields, independent_test_read=False))


def immutable(path, record):
    if path.is_file():
        assert common.read(path) == record, path
    else:
        common.save(path, record)


# 讀取並核對本輪訓練與評估的資料切分。
def splits(root):
    path = root / DATA / 'splits'
    development = common.read_rows(path / 'development.csv')
    known = {row['image_id']: row for row in development}
    assert len(known) == len(development) == 4278
    tables, seen = {}, set()
    for role, total, ng, gt in (('inner_train', 2737, 416, 533), ('inner_val', 685, 103, 126), ('val', 856, 130, 164)):
        rows = common.read_rows(path / 'cv/repeat_1' / f'fold_2_{role}.csv')
        groups = {r['group_id'] for r in rows}
        assert len(rows) == len(set(common.ids(rows))) == total and not seen & groups
        assert (sum(r['status'] == 'NG' for r in rows), sum(int(r['defect_count'] or 0) for r in rows)) == (ng, gt)
        assert all(all(r[k] == known[r['image_id']][k] for k in ('image_path', 'category', 'status', 'group_id')) for r in rows)
        assert all(PurePosixPath(r['image_path']).parts[0] == 'images' and '..' not in PurePosixPath(r['image_path']).parts for r in rows)
        seen.update(groups)
        tables[role] = rows
    return development, tables


# 在解包前確認封存項目的目的路徑留在預期目錄。
def safe_path(name):
    path = PurePosixPath(name)
    assert not path.is_absolute() and '..' not in path.parts and path.name != 'test.csv'
    return path


def unpack(path, target, names, marker):
    receipt = dict(archive_sha256=common.sha(path), file_count=len(names), independent_test_read=False)
    if marker.is_file():
        assert common.read(marker) == receipt
    else:
        with ZipFile(path) as archive:
            assert len(archive.namelist()) == len(names) and set(archive.namelist()) == names
            for name in names:
                safe_path(name)
            archive.extractall(target)
        common.save(marker, receipt)
    assert all((target / name).is_file() for name in names)


def install_vendor(root, manifest, legacy_hashes, versions):
    vendor = root / '.vendor_m2_phase1'
    if not vendor.is_dir():
        staging = root / '.vendor_m2_phase1.staging'
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--no-deps', '--no-index',
                        '--target', str(staging), *(str(root / path) for path in manifest['wheels'])], check=True, timeout=180)
        staging.rename(vendor)
    for name, sha in legacy_hashes.items():
        assert common.sha(root / safe_path(name)) == sha, name
    sys.path.insert(0, str(vendor))
    os.environ.setdefault('YOLO_CONFIG_DIR', str(root / 'ultralytics-config'))
    os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
    import ultralytics

    assert vendor in Path(ultralytics.__file__).parents
    found = {name: (ultralytics.__version__ if name == 'ultralytics' else version(name)) for name in versions}
    assert found == versions, (found, versions)
    return found


# 以已驗證的資料和版本建立本機工作目錄。
def stage(root, hot, project, output, settings, code, updates):
    from m2_d15_stage import Snapshot
    from m2_d16_stage import verified

    hot.mkdir(parents=True, exist_ok=True)
    proof = output / 'provenance'
    manifest = common.read(root / 'configs/m2_d19_sources.json')
    for name, sha in manifest['files'].items():
        assert common.sha(root / safe_path(name)) == sha, name
    paths, receipts = {}, {}
    for round_, name in FOLD_NAMES.items():
        path = paths[round_] = project / 'experiments' / name
        file = path / 'provenance/final_readback.json'
        assert common.sha(file) == manifest['receipts'][str(round_)]
        receipts[round_] = common.read(file)
        assert receipts[round_]['independent_test_read'] is False
    source = common.read(verified(paths[15], receipts[15], 'provenance/input_lock.json'))
    old, d18 = (common.read(verified(paths[n], receipts[n], 'outer_release.json')) for n in (16, 18))
    versions = common.read(verified(paths[16], receipts[16], 'provenance/source_lock.json'))['runtime_packages']
    bases = {n: common.read(verified(paths[n], receipts[n], 'F2/inner_selection.json', hot / f'd{n}/inner_selection.json'))
             for n in (16, 18)}
    for n, release in ((16, old), (18, d18)):
        assert release['folds']['2']['selection_sha256'] == common.sha(hot / f'd{n}/inner_selection.json')
    base = common.read(root / 'configs/stage1_repeat1_fold1_seed1.json')
    development, tables = splits(root)
    event(output, 'staging_development', dict(fold=2, optimizer_updates=updates))
    d11 = project / 'experiments/m2_d11_image'
    rgb = d11 / 'provenance/d11-development-images.zip'
    rgb_local = hot / rgb.name
    rgb_sha = source['original']['rgb_sha256']
    copy_checked(rgb, rgb_local, rgb_sha)
    unpack(rgb_local, hot / 'rgb', {f'{DATA}/{row["image_path"]}' for row in development}, hot / 'rgb/complete.json')
    recovered = paths[15] / 'recovered_inputs'
    labels = recovered / 'development-annotations-and-instance-masks.zip'
    label_meta = common.read(labels.with_suffix('.json'))
    assert label_meta['development_ids'] == digest(common.ids(development))
    assert label_meta['sha256'] == source['labels']['sha256'] and label_meta['independent_test_read'] is False
    label_local = hot / labels.name
    copy_checked(labels, label_local, label_meta['sha256'])
    label_names = set(label_meta['files'])
    assert len(label_names) == source['labels']['files']
    assert all(safe_path(name).parts[:2] == tuple(DATA.split('/')) and
               safe_path(name).parts[2] in ('annotations', 'instance_masks') for name in label_names)
    unpack(label_local, root, label_names, hot / 'labels.complete.json')

    original = source['original']['folds']['2']
    weights = hot / 'weights/F2'
    copy_checked(project / original['A'], weights / 'A.pt', original['A_sha256'])
    copy_checked(project / original['head'], weights / 'D12_head.pt', original['head_sha256'])
    copy_checked(d11 / 'inputs' / base['weight'], root / base['weight'], base['weight_sha256'])
    selected = common.read(verified(paths[14], receipts[14], 'F2/selection.json'))
    pinned = source['models']['2']
    assert selected['routes']['C0_G1_ref']['threshold'] == pinned['gate_threshold']
    for leaf in ('fusion.pkl', 'p1_448/model.pt', 'p1_448/complete.json'):
        copy_checked(project / 'experiments/m2_d13_image/F2' / leaf, hot / 'd13/F2' / leaf, pinned['d13_files'][leaf])
    for leaf in ('roi_v2.json', 'roi_v2.pkl'):
        verified(paths[16], receipts[16], f'F2/{leaf}', hot / 'd16' / leaf)
    roi = common.read(hot / 'd16/roi_v2.json')
    assert roi['identity']['inner_train_ids'] == digest(common.ids(tables['inner_train']))
    assert roi['sha256'] == common.sha(hot / 'd16/roi_v2.pkl')
    assert old['folds']['2']['roi_sha256'] == common.sha(hot / 'd16/roi_v2.json')
    d5 = common.read(root / D5_PREFIX)
    products = common.read(root / D5_POINTS)
    assert d5['context']['product_head_sha256'] == products['head_sha256']
    assert d5['updates'] == 2580 and d5['selection']['epoch'] == 15
    snapshot = Snapshot(work_dir=hot, on_status=lambda phase: event(output, phase, dict(optimizer_updates=updates)))

    def recover(name, dest, sha=None):
        relative = safe_path(name)
        if dest.is_file() and (sha is None or common.sha(dest) == sha):
            return
        for source_dir in (recovered, project, d11 / 'inputs'):
            path = source_dir / relative
            if path.is_file() and (sha is None or common.sha(path) == sha):
                copy_checked(path, dest, sha if sha is not None else common.sha(path))
                return
        event(output, 'recovering_frozen_asset', dict(file=name, optimizer_updates=updates))
        snapshot.copy(name, dest)
        if sha is not None:
            assert common.sha(dest) == sha, name

    try:
        b = pinned['B']
        assert b['checkpoint_sha256'] == pinned['B_norm']['checkpoint_sha256']
        recover(b['checkpoint'], weights / 'B.pt', b['checkpoint_sha256'])
        recover(D5_HEAD, hot / 'd5/product_head.pt', products['head_sha256'])
        for seed in (1, 2, 3):
            context = source['legacy']['contexts'][f'F2_Y{seed}']['context']
            record, adapter = context['model'], context['adapters']
            if seed == 1:
                assert record['checkpoint_sha256'] == d5['checkpoint_sha256'] and record['checkpoint'] == d5['checkpoint']
            recover(record['checkpoint'], hot / f'd5/b0-{seed}.pt', record['checkpoint_sha256'])
            recover(adapter, hot / f'd5/s-{seed}.pt', context['adapters_sha256'])
        recover(WEIGHTS, root / WEIGHTS, source['legacy']['yolo_initial_weights_sha256'])
        map_meta = hot / 'd5/B_inner_train.json'
        recover(D5_MAP.removesuffix('.npy') + '.json', map_meta)
        maps = common.read(map_meta)
        expected = dict(run='R1_F2_T1', source='B', role='inner_train', ids=common.ids(tables['inner_train']),
                        checkpoint_sha256=b['checkpoint_sha256'], normalization='raw_448_float32',
                        preprocessing_sha256=common.sha(root / 'scripts/stage1_model.py'))
        assert maps['context'] == expected
        recover(D5_MAP, hot / 'd5/B_inner_train.npy', maps['sha256'])
    finally:
        snapshot.close()
    array = np.load(hot / 'd5/B_inner_train.npy', mmap_mode='r')
    assert array.dtype == np.float32 and array.shape == (2737, 448, 448)
    del array
    runtime = install_vendor(root, manifest, source['legacy']['package_files'], versions)
    immutable(proof / 'source_lock.json', dict(code_sha256=code, settings=settings, receipts=manifest['receipts'],
              packages=runtime, d5_head_sha256=products['head_sha256'], d5_map_sha256=maps['sha256'],
              d5_checkpoint_sha256=d5['checkpoint_sha256'], roi_sha256=roi['sha256'], independent_test_read=False))
    return base, tables, source, paths, receipts, bases, products
