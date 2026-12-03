# 查核並準備 D15 使用的開發資料和原始模型輸入。
"""Stage only the approved Development assets and original D15 model inputs."""

from importlib.metadata import version
import argparse
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import struct
import subprocess
import sys
import tarfile
from zipfile import ZipFile, ZIP_STORED

import m2_d11_run as common
from m2_d12_run import copy_checked, digest
import m2_d13_cache as cache
from m2_d15_inventory import ROOTS, SNAPSHOTS, inventory


HOT = Path('/content/d15-cache')
cache.HOT = HOT
OUT = cache.EXPERIMENTS / 'm2_d15_yolo'
PROOF = OUT / 'provenance'
RECOVERED = OUT / 'recovered_inputs'
D13 = cache.OUTPUT
D14 = cache.EXPERIMENTS / 'm2_d14_calibration'
D10 = cache.EXPERIMENTS / 'm2_d10'
YOLO_WEIGHT = 'weights/yolo26m-seg.pt'
SNAPSHOT_IDENTITY = dict(drive_file_id=None,
                         archive_sha256='381226c749c665f67e605214f87c9225f13d519cd81306919e69ae79e3c1301d',
                         compressed_bytes=244556751686, virtual_bytes=429496729600)
SNAPSHOT_ROOT = '/home/runner/Dinoyolo_stage1'
META = dict(independent_test_read=False, optimizer_updates=0)
COUNTS = {2: {'inner_train': (533, 14), 'inner_val': (126, 2), 'val': (164, 5)},
          3: {'inner_train': (520, 16), 'inner_val': (134, 1), 'val': (169, 4)}}


def status(stage, **values):
    common.status(OUT, stage, **META, **values)


def lock(path, value):
    if path.exists():
        assert common.read(path) == value, f'D15 lock changed: {path}'
    else:
        common.save(path, value)


def safe(name):
    path = PurePosixPath(name)
    assert not path.is_absolute() and '..' not in path.parts and path.name != 'test.csv'
    return path


def partition_layout(archive):
    with tarfile.open(archive, mode='r|gz') as stream:
        file = stream.next()
        assert (file.name, file.size) == ('disk.raw', SNAPSHOT_IDENTITY['virtual_bytes'])
    with gzip.open(archive, 'rb') as stream:
        stream.seek(file.offset_data)
        gpt = stream.read(128*1024)
    assert gpt[512:520] == b'EFI PART'
    table, count, size = struct.unpack_from('<QII', gpt, 512+72)
    assert count and size >= 128
    begin, end = struct.unpack_from('<QQ', gpt, table*512+32)
    return file.offset_data + begin*512, (end-begin+1)*512


# 讀取快照索引，以隨機存取找出指定檔案的內容。
class Snapshot:
    def __init__(self, work_dir=None, on_status=None, snapshots_dir=None, index_metadata_sha256=None):
        self.reader = None
        self.fs = None
        self.work_dir = HOT if work_dir is None else work_dir
        self.on_status = status if on_status is None else on_status
        self.snapshots_dir = SNAPSHOTS if snapshots_dir is None else snapshots_dir
        self.index_metadata_sha256 = index_metadata_sha256

    def open(self):
        if self.fs is not None:
            return self.fs
        self.on_status('snapshot_index_verification')
        try:
            import indexed_gzip
            import pytsk3
        except ImportError:
            subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--only-binary=:all:',
                            'indexed_gzip', 'pytsk3'], check=True)
            import indexed_gzip
            import pytsk3
        archive = self.snapshots_dir / 'snapshot-dinoyolo-l4-resume.tar.gz'
        assert archive.stat().st_size == SNAPSHOT_IDENTITY['compressed_bytes']
        archived = self.snapshots_dir / 'Colab recovery/restore metadata'
        metadata = (archived / 'index-a.json').read_bytes()
        if self.index_metadata_sha256 is not None and hashlib.sha256(metadata).hexdigest() != self.index_metadata_sha256:
            raise OSError('D4 gzip index metadata SHA-256 mismatch')
        record = json.loads(metadata)
        assert record['identity'] == SNAPSHOT_IDENTITY and record['complete']
        index = self.work_dir / 'snapshot.gzidx'
        copy_checked(archived / 'index-a.gzidx', index, record['index_sha256'])
        assert index.stat().st_size == record['index_bytes']
        start, length = partition_layout(archive)
        reader = indexed_gzip.IndexedGzipFile(str(archive), index_file=str(index), auto_build=False,
                                               spacing=16*2**20, readbuf_size=4*2**20)

        class Partition(pytsk3.Img_Info):
            def __init__(self):
                super().__init__('', type=pytsk3.TSK_IMG_TYPE_EXTERNAL)

            def read(self, offset, size):
                if offset >= length:
                    return b''
                reader.seek(start + offset)
                return reader.read(min(size, length - offset))

            def get_size(self):
                return length

        self.reader = reader
        self.partition = Partition()
        assert self.partition.read(1080, 2) == bytes.fromhex('53ef')
        self.fs = pytsk3.FS_Info(self.partition)
        return self.fs

    def item(self, name):
        import posixpath
        path = posixpath.join(SNAPSHOT_ROOT, safe(name).as_posix())
        return self.open().open(path=path)

    def copy(self, name, target):
        item = self.item(name)
        length = item.info.meta.size

        def stream(handle):
            for start in range(0, length, 8*2**20):
                count = min(8*2**20, length - start)
                block = item.read_random(start, count)
                if len(block) != count:
                    raise OSError(f'Incomplete snapshot read: {name}')
                handle.write(block)

        common.atomic(target, stream)

    def close(self):
        if self.reader is not None:
            self.reader.close()


def direct_path(name):
    for root in ROOTS:
        candidate = root / safe(name)
        if candidate.is_file():
            return candidate
    return None


# 選用可讀來源取得指定資產，寫入前核對預期雜湊。
def stage_asset(snapshot, name, expected, target=None):
    target = target if target is not None else cache.ROOT / safe(name)
    if target.is_file() and common.sha(target) == expected:
        return expected
    durable = RECOVERED / safe(name)
    inputs = [path for path in (durable, *(root / safe(name) for root in ROOTS)) if path.is_file()]
    for path in inputs:
        if common.sha(path) == expected:
            copy_checked(path, target, expected)
            return expected
    status('snapshot_asset_recovery', file=name)
    snapshot.copy(name, target)
    assert common.sha(target) == expected, f'Incorrect approved asset SHA-256: {name}'
    if not durable.is_file():
        copy_checked(target, durable, expected)
    return expected


def prepare_yolo_package(snapshot, hashes, pins):
    target = cache.ROOT / '.vendor_m2_phase1'
    if target.is_dir():
        assert all(common.sha(cache.ROOT / name) == expected for name, expected in hashes.items())
        return
    wheels = {}
    for name, expected in pins['hashes'].items():
        name = str(name)
        if not Path(name).name.startswith(('ultralytics-','ultralytics_thop-')):
            continue
        try:
            stage_asset(snapshot, name, expected)
        except OSError:
            status('recovering_exact_yolo_package', file=Path(name).name)
            package, release, *_ = Path(name).name.split('-')
            folder = HOT / 'downloads'
            folder.mkdir(exist_ok=True)
            result = subprocess.run([sys.executable,'-m','pip','download','--quiet','--no-deps',
                                     '--only-binary=:all:','--dest',str(folder),f'{package}=={release}'],
                                    stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=120)
            local = folder/Path(name).name
            if result.returncode or not local.is_file() or common.sha(local)!=expected:
                continue
            copy_checked(local,cache.ROOT/name,expected)
        wheels[name] = str(cache.ROOT/name)
    work = cache.ROOT / '.vendor_m2_phase1.staging'
    work.mkdir(exist_ok=True)
    if wheels:
        subprocess.run([sys.executable,'-m','pip','install','--quiet','--no-deps','--target',str(work),
                        *wheels.values()],check=True)
    if not (work/'ultralytics/__init__.py').is_file():
        status('recovering_installed_yolo_package')
        import pytsk3

        def extract(current):
            fs = snapshot.open()
            root = f'{SNAPSHOT_ROOT}/.vendor_m2_phase1/{current}'
            for entry in fs.open_dir(path=root):
                raw = entry.info.name.name
                meta = entry.info.meta
                if not raw or meta is None or raw in (b'.',b'..',b'__pycache__'):
                    continue
                name = raw.decode()
                relative = f'{current}/{name}'
                if meta.type == pytsk3.TSK_FS_META_TYPE_DIR:
                    extract(relative)
                elif (meta.type == pytsk3.TSK_FS_META_TYPE_REG and
                      not name.endswith(('.pyc','.pyo')) and '/' not in name):
                    snapshot.copy(f'.vendor_m2_phase1/{relative}',work/safe(relative))

        extract('ultralytics')
    prefix = '.vendor_m2_phase1/'
    for name, sha in hashes.items():
        assert name.startswith(prefix) and common.sha(work/name[len(prefix):])==sha, name
    assert f'__version__ = "{pins["ultralytics"]}"' in (work/'ultralytics/__init__.py').read_text()
    work.rename(target)


def signature(path, receipt, name):
    expected = receipt['files'][name]['sha256']
    actual = common.sha(path / name)
    if actual != expected:
        raise OSError(f'Upstream artifact changed: {name}')
    return actual


# 依折別整理上游模型，記錄後續推論可辨識的來源。
def stage_models(snapshot, splits):
    last13 = common.read(D13 / 'provenance/final_readback.json')
    last14 = common.read(D14 / 'provenance/final_readback.json')
    assert last13['independent_test_read'] is last14['independent_test_read'] is False
    assert last14['gate'] == 'G1_A_d12head' and last14['optimizer_updates'] == 0
    for part in ('source_lock.json', 'outer_release.json', 'baseline_replay.json'):
        signature(D14, last14, f'provenance/{part}')
    name = 'provenance/preprocessing_lock.json'
    prep13_path = D13 / name
    signature(D13, last13, name)
    prep13 = common.read(prep13_path)
    name = 'provenance/source_lock.json'
    signature(D13, last13, name)
    upstream = common.read(D13 / name)
    assert upstream['preprocessing_sha256'] == common.sha(prep13_path)
    assert digest(upstream) == '151b97c621bb2fb0080f238245b5c31219451fb07abff1758f43c47c0b937a03'
    for name in ('configs/stage1_repeat1_fold1_seed1.json', 'scripts/stage1_model.py',
                 'scripts/m2_d13_cache.py', 'datasets/MVTec-AD-FS-MultiTask/splits/development.csv'):
        assert common.sha(cache.ROOT / name) == prep13['files'][name], name
    selected = {}
    for fold, tables in splits.items():
        prefix = f'F{fold}'
        lock_path = f'{prefix}/selection.json'
        signature(D13, last13, lock_path)
        signature(D14, last14, lock_path)
        old, verified = common.read(D13 / lock_path), common.read(D14 / lock_path)
        assert old['identity']['run'] == verified['d13_run_id'] == digest(upstream)
        gate = old['routes']['G1_A_d12head']['threshold']
        assert gate == verified['routes']['C0_G1_ref']['threshold']
        folder = HOT / 'd13' / prefix
        names = ['fusion.pkl', 'p1_448/model.pt', 'p1_448/complete.json']
        names.extend(f'banks/672/{product}.{extension}' for product in upstream['products'] for extension in ('pt', 'json'))
        hashes = {}
        for leaf in names:
            name = f'{prefix}/{leaf}'
            expected = last13['files'][name]['sha256']
            assert expected == (old['fusion_sha256'] if leaf == 'fusion.pkl' else old['identity']['files'][name])
            copy_checked(D13 / name, folder / leaf, expected)
            hashes[leaf] = expected
        rid = f'R1_F{fold}_T1'
        b = common.read(cache.D5_LOCKS / f'contexts/{rid}/inner/{rid}/B_locked.json')
        normalizer = common.read(cache.D5_LOCKS / f'contexts/{rid}/inner/{rid}/B_normalization.json')
        assert b['selection']['step'] == {2: 13050, 3: 14500}[fold]
        assert normalizer['checkpoint_sha256'] == b['checkpoint_sha256']
        assert normalizer['version'] == 'train_ok_q99_softscale_v1'
        stage_asset(snapshot, b['checkpoint'], b['checkpoint_sha256'], HOT / f'weights/{prefix}/B.pt')
        selected[str(fold)] = dict(gate_threshold=gate, d13_files=hashes, B=b, B_norm=normalizer)
        status('fold_frozen_sources_staged', fold=fold)
    return prep13, selected, upstream['products']


def stage_legacy(snapshot):
    source = D10 / 'provenance/source_lock.json'
    receipt = '68c8243372565ce557a7255fbcccdfa6760179bb8c441d8a99aedd2ce315a066'
    assert common.sha(source) == receipt
    upstream = common.read(source)
    assert upstream['independent_test_read'] is False
    release = common.read(D10 / 'provenance/outer_release.json')
    assert release['source_sha256'] == receipt and release['independent_test_read'] is False
    choices = {}
    for tag, context in upstream['contexts'].items():
        path = D10 / f'contexts/{tag}/inner_locked.json'
        assert common.sha(path) == release['point_sha256'][tag]
        locked = common.read(path)
        assert locked['context'] == context
        tight = locked['budgets']['tight']
        audit = tight['audits']['S']
        assert audit['verified']
        status('staging_baseline_context', context=tag)
        for name, expected in ((context['model']['checkpoint'], context['model']['checkpoint_sha256']),
                               (context['adapters'], context['adapters_sha256'])):
            stage_asset(snapshot, name, expected)
        choices[tag] = dict(context=context, tight=tight)
    pins = common.read(cache.ROOT / 'artifacts/m2_phase1_report_20261113/provenance/packages_and_weights.json')
    stage_asset(snapshot, YOLO_WEIGHT, pins['hashes'][YOLO_WEIGHT])
    recorded = {name: signature for name, signature in upstream['hashes'].items()
                if name.startswith('.vendor_m2_phase1/')}
    assert recorded
    prepare_yolo_package(snapshot, recorded, pins)
    classfile = f'{cache.REL_DATA.as_posix()}/classes.json'
    assert common.sha(cache.ROOT / classfile) == upstream['hashes'][classfile]
    return dict(source_sha256=receipt, release_sha256=common.sha(D10 / 'provenance/outer_release.json'),
                package_files=recorded, yolo_initial_weights_sha256=pins['hashes'][YOLO_WEIGHT],
                ultralytics=pins['ultralytics'], contexts=choices)


# 準備影像和標註的對應資訊，供本機資料讀取。
def stage_labels(snapshot, development, splits):
    from PIL import Image
    import numpy as np

    prefix = cache.REL_DATA.as_posix()
    ng = [row for row in development if row['status'] == 'NG']
    allowed_annotations = {f'{prefix}/{row["annotation_path"]}' for row in ng}
    zip_name = 'development-annotations-and-instance-masks.zip'
    durable = RECOVERED / zip_name
    check_path = durable.with_suffix('.json')
    local = HOT / zip_name
    if check_path.is_file():
        record = common.read(check_path)
        assert record['independent_test_read'] is False and record['development_ids'] == digest(common.ids(development))
        copy_checked(durable, local, record['sha256'])
        with ZipFile(local) as archive:
            names = archive.namelist()
            assert set(names) == set(record['files']) and len(set(names)) == len(names)
            for name in names:
                safe(name)
                assert name in allowed_annotations or name.startswith(f'{prefix}/instance_masks/')
            archive.extractall(cache.ROOT)

    entries, counts = set(), {}

    def label(name):
        target = cache.ROOT / safe(name)
        if not target.is_file():
            direct = direct_path(name)
            if direct is not None:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(direct, target)
            else:
                snapshot.copy(name, target)
        entries.add(name)
        return target

    for number, row in enumerate(ng, start=1):
        ann = common.read(label(f'{prefix}/{row["annotation_path"]}'))
        area = ann['height'] * ann['width']
        instances = ann['instances']
        assert len(instances) == int(row['defect_count'])
        tiny = 0
        for item in instances:
            rel = PurePosixPath(item['mask_path'])
            assert rel.parts[:3] == ('instance_masks', row['category'], row['image_id'])
            path = label(f'{prefix}/{rel}')
            with Image.open(path) as image:
                mask = np.asarray(image)
                assert mask.shape == (ann['height'], ann['width'])
                assert int((mask > 0).sum()) == item['area_pixels']
            tiny += item['area_pixels'] * 1000 <= area
        counts[row['image_id']] = (len(instances), tiny)
        if number in (1, len(ng)) or number % 32 == 0:
            status('staging_development_labels', images=number, total=len(ng))
    for fold, tables in splits.items():
        for role, rows in tables.items():
            actual = tuple(sum(counts.get(r['image_id'], (0, 0))[i] for r in rows) for i in (0, 1))
            assert actual == COUNTS[fold][role], (fold, role, actual, COUNTS[fold][role])
    files = {name: common.sha(cache.ROOT / name) for name in sorted(entries)}
    if not check_path.is_file():
        with ZipFile(local, 'w', compression=ZIP_STORED) as archive:
            for name in files:
                archive.write(cache.ROOT / name, name)
        sha = common.sha(local)
        copy_checked(local, durable, sha)
        lock(check_path, dict(sha256=sha, development_ids=digest(common.ids(development)), files=files, **META))
    record = common.read(check_path)
    assert record['files'] == files
    return dict(sha256=record['sha256'], counts={str(f): {r: list(v) for r, v in k.items()} for f, k in COUNTS.items()},
                files=len(files))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--endpoint', required=True)
    parser.add_argument('--code-sha', required=True)
    args = parser.parse_args()
    status('source_preparation_started', session='dinoyolo-d15', endpoint=args.endpoint, gpu='NVIDIA L4',
           code_sha256=args.code_sha)
    snapshot = Snapshot()
    try:
        HOT.mkdir(parents=True, exist_ok=True)
        inventory()
        base = common.read(cache.BASE)
        development = common.read_rows(cache.DATA / 'splits/development.csv')
        splits = common.splits(cache.DATA)
        status('staging_development_rgb')
        original = cache.stage_inputs(development, splits, base)
        prep13, models, products = stage_models(snapshot, splits)
        assert all(original['folds'][str(f)] == prep13['sources']['folds'][str(f)] for f in splits)
        legacy = stage_legacy(snapshot)
        labels = stage_labels(snapshot, development, splits)
        record = dict(source_stage_code_sha256=args.code_sha, original=original, models=models, labels=labels,
                      legacy=legacy, products=products, python=sys.version.split()[0], torch=version('torch'),
                      gpu='NVIDIA L4', cv_repeat=1, folds=[2, 3], teacher_seed=1, yolo_seed=1, **META)
        lock(PROOF / 'input_lock.json', record)
        status('source_preparation_complete', input_lock_sha256=common.sha(PROOF / 'input_lock.json'),
               endpoint=args.endpoint, folds=[2, 3])
    except Exception as error:
        status('source_preparation_failed', error=f'{type(error).__name__}: {error}', endpoint=args.endpoint)
        raise
    finally:
        snapshot.close()


if __name__ == '__main__':
    main()
