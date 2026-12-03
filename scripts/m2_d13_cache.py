# D13 的資料來源稽核、凍結編碼和可獨立續作的特徵快取。
"""D13's independently resumable source audit and frozen feature preparation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
from zipfile import ZipFile

import numpy as np

import m2_d11_run as common
import m2_d13_policy as policy
from m2_d12_run import copy_checked, digest


ROOT = Path(__file__).resolve().parents[1]
REL_DATA = Path('datasets/MVTec-AD-FS-MultiTask')
DATA = ROOT / REL_DATA
HOT = Path('/content/d13-cache')
DRIVE = Path('/content/drive')
PROJECT = DRIVE / (
    '.shortcut-targets-by-id/18hi2Dsqu5ISvYuKYbg2qfWfAnVQ3tMl5/Dinoyolo_stage1')
EXPERIMENTS = PROJECT / 'experiments'
OUTPUT = EXPERIMENTS / 'm2_d13_image'
D11 = EXPERIMENTS / 'm2_d11_image'
D12 = EXPERIMENTS / 'm2_d12_image'
D5_PROJECT = D11 / 'inputs'
D5_LOCKS = ROOT / 'artifacts/m2_d5_report_20261117/experiments/m2_d5'
BASE = ROOT / 'configs/stage1_repeat1_fold1_seed1.json'
CONFIG = ROOT / 'configs/m2_d13.json'
SHAPES = {448: (8, 789, 768), 560: (2451, 768), 672: (3529, 768)}


def launch_status(stage, **values):
    common.status(OUTPUT, stage, independent_test_read=False, **values)


# 在本機準備鎖定的開發資料、切分與上游模型輸入。
def stage_inputs(development, folds, base):
    rgb = D11 / 'provenance/d11-development-images.zip'
    receipt = common.read(rgb.with_suffix('.json'))
    assert receipt['images'] == 4278 and receipt['independent_test_read'] is False
    assert receipt['sha256'] == '1a149cc373d5a63e53d55073bf09a38ad5f4bb8cdd20c9a15f2740c27570363c'
    cache_zip = HOT / 'development-images.zip'
    copy_checked(rgb, cache_zip, receipt['sha256'])
    rgb_root = HOT / 'rgb'
    marker = rgb_root / 'complete.json'
    expected = {f'{REL_DATA.as_posix()}/{row["image_path"]}' for row in development}
    if not marker.exists():
        with ZipFile(cache_zip) as archive:
            names = archive.namelist()
            assert len(names) == len(expected) and set(names) == expected
            assert all(PurePosixPath(name).parts[:len(REL_DATA.parts)] == REL_DATA.parts
                       and '..' not in PurePosixPath(name).parts for name in names)
            archive.extractall(rgb_root)
        common.save(marker, receipt)
    assert common.read(marker) == receipt and all((rgb_root / path).is_file() for path in expected)
    copy_checked(D11 / 'inputs' / base['weight'], ROOT / base['weight'], base['weight_sha256'])

    inputs = {}
    d11_proof, d12_proof = (
        common.read(path / 'provenance/final_readback.json') for path in (D11, D12))
    assert d11_proof['independent_test_read'] is False and d12_proof['independent_test_read'] is False
    d11_source_path = D11 / 'provenance/source_lock.json'
    assert common.sha(d11_source_path) == d11_proof['files']['provenance/source_lock.json']['sha256']
    d11_sources = common.read(d11_source_path)['sources']
    for fold, tables in folds.items():
        train = tables['inner_train']
        ok_ids = common.ids([r for r in train if r['status'] == 'OK'])
        target = HOT / 'weights' / f'F{fold}'
        if fold in (2, 3):
            rid = f'R1_F{fold}_T1'
            source = D5_LOCKS / f'contexts/{rid}/inner/{rid}/A_locked.json'
            a = common.read(source)
            assert (a['run'], a['source'], a['seed'], a['selection']['step']) == (rid, 'A', 1, 14500)
            a_path, a_sha = D5_PROJECT / a['checkpoint'], a['checkpoint_sha256']
            assert a_sha == d11_sources[str(fold)]['A']['sha256']
            assert a['context'] == d11_sources[str(fold)]['A']['context']
            threshold = a['selection']['image']['threshold']
            head_path = D11 / f'F{fold}/head_20.pt'
            head_sha = common.read(D11 / f'F{fold}/selection.json')['head_sha256']['head_20.pt']
            assert d11_proof['files'][f'F{fold}/head_20.pt']['sha256'] == head_sha
        else:
            source = D12 / f'F{fold}/A/complete.json'
            a = common.read(source)
            assert a['updates'] == 14500
            a_path, a_sha = D12 / f'F{fold}/A/model.pt', a['model_sha256']
            assert d12_proof['files'][f'F{fold}/A/model.pt']['sha256'] == a_sha
            selection = common.read(D12 / f'F{fold}/selection.json')
            threshold = selection['arms']['A']['threshold']
            head_path = D12 / f'F{fold}/head/model.pt'
            head_sha = d12_proof['files'][f'F{fold}/head/model.pt']['sha256']
            assert selection['weights']['head'] == head_sha and selection['weights']['A'] == a_sha
            head = common.read(D12 / f'F{fold}/head/complete.json')
            assert head['context']['train_ids'] == digest(common.ids(train)) and head['updates'] == 1720
        context = a['context']
        cfg = context['config']
        assert context['train_ids'] == digest(ok_ids)
        assert (cfg['repeat'], cfg['fold'], cfg['seed'], cfg['input_size']) == (1, fold, 1, 448)
        assert cfg['weight_sha256'] == base['weight_sha256'] and cfg['target_layers'] == base['target_layers']
        copy_checked(a_path, target / 'A.pt', a_sha)
        copy_checked(head_path, target / 'D12_head.pt', head_sha)
        inputs[str(fold)] = dict(A=str(a_path.relative_to(PROJECT)), A_sha256=a_sha,
                                 A_context=context, baseline_threshold=threshold,
                                 head=str(head_path.relative_to(PROJECT)), head_sha256=head_sha,
                                 source_lock_sha256=common.sha(source), train_ok_sha256=digest(ok_ids),
                                 head_train_sha256=digest(common.ids(train)))
    return dict(rgb_sha256=receipt['sha256'], encoder_sha256=base['weight_sha256'], folds=inputs)


def load_rgb(row, flip=False):
    from PIL import Image

    with Image.open(HOT / 'rgb' / REL_DATA / row['image_path']) as image:
        array = np.array(image.convert('RGB'))
    return np.ascontiguousarray(array[:, ::-1]) if flip else array


def preprocess(torch, rgbs, resolution, base):
    from torch.nn.functional import interpolate

    tensors = [torch.as_tensor(rgb).cuda().permute(2, 0, 1).float().div_(255.)[None] for rgb in rgbs]
    scaled = torch.cat([
        interpolate(x, size=(resolution, resolution), mode='bilinear', align_corners=False, antialias=True)
        for x in tensors
    ])
    mean = torch.as_tensor(base['normalize_mean'], device=scaled.device)[None, :, None, None]
    std = torch.as_tensor(base['normalize_std'], device=scaled.device)[None, :, None, None]
    return scaled.sub_(mean).div_(std)


def encode(torch, encoder, images, resolution, base):
    from torch.nn import functional as F

    layers = base['target_layers'] if resolution == 448 else [3, 5, 7, 9]
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        tokens = encoder._get_intermediate_layers_not_chunked(images, n=layers)
    if resolution == 448:
        return torch.stack([t.to(torch.bfloat16) for t in tokens], dim=1)
    side = resolution // 16
    head = (tokens[1][:, 5:].float() + tokens[3][:, 5:].float()) * .5
    bank = torch.stack([F.normalize(t[:, 5:].float(), dim=-1) for t in tokens]).mean(0)
    grid = bank.transpose(1, 2).reshape(-1, 768, side, side)
    grid = F.avg_pool2d(grid, 3, stride=1, padding=1, count_include_pad=False)
    bank = F.normalize(grid.flatten(2).transpose(1, 2), dim=-1)
    return torch.cat((tokens[-1][:, :1].float(), head, bank), dim=1).to(torch.bfloat16)


def chunk_paths(resolution, start, end):
    name = f'{start:04d}-{end:04d}'
    persistent = OUTPUT / f'features/{resolution}' / name
    local = HOT / f'features/{resolution}' / f'{name}.npy'
    return persistent.with_suffix('.npy'), persistent.with_suffix('.json'), local


# 確認快取分段符合目前的輸入與完整性條件，再判定能否重用。
def valid_chunk(record, identity, rows, resolution, start, end):
    expected = dict(identity=identity, resolution=resolution, start=start, end=end,
                    image_ids_sha256=digest(common.ids(rows)), independent_test_read=False)
    if record != dict(expected, sha256=record.get('sha256')):
        raise ValueError(f'Foreign D13 feature shard at {resolution}:{start}')
    return expected


# 逐段取得特徵，讓中斷後可從已驗證的分段繼續。
def cached_features(torch, encoder, development, base, plan, identity, pool):
    block = plan['feature_save_every']
    count = len(development)
    for resolution in plan['resolution']:
        for start in range(0, count, block):
            if common.STOP:
                raise InterruptedError()
            end = min(start + block, count)
            subset = development[start:end]
            remote, manifest, local = chunk_paths(resolution, start, end)
            if manifest.exists():
                record = common.read(manifest)
                valid_chunk(record, identity, subset, resolution, start, end)
                copy_checked(remote, local, record['sha256'])
            else:
                batch_size = plan['encoder_batch']
                result = np.empty((len(subset), *SHAPES[resolution]), dtype=np.uint16)
                for offset in range(0, len(subset), batch_size):
                    if common.STOP:
                        raise InterruptedError()
                    batch = subset[offset:offset + batch_size]
                    rgb = list(pool.map(load_rgb, batch))
                    values = encode(torch, encoder, preprocess(torch, rgb, resolution, base), resolution, base)
                    assert tuple(values.shape[1:]) == SHAPES[resolution] and bool(torch.isfinite(values).all())
                    result[offset:offset + len(batch)] = values.contiguous().view(torch.uint16).cpu().numpy()
                common.atomic(local, lambda handle: np.save(handle, result, allow_pickle=False))
                expected = common.sha(local)
                copy_checked(local, remote, expected)
                record = dict(identity=identity, resolution=resolution, start=start, end=end,
                              image_ids_sha256=digest(common.ids(subset)), sha256=expected,
                              independent_test_read=False)
                common.save(manifest, record)
                assert common.read(manifest) == record
            array = np.load(local, mmap_mode='r', allow_pickle=False)
            assert array.dtype == np.uint16 and array.shape == (end - start, *SHAPES[resolution])
            launch_status('feature_cache', resolution=resolution, saved=end, total=count,
                          checkpoint=str(manifest.relative_to(OUTPUT)))


class FeatureCache:
    def __init__(self, resolution, development, plan):
        self.index = {item['image_id']: i for i, item in enumerate(development)}
        self.block = plan['feature_save_every']
        self.data = [
            np.load(chunk_paths(resolution, start, min(start + self.block, len(development)))[2],
                    mmap_mode='r', allow_pickle=False)
            for start in range(0, len(development), self.block)
        ]

    def batch(self, torch, rows):
        indexes = [divmod(self.index[r['image_id']], self.block) for r in rows]
        result = np.stack([self.data[shard][offset] for shard, offset in indexes])
        return torch.from_numpy(result).cuda().view(torch.bfloat16)


def setup(torch, endpoint, code_sha):
    from m2_d12_run import ROOT as runner_root

    assert runner_root == ROOT and os.path.ismount(DRIVE)
    assert torch.cuda.device_count() == 1 and 'L4' in torch.cuda.get_device_name(0)
    base, plan = common.read(BASE), common.read(CONFIG)
    assert not plan['independent_test_read'] and plan['folds'] == list(policy.FOLDS)
    development, folds = policy.splits(DATA)
    required = sum(np.prod(s) * 2 * len(development) for s in SHAPES.values())
    local_bytes = sum(p.stat().st_size for p in (HOT / 'features').glob('*/*.npy'))
    if shutil.disk_usage(HOT).free + local_bytes < required + 15 * 2**30:
        raise OSError('Insufficient Colab disk for the D13 cache')
    launch_status('staging_sources', session='dinoyolo-d13', endpoint=endpoint,
                  gpu=torch.cuda.get_device_name(0))
    sources = stage_inputs(development, folds, base)
    paths = [BASE, CONFIG, DATA / 'splits/development.csv',
             *(DATA / f'splits/cv/repeat_1/fold_{f}_{role}.csv' for f in folds for role in policy.ROLES),
             *(ROOT / 'scripts').glob('*.py'), *(ROOT / 'vendor/Dinomaly2').rglob('*.py'),
             *D5_LOCKS.glob('contexts/*/inner/*/A_locked.json'),
             *ROOT.glob('D13_*.md')]
    lock = dict(bundle_sha256=code_sha, files={str(p.relative_to(ROOT)): common.sha(p) for p in sorted(paths)},
                sources=sources, release_contract='D13 frozen feature preparation', shapes=SHAPES,
                torch=str(torch.__version__), torchvision=version('torchvision'),
                numpy=np.__version__, pillow=version('Pillow'), sklearn=version('scikit-learn'),
                gpu=torch.cuda.get_device_name(0), independent_test_read=False)
    lock = {**lock, 'shapes': {str(k): list(v) for k, v in SHAPES.items()}}
    path = OUTPUT / 'provenance/preprocessing_lock.json'
    if path.exists() and common.read(path) != lock:
        raise RuntimeError('D13 feature source or dependency changed')
    if not path.exists():
        common.save(path, lock)
    return base, plan, development, folds, digest(lock)


def main():
    import fcntl

    parser = argparse.ArgumentParser()
    parser.add_argument('--endpoint', required=True)
    parser.add_argument('--code-sha', required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, common.stop)
    signal.signal(signal.SIGINT, common.stop)
    HOT.mkdir(parents=True, exist_ok=True)
    with (HOT / 'feature_worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            import torch
            import stage1_model as stage1

            torch.set_num_threads(4)
            base, plan, development, folds, identity = setup(torch, args.endpoint, args.code_sha)
            stage1.configure_precision()
            stage1.seed_all(plan['seed'])
            encoder, unused = stage1.make_model(base)
            del unused
            for resolution in plan['resolution']:
                values = encode(torch, encoder, preprocess(torch, [load_rgb(development[0])], resolution, base),
                                resolution, base)
                assert tuple(values.shape[1:]) == SHAPES[resolution] and bool(torch.isfinite(values).all())
            del values
            launch_status('preflight_verified', source_lock=identity, gpu=torch.cuda.get_device_name(0))
            with ThreadPoolExecutor(max_workers=4) as pool:
                cached_features(torch, encoder, development, base, plan, identity, pool)
            launch_status('feature_cache_ready', source_lock=identity, images=len(development),
                          resolutions=plan['resolution'])
        except InterruptedError:
            launch_status('paused')
        except Exception as error:
            launch_status('failed', error=str(error))
            raise


if __name__ == '__main__':
    main()
