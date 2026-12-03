# D12 固定分類路線比較與可從斷點接續的 Colab 執行流程。
"""D12 fixed image-classifier comparison and resumable Colab training."""

import argparse
import csv
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
import time
from zipfile import ZipFile

import numpy as np

import m2_d11_policy as policy
import m2_d11_run as common


ROOT = Path(__file__).resolve().parents[1]
REL_DATA = Path('datasets/MVTec-AD-FS-MultiTask')
DATA = ROOT / REL_DATA
CONFIG = ROOT / 'configs/m2_d12.json'
D5 = ROOT / 'configs/m2_d5.json'
STAGE1 = ROOT / 'configs/stage1_repeat1_fold1_seed1.json'
COUNTS = {4: ((2742, 415), (686, 106), (850, 128)), 5: ((2737, 415), (687, 106), (854, 128))}
ROLES = ('inner_train', 'inner_val', 'val')
INPUTS = {'A': ('A',), 'A_head': ('A', 'head'), 'A_B_head': ('A', 'B', 'B_peak', 'head')}
COMPARISONS = (('A_head', 'A'), ('A_B_head', 'A_head'), ('A_B_head', 'A'))
CHANGES = (('rescued_ng', True, False), ('new_ng_miss', True, True),
           ('rescued_ok', False, True), ('new_ok_false_alarm', False, False))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def role_path(fold, role):
    return DATA / f'splits/cv/repeat_1/fold_{fold}_{role}.csv'


def split_tables():
    development = {r['image_id']: r for r in common.read_rows(DATA / 'splits/development.csv')}
    assert len(development) == 4278
    folds = {}
    keys = ('group_id', 'status', 'category', 'image_path')
    for fold, counts in COUNTS.items():
        groups = set()
        folds[fold] = {}
        for role, expected in zip(ROLES, counts):
            rows = common.read_rows(role_path(fold, role))
            group_set = {r['group_id'] for r in rows}
            assert len(rows) == len(group_set) == len(set(common.ids(rows)))
            assert (len(rows), int(common.labels(rows).sum())) == expected
            assert not groups & group_set
            assert all(all(r[k] == development[r['image_id']][k] for k in keys) for r in rows)
            groups.update(group_set)
            folds[fold][role] = rows
        assert len(groups) == len(development)
    assert not ({r['group_id'] for r in folds[4]['val']} & {r['group_id'] for r in folds[5]['val']})
    return development, folds


def copy_checked(source, target, expected):
    if target.is_file() and common.sha(target) == expected:
        return
    with source.open('rb') as stream:
        common.atomic(target, lambda handle: shutil.copyfileobj(stream, handle, length=8 * 2**20))
    if common.sha(target) != expected:
        raise OSError(f'Source checksum mismatch for {source.name}')


def prepare_data(development, source, output, base, plan):
    durable = source / 'provenance/d11-development-images.zip'
    receipt = common.read(durable.with_suffix('.json'))
    assert receipt['images'] == len(development) and receipt['sha256'] == plan['rgb_sha256']
    assert receipt['independent_test_read'] is False
    local_receipt = ROOT / 'rgb.json'
    expected = {f'{REL_DATA.as_posix()}/{r["image_path"]}' for r in development.values()}
    if not local_receipt.is_file() or common.read(local_receipt) != receipt:
        common.status(output, 'staging_development_rgb', images=len(expected))
        local = ROOT / 'development-images.zip'
        copy_checked(durable, local, plan['rgb_sha256'])
        with ZipFile(local) as rgb:
            names = rgb.namelist()
            assert len(names) == len(expected) and set(names) == expected
            assert all('..' not in PurePosixPath(name).parts and not name.startswith('/') for name in names)
            rgb.extractall(ROOT)
        common.save(local_receipt, receipt)
    assert all((ROOT / name).is_file() for name in expected)
    copy_checked(source / 'inputs' / base['weight'], ROOT / base['weight'], base['weight_sha256'])


# 鎖定本輪讀取的切分及上游檔案，防止續跑時改用其他版本。
def lock_sources(output, torch, plan, base, folds, code_sha):
    from importlib.metadata import version

    files = [CONFIG, D5, STAGE1, DATA / 'splits/development.csv',
             *(role_path(f, role) for f in folds for role in ROLES),
             *(ROOT / 'scripts').glob('*.py'), *(ROOT / 'vendor/Dinomaly2').rglob('*.py'),
             *ROOT.glob('D12_*.md')]
    lock = dict(
        files={f.relative_to(ROOT).as_posix(): common.sha(f) for f in sorted(files)},
        bundle_sha256=code_sha, rgb_sha256=plan['rgb_sha256'], encoder_sha256=base['weight_sha256'],
        rows={str(f): {role: digest(common.ids(rows)) for role, rows in parts.items()}
              for f, parts in folds.items()},
        torch=torch.__version__, torchvision=version('torchvision'), sklearn=version('scikit-learn'),
        numpy=np.__version__, pillow=version('pillow'), gpu=torch.cuda.get_device_name(0),
        independent_test_read=False)
    path = output / 'provenance/source_lock.json'
    if path.is_file():
        if common.read(path) != lock:
            raise RuntimeError('D12 source or runtime version changed. Keep the original checkpoint.')
    else:
        common.save(path, lock)
    return digest(lock)


# 依影像列與批次讀取預先建立的編碼特徵。
class FeatureStore:
    """One immutable local BF16 feature row per inner-train image."""

    shape = (8, 789, 768)

    def __init__(self, torch, stage1, encoder, base, rows, output, source_id, batch_size):
        self.torch = torch
        self.lookup = {r['image_id']: i for i, r in enumerate(rows)}
        cache = ROOT / 'features'
        cache.mkdir(exist_ok=True)
        progress, binary = cache / 'progress.json', cache / 'features.bin'
        shape = (len(rows), *self.shape)
        identity = digest([source_id, common.ids(rows), 'bf16', self.shape, batch_size])
        if progress.exists():
            saved = common.read(progress)
            assert saved['identity'] == identity
            assert binary.stat().st_size == math.prod(shape) * 2
            self.array = np.memmap(binary, dtype=np.uint16, mode='r+', shape=shape)
            cursor = saved['cursor']
            assert 0 <= cursor <= len(rows)
        else:
            self.array = np.memmap(binary, dtype=np.uint16, mode='w+', shape=shape)
            cursor = 0
        dataset = stage1.Images(DATA, rows, base)
        for start in range(cursor, len(rows), batch_size):
            if common.STOP:
                raise InterruptedError()
            end = min(start + batch_size, len(rows))
            rgb = torch.stack([dataset[i][0] for i in range(start, end)]).cuda()
            with torch.no_grad():
                features = stage1.encode(encoder, rgb, base)
                assert features.dtype == torch.bfloat16 and tuple(features.shape[1:]) == self.shape
                self.array[start:end] = features.contiguous().view(torch.uint16).cpu().numpy()
            self.array.flush()
            common.save(progress, dict(identity=identity, cursor=end))
            if start == cursor or end == len(rows) or end % (8 * batch_size) == 0:
                common.status(output, 'encoder_cache', saved=end, total=len(rows), device='Colab /content')

    def batch(self, image_ids):
        indexes = [self.lookup[i] for i in image_ids]
        features = self.torch.from_numpy(self.array[indexes])
        return features.view(self.torch.bfloat16).cuda()


# 復原模型及訓練狀態，以接續保存時的更新進度。
def load_state(torch, folder, context, required):
    candidates, present = [], False
    for slot in ('a', 'b'):
        meta = folder / f'checkpoint_{slot}.json'
        if not meta.is_file():
            continue
        present = True
        try:
            item = common.read(meta)
            if item['context'] != context:
                raise RuntimeError(f'Checkpoint context mismatch: {meta}')
            candidates.append(item)
        except json.JSONDecodeError:
            continue
    for item in sorted(candidates, key=lambda x: x['updates'], reverse=True):
        path = folder / item['file']
        if path.is_file() and common.sha(path) == item['sha256']:
            state = torch.load(path, map_location='cpu', weights_only=False)
            assert state['context'] == context and state['updates'] == item['updates']
            assert all(k in state for k in required)
            return state, item
    if present:
        raise RuntimeError(f'No verified checkpoint generation in {folder}')
    return None, None


def save_state(torch, folder, state, previous):
    slot = 'b' if previous and previous['file'] == 'checkpoint_a.pt' else 'a'
    path = folder / f'checkpoint_{slot}.pt'
    common.atomic(path, lambda handle: torch.save(state, handle))
    meta = dict(file=path.name, sha256=common.sha(path), updates=state['updates'], context=state['context'],
                sampler=state['sampler'])
    common.save(folder / f'checkpoint_{slot}.json', meta)
    assert common.read(folder / f'checkpoint_{slot}.json') == meta
    return meta


def decoder_cfg(base, legacy, fold, arm, seed):
    cfg = dict(base, repeat=1, fold=fold, seed=seed, protocol=f'm2_d12_{arm}',
               workers=0, eval_batch=legacy['eval_batch'], max_steps=legacy[f'{arm}_horizon'])
    if arm == 'A':
        peak = legacy['A_peak_lr']
        cfg['learning_rates'] = [peak * .1, peak, peak]
    return cfg


def checked_model(folder):
    marker = folder / 'complete.json'
    if not marker.is_file():
        return None
    item = common.read(marker)
    if common.sha(folder / 'model.pt') != item['model_sha256']:
        raise OSError(f'Final model checksum changed: {folder}')
    return item


def finish_model(torch, folder, context, updates, model):
    path = folder / 'model.pt'
    common.atomic(path, lambda handle: torch.save(dict(context=context, updates=updates, model=model.state_dict()), handle))
    item = dict(updates=updates, context=context, model_sha256=common.sha(path))
    common.save(folder / 'complete.json', item)
    return item


def teacher(torch, stage1, store, base, legacy, plan, output, source_id, fold, arm, rows):
    rows = [r for r in rows if r['status'] == 'OK']
    ids = common.ids(rows)
    size, total, every = (plan[k] for k in ('teacher_batch', 'teacher_updates', 'teacher_save_every'))
    groups = len(ids) // size
    assert groups == 145 and total == 14500
    cfg = decoder_cfg(base, legacy, fold, arm, plan['teacher_seed'])
    context = dict(source=source_id, fold=fold, arm=arm, train_ids=digest(ids), config=cfg, batch=size)
    folder = output / f'F{fold}' / arm
    final = checked_model(folder)
    if final:
        assert final['context'] == context and final['updates'] == total
        return final
    stage1.seed_all(plan['teacher_seed'])
    unused, model = stage1.make_model(cfg)
    del unused
    forward = torch.compile(model, **cfg['compile'])
    optimizer, scheduler = stage1.optimizer_for(model, cfg), None
    scheduler = stage1.scheduler_for(optimizer, cfg)
    state, previous = load_state(torch, folder, context, ('model', 'optimizer', 'scheduler', 'rng', 'sampler'))
    step = 0
    if state:
        step = state['updates']
        assert 0 < step <= total and state['sampler'] == dict(epoch=step//groups, cursor=step%groups)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        stage1.restore_rng(state['rng'])
        del state
    model.train()
    started = time.monotonic()
    initial_step = step
    common.status(output, 'teacher_training', fold=fold, arm=arm, updates=step, target=total, checkpoint=previous)
    while step < total:
        epoch, cursor = divmod(step, groups)
        order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(plan['teacher_seed'] + epoch)).tolist()
        limit = min(groups, cursor + min(every - step % every, total - step))
        for batch in range(cursor, limit):
            chunk = [ids[i] for i in order[batch * size : (batch + 1) * size]]
            loss, _ = stage1.optimization_step(forward, model, store.batch(chunk), optimizer, scheduler, step, cfg)
            if not bool(torch.isfinite(loss)):
                raise ValueError(f'Non-finite teacher loss in F{fold}/{arm}, step {step}')
            step += 1
            if common.STOP:
                break
        if step % every == 0 or step == total or common.STOP:
            torch.cuda.synchronize()
            state = dict(context=context, updates=step, model=model.state_dict(),
                         optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                         rng=stage1.rng_state(), sampler=dict(epoch=step//groups, cursor=step%groups))
            previous = save_state(torch, folder, state, previous)
            del state
            elapsed = time.monotonic() - started
            common.status(output, 'teacher_training', fold=fold, arm=arm, updates=step, target=total,
                          loss=float(loss), seconds_per_update=elapsed / max(step - initial_step, 1),
                          checkpoint=previous)
        if common.STOP:
            raise InterruptedError()
    return finish_model(torch, folder, context, total, model)


def head(torch, stage1, store, plan, output, source_id, fold, rows, *,
         device='cuda', expected_updates=1720, stopped=None, heartbeat=None):
    ids = common.ids(rows)
    labels = common.labels(rows)
    size, epochs, seed = (plan[k] for k in ('head_batch', 'head_epochs', 'head_seed'))
    steps = math.ceil(len(rows) / size)
    assert steps * epochs == expected_updates
    if stopped is None:
        stopped = lambda: common.STOP
    context = dict(source=source_id, fold=fold, arm='head', train_ids=digest(ids), batch=size, seed=seed, epochs=epochs)
    folder = output / f'F{fold}' / 'head'
    final = checked_model(folder)
    if final:
        assert final['context'] == context and final['updates'] == steps * epochs
        return final
    stage1.seed_all(seed)
    model = common.head_model(torch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    weight = torch.tensor(float((~labels).sum() / labels.sum()), device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    state, previous = load_state(torch, folder, context, ('model', 'optimizer', 'rng', 'sampler'))
    epoch, cursor, updates = 1, 0, 0
    if state:
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        stage1.restore_rng(state['rng'])
        epoch, cursor = state['sampler']['epoch'], state['sampler']['cursor']
        updates = state['updates']
        assert updates == (epoch-1)*steps + math.ceil(cursor/size)
        del state
    for e in range(epoch, epochs + 1):
        if stopped():
            raise InterruptedError()
        order = np.random.default_rng(seed + e).permutation(len(rows))
        model.train()
        interrupted = False
        for i in range(cursor if e == epoch else 0, len(rows), size):
            subset = order[i:i + size]
            cls, patches = common.vectors(store.batch([ids[j] for j in subset]))
            target = torch.as_tensor(labels[subset], device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(cls, patches), target)
            if not bool(torch.isfinite(loss)):
                raise ValueError(f'Non-finite classification head loss in F{fold}, epoch {e}')
            loss.backward()
            optimizer.step()
            updates += 1
            interrupted = stopped()
            if interrupted:
                break
        sampler = (dict(epoch=e, cursor=i + size) if interrupted and i + size < len(rows)
                   else dict(epoch=e + 1, cursor=0))
        state = dict(context=context, updates=updates, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     rng=stage1.rng_state(), sampler=sampler)
        previous = save_state(torch, folder, state, previous)
        common.status(output, 'head_training', fold=fold, epoch=e, updates=updates, checkpoint=previous)
        if heartbeat is not None:
            heartbeat()
        if interrupted or stopped():
            raise InterruptedError()
    return finish_model(torch, folder, context, updates, model)


def score_images(torch, stage1, encoder, base, output, fold, models, included):
    from PIL import Image

    directory = output / f'F{fold}'
    transform = stage1.Images(DATA, [], base).transform
    decoders, classifier = {}, None
    for arm in ('A', 'B', 'head'):
        if arm not in included:
            continue
        result = models[arm]
        if arm == 'head':
            model = common.head_model(torch).cuda()
        else:
            unused, model = stage1.make_model(result['context']['config'])
            del unused
        state = torch.load(directory / arm / 'model.pt', map_location='cpu', weights_only=False)
        assert state['context'] == result['context'] and state['updates'] == result['updates']
        model.load_state_dict(state['model'])
        model.requires_grad_(False).eval()
        if arm == 'head':
            classifier = model
        else:
            decoders[arm] = model

    @torch.inference_mode()
    def observe(row):
        time_start = time.perf_counter()
        with Image.open(DATA / row['image_path']) as rgb:
            image = transform(rgb.convert('RGB'))[None].cuda()
        features = stage1.encode(encoder, image, base)
        scores = {}
        for arm, model in decoders.items():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                en, de = model(features)
            heat = stage1.anomaly_maps(en, de, base)[0].cpu().numpy().ravel()
            scores[arm] = float(np.partition(heat, -2008)[-2008:].mean(dtype=np.float32))
            if arm == 'B':
                scores['B_peak'] = float(np.partition(heat, -201)[-201:].mean(dtype=np.float32))
        if classifier:
            scores['head'] = float(classifier(*common.vectors(features)).item())
        torch.cuda.synchronize()
        if not all(math.isfinite(v) for v in scores.values()):
            raise ValueError(f'Non-finite D12 scores for {row["image_id"]}')
        return dict(**scores, ms=1000 * (time.perf_counter() - time_start))

    return observe


# 用內折結果決定外折推論要使用的校準設定。
def calibrate(rows, records, seed, model_hashes):
    labels = common.labels(rows)
    features = common.columns(records)
    group = policy.partitions(rows, seed)
    result = {}
    for name, inputs in INPUTS.items():
        if name == 'A':
            model, values, cross = None, features['A'], features['A']
        else:
            matrix = np.column_stack([features[k] for k in inputs])
            cross = np.empty(len(rows), dtype=np.float32)
            for i in range(3):
                held = group == i
                cross[held] = policy.score(matrix[held], policy.fit(matrix[~held], labels[~held]))
            model = policy.fit(matrix, labels)
            values = policy.score(matrix, model)
        point = policy.point(values, labels)
        result[name] = dict(inputs=list(inputs), model=model, threshold=point['threshold'], inner=point,
                            cross_fit=policy.point(cross, labels),
                            caps={str(cap): policy.point(values, labels, int((~labels).sum() * cap))
                                  for cap in (.005, .01, .02)})
    return dict(arms=result, weights=model_hashes, inner_ids=digest(common.ids(rows)),
                groups=dict(zip((r['group_id'] for r in rows), group.tolist())))


def latency(torch, stage1, encoder, base, output, fold, rows, models, selection, decisions):
    rng = np.random.default_rng(20261123)
    sample = {label: rng.permutation([i for i, r in enumerate(rows) if r['status'] == label])[:64].tolist()
              for label in ('OK', 'NG')}
    results = {}
    for name, arm in selection['arms'].items():
        observe = score_images(torch, stage1, encoder, base, output, fold, models, arm['inputs'])
        for i in rows[:20]:
            observe(i)
        torch.cuda.reset_peak_memory_stats()
        stats = {}
        for label, indexes in sample.items():
            if common.STOP:
                raise InterruptedError()
            times = []
            for i in indexes:
                record = observe(rows[i])
                scores = {k: np.array([record[k]], dtype=np.float32) for k in arm['inputs']}
                assert bool(policy.decide(scores, arm)[1][0]) == bool(decisions[name][i])
                times.append(record['ms'])
            stats[label] = dict(n=len(times), p50=float(np.median(times)), p95=float(np.quantile(times, .95)))
        results[name] = dict(**stats, encoder_calls=1, A_calls=1, B_calls=int('B' in arm['inputs']),
                             peak_allocated_bytes=torch.cuda.max_memory_allocated())
        del observe
    return dict(sample=sample, routes=results)


def statistics(rows, sample, fold=None):
    labels = np.array([r['ng'] for r in rows])
    routes = {a: policy.confusion(labels, [r[f'{a}_ng'] for r in rows]) for a in INPUTS}
    contrasts = {}
    for a, b in COMPARISONS:
        y = [dict(r, champion_ng=r[f'{a}_ng'], baseline_ng=r[f'{b}_ng']) for r in rows]
        item = dict(delta_f1=routes[a]['f1']-routes[b]['f1'],
                    changes={
                        k: sum(r['ng'] == expected and r['baseline_ng'] == old and r['champion_ng'] != old for r in y)
                        for k, expected, old in CHANGES
                    })
        if fold is None:
            item['paired_ci95'] = common.paired_interval(y, replicates=2000)
        contrasts[f'{a}_vs_{b}'] = item
    return dict(routes=routes, contrasts=contrasts, **sample)


def promotion(ranking, pooled, folds):
    def both_positive(key):
        return pooled['contrasts'][key]['delta_f1'] > 0 and all(
            fold['contrasts'][key]['delta_f1'] > 0 for fold in folds.values())

    recommended = 'A'
    if ranking[0] != 'A':
        for name in ranking:
            if name == 'A':
                break
            if both_positive(f'{name}_vs_A') and (
                name != 'A_B_head' or both_positive('A_B_head_vs_A_head')
            ):
                recommended = name
                break
    tentative = None
    if recommended != 'A':
        keys = [f'{recommended}_vs_A']
        if recommended == 'A_B_head':
            keys.append('A_B_head_vs_A_head')
        tentative = any(
            pooled['contrasts'][key]['paired_ci95'][0] <= 0 <= pooled['contrasts'][key]['paired_ci95'][1]
            for key in keys)
    return dict(recommended=recommended, best_pooled=ranking[0], provisional_gain=tentative)


def report(output, rows, folds, plan):
    assert len(rows) == len({r['image_id'] for r in rows}) == plan['outer_images']
    assert sum(r['ng'] for r in rows) == plan['outer_ng']
    pooled = statistics(rows, {})
    ranking = sorted(INPUTS, key=lambda k: (*policy.rank(pooled['routes'][k]),
                                           -np.mean([f['latency']['routes'][k]['NG']['p95'] for f in folds.values()])),
                     reverse=True)
    metrics = dict(primary='A_head_vs_A', secondary='A_B_head_vs_A_head', pooled=pooled, folds=folds,
                   ranking=ranking, decision=promotion(ranking, pooled, folds), independent_test_read=False)
    common.save(output / 'metrics.json', metrics)
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    common.atomic(output / 'outer_predictions.csv', lambda handle: handle.write(buffer.getvalue().encode()))
    changed = io.StringIO(newline='')
    fields = ('comparison', 'change', 'fold', 'category', 'image_id', 'group_id')
    writer = csv.DictWriter(changed, fields)
    writer.writeheader()
    for candidate, baseline in COMPARISONS:
        for row in rows:
            old, new = row[f'{baseline}_ng'], row[f'{candidate}_ng']
            if old != new:
                name = next(name for name, ng, previous in CHANGES if (ng, previous) == (row['ng'], old))
                writer.writerow(dict(comparison=f'{candidate}_vs_{baseline}', change=name,
                                     **{key: row[key] for key in fields[2:]}))
    common.atomic(output / 'changed_predictions.csv', lambda handle: handle.write(changed.getvalue().encode()))
    lines = ['# D12 NG／OK 影像分類跨切分確認', '', 'Development R1 F4／F5，共 1,704 張圖與 256 張 NG。',
             '', '| 配方 | 影像級 NG F1 | NG Recall | OK 誤判率 |',
             '| --- | ---: | ---: | ---: |']
    for name, values in pooled['routes'].items():
        lines.append(f'| {name} | {values["f1"]:.2%} | {values["recall"]:.2%} | {values["ok_fpr"]:.2%} |')
    for key in (metrics['primary'], metrics['secondary']):
        result = pooled['contrasts'][key]
        delta = result['delta_f1'] * 100
        low, high = (v * 100 for v in result['paired_ci95'])
        lines.extend(('', f'{key} 的 F1 差為 {delta:+.2f} 個百分點，成對 95% 區間 [{low:+.2f}, {high:+.2f}]。'))
    decision = metrics['decision']
    lines.extend(('', f'依同向條件建議下一輪固定影像配方為 **{decision["recommended"]}**。'))
    if decision['provisional_gain']:
        lines.append('成對 95% 區間包含零，增益暫定。')
    if decision['recommended'] != decision['best_pooled']:
        lines.append(f'合併排名最高的 {decision["best_pooled"]} 保留待確認。')
    lines.extend(('', 'Independent Test 維持封存。', ''))
    common.atomic(output / 'RESULTS.md', lambda handle: handle.write('\n'.join(lines).encode()))
    assert common.read(output / 'metrics.json') == metrics
    common.status(output, 'completed', images=len(rows), independent_test_read=False)


def run(args):
    import torch
    import stage1_model as stage1

    output = args.output
    plan, base, legacy = common.read(CONFIG), common.read(STAGE1), common.read(D5)['teacher']
    assert plan['independent_test_read'] is False and plan['folds'] == list(COUNTS)
    gpu = torch.cuda.get_device_name(0)
    assert torch.cuda.device_count() == 1 and 'L4' in gpu
    development, folds = split_tables()
    prepare_data(development, args.source, output, base, plan)
    source_id = lock_sources(output, torch, plan, base, folds, args.code_sha)
    common.status(output, 'input_verified', session='dinoyolo-d12', gpu=gpu, source_lock=source_id,
                  independent_test_read=False)
    stage1.configure_precision()
    stage1.seed_all(plan['teacher_seed'])
    encoder, probe = stage1.make_model(base)
    with torch.no_grad():
        image = stage1.Images(DATA, [folds[4]['inner_train'][0]], base)[0][0][None].cuda()
        feature = stage1.encode(encoder, image, base)
        assert tuple(feature.shape) == (1, 8, 789, 768) and bool(torch.isfinite(feature).all())
        with torch.autocast('cuda', dtype=torch.bfloat16):
            en, de = probe.eval()(feature)
        assert bool(torch.isfinite(stage1.anomaly_maps(en, de, base)).all())
    del probe, feature, image, en, de
    common.status(output, 'gpu_preflight_verified', session='dinoyolo-d12', gpu=gpu)
    needs_training = any(not (output / f'F{fold}' / arm / 'complete.json').is_file()
                         for fold in folds for arm in ('A', 'B', 'head'))
    store = None
    if needs_training:
        train = {r['image_id']: r for parts in folds.values() for r in parts['inner_train']}
        store = FeatureStore(torch, stage1, encoder, base, list(train.values()), output, source_id,
                             plan['encoder_cache_batch'])
    all_models, selections = {}, {}
    for fold, parts in folds.items():
        train_rows = parts['inner_train']
        models = {a: teacher(torch, stage1, store, base, legacy, plan, output, source_id, fold, a, train_rows)
                  for a in ('A', 'B')}
        models['head'] = head(torch, stage1, store, plan, output, source_id, fold, train_rows)
        all_models[fold] = models
        gc.collect()
        torch.cuda.empty_cache()
        folder = output / f'F{fold}'
        lock = folder / 'selection.json'
        hashes = {k: v['model_sha256'] for k, v in models.items()}
        if lock.is_file():
            selection = common.read(lock)
            assert selection['weights'] == hashes and selection['inner_ids'] == digest(common.ids(parts['inner_val']))
        else:
            observe = score_images(torch, stage1, encoder, base, output, fold, models, {'A', 'B', 'head'})
            raw = common.collect(folder / 'inner_scores.json', parts['inner_val'], observe, output,
                                 f'F{fold}_inner', plan['evaluation_save_every'])
            selection = calibrate(parts['inner_val'], raw, plan['calibration_seed'], hashes)
            common.save(lock, selection)
            del observe
        selections[fold] = selection
        common.status(output, 'selection_locked', fold=fold)
    del store
    release = {str(fold): common.sha(output / f'F{fold}' / 'selection.json') for fold in folds}
    path = output / 'provenance/outer_release.json'
    if path.exists() and common.read(path) != release:
        raise RuntimeError('Locked D12 outer release changed')
    common.save(path, release)
    common.status(output, 'outer_released', folds=list(folds))
    all_rows, details = [], {}
    for fold, parts in folds.items():
        directory = output / f'F{fold}'
        rows = parts['val']
        observe = score_images(torch, stage1, encoder, base, output, fold, all_models[fold], {'A', 'B', 'head'})
        raw = common.collect(directory / 'outer_scores.json', rows, observe, output, f'F{fold}_outer',
                             plan['evaluation_save_every'])
        del observe
        features = common.columns(raw)
        selection = selections[fold]
        results = {k: policy.decide(features, arm) for k, arm in selection['arms'].items()}
        records = [dict(fold=fold, **{k: r[k] for k in ('image_id', 'group_id', 'category', 'status')},
                        ng=r['status'] == 'NG',
                        **{f'{k}_score': float(pair[0][i]) for k, pair in results.items()},
                        **{f'{k}_ng': bool(pair[1][i]) for k, pair in results.items()})
                   for i, r in enumerate(rows)]
        latency_path = directory / 'latency.json'
        if latency_path.is_file():
            timing = common.read(latency_path)
        else:
            timing = latency(torch, stage1, encoder, base, output, fold, rows, all_models[fold], selection,
                             {k: pair[1] for k, pair in results.items()})
            common.save(latency_path, timing)
        caps = {k: {cap: policy.confusion(common.labels(rows), policy.decide(features, dict(arm, threshold=p['threshold']))[1])
                    for cap, p in arm['caps'].items()} for k, arm in selection['arms'].items()}
        details[str(fold)] = statistics(records, dict(latency=timing, caps=caps), fold=fold)
        all_rows.extend(records)
    report(output, all_rows, details, plan)


def main():
    import fcntl

    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--code-sha', required=True)
    args = parser.parse_args()
    if not os.path.ismount('/content/drive') or not args.output.resolve().is_relative_to(Path('/content/drive')):
        raise SystemExit('D12 requires mounted Drive and a persistent output path')
    signal.signal(signal.SIGTERM, common.stop)
    signal.signal(signal.SIGINT, common.stop)
    with (ROOT / 'd12-worker.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args)
        except InterruptedError:
            common.status(args.output, 'paused')
        except Exception as exc:
            common.status(args.output, 'failed', error=str(exc))
            raise


if __name__ == '__main__':
    main()
