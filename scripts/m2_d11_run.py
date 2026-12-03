# D11 影像級分類頭的訓練、批次大小為一的推論評估及成果彙整。
"""D11 image classifier training and batch-one evaluation on Colab."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import signal
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

import m2_d11_policy as policy


ROOT = Path(__file__).resolve().parents[1]
DATA_NAME = 'MVTec-AD-FS-MultiTask'
SEED = 20261123
EPOCHS = (5, 10, 20)
ROLES = ('inner_train', 'inner_val', 'val')
COUNTS = {2: ((2737, 416), (685, 103), (856, 130)), 3: ((2733, 413), (686, 104), (859, 132))}
STOP = False


def stop(*_):
    global STOP
    STOP = True


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.')
    try:
        with os.fdopen(fd, 'wb') as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def save(path, value):
    atomic(path, lambda handle: handle.write(json.dumps(value, allow_nan=False, ensure_ascii=False).encode()))


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def ids(rows):
    return [r['image_id'] for r in rows]


def labels(rows):
    return np.array([r['status'] == 'NG' for r in rows])


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def splits(data):
    dev = {r['image_id']: r for r in read_rows(data/'splits/development.csv')}
    roles = {}
    for fold, counts in COUNTS.items():
        roles[fold] = {}
        groups = set()
        for role, expected in zip(ROLES, counts):
            path = data/f'splits/cv/repeat_1/fold_{fold}_{role}.csv'
            rows = read_rows(path)
            assert (len(rows), int(labels(rows).sum())) == expected
            keys = ('image_path', 'status', 'category', 'group_id')
            assert len(set(ids(rows))) == len(rows)
            assert all(all(r[k] == dev[r['image_id']][k] for k in keys) for r in rows)
            assert all(Path(r['image_path']).parts[0] == 'images' and '..' not in Path(r['image_path']).parts for r in rows)
            current = {r['group_id'] for r in rows}
            assert not groups & current
            groups.update(current)
            roles[fold][role] = rows
    assert not {r['group_id'] for r in roles[2]['val']} & {r['group_id'] for r in roles[3]['val']}
    return roles


def status(output, stage, **data):
    record = dict(stage=stage, at=datetime.now(timezone(timedelta(hours=8))).isoformat(), **data)
    save(output/'status.json', record)
    print(json.dumps(record, ensure_ascii=False), flush=True)


def collect(path, rows, observe, output, stage, block=32):
    done = read(path) if path.exists() else []
    if [r['image_id'] for r in done] != ids(rows)[:len(done)] or len(done) > len(rows):
        raise ValueError(f'Checkpoint is not a prefix of {stage}')
    for offset in range(len(done), len(rows), block):
        if STOP:
            raise InterruptedError()
        for row in rows[offset:offset+block]:
            done.append(dict(image_id=row['image_id'], **observe(row)))
            if STOP:
                break
        save(path, done)
        status(output, stage, saved=len(done), total=len(rows))
        if STOP:
            raise InterruptedError()
    return done


def wait_image(path, output):
    until = time.monotonic()+600
    progress = output/'provenance/restore/progress.json'
    while not path.is_file():
        if STOP:
            raise InterruptedError()
        if (not progress.is_file() or read(progress)['stage'] in ('failed', 'completed')
                or time.monotonic() >= until):
            raise FileNotFoundError(path)
        time.sleep(2)


def materialize(data, source_data, row, output):
    relative = row['image_path']
    target = data/relative
    if target.is_file():
        return target
    source = source_data/relative
    wait_image(source, output)
    with source.open('rb') as stream:
        atomic(target, lambda handle: shutil.copyfileobj(stream, handle))
    return target


def local_copy(source, target):
    size = source.stat().st_size
    if not target.is_file() or target.stat().st_size != size:
        with source.open('rb') as stream:
            atomic(target, lambda handle: shutil.copyfileobj(stream, handle, length=8*2**20))
    return target


# 讀取影像、切分資訊及凍結權重前，先核對來源身分和雜湊。
def verify_sources(project, data, roles, allow_missing_b):
    cfg_path = ROOT/'configs/stage1_repeat1_fold1_seed1.json'
    cfg = read(cfg_path)
    weight = ROOT/cfg['weight']
    if sha(weight) != cfg['weight_sha256']:
        raise ValueError('DINOv3 source hash mismatch')
    artifacts = ROOT/'artifacts/m2_d5_report_20261117/experiments/m2_d5'
    live = project/'experiments/m2_d5'
    sources = {}
    for fold in roles:
        rid = f'R1_F{fold}_T1'
        context = live/'contexts'/rid
        items = {}
        for decoder in ('A', 'B'):
            lock_path = artifacts/f'contexts/{rid}/inner/{rid}/{decoder}_locked.json'
            if not lock_path.is_file():
                lock_path = context/f'inner/{rid}/{decoder}_locked.json'
            lock = read(lock_path)
            assert (lock['run'], lock['source'], lock['seed']) == (rid, decoder, 1)
            # The original D5 digest is the SHA-256 of a compact JSON list of image IDs.
            train = ids([r for r in roles[fold]['inner_train'] if r['status'] == 'OK'])
            digest = hashlib.sha256(json.dumps(train, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            assert lock['context']['train_ids'] == digest, (rid, decoder)
            cfg_used = lock['context']['config']
            assert cfg_used['weight_sha256'] == cfg['weight_sha256']
            assert cfg_used['target_layers'] == cfg['target_layers']
            assert cfg_used['input_size'] == 448
            path = project/lock['checkpoint']
            recovery = decoder == 'B' and lock['selection']['step'] != 14500
            if recovery:
                assert fold == 2
                path = context/'runtime/teacher_B_latest.pt'
                if not path.is_file() and allow_missing_b:
                    items['B'] = None
                    continue
            staged = local_copy(path, Path('/content/d11-decoder-cache')/f'F{fold}_{decoder}.pt')
            checksum = sha(staged)
            if not recovery and checksum != lock['checkpoint_sha256']:
                raise ValueError(f'D5 checkpoint SHA-256 mismatch: {path}')
            if recovery:
                journal = project.parent/'provenance/restore/files.jsonl'
                if journal.is_file():
                    records = [json.loads(line) for line in journal.open(encoding='utf-8') if line.endswith('\n')]
                    restored = next(record for record in records if record['path'] == path.relative_to(project).as_posix())
                    assert checksum == restored['sha256']
                elif checksum != sha(path):
                    raise ValueError(f'D5 recovery checkpoint changed: {path}')
            items[decoder] = dict(path=str(path), staged=str(staged), sha256=checksum,
                                  recovery=recovery, context=lock['context'],
                                  threshold=lock['selection'].get('image', {}).get('threshold'))
        sources[str(fold)] = items
    files = sorted({
        *(ROOT/'scripts').glob('m2_d11_*.py'), ROOT/'scripts/stage1_model.py', cfg_path,
        *(ROOT/'vendor/Dinomaly2').rglob('*.py'), data/'splits/development.csv',
        *(data/f'splits/cv/repeat_1/fold_{fold}_{role}.csv' for fold in roles for role in ROLES)
    })
    return cfg, dict(files={str(p): sha(p) for p in files}, sources=sources, pretrained=cfg['weight_sha256'],
                     independent_test_read=False, seed=SEED)


# 建立重用 DINO 特徵的影像分類頭，供訓練與凍結推論共用。
def head_model(torch):
    nn = torch.nn

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.cls = nn.Linear(768, 1)
            self.patch = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 64), nn.GELU(),
                                       nn.Dropout(0.1), nn.Linear(64, 1))
            self.combine = nn.Linear(3, 1)

        def forward(self, cls, patches):
            whole = self.cls(cls.float())
            local = self.patch(patches.float()).squeeze(-1).topk(8, dim=-1).values.mean(-1)
            return self.combine(torch.cat((whole, local), dim=1)).squeeze(1)

    return Classifier()


def vectors(features):
    return features[:, -1, 0, :], features[:, [3, 7], 5:, :]


# 準備分類頭所需的特徵，避免在每個訓練步重複編碼原圖。
def training_features(torch, stage1, encoder, cfg, project, data, fold, rows, output):
    index = project/'experiments/m2_d5/provenance/feature_index.json'
    if index.is_file():
        entries = read(index)['sources']
        locations = {image: (entry, i) for entry in entries for i, image in enumerate(entry['ids'])}
        all_paths = {locations[image][0]['path'] for image in ids(rows) if image in locations}
        if set(ids(rows)) <= locations.keys() and all((project/path).is_file() for path in all_paths):
            tensors = {}
            for entry in entries:
                if entry['path'] not in all_paths:
                    continue
                path = local_copy(project/entry['path'], Path('/content/d11-feature-cache/upstream')/entry['path'])
                if sha(path) != entry['sha256']:
                    raise ValueError(f'Feature cache SHA-256 mismatch: {path}')
                tensor = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
                assert tensor.shape == (len(entry['ids']), 8, 789, 768) and tensor.dtype == torch.bfloat16
                tensors[entry['path']] = tensor

            def get_cached(indexes):
                # Gather only the tokens needed by the classifier, in manifest order.
                samples = [locations[rows[i]['image_id']] for i in indexes]
                cls, patches = zip(*(vectors(tensors[e['path']][j:j+1]) for e, j in samples))
                return torch.cat(cls), torch.cat(patches)

            return get_cached

    # Store the feature batches on Drive when an original D5 cache is unavailable.
    dataset = stage1.Images(data, rows, cfg)
    feature_dir = output/f'F{fold}/features'
    local = Path('/content/d11-feature-cache')/f'F{fold}'
    local.mkdir(parents=True, exist_ok=True)
    batch = 32
    for start in range(0, len(rows), batch):
        target = feature_dir/f'{start:05d}.pt'
        copy = local/target.name
        if STOP:
            raise InterruptedError()
        if not target.exists():
            indexes = range(start, min(start+batch, len(rows)))
            for i in indexes:
                materialize(data, project/'datasets'/DATA_NAME, rows[i], output)
            images = torch.stack([dataset[i][0] for i in indexes]).cuda()
            cls, patches = vectors(stage1.encode(encoder, images, cfg))
            record = dict(ids=ids(rows[start:start+batch]), cls=cls.cpu(), patches=patches.cpu())
            atomic(target, lambda handle: torch.save(record, handle))
            status(output, f'F{fold}_training_features', saved=min(start+batch, len(rows)), total=len(rows))
        if not copy.exists() or copy.stat().st_size != target.stat().st_size:
            with target.open('rb') as input_file:
                atomic(copy, lambda handle: shutil.copyfileobj(input_file, handle))
    blocks = {}
    for start in range(0, len(rows), batch):
        value = torch.load(local/f'{start:05d}.pt', weights_only=True, map_location='cpu', mmap=True)
        assert value['ids'] == ids(rows[start:start+batch])
        blocks[start] = value

    def get_generated(indexes):
        samples = []
        for i in indexes:
            start, pos = i-i%batch, i%batch
            samples.append((blocks[start]['cls'][pos], blocks[start]['patches'][pos]))
        cls, patches = zip(*samples)
        return torch.stack(cls), torch.stack(patches)

    return get_generated


def fit_head(torch, stage1, rows, get_features, folder, output):
    cls_path = folder/'cls.json'
    y = labels(rows)
    if not cls_path.exists():
        cls = torch.cat([get_features(range(i, min(i+32, len(rows))))[0].float()
                         for i in range(0, len(rows), 32)])
        save(cls_path, policy.fit(cls.numpy(), y, balanced=True))
    stage1.seed_all(SEED)
    model = head_model(torch).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((~y).sum()/y.sum()), device='cuda'))
    state_path = folder/'head_latest.pt'
    epoch, cursor = 1, 0
    if state_path.exists():
        state = torch.load(state_path, map_location='cpu', weights_only=False)
        assert state['ids'] == ids(rows)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        stage1.restore_rng(state['rng'])
        epoch, cursor = state['epoch'], state['cursor']
        status(output, f'{folder.name}_head_resume', epoch=epoch, cursor=cursor)
    for e in range(epoch, EPOCHS[-1]+1):
        order = np.random.default_rng(SEED+e).permutation(len(rows))
        model.train()
        for i in range(cursor if e == epoch else 0, len(rows), 32):
            subset = order[i:i+32]
            cls, patches = get_features(subset)
            weights = torch.as_tensor(y[subset], device='cuda', dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(cls.cuda(), patches.cuda()), weights)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite classifier loss')
            loss.backward()
            optimizer.step()
            if STOP:
                state = dict(ids=ids(rows), model=model.state_dict(), optimizer=optimizer.state_dict(),
                             rng=stage1.rng_state(), epoch=e, cursor=min(i+32, len(rows)))
                atomic(state_path, lambda handle: torch.save(state, handle))
                raise InterruptedError()
        if e in EPOCHS:
            atomic(folder/f'head_{e}.pt', lambda handle: torch.save(model.state_dict(), handle))
        state = dict(ids=ids(rows), model=model.state_dict(), optimizer=optimizer.state_dict(),
                     rng=stage1.rng_state(), epoch=e+1, cursor=0)
        atomic(state_path, lambda handle: torch.save(state, handle))
        # Read through Drive before treating the checkpoint as durable.
        assert torch.load(state_path, map_location='cpu', weights_only=False)['epoch'] == e+1
        status(output, f'{folder.name}_head_train', epoch=e, total_epochs=EPOCHS[-1])


def observe_factory(torch, stage1, encoder, cfg, data, source_data, sources, folder, heads=True, needed=None):
    from PIL import Image

    needed = set(needed or ('A', 'B', 'CLS', *(f'head_{e}' for e in EPOCHS)))
    transform = stage1.Images(data, [], cfg).transform
    decoders = {}
    for name, source in sources.items():
        if source is None or name not in needed:
            continue
        model_encoder, decoder = stage1.make_model(source['context']['config'])
        del model_encoder
        saved = torch.load(source['staged'], map_location='cpu', weights_only=False)
        assert saved['step'] == 14500 and saved['context'] == source['context']
        decoder.load_state_dict(saved['model'])
        decoders[name] = decoder.requires_grad_(False).eval()
    cls_model = read(folder/'cls.json') if heads and 'CLS' in needed else None
    classifiers = {}
    if heads:
        for epoch in EPOCHS:
            name = f'head_{epoch}'
            if name in needed:
                model = head_model(torch).cuda()
                model.load_state_dict(torch.load(folder/f'{name}.pt', weights_only=True, map_location='cpu'))
                classifiers[name] = model.eval()

    @torch.inference_mode()
    def observe(row):
        path = materialize(data, source_data, row, folder.parent)
        started = time.perf_counter()
        with Image.open(path) as rgb:
            image = transform(rgb.convert('RGB'))[None].cuda()
        features = stage1.encode(encoder, image, cfg)
        values = {}
        for name, decoder in decoders.items():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                en, de = decoder(features)
            heat = stage1.anomaly_maps(en, de, cfg)[0].cpu().numpy().ravel()
            values[name] = float(np.partition(heat, -2008)[-2008:].mean(dtype=np.float32))
            if name == 'B':
                values['B_peak'] = float(np.partition(heat, -201)[-201:].mean(dtype=np.float32))
        if cls_model or classifiers:
            cls, patches = vectors(features)
            if cls_model:
                values['CLS'] = float(policy.score(cls.float().cpu().numpy(), cls_model)[0])
            for name, classifier in classifiers.items():
                values[name] = float(classifier(cls, patches).item())
        torch.cuda.synchronize()
        return dict(**values, ms=1000*(time.perf_counter()-started))

    return observe


def columns(records):
    return {k: np.asarray([r[k] for r in records], dtype=np.float32)
            for k in records[0] if k not in ('image_id', 'ms')}


def paired_interval(rows, replicates=2000):
    rng = np.random.default_rng(SEED)
    strata = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        strata[(r['fold'], r['category'], r['status'])][r['group_id']].append(i)
    groups = [list(value.values()) for value in strata.values()]
    arrays = [np.array([r[key] for r in rows]) for key in ('ng', 'champion_ng', 'baseline_ng')]
    deltas = []
    for _ in range(replicates):
        idx = [i for unit in groups for g in rng.integers(0, len(unit), len(unit)) for i in unit[g]]
        y, champion, baseline = [x[idx] for x in arrays]
        deltas.append(policy.confusion(y, champion)['f1']-policy.confusion(y, baseline)['f1'])
    return np.quantile(deltas, [0.025, 0.975]).tolist()


def report(output, all_rows, summaries, b_complete):
    y = [r['ng'] for r in all_rows]
    champion = policy.confusion(y, [r['champion_ng'] for r in all_rows])
    baseline = policy.confusion(y, [r['baseline_ng'] for r in all_rows])
    delta = champion['f1']-baseline['f1']
    same_direction = all(s['delta_f1'] >= 0 for s in summaries.values())
    decision = ('partial_missing_B' if not b_complete else 'advance_champion' if delta > 0 and same_direction
                else 'confirm_on_other_development_folds' if delta > 0 else 'retain_A')
    error_changes = dict(
        rescued_ng=sum(r['ng'] and r['champion_ng'] and not r['baseline_ng'] for r in all_rows),
        new_ng_misses=sum(r['ng'] and not r['champion_ng'] and r['baseline_ng'] for r in all_rows),
        new_ok_false_alarms=sum(not r['ng'] and r['champion_ng'] and not r['baseline_ng'] for r in all_rows),
        rescued_ok=sum(not r['ng'] and not r['champion_ng'] and r['baseline_ng'] for r in all_rows))
    metrics = dict(folds=summaries, champion=champion, baseline=baseline, delta_f1=delta,
                   paired_ci95=paired_interval(all_rows), decision=decision, error_changes=error_changes,
                   independent_test_read=False)
    save(output/'metrics.json', metrics)
    lines = ['# D11 NG／OK 影像分類結果', '', f'合併 outer A gate F1 {baseline["f1"]:.2%}，'
             f'inner 選定方案 {champion["f1"]:.2%}。', '', f'判定 {decision}', '',
             '| Fold | Inner 選定方案 | A F1 | 方案 F1 | NG p95 ms／OK p95 ms |',
             '| --- | --- | ---: | ---: | ---: |']
    for fold, row in summaries.items():
        lines.append(f'| {fold} | {row["champion_name"]} | {row["baseline"]["f1"]:.2%} | '
                     f'{row["champion"]["f1"]:.2%} | {row["latency"]["NG"]["p95"]:.1f}／'
                     f'{row["latency"]["OK"]["p95"]:.1f} |')
    lines.extend(['', f'救回 NG {error_changes["rescued_ng"]} 張，新增漏檢 {error_changes["new_ng_misses"]} 張，'
                  f'新增正常圖誤判 {error_changes["new_ok_false_alarms"]} 張。', '',
                  'Independent Test 封存。逐圖計數與成對區間見同目錄。', ''])
    atomic(output/'RESULTS.md', lambda handle: handle.write('\n'.join(lines).encode()))
    from io import StringIO
    out = StringIO(newline='')
    writer = csv.DictWriter(out, list(all_rows[0]))
    writer.writeheader()
    writer.writerows(all_rows)
    atomic(output/'outer_predictions.csv', lambda handle: handle.write(out.getvalue().encode()))


# 依各折別執行來源準備、訓練、內折評估及外折回放。
def run(args):
    import torch
    import stage1_model as stage1

    output, project, data = args.output.resolve(), args.project.resolve(), args.data.resolve()
    source_data = project/'datasets'/DATA_NAME
    gpu = torch.cuda.get_device_name(0)
    if 'L4' not in gpu or torch.cuda.device_count() != 1:
        raise RuntimeError(f'D11 expects a single NVIDIA L4, observed {gpu}')
    roles = splits(data)
    cfg, lock = verify_sources(project, data, roles, args.allow_missing_b)
    guard = output/'provenance/source_lock.json'
    if guard.exists():
        if read(guard) != lock:
            raise ValueError('D11 source lock changed. Use the original inputs to resume.')
    else:
        save(guard, lock)
    status(output, 'preflight_passed', gpu=gpu, colab_session=args.session, colab_account=args.account,
           torch=torch.__version__, B_available={f: bool(v['B']) for f, v in lock['sources'].items()})
    stage1.configure_precision()
    encoder, unused = stage1.make_model(cfg)
    del unused
    if args.preflight:
        for fold, split in roles.items():
            observe = observe_factory(torch, stage1, encoder, cfg, data, source_data, lock['sources'][str(fold)],
                                      output/f'F{fold}', heads=False)
            first = next((r for r in split['inner_val'] if (source_data/r['image_path']).is_file()),
                         split['inner_val'][0])
            values = observe(first)
            if not all(np.isfinite(value) for value in values.values()):
                raise ValueError(f'Non-finite preflight scores for F{fold}')
            del observe
        status(output, 'preflight_batch_one_verified', gpu=gpu, colab_session=args.session, colab_account=args.account)
        return
    for fold, split in roles.items():
        folder = output/f'F{fold}'
        locked = folder/'selection.json'
        if locked.exists():
            continue
        sources = lock['sources'][str(fold)]
        # The fixed-weight arm runs first. Its evidence survives a disconnect.
        observe = observe_factory(torch, stage1, encoder, cfg, data, source_data, sources, folder, heads=False)
        heat = collect(folder/'inner_heat.json', split['inner_val'], observe, output, f'F{fold}_inner_heat')
        del observe
        dataset = training_features(torch, stage1, encoder, cfg, project, data, fold, split['inner_train'], output)
        fit_head(torch, stage1, split['inner_train'], dataset, folder, output)
        del dataset
        observe = observe_factory(torch, stage1, encoder, cfg, data, source_data, sources, folder,
                                  needed={'CLS', *(f'head_{e}' for e in EPOCHS)})
        head = collect(folder/'inner_head.json', split['inner_val'], observe, output, f'F{fold}_inner_head')
        del observe
        assert [r['image_id'] for r in heat] == [r['image_id'] for r in head] == ids(split['inner_val'])
        selection = policy.select(split['inner_val'], columns(heat) | columns(head), sources['A']['threshold'], SEED)
        selection['head_sha256'] = {name: sha(folder/name) for name in ('cls.json', *(f'head_{e}.pt' for e in EPOCHS))}
        save(locked, selection)
        status(output, f'F{fold}_selection_locked', champion=selection['champion'])
    selections = {fold: read(output/f'F{fold}/selection.json') for fold in roles}
    for fold, selection in selections.items():
        for name, checksum in selection['head_sha256'].items():
            if sha(output/f'F{fold}'/name) != checksum:
                raise ValueError(f'Locked F{fold} classifier changed: {name}')
    release = {str(fold): sha(output/f'F{fold}/selection.json') for fold in roles}
    release_path = output/'provenance/outer_release.json'
    if release_path.exists() and read(release_path) != release:
        raise ValueError('Outer release lock changed')
    save(release_path, release)
    summaries, all_rows = {}, []
    for fold, split in roles.items():
        folder = output/f'F{fold}'
        sources = lock['sources'][str(fold)]
        args_for_observe = (torch, stage1, encoder, cfg, data, source_data, sources, folder)
        choice = selections[fold]
        winner = choice['arms'][choice['champion']]
        observe = observe_factory(*args_for_observe)
        records = collect(folder/'outer_scores.json', split['val'], observe, output, f'F{fold}_outer')
        del observe
        features = columns(records)
        rows = split['val']
        y = labels(rows)
        candidates = {name: policy.confusion(y, policy.decide(features, arm)[1]) for name, arm in choice['arms'].items()}
        base, best = candidates['A_legacy'], candidates[choice['champion']]
        caps = {name: {p: policy.confusion(y, policy.decide(features, dict(arm, threshold=point['threshold']))[1])
                       for p, point in arm.get('caps', {}).items()} for name, arm in choice['arms'].items()}
        baseline_score, baseline = policy.decide(features, choice['arms']['A_legacy'])
        champion_score, champion = policy.decide(features, winner)
        all_rows.extend(dict(fold=fold, image_id=r['image_id'], group_id=r['group_id'], category=r['category'],
                             status=r['status'], ng=bool(y[i]), baseline_score=float(baseline_score[i]),
                             baseline_ng=bool(baseline[i]), champion_score=float(champion_score[i]),
                             champion_ng=bool(champion[i])) for i, r in enumerate(rows))
        needed = set(winner['inputs'])
        latency_observe = observe_factory(*args_for_observe, needed=needed)
        for r in rows[:20]:
            latency_observe(r)
        torch.cuda.reset_peak_memory_stats()
        latency = {}
        for label in ('OK', 'NG'):
            if STOP:
                raise InterruptedError()
            sample = [(i, r) for i, r in enumerate(rows) if r['status'] == label][:64]
            times = []
            for i, r in sample:
                if STOP:
                    raise InterruptedError()
                measured = latency_observe(r)
                live = {key: np.array([measured[key]], dtype=np.float32) for key in needed}
                assert policy.decide(live, winner)[1][0] == champion[i]
                times.append(measured['ms'])
            latency[label] = dict(n=len(times), p50=float(np.median(times)), p95=float(np.quantile(times, .95)))
        summaries[str(fold)] = dict(champion_name=choice['champion'], champion=best, baseline=base,
                                    delta_f1=best['f1']-base['f1'], all_arms=candidates, caps=caps,
                                    latency=latency, encoder_calls=1, A_calls=int('A' in needed),
                                    B_calls=int('B' in needed), peak_gpu_bytes=torch.cuda.max_memory_allocated())
        del latency_observe
    report(output, all_rows, summaries, all(v['B'] for v in lock['sources'].values()))
    assert read(output/'metrics.json')['independent_test_read'] is False
    status(output, 'completed', images=len(all_rows))


def main():
    import fcntl

    parser = argparse.ArgumentParser()
    for name in ('project', 'data', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--session', required=True)
    parser.add_argument('--account', required=True)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--allow-missing-b', action='store_true')
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if not args.output.resolve().is_relative_to(Path('/content/drive')) or not os.path.ismount('/content/drive'):
        raise SystemExit('D11 requires a mounted Drive and a persistent output directory')
    args.output.mkdir(parents=True, exist_ok=True)
    with Path('/content/.dinoyolo-d11.worker.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args)
        except InterruptedError:
            status(args.output, 'paused')
        except Exception as exc:
            status(args.output, 'failed', error=str(exc))
            raise


if __name__ == '__main__':
    main()
