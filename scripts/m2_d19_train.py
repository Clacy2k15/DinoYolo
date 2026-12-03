# 訓練與續跑 D19 前景分割模型，維持斷點和訓練預算一致。
"""Train and resume D19 with explicit paths, state and D5-sized optimizer groups."""

import math
import time

import torch
from torch.utils.data import DataLoader
from ultralytics.utils.torch_utils import ModelEMA

import m2_d11_run as common
from m2_d12_run import digest
from m2_d5_yolo import collate
from m2_d19_data import SegData, order_manifest, sampler_at
from m2_d19_model import install_loss, loss_schedule
from stage1_model import restore_rng, rng_state, seed_all


LOSS_NAMES = ('box_loss', 'seg_loss', 'cls_loss', 'dfl_loss', 'sem_loss')


def status(output, phase, fields):
    payload = dict(fields, independent_test_read=False)
    common.status(output, phase, **payload)


def tensor_save(path, value):
    common.atomic(path, lambda stream: torch.save(value, stream))
    return common.sha(path)


# 接續時還原訓練狀態，保留先前的更新位置和歷史紀錄。
def resume(target, context, steps):
    paths = list(target.glob('recovery_?.json'))
    manifests = []
    for path in paths:
        try:
            manifests.append(common.read(path))
        except (OSError, ValueError):
            continue
    for manifest in sorted(manifests, key=lambda item: item['generation'], reverse=True):
        assert manifest['file'] in ('recovery_a.pt', 'recovery_b.pt')
        path = target / manifest['file']
        if not path.is_file() or common.sha(path) != manifest['sha256']:
            continue
        payload = torch.load(path, map_location='cpu', weights_only=False)
        assert payload['context'] == manifest['context'] == context
        assert payload['generation'] == manifest['generation']
        assert payload['updates'] == manifest['updates'] == payload['epoch'] * steps + payload['cursor']
        return payload
    if paths:
        raise OSError('No verified D19 training checkpoint')
    return None


# 依更新步與排程位置計算學習率倍率。
def lr_factor(settings, epoch, images_done, rows, steps):
    progress = epoch + images_done / rows
    final = settings['lrf']
    factor = final + (1 - final) * (1 + math.cos(math.pi * progress / settings['schedule_epochs'])) / 2
    warmup = settings['warmup_epochs']
    return factor * max(progress / warmup, 1 / (warmup * steps)) if progress < warmup else factor


# 依指定資料流更新模型，定期保存可續跑的狀態。
def train(settings, output, rows, source, factory, assess, device, source_sha, stopped, heartbeat, *,
          job=None, dataset=SegData, configure_loss=None, selection_rank=None):
    target = output / (job if job is not None else 'F2/D19_L1_s1')
    log_path = target / 'epochs/train_log.json'
    best = target / 'selection.json'
    complete = target / 'complete.json'
    manifest = order_manifest(rows, settings)
    steps = len(manifest['sizes'])
    assert steps * settings['epochs'] == settings['optimizer_updates_budget']
    identity = dict(source_sha256=source_sha, train_ids=digest(common.ids(rows)), sampling_sha256=digest(manifest),
                    settings_sha256=digest(settings), fold=settings['fold'], teacher_seed=settings['teacher_seed'],
                    yolo_seed=settings['yolo_seed'], sampling_seed=settings['sampling_seed'], independent_test_read=False)
    if complete.is_file():
        value = common.read(complete)
        assert value['context'] == identity and value['updates'] == settings['optimizer_updates_budget']
        assert common.sha(target / value['checkpoint']) == value['checkpoint_sha256']
        return value

    model = factory()
    seed_all(settings['yolo_seed'])
    ema = ModelEMA(model)
    install_loss(model)
    if configure_loss is not None:
        configure_loss(model)
    decay, plain = [], []
    for name, parameter in model.named_parameters():
        (decay if parameter.ndim >= 2 and not name.endswith('.bias') else plain).append(parameter)
    optimizer = torch.optim.AdamW([dict(params=decay, weight_decay=settings['weight_decay']),
                                  dict(params=plain, weight_decay=0.)],
                                 lr=settings['lr0'], betas=tuple(settings['betas']), eps=settings['eps'])
    epoch0 = cursor0 = updates = generation = 0
    saved = resume(target, identity, steps)
    losses = torch.zeros(len(LOSS_NAMES), device=device, dtype=torch.float64)
    health = dict(images=0, grad_sum=0., grad_max=0., grad_count=0, peak_bytes=0, seconds=0.)
    if saved is not None:
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        ema.ema.load_state_dict(saved['ema'])
        ema.updates = saved['ema_updates']
        restore_rng(saved['rng'])
        epoch0, cursor0, updates, generation = (saved[k] for k in ('epoch', 'cursor', 'updates', 'generation'))
        assert sampler_at(rows, settings, manifest, epoch0, cursor0) == saved['sampler_state']
        losses.copy_(torch.tensor(saved['loss_sums'], device=device, dtype=losses.dtype))
        health = saved['health']
        del saved
    status(output, 'training_started', dict(fold=settings['fold'], epoch=epoch0, cursor=cursor0, optimizer_updates=updates))

    def checkpoint(epoch, cursor, seconds):
        nonlocal generation
        generation += 1
        path = target / ('recovery_a.pt' if generation % 2 else 'recovery_b.pt')
        value = dict(context=identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     ema=ema.ema.state_dict(), ema_updates=ema.updates, rng=rng_state(), epoch=epoch, cursor=cursor,
                     updates=updates, generation=generation, sampler_state=sampler_at(rows, settings, manifest, epoch, cursor),
                     schedule=dict(epoch=epoch, images_done=min(cursor * settings['effective_batch'], len(rows))),
                     health=dict(health, seconds=seconds), loss_sums=losses.tolist())
        sha = tensor_save(path, value)
        common.save(path.with_suffix('.json'), dict(file=path.name, sha256=sha, context=identity, generation=generation,
                    epoch=epoch, cursor=cursor, updates=updates, independent_test_read=False))
        heartbeat(updates)
        status(output, 'training_checkpoint', dict(epoch=epoch, cursor=cursor, optimizer_updates=updates,
               checkpoint=path.relative_to(output).as_posix(), sha256=sha))

    def evaluate(epoch):
        history = target / 'epochs' / f'{epoch:03}.json'
        if history.is_file():
            record = common.read(history)
            assert (record['context'], record['updates']) == (identity, updates)
            return
        rng = rng_state()
        try:
            points = assess(ema.ema.eval(), target, epoch, updates, identity)
            rank = ([*points['max_class_f1']['rank'], epoch] if selection_rank is None
                    else selection_rank(points, epoch))
            record = dict(epoch=epoch, updates=updates, context=identity, points=points, rank=rank,
                          independent_test_read=False)
            if not best.is_file() or rank > common.read(best)['rank']:
                path = target / f'best_ep{epoch:03}.pt'
                sha = tensor_save(path, dict(state_dict=ema.ema.state_dict(), epoch=epoch, context=identity,
                                             updates=updates, is_ema=True, independent_test_read=False))
                common.save(best, dict(record, checkpoint=path.name, checkpoint_sha256=sha))
            common.save(history, record)
        finally:
            restore_rng(rng)

    if epoch0 in settings['selection_epochs'] and cursor0 == 0:
        evaluate(epoch0)
    for epoch in range(epoch0, settings['epochs']):
        if stopped():
            raise InterruptedError('D19 stopped before the next epoch')
        loss_schedule(model.criterion, epoch)
        model.train()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        cursor = cursor0 if epoch == epoch0 else 0
        groups = manifest['epochs'][epoch]['groups']
        draws = [rows[i] for group in groups[cursor:] for i in group]
        samples = dataset(draws, source, settings, epoch)
        loaders = {'prefetch_factor': 1} if settings['workers'] else {}
        loader = DataLoader(samples, batch_size=settings['micro_batch'], shuffle=False, num_workers=settings['workers'],
                            pin_memory=device.type == 'cuda', collate_fn=collate,
                            generator=torch.Generator().manual_seed(settings['yolo_seed'] * 10000 + epoch), **loaders)
        begin = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        images_done = sum(manifest['sizes'][:cursor])
        accumulated = 0
        lr = 0.
        for batch in loader:
            target_size = manifest['sizes'][cursor]
            if accumulated == 0 and stopped():
                checkpoint(epoch, cursor, health['seconds'] + time.monotonic() - begin)
                raise InterruptedError('D19 saved a checkpoint before the next update')
            lr = settings['lr0'] * lr_factor(settings, epoch, images_done, len(rows), steps)
            for group in optimizer.param_groups:
                group['lr'] = lr
            data = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
            size = len(data['img'])
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                loss, _ = model.loss(data)
                scalar = loss.sum() / target_size
            assert torch.isfinite(scalar)
            scalar.backward()
            # E2ELoss returns both branches' weighted loss, already times batch size.
            assert loss.numel() == len(LOSS_NAMES)
            losses.add_(loss.detach().reshape_as(losses))
            accumulated += size
            health['images'] += size
            assert accumulated <= target_size
            if accumulated != target_size:
                continue
            grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            ema.update(model)
            updates += 1
            images_done += accumulated
            cursor += 1
            accumulated = 0
            health['grad_sum'] += grad
            health['grad_count'] += 1
            health['grad_max'] = max(health['grad_max'], grad)
            if device.type == 'cuda':
                health['peak_bytes'] = max(health['peak_bytes'], torch.cuda.max_memory_allocated(device))
            if cursor < steps and (updates % settings['save_every_updates'] == 0 or stopped()):
                checkpoint(epoch, cursor, health['seconds'] + time.monotonic() - begin)
                if stopped():
                    raise InterruptedError('D19 saved its latest complete optimizer group')
        assert images_done == health['images'] == len(rows) and cursor == steps and not accumulated
        detail = dict(epoch=epoch + 1, optimizer_updates=updates, images=images_done,
                      mean_loss=dict(zip(LOSS_NAMES, (losses / images_done).tolist(), strict=True)),
                      native_regression_component=model.criterion.one2many.loss_names[3],
                      o2m=model.criterion.o2m, o2o=model.criterion.o2o, lr=lr,
                      grad_max=health['grad_max'], grad_mean=health['grad_sum'] / health['grad_count'],
                      gpu_peak_bytes=health['peak_bytes'], seconds=health['seconds'] + time.monotonic() - begin)
        history = common.read(log_path)['epochs'] if log_path.is_file() else {}
        history[str(epoch + 1)] = detail
        common.save(log_path, dict(epochs=history, independent_test_read=False))
        status(output, 'epoch_health', detail)
        losses.zero_()
        health = dict(images=0, grad_sum=0., grad_max=0., grad_count=0, peak_bytes=0, seconds=0.)
        checkpoint(epoch + 1, 0, 0.)
        if stopped():
            raise InterruptedError('D19 saved the last complete epoch')
        if epoch + 1 in settings['selection_epochs']:
            evaluate(epoch + 1)
    assert updates == settings['optimizer_updates_budget']
    result = dict(common.read(best), updates=updates)
    common.save(complete, result)
    return result
