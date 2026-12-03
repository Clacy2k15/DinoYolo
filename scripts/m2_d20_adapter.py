# 在凍結的 L1 單前景分支上接入 D8 殘差轉接層。
"""Fit D8 residual adapters using the frozen, single-class L1 assigner."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

import m2_d11_run as common
from m2_d12_run import digest
from m2_d5_yolo import collate
from m2_d8_model import Adapter, RoutedModel, TargetCapture
from m2_d19_data import SegData, order_manifest, sampler_at
from m2_d19_stage import immutable
from m2_d19_train import resume, status, tensor_save
from stage1_model import restore_rng, rng_state, seed_all


# 沿用凍結的分割幾何，將轉接層提供的分類訊號接入候選。
class Foreground(nn.Module):
    def __init__(self, parent, settings):
        super().__init__()
        self.parent = parent.eval().requires_grad_(False)
        self.head = parent.model[-1]
        assert self.head.nc == 1 and not self.head.end2end
        finals = [branch[-1] for branch in self.head.cv3]
        assert len(finals) == 3 and all(layer.kernel_size == (1, 1) and layer.out_channels == 1 for layer in finals)
        self.device = finals[0].weight.device
        with torch.random.fork_rng(devices=[self.device] if self.device.type == 'cuda' else []):
            torch.random.default_generator.manual_seed(settings['adapter_seed'])
            self.adapters = nn.ModuleList([Adapter(layer.in_channels, settings['adapter']['width']) for layer in finals])
        self.adapters.to(self.device)
        self.criterion = parent.init_criterion().one2many
        assert self.criterion.nc == self.criterion.assigner.num_classes == 1 and not self.criterion.overlap
        self.criterion.bce = TargetCapture()

    def frozen(self, images):
        # The shared D8 path runs the frozen one-to-many towers once.
        return RoutedModel.frozen(self, images)

    def logits(self, towers, adapted):
        if adapted:
            towers = [layer(tower) for layer, tower in zip(self.adapters, towers, strict=True)]
        return torch.cat([branch[-1](value).flatten(2) for branch, value in zip(self.head.cv3, towers, strict=True)], -1)

    def components(self, batch):
        with torch.no_grad():
            raw = self.frozen(batch['img'])
            raw['scores'] = self.logits(raw['towers'], False)
            self.criterion.get_assigned_targets_and_loss(raw, batch)
            target = self.criterion.bce.target.float()
        logits = self.logits(raw['towers'], True).transpose(1, 2).float()
        assert target.shape == logits.shape
        return F.binary_cross_entropy_with_logits(logits, target, reduction='sum'), target.sum()

    @torch.inference_mode()
    def decode(self, image):
        with torch.autocast(self.device.type, dtype=getattr(self, 'inference_dtype', torch.bfloat16),
                            enabled=self.device.type == 'cuda'):
            raw = self.frozen(image)
            boxes = self.head._get_decode_boxes(raw)
            logits = self.logits(raw['towers'], True)
            prediction = torch.cat((boxes, logits.sigmoid(), raw['mask_coefficient']), 1)
        return prediction.float(), raw['proto'][0].float()


# 用固定的前景目標更新轉接層，保存可重用的權重。
def fit(settings, output, rows, source, model, parent_sha, source_sha, assess, stopped, heartbeat):
    fold, device, cfg = settings['fold'], model.device, settings['adapter']
    target = output / f'F{fold}/S_L1'
    sampling = dict(settings, epochs=cfg['cycles'])
    order = order_manifest(rows, sampling)
    steps = len(order['sizes'])
    total = steps * cfg['cycles']
    assert total == settings['adapter_updates']
    identity = dict(fold=fold, parent_sha256=parent_sha, source_sha256=source_sha,
                    sampler_sha256=digest(order), settings_sha256=digest(settings), independent_test_read=False)
    complete = target / 'complete.json'
    if complete.is_file():
        result = common.read(complete)
        assert result['context'] == identity and result['updates'] == total
        assert common.sha(target / result['checkpoint']) == result['checkpoint_sha256']
        return result

    groups = {False: [], True: []}
    for name, parameter in model.adapters.named_parameters():
        groups[name.endswith('.bias')].append(parameter)
    optimizer = torch.optim.AdamW([dict(params=groups[False], weight_decay=cfg['weight_decay']),
                                   dict(params=groups[True], weight_decay=0.)],
                                  lr=cfg['lr'], betas=tuple(settings['betas']), eps=settings['eps'])
    seed_all(settings['adapter_seed'])
    cycle0 = cursor0 = updates = generation = 0
    seen = resume(target, identity, steps)
    if seen is not None:
        model.adapters.load_state_dict(seen['adapters'])
        optimizer.load_state_dict(seen['optimizer'])
        cycle0, cursor0, updates, generation = (seen[k] for k in ('epoch', 'cursor', 'updates', 'generation'))
        assert sampler_at(rows, sampling, order, cycle0, cursor0) == seen['sampler_state']
        restore_rng(seen['rng'])
    status(output, 'adapter_training_started', dict(fold=fold, cycle=cycle0, cursor=cursor0, adapter_updates=updates))

    def checkpoint(cycle, cursor):
        nonlocal generation
        generation += 1
        path = target / ('recovery_a.pt' if generation % 2 else 'recovery_b.pt')
        sha = tensor_save(path, dict(context=identity, adapters=model.adapters.state_dict(),
                          optimizer=optimizer.state_dict(), rng=rng_state(), epoch=cycle, cursor=cursor,
                          updates=updates, generation=generation, sampler_state=sampler_at(rows, sampling, order, cycle, cursor)))
        common.save(path.with_suffix('.json'), dict(file=path.name, sha256=sha, context=identity, generation=generation,
                    epoch=cycle, cursor=cursor, updates=updates, independent_test_read=False))
        heartbeat(updates)
        status(output, 'adapter_checkpoint', dict(fold=fold, cycle=cycle, cursor=cursor, adapter_updates=updates,
               checkpoint=path.relative_to(output).as_posix(), sha256=sha))

    def evaluate(cycle):
        history = target / f'cycle_{cycle}.json'
        path = history.with_suffix('.pt')
        if history.is_file():
            result = common.read(history)
            assert result['context'] == identity and result['checkpoint_sha256'] == common.sha(path)
            return result
        if not path.is_file():
            tensor_save(path, dict(context=identity, cycle=cycle, adapters=model.adapters.state_dict(),
                                   independent_test_read=False))
        else:
            weights = torch.load(path, map_location=device, weights_only=True)
            assert weights['context'] == identity and weights['cycle'] == cycle
            assert all(torch.equal(t, weights['adapters'][k]) for k, t in model.adapters.state_dict().items())
        rng = rng_state()
        try:
            point = assess(model, target, cycle, updates, identity)
        finally:
            restore_rng(rng)
        score = point['max_class_f1']['inner']
        rank = [score['class_f1'], score['localization_f1'], -score['fp'], -cycle]
        result = dict(context=identity, cycle=cycle, checkpoint=path.name, checkpoint_sha256=common.sha(path),
                      cycle_updates=updates, points=point, rank=rank, independent_test_read=False)
        immutable(history, result)
        return result

    if cycle0 and not cursor0:
        evaluate(cycle0)
    for cycle in range(cycle0, cfg['cycles']):
        cursor = cursor0 if cycle == cycle0 else 0
        draws = [rows[i] for batch in order['epochs'][cycle]['groups'][cursor:] for i in batch]
        loader = DataLoader(SegData(draws, source, settings, cycle), batch_size=settings['micro_batch'],
                            num_workers=settings['workers'], pin_memory=device.type == 'cuda', collate_fn=collate,
                            prefetch_factor=1 if settings['workers'] else None,
                            generator=torch.Generator().manual_seed(settings['adapter_seed'] * 10000 + cycle))
        accumulated = 0
        targets = torch.zeros((), device=device)
        optimizer.zero_grad(set_to_none=True)
        for batch in loader:
            if not accumulated and stopped():
                checkpoint(cycle, cursor)
                raise InterruptedError('S_L1 saved at the next optimizer-group boundary')
            data = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                numerator, target_sum = model.components(data)
            (numerator * model.criterion.hyp.cls).backward()
            accumulated += len(data['img'])
            targets.add_(target_sum)
            assert accumulated <= order['sizes'][cursor]
            if accumulated != order['sizes'][cursor]:
                continue
            divisor = targets.clamp_min(1.)
            for parameter in model.adapters.parameters():
                parameter.grad.div_(divisor)
            torch.nn.utils.clip_grad_norm_(model.adapters.parameters(), 10., error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            cursor += 1
            updates += 1
            accumulated = 0
            targets.zero_()
            if cursor < steps and (updates % cfg['save_every_updates'] == 0 or stopped()):
                checkpoint(cycle, cursor)
                if stopped():
                    raise InterruptedError('S_L1 saved the latest complete optimizer group')
        assert cursor == steps and not accumulated
        assert all(parameter.grad is None for parameter in model.parent.parameters())
        checkpoint(cycle + 1, 0)
        if stopped():
            raise InterruptedError('S_L1 saved the latest complete cycle')
        evaluate(cycle + 1)
    assert updates == total
    selected = max((common.read(target / f'cycle_{cycle}.json') for cycle in range(1, cfg['cycles'] + 1)),
                   key=lambda item: item['rank'])
    result = dict(selected, updates=updates)
    immutable(complete, result)
    return result
