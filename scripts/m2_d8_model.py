# 重用凍結的 D5 分割幾何，將最終分類路由到對應產品。
"""Frozen D5 one-to-many geometry and product-routed final classification."""

import copy
from collections import defaultdict

import torch
from torch import nn
from torch.nn import functional as F

from m2_d8_common import CFG, ROOT, sha


# 以初始輸出為零的殘差分支微調特徵，起始行為等同原有分支。
class Adapter(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.down = nn.Conv2d(channels, width, 1)
        self.up = nn.Conv2d(width, channels, 1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return x + self.up(F.silu(self.down(x)))


class TargetCapture:
    def __call__(self, prediction, target):
        self.target = target.detach()
        return prediction.new_zeros(())


class RoutedModel:
    def __init__(self, yolo, context, parent=None, *, tables=None, adapter_width=None):
        from m2_d5_product import class_product, products

        self.yolo = yolo
        self.parent = parent if parent is not None else yolo.build_model(context['seed'], 4, initial=False)
        if parent is None:
            checkpoint = ROOT / context['checkpoint']
            assert sha(checkpoint) == context['checkpoint_sha256']
            self.parent.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=False)['state_dict'])
        self.parent.eval().requires_grad_(False)
        self.head = self.parent.model[-1]
        self.device = self.head.cv3[0][-1].weight.device
        assert not self.head.end2end and self.head.nc == 69
        if tables is None:
            labels = class_product()
            tables = [[i for i, p in enumerate(labels) if p == product] for product in range(len(products()))]
        self.tables = [torch.tensor(table, device=self.device) for table in tables]
        assert len(self.tables) == 15 and sorted(torch.cat(self.tables).tolist()) == list(range(69))
        self.inverse = []
        self.weights = []
        for table in self.tables:
            index = torch.full((69,), -1, device=self.device, dtype=torch.long)
            index[table] = torch.arange(len(table), device=self.device)
            self.inverse.append(index)
            self.weights.append([(h[-1].weight.index_select(0, table), h[-1].bias.index_select(0, table))
                                 for h in self.head.cv3])
        final = [h[-1] for h in self.head.cv3]
        assert all(isinstance(h, nn.Conv2d) and h.kernel_size == (1, 1) and h.groups == 1 for h in final)
        torch.manual_seed(20261118 + context['seed'])
        width = CFG['width'] if adapter_width is None else adapter_width
        self.shared = nn.ModuleList([Adapter(h.in_channels, width) for h in final]).to(self.device)
        self.private = nn.ModuleList([copy.deepcopy(self.shared) for _ in self.tables]).to(self.device)
        base = self.parent.init_criterion().one2many
        assert not base.overlap and base.class_weights is None
        self.criteria = {}
        for count in {69, *(len(table) for table in self.tables)}:
            criterion = copy.deepcopy(base)
            criterion.nc = criterion.assigner.num_classes = count
            criterion.bce = TargetCapture()
            self.criteria[count] = criterion
        self.cls_gain = base.hyp.cls

    # 取得分割幾何和分類塔的特徵，供不同產品分類頭重用。
    @torch.no_grad()
    def frozen(self, images):
        saved = []
        x = images
        for layer in self.parent.model[:-1]:
            if layer.f != -1:
                x = saved[layer.f] if isinstance(layer.f, int) else [x if j == -1 else saved[j] for j in layer.f]
            x = layer(x)
            saved.append(x if layer.i in self.parent.save else None)
        feats = [x if j == -1 else saved[j] for j in self.head.f]
        count = len(images)
        head = self.head
        boxes = torch.cat([branch(feat).reshape(count, 4 * head.reg_max, -1)
                           for branch, feat in zip(head.cv2, feats)], dim=-1)
        masks = torch.cat([branch(feat).reshape(count, head.nm, -1)
                           for branch, feat in zip(head.cv4, feats)], dim=-1)
        proto = head.proto(feats)
        if isinstance(proto, tuple):
            proto = proto[0]
        towers = [branch[:-1](feat) for branch, feat in zip(head.cv3, feats)]
        return dict(boxes=boxes, mask_coefficient=masks, proto=proto, feats=feats, towers=towers)

    @staticmethod
    def groups(products):
        groups = defaultdict(list)
        for i, product in enumerate(products):
            groups[int(product)].append(i)
        return groups.items()

    # 依產品類別表及共享或專屬轉接設定，計算候選類別分數。
    def logits(self, towers, product, arm):
        if arm == 'full':
            heads = [(h[-1].weight, h[-1].bias) for h in self.head.cv3]
        else:
            heads = self.weights[product]
        adapters = self.shared if arm == 'S' else self.private[product] if arm == 'P' else None
        if adapters is not None:
            towers = [adapt(tensor) for adapt, tensor in zip(adapters, towers)]
        return torch.cat([F.conv2d(feat, weight, bias).flatten(2)
                          for feat, (weight, bias) in zip(towers, heads)], dim=-1)

    def targets(self, raw, batch, ids, product, full=False):
        positions = torch.full((len(batch['img']),), -1, device=self.device, dtype=torch.long)
        positions[ids] = torch.arange(len(ids), device=self.device)
        slots = positions[batch['batch_idx'].long()]
        select = slots >= 0
        classes = batch['cls'][select].long()
        if not full:
            classes = self.inverse[product][classes]
        assert not bool((classes < 0).any())
        grouped = dict(batch_idx=slots[select], cls=classes.float(), bboxes=batch['bboxes'][select],
                       masks=batch['masks'][select])
        grouped_raw = {key: raw[key][ids] for key in ('boxes', 'mask_coefficient', 'proto')}
        grouped_raw['feats'] = [x[ids] for x in raw['feats']]
        grouped_raw['scores'] = self.logits([x[ids] for x in raw['towers']], product, 'full' if full else 'R')
        criterion = self.criteria[grouped_raw['scores'].shape[1]]
        criterion.get_assigned_targets_and_loss(grouped_raw, grouped)
        target = criterion.bce.target
        assert target.shape == grouped_raw['scores'].transpose(1, 2).shape
        return target

    def loss_pair(self, batch, arms=('S', 'P')):
        with torch.no_grad():
            raw = self.frozen(batch['img'])
            groups = [(product, ids, self.targets(raw, batch, ids, product))
                      for product, ids in self.groups(batch['training_product_id'])]
            divisor = torch.stack([target.float().sum() for _, _, target in groups]).sum().clamp_min(1.)
        sums = {arm: [] for arm in arms}
        for product, ids, target in groups:
            towers = [tx[ids] for tx in raw['towers']]
            for arm in sums:
                logits = self.logits(towers, product, arm).transpose(1, 2).float()
                sums[arm].append(F.binary_cross_entropy_with_logits(logits, target.float(), reduction='sum'))
        return {arm: torch.stack(items).sum() * self.cls_gain / divisor for arm, items in sums.items()}

    def optimizers(self):
        def build(module):
            decay = [p for name, p in module.named_parameters() if not name.endswith('bias')]
            biases = [p for name, p in module.named_parameters() if name.endswith('bias')]
            return torch.optim.AdamW([dict(params=decay, weight_decay=CFG['weight_decay']),
                                      dict(params=biases, weight_decay=0.)], lr=CFG['lr'],
                                     betas=(.9, .999), eps=1e-8)

        return dict(S=build(self.shared), P=build(self.private))

    def state(self):
        return dict(S=self.shared.state_dict(), P=self.private.state_dict())

    def restore(self, value):
        self.shared.load_state_dict(value['S'])
        self.private.load_state_dict(value['P'])

    # 把路由後的分類結果接回原始分割候選。
    @torch.no_grad()
    def predict(self, batch, arms=('R',), confidence=.001, amp=True):
        y = self.yolo
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            raw = self.frozen(batch['img'])
            boxes = self.head._get_decode_boxes(raw)
            rows = {arm: [None] * len(batch['img']) for arm in arms}
            for product, ids in self.groups(batch['product_id']):
                features = [tx[ids] for tx in raw['towers']]
                for arm in arms:
                    local = self.logits(features, product, arm).sigmoid()
                    prediction = torch.cat((boxes[ids], local, raw['mask_coefficient'][ids]), 1).float()
                    count = len(self.tables[product])
                    if arm == 'full':
                        prediction = y.restrict_scores(prediction, [product] * len(ids))
                        count = 69
                    assert prediction.shape[1] == 4 + count + self.head.nm
                    outputs = y.nms.non_max_suppression(prediction, confidence, .7, agnostic=False,
                                                        max_det=300, nc=count, max_time_img=60., end2end=False)
                    for index, item in zip(ids, outputs):
                        rows[arm][index] = item
        result = {}
        for arm, data in rows.items():
            result[arm] = []
            for index, item in enumerate(data):
                shape = batch['original_shape'][index]
                item = item.clone()
                item[:, :4] = y.ops.scale_boxes(batch['img'].shape[2:], item[:, :4], shape)
                if arm != 'full':
                    item[:, 5] = self.tables[batch['product_id'][index]][item[:, 5].long()]
                masks = y.ops.process_mask_native(raw['proto'][index].float(), item[:, 6:].float(), item[:, :4], shape)
                keep = masks.amax((-2, -1)) > 0 if len(masks) else torch.zeros(0, dtype=torch.bool, device='cuda')
                item, masks = item[keep], masks[keep]
                order = sorted(range(len(item)), key=lambda i: (-float(item[i, 4]), int(item[i, 5]), *item[i, :4].tolist()))
                if order:
                    order = torch.as_tensor(order, device='cuda')
                    item, masks = item[order], masks[order]
                result[arm].append(dict(scores=item[:, 4].cpu().numpy(), classes=item[:, 5].int().cpu().numpy(),
                                        boxes=item[:, :4].cpu().numpy(), masks=masks))
        return result
