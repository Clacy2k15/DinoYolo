# 提供 D8 的設定、工作目錄、執行記錄與續跑預算檢查。
"""D8 paths and atomic bookkeeping, independent of completed experiment state."""

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from m2_d7_common import read, dump, sha, torch_save

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/m2_d8'
PLAN = ROOT / 'configs/m2_d8.json'
DESIGN = ROOT / 'B分類輪_D8_產品專屬分類特徵_8小時規劃.md'
CFG = read(PLAN)
UNIT = 'dinoyolo-m2-d8.service'
JOBS = tuple((f, s) for s in CFG['yolo_seeds'] for f in CFG['folds'])
ARMS = ('R', 'S', 'P')


class Interrupted(Exception):
    pass


class Deadline(Interrupted):
    pass


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


# 以折別和 YOLO 隨機種子區隔各工作目錄。
def context_dir(fold, seed):
    return OUT / f'contexts/F{fold}_Y{seed}'


def event(name, **fields):
    entry = dict(event=name, at_taipei=now(), **fields)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + '\n')
    print(json.dumps(entry, ensure_ascii=False), flush=True)


def used_seconds():
    clock = read(OUT / 'budget_state.json')
    elapsed = max(0., time.time() - clock['heartbeat_unix']) if clock['running'] else 0.
    return clock['used_seconds'] + elapsed


# 在已有暫停請求或使用時間達上限時，停止後續訓練步。
def guard(fitting=False):
    if (OUT / 'pause_requested.json').exists():
        raise Interrupted('explicit pause requested')
    limit = CFG['fit_cutoff_seconds' if fitting else 'total_seconds']
    if used_seconds() >= limit:
        raise Deadline(f'active time reached {limit} seconds')
