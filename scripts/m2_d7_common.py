# D7 與後續模組共用的來源驗證、切分讀取和斷點寫入工具。
"""Shared provenance and file operations for the approved M0/M1/M2 experiment."""
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import signal
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
GLOBAL_OUT=ROOT/'experiments/m2_d7'
OUT=GLOBAL_OUT
CV_FOLD=0
TEACHER_SEED=1
YOLO_SEED=0
DATA=ROOT/'datasets/MVTec-AD-FS-MultiTask'
PLAN=ROOT/'configs/m2_d7.json'
STOP_REQUESTED=False

class TrainingPaused(Exception):
    pass

class BudgetReached(Exception):
    pass

def budget_used_seconds():
    path=GLOBAL_OUT/'budget_state.json'
    if not path.exists():return 0.
    state=read(path)
    return state['used_seconds']+(max(0.,time.time()-state['heartbeat_unix']) if state.get('running') else 0.)

def budget_reached(training=False):
    return budget_used_seconds()>=read(PLAN)['budget']['compute_seconds' if training else 'total_seconds']

def budget_saved(stage,checkpoint=None,**position):
    record=dict(stage=stage,cv_fold=CV_FOLD,teacher_seed=TEACHER_SEED,yolo_seed=YOLO_SEED,checkpoint=str(Path(checkpoint).relative_to(ROOT)) if checkpoint else None,position=position,saved_at_taipei=now(),used_seconds=budget_used_seconds())
    dump(GLOBAL_OUT/'budget_checkpoint.json',record)
    event('budget_checkpoint_saved',checkpoint_record=record)
    raise BudgetReached(stage)

def install_pause_handlers():
    def request_stop(signum,frame):
        global STOP_REQUESTED
        STOP_REQUESTED=True
    signal.signal(signal.SIGTERM,request_stop)
    signal.signal(signal.SIGINT,request_stop)

def pause_requested():
    return STOP_REQUESTED or (GLOBAL_OUT/'pause_requested.json').exists()

def pause_saved(stage,checkpoint=None,**position):
    record=dict(stage=stage,cv_fold=CV_FOLD,teacher_seed=TEACHER_SEED,yolo_seed=YOLO_SEED,checkpoint=str(Path(checkpoint).relative_to(ROOT)) if checkpoint else None,position=position,saved_at_taipei=now(),plan_sha256=sha(PLAN))
    dump(GLOBAL_OUT/'pause_checkpoint.json',record)
    event('paused',pause_checkpoint=record)
    raise TrainingPaused(stage)

def now():
    return datetime.now(ZoneInfo('Asia/Taipei')).isoformat()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(8*1024**2), b''):
            h.update(part)
    return h.hexdigest()

def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

# 從已保存的資料清單取得指定折別的切分。
def split(repeat, fold, role):
    assert repeat==1 and fold in (2,3) and (not CV_FOLD or fold==CV_FOLD), 'D7 fold/seed scope mismatch'
    assert role in ('inner_train', 'inner_val', 'train', 'val')
    result = rows(DATA / f'splits/cv/repeat_{repeat}/fold_{fold}_{role}.csv')
    development = {r['image_id'] for r in rows(DATA / 'splits/development.csv')}
    assert all(r['image_id'] in development for r in result), 'Independent Test is sealed'
    return result

def ids_hash(data):
    return signature([r['image_id'] for r in data])

def run_id(repeat, fold):
    return f'R{repeat}_F{fold}_T{TEACHER_SEED}'

def event(stage, **kw):
    record = dict(stage=stage,pid=os.getpid(),at_taipei=now(),cv_fold=CV_FOLD,teacher_seed=TEACHER_SEED,yolo_seed=YOLO_SEED);record.update(kw)
    dump(GLOBAL_OUT/'status.json', record)
    with (GLOBAL_OUT/'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)

# 透過暫存檔更新張量檔，避免留下一個半寫入的正式斷點。
def torch_save(path, value):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    torch.save(value, temp)
    os.replace(temp, path)

# 對照鎖檔檢查上游資產的雜湊。
def assert_source_lock():
    lock=read(GLOBAL_OUT/'provenance/source_lock.json')
    for rel,expected in lock['hashes'].items():assert sha(ROOT/rel)==expected,'D7 source changed: '+rel
    return lock
