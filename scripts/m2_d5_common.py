# D5 延用的資料切分、雜湊、訓練預算及檔案保存工具。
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
GLOBAL_OUT = ROOT / 'experiments/m2_d5'
CV_FOLD=int(os.environ.get('D5_FOLD','0'))
TEACHER_SEED=1
assert CV_FOLD in (0,2,3)
RID=f'R1_F{CV_FOLD}_T{TEACHER_SEED}'
CONTEXT_OUT=GLOBAL_OUT/'contexts'/RID if CV_FOLD else GLOBAL_OUT
YOLO_SEED = int(os.environ.get('D5_YOLO_SEED','0'))
assert YOLO_SEED in (0,1,2,3)
OUT = CONTEXT_OUT/'seeds'/f'Y{YOLO_SEED}' if YOLO_SEED else CONTEXT_OUT
DATA = ROOT / 'datasets/MVTec-AD-FS-MultiTask'
PLAN = ROOT / 'configs/m2_d5.json'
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
    spec=read(PLAN).get('budget',{})
    return bool(spec) and budget_used_seconds()>=spec['training_seconds' if training else 'total_seconds']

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

# 先寫入暫存檔，再替換正式檔案，降低中斷造成半份 JSON 的機會。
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

def split(repeat, fold, role):
    assert repeat==1 and fold in (2,3) and (not CV_FOLD or fold==CV_FOLD), 'D5 fold/seed scope mismatch'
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

# 完成張量檔案寫入後才發布斷點的正式路徑。
def torch_save(path, value):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    torch.save(value, temp)
    os.replace(temp, path)

# 逐一核對來源鎖定清單中的檔案摘要。
def assert_source_lock():
    lock = read(GLOBAL_OUT/'provenance/source_lock.json')
    for rel, expected in lock['hashes'].items():
        assert sha(ROOT/rel) == expected, f'Source changed after locking: {rel}'
    inputs=GLOBAL_OUT/'provenance/student_inputs_lock.json'
    if inputs.exists():
        for rel,expected in read(inputs)['hashes'].items():assert sha(ROOT/rel)==expected,'Student input changed: '+rel
    return lock

def install_vendor_path():
    import sys
    sys.path.insert(0, str(ROOT/'.vendor_m2_phase1'))
    os.environ.setdefault('YOLO_CONFIG_DIR', str(OUT/'runtime/ultralytics'))
    os.environ.setdefault('YOLO_AUTOINSTALL', 'false')

def optimizer_state_to_device(optimizer, device):
    import torch
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)

def charge_updates(kind,key,count):
    """Durable conservative accounting includes reservations lost to Spot replay."""
    location=GLOBAL_OUT/'costs/update_reservations.json'
    value=read(location) if location.exists() else {}
    name=kind+':'+RID+':Y'+str(YOLO_SEED)+':'+key
    value[name]=value.get(name,0)+count
    dump(location,value)
