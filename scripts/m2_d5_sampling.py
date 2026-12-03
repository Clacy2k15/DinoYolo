# 折別內均衡抽樣、順序保存與斷點後的樣本重播。
"""Fold-sized balanced streams; durable permutation and tail-group replay."""
import copy
import math
import numpy as np
from collections import Counter
from m2_d5_common import *

# 保存依折別與訓練進度建立的抽樣資料流。
class Stream:
    def __init__(self,data,state=None,*,seed=YOLO_SEED):
        self.seed=seed
        self.pools={s:[i for i,r in enumerate(data) if r['status']==s] for s in ('OK','NG')}
        self.state=copy.deepcopy(state) if state else {s:dict(round=0,cursor=0,permutation=self.permutation(s,0)) for s in self.pools}
    def permutation(self,status,round):
        return np.random.default_rng(np.random.SeedSequence([self.seed,11 if status=='NG' else 23,round])).permutation(self.pools[status]).tolist()
    def take(self,status,n):
        result=[];entry=self.state[status]
        for _ in range(n):
            if entry['cursor']==len(entry['permutation']):
                entry.update(round=entry['round']+1,cursor=0);entry['permutation']=self.permutation(status,entry['round'])
            result.append(entry['permutation'][entry['cursor']]);entry['cursor']+=1
        return result
    def group(self,cycle,index,size):
        ng=8 if size==16 else size//2+(cycle%2 if size%2 else 0)
        values=self.take('NG',ng)+self.take('OK',size-ng)
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,cycle,index,47]))
        return [values[i] for i in rng.permutation(len(values))]

def prepare():
    assert CV_FOLD in (2,3) and YOLO_SEED in (1,2,3)
    path=OUT/'sampling/manifest.json'
    if path.exists():return read(path)
    data=split(1,CV_FOLD,'inner_train');n=len(data);sizes=[min(16,n-i) for i in range(0,n,16)]
    stream=Stream(data);cycles=[]
    for cycle in range(15):
        start=copy.deepcopy(stream.state);groups=[stream.group(cycle,g,size) for g,size in enumerate(sizes)]
        order=[i for group in groups for i in group]
        counts={s:sum(data[i]['status']==s for i in order) for s in ('OK','NG')}
        cycles.append(dict(cycle=cycle,start=start,end=copy.deepcopy(stream.state),groups=groups,counts=counts,draw_ids_hash=ids_hash([data[i] for i in order])))
    value=dict(seed=YOLO_SEED,repeat=1,fold=CV_FOLD,teacher_seed=TEACHER_SEED,version='balanced_stream_dynamic_tail_v1',train_ids_hash=ids_hash(data),images_per_cycle=n,updates_per_cycle=len(sizes),sizes=sizes,cycles=cycles)
    dump(path,value);return value

# 核對已保存的抽樣狀態，接續既定的排列與位置。
def resume_state(cycle,cursor):
    manifest=prepare();data=split(1,CV_FOLD,'inner_train')
    if cycle==len(manifest['cycles']):return manifest['cycles'][-1]['end']
    entry=manifest['cycles'][cycle];stream=Stream(data,entry['start'])
    assert 0<=cursor<=len(entry['groups'])
    for g in range(cursor):assert stream.group(cycle,g,manifest['sizes'][g])==entry['groups'][g]
    return copy.deepcopy(stream.state)

def preflight():
    manifest=prepare();data=split(1,CV_FOLD,'inner_train');n=len(data)
    assert manifest['updates_per_cycle']==math.ceil(n/16)
    for cycle,entry in enumerate(manifest['cycles']):
        assert sum(map(len,entry['groups']))==n
        for g,group in enumerate(entry['groups']):
            size=len(group);expected=8 if size==16 else size//2+(cycle%2 if size%2 else 0)
            assert sum(data[i]['status']=='NG' for i in group)==expected
        for cursor in (0,73,len(entry['groups'])-1,len(entry['groups'])):
            state=readable(resume_state(cycle,cursor));stream=Stream(data,state)
            for g in range(cursor,len(entry['groups'])):assert stream.group(cycle,g,manifest['sizes'][g])==entry['groups'][g]
            assert stream.state==entry['end']
    exposures=[]
    for entry in manifest['cycles']:
        image=Counter(data[i]['image_id'] for group in entry['groups'] for i in group)
        exposures.append(dict(cycle=entry['cycle']+1,counts=entry['counts'],image_exposures=dict(image)))
    dump(OUT/'sampling/exposure_summary.json',dict(cycles=exposures,original_status_counts={s:sum(r['status']==s for r in data) for s in ('OK','NG')}))
    result=dict(passed=True,repeat=1,fold=CV_FOLD,yolo_seed=YOLO_SEED,cycles=15,draws=n,updates_per_cycle=manifest['updates_per_cycle'],tail_size=manifest['sizes'][-1],resume_cursors=[0,73,manifest['updates_per_cycle']-1,manifest['updates_per_cycle']],remaining_sequence_exact=True)
    dump(OUT/'diagnostics/sampling_preflight.json',result)

def readable(value):return json.loads(json.dumps(value))
