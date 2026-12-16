"""Shared single-model runner used by Windows and Colab."""
from pathlib import Path
from contextlib import contextmanager
import argparse
import csv
import gc
import json
import os
import shutil
import time
import cv2
import numpy as np
import torch
from PIL import Image
from device import DEVICE, MODEL_DIR, gpu, native
from dinoyolo_candidates import decode

EXT = {".png",".jpg",".jpeg",".tif",".tiff",".bmp",".webp"}
MODELS = {"D542":"最終版", "D452":"未優化版"}
ALIASES = {"fast":"D542", "original":"D452"}
ERROR_LABELS = {"image":"圖片異常", "oom":"顯存不足", "model":"模型錯誤", "upload":"上傳略過"}


class ImageInputError(ValueError):
    """Raised when an input image cannot be opened, decoded, or exceeds size limits."""


def classify_error(exc):
    raw = str(exc).strip() or exc.__class__.__name__
    for code, label in MODELS.items():
        raw = raw.replace(code, label).replace(code.lower(), label)
    if isinstance(exc, ImageInputError):
        return "image", raw
    oom_types = (MemoryError, getattr(torch.cuda, "OutOfMemoryError", MemoryError))
    if isinstance(exc, oom_types) or "out of memory" in raw.lower():
        return "oom", "GPU 顯存或系統記憶體不足，請改用 run_cpu.bat 或減少影像解析度。"
    return "model", raw


def collect(path,recursive=True):
    path = Path(path)
    if path.is_file() and path.suffix.lower() in EXT:
        return [path]
    if not path.is_dir():
        raise ValueError("找不到影像或資料夾")
    excluded={"ground_truth","masks","annotations","binary_masks","gt_masks",
              "instance_masks","ad_binary_masks",".ipynb_checkpoints"}
    paths = path.rglob("*") if recursive else path.iterdir()
    return sorted(p for p in paths if p.is_file() and p.suffix.lower() in EXT
                  and not excluded.intersection(s.lower() for s in p.relative_to(path).parts[:-1]))

@contextmanager
def load_model(version):
    if version=="D542":
        from d542.engine import Engine
    elif version=="D452":
        from d452.engine import Engine
    else:
        raise ValueError("Unknown model")
    torch.manual_seed(20261212)
    torch.set_num_threads(3 if gpu else min(6,os.cpu_count() or 2))
    cv2.setNumThreads(1)
    with Engine(MODEL_DIR) as engine:
        yield engine
    del engine
    gc.collect()
    if gpu:
        torch.cuda.empty_cache()

def tick():
    if gpu:
        torch.cuda.synchronize()
    return time.perf_counter()*1000

def analyze(engine,path,folder,source,*,profile=False,display_model=None):
    try:
        with Image.open(path) as im:
            if im.width*im.height > 40000000:
                raise ImageInputError("單張影像超過 4,000 萬像素")
            rgb=im.convert("RGB")
    except ImageInputError:
        raise
    except Exception as exc:
        raise ImageInputError(f"影像損壞或無法解碼（{exc}）") from exc
    times={}
    heat=[]
    parts={}
    def mark(name):
        nonlocal previous
        now=tick()
        parts[name]=round(now-previous,3)
        previous=now
    def trace(name,items):
        if name=="gate":
            if profile:
                mark("route")
            times["gate"]=previous if profile else tick()
    start=previous=tick()
    pred=engine.predict(rgb,observe=trace,on_heat=heat.append,mark=mark if profile else None)
    end=tick()
    gate=pred["decision"]
    if profile:
        last="classifier" if "locator" in parts else "finish"
        parts[last]=round(end-previous,3)
    review="NG" if pred["items"] else ("REVIEW" if gate["forward"] else "OK")
    route="NG" if gate["stage1_ng"] else ("Rescue" if gate["forward"] else "OK")
    canvas=np.array(rgb)
    thick=max(1,round(min(rgb.size)/390))
    folder.mkdir(parents=True)
    rgb.save(folder/"input.png")
    normalized=cv2.normalize(heat[0],None,0,255,cv2.NORM_MINMAX,dtype=cv2.CV_8U)
    colors=cv2.applyColorMap(cv2.resize(normalized,rgb.size),cv2.COLORMAP_TURBO)[:,:,::-1]
    Image.fromarray(cv2.addWeighted(canvas,.45,colors,.55,0)).save(folder/"heat.png")
    items=[]
    for i,item in enumerate(pred["items"],1):
        mask=decode(item["png"],rgb.size[::-1])
        filename=f"mask_{i:03d}.png"
        Image.fromarray(mask.astype(np.uint8)*255).save(folder/filename)
        x,y,r,b=item["png"][:4]
        color=[(255,84,61),(32,212,180),(255,192,40),(82,149,255)][(i-1)%4]
        canvas[mask]=canvas[mask]*.57+np.array(color)*.43
        cv2.rectangle(canvas,(x,y),(r-1,b-1),color,thick)
        conf=item.get("confidence")
        conf_str=f" {conf*100:.1f}%" if conf is not None else ""
        text=f"{i}  "+item['name'].split('/')[-1]+conf_str
        scale=max(.38,min(1.3,min(rgb.size)/1250))
        (tw,th),baseline=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,scale,thick)
        left=max(0,min(x,rgb.width-tw-10))
        top=max(0,y-th-baseline-10)
        cv2.rectangle(canvas,(left,top),(left+tw+9,top+th+baseline+8),color,-1)
        cv2.putText(canvas,text,(left+4,top+th+3),cv2.FONT_HERSHEY_SIMPLEX,scale,(13,24,37),thick,cv2.LINE_AA)
        entry=dict(label=item["label"],name=item["name"],box=[x,y,r,b],
                   pixels=int(mask.sum()),mask=filename)
        if conf is not None:
            entry["confidence"]=round(float(conf),4)
        items.append(entry)
    Image.fromarray(canvas).save(folder/"overlay.png")
    result=dict(model=display_model or pred["model"],source=source,folder=folder.name,size=list(rgb.size),
                folds=pred["folds"],device=str(DEVICE),status=review,route=route,decision=gate,items=items,
                stage1_ms=round(times["gate"]-start,2),stage2_ms=round(end-times["gate"],2) if gate["forward"] else 0,
                total_ms=round(end-start,2))
    if profile:
        result["timing_ms"]=parts
    (folder/"result.json").write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")
    return result

def make_error_row(index,source,kind,detail,display_model):
    return dict(
        index=index,model=display_model or "",source=source,folder=None,size=[0,0],folds=[],
        device=str(DEVICE),status="ERROR",route="ERROR",
        decision=dict(stage1_ng=False,forward=False,score=0.0,threshold=0.0,peak=None),
        items=[],stage1_ms=0.0,stage2_ms=0.0,total_ms=0.0,
        error_kind=kind,error=detail)

def run_batch(engine,inputs,out,progress=None,*,profile=False,display_model=None,skip_errors=False,pre_skipped=None):
    """inputs consists of (path, display name) pairs. Filenames never affect inference."""
    pre_skipped = list(pre_skipped or [])
    if not inputs and not pre_skipped:
        raise ValueError("找不到可檢測的影像")
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    results=[]
    with (out/"summary.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(["index","source","model","status","route","count","labels","confidences",
                    "stage1_ms","stage2_ms","total_ms","error_kind","error"])
        def write_row(i,row):
            source=row["source"]
            safe="'"+source if source.lstrip().startswith(("=","+","-","@")) else source
            err_kind=row.get("error_kind","")
            err_text=row.get("error","")
            safe_err="'"+err_text if err_text.lstrip().startswith(("=","+","-","@")) else err_text
            confs=" | ".join(f"{v['confidence']*100:.1f}%" for v in row["items"] if v.get("confidence") is not None)
            w.writerow([i,safe,row["model"],row["status"],row["route"],len(row["items"]),
                        " | ".join(v["name"] for v in row["items"]),confs,
                        row["stage1_ms"],row["stage2_ms"],row["total_ms"],err_kind,safe_err])
            stream.flush()

        for i,(path,source) in enumerate(inputs,1):
            if progress:
                progress(i,len(inputs),source)
            else:
                print(f"[{i}/{len(inputs)}] {source}",flush=True)
            item_dir = out/f"{i:04d}"
            try:
                row=analyze(engine,path,item_dir,source,profile=profile,display_model=display_model)
                row["index"]=i
            except (InterruptedError,KeyboardInterrupt):
                shutil.rmtree(item_dir,ignore_errors=True)
                raise
            except Exception as exc:
                shutil.rmtree(item_dir,ignore_errors=True)
                if not skip_errors:
                    raise
                kind,detail=classify_error(exc)
                if kind in ("oom","model"):
                    gc.collect()
                    if gpu:
                        torch.cuda.empty_cache()
                row=make_error_row(i,source,kind,detail,display_model)
            results.append(row)
            write_row(i,row)

        base_idx=len(inputs)
        for offset,(source,reason) in enumerate(pre_skipped,1):
            idx=base_idx+offset
            row=make_error_row(idx,source,"upload",reason,display_model)
            results.append(row)
            write_row(idx,row)

    (out/"summary.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf8")
    return results

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",metavar="{fast,original}",default="fast")
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--flat",action="store_true")
    parser.add_argument("--skip-errors",action="store_true")
    a=parser.parse_args()
    paths=collect(a.input,not a.flat)
    if not paths:parser.error("No supported input images")
    key=ALIASES.get(a.model,a.model)
    if key not in MODELS:parser.error("Use fast or original")
    print(MODELS[key],DEVICE,len(paths),"images",flush=True)
    with load_model(key) as model:
        results=run_batch(model,[(p,p.name if a.input.is_file() else str(p.relative_to(a.input))) for p in paths],
                          a.out,display_model=MODELS[key] if a.model in ALIASES else None,skip_errors=a.skip_errors)
    print("Completed",len(results),flush=True)
