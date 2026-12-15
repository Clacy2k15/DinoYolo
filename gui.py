"""Local Windows inspection studio. Source paths and filenames are never used for classification."""
from pathlib import Path
import gc
import shutil
import tempfile
import threading
import streamlit as st
from studio import DEVICE, MODELS, EXT, load_model, run_batch, torch, native
from assets import verified

st.set_page_config(page_title="DinoYolo · 瑕疵檢測",page_icon="🔎",layout="wide")
st.markdown("""<style>
.block-container{max-width:1380px;padding-top:3rem}
[data-testid="stMetric"]{background:#fff;padding:12px 18px;border:1px solid #dce7e4;border-radius:14px}
[data-testid="stMetricValue"]{font-size:1.65rem}
[data-testid="stSidebar"]{border-right:1px solid #dce7e4}
.eyebrow{font:700 12px monospace;letter-spacing:.15em;color:#007563}
</style>""",unsafe_allow_html=True)

@st.cache_resource
def resident():
    return dict(lock=threading.Lock(),version=None,ctx=None,engine=None)

def run(version,files):
    holder=resident()
    with holder["lock"]:
        if holder["version"]!=version:
            if holder["ctx"] is not None:
                holder["engine"]=None
                holder["ctx"].__exit__(None,None,None)
                holder.update(version=None,ctx=None)
                gc.collect()
                if DEVICE.type=="cuda":torch.cuda.empty_cache()
            with st.spinner("正在核對權重並載入 "+MODELS[version]+"…"):
                if not verified():
                    raise RuntimeError("模型未就緒，請關閉啟動視窗後重新執行 run_gui.bat。")
                ctx=load_model(version)
                engine=ctx.__enter__()
                holder.update(version=version,ctx=ctx,engine=engine)
        workspace=tempfile.TemporaryDirectory(prefix="dyn-")
        root=Path(workspace.name)
        inputs=[]
        for i,f in enumerate(files):
            path=root/f"source-{i}"
            path.write_bytes(f.getbuffer())
            inputs.append((path,Path(f.name).name))
        bar=st.progress(0)
        def show(i,n,name):
            bar.progress((i-1)/n,text=f"檢測中  {i} / {n}　{name}")
        rows=run_batch(holder["engine"],inputs,root/"results",show)
        bar.empty()
        archive=shutil.make_archive(str(root/"batch"),"zip",root/"results")
        st.session_state["batch"]=(workspace,rows,archive)
        st.session_state.pop("image_index",None)

with st.sidebar:
    st.markdown('<div class="eyebrow">DINOYOLO　 /　 2.0</div>',unsafe_allow_html=True)
    st.header("檢測設定")
    model_id=st.radio("推論模型",list(MODELS),format_func=MODELS.get)
    st.caption("日常檢測建議使用加速版。" if model_id=="D542" else "教師使用完整 R1 架構，分開計算主視野及輔助視野，逐頭分類。")
    st.divider()
    st.markdown("**運算裝置**")
    if DEVICE.type=="cuda":
        st.success(torch.cuda.get_device_name(0)+(" · BF16" if native else " · FP32"))
    else:
        st.warning("CPU 相容模式較慢，數值可能與 GPU 有差異。建議先測單張。")
    st.caption("固定第一組權重。Stage 1 與 Rescue 共用特徵。")
    st.divider()
    st.caption("影像只在本機運算。結果暫存於本次工作階段，關閉前請下載。")

st.markdown('<div class="eyebrow">VISUAL INSPECTION　 /　 瑕疵分析</div>',unsafe_allow_html=True)
st.title("影像檢測工作台")
files=st.file_uploader("選取單張或多張影像",type=sorted(s[1:] for s in EXT),accept_multiple_files=True)
left,right=st.columns([1,3])
go=left.button("開始檢測",type="primary",width="stretch",disabled=not files)
right.caption(f"已選 {len(files)} 張　·　{MODELS[model_id]}　·　原尺寸遮罩與座標")
if go:
    try:
        run(model_id,files)
    except Exception as e:
        st.error(f"本次檢測未完成。{e}")
        st.stop()
if "batch" not in st.session_state:
    with st.container(border=True):
        st.subheader("從一張產品影像開始")
        st.write("檢測完成後，可並排查看原圖、缺陷輪廓與異常熱圖，或下載整批結果。")
        st.caption("支援 PNG、JPEG、BMP、TIFF、WebP。建議使用正向、未套用濾鏡的影像。")
    st.stop()
workspace,rows,archive=st.session_state.batch
used=rows[0]["model"]
st.divider()
st.subheader("最近一次檢測　·　"+MODELS[used])
if used!=model_id or [Path(f.name).name for f in files]!=[r["source"] for r in rows]:
    st.info("以下為上一次結果，請按「開始檢測」套用目前設定。")
status={"NG":"檢出缺陷","OK":"正常","REVIEW":"待複查"}
cols=st.columns(4)
cols[0].metric("影像總數",len(rows))
for c,(flag,label) in zip(cols[1:],status.items()):
    c.metric(label,sum(r["status"]==flag for r in rows))
choose,download=st.columns([3,1],vertical_alignment="bottom")
idx=choose.selectbox("檢測清單",range(len(rows)),format_func=lambda i:f"{i+1:03d}　{status[rows[i]['status']]}　·　{rows[i]['source']}",key="image_index")
with open(archive,"rb") as f:
    download.download_button("下載整批 ZIP",f,file_name=f"DinoYolo-{used}.zip",mime="application/zip",width="stretch")
row=rows[idx]
folder=Path(workspace.name)/"results"/f"{idx+1:04d}"
if row["status"]=="REVIEW":
    st.warning("已轉送 Stage 2，但沒有定位到缺陷。建議人工複查。")
tab,heat=st.tabs(["瑕疵定位","異常熱圖"])
with tab:
    a,b=st.columns(2)
    a.image(str(folder/"input.png"),caption="原始影像",width="stretch")
    b.image(str(folder/"overlay.png"),caption="缺陷遮罩與外框",width="stretch")
with heat:
    st.image(str(folder/"heat.png"),caption="Stage 1 異常強度，色階依單張影像調整。",width="stretch")
gate=row["decision"]
st.markdown(f"**Stage 1**　{'NG' if gate['stage1_ng'] else 'OK'}　·　分數 {gate['score']:.4f}　·　門檻 {gate['threshold']:.4f}　·　**轉送**　{row['route'] if gate['forward'] else '無'}")
st.caption(f"Stage 1 含 Rescue　{row['stage1_ms']:.2f} ms　 /　 Stage 2　{row['stage2_ms']:.2f} ms　 /　 推論合計　{row['total_ms']:.2f} ms")
if row["items"]:
    st.dataframe([{"編號":i,"類別":v["name"],"面積 (px)":v["pixels"],"座標 (左, 上, 右, 下)":str(v["box"])} for i,v in enumerate(row["items"],1)],hide_index=True,width="stretch")
    st.caption("座標原點位於左上角，右與下界不包含在內。")
