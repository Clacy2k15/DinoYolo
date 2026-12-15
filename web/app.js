"use strict";
const $ = id => document.getElementById(id);
const selected = name => document.querySelector('input[name="'+name+'"]:checked').value;
const tabs = [...document.querySelectorAll("nav button")];
const statusNames = {OK:"正常", NG:"檢出缺陷", REVIEW:"待複查"};
const ms = n => n.toLocaleString("en-US",{minimumFractionDigits:2, maximumFractionDigits:2})+" ms";
const delay = n => new Promise(resolve => setTimeout(resolve,n));
const make = (tag,text) => {
  const el = document.createElement(tag);
  el.textContent = text;
  return el;
};
let rows = [], files = [], batch, index = 0, view = 0, busy = false, stopped = false;
async function api(name, data, headers) {
  const options = !data ? {} : {method:"POST",headers:{"X-Studio":"1",...headers},
    body:headers ? data : JSON.stringify(data)};
  const response = await fetch(name,options);
  const result = await response.json();
  if (!response.ok) throw Error(result.error || "工作階段失效，請重新啟動。");
  return result;
}
function error(message) {
  $("error").hidden = !message;
  $("error").textContent = message;
}
function ready() {
  const path = selected("source")==="path";
  $("local").hidden = !path;
  $("uploader").hidden = path;
  $("run").disabled = busy || (path ? !$("path").value.trim() : !files.length);
  $("modelNote").textContent = selected("model")==="fast"
    ? "共用特徵與批次分類，適合日常檢測。" : "分開處理主視野與輔助視野，逐頭分類。";
}
function progress(text,fraction=0) {
  $("progress").hidden = !text;
  $("progress").querySelector("p").textContent = text;
  const bar = document.querySelector("progress");
  if (fraction > 0) bar.value=fraction;
  else bar.removeAttribute("value");
}
function pick(list) {
  if (busy) return;
  files = [...list].filter(file => /\.(png|jpe?g|tiff?|webp|bmp)$/i.test(file.name));
  error(files.length===list.length ? "" : "已略過不支援的檔案格式。");
  $("chosen").textContent = files.length > 1 ? "已選取 "+files.length+" 張" : files[0]?.name || "點選或拖放影像";
  ready();
}
$("files").onchange = e => pick(e.target.files);
$("drop").ondragover = e => {e.preventDefault();$("drop").classList.add("over")};
$("drop").ondragleave = () => $("drop").classList.remove("over");
$("drop").ondrop = e => {e.preventDefault();$("drop").classList.remove("over");pick(e.dataTransfer.files)};
$("path").oninput = ready;
document.querySelectorAll("input[name=source]").forEach(el => el.onchange=ready);
document.querySelectorAll("input[name=model]").forEach(el => el.onchange=()=>work("warm"));
$("run").onclick = () => work("run");

async function work(action) {
  if (busy || stopped) return;
  busy = $("settings").disabled = true;
  ready();
  error("");
  try {
    const data = {model:selected("model")};
    if (action==="run") {
      if (selected("source")==="files") {
        data.count=files.length;
        data.upload="new";
        for (const [i,file] of files.entries()) {
          progress("準備影像 "+(i+1)+" / "+files.length,i/files.length);
          const result=await api("upload",file,{"X-Name":encodeURIComponent(file.name),"X-Batch":data.upload});
          data.upload=result.token;
        }
      } else {
        data.path=$("path").value;
        data.recursive=$("recursive").checked;
      }
    }
    if (action) await api(action,data);
    for (;;) {
      if (stopped) return;
      const s=await api("state");
      if (stopped) return;
      $("device").textContent=s.device;
      if (!s.busy) {
        if (s.model) document.querySelector('input[value="'+s.model+'"]').checked=true;
        if (s.error) error(s.error);
        if (s.batch && s.batch!==batch) renderBatch(s);
        break;
      }
      progress(s.message,s.progress);
      await delay(400);
    }
  } catch (e) {
    if (!stopped) error(e.message==="Failed to fetch" ? "無法連線至本機服務，請確認啟動視窗。" : e.message);
  } finally {
    progress("");
    busy = $("settings").disabled = false;
    ready();
  }
}

function renderBatch(s) {
  rows=s.rows;
  batch=s.batch;
  $("blank").hidden=true;
  $("results").hidden=$("summary").hidden=false;
  $("used").textContent="最近檢測　/　"+rows[0].model;
  $("download").href=batch+"/batch.zip";
  $("list").replaceChildren(...rows.map((r,i)=>new Option(String(i+1).padStart(3,"0")+"　"+r.source,i)));
  $("counts").replaceChildren(...["OK","NG","REVIEW"].map(k=>{
    const cell=make("div","");
    cell.append(make("small",statusNames[k]),make("b",rows.filter(r=>r.status===k).length));
    return cell;
  }));
  show(0);
  if (matchMedia("(max-width:800px)").matches) $("results").scrollIntoView();
}
function show(i) {
  if (!rows[i]) return;
  index=i;
  const row=rows[i], d=row.decision;
  $("list").value=String(i);
  $("prev").disabled=i===0;
  $("next").disabled=i===rows.length-1;
  $("counter").textContent=(i+1)+" / "+rows.length;
  $("status").textContent=row.status+"　"+statusNames[row.status];
  $("status").dataset.status=row.status;
  $("detail").textContent=row.status==="REVIEW" ? "已轉送但未定位，建議人工複查" : row.items.length+" 個缺陷";
  $("total").textContent=ms(row.total_ms);
  $("size").textContent=row.size.join(" × ")+" px";
  $("metrics").replaceChildren(...[
    ["異常判定",d.stage1_ng?"NG":"OK"],
    ["轉送決策",d.stage1_ng?"直接轉送":d.forward?"補救轉送":"無需轉送"],
    ["異常檢測與轉送",ms(row.stage1_ms)],
    ["定位與分類",d.forward?ms(row.stage2_ms):"略過"]
  ].map(([label,value])=>{
    const cell=make("div","");
    cell.append(make("small",label),make("b",value));
    return cell;
  }));
  $("instances").replaceChildren();
  if (row.items.length) {
    const table=make("table","");
    const header=table.createTHead().insertRow();
    for (const name of ["編號","產品 / 缺陷","面積 (px)","範圍 (左、上、右、下)"]) header.append(make("th",name));
    const body=table.createTBody();
    row.items.forEach((item,k)=>{
      const tr=body.insertRow();
      for (const value of [k+1,item.name,item.pixels.toLocaleString(),item.box.join(", ")]) tr.append(make("td",value));
    });
    $("instances").append(table);
  }
  diagram(row);
  selectView(view);
}
function selectView(n) {
  view=n;
  tabs.forEach((tab,i)=>tab.setAttribute("aria-pressed",String(n===i)));
  $("diagram").hidden=n!==2;
  $("views").hidden=n===2;
  if (n===2) return;
  const root=batch+"/"+String(index+1).padStart(4,"0")+"/";
  const source=root+"input.png";
  if ($("input").getAttribute("src")!==source) $("input").src=source;
  $("processed").src=root+(n===1?"heat":"overlay")+".png";
  $("caption").textContent=n===1?"異常熱圖 · 色階依單張影像調整":"缺陷遮罩與外框";
}
function diagram(row) {
  const area=$("diagram"), t=row.timing_ms, d=row.decision;
  area.replaceChildren();
  function stage(name,time) {
    const el=make("div",name);
    el.className="stage";
    el.append(make("b",time));
    area.append(el);
  }
  function node(key,name,info="") {
    const arrow=make("div","");
    arrow.className="flow";
    const el=make("div","");
    el.className="node"+(key in t?"":" off");
    const text=make("span",name);
    if (info) text.append(make("small","　"+info));
    const share=make("div","");
    share.className="share";
    if (key in t) {
      const bar=make("progress","");
      bar.value=Math.min(1,t[key]/Math.max(row.total_ms,.001));
      bar.setAttribute("aria-label",name+"占總耗時比例");
      const pct=bar.value*100;
      share.append(bar,make("small",pct>0&&pct<.1?"<0.1%":pct.toFixed(1)+"%"));
    }
    el.append(text,share,make("b",key in t?ms(t[key]):"略過"));
    area.append(arrow,el);
  }
  stage("01　異常檢測與轉送",ms(row.stage1_ms));
  node("encoder","DINOv3 共用特徵提取","影像前處理與編碼");
  node("anomaly","異常熱圖與影像判定","分數 "+d.score.toFixed(4)+"　門檻 "+d.threshold.toFixed(4));
  node("route","補救與轉送決策", (d.peak==null?"未啟用補救":"補救分數 "+d.peak.toFixed(4))+" · "+(d.forward?"轉送":"結束"));
  const arrow=make("div","");
  arrow.className="flow";
  area.append(arrow);
  stage("02　定位與分類",d.forward?ms(row.stage2_ms):"略過");
  if (d.forward) {
    node("detector","YOLO 偵測與場景分析");
    node("windows","局部視窗搜尋");
    node("regions","多尺度候選整合","區域篩選與複核");
    node("refine","高解析度遮罩細化");
    node("locator","定位融合","多分支投票");
    node("classifier","特徵描述與最終分類","含結果整理");
  }
  if ("finish" in t) node("finish","結果整理");
  area.append(make("p","本張推論合計 "+ms(row.total_ms)+"。橫條顯示各步驟占總耗時的比例。計時包含裝置同步，不含暖機、讀圖與匯出。"));
}
tabs.forEach((tab,i)=>tab.onclick=()=>selectView(i));
$("list").onchange=e=>show(Number(e.target.value));
$("prev").onclick=()=>show(index-1);
$("next").onclick=()=>show(index+1);
const dialog=document.querySelector("dialog");
document.addEventListener("keydown",e=>{
  if (dialog.open || e.altKey || e.ctrlKey || e.metaKey || ["SELECT","TEXTAREA","INPUT"].includes(e.target.tagName)) return;
  if (e.key==="ArrowLeft") show(index-1);
  if (e.key==="ArrowRight") show(index+1);
});
$("power").onclick=()=>dialog.showModal();
$("cancel").onclick=()=>dialog.close();
$("stop").onclick=async()=>{
  $("stop").disabled=true;
  stopped=true;
  try {
    await api("stop",{});
    dialog.close();
    const section=make("article","");
    section.append(make("h2","服務正在關閉"),make("p","可以關閉此分頁。正在處理的影像結束後，啟動視窗將自動退出。"));
    document.body.replaceChildren(section);
    await delay(700);
    try { await api("state") } catch { section.firstChild.textContent="已停止接受檢測"; }
  } catch {
    dialog.close();
    $("stop").disabled=stopped=false;
    error("無法確認關閉狀態，請檢查啟動視窗。");
  }
};
work();
