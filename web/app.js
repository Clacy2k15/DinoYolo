"use strict";
const $ = id => document.getElementById(id);
const selected = name => document.querySelector('input[name="'+name+'"]:checked').value;
const tabs = [...document.querySelectorAll("#viewTabs button")];
const frames = [...document.querySelectorAll(".frame[data-zoom]")];
const zoomImgs = [$("input"), $("processed")];
const statusNames = {OK:"正常", NG:"檢出缺陷", REVIEW:"待複查", ERROR:"異常略過"};
const errorKindNames = {image:"圖片異常", oom:"顯存不足", model:"模型錯誤", upload:"上傳略過"};
const MAX_UPLOAD_BYTES = 200 * 1024 * 1024;
const filterOrder = [
  ["ALL", "全部"],
  ["NG", "檢出缺陷"],
  ["OK", "正常"],
  ["REVIEW", "待複查"],
  ["ERROR", "異常略過"],
];
const ms = n => n.toLocaleString("en-US",{minimumFractionDigits:2, maximumFractionDigits:2})+" ms";
const durationText = totalMs => totalMs >= 1000 ? (totalMs/1000).toFixed(2)+" s" : Math.round(totalMs)+" ms";
const delay = n => new Promise(resolve => setTimeout(resolve,n));
const make = (tag,text) => {
  const el = document.createElement(tag);
  el.textContent = text;
  return el;
};

let rows = [], visibleIndices = [], files = [], batch, activeFilter = "ALL";
let currentRowIndex = 0, view = 0, busy = false, phase = "warming", modelReady = false, warmFailed = false, stopped = false;

// Synchronized zoom & pan state (tx, ty are normalized fractions of container width/height)
const zoom = {scale: 1, tx: 0, ty: 0, min: 1, max: 12};

function clampPan() {
  const limit = Math.max(0, (zoom.scale - 1) / 2);
  zoom.tx = Math.max(-limit, Math.min(limit, zoom.tx));
  zoom.ty = Math.max(-limit, Math.min(limit, zoom.ty));
}

function applyZoom() {
  clampPan();
  const t = `translate3d(${(zoom.tx*100).toFixed(3)}%, ${(zoom.ty*100).toFixed(3)}%, 0) scale(${zoom.scale.toFixed(4)})`;
  for (const img of zoomImgs) {
    img.style.transform = t;
    img.classList.toggle("crisp", zoom.scale >= 4);
  }
  for (const frame of frames) {
    frame.classList.toggle("zoomed", zoom.scale > 1.001);
  }
  $("zoomLevel").textContent = Math.round(zoom.scale * 100) + "%";
  $("zoomOut").disabled = zoom.scale <= zoom.min + 0.001;
  $("zoomIn").disabled = zoom.scale >= zoom.max - 0.001;
  $("zoomReset").disabled = zoom.scale <= 1.001 && Math.abs(zoom.tx) < 0.001 && Math.abs(zoom.ty) < 0.001;
}

function resetZoom() {
  zoom.scale = 1;
  zoom.tx = 0;
  zoom.ty = 0;
  applyZoom();
}

function zoomAt(targetScale, normX = 0, normY = 0) {
  const next = Math.max(zoom.min, Math.min(zoom.max, targetScale));
  if (Math.abs(next - zoom.scale) < 1e-4) return;
  const ratio = next / zoom.scale;
  zoom.tx = normX - (normX - zoom.tx) * ratio;
  zoom.ty = normY - (normY - zoom.ty) * ratio;
  zoom.scale = next;
  if (zoom.scale <= 1.001) {
    zoom.scale = 1;
    zoom.tx = 0;
    zoom.ty = 0;
  }
  applyZoom();
}

function focusBox(box, size) {
  if (!box || !size || !size[0] || !size[1]) return;
  const frame = frames[0];
  const rect = frame.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  const [imgW, imgH] = size;
  const imgRatio = imgW / imgH;
  const boxRatio = rect.width / rect.height;
  // Compute rendered image content rect inside object-fit: contain frame (in normalized frame units)
  const contentW = imgRatio > boxRatio ? 1 : imgRatio / boxRatio;
  const contentH = imgRatio > boxRatio ? boxRatio / imgRatio : 1;
  const cx = ((box[0] + box[2]) / 2) / imgW - 0.5;
  const cy = ((box[1] + box[3]) / 2) / imgH - 0.5;
  const bw = Math.max((box[2] - box[0]) / imgW * contentW, 0.04);
  const bh = Math.max((box[3] - box[1]) / imgH * contentH, 0.04);
  const desired = Math.max(2.5, Math.min(8, 0.36 / Math.max(bw, bh)));
  zoom.scale = desired;
  zoom.tx = -(cx * contentW) * desired;
  zoom.ty = -(cy * contentH) * desired;
  applyZoom();
}

for (const frame of frames) {
  frame.addEventListener("wheel", e => {
    if ($("views").hidden) return;
    e.preventDefault();
    const rect = frame.getBoundingClientRect();
    const nx = (e.clientX - rect.left) / rect.width - 0.5;
    const ny = (e.clientY - rect.top) / rect.height - 0.5;
    const factor = e.deltaY < 0 ? 1.25 : 1 / 1.25;
    zoomAt(zoom.scale * factor, nx, ny);
  }, {passive: false});

  frame.addEventListener("dblclick", e => {
    if ($("views").hidden) return;
    const rect = frame.getBoundingClientRect();
    const nx = (e.clientX - rect.left) / rect.width - 0.5;
    const ny = (e.clientY - rect.top) / rect.height - 0.5;
    if (zoom.scale > 1.05) resetZoom();
    else zoomAt(3.5, nx, ny);
  });

  let drag = null;
  frame.addEventListener("pointerdown", e => {
    if (e.button !== 0 || zoom.scale <= 1.001) return;
    frame.setPointerCapture(e.pointerId);
    const rect = frame.getBoundingClientRect();
    drag = {id: e.pointerId, x: e.clientX, y: e.clientY, tx: zoom.tx, ty: zoom.ty, w: rect.width, h: rect.height};
    frame.classList.add("dragging");
  });
  frame.addEventListener("pointermove", e => {
    if (!drag || e.pointerId !== drag.id) return;
    zoom.tx = drag.tx + (e.clientX - drag.x) / drag.w;
    zoom.ty = drag.ty + (e.clientY - drag.y) / drag.h;
    applyZoom();
  });
  const endDrag = e => {
    if (!drag || e.pointerId !== drag.id) return;
    drag = null;
    frame.classList.remove("dragging");
  };
  frame.addEventListener("pointerup", endDrag);
  frame.addEventListener("pointercancel", endDrag);
}
$("zoomIn").onclick = () => zoomAt(zoom.scale * 1.4, 0, 0);
$("zoomOut").onclick = () => zoomAt(zoom.scale / 1.4, 0, 0);
$("zoomLevel").onclick = resetZoom;
$("zoomReset").onclick = resetZoom;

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
  const pathMode = selected("source")==="path";
  const running = busy && phase === "running";
  $("local").hidden = !pathMode;
  $("uploader").hidden = pathMode;
  $("modelFields").disabled = busy || stopped;
  // Keep input controls enabled during background warm-up; only lock while actively running a batch.
  $("inputFields").disabled = running || stopped;
  const hasInput = pathMode ? !!$("path").value.trim() : files.length > 0;
  $("run").disabled = busy || !modelReady || !hasInput || stopped;
  $("retryWarm").hidden = busy || stopped || !(warmFailed || !modelReady);
  const label = $("run").querySelector(".run-label");
  if (running) label.textContent = "檢測進行中…";
  else if (busy) label.textContent = "模型暖機中（可先選圖）";
  else if (warmFailed || !modelReady) label.textContent = "暖機失敗，請重新嘗試";
  else label.textContent = "開始檢測";
  $("modelNote").textContent = selected("model")==="fast"
    ? "共用特徵與批次分類，適合日常檢測。" : "分開處理主視野與輔助視野，逐頭分類。";
}
function progress(text,fraction=0) {
  $("progress").hidden = !text;
  $("progress").querySelector("p").textContent = text;
  const bar = document.querySelector("#progress progress");
  if (fraction > 0) bar.value=fraction;
  else bar.removeAttribute("value");
}
function pick(list) {
  if (busy && phase === "running") return;
  files = [...list].filter(file => /\.(png|jpe?g|tiff?|webp|bmp)$/i.test(file.name));
  error(files.length===list.length ? "" : "已略過不支援的檔案格式。");
  $("chosen").textContent = files.length > 1 ? "已選取 "+files.length+" 張" : files[0]?.name || "點選或拖放影像";
  ready();
}
$("files").onchange = e => pick(e.target.files);
$("drop").ondragover = e => {if (!(busy && phase === "running")) {e.preventDefault();$("drop").classList.add("over");}};
$("drop").ondragleave = () => $("drop").classList.remove("over");
$("drop").ondrop = e => {e.preventDefault();$("drop").classList.remove("over");pick(e.dataTransfer.files);};
$("path").oninput = ready;
document.querySelectorAll("input[name=source]").forEach(el => el.onchange=ready);
document.querySelectorAll("input[name=model]").forEach(el => el.onchange=()=>work("warm"));
$("run").onclick = () => work("run");
$("retryWarm").onclick = () => work("warm");

async function work(action) {
  if (busy || stopped) return;
  busy = true;
  phase = action === "run" ? "running" : "warming";
  if (action === "warm") { modelReady = false; warmFailed = false; }
  ready();
  if (action) error("");
  try {
    const data = {model:selected("model")};
    if (action==="run") {
      if (selected("source")==="files") {
        const skipped = [];
        let uploadToken = "new";
        let uploadedCount = 0;
        for (const [i,file] of files.entries()) {
          progress("準備影像 "+(i+1)+" / "+files.length,i/files.length);
          if (file.size === 0) {
            skipped.push({source: file.name, error: "檔案為空（0 bytes）。"});
            continue;
          }
          if (file.size > MAX_UPLOAD_BYTES) {
            skipped.push({source: file.name, error: "單檔超過 200 MB 上限。"});
            continue;
          }
          try {
            const result=await api("upload",file,{"X-Name":encodeURIComponent(file.name),"X-Batch":uploadToken});
            uploadToken=result.token;
            uploadedCount++;
          } catch (uploadErr) {
            skipped.push({source: file.name, error: uploadErr.message || "上傳失敗。"});
          }
        }
        data.upload = uploadedCount > 0 ? uploadToken : "none";
        data.count = uploadedCount;
        if (skipped.length) data.skipped = skipped;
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
      phase = s.phase || (s.busy ? phase : "idle");
      modelReady = !!s.model;
      warmFailed = !!s.warm_failed;
      ready();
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
    if (!stopped) {
      if (!modelReady) warmFailed = true;
      error(e.message==="Failed to fetch" ? "無法連線至本機服務，請確認啟動視窗。" : e.message);
    }
  } finally {
    progress("");
    busy = false;
    phase = "idle";
    ready();
  }
}

function renderBatch(s) {
  rows=s.rows;
  batch=s.batch;
  activeFilter="ALL";
  $("blank").hidden=true;
  $("results").hidden=$("summary").hidden=false;
  const modelName = rows.find(r=>r.model)?.model || "";
  $("used").textContent="最近檢測　/　"+modelName;
  $("download").href=batch+"/batch.zip";

  // Batch counts (clickable shortcuts to filter)
  const keys = rows.some(r=>r.status==="ERROR") ? ["OK","NG","REVIEW","ERROR"] : ["OK","NG","REVIEW"];
  $("counts").style.gridTemplateColumns = `repeat(${keys.length},1fr)`;
  $("counts").replaceChildren(...keys.map(k=>{
    const btn=make("button","");
    btn.type="button";
    btn.className="count-btn";
    btn.dataset.filter=k;
    btn.setAttribute("aria-pressed","false");
    btn.append(make("small",statusNames[k]),make("b",rows.filter(r=>r.status===k).length));
    btn.onclick=()=>setFilter(activeFilter===k ? "ALL" : k);
    return btn;
  }));

  // Batch performance statistics (total wall time, avg inference time, throughput FPS)
  const st = s.stats;
  if (st) {
    const wallCell = make("div","");
    wallCell.title = `純推論合計 ${durationText(st.infer_ms)}`;
    wallCell.append(make("small","總耗時"), make("b", durationText(st.wall_ms)));

    const avgCell = make("div","");
    avgCell.title = `成功 ${st.succeeded} / ${st.total} 張`;
    avgCell.append(make("small","平均耗時"), make("b", st.succeeded ? ms(st.avg_ms) : "—"));

    const fpsCell = make("div","");
    fpsCell.title = st.succeeded ? `純推論速度 ${st.infer_fps.toFixed(2)} 張/秒` : "";
    fpsCell.append(make("small","處理速度"), make("b", st.succeeded ? st.fps.toFixed(2)+" 張/秒" : "—"));

    $("batchStats").replaceChildren(wallCell, avgCell, fpsCell);
  } else {
    $("batchStats").replaceChildren();
  }

  renderFilters();
  setFilter("ALL");
  if (matchMedia("(max-width:800px)").matches) $("results").scrollIntoView();
}

function renderFilters() {
  const buttons = [];
  for (const [key, label] of filterOrder) {
    const count = key === "ALL" ? rows.length : rows.filter(r => r.status === key).length;
    if (key === "ERROR" && count === 0) continue;
    const btn = make("button", label);
    btn.type = "button";
    btn.dataset.filter = key;
    btn.setAttribute("aria-pressed", String(key === activeFilter));
    const badge = make("span", String(count));
    badge.className = "badge";
    btn.append(badge);
    btn.onclick = () => setFilter(key);
    buttons.push(btn);
  }
  $("filters").replaceChildren(...buttons);
}

function setFilter(key) {
  activeFilter = key;
  for (const btn of $("filters").querySelectorAll("button")) {
    btn.setAttribute("aria-pressed", String(btn.dataset.filter === key));
  }
  for (const btn of $("counts").querySelectorAll("button")) {
    btn.setAttribute("aria-pressed", String(btn.dataset.filter === key));
  }
  visibleIndices = rows.map((r, i) => [r, i])
    .filter(([r]) => key === "ALL" || r.status === key)
    .map(([, i]) => i);
  $("list").replaceChildren(...visibleIndices.map((origIdx, pos) => {
    const r = rows[origIdx];
    const num = String(r.index || (origIdx + 1)).padStart(3, "0");
    return new Option(`${num}　[${r.status}]　${r.source}`, String(pos));
  }));
  const empty = visibleIndices.length === 0;
  $("emptyFilter").hidden = !empty;
  $("itemPanel").hidden = empty;
  $("list").disabled = empty;
  if (empty) {
    $("counter").textContent = "0 / 0";
    $("prev").disabled = true;
    $("next").disabled = true;
    return;
  }
  show(0);
}

function show(pos) {
  if (pos < 0 || pos >= visibleIndices.length) return;
  currentRowIndex = pos;
  const origIdx = visibleIndices[pos];
  const row = rows[origIdx], d = row.decision;
  resetZoom();
  $("list").value = String(pos);
  $("prev").disabled = pos === 0;
  $("next").disabled = pos === visibleIndices.length - 1;
  $("counter").textContent = (pos + 1) + " / " + visibleIndices.length +
    (activeFilter === "ALL" ? "" : `（共 ${rows.length} 張）`);
  $("status").textContent = row.status + "　" + (statusNames[row.status] || row.status);
  $("status").dataset.status = row.status;

  if (row.status === "ERROR") {
    const kindName = errorKindNames[row.error_kind] || "異常略過";
    $("status").textContent = "ERROR　" + kindName;
    $("detail").textContent = "已略過此筆，其餘成功結果已保留";
    $("total").textContent = "—";
    $("errorRow").hidden = false;
    const tag = make("span", kindName);
    tag.className = "err-tag";
    $("errorRow").replaceChildren(tag, document.createTextNode(`檔案「${row.source}」：${row.error || "未知錯誤"}`));
    $("viewTabs").hidden = true;
    $("views").hidden = true;
    $("diagram").hidden = true;
    return;
  }

  $("errorRow").hidden = true;
  $("viewTabs").hidden = false;
  $("detail").textContent = row.status === "REVIEW" ? "已轉送但未定位，建議人工複查" : row.items.length + " 個缺陷";
  $("total").textContent = ms(row.total_ms);
  $("size").textContent = row.size.join(" × ") + " px";
  $("metrics").replaceChildren(...[
    ["異常判定", d.stage1_ng ? "NG" : "OK"],
    ["轉送決策", d.stage1_ng ? "直接轉送" : d.forward ? "補救轉送" : "無需轉送"],
    ["異常檢測與轉送", ms(row.stage1_ms)],
    ["定位與分類", d.forward ? ms(row.stage2_ms) : "略過"]
  ].map(([label, value]) => {
    const cell = make("div", "");
    cell.append(make("small", label), make("b", value));
    return cell;
  }));
  $("instances").replaceChildren();
  if (row.items.length) {
    const table = make("table", "");
    const header = table.createTHead().insertRow();
    for (const name of ["編號", "產品 / 缺陷", "分類信心度", "面積 (px)", "範圍 (左、上、右、下)"]) header.append(make("th", name));
    const body = table.createTBody();
    row.items.forEach((item, k) => {
      const tr = body.insertRow();
      tr.className = "defect-row";
      tr.title = "點擊自動縮放聚焦此缺陷";
      tr.onclick = () => focusBox(item.box, row.size);
      const confText = item.confidence != null ? (item.confidence * 100).toFixed(1) + "%" : "—";
      for (const value of [k + 1, item.name, confText, item.pixels.toLocaleString(), item.box.join(", ")]) tr.append(make("td", value));
    });
    $("instances").append(table);
  }
  diagram(row);
  selectView(view);
}

function selectView(n) {
  view = n;
  tabs.forEach((tab, i) => tab.setAttribute("aria-pressed", String(n === i)));
  const origIdx = visibleIndices[currentRowIndex];
  const row = rows[origIdx];
  if (!row || row.status === "ERROR") return;
  $("diagram").hidden = n !== 2;
  $("views").hidden = n === 2;
  if (n === 2) return;
  const folder = row.folder || String(row.index || (origIdx + 1)).padStart(4, "0");
  const root = batch + "/" + folder + "/";
  const source = root + "input.png";
  if ($("input").getAttribute("src") !== source) $("input").src = source;
  $("processed").src = root + (n === 1 ? "heat" : "overlay") + ".png";
  $("caption").textContent = n === 1 ? "異常熱圖 · 色階依單張影像調整" : "缺陷遮罩與外框";
  applyZoom();
}

function diagram(row) {
  const area = $("diagram"), t = row.timing_ms || {}, d = row.decision;
  area.replaceChildren();
  function stage(name, time) {
    const el = make("div", name);
    el.className = "stage";
    el.append(make("b", time));
    area.append(el);
  }
  function node(key, name, info = "") {
    const arrow = make("div", "");
    arrow.className = "flow";
    const el = make("div", "");
    el.className = "node" + (key in t ? "" : " off");
    const text = make("span", name);
    if (info) text.append(make("small", "　" + info));
    const share = make("div", "");
    share.className = "share";
    if (key in t) {
      const bar = make("progress", "");
      bar.value = Math.min(1, t[key] / Math.max(row.total_ms, .001));
      bar.setAttribute("aria-label", name + "占總耗時比例");
      const pct = bar.value * 100;
      share.append(bar, make("small", pct > 0 && pct < .1 ? "<0.1%" : pct.toFixed(1) + "%"));
    }
    el.append(text, share, make("b", key in t ? ms(t[key]) : "略過"));
    area.append(arrow, el);
  }
  stage("01　異常檢測與轉送", ms(row.stage1_ms));
  node("encoder", "DINOv3 共用特徵提取", "影像前處理與編碼");
  node("anomaly", "異常熱圖與影像判定", "分數 " + d.score.toFixed(4) + "　門檻 " + d.threshold.toFixed(4));
  node("route", "補救與轉送決策", (d.peak == null ? "未啟用補救" : "補救分數 " + d.peak.toFixed(4)) + " · " + (d.forward ? "轉送" : "結束"));
  const arrow = make("div", "");
  arrow.className = "flow";
  area.append(arrow);
  stage("02　定位與分類", d.forward ? ms(row.stage2_ms) : "略過");
  if (d.forward) {
    node("detector", "YOLO 偵測與場景分析");
    node("windows", "局部視窗搜尋");
    node("regions", "多尺度候選整合", "區域篩選與複核");
    node("refine", "高解析度遮罩細化");
    node("locator", "定位融合", "多分支投票");
    node("classifier", "特徵描述與最終分類", "含結果整理");
  }
  if ("finish" in t) node("finish", "結果整理");
  area.append(make("p", "本張推論合計 " + ms(row.total_ms) + "。橫條顯示各步驟占總耗時的比例。計時包含裝置同步，不含暖機、讀圖與匯出。"));
}

tabs.forEach((tab, i) => tab.onclick = () => selectView(i));
$("list").onchange = e => show(Number(e.target.value));
$("prev").onclick = () => show(currentRowIndex - 1);
$("next").onclick = () => show(currentRowIndex + 1);
const dialog = document.querySelector("dialog");
document.addEventListener("keydown", e => {
  if (dialog.open || e.altKey || e.ctrlKey || e.metaKey || ["SELECT", "TEXTAREA", "INPUT"].includes(e.target.tagName)) return;
  if (e.key === "ArrowLeft") show(currentRowIndex - 1);
  else if (e.key === "ArrowRight") show(currentRowIndex + 1);
  else if (!$("views").hidden && (e.key === "+" || e.key === "=")) zoomAt(zoom.scale * 1.4, 0, 0);
  else if (!$("views").hidden && e.key === "-") zoomAt(zoom.scale / 1.4, 0, 0);
  else if (!$("views").hidden && e.key === "0") resetZoom();
});
$("power").onclick = () => dialog.showModal();
$("cancel").onclick = () => dialog.close();
$("stop").onclick = async () => {
  $("stop").disabled = true;
  stopped = true;
  try {
    await api("stop", {});
    dialog.close();
    const section = make("article", "");
    section.append(make("h2", "服務正在關閉"), make("p", "可以關閉此分頁。正在處理的影像結束後，啟動視窗將自動退出。"));
    document.body.replaceChildren(section);
    await delay(700);
    try { await api("state"); } catch { section.firstChild.textContent = "已停止接受檢測"; }
  } catch {
    dialog.close();
    $("stop").disabled = stopped = false;
    error("無法確認關閉狀態，請檢查啟動視窗。");
  }
};
applyZoom();
work();
