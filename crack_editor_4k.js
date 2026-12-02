/* ============================================================================
 * 4032x3024 Lossless Concrete Crack Multi-Project Studio (crack_editor_4k.js)
 * - Multi-Document Tab Bar (#docTabBar) with per-tab Undo/Redo & <20ms tab switch
 * - Smart Stem Auto-Pairing & Whole-Folder Batch Import (crPj + _prob.npy)
 * - Synchronized Viewport Compare Mode (Alt+S / Alt+1..9 / Alt+[ / Alt+])
 * - 1-Click Batch Export All Open Tabs (.project.png / 2-Layer GIMP .xcf)
 * - 256x256 shared tile-grid overlay + O(1) separable localBg + Tool 7 Pen
 * ============================================================================ */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const IO = window.CrackIO;
  const CV = window.CrackCV;
  const Chrome = window.CrackChrome;
  const TILE = 256;

  // Multi-Document Tab Store (each tab owns its offscreen sourceCanvas + typed arrays + undo/redo)
  const docs = [];
  let activeDoc = null;
  let nextDocId = 1;
  let syncViewEnabled = false;

  // Active document fast-path bindings (rebound in O(1) on tab switch — ZERO 48MB pixel copy!)
  let imgCanvas = document.createElement("canvas");
  let imgCtx = imgCanvas.getContext("2d", { willReadFrequently: true });
  const viewCanvas = $("viewCanvas");
  const viewCtx = viewCanvas.getContext("2d");

  let W = 0, H = 0, tCols = 0, tRows = 0;
  let imgName = "hr_test.png";
  let docStem = "hr_test";
  let luma = null;        // Uint8Array(W*H)
  let localBg = null;     // Uint8Array(W*H) precomputed 11px box mean of luma
  let mask = null;        // Uint8Array(W*H), 0 or 1
  let bgLabel = null;     // Uint8Array(W*H), 1 = exterior 0-bg, 0 = enclosed island or fg
  let probU8 = null;      // Optional Uint8Array(W*H)
  let bfsQueue = null;    // Shared reusable Int32Array(max W*H)

  // Shared 256x256 Tiled Overlay Pool (reused across tabs to keep browser memory lean!)
  let tileCanvases = [];
  let tileCtxs = [];
  let tileNonEmpty = null;
  const pendingTiles = new Set();
  let rafScheduled = false;
  let statsTimer = null;

  const tileImgDataPool = new Map();
  function getTileImageData(ctx, tw, th) {
    const k = (tw << 12) | th;
    let im = tileImgDataPool.get(k);
    if (!im) { im = ctx.createImageData(tw, th); tileImgDataPool.set(k, im); }
    return im;
  }

  function ensureBfsQueue(len) {
    if (!bfsQueue || bfsQueue.length < len) bfsQueue = new Int32Array(len);
    return bfsQueue;
  }

  // Viewport transform
  let zoom = 1.0, panX = 0, panY = 0;
  let isPanning = false, spaceDown = false, tabDown = false;
  let panMoved = false, panButton = -1;
  let lastClientX = 0, lastClientY = 0;
  let hoverX = -1, hoverY = -1;

  // Tool state
  let tool = "wake";      // wake | snap | island | erase | pen | delblob | poly | hand | zoom
  let radius = 26;
  let wakeDelta = 15;
  let snapK = 1.8;
  let minComp = 240;
  let lineWidth = 1;
  let fillAlpha = 0;
  let hideOv = false;
  let showOrig = true;
  let origOpacity = 100;
  let annOpacity = 100;
  let showRed = true;
  let showBlue = true;
  let isDirty = false;

  const TOOL_META = {
    wake:    { name: "唤醒细纹", icon: "sparkles",  hint: "唤醒细纹: 扫过发丝断口自动沿暗裂谷吸边 · Ctrl+滚轮调大小 · Alt+1..9切标签" },
    snap:    { name: "磁吸崩落", icon: "magnet",    hint: "磁吸崩落: 对比完整水泥面，自动贴合亮白崩落斜面与暗裂崖壁" },
    island:  { name: "护岛刷",   icon: "shield",    hint: "护岛刷: 扫除碎块内部误标，遇暗缝自动停笔并闭合蓝环" },
    erase:   { name: "局部橡皮", icon: "eraser",    hint: "局部橡皮: 自由擦除干草/误检区域 · 按住Tab对比原图" },
    pen:     { name: "像素硬笔", icon: "pencil",    hint: "像素硬笔: 1px级手工精准描边 · 滚轮最高放大至2000%" },
    delblob: { name: "点删碎块", icon: "crosshair", hint: "点删碎块: 单击整块删除误检连通域 · Shift+单击填充蓝岛孔" },
    poly:    { name: "钢笔折线", icon: "pen-tool",   hint: "钢笔折线: 单击打点 · 拖节点微调 · 点起点/双击/Enter确认 · 右键/Backspace退点" },
    cvbox:   { name: "CV框选精修", icon: "box-select", hint: "传统 CV 框选后处理 (8/B): 拖拽框选区域实时对比 V1~V4 与调参 · Enter 应用 · Esc 还原 · 或点【全图精修】" },
    hand:    { name: "抓手平移", icon: "hand",       hint: "抓手平移: 左键拖拽画布 · 滚轮缩放 · 0键适合屏幕" },
    zoom:    { name: "缩放工具", icon: "zoom-in",    hint: "缩放工具: 左键点击放大 · Alt+左键点击缩小 · Ctrl+1实际像素" }
  };

  // Pen / Polyline tool state (Tool 7)
  let polyPts = [];
  let polyMode = "fill";  // fill | cut | stroke
  let polyWidth = 2;
  let draggingNodeIdx = -1;

  // Traditional CV Post-Processing ROI & Live-Preview State (Tool 8 / B)
  const cvParams = CV ? CV.DefaultParams() : {
    algo: "v4_hybrid_lock", maxExpand: 2, maxShrink: 12, whiteDelta: 34,
    darkDelta: 45, spallSens: 0.0, smoothLambda: 2.95, probWeight: 0.15,
    chalkVeto: true, autoIsland: false
  };
  let cvLivePreview = true;
  let cvBox = null;           // { x0, y0, x1, y1 } in image pixel coordinates
  let cvDragging = false;
  let cvDragStart = null;     // { x, y }
  let cvPreviewBase = null;   // Map<tileIdx, Uint8Array> snapshot prior to live ROI tuning
  let cvPreviewActive = false;
  let cvLastMeta = null;
  let cvLiveTimer = null;

  // Per-tab Undo/Redo references (bound to activeDoc.undoStack / activeDoc.redoStack)
  let isDrawing = false;
  let lastImgX = 0, lastImgY = 0;
  let strokeTileBefore = null;
  let undoStack = [];
  let redoStack = [];
  const MAX_UNDO = 50;

  let toastTimer = null;
  function showToast(msg, ms = 2000) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), ms);
  }
  function setLoading(show, text = "") {
    if (text) $("loadingText").textContent = text;
    $("loadingMask").classList.toggle("hidden", !show);
  }

  function screenToImg(sx, sy) { return [(sx - panX) / zoom, (sy - panY) / zoom]; }
  function imgToScreen(ix, iy) { return [ix * zoom + panX, iy * zoom + panY]; }

  function computeFitTransform(targetW, targetH) {
    const rect = $("viewportWrap").getBoundingClientRect();
    const rw = Math.max(200, rect.width), rh = Math.max(150, rect.height);
    const z = Math.min((rw - 24) / targetW, (rh - 24) / targetH);
    return {
      zoom: z,
      panX: (rw - targetW * z) * 0.5,
      panY: (rh - targetH * z) * 0.5
    };
  }

  function syncViewportToPeers() {
    if (!activeDoc) return;
    activeDoc.zoom = zoom;
    activeDoc.panX = panX;
    activeDoc.panY = panY;
    activeDoc.hasView = true;
    if (!syncViewEnabled) return;
    for (const peer of docs) {
      if (peer !== activeDoc && peer.W === W && peer.H === H) {
        peer.zoom = zoom;
        peer.panX = panX;
        peer.panY = panY;
        peer.hasView = true;
      }
    }
  }

  function setSyncView(enabled, announce = true) {
    syncViewEnabled = !!enabled;
    const btn = $("btnSyncView");
    if (btn) btn.classList.toggle("active-sync", syncViewEnabled);
    if (syncViewEnabled) syncViewportToPeers();
    renderTabBarSummary();
    if (announce) {
      showToast(syncViewEnabled
        ? "已开启【同步视图】：缩放/平移将同步至所有同尺寸标签页（Alt+1~9 无缝秒切对比）"
        : "已关闭【同步视图】：各标签页独立缩放与平移", 2600);
    }
  }

  function resizeViewport() {
    const rect = $("viewportWrap").getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    viewCanvas.width = Math.max(1, Math.round(rect.width * dpr));
    viewCanvas.height = Math.max(1, Math.round(rect.height * dpr));
    viewCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    renderViewport();
  }

  function fitToView() {
    if (!W || !H) return;
    const tf = computeFitTransform(W, H);
    zoom = tf.zoom; panX = tf.panX; panY = tf.panY;
    renderViewport();
  }

  function jumpToBox(x0, y0, x1, y1) {
    if (!W || !H) return;
    const rect = $("viewportWrap").getBoundingClientRect();
    zoom = Math.min(rect.width / (x1 - x0), rect.height / (y1 - y0)) * 0.94;
    panX = rect.width * 0.5 - ((x0 + x1) * 0.5) * zoom;
    panY = rect.height * 0.5 - ((y0 + y1) * 0.5) * zoom;
    renderViewport();
  }

  // ---- Precompute Fast Separable 11px Local Background Luminance ----
  function computeLumaAndLocalBgFromCtx(ctx, docW, docH) {
    const raw = ctx.getImageData(0, 0, docW, docH).data;
    const outLuma = new Uint8Array(docW * docH);
    for (let i = 0; i < docW * docH; i++) {
      const j = i << 2;
      outLuma[i] = (raw[j] * 77 + raw[j + 1] * 150 + raw[j + 2] * 29) >> 8;
    }
    const r = 11;
    const tmp = new Uint8Array(docW * docH);
    const outBg = new Uint8Array(docW * docH);
    for (let y = 0; y < docH; y++) {
      const row = y * docW;
      let sum = 0, cnt = 0;
      const initEnd = Math.min(r, docW - 1);
      for (let x = 0; x <= initEnd; x++) { sum += outLuma[row + x]; cnt++; }
      for (let x = 0; x < docW; x++) {
        tmp[row + x] = (sum / cnt) | 0;
        if (x + r + 1 < docW) { sum += outLuma[row + x + r + 1]; cnt++; }
        if (x - r >= 0) { sum -= outLuma[row + x - r]; cnt--; }
      }
    }
    for (let x = 0; x < docW; x++) {
      let sum = 0, cnt = 0;
      const initEnd = Math.min(r, docH - 1);
      for (let y = 0; y <= initEnd; y++) { sum += tmp[y * docW + x]; cnt++; }
      for (let y = 0; y < docH; y++) {
        outBg[y * docW + x] = (sum / cnt) | 0;
        if (y + r + 1 < docH) { sum += tmp[(y + r + 1) * docW + x]; cnt++; }
        if (y - r >= 0) { sum -= tmp[(y - r) * docW + x]; cnt--; }
      }
    }
    return { outLuma, outBg };
  }

  function computeExteriorBgLabel(docMask, docBgLabel, docW, docH) {
    const q = ensureBfsQueue(docW * docH);
    let minX = docW, maxX = -1, minY = docH, maxY = -1;
    for (let y = 0; y < docH; y++) {
      const row = y * docW;
      for (let x = 0; x < docW; x++) {
        if (docMask[row + x]) {
          if (x < minX) minX = x; if (x > maxX) maxX = x;
          if (y < minY) minY = y; if (y > maxY) maxY = y;
        }
      }
    }
    docBgLabel.fill(1);
    if (maxX >= minX) {
      const bx0 = Math.max(0, minX - 1), by0 = Math.max(0, minY - 1);
      const bx1 = Math.min(docW - 1, maxX + 1), by1 = Math.min(docH - 1, maxY + 1);
      for (let y = by0; y <= by1; y++) docBgLabel.fill(0, y * docW + bx0, y * docW + bx1 + 1);

      let head = 0, tail = 0;
      const seed = (idx) => { if (docMask[idx] === 0 && docBgLabel[idx] === 0) { docBgLabel[idx] = 1; q[tail++] = idx; } };
      for (let x = bx0; x <= bx1; x++) { seed(by0 * docW + x); seed(by1 * docW + x); }
      for (let y = by0 + 1; y < by1; y++) { seed(y * docW + bx0); seed(y * docW + bx1); }

      while (head < tail) {
        const idx = q[head++];
        const x = idx % docW, y = (idx - x) / docW;
        if (x > bx0) { const n = idx - 1; if (docMask[n] === 0 && docBgLabel[n] === 0) { docBgLabel[n] = 1; q[tail++] = n; } }
        if (x < bx1) { const n = idx + 1; if (docMask[n] === 0 && docBgLabel[n] === 0) { docBgLabel[n] = 1; q[tail++] = n; } }
        if (y > by0) { const n = idx - docW; if (docMask[n] === 0 && docBgLabel[n] === 0) { docBgLabel[n] = 1; q[tail++] = n; } }
        if (y < by1) { const n = idx + docW; if (docMask[n] === 0 && docBgLabel[n] === 0) { docBgLabel[n] = 1; q[tail++] = n; } }
      }
    }
  }

  // ---- Shared 256x256 Tile Pool & Per-Tab CoW Undo ----
  function syncTilePoolForDims(docW, docH) {
    tCols = Math.ceil(docW / TILE);
    tRows = Math.ceil(docH / TILE);
    const n = tCols * tRows;
    while (tileCanvases.length < n) {
      tileCanvases.push(null);
      tileCtxs.push(null);
    }
    if (!tileNonEmpty || tileNonEmpty.length !== n) {
      tileNonEmpty = new Uint8Array(n);
    } else {
      tileNonEmpty.fill(0);
    }
    pendingTiles.clear();
  }

  function tileBounds(ti) {
    const tx = ti % tCols, ty = (ti - tx) / tCols;
    const x0 = tx * TILE, y0 = ty * TILE;
    const x1 = Math.min(W, x0 + TILE), y1 = Math.min(H, y0 + TILE);
    return [x0, y0, x1, y1, x1 - x0, y1 - y0];
  }

  function snapshotTileMask(ti) {
    const [x0, y0, , , tw, th] = tileBounds(ti);
    const snap = new Uint8Array(tw * th);
    for (let y = 0; y < th; y++) {
      const gRow = (y0 + y) * W + x0;
      snap.set(mask.subarray(gRow, gRow + tw), y * tw);
    }
    return snap;
  }

  function restoreTileMask(ti, snap) {
    const [x0, y0, , , tw, th] = tileBounds(ti);
    for (let y = 0; y < th; y++) {
      mask.set(snap.subarray(y * tw, y * tw + tw), (y0 + y) * W + x0);
    }
  }

  function ensureTileSnapshot(map, x0, y0, x1, y1) {
    const tx0 = Math.max(0, Math.floor(x0 / TILE));
    const ty0 = Math.max(0, Math.floor(y0 / TILE));
    const tx1 = Math.min(tCols - 1, Math.floor(x1 / TILE));
    const ty1 = Math.min(tRows - 1, Math.floor(y1 / TILE));
    for (let ty = ty0; ty <= ty1; ty++) {
      for (let tx = tx0; tx <= tx1; tx++) {
        const ti = ty * tCols + tx;
        if (!map.has(ti)) map.set(ti, snapshotTileMask(ti));
      }
    }
  }

  function markRectTilesDirty(x0, y0, x1, y1) {
    const pad = lineWidth + 1;
    const tx0 = Math.max(0, Math.floor((x0 - pad) / TILE));
    const ty0 = Math.max(0, Math.floor((y0 - pad) / TILE));
    const tx1 = Math.min(tCols - 1, Math.floor((x1 + pad) / TILE));
    const ty1 = Math.min(tRows - 1, Math.floor((y1 + pad) / TILE));
    for (let ty = ty0; ty <= ty1; ty++) {
      for (let tx = tx0; tx <= tx1; tx++) pendingTiles.add(ty * tCols + tx);
    }
    scheduleFlush();
  }

  function commitTileUndo(beforeMap, label = "笔刷微调") {
    if (!beforeMap || !beforeMap.size || !activeDoc) return;
    const patches = [];
    for (const [ti, before] of beforeMap.entries()) {
      const after = snapshotTileMask(ti);
      let diff = false;
      for (let i = 0; i < before.length; i++) if (before[i] !== after[i]) { diff = true; break; }
      if (diff) patches.push({ ti, before, after });
    }
    if (!patches.length) return;
    undoStack.push({ label, patches });
    if (undoStack.length > MAX_UNDO) undoStack.shift();
    redoStack.length = 0;
    activeDoc.cachedStats = null;
    setDirty(true);
    updateUndoButtons();
  }

  function setDirty(flag) {
    isDirty = !!flag;
    if (activeDoc) activeDoc.isDirty = isDirty;
    renderTabBar();
  }

  function renderTabBarSummary() {
    const sumEl = $("docTabSummary");
    if (!sumEl) return;
    if (!docs.length) {
      sumEl.textContent = "0 个工程";
      return;
    }
    const idx = docs.indexOf(activeDoc) + 1;
    const syncTxt = syncViewEnabled ? " · 视图同步中" : "";
    sumEl.textContent = `${idx}/${docs.length} 工程${syncTxt}`;
  }

  function renderTabBar() {
    const wrap = $("docTabsScroll");
    if (!wrap) return;
    wrap.innerHTML = "";
    docs.forEach((d, idx) => {
      const tab = document.createElement("div");
      const isAct = d === activeDoc;
      tab.className = `ad-doctab${isAct ? " active" : ""}${d.isDirty ? " dirty" : ""}`;
      const zoomPct = Math.round((isAct ? zoom : d.zoom) * 100);
      tab.title = `${d.imgName} (${d.W}×${d.H} @ ${zoomPct}%)${d.probU8 ? " · 已挂载概率图" : ""}${idx < 9 ? ` · 快捷键 Alt+${idx + 1}` : ""}`;

      if (idx < 9) {
        const numSpan = document.createElement("span");
        numSpan.className = "ad-doctab-idx";
        numSpan.textContent = String(idx + 1);
        tab.appendChild(numSpan);
      }

      const titleSpan = document.createElement("span");
      titleSpan.className = "ad-doctab-title";
      titleSpan.textContent = d.stem;
      tab.appendChild(titleSpan);

      if (d.probU8) {
        const pBadge = document.createElement("span");
        pBadge.className = "ad-doctab-prob";
        pBadge.textContent = "P";
        pBadge.title = "已挂载神经网络概率图 (.npy / .png)";
        tab.appendChild(pBadge);
      }

      const dirtySpan = document.createElement("span");
      dirtySpan.className = "dirty-dot";
      dirtySpan.textContent = "*";
      dirtySpan.title = "有未保存的微调修改";
      tab.appendChild(dirtySpan);

      const closeBtn = document.createElement("button");
      closeBtn.className = "ad-doctab-close";
      closeBtn.textContent = "×";
      closeBtn.title = `关闭 ${d.stem}`;
      closeBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        closeDocById(d.id);
      });
      tab.appendChild(closeBtn);

      tab.addEventListener("click", () => {
        if (d !== activeDoc) activateDoc(d);
      });
      wrap.appendChild(tab);
      if (isAct) tab.scrollIntoView({ block: "nearest", inline: "nearest" });
    });
    renderTabBarSummary();
  }

  function updateUndoButtons() {
    $("btnUndo").disabled = undoStack.length === 0;
    $("btnRedo").disabled = redoStack.length === 0;
    if (Chrome) Chrome.renderHistoryList(undoStack, redoStack, activeDoc ? activeDoc.stem : "");
  }

  function doUndo() {
    if (cvPreviewActive) { cancelCvRoiPreview(); return; }
    if (!undoStack.length || !activeDoc) return;
    const entry = undoStack.pop();
    redoStack.push(entry);
    for (const p of entry.patches) { restoreTileMask(p.ti, p.before); markTileNeighborsDirty(p.ti); }
    activeDoc.cachedStats = null;
    setDirty(undoStack.length > 0);
    updateUndoButtons();
    syncTopologyDiffAndDraw();
  }

  function doRedo() {
    if (cvPreviewActive) cancelCvRoiPreview(true);
    if (!redoStack.length || !activeDoc) return;
    const entry = redoStack.pop();
    undoStack.push(entry);
    for (const p of entry.patches) { restoreTileMask(p.ti, p.after); markTileNeighborsDirty(p.ti); }
    activeDoc.cachedStats = null;
    setDirty(true);
    updateUndoButtons();
    syncTopologyDiffAndDraw();
  }

  function markTileNeighborsDirty(ti) {
    const tx = ti % tCols, ty = (ti - tx) / tCols;
    for (let dy = -1; dy <= 1; dy++) {
      const ny = ty + dy; if (ny < 0 || ny >= tRows) continue;
      for (let dx = -1; dx <= 1; dx++) {
        const nx = tx + dx; if (nx < 0 || nx >= tCols) continue;
        pendingTiles.add(ny * tCols + nx);
      }
    }
  }

  // ---- Render a Single 256x256 Tile (< 0.3 ms!) ----
  function renderSingleTile(ti) {
    const [x0, y0, x1, y1, tw, th] = tileBounds(ti);
    const hx0 = Math.max(0, x0 - 2), hy0 = Math.max(0, y0 - 2);
    const hx1 = Math.min(W, x1 + 2), hy1 = Math.min(H, y1 + 2);
    let anyFg = false;
    outer: for (let y = hy0; y < hy1; y++) {
      const row = y * W;
      for (let x = hx0; x < hx1; x++) {
        if (mask[row + x] === 1) { anyFg = true; break outer; }
      }
    }
    if (!anyFg) {
      tileNonEmpty[ti] = 0;
      if (tileCtxs[ti] && tileCanvases[ti]) tileCtxs[ti].clearRect(0, 0, tileCanvases[ti].width, tileCanvases[ti].height);
      return;
    }

    let c = tileCanvases[ti], ctx = tileCtxs[ti];
    if (!c) {
      c = document.createElement("canvas");
      c.width = tw; c.height = th;
      ctx = c.getContext("2d");
      tileCanvases[ti] = c;
      tileCtxs[ti] = ctx;
    } else if (c.width !== tw || c.height !== th) {
      c.width = tw; c.height = th;
    }
    const imgData = getTileImageData(ctx, tw, th);
    const data = imgData.data;
    data.fill(0);

    const fAlpha = Math.round((fillAlpha / 100) * 255);
    const thick2 = lineWidth >= 2;
    let drewAny = false;

    for (let y = y0; y < y1; y++) {
      const row = y * W;
      const outRow = (y - y0) * tw;
      const hasUp = y > 0, hasDn = y + 1 < H;
      for (let x = x0; x < x1; x++) {
        const i = row + x;
        const m = mask[i];
        if (m === 1) {
          if ((x === 0 || x + 1 === W || y === 0 || y + 1 === H) && showRed) {
            const oi = (outRow + (x - x0)) << 2;
            data[oi] = 255; data[oi + 1] = 0; data[oi + 2] = 0; data[oi + 3] = 255;
            drewAny = true;
          } else if (fAlpha > 0 && showRed) {
            const oi = (outRow + (x - x0)) << 2;
            data[oi] = 255; data[oi + 1] = 40; data[oi + 2] = 40; data[oi + 3] = fAlpha;
            drewAny = true;
          }
        } else {
          const hasL = x > 0, hasR = x + 1 < W;
          let touches =
            (hasL && mask[i - 1] === 1) ||
            (hasR && mask[i + 1] === 1) ||
            (hasUp && mask[i - W] === 1) ||
            (hasDn && mask[i + W] === 1) ||
            (hasUp && hasL && mask[i - W - 1] === 1) ||
            (hasUp && hasR && mask[i - W + 1] === 1) ||
            (hasDn && hasL && mask[i + W - 1] === 1) ||
            (hasDn && hasR && mask[i + W + 1] === 1);
          if (!touches && thick2 && x > 1 && x + 2 < W && y > 1 && y + 2 < H) {
            touches =
              mask[i - 2] === 1 || mask[i + 2] === 1 ||
              mask[i - 2 * W] === 1 || mask[i + 2 * W] === 1;
          }
          if (touches) {
            if (bgLabel[i] === 1 && showRed) {
              const oi = (outRow + (x - x0)) << 2;
              data[oi] = 255; data[oi + 1] = 0; data[oi + 2] = 0; data[oi + 3] = 255;
              drewAny = true;
            } else if (bgLabel[i] === 0 && showBlue) {
              const oi = (outRow + (x - x0)) << 2;
              data[oi] = 0; data[oi + 1] = 0; data[oi + 2] = 255; data[oi + 3] = 255;
              drewAny = true;
            }
          }
        }
      }
    }
    ctx.putImageData(imgData, 0, 0);
    tileNonEmpty[ti] = drewAny ? 1 : 0;
  }

  function scheduleFlush() {
    if (rafScheduled) return;
    rafScheduled = true;
    requestAnimationFrame(() => {
      rafScheduled = false;
      if (pendingTiles.size && W && H) {
        for (const ti of pendingTiles) renderSingleTile(ti);
        pendingTiles.clear();
      }
      renderViewport();
    });
  }

  function syncTopologyDiffAndDraw(forceAllTiles = false) {
    if (!mask || !W || !H) return;
    const prevBg = forceAllTiles ? null : bgLabel.slice();
    computeExteriorBgLabel(mask, bgLabel, W, H);

    if (forceAllTiles) {
      for (let ti = 0; ti < tCols * tRows; ti++) renderSingleTile(ti);
      pendingTiles.clear();
    } else {
      for (let ty = 0; ty < tRows; ty++) {
        const y0 = ty * TILE, y1 = Math.min(H, y0 + TILE);
        for (let tx = 0; tx < tCols; tx++) {
          const ti = ty * tCols + tx;
          if (pendingTiles.has(ti)) continue;
          const x0 = tx * TILE, x1 = Math.min(W, x0 + TILE);
          let changed = false;
          chk: for (let y = y0; y < y1; y++) {
            const r = y * W;
            for (let x = x0; x < x1; x++) {
              if (bgLabel[r + x] !== prevBg[r + x]) { changed = true; break chk; }
            }
          }
          if (changed) markTileNeighborsDirty(ti);
        }
      }
      for (const ti of pendingTiles) renderSingleTile(ti);
      pendingTiles.clear();
    }
    if (activeDoc) activeDoc.cachedStats = null;
    renderViewport();
    scheduleStatsBadge();
  }

  function scheduleStatsBadge() {
    clearTimeout(statsTimer);
    statsTimer = setTimeout(updateStatsBadgeNow, 180);
  }

  function applyStatsToDom(st) {
    if (!st || !W || !H) {
      $("stRes").textContent = "--";
      $("stRed").textContent = "0";
      $("stBlue").textContent = "0";
      $("stPx").textContent = "0";
      if ($("lyrRedCnt")) $("lyrRedCnt").textContent = "0";
      if ($("lyrBlueCnt")) $("lyrBlueCnt").textContent = "0";
      return;
    }
    $("stRes").textContent = `${W}×${H}`;
    $("stRed").textContent = String(st.nRed);
    $("stBlue").textContent = String(st.nBlue);
    $("stPx").textContent = `${st.crackPx.toLocaleString()} (${((100 * st.crackPx) / (W * H)).toFixed(2)}%)`;
    const lr = $("lyrRedCnt"), lb = $("lyrBlueCnt");
    if (lr) lr.textContent = String(st.nRed);
    if (lb) lb.textContent = String(st.nBlue);
  }

  function updateStatsBadgeNow() {
    if (!mask || !W || !H) { applyStatsToDom(null); return; }
    if (activeDoc && activeDoc.cachedStats) {
      applyStatsToDom(activeDoc.cachedStats);
      return;
    }
    const q = ensureBfsQueue(W * H);
    let crackPx = 0;
    for (let i = 0; i < W * H; i++) if (mask[i]) crackPx++;
    const vis = new Uint8Array(W * H);
    let nRed = 0, nBlue = 0;
    for (let i = 0; i < W * H; i++) {
      if (mask[i] === 1 && !vis[i]) {
        nRed++;
        let qh = 0, qt = 0;
        vis[i] = 1; q[qt++] = i;
        while (qh < qt) {
          const cur = q[qh++], cx = cur % W, cy = (cur - cx) / W;
          for (let dy = -1; dy <= 1; dy++) {
            const ny = cy + dy; if (ny < 0 || ny >= H) continue;
            const r = ny * W;
            for (let dx = -1; dx <= 1; dx++) {
              const nx = cx + dx; if (nx < 0 || nx >= W) continue;
              const ni = r + nx;
              if (mask[ni] === 1 && !vis[ni]) { vis[ni] = 1; q[qt++] = ni; }
            }
          }
        }
      } else if (mask[i] === 0 && bgLabel[i] === 0 && !vis[i]) {
        nBlue++;
        let qh = 0, qt = 0;
        vis[i] = 1; q[qt++] = i;
        while (qh < qt) {
          const cur = q[qh++], cx = cur % W, cy = (cur - cx) / W;
          if (cx > 0 && mask[cur - 1] === 0 && bgLabel[cur - 1] === 0 && !vis[cur - 1]) { vis[cur - 1] = 1; q[qt++] = cur - 1; }
          if (cx + 1 < W && mask[cur + 1] === 0 && bgLabel[cur + 1] === 0 && !vis[cur + 1]) { vis[cur + 1] = 1; q[qt++] = cur + 1; }
          if (cy > 0 && mask[cur - W] === 0 && bgLabel[cur - W] === 0 && !vis[cur - W]) { vis[cur - W] = 1; q[qt++] = cur - W; }
          if (cy + 1 < H && mask[cur + W] === 0 && bgLabel[cur + W] === 0 && !vis[cur + W]) { vis[cur + W] = 1; q[qt++] = cur + W; }
        }
      }
    }
    const st = { crackPx, nRed, nBlue };
    if (activeDoc) activeDoc.cachedStats = st;
    applyStatsToDom(st);
  }

  // ---- 120-FPS Viewport Paint ----
  function renderViewport() {
    const rect = $("viewportWrap").getBoundingClientRect();
    viewCtx.clearRect(0, 0, rect.width, rect.height);
    if (!W || !H) {
      $("hudZoom").textContent = "--";
      return;
    }

    syncViewportToPeers();

    viewCtx.save();
    viewCtx.fillStyle = "rgba(0,0,0,0.45)";
    viewCtx.fillRect(panX + 3, panY + 3, W * zoom, H * zoom);
    viewCtx.restore();

    viewCtx.imageSmoothingEnabled = zoom < 1.5;
    const sx0 = Math.max(0, Math.floor(-panX / zoom));
    const sy0 = Math.max(0, Math.floor(-panY / zoom));
    const sx1 = Math.min(W, Math.ceil((rect.width - panX) / zoom));
    const sy1 = Math.min(H, Math.ceil((rect.height - panY) / zoom));
    const sw = sx1 - sx0, sh = sy1 - sy0;

    if (sw > 0 && sh > 0) {
      if (!showOrig || origOpacity < 100) {
        viewCtx.save();
        viewCtx.fillStyle = "#2b2b2b";
        viewCtx.fillRect(panX, panY, W * zoom, H * zoom);
        viewCtx.fillStyle = "#3a3a3a";
        const sq = 10;
        const rx0 = Math.max(0, Math.floor(panX)), ry0 = Math.max(0, Math.floor(panY));
        const rx1 = Math.min(rect.width, Math.ceil(panX + W * zoom));
        const ry1 = Math.min(rect.height, Math.ceil(panY + H * zoom));
        for (let cy = ry0; cy < ry1; cy += sq) {
          const odd = (Math.floor((cy - ry0) / sq) & 1);
          for (let cx = rx0 + (odd ? sq : 0); cx < rx1; cx += sq * 2) {
            viewCtx.fillRect(cx, cy, Math.min(sq, rx1 - cx), Math.min(sq, ry1 - cy));
          }
        }
        viewCtx.restore();
      }
      if (showOrig && origOpacity > 0) {
        viewCtx.save();
        viewCtx.globalAlpha = origOpacity / 100;
        viewCtx.drawImage(imgCanvas, sx0, sy0, sw, sh, sx0 * zoom + panX, sy0 * zoom + panY, sw * zoom, sh * zoom);
        viewCtx.restore();
      }
      if (!hideOv && !tabDown && annOpacity > 0) {
        viewCtx.save();
        viewCtx.globalAlpha = annOpacity / 100;
        viewCtx.imageSmoothingEnabled = false;
        const tx0 = Math.max(0, Math.floor(sx0 / TILE));
        const ty0 = Math.max(0, Math.floor(sy0 / TILE));
        const tx1 = Math.min(tCols - 1, Math.floor((sx1 - 1) / TILE));
        const ty1 = Math.min(tRows - 1, Math.floor((sy1 - 1) / TILE));
        for (let ty = ty0; ty <= ty1; ty++) {
          for (let tx = tx0; tx <= tx1; tx++) {
            const ti = ty * tCols + tx;
            if (!tileNonEmpty[ti] || !tileCanvases[ti]) continue;
            const c = tileCanvases[ti];
            viewCtx.drawImage(c, tx * TILE * zoom + panX, ty * TILE * zoom + panY, c.width * zoom, c.height * zoom);
          }
        }
        viewCtx.restore();
      }
    }

    viewCtx.strokeStyle = "#181818";
    viewCtx.lineWidth = 1;
    viewCtx.strokeRect(panX - 0.5, panY - 0.5, W * zoom + 1, H * zoom + 1);

    if (tool === "poly" && polyPts.length > 0) {
      viewCtx.save();
      const strokeCol = polyMode === "cut" ? "#38bdf8" : (polyMode === "stroke" ? "#facc15" : "#ff4d4d");
      const fillCol = polyMode === "cut" ? "rgba(56,189,248,0.16)" : "rgba(255,60,60,0.16)";
      const sp = polyPts.map((p) => imgToScreen(p.x, p.y));

      if (polyMode !== "stroke" && sp.length >= 3) {
        viewCtx.beginPath();
        viewCtx.moveTo(sp[0][0], sp[0][1]);
        for (let i = 1; i < sp.length; i++) viewCtx.lineTo(sp[i][0], sp[i][1]);
        viewCtx.closePath();
        viewCtx.fillStyle = fillCol;
        viewCtx.fill();
      }

      viewCtx.beginPath();
      viewCtx.moveTo(sp[0][0], sp[0][1]);
      for (let i = 1; i < sp.length; i++) viewCtx.lineTo(sp[i][0], sp[i][1]);
      viewCtx.strokeStyle = strokeCol;
      viewCtx.lineWidth = polyMode === "stroke" ? Math.max(1.5, polyWidth * zoom) : 1.75;
      viewCtx.lineJoin = "round";
      viewCtx.lineCap = "round";
      viewCtx.stroke();

      if (hoverX >= 0 && draggingNodeIdx < 0) {
        const [hx, hy] = imgToScreen(hoverX, hoverY);
        const snapClose = polyMode !== "stroke" && sp.length >= 3 && Math.hypot(hx - sp[0][0], hy - sp[0][1]) <= 12;
        viewCtx.beginPath();
        viewCtx.setLineDash([5, 4]);
        viewCtx.moveTo(sp[sp.length - 1][0], sp[sp.length - 1][1]);
        viewCtx.lineTo(snapClose ? sp[0][0] : hx, snapClose ? sp[0][1] : hy);
        viewCtx.strokeStyle = "#ffffff";
        viewCtx.lineWidth = 1.2;
        viewCtx.stroke();
        viewCtx.setLineDash([]);
        if (snapClose) {
          viewCtx.beginPath();
          viewCtx.arc(sp[0][0], sp[0][1], 9, 0, Math.PI * 2);
          viewCtx.strokeStyle = "#22c55e";
          viewCtx.lineWidth = 2.2;
          viewCtx.stroke();
        }
      }

      for (let i = 0; i < sp.length; i++) {
        viewCtx.beginPath();
        viewCtx.arc(sp[i][0], sp[i][1], i === 0 ? 5 : 3.8, 0, Math.PI * 2);
        viewCtx.fillStyle = i === 0 ? "#22c55e" : "#ffffff";
        viewCtx.fill();
        viewCtx.strokeStyle = "#0f172a";
        viewCtx.lineWidth = 1.4;
        viewCtx.stroke();
      }
      viewCtx.restore();
    }

    if (cvBox) {
      const [bx0, by0] = imgToScreen(cvBox.x0, cvBox.y0);
      const [bx1, by1] = imgToScreen(cvBox.x1, cvBox.y1);
      const bw = Math.max(1, bx1 - bx0);
      const bh = Math.max(1, by1 - by0);
      viewCtx.save();
      viewCtx.fillStyle = cvPreviewActive ? "rgba(38, 128, 235, 0.06)" : "rgba(245, 158, 11, 0.09)";
      viewCtx.fillRect(bx0, by0, bw, bh);
      viewCtx.strokeStyle = "#0f172a";
      viewCtx.lineWidth = 3;
      viewCtx.strokeRect(bx0, by0, bw, bh);
      viewCtx.setLineDash([6, 4]);
      viewCtx.strokeStyle = cvPreviewActive ? "#38bdf8" : "#f59e0b";
      viewCtx.lineWidth = 1.6;
      viewCtx.strokeRect(bx0, by0, bw, bh);
      viewCtx.setLineDash([]);

      const tagTxt = cvLastMeta && cvPreviewActive
        ? `CV [${cvParams.algo.slice(0, 2).toUpperCase()}] ${cvBox.x1 - cvBox.x0}×${cvBox.y1 - cvBox.y0} | +${cvLastMeta.addedPx}/-${cvLastMeta.removedPx} px (${cvLastMeta.elapsedMs}ms) · Enter确认 / Esc还原`
        : `选区 ${Math.round(cvBox.x1 - cvBox.x0)}×${Math.round(cvBox.y1 - cvBox.y0)} px`;
      viewCtx.font = "600 11px Consolas, 'Microsoft YaHei', sans-serif";
      const tw = viewCtx.measureText(tagTxt).width + 12;
      const ly = Math.max(4, by0 - 22);
      viewCtx.fillStyle = "rgba(18, 24, 34, 0.88)";
      viewCtx.fillRect(bx0, ly, tw, 18);
      viewCtx.strokeStyle = cvPreviewActive ? "#38bdf8" : "#f59e0b";
      viewCtx.lineWidth = 1;
      viewCtx.strokeRect(bx0, ly, tw, 18);
      viewCtx.fillStyle = "#eef6ff";
      viewCtx.fillText(tagTxt, bx0 + 6, ly + 13);
      viewCtx.restore();
    }

    if (hoverX >= 0 && !isPanning && !spaceDown && tool !== "poly" && tool !== "cvbox" && tool !== "hand" && tool !== "zoom") {
      const [cx, cy] = imgToScreen(hoverX, hoverY);
      const cr = Math.max(2, radius * zoom);
      viewCtx.save();
      viewCtx.beginPath();
      if (tool === "delblob") {
        viewCtx.strokeStyle = "#facc15"; viewCtx.lineWidth = 1.5;
        viewCtx.moveTo(cx - 10, cy); viewCtx.lineTo(cx + 10, cy);
        viewCtx.moveTo(cx, cy - 10); viewCtx.lineTo(cx, cy + 10);
      } else {
        const colMap = { wake: "#22c55e", snap: "#f59e0b", island: "#3b82f6", erase: "#f43f5e", pen: "#ef4444" };
        viewCtx.strokeStyle = colMap[tool] || "#fff";
        viewCtx.lineWidth = 1.5;
        viewCtx.arc(cx, cy, cr, 0, Math.PI * 2);
      }
      viewCtx.stroke();
      viewCtx.restore();
    }
    $("hudZoom").textContent = `${Math.round(zoom * 100)}%`;
    if (Chrome) {
      Chrome.drawRulers(zoom, panX, panY, hoverX, hoverY);
      Chrome.drawNavigatorBox(W, H, zoom, panX, panY);
    }
  }

  // ---- O(1)-Bg Ultra-Fast Brush Stamp ----
  function stampOnly(cx, cy) {
    const r = Math.max(1, radius), r2 = r * r;
    const x0 = Math.max(0, Math.floor(cx - r)), y0 = Math.max(0, Math.floor(cy - r));
    const x1 = Math.min(W - 1, Math.ceil(cx + r)), y1 = Math.min(H - 1, Math.ceil(cy + r));
    ensureTileSnapshot(strokeTileBefore, x0, y0, x1, y1);

    if (tool === "pen" || tool === "erase") {
      const val = tool === "pen" ? 1 : 0;
      for (let y = y0; y <= y1; y++) {
        const dy2 = (y - cy) * (y - cy), row = y * W;
        for (let x = x0; x <= x1; x++) {
          if ((x - cx) * (x - cx) + dy2 <= r2) {
            mask[row + x] = val;
            if (val === 0) bgLabel[row + x] = 1;
          }
        }
      }
    } else if (tool === "wake") {
      const probThr = Math.max(15, Math.round(wakeDelta * 3.5));
      const softCut = wakeDelta * 0.72;
      for (let y = y0; y <= y1; y++) {
        const dy2 = (y - cy) * (y - cy), row = y * W;
        for (let x = x0; x <= x1; x++) {
          if ((x - cx) * (x - cx) + dy2 > r2) continue;
          const idx = row + x;
          if (mask[idx] === 1) continue;
          const darkDiff = localBg[idx] - luma[idx];
          if (darkDiff >= wakeDelta || (probU8 && probU8[idx] >= probThr)) {
            if ((x > 0 && (mask[idx - 1] || localBg[idx - 1] - luma[idx - 1] >= softCut)) ||
                (x + 1 < W && (mask[idx + 1] || localBg[idx + 1] - luma[idx + 1] >= softCut)) ||
                (y > 0 && (mask[idx - W] || localBg[idx - W] - luma[idx - W] >= softCut)) ||
                (y + 1 < H && (mask[idx + W] || localBg[idx + W] - luma[idx + W] >= softCut))) {
              mask[idx] = 1;
            }
          }
        }
      }
    } else if (tool === "snap") {
      const outerR = r + 10, rOut2 = outerR * outerR;
      const ax0 = Math.max(0, Math.floor(cx - outerR)), ay0 = Math.max(0, Math.floor(cy - outerR));
      const ax1 = Math.min(W - 1, Math.ceil(cx + outerR)), ay1 = Math.min(H - 1, Math.ceil(cy + outerR));
      let sum = 0, sum2 = 0, cnt = 0;
      for (let y = ay0; y <= ay1; y += 2) {
        const dy2 = (y - cy) * (y - cy), row = y * W;
        for (let x = ax0; x <= ax1; x += 2) {
          const d2 = (x - cx) * (x - cx) + dy2;
          if (d2 > r2 && d2 <= rOut2 && mask[row + x] === 0) {
            const v = luma[row + x]; sum += v; sum2 += v * v; cnt++;
          }
        }
      }
      const mean = cnt >= 10 ? sum / cnt : localBg[Math.min(H - 1, Math.max(0, cy | 0)) * W + Math.min(W - 1, Math.max(0, cx | 0))];
      const std = cnt >= 10 ? Math.max(7.0, Math.sqrt(Math.max(0, sum2 / cnt - mean * mean))) : 12.0;
      const darkCut = mean - snapK * std, brightCut = mean + (snapK + 0.35) * std;
      for (let y = y0; y <= y1; y++) {
        const dy2 = (y - cy) * (y - cy), row = y * W;
        for (let x = x0; x <= x1; x++) {
          if ((x - cx) * (x - cx) + dy2 > r2) continue;
          const v = luma[row + x];
          if (v <= darkCut || v >= brightCut || (probU8 && probU8[row + x] >= 75)) mask[row + x] = 1;
        }
      }
    } else if (tool === "island") {
      for (let y = y0; y <= y1; y++) {
        const dy2 = (y - cy) * (y - cy), row = y * W;
        for (let x = x0; x <= x1; x++) {
          if ((x - cx) * (x - cx) + dy2 > r2) continue;
          const idx = row + x;
          if (localBg[idx] - luma[idx] < 24) { mask[idx] = 0; bgLabel[idx] = 0; }
        }
      }
    }
    return [x0, y0, x1, y1];
  }

  function strokeLine(x0, y0, x1, y1) {
    const dist = Math.hypot(x1 - x0, y1 - y0);
    const step = Math.max(1.5, radius * 0.4);
    const n = Math.max(1, Math.ceil(dist / step));
    let bx0 = W, by0 = H, bx1 = 0, by1 = 0;
    for (let i = 0; i <= n; i++) {
      const t = i / n;
      const [sx0, sy0, sx1, sy1] = stampOnly(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t);
      if (sx0 < bx0) bx0 = sx0; if (sy0 < by0) by0 = sy0;
      if (sx1 > bx1) bx1 = sx1; if (sy1 > by1) by1 = sy1;
    }
    markRectTilesDirty(bx0, by0, bx1, by1);
  }

  // ---- Tool 7: Pen / Polyline Rasterizer ----
  function commitPolyline(overrideMode = null) {
    const mode = overrideMode || polyMode;
    const minPts = mode === "stroke" ? 2 : 3;
    if (polyPts.length < minPts) {
      showToast(mode === "stroke" ? "画细线至少需要 2 个锚点" : "闭合区域至少需要 3 个锚点");
      return;
    }
    let minX = W, minY = H, maxX = 0, maxY = 0;
    for (const p of polyPts) {
      if (p.x < minX) minX = p.x; if (p.y < minY) minY = p.y;
      if (p.x > maxX) maxX = p.x; if (p.y > maxY) maxY = p.y;
    }
    const pad = mode === "stroke" ? polyWidth + 4 : 4;
    const x0 = Math.max(0, Math.floor(minX - pad));
    const y0 = Math.max(0, Math.floor(minY - pad));
    const x1 = Math.min(W - 1, Math.ceil(maxX + pad));
    const y1 = Math.min(H - 1, Math.ceil(maxY + pad));
    const rw = x1 - x0 + 1, rh = y1 - y0 + 1;
    if (rw <= 0 || rh <= 0) return;

    const beforeMap = new Map();
    ensureTileSnapshot(beforeMap, x0, y0, x1, y1);

    const tmp = document.createElement("canvas");
    tmp.width = rw; tmp.height = rh;
    const ctx = tmp.getContext("2d");
    ctx.clearRect(0, 0, rw, rh);
    ctx.beginPath();
    ctx.moveTo(polyPts[0].x - x0, polyPts[0].y - y0);
    for (let i = 1; i < polyPts.length; i++) ctx.lineTo(polyPts[i].x - x0, polyPts[i].y - y0);
    if (mode === "stroke") {
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = polyWidth;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.stroke();
    } else {
      ctx.closePath();
      ctx.fillStyle = "#ffffff";
      ctx.fill();
    }
    const d = ctx.getImageData(0, 0, rw, rh).data;
    const targetVal = mode === "cut" ? 0 : 1;
    for (let ly = 0; ly < rh; ly++) {
      const gRow = (y0 + ly) * W + x0;
      const pRow = ly * rw;
      for (let lx = 0; lx < rw; lx++) {
        if (d[((pRow + lx) << 2) + 3] >= 96) mask[gRow + lx] = targetVal;
      }
    }

    polyPts = [];
    draggingNodeIdx = -1;
    const histNames = { fill: "钢笔填裂纹", cut: "钢笔挖蓝岛", stroke: `钢笔细线(${polyWidth}px)` };
    commitTileUndo(beforeMap, histNames[mode] || "钢笔折线");
    markRectTilesDirty(x0, y0, x1, y1);
    syncTopologyDiffAndDraw();
    const labelMap = { fill: "已填充折线裂纹区域", cut: "已挖空折线区域（蓝岛/擦除）", stroke: `已绘制 ${polyWidth}px 折线细纹` };
    showToast(labelMap[mode]);
  }

  function findHitPolyNode(sx, sy) {
    for (let i = 0; i < polyPts.length; i++) {
      const [nx, ny] = imgToScreen(polyPts[i].x, polyPts[i].y);
      if (Math.hypot(sx - nx, sy - ny) <= 9) return i;
    }
    return -1;
  }

  // ---- Click-Delete Connected Blob / Clean Noise / Fill Holes / Neural Prob ----
  function clickDeleteAt(ix, iy, shiftKey) {
    if (!mask) return;
    const q = ensureBfsQueue(W * H);
    const x = Math.floor(ix), y = Math.floor(iy);
    if (x < 0 || x >= W || y < 0 || y >= H) return;
    const start = y * W + x;
    if (!shiftKey) {
      let seed = mask[start] === 1 ? start : -1;
      if (seed < 0) {
        srch: for (let d = 1; d <= 5; d++) {
          for (let dy = -d; dy <= d; dy++) {
            for (let dx = -d; dx <= d; dx++) {
              const nx = x + dx, ny = y + dy;
              if (nx >= 0 && nx < W && ny >= 0 && ny < H && mask[ny * W + nx] === 1) { seed = ny * W + nx; break srch; }
            }
          }
        }
      }
      if (seed < 0) { showToast("未点中红边裂纹块"); return; }
      const beforeMap = new Map();
      let head = 0, tail = 0, bx0 = W, by0 = H, bx1 = 0, by1 = 0;
      const vis = new Uint8Array(W * H);
      vis[seed] = 1; q[tail++] = seed;
      while (head < tail) {
        const cur = q[head++], cx = cur % W, cy = (cur - cx) / W;
        if (cx < bx0) bx0 = cx; if (cx > bx1) bx1 = cx;
        if (cy < by0) by0 = cy; if (cy > by1) by1 = cy;
        for (let dy = -1; dy <= 1; dy++) {
          const ny = cy + dy; if (ny < 0 || ny >= H) continue;
          const r = ny * W;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = cx + dx; if (nx < 0 || nx >= W) continue;
            const ni = r + nx;
            if (mask[ni] === 1 && !vis[ni]) { vis[ni] = 1; q[tail++] = ni; }
          }
        }
      }
      ensureTileSnapshot(beforeMap, bx0, by0, bx1, by1);
      for (let k = 0; k < tail; k++) mask[q[k]] = 0;
      commitTileUndo(beforeMap, "点删碎块");
      markRectTilesDirty(bx0, by0, bx1, by1);
      syncTopologyDiffAndDraw();
      showToast(`已一键删除连通块 (${tail.toLocaleString()} px)`);
    } else {
      if (mask[start] !== 0 || bgLabel[start] !== 0) { showToast("按住 Shift 点蓝岛内部可填孔"); return; }
      const beforeMap = new Map();
      let head = 0, tail = 0, bx0 = W, by0 = H, bx1 = 0, by1 = 0;
      const vis = new Uint8Array(W * H);
      vis[start] = 1; q[tail++] = start;
      while (head < tail) {
        const cur = q[head++], cx = cur % W, cy = (cur - cx) / W;
        if (cx < bx0) bx0 = cx; if (cx > bx1) bx1 = cx;
        if (cy < by0) by0 = cy; if (cy > by1) by1 = cy;
        if (cx > 0 && mask[cur - 1] === 0 && bgLabel[cur - 1] === 0 && !vis[cur - 1]) { vis[cur - 1] = 1; q[tail++] = cur - 1; }
        if (cx + 1 < W && mask[cur + 1] === 0 && bgLabel[cur + 1] === 0 && !vis[cur + 1]) { vis[cur + 1] = 1; q[tail++] = cur + 1; }
        if (cy > 0 && mask[cur - W] === 0 && bgLabel[cur - W] === 0 && !vis[cur - W]) { vis[cur - W] = 1; q[tail++] = cur - W; }
        if (cy + 1 < H && mask[cur + W] === 0 && bgLabel[cur + W] === 0 && !vis[cur + W]) { vis[cur + W] = 1; q[tail++] = cur + W; }
      }
      ensureTileSnapshot(beforeMap, bx0, by0, bx1, by1);
      for (let k = 0; k < tail; k++) mask[q[k]] = 1;
      commitTileUndo(beforeMap, "填充单孔");
      markRectTilesDirty(bx0, by0, bx1, by1);
      syncTopologyDiffAndDraw();
      showToast(`已填充孔洞 (${tail.toLocaleString()} px)`);
    }
  }

  function cleanSmallBlobs() {
    if (!mask) return;
    const q = ensureBfsQueue(W * H);
    const beforeMap = new Map();
    const vis = new Uint8Array(W * H);
    let removedBlobs = 0, removedPx = 0;
    for (let i = 0; i < W * H; i++) {
      if (mask[i] === 1 && !vis[i]) {
        let qh = 0, qt = 0, bx0 = W, by0 = H, bx1 = 0, by1 = 0;
        vis[i] = 1; q[qt++] = i;
        while (qh < qt) {
          const cur = q[qh++], cx = cur % W, cy = (cur - cx) / W;
          if (cx < bx0) bx0 = cx; if (cx > bx1) bx1 = cx;
          if (cy < by0) by0 = cy; if (cy > by1) by1 = cy;
          for (let dy = -1; dy <= 1; dy++) {
            const ny = cy + dy; if (ny < 0 || ny >= H) continue;
            const r = ny * W;
            for (let dx = -1; dx <= 1; dx++) {
              const nx = cx + dx; if (nx < 0 || nx >= W) continue;
              const ni = r + nx;
              if (mask[ni] === 1 && !vis[ni]) { vis[ni] = 1; q[qt++] = ni; }
            }
          }
        }
        if (qt < minComp) {
          removedBlobs++; removedPx += qt;
          ensureTileSnapshot(beforeMap, bx0, by0, bx1, by1);
          for (let k = 0; k < qt; k++) mask[q[k]] = 0;
          markRectTilesDirty(bx0, by0, bx1, by1);
        }
      }
    }
    if (removedBlobs > 0) {
      commitTileUndo(beforeMap, `清理噪点(${removedBlobs})`);
      syncTopologyDiffAndDraw();
      showToast(`已清理 ${removedBlobs} 个孤立小噪点 (${removedPx} px)`);
    } else showToast(`没有小于 ${minComp} px 的孤立噪点`);
  }

  function fillTinyHoles() {
    if (!mask) return;
    const q = ensureBfsQueue(W * H);
    const beforeMap = new Map();
    const vis = new Uint8Array(W * H);
    let filledHoles = 0, filledPx = 0;
    for (let i = 0; i < W * H; i++) {
      if (mask[i] === 0 && bgLabel[i] === 0 && !vis[i]) {
        let qh = 0, qt = 0, bx0 = W, by0 = H, bx1 = 0, by1 = 0;
        vis[i] = 1; q[qt++] = i;
        while (qh < qt) {
          const cur = q[qh++], cx = cur % W, cy = (cur - cx) / W;
          if (cx < bx0) bx0 = cx; if (cx > bx1) bx1 = cx;
          if (cy < by0) by0 = cy; if (cy > by1) by1 = cy;
          if (cx > 0 && mask[cur - 1] === 0 && bgLabel[cur - 1] === 0 && !vis[cur - 1]) { vis[cur - 1] = 1; q[qt++] = cur - 1; }
          if (cx + 1 < W && mask[cur + 1] === 0 && bgLabel[cur + 1] === 0 && !vis[cur + 1]) { vis[cur + 1] = 1; q[qt++] = cur + 1; }
          if (cy > 0 && mask[cur - W] === 0 && bgLabel[cur - W] === 0 && !vis[cur - W]) { vis[cur - W] = 1; q[qt++] = cur - W; }
          if (cy + 1 < H && mask[cur + W] === 0 && bgLabel[cur + W] === 0 && !vis[cur + W]) { vis[cur + W] = 1; q[qt++] = cur + W; }
        }
        if (qt < 180) {
          filledHoles++; filledPx += qt;
          ensureTileSnapshot(beforeMap, bx0, by0, bx1, by1);
          for (let k = 0; k < qt; k++) mask[q[k]] = 1;
          markRectTilesDirty(bx0, by0, bx1, by1);
        }
      }
    }
    if (filledHoles > 0) {
      commitTileUndo(beforeMap, `填充微孔(${filledHoles})`);
      syncTopologyDiffAndDraw();
      showToast(`已填充 ${filledHoles} 个微孔 (${filledPx} px)`);
    } else showToast("未发现 <180 px 微孔");
  }

  function applyNeuralProbThreshold() {
    if (!probU8 || !mask) return;
    const q = ensureBfsQueue(W * H);
    const beforeMap = new Map();
    ensureTileSnapshot(beforeMap, 0, 0, W - 1, H - 1);
    const thHiF = parseFloat($("slThHi").value);
    const thLoF = parseFloat($("slThLo").value);
    if (activeDoc) { activeDoc.probHigh = thHiF; activeDoc.probLow = thLoF; }
    const thHi = Math.round(thHiF * 255);
    const thLo = Math.round(thLoF * 255);
    const vis = new Uint8Array(W * H);
    mask.fill(0);
    for (let i = 0; i < W * H; i++) {
      if (probU8[i] >= thLo && !vis[i]) {
        let qh = 0, qt = 0, hasStrong = false;
        vis[i] = 1; q[qt++] = i;
        while (qh < qt) {
          const cur = q[qh++];
          if (probU8[cur] >= thHi) hasStrong = true;
          const cx = cur % W, cy = (cur - cx) / W;
          for (let dy = -1; dy <= 1; dy++) {
            const ny = cy + dy; if (ny < 0 || ny >= H) continue;
            const r = ny * W;
            for (let dx = -1; dx <= 1; dx++) {
              const nx = cx + dx; if (nx < 0 || nx >= W) continue;
              const ni = r + nx;
              if (probU8[ni] >= thLo && !vis[ni]) { vis[ni] = 1; q[qt++] = ni; }
            }
          }
        }
        if (hasStrong && qt >= minComp) for (let k = 0; k < qt; k++) mask[q[k]] = 1;
      }
    }
    commitTileUndo(beforeMap, `概率重算(${thHiF.toFixed(2)}/${thLoF.toFixed(2)})`);
    syncTopologyDiffAndDraw(true);
    showToast(`已按概率双阈值 (${thHiF.toFixed(2)}/${thLoF.toFixed(2)}) 重算当前页 Mask`);
  }

  // ---- Multi-Document Lifecycle: Create, Switch (<20ms!), Attach Aux, Close ----
  function loadImgUrl(url) {
    return new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = url; });
  }

  function rasterizeMaskElementToArray(maskEl, targetMask, docW, docH) {
    const tmp = document.createElement("canvas");
    tmp.width = docW; tmp.height = docH;
    const ctx = tmp.getContext("2d");
    ctx.drawImage(maskEl, 0, 0, docW, docH);
    const d = ctx.getImageData(0, 0, docW, docH).data;
    for (let i = 0; i < docW * docH; i++) targetMask[i] = d[i << 2] > 127 ? 1 : 0;
  }

  async function decodeProbFileForDims(probFile, docW, docH) {
    const low = probFile.name.toLowerCase();
    if (low.endsWith(".npy")) {
      return IO.parseNpyProbBuffer(await probFile.arrayBuffer(), docW, docH);
    }
    const url = URL.createObjectURL(probFile);
    try {
      const im = await loadImgUrl(url);
      const tmp = document.createElement("canvas");
      tmp.width = docW; tmp.height = docH;
      const ctx = tmp.getContext("2d");
      ctx.drawImage(im, 0, 0, docW, docH);
      const d = ctx.getImageData(0, 0, docW, docH).data;
      const out = new Uint8Array(docW * docH);
      for (let i = 0; i < docW * docH; i++) out[i] = d[i << 2];
      return out;
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  function createDocShellFromImage(imgEl, { groupKey, stem, filename }) {
    const docW = imgEl.naturalWidth || imgEl.width;
    const docH = imgEl.naturalHeight || imgEl.height;
    const sourceCanvas = document.createElement("canvas");
    sourceCanvas.width = docW;
    sourceCanvas.height = docH;
    const sourceCtx = sourceCanvas.getContext("2d", { willReadFrequently: true });
    sourceCtx.drawImage(imgEl, 0, 0);

    const docMask = new Uint8Array(docW * docH);
    const docBgLabel = new Uint8Array(docW * docH);
    docBgLabel.fill(1);
    ensureBfsQueue(docW * docH);

    // Inherit synchronized viewport if enabled and a same-dimension peer already exists
    let initTf = computeFitTransform(docW, docH);
    if (syncViewEnabled) {
      const peer = docs.find((p) => p.W === docW && p.H === docH && p.hasView);
      if (peer) initTf = { zoom: peer.zoom, panX: peer.panX, panY: peer.panY };
    }

    return {
      id: nextDocId++,
      groupKey: groupKey || stem,
      stem: stem || IO.deriveCleanStemFromFilename(filename),
      imgName: filename || `${stem}.png`,
      sourceCanvas,
      sourceCtx,
      W: docW,
      H: docH,
      luma: null,
      localBg: null,
      mask: docMask,
      bgLabel: docBgLabel,
      probU8: null,
      probHigh: 0.52,
      probLow: 0.38,
      undoStack: [],
      redoStack: [],
      isDirty: false,
      zoom: initTf.zoom,
      panX: initTf.panX,
      panY: initTf.panY,
      hasView: true,
      cachedStats: null
    };
  }

  function saveActiveDocTransientState() {
    if (!activeDoc) return;
    if (cvPreviewActive) commitCvRoiPreview(true);
    cvBox = null;
    cvDragging = false;
    cvDragStart = null;
    cvPreviewBase = null;
    cvPreviewActive = false;
    cvLastMeta = null;
    updateCvStatusDom();
    activeDoc.zoom = zoom;
    activeDoc.panX = panX;
    activeDoc.panY = panY;
    activeDoc.isDirty = isDirty;
    activeDoc.probU8 = probU8;
    activeDoc.probHigh = parseFloat($("slThHi").value) || 0.52;
    activeDoc.probLow = parseFloat($("slThLo").value) || 0.38;
    polyPts = [];
    draggingNodeIdx = -1;
    isDrawing = false;
    strokeTileBefore = null;
  }

  function activateDoc(doc) {
    if (!doc) return;
    if (activeDoc && activeDoc !== doc) saveActiveDocTransientState();
    clearTimeout(statsTimer);

    activeDoc = doc;
    imgCanvas = doc.sourceCanvas;
    imgCtx = doc.sourceCtx;
    W = doc.W;
    H = doc.H;
    imgName = doc.imgName;
    docStem = doc.stem;
    luma = doc.luma;
    localBg = doc.localBg;
    mask = doc.mask;
    bgLabel = doc.bgLabel;
    probU8 = doc.probU8;
    undoStack = doc.undoStack;
    redoStack = doc.redoStack;
    isDirty = doc.isDirty;
    zoom = doc.zoom;
    panX = doc.panX;
    panY = doc.panY;

    // Sync per-tab Neural Probability card
    $("slThHi").value = doc.probHigh;
    $("valThHi").textContent = Number(doc.probHigh).toFixed(2);
    $("slThLo").value = doc.probLow;
    $("valThLo").textContent = Number(doc.probLow).toFixed(2);
    $("probCard").style.display = probU8 ? "flex" : "none";

    // Rebuild shared 256x256 tile overlay pool for active tab (<15ms!)
    syncTilePoolForDims(W, H);
    for (let ti = 0; ti < tCols * tRows; ti++) renderSingleTile(ti);

    if (Chrome) Chrome.updateNavigatorSource(imgCanvas, W, H);
    updateUndoButtons();
    renderTabBar();
    renderViewport();
    if (doc.cachedStats) applyStatsToDom(doc.cachedStats);
    else scheduleStatsBadge();
  }

  function clearWorkspaceEmpty() {
    clearTimeout(statsTimer);
    activeDoc = null;
    W = 0; H = 0; tCols = 0; tRows = 0;
    luma = localBg = mask = bgLabel = probU8 = null;
    undoStack = []; redoStack = [];
    isDirty = false;
    polyPts = [];
    $("probCard").style.display = "none";
    if (Chrome) Chrome.clearNavigator();
    updateUndoButtons();
    applyStatsToDom(null);
    renderTabBar();
    renderViewport();
  }

  function closeDocById(docId) {
    const idx = docs.findIndex((d) => d.id === docId);
    if (idx < 0) return false;
    const target = docs[idx];
    if (target.isDirty) {
      const ok = window.confirm(`标签页 "${target.stem}" 有未保存的微调修改，确定关闭吗？`);
      if (!ok) return false;
    }
    docs.splice(idx, 1);
    // Immediately release backing memory (~60MB per 4K tab)
    target.luma = target.localBg = target.mask = target.bgLabel = target.probU8 = null;
    target.undoStack.length = 0;
    target.redoStack.length = 0;
    target.sourceCanvas.width = 1;
    target.sourceCanvas.height = 1;

    if (target === activeDoc) {
      if (docs.length > 0) activateDoc(docs[Math.min(idx, docs.length - 1)]);
      else clearWorkspaceEmpty();
    } else {
      renderTabBar();
    }
    return true;
  }

  function switchToTabIndex(idx) {
    if (idx >= 0 && idx < docs.length) activateDoc(docs[idx]);
  }

  function cycleTab(delta) {
    if (docs.length <= 1) return;
    const cur = Math.max(0, docs.indexOf(activeDoc));
    const next = (cur + delta + docs.length) % docs.length;
    activateDoc(docs[next]);
  }

  // ---- Smart Group Loader & Multi-File / Whole-Folder Batch Importer ----
  async function loadDocFromGroup(group, { forceVisReverse = false } = {}) {
    const { primaryFile, primaryMode, maskFile, probFile, stem, groupKey } = group;
    const fileBytes = new Uint8Array(await primaryFile.arrayBuffer());
    const crPj = IO.extractPngChunk(fileBytes, "crPj");
    const url = URL.createObjectURL(new Blob([fileBytes], { type: primaryFile.type || "image/png" }));
    let im;
    try {
      im = await loadImgUrl(url);
    } finally {
      URL.revokeObjectURL(url);
    }

    const doc = createDocShellFromImage(im, { groupKey, stem, filename: primaryFile.name });
    let loadedSourceKind = "raw";

    if (crPj) {
      await IO.restoreCrPjPayload(
        crPj,
        doc.sourceCtx,
        doc.W,
        doc.H,
        loadImgUrl,
        (mkEl) => rasterizeMaskElementToArray(mkEl, doc.mask, doc.W, doc.H)
      );
      loadedSourceKind = "crPj";
    } else if (forceVisReverse || primaryMode === "vis") {
      const ok = IO.reconstructFromRedBlueVis(doc.sourceCtx, doc.mask, ensureBfsQueue(doc.W * doc.H), doc.W, doc.H);
      loadedSourceKind = ok ? "vis_reversed" : "raw";
    }

    const { outLuma, outBg } = computeLumaAndLocalBgFromCtx(doc.sourceCtx, doc.W, doc.H);
    doc.luma = outLuma;
    doc.localBg = outBg;

    // Attach paired mask / LabelMe JSON when not already embedded via crPj
    if (maskFile && loadedSourceKind !== "crPj") {
      if (maskFile.name.toLowerCase().endsWith(".json")) {
        IO.rasterizeLabelMeToMask(await maskFile.text(), doc.mask, doc.W, doc.H);
      } else {
        const mUrl = URL.createObjectURL(maskFile);
        try {
          const mkEl = await loadImgUrl(mUrl);
          rasterizeMaskElementToArray(mkEl, doc.mask, doc.W, doc.H);
        } finally {
          URL.revokeObjectURL(mUrl);
        }
      }
      loadedSourceKind = "paired_mask";
    }

    computeExteriorBgLabel(doc.mask, doc.bgLabel, doc.W, doc.H);

    if (probFile) {
      doc.probU8 = await decodeProbFileForDims(probFile, doc.W, doc.H);
    }
    return { doc, loadedSourceKind };
  }

  async function attachAuxToDoc(targetDoc, auxItem) {
    const isCurrent = targetDoc === activeDoc;
    if (auxItem.type === "prob") {
      const pArr = await decodeProbFileForDims(auxItem.file, targetDoc.W, targetDoc.H);
      targetDoc.probU8 = pArr;
      if (isCurrent) {
        probU8 = pArr;
        $("probCard").style.display = "flex";
      }
      renderTabBar();
      return `已为 [${targetDoc.stem}] 挂载 4K 概率图`;
    }
    if (isCurrent) {
      const beforeMap = new Map();
      ensureTileSnapshot(beforeMap, 0, 0, W - 1, H - 1);
      if (auxItem.type === "json") {
        const n = IO.rasterizeLabelMeToMask(await auxItem.file.text(), mask, W, H);
        commitTileUndo(beforeMap, "载入 LabelMe JSON");
        syncTopologyDiffAndDraw(true);
        return `已为 [${targetDoc.stem}] 载入 LabelMe JSON (${n} 个多边形)`;
      }
      const mUrl = URL.createObjectURL(auxItem.file);
      try {
        const mkEl = await loadImgUrl(mUrl);
        rasterizeMaskElementToArray(mkEl, mask, W, H);
      } finally {
        URL.revokeObjectURL(mUrl);
      }
      commitTileUndo(beforeMap, "载入外部 Mask");
      syncTopologyDiffAndDraw(true);
      return `已为 [${targetDoc.stem}] 载入 Mask (${auxItem.file.name})`;
    } else {
      if (auxItem.type === "json") {
        IO.rasterizeLabelMeToMask(await auxItem.file.text(), targetDoc.mask, targetDoc.W, targetDoc.H);
      } else {
        const mUrl = URL.createObjectURL(auxItem.file);
        try {
          const mkEl = await loadImgUrl(mUrl);
          rasterizeMaskElementToArray(mkEl, targetDoc.mask, targetDoc.W, targetDoc.H);
        } finally {
          URL.revokeObjectURL(mUrl);
        }
      }
      computeExteriorBgLabel(targetDoc.mask, targetDoc.bgLabel, targetDoc.W, targetDoc.H);
      targetDoc.cachedStats = null;
      return `已为后台标签页 [${targetDoc.stem}] 更新 Mask`;
    }
  }

  async function importFilesSmart(fileList, { isFolderBatch = false, forceVisReverse = false } = {}) {
    const arr = Array.from(fileList || []);
    if (!arr.length) return;
    const { groups, standaloneAux } = IO.groupProjectFiles(arr, { isFolderBatch });
    if (!groups.length && !standaloneAux.length) {
      showToast("未在所选内容中检测到可导入的图像、工程图或 .npy 概率图", 3000);
      return;
    }

    setLoading(true, `正在解析并无损载入 ${groups.length || standaloneAux.length} 项数据...`);
    try {
      let firstLoadedDoc = null;
      let openedCount = 0;
      let probAttachedCount = 0;
      let crPjCount = 0;

      for (let i = 0; i < groups.length; i++) {
        const g = groups[i];
        setLoading(true, `正在载入工程 (${i + 1}/${groups.length}): ${g.stem} ...`);
        await new Promise((r) => setTimeout(r, 8));

        const existingIdx = docs.findIndex((d) => d.groupKey.toLowerCase() === g.groupKey.toLowerCase());
        if (existingIdx >= 0 && docs[existingIdx].isDirty) {
          const overwrite = window.confirm(`标签页 "${docs[existingIdx].stem}" 有未保存修改，是否重新载入并覆盖？`);
          if (!overwrite) {
            if (!firstLoadedDoc) firstLoadedDoc = docs[existingIdx];
            continue;
          }
        }

        const { doc, loadedSourceKind } = await loadDocFromGroup(g, { forceVisReverse });
        if (loadedSourceKind === "crPj") crPjCount++;
        if (doc.probU8) probAttachedCount++;

        if (existingIdx >= 0) {
          // Preserve current zoom/pan when reloading same dimensions
          const prev = docs[existingIdx];
          if (prev.W === doc.W && prev.H === doc.H) {
            doc.zoom = prev.zoom; doc.panX = prev.panX; doc.panY = prev.panY;
          }
          prev.sourceCanvas.width = 1; prev.sourceCanvas.height = 1;
          docs[existingIdx] = doc;
        } else {
          docs.push(doc);
        }
        if (!firstLoadedDoc) firstLoadedDoc = doc;
        openedCount++;
      }

      // Attach any standalone _prob.npy / _mask.png / .json files to matching stem tab (or active tab)
      let lastAuxMsg = "";
      for (const aux of standaloneAux) {
        const stemLow = aux.stem.toLowerCase();
        let targetDoc = docs.find((d) => d.stem.toLowerCase() === stemLow || d.groupKey.toLowerCase().endsWith("/" + stemLow));
        if (!targetDoc && standaloneAux.length === 1 && groups.length === 0 && activeDoc) {
          targetDoc = activeDoc;
        }
        if (targetDoc) {
          lastAuxMsg = await attachAuxToDoc(targetDoc, aux);
          if (!firstLoadedDoc) firstLoadedDoc = targetDoc;
        }
      }

      if (firstLoadedDoc) activateDoc(firstLoadedDoc);
      setLoading(false);

      if (openedCount > 1) {
        const pNote = probAttachedCount ? `，自动配对 ${probAttachedCount} 张概率图` : "";
        showToast(`已导入 ${openedCount} 个工程标签页${pNote}（Alt+1~9 秒切）`, 3600);
      } else if (openedCount === 1 && firstLoadedDoc) {
        const srcNote = crPjCount ? "无损 crPj 工程" : `工程 ${firstLoadedDoc.W}×${firstLoadedDoc.H}`;
        const pNote = firstLoadedDoc.probU8 ? " + 4K 概率图" : "";
        showToast(`已打开 [${firstLoadedDoc.stem}]（${srcNote}${pNote}）`, 3000);
      } else if (lastAuxMsg) {
        showToast(lastAuxMsg, 2800);
      }
    } catch (err) {
      console.error(err);
      setLoading(false);
      showToast("导入失败: " + err.message, 3500);
    }
  }

  // Recursive Chromium FileSystemEntry directory reader for folder drag-and-drop
  async function collectDroppedFilesFromDataTransfer(dt) {
    if (!dt) return { files: [], hasDirectory: false };
    const items = dt.items ? Array.from(dt.items) : [];
    const entries = items
      .filter((it) => it.kind === "file" && typeof it.webkitGetAsEntry === "function")
      .map((it) => it.webkitGetAsEntry())
      .filter(Boolean);

    if (!entries.length) {
      return { files: Array.from(dt.files || []), hasDirectory: false };
    }

    let hasDirectory = false;
    const collected = [];

    async function walkEntry(entry, prefix) {
      if (entry.isFile) {
        const file = await new Promise((res, rej) => entry.file(res, rej));
        Object.defineProperty(file, "relativePath", { value: prefix + file.name, configurable: true });
        collected.push(file);
      } else if (entry.isDirectory) {
        hasDirectory = true;
        const reader = entry.createReader();
        while (true) {
          const batch = await new Promise((res, rej) => reader.readEntries(res, rej));
          if (!batch || !batch.length) break;
          for (const child of batch) await walkEntry(child, `${prefix}${entry.name}/`);
        }
      }
    }

    for (const entry of entries) await walkEntry(entry, "");
    return { files: collected, hasDirectory };
  }

  // ---- Single-Tab & Multi-Tab Batch Exporters ----
  function sanitizeStemForFile(stem) {
    return String(stem || "crack").replace(/[\\/:*?"<>|]+/g, "_");
  }

  function drawActiveTilesToCanvas(ovTmp) {
    const ctx = ovTmp.getContext("2d");
    for (let ty = 0; ty < tRows; ty++) {
      for (let tx = 0; tx < tCols; tx++) {
        const ti = ty * tCols + tx;
        if (tileNonEmpty[ti] && tileCanvases[ti]) ctx.drawImage(tileCanvases[ti], tx * TILE, ty * TILE);
      }
    }
  }

  async function doExportXcf() {
    if (!W || !H || !activeDoc) return;
    setLoading(true, `正在 RLE 编码 [${activeDoc.stem}] 双图层 .xcf（图层1:原图 + 图层2:标注）...`);
    await new Promise((r) => setTimeout(r, 25));
    try {
      const { saved, mb } = await IO.exportXcf({
        imgCtx, mask, bgLabel, W, H, imgName,
        stem: sanitizeStemForFile(activeDoc.stem),
        lineWidth,
        origVisible: showOrig, origOpacity,
        annVisible: !hideOv, annOpacity,
        drawOverlayToCanvas: drawActiveTilesToCanvas
      });
      setLoading(false);
      if (saved) {
        setDirty(false);
        showToast(`已导出 [${activeDoc.stem}] 双图层 XCF (${mb} MB)`, 3600);
      }
    } catch (err) {
      console.error(err);
      setLoading(false);
      showToast("XCF 导出失败: " + err.message, 3500);
    }
  }

  async function doSaveProjectPng() {
    if (!W || !H || !activeDoc) return;
    showToast(`正在无损合成 [${activeDoc.stem}.project.png]...`, 3000);
    await new Promise((r) => setTimeout(r, 20));
    try {
      const { saved, kb } = await IO.exportProjectPng({
        imgCanvas, imgCtx, mask, bgLabel, W, H, lineWidth,
        stem: sanitizeStemForFile(activeDoc.stem),
        drawOverlayToCanvas: drawActiveTilesToCanvas
      });
      if (saved) {
        setDirty(false);
        showToast(`已保存 [${activeDoc.stem}.project.png]（内嵌 ${kb}KB crPj 无损工程）`, 3500);
      }
    } catch (err) {
      console.error(err);
      showToast("保存失败: " + err.message, 3200);
    }
  }

  async function doBatchExportProjectPngs() {
    if (!docs.length) { showToast("当前没有已打开的工程标签页"); return; }
    saveActiveDocTransientState();
    try {
      const items = docs.map((d) => ({
        doc: d,
        filename: `${sanitizeStemForFile(d.stem)}.project.png`,
        mimeType: "image/png",
        buildBytes: async () => {
          const { outPng } = await IO.buildProjectPngBytes({
            imgCanvas: d.sourceCanvas,
            imgCtx: d.sourceCtx,
            mask: d.mask,
            bgLabel: d.bgLabel,
            W: d.W,
            H: d.H,
            lineWidth
          });
          return outPng;
        }
      }));
      const { savedCount, mode } = await IO.saveNamedBatchFiles(items, (cur, tot, name) => {
        setLoading(true, `正在批量导出无损工程 PNG (${cur}/${tot}): ${name} ...`);
      });
      setLoading(false);
      if (savedCount > 0) {
        docs.forEach((d) => { d.isDirty = false; });
        isDirty = false;
        renderTabBar();
        showToast(`已批量导出全部 ${savedCount} 个无损 .project.png（${mode === "directory" ? "目录直写完成" : "顺序下载完成"}）`, 3800);
      }
    } catch (err) {
      console.error(err);
      setLoading(false);
      showToast("批量导出 PNG 失败: " + err.message, 3600);
    }
  }

  async function doBatchExportXcfs() {
    if (!docs.length) { showToast("当前没有已打开的工程标签页"); return; }
    saveActiveDocTransientState();
    try {
      const items = docs.map((d) => ({
        doc: d,
        filename: `${sanitizeStemForFile(d.stem)}_annotated.xcf`,
        mimeType: "image/x-xcf",
        buildBytes: async () => {
          await new Promise((r) => setTimeout(r, 10));
          return IO.buildTabXcfBytes({
            imgCtx: d.sourceCtx,
            mask: d.mask,
            bgLabel: d.bgLabel,
            W: d.W,
            H: d.H,
            lineWidth,
            origVisible: showOrig,
            origOpacity,
            annVisible: !hideOv,
            annOpacity
          });
        }
      }));
      const { savedCount, mode } = await IO.saveNamedBatchFiles(items, (cur, tot, name) => {
        setLoading(true, `正在批量 RLE 编码双图层 XCF (${cur}/${tot}): ${name} ...`);
      });
      setLoading(false);
      if (savedCount > 0) {
        docs.forEach((d) => { d.isDirty = false; });
        isDirty = false;
        renderTabBar();
        showToast(`已批量导出全部 ${savedCount} 个双图层 .xcf（${mode === "directory" ? "目录直写完成" : "顺序下载完成"}）`, 3800);
      }
    } catch (err) {
      console.error(err);
      setLoading(false);
      showToast("批量导出 XCF 失败: " + err.message, 3600);
    }
  }

  function buildDefaultReportFolderName(nDocs) {
    const now = new Date();
    const pad2 = (n) => String(n).padStart(2, "0");
    const stamp = `${now.getFullYear()}${pad2(now.getMonth() + 1)}${pad2(now.getDate())}_${pad2(now.getHours())}${pad2(now.getMinutes())}`;
    return `crack_report_${nDocs}imgs_${stamp}`;
  }

  function isExportModalOpen() {
    const m = $("adExportModal");
    return !!(m && m.classList.contains("open"));
  }

  function closeExportModal() {
    if ($("adExportModal")) $("adExportModal").classList.remove("open");
    if ($("exportModalBackdrop")) $("exportModalBackdrop").classList.remove("open");
  }

  function getSelectedExportOptionsFromModal() {
    const selectedIds = new Set();
    document.querySelectorAll("#expDocList input[data-exp-doc-id]:checked").forEach((el) => {
      selectedIds.add(parseInt(el.dataset.expDocId, 10));
    });
    const selectedDocs = docs.filter((d) => selectedIds.has(d.id));
    return {
      folderName: sanitizeStemForFile(($("inpExpFolderName")?.value || "").trim()) || buildDefaultReportFolderName(selectedDocs.length || docs.length),
      includeXcf: !!$("chkExpXcf")?.checked,
      includePreview: !!$("chkExpPreview")?.checked,
      includeMask: !!$("chkExpMask")?.checked,
      includeJson: !!$("chkExpJson")?.checked,
      includeOverview: !!$("chkExpOverview")?.checked,
      includeStats: !!$("chkExpStats")?.checked,
      includeRaw: !!$("chkExpRaw")?.checked,
      selectedDocs
    };
  }

  function updateExportModalSummary() {
    const opt = getSelectedExportOptionsFromModal();
    const nDocs = opt.selectedDocs.length;
    const perDocTypes = (opt.includeXcf ? 1 : 0) + (opt.includePreview ? 1 : 0) +
      (opt.includeMask ? 1 : 0) + (opt.includeJson ? 1 : 0) + (opt.includeRaw ? 1 : 0);
    const rootFiles = (opt.includeOverview ? 1 : 0) + (opt.includeStats ? 2 : 0);
    const totalFiles = nDocs > 0 ? (nDocs * perDocTypes + rootFiles) : 0;
    if ($("expProjCountTxt")) $("expProjCountTxt").textContent = `${nDocs}/${docs.length}`;
    if ($("btnExpModalConfirm")) $("btnExpModalConfirm").disabled = (totalFiles === 0);
    if ($("expSummaryTxt")) {
      $("expSummaryTxt").textContent = totalFiles > 0
        ? `预计导出 ${totalFiles} 个文件（${nDocs} 个项目 × ${perDocTypes} 类 + ${rootFiles} 份总览/统计）· 支持目录直写或自动打包 .zip`
        : "请至少勾选 1 个项目与 1 种文件类型";
    }
  }

  function openExportReportModal() {
    if (!docs.length) { showToast("当前没有已打开的工程标签页"); return; }
    saveActiveDocTransientState();
    const listEl = $("expDocList");
    if (listEl) {
      listEl.innerHTML = "";
      docs.forEach((d) => {
        const lbl = document.createElement("label");
        lbl.className = "ad-exp-docchip";
        const chk = document.createElement("input");
        chk.type = "checkbox";
        chk.checked = true;
        chk.dataset.expDocId = String(d.id);
        chk.addEventListener("change", updateExportModalSummary);
        const sp = document.createElement("span");
        sp.textContent = `${d.stem}${d.isDirty ? "*" : ""}`;
        lbl.appendChild(chk);
        lbl.appendChild(sp);
        listEl.appendChild(lbl);
      });
    }
    if ($("inpExpFolderName")) $("inpExpFolderName").value = buildDefaultReportFolderName(docs.length);
    updateExportModalSummary();
    if ($("exportModalBackdrop")) $("exportModalBackdrop").classList.add("open");
    if ($("adExportModal")) $("adExportModal").classList.add("open");
  }

  async function doExportReportBundle(customOpts = null) {
    if (!docs.length) { showToast("当前没有已打开的工程标签页"); return null; }
    saveActiveDocTransientState();

    const opt = customOpts ? Object.assign({
      folderName: buildDefaultReportFolderName(docs.length),
      includeXcf: true, includePreview: true, includeMask: true,
      includeJson: true, includeOverview: true, includeStats: true, includeRaw: false,
      selectedDocs: docs
    }, customOpts) : getSelectedExportOptionsFromModal();

    const targetDocs = (opt.selectedDocs && opt.selectedDocs.length) ? opt.selectedDocs : docs;
    const folderName = sanitizeStemForFile(opt.folderName) || buildDefaultReportFolderName(targetDocs.length);
    const now = new Date();
    const enc = new TextEncoder();

    closeExportModal();
    setLoading(true, `正在统计 ${targetDocs.length} 个工程指标并准备汇报交付包...`);
    await new Promise((r) => setTimeout(r, 20));

    try {
      const docItems = targetDocs.map((d) => ({
        doc: d,
        stem: sanitizeStemForFile(d.stem),
        imgName: d.imgName,
        W: d.W,
        H: d.H,
        sourceCanvas: d.sourceCanvas,
        sourceCtx: d.sourceCtx,
        mask: d.mask,
        bgLabel: d.bgLabel,
        stats: IO.computeDocReportStats(d.mask, d.bgLabel, d.W, d.H)
      }));

      const entries = [];

      // 1. Optional root summary collage PNG
      if (opt.includeOverview) {
        entries.push({
          relPath: "00_汇报总览图.png",
          buildBytes: async () => IO.buildReportOverviewPngBytes(docItems, lineWidth)
        });
      }

      // 2. Optional root Markdown report & JSON manifest
      if (opt.includeStats) {
        const includedDirs = [];
        if (opt.includeXcf) includedDirs.push("`xcf_双图层/`（GIMP 双图层工程）");
        if (opt.includePreview) includedDirs.push("`preview_png_工程图/`（含 crPj 无损工程块的 1px 预览图）");
        if (opt.includeMask) includedDirs.push("`masks_二值掩码/`（8-bit 0/255 Mask）");
        if (opt.includeJson) includedDirs.push("`labelme_json/`（抽稀矢量标注）");
        if (opt.includeRaw) includedDirs.push("`raw_原图/`（干净无损原图）");

        const mdLines = [
          `# 混凝土裂纹像素级精修汇报交付包 (${docItems.length} 张图像)`,
          "",
          `- **导出时间**：${now.toLocaleString("zh-CN")}`,
          `- **轮廓规范**：\`${lineWidth}px\` 外包红环 \`#FF0000\` (crack_outer) + 闭合石块蓝环 \`#0000FF\` (concrete_island)`,
          `- **包含目录**：${includedDirs.join(" · ") || "仅统计报告"}`,
          "",
          "| # | 工程编号 | 原文件名 | 分辨率 | 裂纹像素 (占比) | 红边外环 | 蓝岛内环 |",
          "| :---: | :--- | :--- | :---: | :---: | :---: | :---: |"
        ];
        docItems.forEach((it, idx) => {
          mdLines.push(`| ${idx + 1} | \`${it.stem}\` | \`${it.imgName}\` | \`${it.W}×${it.H}\` | \`${it.stats.crackPx.toLocaleString()}\` (${it.stats.crackPct}%) | ${it.stats.nRed} | ${it.stats.nBlue} |`);
        });
        entries.push({
          relPath: "00_汇报统计说明.md",
          buildBytes: async () => enc.encode(mdLines.join("\n") + "\n")
        });

        const manifestObj = {
          exportedAt: now.toISOString(),
          projectCount: docItems.length,
          lineWidth,
          options: {
            includeXcf: opt.includeXcf,
            includePreview: opt.includePreview,
            includeMask: opt.includeMask,
            includeJson: opt.includeJson,
            includeOverview: opt.includeOverview,
            includeRaw: opt.includeRaw
          },
          projects: docItems.map((it) => {
            const files = {};
            if (opt.includeXcf) files.xcf = `xcf_双图层/${it.stem}_annotated.xcf`;
            if (opt.includePreview) files.previewProjectPng = `preview_png_工程图/${it.stem}.project.png`;
            if (opt.includeMask) files.maskPng = `masks_二值掩码/${it.stem}_mask.png`;
            if (opt.includeJson) files.labelmeJson = `labelme_json/${it.stem}_labelme.json`;
            if (opt.includeRaw) files.rawPng = `raw_原图/${it.stem}_raw.png`;
            return { stem: it.stem, imgName: it.imgName, width: it.W, height: it.H, stats: it.stats, files };
          })
        };
        entries.push({
          relPath: "00_delivery_manifest.json",
          buildBytes: async () => enc.encode(JSON.stringify(manifestObj, null, 2))
        });
      }

      // 3. Per-project selected asset files
      for (const it of docItems) {
        if (opt.includeXcf) {
          entries.push({
            relPath: `xcf_双图层/${it.stem}_annotated.xcf`,
            buildBytes: async () => {
              await new Promise((r) => setTimeout(r, 8));
              return IO.buildTabXcfBytes({
                imgCtx: it.sourceCtx, mask: it.mask, bgLabel: it.bgLabel,
                W: it.W, H: it.H, lineWidth,
                origVisible: showOrig, origOpacity, annVisible: !hideOv, annOpacity
              });
            }
          });
        }
        if (opt.includePreview) {
          entries.push({
            relPath: `preview_png_工程图/${it.stem}.project.png`,
            buildBytes: async () => {
              const { outPng } = await IO.buildProjectPngBytes({
                imgCanvas: it.sourceCanvas, imgCtx: it.sourceCtx,
                mask: it.mask, bgLabel: it.bgLabel, W: it.W, H: it.H, lineWidth
              });
              return outPng;
            }
          });
        }
        if (opt.includeMask) {
          entries.push({
            relPath: `masks_二值掩码/${it.stem}_mask.png`,
            buildBytes: async () => IO.canvasToPngBytes(IO.buildMaskCanvas(it.mask, it.W, it.H))
          });
        }
        if (opt.includeJson) {
          entries.push({
            relPath: `labelme_json/${it.stem}_labelme.json`,
            buildBytes: async () => {
              const shapes = IO.extractLabelMeShapes(it.mask, it.W, it.H, 1.5);
              const obj = { version: "5.4.1", flags: {}, shapes, imagePath: `${it.stem}_raw.png`, imageData: null, imageHeight: it.H, imageWidth: it.W };
              return enc.encode(JSON.stringify(obj, null, 2));
            }
          });
        }
        if (opt.includeRaw) {
          entries.push({
            relPath: `raw_原图/${it.stem}_raw.png`,
            buildBytes: async () => IO.canvasToPngBytes(it.sourceCanvas)
          });
        }
      }

      if (!entries.length) {
        setLoading(false);
        showToast("未勾选任何导出内容");
        return null;
      }

      const { savedCount, mode, folderName: outName } = await IO.saveStructuredFolderOrZip(folderName, entries, (cur, tot, rel) => {
        setLoading(true, `正在导出汇报交付包 (${cur}/${tot}): ${rel}`);
      });
      setLoading(false);
      if (savedCount > 0) {
        targetDocs.forEach((d) => { d.isDirty = false; });
        if (activeDoc && targetDocs.includes(activeDoc)) isDirty = false;
        renderTabBar();
        const modeTxt = mode === "directory" ? `已写入文件夹 [${outName}]` : `已打包下载 [${outName}]`;
        showToast(`汇报交付包导出完成！共 ${savedCount} 个文件（${modeTxt}）`, 4500);
      }
      return { savedCount, mode, folderName: outName };
    } catch (err) {
      console.error(err);
      setLoading(false);
      showToast("导出汇报交付包失败: " + err.message, 3800);
      return null;
    }
  }

  function wireExportModalControls() {
    const chks = ["chkExpXcf", "chkExpPreview", "chkExpMask", "chkExpJson", "chkExpOverview", "chkExpStats", "chkExpRaw"];
    chks.forEach((id) => { if ($(id)) $(id).addEventListener("change", updateExportModalSummary); });
    const setTypeMask = (m) => {
      if ($("chkExpXcf")) $("chkExpXcf").checked = !!m.xcf;
      if ($("chkExpPreview")) $("chkExpPreview").checked = !!m.preview;
      if ($("chkExpMask")) $("chkExpMask").checked = !!m.mask;
      if ($("chkExpJson")) $("chkExpJson").checked = !!m.json;
      if ($("chkExpOverview")) $("chkExpOverview").checked = !!m.overview;
      if ($("chkExpStats")) $("chkExpStats").checked = !!m.stats;
      if ($("chkExpRaw")) $("chkExpRaw").checked = !!m.raw;
      updateExportModalSummary();
    };
    if ($("btnExpPresetAll")) $("btnExpPresetAll").addEventListener("click", () => setTypeMask({ xcf: 1, preview: 1, mask: 1, json: 1, overview: 1, stats: 1, raw: 1 }));
    if ($("btnExpPresetReport")) $("btnExpPresetReport").addEventListener("click", () => setTypeMask({ xcf: 1, preview: 1, mask: 1, json: 0, overview: 1, stats: 1, raw: 0 }));
    if ($("btnExpPresetTrain")) $("btnExpPresetTrain").addEventListener("click", () => setTypeMask({ xcf: 0, preview: 0, mask: 1, json: 1, overview: 0, stats: 1, raw: 1 }));
    if ($("btnExpDocsAll")) $("btnExpDocsAll").addEventListener("click", () => {
      document.querySelectorAll("#expDocList input[data-exp-doc-id]").forEach((el) => { el.checked = true; });
      updateExportModalSummary();
    });
    if ($("btnExpDocsCur")) $("btnExpDocsCur").addEventListener("click", () => {
      document.querySelectorAll("#expDocList input[data-exp-doc-id]").forEach((el) => {
        el.checked = activeDoc && parseInt(el.dataset.expDocId, 10) === activeDoc.id;
      });
      updateExportModalSummary();
    });
    if ($("btnExpModalCloseX")) $("btnExpModalCloseX").addEventListener("click", closeExportModal);
    if ($("btnExpModalCancel")) $("btnExpModalCancel").addEventListener("click", closeExportModal);
    if ($("exportModalBackdrop")) $("exportModalBackdrop").addEventListener("click", closeExportModal);
    if ($("btnExpModalConfirm")) $("btnExpModalConfirm").addEventListener("click", () => doExportReportBundle());
  }

  async function doExportMask() {
    if (!W || !H || !activeDoc) return;
    showToast("正在生成无损二值 Mask PNG...");
    await new Promise((r) => setTimeout(r, 20));
    IO.buildMaskCanvas(mask, W, H).toBlob(async (blob) => {
      const ok = await IO.saveBlobWithPickerOrDownload(blob, `${sanitizeStemForFile(activeDoc.stem)}_mask.png`, "二值 Mask PNG", ".png");
      if (ok) showToast(`已导出 [${activeDoc.stem}_mask.png]`);
    }, "image/png");
  }

  async function doExportLabelMe() {
    if (!W || !H || !activeDoc) return;
    showToast("正在追踪轮廓并抽稀生成 LabelMe JSON...");
    await new Promise((r) => setTimeout(r, 20));
    const shapes = IO.extractLabelMeShapes(mask, W, H, 1.5);
    const obj = { version: "5.4.1", flags: {}, shapes, imagePath: imgName, imageData: null, imageHeight: H, imageWidth: W };
    const blob = new Blob([JSON.stringify(obj, null, 2)], { type: "application/json" });
    const ok = await IO.saveBlobWithPickerOrDownload(blob, `${sanitizeStemForFile(activeDoc.stem)}_labelme.json`, "LabelMe JSON", ".json");
    if (ok) {
      const nOut = shapes.filter((s) => s.label === "crack_outer").length;
      const nIn = shapes.filter((s) => s.label === "concrete_island").length;
      showToast(`已导出 LabelMe JSON (红边:${nOut} 蓝岛:${nIn})`);
    }
  }

  // ---- Adobe CC Contextual Options Bar, Tools Dock & Panel Sync ----
  function syncCursorForTool() {
    if (spaceDown || tool === "hand") viewCanvas.style.cursor = isPanning ? "grabbing" : "grab";
    else if (tool === "zoom") viewCanvas.style.cursor = "zoom-in";
    else viewCanvas.style.cursor = "crosshair";
  }

  function selectTool(t) {
    if (!TOOL_META[t]) return;
    tool = t;
    document.querySelectorAll(".ad-tool-btn[data-tool]").forEach((b) => b.classList.toggle("active", b.dataset.tool === t));
    if (t !== "poly") { polyPts = []; draggingNodeIdx = -1; }

    const meta = TOOL_META[t];
    $("optToolName").textContent = meta.name;
    const tagIco = $("optToolTag").querySelector("i");
    if (tagIco && window.CrackIcons) tagIco.innerHTML = window.CrackIcons.makeSvg(meta.icon, 13);
    $("hudHint").textContent = meta.hint;

    const isBrush = ["wake", "snap", "island", "erase", "pen"].includes(t);
    $("optBrushGroup").style.display = isBrush ? "inline-flex" : "none";
    $("optWakeGroup").style.display = t === "wake" ? "inline-flex" : "none";
    $("optSnapGroup").style.display = t === "snap" ? "inline-flex" : "none";
    $("optPolyGroup").style.display = t === "poly" ? "inline-flex" : "none";
    $("optDelGroup").style.display = t === "delblob" ? "inline-flex" : "none";
    $("optCvGroup").style.display = t === "cvbox" ? "inline-flex" : "none";
    $("optNavToolGroup").style.display = (t === "hand" || t === "zoom") ? "inline-flex" : "none";

    syncCursorForTool();
    renderViewport();
  }

  function setBrushRadius(newR) {
    radius = Math.max(1, Math.min(120, Math.round(newR)));
    $("slRadius").value = radius;
    $("slRadiusOpt").value = radius;
    $("numRadiusOpt").value = radius;
    $("valRadius").textContent = `${radius} px`;
    $("hudBrush").textContent = `画笔: ${radius} px`;
    renderViewport();
  }

  function setWakeVal(v) {
    wakeDelta = Math.max(5, Math.min(42, Math.round(v)));
    $("slWake").value = wakeDelta; $("slWakeOpt").value = wakeDelta;
    $("valWake").textContent = String(wakeDelta); $("valWakeOpt").textContent = String(wakeDelta);
  }

  function setSnapVal(v) {
    snapK = Math.max(1.0, Math.min(3.5, Number(v)));
    $("slSnap").value = snapK; $("slSnapOpt").value = snapK;
    $("valSnap").textContent = snapK.toFixed(1); $("valSnapOpt").textContent = snapK.toFixed(1);
  }

  function setPolyMode(pm) {
    polyMode = pm;
    $("segPolyMode").querySelectorAll("button").forEach((x) => x.classList.toggle("active", x.dataset.pm === pm));
    $("rowPolyWidth").style.display = pm === "stroke" ? "inline-flex" : "none";
    renderViewport();
  }

  function setPolyWidth(w) {
    polyWidth = Math.max(1, Math.min(16, Math.round(w)));
    $("slPolyWidth").value = polyWidth;
    $("valPolyWidth").textContent = `${polyWidth}px`;
    renderViewport();
  }

  function setMinCompVal(v) {
    minComp = Math.max(40, Math.min(1200, Math.round(v)));
    $("slMinComp").value = minComp;
    $("valMinComp").textContent = `${minComp} px`;
  }

  function updateEyeButtons() {
    const syncEye = (btnId, on) => {
      const b = $(btnId);
      if (!b) return;
      b.classList.toggle("off", !on);
      const ic = b.querySelector("i");
      if (ic && window.CrackIcons) ic.innerHTML = window.CrackIcons.makeSvg(on ? "eye" : "eye-off", btnId === "btnQuickEye" ? 14 : 12);
    };
    syncEye("eyeAnn", !hideOv);
    syncEye("eyeOrig", showOrig);
    syncEye("eyeRed", showRed);
    syncEye("eyeBlue", showBlue);
    syncEye("btnQuickEye", !hideOv);
  }

  function zoomToActualPixels() {
    if (!W || !H) return;
    const rect = $("viewportWrap").getBoundingClientRect();
    const cx = (rect.width * 0.5 - panX) / zoom;
    const cy = (rect.height * 0.5 - panY) / zoom;
    zoom = 1.0;
    panX = rect.width * 0.5 - cx;
    panY = rect.height * 0.5 - cy;
    renderViewport();
  }

  function centerAtImgPoint(ix, iy) {
    const rect = $("viewportWrap").getBoundingClientRect();
    panX = rect.width * 0.5 - ix * zoom;
    panY = rect.height * 0.5 - iy * zoom;
    renderViewport();
  }

  function swapCrackIslandMode() {
    if (tool === "poly") {
      setPolyMode(polyMode === "cut" ? "fill" : "cut");
      showToast(polyMode === "cut" ? "钢笔已切换为：挖蓝岛 (mask=0)" : "钢笔已切换为：填裂纹 (mask=1)");
    } else if (tool === "island" || tool === "erase") {
      selectTool("wake");
      showToast("已切换回：唤醒细纹（红色裂纹模式）");
    } else {
      selectTool("island");
      showToast("已切换为：护岛刷（蓝色岛屿模式）");
    }
  }

  // Initialize Adobe Chrome: Dock, Floating Modal, Menubar, Navigator Mini-Map
  const dockCtrl = Chrome.initDockAndPanels(resizeViewport);
  const modalCtrl = Chrome.initOptionsModal(
    () => ({ radius, wakeDelta, snapK, polyWidth, minComp, showRed, showBlue }),
    (st) => {
      setBrushRadius(st.radius);
      setWakeVal(st.wakeDelta);
      setSnapVal(st.snapK);
      setPolyWidth(st.polyWidth);
      setMinCompVal(st.minComp);
      Chrome.setRulersVisible(st.showRulers, resizeViewport);
      showRed = st.showRed;
      showBlue = st.showBlue;
      updateEyeButtons();
      if (W && H) {
        for (let ti = 0; ti < tCols * tRows; ti++) renderSingleTile(ti);
        renderViewport();
      }
      showToast("已应用工具与标注选项");
    }
  );
  Chrome.setRulersVisible(true, null);
  Chrome.initNavigatorDrag(() => ({ W, H }), centerAtImgPoint);

  document.querySelectorAll(".ad-tool-btn[data-tool]").forEach((b) => {
    b.addEventListener("click", () => selectTool(b.dataset.tool));
    b.addEventListener("dblclick", () => {
      selectTool(b.dataset.tool);
      const m = TOOL_META[b.dataset.tool];
      modalCtrl.openModal(`${m ? m.name : "工具"} 选项`);
    });
  });

  Chrome.initMenubar({
    onSelectTool: selectTool,
    onAction: (act) => {
      if (act === "open-img") $("fileImg").click();
      else if (act === "open-folder") $("fileFolder").click();
      else if (act === "open-vis") $("fileVisProj").click();
      else if (act === "open-mask") $("fileMask").click();
      else if (act === "open-prob") $("fileProb").click();
      else if (act === "save-xcf") doExportXcf();
      else if (act === "save-vis") doSaveProjectPng();
      else if (act === "save-mask") doExportMask();
      else if (act === "save-json") doExportLabelMe();
      else if (act === "batch-save-vis") doBatchExportProjectPngs();
      else if (act === "batch-save-xcf") doBatchExportXcfs();
      else if (act === "export-report-bundle") openExportReportModal();
      else if (act === "undo") doUndo();
      else if (act === "redo") doRedo();
      else if (act === "clean-noise") cleanSmallBlobs();
      else if (act === "fill-holes") fillTinyHoles();
      else if (act === "zoom-fit") fitToView();
      else if (act === "zoom-100") zoomToActualPixels();
      else if (act === "toggle-sync-view") setSyncView(!syncViewEnabled);
      else if (act === "prev-tab") cycleTab(-1);
      else if (act === "next-tab") cycleTab(1);
      else if (act === "toggle-rulers") Chrome.setRulersVisible(!Chrome.isRulersVisible(), resizeViewport);
      else if (act === "toggle-ov") { hideOv = !hideOv; updateEyeButtons(); renderViewport(); }
      else if (act === "toggle-right-dock") dockCtrl.toggleRightDock();
      else if (act === "toggle-tools-slim") dockCtrl.toggleToolsSlim();
      else if (act === "open-options") modalCtrl.openModal("工具与标注选项");
    }
  });

  // Wire Sliders & Buttons
  $("slRadius").addEventListener("input", (e) => setBrushRadius(parseInt(e.target.value, 10)));
  $("slRadiusOpt").addEventListener("input", (e) => setBrushRadius(parseInt(e.target.value, 10)));
  $("numRadiusOpt").addEventListener("change", (e) => setBrushRadius(parseInt(e.target.value, 10) || 1));
  $("slWake").addEventListener("input", (e) => setWakeVal(parseInt(e.target.value, 10)));
  $("slWakeOpt").addEventListener("input", (e) => setWakeVal(parseInt(e.target.value, 10)));
  $("slSnap").addEventListener("input", (e) => setSnapVal(parseFloat(e.target.value)));
  $("slSnapOpt").addEventListener("input", (e) => setSnapVal(parseFloat(e.target.value)));
  $("slMinComp").addEventListener("input", (e) => setMinCompVal(parseInt(e.target.value, 10)));
  $("slThHi").addEventListener("input", (e) => {
    const v = parseFloat(e.target.value);
    $("valThHi").textContent = v.toFixed(2);
    if (activeDoc) activeDoc.probHigh = v;
  });
  $("slThLo").addEventListener("input", (e) => {
    const v = parseFloat(e.target.value);
    $("valThLo").textContent = v.toFixed(2);
    if (activeDoc) activeDoc.probLow = v;
  });
  $("btnApplyProb").addEventListener("click", applyNeuralProbThreshold);

  $("slFillAlpha").addEventListener("input", (e) => {
    fillAlpha = parseInt(e.target.value, 10);
    $("valFillAlpha").textContent = `${fillAlpha}%`;
    if (W && H) {
      for (let ti = 0; ti < tCols * tRows; ti++) renderSingleTile(ti);
      renderViewport();
    }
  });
  $("segLineWidth").querySelectorAll("button").forEach((b) => {
    b.addEventListener("click", () => {
      lineWidth = parseInt(b.dataset.lw, 10);
      $("segLineWidth").querySelectorAll("button").forEach((x) => x.classList.toggle("active", x === b));
      if (W && H) {
        for (let ti = 0; ti < tCols * tRows; ti++) renderSingleTile(ti);
        renderViewport();
      }
    });
  });

  $("swRed").addEventListener("click", () => { if (tool === "poly") setPolyMode("fill"); else selectTool("wake"); });
  $("swBlue").addEventListener("click", () => { if (tool === "poly") setPolyMode("cut"); else selectTool("island"); });
  $("btnSwapMode").addEventListener("click", swapCrackIslandMode);
  $("btnQuickEye").addEventListener("click", () => { hideOv = !hideOv; updateEyeButtons(); renderViewport(); });
  $("btnQuickRuler").addEventListener("click", () => Chrome.setRulersVisible(!Chrome.isRulersVisible(), resizeViewport));
  $("eyeAnn").addEventListener("click", () => { hideOv = !hideOv; updateEyeButtons(); renderViewport(); });
  $("eyeOrig").addEventListener("click", () => { showOrig = !showOrig; updateEyeButtons(); renderViewport(); });
  $("eyeRed").addEventListener("click", () => {
    showRed = !showRed; updateEyeButtons();
    if (W && H) { for (let ti = 0; ti < tCols * tRows; ti++) renderSingleTile(ti); renderViewport(); }
  });
  $("eyeBlue").addEventListener("click", () => {
    showBlue = !showBlue; updateEyeButtons();
    if (W && H) { for (let ti = 0; ti < tCols * tRows; ti++) renderSingleTile(ti); renderViewport(); }
  });
  $("slAnnOpacity").addEventListener("input", (e) => {
    annOpacity = parseInt(e.target.value, 10);
    $("valAnnOpacity").textContent = `${annOpacity}%`;
    renderViewport();
  });
  $("slOrigOpacity").addEventListener("input", (e) => {
    origOpacity = parseInt(e.target.value, 10);
    $("valOrigOpacity").textContent = `${origOpacity}%`;
    renderViewport();
  });
  $("btnOpenModalOpt").addEventListener("click", () => modalCtrl.openModal(`${TOOL_META[tool].name} 选项`));
  $("btnCleanNoiseOpt").addEventListener("click", cleanSmallBlobs);
  $("btnFitOpt").addEventListener("click", fitToView);
  $("btnZoom100Opt").addEventListener("click", zoomToActualPixels);

  // Tab Bar & Top Bar Multi-Project Buttons
  $("btnTabAddFiles").addEventListener("click", () => $("fileImg").click());
  $("btnTabAddFolder").addEventListener("click", () => $("fileFolder").click());
  $("btnOpenFolderTop").addEventListener("click", () => $("fileFolder").click());
  $("btnSyncView").addEventListener("click", () => setSyncView(!syncViewEnabled));
  $("btnBatchExportVis").addEventListener("click", doBatchExportProjectPngs);
  $("btnBatchPngSide").addEventListener("click", doBatchExportProjectPngs);
  $("btnBatchXcfSide").addEventListener("click", doBatchExportXcfs);
  if ($("btnExportReportTop")) $("btnExportReportTop").addEventListener("click", openExportReportModal);
  if ($("btnExportReportSide")) $("btnExportReportSide").addEventListener("click", openExportReportModal);

  // ---- Traditional CV Post-Processing Controller (ROI Box + Live Preview + Full-Image) ----
  function getCvAlgoMeta(id) {
    const list = CV ? CV.GetAlgorithms() : [];
    return list.find((a) => a.id === id) || list[0] || { id, shortName: id, name: id, desc: "" };
  }

  function updateCvStatusDom() {
    const st = $("cvRoiStatus");
    const hasPreview = !!(cvPreviewActive && cvBox);
    if ($("btnCvCommit")) $("btnCvCommit").disabled = !hasPreview;
    if ($("btnCvCancel")) $("btnCvCancel").disabled = !cvBox;
    if ($("btnCvCommitOpt")) $("btnCvCommitOpt").disabled = !hasPreview;
    if ($("btnCvCancelOpt")) $("btnCvCancelOpt").disabled = !cvBox;
    if (!st) return;
    if (!cvBox) {
      st.textContent = "未框选 · 按 8 拖拽局部选区，或点下方全图精修";
    } else if (cvLastMeta && cvPreviewActive) {
      const m = getCvAlgoMeta(cvParams.algo);
      st.textContent = `[${m.shortName}] (${cvBox.x0},${cvBox.y0})→(${cvBox.x1},${cvBox.y1}) | +${cvLastMeta.addedPx} / -${cvLastMeta.removedPx} px · ${cvLastMeta.elapsedMs}ms`;
    } else {
      st.textContent = `选区 (${cvBox.x0},${cvBox.y0})→(${cvBox.x1},${cvBox.y1}) ${cvBox.x1 - cvBox.x0}×${cvBox.y1 - cvBox.y0} px`;
    }
  }

  function syncCvControlsToDom() {
    const setV = (id, v) => { const el = $(id); if (el) el.value = String(v); };
    const setT = (id, t) => { const el = $(id); if (el) el.textContent = t; };
    const setC = (id, b) => { const el = $(id); if (el) el.checked = !!b; };
    setV("selCvAlgo", cvParams.algo);
    setV("selCvAlgoOpt", cvParams.algo);
    setV("slCvExpand", cvParams.maxExpand);
    setV("slCvExpandOpt", cvParams.maxExpand);
    setT("valCvExpand", `${cvParams.maxExpand} px`);
    setT("valCvExpandOpt", `${cvParams.maxExpand}px`);
    setV("slCvShrink", cvParams.maxShrink);
    setT("valCvShrink", `${cvParams.maxShrink} px`);
    setV("slCvWhite", cvParams.whiteDelta);
    setV("slCvWhiteOpt", cvParams.whiteDelta);
    setT("valCvWhite", String(cvParams.whiteDelta));
    setT("valCvWhiteOpt", String(cvParams.whiteDelta));
    setV("slCvDark", cvParams.darkDelta);
    setT("valCvDark", String(cvParams.darkDelta));
    setV("slCvSpall", cvParams.spallSens);
    setV("slCvSpallOpt", cvParams.spallSens);
    setT("valCvSpall", Number(cvParams.spallSens).toFixed(2));
    setT("valCvSpallOpt", Number(cvParams.spallSens).toFixed(2));
    setV("slCvSmooth", cvParams.smoothLambda);
    setT("valCvSmooth", Number(cvParams.smoothLambda).toFixed(2));
    setV("slCvProb", cvParams.probWeight);
    setT("valCvProb", Number(cvParams.probWeight).toFixed(2));
    setC("chkCvChalk", cvParams.chalkVeto);
    setC("chkCvIsland", cvParams.autoIsland);
    setC("chkCvLive", cvLivePreview);
    const meta = getCvAlgoMeta(cvParams.algo);
    setT("cvAlgoDesc", meta.desc || "");
  }

  function restoreCvBaseTiles() {
    if (!cvPreviewBase || !cvPreviewBase.size) return;
    for (const [ti, snap] of cvPreviewBase.entries()) {
      restoreTileMask(ti, snap);
      markTileNeighborsDirty(ti);
    }
  }

  function runCvRoiPreview(customBox = null) {
    if (!CV || !W || !H || !mask || !luma) return null;
    if (customBox) {
      if (cvPreviewActive) commitCvRoiPreview(true);
      cvBox = {
        x0: Math.max(0, Math.min(W - 2, Math.floor(Math.min(customBox[0], customBox[2])))),
        y0: Math.max(0, Math.min(H - 2, Math.floor(Math.min(customBox[1], customBox[3])))),
        x1: Math.max(1, Math.min(W, Math.ceil(Math.max(customBox[0], customBox[2])))),
        y1: Math.max(1, Math.min(H, Math.ceil(Math.max(customBox[1], customBox[3]))))
      };
      cvPreviewBase = null;
      cvPreviewActive = false;
    }
    if (!cvBox) {
      showToast("请先按 8 在画布上拖拽框选一块局部区域，或点击【全图精修】");
      return null;
    }
    // Always restore pre-ROI base mask first so switching V1/V2/V3/V4 or dragging sliders never compounds!
    if (cvPreviewBase) {
      restoreCvBaseTiles();
    } else {
      cvPreviewBase = new Map();
      ensureTileSnapshot(cvPreviewBase, cvBox.x0, cvBox.y0, cvBox.x1 - 1, cvBox.y1 - 1);
    }

    const res = CV.RunPostProcess({
      luma, mask, probU8, W, H,
      roi: [cvBox.x0, cvBox.y0, cvBox.x1, cvBox.y1],
      params: cvParams
    });

    if (res.patchMask) {
      for (let y = 0; y < res.rh; y++) {
        mask.set(res.patchMask.subarray(y * res.rw, (y + 1) * res.rw), (res.y0 + y) * W + res.x0);
      }
      markRectTilesDirty(res.x0, res.y0, res.x1 - 1, res.y1 - 1);
    }
    cvPreviewActive = true;
    cvLastMeta = res;
    syncTopologyDiffAndDraw();
    updateCvStatusDom();
    return res;
  }

  function scheduleCvLiveRecompute() {
    if (!cvLivePreview || !cvBox || !W || !H) return;
    clearTimeout(cvLiveTimer);
    cvLiveTimer = setTimeout(() => {
      if (cvBox) runCvRoiPreview();
    }, 45);
  }

  function commitCvRoiPreview(silent = false) {
    if (!cvPreviewActive || !cvPreviewBase) {
      cvBox = null;
      cvLastMeta = null;
      updateCvStatusDom();
      renderViewport();
      return;
    }
    const m = getCvAlgoMeta(cvParams.algo);
    const label = `CV局部 ${m.shortName}`;
    commitTileUndo(cvPreviewBase, label);
    const meta = cvLastMeta;
    cvPreviewBase = null;
    cvPreviewActive = false;
    cvBox = null;
    cvLastMeta = null;
    updateCvStatusDom();
    renderViewport();
    if (!silent && meta) {
      showToast(`已应用 [${m.shortName}] 局部选区 (+${meta.addedPx}/-${meta.removedPx} px · ${meta.elapsedMs}ms) · Ctrl+Z 可撤销`, 2800);
    }
  }

  function cancelCvRoiPreview(silent = false) {
    clearTimeout(cvLiveTimer);
    if (cvPreviewActive && cvPreviewBase) {
      restoreCvBaseTiles();
      syncTopologyDiffAndDraw();
    }
    cvPreviewBase = null;
    cvPreviewActive = false;
    cvBox = null;
    cvLastMeta = null;
    updateCvStatusDom();
    renderViewport();
    if (!silent) showToast("已取消并还原选区至处理前状态", 1800);
  }

  async function runCvFullImage(overrideParams = null) {
    if (!CV || !W || !H || !mask || !luma) return null;
    if (cvPreviewActive) commitCvRoiPreview(true);
    const useParams = overrideParams ? Object.assign({}, cvParams, overrideParams) : Object.assign({}, cvParams);
    const m = getCvAlgoMeta(useParams.algo);

    if (W * H >= 2000000) {
      setLoading(true, `正在全图执行传统 CV [${m.shortName}] 裂纹走廊精修...`);
      await new Promise((r) => setTimeout(r, 25));
    }
    try {
      const res = CV.RunFullImageCorridor({ luma, mask, probU8, W, H, params: useParams });
      if (res.dirtyBox && res.changedPx > 0) {
        const beforeMap = new Map();
        const [dx0, dy0, dx1, dy1] = res.dirtyBox;
        ensureTileSnapshot(beforeMap, dx0, dy0, dx1 - 1, dy1 - 1);
        mask.set(res.outMask);
        commitTileUndo(beforeMap, `CV全图 ${m.shortName}`);
        markRectTilesDirty(dx0, dy0, dx1 - 1, dy1 - 1);
        syncTopologyDiffAndDraw();
      }
      setLoading(false);
      showToast(`全图 [${m.shortName}] 完成 (${res.activeTiles} 活跃瓦片 · ${res.elapsedMs}ms): +${res.addedPx} / -${res.removedPx} px · Ctrl+Z 可整步撤销`, 3800);
      return res;
    } catch (err) {
      console.error(err);
      setLoading(false);
      showToast("全图 CV 后处理失败: " + err.message, 3200);
      return null;
    }
  }

  function applyCvPreset(key) {
    if (!CV) return;
    const presets = CV.GetPresets();
    const p = presets[key];
    if (!p) return;
    Object.assign(cvParams, p);
    syncCvControlsToDom();
    document.querySelectorAll(".ad-cv-preset-btn").forEach((b) => b.classList.toggle("active", b.dataset.cvPreset === key));
    if (cvBox && cvLivePreview) runCvRoiPreview();
    showToast(`已载入 CV 预设【${p.label}】(${getCvAlgoMeta(cvParams.algo).shortName})`, 2200);
  }

  function wireCvPanelControls() {
    syncCvControlsToDom();
    updateCvStatusDom();

    const onAlgoChange = (val) => {
      cvParams.algo = val;
      syncCvControlsToDom();
      scheduleCvLiveRecompute();
    };
    if ($("selCvAlgo")) $("selCvAlgo").addEventListener("change", (e) => onAlgoChange(e.target.value));
    if ($("selCvAlgoOpt")) $("selCvAlgoOpt").addEventListener("change", (e) => onAlgoChange(e.target.value));

    const bindNumSlider = (ids, key, isFloat = false) => {
      ids.forEach((id) => {
        const el = $(id);
        if (!el) return;
        el.addEventListener("input", (e) => {
          cvParams[key] = isFloat ? parseFloat(e.target.value) : parseInt(e.target.value, 10);
          syncCvControlsToDom();
          scheduleCvLiveRecompute();
        });
      });
    };
    bindNumSlider(["slCvExpand", "slCvExpandOpt"], "maxExpand", false);
    bindNumSlider(["slCvShrink"], "maxShrink", false);
    bindNumSlider(["slCvWhite", "slCvWhiteOpt"], "whiteDelta", false);
    bindNumSlider(["slCvDark"], "darkDelta", false);
    bindNumSlider(["slCvSpall", "slCvSpallOpt"], "spallSens", true);
    bindNumSlider(["slCvSmooth"], "smoothLambda", true);
    bindNumSlider(["slCvProb"], "probWeight", true);

    if ($("chkCvChalk")) $("chkCvChalk").addEventListener("change", (e) => { cvParams.chalkVeto = e.target.checked; scheduleCvLiveRecompute(); });
    if ($("chkCvIsland")) $("chkCvIsland").addEventListener("change", (e) => { cvParams.autoIsland = e.target.checked; scheduleCvLiveRecompute(); });
    if ($("chkCvLive")) $("chkCvLive").addEventListener("change", (e) => { cvLivePreview = e.target.checked; });

    document.querySelectorAll(".ad-cv-preset-btn").forEach((b) => {
      b.addEventListener("click", () => applyCvPreset(b.dataset.cvPreset));
    });
    if ($("btnCvSelectBox")) $("btnCvSelectBox").addEventListener("click", () => {
      selectTool("cvbox");
      showToast("请在画布上左键拖拽框选要精修的区域（松手即实时预览）", 2400);
    });
    if ($("btnCvPreview")) $("btnCvPreview").addEventListener("click", () => runCvRoiPreview());
    if ($("btnCvCommit")) $("btnCvCommit").addEventListener("click", () => commitCvRoiPreview());
    if ($("btnCvCancel")) $("btnCvCancel").addEventListener("click", () => cancelCvRoiPreview());
    if ($("btnCvCommitOpt")) $("btnCvCommitOpt").addEventListener("click", () => commitCvRoiPreview());
    if ($("btnCvCancelOpt")) $("btnCvCancelOpt").addEventListener("click", () => cancelCvRoiPreview());
    if ($("btnCvRunFull")) $("btnCvRunFull").addEventListener("click", () => runCvFullImage());
    if ($("btnCvFullOpt")) $("btnCvFullOpt").addEventListener("click", () => runCvFullImage());
  }

  // Pen Polyline Controls
  $("segPolyMode").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => setPolyMode(b.dataset.pm)));
  $("slPolyWidth").addEventListener("input", (e) => setPolyWidth(parseInt(e.target.value, 10)));
  $("btnPolyCommit").addEventListener("click", () => commitPolyline());
  $("btnPolyBack").addEventListener("click", () => { if (polyPts.length) { polyPts.pop(); renderViewport(); } });
  $("btnPolyCancel").addEventListener("click", () => { polyPts = []; draggingNodeIdx = -1; renderViewport(); });

  const ROIS = {
    "1": [0, 1380, 960, 1880], "2": [900, 1550, 1800, 2250], "3": [1650, 1780, 2550, 2340],
    "4": [2400, 1730, 3300, 2230], "5": [3150, 1850, 4030, 2600], "6": [950, 1950, 1800, 2850],
    "grass": [0, 2400, 1150, 3024]
  };
  document.querySelectorAll("[data-roi]").forEach((b) => {
    b.addEventListener("click", () => {
      const k = b.dataset.roi;
      if (k === "fit") fitToView(); else if (ROIS[k]) jumpToBox(...ROIS[k]);
    });
  });

  // File Inputs & Multi-File / Whole-Folder Drag-and-Drop
  $("fileImg").addEventListener("change", async (e) => {
    const files = Array.from(e.target.files || []);
    e.target.value = "";
    if (files.length) await importFilesSmart(files, { isFolderBatch: false });
  });
  $("fileFolder").addEventListener("change", async (e) => {
    const files = Array.from(e.target.files || []);
    e.target.value = "";
    if (files.length) await importFilesSmart(files, { isFolderBatch: true });
  });
  $("fileVisProj").addEventListener("change", async (e) => {
    const files = Array.from(e.target.files || []);
    e.target.value = "";
    if (files.length) await importFilesSmart(files, { isFolderBatch: false, forceVisReverse: true });
  });
  $("fileMask").addEventListener("change", async (e) => {
    const f = e.target.files[0]; e.target.value = "";
    if (!f || !activeDoc) return;
    try {
      const msg = await attachAuxToDoc(activeDoc, { type: f.name.toLowerCase().endsWith(".json") ? "json" : "mask", stem: activeDoc.stem, file: f });
      showToast(msg);
    } catch (err) { showToast("Mask 载入失败: " + err.message, 3000); }
  });
  $("fileProb").addEventListener("change", async (e) => {
    const f = e.target.files[0]; e.target.value = "";
    if (!f || !activeDoc) return;
    try {
      const msg = await attachAuxToDoc(activeDoc, { type: "prob", stem: activeDoc.stem, file: f });
      showToast(msg);
    } catch (err) { showToast("概率图载入失败: " + err.message, 3000); }
  });

  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", async (e) => {
    e.preventDefault();
    const { files, hasDirectory } = await collectDroppedFilesFromDataTransfer(e.dataTransfer);
    if (!files.length) return;
    const singleVis = !hasDirectory && files.length === 1 && /(?:^|[_-])(?:vis|label|gt)/i.test(files[0].name);
    await importFilesSmart(files, { isFolderBatch: hasDirectory, forceVisReverse: singleVis });
  });

  $("btnUndo").addEventListener("click", doUndo);
  $("btnRedo").addEventListener("click", doRedo);
  $("btnCleanNoise").addEventListener("click", cleanSmallBlobs);
  $("btnFillHoles").addEventListener("click", fillTinyHoles);
  $("btnExportXcf").addEventListener("click", doExportXcf);
  $("btnExportXcfLayer").addEventListener("click", doExportXcf);
  $("btnExportVis").addEventListener("click", doSaveProjectPng);
  $("btnExportMask").addEventListener("click", doExportMask);
  $("btnExportJson").addEventListener("click", doExportLabelMe);

  // ---- Pointer / Pan / Zoom / Hand / ZoomTool / Ctrl+Wheel / Pen Polyline ----
  viewCanvas.addEventListener("contextmenu", (e) => e.preventDefault());
  window.addEventListener("wheel", (e) => { if (e.ctrlKey) e.preventDefault(); }, { passive: false });

  viewCanvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    if (e.ctrlKey) {
      if (tool === "poly" && polyMode === "stroke") {
        setPolyWidth(polyWidth + (e.deltaY < 0 ? 1 : -1));
      } else {
        const step = radius < 10 ? 1 : (radius < 30 ? 2 : (radius < 70 ? 4 : 8));
        setBrushRadius(radius + (e.deltaY < 0 ? step : -step));
      }
      return;
    }
    if (!W || !H) return;
    const rect = viewCanvas.getBoundingClientRect();
    const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
    const [ix, iy] = screenToImg(sx, sy);
    zoom = Math.max(0.12, Math.min(20.0, zoom * (e.deltaY < 0 ? 1.18 : 1 / 1.18)));
    panX = sx - ix * zoom; panY = sy - iy * zoom;
    renderViewport();
  }, { passive: false });

  viewCanvas.addEventListener("dblclick", (e) => {
    if (tool === "poly" && polyPts.length >= (polyMode === "stroke" ? 2 : 3)) {
      e.preventDefault();
      if (polyPts.length >= 2) {
        const a = polyPts[polyPts.length - 1], b = polyPts[polyPts.length - 2];
        if (Math.hypot(a.x - b.x, a.y - b.y) * zoom < 6) polyPts.pop();
      }
      commitPolyline();
    }
  });

  viewCanvas.addEventListener("pointerdown", (e) => {
    if (!W || !H) return;
    viewCanvas.setPointerCapture(e.pointerId);
    const rect = viewCanvas.getBoundingClientRect();
    const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
    lastClientX = e.clientX; lastClientY = e.clientY;

    if (e.button === 1 || e.button === 2 || spaceDown || (e.button === 0 && tool === "hand")) {
      isPanning = true; panMoved = false; panButton = e.button;
      viewCanvas.style.cursor = "grabbing";
      return;
    }
    if (e.button !== 0) return;

    const [ix, iy] = screenToImg(sx, sy);

    if (tool === "zoom") {
      const factor = e.altKey ? 1 / 1.45 : 1.45;
      zoom = Math.max(0.12, Math.min(20.0, zoom * factor));
      panX = sx - ix * zoom; panY = sy - iy * zoom;
      renderViewport();
      return;
    }

    if (tool === "poly") {
      if (polyMode !== "stroke" && polyPts.length >= 3) {
        const [fx, fy] = imgToScreen(polyPts[0].x, polyPts[0].y);
        if (Math.hypot(sx - fx, sy - fy) <= 12) {
          commitPolyline(e.shiftKey ? "cut" : null);
          return;
        }
      }
      const hitIdx = findHitPolyNode(sx, sy);
      if (hitIdx >= 0) { draggingNodeIdx = hitIdx; return; }
      polyPts.push({ x: Math.max(0, Math.min(W, ix)), y: Math.max(0, Math.min(H, iy)) });
      renderViewport();
      return;
    }

    if (tool === "delblob") { clickDeleteAt(ix, iy, e.shiftKey); return; }

    if (tool === "cvbox") {
      if (cvPreviewActive) commitCvRoiPreview(true);
      const sxImg = Math.max(0, Math.min(W, ix));
      const syImg = Math.max(0, Math.min(H, iy));
      cvDragging = true;
      cvDragStart = { x: sxImg, y: syImg };
      cvBox = { x0: Math.floor(sxImg), y0: Math.floor(syImg), x1: Math.ceil(sxImg) + 1, y1: Math.ceil(syImg) + 1 };
      cvPreviewBase = null;
      cvPreviewActive = false;
      cvLastMeta = null;
      updateCvStatusDom();
      renderViewport();
      return;
    }

    isDrawing = true;
    strokeTileBefore = new Map();
    lastImgX = ix; lastImgY = iy;
    const [bx0, by0, bx1, by1] = stampOnly(ix, iy);
    markRectTilesDirty(bx0, by0, bx1, by1);
  });

  viewCanvas.addEventListener("pointermove", (e) => {
    if (!W || !H) return;
    const rect = viewCanvas.getBoundingClientRect();
    const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
    const [ix, iy] = screenToImg(sx, sy);
    hoverX = ix; hoverY = iy;

    const xi = Math.floor(ix), yi = Math.floor(iy);
    if (xi >= 0 && xi < W && yi >= 0 && yi < H) {
      const idx = yi * W + xi;
      $("hudPos").textContent = `X: ${xi}  Y: ${yi}`;
      const pTxt = probU8 ? ` | 概率: ${(probU8[idx] / 255).toFixed(2)}` : "";
      $("hudVal").textContent = `灰度: ${luma[idx]}${pTxt}`;
    }

    if (isPanning) {
      const dx = e.clientX - lastClientX, dy = e.clientY - lastClientY;
      if (Math.abs(dx) > 2 || Math.abs(dy) > 2) panMoved = true;
      panX += dx; panY += dy;
      lastClientX = e.clientX; lastClientY = e.clientY;
      renderViewport();
      return;
    }
    if (tool === "poly" && draggingNodeIdx >= 0) {
      polyPts[draggingNodeIdx] = { x: Math.max(0, Math.min(W, ix)), y: Math.max(0, Math.min(H, iy)) };
      renderViewport();
      return;
    }
    if (tool === "poly" && !spaceDown) {
      viewCanvas.style.cursor = findHitPolyNode(sx, sy) >= 0 ? "move" : "crosshair";
    }
    if (tool === "cvbox" && cvDragging && cvDragStart) {
      const cxImg = Math.max(0, Math.min(W, ix));
      const cyImg = Math.max(0, Math.min(H, iy));
      cvBox = {
        x0: Math.floor(Math.min(cvDragStart.x, cxImg)),
        y0: Math.floor(Math.min(cvDragStart.y, cyImg)),
        x1: Math.ceil(Math.max(cvDragStart.x, cxImg)),
        y1: Math.ceil(Math.max(cvDragStart.y, cyImg))
      };
      renderViewport();
      return;
    }
    if (isDrawing) {
      strokeLine(lastImgX, lastImgY, ix, iy);
      lastImgX = ix; lastImgY = iy;
      return;
    }
    renderViewport();
  });

  function finishPointer() {
    if (isPanning) {
      const quickRightClick = (panButton === 2 && !panMoved);
      isPanning = false; panButton = -1;
      syncCursorForTool();
      if (quickRightClick && tool === "poly" && polyPts.length > 0) {
        polyPts.pop();
        renderViewport();
      }
    }
    if (draggingNodeIdx >= 0) { draggingNodeIdx = -1; renderViewport(); }
    if (cvDragging) {
      cvDragging = false;
      cvDragStart = null;
      if (cvBox && (cvBox.x1 - cvBox.x0) >= 12 && (cvBox.y1 - cvBox.y0) >= 12) {
        runCvRoiPreview();
      } else {
        cvBox = null;
        updateCvStatusDom();
        renderViewport();
      }
    }
    if (isDrawing) {
      isDrawing = false;
      commitTileUndo(strokeTileBefore, TOOL_META[tool] ? TOOL_META[tool].name : "笔刷微调");
      strokeTileBefore = null;
      syncTopologyDiffAndDraw();
    }
  }
  viewCanvas.addEventListener("pointerup", finishPointer);
  viewCanvas.addEventListener("pointercancel", finishPointer);
  viewCanvas.addEventListener("pointerleave", () => { hoverX = -1; hoverY = -1; renderViewport(); });

  // ---- Keyboard Shortcuts (Preserves ALL Brush Hotkeys + Adds Alt Multi-Tab Controls!) ----
  window.addEventListener("keydown", (e) => {
    if (e.target && e.target.tagName === "INPUT" && (e.target.type === "number" || e.target.type === "text")) {
      if (e.key === "Escape") {
        if (modalCtrl.isOpen()) modalCtrl.closeModal();
        if (isExportModalOpen()) closeExportModal();
      }
      return;
    }
    if (isExportModalOpen()) {
      if (e.key === "Escape") { e.preventDefault(); closeExportModal(); }
      return;
    }
    if (modalCtrl.isOpen()) {
      if (e.key === "Escape") { e.preventDefault(); modalCtrl.closeModal(); }
      return;
    }
    const low = e.key.toLowerCase();

    // Multi-Tab & Batch Shortcuts (Alt+1..9, Alt+[/], Alt+S, Ctrl+Shift+O, Ctrl+Alt+S/X)
    if (e.altKey && !e.ctrlKey && !e.metaKey) {
      if (e.code >= "Digit1" && e.code <= "Digit9") {
        e.preventDefault();
        switchToTabIndex(parseInt(e.code.slice(5), 10) - 1);
        return;
      }
      if (e.code === "BracketLeft" || e.key === "[") { e.preventDefault(); cycleTab(-1); return; }
      if (e.code === "BracketRight" || e.key === "]") { e.preventDefault(); cycleTab(1); return; }
      if (low === "s") { e.preventDefault(); setSyncView(!syncViewEnabled); return; }
    }
    if (e.ctrlKey && e.altKey && low === "s") { e.preventDefault(); doBatchExportProjectPngs(); return; }
    if (e.ctrlKey && e.altKey && low === "x") { e.preventDefault(); doBatchExportXcfs(); return; }
    if (e.ctrlKey && e.shiftKey && low === "e") { e.preventDefault(); openExportReportModal(); return; }
    if (e.ctrlKey && e.shiftKey && low === "o") { e.preventDefault(); $("fileFolder").click(); return; }

    if (e.code === "Space") { e.preventDefault(); spaceDown = true; syncCursorForTool(); return; }
    if (e.code === "Tab") { e.preventDefault(); if (!tabDown) { tabDown = true; renderViewport(); } return; }
    if (e.ctrlKey && e.shiftKey && low === "x") { e.preventDefault(); doExportXcf(); return; }
    if (e.ctrlKey && low === "s") { e.preventDefault(); doSaveProjectPng(); return; }
    if (e.ctrlKey && low === "o") { e.preventDefault(); $("fileImg").click(); return; }
    if (e.ctrlKey && low === "z") { e.preventDefault(); doUndo(); return; }
    if (e.ctrlKey && low === "y") { e.preventDefault(); doRedo(); return; }
    if (e.ctrlKey && low === "r") { e.preventDefault(); Chrome.setRulersVisible(!Chrome.isRulersVisible(), resizeViewport); return; }
    if (e.ctrlKey && e.key === "1") { e.preventDefault(); zoomToActualPixels(); return; }
    if (e.ctrlKey && e.key === "0") { e.preventDefault(); fitToView(); return; }
    if (e.key === "F9") { e.preventDefault(); dockCtrl.toggleRightDock(); return; }
    if (e.key === "F1") { e.preventDefault(); modalCtrl.openModal("快捷键与参数说明"); return; }

    if (tool === "poly") {
      if (e.key === "Enter") { e.preventDefault(); commitPolyline(e.shiftKey ? "cut" : (e.altKey ? "stroke" : null)); return; }
      if (e.key === "Backspace" && polyPts.length) { e.preventDefault(); polyPts.pop(); renderViewport(); return; }
      if (e.key === "Escape" && polyPts.length) { e.preventDefault(); polyPts = []; draggingNodeIdx = -1; renderViewport(); return; }
    }
    if (cvBox) {
      if (e.key === "Enter") { e.preventDefault(); commitCvRoiPreview(); return; }
      if (e.key === "Escape") { e.preventDefault(); cancelCvRoiPreview(); return; }
    }
    if (e.altKey || e.ctrlKey || e.metaKey) return;

    if (e.key === "1") selectTool("wake");
    else if (e.key === "2") selectTool("snap");
    else if (e.key === "3") selectTool("island");
    else if (e.key === "4") selectTool("erase");
    else if (e.key === "5") selectTool("pen");
    else if (e.key === "6") selectTool("delblob");
    else if (e.key === "7") selectTool("poly");
    else if (e.key === "8" || low === "b") selectTool("cvbox");
    else if (low === "h") selectTool("hand");
    else if (low === "z") selectTool("zoom");
    else if (low === "x") swapCrackIslandMode();
    else if (low === "q") { hideOv = !hideOv; updateEyeButtons(); renderViewport(); }
    else if (e.key === "0") fitToView();
    else if (e.key === "[") setBrushRadius(radius - (radius > 20 ? 5 : 2));
    else if (e.key === "]") setBrushRadius(radius + (radius >= 20 ? 5 : 2));
  });
  window.addEventListener("keyup", (e) => {
    if (e.code === "Space") { spaceDown = false; syncCursorForTool(); }
    if (e.code === "Tab") { tabDown = false; renderViewport(); }
  });
  window.addEventListener("resize", resizeViewport);

  // Public Studio API for programmatic multi-tab verification & automation
  window.CrackStudio = {
    GetDocsSummary: () => docs.map((d) => ({
      id: d.id,
      stem: d.stem,
      groupKey: d.groupKey,
      W: d.W,
      H: d.H,
      hasProb: !!d.probU8,
      isDirty: d.isDirty,
      undoCount: d.undoStack.length,
      redoCount: d.redoStack.length,
      zoom: d.zoom,
      panX: d.panX,
      panY: d.panY,
      isActive: d === activeDoc
    })),
    SwitchToTabIndex: switchToTabIndex,
    CycleTab: cycleTab,
    CloseDocById: closeDocById,
    SetSyncView: setSyncView,
    IsSyncView: () => syncViewEnabled,
    ImportFilesSmart: importFilesSmart,
    BatchExportProjectPngs: doBatchExportProjectPngs,
    BatchExportXcfs: doBatchExportXcfs,
    ExportReportBundle: doExportReportBundle,
    RunCvRoi: (box, overrideParams) => {
      if (overrideParams) { Object.assign(cvParams, overrideParams); syncCvControlsToDom(); }
      const r = runCvRoiPreview(box);
      commitCvRoiPreview(true);
      return r;
    },
    RunCvFull: (overrideParams) => runCvFullImage(overrideParams),
    GetCvParams: () => Object.assign({}, cvParams)
  };

  wireCvPanelControls();
  wireExportModalControls();

  // ---- Auto-Bootstrap ----
  async function bootstrap() {
    selectTool("wake");
    updateEyeButtons();
    resizeViewport();
    renderTabBar();
    if (window.PRELOAD_DATA && window.PRELOAD_DATA.img) {
      try {
        setLoading(true, "正在无损载入初始 4032×3024 工程标签页...");
        const im = await loadImgUrl(window.PRELOAD_DATA.img);
        const preloadName = window.PRELOAD_DATA.name || "crack_sample.png";
        const stem = IO.deriveCleanStemFromFilename(preloadName);
        const doc = createDocShellFromImage(im, { groupKey: stem, stem, filename: preloadName });
        const { outLuma, outBg } = computeLumaAndLocalBgFromCtx(doc.sourceCtx, doc.W, doc.H);
        doc.luma = outLuma;
        doc.localBg = outBg;

        if (window.PRELOAD_DATA.prob) {
          const pb = await loadImgUrl(window.PRELOAD_DATA.prob);
          const tmp = document.createElement("canvas"); tmp.width = doc.W; tmp.height = doc.H;
          const pctx = tmp.getContext("2d"); pctx.drawImage(pb, 0, 0, doc.W, doc.H);
          const pd = pctx.getImageData(0, 0, doc.W, doc.H).data;
          doc.probU8 = new Uint8Array(doc.W * doc.H);
          for (let i = 0; i < doc.W * doc.H; i++) doc.probU8[i] = pd[i << 2];
        }
        if (window.PRELOAD_DATA.mask) {
          const mk = await loadImgUrl(window.PRELOAD_DATA.mask);
          rasterizeMaskElementToArray(mk, doc.mask, doc.W, doc.H);
        }
        computeExteriorBgLabel(doc.mask, doc.bgLabel, doc.W, doc.H);
        docs.push(doc);
        activateDoc(doc);
        setLoading(false);
        showToast(`已载入初始工程 [${doc.stem}] · 可点【打开文件夹】批量导入更多工程`, 3200);
        return;
      } catch (err) {
        console.error(err);
      }
    }
    setLoading(false);
    showToast("可点击【打开文件夹】或拖入整个工程文件夹一键批量导入", 3600);
  }

  bootstrap();
})();
