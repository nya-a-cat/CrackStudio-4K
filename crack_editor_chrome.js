/* ============================================================================
 * Crack Editor 4K — Adobe CC Workstation Chrome (window.CrackChrome)
 * - Top application menu bar dropdowns (click + hover-switch)
 * - Live pixel rulers (top/left adaptive ticks + cyan cursor tracking)
 * - Live draggable Navigator mini-map thumbnail
 * - Draggable Adobe Floating Options Dialog + right dock / panel accordions
 * ============================================================================ */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  // Cached mini-map background offscreen canvas
  const navThumb = document.createElement("canvas");
  let navW = 224, navH = 168;
  let navDragging = false;
  let rulersVisible = true;

  function initMenubar(handlers) {
    const items = [...document.querySelectorAll(".ad-menu-item")];
    let anyOpen = false;
    const closeAll = () => { items.forEach((it) => it.classList.remove("open")); anyOpen = false; };

    items.forEach((it) => {
      const btn = it.querySelector(".ad-menu-btn");
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const wasOpen = it.classList.contains("open");
        closeAll();
        if (!wasOpen) { it.classList.add("open"); anyOpen = true; }
      });
      btn.addEventListener("mouseenter", () => {
        if (anyOpen) {
          items.forEach((x) => x.classList.remove("open"));
          it.classList.add("open");
        }
      });
    });

    document.addEventListener("click", closeAll);
    window.addEventListener("blur", closeAll);

    document.querySelectorAll("[data-act]").forEach((el) => {
      el.addEventListener("click", () => {
        closeAll();
        handlers.onAction(el.dataset.act);
      });
    });
    document.querySelectorAll("[data-tool-pick]").forEach((el) => {
      el.addEventListener("click", () => {
        closeAll();
        handlers.onSelectTool(el.dataset.toolPick);
      });
    });
  }

  function initDockAndPanels(onResizeNeeded) {
    // Panel accordions
    document.querySelectorAll(".ad-panel-hdr").forEach((hdr) => {
      hdr.addEventListener("click", (e) => {
        if (e.target.closest("button")) return;
        hdr.closest(".ad-panel").classList.toggle("folded");
      });
    });

    const toggleRightDock = () => {
      $("adRightDock").classList.toggle("collapsed");
      setTimeout(onResizeNeeded, 20);
    };
    $("btnCollapseRight").addEventListener("click", toggleRightDock);
    $("btnExpandRight").addEventListener("click", toggleRightDock);
    $("btnToggleRightTop").addEventListener("click", toggleRightDock);

    document.querySelectorAll("[data-open-panel]").forEach((b) => {
      b.addEventListener("click", () => {
        $("adRightDock").classList.remove("collapsed");
        const p = $(b.dataset.openPanel);
        if (p) { p.classList.remove("folded"); p.scrollIntoView({ behavior: "smooth", block: "nearest" }); }
        setTimeout(onResizeNeeded, 20);
      });
    });

    const toggleToolsSlim = () => {
      const dock = $("adToolsDock");
      const isSlim = dock.classList.toggle("slim");
      const ic = $("btnToggleToolsSlim").querySelector("i");
      if (ic && window.CrackIcons) {
        ic.setAttribute("data-ico", isSlim ? "chevrons-right" : "chevrons-left");
        ic.innerHTML = window.CrackIcons.makeSvg(isSlim ? "chevrons-right" : "chevrons-left", 12);
      }
      setTimeout(onResizeNeeded, 20);
    };
    $("btnToggleToolsSlim").addEventListener("click", toggleToolsSlim);

    return { toggleRightDock, toggleToolsSlim };
  }

  // ---- Draggable Adobe Floating Options Dialog ----
  function initOptionsModal(getState, applyState) {
    const modal = $("adOptionsModal");
    const backdrop = $("modalBackdrop");
    const handle = $("modalDragHandle");

    let dragging = false, startX = 0, startY = 0, origL = 0, origT = 0;
    handle.addEventListener("pointerdown", (e) => {
      if (e.target.closest("button")) return;
      dragging = true;
      const r = modal.getBoundingClientRect();
      modal.style.transform = "none";
      modal.style.left = `${r.left}px`;
      modal.style.top = `${r.top}px`;
      origL = r.left; origT = r.top;
      startX = e.clientX; startY = e.clientY;
      handle.setPointerCapture(e.pointerId);
    });
    handle.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      modal.style.left = `${Math.max(8, Math.min(window.innerWidth - 120, origL + e.clientX - startX))}px`;
      modal.style.top = `${Math.max(8, Math.min(window.innerHeight - 60, origT + e.clientY - startY))}px`;
    });
    handle.addEventListener("pointerup", () => { dragging = false; });

    function openModal(title = "工具与标注选项") {
      const st = getState();
      $("modalTitleText").textContent = title;
      $("dlgRadius").value = st.radius;
      $("dlgWake").value = st.wakeDelta;
      $("dlgSnap").value = st.snapK;
      $("dlgPolyW").value = st.polyWidth;
      $("dlgMinComp").value = st.minComp;
      $("dlgShowRulers").checked = rulersVisible;
      $("dlgShowRed").checked = st.showRed;
      $("dlgShowBlue").checked = st.showBlue;
      backdrop.classList.add("open");
      modal.classList.add("open");
    }

    function closeModal() {
      backdrop.classList.remove("open");
      modal.classList.remove("open");
    }

    $("btnModalCancel").addEventListener("click", closeModal);
    $("btnModalCloseX").addEventListener("click", closeModal);
    backdrop.addEventListener("click", closeModal);
    $("btnModalOk").addEventListener("click", () => {
      applyState({
        radius: parseInt($("dlgRadius").value, 10) || 26,
        wakeDelta: parseInt($("dlgWake").value, 10) || 15,
        snapK: parseFloat($("dlgSnap").value) || 1.8,
        polyWidth: parseInt($("dlgPolyW").value, 10) || 2,
        minComp: parseInt($("dlgMinComp").value, 10) || 240,
        showRulers: $("dlgShowRulers").checked,
        showRed: $("dlgShowRed").checked,
        showBlue: $("dlgShowBlue").checked
      });
      closeModal();
    });

    return { openModal, closeModal, isOpen: () => modal.classList.contains("open") };
  }

  // ---- Live Pixel Rulers (Adobe Dark Graphite + Cyan Cursor Indicator) ----
  function setRulersVisible(show, onResizeNeeded) {
    rulersVisible = !!show;
    $("canvasFrame").classList.toggle("no-rulers", !rulersVisible);
    $("btnQuickRuler").classList.toggle("active", rulersVisible);
    if (onResizeNeeded) setTimeout(onResizeNeeded, 15);
  }

  function pickTickStep(zoom) {
    const targetPx = 64 / Math.max(0.05, zoom);
    const steps = [5, 10, 20, 25, 50, 100, 200, 250, 500, 1000];
    for (const s of steps) if (s >= targetPx) return s;
    return 1000;
  }

  function drawRulers(zoom, panX, panY, hoverX, hoverY) {
    if (!rulersVisible) return;
    const dpr = window.devicePixelRatio || 1;
    const step = pickTickStep(zoom);
    const sub = step / 5;

    // Top Ruler
    const rt = $("rulerTop");
    const rw = rt.clientWidth || 1, rh = 18;
    if (rt.width !== Math.round(rw * dpr) || rt.height !== Math.round(rh * dpr)) {
      rt.width = Math.round(rw * dpr); rt.height = Math.round(rh * dpr);
    }
    const ct = rt.getContext("2d");
    ct.setTransform(dpr, 0, 0, dpr, 0, 0);
    ct.fillStyle = "#323232"; ct.fillRect(0, 0, rw, rh);
    ct.strokeStyle = "#707070"; ct.fillStyle = "#9e9e9e";
    ct.font = "9px Consolas, sans-serif"; ct.textBaseline = "top";
    const xStart = Math.floor((-panX / zoom) / sub) * sub;
    const xEnd = Math.ceil(((rw - panX) / zoom) / sub) * sub;
    ct.beginPath();
    for (let x = xStart; x <= xEnd; x += sub) {
      const sx = Math.round(x * zoom + panX) + 0.5;
      if (sx < 0 || sx > rw) continue;
      const major = Math.abs(x % step) < 0.01;
      ct.moveTo(sx, major ? 2 : 12); ct.lineTo(sx, rh);
      if (major && x >= 0) ct.fillText(String(Math.round(x)), sx + 2, 2);
    }
    ct.stroke();
    if (hoverX >= 0) {
      const cx = Math.round(hoverX * zoom + panX) + 0.5;
      ct.strokeStyle = "#38bdf8"; ct.beginPath(); ct.moveTo(cx, 0); ct.lineTo(cx, rh); ct.stroke();
    }

    // Left Ruler
    const rl = $("rulerLeft");
    const lw = 18, lh = rl.clientHeight || 1;
    if (rl.width !== Math.round(lw * dpr) || rl.height !== Math.round(lh * dpr)) {
      rl.width = Math.round(lw * dpr); rl.height = Math.round(lh * dpr);
    }
    const cl = rl.getContext("2d");
    cl.setTransform(dpr, 0, 0, dpr, 0, 0);
    cl.fillStyle = "#323232"; cl.fillRect(0, 0, lw, lh);
    cl.strokeStyle = "#707070"; cl.fillStyle = "#9e9e9e";
    cl.font = "9px Consolas, sans-serif";
    const yStart = Math.floor((-panY / zoom) / sub) * sub;
    const yEnd = Math.ceil(((lh - panY) / zoom) / sub) * sub;
    cl.beginPath();
    for (let y = yStart; y <= yEnd; y += sub) {
      const sy = Math.round(y * zoom + panY) + 0.5;
      if (sy < 0 || sy > lh) continue;
      const major = Math.abs(y % step) < 0.01;
      cl.moveTo(major ? 2 : 12, sy); cl.lineTo(lw, sy);
      if (major && y >= 0) {
        cl.save();
        cl.translate(2, sy + 2);
        cl.rotate(Math.PI / 2);
        cl.fillText(String(Math.round(y)), 0, -9);
        cl.restore();
      }
    }
    cl.stroke();
    if (hoverY >= 0) {
      const cy = Math.round(hoverY * zoom + panY) + 0.5;
      cl.strokeStyle = "#38bdf8"; cl.beginPath(); cl.moveTo(0, cy); cl.lineTo(lw, cy); cl.stroke();
    }
  }

  // ---- Live Draggable Navigator Mini-Map ----
  function updateNavigatorSource(imgCanvas, W, H) {
    if (!W || !H) return;
    const maxW = 224, maxH = 148;
    const sc = Math.min(maxW / W, maxH / H);
    navW = Math.max(40, Math.round(W * sc));
    navH = Math.max(30, Math.round(H * sc));
    const nc = $("navCanvas");
    nc.width = navW; nc.height = navH;
    navThumb.width = navW; navThumb.height = navH;
    navThumb.getContext("2d").drawImage(imgCanvas, 0, 0, navW, navH);
  }

  function drawNavigatorBox(W, H, zoom, panX, panY) {
    if (!W || !H || !navThumb.width) return;
    const nc = $("navCanvas");
    const ctx = nc.getContext("2d");
    ctx.clearRect(0, 0, navW, navH);
    ctx.drawImage(navThumb, 0, 0);

    const vw = $("viewportWrap").clientWidth || 1;
    const vh = $("viewportWrap").clientHeight || 1;
    const vx0 = (-panX / zoom) * (navW / W);
    const vy0 = (-panY / zoom) * (navH / H);
    const vrw = (vw / zoom) * (navW / W);
    const vrh = (vh / zoom) * (navH / H);

    ctx.strokeStyle = "#ff3b3b";
    ctx.lineWidth = 1.6;
    ctx.strokeRect(
      Math.max(1, vx0), Math.max(1, vy0),
      Math.min(navW - 2, Math.max(6, vrw)),
      Math.min(navH - 2, Math.max(6, vrh))
    );
  }

  function initNavigatorDrag(getDims, centerAtImgPoint) {
    const nc = $("navCanvas");
    const jumpFromEvent = (e) => {
      const { W, H } = getDims();
      if (!W || !H) return;
      const r = nc.getBoundingClientRect();
      const nx = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
      const ny = Math.max(0, Math.min(1, (e.clientY - r.top) / r.height));
      centerAtImgPoint(nx * W, ny * H);
    };
    nc.addEventListener("pointerdown", (e) => { navDragging = true; nc.setPointerCapture(e.pointerId); jumpFromEvent(e); });
    nc.addEventListener("pointermove", (e) => { if (navDragging) jumpFromEvent(e); });
    nc.addEventListener("pointerup", () => { navDragging = false; });
  }

  function clearNavigator() {
    navThumb.width = 0; navThumb.height = 0;
    const nc = $("navCanvas");
    if (nc) nc.getContext("2d").clearRect(0, 0, nc.width, nc.height);
  }

  function renderHistoryList(undoStack, redoStack, docTitle = "") {
    const el = $("histList");
    if (!el) return;
    const initTag = docTitle ? `打开工程 (${docTitle})` : "打开无损 4K 工程";
    const rows = [`<div class="ad-hist-item${undoStack.length === 0 ? " cur" : ""}"><span>${initTag}</span><span>初始</span></div>`];
    const start = Math.max(0, undoStack.length - 12);
    for (let i = start; i < undoStack.length; i++) {
      const cur = (i === undoStack.length - 1) ? " cur" : "";
      rows.push(`<div class="ad-hist-item${cur}"><span>${undoStack[i].label || "编辑"}</span><span>#${i + 1}</span></div>`);
    }
    el.innerHTML = rows.join("");
    el.scrollTop = el.scrollHeight;
  }

  window.CrackChrome = {
    initMenubar,
    initDockAndPanels,
    initOptionsModal,
    setRulersVisible,
    isRulersVisible: () => rulersVisible,
    drawRulers,
    updateNavigatorSource,
    drawNavigatorBox,
    clearNavigator,
    initNavigatorDrag,
    renderHistoryList
  };
})();
