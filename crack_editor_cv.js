/* ============================================================================
 * Crack Editor 4K — Multi-Version Traditional CV Post-Processing Engine
 * Exports: window.CrackCV (browser) & module.exports (Node.js verification)
 *
 * 4 Selectable Traditional CV Boundary-Refinement Algorithms:
 *   v1_hysteresis  : Dual-Polarity (Dark+White) Geodesic Hysteresis + Grey Trim
 *   v2_graphcut    : Wide-Band Multi-Cue Directed s-t Graph-Cut (Dinic Max-Flow)
 *   v3_activefront : Edge-Stopped Curvature-Regularized Spall Front Evolution
 *   v4_hybrid_lock : Flagship Hybrid (V2 Graph-Cut + 1px Zero-Leak White-Rim Lock
 *                    + Optional #0000FF Intact Stone Island Recovery)
 *
 * Works identically on:
 *   - User-selected ROI Box [x0, y0, x1, y1] (10-70ms live interactive tuning)
 *   - Full 4032x3024 Image (processes active crack corridor clusters only, <1.2s)
 * ============================================================================ */
((root) => {
  "use strict";

  const ALGORITHMS = [
    {
      id: "v1_hysteresis",
      shortName: "V1 滞后生长",
      name: "V1 · 双极性滞后生长 (黑缝+白边)",
      desc: "极速(~8ms)：沿黑缝核心向白边/暗纹测地生长，内缩削去平灰误包；参数响应最直接。"
    },
    {
      id: "v2_graphcut",
      shortName: "V2 宽带图割",
      name: "V2 · 宽带多线索 s-t 图割 (Boykov-Jolly)",
      desc: "全局能量最优(~35ms)：融合黑缝、相对白边、浅剥落纹理粗糙度与阶跃梯度，天然防长红瘤。"
    },
    {
      id: "v3_activefront",
      shortName: "V3 陡坎演化",
      name: "V3 · 梯度停驻波前演化 (Active Front)",
      desc: "曲线最顺滑(~20ms)：曲率正则波前向浅剥落区平滑扩张，遇最陡物理崖壁自动刹停。"
    },
    {
      id: "v4_hybrid_lock",
      shortName: "V4 全能锁边",
      name: "V4 · 全能混合 (宽带图割 + 1px白边零漏锁)",
      desc: "综合推荐(~45ms)：先宽带图割吃进浅剥落并平滑蓝岛，再做 1px 零漏白边硬锁与可选蓝岛恢复。"
    }
  ];

  const DEFAULT_PARAMS = {
    algo: "v4_hybrid_lock",
    maxExpand: 2,        // Max outward search distance (px), 0-42px
    maxShrink: 12,       // Max inward trim distance (px), 0-24px to tightly shave bloated grey margins
    whiteDelta: 34,      // Relative luma above local intact slab (muSlab + whiteDelta) for crisp white bevel
    darkDelta: 45,       // Relative luma below local intact slab (muSlab - darkDelta) for true dark fissure
    spallSens: 0.0,      // Subtle shallow spall shelf roughness sensitivity (0.0 - 2.5)
    smoothLambda: 2.95,  // Strong boundary smoothness & anti-tumor regularization weight (0.2 - 5.0)
    probWeight: 0.15,    // Light V5 neural prob.npy guidance weight (0.0 - 2.0)
    chalkVeto: true,     // Suppress cross-cutting straight white chalk/pencil scratches
    autoIsland: false    // Optionally punch intact smooth stone islands (#0000FF) inside wide cracks
  };

  const PRESETS = {
    white_exact: {
      label: "精准包白边",
      algo: "v4_hybrid_lock",
      maxExpand: 2,
      maxShrink: 12,
      whiteDelta: 34,
      darkDelta: 45,
      spallSens: 0.0,
      smoothLambda: 2.95,
      probWeight: 0.15,
      chalkVeto: true,
      autoIsland: false
    },
    subtle_spall: {
      label: "深挖浅剥落",
      algo: "v4_hybrid_lock",
      maxExpand: 26,
      maxShrink: 4,
      whiteDelta: 9,
      darkDelta: 15,
      spallSens: 1.35,
      smoothLambda: 1.15,
      probWeight: 0.7,
      chalkVeto: true,
      autoIsland: false
    },
    clean_bay: {
      label: "保守削灰湾",
      algo: "v2_graphcut",
      maxExpand: 7,
      maxShrink: 7,
      whiteDelta: 15,
      darkDelta: 19,
      spallSens: 0.25,
      smoothLambda: 1.55,
      probWeight: 0.45,
      chalkVeto: true,
      autoIsland: false
    },
    island_guard: {
      label: "宽坑挖蓝岛",
      algo: "v4_hybrid_lock",
      maxExpand: 16,
      maxShrink: 5,
      whiteDelta: 11,
      darkDelta: 17,
      spallSens: 0.8,
      smoothLambda: 1.25,
      probWeight: 0.6,
      chalkVeto: true,
      autoIsland: true
    }
  };

  // ---- Private Fast Array Helpers ----

  function _Clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function _SeparableBoxBlurF32(src, w, h, radius) {
    const r = Math.max(1, radius | 0);
    const tmp = new Float32Array(w * h);
    const dst = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      let sum = 0;
      let cnt = 0;
      const e0 = Math.min(r, w - 1);
      for (let x = 0; x <= e0; x++) { sum += src[row + x]; cnt++; }
      for (let x = 0; x < w; x++) {
        tmp[row + x] = sum / cnt;
        if (x + r + 1 < w) { sum += src[row + x + r + 1]; cnt++; }
        if (x - r >= 0) { sum -= src[row + x - r]; cnt--; }
      }
    }
    for (let x = 0; x < w; x++) {
      let sum = 0;
      let cnt = 0;
      const e0 = Math.min(r, h - 1);
      for (let y = 0; y <= e0; y++) { sum += tmp[y * w + x]; cnt++; }
      for (let y = 0; y < h; y++) {
        dst[y * w + x] = sum / cnt;
        if (y + r + 1 < h) { sum += tmp[(y + r + 1) * w + x]; cnt++; }
        if (y - r >= 0) { sum -= tmp[(y - r) * w + x]; cnt--; }
      }
    }
    return dst;
  }

  // Two-pass Chamfer 3-4 Euclidean distance transform (accurate to ~2% in O(N))
  function _DistanceTransformFromBinary(bin, w, h, targetVal, maxCap) {
    const n = w * h;
    const dist = new Float32Array(n);
    const inf = maxCap + 10;
    for (let i = 0; i < n; i++) dist[i] = bin[i] === targetVal ? 0 : inf;
    const d1 = 1.0;
    const d2 = 1.41421356;

    // Forward pass
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        const i = row + x;
        let v = dist[i];
        if (v === 0) continue;
        if (x > 0) { const t = dist[i - 1] + d1; if (t < v) v = t; }
        if (y > 0) {
          const t = dist[i - w] + d1; if (t < v) v = t;
          if (x > 0) { const t2 = dist[i - w - 1] + d2; if (t2 < v) v = t2; }
          if (x + 1 < w) { const t3 = dist[i - w + 1] + d2; if (t3 < v) v = t3; }
        }
        dist[i] = v;
      }
    }
    // Backward pass
    for (let y = h - 1; y >= 0; y--) {
      const row = y * w;
      for (let x = w - 1; x >= 0; x--) {
        const i = row + x;
        let v = dist[i];
        if (v === 0) continue;
        if (x + 1 < w) { const t = dist[i + 1] + d1; if (t < v) v = t; }
        if (y + 1 < h) {
          const t = dist[i + w] + d1; if (t < v) v = t;
          if (x + 1 < w) { const t2 = dist[i + w + 1] + d2; if (t2 < v) v = t2; }
          if (x > 0) { const t3 = dist[i + w - 1] + d2; if (t3 < v) v = t3; }
        }
        dist[i] = v > maxCap ? maxCap : v;
      }
    }
    return dist;
  }

  function _ComputePatchFeatures(lumaFull, maskFull, probFull, imgW, imgH, x0, y0, x1, y1, params) {
    const maxExp = _Clamp(Math.round(params.maxExpand), 0, 48);
    const maxShr = _Clamp(Math.round(params.maxShrink), 0, 24);
    const pad = Math.min(72, Math.max(maxExp, maxShr) + 30);

    const px0 = Math.max(0, x0 - pad);
    const py0 = Math.max(0, y0 - pad);
    const px1 = Math.min(imgW, x1 + pad);
    const py1 = Math.min(imgH, y1 + pad);
    const pw = px1 - px0;
    const ph = py1 - py0;
    const n = pw * ph;

    const luma = new Float32Array(n);
    const initMask = new Uint8Array(n);
    const prob = probFull ? new Float32Array(n) : null;

    for (let y = 0; y < ph; y++) {
      const gRow = (py0 + y) * imgW + px0;
      const pRow = y * pw;
      for (let x = 0; x < pw; x++) {
        luma[pRow + x] = lumaFull[gRow + x];
        initMask[pRow + x] = maskFull[gRow + x] ? 1 : 0;
        if (prob) prob[pRow + x] = probFull[gRow + x] / 255.0;
      }
    }

    // Distance fields relative to initial mask
    const dOut = _DistanceTransformFromBinary(initMask, pw, ph, 1, maxExp + 40);
    const dIn = _DistanceTransformFromBinary(initMask, pw, ph, 0, maxShr + 24);

    // Compute clean-collar slab global median & MAD first to reject crack/chalk outliers
    const collarVals = [];
    for (let i = 0; i < n; i++) {
      if (dOut[i] >= 12 && dOut[i] <= 46 && (!prob || prob[i] < 0.08)) {
        collarVals.push(luma[i]);
      }
    }
    if (collarVals.length < 32) {
      for (let i = 0; i < n; i++) if (initMask[i] === 0) collarVals.push(luma[i]);
    }
    collarVals.sort((a, b) => a - b);
    const globalMed = collarVals.length ? collarVals[(collarVals.length * 0.5) | 0] : 175.0;
    const q25 = collarVals.length ? collarVals[(collarVals.length * 0.25) | 0] : globalMed - 6;
    const q75 = collarVals.length ? collarVals[(collarVals.length * 0.75) | 0] : globalMed + 6;
    const globalStd = Math.max(4.5, Math.min(20.0, (q75 - q25) * 0.7413));

    // Normalized convolution for spatially varying intact slab luminance (excludes crack + extreme glare/dark)
    const slabNum = new Float32Array(n);
    const slabDen = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const isCleanOuter = (dOut[i] >= 8) &&
        (!prob || prob[i] < 0.08) &&
        Math.abs(luma[i] - globalMed) <= Math.max(24.0, 2.8 * globalStd);
      if (isCleanOuter) {
        slabNum[i] = luma[i];
        slabDen[i] = 1.0;
      }
    }
    const blurR = Math.min(36, Math.max(16, Math.round(maxExp * 1.1)));
    const numSm = _SeparableBoxBlurF32(slabNum, pw, ph, blurR);
    const denSm = _SeparableBoxBlurF32(slabDen, pw, ph, blurR);
    const slabMean = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      slabMean[i] = denSm[i] > 0.04 ? (numSm[i] / denSm[i]) : globalMed;
    }

    // Scharr gradient magnitude & directional components + Laplacian roughness
    const gradX = new Float32Array(n);
    const gradY = new Float32Array(n);
    const gradMag = new Float32Array(n);
    const lapAbs = new Float32Array(n);

    for (let y = 1; y < ph - 1; y++) {
      const r0 = (y - 1) * pw;
      const r1 = y * pw;
      const r2 = (y + 1) * pw;
      for (let x = 1; x < pw - 1; x++) {
        const i = r1 + x;
        const tl = luma[r0 + x - 1], tc = luma[r0 + x], tr = luma[r0 + x + 1];
        const ml = luma[r1 + x - 1], mc = luma[r1 + x], mr = luma[r1 + x + 1];
        const bl = luma[r2 + x - 1], bc = luma[r2 + x], br = luma[r2 + x + 1];
        const gx = (3 * (tr - tl) + 10 * (mr - ml) + 3 * (br - bl)) * 0.03125;
        const gy = (3 * (bl - tl) + 10 * (bc - tc) + 3 * (br - tr)) * 0.03125;
        gradX[i] = gx;
        gradY[i] = gy;
        gradMag[i] = Math.hypot(gx, gy);
        lapAbs[i] = Math.abs(4 * mc - ml - mr - tc - bc);
      }
    }

    // Local roughness (3px box mean of gradient + 0.5*laplacian) and intact slab baseline roughness
    const roughRaw = new Float32Array(n);
    for (let i = 0; i < n; i++) roughRaw[i] = gradMag[i] + 0.45 * lapAbs[i];
    const localRough = _SeparableBoxBlurF32(roughRaw, pw, ph, 3);
    const roughNum = new Float32Array(n);
    for (let i = 0; i < n; i++) roughNum[i] = slabDen[i] > 0.5 ? localRough[i] : 0;
    const rNumSm = _SeparableBoxBlurF32(roughNum, pw, ph, blurR);
    let globalRoughSum = 0, globalRoughCnt = 0;
    for (let i = 0; i < n; i++) if (slabDen[i] > 0.5) { globalRoughSum += localRough[i]; globalRoughCnt++; }
    const globalRough = globalRoughCnt > 16 ? (globalRoughSum / globalRoughCnt) : 6.0;
    const slabRough = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      slabRough[i] = Math.max(2.5, denSm[i] > 0.04 ? (rNumSm[i] / denSm[i]) : globalRough);
    }

    // Dark fissure anchor map & distance to genuine dark crack core
    const darkDelta = Math.max(6.0, Number(params.darkDelta));
    const darkCore = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const drop = slabMean[i] - luma[i];
      if ((drop >= darkDelta * 1.15 && dOut[i] <= maxExp + 4) ||
          (initMask[i] === 1 && drop >= darkDelta * 0.85)) {
        darkCore[i] = 1;
      }
    }
    const dDark = _DistanceTransformFromBinary(darkCore, pw, ph, 1, maxExp + 30);

    // Cross-cutting white chalk / thin linear scratch veto
    // Detects narrow bright stripes (width 2-7px) sandwiched between intact grey slab on BOTH opposite sides
    // along 4 axes (0, 45, 90, 135 deg) when not immediately hugging a dark crack trench.
    const chalkMask = new Uint8Array(n);
    if (params.chalkVeto) {
      const dirs = [[1, 0], [0, 1], [1, 1], [1, -1]];
      const wTh = Math.max(4.0, Number(params.whiteDelta) * 0.65);
      for (let y = 6; y < ph - 6; y++) {
        const row = y * pw;
        for (let x = 6; x < pw - 6; x++) {
          const i = row + x;
          if (dDark[i] <= 3.2) continue;
          const diff = luma[i] - slabMean[i];
          if (diff < wTh) continue;
          let isLinearScratch = false;
          for (let d = 0; d < 4; d++) {
            const dx = dirs[d][0], dy = dirs[d][1];
            const px = -dy, py = dx; // perpendicular normal
            // Check continuity along line (±5 px) AND intact slab drop on both perpendicular sides (±4..6 px)
            const a1 = luma[(y + dy * 5) * pw + (x + dx * 5)] - slabMean[i];
            const a2 = luma[(y - dy * 5) * pw + (x - dx * 5)] - slabMean[i];
            const b1 = luma[(y + dy * 9) * pw + (x + dx * 9)] - slabMean[i];
            const b2 = luma[(y - dy * 9) * pw + (x - dx * 9)] - slabMean[i];
            if (Math.min(a1, a2) >= wTh * 0.65 && Math.max(b1, b2) >= wTh * 0.55) {
              const s1 = Math.abs(luma[(y + py * 5) * pw + (x + px * 5)] - slabMean[i]);
              const s2 = Math.abs(luma[(y - py * 5) * pw + (x - px * 5)] - slabMean[i]);
              const dSide1 = dDark[(y + py * 5) * pw + (x + px * 5)];
              const dSide2 = dDark[(y - py * 5) * pw + (x - px * 5)];
              if (s1 < Math.max(12.0, globalStd * 1.45) && s2 < Math.max(12.0, globalStd * 1.45) &&
                  dSide1 > 3.5 && dSide2 > 3.5) {
                isLinearScratch = true;
                break;
              }
            }
          }
          if (isLinearScratch) chalkMask[i] = 1;
        }
      }
      // Dilate chalk veto by 1px to guard chalk fringe
      const chalkDil = new Uint8Array(chalkMask);
      for (let y = 1; y < ph - 1; y++) {
        const row = y * pw;
        for (let x = 1; x < pw - 1; x++) {
          const i = row + x;
          if (chalkMask[i] && dDark[i] > 3.0) {
            chalkDil[i - 1] = chalkDil[i + 1] = chalkDil[i - pw] = chalkDil[i + pw] = 1;
          }
        }
      }
      for (let i = 0; i < n; i++) if (dDark[i] > 3.0) chalkMask[i] = chalkDil[i];
    }

    // Inner ROI bounds in patch coordinates
    const rx0 = x0 - px0;
    const ry0 = y0 - py0;
    const rx1 = x1 - px0;
    const ry1 = y1 - py0;

    return {
      px0, py0, pw, ph, n, rx0, ry0, rx1, ry1,
      luma, initMask, prob, dOut, dIn, dDark,
      slabMean, globalMed, globalStd,
      gradX, gradY, gradMag, localRough, slabRough, chalkMask,
      maxExp, maxShr
    };
  }

  // ---- Shared Post-Cleanup inside ROI (ZERO detached red tumors & ZERO spurious tiny blue pinholes!) ----
  function _CleanSmallArtifacts(outMask, initMask, pw, ph, rx0, ry0, rx1, ry1, minSpeck = 10, maxNewHole = 160) {
    const n = pw * ph;
    const vis = new Uint8Array(n);
    const q = new Int32Array(n);

    // 1. Remove ALL newly spawned detached foreground bubbles inside ROI (must connect to initMask or ROI border!)
    for (let y = ry0; y < ry1; y++) {
      const row = y * pw;
      for (let x = rx0; x < rx1; x++) {
        const start = row + x;
        if (outMask[start] !== 1 || vis[start]) continue;
        let head = 0, tail = 0;
        let touchedInit = false;
        let touchedBorder = false;
        vis[start] = 1;
        q[tail++] = start;
        while (head < tail) {
          const idx = q[head++];
          if (initMask[idx] === 1) touchedInit = true;
          const cx = idx % pw, cy = (idx - cx) / pw;
          if (cx <= rx0 || cx >= rx1 - 1 || cy <= ry0 || cy >= ry1 - 1) touchedBorder = true;
          for (let dy = -1; dy <= 1; dy++) {
            const ny = cy + dy;
            if (ny < ry0 || ny >= ry1) continue;
            for (let dx = -1; dx <= 1; dx++) {
              if (!dx && !dy) continue;
              const nx = cx + dx;
              if (nx < rx0 || nx >= rx1) continue;
              const ni = ny * pw + nx;
              if (outMask[ni] === 1 && !vis[ni]) { vis[ni] = 1; q[tail++] = ni; }
            }
          }
        }
        if (!touchedBorder && (!touchedInit || tail < minSpeck)) {
          for (let k = 0; k < tail; k++) outMask[q[k]] = 0;
        }
      }
    }

    // 2. Fill newly created tiny interior 0-pinholes (< maxNewHole px) while preserving genuine pre-existing islands!
    vis.fill(0);
    for (let y = ry0; y < ry1; y++) {
      const row = y * pw;
      for (let x = rx0; x < rx1; x++) {
        const start = row + x;
        if (outMask[start] !== 0 || vis[start]) continue;
        let head = 0, tail = 0;
        let touchesBorder = false;
        let hadInitZero = 0;
        vis[start] = 1;
        q[tail++] = start;
        while (head < tail) {
          const idx = q[head++];
          if (initMask[idx] === 0) hadInitZero++;
          const cx = idx % pw, cy = (idx - cx) / pw;
          if (cx <= rx0 || cx >= rx1 - 1 || cy <= ry0 || cy >= ry1 - 1) touchesBorder = true;
          if (cx > rx0) { const ni = idx - 1; if (outMask[ni] === 0 && !vis[ni]) { vis[ni] = 1; q[tail++] = ni; } }
          if (cx + 1 < rx1) { const ni = idx + 1; if (outMask[ni] === 0 && !vis[ni]) { vis[ni] = 1; q[tail++] = ni; } }
          if (cy > ry0) { const ni = idx - pw; if (outMask[ni] === 0 && !vis[ni]) { vis[ni] = 1; q[tail++] = ni; } }
          if (cy + 1 < ry1) { const ni = idx + pw; if (outMask[ni] === 0 && !vis[ni]) { vis[ni] = 1; q[tail++] = ni; } }
        }
        if (!touchesBorder && (tail <= 24 || (tail <= maxNewHole && hadInitZero < tail * 0.92))) {
          for (let k = 0; k < tail; k++) outMask[q[k]] = 1;
        }
      }
    }
  }

  // ---- Optional Stage: #0000FF Intact Surface Stone Island Recovery ----
  function _RecoverStoneIslands(outMask, feat, params) {
    const { pw, ph, rx0, ry0, rx1, ry1, luma, slabMean, globalStd, localRough, slabRough, prob } = feat;
    const dInNow = _DistanceTransformFromBinary(outMask, pw, ph, 0, 24);
    const n = pw * ph;
    const cand = new Uint8Array(n);
    const lumaTol = Math.max(10.0, globalStd * 1.35);

    for (let y = ry0 + 2; y < ry1 - 2; y++) {
      const row = y * pw;
      for (let x = rx0 + 2; x < rx1 - 2; x++) {
        const i = row + x;
        if (outMask[i] !== 1 || dInNow[i] < 4.5) continue;
        const dev = Math.abs(luma[i] - slabMean[i]);
        const isSmoothSlab = dev <= lumaTol &&
          localRough[i] <= slabRough[i] * 1.48 &&
          (!prob || prob[i] < 0.78);
        if (isSmoothSlab) cand[i] = 1;
      }
    }

    // Keep connected smooth interior pockets >= 90 px surrounded by dark crack moat
    const vis = new Uint8Array(n);
    const q = new Int32Array(n);
    for (let y = ry0 + 2; y < ry1 - 2; y++) {
      const row = y * pw;
      for (let x = rx0 + 2; x < rx1 - 2; x++) {
        const start = row + x;
        if (!cand[start] || vis[start]) continue;
        let head = 0, tail = 0;
        let darkBorderCnt = 0, borderCnt = 0;
        vis[start] = 1;
        q[tail++] = start;
        while (head < tail) {
          const idx = q[head++];
          const cx = idx % pw, cy = (idx - cx) / pw;
          const nb = [idx - 1, idx + 1, idx - pw, idx + pw];
          for (let k = 0; k < 4; k++) {
            const ni = nb[k];
            if (cand[ni]) {
              if (!vis[ni]) { vis[ni] = 1; q[tail++] = ni; }
            } else {
              borderCnt++;
              if (slabMean[ni] - luma[ni] >= Math.max(10, params.darkDelta * 0.7)) darkBorderCnt++;
            }
          }
        }
        if (tail >= 90 && borderCnt > 0 && (darkBorderCnt / borderCnt) >= 0.42) {
          for (let k = 0; k < tail; k++) outMask[q[k]] = 0;
        }
      }
    }
  }

  // ============================================================================
  // VERSION 1: Dual-Polarity (Dark + White) Geodesic Hysteresis + Grey Bay Trim
  // ============================================================================
  function _RunV1Hysteresis(feat, params) {
    const {
      pw, ph, n, rx0, ry0, rx1, ry1, luma, initMask, prob, dOut, dIn, dDark,
      slabMean, localRough, slabRough, chalkMask, maxExp, maxShr
    } = feat;

    const out = new Uint8Array(initMask);
    const wTh = Math.max(4.0, Number(params.whiteDelta));
    const dTh = Math.max(5.0, Number(params.darkDelta));
    const spallS = Math.max(0.0, Number(params.spallSens));
    const pW = prob ? Math.max(0.0, Number(params.probWeight)) : 0.0;

    // 1. Outward geodesic BFS from existing mask through dark fissures, white bevels, & rough spall
    const q = new Int32Array(n);
    const queued = new Uint8Array(n);
    let head = 0, tail = 0;
    for (let y = ry0; y < ry1; y++) {
      const row = y * pw;
      for (let x = rx0; x < rx1; x++) {
        const i = row + x;
        if (out[i] === 1) { queued[i] = 1; q[tail++] = i; }
      }
    }

    while (head < tail) {
      const idx = q[head++];
      const cx = idx % pw, cy = (idx - cx) / pw;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = cy + dy;
        if (ny < ry0 || ny >= ry1) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (!dx && !dy) continue;
          const nx = cx + dx;
          if (nx < rx0 || nx >= rx1) continue;
          const ni = ny * pw + nx;
          if (queued[ni] || dOut[ni] > maxExp) continue;
          if (chalkMask[ni]) continue;

          const diff = luma[ni] - slabMean[ni];
          const isDark = -diff >= dTh;
          const isWhite = diff >= wTh && dDark[ni] <= Math.max(10, maxExp * 0.92);
          const roughRatio = localRough[ni] / slabRough[ni];
          const pBonus = prob ? prob[ni] * pW : 0;
          const isSubtleSpall = spallS > 0.05 &&
            dDark[ni] <= maxExp &&
            ((diff >= wTh * 0.48 && roughRatio >= (1.65 - 0.25 * spallS)) ||
             (-diff >= dTh * 0.55 && roughRatio >= (1.55 - 0.22 * spallS)) ||
             (pBonus >= 0.26 && (Math.abs(diff) >= 5.5 || roughRatio >= 1.35)));

          if (isDark || isWhite || isSubtleSpall) {
            out[ni] = 1;
            queued[ni] = 1;
            q[tail++] = ni;
          }
        }
      }
    }

    // 2. Inward peeling of flat intact-grey bays (up to maxShr iterations)
    if (maxShr > 0) {
      const greyHi = wTh * 0.65;
      const greyLo = dTh * 0.58;
      for (let it = 0; it < maxShr; it++) {
        const toStrip = [];
        for (let y = ry0 + 1; y < ry1 - 1; y++) {
          const row = y * pw;
          for (let x = rx0 + 1; x < rx1 - 1; x++) {
            const i = row + x;
            if (out[i] !== 1 || dIn[i] > maxShr + 0.5) continue;
            // Must be on current outer boundary
            if (out[i - 1] && out[i + 1] && out[i - pw] && out[i + pw]) continue;
            const diff = luma[i] - slabMean[i];
            const roughRatio = localRough[i] / slabRough[i];
            const pVal = prob ? prob[i] : 0;
            const isFlatGrey = (diff < greyHi) && (-diff < greyLo) &&
              (roughRatio < 1.35) && (pVal * pW < 0.35);
            if (isFlatGrey || chalkMask[i]) toStrip.push(i);
          }
        }
        if (!toStrip.length) break;
        for (let k = 0; k < toStrip.length; k++) out[toStrip[k]] = 0;
      }
    }

    _CleanSmallArtifacts(out, initMask, pw, ph, rx0, ry0, rx1, ry1, 10, 180);
    if (params.autoIsland) _RecoverStoneIslands(out, feat, params);
    return out;
  }

  // ============================================================================
  // Fast Typed-Array Dinic Max-Flow / Min-Cut Solver for V2 & V4 Graph-Cut
  // ============================================================================
  function _SolveDinicMinCut(numNodes, srcNode, snkNode, edgeFrom, edgeTo, edgeCap, edgeCount) {
    // Build CSR-style adjacency list via linked-list arrays (zero JS object allocations!)
    const totalArcs = edgeCount * 2;
    const head = new Int32Array(numNodes).fill(-1);
    const to = new Int32Array(totalArcs);
    const cap = new Float32Array(totalArcs);
    const next = new Int32Array(totalArcs);
    let ptr = 0;

    function addArc(u, v, c) {
      to[ptr] = v; cap[ptr] = c; next[ptr] = head[u]; head[u] = ptr++;
      to[ptr] = u; cap[ptr] = 0; next[ptr] = head[v]; head[v] = ptr++;
    }
    for (let e = 0; e < edgeCount; e++) addArc(edgeFrom[e], edgeTo[e], edgeCap[e]);

    const level = new Int32Array(numNodes);
    const cur = new Int32Array(numNodes);
    const q = new Int32Array(numNodes);
    const stkNode = new Int32Array(numNodes);
    const stkArc = new Int32Array(numNodes);
    const stkFlow = new Float32Array(numNodes);

    const EPS = 1e-3;
    let maxIters = 55;

    while (maxIters-- > 0) {
      // BFS level graph
      level.fill(-1);
      level[srcNode] = 0;
      let qh = 0, qt = 0;
      q[qt++] = srcNode;
      while (qh < qt) {
        const u = q[qh++];
        const lu = level[u] + 1;
        for (let e = head[u]; e !== -1; e = next[e]) {
          if (cap[e] > EPS) {
            const v = to[e];
            if (level[v] === -1) {
              level[v] = lu;
              if (v === snkNode) { qh = qt; break; }
              q[qt++] = v;
            }
          }
        }
      }
      if (level[snkNode] === -1) break;

      cur.set(head);
      // Iterative DFS blocking flow
      let sp = 0;
      stkNode[0] = srcNode;
      stkFlow[0] = 1e9;
      stkArc[0] = -1;
      let pushedAny = false;

      while (sp >= 0) {
        const u = stkNode[sp];
        if (u === snkNode) {
          const bottle = stkFlow[sp];
          for (let k = sp; k > 0; k--) {
            const arc = stkArc[k];
            cap[arc] -= bottle;
            cap[arc ^ 1] += bottle;
          }
          pushedAny = true;
          // Backtrack to first saturated edge
          let back = 0;
          for (let k = 1; k <= sp; k++) {
            if (cap[stkArc[k]] <= EPS) { back = k - 1; break; }
          }
          sp = back;
          // Recompute available residual along stack prefix
          for (let k = 1; k <= sp; k++) {
            stkFlow[k] = Math.min(stkFlow[k - 1], cap[stkArc[k]]);
          }
          continue;
        }
        let e = cur[u];
        while (e !== -1) {
          const v = to[e];
          if (cap[e] > EPS && level[v] === level[u] + 1) {
            cur[u] = e;
            sp++;
            stkNode[sp] = v;
            stkArc[sp] = e;
            stkFlow[sp] = Math.min(stkFlow[sp - 1], cap[e]);
            break;
          }
          e = next[e];
        }
        if (e === -1) {
          cur[u] = -1;
          level[u] = -1; // dead-end pruning
          sp--;
          if (sp >= 0 && cur[stkNode[sp]] !== -1) {
            cur[stkNode[sp]] = next[cur[stkNode[sp]]];
          }
        }
      }
      if (!pushedAny) break;
    }

    // Final reachability from srcNode -> S-side (FG=1)
    const inSource = new Uint8Array(numNodes);
    let qh = 0, qt = 0;
    inSource[srcNode] = 1;
    q[qt++] = srcNode;
    while (qh < qt) {
      const u = q[qh++];
      for (let e = head[u]; e !== -1; e = next[e]) {
        if (cap[e] > EPS) {
          const v = to[e];
          if (!inSource[v]) { inSource[v] = 1; q[qt++] = v; }
        }
      }
    }
    return inSource;
  }

  // ============================================================================
  // VERSION 2: Wide-Band Multi-Cue Directed s-t Graph-Cut (Boykov-Jolly)
  // ============================================================================
  function _RunV2GraphCut(feat, params) {
    const {
      pw, ph, n, rx0, ry0, rx1, ry1, luma, initMask, prob, dOut, dIn, dDark,
      slabMean, globalStd, gradMag, localRough, slabRough, chalkMask, maxExp, maxShr
    } = feat;

    const out = new Uint8Array(initMask);
    const wTh = Math.max(4.0, Number(params.whiteDelta));
    const dTh = Math.max(5.0, Number(params.darkDelta));
    const spallS = Math.max(0.0, Number(params.spallSens));
    const smoothL = Math.max(0.15, Number(params.smoothLambda));
    const pW = prob ? Math.max(0.0, Number(params.probWeight)) : 0.0;

    // Select active optimization band inside ROI
    const nodeIdx = new Int32Array(n).fill(-1);
    const nodePix = [];
    for (let y = ry0; y < ry1; y++) {
      const row = y * pw;
      for (let x = rx0; x < rx1; x++) {
        const i = row + x;
        if (dOut[i] <= maxExp + 0.5 && dIn[i] <= Math.max(1.5, maxShr + 1.5)) {
          nodeIdx[i] = nodePix.length;
          nodePix.push(i);
        }
      }
    }
    const M = nodePix.length;
    if (M < 4) return out;

    const SRC = M;
    const SNK = M + 1;
    const maxEdges = M * 10 + 16;
    const eFrom = new Int32Array(maxEdges);
    const eTo = new Int32Array(maxEdges);
    const eCap = new Float32Array(maxEdges);
    let eCnt = 0;

    const pushEdge = (u, v, c) => {
      if (c <= 1e-4) return;
      eFrom[eCnt] = u; eTo[eCnt] = v; eCap[eCnt] = c; eCnt++;
    };

    // Edge contrast sigma for Boykov-Jolly pairwise cliff snapping
    const sigmaE = Math.max(6.5, globalStd * 1.1);
    const inv2Sig2 = 1.0 / (2.0 * sigmaE * sigmaE);
    const HARD = 500.0;

    for (let u = 0; u < M; u++) {
      const i = nodePix[u];
      const x = i % pw, y = (i - x) / pw;

      // Hard-lock boundary of active band to preserve seamless connection outside ROI & deep core
      const onRoiBorder = (x === rx0 || x === rx1 - 1 || y === ry0 || y === ry1 - 1);
      if (onRoiBorder) {
        if (initMask[i] === 1) pushEdge(SRC, u, HARD);
        else pushEdge(u, SNK, HARD);
        continue;
      }
      if (dIn[i] > maxShr + 0.6 && initMask[i] === 1) {
        pushEdge(SRC, u, HARD);
        continue;
      }
      if (dOut[i] > maxExp && initMask[i] === 0) {
        pushEdge(u, SNK, HARD);
        continue;
      }

      const diff = luma[i] - slabMean[i];
      const roughRatio = localRough[i] / slabRough[i];
      const pVal = prob ? prob[i] : 0.0;

      // Multi-cue unary energy: positive -> prefers FG (crack/white-rim/spall), negative -> prefers BG (intact slab)
      let score = -2.05; // firm baseline protection for intact flat concrete slab

      // Cue A: Dark crack fissure
      if (-diff >= dTh * 0.58) {
        score += ((-diff - dTh * 0.58) / Math.max(5.0, dTh * 0.34)) * 2.75;
      }

      // Cue B: Sunlit white fractured mortar bevel (with chalk-line veto & proximity to dark trench)
      if (!chalkMask[i] && diff >= wTh * 0.62) {
        const prox = Math.exp(-Math.max(0, dDark[i] - 3.5) / Math.max(8.0, maxExp * 0.72));
        score += ((diff - wTh * 0.62) / Math.max(4.0, wTh * 0.34)) * 2.95 * prox;
      }

      // Cue C: Subtle peripheral spalling shelf (requires BOTH elevated roughness AND mild photometric shift/prob)
      if (!chalkMask[i] && spallS > 0.02) {
        const proxSpall = Math.exp(-Math.max(0, dDark[i] - 2.5) / Math.max(9.0, maxExp * 0.85));
        const rExcess = Math.max(0, roughRatio - 1.48);
        const lumaLift = diff > 5.0 ? Math.min(2.2, (diff - 5.0) / Math.max(4.5, wTh * 0.48)) : 0;
        const bruise = -diff > 6.5 ? Math.min(2.0, (-diff - 6.5) / Math.max(6.0, dTh * 0.55)) : 0;
        const photoGate = (lumaLift > 0.1 || bruise > 0.1 || pVal > 0.12) ? 1.0 : 0.25;
        const spallCue = (rExcess * 1.15 * photoGate + lumaLift * 1.05 + bruise * 0.75) * spallS * proxSpall;
        score += spallCue;
      }

      // Cue D: Optional neural soft probability prior
      if (prob && pW > 0) {
        score += (pVal - 0.18) * 3.0 * pW;
      }

      // Distance tether prevents outward drift on noisy concrete slabs
      if (dOut[i] > 1.0) {
        score -= 0.085 * dOut[i] / Math.max(0.45, 0.5 + 0.5 * spallS);
      }
      if (chalkMask[i]) score = -20.0;

      const uVal = _Clamp(score, -25.0, 25.0);
      if (uVal >= 0) pushEdge(SRC, u, uVal);
      else pushEdge(u, SNK, -uVal);
    }

    // 8-connected pairwise smoothness with strong cliff-edge snapping
    const nbOffsets = [
      [1, 0, 1.0],
      [0, 1, 1.0],
      [1, 1, 0.7071],
      [1, -1, 0.7071]
    ];
    for (let u = 0; u < M; u++) {
      const i = nodePix[u];
      const x = i % pw, y = (i - x) / pw;
      const li = luma[i];
      const ri = localRough[i];
      for (let d = 0; d < 4; d++) {
        const nx = x + nbOffsets[d][0];
        const ny = y + nbOffsets[d][1];
        if (nx < rx0 || nx >= rx1 || ny < ry0 || ny >= ry1) continue;
        const ni = ny * pw + nx;
        const v = nodeIdx[ni];
        if (v < 0) continue;

        const dl = li - luma[ni];
        const dr = (ri - localRough[ni]) * 0.55;
        const diff2 = dl * dl + dr * dr;
        // Steep gradient cliff -> low cut cost (contour locks onto edge!); smooth slab -> high cut cost (no tumors!)
        const edgeWeight = smoothL * nbOffsets[d][2] * (0.14 + 2.65 * Math.exp(-diff2 * inv2Sig2));
        pushEdge(u, v, edgeWeight);
        pushEdge(v, u, edgeWeight);
      }
    }

    const inSource = _SolveDinicMinCut(M + 2, SRC, SNK, eFrom, eTo, eCap, eCnt);
    for (let u = 0; u < M; u++) {
      out[nodePix[u]] = inSource[u] ? 1 : 0;
    }

    _CleanSmallArtifacts(out, initMask, pw, ph, rx0, ry0, rx1, ry1, 10, 180);
    if (params.autoIsland) _RecoverStoneIslands(out, feat, params);
    return out;
  }

  // ============================================================================
  // VERSION 3: Edge-Stopped Curvature-Regularized Active Front Evolution
  // ============================================================================
  function _RunV3ActiveFront(feat, params) {
    const {
      pw, ph, n, rx0, ry0, rx1, ry1, luma, initMask, prob, dOut, dIn, dDark,
      slabMean, globalStd, gradMag, localRough, slabRough, chalkMask, maxExp, maxShr
    } = feat;

    const wTh = Math.max(4.0, Number(params.whiteDelta));
    const dTh = Math.max(5.0, Number(params.darkDelta));
    const spallS = Math.max(0.0, Number(params.spallSens));
    const smoothL = Math.max(0.2, Number(params.smoothLambda));
    const pW = prob ? Math.max(0.0, Number(params.probWeight)) : 0.0;

    // Precompute continuous spall/crack drive field F(x) in [-1, +1] and edge-stopping brake g(x) in (0, 1]
    const drive = new Float32Array(n);
    const edgeStop = new Float32Array(n);
    const edgeK = Math.max(8.0, globalStd * 1.45);

    for (let y = ry0; y < ry1; y++) {
      const row = y * pw;
      for (let x = rx0; x < rx1; x++) {
        const i = row + x;
        const g = gradMag[i];
        edgeStop[i] = 1.0 / (1.0 + (g / edgeK) * (g / edgeK));
        if (chalkMask[i]) { drive[i] = -1.5; continue; }

        const diff = luma[i] - slabMean[i];
        const rRatio = localRough[i] / slabRough[i];
        const pVal = prob ? prob[i] : 0.0;
        const prox = Math.exp(-Math.max(0, dDark[i] - 2.0) / Math.max(10.0, maxExp * 0.9));

        const darkF = (-diff - dTh * 0.68) / Math.max(5.0, dTh * 0.42);
        const whiteF = ((diff - wTh * 0.68) / Math.max(4.5, wTh * 0.38)) * prox;
        const photoGate = (diff > 5.0 || -diff > 6.5 || pVal > 0.12) ? 1.0 : 0.25;
        const spallF = (spallS > 0.05)
          ? ((rRatio - 1.50) * 1.05 * photoGate + Math.max(0, diff - 5.5) / Math.max(5.5, wTh * 0.58) * 0.85) * spallS * prox - 0.45
          : -0.6;
        const probF = (prob && pW > 0) ? (pVal - 0.22) * 2.1 * pW : -0.25;

        drive[i] = _Clamp(Math.max(darkF, whiteF, spallF, probF) - 0.045 * dOut[i], -1.5, 2.0);
      }
    }

    let cur = new Uint8Array(initMask);
    let nxt = new Uint8Array(initMask);
    const iters = Math.min(28, Math.max(10, Math.round(maxExp * 1.15)));
    const curvThresh = _Clamp(Math.round(3 + smoothL * 1.1), 3, 5);

    for (let it = 0; it < iters; it++) {
      nxt.set(cur);
      let changed = 0;
      for (let y = ry0 + 1; y < ry1 - 1; y++) {
        const row = y * pw;
        for (let x = rx0 + 1; x < rx1 - 1; x++) {
          const i = row + x;
          // Count 8-connected foreground neighbors
          const fgN = cur[i - pw - 1] + cur[i - pw] + cur[i - pw + 1] +
                      cur[i - 1] + cur[i + 1] +
                      cur[i + pw - 1] + cur[i + pw] + cur[i + pw + 1];

          if (cur[i] === 0) {
            if (fgN === 0 || dOut[i] > maxExp) continue;
            // Expand if strong crack/white/spall drive AND not blocked on flat slab, or curvature-fill narrow notch
            const dVal = drive[i];
            if ((dVal > 0.12 && (fgN >= 2 || dVal > 0.55)) || (fgN >= 6 && dVal > -0.25)) {
              // Edge-stop brake: if pixel itself is flat neutral slab right past a cliff edge, halt!
              if (dVal > 0.0 || edgeStop[i] > 0.45) {
                nxt[i] = 1;
                changed++;
              }
            }
          } else {
            if (fgN === 8 || dIn[i] > maxShr + 0.5) continue;
            // Retract if clearly intact flat grey slab or thin 1px noisy whisker
            const dVal = drive[i];
            if ((dVal < -0.22 && fgN <= 5) || (fgN <= (8 - curvThresh) && dVal < 0.25)) {
              nxt[i] = 0;
              changed++;
            }
          }
        }
      }
      const swap = cur; cur = nxt; nxt = swap;
      if (changed === 0) break;
    }

    // Final 1-pass curvature polish (removes single-pixel spikes while preserving thin 1px hairlines)
    nxt.set(cur);
    for (let y = ry0 + 1; y < ry1 - 1; y++) {
      const row = y * pw;
      for (let x = rx0 + 1; x < rx1 - 1; x++) {
        const i = row + x;
        const fg4 = cur[i - 1] + cur[i + 1] + cur[i - pw] + cur[i + pw];
        if (cur[i] === 0 && fg4 >= 3 && drive[i] > -0.35) nxt[i] = 1;
        else if (cur[i] === 1 && fg4 <= 1 && dIn[i] <= maxShr && drive[i] < 0.35) nxt[i] = 0;
      }
    }

    _CleanSmallArtifacts(nxt, initMask, pw, ph, rx0, ry0, rx1, ry1, 10, 180);
    if (params.autoIsland) _RecoverStoneIslands(nxt, feat, params);
    return nxt;
  }

  // ============================================================================
  // VERSION 4 (Flagship): V2 Wide-Band Graph-Cut + 1px Zero-Leak White-Rim Lock
  // ============================================================================
  function _RunV4HybridLock(feat, params) {
    const {
      pw, ph, rx0, ry0, rx1, ry1, luma, initMask, dOut, dDark,
      slabMean, chalkMask, maxExp
    } = feat;

    // Stage 1: Globally optimal wide-band s-t Graph-Cut
    const out = _RunV2GraphCut(feat, Object.assign({}, params, { autoIsland: false }));

    // Stage 2: Strict 1..3px Zero-Leak White-Rim Lock along outer & inner rings
    // Guarantees bright fractured mortar lip pixels are NOT bisected or left outside #FF0000/#0000FF
    const wLockTh = Math.max(5.0, Number(params.whiteDelta) * 0.92);
    const maxLockPasses = Math.min(4, Math.max(2, Math.round(maxExp * 0.22)));
    for (let pass = 0; pass < maxLockPasses; pass++) {
      const toAdd = [];
      for (let y = ry0 + 1; y < ry1 - 1; y++) {
        const row = y * pw;
        for (let x = rx0 + 1; x < rx1 - 1; x++) {
          const i = row + x;
          if (out[i] !== 0 || chalkMask[i] || dOut[i] > maxExp) continue;
          if (dDark[i] > Math.max(10, maxExp * 0.95)) continue;
          // Must touch current foreground (4- or 8-connected)
          const touches = out[i - 1] || out[i + 1] || out[i - pw] || out[i + pw] ||
                          out[i - pw - 1] || out[i - pw + 1] || out[i + pw - 1] || out[i + pw + 1];
          if (!touches) continue;
          const lift = luma[i] - slabMean[i];
          if (lift >= wLockTh) toAdd.push(i);
        }
      }
      if (!toAdd.length) break;
      for (let k = 0; k < toAdd.length; k++) out[toAdd[k]] = 1;
    }

    // Stage 3: Smooth single-pixel convex spikes & micro-pinholes, then optional #0000FF island recovery
    _CleanSmallArtifacts(out, initMask, pw, ph, rx0, ry0, rx1, ry1, 10, 180);
    if (params.autoIsland) _RecoverStoneIslands(out, feat, params);
    return out;
  }

  // ============================================================================
  // Public Entry Points (PascalCase per Naming Standard)
  // ============================================================================

  function RunPostProcess(opts) {
    const t0 = (typeof performance !== "undefined" ? performance.now() : Date.now());
    const { luma, mask, probU8, W, H, roi } = opts;
    const params = Object.assign({}, DEFAULT_PARAMS, opts.params || {});

    const x0 = _Clamp(Math.floor(roi ? roi[0] : 0), 0, W - 1);
    const y0 = _Clamp(Math.floor(roi ? roi[1] : 0), 0, H - 1);
    const x1 = _Clamp(Math.ceil(roi ? roi[2] : W), x0 + 1, W);
    const y1 = _Clamp(Math.ceil(roi ? roi[3] : H), y0 + 1, H);

    // Quick check: does the ROI contain any crack pixels or neural probability at all?
    let hasSeed = false;
    const pW = probU8 ? params.probWeight : 0;
    for (let y = y0; y < y1 && !hasSeed; y++) {
      const row = y * W;
      for (let x = x0; x < x1; x++) {
        if (mask[row + x] === 1 || (pW > 0 && probU8[row + x] >= 80)) { hasSeed = true; break; }
      }
    }
    if (!hasSeed) {
      return {
        x0, y0, x1, y1,
        addedPx: 0, removedPx: 0, changedPx: 0,
        elapsedMs: 0,
        algo: params.algo,
        patchMask: null
      };
    }

    const feat = _ComputePatchFeatures(luma, mask, probU8 || null, W, H, x0, y0, x1, y1, params);
    let resPatch;
    if (params.algo === "v1_hysteresis") resPatch = _RunV1Hysteresis(feat, params);
    else if (params.algo === "v2_graphcut") resPatch = _RunV2GraphCut(feat, params);
    else if (params.algo === "v3_activefront") resPatch = _RunV3ActiveFront(feat, params);
    else resPatch = _RunV4HybridLock(feat, params);

    const rw = x1 - x0;
    const rh = y1 - y0;
    const outRoiMask = new Uint8Array(rw * rh);
    let addedPx = 0, removedPx = 0;

    for (let y = 0; y < rh; y++) {
      const pRow = (feat.ry0 + y) * feat.pw + feat.rx0;
      const gRow = (y0 + y) * W + x0;
      const oRow = y * rw;
      for (let x = 0; x < rw; x++) {
        const nv = resPatch[pRow + x];
        const ov = mask[gRow + x];
        outRoiMask[oRow + x] = nv;
        if (nv === 1 && ov === 0) addedPx++;
        else if (nv === 0 && ov === 1) removedPx++;
      }
    }

    const elapsedMs = (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0;
    return {
      x0, y0, x1, y1, rw, rh,
      addedPx, removedPx,
      changedPx: addedPx + removedPx,
      elapsedMs: Math.round(elapsedMs * 10) / 10,
      algo: params.algo,
      patchMask: outRoiMask
    };
  }

  // Full-Image Corridor Runner: chunks 4032x3024 into overlapping active tiles (only where cracks exist!)
  // so a 12MP photo finishes in ~0.3-1.0s with bounded memory and zero empty-slab waste!
  function RunFullImageCorridor(opts) {
    const t0 = (typeof performance !== "undefined" ? performance.now() : Date.now());
    const { luma, mask, probU8, W, H } = opts;
    const params = Object.assign({}, DEFAULT_PARAMS, opts.params || {});
    const tileStep = 384;
    const overlap = Math.min(48, Math.max(20, Math.round(params.maxExpand) + 8));

    const outMask = new Uint8Array(mask);
    let totalAdded = 0, totalRemoved = 0, activeTiles = 0;
    let minX = W, minY = H, maxX = -1, maxY = -1;

    for (let ty = 0; ty < H; ty += tileStep) {
      const y0 = ty;
      const y1 = Math.min(H, ty + tileStep);
      const ey0 = Math.max(0, y0 - overlap);
      const ey1 = Math.min(H, y1 + overlap);

      for (let tx = 0; tx < W; tx += tileStep) {
        const x0 = tx;
        const x1 = Math.min(W, tx + tileStep);
        const ex0 = Math.max(0, x0 - overlap);
        const ex1 = Math.min(W, x1 + overlap);

        // Skip completely empty background tiles in O(tile)
        let hasFg = false;
        for (let y = ey0; y < ey1 && !hasFg; y += 2) {
          const row = y * W;
          for (let x = ex0; x < ex1; x += 2) {
            if (mask[row + x] === 1) { hasFg = true; break; }
          }
        }
        if (!hasFg) continue;
        activeTiles++;

        const res = RunPostProcess({
          luma, mask, probU8, W, H,
          roi: [ex0, ey0, ex1, ey1],
          params
        });
        if (!res.patchMask) continue;

        // Write only the non-overlapping interior core [x0..x1, y0..y1] to eliminate tile seam artifacts!
        for (let y = y0; y < y1; y++) {
          const pRow = (y - ey0) * res.rw + (x0 - ex0);
          const gRow = y * W + x0;
          for (let x = 0; x < x1 - x0; x++) {
            const nv = res.patchMask[pRow + x];
            const ov = mask[gRow + x];
            outMask[gRow + x] = nv;
            if (nv !== ov) {
              if (nv === 1) totalAdded++;
              else totalRemoved++;
              const gx = x0 + x;
              if (gx < minX) minX = gx;
              if (gx > maxX) maxX = gx;
              if (y < minY) minY = y;
              if (y > maxY) maxY = y;
            }
          }
        }
      }
    }

    const elapsedMs = (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0;
    return {
      outMask,
      addedPx: totalAdded,
      removedPx: totalRemoved,
      changedPx: totalAdded + totalRemoved,
      activeTiles,
      dirtyBox: maxX >= minX ? [minX, minY, maxX + 1, maxY + 1] : null,
      elapsedMs: Math.round(elapsedMs * 10) / 10,
      algo: params.algo
    };
  }

  const api = {
    GetAlgorithms: () => ALGORITHMS.map((a) => Object.assign({}, a)),
    GetPresets: () => JSON.parse(JSON.stringify(PRESETS)),
    DefaultParams: () => Object.assign({}, DEFAULT_PARAMS),
    RunPostProcess,
    RunFullImageCorridor
  };

  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (root) root.CrackCV = api;
})(typeof window !== "undefined" ? window : globalThis);
