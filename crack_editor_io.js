/* ============================================================================
 * Crack Editor 4K — Lossless IO & Batch Studio Module (window.CrackIO)
 * - RFC-2083 PNG chunk (crPj) CRC32 embed/extract for 100% lossless project PNGs
 * - Smart Stem Auto-Pairing & Folder Grouping (crPj + .npy / raw + mask + .npy)
 * - Direct Typed-Array 1px/2px Overlay Builder & Batch Directory Exporter
 * - Half-Edge exact contour tracer + Douglas-Peucker for LabelMe JSON export
 * - LabelMe JSON rasterizer, external Red/Blue PNG reverse reconstructor,
 *   and IEEE-754 float16/float32/uint8 .npy neural probability map decoder
 * ============================================================================ */
(() => {
  "use strict";

  const CRC_TABLE = (() => {
    const t = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
      t[n] = c >>> 0;
    }
    return t;
  })();

  function crc32(bytes) {
    let c = 0xffffffff;
    for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  }

  async function deflateBytes(u8) {
    if (typeof CompressionStream === "undefined") return { bytes: u8, compressed: false };
    const cs = new CompressionStream("deflate");
    const writer = cs.writable.getWriter();
    writer.write(u8);
    writer.close();
    const buf = await new Response(cs.readable).arrayBuffer();
    return { bytes: new Uint8Array(buf), compressed: true };
  }

  async function inflateBytes(u8) {
    const ds = new DecompressionStream("deflate");
    const writer = ds.writable.getWriter();
    writer.write(u8);
    writer.close();
    const buf = await new Response(ds.readable).arrayBuffer();
    return new Uint8Array(buf);
  }

  function insertPngChunk(pngBytes, typeStr, payload) {
    if (pngBytes.length < 20 || pngBytes[0] !== 0x89 || pngBytes[1] !== 0x50) return pngBytes;
    const dv = new DataView(pngBytes.buffer, pngBytes.byteOffset, pngBytes.byteLength);
    let pos = 8, iendPos = -1;
    while (pos + 12 <= pngBytes.length) {
      const len = dv.getUint32(pos, false);
      const t = String.fromCharCode(pngBytes[pos + 4], pngBytes[pos + 5], pngBytes[pos + 6], pngBytes[pos + 7]);
      if (t === "IEND") { iendPos = pos; break; }
      pos += 12 + len;
    }
    if (iendPos < 0) return pngBytes;

    const chunk = new Uint8Array(12 + payload.length);
    const cdv = new DataView(chunk.buffer);
    cdv.setUint32(0, payload.length, false);
    for (let i = 0; i < 4; i++) chunk[4 + i] = typeStr.charCodeAt(i);
    chunk.set(payload, 8);
    cdv.setUint32(8 + payload.length, crc32(chunk.subarray(4, 8 + payload.length)), false);

    const out = new Uint8Array(pngBytes.length + chunk.length);
    out.set(pngBytes.subarray(0, iendPos), 0);
    out.set(chunk, iendPos);
    out.set(pngBytes.subarray(iendPos), iendPos + chunk.length);
    return out;
  }

  function extractPngChunk(pngBytes, typeStr) {
    if (pngBytes.length < 20 || pngBytes[0] !== 0x89 || pngBytes[1] !== 0x50) return null;
    const dv = new DataView(pngBytes.buffer, pngBytes.byteOffset, pngBytes.byteLength);
    let pos = 8;
    while (pos + 12 <= pngBytes.length) {
      const len = dv.getUint32(pos, false);
      const t = String.fromCharCode(pngBytes[pos + 4], pngBytes[pos + 5], pngBytes[pos + 6], pngBytes[pos + 7]);
      if (t === typeStr && pos + 8 + len <= pngBytes.length) {
        return pngBytes.slice(pos + 8, pos + 8 + len);
      }
      if (t === "IEND") break;
      pos += 12 + len;
    }
    return null;
  }

  function canvasToPngBytes(canvas) {
    return new Promise((res, rej) => {
      canvas.toBlob((blob) => {
        if (!blob) { rej(new Error("PNG 编码失败")); return; }
        blob.arrayBuffer().then((ab) => res(new Uint8Array(ab)), rej);
      }, "image/png");
    });
  }

  function buildMaskCanvas(mask, W, H) {
    const tmp = document.createElement("canvas");
    tmp.width = W; tmp.height = H;
    const ctx = tmp.getContext("2d");
    const im = ctx.createImageData(W, H);
    const d = im.data;
    for (let i = 0; i < W * H; i++) {
      const v = mask[i] ? 255 : 0;
      const j = i << 2;
      d[j] = v; d[j + 1] = v; d[j + 2] = v; d[j + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
    return tmp;
  }

  // Exact typed-array 1px/2px Red/Blue overlay builder (works on any tab without mutating active tileCanvases!)
  function buildOverlayRgbaFromMask(mask, bgLabel, W, H, lineWidth = 1, showRed = true, showBlue = true) {
    const out = new Uint8ClampedArray(W * H * 4);
    const thick2 = lineWidth >= 2;
    for (let y = 0; y < H; y++) {
      const row = y * W;
      const hasUp = y > 0, hasDn = y + 1 < H;
      for (let x = 0; x < W; x++) {
        const i = row + x;
        if (mask[i] === 1) {
          if ((x === 0 || x + 1 === W || y === 0 || y + 1 === H) && showRed) {
            const oi = i << 2;
            out[oi] = 255; out[oi + 1] = 0; out[oi + 2] = 0; out[oi + 3] = 255;
          }
          continue;
        }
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
          const oi = i << 2;
          if (bgLabel[i] === 1 && showRed) {
            out[oi] = 255; out[oi + 1] = 0; out[oi + 2] = 0; out[oi + 3] = 255;
          } else if (bgLabel[i] === 0 && showBlue) {
            out[oi] = 0; out[oi + 1] = 0; out[oi + 2] = 255; out[oi + 3] = 255;
          }
        }
      }
    }
    return out;
  }

  function triggerDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  }

  async function saveBlobWithPickerOrDownload(blob, filename, mimeDesc, ext) {
    if (typeof window !== "undefined" && window.showSaveFilePicker) {
      try {
        const handle = await window.showSaveFilePicker({
          suggestedName: filename,
          types: [{ description: mimeDesc, accept: { [blob.type || "application/octet-stream"]: [ext] } }]
        });
        const writable = await handle.createWritable();
        await writable.write(blob);
        await writable.close();
        return true;
      } catch (err) {
        if (err && err.name === "AbortError") return false;
      }
    }
    triggerDownload(blob, filename);
    return true;
  }

  async function saveNamedBatchFiles(fileItems, onProgress) {
    // fileItems: Array<{ filename, mimeType, buildBytes: async () => Uint8Array }>
    if (!fileItems.length) return { savedCount: 0, mode: "none" };
    if (typeof window !== "undefined" && window.showDirectoryPicker) {
      let dirHandle = null;
      try {
        dirHandle = await window.showDirectoryPicker({ mode: "readwrite" });
      } catch (err) {
        if (err && err.name === "AbortError") return { savedCount: 0, mode: "cancelled" };
      }
      if (dirHandle) {
        let savedCount = 0;
        for (let idx = 0; idx < fileItems.length; idx++) {
          const item = fileItems[idx];
          if (onProgress) onProgress(idx + 1, fileItems.length, item.filename);
          const bytes = await item.buildBytes();
          const fh = await dirHandle.getFileHandle(item.filename, { create: true });
          const writable = await fh.createWritable();
          await writable.write(bytes);
          await writable.close();
          savedCount++;
        }
        return { savedCount, mode: "directory" };
      }
    }
    // Fallback: staggered sequential browser downloads
    let savedCount = 0;
    for (let idx = 0; idx < fileItems.length; idx++) {
      const item = fileItems[idx];
      if (onProgress) onProgress(idx + 1, fileItems.length, item.filename);
      const bytes = await item.buildBytes();
      triggerDownload(new Blob([bytes], { type: item.mimeType || "application/octet-stream" }), item.filename);
      savedCount++;
      if (idx + 1 < fileItems.length) await new Promise((r) => setTimeout(r, 180));
    }
    return { savedCount, mode: "download" };
  }

  // ---- Pack / Unpack crPj Lossless Project Chunk ----
  async function buildProjectPngBytes({ imgCanvas, imgCtx, mask, bgLabel, W, H, lineWidth = 1, drawOverlayToCanvas }) {
    const comp = document.createElement("canvas");
    comp.width = W; comp.height = H;
    const compCtx = comp.getContext("2d");
    compCtx.drawImage(imgCanvas, 0, 0);

    const ovTmp = document.createElement("canvas");
    ovTmp.width = W; ovTmp.height = H;
    let ovData = null;
    if (drawOverlayToCanvas) {
      drawOverlayToCanvas(ovTmp);
      ovData = ovTmp.getContext("2d").getImageData(0, 0, W, H).data;
    } else {
      ovData = buildOverlayRgbaFromMask(mask, bgLabel, W, H, lineWidth, true, true);
      ovTmp.getContext("2d").putImageData(new ImageData(ovData, W, H), 0, 0);
    }
    compCtx.drawImage(ovTmp, 0, 0);

    const visPng = await canvasToPngBytes(comp);
    const maskPng = await canvasToPngBytes(buildMaskCanvas(mask, W, H));

    const origData = imgCtx.getImageData(0, 0, W, H).data;
    let count = 0;
    for (let i = 0; i < W * H; i++) if (ovData[(i << 2) + 3] > 0) count++;

    const patchRaw = new Uint8Array(4 + count * 7);
    const pdv = new DataView(patchRaw.buffer);
    pdv.setUint32(0, count, true);
    let off = 4;
    for (let i = 0; i < W * H; i++) {
      const j = i << 2;
      if (ovData[j + 3] > 0) {
        pdv.setUint32(off, i, true);
        patchRaw[off + 4] = origData[j];
        patchRaw[off + 5] = origData[j + 1];
        patchRaw[off + 6] = origData[j + 2];
        off += 7;
      }
    }
    const { bytes: patchBytes, compressed } = await deflateBytes(patchRaw);

    const payload = new Uint8Array(14 + maskPng.length + patchBytes.length);
    payload[0] = 0x43; payload[1] = 0x52; payload[2] = 0x50; payload[3] = 0x4a; payload[4] = 0x01;
    payload[5] = compressed ? 1 : 0;
    const dv = new DataView(payload.buffer);
    dv.setUint32(6, maskPng.length, true);
    dv.setUint32(10, patchBytes.length, true);
    payload.set(maskPng, 14);
    payload.set(patchBytes, 14 + maskPng.length);

    const outPng = insertPngChunk(visPng, "crPj", payload);
    return { outPng, payloadKb: Math.round(payload.length / 1024) };
  }

  async function exportProjectPng({ imgCanvas, imgCtx, mask, bgLabel, W, H, lineWidth, stem, drawOverlayToCanvas }) {
    const { outPng, payloadKb } = await buildProjectPngBytes({
      imgCanvas, imgCtx, mask, bgLabel, W, H, lineWidth, drawOverlayToCanvas
    });
    const blob = new Blob([outPng], { type: "image/png" });
    const outName = stem ? `${stem}.project.png` : `hr_vis_${W}x${H}_${lineWidth}px_refined.png`;
    const saved = await saveBlobWithPickerOrDownload(
      blob, outName, "无损标注工程图 PNG", ".png"
    );
    return { saved, kb: payloadKb };
  }

  async function restoreCrPjPayload(payload, imgCtx, W, H, loadImgUrl, applyMaskEl) {
    if (payload.length < 14 ||
        payload[0] !== 0x43 || payload[1] !== 0x52 || payload[2] !== 0x50 || payload[3] !== 0x4a) {
      throw new Error("无效的 crPj 工程块");
    }
    const compressed = (payload[5] & 1) !== 0;
    const dv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
    const maskLen = dv.getUint32(6, true);
    const patchLen = dv.getUint32(10, true);
    const maskPngBytes = payload.subarray(14, 14 + maskLen);
    const patchBytes = payload.subarray(14 + maskLen, 14 + maskLen + patchLen);
    const patchRaw = compressed ? await inflateBytes(patchBytes) : patchBytes;

    const imgData = imgCtx.getImageData(0, 0, W, H);
    const d = imgData.data;
    const pdv = new DataView(patchRaw.buffer, patchRaw.byteOffset, patchRaw.byteLength);
    const count = pdv.getUint32(0, true);
    let off = 4;
    for (let k = 0; k < count; k++) {
      const idx = pdv.getUint32(off, true);
      const j = idx << 2;
      d[j] = patchRaw[off + 4];
      d[j + 1] = patchRaw[off + 5];
      d[j + 2] = patchRaw[off + 6];
      d[j + 3] = 255;
      off += 7;
    }
    imgCtx.putImageData(imgData, 0, 0);

    const maskUrl = URL.createObjectURL(new Blob([maskPngBytes], { type: "image/png" }));
    const mkEl = await loadImgUrl(maskUrl);
    applyMaskEl(mkEl);
    URL.revokeObjectURL(maskUrl);
  }

  // ---- Smart Stem Auto-Pairing & Folder Grouping ----
  const IGNORED_FOLDER_DIRS = new Set(["xcf_2layer", "qa_crops", "local_600pct_crops", "__pycache__", ".git", ".venv", "node_modules"]);
  const COLLAGE_NAME_RE = /(?:^|[_-])(?:overview|audit_grid|audit_target|audit_hrtest|zoom\d*pct|600pct|pix10x)(?:[_.-]|$)/i;
  const IGNORED_JSON_NAMES = new Set([
    "workbench_manifest.json", "infer_summary.json", "stage_profile.json",
    "edit_log.json", "defect_manifest.json", "kernel-metadata.json", "dataset-metadata.json", "package.json"
  ]);

  function deriveCleanStemFromFilename(filename) {
    return (filename || "crack")
      .replace(/\.project\.png$/i, "")
      .replace(/_project\.png$/i, "")
      .replace(/_(?:raw|orig|clean|img|vis_1px|vis_v\d+|vis_raw|vis|annotated|mask_1px_clean|mask_clean|mask_v\d+_raw|mask_v\d+|mask_refined|mask|prob_u8|prob_f16|prob|labelme|labels?)\.[^.]+$/i, "")
      .replace(/\.[^.]+$/, "");
  }

  function classifyStudioFile(filename, parentDir = "") {
    const base = filename.split(/[\\/]/).pop();
    const low = base.toLowerCase();
    if (IGNORED_JSON_NAMES.has(low)) return null;
    if (!/\.(png|jpe?g|webp|npy|json)$/i.test(low)) return null;

    let m;
    if ((m = base.match(/^(.+?)(?:\.project|_project)\.png$/i))) {
      return { stem: m[1], role: "project", isNpy: false };
    }
    if ((m = base.match(/^(.+?)_(?:prob_u8|prob_f16|prob)\.(npy|png)$/i))) {
      return { stem: m[1], role: "prob", isNpy: low.endsWith(".npy") };
    }
    if (low === "prob.npy" || low === "prob_u8.png") {
      return { stem: parentDir || "session", role: "prob", isNpy: low.endsWith(".npy") };
    }
    if ((m = base.match(/^(.+?)\.npy$/i))) {
      return { stem: m[1], role: "prob", isNpy: true };
    }
    if ((m = base.match(/^(.+?)_(?:mask_1px_clean|mask_clean|mask_v\d+_raw|mask_v\d+|mask_refined|mask)\.png$/i))) {
      return { stem: m[1], role: "mask", isNpy: false };
    }
    if (low === "mask.png" || low === "gt_mask.png" || low === "current_mask.png") {
      return { stem: parentDir || "session", role: "mask", isNpy: false };
    }
    if ((m = base.match(/^(.+?)(?:_labelme|_labels?)?\.json$/i))) {
      return { stem: m[1], role: "json", isNpy: false };
    }
    if ((m = base.match(/^(.+?)_(?:vis_1px|vis_v\d+|vis_raw|vis|annotated)\.(png|jpe?g|webp)$/i))) {
      return { stem: m[1], role: "vis", isNpy: false };
    }
    if ((m = base.match(/^(.+?)_(?:raw|orig|clean|img)\.(png|jpe?g|webp)$/i))) {
      return { stem: m[1], role: "raw", isNpy: false };
    }
    if (/^(?:raw|orig|image|img)\.(png|jpe?g|webp)$/i.test(low)) {
      return { stem: parentDir || "session", role: "raw", isNpy: false };
    }
    if ((m = base.match(/^(.+?)\.(png|jpe?g|webp)$/i))) {
      return { stem: m[1], role: "image_or_project", isNpy: false };
    }
    return null;
  }

  function groupProjectFiles(fileList, options = {}) {
    // fileList: Array<File | { name, webkitRelativePath?, relativePath? }>
    const isFolderBatch = !!options.isFolderBatch;
    const groupsMap = new Map();
    const standaloneAux = [];

    for (const file of fileList) {
      const relRaw = (file.relativePath || file.webkitRelativePath || file.name || "").replace(/\\/g, "/");
      const parts = relRaw.split("/").filter(Boolean);
      const baseName = parts[parts.length - 1] || file.name;
      const subDirs = parts.slice(0, -1);

      if (isFolderBatch) {
        if (subDirs.some((d) => IGNORED_FOLDER_DIRS.has(d.toLowerCase()))) continue;
        if (COLLAGE_NAME_RE.test(baseName)) continue;
      }

      const immediateDir = subDirs.length > 0 ? subDirs[subDirs.length - 1] : "";
      // Exclude root selected folder name from dirKey if webkitRelativePath starts with rootDir/...
      const subPathKey = subDirs.length > 1 ? subDirs.slice(1).join("/") : "";
      const info = classifyStudioFile(baseName, immediateDir);
      if (!info) continue;

      const groupKey = subPathKey ? `${subPathKey}/${info.stem}` : info.stem;
      let g = groupsMap.get(groupKey);
      if (!g) {
        g = {
          groupKey,
          stem: info.stem,
          subPathKey,
          project: null,
          raw: null,
          imageOrProject: null,
          vis: null,
          mask: null,
          json: null,
          probNpy: null,
          probPng: null
        };
        groupsMap.set(groupKey, g);
      }
      if (info.role === "project") g.project = file;
      else if (info.role === "raw") g.raw = file;
      else if (info.role === "image_or_project") g.imageOrProject = file;
      else if (info.role === "vis") g.vis = file;
      else if (info.role === "mask") g.mask = file;
      else if (info.role === "json") g.json = file;
      else if (info.role === "prob") {
        if (info.isNpy) g.probNpy = file;
        else g.probPng = file;
      }
    }

    // Disambiguate display titles if multiple subfolders share the same stem (e.g. hydrogen/real60 vs carbon/real60)
    const stemCounts = new Map();
    for (const g of groupsMap.values()) stemCounts.set(g.stem, (stemCounts.get(g.stem) || 0) + 1);

    const resolvedGroups = [];
    for (const g of groupsMap.values()) {
      const probFile = g.probNpy || g.probPng || null;
      const displayStem = (stemCounts.get(g.stem) > 1 && g.subPathKey) ? `${g.subPathKey}/${g.stem}` : g.stem;

      if (g.project) {
        // Priority 1: {stem}.project.png (crPj lossless RGB + mask) + optional {stem}_prob.npy
        // Redundant raw / vis / mask / json in the same stem group are intentionally skipped!
        resolvedGroups.push({
          groupKey: g.groupKey,
          stem: displayStem,
          primaryFile: g.project,
          primaryMode: "project",
          maskFile: null,
          probFile
        });
      } else if (g.raw || g.imageOrProject) {
        // Priority 2: {stem}_raw.png + optional {stem}_mask.png / json + optional {stem}_prob.npy
        resolvedGroups.push({
          groupKey: g.groupKey,
          stem: displayStem,
          primaryFile: g.raw || g.imageOrProject,
          primaryMode: "raw_or_auto",
          maskFile: g.mask || g.json || null,
          probFile
        });
      } else if (g.vis) {
        // Priority 3: {stem}_vis_1px.png (checks crPj first, else reverse-engineers Red/Blue)
        resolvedGroups.push({
          groupKey: g.groupKey,
          stem: displayStem,
          primaryFile: g.vis,
          primaryMode: "vis",
          maskFile: g.mask || g.json || null,
          probFile
        });
      } else {
        if (g.mask) standaloneAux.push({ type: "mask", stem: g.stem, file: g.mask });
        if (g.json) standaloneAux.push({ type: "json", stem: g.stem, file: g.json });
        if (probFile) standaloneAux.push({ type: "prob", stem: g.stem, file: probFile });
      }
    }

    resolvedGroups.sort((a, b) => a.groupKey.localeCompare(b.groupKey, undefined, { numeric: true, sensitivity: "base" }));
    return { groups: resolvedGroups, standaloneAux };
  }

  // ---- Reverse-Engineer Ordinary Red/Blue Annotated PNG (No crPj metadata) ----
  function reconstructFromRedBlueVis(imgCtx, mask, bfsQueue, W, H) {
    const imgData = imgCtx.getImageData(0, 0, W, H);
    const d = imgData.data;
    const isRed = new Uint8Array(W * H);
    const isBlue = new Uint8Array(W * H);
    let redCnt = 0, blueCnt = 0;
    for (let i = 0; i < W * H; i++) {
      const j = i << 2;
      const r = d[j], g = d[j + 1], b = d[j + 2];
      if (r >= 175 && (r - g) >= 80 && (r - b) >= 80) { isRed[i] = 1; redCnt++; }
      else if (b >= 165 && (b - r) >= 70 && (b - g) >= 35) { isBlue[i] = 1; blueCnt++; }
    }
    if (redCnt < 20) return false;

    const ext = new Uint8Array(W * H);
    let h = 0, t = 0;
    for (let x = 0; x < W; x++) {
      if (!isRed[x]) { ext[x] = 1; bfsQueue[t++] = x; }
      const b = (H - 1) * W + x;
      if (!isRed[b] && !ext[b]) { ext[b] = 1; bfsQueue[t++] = b; }
    }
    for (let y = 1; y < H - 1; y++) {
      const l = y * W, r = l + W - 1;
      if (!isRed[l] && !ext[l]) { ext[l] = 1; bfsQueue[t++] = l; }
      if (!isRed[r] && !ext[r]) { ext[r] = 1; bfsQueue[t++] = r; }
    }
    while (h < t) {
      const cur = bfsQueue[h++];
      const x = cur % W, y = (cur - x) / W;
      if (x > 0 && !isRed[cur - 1] && !ext[cur - 1]) { ext[cur - 1] = 1; bfsQueue[t++] = cur - 1; }
      if (x + 1 < W && !isRed[cur + 1] && !ext[cur + 1]) { ext[cur + 1] = 1; bfsQueue[t++] = cur + 1; }
      if (y > 0 && !isRed[cur - W] && !ext[cur - W]) { ext[cur - W] = 1; bfsQueue[t++] = cur - W; }
      if (y + 1 < H && !isRed[cur + W] && !ext[cur + W]) { ext[cur + W] = 1; bfsQueue[t++] = cur + W; }
    }
    for (let i = 0; i < W * H; i++) mask[i] = (ext[i] || isRed[i]) ? 0 : 1;

    if (blueCnt >= 12) {
      const notIsl = new Uint8Array(W * H);
      h = 0; t = 0;
      for (let i = 0; i < W * H; i++) {
        if ((ext[i] || isRed[i]) && !isBlue[i]) { notIsl[i] = 1; bfsQueue[t++] = i; }
      }
      while (h < t) {
        const cur = bfsQueue[h++];
        const x = cur % W, y = (cur - x) / W;
        if (x > 0 && !isBlue[cur - 1] && !notIsl[cur - 1]) { notIsl[cur - 1] = 1; bfsQueue[t++] = cur - 1; }
        if (x + 1 < W && !isBlue[cur + 1] && !notIsl[cur + 1]) { notIsl[cur + 1] = 1; bfsQueue[t++] = cur + 1; }
        if (y > 0 && !isBlue[cur - W] && !notIsl[cur - W]) { notIsl[cur - W] = 1; bfsQueue[t++] = cur - W; }
        if (y + 1 < H && !isBlue[cur + W] && !notIsl[cur + W]) { notIsl[cur + W] = 1; bfsQueue[t++] = cur + W; }
      }
      for (let i = 0; i < W * H; i++) if (!notIsl[i] || isBlue[i]) mask[i] = 0;
    }

    const cleanPx = new Uint8Array(W * H);
    for (let i = 0; i < W * H; i++) cleanPx[i] = (isRed[i] || isBlue[i]) ? 0 : 1;
    for (let pass = 0; pass < 3; pass++) {
      const nextClean = cleanPx.slice();
      for (let y = 0; y < H; y++) {
        const row = y * W;
        for (let x = 0; x < W; x++) {
          const i = row + x;
          if (cleanPx[i]) continue;
          let sr = 0, sg = 0, sb = 0, cnt = 0;
          for (let dy = -2; dy <= 2; dy++) {
            const ny = y + dy; if (ny < 0 || ny >= H) continue;
            const nr = ny * W;
            for (let dx = -2; dx <= 2; dx++) {
              const nx = x + dx; if (nx < 0 || nx >= W) continue;
              const ni = nr + nx;
              if (cleanPx[ni]) {
                const nj = ni << 2;
                sr += d[nj]; sg += d[nj + 1]; sb += d[nj + 2]; cnt++;
              }
            }
          }
          if (cnt > 0) {
            const j = i << 2;
            d[j] = Math.round(sr / cnt); d[j + 1] = Math.round(sg / cnt); d[j + 2] = Math.round(sb / cnt);
            nextClean[i] = 1;
          }
        }
      }
      cleanPx.set(nextClean);
    }
    imgCtx.putImageData(imgData, 0, 0);
    return true;
  }

  // ---- Half-Edge Exact Contour Tracer + Douglas-Peucker (LabelMe JSON) ----
  function rdpSimplify(pts, eps) {
    if (pts.length <= 4) return pts;
    const eps2 = eps * eps;
    const keep = new Uint8Array(pts.length);
    keep[0] = 1; keep[pts.length - 1] = 1;
    const stack = [[0, pts.length - 1]];
    while (stack.length) {
      const [s, e] = stack.pop();
      let maxD2 = -1, idx = -1;
      const [x1, y1] = pts[s], [x2, y2] = pts[e];
      const dx = x2 - x1, dy = y2 - y1, len2 = dx * dx + dy * dy;
      for (let i = s + 1; i < e; i++) {
        const [px, py] = pts[i];
        let d2;
        if (len2 === 0) d2 = (px - x1) * (px - x1) + (py - y1) * (py - y1);
        else {
          const t = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / len2));
          const vx = x1 + t * dx - px, vy = y1 + t * dy - py;
          d2 = vx * vx + vy * vy;
        }
        if (d2 > maxD2) { maxD2 = d2; idx = i; }
      }
      if (maxD2 > eps2 && idx > s) { keep[idx] = 1; stack.push([s, idx], [idx, e]); }
    }
    const res = [];
    for (let i = 0; i < pts.length; i++) if (keep[i]) res.push(pts[i]);
    return res;
  }

  function extractLabelMeShapes(mask, W, H, eps = 1.5) {
    const edgeMap = new Map();
    const keyOf = (x, y) => y * (W + 1) + x;
    const addEdge = (x0, y0, x1, y1, dir) => {
      const k = keyOf(x0, y0);
      let arr = edgeMap.get(k);
      if (!arr) { arr = []; edgeMap.set(k, arr); }
      arr.push({ x0, y0, x1, y1, dir, used: false });
    };
    for (let y = 0; y < H; y++) {
      const row = y * W;
      for (let x = 0; x < W; x++) {
        if (!mask[row + x]) continue;
        if (y === 0 || !mask[row - W + x]) addEdge(x, y, x + 1, y, 0);
        if (x === W - 1 || !mask[row + x + 1]) addEdge(x + 1, y, x + 1, y + 1, 1);
        if (y === H - 1 || !mask[row + W + x]) addEdge(x + 1, y + 1, x, y + 1, 2);
        if (x === 0 || !mask[row + x - 1]) addEdge(x, y + 1, x, y, 3);
      }
    }
    const shapes = [];
    for (const arr of edgeMap.values()) {
      for (const startEdge of arr) {
        if (startEdge.used) continue;
        const raw = [];
        let cur = startEdge;
        while (cur && !cur.used) {
          cur.used = true;
          raw.push([cur.x0, cur.y0]);
          const nextArr = edgeMap.get(keyOf(cur.x1, cur.y1));
          if (!nextArr) break;
          const prefOrder = [(cur.dir + 1) & 3, cur.dir, (cur.dir + 3) & 3, (cur.dir + 2) & 3];
          let nxt = null;
          for (const pd of prefOrder) {
            for (const cand of nextArr) {
              if (!cand.used && cand.dir === pd) { nxt = cand; break; }
            }
            if (nxt) break;
          }
          cur = nxt;
        }
        if (raw.length < 4) continue;
        let area2 = 0;
        for (let i = 0; i < raw.length; i++) {
          const [ax, ay] = raw[i], [bx, by] = raw[(i + 1) % raw.length];
          area2 += ax * by - bx * ay;
        }
        const label = area2 > 0 ? "crack_outer" : "concrete_island";
        const corners = [];
        const n = raw.length;
        for (let i = 0; i < n; i++) {
          const p0 = raw[(i - 1 + n) % n], p1 = raw[i], p2 = raw[(i + 1) % n];
          if ((p1[0] - p0[0]) * (p2[1] - p1[1]) !== (p1[1] - p0[1]) * (p2[0] - p1[0])) corners.push(p1);
        }
        const simp = rdpSimplify(corners, eps);
        if (simp.length < 3) continue;
        shapes.push({ label, points: simp, group_id: null, shape_type: "polygon", flags: {} });
      }
    }
    return shapes;
  }

  function rasterizeLabelMeToMask(text, mask, W, H) {
    const obj = JSON.parse(text);
    const shapes = obj.shapes || [];
    const tmp = document.createElement("canvas");
    tmp.width = W; tmp.height = H;
    const ctx = tmp.getContext("2d");
    ctx.clearRect(0, 0, W, H);
    const drawPoly = (pts, color) => {
      if (!pts || pts.length < 3) return;
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.closePath();
      ctx.fillStyle = color;
      ctx.fill();
    };
    for (const s of shapes) if (s.label !== "concrete_island") drawPoly(s.points, "#ffffff");
    for (const s of shapes) if (s.label === "concrete_island") drawPoly(s.points, "#000000");
    const d = ctx.getImageData(0, 0, W, H).data;
    for (let i = 0; i < W * H; i++) mask[i] = d[i << 2] > 127 ? 1 : 0;
    return shapes.length;
  }

  function halfToFloat(h) {
    const s = (h & 0x8000) >> 15, e = (h & 0x7c00) >> 10, f = h & 0x03ff;
    if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
    return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
  }

  function parseNpyProbBuffer(buf, W, H) {
    const dv = new DataView(buf);
    const vMajor = dv.getUint8(6);
    const hdrLen = vMajor === 1 ? dv.getUint16(8, true) : dv.getUint32(8, true);
    const hdrOff = vMajor === 1 ? 10 : 12;
    const hdrStr = new TextDecoder("ascii").decode(new Uint8Array(buf, hdrOff, hdrLen));
    const dataOff = hdrOff + hdrLen;
    const out = new Uint8Array(W * H);
    if (hdrStr.includes("f2")) {
      const u16 = new Uint16Array(buf, dataOff, W * H);
      for (let i = 0; i < W * H; i++) out[i] = Math.max(0, Math.min(255, Math.round(halfToFloat(u16[i]) * 255)));
    } else if (hdrStr.includes("f4")) {
      const f32 = new Float32Array(buf, dataOff, W * H);
      for (let i = 0; i < W * H; i++) out[i] = Math.max(0, Math.min(255, Math.round(f32[i] * 255)));
    } else if (hdrStr.includes("u1")) {
      out.set(new Uint8Array(buf, dataOff, W * H));
    } else {
      throw new Error("不支持的 .npy dtype: " + hdrStr);
    }
    return out;
  }

  // ---- Native GIMP XCF (v001, RLE-Compressed 64x64 Tiled) 2-Layer Binary Exporter ----
  function rleEncodeChannel(src, count) {
    const out = [];
    let i = 0;
    while (i < count) {
      let run = 1;
      const v = src[i];
      while (i + run < count && src[i + run] === v && run < 32767) run++;
      if (run >= 3) {
        if (run <= 127) {
          out.push(run - 1, v);
        } else {
          out.push(127, (run >> 8) & 0xff, run & 0xff, v);
        }
        i += run;
      } else {
        const start = i;
        let lit = 0;
        while (i < count && lit < 32767) {
          let r2 = 1;
          const v2 = src[i];
          while (i + r2 < count && src[i + r2] === v2 && r2 < 3) r2++;
          if (r2 >= 3 && lit > 0) break;
          i++; lit++;
        }
        if (lit <= 127) {
          out.push(256 - lit);
        } else {
          out.push(128, (lit >> 8) & 0xff, lit & 0xff);
        }
        for (let k = start; k < start + lit; k++) out.push(src[k]);
      }
    }
    return new Uint8Array(out);
  }

  function encodeXcfTile(rgbaData, W, H, x0, y0, tw, th, bpp) {
    const n = tw * th;
    const chBuf = new Uint8Array(n);
    const parts = [];
    let total = 0;
    for (let c = 0; c < bpp; c++) {
      let p = 0;
      for (let y = 0; y < th; y++) {
        const rowOff = ((y0 + y) * W + x0) * 4 + c;
        for (let x = 0; x < tw; x++) chBuf[p++] = rgbaData[rowOff + x * 4];
      }
      const enc = rleEncodeChannel(chBuf, n);
      parts.push(enc);
      total += enc.length;
    }
    const merged = new Uint8Array(total);
    let off = 0;
    for (const p of parts) { merged.set(p, off); off += p.length; }
    return merged;
  }

  function buildXcfString(str) {
    const utf8 = new TextEncoder().encode(str);
    const buf = new Uint8Array(4 + utf8.length + 1);
    const dv = new DataView(buf.buffer);
    dv.setUint32(0, utf8.length + 1, false);
    buf.set(utf8, 4);
    buf[4 + utf8.length] = 0;
    return buf;
  }

  function buildXcfBinary(W, H, layersSpec) {
    const TILE = 64;
    const txCnt = Math.ceil(W / TILE);
    const tyCnt = Math.ceil(H / TILE);
    const nTiles = txCnt * tyCnt;

    const encLayers = layersSpec.map((ls, idx) => {
      const tiles = new Array(nTiles);
      for (let ty = 0; ty < tyCnt; ty++) {
        const y0 = ty * TILE;
        const th = Math.min(TILE, H - y0);
        for (let tx = 0; tx < txCnt; tx++) {
          const x0 = tx * TILE;
          const tw = Math.min(TILE, W - x0);
          tiles[ty * txCnt + tx] = encodeXcfTile(ls.rgba, W, H, x0, y0, tw, th, ls.bpp);
        }
      }
      const nameBytes = buildXcfString(ls.name);
      return { ...ls, tiles, nameBytes, tattoo: idx + 1 };
    });

    const chunks = [];
    let cursor = 0;
    const pushBytes = (u8) => { chunks.push(u8); cursor += u8.length; };
    const pushU32 = (v) => {
      const b = new Uint8Array(4);
      new DataView(b.buffer).setUint32(0, v >>> 0, false);
      pushBytes(b);
    };
    const pushProp = (type, payloadBytes) => {
      pushU32(type);
      pushU32(payloadBytes.length);
      if (payloadBytes.length) pushBytes(payloadBytes);
    };
    const u32Bytes = (v) => { const b = new Uint8Array(4); new DataView(b.buffer).setUint32(0, v >>> 0, false); return b; };
    const i32PairBytes = (a, b) => {
      const buf = new Uint8Array(8);
      const dv = new DataView(buf.buffer);
      dv.setInt32(0, a, false); dv.setInt32(4, b, false);
      return buf;
    };
    const f32PairBytes = (a, b) => {
      const buf = new Uint8Array(8);
      const dv = new DataView(buf.buffer);
      dv.setFloat32(0, a, false); dv.setFloat32(4, b, false);
      return buf;
    };

    pushBytes(new TextEncoder().encode("gimp xcf v001\0"));
    pushU32(W); pushU32(H); pushU32(0);
    pushProp(17, new Uint8Array([1]));
    pushProp(19, f32PairBytes(72.0, 72.0));
    pushProp(0, new Uint8Array(0));

    const layerPtrPatchPos = [];
    for (let i = 0; i < encLayers.length; i++) {
      layerPtrPatchPos.push(chunks.length);
      pushU32(0);
    }
    pushU32(0);
    pushU32(0);

    const layerOffsets = [];
    for (const L of encLayers) {
      layerOffsets.push(cursor);
      pushU32(W);
      pushU32(H);
      pushU32(L.bpp === 4 ? 1 : 0);
      pushBytes(L.nameBytes);
      if (L.active) pushProp(2, new Uint8Array(0));
      pushProp(6, u32Bytes(L.opacity));
      pushProp(8, u32Bytes(L.visible ? 1 : 0));
      pushProp(9, u32Bytes(0));
      pushProp(15, i32PairBytes(0, 0));
      pushProp(7, u32Bytes(0));
      pushProp(20, u32Bytes(L.tattoo));
      pushProp(0, new Uint8Array(0));

      const hierPtrIdx = chunks.length;
      pushU32(0);
      pushU32(0);

      const hierOff = cursor;
      new DataView(chunks[hierPtrIdx].buffer).setUint32(0, hierOff, false);
      pushU32(W); pushU32(H); pushU32(L.bpp);
      const lvlPtrIdx = chunks.length;
      pushU32(0);
      pushU32(0);

      const lvlOff = cursor;
      new DataView(chunks[lvlPtrIdx].buffer).setUint32(0, lvlOff, false);
      pushU32(W); pushU32(H);
      const tilePtrIdxs = new Array(nTiles);
      for (let t = 0; t < nTiles; t++) {
        tilePtrIdxs[t] = chunks.length;
        pushU32(0);
      }
      pushU32(0);

      for (let t = 0; t < nTiles; t++) {
        new DataView(chunks[tilePtrIdxs[t]].buffer).setUint32(0, cursor, false);
        pushBytes(L.tiles[t]);
      }
    }

    for (let i = 0; i < encLayers.length; i++) {
      new DataView(chunks[layerPtrPatchPos[i]].buffer).setUint32(0, layerOffsets[i], false);
    }

    const out = new Uint8Array(cursor);
    let pos = 0;
    for (const c of chunks) { out.set(c, pos); pos += c.length; }
    return out;
  }

  function buildTabXcfBytes({ imgCtx, mask, bgLabel, W, H, lineWidth = 1, drawOverlayToCanvas, origVisible = true, origOpacity = 100, annVisible = true, annOpacity = 100 }) {
    const origData = imgCtx.getImageData(0, 0, W, H).data;
    let annData = null;
    if (drawOverlayToCanvas) {
      const ovTmp = document.createElement("canvas");
      ovTmp.width = W; ovTmp.height = H;
      drawOverlayToCanvas(ovTmp);
      annData = ovTmp.getContext("2d").getImageData(0, 0, W, H).data;
    } else {
      annData = buildOverlayRgbaFromMask(mask, bgLabel, W, H, lineWidth, true, true);
    }
    return buildXcfBinary(W, H, [
      {
        name: "标注",
        rgba: annData,
        bpp: 4,
        visible: annVisible,
        opacity: Math.max(0, Math.min(255, Math.round(annOpacity * 2.55))),
        active: true
      },
      {
        name: "原图",
        rgba: origData,
        bpp: 3,
        visible: origVisible,
        opacity: Math.max(0, Math.min(255, Math.round(origOpacity * 2.55))),
        active: false
      }
    ]);
  }

  async function exportXcf({ imgCtx, mask, bgLabel, W, H, imgName, stem, lineWidth = 1, drawOverlayToCanvas, origVisible = true, origOpacity = 100, annVisible = true, annOpacity = 100 }) {
    const xcfBytes = buildTabXcfBytes({
      imgCtx, mask, bgLabel, W, H, lineWidth, drawOverlayToCanvas, origVisible, origOpacity, annVisible, annOpacity
    });
    const base = stem || deriveCleanStemFromFilename(imgName || "crack");
    const blob = new Blob([xcfBytes], { type: "image/x-xcf" });
    const saved = await saveBlobWithPickerOrDownload(blob, `${base}_annotated.xcf`, "GIMP 多图层工程文件 (.xcf)", ".xcf");
    return { saved, mb: (xcfBytes.length / (1024 * 1024)).toFixed(2) };
  }

  // ---- Delivery / Report Folder Exporter (XCF + Preview PNG + Mask + JSON + Raw + Overview Collage + Report MD) ----
  async function canvasToPngBytes(canvas) {
    const blob = await new Promise((res) => canvas.toBlob(res, "image/png"));
    return new Uint8Array(await blob.arrayBuffer());
  }

  function computeDocReportStats(mask, bgLabel, W, H) {
    const n = W * H;
    let crackPx = 0;
    let minX = W, minY = H, maxX = -1, maxY = -1;
    const redPx = new Uint8Array(n);
    const bluePx = new Uint8Array(n);
    for (let y = 0; y < H; y++) {
      const row = y * W;
      const hasUp = y > 0, hasDn = y + 1 < H;
      for (let x = 0; x < W; x++) {
        const i = row + x;
        if (mask[i] === 1) {
          crackPx++;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
          continue;
        }
        const hasL = x > 0, hasR = x + 1 < W;
        const touches =
          (hasL && mask[i - 1] === 1) || (hasR && mask[i + 1] === 1) ||
          (hasUp && mask[i - W] === 1) || (hasDn && mask[i + W] === 1) ||
          (hasUp && hasL && mask[i - W - 1] === 1) || (hasUp && hasR && mask[i - W + 1] === 1) ||
          (hasDn && hasL && mask[i + W - 1] === 1) || (hasDn && hasR && mask[i + W + 1] === 1);
        if (touches) {
          if (bgLabel[i] === 1) redPx[i] = 1;
          else bluePx[i] = 1;
        }
      }
    }
    const countCC = (arr) => {
      const vis = new Uint8Array(n);
      const q = new Int32Array(n);
      let cnt = 0;
      for (let i = 0; i < n; i++) {
        if (!arr[i] || vis[i]) continue;
        cnt++;
        let h = 0, t = 0;
        vis[i] = 1; q[t++] = i;
        while (h < t) {
          const cur = q[h++];
          const cx = cur % W, cy = (cur - cx) / W;
          for (let dy = -1; dy <= 1; dy++) {
            const ny = cy + dy; if (ny < 0 || ny >= H) continue;
            for (let dx = -1; dx <= 1; dx++) {
              if (!dx && !dy) continue;
              const nx = cx + dx; if (nx < 0 || nx >= W) continue;
              const ni = ny * W + nx;
              if (arr[ni] && !vis[ni]) { vis[ni] = 1; q[t++] = ni; }
            }
          }
        }
      }
      return cnt;
    };
    return {
      crackPx,
      crackPct: Number(((100 * crackPx) / Math.max(1, n)).toFixed(3)),
      nRed: countCC(redPx),
      nBlue: countCC(bluePx),
      bbox: maxX >= minX ? [minX, minY, maxX, maxY] : null
    };
  }

  function findDensestCrackCenter(mask, W, H, win = 260) {
    const step = Math.max(16, Math.floor(win / 8));
    let bestCnt = -1, bestX = Math.floor(W / 2), bestY = Math.floor(H / 2);
    const half = Math.floor(win / 2);
    for (let cy = half; cy < H - half; cy += step) {
      for (let cx = half; cx < W - half; cx += step) {
        let cnt = 0;
        for (let y = cy - half; y < cy + half; y += 4) {
          const row = y * W;
          for (let x = cx - half; x < cx + half; x += 4) {
            if (mask[row + x] === 1) cnt++;
          }
        }
        if (cnt > bestCnt) { bestCnt = cnt; bestX = cx; bestY = cy; }
      }
    }
    return [bestX, bestY];
  }

  async function buildReportOverviewPngBytes(docItems, lineWidth = 1) {
    const count = docItems.length;
    const cardW = 540;
    const topImgH = 405;
    const zoomImgH = 260;
    const hdrH = 38;
    const subHdrH = 24;
    const pad = 10;
    const cols = Math.min(count, 5);
    const rows = Math.ceil(count / cols);
    const blockH = hdrH + topImgH + subHdrH + zoomImgH + pad;
    const totalW = cols * cardW + (cols + 1) * pad;
    const totalH = 48 + rows * blockH + pad;

    const canvas = document.createElement("canvas");
    canvas.width = totalW;
    canvas.height = totalH;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#1c1f26";
    ctx.fillRect(0, 0, totalW, totalH);

    // Title Banner
    ctx.fillStyle = "#262b36";
    ctx.fillRect(0, 0, totalW, 44);
    ctx.fillStyle = "#f1f5f9";
    ctx.font = "bold 18px 'Microsoft YaHei', 'Segoe UI', sans-serif";
    ctx.fillText(`混凝土裂纹像素级精修汇报总览 (${count} 个项目 · 1px #FF0000/#0000FF)`, 14, 28);

    for (let idx = 0; idx < count; idx++) {
      const it = docItems[idx];
      const col = idx % cols;
      const row = Math.floor(idx / cols);
      const ox = pad + col * (cardW + pad);
      const oy = 48 + row * blockH;

      // Build temporary composite (raw + 1px overlay) for clean rendering
      const comp = document.createElement("canvas");
      comp.width = it.W;
      comp.height = it.H;
      const cctx = comp.getContext("2d");
      cctx.drawImage(it.sourceCanvas, 0, 0);
      const ovRgba = buildOverlayRgbaFromMask(it.mask, it.bgLabel, it.W, it.H, Math.max(lineWidth, it.W >= 2500 ? 2 : 1), true, true);
      const ovC = document.createElement("canvas");
      ovC.width = it.W; ovC.height = it.H;
      ovC.getContext("2d").putImageData(new ImageData(ovRgba, it.W, it.H), 0, 0);
      cctx.drawImage(ovC, 0, 0);

      // Card Header
      ctx.fillStyle = "#2b313d";
      ctx.fillRect(ox, oy, cardW, hdrH);
      ctx.fillStyle = "#93c5fd";
      ctx.font = "bold 14px Consolas, 'Microsoft YaHei', sans-serif";
      ctx.fillText(`#${idx + 1} ${it.stem}  (${it.W}×${it.H})`, ox + 8, oy + 16);
      ctx.fillStyle = "#cbd5e1";
      ctx.font = "12px Consolas, 'Microsoft YaHei', sans-serif";
      ctx.fillText(`裂纹: ${it.stats.crackPx.toLocaleString()} px (${it.stats.crackPct}%) | 红环: ${it.stats.nRed} | 蓝岛: ${it.stats.nBlue}`, ox + 8, oy + 32);

      // Top Full Preview
      ctx.fillStyle = "#111";
      ctx.fillRect(ox, oy + hdrH, cardW, topImgH);
      ctx.drawImage(comp, 0, 0, it.W, it.H, ox, oy + hdrH, cardW, topImgH);

      // Bottom Densest Crack 1px Zoom Closeup
      const cropW = Math.min(it.W, Math.round(cardW * 0.55));
      const cropH = Math.min(it.H, Math.round(zoomImgH * 0.55));
      const [cx, cy] = findDensestCrackCenter(it.mask, it.W, it.H, Math.min(cropW, cropH));
      const sx = Math.max(0, Math.min(it.W - cropW, cx - Math.floor(cropW / 2)));
      const sy = Math.max(0, Math.min(it.H - cropH, cy - Math.floor(cropH / 2)));

      // Draw exact 1px overlay for zoom closeup
      const comp1 = document.createElement("canvas");
      comp1.width = cropW; comp1.height = cropH;
      const c1 = comp1.getContext("2d");
      c1.drawImage(it.sourceCanvas, sx, sy, cropW, cropH, 0, 0, cropW, cropH);
      const ov1 = buildOverlayRgbaFromMask(it.mask, it.bgLabel, it.W, it.H, 1, true, true);
      const ov1C = document.createElement("canvas");
      ov1C.width = it.W; ov1C.height = it.H;
      ov1C.getContext("2d").putImageData(new ImageData(ov1, it.W, it.H), 0, 0);
      c1.drawImage(ov1C, sx, sy, cropW, cropH, 0, 0, cropW, cropH);

      ctx.fillStyle = "#232832";
      ctx.fillRect(ox, oy + hdrH + topImgH, cardW, subHdrH);
      ctx.fillStyle = "#fcd34d";
      ctx.font = "12px Consolas, 'Microsoft YaHei', sans-serif";
      ctx.fillText(`局部 1px 细节放大 Crop=(${sx},${sy}) ${cropW}×${cropH}`, ox + 8, oy + hdrH + topImgH + 16);

      ctx.save();
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(comp1, 0, 0, cropW, cropH, ox, oy + hdrH + topImgH + subHdrH, cardW, zoomImgH);
      ctx.restore();

      // Highlight zoom box on top preview
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(
        ox + (sx / it.W) * cardW,
        oy + hdrH + (sy / it.H) * topImgH,
        (cropW / it.W) * cardW,
        (cropH / it.H) * topImgH
      );
    }

    return canvasToPngBytes(canvas);
  }

  // Zero-dependency standard PKZIP (Store method 0) fallback when DirectoryPicker is unavailable
  function buildZipArchive(fileEntries) {
    const enc = new TextEncoder();
    const localParts = [];
    const centralParts = [];
    let offset = 0;

    for (const fe of fileEntries) {
      const nameBytes = enc.encode(fe.relPath.replace(/\\/g, "/"));
      const data = fe.bytes instanceof Uint8Array ? fe.bytes : new Uint8Array(fe.bytes);
      const crc = crc32(data);

      const lh = new Uint8Array(30 + nameBytes.length);
      const ldv = new DataView(lh.buffer);
      ldv.setUint32(0, 0x04034b50, true);
      ldv.setUint16(4, 20, true);
      ldv.setUint16(6, 0x0800, true); // UTF-8 flag
      ldv.setUint16(8, 0, true);      // Store (no recompression needed for PNG/RLE-XCF)
      ldv.setUint16(10, 0, true);
      ldv.setUint16(12, 0x597b, true);
      ldv.setUint32(14, crc, true);
      ldv.setUint32(18, data.length, true);
      ldv.setUint32(22, data.length, true);
      ldv.setUint16(26, nameBytes.length, true);
      ldv.setUint16(28, 0, true);
      lh.set(nameBytes, 30);

      localParts.push(lh, data);

      const ch = new Uint8Array(46 + nameBytes.length);
      const cdv = new DataView(ch.buffer);
      cdv.setUint32(0, 0x02014b50, true);
      cdv.setUint16(4, 20, true);
      cdv.setUint16(6, 20, true);
      cdv.setUint16(8, 0x0800, true);
      cdv.setUint16(10, 0, true);
      cdv.setUint16(12, 0, true);
      cdv.setUint16(14, 0x597b, true);
      cdv.setUint32(16, crc, true);
      cdv.setUint32(20, data.length, true);
      cdv.setUint32(24, data.length, true);
      cdv.setUint16(28, nameBytes.length, true);
      cdv.setUint16(30, 0, true);
      cdv.setUint16(32, 0, true);
      cdv.setUint16(34, 0, true);
      cdv.setUint16(36, 0, true);
      cdv.setUint32(38, 0, true);
      cdv.setUint32(42, offset, true);
      ch.set(nameBytes, 46);
      centralParts.push(ch);

      offset += lh.length + data.length;
    }

    let cdSize = 0;
    for (const c of centralParts) cdSize += c.length;

    const eocd = new Uint8Array(22);
    const edv = new DataView(eocd.buffer);
    edv.setUint32(0, 0x06054b50, true);
    edv.setUint16(4, 0, true);
    edv.setUint16(6, 0, true);
    edv.setUint16(8, fileEntries.length, true);
    edv.setUint16(10, fileEntries.length, true);
    edv.setUint32(12, cdSize, true);
    edv.setUint32(16, offset, true);
    edv.setUint16(20, 0, true);

    const out = new Uint8Array(offset + cdSize + 22);
    let pos = 0;
    for (const p of localParts) { out.set(p, pos); pos += p.length; }
    for (const c of centralParts) { out.set(c, pos); pos += c.length; }
    out.set(eocd, pos);
    return out;
  }

  async function saveStructuredFolderOrZip(folderName, entries, onProgress) {
    if (!entries.length) return { savedCount: 0, mode: "none", folderName };

    if (typeof window !== "undefined" && typeof window.showDirectoryPicker === "function") {
      try {
        const parentDir = await window.showDirectoryPicker({ mode: "readwrite" });
        const rootDir = await parentDir.getDirectoryHandle(folderName, { create: true });
        const dirCache = new Map();
        dirCache.set("", rootDir);

        async function getSubDir(parts) {
          let curPath = "";
          let curHandle = rootDir;
          for (const seg of parts) {
            curPath = curPath ? `${curPath}/${seg}` : seg;
            if (dirCache.has(curPath)) {
              curHandle = dirCache.get(curPath);
            } else {
              curHandle = await curHandle.getDirectoryHandle(seg, { create: true });
              dirCache.set(curPath, curHandle);
            }
          }
          return curHandle;
        }

        let savedCount = 0;
        for (let i = 0; i < entries.length; i++) {
          const item = entries[i];
          if (onProgress) onProgress(i + 1, entries.length, item.relPath);
          const bytes = await item.buildBytes();
          const segs = item.relPath.replace(/\\/g, "/").split("/").filter(Boolean);
          const fileName = segs.pop();
          const targetDir = await getSubDir(segs);
          const fh = await targetDir.getFileHandle(fileName, { create: true });
          const writable = await fh.createWritable();
          await writable.write(bytes);
          await writable.close();
          savedCount++;
        }
        return { savedCount, mode: "directory", folderName };
      } catch (err) {
        if (err && err.name === "AbortError") return { savedCount: 0, mode: "cancelled", folderName };
        console.warn("DirectoryPicker unavailable for report bundle, falling back to ZIP:", err);
      }
    }

    // Fallback: pack entire structured delivery folder into one ZIP download
    const materialized = [];
    for (let i = 0; i < entries.length; i++) {
      const item = entries[i];
      if (onProgress) onProgress(i + 1, entries.length, item.relPath);
      const bytes = await item.buildBytes();
      materialized.push({ relPath: `${folderName}/${item.relPath}`, bytes });
    }
    const zipBytes = buildZipArchive(materialized);
    const blob = new Blob([zipBytes], { type: "application/zip" });
    triggerDownload(blob, `${folderName}.zip`);
    return { savedCount: materialized.length, mode: "zip", folderName: `${folderName}.zip` };
  }

  window.CrackIO = {
    crc32,
    insertPngChunk,
    extractPngChunk,
    buildMaskCanvas,
    buildOverlayRgbaFromMask,
    canvasToPngBytes,
    computeDocReportStats,
    buildReportOverviewPngBytes,
    buildZipArchive,
    saveStructuredFolderOrZip,
    saveBlobWithPickerOrDownload,
    saveNamedBatchFiles,
    buildProjectPngBytes,
    exportProjectPng,
    buildTabXcfBytes,
    exportXcf,
    buildXcfBinary,
    restoreCrPjPayload,
    deriveCleanStemFromFilename,
    classifyStudioFile,
    groupProjectFiles,
    reconstructFromRedBlueVis,
    extractLabelMeShapes,
    rasterizeLabelMeToMask,
    parseNpyProbBuffer
  };
})();
