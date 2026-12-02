"""
Agent Crack Studio CLI — Precision VLM-Driven 1px Crack Annotation & Refinement Engine
======================================================================================

Provides fast (`<1s` per call even on `4032x3024` 4K images) local NumPy/SciPy/OpenCV
inspection and edge-snapping editing primitives with 4-margin `(x, y)` pixel coordinate
rulers and full undo/lossless `crPj` `.project.png` export compatibility.

Subcommands:
  - status        : Session metadata, pixel counts, ring topology, and edit history
  - overview      : Gridded full-image overview + auto-detected rulered diagnostic ROI cards
  - inspect       : Rulered `Raw | 1px #FF0000/#0000FF Overlay | Prob` crop + local metrics
  - wake-hairline : Corridor-guided faint 1px/thin crack branch waking (`prob` + dark valley + geodesic)
  - snap-rim      : Localized `WhiteRimSeamSnapper` s-t Graph-Cut inside target bounding box
  - carve-island  : Dark-moat-bounded surface stone island carving -> closed `#0000FF` ring
  - bridge-gap    : Minimum-cost dark + neural-prob 16-connected geodesic crack bridge
  - delete-blob   : Connected-component false-positive blob removal around target point
  - erase-stroke  : Radius brush erasure along polyline waypoints
  - paint-poly    : Exact polygon (`fill` / `cut`) or polyline (`stroke`) surgery
  - undo          : Lossless multi-step tile/bbox undo restoration
  - export        : Lossless RFC-2083 `crPj` `.project.png` + `_mask.png` + `_vis_1px.png` + `edit_log.json`
"""

import argparse
import json
import math
import os
import struct
import sys
import time
import zlib
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# =============================================================================
# 1. Core Coordinate Parsing, I/O, and HKUST V7 1px Ring Helpers
# =============================================================================

def _ParsePoint(ptStr: str) -> Tuple[int, int]:
    parts = [p.strip() for p in ptStr.replace(" ", "").split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"Expected 'x,y' point, got: {ptStr!r}")
    return int(round(float(parts[0]))), int(round(float(parts[1])))


def _ParsePointList(ptsStr: str) -> List[Tuple[int, int]]:
    items = [s.strip() for s in ptsStr.replace("|", ";").split(";") if s.strip()]
    if not items:
        raise ValueError(f"Expected 'x1,y1;x2,y2;...', got: {ptsStr!r}")
    return [_ParsePoint(it) for it in items]


def _ParseBox(boxStr: str, wImg: int, hImg: int, minSize: int = 8) -> Tuple[int, int, int, int]:
    parts = [p.strip() for p in boxStr.replace(" ", "").split(",") if p.strip()]
    if len(parts) != 4:
        raise ValueError(f"Expected 'x1,y1,x2,y2' box, got: {boxStr!r}")
    x1, y1, x2, y2 = [int(round(float(v))) for v in parts]
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    x1 = max(0, min(wImg - minSize, x1))
    y1 = max(0, min(hImg - minSize, y1))
    x2 = max(x1 + minSize, min(wImg, x2))
    y2 = max(y1 + minSize, min(hImg, y2))
    return x1, y1, x2, y2


def _ComputeGlobalRings(maskU8: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Fast BBDT connected-components computation of exact `#FF0000` and `#0000FF` 1px rings."""
    fgMask = maskU8 > 127
    nonFg = (~fgMask).astype(np.uint8)
    _, compLab = cv2.connectedComponents(nonFg, connectivity=4)
    borderLabs = (
        set(np.unique(compLab[0, :]).tolist())
        | set(np.unique(compLab[-1, :]).tolist())
        | set(np.unique(compLab[:, 0]).tolist())
        | set(np.unique(compLab[:, -1]).tolist())
    )
    borderLabs.discard(0)
    lutExt = np.zeros(int(compLab.max()) + 1, dtype=bool)
    if borderLabs:
        lutExt[list(borderLabs)] = True
    extBg = lutExt[compLab]

    k3 = np.ones((3, 3), dtype=np.uint8)
    ring = (cv2.dilate(fgMask.astype(np.uint8), k3, iterations=1) > 0) & (~fgMask)
    borderCap = np.zeros_like(fgMask)
    borderCap[0, :] = fgMask[0, :]
    borderCap[-1, :] = fgMask[-1, :]
    borderCap[:, 0] = fgMask[:, 0]
    borderCap[:, -1] = fgMask[:, -1]

    redRing = (ring & extBg) | borderCap
    blueRing = ring & (~extBg)
    numRed = int(cv2.connectedComponents(redRing.astype(np.uint8), connectivity=8)[0]) - 1
    numBlue = int(cv2.connectedComponents(blueRing.astype(np.uint8), connectivity=8)[0]) - 1
    return redRing, blueRing, numRed, numBlue


def _ComposeVisCrop(
    rawCrop: np.ndarray,
    redCrop: np.ndarray,
    blueCrop: np.ndarray,
) -> np.ndarray:
    vis = rawCrop.copy()
    vis[redCrop] = (255, 0, 0)
    vis[blueCrop] = (0, 0, 255)
    return vis


def _ColorizeProbCrop(rawCrop: np.ndarray, probCrop: np.ndarray) -> np.ndarray:
    """Blends dim concrete texture with multi-band probability heatmap (`Cyan->Gold->Hot`)."""
    p = np.clip(probCrop.astype(np.float32), 0.0, 1.0)
    base = rawCrop.astype(np.float32) * 0.32

    heat = np.zeros_like(base)
    # Faint band [0.02..0.18] -> Bright Cyan/Sky (highlights unwoken faint hairlines!)
    mFaint = (p >= 0.02) & (p < 0.18)
    u1 = np.clip((p - 0.02) / 0.16, 0.0, 1.0)
    heat[:, :, 0] = np.where(mFaint, 20.0 + 40.0 * u1, heat[:, :, 0])
    heat[:, :, 1] = np.where(mFaint, 140.0 + 105.0 * u1, heat[:, :, 1])
    heat[:, :, 2] = np.where(mFaint, 210.0 + 45.0 * u1, heat[:, :, 2])

    # Mid band [0.18..0.55] -> Gold / Orange
    mMid = (p >= 0.18) & (p < 0.55)
    u2 = np.clip((p - 0.18) / 0.37, 0.0, 1.0)
    heat[:, :, 0] = np.where(mMid, 235.0 + 20.0 * u2, heat[:, :, 0])
    heat[:, :, 1] = np.where(mMid, 215.0 - 75.0 * u2, heat[:, :, 1])
    heat[:, :, 2] = np.where(mMid, 50.0 * (1.0 - u2), heat[:, :, 2])

    # Core band [>=0.55] -> Hot Red / Magenta-White
    mCore = p >= 0.55
    u3 = np.clip((p - 0.55) / 0.45, 0.0, 1.0)
    heat[:, :, 0] = np.where(mCore, 255.0, heat[:, :, 0])
    heat[:, :, 1] = np.where(mCore, 45.0 + 175.0 * u3, heat[:, :, 1])
    heat[:, :, 2] = np.where(mCore, 110.0 + 135.0 * u3, heat[:, :, 2])

    alpha = np.where(p < 0.02, 0.0, np.clip(0.58 + 0.36 * p, 0.58, 0.94))[..., None]
    out = base * (1.0 - alpha) + heat * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


# =============================================================================
# 2. Precision 4-Margin Pixel Coordinate Ruler Renderer (VLM ±1px Readability)
# =============================================================================

def _ChooseTickSteps(spanPx: int) -> Tuple[int, int, int]:
    if spanPx <= 96:
        return 2, 10, 20
    if spanPx <= 180:
        return 5, 10, 20
    if spanPx <= 360:
        return 10, 25, 50
    if spanPx <= 800:
        return 20, 50, 100
    return 50, 128, 256


def _RenderRuleredTile(
    cropRgb: np.ndarray,
    x0: int,
    y0: int,
    zoomFactor: int,
    titleText: str,
    drawGridLines: bool = True,
) -> np.ndarray:
    """
    Scales `cropRgb` by exact integer `zoomFactor` (`INTER_NEAREST`) and surrounds all 4
    margins (`Top`, `Bottom`, `Left`, `Right`) with calibrated global `(x, y)` pixel rulers.
    """
    hCrop, wCrop = cropRgb.shape[:2]
    z = max(1, int(zoomFactor))
    zw, zh = wCrop * z, hCrop * z
    zoomed = cv2.resize(cropRgb, (zw, zh), interpolation=cv2.INTER_NEAREST) if z > 1 else cropRgb.copy()

    minorStep, midStep, majorStep = _ChooseTickSteps(max(wCrop, hCrop))

    # Subtle major-grid hairlines inside image so VLM tracks coordinates across interior
    if drawGridLines:
        firstGx = ((x0 + majorStep - 1) // majorStep) * majorStep
        for gx in range(firstGx, x0 + wCrop, majorStep):
            px = int((gx - x0) * z + z // 2)
            if 0 <= px < zw:
                zoomed[:, px] = (zoomed[:, px].astype(np.int32) * 4 + np.array([90, 210, 240])) // 5
        firstGy = ((y0 + majorStep - 1) // majorStep) * majorStep
        for gy in range(firstGy, y0 + hCrop, majorStep):
            py = int((gy - y0) * z + z // 2)
            if 0 <= py < zh:
                zoomed[py, :] = (zoomed[py, :].astype(np.int32) * 4 + np.array([90, 210, 240])) // 5

    topH, botH, leftW, rightW = 46, 26, 46, 46
    canvasH = topH + zh + botH
    canvasW = leftW + zw + rightW
    canvas = np.full((canvasH, canvasW, 3), (20, 23, 30), dtype=np.uint8)

    # Title banner at top [0..20]
    cv2.rectangle(canvas, (0, 0), (canvasW - 1, 20), (13, 15, 21), -1)
    cv2.putText(canvas, titleText, (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (250, 232, 110), 1, cv2.LINE_AA)

    # Place zoomed image + 1px crisp frame
    ix0, iy0 = leftW, topH
    canvas[iy0:iy0 + zh, ix0:ix0 + zw] = zoomed
    cv2.rectangle(canvas, (ix0 - 1, iy0 - 1), (ix0 + zw, iy0 + zh), (110, 125, 150), 1)

    # Top & Bottom X-Rulers
    startGx = ((x0 + minorStep - 1) // minorStep) * minorStep
    for gx in range(startGx, x0 + wCrop, minorStep):
        sx = ix0 + int((gx - x0) * z + z // 2)
        if sx < ix0 or sx >= ix0 + zw:
            continue
        isMaj = (gx % majorStep) == 0
        isMid = (gx % midStep) == 0
        tLen = 8 if isMaj else (5 if isMid else 3)
        col = (240, 248, 255) if isMaj else ((160, 175, 198) if isMid else (95, 108, 128))
        cv2.line(canvas, (sx, iy0 - 1), (sx, iy0 - 1 - tLen), col, 1)
        cv2.line(canvas, (sx, iy0 + zh), (sx, iy0 + zh + tLen), col, 1)
        if isMaj:
            lbl = str(gx)
            offX = max(2, min(canvasW - 28, sx - len(lbl) * 3 - 1))
            cv2.putText(canvas, lbl, (offX, iy0 - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (235, 245, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, lbl, (offX, iy0 + zh + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (235, 245, 255), 1, cv2.LINE_AA)

    # Left & Right Y-Rulers
    startGy = ((y0 + minorStep - 1) // minorStep) * minorStep
    for gy in range(startGy, y0 + hCrop, minorStep):
        sy = iy0 + int((gy - y0) * z + z // 2)
        if sy < iy0 or sy >= iy0 + zh:
            continue
        isMaj = (gy % majorStep) == 0
        isMid = (gy % midStep) == 0
        tLen = 8 if isMaj else (5 if isMid else 3)
        col = (240, 248, 255) if isMaj else ((160, 175, 198) if isMid else (95, 108, 128))
        cv2.line(canvas, (ix0 - 1, sy), (ix0 - 1 - tLen, sy), col, 1)
        cv2.line(canvas, (ix0 + zw, sy), (ix0 + zw + tLen, sy), col, 1)
        if isMaj:
            lbl = str(gy)
            cv2.putText(canvas, lbl, (max(2, ix0 - 11 - len(lbl) * 6), sy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (235, 245, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, lbl, (ix0 + zw + 10, sy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (235, 245, 255), 1, cv2.LINE_AA)

    return canvas


def _RenderTriptychCard(
    panelA: Tuple[np.ndarray, str, bool],
    panelB: Tuple[np.ndarray, str, bool],
    panelC: Tuple[np.ndarray, str, bool],
    x0: int,
    y0: int,
    zoomFactor: int,
    bannerTitle: str,
    outPath: str,
) -> str:
    """Renders 3 side-by-side rulered panels with a shared header banner."""
    hCrop, wCrop = panelA[0].shape[:2]
    effZoom = int(zoomFactor)
    while effZoom > 1 and max(wCrop, hCrop) * effZoom > 960:
        effZoom //= 2
    effZoom = max(1, effZoom)

    tA = _RenderRuleredTile(panelA[0], x0, y0, effZoom, panelA[1], drawGridLines=panelA[2])
    tB = _RenderRuleredTile(panelB[0], x0, y0, effZoom, panelB[1], drawGridLines=panelB[2])
    tC = _RenderRuleredTile(panelC[0], x0, y0, effZoom, panelC[1], drawGridLines=panelC[2])
    sep = np.full((tA.shape[0], 4, 3), (255, 205, 0), dtype=np.uint8)
    body = np.hstack([tA, sep, tB, sep, tC])

    hdr = np.full((34, body.shape[1], 3), (24, 28, 38), dtype=np.uint8)
    cv2.putText(hdr, bannerTitle, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 248, 255), 1, cv2.LINE_AA)
    fullCard = np.vstack([hdr, body])
    os.makedirs(os.path.dirname(os.path.abspath(outPath)), exist_ok=True)
    cv2.imwrite(outPath, cv2.cvtColor(fullCard, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 2])
    return os.path.abspath(outPath)


# =============================================================================
# 3. Lossless RFC-2083 `crPj` Project PNG Encoder (Identical to crack_editor_io.js)
# =============================================================================

def _PngChunkBytes(chunkType: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(chunkType + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + chunkType + payload + struct.pack(">I", crc)


def _InsertPngChunkBeforeIend(pngBytes: bytes, chunkType: bytes, payload: bytes) -> bytes:
    if len(pngBytes) < 20 or pngBytes[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Invalid PNG byte stream")
    pos = 8
    iendPos = -1
    while pos + 12 <= len(pngBytes):
        cLen = struct.unpack(">I", pngBytes[pos:pos + 4])[0]
        cType = pngBytes[pos + 4:pos + 8]
        if cType == b"IEND":
            iendPos = pos
            break
        pos += 12 + cLen
    if iendPos < 0:
        raise ValueError("Missing IEND chunk in PNG")
    customChunk = _PngChunkBytes(chunkType, payload)
    return pngBytes[:iendPos] + customChunk + pngBytes[iendPos:]


def BuildLosslessCrPjPng(rawRgb: np.ndarray, maskU8: np.ndarray) -> Tuple[bytes, np.ndarray]:
    """
    Encodes a 100% `crack_editor_io.js`-compatible lossless `.project.png`:
      - Visual image: `rawRgb` overlaid with `#FF0000` outer and `#0000FF` island 1px rings
      - `crPj` chunk: `CRPJ\\x01\\x01` + `<uint32 maskLen>` + `<uint32 patchLen>` + `maskPng` + `zlib(patchRaw)`
    """
    hImg, wImg = maskU8.shape[:2]
    redRing, blueRing, _, _ = _ComputeGlobalRings(maskU8)
    visRgb = _ComposeVisCrop(rawRgb, redRing, blueRing)

    okVis, visBuf = cv2.imencode(".png", cv2.cvtColor(visRgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 3])
    cleanMaskU8 = ((maskU8 > 127).astype(np.uint8) * 255)
    okMsk, mskBuf = cv2.imencode(".png", cleanMaskU8, [cv2.IMWRITE_PNG_COMPRESSION, 4])
    if not (okVis and okMsk):
        raise RuntimeError("PNG encoding failed during crPj export")
    visPngBytes = visBuf.tobytes()
    maskPngBytes = mskBuf.tobytes()

    touchedFlat = np.flatnonzero((redRing | blueRing).ravel()).astype(np.uint32)
    count = int(len(touchedFlat))
    rawFlat = rawRgb.reshape(-1, 3)[touchedFlat]  # (count, 3) uint8

    patchRec = np.empty(count, dtype=[("idx", "<u4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    patchRec["idx"] = touchedFlat
    patchRec["r"] = rawFlat[:, 0]
    patchRec["g"] = rawFlat[:, 1]
    patchRec["b"] = rawFlat[:, 2]
    patchRaw = struct.pack("<I", count) + patchRec.tobytes()
    patchDeflated = zlib.compress(patchRaw, level=6)

    header = b"CRPJ\x01\x01" + struct.pack("<II", len(maskPngBytes), len(patchDeflated))
    payload = header + maskPngBytes + patchDeflated
    outPngBytes = _InsertPngChunkBeforeIend(visPngBytes, b"crPj", payload)
    return outPngBytes, visRgb


# =============================================================================
# 4. Session Manager & Smart Edge-Snapping Studio Operations
# =============================================================================

class CrackStudioSession:
    """Manages state, fast cached luma/bg arrays, undo stack, and smart edit tools."""

    def __init__(self, sessionDir: str):
        self.SessionDir = os.path.abspath(sessionDir)
        if not os.path.isdir(self.SessionDir):
            raise FileNotFoundError(f"Session directory not found: {self.SessionDir}")

        self.RawPath = os.path.join(self.SessionDir, "raw.png")
        self.MaskPath = os.path.join(self.SessionDir, "mask.png")
        self.InitMaskPath = os.path.join(self.SessionDir, "init_mask.png")
        self.ProbPath = os.path.join(self.SessionDir, "prob.npy")
        self.LogPath = os.path.join(self.SessionDir, "edit_log.json")
        self.UndoDir = os.path.join(self.SessionDir, "undo_stack")
        self.RenderDir = os.path.join(self.SessionDir, "renders")
        self._CacheDir = os.path.join(self.SessionDir, ".cache")

        os.makedirs(self.UndoDir, exist_ok=True)
        os.makedirs(self.RenderDir, exist_ok=True)
        os.makedirs(self._CacheDir, exist_ok=True)

        if not os.path.exists(self.RawPath) or not os.path.exists(self.MaskPath):
            raise FileNotFoundError(f"Session requires raw.png and mask.png in {self.SessionDir}")
        if not os.path.exists(self.InitMaskPath):
            msk0 = cv2.imread(self.MaskPath, cv2.IMREAD_GRAYSCALE)
            cv2.imwrite(self.InitMaskPath, msk0, [cv2.IMWRITE_PNG_COMPRESSION, 1])

        self._rawRgb: Optional[np.ndarray] = None
        self._luma: Optional[np.ndarray] = None
        self._localBg: Optional[np.ndarray] = None
        self._prob: Optional[np.ndarray] = None
        self.MaskU8 = ((cv2.imread(self.MaskPath, cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8) * 255)
        self.Height, self.Width = self.MaskU8.shape[:2]

    @property
    def RawRgb(self) -> np.ndarray:
        if self._rawRgb is None:
            bgr = cv2.imread(self.RawPath, cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Failed to read {self.RawPath}")
            self._rawRgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return self._rawRgb

    @property
    def Luma(self) -> np.ndarray:
        if self._luma is None:
            lumaCache = os.path.join(self._CacheDir, "luma_u8.npy")
            if os.path.exists(lumaCache):
                self._luma = np.load(lumaCache)
            else:
                self._luma = cv2.cvtColor(self.RawRgb, cv2.COLOR_RGB2GRAY)
                np.save(lumaCache, self._luma)
        return self._luma

    @property
    def LocalBg(self) -> np.ndarray:
        if self._localBg is None:
            bgCache = os.path.join(self._CacheDir, "local_bg_f32.npy")
            if os.path.exists(bgCache):
                self._localBg = np.load(bgCache)
            else:
                self._localBg = cv2.boxFilter(self.Luma.astype(np.float32), cv2.CV_32F, (25, 25), borderType=cv2.BORDER_REFLECT)
                np.save(bgCache, self._localBg)
        return self._localBg

    @property
    def Prob(self) -> np.ndarray:
        if self._prob is None:
            if os.path.exists(self.ProbPath):
                arr = np.load(self.ProbPath)
                if arr.dtype == np.uint8:
                    self._prob = arr.astype(np.float32) / 255.0
                else:
                    self._prob = arr.astype(np.float32)
            else:
                # Fallback dark-contrast pseudo-probability if prob.npy absent
                diff = np.clip((self.LocalBg - self.Luma.astype(np.float32)) / 45.0, 0.0, 1.0)
                self._prob = diff.astype(np.float32)
        return self._prob

    def ReadEditLog(self) -> List[Dict]:
        if os.path.exists(self.LogPath):
            with open(self.LogPath, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    def _CommitEdit(
        self,
        cmdName: str,
        cmdArgs: Dict,
        beforeMaskU8: np.ndarray,
        afterMaskU8: np.ndarray,
        viewBox: Tuple[int, int, int, int],
    ) -> Dict:
        """Saves compact bbox undo patch, updates `mask.png`, logs edit, and renders 4x Before|Raw|After PNG."""
        diff = beforeMaskU8 != afterMaskU8
        if diff.any():
            dy, dx = np.where(diff)
            ux0, uy0 = int(dx.min()), int(dy.min())
            ux1, uy1 = int(dx.max()) + 1, int(dy.max()) + 1
        else:
            ux0, uy0, ux1, uy1 = viewBox

        editLog = self.ReadEditLog()
        stepId = len(editLog) + 1
        undoFiles = sorted([fn for fn in os.listdir(self.UndoDir) if fn.endswith(".npz")])
        undoIdx = len(undoFiles) + 1
        undoPath = os.path.join(self.UndoDir, f"undo_{undoIdx:04d}_{cmdName}.npz")
        np.savez_compressed(
            undoPath,
            bbox=np.array([ux0, uy0, ux1, uy1], dtype=np.int32),
            beforePatch=beforeMaskU8[uy0:uy1, ux0:ux1],
            cmd=cmdName,
        )

        self.MaskU8 = ((afterMaskU8 > 127).astype(np.uint8) * 255)
        cv2.imwrite(self.MaskPath, self.MaskU8, [cv2.IMWRITE_PNG_COMPRESSION, 1])

        # Compute exact before/after rings (on padded ROI if 4K to keep <0.45s, plus global topology!)
        vx0, vy0, vx1, vy1 = viewBox
        redAfter, blueAfter, numRedAfter, numBlueAfter = _ComputeGlobalRings(self.MaskU8)

        # Local padded rings for `beforeMaskU8` so we only run 1 global connectedComponents on 4K!
        pad = 220
        px0, py0 = max(0, vx0 - pad), max(0, vy0 - pad)
        px1, py1 = min(self.Width, vx1 + pad), min(self.Height, vy1 + pad)
        subBefore = beforeMaskU8[py0:py1, px0:px1]
        redSubB, blueSubB, _, _ = _ComputeGlobalRings(subBefore)
        redBefCrop = redSubB[vy0 - py0:vy1 - py0, vx0 - px0:vx1 - px0]
        blueBefCrop = blueSubB[vy0 - py0:vy1 - py0, vx0 - px0:vx1 - px0]

        rawCrop = self.RawRgb[vy0:vy1, vx0:vx1]
        visBefCrop = _ComposeVisCrop(rawCrop, redBefCrop, blueBefCrop)
        visAftCrop = _ComposeVisCrop(rawCrop, redAfter[vy0:vy1, vx0:vx1], blueAfter[vy0:vy1, vx0:vx1])

        addedPx = int(((self.MaskU8 > 127) & (beforeMaskU8 <= 127)).sum())
        removedPx = int(((self.MaskU8 <= 127) & (beforeMaskU8 > 127)).sum())

        verifyPath = os.path.join(self.RenderDir, f"step_{stepId:03d}_{cmdName}_{vx0}_{vy0}_{vx1}_{vy1}.png")
        banner = (
            f"Step #{stepId} [{cmdName}] Box=({vx0},{vy0},{vx1},{vy1}) | "
            f"+{addedPx}/-{removedPx} px | RedRings={numRedAfter} BlueIslands={numBlueAfter}"
        )
        _RenderTriptychCard(
            (visBefCrop, "BEFORE (1px #FF0000/#0000FF)", False),
            (rawCrop, "RAW RGB (Clean Concrete)", True),
            (visAftCrop, "AFTER (1px #FF0000/#0000FF)", False),
            vx0,
            vy0,
            4,
            banner,
            verifyPath,
        )

        record = {
            "step": stepId,
            "cmd": cmdName,
            "args": cmdArgs,
            "view_box": [vx0, vy0, vx1, vy1],
            "added_px": addedPx,
            "removed_px": removedPx,
            "fg_px": int((self.MaskU8 > 127).sum()),
            "red_rings": numRedAfter,
            "blue_islands": numBlueAfter,
            "verify_png": verifyPath,
        }
        editLog.append(record)
        with open(self.LogPath, "w", encoding="utf-8") as f:
            json.dump(editLog, f, indent=2)
        return record

    # -------------------------------------------------------------------------
    # Inspection & Diagnostic Commands (`status`, `overview`, `inspect`)
    # -------------------------------------------------------------------------

    def GetStatus(self) -> Dict:
        t0 = time.perf_counter()
        fg = self.MaskU8 > 127
        initFg = cv2.imread(self.InitMaskPath, cv2.IMREAD_GRAYSCALE) > 127
        redRing, blueRing, numRed, numBlue = _ComputeGlobalRings(self.MaskU8)
        extRed = redRing & (~fg)
        luma = self.Luma
        localBg = self.LocalBg

        k3 = np.ones((3, 3), dtype=np.uint8)
        in1 = fg & (cv2.erode(fg.astype(np.uint8), k3, iterations=1) == 0)
        extWhitePx = int(((luma >= 200) & (luma.astype(np.float32) - localBg >= 12.0) & (extRed | blueRing)).sum())
        in1FlatGreyPx = int((in1 & (np.abs(luma.astype(np.float32) - localBg) <= 7.0)).sum())
        numFgComp = int(cv2.connectedComponents(fg.astype(np.uint8), connectivity=8)[0]) - 1
        undoFiles = [fn for fn in os.listdir(self.UndoDir) if fn.endswith(".npz")]
        editLog = self.ReadEditLog()

        return {
            "session": self.SessionDir,
            "resolution": [self.Width, self.Height],
            "fg_px": int(fg.sum()),
            "fg_pct": round(100.0 * float(fg.mean()), 4),
            "net_added_vs_init": int((fg & (~initFg)).sum()),
            "net_removed_vs_init": int(((~fg) & initFg).sum()),
            "red_rings": numRed,
            "blue_islands": numBlue,
            "fg_components": numFgComp,
            "ext_white_leak_px": extWhitePx,
            "in1_flat_grey_px": in1FlatGreyPx,
            "undo_depth": len(undoFiles),
            "edit_steps": len(editLog),
            "recent_edits": editLog[-5:],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def _DetectCandidateRois(self, topK: int = 8) -> List[Dict]:
        """
        Purely intrinsic anomaly scanner (no GT access!) surfacing top candidate ROIs:
          1) `unwoken_hairline` : Unmarked elongated `prob >= 0.06` or dark-valley branches
          2) `swallowed_island` : Wide crack interior enclosing intact slab-tone stone core
          3) `white_rim_or_bay` : Dense missed white bevel pixels or flat-grey `in1` bays
          4) `suspect_fp_blob`  : Isolated small/weak-contrast foreground blobs or scratches
        """
        fg = self.MaskU8 > 127
        fgU8 = fg.astype(np.uint8)
        luma = self.Luma.astype(np.float32)
        localBg = self.LocalBg
        prob = self.Prob
        slabMed = float(np.median(luma[::4, ::4]))

        dOut = cv2.distanceTransform(1 - fgU8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        dIn = cv2.distanceTransform(fgU8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        redRing, blueRing, _, _ = _ComputeGlobalRings(self.MaskU8)
        extRed = redRing & (~fg)
        k3 = np.ones((3, 3), dtype=np.uint8)
        out2 = (cv2.dilate(extRed.astype(np.uint8), k3, iterations=1) > 0) & (~fg) & (~redRing)
        in1 = fg & (cv2.erode(fgU8, k3, iterations=1) == 0)

        padBox = 64 if max(self.Width, self.Height) <= 1500 else 110
        candidates: List[Dict] = []

        def _AddCand(kind: str, score: float, x0: int, y0: int, x1: int, y1: int, hint: str):
            bx0 = max(0, min(self.Width - 64, x0 - padBox))
            by0 = max(0, min(self.Height - 64, y0 - padBox))
            bx1 = min(self.Width, max(bx0 + 64, x1 + padBox))
            by1 = min(self.Height, max(by0 + 64, y1 + padBox))
            # Clamp huge boxes to <= 320px for crisp zoom
            if bx1 - bx0 > 320:
                cx = (x0 + x1) // 2
                bx0 = max(0, min(self.Width - 320, cx - 160))
                bx1 = bx0 + 320
            if by1 - by0 > 320:
                cy = (y0 + y1) // 2
                by0 = max(0, min(self.Height - 320, cy - 160))
                by1 = by0 + 320
            candidates.append({
                "kind": kind,
                "score": round(float(score), 2),
                "box": [int(bx0), int(by0), int(bx1), int(by1)],
                "focus_center": [int((x0 + x1) // 2), int((y0 + y1) // 2)],
                "hint": hint,
            })

        # 1) Unwoken hairline / broken gap candidates (must extend beyond 8px outer boundary skirt!)
        unwoken = (~fg) & (dOut >= 3.0) & (dOut <= 160.0) & (
            ((prob >= 0.075) & (localBg - luma >= 4.5)) | ((prob >= 0.025) & (localBg - luma >= 14.5))
        )
        unwokenClosed = cv2.morphologyEx(unwoken.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        nlU, labU, stU, _ = cv2.connectedComponentsWithStats(unwokenClosed, connectivity=8)
        for ci in range(1, nlU):
            area = int(stU[ci, cv2.CC_STAT_AREA])
            if area < 22:
                continue
            x0, y0, bw, bh, _ = stU[ci].tolist()
            span = math.hypot(bw, bh)
            if span < 14.0:
                continue
            compMask = labU[y0:y0 + bh, x0:x0 + bw] == ci
            maxDOutComp = float(dOut[y0:y0 + bh, x0:x0 + bw][compMask].max())
            if maxDOutComp < 14.0 and min(dOut[y0:y0 + bh, x0:x0 + bw][compMask].min(), 99.0) < 5.0:
                # Ignore mere parallel outer-lip probability skirts unless bridging two tips
                pass
            meanP = float(prob[y0:y0 + bh, x0:x0 + bw][compMask].mean())
            meanDark = float((localBg[y0:y0 + bh, x0:x0 + bw] - luma[y0:y0 + bh, x0:x0 + bw])[compMask].mean())
            if meanDark < 5.5 and meanP < 0.16:
                continue
            if maxDOutComp < 11.0 and area > 1200:
                continue
            sc = min(area, 1200) * (1.0 + 3.5 * meanP + 0.05 * max(0.0, meanDark))
            _AddCand(
                "unwoken_hairline",
                sc,
                x0,
                y0,
                x0 + bw,
                y0 + bh,
                f"Unmarked dark/prob branch (area={area}px, span={span:.0f}px, meanProb={meanP:.2f}, darkDelta={meanDark:.1f}) -> inspect & wake-hairline / bridge-gap",
            )

        # 2) Swallowed concrete stone island candidates inside wide mask
        stoneLike = fg & (dIn >= 4.0) & (np.abs(luma - slabMed) <= 16.0) & (localBg - luma <= 14.0) & (prob <= 0.58)
        stoneOpen = cv2.morphologyEx(stoneLike.astype(np.uint8), cv2.MORPH_OPEN, k3)
        nlS, labS, stS, cenS = cv2.connectedComponentsWithStats(stoneOpen, connectivity=8)
        for ci in range(1, nlS):
            area = int(stS[ci, cv2.CC_STAT_AREA])
            if area < 45:
                continue
            x0, y0, bw, bh, _ = stS[ci].tolist()
            sx, sy = int(round(cenS[ci][0])), int(round(cenS[ci][1]))
            _AddCand(
                "swallowed_island",
                area * 3.5 + 120.0,
                x0,
                y0,
                x0 + bw,
                y0 + bh,
                f"Slab-colored stone core inside mask around seed=({sx},{sy}) (area={area}px) -> inspect & carve-island",
            )

        # 3) Missed white spall bevels OR flat-grey bay / tumor leaks
        whiteLeak = (extRed | out2 | blueRing) & (luma >= np.maximum(199.0, localBg + 13.0))
        greyBay = in1 & (np.abs(luma - localBg) <= 6.5) & (prob <= 0.42)
        rimAnom = cv2.dilate((whiteLeak | greyBay).astype(np.uint8), np.ones((9, 9), np.uint8), iterations=1)
        nlR, labR, stR, _ = cv2.connectedComponentsWithStats(rimAnom, connectivity=8)
        for ci in range(1, nlR):
            x0, y0, bw, bh, _ = stR[ci].tolist()
            subW = int(whiteLeak[y0:y0 + bh, x0:x0 + bw].sum())
            subG = int(greyBay[y0:y0 + bh, x0:x0 + bw].sum())
            if subW >= 7 or subG >= 18:
                sc = subW * 8.0 + subG * 3.2
                _AddCand(
                    "white_rim_or_bay",
                    sc,
                    x0,
                    y0,
                    x0 + bw,
                    y0 + bh,
                    f"Boundary rim anomaly (missedWhite={subW}px, flatGreyIn1={subG}px) -> inspect & snap-rim",
                )

        # 4) Suspicious disconnected foreground blobs (false-positive scratches / speckles)
        nlF, labF, stF, cenF = cv2.connectedComponentsWithStats(fgU8, connectivity=8)
        maxArea = int(stF[1:, cv2.CC_STAT_AREA].max()) if nlF > 1 else 0
        for ci in range(1, nlF):
            area = int(stF[ci, cv2.CC_STAT_AREA])
            if area >= max(1800, int(0.25 * maxArea)):
                continue
            x0, y0, bw, bh, _ = stF[ci].tolist()
            compM = labF[y0:y0 + bh, x0:x0 + bw] == ci
            meanDark = float((localBg[y0:y0 + bh, x0:x0 + bw] - luma[y0:y0 + bh, x0:x0 + bw])[compM].mean())
            meanP = float(prob[y0:y0 + bh, x0:x0 + bw][compM].mean())
            # Flag isolated blobs that are small, bright/scratch-like (meanDark < 12), or low neural confidence (meanP < 0.38)
            if area <= 900 and (meanDark < 14.0 or meanP < 0.42 or area < 260):
                px, py = int(round(cenF[ci][0])), int(round(cenF[ci][1]))
                # Find an exact pixel inside compM so delete-blob --point hits 100%
                ysIn, xsIn = np.where(compM)
                midIdx = len(ysIn) // 2
                hitX, hitY = int(x0 + xsIn[midIdx]), int(y0 + ysIn[midIdx])
                sc = 180.0 + (40.0 if meanDark < 5.0 else 0.0) + min(area, 400) * 0.45
                _AddCand(
                    "suspect_fp_blob",
                    sc,
                    x0,
                    y0,
                    x0 + bw,
                    y0 + bh,
                    f"Disconnected blob at point=({hitX},{hitY}) (area={area}px, darkDelta={meanDark:.1f}, meanProb={meanP:.2f}) -> inspect & delete-blob",
                )

        # Diversity-aware NMS: cap each defect category at 3 in pass 1 so all 4 anomaly types surface!
        candidates.sort(key=lambda c: -c["score"])
        selected: List[Dict] = []
        deferred: List[Dict] = []
        kindCounts: Dict[str, int] = {}

        def _Conflicts(cand: Dict, pool: List[Dict]) -> bool:
            ax0, ay0, ax1, ay1 = cand["box"]
            for sel in pool:
                bx0, by0, bx1, by1 = sel["box"]
                ix0, iy0 = max(ax0, bx0), max(ay0, by0)
                ix1, iy1 = min(ax1, bx1), min(ay1, by1)
                if ix1 > ix0 and iy1 > iy0:
                    inter = float((ix1 - ix0) * (iy1 - iy0))
                    union = float((ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter)
                    if inter / max(union, 1.0) > 0.30 and sel["kind"] == cand["kind"]:
                        return True
                    if inter / max(union, 1.0) > 0.52:
                        return True
            return False

        for cand in candidates:
            if _Conflicts(cand, selected):
                continue
            kName = cand["kind"]
            if kindCounts.get(kName, 0) < 3:
                selected.append(cand)
                kindCounts[kName] = kindCounts.get(kName, 0) + 1
                if len(selected) >= topK:
                    break
            else:
                deferred.append(cand)

        if len(selected) < topK:
            for cand in deferred:
                if not _Conflicts(cand, selected):
                    selected.append(cand)
                    if len(selected) >= topK:
                        break
        return selected

    def RenderOverview(self, topK: int = 10, roiZoom: int = 3) -> Dict:
        """Renders gridded full-image overview + rulered top-K candidate ROI cards."""
        t0 = time.perf_counter()
        raw = self.RawRgb
        prob = self.Prob
        redRing, blueRing, numRed, numBlue = _ComputeGlobalRings(self.MaskU8)

        # Full overview image (1x for <=1400px, 0.5x for 4K with thickened 2px rings so every branch is crisp!)
        scale = 0.5 if max(self.Width, self.Height) > 1500 else 1.0
        if scale < 1.0:
            k3 = np.ones((3, 3), dtype=np.uint8)
            visFull = raw.copy()
            visFull[cv2.dilate(redRing.astype(np.uint8), k3, iterations=1) > 0] = (255, 0, 0)
            visFull[cv2.dilate(blueRing.astype(np.uint8), k3, iterations=1) > 0] = (0, 0, 255)
            ovW, ovH = int(round(self.Width * scale)), int(round(self.Height * scale))
            ovImg = cv2.resize(visFull, (ovW, ovH), interpolation=cv2.INTER_AREA)
            gridStep = 256
        else:
            ovW, ovH = self.Width, self.Height
            ovImg = _ComposeVisCrop(raw, redRing, blueRing)
            gridStep = 128

        # Draw global coordinate grid & labels on overview
        for gx in range(gridStep, self.Width, gridStep):
            sx = int(round(gx * scale))
            if 0 <= sx < ovW:
                ovImg[:, sx] = (ovImg[:, sx].astype(np.int32) * 3 + np.array([80, 220, 255])) // 4
        for gy in range(gridStep, self.Height, gridStep):
            sy = int(round(gy * scale))
            if 0 <= sy < ovH:
                ovImg[sy, :] = (ovImg[sy, :].astype(np.int32) * 3 + np.array([80, 220, 255])) // 4

        rois = self._DetectCandidateRois(topK=topK)
        visFullExact = _ComposeVisCrop(raw, redRing, blueRing)

        for idx, roi in enumerate(rois, start=1):
            bx0, by0, bx1, by1 = roi["box"]
            sx0, sy0 = int(round(bx0 * scale)), int(round(by0 * scale))
            sx1, sy1 = int(round(bx1 * scale)), int(round(by1 * scale))
            cv2.rectangle(ovImg, (sx0, sy0), (sx1, sy1), (0, 245, 255), 2)
            lbl = f"#{idx} {roi['kind']} ({bx0},{by0})"
            ty = max(16, sy0 - 5)
            cv2.rectangle(ovImg, (sx0, ty - 14), (min(ovW - 1, sx0 + len(lbl) * 7 + 6), ty + 3), (12, 16, 24), -1)
            cv2.putText(ovImg, lbl, (sx0 + 3, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (80, 250, 255), 1, cv2.LINE_AA)

            # Render individual rulered ROI card
            rawC = raw[by0:by1, bx0:bx1]
            visC = visFullExact[by0:by1, bx0:bx1]
            prbC = _ColorizeProbCrop(rawC, prob[by0:by1, bx0:bx1])
            roiPath = os.path.join(self.RenderDir, f"roi_{idx:02d}_{roi['kind']}_{bx0}_{by0}_{bx1}_{by1}.png")
            banner = f"ROI #{idx} [{roi['kind']}] --box {bx0},{by0},{bx1},{by1} | {roi['hint']}"
            _RenderTriptychCard(
                (rawC, "RAW RGB (with Grid)", True),
                (visC, "CURRENT 1px (#FF0000 / #0000FF)", False),
                (prbC, "PROB (Cyan=.03-.18, Gold=.18-.55, Hot>.55)", True),
                bx0,
                by0,
                roiZoom,
                banner,
                roiPath,
            )
            roi["id"] = idx
            roi["card_png"] = os.path.abspath(roiPath)

        # Wrap overview with 4-margin global coordinate frame
        padT, padB, padL, padR = 42, 28, 48, 48
        ovCanvas = np.full((padT + ovH + padB, padL + ovW + padR, 3), (18, 22, 30), dtype=np.uint8)
        ovCanvas[padT:padT + ovH, padL:padL + ovW] = ovImg
        cv2.rectangle(ovCanvas, (padL - 1, padT - 1), (padL + ovW, padT + ovH), (120, 140, 170), 1)
        hdrTxt = (
            f"OVERVIEW [{os.path.basename(self.SessionDir)}] {self.Width}x{self.Height} | "
            f"FG={(self.MaskU8>127).sum()} px | RedRings={numRed} BlueIslands={numBlue} | {len(rois)} Candidate ROIs"
        )
        cv2.putText(ovCanvas, hdrTxt, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (250, 235, 110), 1, cv2.LINE_AA)

        for gx in range(0, self.Width + 1, gridStep):
            sx = padL + min(ovW - 1, int(round(gx * scale)))
            cv2.line(ovCanvas, (sx, padT - 1), (sx, padT - 8), (235, 245, 255), 1)
            cv2.line(ovCanvas, (sx, padT + ovH), (sx, padT + ovH + 8), (235, 245, 255), 1)
            cv2.putText(ovCanvas, str(gx), (max(2, sx - 12), padT - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (235, 245, 255), 1, cv2.LINE_AA)
            cv2.putText(ovCanvas, str(gx), (max(2, sx - 12), padT + ovH + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (235, 245, 255), 1, cv2.LINE_AA)

        for gy in range(0, self.Height + 1, gridStep):
            sy = padT + min(ovH - 1, int(round(gy * scale)))
            cv2.line(ovCanvas, (padL - 1, sy), (padL - 8, sy), (235, 245, 255), 1)
            cv2.line(ovCanvas, (padL + ovW, sy), (padL + ovW + 8, sy), (235, 245, 255), 1)
            cv2.putText(ovCanvas, str(gy), (4, sy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (235, 245, 255), 1, cv2.LINE_AA)
            cv2.putText(ovCanvas, str(gy), (padL + ovW + 10, sy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (235, 245, 255), 1, cv2.LINE_AA)

        ovPath = os.path.join(self.RenderDir, "overview_grid.png")
        cv2.imwrite(ovPath, cv2.cvtColor(ovCanvas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 2])

        report = {
            "session": self.SessionDir,
            "resolution": [self.Width, self.Height],
            "fg_px": int((self.MaskU8 > 127).sum()),
            "red_rings": numRed,
            "blue_islands": numBlue,
            "overview_png": os.path.abspath(ovPath),
            "candidate_rois": rois,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        with open(os.path.join(self.RenderDir, "overview_report.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        return report

    def InspectBox(self, x1: int, y1: int, x2: int, y2: int, zoomFactor: int = 4) -> Dict:
        """Renders rulered `Raw | Current 1px Overlay | Prob` crop + local coordinate diagnostics."""
        t0 = time.perf_counter()
        bx0, by0, bx1, by1 = _ParseBox(f"{x1},{y1},{x2},{y2}", self.Width, self.Height)
        pad = 220
        px0, py0 = max(0, bx0 - pad), max(0, by0 - pad)
        px1, py1 = min(self.Width, bx1 + pad), min(self.Height, by1 + pad)
        redSub, blueSub, _, _ = _ComputeGlobalRings(self.MaskU8[py0:py1, px0:px1])
        redC = redSub[by0 - py0:by1 - py0, bx0 - px0:bx1 - px0]
        blueC = blueSub[by0 - py0:by1 - py0, bx0 - px0:bx1 - px0]

        rawC = self.RawRgb[by0:by1, bx0:bx1]
        mskC = self.MaskU8[by0:by1, bx0:bx1] > 127
        lumaC = self.Luma[by0:by1, bx0:bx1].astype(np.float32)
        bgC = self.LocalBg[by0:by1, bx0:bx1]
        probC = self.Prob[by0:by1, bx0:bx1]

        visC = _ComposeVisCrop(rawC, redC, blueC)
        prbVis = _ColorizeProbCrop(rawC, probC)
        outPng = os.path.join(self.RenderDir, f"inspect_{bx0}_{by0}_{bx1}_{by1}.png")
        banner = (
            f"INSPECT --box {bx0},{by0},{bx1},{by1} ({bx1-bx0}x{by1-by0} px) | "
            f"FG={int(mskC.sum())} px | maxProb={float(probC.max()):.3f}"
        )
        _RenderTriptychCard(
            (rawC, "RAW RGB (with Grid)", True),
            (visC, "CURRENT 1px (#FF0000 / #0000FF)", False),
            (prbVis, "PROB HEATMAP", True),
            bx0,
            by0,
            zoomFactor,
            banner,
            outPng,
        )

        # Sample helpful exact pixel coordinates for the VLM
        extWhite = (redC | blueC) & (~mskC) & (lumaC >= np.maximum(199.0, bgC + 13.0))
        wy, wx = np.where(extWhite)
        whitePts = [[int(bx0 + wx[i]), int(by0 + wy[i])] for i in np.linspace(0, len(wy) - 1, min(6, len(wy)), dtype=int)] if len(wy) > 0 else []

        unwoken = (~mskC) & ((probC >= 0.06) | ((probC >= 0.025) & (bgC - lumaC >= 14.0)))
        uy, ux = np.where(unwoken)
        unwokenPts = [[int(bx0 + ux[i]), int(by0 + uy[i])] for i in np.linspace(0, len(uy) - 1, min(8, len(uy)), dtype=int)] if len(uy) > 0 else []

        nlC, labC, stC, cenC = cv2.connectedComponentsWithStats(mskC.astype(np.uint8), connectivity=8)
        blobs = []
        for ci in range(1, nlC):
            ysB, xsB = np.where(labC == ci)
            midI = len(ysB) // 2
            blobs.append({
                "area": int(stC[ci, cv2.CC_STAT_AREA]),
                "hit_point": [int(bx0 + xsB[midI]), int(by0 + ysB[midI])],
                "mean_prob": round(float(probC[labC == ci].mean()), 3),
                "mean_luma": round(float(lumaC[labC == ci].mean()), 1),
            })

        return {
            "inspect_png": outPng,
            "box": [bx0, by0, bx1, by1],
            "fg_px": int(mskC.sum()),
            "slab_med_luma": round(float(np.median(lumaC[~mskC])) if (~mskC).any() else float(np.median(lumaC)), 1),
            "prob_max": round(float(probC.max()), 3),
            "missed_white_rim_px": int(extWhite.sum()),
            "sample_missed_white_xy": whitePts,
            "unwoken_candidate_px": int(unwoken.sum()),
            "sample_unwoken_xy": unwokenPts,
            "fg_components_in_box": blobs[:8],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    # -------------------------------------------------------------------------
    # Smart Edge-Snapping Action Commands
    # -------------------------------------------------------------------------

    @staticmethod
    def _SolveLocalGeodesicPath(
        costGrid: np.ndarray,
        startYx: Tuple[int, int],
        endYx: Tuple[int, int],
    ) -> np.ndarray:
        """16-connected minimum-cost geodesic path (`(N, 2)` array of `(y, x)` in `costGrid` coords)."""
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra

        hG, wG = costGrid.shape
        idx = np.arange(hG * wG, dtype=np.int32).reshape(hG, wG)
        r2, r5 = math.sqrt(2.0), math.sqrt(5.0)
        dirs = [
            (0, 1, 1.0), (1, 0, 1.0), (0, -1, 1.0), (-1, 0, 1.0),
            (1, 1, r2), (1, -1, r2), (-1, 1, r2), (-1, -1, r2),
            (1, 2, r5), (2, 1, r5), (-1, 2, r5), (-2, 1, r5),
            (1, -2, r5), (2, -1, r5), (-1, -2, r5), (-2, -1, r5),
        ]
        rows, cols, weights = [], [], []
        for dy, dx, dLen in dirs:
            sy0, sy1 = max(0, -dy), min(hG, hG - dy)
            sx0, sx1 = max(0, -dx), min(wG, wG - dx)
            u = idx[sy0:sy1, sx0:sx1].ravel()
            v = idx[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx].ravel()
            if abs(dx) == 2 or abs(dy) == 2:
                mx, my = int(round(dx / 2.0)), int(round(dy / 2.0))
                cMid = (
                    0.25 * costGrid[sy0:sy1, sx0:sx1]
                    + 0.50 * costGrid[sy0 + my:sy1 + my, sx0 + mx:sx1 + mx]
                    + 0.25 * costGrid[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx]
                ).ravel()
            else:
                cMid = (0.5 * (costGrid[sy0:sy1, sx0:sx1] + costGrid[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx])).ravel()
            rows.append(u)
            cols.append(v)
            weights.append((cMid * dLen).astype(np.float32))

        graph = csr_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=(hG * wG, hG * wG))
        sNode = int(idx[startYx[0], startYx[1]])
        eNode = int(idx[endYx[0], endYx[1]])
        _, preds = dijkstra(graph, directed=True, indices=sNode, return_predecessors=True)

        pathNodes = []
        cur = eNode
        while cur != sNode and cur >= 0:
            pathNodes.append(cur)
            cur = int(preds[cur])
        pathNodes.append(sNode)
        pathNodes.reverse()
        arr = np.array(pathNodes, dtype=np.int32)
        return np.stack([arr // wG, arr % wG], axis=1)

    @staticmethod
    def _FillNewlyCreatedTinyHoles(beforeSubU8: np.ndarray, afterSubU8: np.ndarray, minHoleArea: int = 45) -> np.ndarray:
        """Prevents local brush/snap edits from enclosing tiny `<minHoleArea` fake `#0000FF` pinholes."""
        aftFg = afterSubU8 > 127
        befFg = beforeSubU8 > 127
        nonFg = (~aftFg).astype(np.uint8)
        nl, lab, st, _ = cv2.connectedComponentsWithStats(nonFg, connectivity=4)
        bLabs = (
            set(np.unique(lab[0, :]).tolist())
            | set(np.unique(lab[-1, :]).tolist())
            | set(np.unique(lab[:, 0]).tolist())
            | set(np.unique(lab[:, -1]).tolist())
        )
        bLabs.discard(0)
        for ci in range(1, nl):
            if ci not in bLabs and st[ci, cv2.CC_STAT_AREA] < minHoleArea:
                holeMask = lab == ci
                # Only fill if it wasn't already an enclosed hole before this edit
                if (holeMask & (~befFg)).sum() <= st[ci, cv2.CC_STAT_AREA]:
                    aftFg[holeMask] = True
        return aftFg.astype(np.uint8) * 255

    def WakeHairline(
        self,
        points: List[Tuple[int, int]],
        radius: int = 18,
        probTh: float = 0.08,
        darkDelta: float = 11.0,
    ) -> Dict:
        """Wakes faint 1px/thin crack branches along a corridor using `prob` + local dark-valley ridge."""
        rad = max(3, int(radius))
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        pad = rad + 24
        bx0, by0 = max(0, min(xs) - pad), max(0, min(ys) - pad)
        bx1, by1 = min(self.Width, max(xs) + pad + 1), min(self.Height, max(ys) + pad + 1)
        subH, subW = by1 - by0, bx1 - bx0

        beforeMask = self.MaskU8.copy()
        afterMask = self.MaskU8.copy()
        subFg = afterMask[by0:by1, bx0:bx1] > 127
        subLuma = self.Luma[by0:by1, bx0:bx1].astype(np.float32)
        subBg = self.LocalBg[by0:by1, bx0:bx1]
        subProb = self.Prob[by0:by1, bx0:bx1]
        darkDiff = subBg - subLuma

        # Rasterize corridor mask
        corridor = np.zeros((subH, subW), dtype=np.uint8)
        localPts = [(int(np.clip(px - bx0, 0, subW - 1)), int(np.clip(py - by0, 0, subH - 1))) for px, py in points]
        if len(localPts) == 1:
            cv2.circle(corridor, localPts[0], rad, 255, thickness=-1)
        else:
            for i in range(len(localPts) - 1):
                cv2.line(corridor, localPts[i], localPts[i + 1], 255, thickness=2 * rad + 1, lineType=cv2.LINE_AA)
        corridorBool = corridor > 0

        # Snap start/end anchors to nearest existing crack pixel (if within rad) or darkest/highest-prob point near anchor
        snappedAnchors: List[Tuple[int, int]] = []
        for idxPt, (lx, ly) in enumerate(localPts):
            sr = rad if idxPt in (0, len(localPts) - 1) else max(4, rad // 2)
            ax0, ay0 = max(0, lx - sr), max(0, ly - sr)
            ax1, ay1 = min(subW, lx + sr + 1), min(subH, ly + sr + 1)
            patchFg = subFg[ay0:ay1, ax0:ax1]
            if idxPt in (0, len(localPts) - 1) and patchFg.any():
                fy, fx = np.where(patchFg)
                d2 = (fx + ax0 - lx) ** 2 + (fy + ay0 - ly) ** 2
                bestI = int(np.argmin(d2))
                snappedAnchors.append((int(ax0 + fx[bestI]), int(ay0 + fy[bestI])))
            else:
                scorePatch = subProb[ay0:ay1, ax0:ax1] * 2.5 + np.clip(darkDiff[ay0:ay1, ax0:ax1] / 25.0, 0.0, 1.8)
                byBest, bxBest = np.unravel_index(int(np.argmax(scorePatch)), scorePatch.shape)
                snappedAnchors.append((int(ax0 + bxBest), int(ay0 + byBest)))

        # Minimum-cost dark + prob geodesic backbone connecting anchors (ensures 0 broken 1px gaps along faint valley!)
        costMap = (
            1.25
            - np.clip(subProb * 1.10, 0.0, 0.92)
            - np.clip(darkDiff / 42.0, -0.25, 0.85)
        )
        costMap = np.clip(costMap, 0.03, 2.50).astype(np.float32)
        costMap[~corridorBool] = 12.0

        ridgeMask = np.zeros((subH, subW), dtype=np.uint8)
        if len(snappedAnchors) >= 2:
            for i in range(len(snappedAnchors) - 1):
                pA, pB = snappedAnchors[i], snappedAnchors[i + 1]
                pathYx = self._SolveLocalGeodesicPath(costMap, (pA[1], pA[0]), (pB[1], pB[0]))
                ptsXy = pathYx[:, ::-1].reshape(-1, 1, 2)
                cv2.polylines(ridgeMask, [ptsXy], isClosed=False, color=255, thickness=1)

        # Keep ridge backbone pixels that genuinely exhibit either minimal darkness or prob (avoid crossing pure bright slab if mis-clicked)
        validBackbone = (ridgeMask > 0) & ((darkDiff >= darkDelta * 0.45) | (subProb >= probTh * 0.35) | subFg)

        # Hysteresis wake around existing fg + woken backbone inside corridor
        strongHit = corridorBool & ((subProb >= probTh) | (darkDiff >= darkDelta))
        softHit = corridorBool & ((subProb >= probTh * 0.55) | (darkDiff >= darkDelta * 0.68))

        seed = subFg | validBackbone | strongHit
        k3 = np.ones((3, 3), dtype=np.uint8)
        for _ in range(4):
            grown = (cv2.dilate(seed.astype(np.uint8), k3, iterations=1) > 0) & softHit
            if np.array_equal(grown | seed, seed):
                break
            seed = seed | grown

        # Prune tiny isolated `<8px` concrete grain speckles newly added inside corridor
        newlyAdded = seed & (~subFg)
        nlN, labN, stN, _ = cv2.connectedComponentsWithStats((seed).astype(np.uint8), connectivity=8)
        cleanSeed = subFg.copy()
        for ci in range(1, nlN):
            comp = labN == ci
            if (comp & subFg).any() or stN[ci, cv2.CC_STAT_AREA] >= 8:
                cleanSeed |= comp & (newlyAdded | subFg)

        afterSub = self._FillNewlyCreatedTinyHoles(beforeMask[by0:by1, bx0:bx1], cleanSeed.astype(np.uint8) * 255)
        afterMask[by0:by1, bx0:bx1] = afterSub
        vx0, vy0, vx1, vy1 = _ParseBox(f"{bx0},{by0},{bx1},{by1}", self.Width, self.Height)
        return self._CommitEdit(
            "wake-hairline",
            {"points": points, "radius": rad, "prob_th": probTh, "dark_delta": darkDelta},
            beforeMask,
            afterMask,
            (vx0, vy0, vx1, vy1),
        )

    def SnapRim(self, x1: int, y1: int, x2: int, y2: int, aggression: float = 1.0) -> Dict:
        """Runs localized `WhiteRimSeamSnapper` strictly inside `box` with seamless boundary clamping."""
        from white_rim_seam_snapper import SnapperConfig, WhiteRimSeamSnapper

        bx0, by0, bx1, by1 = _ParseBox(f"{x1},{y1},{x2},{y2}", self.Width, self.Height)
        agg = float(np.clip(aggression, 0.35, 2.2))

        cfg = SnapperConfig(
            InwardBandPx=round(3.0 * agg, 2),
            OutwardBandPx=round(min(5.5, 4.2 * (0.75 + 0.25 * agg)), 2),
            WhiteStrongDelta=round(max(11.5, 16.0 - 2.5 * (agg - 1.0)), 2),
            WhiteStrongFloor=round(max(198.0, 203.0 - 3.0 * (agg - 1.0)), 2),
            WhiteShoulderDelta=round(max(7.0, 9.5 - 2.0 * (agg - 1.0)), 2),
            WhiteShoulderFloor=round(max(194.0, 196.5 - 2.0 * (agg - 1.0)), 2),
            PerimeterSmoothWeight=round(max(10.0, 16.5 / (0.75 + 0.25 * agg)), 2),
        )
        snapper = WhiteRimSeamSnapper(config=cfg)

        pad = 32
        px0, py0 = max(0, bx0 - pad), max(0, by0 - pad)
        px1, py1 = min(self.Width, bx1 + pad), min(self.Height, by1 + pad)

        rawSub = self.RawRgb[py0:py1, px0:px1]
        mskSub = self.MaskU8[py0:py1, px0:px1].copy()
        snappedSub, _ = snapper.SnapMaskBoundary(rawSub, mskSub)

        beforeMask = self.MaskU8.copy()
        afterMask = self.MaskU8.copy()
        # Update strictly inside user's requested [bx0:bx1, by0:by1] and clean tiny box-seam pinholes
        afterMask[by0:by1, bx0:bx1] = snappedSub[by0 - py0:by1 - py0, bx0 - px0:bx1 - px0]
        afterMask[py0:py1, px0:px1] = self._FillNewlyCreatedTinyHoles(beforeMask[py0:py1, px0:px1], afterMask[py0:py1, px0:px1])

        vx0, vy0 = max(0, bx0 - 12), max(0, by0 - 12)
        vx1, vy1 = min(self.Width, bx1 + 12), min(self.Height, by1 + 12)
        return self._CommitEdit(
            "snap-rim",
            {"box": [bx0, by0, bx1, by1], "aggression": agg},
            beforeMask,
            afterMask,
            (vx0, vy0, vx1, vy1),
        )

    def CarveIsland(self, seedX: int, seedY: int, radius: int = 30, cliffDelta: float = 19.0) -> Dict:
        """
        Carves an intact surface stone island around `(seedX, seedY)` bounded by the
        surrounding dark crack moat, creating a closed `#0000FF` inner ring.
        """
        rad = max(6, int(radius))
        pad = rad + 24
        bx0, by0 = max(0, seedX - pad), max(0, seedY - pad)
        bx1, by1 = min(self.Width, seedX + pad + 1), min(self.Height, seedY + pad + 1)
        subH, subW = by1 - by0, bx1 - bx0
        lx, ly = int(np.clip(seedX - bx0, 0, subW - 1)), int(np.clip(seedY - by0, 0, subH - 1))

        beforeMask = self.MaskU8.copy()
        afterMask = self.MaskU8.copy()
        subFg = afterMask[by0:by1, bx0:bx1] > 127
        subLuma = self.Luma[by0:by1, bx0:bx1].astype(np.float32)

        # Estimate clean concrete slab brightness from non-crack exterior around box
        extRef = (~subFg) & (subLuma >= 135.0) & (subLuma <= 215.0)
        slabMed = float(np.median(subLuma[extRef])) if extRef.any() else float(np.median(self.Luma[::4, ::4]))
        seedLuma = float(np.median(subLuma[max(0, ly - 2):min(subH, ly + 3), max(0, lx - 2):min(subW, lx + 3)]))
        stoneRef = 0.55 * slabMed + 0.45 * max(seedLuma, slabMed - 12.0)

        yy, xx = np.mgrid[0:subH, 0:subW]
        inDisk = ((xx - lx) ** 2 + (yy - ly) ** 2) <= (rad * rad)

        # Keep at least a 1px 8-connected outer crack moat so carving NEVER breaches out to exterior background!
        k3 = np.ones((3, 3), dtype=np.uint8)
        safeInterior = cv2.erode(subFg.astype(np.uint8), k3, iterations=1) > 0

        # Stone pixels are brighter than the dark crack moat (`subLuma >= stoneRef - cliffDelta`)
        isStoneTone = subLuma >= (stoneRef - float(cliffDelta))
        walkable = inDisk & safeInterior & isStoneTone
        # Ensure seed point itself is opened if inside safeInterior
        cv2.circle(walkableView := walkable.astype(np.uint8), (lx, ly), 2, 1, thickness=-1)
        walkable = (walkableView > 0) & safeInterior & inDisk

        _, labW = cv2.connectedComponents(walkable.astype(np.uint8), connectivity=4)
        seedLab = int(labW[ly, lx])
        if seedLab > 0:
            islandMask = labW == seedLab
            # Smooth minor internal stone grain pores without crossing dark moat
            islandMask = cv2.morphologyEx(islandMask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
            islandMask &= safeInterior
            subFg[islandMask] = False

        afterMask[by0:by1, bx0:bx1] = subFg.astype(np.uint8) * 255
        return self._CommitEdit(
            "carve-island",
            {"seed": [seedX, seedY], "radius": rad, "cliff_delta": cliffDelta},
            beforeMask,
            afterMask,
            (bx0, by0, bx1, by1),
        )

    def BridgeGap(self, p1: Tuple[int, int], p2: Tuple[int, int], width: int = 2) -> Dict:
        """Minimum-cost dark + neural-prob 16-connected geodesic crack bridge between `(p1, p2)`."""
        wStroke = max(1, int(width))
        pad = 36
        bx0 = max(0, min(p1[0], p2[0]) - pad)
        by0 = max(0, min(p1[1], p2[1]) - pad)
        bx1 = min(self.Width, max(p1[0], p2[0]) + pad + 1)
        by1 = min(self.Height, max(p1[1], p2[1]) + pad + 1)
        subH, subW = by1 - by0, bx1 - bx0

        beforeMask = self.MaskU8.copy()
        afterMask = self.MaskU8.copy()
        subFg = afterMask[by0:by1, bx0:bx1] > 127
        subLuma = self.Luma[by0:by1, bx0:bx1].astype(np.float32)
        subBg = self.LocalBg[by0:by1, bx0:bx1]
        subProb = self.Prob[by0:by1, bx0:bx1]
        darkDiff = subBg - subLuma

        def _SnapTip(pt: Tuple[int, int]) -> Tuple[int, int]:
            lx = int(np.clip(pt[0] - bx0, 0, subW - 1))
            ly = int(np.clip(pt[1] - by0, 0, subH - 1))
            ax0, ay0 = max(0, lx - 6), max(0, ly - 6)
            ax1, ay1 = min(subW, lx + 7), min(subH, ly + 7)
            if subFg[ay0:ay1, ax0:ax1].any():
                fy, fx = np.where(subFg[ay0:ay1, ax0:ax1])
                d2 = (fx + ax0 - lx) ** 2 + (fy + ay0 - ly) ** 2
                bi = int(np.argmin(d2))
                return int(ay0 + fy[bi]), int(ax0 + fx[bi])
            return ly, lx

        sYx = _SnapTip(p1)
        eYx = _SnapTip(p2)

        costGrid = (
            1.30
            - np.clip(subProb * 1.05, 0.0, 0.90)
            - np.clip(darkDiff / 40.0, -0.25, 0.88)
            - np.where(subFg, 0.20, 0.0)
        )
        costGrid = np.clip(costGrid, 0.02, 2.80).astype(np.float32)
        pathYx = self._SolveLocalGeodesicPath(costGrid, sYx, eYx)

        bridgeLayer = np.zeros((subH, subW), dtype=np.uint8)
        ptsXy = pathYx[:, ::-1].reshape(-1, 1, 2)
        cv2.polylines(bridgeLayer, [ptsXy], isClosed=False, color=255, thickness=wStroke, lineType=cv2.LINE_8)

        # Also absorb 1px adjacent dark fissure shoulder (`darkDiff >= 15`) along the bridge
        nearBridge = cv2.dilate(bridgeLayer, np.ones((3, 3), np.uint8), iterations=1) > 0
        subFg |= (bridgeLayer > 0) | (nearBridge & (darkDiff >= 15.0))
        afterMask[by0:by1, bx0:bx1] = self._FillNewlyCreatedTinyHoles(beforeMask[by0:by1, bx0:bx1], subFg.astype(np.uint8) * 255)

        return self._CommitEdit(
            "bridge-gap",
            {"p1": list(p1), "p2": list(p2), "width": wStroke},
            beforeMask,
            afterMask,
            (bx0, by0, bx1, by1),
        )

    def DeleteBlob(self, ptX: int, ptY: int, forceLarge: bool = False) -> Dict:
        """Deletes the 8-connected foreground component at (or within 4px of) `(ptX, ptY)`."""
        cx = int(np.clip(ptX, 0, self.Width - 1))
        cy = int(np.clip(ptY, 0, self.Height - 1))
        fg = self.MaskU8 > 127

        # If user clicked on the 1px #FF0000 ring right next to the blob, snap 4px inward onto fg!
        if not fg[cy, cx]:
            sx0, sy0 = max(0, cx - 4), max(0, cy - 4)
            sx1, sy1 = min(self.Width, cx + 5), min(self.Height, cy + 5)
            if fg[sy0:sy1, sx0:sx1].any():
                fy, fx = np.where(fg[sy0:sy1, sx0:sx1])
                d2 = (fx + sx0 - cx) ** 2 + (fy + sy0 - cy) ** 2
                bi = int(np.argmin(d2))
                cx, cy = int(sx0 + fx[bi]), int(sy0 + fy[bi])

        if not fg[cy, cx]:
            vx0, vy0 = max(0, cx - 40), max(0, cy - 40)
            vx1, vy1 = min(self.Width, cx + 40), min(self.Height, cy + 40)
            return {
                "warning": f"No foreground mask pixel within 4px of ({ptX},{ptY}); nothing deleted.",
                "point": [ptX, ptY],
                "view_box": [vx0, vy0, vx1, vy1],
            }

        _, lab, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
        targetLab = int(lab[cy, cx])
        area = int(st[targetLab, cv2.CC_STAT_AREA])
        if area > 25000 and not forceLarge:
            raise RuntimeError(
                f"Component at ({cx},{cy}) has {area} px (main crack trunk!). "
                f"Use erase-stroke or paint-poly --mode cut for local trimming, or pass --force-large."
            )

        x0, y0, bw, bh, _ = st[targetLab].tolist()
        beforeMask = self.MaskU8.copy()
        afterMask = self.MaskU8.copy()
        subView = afterMask[y0:y0 + bh, x0:x0 + bw]
        subView[lab[y0:y0 + bh, x0:x0 + bw] == targetLab] = 0

        pad = 28
        vx0, vy0 = max(0, x0 - pad), max(0, y0 - pad)
        vx1, vy1 = min(self.Width, x0 + bw + pad), min(self.Height, y0 + bh + pad)
        return self._CommitEdit(
            "delete-blob",
            {"point": [ptX, ptY], "snapped_point": [cx, cy], "deleted_area": area},
            beforeMask,
            afterMask,
            (vx0, vy0, vx1, vy1),
        )

    def EraseStroke(self, points: List[Tuple[int, int]], radius: int = 10) -> Dict:
        """Erases foreground pixels along polyline `points` with brush `radius`."""
        rad = max(1, int(radius))
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        pad = rad + 24
        bx0, by0 = max(0, min(xs) - pad), max(0, min(ys) - pad)
        bx1, by1 = min(self.Width, max(xs) + pad + 1), min(self.Height, max(ys) + pad + 1)

        beforeMask = self.MaskU8.copy()
        afterMask = self.MaskU8.copy()
        subM = afterMask[by0:by1, bx0:bx1]

        localPts = [(int(px - bx0), int(py - by0)) for px, py in points]
        if len(localPts) == 1:
            cv2.circle(subM, localPts[0], rad, 0, thickness=-1)
        else:
            for i in range(len(localPts) - 1):
                cv2.line(subM, localPts[i], localPts[i + 1], 0, thickness=2 * rad + 1)
                cv2.circle(subM, localPts[i], rad, 0, thickness=-1)
            cv2.circle(subM, localPts[-1], rad, 0, thickness=-1)

        return self._CommitEdit(
            "erase-stroke",
            {"points": points, "radius": rad},
            beforeMask,
            afterMask,
            (bx0, by0, bx1, by1),
        )

    def PaintPoly(self, points: List[Tuple[int, int]], mode: str = "fill", width: int = 2) -> Dict:
        """Exact polygon (`fill` -> 255, `cut` -> 0) or polyline (`stroke` -> 255) surgery."""
        if mode not in ("fill", "cut", "stroke"):
            raise ValueError(f"Unsupported mode={mode!r}; expected fill|cut|stroke")
        minPts = 2 if mode == "stroke" else 3
        if len(points) < minPts:
            raise ValueError(f"Mode {mode!r} requires at least {minPts} points")

        wStroke = max(1, int(width))
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        pad = wStroke + 24
        bx0, by0 = max(0, min(xs) - pad), max(0, min(ys) - pad)
        bx1, by1 = min(self.Width, max(xs) + pad + 1), min(self.Height, max(ys) + pad + 1)

        beforeMask = self.MaskU8.copy()
        afterMask = self.MaskU8.copy()
        subM = afterMask[by0:by1, bx0:bx1]
        ptsArr = np.array([[px - bx0, py - by0] for px, py in points], dtype=np.int32).reshape(-1, 1, 2)

        if mode == "fill":
            cv2.fillPoly(subM, [ptsArr], 255)
        elif mode == "cut":
            cv2.fillPoly(subM, [ptsArr], 0)
        else:
            cv2.polylines(subM, [ptsArr], isClosed=False, color=255, thickness=wStroke, lineType=cv2.LINE_8)

        return self._CommitEdit(
            "paint-poly",
            {"points": points, "mode": mode, "width": wStroke},
            beforeMask,
            afterMask,
            (bx0, by0, bx1, by1),
        )

    def UndoStep(self, steps: int = 1) -> Dict:
        """Pops `steps` undo entries and restores exact prior mask state."""
        nWant = max(1, int(steps))
        undoFiles = sorted([fn for fn in os.listdir(self.UndoDir) if fn.endswith(".npz")])
        if not undoFiles:
            return {"undone_steps": 0, "message": "Undo stack is empty"}

        beforeMask = self.MaskU8.copy()
        afterMask = self.MaskU8.copy()
        vx0, vy0, vx1, vy1 = self.Width, self.Height, 0, 0
        popped = 0

        for _ in range(min(nWant, len(undoFiles))):
            fn = undoFiles.pop()
            fp = os.path.join(self.UndoDir, fn)
            with np.load(fp, allow_pickle=False) as data:
                ux0, uy0, ux1, uy1 = data["bbox"].tolist()
                beforePatch = data["beforePatch"].copy()
            afterMask[uy0:uy1, ux0:ux1] = beforePatch
            vx0, vy0 = min(vx0, ux0), min(vy0, uy0)
            vx1, vy1 = max(vx1, ux1), max(vy1, uy1)
            os.remove(fp)
            popped += 1

        self.MaskU8 = ((afterMask > 127).astype(np.uint8) * 255)
        cv2.imwrite(self.MaskPath, self.MaskU8, [cv2.IMWRITE_PNG_COMPRESSION, 1])

        pad = 24
        bx0, by0 = _ParseBox(
            f"{max(0, vx0 - pad)},{max(0, vy0 - pad)},{min(self.Width, vx1 + pad)},{min(self.Height, vy1 + pad)}",
            self.Width,
            self.Height,
        )[:2]
        bx1 = min(self.Width, max(bx0 + 32, vx1 + pad))
        by1 = min(self.Height, max(by0 + 32, vy1 + pad))

        redA, blueA, numRed, numBlue = _ComputeGlobalRings(self.MaskU8)
        rawC = self.RawRgb[by0:by1, bx0:bx1]
        redB, blueB, _, _ = _ComputeGlobalRings(beforeMask[max(0, by0 - 160):min(self.Height, by1 + 160), max(0, bx0 - 160):min(self.Width, bx1 + 160)])
        py0, px0 = max(0, by0 - 160), max(0, bx0 - 160)
        visBef = _ComposeVisCrop(rawC, redB[by0 - py0:by1 - py0, bx0 - px0:bx1 - px0], blueB[by0 - py0:by1 - py0, bx0 - px0:bx1 - px0])
        visAft = _ComposeVisCrop(rawC, redA[by0:by1, bx0:bx1], blueA[by0:by1, bx0:bx1])

        editLog = self.ReadEditLog()
        stepId = len(editLog) + 1
        undoPng = os.path.join(self.RenderDir, f"step_{stepId:03d}_undo.png")
        _RenderTriptychCard(
            (visBef, "BEFORE UNDO", False),
            (rawC, "RAW RGB", True),
            (visAft, "AFTER UNDO (Restored)", False),
            bx0,
            by0,
            4,
            f"Step #{stepId} [undo x{popped}] | Remaining Undo Depth={len(undoFiles)}",
            undoPng,
        )
        rec = {
            "step": stepId,
            "cmd": "undo",
            "undone_steps": popped,
            "remaining_undo": len(undoFiles),
            "fg_px": int((self.MaskU8 > 127).sum()),
            "red_rings": numRed,
            "blue_islands": numBlue,
            "verify_png": undoPng,
        }
        editLog.append(rec)
        with open(self.LogPath, "w", encoding="utf-8") as f:
            json.dump(editLog, f, indent=2)
        return rec

    def ExportProject(self, outProjectPath: str) -> Dict:
        """
        Exports lossless RFC-2083 `crPj` `.project.png` (identical to `crack_editor_io.js`)
        plus companion `<stem>_mask.png`, `<stem>_vis_1px.png`, and `<stem>_edit_log.json`.
        """
        t0 = time.perf_counter()
        absProj = os.path.abspath(outProjectPath)
        outDir = os.path.dirname(absProj)
        os.makedirs(outDir, exist_ok=True)

        baseName = os.path.basename(absProj)
        if baseName.endswith(".project.png"):
            stem = baseName[:-len(".project.png")]
        elif baseName.lower().endswith(".png"):
            stem = baseName[:-4]
        else:
            stem = baseName
            absProj = absProj + ".project.png"

        crPjPngBytes, visRgb = BuildLosslessCrPjPng(self.RawRgb, self.MaskU8)
        with open(absProj, "wb") as f:
            f.write(crPjPngBytes)

        maskOutPath = os.path.join(outDir, f"{stem}_mask.png")
        visOutPath = os.path.join(outDir, f"{stem}_vis_1px.png")
        logOutPath = os.path.join(outDir, f"{stem}_edit_log.json")

        cv2.imwrite(maskOutPath, self.MaskU8, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        with open(visOutPath, "wb") as f:
            f.write(crPjPngBytes)  # Also carries lossless crPj chunk just like workbench_5_images!

        _, _, numRed, numBlue = _ComputeGlobalRings(self.MaskU8)
        exportMeta = {
            "session": self.SessionDir,
            "project_png": absProj,
            "mask_png": maskOutPath,
            "vis_1px_png": visOutPath,
            "edit_log_json": logOutPath,
            "project_kb": round(len(crPjPngBytes) / 1024.0, 1),
            "fg_px": int((self.MaskU8 > 127).sum()),
            "red_rings": numRed,
            "blue_islands": numBlue,
            "total_edits": len(self.ReadEditLog()),
            "edits": self.ReadEditLog(),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        with open(logOutPath, "w", encoding="utf-8") as f:
            json.dump(exportMeta, f, indent=2)
        return exportMeta


# =============================================================================
# 5. Command-Line Interface Entrypoint
# =============================================================================

def BuildArgumentParser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Agent Crack Studio CLI — 1px Crack Refinement Workbench")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    pStatus = sub.add_parser("status", help="Show session status, ring counts, and edit log summary")
    pStatus.add_argument("--session", required=True, help="Session directory path")

    pOv = sub.add_parser("overview", help="Render gridded overview + top candidate rulered ROI cards")
    pOv.add_argument("--session", required=True, help="Session directory path")
    pOv.add_argument("--top-k", type=int, default=10, help="Max candidate diagnostic ROI cards")
    pOv.add_argument("--zoom", type=int, default=3, help="Zoom factor for ROI cards")

    pIns = sub.add_parser("inspect", help="Render rulered Raw | 1px Overlay | Prob crop for box")
    pIns.add_argument("--session", required=True, help="Session directory path")
    pIns.add_argument("--box", required=True, help="x1,y1,x2,y2 bounding box")
    pIns.add_argument("--zoom", type=int, default=4, choices=[1, 2, 3, 4, 6, 8], help="Pixel zoom factor")

    pWake = sub.add_parser("wake-hairline", help="Wake faint hairline crack along waypoint corridor")
    pWake.add_argument("--session", required=True, help="Session directory path")
    pWake.add_argument("--points", required=True, help="x1,y1;x2,y2;... corridor waypoints")
    pWake.add_argument("--radius", type=int, default=18, help="Search corridor radius in px")
    pWake.add_argument("--prob-th", type=float, default=0.08, help="Neural probability threshold")
    pWake.add_argument("--dark-delta", type=float, default=11.0, help="Local dark contrast threshold")

    pSnap = sub.add_parser("snap-rim", help="Run localized WhiteRimSeamSnapper Graph-Cut inside box")
    pSnap.add_argument("--session", required=True, help="Session directory path")
    pSnap.add_argument("--box", required=True, help="x1,y1,x2,y2 bounding box")
    pSnap.add_argument("--aggression", type=float, default=1.0, help="Snapping aggression (0.5..2.0)")

    pIsl = sub.add_parser("carve-island", help="Carve intact surface stone island -> closed #0000FF ring")
    pIsl.add_argument("--session", required=True, help="Session directory path")
    pIsl.add_argument("--seed", required=True, help="x,y seed inside stone island")
    pIsl.add_argument("--radius", type=int, default=30, help="Max island radius in px")
    pIsl.add_argument("--cliff-delta", type=float, default=19.0, help="Dark crack moat cliff threshold")

    pBrg = sub.add_parser("bridge-gap", help="Connect two crack tips via min-cost dark+prob geodesic")
    pBrg.add_argument("--session", required=True, help="Session directory path")
    pBrg.add_argument("--p1", required=True, help="x1,y1 start point")
    pBrg.add_argument("--p2", required=True, help="x2,y2 end point")
    pBrg.add_argument("--width", type=int, default=2, help="Bridge pixel width")

    pDel = sub.add_parser("delete-blob", help="Delete 8-connected false-positive blob at point")
    pDel.add_argument("--session", required=True, help="Session directory path")
    pDel.add_argument("--point", required=True, help="x,y point on blob")
    pDel.add_argument("--force-large", action="store_true", help="Allow deleting >25k px component")

    pErs = sub.add_parser("erase-stroke", help="Erase mask along polyline stroke with radius")
    pErs.add_argument("--session", required=True, help="Session directory path")
    pErs.add_argument("--points", required=True, help="x1,y1;x2,y2;... stroke points")
    pErs.add_argument("--radius", type=int, default=10, help="Eraser radius in px")

    pPoly = sub.add_parser("paint-poly", help="Exact polygon fill/cut or polyline stroke surgery")
    pPoly.add_argument("--session", required=True, help="Session directory path")
    pPoly.add_argument("--points", required=True, help="x1,y1;x2,y2;... vertices")
    pPoly.add_argument("--mode", required=True, choices=["fill", "cut", "stroke"], help="Surgery mode")
    pPoly.add_argument("--width", type=int, default=2, help="Stroke width when mode=stroke")

    pUndo = sub.add_parser("undo", help="Undo most recent edit step(s)")
    pUndo.add_argument("--session", required=True, help="Session directory path")
    pUndo.add_argument("--steps", type=int, default=1, help="Number of steps to undo")

    pExp = sub.add_parser("export", help="Export lossless crPj .project.png + mask + vis_1px + log")
    pExp.add_argument("--session", required=True, help="Session directory path")
    pExp.add_argument("--out-project", required=True, help="Output .project.png path")

    return parser


def RunCli(argv: Optional[List[str]] = None) -> int:
    parser = BuildArgumentParser()
    args = parser.parse_args(argv)
    sess = CrackStudioSession(args.session)

    if args.subcommand == "status":
        res = sess.GetStatus()
    elif args.subcommand == "overview":
        res = sess.RenderOverview(topK=args.top_k, roiZoom=args.zoom)
    elif args.subcommand == "inspect":
        bx0, by0, bx1, by1 = _ParseBox(args.box, sess.Width, sess.Height)
        res = sess.InspectBox(bx0, by0, bx1, by1, zoomFactor=args.zoom)
    elif args.subcommand == "wake-hairline":
        pts = _ParsePointList(args.points)
        res = sess.WakeHairline(pts, radius=args.radius, probTh=args.prob_th, darkDelta=args.dark_delta)
    elif args.subcommand == "snap-rim":
        bx0, by0, bx1, by1 = _ParseBox(args.box, sess.Width, sess.Height)
        res = sess.SnapRim(bx0, by0, bx1, by1, aggression=args.aggression)
    elif args.subcommand == "carve-island":
        sx, sy = _ParsePoint(args.seed)
        res = sess.CarveIsland(sx, sy, radius=args.radius, cliffDelta=args.cliff_delta)
    elif args.subcommand == "bridge-gap":
        p1 = _ParsePoint(args.p1)
        p2 = _ParsePoint(args.p2)
        res = sess.BridgeGap(p1, p2, width=args.width)
    elif args.subcommand == "delete-blob":
        px, py = _ParsePoint(args.point)
        res = sess.DeleteBlob(px, py, forceLarge=args.force_large)
    elif args.subcommand == "erase-stroke":
        pts = _ParsePointList(args.points)
        res = sess.EraseStroke(pts, radius=args.radius)
    elif args.subcommand == "paint-poly":
        pts = _ParsePointList(args.points)
        res = sess.PaintPoly(pts, mode=args.mode, width=args.width)
    elif args.subcommand == "undo":
        res = sess.UndoStep(steps=args.steps)
    elif args.subcommand == "export":
        res = sess.ExportProject(args.out_project)
    else:
        raise ValueError(f"Unknown subcommand: {args.subcommand}")

    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(RunCli())
