"""
Agent Crack Studio V2 — Local `.pt` Multi-Scale Feature & Wide-Band Pixel-Exact Spall Engine
===========================================================================================

Upgrades V1 (`agent_crack_studio.py`) with:
  1. Pure-PyTorch Local `best_1px_v5.pt` Multi-Scale Crop Engine (`PureFullResSegFormer1pxV5`):
     - Zero `transformers` import overhead (`~70ms` strict=True checkpoint load, `corr > 0.99`
       with Kaggle GPU inference, strictly read-only on `best_1px_v5.pt`).
     - Multi-scale crop inference (`scales=[0.65, 1.0, 1.25]` + flip TTA) with per-box disk
       caching in `<session>/.cache_v2/`, extracting both multi-scale soft logits (`finalLogit`,
       `baseLogit`) AND full-resolution `1x` semantic+boundary features (`upFeat`, `snapFeat`)
       calibrated via robust Mahalanobis distance against the clean outer concrete slab.
     - Explicit multi-angle linear-chalk/pencil scratch filter (`19px` directional line-opening
       gated by low neural crack activation) so surface chalk lines are never chased.
  2. Wide-Band (`[-10 px, +38 px]`) Pixel-Exact `pth-snap-spall`:
     - Directed 8-connected `s-t` Graph-Cut over `[-10 px, +max_expand px]` capturing wide
       subtle peripheral spall shelves (`周围不明显的剥落`), locking 100% of relative white bevels
       (`luma - muSlabLocal >= +5.0`), and snapping both `#FF0000` outer rings and `#0000FF`
       stone-island rings onto exact `1px` image + neural cliff edges.
  3. `livewire-poly` (Intelligent Scissors / 8-conn Dijkstra Geodesic Polygon Surgery):
     - Snaps polygon segments between coarse agent waypoints onto the exact `1px` minimum-cost
       image + `.pt` gradient seam within `--corridor` px (`fill` or `cut`).
  4. `pth-inspect` & `pth-scan`:
     - Renders `5x/6x` `INTER_NEAREST` rulered panels (`RAW RGB | CURRENT 1px | .PT SUBTLE-SPALL
       FUSION MAP with iso-contours`) and scans full images with `best_1px_v5.pt` to surface
       subtle spall shelves, white bevel leaks, noisy `#0000FF` rims, and unwoken hairlines.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, dijkstra, maximum_flow

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_crack_studio import (
    BuildLosslessCrPjPng,
    CrackStudioSession,
    _ChooseTickSteps,
    _ComposeVisCrop,
    _ComputeGlobalRings,
    _ParseBox,
    _ParsePoint,
    _ParsePointList,
    _RenderRuleredTile,
    _RenderTriptychCard,
)
from white_rim_seam_snapper import _BuildSimplePointLut256


DEFAULT_CKPT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "kaggle_out_v5",
    "best_1px_v5.pt",
)


# =============================================================================
# 1. Pure-PyTorch V5 SegFormer + 1x Refiner (`strict=True`, Read-Only `.pt`)
# =============================================================================

def _BuildV5TorchModel(ckptPath: str):
    """Lazily imports `torch` and loads read-only `best_1px_v5.pt` in ~70ms."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class OverlapPatchEmbeddings(nn.Module):
        def __init__(self, patchSize: int, stride: int, inCh: int, embedDim: int):
            super().__init__()
            self.proj = nn.Conv2d(inCh, embedDim, kernel_size=patchSize, stride=stride, padding=patchSize // 2)
            self.layer_norm = nn.LayerNorm(embedDim)

        def forward(self, x):
            x = self.proj(x)
            _, _, h, w = x.shape
            x = x.flatten(2).transpose(1, 2)
            return self.layer_norm(x), h, w

    class SequenceReduction(nn.Module):
        def __init__(self, dim: int, srRatio: int):
            super().__init__()
            self.sequence_reduction = nn.Conv2d(dim, dim, kernel_size=srRatio, stride=srRatio)
            self.layer_norm = nn.LayerNorm(dim)

        def forward(self, x, h: int, w: int):
            b, _, c = x.shape
            x = x.permute(0, 2, 1).reshape(b, c, h, w)
            x = self.sequence_reduction(x).reshape(b, c, -1).permute(0, 2, 1)
            return self.layer_norm(x)

    class EfficientAttention(nn.Module):
        def __init__(self, dim: int, numHeads: int, srRatio: int):
            super().__init__()
            self.numHeads = numHeads
            self.headDim = dim // numHeads
            self.scale = self.headDim ** -0.5
            self.q_proj = nn.Linear(dim, dim)
            self.k_proj = nn.Linear(dim, dim)
            self.v_proj = nn.Linear(dim, dim)
            self.o_proj = nn.Linear(dim, dim)
            self.srRatio = srRatio
            if srRatio > 1:
                self.sequence_reduction = SequenceReduction(dim, srRatio)

        def forward(self, x, h: int, w: int):
            b, n, c = x.shape
            q = self.q_proj(x).reshape(b, n, self.numHeads, self.headDim).permute(0, 2, 1, 3)
            kvIn = self.sequence_reduction(x, h, w) if self.srRatio > 1 else x
            k = self.k_proj(kvIn).reshape(b, -1, self.numHeads, self.headDim).permute(0, 2, 1, 3)
            v = self.v_proj(kvIn).reshape(b, -1, self.numHeads, self.headDim).permute(0, 2, 1, 3)
            attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
            out = (attn @ v).transpose(1, 2).reshape(b, n, c)
            return self.o_proj(out)

    class DWConv(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

        def forward(self, x, h: int, w: int):
            b, _, c = x.shape
            return self.dwconv(x.transpose(1, 2).view(b, c, h, w)).flatten(2).transpose(1, 2)

    class MixFFN(nn.Module):
        def __init__(self, dim: int, hiddenDim: int):
            super().__init__()
            self.fc1 = nn.Linear(dim, hiddenDim)
            self.dwconv = DWConv(hiddenDim)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(hiddenDim, dim)

        def forward(self, x, h: int, w: int):
            return self.fc2(self.act(self.dwconv(self.fc1(x), h, w)))

    class SegFormerBlock(nn.Module):
        def __init__(self, dim: int, numHeads: int, srRatio: int):
            super().__init__()
            self.layernorm_before = nn.LayerNorm(dim)
            self.attention = EfficientAttention(dim, numHeads, srRatio)
            self.layernorm_after = nn.LayerNorm(dim)
            self.mlp = MixFFN(dim, dim * 4)

        def forward(self, x, h: int, w: int):
            x = x + self.attention(self.layernorm_before(x), h, w)
            return x + self.mlp(self.layernorm_after(x), h, w)

    class SegFormerStage(nn.Module):
        def __init__(self, inCh: int, outCh: int, patchSize: int, stride: int, numHeads: int, srRatio: int):
            super().__init__()
            self.patch_embeddings = OverlapPatchEmbeddings(patchSize, stride, inCh, outCh)
            self.blocks = nn.ModuleList([SegFormerBlock(outCh, numHeads, srRatio) for _ in range(2)])
            self.layer_norm = nn.LayerNorm(outCh)

        def forward(self, x):
            b = x.shape[0]
            x, h, w = self.patch_embeddings(x)
            for blk in self.blocks:
                x = blk(x, h, w)
            return self.layer_norm(x).reshape(b, h, w, -1).permute(0, 3, 1, 2).contiguous()

    class SegFormerEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            inChs, outChs = [3, 32, 64, 160], [32, 64, 160, 256]
            pSizes, strides, heads, srs = [7, 3, 3, 3], [4, 2, 2, 2], [1, 2, 5, 8], [8, 4, 2, 1]
            self.stages = nn.ModuleList([
                SegFormerStage(inChs[i], outChs[i], pSizes[i], strides[i], heads[i], srs[i])
                for i in range(4)
            ])

        def forward(self, x):
            hs = []
            for st in self.stages:
                x = st(x)
                hs.append(x)
            return hs

    class LinearMLP(nn.Module):
        def __init__(self, inDim: int, outDim: int):
            super().__init__()
            self.proj = nn.Linear(inDim, outDim)

        def forward(self, x):
            return self.proj(x.flatten(2).transpose(1, 2))

    class SegFormerDecodeHead(nn.Module):
        def __init__(self):
            super().__init__()
            dims = (32, 64, 160, 256)
            self.linear_projections = nn.ModuleList([LinearMLP(d, 256) for d in dims])
            self.linear_fuse = nn.Conv2d(1024, 256, kernel_size=1, bias=False)
            self.batch_norm = nn.BatchNorm2d(256)
            self.act = nn.ReLU()
            self.classifier = nn.Conv2d(256, 2, kernel_size=1)

        def forward(self, hsList):
            b = hsList[0].shape[0]
            th, tw = hsList[0].shape[-2:]
            upList = []
            for i, hs in enumerate(hsList):
                h, w = hs.shape[-2:]
                p = self.linear_projections[i](hs).permute(0, 2, 1).reshape(b, -1, h, w)
                if (h, w) != (th, tw):
                    p = F.interpolate(p, size=(th, tw), mode="bilinear", align_corners=False)
                upList.append(p)
            # HuggingFace SegformerDecodeHead concatenates reversed [stage3, stage2, stage1, stage0]!
            fused = self.act(self.batch_norm(self.linear_fuse(torch.cat(upList[::-1], dim=1))))
            return self.classifier(fused)

    class PureBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.segformer = SegFormerEncoder()
            self.decode_head = SegFormerDecodeHead()

        def forward(self, pixelValues):
            hs = self.segformer(pixelValues)
            return self.decode_head(hs), hs

    def makeGauss1d(ksize: int, sigma: float):
        ax = torch.arange(ksize, dtype=torch.float32) - (ksize - 1) / 2.0
        k = torch.exp(-(ax ** 2) / (2.0 * sigma ** 2))
        return k / k.sum()

    class DetailExtractor1px(nn.Module):
        def __init__(self):
            super().__init__()
            for name, ks, sig in [("g31", 31, 7.5), ("g9", 9, 2.2), ("g5", 5, 1.1)]:
                k = makeGauss1d(ks, sig)
                self.register_buffer(f"{name}_x", k.view(1, 1, 1, ks))
                self.register_buffer(f"{name}_y", k.view(1, 1, ks, 1))
            sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32) / 4.0
            sy = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32) / 4.0
            self.register_buffer("sobel_x", sx.view(1, 1, 3, 3))
            self.register_buffer("sobel_y", sy.view(1, 1, 3, 3))

        def _blur(self, x, kx, ky, pad):
            x = F.pad(x, (pad, pad, 0, 0), mode="reflect")
            x = F.conv2d(x, kx)
            x = F.pad(x, (0, 0, pad, pad), mode="reflect")
            return F.conv2d(x, ky)

        def forward(self, rgb01):
            rgbF = rgb01.float()
            gray = (0.299 * rgbF[:, 0:1] + 0.587 * rgbF[:, 1:2] + 0.114 * rgbF[:, 2:3]) * 255.0
            b31 = self._blur(gray, self.g31_x, self.g31_y, 15)
            b9 = self._blur(gray, self.g9_x, self.g9_y, 4)
            b5 = self._blur(gray, self.g5_x, self.g5_y, 2)
            gPad = F.pad(gray, (1, 1, 1, 1), mode="reflect")
            gx = F.conv2d(gPad, self.sobel_x)
            gy = F.conv2d(gPad, self.sobel_y)
            sobelMag = torch.sqrt(gx * gx + gy * gy + 1e-4)
            dil3 = F.max_pool2d(gray, 3, 1, 1)
            ero3 = -F.max_pool2d(-gray, 3, 1, 1)
            inCliff = (dil3 - gray).clamp(0.0, 100.0) / 35.0
            outCliff = (gray - ero3).clamp(0.0, 100.0) / 35.0
            close9 = -F.max_pool2d(-F.max_pool2d(gray, 9, 1, 4), 9, 1, 4)
            blackhat9 = (close9 - gray).clamp(0.0, 90.0) / 30.0
            dil5 = F.max_pool2d(gray, 5, 1, 2)
            ero5 = -F.max_pool2d(-gray, 5, 1, 2)
            stepEdge = (dil5 - ero5).clamp(0.0, 120.0) / 45.0
            diff31 = (gray - b31) / 45.0
            diff9 = (gray - b9) / 25.0
            diff5 = (gray - b5) / 18.0
            bevelHi = F.relu((gray - b31) - 6.0) / 28.0
            return torch.cat(
                [rgbF, diff31, diff9, diff5, gx / 35.0, gy / 35.0, sobelMag / 45.0, inCliff, outCliff, blackhat9, bevelHi, stepEdge],
                dim=1,
            )

    class DWResBlock1x(nn.Module):
        def __init__(self, ch: int, dilation: int = 1):
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, groups=ch, bias=False),
                nn.BatchNorm2d(ch),
                nn.GELU(),
                nn.Conv2d(ch, ch * 2, 1, bias=False),
                nn.BatchNorm2d(ch * 2),
                nn.GELU(),
                nn.Conv2d(ch * 2, ch, 1, bias=False),
                nn.BatchNorm2d(ch),
            )
            self.act = nn.GELU()

        def forward(self, x):
            return self.act(x + self.block(x))

    class PureFullResSegFormer1pxV5(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = PureBackbone()
            self.detail_extractor = DetailExtractor1px()
            self.proj = nn.ModuleList([nn.Conv2d(d, 32, kernel_size=1) for d in (32, 64, 160, 256)])
            self.feat_fuse = nn.Sequential(
                nn.Conv2d(128, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.GELU(),
            )
            self.detail_stem = nn.Sequential(
                nn.Conv2d(14, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.GELU(),
                DWResBlock1x(32, dilation=1),
                DWResBlock1x(32, dilation=2),
            )
            self.stage1_head = nn.Sequential(
                nn.Conv2d(65, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.GELU(),
                nn.Conv2d(32, 1, kernel_size=1),
            )
            self.snap_in = nn.Sequential(
                nn.Conv2d(48, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.GELU(),
            )
            self.snap_blocks = nn.Sequential(
                DWResBlock1x(32, dilation=1),
                DWResBlock1x(32, dilation=2),
            )
            self.snap_out = nn.Conv2d(32, 1, kernel_size=1)
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def ForwardRich(self, rgb01):
            h, w = rgb01.shape[-2:]
            logitsQ, hs = self.backbone((rgb01 - self.mean) / self.std)
            auxLogitQ = logitsQ[:, 1:2] - logitsQ[:, 0:1]
            targetHw = hs[0].shape[-2:]
            projected = [
                F.interpolate(self.proj[i](f), size=targetHw, mode="bilinear", align_corners=False)
                if f.shape[-2:] != targetHw else self.proj[i](f)
                for i, f in enumerate(hs)
            ]
            fusedQ = self.feat_fuse(torch.cat(projected, dim=1))
            upFeat = F.interpolate(fusedQ, size=(h, w), mode="bilinear", align_corners=False)
            baseLogit = F.interpolate(auxLogitQ, size=(h, w), mode="bilinear", align_corners=False)
            detailIn = self.detail_extractor(rgb01)
            detailFeat = self.detail_stem(detailIn)
            stage1Logit = baseLogit + self.stage1_head(torch.cat([baseLogit, upFeat, detailFeat], dim=1))
            s1Prob = torch.sigmoid(stage1Logit.clamp(-16.0, 16.0))
            snapFeat = self.snap_blocks(self.snap_in(torch.cat([stage1Logit, s1Prob, detailIn, detailFeat], dim=1)))
            finalLogit = stage1Logit + self.snap_out(snapFeat)
            return finalLogit, baseLogit, upFeat, snapFeat

    if not os.path.exists(ckptPath):
        raise FileNotFoundError(f"Missing V5 checkpoint: {ckptPath}")
    # Strictly read-only load into CPU memory
    with open(ckptPath, "rb") as f:
        ckpt = torch.load(f, map_location="cpu", weights_only=False)
    model = PureFullResSegFormer1pxV5()
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return torch, F, model


_CACHED_TORCH_BUNDLE = None


def _GetV5ModelBundle(ckptPath: str = DEFAULT_CKPT_PATH):
    global _CACHED_TORCH_BUNDLE
    if _CACHED_TORCH_BUNDLE is None:
        _CACHED_TORCH_BUNDLE = _BuildV5TorchModel(ckptPath)
    return _CACHED_TORCH_BUNDLE


# =============================================================================
# 2. Linear Chalk-Scratch Filter & Multi-Scale `.pt` Subtle-Spall Field Builder
# =============================================================================

def _DetectThinLinearChalkScratch(grayF32: np.ndarray, finalLogit: np.ndarray, mahalSnap: np.ndarray) -> np.ndarray:
    """
    Identifies thin straight surface chalk/pencil lines (like `x~455` in `trackA`)
    via multi-angle 19px morphological line-opening on white top-hat, gated strictly
    by low `.pt` crack activation so genuine white crack bevels are NEVER masked!
    """
    kDisk9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    topHat = cv2.morphologyEx(grayF32, cv2.MORPH_TOPHAT, kDisk9)
    brightThin = (topHat >= 6.5).astype(np.uint8)
    if not brightThin.any():
        return np.zeros(grayF32.shape, dtype=bool)

    # Directional 19px line kernels across 12 orientations (every 15 degrees)
    lineMax = np.zeros_like(brightThin)
    kLen = 19
    half = kLen // 2
    for deg in range(0, 180, 15):
        rad = math.radians(deg)
        kern = np.zeros((kLen, kLen), dtype=np.uint8)
        dx, dy = math.cos(rad) * half, math.sin(rad) * half
        cv2.line(
            kern,
            (int(round(half - dx)), int(round(half - dy))),
            (int(round(half + dx)), int(round(half + dy))),
            1,
            1,
        )
        opened = cv2.morphologyEx(brightThin, cv2.MORPH_OPEN, kern)
        lineMax = np.maximum(lineMax, opened)

    # Chalk scratch = geometrically linear bright stroke AND rejected by `.pt` crack/bevel detector!
    notNeuralCrack = (finalLogit < -3.2) & (mahalSnap < 3.2)
    chalkCore = (lineMax > 0) & notNeuralCrack
    if not chalkCore.any():
        return np.zeros(grayF32.shape, dtype=bool)
    chalkDil = cv2.dilate(chalkCore.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
    return chalkDil & (finalLogit < -2.2)


def _ComputeMultiScalePthCrop(
    rawRgb: np.ndarray,
    px0: int,
    py0: int,
    px1: int,
    py1: int,
    cacheDir: str,
    ckptPath: str = DEFAULT_CKPT_PATH,
    fastMode: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Runs multi-scale (`[0.65, 1.0]` + `1.0-hflip`, or `[0.75, 1.0]` in `fastMode`)
    local `.pt` inference on `rawRgb[py0:py1, px0:px1]` and caches results on disk.
    """
    os.makedirs(cacheDir, exist_ok=True)
    modeTag = "fast2" if fastMode else "ms3flip"
    keyStr = f"v2_{modeTag}_{px0}_{py0}_{px1}_{py1}_{rawRgb.shape[1]}x{rawRgb.shape[0]}"
    cacheFile = os.path.join(cacheDir, f"pth_{hashlib.md5(keyStr.encode()).hexdigest()[:12]}.npz")

    if os.path.exists(cacheFile):
        with np.load(cacheFile, allow_pickle=False) as d:
            return {
                "finalLogit": d["finalLogit"].astype(np.float32),
                "baseLogit": d["baseLogit"].astype(np.float32),
                "upFeat": d["upFeat"].astype(np.float32),
                "snapFeat": d["snapFeat"].astype(np.float32),
                "cached": np.array(True),
            }

    torch, F, model = _GetV5ModelBundle(ckptPath)
    crop = rawRgb[py0:py1, px0:px1]
    ch, cw = crop.shape[:2]

    # Cap internal tensor resolution if a giant >640px box is passed so CPU stays <0.9s
    maxSide = max(ch, cw)
    workScale = min(1.0, 576.0 / float(maxSide))
    wh = max(64, int(round(ch * workScale)))
    ww = max(64, int(round(cw * workScale)))
    workCrop = cv2.resize(crop, (ww, wh), interpolation=cv2.INTER_AREA) if workScale < 1.0 else crop

    ph = (32 - wh % 32) % 32
    pw = (32 - ww % 32) % 32
    cropPad = cv2.copyMakeBorder(workCrop, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
    th, tw = cropPad.shape[:2]

    inp = torch.from_numpy(cropPad).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    passes = [(0.70, False), (1.0, False)] if fastMode else [(0.65, False), (1.0, False), (1.0, True)]
    weights = [0.35, 0.65] if fastMode else [0.30, 0.35, 0.35]

    accFl = np.zeros((wh, ww), dtype=np.float32)
    accBl = np.zeros((wh, ww), dtype=np.float32)
    accUp = np.zeros((32, wh, ww), dtype=np.float32)
    accSn = np.zeros((32, wh, ww), dtype=np.float32)

    with torch.no_grad():
        for (sc, doFlip), wt in zip(passes, weights):
            sh = max(64, int(round(th * sc / 32.0)) * 32)
            sw = max(64, int(round(tw * sc / 32.0)) * 32)
            xSc = F.interpolate(inp, size=(sh, sw), mode="bilinear", align_corners=False) if (sh, sw) != (th, tw) else inp
            if doFlip:
                xSc = torch.flip(xSc, dims=[3])
            fl, bl, upF, snF = model.ForwardRich(xSc)
            if doFlip:
                fl = torch.flip(fl, dims=[3])
                bl = torch.flip(bl, dims=[3])
                upF = torch.flip(upF, dims=[3])
                snF = torch.flip(snF, dims=[3])
            if (sh, sw) != (th, tw):
                fl = F.interpolate(fl, size=(th, tw), mode="bilinear", align_corners=False)
                bl = F.interpolate(bl, size=(th, tw), mode="bilinear", align_corners=False)
                upF = F.interpolate(upF, size=(th, tw), mode="bilinear", align_corners=False)
                snF = F.interpolate(snF, size=(th, tw), mode="bilinear", align_corners=False)
            accFl += wt * fl[0, 0, :wh, :ww].numpy()
            accBl += wt * bl[0, 0, :wh, :ww].numpy()
            accUp += wt * upF[0, :, :wh, :ww].numpy()
            accSn += wt * snF[0, :, :wh, :ww].numpy()

    if workScale < 1.0:
        accFl = cv2.resize(accFl, (cw, ch), interpolation=cv2.INTER_LINEAR)
        accBl = cv2.resize(accBl, (cw, ch), interpolation=cv2.INTER_LINEAR)
        upRes = np.empty((32, ch, cw), dtype=np.float32)
        snRes = np.empty((32, ch, cw), dtype=np.float32)
        for cIdx in range(32):
            upRes[cIdx] = cv2.resize(accUp[cIdx], (cw, ch), interpolation=cv2.INTER_LINEAR)
            snRes[cIdx] = cv2.resize(accSn[cIdx], (cw, ch), interpolation=cv2.INTER_LINEAR)
        accUp, accSn = upRes, snRes

    np.savez_compressed(
        cacheFile,
        finalLogit=accFl.astype(np.float16),
        baseLogit=accBl.astype(np.float16),
        upFeat=accUp.astype(np.float16),
        snapFeat=accSn.astype(np.float16),
    )
    return {
        "finalLogit": accFl,
        "baseLogit": accBl,
        "upFeat": accUp,
        "snapFeat": accSn,
        "cached": np.array(False),
    }


def _BuildCalibratedSpallFields(
    rgbSub: np.ndarray,
    initFgSub: np.ndarray,
    pthData: Dict[str, np.ndarray],
    spallSens: float = 1.0,
) -> Dict[str, np.ndarray]:
    """
    Combines multi-scale `.pt` logits, `1x` semantic/boundary Mahalanobis anomaly,
    trimmed local slab luminance (`muSlab`), chalk-masked texture roughness, and
    multi-cue `1px` edge strength (`gradJoint`).
    """
    gray = cv2.cvtColor(rgbSub, cv2.COLOR_RGB2GRAY).astype(np.float32)
    fLogit = pthData["finalLogit"]
    bLogit = pthData["baseLogit"]
    upFeat = pthData["upFeat"]
    snapFeat = pthData["snapFeat"]

    fgU8 = initFgSub.astype(np.uint8)
    dOut = cv2.distanceTransform(1 - fgU8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dIn = cv2.distanceTransform(fgU8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

    # Preliminary clean slab reference (`16..58 px` outside initFg with strongly negative logit)
    prelimRef = (~initFgSub) & (dOut >= 14.0) & (dOut <= 60.0) & (fLogit <= -4.5)
    if int(prelimRef.sum()) < 80:
        prelimRef = (~initFgSub) & (dOut >= 6.0) & (fLogit <= -2.5)
    if int(prelimRef.sum()) < 20:
        prelimRef = ~initFgSub if (~initFgSub).any() else np.ones_like(initFgSub)

    # Compute initial snapFeat Mahalanobis distance for chalk scratch rejection
    snMed0 = np.median(snapFeat[:, prelimRef], axis=1)[:, None, None]
    snStd0 = (np.std(snapFeat[:, prelimRef], axis=1) + 1e-2)[:, None, None]
    mahalSnap0 = np.sqrt(np.mean(((snapFeat - snMed0) / snStd0) ** 2, axis=0))

    isChalk = _DetectThinLinearChalkScratch(gray, fLogit, mahalSnap0)
    cleanSlabRef = prelimRef & (~isChalk)
    if int(cleanSlabRef.sum()) < 40:
        cleanSlabRef = prelimRef

    # Recompute clean Mahalanobis + Cosine distances on both 32ch `upFeat` and 32ch `snapFeat`
    upMed = np.median(upFeat[:, cleanSlabRef], axis=1)[:, None, None]
    upStd = np.maximum(np.std(upFeat[:, cleanSlabRef], axis=1), 0.04)[:, None, None]
    mahalUp = np.sqrt(np.mean(((upFeat - upMed) / upStd) ** 2, axis=0)).astype(np.float32)

    snMed = np.median(snapFeat[:, cleanSlabRef], axis=1)[:, None, None]
    snStd = np.maximum(np.std(snapFeat[:, cleanSlabRef], axis=1), 0.04)[:, None, None]
    mahalSnap = np.sqrt(np.mean(((snapFeat - snMed) / snStd) ** 2, axis=0)).astype(np.float32)

    # Local spatially varying concrete slab luminance `muSlab` (separately accurate on stone islands & outer slab!)
    slabGrayMed = float(np.median(gray[cleanSlabRef]))
    loG, hiG = slabGrayMed - 28.0, slabGrayMed + 11.0
    # Include stone-island cores (`dOut >= 8`) AND outer slab (`dOut >= 14`) where `.pt` confirms intact concrete!
    intactConcrete = (~initFgSub) & (dOut >= 8.0) & (fLogit <= -4.8) & (mahalSnap <= 2.2) & (~isChalk) & (gray >= loG) & (gray <= hiG)
    refW = intactConcrete.astype(np.float32)
    wBlur = cv2.GaussianBlur(refW, (0, 0), sigmaX=14.0)
    gBlur = cv2.GaussianBlur(gray * refW, (0, 0), sigmaX=14.0)
    muSlab = np.where(wBlur > 1e-3, gBlur / np.maximum(wBlur, 1e-4), slabGrayMed).astype(np.float32)
    conf = np.clip(wBlur / 0.06, 0.0, 1.0)
    muSlab = (conf * muSlab + (1.0 - conf) * slabGrayMed).astype(np.float32)

    # Chalk-inpainted grayscale for clean texture roughness & bevel contrast
    if isChalk.any():
        chalkMaskU8 = cv2.dilate(isChalk.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) * 255
        grayClean = cv2.inpaint(np.clip(gray, 0, 255).astype(np.uint8), chalkMaskU8, 3, cv2.INPAINT_TELEA).astype(np.float32)
    else:
        grayClean = gray

    dLuma = grayClean - muSlab  # Positive = bright white bevel, Negative = dark crack/shadow

    locMean = cv2.GaussianBlur(grayClean, (0, 0), sigmaX=2.2)
    rough = np.sqrt(np.maximum(cv2.GaussianBlur((grayClean - locMean) ** 2, (0, 0), sigmaX=2.8), 0.0)).astype(np.float32)

    # Slab baseline percentiles for self-calibrating subtle-spall fusion
    flBg = float(np.percentile(fLogit[cleanSlabRef], 78))
    blBg = float(np.percentile(bLogit[cleanSlabRef], 78))
    snBg = float(np.percentile(mahalSnap[cleanSlabRef], 82))
    upBg = float(np.percentile(mahalUp[cleanSlabRef], 82))
    rgBg = float(np.median(rough[cleanSlabRef]))

    sens = float(np.clip(spallSens, 0.4, 2.2))
    # Shift thresholds slightly lower when sens > 1.0 to capture fainter peripheral spall shelves
    sensShift = 0.28 * (sens - 1.0)

    zFl = np.clip((fLogit - (flBg + 2.15 - 1.1 * sensShift)) / 3.0, -1.3, 3.2)
    zBl = np.clip((bLogit - (blBg + 1.65 - 0.9 * sensShift)) / 2.4, -1.1, 2.6)
    zSn = np.clip((mahalSnap - (snBg + 1.25 - 0.7 * sensShift)) / 2.4, -0.9, 3.0)
    zUp = np.clip((mahalUp - (upBg + 1.30 - 0.7 * sensShift)) / 2.3, -0.9, 2.4)
    zRg = np.clip((rough - (rgBg + 0.85)) / 1.8, -0.5, 1.8)

    spallScore = (0.33 * zFl + 0.21 * zBl + 0.25 * zSn + 0.13 * zUp + 0.08 * zRg + sensShift).astype(np.float32)
    # Suppress isolated chalk lines strictly outside core crack
    spallScore = np.where(isChalk & (fLogit < -2.5), np.minimum(spallScore, -0.65), spallScore)

    # Multi-channel RGB + Neural 1px Edge Cliff Map (drives both Graph-Cut step snapping & Livewire!)
    rgbF = rgbSub.astype(np.float32)
    gxR = cv2.Sobel(rgbF, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gyR = cv2.Sobel(rgbF, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    gradRgb = np.sqrt(np.sum(gxR * gxR + gyR * gyR, axis=2))
    gradRgb = np.where(isChalk, gradRgb * 0.15, gradRgb)

    gxFl = cv2.Sobel(fLogit, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gyFl = cv2.Sobel(fLogit, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    gradLogit = np.hypot(gxFl, gyFl)

    gxSn = cv2.Sobel(mahalSnap, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gySn = cv2.Sobel(mahalSnap, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    gradSnap = np.hypot(gxSn, gySn)

    edgeStrength = (gradRgb / 14.0 + 0.85 * gradLogit + 0.65 * gradSnap).astype(np.float32)

    return {
        "gray": gray,
        "grayClean": grayClean,
        "muSlab": muSlab,
        "dLuma": dLuma,
        "rough": rough,
        "isChalk": isChalk,
        "fLogit": fLogit,
        "bLogit": bLogit,
        "mahalUp": mahalUp,
        "mahalSnap": mahalSnap,
        "spallScore": spallScore,
        "edgeStrength": edgeStrength,
        "dOut": dOut,
        "dIn": dIn,
    }


def _ColorizeSpallFusionCrop(rawCrop: np.ndarray, fields: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Visualizes `.pt` Subtle-Spall Fusion Score `spallScore` with crisp iso-contours:
      - `spallScore >= 0.9` : Hot Magenta/Red (Core Crack & Strong White Bevel)
      - `0.0 .. 0.9`        : Bright Gold/Amber (Subtle Spall Shelf `周围不明显的剥落`!)
      - `-0.35 .. 0.0`      : Cyan transition rim
      - `spallScore == 0.0` : Crisp 1px Neon-Green Iso-Contour (`GT=1` snap target!)
      - `isChalk == True`   : Faint violet hatch showing masked-out chalk scratch
    """
    sc = fields["spallScore"]
    base = rawCrop.astype(np.float32) * 0.36
    heat = np.zeros_like(base)

    mCyan = (sc >= -0.35) & (sc < 0.0)
    u0 = np.clip((sc + 0.35) / 0.35, 0.0, 1.0)
    heat[:, :, 0] = np.where(mCyan, 20.0, heat[:, :, 0])
    heat[:, :, 1] = np.where(mCyan, 150.0 + 70.0 * u0, heat[:, :, 1])
    heat[:, :, 2] = np.where(mCyan, 210.0 + 45.0 * u0, heat[:, :, 2])

    mShelf = (sc >= 0.0) & (sc < 0.95)
    u1 = np.clip(sc / 0.95, 0.0, 1.0)
    heat[:, :, 0] = np.where(mShelf, 245.0 + 10.0 * u1, heat[:, :, 0])
    heat[:, :, 1] = np.where(mShelf, 215.0 - 75.0 * u1, heat[:, :, 1])
    heat[:, :, 2] = np.where(mShelf, 35.0, heat[:, :, 2])

    mCore = sc >= 0.95
    u2 = np.clip((sc - 0.95) / 1.5, 0.0, 1.0)
    heat[:, :, 0] = np.where(mCore, 255.0, heat[:, :, 0])
    heat[:, :, 1] = np.where(mCore, 45.0 + 150.0 * u2, heat[:, :, 1])
    heat[:, :, 2] = np.where(mCore, 125.0 + 120.0 * u2, heat[:, :, 2])

    alpha = np.where(sc < -0.35, 0.0, np.clip(0.55 + 0.25 * (sc + 0.35), 0.50, 0.88))[..., None]
    vis = np.clip(base * (1.0 - alpha) + heat * alpha, 0, 255).astype(np.uint8)

    # Draw 1px Neon-Green zero-level iso-contour (`spallScore >= 0` outer boundary)
    posMask = (sc >= 0.0).astype(np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    iso0 = (cv2.dilate(posMask, k3, iterations=1) > 0) & (posMask == 0)
    vis[iso0] = (0, 255, 110)
    return vis


# =============================================================================
# 3. CrackStudioSessionV2 (`pth-inspect`, `pth-scan`, `pth-snap-spall`, `livewire-poly`)
# =============================================================================

class CrackStudioSessionV2(CrackStudioSession):
    """Extends `CrackStudioSession` with `.pt`-guided wide-band spall snapping & Livewire."""

    _SimpleLut: np.ndarray = _BuildSimplePointLut256()

    def __init__(self, sessionDir: str, ckptPath: str = DEFAULT_CKPT_PATH):
        super().__init__(sessionDir)
        self.CkptPath = ckptPath
        self._CacheV2Dir = os.path.join(self.SessionDir, ".cache_v2")
        os.makedirs(self._CacheV2Dir, exist_ok=True)

    def _PreparePaddedSubproblem(
        self,
        bx0: int,
        by0: int,
        bx1: int,
        by1: int,
        padPx: int = 56,
        spallSens: float = 1.0,
        fastMode: bool = False,
    ) -> Tuple[Tuple[int, int, int, int], Dict[str, np.ndarray]]:
        px0, py0 = max(0, bx0 - padPx), max(0, by0 - padPx)
        px1, py1 = min(self.Width, bx1 + padPx), min(self.Height, by1 + padPx)
        pthData = _ComputeMultiScalePthCrop(
            self.RawRgb,
            px0,
            py0,
            px1,
            py1,
            self._CacheV2Dir,
            ckptPath=self.CkptPath,
            fastMode=fastMode,
        )
        initFgSub = self.MaskU8[py0:py1, px0:px1] > 127
        fields = _BuildCalibratedSpallFields(self.RawRgb[py0:py1, px0:px1], initFgSub, pthData, spallSens=spallSens)
        fields["cached"] = bool(pthData["cached"])
        return (px0, py0, px1, py1), fields

    def PthInspectBox(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        zoomFactor: int = 5,
        spallSens: float = 1.0,
    ) -> Dict:
        """
        Renders `5x/6x` `INTER_NEAREST` rulered panels:
          `RAW RGB | CURRENT 1px #FF0000/#0000FF | .PT MULTI-SCALE LOGIT+FEATURE SUBTLE-SPALL MAP`
        """
        t0 = time.perf_counter()
        bx0, by0, bx1, by1 = _ParseBox(f"{x1},{y1},{x2},{y2}", self.Width, self.Height)
        (px0, py0, px1, py1), fields = self._PreparePaddedSubproblem(bx0, by0, bx1, by1, padPx=56, spallSens=spallSens)

        ox0, oy0 = bx0 - px0, by0 - py0
        ox1, oy1 = bx1 - px0, by1 - py0
        cropFields = {k: (v[oy0:oy1, ox0:ox1] if isinstance(v, np.ndarray) else v) for k, v in fields.items()}

        padRing = 220
        rx0, ry0 = max(0, bx0 - padRing), max(0, by0 - padRing)
        rx1, ry1 = min(self.Width, bx1 + padRing), min(self.Height, by1 + padRing)
        redSub, blueSub, _, _ = _ComputeGlobalRings(self.MaskU8[ry0:ry1, rx0:rx1])
        redC = redSub[by0 - ry0:by1 - ry0, bx0 - rx0:bx1 - rx0]
        blueC = blueSub[by0 - ry0:by1 - ry0, bx0 - rx0:bx1 - rx0]

        rawC = self.RawRgb[by0:by1, bx0:bx1]
        mskC = self.MaskU8[by0:by1, bx0:bx1] > 127
        visC = _ComposeVisCrop(rawC, redC, blueC)
        spallVis = _ColorizeSpallFusionCrop(rawC, cropFields)

        unmarkedSpall = (~mskC) & (cropFields["spallScore"] >= 0.0) & (cropFields["dOut"] <= 34.0)
        relWhiteLeak = (redC | blueC) & (~mskC) & (cropFields["dLuma"] >= 5.0) & (~cropFields["isChalk"])

        outPng = os.path.join(self.RenderDir, f"pth_inspect_{bx0}_{by0}_{bx1}_{by1}.png")
        banner = (
            f"PTH-INSPECT --box {bx0},{by0},{bx1},{by1} | "
            f"UnmarkedSpall={int(unmarkedSpall.sum())}px | RelWhiteLeak={int(relWhiteLeak.sum())}px | GreenLine=SpallIso0"
        )
        _RenderTriptychCard(
            (rawC, "RAW RGB (with 10/20px Rulers)", True),
            (visC, "CURRENT 1px (#FF0000 / #0000FF)", False),
            (spallVis, ".PT LOGIT+FEAT SPALL (Gold=Shelf, Green=Iso0)", True),
            bx0,
            by0,
            zoomFactor,
            banner,
            outPng,
        )

        return {
            "pth_inspect_png": outPng,
            "box": [bx0, by0, bx1, by1],
            "pth_cached": fields["cached"],
            "slab_luma_med": round(float(np.median(cropFields["muSlab"])), 1),
            "unmarked_subtle_spall_px": int(unmarkedSpall.sum()),
            "rel_white_bevel_leak_px": int(relWhiteLeak.sum()),
            "chalk_scratch_masked_px": int(cropFields["isChalk"].sum()),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def PthScanSession(self, topK: int = 8, zoomFactor: int = 4) -> Dict:
        """
        Scans active crack corridor tiles across the session using local `best_1px_v5.pt`
        to discover subtle peripheral spall shelves (`周围不明显的剥落`), relative white-bevel
        leaks, and noisy `#0000FF` stone-island rims.
        """
        t0 = time.perf_counter()
        fg = self.MaskU8 > 127
        ysFg, xsFg = np.where(fg)
        if len(ysFg) == 0:
            return {"rois": [], "elapsed_ms": 0.0}

        xMin, xMax = max(0, int(xsFg.min()) - 48), min(self.Width, int(xsFg.max()) + 48)
        yMin, yMax = max(0, int(ysFg.min()) - 48), min(self.Height, int(ysFg.max()) + 48)

        # Cover active crack corridor with overlapping 512x512 windows (only tiles containing crack!)
        tileSz, stride = 512, 416
        tyList = list(range(yMin, max(yMin + 1, yMax - tileSz + stride), stride))
        txList = list(range(xMin, max(xMin + 1, xMax - tileSz + stride), stride))

        redRing, blueRing, _, _ = _ComputeGlobalRings(self.MaskU8)
        candidates: List[Dict] = []

        for ty0 in tyList:
            ty1 = min(self.Height, ty0 + tileSz)
            ty0 = max(0, ty1 - min(tileSz, self.Height))
            for tx0 in txList:
                tx1 = min(self.Width, tx0 + tileSz)
                tx0 = max(0, tx1 - min(tileSz, self.Width))
                subFg = fg[ty0:ty1, tx0:tx1]
                if int(subFg.sum()) < 80:
                    continue

                pthData = _ComputeMultiScalePthCrop(
                    self.RawRgb, tx0, ty0, tx1, ty1, self._CacheV2Dir, ckptPath=self.CkptPath, fastMode=True
                )
                fields = _BuildCalibratedSpallFields(self.RawRgb[ty0:ty1, tx0:tx1], subFg, pthData, spallSens=1.0)
                sc = fields["spallScore"]
                dOut = fields["dOut"]
                dIn = fields["dIn"]
                dLuma = fields["dLuma"]
                isChalk = fields["isChalk"]

                subRed = redRing[ty0:ty1, tx0:tx1] & (~subFg)
                subBlue = blueRing[ty0:ty1, tx0:tx1]

                # Anomaly mask: subtle spall shelf outside mask OR relative white bevel leak OR over-enclosed stone bump
                missedShelf = (~subFg) & (dOut <= 32.0) & ((sc >= 0.08) | ((dOut <= 6.0) & (dLuma >= 5.5) & (~isChalk)))
                overBump = subFg & (dIn <= 8.0) & (sc <= -0.42) & (dLuma >= -6.0) & (dLuma <= 5.0)
                anom = cv2.dilate((missedShelf | overBump).astype(np.uint8), np.ones((15, 15), np.uint8), iterations=1)
                nl, lab, st, _ = cv2.connectedComponentsWithStats(anom, connectivity=8)
                for ci in range(1, nl):
                    cx0, cy0, cw, ch, _ = st[ci].tolist()
                    mS = int(missedShelf[cy0:cy0 + ch, cx0:cx0 + cw].sum())
                    oB = int(overBump[cy0:cy0 + ch, cx0:cx0 + cw].sum())
                    wL = int(((subRed | subBlue)[cy0:cy0 + ch, cx0:cx0 + cw] & (dLuma[cy0:cy0 + ch, cx0:cx0 + cw] >= 5.0)).sum())
                    if mS + oB < 45 and wL < 8:
                        continue
                    padB = 42
                    bx0 = max(0, tx0 + cx0 - padB)
                    by0 = max(0, ty0 + cy0 - padB)
                    bx1 = min(self.Width, tx0 + cx0 + cw + padB)
                    by1 = min(self.Height, ty0 + cy0 + ch + padB)
                    if bx1 - bx0 > 280:
                        midX = (bx0 + bx1) // 2
                        bx0, bx1 = max(0, midX - 140), min(self.Width, midX + 140)
                    if by1 - by0 > 260:
                        midY = (by0 + by1) // 2
                        by0, by1 = max(0, midY - 130), min(self.Height, midY + 130)

                    score = mS * 2.2 + wL * 9.0 + oB * 1.8
                    candidates.append({
                        "score": round(float(score), 1),
                        "box": [int(bx0), int(by0), int(bx1), int(by1)],
                        "missed_spall_px": mS,
                        "rel_white_leak_px": wL,
                        "stone_bump_px": oB,
                        "recommended_cmd": f"pth-snap-spall --box {int(bx0)},{int(by0)},{int(bx1)},{int(by1)}",
                    })

        # NMS deduplication
        candidates.sort(key=lambda c: -c["score"])
        selected: List[Dict] = []
        for cand in candidates:
            ax0, ay0, ax1, ay1 = cand["box"]
            dup = False
            for sel in selected:
                sx0, sy0, sx1, sy1 = sel["box"]
                ix0, iy0 = max(ax0, sx0), max(ay0, sy0)
                ix1, iy1 = min(ax1, sx1), min(ay1, sy1)
                if ix1 > ix0 and iy1 > iy0:
                    inter = float((ix1 - ix0) * (iy1 - iy0))
                    union = float((ax1 - ax0) * (ay1 - ay0) + (sx1 - sx0) * (sy1 - sy0) - inter)
                    if inter / max(union, 1.0) > 0.30:
                        dup = True
                        break
            if not dup:
                selected.append(cand)
            if len(selected) >= topK:
                break

        for idx, roi in enumerate(selected, start=1):
            bx0, by0, bx1, by1 = roi["box"]
            ins = self.PthInspectBox(bx0, by0, bx1, by1, zoomFactor=zoomFactor)
            roi["id"] = idx
            roi["card_png"] = ins["pth_inspect_png"]

        rep = {
            "session": self.SessionDir,
            "scanned_rois": selected,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        with open(os.path.join(self.RenderDir, "pth_scan_report.json"), "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
        return rep

    def PthSnapSpall(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        maxExpand: float = 32.0,
        spallSens: float = 1.0,
    ) -> Dict:
        """
        Wide-Band (`[-10 px, +maxExpand px]`) Pixel-Exact s-t Graph-Cut Spall & Rim Snapper:
          1) Captures subtle peripheral spall shelves (`周围不明显的剥落`) up to `maxExpand` px
             using calibrated `.pt` multi-scale logit + `1x` feature Mahalanobis + mortar roughness.
          2) Locks 100% of relative white/pale bevels (`luma - muSlab >= +5.0` non-chalk) so
             zero white bevel pixels sit on `#FF0000` or `#0000FF`.
          3) Retracts up to `10 px` inward to slice off noisy `#0000FF` stone-island bumps and
             flat-grey slab leaks, snapping both `#FF0000` and `#0000FF` onto exact `1px` cliffs.
        """
        bx0, by0, bx1, by1 = _ParseBox(f"{x1},{y1},{x2},{y2}", self.Width, self.Height)
        inBandPx = 10.0
        outBandPx = float(np.clip(maxExpand, 4.0, 48.0))
        sens = float(np.clip(spallSens, 0.4, 2.2))

        pad = int(math.ceil(outBandPx)) + 28
        (px0, py0, px1, py1), fields = self._PreparePaddedSubproblem(bx0, by0, bx1, by1, padPx=pad, spallSens=sens)

        subH, subW = py1 - py0, px1 - px0
        initFg = self.MaskU8[py0:py1, px0:px1] > 127
        if not initFg.any():
            return self.InspectBox(bx0, by0, bx1, by1, zoomFactor=4)

        gray = fields["grayClean"]
        muSlab = fields["muSlab"]
        dLuma = fields["dLuma"]
        isChalk = fields["isChalk"]
        fLogit = fields["fLogit"]
        mahalSnap = fields["mahalSnap"]
        spallScore = fields["spallScore"]
        edgeStrength = fields["edgeStrength"]
        dOut = fields["dOut"]
        dIn = fields["dIn"]

        k3 = np.ones((3, 3), dtype=np.uint8)
        k5 = np.ones((5, 5), dtype=np.uint8)

        # 1. Identify True Relative White/Pale Bevels (`dLuma >= +5.0` connected to fracture/spall, non-chalk!)
        coreSeed = (initFg & (spallScore > -0.25)) | (fLogit >= -1.5) | (dLuma <= -16.0)
        nearCore6 = cv2.dilate(coreSeed.astype(np.uint8), np.ones((11, 11), np.uint8), iterations=1) > 0
        # Propagate relative white bevel (`dLuma >= +4.8`) outward up to 10px from coreSeed as long as non-chalk!
        relWhiteCand = (dLuma >= max(4.2, 5.2 - 0.8 * (sens - 1.0))) & (~isChalk) & ((spallScore >= -0.55) | nearCore6)
        relWhiteGrow = coreSeed.copy()
        for _ in range(9):
            nxt = (cv2.dilate(relWhiteGrow.astype(np.uint8), k3, iterations=1) > 0) & relWhiteCand
            if np.array_equal(nxt | relWhiteGrow, relWhiteGrow):
                break
            relWhiteGrow |= nxt
        isRelWhiteBevel = relWhiteGrow & (dLuma >= max(4.2, 5.0 - 0.8 * (sens - 1.0))) & (~isChalk)

        # 2. Identify Subtle Spall Shelf (`spallScore >= 0.0` geodestically connected to coreSeed within outBandPx!)
        shelfCand = (spallScore >= -0.04) & (~isChalk) & (dOut <= outBandPx)
        shelfGrow = (coreSeed | isRelWhiteBevel).copy()
        maxIters = int(math.ceil(outBandPx)) + 4
        for _ in range(maxIters):
            nxt = (cv2.dilate(shelfGrow.astype(np.uint8), k3, iterations=1) > 0) & shelfCand
            if np.array_equal(nxt | shelfGrow, shelfGrow):
                break
            shelfGrow |= nxt
        isConnectedSpall = shelfGrow & (~coreSeed) & (~isRelWhiteBevel)

        # 3. Identify Inward Over-Enclosed Intact Stone/Slab Bumps (`[-10px, 0]` where `.pt` says clean concrete!)
        #    Must be near an interior dark/white cliff so genuine lit deep crater centers aren't hollowed out
        trueCliffPix = (dLuma <= -15.0) | isRelWhiteBevel | (fLogit >= 0.8)
        nearTrueCliff = cv2.dilate((initFg & trueCliffPix).astype(np.uint8), np.ones((17, 17), np.uint8), iterations=1) > 0
        isIntactBumpInMask = (
            initFg
            & (dIn <= inBandPx)
            & (~isRelWhiteBevel)
            & (dLuma > -12.0)
            & (spallScore <= -0.22)
            & nearTrueCliff
        )

        # 4. Construct Wide-Band `[-inBandPx, +outBandPx]` Directed 8-Connected s-t Graph-Cut
        #    Restrict active free band to user's target box `[bx0..bx1, by0..by1]` (padded 2px inside)
        #    while clamping outside-box pixels to `initFg` for 100% seamless box stitching!
        inUserBox = np.zeros((subH, subW), dtype=bool)
        inUserBox[by0 - py0:by1 - py0, bx0 - px0:bx1 - px0] = True

        bandMask = inUserBox & (dIn <= inBandPx) & (dOut <= outBandPx)
        bandYs, bandXs = np.where(bandMask)
        numBand = len(bandYs)
        if numBand == 0:
            return self.PthInspectBox(bx0, by0, bx1, by1, zoomFactor=5, spallSens=sens)

        nodeIdxMap = np.full((subH, subW), -1, dtype=np.int32)
        nodeIdxMap[bandYs, bandXs] = np.arange(1, numBand + 1, dtype=np.int32)
        srcNode = 0
        sinkNode = numBand + 1
        totalNodes = numBand + 2

        bInit = initFg[bandYs, bandXs]
        bDLuma = dLuma[bandYs, bandXs]
        bScore = spallScore[bandYs, bandXs]
        bLogit = fLogit[bandYs, bandXs]
        bWhite = isRelWhiteBevel[bandYs, bandXs]
        bShelf = isConnectedSpall[bandYs, bandXs]
        bBump = isIntactBumpInMask[bandYs, bandXs]
        bChalk = isChalk[bandYs, bandXs]
        bDOut = dOut[bandYs, bandXs]
        bDIn = dIn[bandYs, bandXs]

        srcCap = np.zeros(numBand, dtype=np.float32)
        sinkCap = np.zeros(numBand, dtype=np.float32)

        # (a) Strong Source on dark crack fissure & verified relative white bevel
        isDark = (bDLuma <= -15.0) & (~bChalk)
        srcCap += np.where(isDark, 34.0 + np.clip((-bDLuma - 15.0) * 1.3, 0.0, 45.0), 0.0)
        srcCap += np.where(bWhite, 30.0 + np.clip(bDLuma * 1.6, 4.0, 42.0), 0.0)

        # (b) Connected subtle spall shelf (`spallScore >= 0`): smooth proportional Source pull
        shelfPull = np.clip((bScore + 0.06) * 22.0, 2.5, 32.0)
        srcCap += np.where(bShelf & (~bWhite) & (~isDark), shelfPull, 0.0)

        # (c) Gentle inertia inside initFg ONLY when spallScore > -0.22 (so stone bumps retract cleanly!)
        keepInit = bInit & (~bBump) & (~isDark) & (~bWhite) & (bScore > -0.22)
        srcCap += np.where(keepInit, 5.5 + np.clip(bScore * 12.0, 0.0, 20.0), 0.0)

        # (d) Strong Sink on clean outer concrete (`spallScore < 0`, non-white-bevel) & stone-island bumps!
        cleanOuter = (~bWhite) & (~isDark) & (~bShelf) & ((~bInit) | bBump)
        negStrength = np.clip((-bScore) * 24.0, 3.0, 38.0)
        distTaper = np.where(~bInit, 0.35 * np.maximum(0.0, bDOut - 6.0), 0.0)
        sinkCap += np.where(cleanOuter, 6.5 + negStrength + distTaper, 0.0)
        sinkCap += np.where(bChalk & (bLogit < -2.2), 45.0, 0.0)

        # (e) Hard boundary clamps where bandMask touches fixed pixels outside bandMask!
        fixedFg = initFg & (~bandMask)
        fixedBg = (~initFg) & (~bandMask)
        touchFixedFg = (cv2.dilate(fixedFg.astype(np.uint8), k3, iterations=1) > 0)[bandYs, bandXs]
        touchFixedBg = (cv2.dilate(fixedBg.astype(np.uint8), k3, iterations=1) > 0)[bandYs, bandXs]

        # Do not clamp box border to fixedBg if user's box edge cuts right across a white bevel / spall shelf!
        onUserBoxEdge = np.zeros((subH, subW), dtype=bool)
        uy0, uy1 = by0 - py0, by1 - py0
        ux0, ux1 = bx0 - px0, bx1 - px0
        onUserBoxEdge[uy0, ux0:ux1] = True
        onUserBoxEdge[uy1 - 1, ux0:ux1] = True
        onUserBoxEdge[uy0:uy1, ux0] = True
        onUserBoxEdge[uy0:uy1, ux1 - 1] = True
        bOnBoxEdge = onUserBoxEdge[bandYs, bandXs]

        srcCap += np.where(touchFixedFg & (~bBump), 220.0, 0.0)
        sinkCap += np.where(touchFixedBg & (~bOnBoxEdge) & (~bWhite) & (~bShelf), 220.0, 0.0)

        edgeRows: List[np.ndarray] = [
            np.full(numBand, srcNode, dtype=np.int32),
            np.arange(1, numBand + 1, dtype=np.int32),
        ]
        edgeCols: List[np.ndarray] = [
            np.arange(1, numBand + 1, dtype=np.int32),
            np.full(numBand, sinkNode, dtype=np.int32),
        ]
        edgeCaps: List[np.ndarray] = [srcCap, sinkCap]

        # 5. Directed 8-Connected Pairwise Cut Capacities (`Cauchy-Crofton Smoothness + 1px Cliff Snap + White Barrier`)
        perimWeight = 21.0
        halfDirs = [
            (0, 1, 1.0),
            (1, 0, 1.0),
            (1, 1, 1.0 / math.sqrt(2.0)),
            (1, -1, 1.0 / math.sqrt(2.0)),
        ]
        for dy, dx, crofton in halfDirs:
            y0, y1 = max(0, -dy), min(subH, subH - dy)
            x0, x1 = max(0, -dx), min(subW, subW - dx)
            uMap = nodeIdxMap[y0:y1, x0:x1]
            vMap = nodeIdxMap[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            valid = (uMap > 0) & (vMap > 0)
            if not valid.any():
                continue

            pyU, pxU = np.where(valid)
            pyU += y0
            pxU += x0
            pyV, pxV = pyU + dy, pxU + dx
            uNodes = nodeIdxMap[pyU, pxU]
            vNodes = nodeIdxMap[pyV, pxV]
            baseP = perimWeight * crofton

            for aY, aX, bY, bX, aNode, bNode in [
                (pyU, pxU, pyV, pxV, uNodes, vNodes),
                (pyV, pxV, pyU, pxU, vNodes, uNodes),
            ]:
                # Cost of cutting a (GT=1 inside) -> b (GT=0 outside ring)
                dlA, dlB = dLuma[aY, aX], dLuma[bY, bX]
                scA, scB = spallScore[aY, aX], spallScore[bY, bX]
                edg = 0.5 * (edgeStrength[aY, aX] + edgeStrength[bY, bX])
                whiteB = isRelWhiteBevel[bY, bX]
                whiteA = isRelWhiteBevel[aY, aX]

                # Reward placing cut where b is clean intact slab (`|dlB| <= 8` & `scB < 0`) AND (a -> b) has strong step!
                bLooksCleanSlab = np.clip(1.0 - np.maximum(0.0, scB + 0.15) * 1.4, 0.15, 1.0) * np.clip(1.0 - np.maximum(0.0, dlB - 3.5) / 6.0, 0.05, 1.0)
                whiteStep = np.where(whiteA | (dlA >= 4.5), np.clip(dlA - dlB, 0.0, 35.0) * 1.35, 0.0)
                darkStep = np.where(dlA <= -10.0, np.clip(dlB - dlA, 0.0, 50.0) * 0.85, 0.0)
                spallDrop = np.clip((scA - scB) * 14.0, 0.0, 26.0) + edg * 5.5

                totalStep = np.maximum(np.maximum(whiteStep, darkStep), spallDrop) * bLooksCleanSlab
                wCut = baseP * np.exp(-totalStep / 15.0)
                wCut = np.maximum(wCut, 0.14 * baseP)

                # Hard White-Bevel Leak Barrier: NEVER leave a relative white bevel pixel `b` on `#FF0000` or `#0000FF`!
                wCut = np.where(whiteB, wCut + 58.0 * crofton, wCut)

                edgeRows.append(aNode)
                edgeCols.append(bNode)
                edgeCaps.append(wCut.astype(np.float32))

        allRows = np.concatenate(edgeRows)
        allCols = np.concatenate(edgeCols)
        allCaps = np.maximum(np.round(np.concatenate(edgeCaps) * 32.0), 1.0).astype(np.int32)
        flowGraph = csr_matrix((allCaps, (allRows, allCols)), shape=(totalNodes, totalNodes))
        flowRes = maximum_flow(flowGraph, srcNode, sinkNode)

        residual = flowGraph - flowRes.flow
        residual.eliminate_zeros()
        reached = breadth_first_order(residual, i_start=srcNode, directed=True, return_predecessors=False)
        inSrc = np.zeros(totalNodes, dtype=bool)
        inSrc[reached] = True

        gcSub = initFg.copy()
        gcSub[bandYs, bandXs] = inSrc[1:numBand + 1]

        # 6. Project onto `(8, 4)` Digital Homotopy Manifold so 0 fake pinholes or broken cracks occur!
        #    First clean any <45px interior pinholes in initFg inside sub-crop
        refSub = self._FillNewlyCreatedTinyHoles(np.ones_like(initFg, dtype=np.uint8) * 255, initFg.astype(np.uint8) * 255, minHoleArea=45) > 127
        priority = np.abs(spallScore) * 15.0 + np.abs(dLuma) + np.where(isRelWhiteBevel, 40.0, 0.0)
        snappedSub = self._DeformHomotopySub(refSub, gcSub, priority)

        beforeMask = self.MaskU8.copy()
        afterMask = self.MaskU8.copy()
        oy0, oy1 = by0 - py0, by1 - py0
        ox0, ox1 = bx0 - px0, bx1 - px0
        afterMask[by0:by1, bx0:bx1] = (snappedSub[oy0:oy1, ox0:ox1].astype(np.uint8) * 255)
        afterMask[py0:py1, px0:px1] = self._FillNewlyCreatedTinyHoles(beforeMask[py0:py1, px0:px1], afterMask[py0:py1, px0:px1], minHoleArea=55)

        vx0, vy0 = max(0, bx0 - 8), max(0, by0 - 8)
        vx1, vy1 = min(self.Width, bx1 + 8), min(self.Height, by1 + 8)
        return self._CommitEdit(
            "pth-snap-spall",
            {"box": [bx0, by0, bx1, by1], "max_expand": outBandPx, "spall_sens": sens},
            beforeMask,
            afterMask,
            (vx0, vy0, vx1, vy1),
        )

    def _DeformHomotopySub(self, refFg: np.ndarray, targetFg: np.ndarray, priority: np.ndarray) -> np.ndarray:
        """Topology-preserving `(8, 4)` simple-point deformation + 1px pimple smoothing."""
        lut = self._SimpleLut
        hS, wS = refFg.shape
        padM = np.zeros((hS + 2, wS + 2), dtype=np.uint8)
        padM[1:-1, 1:-1] = refFg.astype(np.uint8)
        tgtU8 = targetFg.astype(np.uint8)

        # Border pixels of sub-crop stay fixed to refFg so stitching into full image is 100% topological
        tgtU8[0, :] = refFg[0, :]
        tgtU8[-1, :] = refFg[-1, :]
        tgtU8[:, 0] = refFg[:, 0]
        tgtU8[:, -1] = refFg[:, -1]

        for _ in range(14):
            ys, xs = np.where(padM[1:-1, 1:-1] != tgtU8)
            if len(ys) == 0:
                break
            order = np.argsort(-priority[ys, xs])
            ysL = (ys[order] + 1).tolist()
            xsL = (xs[order] + 1).tolist()
            changed = 0
            for py, px in zip(ysL, xsL):
                tv = int(tgtU8[py - 1, px - 1])
                if padM[py, px] == tv:
                    continue
                bits = (
                    int(padM[py - 1, px - 1])
                    | (int(padM[py - 1, px]) << 1)
                    | (int(padM[py - 1, px + 1]) << 2)
                    | (int(padM[py, px - 1]) << 3)
                    | (int(padM[py, px + 1]) << 4)
                    | (int(padM[py + 1, px - 1]) << 5)
                    | (int(padM[py + 1, px]) << 6)
                    | (int(padM[py + 1, px + 1]) << 7)
                )
                if lut[bits]:
                    padM[py, px] = tv
                    changed += 1
            if changed == 0:
                break

        # Smooth 1px outer staircase spurs (`<=2` 8-neighbors) and 1px notches (`>=6` 8-neighbors)
        k3 = np.ones((3, 3), dtype=np.uint8)
        for _ in range(2):
            cur = padM[1:-1, 1:-1]
            nbr = cv2.filter2D(cur, cv2.CV_16U, k3, borderType=cv2.BORDER_REPLICATE) - cur
            cands = ((cur == 1) & (nbr <= 2)) | ((cur == 0) & (nbr >= 6))
            cands[0, :] = cands[-1, :] = cands[:, 0] = cands[:, -1] = False
            sy, sx = np.where(cands)
            if len(sy) == 0:
                break
            flipped = 0
            for py, px in zip((sy + 1).tolist(), (sx + 1).tolist()):
                vNow = int(padM[py, px])
                nNow = (
                    int(padM[py - 1, px - 1]) + int(padM[py - 1, px]) + int(padM[py - 1, px + 1])
                    + int(padM[py, px - 1]) + int(padM[py, px + 1])
                    + int(padM[py + 1, px - 1]) + int(padM[py + 1, px]) + int(padM[py + 1, px + 1])
                )
                if (vNow == 1 and nNow > 2) or (vNow == 0 and nNow < 6):
                    continue
                bits = (
                    int(padM[py - 1, px - 1])
                    | (int(padM[py - 1, px]) << 1)
                    | (int(padM[py - 1, px + 1]) << 2)
                    | (int(padM[py, px - 1]) << 3)
                    | (int(padM[py, px + 1]) << 4)
                    | (int(padM[py + 1, px - 1]) << 5)
                    | (int(padM[py + 1, px]) << 6)
                    | (int(padM[py + 1, px + 1]) << 7)
                )
                if lut[bits]:
                    padM[py, px] = 1 - vNow
                    flipped += 1
            if flipped == 0:
                break

        return padM[1:-1, 1:-1] > 0

    def LivewirePoly(
        self,
        points: List[Tuple[int, int]],
        mode: str = "fill",
        corridor: int = 12,
    ) -> Dict:
        """
        Intelligent Scissors / 16-Connected Geodesic Livewire Polygon Surgery:
        Snaps each segment between consecutive waypoints `p_k -> p_{k+1}` (closed loop)
        onto the exact `1px` minimum-cost image + `.pt` gradient seam within `corridor` px!
        """
        if mode not in ("fill", "cut"):
            raise ValueError(f"livewire-poly supports mode='fill' or 'cut', got {mode!r}")
        if len(points) < 3:
            raise ValueError("livewire-poly requires at least 3 waypoints to form a closed region")

        corrPx = max(3, int(corridor))
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        pad = corrPx + 32
        bx0, by0 = max(0, min(xs) - pad), max(0, min(ys) - pad)
        bx1, by1 = min(self.Width, max(xs) + pad + 1), min(self.Height, max(ys) + pad + 1)

        (px0, py0, px1, py1), fields = self._PreparePaddedSubproblem(bx0, by0, bx1, by1, padPx=16, spallSens=1.0, fastMode=True)
        subH, subW = py1 - py0, px1 - px0

        edgeStr = fields["edgeStrength"]
        spallScore = fields["spallScore"]
        isChalk = fields["isChalk"]

        # Edge cost is lowest along strong image + neural step cliffs & near spallScore ~ 0 transition!
        zeroCrossBonus = np.exp(-((spallScore / 0.55) ** 2)) * 0.35
        baseCost = 1.35 / (1.0 + 0.85 * edgeStr + zeroCrossBonus)
        baseCost = np.where(isChalk, 1.85, baseCost).astype(np.float32)

        closedPts = list(points) + [points[0]]
        snappedChain: List[np.ndarray] = []

        for i in range(len(points)):
            xA, yA = closedPts[i]
            xB, yB = closedPts[i + 1]
            lxA = int(np.clip(xA - px0, 0, subW - 1))
            lyA = int(np.clip(yA - py0, 0, subH - 1))
            lxB = int(np.clip(xB - px0, 0, subW - 1))
            lyB = int(np.clip(yB - py0, 0, subH - 1))

            sx0 = max(0, min(lxA, lxB) - corrPx - 4)
            sy0 = max(0, min(lyA, lyB) - corrPx - 4)
            sx1 = min(subW, max(lxA, lxB) + corrPx + 5)
            sy1 = min(subH, max(lyA, lyB) + corrPx + 5)

            tube = np.zeros((sy1 - sy0, sx1 - sx0), dtype=np.uint8)
            cv2.line(tube, (lxA - sx0, lyA - sy0), (lxB - sx0, lyB - sy0), 255, thickness=2 * corrPx + 1)
            segCost = np.where(tube > 0, baseCost[sy0:sy1, sx0:sx1], 25.0).astype(np.float32)

            pathYx = self._SolveLocalGeodesicPath(segCost, (lyA - sy0, lxA - sx0), (lyB - sy0, lxB - sx0))
            # Convert back to sub-crop `(x, y)` coordinates
            segXy = np.stack([pathYx[:, 1] + sx0, pathYx[:, 0] + sy0], axis=1)
            if i > 0:
                segXy = segXy[1:]
            snappedChain.append(segXy)

        polyXy = np.concatenate(snappedChain, axis=0).astype(np.int32).reshape(-1, 1, 2)
        beforeMask = self.MaskU8.copy()
        afterMask = self.MaskU8.copy()
        subM = afterMask[py0:py1, px0:px1]

        if mode == "fill":
            cv2.fillPoly(subM, [polyXy], 255)
            subM[:] = self._FillNewlyCreatedTinyHoles(beforeMask[py0:py1, px0:px1], subM, minHoleArea=45)
        else:
            cv2.fillPoly(subM, [polyXy], 0)

        return self._CommitEdit(
            "livewire-poly",
            {"points": points, "mode": mode, "corridor": corrPx, "snapped_vertices": int(len(polyXy))},
            beforeMask,
            afterMask,
            (bx0, by0, bx1, by1),
        )


# =============================================================================
# 4. V2 Command-Line Interface (Complete Superset of V1 + V2 `.pt` Tools)
# =============================================================================

def BuildArgumentParserV2() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Agent Crack Studio V2 — .PT Multi-Scale Spall & Livewire Engine")
    parser.add_argument("--ckpt", default=DEFAULT_CKPT_PATH, help="Read-only path to best_1px_v5.pt")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # --- New V2 .PT-Guided Subcommands ---
    pPthIns = sub.add_parser("pth-inspect", help="Render 5x/6x rulered RAW | 1px | .PT Subtle-Spall Fusion Map")
    pPthIns.add_argument("--session", required=True)
    pPthIns.add_argument("--box", required=True, help="x1,y1,x2,y2 bounding box")
    pPthIns.add_argument("--zoom", type=int, default=5, choices=[2, 3, 4, 5, 6, 8])
    pPthIns.add_argument("--spall-sens", type=float, default=1.0, help="Subtle-spall sensitivity (0.5..2.0)")

    pPthScan = sub.add_parser("pth-scan", help="Scan active crack corridor with best_1px_v5.pt for subtle spalls & bevels")
    pPthScan.add_argument("--session", required=True)
    pPthScan.add_argument("--top-k", type=int, default=8)
    pPthScan.add_argument("--zoom", type=int, default=4)

    pPthSnap = sub.add_parser("pth-snap-spall", help="Wide-band [-10px, +38px] .pt + photometric Graph-Cut spall & rim snapper")
    pPthSnap.add_argument("--session", required=True)
    pPthSnap.add_argument("--box", required=True, help="x1,y1,x2,y2 bounding box")
    pPthSnap.add_argument("--max-expand", type=float, default=32.0, help="Max outward expansion in px (default 32)")
    pPthSnap.add_argument("--spall-sens", type=float, default=1.0, help="Subtle-spall sensitivity (0.5..2.0)")

    pLw = sub.add_parser("livewire-poly", help="1px Intelligent-Scissors / Dijkstra Livewire geodesic polygon fill/cut")
    pLw.add_argument("--session", required=True)
    pLw.add_argument("--points", required=True, help="x1,y1;x2,y2;... coarse waypoints around region")
    pLw.add_argument("--mode", required=True, choices=["fill", "cut"])
    pLw.add_argument("--corridor", type=int, default=12, help="Max snap corridor radius around segments in px")

    # --- All V1 Subcommands Preserved for Seamless Drop-In Use ---
    pStatus = sub.add_parser("status", help="Show session status and edit history")
    pStatus.add_argument("--session", required=True)

    pOv = sub.add_parser("overview", help="Render gridded overview + candidate ROI cards")
    pOv.add_argument("--session", required=True)
    pOv.add_argument("--top-k", type=int, default=10)
    pOv.add_argument("--zoom", type=int, default=3)

    pIns = sub.add_parser("inspect", help="Fast non-.pt rulered Raw | 1px | Prob crop")
    pIns.add_argument("--session", required=True)
    pIns.add_argument("--box", required=True)
    pIns.add_argument("--zoom", type=int, default=4)

    pWake = sub.add_parser("wake-hairline", help="Wake faint hairline crack along corridor")
    pWake.add_argument("--session", required=True)
    pWake.add_argument("--points", required=True)
    pWake.add_argument("--radius", type=int, default=18)
    pWake.add_argument("--prob-th", type=float, default=0.08)
    pWake.add_argument("--dark-delta", type=float, default=11.0)

    pSnap = sub.add_parser("snap-rim", help="Narrow-band [-3,+4px] fast rim snapper")
    pSnap.add_argument("--session", required=True)
    pSnap.add_argument("--box", required=True)
    pSnap.add_argument("--aggression", type=float, default=1.0)

    pIsl = sub.add_parser("carve-island", help="Carve intact surface stone island -> #0000FF ring")
    pIsl.add_argument("--session", required=True)
    pIsl.add_argument("--seed", required=True)
    pIsl.add_argument("--radius", type=int, default=30)
    pIsl.add_argument("--cliff-delta", type=float, default=19.0)

    pBrg = sub.add_parser("bridge-gap", help="Connect two crack tips via geodesic ridge")
    pBrg.add_argument("--session", required=True)
    pBrg.add_argument("--p1", required=True)
    pBrg.add_argument("--p2", required=True)
    pBrg.add_argument("--width", type=int, default=2)

    pDel = sub.add_parser("delete-blob", help="Delete 8-connected FP blob at point")
    pDel.add_argument("--session", required=True)
    pDel.add_argument("--point", required=True)
    pDel.add_argument("--force-large", action="store_true")

    pErs = sub.add_parser("erase-stroke", help="Erase mask along polyline stroke")
    pErs.add_argument("--session", required=True)
    pErs.add_argument("--points", required=True)
    pErs.add_argument("--radius", type=int, default=10)

    pPoly = sub.add_parser("paint-poly", help="Straight-chord polygon/stroke surgery")
    pPoly.add_argument("--session", required=True)
    pPoly.add_argument("--points", required=True)
    pPoly.add_argument("--mode", required=True, choices=["fill", "cut", "stroke"])
    pPoly.add_argument("--width", type=int, default=2)

    pUndo = sub.add_parser("undo", help="Undo recent edit step(s)")
    pUndo.add_argument("--session", required=True)
    pUndo.add_argument("--steps", type=int, default=1)

    pExp = sub.add_parser("export", help="Export lossless crPj .project.png + mask + vis_1px + log")
    pExp.add_argument("--session", required=True)
    pExp.add_argument("--out-project", required=True)

    return parser


def RunCliV2(argv: Optional[List[str]] = None) -> int:
    parser = BuildArgumentParserV2()
    args = parser.parse_args(argv)
    sess = CrackStudioSessionV2(args.session, ckptPath=args.ckpt)

    cmd = args.subcommand
    if cmd == "pth-inspect":
        bx0, by0, bx1, by1 = _ParseBox(args.box, sess.Width, sess.Height)
        res = sess.PthInspectBox(bx0, by0, bx1, by1, zoomFactor=args.zoom, spallSens=args.spall_sens)
    elif cmd == "pth-scan":
        res = sess.PthScanSession(topK=args.top_k, zoomFactor=args.zoom)
    elif cmd == "pth-snap-spall":
        bx0, by0, bx1, by1 = _ParseBox(args.box, sess.Width, sess.Height)
        res = sess.PthSnapSpall(bx0, by0, bx1, by1, maxExpand=args.max_expand, spallSens=args.spall_sens)
    elif cmd == "livewire-poly":
        pts = _ParsePointList(args.points)
        res = sess.LivewirePoly(pts, mode=args.mode, corridor=args.corridor)
    elif cmd == "status":
        res = sess.GetStatus()
    elif cmd == "overview":
        res = sess.RenderOverview(topK=args.top_k, roiZoom=args.zoom)
    elif cmd == "inspect":
        bx0, by0, bx1, by1 = _ParseBox(args.box, sess.Width, sess.Height)
        res = sess.InspectBox(bx0, by0, bx1, by1, zoomFactor=args.zoom)
    elif cmd == "wake-hairline":
        res = sess.WakeHairline(_ParsePointList(args.points), radius=args.radius, probTh=args.prob_th, darkDelta=args.dark_delta)
    elif cmd == "snap-rim":
        bx0, by0, bx1, by1 = _ParseBox(args.box, sess.Width, sess.Height)
        res = sess.SnapRim(bx0, by0, bx1, by1, aggression=args.aggression)
    elif cmd == "carve-island":
        sx, sy = _ParsePoint(args.seed)
        res = sess.CarveIsland(sx, sy, radius=args.radius, cliffDelta=args.cliff_delta)
    elif cmd == "bridge-gap":
        res = sess.BridgeGap(_ParsePoint(args.p1), _ParsePoint(args.p2), width=args.width)
    elif cmd == "delete-blob":
        px, py = _ParsePoint(args.point)
        res = sess.DeleteBlob(px, py, forceLarge=args.force_large)
    elif cmd == "erase-stroke":
        res = sess.EraseStroke(_ParsePointList(args.points), radius=args.radius)
    elif cmd == "paint-poly":
        res = sess.PaintPoly(_ParsePointList(args.points), mode=args.mode, width=args.width)
    elif cmd == "undo":
        res = sess.UndoStep(steps=args.steps)
    elif cmd == "export":
        res = sess.ExportProject(args.out_project)
    else:
        raise ValueError(f"Unknown subcommand: {cmd}")

    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(RunCliV2())
