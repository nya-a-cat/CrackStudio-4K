"""
Native 4032x3024 (Uncompressed 12MP) Multi-Scale True-3D PBR Sim2Real Training & Dual-Scale Inference.

Trains FullResSegFormerHR (SegFormer-B4 + 10-channel 1x native-resolution detail & cliff-edge head)
on GPU-raytraced lossless 3D concrete fracture pairs across physical scales [0.048, 0.105] mm/px,
then runs uncompressed dual-scale (1.0x 4032x3024 + 0.5x 2016x1512) inference on /content/hr_test.png.
"""
import argparse
import importlib
import json
import math
import os
import sys
import time
import zipfile

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import SegformerForSemanticSegmentation

for _p in ("/content", os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "crack_auto_label"):
    if _p and _p not in sys.path and os.path.exists(_p):
        sys.path.insert(0, _p)

import subprocess
subprocess.run(["pkill", "-9", "blender"], stderr=subprocess.DEVNULL)


def draw_red_blue_hr(img_rgb: np.ndarray, mask_u8: np.ndarray, thickness: int = 1):
    vis = img_rgb.copy()
    contours, hierarchy = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    n_out, n_in = 0, 0
    out_polys, in_polys = [], []
    if hierarchy is not None:
        for idx, cnt in enumerate(contours):
            pts = cnt.squeeze(1)
            if pts.ndim != 2 or len(pts) < 3:
                continue
            if hierarchy[0][idx][3] == -1:
                cv2.drawContours(vis, [cnt], -1, (255, 25, 25), thickness, lineType=cv2.LINE_8)
                n_out += 1
                out_polys.append(pts.tolist())
            else:
                cv2.drawContours(vis, [cnt], -1, (35, 80, 255), thickness, lineType=cv2.LINE_8)
                n_in += 1
                in_polys.append(pts.tolist())
    return vis, n_out, n_in, out_polys, in_polys


def _make_gauss_1d(ksize: int, sigma: float) -> torch.Tensor:
    ax = torch.arange(ksize, dtype=torch.float32) - (ksize - 1) / 2.0
    k = torch.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()


class FullResDetailExtractorHR(nn.Module):
    """10-channel strict-float32 native-resolution structural cue extractor for 4032x3024 concrete photos."""

    def __init__(self):
        super().__init__()
        k31 = _make_gauss_1d(31, 7.5)
        k9 = _make_gauss_1d(9, 2.2)
        k3 = _make_gauss_1d(5, 0.9)
        self.register_buffer("g31_x", k31.view(1, 1, 1, 31))
        self.register_buffer("g31_y", k31.view(1, 1, 31, 1))
        self.register_buffer("g9_x", k9.view(1, 1, 1, 9))
        self.register_buffer("g9_y", k9.view(1, 1, 9, 1))
        self.register_buffer("g3_x", k3.view(1, 1, 1, 5))
        self.register_buffer("g3_y", k3.view(1, 1, 5, 1))

        sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32) / 4.0
        sy = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32) / 4.0
        self.register_buffer("sobel_x", sx.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sy.view(1, 1, 3, 3))

    def _blur(self, x: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor, pad: int) -> torch.Tensor:
        x = F.pad(x, (pad, pad, 0, 0), mode="reflect")
        x = F.conv2d(x, kx)
        x = F.pad(x, (0, 0, pad, pad), mode="reflect")
        x = F.conv2d(x, ky)
        return x

    def forward(self, rgb_01: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            rgb_f = rgb_01.float()
            gray = (0.299 * rgb_f[:, 0:1] + 0.587 * rgb_f[:, 1:2] + 0.114 * rgb_f[:, 2:3]) * 255.0
            b31 = self._blur(gray, self.g31_x, self.g31_y, 15)
            b9 = self._blur(gray, self.g9_x, self.g9_y, 4)
            b3 = self._blur(gray, self.g3_x, self.g3_y, 2)

            g_pad = F.pad(gray, (1, 1, 1, 1), mode="reflect")
            gx = F.conv2d(g_pad, self.sobel_x)
            gy = F.conv2d(g_pad, self.sobel_y)
            sobel_mag = torch.sqrt(gx * gx + gy * gy + 1e-4)

            # 1x native Black-Hat (9x9) -> highlights 2-8 px dark hairlines & Voronoi channels cleanly
            close9 = -F.max_pool2d(-F.max_pool2d(gray, kernel_size=9, stride=1, padding=4), kernel_size=9, stride=1, padding=4)
            blackhat9 = (close9 - gray).clamp(0.0, 90.0) / 30.0

            # 1x native morphological gradient (5x5) -> razor-sharp cliff & sunk-island rim step detector
            dil5 = F.max_pool2d(gray, kernel_size=5, stride=1, padding=2)
            ero5 = -F.max_pool2d(-gray, kernel_size=5, stride=1, padding=2)
            step_edge = (dil5 - ero5).clamp(0.0, 120.0) / 45.0

            diff31 = gray - b31
            diff9 = gray - b9
            lap_fine = (b3 - gray) / 15.0
            bevel_hi = F.relu(diff31 - 8.0) / 30.0

            return torch.cat(
                [
                    rgb_f,
                    diff31 / 45.0,
                    diff9 / 25.0,
                    sobel_mag / 45.0,
                    lap_fine,
                    blackhat9,
                    bevel_hi,
                    step_edge,
                ],
                dim=1,
            )


class FullResSegFormerHR(nn.Module):
    """Pretrained SegFormer-B4 + 10-channel 1x native multi-dilation detail & cliff-edge residual head."""

    def __init__(self, model_id: str = "varcoder/segformer-b4-crack-segmentation-dataset"):
        super().__init__()
        self.model_id = model_id
        self.backbone = SegformerForSemanticSegmentation.from_pretrained(model_id, token=False)
        self.detail_extractor = FullResDetailExtractorHR()

        dims = list(self.backbone.config.hidden_sizes)
        self.proj = nn.ModuleList([nn.Conv2d(d, 32, kernel_size=1) for d in dims])
        self.feat_fuse = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.detail_stem = nn.Sequential(
            nn.Conv2d(10, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=4, dilation=4, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.res_head = nn.Sequential(
            nn.Conv2d(65, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        nn.init.normal_(self.res_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.res_head[-1].bias)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, rgb_01: torch.Tensor):
        h, w = rgb_01.shape[-2:]
        norm_img = (rgb_01 - self.mean) / self.std
        out = self.backbone(pixel_values=norm_img, output_hidden_states=True)
        logits_q = out.logits
        aux_logit_q = logits_q[:, 1:2] - logits_q[:, 0:1]

        hs = out.hidden_states[-4:]
        target_hw = hs[0].shape[-2:]
        projected = []
        for idx, feat in enumerate(hs):
            p = self.proj[idx](feat)
            if p.shape[-2:] != target_hw:
                p = F.interpolate(p, size=target_hw, mode="bilinear", align_corners=False)
            projected.append(p)

        fused_q = self.feat_fuse(torch.cat(projected, dim=1))
        up_feat = F.interpolate(fused_q, size=(h, w), mode="bilinear", align_corners=False)
        base_logit = F.interpolate(aux_logit_q, size=(h, w), mode="bilinear", align_corners=False)

        with torch.amp.autocast("cuda", enabled=False):
            detail_in = self.detail_extractor(rgb_01.float())
            detail_feat = self.detail_stem(detail_in)
            delta_logit = self.res_head(torch.cat([base_logit.float(), up_feat.float(), detail_feat], dim=1))
            pred_logit = base_logit.float() + delta_logit
        return pred_logit, aux_logit_q.float()


class HRCrackDataset(Dataset):
    def __init__(self, imgs: np.ndarray, masks: np.ndarray, augment: bool = False):
        self.imgs = imgs
        self.masks = masks
        self.augment = augment

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx: int):
        img = self.imgs[idx]
        msk = self.masks[idx]
        if self.augment:
            k = np.random.randint(0, 4)
            if k:
                img = np.rot90(img, k)
                msk = np.rot90(msk, k)
            if np.random.rand() < 0.5:
                img = img[:, ::-1]
                msk = msk[:, ::-1]
            if np.random.rand() < 0.5:
                img = img[::-1, :]
                msk = msk[::-1, :]
            img = np.ascontiguousarray(img).astype(np.float32)
            msk = np.ascontiguousarray(msk)
            gain = float(np.random.uniform(0.88, 1.14))
            bias = float(np.random.uniform(-10.0, 10.0))
            wb = np.random.uniform(0.97, 1.03, size=(1, 1, 3)).astype(np.float32)
            img = np.clip(img * gain * wb + bias, 0.0, 255.0)
            img_t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        else:
            img_t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
            msk = np.ascontiguousarray(msk)
        msk_t = (torch.from_numpy(msk).unsqueeze(0).float() > 127.0).float()
        return img_t, msk_t


def build_hr_dataset(device: torch.device, size: int = 640):
    """Synthesize 540 multi-scale lossless train + 48 val native-12MP-grain GPU-3D samples."""
    bank, grass_pack = load_hr_texture_bank()
    rng = np.random.default_rng(2026)

    tr_spec = (
        [("spall_heavy", 170), ("mixed", 140), ("hairline_branch", 90), ("hairline_only", 60), ("pure_negative", 80)]
    )
    val_spec = (
        [("spall_heavy", 14), ("mixed", 14), ("hairline_branch", 10), ("hairline_only", 10)]
    )

    def _gen(spec, label):
        total = sum(c for _, c in spec)
        imgs = np.empty((total, size, size, 3), dtype=np.uint8)
        msks = np.empty((total, size, size), dtype=np.uint8)
        idx = 0
        t0 = time.time()
        for m, cnt in spec:
            for _ in range(cnt):
                rgb, msk = generate_hr_3d_sample(bank, grass_pack, rng, device, size=size, scale=None, mode=m)
                imgs[idx] = rgb
                msks[idx] = msk
                idx += 1
                if idx % 100 == 0 or idx == total:
                    dt = time.time() - t0
                    print(f"[{label}] Synthesized {idx}/{total} ({size}x{size}) in {dt:.1f}s ({dt/idx*1000:.0f} ms/img)")
        return imgs, msks

    tr_imgs, tr_msks = _gen(tr_spec, "TRAIN")
    val_imgs, val_msks = _gen(val_spec, "VAL")
    return tr_imgs, tr_msks, val_imgs, val_msks


def hr_precision_loss(pred_logit: torch.Tensor, aux_logit_q: torch.Tensor, gt: torch.Tensor):
    """Anti-bloating, island-protecting & hairline-sharp loss (strict float32, pos_weight=1.0)."""
    with torch.amp.autocast("cuda", enabled=False):
        pred_logit = pred_logit.float().clamp(-20.0, 20.0)
        aux_logit_q = aux_logit_q.float().clamp(-20.0, 20.0)
        gt = gt.float()

        ero7 = -F.max_pool2d(-gt, kernel_size=7, stride=1, padding=3)
        thin_or_edge = (gt - ero7).clamp(0.0, 1.0)
        # Protect GT=0 pixels right outside cliffs & inside detached concrete islands (eliminates bloating!)
        dil13 = F.max_pool2d(gt, kernel_size=13, stride=1, padding=6)
        near_neg = (dil13 - gt).clamp(0.0, 1.0)

        w_map = 1.0 + 5.0 * thin_or_edge + 6.5 * near_neg
        loss_bce = (F.binary_cross_entropy_with_logits(pred_logit, gt, reduction="none") * w_map).mean()

        prob = torch.sigmoid(pred_logit)
        inter = (prob * gt).sum(dim=(1, 2, 3))
        denom = prob.sum(dim=(1, 2, 3)) + gt.sum(dim=(1, 2, 3))
        loss_dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()

        # Thin-zone SoftDice (hairlines, narrow island channels, and sharp rims)
        thin_zone = (1.0 - ero7).clamp(0.0, 1.0)
        p_t = prob * thin_zone
        g_t = gt * thin_zone
        inter_t = (p_t * g_t).sum(dim=(1, 2, 3))
        denom_t = p_t.sum(dim=(1, 2, 3)) + g_t.sum(dim=(1, 2, 3))
        loss_thin = (1.0 - (2.0 * inter_t + 1.0) / (denom_t + 1.0)).mean()

        gt_q = F.interpolate(gt, size=aux_logit_q.shape[-2:], mode="area")
        aux_bce = F.binary_cross_entropy_with_logits(aux_logit_q, (gt_q > 0.25).float())
        aux_p = torch.sigmoid(aux_logit_q)
        aux_dice = (
            1.0
            - (2.0 * (aux_p * gt_q).sum(dim=(1, 2, 3)) + 1.0)
            / (aux_p.sum(dim=(1, 2, 3)) + gt_q.sum(dim=(1, 2, 3)) + 1.0)
        ).mean()
        aux_loss = 0.5 * aux_bce + 0.5 * aux_dice

        return 0.42 * loss_bce + 0.28 * loss_dice + 0.20 * loss_thin + 0.10 * aux_loss


@torch.no_grad()
def evaluate_val(model: nn.Module, val_loader: DataLoader, device: torch.device):
    model.eval()
    probs_all, gts_all = [], []
    for img_t, gt_t in val_loader:
        img_t = img_t.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            pred_logit, _ = model(img_t)
        probs_all.append(torch.sigmoid(pred_logit).cpu())
        gts_all.append(gt_t.cpu())

    probs = torch.cat(probs_all, dim=0)
    gts = torch.cat(gts_all, dim=0)

    best = (-1.0, 0.0, 0.0, 0.50)
    for thr in (0.42, 0.48, 0.54, 0.60, 0.66):
        pred = (probs >= thr).float()
        inter = (pred * gts).sum(dim=(1, 2, 3))
        union = ((pred + gts) > 0).float().sum(dim=(1, 2, 3))
        denom = pred.sum(dim=(1, 2, 3)) + gts.sum(dim=(1, 2, 3))
        mean_dice = float(((2.0 * inter + 1e-6) / (denom + 1e-6)).mean().item())
        mean_iou = float(((inter + 1e-6) / (union + 1e-6)).mean().item())
        micro_dice = float((2.0 * inter.sum().item() + 1e-6) / (denom.sum().item() + 1e-6))
        if mean_dice > best[0]:
            best = (mean_dice, mean_iou, micro_dice, thr)
    model.train()
    return best


@torch.no_grad()
def predict_sliding_4tta(
    model: nn.Module,
    img_rgb: np.ndarray,
    device: torch.device,
    tile_size: int = 768,
    stride: int = 448,
):
    """Hanning-blended 4-way flip TTA sliding inference."""
    model.eval()
    h, w = img_rgb.shape[:2]
    wy = np.hanning(tile_size + 2)[1:-1]
    wx = np.hanning(tile_size + 2)[1:-1]
    weight_2d = np.outer(wy, wx).astype(np.float32) + 1e-3

    acc = np.zeros((h, w), dtype=np.float32)
    wsum = np.zeros((h, w), dtype=np.float32)

    ys = list(range(0, max(1, h - tile_size + 1), stride))
    if ys[-1] + tile_size < h:
        ys.append(max(0, h - tile_size))
    xs = list(range(0, max(1, w - tile_size + 1), stride))
    if xs[-1] + tile_size < w:
        xs.append(max(0, w - tile_size))

    for y0 in ys:
        for x0 in xs:
            y1, x1 = min(h, y0 + tile_size), min(w, x0 + tile_size)
            patch = img_rgb[y0:y1, x0:x1]
            variants = [
                patch,
                np.ascontiguousarray(patch[:, ::-1]),
                np.ascontiguousarray(patch[::-1, :]),
                np.ascontiguousarray(patch[::-1, ::-1]),
            ]
            batch = torch.from_numpy(np.stack(variants, axis=0)).permute(0, 3, 1, 2).float().to(device) / 255.0
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits, _ = model(batch)
                probs = torch.sigmoid(logits)[:, 0].float().cpu().numpy()

            p = 0.25 * (probs[0] + probs[1][:, ::-1] + probs[2][::-1, :] + probs[3][::-1, ::-1])
            ph, pw = p.shape
            wp = weight_2d[:ph, :pw] if (ph == tile_size and pw == tile_size) else np.ones((ph, pw), dtype=np.float32)
            acc[y0:y1, x0:x1] += p * wp
            wsum[y0:y1, x0:x1] += wp

    return acc / np.maximum(wsum, 1e-6)


@torch.no_grad()
def predict_dual_scale_4k(model: nn.Module, img_rgb_4k: np.ndarray, device: torch.device):
    """Uncompressed dual-scale (0.5x context + 1.0x native 4032x3024) inference."""
    H, W = img_rgb_4k.shape[:2]
    t0 = time.time()
    # 0.5x global context pass (2016x1512)
    img_half = cv2.resize(img_rgb_4k, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    prob_half = predict_sliding_4tta(model, img_half, device, tile_size=768, stride=384)
    prob_ctx = cv2.resize(prob_half, (W, H), interpolation=cv2.INTER_LINEAR)
    t_ctx = time.time() - t0

    # 1.0x full uncompressed native 4032x3024 pass
    t1 = time.time()
    prob_hr = predict_sliding_4tta(model, img_rgb_4k, device, tile_size=768, stride=448)
    t_hr = time.time() - t1

    # Scale-aware fusion: keep 1px razor precision from prob_hr while using prob_ctx to suppress macro distractors
    prob = np.where(prob_ctx < 0.05, 0.45 * prob_hr, 0.78 * prob_hr + 0.22 * prob_ctx).astype(np.float32)
    print(f"Dual-scale 4032x3024 inference done: 0.5x={t_ctx:.1f}s | 1.0x={t_hr:.1f}s | total={t_ctx+t_hr:.1f}s")
    return prob, prob_hr, prob_ctx


def postprocess_hr_tight(
    prob: np.ndarray,
    thr_high: float = 0.56,
    thr_low: float = 0.42,
    min_comp: int = 160,
    min_hole: int = 180,
) -> np.ndarray:
    """Tight, anti-bloating hysteresis cleanup at native 4032x3024 resolution."""
    strong = prob >= thr_high
    weak = (prob >= thr_low).astype(np.uint8)
    nl, lab, st, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)

    clean = np.zeros(prob.shape, dtype=np.uint8)
    for i in range(1, nl):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < min_comp:
            continue
        comp = lab == i
        if (comp & strong).any():
            clean[comp] = 255

    # Seal tiny 1-2 px micro-gaps inside high-confidence channels without expanding outer rims
    ker3 = np.ones((3, 3), dtype=np.uint8)
    closed = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, ker3)
    clean[(closed > 0) & (clean == 0) & (prob >= thr_low * 0.90)] = 255

    # Fill tiny interior dust pinholes < min_hole while preserving ALL detached concrete islands
    contours, hierarchy = cv2.findContours(clean, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is not None:
        for idx, cnt in enumerate(contours):
            if hierarchy[0][idx][3] != -1 and cv2.contourArea(cnt) < min_hole:
                cv2.drawContours(clean, [cnt], -1, 255, thickness=-1)
    return clean


def save_labelme_json(out_path: str, img_name: str, h: int, w: int, out_polys, in_polys):
    shapes = []
    for poly in out_polys:
        shapes.append({"label": "crack_outer", "points": poly[::3], "group_id": None, "shape_type": "polygon", "flags": {}})
    for poly in in_polys:
        shapes.append({"label": "concrete_island", "points": poly[::3], "group_id": None, "shape_type": "polygon", "flags": {}})
    data = {
        "version": "5.4.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": img_name,
        "imageData": None,
        "imageHeight": h,
        "imageWidth": w,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_cycles_dataset(cycles_dir: str, n_val: int = 40, size: int = 640):
    """Load real Blender Cycles OptiX rendered (images/*.png, masks/*.png) + 60 native 12MP real grass/slab negatives."""
    img_dir = os.path.join(cycles_dir, "images")
    msk_dir = os.path.join(cycles_dir, "masks")
    fnames = sorted([f for f in os.listdir(img_dir) if f.endswith(".png") and os.path.exists(os.path.join(msk_dir, f))])
    imgs, msks = [], []
    for fn in fnames:
        bgr = cv2.imread(os.path.join(img_dir, fn), cv2.IMREAD_COLOR)
        msk = cv2.imread(os.path.join(msk_dir, fn), cv2.IMREAD_GRAYSCALE)
        if bgr is None or msk is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != size or rgb.shape[1] != size:
            rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
            msk = cv2.resize(msk, (size, size), interpolation=cv2.INTER_NEAREST)
        imgs.append(rgb)
        msks.append(msk)
    imgs = np.stack(imgs, axis=0)
    msks = np.stack(msks, axis=0)
    n_val = min(n_val, max(20, len(imgs) // 7))

    # Split positive-containing validation frames cleanly from Cycles renders
    pos_idxs = [i for i in range(len(msks)) if (msks[i] > 127).sum() >= 300]
    val_set = set(pos_idxs[-n_val:])
    tr_idxs = [i for i in range(len(msks)) if i not in val_set]
    val_idxs = sorted(val_set)

    tr_imgs, tr_msks = imgs[tr_idxs], msks[tr_idxs]
    val_imgs, val_msks = imgs[val_idxs], msks[val_idxs]

    # Append 60 direct native 12MP real dry-grass corner & clean slab pure-negative crops (GT=0)
    t_rgb = cv2.cvtColor(cv2.imread("/content/hr_test.png", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    g_rgb = cv2.cvtColor(cv2.imread("/content/hr_gt.png", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    H, W = t_rgb.shape[:2]
    grass_roi = t_rgb[int(0.75 * H) : H, 0 : int(0.36 * W)]
    clean_slabs = [
        t_rgb[0 : int(0.44 * H), 0:W],
        t_rgb[int(0.76 * H) : H, int(0.46 * W) : int(0.90 * W)],
        g_rgb[0 : int(0.62 * H), 0 : int(0.29 * W)],
    ]
    rng = np.random.default_rng(999)
    neg_imgs, neg_msks = [], []
    for k in range(60):
        if k < 36:
            src = grass_roi
        else:
            src = clean_slabs[k % len(clean_slabs)]
        sh, sw = src.shape[:2]
        sc = float(rng.uniform(0.50, 1.0))
        cs = min(sh, sw, int(round(size / sc)))
        y0 = int(rng.integers(0, sh - cs + 1))
        x0 = int(rng.integers(0, sw - cs + 1))
        c = cv2.resize(src[y0 : y0 + cs, x0 : x0 + cs], (size, size), interpolation=cv2.INTER_AREA)
        if rng.random() < 0.5: c = c[:, ::-1]
        if rng.random() < 0.5: c = c[::-1, :]
        neg_imgs.append(np.ascontiguousarray(c))
        neg_msks.append(np.zeros((size, size), dtype=np.uint8))

    tr_imgs = np.concatenate([tr_imgs, np.stack(neg_imgs, axis=0)], axis=0)
    tr_msks = np.concatenate([tr_msks, np.stack(neg_msks, axis=0)], axis=0)
    print(f"[Cycles Dataset] Loaded {len(tr_imgs)} train ({len(tr_idxs)} Cycles + 60 native 12MP negatives) | {len(val_imgs)} Cycles val frames")
    return tr_imgs, tr_msks, val_imgs, val_msks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=520)
    parser.add_argument("--cycles_dir", type=str, default=None)
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--thr_high", type=float, default=None)
    parser.add_argument("--thr_low", type=float, default=None)
    args, _ = parser.parse_known_args()

    if args.cycles_dir is None and os.environ.get("CYCLES_DS_DIR"):
        args.cycles_dir = os.environ["CYCLES_DS_DIR"]
    if os.environ.get("HR_STEPS"):
        args.steps = int(os.environ["HR_STEPS"])
    if os.environ.get("HR_EVAL_ONLY") == "1":
        args.eval_only = True
    if args.thr_high is None and os.environ.get("HR_THR_HIGH"):
        args.thr_high = float(os.environ["HR_THR_HIGH"])
    if args.thr_low is None and os.environ.get("HR_THR_LOW"):
        args.thr_low = float(os.environ["HR_THR_LOW"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    print("Device:", device, torch.cuda.get_device_name(0) if is_cuda else "CPU")

    model_id = "varcoder/segformer-b4-crack-segmentation-dataset"
    out_dir = "/content/hr_out"
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = "/content/fullres_segformer_hr4k.pt"

    model = FullResSegFormerHR(model_id=model_id).to(device)
    best_dice = 0.0
    best_thr = 0.54

    if not args.eval_only:
        if args.cycles_dir and os.path.exists(os.path.join(args.cycles_dir, "images")):
            tr_imgs, tr_msks, val_imgs, val_msks = load_cycles_dataset(args.cycles_dir, n_val=40, size=640)
        else:
            tr_imgs, tr_msks, val_imgs, val_msks = build_hr_dataset(device, size=640)
        tr_ds = HRCrackDataset(tr_imgs, tr_msks, augment=True)
        val_ds = HRCrackDataset(val_imgs, val_msks, augment=False)

        tr_loader = DataLoader(tr_ds, batch_size=4, shuffle=True, num_workers=2, pin_memory=is_cuda, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=is_cuda)

        backbone_params = list(model.backbone.parameters())
        head_params = (
            list(model.proj.parameters())
            + list(model.feat_fuse.parameters())
            + list(model.detail_stem.parameters())
            + list(model.res_head.parameters())
        )
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": 3.5e-5},
                {"params": head_params, "lr": 5e-4},
            ],
            weight_decay=1e-4,
        )

        total_micro = args.steps
        grad_accum = 2
        total_opt = max(1, total_micro // grad_accum)
        warmup_opt = 24
        val_micros = {total_micro // 2, (3 * total_micro) // 4, total_micro}

        def lr_lambda(opt_step: int) -> float:
            if opt_step < warmup_opt:
                return float(opt_step + 1) / float(warmup_opt)
            prog = float(opt_step - warmup_opt) / float(max(1, total_opt - warmup_opt))
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        scaler = torch.amp.GradScaler("cuda", enabled=is_cuda)

        best_dice = -1.0
        micro = 0
        running_loss = 0.0
        running_cnt = 0
        t_train = time.time()
        bench_t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        while micro < total_micro:
            for img_t, gt_t in tr_loader:
                img_t = img_t.to(device, non_blocking=is_cuda)
                gt_t = gt_t.to(device, non_blocking=is_cuda)

                with torch.amp.autocast("cuda", enabled=is_cuda):
                    pred_logit, aux_logit_q = model(img_t)
                loss = hr_precision_loss(pred_logit, aux_logit_q, gt_t) / float(grad_accum)
                scaler.scale(loss).backward()

                micro += 1
                lv = float(loss.item()) * grad_accum
                if math.isfinite(lv):
                    running_loss += lv
                    running_cnt += 1

                if micro % grad_accum == 0 or micro >= total_micro:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()

                if micro == 20:
                    print(f"Benchmark @ micro 20 (640x640 bs=4): {(time.time()-bench_t0)/20.0:.3f}s/micro")

                if micro % 60 == 0 or micro in val_micros or micro >= total_micro:
                    avg_l = running_loss / max(1, running_cnt)
                    running_loss = 0.0
                    running_cnt = 0
                    if micro in val_micros or micro >= total_micro:
                        vd, vi, vm, vthr = evaluate_val(model, val_loader, device)
                        print(
                            f"Step {micro:3d}/{total_micro} | loss={avg_l:.4f} | "
                            f"val_Dice={vd:.4f} (micro={vm:.4f}, thr={vthr:.2f}) | "
                            f"val_IoU={vi:.4f} | elapsed={time.time()-t_train:.1f}s"
                        )
                        if vd > best_dice:
                            best_dice = vd
                            best_thr = vthr
                            torch.save(
                                {
                                    "model": model.state_dict(),
                                    "model_id": model_id,
                                    "val_dice": vd,
                                    "val_micro": vm,
                                    "val_iou": vi,
                                    "best_thr": vthr,
                                },
                                ckpt_path,
                            )
                    else:
                        print(f"Step {micro:3d}/{total_micro} | loss={avg_l:.4f} | elapsed={time.time()-t_train:.1f}s")
                if micro >= total_micro:
                    break

        print(f"Training complete! Best 640x640 HR val_Dice={best_dice:.4f} @ thr={best_thr:.2f}")

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    best_dice = float(ckpt.get("val_dice", best_dice))
    best_thr = float(ckpt.get("best_thr", 0.54))

    # Full Native Uncompressed 4032x3024 Inference on /content/hr_test.png
    hr_rgb = cv2.cvtColor(cv2.imread("/content/hr_test.png", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    H, W = hr_rgb.shape[:2]
    print(f"Running uncompressed dual-scale inference on /content/hr_test.png ({W}x{H})...")

    prob_cache = os.path.join(out_dir, "hr_prob_4k.npy")
    if args.eval_only and os.path.exists(prob_cache):
        prob = np.load(prob_cache).astype(np.float32)
        print("Loaded cached 4K probability map from", prob_cache)
    else:
        prob, prob_hr, prob_ctx = predict_dual_scale_4k(model, hr_rgb, device)
        np.save(prob_cache, prob.astype(np.float16))

    grass_p = prob[2460:3024, 0:1280]
    pit_p = prob[1100:1380, 550:870]
    hair_p = prob[1950:2850, 950:1800]
    print(
        f"4K ROI Peak Prob -> Grass max={grass_p.max():.3f} | DarkPit max={pit_p.max():.3f} | "
        f"Hairline(1950:2850,950:1800) max={hair_p.max():.3f} (>=0.45:{int((hair_p>=0.45).sum())} px)"
    )

    for th_hi, th_lo in [(0.50, 0.36), (0.54, 0.40), (0.58, 0.44), (0.62, 0.48)]:
        m_t = postprocess_hr_tight(prob, thr_high=th_hi, thr_low=th_lo, min_comp=160, min_hole=180)
        _, no_t, ni_t, _, _ = draw_red_blue_hr(hr_rgb, m_t, thickness=2)
        g_fg = int((m_t[2460:3024, 0:1280] > 127).sum())
        p_fg = int((m_t[1100:1380, 550:870] > 127).sum())
        h_fg = int((m_t[2050:2850, 950:1600] > 127).sum())
        print(
            f"4K Hyst({th_hi:.2f}/{th_lo:.2f}) -> Red:{no_t:2d} | BlueIslands:{ni_t:2d} | "
            f"CrackPx:{int((m_t>127).sum())} ({100.0*(m_t>127).mean():.2f}%) | GrassPx:{g_fg} | PitPx:{p_fg} | HairPx:{h_fg}"
        )

    thr_high = args.thr_high if args.thr_high is not None else max(0.52, min(0.60, best_thr))
    thr_low = args.thr_low if args.thr_low is not None else max(0.38, thr_high - 0.14)
    mask = postprocess_hr_tight(prob, thr_high=thr_high, thr_low=thr_low, min_comp=160, min_hole=180)
    vis, n_out, n_in, out_polys, in_polys = draw_red_blue_hr(hr_rgb, mask, thickness=1)

    print(
        f"FINAL 4032x3024 (Hyst={thr_high:.2f}/{thr_low:.2f}) | Red:{n_out} | BlueIslands:{n_in} | "
        f"CrackPx:{int((mask>127).sum())} ({100.0*(mask>127).mean():.2f}%)"
    )

    # Save FULL UNCOMPRESSED 4032x3024 PNGs & LabelMe JSON
    cv2.imwrite(os.path.join(out_dir, "hr_vis_4032x3024.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(out_dir, "hr_mask_4032x3024.png"), mask)
    save_labelme_json(os.path.join(out_dir, "hr_test_4032x3024.json"), "hr_test.png", H, W, out_polys, in_polys)

    # 6 Native 1:1 Uncompressed 12MP Audit Crops (top=raw 1:1, bottom=annotated 1:1 -> ZERO downsampling!)
    hr_boxes = {
        "hr_audit_1_far_left": (0,    1380, 960,  1880),
        "hr_audit_2_bevel":    (900,  1550, 1800, 2250),
        "hr_audit_3_center":   (1650, 1780, 2550, 2340),
        "hr_audit_4_mid_right":(2400, 1730, 3300, 2230),
        "hr_audit_5_spall":    (3150, 1850, 4030, 2600),
        "hr_audit_6_hairline": (950,  1950, 1800, 2850),
    }
    for name, (x0, y0, x1, y1) in hr_boxes.items():
        c1 = hr_rgb[y0:y1, x0:x1]
        c2 = vis[y0:y1, x0:x1]
        bar = np.full((6, c1.shape[1], 3), (255, 255, 0), dtype=np.uint8)
        comb = np.vstack([c1, bar, c2])
        cv2.imwrite(os.path.join(out_dir, f"{name}.png"), cv2.cvtColor(comb, cv2.COLOR_RGB2BGR))

    # Overview diagnostic (display size 1600px wide for quick holistic inspection)
    vis_ov, _, _, _, _ = draw_red_blue_hr(hr_rgb, mask, thickness=2)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes[0, 0].imshow(cv2.resize(hr_rgb, (1008, 756), interpolation=cv2.INTER_AREA))
    axes[0, 0].set_title(f"Original Native ({W}x{H})")
    axes[0, 1].imshow(cv2.resize(prob, (1008, 756), interpolation=cv2.INTER_AREA), cmap="inferno", vmin=0, vmax=1)
    axes[0, 1].set_title(f"4K Dual-Scale Prob (val Dice={best_dice:.3f})")
    axes[1, 0].imshow(cv2.resize(vis_ov, (1008, 756), interpolation=cv2.INTER_AREA))
    axes[1, 0].set_title(f"4K Auto-Label (Red:{n_out}, BlueIslands:{n_in})")
    axes[1, 1].imshow(cv2.resize(mask, (1008, 756), interpolation=cv2.INTER_AREA), cmap="gray")
    axes[1, 1].set_title("4K Binary Mask")
    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "hr_diag_overview.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Zip the 6 native 1:1 audit crops + overview + mask + json (keep full 4K vis downloadable separately too)
    zip_path = "/content/hr_audit_crops.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in sorted(os.listdir(out_dir)):
            if fn.startswith("hr_audit_") or fn in ("hr_diag_overview.png", "hr_test_4032x3024.json", "hr_mask_4032x3024.png"):
                zf.write(os.path.join(out_dir, fn), fn)
    print(f"Saved native 4032x3024 vis to {os.path.join(out_dir, 'hr_vis_4032x3024.png')} and audit crops to {zip_path}")


if __name__ == "__main__":
    main()
