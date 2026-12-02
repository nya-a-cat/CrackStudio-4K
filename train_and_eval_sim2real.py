"""
Train FullResSegFormer (Pretrained SegFormer + 8-channel 1x native-resolution detail & boundary residual head)
on True-3D PBR Real-Texture synthetic crack data + hard-negative concrete/grass/pit frames,
then evaluate Sim2Real transfer on user_sample.jpg with 8-way D4 TTA and hysteresis island-preserving postprocessing.
"""
import argparse
import io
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

import importlib
import synth_25d_pbr
importlib.reload(synth_25d_pbr)
from synth_25d_pbr import (
    extract_real_texture_bank,
    generate_25d_crack_sample,
    sample_clean_canvas,
    _smooth_noise_2d,
)


def _make_gauss_1d(ksize: int, sigma: float) -> torch.Tensor:
    ax = torch.arange(ksize, dtype=torch.float32) - (ksize - 1) / 2.0
    k = torch.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()


class FullResDetailExtractor(nn.Module):
    """Compute 8 illumination- & scale-aware full-res channels:
    [rgb_01 (3), (gray-blur21)/45, (gray-blur7)/25, sobel_mag/45, (blur3-gray)/15, ReLU(gray-blur21-6)/30].
    """

    def __init__(self):
        super().__init__()
        k21 = _make_gauss_1d(21, 5.0)
        k7 = _make_gauss_1d(7, 1.8)
        k3 = _make_gauss_1d(5, 0.9)
        self.register_buffer("g21_x", k21.view(1, 1, 1, 21))
        self.register_buffer("g21_y", k21.view(1, 1, 21, 1))
        self.register_buffer("g7_x", k7.view(1, 1, 1, 7))
        self.register_buffer("g7_y", k7.view(1, 1, 7, 1))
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
            gray_255 = (0.299 * rgb_f[:, 0:1] + 0.587 * rgb_f[:, 1:2] + 0.114 * rgb_f[:, 2:3]) * 255.0
            b21 = self._blur(gray_255, self.g21_x, self.g21_y, 10)
            b7 = self._blur(gray_255, self.g7_x, self.g7_y, 3)
            b3 = self._blur(gray_255, self.g3_x, self.g3_y, 2)

            g_pad = F.pad(gray_255, (1, 1, 1, 1), mode="reflect")
            gx = F.conv2d(g_pad, self.sobel_x)
            gy = F.conv2d(g_pad, self.sobel_y)
            sobel_mag = torch.sqrt(gx * gx + gy * gy + 1e-4)

            # 1x native morphological Black-Hat ridge detector (highlights 1-2px dark hairlines & Voronoi grooves)
            close5 = -F.max_pool2d(-F.max_pool2d(gray_255, kernel_size=5, stride=1, padding=2), kernel_size=5, stride=1, padding=2)
            blackhat5 = (close5 - gray_255).clamp(0.0, 80.0) / 25.0

            diff21 = gray_255 - b21
            diff7 = gray_255 - b7
            lap_fine = (b3 - gray_255) / 15.0
            bevel_hi = F.relu(diff21 - 6.0) / 30.0

            return torch.cat(
                [
                    rgb_f,
                    diff21 / 45.0,
                    diff7 / 25.0,
                    sobel_mag / 45.0,
                    lap_fine,
                    bevel_hi,
                    blackhat5,
                ],
                dim=1,
            )


class FullResSegFormer(nn.Module):
    """Pretrained SegFormer + 8-channel 1x native-resolution dilated detail & boundary residual head."""

    def __init__(self, model_id: str = "varcoder/segformer-b0-DeepCrack"):
        super().__init__()
        self.model_id = model_id
        self.backbone = SegformerForSemanticSegmentation.from_pretrained(model_id, token=False)
        self.detail_extractor = FullResDetailExtractor()

        dims = list(self.backbone.config.hidden_sizes)
        self.proj = nn.ModuleList([nn.Conv2d(d, 32, kernel_size=1) for d in dims])
        self.feat_fuse = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.detail_stem = nn.Sequential(
            nn.Conv2d(9, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=2, dilation=2, bias=False),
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
        logits_q = out.logits  # (B, 2, H/4, W/4)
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


def generate_pure_negative_sample(bank, grass_patch, rng: np.random.Generator, size: int = 512):
    """Generate a clean or hard-negative concrete patch (air-void pits, white fibers, scratches, dry grass) with GT = 0."""
    out_rgb = sample_clean_canvas(bank, size=size, rng=rng)
    px_mm = 0.20
    n_micro = _smooth_noise_2d(size, size, sigma=2.2, rng=rng)

    elev = float(rng.uniform(np.deg2rad(30.0), np.deg2rad(58.0)))
    azim = float(rng.uniform(0.0, 2.0 * np.pi))
    lx, ly, lz = np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)
    w_sun = float(rng.uniform(0.54, 0.72))
    w_sky = 1.0 - w_sun
    e_flat = w_sun * lz + w_sky

    # 3D air-void craters (0 to 5 craters)
    for _ in range(int(rng.integers(1, 5))):
        py = int(rng.integers(24, size - 24))
        px = int(rng.integers(24, size - 24))
        rad = float(rng.uniform(1.8, 4.8))
        yy_p, xx_p = np.mgrid[py - 8 : py + 9, px - 8 : px + 9].astype(np.float32)
        d_p = np.hypot(xx_p - px + 0.8 * n_micro[py - 8 : py + 9, px - 8 : px + 9], yy_p - py)
        z_pit = -float(rng.uniform(0.6, 1.5)) * np.clip(1.0 - (d_p / rad) ** 2, 0.0, 1.0)
        gx_p = cv2.Sobel(z_pit, cv2.CV_32F, 1, 0, ksize=3) / (8.0 * px_mm)
        gy_p = cv2.Sobel(z_pit, cv2.CV_32F, 0, 1, ksize=3) / (8.0 * px_mm)
        nl_p = np.sqrt(gx_p * gx_p + gy_p * gy_p + 1.0)
        nd_p = np.clip((-gx_p * lx - gy_p * ly + lz) / nl_p, 0.0, 1.0)
        ao_p = np.exp(z_pit / 1.8)
        shad_p = np.clip((w_sun * nd_p + w_sky * ao_p) / e_flat, 0.25, 1.05)
        out_rgb[py - 8 : py + 9, px - 8 : px + 9] = np.clip(
            out_rgb[py - 8 : py + 9, px - 8 : px + 9] * shad_p[:, :, None], 22.0, 253.0
        )

    # White fibers & faint trowel scratches
    if rng.random() < 0.65:
        x0, y0 = float(rng.uniform(0, size)), float(rng.uniform(0, size))
        ang = float(rng.uniform(0, 2 * np.pi))
        flen = float(rng.uniform(100, 320))
        x1, y1 = x0 + flen * np.cos(ang), y0 + flen * np.sin(ang)
        f_pts = np.array(
            [[x0, y0], [0.5 * (x0 + x1) + rng.normal(0, 15), 0.5 * (y0 + y1) + rng.normal(0, 15)], [x1, y1]],
            dtype=np.int32,
        )
        fib_layer = np.zeros((size, size), dtype=np.float32)
        cv2.polylines(fib_layer, [f_pts], False, 1.0, thickness=1, lineType=cv2.LINE_AA)
        out_rgb = np.clip(out_rgb + fib_layer[:, :, None] * float(rng.uniform(20.0, 46.0)), 0.0, 255.0)
    if rng.random() < 0.65:
        x0, y0 = int(rng.integers(0, size)), int(rng.integers(0, size))
        x1, y1 = int(rng.integers(0, size)), int(rng.integers(0, size))
        scr = np.zeros((size, size), dtype=np.float32)
        cv2.line(scr, (x0, y0), (x1, y1), 1.0, thickness=1, lineType=cv2.LINE_AA)
        out_rgb = np.clip(out_rgb - scr[:, :, None] * float(rng.uniform(4.0, 12.0)), 0.0, 255.0)

    # 50% real dry-grass corner distractor
    if grass_patch is not None and rng.random() < 0.50:
        g_rgb, g_alpha, g_bg_mean = grass_patch
        gr = g_rgb.astype(np.float32)
        ga = g_alpha.copy()
        flip_x = rng.random() < 0.5
        flip_y = rng.random() < 0.5
        if flip_x:
            gr = gr[:, ::-1]
            ga = ga[:, ::-1]
        if flip_y:
            gr = gr[::-1, :]
            ga = ga[::-1, :]
        gh, gw = gr.shape[:2]
        gy0 = 0 if flip_y else size - gh
        gx0 = (size - gw) if flip_x else 0
        roi_rgb = out_rgb[gy0 : gy0 + gh, gx0 : gx0 + gw]
        roi_mean = roi_rgb.mean(axis=(0, 1))
        gr_matched = np.clip(gr + (roi_mean - g_bg_mean)[None, None, :], 0.0, 255.0)
        out_rgb[gy0 : gy0 + gh, gx0 : gx0 + gw] = roi_rgb * (1.0 - ga[:, :, None]) + gr_matched * ga[:, :, None]

    out_u8 = np.clip(out_rgb, 0.0, 255.0).astype(np.uint8)
    mask_u8 = np.zeros((size, size), dtype=np.uint8)
    return out_u8, mask_u8


class InMemoryCrackDataset(Dataset):
    def __init__(
        self,
        imgs: np.ndarray,
        masks: np.ndarray,
        augment: bool = False,
        crop_size: int = None,
        center_crop: bool = False,
    ):
        self.imgs = imgs
        self.masks = masks
        self.augment = augment
        self.crop_size = crop_size
        self.center_crop = center_crop
        self.fg_coords = None
        self.special_coords = None
        if crop_size is not None and not center_crop:
            ker5 = np.ones((5, 5), dtype=np.uint8)
            self.fg_coords = []
            self.special_coords = []
            for m in masks:
                fg = np.argwhere(m > 127)[::4]
                self.fg_coords.append(fg)
                if len(fg) > 0:
                    thin_edge = (m > 127) & (cv2.erode((m > 127).astype(np.uint8), ker5) == 0)
                    sp = np.argwhere(thin_edge)[::3]
                    self.special_coords.append(sp if len(sp) > 0 else fg)
                else:
                    self.special_coords.append(np.empty((0, 2), dtype=np.int64))

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx: int):
        img = self.imgs[idx]
        msk = self.masks[idx]
        h, w = img.shape[:2]

        if self.crop_size is not None and self.crop_size < min(h, w):
            cs = self.crop_size
            if self.center_crop:
                y0 = (h - cs) // 2
                x0 = (w - cs) // 2
            else:
                fg = self.fg_coords[idx] if self.fg_coords is not None else np.empty((0, 2))
                sp = self.special_coords[idx] if self.special_coords is not None else np.empty((0, 2))
                if len(fg) == 0:
                    # Pure-negative frame: 50% corner-biased crop (catches grass), 50% random
                    if np.random.rand() < 0.50:
                        y0 = 0 if np.random.rand() < 0.5 else (h - cs)
                        x0 = 0 if np.random.rand() < 0.5 else (w - cs)
                    else:
                        y0 = np.random.randint(0, h - cs + 1)
                        x0 = np.random.randint(0, w - cs + 1)
                else:
                    r = np.random.rand()
                    if r < 0.45 and len(sp) > 0:
                        fy, fx = sp[np.random.randint(0, len(sp))]
                        y0 = int(np.clip(fy - cs // 2 + np.random.randint(-72, 73), 0, h - cs))
                        x0 = int(np.clip(fx - cs // 2 + np.random.randint(-72, 73), 0, w - cs))
                    elif r < 0.85:
                        fy, fx = fg[np.random.randint(0, len(fg))]
                        y0 = int(np.clip(fy - cs // 2 + np.random.randint(-80, 81), 0, h - cs))
                        x0 = int(np.clip(fx - cs // 2 + np.random.randint(-80, 81), 0, w - cs))
                    else:
                        y0 = np.random.randint(0, h - cs + 1)
                        x0 = np.random.randint(0, w - cs + 1)
            img = img[y0 : y0 + cs, x0 : x0 + cs]
            msk = msk[y0 : y0 + cs, x0 : x0 + cs]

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

            # Sim2Real Photometric Domain Randomization
            gain = float(np.random.uniform(0.86, 1.15))
            bias = float(np.random.uniform(-12.0, 12.0))
            wb = np.random.uniform(0.96, 1.04, size=(1, 1, 3)).astype(np.float32)
            img = np.clip(img * gain * wb + bias, 0.0, 255.0)
            p_sharp = np.random.rand()
            if p_sharp < 0.125:
                img = cv2.GaussianBlur(img, (0, 0), sigmaX=0.45, sigmaY=0.45)
            elif p_sharp < 0.25:
                sm = cv2.GaussianBlur(img, (0, 0), sigmaX=0.9, sigmaY=0.9)
                img = np.clip(1.35 * img - 0.35 * sm, 0.0, 255.0)
            img_t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        else:
            img = np.ascontiguousarray(img)
            msk = np.ascontiguousarray(msk)
            img_t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        msk_t = (torch.from_numpy(msk).unsqueeze(0).float() > 127.0).float()
        return img_t, msk_t


def load_dataset_zip(zip_path: str):
    """Load packed synth_3d_dataset_400.zip -> (tr_imgs, tr_msks, val_imgs, val_msks)."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())

        def _read_split(split: str):
            idx = 0
            imgs, msks = [], []
            while True:
                ip = f"{split}/images/{idx:04d}.jpg"
                mp = f"{split}/masks/{idx:04d}.png"
                if ip not in names or mp not in names:
                    break
                ib = np.frombuffer(zf.read(ip), dtype=np.uint8)
                mb = np.frombuffer(zf.read(mp), dtype=np.uint8)
                bgr = cv2.imdecode(ib, cv2.IMREAD_COLOR)
                msk = cv2.imdecode(mb, cv2.IMREAD_GRAYSCALE)
                imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                msks.append(msk)
                idx += 1
            return np.stack(imgs, axis=0), np.stack(msks, axis=0)

        return (*_read_split("train"), *_read_split("val"))


def build_synthetic_split(n_train: int = 360, n_val: int = 40, size: int = 512):
    bank, grass_patch = extract_real_texture_bank()
    total = n_train + n_val
    imgs = np.empty((total, size, size, 3), dtype=np.uint8)
    masks = np.empty((total, size, size), dtype=np.uint8)

    rng = np.random.default_rng(42)
    t0 = time.time()
    for i in range(total):
        rgb, msk = generate_25d_crack_sample(bank, grass_patch, rng, size=size)
        imgs[i] = rgb
        masks[i] = msk
        if (i + 1) % 100 == 0 or (i + 1) == total:
            dt = time.time() - t0
            print(f"Synthesized {i+1}/{total} pairs ({dt:.1f}s, {dt/(i+1)*1000:.1f} ms/img)")
    return imgs[:n_train], masks[:n_train], imgs[n_train:], masks[n_train:]


def boundary_aware_loss(pred_logit: torch.Tensor, aux_logit_q: torch.Tensor, gt: torch.Tensor):
    with torch.amp.autocast("cuda", enabled=False):
        pred_logit = pred_logit.float().clamp(-20.0, 20.0)
        aux_logit_q = aux_logit_q.float().clamp(-20.0, 20.0)
        gt = gt.float()

        ero3 = -F.max_pool2d(-gt, kernel_size=3, stride=1, padding=1)
        thin_core = (gt - ero3).clamp(0.0, 1.0)
        ero5 = -F.max_pool2d(-gt, kernel_size=5, stride=1, padding=2)
        thin_or_edge = (gt - ero5).clamp(0.0, 1.0)
        dil15 = F.max_pool2d(gt, kernel_size=15, stride=1, padding=7)
        near_neg = (dil15 - gt).clamp(0.0, 1.0)

        w_map = 1.0 + 9.0 * thin_core + 4.0 * thin_or_edge + 5.0 * near_neg
        pos_weight = torch.tensor([1.5], device=gt.device, dtype=torch.float32)
        loss_bce = (F.binary_cross_entropy_with_logits(pred_logit, gt, pos_weight=pos_weight, reduction="none") * w_map).mean()

        prob = torch.sigmoid(pred_logit)
        inter = (prob * gt).sum(dim=(1, 2, 3))
        denom = prob.sum(dim=(1, 2, 3)) + gt.sum(dim=(1, 2, 3))
        loss_dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()

        # Dedicated Thin-Crack & Rim Dice (prevents wide primary cracks from drowning 1px hairlines)
        thin_zone = (1.0 - ero3).clamp(0.0, 1.0)
        p_t = prob * thin_zone
        g_t = gt * thin_zone
        inter_t = (p_t * g_t).sum(dim=(1, 2, 3))
        denom_t = p_t.sum(dim=(1, 2, 3)) + g_t.sum(dim=(1, 2, 3))
        loss_thin_dice = (1.0 - (2.0 * inter_t + 1.0) / (denom_t + 1.0)).mean()

        gt_q = F.interpolate(gt, size=aux_logit_q.shape[-2:], mode="area")
        aux_bce = F.binary_cross_entropy_with_logits(aux_logit_q, (gt_q > 0.25).float())
        aux_p = torch.sigmoid(aux_logit_q)
        aux_dice = (
            1.0
            - (2.0 * (aux_p * gt_q).sum(dim=(1, 2, 3)) + 1.0)
            / (aux_p.sum(dim=(1, 2, 3)) + gt_q.sum(dim=(1, 2, 3)) + 1.0)
        ).mean()
        aux_loss = 0.5 * aux_bce + 0.5 * aux_dice

        return 0.40 * loss_bce + 0.30 * loss_dice + 0.20 * loss_thin_dice + 0.10 * aux_loss


@torch.no_grad()
def evaluate_val(model: nn.Module, val_loader: DataLoader, device: torch.device):
    """Evaluate on ALL full 512x512 val images across multiple thresholds (no empty-crop artifacts)."""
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
    for thr in (0.38, 0.44, 0.50, 0.56, 0.62):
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
    return best  # (mean_dice, mean_iou, micro_dice, best_thr)


def _apply_d4_batch(patch: np.ndarray):
    """Build 8 D4 dihedral symmetries: 4 rotations x (identity, hflip)."""
    variants = []
    meta = []
    for flip in (False, True):
        base = patch[:, ::-1] if flip else patch
        for k in range(4):
            variants.append(np.ascontiguousarray(np.rot90(base, k)))
            meta.append((k, flip))
    return variants, meta


def _invert_d4_prob(prob_arr: np.ndarray, meta):
    out = np.zeros_like(prob_arr[0])
    for idx, (k, flip) in enumerate(meta):
        p = np.rot90(prob_arr[idx], (4 - k) % 4)
        if flip:
            p = p[:, ::-1]
        out += p
    return out / float(len(meta))


@torch.no_grad()
def predict_sliding_tta(
    model: nn.Module,
    img_rgb: np.ndarray,
    device: torch.device,
    tile_size: int = 512,
    stride: int = 192,
    n_tta: int = 8,
):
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
            if n_tta == 4:
                variants = [
                    patch,
                    np.ascontiguousarray(patch[:, ::-1]),
                    np.ascontiguousarray(patch[::-1, :]),
                    np.ascontiguousarray(patch[::-1, ::-1]),
                ]
            else:
                variants, meta = _apply_d4_batch(patch)
            batch = torch.from_numpy(np.stack(variants, axis=0)).permute(0, 3, 1, 2).float().to(device) / 255.0
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits, _ = model(batch)
                probs = torch.sigmoid(logits)[:, 0].float().cpu().numpy()

            if n_tta == 4:
                p = 0.25 * (probs[0] + probs[1][:, ::-1] + probs[2][::-1, :] + probs[3][::-1, ::-1])
            else:
                p = _invert_d4_prob(probs, meta)
            ph, pw = p.shape
            wp = weight_2d[:ph, :pw] if (ph == tile_size and pw == tile_size) else np.ones((ph, pw), dtype=np.float32)
            acc[y0:y1, x0:x1] += p * wp
            wsum[y0:y1, x0:x1] += wp

    return acc / np.maximum(wsum, 1e-6)


def postprocess_hysteresis(
    prob: np.ndarray,
    thr_high: float = 0.52,
    thr_low: float = 0.32,
    min_comp: int = 35,
    min_hole: int = 26,
) -> np.ndarray:
    """Hysteresis + near-crack hairline branch recovery + island-preserving topological cleanup."""
    strong = prob >= thr_high
    weak = (prob >= thr_low).astype(np.uint8)
    nl, lab, st, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)

    clean = np.zeros(prob.shape, dtype=np.uint8)
    for i in range(1, nl):
        area = int(st[i, cv2.CC_STAT_AREA])
        comp = lab == i
        if not (comp & strong).any():
            continue
        if area >= min_comp or (area >= 24 and float(prob[comp].max()) >= 0.65):
            clean[comp] = 255

    # Recover semi-detached 1px secondary hairline branches within 32 px of primary cracks
    if (clean > 0).any():
        near_primary = cv2.dilate(clean, np.ones((65, 65), dtype=np.uint8)) > 0
        hair_weak = (prob >= (thr_low * 0.80)).astype(np.uint8)
        nl_h, lab_h, st_h, _ = cv2.connectedComponentsWithStats(hair_weak, connectivity=8)
        for i in range(1, nl_h):
            area = int(st_h[i, cv2.CC_STAT_AREA])
            if area < 16:
                continue
            comp = lab_h == i
            if (comp & near_primary).any() and float(prob[comp].max()) >= (thr_high * 0.78):
                clean[comp] = 255

    # Gentle probability-gated 3x3 closing to seal 1px Voronoi groove micro-gaps without rim bleeding
    ker3 = np.ones((3, 3), dtype=np.uint8)
    closed = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, ker3)
    add_mask = (closed > 0) & (clean == 0) & (prob >= (thr_low * 0.80))
    clean[add_mask] = 255

    # Fill tiny interior pinholes < min_hole while preserving real detached concrete islands
    contours, hierarchy = cv2.findContours(clean, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is not None:
        for idx, cnt in enumerate(contours):
            if hierarchy[0][idx][3] != -1 and cv2.contourArea(cnt) < min_hole:
                cv2.drawContours(clean, [cnt], -1, 255, thickness=-1)
    return clean


def draw_red_blue(img_rgb: np.ndarray, mask: np.ndarray):
    vis = img_rgb.copy()
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    n_out, n_in = 0, 0
    out_polys, in_polys = [], []
    if hierarchy is not None:
        for idx, cnt in enumerate(contours):
            pts = cnt.squeeze(1)
            if pts.ndim != 2 or len(pts) < 3:
                continue
            if hierarchy[0][idx][3] == -1:
                cv2.drawContours(vis, [cnt], -1, (255, 25, 25), 1)
                n_out += 1
                out_polys.append(pts.tolist())
            else:
                cv2.drawContours(vis, [cnt], -1, (35, 80, 255), 1)
                n_in += 1
                in_polys.append(pts.tolist())
    return vis, n_out, n_in, out_polys, in_polys


def save_labelme_json(out_path: str, img_name: str, h: int, w: int, out_polys, in_polys):
    shapes = []
    for poly in out_polys:
        shapes.append({"label": "crack_outer", "points": poly[::2], "group_id": None, "shape_type": "polygon", "flags": {}})
    for poly in in_polys:
        shapes.append({"label": "concrete_island", "points": poly[::2], "group_id": None, "shape_type": "polygon", "flags": {}})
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--thr_high", type=float, default=None)
    parser.add_argument("--thr_low", type=float, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--finetune", action="store_true")
    args, _ = parser.parse_known_args()

    if os.environ.get("SIM2REAL_EVAL_ONLY") == "1":
        args.eval_only = True
    if os.environ.get("SIM2REAL_FINETUNE") == "1":
        args.finetune = True
    if args.thr_high is None and os.environ.get("THR_HIGH"):
        args.thr_high = float(os.environ["THR_HIGH"])
    if args.thr_low is None and os.environ.get("THR_LOW"):
        args.thr_low = float(os.environ["THR_LOW"])

    is_colab = os.path.exists("/content")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    print(
        "Device:",
        device,
        torch.cuda.get_device_name(0) if is_cuda else f"CPU ({os.cpu_count()} logical cores)",
    )
    if not is_cuda:
        torch.set_num_threads(max(4, os.cpu_count() or 4))

    model_id = (
        "varcoder/segformer-b4-crack-segmentation-dataset"
        if is_cuda
        else "varcoder/segformer-b0-DeepCrack"
    )
    out_dir = "/content/sim2real_out" if is_colab else "crack_auto_label/sim2real_results"
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = "/content/fullres_segformer_sim2real.pt" if is_colab else os.path.join(out_dir, "fullres_segformer_sim2real.pt")

    print("Loading backbone:", model_id)
    model = FullResSegFormer(model_id=model_id).to(device)
    best_dice = 0.0
    best_thr = 0.50

    if not args.eval_only:
        zip_candidates = [
            "/content/synth_3d_dataset_400.zip",
            "crack_auto_label/sim2real_results/synth_3d_dataset_400.zip",
            "crack_auto_label/sim2real_bundle/dataset/synth_3d_dataset_400.zip",
        ]
        npz_candidates = [
            "/content/synth_ds_3d.npz",
            "crack_auto_label/sim2real_results/synth_ds_3d.npz",
        ]
        zip_path = next((p for p in zip_candidates if os.path.exists(p)), None)
        npz_path = next((p for p in npz_candidates if os.path.exists(p)), None)

        if zip_path is not None:
            print("Loading 400 True-3D PBR pairs from", zip_path)
            tr_imgs, tr_msks, val_imgs, val_msks = load_dataset_zip(zip_path)
        elif npz_path is not None:
            print("Loading cached 3D PBR dataset from", npz_path)
            d = np.load(npz_path)
            tr_imgs, tr_msks, val_imgs, val_msks = d["tr_imgs"], d["tr_msks"], d["val_imgs"], d["val_msks"]
        else:
            tr_imgs, tr_msks, val_imgs, val_msks = build_synthetic_split(n_train=360, n_val=40, size=512)

        bank, grass_patch = extract_real_texture_bank()
        aug_rng = np.random.default_rng(777 if not args.finetune else 2027)
        if args.finetune and os.path.exists(ckpt_path):
            ckpt_init = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(ckpt_init["model"])
            print(f"Loaded checkpoint for hairline/spall-arc fine-tuning (prev val_Dice={ckpt_init.get('val_dice', 0.0):.4f})")

            # 200 base frames + 140 fresh fixed-physics hairline/spall frames + 80 pure-negative frames
            tr_imgs = tr_imgs[:200]
            tr_msks = tr_msks[:200]
            extra_imgs, extra_msks = [], []
            t_syn = time.time()
            for _ in range(140):
                ti, tm = generate_25d_crack_sample(bank, grass_patch, aug_rng, size=512, thin_emphasis=True)
                extra_imgs.append(ti)
                extra_msks.append(tm)
            for _ in range(80):
                ni, nm = generate_pure_negative_sample(bank, grass_patch, aug_rng, size=512)
                extra_imgs.append(ni)
                extra_msks.append(nm)
            tr_imgs = np.concatenate([tr_imgs, np.stack(extra_imgs, axis=0)], axis=0)
            tr_msks = np.concatenate([tr_msks, np.stack(extra_msks, axis=0)], axis=0)

            v_imgs, v_msks = [], []
            for _ in range(20):
                vi, vm = generate_25d_crack_sample(bank, grass_patch, aug_rng, size=512, thin_emphasis=True)
                v_imgs.append(vi)
                v_msks.append(vm)
            val_imgs = np.concatenate([val_imgs, np.stack(v_imgs, axis=0)], axis=0)
            val_msks = np.concatenate([val_msks, np.stack(v_msks, axis=0)], axis=0)
            print(
                f"Fine-tune dataset ready ({time.time()-t_syn:.1f}s synth): {len(tr_imgs)} train "
                f"(200 base + 140 fixed-physics hairline + 80 hard-neg) | {len(val_imgs)} val frames"
            )
        else:
            # Append 80 targeted thin-hairline & Voronoi-arc positive frames + 80 pure-negative frames (GT = 0)
            extra_imgs, extra_msks = [], []
            t_syn = time.time()
            for _ in range(80):
                ti, tm = generate_25d_crack_sample(bank, grass_patch, aug_rng, size=512, thin_emphasis=True)
                extra_imgs.append(ti)
                extra_msks.append(tm)
            for _ in range(80):
                ni, nm = generate_pure_negative_sample(bank, grass_patch, aug_rng, size=512)
                extra_imgs.append(ni)
                extra_msks.append(nm)
            tr_imgs = np.concatenate([tr_imgs, np.stack(extra_imgs, axis=0)], axis=0)
            tr_msks = np.concatenate([tr_msks, np.stack(extra_msks, axis=0)], axis=0)
            print(
                f"Dataset ready ({time.time()-t_syn:.1f}s synth): {len(tr_imgs)} train frames "
                f"(360 base + 80 hairline-emphasis + 80 hard-negative) | {len(val_imgs)} full 512x512 val frames"
            )

        crop_size = None if is_cuda else 256
        tr_ds = InMemoryCrackDataset(tr_imgs, tr_msks, augment=True, crop_size=crop_size, center_crop=False)
        # Full 512x512 validation without cropping -> zero empty center-crop bias!
        val_ds = InMemoryCrackDataset(val_imgs, val_msks, augment=False, crop_size=None, center_crop=False)

        batch_size = 6 if is_cuda else 4
        nw = 2 if is_cuda else 0
        tr_loader = DataLoader(
            tr_ds, batch_size=batch_size, shuffle=True, num_workers=nw, pin_memory=is_cuda, drop_last=True
        )
        val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=nw, pin_memory=is_cuda)

        # Register ALL backbone params upfront in optimizer, with two-stage progressive unfreeze on CPU
        backbone_params = list(model.backbone.parameters())
        stage0_params = [
            p
            for pname, p in model.backbone.named_parameters()
            if "patch_embeddings.0." in pname or "block.0." in pname
        ]
        head_params = (
            list(model.proj.parameters())
            + list(model.feat_fuse.parameters())
            + list(model.detail_stem.parameters())
            + list(model.res_head.parameters())
        )
        bb_lr = 2.5e-5 if args.finetune else 3.5e-5
        hd_lr = 3e-4 if args.finetune else 5e-4
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": bb_lr},
                {"params": head_params, "lr": hd_lr},
            ],
            weight_decay=1e-4,
        )

        if args.finetune:
            total_steps = args.steps if args.steps is not None else 260
            warmup_steps = 20
            val_steps = {total_steps // 2, total_steps}
            unfreeze_step = -1
        else:
            total_steps = args.steps if args.steps is not None else (600 if is_cuda else 320)
            unfreeze_step = int(0.5625 * total_steps) if (not is_cuda and stage0_params) else -1
            if unfreeze_step > 0:
                for p in stage0_params:
                    p.requires_grad = False
                print(f"Stage-1 CPU speed mode: froze {sum(p.numel() for p in stage0_params)} stage-0 H/4 params until step {unfreeze_step}")
            warmup_steps = 30
            val_steps = {total_steps // 2, (3 * total_steps) // 4, total_steps}

        print_every = 40

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        scaler = torch.amp.GradScaler("cuda", enabled=is_cuda)

        best_dice = -1.0
        step = 0
        running_loss = 0.0
        running_cnt = 0
        t_train = time.time()
        bench_t0 = time.time()
        model.train()

        while step < total_steps:
            for img_t, gt_t in tr_loader:
                img_t = img_t.to(device, non_blocking=is_cuda)
                gt_t = gt_t.to(device, non_blocking=is_cuda)
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=is_cuda):
                    pred_logit, aux_logit_q = model(img_t)
                loss = boundary_aware_loss(pred_logit, aux_logit_q, gt_t)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                step += 1
                loss_val = float(loss.item())
                if math.isfinite(loss_val):
                    running_loss += loss_val
                    running_cnt += 1

                if step == 20:
                    print(f"Benchmark @ step 20: {(time.time() - bench_t0)/20.0:.3f}s/step")

                if step == unfreeze_step:
                    for p in stage0_params:
                        p.requires_grad = True
                    print(f"Unfroze stage-0 H/4 parameters at step {step} for full-model fine-tuning")

                if step % print_every == 0 or step in val_steps or step >= total_steps:
                    avg_loss = running_loss / max(1, running_cnt)
                    running_loss = 0.0
                    running_cnt = 0
                    if step in val_steps or step >= total_steps:
                        val_dice, val_iou, val_micro, thr_val = evaluate_val(model, val_loader, device)
                        print(
                            f"Step {step:3d}/{total_steps} | loss={avg_loss:.4f} | "
                            f"val_Dice={val_dice:.4f} (micro={val_micro:.4f}, thr={thr_val:.2f}) | "
                            f"val_IoU={val_iou:.4f} | elapsed={time.time()-t_train:.1f}s"
                        )
                        if val_dice > best_dice:
                            best_dice = val_dice
                            best_thr = thr_val
                            torch.save(
                                {
                                    "model": model.state_dict(),
                                    "model_id": model_id,
                                    "val_dice": val_dice,
                                    "val_micro": val_micro,
                                    "val_iou": val_iou,
                                    "best_thr": thr_val,
                                },
                                ckpt_path,
                            )
                    else:
                        print(f"Step {step:3d}/{total_steps} | loss={avg_loss:.4f} | elapsed={time.time()-t_train:.1f}s")
                if step >= total_steps:
                    break

        print(f"Training complete! Best 512x512 val_Dice={best_dice:.4f} @ thr={best_thr:.2f}")

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    best_dice = float(ckpt.get("val_dice", best_dice))
    best_thr = float(ckpt.get("best_thr", 0.50))

    # Evaluate Sim2Real transfer on user_sample.jpg
    user_path = "/content/user_sample.jpg" if os.path.exists("/content/user_sample.jpg") else "crack_auto_label/user_sample.jpg"
    user_rgb = cv2.cvtColor(cv2.imread(user_path), cv2.COLOR_BGR2RGB)
    h, w = user_rgb.shape[:2]

    prob_cache = os.path.join(out_dir, "user_prob.npy")
    if args.eval_only and os.path.exists(prob_cache):
        prob = np.load(prob_cache).astype(np.float32)
        inf_dt = 0.0
        print("Loaded cached probability map from", prob_cache)
    else:
        t0 = time.time()
        inf_stride = 192 if is_cuda else 256
        inf_tta = 8 if is_cuda else 4
        prob = predict_sliding_tta(model, user_rgb, device, tile_size=512, stride=inf_stride, n_tta=inf_tta)
        inf_dt = time.time() - t0
        np.save(prob_cache, prob.astype(np.float16))

    grass_prob = prob[640:768, 0:320]
    pit_prob = prob[280:350, 140:220]
    hair_prob = prob[525:630, 270:345]
    print(
        f"ROI Peak Prob -> Grass max={grass_prob.max():.3f} | DarkPit max={pit_prob.max():.3f} | "
        f"Hairline_s2r6 p99={np.percentile(hair_prob, 99):.3f} max={hair_prob.max():.3f} (>=0.30:{int((hair_prob>=0.30).sum())})"
    )

    sweep_pairs = [
        (0.46, 0.30),
        (0.50, 0.34),
        (0.54, 0.36),
        (0.58, 0.40),
    ]
    for th_hi, th_lo in sweep_pairs:
        m_t = postprocess_hysteresis(prob, thr_high=th_hi, thr_low=th_lo, min_comp=35, min_hole=26)
        _, no_t, ni_t, _, _ = draw_red_blue(user_rgb, m_t)
        g_fg = int((m_t[640:768, 0:320] > 127).sum())
        p_fg = int((m_t[280:350, 140:220] > 127).sum())
        print(
            f"Hyst({th_hi:.2f}/{th_lo:.2f}) -> Red:{no_t:2d} | BlueIslands:{ni_t:2d} | "
            f"CrackPx:{int((m_t>127).sum())} ({100.0*(m_t>127).mean():.2f}%) | GrassPx:{g_fg} | PitPx:{p_fg}"
        )

    thr_high = args.thr_high if args.thr_high is not None else 0.46
    thr_low = args.thr_low if args.thr_low is not None else 0.22
    mask = postprocess_hysteresis(prob, thr_high=thr_high, thr_low=thr_low, min_comp=35, min_hole=26)
    vis, n_out, n_in, out_polys, in_polys = draw_red_blue(user_rgb, mask)
    g_fg = int((mask[640:768, 0:320] > 127).sum())
    p_fg = int((mask[280:350, 140:220] > 127).sum())

    print(
        f"FINAL Sim2Real in {inf_dt:.2f}s (Hyst={thr_high:.2f}/{thr_low:.2f}) | "
        f"Red outer:{n_out} | Blue islands:{n_in} | Crack px:{int((mask>127).sum())} "
        f"({100.0*(mask>127).mean():.2f}%) | GrassPx:{g_fg} | PitPx:{p_fg}"
    )

    cv2.imwrite(os.path.join(out_dir, "user_vis_sim2real.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(out_dir, "user_mask_sim2real.png"), mask)
    save_labelme_json(os.path.join(out_dir, "user_sample_sim2real.json"), "user_sample.jpg", h, w, out_polys, in_polys)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes[0, 0].imshow(user_rgb)
    axes[0, 0].set_title(f"Original Image ({w}x{h})")
    axes[0, 1].imshow(prob, cmap="inferno", vmin=0, vmax=1)
    axes[0, 1].set_title(f"Sim2Real FullResSegFormer Prob (512x512 val Dice={best_dice:.3f})")
    axes[1, 0].imshow(vis)
    axes[1, 0].set_title(f"Sim2Real Auto-Label (Red:{n_out}, Blue Islands:{n_in})")
    axes[1, 1].imshow(mask, cmap="gray")
    axes[1, 1].set_title("Final Binary Mask")
    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "sim2real_diag.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)

    u_boxes = {
        "s2r_1_far_left":       (0,   350, 240, 470),
        "s2r_2_mid_left":       (210, 380, 450, 560),
        "s2r_3_center":         (410, 450, 650, 590),
        "s2r_4_mid_right":      (610, 440, 840, 560),
        "s2r_5_far_right":      (780, 460, 1024, 660),
        "s2r_6_lower_hairline": (210, 470, 430, 740),
    }
    for name, (x0, y0, x1, y1) in u_boxes.items():
        c1 = cv2.resize(user_rgb[y0:y1, x0:x1], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        c2 = cv2.resize(vis[y0:y1, x0:x1], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        bar = np.full((6, c1.shape[1], 3), (255, 255, 0), dtype=np.uint8)
        comb = np.vstack([c1, bar, c2])
        cv2.imwrite(os.path.join(out_dir, f"{name}.png"), cv2.cvtColor(comb, cv2.COLOR_RGB2BGR))

    zip_path = "/content/sim2real_out.zip" if is_colab else os.path.join(out_dir, "sim2real_out.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in sorted(os.listdir(out_dir)):
            if fn.endswith(".npy") or fn.endswith(".zip") or fn.endswith(".pt"):
                continue
            zf.write(os.path.join(out_dir, fn), fn)
    print(f"Zipped all Sim2Real audit outputs to {zip_path}")


if __name__ == "__main__":
    main()
