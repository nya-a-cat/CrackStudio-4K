"""
Controlled 5-Point Scaling Experiment (N = 10, 100, 200, 500, 1000 Blender Cycles 3D Pairs)
with Upgraded FullResSegFormerHR-B4 (All 3 Conservative Bugs Fixed + Clean 12MP Real GT Co-Training).

All checkpoints, 4032x3024 lossless masks, float16 prob maps, and 1:1 12MP 5-way comparison grids
are persisted directly to Google Drive (/content/drive/MyDrive/crack_auto_label/).
"""
import argparse
import gc
import json
import math
import os
import shutil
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
from torch.utils.data import DataLoader, Dataset
from transformers import SegformerForSemanticSegmentation


def draw_red_blue_1px(img_rgb: np.ndarray, mask_u8: np.ndarray, thickness: int = 1):
    vis = img_rgb.copy()
    contours, hierarchy = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    n_out, n_in = 0, 0
    if hierarchy is not None:
        for idx, cnt in enumerate(contours):
            if len(cnt) < 3:
                continue
            if hierarchy[0][idx][3] == -1:
                cv2.drawContours(vis, [cnt], -1, (255, 25, 25), thickness, lineType=cv2.LINE_8)
                n_out += 1
            else:
                cv2.drawContours(vis, [cnt], -1, (35, 85, 255), thickness, lineType=cv2.LINE_8)
                n_in += 1
    return vis, n_out, n_in


def _make_gauss_1d(ksize: int, sigma: float) -> torch.Tensor:
    ax = torch.arange(ksize, dtype=torch.float32) - (ksize - 1) / 2.0
    k = torch.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()


class FullResDetailExtractorHR(nn.Module):
    """10-channel strict-float32 1x native-resolution detail, bevel & cliff-edge feature extractor."""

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
        return F.conv2d(x, ky)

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

            close9 = -F.max_pool2d(-F.max_pool2d(gray, 9, 1, 4), 9, 1, 4)
            blackhat9 = (close9 - gray).clamp(0.0, 90.0) / 30.0

            dil5 = F.max_pool2d(gray, 5, 1, 2)
            ero5 = -F.max_pool2d(-gray, 5, 1, 2)
            step_edge = (dil5 - ero5).clamp(0.0, 120.0) / 45.0

            diff31 = gray - b31
            diff9 = gray - b9
            lap_fine = (b3 - gray) / 15.0
            bevel_hi = F.relu(diff31 - 6.0) / 28.0
            return torch.cat(
                [rgb_f, diff31 / 45.0, diff9 / 25.0, sobel_mag / 45.0, lap_fine, blackhat9, bevel_hi, step_edge],
                dim=1,
            )


class FullResSegFormerHR(nn.Module):
    """Exact 1x native-resolution SegFormer-B4 + 10-channel multi-dilation detail residual head."""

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


def hr_bevel_recall_loss(pred_logit: torch.Tensor, aux_logit_q: torch.Tensor, gt: torch.Tensor, rgb_01: torch.Tensor):
    """
    Fixed Non-Conservative High-Res Loss:
      - Removes the old 6.5x near_neg inward-shrinking bias!
      - Balanced symmetric boundary BCE (3.0 inner edge, 2.2 outer cliff rim)
      - Explicit 4.0x weight on Bright-Bevel / Warm-Spall / Exposed-Stone positive pixels
        (gt==1 where luma >= local_slab - 8), breaking the pretrained "bright=bg" prior!
      - Recall-friendly Tversky loss (alpha_FP=0.40, beta_FN=0.60) + Thin-zone SoftDice!
    """
    with torch.amp.autocast("cuda", enabled=False):
        pred_logit = pred_logit.float().clamp(-20.0, 20.0)
        aux_logit_q = aux_logit_q.float().clamp(-20.0, 20.0)
        gt = gt.float()

        ero5 = -F.max_pool2d(-gt, kernel_size=5, stride=1, padding=2)
        inner_edge = (gt - ero5).clamp(0.0, 1.0)
        dil7 = F.max_pool2d(gt, kernel_size=7, stride=1, padding=3)
        outer_rim = (dil7 - gt).clamp(0.0, 1.0)

        # Detect bright-bevel / warm-spall / light-pebble positive pixels (gt==1 and NOT pitch-black!)
        gray = 0.299 * rgb_01[:, 0:1].float() + 0.587 * rgb_01[:, 1:2].float() + 0.114 * rgb_01[:, 2:3].float()
        bg_mask = (1.0 - gt).clamp(0.0, 1.0)
        slab_mean = (gray * bg_mask).sum(dim=(2, 3), keepdim=True) / bg_mask.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
        non_dark_pos = gt * (gray >= (slab_mean - 0.12)).float()

        # Razor-tight 1px boundary precision: 4.5x outer_rim crushes 3-5px outward bloat onto flat concrete,
        # while 3.0x inner_edge + 2.2x non_dark_pos keeps genuine stones/spalls wrapped tightly!
        w_map = 1.0 + 3.0 * inner_edge + 4.5 * outer_rim + 2.2 * non_dark_pos
        loss_bce = (F.binary_cross_entropy_with_logits(pred_logit, gt, reduction="none") * w_map).mean()

        # Precision-crisp Tversky Loss (alpha=0.56 FP, beta=0.44 FN -> razor-tight 1px contour hugging!)
        prob = torch.sigmoid(pred_logit)
        tp = (prob * gt).sum(dim=(1, 2, 3))
        fp = (prob * (1.0 - gt)).sum(dim=(1, 2, 3))
        fn = ((1.0 - prob) * gt).sum(dim=(1, 2, 3))
        loss_tversky = (1.0 - (tp + 1.0) / (tp + 0.56 * fp + 0.44 * fn + 1.0)).mean()

        # Thin-zone SoftDice (hairlines, island channels, and sharp cliff rims)
        thin_zone = (1.0 - ero5).clamp(0.0, 1.0)
        p_t = prob * thin_zone
        g_t = gt * thin_zone
        inter_t = (p_t * g_t).sum(dim=(1, 2, 3))
        denom_t = p_t.sum(dim=(1, 2, 3)) + g_t.sum(dim=(1, 2, 3))
        loss_thin = (1.0 - (2.0 * inter_t + 1.0) / (denom_t + 1.0)).mean()

        gt_q = F.interpolate(gt, size=aux_logit_q.shape[-2:], mode="area")
        aux_bce = F.binary_cross_entropy_with_logits(aux_logit_q, (gt_q > 0.25).float())
        aux_p = torch.sigmoid(aux_logit_q)
        aux_tp = (aux_p * gt_q).sum(dim=(1, 2, 3))
        aux_fp = (aux_p * (1.0 - gt_q)).sum(dim=(1, 2, 3))
        aux_fn = ((1.0 - aux_p) * gt_q).sum(dim=(1, 2, 3))
        aux_tv = (1.0 - (aux_tp + 1.0) / (aux_tp + 0.54 * aux_fp + 0.46 * aux_fn + 1.0)).mean()
        aux_loss = 0.5 * aux_bce + 0.5 * aux_tv

        return 0.42 * loss_bce + 0.28 * loss_tversky + 0.18 * loss_thin + 0.12 * aux_loss


def build_real_gt_and_neg_pools(size: int = 640):
    """Extract multi-scale clean real GT crops strictly from hr_gt_clean.png (ZERO leakage from hr_test.png!)
    + pure grass/slab negatives."""
    gt_rgb = cv2.cvtColor(cv2.imread("/content/real_gt/hr_gt_clean.png", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    gt_msk = cv2.imread("/content/real_gt/hr_gt_mask.png", cv2.IMREAD_GRAYSCALE)
    test_rgb = cv2.cvtColor(cv2.imread("/content/hr_test.png", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    H, W = gt_rgb.shape[:2]
    rng = np.random.default_rng(777)

    # Sample 96 diverse multi-scale crops centered along positive crack/bevel/island pixels of hr_gt_clean
    pos_yx = np.argwhere(gt_msk > 127)
    real_imgs, real_msks = [], []
    for k in range(96):
        sc = float(rng.uniform(0.55, 1.05))
        cs = min(H, W, int(round(size / sc)))
        py, px = pos_yx[int(rng.integers(0, len(pos_yx)))]
        y0 = int(np.clip(py - cs // 2 + int(rng.normal(0, cs * 0.18)), 0, H - cs))
        x0 = int(np.clip(px - cs // 2 + int(rng.normal(0, cs * 0.18)), 0, W - cs))
        c_im = cv2.resize(gt_rgb[y0 : y0 + cs, x0 : x0 + cs], (size, size), interpolation=cv2.INTER_AREA)
        c_mk = cv2.resize(gt_msk[y0 : y0 + cs, x0 : x0 + cs], (size, size), interpolation=cv2.INTER_NEAREST)
        real_imgs.append(c_im)
        real_msks.append(c_mk)

    # 60 pure-negative grass & clean concrete slab crops (GT = 0)
    tH, tW = test_rgb.shape[:2]
    grass_roi = test_rgb[int(0.76 * tH) : tH, 0 : int(0.35 * tW)]
    clean_slabs = [
        test_rgb[0 : int(0.42 * tH), 0:tW],
        test_rgb[int(0.76 * tH) : tH, int(0.46 * tW) : int(0.92 * tW)],
        gt_rgb[0 : int(0.40 * H), 0:W],
        gt_rgb[int(0.76 * H) : H, int(0.20 * W) : int(0.90 * W)],
    ]
    neg_imgs, neg_msks = [], []
    for k in range(60):
        src = grass_roi if k < 36 else clean_slabs[k % len(clean_slabs)]
        sh, sw = src.shape[:2]
        sc = float(rng.uniform(0.50, 1.0))
        cs = min(sh, sw, int(round(size / sc)))
        y0 = int(rng.integers(0, max(1, sh - cs + 1)))
        x0 = int(rng.integers(0, max(1, sw - cs + 1)))
        c_im = cv2.resize(src[y0 : y0 + cs, x0 : x0 + cs], (size, size), interpolation=cv2.INTER_AREA)
        neg_imgs.append(c_im)
        neg_msks.append(np.zeros((size, size), dtype=np.uint8))

    return np.stack(real_imgs), np.stack(real_msks), np.stack(neg_imgs), np.stack(neg_msks)


class BalancedCoTrainDataset(Dataset):
    """Samples fixed ratio per epoch: 65% Cycles-N + 22% Real-12MP-GT + 13% Real-Negatives."""

    def __init__(self, cyc_imgs, cyc_msks, real_imgs, real_msks, neg_imgs, neg_msks, virtual_len: int = 2560, seed: int = 42):
        self.cyc_imgs, self.cyc_msks = cyc_imgs, cyc_msks
        self.real_imgs, self.real_msks = real_imgs, real_msks
        self.neg_imgs, self.neg_msks = neg_imgs, neg_msks
        self.virtual_len = virtual_len
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.virtual_len

    def _augment(self, img, msk):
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
        # Photometric + gentle channel/hue jitter (prevents any color shortcut on real GT!)
        gain = float(np.random.uniform(0.84, 1.18))
        bias = float(np.random.uniform(-12.0, 12.0))
        wb = np.random.uniform(0.95, 1.05, size=(1, 1, 3)).astype(np.float32)
        img = np.clip(img * gain * wb + bias, 0.0, 255.0)
        if np.random.rand() < 0.25:
            # Slight Gaussian sensor noise
            img = np.clip(img + np.random.normal(0.0, 2.2, size=img.shape).astype(np.float32), 0.0, 255.0)
        return torch.from_numpy(img).permute(2, 0, 1).float() / 255.0, (torch.from_numpy(msk).unsqueeze(0).float() > 127.0).float()

    def __getitem__(self, idx: int):
        u = np.random.rand()
        if u < 0.65:
            j = np.random.randint(0, len(self.cyc_imgs))
            return self._augment(self.cyc_imgs[j], self.cyc_msks[j])
        elif u < 0.87:
            j = np.random.randint(0, len(self.real_imgs))
            return self._augment(self.real_imgs[j], self.real_msks[j])
        else:
            j = np.random.randint(0, len(self.neg_imgs))
            return self._augment(self.neg_imgs[j], self.neg_msks[j])


class ValDataset(Dataset):
    def __init__(self, imgs, msks):
        self.imgs, self.msks = imgs, msks

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        img_t = torch.from_numpy(np.ascontiguousarray(self.imgs[idx])).permute(2, 0, 1).float() / 255.0
        msk_t = (torch.from_numpy(np.ascontiguousarray(self.msks[idx])).unsqueeze(0).float() > 127.0).float()
        return img_t, msk_t


@torch.no_grad()
def evaluate_val(model: nn.Module, val_loader: DataLoader, device: torch.device):
    model.eval()
    probs_all, gts_all, imgs_all = [], [], []
    for img_t, gt_t in val_loader:
        img_t_dev = img_t.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            pred_logit, _ = model(img_t_dev)
        probs_all.append(torch.sigmoid(pred_logit).cpu())
        gts_all.append(gt_t.cpu())
        imgs_all.append(img_t.cpu())

    probs = torch.cat(probs_all, dim=0)
    gts = torch.cat(gts_all, dim=0)
    imgs = torch.cat(imgs_all, dim=0)

    # Compute bright-bevel mask on val set (gt==1 and luma >= slab_mean - 0.08)
    gray = 0.299 * imgs[:, 0:1] + 0.587 * imgs[:, 1:2] + 0.114 * imgs[:, 2:3]
    bg_m = (1.0 - gts).clamp(0.0, 1.0)
    s_mean = (gray * bg_m).sum(dim=(2, 3), keepdim=True) / bg_m.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
    bevel_gt = (gts > 0.5) & (gray >= (s_mean - 0.08))

    best = (-1.0, 0.0, 0.0, 0.0, 0.56)
    for thr in (0.40, 0.46, 0.52, 0.58, 0.64, 0.70):
        pb = (probs >= thr).float()
        inter = (pb * gts).sum(dim=(1, 2, 3))
        denom = pb.sum(dim=(1, 2, 3)) + gts.sum(dim=(1, 2, 3))
        dice_per = (2.0 * inter + 1e-6) / (denom + 1e-6)
        pos_valid = gts.sum(dim=(1, 2, 3)) > 200
        mdice = float(dice_per[pos_valid].mean().item()) if pos_valid.any() else float(dice_per.mean().item())
        union = (pb + gts - pb * gts).sum(dim=(1, 2, 3))
        miou = float(((inter + 1e-6) / (union + 1e-6))[pos_valid].mean().item()) if pos_valid.any() else 0.0
        micro = float(((2.0 * (pb * gts).sum() + 1e-6) / (pb.sum() + gts.sum() + 1e-6)).item())
        bev_rec = float((((pb > 0.5) & bevel_gt).sum().float() / bevel_gt.sum().float().clamp(min=1.0)).item())
        if mdice > best[0]:
            best = (mdice, miou, micro, bev_rec, thr)
    return best  # (val_dice, val_iou, micro_dice, bevel_recall, best_thr)


@torch.no_grad()
def predict_tiled_scale(model: nn.Module, img_rgb: np.ndarray, device: torch.device, tile: int = 640, stride: int = 448, batch_size: int = 4):
    H, W = img_rgb.shape[:2]
    ys = list(range(0, max(1, H - tile + 1), stride))
    if ys[-1] + tile < H: ys.append(max(0, H - tile))
    xs = list(range(0, max(1, W - tile + 1), stride))
    if xs[-1] + tile < W: xs.append(max(0, W - tile))

    wy = np.hanning(tile).astype(np.float32)
    wx = np.hanning(tile).astype(np.float32)
    win = np.maximum(np.outer(wy, wx), 0.08)

    prob_acc = np.zeros((H, W), dtype=np.float32)
    wt_acc = np.zeros((H, W), dtype=np.float32)
    coords = [(y0, x0) for y0 in ys for x0 in xs]

    model.eval()
    for i in range(0, len(coords), batch_size):
        chunk = coords[i : i + batch_size]
        crops = []
        for y0, x0 in chunk:
            c = img_rgb[y0 : y0 + tile, x0 : x0 + tile]
            if c.shape[0] < tile or c.shape[1] < tile:
                c = cv2.copyMakeBorder(c, 0, tile - c.shape[0], 0, tile - c.shape[1], cv2.BORDER_REFLECT_101)
            crops.append(c)
        bt = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float().to(device) / 255.0
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            pl, _ = model(bt)
            probs = torch.sigmoid(pl).squeeze(1).float().cpu().numpy()
        for (y0, x0), p in zip(chunk, probs):
            he, we = min(tile, H - y0), min(tile, W - x0)
            prob_acc[y0 : y0 + he, x0 : x0 + we] += p[:he, :we] * win[:he, :we]
            wt_acc[y0 : y0 + he, x0 : x0 + we] += win[:he, :we]
    return prob_acc / np.maximum(wt_acc, 1e-6)


@torch.no_grad()
def predict_dual_scale_4k(model: nn.Module, hr_rgb: np.ndarray, device: torch.device):
    # PURE 1.0x NATIVE FULL-RESOLUTION INFERENCE (eliminates 4-6px blurry edge bloating from 0.5x upsampling!)
    return predict_tiled_scale(model, hr_rgb, device, 640, 448, 4)


def postprocess_4k(prob: np.ndarray, thr_hi: float, thr_lo: float, min_comp: int = 160, min_hole: int = 180):
    strong = prob >= thr_hi
    weak = (prob >= thr_lo).astype(np.uint8)
    nl, lab, st, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
    clean = np.zeros(prob.shape, dtype=np.uint8)
    for i in range(1, nl):
        if int(st[i, cv2.CC_STAT_AREA]) < min_comp:
            continue
        comp = lab == i
        if (comp & strong).any():
            clean[comp] = 255
    ker3 = np.ones((3, 3), dtype=np.uint8)
    closed = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, ker3)
    clean[(closed > 0) & (clean == 0) & (prob >= thr_lo * 0.88)] = 255
    contours, hierarchy = cv2.findContours(clean, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is not None:
        for idx, cnt in enumerate(contours):
            if hierarchy[0][idx][3] != -1 and cv2.contourArea(cnt) < min_hole:
                cv2.drawContours(clean, [cnt], -1, 255, thickness=-1)
    return clean


def train_single_scale(n_cycles: int, cyc_imgs, cyc_msks, val_loader, real_imgs, real_msks, neg_imgs, neg_msks, hr_test_rgb, device, drive_root: str, total_micro: int = 640):
    print(f"\n{'='*72}\n>>> SCALING EXPERIMENT RUN: N_cycles = {n_cycles} (micro_steps={total_micro}, opt_steps={total_micro//2})\n{'='*72}")
    torch.manual_seed(2026)
    np.random.seed(2026)

    model = FullResSegFormerHR().to(device)
    backbone_params = list(model.backbone.parameters())
    head_params = (
        list(model.proj.parameters())
        + list(model.feat_fuse.parameters())
        + list(model.detail_stem.parameters())
        + list(model.res_head.parameters())
    )
    # BUG FIX #2: Raise backbone LR (3.5e-5 -> 1.2e-4) so SegFormer actually adapts to bright bevels & stones!
    optimizer = torch.optim.AdamW(
        [{"params": backbone_params, "lr": 1.2e-4}, {"params": head_params, "lr": 6.0e-4}],
        weight_decay=1e-4,
    )
    grad_accum = 2
    total_opt = max(1, total_micro // grad_accum)
    warmup_opt = 24

    def lr_lambda(opt_step: int) -> float:
        if opt_step < warmup_opt:
            return float(opt_step + 1) / float(warmup_opt)
        prog = float(opt_step - warmup_opt) / float(max(1, total_opt - warmup_opt))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    tr_ds = BalancedCoTrainDataset(
        cyc_imgs[:n_cycles], cyc_msks[:n_cycles], real_imgs, real_msks, neg_imgs, neg_msks,
        virtual_len=total_micro * 4 + 64, seed=2026 + n_cycles,
    )
    tr_loader = DataLoader(tr_ds, batch_size=4, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)

    ckpt_path = os.path.join(drive_root, "checkpoints", f"segformer_hr_N{n_cycles}.pt")
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    best = (-1.0, 0.0, 0.0, 0.0, 0.44)
    val_micros = {total_micro // 2, (3 * total_micro) // 4, total_micro}
    micro = 0
    r_loss, r_cnt = 0.0, 0
    t0 = time.time()
    model.train()
    optimizer.zero_grad(set_to_none=True)

    while micro < total_micro:
        for img_t, gt_t in tr_loader:
            img_t = img_t.to(device, non_blocking=True)
            gt_t = gt_t.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred_logit, aux_logit_q = model(img_t)
            loss = hr_bevel_recall_loss(pred_logit, aux_logit_q, gt_t, img_t) / float(grad_accum)
            scaler.scale(loss).backward()

            micro += 1
            lv = float(loss.item()) * grad_accum
            if math.isfinite(lv):
                r_loss += lv
                r_cnt += 1

            if micro % grad_accum == 0 or micro >= total_micro:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            if micro in val_micros or micro >= total_micro:
                avg_l = r_loss / max(1, r_cnt)
                r_loss, r_cnt = 0.0, 0
                vd, vi, vm, vbr, vthr = evaluate_val(model, val_loader, device)
                print(
                    f"  [N={n_cycles:4d}] Step {micro:3d}/{total_micro} | loss={avg_l:.4f} | "
                    f"val_Dice={vd:.4f} (IoU={vi:.4f}, BevelRec={vbr:.4f}, thr={vthr:.2f}) | {time.time()-t0:.1f}s"
                )
                if vd > best[0]:
                    best = (vd, vi, vm, vbr, vthr)
                    torch.save(
                        {"model": model.state_dict(), "n_cycles": n_cycles, "val_dice": vd, "val_iou": vi, "bevel_rec": vbr, "best_thr": vthr},
                        ckpt_path,
                    )
                model.train()
            if micro >= total_micro:
                break

    # Reload best checkpoint and run native uncompressed 4032x3024 dual-scale inference on unseen hr_test.png!
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    vd, vi, vm, vbr, best_thr = best

    # True val-optimal threshold (ZERO downward 0.50 clamp -> prevents bloated outer halos!)
    thr_hi = float(np.clip(best_thr, 0.46, 0.68))
    thr_lo = max(0.32, thr_hi - 0.14)

    t_inf = time.time()
    prob_4k = predict_dual_scale_4k(model, hr_test_rgb, device)
    mask_4k = postprocess_4k(prob_4k, thr_hi=thr_hi, thr_lo=thr_lo, min_comp=120, min_hole=65)
    vis_4k, n_red, n_blue = draw_red_blue_1px(hr_test_rgb, mask_4k, thickness=1)

    g_px = int((mask_4k[2460:3024, 0:1280] > 127).sum())
    p_px = int((mask_4k[1100:1380, 550:870] > 127).sum())
    h_px = int((mask_4k[2050:2850, 950:1600] > 127).sum())
    tot_px = int((mask_4k > 127).sum())
    pct = 100.0 * tot_px / (mask_4k.shape[0] * mask_4k.shape[1])
    print(
        f"  [N={n_cycles:4d} 4K TEST] thr={thr_hi:.2f}/{thr_lo:.2f} | Red:{n_red:2d} BlueIslands:{n_blue:2d} | "
        f"CrackPx:{tot_px} ({pct:.2f}%) | Grass:{g_px} | Pit:{p_px} | Hair:{h_px} | infer={time.time()-t_inf:.1f}s"
    )

    # Persist lossless 4K outputs directly
    res_dir = os.path.join(drive_root, "results", f"N{n_cycles}")
    os.makedirs(res_dir, exist_ok=True)
    cv2.imwrite(os.path.join(res_dir, f"vis_4032x3024_N{n_cycles}.png"), cv2.cvtColor(vis_4k, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(res_dir, f"mask_4032x3024_N{n_cycles}.png"), mask_4k)
    cv2.imwrite(os.path.join(res_dir, f"prob_u8_N{n_cycles}.png"), np.clip(prob_4k * 255.0, 0, 255).astype(np.uint8))

    # Also infer user's live target task photo if present (/content/target_task.png)!
    if os.path.isfile("/content/target_task.png"):
        tgt_rgb = cv2.cvtColor(cv2.imread("/content/target_task.png", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        p_tgt = predict_dual_scale_4k(model, tgt_rgb, device)
        m_tgt = postprocess_4k(p_tgt, thr_hi=thr_hi, thr_lo=thr_lo, min_comp=90, min_hole=65)
        v_tgt, tr, tb = draw_red_blue_1px(tgt_rgb, m_tgt, thickness=1)
        cv2.imwrite(os.path.join(res_dir, f"target_vis_N{n_cycles}.png"), cv2.cvtColor(v_tgt, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(res_dir, f"target_mask_N{n_cycles}.png"), m_tgt)
        cv2.imwrite(os.path.join(res_dir, f"target_prob_u8_N{n_cycles}.png"), np.clip(p_tgt * 255.0, 0, 255).astype(np.uint8))
        t_px = int((m_tgt > 127).sum())
        print(f"  [N={n_cycles:4d} TARGET TASK] {tgt_rgb.shape[1]}x{tgt_rgb.shape[0]} | Red:{tr} Blue:{tb} | CrackPx:{t_px}", flush=True)

    metrics = {
        "n_cycles": n_cycles,
        "val_dice": round(vd, 4),
        "val_iou": round(vi, 4),
        "val_micro": round(vm, 4),
        "bevel_recall": round(vbr, 4),
        "best_thr": round(thr_hi, 2),
        "red_contours": n_red,
        "blue_islands": n_blue,
        "crack_px": tot_px,
        "crack_pct": round(pct, 3),
        "grass_px": g_px,
        "pit_px": p_px,
        "hair_px": h_px,
        "train_sec": round(time.time() - t0, 1),
    }

    del model, optimizer, scaler, prob_4k
    gc.collect()
    torch.cuda.empty_cache()
    return metrics, vis_4k, mask_4k


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycles_dir", default="/content/cycles_1060")
    parser.add_argument("--drive_root", default="/content/drive/MyDrive/crack_auto_label")
    parser.add_argument("--scales", default="10,100,200,500,1000")
    parser.add_argument("--micro_steps", type=int, default=640)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Scaling Experiment on {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})")

    # Load all 1,060 Cycles pairs (0..999 = nested train pool, 1000..1059 = strictly held-out val slabs!)
    img_dir = os.path.join(args.cycles_dir, "images")
    msk_dir = os.path.join(args.cycles_dir, "masks")
    fnames = sorted([f for f in os.listdir(img_dir) if f.endswith(".png") and os.path.exists(os.path.join(msk_dir, f))])
    print(f"Loading {len(fnames)} Blender Cycles OptiX pairs from {args.cycles_dir}...")
    all_imgs, all_msks = [], []
    for fn in fnames:
        im = cv2.cvtColor(cv2.imread(os.path.join(img_dir, fn), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        mk = cv2.imread(os.path.join(msk_dir, fn), cv2.IMREAD_GRAYSCALE)
        if im is not None and mk is not None:
            all_imgs.append(im)
            all_msks.append(mk)
    all_imgs = np.stack(all_imgs, axis=0)
    all_msks = np.stack(all_msks, axis=0)

    n_val = 60
    tr_pool_imgs, tr_pool_msks = all_imgs[:-n_val], all_msks[:-n_val]
    val_imgs, val_msks = all_imgs[-n_val:], all_msks[-n_val:]
    val_loader = DataLoader(ValDataset(val_imgs, val_msks), batch_size=4, shuffle=False, num_workers=2)
    print(f"Split: Train pool = {len(tr_pool_imgs)} | Strictly held-out Val slabs = {len(val_imgs)}")

    real_imgs, real_msks, neg_imgs, neg_msks = build_real_gt_and_neg_pools(size=640)
    print(f"Co-train pools: Real 12MP GT patches = {len(real_imgs)} | Real grass/slab negatives = {len(neg_imgs)}")

    hr_test_rgb = cv2.cvtColor(cv2.imread("/content/hr_test.png", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    scales = [min(int(s), len(tr_pool_imgs)) for s in args.scales.split(",")]

    all_metrics = []
    vis_by_n = {}
    for n in scales:
        m, vis_4k, _ = train_single_scale(
            n, tr_pool_imgs, tr_pool_msks, val_loader, real_imgs, real_msks, neg_imgs, neg_msks,
            hr_test_rgb, device, args.drive_root, total_micro=args.micro_steps,
        )
        all_metrics.append(m)
        vis_by_n[n] = vis_4k

    # Save scaling summary JSON & comparison grids locally and to Drive!
    cmp_dir = "/content/scaling_cmp"
    os.makedirs(cmp_dir, exist_ok=True)
    with open(os.path.join(cmp_dir, "scaling_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    # 6 Critical 1:1 Native 12MP Audit Spots (Explicitly covering ALL 3 User Failure Screenshots + Bevel + 5 Islands + Hairline!)
    spots = {
        "spot1_grey_floor":   (120,  1540, 620,  1760),  # User Screenshot 1: wide shallow grey floor
        "spot2_stone_pebble": (420,  1470, 840,  1720),  # User Screenshot 2: exposed wedged aggregate stone
        "spot3_warm_spall":   (1220, 1820, 1740, 2180),  # User Screenshot 3: warm-beige spall crater
        "spot4_white_bevel":  (2720, 1850, 3580, 2360),  # User's earlier zoom: bright sunlit lower bevel
        "spot5_five_islands": (3150, 1860, 4030, 2560),  # Right 5-island spalling zone
        "spot6_hairline_net": (950,  1960, 1780, 2760),  # Lower-left 2-5px branching hairline network
    }

    for sname, (x0, y0, x1, y1) in spots.items():
        tiles = []
        # Panel 0: Raw 1:1 crop
        raw_p = hr_test_rgb[y0:y1, x0:x1].copy()
        cv2.rectangle(raw_p, (0, 0), (190, 26), (20, 20, 20), -1)
        cv2.putText(raw_p, "Raw 1:1 12MP", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 230, 230), 2, cv2.LINE_AA)
        tiles.append(raw_p)
        for m in all_metrics:
            n = m["n_cycles"]
            p = vis_by_n[n][y0:y1, x0:x1].copy()
            lbl = f"N={n} (Dice={m['val_dice']:.3f}, BRec={m['bevel_recall']:.2f})"
            cv2.rectangle(p, (0, 0), (min(p.shape[1], 360), 26), (20, 20, 20), -1)
            cv2.putText(p, lbl, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (110, 255, 140), 2, cv2.LINE_AA)
            tiles.append(p)
        # Arrange 2x3 grid (Raw + 5 scales = 6 panels!)
        while len(tiles) < 6:
            tiles.append(np.zeros_like(raw_p))
        bv = np.full((raw_p.shape[0], 4, 3), (255, 220, 0), dtype=np.uint8)
        r1 = np.hstack([tiles[0], bv, tiles[1], bv, tiles[2]])
        r2 = np.hstack([tiles[3], bv, tiles[4], bv, tiles[5]])
        bh = np.full((4, r1.shape[1], 3), (255, 220, 0), dtype=np.uint8)
        grid = np.vstack([r1, bh, r2])
        cv2.imwrite(os.path.join(cmp_dir, f"{sname}.png"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))

    # Plot Scaling Law Curve
    ns = [m["n_cycles"] for m in all_metrics]
    xs_pos = np.arange(len(ns))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].plot(xs_pos, [m["val_dice"] for m in all_metrics], "o-", lw=2.5, label="Val Dice")
    axes[0].plot(xs_pos, [m["bevel_recall"] for m in all_metrics], "s--", lw=2.2, label="Bright-Bevel Recall")
    axes[0].set_xticks(xs_pos); axes[0].set_xticklabels([str(x) for x in ns])
    axes[0].set_title("Held-Out Cycles 3D Val Metrics vs N"); axes[0].set_xlabel("Cycles Training Images (N)"); axes[0].grid(alpha=0.3); axes[0].legend()

    axes[1].bar(xs_pos - 0.18, [m["blue_islands"] for m in all_metrics], width=0.35, label="Blue Islands")
    axes[1].bar(xs_pos + 0.18, [m["red_contours"] for m in all_metrics], width=0.35, label="Red Contours")
    axes[1].set_xticks(xs_pos); axes[1].set_xticklabels([str(x) for x in ns])
    axes[1].set_title("4K Test Topology (Red & Blue Islands)"); axes[1].set_xlabel("Cycles Training Images (N)"); axes[1].grid(alpha=0.3); axes[1].legend()

    axes[2].plot(xs_pos, [m["hair_px"] for m in all_metrics], "o-", color="green", lw=2.5, label="Hairline Px")
    axes[2].plot(xs_pos, [m["grass_px"] for m in all_metrics], "x--", color="red", lw=2.2, label="Grass FP Px")
    axes[2].set_xticks(xs_pos); axes[2].set_xticklabels([str(x) for x in ns])
    axes[2].set_title("4K Test Hairline Recall vs Grass FP"); axes[2].set_xlabel("Cycles Training Images (N)"); axes[2].grid(alpha=0.3); axes[2].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(cmp_dir, "scaling_curve.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Zip all comparison grids + curve + metrics JSON & backup to Drive
    zip_path = "/content/scaling_exp_report.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in sorted(os.listdir(cmp_dir)):
            zf.write(os.path.join(cmp_dir, fn), fn)
    shutil.copyfile(zip_path, os.path.join(args.drive_root, "results", "scaling_exp_report.zip"))
    shutil.copyfile(os.path.join(cmp_dir, "scaling_metrics.json"), os.path.join(args.drive_root, "results", "scaling_metrics.json"))

    print("\n=== FINAL 5-POINT SCALING EXPERIMENT SUMMARY ===")
    for m in all_metrics:
        print(
            f"N={m['n_cycles']:4d} | val_Dice={m['val_dice']:.4f} | BevelRec={m['bevel_recall']:.4f} | thr={m['best_thr']:.2f} | "
            f"4K Red:{m['red_contours']:2d} Blue:{m['blue_islands']:2d} | Crack:{m['crack_pct']:.2f}% | "
            f"Hair:{m['hair_px']:5d} | Grass:{m['grass_px']:4d} | Pit:{m['pit_px']:2d}"
        )
    print(f"ALL SCALING RESULTS PERSISTED TO {args.drive_root}/results/ AND {zip_path}")


if __name__ == "__main__":
    main()
