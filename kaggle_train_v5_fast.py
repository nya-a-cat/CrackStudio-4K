"""
Kaggle V5 Ultra-Fast Single-GPU 1px Precision Trainer & TTA (Target: 3~5 min total!):
Fixes the 3 exact bottlenecks exposed by V4's live kernels_logs_stream (2.2 img/s):
  1. Eliminates GCS FUSE mmap random-seek thrashing: sequential bulk load of .npy into 30GB RAM (~4s)
     + zero-worker direct tensor indexing (<0.2ms/batch!)
  2. Eliminates NHWC + GroupNorm full-res transpose thrashing: pure NCHW FP16 Tensor Cores +
     BatchNorm2d + fast 32ch 2-Stage 1x Boundary-Snapping Refiner + native 1.0x 512x512 GPU random crop
  3. OneCycleLR fast convergence (6 epochs x 1,600 = 9,600 crops) + real-time tqdm stdout stream!
"""
import datetime
import gc
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import SegformerForSemanticSegmentation

WORK_DIR = "/kaggle/working"
os.makedirs(WORK_DIR, exist_ok=True)
CST = datetime.timezone(datetime.timedelta(hours=8))

NUM_SYN = int(os.environ.get("CRACK_NUM_SYN", "1000"))
EPOCHS = int(os.environ.get("CRACK_EPOCHS", "6"))
SAMPLES_PER_EPOCH = int(os.environ.get("CRACK_SAMPLES_PER_EP", "1600"))
CROP_SIZE = int(os.environ.get("CRACK_CROP", "512"))
RUN_TAG = os.environ.get("CRACK_RUN_TAG", "V5_RAM_NCHW_BN_FP16_512")


def now_cst_str(offset_sec: float = 0.0) -> str:
    return (datetime.datetime.now(CST) + datetime.timedelta(seconds=offset_sec)).strftime("%H:%M:%S CST")


def fmt_sec(s: float) -> str:
    s = max(0, int(round(s)))
    m, sec = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def resolve_dir_containing(filename: str) -> str:
    for root, _, files in os.walk("/kaggle/input"):
        if filename in files:
            return root
    raise FileNotFoundError(f"Could not locate {filename} under /kaggle/input")


# =============================================================================
# 1. Exact PPT 1px Outer-Ring Drawing + Cliff Metrics + 600% Audits
# =============================================================================

def draw_ppt_outer_1px(rgb: np.ndarray, mask_u8: np.ndarray):
    m = (mask_u8 > 127)
    non_m = (~m).astype(np.uint8)
    _, lab = cv2.connectedComponents(non_m, connectivity=4)
    border_labs = (
        set(np.unique(lab[0, :]).tolist())
        | set(np.unique(lab[-1, :]).tolist())
        | set(np.unique(lab[:, 0]).tolist())
        | set(np.unique(lab[:, -1]).tolist())
    )
    border_labs.discard(0)
    ext = np.isin(lab, list(border_labs))
    k3 = np.ones((3, 3), dtype=np.uint8)
    ring = (cv2.dilate(m.astype(np.uint8), k3, iterations=1) > 0) & (~m)
    border_cap = np.zeros_like(m)
    border_cap[0, :] = m[0, :]
    border_cap[-1, :] = m[-1, :]
    border_cap[:, 0] = m[:, 0]
    border_cap[:, -1] = m[:, -1]
    red_ring = (ring & ext) | border_cap
    blue_ring = ring & (~ext)
    out = rgb.copy()
    out[red_ring] = (255, 0, 0)
    out[blue_ring] = (0, 0, 255)
    n_out = int(cv2.connectedComponents(red_ring.astype(np.uint8), connectivity=8)[0]) - 1
    n_in = int(cv2.connectedComponents(blue_ring.astype(np.uint8), connectivity=8)[0]) - 1
    return out, red_ring, blue_ring, n_out, n_in


def boundary_cliff_metrics(img_rgb: np.ndarray, mask_u8: np.ndarray, red_ring: np.ndarray):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    m = (mask_u8 > 127).astype(np.uint8)
    k3 = np.ones((3, 3), dtype=np.uint8)
    k7 = np.ones((7, 7), dtype=np.uint8)
    in1 = (m > 0) & (cv2.erode(m, k3, iterations=1) == 0)
    out23 = (cv2.dilate(m, k7, iterations=1) > 0) & (cv2.dilate(m, k3, iterations=1) == 0)
    if not red_ring.any() or not in1.any() or not out23.any():
        return {}
    g_out = float(gray[out23].mean())
    g_red = float(gray[red_ring].mean())
    g_in1 = float(gray[in1].mean())
    blur31 = cv2.GaussianBlur(gray, (31, 31), 0)
    in1_bright_frac = float(((gray[in1] - blur31[in1]) > -8.0).mean())
    return {
        "out23_mean_gray": round(g_out, 2),
        "red_ring_mean_gray": round(g_red, 2),
        "in1_mean_gray": round(g_in1, 2),
        "red_to_in1_drop": round(g_red - g_in1, 2),
        "out_to_red_drop": round(g_out - g_red, 2),
        "in1_flat_bright_frac": round(in1_bright_frac, 4),
    }


def ppt_postprocess(prob: np.ndarray, thr: float, min_cc_area: int = 12, min_island_area: int = 18):
    raw = (prob >= float(thr)).astype(np.uint8)
    nl, lab, st, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    out = np.zeros_like(raw)
    for ci in range(1, nl):
        if st[ci, cv2.CC_STAT_AREA] >= min_cc_area:
            out[lab == ci] = 255
    cnts, hier = cv2.findContours(out, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is not None:
        for ci, cnt in enumerate(cnts):
            if hier[0][ci][3] != -1 and cv2.contourArea(cnt) < min_island_area:
                cv2.drawContours(out, [cnt], -1, 255, thickness=-1)
    return out


def save_600pct_audit_grid(img_rgb, vis_rgb, boxes_with_titles, out_path):
    H, W = img_rgb.shape[:2]
    tiles = []
    for title, cx, cy, half in boxes_with_titles:
        x0, x1 = max(0, cx - half), min(W, cx + half)
        y0, y1 = max(0, cy - half), min(H, cy + half)
        raw_c = cv2.resize(img_rgb[y0:y1, x0:x1], (600, 600), interpolation=cv2.INTER_NEAREST)
        vis_c = cv2.resize(vis_rgb[y0:y1, x0:x1], (600, 600), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(raw_c, (0, 0), (599, 32), (18, 18, 18), -1)
        cv2.rectangle(vis_c, (0, 0), (599, 32), (18, 18, 18), -1)
        cv2.putText(raw_c, f"{title} [RAW 600%]", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 225, 80), 2)
        cv2.putText(vis_c, f"{title} [AI 1PX 600%]", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 255, 160), 2)
        bar = np.full((600, 4, 3), (255, 220, 0), dtype=np.uint8)
        tiles.append(np.hstack([raw_c, bar, vis_c]))
    rows = []
    for r in range(0, len(tiles), 2):
        if r + 1 < len(tiles):
            vbar = np.full((600, 8, 3), (40, 40, 40), dtype=np.uint8)
            rows.append(np.hstack([tiles[r], vbar, tiles[r + 1]]))
        else:
            rows.append(tiles[r])
    hbar = np.full((8, rows[0].shape[1], 3), (40, 40, 40), dtype=np.uint8)
    grid = rows[0]
    for r in rows[1:]:
        grid = np.vstack([grid, hbar, r])
    cv2.imwrite(out_path, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


# =============================================================================
# 2. Fast NCHW BatchNorm2d + Depthwise-Separable 1x Boundary-Snapping Architecture
# =============================================================================

def _make_gauss_1d(ksize: int, sigma: float) -> torch.Tensor:
    ax = torch.arange(ksize, dtype=torch.float32) - (ksize - 1) / 2.0
    k = torch.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()


class FullResDetailExtractor1px(nn.Module):
    def __init__(self):
        super().__init__()
        for name, ks, sig in [("g31", 31, 7.5), ("g9", 9, 2.2), ("g5", 5, 1.1)]:
            k = _make_gauss_1d(ks, sig)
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

    def forward(self, rgb_01: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            rgb_f = rgb_01.float()
            gray = (0.299 * rgb_f[:, 0:1] + 0.587 * rgb_f[:, 1:2] + 0.114 * rgb_f[:, 2:3]) * 255.0
            b31 = self._blur(gray, self.g31_x, self.g31_y, 15)
            b9 = self._blur(gray, self.g9_x, self.g9_y, 4)
            b5 = self._blur(gray, self.g5_x, self.g5_y, 2)

            g_pad = F.pad(gray, (1, 1, 1, 1), mode="reflect")
            gx = F.conv2d(g_pad, self.sobel_x)
            gy = F.conv2d(g_pad, self.sobel_y)
            sobel_mag = torch.sqrt(gx * gx + gy * gy + 1e-4)

            dil3 = F.max_pool2d(gray, 3, 1, 1)
            ero3 = -F.max_pool2d(-gray, 3, 1, 1)
            in_cliff = (dil3 - gray).clamp(0.0, 100.0) / 35.0
            out_cliff = (gray - ero3).clamp(0.0, 100.0) / 35.0

            close9 = -F.max_pool2d(-F.max_pool2d(gray, 9, 1, 4), 9, 1, 4)
            blackhat9 = (close9 - gray).clamp(0.0, 90.0) / 30.0
            dil5 = F.max_pool2d(gray, 5, 1, 2)
            ero5 = -F.max_pool2d(-gray, 5, 1, 2)
            step_edge = (dil5 - ero5).clamp(0.0, 120.0) / 45.0

            diff31 = (gray - b31) / 45.0
            diff9 = (gray - b9) / 25.0
            diff5 = (gray - b5) / 18.0
            bevel_hi = F.relu((gray - b31) - 6.0) / 28.0
            out = torch.cat(
                [rgb_f, diff31, diff9, diff5, gx / 35.0, gy / 35.0, sobel_mag / 45.0, in_cliff, out_cliff, blackhat9, bevel_hi, step_edge],
                dim=1,
            )
        return out


class FastDWResBlock1x(nn.Module):
    """cuDNN-fused BatchNorm2d + Depthwise-Separable + Pointwise 1x Residual Block (~5x faster than dense GroupNorm!)."""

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


class FullResSegFormer1pxFast(nn.Module):
    def __init__(self, model_id: str = "varcoder/segformer-b4-crack-segmentation-dataset"):
        super().__init__()
        self.backbone = SegformerForSemanticSegmentation.from_pretrained(model_id, token=False)
        self.detail_extractor = FullResDetailExtractor1px()

        dims = list(self.backbone.config.hidden_sizes)
        self.proj = nn.ModuleList([nn.Conv2d(d, 32, kernel_size=1) for d in dims])
        self.feat_fuse = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.detail_stem = nn.Sequential(
            nn.Conv2d(14, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            FastDWResBlock1x(32, dilation=1),
            FastDWResBlock1x(32, dilation=2),
        )
        self.stage1_head = nn.Sequential(
            nn.Conv2d(1 + 32 + 32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        nn.init.normal_(self.stage1_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.stage1_head[-1].bias)

        # Stage-2 Dedicated 1x Boundary-Snapping Refiner
        self.snap_in = nn.Sequential(
            nn.Conv2d(2 + 14 + 32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.snap_blocks = nn.Sequential(
            FastDWResBlock1x(32, dilation=1),
            FastDWResBlock1x(32, dilation=2),
        )
        self.snap_out = nn.Conv2d(32, 1, kernel_size=1)
        nn.init.normal_(self.snap_out.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.snap_out.bias)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, rgb_01: torch.Tensor):
        h, w = rgb_01.shape[-2:]
        out = self.backbone(pixel_values=(rgb_01 - self.mean) / self.std, output_hidden_states=True)
        aux_logit_q = out.logits[:, 1:2] - out.logits[:, 0:1]

        hs = out.hidden_states[-4:]
        target_hw = hs[0].shape[-2:]
        projected = [
            F.interpolate(self.proj[i](f), size=target_hw, mode="bilinear", align_corners=False)
            if f.shape[-2:] != target_hw else self.proj[i](f)
            for i, f in enumerate(hs)
        ]
        fused_q = self.feat_fuse(torch.cat(projected, dim=1))
        up_feat = F.interpolate(fused_q, size=(h, w), mode="bilinear", align_corners=False)
        base_logit = F.interpolate(aux_logit_q, size=(h, w), mode="bilinear", align_corners=False)

        detail_in = self.detail_extractor(rgb_01)
        detail_feat = self.detail_stem(detail_in)
        detail_cast = detail_in.to(dtype=detail_feat.dtype)
        stage1_logit = base_logit + self.stage1_head(torch.cat([base_logit, up_feat, detail_feat], dim=1))
        s1_prob = torch.sigmoid(stage1_logit.float().clamp(-16.0, 16.0)).to(stage1_logit.dtype)
        snap_feat = self.snap_blocks(self.snap_in(torch.cat([stage1_logit, s1_prob, detail_cast, detail_feat], dim=1)))
        final_logit = stage1_logit + self.snap_out(snap_feat)
        return final_logit.float(), stage1_logit.float(), aux_logit_q.float()


def loss_1px_snapping(final_logit, stage1_logit, aux_logit_q, gt, rgb_01):
    with torch.amp.autocast("cuda", enabled=False):
        final_logit = final_logit.float().clamp(-20.0, 20.0)
        stage1_logit = stage1_logit.float().clamp(-20.0, 20.0)
        aux_logit_q = aux_logit_q.float().clamp(-20.0, 20.0)
        gt = gt.float()

        ero3 = -F.max_pool2d(-gt, kernel_size=3, stride=1, padding=1)
        ero5 = -F.max_pool2d(-gt, kernel_size=5, stride=1, padding=2)
        dil3 = F.max_pool2d(gt, kernel_size=3, stride=1, padding=1)
        dil5 = F.max_pool2d(gt, kernel_size=5, stride=1, padding=2)
        dil7 = F.max_pool2d(gt, kernel_size=7, stride=1, padding=3)

        inner_1px = (gt - ero3).clamp(0.0, 1.0)
        outer_1px = (dil3 - gt).clamp(0.0, 1.0)
        outer_2_3px = (dil7 - dil3).clamp(0.0, 1.0)

        gray = 0.299 * rgb_01[:, 0:1].float() + 0.587 * rgb_01[:, 1:2].float() + 0.114 * rgb_01[:, 2:3].float()
        bg_mask = (1.0 - gt).clamp(0.0, 1.0)
        slab_mean = (gray * bg_mask).sum(dim=(2, 3), keepdim=True) / bg_mask.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
        non_dark_pos = gt * (gray >= (slab_mean - 0.12)).float()

        w_map = 1.0 + 6.0 * inner_1px + 8.0 * outer_1px + 5.0 * outer_2_3px + 2.5 * non_dark_pos

        def _fullres_obj(logit):
            l_bce = (F.binary_cross_entropy_with_logits(logit, gt, reduction="none") * w_map).mean()
            prob = torch.sigmoid(logit)
            tp = (prob * gt).sum(dim=(1, 2, 3))
            fp = (prob * (1.0 - gt)).sum(dim=(1, 2, 3))
            fn = ((1.0 - prob) * gt).sum(dim=(1, 2, 3))
            l_tv = (1.0 - (tp + 1.0) / (tp + 0.55 * fp + 0.45 * fn + 1.0)).mean()
            band = (dil5 - ero5).clamp(0.0, 1.0)
            pb, gb = prob * band, gt * band
            l_band = (1.0 - (2.0 * (pb * gb).sum(dim=(1, 2, 3)) + 1.0) / (pb.sum(dim=(1, 2, 3)) + gb.sum(dim=(1, 2, 3)) + 1.0)).mean()
            return 0.44 * l_bce + 0.26 * l_tv + 0.30 * l_band

        loss_final = _fullres_obj(final_logit)
        loss_s1 = _fullres_obj(stage1_logit)

        gt_q = F.interpolate(gt, size=aux_logit_q.shape[-2:], mode="area")
        aux_bce = F.binary_cross_entropy_with_logits(aux_logit_q, (gt_q > 0.25).float())
        aux_p = torch.sigmoid(aux_logit_q)
        atp = (aux_p * gt_q).sum(dim=(1, 2, 3))
        afp = (aux_p * (1.0 - gt_q)).sum(dim=(1, 2, 3))
        afn = ((1.0 - aux_p) * gt_q).sum(dim=(1, 2, 3))
        aux_loss = 0.5 * aux_bce + 0.5 * (1.0 - (atp + 1.0) / (atp + 0.54 * afp + 0.46 * afn + 1.0)).mean()
        return 0.65 * loss_final + 0.25 * loss_s1 + 0.10 * aux_loss


# =============================================================================
# 3. Bulk RAM Preloader (ZERO FUSE Random Seek!) + GPU Native 1.0x Crop & Aug
# =============================================================================

class InMemoryGPUFeeder:
    """Loads .npy ONCE sequentially into 30GB host RAM (~4s) -> <0.2ms direct batch GPU transfer!"""

    def __init__(self, cache_dir: str, num_syn: int):
        t0 = time.time()
        print(f"[RAM Preload] Sequential read of .npy cache from {cache_dir} ...", flush=True)
        syn_imgs_np = np.load(os.path.join(cache_dir, "syn_imgs.npy"))[:num_syn]
        syn_msks_np = np.load(os.path.join(cache_dir, "syn_msks.npy"))[:num_syn]
        real_imgs_np = np.load(os.path.join(cache_dir, "real_imgs.npy"))
        real_msks_np = np.load(os.path.join(cache_dir, "real_msks.npy"))
        neg_imgs_np = np.load(os.path.join(cache_dir, "neg_imgs.npy"))
        neg_msks_np = np.load(os.path.join(cache_dir, "neg_msks.npy"))
        val_imgs_np = np.load(os.path.join(cache_dir, "val_imgs.npy"))
        val_msks_np = np.load(os.path.join(cache_dir, "val_msks.npy"))

        self.syn_imgs = torch.from_numpy(np.ascontiguousarray(syn_imgs_np))
        self.syn_msks = torch.from_numpy(np.ascontiguousarray(syn_msks_np))
        self.real_imgs = torch.from_numpy(np.ascontiguousarray(real_imgs_np))
        self.real_msks = torch.from_numpy(np.ascontiguousarray(real_msks_np))
        self.neg_imgs = torch.from_numpy(np.ascontiguousarray(neg_imgs_np))
        self.neg_msks = torch.from_numpy(np.ascontiguousarray(neg_msks_np))
        self.val_imgs = torch.from_numpy(np.ascontiguousarray(val_imgs_np))
        self.val_msks = torch.from_numpy(np.ascontiguousarray(val_msks_np))
        gb = (self.syn_imgs.numel() + self.real_imgs.numel() + self.neg_imgs.numel() + self.val_imgs.numel()) / (1024**3)
        print(f"[RAM Preload DONE] {gb:.2f} GB loaded into host RAM in {time.time()-t0:.2f}s! (n_syn={len(self.syn_imgs)}, real={len(self.real_imgs)}, neg={len(self.neg_imgs)})", flush=True)

    @torch.no_grad()
    def next_gpu_batch(self, bs: int, crop_sz: int, device: torch.device):
        H_src = self.syn_imgs.shape[1]  # 640
        imgs, msks = [], []
        for _ in range(bs):
            u = float(torch.rand(1).item())
            if u < 0.60:
                j = int(torch.randint(0, len(self.syn_imgs), (1,)).item())
                im, mk = self.syn_imgs[j], self.syn_msks[j]
            elif u < 0.85:
                j = int(torch.randint(0, len(self.real_imgs), (1,)).item())
                im, mk = self.real_imgs[j], self.real_msks[j]
            else:
                j = int(torch.randint(0, len(self.neg_imgs), (1,)).item())
                im, mk = self.neg_imgs[j], self.neg_msks[j]
            if crop_sz < H_src:
                y0 = int(torch.randint(0, H_src - crop_sz + 1, (1,)).item())
                x0 = int(torch.randint(0, H_src - crop_sz + 1, (1,)).item())
                im = im[y0 : y0 + crop_sz, x0 : x0 + crop_sz]
                mk = mk[y0 : y0 + crop_sz, x0 : x0 + crop_sz]
            imgs.append(im)
            msks.append(mk)

        im_u8 = torch.stack(imgs, dim=0).to(device, non_blocking=True)
        mk_u8 = torch.stack(msks, dim=0).to(device, non_blocking=True)

        img = im_u8.permute(0, 3, 1, 2).float()
        msk = (mk_u8.unsqueeze(1) > 127).float()

        if torch.rand(1, device=device).item() < 0.5:
            img = img.transpose(2, 3)
            msk = msk.transpose(2, 3)
        hflip = torch.rand(bs, device=device) < 0.5
        vflip = torch.rand(bs, device=device) < 0.5
        if hflip.any():
            img[hflip] = torch.flip(img[hflip], dims=(3,))
            msk[hflip] = torch.flip(msk[hflip], dims=(3,))
        if vflip.any():
            img[vflip] = torch.flip(img[vflip], dims=(2,))
            msk[vflip] = torch.flip(msk[vflip], dims=(2,))

        gain = torch.empty((bs, 1, 1, 1), device=device).uniform_(0.82, 1.20)
        wb = torch.empty((bs, 3, 1, 1), device=device).uniform_(0.95, 1.05)
        bias = torch.empty((bs, 1, 1, 1), device=device).uniform_(-14.0, 14.0)
        img = img * (gain * wb) + bias
        noise_mask = (torch.rand((bs, 1, 1, 1), device=device) < 0.25).float()
        img = (img + torch.randn_like(img) * (2.0 * noise_mask)).clamp(0.0, 255.0) / 255.0
        return img.contiguous(), msk.contiguous()


# =============================================================================
# 4. Auto-Max-VRAM Batch Probe + Fast Validation + Fast TTA
# =============================================================================

def probe_max_batch_size(model: nn.Module, crop_sz: int, device: torch.device) -> int:
    total_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    model.train()
    for bs in (8, 6, 4, 2):
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            x = torch.randn((bs, 3, crop_sz, crop_sz), device=device)
            y = (torch.rand((bs, 1, crop_sz, crop_sz), device=device) > 0.95).float()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                fl, s1, aq = model(x)
                loss = loss_1px_snapping(fl, s1, aq, y, x)
            loss.backward()
            model.zero_grad(set_to_none=True)
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            del x, y, fl, s1, aq, loss
            torch.cuda.empty_cache()
            if peak_gb < (total_gb - 2.2):
                return bs
        except RuntimeError:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
    return 2


@torch.no_grad()
def evaluate_val_fast(model: nn.Module, feeder: InMemoryGPUFeeder, device: torch.device):
    model.eval()
    probs_all = []
    n_val = len(feeder.val_imgs)
    bs = 10
    for i in range(0, n_val, bs):
        im_t = feeder.val_imgs[i : i + bs].to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pl, _, _ = model(im_t.contiguous())
        probs_all.append(torch.sigmoid(pl).cpu())

    probs = torch.cat(probs_all, dim=0)
    gts = (feeder.val_msks.unsqueeze(1) > 127).float()
    gt_b = (F.max_pool2d(gts, 3, 1, 1) - gts).clamp(0.0, 1.0)
    gt_b_tol1 = F.max_pool2d(gt_b, 3, 1, 1)

    best = (-1.0, 0.0, 0.0, 0.0, 0.56)
    for thr in (0.44, 0.50, 0.56, 0.62, 0.68):
        pb = (probs >= thr).float()
        inter = (pb * gts).sum(dim=(1, 2, 3))
        denom = pb.sum(dim=(1, 2, 3)) + gts.sum(dim=(1, 2, 3))
        pos_valid = gts.sum(dim=(1, 2, 3)) > 200
        mdice = float(((2.0 * inter + 1e-6) / (denom + 1e-6))[pos_valid].mean().item())
        union = (pb + gts - pb * gts).sum(dim=(1, 2, 3))
        miou = float(((inter + 1e-6) / (union + 1e-6))[pos_valid].mean().item())
        pr_b = (F.max_pool2d(pb, 3, 1, 1) - pb).clamp(0.0, 1.0)
        pr_b_tol1 = F.max_pool2d(pr_b, 3, 1, 1)
        bp = float(((pr_b * gt_b_tol1).sum() / pr_b.sum().clamp(min=1.0)).item())
        br = float(((gt_b * pr_b_tol1).sum() / gt_b.sum().clamp(min=1.0)).item())
        bf1 = 2.0 * bp * br / max(1e-6, bp + br)
        score = 0.45 * mdice + 0.55 * bf1
        if score > best[0]:
            best = (score, mdice, miou, bf1, thr)
    return best


@torch.no_grad()
def predict_tiled_1x_fast(model: nn.Module, img_rgb: np.ndarray, device: torch.device, tile: int = 640, stride: int = 480, batch_size: int = 12):
    H, W = img_rgb.shape[:2]
    ys = list(range(0, max(1, H - tile + 1), stride))
    if ys[-1] + tile < H: ys.append(max(0, H - tile))
    xs = list(range(0, max(1, W - tile + 1), stride))
    if xs[-1] + tile < W: xs.append(max(0, W - tile))

    win = np.maximum(np.outer(np.hanning(tile).astype(np.float32), np.hanning(tile).astype(np.float32)), 0.08)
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
        bt = (torch.from_numpy(np.stack(crops)).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0).contiguous()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pl, _, _ = model(bt)
            probs = torch.sigmoid(pl).squeeze(1).float().cpu().numpy()
        for (y0, x0), p in zip(chunk, probs):
            he, we = min(tile, H - y0), min(tile, W - x0)
            prob_acc[y0 : y0 + he, x0 : x0 + we] += p[:he, :we] * win[:he, :we]
            wt_acc[y0 : y0 + he, x0 : x0 + we] += win[:he, :we]
    return prob_acc / np.maximum(wt_acc, 1e-6)


@torch.no_grad()
def predict_4view_tta_1x_fast(model: nn.Module, img_rgb: np.ndarray, device: torch.device, tag: str):
    t0 = time.time()
    views = [
        ("orig", img_rgb, lambda a: a),
        ("hflip", np.ascontiguousarray(img_rgb[:, ::-1]), lambda a: a[:, ::-1]),
        ("vflip", np.ascontiguousarray(img_rgb[::-1, :]), lambda a: a[::-1, :]),
        ("rot180", np.ascontiguousarray(img_rgb[::-1, ::-1]), lambda a: a[::-1, ::-1]),
    ]
    acc = np.zeros(img_rgb.shape[:2], dtype=np.float32)
    for vi, (vname, im_v, inv_fn) in enumerate(views, 1):
        acc += inv_fn(predict_tiled_1x_fast(model, im_v, device, 640, 480, batch_size=12))
        el = time.time() - t0
        rem = el * (4 - vi) / vi
        print(f"[TTA {tag} {vi}/4 ({vname})] el={el:.1f}s | ETA={rem:.1f}s (~{now_cst_str(rem)})", flush=True)
    return acc * 0.25


def main():
    t_all = time.time()
    assert torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True
    tot_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)

    in_dir = resolve_dir_containing("target_task.png")
    cache_dir = resolve_dir_containing("syn_imgs.npy")
    print(f"=== [{RUN_TAG}] GPU={torch.cuda.get_device_name(0)} ({tot_vram_gb:.1f}GB) | Start={now_cst_str()} ===", flush=True)

    t0 = time.time()
    feeder = InMemoryGPUFeeder(cache_dir, NUM_SYN)
    t_preload = time.time() - t0

    t0 = time.time()
    model = FullResSegFormer1pxFast().to(device)
    bs = probe_max_batch_size(model, CROP_SIZE, device)
    grad_accum = max(1, math.ceil(8 / bs))
    eff_bs = bs * grad_accum
    steps_per_ep = SAMPLES_PER_EPOCH // bs
    total_opt_steps = math.ceil((EPOCHS * steps_per_ep) / grad_accum)
    t_init = time.time() - t0

    bb_params = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    lr_scale = math.sqrt(eff_bs / 8.0)
    opt = torch.optim.AdamW(
        [{"params": bb_params, "lr": 6.5e-5 * lr_scale, "weight_decay": 1e-4}, {"params": head_params, "lr": 6.5e-4 * lr_scale, "weight_decay": 1e-4}],
        fused=True,
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=[6.5e-5 * lr_scale, 6.5e-4 * lr_scale],
        total_steps=total_opt_steps,
        pct_start=0.15,
        anneal_strategy="cos",
    )
    scaler = torch.amp.GradScaler("cuda")

    print(
        f"[Config] crop={CROP_SIZE}x{CROP_SIZE} (1.0x native!) | BS={bs} | grad_accum={grad_accum} | eff_bs={eff_bs} | "
        f"epochs={EPOCHS} x {SAMPLES_PER_EPOCH} samples ({steps_per_ep} steps/ep) | init={t_init:.1f}s",
        flush=True,
    )

    t_train0 = time.time()
    best_score = -1.0
    best_stats = {}
    ep_logs = []
    ckpt_path = os.path.join(WORK_DIR, "best_1px_v5.pt")
    torch.cuda.reset_peak_memory_stats(device)

    for ep in range(1, EPOCHS + 1):
        model.train()
        t_ep = time.time()
        loss_acc = 0.0
        opt.zero_grad(set_to_none=True)

        pbar = tqdm(
            range(1, steps_per_ep + 1),
            desc=f"Ep {ep}/{EPOCHS}",
            file=sys.stdout,
            ascii=True,
            mininterval=4.0,
            ncols=108,
        )
        for step_i in pbar:
            img_t, gt_t = feeder.next_gpu_batch(bs, CROP_SIZE, device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                fl, s1, aq = model(img_t)
                loss = loss_1px_snapping(fl, s1, aq, gt_t, img_t) / float(grad_accum)
            scaler.scale(loss).backward()
            loss_acc += float(loss.item()) * float(grad_accum)

            if step_i % grad_accum == 0 or step_i == steps_per_ep:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()

            if step_i % max(1, steps_per_ep // 5) == 0 or step_i == steps_per_ep:
                done_all = (ep - 1) * steps_per_ep + step_i
                tot_all = EPOCHS * steps_per_ep
                el = time.time() - t_train0
                ips = (done_all * bs) / max(el, 1e-3)
                rem_all = el * (tot_all - done_all) / max(1, done_all) + 25.0
                vram = torch.cuda.max_memory_allocated(device) / (1024**3)
                pbar.set_postfix_str(f"loss={loss_acc/step_i:.4f} {ips:.1f}img/s VRAM={vram:.1f}G ETA~{now_cst_str(rem_all)}")

        ep_train_s = time.time() - t_ep
        t_v0 = time.time()
        score, mdice, miou, bf1, bthr = evaluate_val_fast(model, feeder, device)
        val_s = time.time() - t_v0
        ips_ep = (steps_per_ep * bs) / max(ep_train_s, 1e-3)
        ep_logs.append({"ep": ep, "loss": round(loss_acc / steps_per_ep, 4), "ips": round(ips_ep, 1), "val_dice": round(mdice, 4), "val_iou": round(miou, 4), "bf1_1px": round(bf1, 4), "thr": bthr, "train_s": round(ep_train_s, 1), "val_s": round(val_s, 1)})
        print(
            f">>> [Ep {ep}/{EPOCHS} DONE] {ips_ep:.1f} img/s | val_Dice={mdice:.4f} | val_IoU={miou:.4f} | "
            f"BF1@1px={bf1:.4f} | thr={bthr:.2f} | train={ep_train_s:.1f}s val={val_s:.1f}s",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_stats = {"epoch": ep, "val_dice": round(mdice, 4), "val_iou": round(miou, 4), "bf1_1px": round(bf1, 4), "best_thr": bthr}
            torch.save({"state_dict": model.state_dict(), "stats": best_stats}, ckpt_path)

    t_train_total = time.time() - t_train0
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)

    # Free training host RAM & run pure 1.0x 4-View TTA on target_task.png & hr_test.png!
    del feeder
    gc.collect()
    torch.cuda.empty_cache()

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    best_thr = float(ckpt["stats"]["best_thr"])
    print(f"\n[Inference] Best Ep={ckpt['stats']['epoch']} | BF1@1px={ckpt['stats']['bf1_1px']:.4f} | thr={best_thr:.2f}", flush=True)

    t_tta0 = time.time()
    target_rgb = cv2.cvtColor(cv2.imread(os.path.join(in_dir, "target_task.png"), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    prob_tgt = predict_4view_tta_1x_fast(model, target_rgb, device, "target_task")
    mask_tgt = ppt_postprocess(prob_tgt, thr=best_thr, min_cc_area=12, min_island_area=18)
    vis_tgt, red_tgt, blue_tgt, no_t, ni_t = draw_ppt_outer_1px(target_rgb, mask_tgt)
    cliff_tgt = boundary_cliff_metrics(target_rgb, mask_tgt, red_tgt)
    tH, tW = target_rgb.shape[:2]
    cv2.imwrite(os.path.join(WORK_DIR, "target_task_mask.png"), mask_tgt)
    cv2.imwrite(os.path.join(WORK_DIR, "target_task_prob_u8.png"), np.clip(np.round(prob_tgt * 255.0), 0, 255).astype(np.uint8))
    cv2.imwrite(os.path.join(WORK_DIR, "target_task_vis_1px.png"), cv2.cvtColor(vis_tgt, cv2.COLOR_RGB2BGR))

    tgt_boxes = [
        ("1.UPPER_SPALL", int(0.515 * tW), int(0.095 * tH), 50),
        ("2.UPPER_BEND", int(0.595 * tW), int(0.265 * tH), 50),
        ("3.LEFT_CURVED_STAIN_0FP", int(0.463 * tW), int(0.310 * tH), 50),
        ("4.MID_CRACK_LIP", int(0.565 * tW), int(0.435 * tH), 50),
        ("5.MID_HAIRLINE_BRANCH", int(0.568 * tW), int(0.545 * tH), 50),
        ("6.LOWER_CHIP_ISLAND", int(0.500 * tW), int(0.755 * tH), 50),
        ("7.WATERMARK_RING_0FP", int(0.520 * tW), int(0.822 * tH), 60),
        ("8.BOTTOM_CRACK_EXIT", int(0.478 * tW), int(0.945 * tH), 50),
    ]
    save_600pct_audit_grid(target_rgb, vis_tgt, tgt_boxes, os.path.join(WORK_DIR, "audit_target_600pct.png"))

    res_tgt = {
        "shape": [tH, tW],
        "crack_px": int((mask_tgt > 127).sum()),
        "red_outer": no_t,
        "blue_islands": ni_t,
        "left_slab_fp": int((mask_tgt[:, : int(0.42 * tW)] > 127).sum()),
        "left_curved_stain_fp": int((mask_tgt[int(0.25 * tH) : int(0.37 * tH), int(0.43 * tW) : int(0.49 * tW)] > 127).sum()),
        "wm_right_arc_fp": int((mask_tgt[int(0.785 * tH) : int(0.875 * tH), int(0.510 * tW) : int(0.565 * tW)] > 127).sum()),
        "right_slab_fp": int((mask_tgt[:, int(0.65 * tW) :] > 127).sum()),
        "cliff": cliff_tgt,
    }

    hr_test_rgb = cv2.cvtColor(cv2.imread(os.path.join(in_dir, "hr_test.png"), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    prob_hr = predict_4view_tta_1x_fast(model, hr_test_rgb, device, "hr_test")
    mask_hr = ppt_postprocess(prob_hr, thr=best_thr, min_cc_area=12, min_island_area=18)
    vis_hr, red_hr, blue_hr, no_h, ni_h = draw_ppt_outer_1px(hr_test_rgb, mask_hr)
    cliff_hr = boundary_cliff_metrics(hr_test_rgb, mask_hr, red_hr)
    hH, hW = hr_test_rgb.shape[:2]
    cv2.imwrite(os.path.join(WORK_DIR, "hr_test_mask.png"), mask_hr)
    cv2.imwrite(os.path.join(WORK_DIR, "hr_test_prob_u8.png"), np.clip(np.round(prob_hr * 255.0), 0, 255).astype(np.uint8))
    cv2.imwrite(os.path.join(WORK_DIR, "hr_test_vis_1px.png"), cv2.cvtColor(vis_hr, cv2.COLOR_RGB2BGR))

    hr_boxes = [
        ("1.LEFT_HORIZ", int(0.14 * hW), int(0.53 * hH), 50),
        ("2.LEFT_DIAG", int(0.30 * hW), int(0.61 * hH), 50),
        ("3.LOWER_HAIRLINE", int(0.305 * hW), int(0.735 * hH), 50),
        ("4.CENTER_STONES", int(0.465 * hW), int(0.665 * hH), 55),
        ("5.USER_FEEDBACK_ZONE", int(0.555 * hW), int(0.640 * hH), 55),
        ("6.MID_RIGHT_CRACK", int(0.70 * hW), int(0.645 * hH), 50),
        ("7.RIGHT_ISLAND_BELT", int(0.865 * hW), int(0.685 * hH), 60),
        ("8.GRASS_0FP", int(0.12 * hW), int(0.90 * hH), 55),
    ]
    save_600pct_audit_grid(hr_test_rgb, vis_hr, hr_boxes, os.path.join(WORK_DIR, "audit_hrtest_600pct.png"))
    t_tta_total = time.time() - t_tta0

    res_hr = {
        "shape": [hH, hW],
        "crack_px": int((mask_hr > 127).sum()),
        "red_outer": no_h,
        "blue_islands": ni_h,
        "grass_fp": int((mask_hr[int(0.84 * hH) :, : int(0.24 * hW)] > 127).sum()),
        "upper_slab_fp": int((mask_hr[: int(0.42 * hH), :] > 127).sum()),
        "cliff": cliff_hr,
    }

    synth_prof_p = os.path.join(cache_dir, "synth_profile.json")
    gold_cliff = json.load(open(synth_prof_p)).get("hr_gt_cliff_ref", {}) if os.path.exists(synth_prof_p) else {}
    total_trained = EPOCHS * steps_per_ep * bs
    profile = {
        "run_tag": RUN_TAG,
        "num_syn": NUM_SYN,
        "crop_size": CROP_SIZE,
        "batch_size": bs,
        "grad_accum": grad_accum,
        "eff_bs": eff_bs,
        "peak_vram_gb": round(peak_vram_gb, 2),
        "total_vram_gb": round(tot_vram_gb, 2),
        "vram_util_pct": round(100.0 * peak_vram_gb / max(tot_vram_gb, 1e-3), 1),
        "train_throughput_img_s": round(total_trained / max(t_train_total, 1e-3), 2),
        "stage_sec": {
            "ram_preload": round(t_preload, 2),
            "model_init_probe": round(t_init, 2),
            "train_and_val": round(t_train_total, 2),
            "tta_2imgs_4view": round(t_tta_total, 2),
            "total": round(time.time() - t_all, 2),
        },
        "best_stats": best_stats,
        "hr_gt_gold_cliff": gold_cliff,
        "target_task": res_tgt,
        "hr_test": res_hr,
        "epoch_logs": ep_logs,
        "finished_cst": now_cst_str(),
    }
    with open(os.path.join(WORK_DIR, "stage_profile.json"), "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
    print("\n=== V5 STAGE PROFILE ===\n" + json.dumps(profile, indent=2), flush=True)


if __name__ == "__main__":
    main()
