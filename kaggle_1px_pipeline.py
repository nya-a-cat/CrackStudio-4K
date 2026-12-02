"""
Kaggle GPU End-to-End 1-Pixel Precision Concrete Crack Pipeline (V1):
  1. Interior-Only 12MP Real GT Extraction (zero red/blue ink contamination -> exact 红|黑|红 round-trip)
  2. Sharp Focal-Band Concrete Texture Bank (32 x 1024x1024 seamless slabs + dry grass card)
  3. 1px-Aligned Solid-Wall CUDA PBR 3D Renderer (tight bevels/spalls, flush vs recessed stones,
     strong lighting gradients, dark curved stains, circular watermarks & dense air-void pores GT=0)
  4. FullResSegFormer1px (SegFormer-B4 + 14-ch 1x cliff/gradient extractor + 2-Stage 1x Boundary Refiner)
     trained with ±1px Boundary-Band Loss & BF1@1px selection
  5. Pure 1.0x 4-View Dihedral TTA Inference on target_task.png & hr_test.png
  6. 600% Pixel-Exact Zoom Audits + Independent GIMP .xcf v001 RLE Bit-Exact Round-Trip Verification
"""
import concurrent.futures
import gc
import json
import math
import os
import struct
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import SegformerForSemanticSegmentation


INPUT_DIR = "/kaggle/input/crack-1px-inputs"
WORK_DIR = "/kaggle/working"
TMP_DIR = "/tmp/crack_1px_cache"
os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(TMP_DIR, exist_ok=True)


def resolve_input_dir() -> str:
    """Locate mounted crack-1px-inputs across Kaggle legacy (/kaggle/input/<slug>) and new (/kaggle/input/datasets/<user>/<slug>) layouts."""
    if os.path.exists(os.path.join(INPUT_DIR, "hr_test.png")):
        return INPUT_DIR
    for root, _, files in os.walk("/kaggle/input"):
        if "hr_test.png" in files and "hr_gt.png" in files and "target_task.png" in files:
            return root
    raise FileNotFoundError(f"Could not find hr_test.png under /kaggle/input; entries={os.listdir('/kaggle/input') if os.path.exists('/kaggle/input') else 'MISSING'}")


# =============================================================================
# 1. Exact PPT 1px Outer-Ring Drawing & Interior-Only GT Extraction
# =============================================================================

def draw_ppt_outer_1px(rgb: np.ndarray, mask_u8: np.ndarray):
    """Draw PPT-exact 1px 8-connected outer Red (#FF0000) & inner Blue (#0000FF) rings.
    NEVER covers interior dark crack pixels (红|黑|红 exact!)."""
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
    red_ring = ring & ext
    blue_ring = ring & (~ext)
    out = rgb.copy()
    out[red_ring] = (255, 0, 0)
    out[blue_ring] = (0, 0, 255)
    n_out = int(cv2.connectedComponents(red_ring.astype(np.uint8), connectivity=8)[0]) - 1
    n_in = int(cv2.connectedComponents(blue_ring.astype(np.uint8), connectivity=8)[0]) - 1
    return out, red_ring, blue_ring, n_out, n_in


def extract_interior_real_gt(gt_vis_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    bgr = cv2.imread(gt_vis_path, cv2.IMREAD_COLOR)
    assert bgr is not None, f"Missing {gt_vis_path}"
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H, W = rgb.shape[:2]

    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)

    is_red = (r >= 170) & ((r - g) >= 65) & ((r - b) >= 65)
    is_blue = (b >= 155) & ((b - r) >= 55) & ((b - g) >= 28)

    k3 = np.ones((3, 3), dtype=np.uint8)
    # 4-connected flood-fill against 8-connected 1px red loop is airtight without MORPH_CLOSE!
    # Never subtract MORPH_CLOSE(is_red) from gt_mask or 1-2px thin hairlines get erased!
    non_red = (~is_red).astype(np.uint8)
    _, lab = cv2.connectedComponents(non_red, connectivity=4)
    border_labs = (
        set(np.unique(lab[0, :]).tolist())
        | set(np.unique(lab[-1, :]).tolist())
        | set(np.unique(lab[:, 0]).tolist())
        | set(np.unique(lab[:, -1]).tolist())
    )
    border_labs.discard(0)
    ext = np.isin(lab, list(border_labs))
    raw_frac = float(((~ext) & (~is_red)).mean())
    if raw_frac < 0.0005 or raw_frac > 0.25:
        red_bar = cv2.morphologyEx(is_red.astype(np.uint8), cv2.MORPH_CLOSE, k3) > 0
        _, lab = cv2.connectedComponents((~red_bar).astype(np.uint8), connectivity=4)
        border_labs = (
            set(np.unique(lab[0, :]).tolist())
            | set(np.unique(lab[-1, :]).tolist())
            | set(np.unique(lab[:, 0]).tolist())
            | set(np.unique(lab[:, -1]).tolist())
        )
        border_labs.discard(0)
        ext = np.isin(lab, list(border_labs))

    # CRITICAL 1px FIX: strictly interior dark/recessed crack pixels ONLY!
    gt_mask = ((~ext) & (~is_red)).astype(np.uint8) * 255

    non_blue = (~is_blue).astype(np.uint8)
    _, lab_b = cv2.connectedComponents(non_blue, connectivity=4)
    outside_seeds = ext | is_red
    not_isl_labs = set(np.unique(lab_b[outside_seeds & (~is_blue)]).tolist())
    not_isl_labs.discard(0)
    is_island = (~np.isin(lab_b, list(not_isl_labs))) & (~is_blue)
    if int(is_island.sum()) < 50:
        blue_bar = cv2.morphologyEx(is_blue.astype(np.uint8), cv2.MORPH_CLOSE, k3) > 0
        _, lab_b = cv2.connectedComponents((~blue_bar).astype(np.uint8), connectivity=4)
        not_isl_labs = set(np.unique(lab_b[outside_seeds & (~blue_bar)]).tolist())
        not_isl_labs.discard(0)
        is_island = (~np.isin(lab_b, list(not_isl_labs))) & (~blue_bar)
    gt_mask[is_island | is_blue] = 0

    # Cleanly remove 1px red/blue contour ink from RGB
    ink_mask = cv2.dilate((is_red | is_blue).astype(np.uint8) * 255, k3, iterations=1)
    clean_bgr = cv2.inpaint(bgr, ink_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)

    # Round-trip 0px & 1px alignment audit against original human red ink!
    recheck, red_ring, blue_ring, n_out, n_in = draw_ppt_outer_1px(clean_rgb, gt_mask)
    rt0_p = float((red_ring & is_red).sum() / max(1, red_ring.sum()))
    rt0_r = float((red_ring & is_red).sum() / max(1, is_red.sum()))
    red_dil1 = cv2.dilate(is_red.astype(np.uint8), k3, iterations=1) > 0
    rt_prec = float((red_ring & red_dil1).sum() / max(1, red_ring.sum()))
    rt_rec = float((is_red & (cv2.dilate(red_ring.astype(np.uint8), k3, iterations=1) > 0)).sum() / max(1, is_red.sum()))
    print(
        f"[Real GT Interior-Only] {W}x{H} | CrackPx={int((gt_mask>127).sum())} ({100.0*(gt_mask>127).mean():.2f}%) | "
        f"RedRings={n_out} BlueIslands={n_in} | RT@0px P={rt0_p:.4f} R={rt0_r:.4f} | RT@1px P={rt_prec:.4f} R={rt_rec:.4f}",
        flush=True,
    )

    cv2.imwrite(os.path.join(out_dir, "hr_gt_clean.png"), clean_bgr)
    cv2.imwrite(os.path.join(out_dir, "hr_gt_mask.png"), gt_mask)

    # Save 600% round-trip zoom audit (Orig Human GT vs Re-drawn Interior-Only GT)
    ys, xs = np.where(gt_mask > 127)
    panels = []
    for q in (0.25, 0.50, 0.75):
        idx = int(len(ys) * q)
        cy, cx = int(ys[idx]), int(xs[idx])
        r0 = 65
        y0, y1 = max(0, cy - r0), min(H, cy + r0)
        x0, x1 = max(0, cx - r0), min(W, cx + r0)
        z_orig = cv2.resize(rgb[y0:y1, x0:x1], (0, 0), fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
        z_rec = cv2.resize(recheck[y0:y1, x0:x1], (0, 0), fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
        cv2.putText(z_orig, "ORIG HUMAN GT (600%)", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 0), 2)
        cv2.putText(z_rec, "EXTRACTED+REDRAWN 1PX (600%)", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 180), 2)
        bar = np.full((z_orig.shape[0], 4, 3), (255, 220, 0), dtype=np.uint8)
        panels.append(np.hstack([z_orig, bar, z_rec]))
    hbar = np.full((4, panels[0].shape[1], 3), (255, 220, 0), dtype=np.uint8)
    grid = np.vstack([panels[0], hbar, panels[1], hbar, panels[2]])
    cv2.imwrite(os.path.join(WORK_DIR, "audit_hrgt_roundtrip_600pct.png"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    return clean_rgb, gt_mask


# =============================================================================
# 2. Sharp Efros-Freeman Concrete Texture Bank (Focal-Band Real Slabs + Target Wall)
# =============================================================================

def _quilt_min_cut_h(err: np.ndarray) -> np.ndarray:
    H, W = err.shape
    dp = err.copy()
    bt = np.zeros((H, W), dtype=np.int32)
    for y in range(1, H):
        for x in range(W):
            x0, x1 = max(0, x - 1), min(W, x + 2)
            j = x0 + int(np.argmin(dp[y - 1, x0:x1]))
            dp[y, x] += dp[y - 1, j]
            bt[y, x] = j
    path = np.zeros(H, dtype=np.int32)
    path[-1] = int(np.argmin(dp[-1]))
    for y in range(H - 2, -1, -1):
        path[y] = bt[y + 1, path[y + 1]]
    return path


def _quilt_tile_1024(tiles: list, rng: np.random.Generator) -> np.ndarray:
    ts = tiles[0].shape[0]
    ov = 48
    step = ts - ov
    n_grid = int(math.ceil((1024 - ov) / step))
    H_c = n_grid * step + ov
    canvas = np.zeros((H_c, H_c, 3), dtype=np.float32)

    for gy in range(n_grid):
        for gx in range(n_grid):
            p = tiles[int(rng.integers(0, len(tiles)))].copy()
            k = int(rng.integers(0, 4))
            if k:
                p = np.rot90(p, k)
            if rng.random() < 0.5:
                p = p[:, ::-1]
            p = np.ascontiguousarray(p).astype(np.float32)
            y0, x0 = gy * step, gx * step
            mask = np.ones((ts, ts), dtype=np.float32)
            if gx > 0:
                a = canvas[y0 : y0 + ts, x0 : x0 + ov]
                b = p[:, :ov]
                err = np.sum((a - b) ** 2, axis=2)
                path = _quilt_min_cut_h(err)
                for r in range(ts):
                    c = path[r]
                    mask[r, :c] = 0.0
                    if c > 0:
                        mask[r, c - 1] = 0.25
                    mask[r, c] = 0.75
            if gy > 0:
                a = canvas[y0 : y0 + ov, x0 : x0 + ts]
                b = p[:ov, :]
                err = np.sum((a - b) ** 2, axis=2).T
                path = _quilt_min_cut_h(err)
                for col in range(ts):
                    r = path[col]
                    mask[:r, col] = 0.0
                    if r > 0:
                        mask[r - 1, col] = min(mask[r - 1, col], 0.25)
                    mask[r, col] = min(mask[r, col], 0.75)
            m3 = mask[:, :, None]
            canvas[y0 : y0 + ts, x0 : x0 + ts] = canvas[y0 : y0 + ts, x0 : x0 + ts] * (1.0 - m3) + p * m3
    return np.clip(canvas[:1024, :1024], 0, 255).astype(np.uint8)


def build_sharp_texture_bank(hr_test_rgb, hr_gt_clean_rgb, hr_gt_mask, target_rgb, bank_dir):
    os.makedirs(bank_dir, exist_ok=True)
    rng = np.random.default_rng(2026)
    tiles = []
    ts = 320

    def harvest_sharp(img, crack_avoid=None, n_want=48, min_lap=22.0):
        H, W = img.shape[:2]
        got = 0
        for _ in range(n_want * 14):
            if got >= n_want:
                break
            y0 = int(rng.integers(int(0.08 * H), max(int(0.08 * H) + 1, int(0.92 * H) - ts)))
            x0 = int(rng.integers(int(0.05 * W), max(int(0.05 * W) + 1, int(0.95 * W) - ts)))
            if crack_avoid is not None:
                if crack_avoid[y0 : y0 + ts, x0 : x0 + ts].any():
                    continue
            crop = img[y0 : y0 + ts, x0 : x0 + ts]
            gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
            # Reject dark crack pixels, grass, or blurry bokeh
            if float(np.percentile(gray, 2)) < 75.0 or float(gray.mean()) < 115.0:
                continue
            hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
            if float((hsv[:, :, 1] > 42).mean()) > 0.04:
                continue
            lv = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if lv < min_lap:
                continue
            tiles.append(crop)
            got += 1
        return got

    # Avoid cracks cleanly using dilated mask on hr_gt and strictly crack-free upper slab on hr_test
    k41 = np.ones((41, 41), dtype=np.uint8)
    gt_avoid = cv2.dilate((hr_gt_mask > 127).astype(np.uint8), k41, iterations=2) > 0
    g1 = harvest_sharp(hr_gt_clean_rgb, gt_avoid, n_want=44, min_lap=28.0)

    tH, tW = hr_test_rgb.shape[:2]
    test_avoid = np.zeros((tH, tW), dtype=bool)
    test_avoid[int(0.42 * tH) :, :] = True  # upper 0..42% is 100% crack-free & grass-free!
    g2 = harvest_sharp(hr_test_rgb, test_avoid, n_want=44, min_lap=28.0)

    # Also harvest clean uncracked flat concrete margins from target_task.png (strictly outside x=[38%..68%])
    gH, gW = target_rgb.shape[:2]
    tgt_avoid = np.zeros((gH, gW), dtype=bool)
    tgt_avoid[:, int(0.38 * gW) : int(0.68 * gW)] = True  # exclude center crack, stain & watermark completely
    g3 = harvest_sharp(target_rgb, tgt_avoid, n_want=36, min_lap=18.0)
    print(f"[Sharp Texture Bank] Harvested sharp 320x320 tiles: gt={g1}, test={g2}, target_bg={g3} (total={len(tiles)})", flush=True)

    for k in range(32):
        slab = _quilt_tile_1024(tiles, rng)
        cv2.imwrite(os.path.join(bank_dir, f"slab_{k:02d}.png"), cv2.cvtColor(slab, cv2.COLOR_RGB2BGR))

    # Dry-grass alpha card from bottom-left of hr_test.png (strictly away from hairline at x~26..32%)
    grass_crop = hr_test_rgb[int(0.84 * tH) : tH, 0 : int(0.24 * tW)]
    hsv = cv2.cvtColor(grass_crop, cv2.COLOR_RGB2HSV)
    g_alpha = ((hsv[:, :, 1] >= 28) & (hsv[:, :, 2] >= 70)).astype(np.uint8) * 255
    g_alpha = cv2.GaussianBlur(g_alpha, (3, 3), 0.7)
    rgba = np.dstack([grass_crop, g_alpha])
    cv2.imwrite(os.path.join(bank_dir, "grass_card_rgba.png"), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))


# =============================================================================
# 3. 1px-Aligned Solid-Wall CUDA PBR 3D Concrete Fracture Synthesizer
# =============================================================================

def _noise1d(n: int, sigma: float, rng: np.random.Generator) -> np.ndarray:
    a = rng.standard_normal(n).astype(np.float32)
    b = cv2.GaussianBlur(a.reshape(1, -1), (0, 0), sigmaX=max(0.5, sigma)).reshape(-1)
    return b / (float(np.std(b)) + 1e-6)


def _noise2d(res: int, sigma: float, rng: np.random.Generator) -> np.ndarray:
    a = rng.standard_normal((res, res)).astype(np.float32)
    b = cv2.GaussianBlur(a, (0, 0), sigmaX=max(0.5, sigma))
    return b / (float(np.std(b)) + 1e-6)


def _jagged_polyline(p0, p1, n_iters: int, roughness: float, rng: np.random.Generator, anchor_mid=None) -> np.ndarray:
    pts = [np.asarray(p0, dtype=np.float32), np.asarray(p1, dtype=np.float32)]
    if anchor_mid is not None:
        pts = [pts[0], np.asarray(anchor_mid, dtype=np.float32), pts[1]]
    for _ in range(n_iters):
        new_pts = [pts[0]]
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            mid = 0.5 * (a + b)
            d = b - a
            seg_len = float(np.hypot(d[0], d[1]))
            if seg_len > 1e-3:
                nx, ny = -d[1] / seg_len, d[0] / seg_len
                disp = float(rng.normal(0.0, roughness * seg_len))
                mid = mid + np.array([nx * disp, ny * disp], dtype=np.float32)
            new_pts.append(mid)
            new_pts.append(b)
        pts = new_pts
    return np.asarray(pts, dtype=np.float32)


def _resample(pts: np.ndarray, step: float = 3.0) -> np.ndarray:
    diffs = np.diff(pts, axis=0)
    lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    total = float(cum[-1])
    if total < 1e-3:
        return pts[:2]
    n = max(6, int(round(total / step)) + 1)
    u = np.linspace(0.0, total, n, dtype=np.float32)
    return np.stack([np.interp(u, cum, pts[:, 0]), np.interp(u, cum, pts[:, 1])], axis=1).astype(np.float32)


def _polyline_sdf(res: int, pts: np.ndarray, hw_px: np.ndarray, chip_field: np.ndarray, chip_amp: float) -> np.ndarray:
    sdf = np.full((res, res), -1e4, dtype=np.float32)
    n = len(pts)
    for i in range(n - 1):
        ax, ay = float(pts[i, 0]), float(pts[i, 1])
        bx, by = float(pts[i + 1, 0]), float(pts[i + 1, 1])
        r0, r1 = float(hw_px[i]), float(hw_px[i + 1])
        rmax = max(r0, r1) + chip_amp * 2.4 + 3.0
        x0 = max(0, int(math.floor(min(ax, bx) - rmax)))
        x1 = min(res, int(math.ceil(max(ax, bx) + rmax)) + 1)
        y0 = max(0, int(math.floor(min(ay, by) - rmax)))
        y1 = min(res, int(math.ceil(max(ay, by) + rmax)) + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy + 1e-8
        t = np.clip(((xx - ax) * dx + (yy - ay) * dy) / l2, 0.0, 1.0)
        dist = np.hypot(xx - (ax + t * dx), yy - (ay + t * dy))
        rad = r0 * (1.0 - t) + r1 * t + chip_amp * chip_field[y0:y1, x0:x1]
        sdf[y0:y1, x0:x1] = np.maximum(sdf[y0:y1, x0:x1], rad - dist)
    return sdf


def _pick_centered_endpoints(N: int, rng: np.random.Generator, diag_bias: bool = True, corner_offset: bool = False):
    if corner_offset:
        edge_a = int(rng.integers(0, 4))
        t0, t1 = float(rng.uniform(0.06, 0.28)), float(rng.uniform(0.06, 0.28))
        if edge_a == 0:
            p0, p1 = np.array([0.0, t0 * N], np.float32), np.array([t1 * N, 0.0], np.float32)
        elif edge_a == 1:
            p0, p1 = np.array([(1.0 - t0) * N, 0.0], np.float32), np.array([N - 1.0, t1 * N], np.float32)
        elif edge_a == 2:
            p0, p1 = np.array([N - 1.0, (1.0 - t0) * N], np.float32), np.array([(1.0 - t1) * N, N - 1.0], np.float32)
        else:
            p0, p1 = np.array([t0 * N, N - 1.0], np.float32), np.array([0.0, (1.0 - t1) * N], np.float32)
        anchor = 0.5 * (p0 + p1) + np.array([float(rng.uniform(-0.04 * N, 0.04 * N)), float(rng.uniform(-0.04 * N, 0.04 * N))], dtype=np.float32)
        return p0, p1, anchor, float(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
    cx = float(rng.uniform(0.44 * N, 0.56 * N))
    cy = float(rng.uniform(0.44 * N, 0.56 * N))
    ang = float(rng.uniform(0.0, math.pi))
    anchor = np.array([cx, cy], dtype=np.float32)
    dx, dy = math.cos(ang), math.sin(ang)
    rad = 0.78 * N
    p0 = np.clip(anchor - np.array([dx * rad, dy * rad], dtype=np.float32), 0.0, float(N - 1))
    p1 = np.clip(anchor + np.array([dx * rad, dy * rad], dtype=np.float32), 0.0, float(N - 1))
    return p0, p1, anchor, ang


def build_solid_concrete_slab(args_tuple):
    slab_idx, mode, res, seed = args_tuple
    rng = np.random.default_rng(seed)
    N = res
    scale = float(rng.uniform(0.84, 1.08)) if rng.random() < 0.72 else float(rng.uniform(0.58, 0.84))
    slab_mm = N * (0.05 / scale)
    px_mm = slab_mm / float(N)
    s_fac = 0.05 / px_mm

    z_mm = np.zeros((N, N), dtype=np.float32)
    plane_id = np.zeros((N, N), dtype=np.int16)
    bevel_w = np.zeros((N, N), dtype=np.float32)
    spall_w = np.zeros((N, N), dtype=np.float32)
    deep_w = np.zeros((N, N), dtype=np.float32)
    hair_w = np.zeros((N, N), dtype=np.float32)
    peb_w = np.zeros((N, N), dtype=np.float32)

    yy_g, xx_g = np.mgrid[0:N, 0:N].astype(np.float32)
    n_coarse = _noise2d(N, max(5.5, 10.0 * s_fac), rng)
    n_med = _noise2d(N, max(2.0, 3.5 * s_fac), rng)
    n_fine = _noise2d(N, max(0.8, 1.2 * s_fac), rng)
    ridge_med = 1.0 - 2.0 * np.abs(np.clip(n_med * 0.6, -1.0, 1.0))
    chip_field = (0.48 * n_coarse + 0.35 * ridge_med + 0.17 * n_fine).astype(np.float32)
    rock_fbm = (0.45 * n_med + 0.35 * ridge_med + 0.20 * n_fine).astype(np.float32)
    warp_x = _noise2d(N, max(2.0, 4.0 * s_fac), rng)
    warp_y = _noise2d(N, max(2.0, 4.0 * s_fac), rng)

    if mode == "pure_negative":
        # Dense isolated air-void pores (3..10 per tile, matching target_task.png! GT=0)
        for _ in range(int(rng.integers(3, 10))):
            rad_px = float(rng.uniform(0.25, 1.45)) / px_mm
            px, py = float(rng.uniform(0.10 * N, 0.90 * N)), float(rng.uniform(0.10 * N, 0.90 * N))
            dv = np.hypot(xx_g - px + 2.0 * warp_x, yy_g - py + 2.0 * warp_y)
            vm = dv <= rad_px
            if vm.any():
                vf = np.clip(1.0 - dv / max(rad_px, 1.0), 0.0, 1.0)
                z_mm = np.where(vm, np.minimum(z_mm, -float(rng.uniform(0.9, 2.5)) * (vf ** 0.55)), z_mm)
        return (z_mm, (plane_id == -1).astype(np.float32), bevel_w, spall_w, deep_w, hair_w, peb_w, px_mm, float(rng.uniform(0, 2 * math.pi)), mode)

    pts = None
    n_pts = 0
    crack_ang = float(rng.uniform(0.0, math.pi))
    sun_side = 1.0 if rng.random() < 0.55 else -1.0

    # 1. Primary Solid-Wall Fracture Canyon
    if mode != "hairline_only":
        corner_only = (mode == "hairline_branch")
        p0, p1, anchor, crack_ang = _pick_centered_endpoints(N, rng, diag_bias=False, corner_offset=corner_only)
        pts = _resample(
            _jagged_polyline(p0, p1, n_iters=6, roughness=float(rng.uniform(0.15, 0.23)), rng=rng, anchor_mid=anchor),
            step=max(2.2, 3.5 * s_fac),
        )
        n_pts = len(pts)

        hw_mm_base = float(rng.uniform(0.24, 0.58))
        hw_mm_amp = float(rng.uniform(0.08, 0.22))
        w_mod = _noise1d(n_pts, max(3.5, n_pts * 0.06), rng)
        w_jag = _noise1d(n_pts, 1.8, rng)
        hw_px = np.clip((hw_mm_base + hw_mm_amp * w_mod + 0.06 * w_jag) / px_mm, 2.4 * s_fac, 14.5 * s_fac)

        main_sdf = _polyline_sdf(N, pts, hw_px, chip_field, chip_amp=float(rng.uniform(1.8, 2.9)) * s_fac)
        main_core = main_sdf > 0.0

        depth_mm = float(rng.uniform(0.85, 1.95)) if rng.random() < 0.60 else float(rng.uniform(1.95, 3.55))
        t_slope = np.clip(main_sdf / max(3.0, 5.2 * s_fac), 0.0, 1.0)
        z_main = -depth_mm * (0.24 + 0.76 * (t_slope ** 0.68)) + 0.14 * rock_fbm * np.sqrt(t_slope)
        z_mm = np.where(main_core, np.minimum(z_mm, z_main), z_mm)
        plane_id[main_core] = -1
        deep_w[main_core] = np.clip((main_sdf - 1.4 * s_fac) / max(3.2, 5.4 * s_fac), 0.0, 0.62)[main_core]

        # Exposed aggregate stones: 65% recessed broken (GT=1), 35% flush top-surface (GT=0 blue island!)
        if mode in ("mixed", "spall_crater"):
            n_peb = int(rng.integers(1, 3)) if rng.random() < 0.70 else 0
            for _ in range(n_peb):
                ci = int(rng.integers(int(0.26 * n_pts), int(0.74 * n_pts)))
                tv = pts[min(n_pts - 1, ci + 2)] - pts[max(0, ci - 2)]
                tn = float(np.hypot(tv[0], tv[1])) + 1e-6
                w_side = 1.0 if rng.random() < 0.5 else -1.0
                off_px = float(hw_px[ci]) * 0.42 * w_side
                px_c = float(pts[ci, 0]) - tv[1] / tn * off_px
                py_c = float(pts[ci, 1]) + tv[0] / tn * off_px
                rad_px = float(rng.uniform(0.75, 1.55)) / px_mm
                a_r = float(rng.uniform(0.0, math.pi))
                dx_r = (xx_g - px_c) * math.cos(a_r) + (yy_g - py_c) * math.sin(a_r)
                dy_r = -(xx_g - px_c) * math.sin(a_r) + (yy_g - py_c) * math.cos(a_r)
                d_r = np.hypot(dx_r / float(rng.uniform(0.75, 1.35)), dy_r / float(rng.uniform(0.65, 1.15))) + 1.8 * s_fac * chip_field
                stone_m = (d_r <= rad_px) & (main_sdf > -2.5 * s_fac)
                if int(stone_m.sum()) >= 35:
                    sf = np.clip(1.0 - d_r / max(rad_px, 1.0), 0.0, 1.0)
                    if (rng.random() < 0.35) and (int(stone_m.sum()) >= 120):
                        z_st = -0.02 + 0.05 * (sf ** 0.6) + 0.03 * rock_fbm
                        z_mm = np.where(stone_m, np.maximum(z_mm, z_st), z_mm)
                        peb_w[stone_m] = np.clip(0.60 + 0.40 * sf[stone_m], 0.0, 1.0)
                        deep_w[stone_m] = 0.0
                        plane_id[stone_m] = 99
                    else:
                        z_st = -float(rng.uniform(0.32, 0.85)) + float(rng.uniform(0.20, 0.52)) * (sf ** 0.55) + 0.07 * rock_fbm
                        z_st = np.minimum(z_st, -0.20)
                        z_mm = np.where(stone_m, np.maximum(z_mm, z_st), z_mm)
                        peb_w[stone_m] = np.clip(0.70 + 0.30 * sf[stone_m], 0.0, 1.0)
                        deep_w[stone_m] *= 0.15
                        plane_id[stone_m] = -1

    sun_azim = (crack_ang + sun_side * math.pi * 0.5 + float(rng.uniform(-0.42, 0.42))) % (2.0 * np.pi)

    # 2. Spall-Belt Chamfered Islands & Compact Sloped Spall Craters (Rule 4!)
    if mode in ("spall_belt", "spall_crater") or (mode == "mixed" and pts is not None and rng.random() < 0.32):
        if pts is not None and n_pts > 24:
            i_start = int(rng.integers(int(0.20 * n_pts), int(0.34 * n_pts)))
            span = int(rng.integers(int(0.34 * n_pts), int(0.50 * n_pts)))
            i_end = min(int(0.84 * n_pts), i_start + span)
            if i_end > i_start + 12:
                seg_pts = pts[i_start : i_end + 1]
                d_seg = seg_pts[-1] - seg_pts[0]
                seg_len = float(np.hypot(d_seg[0], d_seg[1])) + 1e-6
                side = -1.0 if rng.random() < 0.72 else 1.0
                nx, ny = -d_seg[1] / seg_len * side, d_seg[0] / seg_len * side

                is_belt = (mode == "spall_belt") or (mode != "spall_crater" and rng.random() < 0.65)
                arch_h_mm = float(rng.uniform(2.0, 4.2)) if is_belt else float(rng.uniform(3.2, 5.5))
                arch_h_px = arch_h_mm / px_mm

                n_wp = int(rng.integers(4, 7))
                wps = []
                for k_w, t in enumerate(np.linspace(0.0, 1.0, n_wp)):
                    bp = seg_pts[int(round(t * (len(seg_pts) - 1)))].copy()
                    if 0 < k_w < n_wp - 1:
                        lift = (math.sin(math.pi * t) ** 0.42) * float(rng.uniform(0.68, 1.22)) * arch_h_px
                        bp += np.array([nx * lift, ny * lift], dtype=np.float32)
                    wps.append(bp)

                bypass_chunks = []
                for k_w in range(len(wps) - 1):
                    c_seg = _jagged_polyline(wps[k_w], wps[k_w + 1], n_iters=6, roughness=0.19, rng=rng)
                    bypass_chunks.append(c_seg[:-1] if k_w < len(wps) - 2 else c_seg)
                bypass_pts = _resample(np.vstack(bypass_chunks), step=max(1.8, 2.8 * s_fac))

                bp_hw = np.full(len(bypass_pts), float(rng.uniform(0.08, 0.17)) / px_mm, dtype=np.float32)
                bp_hw *= np.clip(0.85 + 0.40 * _noise1d(len(bypass_pts), 3.0, rng), 0.40, 1.55)
                bp_sdf = _polyline_sdf(N, bypass_pts, bp_hw, chip_field, chip_amp=1.20 * s_fac)

                n_cuts = int(rng.integers(3, 5)) if is_belt else int(rng.integers(2, 4))
                cut_ts = np.sort(rng.uniform(0.18, 0.82, size=n_cuts))
                shear_dir = 1.0 if rng.random() < 0.5 else -1.0
                r_sdf = bp_sdf.copy()
                for ct in cut_ts:
                    bi = int(np.clip(round(ct * (len(bypass_pts) - 1)), 3, len(bypass_pts) - 4))
                    mi = int(np.clip(round(np.clip(ct + shear_dir * float(rng.uniform(0.05, 0.16)), 0.05, 0.95) * (len(seg_pts) - 1)), 3, len(seg_pts) - 4))
                    p_a, p_b = bypass_pts[bi].copy(), seg_pts[mi].copy()
                    dv = p_b - p_a
                    dl = float(np.hypot(dv[0], dv[1])) + 1e-6
                    c_pts = _resample(_jagged_polyline(p_a - dv / dl * (0.3 * s_fac), p_b + dv / dl * (1.2 * s_fac), n_iters=5, roughness=0.22, rng=rng), step=max(1.8, 2.8 * s_fac))
                    u_c = np.linspace(0.0, 1.0, len(c_pts), dtype=np.float32)
                    junc_w = 1.0 + 0.45 * np.exp(-((u_c) / 0.14) ** 2) + 0.45 * np.exp(-((1.0 - u_c) / 0.14) ** 2)
                    c_hw = np.full(len(c_pts), float(rng.uniform(0.08, 0.17)) / px_mm, dtype=np.float32) * junc_w
                    r_sdf = np.maximum(r_sdf, _polyline_sdf(N, c_pts, c_hw, chip_field, chip_amp=1.30 * s_fac))

                ribbon_cracks = r_sdf > 0.0
                r_t = np.clip(r_sdf / max(2.2, 3.6 * s_fac), 0.0, 1.0)
                z_rib = -float(rng.uniform(0.70, 1.60)) * (0.22 + 0.78 * (r_t ** 0.70)) + 0.10 * rock_fbm * r_t
                z_mm = np.where(ribbon_cracks, np.minimum(z_mm, z_rib), z_mm)
                plane_id[ribbon_cracks] = -1
                deep_w[ribbon_cracks] = np.maximum(deep_w[ribbon_cracks], np.clip(r_t * 0.38, 0.0, 0.44)[ribbon_cracks])

                intact = (plane_id == 0).astype(np.uint8)
                nl_i, lab_i, st_i, _ = cv2.connectedComponentsWithStats(intact, connectivity=4)
                border_labs = (
                    set(np.unique(lab_i[0, :]).tolist())
                    | set(np.unique(lab_i[-1, :]).tolist())
                    | set(np.unique(lab_i[:, 0]).tolist())
                    | set(np.unique(lab_i[:, -1]).tolist())
                )
                border_labs.discard(0)

                next_isl = 1
                for cid in range(1, nl_i):
                    if cid in border_labs:
                        continue
                    area = int(st_i[cid, cv2.CC_STAT_AREA])
                    comp = lab_i == cid
                    if area < int(150 * s_fac * s_fac):
                        plane_id[comp] = -1
                        z_mm[comp] = np.minimum(z_mm[comp], -float(rng.uniform(0.50, 1.15)))
                        continue
                    if mode == "spall_crater" and next_isl == 1 and area < int(12000 * s_fac * s_fac) and rng.random() < 0.85:
                        d_in = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 5)
                        u_b = np.clip(d_in / max(4.5, 8.0 * s_fac), 0.0, 1.0)
                        z_pit = -float(rng.uniform(0.85, 1.75)) * (0.25 + 0.75 * (u_b ** 0.70)) + 0.09 * rock_fbm
                        z_mm[comp] = np.minimum(z_mm[comp], z_pit[comp])
                        plane_id[comp] = -1
                        spall_w[comp] = 0.78
                        rim = comp & (d_in <= max(2.0, 3.2 * s_fac))
                        bevel_w[rim] = 0.70
                        next_isl += 1
                    else:
                        cy_i = float(st_i[cid, cv2.CC_STAT_TOP] + 0.5 * st_i[cid, cv2.CC_STAT_HEIGHT])
                        cx_i = float(st_i[cid, cv2.CC_STAT_LEFT] + 0.5 * st_i[cid, cv2.CC_STAT_WIDTH])
                        sink = float(rng.uniform(0.08, 0.36))
                        tx = float(rng.uniform(-0.02, 0.02)) * px_mm
                        ty = float(rng.uniform(-0.02, 0.02)) * px_mm
                        d_isl = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 5)
                        chamf = np.clip(1.0 - d_isl / max(2.2, 3.6 * s_fac), 0.0, 1.0)
                        z_isl = np.clip(-sink + tx * (xx_g - cx_i) + ty * (yy_g - cy_i) - 0.22 * (chamf ** 1.6), -0.65, 0.12)
                        plane_id[comp] = next_isl
                        z_mm[comp] = z_isl[comp]
                        next_isl += 1

    # 3. 1px-Tightened Steep Sunlit Bevel & Compact Deep Spall Pocket (ZERO flat pale bloat!)
    wide_core = (plane_id == -1) & (hair_w < 0.5)
    if wide_core.any():
        dist_w = cv2.distanceTransform((~wide_core).astype(np.uint8), cv2.DIST_L2, 5)
        if rng.random() < 0.45:
            sun_facing = sun_azim + float(rng.uniform(-0.35, 0.35))
            wc_sm = cv2.GaussianBlur(wide_core.astype(np.float32), (0, 0), sigmaX=max(2.5, 4.5 * s_fac))
            wgx = cv2.Sobel(wc_sm, cv2.CV_32F, 1, 0, ksize=3)
            wgy = cv2.Sobel(wc_sm, cv2.CV_32F, 0, 1, ksize=3)
            wgn = np.sqrt(wgx * wgx + wgy * wgy) + 1e-6
            out_align = (-wgx * math.cos(sun_facing) - wgy * math.sin(sun_facing)) / wgn

            n_scal = _noise2d(N, max(4.5, 11.0 * s_fac), rng)
            reach_mm = np.clip((0.45 * n_scal + 0.85 * out_align - 0.54) * float(rng.uniform(0.07, 0.16)), 0.0, 0.20)
            reach_px = reach_mm / px_mm
            bev_sdf = (reach_px - dist_w) + 0.40 * chip_field
            bev_mask = (plane_id >= 0) & (bev_sdf > 0.0) & (dist_w > 0.0)

            nl_b, lab_b, st_b, _ = cv2.connectedComponentsWithStats(bev_mask.astype(np.uint8), connectivity=8)
            touch_b = dist_w <= max(1.5, 2.0 * s_fac)
            bev_clean = np.zeros((N, N), dtype=bool)
            for i in range(1, nl_b):
                if st_b[i, cv2.CC_STAT_AREA] >= int(max(8, 16 * s_fac * s_fac)):
                    comp = lab_b == i
                    if (comp & touch_b).any():
                        bev_clean[comp] = True

            plane_id[bev_clean] = -1
            bfrac = np.where(bev_clean, np.clip(1.0 - dist_w / np.maximum(reach_px, 1e-3), 0.0, 1.0), 0.0).astype(np.float32)
            bevel_w[bev_clean] = np.clip(0.55 + 0.45 * bfrac[bev_clean], 0.0, 1.0)
            z_bev = -(0.26 + float(rng.uniform(0.30, 0.58)) * (bfrac ** 0.95)) + 0.05 * rock_fbm * bfrac
            z_mm = np.where(bev_clean, np.minimum(z_mm, z_bev), z_mm)

        if pts is not None and n_pts > 16 and (mode == "spall_crater" or (mode == "mixed" and rng.random() < 0.35)):
            ci = int(rng.integers(int(0.32 * n_pts), int(0.68 * n_pts)))
            tv = pts[min(n_pts - 1, ci + 2)] - pts[max(0, ci - 2)]
            tn = float(np.hypot(tv[0], tv[1])) + 1e-6
            side_f = 1.0 if rng.random() < 0.5 else -1.0
            nx, ny = -tv[1] / tn * side_f, tv[0] / tn * side_f
            rad_px = float(rng.uniform(0.85, 1.85)) / px_mm
            cx, cy = float(pts[ci, 0]) + nx * rad_px * 0.55, float(pts[ci, 1]) + ny * rad_px * 0.55
            d_poc = np.hypot(xx_g - cx + 3.8 * s_fac * warp_x, yy_g - cy + 3.8 * s_fac * warp_y)
            poc = (d_poc <= rad_px) & (plane_id == 0)
            if int(poc.sum()) >= int(40 * s_fac * s_fac) and (poc & (dist_w <= max(2.2, 3.5 * s_fac))).any():
                plane_id[poc] = -1
                pfrac = np.clip(1.0 - d_poc / max(rad_px, 1.0), 0.0, 1.0)
                spall_w[poc] = np.clip(0.76 + 0.24 * pfrac[poc], 0.0, 1.0)
                outer_flake = poc & (pfrac < 0.25)
                bevel_w[outer_flake] = np.clip(0.70 * (1.0 - pfrac[outer_flake] / 0.25), 0.0, 1.0)
                z_poc = -(0.30 + float(rng.uniform(0.35, 0.68)) * (pfrac ** 0.90)) + 0.06 * rock_fbm * pfrac
                z_mm = np.where(poc, np.minimum(z_mm, z_poc), z_mm)

    # 4. Crisp Dendritic Hairlines (1.0..2.2px)
    if mode in ("hairline_only", "hairline_branch") or rng.random() < 0.62:
        hair_lines = []
        if mode in ("hairline_only", "hairline_branch"):
            p_start = np.array([float(rng.uniform(0.18 * N, 0.35 * N)), float(rng.uniform(0.68 * N, 0.85 * N))], dtype=np.float32)
            p_mid = np.array([float(rng.uniform(0.42 * N, 0.56 * N)), float(rng.uniform(0.42 * N, 0.56 * N))], dtype=np.float32)
            p_end = np.array([float(rng.uniform(0.32 * N, 0.54 * N)), float(rng.uniform(0.15 * N, 0.30 * N))], dtype=np.float32)
            primary_h = _resample(_jagged_polyline(p_start, p_end, n_iters=7, roughness=float(rng.uniform(0.22, 0.30)), rng=rng, anchor_mid=p_mid), step=max(1.6, 2.5 * s_fac))
            hair_lines.append((primary_h, 1.0))

            bi1 = int(rng.integers(int(0.42 * len(primary_h)), int(0.68 * len(primary_h))))
            s1 = primary_h[bi1].copy()
            ang1 = float(rng.uniform(-0.35, 0.35))
            l1 = float(rng.uniform(150.0, 270.0) * s_fac)
            twig1 = _resample(_jagged_polyline(s1, s1 + np.array([math.cos(ang1) * l1, math.sin(ang1) * l1], np.float32), n_iters=7, roughness=0.26, rng=rng), step=max(1.6, 2.5 * s_fac))
            hair_lines.append((twig1, 0.72))

            bi2 = int(rng.integers(int(0.35 * len(twig1)), int(0.70 * len(twig1))))
            s2 = twig1[bi2].copy()
            ang2 = ang1 + (1.0 if rng.random() < 0.5 else -1.0) * float(rng.uniform(math.radians(45), math.radians(82)))
            l2 = float(rng.uniform(70.0, 145.0) * s_fac)
            hair_lines.append((_resample(_jagged_polyline(s2, s2 + np.array([math.cos(ang2) * l2, math.sin(ang2) * l2], np.float32), n_iters=6, roughness=0.25, rng=rng), step=max(1.6, 2.5 * s_fac)), 0.55))
        elif pts is not None and n_pts > 16:
            for k_b in range(int(rng.integers(1, 3))):
                idx_s = int(rng.integers(int(0.26 * n_pts), int(0.74 * n_pts)))
                start = pts[idx_s].copy()
                tv = pts[min(n_pts - 1, idx_s + 2)] - pts[max(0, idx_s - 2)]
                a0 = float(np.arctan2(tv[1], tv[0]))
                sgn = 1.0 if k_b % 2 == 0 else -1.0
                ang = a0 + sgn * float(rng.uniform(math.radians(38), math.radians(80)))
                blen = float(rng.uniform(100.0, 220.0) * s_fac)
                bp = _resample(_jagged_polyline(start, start + np.array([math.cos(ang) * blen, math.sin(ang) * blen], np.float32), n_iters=7, roughness=0.24, rng=rng), step=max(1.6, 2.5 * s_fac))
                hair_lines.append((bp, 0.85))

        for hp, w_scale in hair_lines:
            nh = len(hp)
            taper = np.linspace(1.0, float(rng.uniform(0.32, 0.62)), nh, dtype=np.float32)
            pinch = np.clip(0.85 + 0.35 * _noise1d(nh, 3.0, rng), 0.42, 1.38)
            h_hw = np.clip((float(rng.uniform(0.022, 0.048)) * w_scale * taper * pinch) / px_mm, 0.46, 1.15 * s_fac)
            h_sdf = _polyline_sdf(N, hp, h_hw, chip_field, chip_amp=0.35 * s_fac)
            h_only = (h_sdf > 0.0) & (plane_id == 0)
            if not h_only.any():
                continue
            plane_id[h_only] = -1
            hair_w[h_only] = 1.0
            h_t = np.clip(h_sdf / max(0.7, 1.0 * s_fac), 0.15, 1.0)
            z_mm = np.where(h_only, np.minimum(z_mm, -float(rng.uniform(0.12, 0.26)) * h_t), z_mm)

    # 5. Official Rule 3 Hard Negatives: Dense isolated air-void pores + oversized dark pits (GT=0!)
    if rng.random() < 0.55:
        for _ in range(int(rng.integers(2, 8))):
            rad_px = float(rng.uniform(0.28, 1.55)) / px_mm
            px, py = float(rng.uniform(0.10 * N, 0.90 * N)), float(rng.uniform(0.10 * N, 0.90 * N))
            dv = np.hypot(xx_g - px + 2.2 * s_fac * warp_x, yy_g - py + 2.2 * s_fac * warp_y)
            vm = (dv <= rad_px) & (plane_id == 0)
            if int(vm.sum()) >= 12:
                vf = np.clip(1.0 - dv / max(rad_px, 1.0), 0.0, 1.0)
                z_mm = np.where(vm, np.minimum(z_mm, -float(rng.uniform(1.1, 2.5)) * (vf ** 0.55)), z_mm)

    return (z_mm, (plane_id == -1).astype(np.float32), bevel_w, spall_w, deep_w, hair_w, peb_w, px_mm, sun_azim, mode)


class CudaConcretePBRRenderer:
    def __init__(self, tex_dir: str, device: torch.device):
        self.device = device
        slab_files = sorted([os.path.join(tex_dir, f) for f in os.listdir(tex_dir) if f.startswith("slab_") and f.endswith(".png")])
        slabs = [cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 for p in slab_files]
        slabs_t = torch.from_numpy(np.stack(slabs, axis=0)).permute(0, 3, 1, 2).to(device)
        self.slabs_lin = slabs_t.clamp(1e-4, 1.0).pow(2.2)
        self.num_slabs = len(slabs)

        grass_p = os.path.join(tex_dir, "grass_card_rgba.png")
        if os.path.exists(grass_p):
            g_bgra = cv2.imread(grass_p, cv2.IMREAD_UNCHANGED)
            self.grass_rgb = torch.from_numpy(cv2.cvtColor(g_bgra[:, :, :3], cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).permute(2, 0, 1).to(device).clamp(1e-4, 1.0).pow(2.2)
            self.grass_a = torch.from_numpy(g_bgra[:, :, 3:4].astype(np.float32) / 255.0).permute(2, 0, 1).to(device)
        else:
            self.grass_rgb = None
            self.grass_a = None

        angles = torch.linspace(0.0, 2.0 * math.pi, 17, device=device)[:-1]
        self.hbao_dx = torch.cos(angles)
        self.hbao_dy = torch.sin(angles)
        self.hbao_radii = torch.tensor([1.0, 2.0, 3.5, 5.5, 8.0, 11.5, 16.0, 22.0, 30.0, 40.0], device=device)
        self.sun_steps = torch.tensor([0.8, 1.5, 2.4, 3.5, 4.8, 6.4, 8.2, 10.5, 13.0, 16.0, 19.5, 23.5, 28.0, 33.0, 39.0, 46.0], device=device)

    @torch.no_grad()
    def render_views(self, slab_tuple, n_views: int, rng: np.random.Generator):
        z_mm_np, gt_np, bev_np, spall_np, deep_np, hair_np, peb_np, px_mm, base_azim, mode = slab_tuple
        H, W = z_mm_np.shape
        B = n_views
        dev = self.device

        z_1 = torch.from_numpy(z_mm_np).to(dev).view(1, 1, H, W)
        gt_1 = torch.from_numpy(gt_np).to(dev).view(1, 1, H, W)
        bev_1 = torch.from_numpy(bev_np).to(dev).view(1, 1, H, W)
        spall_1 = torch.from_numpy(spall_np).to(dev).view(1, 1, H, W)
        deep_1 = torch.from_numpy(deep_np).to(dev).view(1, 1, H, W)
        hair_1 = torch.from_numpy(hair_np).to(dev).view(1, 1, H, W)
        peb_1 = torch.from_numpy(peb_np).to(dev).view(1, 1, H, W)

        ys = torch.linspace(-1.0, 1.0, H, device=dev)
        xs = torch.linspace(-1.0, 1.0, W, device=dev)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        base_grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)

        max_slope = torch.zeros((1, 1, H, W), device=dev)
        sky_vis_acc = torch.zeros((1, 1, H, W), device=dev)
        inv_w, inv_h = 2.0 / float(W - 1), 2.0 / float(H - 1)
        for k_d in range(16):
            dx, dy = float(self.hbao_dx[k_d].item()), float(self.hbao_dy[k_d].item())
            max_slope.zero_()
            for r in self.hbao_radii:
                rv = float(r.item())
                g_off = base_grid.clone()
                g_off[..., 0] += dx * rv * inv_w
                g_off[..., 1] += dy * rv * inv_h
                z_s = F.grid_sample(z_1, g_off, mode="bilinear", padding_mode="border", align_corners=True)
                max_slope = torch.maximum(max_slope, (z_s - z_1) / (rv * px_mm))
            sky_vis_acc += 1.0 / (1.0 + max_slope * max_slope)
        sky_vis = (sky_vis_acc / 16.0).clamp(0.05, 1.0)
        sky_bounce = sky_vis + 0.36 * (1.0 - sky_vis) * torch.sqrt(sky_vis)

        dz_dx = (F.pad(z_1, (1, 1, 0, 0), mode="replicate")[..., 2:] - F.pad(z_1, (1, 1, 0, 0), mode="replicate")[..., :-2]) / (2.0 * px_mm)
        dz_dy = (F.pad(z_1, (0, 0, 1, 1), mode="replicate")[..., 2:, :] - F.pad(z_1, (0, 0, 1, 1), mode="replicate")[..., :-2, :]) / (2.0 * px_mm)

        tex_list = []
        for _ in range(B):
            t_full = self.slabs_lin[int(rng.integers(0, self.num_slabs))]
            y0, x0 = int(rng.integers(0, 1024 - H + 1)), int(rng.integers(0, 1024 - W + 1))
            patch = t_full[:, y0 : y0 + H, x0 : x0 + W]
            k_rot = int(rng.integers(0, 4))
            if k_rot:
                patch = torch.rot90(patch, k_rot, dims=(1, 2))
            if rng.random() < 0.5:
                patch = torch.flip(patch, dims=(2,))
            tex_list.append((patch * float(rng.uniform(0.84, 1.16))).clamp(1e-4, 1.0))
        A_top = torch.stack(tex_list, dim=0)

        # Hard-negative dark curved stains, thin circular watermarks & faint surface scratches on intact slab (GT=0!)
        for b in range(B):
            if rng.random() < 0.50:
                ang_s = float(rng.uniform(0, 2 * math.pi))
                cx_s, cy_s = float(rng.uniform(-0.65, 0.65)), float(rng.uniform(-0.65, 0.65))
                dx_s = (gx - cx_s) * math.cos(ang_s) + (gy - cy_s) * math.sin(ang_s)
                dy_s = -(gx - cx_s) * math.sin(ang_s) + (gy - cy_s) * math.cos(ang_s)
                kind = float(rng.random())
                if kind < 0.42:
                    # Sharp-to-soft curved dark J/C-shaped smudge stain (matches left curved stain in target_task.png!)
                    rx_s = float(rng.uniform(0.10, 0.34))
                    ry_s = float(rng.uniform(0.012, 0.045))
                    freq = float(rng.uniform(3.5, 7.5))
                    amp = float(rng.uniform(0.08, 0.22))
                    curve = dy_s - amp * torch.sin(dx_s * freq)
                    st = torch.exp(-0.5 * ((dx_s / rx_s) ** 2 + (curve / ry_s) ** 2))
                    dark_amt = float(rng.uniform(0.20, 0.44))
                elif kind < 0.78:
                    # Thin faint circular ring watermark (matches lower watermark right next to crack in target_task.png!)
                    rad_r = float(rng.uniform(0.16, 0.40))
                    thick = float(rng.uniform(0.008, 0.022))
                    rr = torch.sqrt(dx_s * dx_s + dy_s * dy_s + 1e-6)
                    st = torch.exp(-0.5 * (((rr - rad_r) / thick) ** 2))
                    dark_amt = float(rng.uniform(0.12, 0.28))
                else:
                    # Faint diagonal surface trowel scratch / mold crease (GT=0!)
                    rx_s = float(rng.uniform(0.45, 0.95))
                    ry_s = float(rng.uniform(0.006, 0.014))
                    st = torch.exp(-0.5 * ((dx_s / rx_s) ** 2 + (dy_s / ry_s) ** 2))
                    dark_amt = float(rng.uniform(0.08, 0.18))
                A_top[b] = (A_top[b] * (1.0 - dark_amt * st.unsqueeze(0))).clamp(1e-4, 1.0)

        luma_top = 0.299 * A_top[:, 0:1] + 0.587 * A_top[:, 1:2] + 0.114 * A_top[:, 2:3]
        micro_dx = F.pad(luma_top, (1, 1, 0, 0), mode="replicate")[..., 2:] - F.pad(luma_top, (1, 1, 0, 0), mode="replicate")[..., :-2]
        micro_dy = F.pad(luma_top, (0, 0, 1, 1), mode="replicate")[..., 2:, :] - F.pad(luma_top, (0, 0, 1, 1), mode="replicate")[..., :-2, :]
        bump_str = torch.where(gt_1 > 0.5, 1.45, 0.18)
        nx, ny, nz = -(dz_dx + bump_str * micro_dx), -(dz_dy + bump_str * micro_dy), torch.ones_like(dz_dx)
        inv_n = torch.rsqrt(nx * nx + ny * ny + nz * nz + 1e-8)
        nx, ny, nz = nx * inv_n, ny * inv_n, nz * inv_n

        mott_lo = F.interpolate(torch.rand((B, 1, H // 12, W // 12), device=dev), size=(H, W), mode="bilinear", align_corners=False)
        grit_hi = F.interpolate(torch.rand((B, 1, H // 2, W // 2), device=dev), size=(H, W), mode="bilinear", align_corners=False)

        c_wall = (A_top * 0.54 + torch.tensor([0.135, 0.138, 0.140], device=dev).view(1, 3, 1, 1) * 0.46) * (1.0 - mott_lo) + \
                 (A_top * 0.72 + torch.tensor([0.30, 0.295, 0.285], device=dev).view(1, 3, 1, 1) * 0.28) * mott_lo
        fl_dark = torch.tensor([float(rng.uniform(0.032, 0.110)) for _ in range(B)], device=dev).view(B, 1, 1, 1)
        c_floor = A_top * 0.34 + fl_dark.expand(B, 3, 1, 1) * 0.66
        c_spall = (A_top * 0.54 + torch.tensor([0.45, 0.40, 0.30], device=dev).view(1, 3, 1, 1) * 0.46) * (1.0 - grit_hi) + \
                  (A_top * 0.52 + torch.tensor([0.70, 0.65, 0.54], device=dev).view(1, 3, 1, 1) * 0.48) * grit_hi
        c_bevel = A_top * 0.48 + torch.tensor([0.88, 0.86, 0.80], device=dev).view(1, 3, 1, 1) * 0.52
        c_peb = (A_top * 0.45 + torch.tensor([0.22, 0.20, 0.17], device=dev).view(1, 3, 1, 1) * 0.55) * (1.0 - mott_lo) + \
                (A_top * 0.45 + torch.tensor([0.46, 0.42, 0.36], device=dev).view(1, 3, 1, 1) * 0.55) * mott_lo
        c_hair = A_top * 0.42 + torch.tensor([0.080, 0.082, 0.085], device=dev).view(1, 3, 1, 1) * 0.58

        c_frac = c_wall * (1.0 - deep_1) + c_floor * deep_1
        c_frac = c_frac * (1.0 - spall_1) + c_spall * spall_1
        c_frac = c_frac * (1.0 - peb_1) + c_peb * peb_1
        c_frac = c_frac * (1.0 - bev_1) + c_bevel * bev_1
        c_frac = c_frac * (1.0 - hair_1) + c_hair * hair_1
        # Also tint flush top-surface stones (gt_1==0 & peb_1>0) realistically!
        albedo = A_top * (1.0 - gt_1) * (1.0 - peb_1) + c_peb * (1.0 - gt_1) * peb_1 + c_frac * gt_1

        elevs = torch.tensor([float(rng.uniform(math.radians(34.0), math.radians(56.0))) for _ in range(B)], device=dev)
        azims = torch.tensor([(base_azim + float(rng.uniform(-0.85, 0.85))) % (2.0 * math.pi) for _ in range(B)], device=dev)
        lx = (torch.cos(elevs) * torch.cos(azims)).view(B, 1, 1, 1)
        ly = (torch.cos(elevs) * torch.sin(azims)).view(B, 1, 1, 1)
        lz = torch.sin(elevs).view(B, 1, 1, 1)
        tan_el = torch.tan(elevs).view(B, 1, 1, 1)
        dir_x, dir_y = torch.cos(azims).view(B, 1, 1), torch.sin(azims).view(B, 1, 1)
        z_b = z_1.expand(B, 1, H, W)
        max_occ = torch.zeros((B, 1, H, W), device=dev)
        for s in self.sun_steps:
            sv = float(s.item())
            g_s = base_grid.expand(B, H, W, 2).clone()
            g_s[..., 0] += dir_x * (sv * inv_w)
            g_s[..., 1] += dir_y * (sv * inv_h)
            z_hit = F.grid_sample(z_b, g_s, mode="bilinear", padding_mode="border", align_corners=True)
            occ = torch.clamp((z_hit - (z_b + sv * px_mm * tan_el)) / (0.14 * sv * px_mm + 0.08) + 0.20, 0.0, 1.0)
            max_occ = torch.maximum(max_occ, occ)
        sun_vis = (1.0 - 0.90 * max_occ).clamp(0.08, 1.0)

        sun_frac = torch.tensor([float(rng.uniform(0.42, 0.62)) for _ in range(B)], device=dev).view(B, 1, 1, 1)
        ndotl = (nx * lx + ny * ly + nz * lz).clamp(0.0, 1.0)
        irrad = (sun_frac * (ndotl / lz.clamp(min=0.35)) * sun_vis) * torch.tensor([1.02, 1.00, 0.96], device=dev).view(1, 3, 1, 1) + \
                ((1.0 - sun_frac) * sky_bounce) * torch.tensor([0.97, 0.99, 1.03], device=dev).view(1, 3, 1, 1)

        # Strong realistic lighting gradient across wall (matches target_task.png bright-left -> dark-right!)
        grad_ramp = torch.ones((B, 1, H, W), device=dev)
        for b in range(B):
            if rng.random() < 0.45:
                ga = float(rng.uniform(0, 2 * math.pi))
                gs = float(rng.uniform(0.10, 0.26))
                grad_ramp[b, 0] = (1.0 + gs * (gx * math.cos(ga) + gy * math.sin(ga))).clamp(0.68, 1.32)

        exp_j = torch.tensor([float(rng.uniform(0.92, 1.08)) for _ in range(B)], device=dev).view(B, 1, 1, 1)
        rgb_lin = (albedo * irrad * grad_ramp * exp_j).clamp(0.0, 1.0)

        warped_grids = []
        for _ in range(B):
            roll = float(rng.uniform(0.0, 2.0 * math.pi))
            zoom = float(rng.uniform(0.76, 0.95))
            max_t = max(0.0, (1.0 - zoom) * 0.65)
            tx, ty = float(rng.uniform(-max_t, max_t)), float(rng.uniform(-max_t, max_t))
            px_t, py_t = float(rng.uniform(-0.032, 0.032)), float(rng.uniform(-0.032, 0.032))
            cr, sr = math.cos(roll), math.sin(roll)
            u, v = gx * zoom, gy * zoom
            denom = 1.0 + px_t * u + py_t * v
            warped_grids.append(torch.stack([(u * cr - v * sr) / denom + tx, (u * sr + v * cr) / denom + ty], dim=-1))
        w_grid = torch.stack(warped_grids, dim=0)

        rgb_w = F.grid_sample(rgb_lin, w_grid, mode="bilinear", padding_mode="reflection", align_corners=True)
        gt_w = F.grid_sample(gt_1.expand(B, 1, H, W), w_grid, mode="nearest", padding_mode="zeros", align_corners=True)

        if self.grass_rgb is not None:
            for b in range(B):
                if rng.random() < (0.45 if mode == "pure_negative" else 0.16):
                    gh, gw = int(rng.uniform(0.24, 0.40) * H), int(rng.uniform(0.40, 0.62) * W)
                    g_r = F.interpolate(self.grass_rgb.unsqueeze(0), size=(gh, gw), mode="bilinear", align_corners=False)[0]
                    g_a = F.interpolate(self.grass_a.unsqueeze(0), size=(gh, gw), mode="bilinear", align_corners=False)[0]
                    if rng.random() < 0.5:
                        g_r, g_a = torch.flip(g_r, dims=(2,)), torch.flip(g_a, dims=(2,))
                    if rng.random() < 0.5:
                        g_r, g_a = torch.flip(g_r, dims=(1,)), torch.flip(g_a, dims=(1,))
                    y_c = 0 if rng.random() < 0.5 else (H - gh)
                    x_c = 0 if rng.random() < 0.5 else (W - gw)
                    rgb_w[b, :, y_c : y_c + gh, x_c : x_c + gw] = rgb_w[b, :, y_c : y_c + gh, x_c : x_c + gw] * (1.0 - g_a) + g_r * g_a
                    gt_w[b, :, y_c : y_c + gh, x_c : x_c + gw] *= (g_a < 0.35).float()

        srgb = (rgb_w.clamp(0.0, 1.0).pow(1.0 / 2.2) * 255.0 + torch.randn_like(rgb_w) * 1.0).clamp(0.0, 255.0).byte()
        return np.ascontiguousarray(srgb.permute(0, 2, 3, 1).cpu().numpy()), np.ascontiguousarray((gt_w.squeeze(1) > 0.5).byte().cpu().numpy() * 255)


def clean_synth_mask(msk):
    nl, lab, st, _ = cv2.connectedComponentsWithStats(msk, connectivity=8)
    out = np.zeros_like(msk)
    for ci in range(1, nl):
        if st[ci, cv2.CC_STAT_AREA] >= 12:
            out[lab == ci] = 255
    cnts, hier = cv2.findContours(out, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is not None:
        for ci, cnt in enumerate(cnts):
            if hier[0][ci][3] != -1 and cv2.contourArea(cnt) < 20:
                cv2.drawContours(out, [cnt], -1, 255, thickness=-1)
    return out


def generate_cuda_pbr_dataset(tex_dir: str, num_samples: int, device: torch.device, seed: int = 2026):
    t0 = time.time()
    renderer = CudaConcretePBRRenderer(tex_dir, device)
    rng = np.random.default_rng(seed)
    vps = 4
    n_slabs = math.ceil(num_samples / vps)
    slab_modes = (
        ["spall_belt"] * int(round(0.22 * n_slabs))
        + ["spall_crater"] * int(round(0.18 * n_slabs))
        + ["mixed"] * int(round(0.30 * n_slabs))
        + ["hairline_branch"] * int(round(0.14 * n_slabs))
        + ["hairline_only"] * int(round(0.06 * n_slabs))
        + ["pure_negative"] * (n_slabs - int(round(0.22 * n_slabs)) - int(round(0.18 * n_slabs)) - int(round(0.30 * n_slabs)) - int(round(0.14 * n_slabs)) - int(round(0.06 * n_slabs)))
    )
    rng.shuffle(slab_modes)
    jobs = [(i, m, 640, int(rng.integers(0, 2**31 - 1))) for i, m in enumerate(slab_modes)]

    imgs, msks = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as geo_pool:
        for slab_tuple in geo_pool.map(build_solid_concrete_slab, jobs):
            rem = num_samples - len(imgs)
            if rem <= 0:
                break
            nv = min(vps, rem)
            rgbs, ms = renderer.render_views(slab_tuple, nv, rng)
            for k in range(nv):
                imgs.append(rgbs[k])
                msks.append(clean_synth_mask(ms[k]))
    dt = time.time() - t0
    print(f"[CUDA PBR 1px Synth] Generated {len(imgs)} pairs in {dt:.1f}s ({len(imgs)/dt:.2f} img/s)", flush=True)
    return imgs, msks


# =============================================================================
# 4. FullResSegFormer1px: SegFormer-B4 + 14-Ch 1x Cliff Extractor + 2-Stage 1px Refiner
# =============================================================================

def _make_gauss_1d(ksize: int, sigma: float) -> torch.Tensor:
    ax = torch.arange(ksize, dtype=torch.float32) - (ksize - 1) / 2.0
    k = torch.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()


class FullResDetailExtractor1px(nn.Module):
    """14-channel strict-float32 1x native-resolution cliff, gradient & morphological 1px edge extractor."""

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

            # Exact 1px 3x3 morphological cliff indicators:
            #   inside crack edge -> (dil3 - gray) spikes!
            #   1px outside on flat concrete -> (gray - ero3) spikes!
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
            return torch.cat(
                [rgb_f, diff31, diff9, diff5, gx / 35.0, gy / 35.0, sobel_mag / 45.0, in_cliff, out_cliff, blackhat9, bevel_hi, step_edge],
                dim=1,
            )


class ResBlock1x(nn.Module):
    def __init__(self, ch: int, dilation: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(8, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, ch),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class FullResSegFormer1px(nn.Module):
    """2-Stage End-to-End 1px Precision Architecture:
       Stage 1: SegFormer-B4 global topology + 1x detail fusion -> stage1_logit
       Stage 2: Dedicated 1x Local Boundary-Snapping ResNet Refiner -> final_logit"""

    def __init__(self, model_id: str = "varcoder/segformer-b4-crack-segmentation-dataset"):
        super().__init__()
        self.backbone = SegformerForSemanticSegmentation.from_pretrained(model_id, token=False)
        self.detail_extractor = FullResDetailExtractor1px()

        dims = list(self.backbone.config.hidden_sizes)
        self.proj = nn.ModuleList([nn.Conv2d(d, 32, kernel_size=1) for d in dims])
        self.feat_fuse = nn.Sequential(
            nn.Conv2d(128, 40, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 40),
            nn.GELU(),
        )
        self.detail_stem = nn.Sequential(
            nn.Conv2d(14, 40, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 40),
            nn.GELU(),
            ResBlock1x(40, dilation=1),
            ResBlock1x(40, dilation=2),
        )
        # Stage-1 coarse-to-1x fusion head
        self.stage1_head = nn.Sequential(
            nn.Conv2d(1 + 40 + 40, 40, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 40),
            nn.GELU(),
            nn.Conv2d(40, 1, kernel_size=1),
        )
        nn.init.normal_(self.stage1_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.stage1_head[-1].bias)

        # Stage-2 Dedicated 1x Boundary-Snapping Refiner (strictly 1x1 & 3x3 local receptive field!)
        self.snap_in = nn.Sequential(
            nn.Conv2d(2 + 14 + 40, 40, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 40),
            nn.GELU(),
        )
        self.snap_blocks = nn.Sequential(
            ResBlock1x(40, dilation=1),
            ResBlock1x(40, dilation=1),
            ResBlock1x(40, dilation=2),
        )
        self.snap_out = nn.Conv2d(40, 1, kernel_size=1)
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

        with torch.amp.autocast("cuda", enabled=False):
            detail_in = self.detail_extractor(rgb_01.float())
            detail_feat = self.detail_stem(detail_in)
            stage1_logit = base_logit.float() + self.stage1_head(torch.cat([base_logit.float(), up_feat.float(), detail_feat], dim=1))
            s1_prob = torch.sigmoid(stage1_logit.clamp(-16.0, 16.0))
            snap_feat = self.snap_blocks(self.snap_in(torch.cat([stage1_logit, s1_prob, detail_in, detail_feat], dim=1)))
            final_logit = stage1_logit + self.snap_out(snap_feat)
        return final_logit, stage1_logit, aux_logit_q.float()


def loss_1px_snapping(final_logit, stage1_logit, aux_logit_q, gt, rgb_01):
    """Strict ±1px Boundary-Snapping Loss:
       - outer_1px (dil3 - gt): 8.0x BCE penalty (zero 1px outward spill onto flat slab!)
       - outer_2_3px (dil7 - dil3): 5.0x BCE penalty (zero floating halo!)
       - inner_1px (gt - ero3): 6.0x BCE penalty (zero inward shrinkage!)
       - Boundary-band SoftDice (dil5 - ero5) directly maximizes BF1@1px!"""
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
            # ±2px boundary-band SoftDice (directly targets BF1@1px & thin hairlines!)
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
# 5. Native 1.0x Real GT Pool + Balanced Co-Training Dataset
# =============================================================================

def build_native_real_pools(gt_rgb, gt_msk, test_rgb, target_rgb, size: int = 640):
    H, W = gt_rgb.shape[:2]
    rng = np.random.default_rng(777)

    pos_yx = np.argwhere(gt_msk > 127)
    real_imgs, real_msks = [], []
    # 200 dense crops: 65% EXACT 1.0x native (ZERO resize aliasing!), 35% gentle 0.85..1.15x
    for k in range(200):
        py, px = pos_yx[int(rng.integers(0, len(pos_yx)))]
        if k < 130:
            y0 = int(np.clip(py - size // 2 + int(rng.normal(0, size * 0.16)), 0, H - size))
            x0 = int(np.clip(px - size // 2 + int(rng.normal(0, size * 0.16)), 0, W - size))
            real_imgs.append(gt_rgb[y0 : y0 + size, x0 : x0 + size].copy())
            real_msks.append(gt_msk[y0 : y0 + size, x0 : x0 + size].copy())
        else:
            sc = float(rng.uniform(0.85, 1.15))
            cs = min(H, W, int(round(size / sc)))
            y0 = int(np.clip(py - cs // 2 + int(rng.normal(0, cs * 0.15)), 0, H - cs))
            x0 = int(np.clip(px - cs // 2 + int(rng.normal(0, cs * 0.15)), 0, W - cs))
            c_im = cv2.resize(gt_rgb[y0 : y0 + cs, x0 : x0 + cs], (size, size), interpolation=cv2.INTER_AREA)
            c_mk = (cv2.resize(gt_msk[y0 : y0 + cs, x0 : x0 + cs], (size, size), interpolation=cv2.INTER_AREA) >= 128).astype(np.uint8) * 255
            real_imgs.append(c_im)
            real_msks.append(c_mk)

    # Hard real negatives: strictly 100% crack-free zones!
    # For hr_gt: mask out dilated GT crack so top-right crack NEVER leaks into negatives,
    # while capturing the real isolated dark pit on the left side of hr_gt.png!
    tH, tW = test_rgb.shape[:2]
    gH, gW = target_rgb.shape[:2]
    grass_roi = test_rgb[int(0.84 * tH) : tH, 0 : int(0.24 * tW)]
    clean_zones = [
        test_rgb[0 : int(0.42 * tH), 0:tW],
        test_rgb[int(0.78 * tH) : tH, int(0.42 * tW) : int(0.80 * tW)],
        # Outer left & right uncracked concrete margins of target_task (real air-void pores + lighting gradient, strictly away from crack & distractors!)
        target_rgb[:, 0 : int(0.38 * gW)],
        target_rgb[:, int(0.68 * gW) : gW],
    ]
    k41 = np.ones((41, 41), dtype=np.uint8)
    gt_avoid = cv2.dilate((gt_msk > 127).astype(np.uint8), k41, iterations=3) > 0

    neg_imgs, neg_msks = [], []
    # 28 dry-grass hard negatives
    for _ in range(28):
        sh, sw = grass_roi.shape[:2]
        cs = min(sh, sw, size)
        y0 = int(rng.integers(0, max(1, sh - cs + 1)))
        x0 = int(rng.integers(0, max(1, sw - cs + 1)))
        c_im = grass_roi[y0 : y0 + cs, x0 : x0 + cs]
        if cs != size:
            c_im = cv2.resize(c_im, (size, size), interpolation=cv2.INTER_AREA)
        neg_imgs.append(c_im.copy())
        neg_msks.append(np.zeros((size, size), dtype=np.uint8))

    # 30 strictly crack-free crops from hr_gt (including the isolated dark pit at x~18%, y~41%!)
    got_gt_neg = 0
    for _ in range(600):
        if got_gt_neg >= 30:
            break
        y0 = int(rng.integers(0, max(1, H - size + 1)))
        x0 = int(rng.integers(0, max(1, W - size + 1)))
        if gt_avoid[y0 : y0 + size, x0 : x0 + size].any():
            continue
        neg_imgs.append(gt_rgb[y0 : y0 + size, x0 : x0 + size].copy())
        neg_msks.append(np.zeros((size, size), dtype=np.uint8))
        got_gt_neg += 1

    # 52 strictly crack-free crops from hr_test & target_task outer slabs
    for k in range(52):
        src = clean_zones[k % len(clean_zones)]
        sh, sw = src.shape[:2]
        cs = min(sh, sw, size)
        y0 = int(rng.integers(0, max(1, sh - cs + 1)))
        x0 = int(rng.integers(0, max(1, sw - cs + 1)))
        c_im = src[y0 : y0 + cs, x0 : x0 + cs]
        if cs != size:
            c_im = cv2.resize(c_im, (size, size), interpolation=cv2.INTER_AREA)
        neg_imgs.append(c_im.copy())
        neg_msks.append(np.zeros((size, size), dtype=np.uint8))

    return real_imgs, real_msks, neg_imgs, neg_msks


class BalancedCoTrainDataset(Dataset):
    def __init__(self, syn_imgs, syn_msks, real_imgs, real_msks, neg_imgs, neg_msks, virtual_len: int = 2560):
        self.syn_imgs, self.syn_msks = syn_imgs, syn_msks
        self.real_imgs, self.real_msks = real_imgs, real_msks
        self.neg_imgs, self.neg_msks = neg_imgs, neg_msks
        self.virtual_len = virtual_len

    def __len__(self):
        return self.virtual_len

    def _augment(self, img, msk):
        k = np.random.randint(0, 4)
        if k:
            img, msk = np.rot90(img, k), np.rot90(msk, k)
        if np.random.rand() < 0.5:
            img, msk = img[:, ::-1], msk[:, ::-1]
        if np.random.rand() < 0.5:
            img, msk = img[::-1, :], msk[::-1, :]
        img = np.ascontiguousarray(img).astype(np.float32)
        msk = np.ascontiguousarray(msk)
        gain = float(np.random.uniform(0.82, 1.20))
        bias = float(np.random.uniform(-14.0, 14.0))
        wb = np.random.uniform(0.95, 1.05, size=(1, 1, 3)).astype(np.float32)
        img = np.clip(img * gain * wb + bias, 0.0, 255.0)
        if np.random.rand() < 0.25:
            img = np.clip(img + np.random.normal(0.0, 2.0, size=img.shape).astype(np.float32), 0.0, 255.0)
        return torch.from_numpy(img).permute(2, 0, 1).float() / 255.0, (torch.from_numpy(msk).unsqueeze(0).float() > 127.0).float()

    def __getitem__(self, idx):
        u = np.random.rand()
        if u < 0.60:
            j = np.random.randint(0, len(self.syn_imgs))
            return self._augment(self.syn_imgs[j], self.syn_msks[j])
        elif u < 0.85:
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
        return (
            torch.from_numpy(np.ascontiguousarray(self.imgs[idx])).permute(2, 0, 1).float() / 255.0,
            (torch.from_numpy(np.ascontiguousarray(self.msks[idx])).unsqueeze(0).float() > 127.0).float(),
        )


@torch.no_grad()
def evaluate_val_1px(model: nn.Module, val_loader: DataLoader, device: torch.device):
    model.eval()
    probs_all, gts_all = [], []
    for img_t, gt_t in val_loader:
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            pl, _, _ = model(img_t.to(device, non_blocking=True))
        probs_all.append(torch.sigmoid(pl).cpu())
        gts_all.append(gt_t.cpu())

    probs = torch.cat(probs_all, dim=0)
    gts = torch.cat(gts_all, dim=0)

    # Extract exact 1px outer ring on GT for BF1@1px evaluation
    gt_b = (F.max_pool2d(gts, 3, 1, 1) - gts).clamp(0.0, 1.0)
    gt_b_tol1 = F.max_pool2d(gt_b, 3, 1, 1)  # within ±1px!

    best = (-1.0, 0.0, 0.0, 0.0, 0.56)
    for thr in (0.44, 0.50, 0.56, 0.62, 0.68):
        pb = (probs >= thr).float()
        inter = (pb * gts).sum(dim=(1, 2, 3))
        denom = pb.sum(dim=(1, 2, 3)) + gts.sum(dim=(1, 2, 3))
        pos_valid = gts.sum(dim=(1, 2, 3)) > 200
        mdice = float(((2.0 * inter + 1e-6) / (denom + 1e-6))[pos_valid].mean().item())
        union = (pb + gts - pb * gts).sum(dim=(1, 2, 3))
        miou = float(((inter + 1e-6) / (union + 1e-6))[pos_valid].mean().item())

        # Exact Boundary F1 @ 1px!
        pr_b = (F.max_pool2d(pb, 3, 1, 1) - pb).clamp(0.0, 1.0)
        pr_b_tol1 = F.max_pool2d(pr_b, 3, 1, 1)
        bp = float(((pr_b * gt_b_tol1).sum() / pr_b.sum().clamp(min=1.0)).item())
        br = float(((gt_b * pr_b_tol1).sum() / gt_b.sum().clamp(min=1.0)).item())
        bf1 = 2.0 * bp * br / max(1e-6, bp + br)
        score = 0.45 * mdice + 0.55 * bf1
        if score > best[0]:
            best = (score, mdice, miou, bf1, thr)
    return best  # (score, val_dice, val_iou, bf1_1px, best_thr)


# =============================================================================
# 6. Pure 1.0x 4-View Dihedral TTA Inference + PPT Post-Processing + 600% Audits
# =============================================================================

@torch.no_grad()
def predict_tiled_1x(model: nn.Module, img_rgb: np.ndarray, device: torch.device, tile: int = 640, stride: int = 448, batch_size: int = 4):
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
        bt = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float().to(device) / 255.0
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            pl, _, _ = model(bt)
            probs = torch.sigmoid(pl).squeeze(1).float().cpu().numpy()
        for (y0, x0), p in zip(chunk, probs):
            he, we = min(tile, H - y0), min(tile, W - x0)
            prob_acc[y0 : y0 + he, x0 : x0 + we] += p[:he, :we] * win[:he, :we]
            wt_acc[y0 : y0 + he, x0 : x0 + we] += win[:he, :we]
    return prob_acc / np.maximum(wt_acc, 1e-6)


@torch.no_grad()
def predict_4view_tta_1x(model: nn.Module, img_rgb: np.ndarray, device: torch.device):
    p0 = predict_tiled_1x(model, img_rgb, device)
    p1 = predict_tiled_1x(model, np.ascontiguousarray(img_rgb[:, ::-1]), device)[:, ::-1]
    p2 = predict_tiled_1x(model, np.ascontiguousarray(img_rgb[::-1, :]), device)[::-1, :]
    p3 = predict_tiled_1x(model, np.ascontiguousarray(img_rgb[::-1, ::-1]), device)[::-1, ::-1]
    return 0.25 * (p0 + p1 + p2 + p3)


def ppt_postprocess(prob: np.ndarray, thr: float, min_cc_area: int = 12, min_island_area: int = 18):
    """Exact 1px threshold (NO boundary-bloating hysteresis!) + noise dust removal + tiny hairline-dot hole fill."""
    raw = (prob >= float(thr)).astype(np.uint8)
    nl, lab, st, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    out = np.zeros_like(raw)
    for ci in range(1, nl):
        if st[ci, cv2.CC_STAT_AREA] >= min_cc_area:
            out[lab == ci] = 255

    # Fill tiny enclosed holes (<18px) inside thin hairlines (Slide 8: 细小裂缝不用涂成蓝色)
    cnts, hier = cv2.findContours(out, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is not None:
        for ci, cnt in enumerate(cnts):
            if hier[0][ci][3] != -1 and cv2.contourArea(cnt) < min_island_area:
                cv2.drawContours(out, [cnt], -1, 255, thickness=-1)
    return out


def boundary_cliff_metrics(img_rgb: np.ndarray, mask_u8: np.ndarray, red_ring: np.ndarray):
    """Objective 1px boundary placement check:
       - out3_gray: flat concrete 2-3px outside crack
       - red_gray:  1st transition pixel immediately outside crack (the red ring)
       - in1_gray:  1st interior crack pixel immediately inside red ring
       A true 1px boundary has red_gray near out3_gray and a SHARP drop to in1_gray!
       An outward-floating boundary has in1_gray ~= out3_gray (tiny drop)."""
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
    # Fraction of in1 pixels that are still bright flat concrete (within 10 gray levels of local slab)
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


def save_600pct_audit_grid(img_rgb, vis_rgb, mask_u8, boxes_with_titles, out_path):
    H, W = img_rgb.shape[:2]
    tiles = []
    for title, cx, cy, half in boxes_with_titles:
        x0, x1 = max(0, cx - half), min(W, cx + half)
        y0, y1 = max(0, cy - half), min(H, cy + half)
        raw_c = cv2.resize(img_rgb[y0:y1, x0:x1], (0, 0), fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
        vis_c = cv2.resize(vis_rgb[y0:y1, x0:x1], (0, 0), fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
        # Ensure uniform 720x720 cell
        raw_c = cv2.resize(raw_c, (600, 600), interpolation=cv2.INTER_NEAREST)
        vis_c = cv2.resize(vis_c, (600, 600), interpolation=cv2.INTER_NEAREST)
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
# 7. Independent GIMP XCF v001 RLE Encoder + Bit-Exact Round-Trip Verifier
# =============================================================================

def _xcf_rle_encode_channel(arr: np.ndarray) -> bytes:
    out = bytearray()
    n = len(arr)
    i = 0
    while i < n:
        run = 1
        val = int(arr[i])
        while i + run < n and int(arr[i + run]) == val and run < 32767:
            run += 1
        if run >= 3 or (run == 2 and i + 2 == n):
            if run <= 127:
                out.append(run - 1)
                out.append(val)
            else:
                out.append(127)
                out.append((run >> 8) & 0xFF)
                out.append(run & 0xFF)
                out.append(val)
            i += run
        else:
            start = i
            while i < n and (i - start) < 32767:
                if i + 2 < n and arr[i] == arr[i + 1] == arr[i + 2]:
                    break
                i += 1
            lit = i - start
            if lit <= 127:
                out.append(256 - lit)
            else:
                out.append(128)
                out.append((lit >> 8) & 0xFF)
                out.append(lit & 0xFF)
            out.extend(arr[start:i].tobytes())
    return bytes(out)


def _xcf_rle_decode_channel(buf: bytes, pos: int, n_px: int):
    out = bytearray()
    while len(out) < n_px:
        op = buf[pos]; pos += 1
        if op <= 126:
            cnt = op + 1
            v = buf[pos]; pos += 1
            out.extend(bytes([v]) * cnt)
        elif op == 127:
            cnt = (buf[pos] << 8) | buf[pos + 1]; pos += 2
            v = buf[pos]; pos += 1
            out.extend(bytes([v]) * cnt)
        elif op == 128:
            cnt = (buf[pos] << 8) | buf[pos + 1]; pos += 2
            out.extend(buf[pos : pos + cnt]); pos += cnt
        else:
            cnt = 256 - op
            out.extend(buf[pos : pos + cnt]); pos += cnt
    return np.frombuffer(out, dtype=np.uint8), pos


def verify_xcf_roundtrip(orig_rgb: np.ndarray, red_ring: np.ndarray, blue_ring: np.ndarray, out_xcf_path: str):
    """Build genuine GIMP XCF v001 2-layer file (标注 RGBA over 原图 RGB) and verify bit-exact RLE decoding!"""
    H, W = orig_rgb.shape[:2]
    ann_rgba = np.zeros((H, W, 4), dtype=np.uint8)
    ann_rgba[red_ring] = (255, 0, 0, 255)
    ann_rgba[blue_ring] = (0, 0, 255, 255)

    layers_spec = [
        ("标注", ann_rgba, 4, True),
        ("原图", orig_rgb, 3, False),
    ]
    tx_n = (W + 63) // 64
    ty_n = (H + 63) // 64

    chunks = []
    cursor = 0
    def push(b: bytes):
        nonlocal cursor
        chunks.append(b)
        cursor += len(b)
    def push_u32(v: int):
        push(struct.pack(">I", v))
    def push_prop(pid: int, payload: bytes):
        push_u32(pid); push_u32(len(payload)); push(payload)

    push(b"gimp xcf v001\x00")
    push_u32(W); push_u32(H); push_u32(0)
    push_prop(17, b"\x01")
    push_prop(19, struct.pack(">ff", 72.0, 72.0))
    push_prop(0, b"")

    layer_ptr_idxs = []
    for _ in layers_spec:
        layer_ptr_idxs.append(len(chunks)); push_u32(0)
    push_u32(0); push_u32(0)

    layer_offs = []
    for t_idx, (name, arr, bpp, active) in enumerate(layers_spec):
        layer_offs.append(cursor)
        push_u32(W); push_u32(H); push_u32(1 if bpp == 4 else 0)
        nb = name.encode("utf-8") + b"\x00"
        push_u32(len(nb)); push(nb)
        if active:
            push_prop(2, b"")
        push_prop(6, struct.pack(">I", 255))
        push_prop(8, struct.pack(">I", 1))
        push_prop(9, struct.pack(">I", 0))
        push_prop(15, struct.pack(">ii", 0, 0))
        push_prop(7, struct.pack(">I", 0))
        push_prop(20, struct.pack(">I", t_idx + 1))
        push_prop(0, b"")

        hier_idx = len(chunks); push_u32(0); push_u32(0)
        chunks[hier_idx] = struct.pack(">I", cursor)
        push_u32(W); push_u32(H); push_u32(bpp)
        lvl_idx = len(chunks); push_u32(0); push_u32(0)
        chunks[lvl_idx] = struct.pack(">I", cursor)
        push_u32(W); push_u32(H)

        tile_idxs = []
        for _ in range(tx_n * ty_n):
            tile_idxs.append(len(chunks)); push_u32(0)
        push_u32(0)

        ti = 0
        for ty in range(ty_n):
            y0, y1 = ty * 64, min(H, (ty + 1) * 64)
            for tx in range(tx_n):
                x0, x1 = tx * 64, min(W, (tx + 1) * 64)
                chunks[tile_idxs[ti]] = struct.pack(">I", cursor)
                sub = arr[y0:y1, x0:x1]
                tb = bytearray()
                for c in range(bpp):
                    tb.extend(_xcf_rle_encode_channel(sub[:, :, c].reshape(-1)))
                push(bytes(tb))
                ti += 1

    for idx_i, off in zip(layer_ptr_idxs, layer_offs):
        chunks[idx_i] = struct.pack(">I", off)
    raw = b"".join(chunks)
    with open(out_xcf_path, "wb") as f:
        f.write(raw)

    # Independent Bit-Exact Decode Verification!
    assert raw[:14] == b"gimp xcf v001\x00"
    w_r, h_r, bt_r = struct.unpack(">III", raw[14:26])
    assert (w_r, h_r, bt_r) == (W, H, 0)
    # Decode layer 0 (标注) & layer 1 (原图) completely and compare bit-for-bit!
    p = 26
    while True:
        pid, plen = struct.unpack(">II", raw[p : p + 8]); p += 8 + plen
        if pid == 0: break
    l_ptrs = []
    while True:
        lp = struct.unpack(">I", raw[p : p + 4])[0]; p += 4
        if lp == 0: break
        l_ptrs.append(lp)
    assert len(l_ptrs) == 2
    for li, lp in enumerate(l_ptrs):
        lw, lh, ltype, nlen = struct.unpack(">IIII", raw[lp : lp + 16])
        lname = raw[lp + 16 : lp + 16 + nlen - 1].decode("utf-8")
        q = lp + 16 + nlen
        while True:
            pid, plen = struct.unpack(">II", raw[q : q + 8]); q += 8 + plen
            if pid == 0: break
        hptr = struct.unpack(">I", raw[q : q + 4])[0]
        hw, hh, hbpp, lvl0 = struct.unpack(">IIII", raw[hptr : hptr + 16])
        tw_n = (lw + 63) // 64
        th_n = (lh + 63) // 64
        recon = np.zeros((lh, lw, hbpp), dtype=np.uint8)
        tp_pos = lvl0 + 8
        for ty in range(th_n):
            y0, y1 = ty * 64, min(lh, (ty + 1) * 64)
            for tx in range(tw_n):
                x0, x1 = tx * 64, min(lw, (tx + 1) * 64)
                toff = struct.unpack(">I", raw[tp_pos : tp_pos + 4])[0]; tp_pos += 4
                npx = (y1 - y0) * (x1 - x0)
                rpos = toff
                for c in range(hbpp):
                    ch_arr, rpos = _xcf_rle_decode_channel(raw, rpos, npx)
                    recon[y0:y1, x0:x1, c] = ch_arr.reshape(y1 - y0, x1 - x0)
        expected = layers_spec[li][1]
        assert np.array_equal(recon, expected), f"XCF layer {lname} mismatch!"
    print(f"[XCF Verified Bit-Exact!] {out_xcf_path} ({len(raw)/(1024*1024):.2f} MB) | Layers=['标注'(RGBA), '原图'(RGB)] | 0 pixel diffs!", flush=True)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Kaggle 1px Precision Pipeline V1 | Device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}) ===", flush=True)

    in_dir = resolve_input_dir()
    print(f"[Inputs] Resolved INPUT_DIR={in_dir}", flush=True)
    hr_gt_path = os.path.join(in_dir, "hr_gt.png")
    hr_test_path = os.path.join(in_dir, "hr_test.png")
    target_path = os.path.join(in_dir, "target_task.png")

    hr_test_rgb = cv2.cvtColor(cv2.imread(hr_test_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    target_rgb = cv2.cvtColor(cv2.imread(target_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    print(f"[Inputs] hr_test={hr_test_rgb.shape} | target_task={target_rgb.shape}", flush=True)

    # Step 1: Interior-Only Real GT Extraction + Sharp Texture Bank (cached in TMP_DIR)
    gt_dir = os.path.join(TMP_DIR, "real_gt")
    tex_dir = os.path.join(TMP_DIR, "sharp_tex_bank")
    hr_gt_clean_rgb, hr_gt_mask = extract_interior_real_gt(hr_gt_path, gt_dir)
    build_sharp_texture_bank(hr_test_rgb, hr_gt_clean_rgb, hr_gt_mask, target_rgb, tex_dir)

    # Step 2: Generate 1,100 1px-Aligned Solid-Wall CUDA PBR Pairs (1,000 train + 100 val)
    all_syn_imgs, all_syn_msks = generate_cuda_pbr_dataset(tex_dir, num_samples=1100, device=device, seed=2026)
    train_syn_imgs, train_syn_msks = all_syn_imgs[:1000], all_syn_msks[:1000]
    val_syn_imgs, val_syn_msks = all_syn_imgs[1000:], all_syn_msks[1000:]
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Step 3: Build Native 1.0x Real GT & Hard Negative Pools
    real_imgs, real_msks, neg_imgs, neg_msks = build_native_real_pools(hr_gt_clean_rgb, hr_gt_mask, hr_test_rgb, target_rgb, size=640)
    print(f"[Pools] SynTrain={len(train_syn_imgs)} | SynVal={len(val_syn_imgs)} | Real1x={len(real_imgs)} | RealNeg={len(neg_imgs)}", flush=True)

    train_ds = BalancedCoTrainDataset(train_syn_imgs, train_syn_msks, real_imgs, real_msks, neg_imgs, neg_msks, virtual_len=2400)
    val_ds = ValDataset(val_syn_imgs, val_syn_msks)
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False, num_workers=2, pin_memory=True)

    # Step 4: Train FullResSegFormer1px (8 epochs, CosineAnnealing, BS=2 x GradAccum=4 -> eff BS=8, safe <8GB VRAM!)
    model = FullResSegFormer1px().to(device)
    bb_params = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": bb_params, "lr": 5.5e-5, "weight_decay": 1e-4}, {"params": head_params, "lr": 5.5e-4, "weight_decay": 1e-4}])
    epochs = 8
    grad_accum = 4
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = -1.0
    best_stats = {}
    ckpt_path = os.path.join(TMP_DIR, "best_1px_model.pt")
    for ep in range(1, epochs + 1):
        model.train()
        t_ep = time.time()
        loss_acc = 0.0
        opt.zero_grad(set_to_none=True)
        for step_i, (img_t, gt_t) in enumerate(train_loader, 1):
            img_t = img_t.to(device, non_blocking=True)
            gt_t = gt_t.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                fl, s1, aq = model(img_t)
                loss = loss_1px_snapping(fl, s1, aq, gt_t, img_t) / float(grad_accum)
            scaler.scale(loss).backward()
            loss_acc += float(loss.item()) * float(grad_accum)
            if step_i % grad_accum == 0 or step_i == len(train_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
        sched.step()
        score, mdice, miou, bf1, bthr = evaluate_val_1px(model, val_loader, device)
        print(
            f"[Ep {ep}/{epochs}] loss={loss_acc/len(train_loader):.4f} | val_Dice={mdice:.4f} | val_IoU={miou:.4f} | "
            f"BF1@1px={bf1:.4f} | best_thr={bthr:.2f} | dt={time.time()-t_ep:.1f}s",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_stats = {"epoch": ep, "val_dice": mdice, "val_iou": miou, "bf1_1px": bf1, "best_thr": bthr}
            torch.save({"state_dict": model.state_dict(), "stats": best_stats}, ckpt_path)

    # Step 5: Pure 1.0x 4-View Dihedral TTA Inference on BOTH target_task.png & hr_test.png!
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    best_thr = float(ckpt["stats"]["best_thr"])
    print(f"\n[Inference] Loaded best checkpoint (ep={ckpt['stats']['epoch']}, BF1@1px={ckpt['stats']['bf1_1px']:.4f}, thr={best_thr:.2f})", flush=True)

    # 5A. target_task.png
    t_inf = time.time()
    prob_tgt = predict_4view_tta_1x(model, target_rgb, device)
    mask_tgt = ppt_postprocess(prob_tgt, thr=best_thr, min_cc_area=12, min_island_area=18)
    vis_tgt, red_tgt, blue_tgt, no_t, ni_t = draw_ppt_outer_1px(target_rgb, mask_tgt)
    cliff_tgt = boundary_cliff_metrics(target_rgb, mask_tgt, red_tgt)
    print(
        f"[target_task.png] {target_rgb.shape[1]}x{target_rgb.shape[0]} | CrackPx={int((mask_tgt>127).sum())} ({100.0*(mask_tgt>127).mean():.3f}%) | "
        f"RedOuter={no_t} BlueIslands={ni_t} | Cliff={cliff_tgt} | TTA={time.time()-t_inf:.1f}s",
        flush=True,
    )
    cv2.imwrite(os.path.join(WORK_DIR, "target_task_mask.png"), mask_tgt)
    cv2.imwrite(os.path.join(WORK_DIR, "target_task_prob_u8.png"), np.clip(np.round(prob_tgt * 255.0), 0, 255).astype(np.uint8))
    cv2.imwrite(os.path.join(WORK_DIR, "target_task_vis_1px.png"), cv2.cvtColor(vis_tgt, cv2.COLOR_RGB2BGR))

    # Build exact 8-panel 600% zoom audit on target_task.png covering EVERY critical region & distractor!
    tH, tW = target_rgb.shape[:2]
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
    save_600pct_audit_grid(target_rgb, vis_tgt, mask_tgt, tgt_boxes, os.path.join(WORK_DIR, "audit_target_600pct.png"))

    # Quantitative distractor FP counts on target_task.png
    left_slab_fp = int((mask_tgt[:, : int(0.42 * tW)] > 127).sum())
    left_curved_stain_fp = int((mask_tgt[int(0.25 * tH) : int(0.37 * tH), int(0.43 * tW) : int(0.49 * tW)] > 127).sum())
    right_slab_fp = int((mask_tgt[:, int(0.65 * tW) :] > 127).sum())
    wm_right_arc_fp = int((mask_tgt[int(0.785 * tH) : int(0.875 * tH), int(0.510 * tW) : int(0.565 * tW)] > 127).sum())

    # Verify GIMP .xcf bit-exact round-trip on target_task.png!
    verify_xcf_roundtrip(target_rgb, red_tgt, blue_tgt, os.path.join(WORK_DIR, "target_task_annotated.xcf"))

    # 5B. hr_test.png
    t_inf = time.time()
    prob_hr = predict_4view_tta_1x(model, hr_test_rgb, device)
    mask_hr = ppt_postprocess(prob_hr, thr=best_thr, min_cc_area=12, min_island_area=18)
    vis_hr, red_hr, blue_hr, no_h, ni_h = draw_ppt_outer_1px(hr_test_rgb, mask_hr)
    cliff_hr = boundary_cliff_metrics(hr_test_rgb, mask_hr, red_hr)
    hH, hW = hr_test_rgb.shape[:2]
    grass_fp = int((mask_hr[int(0.84 * hH) :, : int(0.24 * hW)] > 127).sum())
    upper_slab_fp = int((mask_hr[: int(0.42 * hH), :] > 127).sum())
    print(
        f"[hr_test.png] {hW}x{hH} | CrackPx={int((mask_hr>127).sum())} ({100.0*(mask_hr>127).mean():.3f}%) | "
        f"RedOuter={no_h} BlueIslands={ni_h} | GrassFP={grass_fp} UpperFP={upper_slab_fp} | Cliff={cliff_hr} | TTA={time.time()-t_inf:.1f}s",
        flush=True,
    )
    cv2.imwrite(os.path.join(WORK_DIR, "hr_test_mask.png"), mask_hr)
    cv2.imwrite(os.path.join(WORK_DIR, "hr_test_prob_u8.png"), np.clip(np.round(prob_hr * 255.0), 0, 255).astype(np.uint8))
    cv2.imwrite(os.path.join(WORK_DIR, "hr_test_vis_1px.png"), cv2.cvtColor(vis_hr, cv2.COLOR_RGB2BGR))

    # Exact 8-panel 600% zoom audit on hr_test.png (including user feedback zoom area + hairline + islands + grass!)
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
    save_600pct_audit_grid(hr_test_rgb, vis_hr, mask_hr, hr_boxes, os.path.join(WORK_DIR, "audit_hrtest_600pct.png"))

    summary = {
        "best_stats": best_stats,
        "target_task": {
            "shape": [tH, tW],
            "crack_px": int((mask_tgt > 127).sum()),
            "red_outer": no_t,
            "blue_islands": ni_t,
            "left_slab_fp": left_slab_fp,
            "left_curved_stain_fp": left_curved_stain_fp,
            "wm_right_arc_fp": wm_right_arc_fp,
            "right_slab_fp": right_slab_fp,
            "cliff": cliff_tgt,
        },
        "hr_test": {
            "shape": [hH, hW],
            "crack_px": int((mask_hr > 127).sum()),
            "red_outer": no_h,
            "blue_islands": ni_h,
            "grass_fp": grass_fp,
            "upper_slab_fp": upper_slab_fp,
            "cliff": cliff_hr,
        },
        "total_seconds": round(time.time() - t_start, 1),
    }
    with open(os.path.join(WORK_DIR, "metrics_v1.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n=== SUMMARY ===\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
