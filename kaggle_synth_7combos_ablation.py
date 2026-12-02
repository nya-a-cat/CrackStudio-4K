"""
Kaggle V6.9 Analytic SDF Forward-Matted Exact GT + 3D Concrete Fracture PBR
Kernel Slug: <kaggle-user>/crack-v6-realistic-fracture-preview

First-Principles Exact Synthetic GT Architecture:
  1. ZERO Heuristic Grayscale Thresholding / Region-Growing on Noisy Concrete:
     - GT mask `M_gt` is defined purely by clean analytic 3D fracture geometry:
       `M_gt = (core_crack | smooth_white_bevel | crater_spall) \\ island_protect`.
     - Eliminates 100% of grayscale percolation tumors (`media_fc451b14`) and fake 3px blue dots.
  2. Every `GT=1` Pixel Visually Contrasts with Intact Slab (ZERO Flat-Grey Pockets):
     - `white_bevel` is a smooth 1.2-2.6px un-shadowed sunlit lip (`sRGB 215-242` on 100% of pixels).
     - `core_crack` has tight steep shoulders (`throat_w >= 0.48` on non-white walls -> crisp dark).
     - `crater_spall` has 360-deg fracture step contrast (dark cliff shadow + bright white sunlit bevel).
  3. Domain-Isolated Camera MTF + Analytic Inward SDF Coverage Matting (`alpha_fg`):
     - `alpha_fg == 0.0` strictly outside `M_gt` -> ZERO white/dark PSF bleed onto `#FF0000` or `#0000FF`!
     - `alpha_fg in [0.68, 1.0]` inside `M_gt` + shared continuous Bayer shot noise -> realistic 12MP optics!
"""
import datetime
import json
import math
import os
import time

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch
import torch.nn.functional as F

WORK_DIR = "/kaggle/working"
os.makedirs(WORK_DIR, exist_ok=True)
CST = datetime.timezone(datetime.timedelta(hours=8))


def now_cst_str(offset_sec: float = 0.0) -> str:
    dt = datetime.datetime.now(CST) + datetime.timedelta(seconds=offset_sec)
    return dt.strftime("%H:%M:%S CST")


def resolve_input_dir() -> str:
    if os.path.exists("/kaggle/input/crack-1px-inputs/target_task.png"):
        return "/kaggle/input/crack-1px-inputs"
    for root, _, files in os.walk("/kaggle/input"):
        if "target_task.png" in files and "hr_gt.png" in files and "hr_test.png" in files:
            return root
    raise FileNotFoundError("Could not find crack-1px-inputs under /kaggle/input")


# =============================================================================
# 1. HKUST V7 1px Closed Ring & Photometric / Shadow Contrast Signature
# =============================================================================

def draw_v7_1px_rings(rgb: np.ndarray, mask_u8: np.ndarray):
    m = mask_u8 > 127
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
    vis = rgb.copy()
    vis[red_ring] = (255, 0, 0)
    vis[blue_ring] = (0, 0, 255)
    n_red = int(cv2.connectedComponents(red_ring.astype(np.uint8), connectivity=8)[0]) - 1
    n_blue = int(cv2.connectedComponents(blue_ring.astype(np.uint8), connectivity=8)[0]) - 1
    return vis, red_ring, blue_ring, n_red, n_blue


def compute_photometric_signature(
    rgb: np.ndarray,
    mask_u8: np.ndarray,
    crater_mask: np.ndarray = None,
    white_bevel_mask: np.ndarray = None,
    slight_peel_mask: np.ndarray = None,
) -> dict:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    m = (mask_u8 > 127).astype(np.uint8)
    k3 = np.ones((3, 3), dtype=np.uint8)
    k7 = np.ones((7, 7), dtype=np.uint8)
    k25 = np.ones((25, 25), dtype=np.uint8)

    far_bg = cv2.dilate(m, k25, iterations=1) == 0
    _, red_ring, blue_ring, _, n_blue = draw_v7_1px_rings(rgb, mask_u8)
    in1 = (m > 0) & (cv2.erode(m, k3, iterations=1) == 0)
    near_lip = (cv2.dilate(m, k3, iterations=1) > 0) & (cv2.erode(m, k7, iterations=1) == 0)
    out2_red = (cv2.dilate(red_ring.astype(np.uint8), k3, iterations=1) > 0) & (m == 0) & (~red_ring)

    bg_vals = gray[far_bg] if far_bg.any() else gray.reshape(-1)
    bg_med = float(np.median(bg_vals))
    fg_vals = gray[m > 0] if (m > 0).any() else gray.reshape(-1)
    lip_vals = gray[near_lip] if near_lip.any() else bg_vals

    lap_abs = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    fg_lap_mean = float(lap_abs[m > 0].mean()) if (m > 0).any() else 0.0
    bg_lap_mean = float(lap_abs[far_bg].mean()) if far_bg.any() else float(lap_abs.mean())

    out = {
        "slab_luma_mean": round(float(bg_vals.mean()), 2),
        "slab_luma_med": round(bg_med, 2),
        "slab_luma_std": round(float(bg_vals.std()), 2),
        "crack_luma_p10": round(float(np.percentile(fg_vals, 10)), 2),
        "crack_luma_p50": round(float(np.percentile(fg_vals, 50)), 2),
        "crack_luma_p90": round(float(np.percentile(fg_vals, 90)), 2),
        "sunlit_lip_p97": round(float(np.percentile(lip_vals, 97)), 2),
        "red1px_luma": round(float(gray[red_ring].mean()), 2) if red_ring.any() else 0.0,
        "red1px_p95": round(float(np.percentile(gray[red_ring], 95)), 2) if red_ring.any() else 0.0,
        "red1px_white_gt200_px": int((gray[red_ring] >= 200.0).sum()) if red_ring.any() else 0,
        "out2_red_white_gt200_px": int((gray[out2_red] >= 200.0).sum()) if out2_red.any() else 0,
        "blue1px_white_gt200_px": int((gray[blue_ring] >= 200.0).sum()) if blue_ring.any() else 0,
        "in1_crack_flat_grey_px": int((in1 & (~(crater_mask > 0.5) if crater_mask is not None else True) & (gray >= bg_med - 10.0) & (gray <= bg_med + 10.0)).sum()),
        "in1px_luma": round(float(gray[in1].mean()), 2) if in1.any() else 0.0,
        "cliff_drop_red_to_in1": round(float(gray[red_ring].mean() - gray[in1].mean()), 2) if (red_ring.any() and in1.any()) else 0.0,
        "slab_lap": round(bg_lap_mean, 2),
        "crater_rough_lap": round(fg_lap_mean, 2),
        "blue_islands": int(n_blue),
    }
    if crater_mask is not None and (crater_mask > 0.5).any():
        cv_vals = gray[crater_mask > 0.5]
        out["crater_shadow_p20"] = round(float(np.percentile(cv_vals, 20)), 2)
        out["crater_mid_p55"] = round(float(np.percentile(cv_vals, 55)), 2)
        out["crater_lit_p88"] = round(float(np.percentile(cv_vals, 88)), 2)
    if white_bevel_mask is not None and (white_bevel_mask > 0.5).any():
        wb_vals = gray[white_bevel_mask > 0.5]
        out["white_bevel_gt1_p50"] = round(float(np.percentile(wb_vals, 50)), 2)
        out["white_bevel_gt1_p90"] = round(float(np.percentile(wb_vals, 90)), 2)
    if slight_peel_mask is not None and (slight_peel_mask > 0.5).any():
        sp_vals = gray[slight_peel_mask > 0.5]
        out["slight_peel_gt0_mean"] = round(float(sp_vals.mean()), 2)
    return out


def extract_clean_real_gt(gt_vis_path: str):
    bgr = cv2.imread(gt_vis_path, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    r, g, b = rgb[:, :, 0].astype(np.int16), rgb[:, :, 1].astype(np.int16), rgb[:, :, 2].astype(np.int16)
    is_red = (r >= 170) & ((r - g) >= 65) & ((r - b) >= 65)
    is_blue = (b >= 155) & ((b - r) >= 55) & ((b - g) >= 28)

    k3 = np.ones((3, 3), dtype=np.uint8)
    _, lab = cv2.connectedComponents((~is_red).astype(np.uint8), connectivity=4)
    border_labs = set(np.unique(lab[0, :])) | set(np.unique(lab[-1, :])) | set(np.unique(lab[:, 0])) | set(np.unique(lab[:, -1]))
    border_labs.discard(0)
    ext = np.isin(lab, list(border_labs))
    raw_frac = float(((~ext) & (~is_red)).mean())
    if raw_frac < 0.0005 or raw_frac > 0.25:
        red_bar = cv2.morphologyEx(is_red.astype(np.uint8), cv2.MORPH_CLOSE, k3) > 0
        _, lab = cv2.connectedComponents((~red_bar).astype(np.uint8), connectivity=4)
        border_labs = set(np.unique(lab[0, :])) | set(np.unique(lab[-1, :])) | set(np.unique(lab[:, 0])) | set(np.unique(lab[:, -1]))
        border_labs.discard(0)
        ext = np.isin(lab, list(border_labs))
    gt_mask = ((~ext) & (~is_red)).astype(np.uint8) * 255

    _, lab_b = cv2.connectedComponents((~is_blue).astype(np.uint8), connectivity=4)
    not_isl = set(np.unique(lab_b[(ext | is_red) & (~is_blue)]))
    not_isl.discard(0)
    is_island = (~np.isin(lab_b, list(not_isl))) & (~is_blue)
    gt_mask[is_island | is_blue] = 0

    ink = cv2.dilate((is_red | is_blue).astype(np.uint8) * 255, k3, iterations=1)
    clean_rgb = cv2.cvtColor(cv2.inpaint(bgr, ink, 3, cv2.INPAINT_TELEA), cv2.COLOR_BGR2RGB)
    return clean_rgb, gt_mask


# =============================================================================
# 2. De-Lighted Real Concrete Skin Quilting (1280x1280 Seamless Base Slabs)
# =============================================================================

def _quilt_min_cut_vec(err: np.ndarray) -> np.ndarray:
    H, W = err.shape
    dp = err.copy()
    bt = np.zeros((H, W), dtype=np.int32)
    cols = np.arange(W, dtype=np.int32)
    for y in range(1, H):
        prev = dp[y - 1]
        left = np.empty(W, dtype=np.float32); left[0] = np.inf; left[1:] = prev[:-1]
        right = np.empty(W, dtype=np.float32); right[-1] = np.inf; right[:-1] = prev[1:]
        stacked = np.stack([left, prev, right], axis=0)
        arg = np.argmin(stacked, axis=0)
        dp[y] += stacked[arg, cols]
        bt[y] = cols + (arg - 1)
    path = np.zeros(H, dtype=np.int32)
    path[-1] = int(np.argmin(dp[-1]))
    for y in range(H - 2, -1, -1):
        path[y] = bt[y + 1, path[y + 1]]
    return path


def build_calibrated_concrete_slabs(target_rgb, hr_gt_clean, hr_gt_mask, hr_test_rgb, n_slabs=6, out_res=1280):
    rng = np.random.default_rng(20261126)
    ts = 384
    ov = 64
    tiles = []

    tH, tW = target_rgb.shape[:2]
    tgt_clean = np.concatenate([target_rgb[:, :int(0.36 * tW)], target_rgb[:, int(0.70 * tW):]], axis=1)
    ref_mean = np.array([float(np.median(tgt_clean[:, :, c])) for c in range(3)], dtype=np.float32)

    def harvest(img, avoid_mask, n_want, min_lap=18.0):
        H, W = img.shape[:2]
        got = 0
        for _ in range(n_want * 20):
            if got >= n_want:
                break
            y0 = int(rng.integers(int(0.06 * H), int(0.94 * H) - ts))
            x0 = int(rng.integers(int(0.04 * W), int(0.96 * W) - ts))
            if avoid_mask is not None and avoid_mask[y0:y0 + ts, x0:x0 + ts].any():
                continue
            crop = img[y0:y0 + ts, x0:x0 + ts].astype(np.float32)
            gray = cv2.cvtColor(crop.astype(np.uint8), cv2.COLOR_RGB2GRAY)
            if float(np.percentile(gray, 2)) < 82.0 or float(gray.mean()) < 125.0:
                continue
            hsv = cv2.cvtColor(crop.astype(np.uint8), cv2.COLOR_RGB2HSV)
            if float((hsv[:, :, 1] > 38).mean()) > 0.03:
                continue
            if float(cv2.Laplacian(gray, cv2.CV_64F).var()) < min_lap:
                continue
            low = cv2.GaussianBlur(crop, (0, 0), sigmaX=48.0)
            delit = np.clip(crop / np.maximum(low, 10.0) * ref_mean[None, None, :], 0, 255)
            tiles.append(delit)
            got += 1

    tgt_avoid = np.zeros((tH, tW), dtype=bool)
    tgt_avoid[:, int(0.34 * tW):int(0.70 * tW)] = True
    tgt_avoid[int(0.28 * tH):int(0.72 * tH), :int(0.36 * tW)] = True
    harvest(target_rgb, tgt_avoid, 28, min_lap=16.0)

    k45 = np.ones((45, 45), dtype=np.uint8)
    gt_avoid = cv2.dilate((hr_gt_mask > 127).astype(np.uint8), k45, iterations=2) > 0
    harvest(hr_gt_clean, gt_avoid, 24, min_lap=22.0)

    hH, hW = hr_test_rgb.shape[:2]
    test_avoid = np.zeros((hH, hW), dtype=bool)
    test_avoid[int(0.35 * hH):int(0.78 * hH), :] = True
    test_avoid[int(0.70 * hH):, :int(0.45 * hW)] = True
    harvest(hr_test_rgb, test_avoid, 20, min_lap=22.0)

    step = ts - ov
    n_grid = int(math.ceil((out_res - ov) / step))
    Hc = n_grid * step + ov
    idx_x = np.arange(ts)[None, :]
    idx_y = np.arange(ts)[:, None]

    slabs = []
    for _ in range(n_slabs):
        canvas = np.zeros((Hc, Hc, 3), dtype=np.float32)
        for gy in range(n_grid):
            for gx in range(n_grid):
                p = tiles[int(rng.integers(0, len(tiles)))].copy()
                k = int(rng.integers(0, 4))
                if k:
                    p = np.rot90(p, k)
                if rng.random() < 0.5:
                    p = p[:, ::-1]
                y0, x0 = gy * step, gx * step
                wmask = np.ones((ts, ts), dtype=np.float32)
                if gx > 0:
                    err = np.sum((canvas[y0:y0 + ts, x0:x0 + ov] - p[:, :ov]) ** 2, axis=2)
                    path = _quilt_min_cut_vec(err)[:, None]
                    wmask = np.where(idx_x < path - 2, 0.0, np.where(idx_x <= path + 2, (idx_x - (path - 2)) / 5.0, wmask))
                if gy > 0:
                    err = np.sum((canvas[y0:y0 + ov, x0:x0 + ts] - p[:ov, :]) ** 2, axis=2).T
                    path = _quilt_min_cut_vec(err)[None, :]
                    wy = np.where(idx_y < path - 2, 0.0, np.where(idx_y <= path + 2, (idx_y - (path - 2)) / 5.0, 1.0))
                    wmask = np.minimum(wmask, wy)
                m3 = wmask[:, :, None]
                canvas[y0:y0 + ts, x0:x0 + ts] = canvas[y0:y0 + ts, x0:x0 + ts] * (1.0 - m3) + p * m3
        slabs.append(np.clip(canvas[:out_res, :out_res], 0, 255).astype(np.uint8))
    return slabs, ref_mean


# =============================================================================
# 3. Meso-Scale Concrete Field + Geodesic Crack & Conchoidal Spall Engine
# =============================================================================

def _fbm2d(H: int, W: int, scales=(48.0, 20.0, 8.0, 3.0), weights=(0.45, 0.28, 0.17, 0.10), rng=None) -> np.ndarray:
    acc = np.zeros((H, W), dtype=np.float32)
    for sig, w in zip(scales, weights):
        n = rng.standard_normal((H, W)).astype(np.float32)
        b = gaussian_filter(n, sigma=sig)
        acc += w * (b / (float(b.std()) + 1e-6))
    return (acc / (float(acc.std()) + 1e-6)).astype(np.float32)


def _granular_rock_relief(H: int, W: int, rng: np.random.Generator) -> np.ndarray:
    """Multi-scale crushed concrete mortar + sand grain fracture topography (no smooth plastic, no worm lines)."""
    acc = np.zeros((H, W), dtype=np.float32)
    for sig, w in [(12.0, 0.36), (4.8, 0.34), (1.9, 0.20), (0.85, 0.10)]:
        n = gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), sigma=sig)
        n /= (float(n.std()) + 1e-6)
        acc += w * n
    return (acc / (float(acc.std()) + 1e-6)).astype(np.float32)


def generate_meso_concrete_field(G: int, rng: np.random.Generator):
    yy, xx = np.mgrid[0:G, 0:G].astype(np.float32)
    mortar_noise = _fbm2d(G, G, scales=(22.0, 8.5, 3.2), weights=(0.48, 0.34, 0.18), rng=rng)
    toughness = np.clip(1.00 + 0.26 * mortar_noise, 0.48, 1.72).astype(np.float32)

    agg_id = np.zeros((G, G), dtype=np.int32)
    agg_dom = np.zeros((G, G), dtype=np.float32)  # normalized [0..1] radial dome inside each coarse aggregate
    agg_list = []
    placed = 0
    for _ in range(165 * 10):
        if placed >= 165:
            break
        r_base = float(6.5 + 19.5 * (float(rng.random()) ** 1.60))
        cx, cy = float(rng.uniform(0.03 * G, 0.97 * G)), float(rng.uniform(0.03 * G, 0.97 * G))
        if any(math.hypot(cx - ag["cx"], cy - ag["cy"]) < (r_base + ag["r"]) * 0.76 for ag in agg_list):
            continue
        x0, x1 = max(0, int(cx - r_base * 1.5)), min(G, int(cx + r_base * 1.5) + 1)
        y0, y1 = max(0, int(cy - r_base * 1.5)), min(G, int(cy + r_base * 1.5) + 1)
        dx, dy = xx[y0:y1, x0:x1] - cx, yy[y0:y1, x0:x1] - cy
        ang0, asp = float(rng.uniform(0, 2 * math.pi)), float(rng.uniform(0.62, 1.38))
        xr = (dx * math.cos(ang0) + dy * math.sin(ang0)) / asp
        yr = -dx * math.sin(ang0) + dy * math.cos(ang0)
        th, rad = np.arctan2(yr, xr), np.hypot(xr, yr)

        poly_r = np.full_like(rad, r_base * 1.25)
        for fa in np.sort(rng.uniform(0, 2 * math.pi, size=int(rng.integers(5, 9)))):
            poly_r = np.minimum(poly_r, r_base * float(rng.uniform(0.84, 1.12)) / np.maximum(np.cos(th - fa), 0.35))
        poly_r *= (1.0 + 0.08 * np.cos(3.0 * th + float(rng.uniform(0, 6.28))) + 0.05 * np.sin(5.0 * th + float(rng.uniform(0, 6.28))))

        inside = (rad <= poly_r) & (agg_id[y0:y1, x0:x1] == 0)
        if int(inside.sum()) < 22:
            continue
        itz_shell = (rad > poly_r) & (rad <= poly_r + 2.3) & (agg_id[y0:y1, x0:x1] == 0)
        placed += 1
        agg_id[y0:y1, x0:x1][inside] = placed
        dome_profile = np.clip(1.0 - (rad / np.maximum(poly_r, 1.0)) ** 1.65, 0.0, 1.0)
        agg_dom[y0:y1, x0:x1][inside] = dome_profile[inside]
        toughness[y0:y1, x0:x1][inside] = float(rng.uniform(4.6, 7.4))
        toughness[y0:y1, x0:x1][itz_shell] = np.minimum(toughness[y0:y1, x0:x1][itz_shell], float(rng.uniform(0.30, 0.45)))
        agg_list.append({"id": placed, "cx": cx, "cy": cy, "r": r_base})
    return toughness, agg_id, agg_dom


def build_16conn_graph(cost_grid: np.ndarray, dir_vec=None, aniso_pen: float = 0.22) -> csr_matrix:
    """16-connected graph (8 octants + 8 knight moves) with midpoint cost sampling to prevent axis-aligned flat edges."""
    G = cost_grid.shape[0]
    idx = np.arange(G * G, dtype=np.int32).reshape(G, G)
    rows, cols, weights = [], [], []
    r2 = math.sqrt(2.0)
    r5 = math.sqrt(5.0)
    dirs = [
        (0, 1, 1.0), (1, 0, 1.0), (0, -1, 1.0), (-1, 0, 1.0),
        (1, 1, r2), (1, -1, r2), (-1, 1, r2), (-1, -1, r2),
        (1, 2, r5), (2, 1, r5), (-1, 2, r5), (-2, 1, r5),
        (1, -2, r5), (2, -1, r5), (-1, -2, r5), (-2, -1, r5),
    ]
    tx, ty = (dir_vec[0], dir_vec[1]) if dir_vec is not None else (0.0, 1.0)
    for dy, dx, dlen in dirs:
        sy0, sy1 = max(0, -dy), min(G, G - dy)
        sx0, sx1 = max(0, -dx), min(G, G - dx)
        u = idx[sy0:sy1, sx0:sx1].ravel()
        v = idx[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx].ravel()
        if abs(dx) == 2 or abs(dy) == 2:
            mx, my = int(round(dx / 2.0)), int(round(dy / 2.0))
            c_mid = (
                0.25 * cost_grid[sy0:sy1, sx0:sx1]
                + 0.50 * cost_grid[sy0 + my:sy1 + my, sx0 + mx:sx1 + mx]
                + 0.25 * cost_grid[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx]
            ).ravel()
        else:
            c_mid = (0.5 * (cost_grid[sy0:sy1, sx0:sx1] + cost_grid[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx])).ravel()
        align = abs((dx * tx + dy * ty) / dlen)
        w = (c_mid * dlen * (1.0 + aniso_pen * (1.0 - align) ** 2)).astype(np.float32)
        rows.append(u); cols.append(v); weights.append(w)
    return csr_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=(G * G, G * G))


def solve_shortest_crack_path(cost_grid: np.ndarray, p_start, p_end, aniso_pen: float = 0.24, seed_jitter: int = 0) -> np.ndarray:
    G = cost_grid.shape[0]
    if seed_jitter != 0:
        jrng = np.random.default_rng(abs(int(seed_jitter)) + 17)
        j1 = gaussian_filter(jrng.standard_normal((G, G)).astype(np.float32), sigma=2.2)
        j2 = gaussian_filter(jrng.standard_normal((G, G)).astype(np.float32), sigma=10.5)
        j_comb = 0.45 * (j1 / (float(j1.std()) + 1e-6)) + 0.55 * (j2 / (float(j2.std()) + 1e-6))
        eff_cost = (cost_grid * np.clip(1.0 + 0.42 * j_comb, 0.45, 1.85)).astype(np.float32)
    else:
        eff_cost = cost_grid
    dx, dy = float(p_end[0] - p_start[0]), float(p_end[1] - p_start[1])
    dl = math.hypot(dx, dy) + 1e-6
    graph = build_16conn_graph(eff_cost, dir_vec=(dx / dl, dy / dl), aniso_pen=aniso_pen)
    sx, sy = int(np.clip(round(p_start[0]), 0, G - 1)), int(np.clip(round(p_start[1]), 0, G - 1))
    ex, ey = int(np.clip(round(p_end[0]), 0, G - 1)), int(np.clip(round(p_end[1]), 0, G - 1))
    src, dst = sy * G + sx, ey * G + ex
    _, predecessors = dijkstra(graph, directed=True, indices=src, return_predecessors=True, limit=np.inf)
    path = []
    cur = dst
    while cur != src and cur >= 0:
        cy, cx = divmod(int(cur), G)
        path.append([float(cx), float(cy)])
        cur = int(predecessors[cur])
    path.append([float(sx), float(sy)])
    pts = np.array(path[::-1], dtype=np.float32)
    if len(pts) > 9:
        if seed_jitter != 0:
            # Add gentle multi-scale natural fracture micro-kinking (pinned cleanly at endpoints) to erase any residual grid runs!
            krng = np.random.default_rng(abs(int(seed_jitter)) + 701)
            u_end = np.clip(np.sin(math.pi * np.linspace(0.0, 1.0, len(pts), dtype=np.float64)), 0.0, 1.0).astype(np.float32) ** 0.7
            wiggle = (
                1.35 * gaussian_filter(krng.standard_normal(len(pts)).astype(np.float32), sigma=5.5)
                + 0.70 * gaussian_filter(krng.standard_normal(len(pts)).astype(np.float32), sigma=2.0)
            ) * u_end
            tg = np.gradient(pts, axis=0)
            tl = np.hypot(tg[:, 0], tg[:, 1]) + 1e-6
            pts[:, 0] += (-tg[:, 1] / tl) * wiggle
            pts[:, 1] += (tg[:, 0] / tl) * wiggle
            pts[:, 0] = np.clip(pts[:, 0], 0.0, float(G - 1))
            pts[:, 1] = np.clip(pts[:, 1], 0.0, float(G - 1))
        pts[1:-1, 0] = gaussian_filter(pts[:, 0], sigma=0.85)[1:-1]
        pts[1:-1, 1] = gaussian_filter(pts[:, 1], sigma=0.85)[1:-1]
    return pts


def solve_conchoidal_peel_arc(toughness: np.ndarray, main_pts_g: np.ndarray, ia: int, ib: int, reach_g: float, side_sign: float, seed_base: int = 101) -> np.ndarray:
    """
    Solves a genuine 3-stage geodesic conchoidal peel-off path (`pa -> wp1 -> wp2 -> pb`)
    anchored via outward waypoints pushed clear of `seg`, guaranteeing a broad crescent/scallop
    breakout that curves organically around coarse aggregates and NEVER collapses or forms straight chords!
    """
    G = toughness.shape[0]
    seg = main_pts_g[ia:ib + 1]
    pa, pb = seg[0], seg[-1]
    dv = pb - pa
    chord = float(np.hypot(dv[0], dv[1])) + 1e-6
    nx_c, ny_c = (-dv[1] / chord) * side_sign, (dv[0] / chord) * side_sign

    # Repel main crack interior strongly so all 3 geodesic sub-arcs stay cleanly out in the slab
    cost_repel = toughness.copy()
    for k in range(max(0, ia + 4), min(len(main_pts_g), ib - 3)):
        px_i, py_i = int(round(main_pts_g[k, 0])), int(round(main_pts_g[k, 1]))
        cost_repel[max(0, py_i - 6):min(G, py_i + 7), max(0, px_i - 6):min(G, px_i + 7)] += 18.0

    def _pick_waypoint(u_frac: float, r_mult: float, s_off: int) -> np.ndarray:
        idx_m = int(np.clip(round(u_frac * (len(seg) - 1)), 1, len(seg) - 2))
        pm = seg[idx_m]
        # Blend local segment normal with overall chord normal for stability across sharp aggregate detours
        k0, k1 = max(0, idx_m - 8), min(len(seg) - 1, idx_m + 8)
        lt = seg[k1] - seg[k0]
        ll = float(np.hypot(lt[0], lt[1])) + 1e-6
        nx_l, ny_l = (-lt[1] / ll) * side_sign, (lt[0] / ll) * side_sign
        nx_m, ny_m = 0.55 * nx_c + 0.45 * nx_l, 0.55 * ny_c + 0.45 * ny_l
        nm = math.hypot(nx_m, ny_m) + 1e-6
        nx_m, ny_m = nx_m / nm, ny_m / nm

        # Push outward until waypoint is guaranteed >= 0.78 * r_mult * |reach_g| away from ALL points of `seg`
        want_d = abs(reach_g) * r_mult
        wp = pm + np.array([nx_m * want_d, ny_m * want_d], dtype=np.float32)
        for _ in range(8):
            d_min = float(np.min(np.hypot(seg[:, 0] - wp[0], seg[:, 1] - wp[1])))
            if d_min >= 0.78 * want_d:
                break
            wp = wp + np.array([nx_c * (0.30 * want_d), ny_c * (0.30 * want_d)], dtype=np.float32)
        wp[0] = float(np.clip(wp[0], 10.0, G - 11.0))
        wp[1] = float(np.clip(wp[1], 10.0, G - 11.0))
        # Snap waypoint off any ultra-hard stone core onto its nearest weak ITZ boundary
        wx, wy = int(round(wp[0])), int(round(wp[1]))
        patch = toughness[max(0, wy - 7):min(G, wy + 8), max(0, wx - 7):min(G, wx + 8)]
        iy, ix = np.unravel_index(int(np.argmin(patch)), patch.shape)
        return np.array([float(max(0, wx - 7) + ix), float(max(0, wy - 7) + iy)], dtype=np.float32)

    wp1 = _pick_waypoint(0.33, 0.86, 1)
    wp2 = _pick_waypoint(0.68, 0.96, 2)
    c1 = solve_shortest_crack_path(cost_repel, pa, wp1, aniso_pen=0.24, seed_jitter=seed_base + 11)
    c2 = solve_shortest_crack_path(cost_repel, wp1, wp2, aniso_pen=0.24, seed_jitter=seed_base + 23)
    c3 = solve_shortest_crack_path(cost_repel, wp2, pb, aniso_pen=0.24, seed_jitter=seed_base + 37)
    return np.vstack([c1[:-1], c2[:-1], c3])


def rasterize_variable_crack_sdf(N: int, pts_1024: np.ndarray, half_w: np.ndarray, micro_rough: np.ndarray, rough_amp: float = 0.65) -> np.ndarray:
    sdf = np.full((N, N), -1e4, dtype=np.float32)
    diffs = np.diff(pts_1024, axis=0)
    seg_l = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_l)])
    tot = float(cum[-1])
    if tot < 1.0:
        return sdf
    n_res = max(4, int(round(tot / 2.5)) + 1)
    u = np.linspace(0.0, tot, n_res, dtype=np.float32)
    px = np.interp(u, cum, pts_1024[:, 0])
    py = np.interp(u, cum, pts_1024[:, 1])
    hw = np.interp(u, np.linspace(0.0, tot, len(half_w)), half_w)

    for i in range(n_res - 1):
        ax, ay, bx, by = float(px[i]), float(py[i]), float(px[i + 1]), float(py[i + 1])
        r0, r1 = float(hw[i]), float(hw[i + 1])
        rmax = max(r0, r1) + rough_amp * 2.5 + 3.0
        x0, x1 = max(0, int(min(ax, bx) - rmax)), min(N, int(max(ax, bx) + rmax) + 2)
        y0, y1 = max(0, int(min(ay, by) - rmax)), min(N, int(max(ay, by) + rmax) + 2)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy + 1e-8
        t = np.clip(((xx - ax) * dx + (yy - ay) * dy) / l2, 0.0, 1.0)
        dist = np.hypot(xx - (ax + t * dx), yy - (ay + t * dy))
        rad = r0 * (1.0 - t) + r1 * t + rough_amp * micro_rough[y0:y1, x0:x1]
        sdf[y0:y1, x0:x1] = np.maximum(sdf[y0:y1, x0:x1], rad - dist)
    return sdf


def carve_3d_wedge_spall_crater(
    N: int,
    poly_pts_float: np.ndarray,
    crack_base_mask: np.ndarray,
    agg_id_1024: np.ndarray,
    agg_dom_1024: np.ndarray,
    sun_azim_deg: float,
    max_depth_mm: float,
    crunch_3d: np.ndarray,
    rng: np.random.Generator,
):
    """
    Sculpts a genuinely sunken, stepped 3D concrete breakout cavity:
      1. Sheer 3.2px brittle fracture snap cliff around 100% of the outer rim (-1.65mm to -3.4mm drop)
         -> crisp dark shadow cliff on windward edges + crisp sunlit bevel on sun-facing edges!
      2. Sunken gently-inclined conchoidal floor (-3.4mm near crack -> -1.65mm at shallow neck)
         with 2-3 domain-warped craggy rock step terraces (NO flat mathematical CAD origami planes!).
      3. Meso-scale coarse aggregate pullout sockets (-0.48mm concave pits) and protruding cleaved
         stone bosses (+0.52mm) directly driven by `agg_id_1024`.
      4. Dusty whitish-gray crushed mortar rib along shallow fracture ridge + tight basal undercut seam.
    """
    poly_pts = np.asarray(poly_pts_float, dtype=np.float32).round().astype(np.int32)
    crater_u8 = np.zeros((N, N), dtype=np.uint8)
    cv2.fillPoly(crater_u8, [poly_pts], 255)
    crater_m = crater_u8 > 0
    if int(crater_m.sum()) < 220:
        z0 = np.zeros((N, N), np.float32)
        return crater_m, z0, z0.copy(), z0.copy(), z0.copy()

    ys, xs = np.where(crater_m)
    x0, x1 = max(0, int(xs.min()) - 8), min(N, int(xs.max()) + 9)
    y0, y1 = max(0, int(ys.min()) - 8), min(N, int(ys.max()) + 9)
    sub_m = crater_m[y0:y1, x0:x1]
    sub_crack = crack_base_mask[y0:y1, x0:x1]
    sub_agg_id = agg_id_1024[y0:y1, x0:x1]
    sub_agg_dom = agg_dom_1024[y0:y1, x0:x1]
    sub_crunch = crunch_3d[y0:y1, x0:x1]
    sh_h, sh_w = sub_m.shape

    # Distance from non-crack intact exterior (`d_outer_snap`) -> crisp 3.2px snap cliff on all outer rims,
    # while meeting structural cracks (`sub_crack`) seamlessly with zero ridge bump!
    non_crack_ext = (~sub_m) & (~sub_crack)
    if non_crack_ext.any():
        d_perim = distance_transform_edt(~non_crack_ext).astype(np.float32)
    else:
        d_perim = distance_transform_edt(sub_m).astype(np.float32)

    # Distance from the structural crack base (`d_crack`) -> controls gentle conchoidal wedge inclination
    if sub_crack.any():
        d_crack = distance_transform_edt(~sub_crack).astype(np.float32)
    else:
        d_crack = d_perim.copy()

    # Scale physical detachment depth proportionally to actual crater width (`eff_span_px`) so EVERY crater
    # naturally places ~38-44% of its floor in cast cliff shadow and ~56-62% in sculpted grazing sunlight!
    in_edt = distance_transform_edt(sub_m).astype(np.float32)
    eff_half_w = max(18.0, float(np.percentile(in_edt[sub_m], 96)))
    eff_width_px = 2.0 * eff_half_w
    depth_mm = float(np.clip(0.0205 * eff_width_px * (max_depth_mm / 3.30), 1.55, 3.15))

    max_dc = max(32.0, float(np.percentile(d_crack[sub_m], 95)))
    u_away = np.clip(d_crack / max_dc, 0.0, 1.0)

    # 1. Sunken Conchoidal Base Depth:
    #    Deep (-depth_mm) near the structural crack, rising smoothly to (-0.42 * depth_mm) at the shallow neck
    z_base_bowl = -depth_mm * (1.0 - 0.58 * (u_away ** 0.85))

    # 2. 2-3 Organic Domain-Warped Stepped Rock Cleavage Terraces (replaces flat linear origami planes!):
    warp_coarse = _fbm2d(sh_h, sh_w, scales=(26.0, 11.0, 4.5), weights=(0.52, 0.32, 0.16), rng=rng)
    warp_med = _fbm2d(sh_h, sh_w, scales=(9.5, 4.2, 1.8), weights=(0.52, 0.34, 0.14), rng=rng)
    psi = 0.66 * u_away + 0.24 * warp_coarse + 0.10 * warp_med
    step1 = 0.36 * np.tanh((psi - 0.28) / 0.075)
    step2 = 0.32 * np.tanh((psi - 0.56) / 0.080)
    step3 = 0.24 * np.tanh((psi - 0.80) / 0.085)
    z_terraces = (0.30 * (step1 + step2 + step3) + 0.20 * warp_coarse + 0.11 * sub_crunch) * (depth_mm / 2.5)

    # 3. Smooth Meso-Scale Coarse Aggregate Pullout Sockets & Stone Bosses (smoothed so ZERO pixel-art blotches!):
    agg_relief_raw = np.zeros_like(z_base_bowl)
    agg_tone_raw = np.zeros_like(z_base_bowl)
    uniq_aggs = np.unique(sub_agg_id[sub_m])
    for aid in uniq_aggs:
        if aid <= 0 or aid >= 900:
            continue
        mask_a = sub_agg_id == aid
        h_val = ((int(aid) * 2654435761) & 0xFFFF) / 65535.0
        if h_val < 0.54:
            amp = 0.22 + 0.16 * h_val
            agg_relief_raw = np.where(mask_a, amp * (sub_agg_dom ** 0.85), agg_relief_raw)
            agg_tone_raw = np.where(mask_a, -0.32 if h_val < 0.30 else 0.16, agg_tone_raw)
        else:
            amp = -(0.20 + 0.15 * (1.0 - h_val))
            agg_relief_raw = np.where(mask_a, amp * (sub_agg_dom ** 0.90), agg_relief_raw)
            agg_tone_raw = np.where(mask_a, 0.28, agg_tone_raw)
    agg_relief = gaussian_filter(agg_relief_raw, sigma=2.2)
    agg_tone = gaussian_filter(agg_tone_raw, sigma=2.4)

    # 4. Brittle Fracture Perimeter Wall (4.2px crisp snap cliff -> sharp 1px GT + wide natural 3D sidewall):
    rim_width_px = np.clip(4.2 + 1.3 * warp_med, 2.8, 6.0)
    wall_snap = np.clip((d_perim + 0.55) / rim_width_px, 0.0, 1.0) ** 0.62

    z_interior = np.minimum(z_base_bowl + z_terraces + agg_relief, -0.68)
    z_sub = np.where(sub_m, z_interior * wall_snap, 0.0)

    # Tight 3.8px undercut shadow seam right where the spall meets the structural crack
    tight_crevice = sub_m & (d_crack <= 3.8)
    z_sub = np.where(tight_crevice, z_sub - 1.25 * (np.clip(1.0 - d_crack / 3.8, 0.0, 1.0) ** 1.45), z_sub)
    z_sub = np.where(sub_m, np.minimum(z_sub, -0.38), 0.0)

    # 5. Crushed Dusty-White Mortar Rib (smooth organic fracture ridge near shallow neck, matching real photo!)
    lap_z = gaussian_filter(cv2.Laplacian(z_sub.astype(np.float32), cv2.CV_32F, ksize=3), sigma=1.6)
    ridge_crest = np.clip(-lap_z * 0.95, 0.0, 0.65)
    neck_rib = np.exp(-0.5 * (((psi - 0.70) / 0.14) ** 2)) * np.clip(0.50 + 0.35 * warp_coarse, 0.0, 1.0)
    white_ridge_sub = np.where(
        sub_m & (d_perim > 2.2),
        np.clip(0.52 * neck_rib + 0.28 * ridge_crest + 0.18 * np.clip(agg_tone, 0.0, 1.0), 0.0, 0.72),
        0.0,
    )

    # 6. Clear Fractured White Mortar Chamfer ("有点白色的也要标进去", 3-6px INSIDE GT=1 on sun-facing rims, naturally grainy!)
    az = math.radians(sun_azim_deg)
    lx, ly = math.cos(az), math.sin(az)
    gy_z, gx_z = np.gradient(z_sub)
    sun_dot_wall = (-gx_z * lx - gy_z * ly) / (np.hypot(gx_z, gy_z) + 1e-4)
    lip_reach = np.clip(4.6 + 2.6 * warp_med, 2.8, 7.2)
    grain_bevel = np.clip(0.84 + 0.16 * sub_crunch, 0.55, 1.0)
    sunlit_lip_sub = np.where(
        sub_m & (d_perim <= lip_reach) & (sun_dot_wall > 0.14),
        np.clip((sun_dot_wall - 0.10) / 0.72, 0.25, 1.0) * np.clip(1.08 - d_perim / (lip_reach + 0.6), 0.20, 1.0) * grain_bevel,
        0.0,
    )

    z_out = np.zeros((N, N), dtype=np.float32)
    wr_out = np.zeros((N, N), dtype=np.float32)
    lip_out = np.zeros((N, N), dtype=np.float32)
    at_out = np.zeros((N, N), dtype=np.float32)
    z_out[y0:y1, x0:x1] = z_sub
    wr_out[y0:y1, x0:x1] = white_ridge_sub
    lip_out[y0:y1, x0:x1] = sunlit_lip_sub
    at_out[y0:y1, x0:x1] = np.where(sub_m, agg_tone, 0.0)
    return crater_m, z_out, wr_out, lip_out, at_out


# =============================================================================
# 4. Five V6.3 Specimens (Geodesic Craters + Half-Lit Cast Shadows + Blue Blocks)
# =============================================================================

SPECIMEN_SPECS = [
    {
        "id": "01_triple_junction_mega_crater",
        "title": "Triple-Junction Geodesic Wedge Crater + 42% Cast Cliff Shadow + Basal Black Crack + Right #0000FF Block",
        "seed": 202631,
        "p0": (76, 511), "p1": (338, 0),
        "opening_px": 10.6, "shear_px": 3.4,
        "sun_azim_deg": -140.0, "sun_elev_deg": 32.5,
        "crater_mode": "triple_junction",
        "crater_depth_mm": 3.35,
        "right_blue_block": True,
        "want_stone_island": False,
        "want_y_branch": True,
        "y_fork_t": 0.48, "y_end_g": (511, 296),
        "want_stain": False,
    },
    {
        "id": "02_vertical_conchoidal_canyon_spall",
        "title": "Vertical Structural Crack + Geodesic Conchoidal Crescent Spall + Lower Slender #0000FF Stone Island",
        "seed": 202632,
        "p0": (246, 0), "p1": (228, 511),
        "opening_px": 9.6, "shear_px": 3.0,
        "sun_azim_deg": -144.0, "sun_elev_deg": 33.5,
        "crater_mode": "conchoidal_peel",
        "crater_t0": 0.18, "crater_t1": 0.39, "crater_reach_g": 46.0, "crater_side": -1.0,
        "crater_depth_mm": 3.25,
        "right_blue_block": False,
        "want_stone_island": True,
        "want_y_branch": False,
        "want_stain": False,
    },
    {
        "id": "03_double_geodesic_y_breakout",
        "title": "Y-Bifurcation Shear Zone + Crotch Geodesic Wedge Crater + Upper Conchoidal Spall + Open Intact Bay",
        "seed": 202633,
        "p0": (188, 0), "p1": (158, 511),
        "opening_px": 9.2, "shear_px": -3.2,
        "sun_azim_deg": -136.0, "sun_elev_deg": 33.0,
        "crater_mode": "double_junction_and_peel",
        "crater_depth_mm": 3.30,
        "right_blue_block": False,
        "want_stone_island": False,
        "want_y_branch": True,
        "y_fork_t": 0.48, "y_end_g": (428, 492),
        "want_stain": False,
    },
    {
        "id": "04_diagonal_scallop_stone_watermark",
        "title": "Diagonal Shear Crack + Geodesic Scallop Breakout + Slender #0000FF Stone + Watermark & Joint",
        "seed": 202634,
        "p0": (96, 511), "p1": (412, 0),
        "opening_px": 9.0, "shear_px": 3.5,
        "sun_azim_deg": -138.0, "sun_elev_deg": 33.5,
        "crater_mode": "conchoidal_peel",
        "crater_t0": 0.45, "crater_t1": 0.66, "crater_reach_g": 46.0, "crater_side": -1.0,
        "crater_depth_mm": 3.20,
        "right_blue_block": False,
        "want_stone_island": True,
        "stone_t_list": [0.22],
        "want_y_branch": False,
        "want_stain": True,
    },
    {
        "id": "05_horizontal_escarpment_twin_stones",
        "title": "Horizontal Structural Crack + Geodesic Escarpment Crater + Twin #0000FF Enclosed Surface Stones",
        "seed": 202635,
        "p0": (0, 272), "p1": (511, 228),
        "opening_px": 11.6, "shear_px": 3.2,
        "sun_azim_deg": -132.0, "sun_elev_deg": 33.0,
        "crater_mode": "conchoidal_peel",
        "crater_t0": 0.14, "crater_t1": 0.36, "crater_reach_g": 47.0, "crater_side": 1.0,
        "crater_depth_mm": 3.35,
        "right_blue_block": False,
        "want_stone_island": True,
        "stone_t_list": [0.58, 0.82],
        "want_y_branch": False,
        "want_stain": False,
    },
]


def build_fracture_specimen(spec: dict, N: int = 1024):
    rng = np.random.default_rng(spec["seed"])
    G = 512
    scale = N / float(G)
    px_mm = 0.055

    p0_g = np.array(spec["p0"], dtype=np.float32)
    p1_g = np.array(spec["p1"], dtype=np.float32)
    axis_ang = math.atan2(float(p1_g[1] - p0_g[1]), float(p1_g[0] - p0_g[0]))

    toughness, agg_id_g, agg_dom_g = generate_meso_concrete_field(G, rng)
    agg_id_1024 = cv2.resize(agg_id_g, (N, N), interpolation=cv2.INTER_NEAREST)
    agg_dom_1024 = cv2.resize(agg_dom_g, (N, N), interpolation=cv2.INTER_LINEAR)

    forced_stone_ids = []
    if spec["want_stone_island"]:
        t_pos = spec.get("stone_t_list", [0.74])
        yy_g, xx_g = np.mgrid[0:G, 0:G].astype(np.float32)
        for tp in t_pos:
            scx = float(p0_g[0] * (1.0 - tp) + p1_g[0] * tp + rng.uniform(-2.5, 2.5))
            scy = float(p0_g[1] * (1.0 - tp) + p1_g[1] * tp + rng.uniform(-2.5, 2.5))
            dx = (xx_g - scx) * math.cos(axis_ang) + (yy_g - scy) * math.sin(axis_ang)
            dy = -(xx_g - scx) * math.sin(axis_ang) + (yy_g - scy) * math.cos(axis_ang)
            ang_th = np.arctan2(dy, dx)
            rx_isl, ry_isl = float(rng.uniform(27.0, 34.0)), float(rng.uniform(6.8, 8.6))
            r_el = np.hypot(dx / rx_isl, dy / ry_isl) * (1.0 + 0.09 * np.cos(3.0 * ang_th + 0.5))
            st_in = r_el <= 1.0
            st_itz = (r_el > 1.0) & (r_el <= 1.25)
            agg_id_g[st_in] = 900 + len(forced_stone_ids)
            toughness[st_in] = 18.0
            toughness[st_itz] = 0.22
            forced_stone_ids.append((scx, scy, st_in, rx_isl))

    # 1. Primary Minimum-Fracture-Energy Structural Crack
    main_pts_g = solve_shortest_crack_path(toughness, p0_g, p1_g, aniso_pen=0.24)
    main_pts = main_pts_g * scale

    nx_axis, ny_axis = -math.sin(axis_ang), math.cos(axis_ang)
    tx_axis, ty_axis = math.cos(axis_ang), math.sin(axis_ang)
    du_x = spec["opening_px"] * nx_axis + spec["shear_px"] * tx_axis
    du_y = spec["opening_px"] * ny_axis + spec["shear_px"] * ty_axis

    tang = np.gradient(main_pts, axis=0)
    t_len = np.hypot(tang[:, 0], tang[:, 1]) + 1e-6
    proj_open = np.abs(du_x * (-tang[:, 1] / t_len) + du_y * (tang[:, 0] / t_len))
    w_mod = 0.86 + 0.24 * gaussian_filter(rng.standard_normal(len(main_pts)).astype(np.float32), sigma=9.0)
    main_hw = np.clip(0.50 * proj_open * w_mod, 2.2, 12.5)

    micro_rough = _fbm2d(N, N, scales=(9.0, 3.2, 1.3), weights=(0.45, 0.35, 0.20), rng=rng)
    crunch_3d = _granular_rock_relief(N, N, rng)
    crack_sdf = rasterize_variable_crack_sdf(N, main_pts, main_hw, micro_rough, rough_amp=0.82)

    # 2. Twin-ITZ Slender Enclosed Stone Islands (#0000FF)
    island_protect = np.zeros((N, N), dtype=bool)
    for scx, scy, st_in_g, rx_isl in forced_stone_ids:
        dists = np.hypot(main_pts_g[:, 0] - scx, main_pts_g[:, 1] - scy)
        i_closest = int(np.argmin(dists))
        span = int(round(rx_isl * 1.32))
        i_up, i_dn = max(4, i_closest - span), min(len(main_pts_g) - 5, i_closest + span)
        tough_twin = toughness.copy()
        for k_p in range(max(0, i_closest - span + 4), min(len(main_pts_g), i_closest + span - 4)):
            px_i, py_i = int(round(main_pts_g[k_p, 0])), int(round(main_pts_g[k_p, 1]))
            tough_twin[max(0, py_i - 4):min(G, py_i + 5), max(0, px_i - 4):min(G, px_i + 5)] += 9.0
        tough_twin[st_in_g] = 22.0
        twin_pts = solve_shortest_crack_path(tough_twin, main_pts_g[i_up], main_pts_g[i_dn], aniso_pen=0.26) * scale
        twin_hw = np.full(len(twin_pts), max(2.0, 0.32 * spec["opening_px"]), dtype=np.float32)
        crack_sdf = np.maximum(crack_sdf, rasterize_variable_crack_sdf(N, twin_pts, twin_hw, micro_rough, rough_amp=0.55))
        st_1024 = cv2.resize(st_in_g.astype(np.uint8), (N, N), interpolation=cv2.INTER_LINEAR) > 0.55
        island_protect |= cv2.erode(st_1024.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0

    # 3. Transverse Y-Branch & 100% Geodesic Fracture-Mechanics Spall Polygons!
    br_pts_g = None
    br_pts = None
    i_fork_g = int(spec.get("y_fork_t", 0.46) * len(main_pts_g))
    if spec.get("want_y_branch"):
        fork_s = main_pts_g[i_fork_g]
        fork_e = np.array(spec.get("y_end_g", (480, 380)), dtype=np.float32)
        br_pts_g = solve_shortest_crack_path(toughness, fork_s, fork_e, aniso_pen=0.20)
        br_pts = br_pts_g * scale
        u_b = np.linspace(0.0, 1.0, len(br_pts), dtype=np.float32)
        if fork_e[0] >= 505:
            br_hw = np.full(len(br_pts), 0.44 * spec["opening_px"], dtype=np.float32) * (0.86 + 0.22 * np.sin(u_b * 7.0))
        else:
            br_hw = np.clip(0.42 * spec["opening_px"] * ((1.0 - u_b) ** 0.60), 0.9, 5.2)
            br_hw[-6:] *= np.linspace(0.8, 0.0, 6, dtype=np.float32)
        crack_sdf = np.maximum(crack_sdf, rasterize_variable_crack_sdf(N, br_pts, br_hw, micro_rough, rough_amp=0.62))

    # Capture structural crack mask BEFORE secondary blue-block hairlines so basal crevice stays anchored to main/branch cracks
    structural_crack_mask = (crack_sdf > 0.0) & (~island_protect)

    crater_jobs = []
    cmode = spec.get("crater_mode", "conchoidal_peel")
    if cmode == "triple_junction" and br_pts_g is not None:
        i_up_g = min(len(main_pts_g) - 10, i_fork_g + int(0.24 * len(main_pts_g)))
        i_br_g = min(len(br_pts_g) - 10, int(0.32 * len(br_pts_g)))
        # Start slightly diagonal down-right toward mid_snap so upper wedge vertex stays pointed (~45 deg) with zero horizontal shelf!
        p_up, p_br = main_pts_g[i_up_g], br_pts_g[i_br_g]
        mid_snap = np.array([
            float(0.58 * p_up[0] + 0.42 * p_br[0] + 10.0),
            float(0.62 * p_up[1] + 0.38 * p_br[1] + 18.0),
        ], np.float32)
        s_a = solve_shortest_crack_path(toughness, p_up, mid_snap, aniso_pen=0.14, seed_jitter=spec["seed"] + 5)
        s_b = solve_shortest_crack_path(toughness, mid_snap, p_br, aniso_pen=0.14, seed_jitter=spec["seed"] + 9)
        snap_pts_g = np.vstack([s_a[:-1], s_b])
        snap_pts = snap_pts_g * scale
        wedge_poly = np.vstack([main_pts[i_fork_g:i_up_g + 1], snap_pts[1:-1], br_pts[:i_br_g + 1][::-1]])
        crater_jobs.append((wedge_poly, spec["crater_depth_mm"]))

        if spec.get("right_blue_block"):
            # Compact adjacent flush #0000FF concrete wedge on the right (100% visible inside 420x420 close-up!):
            idx_attach = int(0.24 * len(snap_pts_g))
            v_start_g = snap_pts_g[idx_attach]
            i_bot_g = min(len(br_pts_g) - 8, i_br_g + int(0.18 * len(br_pts_g)))
            v_apex_g = np.array([
                min(495.0, float(max(v_start_g[0], br_pts_g[i_bot_g][0])) + 16.0),
                float(v_start_g[1] * 0.55 + br_pts_g[i_bot_g][1] * 0.45),
            ], np.float32)

            p_b1 = solve_shortest_crack_path(toughness, v_start_g, v_apex_g, aniso_pen=0.26, seed_jitter=spec["seed"] + 13) * scale
            p_b2 = solve_shortest_crack_path(toughness, v_apex_g, br_pts_g[i_bot_g], aniso_pen=0.26, seed_jitter=spec["seed"] + 29) * scale
            snap_sub = snap_pts[idx_attach:]

            crack_sdf = np.maximum(crack_sdf, rasterize_variable_crack_sdf(N, p_b1, np.full(len(p_b1), 2.3, np.float32), micro_rough, 0.45))
            crack_sdf = np.maximum(crack_sdf, rasterize_variable_crack_sdf(N, p_b2, np.full(len(p_b2), 2.2, np.float32), micro_rough, 0.45))
            crack_sdf = np.maximum(crack_sdf, rasterize_variable_crack_sdf(N, snap_sub, np.full(len(snap_sub), 2.2, np.float32), micro_rough, 0.40))

            blk_poly = np.vstack([
                snap_sub,
                br_pts[i_br_g:i_bot_g + 1],
                p_b2[::-1][1:-1],
                p_b1[::-1],
            ]).round().astype(np.int32)
            blk_u8 = np.zeros((N, N), dtype=np.uint8)
            cv2.fillPoly(blk_u8, [blk_poly], 255)
            island_protect |= cv2.erode(blk_u8, np.ones((9, 9), np.uint8), iterations=1) > 0

    elif cmode == "double_junction_and_peel" and br_pts_g is not None:
        i_up_g = min(len(main_pts_g) - 10, i_fork_g + int(0.20 * len(main_pts_g)))
        i_br_g = min(len(br_pts_g) - 10, int(0.32 * len(br_pts_g)))
        mid_y = 0.50 * (main_pts_g[i_up_g] + br_pts_g[i_br_g]) + np.array([6.0, 9.0], np.float32)
        sy_a = solve_shortest_crack_path(toughness, main_pts_g[i_up_g], mid_y, aniso_pen=0.28, seed_jitter=spec["seed"] + 7)
        sy_b = solve_shortest_crack_path(toughness, mid_y, br_pts_g[i_br_g], aniso_pen=0.28, seed_jitter=spec["seed"] + 19)
        snap_pts = np.vstack([sy_a[:-1], sy_b]) * scale
        wedge_poly = np.vstack([main_pts[i_fork_g:i_up_g + 1], snap_pts[1:-1], br_pts[:i_br_g + 1][::-1]])
        crater_jobs.append((wedge_poly, spec["crater_depth_mm"]))

        ia_g, ib_g = int(0.12 * len(main_pts_g)), int(0.30 * len(main_pts_g))
        arc_pts = solve_conchoidal_peel_arc(toughness, main_pts_g, ia_g, ib_g, reach_g=38.0, side_sign=-1.0, seed_base=spec["seed"]) * scale
        crater_jobs.append((np.vstack([main_pts[ia_g:ib_g + 1], arc_pts[::-1][1:-1]]), 3.05))

    else:
        ia_g = int(spec.get("crater_t0", 0.18) * len(main_pts_g))
        ib_g = int(spec.get("crater_t1", 0.44) * len(main_pts_g))
        reach_g = float(spec.get("crater_reach_g", 50.0))
        side_s = float(spec.get("crater_side", 1.0))
        arc_pts = solve_conchoidal_peel_arc(toughness, main_pts_g, ia_g, ib_g, reach_g=reach_g, side_sign=side_s, seed_base=spec["seed"]) * scale
        crater_jobs.append((np.vstack([main_pts[ia_g:ib_g + 1], arc_pts[::-1][1:-1]]), spec["crater_depth_mm"]))

    crack_sdf[island_protect] = np.minimum(crack_sdf[island_protect], -1.5)

    # 4. Signed Rigid-Body Block Shift Field (±0.5 * du)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    sub_pts = main_pts[::4]
    min_d2 = np.full((N, N), 1e12, dtype=np.float32)
    side_sign = np.ones((N, N), dtype=np.float32)
    for i in range(len(sub_pts) - 1):
        ax, ay, bx, by = float(sub_pts[i, 0]), float(sub_pts[i, 1]), float(sub_pts[i + 1, 0]), float(sub_pts[i + 1, 1])
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy + 1e-6
        t = np.clip(((xx - ax) * dx + (yy - ay) * dy) / l2, 0.0, 1.0)
        rx, ry = xx - (ax + t * dx), yy - (ay + t * dy)
        d2 = rx * rx + ry * ry
        upd = d2 < min_d2
        side_sign = np.where(upd, np.where(dx * ry - dy * rx >= 0.0, 1.0, -1.0), side_sign)
        min_d2 = np.minimum(min_d2, d2)
    side_field = gaussian_filter(side_sign, sigma=1.2)
    side_field[island_protect] = 0.0

    # 5. Structural Crack Trench + Sunlit White Fractured Mortar Bevels ("有点白色的也要标进去", GT=1!)
    core_mask = (crack_sdf > 0.0) & (~island_protect)
    az_r = math.radians(spec["sun_azim_deg"])
    lx_s, ly_s = math.cos(az_r), math.sin(az_r)

    sdf_sm = gaussian_filter(np.clip(crack_sdf, -12.0, 12.0), sigma=1.6)
    gy_s, gx_s = np.gradient(sdf_sm)
    gn = np.hypot(gx_s, gy_s) + 1e-6
    wall_sun_facing = np.clip((gx_s * lx_s + gy_s * ly_s) / gn, -1.0, 1.0)

    # Smooth, crisp 1.2-2.6px bright crushed-mortar bevels ONLY on genuinely sun-facing walls (ZERO noise hooks, ZERO shadowed grey shelves!)
    out_d_core = distance_transform_edt(~core_mask).astype(np.float32)
    bevel_patch = np.clip(0.56 + 0.54 * _fbm2d(N, N, scales=(64.0, 26.0), weights=(0.70, 0.30), rng=rng), 0.0, 1.08)
    core_w_field = gaussian_filter(np.clip(crack_sdf, 0.0, 12.0), sigma=3.5)
    width_gate = np.clip((core_w_field - 0.65) / 2.2, 0.22 if spec["opening_px"] >= 8.5 else 0.0, 1.0)
    sun_gate = np.clip((wall_sun_facing - 0.32) / 0.56, 0.0, 1.0)
    bevel_reach = np.clip((1.05 + 1.65 * sun_gate) * bevel_patch * width_gate, 0.0, 2.65)
    white_bevel_mask = (~core_mask) & (~island_protect) & (out_d_core > 0.0) & (out_d_core <= bevel_reach) & (bevel_reach >= 1.05)

    crack_and_bevel = core_mask | white_bevel_mask
    in_dist_full = distance_transform_edt(crack_and_bevel).astype(np.float32)
    in_dist_core = distance_transform_edt(core_mask).astype(np.float32)

    # Tight steep crack shoulders so EVERY pixel of `core_mask` is either sunlit white lip or crisp dark fissure (NEVER 185 flat grey!)
    asym_sh_w = np.clip(0.85 + 0.65 * np.clip(wall_sun_facing + 0.10, 0.0, 1.0), 0.85, 1.65)
    sh_prog = np.clip(in_dist_core / asym_sh_w, 0.0, 1.0)
    throat_prog = np.clip((in_dist_core - 0.20 * asym_sh_w) / np.maximum(0.18 * spec["opening_px"], 0.75), 0.0, 1.0)

    base_depth_mm = 3.20 if spec["opening_px"] < 10.0 else 4.20
    # Keep white bevel flush at the sunlit upper brink (-0.015 -> -0.060mm) so opposite wall NEVER shadows it to grey!
    bevel_prog = np.clip(in_dist_full / np.maximum(bevel_reach, 1.5), 0.0, 1.0)
    z_white_bevel = -(0.015 + 0.045 * bevel_prog)
    z_shoulder = -(0.62 + 0.78 * sh_prog) + 0.06 * crunch_3d * sh_prog
    z_throat = -base_depth_mm * (throat_prog ** 0.72) + 0.12 * crunch_3d * throat_prog
    z_mm = np.where(core_mask, z_shoulder + z_throat, np.where(white_bevel_mask, z_white_bevel, 0.0)).astype(np.float32)

    # Crisp high-albedo white mortar across 100% of `white_bevel_mask` + inner sun-facing edge (`有点白色的也要标进去`)
    in_sun_lip = core_mask & (in_dist_core <= 1.8) & (wall_sun_facing > 0.30)
    sunlit_core_w = np.where(in_sun_lip, np.clip(1.0 - (in_dist_core - 0.6) / 1.5, 0.35, 0.92) * np.clip(wall_sun_facing, 0.35, 1.0), 0.0)
    sunlit_bevel_w = np.where(white_bevel_mask, np.clip(0.88 + 0.10 * bevel_patch, 0.85, 0.98), 0.0)
    sunlit_lip_w = np.maximum(sunlit_core_w, sunlit_bevel_w).astype(np.float32)

    throat_w = np.where(
        core_mask,
        np.where(sunlit_lip_w >= 0.40, throat_prog * 0.45, np.clip(0.48 + 0.68 * throat_prog, 0.48, 1.0)),
        0.0,
    ).astype(np.float32)
    crater_mask_all = np.zeros((N, N), dtype=bool)
    crater_valid_mask = np.zeros((N, N), dtype=bool)
    white_ridge_w = np.zeros((N, N), dtype=np.float32)
    agg_tone_w = np.zeros((N, N), dtype=np.float32)

    # 6. Carve All 3D Geodesic Spall Craters
    primary_crater_center = (512, 512)
    for c_idx, (c_poly, c_depth) in enumerate(crater_jobs):
        if c_idx == 0:
            primary_crater_center = (int(c_poly[:, 0].mean()), int(c_poly[:, 1].mean()))
        cm, cz, cwr, clip_w, cat_w = carve_3d_wedge_spall_crater(
            N=N,
            poly_pts_float=c_poly,
            crack_base_mask=structural_crack_mask,
            agg_id_1024=agg_id_1024,
            agg_dom_1024=agg_dom_1024,
            sun_azim_deg=spec["sun_azim_deg"],
            max_depth_mm=c_depth,
            crunch_3d=crunch_3d,
            rng=rng,
        )
        cm = cm & (~island_protect)
        crater_mask_all |= cm
        valid_cm = cm & ((cz <= -0.36) | (clip_w >= 0.14))
        crater_valid_mask |= valid_cm
        z_mm = np.where(valid_cm, np.minimum(z_mm, cz), z_mm)
        # Subtle fracture-step shadow along non-sunlit crater rim so 360-deg crater brink is always visually distinct from flat slab
        c_in_d = distance_transform_edt(valid_cm).astype(np.float32)
        rim_step_dark = np.where(valid_cm & (c_in_d <= 1.8) & (clip_w < 0.22), 0.24, 0.0)
        throat_w = np.where(valid_cm & (~core_mask) & (~white_bevel_mask), np.maximum(rim_step_dark, np.clip((-cz - 4.15) / 1.6, 0.0, 0.88)), throat_w)
        white_ridge_w = np.maximum(white_ridge_w, np.where(valid_cm, cwr, 0.0))
        sunlit_lip_w = np.maximum(sunlit_lip_w, np.where(valid_cm, clip_w, 0.0))
        agg_tone_w = np.where(valid_cm, cat_w, agg_tone_w)

    # Enforce strict flush intact slab (`z = 0`) on `#0000FF` protected stone/block islands!
    z_mm[island_protect] = 0.0
    crater_mask_all[island_protect] = False
    crater_valid_mask[island_protect] = False
    throat_w[island_protect] = 0.0
    white_ridge_w[island_protect] = 0.0
    sunlit_lip_w[island_protect] = 0.0

    gt_raw = ((crack_and_bevel | crater_valid_mask) & (~island_protect)).astype(np.uint8) * 255
    nl, lab, st, _ = cv2.connectedComponentsWithStats((gt_raw > 0).astype(np.uint8), connectivity=8)
    gt_clean = np.zeros_like(gt_raw)
    for ci in range(1, nl):
        if st[ci, cv2.CC_STAT_AREA] >= 30:
            gt_clean[lab == ci] = 255
    # Fill tiny interior pinholes (< 90px) while keeping all genuine #0000FF enclosed stone islands (>= 90px)!
    cnts, hier = cv2.findContours(gt_clean, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is not None:
        for ci, cnt in enumerate(cnts):
            if hier[0][ci][3] != -1 and cv2.contourArea(cnt) < 90:
                cv2.drawContours(gt_clean, [cnt], -1, 255, thickness=-1)

    # 7. Slight Superficial Concrete-Skin Peeling ("稍微剥落的地方不要弄进去", STRICTLY GT=0!)
    #    Cleanly detached (>=7px from #FF0000) shallow weathered cement-skin flaking so it NEVER visually masquerades
    #    as unannotated crack-edge white concrete!
    slight_peel_w = np.zeros((N, N), dtype=np.float32)
    z_slight_peel = np.zeros((N, N), dtype=np.float32)
    out_dist_gt = distance_transform_edt(gt_clean == 0).astype(np.float32)
    peel_noise = _fbm2d(N, N, scales=(14.0, 5.5, 2.2), weights=(0.50, 0.34, 0.16), rng=rng)

    n_peel_placed = 0
    peel_center_xy = primary_crater_center
    for t_cand in [0.68, 0.34, 0.56, 0.78, 0.20, 0.14, 0.86]:
        if n_peel_placed >= 3:
            break
        k_m = int(np.clip(t_cand * (len(main_pts) - 1), 24, len(main_pts) - 25))
        pm = main_pts[k_m]
        if crater_mask_all[max(0, int(pm[1]) - 18):min(N, int(pm[1]) + 19), max(0, int(pm[0]) - 18):min(N, int(pm[0]) + 19)].any():
            continue
        tang_l = main_pts[min(len(main_pts) - 1, k_m + 6)] - main_pts[max(0, k_m - 6)]
        tl = float(np.hypot(tang_l[0], tang_l[1])) + 1e-6
        side_p = 1.0 if (n_peel_placed % 2 == 0) else -1.0
        n_px, n_py = (-tang_l[1] / tl) * side_p, (tang_l[0] / tl) * side_p
        offset_out = 24.0 + 4.0 * n_peel_placed
        cx_p = float(np.clip(pm[0] + n_px * offset_out, 50.0, N - 51.0))
        cy_p = float(np.clip(pm[1] + n_py * offset_out, 50.0, N - 51.0))
        if island_protect[max(0, int(cy_p) - 18):min(N, int(cy_p) + 19), max(0, int(cx_p) - 18):min(N, int(cx_p) + 19)].any():
            continue
        rx_p = float(rng.uniform(18.0, 26.0))
        ry_p = float(rng.uniform(12.0, 19.0))
        ang_p = axis_ang + float(rng.uniform(-0.35, 0.35))
        dx_r = (xx - cx_p) * math.cos(ang_p) + (yy - cy_p) * math.sin(ang_p)
        dy_r = -(xx - cx_p) * math.sin(ang_p) + (yy - cy_p) * math.cos(ang_p)
        e_dist = np.hypot(dx_r / rx_p, dy_r / ry_p) + 0.22 * peel_noise
        if crater_mask_all[int(round(cy_p)), int(round(cx_p))] or island_protect[int(round(cy_p)), int(round(cx_p))]:
            continue
        p_zone = (e_dist <= 1.0) & (gt_clean == 0) & (~island_protect) & (out_dist_gt >= 7.0)
        if int(p_zone.sum()) < 160:
            continue
        # Ultra-shallow saucer (0.06 - 0.14mm max, <8 deg gentle slope) with weathered cement-skin flaking
        env = np.where(p_zone, np.clip((1.0 - e_dist) / 0.65, 0.0, 1.0) ** 0.65, 0.0)
        peel_patch_w = np.where(p_zone, np.clip(0.55 + 0.35 * env + 0.28 * peel_noise, 0.0, 1.0) * env, 0.0)
        slight_peel_w = np.maximum(slight_peel_w, peel_patch_w)
        z_slight_peel = np.minimum(z_slight_peel, -0.14 * env)
        if n_peel_placed == 0:
            peel_center_xy = (int(round(cx_p - 0.22 * n_px * offset_out)), int(round(cy_p - 0.22 * n_py * offset_out)))
        n_peel_placed += 1

    z_mm = np.where(gt_clean == 0, np.minimum(z_mm, z_slight_peel), z_mm)

    # Locate best sunlit white-rim boundary pixel (`rim_band` with `white_bevel` or `sunlit_lip`) for 10x pixel proof!
    rim_band = (gt_clean > 127) & (cv2.erode(gt_clean, np.ones((5, 5), dtype=np.uint8), iterations=1) == 0)
    bevel_cands = np.argwhere(rim_band & (~crater_mask_all) & (white_bevel_mask | (sunlit_lip_w > 0.55)))
    if len(bevel_cands) == 0:
        bevel_cands = np.argwhere(rim_band & (white_bevel_mask | (sunlit_lip_w > 0.55)))
    if len(bevel_cands) > 0:
        by_m, bx_m = bevel_cands[len(bevel_cands) // 2]
        bevel_center_xy = (int(bx_m), int(by_m))
    else:
        bevel_center_xy = primary_crater_center

    # 8. Flush Non-Crack Yellowish Quartz Grains (GT=0, PPT P12) + Subtle Surface Bugholes (GT=0)
    flush_yellow_w = np.zeros((N, N), dtype=np.float32)
    cand_near = np.argwhere((out_dist_gt >= 10.0) & (out_dist_gt <= 18.0))
    for k_y in range(4):
        if k_y < 2 and len(cand_near) > 50:
            py_c, px_c = cand_near[int(rng.integers(0, len(cand_near)))]
        else:
            px_c, py_c = float(rng.uniform(80, N - 80)), float(rng.uniform(80, N - 80))
        ry = float(rng.uniform(8.0, 14.5))
        d_yg = np.hypot(xx - px_c + 1.8 * micro_rough, yy - py_c + 1.8 * micro_rough)
        ym = (d_yg <= ry) & (gt_clean == 0)
        if int(ym.sum()) >= 28:
            flush_yellow_w = np.maximum(flush_yellow_w, np.where(gt_clean == 0, np.clip((ry - d_yg) / 3.5, 0.0, 1.0) * 0.62, 0.0))

    pore_dark_w = np.zeros((N, N), dtype=np.float32)
    for _ in range(4):
        px_p, py_p = float(rng.uniform(60, N - 60)), float(rng.uniform(60, N - 60))
        rp = float(rng.uniform(2.8, 5.2))
        dp = np.hypot(xx - px_p + 1.1 * micro_rough, yy - py_p + 1.1 * micro_rough)
        pm = (dp <= rp) & (out_dist_gt > rp + 10.0)
        if int(pm.sum()) >= 10:
            pf = np.clip(1.0 - (dp / rp) ** 1.8, 0.0, 1.0)
            z_mm = np.where(pm, np.minimum(z_mm, -0.48 * pf), z_mm)
            pore_dark_w[pm] = 0.12 * pf[pm]

    return {
        "spec": spec,
        "z_mm": z_mm,
        "z_slight_peel": z_slight_peel,
        "gt_mask": gt_clean,
        "crater_mask": (crater_valid_mask & (~crack_and_bevel)).astype(np.float32),
        "white_bevel_mask": (white_bevel_mask | ((sunlit_lip_w > 0.45) & (gt_clean > 127))).astype(np.float32),
        "slight_peel_mask": (slight_peel_w > 0.25).astype(np.float32),
        "slight_peel_w": slight_peel_w,
        "throat_w": throat_w,
        "white_ridge_w": white_ridge_w,
        "sunlit_lip_w": sunlit_lip_w,
        "agg_tone_w": agg_tone_w,
        "flush_yellow_w": flush_yellow_w,
        "pore_dark_w": pore_dark_w,
        "crunch_3d": crunch_3d,
        "island_protect": island_protect,
        "side_field": side_field,
        "du_px": (du_x, du_y),
        "px_mm": px_mm,
        "core_sdf": (distance_transform_edt(core_mask).astype(np.float32) - out_d_core),
        "bevel_reach": bevel_reach,
        "crater_jobs": crater_jobs,
        "crater_center": primary_crater_center,
        "peel_center": peel_center_xy,
        "bevel_center": bevel_center_xy,
    }




# =============================================================================
# 5. Full 7-Way Factorial Ablation Engine:
#      M1: Counterfactual dI = I_cracked - I_clean Exact GT + 4px Outer Highlight Guard
#      M2: 4x Supersampled (4096x4096 -> 1024x1024) Sub-Pixel Area Integration
#      M3: Real 12MP HR-GT Empirical White-Rim/Fissure Micro-Texture + Elastic TPS Cut-Mix
#    All 7 Non-Empty Subsets:
#      01_M1, 02_M2, 03_M3, 04_M1_M2, 05_M1_M3, 06_M2_M3, 07_M1_M2_M3
# =============================================================================

ABLATION_CONFIGS = [
    ("01_M1_only",    True,  False, False, "M1 Only: Counterfactual dI + 4px Guard (1x)"),
    ("02_M2_only",    False, True,  False, "M2 Only: 4x Supersampled Sub-Pixel Coverage"),
    ("03_M3_only",    False, False, True,  "M3 Only: Real HR-GT Micro-Texture (1x)"),
    ("04_M1_M2",      True,  True,  False, "M1+M2: Counterfactual dI + 4x Supersampling"),
    ("05_M1_M3",      True,  False, True,  "M1+M3: Counterfactual dI + Real HR-GT Texture"),
    ("06_M2_M3",      False, True,  True,  "M2+M3: 4x Supersampling + Real HR-GT Texture"),
    ("07_M1_M2_M3",   True,  True,  True,  "M1+M2+M3: Full 3-Way Fusion (dI + 4x + Real Tex)"),
]


def build_real_empirical_texture_bank(hr_gt_clean: np.ndarray, hr_gt_mask: np.ndarray, seed: int = 777):
    """
    Extracts genuine 12MP crushed white-rim & dark fissure micro-grain modulation maps (1024x1024)
    directly from `hr_gt.png` so M3 replaces synthetic uniform chalk albedo with real photo grain.
    """
    rng = np.random.default_rng(seed)
    gray = cv2.cvtColor(hr_gt_clean, cv2.COLOR_RGB2GRAY).astype(np.float32)
    m = hr_gt_mask > 127
    lin = np.clip(hr_gt_clean.astype(np.float32) / 255.0, 1e-4, 1.0) ** 2.2

    # Bright fractured white mortar pixels inside real GT=1 (top 20% brightest GT=1 pixels)
    fg_gray = gray[m]
    p80 = float(np.percentile(fg_gray, 80)) if len(fg_gray) > 100 else 195.0
    p35 = float(np.percentile(fg_gray, 35)) if len(fg_gray) > 100 else 75.0

    white_pts = np.argwhere(m & (gray >= p80))
    dark_pts = np.argwhere(m & (gray <= p35))

    def _tile_patches(pts, patch_sz=24, out_sz=1024):
        canvas = np.ones((out_sz, out_sz, 3), dtype=np.float32)
        if len(pts) < 20:
            return canvas
        H_s, W_s = lin.shape[:2]
        step = patch_sz // 2
        win = np.outer(np.hanning(patch_sz), np.hanning(patch_sz))[..., None].astype(np.float32) + 1e-3
        acc = np.zeros((out_sz + patch_sz, out_sz + patch_sz, 3), dtype=np.float32)
        wsum = np.zeros((out_sz + patch_sz, out_sz + patch_sz, 1), dtype=np.float32)
        for y0 in range(0, out_sz, step):
            for x0 in range(0, out_sz, step):
                cy, cx = pts[int(rng.integers(0, len(pts)))]
                sy = int(np.clip(cy - patch_sz // 2, 0, max(0, H_s - patch_sz)))
                sx = int(np.clip(cx - patch_sz // 2, 0, max(0, W_s - patch_sz)))
                patch = lin[sy:sy + patch_sz, sx:sx + patch_sz]
                if patch.shape[0] != patch_sz or patch.shape[1] != patch_sz:
                    patch = cv2.resize(lin, (patch_sz, patch_sz))
                # Normalize patch mean so it carries pure real micro-crystalline contrast & color tint
                p_mean = np.maximum(patch.mean(axis=(0, 1), keepdims=True), 0.03)
                rel = np.clip(patch / p_mean, 0.72, 1.28)
                acc[y0:y0 + patch_sz, x0:x0 + patch_sz] += rel * win
                wsum[y0:y0 + patch_sz, x0:x0 + patch_sz] += win
        res = (acc[:out_sz, :out_sz] / np.maximum(wsum[:out_sz, :out_sz], 1e-4))
        return np.clip(res, 0.75, 1.25).astype(np.float32)

    white_mod = _tile_patches(white_pts, patch_sz=20, out_sz=1024)
    dark_mod = _tile_patches(dark_pts, patch_sz=28, out_sz=1024)
    return white_mod, dark_mod


def compute_detailed_gt_metrics(rgb: np.ndarray, mask_u8: np.ndarray, dY_map: np.ndarray, crater_mask: np.ndarray) -> dict:
    """Computes strict boundary cleanliness, white-leak, grey-bay, and jagginess metrics."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    m = (mask_u8 > 127).astype(np.uint8)
    k3 = np.ones((3, 3), dtype=np.uint8)
    k25 = np.ones((25, 25), dtype=np.uint8)

    _, red_ring, blue_ring, n_red, n_blue = draw_v7_1px_rings(rgb, mask_u8)
    out2_red = (cv2.dilate(red_ring.astype(np.uint8), k3, iterations=1) > 0) & (m == 0) & (~red_ring)
    in1 = (m > 0) & (cv2.erode(m, k3, iterations=1) == 0)
    far_bg = cv2.dilate(m, k25, iterations=1) == 0
    bg_med = float(np.median(gray[far_bg])) if far_bg.any() else 186.0

    # 1. Outer white leak metrics (`>= 198` on an ~186 slab = visibly pale/white pixel outside #FF0000!)
    red_gt198 = int((gray[red_ring] >= 198.0).sum()) if red_ring.any() else 0
    out2_gt198 = int((gray[out2_red] >= 198.0).sum()) if out2_red.any() else 0
    blue_gt198 = int((gray[blue_ring] >= 198.0).sum()) if blue_ring.any() else 0
    # True counterfactual optical white leak (`dY >= +3.5` left outside GT=1!)
    out_all = (red_ring | out2_red)
    missed_white_dY_px = int((dY_map[out_all] >= 3.5).sum()) if out_all.any() else 0

    # 2. Inner false flat-grey pocket bug (`|dY| < 3.0` on non-crater `in1` boundary!)
    non_crater_in1 = in1 & (~(crater_mask > 0.5))
    false_grey_in1_px = int((np.abs(dY_map[non_crater_in1]) < 3.0).sum()) if non_crater_in1.any() else 0

    # 3. Contour smoothness / stair-jagginess: fraction of boundary vertices with sharp 90-deg turn
    cnts, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    turns = 0
    tot_pts = 0
    for c in cnts:
        pts = c.reshape(-1, 2)
        if len(pts) >= 12:
            d1 = np.roll(pts, -1, axis=0) - pts
            d2 = np.roll(pts, -2, axis=0) - np.roll(pts, -1, axis=0)
            turns += int((np.abs(d1[:, 0] - d2[:, 0]) + np.abs(d1[:, 1] - d2[:, 1]) > 0).sum())
            tot_pts += len(pts)
    turn_rate = round(turns / max(tot_pts, 1), 4)

    return {
        "slab_med": round(bg_med, 2),
        "red1px_med": round(float(np.median(gray[red_ring])), 2) if red_ring.any() else 0.0,
        "red1px_p95": round(float(np.percentile(gray[red_ring], 95)), 2) if red_ring.any() else 0.0,
        "red1px_white_ge198_px": red_gt198,
        "out2_white_ge198_px": out2_gt198,
        "blue1px_white_ge198_px": blue_gt198,
        "missed_white_dY_ge3p5_px": missed_white_dY_px,
        "false_grey_in1_dY_lt3_px": false_grey_in1_px,
        "contour_turn_rate": turn_rate,
        "red_rings": int(n_red),
        "blue_islands": int(n_blue),
        "crack_px": int((m > 0).sum()),
    }


def lock_gt_counterfactual_dI(
    dY: np.ndarray,
    gt_init_u8: np.ndarray,
    z_mm: np.ndarray,
    crater_mask: np.ndarray,
    slight_peel_mask: np.ndarray,
    island_protect: np.ndarray,
) -> np.ndarray:
    """
    Module M1 Exact Counterfactual GT Lock using `dY = Y(I_cracked) - Y(I_clean)`:
      - Because `I_clean` has the EXACT SAME concrete slab texture & Bayer noise seed,
        pre-existing slab bright patches have `dY == 0.0` -> ZERO red tumors!
      - Prunes any non-crater boundary pixel with `|dY| < 3.0` -> ZERO false grey bays!
      - Absorbs any 8-connected rim pixel with `dY >= +2.8` (whitened!) or `dY <= -6.0` (darkened!)
        -> 100% of optical white bevel & PSF edge enclosed inside GT=1!
    """
    gt_orig = gt_init_u8 > 127
    peel_b = slight_peel_mask > 0.20
    k3 = np.ones((3, 3), dtype=np.uint8)

    # Protect genuine sunken 3D crater interior (`z <= -0.80mm` eroded 1px)
    deep_crater = cv2.erode(((crater_mask > 0.5) & (z_mm <= -0.80)).astype(np.uint8), k3, iterations=1) > 0
    gt_ref = gt_orig.copy()

    # Step A: Prune any boundary pixel indistinguishable from uncracked slab (`|dY| < 3.0`)
    for _ in range(6):
        in1 = gt_ref & (cv2.erode(gt_ref.astype(np.uint8), k3, iterations=1) == 0)
        invisible_grey = in1 & (~deep_crater) & (np.abs(dY) < 3.0)
        if not invisible_grey.any():
            break
        gt_ref[invisible_grey] = False

    # Step B: Pixel-by-pixel absorb every visibly whitened (`dY >= +2.8`) or darkened (`dY <= -6.0`) rim pixel!
    out_d = distance_transform_edt(~gt_orig).astype(np.float32)
    isl_core = cv2.erode(island_protect.astype(np.uint8), np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
    for _ in range(5):
        ring = (cv2.dilate(gt_ref.astype(np.uint8), k3, iterations=1) > 0) & (~gt_ref) & (~peel_b) & (out_d <= 4.0)
        vis_shift = (dY >= 2.8) | ((out_d <= 2.2) & (dY <= -6.0))
        # Allow outer crack growth everywhere outside islands, plus 1-2px edge cleanup on island rim if whitened
        allow = (~island_protect) | (~isl_core)
        add = ring & allow & vis_shift
        if not add.any():
            break
        gt_ref |= add

    # Clean tiny <90px interior pinholes while keeping genuine #0000FF stone islands
    gt_u8 = gt_ref.astype(np.uint8) * 255
    nl, lab, st, _ = cv2.connectedComponentsWithStats((gt_u8 > 0).astype(np.uint8), connectivity=8)
    clean_u8 = np.zeros_like(gt_u8)
    for ci in range(1, nl):
        if st[ci, cv2.CC_STAT_AREA] >= 30:
            clean_u8[lab == ci] = 255
    cnts, hier = cv2.findContours(clean_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is not None:
        for ci, cnt in enumerate(cnts):
            if hier[0][ci][3] != -1 and cv2.contourArea(cnt) < 90:
                cv2.drawContours(clean_u8, [cnt], -1, 255, thickness=-1)
    return clean_u8


class FactorialAblationRenderer:
    """Precomputes 3D lighting once per specimen, then evaluates all 7 (M1, M2, M3) combinations cleanly."""

    def __init__(self, slabs_np: list, white_mod_np: np.ndarray, dark_mod_np: np.ndarray, device: torch.device):
        self.device = device
        self.slabs = [torch.from_numpy(s).permute(2, 0, 1).float().to(device) / 255.0 for s in slabs_np]
        self.white_mod = torch.from_numpy(white_mod_np).permute(2, 0, 1).unsqueeze(0).float().to(device)
        self.dark_mod = torch.from_numpy(dark_mod_np).permute(2, 0, 1).unsqueeze(0).float().to(device)
        angles = torch.linspace(0.0, 2.0 * math.pi, 33, device=device)[:-1]
        self.ao_dx, self.ao_dy = torch.cos(angles), torch.sin(angles)
        self.ao_radii = torch.tensor([1.0, 2.0, 3.8, 6.8, 11.5, 18.0, 28.0, 42.0, 60.0, 82.0, 108.0], device=device)
        self.sun_steps = torch.exp(torch.linspace(math.log(0.55), math.log(150.0), 30, device=device))

    @staticmethod
    def _oren_nayar(nx, ny, nz, lx, ly, lz, roughness: float = 0.50):
        sig2 = roughness * roughness
        A = 1.0 - 0.5 * sig2 / (sig2 + 0.33)
        B = 0.45 * sig2 / (sig2 + 0.09)
        cos_ti = (nx * lx + ny * ly + nz * lz).clamp(0.0, 1.0)
        cos_tr = nz.clamp(1e-4, 1.0)
        sin_ti = torch.sqrt((1.0 - cos_ti * cos_ti).clamp(0.0, 1.0))
        sin_tr = torch.sqrt((1.0 - cos_tr * cos_tr).clamp(0.0, 1.0))
        cos_dphi = ((lz - nz * cos_ti) / (sin_ti * sin_tr + 1e-6)).clamp(0.0, 1.0)
        sin_alpha = torch.maximum(sin_ti, sin_tr)
        tan_beta = torch.minimum(sin_ti, sin_tr) / torch.maximum(cos_ti, cos_tr).clamp(min=1e-4)
        return cos_ti * (A + B * cos_dphi * sin_alpha * tan_beta)

    @torch.no_grad()
    def precompute_scene_fields(self, geo: dict, slab_idx: int) -> dict:
        """Computes shared 3D HBAO, 11-ray soft shadows, normals, and base linear albedos once."""
        dev = self.device
        spec = geo["spec"]
        H = W = 1024
        to_t = lambda arr: torch.from_numpy(np.asarray(arr, dtype=np.float32)).to(dev).view(1, 1, H, W)

        z_t = to_t(geo["z_mm"])
        z_peel_t = to_t(geo["z_slight_peel"])
        gt_t = to_t(geo["gt_mask"] > 127)
        wbevel_t = to_t(geo["white_bevel_mask"])
        crater_t = to_t(geo["crater_mask"])
        speel_t = to_t(geo["slight_peel_w"])
        throat_t = to_t(geo["throat_w"])
        wridge_t = to_t(geo["white_ridge_w"])
        sunlip_t = to_t(geo["sunlit_lip_w"])
        aggtone_t = to_t(geo["agg_tone_w"])
        yflush_t = to_t(geo["flush_yellow_w"])
        pore_t = to_t(geo["pore_dark_w"])
        crunch_t = to_t(geo["crunch_3d"])
        side_t = to_t(geo["side_field"])
        du_x, du_y = float(geo["du_px"][0]), float(geo["du_px"][1])
        px_mm = float(geo["px_mm"])

        inv_w = inv_h = 2.0 / float(H - 1)
        ys = torch.linspace(-1.0, 1.0, H, device=dev, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, W, device=dev, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        base_grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)

        slab_outer = self.slabs[slab_idx % len(self.slabs)].unsqueeze(0).float()
        slab_inner = self.slabs[(slab_idx + 2) % len(self.slabs)].unsqueeze(0).float()
        scale_in = 1024.0 / 1280.0
        shift_grid = torch.stack([
            gx * scale_in - (0.5 * side_t[0, 0] * du_x) * (2.0 / 1279.0),
            gy * scale_in - (0.5 * side_t[0, 0] * du_y) * (2.0 / 1279.0),
        ], dim=-1).unsqueeze(0).float()
        skin_srgb = F.grid_sample(slab_outer, shift_grid, mode="bilinear", padding_mode="reflection", align_corners=True)
        A_skin_raw = skin_srgb.clamp(1e-4, 1.0).pow(2.2)

        rng_t = torch.Generator(device=dev).manual_seed(spec["seed"] + 77)
        macro_mott = F.interpolate(torch.randn((1, 1, 12, 12), generator=rng_t, device=dev), size=(H, W), mode="bicubic", align_corners=False)
        A_skin_raw = (A_skin_raw * (1.0 + 0.065 * macro_mott.clamp(-2.2, 2.2))).clamp(1e-4, 1.0)
        c_yellow = A_skin_raw * 0.45 + torch.tensor([0.56, 0.49, 0.36], device=dev).view(1, 3, 1, 1) * 0.55
        A_skin_raw = A_skin_raw * (1.0 - yflush_t) + c_yellow * yflush_t
        A_skin_raw = A_skin_raw * (1.0 - pore_t)
        c_peel = A_skin_raw * 0.72 + torch.tensor([0.52, 0.50, 0.46], device=dev).view(1, 3, 1, 1) * 0.28
        A_skin_raw = A_skin_raw * (1.0 - 0.85 * speel_t) + c_peel * (0.85 * speel_t)
        if spec["want_stain"]:
            st_arc = torch.exp(-0.5 * (((torch.hypot(gx + 0.35, gy - 0.12) - 0.58) / 0.045) ** 2)).view(1, 1, H, W)
            joint_line = torch.exp(-0.5 * (((gx - 0.42) / 0.008) ** 2)).view(1, 1, H, W)
            A_skin_raw = A_skin_raw * (1.0 - 0.19 * st_arc) * (1.0 - 0.10 * joint_line)

        # Build M1's 4.5px outer-collar highlight-guarded `A_skin_guarded` (suppresses random >196 slab flecks right next to #FF0000!)
        gt_np = geo["gt_mask"] > 127
        d_out = distance_transform_edt(~gt_np).astype(np.float32)
        d_in_isl = distance_transform_edt(geo["island_protect"]).astype(np.float32)
        w_collar = np.clip((5.2 - d_out) / 2.2, 0.0, 1.0) * (~gt_np).astype(np.float32)
        w_collar = np.maximum(w_collar, np.clip((3.5 - d_in_isl) / 1.8, 0.0, 1.0) * (d_in_isl > 0).astype(np.float32))
        w_col_t = to_t(w_collar)

        A_skin_np = A_skin_raw[0].permute(1, 2, 0).cpu().numpy()
        A_loc_np = cv2.GaussianBlur(A_skin_np, (0, 0), sigmaX=14.0)
        A_loc_t = torch.from_numpy(A_loc_np).permute(2, 0, 1).unsqueeze(0).to(dev)
        luma_raw = 0.299 * A_skin_raw[:, 0:1] + 0.587 * A_skin_raw[:, 1:2] + 0.114 * A_skin_raw[:, 2:3]
        luma_loc = 0.299 * A_loc_t[:, 0:1] + 0.587 * A_loc_t[:, 1:2] + 0.114 * A_loc_t[:, 2:3]
        cap_luma = luma_loc + 0.006
        excess = (luma_raw - cap_luma).clamp(min=0.0)
        guard_ratio = (cap_luma + 0.10 * excess) / (luma_raw + 1e-6)
        A_skin_capped = torch.where(luma_raw > cap_luma, A_skin_raw * guard_ratio, A_skin_raw)
        A_skin_guarded = A_skin_raw * (1.0 - w_col_t) + A_skin_capped * w_col_t

        # Inner fracture albedo (Procedural vs M3 Real Empirical Texture-Modulated)
        parallax_px = (z_t[0, 0] / px_mm) * 0.11
        grit_grid = torch.stack([
            (gx * 0.92 + parallax_px * gx * (2.0 / 1279.0)).clamp(-0.99, 0.99),
            (gy * 0.92 + parallax_px * gy * (2.0 / 1279.0)).clamp(-0.99, 0.99),
        ], dim=-1).unsqueeze(0).float()
        A_grit = F.grid_sample(slab_inner, grit_grid, mode="bilinear", padding_mode="reflection", align_corners=True).clamp(1e-4, 1.0).pow(2.2)

        crunch_01 = (crunch_t * 0.11 + 0.50).clamp(0.0, 1.0)
        cool_tint = torch.tensor([0.98, 0.995, 1.015], device=dev).view(1, 3, 1, 1)
        c_mortar = A_grit * cool_tint * (0.72 + 0.14 * crunch_01)
        c_flint = A_grit * cool_tint * (0.58 + 0.12 * crunch_01)
        c_sock = A_grit * 0.84 + torch.tensor([0.66, 0.65, 0.61], device=dev).view(1, 3, 1, 1) * 0.16
        w_fl, w_so = (-aggtone_t).clamp(0.0, 1.0), aggtone_t.clamp(0.0, 1.0)
        c_rock = c_mortar * (1.0 - 0.55 * w_fl) + c_flint * (0.55 * w_fl)
        c_rock = c_rock * (1.0 - 0.45 * w_so) + c_sock * (0.45 * w_so)

        c_rib = A_grit * 0.44 + torch.tensor([0.82, 0.80, 0.76], device=dev).view(1, 3, 1, 1) * 0.56
        c_chalk_proc = A_skin_guarded * 0.08 + torch.tensor([0.99, 0.98, 0.95], device=dev).view(1, 3, 1, 1) * 0.92
        c_crev_proc = A_grit * 0.05 + torch.tensor([0.015, 0.016, 0.018], device=dev).view(1, 3, 1, 1) * 0.95

        c_in_proc = c_rock * (1.0 - wridge_t) + c_rib * wridge_t
        c_in_proc = c_in_proc * (1.0 - throat_t) + c_crev_proc * throat_t
        c_in_proc = c_in_proc * (1.0 - 0.92 * sunlip_t) + c_chalk_proc * (0.92 * sunlip_t)

        # M3 Real Empirical Texture-Modulated Foreground (injects authentic 12MP crystalline white-mortar & dark fissure grain!)
        c_chalk_real = (c_chalk_proc * self.white_mod).clamp(0.58, 1.05)
        c_rock_real = (c_rock * (0.35 + 0.65 * self.dark_mod)).clamp(0.02, 0.95)
        c_crev_real = (c_crev_proc * self.dark_mod).clamp(0.008, 0.12)
        c_in_real = c_rock_real * (1.0 - wridge_t) + (c_rib * self.white_mod) * wridge_t
        c_in_real = c_in_real * (1.0 - throat_t) + c_crev_real * throat_t
        c_in_real = c_in_real * (1.0 - 0.92 * sunlip_t) + c_chalk_real * (0.92 * sunlip_t)

        # Normals + 32-dir HBAO + 11-ray soft shadows
        luma_grit = 0.299 * A_grit[:, 0:1] + 0.587 * A_grit[:, 1:2] + 0.114 * A_grit[:, 2:3]
        mdx = F.pad(luma_grit, (1, 1, 0, 0), mode="replicate")[..., 2:] - F.pad(luma_grit, (1, 1, 0, 0), mode="replicate")[..., :-2]
        mdy = F.pad(luma_grit, (0, 0, 1, 1), mode="replicate")[..., 2:, :] - F.pad(luma_grit, (0, 0, 1, 1), mode="replicate")[..., :-2, :]
        dz_fg_dx = (F.pad(z_t, (1, 1, 0, 0), mode="replicate")[..., 2:] - F.pad(z_t, (1, 1, 0, 0), mode="replicate")[..., :-2]) / (2.0 * px_mm)
        dz_fg_dy = (F.pad(z_t, (0, 0, 1, 1), mode="replicate")[..., 2:, :] - F.pad(z_t, (0, 0, 1, 1), mode="replicate")[..., :-2, :]) / (2.0 * px_mm)
        dz_bg_dx = (F.pad(z_peel_t, (1, 1, 0, 0), mode="replicate")[..., 2:] - F.pad(z_peel_t, (1, 1, 0, 0), mode="replicate")[..., :-2]) / (2.0 * px_mm)
        dz_bg_dy = (F.pad(z_peel_t, (0, 0, 1, 1), mode="replicate")[..., 2:, :] - F.pad(z_peel_t, (0, 0, 1, 1), mode="replicate")[..., :-2, :]) / (2.0 * px_mm)

        micro_bg = torch.where(speel_t > 0.2, 0.36, 0.16)
        nx_bg, ny_bg = -(dz_bg_dx + micro_bg * mdx), -(dz_bg_dy + micro_bg * mdy)
        nz_bg = torch.ones_like(nx_bg)
        inv_nbg = torch.rsqrt(nx_bg * nx_bg + ny_bg * ny_bg + nz_bg * nz_bg + 1e-8)
        nx_bg, ny_bg, nz_bg = nx_bg * inv_nbg, ny_bg * inv_nbg, nz_bg * inv_nbg

        dz_dx = torch.where(gt_t > 0.5, dz_fg_dx, dz_bg_dx)
        dz_dy = torch.where(gt_t > 0.5, dz_fg_dy, dz_bg_dy)
        micro_amp = torch.where(crater_t > 0.5, 0.55, torch.where(gt_t > 0.5, 0.68, micro_bg))
        nx, ny = -(dz_dx + micro_amp * mdx), -(dz_dy + micro_amp * mdy)
        nz = torch.ones_like(nx)
        inv_n = torch.rsqrt(nx * nx + ny * ny + nz * nz + 1e-8)
        nx, ny, nz = nx * inv_n, ny * inv_n, nz * inv_n

        sky_acc = torch.zeros_like(z_t)
        max_slope = torch.zeros_like(z_t)
        for kd in range(32):
            dx, dy = float(self.ao_dx[kd].item()), float(self.ao_dy[kd].item())
            max_slope.zero_()
            for r in self.ao_radii:
                rv = float(r.item())
                g_off = base_grid.clone()
                g_off[..., 0] += dx * rv * inv_w
                g_off[..., 1] += dy * rv * inv_h
                zs = F.grid_sample(z_t, g_off, mode="bilinear", padding_mode="border", align_corners=True)
                max_slope = torch.maximum(max_slope, (zs - z_t) / (rv * px_mm))
            sky_acc += 1.0 / (1.0 + 0.95 * max_slope * max_slope)
        sky_vis = (sky_acc / 32.0).clamp(0.03, 1.0)

        az0 = math.radians(spec["sun_azim_deg"])
        el0 = math.radians(spec["sun_elev_deg"] + 3.5)
        jitter_offs = [
            (0.0, 0.0), (-0.085, 0.0), (0.085, 0.0), (0.0, -0.075), (0.0, 0.075),
            (-0.155, -0.05), (0.155, 0.05), (-0.12, 0.09), (0.12, -0.09), (-0.05, -0.13), (0.05, 0.13),
        ]
        sun_vis_acc = torch.zeros_like(z_t)
        on_acc = torch.zeros_like(z_t)
        on_bg_acc = torch.zeros_like(z_t)
        flat_on_ref = 0.0
        for daz, delv in jitter_offs:
            az = az0 + daz
            el = max(math.radians(22.0), el0 + delv)
            lx, ly, lz = math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)
            tan_el = math.tan(el)
            dx_r, dy_r = math.cos(az), math.sin(az)
            occ = torch.zeros_like(z_t)
            for s in self.sun_steps:
                sv = float(s.item())
                d_mm = sv * px_mm
                gs = base_grid.clone()
                gs[..., 0] += dx_r * sv * inv_w
                gs[..., 1] += dy_r * sv * inv_h
                zh = F.grid_sample(z_t, gs, mode="bilinear", padding_mode="border", align_corners=True)
                wz = 0.045 + 0.115 * d_mm
                occ = torch.maximum(occ, ((zh - (z_t + d_mm * tan_el)) / wz + 0.48).clamp(0.0, 1.0))
            sun_vis_acc += (1.0 - 0.94 * occ).clamp(0.03, 1.0)
            on_acc += self._oren_nayar(nx, ny, nz, lx, ly, lz, roughness=0.50)
            on_bg_acc += self._oren_nayar(nx_bg, ny_bg, nz_bg, lx, ly, lz, roughness=0.50)
            flat_on_ref += float(self._oren_nayar(
                torch.zeros(1, device=dev), torch.zeros(1, device=dev), torch.ones(1, device=dev),
                lx, ly, lz, roughness=0.50
            ).item())

        norm_denom = max(flat_on_ref / len(jitter_offs), 0.20)
        sun_vis = sun_vis_acc / len(jitter_offs)
        on_raw = (on_acc / len(jitter_offs)) / norm_denom
        on_bg_term = ((on_bg_acc / len(jitter_offs)) / norm_denom).clamp(0.75, 1.25)
        max_on = torch.where((crater_t > 0.5) & (sunlip_t < 0.25), 1.16, 1.50)
        on_term = torch.minimum(on_raw, max_on)

        is_white_lip = (wbevel_t > 0.5) | (sunlip_t > 0.40)
        sun_vis_fg = torch.where(is_white_lip, sun_vis.clamp(min=0.96), sun_vis)
        on_term_fg = torch.where(is_white_lip, on_term.clamp(min=1.10), on_term)

        sun_w = 0.60
        sun_tint = torch.tensor([1.02, 1.00, 0.97], device=dev).view(1, 3, 1, 1)
        sky_tint = torch.tensor([0.95, 0.98, 1.04], device=dev).view(1, 3, 1, 1)
        vign = 1.0 - 0.035 * (gx * gx + gy * gy).view(1, 1, H, W)

        def _to_srgb_np(lin_t):
            return ((lin_t.clamp(0.0, 1.45) * vign).clamp(0.0, 1.0).pow(1.0 / 2.2) * 255.0)[0].permute(1, 2, 0).cpu().numpy()

        bg_illum = sun_w * on_bg_term * sun_tint + (1.0 - sun_w) * sky_tint
        rgb_bg_raw_np = _to_srgb_np(A_skin_raw * bg_illum)
        rgb_bg_grd_np = _to_srgb_np(A_skin_guarded * bg_illum)

        def _fg_np(c_in_tensor):
            cav = sky_vis + c_in_tensor * (1.0 - sky_vis) * torch.sqrt(sky_vis) * 0.34
            cav_fg = torch.where(is_white_lip, cav.clamp(min=0.95), cav)
            fg_lin = c_in_tensor * (sun_w * on_term_fg * sun_vis_fg * sun_tint + (1.0 - sun_w) * cav_fg * sky_tint)
            return _to_srgb_np(fg_lin)

        rgb_fg_proc_np = _fg_np(c_in_proc)
        rgb_fg_real_np = _fg_np(c_in_real)

        # Shared Bayer shot noise field (fixed seed so counterfactual difference is 100% noise-free!)
        rng_n = np.random.default_rng(spec["seed"] + 999)
        shot = rng_n.standard_normal((H, W, 3)).astype(np.float32)
        shot_bayer = 0.66 * cv2.GaussianBlur(shot, (3, 3), sigmaX=0.68) + 0.34 * shot

        # Also precompute signed distance fields for 4x continuous sub-pixel supersampling (`M2`)
        isl_b = geo["island_protect"]
        isl_sdf = distance_transform_edt(isl_b).astype(np.float32) - distance_transform_edt(~isl_b).astype(np.float32)

        return {
            "rgb_bg_raw": rgb_bg_raw_np,
            "rgb_bg_grd": rgb_bg_grd_np,
            "rgb_fg_proc": rgb_fg_proc_np,
            "rgb_fg_real": rgb_fg_real_np,
            "shot_bayer": shot_bayer,
            "isl_sdf": isl_sdf,
        }

    def render_variant(self, geo: dict, pre: dict, use_m1: bool, use_m2: bool, use_m3: bool) -> tuple:
        """
        Evaluates any combination of (M1, M2, M3):
          - use_m1: 4px outer-collar highlight guard + paired Counterfactual dI = I_cracked - I_clean GT lock
          - use_m2: 4x supersampled (4096x4096 -> 1024x1024) continuous sub-pixel area integration
          - use_m3: Real 12MP HR-GT empirical white-mortar & fissure micro-texture
        Returns: (rgb_out_u8, gt_final_u8, dY_float32)
        """
        bg_pre = pre["rgb_bg_grd"] if use_m1 else pre["rgb_bg_raw"]
        fg_pre = pre["rgb_fg_real"] if use_m3 else pre["rgb_fg_proc"]
        shot_bayer = pre["shot_bayer"]
        psf_1x = lambda arr: 0.88 * cv2.GaussianBlur(arr, (0, 0), sigmaX=0.45) + 0.12 * cv2.GaussianBlur(arr, (0, 0), sigmaX=0.90)

        # Clean uncracked counterfactual reference (through identical optical path & noise!)
        if not use_m2:
            # --- 1x (1024x1024) Optical Pipeline ---
            gt_init = geo["gt_mask"].copy()
            m_bool = gt_init > 127
            # Dilate fg_pre 2px outward before masking so fg_pre has valid boundary extrapolation (no dark/grey seam!)
            fg_ext = cv2.dilate(fg_pre, np.ones((3, 3), np.uint8), iterations=1)
            fg_src = np.where(m_bool[..., None], fg_pre, fg_ext)
            raw_1x = np.where(m_bool[..., None], fg_src, bg_pre)

            rgb_clean_psf = psf_1x(bg_pre)
            rgb_crack_psf = psf_1x(raw_1x)
        else:
            # --- M2: True 4x Supersampled (4096x4096 -> 1024x1024) Sub-Pixel Area Integration ---
            # Tiled in 2x2 quadrants (512x512 -> 2048x2048 with 16px pad) for <200MB RAM & exact zero-seam MTF!
            rgb_clean_psf = np.zeros((1024, 1024, 3), dtype=np.float32)
            rgb_crack_psf = np.zeros((1024, 1024, 3), dtype=np.float32)
            cov_fg_1x = np.zeros((1024, 1024), dtype=np.float32)
            cov_wb_1x = np.zeros((1024, 1024), dtype=np.float32)

            fg_m0 = (geo["gt_mask"] > 127).astype(np.float32)
            fg_num = cv2.GaussianBlur(fg_pre * fg_m0[..., None], (0, 0), sigmaX=1.2)
            fg_den = np.maximum(cv2.GaussianBlur(fg_m0, (0, 0), sigmaX=1.2)[..., None], 1e-4)
            fg_extrap = np.where(fg_m0[..., None] > 0.5, fg_pre, fg_num / fg_den)

            pad = 16
            for ty in range(2):
                for tx in range(2):
                    y0, y1 = ty * 512, (ty + 1) * 512
                    x0, x1 = tx * 512, (tx + 1) * 512
                    py0, py1 = max(0, y0 - pad), min(1024, y1 + pad)
                    px0, px1 = max(0, x0 - pad), min(1024, x1 + pad)
                    sh, sw = (py1 - py0) * 4, (px1 - px0) * 4

                    # Continuous 4x sub-pixel SDF reconstruction!
                    csdf_4x = cv2.resize(geo["core_sdf"][py0:py1, px0:px1] * 4.0, (sw, sh), interpolation=cv2.INTER_CUBIC)
                    breach_4x = cv2.resize(geo["bevel_reach"][py0:py1, px0:px1] * 4.0, (sw, sh), interpolation=cv2.INTER_CUBIC)
                    isdf_4x = cv2.resize(pre["isl_sdf"][py0:py1, px0:px1] * 4.0, (sw, sh), interpolation=cv2.INTER_CUBIC)
                    sunlip_4x = cv2.resize(geo["sunlit_lip_w"][py0:py1, px0:px1], (sw, sh), interpolation=cv2.INTER_CUBIC)

                    isl_4x = isdf_4x > 0.0
                    core_4x = (csdf_4x > 0.0) & (~isl_4x)
                    wb_4x = (~core_4x) & (~isl_4x) & ((-csdf_4x) <= breach_4x) & (breach_4x >= 4.2)

                    crat_u8 = np.zeros((sh, sw), dtype=np.uint8)
                    for c_poly, _ in geo["crater_jobs"]:
                        p4 = ((c_poly - np.array([[px0, py0]], dtype=np.float32)) * 4.0).round().astype(np.int32)
                        cv2.fillPoly(crat_u8, [p4], 255)
                    crat_4x = (crat_u8 > 0) & (~isl_4x)
                    fg_4x = (core_4x | wb_4x | crat_4x)
                    wb_all_4x = wb_4x | (fg_4x & (sunlip_4x > 0.42))

                    bg_4x = cv2.resize(bg_pre[py0:py1, px0:px1], (sw, sh), interpolation=cv2.INTER_CUBIC)
                    fg_up = cv2.resize(fg_extrap[py0:py1, px0:px1], (sw, sh), interpolation=cv2.INTER_CUBIC)
                    comp_4x = np.where(fg_4x[..., None], fg_up, bg_4x)

                    # Sub-pixel camera lens MTF (0.45px * 4 = 1.80 sub-pixels!) + exact 4x4 INTER_AREA sensor integration
                    bg_blur_4x = 0.88 * cv2.GaussianBlur(bg_4x, (0, 0), sigmaX=1.80) + 0.12 * cv2.GaussianBlur(bg_4x, (0, 0), sigmaX=3.60)
                    cp_blur_4x = 0.88 * cv2.GaussianBlur(comp_4x, (0, 0), sigmaX=1.80) + 0.12 * cv2.GaussianBlur(comp_4x, (0, 0), sigmaX=3.60)

                    bg_1x_p = cv2.resize(bg_blur_4x, (px1 - px0, py1 - py0), interpolation=cv2.INTER_AREA)
                    cp_1x_p = cv2.resize(cp_blur_4x, (px1 - px0, py1 - py0), interpolation=cv2.INTER_AREA)
                    cf_1x_p = cv2.resize(fg_4x.astype(np.float32), (px1 - px0, py1 - py0), interpolation=cv2.INTER_AREA)
                    cw_1x_p = cv2.resize(wb_all_4x.astype(np.float32), (px1 - px0, py1 - py0), interpolation=cv2.INTER_AREA)

                    oy0, oy1 = y0 - py0, y0 - py0 + 512
                    ox0, ox1 = x0 - px0, x0 - px0 + 512
                    rgb_clean_psf[y0:y1, x0:x1] = bg_1x_p[oy0:oy1, ox0:ox1]
                    rgb_crack_psf[y0:y1, x0:x1] = cp_1x_p[oy0:oy1, ox0:ox1]
                    cov_fg_1x[y0:y1, x0:x1] = cf_1x_p[oy0:oy1, ox0:ox1]
                    cov_wb_1x[y0:y1, x0:x1] = cw_1x_p[oy0:oy1, ox0:ox1]

            # Sub-pixel area coverage GT (conservative on white bevel >= 12%, standard >= 32% on dark crack)
            gt_cov = ((cov_wb_1x >= 0.12) | (cov_fg_1x >= 0.32)) & (~geo["island_protect"])
            gt_init = gt_cov.astype(np.uint8) * 255
            cnts, hier = cv2.findContours(gt_init, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            if hier is not None:
                for ci, cnt in enumerate(cnts):
                    if hier[0][ci][3] != -1 and cv2.contourArea(cnt) < 90:
                        cv2.drawContours(gt_init, [cnt], -1, 255, thickness=-1)

        # Shared continuous sensor noise on both clean & cracked renders
        noise_clean = np.sqrt(0.012 * np.maximum(rgb_clean_psf, 10.0) + 0.80)
        noise_crack = np.sqrt(0.012 * np.maximum(rgb_crack_psf, 10.0) + 0.80)
        rgb_clean_u8 = np.clip(rgb_clean_psf + shot_bayer * noise_clean, 0.0, 255.0).round().astype(np.uint8)
        rgb_crack_u8 = np.clip(rgb_crack_psf + shot_bayer * noise_crack, 0.0, 255.0).round().astype(np.uint8)

        y_clean = cv2.cvtColor(rgb_clean_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
        y_crack = cv2.cvtColor(rgb_crack_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
        dY = y_crack - y_clean

        if use_m1:
            gt_final = lock_gt_counterfactual_dI(
                dY=dY,
                gt_init_u8=gt_init,
                z_mm=geo["z_mm"],
                crater_mask=geo["crater_mask"],
                slight_peel_mask=geo["slight_peel_mask"],
                island_protect=geo["island_protect"],
            )
        else:
            gt_final = gt_init

        return rgb_crack_u8, gt_final, dY


def render_real_tps_cutmix_suite(hr_gt_clean: np.ndarray, hr_gt_mask: np.ndarray, slab_rgb: np.ndarray, seed: int = 2026):
    """
    Bonus Real-Photo Cut-Mix Verification (Pure M3 Cut-Mix vs M1+M2+M3 Cut-Mix):
    Elastically warps a real 1024x1024 region of `hr_gt.png` onto a fresh quilted concrete slab
    via smooth B-spline displacement + intrinsic luminance-ratio blending.
    """
    H_h, W_h = hr_gt_mask.shape[:2]
    # Find richest 1024x1024 window inside hr_gt containing real cracks + white rims + blue islands
    win = 1024
    if H_h >= win and W_h >= win:
        best_s, by0, bx0 = -1, 0, 0
        for y0 in range(0, H_h - win + 1, max(64, (H_h - win) // 6 + 1)):
            for x0 in range(0, W_h - win + 1, max(64, (W_h - win) // 6 + 1)):
                s = int((hr_gt_mask[y0:y0 + win, x0:x0 + win] > 127).sum())
                if s > best_s:
                    best_s, by0, bx0 = s, y0, x0
        src_rgb = hr_gt_clean[by0:by0 + win, bx0:bx0 + win].copy()
        src_msk = hr_gt_mask[by0:by0 + win, bx0:bx0 + win].copy()
    else:
        src_rgb = cv2.resize(hr_gt_clean, (win, win), interpolation=cv2.INTER_CUBIC)
        src_msk = (cv2.resize(hr_gt_mask, (win, win), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8) * 255

    # Compute smooth uncracked illumination of src_rgb by inpainting dilated crack mask
    dil_m = cv2.dilate((src_msk > 127).astype(np.uint8) * 255, np.ones((15, 15), np.uint8), iterations=1)
    src_bg_est = cv2.inpaint(src_rgb, dil_m, 9, cv2.INPAINT_TELEA).astype(np.float32)
    src_bg_low = cv2.GaussianBlur(src_bg_est, (0, 0), sigmaX=20.0) + 1.0
    ratio_real = np.clip((src_rgb.astype(np.float32) + 1.0) / src_bg_low, 0.04, 1.48)

    # Smooth 2D elastic warp field (+/- 24px gentle S-curve bend)
    rng = np.random.default_rng(seed)
    dx_coarse = rng.uniform(-22.0, 22.0, (5, 5)).astype(np.float32)
    dy_coarse = rng.uniform(-22.0, 22.0, (5, 5)).astype(np.float32)
    dx_coarse[0, :] = dx_coarse[-1, :] = dx_coarse[:, 0] = dx_coarse[:, -1] = 0.0
    dy_coarse[0, :] = dy_coarse[-1, :] = dy_coarse[:, 0] = dy_coarse[:, -1] = 0.0

    yy, xx = np.mgrid[0:win, 0:win].astype(np.float32)
    dx_1x = cv2.resize(dx_coarse, (win, win), interpolation=cv2.INTER_CUBIC)
    dy_1x = cv2.resize(dy_coarse, (win, win), interpolation=cv2.INTER_CUBIC)
    map_x = (xx + dx_1x).astype(np.float32)
    map_y = (yy + dy_1x).astype(np.float32)

    base_slab = slab_rgb[:win, :win].astype(np.float32)

    # 1) Pure M3 Cut-Mix (1x warp, no M1 guard / counterfactual lock)
    rat_w1 = cv2.remap(ratio_real, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    msk_w1 = cv2.remap((src_msk > 127).astype(np.float32), map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) > 0.5
    d_out1 = distance_transform_edt(~msk_w1).astype(np.float32)
    w_blend1 = np.where(d_out1 <= 2.5, 1.0, np.exp(-0.5 * (((d_out1 - 2.5) / 7.5) ** 2)))[..., None]
    out_m3 = np.clip(base_slab * ((1.0 - w_blend1) + w_blend1 * rat_w1), 0.0, 255.0).round().astype(np.uint8)
    gt_m3 = msk_w1.astype(np.uint8) * 255

    # 2) M1+M2+M3 Cut-Mix (4x supersampled warp + 4px outer highlight guard + Counterfactual dI GT lock!)
    slab_low = cv2.GaussianBlur(base_slab, (0, 0), sigmaX=14.0)
    w_col = (np.clip((5.2 - d_out1) / 2.2, 0.0, 1.0) * (~msk_w1).astype(np.float32))[..., None]
    slab_grd = np.where((base_slab > slab_low + 4.0) & (w_col > 0), base_slab * (1.0 - w_col) + (slab_low + 3.0) * w_col, base_slab)

    # 4x supersampled remap around crack bounding band
    rat_4x = cv2.resize(ratio_real, (win * 2, win * 2), interpolation=cv2.INTER_CUBIC)
    msk_sdf = distance_transform_edt(src_msk > 127).astype(np.float32) - distance_transform_edt(src_msk <= 127).astype(np.float32)
    sdf_2x = cv2.resize(msk_sdf * 2.0, (win * 2, win * 2), interpolation=cv2.INTER_CUBIC)
    yy2, xx2 = np.mgrid[0:win * 2, 0:win * 2].astype(np.float32)
    mx2 = xx2 + cv2.resize(dx_1x * 2.0, (win * 2, win * 2), interpolation=cv2.INTER_CUBIC)
    my2 = yy2 + cv2.resize(dy_1x * 2.0, (win * 2, win * 2), interpolation=cv2.INTER_CUBIC)
    rat_w2 = cv2.remap(rat_4x, mx2, my2, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    msk_w2 = cv2.remap(sdf_2x, mx2, my2, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT) > 0.0
    rat_w_1x = cv2.resize(rat_w2, (win, win), interpolation=cv2.INTER_AREA)
    cov_w_1x = cv2.resize(msk_w2.astype(np.float32), (win, win), interpolation=cv2.INTER_AREA)
    msk_init = cov_w_1x >= 0.30
    d_out2 = distance_transform_edt(~msk_init).astype(np.float32)
    w_blend2 = np.where(d_out2 <= 2.5, 1.0, np.exp(-0.5 * (((d_out2 - 2.5) / 7.5) ** 2)))[..., None]
    out_m123 = np.clip(slab_grd * ((1.0 - w_blend2) + w_blend2 * rat_w_1x), 0.0, 255.0).round().astype(np.uint8)
    slab_clean_u8 = np.clip(slab_grd, 0.0, 255.0).round().astype(np.uint8)
    dY_cm = cv2.cvtColor(out_m123, cv2.COLOR_RGB2GRAY).astype(np.float32) - cv2.cvtColor(slab_clean_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gt_m123 = lock_gt_counterfactual_dI(
        dY=dY_cm,
        gt_init_u8=(msk_init.astype(np.uint8) * 255),
        z_mm=np.where(msk_init, -1.5, 0.0).astype(np.float32),
        crater_mask=np.zeros((win, win), np.float32),
        slight_peel_mask=np.zeros((win, win), np.float32),
        island_protect=np.zeros((win, win), dtype=bool),
    )
    return (out_m3, gt_m3), (out_m123, gt_m123, dY_cm)


def colorize_dY_heatmap(dY: np.ndarray) -> np.ndarray:
    """Visualizes Counterfactual dY = I_cracked - I_clean: Blue=Darkened(<-6), Grey=Unchanged(|dY|<3), Gold/White=Whitened(>+3)!"""
    H, W = dY.shape
    vis = np.full((H, W, 3), 128, dtype=np.uint8)
    # Darkened (crack/shadow) -> Deep Indigo/Cyan
    neg = np.clip(-dY / 60.0, 0.0, 1.0)
    pos = np.clip(dY / 35.0, 0.0, 1.0)
    r = np.where(dY >= 2.8, 180 + 75 * pos, np.where(dY <= -5.0, 128 * (1.0 - neg), 128))
    g = np.where(dY >= 2.8, 165 + 90 * pos, np.where(dY <= -5.0, 128 * (1.0 - 0.65 * neg), 128))
    b = np.where(dY >= 2.8, 60 + 180 * pos, np.where(dY <= -5.0, 128 + 127 * neg, 128))
    vis[:, :, 0] = np.clip(r, 0, 255).astype(np.uint8)
    vis[:, :, 1] = np.clip(g, 0, 255).astype(np.uint8)
    vis[:, :, 2] = np.clip(b, 0, 255).astype(np.uint8)
    return vis


def make_10x_ablation_row(rgb: np.ndarray, vis_1px: np.ndarray, dY: np.ndarray, cx: int, cy: int, label: str, metrics: dict) -> np.ndarray:
    """Exact 10x INTER_NEAREST integer pixel grid (38x38 -> 380x380): [Raw 10x | 1px GT 10x | Counterfactual dY 10x]."""
    half = 19  # 38 * 10 = 380 exact integer pixels!
    x0 = int(np.clip(cx - half, 0, rgb.shape[1] - 2 * half))
    y0 = int(np.clip(cy - half, 0, rgb.shape[0] - 2 * half))
    p_raw = cv2.resize(rgb[y0:y0 + 2 * half, x0:x0 + 2 * half], (380, 380), interpolation=cv2.INTER_NEAREST)
    p_vis = cv2.resize(vis_1px[y0:y0 + 2 * half, x0:x0 + 2 * half], (380, 380), interpolation=cv2.INTER_NEAREST)
    p_dy = cv2.resize(colorize_dY_heatmap(dY[y0:y0 + 2 * half, x0:x0 + 2 * half]), (380, 380), interpolation=cv2.INTER_NEAREST)

    bar = np.full((380, 4, 3), (255, 215, 0), dtype=np.uint8)
    row = np.hstack([p_raw, bar, p_vis, bar, p_dy])
    hdr = np.full((36, row.shape[1], 3), (24, 26, 32), dtype=np.uint8)
    txt = (
        f"{label}  |  out2>=198: {metrics['out2_white_ge198_px']}px  "
        f"red>=198: {metrics['red1px_white_ge198_px']}px  "
        f"missWhite(dY>=3.5): {metrics['missed_white_dY_ge3p5_px']}px  "
        f"falseGrey: {metrics['false_grey_in1_dY_lt3_px']}px"
    )
    cv2.putText(hdr, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 240, 180), 1, cv2.LINE_AA)
    return np.vstack([hdr, row])


def make_2x_closeup_row(rgb: np.ndarray, vis_1px: np.ndarray, cx: int, cy: int, label: str) -> np.ndarray:
    """Exact 2x INTER_NEAREST integer pixel closeup (320x320 -> 640x640): ZERO non-integer interpolation blur!"""
    half = 160
    x0 = int(np.clip(cx - half, 0, rgb.shape[1] - 2 * half))
    y0 = int(np.clip(cy - half, 0, rgb.shape[0] - 2 * half))
    p_raw = cv2.resize(rgb[y0:y0 + 2 * half, x0:x0 + 2 * half], (640, 640), interpolation=cv2.INTER_NEAREST)
    p_vis = cv2.resize(vis_1px[y0:y0 + 2 * half, x0:x0 + 2 * half], (640, 640), interpolation=cv2.INTER_NEAREST)
    bar = np.full((640, 6, 3), (255, 215, 0), dtype=np.uint8)
    row = np.hstack([p_raw, bar, p_vis])
    hdr = np.full((38, row.shape[1], 3), (24, 26, 32), dtype=np.uint8)
    cv2.putText(hdr, f"{label}  [EXACT 2X INTER_NEAREST: Raw | 1px GT]", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 2, cv2.LINE_AA)
    return np.vstack([hdr, row])


def main():
    t_start = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    hw_str = torch.cuda.get_device_name(0) if device.type == "cuda" else f"Kaggle-CPU ({os.cpu_count()} vCPUs)"
    print(f"=== [7-COMBINATION FULL FACTORIAL GT ABLATION (M1, M2, M3, M12, M13, M23, M123)] HW={hw_str} | {now_cst_str()} ===", flush=True)

    in_dir = resolve_input_dir()
    target_rgb = cv2.cvtColor(cv2.imread(os.path.join(in_dir, "target_task.png"), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    hr_test_rgb = cv2.cvtColor(cv2.imread(os.path.join(in_dir, "hr_test.png"), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    hr_gt_clean, hr_gt_mask = extract_clean_real_gt(os.path.join(in_dir, "hr_gt.png"))

    slabs_1280, _ = build_calibrated_concrete_slabs(target_rgb, hr_gt_clean, hr_gt_mask, hr_test_rgb, n_slabs=6, out_res=1280)
    white_mod, dark_mod = build_real_empirical_texture_bank(hr_gt_clean, hr_gt_mask, seed=2026)
    renderer = FactorialAblationRenderer(slabs_1280, white_mod, dark_mod, device)

    # Benchmark on BOTH key user-audited scenes:
    #   Scene A: `04_diagonal_scallop_stone_watermark` (exact `(394, 618)` curved white-rim corner from `media_78539f50.png`!)
    #   Scene B: `05_horizontal_escarpment_twin_stones` (exact horizontal crack + crater + twin `#0000FF` stones from `media_e7fde2e4.png`!)
    bench_scenes = [
        ("sceneA_04", SPECIMEN_SPECS[3], 3, (394, 618)),
        ("sceneB_05", SPECIMEN_SPECS[4], 4, None),
    ]

    all_reports = {}
    for s_tag, spec, slab_idx, fixed_spot in bench_scenes:
        t_sc = time.time()
        geo = build_fracture_specimen(spec, N=1024)
        pre = renderer.precompute_scene_fields(geo, slab_idx=slab_idx)
        spot_xy = fixed_spot if fixed_spot is not None else geo["bevel_center"]
        print(f"[{s_tag}] Precomputed 3D fracture & lighting in {time.time()-t_sc:.2f}s | audit_spot={spot_xy}", flush=True)

        rows_10x = []
        rows_2x = []
        scene_recs = []

        for cid, m1, m2, m3, label in ABLATION_CONFIGS:
            t_v = time.time()
            rgb_u8, gt_u8, dY = renderer.render_variant(geo, pre, use_m1=m1, use_m2=m2, use_m3=m3)
            vis_1px, _, _, _, _ = draw_v7_1px_rings(rgb_u8, gt_u8)
            metrics = compute_detailed_gt_metrics(rgb_u8, gt_u8, dY, geo["crater_mask"])
            metrics["elapsed_sec"] = round(time.time() - t_v, 2)

            r10 = make_10x_ablation_row(rgb_u8, vis_1px, dY, spot_xy[0], spot_xy[1], label, metrics)
            r2 = make_2x_closeup_row(rgb_u8, vis_1px, geo["crater_center"][0], geo["crater_center"][1], label)
            rows_10x.append(r10)
            rows_2x.append(r2)

            # Save individual 2x closeup & 10x proof for each of the 7 variants on Scene A so every variant can be inspected cleanly!
            if s_tag == "sceneA_04":
                cv2.imwrite(os.path.join(WORK_DIR, f"ab7_{cid}_pix10x.png"), cv2.cvtColor(r10, cv2.COLOR_RGB2BGR))
                cv2.imwrite(os.path.join(WORK_DIR, f"ab7_{cid}_closeup2x.png"), cv2.cvtColor(r2, cv2.COLOR_RGB2BGR))
                cv2.imwrite(os.path.join(WORK_DIR, f"ab7_{cid}_vis_1px.png"), cv2.cvtColor(vis_1px, cv2.COLOR_RGB2BGR))
                cv2.imwrite(os.path.join(WORK_DIR, f"ab7_{cid}_raw.png"), cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))

            rec = {"combo_id": cid, "M1_dI": m1, "M2_4x": m2, "M3_real": m3, "label": label, "metrics": metrics}
            scene_recs.append(rec)
            print(f"  [{s_tag} | {cid}] {metrics['elapsed_sec']}s | {json.dumps(metrics)}", flush=True)

        cv2.imwrite(os.path.join(WORK_DIR, f"ab7_{s_tag}_all7_pix10x.png"), cv2.cvtColor(np.vstack(rows_10x), cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(WORK_DIR, f"ab7_{s_tag}_all7_closeup2x.png"), cv2.cvtColor(np.vstack(rows_2x), cv2.COLOR_RGB2BGR))
        all_reports[s_tag] = scene_recs

    # Bonus Real HR-GT Elastic TPS Cut-Mix Comparison (`Pure M3 CutMix` vs `M1+M2+M3 CutMix`)
    (cm_m3_rgb, cm_m3_gt), (cm_123_rgb, cm_123_gt, cm_123_dY) = render_real_tps_cutmix_suite(hr_gt_clean, hr_gt_mask, slabs_1280[1], seed=2026)
    cm_m3_vis, _, _, _, _ = draw_v7_1px_rings(cm_m3_rgb, cm_m3_gt)
    cm_123_vis, _, _, _, _ = draw_v7_1px_rings(cm_123_rgb, cm_123_gt)
    # Pick a bright white-rim pixel on cm_123_gt boundary for 10x zoom
    cm_in1 = (cm_123_gt > 127) & (cv2.erode((cm_123_gt > 127).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
    cm_gray = cv2.cvtColor(cm_123_rgb, cv2.COLOR_RGB2GRAY)
    cands_cm = np.argwhere(cm_in1 & (cm_gray >= 200))
    cy_cm, cx_cm = cands_cm[len(cands_cm) // 2] if len(cands_cm) > 0 else (512, 512)
    m_cm3 = compute_detailed_gt_metrics(cm_m3_rgb, cm_m3_gt, cm_123_dY, np.zeros((1024, 1024), np.float32))
    m_cm123 = compute_detailed_gt_metrics(cm_123_rgb, cm_123_gt, cm_123_dY, np.zeros((1024, 1024), np.float32))
    cm_card = np.vstack([
        make_10x_ablation_row(cm_m3_rgb, cm_m3_vis, cm_123_dY, int(cx_cm), int(cy_cm), "Real Cut-Mix (M3 Only: 1x Warp)", m_cm3),
        make_10x_ablation_row(cm_123_rgb, cm_123_vis, cm_123_dY, int(cx_cm), int(cy_cm), "Real Cut-Mix (M1+M2+M3: 4x + Guard + dI Lock)", m_cm123),
    ])
    cv2.imwrite(os.path.join(WORK_DIR, "ab7_real_cutmix_10x.png"), cv2.cvtColor(cm_card, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(WORK_DIR, "ab7_real_cutmix_m123_vis.png"), cv2.cvtColor(cm_123_vis, cv2.COLOR_RGB2BGR))
    all_reports["real_tps_cutmix"] = {"M3_only": m_cm3, "M1_M2_M3": m_cm123}

    summary = {
        "experiment": "7-Combination Full Factorial GT Synthesis Ablation (M1, M2, M3, M12, M13, M23, M123)",
        "hardware": hw_str,
        "total_wall_sec": round(time.time() - t_start, 2),
        "results": all_reports,
        "finished_cst": now_cst_str(),
    }
    with open(os.path.join(WORK_DIR, "ab7_factorial_report.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n=== 7-COMBINATION ABLATION COMPLETE ===\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
