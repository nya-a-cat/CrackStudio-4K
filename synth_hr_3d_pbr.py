"""
Native 4032x3024 (0.05-0.11 mm/px) GPU-Accelerated True-3D PBR Concrete Crack & Spalling Synthesizer.

Synthesizes lossless uncompressed multi-scale 3D concrete fracture pairs directly on native 12MP
real crack-free concrete slabs from 4032x3024 PNGs, faithfully reproducing all physical & GT rules:
  1. Steep unchipped upper cliff edges (razor-sharp 0-px halo drop-off -> zero red bloating)
  2. Localized sharp-step bright-white/cream sunlit chipped mortar bevels (GT = 1)
  3. Elongated & oval Voronoi spall clusters with 3-8 rigidly sunk/tilted intact concrete islands
     (GT = 0 blue loops) bounded by 3-24 px dark channels & stepped outer fracture cliffs (GT = 1),
     plus concave rough fractured concrete spall craters (GT = 1)
  4. Dendritic 2-8 px branching secondary hairline crack networks (both attached to main cracks
     and standalone hairline-only tiles!)
  5. Real 12MP negative distractors (dry grass corners, 3D air-void pits, straight trowel scratches,
     white paint flecks, and curved white hairs/fibers crossing islands & cracks: GT = 0).
"""
import math
import os
import time
import zipfile

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F


def load_hr_texture_bank(
    test_png: str = "/content/hr_test.png",
    gt_png: str = "/content/hr_gt.png",
):
    """Load real uncompressed 4032x3024 crack-free concrete slabs and real dry-grass corner."""
    if not os.path.exists(test_png):
        test_png = os.environ.get("SLAB_BANK_IMG", "./slab_sample.png")
    if not os.path.exists(gt_png):
        gt_png = os.environ.get("SLAB_BANK_GT", "./slab_gt.png")

    t_bgr = cv2.imread(test_png, cv2.IMREAD_COLOR)
    if t_bgr is None:
        raise FileNotFoundError(f"Missing {test_png}")
    t_rgb = cv2.cvtColor(t_bgr, cv2.COLOR_BGR2RGB)
    H, W = t_rgb.shape[:2]

    bank = [
        t_rgb[0 : int(0.44 * H), 0:W],                         # 4032 x 1330 clean upper slab
        t_rgb[int(0.76 * H) : H, int(0.46 * W) : int(0.90 * W)],  # 1774 x 726 lower-right slab + pit
    ]

    if os.path.exists(gt_png):
        g_bgr = cv2.imread(gt_png, cv2.IMREAD_COLOR)
        if g_bgr is not None:
            g_rgb = cv2.cvtColor(g_bgr, cv2.COLOR_BGR2RGB)
            gh, gw = g_rgb.shape[:2]
            bank.extend([
                g_rgb[0 : int(0.29 * gh), 0:gw],               # 4032 x 876 clean upper slab
                g_rgb[0 : int(0.62 * gh), 0 : int(0.29 * gw)], # 1169 x 1874 left slab + air-void pit
                g_rgb[int(0.57 * gh) : gh, int(0.62 * gw) : gw],  # 1532 x 1300 lower-right slab
            ])

    # Native 12MP real dry grass corner block (bottom-left of hr_test.png)
    grass_full = t_rgb[int(0.75 * H) : H, 0 : int(0.35 * W)].copy()  # ~1411 x 756
    grass_tight = t_rgb[int(0.82 * H) : H, 0 : int(0.32 * W)].copy()
    g_bg_mean = grass_tight[0:90, -240:].mean(axis=(0, 1)).astype(np.float32)
    diff = np.linalg.norm(grass_tight.astype(np.float32) - g_bg_mean[None, None, :], axis=2)
    hsv_g = cv2.cvtColor(grass_tight, cv2.COLOR_RGB2HSV).astype(np.float32)
    blade_w = np.clip((diff - 12.0) / 16.0 + (hsv_g[:, :, 1] - 22.0) / 18.0, 0.0, 1.0)
    blade_w = cv2.GaussianBlur(blade_w.astype(np.float32), (0, 0), sigmaX=2.0, sigmaY=2.0)
    gh, gw = grass_tight.shape[:2]
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    alpha_top = np.clip((yy - 16.0) / 80.0, 0.0, 1.0)
    alpha_right = np.clip((gw - 32.0 - xx) / 160.0, 0.0, 1.0)
    grass_alpha = np.clip(blade_w * alpha_top * alpha_right, 0.0, 1.0).astype(np.float32)

    print(f"Loaded {len(bank)} native 12MP concrete slabs ({W}x{H}) + grass corner ({grass_full.shape[1]}x{grass_full.shape[0]})")
    return bank, (grass_tight, grass_alpha, g_bg_mean, grass_full)


def sample_hr_canvas(bank, size: int, scale: float, rng: np.random.Generator) -> np.ndarray:
    """Sample a size x size real 12MP concrete canvas matching physical scale in [0.5, 1.0]."""
    patch = bank[int(rng.integers(0, len(bank)))]
    ph, pw = patch.shape[:2]
    # Physical crop size in native 4032x3024 pixels before resizing to `size`
    src_sz = int(round(size / max(scale, 0.45)))
    src_sz = min(src_sz, ph, pw)

    y0 = int(rng.integers(0, ph - src_sz + 1))
    x0 = int(rng.integers(0, pw - src_sz + 1))
    crop = patch[y0 : y0 + src_sz, x0 : x0 + src_sz]
    if src_sz != size:
        crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if src_sz > size else cv2.INTER_LINEAR)
    else:
        crop = crop.copy()

    if rng.random() < 0.5:
        crop = crop[:, ::-1]
    if rng.random() < 0.5:
        crop = crop[::-1, :]
    k_rot = int(rng.integers(0, 4))
    if k_rot:
        crop = np.rot90(crop, k_rot)
    canvas = np.ascontiguousarray(crop).astype(np.float32)

    # Smooth illumination gradient + brightness/WB jitter
    gy, gx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size) - 0.5
    grad_a = float(rng.uniform(-16.0, 16.0))
    grad_b = float(rng.uniform(-16.0, 16.0))
    gain = float(rng.uniform(0.90, 1.10))
    bias = float(rng.uniform(-8.0, 8.0))
    wb = rng.uniform(0.97, 1.03, size=(1, 1, 3)).astype(np.float32)
    canvas = canvas * gain * wb + bias + (grad_a * gx + grad_b * gy)[:, :, None]
    return np.clip(canvas, 0.0, 255.0).astype(np.float32)


def _midpoint_displace(p0, p1, n_iters: int = 6, roughness: float = 0.22, rng=None) -> np.ndarray:
    pts = np.array([p0, p1], dtype=np.float32)
    for it in range(n_iters):
        new_pts = [pts[0]]
        scale = roughness * (0.58 ** it)
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            d = b - a
            seg_len = float(np.hypot(d[0], d[1]))
            mid = 0.5 * (a + b)
            if seg_len > 1e-3:
                nx, ny = -d[1] / seg_len, d[0] / seg_len
                disp = float(rng.normal(0.0, scale * seg_len))
                mid = mid + np.array([nx * disp, ny * disp], dtype=np.float32)
            new_pts.append(mid)
            new_pts.append(b)
        pts = np.asarray(new_pts, dtype=np.float32)
    return pts


def _resample_polyline(pts: np.ndarray, step: float = 4.0) -> np.ndarray:
    diffs = np.diff(pts, axis=0)
    lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    total = float(cum[-1])
    if total < step:
        return pts
    s_grid = np.linspace(0.0, total, max(4, int(round(total / step)) + 1))
    xs = np.interp(s_grid, cum, pts[:, 0])
    ys = np.interp(s_grid, cum, pts[:, 1])
    return np.stack([xs, ys], axis=1).astype(np.float32)


def _smooth_noise_1d(n: int, sigma: float, rng) -> np.ndarray:
    arr = rng.normal(0.0, 1.0, size=(1, n)).astype(np.float32)
    sm = cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma, sigmaY=0.1)[0]
    return sm / max(float(sm.std()), 1e-6)


def _smooth_noise_2d(h: int, w: int, sigma: float, rng) -> np.ndarray:
    # Generate at coarser scale for large sigma so 768x768 noise stays ultra-fast
    if sigma >= 6.0:
        ds = 4
        arr = rng.normal(0.0, 1.0, size=(h // ds, w // ds)).astype(np.float32)
        sm = cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma / ds, sigmaY=sigma / ds)
        sm = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        arr = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
        sm = cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return sm / max(float(sm.std()), 1e-6)


def _pick_border_endpoints(size: int, rng):
    edge_a = int(rng.integers(0, 4))
    edge_b = (edge_a + int(rng.choice([1, 2, 3]))) % 4

    def _pt(edge):
        u = float(rng.uniform(0.12 * size, 0.88 * size))
        if edge == 0:
            return np.array([u, 0.0], dtype=np.float32)
        if edge == 1:
            return np.array([float(size - 1), u], dtype=np.float32)
        if edge == 2:
            return np.array([u, float(size - 1)], dtype=np.float32)
        return np.array([0.0, u], dtype=np.float32)

    p0, p1 = _pt(edge_a), _pt(edge_b)
    while np.hypot(*(p1 - p0)) < size * 0.60:
        edge_b = (edge_a + 2) % 4
        p1 = _pt(edge_b)
    return p0, p1


def _rasterize_variable_width_mask(size: int, pts: np.ndarray, half_widths: np.ndarray, rock_warp_x, rock_warp_y):
    """Fast OpenCV rasterization of variable-width jagged crack ribbon + internal distance transform."""
    mask = np.zeros((size, size), dtype=np.uint8)
    for i in range(len(pts) - 1):
        p0 = (int(round(pts[i, 0])), int(round(pts[i, 1])))
        p1 = (int(round(pts[i + 1, 0])), int(round(pts[i + 1, 1])))
        w_px = max(1, int(round(float(half_widths[i] + half_widths[i + 1]))))
        cv2.line(mask, p0, p1, 255, thickness=w_px, lineType=cv2.LINE_8)

    # Subtle smooth angular edge warp on wide ribbons (>= 4 px) — zero Swiss-cheese dots
    if float(half_widths.mean()) >= 3.0:
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        amp = min(1.5, 0.12 * float(half_widths.mean()))
        mx = np.clip(xx + amp * rock_warp_x, 0, size - 1).astype(np.float32)
        my = np.clip(yy + amp * rock_warp_y, 0, size - 1).astype(np.float32)
        mask = cv2.remap(mask, mx, my, interpolation=cv2.INTER_NEAREST)

    core = mask > 127
    if not core.any():
        return core, np.zeros((size, size), dtype=np.float32)
    dist_in = cv2.distanceTransform(core.astype(np.uint8), cv2.DIST_L2, 5)
    return core, dist_in


def _build_3d_geometry(
    size: int,
    px_mm: float,
    base_rgb: np.ndarray,
    rng: np.random.Generator,
    sun_azim: float,
    mode: str = "mixed",
):
    """Build metric 3D fracture heightfield z_mm and exact semantic masks at 0.05-0.11 mm/px.
    mode in {"mixed", "spall_heavy", "hairline_only", "hairline_branch"}.
    """
    base_gray = base_rgb.mean(axis=2)
    z_micro = 0.02 * np.clip((base_gray - cv2.GaussianBlur(base_gray, (0, 0), 3.0)) / 14.0, -1.5, 1.5)
    z_mm = z_micro.astype(np.float32)

    gt_mask = np.zeros((size, size), dtype=bool)
    main_core = np.zeros((size, size), dtype=bool)
    hair_mask = np.zeros((size, size), dtype=bool)
    bevel_mask = np.zeros((size, size), dtype=bool)
    bevel_frac = np.zeros((size, size), dtype=np.float32)
    island_mask = np.zeros((size, size), dtype=bool)
    spall_pit_mask = np.zeros((size, size), dtype=bool)
    groove_mask = np.zeros((size, size), dtype=bool)

    s_fac = 0.05 / px_mm  # 1.0 at native 4032x3024, 0.5 at 2016x1512
    n_warp_x = _smooth_noise_2d(size, size, sigma=24.0 * s_fac, rng=rng)
    n_warp_y = _smooth_noise_2d(size, size, sigma=24.0 * s_fac, rng=rng)
    n_edge_x = _smooth_noise_2d(size, size, sigma=9.0 * s_fac, rng=rng)
    n_edge_y = _smooth_noise_2d(size, size, sigma=9.0 * s_fac, rng=rng)
    n_scallop = _smooth_noise_2d(size, size, sigma=26.0 * s_fac, rng=rng)
    # Smooth rock-cleavage FBM (realistic concrete fracture faces, NOT bumpy gravel)
    rock_fbm = (
        0.35 * _smooth_noise_2d(size, size, sigma=max(2.0, 4.0 * s_fac), rng=rng)
        + 0.40 * _smooth_noise_2d(size, size, sigma=max(4.5, 10.0 * s_fac), rng=rng)
        + 0.25 * _smooth_noise_2d(size, size, sigma=max(9.0, 22.0 * s_fac), rng=rng)
    ).astype(np.float32)

    pts = None
    n_pts = 0

    # 1. Primary wide jagged concrete crack (skipped in hairline_only mode)
    if mode != "hairline_only":
        p0, p1 = _pick_border_endpoints(size, rng)
        raw_pts = _midpoint_displace(p0, p1, n_iters=6, roughness=float(rng.uniform(0.16, 0.26)), rng=rng)
        pts = _resample_polyline(raw_pts, step=max(3.0, 6.0 * s_fac))
        n_pts = len(pts)

        # Physical half-width in mm: 0.40..1.45 mm -> 8..29 px half-width (16..58 px full width at 4032!)
        hw_mm_base = float(rng.uniform(0.42, 1.35))
        hw_mm_amp = float(rng.uniform(0.14, 0.42))
        w_mod = _smooth_noise_1d(n_pts, sigma=max(4.0, n_pts * 0.08), rng=rng)
        w_jag = _smooth_noise_1d(n_pts, sigma=2.2, rng=rng)
        hw_px = np.clip((hw_mm_base + hw_mm_amp * w_mod + 0.10 * w_jag) / px_mm, 3.0 * s_fac, 38.0 * s_fac)

        main_core, dist_in = _rasterize_variable_width_mask(size, pts, hw_px, n_edge_x, n_edge_y)
        gt_mask |= main_core
        max_d = max(float(dist_in.max()), 3.0)
        u_in = np.clip(dist_in / (0.65 * max_d), 0.0, 1.0)
        wall_prof = np.clip(0.32 + 0.68 * (u_in ** 0.55), 0.0, 1.0)
        depth_mm = float(rng.uniform(2.2, 4.8))
        z_main = -depth_mm * wall_prof + 0.18 * rock_fbm * (0.25 + 0.75 * u_in)
        z_mm = np.where(main_core, np.minimum(z_mm, z_main), z_mm)

    # 2. Realistic Varied-Contrast Branching Secondary Hairline Crack Networks (1.5-5.5 px wide at 4032!)
    do_hair = mode in ("hairline_only", "hairline_branch") or (rng.random() < 0.72)
    if do_hair:
        n_roots = int(rng.integers(2, 5)) if mode in ("hairline_only", "hairline_branch") else int(rng.integers(1, 3))
        hair_seeds = []
        for r_idx in range(n_roots):
            if pts is not None and n_pts > 10 and (r_idx % 2 == 0 or mode != "hairline_only"):
                idx_s = int(rng.integers(max(3, n_pts // 6), max(4, (5 * n_pts) // 6)))
                start = pts[idx_s].copy()
                t_vec = pts[min(n_pts - 1, idx_s + 2)] - pts[max(0, idx_s - 2)]
                ang0 = float(np.arctan2(t_vec[1], t_vec[0]))
                sign = 1.0 if rng.random() < 0.5 else -1.0
                if rng.random() < 0.30:
                    start += np.array([-np.sin(ang0) * sign, np.cos(ang0) * sign], dtype=np.float32) * float(rng.uniform(6.0, 28.0) * s_fac)
                ang = ang0 + sign * float(rng.uniform(np.deg2rad(25), np.deg2rad(88)))
                blen = float(rng.uniform(180.0, 500.0) * s_fac)
                end = start + np.array([np.cos(ang) * blen, np.sin(ang) * blen], dtype=np.float32)
            else:
                start, end = _pick_border_endpoints(size, rng)

            b_pts = _resample_polyline(_midpoint_displace(start, end, n_iters=6, roughness=float(rng.uniform(0.20, 0.30)), rng=rng), step=max(2.5, 5.0 * s_fac))
            hair_seeds.append(b_pts)
            for _ in range(int(rng.integers(1, 3))):
                if len(b_pts) > 10:
                    bi = int(rng.integers(len(b_pts) // 5, (4 * len(b_pts)) // 5))
                    s2 = b_pts[bi].copy()
                    tv2 = b_pts[min(len(b_pts) - 1, bi + 2)] - b_pts[max(0, bi - 2)]
                    a2 = float(np.arctan2(tv2[1], tv2[0])) + (1.0 if rng.random() < 0.5 else -1.0) * float(rng.uniform(np.deg2rad(32), np.deg2rad(85)))
                    l2 = float(rng.uniform(90.0, 290.0) * s_fac)
                    e2 = s2 + np.array([np.cos(a2) * l2, np.sin(a2) * l2], dtype=np.float32)
                    hair_seeds.append(_resample_polyline(_midpoint_displace(s2, e2, n_iters=5, roughness=0.25, rng=rng), step=max(2.5, 4.5 * s_fac)))

        for h_pts in hair_seeds:
            nh = len(h_pts)
            # Varied width 0.04..0.14 mm -> 1.6..5.6 px full width at 4032x3024
            taper = np.linspace(1.0, float(rng.uniform(0.42, 0.78)), nh, dtype=np.float32)
            w_var = np.clip(1.0 + 0.28 * _smooth_noise_1d(nh, 3.0, rng), 0.55, 1.45)
            h_hw_mm = float(rng.uniform(0.038, 0.135)) * taper * w_var
            h_hw_px = np.clip(h_hw_mm / px_mm, 0.55, 3.2 * s_fac)
            h_core, h_din = _rasterize_variable_width_mask(size, h_pts, h_hw_px, n_edge_x, n_edge_y)
            hair_only = h_core & (~main_core)
            hair_mask |= hair_only
            gt_mask |= hair_only
            h_prof = np.clip(h_din / max(float(h_din.max()), 1.0), 0.15, 1.0)
            # Shallow realistic micro-crack depth (0.10..0.55 mm) with gentle along-crack modulation -> gray-black -25..-95, NOT Sharpie black!
            d_mod = np.clip(0.65 + 0.45 * _smooth_noise_2d(size, size, sigma=max(8.0, 20.0 * s_fac), rng=rng), 0.25, 1.25)
            h_depth = float(rng.uniform(0.11, 0.52)) * d_mod
            z_h = -h_depth * (0.35 + 0.65 * h_prof)
            z_mm = np.where(hair_only, np.minimum(z_mm, z_h), z_mm)

    # 3. Clean Polygonal Multi-Fragment Voronoi Spall Clusters (ZERO coral/lacework noise!)
    do_spall = (mode == "spall_heavy") or (mode != "hairline_only" and pts is not None and rng.random() < 0.72)
    if do_spall and pts is not None and n_pts > 16:
        n_pockets = 2 if (mode == "spall_heavy" and rng.random() < 0.40) else 1
        pocket_centers = []
        for p_idx in range(n_pockets):
            lo = int(0.18 * n_pts) if p_idx == 0 else int(0.55 * n_pts)
            hi = int(0.82 * n_pts) if n_pockets == 1 else (int(0.45 * n_pts) if p_idx == 0 else int(0.84 * n_pts))
            if hi <= lo + 2:
                continue
            ci = int(rng.integers(lo, hi))
            cx, cy = float(pts[ci, 0]), float(pts[ci, 1])
            if any(np.hypot(cx - ox, cy - oy) < 220 * s_fac for ox, oy in pocket_centers):
                continue
            pocket_centers.append((cx, cy))

            t_vec = pts[min(n_pts - 1, ci + 3)] - pts[max(0, ci - 3)]
            theta = float(np.arctan2(t_vec[1], t_vec[0])) + float(rng.uniform(-0.25, 0.25))

            elongated = rng.random() < 0.55
            if elongated:
                major = float(rng.uniform(10.0, 21.0)) / px_mm
                minor = float(rng.uniform(2.6, 5.6)) / px_mm
            else:
                major = float(rng.uniform(7.5, 16.5)) / px_mm
                minor = float(rng.uniform(4.0, 9.5)) / px_mm

            nx_p, ny_p = -np.sin(theta), np.cos(theta)
            cx += nx_p * float(rng.uniform(-0.28 * minor, 0.28 * minor))
            cy += ny_p * float(rng.uniform(-0.28 * minor, 0.28 * minor))

            pad = int(max(major, minor) + 28 * s_fac)
            bx0 = max(0, int(cx - pad))
            bx1 = min(size, int(cx + pad + 1))
            by0 = max(0, int(cy - pad))
            by1 = min(size, int(cy + pad + 1))
            if bx1 <= bx0 + 24 or by1 <= by0 + 24:
                continue

            yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
            dx, dy = xx - cx, yy - cy
            ct, st = np.cos(theta), np.sin(theta)
            u = dx * ct + dy * st
            v = -dx * st + dy * ct
            w_x = n_warp_x[by0:by1, bx0:bx1]
            w_y = n_warp_y[by0:by1, bx0:bx1]
            e_x = n_edge_x[by0:by1, bx0:bx1]
            e_y = n_edge_y[by0:by1, bx0:bx1]
            fbm_sub = rock_fbm[by0:by1, bx0:bx1]
            zmic_sub = z_micro[by0:by1, bx0:bx1]

            # Smooth low-frequency warp ONLY -> crisp closed polygonal spall perimeter (ZERO coral holes!)
            ell_r = np.hypot((u + 10.0 * s_fac * w_x) / major, (v + 8.0 * s_fac * w_y) / minor)
            pocket_reg = ell_r <= 1.0
            if int(pocket_reg.sum()) < int(1400 * s_fac * s_fac):
                continue

            n_cells = int(rng.integers(4, 9)) if elongated else int(rng.integers(3, 7))
            seeds = []
            min_sep = float(rng.uniform(2.5, 4.8)) / px_mm
            for _ in range(n_cells * 6):
                su = float(rng.uniform(-0.80 * major, 0.80 * major))
                sv = float(rng.uniform(-0.70 * minor, 0.70 * minor))
                if (su / major) ** 2 + (sv / minor) ** 2 <= 0.78:
                    sx = cx + su * ct - sv * st
                    sy = cy + su * st + sv * ct
                    if not seeds or min(np.hypot(sx - ox, sy - oy) for ox, oy in seeds) > min_sep:
                        seeds.append((sx, sy))
                if len(seeds) >= n_cells:
                    break
            if len(seeds) < 3:
                continue

            seeds_arr = np.asarray(seeds, dtype=np.float32)
            pts_warped = np.stack([xx + 8.0 * s_fac * e_x, yy + 8.0 * s_fac * e_y], axis=-1).reshape(-1, 2)
            dists, idxs = cKDTree(seeds_arr).query(pts_warped, k=2)
            d1 = dists[:, 0].reshape(by1 - by0, bx1 - bx0)
            d2 = dists[:, 1].reshape(by1 - by0, bx1 - bx0)
            cell_id = idxs[:, 0].reshape(by1 - by0, bx1 - bx0)

            edge_dist = 0.5 * (d2 - d1)
            # Clean exact Euclidean distance to pocket perimeter (zero Swiss-cheese speckles!)
            d_perim = cv2.distanceTransform(pocket_reg.astype(np.uint8), cv2.DIST_L2, 5)
            gw_in = float(rng.uniform(0.14, 0.55)) / px_mm
            gw_out = float(rng.uniform(0.10, 0.42)) / px_mm
            is_inner_groove = pocket_reg & (edge_dist <= gw_in)
            is_outer_arc = pocket_reg & (d_perim <= max(2.2, 2.0 * gw_out))
            is_groove = is_inner_groove | is_outer_arc

            pocket_z = z_mm[by0:by1, bx0:bx1]
            pocket_gt = gt_mask[by0:by1, bx0:bx1]
            pocket_isl = island_mask[by0:by1, bx0:bx1]
            pocket_main = main_core[by0:by1, bx0:bx1]
            pocket_pit = spall_pit_mask[by0:by1, bx0:bx1]
            pocket_grv = groove_mask[by0:by1, bx0:bx1]

            ang_w = float(rng.uniform(0.0, 2.0 * np.pi))
            wedge = np.clip(0.55 + 0.45 * ((u * np.cos(ang_w) + v * np.sin(ang_w)) / max(major, 1.0)), 0.25, 1.25)

            for cid, (sx, sy) in enumerate(seeds):
                cell_int = pocket_reg & (cell_id == cid) & (~is_groove)
                area = int(cell_int.sum())
                if area < int(450 * s_fac * s_fac):
                    is_groove |= pocket_reg & (cell_id == cid)
                    continue
                if rng.random() < 0.76:
                    # Detached intact 3D concrete island (GT = 0 inside -> crisp single-loop blue contour!)
                    sink = float(rng.uniform(0.18, 0.85))
                    tx = float(rng.uniform(-0.018, 0.018)) * px_mm
                    ty = float(rng.uniform(-0.018, 0.018)) * px_mm
                    z_isl = np.clip(-sink + tx * (xx - sx) + ty * (yy - sy), -1.2, 0.02) + zmic_sub
                    isl_only = cell_int & (~pocket_main)
                    pocket_isl[isl_only] = True
                    pocket_z[isl_only] = np.minimum(pocket_z[isl_only], z_isl[isl_only])
                else:
                    # Smoothly fractured concave concrete spall crater (GT = 1, like gt_hr_spall left!)
                    d_in = cv2.distanceTransform(cell_int.astype(np.uint8), cv2.DIST_L2, 5)
                    u_bowl = d_in / max(float(d_in.max()), 4.0)
                    pit_max_mm = float(rng.uniform(1.4, 3.4))
                    z_pit = -(pit_max_mm * (0.22 + 0.78 * (u_bowl ** 0.65)) * wedge) + 0.16 * fbm_sub * (0.3 + 0.7 * u_bowl)
                    pocket_z[cell_int] = np.minimum(pocket_z[cell_int], z_pit[cell_int])
                    pocket_gt[cell_int] = True
                    pocket_pit[cell_int] = True

            # Continuous clean V-chasms on Voronoi bounding channels
            d_in_g = float(rng.uniform(1.2, 3.2))
            d_out_g = float(rng.uniform(0.55, 2.0))
            prof_in = np.clip(1.0 - (np.clip(edge_dist / max(gw_in, 1.0), 0.0, 1.0) ** 1.4), 0.18, 1.0)
            prof_out = np.clip(1.0 - (np.clip(d_perim / max(2.0 * gw_out, 1.0), 0.0, 1.0) ** 1.4), 0.18, 1.0)
            z_g_in = -d_in_g * prof_in + 0.08 * fbm_sub * prof_in
            z_g_out = -d_out_g * prof_out + 0.06 * fbm_sub * prof_out
            pocket_z[is_inner_groove] = np.minimum(pocket_z[is_inner_groove], z_g_in[is_inner_groove])
            pocket_z[is_outer_arc] = np.minimum(pocket_z[is_outer_arc], z_g_out[is_outer_arc])
            pocket_gt[is_groove] = True
            pocket_grv[is_groove] = True

    # 4. Sunlit SHARP-STEP Bright White/Cream Chipped Bevels (biased toward sun-facing rim like gt_hr_mid!)
    wide_core = main_core | spall_pit_mask
    if wide_core.any():
        dist_to_wide = cv2.distanceTransform((~wide_core).astype(np.uint8), cv2.DIST_L2, 5)
        # Align bevel predominantly to sun-facing wall so sun actually illuminates the chipped mortar facet!
        # Outward normal of crack pointing OPPOSITE sun_azim faces INTO the sun!
        sun_facing_dir = (sun_azim + math.pi) if rng.random() < 0.78 else float(rng.uniform(0.0, 2.0 * np.pi))
        sun_facing_dir += float(rng.uniform(-0.65, 0.65))
        wc_sm = cv2.GaussianBlur(wide_core.astype(np.float32), (0, 0), sigmaX=max(4.0, 10.0 * s_fac))
        w_gx = cv2.Sobel(wc_sm, cv2.CV_32F, 1, 0, ksize=3)
        w_gy = cv2.Sobel(wc_sm, cv2.CV_32F, 0, 1, ksize=3)
        w_gn = np.sqrt(w_gx * w_gx + w_gy * w_gy) + 1e-6
        # Gradient of wide_core points INWARD into crack; so -grad points OUTWARD from crack
        out_align = (-w_gx * math.cos(sun_facing_dir) - w_gy * math.sin(sun_facing_dir)) / w_gn
        # Only grow bevel where out_align > 0.15 (keeps opposite unchipped cliff RAZOR-SHARP 0-px!)
        reach_mm = np.clip((0.55 * n_scallop + 0.95 * out_align - 0.10) * float(rng.uniform(0.50, 1.25)), 0.0, 1.55)
        bevel_reach_px = reach_mm / px_mm

        min_bev_px = max(2.5, 4.0 * s_fac)
        bevel_cand = (~gt_mask) & (~island_mask) & (dist_to_wide > 0.0) & (dist_to_wide <= bevel_reach_px) & (bevel_reach_px >= min_bev_px)
        nl_bv, lab_bv, st_bv, _ = cv2.connectedComponentsWithStats(bevel_cand.astype(np.uint8), connectivity=8)
        touch_bv = dist_to_wide <= max(2.0, 2.8 * s_fac)
        min_bv_area = int(max(16, 80 * s_fac * s_fac))
        for i in range(1, nl_bv):
            if st_bv[i, cv2.CC_STAT_AREA] >= min_bv_area:
                comp = lab_bv == i
                if (comp & touch_bv).any():
                    bevel_mask[comp] = True
        gt_mask |= bevel_mask

        bevel_frac = np.where(bevel_mask, np.clip(1.0 - dist_to_wide / np.maximum(bevel_reach_px, 1e-3), 0.0, 1.0), 0.0).astype(np.float32)
        # Shallow sunlit bevel slope with crisp outer step -> catches full sunlight & glows bright white-cream!
        step_mm = float(rng.uniform(0.10, 0.24))
        slope_mm = float(rng.uniform(0.22, 0.62))
        z_bevel = -(step_mm + slope_mm * (bevel_frac ** 1.15)) + 0.06 * rock_fbm * (0.4 + 0.6 * bevel_frac)
        z_mm = np.where(bevel_mask, np.minimum(z_mm, z_bevel), z_mm)

    thin_groove = (hair_mask | groove_mask) & (~bevel_mask) & (~spall_pit_mask)
    return z_mm, gt_mask, bevel_mask, bevel_frac, spall_pit_mask, thin_groove, rock_fbm


@torch.no_grad()
def _gpu_raytrace_render(
    base_rgb: np.ndarray,
    z_mm: np.ndarray,
    gt_mask: np.ndarray,
    bevel_mask: np.ndarray,
    bevel_frac: np.ndarray,
    spall_pit_mask: np.ndarray,
    thin_groove: np.ndarray,
    px_mm: float,
    sun_azim: float,
    rng: np.random.Generator,
    device: torch.device,
):
    """GPU-accelerated 3D ray-traced sun shadow + 8-azimuth HBAO + subsurface albedo + camera parallax."""
    H, W = z_mm.shape
    base_t = torch.from_numpy(base_rgb).to(device=device, dtype=torch.float32)  # (H, W, 3)
    z_t = torch.from_numpy(z_mm).to(device=device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    bevel_t = torch.from_numpy(bevel_mask).to(device=device)
    bfrac_t = torch.from_numpy(bevel_frac).to(device=device, dtype=torch.float32)
    pit_t = torch.from_numpy(spall_pit_mask).to(device=device)
    thin_t = torch.from_numpy(thin_groove).to(device=device)
    gt_t = torch.from_numpy(gt_mask.astype(np.float32)).to(device=device).unsqueeze(0).unsqueeze(0)

    # 1. Subsurface material albedo rho(x,y)
    grain = torch.randn((H, W, 1), device=device) * 4.0
    # Fresh exposed chipped mortar is bright warm-white/cream (like gt_hr_mid.png!)
    fresh_gain = float(rng.uniform(1.14, 1.30))
    fresh_shift = torch.tensor(
        [float(rng.uniform(16.0, 34.0)), float(rng.uniform(14.0, 30.0)), float(rng.uniform(8.0, 22.0))],
        device=device,
    ).view(1, 1, 3)
    fresh_rgb = (base_t * fresh_gain + fresh_shift + grain).clamp(35.0, 254.0)

    # Spall craters expose dusty fractured concrete grey
    pit_gain = float(rng.uniform(0.86, 1.00))
    pit_rgb = (base_t * pit_gain + grain * 1.2).clamp(26.0, 240.0)

    exp_w = torch.where(bevel_t, (0.55 + 0.45 * bfrac_t).clamp(0.0, 1.0), torch.zeros_like(bfrac_t)).unsqueeze(-1)
    rho = base_t * (1.0 - exp_w) + fresh_rgb * exp_w
    rho = torch.where(pit_t.unsqueeze(-1), pit_rgb, rho)

    # Realistic gray-dark cavity darkening on hairlines & Voronoi channels (NOT pitch-black ink!)
    groove_abs = float(rng.uniform(0.74, 0.94))
    rho = torch.where(thin_t.unsqueeze(-1), rho * groove_abs, rho)

    # Deep canyon dampness
    z2d = z_t[0, 0]
    deep_damp = torch.where(z2d < -1.8, (1.0 - ((-z2d - 1.8) / 3.5) * float(rng.uniform(0.14, 0.28))).clamp(0.66, 1.0), torch.ones_like(z2d))
    rho = (rho * deep_damp.unsqueeze(-1)).clamp(18.0, 254.0)

    # 2. Metric 3D Surface Normals N
    sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / (8.0 * px_mm)
    sy = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=device).view(1, 1, 3, 3) / (8.0 * px_mm)
    z_pad = F.pad(z_t, (1, 1, 1, 1), mode="replicate")
    dz_dx = F.conv2d(z_pad, sx)[0, 0]
    dz_dy = F.conv2d(z_pad, sy)[0, 0]
    nx, ny, nz = -dz_dx, -dz_dy, torch.ones_like(z2d)
    nlen = torch.sqrt(nx * nx + ny * ny + nz * nz + 1e-6)
    nx, ny, nz = nx / nlen, ny / nlen, nz / nlen

    # 3. Soft-Penumbra 3-Ray Directional Sun Ray-Marching (28 bilinear GPU steps)
    elev = float(rng.uniform(np.deg2rad(32.0), np.deg2rad(60.0)))
    azim = sun_azim
    lx, ly, lz = math.cos(elev) * math.cos(azim), math.cos(elev) * math.sin(azim), math.sin(elev)
    tan_elev = math.tan(elev)

    gy = torch.linspace(-1.0, 1.0, H, device=device)
    gx = torch.linspace(-1.0, 1.0, W, device=device)
    grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")
    dx_unit = 2.0 / max(W - 1, 1)
    dy_unit = 2.0 / max(H - 1, 1)

    step_mm = 0.16
    step_px = step_mm / px_mm
    s_sun = torch.zeros_like(z2d)
    for da in (-0.08, 0.0, 0.08):
        ca, sa = math.cos(azim + da), math.sin(azim + da)
        max_occ = torch.zeros_like(z2d)
        for k in range(1, 29):
            g_x = grid_x + (k * step_px * ca) * dx_unit
            g_y = grid_y + (k * step_px * sa) * dy_unit
            grid = torch.stack([g_x, g_y], dim=-1).unsqueeze(0)
            z_s = F.grid_sample(z_t, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]
            ray_z = z2d + (k * step_mm) * tan_elev
            occ = ((z_s - ray_z) / (0.05 + 0.015 * k)).clamp(0.0, 1.0)
            max_occ = torch.maximum(max_occ, occ)
        s_sun += 1.0 - max_occ
    s_sun /= 3.0

    # 4. 8-Azimuth Metric HBAO Sky Dome Visibility (radii in mm -> scale invariant!)
    sky_vis = torch.zeros_like(z2d)
    radii_mm = (0.10, 0.22, 0.45, 0.90, 1.75, 3.20, 5.60)
    for az_k in range(8):
        ang_k = az_k * (math.pi / 4.0)
        ca, sa = math.cos(ang_k), math.sin(ang_k)
        max_slope = torch.zeros_like(z2d)
        for r_mm in radii_mm:
            r_px = r_mm / px_mm
            grid = torch.stack([grid_x + (r_px * ca) * dx_unit, grid_y + (r_px * sa) * dy_unit], dim=-1).unsqueeze(0)
            z_s = F.grid_sample(z_t, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]
            slope = ((z_s - z2d) / r_mm).clamp(min=0.0)
            max_slope = torch.maximum(max_slope, slope)
        sky_vis += 1.0 / (1.0 + max_slope * max_slope)
    sky_vis /= 8.0

    cavity_scale = float(rng.uniform(2.2, 3.8))
    cavity_trap = torch.exp(z2d.clamp(max=0.0) / cavity_scale)
    sky_term = sky_vis * (0.24 + 0.76 * cavity_trap)

    # Single normalized physical shading equation
    w_sun = float(rng.uniform(0.55, 0.74))
    w_sky = 1.0 - w_sun
    e_flat = w_sun * lz + w_sky
    ndotl = (nx * lx + ny * ly + nz * lz).clamp(0.0, 1.0)
    e_pix = w_sun * s_sun * ndotl + w_sky * sky_term * (0.62 + 0.38 * nz)
    out_t = (rho * (e_pix / e_flat).unsqueeze(-1)).clamp(16.0, 254.0)

    # 5. Subtle Oblique 3D Camera Parallax on BOTH RGB & GT
    cam_tilt = float(rng.uniform(np.deg2rad(2.5), np.deg2rad(8.0)))
    cam_azim = float(rng.uniform(0.0, 2.0 * np.pi))
    disp_x = (z2d / px_mm) * math.tan(cam_tilt) * math.cos(cam_azim) * dx_unit
    disp_y = (z2d / px_mm) * math.tan(cam_tilt) * math.sin(cam_azim) * dy_unit
    p_grid = torch.stack([grid_x - disp_x, grid_y - disp_y], dim=-1).unsqueeze(0)

    rgb_bchw = out_t.permute(2, 0, 1).unsqueeze(0)
    rgb_warped = F.grid_sample(rgb_bchw, p_grid, mode="bilinear", padding_mode="border", align_corners=True)[0].permute(1, 2, 0)
    gt_warped = F.grid_sample(gt_t, p_grid, mode="nearest", padding_mode="border", align_corners=True)[0, 0] > 0.5

    return rgb_warped.cpu().numpy(), gt_warped.cpu().numpy(), (lx, ly, lz, w_sun, w_sky, e_flat)


def _add_distractors(
    out_rgb: np.ndarray,
    gt_mask: np.ndarray,
    grass_pack,
    px_mm: float,
    light_params,
    rng: np.random.Generator,
    is_pure_negative: bool = False,
):
    """Add real 12MP distractors (3D pits, straight trowel scratches, white hairs/fibers, real dry grass): GT = 0!"""
    size = out_rgb.shape[0]
    s_fac = 0.05 / px_mm
    lx, ly, lz, w_sun, w_sky, e_flat = light_params
    n_micro = _smooth_noise_2d(size, size, sigma=max(1.5, 3.0 * s_fac), rng=rng)

    # 1. 3D-shaded isolated air-void pits (GT strictly 0!)
    n_pits = int(rng.integers(2, 6)) if is_pure_negative else (int(rng.integers(1, 4)) if rng.random() < 0.55 else 0)
    for _ in range(n_pits):
        rad = float(rng.uniform(0.35, 1.45)) / px_mm
        pad = int(max(8, round(rad * 2.2)))
        if pad * 2 + 8 >= size:
            continue
        py = int(rng.integers(pad + 4, size - pad - 4))
        px = int(rng.integers(pad + 4, size - pad - 4))
        if gt_mask[py - pad : py + pad + 1, px - pad : px + pad + 1].any():
            continue
        yy_p, xx_p = np.mgrid[py - pad : py + pad + 1, px - pad : px + pad + 1].astype(np.float32)
        d_p = np.hypot(xx_p - px + 0.35 * rad * n_micro[py - pad : py + pad + 1, px - pad : px + pad + 1], yy_p - py)
        z_pit = -float(rng.uniform(0.6, 1.8)) * np.clip(1.0 - (d_p / max(rad, 1.0)) ** 2, 0.0, 1.0)
        gx_p = cv2.Sobel(z_pit, cv2.CV_32F, 1, 0, ksize=3) / (8.0 * px_mm)
        gy_p = cv2.Sobel(z_pit, cv2.CV_32F, 0, 1, ksize=3) / (8.0 * px_mm)
        nl_p = np.sqrt(gx_p * gx_p + gy_p * gy_p + 1.0)
        nd_p = np.clip((-gx_p * lx - gy_p * ly + lz) / nl_p, 0.0, 1.0)
        ao_p = np.exp(z_pit / 1.6)
        shad_p = np.clip((w_sun * nd_p + w_sky * ao_p) / e_flat, 0.22, 1.06)
        out_rgb[py - pad : py + pad + 1, px - pad : px + pad + 1] = np.clip(
            out_rgb[py - pad : py + pad + 1, px - pad : px + pad + 1] * shad_p[:, :, None], 18.0, 253.0
        )

    # 2. Curved thin bright white hair/fiber crossing cracks & islands (like gt_hr_spall.png!)
    if rng.random() < (0.60 if is_pure_negative else 0.40):
        x0, y0 = float(rng.uniform(0, size)), float(rng.uniform(0, size))
        ang = float(rng.uniform(0, 2 * np.pi))
        flen = float(rng.uniform(220, 640) * s_fac)
        x1, y1 = x0 + flen * math.cos(ang), y0 + flen * math.sin(ang)
        xm, ym = 0.5 * (x0 + x1) + float(rng.normal(0, 45 * s_fac)), 0.5 * (y0 + y1) + float(rng.normal(0, 45 * s_fac))
        ts = np.linspace(0.0, 1.0, 40)
        fx = (1 - ts) ** 2 * x0 + 2 * (1 - ts) * ts * xm + ts ** 2 * x1
        fy = (1 - ts) ** 2 * y0 + 2 * (1 - ts) * ts * ym + ts ** 2 * y1
        f_pts = np.stack([fx, fy], axis=1).astype(np.int32)
        fib = np.zeros((size, size), dtype=np.float32)
        cv2.polylines(fib, [f_pts], False, 1.0, thickness=max(1, int(round(1.6 * s_fac))), lineType=cv2.LINE_AA)
        fib = cv2.GaussianBlur(fib, (0, 0), sigmaX=0.7)
        out_rgb = np.clip(out_rgb + fib[:, :, None] * float(rng.uniform(35.0, 80.0)), 0.0, 255.0)

    # 3. Perfectly straight faint trowel scratches (GT = 0! Contrasts with jagged meandering hairlines)
    if rng.random() < (0.65 if is_pure_negative else 0.45):
        for _ in range(int(rng.integers(1, 3))):
            x0, y0 = int(rng.integers(0, size)), int(rng.integers(0, size))
            x1, y1 = int(rng.integers(0, size)), int(rng.integers(0, size))
            scr = np.zeros((size, size), dtype=np.float32)
            cv2.line(scr, (x0, y0), (x1, y1), 1.0, thickness=max(1, int(round(1.5 * s_fac))), lineType=cv2.LINE_AA)
            out_rgb = np.clip(out_rgb - scr[:, :, None] * float(rng.uniform(5.0, 14.0)), 0.0, 255.0)

    # 4. Real 12MP dry grass corner distractor (GT = 0!)
    if grass_pack is not None and rng.random() < (0.55 if is_pure_negative else 0.25):
        g_rgb, g_alpha, g_bg_mean, g_full = grass_pack
        if is_pure_negative and rng.random() < 0.65:
            # Direct native crop straight from the real 4032x3024 dry grass corner!
            gh, gw = g_full.shape[:2]
            src_sz = min(gh, gw, int(round(size / max(s_fac, 0.45))))
            gy0 = int(rng.integers(0, gh - src_sz + 1))
            gx0 = int(rng.integers(0, gw - src_sz + 1))
            g_crop = g_full[gy0 : gy0 + src_sz, gx0 : gx0 + src_sz]
            g_crop = cv2.resize(g_crop, (size, size), interpolation=cv2.INTER_AREA if src_sz > size else cv2.INTER_LINEAR)
            if rng.random() < 0.5:
                g_crop = g_crop[:, ::-1]
            if rng.random() < 0.5:
                g_crop = g_crop[::-1, :]
            out_rgb = np.clip(g_crop.astype(np.float32) * float(rng.uniform(0.90, 1.10)), 0.0, 255.0)
            gt_mask[:] = False
        else:
            gh0, gw0 = g_rgb.shape[:2]
            tg_h = min(size, max(64, int(round(gh0 * s_fac))))
            tg_w = min(size, max(64, int(round(gw0 * s_fac))))
            gr = cv2.resize(g_rgb, (tg_w, tg_h), interpolation=cv2.INTER_AREA).astype(np.float32)
            ga = cv2.resize(g_alpha, (tg_w, tg_h), interpolation=cv2.INTER_AREA).astype(np.float32)
            fx, fy = rng.random() < 0.5, rng.random() < 0.5
            if fx:
                gr, ga = gr[:, ::-1], ga[:, ::-1]
            if fy:
                gr, ga = gr[::-1, :], ga[::-1, :]
            gy0 = 0 if fy else size - tg_h
            gx0 = (size - tg_w) if fx else 0
            roi = out_rgb[gy0 : gy0 + tg_h, gx0 : gx0 + tg_w]
            gr_m = np.clip(gr + (roi.mean(axis=(0, 1)) - g_bg_mean)[None, None, :], 0.0, 255.0)
            out_rgb[gy0 : gy0 + tg_h, gx0 : gx0 + tg_w] = roi * (1.0 - ga[:, :, None]) + gr_m * ga[:, :, None]
            gt_mask[gy0 : gy0 + tg_h, gx0 : gx0 + tg_w] &= (ga < 0.30)

    return out_rgb, gt_mask


def generate_hr_3d_sample(
    bank,
    grass_pack,
    rng: np.random.Generator,
    device: torch.device,
    size: int = 768,
    scale: float = None,
    mode: str = "mixed",
):
    """Generate one lossless (size x size RGB uint8, size x size GT uint8) native-12MP-scale 3D sample."""
    if scale is None:
        # Multi-scale training: 55% near-native 4032x3024 [0.78..1.05], 45% mid/context [0.48..0.78]
        scale = float(rng.uniform(0.78, 1.05)) if rng.random() < 0.55 else float(rng.uniform(0.48, 0.78))
    px_mm = 0.05 / scale

    base_rgb = sample_hr_canvas(bank, size=size, scale=scale, rng=rng)
    if mode == "pure_negative":
        gt_mask = np.zeros((size, size), dtype=bool)
        elev = float(rng.uniform(np.deg2rad(28.0), np.deg2rad(58.0)))
        azim = float(rng.uniform(0.0, 2.0 * np.pi))
        lx, ly, lz = math.cos(elev) * math.cos(azim), math.cos(elev) * math.sin(azim), math.sin(elev)
        w_sun = float(rng.uniform(0.55, 0.74))
        w_sky = 1.0 - w_sun
        light_p = (lx, ly, lz, w_sun, w_sky, w_sun * lz + w_sky)
        out_rgb, gt_mask = _add_distractors(base_rgb, gt_mask, grass_pack, px_mm, light_p, rng, is_pure_negative=True)
        return np.clip(out_rgb, 0.0, 255.0).astype(np.uint8), np.zeros((size, size), dtype=np.uint8)

    sun_azim = float(rng.uniform(0.0, 2.0 * np.pi))
    z_mm, gt_mask, bevel_mask, bevel_frac, spall_pit_mask, thin_groove, _ = _build_3d_geometry(
        size=size, px_mm=px_mm, base_rgb=base_rgb, rng=rng, sun_azim=sun_azim, mode=mode
    )
    out_rgb, gt_mask, light_p = _gpu_raytrace_render(
        base_rgb, z_mm, gt_mask, bevel_mask, bevel_frac, spall_pit_mask, thin_groove, px_mm, sun_azim, rng, device
    )
    out_rgb, gt_mask = _add_distractors(out_rgb, gt_mask, grass_pack, px_mm, light_p, rng, is_pure_negative=False)

    # Mild camera optical PSF strictly on synthetic fracture zone (NO destructive JPEG compression!)
    sigma_psf = float(rng.uniform(0.42, 0.78))
    blurred = cv2.GaussianBlur(out_rgb, (0, 0), sigmaX=sigma_psf, sigmaY=sigma_psf)
    mod_dist = cv2.distanceTransform((~gt_mask).astype(np.uint8), cv2.DIST_L2, 3)
    blend_w = np.clip(1.0 - mod_dist / 2.2, 0.0, 1.0).astype(np.float32)
    out_rgb = out_rgb * (1.0 - blend_w[:, :, None]) + blurred * blend_w[:, :, None]
    out_rgb = np.clip(out_rgb + rng.normal(0.0, float(rng.uniform(0.8, 2.0)), size=out_rgb.shape).astype(np.float32) * blend_w[:, :, None], 0.0, 255.0)

    # Clean tiny isolated dust (< 16 px) and pinholes (< 32 px) in GT mask
    raw_u8 = gt_mask.astype(np.uint8) * 255
    nl, lab, st, _ = cv2.connectedComponentsWithStats(raw_u8, connectivity=8)
    mask_u8 = np.zeros_like(raw_u8)
    for i in range(1, nl):
        if st[i, cv2.CC_STAT_AREA] >= 16:
            mask_u8[lab == i] = 255
    cnts, hiers = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hiers is not None:
        for idx, cnt in enumerate(cnts):
            if hiers[0][idx][3] != -1 and cv2.contourArea(cnt) < 32:
                cv2.drawContours(mask_u8, [cnt], -1, 255, thickness=-1)

    return out_rgb.astype(np.uint8), mask_u8


def draw_red_blue_hr(img_rgb: np.ndarray, mask_u8: np.ndarray, thickness: int = 2):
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
                cv2.drawContours(vis, [cnt], -1, (255, 25, 25), thickness)
                n_out += 1
                out_polys.append(pts.tolist())
            else:
                cv2.drawContours(vis, [cnt], -1, (35, 80, 255), thickness)
                n_in += 1
                in_polys.append(pts.tolist())
    return vis, n_out, n_in, out_polys, in_polys


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank, grass_pack = load_hr_texture_bank()
    rng = np.random.default_rng(2026)
    modes = ["spall_heavy", "mixed", "hairline_only", "hairline_branch", "spall_heavy", "pure_negative"]
    out_dir = "/content/hr_synth_preview" if os.path.exists("/content") else "crack_auto_label/hr_synth_preview"
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    for i, m in enumerate(modes):
        rgb, msk = generate_hr_3d_sample(bank, grass_pack, rng, device, size=768, scale=0.95, mode=m)
        vis, no, ni, _, _ = draw_red_blue_hr(rgb, msk, thickness=2)
        pair = np.hstack([rgb, np.full((768, 6, 3), (255, 255, 0), dtype=np.uint8), vis])
        cv2.imwrite(os.path.join(out_dir, f"preview_{i}_{m}.png"), cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))
        print(f"[{i+1}/{len(modes)}] mode={m:16s} | Red:{no} Blue:{ni} | Crack:{100.0*(msk>127).mean():.2f}%")
    print(f"Generated 6 native 768x768 GPU-3D samples in {time.time()-t0:.2f}s")
