"""
Real-Texture 2.5D PBR Procedural Concrete Crack & Spalling Synthesizer.

Synthesizes paired (512x512 RGB, binary GT mask) directly on real uncracked
concrete surfaces extracted from lab photos, encoding all 4 GT rules:
  1. Dark jagged fracture crevices (GT = 1)
  2. Sunlit bright-white / warm-beige chipped bevels along crack rims (GT = 1)
  3. Voronoi spall pockets with intact concrete islands (GT = 0 inside -> blue loops)
     and narrow 1-3px bounding fracture grooves including faint outer arcs (GT = 1)
  4. Secondary 1-2px meandering hairline cracks (GT = 1) + negative distractors
     (dry grass, isolated dark air-void pits, trowel scratches, white fibers: GT = 0).
"""
import argparse
import os
import zipfile

import cv2
import numpy as np
from scipy.spatial import cKDTree


def _resolve_input_paths(user_img_path: str = None, gt_img_path: str = None):
    """Resolve input paths seamlessly across Colab (/content/...) and local workspace."""
    if user_img_path is None:
        user_img_path = "/content/user_sample.jpg" if os.path.exists("/content/user_sample.jpg") else "crack_auto_label/user_sample.jpg"
    if gt_img_path is None:
        gt_img_path = "/content/gt_reference.jpg" if os.path.exists("/content/gt_reference.jpg") else "crack_auto_label/gt_reference.jpg"
    return user_img_path, gt_img_path


def extract_real_texture_bank(
    user_img_path: str = None,
    gt_img_path: str = None,
):
    """Extract crack-free concrete slabs and real dry-grass distractor patch."""
    user_img_path, gt_img_path = _resolve_input_paths(user_img_path, gt_img_path)
    user_bgr = cv2.imread(user_img_path)
    gt_bgr = cv2.imread(gt_img_path) if os.path.exists(gt_img_path) else None
    if user_bgr is None:
        raise FileNotFoundError(f"Missing {user_img_path}")
    user_rgb = cv2.cvtColor(user_bgr, cv2.COLOR_BGR2RGB)

    bank = [
        user_rgb[0:355, 0:1024],      # clean slab + natural lighting + white fleck + faint scratch
        user_rgb[560:768, 450:920],   # clean slab + real dark pit
    ]
    if gt_bgr is not None:
        gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)
        bank.extend([
            gt_rgb[0:235, 0:1024],    # clean top slab
            gt_rgb[0:500, 0:315],     # clean left slab + real dark air-void pit
            gt_rgb[430:768, 620:1024],  # clean lower-right slab
        ])

    # Extract dry grass corner patch: store clean concrete corner color + blade-only soft alpha
    grass_rgb = user_rgb[640:768, 0:320].copy()
    grass_bg_mean = grass_rgb[0:36, 220:320].mean(axis=(0, 1)).astype(np.float32)
    diff = np.linalg.norm(grass_rgb.astype(np.float32) - grass_bg_mean[None, None, :], axis=2)
    hsv_g = cv2.cvtColor(grass_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    # Detect dry grass bristles (chroma or intensity deviation from concrete slab)
    blade_w = np.clip((diff - 10.0) / 14.0 + (hsv_g[:, :, 1] - 24.0) / 18.0, 0.0, 1.0)
    blade_w = cv2.GaussianBlur(blade_w.astype(np.float32), (0, 0), sigmaX=1.2, sigmaY=1.2)
    gh, gw = grass_rgb.shape[:2]
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    alpha_top = np.clip((yy - 6.0) / 30.0, 0.0, 1.0)
    alpha_right = np.clip((gw - 12.0 - xx) / 56.0, 0.0, 1.0)
    grass_alpha = np.clip(blade_w * alpha_top * alpha_right, 0.0, 1.0).astype(np.float32)
    return bank, (grass_rgb, grass_alpha, grass_bg_mean)


def _stitch_to_size(patch: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    """Extend a real slab patch to >= size along both axes using brightness-matched crossfaded crops."""
    ph, pw = patch.shape[:2]
    if ph < size:
        ov = min(96, ph // 2)
        top_h = ph
        bot_need = size - (top_h - ov)
        src2 = patch[:, ::-1] if rng.random() < 0.5 else patch
        y_start = int(rng.integers(0, max(1, ph - bot_need + 1)))
        bot = src2[y_start : y_start + bot_need].astype(np.float32)
        if bot.shape[0] < bot_need:
            bot = cv2.resize(src2, (pw, bot_need), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        # Match mean color across the overlap seam so zero illumination band appears
        bot = np.clip(bot + (patch[top_h - ov : top_h].mean(axis=(0, 1)) - bot[:ov].mean(axis=(0, 1))), 0, 255)
        t = np.linspace(0.0, 1.0, ov, dtype=np.float32).reshape(-1, 1, 1)
        w = 0.5 * (1.0 - np.cos(np.pi * t))
        blend = patch[top_h - ov : top_h].astype(np.float32) * (1.0 - w) + bot[:ov] * w
        patch = np.vstack([patch[: top_h - ov], np.clip(blend, 0, 255).astype(np.uint8), bot[ov:].astype(np.uint8)])
        ph, pw = patch.shape[:2]

    if pw < size:
        ov = min(96, pw // 2)
        left_w = pw
        right_need = size - (left_w - ov)
        src2 = patch[::-1, :] if rng.random() < 0.5 else patch
        x_start = int(rng.integers(0, max(1, pw - right_need + 1)))
        right = src2[:, x_start : x_start + right_need].astype(np.float32)
        if right.shape[1] < right_need:
            right = cv2.resize(src2, (right_need, ph), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        right = np.clip(right + (patch[:, left_w - ov : left_w].mean(axis=(0, 1)) - right[:, :ov].mean(axis=(0, 1))), 0, 255)
        t = np.linspace(0.0, 1.0, ov, dtype=np.float32).reshape(1, -1, 1)
        w = 0.5 * (1.0 - np.cos(np.pi * t))
        blend = patch[:, left_w - ov : left_w].astype(np.float32) * (1.0 - w) + right[:, :ov] * w
        patch = np.hstack([patch[:, : left_w - ov], np.clip(blend, 0, 255).astype(np.uint8), right[:, ov:].astype(np.uint8)])
    return patch


def sample_clean_canvas(bank, size: int = 512, rng: np.random.Generator = None) -> np.ndarray:
    """Sample a 512x512 concrete background with flips, rotations, and illumination jitter."""
    if rng is None:
        rng = np.random.default_rng()
    patch = bank[int(rng.integers(0, len(bank)))].copy()
    if rng.random() < 0.5:
        patch = patch[:, ::-1]
    if rng.random() < 0.5:
        patch = patch[::-1, :]
    patch = _stitch_to_size(patch, size, rng)
    k_rot = int(rng.integers(0, 4))
    if k_rot:
        patch = np.rot90(patch, k_rot)
    patch = np.ascontiguousarray(patch)

    ph, pw = patch.shape[:2]
    y0 = int(rng.integers(0, ph - size + 1))
    x0 = int(rng.integers(0, pw - size + 1))
    canvas = patch[y0 : y0 + size, x0 : x0 + size].astype(np.float32)

    # Smooth 2D illumination gradient + subtle global brightness/contrast jitter
    gy, gx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size) - 0.5
    grad_a = float(rng.uniform(-18.0, 18.0))
    grad_b = float(rng.uniform(-18.0, 18.0))
    gain = float(rng.uniform(0.90, 1.10))
    bias = float(rng.uniform(-8.0, 8.0))
    canvas = canvas * gain + bias + (grad_a * gx + grad_b * gy)[:, :, None]
    return np.clip(canvas, 0.0, 255.0).astype(np.float32)


def _midpoint_displace(p0, p1, n_iters: int = 6, roughness: float = 0.22, rng=None) -> np.ndarray:
    """Generate angular fractal polyline via multi-scale midpoint displacement."""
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


def _resample_polyline(pts: np.ndarray, step: float = 2.0) -> np.ndarray:
    """Resample polyline to uniform arc-length spacing."""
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
    std = float(sm.std())
    return sm / max(std, 1e-6)


def _smooth_noise_2d(h: int, w: int, sigma: float, rng) -> np.ndarray:
    arr = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
    sm = cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma, sigmaY=sigma)
    std = float(sm.std())
    return sm / max(std, 1e-6)


def _draw_variable_width_polyline(
    size: int, pts: np.ndarray, half_widths: np.ndarray, depths: np.ndarray
):
    """Rasterize a variable-width polyline into distance-normalized core & depth maps."""
    # Draw dense polyline segments with per-segment thickness onto an oversampled/exact grid
    # Using exact segment distance in bounding strips or segment-wise circles for crispness
    dist_map = np.full((size, size), 1e4, dtype=np.float32)
    depth_map = np.zeros((size, size), dtype=np.float32)
    norm_r_map = np.full((size, size), 1e4, dtype=np.float32)  # d / half_width

    # Segment-level vectorized distance in local bounding box for speed and sub-pixel accuracy
    for i in range(len(pts) - 1):
        x0, y0 = float(pts[i, 0]), float(pts[i, 1])
        x1, y1 = float(pts[i + 1, 0]), float(pts[i + 1, 1])
        hw = 0.5 * float(half_widths[i] + half_widths[i + 1])
        dp = 0.5 * float(depths[i] + depths[i + 1])
        pad = int(np.ceil(hw + 8.0))
        bx0 = max(0, int(np.floor(min(x0, x1))) - pad)
        bx1 = min(size, int(np.ceil(max(x0, x1))) + pad + 1)
        by0 = max(0, int(np.floor(min(y0, y1))) - pad)
        by1 = min(size, int(np.ceil(max(y0, y1))) + pad + 1)
        if bx1 <= bx0 or by1 <= by0:
            continue

        yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
        vx, vy = x1 - x0, y1 - y0
        vv = vx * vx + vy * vy
        if vv < 1e-6:
            d = np.hypot(xx - x0, yy - y0)
        else:
            t = np.clip(((xx - x0) * vx + (yy - y0) * vy) / vv, 0.0, 1.0)
            px = x0 + t * vx
            py = y0 + t * vy
            d = np.hypot(xx - px, yy - py)

        nr = d / max(hw, 0.35)
        sub_nr = norm_r_map[by0:by1, bx0:bx1]
        better = nr < sub_nr
        sub_nr[better] = nr[better]
        depth_map[by0:by1, bx0:bx1][better] = dp

        sub_d = dist_map[by0:by1, bx0:bx1]
        sub_d[:] = np.minimum(sub_d, d)

    return norm_r_map, dist_map, depth_map


def _pick_border_endpoints(size: int, rng) -> tuple:
    """Pick two endpoints on different or opposite borders of the canvas."""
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
    # Ensure sufficient length
    while np.hypot(*(p1 - p0)) < size * 0.55:
        edge_b = (edge_a + 2) % 4
        p1 = _pt(edge_b)
    return p0, p1


def generate_25d_crack_sample(
    bank,
    grass_patch,
    rng: np.random.Generator,
    size: int = 512,
    return_debug: bool = False,
    thin_emphasis: bool = False,
):
    """Generate one (512x512 RGB uint8, 512x512 GT binary mask uint8) via metric 3D depth & ray-traced PBR."""
    px_mm = 0.20  # 1 pixel = 0.20 mm physical scale
    base_rgb = sample_clean_canvas(bank, size=size, rng=rng)
    base_gray = base_rgb.mean(axis=2)
    z_micro = 0.03 * np.clip((base_gray - cv2.GaussianBlur(base_gray, (0, 0), 2.0)) / 12.0, -1.5, 1.5)
    z_mm = z_micro.astype(np.float32)

    gt_mask = np.zeros((size, size), dtype=bool)
    bevel_mask = np.zeros((size, size), dtype=bool)
    island_mask = np.zeros((size, size), dtype=bool)
    spall_pit_mask = np.zeros((size, size), dtype=bool)

    # Multi-scale 3D rock fracture roughness & smooth domain warps
    n_warp_x = _smooth_noise_2d(size, size, sigma=8.0, rng=rng)
    n_warp_y = _smooth_noise_2d(size, size, sigma=8.0, rng=rng)
    n_micro = _smooth_noise_2d(size, size, sigma=2.2, rng=rng)
    n_scallop = _smooth_noise_2d(size, size, sigma=9.0, rng=rng)
    rock_fbm = (
        0.55 * _smooth_noise_2d(size, size, sigma=1.2, rng=rng)
        + 0.30 * _smooth_noise_2d(size, size, sigma=3.2, rng=rng)
        + 0.15 * _smooth_noise_2d(size, size, sigma=8.0, rng=rng)
    ).astype(np.float32)

    # 1. Primary crack centerline + continuous 3D V-/Wedge-shaped canyon (Z in mm)
    p0, p1 = _pick_border_endpoints(size, rng)
    raw_pts = _midpoint_displace(p0, p1, n_iters=6, roughness=float(rng.uniform(0.16, 0.28)), rng=rng)
    pts = _resample_polyline(raw_pts, step=2.5)
    n_pts = len(pts)

    thin_only = rng.random() < 0.18
    if thin_only:
        hw_base = float(rng.uniform(0.65, 1.40))
        hw_amp = float(rng.uniform(0.20, 0.45))
        d_mm_base = float(rng.uniform(1.2, 2.6))
    else:
        hw_base = float(rng.uniform(1.30, 3.00))
        hw_amp = float(rng.uniform(0.45, 1.25))
        d_mm_base = float(rng.uniform(2.2, 5.2))

    w_mod = _smooth_noise_1d(n_pts, sigma=max(4.0, n_pts * 0.08), rng=rng)
    w_jagged = _smooth_noise_1d(n_pts, sigma=1.6, rng=rng)
    half_widths = np.clip(hw_base + hw_amp * w_mod + 0.35 * w_jagged, 0.65, 4.8).astype(np.float32)
    depths_mm = np.clip(d_mm_base + 0.45 * _smooth_noise_1d(n_pts, sigma=5.0, rng=rng), 0.9, 5.8).astype(np.float32)

    norm_r, _, depth_main_mm = _draw_variable_width_polyline(size, pts, half_widths, depths_mm)
    eff_nr = norm_r + 0.12 * n_micro
    main_core = eff_nr <= 1.0
    gt_mask |= main_core
    wall_prof = np.clip(1.0 - (np.clip(eff_nr, 0.0, 1.0) ** 1.6), 0.0, 1.0) ** 0.72
    z_main = -depth_main_mm * wall_prof + 0.22 * rock_fbm * wall_prof
    z_mm = np.where(main_core, np.minimum(z_mm, z_main), z_mm)

    # 2. Secondary 1-2px meandering hairline branches (continuous V-groove in mm)
    if thin_emphasis or rng.random() < 0.75:
        n_branches = int(rng.integers(2, 5)) if thin_emphasis else int(rng.integers(1, 3))
        for b_idx in range(n_branches):
            idx_s = int(rng.integers(max(4, n_pts // 6), max(5, (5 * n_pts) // 6)))
            start = pts[idx_s].copy()
            t_vec = pts[min(n_pts - 1, idx_s + 2)] - pts[max(0, idx_s - 2)]
            ang0 = float(np.arctan2(t_vec[1], t_vec[0]))
            sign = 1.0 if rng.random() < 0.5 else -1.0
            if thin_emphasis and (b_idx % 2 == 1):
                # Semi-detached secondary hairline offset 8..35 px along crack normal
                n_vec = np.array([-np.sin(ang0) * sign, np.cos(ang0) * sign], dtype=np.float32)
                start = start + n_vec * float(rng.uniform(8.0, 35.0))
            ang = ang0 + sign * float(rng.uniform(np.deg2rad(25), np.deg2rad(85)))
            blen = float(rng.uniform(75.0, 230.0))
            end = start + np.array([np.cos(ang) * blen, np.sin(ang) * blen], dtype=np.float32)

            rough = 0.26 if thin_emphasis else 0.22
            b_pts = _resample_polyline(_midpoint_displace(start, end, n_iters=5, roughness=rough, rng=rng), step=2.2)
            nb = len(b_pts)
            taper = np.linspace(1.0, 0.48, nb, dtype=np.float32)
            hw_lo, hw_hi = (0.45, 0.92) if thin_emphasis else (0.58, 1.22)
            b_hw = np.clip(float(rng.uniform(hw_lo, hw_hi)) * taper + 0.10 * _smooth_noise_1d(nb, 2.0, rng), 0.42, 1.40)
            b_dp_mm = np.linspace(float(rng.uniform(0.75, 1.65)), float(rng.uniform(0.32, 0.72)), nb, dtype=np.float32)

            b_nr, _, b_depth_mm = _draw_variable_width_polyline(size, b_pts, b_hw, b_dp_mm)
            eff_bnr = b_nr + 0.10 * n_micro
            b_core = eff_bnr <= 1.0
            gt_mask |= b_core
            b_prof = np.clip(1.0 - (np.clip(eff_bnr, 0.0, 1.0) ** 1.5), 0.0, 1.0)
            z_branch = -b_depth_mm * b_prof + 0.05 * rock_fbm * b_prof
            z_mm = np.where(b_core, np.minimum(z_mm, z_branch), z_mm)

    # 3. True 3D Conchoidal Spall Craters & Tilted Rigid 3D Voronoi Concrete Islands
    if (thin_emphasis and rng.random() < 0.85) or (rng.random() < 0.65 and n_pts > 20):
        n_pockets = 1 if rng.random() < 0.70 else 2
        pocket_centers = []
        for p_idx in range(n_pockets):
            lo = int(0.18 * n_pts) if p_idx == 0 else int(0.55 * n_pts)
            hi = int(0.82 * n_pts) if n_pockets == 1 else (int(0.45 * n_pts) if p_idx == 0 else int(0.85 * n_pts))
            if hi <= lo + 2:
                continue
            ci = int(rng.integers(lo, hi))
            cx, cy = float(pts[ci, 0]), float(pts[ci, 1])
            if any(np.hypot(cx - ox, cy - oy) < 95 for ox, oy in pocket_centers):
                continue
            pocket_centers.append((cx, cy))

            t_vec = pts[min(n_pts - 1, ci + 3)] - pts[max(0, ci - 3)]
            theta = float(np.arctan2(t_vec[1], t_vec[0])) + float(rng.uniform(-0.35, 0.35))
            major = float(rng.uniform(36.0, 96.0))
            minor = float(rng.uniform(16.0, 42.0))
            nx_p, ny_p = -np.sin(theta), np.cos(theta)
            shift = float(rng.uniform(-0.35 * minor, 0.35 * minor))
            cx += nx_p * shift
            cy += ny_p * shift

            bx0 = max(0, int(cx - major - 16))
            bx1 = min(size, int(cx + major + 17))
            by0 = max(0, int(cy - major - 16))
            by1 = min(size, int(cy + major + 17))
            if bx1 <= bx0 + 8 or by1 <= by0 + 8:
                continue

            yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
            dx, dy = xx - cx, yy - cy
            ct, st = np.cos(theta), np.sin(theta)
            u = dx * ct + dy * st
            v = -dx * st + dy * ct
            w_x = n_warp_x[by0:by1, bx0:bx1]
            w_y = n_warp_y[by0:by1, bx0:bx1]
            mic = n_micro[by0:by1, bx0:bx1]
            fbm_sub = rock_fbm[by0:by1, bx0:bx1]
            zmic_sub = z_micro[by0:by1, bx0:bx1]

            ell_r = np.hypot((u + 5.0 * w_x) / major, (v + 5.0 * w_y) / minor) + 0.08 * mic
            pocket_reg = ell_r <= 1.0
            if pocket_reg.sum() < 120:
                continue

            n_cells = int(rng.integers(4, 10))
            seeds = []
            for _ in range(n_cells * 4):
                su = float(rng.uniform(-0.78 * major, 0.78 * major))
                sv = float(rng.uniform(-0.78 * minor, 0.78 * minor))
                if (su / major) ** 2 + (sv / minor) ** 2 <= 0.78:
                    sx = cx + su * ct - sv * st
                    sy = cy + su * st + sv * ct
                    if not seeds or min(np.hypot(sx - ox, sy - oy) for ox, oy in seeds) > 13.0:
                        seeds.append((sx, sy))
                if len(seeds) >= n_cells:
                    break
            if len(seeds) < 3:
                continue

            seeds_arr = np.asarray(seeds, dtype=np.float32)
            pts_warped = np.stack([xx + 4.2 * w_x + 0.9 * mic, yy + 4.2 * w_y - 0.9 * mic], axis=-1).reshape(-1, 2)
            dists, idxs = cKDTree(seeds_arr).query(pts_warped, k=2)
            d1 = dists[:, 0].reshape(by1 - by0, bx1 - bx0)
            d2 = dists[:, 1].reshape(by1 - by0, bx1 - bx0)
            cell_id = idxs[:, 0].reshape(by1 - by0, bx1 - bx0)

            edge_dist = 0.5 * (d2 - d1)
            outer_rim_dist = np.abs(ell_r - 1.0) * min(major, minor)
            groove_w_in = float(rng.uniform(1.05, 2.05))
            groove_w_out = float(rng.uniform(0.85, 1.45)) if thin_emphasis else float(rng.uniform(1.05, 1.75))
            is_inner_groove = pocket_reg & (edge_dist <= groove_w_in)
            is_outer_arc = (ell_r <= 1.03) & (outer_rim_dist <= groove_w_out)
            is_groove = is_inner_groove | is_outer_arc

            pocket_z = z_mm[by0:by1, bx0:bx1]
            pocket_gt = gt_mask[by0:by1, bx0:bx1]
            pocket_isl = island_mask[by0:by1, bx0:bx1]
            pocket_main = main_core[by0:by1, bx0:bx1]
            pocket_pit = spall_pit_mask[by0:by1, bx0:bx1]

            ang_w = float(rng.uniform(0.0, 2.0 * np.pi))
            wedge = np.clip(0.55 + 0.45 * ((u * np.cos(ang_w) + v * np.sin(ang_w)) / max(major, 1.0)), 0.25, 1.25)

            for cid, (sx, sy) in enumerate(seeds):
                cell_int = pocket_reg & (cell_id == cid) & (~is_groove)
                area = int(cell_int.sum())
                if area < 45:
                    is_groove |= pocket_reg & (cell_id == cid)
                    continue
                if rng.random() < 0.70:
                    # Detached 3D concrete island: rigid slight sink + 3D tilt, GT = 0
                    sink = float(rng.uniform(0.06, 0.42))
                    tx = float(rng.uniform(-0.022, 0.022))
                    ty = float(rng.uniform(-0.022, 0.022))
                    z_isl = np.clip(-sink + tx * (xx - sx) + ty * (yy - sy), -0.9, 0.05) + zmic_sub
                    isl_only = cell_int & (~pocket_main)
                    pocket_isl[isl_only] = True
                    pocket_z[isl_only] = np.minimum(pocket_z[isl_only], z_isl[isl_only])
                else:
                    # Concave 3D conchoidal spall crater (GT = 1, sloped rock bowl!)
                    d_in = cv2.distanceTransform(cell_int.astype(np.uint8), cv2.DIST_L2, 5)
                    u_bowl = d_in / max(float(d_in.max()), 3.0)
                    pit_max_mm = float(rng.uniform(1.6, 3.8))
                    z_pit = -(pit_max_mm * (0.20 + 0.80 * (u_bowl ** 0.65)) * wedge) + 0.32 * fbm_sub * (0.3 + 0.7 * u_bowl)
                    pocket_z[cell_int] = np.minimum(pocket_z[cell_int], z_pit[cell_int])
                    pocket_gt[cell_int] = True
                    pocket_pit[cell_int] = True

            # Continuous 3D V-chasms on Voronoi bounding grooves
            d_in_g = float(rng.uniform(1.6, 3.6))
            d_out_g = float(rng.uniform(0.80, 1.80)) if thin_emphasis else float(rng.uniform(0.9, 2.1))
            prof_in = np.clip(1.0 - (np.clip(edge_dist / groove_w_in, 0.0, 1.0) ** 1.5), 0.0, 1.0)
            prof_out = np.clip(1.0 - (np.clip(outer_rim_dist / groove_w_out, 0.0, 1.0) ** 1.5), 0.0, 1.0)
            z_g_in = -d_in_g * prof_in + 0.15 * fbm_sub * prof_in
            z_g_out = -d_out_g * prof_out + 0.12 * fbm_sub * prof_out
            pocket_z[is_inner_groove] = np.minimum(pocket_z[is_inner_groove], z_g_in[is_inner_groove])
            pocket_z[is_outer_arc] = np.minimum(pocket_z[is_outer_arc], z_g_out[is_outer_arc])
            pocket_gt[is_groove] = True

    # 4. Continuous 3D Chipped Bevel Ramps along wide primary cracks & spall craters ONLY (GT = 1)
    wide_core = main_core | spall_pit_mask
    dist_to_wide = cv2.distanceTransform((~wide_core).astype(np.uint8), cv2.DIST_L2, 5)
    bevel_reach = np.clip((n_scallop - 0.08) * 3.2, 0.0, 5.2)
    bevel_cand = (~gt_mask) & (~island_mask) & (dist_to_wide > 0.0) & (dist_to_wide <= bevel_reach) & (bevel_reach >= 1.2)
    bevel_u8 = bevel_cand.astype(np.uint8) * 255
    nl_bv, lab_bv, st_bv, _ = cv2.connectedComponentsWithStats(bevel_u8, connectivity=8)
    touch_bv = dist_to_wide <= 1.5
    bevel_mask = np.zeros_like(gt_mask)
    for i in range(1, nl_bv):
        comp = lab_bv == i
        if st_bv[i, cv2.CC_STAT_AREA] >= 6 and (comp & touch_bv).any():
            bevel_mask[comp] = True
    gt_mask |= bevel_mask

    bevel_frac = np.clip(1.0 - dist_to_wide / np.maximum(bevel_reach, 1e-3), 0.0, 1.0)
    bevel_depth_mm = float(rng.uniform(0.35, 1.15))
    z_bevel = -bevel_depth_mm * (bevel_frac ** 1.25) + 0.07 * rock_fbm * bevel_frac
    z_mm = np.where(bevel_mask, np.minimum(z_mm, z_bevel), z_mm)

    # 5. Continuous Subsurface Fresh-Mortar Material Albedo rho(x,y)
    # Apply bright fresh mortar ONLY to chipped bevel_mask; thin hairlines & Voronoi grooves stay dark!
    grain = _smooth_noise_2d(size, size, sigma=0.9, rng=rng)
    fresh_gain = float(rng.uniform(1.05, 1.17))
    fresh_shift = np.array(
        [float(rng.uniform(5.0, 15.0)), float(rng.uniform(3.0, 11.0)), float(rng.uniform(0.0, 6.0))],
        dtype=np.float32,
    )
    fresh_rgb = np.clip(base_rgb * fresh_gain + fresh_shift + 5.0 * grain[:, :, None], 25.0, 252.0)

    exp_w = np.where(bevel_mask, np.clip(bevel_frac * 1.4, 0.25, 1.0), 0.0).astype(np.float32)
    thin_groove = gt_mask & (~bevel_mask) & (~spall_pit_mask)
    groove_absorb = float(rng.uniform(0.72, 0.88))
    groove_factor = np.where(thin_groove, groove_absorb, 1.0).astype(np.float32)
    deep_damp_k = float(rng.uniform(0.12, 0.28))
    deep_damp = np.where(z_mm < -2.0, np.clip(1.0 - ((-z_mm - 2.0) / 3.0) * deep_damp_k, 0.72, 1.0), 1.0)
    rho = np.clip((base_rgb * (1.0 - exp_w[:, :, None]) + fresh_rgb * exp_w[:, :, None]) * deep_damp[:, :, None] * groove_factor[:, :, None], 20.0, 252.0)

    # 6. Unified 3D Ray-Traced Renderer (Soft Penumbra Sun + 8-Azimuth HBAO Sky Dome)
    dz_dx = cv2.Sobel(z_mm, cv2.CV_32F, 1, 0, ksize=3) / (8.0 * px_mm)
    dz_dy = cv2.Sobel(z_mm, cv2.CV_32F, 0, 1, ksize=3) / (8.0 * px_mm)
    nx, ny, nz = -dz_dx, -dz_dy, np.ones_like(z_mm)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nx /= nlen
    ny /= nlen
    nz /= nlen

    elev = float(rng.uniform(np.deg2rad(30.0), np.deg2rad(58.0)))
    azim = float(rng.uniform(0.0, 2.0 * np.pi))
    lx = np.cos(elev) * np.cos(azim)
    ly = np.cos(elev) * np.sin(azim)
    lz = np.sin(elev)
    tan_elev = np.tan(elev)

    # Soft Area-Light Ray-Marched Shadow (3 angular rays x 20 steps)
    yy_grid, xx_grid = np.mgrid[0:size, 0:size].astype(np.float32)
    step_px = 0.9
    step_mm = step_px * px_mm
    s_sun = np.zeros((size, size), dtype=np.float32)
    for delta_a in (-0.09, 0.0, 0.09):
        ca, sa = np.cos(azim + delta_a), np.sin(azim + delta_a)
        max_occ = np.zeros((size, size), dtype=np.float32)
        for k in range(1, 21):
            sx = np.clip(np.round(xx_grid + k * step_px * ca).astype(np.int32), 0, size - 1)
            sy = np.clip(np.round(yy_grid + k * step_px * sa).astype(np.int32), 0, size - 1)
            ray_z = z_mm + (k * step_mm) * tan_elev
            occ = np.clip((z_mm[sy, sx] - ray_z) / (0.06 + 0.02 * k), 0.0, 1.0)
            max_occ = np.maximum(max_occ, occ)
        s_sun += 1.0 - max_occ
    s_sun /= 3.0

    # 8-Azimuth Horizon-Based Ambient Occlusion (HBAO Sky Visibility)
    sky_vis = np.zeros((size, size), dtype=np.float32)
    radii_px = (1.0, 2.0, 3.5, 6.0, 10.0, 16.0)
    for az_k in range(8):
        ang_k = az_k * (np.pi / 4.0)
        ca, sa = np.cos(ang_k), np.sin(ang_k)
        max_slope = np.zeros((size, size), dtype=np.float32)
        for r_px in radii_px:
            r_mm = r_px * px_mm
            sx = np.clip(np.round(xx_grid + r_px * ca).astype(np.int32), 0, size - 1)
            sy = np.clip(np.round(yy_grid + r_px * sa).astype(np.int32), 0, size - 1)
            slope = np.maximum(0.0, (z_mm[sy, sx] - z_mm) / r_mm)
            max_slope = np.maximum(max_slope, slope)
        sky_vis += 1.0 / (1.0 + max_slope * max_slope)
    sky_vis /= 8.0

    cavity_scale = float(rng.uniform(2.6, 4.2))
    cavity_trap = np.exp(np.minimum(z_mm, 0.0) / cavity_scale)
    sky_term = sky_vis * (0.28 + 0.72 * cavity_trap)

    # Single physically-normalized shading equation
    w_sun = float(rng.uniform(0.54, 0.72))
    w_sky = 1.0 - w_sun
    e_flat = w_sun * np.sin(elev) + w_sky * 1.0
    ndotl = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    e_pix = w_sun * s_sun * ndotl + w_sky * sky_term * (0.65 + 0.35 * nz)
    out_rgb = np.clip(rho * (e_pix / e_flat)[:, :, None], 22.0, 253.0)

    # 7. Subtle Oblique 3D Camera Parallax (cv2.remap on BOTH RGB and GT!)
    cam_tilt = float(rng.uniform(np.deg2rad(3.0), np.deg2rad(9.0)))
    cam_azim = float(rng.uniform(0.0, 2.0 * np.pi))
    disp_x = (z_mm / px_mm) * np.tan(cam_tilt) * np.cos(cam_azim)
    disp_y = (z_mm / px_mm) * np.tan(cam_tilt) * np.sin(cam_azim)
    map_x = (xx_grid - disp_x).astype(np.float32)
    map_y = (yy_grid - disp_y).astype(np.float32)
    out_rgb = cv2.remap(out_rgb, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    gt_mask = cv2.remap(gt_mask.astype(np.uint8), map_x, map_y, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101) > 0

    # 8. Negative Distractors (GT strictly unchanged / 0!)
    # 8a. 3D-shaded isolated air-void craters (prob 0.45)
    if rng.random() < 0.45:
        for _ in range(int(rng.integers(1, 4))):
            py = int(rng.integers(24, size - 24))
            px = int(rng.integers(24, size - 24))
            if gt_mask[max(0, py - 10) : py + 11, max(0, px - 10) : px + 11].any():
                continue
            rad = float(rng.uniform(1.8, 4.4))
            yy_p, xx_p = np.mgrid[py - 8 : py + 9, px - 8 : px + 9].astype(np.float32)
            d_p = np.hypot(xx_p - px + 0.8 * n_micro[py - 8 : py + 9, px - 8 : px + 9], yy_p - py)
            z_pit_neg = -float(rng.uniform(0.6, 1.4)) * np.clip(1.0 - (d_p / rad) ** 2, 0.0, 1.0)
            gx_p = cv2.Sobel(z_pit_neg, cv2.CV_32F, 1, 0, ksize=3) / (8.0 * px_mm)
            gy_p = cv2.Sobel(z_pit_neg, cv2.CV_32F, 0, 1, ksize=3) / (8.0 * px_mm)
            nl_p = np.sqrt(gx_p * gx_p + gy_p * gy_p + 1.0)
            nd_p = np.clip((-gx_p * lx - gy_p * ly + lz) / nl_p, 0.0, 1.0)
            ao_p = np.exp(z_pit_neg / 1.8)
            shad_p = np.clip((w_sun * nd_p + w_sky * ao_p) / e_flat, 0.25, 1.05)
            out_rgb[py - 8 : py + 9, px - 8 : px + 9] = np.clip(
                out_rgb[py - 8 : py + 9, px - 8 : px + 9] * shad_p[:, :, None], 22.0, 253.0
            )

    # 8b. Faint trowel scratches or thin bright white hair/fiber crossing crack (prob 0.38)
    if rng.random() < 0.38:
        if rng.random() < 0.55:
            x0, y0 = float(rng.uniform(0, size)), float(rng.uniform(0, size))
            ang = float(rng.uniform(0, 2 * np.pi))
            flen = float(rng.uniform(120, 320))
            x1, y1 = x0 + flen * np.cos(ang), y0 + flen * np.sin(ang)
            f_pts = np.array([[x0, y0], [0.5 * (x0 + x1) + rng.normal(0, 15), 0.5 * (y0 + y1) + rng.normal(0, 15)], [x1, y1]], dtype=np.int32)
            fib_layer = np.zeros((size, size), dtype=np.float32)
            cv2.polylines(fib_layer, [f_pts], False, 1.0, thickness=1, lineType=cv2.LINE_AA)
            out_rgb = np.clip(out_rgb + fib_layer[:, :, None] * float(rng.uniform(22.0, 48.0)), 0.0, 255.0)
        else:
            x0, y0 = int(rng.integers(0, size)), int(rng.integers(0, size))
            x1, y1 = int(rng.integers(0, size)), int(rng.integers(0, size))
            scr = np.zeros((size, size), dtype=np.float32)
            cv2.line(scr, (x0, y0), (x1, y1), 1.0, thickness=1, lineType=cv2.LINE_AA)
            out_rgb = np.clip(out_rgb - scr[:, :, None] * float(rng.uniform(4.0, 10.0)), 0.0, 255.0)

    # 8c. Real dry grass corner distractor (prob 0.30, placed strictly at corners)
    if grass_patch is not None and rng.random() < 0.30:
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
        gt_mask[gy0 : gy0 + gh, gx0 : gx0 + gw] &= (ga < 0.35)

    # 9. Camera PSF optical blur on synthetic fracture features + sensor noise + JPEG compression
    sigma_psf = float(rng.uniform(0.38, 0.65))
    blurred = cv2.GaussianBlur(out_rgb, (0, 0), sigmaX=sigma_psf, sigmaY=sigma_psf)
    mod_dist = cv2.distanceTransform((~gt_mask).astype(np.uint8), cv2.DIST_L2, 3)
    blend_w = np.clip(1.0 - mod_dist / 1.4, 0.0, 1.0).astype(np.float32)
    out_rgb = out_rgb * (1.0 - blend_w[:, :, None]) + blurred * blend_w[:, :, None]

    # Clean tiny isolated foreground specks (< 12px) and tiny noise holes (< 22px) in gt_mask
    raw_u8 = (gt_mask.astype(np.uint8)) * 255
    nl_m, lab_m, st_m, _ = cv2.connectedComponentsWithStats(raw_u8, connectivity=8)
    mask_u8 = np.zeros_like(raw_u8)
    for i in range(1, nl_m):
        if st_m[i, cv2.CC_STAT_AREA] >= 12:
            mask_u8[lab_m == i] = 255
    cnts, hiers = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hiers is not None:
        for idx, cnt in enumerate(cnts):
            if hiers[0][idx][3] != -1 and cv2.contourArea(cnt) < 22:
                cv2.drawContours(mask_u8, [cnt], -1, 255, thickness=-1)

    noise_std = float(rng.uniform(0.7, 1.9))
    out_rgb = np.clip(out_rgb + rng.normal(0.0, noise_std, size=out_rgb.shape).astype(np.float32) * blend_w[:, :, None], 0.0, 255.0)
    out_u8 = out_rgb.astype(np.uint8)

    jpg_q = int(rng.integers(80, 96))
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), jpg_q])
    if ok:
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        out_u8 = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    if return_debug:
        norm_vis = np.clip((np.stack([nx, ny, nz], axis=-1) * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        illum_vis = np.clip((e_pix / e_flat) * 180.0, 0, 255).astype(np.uint8)
        return out_u8, mask_u8, {"z_mm": z_mm, "norm_vis": norm_vis, "illum_vis": illum_vis}
    return out_u8, mask_u8


def draw_gt_red_blue(img_rgb: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    vis = img_rgb.copy()
    contours, hierarchy = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is not None:
        for idx, cnt in enumerate(contours):
            if len(cnt) < 3:
                continue
            if hierarchy[0][idx][3] == -1:
                cv2.drawContours(vis, [cnt], -1, (255, 25, 25), 1)
            else:
                cv2.drawContours(vis, [cnt], -1, (35, 80, 255), 1)
    return vis


def run_preview(out_dir: str = None, seed: int = 2026):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    is_colab = os.path.exists("/content")
    if out_dir is None:
        out_dir = "/content/synth_preview" if is_colab else "crack_auto_label/sim2real_results"
    os.makedirs(out_dir, exist_ok=True)
    bank, grass_patch = extract_real_texture_bank()
    rng = np.random.default_rng(seed)

    samples = []
    debug_pick = None
    import time
    t0 = time.time()
    for i in range(12):
        rgb, msk, dbg = generate_25d_crack_sample(bank, grass_patch, rng, size=512, return_debug=True)
        vis = draw_gt_red_blue(rgb, msk)
        samples.append((rgb, msk, vis))
        _, h_dbg = cv2.findContours(msk, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if debug_pick is None and h_dbg is not None and any(h[3] != -1 for h in h_dbg[0]):
            debug_pick = (rgb, vis, dbg)
    dt = time.time() - t0
    print(f"Generated 12 preview 3D samples in {dt:.2f}s ({dt/12.0*1000:.1f} ms/img)")

    if debug_pick is not None:
        rgb_d, vis_d, dbg = debug_pick
        fig_d, ax_d = plt.subplots(1, 5, figsize=(22, 4.4))
        ax_d[0].imshow(-dbg["z_mm"], cmap="inferno", vmin=0.0, vmax=4.5)
        ax_d[0].set_title("1. Metric Depth -Z (mm)")
        ax_d[1].imshow(dbg["norm_vis"])
        ax_d[1].set_title("2. 3D Surface Normals N")
        ax_d[2].imshow(dbg["illum_vis"], cmap="gray", vmin=0, vmax=230)
        ax_d[2].set_title("3. Ray-Traced Sun + HBAO")
        ax_d[3].imshow(rgb_d)
        ax_d[3].set_title("4. Final 3D PBR RGB")
        ax_d[4].imshow(vis_d)
        ax_d[4].set_title("5. Exact Red/Blue GT")
        for a in ax_d:
            a.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "synth_3d_breakdown.png"), dpi=140, bbox_inches="tight")
        plt.close(fig_d)

    # 4x3 showcase grid (each tile shows left=Synthetic Raw, right=GT Red/Blue Overlay)
    fig, axes = plt.subplots(4, 3, figsize=(18, 13))
    for i, (rgb, msk, vis) in enumerate(samples):
        r, c = divmod(i, 3)
        pair = np.hstack([rgb, np.full((512, 4, 3), 255, dtype=np.uint8), vis])
        axes[r, c].imshow(pair)
        n_isl = 0
        _, hier = cv2.findContours(msk, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hier is not None:
            n_isl = int(sum(1 for h in hier[0] if h[3] != -1))
        axes[r, c].set_title(f"Sample #{i+1} | Crack:{100.0*(msk>127).mean():.2f}% | Blue Islands:{n_isl}", fontsize=10)
        axes[r, c].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "synth_grid.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Save 2 zoomed 3x crops of samples that have blue islands
    island_idxs = []
    for i, (rgb, msk, vis) in enumerate(samples):
        cnts, hier = cv2.findContours(msk, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hier is not None:
            inners = [cnts[k] for k in range(len(cnts)) if hier[0][k][3] != -1 and cv2.contourArea(cnts[k]) > 35]
            if inners:
                island_idxs.append((i, inners[0]))

    for k, (idx, cnt) in enumerate(island_idxs[:2]):
        rgb, msk, vis = samples[idx]
        x, y, bw, bh = cv2.boundingRect(cnt)
        cx, cy = x + bw // 2, y + bh // 2
        x0 = max(0, min(512 - 180, cx - 90))
        y0 = max(0, min(512 - 150, cy - 75))
        c_raw = cv2.resize(rgb[y0 : y0 + 150, x0 : x0 + 180], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        c_vis = cv2.resize(vis[y0 : y0 + 150, x0 : x0 + 180], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        bar = np.full((6, c_raw.shape[1], 3), (255, 255, 0), dtype=np.uint8)
        comb = np.vstack([c_raw, bar, c_vis])
        cv2.imwrite(os.path.join(out_dir, f"synth_zoom_{k+1}.png"), cv2.cvtColor(comb, cv2.COLOR_RGB2BGR))

    zip_path = "/content/synth_preview.zip" if os.path.exists("/content") else os.path.join(out_dir, "synth_preview.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in sorted(os.listdir(out_dir)):
            if fn.endswith(".zip"):
                continue
            zf.write(os.path.join(out_dir, fn), fn)
    print(f"Saved preview bundle to {zip_path} ({len(samples)} samples, {len(island_idxs)} with islands)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true", default=True)
    args, _ = parser.parse_known_args()
    if args.preview:
        run_preview()
