"""
V4 GT-Aligned Concrete Crack Auto-Labeling on Colab T4 GPU.
Directly addresses all 4 misses found in slice-by-slice GT audit:
  1. Bright-white / warm-beige chipped bevels adjacent to dark cracks (Branch B)
  2. Faint 1px spall-loop closure around multi-fragment islands -> crisp BLUE inner contours (Branch C1)
  3. Meandering secondary 1px hairline cracks anchored by SegFormer + Meijering ridge filter (Branch C2)
  4. Small intact concrete chips preserved as BLUE inner contours (min_island_area=18)
  5. Grass / non-concrete clutter guard keeps corner dry grass & isolated pits at 0 false positives.
"""
import json
import os
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.filters import meijering
from skimage.morphology import skeletonize
from skimage.segmentation import random_walker
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor


@torch.no_grad()
def _infer_single(img_rgb: np.ndarray, processor, model, device, tta: bool = True) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    flips = (False, True) if tta else (False,)
    probs = []
    for flip in flips:
        inp = np.ascontiguousarray(img_rgb[:, ::-1]) if flip else img_rgb
        enc = processor(images=Image.fromarray(inp), return_tensors="pt")
        logits = model(pixel_values=enc["pixel_values"].to(device)).logits
        up = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
        p = torch.softmax(up, dim=1)[0, 1].cpu().numpy()
        if flip:
            p = p[:, ::-1]
        probs.append(p)
    return np.mean(probs, axis=0)


@torch.no_grad()
def predict_multiscale_prob(img_rgb: np.ndarray, processor, model, device, tile_size: int = 512, stride: int = 256):
    h, w = img_rgb.shape[:2]
    prob_global = _infer_single(img_rgb, processor, model, device, tta=True)
    if max(h, w) <= tile_size + 64:
        return prob_global, prob_global, prob_global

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
            p = _infer_single(img_rgb[y0:y1, x0:x1], processor, model, device, tta=True)
            ph, pw = p.shape
            wp = weight_2d[:ph, :pw] if (ph == tile_size and pw == tile_size) else np.ones((ph, pw), dtype=np.float32)
            acc[y0:y1, x0:x1] += p * wp
            wsum[y0:y1, x0:x1] += wp

    prob_tile = acc / np.maximum(wsum, 1e-6)
    prob_fused = 0.40 * prob_global + 0.60 * prob_tile
    return prob_fused, prob_global, prob_tile


def estimate_uncorrupted_bg(arr: np.ndarray, exclude_mask: np.ndarray, sigma: float = 25.0) -> np.ndarray:
    valid = (~exclude_mask).astype(np.float32)
    num = cv2.GaussianBlur(arr * valid, (0, 0), sigmaX=sigma, sigmaY=sigma)
    den = cv2.GaussianBlur(valid, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.where(den > 1e-4, num / np.maximum(den, 1e-4), arr)


def detect_clutter_grass_mask(img_rgb: np.ndarray) -> np.ndarray:
    """Detect non-concrete organic clutter (e.g. dry grass / broom bristles) via chroma + dense edge clutter."""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[:, :, 1]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)

    # Local mean saturation & dense edge energy (grass has high saturation AND dense cluttered edges)
    sat_loc = cv2.GaussianBlur(sat, (0, 0), sigmaX=11, sigmaY=11)
    edge_dens = cv2.GaussianBlur((gmag > 28).astype(np.float32), (0, 0), sigmaX=11, sigmaY=11)

    clutter = (sat_loc > 28.0) & (edge_dens > 0.25)
    # Dilate slightly so hairline tracking stops cleanly before entering grass
    clutter = cv2.dilate(clutter.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0
    return clutter


def build_v4_gt_aligned_mask(img_rgb: np.ndarray, prob_fused: np.ndarray, prob_tile: np.ndarray):
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    r_ch = img_rgb[:, :, 0].astype(np.float32)
    b_ch = img_rgb[:, :, 2].astype(np.float32)
    rb = r_ch - b_ch

    clutter_mask = detect_clutter_grass_mask(img_rgb)
    # Suppress semantic probability on non-concrete clutter
    prob = np.where(clutter_mask, 0.0, prob_fused)
    prob_t = np.where(clutter_mask, 0.0, prob_tile)

    # ------------------------------------------------------------------
    # BRANCH A: Exact Gradient-Snapped Dark Crack Core (V3.1 Random Walker)
    # ------------------------------------------------------------------
    raw_roi = prob >= 0.22
    roi_dil = cv2.dilate(raw_roi.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    sigma_bg = max(21.0, min(h, w) * 0.03)
    i_bg = estimate_uncorrupted_bg(gray, roi_dil | clutter_mask, sigma=sigma_bg)
    rb_bg = estimate_uncorrupted_bg(rb, roi_dil | clutter_mask, sigma=sigma_bg)

    k_loc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    masked_for_min = np.where(raw_roi, gray, i_bg)
    i_crack_local = cv2.GaussianBlur(cv2.erode(masked_for_min, k_loc), (0, 0), sigmaX=7, sigmaY=7)
    delta = np.maximum(i_bg - i_crack_local, 28.0)

    abs_dark = np.clip(i_bg - gray, 0.0, None)
    contrast = np.clip(abs_dark / delta, 0.0, 1.5)

    clean_bg_mask = (~roi_dil) & (~clutter_mask)
    bg_dark_noise = float(np.percentile(abs_dark[clean_bg_mask], 96))
    bright_exc = np.clip(gray - i_bg, 0.0, None)
    bg_bright_noise = float(np.percentile(bright_exc[clean_bg_mask], 96))
    warm_exc = rb - rb_bg
    bg_warm_noise = float(np.percentile(np.clip(warm_exc[clean_bg_mask], 0, None), 96))

    print(
        f"Noise floors -> dark:{bg_dark_noise:.1f}, bright:{bg_bright_noise:.1f}, "
        f"warm(R-B):{bg_warm_noise:.1f}, clutter_px:{int(clutter_mask.sum())}"
    )

    fg_seed = raw_roi & (contrast >= 0.48) & (abs_dark >= max(15.0, bg_dark_noise * 1.65))
    bg_seed = (~roi_dil) | (contrast <= 0.20) | (abs_dark <= max(9.0, bg_dark_noise * 1.20))
    bg_seed = bg_seed & (~fg_seed)

    markers = np.zeros((h, w), dtype=np.int32)
    markers[bg_seed] = 1
    markers[fg_seed] = 2

    ys, xs = np.where(roi_dil)
    y0, y1 = max(0, int(ys.min()) - 10), min(h, int(ys.max()) + 11)
    x0, x1 = max(0, int(xs.min()) - 10), min(w, int(xs.max()) + 11)
    rw_prob = np.zeros((h, w), dtype=np.float32)
    if (markers[y0:y1, x0:x1] == 2).any() and (markers[y0:y1, x0:x1] == 1).any():
        rwp = random_walker(gray[y0:y1, x0:x1] / 255.0, markers[y0:y1, x0:x1], beta=130.0, tol=1e-4, mode="cg_j", return_full_prob=True)
        rw_prob[y0:y1, x0:x1] = np.clip(rwp[1], 0.0, 1.0)

    mask_dark = (rw_prob >= 0.50).astype(np.uint8) * 255
    # Keep only meaningful dark crack components (>= 30 px)
    nl, lab, st, _ = cv2.connectedComponentsWithStats(mask_dark, connectivity=8)
    clean_dark = np.zeros_like(mask_dark)
    for i in range(1, nl):
        if st[i, cv2.CC_STAT_AREA] >= 30:
            clean_dark[lab == i] = 255
    mask_dark = clean_dark

    # ------------------------------------------------------------------
    # BRANCH B: Adjacent Bright-White / Warm-Beige Chipped Bevels (补回亮白崩边，过滤零星白噪点)
    # ------------------------------------------------------------------
    dist_from_dark = cv2.distanceTransform((mask_dark == 0).astype(np.uint8), cv2.DIST_L2, 5)
    near_bevel_zone = (dist_from_dark > 0) & (dist_from_dark <= 13.0) & (~clutter_mask)

    # Lightly denoise gray/rb for bevel detection so single bright sand grains don't create jagged red whiskers
    gray_b = cv2.bilateralFilter(gray, d=5, sigmaColor=18, sigmaSpace=3)
    bright_exc_s = np.clip(gray_b - i_bg, 0.0, None)
    bg_bright_noise_s = float(np.percentile(bright_exc_s[clean_bg_mask], 97))
    warm_exc_s = cv2.GaussianBlur(rb, (3, 3), 0.7) - rb_bg
    bg_warm_noise_s = float(np.percentile(np.clip(warm_exc_s[clean_bg_mask], 0, None), 97))

    bright_thr = max(13.5, bg_bright_noise_s * 1.35)
    warm_thr = max(6.0, bg_warm_noise_s * 1.40)

    bevel_cand = near_bevel_zone & (
        (bright_exc_s >= bright_thr)
        | ((warm_exc_s >= warm_thr) & ((bright_exc_s >= bright_thr * 0.40) | (abs_dark >= bg_dark_noise * 0.65)))
    )
    bevel_bridge = (
        (dist_from_dark <= 2.5)
        & (cv2.dilate(bevel_cand.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        & ((bright_exc_s >= bright_thr * 0.45) | (warm_exc_s >= warm_thr * 0.7) | (abs_dark >= bg_dark_noise * 0.75))
    )
    bevel_union = ((bevel_cand | bevel_bridge) & near_bevel_zone).astype(np.uint8) * 255
    # Fill tiny internal pinholes inside the bevel patch itself
    bevel_union = cv2.morphologyEx(bevel_union, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    touch_ring = dist_from_dark <= 2.2
    nl_b, lab_b, st_b, _ = cv2.connectedComponentsWithStats(bevel_union, connectivity=8)
    mask_bevel = np.zeros_like(mask_dark)
    for i in range(1, nl_b):
        comp = lab_b == i
        if (comp & touch_ring).any() and st_b[i, cv2.CC_STAT_AREA] >= 10:
            mask_bevel[comp] = 255

    dark_plus_bevel = cv2.bitwise_or(mask_dark, mask_bevel)
    # Fill small gaps strictly created at the dark-bevel interface (< 30px)
    c_db, h_db = cv2.findContours(dark_plus_bevel, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if h_db is not None:
        for idx, cnt in enumerate(c_db):
            if h_db[0][idx][3] != -1 and cv2.contourArea(cnt) < 35:
                # Only fill if touching bevel (noise gap between dark & white bevel), NOT pure dark-surrounded islands!
                pm = np.zeros_like(dark_plus_bevel)
                cv2.drawContours(pm, [cnt], -1, 255, thickness=-1)
                pm_dil = cv2.dilate(pm, np.ones((3, 3), np.uint8))
                if (pm_dil & mask_bevel).any():
                    cv2.drawContours(dark_plus_bevel, [cnt], -1, 255, thickness=-1)
    print(f"Bevel added pixels: {int((mask_bevel > 0).sum())}")

    # ------------------------------------------------------------------
    # BRANCH C: Multi-Scale Meijering Ridge Tracker for Hairlines & Spall Loops!
    # ------------------------------------------------------------------
    ridge = meijering(1.0 - gray / 255.0, sigmas=[0.8, 1.3, 1.9], black_ridges=False).astype(np.float32)
    ridge = np.where(clutter_mask, 0.0, ridge)

    # C1: Spall-loop closure zone (within 44px of main dark crack)
    spall_zone = (dist_from_dark <= 44.0) & (~clutter_mask)
    spall_ridge_raw = spall_zone & (
        ((ridge >= 0.16) & (abs_dark >= max(5.0, bg_dark_noise * 0.45)))
        | ((ridge >= 0.11) & (abs_dark >= max(7.5, bg_dark_noise * 0.65)))
    )
    # Bridge 1-3px faint spots along thin spall arcs (closes the rightmost spall fragment cleanly!)
    spall_with_dark = (spall_ridge_raw | (mask_dark > 0)).astype(np.uint8) * 255
    spall_closed = cv2.morphologyEx(spall_with_dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    spall_ridge_cand = spall_ridge_raw | (spall_closed & spall_zone & (mask_dark == 0) & (ridge >= 0.06) & (abs_dark >= 2.0))

    spall_seed = (mask_dark > 0) | (spall_zone & (prob >= 0.08) & (ridge >= 0.24) & (abs_dark >= 6.0))
    spall_union = (spall_ridge_cand | spall_seed).astype(np.uint8) * 255
    _, lab_s = cv2.connectedComponents(spall_union, connectivity=8)
    valid_s = set(np.unique(lab_s[spall_seed])) - {0}
    spall_ext = np.isin(lab_s, list(valid_s)) & spall_ridge_cand & (mask_dark == 0)

    # Reject tiny round dark-pore blobs sticking out of the main crack; keep elongated spall arcs!
    nl_sp, lab_sp, st_sp, _ = cv2.connectedComponentsWithStats(spall_ext.astype(np.uint8) * 255, connectivity=8)
    mask_spall_ridge = np.zeros_like(mask_dark)
    for i in range(1, nl_sp):
        comp = lab_sp == i
        area = int(st_sp[i, cv2.CC_STAT_AREA])
        bw = max(1, int(st_sp[i, cv2.CC_STAT_WIDTH]))
        bh = max(1, int(st_sp[i, cv2.CC_STAT_HEIGHT]))
        span = max(bw, bh)
        # Keep genuine spall branches/loops (elongated span >= 12px and reaches >= 4px from main crack)
        if area >= 14 and span >= 12 and float(dist_from_dark[comp].max()) >= 4.0:
            mask_spall_ridge[comp] = 255

    # C2: Secondary meandering hairline cracks (strictly outside main crack + spall core)
    sec_zone = (dist_from_dark > 5.0) & (~clutter_mask)
    hairline_anchor = (
        sec_zone
        & ((prob_t >= 0.11) | (prob >= 0.08))
        & (ridge >= 0.20)
        & (abs_dark >= max(5.0, bg_dark_noise * 0.45))
    )
    hairline_cand = (
        sec_zone
        & (ridge >= 0.115)
        & (abs_dark >= max(3.5, bg_dark_noise * 0.32))
    )
    # Bridge up to 2-3px faint bends strictly where ridge & darkness remain positive
    hl_closed = cv2.morphologyEx(hairline_cand.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0
    hl_track = (hairline_cand | (hl_closed & sec_zone & (ridge >= 0.075) & (abs_dark >= 2.2))) | hairline_anchor

    _, lab_h = cv2.connectedComponents(hl_track.astype(np.uint8) * 255, connectivity=8)
    valid_h = set(np.unique(lab_h[hairline_anchor])) - {0}
    mask_hairline = np.zeros_like(mask_dark)
    for cid in valid_h:
        comp = lab_h == cid
        if comp.sum() >= 25:
            # Thin slightly by intersecting with ridge-supported pixels
            mask_hairline[comp & (hairline_cand | hairline_anchor | (hl_closed & (ridge >= 0.085) & (abs_dark >= 2.2)))] = 255

    print(
        f"Spall-loop ridge px: {int((mask_spall_ridge > 0).sum())} | "
        f"Secondary hairline px: {int((mask_hairline > 0).sum())}"
    )

    # ------------------------------------------------------------------
    # MERGE & PRESERVE CONCRETE ISLANDS (BLUE INNER CONTOURS)
    # ------------------------------------------------------------------
    final_mask = cv2.bitwise_or(dark_plus_bevel, cv2.bitwise_or(mask_spall_ridge, mask_hairline))

    nl_f, lab_f, st_f, _ = cv2.connectedComponentsWithStats(final_mask, connectivity=8)
    clean_final = np.zeros_like(final_mask)
    for i in range(1, nl_f):
        if st_f[i, cv2.CC_STAT_AREA] >= 25:
            clean_final[lab_f == i] = 255

    # Fill tiny noise pinholes (< 22 px), keep all real concrete islands as BLUE inner contours!
    contours, hierarchy = cv2.findContours(clean_final, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is not None:
        for idx, cnt in enumerate(contours):
            if hierarchy[0][idx][3] != -1:
                if cv2.contourArea(cnt) < 22:
                    cv2.drawContours(clean_final, [cnt], -1, 255, thickness=-1)

    diag = {
        "prob": prob,
        "clutter_mask": clutter_mask,
        "mask_dark": mask_dark,
        "mask_bevel": mask_bevel,
        "mask_spall_ridge": mask_spall_ridge,
        "mask_hairline": mask_hairline,
        "ridge": ridge,
    }
    return clean_final, diag


def draw_red_blue_contours(img_rgb: np.ndarray, mask: np.ndarray):
    vis = img_rgb.copy()
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    n_outer, n_inner = 0, 0
    outer_polys, inner_polys = [], []
    if hierarchy is not None:
        for idx, cnt in enumerate(contours):
            pts = cnt.squeeze(1)
            if pts.ndim != 2 or len(pts) < 3:
                continue
            if hierarchy[0][idx][3] == -1:
                cv2.drawContours(vis, [cnt], -1, (255, 25, 25), 1)
                n_outer += 1
                outer_polys.append(pts.tolist())
            else:
                cv2.drawContours(vis, [cnt], -1, (35, 80, 255), 1)
                n_inner += 1
                inner_polys.append(pts.tolist())
    return vis, n_outer, n_inner, outer_polys, inner_polys


def save_labelme_json(out_json_path, img_name, h, w, outer_polys, inner_polys):
    shapes = []
    for poly in outer_polys:
        shapes.append({"label": "crack_outer", "points": poly[::2], "group_id": None, "shape_type": "polygon", "flags": {}})
    for poly in inner_polys:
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
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main():
    os.makedirs("/content/v4_out", exist_ok=True)
    img_bgr = cv2.imread("/content/user_sample.jpg")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

    model_id = "varcoder/segformer-b4-crack-segmentation-dataset"
    processor = SegformerImageProcessor(
        do_resize=True, size={"height": 512, "width": 512}, do_rescale=True, do_normalize=True
    )
    model = SegformerForSemanticSegmentation.from_pretrained(model_id).to(device).eval()

    t0 = time.time()
    prob_fused, prob_global, prob_tile = predict_multiscale_prob(img_rgb, processor, model, device)
    mask_v4, diag = build_v4_gt_aligned_mask(img_rgb, prob_fused, prob_tile)
    vis_v4, n_out, n_in, out_polys, in_polys = draw_red_blue_contours(img_rgb, mask_v4)
    elapsed = time.time() - t0

    print(
        f"V4 done in {elapsed:.2f}s | Red outer: {n_out} | Blue concrete islands: {n_in} | "
        f"Crack pixels: {int((mask_v4 > 127).sum())} ({100.0 * (mask_v4 > 127).mean():.2f}%)"
    )

    cv2.imwrite("/content/v4_out/user_vis_v4.png", cv2.cvtColor(vis_v4, cv2.COLOR_RGB2BGR))
    cv2.imwrite("/content/v4_out/user_mask_v4.png", mask_v4)
    save_labelme_json("/content/v4_out/user_sample_v4.json", "user_sample.jpg", h, w, out_polys, in_polys)

    # Component breakdown figure (Dark=Red, Bevel=Green, SpallLoop=Blue, Hairline=Yellow)
    comp_vis = img_rgb.copy()
    comp_vis[diag["mask_dark"] > 0] = [230, 40, 40]
    comp_vis[diag["mask_bevel"] > 0] = [40, 220, 70]
    comp_vis[diag["mask_spall_ridge"] > 0] = [40, 120, 255]
    comp_vis[diag["mask_hairline"] > 0] = [255, 210, 0]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes[0, 0].imshow(vis_v4)
    axes[0, 0].set_title(f"V4 GT-Aligned Auto-Label (Red:{n_out}, Blue Islands:{n_in})")
    axes[0, 1].imshow(comp_vis)
    axes[0, 1].set_title("Branches: Red=DarkCore, Green=WhiteBevel, Blue=SpallLoop, Yellow=Hairline")
    axes[1, 0].imshow(diag["ridge"], cmap="magma", vmin=0, vmax=0.45)
    axes[1, 0].set_title("Meijering Multi-Scale Ridge Response (Grass Masked)")
    axes[1, 1].imshow(mask_v4, cmap="gray")
    axes[1, 1].set_title("Final V4 Binary Mask")
    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("/content/v4_out/v4_diag.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Save exact 6 audit slices (3x nearest, top=raw, bottom=V4) matching our audit_tiles!
    u_boxes = {
        "v4_1_far_left":       (0,   350, 240, 470),
        "v4_2_mid_left":       (210, 380, 450, 560),
        "v4_3_center":         (410, 450, 650, 590),
        "v4_4_mid_right":      (610, 440, 840, 560),
        "v4_5_far_right":      (780, 460, 1024, 660),
        "v4_6_lower_hairline": (210, 470, 430, 740),
    }
    for name, (x0, y0, x1, y1) in u_boxes.items():
        c1 = cv2.resize(img_rgb[y0:y1, x0:x1], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        c2 = cv2.resize(vis_v4[y0:y1, x0:x1], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        bar = np.full((6, c1.shape[1], 3), (255, 255, 0), dtype=np.uint8)
        comb = np.vstack([c1, bar, c2])
        cv2.imwrite(f"/content/v4_out/{name}.png", cv2.cvtColor(comb, cv2.COLOR_RGB2BGR))

    # Zip all outputs so download is 1 fast reliable transfer!
    import zipfile
    with zipfile.ZipFile("/content/v4_out.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in sorted(os.listdir("/content/v4_out")):
            zf.write(os.path.join("/content/v4_out", fn), fn)
    print("Zipped all V4 outputs to /content/v4_out.zip")


if __name__ == "__main__":
    main()
