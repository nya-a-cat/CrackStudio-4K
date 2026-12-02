"""
V3 Sub-Pixel / Exact Gradient-Snapped Crack Auto-Labeling on Colab T4 GPU.
Fixes the 1-2px edge over-expansion and bright-ledge swallowing observed in V2:
  1. Multi-scale SegFormer-B4 provides clean semantic ROI (rejects grass/stains/pits).
  2. Normalized convolution estimates UNCORRUPTED local concrete brightness I_bg
     (strictly excluding crack pixels so the dark crack never pulls down I_bg).
  3. Local contrast normalization C = (I_bg - I_raw) / max(I_bg - I_crack, 25)
     operates on UNBLURRED native grayscale so edges are never smeared.
  4. Random Walker (beta=220) solves the 2-4px unknown boundary band directly on
     raw pixel gradients, snapping the cut to the exact steepest fracture lip.
  5. Exports both exact pixel-tight mask AND sub-pixel contour polygons (LabelMe JSON),
     plus ultra-zoomed side-by-side comparisons against V2.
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
from skimage.measure import find_contours as sk_find_contours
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
        return prob_global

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
    return 0.45 * prob_global + 0.55 * prob_tile


def estimate_uncorrupted_bg(gray: np.ndarray, exclude_mask: np.ndarray, sigma: float = 25.0) -> np.ndarray:
    """Normalized convolution: smooth concrete background strictly excluding dark crack pixels."""
    valid = (~exclude_mask).astype(np.float32)
    num = cv2.GaussianBlur(gray * valid, (0, 0), sigmaX=sigma, sigmaY=sigma)
    den = cv2.GaussianBlur(valid, (0, 0), sigmaX=sigma, sigmaY=sigma)
    bg = np.where(den > 1e-4, num / np.maximum(den, 1e-4), gray)
    return bg


def refine_v3_gradient_snapped(
    img_rgb: np.ndarray,
    prob: np.ndarray,
    prob_roi: float = 0.22,
    alpha_fg: float = 0.48,
    alpha_bg: float = 0.20,
    min_contrast: float = 28.0,
    min_crack_area: int = 35,
    min_island_area: int = 25,
    rw_beta: float = 130.0,
):
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # 1. Semantic ROI (tight, no excessive dilation)
    raw_roi = prob >= prob_roi
    if raw_roi.sum() < 20:
        empty = np.zeros((h, w), dtype=np.uint8)
        return empty, np.zeros((h, w), dtype=np.float32)

    roi_dil = cv2.dilate(raw_roi.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0

    # 2. Uncorrupted concrete background brightness I_bg (excluding crack ROI!)
    sigma_bg = max(21.0, min(h, w) * 0.03)
    i_bg = estimate_uncorrupted_bg(gray, roi_dil, sigma=sigma_bg)

    # 3. Local crack floor brightness I_crack inside the semantic ROI
    k_loc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    masked_for_min = np.where(raw_roi, gray, i_bg)
    i_crack_local = cv2.erode(masked_for_min, k_loc)
    i_crack_local = cv2.GaussianBlur(i_crack_local, (0, 0), sigmaX=7, sigmaY=7)
    delta = np.maximum(i_bg - i_crack_local, min_contrast)

    # 4. Normalized relative crack contrast C on UNBLURRED raw gray
    contrast = np.clip((i_bg - gray) / delta, 0.0, 1.5)

    bg_noise_abs = float(np.percentile(np.clip(i_bg[~roi_dil] - gray[~roi_dil], 0, None), 96))
    abs_dark = np.clip(i_bg - gray, 0.0, None)
    print(f"V3.1 stats -> bg_noise_abs:{bg_noise_abs:.1f}, median_delta:{np.median(delta[raw_roi]):.1f}")

    # 5. Random Walker seeds:
    fg_seed = raw_roi & (contrast >= alpha_fg) & (abs_dark >= max(15.0, bg_noise_abs * 1.65))
    bg_seed = (~roi_dil) | (contrast <= alpha_bg) | (abs_dark <= max(9.0, bg_noise_abs * 1.20))
    bg_seed = bg_seed & (~fg_seed)

    markers = np.zeros((h, w), dtype=np.int32)
    markers[bg_seed] = 1
    markers[fg_seed] = 2

    ys, xs = np.where(roi_dil)
    y0, y1 = max(0, int(ys.min()) - 10), min(h, int(ys.max()) + 11)
    x0, x1 = max(0, int(xs.min()) - 10), min(w, int(xs.max()) + 11)

    patch_img = gray[y0:y1, x0:x1] / 255.0
    patch_markers = markers[y0:y1, x0:x1]

    rw_prob_full = np.zeros((h, w), dtype=np.float32)
    if (patch_markers == 2).any() and (patch_markers == 1).any():
        rw_probs = random_walker(
            patch_img, patch_markers, beta=rw_beta, tol=1e-4, mode="cg_j", return_full_prob=True
        )
        rw_prob_full[y0:y1, x0:x1] = np.clip(rw_probs[1], 0.0, 1.0).astype(np.float32)

    mask = (rw_prob_full >= 0.50).astype(np.uint8) * 255

    # Remove tiny isolated specks
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean = np.zeros_like(mask)
    for i in range(1, num_l):
        if stats[i, cv2.CC_STAT_AREA] >= min_crack_area:
            clean[labels == i] = 255

    # Fill tiny noise pinholes (< min_island_area), keep real concrete islands
    contours, hierarchy = cv2.findContours(clean, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is not None:
        for idx, cnt in enumerate(contours):
            if hierarchy[0][idx][3] != -1:
                if cv2.contourArea(cnt) < min_island_area:
                    cv2.drawContours(clean, [cnt], -1, 255, thickness=-1)

    clean_halo = cv2.dilate(clean, np.ones((3, 3), np.uint8)) > 0
    rw_prob_clean = np.where(clean_halo, rw_prob_full, 0.0)
    return clean, rw_prob_clean


def extract_classified_subpixel_contours(rw_prob: np.ndarray, mask: np.ndarray, min_area: int = 20):
    """Extract CLOSED sub-pixel contours on 1px zero-padded full image and classify outer (red) vs island (blue)."""
    padded = np.pad(rw_prob, 1, mode="constant", constant_values=0.0)
    raw_contours = sk_find_contours(padded, level=0.50, fully_connected="low", positive_orientation="low")
    h, w = mask.shape
    outer_list, inner_list = [], []
    for c in raw_contours:
        if len(c) < 6:
            continue
        # Shift back by -1 to undo padding and clamp to image bounds
        cy = np.clip(c[:, 0] - 1.0, 0.0, h - 1.0)
        cx = np.clip(c[:, 1] - 1.0, 0.0, w - 1.0)
        pts_int = np.stack([np.round(cx), np.round(cy)], axis=1).astype(np.int32)
        area = cv2.contourArea(pts_int)
        if area < min_area:
            continue
        # Orientation from skimage marching squares (positive_orientation='low'):
        # Check exact interior pixel ratio inside the closed polygon
        x0, y0, bw, bh = cv2.boundingRect(pts_int)
        sub_poly = pts_int - np.array([x0, y0], dtype=np.int32)
        pm = np.zeros((bh, bw), dtype=np.uint8)
        cv2.fillPoly(pm, [sub_poly], 255)
        sub_mask = mask[y0 : y0 + bh, x0 : x0 + bw]
        inside_crack_ratio = float((sub_mask[pm > 0] > 127).mean()) if (pm > 0).any() else 1.0
        coords = np.stack([cx, cy], axis=1)  # (N, 2) as (x, y)
        if inside_crack_ratio < 0.35:
            inner_list.append(coords)
        else:
            outer_list.append(coords)
    return outer_list, inner_list


def render_subpixel_zoom(img_rgb: np.ndarray, outer_list, inner_list, box, out_path: str = ""):
    """Render full-image classified sub-pixel contours clipped cleanly to the zoomed crop."""
    y0, y1, x0, x1 = box
    crop_img = img_rgb[y0:y1, x0:x1]
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=150)
    ax.imshow(crop_img, interpolation="nearest")
    for coords in outer_list:
        ax.plot(coords[:, 0] - x0, coords[:, 1] - y0, color="#FF1E1E", linewidth=1.1)
    for coords in inner_list:
        ax.plot(coords[:, 0] - x0, coords[:, 1] - y0, color="#1E5BFF", linewidth=1.1)
    ax.set_xlim(0, x1 - x0 - 1)
    ax.set_ylim(y1 - y0 - 1, 0)
    ax.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def save_subpixel_labelme_json(out_json_path, img_name, h, w, outer_list, inner_list):
    shapes = []
    for coords in outer_list:
        pts = [[round(float(px), 2), round(float(py), 2)] for px, py in coords[::2]]
        shapes.append({"label": "crack_outer", "points": pts, "group_id": None, "shape_type": "polygon", "flags": {}})
    for coords in inner_list:
        pts = [[round(float(px), 2), round(float(py), 2)] for px, py in coords[::2]]
        shapes.append({"label": "concrete_island", "points": pts, "group_id": None, "shape_type": "polygon", "flags": {}})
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
    return len(outer_list), len(inner_list)


def draw_red_blue_pixel_contours(img_rgb: np.ndarray, mask: np.ndarray):
    vis = img_rgb.copy()
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    n_outer, n_inner = 0, 0
    if hierarchy is not None:
        for idx, cnt in enumerate(contours):
            pts = cnt.squeeze(1)
            if pts.ndim != 2 or len(pts) < 3:
                continue
            if hierarchy[0][idx][3] == -1:
                cv2.drawContours(vis, [cnt], -1, (255, 25, 25), 1)
                n_outer += 1
            else:
                cv2.drawContours(vis, [cnt], -1, (35, 75, 255), 1)
                n_inner += 1
    return vis, n_outer, n_inner


def main():
    os.makedirs("/content/v3_out", exist_ok=True)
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
    prob = predict_multiscale_prob(img_rgb, processor, model, device)
    mask_v3, rw_prob = refine_v3_gradient_snapped(img_rgb, prob)
    vis_v3, n_out, n_in = draw_red_blue_pixel_contours(img_rgb, mask_v3)
    outer_list, inner_list = extract_classified_subpixel_contours(rw_prob, mask_v3, min_area=20)
    sub_out, sub_in = save_subpixel_labelme_json(
        "/content/v3_out/user_sample_v3_subpixel.json", "user_sample.jpg", h, w, outer_list, inner_list
    )
    elapsed = time.time() - t0

    print(
        f"V3.1 done in {elapsed:.2f}s | Pixel contours (Red:{n_out}, Blue:{n_in}) | "
        f"Sub-pixel polygons (Red:{sub_out}, Blue:{sub_in}) | "
        f"Crack pixels: {int((mask_v3 > 127).sum())} ({100.0 * (mask_v3 > 127).mean():.2f}%)"
    )

    cv2.imwrite("/content/v3_out/user_vis_v3.png", cv2.cvtColor(vis_v3, cv2.COLOR_RGB2BGR))
    cv2.imwrite("/content/v3_out/user_mask_v3.png", mask_v3)
    render_subpixel_zoom(img_rgb, outer_list, inner_list, (0, h, 0, w), out_path="/content/v3_out/user_vis_v3_subpixel.png")

    zoom_boxes = {
        "v3_zoom_left_edge": (int(h * 0.49), int(h * 0.59), int(w * 0.00), int(w * 0.25)),
        "v3_zoom_middle": (int(h * 0.58), int(h * 0.74), int(w * 0.36), int(w * 0.58)),
        "v3_zoom_right_island": (int(h * 0.59), int(h * 0.84), int(w * 0.74), w),
    }
    for name, box in zoom_boxes.items():
        y0, y1, x0, x1 = box
        c_pix = cv2.resize(vis_v3[y0:y1, x0:x1], None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(f"/content/v3_out/{name}_pixel.png", cv2.cvtColor(c_pix, cv2.COLOR_RGB2BGR))
        render_subpixel_zoom(img_rgb, outer_list, inner_list, box, out_path=f"/content/v3_out/{name}_subpixel.png")

    print("All V3.1 precision outputs saved!")


if __name__ == "__main__":
    main()
