"""
High-resolution concrete crack auto-labeling on Colab T4 GPU.
Combines:
  1. Multi-scale SegFormer-B4 (global full-image pass + 512x512 overlapping sliding-window pass with flip TTA)
  2. Resolution-adaptive bilateral photometric darkness refinement + hysteresis region growing
  3. Hierarchical RETR_CCOMP extraction: Red outer crack contour + Blue inner concrete-island contour
  4. Exports: full-res vis, diagnostic panel, 3x island zoom crops, binary PNG mask, and LabelMe JSON.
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
def predict_multiscale_prob(
    img_rgb: np.ndarray, processor, model, device, tile_size: int = 512, stride: int = 256
):
    h, w = img_rgb.shape[:2]
    # 1. Global context pass
    prob_global = _infer_single(img_rgb, processor, model, device, tta=True)

    # 2. Overlapping sliding-window high-res pass
    if max(h, w) <= tile_size + 64:
        return prob_global, prob_global, prob_global

    # 2D raised-cosine weight window to avoid tile seams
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
            y1 = min(h, y0 + tile_size)
            x1 = min(w, x0 + tile_size)
            patch = img_rgb[y0:y1, x0:x1]
            p = _infer_single(patch, processor, model, device, tta=True)
            ph, pw = p.shape
            w_patch = weight_2d[:ph, :pw] if (ph == tile_size and pw == tile_size) else np.ones((ph, pw), dtype=np.float32)
            acc[y0:y1, x0:x1] += p * w_patch
            wsum[y0:y1, x0:x1] += w_patch

    prob_tile = acc / np.maximum(wsum, 1e-6)
    # Fuse: strong agreement boosts precision, while global keeps context against corner clutter
    prob_fused = 0.45 * prob_global + 0.55 * prob_tile
    return prob_fused, prob_global, prob_tile


def refine_crack_mask_preserve_islands(
    img_rgb: np.ndarray,
    prob: np.ndarray,
    prob_low: float = 0.25,
    prob_high: float = 0.50,
    min_dark_floor: float = 12.0,
    min_crack_area: int = 80,
    min_island_area: int = 35,
) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray_smooth = cv2.bilateralFilter(gray, d=5, sigmaColor=22, sigmaSpace=5)

    # Resolution-adaptive local background estimation
    sigma = max(19.0, min(h, w) * 0.032)
    bg = cv2.GaussianBlur(gray_smooth, (0, 0), sigmaX=sigma, sigmaY=sigma)
    darkness = np.clip(bg - gray_smooth, 0, None)

    raw_roi = (prob >= prob_low).astype(np.uint8)
    dil_k = max(5, int(round(min(h, w) / 140)) | 1)
    roi_dil = cv2.dilate(raw_roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k)))

    if raw_roi.sum() < 20:
        return np.zeros_like(raw_roi)

    # Estimate concrete surface background noise floor outside ROI
    bg_pixels = darkness[roi_dil == 0]
    bg_noise = float(np.percentile(bg_pixels, 94)) if len(bg_pixels) > 100 else 10.0

    core_pts = darkness[prob >= prob_high]
    if len(core_pts) > 30:
        core_thr = float(np.percentile(core_pts, 20))
    else:
        core_thr = float(np.percentile(darkness[raw_roi > 0], 35))

    dark_thr = max(min_dark_floor, bg_noise * 1.25, min(core_thr, bg_noise * 2.4 + min_dark_floor))
    print(f"Stats -> bg_noise:{bg_noise:.1f}, core_thr:{core_thr:.1f}, final dark_thr:{dark_thr:.1f}, dil_k:{dil_k}")

    # Hysteresis: high-confidence semantic+dark core grows into connected darker crack edges
    seed = ((prob >= prob_high) & (darkness >= dark_thr)) | (
        (prob >= 0.78) & (darkness >= dark_thr * 0.65)
    )
    candidate = ((roi_dil > 0) & (darkness >= dark_thr * 0.80)) | seed

    cand_u8 = (candidate.astype(np.uint8)) * 255
    _, c_labels = cv2.connectedComponents(cand_u8, connectivity=8)
    seed_labels = set(np.unique(c_labels[seed])) - {0}
    mask = np.isin(c_labels, list(seed_labels)).astype(np.uint8) * 255

    # Light closing to bridge 1-2px dust/fiber interruptions without swallowing concrete islands
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_small, iterations=1)

    # Filter small isolated false components
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean = np.zeros_like(mask)
    for i in range(1, num_l):
        if stats[i, cv2.CC_STAT_AREA] >= min_crack_area:
            clean[labels == i] = 255

    # Fill tiny noise pinholes (< min_island_area), keep real concrete islands as blue inner contours
    contours, hierarchy = cv2.findContours(clean, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is not None:
        for idx, cnt in enumerate(contours):
            if hierarchy[0][idx][3] != -1:
                if cv2.contourArea(cnt) < min_island_area:
                    cv2.drawContours(clean, [cnt], -1, 255, thickness=-1)
    return clean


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
                cv2.drawContours(vis, [cnt], -1, (35, 75, 255), 1)
                n_inner += 1
                inner_polys.append(pts.tolist())
    return vis, n_outer, n_inner, outer_polys, inner_polys


def save_labelme_json(out_json_path, img_name, h, w, outer_polys, inner_polys):
    shapes = []
    for poly in outer_polys:
        shapes.append(
            {
                "label": "crack_outer",
                "points": poly[::2],
                "group_id": None,
                "shape_type": "polygon",
                "flags": {},
            }
        )
    for poly in inner_polys:
        shapes.append(
            {
                "label": "concrete_island",
                "points": poly[::2],
                "group_id": None,
                "shape_type": "polygon",
                "flags": {},
            }
        )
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
    os.makedirs("/content/user_out", exist_ok=True)
    img_path = "/content/user_sample.jpg"
    img_bgr = cv2.imread(img_path)
    assert img_bgr is not None, f"Failed to load {img_path}"
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    print(f"Loaded user_sample.jpg: {w}x{h}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

    model_id = "varcoder/segformer-b4-crack-segmentation-dataset"
    processor = SegformerImageProcessor(
        do_resize=True,
        size={"height": 512, "width": 512},
        do_rescale=True,
        do_normalize=True,
    )
    model = SegformerForSemanticSegmentation.from_pretrained(model_id).to(device).eval()

    t0 = time.time()
    prob_fused, prob_global, prob_tile = predict_multiscale_prob(img_rgb, processor, model, device)
    mask = refine_crack_mask_preserve_islands(img_rgb, prob_fused)
    vis, n_out, n_in, out_polys, in_polys = draw_red_blue_contours(img_rgb, mask)
    elapsed = time.time() - t0

    print(
        f"Done in {elapsed:.2f}s | Red outer contours: {n_out} | Blue concrete islands: {n_in} | "
        f"Crack pixels: {int((mask > 127).sum())} ({100.0 * (mask > 127).mean():.2f}%)"
    )

    cv2.imwrite("/content/user_out/user_vis.png", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    cv2.imwrite("/content/user_out/user_mask.png", mask)
    save_labelme_json("/content/user_out/user_sample.json", "user_sample.jpg", h, w, out_polys, in_polys)

    # Diagnostic 2x2 figure
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes[0, 0].imshow(img_rgb)
    axes[0, 0].set_title(f"Original Image ({w}x{h})")
    axes[0, 1].imshow(prob_fused, cmap="inferno", vmin=0, vmax=1)
    axes[0, 1].set_title("Multi-Scale SegFormer-B4 Crack Probability")
    axes[1, 0].imshow(vis)
    axes[1, 0].set_title(f"Auto-Label (Red Outer:{n_out}, Blue Island:{n_in})")
    axes[1, 1].imshow(mask, cmap="gray")
    axes[1, 1].set_title("Final Binary Mask (PNG)")
    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("/content/user_out/user_diag.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Zoom-in crops around the two spalled/split island zones + bottom-left grass distractor check
    crops = {
        "zoom_right_island.png": (int(h * 0.58), int(h * 0.85), int(w * 0.72), w),
        "zoom_middle_island.png": (int(h * 0.56), int(h * 0.76), int(w * 0.36), int(w * 0.58)),
        "zoom_bottom_left_grass.png": (int(h * 0.65), h, 0, int(w * 0.38)),
    }
    for fname, (y0, y1, x0, x1) in crops.items():
        c = vis[y0:y1, x0:x1]
        c_up = cv2.resize(c, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(f"/content/user_out/{fname}", cv2.cvtColor(c_up, cv2.COLOR_RGB2BGR))

    # Also export hairline-sensitive preset for subtle micro-cracks & finer islands
    mask_hl = refine_crack_mask_preserve_islands(
        img_rgb, prob_fused,
        prob_low=0.18, prob_high=0.32, min_dark_floor=7.5,
        min_crack_area=35, min_island_area=30,
    )
    vis_hl, n_out_hl, n_in_hl, out_p_hl, in_p_hl = draw_red_blue_contours(img_rgb, mask_hl)
    print(
        f"Hairline preset | Red outer: {n_out_hl} | Blue islands: {n_in_hl} | "
        f"Crack pixels: {int((mask_hl > 127).sum())} ({100.0 * (mask_hl > 127).mean():.2f}%)"
    )
    cv2.imwrite("/content/user_out/user_vis_hairline.png", cv2.cvtColor(vis_hl, cv2.COLOR_RGB2BGR))
    cv2.imwrite("/content/user_out/user_mask_hairline.png", mask_hl)
    save_labelme_json("/content/user_out/user_sample_hairline.json", "user_sample.jpg", h, w, out_p_hl, in_p_hl)
    for fname, (y0, y1, x0, x1) in (
        ("zoom_right_island_hairline.png", crops["zoom_right_island.png"]),
        ("zoom_bottom_left_hairline.png", crops["zoom_bottom_left_grass.png"]),
    ):
        c = vis_hl[y0:y1, x0:x1]
        c_up = cv2.resize(c, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(f"/content/user_out/{fname}", cv2.cvtColor(c_up, cv2.COLOR_RGB2BGR))
    print("Saved all outputs to /content/user_out/")


if __name__ == "__main__":
    main()
