"""
GPU-accelerated concrete crack auto-labeling prototype for Colab CLI.
Pipeline:
  1. Download clean unlabeled concrete crack images from DeepCrack (watermark-free picks)
  2. Run pretrained SegFormer-B4 (varcoder/segformer-b4-crack-segmentation-dataset) on GPU with TTA
  3. Fuse semantic probability with local illumination-normalized darkness to:
     - Snap boundaries pixel-accurately to dark fractures
     - Suppress isolated background stains/pores
     - Preserve intact concrete fragments/islands inside cracks (blue inner contours)
  4. Export red/blue contour visualizations, binary PNG masks, LabelMe JSONs, and evaluation metrics.
"""
import json
import os
import time
import urllib.request
import zipfile

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor


def setup_data(work_dir: str):
    for sub in ("unlabeled", "gt_eval_only", "out_vis", "out_mask", "out_labelme"):
        os.makedirs(os.path.join(work_dir, sub), exist_ok=True)

    zip_path = os.path.join(work_dir, "DeepCrack.zip")
    if not os.path.exists(zip_path):
        url = "https://raw.githubusercontent.com/yhlleo/DeepCrack/master/dataset/DeepCrack.zip"
        print("Downloading DeepCrack.zip ...")
        urllib.request.urlretrieve(url, zip_path)

    picks = [
        "IMG_6542-5.jpg",
        "IMG_6544-1.jpg",
        "IMG_6542-1.jpg",
        "11248-1.jpg",
        "11248-2.jpg",
        "11296-14.jpg",
        "11309-1.jpg",
        "7Q3A9060-1.jpg",
    ]
    with zipfile.ZipFile(zip_path) as z:
        by_img = {
            os.path.basename(n): n
            for n in z.namelist()
            if ("test_img/" in n or "train_img/" in n) and n.endswith(".jpg")
        }
        by_lab = {
            os.path.basename(n): n
            for n in z.namelist()
            if ("test_lab/" in n or "train_lab/" in n) and n.endswith(".png")
        }
        for name in picks:
            if name in by_img:
                with open(os.path.join(work_dir, "unlabeled", name), "wb") as f:
                    f.write(z.read(by_img[name]))
            lab_name = os.path.splitext(name)[0] + ".png"
            if lab_name in by_lab:
                with open(os.path.join(work_dir, "gt_eval_only", lab_name), "wb") as f:
                    f.write(z.read(by_lab[lab_name]))


@torch.no_grad()
def predict_crack_prob(img_rgb: np.ndarray, processor, model, device) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    probs = []
    for flip in (False, True):
        inp = np.ascontiguousarray(img_rgb[:, ::-1]) if flip else img_rgb
        enc = processor(images=Image.fromarray(inp), return_tensors="pt")
        logits = model(pixel_values=enc["pixel_values"].to(device)).logits
        up = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
        p = torch.softmax(up, dim=1)[0, 1].cpu().numpy()
        if flip:
            p = p[:, ::-1]
        probs.append(p)
    return (probs[0] + probs[1]) * 0.5


def refine_crack_mask_preserve_islands(
    img_rgb: np.ndarray,
    prob: np.ndarray,
    prob_low: float = 0.28,
    prob_high: float = 0.52,
    min_crack_area: int = 45,
    min_island_area: int = 25,
) -> np.ndarray:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Edge-preserving bilateral filter suppresses concrete aggregate grain while keeping fracture edges razor-sharp
    gray_smooth = cv2.bilateralFilter(gray, d=5, sigmaColor=22, sigmaSpace=5)
    bg = cv2.GaussianBlur(gray_smooth, (0, 0), sigmaX=19, sigmaY=19)
    darkness = np.clip(bg - gray_smooth, 0, None)

    raw_roi = (prob >= prob_low).astype(np.uint8)
    roi_dil = cv2.dilate(raw_roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    if raw_roi.sum() < 20:
        return np.zeros_like(raw_roi)

    # Background noise floor from outside the dilated crack ROI
    bg_pixels = darkness[roi_dil == 0]
    bg_noise = float(np.percentile(bg_pixels, 93)) if len(bg_pixels) > 50 else 10.0

    core_pts = darkness[prob >= prob_high]
    if len(core_pts) > 20:
        core_thr = float(np.percentile(core_pts, 22))
    else:
        core_thr = float(np.percentile(darkness[raw_roi > 0], 35))

    dark_thr = max(12.0, bg_noise * 1.10, min(core_thr, bg_noise * 2.2 + 12.0))

    # Hysteresis: strong semantic+dark seeds grow into weaker connected crack pixels
    seed = ((prob >= prob_high) & (darkness >= dark_thr)) | (
        (prob >= 0.78) & (darkness >= dark_thr * 0.65)
    )
    candidate = ((roi_dil > 0) & (darkness >= dark_thr * 0.85)) | seed

    cand_u8 = (candidate.astype(np.uint8)) * 255
    num_c, c_labels = cv2.connectedComponents(cand_u8, connectivity=8)
    seed_labels = set(np.unique(c_labels[seed])) - {0}
    mask = np.isin(c_labels, list(seed_labels)).astype(np.uint8) * 255

    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_small, iterations=1)

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean = np.zeros_like(mask)
    for i in range(1, num_l):
        if stats[i, cv2.CC_STAT_AREA] >= min_crack_area:
            clean[labels == i] = 255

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
                cv2.drawContours(vis, [cnt], -1, (255, 30, 30), 1)
                n_outer += 1
                outer_polys.append(pts.tolist())
            else:
                cv2.drawContours(vis, [cnt], -1, (40, 80, 255), 1)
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


def dice_iou(pred_u8, gt_u8):
    p = pred_u8 > 127
    g = gt_u8 > 127
    inter = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    dice = (2.0 * inter + 1e-6) / (p.sum() + g.sum() + 1e-6)
    iou = (inter + 1e-6) / (union + 1e-6)
    return float(dice), float(iou)


def main():
    work_dir = "work"
    setup_data(work_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

    model_id = "varcoder/segformer-b4-crack-segmentation-dataset"
    processor = SegformerImageProcessor(
        do_resize=True,
        size={"height": 512, "width": 512},
        do_rescale=True,
        do_normalize=True,
    )
    model = SegformerForSemanticSegmentation.from_pretrained(model_id).to(device).eval()

    files = sorted(os.listdir(os.path.join(work_dir, "unlabeled")))
    rows = []
    metrics = []
    t0 = time.time()

    for name in files:
        img_bgr = cv2.imread(os.path.join(work_dir, "unlabeled", name))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]

        prob = predict_crack_prob(img_rgb, processor, model, device)
        raw_mask = ((prob >= 0.5).astype(np.uint8)) * 255
        ref_mask = refine_crack_mask_preserve_islands(img_rgb, prob)

        vis, n_out, n_in, out_polys, in_polys = draw_red_blue_contours(img_rgb, ref_mask)
        stem = os.path.splitext(name)[0]
        cv2.imwrite(os.path.join(work_dir, "out_vis", f"{stem}_vis.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(work_dir, "out_mask", f"{stem}_mask.png"), ref_mask)
        save_labelme_json(os.path.join(work_dir, "out_labelme", f"{stem}.json"), name, h, w, out_polys, in_polys)

        gt_path = os.path.join(work_dir, "gt_eval_only", f"{stem}.png")
        if os.path.exists(gt_path):
            gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
            d_raw, i_raw = dice_iou(raw_mask, gt)
            d_ref, i_ref = dice_iou(ref_mask, gt)
        else:
            d_raw = i_raw = d_ref = i_ref = float("nan")

        rows.append((name, img_rgb, vis, ref_mask, n_out, n_in, d_raw, d_ref, i_ref))
        metrics.append(
            {
                "name": name,
                "outer_red": n_out,
                "inner_blue": n_in,
                "raw_dice": round(d_raw, 4),
                "raw_iou": round(i_raw, 4),
                "refined_dice": round(d_ref, 4),
                "refined_iou": round(i_ref, 4),
            }
        )
        print(
            f"{name:16s} | RedOuter:{n_out:2d} BlueIsland:{n_in:2d} | "
            f"RawDice:{d_raw:.3f} -> RefinedDice:{d_ref:.3f} (IoU:{i_ref:.3f})"
        )

    elapsed = time.time() - t0
    summary = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "num_images": len(files),
        "total_sec": round(elapsed, 2),
        "sec_per_img": round(elapsed / max(1, len(files)), 3),
        "mean_raw_dice": round(float(np.nanmean([r[6] for r in rows])), 4),
        "mean_refined_dice": round(float(np.nanmean([r[7] for r in rows])), 4),
        "mean_refined_iou": round(float(np.nanmean([r[8] for r in rows])), 4),
        "per_image": metrics,
    }
    with open(os.path.join(work_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\nSUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "per_image"}, ensure_ascii=False))

    fig, axes = plt.subplots(len(rows), 3, figsize=(14, 3.6 * len(rows)))
    for r_idx, (name, img_rgb, vis, ref_mask, n_out, n_in, d_raw, d_ref, i_ref) in enumerate(rows):
        axes[r_idx, 0].imshow(img_rgb)
        axes[r_idx, 0].set_title(f"Raw: {name}")
        axes[r_idx, 1].imshow(vis)
        axes[r_idx, 1].set_title(f"Auto-Label (Red:{n_out}, Blue:{n_in}) | Dice={d_ref:.3f}")
        axes[r_idx, 2].imshow(ref_mask, cmap="gray")
        axes[r_idx, 2].set_title("Binary Mask")
        for c in range(3):
            axes[r_idx, c].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(work_dir, "summary_grid.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)

    for name, img_rgb, vis, ref_mask, n_out, n_in, *_ in rows:
        if name == "IMG_6542-5.jpg":
            h, w = vis.shape[:2]
            crop = vis[0 : int(h * 0.25), int(w * 0.16) : int(w * 0.48)]
            crop_up = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(
                os.path.join(work_dir, "zoom_IMG_6542_5.png"),
                cv2.cvtColor(crop_up, cv2.COLOR_RGB2BGR),
            )
            break
    print("Saved summary_grid.png and zoom_IMG_6542_5.png")


if __name__ == "__main__":
    main()
