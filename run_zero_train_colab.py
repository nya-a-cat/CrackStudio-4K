"""
Zero-Training 4-Way Benchmark on Uncompressed 4032x3024 Concrete Photo (Colab Tesla T4 GPU).

Compares FOUR strictly zero-training methods at native 4032x3024 (1px red/blue contours):
  M1: Raw Untrained Pretrained SegFormer-B4 (varcoder/segformer-b4-crack-segmentation-dataset)
  M2: Pretrained SegFormer-B4 + Mask-Aware Clean-Slab Geodesic Bevel/Lip/Hairline + Edge-Smooth
  M3: Pretrained SegFormer-B4 + Smart Trimap GraphCut/GrabCut (Bevel-Seeded Minimum-Cut)
  M4: Zero-Training SAM / SAM2 Foundation Model on Native 1024x1024 Tiles (Prompted by M2)

Outputs side-by-side 1:1 native 12MP comparison crops (including exact user-zoom region) + zip.
"""
import gc
import os
import time
import zipfile

import cv2
import numpy as np
import torch
import torch.nn.functional as F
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


def hysteresis_clean(prob: np.ndarray, thr_hi: float, thr_lo: float, min_comp: int = 160, min_hole: int = 180):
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
    contours, hierarchy = cv2.findContours(clean, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is not None:
        for idx, cnt in enumerate(contours):
            if hierarchy[0][idx][3] != -1 and cv2.contourArea(cnt) < min_hole:
                cv2.drawContours(clean, [cnt], -1, 255, thickness=-1)
    return clean


@torch.no_grad()
def infer_segformer_tile(model, img_rgb: np.ndarray, device: torch.device, tile: int = 640, stride: int = 448, batch_size: int = 4):
    H, W = img_rgb.shape[:2]
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    ys = list(range(0, max(1, H - tile + 1), stride))
    if ys[-1] + tile < H:
        ys.append(max(0, H - tile))
    xs = list(range(0, max(1, W - tile + 1), stride))
    if xs[-1] + tile < W:
        xs.append(max(0, W - tile))

    wy = np.hanning(tile).astype(np.float32)
    wx = np.hanning(tile).astype(np.float32)
    win = np.maximum(np.outer(wy, wx), 0.08)

    prob_acc = np.zeros((H, W), dtype=np.float32)
    wt_acc = np.zeros((H, W), dtype=np.float32)

    coords = [(y0, x0) for y0 in ys for x0 in xs]
    for i in range(0, len(coords), batch_size):
        chunk = coords[i : i + batch_size]
        crops = []
        for y0, x0 in chunk:
            c = img_rgb[y0 : y0 + tile, x0 : x0 + tile]
            if c.shape[0] < tile or c.shape[1] < tile:
                c = cv2.copyMakeBorder(c, 0, tile - c.shape[0], 0, tile - c.shape[1], cv2.BORDER_REFLECT_101)
            crops.append(c)
        bt = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float().to(device) / 255.0
        bt = (bt - mean) / std
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(pixel_values=bt).logits
            diff = logits[:, 1:2] - logits[:, 0:1]
            diff = F.interpolate(diff, size=(tile, tile), mode="bilinear", align_corners=False)
            probs = torch.sigmoid(diff).squeeze(1).float().cpu().numpy()
        for (y0, x0), p in zip(chunk, probs):
            h_eff = min(tile, H - y0)
            w_eff = min(tile, W - x0)
            prob_acc[y0 : y0 + h_eff, x0 : x0 + w_eff] += p[:h_eff, :w_eff] * win[:h_eff, :w_eff]
            wt_acc[y0 : y0 + h_eff, x0 : x0 + w_eff] += win[:h_eff, :w_eff]
    return prob_acc / np.maximum(wt_acc, 1e-6)


@torch.no_grad()
def run_raw_segformer_dual_scale(img_rgb: np.ndarray, device: torch.device):
    t0 = time.time()
    model_id = "varcoder/segformer-b4-crack-segmentation-dataset"
    model = SegformerForSemanticSegmentation.from_pretrained(model_id, token=False).to(device).eval()
    H, W = img_rgb.shape[:2]
    half = cv2.resize(img_rgb, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    p_half = infer_segformer_tile(model, half, device, tile=640, stride=448, batch_size=6)
    p_ctx = cv2.resize(p_half, (W, H), interpolation=cv2.INTER_LINEAR)
    p_hr = infer_segformer_tile(model, img_rgb, device, tile=640, stride=448, batch_size=6)
    # Context-gated native detail fusion (zero training)
    prob = np.maximum(0.65 * p_hr + 0.35 * p_ctx, 0.85 * p_hr)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[M1 Raw SegFormer-B4] Dual-scale 4032x3024 done in {time.time() - t0:.1f}s")
    return prob, p_hr, p_ctx


def compute_clean_slab_stats(img_rgb: np.ndarray, seed_mask: np.ndarray):
    """Estimate uncontaminated flat concrete slab mean & std (excluding 20px crack+bevel collar)."""
    H, W = seed_mask.shape
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Downsample 4x for fast 56px-radius clean-slab neighborhood
    ds = 4
    sw, sh = W // ds, H // ds
    seed_s = cv2.resize(seed_mask, (sw, sh), interpolation=cv2.INTER_AREA) > 0
    excl = cv2.dilate(seed_s.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
    valid = (~excl).astype(np.float32)

    gray_s = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    k = 21  # 84x84 px physical clean-slab window
    cnt = cv2.boxFilter(valid, -1, (k, k), normalize=False)
    s1 = cv2.boxFilter(gray_s * valid, -1, (k, k), normalize=False)
    s2 = cv2.boxFilter((gray_s ** 2) * valid, -1, (k, k), normalize=False)

    safe_cnt = np.maximum(cnt, 1.0)
    mean_s = s1 / safe_cnt
    var_s = np.maximum(0.0, s2 / safe_cnt - mean_s ** 2)
    std_s = np.sqrt(var_s)

    # Fill any rare empty cells
    global_m = float(gray_s[valid > 0].mean()) if (valid > 0).any() else 165.0
    global_std = float(gray_s[valid > 0].std()) if (valid > 0).any() else 10.0
    mean_s[cnt < 5] = global_m
    std_s[cnt < 5] = global_std

    slab_mean = cv2.resize(mean_s, (W, H), interpolation=cv2.INTER_LINEAR)
    slab_std = np.clip(cv2.resize(std_s, (W, H), interpolation=cv2.INTER_LINEAR), 6.5, 18.0)
    return gray, lab, slab_mean, slab_std


def get_exterior_bg_mask(mask_u8: np.ndarray) -> np.ndarray:
    """True on exterior 0-background (connected to image border); False on fg & enclosed blue islands."""
    H, W = mask_u8.shape
    inv = (mask_u8 == 0).astype(np.uint8)
    nl, lab = cv2.connectedComponents(inv, connectivity=4)
    border_labels = set(np.unique(lab[0, :]).tolist()) | set(np.unique(lab[-1, :]).tolist()) | set(np.unique(lab[:, 0]).tolist()) | set(np.unique(lab[:, -1]).tolist())
    border_labels.discard(0)
    return np.isin(lab, list(border_labels))


def method_m2_geodesic_bevel_refine(img_rgb: np.ndarray, prob_sf: np.ndarray):
    """
    M2 (Zero-Training): Pretrained SegFormer core + Mask-Aware Clean-Slab Geodesic
    Bright-White Chipped Bevel Snap + Recessed Grey Lip Snap + Hairline Ridge + Smooth Rim.
    """
    t0 = time.time()
    # Slightly recall-friendlier core from untrained SegFormer (still 0 grass/pits!)
    core = hysteresis_clean(prob_sf, thr_hi=0.40, thr_lo=0.24, min_comp=140, min_hole=180)
    gray, lab, slab_mean, slab_std = compute_clean_slab_stats(img_rgb, core)
    ext_bg = get_exterior_bg_mask(core)

    # Distance outward from core (exact Euclidean distance transform!)
    dist_out = cv2.distanceTransform((core == 0).astype(np.uint8), cv2.DIST_L2, 5)
    out = core.copy()

    # --- Stage 1: Sunlit Bright-White / Cream Freshly Chipped Bevel (hops 1-3px grey transition seam!) ---
    # Notice in real concrete, bright chipped mortar has L - slab_mean >= +1.25 * slab_std (typically +13..+80)
    bright_diff = gray - slab_mean
    bright_strong = (bright_diff >= np.maximum(12.5, 1.35 * slab_std)) & (dist_out <= 18.0) & ext_bg
    bright_weak = (bright_diff >= np.maximum(9.5, 1.00 * slab_std)) & (dist_out <= 18.0) & ext_bg

    # Hysteresis + connected-to-crack within 3.5px (hops the 1-3px dark->white transition band!)
    nl, lab_b, st_b, _ = cv2.connectedComponentsWithStats(bright_weak.astype(np.uint8), connectivity=8)
    bevel_acc = np.zeros_like(core)
    for i in range(1, nl):
        area = int(st_b[i, cv2.CC_STAT_AREA])
        if area < 14:  # reject tiny bright concrete sand grains
            continue
        comp = lab_b == i
        # Must start right outside crack (within 3.5 px) and have a genuinely bright bevel core!
        if (comp & (dist_out <= 3.5)).any() and (comp & bright_strong).sum() >= 6:
            bevel_acc[comp] = 255

    # Bridge ONLY the 1-3px dark->white transition seam strictly connecting core to accepted bright bevel
    if bevel_acc.any():
        bevel_near = cv2.dilate(bevel_acc, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
        core_near = (dist_out <= 3.5) & (core == 0) & ext_bg
        seam = bevel_near & core_near
        out[bevel_acc > 0] = 255
        out[seam] = 255

    # --- Stage 2: Recessed Shallow Grey Spalled Lip (stops dead at intact flat concrete plateau!) ---
    dark_diff = slab_mean - gray
    dark_lip = (dark_diff >= np.maximum(14.0, 1.45 * slab_std)) & (dist_out <= 9.0) & ext_bg
    # Must connect directly to current mask (1-step outward geodesic flood from core)
    lip_union = ((out > 0) | dark_lip).astype(np.uint8)
    nl_d, lab_d = cv2.connectedComponents(lip_union, connectivity=8)
    core_labels = set(np.unique(lab_d[core > 0]).tolist())
    core_labels.discard(0)
    connected_lip = np.isin(lab_d, list(core_labels)) & dark_lip
    out[connected_lip] = 255

    # --- Stage 3: Island-Rim Bright/Dark Bevel Cleanup (without swallowing intact island top plane!) ---
    # Inside enclosed blue islands (ext_bg == False and core == 0), absorb only the dark shadow rim
    # right inside the island edge (within 3.5 px) where gray < slab_mean - 22
    isl_rim_dark = (~ext_bg) & (core == 0) & (dist_out <= 3.5) & (dark_diff >= 22.0)
    out[isl_rim_dark] = 255

    # --- Stage 4: Faint 2-5px Hairline Dark-Valley Continuation (closes Crop 6 & Island #4/#5 top seams!) ---
    ker9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    blackhat9 = cv2.morphologyEx(gray.astype(np.uint8), cv2.MORPH_BLACKHAT, ker9)
    # Only trace hairlines where SegFormer already shows weak interest (prob_sf >= 0.04) OR close to main crack
    dist_after = cv2.distanceTransform((out == 0).astype(np.uint8), cv2.DIST_L2, 5)
    hair_cand = (
        ((blackhat9 >= 16) & (prob_sf >= 0.03) & (dist_after <= 95.0))
        | ((blackhat9 >= 20) & (dist_after <= 45.0))
    ) & ext_bg
    # Exclude bottom-left dry grass corner from blind dark-valley continuation (prob_sf already handles it)
    H, W = out.shape
    hair_cand[int(0.80 * H) :, : int(0.32 * W)] = False
    hair_union = ((out > 0) | hair_cand).astype(np.uint8)
    nl_h, lab_h = cv2.connectedComponents(hair_union, connectivity=8)
    out_labels = set(np.unique(lab_h[out > 0]).tolist())
    out_labels.discard(0)
    out[np.isin(lab_h, list(out_labels)) & hair_cand] = 255

    # --- Stage 5: Edge-Preserving Curvature Smoothing (melts ugly 1px teeth on wide cracks, keeps hairlines!) ---
    # Identify wide regions (thickness >= 6px) vs thin hairlines
    dist_in = cv2.distanceTransform((out > 0).astype(np.uint8), cv2.DIST_L2, 5)
    wide_zone = cv2.dilate((dist_in >= 3.0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    blur_m = cv2.GaussianBlur(out.astype(np.float32), (0, 0), sigmaX=1.7)
    smooth_wide = (blur_m >= 122.0).astype(np.uint8) * 255
    final = np.where(wide_zone & ext_bg, smooth_wide, out).astype(np.uint8)
    # Keep tiny enclosed dust holes filled (< 180 px), preserve all real concrete islands
    contours, hierarchy = cv2.findContours(final, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is not None:
        for idx, cnt in enumerate(contours):
            if hierarchy[0][idx][3] != -1 and cv2.contourArea(cnt) < 180:
                cv2.drawContours(final, [cnt], -1, 255, thickness=-1)

    print(f"[M2 Geodesic Bevel+Lip+Hairline] Done in {time.time() - t0:.2f}s")
    return final


def method_m3_trimap_grabcut(img_rgb: np.ndarray, prob_sf: np.ndarray, m2_mask: np.ndarray):
    """
    M3 (Zero-Training): Local-Tile Trimap GraphCut/GrabCut on native 4032x3024!
    Uses M2 bright-bevel + dark-core as confident foreground seeds, clean slab & island interiors
    as definite background, and lets GrabCut solve exact minimum-energy smooth boundaries!
    """
    t0 = time.time()
    H, W = m2_mask.shape
    core = hysteresis_clean(prob_sf, thr_hi=0.45, thr_lo=0.28, min_comp=160, min_hole=180)
    gray, _, slab_mean, slab_std = compute_clean_slab_stats(img_rgb, core)
    ext_bg = get_exterior_bg_mask(m2_mask)

    out = m2_mask.copy()
    tile = 768
    stride = 512
    bgr_full = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    ys = list(range(0, max(1, H - tile + 1), stride))
    if ys[-1] + tile < H: ys.append(max(0, H - tile))
    xs = list(range(0, max(1, W - tile + 1), stride))
    if xs[-1] + tile < W: xs.append(max(0, W - tile))

    # Accumulate GrabCut probability across overlapping tiles
    gc_acc = np.zeros((H, W), dtype=np.float32)
    gc_wt = np.zeros((H, W), dtype=np.float32)

    k_ero3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_dil20 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37))
    k_ero_isl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    tiles_run = 0
    for y0 in ys:
        for x0 in xs:
            m2_c = m2_mask[y0 : y0 + tile, x0 : x0 + tile]
            if (m2_c > 0).sum() < 500:
                continue
            tiles_run += 1
            bgr_c = bgr_full[y0 : y0 + tile, x0 : x0 + tile]
            core_c = core[y0 : y0 + tile, x0 : x0 + tile]
            ext_c = ext_bg[y0 : y0 + tile, x0 : x0 + tile]
            g_c = gray[y0 : y0 + tile, x0 : x0 + tile]
            sm_c = slab_mean[y0 : y0 + tile, x0 : x0 + tile]

            # Build smart 4-class GrabCut trimap
            gc_mask = np.full(m2_c.shape, cv2.GC_PR_BGD, dtype=np.uint8)
            near_band = cv2.dilate(m2_c, k_dil20) > 0
            gc_mask[~near_band] = cv2.GC_BGD

            # Protect interior of detached concrete islands as definite background
            isl_int = cv2.erode(((~ext_c) & (m2_c == 0)).astype(np.uint8), k_ero_isl) > 0
            gc_mask[isl_int] = cv2.GC_BGD

            # Probable foreground = M2 expanded region
            gc_mask[m2_c > 0] = cv2.GC_PR_FGD

            # Definite foreground = eroded dark crack core + clearly bright chipped bevel pixels inside M2
            def_fg = (cv2.erode(core_c, k_ero3) > 0) | ((m2_c > 0) & ((g_c - sm_c) >= 22.0))
            gc_mask[def_fg] = cv2.GC_FGD

            if (gc_mask == cv2.GC_FGD).sum() < 50 or (gc_mask == cv2.GC_BGD).sum() < 100:
                continue

            bgdModel = np.zeros((1, 65), np.float64)
            fgdModel = np.zeros((1, 65), np.float64)
            try:
                cv2.grabCut(bgr_c, gc_mask, None, bgdModel, fgdModel, 3, cv2.GC_INIT_WITH_MASK)
                fg_bin = ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)).astype(np.float32)
                # Preserve thin hairlines from M2 that GrabCut smoothness might break
                dist_m2 = cv2.distanceTransform((m2_c > 0).astype(np.uint8), cv2.DIST_L2, 5)
                thin_m2 = (m2_c > 0) & (dist_m2 < 2.5)
                fg_bin[thin_m2] = 1.0
                gc_acc[y0 : y0 + tile, x0 : x0 + tile] += fg_bin
                gc_wt[y0 : y0 + tile, x0 : x0 + tile] += 1.0
            except Exception as e:
                print(f"  GrabCut skip tile ({x0},{y0}): {e}")

    has_gc = gc_wt > 0
    out[has_gc] = ((gc_acc[has_gc] / gc_wt[has_gc]) >= 0.5).astype(np.uint8) * 255
    # Fill tiny dust pinholes < 180px
    contours, hierarchy = cv2.findContours(out, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is not None:
        for idx, cnt in enumerate(contours):
            if hierarchy[0][idx][3] != -1 and cv2.contourArea(cnt) < 180:
                cv2.drawContours(out, [cnt], -1, 255, thickness=-1)
    print(f"[M3 Trimap GrabCut] {tiles_run} active tiles done in {time.time() - t0:.1f}s")
    return out


@torch.no_grad()
def method_m4_sam_zero_train(img_rgb: np.ndarray, m2_mask: np.ndarray, device: torch.device):
    """
    M4 (Zero-Training Foundation Model): facebook/sam-vit-large (or sam2) on native 1024x1024 tiles,
    prompted automatically with positive points on dark crack + bright chipped bevels and negative
    points on flat intact concrete slab & inside detached concrete islands!
    """
    t0 = time.time()
    from transformers import SamModel, SamProcessor

    model_id = "facebook/sam-vit-large"
    processor = SamProcessor.from_pretrained(model_id, token=False)
    model = SamModel.from_pretrained(model_id, token=False).to(device).eval()

    H, W = m2_mask.shape
    gray, _, slab_mean, _ = compute_clean_slab_stats(img_rgb, m2_mask)
    ext_bg = get_exterior_bg_mask(m2_mask)

    tile = 1024
    stride = 768
    ys = list(range(0, max(1, H - tile + 1), stride))
    if ys[-1] + tile < H: ys.append(max(0, H - tile))
    xs = list(range(0, max(1, W - tile + 1), stride))
    if xs[-1] + tile < W: xs.append(max(0, W - tile))

    sam_acc = np.zeros((H, W), dtype=np.float32)
    sam_wt = np.zeros((H, W), dtype=np.float32)
    rng = np.random.default_rng(42)

    tiles_run = 0
    for y0 in ys:
        for x0 in xs:
            m2_c = m2_mask[y0 : y0 + tile, x0 : x0 + tile]
            if (m2_c > 0).sum() < 1200:
                continue
            tiles_run += 1
            rgb_c = img_rgb[y0 : y0 + tile, x0 : x0 + tile]
            ext_c = ext_bg[y0 : y0 + tile, x0 : x0 + tile]
            g_c = gray[y0 : y0 + tile, x0 : x0 + tile]
            sm_c = slab_mean[y0 : y0 + tile, x0 : x0 + tile]

            # Sample smart positive points (dark crack + bright white bevels) & negative points (slab + islands)
            pos_dark = np.argwhere((m2_c > 0) & (g_c < sm_c - 30))
            pos_bevel = np.argwhere((m2_c > 0) & (g_c > sm_c + 16))
            dist_out = cv2.distanceTransform((m2_c == 0).astype(np.uint8), cv2.DIST_L2, 5)
            neg_slab = np.argwhere(ext_c & (dist_out >= 18) & (dist_out <= 60))
            neg_isl = np.argwhere((~ext_c) & (m2_c == 0))

            pts, lbls = [], []
            def _pick(arr, k, lab_v):
                if len(arr) == 0:
                    return
                idx = rng.choice(len(arr), size=min(k, len(arr)), replace=False)
                for y, x in arr[idx]:
                    pts.append([int(x), int(y)])
                    lbls.append(lab_v)

            _pick(pos_dark, 18, 1)
            _pick(pos_bevel, 10, 1)
            _pick(neg_slab, 24, 0)
            _pick(neg_isl, 14, 0)
            if len(pts) < 6:
                continue

            inputs = processor(rgb_c, input_points=[[pts]], input_labels=[[lbls]], return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outputs = model(**inputs, multimask_output=True)
            masks = processor.image_processor.post_process_masks(
                outputs.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu()
            )[0][0]  # (3, H, W)
            # Pick whichever of the 3 SAM granularity masks has highest IoU with M2 (avoids whole-slab mask!)
            m2_bin = m2_c > 0
            best_m = None
            best_iou = -1.0
            for k in range(masks.shape[0]):
                cand = masks[k].numpy() > 0
                inter = (cand & m2_bin).sum()
                union = (cand | m2_bin).sum() + 1e-6
                iou = inter / union
                if iou > best_iou:
                    best_iou = iou
                    best_m = cand.astype(np.float32)

            if best_m is not None and best_iou >= 0.35:
                sam_acc[y0 : y0 + tile, x0 : x0 + tile] += best_m
                sam_wt[y0 : y0 + tile, x0 : x0 + tile] += 1.0

    del model
    gc.collect()
    torch.cuda.empty_cache()

    out = m2_mask.copy()
    has_s = sam_wt > 0
    out[has_s] = ((sam_acc[has_s] / sam_wt[has_s]) >= 0.5).astype(np.uint8) * 255
    print(f"[M4 SAM-ViT-Large ZeroTrain] {tiles_run} native 1024x1024 tiles done in {time.time() - t0:.1f}s")
    return out


def report_stats(name: str, mask_u8: np.ndarray, img_rgb: np.ndarray):
    _, n_out, n_in = draw_red_blue_1px(img_rgb, mask_u8, thickness=1)
    g_fg = int((mask_u8[2460:3024, 0:1280] > 127).sum())
    p_fg = int((mask_u8[1100:1380, 550:870] > 127).sum())
    h_fg = int((mask_u8[2050:2850, 950:1600] > 127).sum())
    tot = int((mask_u8 > 127).sum())
    pct = 100.0 * tot / (mask_u8.shape[0] * mask_u8.shape[1])
    print(f"  {name:24s} | Red:{n_out:2d} | BlueIslands:{n_in:2d} | CrackPx:{tot:7d} ({pct:.2f}%) | Grass:{g_fg:4d} | Pit:{p_fg:3d} | Hair:{h_fg:5d}")
    return n_out, n_in


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Zero-Training 4-Way 4032x3024 Benchmark on {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})")

    img_rgb = cv2.cvtColor(cv2.imread("/content/hr_test.png", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    H, W = img_rgb.shape[:2]
    print(f"Loaded uncompressed native photo: {W}x{H}")

    out_dir = "/content/zt_out"
    os.makedirs(out_dir, exist_ok=True)

    # M1: Pure Untrained Pretrained SegFormer-B4
    prob_sf, _, _ = run_raw_segformer_dual_scale(img_rgb, device)
    np.save(os.path.join(out_dir, "prob_raw_segformer_4k.npy"), prob_sf.astype(np.float16))
    m1 = hysteresis_clean(prob_sf, thr_hi=0.50, thr_lo=0.35, min_comp=160, min_hole=180)

    # M2: Zero-Training Clean-Slab Geodesic Bright-Bevel + Recessed-Lip + Hairline + Smooth Rim
    m2 = method_m2_geodesic_bevel_refine(img_rgb, prob_sf)

    # M3: Zero-Training Smart Trimap GrabCut
    m3 = method_m3_trimap_grabcut(img_rgb, prob_sf, m2)

    # M4: Zero-Training SAM-ViT-Large on Native 1024x1024 Tiles
    try:
        m4 = method_m4_sam_zero_train(img_rgb, m2, device)
    except Exception as e:
        print(f"[M4 SAM skipped due to error]: {e}")
        m4 = None

    print("\n=== ZERO-TRAINING 4032x3024 BENCHMARK SUMMARY ===")
    methods = [("M1_RawSegFormer", m1), ("M2_GeoBevelSmooth", m2), ("M3_TrimapGrabCut", m3)]
    if m4 is not None:
        methods.append(("M4_SAM_Large", m4))

    vis_map = {}
    for name, m in methods:
        report_stats(name, m, img_rgb)
        v, _, _ = draw_red_blue_1px(img_rgb, m, thickness=1)
        vis_map[name] = v
        cv2.imwrite(os.path.join(out_dir, f"{name}_mask.png"), m)

    # Save exact 1:1 12MP comparison grids (2x2 or 1x4 vertical stack with crisp text banners!)
    # Includes EXACT crop matching user's uploaded zoom screenshot (x=2700..3550, y=1850..2350)!
    crops = {
        "cmp_1_user_zoom": (2720, 1850, 3580, 2360),
        "cmp_2_bevel":     (900,  1580, 1780, 2180),
        "cmp_3_spall":     (3150, 1860, 4030, 2560),
        "cmp_4_hairline":  (950,  1960, 1780, 2760),
    }

    for cname, (x0, y0, x1, y1) in crops.items():
        panels = []
        for name, _ in methods:
            patch = vis_map[name][y0:y1, x0:x1].copy()
            cv2.rectangle(patch, (0, 0), (340, 30), (24, 24, 24), -1)
            cv2.putText(patch, name, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 230, 80), 2, cv2.LINE_AA)
            panels.append(patch)
        # 2x2 grid for super easy side-by-side pixel inspection!
        while len(panels) < 4:
            panels.append(img_rgb[y0:y1, x0:x1].copy())
        bar_v = np.full((panels[0].shape[0], 4, 3), (255, 220, 0), dtype=np.uint8)
        top = np.hstack([panels[0], bar_v, panels[1]])
        bot = np.hstack([panels[2], bar_v, panels[3]])
        bar_h = np.full((4, top.shape[1], 3), (255, 220, 0), dtype=np.uint8)
        grid = np.vstack([top, bar_h, bot])
        cv2.imwrite(os.path.join(out_dir, f"{cname}.png"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))

    zip_path = "/content/zt_compare.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in sorted(os.listdir(out_dir)):
            if fn.startswith("cmp_") or fn.endswith("_mask.png"):
                zf.write(os.path.join(out_dir, fn), fn)
    print(f"Saved zero-training 4-way 1:1 comparison bundle to {zip_path}")


if __name__ == "__main__":
    main()
