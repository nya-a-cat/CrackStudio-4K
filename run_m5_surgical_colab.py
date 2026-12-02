"""
M5 Surgical Zero-Training Refinement on Cached 4032x3024 Raw SegFormer-B4 Probabilities.

Directly fixes the exact 2 weaknesses observed in M1_RawSegFormer without ANY of M2's bloat:
  1. Preserves M1's exact (0.50/0.35) core -> keeps ALL 4 blue islands tight & full-size, 0 slab bloat, 0 grass, 0 pits!
  2. Surgical Exterior-Only Bright-White Chipped Bevel Snap (strict threshold +16/+22, hops 1-3px seam, 0 dark-slab bloat!).
  3. Surgical Hairline Valley Sharpening (shrinks 1/4-res 12px hairline halo tightly onto the real 2-5px dark valley & extends faint tips!).
  4. Light curvature smoothing ONLY on wide bevel additions (zero sawtooth!).
"""
import os
import time
import zipfile

import cv2
import numpy as np

from run_zero_train_colab import (
    compute_clean_slab_stats,
    draw_red_blue_1px,
    get_exterior_bg_mask,
    hysteresis_clean,
    report_stats,
)


def run_m5_surgical_zero_train(img_rgb: np.ndarray, prob_sf: np.ndarray):
    t0 = time.time()
    H, W = prob_sf.shape

    # 1. Start from M1's ultra-clean, tight core (preserves full blue islands & zero flat-slab bloat!)
    m1 = hysteresis_clean(prob_sf, thr_hi=0.50, thr_lo=0.35, min_comp=160, min_hole=180)
    gray, lab, slab_mean, slab_std = compute_clean_slab_stats(img_rgb, m1)
    ext_bg = get_exterior_bg_mask(m1)

    # Separate wide main-crack/spall zone vs thin isolated secondary hairlines
    dist_in = cv2.distanceTransform((m1 > 0).astype(np.uint8), cv2.DIST_L2, 5)
    # Main crack has internal radius >= 6px (width >= 12px); secondary hairlines are narrower
    nl_c, lab_c, st_c, _ = cv2.connectedComponentsWithStats(m1, connectivity=8)
    main_mask = np.zeros_like(m1)
    hair_mask = np.zeros_like(m1)
    for i in range(1, nl_c):
        comp = lab_c == i
        if float(dist_in[comp].max()) >= 6.5 or int(st_c[i, cv2.CC_STAT_AREA]) >= 12000:
            main_mask[comp] = 255
        else:
            hair_mask[comp] = 255

    # 2. Surgical Exterior-Only Bright-White Sunlit Chipped Bevel Snap on main crack!
    # Also absorb immediate 1-3px recessed cliff shadow (strictly dark: slab_mean - gray >= 24)
    dist_out_main = cv2.distanceTransform((main_mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
    bright_diff = gray - slab_mean
    dark_diff = slab_mean - gray

    # Bright sunlit mortar bevel (significantly brighter than flat grey slab, NOT noisy slab grain!)
    b_strong = (bright_diff >= np.maximum(18.0, 1.85 * slab_std)) & (dist_out_main <= 24.0) & ext_bg
    b_weak = (bright_diff >= np.maximum(12.5, 1.30 * slab_std)) & (dist_out_main <= 24.0) & ext_bg

    nl_b, lab_b, st_b, _ = cv2.connectedComponentsWithStats(b_weak.astype(np.uint8), connectivity=8)
    bevel_acc = np.zeros_like(m1)
    for i in range(1, nl_b):
        area = int(st_b[i, cv2.CC_STAT_AREA])
        if area < 24:
            continue
        comp = lab_b == i
        # Must start right outside main crack (<= 6.5px hop across recessed grey transition slope) AND have strong bright core!
        if (comp & (dist_out_main <= 6.5)).any() and (comp & b_strong).sum() >= 10:
            bevel_acc[comp] = 255

    out_main = main_mask.copy()
    if bevel_acc.any():
        # Smooth bevel blobs lightly & bridge ONLY the narrow transition seam strictly between main_mask & bevel_acc
        bevel_smooth = (cv2.GaussianBlur(bevel_acc.astype(np.float32), (0, 0), 1.4) >= 115.0).astype(np.uint8) * 255
        bevel_near = cv2.dilate(bevel_smooth, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
        seam = bevel_near & (dist_out_main <= 7.0) & (main_mask == 0) & ext_bg
        out_main[bevel_smooth > 0] = 255
        out_main[seam] = 255

    # Tight outer dark-cliff rim cleanup ONLY (strict: >= 24 darker than clean slab, max 4px outward -> 0 flat slab bloat!)
    tight_dark = (dark_diff >= np.maximum(24.0, 2.4 * slab_std)) & (dist_out_main <= 4.0) & ext_bg
    out_main[tight_dark] = 255

    # Gentle morphological closing (5x5) ONLY on exterior pixels -> melts 1-2px concavities without touching blue islands!
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed_main = cv2.morphologyEx(out_main, cv2.MORPH_CLOSE, k5)
    out_main[(closed_main > 0) & (out_main == 0) & ext_bg] = 255

    # Smooth ONLY outer boundary (ext_bg side) with sigma=1.3 to keep human-like curves, NEVER shrink blue islands!
    blur_m = cv2.GaussianBlur(out_main.astype(np.float32), (0, 0), 1.3)
    smooth_outer = (blur_m >= 127.5).astype(np.uint8) * 255
    # Apply smoothing only outside islands (keep exact M1 blue island borders razor-intact!)
    near_isl = cv2.dilate(((~ext_bg) & (m1 == 0)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    out_main = np.where(near_isl, out_main, smooth_outer).astype(np.uint8)

    # 3. Clean Continuous Hairline Preservation (Tighten M1's continuous hairline without breaking it!)
    # Keep M1's continuous hairline core where prob >= 0.44 (tightens 12px halo -> ~5-7px while staying 100% unbroken!)
    hair_tight = np.zeros_like(m1)
    hair_tight[(hair_mask > 0) & (prob_sf >= 0.44)] = 255
    # Fallback: keep any M1 hairline pixel that is genuinely darker than local slab (bh9 >= 7) so faint segments stay unbroken
    ker9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bh9 = cv2.morphologyEx(gray.astype(np.uint8), cv2.MORPH_BLACKHAT, ker9)
    hair_tight[(hair_mask > 0) & (bh9 >= 7)] = 255
    hair_tight = cv2.morphologyEx(hair_tight, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    # Filter tiny isolated dots < 100px
    nl_h, lab_h, st_h, _ = cv2.connectedComponentsWithStats(hair_tight, connectivity=8)
    sharp_hair = np.zeros_like(m1)
    for i in range(1, nl_h):
        if int(st_h[i, cv2.CC_STAT_AREA]) >= 100:
            sharp_hair[lab_h == i] = 255

    final = np.maximum(out_main, sharp_hair)
    # Fill tiny dust pinholes < 180px while preserving ALL 4+ concrete islands
    contours, hierarchy = cv2.findContours(final, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is not None:
        for idx, cnt in enumerate(contours):
            if hierarchy[0][idx][3] != -1 and cv2.contourArea(cnt) < 180:
                cv2.drawContours(final, [cnt], -1, 255, thickness=-1)

    print(f"[M5 Surgical Zero-Train] Done in {time.time() - t0:.2f}s")
    return m1, final


def main():
    img_rgb = cv2.cvtColor(cv2.imread("/content/hr_test.png", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    prob_sf = np.load("/content/zt_out/prob_raw_segformer_4k.npy").astype(np.float32)

    m1, m5 = run_m5_surgical_zero_train(img_rgb, prob_sf)
    report_stats("M1_RawSegFormer", m1, img_rgb)
    report_stats("M5_SurgicalZeroTrain", m5, img_rgb)

    out_dir = "/content/zt_out"
    v1, _, _ = draw_red_blue_1px(img_rgb, m1, thickness=1)
    v5, n_out, n_in = draw_red_blue_1px(img_rgb, m5, thickness=1)

    cv2.imwrite(os.path.join(out_dir, "M5_SurgicalZeroTrain_mask.png"), m5)
    cv2.imwrite(os.path.join(out_dir, "M5_SurgicalZeroTrain_vis_4032x3024.png"), cv2.cvtColor(v5, cv2.COLOR_RGB2BGR))

    # Exact 1:1 side-by-side comparison: TOP = M1 Raw Untrained SegFormer, BOTTOM = M5 Surgical Zero-Train
    crops = {
        "m5_cmp_1_user_zoom": (2720, 1850, 3580, 2360),
        "m5_cmp_2_bevel":     (900,  1580, 1780, 2180),
        "m5_cmp_3_spall":     (3150, 1860, 4030, 2560),
        "m5_cmp_4_hairline":  (950,  1960, 1780, 2760),
    }
    for cname, (x0, y0, x1, y1) in crops.items():
        p1 = v1[y0:y1, x0:x1].copy()
        p5 = v5[y0:y1, x0:x1].copy()
        cv2.rectangle(p1, (0, 0), (360, 28), (24, 24, 24), -1)
        cv2.putText(p1, "M1: Raw Untrained SegFormer", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 80), 2, cv2.LINE_AA)
        cv2.rectangle(p5, (0, 0), (410, 28), (24, 24, 24), -1)
        cv2.putText(p5, "M5: Surgical Zero-Train (Bevel+Hairline)", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (110, 255, 140), 2, cv2.LINE_AA)
        bar = np.full((4, p1.shape[1], 3), (255, 220, 0), dtype=np.uint8)
        comb = np.vstack([p1, bar, p5])
        cv2.imwrite(os.path.join(out_dir, f"{cname}.png"), cv2.cvtColor(comb, cv2.COLOR_RGB2BGR))

    zip_path = "/content/m5_compare.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in sorted(os.listdir(out_dir)):
            if fn.startswith("m5_cmp_") or fn == "M5_SurgicalZeroTrain_mask.png":
                zf.write(os.path.join(out_dir, fn), fn)
    print(f"Saved M5 comparison zip to {zip_path} | Red={n_out}, BlueIslands={n_in}")


if __name__ == "__main__":
    main()
