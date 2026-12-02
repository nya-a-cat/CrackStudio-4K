import os
import subprocess
import cv2
import numpy as np

# 1. Install opencv-python-headless & scipy inside Blender 4.2's embedded Python 3.11 (once)
b_py = "/content/blender/4.2/python/bin/python3.11"
check = subprocess.run([b_py, "-c", "import cv2, scipy"], capture_output=True)
if check.returncode != 0:
    print("Installing opencv-python-headless & scipy into Blender embedded Python 3.11...")
    subprocess.run([b_py, "-m", "pip", "install", "-q", "opencv-python-headless", "scipy"], check=True)

# 2. Extract 24 native lossless 12MP real concrete slab tiles + RGBA dry grass cutout card into /content/hr_tex_bank
tex_dir = "/content/hr_tex_bank"
os.makedirs(tex_dir, exist_ok=True)
if not os.path.exists(os.path.join(tex_dir, "slab_00.png")):
    t_rgb = cv2.cvtColor(cv2.imread("/content/hr_test.png"), cv2.COLOR_BGR2RGB)
    g_rgb = cv2.cvtColor(cv2.imread("/content/hr_gt.png"), cv2.COLOR_BGR2RGB)
    H, W = t_rgb.shape[:2]
    slabs = [
        t_rgb[0 : int(0.44 * H), 0:W],
        t_rgb[int(0.76 * H) : H, int(0.46 * W) : int(0.90 * W)],
        g_rgb[0 : int(0.29 * H), 0:W],
        g_rgb[0 : int(0.62 * H), 0 : int(0.29 * W)],
        g_rgb[int(0.57 * H) : H, int(0.62 * W) : W],
    ]
    rng = np.random.default_rng(42)
    for idx in range(24):
        s = slabs[idx % len(slabs)]
        sh, sw = s.shape[:2]
        cs = min(sh, sw, int(rng.integers(768, 1200)))
        y0 = int(rng.integers(0, sh - cs + 1))
        x0 = int(rng.integers(0, sw - cs + 1))
        crop = cv2.resize(s[y0 : y0 + cs, x0 : x0 + cs], (1024, 1024), interpolation=cv2.INTER_AREA)
        if rng.random() < 0.5: crop = crop[:, ::-1]
        if rng.random() < 0.5: crop = crop[::-1, :]
        cv2.imwrite(os.path.join(tex_dir, f"slab_{idx:02d}.png"), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))

    # Extract RGBA dry grass card for real 3D alpha-tested Cycles shadow casting
    grass_tight = t_rgb[int(0.82 * H) : H, 0 : int(0.32 * W)].copy()
    g_bg = grass_tight[0:90, -240:].mean(axis=(0, 1)).astype(np.float32)
    diff = np.linalg.norm(grass_tight.astype(np.float32) - g_bg[None, None, :], axis=2)
    hsv_g = cv2.cvtColor(grass_tight, cv2.COLOR_RGB2HSV).astype(np.float32)
    bw = np.clip((diff - 12.0) / 14.0 + (hsv_g[:, :, 1] - 20.0) / 16.0, 0.0, 1.0)
    bw = cv2.GaussianBlur(bw.astype(np.float32), (0, 0), sigmaX=1.5)
    gh, gw = grass_tight.shape[:2]
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    alpha = np.clip(bw * np.clip((yy - 14.0) / 60.0, 0, 1) * np.clip((gw - 24.0 - xx) / 120.0, 0, 1), 0, 1)
    rgba = np.dstack([grass_tight, (alpha * 255.0).astype(np.uint8)])
    rgba = cv2.resize(rgba, (1024, 512), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(tex_dir, "grass_card_rgba.png"), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    print(f"Prepared 24 native 12MP concrete slab tiles + RGBA grass card in {tex_dir}")

# 3. Launch Blender 4.2.7 LTS OptiX preview render (6 photorealistic samples)
cmd = [
    "/content/blender/blender",
    "--background",
    "--python", "/content/blender_cycles_crack_synth.py",
    "--",
    "--out_dir", "/content/cycles_preview",
    "--tex_dir", tex_dir,
    "--num_samples", "3",
    "--res", "640",
    "--spp", "32",
    "--preview",
]
res = subprocess.run(cmd, capture_output=True, text=True)
for line in res.stdout.splitlines():
    if any(k in line for k in ("[Cycles]", "mode=", "All ", "Error", "Traceback")):
        print(line)
if res.returncode != 0:
    print("BLENDER_RC:", res.returncode)
    print(res.stdout[-1500:])
    print(res.stderr[-1500:])
    raise RuntimeError("Blender Cycles preview failed!")
