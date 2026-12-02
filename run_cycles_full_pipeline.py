import os
import subprocess
import sys

ds_dir = "/content/cycles_ds_260"
img_dir = os.path.join(ds_dir, "images")
os.makedirs(ds_dir, exist_ok=True)

existing = len([f for f in os.listdir(img_dir) if f.endswith(".png")]) if os.path.exists(img_dir) else 0
if existing < 260:
    print(f"=== Stage 1/2: Rendering 260 real Blender 4.2 Cycles OptiX samples to {ds_dir} ===")
    cmd_b = [
        "/content/blender/blender",
        "--background",
        "--python", "/content/blender_cycles_crack_synth.py",
        "--",
        "--out_dir", ds_dir,
        "--tex_dir", "/content/hr_tex_bank",
        "--num_samples", "260",
        "--res", "640",
        "--spp", "32",
        "--seed", "4032",
    ]
    proc = subprocess.Popen(cmd_b, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        if any(k in line for k in ("[Cycles]", "[Cycles Dataset]", "All ", "Error", "Traceback")):
            print(line.rstrip(), flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Blender Cycles render failed with exit code {rc}")
else:
    print(f"Reusing existing {existing} Cycles samples in {ds_dir}")

print("\n=== Stage 2/2: Training FullResSegFormerHR-B4 & Running Native 4032x3024 Dual-Scale Inference ===")
env = os.environ.copy()
env["CYCLES_DS_DIR"] = ds_dir
cmd_t = [sys.executable, "-u", "/content/train_and_eval_hr_sim2real.py", "--cycles_dir", ds_dir, "--steps", "720"]
proc2 = subprocess.Popen(cmd_t, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
for line in proc2.stdout:
    print(line.rstrip(), flush=True)
rc2 = proc2.wait()
if rc2 != 0:
    raise RuntimeError(f"Training/4K eval failed with exit code {rc2}")
print("END-TO-END CYCLES + 4032x3024 PIPELINE SUCCEEDED!")
