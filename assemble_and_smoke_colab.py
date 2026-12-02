import os
import shutil
import subprocess
import sys

pkg = "/content/crack_sim2real_package"
for sub in ("checkpoints", "dataset", "results", "smoke_test_out"):
    os.makedirs(os.path.join(pkg, sub), exist_ok=True)

shutil.copy2("/content/fullres_segformer_sim2real.pt", os.path.join(pkg, "checkpoints", "fullres_segformer_sim2real.pt"))
shutil.copy2("/content/synth_3d_dataset_400.zip", os.path.join(pkg, "dataset", "synth_3d_dataset_400.zip"))
shutil.copy2("/content/synth_25d_pbr.py", os.path.join(pkg, "synth_25d_pbr.py"))
shutil.copy2("/content/train_and_eval_sim2real.py", os.path.join(pkg, "train_and_eval_sim2real.py"))
for fn in sorted(os.listdir("/content/sim2real_out")):
    if fn.endswith(".npy"):
        continue
    shutil.copy2(os.path.join("/content/sim2real_out", fn), os.path.join(pkg, "results", fn))

cmd = [
    sys.executable,
    os.path.join(pkg, "batch_auto_label.py"),
    "--input", "/content/user_sample.jpg",
    "--output", os.path.join(pkg, "smoke_test_out"),
    "--ckpt", os.path.join(pkg, "checkpoints", "fullres_segformer_sim2real.pt"),
]
res = subprocess.run(cmd, check=True, capture_output=True, text=True)
print(res.stdout)
print("Smoke test files:", sorted(os.listdir(os.path.join(pkg, "smoke_test_out"))))
print("Package root files:", sorted(os.listdir(pkg)))
