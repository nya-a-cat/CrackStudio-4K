import os
import subprocess
import urllib.request

blender_dir = "/content/blender"
blender_bin = os.path.join(blender_dir, "blender")
if not os.path.exists(blender_bin):
    url = "https://download.blender.org/release/Blender4.2/blender-4.2.7-linux-x64.tar.xz"
    tar_path = "/content/blender.tar.xz"
    print("Downloading", url)
    subprocess.run(["wget", "-q", "-O", tar_path, url], check=True)
    os.makedirs(blender_dir, exist_ok=True)
    print("Extracting Blender 4.2.7...")
    subprocess.run(["tar", "-xf", tar_path, "-C", blender_dir, "--strip-components=1"], check=True)
    os.remove(tar_path)

res = subprocess.run([blender_bin, "--version"], capture_output=True, text=True, check=True)
print(res.stdout.strip())

# Verify Cycles CUDA device detection on Tesla T4
check_py = """
import bpy
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'CUDA'
prefs.get_devices()
for d in prefs.devices:
    print('CYCLES_DEV:', d.type, d.name, d.use)
"""
with open("/content/check_cycles.py", "w") as f:
    f.write(check_py)
res2 = subprocess.run([blender_bin, "--background", "--python", "/content/check_cycles.py"], capture_output=True, text=True)
for line in res2.stdout.splitlines():
    if "CYCLES_DEV:" in line:
        print(line)
if res2.returncode != 0:
    print("STDERR:", res2.stderr[-800:])
