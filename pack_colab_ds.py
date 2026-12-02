import os
import zipfile
import cv2
import numpy as np

d = np.load("/content/synth_ds_3d.npz")
out_zip = "/content/synth_3d_dataset_400.zip"
with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    for split, img_k, msk_k in [("train", "tr_imgs", "tr_msks"), ("val", "val_imgs", "val_msks")]:
        imgs, msks = d[img_k], d[msk_k]
        for i in range(len(imgs)):
            ok, jpg = cv2.imencode(
                ".jpg",
                cv2.cvtColor(imgs[i], cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 95],
            )
            if ok:
                zf.writestr(f"{split}/images/{i:04d}.jpg", jpg.tobytes())
            ok2, png = cv2.imencode(".png", msks[i])
            if ok2:
                zf.writestr(f"{split}/masks/{i:04d}.png", png.tobytes())

sz_mb = os.path.getsize(out_zip) / (1024.0 * 1024.0)
print(f"Packed {out_zip} ({sz_mb:.2f} MB) | drive_mounted={os.path.exists('/content/drive/MyDrive')}")
