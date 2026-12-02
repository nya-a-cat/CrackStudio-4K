import numpy as np

p = np.load("/content/sim2real_out/user_prob.npy").astype(np.float32)
hair = p[525:630, 270:345]
arc = p[490:570, 910:985]
grass = p[640:768, 0:320]
pit = p[280:350, 140:220]
for name, arr in [("hairline_s2r6", hair), ("spall_arc_s2r5", arc), ("grass", grass), ("pit", pit)]:
    qs = np.percentile(arr, [50, 90, 95, 99, 100])
    print(f"{name:15s} | p50={qs[0]:.3f} p90={qs[1]:.3f} p95={qs[2]:.3f} p99={qs[3]:.3f} max={qs[4]:.3f} | >=0.15:{int((arr>=0.15).sum())} >=0.25:{int((arr>=0.25).sum())} >=0.35:{int((arr>=0.35).sum())}")
