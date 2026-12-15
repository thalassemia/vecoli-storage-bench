"""Clone the 16-cell experiment into an N-variant experiment using APFS
copy-on-write clones (cp -c): no extra disk, distinct files/vnodes, so the page
cache and file-count behaviour are those of a real large experiment.

    python scripts/make_scaled.py --variants 16   # 16 variants x 2 seeds x 4 gens = 128 cells
"""
import argparse, os, re, shutil, subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--variants", type=int, default=16)
ap.add_argument("--src", default="data/datasets")
ap.add_argument("--dst", default="data/datasets_scaled")
ap.add_argument("--formats", default="parquet,zarr-sharded",
                help="also e.g. zarr-compact-zip,zarr-compact-icechunk,zarr-compact-dir")
a = ap.parse_args()
pairs = []
for fmt in a.formats.split(","):
    subs = ["history", "configuration", "success"] if fmt == "parquet" else ["history_zarr"]
    pairs += [(fmt, sub) for sub in subs]
for fmt, sub in pairs:
    base = os.path.join(a.src, fmt, "bench", sub, "experiment_id=bench")
    for v in range(a.variants):
        src_v = os.path.join(base, f"variant={v % 2}")
        dst_v = os.path.join(a.dst, fmt, "bench", sub, "experiment_id=bench", f"variant={v}")
        if os.path.exists(dst_v):
            continue
        os.makedirs(os.path.dirname(dst_v), exist_ok=True)
        subprocess.run(["cp", "-c", "-R", src_v, dst_v], check=True)
print("done")
