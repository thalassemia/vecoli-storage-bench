"""Server-side copy of a 16-cell bucket dataset into N variants (bucket analogue
of scripts/make_scaled.py). Copies variant=0/1 directories to variant=k.

    python cloud/scale_dataset.py --src gs://b/p/datasets --dst gs://b/p/datasets_scaled --variants 16
"""
import argparse, os, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--dst", required=True)
ap.add_argument("--variants", type=int, default=16)
ap.add_argument("--formats", default="parquet,zarr-compact-zip,zarr-compact-icechunk")
a = ap.parse_args()
subs = {"parquet": ["history", "configuration", "success"]}
for fmt in a.formats.split(","):
    for sub in subs.get(fmt, ["history_zarr"]):
        for v in range(a.variants):
            s = f"{a.src}/{fmt}/bench/{sub}/experiment_id=bench/variant={v % 2}"
            d = f"{a.dst}/{fmt}/bench/{sub}/experiment_id=bench/variant={v}"
            if a.src.startswith("gs://"):
                cmd = ["gcloud", "storage", "cp", "-r", s + "/*", d + "/"]
            else:
                cmd = ["aws", "s3", "cp", "--recursive", "--only-show-errors", s, d]
            print(" ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)
