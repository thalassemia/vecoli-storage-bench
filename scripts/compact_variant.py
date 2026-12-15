"""Compact every cell of a zarr-sharded dataset into a new format directory.

    python scripts/compact_variant.py --src data/datasets/zarr-sharded \
        --dst data/datasets/zarr-compact-icechunk-u4 --store icechunk --unsharded --chunk-mib 4
"""
import argparse
import json
import os
import time

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import zarr  # noqa: E402

from bench.zarr_compact import compact_cell, compacted_path
from bench.zarr_reader import list_cells

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--dst", required=True)
ap.add_argument("--store", default="icechunk", choices=["icechunk", "zip", "dir"])
ap.add_argument("--unsharded", action="store_true")
ap.add_argument("--chunk-mib", type=float, default=1.0)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--results", default=None, help="append per-cell timings (JSONL)")
a = ap.parse_args()
zarr.config.set({"threading.max_workers": a.workers})
for path, _ in list_cells(a.src, "bench"):
    rel = os.path.relpath(path, a.src)
    dst = compacted_path(os.path.join(a.dst, rel), a.store)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    t = time.perf_counter()
    compact_cell(path, dst, store=a.store, workers=a.workers, sharded=not a.unsharded,
                 inner_chunk_bytes=int(a.chunk_mib * (1 << 20)))
    dt = time.perf_counter() - t
    nfiles = sum(len(f) for _, _, f in os.walk(dst)) if os.path.isdir(dst) else 1
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(dst) for f in fs) if os.path.isdir(dst) else os.path.getsize(dst)
    rec = {"dst_fmt": os.path.basename(a.dst.rstrip("/")), "store": a.store, "sharded": not a.unsharded,
           "chunk_mib": a.chunk_mib, "workers": a.workers, "cell": rel, "seconds": round(dt, 3),
           "files": nfiles, "mb": round(size / 1e6, 1)}
    print(json.dumps(rec), flush=True)
    if a.results:
        with open(a.results, "a") as f:
            f.write(json.dumps(rec) + "\n")
