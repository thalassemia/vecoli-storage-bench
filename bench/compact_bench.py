"""Compaction benchmark: compact one finished (staging-layout) cell store.

    python -m bench.compact_bench --src <cell>.zarr --store zip --workers 1

Measures wall time, CPU time (user+sys, all threads), peak RSS above baseline,
input/output bytes and output file count. Runs in its own process so the
numbers are what a separate Nextflow task would see.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import time

from bench.write_bench import PeakRSS, du


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--store", required=True, choices=["dir", "zip", "icechunk"])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--pipeline", default="zarrs", choices=["zarrs", "default"])
    ap.add_argument("--out", default="data/compact_bench")
    ap.add_argument("--results", default="results/compact.jsonl")
    args = ap.parse_args()
    import zarr

    if args.pipeline == "zarrs":
        zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline", "threading.max_workers": args.workers})
    else:
        zarr.config.set({"threading.max_workers": args.workers})
    from bench.zarr_compact import compact_cell, compacted_path

    os.makedirs(args.out, exist_ok=True)
    dst = compacted_path(os.path.join(args.out, os.path.basename(args.src)), args.store)
    for p in (dst, dst + ".tmp"):
        shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else (os.path.exists(p) and os.remove(p))
    in_bytes, in_files = du(args.src)
    r0 = resource.getrusage(resource.RUSAGE_SELF)
    with PeakRSS() as mem:
        t = time.perf_counter()
        compact_cell(args.src, dst, store=args.store, workers=args.workers)
        wall = time.perf_counter() - t
    r1 = resource.getrusage(resource.RUSAGE_SELF)
    if os.path.isdir(dst):
        out_bytes, out_files = du(dst)
    else:
        out_bytes, out_files = os.path.getsize(dst), 1
    res = {"src": args.src, "store": args.store, "workers": args.workers, "pipeline": args.pipeline,
           "wall_s": wall, "cpu_s": (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime),
           "peak_rss_delta_mb": (mem.peak - mem.base) / 1e6, "in_bytes": in_bytes, "in_files": in_files,
           "out_bytes": out_bytes, "out_files": out_files}
    print(json.dumps(res), flush=True)
    with open(args.results, "a") as f:
        f.write(json.dumps(res) + "\n")
    shutil.rmtree(dst, ignore_errors=True) if os.path.isdir(dst) else os.remove(dst)


if __name__ == "__main__":
    main()
