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
    ap.add_argument("--unsharded", action="store_true", help="plain chunks, no zarr sharding (Icechunk-native)")
    ap.add_argument("--chunk-mib", type=float, default=None, help="chunk size (default 1, or 4 with --unsharded)")
    args = ap.parse_args()
    import zarr

    if args.pipeline == "zarrs":
        zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline", "threading.max_workers": args.workers})
    else:
        zarr.config.set({"threading.max_workers": args.workers})
    from bench.zarr_compact import compact_cell, compacted_path

    from bench import fsutil

    if not fsutil.is_uri(args.out):
        os.makedirs(args.out, exist_ok=True)
    dst = compacted_path(fsutil.join(args.out, os.path.basename(args.src.rstrip("/"))), args.store)
    for p in (dst, dst + ".tmp"):
        fsutil.rm(p)
    in_bytes, in_files = du(args.src)
    r0 = resource.getrusage(resource.RUSAGE_SELF)
    with PeakRSS() as mem:
        t = time.perf_counter()
        cmib = args.chunk_mib or (4.0 if args.unsharded else 1.0)
        compact_cell(args.src, dst, store=args.store, workers=args.workers, sharded=not args.unsharded,
                     inner_chunk_bytes=int(cmib * (1 << 20)))
        wall = time.perf_counter() - t
    r1 = resource.getrusage(resource.RUSAGE_SELF)
    out_bytes, out_files = fsutil.du(dst)
    res = {"src": args.src, "store": args.store + ("-native" if args.unsharded else ""), "workers": args.workers,
           "pipeline": args.pipeline, "chunk_mib": cmib,
           "wall_s": wall, "cpu_s": (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime),
           "peak_rss_delta_mb": (mem.peak - mem.base) / 1e6, "in_bytes": in_bytes, "in_files": in_files,
           "out_bytes": out_bytes, "out_files": out_files,
           "src_storage": fsutil.protocol(args.src), "dst_storage": fsutil.protocol(args.out)}
    print(json.dumps(res), flush=True)
    with open(args.results, "a") as f:
        f.write(json.dumps(res) + "\n")
    fsutil.rm(dst)


if __name__ == "__main__":
    main()
