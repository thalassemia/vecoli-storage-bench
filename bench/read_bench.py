"""Read benchmark runner: one (engine, format, query) per process.

    python -m bench.read_bench --engine duckdb --fmt parquet --query bulk_idx --reps 3 [--cold]

``--cold`` streams every *other* dataset directory through the page cache
first (macOS ``purge`` needs root), so the first repetition reads this
format's files mostly from SSD. Later repetitions are warm.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import time

from bench.write_bench import PeakRSS


def evict(datasets_root: str, keep: str, budget_bytes: int = 20 << 30) -> None:
    buf = bytearray(8 << 20)
    read = 0
    for fmt in sorted(os.listdir(datasets_root)):
        d = os.path.join(datasets_root, fmt)
        if fmt == keep or not os.path.isdir(d):
            continue
        for root, _, files in os.walk(d):
            for f in files:
                with open(os.path.join(root, f), "rb", buffering=0) as fh:
                    while (n := fh.readinto(buf)):
                        read += n
                if read > budget_bytes:
                    return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, choices=["duckdb", "polars", "zarr", "xarray"])
    ap.add_argument("--fmt", default="parquet")
    ap.add_argument("--query", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cold", action="store_true")
    ap.add_argument("--pipeline", default="zarrs", choices=["zarrs", "default"])
    ap.add_argument("--root", default="data/datasets")
    ap.add_argument("--results", default="results/read.jsonl")
    args = ap.parse_args()

    import zarr

    if args.pipeline == "zarrs":
        zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"})
    from bench.queries import QUERIES, Ctx

    from bench import fsutil

    remote = fsutil.is_uri(args.root)
    if args.cold and not remote:
        evict(args.root, args.fmt)
    # With a bucket, "cold" = a fresh process: no fsspec/DuckDB/Polars caches.
    import warnings

    warnings.filterwarnings("ignore", message="Array is unsupported by ZarrsCodecPipeline")
    times, fp, peak = [], None, 0.0
    for rep in range(args.reps):
        ctx = Ctx(args.root, args.engine, args.fmt)  # fresh connection / pools each rep
        with PeakRSS() as mem:
            t = time.perf_counter()
            fp = QUERIES[args.query](ctx)
            times.append(time.perf_counter() - t)
        peak = max(peak, (mem.peak - mem.base) / 1e6)
        if ctx.conn is not None:
            ctx.conn.close()
        ctx.pool.shutdown()
    res = {"engine": args.engine, "fmt": args.fmt, "pipeline": (("default" if remote else args.pipeline) if args.engine in ("zarr", "xarray") else None),
           "query": args.query, "cold": args.cold, "storage": fsutil.protocol(args.root), "remote_io": fsutil.remote_io() if remote else None, "times": times, "first_s": times[0],
           "best_s": min(times), "median_s": sorted(times)[len(times) // 2],
           "peak_rss_delta_mb": peak, "fingerprint": [fp[0], str(fp[1])]}
    print(json.dumps(res), flush=True)
    with open(args.results, "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
