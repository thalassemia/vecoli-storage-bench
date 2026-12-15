"""Run every (engine, format, pipeline) x query combination in its own process.

    uv run python scripts/run_read.py [--queries q1,q2] [--combos duckdb:parquet,...] [--reps 3]
"""
import argparse
import os
import subprocess
import sys

COMBOS = [
    ("duckdb", "parquet", "zarrs"),
    ("polars", "parquet", "zarrs"),
    ("zarr", "zarr-sharded", "zarrs"),
    ("zarr", "zarr-chunked", "zarrs"),
    ("zarr", "zarr-sharded", "default"),
    ("xarray", "zarr-sharded", "zarrs"),
]

if __name__ == "__main__":
    sys.path.insert(0, ".")
    from bench.queries import QUERIES

    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default=",".join(QUERIES))
    ap.add_argument("--combos", default=None, help="engine:fmt[:pipeline],...")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--results", default="results/read.jsonl")
    ap.add_argument("--root", default="data/datasets")
    args = ap.parse_args()
    combos = COMBOS
    if args.combos:
        combos = []
        for c in args.combos.split(","):
            p = c.split(":")
            combos.append((p[0], p[1], p[2] if len(p) > 2 else "zarrs"))
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from bench import fsutil

    missing = sorted({fmt for _, fmt, _ in combos if not fsutil.exists(fsutil.join(args.root, fmt))})
    if missing:  # e.g. a format left out of the build: skip instead of recording empty results
        print("skipping formats not found under", args.root, ":", ", ".join(missing), flush=True)
        combos = [c for c in combos if c[1] not in missing]
    for q in args.queries.split(","):
        for engine, fmt, pipe in combos:
            cmd = [sys.executable, "-W", "ignore", "-m", "bench.read_bench", "--engine", engine, "--fmt", fmt,
                   "--query", q, "--reps", str(args.reps), "--cold", "--pipeline", pipe, "--results", args.results,
                   "--root", args.root]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
                line = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr.strip()[-400:]
                print(q, engine, fmt, pipe, "->", line[:300], flush=True)
            except subprocess.TimeoutExpired:
                print(q, engine, fmt, pipe, "-> TIMEOUT", flush=True)
                with open(args.results, "a") as f:
                    import json
                    f.write(json.dumps({"engine": engine, "fmt": fmt, "pipeline": pipe, "query": q,
                                        "timeout_s": args.timeout}) + "\n")
