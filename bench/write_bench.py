"""Write benchmark: replay one real cell through an emitter.

Usage::

    python -m bench.write_bench --emitter parquet --source 0 [--threaded 0] [--steps N]

Prints one JSON result line (and appends it to results/write.jsonl).

Measured:
- ``wall_s``: emit loop + finalize (pure emitter throughput, no sim compute)
- ``emit_s``: time spent inside emit() calls (includes waits on the writer)
- ``finalize_s``
- ``writer_s``: total time the writer spent encoding+writing batches
- ``max_emit_ms``: worst single emit() call (stall at a flush)
- ``bytes``, ``files``: on-disk footprint of the history output
- ``peak_rss_delta_mb``: peak RSS above the post-load baseline
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time

import psutil

EMITTERS = {
    # name: (kind, config overrides, codec pipeline)
    "parquet": ("parquet", {}, None),
    "zarr-sharded": ("zarr", {"layout": "sharded"}, None),
    "zarr-sharded-zarrs": ("zarr", {"layout": "sharded"}, "zarrs"),
    "zarr-chunked": ("zarr", {"layout": "chunked"}, None),
    "zarr-chunked-zarrs": ("zarr", {"layout": "chunked"}, "zarrs"),
    "zarr-sharded-blosc-zarrs": ("zarr", {"layout": "sharded", "compressor": "blosc"}, "zarrs"),
    "xarray-sharded-zarrs": ("xarray", {"layout": "sharded"}, "zarrs"),
    "zarr-sized": ("zarr", {"layout": "sized"}, "zarrs"),
    "zarr-sized-compact-zip": ("zarr", {"layout": "sized", "final_store": "zip"}, "zarrs"),
    "zarr-compact-dir": ("zarr", {"layout": "sharded", "final_store": "dir"}, "zarrs"),
    "zarr-compact-zip": ("zarr", {"layout": "sharded", "final_store": "zip"}, "zarrs"),
    "zarr-compact-icechunk": ("zarr", {"layout": "sharded", "final_store": "icechunk"}, "zarrs"),
    "zarr-compact-icechunk-native": ("zarr", {"layout": "sharded", "final_store": "icechunk", "compact_sharded": False},
                                     "zarrs"),
}


def set_pipeline(name):
    import zarr

    if name == "zarrs":
        zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"})


class PeakRSS:
    def __init__(self):
        self.proc = psutil.Process()
        self.peak = self.proc.memory_info().rss
        self._stop = threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(0.02)

    def __enter__(self):
        self.base = self.proc.memory_info().rss
        self.t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self.t.join()


def du(path):
    from bench import fsutil

    if fsutil.is_uri(path):
        return fsutil.du(path)
    total = files = 0
    for root, _, fs in os.walk(path):
        for f in fs:
            total += os.path.getsize(os.path.join(root, f))
            files += 1
    return total, files


def make_emitter(name, out_dir, threaded, batch_size, staging_dir=None):
    kind, overrides, pipeline = EMITTERS[name]
    set_pipeline(pipeline)
    writer_times = []
    if kind == "parquet":
        import bench.vendored.parquet_emitter as pe

        orig = pe.json_to_parquet

        def timed(*a, **k):
            t = time.perf_counter()
            try:
                return orig(*a, **k)
            finally:
                writer_times.append(time.perf_counter() - t)

        pe.json_to_parquet = timed
        from bench import fsutil

        loc = {"out_uri": out_dir} if fsutil.is_uri(out_dir) else {"out_dir": out_dir}
        em = pe.ParquetEmitter({**loc, "threaded": threaded, "batch_size": batch_size})
    else:
        from bench.zarr_emitter import XarrayZarrEmitter, ZarrEmitter

        cls = XarrayZarrEmitter if kind == "xarray" else ZarrEmitter
        extra = {"staging_dir": staging_dir} if staging_dir and overrides.get("final_store") else {}
        em = cls({"out_dir": out_dir, "threaded": threaded, "batch_size": batch_size, **overrides, **extra})
        orig = em._write_batch

        def timed(*a, **k):
            t = time.perf_counter()
            try:
                return orig(*a, **k)
            finally:
                writer_times.append(time.perf_counter() - t)

        em._write_batch = timed
    return em, writer_times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emitter", required=True, choices=list(EMITTERS))
    ap.add_argument("--source", type=int, default=0)
    ap.add_argument("--threaded", type=int, default=1)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=400)
    ap.add_argument("--out", default="data/write", help="local dir or gs:// / s3:// prefix")
    ap.add_argument("--staging-dir", default=None,
                    help="local staging for zarr-compact-* (default: system temp when --out is a bucket)")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--results", default="results/write.jsonl")
    args = ap.parse_args()

    from bench.source import DEFAULT_SOURCES, load_source_cell

    cell = load_source_cell(DEFAULT_SOURCES[args.source], max_steps=args.steps)
    emits = list(cell.emit_dicts("bench", 0, 0, "0" * (args.source + 1)))
    from bench import fsutil

    out_dir = fsutil.join(args.out, f"{args.emitter}-t{args.threaded}-s{args.source}")
    fsutil.rm(out_dir)
    em, writer_times = make_emitter(args.emitter, out_dir, bool(args.threaded), args.batch_size,
                                    args.staging_dir)

    emit_s = 0.0
    max_emit = 0.0
    with PeakRSS() as mem:
        t0 = time.perf_counter()
        for e in emits:
            t = time.perf_counter()
            em.emit(e)
            dt = time.perf_counter() - t
            emit_s += dt
            max_emit = max(max_emit, dt)
        em.success = True
        tf = time.perf_counter()
        em.finalize()
        t1 = time.perf_counter()
    nbytes, nfiles = du(fsutil.join(out_dir, "bench"))
    res = {
        "emitter": args.emitter,
        "threaded": bool(args.threaded),
        "source": args.source,
        "steps": cell.n_steps,
        "batch_size": args.batch_size,
        "wall_s": t1 - t0,
        "emit_s": emit_s,
        "finalize_s": t1 - tf,
        "writer_s": sum(writer_times),
        "max_emit_ms": max_emit * 1e3,
        "bytes": nbytes,
        "files": nfiles,
        "peak_rss_delta_mb": (mem.peak - mem.base) / 1e6,
        "compact_s": getattr(em, "compact_s", 0.0),
        "storage": fsutil.protocol(args.out),
        "buffer_peak_mb": getattr(em, "buffer_peak_bytes", 0) / 1e6,
    }
    print(json.dumps(res))
    os.makedirs(os.path.dirname(args.results) or ".", exist_ok=True)
    with open(args.results, "a") as f:
        f.write(json.dumps(res) + "\n")
    if not args.keep:
        fsutil.rm(out_dir)


if __name__ == "__main__":
    main()
