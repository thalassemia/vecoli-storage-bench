"""Build multi-cell experiments for the read benchmarks by replaying real
cells through each emitter.

    python -m bench.build_datasets --variants 2 --seeds 2 --gens 4

Writes ``{out}/{format}/bench/...`` for each format in ``--formats``
(parquet / zarr-sharded / zarr-chunked / zarr-compact-{zip,icechunk,dir}).
``--out`` may be a local directory or a gs:// / s3:// prefix; compacted
formats stage batches in ``--staging-dir`` (local) and upload the compacted
cell at finalize.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import time

import zarr

from bench import fsutil
from bench.source import DEFAULT_SOURCES, cell_plan, load_source_cell

FORMATS = {
    "parquet": None,
    "zarr-sharded": {"layout": "sharded"},
    "zarr-chunked": {"layout": "chunked"},
    "zarr-sized": {"layout": "sized"},
    "zarr-compact-zip": {"layout": "sharded", "final_store": "zip"},
    "zarr-compact-icechunk": {"layout": "sharded", "final_store": "icechunk"},
    "zarr-compact-icechunk-native": {"layout": "sharded", "final_store": "icechunk", "compact_sharded": False},
    "zarr-compact-dir": {"layout": "sharded", "final_store": "dir"},
}
DEFAULT_FORMATS = "parquet,zarr-sharded,zarr-chunked"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--gens", type=int, default=4)
    ap.add_argument("--out", default="data/datasets")
    ap.add_argument("--formats", default=DEFAULT_FORMATS)
    ap.add_argument("--staging-dir", default=None, help="local staging dir for zarr-compact-* formats")
    args = ap.parse_args()
    formats = args.formats.split(",")
    zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"})

    from bench.vendored.parquet_emitter import ParquetEmitter
    from bench.zarr_emitter import ZarrEmitter

    by_source = collections.defaultdict(list)
    for v, s, agent, src in cell_plan(args.variants, args.seeds, args.gens):
        by_source[src].append((v, s, agent))
    timings = collections.defaultdict(float)
    for src, cells in sorted(by_source.items()):
        cell = load_source_cell(DEFAULT_SOURCES[src])
        for v, s, agent in cells:
            for fmt in formats:
                out_dir = fsutil.join(args.out, fmt)
                if fmt == "parquet":
                    loc = {"out_uri": out_dir} if fsutil.is_uri(out_dir) else {"out_dir": out_dir}
                    em = ParquetEmitter(loc)
                else:
                    cfg = {"out_dir": out_dir, **FORMATS[fmt]}
                    if args.staging_dir and "final_store" in cfg:
                        cfg["staging_dir"] = os.path.join(args.staging_dir, fmt)
                    em = ZarrEmitter(cfg)
                t = time.perf_counter()
                for e in cell.emit_dicts("bench", v, s, agent):
                    em.emit(e)
                em.success = True
                em.finalize()
                timings[fmt] += time.perf_counter() - t
                print(f"{fmt} v={v} s={s} agent={agent} src={src} {time.perf_counter() - t:.1f}s", flush=True)
        del cell
    fs, p = fsutil.get_fs(fsutil.join(args.out, "build_timings.json"))
    with fs.open(p, "w") as f:
        json.dump(timings, f, indent=1)


if __name__ == "__main__":
    main()
