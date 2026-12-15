"""Build multi-cell experiments for the read benchmarks by replaying real
cells through each emitter.

    python -m bench.build_datasets --variants 2 --seeds 2 --gens 4

Writes ``data/datasets/{format}/bench/...`` for format in
parquet / zarr-sharded / zarr-chunked.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import time

import zarr

from bench.source import DEFAULT_SOURCES, cell_plan, load_source_cell

FORMATS = {
    "parquet": None,
    "zarr-sharded": {"layout": "sharded"},
    "zarr-chunked": {"layout": "chunked"},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--gens", type=int, default=4)
    ap.add_argument("--out", default="data/datasets")
    ap.add_argument("--formats", default=",".join(FORMATS))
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
                out_dir = os.path.join(args.out, fmt)
                if fmt == "parquet":
                    em = ParquetEmitter({"out_dir": out_dir})
                else:
                    em = ZarrEmitter({"out_dir": out_dir, **FORMATS[fmt]})
                t = time.perf_counter()
                for e in cell.emit_dicts("bench", v, s, agent):
                    em.emit(e)
                em.success = True
                em.finalize()
                timings[fmt] += time.perf_counter() - t
                print(f"{fmt} v={v} s={s} agent={agent} src={src} {time.perf_counter() - t:.1f}s", flush=True)
        del cell
    with open(os.path.join(args.out, "build_timings.json"), "w") as f:
        json.dump(timings, f, indent=1)


if __name__ == "__main__":
    main()
