"""Compact every staging-layout cell of a dataset into a target store type.

    python scripts/compact_dataset.py --src data/datasets/zarr-sharded --store zip --jobs 4
writes data/datasets/zarr-compact-zip/... (same partition paths).
"""
import argparse, os, sys, time
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def one(args):
    src, dst, store = args
    import zarr
    zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"})
    from bench.zarr_compact import compact_cell
    t = time.perf_counter()
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    compact_cell(src, dst, store=store, workers=1)
    return time.perf_counter() - t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/datasets/zarr-sharded")
    ap.add_argument("--store", required=True, choices=["dir", "zip", "icechunk"])
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    from bench.zarr_compact import compacted_path
    from bench.zarr_reader import list_cells
    dst_root = os.path.join(os.path.dirname(a.src.rstrip("/")), f"zarr-compact-{a.store}")
    work = []
    for p, _ in list_cells(a.src, "bench"):
        rel = os.path.relpath(p, a.src)
        work.append((p, compacted_path(os.path.join(dst_root, rel), a.store), a.store))
    with ProcessPoolExecutor(a.jobs) as ex:
        ts = list(ex.map(one, work))
    print(f"{a.store}: {len(ts)} cells, {sum(ts):.0f} s total")
