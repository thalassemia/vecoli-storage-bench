"""Raw bucket performance from this VM, so format results can be read against
what the network/object store allows.

Measures: large-object upload/download throughput (1 GiB, incompressible),
small-object (64 KiB) PUT/GET latency sequentially and at concurrency 32,
HEAD latency, and LIST latency over 1,000 objects. One JSON line per test.
"""
import argparse, json, os, statistics, tempfile, time

import fsspec
import numpy as np


def emit(results, **kv):
    print(json.dumps(kv), flush=True)
    with open(results, "a") as f:
        f.write(json.dumps(kv) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uri", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--big-mb", type=int, default=1024)
    a = ap.parse_args()
    fs, root = fsspec.url_to_fs(a.uri)
    proto = a.uri.split("://")[0]
    full = lambda p: f"{proto}://{p}"  # noqa
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        big = os.path.join(d, "big.bin")
        with open(big, "wb") as f:
            for _ in range(a.big_mb // 64):
                f.write(rng.integers(0, 255, 64 << 20, dtype=np.uint8).tobytes())
        t = time.perf_counter(); fs.put(big, f"{root}/big.bin"); up = time.perf_counter() - t
        emit(a.results, test="large_put", mb=a.big_mb, seconds=up, mb_per_s=a.big_mb / up)
        t = time.perf_counter(); fs.get(f"{root}/big.bin", big + ".dl"); dn = time.perf_counter() - t
        emit(a.results, test="large_get", mb=a.big_mb, seconds=dn, mb_per_s=a.big_mb / dn)
        # ranged reads (what chunk reads inside a zip/shard look like)
        lat = []
        with fs.open(f"{root}/big.bin", "rb", cache_type="none") as fh:
            for i in range(50):
                off = int(rng.integers(0, (a.big_mb << 20) - (1 << 20)))
                t = time.perf_counter(); fh.seek(off); fh.read(1 << 20); lat.append(time.perf_counter() - t)
        emit(a.results, test="range_get_1mib", n=50, p50_ms=statistics.median(lat) * 1e3,
             p90_ms=sorted(lat)[44] * 1e3)
    payload = rng.integers(0, 255, 64 << 10, dtype=np.uint8).tobytes()
    paths = [f"{root}/small/{i:05d}" for i in range(200)]
    lat = []
    for p in paths:
        t = time.perf_counter(); fs.pipe_file(p, payload); lat.append(time.perf_counter() - t)
    emit(a.results, test="small_put_seq", n=len(paths), kib=64, p50_ms=statistics.median(lat) * 1e3,
         p90_ms=sorted(lat)[179] * 1e3)
    lat = []
    for p in paths:
        t = time.perf_counter(); fs.cat_file(p); lat.append(time.perf_counter() - t)
    emit(a.results, test="small_get_seq", n=len(paths), kib=64, p50_ms=statistics.median(lat) * 1e3,
         p90_ms=sorted(lat)[179] * 1e3)
    lat = []
    for p in paths[:100]:
        t = time.perf_counter(); fs.info(p); lat.append(time.perf_counter() - t)
        fs.invalidate_cache()
    emit(a.results, test="head_seq", n=100, p50_ms=statistics.median(lat) * 1e3)
    many = {f"{root}/many/{i:05d}": payload for i in range(1000)}
    t = time.perf_counter(); fs.pipe(many, batch_size=32); el = time.perf_counter() - t
    emit(a.results, test="small_put_conc32", n=1000, kib=64, seconds=el, objects_per_s=1000 / el)
    t = time.perf_counter(); fs.cat(list(many), batch_size=32); el = time.perf_counter() - t
    emit(a.results, test="small_get_conc32", n=1000, kib=64, seconds=el, objects_per_s=1000 / el)
    fs.invalidate_cache()
    t = time.perf_counter(); n = len(fs.find(f"{root}/many")); el = time.perf_counter() - t
    emit(a.results, test="list_1000", n=n, seconds=el)
    fs.rm(root, recursive=True)


if __name__ == "__main__":
    main()
