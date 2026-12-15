"""Compact a finished cell store written by :class:`bench.zarr_emitter.ZarrEmitter`.

While a simulation runs, the emitter must write batch by batch with shapes it
is still discovering, which produces ~1,160 files per cell (one ``zarr.json``
per array + one shard per wide field per 400-step batch). Once the cell is
finished every shape and dtype is known, so the cell can be rewritten once in
a read-optimised, low-file-count layout:

- scalar numeric fields are packed into one 2-D array per dtype
  (``__scalars__float64`` etc., with a ``...__field`` name coordinate);
  ``attrs["packed_scalars"]`` maps field -> (array, column) so readers can
  resolve a field name transparently;
- every wide field becomes shards spanning the whole run and a block of
  features (~``shard_bytes`` uncompressed, default 64 MiB), keeping the
  feature-tiled inner chunks so partial reads still decode only what they
  need; copying one shard-block at a time bounds compaction memory;
- narrow fields and label coordinates become a single chunk;
- ragged ``.values`` become one shard.

Targets (``store``):

- ``"dir"``: plain directory store (~2 files per array).
- ``"zip"``: the compacted directory zipped (ZIP_STORED; chunks are already
  compressed) into one ``<cell>.zarr.zip`` file -> 1 object per cell.
- ``"icechunk"``: an Icechunk repository; no per-array metadata files (they
  live in one snapshot), small chunks inlined into the manifest.
"""

from __future__ import annotations

import math
import os
import shutil
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import zarr
from zarr.codecs import ZstdCodec

PACK_PREFIX = "__scalars__"
_STR = np.dtypes.StringDType()


def _is_str(dt) -> bool:
    return dt == _STR or getattr(dt, "kind", "") in "OUT" or str(dt) in ("str", "string", "StringDType()")


def _layout(name: str, a: zarr.Array, n_time: int, batch: int, inner_bytes: int, shard_bytes: int = 64 << 20):
    """(chunks, shards) for the compacted copy of ``a``."""
    dims = a.metadata.dimension_names or ()
    shape = a.shape
    if not shape or 0 in shape:
        return (max(1, shape[0]) if shape else 1,) * max(1, len(shape)), None
    itemsize = 16 if _is_str(a.dtype) else a.dtype.itemsize
    total = math.prod(shape) * itemsize
    if _is_str(a.dtype) or total <= 4 * inner_bytes:
        return tuple(shape), None  # one chunk
    if dims and dims[0] == "time":
        t = min(batch, shape[0])
        inner = list(shape[1:])
        for i in range(len(inner)):
            rest = t * itemsize * math.prod(inner[i + 1:])
            cap = max(1, inner_bytes // rest)
            if inner[i] > cap:
                inner[i] = cap
                break
        chunks = (t,) + tuple(inner)
    else:  # flat ragged values
        chunks = (max(1, inner_bytes // itemsize),) + tuple(shape[1:])
    shards = [math.ceil(s / c) * c for s, c in zip(shape, chunks)]
    # Bound shard size (and so compaction memory): split the first non-time
    # axis into blocks of whole inner chunks; time stays one block.
    ax = 1 if (dims and dims[0] == "time" and len(shape) > 1) else 0
    if ax == 1 or not (dims and dims[0] == "time"):
        per_unit = itemsize * math.prod(shards) // shards[ax]
        units = max(chunks[ax], (shard_bytes // max(1, per_unit)) // chunks[ax] * chunks[ax])
        shards[ax] = min(shards[ax], units)
    return chunks, tuple(shards)


def compact_cell(src_path: str, dst_path: str, store: str = "zip", batch_size: int = 400,
                 inner_chunk_bytes: int = 1 << 20, pack_scalars: bool = True, workers: int = 4,
                 clevel: int = 3, shard_bytes: int = 64 << 20) -> str:
    """Rewrite ``src_path`` into ``dst_path``. Returns the final path."""
    src = zarr.open_group(src_path, mode="r", zarr_format=3)
    attrs = dict(src.attrs)
    arrays = dict(src.arrays())
    n = int(attrs.get("n_steps", arrays["time"].shape[0]))
    comp = [ZstdCodec(level=clevel)]

    if store == "icechunk":
        import icechunk

        shutil.rmtree(dst_path, ignore_errors=True)
        cfg = icechunk.RepositoryConfig.default()
        cfg.inline_chunk_threshold_bytes = 4096
        repo = icechunk.Repository.create(icechunk.local_filesystem_storage(dst_path), config=cfg)
        session = repo.writable_session("main")
        target = session.store
        work_dir = None
    else:
        work_dir = dst_path + ".tmp" if store == "zip" else dst_path
        shutil.rmtree(work_dir, ignore_errors=True)
        target = work_dir
    g = zarr.open_group(target, mode="w", zarr_format=3)

    # --- pack scalar numeric fields by dtype
    packed: dict[str, list] = {}
    groups = defaultdict(list)
    if pack_scalars:
        for name, a in arrays.items():
            dims = tuple(a.metadata.dimension_names or ())
            if (name != "time" and dims == ("time",) and not name.endswith(".lengths")
                    and not _is_str(a.dtype) and a.dtype.kind in "biuf" and "encoding" not in a.attrs):
                groups[np.dtype(a.dtype)].append(name)
    for dt, names in groups.items():
        names = sorted(names)
        arr_name = f"{PACK_PREFIX}{dt.name}"
        dim = f"{arr_name}__field"
        mat = np.stack([arrays[nm][:] for nm in names], axis=1)
        a = g.create_array(arr_name, shape=mat.shape, chunks=mat.shape, dtype=dt, compressors=comp,
                           fill_value=arrays[names[0]].fill_value, dimension_names=["time", dim],
                           attributes={"units": {nm: arrays[nm].attrs.get("units", "") for nm in names}})
        a[:] = mat
        lab = g.create_array(dim, shape=(len(names),), chunks=(len(names),), dtype=str,
                             fill_value="", dimension_names=[dim])
        lab[:] = np.array(names, dtype=_STR)
        for i, nm in enumerate(names):
            packed[nm] = [arr_name, i]

    # --- everything else, one write per array
    def copy(name):
        a = arrays[name]
        chunks, shards = _layout(name, a, n, batch_size, inner_chunk_bytes, shard_bytes)
        kw = {}
        if not _is_str(a.dtype):
            kw["compressors"] = comp
        dt = str if _is_str(a.dtype) else a.dtype
        b = g.create_array(name, shape=a.shape, chunks=chunks, shards=shards, dtype=dt,
                           fill_value=a.fill_value, dimension_names=a.metadata.dimension_names,
                           attributes=dict(a.attrs), **kw)
        if not a.size:
            return
        if shards is None:
            b[...] = a[...]
            return
        # copy one output shard-block at a time along the split axis
        ax = 1 if (a.ndim > 1 and (a.metadata.dimension_names or ())[:1] == ("time",)) else 0
        step = shards[ax]
        for lo in range(0, a.shape[ax], step):
            sl = [slice(None)] * a.ndim
            sl[ax] = slice(lo, min(lo + step, a.shape[ax]))
            b[tuple(sl)] = a[tuple(sl)]

    rest = [nm for nm in arrays if nm not in packed]
    # big arrays first so the pool stays busy
    rest.sort(key=lambda nm: -arrays[nm].nbytes)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(copy, rest))

    g.attrs.update({**attrs, "packed_scalars": packed, "layout": f"compact-{store}"})
    if store == "icechunk":
        session.commit("compact cell")
        return dst_path
    zarr.consolidate_metadata(work_dir)
    if store == "zip":
        tmp_zip = dst_path + ".part"
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
            for root, _, files in os.walk(work_dir):
                for f in files:
                    full = os.path.join(root, f)
                    zf.write(full, os.path.relpath(full, work_dir))
        os.replace(tmp_zip, dst_path)  # atomic publish
        shutil.rmtree(work_dir)
    return dst_path


def compacted_path(store_path: str, store: str) -> str:
    """Final path for a cell store compacted to ``store``."""
    base = store_path[: -len(".zarr")] if store_path.endswith(".zarr") else store_path
    return {"dir": base + ".zarr", "zip": base + ".zarr.zip", "icechunk": base + ".icechunk"}[store]
