"""A Zarr v3 emitter with the same interface and buffering model as vEcoli's
ParquetEmitter, plus an inference layer for things a Zarr store must know up
front but a simulation does not tell us:

dtype
    Taken from the first non-null value with the same rules as the Parquet
    emitter (``np_dtype``; ``USE_UINT16``/``USE_UINT32`` overrides). If an
    integer/bool field later receives a float, the field is promoted to
    float64 (already-written data is rewritten once) instead of silently
    truncating.
shape
    Taken from the first value. Fixed-shape fields become dense N-D arrays
    ``(time, *shape)``. A field whose first value is an empty array/list, or
    whose shape later changes, is stored ragged as ``<field>.values`` (flat,
    1-D) + ``<field>.lengths`` (time,), the same layout Arrow uses for lists.
    Values that cannot become a rectangular NumPy array at all (jagged nested
    lists, bytes, datetimes, ...) fall back to one JSON string per timestep.
unknown number of timesteps
    The time axis is resizable; each flush appends ``batch_size`` rows.
unknown arrival
    A field that first appears (or first becomes non-null) mid-run is created
    then; earlier rows read back as the fill value (NaN / 0 / "" / False).
    Zarr has no null bitmap, so missing values are fill values.
chunking
    Time chunks are aligned to the emit batch so every write is a full,
    non-overlapping chunk/shard (no read-modify-write). Wide fields are
    sharded: one shard per batch spanning the full feature axis, with inner
    chunks sized to ``inner_chunk_bytes`` so a reader can fetch a few
    features without decoding the whole row. Narrow fields (scalars, short
    vectors) use long time chunks so the store does not fill up with tiny
    objects.

Store layout (one Zarr group per cell, hive-style path so cells can be
filtered by path the same way DuckDB prunes Parquet partitions)::

    {out}/{experiment_id}/history_zarr/experiment_id=../variant=../
        lineage_seed=../generation=../agent_id=<id>.zarr/
            zarr.json            (consolidated metadata, config, success flag)
            time/  bulk/  listeners__mass__cell_mass/ ...
            listeners__rnap_data__active_rnap_coordinates.values/
            listeners__rnap_data__active_rnap_coordinates.lengths/

Each array carries ``dimension_names`` so ``xarray.open_zarr`` gives a
Dataset with no extra decoding; ``output_metadata`` label lists become index
coordinates (``bulk__dim1`` = molecule names) and unit strings become
``units`` attributes.
"""

from __future__ import annotations

import json
import math
import os
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Optional
from urllib import parse

import numpy as np
import zarr
from zarr.codecs import BloscCodec, ZstdCodec

from bench import fsutil
from bench.vendored.parquet_emitter import (
    METADATA_PREFIX,
    USE_UINT16,
    USE_UINT32,
    BlockingExecutor,
    flatten_dict,
    np_dtype,
)

DENSE, RAGGED, JSONK = "dense", "ragged", "json"
_STR = np.dtypes.StringDType()


def _fill_value(dtype: np.dtype) -> Any:
    if dtype == _STR or dtype.kind in "OUT":
        return ""
    if dtype.kind == "f":
        return np.nan
    if dtype.kind == "b":
        return False
    return 0


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, bytes):
        return o.decode("latin-1")
    return str(o)


def _to_json(v) -> str:
    return json.dumps(v, default=_json_default)


@dataclass
class FieldState:
    name: str
    kind: str
    dtype: Optional[np.dtype]  # None = ragged field that has only seen empties
    shape: tuple[int, ...] = ()
    created: bool = False  # exists in the store
    stored_rows: int = 0  # rows already written to the store
    # current-batch buffers
    buf: Any = None
    written: Optional[np.ndarray] = None  # bool mask of rows set this batch
    meta: dict = field(default_factory=dict)


class ZarrEmitter:
    """Emitter writing one Zarr v3 group per simulated cell.

    Config keys (all optional except one of ``out_dir``/``out_uri``):

    - ``batch_size`` (400): emits buffered per flush, also the time-chunk unit
    - ``threaded`` (True): flush in a background thread
    - ``emit_paths``: same meaning as for ParquetEmitter
    - ``layout`` ("sharded" | "chunked" | "sized"): sharded = per-batch shards
      with feature-tiled inner chunks; chunked = one (batch, *full) chunk per
      batch; sized = each field's shards span as many batches as needed to
      reach ``target_object_bytes`` *compressed* (estimated per field from
      its first batch, capped at ``max_shard_batches``). Batches are encoded
      into an in-memory store and each shard is moved to the real store once
      complete, so stored objects are large and written exactly once while
      only compressed bytes wait in memory.
    - ``target_object_bytes`` (10 MiB), ``max_shard_batches`` (64): see "sized"
    - ``inner_chunk_bytes`` (1 MiB): target uncompressed inner chunk size
    - ``compressor`` ("zstd" | "blosc"), ``clevel`` (3)
    - ``write_workers`` (8): arrays written concurrently per flush
    - ``final_store`` (None | "dir" | "zip" | "icechunk"): if set, batches go
      to a staging store under ``{out}/{experiment}/_staging/`` and
      ``finalize`` compacts the finished cell into the low-file-count layout
      of :mod:`bench.zarr_compact` (zip = one file per cell)
    - ``compact_sharded`` (True): False compacts to plain chunks of
      ``compact_chunk_bytes`` (4 MiB) with no zarr sharding -- Icechunk's
      native layout (more objects, no shard-index round trip)
    - ``staging_dir``: put staging stores here instead (e.g. local SSD when
      the final destination is a bucket)
    """

    def __init__(self, config: dict[str, Any]) -> None:
        out = config.get("out_uri") or config["out_dir"]
        self.out_uri = out if fsutil.is_uri(out) else os.path.abspath(out)
        self.batch_size = int(config.get("batch_size", 400))
        self.threaded = config.get("threaded", True)
        self.executor = ThreadPoolExecutor(1) if self.threaded else BlockingExecutor()
        self.layout = config.get("layout", "sharded")
        self.inner_chunk_bytes = int(config.get("inner_chunk_bytes", 1 << 20))
        self.max_time_chunk_batches = int(config.get("max_time_chunk_batches", 64))
        clevel = self.clevel = int(config.get("clevel", 3))
        self.target_object_bytes = int(config.get("target_object_bytes", 10 << 20))
        self.max_shard_batches = int(config.get("max_shard_batches", 64))
        self.sized = config.get("layout") == "sized"
        self.buffer_peak_bytes = 0
        self._spill_meta: dict[str, tuple] = {}
        if config.get("compressor", "zstd") == "blosc":
            self.compressors = [BloscCodec(cname="zstd", clevel=clevel, shuffle="shuffle")]
        else:
            self.compressors = [ZstdCodec(level=clevel)]
        self.write_pool = ThreadPoolExecutor(int(config.get("write_workers", 8)))
        emit_paths = config.get("emit_paths", [])
        self.emit_prefixes = {"__".join(p) for p in emit_paths} or None
        self.fields: dict[str, FieldState] = {}
        self.untyped: set[str] = set()  # seen only as None so far
        self.num_emits = 0
        self.pending: list[Future] = []
        self.success = False
        self.group: Optional[zarr.Group] = None
        self.config_attrs: dict[str, Any] = {}
        self.labels: dict[str, Any] = {}
        self.final_store = config.get("final_store")
        self.compact_sharded = config.get("compact_sharded", True)
        self.compact_chunk_bytes = int(config.get("compact_chunk_bytes", 4 << 20))
        self.staging_dir = config.get("staging_dir")
        self.compact_s = 0.0

    # ------------------------------------------------------------------ setup
    def _open_store(self, data: dict[str, Any]) -> None:
        agent_id = data.get("agent_id", "1")
        exp = parse.quote_plus(data.get("experiment_id", "default"))
        parts = {
            "experiment_id": exp,
            "variant": data.get("variant", 0),
            "lineage_seed": data.get("lineage_seed", 0),
            "generation": len(agent_id),
        }
        self.experiment_id = exp
        self.partition = {**parts, "agent_id": agent_id}
        rel = "/".join([*(f"{k}={v}" for k, v in parts.items()), f"agent_id={agent_id}.zarr"])
        self.store_path = fsutil.join(self.out_uri, exp, "history_zarr", rel)
        self.final_path = None
        self._tmp_staging = None
        if self.final_store:
            from bench.zarr_compact import compacted_path

            self.final_path = compacted_path(self.store_path, self.final_store)
            for stale in (self.final_path, self.store_path):
                fsutil.rm(stale)
            staging_root = self.staging_dir
            if staging_root is None:
                if fsutil.is_uri(self.out_uri):
                    # Batches go to fast local disk; only the compacted store is uploaded.
                    import tempfile

                    staging_root = self._tmp_staging = tempfile.mkdtemp(prefix="zarr-staging-")
                else:
                    staging_root = os.path.join(self.out_uri, exp, "_staging")
            self.store_path = fsutil.join(staging_root, rel)
            fsutil.rm(self.store_path)
        self.store = fsutil.zarr_store(self.store_path) if fsutil.is_uri(self.store_path) else self.store_path
        if self.sized:
            from zarr.storage import MemoryStore

            fsutil.rm(self.store_path)
            self.backing = fsutil.zarr_store(self.store_path)
            self.mem = MemoryStore()
            self.group = zarr.open_group(self.mem, mode="w", zarr_format=3)
        else:
            self.group = zarr.open_group(self.store, mode="w", zarr_format=3)

    # ------------------------------------------------------------- inference
    def _infer(self, k: str, v: Any) -> Optional[FieldState]:
        """Create field state from the first non-None value."""
        if isinstance(v, (str, np.str_)):
            return FieldState(k, DENSE, _STR, ())
        if isinstance(v, (bytes, bytearray)) or hasattr(v, "isoformat"):
            return FieldState(k, JSONK, _STR)
        if isinstance(v, (list, tuple, np.ndarray)) and len(v) == 0:
            dt = v.dtype if isinstance(v, np.ndarray) else None
            if dt is not None and (k in USE_UINT16 or k in USE_UINT32):
                dt = np.dtype(np_dtype(v, k))
            return FieldState(k, RAGGED, dt)
        try:
            dt = np.dtype(np_dtype(v, k))
            arr = np.asarray(v, dtype=dt)
        except (ValueError, TypeError):
            return FieldState(k, JSONK, _STR)
        if dt.kind == "O":
            return FieldState(k, JSONK, _STR)
        return FieldState(k, DENSE, dt, arr.shape)

    def _alloc(self, f: FieldState) -> None:
        if f.kind == DENSE:
            f.buf = np.empty((self.batch_size,) + f.shape, dtype=f.dtype)
            f.written = np.zeros(self.batch_size, dtype=bool)
        else:
            f.buf = [None] * self.batch_size

    @staticmethod
    def _is_float_value(v) -> bool:
        if isinstance(v, float):
            return True
        if isinstance(v, np.ndarray) or isinstance(v, np.generic):
            return v.dtype.kind == "f"
        return False

    # ------------------------------------------------------- representation
    def _promote_to_float(self, f: FieldState, idx: int) -> None:
        f.buf = f.buf.astype(np.float64)
        f.buf[~f.written] = np.nan
        f.dtype = np.dtype(np.float64)
        if f.created:
            self._chain(self._rewrite_dense_dtype, f.name, f.dtype)

    def _to_ragged_or_json(self, f: FieldState, idx: int, new_v) -> None:
        """Convert a dense field after a shape change."""
        target = RAGGED if (len(f.shape) == 1 and np.ndim(new_v) == 1) else JSONK
        rows = []
        for i in range(idx):
            if not f.written[i]:
                rows.append(None)
            elif target == RAGGED:
                rows.append(f.buf[i].copy())
            else:
                rows.append(_to_json(f.buf[i]))
        old_kind_created = f.created
        f.kind = target
        if target == JSONK:
            f.dtype = _STR
        f.buf = rows + [None] * (self.batch_size - idx)
        f.written = None
        if old_kind_created:
            self._chain(self._migrate_dense, f.name, target)

    def _ragged_to_json(self, f: FieldState, idx: int) -> None:
        f.buf = [None if r is None else _to_json(r) for r in f.buf]
        if f.created:
            self._chain(self._migrate_ragged_to_json, f.name)
        f.kind, f.dtype = JSONK, _STR

    # ------------------------------------------------------------------ emit
    def emit(self, data: dict[str, Any]) -> None:
        if data["table"] == "configuration":
            cfg = {**data["data"].pop("metadata", {}), **data["data"]}
            self._open_store(cfg)
            cfg = flatten_dict(cfg)
            for k, v in cfg.items():
                if k.startswith(METADATA_PREFIX):
                    self.labels[k[len(METADATA_PREFIX):]] = v
                else:
                    self.config_attrs[k] = v
            return
        agents = data["data"]["agents"]
        if len(agents) > 1:
            return
        idx = self.num_emits % self.batch_size
        for agent_data in agents.values():
            agent_data["time"] = float(data["data"]["time"])
            flat = flatten_dict(agent_data)
            if self.emit_prefixes is not None:
                flat = {
                    k: v for k, v in flat.items()
                    if k == "time" or any(k == p or k.startswith(p + "__") for p in self.emit_prefixes)
                }
            for k, v in flat.items():
                f = self.fields.get(k)
                if f is None:
                    if v is None:
                        self.untyped.add(k)
                        continue
                    f = self._infer(k, v)
                    self.untyped.discard(k)
                    self.fields[k] = f
                    self._alloc(f)
                if v is None:
                    continue  # stays at fill value / zero length
                if f.kind == DENSE:
                    if f.dtype.kind in "iub" and k not in USE_UINT16 and k not in USE_UINT32 \
                            and self._is_float_value(v):
                        self._promote_to_float(f, idx)
                    try:
                        arr = np.asarray(v, dtype=f.dtype)
                    except (ValueError, TypeError):
                        self._to_ragged_or_json(f, idx, None)
                        f.buf[idx] = _to_json(v)
                        continue
                    if arr.shape != f.shape:
                        self._to_ragged_or_json(f, idx, arr)
                        f.buf[idx] = arr if f.kind == RAGGED else _to_json(v)
                        continue
                    f.buf[idx] = arr
                    f.written[idx] = True
                elif f.kind == RAGGED:
                    if f.dtype is None and len(v) > 0:
                        try:
                            f.dtype = np.dtype(np_dtype(v, k))
                        except ValueError:
                            self._ragged_to_json(f, idx)
                            f.buf[idx] = _to_json(v)
                            continue
                    try:
                        arr = np.asarray(v, dtype=f.dtype) if f.dtype is not None else np.asarray(v)
                    except (ValueError, TypeError):
                        arr = None
                    if arr is None or arr.ndim != 1:
                        self._ragged_to_json(f, idx)
                        f.buf[idx] = _to_json(v)
                        continue
                    f.buf[idx] = arr
                else:
                    f.buf[idx] = _to_json(v)
        self.num_emits += 1
        if self.num_emits % self.batch_size == 0:
            self._flush(self.batch_size)

    # ----------------------------------------------------------------- flush
    def _chain(self, fn, *args) -> Future:
        """Run ``fn`` on the writer thread after everything submitted so far."""
        fut = self.executor.submit(fn, *args)
        self.pending.append(fut)
        return fut

    def _wait(self) -> None:
        pending, self.pending = self.pending, []
        for fut in pending:
            fut.result()

    def _flush(self, n_rows: int) -> None:
        self._wait()  # surface errors from the previous batch / migrations
        start = self.num_emits - n_rows
        snapshot = []
        for f in self.fields.values():
            snapshot.append((f, f.kind, f.dtype, f.shape, f.buf, f.written, f.created))
            f.created = True
            self._alloc(f)
        self._chain(self._write_batch, snapshot, start, n_rows)
        if not self.threaded:
            self._wait()

    def _write_batch(self, snapshot, start: int, n: int) -> None:
        futs = [
            self.write_pool.submit(self._write_field, f, kind, dtype, shape, buf, written, created, start, n)
            for (f, kind, dtype, shape, buf, written, created) in snapshot
        ]
        for fu in futs:
            fu.result()
        if self.sized:
            self._spill(start + n)

    # ---- size-targeted shards (layout="sized")
    @property
    def _str_batches(self) -> int:
        """Time chunk of string/JSON arrays, in batches."""
        return self.max_shard_batches if self.sized else 16

    def _values_chunking(self, vdt: np.dtype, sample: np.ndarray):
        """(chunks, shards) of a ragged field's flat ``.values`` array."""
        c = max(1, (1 << 20) // vdt.itemsize)
        if not self.sized:
            return (c,), None
        r = self._est_ratio(sample) if sample.size else 1.0
        k = int(min(256, max(1, round(self.target_object_bytes * r / (c * vdt.itemsize)))))
        return (c,), (c * k,)

    def _est_ratio(self, sample) -> float:
        """Compression ratio of a field estimated from (up to) 64 rows of its first batch."""
        import numcodecs

        a = np.ascontiguousarray(np.asarray(sample)[:64])
        if a.nbytes == 0:
            return 1.0
        return a.nbytes / max(1, len(numcodecs.Zstd(self.clevel).encode(a)))

    def _sized_chunking(self, shape: tuple[int, ...], itemsize: int, ratio: float = 1.0):
        b = self.batch_size
        row = itemsize * math.prod(shape)
        if not shape or row * b <= self.inner_chunk_bytes:
            inner = (b,) + shape
        else:
            tile = list(shape)
            for i in range(len(tile)):
                rest = b * itemsize * math.prod(tile[i + 1:])
                cap = max(1, self.inner_chunk_bytes // rest)
                if tile[i] > cap:
                    tile[i] = cap
                    break
            inner = (b,) + tuple(tile)
        comp_batch = max(1.0, row * b / max(ratio, 1.0))
        k = int(min(self.max_shard_batches, max(1, round(self.target_object_bytes / comp_batch))))
        shard = (b * k,) + tuple(math.ceil(s_ / c) * c for s_, c in zip(shape, inner[1:]))
        return inner, shard

    def _spill(self, rows: int) -> None:
        """Move completed shards from the in-memory store to the real store."""
        from zarr.core.sync import sync

        moves = []
        for name, a in self.group.arrays():
            meta = self._spill_meta.get(name)
            if meta is None:
                unit = (a.shards or a.chunks)[0]
                is_time = (a.metadata.dimension_names or ("",))[0] == "time"
                meta = self._spill_meta[name] = [unit, a.ndim, is_time, 0]
            unit, ndim, is_time, done = meta
            complete = (rows if is_time else a.shape[0]) // unit
            for i in range(done, complete):
                moves.append(f"{name}/c/" + "/".join([str(i)] + ["0"] * (ndim - 1)))
            meta[3] = max(done, complete)
        held = sum(len(v) for v in getattr(self.mem, "_store_dict", {}).values())
        self.buffer_peak_bytes = max(self.buffer_peak_bytes, held)
        if moves:
            sync(self._move(self.mem, self.backing, moves))

    @staticmethod
    async def _move(src, dst, keys) -> None:
        import asyncio

        from zarr.core.buffer import default_buffer_prototype

        proto = default_buffer_prototype()
        sem = asyncio.Semaphore(32)

        async def one(k):
            async with sem:
                buf = await src.get(k, proto)
                if buf is not None:
                    await dst.set(k, buf)
                    await src.delete(k)

        await asyncio.gather(*(one(k) for k in keys))

    def _unspill(self, *names: str) -> None:
        """Before a migration rewrites an array, bring its moved shards back."""
        if not self.sized:
            return
        from zarr.core.sync import sync

        async def keys(prefix):
            return [k async for k in self.backing.list_prefix(prefix)]

        for name in names:
            ks = sync(keys(f"{name}/c/"))
            if ks:
                sync(self._move(self.backing, self.mem, ks))
            self._spill_meta.pop(name, None)

    # ---- chunking policy
    def _dense_chunking(self, shape: tuple[int, ...], itemsize: int, ratio: float = 1.0):
        if self.sized:
            return self._sized_chunking(shape, itemsize, ratio)
        row_bytes = itemsize * math.prod(shape)
        batch_bytes = row_bytes * self.batch_size
        if batch_bytes <= self.inner_chunk_bytes or not shape:
            k = max(1, min(self.max_time_chunk_batches, self.inner_chunk_bytes // max(1, batch_bytes)))
            return (self.batch_size * k,) + shape, None
        if self.layout == "chunked":
            return (self.batch_size,) + shape, None
        inner = list(shape)
        for i in range(len(inner)):
            rest = self.batch_size * itemsize * math.prod(inner[i + 1:])
            cap = max(1, self.inner_chunk_bytes // rest)
            if inner[i] > cap:
                inner[i] = cap
                break
        shard = tuple(math.ceil(s / c) * c for s, c in zip(shape, inner))
        return (self.batch_size,) + tuple(inner), (self.batch_size,) + shard

    def _create_dense(self, name: str, dtype: np.dtype, shape: tuple[int, ...], n_rows: int, sample=None):
        assert self.group is not None
        dims = ["time"] + [f"{name}__dim{i + 1}" for i in range(len(shape))]
        if dtype == _STR:
            return self.group.create_array(
                name, shape=(n_rows,), chunks=(self.batch_size * self._str_batches,), dtype=str,
                fill_value="", dimension_names=dims, overwrite=True,
            )
        ratio = self._est_ratio(sample) if (self.sized and sample is not None) else 1.0
        chunks, shards = self._dense_chunking(shape, dtype.itemsize, ratio)
        return self.group.create_array(
            name, shape=(n_rows,) + shape, chunks=chunks, shards=shards, dtype=dtype,
            fill_value=_fill_value(dtype), compressors=self.compressors,
            dimension_names=dims, overwrite=True,
        )

    def _write_field(self, f, kind, dtype, shape, buf, written, created, start, n) -> None:
        assert self.group is not None
        end = start + n
        name = f.name
        if kind == DENSE:
            if not written[:n].all():
                buf[:n][~written[:n]] = _fill_value(dtype)
            if not created:
                arr = self._create_dense(name, dtype, shape, end, sample=buf[:n])
            else:
                arr = self.group[name]
                arr.resize((end,) + shape)
            arr[start:end] = buf[:n]
        elif kind == RAGGED:
            lengths = np.fromiter((0 if r is None else len(r) for r in buf[:n]), dtype=np.int64, count=n)
            parts = [r for r in buf[:n] if r is not None and len(r)]
            vdt = dtype if dtype is not None else np.dtype(np.float64)
            vals = np.concatenate(parts).astype(vdt, copy=False) if parts else np.empty(0, vdt)
            if not created:
                lchunks, lshards = self._dense_chunking((), 8)
                larr = self.group.create_array(
                    name + ".lengths", shape=(end,), chunks=lchunks, shards=lshards, dtype=np.int64,
                    fill_value=0, compressors=self.compressors, dimension_names=["time"], overwrite=True,
                )
                vch, vsh = self._values_chunking(vdt, vals)
                varr = self.group.create_array(
                    name + ".values", shape=(0,), chunks=vch, shards=vsh,
                    dtype=vdt, fill_value=_fill_value(vdt), compressors=self.compressors,
                    dimension_names=[f"{name}__flat"], overwrite=True,
                    attributes={"ragged": True, "dtype_inferred": dtype is not None},
                )
            else:
                larr = self.group[name + ".lengths"]
                varr = self.group[name + ".values"]
                larr.resize((end,))
                if dtype is not None and varr.dtype != vdt:
                    # values array was created before a dtype was known
                    self._unspill(name + ".values")
                    old = varr[:]
                    varr = self.group.create_array(
                        name + ".values", shape=old.shape, chunks=varr.chunks, shards=varr.shards, dtype=vdt,
                        fill_value=_fill_value(vdt), compressors=self.compressors,
                        dimension_names=[f"{name}__flat"], overwrite=True,
                        attributes={"ragged": True, "dtype_inferred": True},
                    )
                    if old.size:
                        varr[:] = old.astype(vdt)
            larr[start:end] = lengths
            v0 = varr.shape[0]
            if vals.size:
                varr.resize((v0 + vals.size,))
                varr[v0:] = vals
        else:  # JSON strings
            vals = np.array(["" if r is None else r for r in buf[:n]], dtype=_STR)
            if not created:
                arr = self.group.create_array(
                    name, shape=(end,), chunks=(self.batch_size * self._str_batches,), dtype=str, fill_value="",
                    dimension_names=["time"], overwrite=True, attributes={"encoding": "json"},
                )
            else:
                arr = self.group[name]
                arr.resize((end,))
            arr[start:end] = vals

    # ---- migrations (run on writer thread, in order)
    def _rewrite_dense_dtype(self, name: str, dtype: np.dtype) -> None:
        self._unspill(name)
        old = self.group[name]
        data = old[:]
        attrs = dict(old.attrs)
        arr = self._create_dense(name, dtype, tuple(old.shape[1:]), old.shape[0])
        arr[:] = data.astype(dtype)
        arr.attrs.update({**attrs, "promoted_from": str(data.dtype)})

    def _migrate_dense(self, name: str, target: str) -> None:
        self._unspill(name)
        old = self.group[name]
        data = old[:]
        del self.group[name]
        n = data.shape[0]
        if target == RAGGED:
            lch, lsh = self._dense_chunking((), 8)
            larr = self.group.create_array(
                name + ".lengths", shape=(n,), chunks=lch, shards=lsh, dtype=np.int64, fill_value=0,
                compressors=self.compressors, dimension_names=["time"], overwrite=True,
            )
            larr[:] = np.full(n, data.shape[1], dtype=np.int64)
            varr = self.group.create_array(
                name + ".values", shape=(data.size,), chunks=(max(1, (1 << 20) // data.dtype.itemsize),),
                dtype=data.dtype, fill_value=_fill_value(data.dtype), compressors=self.compressors,
                dimension_names=[f"{name}__flat"], overwrite=True,
                attributes={"ragged": True, "migrated_from_dense": True},
            )
            if data.size:
                varr[:] = data.reshape(-1)
        else:
            arr = self.group.create_array(
                name, shape=(n,), chunks=(self.batch_size * 16,), dtype=str, fill_value="",
                dimension_names=["time"], overwrite=True, attributes={"encoding": "json"},
            )
            arr[:] = np.array([_to_json(r) for r in data], dtype=_STR)

    def _migrate_ragged_to_json(self, name: str) -> None:
        self._unspill(name + ".lengths", name + ".values")
        lengths = self.group[name + ".lengths"][:]
        values = self.group[name + ".values"][:]
        del self.group[name + ".lengths"]
        del self.group[name + ".values"]
        offs = np.concatenate([[0], np.cumsum(lengths)])
        arr = self.group.create_array(
            name, shape=(len(lengths),), chunks=(self.batch_size * 16,), dtype=str, fill_value="",
            dimension_names=["time"], overwrite=True, attributes={"encoding": "json"},
        )
        arr[:] = np.array([_to_json(values[offs[i]:offs[i + 1]]) for i in range(len(lengths))], dtype=_STR)

    # -------------------------------------------------------------- finalize
    def finalize(self) -> None:
        self._wait()
        rem = self.num_emits % self.batch_size
        if rem or self.num_emits == 0:
            self._flush(rem)
        self._wait()
        assert self.group is not None
        g = self.group
        # Fields that were only ever None: record them so readers know.
        # Labels (output_metadata) -> index coordinates / units attributes.
        for fname, lab in self.labels.items():
            if fname not in self.fields or self.fields[fname].kind != DENSE:
                continue
            f = self.fields[fname]
            if isinstance(lab, str):
                if lab:
                    g[fname].attrs["units"] = lab
            elif isinstance(lab, (list, tuple, np.ndarray)) and len(f.shape) >= 1 and len(lab) == f.shape[0]:
                dim = f"{fname}__dim1"
                if dim not in g:
                    a = g.create_array(dim, shape=(len(lab),), chunks=(max(1, len(lab)),), dtype=str,
                                       dimension_names=[dim], fill_value="")
                    a[:] = np.array([str(x) for x in lab], dtype=_STR)
        cfg = json.loads(json.dumps(self.config_attrs, default=_json_default))
        g.attrs.update({
            "partition": self.partition,
            "n_steps": self.num_emits,
            "success": bool(self.success),
            "never_emitted_non_null": sorted(self.untyped),
            "ragged_fields": sorted(k for k, f in self.fields.items() if f.kind == RAGGED),
            "json_fields": sorted(k for k, f in self.fields.items() if f.kind == JSONK),
            "config": cfg,
        })
        if self.sized:
            from zarr.core.sync import sync

            zarr.consolidate_metadata(self.mem)
            self._spill(self.num_emits)

            async def all_keys():
                return [k async for k in self.mem.list()]

            sync(self._move(self.mem, self.backing, sync(all_keys())))  # remainders + metadata
        else:
            zarr.consolidate_metadata(self.store)
        self.write_pool.shutdown(wait=True)
        if self.final_store:
            import time as _time

            from bench.zarr_compact import compact_cell

            t = _time.perf_counter()
            compact_cell(self.store_path, self.final_path, store=self.final_store, batch_size=self.batch_size,
                         inner_chunk_bytes=self.inner_chunk_bytes if self.compact_sharded else self.compact_chunk_bytes,
                         sharded=self.compact_sharded)
            fsutil.rm(self.store_path)
            if self._tmp_staging:
                fsutil.rm(self._tmp_staging)
            self.compact_s = _time.perf_counter() - t
        if self.threaded:
            self.executor.shutdown(wait=True)


class XarrayZarrEmitter(ZarrEmitter):
    """Same inference/buffering, but dense fields are written each batch with
    ``xarray.Dataset.to_zarr(append_dim="time")`` (Xarray's idiomatic append
    path). Xarray cannot express ragged/JSON fields or variables that appear
    mid-run in an append, so those still go through the direct Zarr path."""

    def _write_batch(self, snapshot, start: int, n: int) -> None:
        import xarray as xr

        dense, other = {}, []
        encoding = {}
        for item in snapshot:
            f, kind, dtype, shape, buf, written, created = item
            if kind != DENSE or (start > 0 and not created):
                other.append(item)
                continue
            if not written[:n].all():
                buf[:n][~written[:n]] = _fill_value(dtype)
            data = buf[:n]
            if dtype == _STR:
                data = data.astype(object)
            dims = ["time"] + [f"{f.name}__dim{i + 1}" for i in range(len(shape))]
            dense[f.name] = xr.Variable(dims, data)
            if start == 0:
                if dtype == _STR:
                    encoding[f.name] = {"chunks": (self.batch_size * 16,)}
                else:
                    chunks, shards = self._dense_chunking(shape, dtype.itemsize)
                    enc = {"chunks": chunks, "compressors": self.compressors, "fill_value": _fill_value(dtype)}
                    if shards is not None:
                        enc["shards"] = shards
                    encoding[f.name] = enc
        if dense:
            # "time" is itself a data field; avoid it becoming an index coordinate
            ds = xr.Dataset({k: v for k, v in dense.items()})
            if start == 0:
                ds.to_zarr(self.store, mode="a", encoding=encoding, consolidated=False, zarr_format=3)
            else:
                ds.to_zarr(self.store, mode="a", append_dim="time", consolidated=False, zarr_format=3)
        if other:
            super()._write_batch(other, start, n)
