"""Readers for stores written by :mod:`bench.zarr_emitter`.

Three levels:

- :func:`list_cells` — find cell stores, filtering on hive partition values
  by path alone (the analogue of DuckDB partition pruning; no I/O per cell).
- :func:`open_cell` — one cell as an ``xarray.Dataset`` (lazy, Dask-backed
  when ``chunks={}``), ragged fields left as ``<f>.values``/``<f>.lengths``.
- :func:`open_experiment` — many cells stacked along a ``row`` dimension with
  ``experiment_id/variant/lineage_seed/generation/agent_id/time`` coordinates:
  the Xarray equivalent of ``read_stacked_columns`` (long format, no padding,
  so integer arrays stay integer).
"""

from __future__ import annotations

import glob
import os
import re
from typing import Iterable, Optional

import numpy as np
import xarray as xr
import zarr

from bench import fsutil

PART_RE = re.compile(
    r"experiment_id=(?P<experiment_id>[^/]+)/variant=(?P<variant>-?\d+)/lineage_seed=(?P<lineage_seed>-?\d+)/"
    r"generation=(?P<generation>\d+)/agent_id=(?P<agent_id>[^/]+?)\.(?:zarr|zarr\.zip|icechunk)$"
)


def list_cells(out_dir: str, experiment_id: str, **filters) -> list[tuple[str, dict]]:
    """Return (path, partition) for every cell store matching ``filters``.

    Filter values may be scalars or callables, e.g. ``generation=lambda g: g > 1``.
    """
    pattern = fsutil.join(out_dir, experiment_id, "history_zarr", "*", "*", "*", "*", "agent_id=*")
    out = []
    for p in (fsutil.glob(pattern) if fsutil.is_uri(pattern) else sorted(glob.glob(pattern))):
        m = PART_RE.search(p)
        if not m:
            continue
        part = m.groupdict()
        for k in ("variant", "lineage_seed", "generation"):
            part[k] = int(part[k])
        ok = True
        for k, want in filters.items():
            have = part[k]
            ok = want(have) if callable(want) else have == want
            if not ok:
                break
        if ok:
            out.append((p, part))
    return out


def open_cell(path: str, variables: Optional[Iterable[str]] = None, chunks=None) -> xr.Dataset:
    """Open one cell store. ``chunks={}`` gives Dask arrays on the stored chunks;
    ``chunks=None`` gives lazily-indexed NumPy-backed arrays (no Dask)."""
    if fsutil.is_uri(path):
        fsutil.use_python_pipeline_for_remote()
    store = open_store(path) if path.endswith((".zip", ".icechunk")) or fsutil.is_uri(path) else path
    ds = xr.open_zarr(store, consolidated=None if path.endswith(".icechunk") else True, chunks=chunks,
                      zarr_format=3, decode_times=False, mask_and_scale=False)
    if variables is not None:
        variables = list(variables)
        keep = set(variables) | {"time"}
        sel = ds[[v for v in ds.data_vars if v in keep]]
        if "time" not in sel.coords and "time" in ds.coords:
            sel = sel.assign_coords(time=ds["time"])
        ds = sel
    return ds


def open_experiment(cells: list[tuple[str, dict]], variables: list[str], chunks=None) -> xr.Dataset:
    """Stack the given cells along a ``row`` dimension (long format)."""
    parts = []
    for path, part in cells:
        ds = open_cell(path, variables, chunks=chunks)
        n = ds.sizes["time"]
        ds = ds.rename({"time": "row"}) if "time" in ds.dims else ds
        ds = ds.assign_coords(
            time=("row", ds["row"].values if "row" in ds.coords else np.arange(n)),
            **{k: ("row", np.full(n, v)) for k, v in part.items()},
        )
        ds = ds.drop_vars("row", errors="ignore")
        parts.append(ds)
    return xr.concat(parts, dim="row", data_vars="all", coords="different", compat="equals", join="outer")


def read_ragged(group: zarr.Group, name: str, rows: slice = slice(None)) -> list[np.ndarray]:
    """Return the per-timestep arrays of a ragged field."""
    lengths = group[name + ".lengths"][:]
    offs = np.concatenate([[0], np.cumsum(lengths)])
    start, stop, _ = rows.indices(len(lengths))
    values = group[name + ".values"][offs[start]:offs[stop]]
    base = offs[start]
    return [values[offs[i] - base:offs[i + 1] - base] for i in range(start, stop)]


def open_store(path: str):
    """A read-only zarr store for a cell: directory, ``.zarr.zip`` or Icechunk
    repo, on local disk or in a bucket (gs://, s3://)."""
    if fsutil.is_uri(path):
        if path.endswith(".zip"):
            if fsutil.remote_io() == "obstore":
                from bench.zipstore import IndexedZipStore

                return IndexedZipStore(path)
            return fsutil.zip_reference_store(path)
        if path.endswith(".icechunk"):
            import icechunk

            return icechunk.Repository.open(fsutil.icechunk_storage(path)).readonly_session("main").store
        return fsutil.zarr_store(path, read_only=True)
    if path.endswith(".zip"):
        if os.environ.get("BENCH_ZIPSTORE") == "zarr":  # A/B: zarr's locked ZipStore
            from zarr.storage import ZipStore

            return ZipStore(path, mode="r")
        from bench.zipstore import IndexedZipStore

        return IndexedZipStore(path)
    if path.endswith(".icechunk"):
        import icechunk

        repo = icechunk.Repository.open(icechunk.local_filesystem_storage(path))
        return repo.readonly_session("main").store
    from zarr.storage import LocalStore

    return LocalStore(path, read_only=True)


class LazyCell:
    """Open arrays of one cell store on demand (one small metadata read per
    array) instead of materialising metadata for all ~350 arrays up front,
    which costs ~18 ms per cell with ``zarr.open_consolidated``.

    Works on directory, zip and Icechunk stores. Scalar fields packed by
    :func:`bench.zarr_compact.compact_cell` are resolved transparently: the
    packed array is decoded once per cell and the column returned as NumPy.
    """

    def __init__(self, path: str):
        self.path = path
        if fsutil.is_uri(path):
            fsutil.use_python_pipeline_for_remote()
        self.store = open_store(path)
        self._cache: dict[str, object] = {}
        self._packed_map = None
        self._packed: dict[str, np.ndarray] = {}
        # In a bucket every metadata read is a round trip, so read the root
        # once (consolidated metadata for dir/zip, the snapshot for Icechunk)
        # and open arrays from it without further GETs.
        # Bucket directory stores: every metadata read is a round trip, so read
        # the consolidated root once and open arrays from it. Zip and Icechunk
        # stores answer key lookups from an in-memory index (central directory /
        # snapshot), so they use cheap per-key checks like local directories.
        remote_dir = fsutil.is_uri(path) and not path.endswith((".zip", ".icechunk"))
        self._root = zarr.open_group(self.store, mode="r", zarr_format=3) if remote_dir else None
        if self._root is not None:
            self._keys = set(self._root.array_keys())
            self._packed_map = dict(self._root.attrs.get("packed_scalars", {}))

    def packed_map(self) -> dict:
        if self._packed_map is None:
            root = zarr.open_group(self.store, mode="r", zarr_format=3, use_consolidated=False)
            self._packed_map = dict(root.attrs.get("packed_scalars", {}))
        return self._packed_map

    def __getitem__(self, name: str):
        a = self._cache.get(name)
        if a is not None:
            return a
        pm = {} if self._exists(name) else self.packed_map()
        if name in pm:
            arr_name, col = pm[name]
            if arr_name not in self._packed:
                self._packed[arr_name] = self._open(arr_name)[:]
            a = self._packed[arr_name][:, col]
        else:
            a = self._open(name)
        self._cache[name] = a
        return a

    def _open(self, name: str):
        if self._root is not None:
            return self._root[name]
        return zarr.open_array(self.store, path=name, mode="r", zarr_format=3)

    def _exists(self, name: str) -> bool:
        if hasattr(self, "_keys"):
            return name in self._keys
        if not self.path.endswith((".zip", ".icechunk")):
            return os.path.exists(os.path.join(self.path, name, "zarr.json"))
        # Listing every array of a zip/Icechunk store costs 6-45 ms per cell
        # (consolidated-metadata parse + listing); one key lookup is ~0.1 ms.
        from zarr.core.sync import sync

        return sync(self.store.exists(f"{name}/zarr.json"))

    def __contains__(self, name: str) -> bool:
        return name in self.packed_map() or self._exists(name)

    def names(self) -> list[str]:
        root = self._root if self._root is not None else zarr.open_group(self.store, mode="r", zarr_format=3)
        return sorted(set(root.array_keys()) | set(self.packed_map()))


def _dask_var(arr: zarr.Array):
    import dask.array as da

    # One Dask task per shard (or per chunk if unsharded): far fewer tasks than
    # one per inner chunk, and each task still decodes only what it needs.
    chunks = arr.shards or arr.chunks
    return da.from_array(arr, chunks=chunks, inline_array=True)


def open_experiment_fast(cells: list[tuple[str, dict]], variables: list[str]) -> xr.Dataset:
    """Same result as :func:`open_experiment`, built directly from the needed
    arrays (Dask-backed) without ``xr.open_zarr`` parsing every variable."""
    import dask.array as da

    if cells and fsutil.is_uri(cells[0][0]):
        # Remote: open cells concurrently (each open is a few round trips).
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(32) as pool:
            lazy = list(pool.map(LazyCell, [p for p, _ in cells]))
    else:
        lazy = [LazyCell(p) for p, _ in cells]
    times = [c["time"] for c in lazy]
    n = [t.shape[0] for t in times]
    coords = {"time": ("row", np.concatenate([t[:] for t in times]))}
    for k in ("experiment_id", "variant", "lineage_seed", "generation", "agent_id"):
        coords[k] = ("row", np.repeat([part[k] for _, part in cells], n))
    data_vars = {}
    for v in variables:
        arrs = [c[v] for c in lazy]
        if isinstance(arrs[0], np.ndarray):  # packed scalar column, already in memory
            data_vars[v] = (["row"], da.from_array(np.concatenate(arrs), chunks=-1))
            continue
        dims = ["row"] + list(arrs[0].metadata.dimension_names[1:])
        data_vars[v] = (dims, da.concatenate([_dask_var(a) for a in arrs], axis=0))
    return xr.Dataset(data_vars, coords=coords)
