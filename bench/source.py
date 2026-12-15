"""Replay real vEcoli output as emitter input.

Real simulation output (written by vEcoli's ParquetEmitter) is loaded and turned
back into the per-timestep nested dicts that vivarium hands to an emitter, so
that every storage backend is fed byte-identical, realistic data.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import polars as pl

from bench.vendored.parquet_emitter import USE_UINT16, USE_UINT32

DEFAULT_VECOLI_OUT = os.environ.get("VECOLI_OUT", "/Users/seancheah/vEcoli/out")

# Two distinct real cells with the default (226-column) listener set.
DEFAULT_SOURCES = [
    "test_installation_1/history/experiment_id=test_installation_1/variant=0/"
    "lineage_seed=0/generation=1/agent_id=0",
    "test_installation_1/history/experiment_id=test_installation_1/variant=0/"
    "lineage_seed=0/generation=2/agent_id=00",
]


@dataclass
class SourceCell:
    history_dir: str
    config: dict[str, Any]
    columns: dict[str, Any]  # name -> np.ndarray (time, ...) or list (ragged/object)
    n_steps: int

    def emit_dicts(self, experiment_id: str, variant: int, seed: int, agent_id: str):
        """Yield the config emit followed by one history emit per timestep."""
        cfg = dict(self.config)
        cfg.update(
            experiment_id=experiment_id,
            variant=variant,
            lineage_seed=seed,
            agent_id=agent_id,
        )
        yield {"table": "configuration", "data": cfg}
        for i in range(self.n_steps):
            yield {"table": "history", "data": self.step(i)}

    def step(self, i: int) -> dict[str, Any]:
        agent: dict[str, Any] = {}
        for name, col in self.columns.items():
            if name == "time":
                continue
            v = col[i]
            node = agent
            parts = name.split("__")
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = v
        return {"time": float(self.columns["time"][i]), "agents": {"0": agent}}


def _sim_dtype(name: str, arr_dtype: np.dtype) -> np.dtype:
    # The emitter downcasts these fields; in the simulation they are int64.
    if name in USE_UINT16 or name in USE_UINT32:
        return np.dtype(np.int64)
    return arr_dtype


def _column_to_python(name: str, col: pa.ChunkedArray) -> Any:
    col = col.combine_chunks()
    t = col.type
    if pa.types.is_fixed_size_list(t):
        col = col.cast(pa.large_list(t.value_type))
        t = col.type
    if (pa.types.is_large_list(t) or pa.types.is_list(t)) and col.null_count:
        # e.g. a listener that emits None on the first timestep
        dt = None
        out = []
        for x in col.to_pylist():
            if x is None:
                out.append(None)
            else:
                a = np.asarray(x)
                dt = dt or _sim_dtype(name, a.dtype)
                out.append(a.astype(dt))
        return out
    if pa.types.is_large_list(t) or pa.types.is_list(t):
        inner = t.value_type
        lens = pc.list_value_length(col).to_numpy(zero_copy_only=False)
        if pa.types.is_null(inner):
            return [[] for _ in range(len(col))]
        if pa.types.is_large_list(inner) or pa.types.is_list(inner):
            # 2-D: assume rectangular (true for vEcoli's 2-D listeners)
            mid = pc.list_flatten(col)
            inner_len = pc.list_value_length(mid).to_numpy(zero_copy_only=False)
            flat = pc.list_flatten(mid).to_numpy(zero_copy_only=False)
            assert (lens == lens[0]).all() and (inner_len == inner_len[0]).all()
            arr = flat.reshape(len(col), int(lens[0]), int(inner_len[0]))
            return arr.astype(_sim_dtype(name, arr.dtype))
        flat = pc.list_flatten(col).to_numpy(zero_copy_only=False)
        flat = flat.astype(_sim_dtype(name, flat.dtype), copy=False)
        if len(lens) and (lens == lens[0]).all():
            return flat.reshape(len(col), int(lens[0]))
        offs = np.concatenate([[0], np.cumsum(lens)])
        return [flat[offs[j] : offs[j + 1]] for j in range(len(col))]
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        return col.to_pylist()
    arr = col.to_numpy(zero_copy_only=False)
    return arr


def load_source_cell(rel_dir: str, out_dir: str = DEFAULT_VECOLI_OUT, max_steps: int | None = None) -> SourceCell:
    hdir = os.path.join(out_dir, rel_dir)
    files = sorted(glob.glob(os.path.join(hdir, "*.pq")), key=lambda f: int(os.path.basename(f)[:-3]))
    # Polars, not pyarrow: Polars can write files pyarrow refuses to read
    # (null rows in fixed-size lists from the emitter's fallback path).
    tbl = pa.concat_tables([pl.read_parquet(f, hive_partitioning=False).to_arrow() for f in files],
                           promote_options="permissive")
    if max_steps is not None:
        tbl = tbl.slice(0, max_steps)
    tbl = tbl.sort_by("time")
    cols = {name: _column_to_python(name, tbl[name]) for name in tbl.column_names}
    cdir = hdir.replace("/history/", "/configuration/")
    cfg_tbl = pq.ParquetFile(os.path.join(cdir, "config.pq")).read()
    drop = {"experiment_id", "variant", "lineage_seed", "generation", "agent_id"}
    config = {k: v[0] for k, v in cfg_tbl.to_pydict().items() if k not in drop}
    return SourceCell(hdir, config, cols, tbl.num_rows)


def cell_plan(n_variants: int, n_seeds: int, n_gens: int) -> Iterator[tuple[int, int, str, int]]:
    """(variant, seed, agent_id, source_index) for a single-lineage experiment."""
    for v in range(n_variants):
        for s in range(n_seeds):
            for g in range(1, n_gens + 1):
                yield v, s, "0" * g, (v + s + g) % len(DEFAULT_SOURCES)
