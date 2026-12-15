"""Access patterns taken from vEcoli analysis scripts, implemented per engine.

Engines
- duckdb : vEcoli's current API (dataset_sql / read_stacked_columns / named_idx
           / create_duckdb_conn), SQL written the way the analysis scripts do.
- polars : Polars lazy scan_parquet over the same hive-partitioned files.
- zarr   : zarr-python reads into NumPy, one thread per cell.
- xarray : Xarray + Dask over the Zarr stores (open_experiment, lazy, compute).

Every query returns a small fingerprint so results can be cross-checked.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl
import zarr

from bench import fsutil
from bench.vendored import parquet_emitter as pe
from bench.zarr_reader import LazyCell, list_cells, open_experiment_fast
from bench.zarr_reader import open_experiment as _open_experiment_xr

# "lazy" (default): open only the arrays a query touches; "consolidated": generic
# zarr.open_consolidated / xr.open_zarr of the whole cell.
ZOPEN_MODE = os.environ.get("ZOPEN_MODE", "lazy")

EXP = "bench"
CELL_COLS = ["experiment_id", "variant", "lineage_seed", "generation", "agent_id"]
HIVE_SCHEMA = {"experiment_id": pl.String, "variant": pl.Int64, "lineage_seed": pl.Int64,
               "generation": pl.Int64, "agent_id": pl.String}
MASS = ["listeners__mass__cell_mass", "listeners__mass__dry_mass"]
BULK_IDX = [11, 523, 1999, 4096, 6000, 8191, 10007, 12345, 14000, 16300]
MONO = "listeners__monomer_counts"
TF2D = "listeners__rna_synth_prob__n_bound_TF_per_TU"
TF_K = 5
RAGGED = "listeners__rnap_data__active_rnap_coordinates"
SINGLE_CELL = dict(variant=0, lineage_seed=0, generation=2, agent_id="00")
SINGLE_VECTORS = ["bulk", MONO, "listeners__rna_counts__mRNA_counts",
                  "listeners__fba_results__reaction_fluxes", "listeners__rna_synth_prob__actual_rna_synth_prob"]
FILTER_GEN = 4
FILTER_SCALARS = MASS + ["listeners__mass__protein_mass", "listeners__mass__rna_mass", "listeners__mass__volume"]


class Ctx:
    def __init__(self, datasets_root: str, engine: str, fmt: str):
        self.engine = engine
        self.fmt = fmt
        self.pq_dir = fsutil.join(datasets_root, "parquet")
        self.zroot = fsutil.join(datasets_root, fmt)
        self.glob = fsutil.join(self.pq_dir, EXP, "history", "*", "*", "*", "*", "*", "*.pq")
        self.pl_opts = fsutil.polars_storage_options(self.glob)
        self.pool = ThreadPoolExecutor(os.cpu_count())
        self.conn = None
        if engine in ("duckdb", "polars"):
            self.history_sql, self.config_sql, self.success_sql = pe.dataset_sql(self.pq_dir, [EXP])
            if engine == "duckdb":
                self.conn = fsutil.duckdb_conn(self.pq_dir, pe.create_duckdb_conn)
        self._scalars = None

    def scan(self) -> pl.LazyFrame:
        return pl.scan_parquet(self.glob, hive_partitioning=True, hive_schema=HIVE_SCHEMA,
                               storage_options=self.pl_opts)

    def scan_relaxed(self) -> pl.LazyFrame:
        """Per-file scans concatenated with type relaxation. Needed when the
        ParquetEmitter wrote the same column as Int64 in some cells and
        Float64 in others (it infers dtype from each cell's first value)."""
        return pl.concat([pl.scan_parquet(f, hive_partitioning=True, hive_schema=HIVE_SCHEMA,
                                          storage_options=self.pl_opts)
                          for f in self.pq_files()], how="diagonal_relaxed")

    def pq_files(self) -> list[str]:
        if fsutil.is_uri(self.glob):
            return fsutil.glob(self.glob)
        import glob as g

        return sorted(g.glob(self.glob))

    def cells(self, **filters):
        return list_cells(self.zroot, EXP, **filters)

    def scalars(self) -> list[str]:
        """Scalar numeric columns (same list for every engine), from the Parquet schema."""
        if self._scalars is None:
            import pyarrow.parquet as pq

            first = self.pq_files()[0]
            if fsutil.is_uri(first):
                fs, p = fsutil.get_fs(first)
                with fs.open(p, "rb") as f:
                    sch = pq.read_schema(f)
            else:
                sch = pq.read_schema(first)
            self._scalars = sorted(n for n, t in zip(sch.names, sch.types)
                                   if str(t) in ("double", "int64", "int32", "bool", "float") and n != "time")
        return self._scalars


def zopen(path):
    if ZOPEN_MODE == "consolidated":
        return zarr.open_consolidated(path, mode="r", zarr_format=3)
    return LazyCell(path)


def open_experiment(cells, variables, chunks=None):
    if ZOPEN_MODE == "consolidated":
        return _open_experiment_xr(cells, variables, chunks=chunks)
    return open_experiment_fast(cells, variables)


def per_cell(ctx, fn, **filters):
    cells = ctx.cells(**filters)
    return cells, list(ctx.pool.map(lambda c: fn(zopen(c[0]), c[1]), cells))


def stack_cells(cells, arrays: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    out = {k: np.concatenate([a[k] for a in arrays]) for k in arrays[0]}
    n = [len(next(iter(a.values()))) for a in arrays]
    for k in CELL_COLS:
        out[k] = np.repeat([c[1][k] for c in cells], n)
    return out


# --------------------------------------------------------------- Q1 scalar ts
def q_scalar_ts(ctx):
    if ctx.engine == "duckdb":
        df = pe.read_stacked_columns(ctx.history_sql, MASS, conn=ctx.conn)
        return float(df[MASS[0]].sum()), len(df)
    if ctx.engine == "polars":
        df = ctx.scan().select(MASS + CELL_COLS + ["time"]).sort(CELL_COLS + ["time"]).collect()
        return float(df[MASS[0]].sum()), len(df)
    if ctx.engine == "zarr":
        cells, arrs = per_cell(ctx, lambda g, p: {k: g[k][:] for k in ["time"] + MASS})
        out = stack_cells(cells, arrs)
        return float(out[MASS[0]].sum()), len(out["time"])
    ds = open_experiment(ctx.cells(), MASS, chunks={}).compute()
    return float(ds[MASS[0]].sum()), ds.sizes["row"]


# ------------------------------------------------------------ Q2 doubling time
def q_doubling_time(ctx):
    if ctx.engine == "duckdb":
        sql = pe.read_stacked_columns(ctx.history_sql, ["time"], order_results=False)
        df = ctx.conn.sql(f"""SELECT (max(time) - min(time)) / 60 AS dt, {', '.join(CELL_COLS)}
            FROM ({sql}) GROUP BY {', '.join(CELL_COLS)}""").pl()
        return float(df["dt"].sum()), len(df)
    if ctx.engine == "polars":
        df = ctx.scan().group_by(CELL_COLS).agg(((pl.col("time").max() - pl.col("time").min()) / 60).alias("dt")).collect()
        return float(df["dt"].sum()), len(df)
    if ctx.engine == "zarr":
        cells, dts = per_cell(ctx, lambda g, p: (g["time"][-1] - g["time"][0]) / 60)
        return float(np.sum(dts)), len(dts)
    ds = open_experiment(ctx.cells(), [], chunks={})
    t = ds["time"]
    g = t.groupby(ds["generation"] * 10000 + ds["variant"] * 100 + ds["lineage_seed"])
    dt = ((g.max() - g.min()) / 60).compute()
    return float(dt.sum()), dt.size


# ------------------------------------------------------- Q3 bulk named indices
def q_bulk_idx(ctx):
    names = [f"bulk_{i}" for i in BULK_IDX]
    if ctx.engine == "duckdb":
        df = pe.read_stacked_columns(ctx.history_sql, [pe.named_idx("bulk", names, [BULK_IDX])], conn=ctx.conn)
        return float(df[names].sum().sum_horizontal()[0]), len(df)
    if ctx.engine == "polars":
        df = (ctx.scan().select([pl.col("bulk").list.get(i).alias(n) for i, n in zip(BULK_IDX, names)]
                                + CELL_COLS + ["time"]).sort(CELL_COLS + ["time"]).collect())
        return float(df[names].sum().sum_horizontal()[0]), len(df)
    if ctx.engine == "zarr":
        cells, arrs = per_cell(ctx, lambda g, p: {"time": g["time"][:], "bulk": g["bulk"].oindex[:, BULK_IDX]})
        out = stack_cells(cells, arrs)
        return float(out["bulk"].sum()), len(out["time"])
    ds = open_experiment(ctx.cells(), ["bulk"], chunks={})
    sub = ds["bulk"].isel(bulk__dim1=BULK_IDX).compute()
    return float(sub.sum()), sub.shape[0]


# ------------------------------------------ Q4 per-variant mean of wide vector
def q_monomer_mean(ctx):
    if ctx.engine == "duckdb":
        sub = pe.read_stacked_columns(ctx.history_sql, [MONO], order_results=False)
        df = ctx.conn.sql(f"""
            WITH unnested_counts AS (
                SELECT unnest({MONO}) AS monomer_counts,
                    generate_subscripts({MONO}, 1) AS monomer_idx, variant
                FROM ({sub})
            ),
            average_counts AS (
                SELECT avg(monomer_counts) AS avg_counts, variant, monomer_idx
                FROM unnested_counts GROUP BY variant, monomer_idx
            )
            SELECT list(avg_counts ORDER BY monomer_idx) AS avg_monomer_counts, variant
            FROM average_counts GROUP BY variant ORDER BY variant""").pl()
        m = pe.ndlist_to_ndarray(df["avg_monomer_counts"])
        return float(m.sum()), m.shape
    if ctx.engine == "polars":
        # One lazy plan on the streaming (out-of-core) engine: explode each list
        # with its element index and average per (variant, index), the same
        # plan as the DuckDB query. Only the (variants x n) result is collected.
        df = (ctx.scan().select("variant", MONO)
              .with_columns(i=pl.int_ranges(pl.col(MONO).list.len(), dtype=pl.UInt32))
              .explode([MONO, "i"])
              .group_by("variant", "i").agg(pl.col(MONO).mean())
              .sort("variant", "i")
              .group_by("variant", maintain_order=True).agg(pl.col(MONO))
              .collect(engine="streaming"))
        m = np.stack(df[MONO].to_list())
        return float(m.sum()), m.shape
    if ctx.engine == "zarr":
        cells, parts = per_cell(ctx, lambda g, p: (p["variant"], g[MONO][:].sum(axis=0, dtype=np.float64), g[MONO].shape[0]))
        sums, counts = {}, {}
        for v, s, n in parts:
            sums[v] = sums.get(v, 0) + s
            counts[v] = counts.get(v, 0) + n
        m = np.stack([sums[v] / counts[v] for v in sorted(sums)])
        return float(m.sum()), m.shape
    ds = open_experiment(ctx.cells(), [MONO], chunks={})
    m = ds[MONO].astype(np.float64).groupby("variant").mean("row").compute()
    return float(m.sum()), m.shape


# ------------------------------------------- Q5 one cell, many mixed columns
def _single_cols(ctx):
    sc = ctx.scalars()
    return sc[:15] + SINGLE_VECTORS


def q_single_cell(ctx):
    cols = _single_cols(ctx)
    c = SINGLE_CELL
    if ctx.engine == "duckdb":
        sql = (f"SELECT {', '.join(pe.quote_columns(cols))}, time FROM ({ctx.history_sql}) "
               f"WHERE variant = {c['variant']} AND lineage_seed = {c['lineage_seed']} "
               f"AND generation = {c['generation']} AND agent_id = '{c['agent_id']}' ORDER BY time")
        df = ctx.conn.sql(sql).pl()
        return float(df[cols[0]].sum()), len(df)
    if ctx.engine == "polars":
        df = (ctx.scan().filter((pl.col("variant") == c["variant"]) & (pl.col("lineage_seed") == c["lineage_seed"])
                                & (pl.col("generation") == c["generation"]) & (pl.col("agent_id") == c["agent_id"]))
              .select(cols + ["time"]).sort("time").collect())
        return float(df[cols[0]].sum()), len(df)
    cells = ctx.cells(**c)
    if ctx.engine == "zarr":
        g = zopen(cells[0][0])
        out = dict(zip(cols, ctx.pool.map(lambda k: g[k][:], cols)))
        return float(out[cols[0]].sum()), len(out[cols[0]])
    ds = open_experiment(cells, cols, chunks={}).compute()
    return float(ds[cols[0]].sum()), ds.sizes["row"]


# ----------------------------------- Q6 partition filter + per-cell aggregates
def q_filter_gen(ctx):
    if ctx.engine == "duckdb":
        sql = pe.read_stacked_columns(f"SELECT * FROM ({ctx.history_sql}) WHERE generation = {FILTER_GEN}",
                                      FILTER_SCALARS, order_results=False)
        aggs = ", ".join(f"avg({c}) AS {c}" for c in FILTER_SCALARS)
        df = ctx.conn.sql(f"SELECT {aggs}, {', '.join(CELL_COLS)} FROM ({sql}) GROUP BY {', '.join(CELL_COLS)}").pl()
        return float(df[FILTER_SCALARS[0]].sum()), len(df)
    if ctx.engine == "polars":
        df = (ctx.scan().filter(pl.col("generation") == FILTER_GEN).group_by(CELL_COLS)
              .agg([pl.col(c).mean() for c in FILTER_SCALARS]).collect())
        return float(df[FILTER_SCALARS[0]].sum()), len(df)
    if ctx.engine == "zarr":
        cells, rows = per_cell(ctx, lambda g, p: [g[k][:].mean() for k in FILTER_SCALARS], generation=FILTER_GEN)
        return float(sum(r[0] for r in rows)), len(rows)
    ds = open_experiment(ctx.cells(generation=FILTER_GEN), FILTER_SCALARS, chunks={})
    key = ds["variant"] * 100 + ds["lineage_seed"]
    m = ds.groupby(key).mean("row").compute()
    return float(m[FILTER_SCALARS[0]].sum()), m.sizes[list(m.sizes)[0]]


# ------------------------------------------------------- Q7 slice of 2-D field
def q_tf_slice(ctx):
    if ctx.engine == "duckdb":
        expr = f"list_sum(list_transform({TF2D}, lambda x: x[{TF_K + 1}])) AS tf_bound"
        df = pe.read_stacked_columns(ctx.history_sql, [expr], conn=ctx.conn)
        return float(df["tf_bound"].sum()), len(df)
    if ctx.engine == "polars":
        df = (ctx.scan().select(pl.col(TF2D).list.eval(pl.element().list.get(TF_K)).list.sum().alias("tf_bound"),
                                *CELL_COLS, "time").sort(CELL_COLS + ["time"]).collect())
        return float(df["tf_bound"].sum()), len(df)
    if ctx.engine == "zarr":
        cells, arrs = per_cell(ctx, lambda g, p: {"time": g["time"][:],
                                                  "tf": g[TF2D][:, :, TF_K].sum(axis=1, dtype=np.int64)})
        out = stack_cells(cells, arrs)
        return float(out["tf"].sum()), len(out["time"])
    ds = open_experiment(ctx.cells(), [TF2D], chunks={})
    s = ds[TF2D].isel({f"{TF2D}__dim2": TF_K}).sum(f"{TF2D}__dim1", dtype=np.int64).compute()
    return float(s.sum()), s.size


# ---------------------------------------------------- Q8 ragged field lengths
def q_ragged_len(ctx):
    if ctx.engine == "duckdb":
        df = pe.read_stacked_columns(ctx.history_sql, [f"len({RAGGED}) AS n"], conn=ctx.conn)
        return float(df["n"].sum()), len(df)
    if ctx.engine == "polars":
        df = ctx.scan().select(pl.col(RAGGED).list.len().alias("n"), *CELL_COLS, "time").sort(CELL_COLS + ["time"]).collect()
        return float(df["n"].sum()), len(df)
    if ctx.engine == "zarr":
        cells, arrs = per_cell(ctx, lambda g, p: {"time": g["time"][:], "n": g[RAGGED + ".lengths"][:]})
        out = stack_cells(cells, arrs)
        return float(out["n"].sum()), len(out["time"])
    ds = open_experiment(ctx.cells(), [RAGGED + ".lengths"], chunks={}).compute()
    return float(ds[RAGGED + ".lengths"].sum()), ds.sizes["row"]


# ----------------------------------------------------- Q9 every scalar column
def q_all_scalars(ctx):
    sc = ctx.scalars()
    if ctx.engine == "duckdb":
        df = pe.read_stacked_columns(ctx.history_sql, pe.quote_columns(sc), conn=ctx.conn)
        return float(df[MASS[0]].sum()), df.shape
    if ctx.engine == "polars":
        df = ctx.scan_relaxed().select(sc + CELL_COLS + ["time"]).sort(CELL_COLS + ["time"]).collect()
        return float(df[MASS[0]].sum()), df.shape
    if ctx.engine == "zarr":
        cells, arrs = per_cell(ctx, lambda g, p: {k: g[k][:] for k in ["time"] + sc})
        out = stack_cells(cells, arrs)
        return float(out[MASS[0]].sum()), (len(out["time"]), len(out))
    ds = open_experiment(ctx.cells(), sc, chunks={}).compute()
    return float(ds[MASS[0]].sum()), (ds.sizes["row"], len(ds.data_vars) + len(ds.coords))


# ------------------------------------------- Q10 last timestep of wide vector
def q_final_bulk(ctx):
    if ctx.engine == "duckdb":
        sql = pe.read_stacked_columns(ctx.history_sql, ["bulk"], order_results=False)
        df = ctx.conn.sql(f"SELECT arg_max(bulk, time) AS bulk, {', '.join(CELL_COLS)} FROM ({sql}) "
                          f"GROUP BY {', '.join(CELL_COLS)} ORDER BY {', '.join(CELL_COLS)}").pl()
        m = pe.ndlist_to_ndarray(df["bulk"])
        return float(m.sum(dtype=np.float64)), m.shape
    if ctx.engine == "polars":
        last = ctx.scan().group_by(CELL_COLS).agg(pl.col("time").max()).collect()
        cond = None
        for r in last.iter_rows(named=True):
            c = pl.lit(True)
            for k in CELL_COLS:
                c = c & (pl.col(k) == r[k])
            c = c & (pl.col("time") == r["time"])
            cond = c if cond is None else cond | c
        df = ctx.scan().filter(cond).select("bulk", *CELL_COLS).sort(CELL_COLS).collect()
        m = df["bulk"].list.to_array(df["bulk"].list.len()[0]).to_numpy()
        return float(m.sum(dtype=np.float64)), m.shape
    if ctx.engine == "zarr":
        cells, rows = per_cell(ctx, lambda g, p: g["bulk"][-1])
        m = np.stack(rows)
        return float(m.sum(dtype=np.float64)), m.shape
    cells = ctx.cells()
    ds = open_experiment(cells, ["bulk"], chunks={})
    last_rows = np.cumsum([zopen(c[0])["time"].shape[0] for c in cells]) - 1
    m = ds["bulk"].isel(row=last_rows).compute()
    return float(m.sum(dtype=np.float64)), m.shape


# --------------------------------------------- Q11 open dataset, list columns
def q_list_columns(ctx):
    if ctx.engine == "duckdb":
        cols = pe.list_columns(ctx.conn, ctx.history_sql)
        return float(len(cols)), len(cols)
    if ctx.engine == "polars":
        cols = ctx.scan().collect_schema().names()
        return float(len(cols)), len(cols)
    cells = ctx.cells()
    if ctx.engine == "zarr":
        cols = LazyCell(cells[0][0]).names()
        return float(len(cols)), len(cols)
    from bench.zarr_reader import open_cell

    cols = list(open_cell(cells[0][0], chunks={}).data_vars)
    return float(len(cols)), len(cols)


QUERIES = {
    "scalar_ts": q_scalar_ts,
    "doubling_time": q_doubling_time,
    "bulk_idx": q_bulk_idx,
    "monomer_mean": q_monomer_mean,
    "single_cell": q_single_cell,
    "filter_gen": q_filter_gen,
    "tf_slice": q_tf_slice,
    "ragged_len": q_ragged_len,
    "all_scalars": q_all_scalars,
    "final_bulk": q_final_bulk,
    "list_columns": q_list_columns,
}
