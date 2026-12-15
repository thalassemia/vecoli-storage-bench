"""Check that a Zarr cell store holds exactly the same data as the Parquet output
for the same cell (every column, every timestep)."""
import glob, sys
import numpy as np, polars as pl, pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq, zarr
from bench.zarr_reader import read_ragged

def verify(pq_dir: str, zarr_path: str) -> list[str]:
    files = sorted(glob.glob(pq_dir + "/*.pq"), key=lambda f: int(f.split("/")[-1][:-3]))
    t = pa.concat_tables([pl.read_parquet(f, hive_partitioning=False).to_arrow() for f in files], promote_options="permissive").sort_by("time")
    from bench.zarr_reader import LazyCell
    g = LazyCell(zarr_path)
    problems = []
    for name in t.column_names:
        col = t[name].combine_chunks()
        try:
            if name in g and getattr(g[name], "attrs", {}).get("encoding") == "json":
                problems.append(f"{name}: stored as JSON"); continue
            if (name + ".values") in g:
                rows = read_ragged(g, name)
                ref = col.to_pylist()
                ok = all((len(r) == 0 and (x is None or len(x) == 0)) or np.array_equal(r, np.asarray(x)) for r, x in zip(rows, ref))
                if not ok: problems.append(f"{name}: ragged mismatch")
                continue
            if name not in g:
                n_nonempty = sum(1 for x in col.to_pylist() if x)
                if n_nonempty: problems.append(f"{name}: missing")
                continue
            z = g[name][:]
            if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
                ok = list(map(str, z)) == col.to_pylist()
            else:
                if pa.types.is_nested(col.type) and col.null_count:
                    # null rows -> Zarr fill value (NaN); compare the rest
                    lst = col.to_pylist()
                    nulls = np.array([x is None for x in lst])
                    ref = np.asarray([x for x in lst if x is not None])
                    ok = bool(np.isnan(z[nulls]).all()) and np.array_equal(z[~nulls], ref.astype(z.dtype), equal_nan=True)
                    if ok: problems.append(f"{name}: OK ({nulls.sum()} null rows stored as NaN)")
                    continue
                ref = pl.from_arrow(col).to_numpy() if not pa.types.is_nested(col.type) else np.asarray(col.to_pylist())
                ok = z.shape == ref.shape and np.array_equal(z, ref.astype(z.dtype), equal_nan=z.dtype.kind == "f")
                if ok and not pa.types.is_nested(col.type) and ref.dtype != z.dtype: problems.append(f"{name}: dtype {ref.dtype}->{z.dtype}")
            if not ok: problems.append(f"{name}: value mismatch")
        except Exception as e:  # noqa
            problems.append(f"{name}: {type(e).__name__} {e}")
    return problems

if __name__ == "__main__":
    p = verify(sys.argv[1], sys.argv[2])
    print("\n".join(p) or "IDENTICAL")
