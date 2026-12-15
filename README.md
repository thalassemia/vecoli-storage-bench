# vecoli-storage-bench

Benchmarks for storing and analysing vEcoli simulation output:
**Parquet** (current default; read with DuckDB or Polars) vs **Zarr v3**
(read with zarr-python, or Xarray + Dask).

All data is real vEcoli output (`vEcoli/out/test_installation_1`) replayed
through the emitters, so dtypes, widths, sparsity, ragged fields and
compressibility are all realistic. The findings are in [REPORT.md](REPORT.md).

## Layout

| Path | What |
| --- | --- |
| `bench/vendored/parquet_emitter.py` | vEcoli's `ParquetEmitter` + DuckDB helpers, copied unmodified (vivarium `Emitter` base replaced by a no-op shim) |
| `bench/zarr_emitter.py` | `ZarrEmitter`: same interface/buffering as `ParquetEmitter`, writes one Zarr v3 group per cell, with dtype/shape/chunk inference (see module docstring). `XarrayZarrEmitter`: same, but dense fields written via `xarray.Dataset.to_zarr(append_dim="time")` |
| `bench/zarr_compact.py` | `compact_cell`: rewrites a finished cell into a low-file-count layout (scalars packed per dtype, full-run shards) as one `.zarr.zip`, an Icechunk repo or a compacted directory. Also a CLI (`python -m bench.zarr_compact`) for a standalone compaction task. The emitter calls it at `finalize` when `final_store` is set |
| `bench/zarr_reader.py` | `list_cells` (partition pruning by path), `LazyCell` / `open_experiment_fast` (open only the arrays a query needs; resolves packed scalars), `open_cell`, `open_experiment` (generic Xarray), `open_store` (dir / zip / Icechunk, local or bucket), `read_ragged` |
| `bench/fsutil.py` | Local-path / `gs://` / `s3://` helpers (zarr stores, Icechunk storage, uploads, remote zip by byte ranges, DuckDB/Polars options) |
| `bench/compact_bench.py` | Compaction benchmark (one cell, one target, N threads) |
| `bench/source.py` | Loads a real cell and replays it as per-timestep emit dicts |
| `bench/write_bench.py` | Write benchmark (one cell through one emitter) |
| `bench/build_datasets.py` | Builds 16-cell experiments in each format for read benchmarks |
| `bench/queries.py` | 11 access patterns from vEcoli analysis scripts, per engine |
| `bench/read_bench.py` | Read benchmark runner (one engine/format/query per process, cold first rep) |
| `bench/verify.py` | Checks a Zarr cell is value-identical to the Parquet output |
| `tests/` | Edge cases for the inference layer, compaction round trips, bucket round trips (with `AWS_ENDPOINT_URL`) |
| `scripts/` | Benchmark drivers: `run_write.sh`, `run_read.py`, `run_compact.sh`, `compact_dataset.py`, `make_scaled.py`, `summarize.py` |
| `cloud/` | Compute Engine / EC2 benchmark scripts writing to GCS / S3 — see [cloud/README.md](cloud/README.md) |
| `nextflow/compact_cell.nf` | Sketch of a per-cell compaction process for vEcoli's Nextflow workflow |
| `results/` | Raw JSONL results and summary tables |

## Reproduce

```bash
uv sync --extra zarrs
uv run pytest -q                                  # emitter edge cases
./scripts/run_write.sh                            # write benchmark  -> results/write.jsonl
uv run python -m bench.build_datasets             # 16 cells x 3 formats (~25 GB) in data/datasets
uv run python scripts/run_read.py                 # read benchmark   -> results/read.jsonl
uv run python scripts/summarize.py                # tables in results/

# file-count reduction
./scripts/run_compact.sh                          # compaction benchmark -> results/compact.jsonl
uv run python scripts/compact_dataset.py --store zip   # data/datasets/zarr-compact-zip (also icechunk, dir)
uv run python scripts/run_read.py --combos duckdb:parquet,zarr:zarr-sharded,zarr:zarr-compact-zip --results results/read_compact.jsonl
uv run python scripts/make_scaled.py --variants 16 --formats parquet,zarr-sharded,zarr-compact-zip   # 128 cells (APFS clones)
uv run python scripts/run_read.py --root data/datasets_scaled --reps 2 --results results/read_scaled_compact.jsonl
```

Bucket tests against a local S3 server:

```bash
uv sync --extra zarrs --extra cloud && uv pip install "moto[server]"
uv run moto_server -p 5055 &
AWS_ENDPOINT_URL=http://127.0.0.1:5055 AWS_ACCESS_KEY_ID=x AWS_SECRET_ACCESS_KEY=x AWS_ALLOW_HTTP=true uv run pytest -q
```

`VECOLI_OUT` overrides where source cells are read from (default
`/Users/seancheah/vEcoli/out`).
