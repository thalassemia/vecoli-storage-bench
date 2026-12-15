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
| `bench/zarr_reader.py` | `list_cells` (partition pruning by path), `open_cell`, `open_experiment` (Xarray long-format stacking, the analogue of `read_stacked_columns`), `read_ragged` |
| `bench/source.py` | Loads a real cell and replays it as per-timestep emit dicts |
| `bench/write_bench.py` | Write benchmark (one cell through one emitter) |
| `bench/build_datasets.py` | Builds 16-cell experiments in each format for read benchmarks |
| `bench/queries.py` | 11 access patterns from vEcoli analysis scripts, per engine |
| `bench/read_bench.py` | Read benchmark runner (one engine/format/query per process, cold first rep) |
| `bench/verify.py` | Checks a Zarr cell is value-identical to the Parquet output |
| `tests/` | Edge cases for the inference layer |
| `results/` | Raw JSONL results and summary tables |

## Reproduce

```bash
uv sync --extra zarrs
uv run pytest -q                                  # emitter edge cases
./scripts/run_write.sh                            # write benchmark  -> results/write.jsonl
uv run python -m bench.build_datasets             # 16 cells x 3 formats (~25 GB) in data/datasets
uv run python scripts/run_read.py                 # read benchmark   -> results/read.jsonl
uv run python scripts/summarize.py                # tables in results/
```

`VECOLI_OUT` overrides where source cells are read from (default
`/Users/seancheah/vEcoli/out`).
