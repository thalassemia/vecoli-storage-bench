# Cloud benchmark run gcp-n4d-standard-16-20261215T063656Z

- provider: gcp
- instance_type: n4d-standard-16
- zone: us-west1-c
- region: us-west1
- vcpus: 16
- mem_gb: 62.8
- bucket_uri: gs://vecoli-storage-bench/test
- bucket_location: US
- staging_dir: /tmp/vecoli_staging
- repo_commit: 3795fec
- started_utc: 2026-12-15T06:36:56.185797+00:00

## Datasets

```
{
 "build_timings.json": {
  "bytes": 74,
  "objects": 1
 },
 "parquet": {
  "bytes": 7779658800,
  "objects": 152
 },
 "zarr-compact-zip": {
  "bytes": 7785711096,
  "objects": 16
 }
}
```

## Bucket probe


| test | result |
| --- | --- |
| large_put | mb=1024, seconds=6.686, mb_per_s=153.2 |
| large_get | mb=1024, seconds=1.658, mb_per_s=617.6 |
| range_get_1mib | n=50, p50_ms=32.93, p90_ms=46.08 |
| small_put_seq | n=200, kib=64, p50_ms=158.1, p90_ms=167.1 |
| small_get_seq | n=200, kib=64, p50_ms=31.91, p90_ms=38.05 |
| head_seq | n=100, p50_ms=19.17 |
| small_put_conc32 | n=1000, kib=64, seconds=4.824, objects_per_s=207.3 |
| small_get_conc32 | n=1000, kib=64, seconds=0.9254, objects_per_s=1081 |
| list_1000 | n=1000, seconds=0.06112 |

## Write (one cell to the bucket)

| emitter | threaded | wall s/cell | writer s/cell | main-thread ms/step | max stall ms | MB/cell | files/cell | peak RSS +MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| zarr-compact-dir | True | 9.59 | 3.26 | 1.48 | 98 | 486 | 536 | 3155 |
| parquet | True | 10.40 | 9.68 | 3.08 | 816 | 486 | 10 | 1758 |
| zarr-compact-zip | True | 11.60 | 3.33 | 1.51 | 97 | 487 | 1 | 2380 |

## Compaction (bucket -> bucket)


| store | workers | pipeline | n | wall s | CPU s | peak RSS +MB | in MB | in files | out MB | out files |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| zip | 1 | zarrs | 2 | 22.24 | 8.74 | 563 | 452 | 1137 | 452 | 1 |
| zip | 4 | zarrs | 2 | 9.63 | 11.07 | 1188 | 452 | 1137 | 452 | 1 |

## Read


read: first_s (seconds)

| query | duckdb/parquet | polars/parquet | zarr/zarr-compact-zip/default | xarray/zarr-compact-zip/default |
| --- | --- | --- | --- | --- |
| scalar_ts | 0.95 | 0.61 | 1.27 | 1.73 |
| doubling_time | 0.81 | 0.51 | 1.00 | 1.06 |
| bulk_idx | 1.73 | 0.66 | 1.32 | 3.40 |
| monomer_mean | 1.36 | 1.28 | 1.43 | 2.40 |
| single_cell | 1.99 | 0.85 | 1.01 | 1.06 |
| filter_gen | 0.41 | 0.39 | 0.57 | 0.74 |
| tf_slice | 3.01 | 1.32 | 3.37 | 4.76 |
| ragged_len | 1.00 | 0.58 | 1.02 | 1.43 |
| all_scalars | 11.54 | 0.97 | 1.26 | 2.05 |
| final_bulk | 1.58 | 0.72 | 1.20 | 6.52 |
| list_columns | 0.18 | 0.19 | 0.43 | 3.96 |

read: median_s (seconds)

| query | duckdb/parquet | polars/parquet | zarr/zarr-compact-zip/default | xarray/zarr-compact-zip/default |
| --- | --- | --- | --- | --- |
| scalar_ts | 0.73 | 0.40 | 0.74 | 1.23 |
| doubling_time | 0.49 | 0.36 | 0.63 | 0.69 |
| bulk_idx | 1.39 | 0.59 | 1.21 | 2.99 |
| monomer_mean | 1.03 | 0.98 | 1.20 | 2.05 |
| single_cell | 1.80 | 0.53 | 0.61 | 0.77 |
| filter_gen | 0.36 | 0.20 | 0.25 | 0.40 |
| tf_slice | 2.45 | 1.17 | 3.37 | 4.46 |
| ragged_len | 0.81 | 0.49 | 0.69 | 1.06 |
| all_scalars | 8.72 | 0.62 | 0.89 | 1.68 |
| final_bulk | 1.34 | 0.67 | 0.82 | 4.32 |
| list_columns | 0.12 | 0.07 | 0.09 | 2.80 |
fingerprint mismatches: none

## Read via fsspec (obstore is the default above)


read_fsspec: first_s (seconds)

| query | zarr/zarr-compact-zip/default | zarr/zarr-sharded/default |
| --- | --- | --- |
| scalar_ts | 0.74 |  |
| doubling_time | 0.66 | 0.28 |
| bulk_idx | 1.22 |  |
| monomer_mean | 1.04 |  |
| single_cell | 1.06 |  |
| filter_gen | 0.53 | 0.28 |
| tf_slice | 3.34 |  |
| ragged_len | 0.69 |  |
| all_scalars | 0.84 |  |
| final_bulk | 1.05 |  |
| list_columns | 0.47 |  |

read_fsspec: median_s (seconds)

| query | zarr/zarr-compact-zip/default | zarr/zarr-sharded/default |
| --- | --- | --- |
| scalar_ts | 0.49 |  |
| doubling_time | 0.66 | 0.04 |
| bulk_idx | 0.91 |  |
| monomer_mean | 0.71 |  |
| single_cell | 0.76 |  |
| filter_gen | 0.25 | 0.05 |
| tf_slice | 3.22 |  |
| ragged_len | 0.46 |  |
| all_scalars | 0.68 |  |
| final_bulk | 0.73 |  |
| list_columns | 0.21 |  |
fingerprint mismatches: {'doubling_time': {0.0, 736.0}, 'filter_gen': {0.0, 6636.0}}

## Read, scaled to 128 cells

