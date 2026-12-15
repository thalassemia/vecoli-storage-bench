| emitter | threaded | wall s/cell | writer s/cell | main-thread ms/step | max stall ms | MB/cell | files/cell | peak RSS +MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| zarr-chunked | True | 4.12 | 3.07 | 0.71 | 37 | 469 | 1162 | 1352 |
| zarr-chunked-zarrs | False | 4.20 | 2.10 | 0.72 | 346 | 471 | 1162 | 1225 |
| zarr-chunked-zarrs | True | 4.20 | 2.69 | 0.72 | 35 | 471 | 1162 | 1023 |
| zarr-sharded-zarrs | True | 4.28 | 2.72 | 0.75 | 30 | 486 | 1162 | 1161 |
| zarr-sharded-zarrs | False | 4.44 | 2.40 | 0.75 | 440 | 486 | 1162 | 1249 |
| zarr-sharded-blosc-zarrs | True | 4.47 | 3.16 | 0.76 | 37 | 531 | 1162 | 1245 |
| zarr-chunked | False | 4.57 | 2.61 | 0.71 | 382 | 469 | 1162 | 1090 |
| zarr-sharded | True | 4.89 | 4.09 | 0.73 | 91 | 486 | 1162 | 1214 |
| zarr-sharded-blosc-zarrs | False | 5.22 | 3.12 | 0.76 | 553 | 531 | 1162 | 1223 |
| zarr-sharded | False | 5.25 | 3.32 | 0.73 | 524 | 486 | 1162 | 1287 |
| parquet | True | 5.99 | 5.67 | 0.69 | 282 | 482 | 10 | 1430 |
| xarray-sharded-zarrs | True | 6.85 | 6.17 | 0.72 | 852 | 486 | 1162 | 1144 |
| parquet | False | 7.20 | 5.34 | 0.69 | 831 | 482 | 10 | 1370 |
| xarray-sharded-zarrs | False | 7.52 | 5.54 | 0.72 | 1099 | 486 | 1162 | 1160 |
