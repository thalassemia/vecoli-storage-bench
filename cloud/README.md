# Running the benchmarks on Compute Engine or EC2

Everything reads and writes a real bucket from a VM in the **same region** as
the bucket (cross-region adds latency and egress charges). One run produces a
single tarball, `results/cloud/<run_id>.tar.gz`, that contains everything
needed to write it up: copy it back to your workstation, untar it into
`results/cloud/`, and point me at it.

## 1. One-time: bucket and permissions

GCS:
```bash
gcloud storage buckets create gs://MY-BUCKET --location=us-central1 --uniform-bucket-level-access
# VM service account needs roles/storage.objectAdmin on the bucket
gcloud storage buckets add-iam-policy-binding gs://MY-BUCKET \
  --member=serviceAccount:SA_EMAIL --role=roles/storage.objectAdmin
```

S3:
```bash
aws s3 mb s3://MY-BUCKET --region us-east-1
# Instance role needs s3:GetObject, s3:PutObject, s3:DeleteObject, s3:ListBucket on the bucket
```

## 2. From your workstation: upload code + source cells (~1 GB)

```bash
./cloud/upload_sources.sh gs://MY-BUCKET/vecoli-bench     # or s3://MY-BUCKET/vecoli-bench
```
Commit first: only committed code is uploaded (`git archive HEAD`).

## 3. Create a VM

Suggested sizes (8 vCPU / 32 GB, matching a typical analysis node, with fast local scratch):

| Provider | Instance | Notes |
| --- | --- | --- |
| GCE | `n2-standard-8` + 1 local SSD (375 GB), or `c3-standard-8-lssd` | mount the local SSD at `/mnt/ssd` and use `STAGING_DIR=/mnt/ssd/staging` |
| EC2 | `m6id.2xlarge` / `m7gd.2xlarge` (NVMe instance store) | mount NVMe at `/mnt/ssd` |

Give it a boot disk of at least 100 GB and the service account / instance
role from step 1.

```bash
# GCE example
gcloud compute instances create vecoli-bench --zone=us-central1-a \
  --machine-type=n2-standard-8 --local-ssd=interface=NVME \
  --boot-disk-size=100GB --image-family=debian-12 --image-project=debian-cloud \
  --service-account=SA_EMAIL --scopes=cloud-platform
```

## 4. On the VM

```bash
# copy setup_instance.sh over (or curl it from the bucket), then:
BUCKET_URI=gs://MY-BUCKET/vecoli-bench bash setup_instance.sh
cd ~/vecoli-bench/repo
# optional: put staging on local SSD
sudo mkfs.ext4 -F /dev/nvme0n1 && sudo mkdir -p /mnt/ssd && sudo mount /dev/nvme0n1 /mnt/ssd && sudo chown $USER /mnt/ssd
BUCKET_URI=gs://MY-BUCKET/vecoli-bench VECOLI_OUT=~/vecoli-bench/sources \
  STAGING_DIR=/mnt/ssd/staging nohup ./cloud/run_cloud_bench.sh > run.log 2>&1 &
tail -f run.log
```

Default phases take about 1.5–3 hours on an 8-vCPU VM. `PHASES` selects a
subset, e.g. `PHASES="probe read" DATASETS_URI=gs://.../runs/<old id>/datasets`
re-reads datasets kept from an earlier run (`KEEP_DATA=1`). Add `scale` for a
128-cell read test (server-side copies, ~60 GB per format; costs storage while
it exists).

For a quick smoke test (~10 min) before the full run:

```bash
REPS=1 READ_REPS=1 PROBE_MB=64 WRITE_EMITTERS="parquet zarr-compact-zip" \
  BUILD_ARGS="--variants 1 --seeds 1 --gens 2" RUN_ID=smoke \
  BUCKET_URI=... VECOLI_OUT=... ./cloud/run_cloud_bench.sh
```

## 5. Bring results home

```bash
gcloud storage cp gs://MY-BUCKET/vecoli-bench/results/<run_id>.tar.gz .   # or aws s3 cp
mkdir -p results/cloud && tar xzf <run_id>.tar.gz -C results/cloud
```

## What a run measures

| Phase | What | Output |
| --- | --- | --- |
| `probe` | Bucket throughput (1 GiB put/get), 1 MiB ranged-read latency, 64 KiB PUT/GET/HEAD latency, concurrency-32 small-object rates, LIST of 1,000 objects | `probe.jsonl` |
| `write` | One real cell through each emitter, written to the bucket: `parquet` (current vEcoli emitter, direct), `zarr-sharded` (direct, ~1,160 objects), `zarr-compact-{zip,icechunk,dir}` (local staging, compacted and uploaded at `finalize`) | `write.jsonl` |
| `compact` | Compaction as a separate task: staging store **in the bucket** → compacted store in the bucket (zip / icechunk / dir, 1 and 4 threads) | `compact.jsonl` |
| `build` | 16-cell experiment in 4 formats in the bucket | `datasets.json` (objects, bytes) |
| `read` | 11 access patterns × DuckDB, Polars, Zarr (sharded, zip, icechunk), Xarray (zip, icechunk). First repetition is a fresh process with no local cache | `read.jsonl` |
| `scale` | Same reads on a 128-cell copy | `read_scaled.jsonl` |

## Output format

```
results/cloud/<run_id>/
  run.json          machine type, zone/region, vCPUs, RAM, bucket + location,
                    library versions, repo commit, phases, start/finish time
  probe.jsonl       one JSON object per probe test
  write.jsonl       same schema as results/write.jsonl (+ compact_s)
  compact.jsonl     same schema as results/compact.jsonl
  read.jsonl        same schema as results/read.jsonl
  read_scaled.jsonl (scale phase only)
  datasets.json     bytes and object count per dataset format
  summary.md        human-readable tables generated from the above
  logs/             full stdout/stderr per phase (errors land here)
```

## Caveats

- GCS access goes through `gcsfs` (Parquet/DuckDB use DuckDB's fsspec
  registration, as vEcoli does); S3 uses DuckDB `httpfs` with the credential
  chain. Icechunk uses its native GCS/S3 clients.
- Remote reads use obstore (Rust `object_store`) by default; the runner also
  repeats the zarr reads through fsspec (`read_fsspec.jsonl`). Zip cells are
  read with `bench/zipstore.py::IndexedZipStore`: one suffix-range GET for
  the tail (central directory, `.zipindex.json`, all `zarr.json`), then one
  ranged GET per chunk.
- The moto S3 mock copies the whole object for every range request, so remote
  zip timings from a mock are meaningless; only real buckets count.
- The Rust `zarrs` codec pipeline only accelerates local directory stores;
  every bucket store (and local zip / Icechunk) uses zarr-python's default
  pipeline. Results record the pipeline that was *requested*.
- "Cold" in a bucket = a fresh process (no fsspec / DuckDB / Polars caches);
  there is no page-cache flush as in the local benchmark.
- The S3 code path was tested end to end against a local moto S3 server
  (`AWS_ENDPOINT_URL=...`, see `tests/test_zarr_emitter.py::test_bucket_output`);
  all engines returned identical results. GCS has not been run yet: if the
  first GCS run fails, `logs/` in the tarball will show where.
