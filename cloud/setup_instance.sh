#!/usr/bin/env bash
# Run on a fresh Compute Engine or EC2 VM (Debian/Ubuntu or Amazon Linux).
# Downloads the repo + source cells uploaded by upload_sources.sh and installs
# the Python environment.
#
#   curl/scp this file to the VM, then:
#   BUCKET_URI=gs://my-bucket/vecoli-bench bash setup_instance.sh
#
# Credentials: on GCE the VM's service account needs Storage Object Admin on
# the bucket; on EC2 the instance role needs s3:GetObject/PutObject/
# DeleteObject/ListBucket on the bucket. No keys are stored on the VM.
set -euo pipefail
BUCKET_URI=${BUCKET_URI:?set BUCKET_URI=gs://bucket/prefix or s3://bucket/prefix}
BUCKET_URI=${BUCKET_URI%/}
WORK=${WORK:-$HOME/vecoli-bench}
mkdir -p "$WORK"
cd "$WORK"

if command -v apt-get >/dev/null; then
  sudo apt-get update -qq && sudo apt-get install -y -qq curl git tar pigz >/dev/null
elif command -v dnf >/dev/null; then
  sudo dnf install -y -q curl git tar pigz >/dev/null
fi
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

fetch() {  # fetch <remote> <local>
  case "$BUCKET_URI" in
    gs://*) gcloud storage cp "$1" "$2" ;;
    s3://*) aws s3 cp "$1" "$2" ;;
  esac
}
fetch "$BUCKET_URI/inputs/repo.tar.gz" repo.tar.gz
fetch "$BUCKET_URI/inputs/sources.tar.gz" sources.tar.gz
mkdir -p repo sources
tar xzf repo.tar.gz -C repo
tar xzf sources.tar.gz -C sources

cd repo
uv sync --extra zarrs --extra cloud
uv run --extra zarrs --extra cloud python -c "import zarr, zarrs, duckdb, polars, icechunk, gcsfs, s3fs, obstore; print('environment OK')"
cat <<MSG

Setup done. Next:
  cd $WORK/repo
  BUCKET_URI=$BUCKET_URI VECOLI_OUT=$WORK/sources ./cloud/run_cloud_bench.sh
MSG
