#!/usr/bin/env bash
# Run on your workstation. Uploads (1) this repo as a tarball and (2) the two
# real vEcoli source cells used by every benchmark, to the bucket.
#
#   ./cloud/upload_sources.sh gs://my-bucket/vecoli-bench     # or s3://my-bucket/vecoli-bench
#
# Needs `gcloud` (for gs://) or `aws` (for s3://) authenticated locally.
set -euo pipefail
BUCKET_URI=${1:?usage: upload_sources.sh gs://bucket/prefix | s3://bucket/prefix}
BUCKET_URI=${BUCKET_URI%/}
REPO=$(cd "$(dirname "$0")/.." && pwd)
VECOLI_OUT=${VECOLI_OUT:-/Users/seancheah/vEcoli/out}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

echo "Packing repo at $(git -C "$REPO" rev-parse --short HEAD) (uncommitted changes are NOT included)"
git -C "$REPO" archive --format=tar.gz --add-virtual-file="COMMIT:$(git -C "$REPO" rev-parse --short HEAD)" -o "$TMP/repo.tar.gz" HEAD

echo "Packing source cells from $VECOLI_OUT"
SRC=test_installation_1
( cd "$VECOLI_OUT" && tar czf "$TMP/sources.tar.gz" \
    "$SRC/history/experiment_id=$SRC/variant=0/lineage_seed=0/generation=1/agent_id=0" \
    "$SRC/history/experiment_id=$SRC/variant=0/lineage_seed=0/generation=2/agent_id=00" \
    "$SRC/configuration/experiment_id=$SRC/variant=0/lineage_seed=0/generation=1/agent_id=0" \
    "$SRC/configuration/experiment_id=$SRC/variant=0/lineage_seed=0/generation=2/agent_id=00" )
ls -lh "$TMP"

case "$BUCKET_URI" in
  gs://*) gcloud storage cp "$TMP/repo.tar.gz" "$TMP/sources.tar.gz" "$BUCKET_URI/inputs/" ;;
  s3://*) aws s3 cp "$TMP/repo.tar.gz" "$BUCKET_URI/inputs/repo.tar.gz"
          aws s3 cp "$TMP/sources.tar.gz" "$BUCKET_URI/inputs/sources.tar.gz" ;;
  *) echo "BUCKET_URI must start with gs:// or s3://"; exit 1 ;;
esac
echo "Uploaded to $BUCKET_URI/inputs/"
