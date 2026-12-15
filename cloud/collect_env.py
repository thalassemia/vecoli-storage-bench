"""Describe the machine/bucket a cloud run happened on (written to run.json).

    python cloud/collect_env.py --bucket gs://b/p [--phases "..."]   -> JSON on stdout
    python cloud/collect_env.py --bucket gs://b/p --print-id         -> default RUN_ID
    python cloud/collect_env.py --bucket ... --finish results/cloud/<id>/run.json  (adds end time)
"""
import argparse, json, os, platform, subprocess, sys, time, urllib.request
from datetime import datetime, timezone


def _get(url, headers=None, method="GET", timeout=0.5):
    try:
        req = urllib.request.Request(url, headers=headers or {}, method=method)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode()
    except Exception:
        return None


def cloud_meta() -> dict:
    g = "http://metadata.google.internal/computeMetadata/v1/instance/"
    h = {"Metadata-Flavor": "Google"}
    mt = _get(g + "machine-type", h)
    if mt:
        zone = (_get(g + "zone", h) or "").split("/")[-1]
        disks = _get(g + "disks/?recursive=true", h)
        return {"provider": "gcp", "instance_type": mt.split("/")[-1], "zone": zone,
                "region": zone.rsplit("-", 1)[0], "cpu_platform": _get(g + "cpu-platform", h),
                "disks": json.loads(disks) if disks else None}
    tok = _get("http://169.254.169.254/latest/api/token", {"X-aws-ec2-metadata-token-ttl-seconds": "300"}, "PUT")
    if tok:
        a = "http://169.254.169.254/latest/meta-data/"
        h = {"X-aws-ec2-metadata-token": tok}
        return {"provider": "aws", "instance_type": _get(a + "instance-type", h),
                "zone": _get(a + "placement/availability-zone", h), "region": _get(a + "placement/region", h)}
    return {"provider": "local", "instance_type": platform.node()}


def bucket_location(uri: str):
    try:
        if uri.startswith("gs://"):
            out = subprocess.run(["gcloud", "storage", "buckets", "describe", "gs://" + uri[5:].split("/")[0],
                                  "--format=value(location,storageClass)"], capture_output=True, text=True, timeout=30)
            return out.stdout.strip() or None
        if uri.startswith("s3://"):
            out = subprocess.run(["aws", "s3api", "get-bucket-location", "--bucket", uri[5:].split("/")[0],
                                  "--output", "text"], capture_output=True, text=True, timeout=30)
            return out.stdout.strip() or "us-east-1"
    except Exception:
        return None


def versions() -> dict:
    out = {}
    for m in ["numpy", "duckdb", "polars", "pyarrow", "zarr", "zarrs", "xarray", "dask", "icechunk",
              "fsspec", "gcsfs", "s3fs", "numcodecs"]:
        try:
            out[m] = __import__(m).__version__
        except Exception:
            out[m] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--phases", default="")
    ap.add_argument("--print-id", action="store_true")
    ap.add_argument("--finish")
    a = ap.parse_args()
    meta = cloud_meta()
    if a.print_id:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        print(f"{meta['provider']}-{meta.get('instance_type') or 'unknown'}-{ts}")
        return
    if a.finish:
        d = json.load(open(a.finish))
        d["finished_utc"] = datetime.now(timezone.utc).isoformat()
        json.dump(d, open(a.finish, "w"), indent=1)
        return
    import psutil

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    commit = None
    for p in [os.path.join(repo, "COMMIT")]:
        if os.path.exists(p):
            commit = open(p).read().strip()
    if commit is None:
        r = subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        commit = r.stdout.strip() or None
    staging = os.environ.get("STAGING_DIR", "/tmp")
    du = psutil.disk_usage(staging if os.path.exists(staging) else "/")
    info = {
        "schema": "vecoli-storage-bench/cloud-run/v1",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "bucket_uri": a.bucket, "bucket_location": bucket_location(a.bucket),
        "phases": a.phases.split(), **meta,
        "vcpus": os.cpu_count(), "mem_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "staging_dir": staging, "staging_free_gb": round(du.free / 2**30, 1),
        "os": platform.platform(), "python": sys.version.split()[0], "repo_commit": commit,
        "versions": versions(),
        "env": {k: os.environ[k] for k in ("REPS", "READ_REPS", "DATASETS_URI", "RUN_ID") if k in os.environ},
    }
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
