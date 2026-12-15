"""Path helpers that work for local paths and bucket URIs (gs://, gcs://, s3://).

S3-compatible endpoints (e.g. a local moto server for testing) are honoured
via ``AWS_ENDPOINT_URL``.
"""

from __future__ import annotations

import os
import posixpath

import fsspec

CLOUD_PREFIXES = ("gs://", "gcs://", "s3://")


def is_uri(path: str) -> bool:
    return isinstance(path, str) and path.startswith(CLOUD_PREFIXES)


def storage_options(path: str) -> dict:
    if path.startswith("s3://") and os.environ.get("AWS_ENDPOINT_URL"):
        return {"client_kwargs": {"endpoint_url": os.environ["AWS_ENDPOINT_URL"]}}
    return {}


def get_fs(path: str):
    """(filesystem, path-without-protocol) for a local path or URI."""
    if is_uri(path):
        return fsspec.url_to_fs(path, **storage_options(path))
    return fsspec.filesystem("file"), os.path.abspath(path)


def join(base: str, *parts: str) -> str:
    return posixpath.join(base, *parts) if is_uri(base) else os.path.join(base, *parts)


def protocol(path: str) -> str:
    return path.split("://", 1)[0] if is_uri(path) else "file"


def with_protocol(path: str, proto: str) -> str:
    """Re-attach a protocol to paths returned by fs.glob/find."""
    if proto == "file" or "://" in path:
        return path
    return f"{proto}://{path}"


def glob(pattern: str) -> list[str]:
    fs, pat = get_fs(pattern)
    proto = protocol(pattern)
    return sorted(with_protocol(p, proto) for p in fs.glob(pat))


def du(path: str) -> tuple[int, int]:
    """(bytes, number of files/objects) under path (a file counts as one)."""
    fs, p = get_fs(path)
    if not fs.exists(p):
        return 0, 0
    if fs.isfile(p):
        return fs.size(p), 1
    sizes = fs.find(p, detail=True)
    return sum(v.get("size", 0) or 0 for v in sizes.values()), len(sizes)


def rm(path: str) -> None:
    fs, p = get_fs(path)
    try:
        if fs.exists(p):
            fs.rm(p, recursive=True)
    except FileNotFoundError:
        pass


def exists(path: str) -> bool:
    fs, p = get_fs(path)
    return fs.exists(p)


def put(local: str, remote: str, recursive: bool = False) -> None:
    fs, p = get_fs(remote)
    fs.put(local, p, recursive=recursive)


def icechunk_storage(path: str):
    """Icechunk Storage for a local path, gs:// or s3:// URI (credentials from env/VM)."""
    import icechunk

    if not is_uri(path):
        return icechunk.local_filesystem_storage(path)
    proto, rest = path.split("://", 1)
    bucket, _, prefix = rest.partition("/")
    if proto in ("gs", "gcs"):
        return icechunk.gcs_storage(bucket=bucket, prefix=prefix, from_env=True)
    kw = {}
    if os.environ.get("AWS_ENDPOINT_URL"):
        kw = {"endpoint_url": os.environ["AWS_ENDPOINT_URL"], "allow_http": True, "force_path_style": True}
    return icechunk.s3_storage(bucket=bucket, prefix=prefix, from_env=True, **kw)
