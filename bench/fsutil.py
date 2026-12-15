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


def put_tree(local_dir: str, remote: str) -> int:
    """Upload every file under ``local_dir`` to ``remote`` (concurrently). Returns file count."""
    fs, p = get_fs(remote)
    lpaths, rpaths = [], []
    for root, _, files in os.walk(local_dir):
        for f in files:
            full = os.path.join(root, f)
            lpaths.append(full)
            rpaths.append(posixpath.join(p, os.path.relpath(full, local_dir).replace(os.sep, "/")))
    if lpaths:
        fs.put(lpaths, rpaths)
    return len(lpaths)


def remote_io() -> str:
    """Remote I/O backend for reads: "fsspec" (gcsfs/s3fs; default) or "obstore"
    (Rust object_store). Override with BENCH_REMOTE_IO. On real GCS
    (n4d-standard-16, US multi-region bucket) fsspec matched or beat obstore
    on 8 of 11 zip queries (sum of medians 9.1 vs 10.5 s); obstore only won
    on an S3 mock."""
    return os.environ.get("BENCH_REMOTE_IO", "fsspec")


_OBSTORES: dict = {}

PY_PIPELINE = "zarr.core.codec_pipeline.BatchedCodecPipeline"


def use_python_pipeline_for_remote() -> None:
    """Switch this process to zarr-python's codec pipeline before opening bucket
    arrays. zarrs engages on ObjectStore but sets up a client per array (~85 ms
    each on an S3 mock) and was 4.8x slower on a full ``bulk`` read than
    obstore + the Python pipeline; on FsspecStore it falls back anyway. zarr
    binds the pipeline when an array is opened, so this must run first."""
    import zarr

    if zarr.config.get("codec_pipeline.path") != PY_PIPELINE:
        zarr.config.set({"codec_pipeline.path": PY_PIPELINE})


def obstore_for(uri: str):
    """(obstore store at the bucket root, object key) for a gs:// or s3:// URI.
    One store per bucket per process so the HTTP connection pool is shared.
    Credentials/endpoints come from the environment or VM metadata."""
    from obstore.store import from_url

    proto, rest = uri.split("://", 1)
    bucket, _, key = rest.partition("/")
    root = f"{'gs' if proto in ('gs', 'gcs') else proto}://{bucket}"
    if root not in _OBSTORES:
        _OBSTORES[root] = from_url(root)
    return _OBSTORES[root], key


def zarr_store(path: str, read_only: bool = False):
    """A zarr store for a local directory or bucket prefix."""
    if is_uri(path):
        if read_only and remote_io() == "obstore":
            from obstore.store import from_url
            from zarr.storage import ObjectStore

            return ObjectStore(from_url(path.replace("gcs://", "gs://", 1)), read_only=True)
        from zarr.storage import FsspecStore

        return FsspecStore.from_url(path, storage_options=storage_options(path) or None, read_only=read_only)
    from zarr.storage import LocalStore

    return LocalStore(path, read_only=read_only)


def zip_reference_store(uri: str):
    """Read-only zarr store over a remote ``ZIP_STORED`` archive.

    Reads the central directory once (one or two ranged GETs at the end of the
    object) plus the ``.zipindex.json`` member written by the compactor (one
    GET) -- or, for other zips, every member's 30-byte local header,
    then serves each key as a byte range of the zip object through fsspec's
    ReferenceFileSystem, so chunk reads are concurrent ranged GETs instead of
    ``zipfile`` seeks serialised behind a lock.
    """
    import json
    import struct
    import zipfile

    from zarr.storage import FsspecStore

    fs, p = get_fs(uri)
    with fs.open(p, "rb", block_size=1 << 20, cache_type="readahead") as f:
        infos = [i for i in zipfile.ZipFile(f).infolist() if not i.is_dir()]
    by_name = {i.filename: i for i in infos}
    for info in infos:
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"{uri}: member {info.filename} is compressed; expected ZIP_STORED")
    refs: dict = {}
    ix = by_name.pop(".zipindex.json", None)
    if ix is not None:
        # written by bench.zarr_compact: one GET for every member's data offset
        raw = fs.cat_file(p, start=ix.header_offset, end=ix.header_offset + 30 + 4096 + ix.file_size)
        n_name, n_extra = struct.unpack("<HH", raw[26:30])
        o = 30 + n_name + n_extra
        for name, (off, size) in json.loads(raw[o:o + ix.file_size]).items():
            if name in by_name:
                refs[name] = [uri, off, size] if size else b""
    else:
        infos = list(by_name.values())
        starts = [i.header_offset for i in infos]
        heads = fs.cat_ranges([p] * len(infos), starts, [s + 30 for s in starts]) if infos else []
        for info, h in zip(infos, heads):
            n_name, n_extra = struct.unpack("<HH", h[26:30])
            off = info.header_offset + 30 + n_name + n_extra
            refs[info.filename] = [uri, off, info.file_size] if info.file_size else b""
    rfs = fsspec.filesystem("reference", fo=refs, remote_protocol=protocol(uri),
                            remote_options={**storage_options(uri), "asynchronous": True, "skip_instance_cache": True},
                            asynchronous=True, skip_instance_cache=True)
    return FsspecStore(rfs, path="", read_only=True)


def polars_storage_options(path: str) -> dict | None:
    if path.startswith("s3://") and os.environ.get("AWS_ENDPOINT_URL"):
        return {"aws_endpoint_url": os.environ["AWS_ENDPOINT_URL"], "aws_allow_http": "true",
                "aws_region": os.environ.get("AWS_DEFAULT_REGION", "us-east-1")}
    return None


def duckdb_conn(path: str, create):
    """DuckDB connection for data under ``path`` using ``create`` (vEcoli's
    ``create_duckdb_conn``); adds a path-style S3 secret for custom endpoints."""
    proto = protocol(path)
    if proto == "file":
        return create()
    if proto == "s3" and os.environ.get("AWS_ENDPOINT_URL"):
        from urllib.parse import urlparse

        conn = create()
        u = urlparse(os.environ["AWS_ENDPOINT_URL"])
        conn.execute("INSTALL httpfs; LOAD httpfs;")
        conn.execute(f"""CREATE OR REPLACE SECRET s3ep (TYPE s3, KEY_ID '{os.environ.get("AWS_ACCESS_KEY_ID", "x")}',
            SECRET '{os.environ.get("AWS_SECRET_ACCESS_KEY", "x")}', ENDPOINT '{u.netloc}', URL_STYLE 'path',
            USE_SSL {'true' if u.scheme == 'https' else 'false'}, REGION '{os.environ.get("AWS_DEFAULT_REGION", "us-east-1")}')""")
        return conn
    return create(object_store="s3" if proto == "s3" else "gcs")
