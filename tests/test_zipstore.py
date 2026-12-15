"""IndexedZipStore: compactor zip layout, local pread reads, remote obstore reads."""

import os
import zipfile

import numpy as np
import pytest
import zarr
from zarr.storage import ZipStore

from bench.zarr_compact import compact_cell
from bench.zipstore import IndexedZipStore, read_zip_index

S3 = os.environ.get("AWS_ENDPOINT_URL")


@pytest.fixture
def cell_zip(tmp_path):
    src = str(tmp_path / "c.zarr")
    g = zarr.open_group(src, mode="w", zarr_format=3)
    t = np.arange(100.0)
    g.create_array("time", data=t, chunks=(40,), dimension_names=["time"])
    g.create_array("mass", data=t * 2, chunks=(40,), dimension_names=["time"])
    wide = np.arange(100 * 3000, dtype=np.int64).reshape(100, 3000)
    g.create_array("bulk", data=wide, chunks=(40, 3000), dimension_names=["time", "bulk__field"])
    g.attrs["n_steps"] = 100
    zarr.consolidate_metadata(src)
    dst = str(tmp_path / "c.zarr.zip")
    compact_cell(src, dst, store="zip", batch_size=40, inner_chunk_bytes=64 << 10)
    return dst, wide


def _check(store, wide):
    a = zarr.open_array(store, path="bulk", mode="r")
    np.testing.assert_array_equal(a[:], wide)
    np.testing.assert_array_equal(a[5:60, 100:200], wide[5:60, 100:200])
    g = zarr.open_group(store, mode="r")
    assert "bulk" in set(g.array_keys())
    pm = g.attrs["packed_scalars"]
    assert "mass" in pm


def test_layout(cell_zip):
    path, _ = cell_zip
    zf = zipfile.ZipFile(path)
    assert zf.testzip() is None
    assert zf.comment.startswith(b"zipindex:")
    names = [i.filename for i in zf.infolist()]
    # data first, then all zarr.json, then the index
    is_meta = [n.endswith("zarr.json") for n in names[:-1]]
    assert is_meta == sorted(is_meta) and names[-1] == ".zipindex.json"
    ix = read_zip_index(path)
    assert set(ix) == set(names[:-1])


def test_local_matches_zipstore(cell_zip):
    path, wide = cell_zip
    _check(IndexedZipStore(path), wide)
    a = zarr.open_array(IndexedZipStore(path), path="bulk", mode="r")[:]
    b = zarr.open_array(ZipStore(path, mode="r"), path="bulk", mode="r")[:]
    np.testing.assert_array_equal(a, b)


def test_plain_zip_without_index(tmp_path, cell_zip):
    """Zips not written by the compactor fall back to reading local headers."""
    path, wide = cell_zip
    plain = str(tmp_path / "plain.zarr.zip")
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(plain, "w", compression=zipfile.ZIP_STORED) as zout:
        for i in zin.infolist():
            if i.filename != ".zipindex.json":
                zout.writestr(i.filename, zin.read(i))
    _check(IndexedZipStore(plain), wide)


@pytest.mark.skipif(not S3, reason="set AWS_ENDPOINT_URL (e.g. a local moto server) to run bucket tests")
def test_remote_obstore(cell_zip):
    import uuid

    from bench import fsutil

    path, wide = cell_zip
    fs, _ = fsutil.get_fs("s3://bench-tests/x")
    if not fs.exists("bench-tests"):
        fs.mkdir("bench-tests")
    uri = f"s3://bench-tests/{uuid.uuid4().hex}/c.zarr.zip"
    fsutil.put(path, uri)
    try:
        store = IndexedZipStore(uri)
        _check(store, wide)
        assert store._tail_t0 <= store._index["bulk/zarr.json"][0]  # metadata served from the tail fetch
    finally:
        fsutil.rm(uri.rsplit("/", 1)[0])
