"""Edge cases for the ZarrEmitter inference layer, checked against the
ParquetEmitter reading back the same emits."""

import json
import os

import numpy as np
import pytest
import zarr

from bench.zarr_emitter import ZarrEmitter
from bench.zarr_reader import list_cells, open_cell, open_experiment, read_ragged


def run(emitter_cls, tmp_path, steps, threaded=True, batch_size=4, **cfg):
    e = emitter_cls({"out_dir": str(tmp_path), "batch_size": batch_size, "threaded": threaded, **cfg})
    e.emit({"table": "configuration", "data": {
        "experiment_id": "exp", "variant": 0, "lineage_seed": 0, "agent_id": "0",
        "output_metadata__vec": ["a", "b", "c"], "output_metadata__x": "fg", "foo": 1,
    }})
    for t, agent in enumerate(steps):
        e.emit({"table": "history", "data": {"time": float(t), "agents": {"0": agent}}})
    e.success = True
    e.finalize()
    path, _ = list_cells(str(tmp_path), "exp")[0]
    from bench.zarr_reader import open_store
    return zarr.open_group(open_store(path), mode="r"), path


@pytest.mark.parametrize("threaded", [True, False])
def test_basic_types_and_metadata(tmp_path, threaded):
    steps = [{"x": float(t), "n": t, "flag": t % 2 == 0, "s": f"m{t}",
              "vec": np.arange(3) + t, "mat": np.ones((2, 3)) * t,
              "nested": {"a": {"b": t * 2}}} for t in range(10)]
    g, path = run(ZarrEmitter, tmp_path, steps, threaded=threaded)
    assert g["x"].dtype == np.float64 and g["n"].dtype == np.int64 and g["flag"].dtype == np.bool_
    np.testing.assert_array_equal(g["vec"][:], np.arange(3)[None] + np.arange(10)[:, None])
    assert g["mat"].shape == (10, 2, 3)
    assert list(g["s"][:]) == [f"m{t}" for t in range(10)]
    assert g["nested__a__b"][-1] == 18
    assert g.attrs["success"] and g.attrs["n_steps"] == 10 and g.attrs["config"]["foo"] == 1
    ds = open_cell(path)
    assert list(ds["vec__dim1"].values) == ["a", "b", "c"]  # labels -> coordinate
    assert ds["x"].attrs["units"] == "fg"
    assert ds.sizes["time"] == 10


def test_ragged_from_empty_first_value(tmp_path):
    steps = [{"r": np.array([], dtype=np.int64) if t < 3 else np.arange(t)} for t in range(9)]
    g, _ = run(ZarrEmitter, tmp_path, steps)
    rows = read_ragged(g, "r")
    assert [len(r) for r in rows] == [0, 0, 0, 3, 4, 5, 6, 7, 8]
    np.testing.assert_array_equal(rows[5], np.arange(5))
    assert g["r.values"].dtype == np.int64


def test_ragged_empty_python_list_then_values(tmp_path):
    steps = [{"r": [] if t < 6 else [1.5] * t} for t in range(9)]  # dtype unknown for >1 batch
    g, _ = run(ZarrEmitter, tmp_path, steps)
    rows = read_ragged(g, "r")
    assert [len(r) for r in rows] == [0] * 6 + [6, 7, 8]
    assert g["r.values"].dtype == np.float64


def test_never_non_empty(tmp_path):
    g, _ = run(ZarrEmitter, tmp_path, [{"r": []} for _ in range(5)])
    assert [len(r) for r in read_ragged(g, "r")] == [0] * 5


def test_shape_change_after_flush_migrates_to_ragged(tmp_path):
    steps = [{"v": np.arange(2) if t < 6 else np.arange(t)} for t in range(9)]
    g, _ = run(ZarrEmitter, tmp_path, steps)
    assert "v" not in g and "v.values" in g
    rows = read_ragged(g, "v")
    assert [len(r) for r in rows] == [2] * 6 + [6, 7, 8]


def test_jagged_nested_falls_back_to_json(tmp_path):
    steps = [{"j": [[1, 2], [3]] if t % 2 else [[1], [2, 3, 4]]} for t in range(6)]
    g, _ = run(ZarrEmitter, tmp_path, steps)
    assert g["j"].attrs["encoding"] == "json"
    assert json.loads(str(g["j"][1])) == [[1, 2], [3]]


def test_none_and_late_fields(tmp_path):
    steps = []
    for t in range(10):
        a = {"x": None if t < 5 else 1.0, "y": 2.0}
        if t >= 7:
            a["late"] = np.arange(4) * t
        if t == 8:
            a["y"] = None
        steps.append(a)
    g, _ = run(ZarrEmitter, tmp_path, steps)
    x = g["x"][:]
    assert np.isnan(x[:5]).all() and (x[5:] == 1).all()
    assert np.isnan(g["y"][8])
    late = g["late"][:]
    assert late.shape == (10, 4) and (late[:7] == 0).all() and (late[9] == np.arange(4) * 9).all()


def test_int_to_float_promotion(tmp_path):
    steps = [{"q": 1 if t < 6 else 0.5} for t in range(9)]  # promotion after first flush
    g, _ = run(ZarrEmitter, tmp_path, steps)
    q = g["q"][:]
    assert q.dtype == np.float64 and q[0] == 1 and q[-1] == 0.5


def test_uint_override(tmp_path):
    steps = [{"listeners": {"monomer_counts": np.arange(5, dtype=np.int64)}} for _ in range(5)]
    g, _ = run(ZarrEmitter, tmp_path, steps)
    assert g["listeners__monomer_counts"].dtype == np.uint32


def test_wide_field_is_sharded(tmp_path):
    steps = [{"bulk": np.arange(5000, dtype=np.int64)} for _ in range(8)]
    g, _ = run(ZarrEmitter, tmp_path, steps, inner_chunk_bytes=4096)
    a = g["bulk"]
    assert a.shards is not None and a.chunks[1] < 5000
    np.testing.assert_array_equal(a[:, 4999], 4999)


def test_open_experiment(tmp_path):
    for agent in ("0", "00"):
        e = ZarrEmitter({"out_dir": str(tmp_path), "batch_size": 4})
        e.emit({"table": "configuration", "data": {"experiment_id": "exp", "agent_id": agent}})
        for t in range(5 * len(agent)):
            e.emit({"table": "history", "data": {"time": float(t), "agents": {"0": {"m": np.uint32(t)}}}})
        e.finalize()
    cells = list_cells(str(tmp_path), "exp")
    assert len(list_cells(str(tmp_path), "exp", generation=2)) == 1
    ds = open_experiment(cells, ["m"])
    assert ds.sizes["row"] == 15 and ds["m"].dtype == np.uint32
    assert int(ds["m"].where(ds["generation"] == 2, drop=True).max()) == 9


@pytest.mark.parametrize("store", ["dir", "zip", "icechunk"])
def test_final_store_compaction(tmp_path, store):
    from bench.zarr_reader import LazyCell

    steps = [{"x": float(t), "n": t, "flag": t % 2 == 0, "s": f"m{t}",
              "bulk": np.arange(5000, dtype=np.int64) + t, "mat": np.ones((2, 3)) * t,
              "r": np.arange(t % 4), "late": None if t < 5 else 2.5} for t in range(10)]
    # reference: uncompacted
    g_ref, _ = run(ZarrEmitter, tmp_path / "ref", steps)
    _, path = run(ZarrEmitter, tmp_path / "c", steps, final_store=store, inner_chunk_bytes=4096)
    assert path.endswith({"dir": ".zarr", "zip": ".zarr.zip", "icechunk": ".icechunk"}[store])
    assert not (tmp_path / "c" / "exp" / "_staging").exists() or not any((tmp_path / "c" / "exp" / "_staging").rglob("zarr.json"))
    cell = LazyCell(path)
    pm = cell.packed_map()
    assert {"x", "n", "flag", "late"} <= set(pm)  # scalars packed by dtype
    for name in ["time", "x", "n", "flag", "s", "bulk", "mat", "late", "r.values", "r.lengths"]:
        got = cell[name]
        got = got[:] if not isinstance(got, np.ndarray) else got
        np.testing.assert_array_equal(np.asarray(got), np.asarray(g_ref[name][:]))
    assert cell["bulk"][:, 4999].tolist() == [4999 + t for t in range(10)]
    if store == "zip":
        import os
        assert os.path.isfile(path)
    ds = open_cell(path)
    assert ds.sizes["time"] == 10 and f"__scalars__float64" in ds


S3 = os.environ.get("AWS_ENDPOINT_URL")


@pytest.mark.skipif(not S3, reason="set AWS_ENDPOINT_URL (e.g. a local moto server) to run bucket tests")
@pytest.mark.parametrize("store", [None, "dir", "zip", "icechunk"])
def test_bucket_output(tmp_path, store):
    """Emitter -> s3:// (direct, or local staging + compacted upload), read back via LazyCell."""
    import uuid

    from bench import fsutil
    from bench.zarr_reader import LazyCell

    fs, _ = fsutil.get_fs("s3://bench-tests/x")
    if not fs.exists("bench-tests"):
        fs.mkdir("bench-tests")
    uri = f"s3://bench-tests/{uuid.uuid4().hex}"
    steps = [{"x": float(t), "bulk": np.arange(5000, dtype=np.int64) + t, "r": np.arange(t % 4)} for t in range(10)]
    g_ref, _ = run(ZarrEmitter, tmp_path / "ref", steps)
    cfg = {"final_store": store} if store else {}
    e = ZarrEmitter({"out_uri": uri, "batch_size": 4, "inner_chunk_bytes": 4096, **cfg})
    e.emit({"table": "configuration", "data": {"experiment_id": "exp", "variant": 0, "lineage_seed": 0, "agent_id": "0"}})
    for t, agent in enumerate(steps):
        e.emit({"table": "history", "data": {"time": float(t), "agents": {"0": agent}}})
    e.success = True
    e.finalize()
    cells = list_cells(uri, "exp")
    assert len(cells) == 1 and cells[0][0].startswith("s3://")
    cell = LazyCell(cells[0][0])
    for name in ["time", "x", "bulk", "r.values", "r.lengths"]:
        got = cell[name]
        got = got[:] if not isinstance(got, np.ndarray) else got
        np.testing.assert_array_equal(np.asarray(got), np.asarray(g_ref[name][:]))
    if store == "zip":
        assert fsutil.du(cells[0][0])[1] == 1
    assert not fsutil.exists(fsutil.join(uri, "exp", "_staging"))
    fsutil.rm(uri)


@pytest.mark.parametrize("target", [256, 4096, 10 << 20])
def test_sized_layout_matches_default(tmp_path, target):
    """layout="sized": identical data to the default layout, including fields that
    migrate (int->float, dense->ragged, ragged->JSON) after shards were moved out."""
    steps = []
    for t in range(40):
        steps.append({
            "x": float(t), "n": t if t < 25 else t + 0.5,             # int -> float at t=25
            "v": np.arange(3) + t if t < 30 else np.arange(t % 5),     # dense -> ragged at t=30
            "r": np.arange(t % 4) if t < 33 else [[1, 2], [3]],        # ragged -> JSON at t=33
            "bulk": np.arange(3000, dtype=np.int64) * (t % 3),
            "late": None if t < 10 else np.ones(4) * t,
            "s": f"m{t}",
        })
    g_ref, _ = run(ZarrEmitter, tmp_path / "ref", steps)
    g, path = run(ZarrEmitter, tmp_path / "sized", steps, layout="sized", target_object_bytes=target,
                  inner_chunk_bytes=2048)
    names = sorted(g_ref.array_keys())
    assert sorted(g.array_keys()) == names
    for name in names:
        np.testing.assert_array_equal(np.asarray(g[name][:]), np.asarray(g_ref[name][:]), err_msg=name)
    if target < (1 << 20):
        return  # tiny targets only exist to force spills before the migrations
    # realistic target: no more data objects than the per-batch layout
    import pathlib
    count = lambda p: sum(1 for f in pathlib.Path(p).rglob("*") if f.is_file() and f.name != "zarr.json")  # noqa
    ref_path = list_cells(str(tmp_path / "ref"), "exp")[0][0]
    assert count(path) <= count(ref_path)
