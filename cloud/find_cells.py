"""List cell stores under a (local or bucket) dataset root.

    python cloud/find_cells.py gs://b/p/runs/x/compact_src     -> one store path per line
    python cloud/find_cells.py gs://b/p/datasets --summary      -> JSON: objects and bytes per format
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench.fsutil import du, get_fs, join  # noqa: E402
from bench.zarr_reader import list_cells  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--summary", action="store_true")
a = ap.parse_args()
if a.summary:
    fs, path = get_fs(a.root)
    out = {}
    for d in sorted(fs.ls(path, detail=False)):
        name = d.rstrip("/").split("/")[-1]
        b, n = du(join(a.root, name))
        out[name] = {"bytes": b, "objects": n}
    print(json.dumps(out, indent=1))
else:
    for p, _ in list_cells(a.root, "bench"):
        print(p)
