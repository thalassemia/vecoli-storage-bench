"""Summarize results/*.jsonl into markdown + CSV tables.

    python scripts/summarize.py [write] [read]     # local results/ (writes .md/.csv there)
    python scripts/summarize.py --dir results/cloud/<run_id>   # cloud run -> markdown on stdout
"""
import json
import os
import statistics as st
import sys
from collections import defaultdict

os.chdir(os.path.join(os.path.dirname(__file__), ".."))
R = "results"  # results directory (overridden by --dir)


def load(p):
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def write_summary(name="write"):
    rows = load(f"{R}/{name}.jsonl")
    if not rows:
        return
    g = defaultdict(list)
    for r in rows:
        g[(r["emitter"], r["threaded"])].append(r)
    out = ["| emitter | threaded | wall s/cell | writer s/cell | main-thread ms/step | max stall ms | MB/cell | files/cell | peak RSS +MB |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    csv = ["emitter,threaded,wall_s,writer_s,main_ms_per_step,max_emit_ms,mb,files,peak_rss_mb"]
    # main-thread cost per step = (blocking wall - writer time) / steps
    blocking = {}
    for (e, th), rs in g.items():
        if not th:
            blocking[e] = st.median([(r["wall_s"] - r["writer_s"]) / r["steps"] * 1e3 for r in rs])
    for (e, th), rs in sorted(g.items(), key=lambda x: (st.median([r["wall_s"] for r in x[1]]))):
        med = lambda k: st.median([r.get(k) or 0 for r in rs])  # noqa
        # no unthreaded run (cloud): fall back to measured main-thread emit time
        main_ms = blocking.get(e, med("emit_s") / max(1, med("steps")) * 1e3 if rs[0].get("emit_s") else float("nan"))
        vals = [e, th, med("wall_s"), med("writer_s"), main_ms, med("max_emit_ms"),
                med("bytes") / 1e6, med("files"), med("peak_rss_delta_mb")]
        out.append("| {} | {} | {:.2f} | {:.2f} | {:.2f} | {:.0f} | {:.0f} | {:.0f} | {:.0f} |".format(*vals))
        csv.append(",".join(str(v) for v in vals))
    open(f"{R}/{name}_summary.md", "w").write("\n".join(out) + "\n")
    open(f"{R}/{name}_summary.csv", "w").write("\n".join(csv) + "\n")
    print("\n".join(out))


def read_summary(name="read"):
    rows = load(f"{R}/{name}.jsonl")
    if not rows:
        return
    combos, queries = [], []
    cell = {}
    for r in rows:
        c = f"{r['engine']}/{r['fmt']}" + (f"/{r['pipeline']}" if r.get("pipeline") and r["pipeline"] != "zarrs" else "")
        if c not in combos:
            combos.append(c)
        if r["query"] not in queries:
            queries.append(r["query"])
        cell[(r["query"], c)] = r
    for metric in ("first_s", "median_s"):
        out = ["| query | " + " | ".join(combos) + " |", "| --- |" + " --- |" * len(combos)]
        for q in queries:
            vals = []
            for c in combos:
                r = cell.get((q, c))
                if r is None:
                    vals.append("")
                elif "timeout_s" in r:
                    vals.append(f">{r['timeout_s']}")
                else:
                    vals.append(f"{r[metric]:.2f}")
            out.append(f"| {q} | " + " | ".join(vals) + " |")
        open(f"{R}/{name}_{metric}.md", "w").write("\n".join(out) + "\n")
        print(f"\n{name}: {metric} (seconds)\n")
        print("\n".join(out))
    # fingerprints
    fp = defaultdict(set)
    for (q, c), r in cell.items():
        if "fingerprint" in r and q != "list_columns":  # lists columns/arrays/vars: differs by design
            fp[q].add(round(r["fingerprint"][0], 0))
    bad = {q: v for q, v in fp.items() if len(v) > 1}
    print("fingerprint mismatches:", bad or "none")
    with open(f"{R}/{name}_long.csv", "w") as f:
        f.write("query,combo,first_s,median_s,best_s,peak_rss_mb,fingerprint\n")
        for (q, c), r in cell.items():
            if "first_s" in r:
                f.write(f"{q},{c},{r['first_s']},{r['median_s']},{r['best_s']},{r['peak_rss_delta_mb']},{r['fingerprint'][0]}\n")


def compact_summary():
    rows = load(f"{R}/compact.jsonl")
    if not rows:
        return
    g = defaultdict(list)
    for r in rows:
        g[(r["store"], r["workers"], r.get("pipeline"))].append(r)
    print("\n| store | workers | pipeline | n | wall s | CPU s | peak RSS +MB | in MB | in files | out MB | out files |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for (store, w, pipe), rs in sorted(g.items(), key=lambda x: (x[0][0], x[0][1], str(x[0][2]))):
        med = lambda k: st.median([r[k] for r in rs])  # noqa
        print(f"| {store} | {w} | {pipe} | {len(rs)} | {med('wall_s'):.2f} | {med('cpu_s'):.2f} | "
              f"{med('peak_rss_delta_mb'):.0f} | {med('in_bytes') / 1e6:.0f} | {med('in_files'):.0f} | "
              f"{med('out_bytes') / 1e6:.0f} | {med('out_files'):.0f} |")


def probe_summary():
    rows = load(f"{R}/probe.jsonl")
    if not rows:
        return
    print("\n| test | result |\n| --- | --- |")
    for r in rows:
        name = r.get("test", "?")
        rest = ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                         for k, v in r.items() if k != "test")
        print(f"| {name} | {rest} |")


def cloud_summary():
    run = {}
    if os.path.exists(f"{R}/run.json"):
        run = json.load(open(f"{R}/run.json"))
    print(f"# Cloud benchmark run {run.get('run_id', os.path.basename(R))}\n")
    for k in ("provider", "instance_type", "zone", "region", "vcpus", "mem_gb", "bucket_uri", "bucket_location",
              "staging_dir", "repo_commit", "started_utc", "finished_utc"):
        if k in run:
            print(f"- {k}: {run[k]}")
    if os.path.exists(f"{R}/datasets.json"):
        print("\n## Datasets\n\n```\n" + open(f"{R}/datasets.json").read().strip() + "\n```")
    sections = [("Bucket probe", probe_summary), ("Write (one cell to the bucket)", write_summary),
                ("Compaction (bucket -> bucket)", compact_summary), ("Read", read_summary),
                ("Read via obstore (fsspec is the default above)", lambda: read_summary("read_obstore")),
                ("Read via fsspec (older runs: obstore was the default above)", lambda: read_summary("read_fsspec")),
                ("Read, scaled to 128 cells", lambda: read_summary("read_scaled"))]
    files = {"Bucket probe": "probe", "Write (one cell to the bucket)": "write",
             "Compaction (bucket -> bucket)": "compact", "Read": "read",
             "Read via obstore (fsspec is the default above)": "read_obstore",
             "Read via fsspec (older runs: obstore was the default above)": "read_fsspec",
             "Read, scaled to 128 cells": "read_scaled"}
    for title, fn in sections:
        if not os.path.exists(f"{R}/{files[title]}.jsonl"):
            continue  # phase not run
        print(f"\n## {title}\n")
        try:
            fn()
        except Exception as e:  # keep going: a partial run still gets a summary
            print(f"(summary failed: {e!r})")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--dir" in args:
        i = args.index("--dir")
        R = os.path.abspath(args[i + 1]) if not os.path.isabs(args[i + 1]) else args[i + 1]
        cloud_summary()
        sys.exit(0)
    what = args or ["write", "read"]
    if "write" in what:
        write_summary()
    if "read" in what:
        read_summary()
