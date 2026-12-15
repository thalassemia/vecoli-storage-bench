"""Summarize results/*.jsonl into markdown + CSV tables."""
import json
import os
import statistics as st
import sys
from collections import defaultdict

os.chdir(os.path.join(os.path.dirname(__file__), ".."))


def load(p):
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def write_summary():
    rows = load("results/write.jsonl")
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
        steps = st.mean(r["steps"] for r in rs)
        med = lambda k: st.median([r[k] for r in rs])  # noqa
        vals = [e, th, med("wall_s"), med("writer_s"), blocking.get(e, float("nan")), med("max_emit_ms"),
                med("bytes") / 1e6, med("files"), med("peak_rss_delta_mb")]
        out.append("| {} | {} | {:.2f} | {:.2f} | {:.2f} | {:.0f} | {:.0f} | {:.0f} | {:.0f} |".format(*vals))
        csv.append(",".join(str(v) for v in vals))
    open("results/write_summary.md", "w").write("\n".join(out) + "\n")
    open("results/write_summary.csv", "w").write("\n".join(csv) + "\n")
    print("\n".join(out))


def read_summary():
    rows = load("results/read.jsonl")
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
        open(f"results/read_{metric}.md", "w").write("\n".join(out) + "\n")
        print(metric)
        print("\n".join(out))
    # fingerprints
    fp = defaultdict(set)
    for (q, c), r in cell.items():
        if "fingerprint" in r:
            fp[q].add(round(r["fingerprint"][0], 0))
    bad = {q: v for q, v in fp.items() if len(v) > 1}
    print("fingerprint mismatches:", bad or "none")
    with open("results/read_long.csv", "w") as f:
        f.write("query,combo,first_s,median_s,best_s,peak_rss_mb,fingerprint\n")
        for (q, c), r in cell.items():
            if "first_s" in r:
                f.write(f"{q},{c},{r['first_s']},{r['median_s']},{r['best_s']},{r['peak_rss_delta_mb']},{r['fingerprint'][0]}\n")


if __name__ == "__main__":
    what = sys.argv[1:] or ["write", "read"]
    if "write" in what:
        write_summary()
    if "read" in what:
        read_summary()
