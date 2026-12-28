"""Recompute documented statistics locally. No driver, checkpoint or network access."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / name).read_bytes())


def require(test, label):
    if not test:
        raise ValueError(label)


def rate(intervals, elapsed_ms):
    return 1000 * intervals / elapsed_ms


def check_sources():
    v2 = read("v2/identity.json")
    for filename, expected in v2["files"].items():
        require(sha256((ROOT / "v2" / filename).read_bytes()).hexdigest() == expected, filename)
    patch = (ROOT / "native/r28-to-r33-gap-map.patch").read_bytes()
    require(sha256(patch).hexdigest() == read("native/sources.json")["patch_sha256"], "native delta")
    print(f"Verified native patch and {len(v2['files'])} V2 source hashes")


def native():
    controls = []
    streams = 0
    arms = 0
    frozen = []
    sessions = read("evidence/native.json")
    for item in sessions:
        label = item["session"]
        for role in ("candidate", "same_session_control"):
            if role not in item:
                continue
            arm = item[role]
            rows = arm["results"]
            require(sorted(x["task"] for x in rows) == ["capacity", "drill", "handover"], label)
            for x in rows:
                require((x["prompt"], x["cached_tokens"], x["recomputed_tokens"]) ==
                        (262144, 261756, 388), label)
                require(x["retrieval_passed"] and x["completion_marker"] and
                        x["stop_type"] == "eos" and not x["truncated"], label)
                if "last_s" in x:
                    got = (x["tokens"] - 1) / (x["last_s"] - x["first_s"])
                    require(math.isclose(got, x["tok_s"], rel_tol=0, abs_tol=1e-8), label)
                    streams += 1
            value = median(x["tok_s"] for x in rows)
            require(abs(value - arm["median_tok_s"]) < 1e-9, label)
            arms += 1
            if item["round"] == 33 and role == "candidate" and arm["status"] == "frozen":
                frozen.append((arm["build"], round(value, 6), arm["checkpoint"]["hits"],
                               arm["checkpoint"]["required"]))
            if arm["status"] in ("frozen", "dispatched") or label == "r33-map-rowcast":
                print(f"R{item['round']} {label} {role} {arm['build']} {arm['status']} {value:.6f}")
            if role == "same_session_control" and arm["build"] == "r33-gap-map":
                controls.append(value)
        for short in item.get("short128", []):
            require(abs(median(short["tok_s"]) - short["median"]) < 1e-9, label)
    require(frozen == [("r33-gap-map", 99.502561, 144, 144)], "R33 historical selection")
    require((len(sessions), arms, streams) == (59, 115, 12), "record coverage")
    require(len(controls) == 11 and sum(v >= 100 for v in controls) == 1, "control coverage")
    print(f"{len(sessions)} sessions | {arms} three-task medians | {streams} endpoint rates")
    print(f"gap-map controls: {sum(v >= 100 for v in controls)}/{len(controls)} at least 100 | "
          f"min {min(controls):.6f} median {median(controls):.6f} max {max(controls):.6f}")


def other_runs():
    runs = read("evidence/other-runs.json")
    g = [r["greedy_window"] for r in runs["aw_path"]]
    rates = [rate(x["steps"], x["duration_ms"]) for x in g]
    for got, row in zip(rates, g):
        require(math.isclose(got, row["tok_s"]), "aw-path")
    print(f"V2 aw-path greedy window median {median(rates):.6f}")
    for run in runs["nf11"]:
        visible = rate(run["visible"] - 1, run["last_visible_ms"] - run["first_ms"])
        with_eos = rate(run["visible"], run["eos_ms"] - run["first_ms"])
        print(f"NF11 run {run['run']} visible {visible:.6f} including EOS {with_eos:.6f}")
    f = runs["four_card"]
    old, new = median(f["mn102"]), median(f["un20"])
    print(f"Four-card samples mn102 {old:.6f} un20 {new:.6f} delta {(new / old - 1) * 100:.3f}%")


def correctness():
    rec = read("evidence/correctness.json")
    rows = rec["g01r"]["rows"]
    for mode, count in sorted(Counter(x["mode"] for x in rows).items()):
        part = [x for x in rows if x["mode"] == mode]
        original = [x for x in part if "legacy_outside" in x]
        a = sum(x["legacy_outside"] == 0 for x in original)
        b = sum(x["math_outside"] == 0 for x in original)
        c = sum(x["math_outside"] == 0 for x in part)
        d = sum(x["greedy_match"] for x in part)
        print(f"G01-R {mode}: legacy {a}/{len(original)}, fixed {b}/{len(original)}, "
              f"extended {c}/{count}, greedy {d}/{count}")
    for length in sorted({x["length"] for x in rec["g01r"]["long"]}):
        groups = [x for x in rec["g01r"]["long"] if x["length"] == length]
        totals = {(sum(v == 0 for v in x["outside"]), len(x["outside"])) for x in groups}
        print(f"G01-R {length} distinct (passed, rows) across recorded comparisons {sorted(totals)}")
    s = rec["s_close"]
    yn = next(row for row in s["results"] if row["name"] == "YN_DEFT_A-Full")
    for mode in ("direct", "restored"):
        values = yn[mode]
        print(f"S06 {mode}: legacy {values[0]}/8, fixed {values[1]}/8, "
              f"extended {values[2]}/72, greedy {values[4]}/72")
    print("S-CLOSE max fixed rows", max(max(x["direct"][2], x["restored"][2]) for x in s["results"]),
          "of 72. Disjoint positions", [k for k, v in s["disjoint_by_position"].items() if v])
    print("Changed partition, first divergent vote", rec["split"]["shared_output"] + 1)


if __name__ == "__main__":
    check_sources()
    native()
    other_runs()
    correctness()
