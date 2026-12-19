"""Audit the saved CSVs with the standard library, independent of the NumPy simulator."""
from collections import defaultdict
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def close(value, expected):
    if not math.isclose(float(value), expected, abs_tol=1e-9, rel_tol=1e-10):
        raise ValueError(f"Unexpected value {value}, expected {expected}")


def check(condition, description):
    if not condition:
        raise ValueError(description)


def audit(folder, weights, known_seeds):
    meta = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    for dirname, hashes in ((ROOT, meta["sha256"]), (weights, meta["weights_sha256"])):
        for name, expected in hashes.items():
            check(hashlib.sha256((dirname / name).read_bytes()).hexdigest() == expected,
                  f"File has changed: {dirname / name}")
    n = meta["episodes_per_seed"]
    methods = meta["methods"]
    seeds = meta["train_seeds"]
    scenes = meta["scenes"]
    check(len(seeds) == 10, "The t critical value assumes 10 paired blocks")
    by_case = {}
    grouped = defaultdict(list)
    identities = set()
    for row in read(folder / "episodes.csv"):
        method, scene = row["method"], row["scenario"]
        seed = int(row["train_seed"])
        test = int(row["test_seed"])
        e = int(row["episode"])
        key = (test, e)
        check(test == meta["test_base"] + scenes.index(scene) * 1000 + seeds.index(seed),
              "Mismatched test seed")
        check(method in methods and 0 <= e < n, "Unknown case")
        check((method, key) not in identities, "Repeated case")
        identities.add((method, key))
        inputs = tuple(row[f] for f in ("failed_gw", "fault_slot", "sla_packets",
                                         "affected_sla_packets", "fault_packets", "affected_packets"))
        check(by_case.setdefault(key, inputs) == inputs, f"Unpaired exogenous inputs {key}")
        grouped[scene, method, seed].append(row)
        close(row["loss_pct"], 100 * int(row["lost"]) / int(row["fault_packets"]))
        a, b = int(row["sla_delivered"]), int(row["sla_packets"])
        u, v = int(row["affected_sla_delivered"]), int(row["affected_sla_packets"])
        close(row["on_time_pct"], 100 * a / b)
        close(row["affected_pct"], 100 * u / v)
        close(row["others_pct"], 100 * (a - u) / (b - v))
        close(row["joint90_pct"], 100 * int(100*a >= 90*b and 100*u >= 90*v))
        t = int(row["confirm_slot"]) if row["confirm_slot"] else None
        check(t is None or 10 <= t <= 64, "Out-of-bounds confirmation")
        close(row["capped_slots"], t if t else 64)
        close(row["recovered_pct"], 100 * int(t is not None))
        close(row["by16_pct"], 100 * int(t is not None and t <= 16))
        check(float(row["capped_85"]) <= float(row["capped_slots"]) <= float(row["capped_95"]),
              "Thresholds are inconsistent")
        base = meta["policies"][method][0]
        cost = {"silent": 0, "silent_fit": 0, "local": 0, "split": 0, "full": 64}.get(base, 16)
        close(row["bytes_per_slot"], cost)
        close(row["control_packets"], cost * meta["slots"] / meta["bytes"])
        if cost:
            check(1 <= int(row["notice_slots"]) <= 4, "Invalid alarm latency")
        else:
            check(row["notice_slots"] == "", "Unexpected alarm on a silent link")
        if row["first_help_slots"]:
            # A helping bit piggybacks on the next regular report. If the current
            # frame's first slot was used, the next send may wait until the end of
            # the following frame (up to 7 more slots including link delay).
            latest = int(row["notice_slots"]) + 2 * meta["frame"] - 1
            check(int(row["notice_slots"]) < int(row["first_help_slots"])
                  <= int(row["both_help_slots"]) <= latest, "Noncausal helper acknowledgement")
    total = n * len(seeds) * len(scenes)
    check(len(by_case) == total and len(identities) == total * len(methods), "Incomplete experiment")
    batch = {k[0] for k in by_case}
    check(known_seeds.isdisjoint(batch), "Test seeds were reused across studies")
    known_seeds.update(batch)
    values = {}
    for row in read(folder / "seed_means.csv"):
        key = (row["scenario"], row["method"], int(row["train_seed"]))
        entries = grouped[key]
        check(len(entries) == n, f"Wrong number of trials for {key}")
        for metric in list(row)[3:]:
            v = mean(float(r[metric]) for r in entries)
            close(row[metric], v)
            values[key, metric] = v
    check(len(values) == len(grouped) * (len(row) - 3), "Missing seed means")
    metrics = list(row)[3:]
    for row in read(folder / "summary.csv"):
        scene, method = row["scenario"], row["method"]
        rows = [r for s in seeds for r in grouped[scene, method, s]]
        close(row["episodes"], len(rows))
        close(row["unrecovered"], sum(r["confirm_slot"] == "" for r in rows))
        for m in metrics:
            group = [values[(scene, method, s), m] for s in seeds]
            close(row[m], mean(group))
            close(row[m + "_sd"], stdev(group))
        for m in ("notice_slots", "first_help_slots", "both_help_slots"):
            if row[m]:
                close(row[m], mean(float(r[m]) for r in rows))
    for row in read(folder / "paired.csv"):
        scene, m = row["scenario"], row["metric"]
        a, b = row["method"], row["reference"]
        delta = [values[(scene, a, s), m] - values[(scene, b, s), m] for s in seeds]
        d = mean(delta)
        half = 2.2621571628540993 * stdev(delta) / math.sqrt(len(seeds))
        close(row["delta"], d)
        close(row["lo"], d - half)
        close(row["hi"], d + half)
    print(f"{folder.name:12} {total:5} distinct traces, {len(identities):5} evaluations verified")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--models", type=Path)
    args = ap.parse_args()
    model_dir = args.models or args.results / "main" / "models"
    paths = sorted(args.results.glob("*/config.json"))
    check(paths, f"No results in {args.results}")
    known = set()
    for config in paths:
        audit(config.parent, model_dir, known)
