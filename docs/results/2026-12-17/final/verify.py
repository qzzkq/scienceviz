"""Recalculate the ScienceViz Hydro3D results from the four saved JSON files."""
import csv
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(encoding="utf-8") as f:
        return json.load(f)


def check(ok, label):
    if not ok:
        raise ValueError(label)


def equal(x, y):
    check(math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-14), (x, y))


def verify_ab(report):
    runs = report["runs"]
    check(report["threads"] == 11 and report["grid"] == 256, "A/B setup")
    check(report["identical_fields_and_halos"], "A/B fields")
    check([r["variant"] for r in runs] == ["original", "parallel", "parallel", "original"], "A/B order")
    for run in runs:
        check(run["field_and_halo_sha256"] == runs[0]["field_and_halo_sha256"], "A/B hashes")
        check(len(run["field_and_halo_sha256"]) == 6 and 0 <= run["drift"] < 1e-6, "A/B drift")
        check(len(run["steps"]) == 3, "A/B samples")
    summary = report["summary"]
    for variant in ("original", "parallel"):
        steps = [s for run in runs if run["variant"] == variant for s in run["steps"]]
        for key in ("seconds", "primitive_s", "thermal_s"):
            equal(median(s[key] for s in steps), summary[variant][key])
        equal(median(s["primitive_s"] + s["thermal_s"] for s in steps), summary[variant]["two_loops_s"])
    ratio = summary["original"]["seconds"] / summary["parallel"]["seconds"]
    equal(ratio, summary["speedup"])
    print(f"A/B   {ratio:.6f}x    time saved {100*(1-1/ratio):.4f}%")


def verify_lan(report):
    check(report["ok"] and report["measured_steps"] == 7 and report["warmup"] == 1, "LAN setup")
    g = report["grids"]["256"]
    s, auto = g["summary"], g["auto_balance"]
    a, b = g["laptop"], g["pc"]
    check((a["threads"], b["threads"]) == (10, 11), "threads")
    for peer in ("laptop", "pc"):
        solo = g[peer]["solo_ms"]
        check(len(solo) == 7 and all(x > 0 and math.isfinite(x) for x in solo), peer)
        equal(median(solo), s["solo_" + peer + "_ms"])
    baseline = min(median(p["solo_ms"]) for p in (a, b))
    medians = {}
    for key, stat in s.items():
        if not isinstance(stat, dict):
            continue
        x, y = a[key], b[key]
        for host in (x, y):
            check(len(host["ms"]) == 7, key)
            check(all(math.isfinite(t) and t > 0 for t in host["ms"]), "timing")
            check(host["rounds"] == stat["rounds"] == 5, "rounds")
            check(host["bytes"] == stat["bytes_each_way"] == 22218240, "traffic")
        check(sum(stat["planes"]) == 256 and stat["ok"], "split")
        elapsed = median(map(max, x["ms"], y["ms"]))
        medians[key] = elapsed
        equal(elapsed, stat["median_pair_ms"])
        equal(baseline / elapsed, stat["speedup_vs_best_solo"])
        drift = abs((x["mass"] + y["mass"]) / a["mass0"] - 1)
        equal(drift, stat["mass_drift"])
        check(drift < 1e-6, "mass drift")
        for field in ("own_max_abs", "halo_max_abs"):
            check(x[field] == y[field] == stat[field] == 0, field)
    repeat = medians.pop("confirmation")
    best = min(medians, key=medians.get)
    check(best == auto["winner"] and auto["use"] == "pair", "choice")
    check(s[best]["planes"] == s["confirmation"]["planes"] == auto["planes"], "confirmation")
    conservative = max(medians[best], repeat)
    ratio = baseline / conservative
    equal(ratio, auto["conservative_speedup"])
    print(f"LAN   {ratio:.6f}x    time saved {100*(1-1/ratio):.4f}%   planes {auto['planes']}")


def verify_hosts(report, tag):
    laptop = read(f"lan-{tag}-laptop.json")
    pc_grid = report["grids"]["256"]
    lap_grid = laptop["grids"]["256"]
    # Different summation orders can round the mean to adjacent doubles.
    for case, values in pc_grid["summary"].items():
        if isinstance(values, dict):
            sample = lap_grid["summary"][case]
            expected = max(math.fsum(pc_grid[host][case]["ms"])
                           for host in ("laptop", "pc")) / report["measured_steps"]
            for row in (sample, values):
                check(abs(row["mean_series_ms"] - expected) < 1e-10, (case, "mean"))
            sample["mean_series_ms"] = values["mean_series_ms"]
    check(report == laptop, f"source, raw timings or results differ for {tag}")


def collect_lan_rows(tag, grid, rows):
    timings = {}
    for host in ("laptop", "pc"):
        planes = (256, 0) if host == "laptop" else (0, 256)
        timings[host] = [t / 1000 for t in grid[host]["solo_ms"]]
        for i, t in enumerate(timings[host], 1):
            values = (t, None) if host == "laptop" else (None, t)
            rows[("lan", tag, host, 1, i)] = (*planes, t, *values, None, None)
    for case, result in grid["summary"].items():
        if not isinstance(result, dict):
            continue
        timings[case] = []
        pairs = zip(grid["laptop"][case]["ms"], grid["pc"][case]["ms"])
        for i, (left, right) in enumerate(pairs, 1):
            seconds = max(left, right) / 1000
            timings[case].append(seconds)
            rows[("lan", tag, case, 1, i)] = (
                *result["planes"], seconds, left / 1000, right / 1000, None, None)
    return timings


def verify_csv(expected):
    columns = ("z_laptop", "z_pc", "step_s", "laptop_s", "pc_s", "primitive_s", "thermal_s")
    check(len(expected) == 108, "unexpected series length")
    with (ROOT / "timings.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = row["test"], row["series"], row["case"], int(row["run"]), int(row["step"])
            check(key in expected, ("duplicate or unknown sample", key))
            for field, value in zip(columns, expected.pop(key)):
                if value is None:
                    check(row[field] == "", (key, field))
                else:
                    equal(float(row[field]), value)
    check(not expected, ("missing rows", list(expected)))


def verify_slide(timings, winner):
    with (ROOT / "slide-09.csv").open(encoding="utf-8-sig", newline="") as f:
        table = list(csv.reader(f, delimiter=";"))[1:]
    check(len(table) == 7, "slide 9 row count")
    for i, row in enumerate(table):
        check(len(row) == 4 and int(row[0]) == i + 1, "slide 9 step")
        for value, name in zip(row[1:], ("laptop", winner, "confirmation")):
            equal(float(value.replace(",", ".")), timings[name][i])
    check(max(timings[winner] + timings["confirmation"]) < min(timings["laptop"]),
          "paired and laptop timings overlap")


def main():
    first = read("lan-first.json")
    rows = {}
    for tag in ("first", "repeat"):
        print(tag)
        lan = read(f"lan-{tag}.json")
        ab = read(f"ab-{tag}.json")
        check(first["source_sha256"] == lan["source_sha256"], "source hash")
        check(first["fields_sha256"] == lan["fields_sha256"] == ab["initial_sha256"], "inputs")
        check(len(lan["fields_sha256"]) == 6, "six fields")
        check((lan["scale_factor"], lan["dt"], lan["seed"], lan["temperature_K"],
               lan["length_mpc_h"]) == (0.02, 5e-5, 42, 100, 256), "LAN settings")
        check((ab["a"], ab["dt"], ab["steps"], ab["warmup"]) == (0.02, 5e-5, 3, 1), "A/B settings")
        verify_hosts(lan, tag)
        verify_lan(lan)
        verify_ab(ab)
        grid = lan["grids"]["256"]
        timings = collect_lan_rows(tag, grid, rows)
        if tag == "repeat":
            check(grid["auto_balance"]["planes"] == [132, 124], "slide 9 split")
            verify_slide(timings, grid["auto_balance"]["winner"])
        for run_number, run in enumerate(ab["runs"], 1):
            for i, step in enumerate(run["steps"], 1):
                seconds = step["seconds"]
                rows[("ab", tag, run["variant"], run_number, i)] = (
                    0, 256, seconds, None, seconds, step["primitive_s"], step["thermal_s"])
    verify_csv(rows)
    print("PASS: both hosts, two LAN sessions, two A/B sessions, 108 timings and 21 plot points")


if __name__ == "__main__":
    main()
