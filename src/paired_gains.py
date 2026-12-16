"""Paired percentile intervals for relative reductions in Fig. 4.

Resample the fixed-table repetitions as blocks. Use the same row indices
for every method, workload and postprocessing rule in one configuration.
Inputs are the released per-repetition loss tables, checked independently
against the raw vectors by verify_results.py.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

DATASETS = ("Adult", "Car", "Zipf", "Adult512")
CASES = ("random70", "correlated70", "shifted20")
METHODS = ("Opt70", "Opt10", "Robust")
QUERIES = ("Education", "Income", "EducationPrefix", "HighIncomeEducationPrefix")
RESAMPLES = 2000


def collect(folder, dataset, case):
    arrays = defaultdict(list)
    files = [("replicates", "l2")]
    dashboard = dataset in ("Adult", "Adult512") and case == "correlated70"
    if dashboard:
        files.append(("workloads", "query_mse"))
    for name, field in files:
        with (folder / (name + ".csv")).open(newline="", encoding="utf-8") as stream:
            for r in csv.DictReader(stream):
                if r["dataset"] != dataset or r["case"] != case or r["part"] != "primary":
                    raise ValueError("Configuration mismatch in " + str(folder))
                post, method = r["postprocess"], r["method"]
                metric = r.get("workload", "histogram")
                if metric == "histogram":
                    if post != "Raw" or method not in ("Common", *METHODS):
                        continue
                elif (metric not in QUERIES or post not in ("Raw", "Simplex")
                      or method not in ("Common", "Opt70")):
                    continue
                if r["information"] != "same_caps_common_decoder":
                    raise ValueError("Information or privacy assumptions differ")
                arrays[metric, post, method].append(
                    (int(r["rep"]), int(r["seed"]), float(r[field])))
    return arrays, dashboard


def effects(results):
    for d, dataset in enumerate(DATASETS):
        n = 100 if dataset == "Adult512" else 250
        for c, case in enumerate(CASES):
            here = results / "study" / "primary" / dataset / case
            obs, dashboard = collect(here, dataset, case)
            seed = 2026121600 + len(CASES) * d + c
            idx = np.random.default_rng(seed).integers(n, size=(RESAMPLES, n))
            keys = sorted((i, k) for i, k, _ in obs["histogram", "Raw", "Common"])
            if [r for r, _ in keys] != list(range(n)) or len({k for _, k in keys}) != n:
                raise ValueError("Missing or duplicate repetitions")

            def losses(metric, post, method):
                entries = sorted(obs[metric, post, method])
                if [(i, k) for i, k, _ in entries] != keys:
                    raise ValueError(f"Unpaired seeds for {metric}, {post}, {method}")
                v = np.array([x for _, _, x in entries])
                if not np.all(np.isfinite(v)) or np.any(v < 0):
                    raise ValueError("Invalid squared loss")
                return v

            targets = [("histogram", "Raw", m) for m in METHODS]
            if dashboard:
                targets.extend((q, p, "Opt70") for q in QUERIES for p in ("Raw", "Simplex"))
            for metric, post, method in targets:
                common = losses(metric, post, "Common")
                policy = losses(metric, post, method)
                den = common[idx].mean(axis=1)
                if np.any(den <= 0):
                    raise ValueError("A bootstrap baseline is zero")
                draws = 100 * (1 - policy[idx].mean(axis=1) / den)
                lo, hi = np.quantile(draws, [.025, .975], method="linear")
                yield dict(dataset=dataset, case=case, metric=metric, postprocess=post,
                           method=method, baseline="Common", repetitions=n,
                           bootstrap_seed=seed, resamples=RESAMPLES,
                           common_mean=float(common.mean()), method_mean=float(policy.mean()),
                           gain_pct=float(100 * (1 - policy.mean()/common.mean())),
                           ci_low_pct=float(lo), ci_high_pct=float(hi))


def write(records, path):
    if len(records) != 52:
        raise ValueError("Expected 36 histogram and 16 workload contrasts")
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1]/"results")
    parser.add_argument("--out", type=Path, default=Path("paired_gains.csv"))
    args = parser.parse_args()
    write(list(effects(args.results)), args.out)

