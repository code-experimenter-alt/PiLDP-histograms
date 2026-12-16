"""Check the plot inputs directly against policies and raw frequency vectors.

Run with Python and NumPy, without -O. No plotting or solver is needed.
If figures/paired_gains.csv exists, check that file instead of generating a
temporary copy in memory. All losses are conditional on a fixed input table.
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np

if not __debug__:
    raise SystemExit("Enable assertions to run the checks.")

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT/"results"


def pred(raw, post):
    if post == "Raw":
        return raw
    assert post == "Simplex"
    # Find the active prefix of coordinates for each trial separately.
    output = np.empty_like(raw)
    for i, v in enumerate(raw):
        u = np.sort(v)[::-1]
        starts = (np.cumsum(u)-1)/np.arange(1, len(u)+1)
        last = np.flatnonzero(u > starts)[-1]
        output[i] = np.maximum(0, v-starts[last])
    np.testing.assert_allclose(output.sum(axis=1), 1)
    return output


def paired():
    saved = ROOT/"figures/paired_gains.csv"
    if saved.exists():
        with saved.open(encoding="utf-8", newline="") as f:
            records = list(csv.DictReader(f))
    else:
        sys.path.insert(0, str(ROOT/"src"))
        from paired_gains import effects
        records = list(effects(RESULTS))
    assert len(records) == 52
    targets = ("common_mean", "method_mean", "gain_pct", "ci_low_pct", "ci_high_pct")
    seen, max_diff = set(), 0.
    for dataset in ("Adult", "Car", "Zipf", "Adult512"):
        for case in ("random70", "correlated70", "shifted20"):
            folder = RESULTS/"study/primary"/dataset/case
            with np.load(folder/"raw_estimates.npz", allow_pickle=False) as f:
                raw = f["raw"]
                methods = list(f["methods"])
                _, n, d = raw.shape
                truth = np.bincount(f["x"], minlength=d) / len(f["x"])
                draws = None
                for row in records:
                    if row["dataset"] != dataset or row["case"] != case:
                        continue
                    metric, post, policy = (row[k] for k in ("metric", "postprocess", "method"))
                    tag = (dataset, case, metric, post, policy)
                    assert tag not in seen
                    seen.add(tag)
                    assert int(row["repetitions"]) == n and int(row["resamples"]) == 2000
                    assert row["baseline"] == "Common"
                    if metric == "histogram":
                        assert post == "Raw" and policy in ("Opt70", "Opt10", "Robust")
                    else:
                        assert dataset.startswith("Adult") and case == "correlated70"
                        assert metric in ("Education", "Income", "EducationPrefix",
                                          "HighIncomeEducationPrefix")
                        assert policy == "Opt70" and post in ("Raw", "Simplex")
                    if draws is None:
                        seed = int(row["bootstrap_seed"])
                        rng = np.random.Generator(np.random.PCG64(seed))
                        # Reconstruct each resample as trial multiplicities.
                        draws = np.stack([np.bincount(rng.integers(n, size=n), minlength=n)
                                          for _ in range(2000)]).astype(float)
                    assert int(row["bootstrap_seed"]) == seed
                    values = []
                    for method in ("Common", policy):
                        err = pred(raw[methods.index(method)], post) - truth
                        if metric == "histogram":
                            values.append(np.sum(err**2, axis=1))
                        else:
                            delta = f["W_"+metric] @ err.T
                            values.append(np.mean(delta**2, axis=0))
                    sums = draws @ np.stack(values, axis=1)
                    resampled = 100*(sums[:, 0]-sums[:, 1])/sums[:, 0]
                    a, b = np.mean(values, axis=1)
                    check = np.array([a, b, 100*(a-b)/a, *np.percentile(resampled, [2.5, 97.5])])
                    stored = np.array([float(row[k]) for k in targets])
                    np.testing.assert_allclose(check, stored, rtol=1e-10, atol=1e-10)
                    max_diff = max(max_diff, float(np.max(np.abs(check-stored))))
    assert len(seen) == 52
    print("Checked 36 histogram and 16 query contrasts; maximum discrepancy", max_diff)


def bias():
    shares = []
    for n in (1024, 4096, 16384, 48842):
        folder = RESULTS/f"study/sample/Adult/n{n}"
        with np.load(folder/"raw_estimates.npz", allow_pickle=False) as arr:
            tier, x, d = arr["tier"], arr["x"], arr["raw"].shape[-1]
        assert d == 32 and len(x) == n
        pol = json.loads((folder/"designs.json").read_text())["methods"]["Cap70"]["policy"]
        assert pol["lam"] == [1.]
        k, amplitude = pol["k"][0], pol["amp"][0]
        contrast = np.subtract(pol["v"][0], pol["w"][0])
        gain = amplitude*contrast*np.sqrt(k*(d-k)/d)/(d-1)
        mean = np.bincount(x, weights=gain[tier]-1, minlength=d)/n
        bias2 = np.sum((mean-mean.mean())**2)
        variance = np.mean(amplitude**2 - (1-1/d)*gain[tier]**2)/n
        p = json.loads((folder/"predictions.json").read_text())["methods"]["Cap70"]
        np.testing.assert_allclose([bias2, variance, bias2+variance],
                                   [p["squared_bias"], p["variance_of_mean"],
                                    p["predicted_raw_l2"]], rtol=1e-10, atol=1e-11)
        shares.append(round(float(100*bias2/(bias2+variance)), 1))
    assert shares == [1.4, 5.1, 16.6, 32.6]
    print("Cap-70 squared bias shares (%)", shares)


if __name__ == "__main__":
    paired()
    bias()

