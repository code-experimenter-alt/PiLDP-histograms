"""Rebuild summary statistics from the 31 sets of fixed-table estimates.

Run with Python 3.11+ and NumPy. No optimizer, randomizer or network.
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import csv
from collections import Counter
import io
import json
import math
from pathlib import Path
import numpy as np

if not __debug__:
    raise SystemExit("Assertions required. Run without -O.")
R = Path(__file__).resolve().parent / "results"
S = R / "study"
totals = Counter()
errors = Counter()

def compare(key, saved, value, tolerance=3e-11):
    residual = float(np.max(np.abs(np.asarray(saved,dtype=float) - value)))
    assert math.isfinite(residual) and residual < tolerance, (key, residual, value)
    errors[key] = max(errors[key], residual)

def readrows(file):
    with file.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)

def transform(vals):
    # Sort each replicate and resolve the cut-off from the mass constraint.
    order = np.sort(vals, axis=-1)[..., ::-1]
    levels = (np.cumsum(order, axis=-1)-1)/np.arange(1, vals.shape[-1]+1)
    threshold = np.max(levels, axis=-1, keepdims=True)
    projection = np.maximum(0., vals-threshold)
    positive = np.maximum(vals, 0.)
    mass = positive.sum(axis=-1, keepdims=True)
    normalized = np.divide(positive, mass, where=mass>0,
                            out=np.full_like(vals, 1./vals.shape[-1]))
    for p in [projection, normalized]:
        compare("mass", p.sum(axis=-1), 1.)
    return {"Raw": vals, "Simplex": projection, "NormMul": normalized}

def check_case(file):
    folder = file.parent
    part, dataset, case = folder.relative_to(S).parts
    with np.load(file, allow_pickle=False) as data:
        raw = data["raw"]
        nmethod, reps, d = raw.shape
        methods = data["methods"].tolist()
        seeds = data["seeds"].tolist()
        pp = data["postprocessors"].tolist()
        assert len(set(seeds)) == reps and len(set(methods)) == nmethod
        assert set(pp) == {"Raw","Simplex","NormMul"} and len(pp)==3
        x = data["x"]
        tier = data["tier"]
        true = np.bincount(x, minlength=d) / len(x)
        cells = np.bincount(d*tier+x, minlength=2*d).reshape(2,d)/len(x)
        compare("target", data["target"], true)
        compare("joint", data["joint_counts"], cells)
        compare("share", data["rho"], cells.sum(axis=1))
        share = cells[1].sum()
        q = data["original_query"]
        workloads = {k[2:]:data[k] for k in data.files if k.startswith("W_")}
        compare("raw_mean", data["raw_mean"], raw.mean(axis=1))
        compare("variance", data["raw_variance_diag"], raw.var(axis=1, ddof=1))
        assert np.isfinite(raw).all()
    assert (nmethod,reps) == ((8, 100 if dataset=="Adult512" else 250)
                                if part=="primary" else (5,100))
    if nmethod == 5:
        assert "CapPi" in methods
    totals[part] += 1
    totals["raw"] += nmethod*reps
    M = {m:i for i,m in enumerate(methods)}
    losses = {}
    width = {"hist_l2":d, "original_query_sq":1}
    for p, prediction in transform(raw).items():
        err = prediction - true
        losses[p,"hist_l2"] = np.square(err).sum(axis=2)
        losses[p,"original_query_sq"] = np.square(err @ q)
        for w, A in workloads.items():
            metric = "workload/"+w
            losses[p,metric] = np.mean(np.square(err @ A.T), axis=2)
            width[metric] = len(A)
    def context(row):
        assert (row["part"],row["dataset"],row["case"])==(part,dataset,case)
        assert int(row["n"])==len(x) and int(row["d"])==d
        assert abs(float(row["high"])-share)<1e-12
        return M[row["method"]], row["postprocess"]
    for kind in ["replicates","workloads"]:
        seen = set()
        for row in readrows(folder/(kind+".csv")):
            mi,p = context(row)
            rep = int(row["rep"])
            assert 0 <= rep < reps and int(row["seed"]) == seeds[rep]
            key = (mi,p,rep,row.get("workload"))
            assert key not in seen
            seen.add(key)
            if kind == "replicates":
                compare("L2", row["l2"], losses[p,"hist_l2"][mi,rep])
                compare("query", row["query_sq"], losses[p,"original_query_sq"][mi,rep])
            else:
                metric = "workload/"+row["workload"]
                assert int(row["query_count"])==width[metric]
                compare("MSE", row["query_mse"], losses[p,metric][mi,rep])
        assert len(seen)==nmethod*reps*3*(len(workloads) if kind=="workloads" else 1)
        totals[kind] += len(seen)
    for kind in ["summary","workload_summary","paired"]:
        seen = set()
        for row in readrows(folder/(kind+".csv")):
            mi,p = context(row)
            metric = row["metric"]
            assert row["workload"] == metric.partition("/")[2]
            assert int(row["query_count"]) == width[metric] and int(row["reps"])==reps
            k = mi,p,metric
            assert k not in seen
            seen.add(k)
            values = losses[p,metric][mi]
            if kind=="paired":
                assert mi != M["Common"]
                values = values - losses[p,metric][M["Common"]]
            else:
                assert bool(row["workload"])==(kind=="workload_summary")
            mean = np.mean(values)
            # Quantile t_(reps-1)(0.975).
            half = {100:1.9842169515086827, 250:1.9695368676395824}[reps] * (
                np.std(values,ddof=1)/math.sqrt(reps))
            compare(kind, row["mean_difference" if kind=="paired" else "mean"], mean)
            compare("interval", row["ci95_half"], half)
            compare("interval", row["ci95_low"], mean-half)
            compare("interval", row["ci95_high"], mean+half)
            if row.get("rmse"):
                for key, v in [("rmse",mean),("rmse_ci95_low",mean-half),("rmse_ci95_high",mean+half)]:
                    compare("RMSE", row[key], math.sqrt(max(v,0)))
            if (part,dataset,case,kind,metric,row["method"]) == (
                "primary","Adult","correlated70","paired","hist_l2","Opt70"):
                percent = -100*mean / losses[p,metric][M["Common"]].mean()
                print(p, "relative reduction (%)", round(percent,4),
                      "paired reference minus Opt70, x1000", (np.array([-mean-half,-mean+half])*1000).round(6))
                assert round(percent,2)=={"Raw":19.31,"Simplex":16.60,"NormMul":17.25}[p]
                if p=="NormMul":
                    assert [round((-mean+k*half)*1000,3) for k in [-1,1]]==[0.814,1.465]
        expected = {"summary":2*nmethod,"workload_summary":len(workloads)*nmethod,
                    "paired":len(width)*(nmethod-1)}[kind]
        assert len(seen)==3*expected
        totals[kind] += len(seen)

def choices():
    methods = json.loads((S/"primary/Adult/correlated70/designs.json").read_text())["methods"]
    row, = [r for r in readrows(R/"regret/robust.csv")
            if int(r["d"])==32 and float(r["eta"])==0.75]
    path = R/"decision.csv"
    table = list(csv.DictReader(io.StringIO(path.read_text().split("\n\n")[0])))
    assert [r["method"] for r in table]==["Common","Opt-70","Opt-10","Robust"]
    for r in table:
        name = r["method"]
        policy = methods[name.replace("-","")]["policy"]
        lo,hi = policy["risk"]
        labels = [k for k,t in zip(policy["k"],policy["lam"], strict=True) if t>0]
        alphabet = sum(32//math.gcd(32,k) for k in labels)
        a,b,c = [(1-p)*lo+p*hi for p in (0.1,0.7,0.9)]
        saved = {"r1":lo,"r2":hi,"f_0.1":a,"f_0.7":b, "f_0.9":c,
                 "max_abs_f":max(a,c),
                 "regret_vs_saved_mix_aware":max(a-float(row["Va"]),c-float(row["Vb"])),
                 "strict_increase_percent":100*(lo/methods["Common"]["policy"]["risk"][0]-1),
                 "retained_labels":len(labels), "aligned_offset_alphabet":alphabet,
                 "uplink_bits":(alphabet-1).bit_length()}
        for f,v in saved.items():
            compare("Table2", r[f], v)
        print(name, "F(.7), max F, regret, strict increase (%), bits",
              [round(saved[k],2) for k in ("f_0.7","max_abs_f","regret_vs_saved_mix_aware",
                                           "strict_increase_percent","uplink_bits")])
    h = math.exp(0.5)
    L = max(32*k*(32-k)*(h-1)**2/(32+k*(h-1))**2 for k in range(1,32))
    lens = []
    for r in readrows(R/"grid1/grid.csv"):
        if (int(r["d"])==32 and [float(r[k]) for k in ("low","high","design_high")]==[.5,2,.7]
          and float(r["eta"]) in (.1,.5)):
            t = float(r["eta"])
            gain = float(r["common"])-float(r["objective"])
            approx = (31*.7*t)**2/L
            lens.append([t,round(100*gain/approx,1),round(100*gain/float(r["common"]),2)])
    assert sorted(lens)==[[.1,97.7,.48],[.5,80.8,9.92]]
    print("eta, gain as % of leading term, gain as % of Common",sorted(lens))

if __name__=="__main__":
    choices()
    for file in sorted(S.rglob("raw_estimates.npz")):
        check_case(file)
    assert [totals[k] for k in ("primary","secondary","sample","raw","replicates")] == [
             12,15,4,29900,89700]
    print("rows", dict(totals))
    print("maximum absolute differences", {k:float(v) for k,v in errors.items()})
