"""Rebuild table inputs, bootstrap intervals and timing quantiles."""
import csv, json, re, zipfile, collections
from pathlib import Path
import numpy as np
base = Path(__file__).resolve().parent
root = base/"results"
study = root/"study"
plots = root/"presentation"

def rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def data():
    with zipfile.ZipFile(base/"data/adult.zip") as f:
        adult=[tuple(t.strip().rstrip(".") for t in line.split(","))
               for name in ("adult.data","adult.test")
               for line in f.read(name).decode("ascii").splitlines()
               if line.strip() and not line.startswith("|")]
    categories = sorted({r[6] for r in adult})
    x = np.array([2*(int(r[4])-1)+int(r[-1]==">50K") for r in adult])
    large = 16*x + np.array([categories.index(r[6]) for r in adult])
    with zipfile.ZipFile(base/"data/car.zip") as f:
        car = np.array([("unacc","acc","good","vgood").index(line.split(",")[-1])
               for line in f.read("car.data").decode().splitlines() if line.strip()])
    p = np.arange(1,129)**(-1.15)
    zipf=np.random.default_rng(202614).choice(128,30000,p=p/p.sum())
    return {"Adult":(0,x,x%2==1), "Car":(1,car,car>=2), "Zipf":(2,zipf,zipf>=32),
            "Adult512":(3,large,x%2==1)}

def inputs():
    tables=data()
    count=0
    for f in sorted(study.rglob("raw_estimates.npz")):
        part,name,setting=f.parent.relative_to(study).parts
        data_id,x,flag=tables[name]
        if part=="primary":
            rate,shift={"random70":(.7,0.),"correlated70":(.7,-1.2),"shifted20":(.2,-1.2)}[setting]
        elif part=="sample":
            selected=np.sort(np.random.default_rng(20261214).permutation(len(x))[:int(setting[1:])])
            x=x[selected];flag=flag[selected]
            rate,shift=.7,-1.2
        else:
            m=re.fullmatch("shift([012])_share([0-9]+)",setting)
            rate,shift=int(m.group(2))/100,-1.2*int(m.group(1))
        score = np.random.default_rng(4541+data_id).logistic(size=len(x)) + shift*flag
        tier = np.zeros(len(x),dtype=int)
        tier[np.argsort(score)[-round(rate*len(x)):]]=1
        with np.load(f,allow_pickle=False) as z:
            np.testing.assert_array_equal(x,z["x"])
            np.testing.assert_array_equal(tier,z["tier"])
        count+=1
    assert count==31
    print("Reconstructed values and privacy tiers for",count,"cells")

def sensitivity():
    stats=rows(plots/"sensitivity_summary.csv")
    assert len(stats)==15
    for r in stats:
        obs=rows(study/r["case"]/"replicates.csv")
        def select(name):
            z=sorted((int(t["rep"]),int(t["seed"]),float(t["l2"])) for t in obs
                     if t["method"]==name and t["postprocess"]=="Simplex")
            assert len(z)==100
            return [(t[0],t[1]) for t in z],np.array([t[2] for t in z])
        a,u=select("Opt70")
        b,v=select("Cap70")
        assert a==b
        rng=np.random.default_rng(int(r["bootstrap_seed"]))
        idx=rng.integers(len(u),size=(int(r["bootstrap_resamples"]),len(u)))
        effects=100*(1-u[idx].mean(axis=1)/v[idx].mean(axis=1))
        result=[100*(1-u.mean()/v.mean()),*np.quantile(effects,[.025,.975])]
        target=[float(r[n]) for n in ("reduction_percent","ci95_low","ci95_high")]
        np.testing.assert_allclose(result,target,rtol=1e-10,atol=1e-10)
    print("Reproduced 15 paired intervals from 2,000 resamples per cell")

def systems():
    timing=rows(root/"spectral/scaling/timing.csv")
    stats=rows(plots/"systems_summary.csv")
    assert len(stats)==30 and len(timing)==150
    for r in stats:
        seq=[a for a in timing if all(a[k]==r[k] for k in ("d","n","method"))]
        assert len(seq)==5
        fields={k:np.array([float(a[k]) for a in seq]) for k in
              ("design_s","cold_setup_s","encode_s","aggregate_s","bitpack_s","bitunpack_s")}
        fields["warm_s"]=fields["encode_s"]+fields["aggregate_s"]
        fields["cold_s"]=fields["warm_s"]+fields["cold_setup_s"]
        for key,data in fields.items():
            vals=[float(r[key+ending]) for ending in ("_q25","_median","_q75")]
            np.testing.assert_allclose(np.quantile(data,[.25,.5,.75]),vals,rtol=1e-10)
        assert int(r["wire_bytes"])==(int(r["n"])*int(r["bits"])+7)//8
    print("Verified 150 timing rows, 720 quantiles and 30 packed lengths")

if __name__=="__main__":
    if not __debug__:raise RuntimeError("Run without -O")
    inputs()
    sensitivity()
    systems()
