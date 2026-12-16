"""Replay a chosen number of recorded repetitions in each published study cell."""
import sys, argparse, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from protocol import report, aggregate
from spectral import aggregate_fast, pack, unpack, bitpack, bitunpack
STUDY = ROOT / "results/study"

def high_tier(d, budget):
    """Single-tier optimum for the tier-revealing comparison."""
    ks = np.arange(1,d)
    h = np.exp(budget)
    score = d*ks*(d-ks)*(h-1)**2/(d+ks*(h-1))**2
    pos = score.argmax()
    k = int(ks[pos])
    v = d*h/(d+k*np.expm1(budget))
    return dict(k=np.array([k]),v=np.full((1,2),v),w=np.full((1,2),v/h),
                lam=np.array([1.]),amp=np.array([(d-1)/np.sqrt(score[pos])]))

def aspolicy(row):
    return {k:np.asarray(row[k]) for k in ("k","lam","v","w","amp")}

def sample(p,x,tier,d,rng,check):
    msg = report(p,x,tier,d,rng)
    result = aggregate(p,d,msg)
    if check:
        a, code = pack(p,d,msg)
        wire = bitpack(p,d,code)
        msg2 = unpack(p,d,(a,bitunpack(p,d,wire,len(x))))
        np.testing.assert_allclose(aggregate_fast(p,d,msg2),result,atol=1e-10,rtol=1e-10)
    return result

def replay(path,requested):
    specs = json.loads((path.parent/"designs.json").read_text())
    policy = {k:aspolicy(spec["policy"]) for k,spec in specs["methods"].items() if spec["policy"] is not None}
    with np.load(path,allow_pickle=False) as z:
        x, tier, rho = z["x"],z["tier"],z["rho"]
        raw, methods, seeds = z["raw"],z["methods"].tolist(),z["seeds"]
    d = raw.shape[-1]
    limit = len(seeds) if requested==0 else min(requested,len(seeds))
    high = high_tier(d,specs["eps"][1])
    worst = 0.
    for i,name in enumerate(methods):
        for j,seed in enumerate(seeds[:limit]):
            rng = np.random.default_rng(int(seed))
            if name == "Tier":
                y = np.zeros(d)
                for h,p in enumerate([policy["Common"],high]):
                    take = tier==h
                    if np.any(take):
                        y += rho[h]*sample(p,x[take],tier[take],d,rng,j==0)
            else:
                y = sample(policy[name],x,tier,d,rng,j==0)
            error = np.max(np.abs(y-raw[i,j]))
            if not error < 1e-10:
                raise ArithmeticError((path.parent.name, name, int(seed), error))
            worst = max(worst, float(error))
    print(path.parent.relative_to(STUDY),len(methods)*limit,"estimates, max difference",worst,flush=True)
    return len(methods)*limit,worst

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats",type=int,default=1,help="First repetitions per configuration and method, 0 for all")
    parser.add_argument("--case",help="Restrict to one cell, for example primary/Adult/correlated70")
    opts=parser.parse_args()
    if opts.repeats<0:parser.error("negative count")
    files=[f for f in sorted(STUDY.rglob("raw_estimates.npz"))
           if opts.case is None or str(f.parent.relative_to(STUDY))==opts.case]
    if not files or (not opts.case and len(files)!=31):raise ValueError("Check the case selection or the input files")
    runs=[replay(f,opts.repeats) for f in files]
    print(len(runs),"cells,",sum(t[0] for t in runs),"estimates, largest absolute error",max(t[1] for t in runs))
