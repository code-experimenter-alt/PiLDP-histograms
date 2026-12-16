"""Check 36 retained policies on six stored ray pools and 108 prior settings.

No new optimization. Lower bounds apply to the enumerated ray family.
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import numpy as np

if not __debug__:
    raise SystemExit("Do not use -O.")
R = Path(__file__).resolve().parent / "results"
M = R/"multitier"
with (R/"presentation/multitier_all.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))
with (R/"presentation/multitier_table.csv").open(newline="") as f:
    printed = list(csv.DictReader(f))
bycase = {}
for r in rows:
    bycase.setdefault(r["case"], []).append(r)
assert len(rows)==108 and len(bycase)==36 and len(printed)==6

pools = {}
for file in (M/"rays").rglob("rays.npz"):
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    with np.load(file, allow_pickle=False) as f:
        pools[digest] = f["C"]
assert len(pools)==6

def check(x, y, tol=1e-8):
    x,y = np.asarray(x,dtype=float),np.asarray(y,dtype=float)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    delta = float(np.max(np.abs(x-y)))
    assert delta < tol, (case,delta,tol)
    return delta

settings=set()
seen=set()
max_norm=max_cal=max_gap=max_loss=max_lb=max_mixed=0.
matched=[]
orbit_count=0
for case, group in sorted(bycase.items()):
    assert len(group)==3 and {r["evaluation_prior"] for r in group}=={"low","uniform","high"}
    path,={r["policy_file"] for r in group}
    policy_path=(M/path).resolve()
    assert policy_path.is_relative_to(M) and policy_path.parent.parent.name==case
    obj=json.loads(policy_path.read_text())
    cfg=obj["configuration"]
    pol=obj["policy"]
    d,m=cfg["d"],cfg["m"]
    eta=cfg["eta"]
    eps=np.asarray(cfg["eps"])
    pi=np.asarray(cfg["design_weights"])
    settings.add((d,m,eta,cfg["design_prior"]))
    k,v,w,prob,h,y=(np.asarray(pol[t]) for t in ("k","v","w","lam","amp","dual"))
    assert 0<len(k)<=2*m and np.all(k>0) and np.all(k<d) and np.all(prob>0)
    assert np.all(v>0) and np.all(w>0) and v.shape==w.shape==(len(k),m)
    loss=max(np.max(np.abs(np.log(v/w))-eps),
             np.max(np.ptp(np.log(v), axis=1))-eta,
             np.max(np.ptp(np.log(w), axis=1))-eta)
    max_loss=max(max_loss,loss)
    A=(k[:,None]*v+(d-k[:,None])*w)/d
    delta=(v-w)*np.sqrt(k*(d-k)/d)[:,None]
    max_norm=max(max_norm,check(prob@A,1.,2e-7))
    max_cal=max(max_cal,check((prob*h)@delta/(d-1),1.,2e-7))
    risks=(prob*h*h)@A-(d-1)/d
    check(risks,pol["risk"])
    check(risks,obj["recomputed_per_tier_risk"])
    # Evaluate every label size at the vertices in this recorded pool.
    t=np.arange(1,d)
    gain=np.expm1(min(eps))
    scale=math.sqrt(max(d*t*(d-t)*gain**2/(d+t*gain)**2))
    common=((d-1)/scale)**2-(d-1)/d
    pool=cfg["rays_sha256"]
    seen.add(pool)
    rays=pools[pool]
    u,b=rays[:,:,0],rays[:,:,1]
    assert len(rays)*(d-1)==pol["orbits"]
    orbit_count+=pol["orbits"]
    assert np.min(rays)>0
    assert np.max(np.abs(np.log(u/b))-eps)<1e-7
    assert np.max(np.ptp(np.log(rays),axis=1))<eta+1e-7
    worst=0.
    for size in t:
        moment=(size*u+(d-size)*b)/d
        norm=moment@pi
        linear=(moment@y[:m])/norm
        quad=(u-b)@y[m:] / (2*scale*norm)
        worst=max(worst,np.max(linear+(size*(d-size)/d)*quad**2))
    lb=(sum(y)-worst-1e-11)*((d-1)/scale)**2 - (d-1)/d
    max_lb=max(max_lb,check(lb,pol["lb"],1e-7))
    gap=(pi@risks-lb)/max(1.,pi@risks)
    check(gap,pol["gap"],1e-9)
    assert gap>=-1e-8
    max_gap=max(max_gap,abs(gap))
    for r in group:
        assert int(r["m"])==m and int(r["d"])==d and float(r["eta"])==eta
        assert int(r["labels"])==len(prob)
        check(json.loads(r["per_tier_risk"]),risks)
        check(r["within_pool_lower_bound"],lb,1e-7)
        check(r["within_pool_relative_gap"],gap,1e-9)
        check(r["common_risk"],common)
        weight=np.array(json.loads(r["evaluation_weights"]))
        check(weight.sum(),1.)
        value=weight@risks
        max_mixed=max(max_mixed,check(r["mixed_risk"],value))
        check(r["gain_pct"],100*(1-value/common))
        if r["evaluation_prior"]==cfg["design_prior"]:
            check(weight,pi)
            matched.append(r)
assert settings==set(itertools.product((4,32,128),(3,5),(.25,.5,.75),("uniform","high")))
assert len(matched)==36 and seen==set(pools)
assert max_loss<1e-7 and max_gap<2e-8
for row in printed:
    saved,=[r for r in matched if r["case"]==row["case"]]
    for key in ("gain_pct","labels","ray_total_seconds","cached_solve_seconds","solve_peak_rss_kib"):
        check(row[key],float(saved[key]))
    check(row["peak_rss_mib"], max(float(saved[k]) for k in ["ray_peak_rss_kib","solve_peak_rss_kib"])/1024)
    print(row["case"],"gain%, labels, ray s, design s, peak MiB",
          [round(float(row[k]),4) for k in ("gain_pct","labels","ray_total_seconds","cached_solve_seconds","peak_rss_mib")])
print("policies",len(matched),"evaluations",len(rows),"orbit checks",orbit_count)
print("largest residuals",dict(privacy=float(max_loss),normalization=max_norm,
      calibration=max_cal,dual_objective=max_lb,relative_gap=float(max_gap),risk=max_mixed))
