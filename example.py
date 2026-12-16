"""Check a 32-cell design, the example report and the decision thresholds."""
from pathlib import Path
import json, math, sys
import numpy as np
root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "src"))
import protocol, spectral

case = root / "results/study/primary/Adult/correlated70"
methods = json.loads((case/"designs.json").read_text())["methods"]
d = 32
common = methods["Common"]["policy"]["risk"][0]
def policy(name):
    return {k: np.asarray(v) for k,v in methods[name]["policy"].items()}

p = policy("Opt70")
k, v, w, mass, amp = (p[key] for key in ("k","v","w","lam","amp"))
a = (k[:,None]*v + (d-k[:,None])*w)/d
s = np.sqrt(k*(d-k)/d)
assert np.allclose(mass @ a, 1)
assert np.allclose((mass*amp) @ ((v-w)*s[:,None]), d-1)
assert np.all(np.abs(np.log(v/w)) <= np.array([.5,2])+1e-10)
for h in (v,w):
    assert np.max(np.ptp(np.log(h),axis=1)) <= .75+1e-10
risks = (mass*amp**2) @ a - (d-1)/d
assert np.allclose(risks, p["risk"])
print("Label, size, mixture weight, strict mass, high mass, amplitude, aligned symbols")
for i in range(len(k)):
    print(i+1, k[i], mass[i], *(mass[i]*a[i]), amp[i], d//math.gcd(k[i],d))
t = 1  # label 2 in the paper
print("Selected label and offset under each tier", mass[t]*v[t]/d)
print("Two decoder entries", 1/d+amp[t]*(np.array([1.0,0.0])-k[t]/d)/s[t])
# A=1, input x=5, label=2, internal offset j=2. The wire uses an aligned bin.
example = (np.array([0]), np.array([t]), np.array([2]))
A0, codes = spectral.pack(p,d,example)
a0, mode, j = spectral.unpack(p,d,(A0,codes))
assert j[0] == 0 and mode[0] == t
vec = protocol.slow(p,d,example)
assert np.allclose(vec,spectral.aggregate_fast(p,d,(a0,mode,j)))
print("Break-even share", (risks[0]-common)/(risks[0]-risks[1]))
print("At 70% share", np.dot([.3,.7],risks), "per report")
print("At 20% share", 100*(np.dot([.8,.2],risks)/common-1), "percent increase")
for name in ("Opt10","Opt70","Robust"):
    r1,r2=policy(name)["risk"]
    print(name, "per-tier risks",r1,r2, "strict penalty (%)",100*(r1/common-1))
