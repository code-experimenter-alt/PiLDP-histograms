"""Reproduce the salary dashboard, its report decoder and the decision thresholds."""
from pathlib import Path
import json, math, sqlite3, sys, zipfile
import numpy as np
root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "src"))
import protocol, spectral

case = root / "results/study/primary/Adult/correlated70"


def check_populations():
    """Average over equally likely tiers, then compare the two report laws."""
    # Each row is a population. Columns give the true high-income share
    # among strict and relaxed members, respectively.
    shares = np.array([[.5, .5], [.8, .4]])
    truth = np.array([.6, .8])
    positive = shares * truth + (1 - shares) * (1 - truth)
    np.testing.assert_allclose(positive, [[.5, .5], [.56, .44]])
    np.testing.assert_allclose(positive.mean(axis=1), [.5, .5])
    print("True shares", shares.mean(axis=1), "binary yes rates", positive.mean(axis=1))

    # Rows are tiers. Columns are yes, no and neutral.
    high = np.array([[.30, .20, .50], [.20, .10, .70]])
    low = high[:, [1, 0, 2]]
    scores = np.array([5.5, -4.5, .5])
    for probabilities, target in ((high, 1), (low, 0)):
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        np.testing.assert_allclose(probabilities @ scores, target, atol=1e-14)
        assert np.ptp(np.log(probabilities), axis=0).max() <= .75
    assert np.all(np.abs(np.log(high / low)).max(axis=1) <= [.5, 2])
    reports = low + shares[:, :, None] * (high - low)
    laws = reports.mean(axis=1)
    np.testing.assert_allclose(laws, [[.20, .20, .60], [.21, .19, .60]])
    np.testing.assert_allclose(laws @ scores, shares.mean(axis=1))
    print("Three-symbol laws", laws, "decoded shares", laws @ scores)


def check_dashboard():
    """Run the opening query on both UCI Adult splits and verify the roll-ups."""
    query = """SELECT education, high_income, COUNT(*)
               FROM Survey
               GROUP BY education, high_income"""
    with zipfile.ZipFile(root / "data/adult.zip") as archive:
        records = (line.split(",") for name in ("adult.data", "adult.test")
                   for line in archive.read(name).decode("ascii").splitlines()
                   if line.strip() and not line.startswith("|"))
        # Preserve the original education-num values (1 through 16) in SQL.
        rows = [(int(r[4]), int(r[-1].strip().rstrip(".") == ">50K")) for r in records]
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE Survey(education INTEGER, high_income INTEGER)")
        db.executemany("INSERT INTO Survey VALUES (?, ?)", rows)
        counts = np.zeros((16, 2), dtype=int)
        for education, flag, count in db.execute(query):
            counts[education - 1, flag] = count
    finally:
        db.close()
    assert counts.sum() == len(rows) == 48842
    assert counts[2, 1] == 27 and counts[:, 1].sum() == 11687
    print("Education level 3", counts[2], "high-income total", counts[:, 1].sum(),
          "of", len(rows))

    with np.load(case / "raw_estimates.npz", allow_pickle=False) as result:
        target = counts.ravel() / len(rows)
        np.testing.assert_allclose(target, result["target"])
        methods = result["methods"].tolist()
        raw = result["raw"][[methods.index(m) for m in ("Common", "Opt70")]]
    # Repetition j uses the same seed for both methods. Sum cell errors
    # before squaring, then average over queries in a family.
    err = (raw - target).reshape(2, 250, 16, 2)
    income = err[:, :, :, 1].sum(axis=2) ** 2
    education = (err.sum(axis=3) ** 2).mean(axis=2)
    for name, loss, expected in (
            ("Education", education, [.574, .457, .085, .149]),
            ("Income", income, [2.421, 2.123, -.232, .829])):
        gain = loss[0] - loss[1]
        # The 0.975 quantile of Student's t with 249 degrees of freedom.
        half = 1.9695368676395824 * gain.std(ddof=1) / math.sqrt(len(gain))
        values = 1000 * np.array([*loss.mean(axis=1), gain.mean() - half, gain.mean() + half])
        np.testing.assert_allclose(values.round(3), expected)
        print(name, "raw MSE (Common, Opt-70) and paired 95% interval for the reduction,",
              "all x1000", values.round(3))


check_populations()
check_dashboard()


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
inside = (np.arange(d) ^ 2) < k[t]
assert inside[5] and inside.sum() == 20 and inside[1::2].sum() == 10
np.testing.assert_allclose(vec.sum(), 1)
np.testing.assert_allclose(vec[1::2].sum(), .5)
print("This report contributes", vec[1::2].sum(), "to the high-income count")
print("Break-even share", (risks[0]-common)/(risks[0]-risks[1]))
print("At 70% share", np.dot([.3,.7],risks), "per report")
print("At 20% share", 100*(np.dot([.8,.2],risks)/common-1), "percent increase")
for name in ("Opt10","Opt70","Robust"):
    r1,r2=policy(name)["risk"]
    print(name, "per-tier risks",r1,r2, "strict penalty (%)",100*(r1/common-1))
