"""Generate Figures 2–5 and 7 from the released designs and recorded trials."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_style import (BLUE, BLUE_MAP, GRAY, ORANGE_MAP, PALE, PLUM, RULE, RUST,
                          TEAL, TEXT, WIDTH, LinearSegmentedColormap, NullLocator,
                          axes, box, check, dotline, endlabel, figure, finish,
                          ink, marker, one, read, select, strip, text, title)
from paired_gains import CASES, DATASETS, METHODS, QUERIES, effects, write

POLICIES = {
    "Opt70": (BLUE, "o", "Opt-70"),
    "Opt10": (PLUM, "^", "Opt-10"),
    "Robust": (TEAL, "s", "Robust"),
}


def regret(results, out):
    small = sorted(select(read(results/"regret/local.csv"), d=32), key=lambda r: float(r["eta"]))
    robust = sorted(select(read(results/"regret/robust.csv"), d=32), key=lambda r: float(r["eta"]))
    if len(small) != 7 or len(robust) != 8:
        raise ValueError("Incomplete grid at d=32")
    fig = figure(223)
    title(fig, 6, "a", "Gain relative to the quadratic prediction")
    ax = axes(fig, 25, 19, 210, 61)
    xs = [float(r["eta"]) for r in small]
    bounds, gains = [[float(r[k])/float(r["leading"]) for r in small]
                     for k in ("gain_upper", "gain_feasible")]
    if not all(0 <= g <= u + 1e-7 for g, u in zip(gains, bounds)):
        raise ValueError("Invalid gain limits")
    ax.set_xscale("log")
    ax.set(xlim=(.00095, .106), ylim=(.69, 1.025))
    ax.set_xticks([.001, .002, .005, .01, .02, .05, .1],
                  ["0.001", "0.002", "0.005", "0.01", "0.02", "0.05", "0.1"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([.7, .8, .9, 1], ["0.7", "0.8", "0.9", "1.0"])
    ax.fill_between(xs, gains, bounds, color="#DEEEF8", zorder=1)
    dotline(ax, xs, bounds, GRAY, "s", (0, (3, 2)), size=4.3, hollow=True)
    dotline(ax, xs, gains, BLUE, "o", size=3.7)
    marker(fig, 36, 55, "s", GRAY, "Upper bound", hollow=True)
    marker(fig, 36, 68, "o", BLUE, "Construction")
    ax.annotate(f"{gains[-1]:.3f}", (xs[-1], gains[-1]), (-5, 0),
                textcoords="offset points", va="center", ha="right", fontsize=7.4,
                color=BLUE, fontweight="bold")
    text(fig, 130, 99, "Tier leakage cap η", 8, ha="center")
    title(fig, 117, "b", "Worst regret at high-tier shares of 10%–90%")
    ax = axes(fig, 25, 131, 169, 68)
    x = [float(r["eta"]) for r in robust]
    if any(float(r["lower"]) > float(r["upper"]) + 1e-6 for r in robust):
        raise ValueError("Invalid regret bounds")
    ax.set(xlim=(0, 2.02), ylim=(-2, 49))
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_xticks([0, .5, .75, 1, 1.5, 2], ["0", "0.5", "0.75", "1", "1.5", "2"])
    ax.axvline(.75, color="#899AA6", lw=.65, ls=(0, (2, 2)))
    for field, name, color, mark, line, offset in (
        ("regret70", "Opt-70", BLUE, "o", "-", 0),
        ("regret50", "Opt-50", PLUM, "^", (0, (3, 1.6)), 1.8),
        ("upper", "Robust", TEAL, "s", (0, (5, 1.5, 1.5, 1.5)), -2.5),
    ):
        vals = [float(r[field]) for r in robust]
        dotline(ax, x, vals, color, mark, line, 4.0)
        endlabel(ax, x[-1], vals[-1], name, color, offset)
        if field in ("regret70", "upper"):
            v = vals[x.index(.75)]
            ax.annotate(f"{v:.2f}", (.75, v), (-5, 6) if field == "regret70" else (6, -6),
                        ha="right" if field == "regret70" else "left", va="center",
                        textcoords="offset points", color=color, fontweight="bold", fontsize=7.5)
    text(fig, 110, 218, "Tier leakage cap η", 8, ha="center")
    finish(fig, out, "r2_regret")


def tradeoff(results, out):
    grid = read(results/"grid1/grid.csv")
    robust = one(read(results/"regret/robust.csv"), d=32, eta=.75)
    domain = select(grid, d=32, low=.5, high=2, eta=.75)
    chosen = [one(domain, design_high=.7), one(domain, design_high=.1), robust]
    common = float(chosen[0]["common"])
    check(float(chosen[1]["common"]), common, "Baseline")
    fig = figure(296)
    title(fig, 6, "a", "Gain over Common at η = 0.75 (%)")
    ax = axes(fig, 24, 19, 169, 58)
    ax.set(xlim=(0, 100), ylim=(-15, 36))
    ax.set_yticks([-10, 0, 10, 20, 30])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.axhline(0, lw=.85, color=GRAY)
    for key, row, line, offset in zip(METHODS, chosen, ("-", (0, (3, 2)), (0, (5, 1, 1, 1))),
                                      (2.5, 0, -2.5)):
        color, symbol, name = POLICIES[key]
        lo = float(row["lowrisk"])
        hi = float(row["highrisk"])
        a, b = 100*(1-lo/common), 100*(1-hi/common)
        dotline(ax, [0, 100], [a, b], color, symbol, line, size=3.9)
        endlabel(ax, 100, b, name, color, offset)
        if key == "Opt70":
            cut = -100*a/(b-a)
            if not 0 < cut < 100:
                raise ValueError("No interior crossover")
            ax.plot(cut, 0, "o", mfc="white", mec=BLUE, mew=1, ms=4, zorder=5)
            ax.annotate(f"{cut:.2f}% break-even", (cut, 0), xytext=(47, -9.3),
                        textcoords="data", fontsize=7.25, color=BLUE, va="center",
                        arrowprops={"arrowstyle": "-", "color": BLUE, "lw": .65})
    text(fig, 108.5, 96, "Actual high-tier share (%)", 8, ha="center")

    # All 612 policies, grouped by the design share and leakage cap.
    # At each point, the range is over tested (domain, budget pair) combinations.
    caps = np.array([0, .1, .25, .5, .75, 1, 1.5, 2, 3])
    shares = [.9, .7, .5, .3, .1]
    median_cost = np.empty((len(shares), len(caps)))
    title(fig, 113, "b", "Median gain by design share (%)")
    ax = axes(fig, 24, 126, 175, 59)
    ax.set(xlim=(0, 3.02), ylim=(-3, 85))
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.text(.025, .91, "Bands show the range", fontsize=7.05, color=GRAY,
            transform=ax.transAxes, va="top")
    ax.set_xticks([0, .5, 1, 1.5, 2, 2.5, 3], ["0", "0.5", "1", "1.5", "2", "2.5", "3"])
    count = 0
    for j, (share, color, symbol) in enumerate(zip(
            shares, ("#204261", BLUE, TEAL, "#A94D16", PLUM), ("D", "o", "s", "v", "^"))):
        summary = []
        for k, cap in enumerate(caps):
            sel = select(grid, design_high=share, eta=float(cap))
            keys = {(r["d"], r["low"], r["high"]) for r in sel}
            if len(keys) != len(sel) or len(sel) != (20 if share == .7 else 12):
                raise ValueError("Unexpected coverage in design grid")
            count += len(sel)
            gains, costs = [], []
            for row in sel:
                low, high, base = (float(row[f]) for f in ("lowrisk", "highrisk", "common"))
                g = 1 - ((1-share)*low + share*high)/base
                check(g, float(row["relative_gain"]), "Gain at design share")
                gains.append(100*g)
                costs.append(100*(low/base-1))
            summary.append(np.percentile(gains, [0, 50, 100]))
            median_cost[j, k] = np.median(costs)
        lo, mid, hi = np.array(summary).T
        ax.fill_between(caps, lo, hi, color=color, alpha=.26, lw=0)
        dotline(ax, caps, mid, color, symbol, size=3)
        endlabel(ax, 3, mid[-1], f"{100*share:.0f}%", color, -1 if j==0 else 0)
    if count != len(grid) or count != 612:
        raise ValueError("Incomplete grid")
    text(fig, 112, 204, "Tier leakage cap η", 8, ha="center")

    title(fig, 220, "c", "Median strict-tier cost (%)")
    strip(fig, 178, 220, 38, ORANGE_MAP, "0", "20")
    if median_cost.min() < -1e-5 or median_cost.max() > 20:
        raise ValueError("Strict cost outside key")
    for i, share in enumerate(shares):
        text(fig, 23, 235+10.35*i, f"{100*share:.0f}%", 7.35, ha="right")
        for j, cap in enumerate(caps):
            v = max(0, median_cost[i, j])
            x, y = 27+j*23.45, 235+10.35*i
            color = ORANGE_MAP(v/20)
            box(fig, x, y-4.9, 22.85, 9.8, color)
            text(fig, x+11.43, y, f"{v:.1f}", 7.05, ink(color), ha="center")
            if i == 0:
                text(fig, x+11.43, 290, f"{cap:g}", 7.1, GRAY, ha="center")
    text(fig, 22.5, 290, "η", 7.8, GRAY, ha="right")
    finish(fig, out, "r2_tradeoff")


def forest(fig, left, top, width, spacing, labels, show_labels, limits, ticks, heading):
    """A common zero baseline and horizontal intervals for a categorical axis."""
    height = spacing*len(labels)
    ax = axes(fig, left, top, width, height)
    ax.grid(False)
    ax.set(xlim=limits, ylim=(len(labels)-.5, -.5))
    for i in range(0, len(labels), 2):
        ax.axhspan(i-.5, i+.5, color=PALE, lw=0, zorder=0)
    for t in ticks:
        ax.axvline(t, lw=.8 if t == 0 else .45,
                   color="#8699A5" if t == 0 else RULE, zorder=.5)
    ax.set_xticks(ticks)
    ax.set_yticks(range(len(labels)), labels if show_labels else [""]*len(labels))
    ax.tick_params(axis="y", colors=TEXT, labelsize=7.4)
    ax.tick_params(axis="x", labelsize=7.1, length=2)
    text(fig, left+width/2, top-7.5, heading, 7.5, TEXT, True, "center")
    return ax


def interval(ax, y, mean, lo, hi, color, shape, hollow=False):
    lower, upper = ax.get_xlim()
    if not np.all(np.isfinite([mean, lo, hi])) or not (lower < lo <= mean <= hi < upper):
        raise ValueError(f"Interval would be clipped or inverted: {mean,lo,hi}")
    ax.errorbar(mean, y, xerr=np.array([[mean-lo], [hi-mean]]),
                marker=shape, ms=3.1 if hollow else 2.8, mfc="white" if hollow else color,
                mec=color, mew=.72, ls="none", ecolor=color, elinewidth=1.05,
                capsize=1.3, capthick=.8, zorder=3)


def utility(results, out):
    records = list(effects(results))
    write(records, out/"paired_gains.csv")
    fig = figure(262)
    title(fig, 6, "a", "Raw error reduction vs Common (%)")
    for key, x in zip(METHODS, (46, 104, 162)):
        color, symbol, name = POLICIES[key]
        marker(fig, x, 20, symbol, color, name, hollow=key == "Robust")
    dslabels = ["Adult32", "Car4", "Zipf128", "Adult512"]
    fields = ("gain_pct", "ci_low_pct", "ci_high_pct")
    for j, (case, heading) in enumerate(zip(CASES, ("Random 70%", "Linked 70%", "Linked 20%"))):
        ax = forest(fig, 39+68*j, 40, 61.5, 21.5, dslabels, j==0,
                    (-17, 40), [-15, 0, 15, 30], heading)
        for i, dataset in enumerate(DATASETS):
            for k, method in enumerate(METHODS):
                row = one(records, case=case, metric="histogram", dataset=dataset, method=method)
                color, symbol, _ = POLICIES[method]
                interval(ax, i+(k-1)*.266, *[row[f] for f in fields], color, symbol, method=="Robust")

    title(fig, 153, "b", "Query error reduction vs Common (%)")
    text(fig, 148, 167, "Opt-70, linked 70%", 7.4, GRAY, True)
    marker(fig, 28, 167, "o", BLUE, "Raw")
    marker(fig, 77, 167, "D", RUST, "Simplex", hollow=True)
    labels = ["Education", "Income", "Edu. prefixes", "High-inc. prefixes"]
    for j, (dataset, heading) in enumerate(zip(("Adult", "Adult512"), ("Adult32", "Adult512"))):
        ax = forest(fig, 72+87*j, 186, 79, 15.5, labels, j==0,
                    (-50, 60), [-40, 0, 40], heading)
        for i, query in enumerate(QUERIES):
            for post, color, symbol, off in [("Raw", BLUE, "o", -.2), ("Simplex", RUST, "D", .2)]:
                row = one(records, dataset=dataset, case="correlated70", metric=query,
                          postprocess=post, method="Opt70")
                interval(ax, i+off, *[row[f] for f in fields], color, symbol, post=="Simplex")
    finish(fig, out, "r2_utility")


def sensitivity(results, out):
    table = read(results/"presentation/sensitivity_summary.csv")
    if len(table) != 15:
        raise ValueError("Incomplete sensitivity grid")
    fig = figure(262)
    title(fig, 6, "a", "Simplex error ratio, Opt-70 / Cap-70")
    cmap = LinearSegmentedColormap.from_list(
        "ratio", ["#07527E", "#74B7D8", "#F5F7F7", "#F9BB80", "#933809"])
    text(fig, 6, 21, "Opt-70 lower", 7.4, BLUE, True)
    text(fig, 234, 21, "Cap-70 lower", 7.4, RUST, True, "right")
    strip(fig, 88, 20, 64, cmap, "0.2", "5.0")
    text(fig, 120, 28, "1", 7.1, GRAY, ha="center")
    text(fig, 1, 40, "Penalty", 7.5, TEXT, True)
    for i, penalty in enumerate([0, 1.2, 2.4]):
        top = 49+i*15.6
        text(fig, 31, top+7.4, f"{penalty:g}", 7.6, ha="right")
        for j, share in enumerate([.1, .3, .5, .7, .9]):
            r = one(table, requested_high=share, shift=-penalty, method="Opt70",
                    reference="Cap70", postprocess="Simplex", reps=100)
            ratio = float(r["opt70_mean"])/float(r["cap70_mean"])
            check(100*(1-ratio), float(r["reduction_percent"]), "Simplex loss ratio")
            low, high = [1 - float(r[k])/100 for k in ("ci95_high", "ci95_low")]
            if not 0 < low <= ratio <= high or not .2 <= ratio <= 5:
                raise ValueError("Unexpected range for loss ratio")
            left = 36+j*40.4
            if i == 0:
                text(fig, left+19.75, 40, f"{share:.0%}", 7.4, TEXT, True, "center")
            color = cmap(.5+.5*np.log(ratio)/np.log(5))
            box(fig, left, top, 39.5, 14.7, color)
            if low <= 1 <= high:
                box(fig, left+.7, top+.7, 38.1, 13.3, "none", TEXT, 1.05, 2)
            text(fig, left+19.75, top+7.4, f"{ratio:.2f}", 8, ink(color), ha="center")
    text(fig, 136.5, 103, "High-tier share", 7.7, GRAY, ha="center")

    title(fig, 120, "b", "Simplex MSE")
    text(fig, 147, 120, "(c)", 8.5, TEXT, True)
    text(fig, 164, 120, "Cap-70 bias²", 8.5, TEXT, True)
    names = ("Common", "Opt70", "Cap70")
    legend = [(GRAY, "s", "Common"), (BLUE, "o", "Opt-70"), (RUST, "^", "Cap-70")]
    for (color, shape, name), x in zip(legend, [5, 59, 103]):
        marker(fig, x, 135, shape, color, name, size=7.2)
    text(fig, 190, 135, "Share of raw MSE", 7.25, GRAY, ha="center")
    ns = [1024, 4096, 16384, 48842]
    ax = axes(fig, 33, 149, 108, 81)
    ax.set_xscale("log")
    ax.set(xlim=(1.25, 135), ylim=(3.5, -.5))
    ax.set_xticks([2, 5, 10, 20, 50, 100], ["2", "5", "10", "20", "50", "100"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks(range(4), [f"{n:,}" for n in ns])
    ax.grid(False)
    ax.grid(axis="x", color=RULE, lw=.5)
    for i in range(3):
        ax.axhline(i+.5, lw=.48, color=RULE, zorder=0)
    ax.tick_params(axis="y", colors=TEXT)
    text(fig, 19, 149, "Rows", 7.3, GRAY, True, "center")
    text(fig, 87, 253, "MSE × 1,000", 7.5, ha="center")
    for i, n in enumerate(ns):
        folder = results/f"study/sample/Adult/n{n}"
        obs = read(folder/"summary.csv")
        for k, method in enumerate(names):
            r = one(obs, method=method, postprocess="Simplex", metric="hist_l2", n=n, reps=100)
            mean, low, high = [1000*float(r[f]) for f in ("mean", "ci95_low", "ci95_high")]
            check(high+low, 2*mean, "Mean interval")
            color, shape, _ = legend[k]
            interval(ax, i+.28*(k-1), mean, low, high, color, shape)
        p = json.loads((folder/"predictions.json").read_text(encoding="utf-8"))
        cap = p["methods"]["Cap70"]
        total = cap["predicted_raw_l2"]
        check(total, cap["squared_bias"]+cap["variance_of_mean"], "Bias decomposition")
        check(p["n"], n, "Sample size")
        frac = cap["squared_bias"]/total
        y = 149+81*(i+.5)/4
        box(fig, 153, y-5, 79, 10, "#DDE6ED")
        box(fig, 153, y-5, 79*frac, 10, RUST)
        text(fig, 229, y, f"{frac:.1%}", 7.45, TEXT, True, "right")
    for x, color, label in ((151, RUST, "Bias²"), (188, "#DDE6ED", "Variance")):
        box(fig, x, 248, 6, 6, color)
        text(fig, x+8.5, 251, label, 7.1)
    finish(fig, out, "r2_sensitivity")


def systems(results, out):
    rows = read(results/"presentation/systems_summary.csv")
    counts = (10000, 100000, 1000000)
    powers = np.arange(8, 17, 2)
    policies = [("Common5", GRAY, "o"), ("Hidden5", BLUE, "s")]
    if len(rows) != 30:
        raise ValueError("Missing systems measurements")
    fig = figure(281)
    marker(fig, 42, 6, "o", GRAY, "Common (3 bits)", hollow=True)
    marker(fig, 132, 6, "s", BLUE, "Hidden (5 bits)")
    # Columns hold n fixed. Rows (a) and (b) show absolute milliseconds,
    # while row (c) reports one setup divided by median warm time.
    panels = (
        ("a", "Encoding and aggregation (ms)", "warm",
         [(1.3, 5.65, [2, 3, 4, 5]), (16, 32, [20, 25, 30]), (190, 336, [200, 250, 300])]),
        ("b", "Aggregation alone (ms)", "aggregate",
         [(.28, 3.2, [1, 2, 3]), (5, 10, [6, 8, 10]), (70, 92, [70, 80, 90])]),
        ("c", "Setup time / median warm time (%)", "setup",
         [(23, 45, [25, 30, 35, 40]), (2, 7, [2, 4, 6]), (0, .8, [0, .4, .8])]),
    )
    for i, (letter, label, metric, ranges) in enumerate(panels):
        y = [23, 107, 187][i]
        title(fig, y, letter, label)
        for j, (n, (floor, ceil, ticks)) in enumerate(zip(counts, ranges)):
            left = 19.5 + j*80.8
            ax = axes(fig, left, y+21, 57, 48)
            text(fig, left+28.5, y+12.5, f"n = {n:,}", 7.35, GRAY, True, "center")
            ax.set(xlim=(7.35, 16.65), ylim=(floor, ceil))
            ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
            ax.set_xticks(powers, [str(v) for v in powers] if i == 2 else [""]*5)
            ax.tick_params(axis="both", labelsize=7.05, pad=1.8)
            ax.tick_params(axis="x", length=1.6 if i==2 else 0)
            for k, (method, color, mark) in enumerate(policies):
                vals = []
                for power in powers:
                    row = one(rows, d=2**int(power), n=n, method=method, reps=5, bits=3+2*k)
                    if metric == "setup":
                        med = 100*float(row["cold_setup_s_median"])/float(row["warm_s_median"])
                        low = high = med
                    else:
                        med, low, high = [1000*float(row[metric+"_s_"+q])
                                          for q in ("median", "q25", "q75")]
                    if not floor < low <= med <= high < ceil:
                        raise ValueError(f"Missing or clipped time interval: {method,n,power,low,high}")
                    vals.append((med, low, high))
                med, low, high = np.array(vals).T
                xs = powers + (k-.5)*.42
                ax.plot(xs, med, lw=1.05, color=color, ls="-" if k else (0, (2, 1.3)))
                if metric != "setup":
                    ax.errorbar(xs, med, yerr=[med-low, high-med], ls="none", color=color,
                                elinewidth=.85, capsize=1.35, capthick=.8, zorder=3)
                ax.plot(xs, med, ls="none", marker=mark, color=color, markersize=3.5 if not k else 3.25,
                        mfc=color if k else "white", mec=color, mew=.6, zorder=4)
    text(fig, 120, 275, "log₂ d  (d = number of cells)", 7.6, ha="center")
    finish(fig, out, "r2_systems")


def main():
    base = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=base/"results/presentation",
                        help="presentation directory within the released results tree")
    parser.add_argument("--out", type=Path, default=base/"figures")
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    results = args.input.resolve().parent
    if args.input.resolve() != results/"presentation":
        raise ValueError("Use a presentation directory within a complete results tree")
    for draw in (regret, tradeoff, utility, sensitivity, systems):
        draw(results, out)
        print("Generated", draw.__name__)


if __name__ == "__main__":
    main()

