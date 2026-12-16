"""Generate the design and experimental figures from the published CSV tables."""
import argparse, csv, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import NullFormatter, FuncFormatter, LogLocator

METADATA = {}
PLOTMETHODS = ("Common", "Opt70", "Robust", "Cap70")
COLORS = {"Common": "#555555", "Opt70": "#0072B2", "Opt10": "#CC79A7",
          "Robust": "#009E73", "Cap70": "#D55E00", "CapPi": "#E69F00",
          "Drop": "#999999", "Tier": "#111111"}
MARKERS = {"Common": "o", "Opt70": "D", "Robust": "s", "Cap70": "^"}
def num(row, key):
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite {key}: {row}")
    return value

def close(a, b, message, rtol=1e-8, atol=1e-12):
    if not math.isclose(float(a), float(b), rel_tol=rtol, abs_tol=atol):
        raise ValueError(f"{message}: {a} != {b}")

def unique(rows, **filters):
    hits = [r for r in rows if all(str(r[k]) == str(v) for k,v in filters.items())]
    if len(hits) != 1:
        raise ValueError(f"Expected one row, found {len(hits)} for {filters}")
    return hits[0]

def ci(row, scale=1.0):
    mean, half = num(row, "mean"), num(row, "ci95_half")
    close(num(row, "ci95_low"), mean-half, "CI low")
    close(num(row, "ci95_high"), mean+half, "CI high")
    if mean < 0 or half < 0:
        raise ValueError("Invalid nonnegative-loss interval")
    return mean*scale, half*scale

def decimal(value, places=2):
    if not math.isfinite(float(value)):
        raise ValueError("Nonfinite macro")
    return f"{float(value):.{places}f}"

def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5,
        "axes.titlesize": 9.1, "axes.titleweight":"bold", "axes.labelsize": 9.0,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5, "figure.titlesize": 9.5,
        "axes.linewidth": .7, "lines.linewidth": 1.25,
        "lines.markersize": 4.0, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white", "axes.spines.top": False,
        "axes.spines.right": False, "axes.axisbelow": True,
        "axes.unicode_minus": True,
    })

def grid(ax):
    ax.grid(True, axis="y", alpha=.22, linewidth=.6)

def safe_log(ax, values, axis="y"):
    if min(values) <= 0:
        raise ValueError("A requested log axis has a nonpositive interval endpoint")
    (ax.set_yscale if axis=="y" else ax.set_xscale)("log")
    which = ax.yaxis if axis=="y" else ax.xaxis
    which.set_minor_formatter(NullFormatter())

def srow(summary, dataset, method, pp, case="correlated70", part="primary"):
    return unique(summary,part=part,dataset=dataset,case=case,method=method,
                  postprocess=pp,metric="hist_l2",workload="")

def utility_figure(summary,workloads):
    fig,axes=plt.subplots(2,1,figsize=(3.42,3.61))
    fig.subplots_adjust(left=.183,right=.945,bottom=.212,top=.912,hspace=.68)
    x=np.arange(3)
    offsets=np.linspace(-.27,.27,len(PLOTMETHODS))
    endpoints=[]
    for method,offset in zip(PLOTMETHODS,offsets):
        vals=[ci(srow(summary,ds,method,"Simplex"),1000)
              for ds in ("Adult","Car","Zipf")]
        means,half=np.asarray(vals).T
        endpoints.extend(means-half)
        axes[0].errorbar(x+offset,means,yerr=half,fmt=MARKERS[method],
                         color=COLORS[method],capsize=2,elinewidth=.9,
                         label=method,linestyle="none")
    safe_log(axes[0],endpoints)
    axes[0].set_xticks(x,["Adult (32)","Car (4)","Zipf (128)"])
    axes[0].set_xlim(-.55,2.55)
    axes[0].set_ylabel(r"Histogram MSE ($10^{-3}$)")
    axes[0].set_title("(a) Correlated assignment (70%)",loc="left")
    names=("Education","Income","EducationPrefix","HighIncomeEducationPrefix")
    labels=("Education\nbins","Income\nbins","Edu.\nprefixes","High-inc.\nprefixes")
    endpoints=[]
    x=np.arange(len(names))
    for method,offset in zip(PLOTMETHODS,offsets):
        vals=[ci(unique(workloads,part="primary",dataset="Adult",
                        case="correlated70",method=method,postprocess="Simplex",
                        metric="workload/"+name,workload=name),1000) for name in names]
        means,half=np.asarray(vals).T
        endpoints.extend(means-half)
        axes[1].errorbar(x+offset,means,yerr=half,fmt=MARKERS[method],
                         color=COLORS[method],capsize=2,elinewidth=.9,
                         label=method,linestyle="none")
    safe_log(axes[1],endpoints)
    axes[1].set_xticks(x,labels)
    axes[1].set_xlim(-.55,3.55)
    axes[1].set_ylabel(r"Query MSE ($10^{-3}$)")
    axes[1].set_title("(b) Adult structured workloads",loc="left")
    for ax in axes: grid(ax)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,[z.replace("70","-70") for z in labels],loc="lower center",bbox_to_anchor=(.5,.015),
               ncol=4,frameon=False,handlelength=.94,columnspacing=.83,handletextpad=.33)
    METADATA["utility_figure"]={
        "postprocess":"Simplex","primary_case":"correlated70",
        "methods":list(PLOTMETHODS),"datasets":["Adult","Car","Zipf"],
        "adult_workloads":list(names),
        "query_mse_definition":"Mean squared error over the queries within each fixed family",
    }
    finish(fig,"r2_utility")

def sensitivity_figure(summary,heatmap):
    fig,axes=plt.subplots(2,1,figsize=(3.42,3.91))
    fig.subplots_adjust(left=.184,right=.93,bottom=.197,top=.93,hspace=.91)
    data=np.array([r["reduction_percent"] for r in heatmap]).reshape(3,5)
    limit=max(10.,math.ceil(np.max(np.abs(data))/10)*10)
    cmap=LinearSegmentedColormap.from_list("OptCap",["#D55E00","#FCFCFC","#0072B2"])
    im=axes[0].imshow(data,cmap=cmap,norm=TwoSlopeNorm(0,-limit,limit),aspect="auto")
    for k,row in enumerate(heatmap):
        iy,ix=divmod(k,5)
        color="white" if abs(row["reduction_percent"])>limit*.65 else "#111111"
        axes[0].text(ix,iy,decimal(row["reduction_percent"],0),
                     ha="center",va="center",color=color,fontsize=8.5)
        if row["ci95_low"]<=0<=row["ci95_high"]:
            axes[0].plot(ix+.33,iy-.27,marker="o",mfc="none",mec=color,
                         markersize=3.5,linestyle="none")
    axes[0].set_xticks(range(5),["10%","30%","50%","70%","90%"])
    axes[0].set_yticks(range(3),["0","−1.2","−2.4"])
    axes[0].set_xlabel("High-tier share")
    axes[0].set_ylabel("Score shift")
    axes[0].set_title("(a) Opt-70 gain over Cap-70 (%)",loc="left")
    cb=fig.colorbar(im,ax=axes[0],fraction=.045,pad=.035)
    cb.ax.tick_params(labelsize=8.5)
    endpoints=[]
    ns=(1024,4096,16384,48842)
    sample_rows=[]
    for method in PLOTMETHODS:
        chosen=[srow(summary,"Adult",method,"Simplex",case=f"n{n}",part="sample") for n in ns]
        vals=[ci(row,1000) for row in chosen]
        means,half=np.asarray(vals).T
        endpoints.extend(means-half)
        axes[1].errorbar(ns,means,yerr=half,fmt=MARKERS[method]+"-",
                         color=COLORS[method],capsize=2,elinewidth=.8,label=method)
        sample_rows.extend(chosen)
    safe_log(axes[1],endpoints)
    axes[1].set_xscale("log")
    axes[1].set_xticks(ns,["1,024","4,096","16,384","48,842"])
    axes[1].xaxis.set_minor_formatter(NullFormatter())
    axes[1].set_xlabel("Number of records")
    axes[1].set_ylabel(r"Histogram MSE ($10^{-3}$)")
    axes[1].set_title("(b) Nested Adult samples",loc="left")
    grid(axes[1])
    handles,labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,[z.replace("70","-70") for z in labels],loc="lower center",bbox_to_anchor=(.5,.015),
               ncol=4,frameon=False,handlelength=.94,columnspacing=.83,handletextpad=.33)
    METADATA["sample_figure"]={"postprocess":"Simplex","rows":sample_rows,
        "nesting":"One fixed permutation; each larger sample contains every smaller sample",
        "requested_high":.7,"shift":-1.2,"d":32}
    finish(fig,"r2_sensitivity")

def systems_figure(stats):
    fig,axes=plt.subplots(2,1,figsize=(3.42,4.12))
    fig.subplots_adjust(left=.171,right=.945,bottom=.235,top=.927,hspace=.90)
    methods=("Common5","Hidden5")
    colors={"Common5":COLORS["Common"],"Hidden5":COLORS["Opt70"]}
    markers={"Common5":"o","Hidden5":"D"}
    labels={}
    for method in methods:
        bits=sorted(set(r["bits"] for r in stats if r["method"]==method))
        actual=str(bits[0]) if len(bits)==1 else f"{bits[0]}–{bits[-1]}"
        labels[method]=method[:-1]+f" ({actual} bits)"
    for ax,variable,fixed in ((axes[0],"d",{"n":1000000}),
                              (axes[1],"n",{"d":65536})):
        endpoints=[]
        for method in methods:
            rows=sorted([r for r in stats if r["method"]==method and
                         all(r[k]==v for k,v in fixed.items())],key=lambda r:r[variable])
            xs=[r[variable] for r in rows]
            for phase in (("warm","cold") if variable=="d" else ("warm",)):
                med=np.array([r[phase+"_s_median"] for r in rows])
                low=np.array([r[phase+"_s_q25"] for r in rows])
                high=np.array([r[phase+"_s_q75"] for r in rows])
                endpoints.extend(low)
                ax.errorbar(xs,med,yerr=np.stack([med-low,high-med]),
                    color=colors[method],marker=markers[method],
                    markerfacecolor="none" if method=="Common5" else colors[method],
                    markersize=6.3 if method=="Common5" else 3.5,
                    linestyle="-" if phase=="warm" else "--",
                    alpha=1 if phase=="warm" else .7,capsize=2,elinewidth=.7,
                    label=labels[method]+", "+phase)
        safe_log(ax,endpoints)
        ax.set_xscale("log")
        if variable=="d":
            ax.yaxis.set_major_locator(LogLocator(base=10,subs=(1.,2.,5.)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value,_: f"{value:g}"))
            ticks=sorted(set(r["d"] for r in stats))
            ticklabels=[str(d) if d<1024 else f"{d//1024}K" for d in ticks]
            ax.set_xlabel("Domain size")
            ax.set_title(r"(a) Domain scaling, $n=10^6$",loc="left")
        else:
            ticks=sorted(set(r["n"] for r in stats))
            ticklabels=[f"{n:,}" for n in ticks]
            ax.set_xlabel("Number of records")
            ax.set_title(r"(b) Record scaling, $d=65{,}536$",loc="left")
        ax.set_xticks(ticks,ticklabels)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel("Time (s)")
        grid(ax)
    from matplotlib.lines import Line2D
    handles=[Line2D([0],[0],color=colors[m],marker=markers[m],linestyle="-",
                    markerfacecolor="none" if m=="Common5" else colors[m],
                    label=labels[m]) for m in methods]
    handles.extend([Line2D([0],[0],color="#333333",linestyle="-",
                           label="Warm"),
                    Line2D([0],[0],color="#777777",linestyle="--",
                           label="Cold")])
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.005),
               ncol=2,frameon=False,handlelength=1.58,columnspacing=1.50,handletextpad=.45)
    METADATA["systems_figure"]={
        "methods":labels,"domain_panel_n":1000000,"record_panel_d":65536,
        "upper_bound_payload_bits":5,
        "warm":"Encoding and aggregation only; setup and policy design excluded",
        "cold":"Warm plus cold setup; policy design excluded",
        "interval":"25th to 75th percentiles of the five saved repetitions",
    }
    finish(fig,"r2_systems")


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))

def integer(row, key):
    x = num(row, key)
    if int(x) != x:
        raise ValueError(f"Noninteger {key}")
    return int(x)

def one_numeric(rows,filters):
    selected=[r for r in rows if all(math.isclose(num(r,k),float(v),rel_tol=0,abs_tol=1e-10)
                                   for k,v in filters.items())]
    if len(selected)!=1: raise ValueError(f"Theory row selection: {filters}, matches={len(selected)}")
    return selected[0]

def theory_figures():
    original=read_rows(ROOT/"results/grid1/grid.csv")
    domain=[r for r in original if integer(r,"d")==32 and
            math.isclose(num(r,"low"),.5) and math.isclose(num(r,"high"),2.)]
    if not domain: raise ValueError("Missing original two-tier tradeoff grid")
    robust_rows=read_rows(ROOT/"results/regret/robust.csv")
    robust=[r for r in robust_rows if integer(r,"d")==32]
    local_rows=read_rows(ROOT/"results/regret/local.csv")
    local=sorted([r for r in local_rows if integer(r,"d")==32],key=lambda r:num(r,"eta"))
    if len(local)!=7: raise ValueError("Unexpected small-eta grid")
    opt70=one_numeric(domain,{"eta":.75,"design_high":.7})
    opt10=one_numeric(domain,{"eta":.75,"design_high":.1})
    rob=one_numeric(robust,{"eta":.75})
    common=num(opt70,"common")
    close(common,num(opt10,"common"),"Common reference across designs")
    qcross=(common-num(opt70,"lowrisk"))/(num(opt70,"highrisk")-num(opt70,"lowrisk"))
    if not 0<qcross<1: raise ValueError("Selected Opt70 policy has no interior crossover")
    gain20=100*(1-(.8*num(opt70,"lowrisk")+.2*num(opt70,"highrisk"))/common)
    fig,axes=plt.subplots(2,1,figsize=(3.48,4.21))
    fig.subplots_adjust(left=.166,right=.95,bottom=.112,top=.935,hspace=.67)
    qs=np.linspace(0,1,501)
    for name,row in (("Opt70",opt70),("Opt10",opt10),("Robust",rob)):
        gains=100*(1-((1-qs)*num(row,"lowrisk")+qs*num(row,"highrisk"))/common)
        axes[0].plot(qs*100,gains,color=COLORS[name],label=name.replace('Opt','Opt-'),
                      linestyle={"Opt70":"-","Opt10":"--","Robust":"-."}[name])
    axes[0].axhline(0,color=COLORS["Common"],linewidth=.9,label="Common")
    axes[0].set_ylim(-16,37)
    axes[0].axvline(100*qcross,color=COLORS["Opt70"],linestyle=":",linewidth=.8)
    axes[0].plot([20],[gain20],"o",color=COLORS["Opt70"],markersize=3.5)
    axes[0].annotate(f"{gain20:.2f}% at 20% share",xy=(20,gain20),xycoords="data",
                     xytext=(.52,.044),textcoords="axes fraction",fontsize=8.0,
                     arrowprops={"arrowstyle":"-","color":"#555555","lw":.7})
    axes[0].annotate(f"{100*qcross:.2f}% break-even",xy=(100*qcross,0),xycoords="data",
                     xytext=(.45,.198),textcoords="axes fraction",fontsize=8.0,
                     arrowprops={"arrowstyle":"-","color":COLORS["Opt70"],"lw":.7})
    axes[0].set_xlim(0,100)
    axes[0].set_xticks([0,25,50,75,100])
    axes[0].set_xlabel("Actual high-budget share (%)")
    axes[0].set_ylabel("Risk reduction (%)")
    axes[0].set_title(r"(a) Gain over Common at $\eta=0.75$",loc="left")
    axes[0].legend(loc="upper left",ncol=2,frameon=False,
                    handlelength=1.5,columnspacing=.86,borderaxespad=.25,
                    labelspacing=.25,handletextpad=.45)
    matched=[]
    for q,color,marker in ((.3,"#56B4E9","^"),(.7,COLORS["Opt70"],"o"),(.9,"#003F5C","s")):
        selected=sorted([r for r in domain if math.isclose(num(r,"design_high"),q)],
                        key=lambda r:num(r,"eta"))
        if not selected: raise ValueError("Missing matched-mixture eta grid")
        for row in selected:
            recomputed=1-((1-q)*num(row,"lowrisk")+q*num(row,"highrisk"))/num(row,"common")
            close(recomputed,num(row,"relative_gain"),"Matched-mixture gain",atol=2e-8)
        axes[1].plot([num(r,"eta") for r in selected],
                      [100*num(r,"relative_gain") for r in selected],
                      color=color,marker=marker,label=f"{100*q:.0f}% share")
        matched.extend(selected)
    axes[1].set_xlabel(r"Tier leakage cap $\eta$")
    axes[1].set_ylabel("Risk reduction (%)")
    axes[1].set_title("(b) Matched design and actual shares",loc="left")
    axes[1].legend(loc="upper left",frameon=False,handlelength=1.6,
                   labelspacing=.25,handletextpad=.5)
    for ax in axes: grid(ax)
    METADATA["tradeoff"]={
        "d":32,"eps":[.5,2.],"eta_for_shift":.75,
        "opt70_row":opt70,"opt10_row":opt10,"robust_row":rob,
        "common_risk":common,"opt70_crossover_high_proportion":qcross,
        "opt70_gain_at_high20_percent":gain20,"matched_eta_rows":matched,
        "risk_note":"Analytic per-report risk for a pointwise-calibrated common decoder, not empirical postprocessed MSE",
    }
    finish(fig,"r2_tradeoff")

    fig,axes=plt.subplots(2,1,figsize=(3.48,4.04))
    fig.subplots_adjust(left=.164,right=.965,bottom=.116,top=.935,hspace=.72)
    etas=np.array([num(r,"eta") for r in local])
    leading=np.array([num(r,"leading") for r in local])
    if np.any(leading<=0): raise ValueError("Nonpositive small-budget leading term")
    axes[0].plot(etas,[num(r,"gain_feasible")/num(r,"leading") for r in local],
                 marker="o",color=COLORS["Opt70"],label="Feasible gain")
    axes[0].plot(etas,[num(r,"gain_upper")/num(r,"leading") for r in local],
                 marker="s",linestyle="--",color="#555555",label="Upper bound")
    axes[0].axhline(1,color="#999999",linestyle=":",linewidth=.8)
    axes[0].set_xscale("log")
    axes[0].set_xlabel(r"Tier leakage cap $\eta$")
    axes[0].set_ylabel("Gain / leading term")
    axes[0].set_title(r"(a) Quadratic gain at small $\eta$",loc="left")
    axes[0].legend(loc="lower left",frameon=False,handlelength=1.8,labelspacing=.26)
    robust=sorted(robust,key=lambda r:num(r,"eta"))
    etas=[num(r,"eta") for r in robust]
    for key,label,color,marker in (("regret70","Opt-70",COLORS["Opt70"],"o"),
                                   ("regret50","Opt-50","#CC79A7","^"),
                                   ("upper","Robust",COLORS["Robust"],"s")):
        axes[1].plot(etas,[num(r,key) for r in robust],
                      color=color,marker=marker,label=label)
    lo=np.array([num(r,"lower") for r in robust])
    hi=np.array([num(r,"upper") for r in robust])
    if np.any(lo>hi+1e-6): raise ValueError("Inverted minimax regret bounds")
    axes[1].fill_between(etas,lo,hi,color=COLORS["Robust"],alpha=.2)
    axes[1].set_xlabel(r"Tier leakage cap $\eta$")
    axes[1].set_ylabel("Worst-case regret")
    axes[1].set_title("(b) Unknown share from 10% to 90%",loc="left")
    axes[1].set_ylim(-1.2,46.9)
    axes[1].legend(loc="lower right",bbox_to_anchor=(.853,.005),frameon=False,handlelength=1.4,
                   handletextpad=.45,labelspacing=.16,borderaxespad=.12)
    for ax in axes: grid(ax)
    METADATA["theory_regret"]={"d":32,"local_rows":local,"robust_rows":robust,
        "band_note":"The Robust band is the saved lower/upper minimax bracket, not a sampling confidence interval",
}
    finish(fig,"r2_regret")


def finish(fig, name):
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight", pad_inches=.035,
                metadata={"Creator": "Matplotlib", "CreationDate": None})
    plt.close(fig)

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=root / "results/presentation")
    parser.add_argument("--out", type=Path, default=root / "figures")
    opts = parser.parse_args()
    OUT = opts.out
    OUT.mkdir(exist_ok=True, parents=True)
    def rows(name):
        with (opts.input / (name + ".csv")).open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    ROOT = opts.input.resolve().parents[1]
    style()
    theory_figures()
    def combined(name):
        paths = sorted((ROOT / "results/study").glob("*/*/*/" + name + ".csv"))
        if len(paths) != 31:
            raise ValueError("Missing study cells")
        return [row for file in paths for row in read_rows(file)]
    summary = combined("summary")
    utility_figure(summary, combined("workload_summary"))
    heatmap = rows("sensitivity_summary")
    assert len(heatmap) == 15
    for i, row in enumerate(heatmap):
        assert math.isclose(float(row["shift"]), -1.2 * (i//5))
        assert math.isclose(float(row["requested_high"]), .1 + .2 * (i%5))
        for k in ("reduction_percent", "ci95_low", "ci95_high"):
            row[k] = num(row, k)
    sensitivity_figure(summary, heatmap)
    stats = rows("systems_summary")
    for row in stats:
        for k in ("d", "n", "bits"):
            row[k] = int(row[k])
        for k in row:
            if k.startswith(("warm_s_", "cold_s_")):
                row[k] = num(row, k)
    systems_figure(stats)
