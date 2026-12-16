"""Compute MAP and mutual information from the saved joint distributions."""
from pathlib import Path
import argparse, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--input",type=Path,default=root/"results/examples")
parser.add_argument("--out",type=Path,default=root/"figures")
args = parser.parse_args()
args.out.mkdir(exist_ok=True,parents=True)
methods = ("Common", "Opt70", "Cap70", "Drop")
scenarios = ("random70", "correlated70", "shifted20", "balanced_correlated", "known_value_balanced")
labels = ["70%, random", "70%, linked", "20%, linked", "50%, linked", "50%, fixed $x$"]
with (args.input / "inference.csv").open(newline="") as source:
    stored={(r["scenario"],r["method"]):r for r in csv.DictReader(source)
            if r["family"]=="field_full_transcript"}
values=np.empty((len(methods),len(scenarios),2))
with np.load(args.input / "exact_joint_probabilities.npz", allow_pickle=False) as f:
    for i,method in enumerate(methods):
        for j,scenario in enumerate(scenarios):
            J=f[scenario+"_"+method+"_joint"]
            assert np.all(J>=0) and np.isclose(J.sum(),1.)
            prior=J.sum(axis=1)
            prod=np.outer(prior,J.sum(axis=0))
            idx=J>0
            mi=np.sum(J[idx]*np.log2(J[idx]/prod[idx]))
            acc=J.max(axis=0).sum()
            row=stored[(scenario,method)]
            assert abs(acc-float(row["map_accuracy"]))<1e-10
            assert abs(mi-float(row["mutual_information_bits"]))<1e-10
            values[i,j]=[100*(acc-prior.max()),mi]
print("Verified",values.size,"statistics in",len(stored),"settings")
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.1, "pdf.fonttype":42,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.linewidth":.6})
fig,axes=plt.subplots(1,2,sharey=True,figsize=(3.48,2.52))
fig.subplots_adjust(left=.283, right=.963, bottom=.295, top=.89, wspace=.27)
colors=["#484F58","#0072B2","#D55E00","#8058A4"]
markers=["o","D","^","s"]
for a,ax in enumerate(axes):
    ax.set_axisbelow(True)
    ax.grid(axis="x",linestyle=":",linewidth=.55,color="#B6C5CE")
    for j in range(len(scenarios)):
        if j%2==1:ax.axhspan(j-.5,j+.5,facecolor="#f2f5f7",zorder=-2)
    for i,method in enumerate(methods):
        name=method.replace("70","-70")
        yy=np.arange(len(scenarios))+(i-1.5)*.198
        ax.scatter(values[i,:,a],yy,marker=markers[i],s=10.8,
                   facecolors=colors[i] if i!=3 else "none",
                   edgecolors=colors[i],linewidths=.8,label=name)
    ax.set_title(["MAP gain","Information"][a],fontsize=8.7,fontweight="bold")
    ax.set_xlabel(["Percentage points", "Bits"][a],labelpad=1.4)
    ax.set_xlim([(-1.4,19.6),(-.008,.103)][a])
    ax.set_ylim(4.52,-.52)
    ax.set_yticks(np.arange(len(labels)),labels)
    ax.tick_params(axis="y",length=0,pad=3.8)
    ax.tick_params(axis="x",length=2.8,pad=1.8)
axes[0].set_xticks([0,5,10,15])
axes[1].set_xticks([0,.05,.10],["0","0.05","0.10"])
fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,0),
           ncol=4,frameon=False,handlelength=1,handletextpad=.35,columnspacing=.85)
fig.savefig(args.out / "tier_inference.pdf",bbox_inches="tight",pad_inches=.03,
            metadata={"Creator":"Matplotlib","CreationDate":None})
plt.close(fig)
