"""Exact tier inference and an equal-share nonidentifiability example."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import sys,json,csv,hashlib,platform
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.stats import binom
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from channel import solve,common
from protocol import mul,redacted
from empirical import tables,capped
OUT=ROOT/"rerun/examples"

def metric(J):
    # J[i,y] is joint probability of true tier i and observable y.
    assert J.min()>=-1e-14 and abs(J.sum()-1)<2e-8
    J=np.maximum(J,0);rho=J.sum(1);py=J.sum(0)
    keep=py>0;J=J[:,keep];py=py[keep]
    posterior=J/py
    pred=np.argmax(J,axis=0)
    confusion=np.array([J[:,pred==j].sum(1) for j in range(len(rho))]).T
    recall=np.diag(confusion)/rho
    prior_prediction=int(np.argmax(rho))
    prior_recall=np.zeros(len(rho));prior_recall[prior_prediction]=1
    with np.errstate(divide="ignore",invalid="ignore"):
        nll=float(-np.sum(np.where(J>0,J*np.log(np.maximum(posterior,1e-300)),0)))
    entropy=float(-np.sum(rho*np.log(rho)))
    accuracy=float(np.trace(confusion))
    return dict(tier_prior=rho.tolist(),map_accuracy=accuracy,
                prior_map_accuracy=float(rho.max()),accuracy_increment=accuracy-float(rho.max()),
                per_tier_recall=recall.tolist(),macro_recall=float(recall.mean()),
                prior_per_tier_recall=prior_recall.tolist(),prior_macro_recall=float(prior_recall.mean()),
                logloss_nats=nll,prior_logloss_nats=entropy,
                logloss_reduction_nats=entropy-nll,mutual_information_bits=(entropy-nll)/np.log(2),
                confusion_joint=confusion.tolist(),total_mass=float(J.sum()),
                messages=len(py),uncertainty="exact finite probability sums; no Monte Carlo sampling")

def kernel_joint(p,d,counts):
    # Sum over values; preserve every (public A, visible label, offset).
    pieces=[]
    mass=(p["k"][:,None]*p["v"]+(d-p["k"][:,None])*p["w"])/d
    Z=mass.T@p["lam"]
    assert np.max(np.abs(Z-1))<2e-7
    for k,v,w,lam in zip(p["k"],p["v"],p["w"],p["lam"]):
        for row in mul(d):
            mask=(row[:,None]^np.arange(d)[None,:])<k
            Q=lam*(w[:,None,None]+(v-w)[:,None,None]*mask)/(d*(d-1)*Z[:,None,None])
            pieces.append(np.einsum("ix,ixy->iy",counts,Q))
    return np.concatenate(pieces,axis=1)

def write_json(p,x):
    p.write_text(json.dumps(x,indent=2,default=lambda a:a.tolist()))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"complete.json").exists():
        raise RuntimeError("Completed examples already exist; inspect before rerun")
    rows=[]; saved={}
    name,x,d,flag,q=next(tables())
    assert name=="Adult" and d==32 and len(x)==48842
    lo=common(d,.5);opt=solve(d,(.5,2.),.75,(.3,.7))
    cap,_=redacted(d,capped(d,(.5,2.),.75,int(lo["k"][0])),np.array([.3,.7]),int(lo["k"][0]))
    drop,_=redacted(d,(.5,2.),np.array([.3,.7]),int(lo["k"][0]))
    methods={"Common":lo,"Opt70":opt,"Cap70":cap,"Drop":drop}
    noise=np.random.default_rng(4541).logistic(size=len(x))
    for scenario,rate,shift in [("random70",.7,0),("correlated70",.7,-1.2),("balanced_correlated",.5,-1.2),("shifted20",.2,-1.2)]:
        order=np.argsort(noise+shift*flag);tier=np.zeros(len(x),dtype=int)
        tier[order[-round(rate*len(x)):]]=1
        counts=np.bincount(d*tier+x,minlength=2*d).reshape(2,d)/len(x)
        for method,p in methods.items():
            J=kernel_joint(p,d,counts);m=metric(J)
            key=scenario+"_"+method
            saved[key]={"counts":counts,"policy":p,"joint":J}
            rows.append(dict(family="field_full_transcript",scenario=scenario,method=method,
                             privacy_qualifier="above_eta" if method=="Drop" else "compliant",**m))
    counts=np.zeros((2,d));counts[:,0]=.5
    for method,p in methods.items():
        J=kernel_joint(p,d,counts);m=metric(J)
        rows.append(dict(family="field_full_transcript",scenario="known_value_balanced",method=method,
                         privacy_qualifier="above_eta" if method=="Drop" else "compliant",**m))
        saved["known_value_balanced_"+method]={"counts":counts,"policy":p,"joint":J}
    # The count statistic alone is sufficient for these reported attack metrics.
    eps=np.arange(.5,1.50000001,.25)
    for length in [300,1500]:
        pmf=np.array([.5*binom.pmf(np.arange(length+1),length-1,1/(1+np.exp(e)))+
                      .5*binom.pmf(np.arange(length+1)-1,length-1,1/(1+np.exp(e))) for e in eps])
        for prior_name,rho in [("uniform",np.ones(5)/5),("skewed70",np.array([.075,.075,.075,.075,.7]))]:
            J=rho[:,None]*pmf
            rows.append(dict(family="heterogeneous_OUE_count",scenario=f"L{length}_{prior_name}",
                             method="count_MAP",privacy_qualifier="diagnostic",**metric(J)))
            saved[f"OUE_{length}_{prior_name}"]={"eps":eps,"joint":J}
    # Reverse control: a uniform value distribution makes GRR output independent of tier.
    d0=32;rho=np.array([.1,.1,.1,.7]);eps0=np.array([.5,.75,1.,1.5])
    Q=np.array([(np.ones((d0,d0))+(np.exp(e)-1)*np.eye(d0))/(np.exp(e)+d0-1) for e in eps0])
    J=rho[:,None]*Q.mean(axis=1)
    rows.append(dict(family="heterogeneous_GRR",scenario="uniform_values_skewed_prior",
                     method="full_output_MAP",privacy_qualifier="reverse_control",**metric(J)))
    # Maximize the positive-rate difference between two fixed-share populations.
    A=np.array([[.6,.4,.8,.2],[.4,.6,.2,.8]])
    H=np.array([[1,1,0,0],[0,0,1,1]],dtype=float)
    W=np.array([0,1,0,1],dtype=float)
    E=np.block([[A,-A],[H,np.zeros_like(H)],[np.zeros_like(H),H]])
    rhs=np.r_[np.zeros(2),[.5,.5],[.5,.5]]
    sol=linprog(np.r_[-W,W],A_eq=E,b_eq=rhs,bounds=(0,None),method="highs")
    assert sol.success,sol.message
    f,g=sol.x[:4],sol.x[4:]
    residual=float(np.max(np.abs(E@sol.x-rhs)))
    gap=float(W@(f-g));assert abs(gap-1/3)<1e-10 and residual<1e-10
    F=f.reshape(2,2).sum(axis=0);G=g.reshape(2,2).sum(axis=0)
    lp=dict(A=A,H=H,workload=W,population_f=f,population_g=g,
            reports_f=A@f,reports_g=A@g,histogram_f=F,histogram_g=G,
            positive_rate_gap=gap,query_mse_lower_bound=gap**2/4,
            histogram_mse_lower_bound=float(np.sum((F-G)**2)/4),
            equality_residual=residual,status=sol.message)
    write_json(OUT/"inference.json",rows);write_json(OUT/"identifiability.json",lp)
    arrays={}
    metadata={}
    for key,val in saved.items():
        arrays[key+"_joint"]=val["joint"]
        metadata[key]={k:v for k,v in val.items() if k!="joint"}
    np.savez_compressed(OUT/"exact_joint_probabilities.npz",**arrays)
    write_json(OUT/"channels_and_populations.json",metadata)
    flat=[]
    for r in rows:
        flat.append({k:(json.dumps(v) if isinstance(v,list) else v) for k,v in r.items()})
    with (OUT/"inference.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    by={(r["scenario"],r["method"]):r for r in rows if r["family"]=="field_full_transcript"}
    sources=[Path(__file__),ROOT/"src/channel.py",ROOT/"src/protocol.py",ROOT/"src/empirical.py"]
    write_json(OUT/"complete.json",dict(state="completed",cases=len(rows),source_sha={
        str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.is_file()},
        python=sys.version))
    print(json.dumps({"state":"completed","cases":len(rows),"query_gap":gap,"residual":residual}))
if __name__=="__main__":
    main()
