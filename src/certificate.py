"""Test a two-column dual on a complete generating set at redundant upper caps."""
import sys, csv, math, json
from pathlib import Path
import numpy as np
from channel import solve,uniform_bound
def counts(d):
    C=np.array([(i,j,k,d-i-j-k) for i in range(d+1)
                for j in range(d+1-i) for k in range(d+1-i-j)],dtype=float)
    assert len(C)==math.comb(d+3,3)
    return C
def check(d,p,eta,s):
    assert 0<eta and .5+2*eta<=2.
    K,h=np.exp(eta),np.exp(.5)
    C=np.array([[1,1/K],[1,K],[h,h/K],[h,h*K]])
    n=counts(d);a=n@C/d; rho=np.array([1-p,p])
    ell=uniform_bound(d,.5)[1];R=(d-1)/ell
    y=s['dual'];alpha=y[:2];gam=y[2:]/2
    # Directly center projections to avoid cancellation.
    B=C@gam
    norms=(n*(B[None,:]-(a@gam)[:,None])**2).sum(1)
    normalizer=a@rho
    viol=a@alpha/normalizer+norms/(ell*normalizer)**2
    idx=viol.argmax();delta=max(0.,viol[idx])+1e-11
    lb=R**2*(sum(y)-delta)-(d-1)/d
    ub=rho@s['risk']
    # Bound by the four corners at fixed first-row multiplicity if convex.
    corners=((n[:,0]*n[:,1]==0)&(n[:,2]*n[:,3]==0))
    coeff=p*(alpha[1]-delta*p)-d*(gam[1]/ell)**2
    if coeff>=0:
        assert np.max(viol[corners])<=delta and viol.max()<=delta
    return [d,p,eta,len(n),ub,lb,1-lb/ub,viol[idx],*n[idx].astype(int),*y,coeff]
if __name__=='__main__':
    out=Path(sys.argv[1])
    with (out/'certificate.csv').open('x') as fp:
        w=csv.writer(fp)
        w.writerow('d design_high eta generators primal full_lb relative_gap violation n00 n01 n10 n11 alpha0 alpha1 twice_gamma0 twice_gamma1 convex_coefficient'.split())
        for d in [4,32,128]:
            for p in [.1,.3,.5,.7,.9]:
                for eta in [.1,.25,.5,.75]:
                    s=solve(d,(.5,2.),eta,(1-p,p))
                    row=check(d,p,eta,s)
                    if d==32 and p==.7:print(row,flush=True)
                    w.writerow(row)
