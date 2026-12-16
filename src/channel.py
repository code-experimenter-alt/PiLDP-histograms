"""Conic design for categorical hidden-tier frequency release.
Only use at d >= 2, epsilon positive, eta positive; for eta=0 use common().
Each prototype describes one complete output column plus its label.
"""
import itertools, math
from functools import lru_cache
import numpy as np
from scipy import sparse as sp
from scipy.spatial import HalfspaceIntersection
from scipy.optimize import linprog
import clarabel

def uniform_bound(d,e):
    h=np.exp(e)
    ks=np.arange(1,d)
    L=d*ks*(d-ks)*(h-1)**2/(d+ks*(h-1))**2
    idx=L.argmax()
    return int(ks[idx]),float(np.sqrt(L[idx])),float((d-1)**2/L[idx]-1+1/d)

@lru_cache(None)
def rays(d,eps,eta):
    """One representative of every permutation orbit, via polar halfspaces."""
    m=len(eps)
    if d*m>12 or eta<=0 or min(eps)<=0: raise ValueError("small-d oracle only")
    n=d*m
    I=np.eye(n)
    rows=[]
    for a,b in itertools.permutations(range(n),2):
        i,x=divmod(a,d); j,y=divmod(b,d)
        if i==j or x==y: rows.append(I[a]-np.exp(eps[i] if i==j else eta)*I[b])
    M=np.array(rows)
    # sum c=n, last coordinate = n - sum(first n-1)
    H=np.c_[M[:,:-1]-M[:,[-1]],n*M[:,-1]]
    v=HalfspaceIntersection(H,np.ones(n-1)).intersections
    out={}
    for y in v:
        C=np.r_[y,n-sum(y)].reshape(m,d)
        assert C.min()>0 and (M@C.ravel()).max()<1e-6
        idx=sorted(range(d),key=lambda k:tuple(C[:,k].round(9)))
        D=C[:,idx]
        out[tuple(D.round(8).ravel())]=D
    return np.array(list(out.values()))

def common(d,e,m=2):
    k,l,r=uniform_bound(d,e)
    v=d*np.exp(e)/(d+k*np.expm1(e)); w=v/np.exp(e)
    return dict(k=np.array([k]),v=np.full((1,m),v),w=np.full((1,m),w),lam=np.array([1.]),
                amp=np.array([(d-1)/l]),risk=np.full(m,r),lb=r,orbits=1,gap=0.)

def solve(d,eps,eta,prior,full=False,divisor=1):
    """Risk-optimal design in either the full orbit or two-column subclass.
    prior is a design weight vector, never an input to the decoder.
    """
    eps=tuple(eps); m=len(eps); rho=np.asarray(prior)
    assert rho.min()>=0 and abs(rho.sum()-1)<1e-9
    if eta==0: return common(d,min(eps),m)
    _,l,_=uniform_bound(d,min(eps)); R=(d-1)/l
    if full:
        C=rays(d,eps,eta)
        C=C/(C.mean(axis=2)@rho)[:,None,None]
        a=C.mean(axis=2); B=(C-a[:,:,None])/l
    else:
        C=rays(2,eps,eta)
        assert divisor>=1 and d%divisor==0 and divisor<d
        options=np.arange(divisor,d,divisor)
        ks=np.repeat(options,len(C))
        V,W=np.tile(C[:,:,0],(len(options),1)),np.tile(C[:,:,1],(len(options),1))
        av=(ks[:,None]*V+(d-ks[:,None])*W)/d
        z=(av@rho)[:,None]; V/=z; W/=z
        a=av/z
        B=((V-W)*np.sqrt(ks*(d-ks)/d)[:,None]/l)[:,:,None]
    # rows j, vectors b_j; lambda, b and perspective t co-located per orbit
    J,m,s=B.shape; width=s+2; n=J*width
    E=np.zeros((2*m,n))
    E[:m,::width]=a.T
    for h in range(s): E[m:,1+h::width]=B[:,:,h].T
    # SOC (lambda+t, lambda-t, 2b) in Q
    F=np.zeros((width,width))
    F[0,0]=F[0,-1]=F[1,0]=1.;F[1,-1]=-1.;F[2:,1:-1]=2*np.eye(s)
    A=sp.vstack([sp.csc_matrix(E),-sp.kron(sp.eye(J),F)],format='csc')
    cost=np.zeros(n);cost[width-1::width]=1.
    opts=clarabel.DefaultSettings(); opts.verbose=False;opts.max_iter=250
    opts.tol_gap_abs=opts.tol_gap_rel=opts.tol_feas=2e-10
    cones=[clarabel.ZeroConeT(2*m)]+[clarabel.SecondOrderConeT(width) for _ in range(J)]
    sol=clarabel.DefaultSolver(sp.csc_matrix((n,n)),cost,A,np.r_[np.ones(2*m),np.zeros(n)],cones,opts).solve()
    if str(sol.status) not in ('Solved','AlmostSolved','InsufficientProgress'):raise RuntimeError(str(sol.status))
    z=np.array(sol.x).reshape(J,width)
    lam=z[:,0].copy()
    # Recover exactly normalized positive mixture via a basic LP with fixed amplitudes.
    U=z[:,1:-1]/np.maximum(lam[:,None],1e-14)
    T=np.c_[a,np.einsum('jms,js->jm',B,U)]
    lp=linprog((U**2).sum(1),A_eq=T.T,b_eq=np.ones(2*m),bounds=(0,None),method='highs',
               options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not lp.success: raise RuntimeError(lp.message)
    sel=np.where(lp.x>1e-12)[0]; lam=lp.x[sel]
    assert np.max(abs(T[sel].T@lam-1))<2e-7
    # Least-variance recalibration for this mixture. Each row is a tier.
    Bs=B[sel]; gram=np.einsum('j,jik,jhk->ih',lam,Bs,Bs)
    beta=np.linalg.pinv(gram,rcond=1.e-12)@np.ones(m)
    Usel=np.einsum('jim,i->jm',Bs,beta)
    moment=np.einsum('j,jim,jm->i',lam,Bs,Usel)
    if np.max(abs(moment-1))>1.e-8: Usel=U[sel]
    residual=np.max(abs(np.einsum('j,jim,jm->i',lam,Bs,Usel)-1))
    assert residual<2e-7
    risk=a[sel].T@(lam*(Usel**2).sum(1))*R**2-(d-1)/d
    # Dual lower bound, reduced by worst positive violation for numerical safety.
    y=-np.array(sol.z[:2*m]);alpha=y[:m];g=y[m:]/2
    viol=a@alpha+(np.einsum('jim,i->jm',B,g)**2).sum(axis=1)
    lb=(y.sum()-max(0.,viol.max())-1e-11)*R**2-(d-1)/d
    gap=(risk@rho-lb)/max(1.,risk@rho)
    if not (-1e-6<gap<3e-5):raise RuntimeError((sol.status,gap))
    ret=dict(lam=lam,risk=risk,orbits=J,gap=gap,lb=lb,dual=y,err=residual)
    if full: ret.update(C=C[sel],decoder=R*Usel)
    else: ret.update(k=ks[sel],v=V[sel],w=W[sel],amp=R*Usel[:,0])
    return ret

def verify(p,d,eps,eta):
    """Recompute ratios and moments from retained subset parameters."""
    k,v,w,lam,b=(p[j] for j in ('k','v','w','lam','amp'))
    s=np.sqrt(k*(d-k)/d)
    a=w+(v-w)*k[:,None]/d
    assert lam.min()>0 and v.min()>0 and w.min()>0
    data=np.max(abs(np.log(v/w)),axis=0)
    budget=max(np.ptp(np.log(v),axis=1).max(),np.ptp(np.log(w),axis=1).max())
    err=max(np.max(abs(a.T@lam-1)),np.max(abs((v-w).T@(lam*b*s)/(d-1)-1)))
    assert np.all(data<=np.array(eps)+1e-7) and budget<=eta+1e-7
    assert err<2e-7
    assert np.allclose(p['risk'],a.T@(lam*b*b)-(d-1)/d)
    return float(budget),float(err)
