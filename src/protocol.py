"""One report = (tier-private mode, masked offset) plus a fresh public field multiplier.
Reference codec for d=2^r; simulation PRNG, not for a production LDP client."""
import math
from functools import lru_cache
import numpy as np

POLY={1:0x3,2:0x7,3:0xb,4:0x13,5:0x25,6:0x43,7:0x83,8:0x11b,9:0x211,10:0x409}

@lru_cache(None)
def mul(d):
    r=d.bit_length()-1; assert d==2**r
    a=np.arange(1,d)[:,None]; x=np.arange(d)[None,:]
    P=np.zeros((d-1,d),dtype=int)
    for i in range(r):
        P^=np.where((x>>i)&1,a,0)
        a=a<<1; a=np.where(a>=d,a^POLY[r],a)
    assert (np.sort(P,axis=1)==np.arange(d)).all()
    assert (np.sort(P[:,1:],axis=0)==np.arange(1,d)[:,None]).all()
    return P

def report(p,x,i,d,rng):
    # Vectorization applies independent per-row local randomizers.
    k,v,w,lam=(p[j] for j in ('k','v','w','lam'))
    mass=(v*k[:,None]+w*(d-k[:,None]))/d
    cumulative=np.cumsum(lam[:,None]*mass,axis=0)
    cumulative/=cumulative[-1,:]
    a=rng.integers(0,d-1,size=len(x)) # public row index for nonzero multiplier a+1
    mode=(rng.random(len(x))[None,:]>cumulative[:,i]).sum(axis=0)
    h=k[mode]
    inside=rng.random(len(x)) < h*v[mode,i]/(d*mass[mode,i])
    z=rng.integers(np.where(inside,0,h),np.where(inside,h,d))
    return a,mode,z^mul(d)[a,x]

def aggregate(p,d,msg):
    """Dyadic decomposition of [0,k), prefix sums for XOR translates."""
    a,t,j=msg;n=len(j);P=mul(d)
    flat=np.bincount((t*(d-1)+a)*d+j,minlength=len(p['k'])*(d-1)*d)
    G=flat.reshape(-1,d-1,d)
    ans=np.zeros(d)
    for T,(k,b) in enumerate(zip(p['k'],p['amp'])):
        C=G[T]
        if not np.any(C):continue
        Y=np.cumsum(C,axis=1)
        U=np.column_stack((np.zeros(d-1,dtype=Y.dtype),Y))
        rows=np.arange(d-1)[:,None]; count=np.zeros(d,dtype=float);left=0
        for r in range(int(k).bit_length()-1,-1,-1):
            if k & (1<<r):
                L=((P^left)>>r)<<r
                count+=(U[rows,L+(1<<r)]-U[rows,L]).sum(axis=0)
                left+=1<<r
        ans+=b*(count-k*C.sum()/d)/np.sqrt(k*(d-k)/d)
    return ans/n+1/d

def slow(p,d,msg):
    a,t,j=msg;ans=np.full(d,1/d)
    for row,T,h in zip(a,t,j):
        k=p['k'][T]
        b=p['amp'][T];S=(mul(d)[row]^h)<k
        ans+=b*(S-k/d)/(len(a)*np.sqrt(k*(d-k)/d))
    return ans

def redacted(d,eps,prop,k):
    """Known proportions, untagged fixed-k exponential channels. Biased if correlated."""
    e=np.exp(eps)
    v=d*e/(d+k*(e-1));w=v/e
    g=(v-w)*np.sqrt(k*(d-k)/d)/(d-1)
    return dict(k=np.array([k]),lam=np.array([1.]),v=v[None,:],w=w[None,:],
                amp=np.array([1/(g@prop)])),g
