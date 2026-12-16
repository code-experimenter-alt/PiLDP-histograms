"""Shared-field compression and analytic long-tail stress tests."""
import csv,math,sys
import numpy as np
from pathlib import Path
from channel import solve,common,verify
from empirical import E, ETA, capped
from protocol import mul, redacted,report,aggregate

def alphabet(p,d):
    # k is a multiple of the largest power of 2 dividing k.
    step=np.gcd(p['k'],d)
    slots=d//step
    first=np.r_[0,np.cumsum(slots)]
    return step,first
def pack(p,d,msg):
    a,t,j=msg
    step,first=alphabet(p,d)
    return a,first[t]+j//step[t]
def unpack(p,d,msg):
    a,num=msg
    step,first=alphabet(p,d)
    t=np.searchsorted(first,num,side='right')-1
    return a,t,(num-first[t])*step[t]
def check(p,d):
    rng=np.random.default_rng(106+d)
    x=rng.integers(d,size=8192); i=rng.integers(2,size=len(x))
    msg=report(p,x,i,d,rng); short=pack(p,d,msg)
    back=unpack(p,d,short)
    assert np.array_equal(back[1],msg[1])
    assert np.allclose(aggregate(p,d,msg),aggregate(p,d,back),rtol=0.,atol=1e-10)
    for j,k in enumerate(p['k']):
        step=math.gcd(int(k),d)
        # For any value y, all offsets within a bin give the same membership.
        y=np.arange(d)
        for m in range(int(np.log2(step))):
            assert np.array_equal((y^(1<<m))<k,y<k)
def run(out):
    rho=np.array([.3,.7])
    with (out/'bits.csv').open('x') as f:
        w=csv.writer(f)
        w.writerow('d stride labels symbols bits risk fullsize_risk common common1bit lower1bit'.split())
        for d in [4,32,128,1024]:
            ref=solve(d,E,ETA,rho)
            bitrad=(d-1)**2/(d*np.tanh(.25)**2)
            s=2*np.sinh(ETA/2)
            # One-bit second moment is bounded on average over outputs.
            # Use w >= 1-pi+pi exp(-eta); the general bound uses max column norm.
            cd=1-1/d
            commonrad=common(d,.5)['risk'][0]+cd
            lower1=max(bitrad*(.3+.7*np.exp(-ETA)),
                       commonrad*(1-.7**2*s*s/(1+.7*s*s)),
                       .3*bitrad+.7*(d-1)**2/(d*np.tanh(1.)**2),
                       ref['lb']+cd)-cd
            for r in range(1,d.bit_length()):
                stride=d//2**r; p=solve(d,E,ETA,rho,divisor=stride)
                verify(p,d,E,ETA); check(p,d)
                step,first=alphabet(p,d)
                w.writerow([d,stride,len(step),first[-1],int(np.ceil(np.log2(first[-1]))),rho@p['risk'],
                            rho@ref['risk'],common(d,.5)['risk'][0],bitrad-(1-1/d),lower1])
    with (out/'tails.csv').open('x') as f:
        w=csv.writer(f)
        w.writerow('d n zipf_exponent logit_penalty high_share cap70_bias2 cap70_mse opt70_mse common_mse cross_n'.split())
        d=128;n=30000;flag=np.arange(d)>=32
        main=solve(d,E,ETA,rho);lo=common(d,.5);k=lo['k'][0]
        p,g=redacted(d,capped(d,E,ETA,k),rho,k);scale=g/(g@rho)
        for alpha in [0,.5,1.,1.15,1.5,2.]:
            x=np.random.default_rng(202614).choice(d,n,p=(lambda z:z/z.sum())(np.arange(1,d+1)**(-alpha)))
            scores=np.random.default_rng(4543).logistic(size=n)
            for shift in [0,.6,1.2,2.4]:
                order=np.argsort(scores-shift*flag[x])
                for q in [.2,.7]:
                    i=np.zeros(n,int);i[order[-round(q*n):]]=1
                    c=np.bincount(i*d+x,minlength=2*d).reshape(2,d)/n
                    mass=c.sum(axis=1)
                    bias=(scale-1)@(c-mass[:,None]/d);B=bias@bias
                    var=p['amp'][0]**2-(1-1/d)*(mass@(scale**2))
                    exact=mass@main['risk']
                    w.writerow([d,n,alpha,shift,q,B,B+var/n,exact/n,lo['risk'][0]/n,max(0.,(exact-var)/B) if B else ''])
if __name__=='__main__':run(Path(sys.argv[1]))
