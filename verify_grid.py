"""Independent checks of saved designs and complete messages."""
import csv, json, sys
from pathlib import Path

import numpy as np

base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'src'))
from protocol import aggregate,slow,mul
root=base/'results';T=root/'grid1'
def sample(x):return list(csv.DictReader((root/x).open()))
def read(p):return {k:np.asarray(v) for k,v in p.items()}
def exact(p,d,eps,eta):
    m=len(eps);w=p['w'];v=p['v'];k=p['k'];b=p['amp']
    mass=p['lam']
    pol=mul(d);u=np.full(d,1/d);mat=np.eye(d);signal=np.zeros((m,d,d));prob=np.zeros((m,d));loss=np.zeros((m,d))
    for a,row in enumerate(pol):
        for h in range(len(k)):
            S=((row[:,None]^np.arange(d))<k[h])
            Y=u+b[h]*(S.T-k[h]/d)/np.sqrt(k[h]*(d-k[h])/d)
            V=mass[h]*np.where(S[None,:,:],v[h,:,None,None],w[h,:,None,None])/d
            assert (np.ptp(np.log(V),axis=1)<=np.array(eps)[:,None]+1e-7).all()
            assert np.ptp(np.log(V),axis=0).max()<=eta+1e-7
            signal+=V@Y/(d-1);prob+=V.sum(2)/(d-1)
            loss+=(V*((Y**2).sum(1)+1-2*Y.T)).sum(2)/(d-1)
    assert abs(prob-1).max()<1e-7
    assert abs(signal-mat).max()<1e-7
    assert np.allclose(loss,p['risk'][:,None],rtol=1e-7)
    rng=np.random.default_rng(d)
    msg=(rng.integers(0,d-1,111),rng.integers(0,len(k),111),rng.integers(0,d,111))
    assert np.max(abs(aggregate(p,d,msg)-slow(p,d,msg)))<1e-9
    return abs(signal-mat).max()

def main():
    f=sample('grid1/grid.csv');o=sample('grid1/full.csv');r=sample('regret/robust.csv')
    assert len(f)==612 and len(o)==70 and len(r)==24
    errs=[];n=0
    for line,s in zip(open(T/'designs.jsonl'),f,strict=True):
        c=json.loads(line);p=read(c['p']);e=c['eps'];d=c['d'];q=c['mass']
        assert d==int(s['d'])
        assert abs(p['risk']@[1-q,q]-float(s['objective']))<1e-7
        # Recover the quantities from per-label probabilities, without optimization code.
        a=p['lam'][:,None]*p['v']*p['k'][:,None]/d
        b=p['lam'][:,None]*p['w']*(1-p['k'][:,None]/d)
        assert np.max(abs((a+b).sum(0)-1))<2e-7
        assert np.max(abs(np.log(p['v']/p['w']))-e)<2e-7
        for v in [p['v'],p['w']]:assert np.ptp(np.log(v),axis=1).max()<=c['eta']+1e-7
        if d in [2,4,8,16,32] and e==[.5,2.0] and q==.7:
            errs.append(exact(p,d,e,c['eta']))
        n+=1
    print("policies",n,"complete channel enumerations",len(errs),"max bias residual",max(errs))
    for line in open(root/'regret/robust.jsonl'):
        c=json.loads(line);d=c['d']
        if d<=32: exact(read(c['p']),d,[.5,2.],c['eta'])
    print("also checked 16 robust mixtures")
    print("max relative two-type excess in small grid",max(abs(float(a['excess'])) for a in o))
    print("max weight-regret bracket",max(float(a['upper'])-float(a['lower']) for a in r))
    cert=sample("certificate.csv")
    assert len(cert)==60 and all(-1e-8<float(x['relative_gap'])<1e-7 for x in cert)
    print("redundant-cap full cone comparisons",len(cert),"max rel. bracket",max(float(x['relative_gap']) for x in cert))
    print("all checks passed")
if __name__=='__main__':main()
