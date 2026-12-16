import numpy as np, csv, time, json, sys
from pathlib import Path
from channel import solve,common,uniform_bound,verify
def arrays(x):return x.tolist() if hasattr(x,'tolist') else float(x)
def grid(folder):
    out=Path(folder); out.mkdir(exist_ok=True,parents=True)
    with (out/'grid.csv').open('x') as f,(out/'designs.jsonl').open('x') as jf:
        log=csv.writer(f)
        log.writerow('d low high design_high eta common known_oracle lowrisk highrisk objective relative_gain actual_eta moment_residual dual_gap support_bits labels candidates offline_sec breakpoint'.split())
        for d in [2,3,4,5,8,16,32,64,128,300,1024]:
            for eps in ([(.5,2.),(.25,1.),(1.,2.),(.5,1.)] if d in [4,32,300] else [(.5,2.)]):
                base,hi=[uniform_bound(d,e)[-1] for e in eps]
                for mass in ([.1,.3,.5,.7,.9] if d in [4,32,300] else [.7]):
                    rho=np.array([1-mass,mass])
                    for eta in [0,.1,.25,.5,.75,1.,1.5,2.,3.]:
                        start=time.perf_counter()
                        p=solve(d,eps,eta,rho)
                        T=time.perf_counter()-start
                        seen,err=verify(p,d,eps,eta); risk=p['risk'];obj=rho@risk
                        assert obj<=base*1.00001 and obj>=(rho@[base,hi])*.99999
                        threshold=(risk[0]-base)/(risk[0]-risk[1]) if abs(risk[0]-risk[1])>1e-8 else None
                        log.writerow([d,*eps,mass,eta,base,rho@[base,hi],*risk,obj,1-obj/base,seen,err,p['gap'],int(np.ceil(np.log2(d*len(p['lam'])))),len(p['lam']),p['orbits'],T,threshold])
                        print(json.dumps(dict(d=d,eps=eps,mass=mass,eta=eta,p=p),default=arrays),file=jf)
            print("grid completed",d,flush=True)
    with (out/'full.csv').open('x') as f:
        log=csv.writer(f);log.writerow(['d','eps','prior','eta','full','full_lb','two','two_lb','full_orbits','two_orbits','excess'])
        for d in [2,3,4,5]:
            for eps,rho in [((.5,2.),(.3,.7)),((.2,1.2),(.7,.3)),((1.,3.),(.5,.5)),((.4,.9,1.8),(.2,.3,.5))]:
                if len(eps)==3 and d>3:continue
                for eta in [.15,.5,.75,1.,2.]:
                    p=solve(d,eps,eta,rho,True);q=solve(d,eps,eta,rho)
                    assert np.allclose(p['lam']@p['C'].mean(axis=2),1,atol=1e-7)
                    assert np.allclose(np.einsum('j,jid,jd->i',p['lam'],p['C'],p['decoder']),d-1,atol=1e-6)
                    assert np.max(np.ptp(np.log(p['C']),axis=1))<eta+1e-6
                    assert (np.ptp(np.log(p['C']),axis=2)<=np.asarray(eps)+1e-6).all()
                    verify(q,d,eps,eta)
                    pv,qv=rho@p['risk'],rho@q['risk']
                    log.writerow([d,str(eps),str(rho),eta,pv,p['lb'],qv,q['lb'],p['orbits'],q['orbits'],qv/pv-1])
            print("oracle completed",d,flush=True)
if __name__=='__main__': grid(sys.argv[1])
