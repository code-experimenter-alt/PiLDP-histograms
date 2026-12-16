"""Independent-message simulation on fixed tables. No budget labels in the private decoder."""
import sys,csv,io,zipfile,time,math
from pathlib import Path
import numpy as np
from channel import solve,verify,common
from protocol import report,aggregate,slow,redacted,mul
from scipy.stats import t as student
E=(.5,2.);ETA=.75

def tables():
    with zipfile.ZipFile('data/adult.zip') as z:
        x=[]
        for file in ('adult.data','adult.test'):
            for l in z.read(file).decode('ascii').splitlines():
                if not l.strip() or l.startswith('|'):continue
                r=[a.strip().rstrip('.') for a in l.split(',')]
                assert len(r)==15 and r[-1] in ('<=50K','>50K')
                x.append(2*(int(r[4])-1)+int(r[-1]=='>50K'))
        x=np.array(x); assert len(x)==48842
        yield 'Adult',x,32,x%2==1,np.arange(32)%2==1
    with zipfile.ZipFile('data/car.zip') as z:
        x=np.array([['unacc','acc','good','vgood'].index(r.split(',')[-1])
                    for r in z.read('car.data').decode().splitlines() if r.strip()])
        assert len(x)==1728
        yield 'Car',x,4,x>=2,np.arange(4)>=2
    d=128
    x=np.random.default_rng(202614).choice(d,30000,p=(lambda s:s/s.sum())(np.arange(1,d+1)**(-1.15)))
    yield 'Zipf',x,d,x>=32,np.arange(d)>=32

def prior_map(p,d,counts):
    """Exact MAP accuracies under an empirical joint population, all public rows."""
    P=mul(d); A=np.arange(d)
    tier=0.;query=0.
    for k,v,w,lam in zip(p['k'],p['v'],p['w'],p['lam']):
        for row in P:
            mask=(row[:,None]^A[None,:])<k
            Q=lam*(w[:,None,None]+(v-w)[:,None,None]*mask)/(d*(d-1))
            tier+=(Q*counts[:,:,None]).sum(axis=1).max(axis=0).sum()
            query+=(Q*counts[:,:,None]).sum(axis=0).max(axis=0).sum()
    return tier,query

def capped(d,eps,eta,k):
    # Both inclusion and exclusion log ratios are monotone in upper epsilon.
    left,right=eps
    for _ in range(64):
        h=(left+right)/2
        p,_=redacted(d,(eps[0],h),np.array([.5,.5]),k)
        if max(np.ptp(np.log(p[key])) for key in ['v','w'])<=eta: left=h
        else: right=h
    return (eps[0],left)

def run(folder,reps):
    out=Path(folder);out.mkdir(exist_ok=True,parents=True)
    with (out/'replicates.csv').open('x') as raw,(out/'summary.csv').open('x') as tablesum,(out/'leakage.csv').open('x') as leak:
        a,b,c=[csv.writer(f) for f in (raw,tablesum,leak)]
        a.writerow('dataset setting method seed l2 query_sq total_s'.split())
        b.writerow('dataset setting method n d high reps pred_l2 mean_l2 ci95 query_rmse bias_l2sq seconds'.split())
        c.writerow('dataset setting method mode_prior tier_map value_prior value_map'.split())
        for data_id,(name,x,d,flag,q) in enumerate(tables()):
            n=len(x);freq=np.bincount(x,minlength=d)/n;mul(d)
            design=solve(d,E,ETA,(.3,.7));verify(design,d,E,ETA)
            lo,hi=[common(d,e) for e in E]
            for s_id,(scenario,rate,shift) in enumerate([('random',.7,0),('correlated',.7,-1.2),('shift',.2,-1.2)]):
                noise=np.random.default_rng(4541+data_id).logistic(size=n)
                order=np.argsort(noise+shift*flag)
                i=np.zeros(n,int);i[order[-round(rate*n):]]=1
                counts=np.bincount(d*i+x,minlength=d*2).reshape(2,d)/n
                rho=counts.sum(axis=1)
                audit=solve(d,E,ETA,(.9,.1))
                methods=[('Common',lo),('Hidden',design),('Redacted',None),('Oracle',None),('Cautious',audit),
                         ('CapDrop',None),('Cap70',None)]
                for m_id,(key,p) in enumerate(methods):
                    biased=key in ('Redacted','CapDrop','Cap70')
                    if biased:
                        k=lo['k'][0]
                        budgets=E if key=='Redacted' else capped(d,E,ETA,k)
                        assumed=np.array([.3,.7]) if key=='Cap70' else rho
                        p,g=redacted(d,budgets,assumed,k)
                        if key!='Redacted':
                            assert max(np.ptp(np.log(p[v])) for v in ['v','w'])<=ETA+1e-12
                            assert np.all(np.abs(np.log(p['v']/p['w']))<=np.array(E)+1e-12)
                        ratios=g/(g@assumed)
                        bias=(ratios-1)@(counts-rho[:,None]/d)
                        var=p['amp'][0]**2-(1-1/d)*(rho@(ratios**2))
                    if p is not None and d<=32:
                        am,ax=prior_map(p,d,counts)
                        c.writerow([name,scenario,key,rho.max(),am,freq.max(),ax])
                    if biased:
                        bias2=bias@bias;pred=var/n+bias2
                    else:
                        bias2=0.;pred=(rho@p['risk'] if p is not None else rho@[lo['risk'][0],hi['risk'][0]])/n
                    vals=[];qs=[];times=[]
                    for j in range(reps):
                        seed=61700000+data_id*1000000+s_id*100000+m_id*10000+j
                        rng=np.random.default_rng(seed);start=time.perf_counter()
                        if key=='Oracle':
                            est=sum(rho[h]*aggregate(pp,d,report(pp,x[i==h],i[i==h],d,rng)) for h,pp in enumerate((lo,hi)))
                        else:est=aggregate(p,d,report(p,x,i,d,rng))
                        dt=time.perf_counter()-start
                        assert abs(est.sum()-1)<1e-8
                        v=est-freq
                        vals.append(v@v);qs.append((v@q)**2);times.append(dt)
                        a.writerow([name,scenario,key,seed,vals[-1],qs[-1],dt])
                    m=np.mean(vals);ci=student.ppf(.975,reps-1)*np.std(vals,ddof=1)/np.sqrt(reps)
                    b.writerow([name,scenario,key,n,d,rho[1],reps,pred,m,ci,np.sqrt(np.mean(qs)),bias2,np.median(times)])
                print(name,scenario,flush=True);tablesum.flush();raw.flush();leak.flush()
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
