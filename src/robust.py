"""Minimax regret on an interval by supporting-line bisection and primal mixing."""
import csv,sys,json,time
from pathlib import Path
from channel import np, solve, verify, common, uniform_bound
from protocol import report,aggregate,slow,mul
def F(p,x):
    return np.array([1-x,x])@p['risk']
def mix(p,q,t):
    return dict(k=np.r_[p['k'],q['k']],v=np.vstack([p['v'],q['v']]),w=np.vstack([p['w'],q['w']]),
                amp=np.r_[p['amp'],q['amp']],lam=np.r_[p['lam']*t,q['lam']*(1-t)],risk=p['risk']*t+q['risk']*(1-t))
def robust(d,eps,eta,a=.1,b=.9,iterations=21):
    def design(x):return solve(d,eps,eta,(1-x,x))
    p,q=design(a),design(b);L,R=F(p,a),F(q,b);LL,RR=p['lb'],q['lb']
    def diff(x):return F(x,a)-L-F(x,b)+R
    def ub(x):return max(F(x,a)-LL,F(x,b)-RR)
    left,right=a,b;bound=0
    for _ in range(iterations):
        mid=(left+right)/2
        z=design(mid)
        bound=max(bound,z['lb']-(L*(b-mid)+R*(mid-a))/(b-a))
        if diff(z)<0: left,p=mid,z
        else:right,q=mid,z
    lst=[p,q]
    if diff(p)<0<diff(q):lst.append(mix(p,q,diff(q)/(diff(q)-diff(p))))
    res=min(lst,key=ub); verify(res,d,eps,eta)
    return res,mid,ub(res),bound,L,R,ub(design(.7)),ub(design((a+b)/2)),ub(common(d,eps[0]))
def local(d,e,p,eta):
    k,l,base=uniform_bound(d,e);R=(d-1)/l
    h=np.exp(e);coef=1+(h-1)*(d+k*(h-1))/(d*h)
    K=np.exp(eta-coef*eta**2);ss=(K-1)/np.sqrt(K)
    delta=R*p*ss/(1+p*ss**2)
    r2=R-ss*delta
    h2=1+d/(r2*np.sqrt(d*k*(d-k))/(d-1)-k)
    assert np.log(h2)<=2 and np.log(h2/h)+np.log(K)<=eta+1e-12
    s=2*np.sinh(eta/2)
    return (R*p*ss)**2/(1+p*ss*ss),(R*p*s)**2/(1+p*s*s),R*R*p*p*eta**2
def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with (out/'robust.csv').open('x') as f,(out/'robust.jsonl').open('x') as js:
        w=csv.writer(f)
        w.writerow('d eta pi_star upper lower Va Vb regret70 regret50 regretCommon labels lowrisk highrisk'.split())
        for d in [4,32,128]:
            for eta in [.05,.1,.25,.5,.75,1.,1.5,2.]:
                p,*vals=robust(d,(.5,2.),eta)
                w.writerow([d,eta,*vals,len(p['lam']),*p['risk']])
                js.write(json.dumps(dict(d=d,eta=eta,p=p),default=lambda x:x.tolist())+'\n')
            print("robust",d,flush=True)
    with (out/'local.csv').open('x') as f:
        w=csv.writer(f);w.writerow('d eta gain_feasible gain_upper leading'.split())
        for eta in [.1,.05,.02,.01,.005,.002,.001]:
            w.writerow([32,eta,*local(32,.5,.7,eta)])
    with (out/'timing.csv').open('x') as f:
        w=csv.writer(f);w.writerow('d n rep labels bits encoder_s aggregate_s'.split())
        for d in [4,32,128,256,1024]:
            mul(d)
            p=solve(d,(.5,2.),.75,(.3,.7))
            for n in [10000,100000,1000000]:
                for j in range(5):
                    rng=np.random.default_rng(400000+d*10+j+n)
                    x=rng.integers(d,size=n);i=(rng.random(n)<.7).astype(int)
                    t=time.perf_counter();m=report(p,x,i,d,rng);t1=time.perf_counter()
                    hist=aggregate(p,d,m);t2=time.perf_counter()
                    assert abs(hist.sum()-1)<1e-7
                    w.writerow([d,n,j,len(p['k']),int(np.ceil(np.log2(d*len(p['k'])))),t1-t,t2-t1])
            print('timing',d,flush=True)
if __name__=='__main__':run(sys.argv[1])
