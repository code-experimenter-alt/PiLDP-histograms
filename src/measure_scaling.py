"""Cold setup, warm encoding/aggregation, actual bit packing, and legacy comparison."""
import os
for _k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_k]="1"
import sys,json,time,math,csv,hashlib,subprocess,resource,argparse,platform
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
OUT=ROOT/"rerun/spectral/scaling"
def dump(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,indent=2,default=lambda a:a.tolist()))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def child(args):
    import numpy as np
    from channel import solve,verify,common
    from spectral import report_fast,aggregate_fast,prepare,clear_caches,cache_bytes,common_restricted,pack,unpack,bitpack,bitunpack
    d,n,method=args.d,args.n,args.method
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    t=time.perf_counter()
    if method=="Hidden5":
        p=solve(d,(.5,2.),.75,(.3,.7),divisor=max(1,d//8))
    else:p=common_restricted(d,.5,5)
    design_s=time.perf_counter()-t
    privacy,calibration=verify(p,d,(.5,2.),.75 if method=="Hidden5" else 0.)
    q=[d//math.gcd(int(k),d) for k in p["k"]]
    bits=math.ceil(math.log2(sum(q)))
    assert bits<=5,(method,d,q,bits)
    clear_caches();t=time.perf_counter();plan=prepare(p,d);setup_s=time.perf_counter()-t
    resident_bytes=int(cache_bytes(p,d))
    rows=[]
    for rep in range(args.reps):
        seed=202612140000+d*100+rep
        data=np.random.default_rng(seed)
        x=data.integers(0,d,size=n);tier=(data.random(n)<.7).astype(int)
        rng=np.random.default_rng(seed+1_000_000_000)
        t=time.perf_counter();msg=report_fast(p,x,tier,d,rng);enc=time.perf_counter()-t
        t=time.perf_counter();est=aggregate_fast(p,d,msg);agg=time.perf_counter()-t
        t=time.perf_counter();a,code=pack(p,d,msg);wire=bitpack(p,d,code);pack_s=time.perf_counter()-t
        assert len(wire)==(n*bits+7)//8,(len(wire),n,bits)
        t=time.perf_counter();recode=bitunpack(p,d,wire,n);unpack_s=time.perf_counter()-t
        assert np.array_equal(recode,code)
        assert abs(est.sum()-1)<1e-7 and np.isfinite(est).all()
        rows.append(dict(d=d,n=n,method=method,rep=rep,seed=seed,labels=len(q),bits=bits,q=max(q),
                         design_s=design_s,cold_setup_s=setup_s,encode_s=enc,aggregate_s=agg,
                         bitpack_s=pack_s,bitunpack_s=unpack_s,wire_bytes=len(wire),
                         cache_bytes=resident_bytes,sum_error=float(abs(est.sum()-1)),
                         privacy_loss=privacy,calibration_error=calibration,
                         low_risk=float(p["risk"][0]),high_risk=float(p["risk"][1]),
                         mixed_risk=float(np.array([.3,.7])@p["risk"]),
                         peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    ref=common(d,.5)
    refs={"unrestricted_common_risk":float(ref["risk"][0])}
    if d<=1024:
        up=solve(d,(.5,2.),.75,(.3,.7))
        refs["unrestricted_hidden_risk"]=float(np.array([.3,.7])@up["risk"])
    else:refs["unrestricted_hidden_risk"]=None
    legacy=[]
    if args.legacy:
        from protocol import mul,aggregate
        t=time.perf_counter();mul(d);legacy_setup=time.perf_counter()-t
        for rep in range(3):
            data=np.random.default_rng(20270000+d+n+rep)
            x=data.integers(d,size=n);tier=(data.random(n)<.7).astype(int)
            msg=report_fast(p,x,tier,d,data)
            t=time.perf_counter();old=aggregate(p,d,msg);old_s=time.perf_counter()-t
            t=time.perf_counter();new=aggregate_fast(p,d,msg);new_s=time.perf_counter()-t
            err=float(np.max(np.abs(old-new)));assert err<2e-9
            legacy.append(dict(d=d,n=n,method=method,rep=rep,legacy_setup_s=legacy_setup,
                old_aggregate_s=old_s,new_aggregate_s=new_s,max_abs_difference=err,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    obj={"config":{"d":d,"n":n,"method":method,"reps":args.reps},
         "source_sha":{str(x.relative_to(ROOT)):digest(x) for x in [Path(__file__),ROOT/"src/spectral.py",ROOT/"src/channel.py",ROOT/"src/protocol.py"]},
         "design":p,"q":q,"references":refs,"rows":rows,"legacy":legacy,
         "environment":{"python":sys.version,"platform":platform.platform(),"cpu":Path("/proc/cpuinfo").read_text().split("model name")[1].split("\n")[0].split(":")[-1].strip(),"threads":1},
         "state":"completed"}
    dump(out/"result.json",obj)
    print(json.dumps({"case":out.name,"state":"completed","bits":bits,"q":max(q),"rss_kib":rows[-1]["peak_rss_kib"]}),flush=True)
def main(args):
    OUT.mkdir(parents=True,exist_ok=True)
    ds=[256,1024,4096,16384,65536] if not args.smoke else [256]
    ns=[10000,100000,1000000] if not args.smoke else [1000]
    reps=args.reps if not args.smoke else 1
    start=time.time();cases=[];failed=[]
    for d in ds:
        for n in ns:
            for method in ["Common5","Hidden5"]:
                name=f"d{d}_n{n}_{method}";out=OUT/name;result=out/"result.json"
                fingerprint={str(x.relative_to(ROOT)):digest(x) for x in [Path(__file__),ROOT/"src/spectral.py",ROOT/"src/channel.py",ROOT/"src/protocol.py"]}
                if result.exists():
                    obj=json.loads(result.read_text())
                    if obj.get("state")=="completed" and obj.get("source_sha")==fingerprint and obj["config"]["reps"]==reps:
                        cases.append(obj);continue
                    raise RuntimeError("Existing result has different source/config: "+str(result))
                if time.time()-start>1500:
                    failed.append({"case":name,"error":"batch time budget reached"});continue
                out.mkdir(parents=True,exist_ok=True)
                cmd=[sys.executable,str(Path(__file__)),"--child","--d",str(d),"--n",str(n),"--method",method,"--output",str(out),"--reps",str(reps)]
                if not args.smoke and d<=1024 and n>=100000:cmd.append("--legacy")
                with (out/"stdout.log").open("w") as so,(out/"stderr.log").open("w") as se:
                    try:
                        p=subprocess.run(cmd,cwd=ROOT,stdout=so,stderr=se,timeout=240)
                        rc=p.returncode
                    except subprocess.TimeoutExpired:rc=124
                if rc==0 and result.exists():cases.append(json.loads(result.read_text()))
                else:failed.append({"case":name,"exit_code":rc,"stderr":(out/"stderr.log").read_text()[-2000:]})
                dump(OUT/"progress.json",{"completed":len(cases),"failed":failed,"expected":len(ds)*len(ns)*2})
                print(json.dumps({"case":name,"exit_code":rc,"completed":len(cases)}),flush=True)
    for key,file in [("rows","timing.csv"),("legacy","legacy.csv")]:
        rows=[row for obj in cases for row in obj[key]]
        if rows:
            with (OUT/file).open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (OUT/"designs.jsonl").open("w") as f:
        for obj in cases:f.write(json.dumps({k:obj[k] for k in ["config","source_sha","design","q","references","environment"]})+"\n")
    dump(OUT/"complete.json",{"state":"completed" if not failed else "partial","cases":len(cases),"failed":failed,
         "elapsed_s":time.time()-start,"command":sys.argv})
    (OUT/"README.md").write_text("# Scaling study\n\nRun from revision root: python3 src/measure_scaling.py --reps 5\n\nAll cases use separate processes and one BLAS thread. Setup excludes input generation. RSS is Linux KiB and includes Python, solver, data, encoder, decoder and wire serialization; cache_bytes separately counts actual spectral numpy buffers. Five-bit bytes exclude the shared public multiplier; bit packing is real, with final-byte padding. Legacy comparisons use identical messages and same restricted designs. Unrestricted references beyond d=1024 are not computed for Hidden. Exact model/source hashes and policies are retained per case. No inference is made about network/deployment latency.\n")
    if failed:raise SystemExit(1)
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--child",action="store_true");ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--legacy",action="store_true");ap.add_argument("--d",type=int);ap.add_argument("--n",type=int)
    ap.add_argument("--method");ap.add_argument("--output");ap.add_argument("--reps",type=int,default=5)
    args=ap.parse_args()
    if args.child:child(args)
    else:main(args)
