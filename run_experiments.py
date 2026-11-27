#!/usr/bin/env python3
"""Run the specified Gaussian-transcript benchmark; output trial-level CSVs."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[key]='1'
import argparse, json, platform, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import chi2
from threadpoolctl import threadpool_limits
from gaussian_audit import *
ROOT=Path(__file__).resolve().parent
FAMILIES=['safe','independent','shared_0.5','shared_0.9','pairs_0.9','ar_0.8','alternating_0.9','shared_1.0']


def trial(task):
    name,family,n,rep,seed,alpha=task
    threadpool_limits(1)
    start=time.perf_counter()
    V=workloads()[name];d,k=V.shape;R=covariance(family,d)
    rng=np.random.default_rng(seed)
    z=sample_noise(rng,n,R);g=rng.standard_normal((n,d))
    A,B,C=centered_moments(z,g)
    result=repair_from_moments(A,B,C,V,n,alpha)
    methods={x:result[x] for x in ['replay','bonferroni']}
    methods.update(plugin=min_topup(A,V),spectral=spectral_repair(A,V,n,alpha),fallback=1.,oracle=min_topup(R,V))
    qtrue=qmax(R,V)
    lower,upper=audit_bounds(A,V,n,.05)
    rows=[]
    for method,tau in methods.items():
        qrepaired=qmax(R+tau*np.eye(d),V)
        rows.append(dict(workload=name,family=family,n=n,rep=rep,seed=seed,alpha=alpha,d=d,k=k,method=method,tau=tau,q_repaired=qrepaired,unsafe=bool(qrepaired>1+1e-8),trace_mse=float(np.trace(R)+d*tau),q_true=qtrue,q_diagonal=float(np.max(np.sum(V**2/np.diag(A)[:,None],axis=0))),audit_lower=lower,audit_upper=upper,upper_covers=bool(upper>=qtrue*(1-1e-9)),lower_covers=bool(lower<=qtrue*(1+1e-9)),seconds=time.perf_counter()-start))
    return rows


def coverage_trial(task):
    d,k,n,rep,seed,alpha=task
    threadpool_limits(1)
    rng=np.random.default_rng(seed)
    V=rng.standard_normal((d,k));V/=np.linalg.norm(V,axis=0)
    R=covariance('shared_0.5',d)
    # V fixed before calibration, although each replicate has its own workload.
    z=sample_noise(rng,n,R);z-=z.mean(axis=0)
    S=z.T@z/(n-1);q=qmax(R,V);qh=qmax(S,V)
    nu=n-1;df=n-d
    u=qh*chi2.isf(alpha,df)/nu
    ub=qh*chi2.isf(alpha/k,df)/nu
    l=qh*chi2.ppf(alpha/k,df)/nu
    return dict(d=d,k=k,n=n,rep=rep,seed=seed,q_true=q,q_plugin=qh,upper=u,upper_bonf=ub,lower=l,upper_fail=int(u<q),lower_fail=int(l>q),plugin_ratio=qh/q,upper_ratio=u/q,bonf_ratio=ub/q)


def misspec_trial(task):
    mode,n,rep,seed=task
    threadpool_limits(1)
    rng=np.random.default_rng(seed);d=16;V=np.eye(d)
    if mode=='gaussian':z=rng.standard_normal((n,d))*np.sqrt(1.5)
    elif mode=='spike_mixture':
        z=rng.standard_normal((n,d))*np.sqrt(1.5/.99)
        z[rng.random(n)<.01]=0
    elif mode=='dependent_reruns':
        innovation=rng.standard_normal((n,d))*np.sqrt(1.5)
        z=np.empty_like(innovation);z[0]=innovation[0]
        for i in range(1,n):z[i]=.95*z[i-1]+np.sqrt(1-.95**2)*innovation[i]
    else:raise ValueError(mode)
    S=np.cov(z,rowvar=False)
    lower,upper=audit_bounds(S,V,n,.05)
    # Mixture has an atom of mass .01; true DP delta >=.01 for any nonzero shift.
    return dict(mode=mode,n=n,rep=rep,seed=seed,upper=upper,certifies=int(upper<=1),covariance_upper_fail=int(upper<2/3),exact_zero_rows=int(np.sum(np.all(z==0,axis=1))))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=10);parser.add_argument('--repetitions',type=int,default=250);parser.add_argument('--coverage-repetitions',type=int,default=2000);parser.add_argument('--output',type=Path,default=ROOT/'results');parser.add_argument('--suite',choices=['main','coverage','misspec','all'],default='all')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    specs={}
    if args.suite in ['main','all']:
        tasks=[]
        for wi,w in enumerate(workloads()):
            for fi,f in enumerate(FAMILIES):
                for ni,n in enumerate([128,512,2048]):
                    for r in range(args.repetitions):
                        seed=2026112700+wi*10000000+fi*100000+ni*1000+r
                        tasks.append((w,f,n,r,seed,1e-6))
        specs['main']=(trial,tasks)
    if args.suite in ['coverage','all']:
        tasks=[]
        for di,d in enumerate([8,32,64]):
            for ki,k in enumerate([1,16,128]):
                for ni,n in enumerate([d+16,4*d,16*d]):
                    for r in range(args.coverage_repetitions):
                        tasks.append((d,k,n,r,404000000+di*10000000+ki*1000000+ni*10000+r,.05))
        specs['coverage']=(coverage_trial,tasks)
    if args.suite in ['misspec','all']:
        tasks=[(m,n,r,50500000+mi*1000000+ni*10000+r) for mi,m in enumerate(['gaussian','spike_mixture','dependent_reruns']) for ni,n in enumerate([128,512,2048]) for r in range(1000)]
        specs['misspec']=(misspec_trial,tasks)
    metadata=dict(started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),workers=args.workers,numpy=np.__version__,python=platform.python_version(),platform=platform.system(),arguments=vars(args).copy())
    metadata['arguments']['output']=str(args.output)
    for name,(fn,tasks) in specs.items():
        t=time.perf_counter();rows=[]
        print(f'{name}: {len(tasks)} independent trials',flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i,result in enumerate(pool.map(fn,tasks,chunksize=10)):
                if isinstance(result,list):rows.extend(result)
                else:rows.append(result)
                if (i+1)%1000==0: print(f'{name}: {i+1}/{len(tasks)} complete',flush=True)
        pd.DataFrame(rows).to_csv(args.output/f'{name}.csv',index=False,float_format='%.12g')
        metadata[name]=dict(trials=len(tasks),seconds=time.perf_counter()-t,rows=len(rows))
        (args.output/'run_metadata.json').write_text(json.dumps(metadata,indent=2))
        print(f'{name}: done in {metadata[name]["seconds"]:.1f}s',flush=True)
if __name__=='__main__':main()
