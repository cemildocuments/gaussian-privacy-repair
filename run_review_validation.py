#!/usr/bin/env python3
"""Independent strict-review validation and out-of-design sensitivity analyses."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[key]='1'
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from scipy.stats import chi2
from threadpoolctl import threadpool_limits
from gaussian_audit import *
from review_methods import direction_norm_repair,norm_hybrid_repair
from run_experiments import FAMILIES
ROOT=Path(__file__).resolve().parent


def compare(S,V,R,n,alpha):
    values={'global_scalar':scalar_repair(S,V,n,alpha),
            'norm_aware':direction_norm_repair(S,V,n,alpha),
            'old_hybrid':hybrid_repair(S,V,n,alpha),
            'hybrid':norm_hybrid_repair(S,V,n,alpha),
            'spectral':spectral_repair(S,V,n,alpha),
            'plugin':min_topup(S,V),'oracle':min_topup(R,V),'fallback':1.}
    return values


def main_trial(task):
    workload,family,n,rep,seed=task
    threadpool_limits(1);V=workloads()[workload];d,k=V.shape;R=covariance(family,d)
    rng=np.random.default_rng(seed);z=sample_noise(rng,n,R);g=rng.standard_normal((n,d));S,B,C=centered_moments(z,g)
    values=compare(S,V,R,n,1e-6)
    values['replay']=repair_from_moments(S,B,C,V,n,1e-6)['replay']
    return [dict(workload=workload,family=family,n=n,d=d,k=k,rep=rep,seed=seed,method=m,tau=t,q_after=qmax(R+t*np.eye(d),V),unsafe=int(qmax(R+t*np.eye(d),V)>1+1e-8),trace_mse=float(np.trace(R)+d*t)) for m,t in values.items()]


def rotated_trial(task):
    d,n,condition,rep,seed=task
    threadpool_limits(1);rng=np.random.default_rng(seed);k=4*d
    # Geometry is generated before the calibration draw, independently of it.
    O,_=np.linalg.qr(rng.standard_normal((d,d)))
    ev=np.geomspace(1.,condition,d);R=(O*ev)@O.T
    scaling=np.sqrt(np.diag(R));R=R/scaling[:,None]/scaling[None,:]
    V=rng.standard_normal((d,k));V/=np.linalg.norm(V,axis=0)
    lengths=np.exp(rng.uniform(np.log(.05),0.,k));lengths[0]=1.;V*=lengths
    z=sample_noise(rng,n,R);S=np.cov(z,rowvar=False)
    values=compare(S,V,R,n,1e-6)
    return [dict(d=d,k=k,n=n,condition=condition,rep=rep,seed=seed,method=m,tau=t,q_after=qmax(R+t*np.eye(d),V),unsafe=int(qmax(R+t*np.eye(d),V)>1+1e-8),trace_mse=float(np.trace(R)+d*t)) for m,t in values.items()]


def allocation_trial(task):
    workload,family,n,rep,seed=task
    threadpool_limits(1);V=workloads()[workload];d,k=V.shape;R=covariance(family,d)
    rng=np.random.default_rng(seed);z=sample_noise(rng,n,R);S=np.cov(z,rowvar=False)
    values={'norm_aware':direction_norm_repair(S,V,n,1e-6),'spectral':spectral_repair(S,V,n,1e-6)}
    for share in [.1,.5,.9]:values[f'share_{share}']=norm_hybrid_repair(S,V,n,1e-6,share)
    return [dict(workload=workload,family=family,n=n,d=d,k=k,rep=rep,seed=seed,method=m,tau=t,q_after=qmax(R+t*np.eye(d),V),unsafe=int(qmax(R+t*np.eye(d),V)>1+1e-8)) for m,t in values.items()]


def repair_coverage_trial(task):
    d,n,rep,seed=task
    threadpool_limits(1);rng=np.random.default_rng(seed);V=np.eye(d)[:,:1];R=.5*np.eye(d)
    z=sample_noise(rng,n,R);S=np.cov(z,rowvar=False)
    t=direction_norm_repair(S,V,n,.05)
    return dict(d=d,n=n,rep=rep,seed=seed,tau=t,unsafe=int(qmax(R+t*np.eye(d),V)>1+1e-8))


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=10);p.add_argument('--suite',choices=['main','rotated','allocation','coverage','all'],default='all');p.add_argument('--repetitions',type=int,default=500);p.add_argument('--output',type=Path,default=ROOT/'results');args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    suites={}
    if args.suite in ['main','all']:
        suites['review_main']=(main_trial,[(w,f,n,rep,2100000000+wi*10000000+fi*100000+ni*1000+rep) for wi,w in enumerate(workloads()) for fi,f in enumerate(FAMILIES) for ni,n in enumerate([128,512,2048]) for rep in range(args.repetitions)])
    if args.suite in ['rotated','all']:
        suites['review_rotated']=(rotated_trial,[(d,n,c,rep,2200000000+di*10000000+ni*1000000+ci*10000+rep) for di,d in enumerate([16,32,64]) for ni,n in enumerate([4*d,16*d]) for ci,c in enumerate([10,100,10000]) for rep in range(200)])
    if args.suite in ['allocation','all']:
        suites['review_allocation']=(allocation_trial,[(w,f,n,rep,2300000000+wi*10000000+fi*100000+ni*1000+rep) for wi,w in enumerate(workloads()) for fi,f in enumerate(FAMILIES) for ni,n in enumerate([512,2048]) for rep in range(200)])
    if args.suite in ['coverage','all']:
        suites['review_repair_coverage']=(repair_coverage_trial,[(d,n,rep,2400000000+di*10000000+ni*100000+rep) for di,d in enumerate([8,32,64]) for ni,n in enumerate([d+16,4*d,16*d]) for rep in range(2000)])
    meta={}
    for name,(fn,tasks) in suites.items():
        start=time.perf_counter();rows=[];print(name,len(tasks),'trials',flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i,result in enumerate(pool.map(fn,tasks,chunksize=10)):
                rows.extend(result if isinstance(result,list) else [result])
                if (i+1)%5000==0:print(name,i+1,'/',len(tasks),flush=True)
        pd.DataFrame(rows).to_csv(args.output/f'{name}.csv',index=False,float_format='%.12g')
        meta[name]={'trials':len(tasks),'rows':len(rows),'seconds':time.perf_counter()-start}
        (args.output/'review_metadata.json').write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)
if __name__=='__main__':main()
