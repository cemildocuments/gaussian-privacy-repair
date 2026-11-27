#!/usr/bin/env python3
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[key]='1'
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from gaussian_audit import *
from run_experiments import FAMILIES
ROOT=Path(__file__).resolve().parent


def validation_trial(task):
    name,family,n,rep,seed,alpha=task
    threadpool_limits(1)
    V=workloads()[name];d,k=V.shape;R=covariance(family,d)
    rng=np.random.default_rng(seed);z=sample_noise(rng,n,R);g=rng.standard_normal((n,d))
    A,B,C=centered_moments(z,g)
    replay=repair_from_moments(A,B,C,V,n,alpha)
    values={'scalar':scalar_repair(A,V,n,alpha),'hybrid':hybrid_repair(A,V,n,alpha),'spectral':spectral_repair(A,V,n,alpha),'plugin':min_topup(A,V),'replay':replay['replay'],'bonferroni':replay['bonferroni'],'oracle':min_topup(R,V),'fallback':1.}
    return [dict(workload=name,family=family,n=n,rep=rep,seed=seed,alpha=alpha,d=d,k=k,method=m,tau=t,q_repaired=qmax(R+t*np.eye(d),V),unsafe=int(qmax(R+t*np.eye(d),V)>1+1e-8),trace_mse=float(np.trace(R)+d*t)) for m,t in values.items()]


def runtime_trials(reps):
    threadpool_limits(1);rows=[]
    for d,n in [(32,2048),(128,8192)]:
        V=np.eye(d);R=covariance('shared_0.5',d)
        for rep in range(reps+2):
            rng=np.random.default_rng(6060000+10000*d+rep)
            z=sample_noise(rng,n,R);g=rng.standard_normal((n,d))
            t=time.perf_counter();A,B,C=centered_moments(z,g);moment=time.perf_counter()-t
            t=time.perf_counter();S=np.cov(z,rowvar=False);covariance_seconds=time.perf_counter()-t
            calls={'scalar':lambda:scalar_repair(S,V,n,1e-6),'spectral':lambda:spectral_repair(S,V,n,1e-6),'hybrid':lambda:hybrid_repair(S,V,n,1e-6),'replay':lambda:repair_from_moments(A,B,C,V,n,1e-6)}
            for method in rng.permutation(list(calls)):
                fn=calls[method]
                t=time.perf_counter();fn();elapsed=time.perf_counter()-t
                if rep>=2:rows.append(dict(d=d,n=n,rep=rep-2,method=method,seconds=elapsed,preprocess_seconds=moment if method=='replay' else covariance_seconds,total_seconds=elapsed+(moment if method=='replay' else covariance_seconds),replay_moment_seconds=moment))
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=10);p.add_argument('--repetitions',type=int,default=500);p.add_argument('--output',type=Path,default=ROOT/'results');p.add_argument('--suite',choices=['validation','alpha','runtime','all'],default='all');args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    meta={}
    for suite in ['validation','alpha']:
        if args.suite not in [suite,'all']:continue
        tasks=[]
        if suite=='validation':
            for wi,w in enumerate(workloads()):
                for fi,f in enumerate(FAMILIES):
                    for ni,n in enumerate([128,512,2048]):
                        for rep in range(args.repetitions):tasks.append((w,f,n,rep,808000000+wi*10000000+fi*100000+ni*1000+rep,1e-6))
        else:
            for wi,w in enumerate(workloads()):
                for fi,f in enumerate(['safe','independent','shared_0.5','pairs_0.9']):
                    for ni,n in enumerate([512,2048]):
                        for ai,alpha in enumerate([1e-6,1e-8,1e-10,1e-12]):
                            for rep in range(200):tasks.append((w,f,n,rep,909000000+wi*10000000+fi*1000000+ni*100000+ai*1000+rep,alpha))
        start=time.perf_counter();rows=[];print(f'{suite}: {len(tasks)} trials',flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i,r in enumerate(pool.map(validation_trial,tasks,chunksize=10)):
                rows.extend(r)
                if (i+1)%10000==0:print(f'{suite}: {i+1}/{len(tasks)}',flush=True)
        pd.DataFrame(rows).to_csv(args.output/f'{suite}.csv',index=False,float_format='%.12g')
        meta[suite]={'trials':len(tasks),'seconds':time.perf_counter()-start}
    if args.suite in ['runtime','all']:
        pd.DataFrame(runtime_trials(50)).to_csv(args.output/'runtime.csv',index=False,float_format='%.12g')
    (args.output/'validation_metadata.json').write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)
if __name__=='__main__':main()
