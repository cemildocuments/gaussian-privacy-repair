#!/usr/bin/env python3
"""Serial runtime study after corrected feasible-endpoint search and refinement."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[key]='1'
import argparse,time
from pathlib import Path
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from gaussian_audit import *
from review_methods import direction_norm_repair,norm_hybrid_repair
ROOT=Path(__file__).resolve().parent

def run():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'results');args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    threadpool_limits(1);rows=[]
    for d,n in [(32,2048),(128,8192)]:
        V=np.eye(d);R=covariance('shared_0.5',d)
        for rep in range(52):
            rng=np.random.default_rng(2500000000+d*10000+rep)
            z=sample_noise(rng,n,R);g=rng.standard_normal((n,d))
            t=time.perf_counter();S=np.cov(z,rowvar=False);covtime=time.perf_counter()-t
            t=time.perf_counter();A,B,C=centered_moments(z,g);momtime=time.perf_counter()-t
            fns={'global_scalar':lambda:scalar_repair(S,V,n,1e-6),'norm_aware':lambda:direction_norm_repair(S,V,n,1e-6),'spectral':lambda:spectral_repair(S,V,n,1e-6),'hybrid':lambda:norm_hybrid_repair(S,V,n,1e-6),'replay':lambda:repair_from_moments(A,B,C,V,n,1e-6)}
            for method in rng.permutation(list(fns)):
                t=time.perf_counter();fns[method]();elapsed=time.perf_counter()-t
                if rep>=2:rows.append(dict(d=d,n=n,rep=rep-2,method=method,decision_seconds=elapsed,preprocess_seconds=momtime if method=='replay' else covtime,total_seconds=elapsed+(momtime if method=='replay' else covtime)))
    data=pd.DataFrame(rows);data.to_csv(args.output/'review_runtime.csv',index=False,float_format='%.12g')
    print(data.groupby(['d','n','method']).total_seconds.median().mul(1000).to_string())
if __name__=='__main__':run()
