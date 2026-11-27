#!/usr/bin/env python3
"""Matched finite-Wishart spectral/hybrid comparison using independent fixed seeds."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[key]='1'
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from gaussian_audit import workloads,covariance,sample_noise,centered_moments,min_topup,qmax
from review_methods import direction_norm_repair
from wishart_reference import load_factors
from run_experiments import FAMILIES
from analyze_review import scoped,summarize_methods,paired
ROOT=Path(__file__).resolve().parent

def trial(task):
    w,f,n,rep,seed,b_full,b_half=task
    threadpool_limits(1);V=workloads()[w];d,k=V.shape;R=covariance(f,d)
    rng=np.random.default_rng(seed);z=sample_noise(rng,n,R);g=rng.standard_normal((n,d));S,_,_=centered_moments(z,g)
    values={'finite_spectral':min_topup(S/b_full,V),'finite_hybrid':min(direction_norm_repair(S,V,n,5e-7),min_topup(S/b_half,V))}
    return [dict(workload=w,family=f,n=n,d=d,k=k,rep=rep,seed=seed,method=m,tau=t,q_after=qmax(R+t*np.eye(d),V),unsafe=int(qmax(R+t*np.eye(d),V)>1+1e-8),trace_mse=float(np.trace(R)+d*t)) for m,t in values.items()]

def summarize(results,output):
    base=pd.read_csv(results/'review_main.csv');reference=pd.read_csv(results/'review_wishart.csv')
    keys=['workload','family','n','rep','seed']
    basekeys=set(base[keys].itertuples(index=False,name=None));refkeys=set(reference[keys].itertuples(index=False,name=None))
    if basekeys!=refkeys:raise ValueError('Matched comparison requires the same trial keys and repetition count in review_main.csv and review_wishart.csv')
    data=pd.concat([base,reference],ignore_index=True)
    output.mkdir(parents=True,exist_ok=True);parts=[];pairs=[]
    for scope in ['all','controls','faults']:
        frame=scoped(data,scope);tab=summarize_methods(frame,['workload','family'],['n']);tab.insert(0,'scope',scope);parts.append(tab)
        for n,part in frame.groupby('n'):
            for new,others in [('finite_hybrid',('finite_spectral','hybrid','oracle')),('hybrid',('finite_spectral',))]:
                table=paired(part,['workload','family','rep'],[0,1],new=new,comparators=others);table.insert(0,'n',n);table.insert(0,'scope',scope);pairs.append(table)
    pd.concat(parts,ignore_index=True).to_csv(output/'wishart_method_summary.csv',index=False)
    pd.concat(pairs,ignore_index=True).to_csv(output/'wishart_paired_comparisons.csv',index=False)
    data.groupby(['workload','family','n','method']).agg(trials=('unsafe','size'),tau_mean=('tau','mean'),unsafe_count=('unsafe','sum'),trace_mse_mean=('trace_mse','mean')).reset_index().to_csv(output/'wishart_configuration_summary.csv',index=False)
    print(pd.concat(parts).query("scope == 'all' and method in ['hybrid','spectral','finite_hybrid','finite_spectral']").to_string(index=False))
    print(pd.concat(pairs).query("scope == 'faults' and method == 'finite_hybrid'").to_string(index=False))

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=10);p.add_argument('--repetitions',type=int,default=500);p.add_argument('--quantiles',type=Path,default=ROOT/'results/wishart_quantiles.csv');p.add_argument('--output',type=Path,default=ROOT/'results');p.add_argument('--summary-output',type=Path,default=ROOT/'summaries');p.add_argument('--summarize-only',action='store_true');args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if not args.summarize_only:
        factors=load_factors(args.quantiles);tasks=[]
        for wi,(w,V) in enumerate(workloads().items()):
            d=V.shape[0]
            for fi,f in enumerate(FAMILIES):
                for ni,n in enumerate([128,512,2048]):
                    for rep in range(args.repetitions):tasks.append((w,f,n,rep,2100000000+wi*10000000+fi*100000+ni*1000+rep,factors[d,n,1e-6],factors[d,n,5e-7]))
        rows=[];start=time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i,out in enumerate(pool.map(trial,tasks,chunksize=20)):
                rows.extend(out)
                if (i+1)%10000==0:print(i+1,'/',len(tasks),flush=True)
        pd.DataFrame(rows).to_csv(args.output/'review_wishart.csv',index=False,float_format='%.12g')
        (args.output/'review_wishart_metadata.json').write_text(json.dumps(dict(trials=len(tasks),seconds=time.perf_counter()-start,workers=args.workers,quantile_source=args.quantiles.name),indent=2)+'\n')
    if (args.output/'review_main.csv').exists():summarize(args.output,args.summary_output)
if __name__=='__main__':main()
