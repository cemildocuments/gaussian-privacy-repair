#!/usr/bin/env python3
"""Generate numerical benchmark summaries and Monte Carlo uncertainty intervals."""
from pathlib import Path
import json, argparse
import numpy as np
import pandas as pd
from scipy.stats import beta, t
ROOT=Path(__file__).resolve().parent


def proportion_interval(count,n,level=.95):
    a=1-level
    return (0. if count==0 else beta.ppf(a/2,count,n-count+1),1. if count==n else beta.ppf(1-a/2,count+1,n-count))


def summarize(results=None,output=None):
    r=Path(results) if results else ROOT/'results'
    out=Path(output) if output else ROOT/'summaries';out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(r/'validation.csv')
    by=d.groupby(['n','method']).agg(tau_mean=('tau','mean'),tau_sd=('tau','std'),unsafe_count=('unsafe','sum'),trials=('unsafe','size'),mse_mean=('trace_mse','mean')).reset_index()
    # Independent scenario strata need not have identical failure probabilities.
    # Hoeffding intervals are valid for their average; zero-event tails use AM-GM.
    intervals=[]
    for x in by.itertuples():
        count,n=int(x.unsafe_count),int(x.trials)
        if count==0: intervals.append((0.,1-.025**(1/n)))
        else:
            error=np.sqrt(np.log(40.)/(2*n));phat=count/n
            intervals.append((max(0.,phat-error),min(1.,phat+error)))
    by['unsafe_low'],by['unsafe_high']=zip(*intervals)
    by.to_csv(out/'method_summary.csv',index=False)
    config=d.groupby(['workload','family','n','method']).agg(tau_mean=('tau','mean'),tau_sd=('tau','std'),unsafe_count=('unsafe','sum'),trials=('unsafe','size'),mse_mean=('trace_mse','mean')).reset_index()
    config.to_csv(out/'configuration_summary.csv',index=False)
    # Paired differences use seeds within configurations. Stratification keeps
    # fixed benchmark heterogeneity out of the Monte Carlo standard error.
    rows=[]
    for n in sorted(d.n.unique()):
        p=d[d.n==n].pivot(index=['workload','family','rep'],columns='method',values='tau')
        for comparator in ['spectral','scalar','replay','plugin','oracle','fallback']:
            diff=p['hybrid']-p[comparator]
            groups=diff.groupby(level=[0,1]);G=groups.ngroups
            se=np.sqrt(sum(x.var(ddof=1)/len(x) for _,x in groups))/G
            rows.append(dict(n=n,comparator=comparator,mean_difference=diff.mean(),monte_carlo_se=se,ci95_low=diff.mean()-1.96*se,ci95_high=diff.mean()+1.96*se))
    pd.DataFrame(rows).to_csv(out/'paired_comparisons.csv',index=False)
    cov=pd.read_csv(r/'coverage.csv')
    c=cov.groupby(['d','k','n']).agg(trials=('upper_fail','size'),upper_failures=('upper_fail','sum'),lower_failures=('lower_fail','sum'),upper_ratio=('upper_ratio','mean'),bonf_ratio=('bonf_ratio','mean')).reset_index()
    for which in ['upper','lower']:
        c[which+'_low'],c[which+'_high']=zip(*[proportion_interval(int(x[which+'_failures']),int(x.trials)) for _,x in c.iterrows()])
    c.to_csv(out/'coverage_summary.csv',index=False)
    mis=pd.read_csv(r/'misspec.csv').groupby(['mode','n']).agg(trials=('certifies','size'),certifies=('certifies','sum'),mean_zero_rows=('exact_zero_rows','mean')).reset_index()
    mis.to_csv(out/'assumption_summary.csv',index=False)
    a=pd.read_csv(r/'alpha.csv').groupby(['alpha','n','method']).agg(tau_mean=('tau','mean'),unsafe_count=('unsafe','sum'),trials=('unsafe','size')).reset_index()
    a.to_csv(out/'alpha_summary.csv',index=False)
    rt=pd.read_csv(r/'runtime.csv').groupby(['d','n','method']).agg(decision_median_ms=('seconds',lambda x:1000*x.median()),total_median_ms=('total_seconds',lambda x:1000*x.median()),total_q05_ms=('total_seconds',lambda x:1000*x.quantile(.05)),total_q95_ms=('total_seconds',lambda x:1000*x.quantile(.95))).reset_index()
    rt.to_csv(out/'runtime_summary.csv',index=False)
    stats=dict(validation_trials=int(d[d.method=='hybrid'].shape[0]),hybrid_unsafe=int(d[d.method=='hybrid'].unsafe.sum()),plugin_unsafe=int(d[d.method=='plugin'].unsafe.sum()),zero_event_one_sided_upper=float(1-.05**(1/len(d[d.method=='hybrid']))))
    (out/'key_statistics.json').write_text(json.dumps(stats,indent=2))
    print(by.round(5).to_string(index=False));print(pd.DataFrame(rows).round(6).to_string(index=False));print(rt.round(3).to_string(index=False));print(stats)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,default=ROOT/'results')
    parser.add_argument('--output',type=Path,default=ROOT/'summaries')
    args=parser.parse_args();summarize(args.results,args.output)
