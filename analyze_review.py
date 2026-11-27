#!/usr/bin/env python3
"""Numerical summaries for the independent review-stage validation suites.

Confidence intervals on paired benchmark means use fixed scenario strata.
Coverage intervals are exact Clopper-Pearson intervals within the fixed cells.
The rotated design's `condition` field is the pre-standardization spectrum
parameter, not the exact condition number of the final correlation matrix.
"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from scipy.stats import beta,binomtest
from scipy.special import log_ndtr
from gaussian_audit import mu_for_dp,epsilon_for_mu
ROOT=Path(__file__).resolve().parent
SCOPES={'all':None,'controls':['safe','independent'],'faults':['safe','independent']}


def scoped(frame,scope):
    if scope=='all':return frame
    control=frame.family.isin(['safe','independent'])
    return frame[control if scope=='controls' else ~control]


def interval(count,n,alpha=.05):
    return (0. if count==0 else float(beta.ppf(alpha/2,count,n-count+1)),
            1. if count==n else float(beta.isf(alpha/2,count+1,n-count)))


def stratified_se(values,levels):
    groups=values.groupby(level=levels)
    return float(np.sqrt(sum(v.var(ddof=1)/len(v) for _,v in groups))/groups.ngroups)


def summarize_methods(frame,scenarios,extra=None):
    rows=[]
    for key,part in frame.groupby((extra or [])+['method']):
        key=key if isinstance(key,tuple) else (key,)
        row=dict(zip((extra or [])+['method'],key))
        row.update(trials=len(part),unsafe_count=int(part.unsafe.sum()),unsafe_rate=float(part.unsafe.mean()),tau_mean=float(part.tau.mean()))
        means=part.set_index(scenarios+['rep'])
        row['tau_mc_se']=stratified_se(means.tau,list(range(len(scenarios))))
        if 'trace_mse' in part:
            row['trace_mse_mean']=float(part.trace_mse.mean())
            row['mse_per_coordinate_mean']=float((part.trace_mse/part.d).mean())
        if row['unsafe_count']==0:row['zero_event_upper95']=float(-np.expm1(np.log(.05)/len(part)))
        rows.append(row)
    return pd.DataFrame(rows)


def paired(frame,index,scenario_levels,new='hybrid',comparators=('spectral','old_hybrid')):
    p=frame.pivot(index=index,columns='method',values='tau');rows=[]
    for other in comparators:
        diff=p[new]-p[other]
        se=stratified_se(diff,scenario_levels)
        mean=float(diff.mean());baseline=float(p[other].mean());newmean=float(p[new].mean())
        rows.append(dict(method=new,comparator=other,trials=len(diff),new_mean=newmean,comparator_mean=baseline,mean_difference=mean,mc_se=se,ci95_low=mean-1.96*se,ci95_high=mean+1.96*se,relative_variance_reduction=1-newmean/baseline if baseline else np.nan))
    return pd.DataFrame(rows)


def severity(frame,inner_delta):
    mu0=mu_for_dp(1.,inner_delta);rows=[]
    for (n,method),part in frame.groupby(['n','method']):
        u=part[part.unsafe!=0]
        if len(u)==0:continue
        q=u.q_after.to_numpy();mu=mu0*np.sqrt(q)
        with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
            a=log_ndtr(mu/2-1/mu);b=1+log_ndtr(-mu/2-1/mu)
            delta=np.exp(a)*(-np.expm1(np.minimum(0.,b-a)))
        delta[np.isposinf(q)]=1.
        eps=np.array([epsilon_for_mu(x,inner_delta) for x in mu])
        row=dict(n=int(n),method=method,trials=len(part),unsafe_count=len(u),unsafe_rate=len(u)/len(part))
        for name,values in [('q',q),('delta_ratio',delta/inner_delta),('epsilon_required',eps)]:
            row[name+'_median']=float(np.median(values));row[name+'_p95']=float(np.quantile(values,.95));row[name+'_max']=float(np.max(values))
        rows.append(row)
    return pd.DataFrame(rows)


def run(results,output):
    results=Path(results);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    main=pd.read_csv(results/'review_main.csv')
    parts=[];comparisons=[];severities=[]
    inner=(1e-5-1e-6)/(1-1e-6)
    for scope in SCOPES:
        frame=scoped(main,scope)
        table=summarize_methods(frame,['workload','family'],['n']);table.insert(0,'scope',scope);parts.append(table)
        for n,part in frame.groupby('n'):
            p=paired(part,['workload','family','rep'],[0,1],comparators=('spectral','old_hybrid','global_scalar','norm_aware','oracle','fallback'))
            p.insert(0,'n',n);p.insert(0,'scope',scope);comparisons.append(p)
        s=severity(frame,inner)
        if len(s):s.insert(0,'scope',scope);severities.append(s)
    method=pd.concat(parts,ignore_index=True);method.to_csv(output/'review_method_summary.csv',index=False)
    pd.concat(comparisons,ignore_index=True).to_csv(output/'review_paired_comparisons.csv',index=False)
    pd.concat(severities,ignore_index=True).to_csv(output/'review_unsafe_severity.csv',index=False)
    main.groupby(['workload','family','n','method']).agg(trials=('unsafe','size'),tau_mean=('tau','mean'),tau_mc_se=('tau',lambda x:x.std(ddof=1)/np.sqrt(len(x))),unsafe_count=('unsafe','sum'),unsafe_rate=('unsafe','mean'),trace_mse_mean=('trace_mse','mean')).reset_index().to_csv(output/'review_configuration_summary.csv',index=False)

    rotated=pd.read_csv(results/'review_rotated.csv');rotated_summary=rotated.groupby(['d','k','n','condition','method']).agg(trials=('unsafe','size'),tau_mean=('tau','mean'),tau_mc_se=('tau',lambda x:x.std(ddof=1)/np.sqrt(len(x))),unsafe_count=('unsafe','sum'),unsafe_rate=('unsafe','mean'),trace_mse_mean=('trace_mse','mean')).reset_index()
    rotated_summary.rename(columns={'condition':'spectrum_parameter'}).to_csv(output/'review_rotated_summary.csv',index=False)
    rotcomp=[]
    for (d,k,n,c),part in rotated.groupby(['d','k','n','condition']):
        for new,others in [('norm_aware',('global_scalar',)),('hybrid',('spectral','old_hybrid'))]:
            # A single design cell: ordinary paired Monte Carlo variance includes
            # the randomly generated covariance/workload geometry.
            p=part.pivot(index='rep',columns='method',values='tau')
            for other in others:
                diff=p[new]-p[other];se=float(diff.std(ddof=1)/np.sqrt(len(diff)))
                rotcomp.append(dict(d=d,k=k,n=n,spectrum_parameter=c,method=new,comparator=other,trials=len(diff),new_mean=float(p[new].mean()),comparator_mean=float(p[other].mean()),mean_difference=float(diff.mean()),ci95_low=float(diff.mean()-1.96*se),ci95_high=float(diff.mean()+1.96*se),relative_variance_reduction=float(1-p[new].mean()/p[other].mean())))
    pd.DataFrame(rotcomp).to_csv(output/'review_rotated_comparisons.csv',index=False)

    allocation=pd.read_csv(results/'review_allocation.csv');ap=[];ac=[]
    for scope in SCOPES:
        frame=scoped(allocation,scope)
        table=summarize_methods(frame,['workload','family'],['n']);table.insert(0,'scope',scope);ap.append(table)
        for n,part in frame.groupby('n'):
            p=paired(part,['workload','family','rep'],[0,1],new='share_0.5',comparators=('share_0.1','share_0.9','norm_aware','spectral'))
            p.insert(0,'n',n);p.insert(0,'scope',scope);ac.append(p)
    pd.concat(ap,ignore_index=True).to_csv(output/'review_allocation_summary.csv',index=False)
    pd.concat(ac,ignore_index=True).to_csv(output/'review_allocation_comparisons.csv',index=False)

    cov=pd.read_csv(results/'review_repair_coverage.csv');cr=[]
    for (d,n),part in cov.groupby(['d','n']):
        count=int(part.unsafe.sum());N=len(part);lo,hi=interval(count,N)
        cr.append(dict(d=d,n=n,trials=N,failures=count,rate=count/N,ci95_low=lo,ci95_high=hi,nominal=.05,binomial_pvalue=float(binomtest(count,N,.05).pvalue)))
    count=int(cov.unsafe.sum());N=len(cov);lo,hi=interval(count,N)
    cr.append(dict(d='pooled',n='pooled',trials=N,failures=count,rate=count/N,ci95_low=lo,ci95_high=hi,nominal=.05,binomial_pvalue=float(binomtest(count,N,.05).pvalue)))
    pd.DataFrame(cr).to_csv(output/'review_repair_coverage_summary.csv',index=False)
    stats={
        'inner_delta':inner,
        'trial_counts':{'main':int(len(main)/main.method.nunique()),'rotated':int(len(rotated)/rotated.method.nunique()),'allocation':int(len(allocation)/allocation.method.nunique()),'repair_coverage':len(cov)},
        'main_hybrid_unsafe':int(main[main.method=='hybrid'].unsafe.sum()),
        'rotated_hybrid_unsafe':int(rotated[rotated.method=='hybrid'].unsafe.sum()),
        'main_plugin_unsafe':int(main[main.method=='plugin'].unsafe.sum()),
        'pooled_repair_coverage':cr[-1],
        'hybrid_spectral_percent_reductions':{},
        'norm_hybrid_vs_old_hybrid_percent_reductions':{},
    }
    for scope in SCOPES:
        table=method[method.scope==scope].pivot(index='n',columns='method',values='tau_mean')
        stats['hybrid_spectral_percent_reductions'][scope]={str(n):float(100*(1-row.hybrid/row.spectral)) for n,row in table.iterrows()}
        stats['norm_hybrid_vs_old_hybrid_percent_reductions'][scope]={str(n):float(100*(1-row.hybrid/row.old_hybrid)) for n,row in table.iterrows()}
    # Design-balanced rotated summary weights each d,n,spectrum cell equally.
    rs=rotated_summary.groupby('method').tau_mean.mean()
    stats['rotated_overall']={'norm_aware_mean':float(rs.norm_aware),'global_scalar_mean':float(rs.global_scalar),'hybrid_mean':float(rs.hybrid),'spectral_mean':float(rs.spectral),'old_hybrid_mean':float(rs.old_hybrid),'norm_aware_reduction_percent':float(100*(1-rs.norm_aware/rs.global_scalar)),'hybrid_spectral_reduction_percent':float(100*(1-rs.hybrid/rs.spectral))}
    runtime_path=results/'review_runtime.csv'
    if runtime_path.exists():
        runtime=pd.read_csv(runtime_path)
        runtime.groupby(['d','n','method']).agg(
            timing_trials=('total_seconds','size'),
            decision_median_ms=('decision_seconds',lambda x:1000*x.median()),
            preprocessing_median_ms=('preprocess_seconds',lambda x:1000*x.median()),
            total_median_ms=('total_seconds',lambda x:1000*x.median()),
            total_q05_ms=('total_seconds',lambda x:1000*x.quantile(.05)),
            total_q95_ms=('total_seconds',lambda x:1000*x.quantile(.95)),
        ).reset_index().to_csv(output/'review_runtime_summary.csv',index=False)
    service_path=results/'service.csv'
    if service_path.exists():
        service=pd.read_csv(service_path)
        service.groupby(['mode','n']).agg(
            calibration_trials=('unsafe','size'),
            deployment_draws=('deployment_draws','sum'),
            tau_mean=('tau','mean'),oracle_tau=('oracle_tau','mean'),
            unsafe_count=('unsafe','sum'),q_after_max=('q_after','max'),
            delta_after_max=('delta_after','max'),
            mse_predicted_mean=('mse_predicted','mean'),
            mse_observed_mean=('mse_observed','mean'),
            mse_ratio_mean=('mse_ratio','mean'),
            mse_ratio_mc_se=('mse_ratio',lambda x:x.std(ddof=1)/np.sqrt(len(x))),
        ).reset_index().to_csv(output/'review_service_summary.csv',index=False)
        stats['service']={'calibration_trials':len(service),'deployment_draws':int(service.deployment_draws.sum()),'unsafe_count':int(service.unsafe.sum()),'mean_mse_ratio':float(service.mse_ratio.mean())}
    (output/'key_stats.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps(stats,indent=2))
    print('\nMain results:\n'+method.round(7).to_string(index=False))
    print('\nUnsafe severity:\n'+pd.concat(severities,ignore_index=True).round(7).to_string(index=False))
    print('\nAllocation:\n'+pd.concat(ap,ignore_index=True).round(7).to_string(index=False))
    return stats


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=ROOT/'results');p.add_argument('--output',type=Path,default=ROOT/'summaries');args=p.parse_args();run(args.results,args.output)
