#!/usr/bin/env python3
"""End-to-end histogram release with deliberate Gaussian randomness faults."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[key]='1'
import argparse
import csv
import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import beta
from gaussian_audit import qmax, mu_for_dp, gaussian_delta, min_topup
from review_methods import norm_hybrid_repair as hybrid_repair

ROOT=Path(__file__).resolve().parent
D=16
EPSILON=1.
DELTA_TOTAL=1e-5
ALPHA=1e-6
DELTA_INNER=(DELTA_TOTAL-ALPHA)/(1-ALPHA)
MU=mu_for_dp(EPSILON,DELTA_INNER)
SIGMA=1/MU
MODES=['independent','shared_buffer','cloned_per_bin_rng']

def synthetic_records():
    weights=np.arange(1,D+1,dtype=float)
    return np.random.default_rng(110000003).choice(D,size=600,p=weights/weights.sum())

class HistogramService:
    """Each row is one complete release; both faults preserve marginal variance.

    The cloned branch deliberately gives every bin an identically seeded RNG.
    A vector batch advances those cloned streams together: its rows are iid
    and its columns are exact clones. No chosen covariance matrix is sampled.
    """
    def __init__(self,mode,seed):
        self.mode=mode
        self.rng=np.random.default_rng(seed)
    def release(self,records,size=1):
        counts=np.bincount(np.asarray(records,dtype=int),minlength=D)
        if self.mode=='independent':
            noise=self.rng.standard_normal((size,D))
        elif self.mode=='shared_buffer':
            # Fault injection: one standard normal buffer is broadcast to all bins.
            common=self.rng.standard_normal((size,1))
            noise=np.sqrt(.1)*self.rng.standard_normal((size,D))+np.sqrt(.9)*common
        elif self.mode=='cloned_per_bin_rng':
            # Fault injection: fresh seed is copied, instead of spawning bin streams.
            shared_seed=int(self.rng.integers(0,2**63-1))
            noise=np.column_stack([np.random.default_rng(shared_seed).standard_normal(size) for _ in range(D)])
        else:
            raise ValueError(self.mode)
        return counts[None,:]+SIGMA*noise


def known_covariance(mode):
    # Used exclusively for oracle evaluation, never for selecting a repair.
    if mode=='independent':return np.eye(D)
    if mode=='shared_buffer':return .1*np.eye(D)+.9*np.ones((D,D))
    if mode=='cloned_per_bin_rng':return np.ones((D,D))
    raise ValueError(mode)


def trial(task):
    mode,n,rep,seed,deploy_draws=task
    calibration_seed,service_seed,topup_seed=np.random.SeedSequence(seed).spawn(3)
    calibration=HistogramService(mode,calibration_seed).release([],n)
    estimated=np.cov(calibration,rowvar=False)/(SIGMA*SIGMA)
    tau=hybrid_repair(estimated,np.eye(D),n,ALPHA)
    records=synthetic_records()
    expected=np.bincount(records,minlength=D)
    
    # The uncorrected output stays within this trusted boundary.
    # Only the corrected array is an output of the protected deployment.
    release=HistogramService(mode,service_seed).release(records,deploy_draws)
    release+=SIGMA*np.sqrt(tau)*np.random.default_rng(topup_seed).standard_normal((deploy_draws,D))
    errors=release-expected[None,:]
    energy=np.sum(errors**2,axis=1)
    R=known_covariance(mode)
    q_before=qmax(R,np.eye(D))
    q_after=qmax(R+tau*np.eye(D),np.eye(D))
    predicted=(SIGMA*SIGMA)*(np.trace(R)+D*tau)
    return dict(mode=mode,n=n,rep=rep,seed=seed,d=D,records=len(records),deployment_draws=deploy_draws,epsilon=EPSILON,delta_total=DELTA_TOTAL,delta_inner=DELTA_INNER,alpha=ALPHA,sigma=SIGMA,tau=tau,oracle_tau=min_topup(R,np.eye(D)),q_before=q_before,q_after=q_after,delta_before=gaussian_delta(EPSILON,MU*np.sqrt(q_before)),delta_after=gaussian_delta(EPSILON,MU*np.sqrt(q_after)),unsafe=int(q_after>1+1e-8),mse_predicted=predicted,mse_observed=float(energy.mean()),mse_mc_se=float(energy.std(ddof=1)/np.sqrt(deploy_draws)),mse_ratio=float(energy.mean()/predicted))


def witness(draws=20000):
    records=synthetic_records()
    neighboring=np.append(records,0)
    counts=np.bincount(records,minlength=D)
    threshold=float(counts[0]-counts[1]+.5)
    a=HistogramService('cloned_per_bin_rng',110999991).release(records,draws)
    b=HistogramService('cloned_per_bin_rng',110999992).release(neighboring,draws)
    hits_a=int(np.count_nonzero(a[:,0]-a[:,1]>threshold))
    hits_b=int(np.count_nonzero(b[:,0]-b[:,1]>threshold))
    confidence_alpha=.05
    p_lower=0. if hits_b==0 else float(beta.ppf(confidence_alpha/2,hits_b,draws-hits_b+1))
    p_upper=1. if hits_a==draws else float(beta.isf(confidence_alpha/2,hits_a+1,draws-hits_a))
    return dict(mode='cloned_per_bin_rng',draws_per_neighbor=draws,event='output[0]-output[1]>base_count[0]-base_count[1]+0.5',event_threshold=threshold,base_hits=hits_a,neighbor_hits=hits_b,epsilon=EPSILON,confidence=1-confidence_alpha,p_neighbor_lower=p_lower,p_base_upper=p_upper,delta_lower=max(0.,p_lower-np.exp(EPSILON)*p_upper),true_delta=1.)


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--repetitions',type=int,default=200)
    parser.add_argument('--deployment-draws',type=int,default=5000)
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    data_dir=ROOT/'data';data_dir.mkdir(exist_ok=True)
    write_csv(data_dir/'service_records.csv',[dict(record_id=i,category=int(x)) for i,x in enumerate(synthetic_records())])
    tasks=[(mode,n,rep,1100000000+mi*1000000+ni*100000+rep,args.deployment_draws) for mi,mode in enumerate(MODES) for ni,n in enumerate([512,2048]) for rep in range(args.repetitions)]
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(trial,tasks,chunksize=10))
    write_csv(args.output/'service.csv',rows)
    w=witness();write_csv(args.output/'service_witness.csv',[w])
    metadata=dict(calibration_trials=len(tasks),deployment_draws_per_trial=args.deployment_draws,total_deployment_draws=len(tasks)*args.deployment_draws,witness_draws_per_neighbor=20000,seconds=time.perf_counter()-start,workers=args.workers,numpy=np.__version__,dataset_records=600,dataset_seed=110000003,counts=np.bincount(synthetic_records(),minlength=D).tolist(),epsilon=EPSILON,delta_total=DELTA_TOTAL,alpha=ALPHA,delta_inner=DELTA_INNER,sigma=SIGMA)
    (args.output/'service_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata,indent=2))
    print('Witness delta lower:',w['delta_lower'])
    for mode in MODES:
        for n in [512,2048]:
            selected=[r for r in rows if r['mode']==mode and r['n']==n]
            print(mode,n,'tau',np.mean([r['tau'] for r in selected]),'mse ratio',np.mean([r['mse_ratio'] for r in selected]),'unsafe',sum(r['unsafe'] for r in selected))

if __name__=='__main__':main()
