"""Finite-sample auditing and virtual-noise repair for Gaussian transcripts.

All noise covariances and top-up variances use units of sigma_0 squared.
The sensitivity matrices have maximum column norm one, so the internal
Gaussian privacy target is q=max v.T @ R^-1 @ v <= 1.
"""
from __future__ import annotations
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq
from scipy.special import log_ndtr
from scipy.stats import chi2, norm


def gaussian_delta(epsilon: float, mu: float) -> float:
    if mu <= 0:
        return 0.0
    if not np.isfinite(mu):
        return 1.0
    a = log_ndtr(mu / 2 - epsilon / mu)
    b = epsilon + log_ndtr(-mu / 2 - epsilon / mu)
    return float(np.exp(a) * (-np.expm1(min(0.0, b-a))))


def mu_for_dp(epsilon=1., delta=1e-5):
    return brentq(lambda m: gaussian_delta(epsilon,m)-delta, 1e-8, 100.)


def epsilon_for_mu(mu, delta=1e-5):
    if not np.isfinite(mu): return float('inf')
    if gaussian_delta(0.,mu) <= delta: return 0.
    upper = max(1., mu*mu)
    while gaussian_delta(upper,mu)>delta: upper*=2
    return brentq(lambda e: gaussian_delta(e,mu)-delta,0.,upper)


def qmax(cov, shifts):
    """Worst Mahalanobis squared sensitivity; never certify a pseudoinverse."""
    try:
        cf=cho_factor(cov,lower=True,check_finite=False)
        if np.min(np.diag(cf[0])) < 1e-10*np.sqrt(np.max(np.diag(cov))):
            return float('inf')
        solved=cho_solve(cf,shifts,check_finite=False)
        return float(np.max(np.sum(shifts*solved,axis=0)))
    except np.linalg.LinAlgError:
        return float('inf')


def eigen_q(eigenvalues, transformed, tau):
    """Evaluate the regularized quadratic form without discarding small signals.

    Every positive eigenvalue is retained, however small. A nonpositive
    denominator with a nonzero sensitivity projection has infinite cost.
    This conservative rule is essential near singular covariance boundaries.
    """
    denom=np.asarray(eigenvalues,dtype=float)+float(tau)
    weights=np.asarray(transformed,dtype=float)**2
    bad=denom<=0.
    if np.any(np.asarray(transformed)[bad]!=0.): return float('inf')
    with np.errstate(over='ignore',divide='ignore',invalid='ignore'):
        terms=weights[~bad]/denom[~bad,None]
        value=float(np.max(np.sum(terms,axis=0)))
    return value if np.isfinite(value) else float('inf')


def min_topup(cov, shifts, threshold=1.):
    """Smallest feasible isotropic top-up for the supplied covariance.

    The search retains an explicitly feasible upper endpoint and returns
    that endpoint. No fixed absolute root tolerance is used: even a variance
    much smaller than 1e-12 can be necessary to satisfy the privacy boundary.
    Spectral roundoff near a singular PSD covariance is handled by permitting
    a tiny positive repair rather than ignoring a sensitivity projection.
    """
    cov=np.asarray(cov,dtype=float);shifts=np.asarray(shifts,dtype=float)
    if threshold<=0 or not np.isfinite(threshold):
        raise ValueError('threshold must be finite and positive')
    if not np.all(np.isfinite(cov)) or not np.all(np.isfinite(shifts)):
        raise ValueError('covariance and shifts must be finite')
    vals,vecs=np.linalg.eigh(cov)
    vv=vecs.T@shifts
    weights=vv*vv
    def evaluate(t):
        denom=vals+t
        bad=denom<=0.
        if np.any(vv[bad]!=0.): return float('inf')
        with np.errstate(over='ignore',divide='ignore',invalid='ignore'):
            q=float(np.max(np.sum(weights[~bad]/denom[~bad,None],axis=0)))
        return q if np.isfinite(q) else float('inf')
    if evaluate(0.)<=threshold: return 0.
    delta2=float(np.max(np.sum(shifts*shifts,axis=0)))
    if delta2==0.: return 0.
    eps=np.finfo(float).eps
    # A PSD input has a feasible endpoint delta2/threshold. The extra padding
    # protects against the tiny negative eigenvalues produced by eigensolvers.
    magnitude=max(float(np.max(np.abs(vals))),delta2/threshold)
    hi=delta2/threshold+max(0.,-float(vals.min()))+64*eps*magnitude
    hi=float(np.nextafter(hi,np.inf))
    while evaluate(hi)>threshold:
        hi*=2.
        if not np.isfinite(hi):raise FloatingPointError('No finite feasible repair found')
    lo=0.
    for _ in range(1100):
        mid=lo+(hi-lo)/2.
        if mid==lo or mid==hi:break
        if evaluate(mid)<=threshold:hi=mid
        else:lo=mid
        if hi-lo<=8*eps*max(abs(hi),abs(lo)):break
    if evaluate(hi)>threshold:
        raise FloatingPointError('Feasible repair endpoint lost')
    return float(hi)


def workloads():
    out={}
    out['histogram']=np.eye(32)
    out['prefix']=np.tril(np.ones((32,32)))/np.sqrt(32)
    tree=[]
    for width in [1,2,4,8,16,32]:
        for lo in range(0,32,width):
            v=np.zeros(32);v[lo:lo+width]=1
            tree.append(v)
    out['tree']=np.asarray(tree)/np.sqrt(6)
    x=np.array([[1. if (j>>k)&1 else -1. for k in range(6)] for j in range(64)])
    features=[x[:,j] for j in range(6)]
    features += [x[:,i]*x[:,j] for i in range(6) for j in range(i+1,6)]
    out['binary_moments']=np.asarray(features)/np.sqrt(21)
    return out


def covariance(family,d):
    eye=np.eye(d)
    if family=='safe': return 1.5*eye
    if family=='independent': return eye
    if family.startswith('shared_'):
        rho=float(family.split('_')[1]);return (1-rho)*eye+rho*np.ones((d,d))
    if family.startswith('alternating_'):
        rho=float(family.split('_')[1]);s=(-1.)**np.arange(d)
        return (1-rho)*eye+rho*np.outer(s,s)
    if family=='pairs_0.9':
        out=eye.copy()
        for i in range(0,d-1,2):out[i,i+1]=out[i+1,i]=.9
        return out
    if family=='ar_0.8':
        return .8**np.abs(np.arange(d)[:,None]-np.arange(d)[None,:])
    raise ValueError(family)


def sample_noise(rng,n,cov):
    ev,U=np.linalg.eigh(cov)
    return (rng.standard_normal((n,len(ev)))*np.sqrt(np.maximum(ev,0)))@U.T


def centered_moments(z,g):
    z=z-z.mean(axis=0);g=g-g.mean(axis=0);nu=len(z)-1
    return z.T@z/nu,(z.T@g+g.T@z)/nu,g.T@g/nu


def repair_from_moments(A,B,C,shifts,n,alpha=1e-6,grid=None,return_curve=False):
    """Simultaneous confidence-qualified selection; known fallback is variance one.

    Gaussian calibration reruns must be independent. Candidates and shifts must
    be fixed before calibration. Fresh independent noise is used at deployment.
    """
    d,k=shifts.shape
    if n<=d: raise ValueError('Need n>d for full-dimensional covariance inference')
    if grid is None:grid=np.arange(40,dtype=float)/40
    grid=np.asarray(grid)
    nu=n-1;df=n-d;L=len(grid)
    c=float(chi2.isf(alpha/L,df)/nu)
    cb=float(chi2.isf(alpha/(L*k),df)/nu)
    selected=1.;bonf=1.;curve=[]
    for t in grid:
        S=A+np.sqrt(t)*B+t*C
        q=qmax(S,shifts)
        curve.append(q)
        if selected==1. and c*q<=1.:selected=float(t)
        if bonf==1. and cb*q<=1.:bonf=float(t)
        if not return_curve and selected<1. and bonf<1.:break
    return {'replay':selected,'bonferroni':bonf,'factor':c,'curve':curve if return_curve else []}


def audit_bounds(S,shifts,n,alpha=.05):
    d,k=shifts.shape;nu=n-1;df=n-d
    q=qmax(S,shifts)
    return q*chi2.ppf(alpha/k,df)/nu, q*chi2.isf(alpha,df)/nu


def spectral_repair(S,shifts,n,alpha):
    d=len(S);nu=n-1
    b=(1+np.sqrt(d/nu)+np.sqrt(2*np.log(1/alpha)/nu))**2
    return min_topup(S/b,shifts)


def scalar_repair(S,shifts,n,alpha):
    """Minimax isotropic top-up using only an upper confidence bound on global q."""
    d,k=shifts.shape
    upper=qmax(S,shifts)*chi2.isf(alpha,n-d)/(n-1)
    delta2=float(np.max(np.sum(shifts**2,axis=0)))
    if not np.isfinite(upper): return delta2
    if upper <= 1.: return 0.
    return delta2*(1.-1./upper)


def hybrid_repair(S,shifts,n,alpha):
    """Fixed 50:50 error allocation; no fitted mixture weight."""
    return min(scalar_repair(S,shifts,n,alpha/2),spectral_repair(S,shifts,n,alpha/2))
