"""Direction-norm-aware repair added after independent methodological review.

The normalization is the same as gaussian_audit.py: target q <= 1.
The ordinary Gaussian model, complete fixed sensitivity generators, iid
public calibration, and fresh internal-before-publication correction apply.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import chi2
from gaussian_audit import spectral_repair


def direction_norm_repair(S, shifts, n, alpha):
    """Preserve each generator norm before taking the maximum required repair.

    The true maximizer is fixed before calibration, so the directional pivot
    needs no number-of-directions adjustment for this maximum repair bound.
    """
    d,k=shifts.shape
    if n<=d: raise ValueError('Full-dimensional inference requires n>d')
    if not 0<alpha<1: raise ValueError('alpha must be between zero and one')
    norms2=np.sum(shifts*shifts,axis=0)
    fallback=float(np.max(norms2,initial=0.))
    if fallback==0.: return 0.
    try:
        cf=cho_factor(S,lower=True,check_finite=True)
        estimates=np.sum(shifts*cho_solve(cf,shifts,check_finite=True),axis=0)
    except (ValueError,np.linalg.LinAlgError):
        return fallback
    if np.any(~np.isfinite(estimates)) or np.any(estimates<0): return fallback
    upper=estimates*chi2.isf(alpha,n-d)/(n-1)
    repairs=np.zeros(k)
    active=upper>1.
    repairs[active]=norms2[active]*(1.-1./upper[active])
    return float(np.max(repairs,initial=0.))


def norm_hybrid_repair(S, shifts, n, alpha, scalar_share=.5):
    """Fixed confidence allocation between direction-norm and spectral routes."""
    if not 0<scalar_share<1: raise ValueError('scalar_share must lie strictly between zero and one')
    return min(direction_norm_repair(S,shifts,n,alpha*scalar_share),
               spectral_repair(S,shifts,n,alpha*(1.-scalar_share)))
