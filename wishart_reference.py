#!/usr/bin/env python3
"""Precision-checked finite-Wishart spectral reference.

Implements Theorem 1 / Algorithm 1 of Marco Chiani (2014),
J. Multivariate Analysis 129, 69-81, doi:10.1016/j.jmva.2014.04.002.
Primary formula: https://arxiv.org/pdf/1209.3394 .

The finite-dimensional real-Wishart CDF is evaluated using arbitrary-precision
incomplete-gamma recurrences and a pivoted Pfaffian. The CDF normalization is
Pf(A(x))/Pf(A(infinity)); this cancels the analytic normalizing constant and
any fixed scaling of the odd-dimensional appended row/column.

Quantiles use a checked upper bracket, with independent precision escalation.
These are high-precision numerical evaluations of an exact distribution, not
interval-arithmetic certificates. No asymptotic Tracy-Widom approximation is
used. Calculating the table is independent of all mechanism calibration data.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mpmath as mp
import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2

ROOT=Path(__file__).resolve().parent


def pfaffian(matrix):
    """Skew-symmetric Gaussian elimination with maximum row pivoting."""
    n=len(matrix)
    if n%2: raise ValueError('Pfaffian matrix must have even dimension')
    a=[row[:] for row in matrix]
    value=mp.mpf(1)
    for k in range(0,n-1,2):
        pivot_index=max(range(k+1,n),key=lambda j:abs(a[k][j]))
        if not a[k][pivot_index]:return mp.mpf(0)
        if pivot_index!=k+1:
            a[k+1],a[pivot_index]=a[pivot_index],a[k+1]
            for row in a:row[k+1],row[pivot_index]=row[pivot_index],row[k+1]
            value=-value
        pivot=a[k][k+1]
        value*=pivot
        for i in range(k+2,n):
            ki,k1i=a[k][i],a[k+1][i]
            for j in range(i+1,n):
                updated=a[i][j]-(ki*a[k+1][j]-a[k][j]*k1i)/pivot
                a[i][j]=updated;a[j][i]=-updated
    return value


class WishartLargestEigenvalue:
    """CDF of lambda_max(W_d(nu,I)) for integer nu >= d."""
    def __init__(self,d,nu,precision=200):
        if not (isinstance(d,int) and isinstance(nu,int) and 1<=d<=nu):
            raise ValueError('Require integer 1 <= dimension <= degrees of freedom')
        self.d,self.nu,self.precision=d,nu,precision
        with mp.workdps(precision):
            self.a=mp.mpf(nu-d-1)/2
            gamma=[None]+[mp.gamma(self.a+i) for i in range(1,d+1)]
            self.coefficients=[[mp.mpf(0) for _ in range(d)] for __ in range(d)]
            for i in range(1,d+1):
                for j in range(i,d):
                    shape=2*self.a+i+j
                    self.coefficients[i-1][j]=(mp.power(2,-shape)*mp.gamma(shape)/(gamma[i]*gamma[j+1]))
            self.normalizer=pfaffian(self.matrix(mp.inf))
            if not self.normalizer>0:
                raise ArithmeticError('Nonpositive normalization; increase precision')

    @staticmethod
    def _gamma_sequence(start,count,x):
        if mp.isinf(x):return [mp.mpf(1)]*count
        if x==0:return [mp.mpf(0)]*count
        p=mp.gammainc(start,0,x,regularized=True)
        out=[p]
        term=mp.exp(-x+start*mp.log(x)-mp.loggamma(start+1))
        for k in range(count-1):
            p-=term;out.append(p)
            term*=x/(start+k+1)
        return out

    def matrix(self,x):
        d=self.d
        p=self._gamma_sequence(self.a+1,d,x/2)
        q=self._gamma_sequence(2*self.a+2,2*d-2,x) if d>1 else []
        size=d+d%2
        a=[[mp.mpf(0) for _ in range(size)] for __ in range(size)]
        for i in range(d):
            b=p[i]**2/2
            for j in range(i,d-1):
                b-=self.coefficients[i][j+1]*q[i+j]
                entry=p[i]*p[j+1]-2*b
                a[i][j+1]=entry;a[j+1][i]=-entry
        if d%2:
            # Fixed factor in Chiani Eq.(7) cancels in the normalized ratio.
            for i in range(d):a[i][d]=p[i];a[d][i]=-p[i]
        return a

    def cdf(self,x):
        with mp.workdps(self.precision):
            x=mp.mpf(x)
            if x<=0:return mp.mpf(0)
            if mp.isinf(x):return mp.mpf(1)
            result=pfaffian(self.matrix(x))/self.normalizer
            if result<0 or result>1:
                raise ArithmeticError('CDF outside [0,1]; increase precision')
            return +result

    def numerical_upper_quantile(self,alpha,verification_precision=300):
        """Upper endpoint checked at two precision levels, not interval arithmetic."""
        with mp.workdps(self.precision):
            target=1-mp.mpf(str(alpha))
            def residual(x):return float(self.cdf(x)-target)
            ds=(math.sqrt(self.nu)+math.sqrt(self.d)+math.sqrt(2*math.log(1/alpha)))**2
            # Start near the finite spectral edge to avoid needless evaluation
            # in a far-left tail with severe relative cancellation.
            lower_search=(math.sqrt(self.nu)+math.sqrt(self.d))**2
            while residual(lower_search)>=0:lower_search*=0.9
            root=brentq(residual,lower_search,ds,xtol=1e-9,rtol=2e-13)
            # This small explicit bracket is wide relative to float root error.
            halfwidth=1e-5
            lower=max(0.,root-halfwidth)
            upper=root+halfwidth
            b_upper=np.nextafter(upper/self.nu,np.inf)
            upper=float(b_upper*self.nu)
            low_cdf=self.cdf(lower);high_cdf=self.cdf(upper)
            if not low_cdf<target<high_cdf:raise ArithmeticError('Quantile bracket failed')
        checker=WishartLargestEigenvalue(self.d,self.nu,verification_precision)
        with mp.workdps(verification_precision):
            target_hi=1-mp.mpf(str(alpha))
            low_hi=checker.cdf(lower);upper_hi=checker.cdf(upper)
            if not low_hi<target_hi<upper_hi:raise ArithmeticError('Higher precision bracket failed')
            difference=max(abs(low_hi-low_cdf),abs(upper_hi-high_cdf))
            if difference>mp.mpf('1e-30'):
                raise ArithmeticError('Precision disagreement; increase working precision')
            return dict(d=self.d,nu=self.nu,n=self.nu+1,alpha=alpha,
                        quantile_lower=lower,quantile_upper=upper,b_upper=float(b_upper),
                        ds_factor=ds/self.nu,precision=self.precision,
                        verification_precision=verification_precision,
                        cdf_lower=mp.nstr(low_hi,45),cdf_upper=mp.nstr(upper_hi,45),
                        max_precision_difference=mp.nstr(difference,12))


def _quantiles_for_case(task):
    d,nu,alphas,precision,verification=task
    start=time.perf_counter()
    cdf=WishartLargestEigenvalue(d,nu,precision)
    rows=[cdf.numerical_upper_quantile(alpha,verification) for alpha in alphas]
    for row in rows:row['calculation_seconds']=time.perf_counter()-start
    return rows


def validate():
    """Independent elementary identities, determinant identity and Monte Carlo."""
    checks={}
    worst=0.
    for nu in [1,2,7,31,127]:
        cdf=WishartLargestEigenvalue(1,nu,100)
        for p in [.01,.5,.9,.999999]:
            x=chi2.ppf(p,nu)
            worst=max(worst,abs(float(cdf.cdf(x))-p))
    assert worst<1e-12
    checks['d1_chi_square_max_absolute_error']=worst
    with mp.workdps(100):
        cdf=WishartLargestEigenvalue(2,2,100)
        errs=[]
        for x in [mp.mpf('.1'),mp.mpf(1),mp.mpf(3),mp.mpf(10)]:
            # Closed form in Chiani Eq.(28), independent of the matrix code.
            exact=1-mp.exp(-x)-mp.sqrt(mp.pi*x/2)*mp.exp(-x/2)*mp.erf(mp.sqrt(x/2))
            errs.append(abs(cdf.cdf(x)-exact))
        assert max(errs)<mp.mpf('1e-80')
        checks['d2_nu2_closed_form_max_error']=mp.nstr(max(errs),12)
        cdf=WishartLargestEigenvalue(4,9,100);a=cdf.matrix(mp.mpf(16))
        relative=abs(pfaffian(a)**2-mp.det(mp.matrix(a)))/abs(mp.det(mp.matrix(a)))
        assert relative<mp.mpf('1e-80')
        checks['pfaffian_squared_determinant_relative_error']=mp.nstr(relative,12)
    monte=[]
    for d,nu in [(2,5),(3,8),(5,12)]:
        rng=np.random.default_rng(771000+d*100+nu)
        z=rng.standard_normal((20000,nu,d))
        eigenvalues=np.linalg.eigvalsh(np.einsum('nki,nkj->nij',z,z))[:,-1]
        cdf=WishartLargestEigenvalue(d,nu,100)
        for probability in [.5,.9,.99]:
            x=float(np.quantile(eigenvalues,probability))
            theoretical=float(cdf.cdf(x))
            assert abs(theoretical-probability)<.015
            monte.append(dict(d=d,nu=nu,draws=20000,empirical_quantile_probability=probability,theoretical_cdf=theoretical))
        xs=np.linspace(float(np.quantile(eigenvalues,.01)),float(np.quantile(eigenvalues,.999)),20)
        fs=[float(cdf.cdf(x)) for x in xs]
        assert np.all(np.diff(fs)>0)
    checks['monte_carlo']=monte
    checks['monotonicity_small_dimensions']='passed'
    # Document that ordinary/insufficient precision is unsafe for a large case.
    x=(math.sqrt(2047)+math.sqrt(63)+2)**2
    with mp.workdps(300):
        c200=WishartLargestEigenvalue(63,2047,200).cdf(x)
        c300=WishartLargestEigenvalue(63,2047,300).cdf(x)
        assert abs(c200-c300)<mp.mpf('1e-30')
        checks['d63_nu2047_200_300_precision_difference']=mp.nstr(abs(c200-c300),12)
    checks['precision_warning']='At d=63,nu=2047,100 and 150 decimal digits were insufficient; production uses200 and verifies300.'
    return checks


def validate_production(rows):
    """Check monotonicity on all production shapes and a third precision level."""
    checks={};monotonicity=[]
    for row in rows:
        if float(row['alpha'])!=1e-6:continue
        d,nu=int(row['d']),int(row['nu'])
        cdf=WishartLargestEigenvalue(d,nu,200)
        xs=np.linspace((math.sqrt(nu)+math.sqrt(d))**2,
                       nu*float(row['ds_factor']),9)
        fs=[cdf.cdf(float(x)) for x in xs]
        assert all(b>a for a,b in zip(fs,fs[1:]))
        monotonicity.append(dict(d=d,nu=nu,points=len(xs),passed=True))
    checks['monotonicity_production_dimensions']=monotonicity
    with mp.workdps(400):
        row=next(r for r in rows if int(r['d'])==63 and int(r['n'])==2048
                 and float(r['alpha'])==1e-6)
        x=float(row['quantile_upper'])
        c300=WishartLargestEigenvalue(63,2047,300).cdf(x)
        c400=WishartLargestEigenvalue(63,2047,400).cdf(x)
        difference=abs(c300-c400)
        assert difference<mp.mpf('1e-100')
        checks['largest_production_upper_endpoint_300_400_precision_difference']=mp.nstr(difference,12)
    checks['max_all_endpoints_200_300_precision_difference']=max(
        float(r['max_precision_difference']) for r in rows)
    return checks


def load_factors(path=None):
    """Load table factors keyed by (dimension, calibration n, alpha)."""
    if path is None:path=ROOT/'results/wishart_quantiles.csv'
    with Path(path).open() as f:
        return {(int(r['d']),int(r['n']),float(r['alpha'])):float(r['b_upper']) for r in csv.DictReader(f)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--precision',type=int,default=200)
    parser.add_argument('--verification-precision',type=int,default=300)
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    parser.add_argument('--validate-only',action='store_true')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    checks=validate();print('CDF validation passed',flush=True)
    (args.output/'wishart_validation.json').write_text(json.dumps(checks,indent=2)+'\n')
    if args.validate_only:return
    tasks=[(d,n-1,[1e-6,5e-7],args.precision,args.verification_precision) for d in [21,32,63] for n in [128,512,2048]]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for part in pool.map(_quantiles_for_case,tasks):
            rows.extend(part)
            for row in part:print(row['d'],row['n'],row['alpha'],'b',row['b_upper'],'DS',row['ds_factor'],flush=True)
    rows.sort(key=lambda r:(r['d'],r['n'],r['alpha']))
    with (args.output/'wishart_quantiles.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    checks.update(validate_production(rows))
    (args.output/'wishart_validation.json').write_text(json.dumps(checks,indent=2)+'\n')
    print('Saved',len(rows),'precision-checked reference coefficients',flush=True)

if __name__=='__main__':main()
