"""Regression cases added after adversarial numerical and methodological review."""
import unittest
import numpy as np
from gaussian_audit import (eigen_q,min_topup,qmax,scalar_repair,spectral_repair,
                            hybrid_repair,covariance,workloads)
from review_methods import direction_norm_repair,norm_hybrid_repair


class ReviewRegressionTests(unittest.TestCase):
    def test_tiny_positive_eigenvalue_retains_tiny_projection(self):
        # The old mask discarded this signal although its privacy cost is 100.
        values=np.array([1e-14,100.])
        projected=np.array([[1e-6],[1.]])
        self.assertAlmostEqual(eigen_q(values,projected,0.),100.01,places=10)
        C=np.diag(values)
        tau=min_topup(C,projected)
        self.assertGreater(tau,0.)
        self.assertLessEqual(qmax(C+tau*np.eye(2),projected),1.+1e-12)

    def test_subpicovariance_root_cannot_round_to_zero(self):
        C=np.diag([1e-11,100.])
        V=np.array([[np.sqrt(1.01e-11)],[1.]])
        tau=min_topup(C,V)
        self.assertGreater(tau,0.)
        self.assertLess(tau,1e-12)
        self.assertLessEqual(qmax(C+tau*np.eye(2),V),1.+1e-12)
        self.assertGreater(qmax(C,V),1.01)

    def test_returned_root_is_feasible_across_scales(self):
        for scale in [1e-12,1e-6,1.,1e6]:
            for small in [2e-12,1e-10,.1]:
                with self.subTest(scale=scale,small=small):
                    C=scale*np.diag([small,100.])
                    V=np.sqrt(scale)*np.array([[np.sqrt(2*small)],[1.]])
                    tau=min_topup(C,V)
                    self.assertLessEqual(qmax(C+tau*np.eye(2),V),1.+1e-10)
                    self.assertGreater(qmax(C+.99*tau*np.eye(2),V),1.)

    def test_zero_denominator_with_nonzero_signal_is_unbounded(self):
        self.assertTrue(np.isinf(eigen_q(np.array([0.,1.]),np.array([[1e-50],[1.]]),0.)))
        self.assertAlmostEqual(eigen_q(np.array([0.,1.]),np.array([[0.],[1.]]),0.),1.)
        self.assertTrue(np.isinf(eigen_q(np.array([0.,100.]),np.array([[1e-200],[1.]]),0.)))
        self.assertGreater(min_topup(np.diag([0.,100.]),np.array([[1e-200],[1.]])),0.)

    def test_spectral_and_hybrid_do_not_choose_the_old_unsafe_zero(self):
        C=np.diag([1e-14,100.]);V=np.array([[1e-6],[1.]])
        for n in [128,2048]:
            for repair in [spectral_repair,hybrid_repair,norm_hybrid_repair]:
                with self.subTest(n=n,method=repair.__name__):
                    tau=repair(C,V,n,1e-6)
                    self.assertGreater(tau,0.)
                    self.assertLessEqual(qmax(C+tau*np.eye(2),V),1.+1e-10)

    def test_norm_aware_dominates_scalar_at_matching_confidence(self):
        rng=np.random.default_rng(717203)
        for _ in range(40):
            d,k,n=6,19,200
            A=rng.normal(size=(d,d));S=A@A.T+.05*np.eye(d)
            V=rng.normal(size=(d,k));V/=np.linalg.norm(V,axis=0)
            V*=np.geomspace(.01,1.,k)
            old=scalar_repair(S,V,n,1e-6)
            new=direction_norm_repair(S,V,n,1e-6)
            self.assertLessEqual(new,old+1e-13)
            self.assertLessEqual(norm_hybrid_repair(S,V,n,1e-6),hybrid_repair(S,V,n,1e-6)+1e-13)

    def test_equal_norm_workloads_match_scalar(self):
        for name,V in workloads().items():
            if name=='prefix':continue
            d=V.shape[0]
            S=covariance('shared_0.5',d)
            for alpha in [1e-2,1e-6]:
                with self.subTest(workload=name,alpha=alpha):
                    self.assertAlmostEqual(direction_norm_repair(S,V,512,alpha),scalar_repair(S,V,512,alpha),places=12)

    def test_norm_hybrid_is_safe_on_known_confidence_event(self):
        rng=np.random.default_rng(717204)
        for family in ['safe','independent','shared_0.5','pairs_0.9']:
            d,n=6,512;R=covariance(family,d)
            V=rng.normal(size=(d,17));V/=np.linalg.norm(V,axis=0)
            V*=np.geomspace(.03,1.,17)
            for share in [.1,.5,.9]:
                with self.subTest(family=family,share=share):
                    tau=norm_hybrid_repair(R,V,n,1e-6,scalar_share=share)
                    self.assertLessEqual(qmax(R+tau*np.eye(d),V),1.+1e-10)

    def test_direction_duplicates_do_not_change_norm_aware_bound(self):
        V=workloads()['prefix'];S=covariance('shared_0.5',len(V))
        self.assertAlmostEqual(direction_norm_repair(S,V,512,1e-6),direction_norm_repair(S,np.tile(V,(1,12)),512,1e-6),places=12)

if __name__=='__main__':unittest.main()
