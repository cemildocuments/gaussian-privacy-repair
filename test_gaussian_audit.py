"""Mathematical and numerical invariants for the Gaussian audit experiments.

Run with: python -m unittest -v test_gaussian_audit.py
The fixed-seed sampling check is a diagnostic, not a proof of coverage.
"""
import unittest
import numpy as np
from scipy.stats import chi2
from gaussian_audit import (
    audit_bounds, centered_moments, covariance, epsilon_for_mu, gaussian_delta,
    hybrid_repair, min_topup, mu_for_dp, qmax, repair_from_moments,
    sample_noise, scalar_repair, workloads,
)


class GaussianAuditTests(unittest.TestCase):
    def test_workloads_are_complete_normalized_constructions(self):
        expected = {'histogram': (32, 32), 'prefix': (32, 32),
                    'tree': (63, 32), 'binary_moments': (21, 64)}
        for name, shifts in workloads().items():
            with self.subTest(workload=name):
                self.assertEqual(shifts.shape, expected[name])
                self.assertAlmostEqual(float(np.max(np.sum(shifts**2, axis=0))), 1., places=12)
        # Every histogram bin contributes to one node at each of six tree levels.
        tree = workloads()['tree']
        np.testing.assert_array_equal(np.count_nonzero(tree, axis=0), np.full(32, 6))

    def test_calibration_budget_and_gaussian_inverse(self):
        alpha, total = 1e-6, 1e-5
        internal = (total-alpha)/(1-alpha)
        self.assertAlmostEqual(internal + alpha*(1-internal), total, places=16)
        mu = mu_for_dp(1., internal)
        self.assertAlmostEqual(gaussian_delta(1., mu), internal, places=13)
        self.assertAlmostEqual(epsilon_for_mu(mu, internal), 1., places=9)
        self.assertAlmostEqual(mu, 0.26636464897634465, places=10)

    def test_profile_monotonicity_and_extremes(self):
        mus = np.array([0., .1, .2, .5, 1., 3., 10.])
        values = np.array([gaussian_delta(1., m) for m in mus])
        self.assertTrue(np.all(np.diff(values) >= 0))
        self.assertEqual(gaussian_delta(1., 0.), 0.)
        self.assertEqual(gaussian_delta(1., float('inf')), 1.)
        eps = [gaussian_delta(e, .5) for e in [0., .5, 1., 2.]]
        self.assertTrue(np.all(np.diff(eps) <= 0))

    def test_known_covariance_and_singular_guard(self):
        shifts = np.eye(3)
        self.assertAlmostEqual(qmax(np.diag([.25, 2., 4.]), shifts), 4.)
        self.assertTrue(np.isinf(qmax(np.ones((3, 3)), shifts)))

    def test_zero_sensitivity_repair(self):
        shifts = np.zeros((3, 1))
        self.assertEqual(scalar_repair(np.eye(3), shifts, 50, .05), 0.)

    def test_nuisance_coordinate_changes_joint_privacy(self):
        rho = .9
        cov = np.array([[1., rho], [rho, 1.]])
        shifts = np.array([[1.], [0.]])
        self.assertAlmostEqual(qmax(cov, shifts), 1/(1-rho*rho), places=12)
        self.assertAlmostEqual(qmax(cov[:1, :1], shifts[:1]), 1.)

    def test_virtual_covariance_expansion(self):
        rng = np.random.default_rng(271828)
        z = sample_noise(rng, 80, covariance('alternating_0.9', 6))
        g = rng.standard_normal(z.shape)
        a, b, c = centered_moments(z, g)
        for tau in [0., .025, .3, .975]:
            with self.subTest(tau=tau):
                direct = np.cov(z + np.sqrt(tau)*g, rowvar=False)
                np.testing.assert_allclose(a + np.sqrt(tau)*b + tau*c, direct,
                                           rtol=1e-12, atol=1e-12)

    def test_oracle_boundary_and_fallback(self):
        shifts = np.eye(2)
        cov = np.diag([.25, 2.])
        tau = min_topup(cov, shifts)
        self.assertAlmostEqual(tau, .75, places=10)
        self.assertAlmostEqual(qmax(cov + tau*np.eye(2), shifts), 1., places=10)
        self.assertGreater(qmax(cov + (tau-1e-4)*np.eye(2), shifts), 1.)
        for name, v in workloads().items():
            for family in ['safe', 'independent', 'shared_0.9', 'shared_1.0']:
                with self.subTest(workload=name, family=family):
                    r = covariance(family, len(v))
                    self.assertLessEqual(qmax(r + np.eye(len(v)), v), 1+1e-10)

    def test_scalar_repair_is_tight_for_scalar_information(self):
        n, d, alpha = 80, 3, .05
        shifts = np.eye(d)
        factor = chi2.isf(alpha, n-d)/(n-1)
        for upper in [.5, 1., 2., 10.]:
            with self.subTest(upper=upper):
                # This deterministic sample matrix has exactly the designated U.
                sample = (factor/upper)*np.eye(d)
                tau = scalar_repair(sample, shifts, n, alpha)
                worst_cov = np.eye(d)/upper
                self.assertGreaterEqual(tau, 0.)
                self.assertLessEqual(tau, 1.)
                self.assertLessEqual(qmax(worst_cov + tau*np.eye(d), shifts), 1+1e-12)
                if upper > 1:
                    self.assertAlmostEqual(qmax(worst_cov + tau*np.eye(d), shifts), 1., places=12)
                    self.assertGreater(qmax(worst_cov + (tau-1e-6)*np.eye(d), shifts), 1.)
                else:
                    self.assertEqual(tau, 0.)

    def test_scalar_singular_case_uses_fallback(self):
        self.assertAlmostEqual(scalar_repair(np.ones((4, 4)), np.eye(4), 80, .05), 1.)

    def test_hybrid_is_safe_on_known_joint_confidence_event(self):
        # S=Sigma gives the spectral event automatically; these n/d/alpha values
        # also make the scalar chi-square multiplier exceed one.
        d, n, alpha = 8, 200, 1e-6
        v = np.eye(d)
        self.assertGreater(chi2.isf(alpha/2, n-d)/(n-1), 1.)
        for family in ['safe', 'independent', 'shared_0.5', 'pairs_0.9']:
            with self.subTest(family=family):
                r = covariance(family, d)
                tau = hybrid_repair(r, v, n, alpha)
                self.assertGreaterEqual(tau+1e-10, min_topup(r, v))
                self.assertLessEqual(tau, 1.+1e-12)
                self.assertLessEqual(qmax(r+tau*np.eye(d), v), 1.+1e-10)

    def test_extreme_upper_tail_uses_survival_probability(self):
        # This tail is small enough that 1-tail loses appreciable precision.
        requested = 1e-12/(40*64)
        quantile = chi2.isf(requested, 64)
        self.assertAlmostEqual(chi2.sf(quantile, 64)/requested, 1., places=10)
        d, n, alpha = 4, 80, 1e-12
        result = repair_from_moments(np.eye(d), np.zeros((d, d)), np.eye(d),
                                     np.eye(d), n, alpha=alpha, return_curve=True)
        implied_tail = chi2.sf(result['factor']*(n-1), n-d)
        self.assertAlmostEqual(implied_tail/(alpha/40), 1., places=9)
        self.assertLessEqual(result['replay'], result['bonferroni'])

    def test_global_upper_bound_does_not_change_for_duplicate_directions(self):
        d, n = 4, 80
        s = np.diag([.4, .7, 1., 2.])
        v = np.eye(d)
        _, upper = audit_bounds(s, v, n, .05)
        _, duplicated = audit_bounds(s, np.tile(v, (1, 20)), n, .05)
        self.assertAlmostEqual(upper, duplicated, places=12)

    def test_fixed_seed_directional_pivot_diagnostic(self):
        rng = np.random.default_rng(161803)
        d, n, repeats = 3, 35, 1500
        r = covariance('shared_0.5', d)
        v = np.array([1., -.3, .5])[:, None]
        truth = qmax(r, v)
        quantile = chi2.isf(.05, n-d)
        covered = 0
        pivots = []
        for _ in range(repeats):
            sample = np.cov(sample_noise(rng, n, r), rowvar=False)
            pivot = (n-1)*truth/qmax(sample, v)
            pivots.append(pivot)
            covered += pivot <= quantile
        # Generous fixed-seed diagnostics catch inverted pivots or wrong degrees
        # of freedom without using Monte Carlo as the proof of the theorem.
        self.assertGreater(covered/repeats, .92)
        self.assertLess(covered/repeats, .98)
        self.assertLess(abs(np.mean(pivots)-(n-d)), 1.2)


if __name__ == '__main__':
    unittest.main()
