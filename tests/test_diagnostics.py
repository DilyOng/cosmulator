"""Tests for the emulator fidelity diagnostics.

Where possible these use distributions whose answer is known analytically, so
that a metric is checked against truth rather than against its own past output.
"""

import numpy as np
import pytest

from cosmulator.diagnostics import (
    effective_sample_size,
    equal_weight_resample,
    forward_kl,
    knn_kl_divergence,
    ks_chi2_base,
    ks_logp,
    ks_one_sample_floor,
    moment_error,
    self_consistency,
)


class TestSelfConsistency:
    """dlogp vanishes for a perfect emulator and is signed for a poor one."""

    def test_identical_densities_give_zero(self):
        """When the two expectations agree, the metric is exactly zero."""
        logq = np.full(1000, -3.2)
        result = self_consistency(logq, logq)
        assert result["dlogp"] == pytest.approx(0.0)
        assert result["abs_dlogp"] == pytest.approx(0.0)

    def test_over_dispersion_is_negative(self):
        """An emulator spread too widely scores below zero.

        This is the sign convention that matters: over-dispersion is the
        failure mode that makes an emulator look harmlessly conservative.
        """
        at_target = np.full(500, -2.0)
        at_emulated = np.full(500, -3.0)
        assert self_consistency(at_target, at_emulated)["dlogp"] < 0

    def test_under_dispersion_is_positive(self):
        """An emulator that is too sharp scores above zero."""
        at_target = np.full(500, -3.0)
        at_emulated = np.full(500, -2.0)
        assert self_consistency(at_target, at_emulated)["dlogp"] > 0

    def test_weights_are_honoured(self):
        """Weighting the target changes the answer, as it must for NS chains."""
        at_target = np.array([-1.0, -5.0])
        at_emulated = np.array([-3.0, -3.0])
        uniform = self_consistency(at_target, at_emulated)["dlogp"]
        skewed = self_consistency(at_target, at_emulated, weights=[0.99, 0.01])
        assert uniform != pytest.approx(skewed["dlogp"])

    def test_infinities_are_dropped_not_propagated(self):
        """A flow may legitimately return -inf far into the tails."""
        at_target = np.array([-2.0, -np.inf, -2.0])
        result = self_consistency(at_target, np.full(3, -2.0))
        assert np.isfinite(result["dlogp"])
        assert result["dlogp"] == pytest.approx(0.0)

    def test_all_infinite_target_raises(self):
        """If nothing is finite the metric is undefined and says so."""
        with pytest.raises(ValueError, match="no finite log densities"):
            self_consistency(np.full(3, -np.inf), np.full(3, -1.0))

    def test_expectations_are_reported_for_diagnosis(self):
        """The two halves are returned so a surprise can be traced."""
        result = self_consistency(np.full(10, -2.0), np.full(10, -3.0))
        assert result["E_P_logq"] == pytest.approx(-2.0)
        assert result["E_q_logq"] == pytest.approx(-3.0)


class TestForwardKL:
    """D_KL(P||q): a proper divergence that over-dispersion cannot flatter."""

    @staticmethod
    def _gaussian_logpdf(x, scale=1.0):
        """Log density of an isotropic zero-mean Gaussian at ``x``."""
        d = x.shape[1]
        return -0.5 * np.sum(x**2, axis=1) / scale**2 - 0.5 * d * np.log(
            2.0 * np.pi * scale**2
        )

    def test_perfect_emulator_is_near_zero(self):
        """A flow equal to the target has zero divergence up to sampling noise."""
        rng = np.random.default_rng(0)
        x = rng.normal(size=(20000, 3))
        result = forward_kl(self._gaussian_logpdf(x), x)
        assert result["forward_kl"] == pytest.approx(0.0, abs=0.05)

    def test_over_dispersion_is_positive(self):
        """Where self-consistency goes negative, forward KL stays positive.

        This is the whole point: over-dispersion is a real error, and a proper
        divergence must report it as such rather than be lowered by it.
        """
        rng = np.random.default_rng(1)
        x = rng.normal(size=(50000, 2))
        over_broad = self._gaussian_logpdf(x, scale=1.5)
        assert forward_kl(over_broad, x)["forward_kl"] > 0

    def test_matches_the_gaussian_analytic_value(self):
        """For known Gaussians the answer is checked against the closed form.

        D_KL(N(0,I) || N(0,s^2 I)) = d/2 (1/s^2 - 1) + d ln s.
        """
        rng = np.random.default_rng(2)
        d, s = 2, 1.5
        x = rng.normal(size=(100000, d))
        analytic = 0.5 * d * (1.0 / s**2 - 1.0) + d * np.log(s)
        result = forward_kl(self._gaussian_logpdf(x, scale=s), x)
        assert result["forward_kl"] == pytest.approx(analytic, abs=0.02)

    def test_missing_mass_is_floored_penalised_and_reported(self):
        """Underflowed density is floored (bounded), penalised, and reported.

        A ``-inf`` from an infinite-support flow is tail underflow, not a true
        zero, so it must not receive an unphysical huge penalty that swamps the
        score. But it must still raise the divergence, and the affected weight
        must be reported via ``missed_mass_frac`` so genuine mode collapse is
        never hidden.
        """
        rng = np.random.default_rng(3)
        x = rng.normal(size=(1000, 2))
        logq = self._gaussian_logpdf(x)
        good = forward_kl(logq, x)
        collapsed = logq.copy()
        collapsed[:100] = -np.inf  # 10% of (uniform-weight) mass underflows
        bad = forward_kl(collapsed, x)
        assert np.isfinite(bad["forward_kl"])
        assert bad["forward_kl"] > good["forward_kl"]  # penalised, monotone
        assert bad["missed_mass_frac"] == pytest.approx(0.1, abs=1e-9)
        assert good["missed_mass_frac"] == 0.0

    def test_all_underflow_target_raises(self):
        """If no target sample has finite density there is nothing to floor to."""
        with pytest.raises(ValueError, match="finite"):
            forward_kl(np.full(4, -np.inf), np.zeros((4, 2)))

    def test_finite_garbage_outlier_does_not_blow_up(self):
        """A single absurdly-negative FINITE log density must not dominate.

        A flow on a degenerate posterior can return finite garbage (e.g. -1e33)
        at an outlier. Flooring at the raw minimum would adopt that value and
        send the divergence to ~1e30; the robust median-based floor must clip it.
        """
        rng = np.random.default_rng(5)
        x = rng.normal(size=(1000, 2))
        logq = self._gaussian_logpdf(x)
        clean = forward_kl(logq, x)["forward_kl"]
        poisoned = logq.copy()
        poisoned[0] = -1e33  # finite numerical garbage at one outlier
        result = forward_kl(poisoned, x)["forward_kl"]
        assert np.isfinite(result)
        assert result < clean + 1.0  # one clipped point barely moves the score

    def test_length_mismatch_is_reported(self):
        """Densities and samples must describe the same points."""
        with pytest.raises(ValueError, match="expected"):
            forward_kl(np.zeros(5), np.zeros((10, 2)))


class TestMomentError:
    """Per-parameter bias and width, against a known Gaussian."""

    def test_a_perfect_emulator_scores_zero(self):
        """Identical sample sets give no bias and no width error."""
        rng = np.random.default_rng(0)
        x = rng.normal(size=(20000, 3))
        result = moment_error(x, x)
        assert result["mean_abs_bias_sigma"] == pytest.approx(0.0, abs=1e-12)
        assert result["mean_abs_width_err_pct"] == pytest.approx(0.0, abs=1e-9)

    def test_a_known_shift_is_recovered_in_sigma_units(self):
        """Shifting by 0.5 sigma is reported as 0.5."""
        rng = np.random.default_rng(1)
        target = rng.normal(loc=0.0, scale=2.0, size=(50000, 1))
        emulated = target + 1.0  # 1.0 == 0.5 sigma when sigma == 2
        result = moment_error(target, emulated)
        assert result["mean_abs_bias_sigma"] == pytest.approx(0.5, abs=0.02)

    def test_a_known_over_dispersion_is_recovered_as_a_percentage(self):
        """A flow 20% too wide reports +20%."""
        rng = np.random.default_rng(2)
        target = rng.normal(size=(50000, 1))
        result = moment_error(target, target * 1.2)
        assert result["width_error_pct"][0] == pytest.approx(20.0, abs=0.5)

    def test_results_are_reported_per_parameter(self):
        """A single mean hides which parameter is wrong."""
        rng = np.random.default_rng(3)
        target = rng.normal(size=(20000, 3))
        emulated = target.copy()
        emulated[:, 1] *= 1.5
        result = moment_error(target, emulated)
        assert len(result["width_error_pct"]) == 3
        assert abs(result["width_error_pct"][1]) > abs(result["width_error_pct"][0])

    def test_sample_counts_need_not_match(self):
        """An emulator can be sampled as often as you like."""
        rng = np.random.default_rng(4)
        target = rng.normal(size=(1000, 2))
        emulated = rng.normal(size=(7777, 2))
        assert "mean_abs_bias_sigma" in moment_error(target, emulated)

    def test_dimension_mismatch_is_reported(self):
        """Comparing different parameter counts is a bug, not a score."""
        with pytest.raises(ValueError, match="dimension mismatch"):
            moment_error(np.zeros((10, 3)), np.zeros((10, 2)))

    def test_zero_spread_target_is_reported(self):
        """A constant parameter cannot normalise a bias."""
        with pytest.raises(ValueError, match="zero spread"):
            moment_error(np.ones((10, 1)), np.ones((10, 1)))


class TestEffectiveSampleSize:
    """Kish's ESS, the number that decides if a chain is worth training on."""

    def test_uniform_weights_give_the_full_count(self):
        """Equal weights mean every sample counts."""
        assert effective_sample_size(np.ones(500)) == pytest.approx(500.0)

    def test_scale_invariance(self):
        """ESS depends on the shape of the weights, not their normalisation."""
        w = np.array([3.0, 1.0, 1.0, 5.0])
        assert effective_sample_size(w) == pytest.approx(effective_sample_size(w * 1e6))

    def test_one_dominant_weight_collapses_to_one(self):
        """A chain dominated by a single point carries one sample of value."""
        w = np.array([1.0] + [1e-12] * 999)
        assert effective_sample_size(w) == pytest.approx(1.0, abs=0.01)

    def test_zero_weights_are_ignored(self):
        """NS chains are full of exactly-zero-weight prior-tail points."""
        assert effective_sample_size([1.0, 1.0, 0.0, 0.0]) == pytest.approx(2.0)

    def test_empty_or_all_zero_is_zero_not_nan(self):
        """A degenerate chain reports no effective samples rather than NaN."""
        assert effective_sample_size([]) == 0.0
        assert effective_sample_size([0.0, 0.0]) == 0.0


class TestKnnKLDivergence:
    def test_recovers_gaussian_kl(self):
        # D_KL(N(0,I) || N(mu,I)) = 0.5||mu||^2 in closed form.
        rng = np.random.default_rng(0)
        d, mu = 4, 0.8
        shift = np.full(d, mu)
        P = rng.normal(size=(20000, d))
        Q = rng.normal(size=(20000, d)) + shift
        expected = 0.5 * np.sum(shift**2)  # = 0.5 * d * mu^2 = 1.28
        est = knn_kl_divergence(P, Q, k=5)
        assert est == pytest.approx(expected, abs=0.15)

    def test_near_zero_for_identical_distributions(self):
        rng = np.random.default_rng(1)
        P = rng.normal(size=(15000, 3))
        Q = rng.normal(size=(15000, 3))
        assert abs(knn_kl_divergence(P, Q, k=5)) < 0.1

    def test_is_asymmetric_and_nonnegative_for_different(self):
        rng = np.random.default_rng(2)
        P = rng.normal(size=(12000, 2))
        Q = rng.normal(size=(12000, 2)) * 2.5  # different spread
        assert knn_kl_divergence(P, Q, k=5) > 0.1
        assert knn_kl_divergence(Q, P, k=5) > 0.1


class TestEqualWeightResample:
    def test_reproduces_weighted_mean(self):
        theta = np.vstack([np.zeros((1000, 1)), 10 * np.ones((1000, 1))])
        w = np.concatenate([np.full(1000, 9.0), np.full(1000, 1.0)])
        out = equal_weight_resample(theta, w, size=5000, seed=0)
        assert out.mean() == pytest.approx(1.0, abs=0.05)  # 0.9*0 + 0.1*10

    def test_default_size_is_ess(self):
        w = np.abs(np.random.default_rng(0).normal(size=4000)) + 1e-3
        out = equal_weight_resample(np.arange(4000)[:, None], w)
        assert out.shape[0] == round(effective_sample_size(w))


class TestKSLogP:
    """KS test on the emulator log-density (the recommended certification)."""

    def test_identical_distributions_pass(self):
        # q == P: log q at P-samples and at q-samples share a distribution ->
        # tiny KS statistic and a large (non-significant) p-value.
        rng = np.random.default_rng(0)
        z_target = rng.normal(size=20000)
        z_emu = rng.normal(size=20000)
        out = ks_logp(z_target, z_emu)
        assert out["ks"] < 0.05
        assert out["pvalue"] > 0.01

    def test_shifted_distribution_flagged(self):
        # A biased emulator: the two log-density distributions separate, so the
        # KS statistic is large and the p-value is driven to ~0.
        rng = np.random.default_rng(1)
        z_target = rng.normal(0.0, 1.0, size=20000)
        z_emu = rng.normal(1.5, 1.0, size=20000)
        out = ks_logp(z_target, z_emu)
        assert out["ks"] > 0.3
        assert out["pvalue"] < 1e-3

    def test_weights_respected(self):
        # Weighting the target onto the half that matches the emulator should
        # lower the KS statistic relative to ignoring the weights.
        rng = np.random.default_rng(2)
        z_match = rng.normal(0.0, 1.0, size=10000)
        z_off = rng.normal(3.0, 1.0, size=10000)
        z_target = np.concatenate([z_match, z_off])
        z_emu = rng.normal(0.0, 1.0, size=20000)
        w = np.concatenate([np.full(10000, 1.0), np.full(10000, 1e-6)])
        weighted = ks_logp(z_target, z_emu, weights=w)["ks"]
        unweighted = ks_logp(z_target, z_emu)["ks"]
        assert weighted < unweighted

    def test_negative_weights_rejected(self):
        with pytest.raises(ValueError, match="non-negative"):
            ks_logp(np.zeros(5), np.zeros(5), weights=np.array([-1.0, 1, 1, 1, 1]))

    def test_noninite_target_counts_not_dropped(self):
        # truth mass at log q = -inf (emulator underflow) is a real mismatch and
        # must count toward D, not be dropped; with half the mass at -inf, D ~ 0.5.
        rng = np.random.default_rng(3)
        zt = np.concatenate([np.full(5000, -np.inf), rng.normal(0, 1, 5000)])
        out = ks_logp(zt, rng.normal(0, 1, 20000))
        assert out["nonfinite_target_frac"] == pytest.approx(0.5, abs=0.02)
        assert out["ks"] >= 0.45

    def test_non_jax(self):
        import sys
        ks_logp(np.random.default_rng(0).normal(size=100),
                np.random.default_rng(1).normal(size=100))
        assert "jax" not in sys.modules


class TestKSChi2Base:
    """Analytic one-sample KS of the base-space radius against chi^2."""

    def test_calibrated_near_floor(self):
        # q == P: base radii are genuine chi^2_d draws, so r^2 ~ chi2_d, the KS
        # statistic sits at the null floor and the mean r^2 matches d.
        rng = np.random.default_rng(0)
        d = 6
        r2 = rng.chisquare(d, size=20000)
        out = ks_chi2_base(r2, d, compute_floor=True)
        assert out["ks"] < 3 * out["floor"]
        assert out["mean_r2"] == pytest.approx(d, abs=0.3)
        assert abs(out["r2_excess"]) < 0.3

    def test_over_concentration_flagged(self):
        # An over-concentrated flow maps true-posterior points to a LARGER base
        # radius: r^2 is inflated, so D is many floors and r2_excess > 0.
        rng = np.random.default_rng(1)
        d = 6
        r2 = 1.8 * rng.chisquare(d, size=20000)  # too-narrow flow: radii inflated
        out = ks_chi2_base(r2, d, compute_floor=True)
        assert out["ks_over_floor"] > 5
        assert out["r2_excess"] > 1.5

    def test_floor_off_by_default(self):
        # D_chi2 is reported as a distance: the optional floor is not computed
        # unless requested, and the statistic itself is unaffected.
        r2 = np.random.default_rng(4).chisquare(6, size=5000)
        out = ks_chi2_base(r2, 6)
        assert out["floor"] is None
        assert out["ks_over_floor"] is None
        assert np.isfinite(out["ks"]) and np.isfinite(out["r2_excess"])

    def test_floor_is_distribution_free(self):
        # The one-sample floor depends only on the weights, not the statistic, so
        # passing the same weights (precomputed) reproduces it.
        rng = np.random.default_rng(2)
        w = rng.random(5000)
        floor = ks_one_sample_floor(w)
        out = ks_chi2_base(rng.chisquare(6, size=5000), 6, weights=w, floor=floor)
        assert out["floor"] == floor

    def test_weights_and_nonfinite(self):
        # Non-finite radii count conservatively at the high-radius end (chi2 -> 1)
        # and are excluded from the finite mean; negative weights are rejected.
        r2 = np.concatenate([np.full(10, np.inf), np.random.default_rng(3).chisquare(6, 90)])
        out = ks_chi2_base(r2, 6)
        assert np.isfinite(out["mean_r2"])
        with pytest.raises(ValueError, match="non-negative"):
            ks_chi2_base(np.ones(4), 6, weights=np.array([-1.0, 1, 1, 1]))


def test_diagnostics_do_not_require_jax():
    """Scoring an emulator must work without the training stack."""
    import sys

    assert "jax" not in sys.modules
    assert "margarine" not in sys.modules
