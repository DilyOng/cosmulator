"""Measures of how faithfully an emulator reproduces its target.

A trained flow always produces samples. Whether those samples are the posterior
is a separate question, and one that is easy not to ask: an emulator that is
subtly over-dispersed looks entirely healthy until its output is used for
inference. These diagnostics exist so that every emulator carries evidence of
its own fidelity, and so that a bad one can be identified automatically rather
than by eye.

The functions here operate on plain arrays of samples. They neither train nor
load models, and so require no JAX; given samples from an emulator and samples
from its target, any of them can be computed on a laptop.
"""

import numpy as np


def _normalised_weights(weights, size):
    """Return finite, normalised weights, defaulting to uniform.

    Parameters
    ----------
    weights : array_like or None
        Per-sample weights, or None for uniform weighting.
    size : int
        Number of samples the weights must cover.

    Returns
    -------
    numpy.ndarray
        Weights summing to one.

    Raises
    ------
    ValueError
        If the weights do not match the samples, or sum to zero.
    """
    if weights is None:
        return np.full(size, 1.0 / size)
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (size,):
        raise ValueError(f"weights have shape {weights.shape}, expected ({size},)")
    if np.any(weights < 0):
        raise ValueError("weights must be non-negative")
    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("weights must be finite and sum to a positive value")
    return weights / total


def self_consistency(log_prob_at_target, log_prob_at_emulated, weights=None):
    r"""Compare the emulator's density at its own samples and at the target's.

    For a flow :math:`q` approximating a posterior :math:`P`, the quantity

    .. math::
        \Delta\log p = E_q[\log q] - E_P[\log q]

    vanishes when the two distributions agree. It is cheap, needs only the
    flow's own density, and is signed: a negative value indicates the emulator
    spreads probability more widely than the target, which is the failure mode
    that flatters an emulator by making it look conservative.

    Parameters
    ----------
    log_prob_at_target : array_like
        The emulator's log density evaluated at samples from the target.
    log_prob_at_emulated : array_like
        The emulator's log density evaluated at its own samples.
    weights : array_like, optional
        Weights for the target samples. Nested sampling output is weighted, and
        ignoring that biases the comparison.

    Returns
    -------
    dict
        ``dlogp`` and its absolute value, plus the two expectations that formed
        it, so that a surprising result can be diagnosed without recomputing.

    Notes
    -----
    Non-finite densities are dropped before averaging. A flow evaluated far
    into the tails can legitimately return ``-inf``, and discarding those
    points is preferable to propagating a NaN through the whole metric.
    """
    at_target = np.asarray(log_prob_at_target, dtype=float)
    at_emulated = np.asarray(log_prob_at_emulated, dtype=float)

    w = _normalised_weights(weights, at_target.size)
    finite = np.isfinite(at_target)
    if not finite.any():
        raise ValueError("no finite log densities at the target samples")
    e_target = float(np.sum(w[finite] * at_target[finite]) / np.sum(w[finite]))

    finite_emulated = np.isfinite(at_emulated)
    if not finite_emulated.any():
        raise ValueError("no finite log densities at the emulated samples")
    e_emulated = float(np.mean(at_emulated[finite_emulated]))

    dlogp = e_emulated - e_target
    return {
        "dlogp": dlogp,
        "abs_dlogp": abs(dlogp),
        "E_q_logq": e_emulated,
        "E_P_logq": e_target,
    }


def ks_logp(log_prob_at_target, log_prob_at_emulated, weights=None):
    r"""Kolmogorov--Smirnov test on the emulator log-density.

    The recommended scalar certification of an emulated posterior. For a flow
    :math:`q` approximating a posterior :math:`P`, the one-dimensional statistic
    :math:`z = \log q(\theta)` has, when :math:`q = P`, the *same* distribution
    whether :math:`\theta` is drawn from :math:`P` or from :math:`q`. Comparing
    those two distributions of :math:`z` with a two-sample Kolmogorov--Smirnov
    test therefore certifies the emulator using only its own density: no density
    estimation, no re-running of anything, and in one dimension rather than the
    full parameter space.

    This is the multidimensional-KS idea of Harrison et al. (2015,
    :arxiv:`1404.7735`) specialised to the posterior-density coordinate -- the
    coordinate their highest-probability-density mapping is monotonic in -- and
    the self-consistency check used by ``margarine`` (Bevins et al.,
    :arxiv:`2205.12841`). Unlike :func:`knn_kl_divergence`, whose k-NN density
    estimate needs many samples and so breaks on weakly constrained (few-sample)
    posteriors for reasons unrelated to the emulator, this statistic is
    one-dimensional and uses the analytic flow density, so it stays well behaved
    when the target chain is small.

    Parameters
    ----------
    log_prob_at_target : array_like
        The emulator log density :math:`\log q` evaluated at samples drawn from
        the target (e.g. a nested-sampling chain).
    log_prob_at_emulated : array_like
        The emulator log density :math:`\log q` evaluated at the emulator's own
        samples.
    weights : array_like, optional
        Weights for the target samples. Nested-sampling output is weighted, and
        ignoring that biases the comparison.

    Returns
    -------
    dict
        ``ks`` -- the two-sample KS statistic :math:`D` on :math:`\log q`
        (``0`` = identical distributions), the effect size to certify on;
        ``ks_at_logp`` and ``ks_cdf_level`` -- where the mismatch lives, the
        :math:`\log q` value at the maximum separation and the target CDF level
        there (near ``0`` = low-density tail, near ``1`` = high-density core);
        ``pvalue`` -- an asymptotic two-sample p-value from the weighted target's
        effective sample size, **heuristic only** (the weighted-ECDF null is not
        the classical KS null and nested-sampling draws are not i.i.d.), so do
        not gate a verdict on it; ``n_eff`` -- that effective sample size;
        ``max_weight`` -- the largest normalised target weight, a check that the
        asymptotics are not dominated by a few points; and ``E_q_logq``,
        ``E_P_logq``, ``dlogp`` echoing :func:`self_consistency` for a signed
        read of the direction of any mismatch (``dlogp > 0`` is consistent with
        an over-concentrated emulator, though it is not uniquely a width error).

    Notes
    -----
    Non-finite densities (a flow can legitimately return ``-inf`` far into the
    tails) are dropped before the test. The same ``log q`` must be used for both
    inputs for the test to be valid -- pass one emulator's density evaluated on
    both sample sets, which :meth:`cosmulator.ensemble.EnsembleEmulator.ks_logp`
    does for you.
    """
    at_target = np.asarray(log_prob_at_target, dtype=float)
    at_emu = np.asarray(log_prob_at_emulated, dtype=float)
    wt = _normalised_weights(weights, at_target.size)

    # Keep non-finite TARGET log-densities instead of dropping them: a truth point
    # where the emulator density underflows (log q -> -inf) is real posterior mass
    # in the emulator's near-zero-density region -- a genuine mismatch that must
    # count toward D, not be discarded (dropping it flatters the emulator). NaN
    # (undefined density) is mapped to -inf (zero density), the lowest rank; -inf
    # is order-able, so the weighted ECDF and KS below are well defined.
    zt = np.where(np.isnan(at_target), -np.inf, at_target)
    nonfinite_target_frac = float(wt[~np.isfinite(zt)].sum())
    # Emulator draws come from q, so their log q is finite; drop any pathological
    # non-finite emulator value (a numerical glitch, not a truth-mass signal).
    fe = np.isfinite(at_emu)
    if not fe.any():
        raise ValueError("no finite emulator log densities")
    ze = at_emu[fe]
    nonfinite_emu_frac = float(1.0 - fe.mean())
    we = np.full(ze.size, 1.0 / ze.size)

    # weighted two-sample KS on the 1D log-density projection: build weighted
    # empirical CDFs on the pooled grid and take their largest separation.
    grid = np.sort(np.concatenate([zt, ze]))
    ot = np.argsort(zt)
    cdf_t = np.concatenate([[0.0], np.cumsum(wt[ot])])
    f_t = cdf_t[np.searchsorted(zt[ot], grid, side="right")]
    oe = np.argsort(ze)
    cdf_e = np.concatenate([[0.0], np.cumsum(we[oe])])
    f_e = cdf_e[np.searchsorted(ze[oe], grid, side="right")]
    sep = np.abs(f_t - f_e)
    imax = int(np.argmax(sep))
    ks = float(sep[imax])
    ks_at_logp = float(grid[imax])
    ks_cdf_level = float(f_t[imax])

    # asymptotic two-sample p-value from the weighted target's effective size.
    # HEURISTIC ONLY: the weighted-ECDF null is not the classical KS null and NS
    # draws are not i.i.d., so certify on the effect size (ks / dlogp), not on p.
    ess_t = float(1.0 / np.sum(wt ** 2))
    n_eff = ess_t * ze.size / (ess_t + ze.size)
    try:
        from scipy.special import kolmogorov
        pvalue = float(kolmogorov(np.sqrt(n_eff) * ks))
    except Exception:
        pvalue = None

    # expectations for the signed dlogp use the FINITE target points only, so a
    # handful of -inf (zero-density) truth points do not drive the mean to -inf;
    # their effect is already captured by the KS statistic above.
    finite_t = np.isfinite(zt)
    wtf = wt[finite_t]
    e_target = float(np.sum(wtf * zt[finite_t]) / wtf.sum()) if wtf.sum() > 0 else float("nan")
    e_emu = float(np.mean(ze))
    return {
        "ks": ks,
        "ks_at_logp": ks_at_logp,
        "ks_cdf_level": ks_cdf_level,
        "pvalue": pvalue,
        "n_eff": float(n_eff),
        "max_weight": float(wt.max()),
        "nonfinite_target_frac": nonfinite_target_frac,
        "nonfinite_emu_frac": nonfinite_emu_frac,
        "E_q_logq": e_emu,
        "E_P_logq": e_target,
        "dlogp": e_emu - e_target,
    }


def _weighted_ks_vs_uniform(u, weights):
    """Weighted one-sample KS of PIT values ``u`` in [0, 1] against Uniform(0, 1).

    For the step ECDF versus the continuous identity CDF :math:`F(x)=x`, the
    supremum of :math:`|S_N - F|` is attained at a jump, on one side or the
    other, so both the value at each jump (``cum``) and just before it (``prev``)
    are checked. ``weights`` must already be normalised to sum to one.
    """
    o = np.argsort(u)
    us = u[o]
    ws = weights[o]
    cum = np.cumsum(ws)
    prev = cum - ws
    return float(max(np.max(np.abs(cum - us)), np.max(np.abs(prev - us))))


def ks_one_sample_floor(weights, reps=400, seed=0, quantile=95.0):
    r"""Distribution-free null floor for a weighted one-sample KS statistic.

    Under :math:`H_0` any continuous statistic maps to Uniform(0, 1) by the
    probability-integral transform, so the null of a weighted one-sample KS test
    depends only on the weight template and the sample size, not on the reference
    distribution. This simulates it by drawing uniforms against the given
    weights and taking the ``quantile``-th percentile (95 by default).
    """
    w = _normalised_weights(weights, np.asarray(weights).size)
    rng = np.random.default_rng(seed)
    n = w.size
    draws = [_weighted_ks_vs_uniform(rng.random(n), w) for _ in range(reps)]
    return float(np.percentile(draws, quantile))


def ks_chi2_base(radius_sq, dof, weights=None, floor=None, compute_floor=False):
    r"""Analytic one-sample KS test of a base-space squared radius against chi^2.

    A normalising flow :math:`q` defines :math:`\theta = T^{-1}(u)` with a
    standard-normal base :math:`u \sim \mathcal N(0, I_d)`, so if
    :math:`\theta \sim q` then the squared base radius
    :math:`r^2 = \lVert T(\theta)\rVert^2 \sim \chi^2_d` *exactly*. Pushing a
    posterior chain through :math:`T` and testing :math:`r^2` against the
    analytic :math:`\chi^2_d` CDF is therefore a genuine one-sample
    Kolmogorov--Smirnov test with a closed-form reference. Unlike :func:`ks_logp`,
    whose reference density ordering is estimated from a finite set of emulator
    draws (and so is algebraically a two-sample test against them), this test
    needs no Monte-Carlo reference at all.

    The signed mean :math:`\langle r^2\rangle` relative to :math:`d` is an
    interpretable over-concentration measure: :math:`\langle r^2\rangle > d`
    means the posterior is more spread than the flow represents, i.e. the flow is
    too narrow. It is the analytic analogue of the :func:`self_consistency`
    ``dlogp``.

    Parameters
    ----------
    radius_sq : array_like
        Squared base-space radii of posterior samples pushed through the flow's
        forward map :math:`T`.
    dof : int
        The base-space dimension :math:`d` (degrees of freedom of the chi^2).
    weights : array_like, optional
        Weights for the samples (nested-sampling output is weighted).
    floor : float, optional
        A precomputed distribution-free floor (see :func:`ks_one_sample_floor`).
        Pass it in when testing several flows against the same weighted chain, to
        avoid recomputing an identical floor.
    compute_floor : bool, optional
        If ``True`` and no ``floor`` is passed, compute the distribution-free null
        floor here. Default ``False``: the statistic :math:`D_{\chi^2}` is reported
        as a distance, and ``floor``/``ks_over_floor`` are returned as ``None``. The
        floor is an optional diagnostic, not part of the headline certification.

    Returns
    -------
    dict
        ``ks`` -- the one-sample KS statistic against :math:`\chi^2_d`
        (``0`` = perfect); ``mean_r2`` -- the weighted mean squared radius over
        finite points; ``r2_excess`` -- ``mean_r2 - dof`` (``> 0`` =
        over-concentrated); ``dof``. When a floor is available (passed in or
        ``compute_floor=True``), ``floor`` -- the p95 null floor -- and
        ``ks_over_floor`` -- their ratio -- are also returned; otherwise both are
        ``None``.
    """
    from scipy.stats import chi2

    r2 = np.asarray(radius_sq, dtype=float)
    w = _normalised_weights(weights, r2.size)
    # A non-finite radius is a point mapped infinitely far into the base tail;
    # count it conservatively at the extreme high-radius end (chi2 CDF -> 1).
    u = chi2.cdf(np.where(np.isfinite(r2), r2, np.inf), df=dof)
    ks = _weighted_ks_vs_uniform(u, w)
    if floor is None and compute_floor:
        floor = ks_one_sample_floor(w)
    fin = np.isfinite(r2)
    mean_r2 = (
        float(np.sum(w[fin] * r2[fin]) / w[fin].sum()) if fin.any() else float("nan")
    )
    out = {
        "ks": ks,
        "mean_r2": mean_r2,
        "r2_excess": mean_r2 - dof,
        "dof": int(dof),
    }
    if floor is not None:
        out["floor"] = float(floor)
        out["ks_over_floor"] = ks / floor if floor > 0 else float("inf")
    else:
        out["floor"] = None
        out["ks_over_floor"] = None
    return out


def forward_kl(log_prob_at_target, target_samples, weights=None):
    r"""Forward Kullback--Leibler divergence from the target to the emulator.

    For a target posterior :math:`P` and an emulator :math:`q`,

    .. math::
        D_{\mathrm{KL}}(P\,\|\,q) = -H(P) - E_P[\log q]
                                  = H(P, q) - H(P),

    reported in nats. Unlike :func:`self_consistency`, this is a genuine
    divergence: it is non-negative, zero only when the emulator equals the
    target, and it *cannot* be made small by over-dispersion. That makes it the
    metric to minimise when tuning an emulator; the signed self-consistency
    :math:`\Delta\log p` can be driven towards zero by an over-broad flow, and
    so rewards the very failure it is meant to catch.

    The cross-entropy :math:`H(P, q) = -E_P[\log q]` is computed exactly from
    the flow's own density at the target samples. The entropy :math:`H(P)` is
    not available for a nuisance-marginalised posterior, so it is estimated by
    the Gaussian entropy of the target's covariance,
    :math:`\tfrac12\ln[(2\pi e)^d \det\Sigma]`. Because a Gaussian has the
    largest entropy of any distribution with a given covariance, this
    *overestimates* :math:`H(P)`, so **when the emulator has finite density at
    every target sample** the returned value is a **lower bound** on the true
    forward KL --- tight when the target is close to Gaussian, as marginal
    cosmological posteriors usually are. Where the emulator's density underflows
    at some target samples those points are floored (see Notes) rather than
    dropped, and the fraction of target weight affected is returned as
    ``missed_mass_frac`` so the failure is visible without distorting the score.

    Parameters
    ----------
    log_prob_at_target : array_like, shape (n,)
        The emulator's log density evaluated at the ``n`` target samples.
    target_samples : array_like, shape (n, d)
        The target samples themselves, used for the covariance in :math:`H(P)`.
    weights : array_like, optional
        Weights for the target samples. Nested sampling output is weighted, and
        ignoring that biases both the cross-entropy and the covariance.

    Returns
    -------
    dict
        ``forward_kl`` (the lower bound, in nats), the ``cross_entropy`` and
        ``entropy_gaussian`` terms that formed it, and ``missed_mass_frac`` --
        the fraction of target weight at which the emulator's density
        underflowed -- so a value can be diagnosed without recomputing.

    Raises
    ------
    ValueError
        If the densities and samples disagree in length, the target covariance
        is not positive definite, or no target sample has finite density.

    Notes
    -----
    Non-finite densities are **floored, not dropped, and not given an unphysical
    penalty**. A normalising flow with a Gaussian base has infinite support and
    never assigns true-zero density, so a ``-inf`` at a target sample is
    numerical underflow in the far tail, not a genuinely missed mode. Dropping
    such points, as :func:`self_consistency` does for its symmetric quantity,
    would flatter a mode-collapsed flow; but assigning a huge fixed penalty
    (e.g. ``-1e6``) is equally wrong -- a fraction of a percent of tail weight
    then contributes hundreds of nats and swamps the real signal, leaving the
    score flat and useless for optimisation. Instead each underflowed density is
    floored 50 nats below the *median* finite log density. The median tracks the
    bulk scale (so the floor adapts to dimension) and, unlike the raw minimum, is
    immune to numerical-outlier finite values -- a flow on a degenerate posterior
    can return finite garbage such as ``-1e33`` at an outlier, and flooring at the
    minimum would adopt it and inflate the divergence to ``~1e30``. Any such
    absurd finite value is clipped to the floor as well. The floor is bounded, so
    a benign tail underflow (tiny weight) is negligible, while a genuinely missed
    mode (high weight underflowing) is still penalised in proportion to its
    weight -- and ``missed_mass_frac`` reports the fraction regardless, so mode
    collapse is never hidden.
    """
    at_target = np.asarray(log_prob_at_target, dtype=float)
    samples = np.atleast_2d(np.asarray(target_samples, dtype=float))
    n, d = samples.shape
    if at_target.shape != (n,):
        raise ValueError(
            f"log densities have shape {at_target.shape}, expected ({n},) "
            f"to match the target samples"
        )

    w = _normalised_weights(weights, n)
    # Floor, rather than drop, a non-finite log density, so a genuinely missed mode
    # is still penalised in proportion to its weight, but a flow with infinite
    # support (whose -inf is mere numerical underflow in the far tail) is not
    # assigned an unphysical, signal-swamping penalty. The floor is the least-likely
    # *finite* density the emulator can evaluate here; a benign tail underflow then
    # carries negligible weight, while a high-weight miss carries a large one. The
    # fraction of target weight that underflowed is returned as ``missed_mass_frac``.
    finite = np.isfinite(at_target)
    if not finite.any():
        raise ValueError("no finite log densities at the target samples")
    # Floor 50 nats below the MEDIAN finite log density. The median tracks the bulk
    # density scale (so the floor adapts to dimension) and, unlike the raw minimum,
    # is immune to numerical-outlier finite values -- a flow on a degenerate
    # posterior can return finite garbage (e.g. -1e33) at an outlier, and flooring
    # at the minimum would adopt it and blow the divergence up to ~1e30. Clip both
    # non-finite densities and any absurdly-negative finite value to this floor.
    floor = float(np.median(at_target[finite]) - 50.0)
    floored = np.where(finite & (at_target > floor), at_target, floor)
    missed_mass = float(w[~finite].sum())
    cross_entropy = -float(np.sum(w * floored))

    mean = w @ samples
    centred = samples - mean
    cov = (centred * w[:, None]).T @ centred
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0:
        raise ValueError("target covariance is not positive definite")
    entropy_gaussian = 0.5 * (d * (1.0 + np.log(2.0 * np.pi)) + logdet)

    return {
        "forward_kl": float(cross_entropy - entropy_gaussian),
        "cross_entropy": float(cross_entropy),
        "entropy_gaussian": float(entropy_gaussian),
        "missed_mass_frac": missed_mass,
    }


def moment_error(target_samples, emulated_samples, weights=None):
    """Compare the first two moments of the target and the emulator.

    Reported per parameter and averaged. Where
    :func:`self_consistency` gives one number for the whole distribution, this
    says which parameters are wrong and in what way, which is what a user needs
    in order to act on a poor score.

    Parameters
    ----------
    target_samples : array_like, shape (n, d)
        Samples from the target distribution.
    emulated_samples : array_like, shape (m, d)
        Samples drawn from the emulator. Need not match ``n``.
    weights : array_like, optional
        Weights for the target samples.

    Returns
    -------
    dict
        Per-parameter ``bias_sigma`` and ``width_error_pct`` arrays, and their
        mean absolute values. Bias is expressed in units of the target's own
        standard deviation so that parameters with different scales can be
        compared and a single tolerance applied across them.

    Raises
    ------
    ValueError
        If the two sample sets have different dimensionality, or a target
        parameter has zero spread.
    """
    target = np.atleast_2d(np.asarray(target_samples, dtype=float))
    emulated = np.atleast_2d(np.asarray(emulated_samples, dtype=float))
    if target.shape[1] != emulated.shape[1]:
        raise ValueError(
            f"dimension mismatch: target has {target.shape[1]} parameters, "
            f"emulated has {emulated.shape[1]}"
        )

    w = _normalised_weights(weights, target.shape[0])
    target_mean = w @ target
    target_std = np.sqrt(w @ (target - target_mean) ** 2)
    # A constant parameter yields a standard deviation of order machine epsilon
    # rather than exactly zero, so an absolute test against zero passes and the
    # bias below divides by ~1e-16. Compare against the parameter's own scale.
    scale = np.maximum(np.abs(target_mean), 1.0)
    if not np.all(target_std > 1e-12 * scale):
        raise ValueError(
            "a target parameter has zero spread; cannot express bias in "
            "units of its standard deviation"
        )

    bias = (emulated.mean(axis=0) - target_mean) / target_std
    width = 100.0 * (emulated.std(axis=0) - target_std) / target_std
    return {
        "bias_sigma": bias.tolist(),
        "width_error_pct": width.tolist(),
        "mean_abs_bias_sigma": float(np.mean(np.abs(bias))),
        "mean_abs_width_err_pct": float(np.mean(np.abs(width))),
    }


def equal_weight_resample(samples, weights, size=None, seed=0):
    """Systematic (low-variance) resample of a weighted set to equal weights.

    The k-NN KL estimator wants unit-weight draws from the posterior, not the
    weighted nested-sampling points. Systematic resampling picks one point per
    equal-mass stratum of the CDF, so it reproduces the weighted distribution
    with far less noise than i.i.d. multinomial resampling.

    Parameters
    ----------
    samples : array_like, shape (n, d)
        Weighted samples.
    weights : array_like, shape (n,)
        Non-negative weights (need not be normalised).
    size : int, optional
        Number of equal-weight samples to return. Defaults to the effective
        sample size (rounded), which is the honest amount of independent
        information the weighted set carries.
    seed : int
        Seed for the single random offset.

    Returns
    -------
    numpy.ndarray, shape (size, d)
        Unit-weight samples.
    """
    samples = np.atleast_2d(np.asarray(samples, dtype=float))
    w = np.asarray(weights, dtype=float)
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    cdf = np.cumsum(w)
    cdf /= cdf[-1]
    if size is None:
        size = int(round(effective_sample_size(w)))
    size = max(int(size), 1)
    u = (np.random.default_rng(seed).random() + np.arange(size)) / size
    idx = np.searchsorted(cdf, u)
    idx = np.clip(idx, 0, len(samples) - 1)
    return samples[idx]


def knn_kl_divergence(p_samples, q_samples, k=5, standardise=True, eps=1e-12):
    r"""k-nearest-neighbour estimate of ``D_KL(P || Q)`` from two sample sets.

    This is the honest headline measure of emulator accuracy: the divergence
    between the *true* marginal posterior samples ``P`` and the *emulated*
    samples ``Q``, computed directly in the parameter space of interest (e.g. the
    six cosmological parameters), with no nuisances and no prior-volume term. It
    is the two-sample Wang--Kulkarni--Verdu / Perez-Cruz estimator

    .. math::
        \hat D_{KL}(P\|Q) = \frac{d}{n}\sum_{i=1}^{n}
            \log\frac{\nu_k(i)}{\rho_k(i)} + \log\frac{m}{n-1},

    where ``rho_k(i)`` is the distance from ``P_i`` to its ``k``-th neighbour
    within ``P`` (excluding itself) and ``nu_k(i)`` the distance to its ``k``-th
    neighbour in ``Q``. The two hard-boundary biases that wreck a
    single-sample entropy estimate cancel here, because ``P`` and ``Q`` share the
    same bounded support. A perfect emulator gives an estimate near zero (small
    negative values are ordinary estimator noise when ``P`` and ``Q`` match).

    Unlike anesthetic's nested-sampling ``D_KL`` (the thermodynamic information
    gain against the prior over *all* sampled dimensions, nuisances included),
    this does not conflate the model's information content with the emulator's
    fidelity.

    Parameters
    ----------
    p_samples : array_like, shape (n, d)
        Equal-weight samples from the true distribution ``P`` (see
        :func:`equal_weight_resample`).
    q_samples : array_like, shape (m, d)
        Equal-weight samples from the emulator ``Q``.
    k : int
        Neighbour rank. Larger ``k`` lowers variance at some bias cost; the
        bias-correction terms cancel between the two sets for a shared ``k``.
    standardise : bool
        Standardise both sets by ``P``'s mean and standard deviation before the
        neighbour search. KL is invariant under this shared affine map, but the
        estimator is better behaved when distances are isotropic.
    eps : float
        Floor on neighbour distances, to avoid ``log 0`` from duplicate points.

    Returns
    -------
    float
        The estimated ``D_KL(P || Q)`` in nats.
    """
    from scipy.spatial import cKDTree

    P = np.atleast_2d(np.asarray(p_samples, dtype=float))
    Q = np.atleast_2d(np.asarray(q_samples, dtype=float))
    n, d = P.shape
    m, dq = Q.shape
    if d != dq:
        raise ValueError(f"dimensionality mismatch: P has {d}, Q has {dq}")
    if n <= k or m < k:
        raise ValueError(f"need more than k={k} samples in each set (n={n}, m={m})")

    if standardise:
        mu = P.mean(axis=0)
        sd = P.std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        P = (P - mu) / sd
        Q = (Q - mu) / sd

    # rho: k-th neighbour within P (query k+1, drop the self match at rank 0)
    rho = cKDTree(P).query(P, k=k + 1)[0][:, k]
    # nu: k-th neighbour of each P_i in Q
    nu = cKDTree(Q).query(P, k=k)[0]
    nu = nu[:, k - 1] if k > 1 else nu
    rho = np.maximum(rho, eps)
    nu = np.maximum(nu, eps)
    return float(d * np.mean(np.log(nu / rho)) + np.log(m / (n - 1.0)))


def effective_sample_size(weights):
    r"""Return the effective number of independent samples in a weighted set.

    Nested sampling chains carry many points of negligible weight, so the
    nominal length of a chain badly overstates how much the flow can learn
    from it. This is the number that matters when deciding whether a chain is
    worth training on.

    Parameters
    ----------
    weights : array_like
        Per-sample weights. Need not be normalised.

    Returns
    -------
    float
        Kish's effective sample size, :math:`(\sum w)^2 / \sum w^2`.
    """
    w = np.asarray(weights, dtype=float)
    w = w[np.isfinite(w) & (w > 0)]
    if w.size == 0:
        return 0.0
    return float(w.sum() ** 2 / np.square(w).sum())
