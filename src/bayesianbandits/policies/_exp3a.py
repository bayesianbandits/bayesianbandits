"""
EXP3.A: An average-based, anytime variant of EXP3 for adversarial and non-stationary bandits.

This module implements EXP3.A, which maintains the adversarial robustness of EXP3
while using average rewards instead of cumulative sums, enabling better adaptivity
and numerical stability.
"""

from typing import List, Optional, Tuple, Union, overload

import numpy as np
from numpy.typing import NDArray

from .._arm import Arm, ContextType, TokenType
from .._draw_kind import DrawKind
from ._base import PolicyDefaultUpdate

#: Log-time trapezoid step for the slot integrals: 1e-10 relative error
#: at 0.25, 1e-5 at 0.5
_SLOT_STEP = 0.25
#: Polynomial-table cells per chunk of contexts, ``(n_arms, n, k, points)``
_SLOT_CELLS = 2**20


def _draw_slates(
    probs: NDArray[np.float64], top_k: int, rng: np.random.Generator
) -> List[NDArray[np.intp]]:
    """Per context, ``min(top_k, n_arms)`` arms drawn without replacement
    from ``probs[:, c]``; ``probs`` is ``(n_arms, n_contexts)``."""
    n_arms = probs.shape[0]
    k = min(top_k, n_arms)
    slates: List[NDArray[np.intp]] = []
    for context_probs in probs.T:
        if np.count_nonzero(context_probs) >= k:
            slates.append(rng.choice(n_arms, size=k, replace=False, p=context_probs))
            continue
        # every positive arm, padded with uniform zero-probability arms and
        # shuffled, so each slot is uniform over the slate
        non_zero = np.flatnonzero(context_probs > 0)
        zero = np.flatnonzero(context_probs == 0)
        indices = np.concatenate(
            [non_zero, rng.choice(zero, size=k - non_zero.size, replace=False)]
        )
        rng.shuffle(indices)
        slates.append(indices)
    return slates


def _n_points(span: float) -> int:
    return int(np.ceil(span / _SLOT_STEP)) + 1


def _slot_probabilities(probs: NDArray[np.float64], k: int) -> NDArray[np.float64]:
    """``(n_contexts, k, n_arms)`` probability that ``_draw_slates`` puts
    each arm in each slot, ``k <= n_arms``.

    Drawing without replacement in proportion to ``p`` is an exponential
    race, each arm arriving at rate ``p_a``, so arm ``a`` fills slot ``j``
    with probability ``int p_a exp(-p_a t) P(N_a(t) = j) dt``, ``N_a(t)``
    the other arms arrived by ``t``. That count is Poisson-binomial, taken
    from prefix and suffix products of the arrival polynomials truncated
    at degree ``k - 1``, and the integral is a trapezoid in ``log t``."""
    n_arms, n_contexts = probs.shape
    out = np.empty((n_contexts, k, n_arms))
    out[:, 0] = probs.T
    if k == 1:
        return out
    short = np.count_nonzero(probs, axis=0) < k
    if short.any():
        # _draw_slates' padded branch: positive arms always in the slate
        nnz = np.count_nonzero(probs[:, short], axis=0)
        inclusion = np.where(probs[:, short] > 0, 1.0, (k - nnz) / (n_arms - nnz))
        out[short] = (inclusion / k).T[:, None, :]
    race = np.flatnonzero(~short)
    if race.size == 0:
        return out

    # t from 1e-6 (the rates sum to one) to 40 / p_k, in logs so a tiny
    # p_k cannot overflow; sorted so each chunk sizes its grid to its own
    with np.errstate(divide="ignore"):
        log_p = np.log(probs[:, race])
    span = np.log(40e6) + np.partition(-log_p, k - 1, axis=0)[k - 1]
    order = np.argsort(span)
    chunk = max(1, _SLOT_CELLS // (n_arms * k * _n_points(span.max())))
    # (i, j - i) for j = 1..k-1: the anti-diagonals of the (k, k) products
    diag_m, diag_i = np.tril_indices(k)
    diag_m -= diag_i
    diag_starts = np.cumsum(np.arange(k))
    for start in range(0, race.size, chunk):
        sub = order[start : start + chunk]
        ctx = race[sub]
        n_points = _n_points(span[sub].max())
        weights = np.full(n_points, 1.0)
        weights[[0, -1]] = 0.5
        log_t = np.log(1e-6) + np.linspace(0.0, 1.0, n_points) * span[sub, None]
        # (n_arms, n, points); clipped where the arm has surely arrived
        log_rate = np.take(log_p, sub, axis=1)[:, :, None] + log_t
        rate_t = np.exp(np.minimum(log_rate, 690.0))
        waiting = np.exp(-rate_t)
        arrived = -np.expm1(-rate_t)

        # (n_arms, n, k, points), so the slot sums are one batched matmul
        w = waiting[:, :, None, :]
        r = arrived[:, :, None, :]
        prefix = np.zeros((n_arms, sub.size, k, n_points))
        prefix[0, :, 0] = 1.0
        for a in range(1, n_arms):
            np.multiply(prefix[a - 1], w[a - 1], out=prefix[a])
            prefix[a, :, 1:] += prefix[a - 1, :, :-1] * r[a - 1]
        suffix = np.zeros_like(prefix)
        suffix[-1, :, 0] = 1.0
        for a in range(n_arms - 2, -1, -1):
            np.multiply(suffix[a + 1], w[a + 1], out=suffix[a])
            suffix[a, :, 1:] += suffix[a + 1, :, :-1] * r[a + 1]

        # t p_a exp(-p_a t): the density in log t
        prefix *= (rate_t * waiting * weights)[:, :, None, :]
        pairs = (prefix @ suffix.swapaxes(-1, -2))[:, :, diag_i, diag_m]
        slots = np.add.reduceat(pairs, diag_starts, axis=-1)[:, :, 1:]
        out[ctx, 1:] = (
            slots.transpose(1, 2, 0) * (span[sub] / (n_points - 1))[:, None, None]
        )
    return out


class EXP3A(PolicyDefaultUpdate[ContextType, TokenType]):
    """
    EXP3.A: Average-based anytime variant of EXP3 for adversarial bandits.

    This algorithm provides adversarial robustness while solving several practical
    limitations of traditional adversarial bandit algorithms like EXP3/EXP4.

    At each round the algorithm computes arm selection probabilities from
    exponential weights over estimated average rewards:

    .. math::

        P_t(a) = (1 - \\gamma)\\,
        \\frac{\\exp\\bigl(\\eta\\,\\hat{\\mu}_a(x_t)\\bigr)}
        {\\sum_{j}\\exp\\bigl(\\eta\\,\\hat{\\mu}_j(x_t)\\bigr)}
        \\;+\\; \\frac{\\gamma}{K}

    where :math:`\\hat{\\mu}_a(x_t)` is the Monte Carlo posterior mean for
    arm :math:`a` in context :math:`x_t`. After observing reward
    :math:`r_t`, the selected arm's learner is updated with
    importance-weighted observations:

    .. math::

        w_t = \\frac{1}{P_t(a_t) + \\gamma_{\\mathrm{ix}}}

    The IX (Implicit eXploration) regularisation :math:`\\gamma_{\\mathrm{ix}}`
    [2]_ replaces the forced-exploration mixture in classical EXP3.

    Core adversarial mechanism:

    - Importance weighting: Uses :math:`w = 1/(P(a) + \\gamma_{\\mathrm{ix}})` to debias reward estimates
    - Optional forced exploration: :math:`\\gamma`-mixing guarantees :math:`P(a) \\ge \\gamma/K` when ``gamma > 0``
    - No assumptions: Works with arbitrary reward sequences, including adversarial

    Algorithm variants:

    1. **EXP3-IX** (Neu, 2015) [2]_ - Default:
       - Set `gamma = 0` and `ix_gamma > 0` (default: eta/2)
       - No forced exploration (pure exponential weights)
       - Regularized importance weights: 1/(P(arm) + γ_ix)
       - Better empirical performance and high-probability bounds

    2. **Standard EXP3** (Auer et al., 2002) [1]_:
       - Set `gamma > 0` and `ix_gamma = 0`
       - Uses forced exploration via γ-mixing
       - Unbiased importance weights: 1/P(arm)

    Key practical advantages:

    1. **Contextual by default**: Handles contexts naturally through Bayesian
       learners without the complexity of explicit policy enumeration (EXP4)

    2. **Anytime algorithm**: No need to know time horizon T in advance or tune
       η based on expected runtime - just set η based on reward scale

    3. **Adaptive to change**: Tracks moving targets and changing adversaries
       by using this library's Bayesian learners, which support both sample
       weights and Bayesian forgetting via variance-increasing decay

    4. **Numerical stability**: Weights stay bounded by exp(η * max_reward),
       avoiding the numerical overflow issues of cumulative approaches

    When to use this algorithm:

    - Adversarial or non-stationary environments
    - Unknown or variable time horizons
    - Contextual problems where adversary can adapt based on context
    - Long-running experiments where numerical stability matters
    - When you need to detect and adapt to strategy changes

    The importance weighting ensures each learner estimates the average reward
    it would receive under uniform sampling, preventing adversaries from
    exploiting the algorithm's selection bias.

    Parameters
    ----------
    gamma : float, default=0.0
        Exploration rate for forced exploration, in [0, 1]. The selection
        distribution is the exponential weights mixed with the uniform at
        this weight, so each arm is pulled with probability at least γ/K
        when gamma > 0, and gamma=1 is uniform. Default is 0 (no forced
        exploration).
    eta : float, default=1.0
        Temperature for exponential weights. Higher values create sharper
        distinctions between arms. Unlike standard EXP3, doesn't need scaling
        with horizon since we use averages not sums.

        Note: The appropriate value of eta depends on the scale of your rewards.
        Larger reward scales require smaller eta values to avoid numerical issues
        and maintain meaningful exploration.
    ix_gamma : float or None, default=None
        Regularization parameter for importance weights. If None, defaults to
        eta/2 as recommended by Neu (2015). Use 0 for unbiased weights. IX stands for
        Implicit eXploration.

        Note: This is unfortunately also called "gamma" in Neu (2015),
        but it serves a different purpose than the exploration rate gamma. It does
        serve to encourage exploration, but by regularizing the importance
        weights (smaller updates, spend more time close to the prior for each arm) rather
        than by mixing exploration into the arm selection probabilities.
    samples : int, default=100
        Number of samples to use for computing expected rewards via Monte Carlo. Higher
        values improve accuracy but increase computational cost. The more parameters
        your Bayesian learners have, the more samples you may need to get stable estimates.


    References
    ----------
    .. [1] Auer, P., Cesa-Bianchi, N., Freund, Y., & Schapire, R. E. (2002).
       "The nonstochastic multiarmed bandit problem." SIAM Journal on Computing,
       32(1), 48-77.

    .. [2] Neu, G. (2015). "Explore no more: Improved high-probability regret
       bounds for non-stochastic bandits." Advances in Neural Information
       Processing Systems, 28.

    Examples
    --------
    EXP3-IX variant (default, recommended):

    >>> from bayesianbandits import Arm, NormalInverseGammaRegressor
    >>> from bayesianbandits import ContextualAgent
    >>>
    >>> # Create arms with Bayesian learners
    >>> arms = [
    ...     Arm(action_token=f"action_{i}",
    ...         learner=NormalInverseGammaRegressor())
    ...     for i in range(3)
    ... ]
    >>>
    >>> # Initialize EXP3-IX policy (default)
    >>> policy = EXP3A(eta=2.0)  # ix_gamma defaults to eta/2 = 1.0
    >>>
    >>> # Create agent
    >>> agent = ContextualAgent(arms, policy)

    Standard EXP3 with forced exploration:

    >>> # Initialize standard EXP3 policy
    >>> policy = EXP3A(gamma=0.1, eta=2.0, ix_gamma=0.0)
    >>>
    >>> # Create agent
    >>> agent = ContextualAgent(arms, policy)

    See Also
    --------
    ThompsonSampling : Randomized exploration via posterior sampling.
        Generally the default choice for stochastic environments.
    UpperConfidenceBound : Deterministic optimism via posterior quantiles.
        Explores more aggressively than Thompson sampling for uncertain arms.
    EpsilonGreedy : Simple exploration via random arm selection.
        Does not use posterior uncertainty to guide exploration.

    Notes
    -----
    **Regret bounds (standard setting).** In the classical non-stochastic
    :math:`K`-armed bandit with :math:`T` rounds, EXP3-IX achieves a
    high-probability regret bound of

    .. math::

        \\mathrm{Regret}(T) = O\\!\\left(\\sqrt{KT\\ln K}\\right)

    with appropriately tuned :math:`\\eta` and :math:`\\gamma_{\\mathrm{ix}}`
    [2]_. The original EXP3 with forced exploration achieves the same
    minimax rate in expectation [1]_.

    **Applicability to this library.** This implementation is inspired by
    EXP3/EXP3-IX but makes several practical modifications that affect
    the formal guarantees:

    - Uses average-based rewards instead of cumulative sums
    - Integrates with Bayesian learners rather than maintaining explicit
      per-round weight tables
    - Employs Monte Carlo estimation for expected rewards
    - Supports variance-increasing decay for non-stationary environments

    Under these modifications the classical regret bounds do not formally
    apply. However, the core adversarial-robustness mechanism---importance-
    weighted updates that debias reward estimates under non-uniform
    selection---is preserved, and the algorithm should be viewed as a
    practical variant that maintains the adversarial robustness intuition of
    EXP3 while adapting to contextual, anytime, and non-stationary settings.
    """

    def __init__(
        self,
        gamma: float = 0.0,
        eta: float = 1.0,
        ix_gamma: Union[float, None] = None,
        samples: int = 100,
    ):
        # gamma mixes the exponential weights toward uniform, so it is a
        # weight in [0, 1]. Past 1 the mixture runs backwards -- at
        # gamma=1.5 over three arms, an arm scoring +3 was played 2.7% of
        # the time and one scoring -3 was played 49% -- and it only
        # becomes an error, raised by numpy and naming no parameter, once
        # a probability actually goes negative.
        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f"gamma must be in [0, 1], got {gamma!r}")
        if eta <= 0:
            raise ValueError("eta must be positive")
        if ix_gamma is not None and ix_gamma < 0:
            raise ValueError("ix_gamma must be non-negative")

        self.gamma = gamma
        self.eta = eta
        self.samples = samples
        # Default to eta/2 as recommended by Neu (2015)
        self.ix_gamma = eta / 2.0 if ix_gamma is None else ix_gamma

    def __repr__(self) -> str:
        return f"EXP3A(gamma={self.gamma}, eta={self.eta}, ix_gamma={self.ix_gamma}, samples={self.samples})"

    #: Consumes only per-(arm, context) statistics, so iid marginal
    #: draws (``sample_marginal``) are exact for this policy.
    consumes = DrawKind.MARGINAL_ONLY

    @property
    def samples_needed(self) -> int:
        """Number of samples per arm per context needed for decision making."""
        return self.samples

    @overload
    def select(
        self,
        samples: NDArray[np.float64],  # Shape: (n_arms, n_contexts, samples_needed)
        arms: List[Arm[ContextType, TokenType]],
        rng: np.random.Generator,
        top_k: None = None,
    ) -> List[Arm[ContextType, TokenType]]: ...

    @overload
    def select(
        self,
        samples: NDArray[np.float64],  # Shape: (n_arms, n_contexts, samples_needed)
        arms: List[Arm[ContextType, TokenType]],
        rng: np.random.Generator,
        top_k: int,
    ) -> List[List[Arm[ContextType, TokenType]]]: ...

    def select(
        self,
        samples: NDArray[np.float64],  # Shape: (n_arms, n_contexts, samples_needed)
        arms: List[Arm[ContextType, TokenType]],
        rng: np.random.Generator,
        top_k: Optional[int] = None,
    ) -> Union[
        List[Arm[ContextType, TokenType]], List[List[Arm[ContextType, TokenType]]]
    ]:
        """Select arms based on pre-generated samples using EXP3A."""
        if top_k is None:
            return self.select_with_probabilities(samples, arms, rng)[0]
        slates = _draw_slates(self._probabilities(samples, len(arms)), top_k, rng)
        return [[arms[i] for i in slate] for slate in slates]

    @overload
    def select_with_probabilities(
        self,
        samples: NDArray[np.float64],  # Shape: (n_arms, n_contexts, samples_needed)
        arms: List[Arm[ContextType, TokenType]],
        rng: np.random.Generator,
        top_k: None = None,
    ) -> Tuple[List[Arm[ContextType, TokenType]], NDArray[np.float64]]: ...

    @overload
    def select_with_probabilities(
        self,
        samples: NDArray[np.float64],  # Shape: (n_arms, n_contexts, samples_needed)
        arms: List[Arm[ContextType, TokenType]],
        rng: np.random.Generator,
        top_k: int,
    ) -> Tuple[List[List[Arm[ContextType, TokenType]]], NDArray[np.float64]]: ...

    def select_with_probabilities(
        self,
        samples: NDArray[np.float64],  # Shape: (n_arms, n_contexts, samples_needed)
        arms: List[Arm[ContextType, TokenType]],
        rng: np.random.Generator,
        top_k: Optional[int] = None,
    ) -> Union[
        Tuple[List[Arm[ContextType, TokenType]], NDArray[np.float64]],
        Tuple[List[List[Arm[ContextType, TokenType]]], NDArray[np.float64]],
    ]:
        """Select one arm per context and return the ``(n_contexts, n_arms)``
        distribution it was drawn from: the propensities for IPS and
        doubly-robust offline evaluation.

        With ``top_k``, draw a slate per context without replacement in
        proportion to that distribution, as ``select`` does, and return the
        ``(n_contexts, min(top_k, n_arms), n_arms)`` probability of each
        arm in each slot (see :func:`_slot_probabilities`)."""
        probs = self._probabilities(samples, len(arms))
        if top_k is not None:
            slates = _draw_slates(probs, top_k, rng)
            return [[arms[i] for i in slate] for slate in slates], _slot_probabilities(
                probs, min(top_k, len(arms))
            )
        # Inverse-CDF draw, the same stream as rng.choice(p=...) per context
        cdf = np.cumsum(probs, axis=0)
        choices = (cdf <= rng.random(probs.shape[1]) * cdf[-1]).sum(axis=0)
        return list(map(arms.__getitem__, choices.tolist())), probs.T

    def _probabilities(
        self,
        samples: NDArray[np.float64],  # Shape: (n_arms, n_contexts, samples_needed)
        n_arms: int,
    ) -> NDArray[np.float64]:
        """Exponential-weights selection distribution, ``(n_arms, n_contexts)``."""
        # Mean over draws as a matvec: BLAS beats numpy's short-axis reduction.
        n_draws = samples.shape[-1]
        means = samples @ np.full(n_draws, 1.0 / n_draws)
        means[np.isnan(means)] = -np.inf  # a NaN arm scores worst
        best = means.max(axis=0)
        # the best arm's gap is zero even when it overflowed: inf - inf is NaN
        probs = np.zeros_like(means)
        np.subtract(means, best, out=probs, where=means != best)
        probs *= self.eta
        np.exp(probs, out=probs)
        probs *= (1 - self.gamma) / probs.sum(axis=0)
        probs += self.gamma / n_arms
        return probs

    def update(
        self,
        arm: Arm[ContextType, TokenType],
        X: ContextType,
        y: NDArray[np.float64],
        all_arms: List[Arm[ContextType, TokenType]],
        rng: np.random.Generator,
        sample_weight: Optional[NDArray[np.float64]] = None,
    ) -> None:
        """
        Update arm with importance-weighted reward.

        The importance weighting ensures unbiased estimates under adversarial
        reward generation, making the algorithm robust to arbitrary adversaries.

        Parameters
        ----------
        arm : Arm
            The arm that was pulled
        X : array-like of shape (n_samples, n_features)
            Context matrix
        y : array-like of shape (n_samples,)
            Observed rewards
        all_arms : List[Arm]
            All available arms (needed to recompute probabilities)
        rng : np.random.Generator
            Random number generator (unused but part of interface)
        sample_weight : Optional[NDArray[np.float64]], default=None
            Sample weights for each observation. If provided, these are
            multiplied with the importance weights.
        """
        # Recompute probabilities (stateless design); only per-arm means
        # are read, which is why this policy consumes MARGINAL_ONLY
        # TODO: This is not actually correct if top_k is used, but top_k is currently
        # stateless, so we have no idea what it was at the time of selection.
        # However, ix_gamma regularization bounds the error: even if the true selection
        # probability is much higher than the marginal probability (e.g., when k is large),
        # the importance weight is capped at 1/ix_gamma, preventing catastrophic updates.
        probs = self._probabilities(
            self._draw_samples(all_arms, X, self.samples), len(all_arms)
        )

        # Importance weighting: the key to adversarial robustness
        # This ensures each learner estimates E[reward | uniform sampling]
        arm_idx = all_arms.index(arm)
        importance_weights = 1.0 / (probs[arm_idx] + self.ix_gamma)

        if sample_weight is not None:
            importance_weights *= sample_weight

        arm.update(X, y, sample_weight=importance_weights)
