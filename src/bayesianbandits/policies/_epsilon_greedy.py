"""
Epsilon-greedy policy for Bayesian bandits.
"""

from typing import (
    Any,
    List,
    Optional,
    Tuple,
    Union,
    overload,
)

import numpy as np
from numpy.typing import NDArray

from .._arm import Arm, ContextType, TokenType
from .._draw_kind import DrawKind
from ._base import PolicyDefaultUpdate, _best_arm, _top_k_indices


def _means(samples: NDArray[np.float64]) -> NDArray[np.floating[Any]]:
    """``(n_arms, n_contexts)`` means over draws, shared by every path so
    their rounding, and so their argmax on near-ties, agree."""
    # a matvec: BLAS beats numpy's short-axis reduction
    return samples @ np.full(samples.shape[-1], 1.0 / samples.shape[-1])


class EpsilonGreedy(PolicyDefaultUpdate[ContextType, TokenType]):
    r"""
    Policy object for :math:`\varepsilon`-greedy selection.

    With probability :math:`1 - \varepsilon` the arm with the highest
    estimated posterior mean reward is selected (exploit); with probability
    :math:`\varepsilon` an arm is chosen uniformly at random (explore):

    .. math::

        a_t =
        \begin{cases}
        \arg\max_a \; \hat{\mu}_a(x_t)
            & \text{with probability } 1 - \varepsilon, \\
        \text{Uniform}\{1, \ldots, K\}
            & \text{with probability } \varepsilon,
        \end{cases}

    where :math:`\hat{\mu}_a(x_t) = \mathbb{E}_{\theta_a \mid
    \mathcal{D}_a}[g_a(\theta_a, x_t)]` is estimated via Monte Carlo with
    ``samples`` posterior draws.

    Parameters
    ----------
    epsilon : float, default=0.1
        Probability of exploration.
    samples : int, default=1000
        Number of posterior samples used to estimate the arm means.

    Examples
    --------
    >>> from bayesianbandits import Agent, Arm, NormalInverseGammaRegressor
    >>> from bayesianbandits import EpsilonGreedy
    >>>
    >>> arms = [
    ...     Arm(f"arm_{i}", learner=NormalInverseGammaRegressor())
    ...     for i in range(3)
    ... ]
    >>> agent = Agent(arms, EpsilonGreedy(epsilon=0.1))

    See Also
    --------
    ThompsonSampling : Randomized exploration via posterior sampling.
        Generally the default choice; explores proportionally to uncertainty.
    UpperConfidenceBound : Deterministic optimism via posterior quantiles.
        Explores more aggressively than Thompson sampling for uncertain arms.
    EXP3A : Adversarial robustness via importance-weighted updates.
        Use when reward generation may be adversarial or non-stochastic.

    Notes
    -----
    **Regret bounds (standard setting).** For a :math:`K`-armed stochastic
    bandit with fixed :math:`\varepsilon`, the expected regret is bounded by

    .. math::

        \mathbb{E}[\mathrm{Regret}(T)]
        \;\le\; \varepsilon\,T\,\Delta_{\max}
        \;+\; \sum_{a:\Delta_a>0}
        \frac{C}{\Delta_a}

    where :math:`\Delta_a = \mu^* - \mu_a` is the sub-optimality gap and
    :math:`C` depends on the concentration of the mean estimator [2]_.
    With a decaying schedule :math:`\varepsilon_t = O(K / t)` the minimax
    rate :math:`O(\sqrt{KT})` is achievable.

    **Applicability to this library.** The classical analysis assumes
    stationary rewards and empirical sample means with known concentration
    properties [1]_. This implementation replaces the empirical mean with a
    Bayesian posterior mean (which may use approximate inference) and
    supports contextual features and variance-increasing decay for
    non-stationarity. Under these modifications the formal bounds do not
    directly apply, but the basic explore-exploit trade-off controlled by
    :math:`\varepsilon` is preserved.

    References
    ----------
    .. [1] Chapelle, O. and Li, L. (2011). "An empirical evaluation of
       Thompson sampling." Advances in Neural Information Processing Systems
       24, 2249-2257.

    .. [2] Auer, P., Cesa-Bianchi, N., and Fischer, P. (2002).
       "Finite-time analysis of the multiarmed bandit problem." Machine
       Learning, 47(2-3), 235-256.
    """

    def __repr__(self) -> str:
        return f"EpsilonGreedy(epsilon={self.epsilon}, samples={self.samples})"

    def __init__(self, epsilon: float = 0.1, samples: int = 1000):
        self.epsilon = epsilon
        self.samples = samples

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
        """Select arms based on pre-generated samples using epsilon-greedy."""
        if top_k is None:
            return self.select_with_probabilities(samples, arms, rng)[0]
        _, slates = self._slates(_means(samples), top_k, rng)
        return [[arms[i] for i in row] for row in slates]

    def _slates(
        self, means: NDArray[np.floating[Any]], top_k: int, rng: np.random.Generator
    ) -> Tuple[NDArray[np.intp], NDArray[np.intp]]:
        """The greedy slates and the played ones, exploring contexts' drawn
        without replacement in random order."""
        greedy = _top_k_indices(means, top_k)
        slates = greedy.copy()
        for idx in np.flatnonzero(rng.random(means.shape[1]) < self.epsilon):
            slates[idx] = rng.choice(
                means.shape[0], size=greedy.shape[1], replace=False
            )
        return greedy, slates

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
        distribution it was drawn from, :math:`(1 - \\varepsilon)
        \\mathbb{1}[a = \\text{greedy}] + \\varepsilon / K`.

        With ``top_k``, select a slate per context and return the
        ``(n_contexts, min(top_k, n_arms), n_arms)`` probability of each
        arm in each slot, the same mixture against the greedy slate: an
        exploring slate is drawn without replacement in random order, so
        each of its slots is uniform."""
        n_arms, n_contexts, _ = samples.shape
        means = _means(samples)
        if top_k is None:
            choices = _best_arm(means)
            probs = np.full((n_contexts, n_arms), self.epsilon / n_arms)
            probs[np.arange(n_contexts), choices] += 1 - self.epsilon
            explore = np.flatnonzero(rng.random(n_contexts) < self.epsilon)
            choices[explore] = rng.integers(n_arms, size=explore.size)
            return list(map(arms.__getitem__, choices.tolist())), probs

        greedy, slates = self._slates(means, top_k, rng)
        k = greedy.shape[1]
        probs = np.full((n_contexts, k, n_arms), self.epsilon / n_arms)
        probs[np.arange(n_contexts)[:, None], np.arange(k), greedy] += 1 - self.epsilon
        return [[arms[i] for i in row] for row in slates], probs
