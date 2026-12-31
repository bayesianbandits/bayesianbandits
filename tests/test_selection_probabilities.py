"""Tests for ``select_with_probabilities``: the distribution a policy drew
its decision from, conditional on the samples it was handed."""

import pickle
from typing import Any, Callable, Dict, List, Sequence, Sized, cast
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from numpy.typing import NDArray
from sklearn.preprocessing import FunctionTransformer

from bayesianbandits import (
    EXP3A,
    Agent,
    AgentPipeline,
    Arm,
    ArmFeaturizer,
    ContextualAgent,
    EpsilonGreedy,
    GammaRegressor,
    InformationDirectedSampling,
    LipschitzContextualAgent,
    NormalInverseGammaRegressor,
    NormalRegressor,
    ThompsonSampling,
    UpperConfidenceBound,
)
from bayesianbandits._draw_kind import DrawKind
from bayesianbandits.featurizers import FunctionArmFeaturizer
from bayesianbandits.pipelines import LearnerPipeline
from bayesianbandits.policies._base import PolicyDefaultUpdate

# Policies putting mass on every arm, which IPS of a fixed target needs
FULL_SUPPORT: List[Any] = [
    EXP3A(eta=1.0, gamma=0.1, samples=8),
    EpsilonGreedy(epsilon=0.3, samples=8),
]
POLICIES = FULL_SUPPORT + [
    UpperConfidenceBound(alpha=0.68, samples=8),
    InformationDirectedSampling(samples=8),
]


def _arms(n_arms: int) -> List[Arm[Any, int]]:
    return [Arm(i, learner=None) for i in range(n_arms)]


def _tokens(arms: List[Arm[Any, int]]) -> List[int]:
    return [arm.action_token for arm in arms]


@pytest.mark.parametrize("policy", POLICIES, ids=repr)
def test_agrees_with_select(policy: Any) -> None:
    samples = np.random.default_rng(0).normal(size=(4, 5, policy.samples_needed))
    arms = _arms(4)

    plain = policy.select(samples, arms, np.random.default_rng(1))
    chosen, _ = policy.select_with_probabilities(
        samples, arms, np.random.default_rng(1)
    )

    assert _tokens(chosen) == _tokens(plain)


@pytest.mark.parametrize("policy", POLICIES, ids=repr)
def test_calibrated(policy: Any) -> None:
    """Each arm's play count matches the sum of its reported probabilities."""
    rng = np.random.default_rng(3)
    n_rounds = 20_000
    means = np.array([1.0, 0.0, -1.0])
    samples = means[:, None, None] + rng.normal(
        size=(3, n_rounds, policy.samples_needed)
    )

    chosen, probs = policy.select_with_probabilities(samples, _arms(3), rng)
    played = np.array(_tokens(chosen))

    assert np.allclose(probs.sum(axis=1), 1.0)
    for arm in range(3):
        residual = np.sum(played == arm) - probs[:, arm].sum()
        scale = np.sqrt(np.sum(probs[:, arm] * (1 - probs[:, arm])))
        assert abs(residual) <= 4 * scale  # exact when the policy is deterministic


@pytest.mark.parametrize("policy", FULL_SUPPORT, ids=repr)
def test_ips_is_unbiased(policy: Any) -> None:
    """The target always plays the logger's least favourite arm, so the
    importance weights are large and a wrong propensity shows up as bias."""
    rng = np.random.default_rng(2)
    means = np.array([1.0, 0.0, -1.0])
    n_rounds = 20_000
    samples = means[:, None, None] + rng.normal(
        size=(3, n_rounds, policy.samples_needed)
    )
    arms = _arms(3)

    chosen, probs = policy.select_with_probabilities(samples, arms, rng)
    played = np.array(_tokens(chosen))
    rewards = means[played] + rng.normal(size=n_rounds)

    assert probs.shape == (n_rounds, 3)
    assert np.allclose(probs.sum(axis=1), 1.0)

    target = 2
    terms = (played == target) * rewards / probs[np.arange(n_rounds), played]
    estimate = terms.mean()
    stderr = terms.std(ddof=1) / np.sqrt(n_rounds)

    assert abs(estimate - means[target]) < 4 * stderr


# Policies reporting per-slot probabilities for ``top_k``
SLATE_POLICIES: List[Any] = [
    EXP3A(eta=1.0, gamma=0.1, samples=8),
    EpsilonGreedy(epsilon=0.3, samples=8),
    UpperConfidenceBound(alpha=0.68, samples=8),
    InformationDirectedSampling(samples=8),
]


@pytest.mark.parametrize("top_k", [2, 6])
@pytest.mark.parametrize("policy", SLATE_POLICIES, ids=repr)
def test_slate_agrees_with_select(policy: Any, top_k: int) -> None:
    samples = np.random.default_rng(0).normal(size=(4, 5, policy.samples_needed))
    arms = _arms(4)

    plain = policy.select(samples, arms, np.random.default_rng(1), top_k=top_k)
    chosen, probs = policy.select_with_probabilities(
        samples, arms, np.random.default_rng(1), top_k=top_k
    )

    assert [_tokens(slate) for slate in chosen] == [_tokens(s) for s in plain]
    k = min(top_k, 4)
    assert probs.shape == (5, k, 4)
    assert np.allclose(probs.sum(axis=2), 1.0)
    assert (probs.sum(axis=1) <= 1.0 + 1e-12).all()
    slots = np.array([_tokens(slate) for slate in chosen])
    assert (probs[np.arange(5)[:, None], np.arange(k), slots] > 0).all()


@pytest.mark.parametrize("policy", SLATE_POLICIES, ids=repr)
def test_slate_first_slot_is_the_single_pick(policy: Any) -> None:
    samples = np.random.default_rng(0).normal(size=(4, 5, policy.samples_needed))
    arms = _arms(4)

    _, single = policy.select_with_probabilities(
        samples, arms, np.random.default_rng(1)
    )
    _, slate = policy.select_with_probabilities(
        samples, arms, np.random.default_rng(1), top_k=3
    )

    assert np.allclose(slate[:, 0], single)


@pytest.mark.parametrize("policy", SLATE_POLICIES, ids=repr)
def test_slate_calibrated(policy: Any) -> None:
    """Each (slot, arm) play count matches the sum of its probabilities."""
    rng = np.random.default_rng(3)
    n_rounds = 20_000
    means = np.array([1.0, 0.5, 0.0, -1.0])
    samples = means[:, None, None] + rng.normal(
        size=(4, n_rounds, policy.samples_needed)
    )

    chosen, probs = policy.select_with_probabilities(samples, _arms(4), rng, top_k=3)
    played = np.array([_tokens(slate) for slate in chosen])

    for slot in range(3):
        for arm in range(4):
            p = probs[:, slot, arm]
            residual = np.sum(played[:, slot] == arm) - p.sum()
            assert abs(residual) <= 4 * np.sqrt(np.sum(p * (1 - p)))


def test_ids_slate_sums_over_every_path() -> None:
    """Every slot mixes here, so later slots weigh several subgames; the
    slates played across copies of one context must hit their mixture."""
    policy = InformationDirectedSampling(samples=8)
    scale = np.array([0.2, 1.0, 2.0, 3.0])[:, None, None]
    one = np.random.default_rng(1).normal(scale=scale, size=(4, 1, 8))
    n_rounds = 4_000
    chosen, probs = policy.select_with_probabilities(
        np.repeat(one, n_rounds, axis=1), _arms(4), np.random.default_rng(0), top_k=3
    )
    expected = probs[0]
    assert (((expected > 0.05) & (expected < 0.95)).sum(axis=-1) >= 2).all()

    played = np.array([_tokens(slate) for slate in chosen])
    freq = np.stack([np.bincount(col, minlength=4) for col in played.T]) / n_rounds
    stderr = np.sqrt(expected * (1 - expected) / n_rounds)
    assert (np.abs(freq - expected) <= 4 * stderr + 1e-12).all()


def _exp3a_probs(scale: float, n_arms: int = 12) -> NDArray[np.float64]:
    """``(n_arms, 3)`` exponential weights, flatter to peakier by context."""
    logits = np.random.default_rng(0).normal(size=(n_arms, 3)) * [1.0, scale, 3 * scale]
    probs = np.exp(logits - logits.max(axis=0))
    return probs / probs.sum(axis=0)


def test_exp3a_second_slot_closed_form() -> None:
    """P(a second) = p_a sum_{b != a} p_b / (1 - p_b)."""
    from bayesianbandits.policies._exp3a import _slot_probabilities

    p = _exp3a_probs(4.0)
    slots = _slot_probabilities(p, 4)
    odds = p / (1 - p)
    second = p * (odds.sum(axis=0) - odds)

    assert np.allclose(slots[:, 1], second.T, rtol=1e-9, atol=0)
    assert np.allclose(slots.sum(axis=2), 1.0, atol=1e-9)
    assert p.min() < 1e-6  # the relative check reaches the tail


def test_exp3a_long_slate_of_equal_arms() -> None:
    from bayesianbandits.policies._exp3a import _slot_probabilities

    slots = _slot_probabilities(np.full((100, 1), 0.01), 100)

    assert np.allclose(slots, 0.01, rtol=1e-9, atol=0)


def test_exp3a_slots_in_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    from bayesianbandits.policies import _exp3a

    p = _exp3a_probs(2.0)
    whole = _exp3a._slot_probabilities(p, 3)
    monkeypatch.setattr(_exp3a, "_SLOT_CELLS", 1)

    assert np.allclose(_exp3a._slot_probabilities(p, 3), whole, rtol=1e-12, atol=0)


def test_exp3a_slate_with_vanishing_weights() -> None:
    """Weights near the float floor once overflowed the race's time span."""
    policy = EXP3A(eta=1.0, gamma=0.0, samples=1)
    samples = np.zeros((3, 2, 1))
    samples[1], samples[2] = -700.0, -744.0

    _, probs = policy.select_with_probabilities(
        samples, _arms(3), np.random.default_rng(0), top_k=2
    )

    assert np.isfinite(probs).all()
    assert np.allclose(probs.sum(axis=2), 1.0)
    assert probs[0, 1, 1] == pytest.approx(1.0, rel=1e-9)


def test_exp3a_slate_with_fewer_positive_arms_than_slots() -> None:
    """Weights underflowing to zero pad the slate with uniform arms."""
    policy = EXP3A(eta=1e4, gamma=0.0, samples=1)
    samples = np.zeros((5, 20_000, 1))
    samples[1:4] = -1.0
    samples[4, 1::2] = -1.0  # half the contexts: one positive arm, else two

    chosen, probs = policy.select_with_probabilities(
        samples, _arms(5), np.random.default_rng(0), top_k=3
    )
    played = np.array([_tokens(slate) for slate in chosen])

    # two positive arms and one of three zeros, then one and two of four
    assert np.allclose(probs[0], [[1 / 3, 1 / 9, 1 / 9, 1 / 9, 1 / 3]] * 3)
    assert np.allclose(probs[1], [[1 / 3, 1 / 6, 1 / 6, 1 / 6, 1 / 6]] * 3)
    for slot in range(3):
        for arm in range(5):
            q = probs[:, slot, arm]
            residual = np.sum(played[:, slot] == arm) - q.sum()
            assert abs(residual) <= 4 * np.sqrt(np.sum(q * (1 - q))) + 1e-9


def _learned_arms() -> List[Arm[Any, int]]:
    return [Arm(i, learner=NormalRegressor(alpha=1.0, beta=1.0)) for i in range(3)]


def _one_hot(X: Sized, action_tokens: Sequence[int]) -> NDArray[np.float64]:
    """Three arm indicators and nothing else: independent arm scores."""
    out = np.zeros((len(X), 3, len(action_tokens)))
    out[:, list(action_tokens), np.arange(len(action_tokens))] = 1.0
    return out


AGENTS: Dict[str, Callable[[Any, int], Any]] = {
    "Agent": lambda policy, seed: Agent(_learned_arms(), policy, random_seed=seed),
    "ContextualAgent": lambda policy, seed: ContextualAgent(
        _learned_arms(), policy, random_seed=seed
    ),
    "AgentPipeline": lambda policy, seed: AgentPipeline(
        [("double", FunctionTransformer(lambda x: 2 * x))],
        ContextualAgent(_learned_arms(), policy, random_seed=seed),
    ),
    "LipschitzContextualAgent": lambda policy, seed: LipschitzContextualAgent(
        _arms(3),
        policy,
        arm_featurizer=FunctionArmFeaturizer(_one_hot),
        learner=NormalRegressor(alpha=1.0, beta=1.0),
        random_seed=seed,
    ),
}


@pytest.mark.parametrize("top_k", [None, 2])
@pytest.mark.parametrize("build", AGENTS.values(), ids=AGENTS.keys())
def test_agents_agree_with_pull(build: Callable[[Any, int], Any], top_k: Any) -> None:
    policy = EpsilonGreedy(epsilon=0.3, samples=8)
    X = () if build is AGENTS["Agent"] else (np.ones((5, 2)),)

    plain = build(policy, 1).pull(*X, top_k=top_k)
    agent = build(policy, 1)
    queued = agent.arm_to_update
    tokens, probs = agent.pull_with_probabilities(*X, top_k=top_k)

    assert tokens == plain
    rows = np.arange(len(tokens))
    if top_k is None:
        assert probs.shape == (len(tokens), 3)
        picked = probs[rows, [_tokens(agent.arms).index(t) for t in tokens]]
        assert agent.arm_to_update.action_token == tokens[-1]
    else:
        assert probs.shape == (len(tokens), 2, 3)
        positions = [[_tokens(agent.arms).index(t) for t in s] for s in tokens]
        picked = probs[rows[:, None], [0, 1], positions]
        assert agent.arm_to_update is queued
    assert (picked > 0).all()
    assert np.allclose(probs.sum(axis=-1), 1.0)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
@pytest.mark.parametrize("name", ["ContextualAgent", "LipschitzContextualAgent"])
def test_agents_reject_bad_top_k(name: str, top_k: Any) -> None:
    agent = AGENTS[name](EpsilonGreedy(epsilon=0.3, samples=8), 1)
    with pytest.raises(ValueError, match="top_k"):
        agent.pull(np.ones((2, 2)), top_k=top_k)
    with pytest.raises(ValueError, match="top_k"):
        agent.pull_with_probabilities(np.ones((2, 2)), top_k=top_k)


def test_thompson_sampling_select_raises() -> None:
    """The samples alone do not determine TS's propensity."""
    samples = np.random.default_rng(0).normal(size=(3, 2, 1))
    with pytest.raises(NotImplementedError, match="largest"):
        ThompsonSampling().select_with_probabilities(
            samples, _arms(3), np.random.default_rng(0)
        )


def _continuous(X: Sized, action_tokens: Sequence[int]) -> NDArray[np.float64]:
    """Two arm features and no arm-specific coefficients: the scores'
    covariance has rank two, below the number of arm differences."""
    out = np.zeros((len(X), 2, len(action_tokens)))
    for j, token in enumerate(action_tokens):
        out[:, 0, j] = 1.0 + token
        out[:, 1, j] = (token - 1.5) ** 2
    return out


def _ts() -> ThompsonSampling[Any, int]:
    return ThompsonSampling(propensity_samples=100_000)


THOMPSON_AGENTS: Dict[str, Callable[[], Any]] = {
    "ContextualAgent": lambda: ContextualAgent(_learned_arms(), _ts(), random_seed=5),
    "ContextualAgent-NIG": lambda: ContextualAgent(
        [Arm(i, learner=NormalInverseGammaRegressor()) for i in range(3)],
        _ts(),
        random_seed=5,
    ),
    "ContextualAgent-exp-reward": lambda: ContextualAgent(
        [
            Arm(i, learner=NormalRegressor(alpha=1.0, beta=1.0), reward_function=np.exp)
            for i in range(3)
        ],
        _ts(),
        random_seed=5,
    ),
    "ContextualAgent-Gamma": lambda: ContextualAgent(
        [
            # one group: GammaRegressor keys its posterior on a single column
            Arm(
                i,
                learner=LearnerPipeline(
                    steps=[
                        ("one", FunctionTransformer(lambda x: np.ones((len(x), 1))))
                    ],
                    learner=GammaRegressor(alpha=1.0, beta=1.0),
                ),
            )
            for i in range(3)
        ],
        _ts(),
        random_seed=5,
    ),
    "Lipschitz-one-hot": lambda: LipschitzContextualAgent(
        _arms(3),
        _ts(),
        arm_featurizer=FunctionArmFeaturizer(_one_hot),
        learner=NormalRegressor(alpha=1.0, beta=1.0),
        random_seed=5,
    ),
    "Lipschitz-continuous": lambda: LipschitzContextualAgent(
        _arms(4),
        _ts(),
        arm_featurizer=FunctionArmFeaturizer(_continuous),
        learner=NormalInverseGammaRegressor(),
        random_seed=5,
    ),
    "Lipschitz-batch-reward": lambda: LipschitzContextualAgent(
        _arms(3),
        _ts(),
        arm_featurizer=FunctionArmFeaturizer(_one_hot),
        learner=NormalRegressor(alpha=1.0, beta=1.0),
        batch_reward_function=lambda samples, tokens: samples,
        random_seed=5,
    ),
}


def _fit(agent: Any, X: NDArray[np.float64], rng: np.random.Generator) -> None:
    """A few positive rewards per arm, so the posteriors differ and overlap."""
    for arm in agent.arms:
        y = np.abs(rng.normal(loc=1 + arm.action_token / 4, size=len(X)))
        agent.select_for_update(arm.action_token).update(X, y)


def _argmax_frequencies(
    agent: Any, X: NDArray[np.float64], n_draws: int, n_slots: int = 1
) -> Any:
    """How often each arm's draw ranks in each of the first ``n_slots``,
    from the agent's own sampling path: ``(n_contexts, n_slots, n_arms)``."""
    if isinstance(agent, LipschitzContextualAgent):
        samples = agent._sample_rewards(X, n_draws)
    else:
        samples = agent.policy._draw_samples(agent.arms, X, n_draws)
    ranked = np.argsort(-samples, axis=0, kind="stable")[:n_slots]
    n_arms = len(agent.arms)
    return np.stack(
        [
            [np.bincount(row, minlength=n_arms) / n_draws for row in ranked[:, c]]
            for c in range(samples.shape[1])
        ]
    )


@pytest.mark.parametrize("build", THOMPSON_AGENTS.values(), ids=THOMPSON_AGENTS.keys())
def test_thompson_sampling_probabilities(build: Callable[[], Any]) -> None:
    """The reported probabilities are the frequencies with which the
    agent's draws pick each arm, and the decision agrees with ``pull``."""
    rng = np.random.default_rng(0)
    X_fit = np.abs(rng.normal(size=(6, 2)))
    agent = build()
    _fit(agent, X_fit, rng)
    X = X_fit[:2]

    tokens, probs = agent.pull_with_probabilities(X)
    frequencies = _argmax_frequencies(agent, X, 200_000)[:, 0]

    assert probs.shape == (2, len(agent.arms))
    assert np.allclose(probs.sum(axis=1), 1.0)
    played = [_tokens(agent.arms).index(t) for t in tokens]
    assert (probs[[0, 1], played] >= 1 / 100_001).all()
    assert np.abs(probs - frequencies).max() < 6e-3
    assert agent.arm_to_update.action_token == tokens[-1]

    plain, with_probs = build(), build()
    _fit(plain, X_fit, np.random.default_rng(1))
    _fit(with_probs, X_fit, np.random.default_rng(1))
    assert plain.pull(X) == with_probs.pull_with_probabilities(X)[0]


@pytest.mark.parametrize("name", ["ContextualAgent", "Lipschitz-continuous"])
def test_thompson_sampling_slate_probabilities(name: str) -> None:
    """Each slot's probabilities are the frequencies with which the agent's
    draws put each arm there, and the slates agree with ``pull``."""
    build = THOMPSON_AGENTS[name]
    rng = np.random.default_rng(0)
    X_fit = np.abs(rng.normal(size=(6, 2)))
    agent = build()
    _fit(agent, X_fit, rng)
    X = X_fit[:2]
    queued = agent.arm_to_update

    slates, probs = agent.pull_with_probabilities(X, top_k=2)
    frequencies = _argmax_frequencies(agent, X, 200_000, n_slots=2)

    assert probs.shape == (2, 2, len(agent.arms))
    assert np.allclose(probs.sum(axis=2), 1.0)
    positions = np.array([[_tokens(agent.arms).index(t) for t in s] for s in slates])
    assert (probs[[[0], [1]], [0, 1], positions] >= 1 / 100_001).all()
    assert np.abs(probs - frequencies).max() < 6e-3
    assert agent.arm_to_update is queued

    plain, with_probs = build(), build()
    _fit(plain, X_fit, np.random.default_rng(1))
    _fit(with_probs, X_fit, np.random.default_rng(1))
    assert plain.pull(X, top_k=2) == with_probs.pull_with_probabilities(X, top_k=2)[0]


@pytest.mark.parametrize(
    "split, calls",
    [
        (True, [(0, 2), (0, 2), (0, 1), (1, 2), (1, 2), (1, 1)]),
        (False, [(0, 1)] * 5),
    ],
)
def test_drawn_probabilities_count_in_chunks(
    monkeypatch: pytest.MonkeyPatch, split: bool, calls: List[Any]
) -> None:
    """Every draw counts once, the decision's included, whether contexts
    take their draws one at a time or all together in chunks."""
    from bayesianbandits.policies import _thompson_sampling

    monkeypatch.setattr(_thompson_sampling, "_PROPENSITY_CHUNK_ELEMS", 4)
    seen: List[Any] = []

    def draw(contexts: slice, size: int) -> NDArray[np.float64]:
        # two arms, two contexts: arm 1 wins context 0, arm 0 context 1
        seen.append((contexts.start, size))
        out = np.zeros((2, 2, size))
        out[1, 0] = out[0, 1] = 1.0
        return out[:, contexts]

    decision = np.array([[[1.0], [0.0]], [[0.0], [1.0]]])  # arm 0, then arm 1
    arms = _arms(2)
    chosen, probs = ThompsonSampling(
        propensity_samples=5
    ).select_with_drawn_probabilities(
        decision, arms, np.random.default_rng(0), draw, split_contexts=split
    )

    assert chosen == [arms[0], arms[1]]
    assert seen == calls
    assert np.allclose(probs, [[1 / 6, 5 / 6], [5 / 6, 1 / 6]])


@pytest.mark.parametrize("split", [True, False])
def test_drawn_probabilities_of_no_contexts(split: bool) -> None:
    draw: Any = lambda contexts, size: pytest.fail("nothing to draw")  # noqa: E731
    chosen, probs = ThompsonSampling().select_with_drawn_probabilities(
        np.zeros((3, 0, 1)), _arms(3), np.random.default_rng(0), draw, split
    )
    assert chosen == [] and probs.shape == (0, 3)


@pytest.mark.parametrize("split", [True, False])
def test_drawn_slate_probabilities_count_in_chunks(
    monkeypatch: pytest.MonkeyPatch, split: bool
) -> None:
    """Each draw's sorted top-k counts once per slot, the decision's
    included, however the draws are chunked."""
    from bayesianbandits.policies import _thompson_sampling

    monkeypatch.setattr(_thompson_sampling, "_PROPENSITY_CHUNK_ELEMS", 6)

    def draw(contexts: slice, size: int) -> NDArray[np.float64]:
        # context 0 ranks arms 2, 0, 1; context 1 ranks 1, 2, 0
        out = np.empty((3, 2, size))
        out[:, 0] = np.array([1.0, 0.0, 2.0])[:, None]
        out[:, 1] = np.array([0.0, 2.0, 1.0])[:, None]
        return out[:, contexts]

    decision = np.array([[[0.0], [2.0]], [[1.0], [1.0]], [[2.0], [0.0]]])
    arms = _arms(3)
    chosen, probs = ThompsonSampling(
        propensity_samples=5
    ).select_with_drawn_probabilities(
        decision, arms, np.random.default_rng(0), draw, split, top_k=2
    )

    assert [_tokens(slate) for slate in chosen] == [[2, 1], [0, 1]]
    expected = np.zeros((2, 2, 3))
    expected[0, 0, 2] = expected[0, 1, 0] = 5 / 6  # the draws
    expected[1, 0, 1] = expected[1, 1, 2] = 5 / 6
    expected[0, 0, 2] += 1 / 6  # the decision
    expected[0, 1, 1] += 1 / 6
    expected[1, 0, 0] += 1 / 6
    expected[1, 1, 1] += 1 / 6
    assert np.allclose(probs, expected)


def test_drawn_slate_probabilities_match_the_posterior() -> None:
    """Per-slot counts converge to the top-k frequencies of independent
    draws, slot 0 to the single-arm probabilities."""
    means = np.array([0.6, 0.3, 0.0, -0.4])[:, None, None]
    noise = np.random.default_rng(0)

    def draw(contexts: slice, size: int) -> NDArray[np.float64]:
        width = len(range(*contexts.indices(2)))
        return cast(
            NDArray[np.float64], means + noise.standard_normal((4, width, size))
        )

    policy = ThompsonSampling(propensity_samples=40_000)
    decision = draw(slice(0, 2), 1)
    rng = np.random.default_rng(1)
    _, slate = policy.select_with_drawn_probabilities(
        decision, _arms(4), rng, draw, top_k=3
    )
    _, single = policy.select_with_drawn_probabilities(decision, _arms(4), rng, draw)

    reference = np.argsort(-draw(slice(0, 1), 200_000)[:, 0], axis=0)[:3]
    frequencies = np.stack([np.bincount(row, minlength=4) for row in reference])
    assert slate.shape == (2, 3, 4)
    assert np.allclose(slate, frequencies / 200_000, atol=0.012)
    assert np.allclose(slate[:, 0], single, atol=0.012)


@pytest.mark.parametrize("scores", [[np.nan, 1.0, 3.0], [np.nan, 1.0, np.inf]])
@pytest.mark.parametrize(
    "policy",
    [
        ThompsonSampling(propensity_samples=3),
        UpperConfidenceBound(samples=1),
        EpsilonGreedy(epsilon=0.0, samples=1),
        EXP3A(eta=100.0, samples=1),
    ],
    ids=repr,
)
def test_nan_score_is_not_the_best(policy: Any, scores: List[float]) -> None:
    """A pull ranks a NaN arm last, as a slate's first slot does."""
    samples = np.array(scores)[:, None, None]
    for top_k in (None, 1):
        rng = np.random.default_rng(0)
        chosen, probs = policy.select_with_drawn_probabilities(
            samples, [0, 1, 2], rng, lambda _, n: samples.repeat(n, -1), top_k=top_k
        )
        again = policy.select(samples, [0, 1, 2], np.random.default_rng(0), top_k)

        assert np.ravel(chosen) == np.ravel(again) == [2]
        np.testing.assert_allclose(np.ravel(probs), [0.0, 0.0, 1.0], atol=1e-12)


def test_exp3a_is_uniform_when_every_score_is_nan() -> None:
    samples = np.full((4, 2, 3), np.nan)
    _, probs = EXP3A(samples=3).select_with_probabilities(
        samples, _arms(4), np.random.default_rng(0)
    )
    assert np.array_equal(probs, np.full((2, 4), 0.25))


@pytest.mark.parametrize("non_finite", [False, True])
@pytest.mark.parametrize("n_arms, top_k", [(16, 2), (66, 4), (200, 3)])
def test_top_k_by_argmax_ranks_as_select(
    monkeypatch: pytest.MonkeyPatch, n_arms: int, top_k: int, non_finite: bool
) -> None:
    """Ties to the lower index; NaN last and never an arm twice, which
    columns short of finite arms leave to the sort."""
    from bayesianbandits.policies import _thompson_sampling
    from bayesianbandits.policies._base import _top_k_indices

    values = np.round(np.random.default_rng(0).normal(size=(n_arms, 500)), 1)
    if non_finite:
        values[:, :5] = np.nan
        values[: n_arms - 1, 5:10] = -np.inf
        values[:2, 10] = np.inf
    sorted_ = Mock(wraps=_top_k_indices)
    monkeypatch.setattr(_thompson_sampling, "_top_k_indices", sorted_)

    ranked = _thompson_sampling._top_k_by_argmax(values, top_k)

    assert np.array_equal(ranked, _top_k_indices(values, top_k))
    assert sorted_.called == non_finite


def test_default_drawn_probabilities_pass_top_k() -> None:
    samples = np.random.default_rng(0).normal(size=(4, 5, 8))
    policy = UpperConfidenceBound(alpha=0.68, samples=8)
    draw: Any = lambda contexts, size: pytest.fail("no draws")  # noqa: E731

    chosen, probs = policy.select_with_drawn_probabilities(
        samples, _arms(4), np.random.default_rng(0), draw, top_k=2
    )
    expected, slate = policy.select_with_probabilities(
        samples, _arms(4), np.random.default_rng(0), top_k=2
    )
    assert [_tokens(s) for s in chosen] == [_tokens(s) for s in expected]
    assert np.array_equal(probs, slate)


def test_thompson_sampling_subclass_overriding_select_raises() -> None:
    """A masking subclass picks differently from the argmax the counts use."""

    lowest_arm: Any = type(
        "LowestArm",
        (ThompsonSampling,),
        {"select": lambda self, samples, arms, rng, top_k=None: [arms[0]]},
    )
    agent = ContextualAgent(_learned_arms(), lowest_arm(), random_seed=0)
    with pytest.raises(NotImplementedError, match="overrides select"):
        agent.pull_with_probabilities(np.ones((1, 2)))


def test_thompson_sampling_counts_a_subclass_s_own_draws() -> None:
    """A subclass that reshapes its draws in ``_draw_samples`` gets
    probabilities counted over those draws, not the learners' plain ones."""

    def favour_last(self: Any, arms: Any, X: Any, size: int, consumes: Any = None):
        draws = ThompsonSampling._draw_samples(self, arms, X, size, consumes)
        draws[-1] += 1e6
        return draws

    biased: Any = type("Biased", (ThompsonSampling,), {"_draw_samples": favour_last})
    agent = ContextualAgent(
        _learned_arms(), biased(propensity_samples=50), random_seed=0
    )

    _, probs = agent.pull_with_probabilities(np.ones((2, 2)))

    assert (probs[:, -1] == 1.0).all()


def test_policy_pickled_before_propensity_samples_loads() -> None:
    """The class default stands in for the attribute an old pickle lacks."""
    old = ThompsonSampling[Any, int].__new__(ThompsonSampling)
    loaded = pickle.loads(pickle.dumps(old))
    assert "propensity_samples" not in vars(loaded)

    agent = ContextualAgent(_learned_arms(), loaded, random_seed=0)
    assert "propensity_samples=10000" in repr(agent)
    _, probs = agent.pull_with_probabilities(np.ones((1, 2)))
    assert np.allclose(probs.sum(axis=1), 1.0)


@pytest.mark.parametrize("bad", [0, -1, 1.5, 1e4, True, "10"])
def test_propensity_samples_must_be_a_positive_integer(bad: Any) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        ThompsonSampling(propensity_samples=bad)
    assert (
        ThompsonSampling(propensity_samples=cast(Any, np.int64(5))).propensity_samples
        == 5
    )


@pytest.mark.parametrize("rows", [np.asarray, list, tuple])
def test_featurizer_may_return_rows_of_any_kind(rows: Callable[[Any], Any]) -> None:
    class Rows(ArmFeaturizer[int]):
        def transform(self, X: Any, *, action_tokens: Sequence[int]) -> Any:
            return rows(np.vstack([X * token for token in action_tokens]))

    agent = LipschitzContextualAgent(
        [Arm(1), Arm(-1)],
        ThompsonSampling(propensity_samples=100),
        arm_featurizer=Rows(),
        learner=NormalRegressor(alpha=1e6, beta=1.0).fit(
            np.ones((1, 1)), np.array([1e6])
        ),
        random_seed=0,
    )

    _, probs = agent.pull_with_probabilities(np.array([[1.0], [-1.0]]))

    assert probs.tolist() == [[1.0, 0.0], [0.0, 1.0]]


def test_sample_rewards_honours_an_explicit_marginal_request() -> None:
    """``MARGINAL_ONLY`` is 0, falsy; it must still override the policy."""
    agent = LipschitzContextualAgent(
        _arms(3),
        ThompsonSampling(),
        arm_featurizer=FunctionArmFeaturizer(_one_hot),
        learner=NormalRegressor(alpha=1.0, beta=1.0),
        random_seed=0,
    )
    learner: Any = agent.learner
    calls: List[int] = []
    marginal = learner.sample_marginal
    learner.sample_marginal = lambda X, size=1: calls.append(size) or marginal(X, size)

    agent._sample_rewards(np.ones((2, 2)), 4, DrawKind.MARGINAL_ONLY)
    assert calls == [4]


@pytest.mark.parametrize("fmt", ["coo", "csc"])
def test_thompson_sampling_probabilities_with_sparse_contexts(fmt: str) -> None:
    """Contexts are sliced through CSR, which COO cannot do itself."""
    arms = [
        Arm(i, learner=NormalRegressor(alpha=1.0, beta=1.0, sparse=True))
        for i in range(3)
    ]
    agent = ContextualAgent(
        arms, ThompsonSampling(propensity_samples=500), random_seed=0
    )
    rng = np.random.default_rng(0)
    X = sp.csc_array(rng.normal(size=(6, 4)) * (rng.random((6, 4)) < 0.5))
    for arm in agent.arms:
        agent.select_for_update(arm.action_token).update(X, rng.normal(size=6))

    tokens, probs = agent.pull_with_probabilities(X.asformat(fmt))
    assert len(tokens) == 6 and probs.shape == (6, 3)
    assert np.allclose(probs.sum(axis=1), 1.0)


@pytest.mark.parametrize("fmt", ["dense", "coo", "dataframe", "list"])
def test_redraws_slice_the_featurized_batch(
    monkeypatch: pytest.MonkeyPatch, fmt: str
) -> None:
    """A featurizer may read the whole batch, so a chunk of contexts must
    not be featurized again on its own."""
    from bayesianbandits.policies import _thompson_sampling

    # 2 arms x 100 draws: two contexts a chunk, which leaves the third alone
    monkeypatch.setattr(_thompson_sampling, "_PROPENSITY_CHUNK_ELEMS", 400)
    convert: Any = {
        "dense": np.asarray,
        "coo": sp.coo_array,
        "dataframe": pd.DataFrame,
        "list": np.ndarray.tolist,
    }[fmt]

    class Centered(ArmFeaturizer[int]):
        def transform(self, X: Any, *, action_tokens: Sequence[int]) -> Any:
            Z = X - X.mean(axis=0)
            return convert(np.vstack([Z * token for token in action_tokens]))

    x = np.linspace(-1, 1, 200)[:, None]
    agent = LipschitzContextualAgent(
        [Arm(1), Arm(-1)],
        ThompsonSampling(propensity_samples=100),
        arm_featurizer=Centered(),
        learner=NormalRegressor(alpha=1.0, beta=1.0, sparse=fmt == "coo").fit(
            sp.csc_array(x) if fmt == "coo" else x, 3 * x[:, 0]
        ),
        random_seed=0,
    )

    tokens, probs = agent.pull_with_probabilities(np.array([[5.0], [2.0], [2.0]]))

    assert tokens == [1, -1, -1]
    assert probs.tolist() == [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]


@pytest.mark.parametrize("shared", [False, True])
def test_redraws_give_a_reward_function_every_context(
    monkeypatch: pytest.MonkeyPatch, shared: bool
) -> None:
    """A reward function that takes ``X`` may compare contexts within a draw,
    so it must not get a chunk of them, nor contexts drawn apart."""
    from bayesianbandits.policies import _thompson_sampling

    # 2 arms x 100 draws: two contexts a chunk
    monkeypatch.setattr(_thompson_sampling, "_PROPENSITY_CHUNK_ELEMS", 400)
    axis = 0 if shared else 1  # of the contexts

    def best(samples: NDArray[np.float64], X: Any) -> NDArray[np.float64]:
        """2 for the largest draw among the contexts with the largest feature"""
        top = np.expand_dims(X[:, 0] == X.max(), 1 - axis)
        bar = np.where(top, samples, -np.inf).max(axis=axis, keepdims=True)
        return np.where(top & (samples >= bar - 1e-9), 2.0, 0.0)

    learners = [None if shared else NormalRegressor(1.0, 1.0) for _ in range(2)]
    arms = [
        Arm(0, lambda samples: np.ones_like(samples), learner=learners[0]),
        Arm(1, best, learner=learners[1]),
    ]
    policy = ThompsonSampling(propensity_samples=100)
    agent: Any = (
        LipschitzContextualAgent(
            arms, policy, FunctionArmFeaturizer(_one_hot), NormalRegressor(1.0, 1.0)
        )
        if shared
        else ContextualAgent(arms, policy)
    )

    # the two best contexts are the same, so their draws tie
    X = np.array([[1.0], [3.0], [1.0], [3.0], [2.0]])
    tokens, probs = agent.pull_with_probabilities(X)

    assert tokens == [0, 1, 0, 1, 0]
    assert probs[:, 1].tolist() == [0.0, 1.0, 0.0, 1.0, 0.0]


@pytest.mark.parametrize("top_k", [None, 2])
def test_default_raises(top_k: Any) -> None:
    with pytest.raises(NotImplementedError, match="PolicyDefaultUpdate does not"):
        PolicyDefaultUpdate[Any, int]().select_with_probabilities(
            np.zeros((2, 1, 1)), _arms(2), np.random.default_rng(0), top_k=top_k
        )
