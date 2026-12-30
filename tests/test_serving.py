"""The block save_state adds so that a reader without this library can draw.

``_law`` is such a reader: it uses the file and numpy alone. What it finds
is compared with the library's own ``sample``, run on a generator that
returns unit vectors, which gives the exact mean and covariance."""

import json
from types import SimpleNamespace
from typing import Any, Dict

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.special import logit
from sklearn.preprocessing import FunctionTransformer

from bayesianbandits import (
    Agent,
    AgentPipeline,
    Arm,
    BayesianGLM,
    ContextualAgent,
    DirichletClassifier,
    EmpiricalBayesGLM,
    EmpiricalBayesNormalRegressor,
    FunctionArmFeaturizer,
    GammaRegressor,
    LearnerPipeline,
    LipschitzContextualAgent,
    NormalInverseGammaRegressor,
    NormalRegressor,
    ThompsonSampling,
    load_state,
    save_state,
)

pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")

N_FEATURES = 12
VECTOR = np.linspace(1.0, 2.0, N_FEATURES)
GAUSSIAN: Dict[str, Any] = {
    "normal": lambda **kw: NormalRegressor(2.0, 3.0, **kw),
    "nig": lambda **kw: NormalInverseGammaRegressor(mu=0.5, lam=2, a=3, b=2, **kw),
    "nig-vectors": lambda **kw: NormalInverseGammaRegressor(
        mu=VECTOR, lam=VECTOR[::-1], a=3, b=2, **kw
    ),
    "logit": lambda **kw: BayesianGLM(1.5, **kw),
    "log": lambda **kw: BayesianGLM(1.5, link="log", **kw),
    "eb-normal": lambda **kw: EmpiricalBayesNormalRegressor(**kw),
    "eb-glm": lambda **kw: EmpiricalBayesGLM(**kw),
}


def _read(path) -> Any:
    """The file's ``serving`` part, as another language would read it."""
    from safetensors import safe_open

    with safe_open(path, framework="numpy") as file:

        def restore(item):
            return file.get_tensor(item["$tensor"]) if "$tensor" in item else item

        return json.loads(file.metadata()["serving"], object_hook=restore)


def _law(block, X) -> tuple[np.ndarray, np.ndarray]:
    """Mean and scale matrix of ``X w``."""
    factor, features = block["factor"], block["features"]
    m = len(features)
    L = np.zeros((m, m))
    for j in range(m):
        entries = slice(*factor["indptr"][j : j + 2])
        rows = factor["indices"][entries]
        assert rows[0] == j and (np.diff(rows) > 0).all()
        L[rows, j] = factor["data"][entries]
    half = np.linalg.solve(L, X[:, features].T)
    mean, scale = X[:, features] @ block["mean"], half.T @ half
    others = np.delete(X, features, axis=1)
    if block["rest"] is None:
        assert others.shape[1] == 0
    else:
        mean = mean + others.sum(axis=1) * block["rest"]["mean"]
        scale = scale + others @ others.T / block["rest"]["precision"]
    if block["noise"] is not None:
        scale = scale * block["noise"]["b"] / block["noise"]["a"]
    return mean, scale


DRAWS = 50


class _UnitVectors:
    """Each draw gets one of the normals as 1 and the rest 0. There are
    more draws than normals, so the last is the mean."""

    def __init__(self):
        self.used = 0
        self.df = None

    def standard_normal(self, shape):
        z = np.zeros(shape)
        draws_first = z if shape[0] == DRAWS else z.T
        assert len(draws_first) == DRAWS
        n = draws_first.shape[1]
        draws_first[range(self.used, self.used + n), range(n)] = 1.0
        self.used += n
        assert self.used < DRAWS
        return z

    def chisquare(self, df, size):
        self.df = df
        return np.full(size, df)


def _sampled_law(est, X) -> tuple[np.ndarray, np.ndarray, Any]:
    X_est = sp.csc_array(X) if est.sparse else X
    est.sample(X_est)  # an unfitted model seeds its generator here
    est.random_state_ = rng = _UnitVectors()
    samples = est.sample(X_est, size=DRAWS)
    link = {"logit": logit, "log": np.log}.get(getattr(est, "link", ""), np.asarray)
    eta = link(samples)
    return eta[-1], (eta - eta[-1]).T @ (eta - eta[-1]), rng.df


def _data(one_hot_only: bool, link: str) -> tuple[np.ndarray, np.ndarray]:
    """Features 0 to 4 one-hot, 5 and 6 coupled to them unless
    ``one_hot_only``, and 7 to 11 never observed."""
    rng = np.random.default_rng(0)
    X = np.zeros((30, N_FEATURES))
    X[np.arange(30), rng.integers(0, 5, 30)] = 1.0
    if not one_hot_only:
        X[:, 5:7] = rng.standard_normal((30, 2))
    y = X[:, 1] + rng.standard_normal(30)
    return X, y if link == "identity" else (y > 0).astype(float)


QUERIES = np.vstack(
    [np.eye(N_FEATURES)[[1, 5, 9, 9]], np.linspace(-0.5, 0.5, N_FEATURES)]
)


@pytest.mark.parametrize("weights", [False, True])
@pytest.mark.parametrize("stage", ["unfitted", "fitted", "decayed"])
@pytest.mark.parametrize("one_hot_only", [False, True])
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("name", GAUSSIAN)
def test_file_describes_what_sample_draws(
    name, sparse, one_hot_only, stage, weights, sparse_solver, tmp_path, monkeypatch
):
    if weights:  # draw whole weight vectors, as for many rows
        monkeypatch.setattr(
            "bayesianbandits._estimators.build_joint_reduction", lambda *_: None
        )
    est = GAUSSIAN[name](sparse=sparse)
    link = getattr(est, "link", "identity")
    X, y = _data(one_hot_only, link)
    if stage != "unfitted":
        est.fit(sp.csc_array(X) if sparse else X, y)
    if stage == "decayed":
        est.partial_fit(sp.csc_array(X[:9]) if sparse else X[:9], y[:9])
        est.decay(decay_rate=0.9)
    save_state(est, tmp_path / "model")
    block = _read(tmp_path / "model")

    assert block["link"] == link
    unbounded = stage == "unfitted" and name != "nig-vectors"
    assert block["width"] == (None if unbounded else N_FEATURES)
    if name != "nig-vectors":  # every feature nothing was learned about
        assert len(block["features"]) == (
            0 if stage == "unfitted" else 5 if one_hot_only else 7
        )

    restored = GAUSSIAN[name](sparse=sparse)
    restored.load_state_dict(load_state(tmp_path / "model"))
    for model in (est, restored):
        mean, scale, df = _sampled_law(model, QUERIES)
        got_mean, got_scale = _law(block, QUERIES)
        np.testing.assert_allclose(got_mean, mean, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(got_scale, scale, rtol=1e-9, atol=1e-12)
        assert df == (2 * block["noise"]["a"] if block["noise"] else None)


def test_factor_rows_in_a_fill_reducing_order(sparse_solver, tmp_path):
    X = sp.csc_array(sp.random(60, 40, density=0.08, random_state=0))  # type: ignore[call-arg]
    est = NormalRegressor(1.0, 1.0, sparse=True).fit(X, np.ones(60))
    save_state(est, tmp_path / "model")
    block = _read(tmp_path / "model")
    order = block["features"]
    assert (order[order] != np.arange(40)).any()  # not its own inverse
    mean, scale = _law(block, np.eye(40))
    np.testing.assert_allclose(mean, est.coef_, atol=1e-12)
    np.testing.assert_allclose(scale, np.linalg.inv(est.cov_inv_.toarray()), atol=1e-12)


def test_prior_precision_matrix_of_an_unfitted_model(tmp_path):
    lam = np.eye(3) + 0.5
    save_state(NormalInverseGammaRegressor(lam=lam), tmp_path / "model")
    block = _read(tmp_path / "model")
    mean, scale = _law(block, np.eye(3))
    assert block["width"] == 3 and not mean.any()
    np.testing.assert_allclose(
        scale, np.linalg.inv(lam) * block["noise"]["b"] / block["noise"]["a"]
    )


class _Clipped(NormalRegressor):
    def sample(self, X, size=1):
        raise NotImplementedError


class _Marginal(GammaRegressor):
    def sample_marginal(self, X, size=1):
        raise NotImplementedError


class _RewardSpace(NormalRegressor):
    def sample_reward_space(self, X, size=1, *, block_size=None):
        raise NotImplementedError


class _Unbound:
    def __get__(self, arm, kind):
        raise NotImplementedError


class _Descriptor(Arm[Any, Any]):
    sample: Any = _Unbound()


class _OwnSample(Arm[Any, Any]):
    def sample(self, X: Any, size: int = 1) -> Any:
        raise NotImplementedError


class _OwnMarginal(Arm[Any, Any]):
    def sample_marginal(self, X: Any, size: int = 1) -> Any:
        raise NotImplementedError


class _OwnToken(Arm[Any, Any]):
    def pull(self) -> Any:
        raise NotImplementedError


def test_agents_have_a_block_for_each_learner(tmp_path):
    def blocks(model):
        save_state(model, tmp_path / "model")
        return _read(tmp_path / "model")

    def agent(kind, *learners):
        arms = [Arm(i, learner=learner) for i, learner in enumerate(learners)]
        return kind(arms, ThompsonSampling())

    steps: Any = [("same", FunctionTransformer())]
    scaled = LearnerPipeline(steps, NormalRegressor(2.0, 1.0))
    contextual = agent(
        ContextualAgent,
        scaled,
        GammaRegressor(1, 1),
        DirichletClassifier({0: 1, 1: 1}),
        _Clipped(1.0, 1.0),
    )
    normal, gamma, dirichlet, own_draws = blocks(contextual)["arms"]
    assert normal["rest"] == {"mean": 0.0, "precision": 2.0}
    assert normal["steps"]
    assert gamma == dirichlet == {"v": 1}
    assert own_draws is None

    wrapped = AgentPipeline(steps, contextual)
    assert blocks(wrapped)["arms"][1:] == [gamma, dirichlet, None]
    assert blocks(agent(Agent, GammaRegressor(1, 1))) == {"v": 1, "arms": [gamma]}
    for kind in _OwnSample, _OwnMarginal, _OwnToken, _Descriptor:
        arms = [
            Arm(0, learner=GammaRegressor(1, 1)),
            kind(1, learner=GammaRegressor(1, 1)),
        ]
        assert blocks(Agent(arms, ThompsonSampling()))["arms"] == [gamma, None]
    patched: Any = GammaRegressor(1, 1)
    patched.sample = lambda X, size=1: np.zeros((size, len(X)))
    overriding = _Clipped(1.0, 1.0), _Marginal(1, 1), _RewardSpace(1.0, 1.0), patched
    for learner in overriding:
        assert blocks(learner) is None
        assert blocks(LearnerPipeline(steps, learner)) is None
    assert blocks(LearnerPipeline([], GammaRegressor(1, 1))) == {"v": 1}
    behind = blocks(LearnerPipeline(steps, GammaRegressor(1, 1)))
    assert behind == {"v": 1, "steps": True}
    within = LearnerPipeline(steps, LearnerPipeline([], GammaRegressor(1, 1)))
    assert blocks(within) == behind
    lookalike = SimpleNamespace(action_token=0, learner=GammaRegressor(1, 1))
    odd: Any = [Arm(1, learner=GammaRegressor(1, 1)), lookalike]
    assert Agent(odd, ThompsonSampling())._serving_state()["arms"] == [gamma, None]
    pair = blocks(agent(Agent, *(NormalRegressor(a, 1.0) for a in (1.0, 4.0))))
    assert [arm["rest"]["precision"] for arm in pair["arms"]] == [1.0, 4.0]

    def shared(*arms):
        rows = FunctionArmFeaturizer(lambda X, action_tokens: np.asarray(X))
        learner = NormalRegressor(3.0, 1.0)
        return LipschitzContextualAgent(arms, ThompsonSampling(), rows, learner)

    assert blocks(shared(Arm(0), Arm(1)))["learner"]["rest"]["precision"] == 3.0
    # the shared learner makes the draws, whatever the arms' sample is
    assert blocks(shared(Arm(0), _OwnSample(1)))["learner"]
    assert blocks(shared(Arm(0), _OwnToken(1))) == {"v": 1, "learner": None}


@pytest.mark.parametrize("sparse", [False, True])
def test_save_fails_where_the_model_could_not_draw(sparse, sparse_solver, tmp_path):
    path = tmp_path / "model"
    save_state(NormalRegressor(1.0, 1.0), path)
    before = path.read_bytes()
    indefinite = np.array([[1.0, 2.0], [2.0, 1.0]])
    est = NormalInverseGammaRegressor(
        lam=sp.csc_array(indefinite) if sparse else indefinite, sparse=sparse
    )
    with pytest.raises(Exception, match="(?i)not positive definite"):
        save_state(est, path)
    assert path.read_bytes() == before
