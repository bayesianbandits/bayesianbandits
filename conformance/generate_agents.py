"""Record the agent cases in ``conformance/agents`` from the Python library.

    uv run python conformance/generate_agents.py               # add missing cases
    uv run python conformance/generate_agents.py --update FILE # rewrite this agent

Each case names a file ``save_state`` wrote, in ``conformance/models``, and
what the library's own agent pulls from it. See ``conformance/README.md`` for
the format.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple

import numpy as np
from generate import Case, Record, Replay, write
from generate_draws import (
    DRAWS,
    MODELS,
    Grouped,
    UnitNormals,
    build,
    digest,
    matrix,
)

import bayesianbandits as bb
from bayesianbandits import policies
from bayesianbandits.policies._base import PolicyDefaultUpdate

FOLDER = Path(__file__).parent / "agents"


class Given(bb.ArmFeaturizer[Any]):
    """The case's rows, whatever the contexts."""

    def __init__(self, rows: Any):
        self.rows = rows

    def transform(self, X: Any, *, action_tokens: Any) -> Any:
        return self.rows


class Watch(PolicyDefaultUpdate[Any, Any]):
    """Keeps the rewards it is given, for models drawn with normals."""

    samples_needed = DRAWS

    def select(self, samples: Any, arms: Any, rng: Any, top_k: Any = None) -> Any:
        self.samples = samples
        return arms[:1]


def share(samples: Any, tokens: Any) -> Any:
    return samples / samples.sum(axis=0)


def spread(samples: Any, tokens: Any) -> Any:
    return samples / samples.sum(axis=1, keepdims=True)


#: Reward functions that need all the arms or all the contexts.
BATCH_REWARDS: Dict[Any, Callable[[Any, Any], Any]] = {
    "share": share,
    "spread": spread,
}

#: A case's reward function, from an arm's token.
REWARDS: Dict[str, Callable[[Any], Callable[[Any], Any]]] = {
    "price": lambda token: lambda samples: samples * token,
    "price to 2": lambda token: (
        lambda samples: (
            samples * token if token <= 2 else np.full_like(samples, -np.inf)
        )
    ),
    "price above 1": lambda token: (
        lambda samples, X: np.where(X[:, 0] > 1, samples * token, samples)
    ),
    "class": lambda token: lambda samples: samples @ np.arange(samples.shape[-1]),
}


def create(case: Case) -> Any:
    """The case's agent as its constructor makes it."""
    policy: Any = Watch()
    if case["policy"] is not None:
        policy = getattr(policies, case["policy"])(**case["parameters"])
    reward = REWARDS.get(case["reward"], lambda token: None)
    learners = [build(learner) for learner in case["learners"]]
    if case["agent"] != "LipschitzContextualAgent":
        pairs = zip(case["tokens"], learners)
        arms = [bb.Arm(token, reward(token), learner) for token, learner in pairs]
        return getattr(bb, case["agent"])(arms, policy)
    rows = matrix(case["rows"], case["features"], getattr(learners[0], "sparse", False))
    return bb.LipschitzContextualAgent(
        [bb.Arm(token, reward(token)) for token in case["tokens"]],
        policy,
        Given(rows),
        learners[0],
        batch_reward_function=BATCH_REWARDS.get(case["reward"]),
    )


def run(case: Case, agent: Any) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """What ``agent`` pulls, and what it left to chance."""
    if case["learners"][0]["model"] == "Clipped":
        return [], {"refused": True}
    context: Tuple[Any, ...] = ([0] * case.get("contexts", 1),)
    learners = [arm.learner for arm in agent.arms]
    if case["agent"] == "Agent":
        context = ()
    elif case["agent"] == "ContextualAgent":
        sparse = getattr(learners[0], "sparse", False)
        context = (matrix(case["rows"], case["features"], sparse),)
    agent.pull(*context)  # an unfitted model makes its prior and generator here
    if case["policy"] is None:
        normals = UnitNormals(chi_square=3.0)
        for learner in learners:
            learner.random_state, learner.random_state_ = None, normals
        agent.pull(*context)
        rewards = np.concatenate(agent.policy.samples)
        away = rewards - rewards[:, -1:]
        return normals.decisions, {
            "mean": rewards[:, -1].tolist(),
            "covariance": (away @ away.T).tolist(),
        }
    # the policy and the learners take turns with one list of decisions
    chance = Grouped(case.get("decisions", ()))
    if chance.replaying:
        policy_rng: Any = Replay(())
        policy_rng.left = chance.left
    else:
        policy_rng = Record(seed=len(case["id"]))
        policy_rng.log = chance.decisions
    for learner in learners:
        learner.random_state = chance
    getattr(agent, "_inner", agent)._rng = policy_rng
    top_k = case["top_k"]
    chosen, probabilities = agent.pull_with_probabilities(*context, top_k=top_k)
    assert not chance.left
    name = "pick" if top_k is None else "picks"
    answer = {name: chosen, "probabilities": probabilities.tolist()}
    if "contexts" not in case:  # one, and not in a list
        answer = {key: value[0] for key, value in answer.items()}
    return chance.decisions, answer


def restore(case: Case) -> Any:
    """The case's agent from its file, not from the one still in memory."""
    agent = create(case)
    agent.load_state_dict(bb.load_state(MODELS / case["file"]))
    return agent


Train = Callable[[Any], None]


def recipes() -> Iterator[Tuple[Case, Train]]:
    """Every case's inputs, and what its agent learns before it is saved."""
    rng = np.random.default_rng(0)

    def learn(rows: Any, y: Any) -> Callable[[Any], None]:
        """Teaches arm ``i`` the rows and outcomes ``i``, if there are any."""

        def train(agent: Any) -> None:
            for arm, X, outcomes in zip(agent.arms, rows, y):
                if len(outcomes):
                    pairs = [list(enumerate(row)) for row in X]
                    sparse = getattr(arm.learner, "sparse", False)
                    arm.learner.partial_fit(
                        matrix(pairs, len(X[0]), sparse), np.array(outcomes)
                    )

        return train

    def cases(
        agent: str,
        file: str,
        learners: List[Tuple[str, Any]],
        tokens: List[Any],
        train: Train,
        rows: Any,
        features: int,
        *pulls: Tuple[str, Optional[str], Any, Optional[str], Optional[int]],
        contexts: Optional[int] = None,
    ) -> Iterator[Tuple[Case, Train]]:
        for name, policy, parameters, reward, top_k in pulls:
            yield (
                {
                    **({} if contexts is None else {"contexts": contexts}),
                    "id": f"agents-{file}-{name}",
                    "agent": agent,
                    "learners": [
                        {"model": model, "parameters": p} for model, p in learners
                    ],
                    "file": f"agent-{file}.safetensors",
                    "features": features,
                    "tokens": tokens,
                    "rows": rows,
                    "policy": policy,
                    "parameters": parameters,
                    "reward": reward,
                    "top_k": top_k,
                },
                train,
            )

    gamma, dirichlet = "GammaRegressor", "DirichletClassifier"
    normal, nig = "NormalRegressor", "NormalInverseGammaRegressor"
    thompson: Any = ("ThompsonSampling", {"propensity_samples": 12})
    ucb: Any = ("UpperConfidenceBound", {"alpha": 0.7, "samples": 5})
    ids: Any = ("InformationDirectedSampling", {"samples": 6})
    greedy: Any = ("EpsilonGreedy", {"epsilon": 0.6, "samples": 3})
    exp3a: Any = ("EXP3A", {"gamma": 0.2, "eta": 2.0, "samples": 3})

    # One learner per arm. Their priors differ, so a mix-up shows
    counts = [(gamma, {"alpha": 2.0 + i, "beta": 1.0 + i / 2}) for i in range(4)]
    groups = [[[1.0], [2.0]], [[2.0]], [[1.0]], []]
    train = learn(groups, [[4, 1], [3], [0], []])
    yield from cases(
        "ContextualAgent",
        "contextual-gamma",
        counts,
        [1.5, 3.0, 2.0, 0.5],
        train,
        [[[0, 2.0]]],
        1,
        ("pick", *thompson, None, None),
        ("slate", *thompson, "price", 2),
        ("limit", *thompson, "price to 2", 4),
        ("ucb", *ucb, "price", None),
        ("ucb-limit", *ucb, "price to 2", 1),
        ("ids", *ids, "price", 2),
        ("greedy", *greedy, "price", 3),
        ("exp3a", *exp3a, "price", None),
    )
    yield from cases(
        "ContextualAgent",
        "contextual-gamma",
        counts,
        [1.5, 3.0, 2.0, 0.5],
        train,
        [[[0, 2.0]], [[0, 1.0]], [[0, 5.0]]],
        1,
        ("batch", *thompson, "price above 1", None),
        ("batch-slate", *thompson, "price above 1", 2),
        ("batch-ucb", *ucb, "price above 1", None),
        contexts=3,
    )
    train = learn([[[1.0]] * 3, [[1.0]], []], [[4, 1, 2], [3], []])
    yield from cases(
        "Agent",
        "gamma",
        counts[:3],
        ["b", "a", "c"],
        train,
        [],
        1,
        ("pick", *thompson, None, None),
        ("slate", *thompson, None, 5),
        ("ids", *ids, None, None),
    )
    classes: Any = [
        (dirichlet, {"alphas": [[0, 1.0], [1, a], [2, 0.5]]}) for a in (1.0, 2.0)
    ]
    train = learn([[[1.0]] * 3, []], [[0, 1, 1], []])
    yield from cases(
        "Agent",
        "dirichlet",
        classes,
        [10, 20],
        train,
        [],
        1,
        ("pick", *thompson, "class", None),
        ("slate", *thompson, "class", 2),
    )

    # Gaussian ones: the rewards' exact mean and covariance
    watch = (None, {})
    X = rng.standard_normal((3, 6, 4)).round(1)
    y = rng.standard_normal((3, 6)).round(1).tolist()
    plain: Any = {"alpha": 2.0, "beta": 3.0, "sparse": True}
    noisy: Any = {"mu": 0.5, "lam": 2.0, "a": 3.0, "b": 2.0, "sparse": True}
    each = [(normal, plain), (nig, noisy), (nig, {**noisy, "a": 4.0}), (normal, plain)]
    yield from cases(
        "ContextualAgent",
        "contextual-normal",
        each,
        [2, "b", None, True],
        learn(X, y),
        [[[0, 1.0], [1, -0.5], [3, 2.0]]],
        4,
        ("law", *watch, None, None),
    )
    yield from cases(
        "ContextualAgent",
        "contextual-normal",
        each,
        [2, "b", None, True],
        learn(X, y),
        [[[0, 1.0], [1, -0.5], [3, 2.0]], [[1, 2.0]]],
        4,
        ("batch-law", *watch, None, None),
        contexts=2,
    )
    yield from cases(
        "Agent",
        "normal",
        each,
        [1.0, 2.5, 4.0, 0.0],
        learn(np.ones((3, 6, 1)), y),
        [],
        1,
        ("law", *watch, "price", None),
    )

    # One learner for all arms, which are then drawn together
    tokens: List[Any] = [3, 1, 2]
    rows: Any = [[[0, 1.0], [2, 3.0]], [[0, 1.0], [2, 1.0]], [[1, 1.0], [2, 2.0]]]
    yield from cases(
        "LipschitzContextualAgent",
        "lipschitz-nig",
        [(nig, noisy)],
        tokens,
        learn(X[:1], y),
        rows,
        4,
        ("law", *watch, "price", None),
    )
    yield from cases(
        "LipschitzContextualAgent",
        "lipschitz-nig",
        [(nig, noisy)],
        tokens,
        learn(X[:1], y),
        [*rows, [[0, 2.0]], [[3, 1.0]], [[1, -1.0], [3, 0.5]]],
        4,
        ("batch-law", *watch, "price", None),
        contexts=2,
    )
    yield from cases(
        "LipschitzContextualAgent",
        "lipschitz-gamma",
        [counts[0]],
        tokens,
        learn([[[1.0], [2.0], [2.0]]], [[4, 1, 0]]),
        [[[0, 3.0]], [[0, 1.0]], [[0, 2.0]]],
        1,
        ("pick", *thompson, None, None),
        ("share", *thompson, "share", 2),
        ("limit", *thompson, "price to 2", None),
        ("greedy", *greedy, "price", None),
    )
    yield from cases(
        "LipschitzContextualAgent",
        "lipschitz-gamma",
        [counts[0]],
        tokens,
        learn([[[1.0], [2.0], [2.0]]], [[4, 1, 0]]),
        [[[0, group]] for group in (3.0, 1.0, 1.0, 2.0, 2.0, 5.0)],
        1,
        ("batch-share", *thompson, "share", None),
        ("batch-spread", *thompson, "spread", None),
        ("batch-spread-slate", *thompson, "spread", 2),
        contexts=2,
    )
    yield from cases(
        "LipschitzContextualAgent",
        "lipschitz-dirichlet",
        [classes[1]],
        tokens,
        learn([[[1.0], [2.0], [2.0]]], [[0, 1, 2]]),
        [[[0, 3.0]], [[0, 1.0]], [[0, 2.0]]],
        1,
        ("slate", *thompson, "class", 2),
    )

    yield from cases(
        "ContextualAgent",
        "clipped",
        [("Clipped", {"alpha": 1.0, "beta": 1.0})],
        [0],
        learn([], []),
        [[[0, 1.0]]],
        1,
        ("refused", *thompson, None, None),
    )


def load() -> List[Case]:
    """Every recorded case."""
    return [
        case
        for path in sorted(FOLDER.glob("*.json"))
        for case in json.loads(path.read_text(encoding="utf-8"))
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", nargs="+", default=[], metavar="FILE")
    update = set(parser.parse_args().update)
    FOLDER.mkdir(exist_ok=True)
    old = {case["id"]: case for case in load()}
    files: Dict[str, List[Case]] = {}
    written: Set[str] = set()
    count = 0
    for recipe, train in recipes():
        case, file = old.pop(recipe["id"], None), recipe["file"]
        if case is None or file in update:
            if file not in written and (file in update or not (MODELS / file).exists()):
                agent = create(recipe)
                train(agent)
                bb.save_state(agent, MODELS / file)
                written.add(file)
            decisions, expect = run(recipe, restore(recipe))
            case = {**recipe, "sha256": digest(recipe)}
            case.update(decisions=decisions, expect=expect)
            count += 1
        files.setdefault(case["agent"], []).append(case)
    for case in old.values():  # recorded, but no longer in recipes()
        files.setdefault(case["agent"], []).append(case)
    for agent, cases in files.items():
        write(cases, FOLDER / f"{agent}.json")
    print(f"wrote {count} cases and {len(written)} agent files")


if __name__ == "__main__":
    main()
