"""Python against the answers in ``conformance/``, which every language runs."""

import inspect
import json
import runpy
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import numpy as np
import pytest

import bayesianbandits
from bayesianbandits import policies

FOLDER = Path(__file__).parents[1] / "conformance"
generate = SimpleNamespace(**runpy.run_path(str(FOLDER / "generate.py")))
changed = runpy.run_path(str(FOLDER / "changed.py"))["changed"]
CASES = generate.load()
sys.path.append(str(FOLDER))
draws = import_module("generate_draws")
DRAWS = draws.load()
agents = import_module("generate_agents")
AGENTS = agents.load()


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_case(case: Dict[str, Any]) -> None:
    rng = generate.Replay(case["decisions"])
    answer = generate.run(case, rng)
    assert rng.left == []
    probabilities = answer.pop("probabilities")
    expect = dict(case["expect"])
    np.testing.assert_allclose(
        probabilities, expect.pop("probabilities"), rtol=0, atol=1e-9
    )
    assert answer == expect

    rng = generate.Replay(case["decisions"])
    assert [generate.select(case, rng)] == list(expect.values())
    assert rng.left == []


def test_every_policy_parameter_has_a_case_or_a_reason() -> None:
    covered = {f"{c['policy']}.{name}" for c in CASES for name in c["parameters"]}
    public = {
        f"{name}.{parameter}"
        for name in policies.__all__
        for parameter in inspect.signature(getattr(policies, name)).parameters
    }
    support = json.loads((FOLDER / "support.json").read_text())
    assert "go" in support
    for language, exempt in support.items():
        assert public - covered <= set(exempt), language


def _close(got: Any, want: Any) -> None:
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("case", DRAWS, ids=[case["id"] for case in DRAWS])
def test_draws(case: Dict[str, Any]) -> None:
    assert draws.digest(case) == case["sha256"]
    decisions, answer = draws.run(case, draws.restore(case))
    expect = dict(case["expect"])
    assert answer.keys() == expect.keys()
    if "covariance" in expect:
        sd = np.sqrt(np.diag(expect["covariance"]))
        scale = np.outer(sd, sd)
        _close(answer.pop("covariance") / scale, expect.pop("covariance") / scale)
    for key, value in expect.items():
        if key in ("mean", "response", "samples"):
            _close(answer[key], value)
        else:
            assert answer[key] == value
    assert [d.keys() for d in decisions] == [d.keys() for d in case["decisions"]]
    for ours, theirs in zip(decisions, case["decisions"]):
        for key in theirs:
            _close(ours[key], theirs[key])


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")  # -inf rewards
@pytest.mark.parametrize("case", AGENTS, ids=[case["id"] for case in AGENTS])
def test_agent(case: Dict[str, Any]) -> None:
    assert draws.digest(case) == case["sha256"]
    decisions, answer = agents.run(case, agents.restore(case))
    expect = dict(case["expect"])
    assert answer.keys() == expect.keys()
    if case["policy"] is None:
        assert decisions == case["decisions"]
    for key, value in expect.items():
        if key in ("pick", "picks", "refused"):
            assert answer[key] == value
        else:
            _close(answer[key], value)


def test_every_model_and_agent_has_a_case() -> None:
    public = {
        name
        for name in bayesianbandits.__all__
        if hasattr(getattr(bayesianbandits, name), "_serving_state")
    }
    covered = {case["model"] for case in DRAWS} | {case["agent"] for case in AGENTS}
    # pipelines save what is inside them
    assert public - covered <= {"AgentPipeline", "LearnerPipeline"}


def test_every_recipe_is_recorded() -> None:
    trained = [*draws.recipes(), *agents.recipes()]
    recipes = [*generate.recipes(), *(recipe for recipe, _ in trained)]
    recorded = [case["id"] for case in CASES + DRAWS + AGENTS]
    assert {recipe["id"] for recipe in recipes} <= set(recorded)
    assert len(set(recorded)) == len(recorded)
    cases = {case["id"]: case for case in DRAWS + AGENTS}
    for recipe, _ in trained:
        case = cases[recipe["id"]]
        assert {k: case.get(k) for k in recipe} == json.loads(json.dumps(recipe))


def test_changed_reports_edits_removals_and_exemptions() -> None:
    a, b = {"id": "a", "expect": 1}, {"id": "b", "expect": 1}
    assert changed({"x": [a]}, {"x": [a, b]}, {}, {"go": {"X.y": "why"}}) == []
    assert changed(
        {"x": [a, b]},
        {"x": [{"id": "a", "expect": 2}]},
        {"go": {}, "rust": {}},
        {"go": {"X": ""}},
    ) == [
        "changed: a (expect)",
        "removed: b",
        "no longer required of go: X",
        "no longer required: rust",
    ]
    # 1 == True, and no test looks in another folder
    assert changed({"x": [a]}, {"x": [{**a, "expect": True}]}, {}, {})
    assert changed({"x": [a]}, {"x": [], "old": [a]}, {}, {}) == ["removed: a"]
    # an edited copy before the recorded case
    twice = {"x": [{**a, "expect": 9}, a]}
    assert changed({"x": [a]}, twice, {}, {}) == ["there twice: a"]


def test_approval_covers_changed_answers_only() -> None:
    script = runpy.run_path(str(FOLDER / "changed.py"))
    replies = {"ls-tree": "gone/x.json\0", "show": '[{"id": "a"}]'}
    script["main"].__globals__["_git"] = lambda *args: replies[args[0]]
    assert script["main"]("base")
    assert not script["main"]("base", "--approved")
    replies["show"] = "damaged"
    with pytest.raises(json.JSONDecodeError):
        script["main"]("base", "--approved")
