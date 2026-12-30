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
    for language, exempt in json.loads((FOLDER / "support.json").read_text()).items():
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


def test_every_model_has_a_draw_case() -> None:
    public = {
        name
        for name in bayesianbandits.__all__
        for item in [getattr(bayesianbandits, name)]
        if hasattr(item, "_serving_state") and hasattr(item, "fit")
    }
    assert public and public <= {case["model"] for case in DRAWS}


def test_every_recipe_is_recorded() -> None:
    recipes = [*generate.recipes(), *(recipe for recipe, _ in draws.recipes())]
    recorded = [case["id"] for case in CASES + DRAWS]
    assert {recipe["id"] for recipe in recipes} <= set(recorded)
    assert len(set(recorded)) == len(recorded)


def test_changed_reports_edits_removals_and_exemptions() -> None:
    a, b = {"id": "a", "expect": 1}, {"id": "b", "expect": 1}
    assert changed([a], [a, b], {}, {"go": {"X.y": "why"}}) == []
    assert changed(
        [a, b], [{"id": "a", "expect": 2}], {"go": {}}, {"go": {"X": ""}}
    ) == [
        "changed: a (expect)",
        "removed: b",
        "no longer required of go: X",
    ]
