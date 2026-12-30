"""Python against the answers in ``conformance/``, which every language runs."""

import inspect
import json
import runpy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import numpy as np
import pytest

from bayesianbandits import policies

FOLDER = Path(__file__).parents[1] / "conformance"
generate = SimpleNamespace(**runpy.run_path(str(FOLDER / "generate.py")))
changed = runpy.run_path(str(FOLDER / "changed.py"))["changed"]
CASES = generate.load()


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


def test_every_recipe_is_recorded() -> None:
    assert {r["id"] for r in generate.recipes()} <= {c["id"] for c in CASES}
    assert len({c["id"] for c in CASES}) == len(CASES)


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
