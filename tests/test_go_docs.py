"""Run the Python in the Go package's docs, and compare the files that its examples load."""

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bayesianbandits import load_state, save_state

pytest.importorskip("safetensors")

ROOT = Path(__file__).parent.parent
GO = ROOT / "go" / "bayesianbandits"


def code_block(path: Path, language: str, start: str = "") -> str:
    """The README's first code block in a language that starts with some text."""
    blocks = re.findall(rf"^```{language}\n(.*?)^```", path.read_text(), re.M | re.S)
    return next(block for block in blocks if block.startswith(start))


def guide_blocks() -> list[str]:
    """The Python in docs/howto/go.rst that isn't included from another file."""
    lines = (ROOT / "docs" / "howto" / "go.rst").read_text().splitlines()
    blocks: list[str] = []
    for i, line in enumerate(lines):
        if line == ".. code-block:: python":
            block: list[str] = []
            for text in lines[i + 2 :]:
                if text and not text.startswith("   "):
                    break
                block.append(text[3:])
            blocks.append("\n".join(block))
    return blocks


def run(script: Path, *args: str) -> str:
    done = subprocess.run(
        [sys.executable, str(script), *args],
        cwd=script.parent,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def learned(path: Path) -> object:
    """What an agent's file says it learned, without its random numbers."""
    state = load_state(path)
    return {k: v for k, v in state.items() if k in ("arms", "learner")}


def assert_same(a: object, b: object) -> None:
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys()
        for key in a:
            assert_same(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b)
        for x, y in zip(a, b):
            assert_same(x, y)
    elif isinstance(a, (float, np.ndarray)):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-9)  # type: ignore[arg-type]
    else:
        assert a == b


def test_readme_quickstart(tmp_path: Path) -> None:
    script = tmp_path / "learn.py"
    script.write_text(code_block(GO / "README.md", "python"))
    assert run(script) == "learned from 0 results\n"
    results = tmp_path / "results.csv"
    results.write_text(code_block(GO / "README.md", "text", "ad,phone,clicked"))
    assert run(script, results.name) == "learned from 12 results\n"
    assert_same(
        learned(tmp_path / "ads.safetensors"),
        learned(GO / "testdata" / "ads.safetensors"),
    )


@pytest.mark.parametrize("name", ["prices", "layouts"])
def test_example_agents(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(GO / "testdata")
    make = __import__("make")
    save_state(getattr(make, name)(), tmp_path / "agent.safetensors")
    assert_same(
        learned(tmp_path / "agent.safetensors"),
        learned(GO / "testdata" / f"{name}.safetensors"),
    )


def test_server(tmp_path: Path) -> None:
    server = GO / "examples" / "server"
    script = tmp_path / "learn.py"
    script.write_text((server / "learn.py").read_text())
    run(script)
    path = tmp_path / "agent.safetensors"
    assert_same(learned(path), learned(server / path.name))
    made, saved = (
        json.loads((folder / "examples.json").read_text())
        for folder in (tmp_path, server)
    )
    for a, b in zip(made, saved, strict=True):
        np.testing.assert_allclose(a.pop("chances"), b.pop("chances"), atol=0.01)
    assert_same(made, saved)

    # the log and the output of the guide, and a click after midnight
    guide = (ROOT / "docs" / "howto" / "go.rst").read_text()
    shown, click = re.findall(r'^   (\{"msg".*\})$', guide, re.M)
    (tmp_path / "monday.log").write_text(f"{shown}\n{click}\n")
    printed = run(script, "monday.log")
    assert f"\n   {printed}" in guide
    late = click.replace("recipes", "football")
    other = shown.replace("625361fea7255124", "1")
    (tmp_path / "tuesday.log").write_text(f"{other}\n{late}\n")
    printed = run(script, "monday.log", "tuesday.log")
    assert printed == "readers: 1, clicks: 2\n"


def test_scikit_learn_features(tmp_path: Path) -> None:
    pytest.importorskip("pandas")
    make, load, show, scale = guide_blocks()
    script = tmp_path / "features.py"
    save = "from bayesianbandits import save_state\nsave_state(agent, 'agent.safetensors')\n"
    script.write_text("\n".join([make, save, load, show, scale]))
    printed = run(script).splitlines()
    guide = [
        line.strip() for line in (ROOT / "docs/howto/go.rst").read_text().splitlines()
    ]
    assert printed
    for line in printed:
        assert line.strip() in guide
