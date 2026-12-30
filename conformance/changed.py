"""List what a branch changes about answers that were already recorded.

    python conformance/changed.py origin/master

Exits 1 if a recorded case was edited or removed, or if a language gained an
exemption in ``support.json``. New cases are free.
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

FOLDER = Path(__file__).parent


def changed(
    old: List[Dict[str, Any]],
    new: List[Dict[str, Any]],
    old_support: Dict[str, Dict[str, str]],
    new_support: Dict[str, Dict[str, str]],
) -> List[str]:
    """One line per recorded answer or promise that no longer stands."""
    now = {case["id"]: case for case in new}
    out = []
    for case in old:
        if case["id"] not in now:
            out.append(f"removed: {case['id']}")
        elif now[case["id"]] != case:
            keys = [k for k in case if now[case["id"]].get(k) != case[k]]
            out.append(f"changed: {case['id']} ({', '.join(keys) or 'new keys'})")
    for language, exempt in new_support.items():
        for name in sorted(set(exempt) - set(old_support.get(language, {}))):
            # a language's first list comes with the language
            if language in old_support:
                out.append(f"no longer required of {language}: {name}")
    return out


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=FOLDER, check=True, capture_output=True, encoding="utf-8"
    ).stdout


def main(ref: str) -> int:
    files = _git("ls-tree", "--name-only", "--full-name", "-r", ref, ".").split()
    old = {name: _git("show", f"{ref}:{name}") for name in files if ".json" in name}
    support = [text for name, text in old.items() if name.endswith("support.json")]
    lines = changed(
        [c for n, t in old.items() if "/policies/" in n for c in json.loads(t)],
        [c for p in FOLDER.glob("policies/*.json") for c in json.loads(p.read_text())],
        json.loads(support[0]) if support else {},
        json.loads((FOLDER / "support.json").read_text()),
    )
    print("\n".join(lines) or "no recorded answer changed")
    return bool(lines)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
