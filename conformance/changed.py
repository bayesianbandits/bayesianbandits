"""List what a branch changes about answers that were already recorded.

    python conformance/changed.py origin/master

Exits 1 if a recorded case was edited or removed, or if a language was dropped
from ``support.json`` or gained an exemption there, unless ``--approved`` comes
last. New cases are free.
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

FOLDER = Path(__file__).parent


def changed(
    old: Dict[str, List[Dict[str, Any]]],
    new: Dict[str, List[Dict[str, Any]]],
    old_support: Dict[str, Dict[str, str]],
    new_support: Dict[str, Dict[str, str]],
) -> List[str]:
    """One line per recorded answer or promise that no longer stands.

    ``old`` and ``new`` have the cases of each file, since the tests only
    look for a case in its own folder.
    """
    out = []
    for path, cases in old.items():
        now = {case["id"]: case for case in new.get(path, [])}
        ids = [case["id"] for case in new.get(path, [])]
        out += [f"there twice: {name}" for name in now if ids.count(name) > 1]
        for case in cases:
            if case["id"] not in now:
                out.append(f"removed: {case['id']}")
                continue
            # as text, because 1 == 1.0 == True
            was, became = (
                {key: json.dumps(value, sort_keys=True) for key, value in c.items()}
                for c in (case, now[case["id"]])
            )
            if was != became:
                keys = [key for key in was if became.get(key) != was[key]]
                out.append(f"changed: {case['id']} ({', '.join(keys) or 'new keys'})")
    # a language's first list of exemptions comes with the language
    for language, exempt in old_support.items():
        if language not in new_support:
            out.append(f"no longer required: {language}")
        for name in sorted(set(new_support.get(language, {})) - set(exempt)):
            out.append(f"no longer required of {language}: {name}")
    return out


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=FOLDER, check=True, capture_output=True, encoding="utf-8"
    ).stdout


def main(ref: str, approved: str = "") -> int:
    names = _git("ls-tree", "-z", "--name-only", "-r", ref, ".").split("\0")
    names = [name for name in names if name.endswith(".json")]
    old = {name: json.loads(_git("show", f"{ref}:./{name}")) for name in names}
    paths = [*FOLDER.glob("*/*.json"), *FOLDER.glob("support.json")]
    new = {
        path.relative_to(FOLDER).as_posix(): json.loads(path.read_text())
        for path in paths
    }
    support = [part.pop("support.json", {}) for part in (old, new)]
    lines = changed(old, new, *support)
    print("\n".join(lines) or "no recorded answer changed")
    return bool(lines) and approved != "--approved"


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
