"""Record the policy cases in ``conformance/policies`` from the Python library.

    uv run python conformance/generate.py               # add missing cases
    uv run python conformance/generate.py --update ID   # rewrite these

Existing cases are left alone unless named, since they are what the other
languages are held to. See ``conformance/README.md`` for the format.
"""

import argparse
import json
import math
import zlib
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

import numpy as np

from bayesianbandits import policies

FOLDER = Path(__file__).parent / "policies"
Case = Dict[str, Any]


class Decisions:
    """The part of ``np.random.Generator`` the policies use, reduced to the
    four decisions a case records. Subclasses say where they come from."""

    def uniform(self) -> float:
        raise NotImplementedError

    def integer(self, below: int) -> int:
        raise NotImplementedError

    def choose(self, n: int, k: int) -> List[int]:
        raise NotImplementedError

    def weighted(self, weights: List[float], k: int) -> List[int]:
        raise NotImplementedError

    def random(self, size: int) -> Any:
        return np.array([self.uniform() for _ in range(size)])

    def integers(self, high: int, size: int) -> Any:
        return np.array([self.integer(high) for _ in range(size)], dtype=np.intp)

    def choice(self, a: Any, size: int, replace: bool = True, p: Any = None) -> Any:
        pool = np.arange(a) if np.ndim(a) == 0 else np.asarray(a)
        if p is not None:
            index = self.weighted(list(map(float, p)), size)
        elif replace:
            index = [self.integer(pool.size) for _ in range(size)]
        else:
            index = self.choose(pool.size, size)
        return pool[np.array(index, dtype=np.intp)]

    def shuffle(self, x: Any) -> None:
        x[:] = x[self.choose(len(x), len(x))]


class Record(Decisions):
    """Decisions from a numpy generator, kept in ``log``."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.log: List[Dict[str, Any]] = []

    def uniform(self) -> float:
        # short, so a case is readable
        self.log.append({"uniform": math.floor(self.rng.random() * 1e6) / 1e6})
        return self.log[-1]["uniform"]

    def integer(self, below: int) -> int:
        self.log.append({"integer": int(self.rng.integers(below)), "below": below})
        return self.log[-1]["integer"]

    def choose(self, n: int, k: int) -> List[int]:
        picks = [int(i) for i in self.rng.choice(n, size=k, replace=False)]
        self.log.append({"choose": picks, "from": n})
        return picks

    def weighted(self, weights: List[float], k: int) -> List[int]:
        picks = self.rng.choice(len(weights), size=k, replace=False, p=weights)
        self.log.append({"weighted": picks.tolist(), "weights": weights})
        return self.log[-1]["weighted"]


class Replay(Decisions):
    """A case's decisions, in order, checking what is asked of each."""

    def __init__(self, log: Sequence[Dict[str, Any]]):
        self.left = list(log)

    def _next(self, kind: str) -> Dict[str, Any]:
        assert self.left and kind in self.left[0], f"unexpected {kind} decision"
        return self.left.pop(0)

    def uniform(self) -> float:
        return self._next("uniform")["uniform"]

    def integer(self, below: int) -> int:
        decision = self._next("integer")
        assert decision["below"] == below
        return decision["integer"]

    def choose(self, n: int, k: int) -> List[int]:
        decision = self._next("choose")
        assert (decision["from"], len(decision["choose"])) == (n, k)
        return decision["choose"]

    def weighted(self, weights: List[float], k: int) -> List[int]:
        decision = self._next("weighted")
        assert len(decision["weighted"]) == k
        np.testing.assert_allclose(weights, decision["weights"], rtol=0, atol=1e-9)
        return decision["weighted"]


def run(case: Case, rng: Any) -> Dict[str, Any]:
    """What Python answers to ``case``, taking its decisions from ``rng``."""
    policy = getattr(policies, case["policy"])(**case["parameters"])
    samples = np.array(case["samples"], dtype=np.float64)[:, None, :]
    more = np.array(case.get("more_samples", []), dtype=np.float64)
    used = 0

    def draw(contexts: slice, size: int) -> Any:
        nonlocal used
        used += size
        return more[:, None, used - size : used]

    chosen, probabilities = policy.select_with_drawn_probabilities(
        samples, list(range(len(samples))), rng, draw, top_k=case["top_k"]
    )
    name = "pick" if case["top_k"] is None else "picks"
    return {name: chosen[0], "probabilities": probabilities[0].tolist()}


def select(case: Case, rng: Any) -> Any:
    """The same choice through ``select``, which reports no probabilities."""
    policy = getattr(policies, case["policy"])(**case["parameters"])
    samples = np.array(case["samples"], dtype=np.float64)[:, None, :]
    return policy.select(samples, list(range(len(samples))), rng, case["top_k"])[0]


def recipes() -> Iterator[Case]:
    """Every case's inputs, without the answers."""

    def rng(name: str) -> np.random.Generator:
        return np.random.default_rng(zlib.crc32(name.encode()))

    def case(
        name: str,
        policy: str,
        parameters: Dict[str, Any],
        top_k: Optional[int],
        samples: Any,
        more: Any = None,
    ) -> Case:
        out: Case = {"id": name, "policy": policy, "parameters": parameters}
        out.update(top_k=top_k, samples=np.asarray(samples, dtype=float).tolist())
        if more is not None:
            out["more_samples"] = np.asarray(more, dtype=float).tolist()
        return out

    def normal(name: str, n_arms: int, n_draws: int, spread: float = 0.5) -> Any:
        r = rng(name)
        means = r.normal(scale=spread, size=(n_arms, 1))
        return np.round(means + r.normal(size=(n_arms, n_draws)), 3)

    nan, inf = math.nan, math.inf
    shapes = [(1, None), (2, None), (5, None), (4, 1), (4, 2), (5, 3), (3, 3), (3, 7)]

    # Thompson sampling: one draw decides, the rest estimate probabilities
    ts = "ThompsonSampling"
    for n_arms, top_k in [*shapes, (24, 2), (130, 3)]:
        name = f"thompson-{n_arms}-arms-top-{top_k}"
        n_more = 4 if n_arms > 9 else 25
        s = normal(name, n_arms, 1 + n_more)
        yield case(name, ts, {"propensity_samples": n_more}, top_k, s[:, :1], s[:, 1:])
    s = normal("thompson-one-extra-draw", 3, 2)
    name, parameters = "thompson-one-extra-draw", {"propensity_samples": 1}
    yield case(name, ts, parameters, None, s[:, :1], s[:, 1:])
    # enough draws to fill the blocks an implementation may work in
    s = normal("thompson-many-draws", 6, 301)
    for top_k in (None, 3):
        name, parameters = (
            f"thompson-many-draws-top-{top_k}",
            {"propensity_samples": 300},
        )
        yield case(name, ts, parameters, top_k, s[:, :1], s[:, 1:])
    odd = {
        "ties": ([1, 3, 3, 0], [[2, 0], [2, 1], [0, 1], [2, 1]]),
        "nan": ([1, nan, 3, nan], [[nan, 0], [2, 1], [nan, 1], [1, nan]]),
        "infinite": ([1, inf, -inf, inf], [[-inf, 0], [-inf, 1], [inf, inf], [0, inf]]),
        "nan-and-lowest": (
            [-inf, nan, -inf, 0],
            [[nan, -inf], [-inf, -inf], [nan, nan], [-inf, -inf]],
        ),
    }
    for label, (first, more) in odd.items():
        for top_k in (None, 1, 3, 4):
            yield case(
                f"thompson-{label}-top-{top_k}",
                ts,
                {"propensity_samples": 2},
                top_k,
                np.array(first, dtype=float)[:, None],
                more,
            )

    # Upper confidence bound: a quantile of each arm's draws
    ucb = "UpperConfidenceBound"
    for i, (n_arms, top_k) in enumerate(shapes):
        n_draws, alpha = [(7, 0.68), (10, 0.95), (12, 0.5), (9, 0.3)][i % 4]
        name = f"ucb-{n_arms}-arms-top-{top_k}"
        parameters = {"alpha": alpha, "samples": n_draws}
        yield case(name, ucb, parameters, top_k, normal(name, n_arms, n_draws))
    for alpha in (0.0, 0.25, 1.0):
        name = f"ucb-alpha-{alpha}"
        parameters = {"alpha": alpha, "samples": 9}
        yield case(name, ucb, parameters, 2, normal(name, 4, 9))
    name, parameters = "ucb-many-draws", {"alpha": 0.68, "samples": 300}
    yield case(name, ucb, parameters, 3, normal(name, 6, 300))
    ucb_odd = {
        "ties": [[0, 1, 2, 3], [3, 2, 1, 0], [0, 0, 3, 3], [2, 2, 2, 2]],
        "nan": [[0, 1, 2, 3], [7, nan, 8, 9], [5, 6, 7, 8], [nan, nan, nan, nan]],
        "infinite": [[0, 1, 2, inf], [0, 1, inf, inf], [-inf, 5, 6, 7], [1, 1, 1, 1]],
    }
    for label, samples in ucb_odd.items():
        for top_k in (None, 3):
            for alpha in (0.4, 0.9):
                yield case(
                    f"ucb-{label}-alpha-{alpha}-top-{top_k}",
                    ucb,
                    {"alpha": alpha, "samples": 4},
                    top_k,
                    samples,
                )

    # exactly on a draw, where a NaN further up does not matter
    samples = [[1.5] * 5, [0, nan, 1, 2, 3], [1.75] * 5, [nan] * 5]
    for top_k in (None, 2):
        parameters = {"alpha": 0.5, "samples": 5}
        yield case(f"ucb-nan-on-a-draw-top-{top_k}", ucb, parameters, top_k, samples)

    # Epsilon-greedy: enough of each shape to see it both explore and not
    greedy = "EpsilonGreedy"
    for n_arms, top_k in shapes:
        for epsilon in (0.0, 0.25, 0.6, 1.0):
            name = f"epsilon-greedy-{epsilon}-{n_arms}-arms-top-{top_k}"
            parameters = {"epsilon": epsilon, "samples": 6}
            yield case(name, greedy, parameters, top_k, normal(name, n_arms, 6))
    name, parameters = "epsilon-greedy-many-draws", {"epsilon": 0.1, "samples": 31}
    yield case(name, greedy, parameters, 5, normal(name, 5, 31, 0.05))
    greedy_odd = {
        "ties": [[1, 0, 1, 0], [0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5], [0, 0, 0, 0]],
        "nan": [[1, 0, 1, 0], [0, nan, 0, 1], [2, 2, 2, 2], [0, 0, 0, nan]],
    }
    for label, samples in greedy_odd.items():
        for top_k in (None, 3):
            yield case(
                f"epsilon-greedy-{label}-top-{top_k}",
                greedy,
                {"epsilon": 0.1, "samples": 4},
                top_k,
                samples,
            )

    # EXP3A: eta sharpens the weights, gamma mixes in the uniform
    exp3a = "EXP3A"
    for n_arms, top_k in shapes:
        for gamma, eta in ((0.0, 1.0), (0.3, 4.0), (1.0, 1.0)):
            name = f"exp3a-gamma-{gamma}-{n_arms}-arms-top-{top_k}"
            parameters = {"gamma": gamma, "eta": eta, "samples": 5}
            yield case(name, exp3a, parameters, top_k, normal(name, n_arms, 5, 1.0))
    name, parameters = "exp3a-many-draws", {"gamma": 0.0, "eta": 1.0, "samples": 31}
    yield case(name, exp3a, parameters, 2, normal(name, 5, 31))
    # the slot probabilities are hardest to integrate for wide slates
    parameters = {"gamma": 0.0, "eta": 1.0, "samples": 1}
    yield case("exp3a-wide", exp3a, parameters, 16, np.zeros((16, 1)))
    yield case("exp3a-long", exp3a, parameters, 40, np.zeros((40, 1)))
    # weights that underflow to zero leave fewer arms than slots
    for top_k in (None, 1, 2, 3, 4, 5):
        samples = [[0, 0], [5, 5], [1, 1], [4.75, 4.75], [2, 2]]
        parameters = {"gamma": 0.0, "eta": 1000.0, "samples": 2}
        yield case(f"exp3a-underflow-top-{top_k}", exp3a, parameters, top_k, samples)
    # a NaN mean scores worst, and an infinite one takes all the weight
    exp3a_odd = {
        "nan": [[nan, 9], [1, 1], [2, 2], [inf, -inf]],
        "infinite": [[5, 5], [inf, 0], [nan, 1], [1, inf], [-inf, 0]],
        "all-nan": [[nan, 1], [0, nan], [nan, nan]],
    }
    for label, samples in exp3a_odd.items():
        for top_k in (None, 2, 3):
            for gamma in (0.0, 0.25):
                name = f"exp3a-{label}-gamma-{gamma}-top-{top_k}"
                parameters = {"gamma": gamma, "eta": 1.0, "samples": 2}
                yield case(name, exp3a, parameters, top_k, samples)
    # weights near 1e-310 still split the later slots by their ratio, though
    # the slot times overflow and some libraries' log is wrong down there
    for top_k in (2, 3, 4):
        samples = [[0, 0], [1, 1], [0.287, 0.287], [0.288, 0.288]]
        parameters = {"gamma": 0.0, "eta": 1000.0, "samples": 2}
        yield case(f"exp3a-tiny-top-{top_k}", exp3a, parameters, top_k, samples)
    for top_k in (None, 3):
        samples = [[0, 0], [3, 3], [1, 1], [3, 3]]
        parameters = {"gamma": 0.0, "eta": 12.0, "samples": 2}
        yield case(f"exp3a-lopsided-top-{top_k}", exp3a, parameters, top_k, samples)

    # Information-directed sampling
    ids = "InformationDirectedSampling"
    for n_arms, top_k in [*shapes, (7, 4)]:
        for n_draws in (6, 15, 40):
            name = f"ids-{n_draws}-draws-{n_arms}-arms-top-{top_k}"
            samples = normal(name, n_arms, n_draws)
            yield case(name, ids, {"samples": n_draws}, top_k, samples)
    # a worse mean on a wider arm: regret traded for information
    for n_arms, top_k in [(2, None), (3, None), (5, None), (4, 2), (5, 3), (5, 5)]:
        for n_draws in (12, 30):
            name = f"ids-mixed-{n_draws}-draws-{n_arms}-arms-top-{top_k}"
            r, i = rng(name), np.arange(n_arms)[:, None]
            wide = (0.5 + i) * r.normal(size=(n_arms, n_draws)) - 0.4 * i
            yield case(name, ids, {"samples": n_draws}, top_k, np.round(wide, 3))
    # the same with ties, which count as an even part of a win for each arm
    # (seeds picked so that two arms do mix)
    for n_arms, top_k, seed in [(4, None, 11), (5, None, 30), (5, 3, 26)]:
        name = f"ids-mixed-ties-{n_arms}-arms-top-{top_k}"
        r, i = np.random.default_rng(seed), np.arange(n_arms)[:, None]
        values = np.array([-2.3, -0.9, 0.2, 1.1, 2.9])
        spread = 1 + np.minimum(i, 1)
        steps = np.clip(np.rint(spread * r.normal(size=(n_arms, 15)) + 2 - i / 4), 0, 4)
        yield case(name, ids, {"samples": 15}, top_k, values[steps.astype(int)])
    r = rng("ids")
    # ties within a draw, not between arm totals
    few = np.array([0.1, 0.7, 1.9])[r.integers(0, 3, size=(5, 8))]
    twins = normal("ids-twins", 3, 8)
    ids_odd = {
        "tied-draws": few,
        "twin-arms": np.round(np.vstack([twins, twins[:2]]) * 4) / 4,
        "resolved": [[1] * 4, [3] * 4, [2] * 4, [0] * 4],
        "resolved-tie": [[1] * 4, [3] * 4, [3] * 4, [0] * 4],
        "one-arm-always-best": [[5, 6, 7, 8], [1, 4, 2, 3], [2, 1, 4, 0], [0] * 4],
        # no regret and no gain, against an arm with some of each
        "never-beaten": [[0, 0.75, 0.25, 0.75], [0.75] * 4, [0, 0.25, 0, 0]],
        # squares underflow, so every ratio is infinite
        "nothing-to-learn": [[0, 1e-170], [2e-170, 0], [0, 0]],
        "infinite-draw": [[1, inf, 0, 2], [0, 3, 1, 1], [2, 0, nan, 0], [1, 1, 2, 0]],
        "no-finite-draw": [[nan, 1], [2, inf], [0, 0]],
    }
    for label, samples in ids_odd.items():
        n_draws = len(samples[0])
        for top_k in (None, 3):
            name = f"ids-{label}-top-{top_k}"
            yield case(name, ids, {"samples": n_draws}, top_k, samples)
    # arms that a reward function rules out: only a slate with room left has them
    out, odd = [-inf] * 4, [nan, -inf, -inf, nan]
    ids_ruled_out = {
        "ruled-out": [out, [0, 3, 1, 1], [2, 0, 1, 0], out, [1, 1, 2, 0]],
        # with an arm that is out in some draws only, which is an overflow
        "ruled-out-odd": [[1, -inf, 0, 2], odd, [0, 3, 1, 1], [1, 1, 2, 0], out],
        "ruled-out-but-one": [out, [-5, -7, -6, -5], odd],
        "all-ruled-out": [out, odd, out],
    }
    for label, samples in ids_ruled_out.items():
        for top_k in (None, 2, 5):
            name = f"ids-{label}-top-{top_k}"
            yield case(name, ids, {"samples": 4}, top_k, samples)


def answer(case: Case) -> Case:
    """``case`` with its decisions and Python's answer, refused if rounding
    decides it: another language may round differently and be right."""
    rng = Record(zlib.crc32(case["id"].encode()) + 1)
    expect = run(case, rng)
    done = {**case, "decisions": rng.log, "expect": expect}
    samples = np.array(case["samples"])
    more = np.array(case.get("more_samples", []), dtype=np.float64)
    finite = samples[np.isfinite(samples)]
    # sums and means of these are exact in any order; IDS also splits ties
    exact = np.all(finite * 4 % 1 == 0) and samples.shape[1] in (1, 2, 4, 8)
    if exact and case["policy"] != "InformationDirectedSampling" and not more.size:
        return done
    for seed in range(5):
        r = np.random.default_rng(seed)
        nudge: Dict[float, float] = {}  # by value, so ties stay ties
        for v in map(float, np.unique([*finite, *more[np.isfinite(more)]])):
            nudge[v] = v * (1 + 1e-12 * r.uniform(-1, 1))
        nudged = {
            key: [[nudge.get(v, v) for v in row] for row in case[key]]
            for key in ("samples", "more_samples")
            if key in case
        }
        again = run({**done, **nudged}, Replay(rng.log))
        same = all(again[k] == expect[k] for k in expect if k != "probabilities")
        p, q = again["probabilities"], expect["probabilities"]
        if not same or not np.allclose(p, q, rtol=0, atol=1e-8):
            raise ValueError(f"{case['id']} depends on rounding")
    return done


def _plain(value: Any) -> Any:
    """JSON has no NaN or infinities: write them as strings ``float`` reads."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def write(cases: Sequence[Case], path: Path) -> None:
    """One key per line and one row per line, so a diff shows what moved."""

    def lines(value: Any, pad: str) -> str:
        nested = isinstance(value, list) and value
        if nested and isinstance(value[0], (list, dict)):
            rows = ",\n".join(f"{pad}  {json.dumps(v)}" for v in value)
            return f"[\n{rows}\n{pad}]"
        if isinstance(value, dict) and "probabilities" in value:
            rows = ",\n".join(
                f'{pad}  "{k}": {lines(v, pad + "  ")}' for k, v in value.items()
            )
            return f"{{\n{rows}\n{pad}}}"
        return json.dumps(value)

    blocks = [
        "  {\n"
        + ",\n".join(f'    "{k}": {lines(v, "    ")}' for k, v in _plain(c).items())
        + "\n  }"
        for c in cases
    ]
    path.write_text("[\n" + ",\n".join(blocks) + "\n]\n", encoding="utf-8")


def load() -> List[Case]:
    """Every recorded case."""
    return [
        case
        for path in sorted(FOLDER.glob("*.json"))
        for case in json.loads(path.read_text(encoding="utf-8"))
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", nargs="+", default=[], metavar="ID")
    update = set(parser.parse_args().update)
    old = {case["id"]: case for case in load()}
    files: Dict[str, List[Case]] = {}
    changed = []
    for recipe in recipes():
        case = old.pop(recipe["id"], None)
        if case is None or recipe["id"] in update:
            case = answer(recipe)
            changed.append(case["id"])
        files.setdefault(case["policy"], []).append(case)
    for case in old.values():  # recorded, but no longer in recipes()
        files.setdefault(case["policy"], []).append(case)
    for policy, cases in files.items():
        write(cases, FOLDER / f"{policy}.json")
    print(
        f"wrote {len(changed)} cases, kept {sum(map(len, files.values())) - len(changed)}"
    )


if __name__ == "__main__":
    main()
