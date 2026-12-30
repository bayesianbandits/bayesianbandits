"""Record the draw cases in ``conformance/draws`` from the Python library.

    uv run python conformance/generate_draws.py               # add missing cases
    uv run python conformance/generate_draws.py --update FILE # rewrite this model

Each case names a file ``save_state`` wrote, in ``conformance/models``, and
what the library's own ``sample`` draws from it. See ``conformance/README.md``
for the format.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Sequence, Set, Tuple

import numpy as np
import scipy.sparse as sp
from generate import Case, write

import bayesianbandits as bb

FOLDER = Path(__file__).parent / "draws"
MODELS = Path(__file__).parent / "models"
Rows = List[List[Tuple[int, float]]]

#: More draws than any case has normals, whichever way ``sample`` works
DRAWS = 200


class Clipped(bb.NormalRegressor):
    """Draws in its own way, so no other language can."""

    def sample(self, X: Any, size: int = 1) -> Any:
        return super().sample(X, size).clip(0, 1)


class UnitNormals:
    """Gives each draw one of the normals as 1 and the rest as 0. The last
    draw gets none, so it is the mean, and the others' distances from it
    multiply out to the exact covariance."""

    def __init__(self, chi_square: float):
        self.chi_square = chi_square
        self.decisions: List[Dict[str, float]] = []
        self.used = 0

    def standard_normal(self, shape: Tuple[int, int]) -> Any:
        z = np.zeros(shape)
        by_draw = z if shape[0] == DRAWS else z.T
        assert len(by_draw) == DRAWS
        n = by_draw.shape[1]
        by_draw[range(self.used, self.used + n), range(n)] = 1.0
        self.used += n
        assert self.used < DRAWS
        return z

    def chisquare(self, df: float, size: int) -> Any:
        self.decisions.append({"chi_square": self.chi_square, "df": float(df)})
        return np.full(size, self.chi_square)


class Grouped(np.random.Generator):  # scipy takes nothing else
    """A generator for the Gamma and Dirichlet models. With ``log`` it hands
    those decisions back, and otherwise it makes and records them."""

    def __init__(self, log: Sequence[Dict[str, Any]] = ()):
        super().__init__(np.random.PCG64(1))
        self.left = list(log)
        self.replaying = bool(log)
        self.decisions: List[Dict[str, Any]] = []

    def _next(self, kind: str, given: str, value: Any, draw: Any) -> Any:
        if self.replaying:
            decision = self.left.pop(0)
            np.testing.assert_allclose(value, decision[given], rtol=1e-12)
        else:
            decision = {kind: np.round(draw(), 6).tolist(), given: value}
        self.decisions.append(decision)
        return decision[kind]

    def standard_gamma(self, shape: Any, size: Any) -> Any:
        a, draw = float(np.ravel(shape)[0]), super().standard_gamma
        draws = [
            self._next("gamma", "shape", a, lambda: draw(a))
            for _ in range(int(np.prod(size)))
        ]
        return np.reshape(draws, size)

    def dirichlet(self, alpha: Any, size: int) -> Any:
        a, draw = np.asarray(alpha).tolist(), super().dirichlet
        return np.array(
            [
                self._next("dirichlet", "concentration", a, lambda: draw(a))
                for _ in range(size)
            ]
        )


def build(case: Case) -> Any:
    """The case's model as its constructor makes it."""
    parameters = dict(case["parameters"])
    for name in ("mu", "lam"):
        if isinstance(parameters.get(name), list):
            parameters[name] = np.array(parameters[name])
    if "alphas" in parameters:  # pairs, since JSON would make the labels strings
        parameters["alphas"] = {label: a for label, a in parameters["alphas"]}
    own = {"Clipped": Clipped}
    return (own.get(case["model"]) or getattr(bb, case["model"]))(**parameters)


def matrix(rows: Rows, features: int, sparse: bool) -> Any:
    X = np.zeros((len(rows), features))
    for i, row in enumerate(rows):
        for feature, value in row:
            X[i, feature] += value
    return sp.csc_array(X) if sparse else X


def run(case: Case, est: Any) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """What ``est`` draws at the case's rows, and what it left to chance."""
    if case["model"] == "Clipped":
        return [], {"refused": True}
    X = matrix(case["rows"], case["features"], getattr(est, "sparse", False))
    est.sample(X)  # an unfitted model makes its prior and generator here
    if not hasattr(est, "sparse"):
        est.random_state = grouped = Grouped(case.get("decisions", ()))
        samples = np.moveaxis(est.sample(X, size=2), 0, 1).tolist()
        assert grouped.decisions and not grouped.left
        labels = getattr(est, "classes_", None)
        expect = {} if labels is None else {"classes": labels.tolist()}
        return grouped.decisions, {**expect, "samples": samples}
    response = est.predict(X).tolist()
    est.random_state_ = normals = UnitNormals(chi_square=3.0)
    est._inverse_link = lambda scores: scores
    scores = est.sample(X, size=DRAWS)
    away = scores - scores[-1]
    return normals.decisions, {
        "mean": scores[-1].tolist(),
        "covariance": (away.T @ away).tolist(),
        "link": getattr(est, "link", "identity"),
        "response": response,
    }


def restore(case: Case) -> Any:
    """The case's model from its file, not from the one still in memory."""
    est = build(case)
    est.load_state_dict(bb.load_state(MODELS / case["file"]))
    return est


def digest(case: Case) -> str:
    return hashlib.sha256((MODELS / case["file"]).read_bytes()).hexdigest()


Train = Callable[[Any], Any]


def recipes() -> Iterator[Tuple[Case, Train]]:
    """Every case's inputs, and what its model learns before it is saved."""
    rng = np.random.default_rng(0)
    # 0 to 4 are one-hot, 5 and 6 are seen with them, 7 to 11 never
    alone = np.zeros((30, 12))
    alone[np.arange(30), rng.integers(0, 5, 30)] = 1.0
    coupled = alone.copy()
    coupled[:, 5:7] = rng.standard_normal((30, 2)).round(2)
    y = (alone[:, 1] + rng.standard_normal(30)).round(2)
    mixed = [(i, round(0.1 * i - 0.5, 1)) for i in range(12)]
    # fewer rows than features between them, then the other way round
    few: Rows = [[(1, 1.0)], [(5, 1.0)], [(9, 1.0)], [(9, 1.0)], mixed]
    few += [[(9, 1.0), (6, 0.5), (9, 0.5), (6, 1.0)]]  # both listed twice
    many: Rows = [[(i, 1.0)] for i in range(12)]
    many += [[], [(5, 0.0)], [(6, 2.0), (1, -1.0)], [(1, 1.0), (9, 0.5), (10, -2.0)]]

    def learn(X: Any, y: Any, decay: bool = False) -> Train:
        def train(est: Any) -> None:
            sparse = getattr(est, "sparse", False)
            est.fit(sp.csc_array(X) if sparse else X, y)
            if decay:
                est.partial_fit(sp.csc_array(X[:9]) if sparse else X[:9], y[:9])
                est.decay(decay_rate=0.9)

        return train

    def nothing(est: Any) -> None:
        pass

    def cases(
        file: str, model: str, parameters: Any, train: Train, features: int, **rows: Any
    ) -> Iterator[Tuple[Case, Train]]:
        for name, which in rows.items():
            yield (
                {
                    "id": f"draws-{file}-{name}",
                    "model": model,
                    "parameters": parameters,
                    "file": f"{file}.safetensors",
                    "features": features,
                    "rows": which,
                },
                train,
            )

    # The Gaussian family
    binary = (y > 0).astype(float)
    up = np.linspace(1.0, 2.1, 12).round(1).tolist()
    normal, nig = "NormalRegressor", "NormalInverseGammaRegressor"
    glm = "BayesianGLM"
    plain: Any = {"alpha": 2.0, "beta": 3.0}
    noisy: Any = {"mu": 0.5, "lam": 2.0, "a": 3.0, "b": 2.0}
    log = {"alpha": 1.5, "link": "log"}
    on: Any = {"sparse": True}
    vectors: Any = {**noisy, "mu": up, "lam": up[::-1]}
    pair: Any = {**noisy, "mu": 0.0, "lam": [[2.0, 0.5], [0.5, 1.0]]}
    for file, model, parameters, train in [
        ("normal", normal, {**plain, **on}, learn(coupled, y)),
        ("normal-dense", normal, plain, learn(coupled, y)),
        ("normal-one-hot", normal, {**plain, **on}, learn(alone, y)),
        ("normal-unfitted", normal, {**plain, **on}, nothing),
        ("nig", nig, {**noisy, **on}, learn(coupled, y, decay=True)),
        ("nig-dense", nig, noisy, learn(coupled, y)),
        ("nig-unfitted", nig, noisy, nothing),
        ("nig-vectors", nig, {**vectors, **on}, learn(coupled, y)),
        ("nig-vectors-unfitted", nig, vectors, nothing),
        ("logit", glm, {"alpha": 1.5, **on}, learn(coupled, binary)),
        ("log", glm, {**log, **on}, learn(coupled, binary, decay=True)),
        ("log-unfitted", glm, log, nothing),
        ("eb-normal", f"EmpiricalBayes{normal}", on, learn(coupled, y)),
        ("eb-glm", "EmpiricalBayesGLM", on, learn(coupled, binary)),
    ]:
        yield from cases(file, model, parameters, train, 12, few=few, many=many)
    # scores past what a double holds after the link
    steep: Rows = [[(1, x)] for x in (-1e4, -40.0, 40.0, 1e4)]
    parameters = {"alpha": 1.5, **on}
    train = learn(coupled, binary)
    yield from cases("logit", glm, parameters, train, 12, steep=steep)
    train = learn(coupled, binary, decay=True)
    yield from cases("log", glm, {**log, **on}, train, 12, steep=steep)
    rows: Rows = [[(0, 1.0)], [(1, 1.0)], [(0, 1.0), (1, -1.0)]]
    yield from cases("nig-matrix-unfitted", nig, pair, nothing, 2, all=rows)

    # a factor with fill, whose rows are not in feature order. Some columns have
    # the rows of the one before but for its first, and others only as many
    rng = np.random.default_rng(2)
    X = np.zeros((45, 60))
    for row in X:
        row[rng.choice(56, 4, replace=False)] = rng.integers(-3, 4, 4) / 2
    y = rng.standard_normal(45).round(2)
    wide: Rows = [
        [(int(j), round(float(rng.normal()), 1)) for j in rng.choice(60, 6)]
        for _ in range(5)
    ]
    narrow: Rows = [
        [(int(j), round(float(rng.normal()), 1)) for j in (3, 17, 31, 44, 58)]
        for _ in range(9)
    ]
    parameters = {**plain, **on}
    train = learn(X, y)
    yield from cases(
        "normal-fill", normal, parameters, train, 60, few=wide, many=narrow
    )
    # two groups of features never seen together, and one feature seen alone, so
    # a column of the factor with one entry comes before a longer one
    X = np.zeros((25, 8))
    X[:12, :3] = rng.integers(-2, 3, (12, 3)) / 2
    X[12:24, 3:6] = rng.integers(-2, 3, (12, 3)) / 2
    X[24, 6] = 1.0
    train = learn(X, rng.standard_normal(25).round(2))
    each: Rows = [[(i, 1.0)] for i in range(8)] + [[(1, 0.5), (4, -1.0), (7, 2.0)]]
    yield from cases("normal-groups", normal, parameters, train, 8, many=each)

    # eliminating feature 0 cancels the entry of 1 and 2, which the file then
    # leaves out, but 0 still depends on both
    X = np.array([[1, 1, 1], [1, 0, 0], [1, 0, 0], [0, 1, -0.75]])
    rows = [[(0, 1.0)], [(1, 1.0)], [(2, 1.0)], [(0, 1.0), (2, 1.0)]]
    parameters = {"alpha": 1.0, "beta": 1.0, **on}
    train = learn(X, np.array([1.0, 2.0, 0.0, 1.0]))
    yield from cases(
        "normal-cancelled", normal, parameters, train, 3, few=rows[:2], many=rows
    )

    # The Gamma and Dirichlet families, where the feature's value is the group
    groups = np.array([1, 1, 2.5, 2.5, 2.5, -3, 0])[:, None]
    counts = np.array([3, 1, 0, 2, 1, 4, 2])
    rows = [[(0, x)] for x in (2.5, 1.0, 7.0, -3.0, 1.0)] + [[]]
    gamma, dirichlet = "GammaRegressor", "DirichletClassifier"
    shape: Any = {"alpha": 2.0, "beta": 0.5}
    labels: Any = {"alphas": [[2, 0.5], [0, 1.0], [1, 3.0]]}
    named: Any = {"alphas": [["b", 0.5], ["a", 2.0]]}
    for file, model, parameters, train in [
        ("gamma", gamma, shape, learn(groups, counts, decay=True)),
        ("gamma-unfitted", gamma, shape, nothing),
        ("eb-gamma", f"EmpiricalBayes{gamma}", shape, learn(groups, counts)),
        ("dirichlet", dirichlet, labels, learn(groups, counts % 3, decay=True)),
        ("dirichlet-unfitted", dirichlet, named, nothing),
        (
            "eb-dirichlet",
            f"EmpiricalBayes{dirichlet}",
            labels,
            learn(groups, counts % 3),
        ),
    ]:
        yield from cases(file, model, parameters, train, 1, all=rows)

    train = learn(coupled[:, :2], coupled[:, 0])
    yield from cases("clipped", "Clipped", plain, train, 2, all=[[(0, 1.0)]])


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
    MODELS.mkdir(exist_ok=True)
    old = {case["id"]: case for case in load()}
    files: Dict[str, List[Case]] = {}
    written: Set[str] = set()
    count = 0
    for recipe, train in recipes():
        case, file = old.pop(recipe["id"], None), recipe["file"]
        if case is None or file in update:
            if file not in written and (file in update or not (MODELS / file).exists()):
                est = build(recipe)
                train(est)
                bb.save_state(est, MODELS / file)
                written.add(file)
            decisions, expect = run(recipe, restore(recipe))
            case = {**recipe, "sha256": digest(recipe)}
            case.update(decisions=decisions, expect=expect)
            count += 1
        files.setdefault(case["model"], []).append(case)
    for case in old.values():  # recorded, but no longer in recipes()
        files.setdefault(case["model"], []).append(case)
    for model, cases in files.items():
        write(cases, FOLDER / f"{model}.json")
    print(f"wrote {count} cases and {len(written)} model files")


if __name__ == "__main__":
    main()
