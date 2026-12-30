# Conformance cases

Recorded answers that every language's implementation has to give. They are only data, and nothing here is specific to Python apart from the script that records them.

- `policies/*.json`: one file per policy, one context per case.
- `draws/*.json`: one file per model, some rows to draw at per case.
- `models/*.safetensors`: the files `save_state` wrote for the draw cases.
- `support.json`: what a language leaves out, and why.
- `generate.py`, `generate_draws.py`: record cases from the Python library.
- `changed.py`: lists recorded answers that a branch changes.

Python runs them in `tests/test_conformance.py`, Go in `go/bayesianbandits/conformance_test.go` and `draws_test.go`.

## A policy case

| Key | Meaning |
| --- | --- |
| `policy`, `parameters` | the Python class and its constructor arguments |
| `top_k` | the slate size, or `null` to choose one arm |
| `samples` | posterior draws, `samples[arm][draw]` |
| `more_samples` | the extra draws `ThompsonSampling` estimates probabilities from |
| `decisions` | the random choices made, in order |
| `expect` | `pick` and `probabilities[arm]`, or with `top_k`, `picks` and `probabilities[slot][arm]` |

NaN and the infinities are the strings `"nan"`, `"inf"` and `"-inf"`. Picks must match exactly and probabilities to 1e-9. A NaN score ranks as minus infinity.

Languages don't share a random number generator, so a case records what was chosen at random, and a test hands those choices back:

| Decision | Meaning |
| --- | --- |
| `uniform` | a number in [0, 1) |
| `integer`, `below` | a whole number in [0, `below`) |
| `choose`, `from` | different numbers in [0, `from`), in random order |
| `weighted`, `weights` | different indices, each drawn in proportion to the `weights` not drawn yet |

A test should also check what the policy asked for: the kind, the sizes, and the weights to 1e-9.

What each policy uses them for:

- `EpsilonGreedy`: `uniform` below epsilon explores, then `integer` for one arm or `choose` for a slate.
- `EXP3A`: `uniform` picks the first arm whose cumulative weight passes it, `weighted` a slate. If fewer weights than slots are above zero, `choose` picks which zero-weight arms fill the slate (counted among those arms), and a second `choose` orders it, starting from the positive arms in index order and then the chosen ones.
- `InformationDirectedSampling`: one `integer` per draw that overflowed, choosing its replacement among the finite draws, then one `uniform` per slot. Below the first arm's share it plays that arm, which is the one with more information gain.

The cases can't test a language's own random sampling, so each one also needs a test that its picks follow the probabilities it reports.

## A draw case

A language loads the case's file and draws at its rows. How to read the file is described at the top of `src/bayesianbandits/_serving.py`.

| Key | Meaning |
| --- | --- |
| `model`, `parameters` | the Python class and its constructor arguments |
| `file`, `sha256` | the model in `models/` |
| `features` | how many features a row has |
| `rows` | each row's `[feature, value]` pairs. One listed twice adds up, and the rest are zero |
| `decisions` | the random numbers drawn, in order |
| `expect` | what Python draws, or `refused` for a model only Python can draw from |

For the Gaussian models, `expect` has the `mean` and `covariance` of the rows' scores, which come before the inverse `link`, and the `response` at the mean, which comes after it. Languages may use their normals in different ways, so a case records none. Set each normal in turn to 1 and the others to 0, and what that adds to the mean multiplies out to the exact covariance. With a `chi_square` decision, the covariance is for that value of it.

For the Gamma and Dirichlet models, `expect` has `samples[row][draw]`. The decisions go through the draws of the first row, then of the next. A `gamma` has rate 1 and the `shape` recorded with it.

Means, covariances and samples must match to 1e-9, a covariance relative to the two standard deviations. A test should also take the rows two at a time: a mistake in which parts of the factor a feature needs is hidden when the other rows need them too.

## Changing them

Add inputs to `recipes()` in `generate.py` or `generate_draws.py`, then run

```bash
uv run python conformance/generate.py
uv run python conformance/generate_draws.py
```

They only write new cases. `generate.py` refuses one whose answer depends on rounding. To change a recorded answer, name the case with `--update`, or for draws the model file. CI then fails until a maintainer adds the `expected-answers-approved` label to the pull request.

When running Go's tests by hand, use `go test -count=1 ./...`. Go caches a pass, and doesn't notice that files outside its module changed.
