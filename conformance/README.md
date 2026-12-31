# Conformance cases

Recorded answers that every language's implementation has to give. They are only data, and nothing here is specific to Python apart from the script that records them.

- `policies/*.json`: one file per policy, one context per case.
- `draws/*.json`: one file per model, some rows to draw at per case.
- `agents/*.json`: one file per agent, one pull per case.
- `models/*.safetensors`: the files `save_state` wrote for the draw and agent cases.
- `support.json`: what a language leaves out, and why. `reward.spread` is a reward of the agent cases.
- `generate.py`, `generate_draws.py`, `generate_agents.py`: record cases from the Python library.
- `changed.py`: lists recorded answers that a branch changes.

Python runs them in `tests/test_conformance.py`, Go in `conformance_test.go`, `draws_test.go` and `agent_test.go` in `go/bayesianbandits`.

## A policy case

| Key | Meaning |
| --- | --- |
| `policy`, `parameters` | the Python class and its constructor arguments |
| `top_k` | the slate size, or `null` to choose one arm |
| `samples` | posterior draws, `samples[arm][draw]` |
| `more_samples` | the extra draws `ThompsonSampling` estimates probabilities from |
| `decisions` | the random choices made, in order |
| `expect` | `pick` and `probabilities[arm]`, or with `top_k`, `picks` and `probabilities[slot][arm]` |

NaN and the infinities are the strings `"nan"`, `"inf"` and `"-inf"`. Picks must match exactly and probabilities to 1e-9. A NaN score ranks as minus infinity. InformationDirectedSampling decides as if arms at minus infinity or NaN in every draw were not there, and they only take the places of a slate that are left over, in order.

Languages don't share a random number generator, so a case records what was chosen at random, and a test hands those choices back:

| Decision | Meaning |
| --- | --- |
| `uniform` | a number in [0, 1) |
| `integer`, `below` | a whole number in [0, `below`) |
| `choose`, `from` | different numbers in [0, `from`), in random order |
| `weighted`, `weights` | different indices, each drawn in proportion to the `weights` not drawn yet |

A test should also check what the policy asked for: the kind, the sizes, and the weights to 1e-9.

The docstrings in `src/bayesianbandits/policies` say how each policy scores the arms. Beyond those:

- Ties go to the arm that comes first. A slate is never longer than the arms.
- `ThompsonSampling` counts the deciding draw along with the extra ones.
- `UpperConfidenceBound` interpolates linearly between the two draws around the quantile, as `numpy.quantile` does. Between draws `a` and `b`, at a fraction `f` of the way, it is `a + (b - a) * f`, or `b - (b - a) * (1 - f)` for `f` of 0.5 or more, so infinite draws can make it NaN. NaN draws sort last. If `f` is above 0 and any draw after `a` is NaN, so is `b`.
- `InformationDirectedSampling` splits a draw evenly among the arms tied for best in it.

What each policy uses the decisions for:

- `EpsilonGreedy`: `uniform` below epsilon explores, then `integer` for one arm or `choose` for a slate.
- `EXP3A`: `uniform` picks the first arm whose cumulative weight passes it, `weighted` a slate. If fewer weights than slots are above zero, `choose` picks which zero-weight arms fill the slate (counted among those arms), and a second `choose` orders it, starting from the positive arms in index order and then the chosen ones.
- `InformationDirectedSampling`: one `integer` per draw that overflowed, choosing its replacement among the finite draws (none if no draw is finite, and then every reward is 0), then one `uniform` per slot. Below the first arm's share it plays that arm, which is the one with more information gain.

The cases can't test a language's own random sampling, so each one also needs a test that its picks follow the probabilities it reports.

## A draw case

A language loads the case's file and draws at its rows. `src/bayesianbandits/_safetensors.py` describes the file, and `_serving.py` what drawing needs from it. The Gamma and Dirichlet models draw from the parameters in their state: a gamma's `alpha` is its shape and `beta` its rate, and a group that isn't listed has the prior.

| Key | Meaning |
| --- | --- |
| `model`, `parameters` | the Python class and its constructor arguments |
| `file`, `sha256` | the model in `models/` |
| `features` | how many features a row has |
| `rows` | each row's `[feature, value]` pairs. One listed twice adds up, and the rest are zero |
| `decisions` | the random numbers drawn, in order |
| `expect` | what Python draws, or `refused` for a model only Python can draw from |

For the Gaussian models, `expect` has the `mean` and `covariance` of the rows' scores, which come before the inverse `link`, and the `response` at the mean, which comes after it. Languages may use their normals in different ways, so a case records none. Set each normal in turn to 1 and the others to 0, and what that adds to the mean multiplies out to the exact covariance. With a `chi_square` decision, the covariance is for that value of it.

For the Gamma and Dirichlet models, `expect` has `samples[row][draw]`, and for Dirichlet also the labels of its `classes`, in the order of a draw's probabilities. The decisions go through the draws of the first row, then of the next. A `gamma` has rate 1 and the `shape` recorded with it.

Means, covariances and samples must match to 1e-9, a covariance to that times the two standard deviations. A test should also take the rows two at a time: a mistake in which parts of the factor a feature needs is hidden when the other rows need them too.

The recorded numbers are rounded, so use them as they are: a `dirichlet` may not add up to exactly 1.

For the Gaussian models, two things need tests of their own, because 1e-9 is too coarse to show them. Rows that are the same have to get the same score in every draw, even with their features listed in another order, or rounding decides between two arms that are alike. And the difference between nearly equal rows has to survive: a Cholesky factor of the rows' covariance loses it, and can put an error of 40% in the variance of a third row, so take the QR decomposition of `L⁻¹Xᵀ`.

## An agent case

A language loads the case's file as its `agent` and pulls once.

| Key | Meaning |
| --- | --- |
| `agent`, `learners` | the Python class, and the constructor arguments of each arm's learner or of the one they share |
| `file`, `sha256` | the agent in `models/` |
| `tokens` | the arms' action tokens, in the file's order |
| `contexts` | how many contexts the pull is for. Without it there is one, and `expect` has that one's answer instead of a list |
| `features`, `rows` | as in a draw case. `Agent` has no rows and draws at `[1]`, `ContextualAgent` has a row for each context, and `LipschitzContextualAgent` has what its featurizer makes: every context's row for the first arm, then for the next |
| `policy`, `parameters`, `top_k` | as in a policy case |
| `reward` | the reward function, or null |
| `decisions` | the random numbers and choices, in order |
| `expect` | the token or tokens picked and their `probabilities`, or `refused` |

The rewards are

- `price`: the draw times the arm's token
- `price to 2`: the same, but `-Infinity` for a token over 2
- `price above 1`: the draw times the token, but only in contexts whose first feature is over 1
- `share`: the draw over the total of all arms in that draw and context
- `spread`: the draw over the total of all contexts in that draw, for that arm
- `class`: the probability of class 1, plus twice that of class 2

Arms that share a Gaussian learner share its draws, whatever the policy. When neither the policy nor the reward compares arms within a draw, Python draws for each arm and context separately. That is faster and gives each the same distribution, but its picks vary more between pulls.

The contexts of a pull share a Gaussian learner's draws too, so ThompsonSampling picks the same arm in two that are the same. No case pulls that way, so it needs a test of its own. Gamma and Dirichlet models draw for each row separately. When a policy decides from many draws and no reward compares contexts, those can also have draws of their own, which takes less memory. Only a case without a `policy` still needs the draws they share.

The deciding draws come first, all of one arm's before the next arm's, and within an arm those of one context before the next. ThompsonSampling's further draws follow in the same order, and the other policies' choices come last. No case with several contexts has such choices, so their order between contexts is free.

A case without a `policy` has Gaussian learners. Its `expect` is the `mean` and `covariance` of the rewards a policy is given, found as in a draw case. With several contexts, these have the first arm's reward in each of them, then the next arm's. Learners take turns with the normals, so arms with their own learner have no covariance. There is one `chi_square` for each learner that needs one.

## Changing them

Add inputs to `recipes()` in the one that makes them, then run

```bash
uv run python conformance/generate.py
uv run python conformance/generate_draws.py
uv run python conformance/generate_agents.py
```

They only write new cases. `generate.py` refuses one whose answer changes when it nudges the draws a few times, which finds most of those that depend on rounding. It skips that for a few small round numbers, whose sums are exact. To change a recorded answer, name the case with `--update`, or for draws and agents the model file. CI then fails until a maintainer adds the `expected-answers-approved` label to the pull request.

When running Go's tests by hand, use `go test -count=1 ./...`. Go caches a pass, and doesn't notice that files outside its module changed.
