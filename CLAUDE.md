# CLAUDE.md

## Development Commands

- **Install dependencies**: `uv sync`
- **Run tests**: `uv run pytest`
- **Run tests with coverage** (matches CI): `uv run pytest tests --cov=./ --cov-report=term-missing`
- **Type checking**: `uv run pyright`

## Linting and Formatting

This project uses **ruff** for both linting and formatting.

After editing Python files, run:

```bash
uv run ruff format .
uv run ruff check --fix .
```

- `ruff format` — black-compatible formatting
- `ruff check --fix` — linting with auto-fix (import sorting, safe fixes)

## Benchmarks

Benchmarks use `pytest-benchmark` and live in `benchmarks/`. They are **not** part of the main test suite — run them explicitly.

```bash
# Run all benchmarks
uv run pytest benchmarks/ -v --override-ini="addopts="

# Exclude slow (1M feature) cases
uv run pytest benchmarks/ -v --override-ini="addopts=" -m "not slow"

# Only GLM benchmarks
uv run pytest benchmarks/ -v --override-ini="addopts=" -k "glm"

# Save a named baseline
uv run pytest benchmarks/ -v --override-ini="addopts=" --benchmark-save=baseline

# Compare against a saved baseline
uv run pytest benchmarks/ -v --override-ini="addopts=" --benchmark-compare=baseline
```

Saved baselines go to `.benchmarks/`.

## Go module and conformance cases

`go/bayesianbandits/` reimplements the policies and agents, for files `save_state` wrote. `conformance/` holds the recorded answers both languages must give (see its README).

- **Go tests**: `cd go/bayesianbandits && go test -count=1 ./...` (without `-count=1`, Go reuses a pass after the cases change)
- A change in Python to a policy, to how a model draws, to an agent's pull or to what `save_state` writes needs new cases, and the same change in Go or a reason in `conformance/support.json`
- Never change a recorded answer to make a test pass. Ask the maintainer first

## Project Structure

- Source code: `src/bayesianbandits/`
- Tests: `tests/`
- Benchmarks: `benchmarks/`
- Go module: `go/bayesianbandits/`
- Shared recorded answers: `conformance/`
