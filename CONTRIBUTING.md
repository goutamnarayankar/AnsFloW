# Contributing to Anspectra

Thanks for helping make change-proportional vision faster and safer.

## Development setup

```bash
git clone https://github.com/goutamnarayankar/Anspectra
cd Anspectra
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Running tests and coverage

```bash
pytest
pytest --cov=anspectra --cov-report=term-missing
```

Every public API change needs tests, including error cases. Please keep
branch coverage at or above the level you found it; explain any
uncovered lines in your pull request.

## Building the package

```bash
python -m build
twine check dist/*
```

Do not publish to PyPI from a pull request; releases are cut by the
maintainer after benchmarks and changelog updates.

## Guidelines

- Preserve the public API; deprecate before removing.
- Keep the package tiny and CPU-first: NumPy + Pillow only at runtime.
- Validate inputs with clear `TypeError`/`ValueError` messages.
- Streaming operations must remain correct at tile borders: respect the
  operator `halo` and reference-frame drift accounting.
- Be honest in docs and benchmarks: report scene, operator, hardware and
  accuracy alongside any speedup. No unqualified novelty or
  "better than X" claims.
- Add a CHANGELOG entry under an "Unreleased" heading.

## Reporting bugs

Include Python/NumPy versions, a minimal reproduction (synthetic frames
are perfect), expected vs actual output, and whether exact mode was used.
