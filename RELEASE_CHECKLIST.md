# Anspectra 1.5.0 Release Checklist

First public release. Nothing is published until every "Blocked"
item below is cleared by the maintainer.

## Done (stage-17 pre-publish audit, 2026-12-26)

- [x] README claims checked against benchmark/research evidence;
      overclaims removed, beta status stated, limitations section
      kept prominent, benchmark/research links absolute (not in sdist).
- [x] All README python blocks and all `examples/*.py` execute.
- [x] Full test suite passes (native build); branch coverage measured
      and reported in the audit. Real-framework bridge tests skip
      cleanly when torch/tflite are absent.
- [x] Pure-Python fallback verified (`ANSPECTRA_DISABLE_NATIVE=1`
      test subset; sdist install with `ANSPECTRA_NO_NATIVE=1`).
- [x] `mypy src/anspectra` clean; `py.typed` + `_native.pyi` shipped.
- [x] Native C entry points: checked dimension multiplication,
      halo clamping, buffer-size validation, hostile-input tests.
- [x] No eval/exec/pickle/subprocess/network code in the package;
      bridges only load user-supplied models via user frameworks.
- [x] LICENSE (MIT), metadata URLs/classifiers/keywords, extras
      (`onnx`, `litert`, `tflite`, `torch`, `dev`), Python >=3.9
      grammar check; CI matrix 3.9-3.13 defined.
- [x] CHANGELOG, CONTRIBUTING, SECURITY.md, issue templates.
- [x] Wheel contains no `_native.c`/junk; sdist contains sources,
      tests, examples, docs and `_native.c` for source builds.
- [x] `python -m build` + `twine check` pass; clean-venv installs of
      wheel and sdist smoke-tested.
- [x] Determinism, thread-safety and memory-growth tests in suite
      (`tests/test_brutal.py`).

## Blocked (maintainer actions, in order)

- [ ] **GitHub push**: push current tree (incl. `.github/`,
      `SECURITY.md`, `RELEASE_CHECKLIST.md`) to
      https://github.com/goutamnarayankar/Anspectra `main` with
      distinct descriptive commits. Verify CI (3.9-3.13) goes green.
- [ ] **Wheels CI run**: trigger `.github/workflows/wheels.yml`
      (tag `v1.5.0` or workflow_dispatch); verify Linux/macOS
      universal2/Windows wheels for cp39-cp313 build and their
      smoke tests report `native_available` as expected. A fallback
      (pure-Python) wheel on any platform must be investigated
      before publishing, not silently shipped.
- [ ] **PyPI account/token**: maintainer creates PyPI account,
      enables 2FA, creates a scoped API token and provides it via a
      secure flow (never in chat). Confirm the name `anspectra` is
      still available at upload time.
- [ ] **Publish**: upload sdist + CI wheels with twine, then verify
      `pip install anspectra` in a clean venv on at least one
      non-Linux platform if available.
- [ ] **Post-publish**: GitHub release notes from CHANGELOG, enable
      private vulnerability reporting (SECURITY.md links to it),
      announce only with benchmark conditions attached.

## Known limitations accepted for 1.5.0

See README "Honest limitations". In short: beta, local
size-preserving ops only for tiling, bounded/robust error control
depends on Lipschitz/statistical assumptions, mean-pool Cortex is
not a drop-in CNN/ViT accelerator, OpenCV dense still wins cheap
ops on real compressed video, real-world validation limited.
