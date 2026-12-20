# Releasing KaggleFleet

This repository is an independent GitHub repository at https://github.com/totiendat5101103024/KaggleFleet. It currently
publishes release artifacts through **GitHub Releases only**. The PyPI publishing
job is intentionally disabled: the `kaggle-fleet` package name was already used
by the original project, and this repository must not attempt to publish to that
namespace without verified ownership and an authorized publisher configuration.

## Automated release flow

1. Update `__version__` in `src/kaggle_fleet/__init__.py` using Semantic Versioning.
2. Move the corresponding entries in `CHANGELOG.md` from `[Unreleased]` to a
   versioned heading such as `## [0.6.0] - YYYY-MM-DD`.
3. Open and merge a pull request into `main`.
4. The CI workflow runs lint, the Python test matrix, package build and browser E2E.
5. When CI succeeds for the latest `main` commit, the Auto Release workflow creates
   the matching `vX.Y.Z` tag and dispatches `release.yml`.
6. The Release workflow verifies that the tag points to a commit on `main`, checks
   the package version and changelog notes, builds the wheel and source archive,
   and attaches them to a GitHub Release.

The auto-release workflow skips creating a tag if the tag already exists or if
`main` advanced after its CI run. A failed CI run does not trigger a release.

## Local release checks

Run these checks from a clean checkout before opening the release pull request:

```bash
python -m pip install -e ".[dev]" build twine
ruff check src tests
pytest -q
python -m build
twine check --strict dist/*
unzip -l dist/*.whl | grep "kaggle_fleet/server/static/index.html"
```

## Installing this independent repository

For a source install:

```bash
pipx install "git+https://github.com/totiendat5101103024/KaggleFleet.git"
```

To pin a specific release:

```bash
pipx install "git+https://github.com/totiendat5101103024/KaggleFleet.git@v0.6.0"
```

## Future PyPI publishing

Do not enable PyPI publishing merely by adding an environment or Trusted Publisher
entry. First verify that the project owner is authorized to publish the chosen
package name, decide whether a new distribution name is required, and configure
Trusted Publishing for this exact GitHub owner, repository and workflow. Only then
should a dedicated publish job be added to `release.yml`.

## README media

Images in `README.md` use absolute `raw.githubusercontent.com` URLs under this
repository so that the banner and screenshots render on GitHub.
