from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_ci_python_matrix_respects_declared_runtime_and_covers_314():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    requirement = project["project"]["requires-python"]
    match = re.fullmatch(r">=([0-9]+)\.([0-9]+)", requirement)
    assert match, f"Unexpected requires-python expression: {requirement!r}"
    minimum = tuple(map(int, match.groups()))

    workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    matrix_match = re.search(
        r"python-version:\s*\[([^]]+)\]", workflow, re.MULTILINE
    )
    assert matrix_match, "CI Python version matrix is missing or not an inline list"
    versions = [
        tuple(map(int, item.split(".")))
        for item in re.findall(r"[\"']([0-9]+\.[0-9]+)[\"']", matrix_match.group(1))
    ]
    assert versions, "CI Python version matrix is empty"
    assert all(version >= minimum for version in versions), (
        f"CI matrix {versions!r} includes a runtime below {requirement}"
    )
    assert (3, 14) in versions, "CI must cover the maintainer's Python 3.14 runtime"


def test_current_package_version_has_nonempty_release_notes():
    init_source = (ROOT / "src/kaggle_fleet/__init__.py").read_text()
    version_match = re.search(r'__version__\s*=\s*[\"\']([^\"\']+)', init_source)
    assert version_match, "Package version declaration is missing"
    version = version_match.group(1)

    changelog = (ROOT / "CHANGELOG.md").read_text()
    section_match = re.search(
        rf"^## \[\s*{re.escape(version)}\s*\] - \d{{4}}-\d{{2}}-\d{{2}}\s*$\n(.*?)(?=^## \[|\Z)",
        changelog,
        re.MULTILINE | re.DOTALL,
    )
    assert section_match, f"CHANGELOG.md has no dated release section for {version}"
    assert any(line.startswith("- ") for line in section_match.group(1).splitlines()), (
        f"Release notes for {version} are empty"
    )
