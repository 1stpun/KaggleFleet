from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kaggle_fleet.notebook_manager import NotebookManager


class TestNotebookTitleSlugAlignment(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="kfleet-title-slug-")
        self.root = Path(self.temp.name) / "notebooks"
        self.root.mkdir()
        self.staging = Path(self.temp.name) / "staging"

    def tearDown(self):
        self.temp.cleanup()

    def _write_notebook(self, path: Path, heading: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "cells": [{
                "cell_type": "markdown",
                "metadata": {},
                "source": [f"# {heading}\n"],
            }],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }), encoding="utf-8")

    def test_title_uses_filename_and_slug_matches_it(self):
        filename = "E1_cifar10_test_5Epochs.ipynb"
        path = self.root / "CIFAR-10" / filename
        self._write_notebook(path, "A completely different markdown heading")

        manager = NotebookManager(notebooks_dir=self.root, staging_dir=self.staging)
        notebooks = manager.list_notebooks()

        self.assertEqual(len(notebooks), 1)
        info = notebooks[0]
        self.assertEqual(info.title, Path(filename).stem)
        self.assertEqual(info.slug, manager.derive_slug(Path(filename).stem))
        self.assertEqual(info.relative_path, f"CIFAR-10/{filename}")

    def test_backup_copy_is_not_listed_as_a_duplicate_kernel(self):
        filename = "E1_baseline_cinic10.ipynb"
        self._write_notebook(self.root / "CINIC-10" / filename, "Active notebook")
        self._write_notebook(self.root / "CINIC-10" / "_backup" / filename, "Old backup")

        manager = NotebookManager(notebooks_dir=self.root, staging_dir=self.staging)
        notebooks = manager.list_notebooks()

        self.assertEqual([item.relative_path for item in notebooks], [f"CINIC-10/{filename}"])


if __name__ == "__main__":
    unittest.main()
