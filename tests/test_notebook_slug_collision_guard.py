from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kaggle_fleet.account_manager import AccountManager
from kaggle_fleet.kaggle_runner import KaggleRunner
from kaggle_fleet.models import RunOptions
from kaggle_fleet.notebook_manager import NotebookManager
from kaggle_fleet.storage import StorageEngine


class TestNotebookSlugCollisionGuard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.notebooks = root / "notebooks"
        self.first = self.notebooks / "CIFAR-10" / "same.ipynb"
        self.second = self.notebooks / "CIFAR-100" / "same.ipynb"
        for path in (self.first, self.second):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({
                "cells": [{"cell_type": "code", "source": ["print('ok')"]}],
                "nbformat": 4,
                "nbformat_minor": 5,
                "metadata": {},
            }), encoding="utf-8")

        self.storage = StorageEngine(base_dir=root / "hub")
        self.accounts = AccountManager(storage=self.storage)
        self.manager = NotebookManager(
            notebooks_dir=self.notebooks,
            staging_dir=root / "staging",
        )
        self.runner = KaggleRunner(
            account_manager=self.accounts,
            notebook_manager=self.manager,
            storage=self.storage,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_slug_collision_is_a_blocking_preflight_error(self):
        options = RunOptions(
            notebook=str(self.first),
            title="same",
            slug="same",
        )
        checks = self.runner.preflight_check(options)
        collision = [item for item in checks if item["code"] == "slug_collision"]
        self.assertEqual(len(collision), 1)
        self.assertEqual(collision[0]["level"], "error")
        self.assertIn("CIFAR-100/same.ipynb", collision[0]["message"])

    def test_force_cannot_bypass_slug_collision(self):
        options = RunOptions(
            notebook=str(self.first),
            title="same",
            slug="same",
            force=True,
        )
        checks = self.runner.preflight_check(options)
        collision = [item for item in checks if item["code"] == "slug_collision"]
        self.assertEqual(len(collision), 1)
        self.assertEqual(collision[0]["level"], "error")

    def test_custom_slug_without_title_is_used_as_kernel_title(self):
        options = RunOptions(
            notebook=str(self.first),
            slug="custom-kernel",
        )
        checks = self.runner.preflight_check(options)
        identity_errors = [
            item for item in checks
            if item["code"] == "kernel_identity_mismatch"
        ]
        self.assertEqual(identity_errors, [])

    def test_title_slug_mismatch_is_blocked(self):
        options = RunOptions(
            notebook=str(self.first),
            title="Different title",
            slug="same",
        )
        checks = self.runner.preflight_check(options)
        mismatch = [item for item in checks if item["code"] == "kernel_identity_mismatch"]
        self.assertEqual(len(mismatch), 1)
        self.assertEqual(mismatch[0]["level"], "error")


if __name__ == "__main__":
    unittest.main()
