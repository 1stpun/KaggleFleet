from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kaggle_fleet.cli import _load_saved_notebooks_dir
from kaggle_fleet.notebook_manager import NotebookManager
from kaggle_fleet.server.api_handlers import ApiDispatcher
from kaggle_fleet.storage import StorageEngine


def _write_notebook(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"cells": [{"cell_type": "code", "source": ["print('ok')"]}]}),
                    encoding="utf-8")


class RecursiveNotebookDiscoveryTests(unittest.TestCase):
    def test_discovers_nested_notebooks_and_keeps_unique_relative_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "current"
            _write_notebook(root / "CIFAR-10" / "same.ipynb")
            _write_notebook(root / "CIFAR-100" / "same.ipynb")
            _write_notebook(root / ".ipynb_checkpoints" / "ignored.ipynb")
            _write_notebook(root / ".hidden" / "ignored.ipynb")
            manager = NotebookManager(notebooks_dir=root, staging_dir=Path(tmp) / "staging")

            notebooks = manager.list_notebooks()

            self.assertEqual(
                {item.relative_path for item in notebooks},
                {"CIFAR-10/same.ipynb", "CIFAR-100/same.ipynb"},
            )
            self.assertEqual(len({item.slug for item in notebooks}), 1)
            self.assertTrue(all(Path(item.path).is_absolute() for item in notebooks))


class NotebookDirectoryApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.state = StorageEngine(base_dir=self.root / "state")
        self.current = self.root / "old"
        self.next_dir = self.root / "new folder" / "notebooks"
        _write_notebook(self.current / "old.ipynb")
        _write_notebook(self.next_dir / "group" / "new.ipynb")
        self.manager = NotebookManager(notebooks_dir=self.current,
                                       staging_dir=self.root / "staging")
        # The directory route only requires these two collaborators.
        self.api = ApiDispatcher.__new__(ApiDispatcher)
        self.api.notebook_manager = self.manager
        self.api.storage = self.state

    def tearDown(self):
        self.tmp.cleanup()

    def test_post_changes_directory_recursively_and_persists_it(self):
        status, payload = self.api.dispatch(
            "POST", "/api/notebooks/directory",
            body_data={"path": str(self.next_dir)},
        )

        self.assertEqual(status, 200)
        self.assertEqual(payload["directory"], str(self.next_dir.resolve()))
        self.assertEqual(payload["count"], 1)
        self.assertEqual(payload["notebooks"][0]["relative_path"], "group/new.ipynb")
        self.assertEqual(self.manager.notebooks_dir, self.next_dir.resolve())
        saved = json.loads((self.state.base_dir / "notebooks_dir.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["path"], str(self.next_dir.resolve()))
        self.assertEqual(_load_saved_notebooks_dir(self.state), self.next_dir.resolve())

    def test_invalid_directory_does_not_change_active_directory(self):
        status, payload = self.api.dispatch(
            "POST", "/api/notebooks/directory",
            body_data={"path": str(self.root / "missing")},
        )

        self.assertEqual(status, 400)
        self.assertIn("error", payload)
        self.assertEqual(self.manager.notebooks_dir, self.current.resolve())
        self.assertFalse((self.state.base_dir / "notebooks_dir.json").exists())


if __name__ == "__main__":
    unittest.main()
