from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
APP_JS = ROOT / "src" / "kaggle_fleet" / "server" / "static" / "app.js"


def test_jobs_render_open_kaggle_link_safely():
    source = APP_JS.read_text(encoding="utf-8")
    assert 'href="${esc(kaggleKernelUrl(j.kernel_id))}"' in source
    assert 'target="_blank" rel="noopener noreferrer"' in source
    assert 'Kaggle ↗' in source
    assert 'Kaggle notebook URL is unavailable because kernel_id is invalid' in source


def test_kaggle_kernel_url_accepts_only_owner_slug_pairs():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required to exercise the frontend URL helper.")

    source = APP_JS.read_text(encoding="utf-8")
    start = source.index("function kaggleKernelUrl(kernelId) {")
    end = source.index("\n}\n", start) + 2
    helper = source[start:end]
    script = f"""
const vm = require('node:vm');
const context = {{}};
vm.runInNewContext({json.dumps(helper + '; this.kaggleKernelUrl = kaggleKernelUrl;')}, context);
const cases = [
  ['alice/my-notebook', 'https://www.kaggle.com/code/alice/my-notebook'],
  ['owner_1/slug-2', 'https://www.kaggle.com/code/owner_1/slug-2'],
  ['owner/e10_cifar10_v2', 'https://www.kaggle.com/code/owner/e10_cifar10_v2'],
  ['alice', null],
  ['alice/a/b', null],
  ['https://evil.example/a/b', null],
  ['alice/../other', null],
  ['', null],
];
for (const [input, expected] of cases) {{
  const actual = context.kaggleKernelUrl(input);
  if (actual !== expected) throw new Error(`${{input}}: expected ${{expected}}, got ${{actual}}`);
}}
"""
    result = subprocess.run([node, "-e", script], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_long_run_guard_is_not_rendered_as_a_kaggle_chunk_or_action():
    source = APP_JS.read_text(encoding="utf-8")
    assert 'it.long_run_guard ? "Long-Run limit guard"' in source
    assert 'final manifest check · no Kaggle run' in source
    assert 'pending && !it.long_run_guard' in source


def test_push_acknowledged_unknown_uses_status_verification_not_submission_reconcile():
    source = APP_JS.read_text(encoding="utf-8")
    assert 'resolution: job.remote_version_source === "push_ack"' in source
    assert '? "acknowledged_status" : "submitted"' in source
    assert 'pushAcknowledged ? "Verify status"' in source
    assert 'versionInput.readOnly = knownVersion' in source
    assert 'const stopActionBlocked = unresolved || operatorPinned || externalRun || cancellationUnconfirmed;' in source
    assert '&& !stopActionBlocked' in source
    assert 'The earlier cancellation remains unconfirmed' in source
