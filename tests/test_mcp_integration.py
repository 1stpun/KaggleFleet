"""Account isolation and dependency assembly for read-only MCP integration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kaggle_fleet.account_manager import AccountManager
from kaggle_fleet.kaggle_runner import KaggleRunner
from kaggle_fleet.mcp_integration import (
    build_account_routed_backends, build_mcp_readonly_integration,
)
from kaggle_fleet.notebook_manager import NotebookManager
from kaggle_fleet.storage import StorageEngine


class TestMCPReadOnlyIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.storage = StorageEngine(base_dir=root / "hub")
        self.accounts = AccountManager(storage=self.storage)
        self.account = self.accounts.add_account(
            "Alice", "alice", credentials={"key": "not-inspected"}, make_active=True
        )
        self.runner = KaggleRunner(
            account_manager=self.accounts,
            notebook_manager=NotebookManager(
                notebooks_dir=root / "notebooks", staging_dir=root / "staging"
            ),
            storage=self.storage,
            outputs_dir=root / "outputs",
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_builder_creates_one_shared_account_scoped_readonly_stack(self):
        secret = "KGAT-test-only-secret"
        integration = build_mcp_readonly_integration(
            self.runner,
            account_id=self.account.id,
            bearer_token=secret,
        )
        self.assertEqual(integration.account_id, self.account.id)
        self.assertIs(integration.output_adapter.client, integration.client)
        self.assertIs(integration.status_provider.client, integration.client)
        self.assertEqual(integration.output_adapter.account_id, self.account.id)
        self.assertEqual(integration.status_provider.account_id, self.account.id)
        self.assertNotIn(secret, repr(integration))
        self.assertNotIn(secret, str(integration))
        self.assertEqual(
            integration.transport.endpoint,
            "https://www.kaggle.com/mcp",
        )

    def test_account_router_explicitly_maps_mcp_and_cli_accounts(self):
        integration = build_mcp_readonly_integration(
            self.runner,
            account_id=self.account.id,
            bearer_token="KGAT-test-only-secret",
        )
        cli_account = self.accounts.add_account(
            "Bob", "bob", credentials={"key": "not-inspected"}, make_active=False
        )
        routed = build_account_routed_backends(
            self.runner,
            mcp_integrations={self.account.id: integration},
            cli_account_ids=[cli_account.id],
        )

        self.assertIs(
            routed.output_adapter.adapters_by_account[self.account.id],
            integration.output_adapter,
        )
        self.assertIs(
            routed.status_provider.providers_by_account[self.account.id],
            integration.status_provider,
        )
        self.assertEqual(
            set(routed.output_adapter.adapters_by_account),
            {self.account.id, cli_account.id},
        )
        self.assertEqual(
            set(routed.status_provider.providers_by_account),
            {self.account.id, cli_account.id},
        )

    def test_builder_requires_explicit_account_identity(self):
        with self.assertRaisesRegex(ValueError, "account_id"):
            build_mcp_readonly_integration(
                self.runner, account_id="", bearer_token="KGAT-test-only-secret"
            )


if __name__ == "__main__":
    unittest.main()
