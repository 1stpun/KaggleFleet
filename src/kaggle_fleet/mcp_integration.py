"""Opt-in assembly of an account-scoped, read-only Kaggle MCP stack.

The returned objects can be injected into ``ApiDispatcher``. Credentials are
kept only by the in-memory transport and are never read from KaggleFleet's
account store or persisted by this module.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .kaggle_mcp import KaggleMCPReadOnlyAdapter
from .kaggle_runner import KaggleRunner
from .mcp_output import MCPOutputAdapter, MCPRedirectDownloader
from .monitor import AccountRoutedStatusProvider, MCPStatusProvider, RunnerStatusProvider
from .output_manager import AccountRoutedOutputAdapter, CliOutputAdapter, OutputAdapter
from .mcp_transport import MCPHTTPTransport


@dataclass(frozen=True)
class MCPReadOnlyIntegration:
    """One credential-scoped MCP connection and its API-ready adapters."""

    account_id: str
    transport: MCPHTTPTransport
    client: KaggleMCPReadOnlyAdapter
    output_adapter: MCPOutputAdapter
    status_provider: MCPStatusProvider


def build_mcp_readonly_integration(
    runner: KaggleRunner,
    *,
    account_id: str,
    bearer_token: str,
    endpoint: str = MCPHTTPTransport.DEFAULT_ENDPOINT,
    protocol_version: str = MCPHTTPTransport.DEFAULT_PROTOCOL_VERSION,
    timeout: float = 30.0,
    max_response_bytes: int = 8 * 1024 * 1024,
    page_size: int = 200,
    max_pages: int = 100,
    allowed_output_hosts: tuple[str, ...] = MCPRedirectDownloader.DEFAULT_ALLOWED_HOSTS,
    output_timeout: float = 60.0,
    max_output_bytes: int = 256 * 1024 * 1024,
    max_redirects: int = 3,
) -> MCPReadOnlyIntegration:
    """Build one read-only stack for exactly one KaggleFleet account.

    A separate integration must be built for every account/token pair. The
    account id is checked at both monitor and output boundaries, preventing a
    connection for one account from being used with another account's jobs.
    The token is supplied by the caller and remains in memory only.
    """
    selected_account_id = str(account_id or "").strip()
    if not selected_account_id:
        raise ValueError("A KaggleFleet account_id is required for MCP integration.")

    transport = MCPHTTPTransport(
        bearer_token,
        endpoint=endpoint,
        protocol_version=protocol_version,
        timeout=timeout,
        max_response_bytes=max_response_bytes,
    )
    client = KaggleMCPReadOnlyAdapter(
        transport,
        page_size=page_size,
        max_pages=max_pages,
    )
    downloader = MCPRedirectDownloader(
        allowed_hosts=allowed_output_hosts,
        timeout=output_timeout,
        max_bytes=max_output_bytes,
        max_redirects=max_redirects,
    )
    output_adapter = MCPOutputAdapter(
        client,
        account_id=selected_account_id,
        downloader=downloader,
    )
    status_provider = MCPStatusProvider(
        runner,
        client,
        account_id=selected_account_id,
    )
    return MCPReadOnlyIntegration(
        account_id=selected_account_id,
        transport=transport,
        client=client,
        output_adapter=output_adapter,
        status_provider=status_provider,
    )


@dataclass(frozen=True)
class AccountRoutedBackends:
    """Adapters routed by the account id stored on each run record."""

    output_adapter: AccountRoutedOutputAdapter
    status_provider: AccountRoutedStatusProvider


def build_account_routed_backends(
    runner: KaggleRunner,
    *,
    mcp_integrations: Mapping[str, MCPReadOnlyIntegration],
    cli_account_ids: Iterable[str] = (),
) -> AccountRoutedBackends:
    """Combine account-scoped MCP stacks and explicitly selected CLI accounts.

    Every account that may be monitored or have outputs fetched must appear in
    exactly one input mapping. Missing accounts fail closed; no implicit CLI
    fallback takes place.
    """
    output_backends: dict[str, OutputAdapter] = {}
    status_backends: dict[str, MCPStatusProvider | RunnerStatusProvider] = {}

    for account_id, integration in mcp_integrations.items():
        key = str(account_id).strip()
        if not key or integration.account_id != key:
            raise ValueError("MCP integration mapping key must match its bound account_id.")
        if key in output_backends:
            raise ValueError("An account cannot have more than one output backend.")
        output_backends[key] = integration.output_adapter
        status_backends[key] = integration.status_provider

    for account_id in cli_account_ids:
        key = str(account_id).strip()
        if not key:
            raise ValueError("CLI account ids must be non-empty.")
        if key in output_backends:
            raise ValueError("An account cannot be mapped to both MCP and CLI backends.")
        output_backends[key] = CliOutputAdapter(runner)
        status_backends[key] = RunnerStatusProvider(runner)

    external_output_backends = {
        account_id: CliOutputAdapter(runner) for account_id in output_backends
    }
    return AccountRoutedBackends(
        output_adapter=AccountRoutedOutputAdapter(
            output_backends,
            external_adapters_by_account=external_output_backends,
        ),
        status_provider=AccountRoutedStatusProvider(runner, status_backends),
    )
