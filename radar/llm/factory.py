"""Select an LLM provider from settings."""

from __future__ import annotations

import structlog

from radar.llm.base import LLMClient, NullClient

log = structlog.get_logger()


def _federation(settings):
    """Keyless sign-in from GitHub Actions, or None when it isn't configured."""
    if not (settings.anthropic_federation_rule_id and settings.anthropic_organization_id):
        return None
    from anthropic.lib.credentials import WorkloadIdentityCredentials

    from radar.llm.github_oidc import identity_token

    return WorkloadIdentityCredentials(
        identity_token_provider=identity_token,
        federation_rule_id=settings.anthropic_federation_rule_id,
        organization_id=settings.anthropic_organization_id,
        service_account_id=settings.anthropic_service_account_id or None,
        workspace_id=settings.anthropic_workspace_id or None,
    )


def get_client(settings) -> LLMClient:
    """Build the configured provider. Returns NullClient if nothing is usable, so
    the pipeline fails open (keyword ranking, feed summaries) instead of crashing.
    """
    provider = settings.llm_provider.lower()

    if not provider:
        return NullClient()

    if provider == "anthropic":
        from radar.llm.anthropic import AnthropicClient

        client: LLMClient = AnthropicClient(
            settings.anthropic_api_key, credentials=_federation(settings)
        )
    elif provider == "openai":
        from radar.llm.openai import OpenAIClient

        client = OpenAIClient(settings.openai_api_key, settings.openai_base_url)
    else:
        log.warning("llm.unknown_provider", provider=provider)
        return NullClient()

    if not client.available:
        log.warning("llm.not_configured", provider=provider)
        return NullClient()
    return client
