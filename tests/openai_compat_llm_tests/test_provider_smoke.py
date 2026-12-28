from __future__ import annotations

import asyncio
import json
import os
from importlib import import_module

import httpx
import pytest
from model_retry import run_until_tool_called
from optional_dependencies import import_optional
from provider_helpers import (
    PROVIDER_IMPORTS,
    SUPPORTED_AGENT_PROVIDERS,
    run_agent_provider,
)

import serpapi_search_tools as tools

pytestmark = pytest.mark.openai_compat_llm


@pytest.mark.parametrize("provider", (*SUPPORTED_AGENT_PROVIDERS, "claude-agent-sdk"))
@pytest.mark.parametrize(
    ("name", "arguments", "native"),
    [
        (
            "web_search",
            {"query": "coffee", "engine": "google_light"},
            {"engine": "google_light", "q": "coffee"},
        ),
        (
            "scholar_search",
            {"query": "coffee", "year_from": 2020, "year_to": 2024},
            {"engine": "google_scholar", "q": "coffee", "as_ylo": 2020, "as_yhi": 2024},
        ),
        ("forums_search", {"query": "coffee"}, {"engine": "google_forums", "q": "coffee"}),
        (
            "jobs_search",
            {"query": "barista", "location": "Austin"},
            {"engine": "google_jobs", "q": "barista", "location": "Austin"},
        ),
        ("ai_search", {"query": "coffee"}, {"engine": "google_ai_mode", "q": "coffee"}),
        (
            "youtube_transcript",
            {"video_id": "aircAruvnKk", "language_code": "en"},
            {"engine": "youtube_video_transcript", "v": "aircAruvnKk", "language_code": "en"},
        ),
        (
            "product_details",
            {"product_id": "123456"},
            {"engine": "google_product", "product_id": "123456", "offer_view": 1},
        ),
        (
            "place_details",
            {"place_id": "ChIJTest"},
            {"engine": "google_maps", "place_id": "ChIJTest"},
        ),
        (
            "place_reviews",
            {"place_id": "ChIJTest"},
            {"engine": "google_maps_reviews", "place_id": "ChIJTest"},
        ),
    ],
)
def test_openai_compatible_llm_invokes_tool_for_every_supported_provider(
    provider: str,
    name: str,
    arguments: dict[str, object],
    native: dict[str, object],
    openai_compat_llm_settings,
    fake_serpapi_client,
) -> None:
    required_provider = os.getenv("SERPAPI_SEARCH_TOOL_REQUIRED_PROVIDER")
    if required_provider is not None and provider != required_provider:
        pytest.skip(f"isolated environment requires {required_provider}")
    if provider == "google-adk":
        import_optional("google.adk")
        # Do not let the deterministic ADK integration fallback stand in for a real LLM.
        import_module("litellm")
    if required_provider == provider and provider != "claude-agent-sdk":
        import_module(PROVIDER_IMPORTS[provider])

    prompt = (
        f"Use the {name} function now with these arguments: {json.dumps(arguments)}. "
        "Call the function exactly once, then summarize the tool result in one sentence."
    )
    if provider == "smolagents" and "query" in arguments:
        prompt += (
            " Pass the literal values directly; do not nest objects or copy the tool schema."
            " The query is a plain string, not an object."
        )
    if provider == "crewai" and name == "product_details":
        # CrewAI's strict schema requires both keys, with the unused identifier set to null.
        prompt += " There is no page token. Leave page_token null."

    def run():
        if provider == "claude-agent-sdk":
            import_optional("claude_agent_sdk")
            tool = getattr(tools, name)(provider=provider, client=fake_serpapi_client)
            return _invoke_claude_handler(openai_compat_llm_settings, tool, prompt)
        return run_agent_provider(
            provider,
            base_url=openai_compat_llm_settings.base_url,
            api_key=openai_compat_llm_settings.api_key,
            model=openai_compat_llm_settings.model,
            prompt=prompt,
            tool_names=[name],
            client=fake_serpapi_client,
        )

    run_until_tool_called(run, fake_serpapi_client)
    expected = {**native, "output": "md"}
    assert fake_serpapi_client.calls
    assert all(call == expected for call in fake_serpapi_client.calls)


def _invoke_claude_handler(settings, tool, prompt):
    """Use the SDK's MCP schema and handler; Claude's agent loop cannot target chat completions."""
    response = httpx.post(
        f"{settings.base_url}/chat/completions",
        headers={"Authorization": f"Bearer {settings.api_key}"},
        json={
            "model": settings.model,
            "messages": [{"role": "user", "content": prompt}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    },
                }
            ],
            "temperature": 0,
        },
        timeout=90,
    )
    response.raise_for_status()
    message = response.json()["choices"][0]["message"]
    for call in message.get("tool_calls") or []:
        assert call["function"]["name"] == tool.name
        asyncio.run(tool.handler(json.loads(call["function"]["arguments"])))
    return message
