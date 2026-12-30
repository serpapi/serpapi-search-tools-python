"""Smoke-test the built wheel with only its declared runtime dependencies."""

from __future__ import annotations

import asyncio
import json
import sys
from importlib import import_module, metadata
from typing import Any

import serpapi
import serpapi.models

from serpapi_search_tools import SearchResultFormat, flights_search, web_fetch, web_search

AGENT_SDK_DISTRIBUTIONS = (
    "agno",
    "autogen-core",
    "claude-agent-sdk",
    "crewai",
    "google-adk",
    "haystack-ai",
    "langchain-core",
    "langgraph",
    "llama-index-core",
    "agent-framework-core",
    "openai-agents",
    "pydantic-ai",
    "semantic-kernel",
    "smolagents",
)


class _Response:
    def __init__(self, result: dict[str, Any] | str) -> None:
        self._result = result
        self.text = result if isinstance(result, str) else ""
        self.headers = {
            "Content-Type": ("text/markdown" if isinstance(result, str) else "application/json")
        }

    def json(self) -> dict[str, Any]:
        if isinstance(self._result, str):
            raise ValueError("response is Markdown")
        return self._result


def _fake_request(
    client: object,
    method: str,
    path: str,
    *,
    params: dict[str, Any],
    **kwargs: Any,
) -> _Response:
    assert client.__class__ in (serpapi.Client, serpapi.AsyncClient)
    assert method == "GET"
    assert path == "/search"
    assert params in (
        {"engine": "google_light", "q": "coffee", "output": "md"},
        {"engine": "google_light", "q": "coffee"},
        {
            "engine": "extract",
            "url": "https://example.com",
            "mode": "scrape",
            "output": "md",
        },
        {
            "engine": "google_flights",
            "departure_id": "LAX",
            "arrival_id": "AUS",
            "outbound_date": "2026-08-01",
            "type": 2,
            "travel_class": 1,
            "adults": 1,
            "children": 0,
            "infants_in_seat": 0,
            "infants_on_lap": 0,
        },
    )
    assert kwargs == {}
    if params["engine"] == "extract":
        return _Response("# Page\n\nPage content.\n")
    if params.get("output") == "md":
        return _Response(
            "---\nsearch_metadata:\n  status: Success\n---\n\n"
            "## Organic Results\n\n"
            "| Position | Title | Link |\n"
            "| --- | --- | --- |\n"
            "| 1 | Coffee | https://example.com/coffee |\n\n"
            "## Related Searches\n\n"
            "| Query |\n"
            "| --- |\n"
            "| tea |\n"
        )
    if params["engine"] == "google_flights":
        return _Response(
            {
                "search_metadata": {"status": "Success"},
                "best_flights": [{"price": 200}],
                "price_insights": {"lowest_price": 180},
            }
        )
    return _Response(
        {
            "search_metadata": {"status": "Success"},
            "organic_results": [{"title": "Coffee"}],
            "related_searches": [{"query": "tea"}],
        }
    )


def main() -> None:
    for distribution_name in AGENT_SDK_DISTRIBUTIONS:
        try:
            metadata.version(distribution_name)
        except metadata.PackageNotFoundError:
            continue
        raise AssertionError(
            f"clean-install smoke unexpectedly contains agent SDK {distribution_name!r}"
        )

    try:
        import_module("serpapi_search_tools.pydantic_ai")
    except ImportError as exc:
        assert "serpapi-search-tools[pydantic-ai]" in str(exc), str(exc)
    else:
        raise AssertionError("the Pydantic AI capability imported without its SDK")

    assert hasattr(serpapi, "Client"), "declared serpapi dependency must expose Client"

    serpapi.Client.request = _fake_request
    serpapi.models.prettify_json = lambda value: f"\x1b[31m{value}\x1b[0m"

    tool = web_search(
        allowed_engines=["google_light"],
        api_key="not-a-real-key",
    )
    assert callable(tool), "provider='auto' must fall back to a plain callable"

    extract = web_fetch(api_key="not-a-real-key")
    assert callable(extract)
    assert extract(url="https://example.com") == "# Page\n\nPage content.\n"

    markdown = tool(query="coffee")

    async_calls = []

    async def fake_async_request(client, *args, **kwargs):
        async_calls.append(client)
        return _fake_request(client, *args, **kwargs)

    serpapi.AsyncClient.request = fake_async_request
    search_async = web_search(provider="async-function", api_key="not-a-real-key")
    extract_async = web_fetch(provider="async-function", api_key="not-a-real-key")
    assert asyncio.run(search_async(query="coffee")) == markdown
    assert asyncio.run(extract_async("https://example.com")) == "# Page\n\nPage content.\n"
    assert len(async_calls) == (2 if sys.version_info >= (3, 11) else 0)
    assert all(client.session.is_closed for client in async_calls)

    assert markdown.startswith("## Organic Results")
    assert "| 1 | Coffee | https://example.com/coffee |" in markdown
    assert "## Related Searches" in markdown
    assert "search_metadata" not in markdown

    json_tool = web_search(
        allowed_engines=["google_light"],
        api_key="not-a-real-key",
        response_format=SearchResultFormat.JSON,
    )
    encoded = json_tool(query="coffee")
    decoded = json.loads(encoded)

    assert type(decoded) is dict
    assert decoded == {
        "organic_results": [{"title": "Coffee"}],
        "related_searches": [{"query": "tea"}],
    }
    assert not encoded.startswith('"')
    assert "\\u001b[" not in encoded
    assert "\x1b[" not in encoded
    assert "\n" not in encoded

    flight = flights_search(
        provider="function",
        api_key="not-a-real-key",
        response_format=SearchResultFormat.JSON,
    )
    flight_encoded = flight(
        departure_id="LAX",
        arrival_id="AUS",
        outbound_date="2026-08-01",
    )
    assert json.loads(flight_encoded) == {"best_flights": [{"price": 200}]}


if __name__ == "__main__":
    main()
