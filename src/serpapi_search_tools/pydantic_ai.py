"""Native SerpApi web search capability for Pydantic AI."""

from __future__ import annotations

from typing import Any

from serpapi_search_tools._adapters import _dependency_error
from serpapi_search_tools._query_tools import web_search

try:
    from pydantic_ai.capabilities import AbstractCapability
    from pydantic_ai.toolsets import FunctionToolset
except ImportError as exc:
    raise _dependency_error("pydantic-ai", "pydantic-ai", exc) from exc

__all__ = ["SerpApiSearch"]


class SerpApiSearch(AbstractCapability[Any]):
    """Add a SerpApi web search tool to a Pydantic AI agent.

    The tool uses the configured engine and keeps up to `max_results` items
    per result list. Pass engine-specific filters in `default_params`. If
    `api_key` is omitted, authentication uses `SERPAPI_API_KEY` at search time.
    """

    def __init__(
        self,
        api_key: str | None = None,
        engine: str = "google_light",
        max_results: int = 5,
        default_params: dict[str, Any] | None = None,
    ) -> None:
        tool = web_search(
            provider="pydantic-ai",
            allowed_engines=(engine,),
            api_key=api_key,
            result_limit=max_results,
            default_params=default_params,
        )
        self._toolset: FunctionToolset[Any] = FunctionToolset([tool])

    def get_toolset(self) -> FunctionToolset[Any]:
        """Return the toolset containing the configured web search tool."""
        return self._toolset
