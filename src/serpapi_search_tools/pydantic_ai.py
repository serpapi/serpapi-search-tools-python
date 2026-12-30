"""Reusable SerpApi capability for Pydantic AI agents."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import serpapi_search_tools as search
from serpapi_search_tools._adapters import _dependency_error

try:
    from pydantic_ai.capabilities import AbstractCapability
    from pydantic_ai.toolsets import FunctionToolset
except ModuleNotFoundError as exc:
    if exc.name != "pydantic_ai":
        raise
    raise _dependency_error("pydantic-ai", "pydantic-ai", exc) from exc

_FACTORIES = {name: getattr(search, name) for name in search._SUPPORTED_ENGINES_BY_TOOL}


@dataclass(kw_only=True)
class SerpApiSearch(AbstractCapability[Any]):
    """Register selected SerpApi tools on an agent; defaults to web search only."""

    tools: Sequence[str] = ("web_search",)
    id: str | None = "serpapi_search"

    def __post_init__(self) -> None:
        if isinstance(self.tools, str) or not self.tools:
            raise ValueError("tools must be a sequence containing at least one tool name.")
        self.tools = tuple(self.tools)
        for name in self.tools:
            if name not in _FACTORIES:
                raise ValueError(
                    f"Unknown SerpApi tool {name!r}. Choose from: {', '.join(_FACTORIES)}."
                )
        if len(set(self.tools)) != len(self.tools):
            raise ValueError("tools must not contain duplicate names.")

    def get_toolset(self) -> FunctionToolset[Any]:
        """Return the same toolset that durable workflows registered for this capability."""
        return self._toolset

    @cached_property
    def _toolset(self) -> FunctionToolset[Any]:
        return FunctionToolset(
            [_FACTORIES[name](provider="pydantic-ai") for name in self.tools],
            id=self.id,
        )
