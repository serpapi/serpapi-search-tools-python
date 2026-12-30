from __future__ import annotations

from importlib import metadata

import pytest
from optional_dependencies import import_optional

pytestmark = pytest.mark.integration


@pytest.fixture
def capability_client(monkeypatch, serpapi_client):
    async def search(self, params):
        return serpapi_client.search(params)

    monkeypatch.setenv("SERPAPI_API_KEY", "test-key")
    monkeypatch.setattr("serpapi.Client", lambda **kwargs: serpapi_client)
    monkeypatch.setattr("serpapi.AsyncClient.search", search)
    return serpapi_client


@pytest.mark.parametrize(
    ("selection", "called", "engine"),
    [
        (None, "web_search", "google_light"),
        (["news_search", "maps_search"], "news_search", "google_news"),
    ],
)
def test_agent_calls_only_selected_capability_tools(selection, called, engine, capability_client):
    pydantic_ai = import_optional("pydantic_ai")
    from pydantic_ai.models.test import TestModel

    from serpapi_search_tools.pydantic_ai import SerpApiSearch

    capability = SerpApiSearch() if selection is None else SerpApiSearch(tools=selection)
    model = TestModel(call_tools=[called])
    agent = pydantic_ai.Agent(model, capabilities=[capability])
    agent.run_sync("Use the search tool.")

    assert {t.name for t in model.last_model_request_parameters.function_tools} == set(
        selection or ["web_search"]
    )
    assert [call["engine"] for call in capability_client.calls] == [engine]


def test_capability_uses_pydantic_ai_when_provider_detection_is_ambiguous(monkeypatch):
    pydantic_ai = import_optional("pydantic_ai")
    from serpapi_search_tools import web_search
    from serpapi_search_tools.pydantic_ai import SerpApiSearch

    real_version = metadata.version

    def version(distribution):
        if distribution in {"pydantic-ai", "haystack-ai"}:
            return "1.0"
        return real_version(distribution)

    monkeypatch.setattr(metadata, "version", version)
    with pytest.raises(RuntimeError, match="Multiple supported agent SDKs"):
        web_search()

    assert isinstance(SerpApiSearch().get_toolset().tools["web_search"], pydantic_ai.Tool)


def test_agent_reuses_registered_search_groups_when_resolving_run_capabilities(capability_client):
    pydantic_ai = import_optional("pydantic_ai")
    from pydantic_ai.capabilities import AbstractCapability
    from pydantic_ai.models.test import TestModel

    from serpapi_search_tools.pydantic_ai import SerpApiSearch

    run_leaves = []

    class ObserveRunToolsets(AbstractCapability):
        def get_wrapper_toolset(self, toolset):
            toolset.apply(run_leaves.append)
            return None

    agent = pydantic_ai.Agent(
        TestModel(call_tools=["web_search", "news_search"]),
        capabilities=[SerpApiSearch(), SerpApiSearch(id="news", tools=("news_search",))],
    )
    initial_leaves = []
    for toolset in agent.toolsets:
        toolset.apply(initial_leaves.append)

    agent.run_sync("Use both search tools.", capabilities=[ObserveRunToolsets()])

    registered = {leaf.id: leaf for leaf in initial_leaves}
    resolved = {leaf.id: leaf for leaf in run_leaves}
    for group_id in ("serpapi_search", "news"):
        assert resolved[group_id] is registered[group_id]
    assert sorted(call["engine"] for call in capability_client.calls) == [
        "google_light",
        "google_news",
    ]


@pytest.mark.parametrize(
    ("tools", "reason"),
    [([], "at least one"), (["invalid_tool"], "invalid_tool"), (["news_search"] * 2, "duplicate")],
)
def test_invalid_capability_selection_fails_at_construction(tools, reason):
    import_optional("pydantic_ai")
    from serpapi_search_tools.pydantic_ai import SerpApiSearch

    with pytest.raises(ValueError, match=reason):
        SerpApiSearch(tools=tools)
