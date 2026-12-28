from __future__ import annotations

from importlib import metadata

import pytest
from optional_dependencies import import_optional

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    ("selection", "called", "engine"),
    [
        (None, "web_search", "google_light"),
        (["news_search", "maps_search"], "news_search", "google_news"),
    ],
)
def test_agent_calls_only_selected_capability_tools(
    selection, called, engine, monkeypatch, serpapi_client
):
    pydantic_ai = import_optional("pydantic_ai")
    from pydantic_ai.models.test import TestModel

    from serpapi_search_tools.pydantic_ai import SerpApiSearch

    monkeypatch.setenv("SERPAPI_API_KEY", "test-key")
    monkeypatch.setattr("serpapi.Client", lambda **kwargs: serpapi_client)
    capability = SerpApiSearch() if selection is None else SerpApiSearch(tools=selection)
    model = TestModel(call_tools=[called])
    agent = pydantic_ai.Agent(model, capabilities=[capability])
    agent.run_sync("Use the search tool.")

    assert {t.name for t in model.last_model_request_parameters.function_tools} == set(
        selection or ["web_search"]
    )
    assert [call["engine"] for call in serpapi_client.calls] == [engine]


def test_web_search_capability_exposes_search_index(monkeypatch, serpapi_client):
    pydantic_ai = import_optional("pydantic_ai")
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
    from pydantic_ai.models.function import FunctionModel

    from serpapi_search_tools.pydantic_ai import SerpApiSearch

    monkeypatch.setenv("SERPAPI_API_KEY", "test-key")
    monkeypatch.setattr("serpapi.Client", lambda **kwargs: serpapi_client)

    def model(messages, info):
        if isinstance(messages[-1].parts[-1], ToolReturnPart):
            return ModelResponse(parts=[TextPart("Finished searching.")])
        (tool,) = info.function_tools
        assert tool.name == "web_search"
        schema = tool.parameters_json_schema
        engine = schema["properties"]["engine"]
        if "$ref" in engine:
            engine = schema["$defs"][engine["$ref"].rsplit("/", 1)[-1]]
        assert "search_index" in engine["enum"]
        return ModelResponse(
            parts=[ToolCallPart("web_search", {"query": "coffee", "engine": "search_index"})]
        )

    agent = pydantic_ai.Agent(FunctionModel(model), capabilities=[SerpApiSearch()])
    agent.run_sync("Use the search tool.")

    assert serpapi_client.calls == [{"engine": "search_index", "q": "coffee", "output": "md"}]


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


def test_agent_reuses_registered_search_groups_when_resolving_run_capabilities(
    monkeypatch, serpapi_client
):
    pydantic_ai = import_optional("pydantic_ai")
    from pydantic_ai.capabilities import AbstractCapability
    from pydantic_ai.models.test import TestModel

    from serpapi_search_tools.pydantic_ai import SerpApiSearch

    run_leaves = []

    class ObserveRunToolsets(AbstractCapability):
        def get_wrapper_toolset(self, toolset):
            toolset.apply(run_leaves.append)
            return None

    monkeypatch.setenv("SERPAPI_API_KEY", "test-key")
    monkeypatch.setattr("serpapi.Client", lambda **kwargs: serpapi_client)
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
    assert sorted(call["engine"] for call in serpapi_client.calls) == [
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
