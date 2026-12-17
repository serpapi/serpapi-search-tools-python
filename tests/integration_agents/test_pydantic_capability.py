from __future__ import annotations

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


@pytest.mark.parametrize(
    ("tools", "reason"),
    [([], "at least one"), (["invalid_tool"], "invalid_tool"), (["news_search"] * 2, "duplicate")],
)
def test_invalid_capability_selection_fails_at_construction(tools, reason):
    import_optional("pydantic_ai")
    from serpapi_search_tools.pydantic_ai import SerpApiSearch

    with pytest.raises(ValueError, match=reason):
        SerpApiSearch(tools=tools)
