from __future__ import annotations

import subprocess
import sys
import traceback
from urllib.parse import quote_plus

import pytest
import serpapi


def test_base_imports_without_pydantic_ai() -> None:
    script = """
import sys

sys.modules['pydantic_ai'] = None
import serpapi_search_tools
from serpapi_search_tools import *

assert callable(web_search)
try:
    from serpapi_search_tools import SerpApiSearch
except ImportError as exc:
    assert "pip install 'serpapi-search-tools[pydantic-ai]'" in str(exc)
else:
    raise AssertionError('requesting the capability should require Pydantic AI')
"""
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize(
    ("options", "engine", "filters", "limit"),
    [
        ({}, "google_light", {"gl": "us", "hl": "en"}, 5),
        (
            {"engine": "search_index", "max_results": 2},
            "search_index",
            {"gl": "gb", "live": "false"},
            2,
        ),
    ],
)
def test_capability_registers_web_search_and_applies_engine_defaults(
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, object],
    engine: str,
    filters: dict[str, str],
    limit: int,
) -> None:
    pytest.importorskip("pydantic_ai")
    from pydantic_ai import Agent
    from pydantic_ai.capabilities import AbstractCapability
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.toolsets import FunctionToolset

    from serpapi_search_tools import SerpApiSearch

    requests: list[dict[str, object]] = []
    credentials: list[str] = []
    monkeypatch.setenv("SERPAPI_API_KEY", "offline-env-key")

    class Client:
        def __init__(self, *, api_key: str) -> None:
            credentials.append(api_key)

        def search(self, params: dict[str, object]) -> str:
            requests.append(params)
            rows = "".join(f"| Result {index} |\n" for index in range(1, 7))
            return f"## Organic Results\n\n| Title |\n| --- |\n{rows}"

    monkeypatch.setattr(serpapi, "Client", Client)

    def model(messages, info):
        if isinstance(messages[-1].parts[-1], ToolReturnPart):
            return ModelResponse(parts=[TextPart("Finished searching.")])
        assert [tool.name for tool in info.function_tools] == ["web_search"]
        return ModelResponse(parts=[ToolCallPart("web_search", {"query": "coffee"})])

    capability = SerpApiSearch(default_params=filters, **options)
    assert isinstance(capability, AbstractCapability)
    assert isinstance(capability.get_toolset(), FunctionToolset)

    result = Agent(FunctionModel(model), capabilities=[capability]).run_sync("Look up coffee.")
    (returned,) = (
        part.content
        for message in result.new_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    )

    assert credentials == ["offline-env-key"]
    assert requests == [{**filters, "engine": engine, "q": "coffee", "output": "md"}]
    assert isinstance(returned, str)
    assert [line for line in returned.splitlines() if "Result " in line] == [
        f"| Result {index} |" for index in range(1, limit + 1)
    ]


def test_capability_redacts_api_key_in_repr_and_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("pydantic_ai")
    from pydantic_ai.exceptions import ModelRetry

    from serpapi_search_tools.pydantic_ai import SerpApiSearch

    secret = "offline explicit+key"
    encoded_secret = quote_plus(secret)
    monkeypatch.setenv("SERPAPI_API_KEY", "offline-env-key")

    class Client:
        def __init__(self, *, api_key: str) -> None:
            assert api_key == secret
            self.api_key = api_key

        def search(self, params: dict[str, object]) -> str:
            raise RuntimeError(f"Authentication failed for {quote_plus(self.api_key)}")

    monkeypatch.setattr(serpapi, "Client", Client)
    capability = SerpApiSearch(api_key=secret)
    toolset = capability.get_toolset()

    assert secret not in repr(capability)
    assert secret not in repr(toolset)
    with pytest.raises(ModelRetry, match=r"Authentication failed for \[REDACTED\]") as caught:
        toolset.tools["web_search"].function(query="coffee")

    rendered = "".join(traceback.format_exception(caught.value))
    assert secret not in rendered
    assert encoded_secret not in rendered
