from __future__ import annotations

import asyncio

import pytest
from optional_dependencies import import_optional

from serpapi_search_tools import flights_search, hotels_search, web_search

pytestmark = pytest.mark.integration


def test_claude_agent_sdk_handler_invokes_structured_hotel_tool(serpapi_client) -> None:
    import_optional("claude_agent_sdk")
    tool = hotels_search(provider="claude-agent-sdk", client=serpapi_client)

    result = asyncio.run(
        tool.handler(
            {
                "query": "Kyoto hotels",
                "check_in_date": "2026-08-01",
                "check_out_date": "2026-08-04",
            }
        )
    )

    assert serpapi_client.calls[0]["engine"] == "google_hotels"
    assert serpapi_client.calls[0]["check_in_date"] == "2026-08-01"
    output = result["content"][0]["text"]
    assert output.startswith("## Properties")
    assert "Fake result" in output
    assert "search_metadata" not in output


def test_semantic_kernel_function_invokes_structured_flight_tool(serpapi_client) -> None:
    import_optional("semantic_kernel.functions")
    tool = flights_search(provider="semantic-kernel", client=serpapi_client)

    from semantic_kernel import Kernel

    kernel = Kernel()
    function = kernel.add_function(plugin_name="travel", function=tool)
    result = str(
        asyncio.run(
            kernel.invoke(
                function, departure_id="LAX", arrival_id="AUS", outbound_date="2026-08-01"
            )
        )
    )

    assert serpapi_client.calls[0]["engine"] == "google_flights"
    assert "q" not in serpapi_client.calls[0]
    assert result.startswith("## Best Flights")
    assert "Fake result" in result
    assert "search_metadata" not in result


def test_autogen_pre_cancelled_token_never_starts_search():
    import_optional("autogen_core.tools")
    from autogen_core import CancellationToken

    class Client:
        async def search(self, params):
            pytest.fail("a pre-cancelled search must not reach the client")

    async def run():
        if hasattr(asyncio, "eager_task_factory"):
            asyncio.get_running_loop().set_task_factory(asyncio.eager_task_factory)
        token = CancellationToken()
        token.cancel()
        tool = web_search(provider="autogen", async_client=Client())
        with pytest.raises(asyncio.CancelledError):
            await tool.run_json({"query": "tea"}, token)

    asyncio.run(run())


def test_autogen_cancellation_reaches_async_search():
    import_optional("autogen_core.tools")
    from autogen_core import CancellationToken

    async def run():
        started = asyncio.Event()
        cancelled = asyncio.Event()

        class Client:
            async def search(self, params):
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()

        token = CancellationToken()
        tool = web_search(provider="autogen", async_client=Client())
        task = asyncio.create_task(tool.run_json({"query": "tea"}, token))
        await asyncio.wait_for(started.wait(), timeout=3)
        token.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=3)
        assert cancelled.is_set()

    asyncio.run(run())
