import asyncio
import gc
import inspect
import sys
import threading
import types
import typing

import pytest
import serpapi

import serpapi_search_tools as tools
from tests.live_contracts import LIVE_PARAMETER_CASES
from tests.recording_search_client import RecordingSearchClient


class RecordingClient(RecordingSearchClient):
    def extract(self, params):
        self.calls.append(dict(params))
        if params["output"] == "md":
            return "# Coffee\n"
        return {"markdown": "Coffee", "pages": [{"markdown": "Coffee"}], "urls": []}


@pytest.mark.parametrize(
    "factory,arguments",
    [
        *[(getattr(tools, case.factory), case.arguments) for case in LIVE_PARAMETER_CASES],
        *[
            (factory, {"url": "https://example.com"})
            for factory in (tools.web_fetch, tools.web_map, tools.web_crawl)
        ],
    ],
)
@pytest.mark.parametrize("fmt", ["markdown", "json"])
@pytest.mark.parametrize(
    "client_kind", ["borrowed", "builtin"] if sys.version_info >= (3, 11) else ["borrowed"]
)
def test_async_tool_matches_sync_tool(monkeypatch, factory, arguments, fmt, client_kind):
    sync = RecordingClient()
    native = RecordingClient()
    closed = []

    class Client:
        def __init__(self, *, api_key, timeout):
            assert (api_key, timeout) == ("test-key", 4)

        async def aclose(self):
            closed.append(True)

        async def search(self, params):
            return native.search(params)

        async def extract(self, params):
            return native.extract(params)

    def unexpected_client(**kwargs):
        pytest.fail("unexpected SDK client construction")

    borrowed = client_kind == "borrowed"
    monkeypatch.setattr(serpapi, "Client", unexpected_client)
    monkeypatch.setattr(
        serpapi, "AsyncClient", unexpected_client if borrowed else Client, raising=False
    )
    arguments = {
        key: {"$check_in": "2030-05-01", "$check_out": "2030-05-05"}.get(value, value)
        for key, value in arguments.items()
    }
    plain = factory(provider="function", client=sync, response_format=fmt)
    options = {"api_key": "test-key", "timeout": 4}
    if borrowed:
        options["async_client"] = Client(**options)
    tool = factory(provider="async-function", response_format=fmt, **options)
    assert inspect.iscoroutinefunction(tool)
    assert tool.__name__ == plain.__name__
    assert str(inspect.signature(tool)) == str(inspect.signature(plain))
    assert asyncio.run(tool(**arguments)) == plain(**arguments)
    assert native.calls == sync.calls
    assert "api_key" not in native.calls[0]
    assert closed == ([] if borrowed else [True])


@pytest.mark.parametrize("provider", ["function", "async-function"])
def test_bound_tool_preserves_optional_hints_and_public_argument_errors(provider):
    tool = tools.maps_search(provider=provider, name="find_places")
    expected_origin = typing.Union if sys.version_info < (3, 11) else types.UnionType
    assert typing.get_origin(typing.get_type_hints(tool)["location"]) is expected_origin
    assert (
        typing.get_origin(inspect.signature(tool).parameters["location"].annotation)
        is expected_origin
    )
    with pytest.raises(TypeError, match=r"^find_places\(\) missing .*'query'"):
        if provider == "function":
            tool()
        else:
            asyncio.run(tool())


def test_formatting_does_not_run_on_the_event_loop():
    loop_thread = threading.current_thread()

    class Title:
        def __str__(self):
            assert threading.current_thread() is not loop_thread
            return "Coffee"

    class Client:
        async def search(self, params):
            return {"organic_results": [{"title": Title()}]}

    tool = tools.web_search(
        provider="async-function", async_client=Client(), response_format="json"
    )
    assert asyncio.run(tool("coffee")) == '{"organic_results":[{"title":"Coffee"}]}'


def test_concurrent_calls_reuse_borrowed_client_without_closing_it():
    class Client:
        async def search(self, params):
            calls.append(params["q"])
            if len(calls) == 2:
                ready.set()
            await ready.wait()
            return params["q"]

        async def aclose(self):
            pytest.fail("caller owns the client")

    calls = []
    ready = asyncio.Event()
    tool = tools.web_search(provider="async-function", async_client=Client())

    async def run():
        with pytest.raises(ValueError, match="query"):
            await tool("")
        return await asyncio.wait_for(asyncio.gather(tool("tea"), tool("coffee")), timeout=3)

    assert asyncio.run(run()) == ["tea", "coffee"]
    assert calls == ["tea", "coffee"]


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
@pytest.mark.parametrize("outcome", ["success", "error", "cancel"])
@pytest.mark.parametrize("cleanup", ["success", "error", "interrupted", "exhausted"])
def test_native_cleanup_preserves_outcome_and_never_retries_request(
    monkeypatch, caplog, outcome, cleanup
):
    events = []

    class Client:
        def __init__(self, *, api_key):
            self.key = api_key

        async def aclose(self):
            events.append("close")
            if cleanup == "error":
                raise RuntimeError(f"pool failure for {self.key}")
            if cleanup == "exhausted" or (cleanup == "interrupted" and events.count("close") == 1):
                raise asyncio.CancelledError(f"pool failure for {self.key}")

        async def search(self, params):
            events.append("request")
            started.set()
            if outcome == "success":
                return "Coffee"
            if outcome == "cancel":
                await asyncio.Event().wait()
            raise TimeoutError(f"timeout for {self.key}")

    monkeypatch.setattr(serpapi, "AsyncClient", Client)
    monkeypatch.setattr(serpapi, "Client", lambda **kw: pytest.fail("unexpected sync request"))
    tool = tools.web_search(provider="async-function", api_key="test-secret")
    started = asyncio.Event()

    async def run():
        task = asyncio.create_task(tool(query="coffee"))
        await asyncio.wait_for(started.wait(), timeout=3)
        if outcome == "success":
            assert await task == "Coffee"
        elif outcome == "cancel":
            task.cancel("request cancelled")
            with pytest.raises(asyncio.CancelledError, match="request cancelled"):
                await task
        else:
            with pytest.raises(tools.SerpApiSearchError, match=r"timeout for \[REDACTED\]"):
                await task

    asyncio.run(run())
    attempts = {"interrupted": 2, "exhausted": 3}.get(cleanup, 1)
    assert events == ["request"] + ["close"] * attempts
    warning = "Failed to close the SerpApi async client."
    assert caplog.messages == ([warning] if cleanup in {"error", "exhausted"} else [])
    assert "test-secret" not in caplog.text


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
@pytest.mark.parametrize("cancel_at", ["request", "cleanup", "retry"])
@pytest.mark.parametrize("close_error", [None, RuntimeError, BaseException])
def test_cancellation_waits_for_suspended_client_cleanup(
    monkeypatch, caplog, cancel_at, close_error
):
    started = asyncio.Event()
    closing = asyncio.Event()
    release = asyncio.Event()
    closed = asyncio.Event()
    loop_errors = []

    class Client:
        def __init__(self, **kwargs):
            self.interrupt_close = cancel_at == "retry"

        async def search(self, params):
            started.set()
            if cancel_at == "request":
                await asyncio.Event().wait()
            return "Coffee"

        async def aclose(self):
            if self.interrupt_close:
                self.interrupt_close = False
                asyncio.current_task().cancel("private cleanup failure")
                await asyncio.sleep(0)
            closing.set()
            await release.wait()
            closed.set()
            if close_error:
                raise close_error("private cleanup failure")

    monkeypatch.setattr(serpapi, "AsyncClient", Client)
    tool = tools.web_search(provider="async-function", api_key="fixture")

    async def run():
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(lambda _, context: loop_errors.append(context["message"]))
        task = asyncio.create_task(tool("tea"))
        try:
            if cancel_at == "request":
                await asyncio.wait_for(started.wait(), timeout=3)
                task.cancel("caller cancelled")
            await asyncio.wait_for(closing.wait(), timeout=3)
            for _ in range(2):
                task.cancel("caller cancelled")
                await asyncio.sleep(0)
                assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError, match="caller cancelled"):
            await task
        assert closed.is_set()

    asyncio.run(run())
    if close_error:
        gc.collect()
        assert not loop_errors
        assert "private cleanup failure" not in caplog.text
    if close_error is RuntimeError:
        assert caplog.messages == ["Failed to close the SerpApi async client."]


def _shutdown_during_cleanup(monkeypatch, closing):
    requests = []

    async def search(self, params):
        requests.append(params["q"])
        return "Coffee"

    monkeypatch.setattr(serpapi.AsyncClient, "search", search)
    tool = tools.web_search(provider="async-function", api_key="fixture")

    async def run():
        task = asyncio.create_task(tool("tea"))
        await asyncio.wait_for(closing.wait(), timeout=3)
        # Returning now makes asyncio.run cancel the tool and the SDK's own close tasks.
        return task

    task = asyncio.run(run())
    assert task.cancelled()
    assert requests == ["tea"]


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
@pytest.mark.parametrize("retry_error", [None, RuntimeError])
def test_shutdown_retries_interrupted_client_cleanup(monkeypatch, caplog, retry_error):
    import httpx2

    closing = asyncio.Event()
    events = []
    real_close = httpx2.AsyncClient.aclose

    async def close(self):
        events.append("close")
        if not closing.is_set():
            closing.set()
            await asyncio.Event().wait()
        if retry_error:
            raise retry_error("private cleanup failure")
        await real_close(self)
        events.append("closed")

    monkeypatch.setattr(httpx2.AsyncClient, "aclose", close)
    _shutdown_during_cleanup(monkeypatch, closing)
    assert events == ["close", "close"] + ([] if retry_error else ["closed"])
    assert "private cleanup failure" not in caplog.text
    if retry_error is RuntimeError:
        assert caplog.messages == ["Failed to close the SerpApi async client."]


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
@pytest.mark.parametrize("final_error", [None, asyncio.CancelledError, BaseException])
def test_shutdown_bounds_retries_when_sdk_rejoins_cancelled_close(monkeypatch, caplog, final_error):
    closing = asyncio.Event()
    reset = asyncio.Event()
    attempts = []

    async def close(self):
        attempts.append("close")
        if len(attempts) == 1:
            if sys.version_info >= (3, 12):
                asyncio.get_running_loop().set_task_factory(asyncio.eager_task_factory)
            closing.set()
            await asyncio.Event().wait()
        if len(attempts) == 2:
            # The SDK clears the cancelled task in a done callback, not inline.
            asyncio.get_running_loop().call_soon(reset.set)
        if not reset.is_set():
            raise asyncio.CancelledError("private cleanup failure")
        if len(attempts) == 3 and final_error:
            raise final_error("private cleanup failure")
        attempts.append("closed")

    monkeypatch.setattr(serpapi.AsyncClient, "aclose", close)
    _shutdown_during_cleanup(monkeypatch, closing)
    assert attempts == ["close"] * 3 + ([] if final_error else ["closed"])
    warning = "Failed to close the SerpApi async client."
    assert caplog.messages == ([warning] if final_error is asyncio.CancelledError else [])


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
def test_anyio_scope_does_not_repeatedly_cancel_cleanup_wait(monkeypatch):
    import anyio

    async def run():
        caller = asyncio.current_task()
        cancellations = []

        class Client:
            def __init__(self, **kwargs):
                pass

            async def search(self, params):
                return "Coffee"

            async def aclose(self):
                scope.cancel()
                for _ in range(5):
                    await asyncio.sleep(0)
                    cancellations.append(caller.cancelling())

        monkeypatch.setattr(serpapi, "AsyncClient", Client)
        tool = tools.web_search(provider="async-function", api_key="fixture")
        with anyio.CancelScope() as scope:
            await tool("tea")
        assert scope.cancelled_caught
        assert len(set(cancellations)) == 1

    asyncio.run(run())


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
def test_async_sdk_redacts_http_error_body(monkeypatch):
    import httpx2

    async def send(self, request, **kwargs):
        return httpx2.Response(
            400,
            request=request,
            json={"error": f"Invalid location for {request.url.params['api_key']}"},
        )

    monkeypatch.setattr(httpx2.AsyncClient, "send", send)
    tool = tools.web_search(provider="async-function", api_key="test-secret")
    with pytest.raises(tools.SerpApiSearchError) as error:
        asyncio.run(tool("tea"))
    assert str(error.value) == "SerpApi request failed: Invalid location for [REDACTED]"


def test_missing_sdk_has_the_same_install_hint_on_async_calls(monkeypatch):
    monkeypatch.setitem(sys.modules, "serpapi", None)
    tool = tools.web_search(provider="async-function", api_key="fixture")
    with pytest.raises(ImportError, match="pip install serpapi"):
        asyncio.run(tool("tea"))


@pytest.mark.parametrize("missing", ["AsyncClient", "httpx2"])
def test_sync_fallback_runs_off_loop(monkeypatch, missing):
    class Client:
        def __init__(self, *, api_key):
            self.key = api_key

        def search(self, params):
            assert threading.current_thread() is not threading.main_thread()
            return self.key

    monkeypatch.setattr(serpapi, "Client", Client)
    if missing == "AsyncClient":
        monkeypatch.delattr(serpapi, "AsyncClient", raising=False)
    else:
        monkeypatch.setitem(sys.modules, "httpx2", None)
    tool = tools.web_search(provider="async-function", api_key="fixture")
    assert asyncio.run(tool("tea")) == "fixture"


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
@pytest.mark.parametrize("cause", [None, ModuleNotFoundError(name="httpcore2")])
def test_unrelated_async_import_error_does_not_fall_back(monkeypatch, cause):
    def broken_client(**kwargs):
        raise ImportError("broken SDK dependency") from cause

    monkeypatch.setattr(serpapi, "AsyncClient", broken_client)
    monkeypatch.setattr(serpapi, "Client", lambda **kw: pytest.fail("unexpected sync fallback"))
    tool = tools.web_search(provider="async-function", api_key="fixture")
    with pytest.raises(ImportError, match="broken SDK dependency"):
        asyncio.run(tool("tea"))


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
@pytest.mark.parametrize(
    "scenario", ["once", "twice", "shutdown", "constructor_error", "close_error"]
)
def test_cancellation_during_client_construction_closes_without_sending(
    monkeypatch, caplog, scenario
):
    started = threading.Event()
    release = threading.Event()
    closed = []

    class Client:
        def __init__(self, **kwargs):
            started.set()
            assert release.wait(timeout=3)
            if scenario == "constructor_error":
                raise OSError("trust store unavailable")

        async def aclose(self):
            closed.append(True)
            if scenario == "close_error":
                raise RuntimeError("pool failure for fixture")

        async def search(self, params):
            pytest.fail("cancelled before sending")

    monkeypatch.setattr(serpapi, "AsyncClient", Client)
    tool = tools.web_search(provider="async-function", api_key="fixture")

    async def run():
        task = asyncio.create_task(tool("tea"))
        assert await asyncio.to_thread(started.wait, 3)
        if scenario == "shutdown":
            # asyncio.run cancels all outstanding tasks together at shutdown.
            for pending in asyncio.all_tasks() - {asyncio.current_task()}:
                pending.cancel()
        else:
            task.cancel()
            if scenario == "twice":
                await asyncio.sleep(0)
                task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert closed == ([] if scenario == "constructor_error" else [True])
    if scenario == "close_error":
        assert "close" in caplog.text
        assert "pool failure" not in caplog.text
        assert "fixture" not in caplog.text


@pytest.mark.parametrize(
    "factory,arg", [(tools.web_search, "tea"), (tools.web_fetch, "https://example.com")]
)
def test_async_callable_client_methods(factory, arg):
    class Request:
        async def __call__(self, params):
            return "Coffee"

    client = types.SimpleNamespace(search=Request(), extract=Request())
    tool = factory(provider="async-function", async_client=client)
    assert asyncio.run(tool(arg)) == "Coffee"


@pytest.mark.parametrize(
    "factory,arg", [(tools.web_search, "tea"), (tools.web_fetch, "https://example.com")]
)
def test_async_client_in_sync_slot_closes_unawaited_coroutine(factory, arg, recwarn):
    class Client:
        async def search(self, params):
            pytest.fail("should not execute")

        extract = search

    tool = factory(provider="function", client=Client())
    with pytest.raises(TypeError, match="async_client="):
        tool(arg)
    gc.collect()
    assert not [warning for warning in recwarn if warning.category is RuntimeWarning]


def test_never_invoke_blocking_client_as_async():
    class Client:
        def search(self, params):
            pytest.fail("sync operation on the event loop")

    with pytest.raises(TypeError, match="async_client"):
        tool = tools.web_search(provider="async-function", async_client=Client())
        asyncio.run(tool("tea"))


def test_custom_async_exception_details_are_private():
    class Client:
        async def search(self, params):
            raise RuntimeError("secret")

    tool = tools.web_search(provider="async-function", async_client=Client())
    with pytest.raises(tools.SerpApiSearchError, match="Custom search client") as error:
        asyncio.run(tool("tea"))
    assert "secret" not in str(error.value)
    assert error.value.__suppress_context__


def test_async_client_error_handling_preserves_search_and_extract_distinction():
    class Client:
        async def search(self, params):
            return {"error": "No results"}

        async def extract(self, params):
            return {"error": "private error"}

    options = dict(provider="async-function", async_client=Client(), response_format="json")
    assert asyncio.run(tools.web_search(**options)("coffee")) == '{"error":"No results"}'
    with pytest.raises(tools.SerpApiSearchError, match="custom client returned an API error"):
        asyncio.run(tools.web_fetch(**options)("https://example.com"))


@pytest.mark.parametrize("provider", ["function", "crewai", "smolagents", "agno"])
def test_sync_only_adapters_reject_async_only_clients(provider):
    class Client:
        async def search(self, params):
            pytest.fail("must not make a request")

    with pytest.raises(ValueError, match="async_client"):
        tools.web_search(provider=provider, async_client=Client())
