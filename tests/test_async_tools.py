import asyncio
import functools
import gc
import inspect
import sys
import threading
import types
import typing
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import pytest
import serpapi

import serpapi_search_tools as tools
from serpapi_search_tools import _shared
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
def test_repeated_searches_reuse_one_connection_per_loop(monkeypatch):
    requests = []
    disconnected = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            requests.append(self.client_address)
            body = b'{"organic_results":[{"title":"Coffee"}]}'
            self.send_response_only(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def finish(self):
            super().finish()
            disconnected.set()

    async def run():
        for _ in range(20):
            assert "Coffee" in await tool("coffee")

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        monkeypatch.setenv("no_proxy", "127.0.0.1")
        monkeypatch.setattr(
            serpapi.AsyncClient, "BASE_DOMAIN", f"http://127.0.0.1:{server.server_port}"
        )
        tool = tools.web_search(
            provider="async-function", api_key="fixture", response_format="json"
        )
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            for _ in range(2):
                disconnected.clear()
                asyncio.run(run())
                assert disconnected.wait(3)
                assert len(set(requests[-20:])) == 1
            assert len(requests) == 40
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
def test_concurrent_initialization_cancellation_and_key_rotation(monkeypatch):
    clients = []
    closed = []
    ready = asyncio.Event()
    release = asyncio.Event()
    first_closed = asyncio.Event()

    class Client:
        def __init__(self, *, api_key):
            clients.append(api_key)
            self.key = api_key

        async def search(self, params):
            if params["q"] == "slow":
                ready.set()
                await release.wait()
            if params["q"] == "cancel":
                await asyncio.Event().wait()
            return self.key

        async def aclose(self):
            closed.append(self.key)
            first_closed.set()

    monkeypatch.setattr(serpapi, "AsyncClient", Client)
    monkeypatch.setenv("SERPAPI_API_KEY", "first")
    tool = tools.web_search(provider="async-function")

    async def run():
        slow = asyncio.create_task(tool("slow"))
        cancelled = asyncio.create_task(tool("cancel"))
        assert await tool("fast") == "first"
        await asyncio.wait_for(ready.wait(), timeout=3)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        assert clients == ["first"]
        monkeypatch.setenv("SERPAPI_API_KEY", "second")
        assert await tool("new") == "second"
        assert not closed
        release.set()
        assert await slow == "first"
        await asyncio.wait_for(first_closed.wait(), timeout=3)
        assert closed == ["first"]
        assert await tool("again") == "second"

    asyncio.run(run())
    assert clients == closed == ["first", "second"]


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
@pytest.mark.parametrize("cycle", [False, True])
def test_discarded_tool_releases_idle_client(monkeypatch, cycle):
    closed = asyncio.Event()
    reclaimed = asyncio.Event()
    clients = []
    errors = []

    class Client:
        def __init__(self, **kwargs):
            clients.append(weakref.ref(self, lambda _: reclaimed.set()))

        async def search(self, params):
            return "Coffee"

        async def aclose(self):
            closed.set()

    monkeypatch.setattr(serpapi, "AsyncClient", Client)

    async def run():
        asyncio.get_running_loop().set_exception_handler(lambda loop, ctx: errors.append(ctx))
        tool = tools.web_search(provider="async-function", api_key="fixture")
        if cycle:
            tool.reference = tool
        assert await tool("tea") == "Coffee"
        assert not closed.is_set()
        if cycle:
            del tool
            gc.collect()
        else:
            owner = [tool]
            del tool
            await asyncio.to_thread(owner.clear)
        await asyncio.wait_for(closed.wait(), timeout=3)
        await asyncio.wait_for(reclaimed.wait(), timeout=3)

    asyncio.run(run(), debug=True)
    assert not errors


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
def test_pool_does_not_keep_request_context_between_calls(monkeypatch):
    context = ContextVar("request", default=None)
    reclaimed = asyncio.Event()
    opened = []
    closed = []

    class Request:
        pass

    class Client:
        def __init__(self, **kwargs):
            opened.append(context.get() is not None)

        async def search(self, params):
            return "Coffee"

        async def aclose(self):
            closed.append(context.get())

    monkeypatch.setattr(serpapi, "AsyncClient", Client)
    tool = tools.web_search(provider="async-function")

    async def run():
        loop = asyncio.get_running_loop()
        request = Request()
        reference = weakref.ref(request, lambda _: loop.call_soon_threadsafe(reclaimed.set))
        context.set(request)
        monkeypatch.setenv("SERPAPI_API_KEY", "first")
        await tool("first")
        context.set(None)
        del request
        await asyncio.wait_for(reclaimed.wait(), timeout=3)
        assert reference() is None

        context.set(Request())
        monkeypatch.setenv("SERPAPI_API_KEY", "second")
        await tool("second")

    asyncio.run(run())
    assert opened == [True, True]
    assert closed == [None, None]


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
def test_manual_loops_are_not_retained_by_a_long_lived_tool(monkeypatch):
    loops = []
    errors = []

    async def search(self, params):
        return "Coffee"

    monkeypatch.setattr(serpapi.AsyncClient, "search", search)
    tool = tools.web_search(provider="async-function", api_key="fixture")
    for _ in range(5):
        loop = asyncio.new_event_loop()
        loops.append(weakref.ref(loop))
        loop.set_exception_handler(lambda _, ctx: errors.append(ctx["message"]))
        try:
            assert loop.run_until_complete(tool("tea")) == "Coffee"
        finally:
            loop.close()
        del loop
    gc.collect()
    assert not any(loop_ref() for loop_ref in loops)
    assert not errors


@pytest.fixture
def no_cyclic_gc():
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
def test_retired_pool_does_not_require_cyclic_gc(monkeypatch, no_cyclic_gc):
    clients = []
    reclaimed = asyncio.Event()

    class Client:
        def __init__(self, **kwargs):
            clients.append(weakref.ref(self, lambda _: reclaimed.set()))

        async def search(self, params):
            return "Coffee"

        async def aclose(self):
            pass

    monkeypatch.setattr(serpapi, "AsyncClient", Client)
    tool = tools.web_search(provider="async-function")

    async def run():
        monkeypatch.setenv("SERPAPI_API_KEY", "first")
        await tool("tea")
        monkeypatch.setenv("SERPAPI_API_KEY", "second")
        await tool("coffee")
        await asyncio.wait_for(reclaimed.wait(), timeout=3)
        assert clients[0]() is None
        assert clients[1]() is not None

    asyncio.run(run())


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
def test_discard_on_last_stdlib_loop_step_does_not_leave_a_cleanup_task(monkeypatch):
    async def search(self, params):
        return "Coffee"

    monkeypatch.setattr(serpapi.AsyncClient, "search", search)

    async def run():
        tool = tools.web_search(provider="async-function", api_key="fixture")
        return await tool("tea")

    loop = asyncio.SelectorEventLoop()
    try:
        assert loop.run_until_complete(run()) == "Coffee"
        assert not asyncio.all_tasks(loop)
    finally:
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
def test_idle_pool_expires_without_leaving_a_pending_task(monkeypatch):
    closed = asyncio.Event()
    finish_close = asyncio.Event()
    closing = []
    started = asyncio.Event()
    resume = asyncio.Event()
    calls = []

    class Client:
        def __init__(self, **kwargs):
            pass

        async def search(self, params):
            calls.append(self)
            if params["q"] == "second":
                started.set()
                await resume.wait()
            return "Coffee"

        async def aclose(self):
            closing.append(self)
            closed.set()
            await finish_close.wait()

    monkeypatch.setattr(serpapi, "AsyncClient", Client)
    tool = tools.web_search(provider="async-function", api_key="fixture")

    async def run():
        loop = asyncio.get_running_loop()
        clock = loop.time
        offset = 0
        monkeypatch.setattr(loop, "time", lambda: clock() + offset)
        await tool("first")
        assert asyncio.all_tasks() == {asyncio.current_task()}
        offset += 40
        second = asyncio.create_task(tool("second"))
        await asyncio.wait_for(started.wait(), timeout=3)
        offset += 40
        loop.call_later(0, resume.set)
        await second
        await tool("third")
        assert calls[0] is calls[1] is calls[2]
        assert not closed.is_set()
        offset += 61
        await asyncio.wait_for(closed.wait(), timeout=2)
        await tool("fourth")
        assert calls[0] is not calls[3]
        finish_close.set()

    # Advancing loop.time() only controls timers on the standard asyncio loop.
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(run())
    assert closing == [calls[0], calls[3]]


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
@pytest.mark.parametrize("closed_loop", [False, True])
def test_closing_last_retired_request_while_loop_is_stopped(monkeypatch, closed_loop):
    closed = []

    class Client:
        def __init__(self, *, api_key):
            self.key = api_key

        async def search(self, params):
            if params["q"] == "slow":
                await asyncio.Event().wait()
            return "Coffee"

        async def aclose(self):
            closed.append(self.key)

    monkeypatch.setattr(serpapi, "AsyncClient", Client)
    monkeypatch.setenv("SERPAPI_API_KEY", "first")
    tool = tools.web_search(provider="async-function")

    async def run():
        await tool("warm")
        request = tool("slow")
        request.send(None)
        monkeypatch.setenv("SERPAPI_API_KEY", "second")
        await tool("new")
        return request

    loop = asyncio.new_event_loop()
    try:
        request = loop.run_until_complete(run())
        if closed_loop:
            loop.close()
        request.close()
        if not closed_loop:
            loop.run_until_complete(loop.shutdown_asyncgens())
            assert sorted(closed) == ["first", "second"]
    finally:
        loop.close()


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
@pytest.mark.parametrize("drain_while_active", [False, True])
def test_shutdown_joins_cleanup_of_a_discarded_tool(monkeypatch, drain_while_active):
    errors = []
    closed = []
    started = asyncio.Event()

    class Client:
        def __init__(self, **kwargs):
            pass

        async def search(self, params):
            started.set()
            await asyncio.Event().wait()

        async def aclose(self):
            await asyncio.sleep(0.01)
            closed.append(True)

    monkeypatch.setattr(serpapi, "AsyncClient", Client)

    async def run():
        asyncio.get_running_loop().set_exception_handler(lambda loop, ctx: errors.append(ctx))
        tool = tools.web_search(provider="async-function", api_key="fixture")
        task = asyncio.create_task(tool("coffee"))
        await asyncio.wait_for(started.wait(), timeout=3)
        assert not task.done()
        if drain_while_active:
            await asyncio.get_running_loop().shutdown_asyncgens()
            assert not closed
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.gather(*asyncio.all_tasks() - {asyncio.current_task()})
            assert closed == [True]

    asyncio.run(run())
    assert not errors
    assert closed == [True]


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
@pytest.mark.parametrize("rotate", [False, True])
def test_closing_coroutine_during_construction_does_not_mask_interrupt(monkeypatch, rotate):
    started = threading.Event()
    release = threading.Event()
    closed = []

    class Client:
        def __init__(self, *, api_key):
            self.key = api_key
            if self.key == "first":
                started.set()
                assert release.wait(3)

        async def search(self, params):
            assert self.key == "second"
            return "Coffee"

        async def aclose(self):
            closed.append(self.key)

    monkeypatch.setattr(serpapi, "AsyncClient", Client)
    monkeypatch.setenv("SERPAPI_API_KEY", "first")
    tool = tools.web_search(provider="async-function")

    async def run():
        request = tool("coffee")
        request.send(None)
        try:
            assert await asyncio.to_thread(started.wait, 3)
            if rotate:
                monkeypatch.setenv("SERPAPI_API_KEY", "second")
                assert await tool("tea") == "Coffee"
            request.close()
        finally:
            release.set()

    asyncio.run(run())
    assert sorted(closed) == (["first", "second"] if rotate else ["first"])


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
def test_failed_construction_does_not_poison_the_cache(monkeypatch):
    real_client = serpapi.AsyncClient

    def broken(**kwargs):
        raise OSError("no trust store")

    async def search(self, params):
        return "Coffee"

    async def run():
        tool = tools.web_search(provider="async-function", api_key="fixture")
        monkeypatch.setattr(serpapi, "AsyncClient", broken)
        with pytest.raises(OSError, match="no trust store"):
            await tool("coffee")
        monkeypatch.setattr(serpapi, "AsyncClient", real_client)
        assert await tool("coffee") == "Coffee"

    monkeypatch.setattr(serpapi.AsyncClient, "search", search)
    asyncio.run(run())


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
@pytest.mark.parametrize("scenario", ["failure", "cancel_before_start", "cancel_during_open"])
def test_abandoned_constructor_does_not_affect_later_requests(monkeypatch, scenario):
    started = threading.Event()
    release = threading.Event()
    disposed = asyncio.Event()
    closed = []

    class Client:
        def __init__(self, *, api_key):
            self.key = api_key
            if not started.is_set():
                started.set()
                assert release.wait(3)
                if scenario == "failure":
                    raise OSError("temporary failure")

        async def search(self, params):
            return self.key

        async def aclose(self):
            closed.append(self.key)
            disposed.set()

    monkeypatch.setattr(serpapi, "AsyncClient", Client)
    monkeypatch.setenv("SERPAPI_API_KEY", "first")
    runtime = _shared.SearchRuntime()

    async def run():
        request = runtime._arun({"engine": "google"})
        request.send(None)
        entry = runtime._async_clients[id(asyncio.get_running_loop())]
        try:
            assert await asyncio.to_thread(started.wait, 3)
            request.close()
            closing = entry.closing
            assert closing is not None
            if scenario == "cancel_during_open":
                await asyncio.sleep(0)
            if scenario != "failure":
                closing.cancel()
        finally:
            release.set()
        if scenario == "failure":
            await closing
        else:
            with pytest.raises(asyncio.CancelledError):
                await closing
            await asyncio.wait_for(disposed.wait(), timeout=3)
            assert closed == ["first"]
        assert await runtime._arun({"engine": "google"}) == "first"

    asyncio.run(run())
    assert closed == (["first"] if scenario == "failure" else ["first", "first"])


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
def test_reused_loop_rejecting_shutdown_hook_does_not_leak_client(monkeypatch):
    events = []

    class Client:
        def __init__(self, **kwargs):
            events.append("open")

        async def search(self, params):
            return "Coffee"

        async def aclose(self):
            events.append("close")

    monkeypatch.setattr(serpapi, "AsyncClient", Client)
    tool = tools.web_search(provider="async-function", api_key="fixture")

    async def run():
        assert await tool("first") == "Coffee"
        await asyncio.get_running_loop().shutdown_asyncgens()
        with warnings.catch_warnings():
            warnings.simplefilter("error", ResourceWarning)
            with pytest.raises(ResourceWarning, match="shutdown_asyncgens"):
                await tool("second")

    asyncio.run(run())
    assert events == ["open", "close"]


@pytest.mark.parametrize("cancel_caller", [False, True])
def test_stalled_close_has_a_single_budget(monkeypatch, caplog, cancel_caller):
    monkeypatch.setattr(_shared, "_ASYNC_CLOSE_TIMEOUT", 0.02)
    started = asyncio.Event()
    cancelled = asyncio.Event()

    class Client:
        async def aclose(self):
            started.set()
            try:
                await asyncio.sleep(1)
            finally:
                cancelled.set()

    async def run():
        task = asyncio.create_task(_shared._close_async_client(Client()))
        await asyncio.wait_for(started.wait(), timeout=0.5)
        if cancel_caller:
            task.cancel()
        done, _ = await asyncio.wait([task], timeout=0.5)
        assert task in done
        if cancel_caller:
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await task
        await asyncio.wait_for(cancelled.wait(), timeout=0.5)

    asyncio.run(run())
    assert caplog.messages == ["Failed to close the SerpApi async client."]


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
@pytest.mark.parametrize("cancel_at", ["cleanup", "retry"])
@pytest.mark.parametrize("close_error", [None, RuntimeError, BaseException])
def test_cancellation_waits_for_suspended_client_cleanup(caplog, cancel_at, close_error):
    closing = asyncio.Event()
    release = asyncio.Event()
    closed = asyncio.Event()
    loop_errors = []

    class Client:
        def __init__(self, **kwargs):
            self.interrupt_close = cancel_at == "retry"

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

    async def run():
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(lambda _, context: loop_errors.append(context["message"]))
        task = asyncio.create_task(_shared._close_async_client(Client()))
        try:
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


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
def test_cancelled_cleanup_does_not_retain_client_in_traceback(monkeypatch, no_cyclic_gc):
    started = asyncio.Event()
    release = asyncio.Event()
    closed = asyncio.Event()

    class Client:
        def __init__(self, **kwargs):
            pass

        async def aclose(self):
            started.set()
            await release.wait()
            closed.set()

    monkeypatch.setattr(serpapi, "AsyncClient", Client)

    async def run():
        runtime = _shared.SearchRuntime()
        entry = await runtime._acquire_async_client("fixture")
        client = weakref.ref(entry.opening.result())
        entry.retire()
        entry.release()
        task = entry.closing
        assert task is not None
        await asyncio.wait_for(started.wait(), timeout=3)
        task.cancel("stop")
        release.set()
        with pytest.raises(asyncio.CancelledError, match="stop"):
            await task
        assert closed.is_set()
        return client

    client_ref = asyncio.run(run())
    assert client_ref() is None


def _shutdown_during_cleanup(monkeypatch, closing, *, eager=False):
    requests = []

    async def search(self, params):
        requests.append(params["q"])
        return "Coffee"

    monkeypatch.setattr(serpapi.AsyncClient, "search", search)

    async def run():
        tool = tools.web_search(provider="async-function", api_key="fixture")
        assert await tool("tea") == "Coffee"
        del tool
        gc.collect()
        await asyncio.wait_for(closing.wait(), timeout=3)
        # Returning now makes asyncio.run cancel both our cleanup and the SDK's tasks.

    if eager:
        # The stdlib eager factory is not portable to every third-party loop.
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            runner.run(run())
    else:
        asyncio.run(run())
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
    _shutdown_during_cleanup(monkeypatch, closing, eager=True)
    assert attempts == ["close"] * 3 + ([] if final_error else ["closed"])
    warning = "Failed to close the SerpApi async client."
    assert caplog.messages == ([warning] if final_error is asyncio.CancelledError else [])


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
def test_anyio_scope_does_not_repeatedly_cancel_cleanup_wait():
    import anyio

    async def run():
        caller = asyncio.current_task()
        cancellations = []

        class Client:
            async def aclose(self):
                scope.cancel()
                for _ in range(5):
                    await asyncio.sleep(0)
                    cancellations.append(caller.cancelling())

        with anyio.CancelScope() as scope:
            await _shared._close_async_client(Client())
        assert scope.cancelled_caught
        assert len(set(cancellations)) == 1

    asyncio.run(run())


@pytest.mark.skipif(sys.version_info < (3, 11), reason="native async SDK requires Python 3.11")
@pytest.mark.parametrize("borrowed", [False, True])
def test_async_sdk_redacts_http_error_body(monkeypatch, borrowed):
    import httpx2

    async def send(self, request, **kwargs):
        return httpx2.Response(
            400,
            request=request,
            json={"error": f"Invalid location for {request.url.params['api_key']} or a%2Fb%2Bc"},
        )

    monkeypatch.setattr(httpx2.AsyncClient, "send", send)

    async def run():
        if borrowed:
            async with serpapi.AsyncClient(api_key="a/b+c") as client:
                tool = tools.web_search(provider="async-function", async_client=client)
                await tool("tea")
        else:
            await tools.web_search(provider="async-function", api_key="a/b+c")("tea")

    with pytest.raises(tools.SerpApiSearchError) as error:
        asyncio.run(run())
    assert str(error.value) == (
        "SerpApi request failed: Invalid location for [REDACTED] or [REDACTED]"
    )


def test_missing_sdk_has_the_same_install_hint_on_async_calls(monkeypatch):
    monkeypatch.setitem(sys.modules, "serpapi", None)
    tool = tools.web_search(provider="async-function", api_key="fixture")
    with pytest.raises(ImportError, match="pip install serpapi"):
        asyncio.run(tool("tea"))


def test_legacy_sdk_shadow_is_diagnosed_on_async_calls(monkeypatch):
    legacy = types.ModuleType("serpapi")
    legacy.SerpApiClient = object
    monkeypatch.setitem(sys.modules, "serpapi", legacy)
    tool = tools.web_search(provider="async-function", api_key="fixture")
    with pytest.raises(RuntimeError, match="google-search-results package is shadowing"):
        asyncio.run(tool("tea"))


@pytest.mark.parametrize("missing", ["AsyncClient", "httpx2"])
def test_missing_native_sdk_only_falls_back_on_python_310(monkeypatch, missing):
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
    if sys.version_info < (3, 11):
        assert asyncio.run(tool("tea")) == "fixture"
    else:
        with pytest.raises(ImportError, match=r"serpapi\[async\]"):
            asyncio.run(tool("tea"))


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
def test_timeout_while_client_is_queued_preserves_other_waiters(monkeypatch):
    release = threading.Event()
    events = []

    class Client:
        def __init__(self, **kwargs):
            events.append("open")

        async def search(self, params):
            events.append(params["q"])
            return "Coffee"

        async def aclose(self):
            events.append("close")

    monkeypatch.setattr(serpapi, "AsyncClient", Client)
    tool = tools.web_search(provider="async-function", api_key="fixture")

    async def run():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        worker = loop.run_in_executor(None, release.wait, 3)
        try:
            other = asyncio.create_task(tool("coffee"))
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(0):
                    await tool("tea")
            assert not worker.done()
        finally:
            release.set()
        assert await worker
        assert await other == "Coffee"

    asyncio.run(run())
    assert events == ["open", "coffee", "close"]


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
    loop_errors = []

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
        asyncio.get_running_loop().set_exception_handler(lambda _, ctx: loop_errors.append(ctx))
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
        try:
            done, _ = await asyncio.wait([task], timeout=0.5)
            assert task in done
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert not loop_errors
    assert closed == ([] if scenario == "constructor_error" else [True])
    if scenario == "close_error":
        assert "close" in caplog.text
        assert "pool failure" not in caplog.text
        assert "fixture" not in caplog.text


@pytest.mark.parametrize(
    "factory,arg", [(tools.web_search, "tea"), (tools.web_fetch, "https://example.com")]
)
@pytest.mark.parametrize("provider", ["function", "async-function"])
def test_client_can_mutate_its_copy_of_params(factory, arg, provider):
    class Request:
        async def __call__(self, params):
            params.pop("engine")
            return "Coffee"

    def request(params):
        params.clear()
        return "Coffee"

    if provider == "function":
        client = types.SimpleNamespace(search=request, extract=request)
        assert factory(provider=provider, client=client)(arg) == "Coffee"
    else:
        client = types.SimpleNamespace(search=Request(), extract=Request())
        assert asyncio.run(factory(provider=provider, async_client=client)(arg)) == "Coffee"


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


@pytest.mark.parametrize("factory", [tools.web_search, tools.flights_search, tools.web_fetch])
def test_never_invoke_blocking_client_as_async(factory):
    class Client:
        def search(self, params):
            pytest.fail("sync operation on the event loop")

        extract = search

    with pytest.raises(TypeError, match="async_client"):
        factory(provider="async-function", async_client=Client())


def test_async_wrappers_must_expose_the_required_coroutine_at_registration():
    async def search(params):
        return "Coffee"

    @functools.wraps(search)
    def wrapped(params):
        return search(params)

    client = types.SimpleNamespace(search=wrapped)
    with pytest.raises(TypeError, match="extract"):
        tools.web_fetch(provider="async-function", async_client=client)
    tool = tools.web_search(provider="async-function", async_client=client)
    assert asyncio.run(tool("tea")) == "Coffee"

    def sync(params):
        return "Tea"

    @functools.wraps(sync)
    async def async_wrapper(params):
        return await asyncio.to_thread(sync, params)

    client = types.SimpleNamespace(search=async_wrapper)
    tool = tools.web_search(provider="async-function", async_client=client)
    assert asyncio.run(tool("tea")) == "Tea"


def test_nested_async_partial_wrappers_and_cycles():
    class Request:
        async def __call__(self, params):
            return "Coffee"

    request = Request()

    @functools.wraps(request)
    def wrapped(params):
        return request(params)

    class WrappedRequest:
        @functools.wraps(Request.__call__)
        def __call__(self, params):
            return request(params)

    class PartialRequest:
        __call__ = staticmethod(functools.partial(request))

    class PartialMethodRequest:
        async def run(self, result, params):
            return result

        __call__ = functools.partialmethod(run, "Coffee")

    for fn in (request, wrapped, WrappedRequest(), PartialRequest(), PartialMethodRequest()):
        client = types.SimpleNamespace(search=functools.partial(fn))
        tool = tools.web_search(provider="async-function", async_client=client)
        assert asyncio.run(tool("tea")) == "Coffee"

    wrapped.__wrapped__ = wrapped
    with pytest.raises(TypeError, match="async_client"):
        tools.web_search(
            provider="async-function", async_client=types.SimpleNamespace(search=wrapped)
        )


def test_partialmethod_bound_to_async_callable():
    class Request:
        async def __call__(self, client, prefix, params):
            return prefix + params["q"]

    class Client:
        search = functools.partialmethod(Request(), "found: ")

    tool = tools.web_search(provider="async-function", async_client=Client())
    assert asyncio.run(tool("tea")) == "found: tea"


def test_transient_wrappers_are_not_mistaken_for_cycles():
    async def search(params):
        return params["q"]

    class Wrapper:
        def __init__(self, target):
            self.target = target

        @property
        def __wrapped__(self):
            return functools.partial(self.target)

        def __call__(self, params):
            return self.target(params)

    client = types.SimpleNamespace(search=Wrapper(Wrapper(search)))
    tool = tools.web_search(provider="async-function", async_client=client)
    assert asyncio.run(tool("tea")) == "tea"


def test_autospecced_async_client_method():
    class Client:
        async def search(self, params):
            pytest.fail("mock should handle the call")

    with patch.object(Client, "search", autospec=True, return_value="Coffee") as search:
        tool = tools.web_search(provider="async-function", async_client=Client())
        assert asyncio.run(tool("tea")) == "Coffee"
        search.assert_awaited_once()


def test_dynamic_proxy_cannot_create_an_unbounded_wrapper_chain():
    class Proxy:
        def __init__(self, parent=None):
            self.parent = parent

        def __getattr__(self, name):
            nonlocal lookups
            if name == "__wrapped__":
                lookups += 1
                assert lookups <= sys.getrecursionlimit()
            return Proxy(self)

        def __call__(self, params):
            pytest.fail("validation must not call the client")

    lookups = 0
    with pytest.raises(TypeError, match="async_client"):
        tools.web_search(provider="async-function", async_client=Proxy())


def test_custom_async_exception_details_are_private():
    class Client:
        api_key = "fixture"

        async def search(self, params):
            raise serpapi.SerpApiError("secret")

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
