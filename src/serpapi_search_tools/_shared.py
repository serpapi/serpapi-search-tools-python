from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable, Mapping
from contextlib import nullcontext, suppress
from contextvars import Context, copy_context
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from functools import partial, partialmethod
from threading import RLock, local
from types import ModuleType
from typing import Any, Protocol, TypeAlias, TypeVar, cast, get_type_hints
from urllib.parse import quote, quote_plus
from weakref import ReferenceType, WeakValueDictionary, ref

import mistune
from mistune.renderers.markdown import MarkdownRenderer

from serpapi_search_tools._providers import (
    PROVIDER_ALIASES,
    ProviderName,
    detect_provider,
    normalize_provider,
)

__all__ = [
    "PROVIDER_ALIASES",
    "ProviderName",
    "SearchResultFormat",
    "SearchResultMode",
    "SerpApiSearchError",
    "detect_provider",
    "normalize_provider",
]

ToolFunction: TypeAlias = Callable[..., str]
AsyncToolFunction: TypeAlias = Callable[..., Awaitable[str]]
ClientResult: TypeAlias = Mapping[str, Any] | str
_RESERVED_DEFAULT_PARAMS = frozenset({"api_key", "async", "engine", "output"})
_DEFAULT_RESULT_LIMIT = 10
_ASYNC_CLOSE_TIMEOUT = 5.0
_ASYNC_IDLE_TIMEOUT = 60.0
_COMPACT_DROPPED_RESULT_KEYS_BY_ENGINE: Mapping[str, frozenset[str]] = {
    "google_images": frozenset(
        {
            "related_content_id",
            "serpapi_related_content_link",
            "source_logo",
        }
    ),
    "google_shopping": frozenset(
        {
            "immersive_product_page_token",
            "serpapi_immersive_product_api",
            "serpapi_thumbnail",
            "source_icon",
        }
    ),
    "amazon": frozenset(
        {
            "link_clean",
            "purchase_options",
            "serpapi_link",
        }
    ),
    "walmart": frozenset(
        {
            "muliple_options_available",
            "seller_id",
            "serpapi_product_page_url",
            "variant_swatches",
        }
    ),
    "ebay": frozenset({"buying_format_text", "serpapi_link", "watchers"}),
    "google_hotels": frozenset(
        {
            "nearby_places",
            "reviews_breakdown",
            "serpapi_google_hotels_photos_link",
            "serpapi_google_hotels_reviews_link",
            "serpapi_property_details_link",
        }
    ),
    "google_travel_explore": frozenset({"serpapi_link"}),
}
_GOOGLE_LIGHT_RESULT_KEYS = (
    "answer_box",
    "knowledge_graph",
    "organic_results",
    "related_questions",
    "related_searches",
    "top_stories",
)
_SAFE_SEARCH_INFORMATION_KEYS = (
    "query_displayed",
    "total_results",
    "time_taken_displayed",
    "organic_results_state",
)
_COMPACT_RESULT_KEYS_BY_ENGINE: Mapping[str, tuple[str, ...]] = {
    "google": ("answer_box", "knowledge_graph", "ai_overview", "organic_results"),
    "google_light": _GOOGLE_LIGHT_RESULT_KEYS,
    "bing": ("answer_box", "knowledge_graph", "copilot_answer", "organic_results"),
    "yahoo": ("answer_box", "knowledge_graph", "organic_results"),
    "duckduckgo": ("knowledge_graph", "organic_results"),
    "google_news": ("news_results",),
    "google_maps": ("local_results", "place_results"),
    "google_images": ("images_results",),
    "google_shopping": ("shopping_results",),
    "amazon": ("organic_results",),
    "walmart": ("organic_results",),
    "ebay": ("organic_results",),
    "youtube": (
        "video_results",
        "shorts_results",
        "channel_results",
        "playlist_results",
        "movie_results",
        "category_results",
    ),
    "google_hotels": ("properties",),
    "google_flights": ("best_flights", "other_flights"),
    "google_travel_explore": ("destinations",),
}
_COMPACT_MARKDOWN_HEADINGS_BY_ENGINE: Mapping[str, tuple[str, ...]] = {
    "google": ("Answer Box", "Knowledge Graph", "AI Overview", "Organic Results"),
    "google_light": (
        "Answer Box",
        "Knowledge Graph",
        "Organic Results",
        "Related Questions",
        "Related Searches",
        "Top Stories",
    ),
    "bing": ("Answer Box", "Knowledge Graph", "Copilot Answer", "Organic Results"),
    "yahoo": ("Answer Box", "Knowledge Graph", "Organic Results"),
    "duckduckgo": ("Knowledge Graph", "Organic Results"),
    "google_news": ("News Results",),
    "google_maps": ("Local Results", "Place Results"),
    "google_images": ("Images Results",),
    "google_shopping": ("Shopping Results",),
    "amazon": ("Organic Results",),
    "walmart": ("Organic Results",),
    "ebay": ("Organic Results",),
    "youtube": (
        "Video Results",
        "Shorts Results",
        "Channel Results",
        "Playlist Results",
        "Movie Results",
        "Category Results",
    ),
    "google_hotels": ("Properties",),
    "google_flights": ("Best Flights", "Other Flights"),
    "google_travel_explore": ("Destinations",),
}
_LIMITED_MARKDOWN_HEADINGS_BY_ENGINE: Mapping[str, frozenset[str]] = {
    "google": frozenset({"Organic Results"}),
    "google_light": frozenset(
        {"Organic Results", "Related Questions", "Related Searches", "Top Stories"}
    ),
    "bing": frozenset({"Organic Results"}),
    "yahoo": frozenset({"Organic Results"}),
    "duckduckgo": frozenset({"Organic Results"}),
    "google_news": frozenset({"News Results"}),
    "google_maps": frozenset({"Local Results"}),
    "google_images": frozenset({"Images Results"}),
    "google_shopping": frozenset({"Shopping Results"}),
    "amazon": frozenset({"Organic Results"}),
    "walmart": frozenset({"Organic Results"}),
    "ebay": frozenset({"Organic Results"}),
    "youtube": frozenset(
        {
            "Video Results",
            "Shorts Results",
            "Channel Results",
            "Playlist Results",
            "Movie Results",
            "Category Results",
        }
    ),
    "google_hotels": frozenset({"Properties"}),
    "google_flights": frozenset({"Best Flights", "Other Flights"}),
    "google_travel_explore": frozenset({"Destinations"}),
}
_COMPACT_MARKDOWN_DROPPED_COLUMNS_BY_ENGINE: Mapping[str, frozenset[str]] = {
    "google_images": frozenset({"Related Content Id"}),
    "walmart": frozenset({"Seller Id"}),
    "ebay": frozenset({"Buying Format Text"}),
}


class SerpApiSearchError(RuntimeError):
    """A sanitized failure raised while executing a search."""


class SearchResultMode(str, Enum):
    """Control how much of a SerpApi response is returned to the agent."""

    COMPACT = "compact"
    FULL = "full"


class SearchResultFormat(str, Enum):
    """Select the serialization returned by SerpApi and the tool."""

    MARKDOWN = "markdown"
    JSON = "json"


class SearchClient(Protocol):
    """Small client contract accepted by every search-tool factory."""

    def search(self, params: dict[str, Any]) -> ClientResult: ...


class ExtractClient(Protocol):
    """Client contract for extracting a web page."""

    def extract(self, params: dict[str, Any]) -> ClientResult: ...


class AsyncSearchClient(Protocol):
    async def search(self, params: dict[str, Any]) -> ClientResult: ...


class AsyncExtractClient(Protocol):
    async def extract(self, params: dict[str, Any]) -> ClientResult: ...


class _OwnedAsyncClient(AsyncSearchClient, AsyncExtractClient, Protocol):
    async def aclose(self) -> None: ...


_T = TypeVar("_T")


async def _shield_until_done(operation: asyncio.Future[_T], deadline: float | None = None) -> None:
    """Drain through cancellation, up to the optional cleanup deadline."""

    async def wait() -> None:
        timeout = None if deadline is None else deadline - asyncio.get_running_loop().time()
        await asyncio.wait((operation,), timeout=timeout)

    # wait() leaves its input running on cancellation. Unlike shield() on Python
    # 3.14, it also lets us handle late failures before the event loop logs them.
    try:
        await wait()
    except asyncio.CancelledError:
        # AnyIO scopes repeat cancellation at every await. Shield the wait too,
        # without importing AnyIO in applications that don't use it.
        cancel_scope = getattr(sys.modules.get("anyio"), "CancelScope", None)
        with cancel_scope(shield=True) if cancel_scope is not None else nullcontext():
            while not operation.done() and (
                deadline is None or asyncio.get_running_loop().time() < deadline
            ):
                with suppress(asyncio.CancelledError):
                    await wait()
        raise


async def _close_async_client(client: _OwnedAsyncClient) -> None:
    def warn() -> None:
        # Transport errors can contain the key.
        logging.getLogger(__name__).warning("Failed to close the SerpApi async client.")

    async def close(*, retry: bool = False) -> None:
        if retry:
            # Let the SDK's done callback run even with an eager task factory.
            await asyncio.sleep(0)
        try:
            await client.aclose()
        except Exception:
            warn()

    # asyncio.run can cancel both tasks at shutdown. The first retry can still
    # join the SDK's cancelled close task before its done callback clears it.
    caller_cancelled = None
    deadline = asyncio.get_running_loop().time() + _ASYNC_CLOSE_TIMEOUT
    for attempt in range(3):
        closing = asyncio.create_task(close(retry=attempt > 0))
        try:
            await _shield_until_done(closing, deadline)
        except asyncio.CancelledError as exc:
            if caller_cancelled is None:
                caller_cancelled = exc
        if not closing.done():
            closing.cancel()
            warn()
            break
        if not closing.cancelled():
            if caller_cancelled is None:
                return closing.result()
            closing.exception()
            break
    else:
        warn()
    if caller_cancelled is not None:
        try:
            raise caller_cancelled
        finally:
            # Don't retain the client through the exception's own traceback.
            del caller_cancelled


@dataclass
class _AsyncClientEntry:
    """Held by active requests or by the owning loop's idle timer, never by the tool."""

    api_key: str = field(repr=False)
    opening: asyncio.Future[_OwnedAsyncClient] = field(init=False)
    users: int = 0
    retired: bool = False
    idle: asyncio.TimerHandle | None = None
    closing: asyncio.Task[None] | None = None
    closed: bool = False
    tool: ReferenceType[SearchRuntime] = field(init=False, repr=False)
    lifetime: AsyncGenerator[None, None] | None = field(init=False, repr=False)

    async def start(self, runtime: SearchRuntime) -> None:
        entry_ref = ref(self)

        def discarded(_: ReferenceType[SearchRuntime]) -> None:
            # The tool may be collected on another thread during loop shutdown.
            entry = entry_ref()
            if entry is not None:
                with suppress(RuntimeError):
                    entry.opening.get_loop().call_soon_threadsafe(
                        entry.schedule_idle, 0, context=Context()
                    )

        # asyncio.run and loop.shutdown_asyncgens close the generator without a
        # permanent task that would prevent callers from draining all_tasks().
        lifetime = self._lifetime(runtime)
        await anext(lifetime)
        self.lifetime = lifetime
        self.tool = ref(runtime, discarded)

    async def _lifetime(self, runtime: SearchRuntime) -> AsyncGenerator[None, None]:
        # Register the shutdown hook before starting work that needs cleanup.
        self.opening = asyncio.get_running_loop().run_in_executor(
            None, copy_context().run, runtime._new_async_client, self.api_key
        )
        del runtime  # The suspended generator must not keep the tool alive.
        try:
            yield
        finally:
            self.lifetime = None
            self.retired = True
            self.cancel_idle()
            # Disposal may already have started while asyncio.run cancelled calls.
            # Join that close rather than driving the generator from two tasks.
            if self.closing is not None and not self.closing.done():
                await _shield_until_done(self.closing)
            if not self.users and not self.closed:
                await self.close()

    def cancel_idle(self) -> None:
        if self.idle is not None:
            self.idle.cancel()
            self.idle = None

    def schedule_idle(self, delay: float) -> None:
        if not self.retired:
            self.cancel_idle()
            self.idle = self.opening.get_loop().call_later(delay, self.retire, context=Context())

    def retire(self) -> None:
        self.retired = True
        self.cancel_idle()
        if not self.users and self.closing is None and not self.closed:
            loop = self.opening.get_loop()
            self.closing = Context().run(lambda: loop.create_task(self.close()))
            self.closing.add_done_callback(self._recover_unstarted_close, context=Context())

    def _recover_unstarted_close(self, task: asyncio.Task[None]) -> None:
        # Cancellation before the first step skips close()'s finally. Once
        # shutdown has taken the generator, it handles this recovery itself.
        if task.cancelled() and self.closing is task and self.lifetime is not None:
            self.closing = task.get_loop().create_task(self.close())

    def release(self) -> None:
        # Coroutine.close() can enter this path via GeneratorExit, which must not yield.
        self.users -= 1
        if self.users or self.opening.get_loop().is_closed():
            return
        if self.retired or not self.opening.done():
            self.retire()
        else:
            self.schedule_idle(_ASYNC_IDLE_TIMEOUT)

    async def close(self) -> None:
        try:
            if not self.opening.done():
                await _shield_until_done(self.opening)
        finally:
            # The wait drains construction before propagating cancellation.
            await self._dispose()

    async def _dispose(self) -> None:
        try:
            if not self.opening.cancelled() and self.opening.exception() is None:
                await _close_async_client(self.opening.result())
        finally:
            self.closed = True
            self.closing = None
            # Retiring before shutdown must also release the generator's frame.
            if self.lifetime is not None:
                await self.lifetime.aclose()


def _is_async_method(client: object, name: str) -> bool:
    method = getattr(client, name, None)
    if inspect.ismethod(method):
        # partialmethod can bind an async callable through a synchronous shim.
        descriptor = inspect.getattr_static(client, name, None)
        if isinstance(descriptor, partialmethod):
            method = descriptor.func
    # Older autospecced methods use asyncio's coroutine marker.
    is_async = (
        asyncio.iscoroutinefunction if sys.version_info < (3, 13) else inspect.iscoroutinefunction
    )
    seen: dict[int, object] = {}
    # Dynamic proxies can return a fresh object for every __wrapped__ lookup.
    while callable(method) and id(method) not in seen and len(seen) < sys.getrecursionlimit():
        seen[id(method)] = method
        if is_async(method):
            return True
        call = type(method).__call__
        if is_async(call):
            return True
        if isinstance(method, partial):
            method = method.func
        elif isinstance(call, partial):
            method = call.func
        elif isinstance(
            descriptor := inspect.getattr_static(type(method), "__call__"), partialmethod
        ):
            method = descriptor.func
        else:
            method = getattr(method, "__wrapped__", getattr(call, "__wrapped__", None))
    return False


@dataclass(frozen=True)
class ToolDefinition:
    """Provider-neutral callbacks plus the metadata needed by SDK adapters."""

    function: ToolFunction
    name: str
    description: str
    input_schema: dict[str, Any]
    async_function: AsyncToolFunction
    async_only: bool

    def require_sync(self) -> None:
        if self.async_only:
            raise ValueError("This provider requires client=, not just async_client=.")


@dataclass
class SearchRuntime:
    """Merge, validate, execute, and encode one SerpApi request."""

    api_key: str | None = field(default=None, repr=False)
    client: SearchClient | ExtractClient | None = None
    default_params: Mapping[str, Any] | None = None
    timeout: float | None = None
    mode: SearchResultMode | str = SearchResultMode.COMPACT
    response_format: SearchResultFormat | str = SearchResultFormat.MARKDOWN
    result_limit: int | None = _DEFAULT_RESULT_LIMIT
    async_client: AsyncSearchClient | AsyncExtractClient | None = None
    _async_method = "search"
    _async_clients: WeakValueDictionary[int, _AsyncClientEntry] = field(
        init=False, default_factory=WeakValueDictionary, repr=False
    )
    _builtin_clients: Any = field(init=False, default_factory=local, repr=False)
    _builtin_client_lock: Any = field(init=False, default_factory=RLock, repr=False)

    def __post_init__(self) -> None:
        if self.async_client is not None and not _is_async_method(
            self.async_client, self._async_method
        ):
            raise TypeError(f"async_client must implement async def {self._async_method}(params).")
        defaults = dict(self.default_params or {})
        reserved = sorted(_RESERVED_DEFAULT_PARAMS.intersection(defaults))
        if reserved:
            names = ", ".join(reserved)
            raise ValueError(f"default_params cannot set transport-controlled parameters: {names}.")
        self.default_params = defaults
        try:
            self.mode = SearchResultMode(self.mode)
        except ValueError as exc:
            choices = ", ".join(member.value for member in SearchResultMode)
            raise ValueError(f"mode must be one of: {choices}.") from exc
        try:
            self.response_format = SearchResultFormat(self.response_format)
        except ValueError as exc:
            choices = ", ".join(member.value for member in SearchResultFormat)
            raise ValueError(f"response_format must be one of: {choices}.") from exc
        if self.result_limit is not None:
            if isinstance(self.result_limit, bool) or not isinstance(self.result_limit, int):
                raise ValueError("result_limit must be a positive integer or None.")
            if self.result_limit < 1:
                raise ValueError("result_limit must be a positive integer or None.")

    def bind(
        self,
        prepare: Callable[..., dict[str, Any]],
        name: str,
        description: str,
        schema: dict[str, Any],
    ) -> ToolDefinition:
        def invoke(*args: Any, **kwargs: Any) -> str:
            return self._run(prepare(*args, **kwargs))

        async def ainvoke(*args: Any, **kwargs: Any) -> str:
            return await self._arun(prepare(*args, **kwargs))

        # SDKs inspect both the signature and the underlying coroutine function.
        # A __wrapped__ link would expose the synchronous parameter builder instead.
        if inspect.isfunction(prepare):
            prepare.__name__ = prepare.__qualname__ = name
        prepare.__annotations__ = get_type_hints(prepare, include_extras=True)
        signature = inspect.signature(prepare).replace(return_annotation=str)
        for callback in (invoke, ainvoke):
            callback.__name__ = callback.__qualname__ = name
            callback.__doc__ = description
            callback.__annotations__ = {**prepare.__annotations__, "return": str}
            cast(Any, callback).__signature__ = signature
        return ToolDefinition(
            invoke,
            name,
            description,
            schema,
            ainvoke,
            async_only=self.async_client is not None and self.client is None,
        )

    def prepare(
        self,
        *,
        engine: str,
        typed_params: Mapping[str, Any],
        validator: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        params = dict(self.default_params or {})
        for key, value in typed_params.items():
            if value is None:
                params.pop(key, None)
            else:
                params[key] = value
        params["engine"] = engine
        if validator is not None:
            validator(params)
        if self.response_format is SearchResultFormat.MARKDOWN:
            params["output"] = "md"
        return params

    def execute(
        self,
        *,
        engine: str,
        typed_params: Mapping[str, Any],
        validator: Callable[[dict[str, Any]], None] | None = None,
    ) -> str:
        params = self.prepare(engine=engine, typed_params=typed_params, validator=validator)
        return self._run(params)

    def _format_result(self, params: dict[str, Any], result: ClientResult) -> str:
        engine = params["engine"]
        if self.response_format is SearchResultFormat.MARKDOWN:
            if not isinstance(result, str):
                raise TypeError("Search client must return str when response_format='markdown'.")
            return _format_markdown_result(
                result,
                engine=engine,
                mode=cast(SearchResultMode, self.mode),
                result_limit=self.result_limit,
            )
        if not isinstance(result, Mapping):
            raise TypeError("Search client must return a mapping when response_format='json'.")
        plain_result = dict(result)
        plain_result = _limit_result_lists(
            plain_result,
            engine=engine,
            result_limit=self.result_limit,
        )
        if self.mode is SearchResultMode.COMPACT:
            plain_result = _compact_result(plain_result, engine=engine)
        return json.dumps(plain_result, default=str, separators=(",", ":"))

    def _api_key(self) -> str:
        key = self.api_key or env_api_key()
        if not key:
            raise RuntimeError(
                "Set SERPAPI_API_KEY or SERPAPI_KEY, or pass api_key=..., before searching."
            )
        return key

    def _run(self, params: dict[str, Any]) -> str:
        client = self.client
        api_key = None
        if client is None:
            if self.async_client is not None:
                raise ValueError("Use async invocation with async_client= or also provide client=.")
            api_key = self._api_key()
            client = self._builtin_client(api_key)
        extract = params["engine"] == "extract"
        try:
            if extract:
                result = cast(ExtractClient, client).extract(params.copy())
            else:
                result = cast(SearchClient, client).search(params.copy())
        except Exception as exc:
            raise _request_error(exc, api_key, extract) from None
        if inspect.iscoroutine(result):
            result.close()
            raise TypeError("Pass asynchronous clients via async_client= instead of client=.")
        return self._finish(params, result, api_key)

    async def _arun(self, params: dict[str, Any]) -> str:
        client = self.async_client
        extract = params["engine"] == "extract"
        entry = None
        if client is not None:
            # Don't expose exception text from arbitrary client implementations.
            sdk = sys.modules.get("serpapi")
            api_key = (
                getattr(client, "api_key", None) or ""
                if type(client) is getattr(sdk, "AsyncClient", None)
                else None
            )
        else:
            if self.client is not None or sys.version_info < (3, 11):
                return await asyncio.to_thread(self._run, params)
            api_key = self._api_key()
            entry = await self._acquire_async_client(api_key)
            client = entry.opening.result()

        try:
            if extract:
                result = await cast(AsyncExtractClient, client).extract(params.copy())
            else:
                result = await cast(AsyncSearchClient, client).search(params.copy())
        except Exception as exc:
            raise _request_error(exc, api_key, extract) from None
        finally:
            if entry is not None:
                entry.release()
        return await asyncio.to_thread(self._finish, params, result, api_key)

    def _finish(self, params: dict[str, Any], result: ClientResult, api_key: str | None) -> str:
        if (
            params["engine"] == "extract"
            and isinstance(result, Mapping)
            and (error := result.get("error"))
        ):
            message = "The custom client returned an API error."
            if api_key is not None:
                message = _sanitized_provider_error(RuntimeError(str(error)), api_key=api_key)
            raise SerpApiSearchError(f"SerpApi extraction failed: {message}")
        return self._format_result(params, result)

    async def _acquire_async_client(self, api_key: str) -> _AsyncClientEntry:
        loop = asyncio.get_running_loop()
        entry = self._async_clients.get(id(loop))
        if entry is None or entry.retired or entry.api_key != api_key:
            if entry is not None:
                entry.retire()
            entry = _AsyncClientEntry(api_key)
            # start() primes the generator without suspending on the constructor.
            await entry.start(self)
            self._async_clients[id(loop)] = entry
        entry.cancel_idle()
        entry.users += 1
        try:
            if not entry.opening.done():
                # Let this caller cancel without cancelling startup for other
                # callers. The last release hands unfinished startup to close().
                await asyncio.wait((entry.opening,))
            entry.opening.result()
        except BaseException:
            if entry.opening.done() and (
                entry.opening.cancelled() or entry.opening.exception() is not None
            ):
                entry.retire()
            entry.release()
            raise
        return entry

    def _new_async_client(self, api_key: str) -> _OwnedAsyncClient:
        factory = getattr(_serpapi_sdk(), "AsyncClient", None)
        if factory is None:
            raise ImportError('Install the async SDK with: pip install "serpapi[async]>=1.3.0,<2"')
        return factory(**self._client_options(api_key))

    def _client_options(self, api_key: str) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"api_key": api_key}
        if self.timeout is not None:
            kwargs["timeout"] = self.timeout
        return kwargs

    def _builtin_client(self, api_key: str) -> SearchClient | ExtractClient:
        cached = getattr(self._builtin_clients, "entry", None)
        if cached is not None and cached[0] == api_key:
            return cached[1]

        with self._builtin_client_lock:
            serpapi = _serpapi_sdk()
            client_factory = getattr(serpapi, "Client", None)
            if client_factory is None:
                raise RuntimeError("The installed serpapi package does not expose Client.")

            client = cast(
                SearchClient,
                cast(Callable[..., Any], client_factory)(**self._client_options(api_key)),
            )
            self._builtin_clients.entry = (api_key, client)
            return client


def _serpapi_sdk() -> ModuleType:
    try:
        import serpapi
    except ImportError as exc:
        message = "serpapi is required. Install or repair it with `pip install serpapi`."
        raise ImportError(message) from exc
    if not hasattr(serpapi, "Client") and hasattr(serpapi, "SerpApiClient"):
        raise RuntimeError(
            "The legacy google-search-results package is shadowing the supported "
            "serpapi SDK. Uninstall google-search-results and reinstall serpapi."
        )
    return serpapi


def _request_error(exc: Exception, api_key: str | None, extract: bool) -> SerpApiSearchError:
    if api_key is not None:
        message = _sanitized_provider_error(exc, api_key=api_key)
        return SerpApiSearchError(f"SerpApi request failed: {message}")
    operation = "extract" if extract else "search"
    return SerpApiSearchError(f"Custom {operation} client request failed.")


def _sanitized_provider_error(exc: Exception, *, api_key: str | None) -> str:
    message = str(exc)
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            payload = response.json()
        except Exception:
            payload = None
        if isinstance(payload, Mapping):
            provider_error = payload.get("error")
            if isinstance(provider_error, str) and provider_error.strip():
                message = provider_error.strip()
    if api_key:
        for value in (quote_plus(api_key), quote(api_key, safe=""), api_key):
            message = message.replace(value, "[REDACTED]")
    return message


def _format_markdown_result(
    result: str,
    *,
    engine: str,
    mode: SearchResultMode,
    result_limit: int | None,
) -> str:
    if mode is SearchResultMode.FULL and result_limit is None:
        return result

    frontmatter, body = _split_markdown_frontmatter(result)
    parser = mistune.create_markdown(renderer=None, plugins=["table"])
    tokens, state = parser.parse(body)
    if not isinstance(tokens, list):
        raise TypeError("Markdown parser returned an unsupported token stream.")

    transformed, found_compact_section = _transform_markdown_tokens(
        tokens,
        engine=engine,
        compact=mode is SearchResultMode.COMPACT,
        result_limit=result_limit,
    )
    if mode is SearchResultMode.COMPACT and not found_compact_section:
        return body.lstrip("\n")

    rendered = MarkdownRenderer()(transformed, state)
    if mode is SearchResultMode.COMPACT:
        compact = rendered.strip()
        return f"{compact}\n" if compact else ""
    return f"{frontmatter}{rendered}"


def _split_markdown_frontmatter(result: str) -> tuple[str, str]:
    if not result.startswith("---\n"):
        return "", result
    closing = result.find("\n---\n", 4)
    if closing < 0:
        return "", result
    body_start = closing + len("\n---\n")
    return result[:body_start], result[body_start:]


def _transform_markdown_tokens(
    source_tokens: list[dict[str, Any]],
    *,
    engine: str,
    compact: bool,
    result_limit: int | None,
) -> tuple[list[dict[str, Any]], bool]:
    wanted_headings = set(_COMPACT_MARKDOWN_HEADINGS_BY_ENGINE.get(engine, ()))
    limited_headings = _LIMITED_MARKDOWN_HEADINGS_BY_ENGINE.get(engine, frozenset())
    dropped_columns = _COMPACT_MARKDOWN_DROPPED_COLUMNS_BY_ENGINE.get(engine, frozenset())
    transformed: list[dict[str, Any]] = []
    current_heading: str | None = None
    result_table_limited = False
    inside_detail_section = False
    keep = not compact
    found_compact_section = False

    for source_token in source_tokens:
        token = deepcopy(source_token)
        if token.get("type") == "heading":
            heading_level = token.get("attrs", {}).get("level")
            if heading_level == 2:
                current_heading = _markdown_inline_text(token)
                result_table_limited = False
                inside_detail_section = False
                if compact:
                    keep = current_heading in wanted_headings or current_heading == "Error"
                    found_compact_section = found_compact_section or keep
            elif isinstance(heading_level, int) and heading_level > 2:
                inside_detail_section = True
        if not keep:
            continue
        if token.get("type") == "table":
            if (
                result_limit is not None
                and current_heading in limited_headings
                and not result_table_limited
                and not inside_detail_section
            ):
                _limit_markdown_table(token, result_limit=result_limit)
                result_table_limited = True
            if compact and dropped_columns:
                _drop_markdown_table_columns(token, dropped_columns=dropped_columns)
        transformed.append(token)

    return transformed, found_compact_section


def _markdown_inline_text(token: Mapping[str, Any]) -> str:
    raw = token.get("raw")
    if raw is not None:
        return str(raw)
    children = token.get("children", [])
    if not isinstance(children, list):
        return ""
    return "".join(_markdown_inline_text(child) for child in children if isinstance(child, Mapping))


def _limit_markdown_table(token: dict[str, Any], *, result_limit: int) -> None:
    for child in token.get("children", []):
        if child.get("type") == "table_body":
            child["children"] = child.get("children", [])[:result_limit]


def _drop_markdown_table_columns(
    token: dict[str, Any],
    *,
    dropped_columns: frozenset[str],
) -> None:
    children = token.get("children", [])
    head = next(
        (child for child in children if child.get("type") == "table_head"),
        None,
    )
    if head is None:
        return
    dropped_indices = {
        index
        for index, cell in enumerate(head.get("children", []))
        if _markdown_inline_text(cell) in dropped_columns
    }
    if not dropped_indices:
        return
    head["children"] = [
        cell for index, cell in enumerate(head.get("children", [])) if index not in dropped_indices
    ]
    for child in children:
        if child.get("type") != "table_body":
            continue
        for row in child.get("children", []):
            row["children"] = [
                cell
                for index, cell in enumerate(row.get("children", []))
                if index not in dropped_indices
            ]


def _compact_result(
    result: Mapping[str, Any],
    *,
    engine: str,
) -> dict[str, Any]:
    compact = {"error": result["error"]} if "error" in result else {}
    included_result = False
    for key in _COMPACT_RESULT_KEYS_BY_ENGINE.get(engine, ()):
        if key not in result:
            continue
        value = result[key]
        if isinstance(value, list):
            compact[key] = [_compact_result_item(item, engine=engine) for item in value]
        else:
            compact[key] = value
        included_result = True
    if "error" in compact or included_result:
        return compact

    search_information = result.get("search_information")
    if isinstance(search_information, Mapping):
        safe_information = {
            key: search_information[key]
            for key in _SAFE_SEARCH_INFORMATION_KEYS
            if key in search_information
        }
        if safe_information:
            compact["search_information"] = safe_information
    search_metadata = result.get("search_metadata")
    if isinstance(search_metadata, Mapping) and "status" in search_metadata:
        compact["search_metadata"] = {"status": search_metadata["status"]}
    compact["no_results"] = True
    return compact


def _compact_result_item(item: Any, *, engine: str) -> Any:
    if not isinstance(item, Mapping):
        return item

    dropped_keys = _COMPACT_DROPPED_RESULT_KEYS_BY_ENGINE.get(engine, frozenset())
    compact_item = {key: value for key, value in item.items() if key not in dropped_keys}

    if engine == "amazon":
        clean_link = item.get("link_clean")
        if isinstance(clean_link, str) and clean_link:
            compact_item["link"] = clean_link
    elif engine == "google_hotels":
        images = compact_item.get("images")
        if isinstance(images, list):
            compact_item["images"] = images[:1]

    return compact_item


def _limit_result_lists(
    result: Mapping[str, Any],
    *,
    engine: str,
    result_limit: int | None,
) -> dict[str, Any]:
    limited = dict(result)
    if result_limit is None:
        return limited
    for key in _COMPACT_RESULT_KEYS_BY_ENGINE.get(engine, ()):
        value = limited.get(key)
        if isinstance(value, list):
            limited[key] = value[:result_limit]
    return limited


def object_schema(
    properties: Mapping[str, Mapping[str, Any]],
    *,
    required: Iterable[str],
) -> dict[str, Any]:
    """Build the strict object schema shared by explicit-schema adapters."""

    return {
        "type": "object",
        "properties": {name: dict(schema) for name, schema in properties.items()},
        "required": list(required),
        "additionalProperties": False,
    }


def require_nonempty(params: Mapping[str, Any], key: str, *, label: str | None = None) -> str:
    """Return a stripped required string or raise a field-specific error."""

    value = params.get(key)
    field = label or key
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must not be empty.")
    return value.strip()


def require_positive(value: int, *, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field} must be at least 1.")


def require_nonnegative(value: int, *, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be 0 or greater.")


def parse_iso_date(value: str, *, field: str) -> date:
    message = f"{field} must be an ISO date in YYYY-MM-DD format."
    try:
        parsed = date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if parsed.isoformat() != value:
        raise ValueError(message)
    return parsed


def env_api_key() -> str | None:
    return os.getenv("SERPAPI_API_KEY") or os.getenv("SERPAPI_KEY")
