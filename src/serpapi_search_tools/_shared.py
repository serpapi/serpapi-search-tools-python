from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from threading import RLock, local
from typing import Any, Protocol, TypeAlias, cast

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
_RESERVED_DEFAULT_PARAMS = frozenset({"api_key", "async", "engine", "output"})
_DEFAULT_RESULT_LIMIT = 10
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
_AI_ENGINES = {"google_ai_mode", "brave_ai_mode", "bing_copilot", "duck_ai", "google_gemini"}
_COMPACT_RESULT_KEYS_BY_ENGINE: Mapping[str, tuple[str, ...]] = {
    **dict.fromkeys(_AI_ENGINES, ("text_blocks", "references")),
    "google_scholar": ("organic_results",),
    "google_forums": ("organic_results",),
    "google_jobs": ("jobs_results",),
    "indeed_jobs": ("jobs_results",),
    "glassdoor_jobs": ("jobs_results",),
    "upwork_jobs": ("organic_results",),
    "youtube_video_transcript": ("transcript", "available_transcripts"),
    "google_product": ("product_results",),
    "amazon_product": ("product_results", "purchase_options", "product_details"),
    "walmart_product": ("product_result", "reviews_results"),
    "ebay_product": ("product_results", "seller_results"),
    "yelp_place": ("place_results",),
    "tripadvisor_place": ("place_result",),
    "google_maps_reviews": ("reviews",),
    "yelp_reviews": ("reviews",),
    "tripadvisor_reviews": ("reviews",),
    "google": ("answer_box", "knowledge_graph", "ai_overview", "organic_results"),
    "google_light": _GOOGLE_LIGHT_RESULT_KEYS,
    "bing": ("answer_box", "knowledge_graph", "copilot_answer", "organic_results"),
    "yahoo": ("answer_box", "knowledge_graph", "organic_results"),
    "duckduckgo": ("knowledge_graph", "organic_results"),
    "duckduckgo_light": ("organic_results",),
    "startpage": ("organic_results",),
    "brave": ("organic_results", "related_questions"),
    "search_index": ("organic_results", "publication_results"),
    "google_news": ("news_results",),
    "google_news_light": ("news_results", "top_stories"),
    "bing_news": ("organic_results",),
    "brave_news": ("news_results",),
    "duckduckgo_news": ("news_results",),
    "google_maps": ("local_results", "place_results"),
    "google_images": ("images_results",),
    "google_images_light": ("images_results",),
    "bing_images": ("images_results",),
    "brave_images": ("images_results",),
    "duckduckgo_images": ("images_results",),
    "google_shopping": ("shopping_results",),
    "google_shopping_light": ("shopping_results", "categorized_shopping_results"),
    "bing_shopping": ("shopping_results",),
    "duckduckgo_shopping": ("shopping_results",),
    "target": ("organic_results",),
    "best_buy": ("organic_results",),
    "amazon": ("organic_results",),
    "walmart": ("organic_results",),
    "ebay": ("organic_results",),
    "google_videos": ("video_results",),
    "google_videos_light": ("video_results",),
    "bing_videos": ("video_results", "shorts_results"),
    "brave_videos": ("video_results",),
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
_SINGLE_RESULT_HEADINGS = {
    "Answer Box",
    "Knowledge Graph",
    "AI Overview",
    "Copilot Answer",
    "Place Results",
    "Available Transcripts",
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

    def search(self, params: dict[str, Any]) -> Mapping[str, Any] | str: ...


class ExtractClient(Protocol):
    """Client contract for extracting a web page."""

    def extract(self, params: dict[str, Any]) -> Mapping[str, Any] | str: ...


@dataclass(frozen=True)
class ToolDefinition:
    """Provider-neutral callable plus the metadata needed by SDK adapters."""

    function: ToolFunction
    name: str
    description: str
    input_schema: dict[str, Any]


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
    engine_params: Mapping[str, Mapping[str, Any]] | None = None
    _builtin_clients: Any = field(init=False, default_factory=local, repr=False)
    _builtin_client_lock: Any = field(init=False, default_factory=RLock, repr=False)

    def __post_init__(self) -> None:
        self.default_params = _copy_defaults(self.default_params or {}, "default_params")
        self.engine_params = {
            engine: _copy_defaults(params, f"engine_params[{engine!r}]")
            for engine, params in (self.engine_params or {}).items()
        }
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

    def execute(
        self,
        *,
        engine: str,
        typed_params: Mapping[str, Any],
        validator: Callable[[dict[str, Any]], None] | None = None,
    ) -> str:
        params = dict(self.default_params or {})
        if self.engine_params:
            params.update(self.engine_params.get(engine, {}))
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

        result = self._request(params)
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

    def _request(self, params: dict[str, Any], *, extract: bool = False) -> Mapping[str, Any] | str:
        client = self.client
        api_key = None
        if client is None:
            api_key = self.api_key or env_api_key()
            if not api_key:
                raise RuntimeError(
                    "Set SERPAPI_API_KEY or SERPAPI_KEY, or pass api_key=..., before searching."
                )
            client = self._builtin_client(api_key)
        try:
            if not extract:
                return cast(SearchClient, client).search(params)
            result = cast(ExtractClient, client).extract(params)
        except Exception as exc:
            if api_key is not None:
                message = _sanitized_provider_error(exc, api_key=api_key)
                raise SerpApiSearchError(f"SerpApi request failed: {message}") from None
            operation = "extract" if extract else "search"
            raise SerpApiSearchError(f"Custom {operation} client request failed.") from None

        if isinstance(result, Mapping) and (error := result.get("error")):
            message = "The custom client returned an API error."
            if api_key is not None:
                message = _sanitized_provider_error(RuntimeError(str(error)), api_key=api_key)
            raise SerpApiSearchError(f"SerpApi extraction failed: {message}")
        return result

    def _builtin_client(self, api_key: str) -> SearchClient | ExtractClient:
        cached = getattr(self._builtin_clients, "entry", None)
        if cached is not None and cached[0] == api_key:
            return cached[1]

        with self._builtin_client_lock:
            try:
                import serpapi
            except ImportError as exc:
                message = "serpapi is required. Install or repair it with `pip install serpapi`."
                raise ImportError(message) from exc

            client_factory = getattr(serpapi, "Client", None)
            if client_factory is None:
                if getattr(serpapi, "SerpApiClient", None) is not None:
                    raise RuntimeError(
                        "The legacy google-search-results package is shadowing the supported "
                        "serpapi SDK. Uninstall google-search-results and reinstall serpapi."
                    )
                raise RuntimeError("The installed serpapi package does not expose Client.")

            kwargs: dict[str, Any] = {"api_key": api_key}
            if self.timeout is not None:
                kwargs["timeout"] = self.timeout
            client = cast(
                SearchClient,
                cast(Callable[..., Any], client_factory)(**kwargs),
            )
            self._builtin_clients.entry = (api_key, client)
            return client


def _copy_defaults(params: Mapping[str, Any], label: str) -> dict[str, Any]:
    reserved = sorted(_RESERVED_DEFAULT_PARAMS.intersection(params))
    if reserved:
        names = ", ".join(reserved)
        raise ValueError(f"{label} cannot set transport-controlled parameters: {names}.")
    return dict(params)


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
        message = message.replace(api_key, "[REDACTED]")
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
    # AI answers can be free-form Markdown followed by a references section.
    if engine in _AI_ENGINES:
        return body.lstrip("\n")
    if engine == "ebay":
        # A literal newline in a shipping cell otherwise ends the table early,
        # leaving subsequent listings outside the row limit.
        body = re.sub(r"(?m)^(\|[^\n]*[^|\s])[ \t]*\n(?=[^|\n].*\|[ \t]*$)", r"\1 ", body)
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
    wanted_headings = {
        "AI Overview" if key == "ai_overview" else key.replace("_", " ").title()
        for key in _COMPACT_RESULT_KEYS_BY_ENGINE.get(engine, ())
    }
    limited_headings = wanted_headings - _SINGLE_RESULT_HEADINGS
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
    if engine in _AI_ENGINES and not result.get("text_blocks"):
        for field in ("markdown", "reconstructed_markdown"):
            if result.get(field):
                compact[field] = result[field]
                break
    for key in _COMPACT_RESULT_KEYS_BY_ENGINE.get(engine, ()):
        if key not in result:
            continue
        value = result[key]
        if isinstance(value, list):
            compact[key] = [_compact_result_item(item, engine=engine) for item in value]
        else:
            compact[key] = value
    if compact:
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
        if isinstance(value, list) and key != "available_transcripts":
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
