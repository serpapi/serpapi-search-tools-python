from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from enum import Enum
from typing import Any
from urllib.parse import parse_qs, urlsplit

from serpapi_search_tools._adapters import as_provider_tool
from serpapi_search_tools._query_tools import (
    EngineSelection,
    _fixed_query_factory,
    _multi_engine_query_definition,
)
from serpapi_search_tools._shared import (
    ProviderName,
    SearchClient,
    SearchResultFormat,
    SearchResultMode,
    SearchRuntime,
    ToolDefinition,
    object_schema,
    require_nonempty,
)


class ScholarSearchEngine(str, Enum):
    """Publication indexes supported by :func:`scholar_search`."""

    GOOGLE_SCHOLAR = "google_scholar"
    SEARCH_INDEX = "search_index"


class JobsSearchEngine(str, Enum):
    """Listing sources supported by :func:`jobs_search`."""

    GOOGLE_JOBS = "google_jobs"
    INDEED_JOBS = "indeed_jobs"
    GLASSDOOR_JOBS = "glassdoor_jobs"
    UPWORK_JOBS = "upwork_jobs"


class AISearchEngine(str, Enum):
    """Single-turn answer sources supported by :func:`ai_search`."""

    GOOGLE_AI_MODE = "google_ai_mode"
    BRAVE_AI_MODE = "brave_ai_mode"
    BING_COPILOT = "bing_copilot"
    DUCK_AI = "duck_ai"
    GOOGLE_GEMINI = "google_gemini"


def _validate_years(params: Mapping[str, Any]) -> None:
    lower, upper = params.get("as_ylo"), params.get("as_yhi")
    for value in (lower, upper):
        if value is not None and (not isinstance(value, int) or not 1000 <= value <= 9999):
            raise ValueError("Publication years must be four-digit integers.")
    if lower is not None and upper is not None and lower > upper:
        raise ValueError("year_from must not be after year_to.")


def scholar_search(
    *,
    provider: ProviderName | str = "auto",
    allowed_engines: Iterable[ScholarSearchEngine | str] | ScholarSearchEngine | str | None = None,
    default_engine: ScholarSearchEngine | str | None = None,
    engine_params: Mapping[str, Mapping[str, Any]] | None = None,
    include_examples: bool = True,
    api_key: str | None = None,
    client: SearchClient | None = None,
    default_params: Mapping[str, Any] | None = None,
    timeout: float | None = None,
    mode: SearchResultMode | str = SearchResultMode.COMPACT,
    response_format: SearchResultFormat | str = SearchResultFormat.MARKDOWN,
    result_limit: int | None = 10,
    name: str = "scholar_search",
) -> Any:
    """Search academic publications with optional inclusive year bounds.

    The agent supplies ``query``, optionally ``year_from``, ``year_to`` and
    ``engine``. Google Scholar is the default. Search Index uses its publication corpus.
    """
    runtime = SearchRuntime(
        api_key=api_key,
        client=client,
        default_params=default_params,
        engine_params=engine_params,
        timeout=timeout,
        mode=mode,
        response_format=response_format,
        result_limit=result_limit,
    )
    engines = EngineSelection(
        name, ScholarSearchEngine, allowed_engines, default_engine, "google_scholar", runtime
    )

    def search(
        query: str,
        year_from: int | None = None,
        year_to: int | None = None,
        engine: str | Enum = engines.default,
    ) -> str:
        source = engines.resolve(engine)
        args: dict[str, Any] = {"q": require_nonempty({"query": query}, "query")}
        if source == "search_index":
            args["type"] = "publication"
        if year_from is not None:
            args["as_ylo"] = year_from
        if year_to is not None:
            args["as_yhi"] = year_to

        def validate(params: dict[str, Any]) -> None:
            _validate_years(params)
            if source == "google_scholar" and "cluster" in params:
                raise ValueError("Google Scholar cluster cannot be combined with query.")

        return runtime.execute(engine=source, typed_params=args, validator=validate)

    search.__annotations__["engine"] = engines.annotation
    year = {"type": "integer", "minimum": 1000, "maximum": 9999}
    schema = object_schema(
        {
            "query": {"type": "string", "description": "Research topic, paper title or author."},
            "year_from": {**year, "description": "Earliest publication year, inclusive."},
            "year_to": {**year, "description": "Latest publication year, inclusive."},
            "engine": engines.schema,
        },
        required=["query"],
    )
    description = "Find scholarly publications, sources and citation information where available."
    if include_examples:
        description += " Example: query='battery recycling', year_from=2020."
    return as_provider_tool(ToolDefinition(search, name, description, schema), provider)


def jobs_search(
    *,
    provider: ProviderName | str = "auto",
    allowed_engines: Iterable[JobsSearchEngine | str] | JobsSearchEngine | str | None = None,
    default_engine: JobsSearchEngine | str | None = None,
    engine_params: Mapping[str, Mapping[str, Any]] | None = None,
    include_examples: bool = True,
    api_key: str | None = None,
    client: SearchClient | None = None,
    default_params: Mapping[str, Any] | None = None,
    timeout: float | None = None,
    mode: SearchResultMode | str = SearchResultMode.COMPACT,
    response_format: SearchResultFormat | str = SearchResultFormat.MARKDOWN,
    result_limit: int | None = 10,
    name: str = "jobs_search",
) -> Any:
    """Search job listings by query, optional location and source.

    Google Jobs is the default. Indeed locations must be in the US. Upwork
    distinguishes client and freelancer locations; set those in ``engine_params``.
    """
    runtime = SearchRuntime(
        api_key=api_key,
        client=client,
        default_params=default_params,
        engine_params=engine_params,
        timeout=timeout,
        mode=mode,
        response_format=response_format,
        result_limit=result_limit,
    )
    engines = EngineSelection(
        name, JobsSearchEngine, allowed_engines, default_engine, "google_jobs", runtime
    )

    def search(
        query: str, location: str | None = None, engine: str | Enum = engines.default
    ) -> str:
        source = engines.resolve(engine)
        args = {"q": require_nonempty({"query": query}, "query")}
        if location is not None:
            field = "l" if source == "indeed_jobs" else "location"
            args[field] = require_nonempty({"location": location}, "location")

        def validate(params: dict[str, Any]) -> None:
            if source == "upwork_jobs" and "location" in params:
                raise ValueError("Upwork has no single job location; omit location.")
            if source == "google_jobs" and {"location", "uule"}.issubset(params):
                raise ValueError("Google Jobs location and uule cannot be combined.")

        return runtime.execute(engine=source, typed_params=args, validator=validate)

    search.__annotations__["engine"] = engines.annotation
    schema = object_schema(
        {
            "query": {"type": "string", "description": "Job title, company or skills."},
            "location": {"type": "string", "description": "US only for Indeed. Omit for Upwork."},
            "engine": engines.schema,
        },
        required=["query"],
    )
    description = "Search job listings and freelance projects. Omit location for Upwork."
    if include_examples:
        description += " Example: query='Python developer'."
    return as_provider_tool(ToolDefinition(search, name, description, schema), provider)


def ai_search(
    *,
    provider: ProviderName | str = "auto",
    allowed_engines: Iterable[AISearchEngine | str] | AISearchEngine | str | None = None,
    default_engine: AISearchEngine | str | None = None,
    engine_params: Mapping[str, Mapping[str, Any]] | None = None,
    include_examples: bool = True,
    api_key: str | None = None,
    client: SearchClient | None = None,
    default_params: Mapping[str, Any] | None = None,
    timeout: float | None = None,
    mode: SearchResultMode | str = SearchResultMode.COMPACT,
    response_format: SearchResultFormat | str = SearchResultFormat.MARKDOWN,
    name: str = "ai_search",
) -> Any:
    """Get one AI-generated answer and its available references, without splitting citations."""
    definition = _multi_engine_query_definition(
        name=name,
        description="Inspect an AI answer and any cited sources. Verify claims independently.",
        catalog=AISearchEngine,
        allowed_engines=allowed_engines,
        default_engine=default_engine,
        preferred_engine="google_ai_mode",
        include_examples=include_examples,
        runtime=SearchRuntime(
            api_key=api_key,
            client=client,
            default_params=default_params,
            engine_params=engine_params,
            timeout=timeout,
            mode=mode,
            response_format=response_format,
            result_limit=None,
        ),
    )
    return as_provider_tool(definition, provider)


def forums_search(
    *,
    provider: ProviderName | str = "auto",
    include_examples: bool = True,
    api_key: str | None = None,
    client: SearchClient | None = None,
    default_params: Mapping[str, Any] | None = None,
    timeout: float | None = None,
    mode: SearchResultMode | str = SearchResultMode.COMPACT,
    response_format: SearchResultFormat | str = SearchResultFormat.MARKDOWN,
    result_limit: int | None = 10,
    name: str = "forums_search",
) -> Any:
    """Find discussions and firsthand experiences with Google Forums."""
    return _fixed_query_factory(
        provider=provider,
        engine="google_forums",
        query_param="q",
        name=name,
        description="Search community discussions for firsthand reports and troubleshooting.",
        include_examples=include_examples,
        api_key=api_key,
        client=client,
        default_params=default_params,
        timeout=timeout,
        mode=mode,
        response_format=response_format,
        result_limit=result_limit,
    )


def _video_id(value: str) -> str:
    value = require_nonempty({"video_id": value}, "video_id")
    parsed = urlsplit(value)
    parts = parsed.path.strip("/").split("/")
    if parsed.scheme in {"http", "https"}:
        if parsed.hostname == "youtu.be" and len(parts) == 1:
            value = parts[0]
        elif parsed.hostname in {
            "youtube.com",
            "www.youtube.com",
            "m.youtube.com",
            "music.youtube.com",
        }:
            if parts == ["watch"]:
                value = parse_qs(parsed.query).get("v", [""])[0]
            elif len(parts) == 2 and parts[0] in {"shorts", "embed", "live"}:
                value = parts[1]
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", value):
        raise ValueError("video_id must be an 11-character YouTube video ID or YouTube video URL.")
    return value


def youtube_transcript(
    *,
    provider: ProviderName | str = "auto",
    include_examples: bool = True,
    api_key: str | None = None,
    client: SearchClient | None = None,
    default_params: Mapping[str, Any] | None = None,
    timeout: float | None = None,
    mode: SearchResultMode | str = SearchResultMode.COMPACT,
    response_format: SearchResultFormat | str = SearchResultFormat.MARKDOWN,
    result_limit: int | None = None,
    name: str = "youtube_transcript",
) -> Any:
    """Read timestamped transcript segments by YouTube ID or URL and optional language code.

    ``result_limit`` caps transcript segments, not language choices. By default
    the whole transcript is returned. YouTube may fall back to another language.
    """
    runtime = SearchRuntime(
        api_key=api_key,
        client=client,
        default_params=default_params,
        timeout=timeout,
        mode=mode,
        response_format=response_format,
        result_limit=result_limit,
    )

    def transcript(video_id: str, language_code: str | None = None) -> str:
        params = {"v": _video_id(video_id)}
        if language_code is not None:
            params["language_code"] = require_nonempty(
                {"language_code": language_code}, "language_code"
            )
        return runtime.execute(engine="youtube_video_transcript", typed_params=params)

    schema = object_schema(
        {
            "video_id": {"type": "string", "description": "YouTube video ID or video URL."},
            "language_code": {
                "type": "string",
                "description": "Preferred transcript language, e.g. en or es-ES.",
            },
        },
        required=["video_id"],
    )
    description = "Read a YouTube video's timestamped transcript when available."
    if include_examples:
        description += " Example: video_id='aircAruvnKk', language_code='en'."
    return as_provider_tool(ToolDefinition(transcript, name, description, schema), provider)
