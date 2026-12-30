from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import parse_qs, urlsplit

from serpapi_search_tools._adapters import as_provider_tool
from serpapi_search_tools._query_tools import _fixed_query_factory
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


def _validate_location(params: Mapping[str, Any]) -> None:
    if {"location", "uule"}.issubset(params):
        raise ValueError("Google location and uule cannot be combined.")


def _validate_scholar(params: Mapping[str, Any]) -> None:
    if "cluster" in params:
        raise ValueError("Google Scholar cluster cannot be combined with query.")
    lower, upper = params.get("as_ylo"), params.get("as_yhi")
    for value in (lower, upper):
        if value is not None and (not isinstance(value, int) or not 1000 <= value <= 9999):
            raise ValueError("Publication years must be four-digit integers.")
    if lower is not None and upper is not None and lower > upper:
        raise ValueError("year_from must not be after year_to.")


def scholar_search(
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
    name: str = "scholar_search",
) -> Any:
    """Search Google Scholar by query and optional inclusive year_from and year_to bounds."""
    runtime = SearchRuntime(
        api_key=api_key,
        client=client,
        default_params=default_params,
        timeout=timeout,
        mode=mode,
        response_format=response_format,
        result_limit=result_limit,
    )

    def search(
        query: str,
        year_from: int | None = None,
        year_to: int | None = None,
    ) -> str:
        args: dict[str, Any] = {"q": require_nonempty({"query": query}, "query")}
        if year_from is not None:
            args["as_ylo"] = year_from
        if year_to is not None:
            args["as_yhi"] = year_to

        return runtime.execute(
            engine="google_scholar", typed_params=args, validator=_validate_scholar
        )

    year = {"type": "integer", "minimum": 1000, "maximum": 9999}
    schema = object_schema(
        {
            "query": {"type": "string", "description": "Research topic, paper title or author."},
            "year_from": {**year, "description": "Earliest publication year, inclusive."},
            "year_to": {**year, "description": "Latest publication year, inclusive."},
        },
        required=["query"],
    )
    description = "Find publications and citation information on Google Scholar."
    if include_examples:
        description += " Example: query='battery recycling', year_from=2020."
    return as_provider_tool(ToolDefinition(search, name, description, schema), provider)


def jobs_search(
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
    name: str = "jobs_search",
) -> Any:
    """Search Google Jobs by query and optional search location."""
    runtime = SearchRuntime(
        api_key=api_key,
        client=client,
        default_params=default_params,
        timeout=timeout,
        mode=mode,
        response_format=response_format,
        result_limit=result_limit,
    )

    def search(query: str, location: str | None = None) -> str:
        args = {"q": require_nonempty({"query": query}, "query")}
        if location is not None:
            args["location"] = require_nonempty({"location": location}, "location")
        return runtime.execute(
            engine="google_jobs", typed_params=args, validator=_validate_location
        )

    schema = object_schema(
        {
            "query": {"type": "string", "description": "Job title, company or skills."},
            "location": {"type": "string", "description": "Search origin, e.g. Austin, TX."},
        },
        required=["query"],
    )
    description = "Find job listings on Google Jobs, optionally near a location."
    if include_examples:
        description += " Example: query='Python developer'."
    return as_provider_tool(ToolDefinition(search, name, description, schema), provider)


def ai_search(
    *,
    provider: ProviderName | str = "auto",
    include_examples: bool = True,
    api_key: str | None = None,
    client: SearchClient | None = None,
    default_params: Mapping[str, Any] | None = None,
    timeout: float | None = None,
    mode: SearchResultMode | str = SearchResultMode.COMPACT,
    response_format: SearchResultFormat | str = SearchResultFormat.MARKDOWN,
    name: str = "ai_search",
) -> Any:
    """Get a Google AI Mode answer and its references without splitting citations."""
    return _fixed_query_factory(
        provider=provider,
        engine="google_ai_mode",
        query_param="q",
        name=name,
        description="Get a Google AI Mode answer and sources. Verify claims independently.",
        include_examples=include_examples,
        api_key=api_key,
        client=client,
        default_params=default_params,
        timeout=timeout,
        mode=mode,
        response_format=response_format,
        result_limit=None,
        validator=_validate_location,
    )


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
        validator=_validate_location,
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
        elif parsed.hostname in {"youtube-nocookie.com", "www.youtube-nocookie.com"}:
            if len(parts) == 2 and parts[0] == "embed":
                value = parts[1]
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
    result_limit: int | None = 200,
    name: str = "youtube_transcript",
) -> Any:
    """Read timestamped transcript segments by YouTube ID or URL and optional language code.

    The default returns up to 200 segments, without limiting language choices.
    A notice indicates when segments were omitted. Set ``result_limit=None``
    for all segments. YouTube may fall back to another language.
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
    if result_limit is not None:
        description += f" Segment limit: {result_limit}. Truncated results are marked."
    if include_examples:
        description += " Example: video_id='aircAruvnKk', language_code='en'."
    return as_provider_tool(ToolDefinition(transcript, name, description, schema), provider)
