"""Opt-in live research and detail calls; separate from the release smoke tests."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Any

import pytest

import serpapi_search_tools as tools

pytestmark = pytest.mark.live
PROVIDER = os.getenv("SERPAPI_SEARCH_TOOL_REQUIRED_PROVIDER", "function")
FORMATS = ["json", "markdown"]
MODES = ["compact", "full"]


@pytest.fixture(scope="module", autouse=True)
def require_live_key():
    if not (os.getenv("SERPAPI_API_KEY") or os.getenv("SERPAPI_KEY")):
        pytest.skip("Live engine tests require a SerpApi key.")


def _invoke(factory: Callable[..., Any], args: dict[str, Any], **options: Any) -> str:
    tool = factory(provider=PROVIDER, timeout=90, **options)
    if PROVIDER == "function":
        return tool(**args)
    from tests.test_live_adapters import _invoke_native

    return _invoke_native(PROVIDER, tool, args)


def _check_output(
    encoded: str, fmt: str, mode: str, engine: str, section: str, *, limited: bool = True
) -> None:
    if fmt == "json":
        data = json.loads(encoded)
        assert "error" not in data, (engine, sorted(data))
        if section == "text_blocks":
            assert data.get(section) or data.get("markdown") or data.get("reconstructed_markdown")
        else:
            assert data.get(section), (engine, sorted(data))
        if limited:
            assert 1 <= len(data[section]) <= 2, engine
        if mode == "full":
            assert data["search_parameters"]["engine"] == engine
            assert data["search_metadata"]["status"] in {"Success", "Cached"}
        else:
            assert "search_metadata" not in data and "search_parameters" not in data
        return
    assert encoded.startswith("---\n") == (mode == "full")
    assert "## Error" not in encoded and encoded.strip()
    if section == "text_blocks":
        # AI Mode can return prose without a section heading.
        assert len(encoded.split("---\n")[-1].strip()) > 30
        return
    heading = section.replace("_", " ").title()
    assert f"## {heading}" in encoded, (engine, heading)
    if limited:
        from tests.test_live import _markdown_table_row_count

        assert 1 <= _markdown_table_row_count(encoded, heading) <= 2, engine


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("factory", "engine", "query", "section"),
    [
        (tools.scholar_search, "google_scholar", "machine learning", "organic_results"),
        (tools.forums_search, "google_forums", "coffee grinder", "organic_results"),
        (tools.jobs_search, "google_jobs", "software engineer", "jobs_results"),
        (tools.ai_search, "google_ai_mode", "What is Python packaging?", "text_blocks"),
        (tools.youtube_transcript, "youtube_video_transcript", "aircAruvnKk", "transcript"),
    ],
)
def test_live_engine(
    factory: Callable[..., Any], engine: str, query: str, section: str, fmt: str, mode: str
) -> None:
    args: dict[str, Any] = {"query": query}
    options: dict[str, Any] = {"mode": mode, "response_format": fmt}
    if factory is not tools.ai_search:
        options["result_limit"] = 2
    if factory is tools.youtube_transcript:
        args = {"video_id": f"https://youtu.be/{query}", "language_code": "en"}
    elif factory is tools.scholar_search:
        args.update(year_from=2019, year_to=2024)
    elif factory is tools.jobs_search:
        args["location"] = "Austin, TX"
    encoded = _invoke(factory, args, **options)
    _check_output(encoded, fmt, mode, engine, section, limited=factory is not tools.ai_search)
    if factory is tools.youtube_transcript:
        if fmt == "json":
            assert json.loads(encoded)["transcript_truncated"] is True
        else:
            assert "Transcript truncated: showing 2 of " in encoded
    if fmt == "json" and mode == "full":
        params = json.loads(encoded)["search_parameters"]
        if factory is not tools.youtube_transcript:
            assert params["q"] == query
        if factory is tools.scholar_search:
            assert str(params["as_ylo"]) == "2019" and str(params["as_yhi"]) == "2024"
        if factory is tools.youtube_transcript:
            assert params["v"] == query
        if factory is tools.jobs_search:
            assert params["location_requested"] == args["location"]


@pytest.fixture(scope="module")
def products():
    encoded = _invoke(
        tools.shopping_search,
        {"query": "coffee grinder", "engine": "google_shopping"},
        mode="full",
        response_format="json",
        result_limit=5,
    )
    return json.loads(encoded)["shopping_results"]


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("field", ["product_id", "immersive_product_page_token"])
def test_live_product_follow_up(products, field, fmt, mode):
    value = next(str(row[field]) for row in products if row.get(field))
    arg = "page_token" if field == "immersive_product_page_token" else "product_id"
    encoded = _invoke(tools.product_details, {arg: value}, response_format=fmt, mode=mode)
    _check_output(encoded, fmt, mode, "google_product", "product_results", limited=False)
    if arg == "product_id" and fmt == "json" and mode == "full":
        assert json.loads(encoded)["search_parameters"]["offer_view"] is True


@pytest.fixture(scope="module")
def place_id():
    encoded = _invoke(tools.maps_search, {"query": "coffee in Austin, TX"}, response_format="json")
    return next(
        row["place_id"] for row in json.loads(encoded)["local_results"] if row.get("place_id")
    )


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("factory", "engine", "section"),
    [
        (tools.place_details, "google_maps", "place_results"),
        (tools.place_reviews, "google_maps_reviews", "reviews"),
    ],
)
def test_live_place_follow_up(place_id, factory, engine, section, fmt, mode):
    options = (
        {"result_limit": 2, "default_params": {"sort_by": "newestFirst"}}
        if section == "reviews"
        else {}
    )
    encoded = _invoke(factory, {"place_id": place_id}, response_format=fmt, mode=mode, **options)
    _check_output(encoded, fmt, mode, engine, section, limited=section == "reviews")
