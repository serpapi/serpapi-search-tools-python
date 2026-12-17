"""Opt-in extended engine matrix; run separately from the release smoke tests."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Any

import pytest
import serpapi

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
    # Exercise explicit selection and restricted defaults through each native SDK.
    if "engine" in args and options.get("mode") == "full":
        args = args.copy()
        engine = args.pop("engine")
        options.update(allowed_engines=[engine], default_engine=engine)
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
        assert "error" not in data and data.get(section), (engine, sorted(data))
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
        # Some AI engines return prose without a section heading.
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
        *[
            (tools.web_search, e, "Python packaging", "organic_results")
            for e in ("brave", "search_index", "duckduckgo_light", "startpage")
        ],
        *[
            (tools.news_search, e, "technology", "news_results")
            for e in ("google_news_light", "brave_news", "duckduckgo_news")
        ],
        (tools.news_search, "bing_news", "technology", "organic_results"),
        *[
            (tools.images_search, e, "latte art", "images_results")
            for e in ("google_images_light", "bing_images", "brave_images", "duckduckgo_images")
        ],
        *[
            (tools.videos_search, e, "latte art", "video_results")
            for e in ("google_videos", "google_videos_light", "bing_videos", "brave_videos")
        ],
        *[
            (tools.shopping_search, e, "coffee grinder", "shopping_results")
            for e in ("google_shopping_light", "bing_shopping", "duckduckgo_shopping")
        ],
        *[
            (tools.shopping_search, e, "coffee grinder", "organic_results")
            for e in ("target", "best_buy")
        ],
        (tools.scholar_search, "google_scholar", "machine learning", "organic_results"),
        (tools.scholar_search, "search_index", "machine learning", "publication_results"),
        (tools.forums_search, "google_forums", "coffee grinder", "organic_results"),
        *[
            (tools.jobs_search, e, "software engineer", "jobs_results")
            for e in ("google_jobs", "indeed_jobs", "glassdoor_jobs")
        ],
        (tools.jobs_search, "upwork_jobs", "python", "organic_results"),
        *[
            (tools.ai_search, e.value, "What is Python packaging?", "text_blocks")
            for e in tools.AISearchEngine
        ],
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
    elif factory is not tools.forums_search:
        args["engine"] = engine
    if factory is tools.scholar_search:
        args.update(year_from=2019, year_to=2024)
    if factory is tools.jobs_search and engine != "upwork_jobs":
        args["location"] = "Austin, TX"
    if engine == "brave":
        options["engine_params"] = {"brave": {"country": "us"}}
    encoded = _invoke(factory, args, **options)
    _check_output(encoded, fmt, mode, engine, section, limited=factory is not tools.ai_search)
    if fmt == "json" and mode == "full":
        params = json.loads(encoded)["search_parameters"]
        if factory is not tools.youtube_transcript:
            assert params["q"] == query
        if factory is tools.scholar_search:
            assert str(params["as_ylo"]) == "2019" and str(params["as_yhi"]) == "2024"
            if engine == "search_index":
                assert params["type"] == "publication"
        if factory is tools.youtube_transcript:
            assert params["v"] == query
        if factory is tools.jobs_search and engine != "upwork_jobs":
            assert (
                params["l" if engine == "indeed_jobs" else "location_requested"] == args["location"]
            )


@pytest.fixture(scope="module")
def listings():
    sources: dict[str, list[dict[str, Any]]] = {}

    def get(source: str) -> list[dict[str, Any]]:
        if source not in sources:
            if source == "google_maps":
                encoded = _invoke(
                    tools.maps_search, {"query": "coffee in Austin, TX"}, response_format="json"
                )
                sources[source] = json.loads(encoded)["local_results"]
            elif source in {"yelp", "tripadvisor"}:
                client = serpapi.Client(
                    api_key=os.getenv("SERPAPI_API_KEY") or os.getenv("SERPAPI_KEY"), timeout=90
                )
                if source == "yelp":
                    response = client.search(
                        {"engine": source, "find_desc": "coffee", "find_loc": "Austin, TX"}
                    )
                    sources[source] = response["organic_results"]
                else:
                    response = client.search({"engine": source, "q": "Eiffel Tower"})
                    sources[source] = response["places"]
            else:
                encoded = _invoke(
                    tools.shopping_search,
                    {"query": "coffee grinder", "engine": source},
                    response_format="json",
                    result_limit=5,
                )
                key = "shopping_results" if source == "google_shopping" else "organic_results"
                sources[source] = json.loads(encoded)[key]
        return sources[source]

    return get


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("source", "engine", "field", "section"),
    [
        ("google_shopping", "google_product", "product_id", "product_results"),
        ("google_shopping", "google_product", "immersive_product_page_token", "product_results"),
        ("amazon", "amazon_product", "asin", "product_results"),
        ("walmart", "walmart_product", "product_id", "product_result"),
        ("ebay", "ebay_product", "product_id", "product_results"),
    ],
)
def test_live_product_follow_up(listings, source, engine, field, section, fmt, mode):
    value = next(str(row[field]) for row in listings(source) if row.get(field))
    arg = "page_token" if field == "immersive_product_page_token" else "product_id"
    encoded = _invoke(
        tools.product_details, {"engine": engine, arg: value}, response_format=fmt, mode=mode
    )
    _check_output(encoded, fmt, mode, engine, section, limited=False)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("source", "engine", "section"),
    [
        ("google_maps", "google_maps", "place_results"),
        ("yelp", "yelp_place", "place_results"),
        ("tripadvisor", "tripadvisor_place", "place_result"),
        ("google_maps", "google_maps_reviews", "reviews"),
        ("yelp", "yelp_reviews", "reviews"),
        ("tripadvisor", "tripadvisor_reviews", "reviews"),
    ],
)
def test_live_place_follow_up(listings, source, engine, section, fmt, mode):
    item = listings(source)[0]
    identifier = item["place_ids"][0] if source == "yelp" else item["place_id"]
    args = {"place_id": str(identifier), "engine": engine}
    if section == "reviews":
        encoded = _invoke(tools.place_reviews, args, response_format=fmt, mode=mode, result_limit=2)
    else:
        encoded = _invoke(tools.place_details, args, response_format=fmt, mode=mode)
    _check_output(encoded, fmt, mode, engine, section, limited=section == "reviews")
