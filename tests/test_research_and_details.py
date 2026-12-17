import inspect
import json

import pytest

import serpapi_search_tools as tools
from tests.test_markdown_output import JsonClient, MarkdownClient
from tests.test_query_tools import FailIfCalledClient


@pytest.mark.parametrize(
    ("name", "engine", "args", "native", "section"),
    [
        ("forums_search", "google_forums", {"query": "coffee"}, {"q": "coffee"}, "organic_results"),
        (
            "scholar_search",
            "google_scholar",
            {"query": "x", "year_from": 2015},
            {"q": "x", "as_ylo": 2015},
            "organic_results",
        ),
        (
            "scholar_search",
            "search_index",
            {"query": "x", "year_to": 2025},
            {"q": "x", "type": "publication", "as_yhi": 2025},
            "publication_results",
        ),
        (
            "jobs_search",
            "google_jobs",
            {"query": "x", "location": "Austin"},
            {"q": "x", "location": "Austin"},
            "jobs_results",
        ),
        (
            "jobs_search",
            "indeed_jobs",
            {"query": "x", "location": "Remote"},
            {"q": "x", "l": "Remote"},
            "jobs_results",
        ),
        (
            "jobs_search",
            "glassdoor_jobs",
            {"query": "x", "location": "London"},
            {"q": "x", "location": "London"},
            "jobs_results",
        ),
        ("jobs_search", "upwork_jobs", {"query": "x"}, {"q": "x"}, "organic_results"),
        ("place_details", "google_maps", {"place_id": "X"}, {"place_id": "X"}, "place_results"),
        ("place_details", "yelp_place", {"place_id": "X"}, {"place_id": "X"}, "place_results"),
        (
            "place_details",
            "tripadvisor_place",
            {"place_id": "X"},
            {"place_id": "X"},
            "place_result",
        ),
        ("place_reviews", "google_maps_reviews", {"place_id": "X"}, {"place_id": "X"}, "reviews"),
        ("place_reviews", "yelp_reviews", {"place_id": "X"}, {"place_id": "X"}, "reviews"),
        ("place_reviews", "tripadvisor_reviews", {"place_id": "X"}, {"place_id": "X"}, "reviews"),
        (
            "product_details",
            "google_product",
            {"page_token": "T"},
            {"page_token": "T"},
            "product_results",
        ),
        (
            "product_details",
            "google_product",
            {"product_id": "1"},
            {"product_id": "1"},
            "product_results",
        ),
        (
            "product_details",
            "amazon_product",
            {"product_id": "B000123456"},
            {"asin": "B000123456"},
            "product_results",
        ),
        (
            "product_details",
            "walmart_product",
            {"product_id": "1"},
            {"product_id": "1"},
            "product_result",
        ),
        (
            "product_details",
            "ebay_product",
            {"product_id": "1"},
            {"product_id": "1"},
            "product_results",
        ),
    ],
)
@pytest.mark.parametrize("mode", ["compact", "full"])
@pytest.mark.parametrize("fmt", ["markdown", "json"])
def test_tool_routes_and_preserves_primary_output(name, engine, args, native, section, mode, fmt):
    opts = {} if name == "forums_search" else {"allowed_engines": [engine]}
    many = name.endswith("_search") or name == "place_reviews"
    if many:
        opts["result_limit"] = 1
    if fmt == "markdown":
        heading = section.replace("_", " ").title()
        body = "| Title |\n| --- |\n| first |\n| last |" if many else "first"
        client = MarkdownClient(f"## {heading}\n\n{body}\n\n## Other\n\nextra\n")
    else:
        item = {"title": "first"}
        client = JsonClient({section: [item, {"title": "last"}] if many else item, "extra": True})
    tool = getattr(tools, name)(
        provider="function", client=client, response_format=fmt, mode=mode, **opts
    )
    result = tool(**args)
    expected = {"engine": engine, **native}
    if fmt == "markdown":
        expected["output"] = "md"
    assert client.calls == [expected]
    assert "first" in result and "last" not in result
    assert ("extra" in result) == (mode == "full")
    if opts.get("allowed_engines"):
        assert inspect.signature(tool).parameters["engine"].default.value == engine
        with pytest.raises(ValueError, match="not allowed"):
            tool(**args, engine="other")
        assert len(client.calls) == 1


@pytest.mark.parametrize(
    "engine", ["google_ai_mode", "brave_ai_mode", "bing_copilot", "duck_ai", "google_gemini"]
)
def test_ai_preserves_all_referenced_sources_and_freeform_markdown(engine):
    answer = {"text_blocks": [{"text": "See [12]"}], "references": list(range(13))}
    client = JsonClient(
        {**answer, "markdown": "See [12]", "search_metadata": {"status": "Success"}}
    )
    tool = tools.ai_search(provider="function", client=client, response_format="json")
    assert json.loads(tool(query="explain", engine=engine)) == answer
    assert client.calls == [{"q": "explain", "engine": engine}]
    body = "An answer [1].\n\n## References\n\n[1] https://example.com\n"
    md = tools.ai_search(provider="function", client=MarkdownClient("---\na: b\n---\n" + body))
    assert md(query="explain", engine=engine) == body


@pytest.mark.parametrize(
    ("engine", "field"),
    [("google_ai_mode", "reconstructed_markdown"), ("brave_ai_mode", "markdown")],
)
def test_ai_preserves_markdown_answer_when_structured_blocks_are_missing(engine, field):
    answer = {field: "See [1].", "references": [{"title": "Source"}]}
    client = JsonClient({**answer, "search_metadata": {"status": "Success"}})
    tool = tools.ai_search(provider="function", client=client, response_format="json")
    assert json.loads(tool(query="explain", engine=engine)) == answer


@pytest.mark.parametrize(
    "value",
    [
        "aircAruvnKk",
        "https://youtu.be/aircAruvnKk?t=5",
        "https://www.youtube.com/watch?v=aircAruvnKk&list=123",
        "https://m.youtube.com/shorts/aircAruvnKk",
        "https://youtube.com/embed/aircAruvnKk",
    ],
)
def test_transcript_extracts_id_and_preserves_language_options(value):
    languages = [{"language_code": "es"}, {"language_code": "en", "selected": True}]
    client = JsonClient(
        {"transcript": [{"start_ms": 0}, {"start_ms": 50}], "available_transcripts": languages}
    )
    tool = tools.youtube_transcript(
        provider="function", client=client, result_limit=1, response_format="json"
    )
    result = json.loads(tool(video_id=value, language_code="es"))
    assert client.calls == [
        {"engine": "youtube_video_transcript", "v": "aircAruvnKk", "language_code": "es"}
    ]
    assert result == {"transcript": [{"start_ms": 0}], "available_transcripts": languages}


@pytest.mark.parametrize(
    ("name", "args", "message"),
    [
        ("scholar_search", {"query": "x", "year_from": 2024, "year_to": 2020}, "year"),
        ("scholar_search", {"query": "x", "year_from": True}, "year"),
        ("scholar_search", {"query": "x", "year_to": 99}, "year"),
        ("jobs_search", {"query": "x", "location": " "}, "location"),
        ("jobs_search", {"query": "x", "location": "Paris", "engine": "upwork_jobs"}, "location"),
        ("ai_search", {"query": "é" * 667, "engine": "bing_copilot"}, "4000"),
        ("forums_search", {"query": " "}, "query"),
        (
            "youtube_transcript",
            {"video_id": "https://notyoutube.com/watch?v=aircAruvnKk"},
            "video_id",
        ),
        ("youtube_transcript", {"video_id": "bad"}, "video_id"),
        ("youtube_transcript", {"video_id": "aircAruvnKk", "language_code": " "}, "language_code"),
        ("product_details", {}, "product_id"),
        ("product_details", {"product_id": "1", "page_token": "t"}, "page_token"),
        ("product_details", {"page_token": "x", "engine": "ebay_product"}, "page_token"),
        ("place_details", {"place_id": ""}, "place_id"),
        ("place_reviews", {"place_id": " "}, "place_id"),
    ],
)
def test_invalid_arguments_do_not_charge_a_search(name, args, message):
    tool = getattr(tools, name)(provider="function", client=FailIfCalledClient())
    with pytest.raises(ValueError, match=message):
        tool(**args)


@pytest.mark.parametrize(
    ("factory", "engine", "filters", "args", "message"),
    [
        (tools.scholar_search, "google_scholar", {"cluster": "1"}, {"query": "x"}, "cluster"),
        (tools.jobs_search, "google_jobs", {"uule": "X"}, {"query": "x", "location": "LA"}, "uule"),
        (
            tools.product_details,
            "google_product",
            {"page_token": "T"},
            {"product_id": "1"},
            "identifiers",
        ),
        (tools.place_details, "google_maps", {"q": "x"}, {"place_id": "X"}, "place_id"),
        (
            tools.place_reviews,
            "google_maps_reviews",
            {"data_id": "D"},
            {"place_id": "X"},
            "data_id",
        ),
        (
            tools.place_reviews,
            "google_maps_reviews",
            {"topic_id": "T", "query": "x"},
            {"place_id": "X"},
            "topic_id",
        ),
    ],
)
def test_conflicting_engine_filters_fail_before_search(factory, engine, filters, args, message):
    tool = factory(
        provider="function", client=FailIfCalledClient(), engine_params={engine: filters}
    )
    with pytest.raises(ValueError, match=message):
        tool(**args, engine=engine)


def test_scholar_checks_merged_year_bounds_and_keeps_server_filters():
    client = JsonClient({"organic_results": [{"title": "research"}]})
    tool = tools.scholar_search(
        provider="function",
        client=client,
        response_format="json",
        engine_params={"google_scholar": {"as_ylo": 2021}},
    )
    with pytest.raises(ValueError, match="year"):
        tool(query="coffee", year_to=2020)
    tool(query="coffee", year_to=2023)
    assert client.calls == [
        {"engine": "google_scholar", "q": "coffee", "as_ylo": 2021, "as_yhi": 2023}
    ]
