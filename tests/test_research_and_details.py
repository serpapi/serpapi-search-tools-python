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
            "jobs_search",
            "google_jobs",
            {"query": "x", "location": "Austin"},
            {"q": "x", "location": "Austin"},
            "jobs_results",
        ),
        ("jobs_search", "google_jobs", {"query": "x"}, {"q": "x"}, "jobs_results"),
        ("place_details", "google_maps", {"place_id": "X"}, {"place_id": "X"}, "place_results"),
        ("place_reviews", "google_maps_reviews", {"place_id": "X"}, {"place_id": "X"}, "reviews"),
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
    ],
)
@pytest.mark.parametrize("mode", ["compact", "full"])
@pytest.mark.parametrize("fmt", ["markdown", "json"])
def test_tool_routes_and_preserves_primary_output(name, engine, args, native, section, mode, fmt):
    many = name.endswith("_search") or name == "place_reviews"
    opts = {"result_limit": 1} if many else {}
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
    assert "engine" not in inspect.signature(tool).parameters


@pytest.mark.parametrize("mode", ["compact", "full"])
@pytest.mark.parametrize("separator", ["\r", "\n", "\r\n"])
def test_multiline_job_descriptions_do_not_bypass_result_limit(mode, separator):
    body = (
        "## Jobs Results\n\n"
        "| Title | Description | Location |\n| --- | --- | --- |\n"
        "| Engineer \\| Tools | First line\n\n## Requirements\nMore details | Austin |\n"
        "| Designer | Another role | Dallas |\n\n"
        "### Highlights\n\n| Type | Benefit |\n| --- | --- |\n| Health | Dental |\n"
        "| Time | Flex |\n\n## Other\n\nextra\n"
    )
    client = MarkdownClient(body.replace("\n", separator))
    tool = tools.jobs_search(provider="function", client=client, mode=mode, result_limit=1)
    result = tool(query="tools")
    assert "Engineer" in result and "## Requirements More details | Austin |" in result
    assert "Designer" not in result and "Dallas" not in result
    assert "| Type | Benefit |\n| --- | --- |\n| Health | Dental |\n| Time | Flex |" in result
    assert ("extra" in result) == (mode == "full")


def test_literal_backslash_at_cell_end_does_not_join_separate_jobs():
    body = (
        "## Jobs Results\n\n| Title | Location |\n| --- | --- |\n"
        "| Path C:\\\\| Austin |\n| Designer | Dallas |\n"
    )
    tool = tools.jobs_search(provider="function", client=MarkdownClient(body), result_limit=1)
    result = tool(query="tools")
    assert "Austin" in result and "Dallas" not in result


@pytest.mark.parametrize(
    ("factory", "args", "heading"),
    [
        (tools.place_reviews, {"place_id": "X"}, "Reviews"),
        (tools.scholar_search, {"query": "x"}, "Organic Results"),
        (tools.forums_search, {"query": "x"}, "Organic Results"),
    ],
)
def test_wrapped_text_after_limit_does_not_leak_remaining_results(factory, args, heading):
    client = MarkdownClient(
        f"## {heading}\n\n| Name | Text |\n| --- | --- |\n"
        "| First | Kept |\n| Second | Line one\nLine two |\n| Third | Extra |\n"
    )
    result = factory(provider="function", client=client, result_limit=1)(**args)
    assert "First" in result and "Second" not in result and "Third" not in result


@pytest.mark.parametrize("mode", ["compact", "full"])
def test_markdown_transcript_limits_wrapped_segments_but_not_languages(mode):
    client = MarkdownClient(
        "## Transcript\n\n| Time | Text |\n| --- | --- |\n"
        "| 0 | Hello\nworld |\n| 1 | Omitted |\n\n"
        "## Available Transcripts\n\n| Language |\n| --- |\n| English |\n| Spanish |\n"
        "\n## Other\n\nextra\n"
    )
    tool = tools.youtube_transcript(provider="function", client=client, mode=mode, result_limit=1)
    result = tool(video_id="aircAruvnKk")
    assert client.calls == [
        {"engine": "youtube_video_transcript", "v": "aircAruvnKk", "output": "md"}
    ]
    assert "Hello world" in result and "Omitted" not in result
    assert "English" in result and "Spanish" in result
    assert ("extra" in result) == (mode == "full")


def test_ai_preserves_all_referenced_sources_and_freeform_markdown():
    answer = {"text_blocks": [{"text": "See [12]"}], "references": list(range(13))}
    client = JsonClient(
        {**answer, "markdown": "See [12]", "search_metadata": {"status": "Success"}}
    )
    tool = tools.ai_search(provider="function", client=client, response_format="json")
    assert json.loads(tool(query="explain")) == answer
    assert client.calls == [{"q": "explain", "engine": "google_ai_mode"}]
    assert "engine" not in inspect.signature(tool).parameters
    body = "An answer [1].\n\n## References\n\n[1] https://example.com\n"
    md = tools.ai_search(provider="function", client=MarkdownClient("---\na: b\n---\n" + body))
    assert md(query="explain") == body


@pytest.mark.parametrize("field", ["markdown", "reconstructed_markdown"])
def test_ai_preserves_markdown_answer_when_structured_blocks_are_missing(field):
    answer = {field: "See [1].", "references": [{"title": "Source"}]}
    client = JsonClient({**answer, "search_metadata": {"status": "Success"}})
    tool = tools.ai_search(provider="function", client=client, response_format="json")
    assert json.loads(tool(query="explain")) == answer


@pytest.mark.parametrize(
    "value",
    [
        "aircAruvnKk",
        "https://youtu.be/aircAruvnKk?t=5",
        "https://www.youtube.com/watch?v=aircAruvnKk&list=123",
        "https://m.youtube.com/shorts/aircAruvnKk",
        "https://youtube.com/embed/aircAruvnKk",
        "https://www.youtube-nocookie.com/embed/aircAruvnKk",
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
        ("ai_search", {"query": " "}, "query"),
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
        ("product_details", {"page_token": " "}, "page_token"),
        ("place_details", {"place_id": ""}, "place_id"),
        ("place_reviews", {"place_id": " "}, "place_id"),
    ],
)
def test_invalid_arguments_do_not_charge_a_search(name, args, message):
    tool = getattr(tools, name)(provider="function", client=FailIfCalledClient())
    with pytest.raises(ValueError, match=message):
        tool(**args)


@pytest.mark.parametrize(
    ("factory", "filters", "args", "message"),
    [
        (tools.scholar_search, {"cluster": "1"}, {"query": "x"}, "cluster"),
        (tools.jobs_search, {"uule": "X"}, {"query": "x", "location": "LA"}, "uule"),
        (tools.ai_search, {"location": "LA", "uule": "X"}, {"query": "x"}, "uule"),
        (tools.forums_search, {"location": "LA", "uule": "X"}, {"query": "x"}, "uule"),
        (
            tools.product_details,
            {"page_token": "T"},
            {"product_id": "1"},
            "identifiers",
        ),
        (tools.place_details, {"q": "x"}, {"place_id": "X"}, "place_id"),
        (
            tools.place_reviews,
            {"data_id": "D"},
            {"place_id": "X"},
            "data_id",
        ),
        (
            tools.place_reviews,
            {"topic_id": "T", "query": "x"},
            {"place_id": "X"},
            "topic_id",
        ),
    ],
)
def test_conflicting_engine_filters_fail_before_search(factory, filters, args, message):
    tool = factory(provider="function", client=FailIfCalledClient(), default_params=filters)
    with pytest.raises(ValueError, match=message):
        tool(**args)


def test_scholar_checks_merged_year_bounds_and_keeps_server_filters():
    client = JsonClient({"organic_results": [{"title": "research"}]})
    tool = tools.scholar_search(
        provider="function",
        client=client,
        response_format="json",
        default_params={"as_ylo": 2021},
    )
    with pytest.raises(ValueError, match="year"):
        tool(query="coffee", year_to=2020)
    tool(query="coffee", year_to=2023)
    assert client.calls == [
        {"engine": "google_scholar", "q": "coffee", "as_ylo": 2021, "as_yhi": 2023}
    ]
