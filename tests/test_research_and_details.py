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
            {"product_id": "1", "offer_view": 1},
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


@pytest.mark.parametrize(("defaults", "offer_view"), [({"offer_view": 0}, 0), ({"gl": "us"}, 1)])
def test_product_id_merges_offer_view_with_defaults(defaults, offer_view):
    client = JsonClient({"product_results": {"title": "Grinder"}})
    tool = tools.product_details(
        provider="function", client=client, response_format="json", default_params=defaults
    )
    tool(product_id="1")
    assert client.calls == [
        {"engine": "google_product", "product_id": "1", **defaults, "offer_view": offer_view}
    ]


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
    assert "Transcript truncated" not in result


@pytest.mark.parametrize(
    ("options", "limit"), [({}, 200), ({"result_limit": 5}, 5), ({"result_limit": None}, None)]
)
def test_transcript_description_discloses_only_finite_limits(options, limit):
    read = tools.youtube_transcript(provider="function", **options)
    assert "result_limit" not in inspect.signature(read).parameters
    if limit is None:
        assert "Segment limit" not in read.__doc__
    else:
        assert f"Segment limit: {limit}." in read.__doc__


def test_full_transcript_preserves_original_markdown_when_uncut():
    body = (
        "---\nengine: youtube_video_transcript\n---\n"
        "## Transcript\n\n| Time | Text |\n| --- | --- |\n"
        "| 0 | Q&A at AT&T |\n| 1 | I <3 this |\n\n"
        "## Source\n\nhttps://example.org/watch?v=aircAruvnKk&lang=en\n"
    ).replace("\n", "\r\n")
    read = tools.youtube_transcript(provider="function", client=MarkdownClient(body), mode="full")
    assert read(video_id="aircAruvnKk") == body


@pytest.mark.parametrize("mode", ["compact", "full"])
@pytest.mark.parametrize(
    ("index", "uneven"),
    [
        (1, "| 1 | left | right |"),
        (1, "| 1 |"),
        (250, "| 250 | `a | b` |"),
        (250, "| 250 | left | right\ncontinued |"),
        (250, "| 250 |\ncontinued |"),
        (250, "| 250 | no closing pipe"),
        (250, "| 250 | escaped \\|\ncontinued |"),
        (299, "| 299 | no closing pipe"),
    ],
)
def test_uneven_markdown_rows_cannot_bypass_transcript_limit(mode, index, uneven):
    rows = [f"| {i} | Segment {i} |" for i in range(300)]
    rows[index] = uneven
    body = (
        "## Transcript\n\n| Time | Text |\n| --- | --- |\n"
        + "\n".join(rows)
        + "\n\n## Available Transcripts\n\n| Language |\n| --- |\n| English |\n| Spanish |\n"
    )
    read = tools.youtube_transcript(provider="function", client=MarkdownClient(body), mode=mode)
    result = read(video_id="kCc8FmEb1nY")
    assert "Transcript truncated: showing 200 of 300 segments." in result
    transcript = result.split("## Available Transcripts")[0]
    assert [line for line in transcript.splitlines() if line.startswith("| ")][2:] == rows[:200]
    assert "English" in result and "Spanish" in result


def test_transcript_limit_counts_rows_before_parsing_inline_markdown():
    client = MarkdownClient(
        "## Transcript\n\nTime | Text\n--- | ---\n0 | `a | b\n1 | omitted\n2 | closing `\n"
    )
    read = tools.youtube_transcript(provider="function", client=client, result_limit=1)
    result = read(video_id="aircAruvnKk")
    assert "Transcript truncated: showing 1 of 3 segments." in result
    assert "omitted" not in result and "closing" not in result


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
    assert "Transcript truncated: showing 1 of 2 segments." in result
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
    assert result == {
        "transcript": [{"start_ms": 0}],
        "available_transcripts": languages,
        "transcript_truncated": True,
    }


@pytest.mark.parametrize("mode", ["compact", "full"])
@pytest.mark.parametrize("fmt", ["json", "markdown"])
@pytest.mark.parametrize(
    ("total", "options", "shown"),
    [(199, {}, 199), (200, {}, 200), (201, {}, 200), (201, {"result_limit": None}, 201)],
)
def test_transcript_notifies_only_when_segments_are_omitted(mode, fmt, total, options, shown):
    if fmt == "json":
        client = JsonClient({"transcript": [{"start_ms": i} for i in range(total)]})
    else:
        rows = "".join(f"| Segment {i} |\n" for i in range(total))
        client = MarkdownClient(f"## Transcript\n\n| Text |\n| --- |\n{rows}")
    read = tools.youtube_transcript(
        provider="function", client=client, mode=mode, response_format=fmt, **options
    )
    result = read(video_id="kCc8FmEb1nY")
    if fmt == "json":
        data = json.loads(result)
        assert [row["start_ms"] for row in data["transcript"]] == list(range(shown))
        if shown < total:
            assert data["transcript_truncated"] is True
        else:
            assert "transcript_truncated" not in data
    else:
        assert result.count("| Segment ") == shown
        assert f"| Segment {shown - 1} |" in result
        if shown < total:
            assert f"Transcript truncated: showing {shown} of {total} segments." in result
        else:
            assert "Transcript truncated" not in result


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
