import json

import pytest

from serpapi_search_tools import news_search, travel_explore_search
from tests.live_contracts import run_live_search


class SearchClient:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def search(self, params):
        self.calls.append(dict(params))
        return next(self.responses)


def test_empty_news_response_retries_once_without_changing_the_case():
    defaults = {"hl": "en", "gl": "us"}
    client = SearchClient(
        {"error": "Google News hasn't returned any results for this query."},
        {"news_results": [{"title": "First"}, {"title": "Second"}]},
    )
    result = run_live_search(
        news_search,
        {"query": "Python releases"},
        default_params=defaults,
        client=client,
        response_format="json",
        result_limit=1,
    )

    expected = {"engine": "google_news", "q": "Python releases", "hl": "en", "gl": "us"}
    assert client.calls == [expected, {**expected, "no_cache": True}]
    assert "no_cache" not in defaults
    assert json.loads(result) == {"news_results": [{"title": "First"}]}


@pytest.mark.parametrize("mode", ["compact", "full"])
def test_persistent_empty_markdown_is_returned_after_one_retry(mode):
    empty = '---\nstatus: Success\n---\n\n## Error\n\nEmpty results for departure_id: "LAX".\n'
    client = SearchClient(empty, empty)
    result = run_live_search(
        travel_explore_search, {"departure_id": "LAX"}, client=client, mode=mode
    )

    assert "## Error" in result
    assert len(client.calls) == 2
    assert client.calls[1] == {**client.calls[0], "no_cache": True}


@pytest.mark.parametrize(
    "response",
    [{"error": "Invalid API key."}, {"news_results": [{"title": "Empty results for the poll"}]}],
)
def test_other_responses_are_not_retried(response):
    client = SearchClient(response)
    result = run_live_search(news_search, {"query": "news"}, client=client, response_format="json")
    assert json.loads(result) == response
    assert len(client.calls) == 1
