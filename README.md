# SerpApi Search Tools

[![PyPI version](https://img.shields.io/pypi/v/serpapi-search-tools.svg?v=1)](https://pypi.org/project/serpapi-search-tools/)
[![Python versions](https://img.shields.io/pypi/pyversions/serpapi-search-tools.svg?v=1)](https://pypi.org/project/serpapi-search-tools/)
[![License: MIT](https://img.shields.io/pypi/l/serpapi-search-tools.svg?v=1)](https://github.com/serpapi/serpapi-search-tools-python/blob/main/LICENSE)

Give Python AI agents live search, academic research, job listings, AI answers, video transcripts, product and place details, and travel tools.

[Read the full documentation](https://serpapi.github.io/serpapi-search-tools-python/) for guides, SDK examples, recipes, and the API reference.

The package creates native [SerpApi](https://serpapi.com) tools for popular Python agent SDKs:

```python
from serpapi_search_tools import maps_search, news_search, web_search

tools = [
    web_search(),
    news_search(),
    maps_search(),
]
```

When one supported agent SDK is installed, the package detects it and creates tools ready for that SDK.

## Install

If your agent SDK is already installed, add only the base package:

```bash
pip install serpapi-search-tools
```

If you want this package to install a compatible agent SDK too, choose its extra. For example:

```bash
pip install "serpapi-search-tools[openai-agents]"
```

Extras are available for all supported SDKs listed below. Install CrewAI and Google ADK in separate virtual environments because they require different versions of OpenTelemetry.

Set a SerpApi key:

```bash
export SERPAPI_API_KEY="your-key"
```

`SERPAPI_KEY` is also supported. A directly supplied `api_key=` takes precedence over environment variables.

## Supported agent SDKs

| SDK                       | Install extra               | Returned tool                            |
|---------------------------|-----------------------------|------------------------------------------|
| OpenAI Agents SDK         | `openai-agents`             | OpenAI Agents `FunctionTool`             |
| Pydantic AI               | `pydantic-ai`               | Pydantic AI `Tool`                       |
| LangChain                 | `langchain`                 | LangChain `StructuredTool`               |
| LangGraph                 | `langgraph`                 | LangChain-compatible structured tool     |
| CrewAI                    | `crewai`                    | CrewAI `BaseTool`                        |
| LlamaIndex                | `llamaindex`                | LlamaIndex `FunctionTool`                |
| Claude Agent SDK          | `claude-agent-sdk`          | Claude SDK MCP tool                      |
| Microsoft Agent Framework | `microsoft-agent-framework` | Microsoft Agent Framework `FunctionTool` |
| AutoGen                   | `autogen`                   | AutoGen `FunctionTool`                   |
| Haystack                  | `haystack`                  | Haystack `Tool`                          |
| Semantic Kernel           | `semantic-kernel`           | Semantic Kernel function                 |
| Agno                      | `agno`                      | Agno `Function`                          |
| smolagents                | `smolagents`                | smolagents `Tool`                        |
| Google ADK                | `google-adk`                | Google ADK `FunctionTool`                |

## Quickstart: automatic SDK detection

This quickstart uses OpenAI Agents SDK to demonstrate automatic detection. It assumes the SDK is already installed in your environment (install it with `pip install openai-agents` if needed). Then add the base package:

```bash
pip install serpapi-search-tools
```

With one supported SDK installed, create the tool without any configuration. The package detects OpenAI Agents SDK and returns its native `FunctionTool`. This example also expects the `OPENAI_API_KEY` used by your agent.

```python
from agents import Agent, Runner

from serpapi_search_tools import web_search

agent = Agent(
    name="research-agent",
    instructions="Use web search when the answer needs current information.",
    tools=[web_search()],
)

result = Runner.run_sync(
    agent,
    "Find three recent Python packaging changes and explain why they matter.",
)
print(result.final_output)
```

## Quickstart: LangChain

Install the LangChain extra and the model backend used by this example:

```bash
pip install "serpapi-search-tools[langchain]" langchain-openai
```

The `langchain` extra installs a compatible LangChain version. `langchain-openai` provides this example's model integration; replace it with the backend your LangChain application uses. With `langchain-openai`, set `OPENAI_API_KEY` before running the agent.

```python
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from serpapi_search_tools import maps_search, news_search, web_search

agent = create_agent(
    model=ChatOpenAI(model="gpt-5.4-mini", temperature=0),
    tools=[
        web_search(),
        news_search(),
        maps_search(),
    ],
)

result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": (
                    "Research coffee culture in Austin using current reporting, "
                    "local places, and general web sources."
                ),
            }
        ]
    }
)
print(result["messages"][-1].content)
```

The constructors use automatic SDK detection, just as in the first quickstart. For multi-SDK environments and explicit selection, see [Agent SDKs](https://serpapi.github.io/serpapi-search-tools-python/user-guide/frameworks.html).

For a step-by-step explanation, keys, customization, and troubleshooting, read the [detailed quickstart](https://serpapi.github.io/serpapi-search-tools-python/user-guide/quickstart.html).

Browse the [runnable examples](https://github.com/serpapi/serpapi-search-tools-python/tree/main/examples) for focused integrations or the [agent cookbook](https://serpapi.github.io/serpapi-search-tools-python/docs/cookbook/) for complete, task-oriented agents built with every supported SDK.

## Choose the right tool

| Constructor             | SerpApi engine(s)                                       | Required search inputs                        |
|-------------------------|---------------------------------------------------------|-----------------------------------------------|
| `web_search` | `google_light`, `google`, `bing`, `yahoo`, `duckduckgo`, `brave`, `search_index`, `duckduckgo_light`, `startpage` | `query` |
| `web_map`               | `extract` (map site URLs)                               | `url`                                         |
| `web_crawl`             | `extract` (read linked pages)                           | `url`                                         |
| `web_fetch`           | `extract`                                               | `url`                                         |
| `news_search` | `google_news`, `google_news_light`, `bing_news`, `brave_news`, `duckduckgo_news` | `query` |
| `scholar_search` | `google_scholar`, `search_index` (publications) | `query` |
| `forums_search` | `google_forums` | `query` |
| `jobs_search` | `google_jobs`, `indeed_jobs`, `glassdoor_jobs`, `upwork_jobs` | `query` |
| `ai_search` | `google_ai_mode`, `brave_ai_mode`, `bing_copilot`, `duck_ai`, `google_gemini` | `query` |
| `maps_search`           | `google_maps`                                           | `query`                                       |
| `place_details` | `google_maps`, `yelp_place`, `tripadvisor_place` | `place_id` |
| `place_reviews` | `google_maps_reviews`, `yelp_reviews`, `tripadvisor_reviews` | `place_id` |
| `images_search` | `google_images`, `google_images_light`, `bing_images`, `brave_images`, `duckduckgo_images` | `query` |
| `shopping_search` | `google_shopping`, `amazon`, `walmart`, `ebay`, `google_shopping_light`, `bing_shopping`, `duckduckgo_shopping`, `target`, `best_buy` | `query` |
| `product_details` | `google_product`, `amazon_product`, `walmart_product`, `ebay_product` | `product_id` or Google `page_token` |
| `videos_search` | `youtube`, `google_videos`, `google_videos_light`, `bing_videos`, `brave_videos` | `query` |
| `youtube_transcript` | `youtube_video_transcript` | `video_id` (ID or URL) |
| `hotels_search`         | `google_hotels`                                         | `query`, `check_in_date`, `check_out_date`    |
| `flights_search`        | `google_flights`                                        | `departure_id`, `arrival_id`, `outbound_date` |
| `travel_explore_search` | `google_travel_explore`                                 | `departure_id`                                |

### General web

```python
from serpapi_search_tools import WebSearchEngine, web_search

tool = web_search(
    allowed_engines=[WebSearchEngine.GOOGLE_LIGHT, WebSearchEngine.BING],
    default_engine=WebSearchEngine.GOOGLE_LIGHT,
)
```

SerpApi supports multiple general web search engines, including Google Light, Google, Bing, Yahoo, and DuckDuckGo. Google Light is the default because it provides fast, general-purpose web results. Use `allowed_engines` to choose which engines are available and `default_engine` to select the initial one.

### Read pages, discover URLs, or crawl a site

Give your agent the tools it needs. Each takes one public HTTP or HTTPS URL and returns Markdown by default.

| Tool | Default Markdown | Compact JSON (`response_format="json"`) |
| --- | --- | --- |
| [`web_fetch`](https://serpapi.github.io/serpapi-search-tools-python/user-guide/web_fetch.html) | The page content | `markdown` |
| [`web_map`](https://serpapi.github.io/serpapi-search-tools-python/user-guide/web_map.html) | A list of discovered links | `urls` with URL, title, and source when available |
| [`web_crawl`](https://serpapi.github.io/serpapi-search-tools-python/user-guide/web_crawl.html) | Content grouped by page URL | `pages` with URL, depth, Markdown, and any page error |

```python
from serpapi_search_tools import web_crawl, web_fetch, web_map

tools = [
    web_fetch(),
    web_map(),
    web_crawl(default_params={"max_pages": 3, "max_depth": 1}),
]
```

Set `response_format="json", mode="full"` to keep all fields returned by the API. For Google or Bing search URLs that redirect to a dedicated engine, Markdown includes that engine's results and full JSON preserves its schema. A crawl costs one search credit per successfully extracted page, including the starting page.

### News, maps, images, and videos

```python
from serpapi_search_tools import images_search, maps_search, news_search, videos_search

tools = [
    news_search(),
    maps_search(),
    images_search(),
    videos_search(),
]
```

`news_search` defaults to Google News. `maps_search` searches Google Maps and accepts optional `location`, `zoom` (`3` through `30`), and `nearby` fields. Use `nearby=True` for “near me” intent with a separate `location`; leave it false when the query already names a city or area. Pass a Google Maps `place_id` to `place_details` or `place_reviews` for a separate lookup.

`images_search` returns images and their source pages. `videos_search` defaults to YouTube; pass a YouTube video URL to `youtube_transcript` for timestamped text.

### Research and follow-ups

```python
from serpapi_search_tools import ai_search, forums_search, jobs_search, scholar_search

research = [scholar_search(), forums_search(), jobs_search(), ai_search()]
papers = scholar_search(provider="function", result_limit=3)
print(papers(query="battery recycling", year_from=2020, engine="search_index"))
```

Each tool call selects one engine. Search Index is in preview. AI answers may not have citations; verify claims against the original sources. See the [direct example](examples/direct_research.py) for product, place and video follow-ups.

### Shopping

```python
from serpapi_search_tools import ShoppingSearchEngine, shopping_search

tool = shopping_search(
    allowed_engines=[
        ShoppingSearchEngine.GOOGLE_SHOPPING,
        ShoppingSearchEngine.AMAZON,
        ShoppingSearchEngine.WALMART,
        ShoppingSearchEngine.EBAY,
    ],
)
```

Use the same `query` input for every marketplace. The package translates it to the selected engine's request format.

### Travel

```python
from serpapi_search_tools import flights_search, hotels_search, travel_explore_search

travel_tools = [
    hotels_search(),
    flights_search(),
    travel_explore_search(),
]
```

These constructors create hotel, flight, and destination-discovery tools for the detected agent SDK. Read the [Hotels](https://serpapi.github.io/serpapi-search-tools-python/user-guide/hotels_search.html), [Flights](https://serpapi.github.io/serpapi-search-tools-python/user-guide/flights_search.html), and [Travel Explore](https://serpapi.github.io/serpapi-search-tools-python/user-guide/travel_explore_search.html) guides for their date, occupancy, location ID, and trip rules.

## Configure tools

Every constructor accepts:

| Option             | Purpose                                                                                               |
|--------------------|-------------------------------------------------------------------------------------------------------|
| `provider`         | Defaults to `"auto"`; select an SDK explicitly only when multiple supported SDKs share an environment |
| `include_examples` | Include or omit a short example in the model description                                              |
| `api_key`          | Explicit SerpApi key                                                                                  |
| `client`           | Custom object with `search(params)` for search tools or `extract(params)` for `web_fetch`, `web_map`, and `web_crawl`, for caching, interception, or tests |
| `default_params`   | Application-controlled SerpApi options                                                                |
| `timeout`          | Timeout passed to the SerpApi SDK client                                                              |
| `name`             | Tool name presented to the model                                                                      |
| `mode`             | Result detail level; compact mode is the default, while full mode keeps supporting sections and all fields on retained results |
| `response_format`  | Output serialization; Markdown is the default, while `SearchResultFormat.JSON` returns compact or full JSON text |

List searches, reviews and transcripts accept `result_limit` in either mode. Set it to `None` to keep all results. AI answers and individual place and product details stay intact. For `web_crawl`, use `default_params={"max_pages": 3}` to bound the number of pages fetched.

Multi-engine tools accept `allowed_engines`, `default_engine` and `engine_params`. The tool offers only the engine values you configure.

Use `default_params` for documented SerpApi settings that should stay under your application's control, such as locale, currency, safe search, or pagination. Use `result_limit` on search tools to control how many results they return. The agent continues to supply only the inputs described by its search tool.

Tools return Markdown by default, which keeps links and tables readable. Choose JSON when your agent workflow needs structured fields:

```python
from serpapi_search_tools import SearchResultFormat, web_search

structured_web_search = web_search(
    response_format=SearchResultFormat.JSON,
)
```

```python
from serpapi_search_tools import news_search

tool = news_search(
    allowed_engines=["google_news", "bing_news"],
    engine_params={"google_news": {"hl": "en", "gl": "us"}, "bing_news": {"cc": "us"}},
)
```

Use `default_params` for settings shared by every allowed engine. The selected engine's `engine_params` override shared values, then typed inputs take precedence. Both mappings reject `api_key`, `async`, `engine`, and `output`. Known conflicts, such as Google News keyword searches with a topic token, fail before the request.

Read [Manage LLM context](https://serpapi.github.io/serpapi-search-tools-python/user-guide/managing_llm_context.html) for compact and full response behavior, default result limits, and unlimited responses.

## Handle search failures

The search runtime raises `SerpApiSearchError` for SerpApi and transport failures. Invalid tool inputs raise `ValueError`. Agent SDKs surface or handle tool errors differently, so use your SDK's normal tool-error mechanism. See [Debugging](https://serpapi.github.io/serpapi-search-tools-python/user-guide/debugging.html) for detailed examples.

## Engine API references

The [tool chooser](https://serpapi.github.io/serpapi-search-tools-python/user-guide/search_tools.html) links to each tool's guide and its full set of engine references.

<details>
<summary>Show common SerpApi engine references</summary>

- [Google Search](https://serpapi.com/search-api)
- [Google Light](https://serpapi.com/google-light-api)
- [Bing](https://serpapi.com/bing-search-api)
- [Yahoo](https://serpapi.com/yahoo-search-api)
- [DuckDuckGo](https://serpapi.com/duckduckgo-search-api)
- [Google News](https://serpapi.com/google-news-api)
- [Google Maps](https://serpapi.com/google-maps-api)
- [Google Images](https://serpapi.com/google-images-api)
- [Google Shopping](https://serpapi.com/google-shopping-api)
- [Amazon](https://serpapi.com/amazon-search-api)
- [Walmart](https://serpapi.com/walmart-search-api)
- [eBay](https://serpapi.com/ebay-search-api)
- [YouTube](https://serpapi.com/youtube-search-api)
- [Google Hotels](https://serpapi.com/google-hotels-api)
- [Google Flights](https://serpapi.com/google-flights-api)
- [Google Travel Explore](https://serpapi.com/google-travel-explore-api)

</details>

For AI coding agents that need broader SerpApi API context, use [SerpApi's agent-friendly documentation index (`llms.txt`)](https://serpapi.com/llms.txt). It links directly to Markdown API references, including APIs beyond those wrapped by this package.

## More guides

- [Full documentation](https://serpapi.github.io/serpapi-search-tools-python/)
- [SDK examples](https://serpapi.github.io/serpapi-search-tools-python/docs/sdk-examples/)
- [Agent cookbook](https://serpapi.github.io/serpapi-search-tools-python/docs/cookbook/)
