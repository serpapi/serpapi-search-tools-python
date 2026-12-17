# Runnable examples

Run these commands from the repository root. Each direct example uses an isolated environment with `python-dotenv` to load `.env`.

```bash
uv run --isolated --no-project --with serpapi-search-tools --with python-dotenv examples/direct_search.py
uv run --isolated --no-project --with . --with python-dotenv examples/direct_extract.py map https://www.python.org/about/
uv run --isolated --no-project --with . --with python-dotenv examples/direct_extract.py crawl https://www.python.org/about/
uv run --isolated --no-project --with serpapi-search-tools --with python-dotenv examples/direct_travel.py
uv run --isolated --no-project --with serpapi-search-tools --with python-dotenv examples/direct_multi_search.py
uv run --isolated --no-project --with . --with python-dotenv examples/direct_research.py papers "battery recycling"
uv run --isolated --no-project --with . --with python-dotenv examples/direct_research.py place "coffee in Austin, TX"
uv run --isolated --no-project --with serpapi-search-tools --with python-dotenv examples/direct_marketplace_comparison.py
uv run --isolated --no-project --with serpapi-search-tools --with python-dotenv examples/direct_regioned_search.py
uv run --isolated --no-project --with serpapi-search-tools --with python-dotenv examples/direct_cached_search.py
```

Every script loads `.env` before reading credentials. Copy `examples/sample.env`
to `.env`, or export values in your shell. You always need `SERPAPI_API_KEY` or
`SERPAPI_KEY`; agent examples also need their model provider key.

| Script | Scenario | Extra | Search tools demonstrated |
| --- | --- | --- | --- |
| `direct_search.py` | Compare default Markdown with explicit JSON | none | Web and news |
| `direct_extract.py` | Read one page, discover URLs, or crawl up to two pages | none | Web fetch, map, and crawl |
| `direct_travel.py` | Structured travel calls | none | Hotels, flights, and travel explore |
| `direct_multi_search.py` | Multi-vertical research | none | Web, news, maps, and shopping |
| `direct_research.py` | Select `papers`, `forums`, `jobs`, `ai`, `video`, `place` or `product` and a query | none | Research, transcripts, place details and reviews, product details |
| `direct_marketplace_comparison.py` | Normalize marketplace results | none | Google Shopping, Amazon, Walmart, and eBay |
| `direct_regioned_search.py` | Named regional tools | none | Two Google Light configurations |
| `direct_cached_search.py` | Cache identical requests | none | Web with a custom client |
| `openai_agents_openai.py` | Agent chooses several verticals | `openai-agents` | Web, news, maps, and shopping |
| `openai_agents_travel_planner.py` | Typed agent travel planning | `openai-agents` | Hotels, flights, and travel explore |
| `pydantic_ai_openai.py` | Visual research | `pydantic-ai` | Images and web |
| `langchain_grok.py` | Local discovery | `langchain` + model backend | Maps and web |
| `langgraph_openai.py` | Stateful research | `langgraph` + model backend | Web and news |
| `crewai_grok.py` | Product research | `crewai` | Shopping |
| `microsoft_agent_framework_openai.py` | Current research | `microsoft-agent-framework` | News and web |
| `autogen_openai.py` | Current research | `autogen` | News and web |
| `haystack_openai.py` | Local discovery | `haystack` | Maps and web |
| `llamaindex_openai.py` | Destination research | `llamaindex` + model backend | Travel explore and web |
| `agno_grok.py` | Product research | `agno` | Web and shopping |
| `smolagents_openai.py` | Video discovery | `smolagents` | Videos |
| `semantic_kernel_openai.py` | Local discovery | `semantic-kernel` | Maps and web |
| `claude_agent_sdk_sonnet.py` | MCP search tools | `claude-agent-sdk` | News and web |
| `google_adk_gemini.py` | Product research | `google-adk` | Shopping and web |

Run an agent example with its extra:

```bash
uv run --isolated --no-project --with 'serpapi-search-tools[openai-agents]' --with python-dotenv examples/openai_agents_openai.py
uv run --isolated --no-project --with 'serpapi-search-tools[openai-agents]' --with python-dotenv examples/openai_agents_travel_planner.py
uv run --isolated --no-project --with 'serpapi-search-tools[langchain]' --with python-dotenv --with langchain-openai examples/langchain_grok.py
uv run --isolated --no-project --with 'serpapi-search-tools[langgraph]' --with python-dotenv --with langchain-openai examples/langgraph_openai.py
uv run --isolated --no-project --with 'serpapi-search-tools[llamaindex]' --with python-dotenv --with llama-index-llms-openai \
  examples/llamaindex_openai.py
uv run --isolated --no-project --with 'serpapi-search-tools[microsoft-agent-framework]' --with python-dotenv examples/microsoft_agent_framework_openai.py
uv run --isolated --no-project --with 'serpapi-search-tools[claude-agent-sdk]' --with python-dotenv examples/claude_agent_sdk_sonnet.py
uv run --isolated --no-project --with 'serpapi-search-tools[google-adk]' --with python-dotenv examples/google_adk_gemini.py
```

`--no-project` keeps these commands independent of the repository's local
package and development environment.

The examples default to `gpt-5.4-mini`, `claude-sonnet-5`,
`gemini-flash-lite-latest`, and `grok-4.5`. Override the corresponding model
environment variable when needed.

The two multi-tool OpenAI Agents scenarios use `_logging_client.py` to log safe request metadata and response format. Agent examples use compact Markdown by default. Direct examples that inspect named response fields request JSON explicitly. `result_limit` controls how many rows or items are kept in each result section, and compact mode omits supporting sections.
