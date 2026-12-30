# LangChain deep market research

This agent produces a source-backed market brief instead of a one-shot search
answer. It plans the investigation, separates recent reporting from durable
background material, and writes the final memo to
`cookbook-output/langchain-market-research.md`.

## Original source

Inspired by LangChain's official
[Deep Agents from scratch](https://docs.langchain.com/oss/python/langchain/deep-agent-from-scratch)
guide and its
[companion GitHub repository](https://github.com/langchain-ai/deep-agents-from-scratch).

This adaptation was **enhanced with SerpApi** by replacing the original search
dependency with `web_search`, `news_search`, `scholar_search`, `jobs_search`,
`forums_search` and `ai_search`. The agent uses papers for technical evidence,
job listings for hiring signals and community or AI answers as research leads.

## Run

Set `SERPAPI_API_KEY` and `XAI_API_KEY` in the repository-root `.env`, then run:

```bash
uv run --isolated --no-project --with 'serpapi-search-tools[langchain]' --with python-dotenv --with langchain-openai \
  cookbook/langchain/main.py
```

Optional environment variables: `XAI_MODEL`, `XAI_BASE_URL`,
`COOKBOOK_PROMPT`, and `COOKBOOK_OUTPUT_DIR`.

