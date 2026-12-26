"""Intent-specific SerpApi tools for Python agent SDKs."""

from typing import TYPE_CHECKING

from serpapi_search_tools._extract_tools import web_crawl, web_fetch, web_map
from serpapi_search_tools._query_tools import (
    ShoppingSearchEngine,
    WebSearchEngine,
    images_search,
    maps_search,
    news_search,
    shopping_search,
    videos_search,
    web_search,
)
from serpapi_search_tools._shared import (
    SearchResultFormat,
    SearchResultMode,
    SerpApiSearchError,
)
from serpapi_search_tools._travel_tools import (
    TravelClass,
    flights_search,
    hotels_search,
    travel_explore_search,
)

if TYPE_CHECKING:
    from serpapi_search_tools.pydantic_ai import SerpApiSearch as SerpApiSearch

_SUPPORTED_ENGINES_BY_TOOL: dict[str, tuple[str, ...]] = {
    "web_fetch": ("extract",),
    "web_map": ("extract",),
    "web_crawl": ("extract",),
    "web_search": tuple(engine.value for engine in WebSearchEngine),
    "news_search": ("google_news",),
    "maps_search": ("google_maps",),
    "images_search": ("google_images",),
    "shopping_search": tuple(engine.value for engine in ShoppingSearchEngine),
    "videos_search": ("youtube",),
    "hotels_search": ("google_hotels",),
    "flights_search": ("google_flights",),
    "travel_explore_search": ("google_travel_explore",),
}

__all__ = [
    "SearchResultFormat",
    "SearchResultMode",
    "SerpApiSearchError",
    "ShoppingSearchEngine",
    "TravelClass",
    "WebSearchEngine",
    "flights_search",
    "hotels_search",
    "images_search",
    "maps_search",
    "news_search",
    "shopping_search",
    "travel_explore_search",
    "videos_search",
    "web_crawl",
    "web_fetch",
    "web_map",
    "web_search",
]


def __getattr__(name: str) -> type[object]:
    # Keep the optional capability out of __all__ so wildcard imports need no SDK.
    if name == "SerpApiSearch":
        from serpapi_search_tools.pydantic_ai import SerpApiSearch

        return SerpApiSearch
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
