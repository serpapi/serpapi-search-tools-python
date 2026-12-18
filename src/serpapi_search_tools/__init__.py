"""Intent-specific SerpApi tools for Python agent SDKs."""

from serpapi_search_tools._detail_tools import place_details, place_reviews, product_details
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
from serpapi_search_tools._research_tools import (
    ai_search,
    forums_search,
    jobs_search,
    scholar_search,
    youtube_transcript,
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

_SUPPORTED_ENGINES_BY_TOOL: dict[str, tuple[str, ...]] = {
    "ai_search": ("google_ai_mode",),
    "forums_search": ("google_forums",),
    "jobs_search": ("google_jobs",),
    "scholar_search": ("google_scholar",),
    "youtube_transcript": ("youtube_video_transcript",),
    "product_details": ("google_product",),
    "place_details": ("google_maps",),
    "place_reviews": ("google_maps_reviews",),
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
    "ai_search",
    "flights_search",
    "forums_search",
    "hotels_search",
    "images_search",
    "jobs_search",
    "maps_search",
    "news_search",
    "place_details",
    "place_reviews",
    "product_details",
    "scholar_search",
    "shopping_search",
    "travel_explore_search",
    "videos_search",
    "web_crawl",
    "web_fetch",
    "web_map",
    "web_search",
    "youtube_transcript",
]
