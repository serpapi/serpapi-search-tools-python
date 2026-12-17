from __future__ import annotations

from collections.abc import Iterable, Mapping
from enum import Enum
from typing import Any

from serpapi_search_tools._adapters import as_provider_tool
from serpapi_search_tools._query_tools import EngineSelection
from serpapi_search_tools._shared import (
    ProviderName,
    SearchClient,
    SearchResultFormat,
    SearchResultMode,
    SearchRuntime,
    ToolDefinition,
    object_schema,
    require_nonempty,
)


class ProductDetailsEngine(str, Enum):
    """Product lookup engines supported by :func:`product_details`."""

    GOOGLE_PRODUCT = "google_product"
    AMAZON_PRODUCT = "amazon_product"
    WALMART_PRODUCT = "walmart_product"
    EBAY_PRODUCT = "ebay_product"


class PlaceDetailsEngine(str, Enum):
    """Place lookup engines supported by :func:`place_details`."""

    GOOGLE_MAPS = "google_maps"
    YELP_PLACE = "yelp_place"
    TRIPADVISOR_PLACE = "tripadvisor_place"


class PlaceReviewsEngine(str, Enum):
    """Review sources supported by :func:`place_reviews`."""

    GOOGLE_MAPS_REVIEWS = "google_maps_reviews"
    YELP_REVIEWS = "yelp_reviews"
    TRIPADVISOR_REVIEWS = "tripadvisor_reviews"


def product_details(
    *,
    provider: ProviderName | str = "auto",
    allowed_engines: Iterable[ProductDetailsEngine | str]
    | ProductDetailsEngine
    | str
    | None = None,
    default_engine: ProductDetailsEngine | str | None = None,
    engine_params: Mapping[str, Mapping[str, Any]] | None = None,
    include_examples: bool = True,
    api_key: str | None = None,
    client: SearchClient | None = None,
    default_params: Mapping[str, Any] | None = None,
    timeout: float | None = None,
    mode: SearchResultMode | str = SearchResultMode.COMPACT,
    response_format: SearchResultFormat | str = SearchResultFormat.MARKDOWN,
    name: str = "product_details",
) -> Any:
    """Inspect a product by marketplace ID (Amazon ASIN) or Google offer token.

    Use the identifier from the same marketplace in ``shopping_search``.
    Pass exactly one of ``product_id`` and ``page_token``.
    """
    runtime = SearchRuntime(
        api_key=api_key,
        client=client,
        default_params=default_params,
        engine_params=engine_params,
        timeout=timeout,
        mode=mode,
        response_format=response_format,
        result_limit=None,
    )
    engines = EngineSelection(
        name, ProductDetailsEngine, allowed_engines, default_engine, "google_product", runtime
    )

    def details(
        product_id: str | None = None,
        page_token: str | None = None,
        engine: str | Enum = engines.default,
    ) -> str:
        source = engines.resolve(engine)
        if (product_id is None) == (page_token is None):
            raise ValueError("Provide exactly one of product_id or page_token.")
        if page_token is not None and source != "google_product":
            raise ValueError("Only google_product accepts page_token.")
        if page_token is not None:
            field, value = "page_token", require_nonempty({"page_token": page_token}, "page_token")
        else:
            field = "asin" if source == "amazon_product" else "product_id"
            value = require_nonempty({"product_id": product_id}, "product_id")

        def validate(params: dict[str, Any]) -> None:
            if {"product_id", "page_token", "asin", "catalog_id"}.intersection(params) != {field}:
                raise ValueError("Conflicting product identifiers in default parameters.")

        return runtime.execute(engine=source, typed_params={field: value}, validator=validate)

    details.__annotations__["engine"] = engines.annotation
    schema = object_schema(
        {
            "product_id": {
                "type": "string",
                "description": "Product ID or Amazon ASIN from the same source.",
            },
            "page_token": {
                "type": "string",
                "description": "Google immersive_product_page_token instead of product_id.",
            },
            "engine": engines.schema,
        },
        required=[],
    )
    description = "Inspect one product. Supply exactly one product_id or Google page_token."
    if include_examples:
        description += f" Example: product_id='<listing ID>', engine='{engines.default.value}'."
    return as_provider_tool(ToolDefinition(details, name, description, schema), provider)


def _place_definition(
    name: str,
    engines: EngineSelection,
    runtime: SearchRuntime,
    description: str,
    include_examples: bool,
) -> ToolDefinition:
    def lookup(place_id: str, engine: str | Enum = engines.default) -> str:
        source = engines.resolve(engine)
        identifier = require_nonempty({"place_id": place_id}, "place_id")

        def validate(params: dict[str, Any]) -> None:
            if source == "google_maps" and {"data_cid", "data", "q"}.intersection(params):
                raise ValueError("Use only place_id to select a Google Maps place.")
            if source == "google_maps_reviews":
                if "data_id" in params:
                    raise ValueError("data_id and place_id cannot be combined.")
                if {"topic_id", "query"}.issubset(params):
                    raise ValueError("topic_id and query cannot be combined.")

        return runtime.execute(
            engine=source, typed_params={"place_id": identifier}, validator=validate
        )

    lookup.__annotations__["engine"] = engines.annotation
    schema = object_schema(
        {
            "place_id": {
                "type": "string",
                "description": "Place ID from the selected source, not a business name.",
            },
            "engine": engines.schema,
        },
        required=["place_id"],
    )
    if include_examples:
        description += f" Example: place_id='<source ID>', engine='{engines.default.value}'."
    return ToolDefinition(lookup, name, description, schema)


def place_details(
    *,
    provider: ProviderName | str = "auto",
    allowed_engines: Iterable[PlaceDetailsEngine | str] | PlaceDetailsEngine | str | None = None,
    default_engine: PlaceDetailsEngine | str | None = None,
    engine_params: Mapping[str, Mapping[str, Any]] | None = None,
    include_examples: bool = True,
    api_key: str | None = None,
    client: SearchClient | None = None,
    default_params: Mapping[str, Any] | None = None,
    timeout: float | None = None,
    mode: SearchResultMode | str = SearchResultMode.COMPACT,
    response_format: SearchResultFormat | str = SearchResultFormat.MARKDOWN,
    name: str = "place_details",
) -> Any:
    """Look up a place by its Google Maps, Yelp or Tripadvisor place ID."""
    runtime = SearchRuntime(
        api_key=api_key,
        client=client,
        default_params=default_params,
        engine_params=engine_params,
        timeout=timeout,
        mode=mode,
        response_format=response_format,
        result_limit=None,
    )
    engines = EngineSelection(
        name, PlaceDetailsEngine, allowed_engines, default_engine, "google_maps", runtime
    )
    definition = _place_definition(
        name,
        engines,
        runtime,
        "Look up a specific place's details by source-specific ID.",
        include_examples,
    )
    return as_provider_tool(definition, provider)


def place_reviews(
    *,
    provider: ProviderName | str = "auto",
    allowed_engines: Iterable[PlaceReviewsEngine | str] | PlaceReviewsEngine | str | None = None,
    default_engine: PlaceReviewsEngine | str | None = None,
    engine_params: Mapping[str, Mapping[str, Any]] | None = None,
    include_examples: bool = True,
    api_key: str | None = None,
    client: SearchClient | None = None,
    default_params: Mapping[str, Any] | None = None,
    timeout: float | None = None,
    mode: SearchResultMode | str = SearchResultMode.COMPACT,
    response_format: SearchResultFormat | str = SearchResultFormat.MARKDOWN,
    result_limit: int | None = 10,
    name: str = "place_reviews",
) -> Any:
    """Read reviews using the corresponding Google Maps, Yelp or Tripadvisor place ID."""
    runtime = SearchRuntime(
        api_key=api_key,
        client=client,
        default_params=default_params,
        engine_params=engine_params,
        timeout=timeout,
        mode=mode,
        response_format=response_format,
        result_limit=result_limit,
    )
    engines = EngineSelection(
        name, PlaceReviewsEngine, allowed_engines, default_engine, "google_maps_reviews", runtime
    )
    definition = _place_definition(
        name,
        engines,
        runtime,
        "Read customer reviews for one place by source-specific ID.",
        include_examples,
    )
    return as_provider_tool(definition, provider)
