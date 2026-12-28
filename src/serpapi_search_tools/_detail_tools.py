from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from serpapi_search_tools._adapters import as_provider_tool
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


def product_details(
    *,
    provider: ProviderName | str = "auto",
    include_examples: bool = True,
    api_key: str | None = None,
    client: SearchClient | None = None,
    default_params: Mapping[str, Any] | None = None,
    timeout: float | None = None,
    mode: SearchResultMode | str = SearchResultMode.COMPACT,
    response_format: SearchResultFormat | str = SearchResultFormat.MARKDOWN,
    name: str = "product_details",
) -> Any:
    """Inspect a Google Shopping product by ID or offer token.

    Pass exactly one of ``product_id`` or ``page_token``. Use full JSON
    from ``shopping_search`` for the ``immersive_product_page_token``.
    ID lookups request the offer view for ratings, reviews and variants
    when available. Set ``default_params={"offer_view": 0}`` to opt out.
    """
    runtime = SearchRuntime(
        api_key=api_key,
        client=client,
        default_params=default_params,
        timeout=timeout,
        mode=mode,
        response_format=response_format,
        result_limit=None,
    )

    def details(product_id: str | None = None, page_token: str | None = None) -> str:
        if (product_id is None) == (page_token is None):
            raise ValueError("Provide exactly one of product_id or page_token.")
        field = "page_token" if page_token is not None else "product_id"
        value = require_nonempty({"product_id": product_id, "page_token": page_token}, field)
        typed_params: dict[str, Any] = {field: value}
        if field == "product_id" and "offer_view" not in (runtime.default_params or {}):
            typed_params["offer_view"] = 1

        def validate(params: dict[str, Any]) -> None:
            if {"product_id", "page_token"}.issubset(params):
                raise ValueError("Conflicting product identifiers in default parameters.")

        return runtime.execute(
            engine="google_product", typed_params=typed_params, validator=validate
        )

    schema = object_schema(
        {
            "product_id": {
                "type": "string",
                "description": "Google Shopping product ID instead of page_token.",
            },
            "page_token": {
                "type": "string",
                "description": "Google immersive_product_page_token instead of product_id.",
            },
        },
        required=[],
    )
    description = (
        "Inspect a Google Shopping product. Supply exactly one of product_id or page_token."
    )
    if include_examples:
        description += " Example: product_id='<Google Shopping product ID>'."
    return as_provider_tool(ToolDefinition(details, name, description, schema), provider)


def _place_definition(
    name: str,
    engine: str,
    runtime: SearchRuntime,
    description: str,
    include_examples: bool,
) -> ToolDefinition:
    def lookup(place_id: str) -> str:
        identifier = require_nonempty({"place_id": place_id}, "place_id")

        def validate(params: dict[str, Any]) -> None:
            if engine == "google_maps" and {"data_cid", "data", "q"}.intersection(params):
                raise ValueError("Use only place_id to select a Google Maps place.")
            if engine == "google_maps_reviews":
                if "data_id" in params:
                    raise ValueError("data_id and place_id cannot be combined.")
                if {"topic_id", "query"}.issubset(params):
                    raise ValueError("topic_id and query cannot be combined.")

        return runtime.execute(
            engine=engine, typed_params={"place_id": identifier}, validator=validate
        )

    schema = object_schema(
        {
            "place_id": {
                "type": "string",
                "description": "Google Maps place_id from maps_search, not a business name.",
            },
        },
        required=["place_id"],
    )
    if include_examples:
        description += " Example: place_id='ChIJN1t_tDeuEmsRUsoyG83frY4'."
    return ToolDefinition(lookup, name, description, schema)


def place_details(
    *,
    provider: ProviderName | str = "auto",
    include_examples: bool = True,
    api_key: str | None = None,
    client: SearchClient | None = None,
    default_params: Mapping[str, Any] | None = None,
    timeout: float | None = None,
    mode: SearchResultMode | str = SearchResultMode.COMPACT,
    response_format: SearchResultFormat | str = SearchResultFormat.MARKDOWN,
    name: str = "place_details",
) -> Any:
    """Look up a business or landmark by its Google Maps place ID."""
    runtime = SearchRuntime(
        api_key=api_key,
        client=client,
        default_params=default_params,
        timeout=timeout,
        mode=mode,
        response_format=response_format,
        result_limit=None,
    )
    definition = _place_definition(
        name,
        "google_maps",
        runtime,
        "Look up a specific place's details by Google Maps place ID.",
        include_examples,
    )
    return as_provider_tool(definition, provider)


def place_reviews(
    *,
    provider: ProviderName | str = "auto",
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
    """Read Google Maps reviews for one place using its place ID."""
    runtime = SearchRuntime(
        api_key=api_key,
        client=client,
        default_params=default_params,
        timeout=timeout,
        mode=mode,
        response_format=response_format,
        result_limit=result_limit,
    )
    definition = _place_definition(
        name,
        "google_maps_reviews",
        runtime,
        "Read customer reviews for one place by Google Maps place ID.",
        include_examples,
    )
    return as_provider_tool(definition, provider)
