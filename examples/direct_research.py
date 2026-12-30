# Run: uv run --isolated --no-project --with . --with python-dotenv examples/direct_research.py papers "battery recycling"  # noqa: E501
"""Run a single research tool or follow a selected search result."""

import argparse
import json

from dotenv import load_dotenv

from serpapi_search_tools import (
    ai_search,
    forums_search,
    jobs_search,
    maps_search,
    place_details,
    place_reviews,
    product_details,
    scholar_search,
    shopping_search,
    youtube_transcript,
)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task", choices=["papers", "forums", "jobs", "ai", "video", "place", "product"]
    )
    parser.add_argument("query", help="Keywords, or a YouTube URL for video")
    args = parser.parse_args()
    if args.task == "place":
        find = maps_search(provider="function", response_format="json")
        results = json.loads(find(query=args.query)).get("local_results", [])
        place_id = next((p["place_id"] for p in results if p.get("place_id")), None)
        if not place_id:
            raise SystemExit("No matching place ID found.")
        print(place_details(provider="function")(place_id=place_id))
        print(place_reviews(provider="function", result_limit=3)(place_id=place_id))
    elif args.task == "product":
        search = shopping_search(provider="function", response_format="json", result_limit=5)
        items = json.loads(search(query=args.query, engine="google_shopping")).get(
            "shopping_results", []
        )
        product_id = next((p["product_id"] for p in items if p.get("product_id")), None)
        if not product_id:
            raise SystemExit("No matching Google Shopping product ID found.")
        print(product_details(provider="function")(product_id=str(product_id)))
    elif args.task == "video":
        print(youtube_transcript(provider="function", result_limit=10)(video_id=args.query))
    else:
        searches = {
            "papers": scholar_search(provider="function", result_limit=3),
            "forums": forums_search(provider="function", result_limit=3),
            "jobs": jobs_search(provider="function", result_limit=3),
            "ai": ai_search(provider="function"),
        }
        print(searches[args.task](query=args.query))


if __name__ == "__main__":
    main()
