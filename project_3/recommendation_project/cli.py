"""Interactive command-line interface for the recommendation project."""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict

from .recommender import TechStackRecommender


def positive_int(value: str) -> int:
    """Parse a positive integer for argparse."""
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def parse_args(args: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line preferences and result count."""
    parser = argparse.ArgumentParser(
        description="Recommend technology stacks from three preferences."
    )
    parser.add_argument(
        "preferences",
        nargs="*",
        help="Three or more skills/interests, separated by spaces",
    )
    parser.add_argument(
        "--top-n",
        type=positive_int,
        default=5,
        help="Number of recommendations to show (default: 5)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Print machine-readable JSON",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Show matched skills and a suggested learning path",
    )
    return parser.parse_args(args)


def get_preferences(arguments: argparse.Namespace) -> list[str]:
    """Read preferences from arguments or prompt for three values."""
    if arguments.preferences:
        preferences = []
        for argument in arguments.preferences:
            preferences.extend(
                preference.strip()
                for preference in argument.split(",")
                if preference.strip()
            )
        return preferences

    print("Tech Stack Recommender")
    print("Enter three skills or interests:")
    preferences = []
    for number in range(1, 4):
        while True:
            preference = input(f"Preference {number}: ").strip()
            if preference:
                preferences.append(preference)
                break
            print("Please enter a non-empty preference.")
    return preferences


def main(args: Sequence[str] | None = None) -> None:
    """Run the recommender and print ranked suggestions."""
    arguments = parse_args(args)
    preferences = get_preferences(arguments)

    try:
        recommendations = TechStackRecommender().recommend(
            preferences, top_n=arguments.top_n
        )
    except ValueError as error:
        raise SystemExit(f"Error: {error}") from error

    if arguments.json_output:
        print(json.dumps([asdict(item) for item in recommendations], indent=2))
        return

    print("\nTop recommendations:")
    for rank, recommendation in enumerate(recommendations, start=1):
        print(
            f"{rank}. {recommendation.name} "
            f"({recommendation.category}) - "
            f"{recommendation.score:.0%} match"
        )
        print(f"   {recommendation.description}")
        if arguments.explain:
            matched = ", ".join(recommendation.matched_tags) or "No exact tag match"
            path = " -> ".join(recommendation.learning_path)
            print(f"   Matched skills: {matched}")
            print(f"   Difficulty: {recommendation.difficulty}")
            print(f"   Learning path: {path}")
            print(f"   Best for: {recommendation.ideal_for}")
