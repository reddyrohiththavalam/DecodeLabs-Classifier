"""TF-IDF and cosine-similarity recommendation logic."""

from dataclasses import dataclass
from collections.abc import Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .data import TechStack, get_tech_stacks


@dataclass(frozen=True)
class Recommendation:
    """A ranked recommendation and its similarity score."""

    name: str
    category: str
    description: str
    score: float
    matched_tags: tuple[str, ...]
    difficulty: str
    ideal_for: str
    learning_path: tuple[str, ...]


class TechStackRecommender:
    """Recommend technology stacks from user preference text."""

    def __init__(self, catalog: Sequence[TechStack] | None = None) -> None:
        self.catalog = tuple(catalog if catalog is not None else get_tech_stacks())
        if not self.catalog:
            raise ValueError("The technology stack catalog cannot be empty.")

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        item_texts = [item.searchable_text() for item in self.catalog]
        self.item_vectors = self.vectorizer.fit_transform(item_texts)

    def recommend(
        self, preferences: Sequence[str], top_n: int = 5
    ) -> list[Recommendation]:
        """Return the top-N stacks ranked by cosine similarity."""
        if not isinstance(top_n, int) or isinstance(top_n, bool):
            raise ValueError("top_n must be an integer.")
        if top_n < 1:
            raise ValueError("top_n must be at least 1.")

        cleaned = self._normalize_preferences(preferences)
        if len(cleaned) < 3:
            raise ValueError("Enter at least three preferences.")

        user_vector = self.vectorizer.transform([" ".join(cleaned)])
        scores = cosine_similarity(user_vector, self.item_vectors).flatten()
        ranked_indexes = sorted(
            range(len(self.catalog)),
            key=lambda index: (-scores[index], index),
        )

        return [
            Recommendation(
                name=self.catalog[index].name,
                category=self.catalog[index].category,
                description=self.catalog[index].description,
                score=float(scores[index]),
                matched_tags=self._matched_tags(cleaned, self.catalog[index]),
                difficulty=self.catalog[index].difficulty,
                ideal_for=self.catalog[index].ideal_for,
                learning_path=self.catalog[index].learning_path,
            )
            for index in ranked_indexes[:top_n]
        ]

    @staticmethod
    def _normalize_preferences(preferences: Sequence[str]) -> list[str]:
        """Normalize inputs and remove duplicates without changing their order."""
        normalized = []
        seen = set()

        for preference in preferences:
            if not isinstance(preference, str):
                raise ValueError("Each preference must be text.")

            clean = " ".join(preference.strip().casefold().split())
            if not clean:
                raise ValueError("Each preference must contain text.")
            if clean not in seen:
                normalized.append(clean)
                seen.add(clean)

        return normalized

    @staticmethod
    def _matched_tags(
        preferences: Sequence[str], stack: TechStack
    ) -> tuple[str, ...]:
        """Return catalog tags directly mentioned by the user."""
        return tuple(
            tag
            for tag in stack.tags
            if tag.casefold() in preferences
        )
