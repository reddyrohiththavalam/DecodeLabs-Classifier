import unittest
from contextlib import redirect_stdout
from io import StringIO
import json

from recommendation_project.cli import main
from recommendation_project.recommender import TechStackRecommender


class RecommenderTests(unittest.TestCase):
    def setUp(self):
        self.recommender = TechStackRecommender()

    def test_relevant_preferences_rank_data_science_first(self):
        recommendations = self.recommender.recommend(
            ["python", "machine learning", "statistics"], top_n=3
        )

        self.assertEqual(
            recommendations[0].name, "Data Science & Machine Learning"
        )

    def test_top_n_limits_result_count(self):
        recommendations = self.recommender.recommend(
            ["python", "sql", "analytics"], top_n=2
        )

        self.assertEqual(len(recommendations), 2)

    def test_recommender_requires_three_preferences(self):
        with self.assertRaisesRegex(ValueError, "at least three"):
            self.recommender.recommend(["python", "sql"])

    def test_recommender_rejects_boolean_top_n(self):
        with self.assertRaisesRegex(ValueError, "integer"):
            self.recommender.recommend(
                ["python", "sql", "analytics"], top_n=True
            )

    def test_recommender_rejects_empty_preference(self):
        with self.assertRaisesRegex(ValueError, "contain text"):
            self.recommender.recommend(["python", "", "sql"])

    def test_duplicate_preferences_do_not_count_as_three_inputs(self):
        with self.assertRaisesRegex(ValueError, "at least three"):
            self.recommender.recommend(["python", " Python ", "sql"])

    def test_recommendation_exposes_explanation_metadata(self):
        recommendation = self.recommender.recommend(
            ["python", "machine learning", "statistics"], top_n=1
        )[0]

        self.assertIn("machine learning", recommendation.matched_tags)
        self.assertTrue(recommendation.learning_path)

    def test_json_cli_returns_machine_readable_results(self):
        output = StringIO()

        with redirect_stdout(output):
            main(["python", "sql", "analytics", "--top-n", "1", "--json"])

        results = json.loads(output.getvalue())
        self.assertEqual(len(results), 1)
        self.assertIn("learning_path", results[0])


if __name__ == "__main__":
    unittest.main()
