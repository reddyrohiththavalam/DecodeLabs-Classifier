import unittest

import pandas as pd

from classification_project.preprocessing import make_preprocessor


class PreprocessingTests(unittest.TestCase):
    def test_preprocessor_handles_mixed_feature_types(self):
        features = pd.DataFrame(
            {
                "number": [1.0, 2.0, None],
                "category": ["A", "B", None],
            }
        )

        transformed = make_preprocessor(features).fit_transform(features)

        self.assertEqual(transformed.shape[0], 3)
        self.assertGreaterEqual(transformed.shape[1], 2)


if __name__ == "__main__":
    unittest.main()
