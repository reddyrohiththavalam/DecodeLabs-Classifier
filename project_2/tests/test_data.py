import unittest

from classification_project.data import load_dataset


class DatasetTests(unittest.TestCase):
    def test_dataset_loads_with_at_least_two_classes(self):
        features, target, source = load_dataset()

        self.assertFalse(features.empty)
        self.assertGreaterEqual(target.nunique(), 2)
        self.assertTrue(source)


if __name__ == "__main__":
    unittest.main()
