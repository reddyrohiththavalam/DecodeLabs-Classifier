import unittest
from unittest.mock import patch

import cv2
import numpy as np

from recognition_project.processor import preprocess_image, recognize_image


class ProcessorTests(unittest.TestCase):
    def test_adaptive_preprocessing_creates_binary_grayscale_image(self):
        source = np.full((120, 180, 3), 255, dtype=np.uint8)
        source[30:90, 40:140] = 0

        processed = preprocess_image(source, threshold_method="adaptive")

        self.assertEqual(processed.shape, (120, 180))
        self.assertEqual(set(np.unique(processed)), {0, 255})

        with self.assertRaisesRegex(ValueError, "Threshold method"):
            preprocess_image(source, threshold_method="invalid")

    def test_recognition_filters_results_below_confidence_threshold(self):
        data = {
            "text": ["HELLO", "low", ""],
            "conf": ["95", "79", "90"],
            "left": [0, 10, 20],
            "top": [0, 10, 20],
            "width": [100, 10, 10],
            "height": [20, 10, 10],
        }

        with patch(
            "recognition_project.processor.pytesseract.image_to_data",
            return_value=data,
        ):
            results = recognize_image(
                np.zeros((20, 20), dtype=np.uint8),
                min_confidence=80,
            )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].text, "HELLO")
        self.assertEqual(results[0].confidence, 95)

    def test_confidence_must_be_between_zero_and_one_hundred(self):
        with self.assertRaisesRegex(ValueError, "between 0 and 100"):
            recognize_image(
                np.zeros((20, 20), dtype=np.uint8), min_confidence=101
            )


if __name__ == "__main__":
    unittest.main()
