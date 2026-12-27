import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np

from recognition_project.cli import main
from recognition_project.processor import Recognition


class CliTests(unittest.TestCase):
    def test_json_cli_returns_recognition_data(self):
        source = np.zeros((20, 20, 3), dtype=np.uint8)
        processed = np.zeros((20, 20), dtype=np.uint8)
        recognition = Recognition("HELLO", 95, 0, 0, 100, 20)
        output = StringIO()

        with (
            patch("recognition_project.cli.load_image", return_value=source),
            patch(
                "recognition_project.cli.preprocess_image",
                return_value=processed,
            ),
            patch(
                "recognition_project.cli.recognize_image",
                return_value=[recognition],
            ),
            redirect_stdout(output),
        ):
            main(["sample.png", "--json"])

        result = json.loads(output.getvalue())
        self.assertEqual(result["recognitions"][0]["text"], "HELLO")
        self.assertEqual(result["recognitions"][0]["confidence"], 95)

    def test_check_cli_reports_library_and_tesseract_version(self):
        output = StringIO()

        with (
            patch(
                "recognition_project.cli.check_tesseract",
                return_value=("5.0.0", "OCR TEST 123"),
            ),
            redirect_stdout(output),
        ):
            main(["--check"])

        self.assertIn("Pytesseract check passed", output.getvalue())
        self.assertIn("OCR TEST 123", output.getvalue())


if __name__ == "__main__":
    unittest.main()
