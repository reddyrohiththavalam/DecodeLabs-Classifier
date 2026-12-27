"""Command-line interface for the OCR project."""

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

import cv2
from pytesseract import TesseractError, TesseractNotFoundError

from .processor import (
    Recognition,
    check_tesseract,
    load_image,
    preprocess_image,
    recognize_image,
)


def confidence(value: str) -> float:
    """Parse an OCR confidence percentage."""
    parsed = float(value)
    if not 0 <= parsed <= 100:
        raise argparse.ArgumentTypeError("must be between 0 and 100")
    return parsed


def parse_args(args: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse OCR command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Recognize text in an image using OpenCV and Pytesseract."
    )
    parser.add_argument("image", nargs="?", help="Path to the source image")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify Tesseract and Pytesseract with a generated test image",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Open the interactive image recognition interface",
    )
    parser.add_argument(
        "--min-confidence",
        type=confidence,
        default=80,
        help="Minimum OCR confidence percentage (default: 80)",
    )
    parser.add_argument(
        "--language",
        default="eng",
        help="Tesseract language code (default: eng)",
    )
    parser.add_argument(
        "--threshold",
        choices=("adaptive", "otsu"),
        default="adaptive",
        help="Preprocessing threshold method (default: adaptive)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Print machine-readable recognition results",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show source and preprocessed images in OpenCV windows",
    )
    parser.add_argument(
        "--save-preprocessed",
        type=Path,
        help="Save the thresholded image to this path",
    )
    return parser.parse_args(args)


def _serialize(recognitions: list[Recognition]) -> list[dict[str, object]]:
    return [
        {
            "text": item.text,
            "confidence": item.confidence,
            "box": {
                "left": item.left,
                "top": item.top,
                "width": item.width,
                "height": item.height,
            },
        }
        for item in recognitions
    ]


def _show_images(source: object, processed: object) -> None:
    cv2.imshow("Source image", source)
    cv2.imshow("Preprocessed image", processed)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main(args: Sequence[str] | None = None) -> None:
    """Run OCR or verify the Tesseract installation."""
    arguments = parse_args(args)

    if arguments.gui:
        from .gui import launch_gui

        launch_gui()
        return

    if arguments.check:
        try:
            version, recognized = check_tesseract()
        except (TesseractNotFoundError, TesseractError, RuntimeError) as error:
            raise SystemExit(f"Tesseract check failed: {error}") from error
        print(f"Pytesseract check passed (Tesseract {version})")
        print(f"Generated test image recognized: {recognized}")
        return

    image_path = arguments.image
    if not image_path:
        image_path = input("Image path: ").strip()
    if not image_path:
        raise SystemExit("Error: an image path is required")

    try:
        source = load_image(image_path)
        processed = preprocess_image(
            source, threshold_method=arguments.threshold
        )
        recognitions = recognize_image(
            processed,
            min_confidence=arguments.min_confidence,
            language=arguments.language,
        )
    except (
        ValueError,
        TesseractNotFoundError,
        TesseractError,
    ) as error:
        raise SystemExit(f"Error: {error}") from error

    if arguments.save_preprocessed:
        if not cv2.imwrite(str(arguments.save_preprocessed), processed):
            raise SystemExit(
                f"Error: could not save preprocessed image: "
                f"{arguments.save_preprocessed}"
            )

    if arguments.show:
        _show_images(source, processed)

    if arguments.json_output:
        print(
            json.dumps(
                {
                    "image": str(image_path),
                    "minimum_confidence": arguments.min_confidence,
                    "threshold_method": arguments.threshold,
                    "recognitions": _serialize(recognitions),
                },
                indent=2,
            )
        )
        return

    print(f"Recognition results for {image_path}")
    print(f"Minimum confidence: {arguments.min_confidence:.0f}%")
    if not recognitions:
        print("No text met the confidence threshold.")
        return

    for item in recognitions:
        print(
            f"- {item.text} ({item.confidence:.1f}% confidence) "
            f"[x={item.left}, y={item.top}, "
            f"w={item.width}, h={item.height}]"
        )
