"""OpenCV preprocessing and Pytesseract OCR recognition."""

from dataclasses import dataclass
from pathlib import Path
import shutil

import cv2
import numpy as np
import pytesseract
from pytesseract import Output


@dataclass(frozen=True)
class Recognition:
    """A recognized text block and its OCR confidence."""

    text: str
    confidence: float
    left: int
    top: int
    width: int
    height: int


def load_image(image_path: str | Path) -> np.ndarray:
    """Load an image from disk and reject unreadable files."""
    path = Path(image_path)
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def preprocess_image(
    image: np.ndarray,
    *,
    threshold_method: str = "adaptive",
) -> np.ndarray:
    """Convert to grayscale, blur, and apply adaptive or Otsu thresholding."""
    if image.ndim not in (2, 3):
        raise ValueError("Image must be a two-dimensional or color image")

    if image.ndim == 3:
        grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        grayscale = image

    blurred = cv2.GaussianBlur(grayscale, (5, 5), 0)
    if threshold_method == "adaptive":
        return cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11,
            2,
        )
    if threshold_method == "otsu":
        _, thresholded = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        return thresholded

    raise ValueError(
        "Threshold method must be 'adaptive' or 'otsu'"
    )


def _validate_confidence(min_confidence: float) -> float:
    if isinstance(min_confidence, bool) or not isinstance(
        min_confidence, (int, float)
    ):
        raise ValueError("Minimum confidence must be a number")
    if not 0 <= min_confidence <= 100:
        raise ValueError("Minimum confidence must be between 0 and 100")
    return float(min_confidence)


def configure_tesseract() -> None:
    """Use PATH or the standard Windows installer location for Tesseract."""
    executable = shutil.which("tesseract")
    if executable:
        pytesseract.pytesseract.tesseract_cmd = executable
        return

    windows_path = Path(
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )
    if windows_path.exists():
        pytesseract.pytesseract.tesseract_cmd = str(windows_path)


def recognize_image(
    image: np.ndarray,
    *,
    min_confidence: float = 80,
    language: str = "eng",
) -> list[Recognition]:
    """Recognize text and keep detections at or above the confidence threshold."""
    configure_tesseract()
    threshold = _validate_confidence(min_confidence)
    data = pytesseract.image_to_data(
        image,
        lang=language,
        config="--psm 6",
        output_type=Output.DICT,
    )

    results: list[Recognition] = []
    for index, raw_text in enumerate(data["text"]):
        text = raw_text.strip()
        if not text:
            continue

        try:
            confidence = float(data["conf"][index])
        except (TypeError, ValueError):
            continue

        if confidence < threshold:
            continue

        results.append(
            Recognition(
                text=text,
                confidence=confidence,
                left=int(data["left"][index]),
                top=int(data["top"][index]),
                width=int(data["width"][index]),
                height=int(data["height"][index]),
            )
        )

    return results


def check_tesseract() -> tuple[str, str]:
    """Verify the Tesseract executable and OCR library with a generated image."""
    configure_tesseract()
    version = str(pytesseract.get_tesseract_version())
    image = np.full((160, 700, 3), 255, dtype=np.uint8)
    cv2.putText(
        image,
        "OCR TEST 123",
        (45, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        2,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )
    recognized = pytesseract.image_to_string(
        preprocess_image(image), lang="eng", config="--psm 7"
    ).strip()
    if not recognized:
        raise RuntimeError("Tesseract ran but did not recognize the test text")
    return version, recognized
