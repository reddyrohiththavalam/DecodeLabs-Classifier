# Project 4: AI Image Text Recognition

A Python OCR application that accepts an image, preprocesses it with OpenCV,
and recognizes text with Pytesseract. It supports adaptive thresholding and
Otsu thresholding. Recognition results are filtered by a default minimum
confidence of 80%.

## Requirements

- Python 3.10 or newer
- Tesseract OCR executable
- OpenCV and Pytesseract Python packages

Install the Python packages from the repository root:

```powershell
python -m pip install -r project_4/requirements.txt
```

Install the Tesseract executable separately. On Windows, use the official
Tesseract installer. The program checks `PATH` and the standard
`C:\Program Files\Tesseract-OCR` installation location automatically.

Verify that both the Python library and executable work:

```powershell
python project_4/recognize.py --check
```

The check generates a test image, runs OCR, and prints the Tesseract version
and recognized text.

## Run

Open the interactive interface:

```powershell
python project_4/recognize.py --gui
```

The interface lets you browse for an image, choose adaptive or Otsu
thresholding, set the minimum confidence, preview the original and processed
images, recognize text, copy the extracted text, and verify Tesseract.

Recognize text from an image:

```powershell
python project_4/recognize.py "path\to\image.png"
```

The application:

1. Loads the source image.
2. Converts it to grayscale.
3. Applies Gaussian blur.
4. Applies Gaussian adaptive thresholding by default.
5. Runs Pytesseract OCR.
6. Displays recognized text, confidence, and bounding-box coordinates.

Use a different confidence threshold:

```powershell
python project_4/recognize.py "path\to\image.png" --min-confidence 90
```

Use Otsu thresholding instead of the default adaptive threshold:

```powershell
python project_4/recognize.py "path\to\image.png" --threshold otsu
```

Show source and preprocessed images:

```powershell
python project_4/recognize.py "path\to\image.png" --show
```

Save the thresholded image:

```powershell
python project_4/recognize.py "path\to\image.png" --save-preprocessed "processed.png"
```

Print machine-readable results:

```powershell
python project_4/recognize.py "path\to\image.png" --json
```

Sample images and demonstration screenshots are stored in:

```text
project_4/
├── sample_images/
│   ├── book_page.png
│   ├── book_page_processed.png
│   ├── uneven_lighting.png
│   └── uneven_lighting_processed.png
└── screenshots/
    ├── project4_demo.png
    └── pytest_success.png
```

## Test

From the `project_4` directory, run all five automated tests with pytest:

```powershell
python -m pytest -v
```
