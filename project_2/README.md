# Project 2: Data Classification

A structured supervised-learning project that compares several classifiers,
uses cross-validation for hyperparameter tuning, and evaluates the best model
on held-out data.

## Project structure

```text
project_2/
├── classify.py                    # Backward-compatible entry point
├── classification_project/
│   ├── cli.py                     # Command-line workflow
│   ├── data.py                    # Dataset loading and summaries
│   ├── preprocessing.py           # Numeric/categorical preprocessing
│   ├── models.py                  # Classifier candidates and grids
│   ├── pipeline.py                # Training orchestration
│   └── evaluation.py              # Metrics and reporting
├── tests/                         # Unit tests
├── requirements.txt
└── README.md
```

## Setup

From the repository root:

```powershell
python -m pip install -r project_2/requirements.txt
```

## Run

```powershell
python project_2/classify.py
```

To run the package module from the `project_2` directory:

```powershell
python -m classification_project
```

The program loads `dataset.csv` when present, otherwise it uses the repository
Excel dataset. If neither exists, it falls back to the scikit-learn Iris dataset.

## Test

From the `project_2` directory:

```powershell
python -m unittest discover -s tests -v
```
