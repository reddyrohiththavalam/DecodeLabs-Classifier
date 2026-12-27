# Project 3: AI Recommendation Logic

A professional, content-based "Tech Stack Recommender" that accepts at least
three skills/interests, converts the catalog and preferences into TF-IDF
vectors, and ranks stacks using cosine similarity. Results include match
confidence, exact skill matches, difficulty, ideal audience, and a suggested
learning path.

## Project structure

```text
project_3/
├── recommend.py                  # Backward-compatible entry point
├── recommendation_project/
│   ├── cli.py                    # Interactive/argument-based CLI
│   ├── data.py                   # Technology stack catalog
│   └── recommender.py            # TF-IDF and cosine-similarity logic
├── tests/
├── requirements.txt
└── README.md
```

## Setup

From the repository root:

```powershell
python -m pip install -r project_3/requirements.txt
```

## Run

Interactive mode:

```powershell
python project_3/recommend.py
```

Argument mode (each preference is a separate argument):

```powershell
python project_3/recommend.py "python" "machine learning" "statistics" --top-n 3
```

Show explanation metadata:

```powershell
python project_3/recommend.py "python" "machine learning" "statistics" --explain
```

Get machine-readable output for automation:

```powershell
python project_3/recommend.py "python" "sql" "analytics" --top-n 3 --json
```

Comma-separated preferences are also accepted:

```powershell
python project_3/recommend.py "python,machine learning,statistics" --top-n 3
```

The recommender validates that at least three unique preferences are supplied,
normalizes text, removes duplicates, and returns no more than `--top-n`
results. Scores are cosine-similarity values displayed as match percentages.

## Test

From the `project_3` directory:

```powershell
python -m unittest discover -s tests -v
```
