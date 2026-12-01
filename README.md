# DSAN 5400 Assignment 4 - Fuzzy Name Matching

## Project Overview

This project implements and evaluates four name-matching algorithms to determine whether two names refer to the same individual. The goal is to compare traditional string-matching methods with an approach based on TF-IDF representations of character n-grams.

The four matching algorithms are:

- **Exact Match:** Determines whether two names are identical.
- **Jaccard Similarity:** Measures the overlap between sets of characters.
- **Levenshtein Similarity:** Measures similarity based on the number of character edits required to transform one name into another.
- **TF-IDF Cosine Similarity:** Represents names using character n-grams and calculates the cosine similarity between their TF-IDF vectors.

Each algorithm is evaluated using precision, recall, and F1.

## Project Structure

```text
assignment4/
├── data/
├── matcher/
│   ├── __init__.py
│   ├── name_matcher.py
│   ├── bin/
│   │   ├── __init__.py
│   │   └── main.py
│   ├── eval/
│   │   ├── __init__.py
│   │   └── eval.py
│   └── utils/
│       ├── __init__.py
│       └── parse_tsv.py
├── tests/
│   ├── data/
│   │   └── test_names.tsv
│   └── test_matcher.py
├── README.md
├── discussion.md
├── environment.yml
├── setup.py
├── pytest.ini
├── .gitignore
├── logs.txt
├── jaccard_threshold.png
├── levenshtein_threshold.png
└── cosine_threshold.png
```

## Installation

From the root directory of the repository, create and activate the Conda environment:

```bash
conda env create -f environment.yml
conda activate assignment4
```

Install the project as an editable Python package:

```bash
python -m pip install -e .
```

Verify that the matcher package is installed:

```bash
python -c "import matcher; print(matcher.__file__)"
```

## Data

The original dataset contains 250 unique query names and 2,500,000 annotated name comparisons, including 861 positive matches.

The dataset is divided into training and testing sets using an 80/20 split based on unique query names. This ensures that no query names appear in both sets.

A random sample of 10% of each dataset is used for threshold optimization and evaluation. A fixed random seed of 5400 ensures reproducibility.

The data files should be placed in the `data/` directory. Large datasets are excluded from Git version control.

The annotated TSV files contain three columns without a header:

1. Query name
2. Index name
3. Binary match label (0 or 1)

### Creating the Training and Testing Sets

With `annotated-index.tsv` in the data directory, run:

```bash
python -m matcher.bin.main --split
```

### Creating the Sampled Datasets

```bash
python -c "from matcher.bin.main import sample_data; sample_data('data/annotated-index-train.tsv', 'data/annotated-index-train-sample.tsv')"
```

```bash
python -c "from matcher.bin.main import sample_data; sample_data('data/annotated-index-test.tsv', 'data/annotated-index-test-sample.tsv')"
```

## Usage

The command-line interface is implemented in `matcher/bin/main.py`.

To view all available arguments:

```bash
python -m matcher.bin.main --help
```

### Command-Line Arguments

| Argument | Description |
|---|---|
| `-f`, `--file` | Path to the input dataset |
| `-s`, `--scorer` | Matching algorithm: exact, jaccard, levenshtein, or tfidf |
| `-t`, `--threshold` | Similarity threshold (default: 0.5) |
| `-e`, `--evaluate` | Calculate precision, recall, and F1 |
| `-p`, `--print-results` | Print individual name comparisons |
| `--optimize` | Optimize the similarity threshold using training data |
| `--ngram-range` | Minimum and maximum character n-gram lengths (default: 1 4) |
| `--split` | Create the training and testing datasets |

By default, the program uses `data/annotated-index-test-sample.tsv` for evaluation.

### Exact Matching

```bash
python -m matcher.bin.main -s exact -e
```

### Jaccard Similarity

```bash
python -m matcher.bin.main -s jaccard -e
```

### Levenshtein Similarity

```bash
python -m matcher.bin.main -s levenshtein -e
```


### TF-IDF Cosine Similarity

```bash
python -m matcher.bin.main -s tfidf -e
```

To specify a custom character n-gram range:

```bash
python -m matcher.bin.main -s tfidf --ngram-range 2 3 -e
```

The n-gram range must contain two integers between 1 and 4 in ascending order. Invalid ranges raise a ValueError.

### Custom Threshold

```bash
python -m matcher.bin.main -s jaccard -t 0.7 -e
```

### Printing Individual Comparisons

```bash
python -m matcher.bin.main -f tests/data/test_names.tsv -s exact -p
```

## Threshold Optimization and Evaluation

Threshold optimization is performed using the sampled training dataset. The threshold that maximizes F1 is selected and subsequently evaluated on the sampled testing dataset.

To optimize the thresholds and evaluate each matching algorithm, run:

```bash
python -m matcher.bin.main -s jaccard --optimize -e
python -m matcher.bin.main -s levenshtein --optimize -e
python -m matcher.bin.main -s tfidf --optimize -e
```

The TF-IDF vectorizer is fitted using unique names from the sampled training dataset and applied to the testing dataset.

Precision and recall plots are generated for each optimized matching algorithm:

- [Jaccard Similarity](jaccard_threshold.png)
- [Levenshtein Similarity](levenshtein_threshold.png)
- [TF-IDF Cosine Similarity](cosine_threshold.png)

Detailed evaluation results, optimal thresholds, and comparisons between the four algorithms are provided in [discussion.md](discussion.md).


## Unit Testing

Unit tests are implemented using pytest. The tests evaluate all four matching algorithms and verify that invalid n-gram ranges raise the appropriate error.

To run the tests:

```bash
python -m pytest tests/ -v
```

Expected result:

```text
12 passed
```

## Logging

Logging messages report the beginning and end of scoring, as well as progress throughout the scoring process.

Logs are displayed in the terminal and saved to `logs.txt` in the root directory of the project.

## Dependencies

The primary dependencies for this project are:

- Python
- NumPy
- scikit-learn
- Matplotlib
- python-Levenshtein
- pytest
- setuptools

The environment configuration is provided in `environment.yml`, and package installation is configured in `setup.py`.
