import argparse
import csv
import random
import logging
from pathlib import Path

from matcher.eval import evaluate, optimize_threshold
from matcher.name_matcher import (
    ExactMatchScorer,
    JaccardSimilarityScorer,
    LevenshteinScorer
)
from matcher.utils.parse_tsv import TsvIterator
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)


def setup_logging():
    """Configure logging to the terminal and logs.txt."""

    log_file = Path(__file__).resolve().parents[2] / "logs.txt"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file, mode="a"),
            logging.StreamHandler()
        ]
    )


def split_data(
    input_file="data/annotated-index.tsv",
    train_file="data/annotated-index-train.tsv",
    test_file="data/annotated-index-test.tsv",
    seed=5400
):
    """Split data 80/20 based on unique query names."""

    # Find unique query names
    unique_names = set()

    with open(input_file, "r", encoding="utf-8") as file:
        reader = csv.reader(file, delimiter="\t")

        for row in reader:
            unique_names.add(row[0])

    # Shuffle names with a fixed seed
    rng = random.Random(seed)
    unique_names = sorted(unique_names)
    rng.shuffle(unique_names)

    # Split 80/20
    split_index = int(0.8 * len(unique_names))

    train_names = set(unique_names[:split_index])

    # Write comparisons into training and testing files
    with open(input_file, "r", encoding="utf-8") as infile, \
         open(train_file, "w", encoding="utf-8", newline="") as train, \
         open(test_file, "w", encoding="utf-8", newline="") as test:

        reader = csv.reader(infile, delimiter="\t")
        train_writer = csv.writer(train, delimiter="\t")
        test_writer = csv.writer(test, delimiter="\t")

        for row in reader:
            if row[0] in train_names:
                train_writer.writerow(row)
            else:
                test_writer.writerow(row)

    print(f"Training names: {len(train_names)}")
    print(f"Testing names: {len(unique_names) - len(train_names)}")
    print("Training and testing files created successfully!")


def sample_data(
    input_file,
    output_file,
    fraction=0.1,
    seed=5400
):
    """Randomly sample a fraction of the dataset."""

    rng = random.Random(seed)

    # Count the total number of rows
    with open(input_file, "r", encoding="utf-8") as file:
        total_rows = sum(1 for row in file)

    # Randomly select 10% of the row indices
    sample_size = int(total_rows * fraction)

    selected_indices = set(
        rng.sample(range(total_rows), sample_size)
    )

    # Write selected rows to a new file
    with open(input_file, "r", encoding="utf-8") as infile, \
         open(output_file, "w", encoding="utf-8", newline="") as outfile:

        reader = csv.reader(infile, delimiter="\t")
        writer = csv.writer(outfile, delimiter="\t")

        for index, row in enumerate(reader):
            if index in selected_indices:
                writer.writerow(row)

    print(f"Original rows: {total_rows:,}")
    print(f"Sampled rows: {sample_size:,}")
    print(f"Sample saved to: {output_file}")


def evaluate_exact_match(
    test_file="data/annotated-index-test-sample.tsv"
):
    """Evaluate exact name matching on the test dataset."""

    y_true = []
    y_pred = []

    for comparison in TsvIterator(test_file):

        scorer = ExactMatchScorer(
            comparison.name1,
            comparison.name2
        )

        predicted_score = scorer.score(
            comparison.name1,
            comparison.name2
        )

        y_true.append(comparison.label)
        y_pred.append(int(predicted_score))

    results = (y_true, y_pred)

    precision = evaluate(results, "precision")
    recall = evaluate(results, "recall")
    f1 = evaluate(results, "f1")

    print("\nExact Match Evaluation (Test Set)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")


def evaluate_jaccard(
    test_file="data/annotated-index-test-sample.tsv",
    threshold=0.5
):
    """Evaluate Jaccard similarity on the test dataset."""

    y_true = []
    y_pred = []

    for comparison in TsvIterator(test_file):

        scorer = JaccardSimilarityScorer(
            comparison.name1,
            comparison.name2,
            threshold=threshold
        )

        predicted_score = scorer.score(
            comparison.name1,
            comparison.name2
        )

        predicted_label = int(
            predicted_score >= scorer.threshold
        )

        y_true.append(comparison.label)
        y_pred.append(predicted_label)

    results = (y_true, y_pred)

    precision = evaluate(results, "precision")
    recall = evaluate(results, "recall")
    f1 = evaluate(results, "f1")

    print(f"\nJaccard Similarity Evaluation (Threshold: {threshold:.4f})")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")


def find_jaccard_threshold(
    train_file="data/annotated-index-train-sample.tsv"
):
    """Determine the optimal Jaccard similarity threshold."""

    logger.info("Starting Jaccard training scoring")
    logger.info("Training dataset: %s", train_file)

    y_true = []
    y_scores = []

    for count, comparison in enumerate(
        TsvIterator(train_file), start=1
    ):
        scorer = JaccardSimilarityScorer(
            comparison.name1,
            comparison.name2
        )

        score = scorer.score(
            comparison.name1,
            comparison.name2
        )

        y_true.append(comparison.label)
        y_scores.append(score)

        if count % 10000 == 0:
            logger.info(
                "Jaccard training: scored %s name pairs",
                f"{count:,}"
            )

    logger.info(
        "Finished Jaccard training scoring: %s name pairs",
        f"{len(y_scores):,}"
    )

    best_threshold = optimize_threshold(
        y_true,
        y_scores,
        "Jaccard"
    )

    logger.info(
        "Optimal Jaccard threshold: %.4f",
        best_threshold
    )

    print(f"\nOptimal Jaccard threshold: {best_threshold:.4f}")

    return best_threshold


def evaluate_levenshtein(
    test_file="data/annotated-index-test-sample.tsv",
    threshold=0.5
):
    """Evaluate Levenshtein similarity on the test dataset."""

    y_true = []
    y_pred = []

    for comparison in TsvIterator(test_file):

        scorer = LevenshteinScorer(
            comparison.name1,
            comparison.name2,
            threshold=threshold
        )

        predicted_score = scorer.score(
            comparison.name1,
            comparison.name2
        )

        predicted_label = int(
            predicted_score >= scorer.threshold
        )

        y_true.append(comparison.label)
        y_pred.append(predicted_label)

    results = (y_true, y_pred)

    precision = evaluate(results, "precision")
    recall = evaluate(results, "recall")
    f1 = evaluate(results, "f1")

    print(f"\nLevenshtein Evaluation (Threshold: {threshold:.4f})")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")


def find_levenshtein_threshold(
    train_file="data/annotated-index-train-sample.tsv"
):
    """Determine the optimal Levenshtein similarity threshold."""

    logger.info("Starting Levenshtein training scoring")
    logger.info("Training dataset: %s", train_file)

    y_true = []
    y_scores = []

    for count, comparison in enumerate(
        TsvIterator(train_file), start=1
    ):
        scorer = LevenshteinScorer(
            comparison.name1,
            comparison.name2
        )

        score = scorer.score(
            comparison.name1,
            comparison.name2
        )

        y_true.append(comparison.label)
        y_scores.append(score)

        if count % 10000 == 0:
            logger.info(
                "Levenshtein training: scored %s name pairs",
                f"{count:,}"
            )

    logger.info(
        "Finished Levenshtein training scoring: %s name pairs",
        f"{len(y_scores):,}"
    )

    best_threshold = optimize_threshold(
        y_true,
        y_scores,
        "Levenshtein"
    )

    logger.info(
        "Optimal Levenshtein threshold: %.4f",
        best_threshold
    )

    print(f"\nOptimal Levenshtein threshold: {best_threshold:.4f}")

    return best_threshold


def fit_tfidf_vectorizer(
    train_file="data/annotated-index-train-sample.tsv",
    ngram_range=(1, 4)
):
    """Fit a TF-IDF vectorizer using unique training names."""

    if (
        not isinstance(ngram_range, (tuple, list))
        or len(ngram_range) != 2
        or not all(type(n) is int for n in ngram_range)
        or not 1 <= ngram_range[0] <= ngram_range[1] <= 4
    ):
        raise ValueError(
            "ngram_range must contain two integers between 1 and 4 "
            "in ascending order."
    )

    unique_names = set()

    for comparison in TsvIterator(train_file):
        unique_names.add(comparison.name1)
        unique_names.add(comparison.name2)

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=ngram_range
    )

    vectorizer.fit(sorted(unique_names))

    print(f"Unique training names: {len(unique_names):,}")
    print(f"TF-IDF vocabulary size: {len(vectorizer.vocabulary_):,}")

    return vectorizer

def get_tfidf_scores(file_path, vectorizer):
    """Calculate TF-IDF cosine similarity scores for a dataset."""

    logger.info("Starting TF-IDF cosine similarity scoring")
    logger.info("Dataset: %s", file_path)

    comparisons = list(TsvIterator(file_path))

    # Collect unique names
    unique_names = sorted({
        name
        for comparison in comparisons
        for name in (comparison.name1, comparison.name2)
    })

    # Transform each unique name once
    vectors = vectorizer.transform(unique_names)

    # Map each name to its vector index
    name_to_index = {
        name: index
        for index, name in enumerate(unique_names)
    }

    y_true = []
    y_scores = []

    # Calculate cosine similarity in batches
    batch_size = 10000

    for start in range(0, len(comparisons), batch_size):
        batch = comparisons[start:start + batch_size]

        indices1 = [
            name_to_index[c.name1] for c in batch
        ]

        indices2 = [
            name_to_index[c.name2] for c in batch
        ]

        scores = vectors[indices1].multiply(
            vectors[indices2]
        ).sum(axis=1).A1

        y_true.extend(c.label for c in batch)
        y_scores.extend(scores.tolist())

        logger.info(
            "TF-IDF: scored %s name pairs",
            f"{len(y_scores):,}"
        )

    logger.info(
        "Finished TF-IDF scoring: %s name pairs",
        f"{len(y_scores):,}"
    )

    return y_true, y_scores

def find_tfidf_threshold(
    train_file="data/annotated-index-train-sample.tsv",
    ngram_range=(1, 4)
):
    """Find the optimal TF-IDF cosine similarity threshold."""

    # Fit the vectorizer on training names
    vectorizer = fit_tfidf_vectorizer(
        train_file,
        ngram_range
    )

    # Calculate training similarity scores
    y_true, y_scores = get_tfidf_scores(
        train_file,
        vectorizer
    )

    # Determine the optimal threshold
    best_threshold = optimize_threshold(
        y_true,
        y_scores,
        "Cosine"
    )

    logger.info(
        "Optimal cosine similarity threshold: %.4f",
        best_threshold
    )

    print(f"\nOptimal cosine similarity threshold: {best_threshold:.4f}")

    return best_threshold, vectorizer

def evaluate_tfidf(
    vectorizer,
    test_file="data/annotated-index-test-sample.tsv",
    threshold=0.5
):
    """Evaluate TF-IDF cosine similarity on the test dataset."""

    # Calculate similarity scores on the test dataset
    y_true, y_scores = get_tfidf_scores(
        test_file,
        vectorizer
    )

    # Convert similarity scores into predicted labels
    y_pred = [
        int(score >= threshold)
        for score in y_scores
    ]

    results = (y_true, y_pred)

    precision = evaluate(results, "precision")
    recall = evaluate(results, "recall")
    f1 = evaluate(results, "f1")

    print(f"\nCosine Similarity Evaluation (Threshold: {threshold:.4f})")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")


def run_matcher(
    file_path,
    scorer_class,
    threshold=0.5,
    evaluate_results=False,
    print_results=False
):
    """Run a matching algorithm on a dataset."""

    logger.info("Starting scoring with %s", scorer_class.__name__)
    logger.info("Dataset: %s", file_path)
    logger.info("Threshold: %.4f", threshold)

    y_true = []
    y_pred = []
    count = 0

    for comparison in TsvIterator(file_path):
        scorer = scorer_class(
            comparison.name1,
            comparison.name2,
            threshold=threshold
        )

        comparison.score = scorer.score(
            comparison.name1,
            comparison.name2
        )

        predicted_label = int(comparison.score >= threshold)

        count += 1

        if count % 10000 == 0:
            logger.info("Scored %s name pairs", f"{count:,}")

        if evaluate_results:
            y_true.append(comparison.label)
            y_pred.append(predicted_label)

        if print_results:
            print(comparison)

    logger.info(
        "Finished scoring %s name pairs",
        f"{count:,}"
    )

    if evaluate_results:
        results = (y_true, y_pred)

        print(f"\nScorer: {scorer_class.__name__}")
        print(f"Threshold: {threshold:.4f}")
        print(f"Precision: {evaluate(results, 'precision'):.4f}")
        print(f"Recall:    {evaluate(results, 'recall'):.4f}")
        print(f"F1:        {evaluate(results, 'f1'):.4f}")


def main():
    """Parse command-line arguments and run the selected matcher."""

    setup_logging()

    parser = argparse.ArgumentParser(
        description="Fuzzy name matching and evaluation"
    )

    parser.add_argument(
        "-f", "--file",
        default="data/annotated-index-test-sample.tsv",
        help="Path to the dataset"
    )

    parser.add_argument(
        "-s", "--scorer",
        choices=["exact", "jaccard", "levenshtein", "tfidf"],
        default="exact",
        help="Name-matching algorithm"
    )

    parser.add_argument(
        "-t", "--threshold",
        type=float,
        default=0.5,
        help="Similarity threshold"
    )

    parser.add_argument(
        "--ngram-range",
        type=int,
        nargs=2,
        default=(1, 4),
        metavar=("MIN", "MAX"),
        help="Character n-gram range for TF-IDF"
    )

    parser.add_argument(
        "-e", "--evaluate",
        action="store_true",
        help="Calculate precision, recall, and F1"
    )

    parser.add_argument(
        "-p", "--print-results",
        action="store_true",
        help="Print individual name comparisons"
    )

    parser.add_argument(
        "--optimize",
        action="store_true",
        help="Optimize threshold using training data"
    )

    parser.add_argument(
        "--split",
        action="store_true",
        help="Create training and testing datasets"
    )

    args = parser.parse_args()

    # Validate threshold
    if not 0 < args.threshold <= 1:
        parser.error(
            "Threshold must be greater than 0 and at most 1."
        )

    # Split the original dataset if requested
    if args.split:
        split_data()
        return

    # Handle TF-IDF cosine similarity
    if args.scorer == "tfidf":

        ngram_range = tuple(args.ngram_range)

        if args.optimize:
            threshold, vectorizer = find_tfidf_threshold(
                ngram_range=ngram_range
            )
        else:
            threshold = args.threshold

            vectorizer = fit_tfidf_vectorizer(
                ngram_range=ngram_range
            )

        if args.evaluate or args.optimize:
            evaluate_tfidf(
                vectorizer,
                test_file=args.file,
                threshold=threshold
            )

        if args.print_results:
            _, scores = get_tfidf_scores(
                args.file,
                vectorizer
            )

            for comparison, score in zip(
                TsvIterator(args.file), scores
            ):
                comparison.score = score
                print(comparison)

        return

    # Available scoring algorithms
    scorers = {
        "exact": ExactMatchScorer,
        "jaccard": JaccardSimilarityScorer,
        "levenshtein": LevenshteinScorer
    }

    threshold = args.threshold

    # Optimize threshold using sampled training data
    if args.optimize:

        if args.scorer == "jaccard":
            threshold = find_jaccard_threshold()

        elif args.scorer == "levenshtein":
            threshold = find_levenshtein_threshold()

        else:
            parser.error(
                "Exact matching does not require optimization."
            )

    # Run selected matching algorithm
    run_matcher(
        file_path=args.file,
        scorer_class=scorers[args.scorer],
        threshold=threshold,
        evaluate_results=args.evaluate or args.optimize,
        print_results=args.print_results
    )


if __name__ == "__main__":
    main()
