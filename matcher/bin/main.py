import csv
import random
from matcher.eval import evaluate, optimize_threshold
from matcher.name_matcher import ExactMatchScorer, JaccardSimilarityScorer, LevenshteinScorer
from matcher.utils.parse_tsv import TsvIterator
import argparse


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


def evaluate_exact_match(
    test_file="data/annotated-index-test.tsv"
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
    test_file="data/annotated-index-test.tsv",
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

        predicted_label = int(predicted_score >= scorer.threshold)

        y_true.append(comparison.label)
        y_pred.append(predicted_label)

    results = (y_true, y_pred)

    precision = evaluate(results, "precision")
    recall = evaluate(results, "recall")
    f1 = evaluate(results, "f1")

    print(f"\nJaccard Similarity Evaluation (Threshold: {threshold})")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")


def find_jaccard_threshold(
    train_file="data/annotated-index-train.tsv"
):
    """Find the optimal Jaccard threshold using training data."""

    y_true = []
    y_scores = []

    for comparison in TsvIterator(train_file):
        scorer = JaccardSimilarityScorer(
            comparison.name1,
            comparison.name2
        )

        predicted_score = scorer.score(
            comparison.name1,
            comparison.name2
        )

        y_true.append(comparison.label)
        y_scores.append(predicted_score)

    best_threshold = optimize_threshold(
        y_true,
        y_scores,
        "Jaccard"
    )

    print(f"\nOptimal Jaccard threshold: {best_threshold:.4f}")

    return best_threshold


def evaluate_levenshtein(
    test_file="data/annotated-index-test.tsv",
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

        predicted_label = int(predicted_score >= scorer.threshold)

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
    train_file="data/annotated-index-train.tsv"
):
    """Find the optimal Levenshtein threshold using training data."""

    y_true = []
    y_scores = []

    for comparison in TsvIterator(train_file):
        scorer = LevenshteinScorer(
            comparison.name1,
            comparison.name2
        )

        predicted_score = scorer.score(
            comparison.name1,
            comparison.name2
        )

        y_true.append(comparison.label)
        y_scores.append(predicted_score)

    best_threshold = optimize_threshold(
        y_true,
        y_scores,
        "Levenshtein"
    )

    print(f"\nOptimal Levenshtein threshold: {best_threshold:.4f}")

    return best_threshold


def run_matcher(
    file_path,
    scorer_class,
    threshold=0.5,
    evaluate_results=False,
    print_results=False
):
    """Run a selected name-matching algorithm."""

    y_true = []
    y_pred = []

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

        if evaluate_results:
            y_true.append(comparison.label)
            y_pred.append(predicted_label)

        if print_results:
            print(comparison)

    if evaluate_results:
        results = (y_true, y_pred)

        print(f"\nScorer: {scorer_class.__name__}")
        print(f"Threshold: {threshold:.4f}")
        print(f"Precision: {evaluate(results, 'precision'):.4f}")
        print(f"Recall:    {evaluate(results, 'recall'):.4f}")
        print(f"F1:        {evaluate(results, 'f1'):.4f}")


def main():
    """Parse command-line arguments and run the selected matcher."""

    parser = argparse.ArgumentParser(
        description="Fuzzy name matching and evaluation"
    )

    parser.add_argument(
        "-f", "--file",
        default="data/annotated-index-test.tsv",
        help="Path to the dataset"
    )

    parser.add_argument(
        "-s", "--scorer",
        choices=["exact", "jaccard", "levenshtein"],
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

    if not 0 < args.threshold <= 1:
        parser.error("Threshold must be greater than 0 and at most 1.")

    if args.split:
        split_data()
        return

    scorers = {
        "exact": ExactMatchScorer,
        "jaccard": JaccardSimilarityScorer,
        "levenshtein": LevenshteinScorer
    }

    threshold = args.threshold

    if args.optimize:
        if args.scorer == "jaccard":
            threshold = find_jaccard_threshold()

        elif args.scorer == "levenshtein":
            threshold = find_levenshtein_threshold()

        else:
            parser.error("Exact matching does not require optimization.")

    run_matcher(
        file_path=args.file,
        scorer_class=scorers[args.scorer],
        threshold=threshold,
        evaluate_results=args.evaluate or args.optimize,
        print_results=args.print_results
    )


if __name__ == "__main__":
    split_data()
    evaluate_exact_match()
    evaluate_jaccard()
    best_threshold = find_jaccard_threshold()
    evaluate_jaccard(threshold=best_threshold)
    evaluate_levenshtein()
    best_levenshtein_threshold = find_levenshtein_threshold()
    evaluate_levenshtein(threshold=best_levenshtein_threshold)
    main()
