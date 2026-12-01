from pathlib import Path

import pytest
from matcher.bin.main import fit_tfidf_vectorizer
from matcher.name_matcher import (
    ExactMatchScorer,
    JaccardSimilarityScorer,
    LevenshteinScorer,
    TfidfScorer
)
from matcher.utils.parse_tsv import TsvIterator


TEST_FILE = Path(__file__).parent / "data" / "test_names.tsv"


def test_exact_match():
    """Test exact matching scores."""

    expected_scores = [1.0, 0.0, 0.0, 0.0, 0.0]

    comparisons = list(TsvIterator(str(TEST_FILE)))

    assert len(comparisons) == len(expected_scores)

    for comparison, expected in zip(comparisons, expected_scores):
        scorer = ExactMatchScorer(
            comparison.name1,
            comparison.name2
        )

        score = scorer.score(
            comparison.name1,
            comparison.name2
        )

        assert score == expected


def test_jaccard_similarity():
    """Test Jaccard similarity scores."""

    expected_scores = [1.0, 0.0, 2/3, 0.5, 0.75]

    comparisons = list(TsvIterator(str(TEST_FILE)))

    assert len(comparisons) == len(expected_scores)

    for comparison, expected in zip(comparisons, expected_scores):
        scorer = JaccardSimilarityScorer(
            comparison.name1,
            comparison.name2
        )

        score = scorer.score(
            comparison.name1,
            comparison.name2
        )

        assert score == pytest.approx(expected)


def test_levenshtein_similarity():
    """Test normalized Levenshtein similarity scores."""

    expected_scores = [1.0, 0.0, 0.8, 2/3, 0.75]

    comparisons = list(TsvIterator(str(TEST_FILE)))

    assert len(comparisons) == len(expected_scores)

    for comparison, expected in zip(comparisons, expected_scores):
        scorer = LevenshteinScorer(
            comparison.name1,
            comparison.name2
        )

        score = scorer.score(
            comparison.name1,
            comparison.name2
        )

        assert score == pytest.approx(expected)


def test_tfidf_similarity():
    """Test cosine similarity scores and n-gram validation."""

    comparisons = list(TsvIterator(str(TEST_FILE)))

    assert len(comparisons) == 5

    scores = []

    for comparison in comparisons:
        scorer = TfidfScorer(
            comparison.name1,
            comparison.name2
        )

        score = scorer.score(
            comparison.name1,
            comparison.name2
        )

        assert 0 <= score <= 1 + 1e-9

        scores.append(score)

    # Identical names
    assert scores[0] == pytest.approx(1.0)

    # Completely different names
    assert scores[1] == pytest.approx(0.0)

    # Partially similar names
    for score in scores[2:]:
        assert 0 < score < 1

    # Invalid n-gram ranges
    for invalid_range in [(0, 4), (4, 2), (1, 5)]:
        with pytest.raises(ValueError):
            TfidfScorer(
                comparisons[2].name1,
                comparisons[2].name2,
                ngram_range=invalid_range
            )


@pytest.mark.parametrize(
    "ngram_range",
    [
        (0, 4),
        (1, 5),
        (4, 2),
        (1,),
        (1.5, 3),
        None,
        3,
        (True, 4),
    ],
)
def test_invalid_ngram_range(ngram_range):
    """Verify that invalid n-gram ranges raise a ValueError."""
    with pytest.raises(ValueError, match="ngram_range"):
        fit_tfidf_vectorizer(ngram_range=ngram_range)