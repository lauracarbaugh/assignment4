import Levenshtein
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class NameMatchScorer:
    """Interface for scoring putative name matches."""


    def __init__(self, name1, name2, threshold=0.5):
        self.name1 = name1
        self.name2 = name2
        self.threshold = threshold


    def __str__(self):
        return f"{self.name1} vs. {self.name2}"

    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            f"name1={self.name1!r}, name2={self.name2!r})"
        )

    def score(self, name1, name2):
        raise NotImplementedError(
            "Subclasses must implement the score method."
        )


class ExactMatchScorer(NameMatchScorer):
    """Score two names based on exact string equality."""

    def score(self, name1, name2):
        if name1 == name2:
            return 1.0
        return 0.0


class JaccardSimilarityScorer(NameMatchScorer):
    """Compute Jaccard similarity between two names."""

    def score(self, name1, name2):
        set1 = set(name1)
        set2 = set(name2)

        intersection = set1.intersection(set2)
        union = set1.union(set2)

        if not union:
            return 1.0

        return len(intersection) / len(union)


class LevenshteinScorer(NameMatchScorer):
    """Compute normalized Levenshtein similarity between two names."""

    def score(self, name1, name2):
        distance = Levenshtein.distance(name1, name2)
        max_length = max(len(name1), len(name2))

        if max_length == 0:
            return 1.0

        return 1 - (distance / max_length)


class TfidfScorer(NameMatchScorer):
    """Compute cosine similarity using character n-gram TF-IDF."""

    def __init__(
        self,
        name1,
        name2,
        threshold=0.5,
        ngram_range=(1, 4),
        vectorizer=None
    ):
        super().__init__(name1, name2, threshold)

        # Validate the n-gram range
        if (
            len(ngram_range) != 2
            or not all(isinstance(n, int) for n in ngram_range)
            or not 1 <= ngram_range[0] <= ngram_range[1] <= 4
        ):
            raise ValueError(
                "ngram_range must contain two integers between 1 and 4 "
                "in ascending order."
            )

        self.ngram_range = ngram_range

        if vectorizer is None:
            self.vectorizer = TfidfVectorizer(
                analyzer="char",
                ngram_range=ngram_range
            )
            self.vectorizer.fit([name1, name2])
        else:
            self.vectorizer = vectorizer

    def tfidf_matcher(self, name1, name2):
        """Calculate cosine similarity between two name vectors."""

        vectors = self.vectorizer.transform([name1, name2])

        similarity = cosine_similarity(
            vectors[0],
            vectors[1]
        )[0, 0]

        return float(similarity)

    def score(self, name1, name2):
        """Return the TF-IDF cosine similarity score."""

        return self.tfidf_matcher(name1, name2)