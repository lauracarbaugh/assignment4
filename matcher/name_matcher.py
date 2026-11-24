import Levenshtein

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
