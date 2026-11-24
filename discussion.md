# Part A

The dataset contains politician names collected from Wikidata using SPARQL. The `queries.tsv` file contains 250 politician names, while `annotated-index.tsv` contains 2,500,000 name comparisons labeled as either a match (1) or nonmatch (0). Of these comparisons, only 861 are matches, while 2,499,139 are nonmatches. This shows that the dataset is highly imbalanced, which will be important to consider when evaluating the matching algorithms.

# Part B

The exact-match algorithm achieved perfect precision (1.0000) but low recall (0.0754), resulting in an F1 score of 0.1402. This shows that while all predicted matches were correct, the algorithm missed most actual matches because it cannot recognize spelling variations or aliases.

The data was split 80/20 by unique query names using a random seed of 5400.

| Matching Algorithm | Precision | Recall | F1 |
|---|---|---|---|
| Exact Match | 1.0000 | 0.0754 | 0.1402 |
| Jaccard Similarity | 0.5474 | 0.2613 | 0.3537 |
| Levenshtein | 0.6075 | 0.3266 | 0.4248 |
| Cosine Similarity | — | — | — |


# Part C

Using a threshold of 0.5, Jaccard similarity achieved a precision of 0.0092, recall of 0.6482, and F1 score of 0.0181. Compared to exact matching, Jaccard similarity identified more actual matches but produced significantly more false positives. This suggests that a higher threshold may provide a better balance between precision and recall.

# Part D

A threshold of 1.0 requires identical sets of characters, which would likely increase precision by reducing false positives but decrease recall by missing actual matches. A threshold of 0.01 requires very little character overlap, which would likely increase recall by identifying more actual matches but decrease precision by introducing more false positives.


## Part E

The optimal Jaccard similarity threshold was determined to be
0.7619 by maximizing the F1 score on the training dataset.
When applied to the test dataset, precision increased from
0.0092 to 0.5474, while recall decreased from 0.6482 to 0.2613.
The F1 score improved from 0.0181 to 0.3537, demonstrating
a better balance between precision and recall.

![Jaccard Precision and Recall by Threshold](jaccard_threshold.png)


## Part F

The optimal Levenshtein similarity threshold was 0.6471,
which produced a precision of 0.6075, recall of 0.3266,
and F1 score of 0.4248 on the test dataset. Levenshtein
outperformed Jaccard similarity in both precision and
recall, potentially because it accounts for character
order and repetition.

![Levenshtein Precision and Recall by Threshold](levenshtein_threshold.png)

