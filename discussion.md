# Part A

The dataset contains politician names collected from Wikidata using SPARQL. The `queries.tsv` file contains 250 politician names, while `annotated-index.tsv` contains 2,500,000 name comparisons labeled as either a match (1) or nonmatch (0). Of these comparisons, only 861 are matches, while 2,499,139 are nonmatches. This shows that the dataset is highly imbalanced, which will be important to consider when evaluating the matching algorithms.

# Part B

Exact matching achieved a precision of 1.0000, recall of 0.0870, and F1 score of 0.1600. Although the algorithm correctly classified every predicted match, it only identified 2 of the 23 actual matches in the sampled testing dataset. This demonstrates the limitations of exact matching when names differ in spelling.

The table summarizes the final performance of
each matching algorithm on the sampled testing dataset
using optimized thresholds where applicable.

| Matching Algorithm | Precision | Recall | F1 |
|---|---:|---:|---:|
| Exact Match | 1.0000 | 0.0870 | 0.1600 |
| Jaccard Similarity | 0.2667 | 0.1739 | 0.2105 |
| Levenshtein | 0.5000 | 0.3043 | 0.3784 |
| Cosine Similarity | 0.8000 | 0.5217 | 0.6316 |


# Part C

At the default threshold of 0.5, Jaccard similarity achieved a precision of 0.0093, recall of 0.5652, and F1 score of 0.0182. Although Jaccard identified more actual matches than exact matching, it also introduced a large number of false positives.

# Part D

A threshold of 1.0 requires identical sets of characters, which would likely increase precision by reducing false positives but decrease recall by missing actual matches. A threshold of 0.01 requires very little character overlap, which would likely increase recall by identifying more actual matches but decrease precision by introducing more false positives.


## Part E

Increasing the threshold from 0.5 to 0.7222 improved the F1 score from 0.0182 to 0.2105. Precision increased substantially, while recall decreased, demonstrating the trade-off between precision and recall. 

![Jaccard Precision and Recall by Threshold](jaccard_threshold.png)


## Part F

At the default threshold of 0.5, Levenshtein achieved a precision of 0.2821, recall of 0.4783, and F1 score of 0.3548. Increasing the threshold to 0.6364 improved precision and F1 while decreasing recall.

![Levenshtein Precision and Recall by Threshold](levenshtein_threshold.png)

# Part G 
## N-Gram Matching
Character n-grams allow us to capture partial similarities between names that differ in spelling. Unlike full-name tokens, character n-grams can identify shared character sequences while preserving some information about character order. This makes them more useful for fuzzy name matching.

## Dataset Sampling

Due to the size of the original dataset, I randomly sampled 10% of both the training and testing datasets after performing the 80/20 split based on unique query names. I used a random seed of 5400 to ensure reproducibility. The resulting training dataset contains 200,000 observations with 66 positive matches, while the testing dataset contains 50,000 observations with 23 positive matches. 

## TF-IDF and Cosine Similarity Results

The TF-IDF vectorizer was fitted on 10,120 unique training names using character n-grams of lengths 1–4, resulting in 43,406 features. The optimal threshold was 0.5420, resulting in a precision of 0.8000, recall of 0.5217, and F1 score of 0.6316 on the sampled
testing dataset.

Cosine similarity achieved the highest F1 score of all four algorithms, suggesting that weighting shared character sequences
improves name matching. However, the small number of positive matches should be considered when interpreting these results.

![Cosine Similarity Threshold Optimization](cosine_threshold.png)


## Part K: English-Chinese Name Matching

The SPARQL results show that English and Chinese names differ in characters, length, and punctuation, making character-based matching difficult. One approach would be to translate Chinese names into the Latin alphabet or to use a multilingual dictionary. 