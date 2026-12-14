# 13 · Preprocessing without leakage

Inspect class counts, missing fields, duplicates, ranges and examples per label. Split first. Keep messages from the same conversation together if future traffic will come from new conversations. For future predictions, validate chronologically.

## Choose a representation

- **Numbers** — Learn imputation medians inside each training fold. Look at class histograms. Centering can produce negative values that break count models.
- **Categories** — Reserve a missing level or impute the training mode. LabelEncoder maps target labels. OrdinalEncoder assigns feature codes. One-hot encoding creates flags, but flags from the same field are mutually exclusive and dependent.
- **Text** — CountVectorizer lowercases and by default keeps word tokens of at least two characters. “I loved it” becomes “loved”, “it”. Review stopwords before deleting negations. Stemming trims word forms, while lemmatization maps inflections to dictionary forms. Either can merge important distinctions.
- **Selection** — A chi-square filter keeps nonnegative features associated with labels. Fitting it on all rows gives validation labels influence over the feature set.

In [projects.py](../../examples/projects.py), a Pipeline refits vocabulary, inverse document frequencies and selection within each fold. A held-out “delightful” has no column. “What a delightful surprise” then resembles the training review “What a disappointing surprise”.

## Try it yourself

Inspect the fitted analyzer and vocabulary for that review. Try word pairs under cross-validation and explain why a larger vocabulary may make sparse coverage worse.

[Module guide](../../README.md) · [Next lesson](../14_From_Scratch/README.md)
