# 18 · Projects, deployment and interviews

Use [the projects script](../../examples/projects.py) to reproduce [the reports](../../outputs/projects.json). Each error records its zero-based test position, truth, prediction and probability for the second class.

1. **Email spam detection** — Fit the count pipeline, inspect the false positive and compare ComplementNB against the same training folds. Decide how to route messages with no known terms.
2. **Sentiment analysis** — Compare TF-IDF, counts and binary flags. Each baseline classified 3/10 correctly on this small split. Inspect missing sentiment words and shared sentence templates. Collect independent reviews before drawing conclusions.
3. **Wisconsin classification** — Use median imputation and GaussianNB. Inspect the eight false negatives and compare probabilities after calibration. This is an educational dataset exercise only.

## Operational checklist

Move the chosen spam pipeline into [production](../../production/README.md). Validate inputs, record the seed and corpus hash, fit preprocessing with the estimator, evaluate on reserved data and version the bundle. Exercise the API with valid, malformed and oversized requests. Track latency, predicted class share and unknown terms. Once labels arrive, compare recall and calibration by time window. Preserve the previous tested artifact for rollback.

[Practice all 90 questions](../interview.md) by covering the answer column. Explain the formula, give a numerical example and identify a failure case.

## Try it yourself

Write a model card with the intended use, data provenance, split, per-class results, limits and rollback criteria. Then propose one new regression test based on the dinner invitation.

[Module guide](../../README.md) · [Interview practice](../interview.md)
