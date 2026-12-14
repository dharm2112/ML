# 1 · Why classify with probabilities?

A message asks “Are you free for dinner tonight”. In advertising, “free” often describes an offer. In a conversation, it can ask about availability. How much evidence should one word contribute?

Bayes’ rule dates to the 18th century. Modern text filters apply it to many weak clues. A generative classifier estimates how common each class is and how a class could generate observations. Multiply these to get a joint model. Compare the resulting class scores for a new observation.

## Choosing a baseline

| Model | What it learns | Useful experiment |
|---|---|---|
| Naive Bayes | Class priors and feature distributions | Start with sparse word counts or small labeled sets |
| Logistic regression | Conditional log odds | Let correlated clues share fitted weights |
| Linear SVM | A separating margin | Compare sparse document rankings |
| Random forest | Many randomized decision trees | Learn interactions in tabular data |

The naive assumption lets us estimate separate feature distributions within a class. This saves memory and training time. It can also count one clue twice. Check calibration before acting on confidence, and try interaction-aware models when a combination matters more than either input alone. Applications include topic routing, sentiment and digit recognition.

[See the actual spam mistakes](../../outputs/expected_predictions.csv).

## Try it yourself

Choose two words whose combination changes their meaning. Predict what happens to “good” and “not good” if you remove stopwords.

[Module guide](../../README.md) · [Next lesson](../02_Probability_Fundamentals/README.md)
