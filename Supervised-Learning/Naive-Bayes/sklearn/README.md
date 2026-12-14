# Estimator demonstrations

Run `python nb_demo.py` from this directory. [The demo](nb_demo.py) fits GaussianNB on Iris and encodes customer channel and membership for CategoricalNB. It then compares MultinomialNB, BernoulliNB and ComplementNB on the same toy messages.

Read the printed class order before interpreting each probability column. Look for the weight of “free” in the vocabulary. Repeat the word twice and see which estimator ignores repetition.

Use [projects.py](../examples/projects.py) for the shared five-model evaluation and [advanced.py](../examples/advanced.py) for partial_fit.
