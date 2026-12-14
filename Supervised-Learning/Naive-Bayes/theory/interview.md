# Naive Bayes interview practice

[Return to the lessons](../README.md). Cover the answer column and work each problem aloud.

## Conceptual (25)

| # | Question | Answer |
|---:|---|---|
| 1 | What makes the model naive? | It factors the likelihood into simpler distributions conditional on class. |
| 2 | Why use Bayes’ theorem? | It reverses the conditioning from features given a class to class given features. |
| 3 | What is a prior? | A class probability before observing this example. |
| 4 | What is evidence? | The observation’s marginal mass or density across classes. |
| 5 | What is a likelihood? | The observation model evaluated as a function of the class or parameters. |
| 6 | What is a posterior? | The revised distribution after observing evidence. |
| 7 | Why call standard NB generative? | It models a joint distribution through priors and conditional distributions. |
| 8 | How does logistic regression differ? | It directly fits conditional class probabilities. |
| 9 | How does an SVM differ? | It optimizes a separating margin. |
| 10 | When might a forest help? | Interacting features may be captured by successive splits. |
| 11 | Why is training quick? | Sufficient statistics often require just counts or moments. |
| 12 | Can it handle three labels? | Score each label and normalize over all three. |
| 13 | What does GaussianNB assume? | Each feature is normally distributed within each class with diagonal covariance. |
| 14 | What is a density? | Its integral over a region gives probability. |
| 15 | What does MultinomialNB count? | Repeated events within a fixed vocabulary. |
| 16 | What does BernoulliNB count? | Rows containing each event within a class. |
| 17 | Why model absence? | A missing expected clue can rule against a class. |
| 18 | What does CategoricalNB estimate? | A distribution across possible levels for each feature and class. |
| 19 | What is a class complement? | All observations with other labels. |
| 20 | What is a bag of words? | An order-free representation of token counts. |
| 21 | What is document frequency? | The number of documents containing a term. |
| 22 | What does IDF emphasize? | Words appearing in relatively few documents. |
| 23 | Why smooth counts? | To give allowed unseen outcomes positive mass. |
| 24 | Why can confidence be excessive? | Correlated signals may be counted repeatedly. |
| 25 | What is calibration? | Among cases assigned probability p, the observed event rate should approach p. |

## Mathematical (20)

| # | Question | Answer |
|---:|---|---|
| 26 | What is the joint of A and B? | P(A) times P(B given A). |
| 27 | How do you marginalize a joint table? | Sum over all levels of the unwanted variable. |
| 28 | What is P(A given B)? | The joint divided by P(B) for positive P(B). |
| 29 | How do you test independence in a table? | Check whether each joint mass equals the product of its marginals. |
| 30 | How does conditional independence change the test? | Check the factorization separately within every conditioning class. |
| 31 | How many parameters describe four arbitrary binary features jointly? | Sixteen cells minus one normalization constraint gives 15 per class. |
| 32 | How many with a product model? | Four Bernoulli rates per class. |
| 33 | What prior follows from 9 spam in 36 messages? | 9/36 = 0.25. |
| 34 | Normalize scores 2, 3 and 5. | Divide by 10 to get 0.2, 0.3 and 0.5. |
| 35 | Why omit evidence during argmax? | Every class shares the same positive denominator. |
| 36 | Why take logs? | Products become sums and ordering is preserved. |
| 37 | How do you stabilize log-sum-exp? | Subtract the maximum before exponentiation and add it back to the final log. |
| 38 | What is the MLE for 7 successes in 10 trials? | 7/10. |
| 39 | What is the MAP with a Beta(2,2) prior for those trials? | 8/12 from the Beta(9,5) posterior mode. |
| 40 | What is the add-one estimate for 2 occurrences among 12 tokens with V = 4? | 3/16. |
| 41 | What is the Bernoulli add-one estimate for 2 presences in 12 rows? | 3/14. |
| 42 | What is the categorical denominator for 12 rows, 5 levels and α = 0.5? | 12 + 2.5 = 14.5. |
| 43 | What is the Gaussian MLE variance of [1,3]? | The mean is 2 and the average squared deviation is 1. |
| 44 | What is the log loss for truth probability 0.5? | −ln(0.5) ≈ 0.693. |
| 45 | What is F1 for TP = 4, FP = 2, FN = 1? | 8/(8+2+1) = 8/11. |

## Coding (20)

| # | Question | Answer |
|---:|---|---|
| 46 | How do you preserve arbitrary labels in NumPy? | Index the unique label array with winning column indices. |
| 47 | How do you count classes? | Use `np.unique(y, return_counts=True)`. |
| 48 | How do you compute per-class token totals? | Use `X[y == c].sum(axis=0)`. |
| 49 | How do you score all documents? | Use `X @ log_theta.T + log_prior` for multinomial data. |
| 50 | How do you select a winner per row? | Use `scores.argmax(axis=1)`. |
| 51 | How can you verify normalization? | Check `np.allclose(probs.sum(axis=1), 1)`. |
| 52 | How do you binarize counts? | Use `(X > 0).astype(int)` for dense input. |
| 53 | How do you preserve sparse counts? | Pass the CountVectorizer result directly to MultinomialNB. |
| 54 | How do you avoid fitting IDF on test data? | Put TfidfVectorizer inside the cross-validated pipeline. |
| 55 | How do you get the spam column? | Use `list(model.classes_).index("spam")`. |
| 56 | How do you inspect log posteriors? | Call `predict_log_proba(X)`. |
| 57 | Where are Gaussian means stored? | Read `theta_` after fitting. |
| 58 | How do you inspect vocabulary order? | Call `get_feature_names_out()` on the fitted vectorizer. |
| 59 | How do you find empty sparse rows? | Check `X.getnnz(axis=1) == 0` for CountVectorizer output. |
| 60 | How do you select uniform priors? | Set `fit_prior=False` on MultinomialNB without explicit priors. |
| 61 | How do you tune a pipeline step named nb? | Pass `nb__alpha` candidates to GridSearchCV. |
| 62 | How do you reserve an unknown category? | Shift encoder output by one and allocate a zero slot. |
| 63 | How do you initialize incremental training? | Pass all possible classes to the first partial_fit. |
| 64 | How do you store preprocessing with the model? | Use joblib.dump on the entire fitted pipeline. |
| 65 | How do you check serialization? | Reload a trusted bundle and compare predictions on fixed inputs. |

## Scenarios (15)

| # | Question | Answer |
|---:|---|---|
| 66 | A document has no known words. What happens? | Multinomial scores reduce to log priors. Flag the row. |
| 67 | A token appears only in ham. What protects spam? | Additive smoothing gives it positive spam mass. |
| 68 | A Gaussian column is constant. What helps? | Drop it or provide a positive variance floor. |
| 69 | You see negative values after scaling. What should change? | Use nonnegative inputs for count models. |
| 70 | A customer arrives from a new channel. What helps? | Map the value to a reserved level. |
| 71 | A spam model gets 99% accuracy. What do you inspect? | Check prevalence, minority recall, precision and the confusion matrix. |
| 72 | False positives are expensive. What can you tune? | Choose a threshold using validation costs. |
| 73 | A review says “not good”. What representation helps? | Keep negation and try bigrams. |
| 74 | Messages are duplicated across folds. What changes? | Deduplicate or group related examples before splitting. |
| 75 | Memory cannot hold the corpus. What helps? | Hash into fixed columns and update in batches. |
| 76 | A new batch contains a new label. What should you do? | Rebuild with the expanded class set when the label was undeclared. |
| 77 | Ranking is good but log loss is poor. What helps? | Evaluate calibration on independent folds. |
| 78 | Two identical columns boost confidence. What do you try? | Drop one and compare validation log loss. |
| 79 | Unknown terms suddenly increase. What do you inspect? | Check language mix, tokenization and source changes. |
| 80 | Sentiment accuracy is 30% on ten reviews. What comes next? | Inspect error examples and gather independent labeled reviews. |

## Advanced (10)

| # | Question | Answer |
|---:|---|---|
| 81 | When is a Gaussian decision boundary linear? | With equal class covariance matrices the quadratic terms cancel. |
| 82 | Why is multinomial log odds linear in counts? | Subtract class log scores to get a prior intercept plus weighted counts. |
| 83 | How can sparse Bernoulli scoring include absent words? | Precompute all-absent scores and add active log odds. |
| 84 | How do you derive complement counts efficiently? | Subtract each class total vector from global feature totals. |
| 85 | What does complement normalization do? | It rescales each weight vector by its L1 norm. |
| 86 | How do sample weights differ from explicit priors? | Weights affect sufficient statistics as well as empirical class mass. |
| 87 | What happens as α tends to infinity? | Symmetric smoothed discrete distributions approach uniform over allowed outcomes. |
| 88 | How does EM use unlabeled examples? | Alternate posterior responsibilities and weighted parameter updates. |
| 89 | How can a Bayesian network relax the assumption? | Allow selected feature-to-feature edges within the class model. |
| 90 | How can prior shift be corrected? | If class likelihoods remain stable, multiply each posterior by new prior over old positive prior and renormalize. |
