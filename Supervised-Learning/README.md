# Supervised learning

Start with **Linear Regression** and follow the table from top to bottom. Each model name opens its README. After working through the examples, use the interview questions in the same row to check your understanding.

## Recommended learning order

| Step | Model guide | What to learn before moving on | Interview practice |
|---:|---|---|---|
| 1 | [Linear Regression](Linear-Regression/README.md) | Fit a line, calculate a residual and explain how mean squared error guides training. | [Interview traps](Linear-Regression/INTERVIEW_TRAPS.md) |
| 2 | [Polynomial Regression](Polynomial-Regression/README.md) | Add powers of a feature to fit curves. Use validation error to spot overfitting. | [Interview traps](Polynomial-Regression/INTERVIEW_TRAPS.md) |
| 3 | [Ridge Regression](Ridge-Regression/README.md) | Apply an L2 penalty and see how it stabilizes coefficients when predictors are correlated. | [Interview traps](Ridge-Regression/INTERVIEW_TRAPS.md) |
| 4 | [Lasso Regression](Lasso-Regression/README.md) | Switch to an L1 penalty and explain why some coefficients become exactly zero. | [Interview traps](Lasso-Regression/INTERVIEW_TRAPS.md) |
| 5 | [Elastic Net](Elastic-Net/README.md) | Combine L1 and L2. Tune the penalty strength and the mix using the same validation folds. | [Interview traps](Elastic-Net/INTERVIEW_TRAPS.md) |
| 6 | [Logistic Regression](Logistic-Regression/README.md) | Turn a linear score into a class probability. Explain how changing the threshold affects precision and recall. | [Interview traps](Logistic-Regression/INTERVIEW_TRAPS.md) |
| 7 | [K-Nearest Neighbors (KNN)](KNN/README.md) | Predict from nearby examples and test how feature scaling and the choice of K change the result. | [Interview traps](KNN/INTERVIEW_TRAPS.md) |
| 8 | [Decision Trees](Decision-Tree/README.md) | Calculate the benefit of a split, trace a prediction to a leaf and see how pruning limits overfitting. | [Interview traps](Decision-Tree/INTERVIEW_TRAPS.md) |
| 9 | [Random Forest](Random-Forest/README.md) | Combine randomized trees and explain how rows left out of each bootstrap sample help evaluate the forest. | [Interview traps](Random-Forest/INTERVIEW_TRAPS.md) |
| 10 | [Support Vector Machines (SVM)](SVM/README.md) | Identify the points that determine the margin and explore how kernels change the decision boundary. | [Interview traps](SVM/INTERVIEW_TRAPS.md) |
| 11 | [Naive Bayes](Naive-Bayes/README.md) | Update a class probability using evidence and explain how correlated clues can make a spam filter overconfident. | [Interview traps](Naive-Bayes/INTERVIEW_TRAPS.md) |
| 12 | [Gradient Boosting](Gradient-Boosting/README.md) | Revisit trees and loss functions. Work through two rounds by hand to see how each tree corrects the ensemble. | [Interview traps](Gradient-Boosting/INTERVIEW_TRAPS.md) |
| 13 | [AdaBoost](AdaBoost/README.md) | Trace sample weights, build weighted stumps and compare six ensembles. | [Interview traps](AdaBoost/INTERVIEW_TRAPS.md) |
| 14 | [XGBoost](XGBoost/README.md) | Use gradients and curvature to calculate leaf weights and split gain. Then train, explain and serve a model. | [Interview traps](XGBoost/INTERVIEW_TRAPS.md) |
| 15 | [LightGBM](LightGBM/README.md) | Build a histogram tree, trace leaf-wise growth and evaluate four projects including search ranking. | [Interview traps](LightGBM/INTERVIEW_TRAPS.md) |
| 16 | [CatBoost](CatBoost/README.md) | Trace ordered target statistics, build symmetric trees and explain churn scores with SHAP. | [Interview traps](CatBoost/INTERVIEW_TRAPS.md) |

## How to study each model

1. **Run the quick start.** Identify the inputs, the target and what one prediction means.
2. **Work through one prediction by hand.** Use the core idea and learning path to explain the calculation, then compare it with the implementation.
3. **Change one setting.** Keep the data split fixed, predict what will happen and compare training and validation results.
4. **Explain a mistake.** Pick one poor prediction, identify a possible cause and describe how you would test it. Check how the production example handles new inputs.
5. **Answer the interview questions aloud.** Move on when you can explain the model, name a failure case and justify when you would use it over a model you already know.

[Back to the repository](../README.md)
