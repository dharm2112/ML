# 23 · Four applied projects

Run the [project script](../../examples/projects.py) after training the churn service. See [all measured results](../../outputs/projects.json). The first three datasets are copied from [Gradient Boosting](../../../Gradient-Boosting/theory/20_Projects/README.md) with the original training and test partitions. Housing prices are educational. Fraud and churn are synthetic. The ranking example generates synthetic queries.

## 1. House prices

[Train](../../datasets/housing_train.csv) on 80 rows and [test](../../datasets/housing_test.csv) on 20. Divide area by bedrooms with a denominator floor of one. For 1,500 square feet and three bedrooms this gives 500. Search 16 configurations on three training folds by MAE. A depth-one, 100-round model at rate .15 with λ=1 reduced test MAE from 6.48 to 4.49 lakh. Classic boosting scored 5.58. The largest absolute error was at position 16. Inspect the property before extending the model.

## 2. Fraud detection

[Training data](../../datasets/fraud_train.csv) contain 11 positives among 300 transactions. [Test data](../../datasets/fraud_test.csv) contain three among 100. The fixed positive weight of ten illustrates a cost assumption. Generate out-of-fold probabilities and maximize F₂ = 5PR/(4P+R). With P=.5 and R=2/3 this is .625.

![Training precision and recall](../../outputs/visualizations/fraud.png)

At .5 the classifier caught two cases with one false alarm. The training-selected threshold .316 caught two with two false alarms. Sigmoid calibration at .5 caught none. One true positive changes test recall by a third. Seek a larger, later evaluation period before drawing operational conclusions.

## 3. Customer churn

[Train](../../datasets/churn_train.csv) on 300 accounts and [test](../../datasets/churn_test.csv) on 100. Engineer calls per month, compare native categories against one-hot encoding and search eight configurations. Candidate log loss .511 exceeded the native baseline .505. This candidate is served locally to demonstrate integration. A release decision would require independent validation and a predefined acceptance rule. [Explain row zero](../17_Model_Evaluation/README.md).

## 4. Learning to rank

Generate 70 queries with eight products each. Features represent two positive signals and a cost. Two products per query are relevant by noisy utility. Train on 50 whole queries and evaluate on 20 unseen queries. NDCG@3 was .868 for pairwise, .883 for rank:ndcg and .879 for rank:map. The corresponding mean average precisions were .839, .863 and .854. AP uses sklearn’s threshold grouping for tied scores.

## Practice

Inspect error positions from one project and propose a test for a new data collection period. For ranking, compare model scores to an ordering using just the first feature.

[Course guide](../../README.md) · [Next lesson](../../production/README.md)
