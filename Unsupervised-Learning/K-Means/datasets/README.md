# Data sources

| Asset | Contents and use |
|---|---|
| [Mall Customers](Mall_Customers.csv) | 200 rows from the [public CSV mirror](https://github.com/roma-glushko/kaggle-mall-customer-segmentation/blob/master/data/Mall_Customers.csv). Only annual income in thousands and spending score enter the model. Customer ID, gender and age are excluded. |
| [Transactions](transactions.csv) | Simulated orders from [the generator](../examples/projects.py), seed 42. Each row contains a customer ID, order date and amount in arbitrary units. The fixed reference date is 1 January 2025. |
| Iris | Bundled with scikit-learn. The experiment uses four numeric measurements and reserves species labels for evaluation. |
| Two moons and Gaussian groups | Generated locally with seed 42 for comparisons and numerical tests. |

## Photograph credit

The [original photograph](https://www.flickr.com/photos/danielbuechele/6061409035/) by [danielbuechele](https://www.flickr.com/photos/danielbuechele/) is distributed as china.jpg in scikit-learn under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). The exercise downsamples it and produces a 16-color indexed version and a comparison figure. The image credit and license apply to these derivatives.
