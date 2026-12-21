# CatBoost interview traps

## 1. Does Plain boosting turn off ordered category processing?

Plain describes how boosting gradients are estimated. It can still use categorical target statistics. Compare the two modes with a fixed encoding threshold in [advanced.py](examples/advanced.py).

**Follow-up** — Why do both modes give the same rounded MSE here? They can learn similar rules on a tiny dataset. Inspect predictions before concluding that the algorithms are equivalent.

## 2. Is every categorical feature turned into a CTR?

Low-cardinality categories can use equality tests. The one_hot_max_size setting affects which features qualify. An eligible one-hot feature does not need target statistics.

**Follow-up** — Would integer IDs work? Mark them as categorical. Otherwise the model can impose a numeric ordering.

## 3. Does ordered boosting prevent all leakage?

It addresses self-influence during boosting. It cannot remove future information already present in the input, such as an account closure date used to predict churn.

**Follow-up** — When evaluating future predictions, split by time and construct each input from information available at prediction time.

## 4. Does depth four mean sixteen useful leaves?

It provides sixteen slots in a full symmetric tree. Repeated thresholds and data constraints can leave some slots empty. [The NumPy example](theory/04_From_Scratch/README.md) has an impossible path.

**Follow-up** — Each additional shared split doubles leaf capacity even if only one branch benefits.

## 5. Can SHAP values be added to the positive probability?

For this binary model, add contributions to the baseline on the raw score scale. Apply the sigmoid once. [The trainer](production/churn.py) tests the identity on every test row.

**Follow-up** — A large SHAP value explains the model's output. A causal claim would need additional evidence.

[Interview questions](theory/12_Interview_Questions/README.md) · [Module guide](README.md)
