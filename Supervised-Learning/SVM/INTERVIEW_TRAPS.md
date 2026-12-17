# Support vector machines · Tricky interview questions

[Module guide](README.md) · [Practice with the local example](examples/geometry.py)

Try answering each question aloud before reading the explanation. Use the follow-up to check which assumptions matter.

## 1. Is a decision score of 2 a distance of two units?

For a linear binary classifier the signed distance is (wᵀx+b)/‖w‖. A score of 2 with ‖w‖=4 is .5 feature-space units from the boundary. Changing the input scaling changes the geometry.

**Follow-up** How wide is the canonical margin band? The planes at scores −1 and +1 are 2/‖w‖ apart, here .5.

## 2. Can a correctly classified example still incur hinge loss?

For label +1 and score .3, the sign is correct but hinge loss is max(0,1−.3)=.7. The example lies inside the margin. Accuracy alone hides this distinction.

**Follow-up** At a score of 1, is it necessarily a support vector? Zero hinge loss at the boundary alone does not determine the dual coefficient.

## 3. What happens to an RBF kernel if every coordinate is multiplied by ten?

Squared distances multiply by 100. To preserve exp(−γ‖x−z‖²) with an explicit numeric gamma, divide gamma by 100. A value of .2 becomes .002.

**Follow-up** Does one gamma repair rescaling only one column? Generally no. Relative distances along different axes have changed.

## 4. If every training row is duplicated, should C stay fixed?

For the standard soft-margin objective with C multiplying a sum of hinge losses, duplication doubles the loss term. Halving C restores the same objective, provided class weights and feature transformations stay fixed.

**Follow-up** Why might a library produce slightly different coefficients? Tolerance, solver behavior and nonunique dual solutions can differ.

## 5. Can the class with the largest estimated probability disagree with predict?

Yes. An SVC decision rule uses margins or multiclass votes. Probability estimation applies a fitted calibration and potentially pairwise coupling. The probability cutoff need not coincide with the original boundary.

**Follow-up** Which output should drive a cost-sensitive action? Validate calibrated probabilities and the chosen cost threshold on independent data.

## Further reading

- [SVM margins, kernels, probabilities and scaling](https://scikit-learn.org/stable/modules/svm.html)
- [Leakage-safe preprocessing](https://scikit-learn.org/stable/common_pitfalls.html)
