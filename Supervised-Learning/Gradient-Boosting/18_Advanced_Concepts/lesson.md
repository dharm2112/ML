# 18 · Newton steps, interactions and uncertainty

A first-order fit matches the negative gradient. For a second-order approximation, denote the first and second derivatives by gᵢ and hᵢ. In a region with common change w, collect G = Σgᵢ and H = Σhᵢ. Taylor expansion plus L2 regularization gives

$$Q(w)=Gw+\tfrac12(H+\lambda)w^2,\quad w^*=-G/(H+\lambda).$$

Newton–Raphson finds a zero of the first derivative using its slope. For G=−3, H=2 and λ=1, the correction is 1. The minimized change is −G²/[2(H+λ)]. Compare that reduction for both children against the parent, subtracting any cost of an extra leaf. Curvature can therefore guide tree construction as well as leaf outputs. For binary log loss g=p−y and h=p(1−p). For softmax the full Hessian is diag(p)−ppᵀ.

## Control what a tree can learn

Level-wise growth considers nodes by depth. Leaf-wise growth chooses the most promising remaining leaf, which can create long paths. Depth and minimum leaf support matter. A path that tests income then tenure creates an interaction. In [the constraint example](../16_Histogram_Gradient_Boosting/benchmark.py), columns 0 and 1 can interact, while column 2 contributes separately. A monotonic constraint restricts direction while holding other columns fixed.

## Adapt to the task

Use median imputation in classic pipelines or native missing routing in histogram models. Robust Huber loss limits outlier influence. Separate quantile fits estimate conditional bounds but may cross. Check order and empirical coverage. Sample weights multiply gradient and curvature contributions and can shift the learned probabilities. Recheck calibration against representative data.

To implement a custom objective, derive a direction and compatible leaf solver in [Boost](../14_From_Scratch/boost.py). A custom scorer such as the [Wine F₂ metric](../17_Model_Evaluation/evaluation.py) changes model selection only. Explain predictions on the raw or probability scale consistently.

## Practice

For child statistics (G,H) of (−3,2) and (2,2) with λ=1, calculate the gain over the parent. How large a split penalty would prevent this split?

[Module guide](../README.md) · [Next lesson](../19_Optimization_and_Troubleshooting/lesson.md)
