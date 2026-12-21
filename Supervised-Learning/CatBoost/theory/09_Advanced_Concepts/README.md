# 9 · Advanced Concepts

**Goal** — Separate the effects of ordering, encoding and hardware.

Run `python examples/advanced.py`. It trains five depth-two trees per configuration on 120 synthetic student records and evaluates 40 held-out rows. Ordered and Plain tied at MSE 0.1018. The Plain one-hot run reached 0.1067. Small experiments can tie even when the algorithms differ.

Setting one_hot_max_size to 1 pushes the four-city feature toward CTR candidates. A threshold of 4 permits equality tests. Two categorical fields can also form a joint key. If city has 20 values and education has 10, there can be 200 combinations. Limit max_ctr_complexity if rare combinations inflate storage. Measure validation error before accepting the change.

## Custom objectives and metrics

For half squared loss the derivatives are F−y and 1. CatBoost's Python objective callback expects their negatives. Multiply both by the row weight. The Absolute evaluator returns weighted absolute-error sum and weight sum, then divides after aggregation. Smaller is better. These CPU callbacks can run without optional Numba acceleration.

## Performance

Reduce depth, borders, tree count or categorical combinations and measure both error and saved bytes. Depth 8 has four times as many symmetric leaf slots as depth 6. Limit threads for concurrent prediction. Use [the benchmark](../../examples/benchmark.py) with --gpu only on a compatible machine. Compare fit times including device setup and repeat runs. GPU training can vary across runs. The saved comparison uses CPU only.

## Check the calculation

```python
y, score, weight = 1., .25, 2.
print(weight*(y-score), -weight, 2**8/2**6)
```

The callback returns 1.5 and −2. The final ratio compares leaf capacities.

[Explore the implementation](../../examples/advanced.py)

## Practice

How would you distinguish a gain from ordered gradients from a gain due to different categorical settings?

[Module guide](../../README.md) · [Previous lesson](../08_Evaluation/README.md) · [Next lesson](../10_Projects/README.md)
