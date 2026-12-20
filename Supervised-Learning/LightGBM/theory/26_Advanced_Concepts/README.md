# 26 · Advanced Concepts

**Goal** — Test advanced training settings.

DART drops some earlier trees during training and rescales the ensemble. Standard early stopping is disabled for this mode. GOSS samples rows and is selected through data_sample_strategy in the example. Quantized training discretizes derivative statistics, separate from feature binning.

The synthetic target grows with feature zero. Monotone constraints [1,0,0] enforce that direction holding the rest fixed. Interaction groups [[0],[1,2]] keep feature zero separate. Continue a 30-round model with init_model and five additional rounds. Test monotonicity across a grid.

For GPU trials choose device_type appropriate to an installed GPU build and compatible drivers. Distributed workers need consistent feature mapping and network configuration. Measure communication overhead before scaling.

## Check the calculation

```python
print(30+5)
```

35 rounds after continuation. See [saved CPU results](../../outputs/advanced.json).

[Explore the implementation](../../examples/advanced.py) · [LightGBM parameter guide](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Interview practice

Why does continuing training on new data differ from refitting on combined data?

[Module guide](../../README.md) · [Previous lesson](../25_Evaluation_And_Explainability/README.md) · [Next lesson](../27_Performance_And_Benchmarking/README.md)
