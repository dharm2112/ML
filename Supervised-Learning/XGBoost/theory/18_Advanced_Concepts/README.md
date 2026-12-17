# 18 · Custom objectives, constraints and structured targets

[advanced.py](../../examples/advanced.py) fits a custom binary objective and custom missed-positive metric. When providing both functions the metric receives raw margins. At z=0, p=.5, y=1 the callback returns g=−.5 and h=.25. Its metric uses zero as the decision boundary. Three misses among twelve positives give .25. An objective changes optimization. A metric reports performance or selects a stopping point.

A monotonic constraint of +1 enforces a nondecreasing prediction as one numeric column increases with the others fixed. The script tests 100 ordered values. Interaction groups [[0,1],[2]] allow columns 0 and 1 to share paths while isolating column 2. Use a JSON string for positional groups in this example. Incorrect domain assumptions can cause underfitting.

## Multiple outputs

Two real targets per row form an n × 2 regression problem. Two independent binary tags can both be 1, unlike mutually exclusive multiclass labels. The script exercises one_output_per_tree. Experimental multi_output_tree shares partitions using vector leaves. Support depends on the objective, device and tooling. Check [the multi-output guide](https://xgboost.readthedocs.io/en/stable/tutorials/multioutput.html) before combining features.

## Ranking

Sort rows by query and keep each query in one partition. Pairwise training learns preferences within queries. rank:ndcg emphasizes changes to discounted ranking quality. rank:map targets binary relevance. With relevant results in positions 1 and 3, AP=(1+2/3)/2=.833. Binary DCG@3=1+1/log₂4=1.5. Ideal DCG is 1+1/log₂3≈1.631, so NDCG≈.920. Average across queries. The [project](../../examples/projects.py) compares all three on identical query groups. See [learning to rank](https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html).

## Event times

Accelerated failure time models describe log time with a fitted location and random noise. For a location log 3 and zero noise the event time is 3. An observed time of 2 uses bounds [2,2]. A record still active at 3 uses [3,∞]. A known interval may be [2,4]. Store both bounds in DMatrix. Treating censoring as an exact event introduces bias. See [AFT](https://xgboost.readthedocs.io/en/stable/tutorials/aft_survival_analysis.html).

## Practice

Compare NDCG@3 for [1,0,1] and [0,1,1]. Change the monotonic direction and assess the validation cost of the wrong assumption.

[Course guide](../../README.md) · [Next lesson](../19_Performance_Optimization/README.md)
