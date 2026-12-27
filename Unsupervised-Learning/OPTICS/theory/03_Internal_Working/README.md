# 3 · Internal Working

**Goal** — Trace the seed list and processing order.

Open the notebook [seed updates](seed_updates.ipynb).

Rows and coordinates are different. Row 1 contains coordinate 10. Row 2 contains coordinate 1. Start at the lowest unprocessed row and break equal offers by row ID.

| Step | Row | Coordinate | Core | Reachability | Predecessor row |
|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 3 | ∞ | −1 |
| 2 | 2 | 1 | 2 | 3 | 0 |
| 3 | 3 | 3 | 3 | 2 | 2 |
| 4 | 1 | 10 | 5 | ∞ | −1 |
| 5 | 4 | 12 | 3 | 5 | 1 |
| 6 | 5 | 15 | 5 | 3 | 4 |
| 7 | 6 | 30 | ∞ | ∞ | −1 |

Row 0 offers 3 to rows 2 and 3. Row 2 wins the tie and improves row 3 to 2. The old offer of 3 remains in the teaching heap until popped and skipped. No candidate reaches row 1 under the cap, so a new expansion starts there.

```text
initialize core and reachability to infinity and predecessors to −1
for each unprocessed root
    seed a minimum-priority queue with the root
    while candidates remain
        pop the smallest offer and skip stale entries
        mark the row processed and append its ID to the order
        search for neighbors within max_eps
        if there are enough neighbors, compute core distance
            for each unprocessed neighbor
                compute max(core distance, pair distance)
                if the offer improves its best value
                    update reachability and predecessor, then push the offer
extract a partition from the completed ordering
```

![Follow rows in processing order](../../outputs/visualizations/walkthrough.png)

The three infinite entries mark expansion starts. Only one of them is noise at cut 5.

## Practice

After processing row 2, list the two heap entries for row 3. Which is stale?

[Module guide](../../README.md) · [Previous lesson](../02_Mathematical_Foundation/README.md) · [Next lesson](../04_From_Scratch/README.md)
