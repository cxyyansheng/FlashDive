# Ablations · 3 倍加速从哪里来

[Research guide](README.md) · [Raw comparisons](../RESULTS.md) · [Clock definitions](../MEASUREMENT.md)

## Change one switch at a time

In the [CPU experiment](../../benchmarks/README.md) every Ridge-6 arm completed 12/12. The original task P50 was 789.60 ms. Removing the 180 ms wait after each of three receipts saved 550.41 ms at the median. Exact reuse alone saved 0.81 ms. The measured 551.10 ms combined saving is close to three waits. The small residual includes browser and scheduling variability. A page without a reliable readiness signal needs a different test.

## Compare stronger controls

GUI-Owl-1.5-8B, BF16, one RTX 6000D. Each row compares a specific pair of systems. The ratio is baseline P50 divided by candidate P50 on common completions, with final review included.

| Report ID | What varies | Successes / 136 | Common | Task ratio |
|---|---|---:|---:|---:|
| `owl8-three` | Decomposition, vision, early proposals and execution on square pages | 31 → 83 | 30 | 3.19× |
| `owl8-wide` | Matched decomposition, wide pages, other changes remain | 110 → 111 | 106 | 2.26× |
| `owl8-cut-three` | Full decode vs early proposals at matched steps and image budget | 80 → 83 | 79 | 1.11× |
| `owl8-one-three` | One proposal vs three | 79 → 83 | 79 | 0.97× |

The last change helped four additional tasks finish. It slightly slowed common completions. The wide control changes the viewport as well as the comparison, so subtracting its ratio from 3.19× cannot isolate the effect of task decomposition. [Trial 27](../EXPERIMENTS.md#trial-27)

## Remove sites used in selection

On 91 longer tasks across 48 remaining sites, 19 → 56 completed. Across the 19 shared successes the ratio was 2.865× (95% interval 2.75–3.26). The candidate achieved 173 timely correct actions out of 407 planned. Selection was retrospective. [Trial 28](../EXPERIMENTS.md#trial-28) · [Host filter](../../experiments/host_holdout.py) · [Time decomposition](../../experiments/latency_budget.py)

读表先看两组分别完成了多少，再看同时完成的题数。3.19× 是整套系统在特定交集上的收益。要判断单个提前读出模块的价值，优先看 1.11× 那一行。四组倍率不能相乘。
