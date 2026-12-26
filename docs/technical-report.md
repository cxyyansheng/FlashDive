# FlashDive technical report · 技术报告

[Home](../README.md) · [Research index](research/README.md) · [中文逐步讲解](JOURNEY.zh-CN.md) · [30 项实验](EXPERIMENTS.md)

## What gets faster?

A desktop agent can recognize a target quickly and still take seconds to finish. We count the first event, the time to a correct action, and the time until the final receipt passes. A failed review is a failed task. We report completion for everyone and compare task medians on the same successful pairs. A speed ratio describes that subset. See [clock boundaries and missing observations](MEASUREMENT.md).

### Controlled browser experiment

The local package runs the upstream MiniSkydive loop with a shared keypad adapter. Three requested digits lead to three real browser clicks. A page revision and hit test guard the commit. A fresh read checks the receipt. Only the delay after readiness and reuse of identical reader input vary. Both arms know the button geometry and target order.

On Windows CPU, Ridge-6 fell from 790 to 238 ms across 12 pairs. Dropping the delay alone reached 239 ms. With Qwen3-VL-2B the first click still took about 4.85 s. The fixed page avoided two reads, while the moving page avoided one. Both Qwen pairs finished, with median completion time falling from 17.99 to 10.09 s. [Recompute these figures](../benchmarks/README.md)

### Historical desktop experiment

On one RTX 6000D, the 8B square web comparison changed task decomposition, image handling and execution. The optimized system completed 83 of 136 tasks. The baseline completed 31. Among 30 shared successes the ratio of medians was 3.19×. Only 15 of those 30 individual tasks reached 3×. When the control used the same decomposition and image budget, the added benefit of early proposals was 1.11× across 79 pairs. Visible labels, geometry and receipts helped check actions. [Compare the controls](research/ablation-studies.md)

### What remains unresolved?

On the matched wide-screen comparison, reaching 3× requires cutting the candidate median by another 569 ms. Across 106 common completions the median fraction outside the click intervals was 65.5%. That remainder includes navigation, checks, scheduling and final review. The archive lacks separate timestamps for all four. Removing all final review time on paper still gives only 2.61×. The next useful measurement splits those intervals while keeping review enabled. [Time budget](EXPERIMENTS.md#trial-30)

动态跟踪仍是短板。一次 A1 对照中，两个版本五轮都选了各自固定的位置。得分差主要来自位置分布，不能据此认定哪一组学会了追踪。下一步要换目标顺序，记录每次拿到的帧、提交时画面的年龄和多余输入。[失败分析](research/negative-results.md)

**Scope.** The CPU package is independently runnable. Historical GPU numbers can be recalculated from numerical extracts. Reconstructing the exact original pages and trained heads requires materials outside this distribution. [Reproduction](REPRODUCE.md) · [Training](TRAINING.md) · [What to measure next](../ROADMAP.md)
