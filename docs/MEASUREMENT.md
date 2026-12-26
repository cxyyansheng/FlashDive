# Measurement protocol · 计时与可比性

[Results](RESULTS.md) · [Experiment report](EXPERIMENTS.md) · [Reproduce the numbers](REPRODUCE.md)

**中文速读**　同一张 NVIDIA RTX 6000D，按任务和步序配对。第一步只取每个任务的第一个计划点击。单步为画面可用到正确输入，完整任务从提交到最终复核。加速比只在双方都成功的交集上计算。成功率和 200 ms 内正确率始终采用全部任务或全部计划步。更换协议、提示、精度或训练权重会改变结论的适用范围。

## What ran

The reference is [MiG-NJU/MiniSkydive at 19013b5](https://github.com/MiG-NJU/MiniSkydive/tree/19013b5915ab38c379f2b08d48a160fa17e654bd).
An isolated Linux Chromium surface replaced unrestricted desktop input. A visible matching control, permitted action, trusted input receipt and expected transition were required. A successful plan also needed the final review to accept completion. The agent ran one timed task at a time. The original control keeps the upstream loop **within that adapter**.

- The square viewport is 1000 × 1000. Pixel coordinates and the model's thousand-unit scale then agree. The wide viewport is 1120 × 832. Square and wide rows are separate experiments. One earlier 4B wide pixel run stopped at the first step on 36/36 routes. No speed ratio exists for that run.
- The 136 routes were fixed before testing the 8B and 32B candidates. They contain 12 single-step, 12 three-step and 112 four- or five-step routes, for 549 planned inputs over 67 anonymized hosts. Selection used the first 16. Excluding those routes still leaves shared domains. A separate ten-site set has 32 steps. The 4B long set started earlier.
- These are isolated replays of real public documentation using same-origin links. Web scripts and forms were restricted. A missing asset or unsupported instruction can fail a task. The protocol does not cover signed-in sites, arbitrary browsers or open-ended OSWorld-Verified tasks.
- Simple tests use rearranged buttons and genuine screenshots of a controlled test surface. They are useful for studying response time. They do not predict open-desktop accuracy.
- Pure image tests give the model pixels and the question only, without OCR, a DOM, accessibility information or candidate coordinates. They issue no mouse events. Website and panel runs use browser or accessibility information to verify eligible proposals. The optional command-by-label and motion practice paths are separate assisted capabilities.

## Reference and candidate arms

| Code | What changes | Interpretation |
|---|---|---|
| V | Upstream prompts, pixel coordinates, parsing, action and reflection loop with vLLM. Original post-action wait is 180 ms | Main reference. The `owl32-wait` variant removes the wait. In Qwen rows V is held fixed and native MTP changes. |
| A | vLLM receives one current target at a time with a final review and the original wait | More comparable with the optimized step protocol. The agent gets extra task structure. |
| G | Frozen BF16 model, CUDA Graphs, exact prefix reuse and review preparation, without learned drafts | Execution comparison for a learned proposal head. |
| T | G plus a distilled short-token draft with full-model verification | The main model verifies each accepted token. Numeric or scheduling differences can still change output. |
| N | Intermediate-layer spatial candidate and click gate. A rejected candidate can resume the remaining transformer blocks | Changes the decision path. The 8B cut is layer 25 and the 32B cut is 53. A literal and geometry check can accept a point before full decoding. |
| B | 4B mixed-precision variant | An explicit precision change. Exclude it from same-precision claims. |

The N tuning runs use a 672-pixel first localization budget, 512 for history and 800 for the final review image. `owl8-cut-three` matches the tuned image settings on the full decoder. `owl8-one-three` changes proposal count. `owl8-wide` compares A with the three-point N system. V → N mixes task decomposition, prompt and image processing, learned readouts, scheduling and decoding. It estimates a system effect. Ratios on different success intersections cannot be multiplied to attribute causality.

Use [conditions.json](../src/desktop_lab/data/conditions.json) for the model, precision, source batch, configuration and cohort digests and the recorded package versions. A digest of a model configuration cannot certify the contents of every weight shard. The original 8B and 32B source revisions are recorded. The compact 4B and Qwen records lack a model revision field. Qwen used one checked official FP8 snapshot in both arms. The historical baseline service and the standalone inference worker used distinct Python environments. Version entries describe environments and do not imply every module ran in every arm.

## Clocks and denominators

| Field | Start → finish | Denominator |
|---|---|---|
| `first_chunk` | Start of the initial request → first streaming chunk, where logged | Paired requests including failures. A partial token is insufficient for input. |
| `first_stream` | Initial request → end of the first stream | Paired available records. Some paths have no stream. |
| `first` | First ready screen → correct input on step **one** | Routes with a correct first step on both sides, regardless of eventual completion. |
| `steps` | Current page ready after prior verification → verified correct input | Same route and step correct in both arms. Includes waiting, capture, inference, checks and dispatch. |
| `full` | Submitted instruction → terminal verified completion | Both arms completed all steps and passed final review. Includes navigation and review, excludes initial browser/model startup. |
| `final_review` | Recorded last review duration | Successful pairs with a duration in both arms. This time is inside `full`. |
| `within200` | Same ready-screen clock | Correct in at most 200 ms divided by all planned steps, including steps never reached. |
| `timeAllMs` | Sum of attempt durations including early stops | Diagnostic only. Abandoning a task can reduce it. |

`correct + wrong + missed = planned`. `missed` includes the first unsent action on an interrupted route and everything after it. `wrong` counts delivered inputs without a correct receipt. Earlier proposals rejected by a gate do not count as delivered. `reviewFailures` are routes with all planned actions correct but no successful final status. Stop codes are normalized, not raw error messages.

Quantiles are in milliseconds. P50 averages the middle two values for even samples. P95 takes sorted position `ceil(0.95 × n)`, starting at one. On tiny samples P95 is the maximum. Speed = control P50 / candidate P50 on the same intersection. `typical` is the median of individual ratios. `atLeast3` counts individual pairs meeting the threshold. Empty intersections have undefined speed. Each arm's `service` and `taskService` include misses at positive infinity. A null service percentile means that fraction of planned work was never served correctly.

**Example.** In `owl8-three`, 30/136 tasks finished on both sides, 53 only on the candidate and one only on the reference. The paired median click times are 857/171 ms on 228 steps. Across the candidate's 390 correct steps alone the median/P95 are 172/578 ms. Across all 549 planned steps its median is 254 ms and its P95 is unserved. These are three distinct populations.

## Uncertainty and decision rules

The [estimator](../src/desktop_lab/metrics.py) resamples host clusters with replacement for 4,000 draws using seed 105089. All tasks in a selected cluster travel together. For practice cases the grouping follows the recorded cluster identifier. Each draw recomputes the full-task median ratio and change in completion percentage points. Draws without a jointly successful task have no speed ratio. The table reports valid draws and the nearest-rank 2.5% and 97.5% endpoints. The intervals describe this sample and cannot eliminate tuning bias or run-order effects. In particular, an observed zero change on a small sample is weak evidence for non-inferiority.

The aspirational requirements are ≥3× whole-task speed, ≤200/350 ms click P50/P95, ≥99% simple accuracy and at most a two-point drop in general success. A conditional click median cannot establish those requirements. The held-site pilot, the wide protocol and all planned steps must be read alongside the headline.

## Other clocks

- [MiniSkydive technical report, Appendix C, Table 10](https://arxiv.org/pdf/2612.35593#page=20) reports a median 806 ms for first action per step in its own evaluation. No local ratio uses that value.
- [Skydive-Arena](https://github.com/MiG-NJU/MiniSkydive/tree/1d828838ad9a9900a343149898f28bd771608701/skydive-arena) keeps the official clock and score. Agent runtime, frame age at input, first return and official choice-window response have different origins. One episode per condition is descriptive. Earlier A1 reward components were reconstructed from the same-version scoring rules, newer components were checked against the final scorecard.
- Qwen native MTP counters include warm-ups. The two servers ran sequentially, off first. Accepted proposals / all proposals estimates token acceptance only. The image-question clock begins with prepared bytes. [MTP details](../experiments/mtp/README.md).
- For pure vision, `ms` includes image preparation and `ask` starts at the question. `ok = correctPoints + correctRefusals`. Count only `badRefusals` when adding errors to `ok`. Chinese and English ScreenSpot-Pro questions share screenshot targets.
