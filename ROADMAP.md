# FlashDive roadmap · 路线图

[Home](README.md) · [中文首页](README.zh-CN.md) · [Research notes](docs/research/README.md) · [Contributing](CONTRIBUTING.md)

## What runs today

- **Local CPU.** [Real browser comparison](docs/BENCHMARK.md), optional public VLM, fresh receipt checks, [recordings](assets/demo/README.md) and [offline recalculation](benchmarks/README.md).
- **Separate Linux path.** [Controlled desktop client](gpu/README.md) and research components with additional dependencies. The original GPU training artifacts and web sessions are excluded.
- **Known gap.** General-purpose 3× speedup at matched quality on a single consumer GPU remains open.

## Four research tracks

| Track | Existing evidence | Next experiment | Adoption decision |
|---|---|---|---|
| Real-time interaction 实时交互 | [Stopping and changing intent](docs/research/full-duplex.md) | Separate continuous capture from cooperative cancellation. Test movement, interruptions and streaming speech separately. | Keep pre-commit checks. Require fewer late actions without slower replacement commands. |
| Reproduction and evaluation 论文复现与评测 | [Arena failures](docs/research/negative-results.md) | Balance motion and target locations on the official clock. Compare history reuse, rolling memory and asynchronous review separately. | Reject optimizations that trade tracking quality for throughput. |
| Model architecture 模型结构 | [Incremental vision](docs/research/incremental-vision.md) and [action heads](docs/research/action-prediction.md) | Test change thresholds, early readout and fallback on unseen applications, Chinese text and absent targets. | Exact reuse is available. Approximate vision and unchecked clicks stay experimental. |
| Training and inference 训练与推理 | [Drafts and MTP](docs/research/speculative-decoding.md) | Compare distilled proposals and selective tuning on disjoint data. Instrument prefill, decoding, page arrival and review before combining optimizations. | Require reproducible whole-task gains. Keep private weights optional. |

## Release criteria · 验收目标

Pair against upstream and the strongest available control on the same hardware, model, precision and tasks. Label changes to prompts, image budgets, trained weights and external assistance. Report P50/P95 and common-success counts alongside every failure, refusal, wrong click and unreached step.

- At least **3×** median whole-task speedup including final review.
- Correct click latency **P50 ≤ 200 ms, P95 ≤ 350 ms**. Report timely correct actions over all planned actions.
- **≥99%** simple target hits and at most **2 percentage points** of general task success loss. Include uncertainty and independent holdouts.
- Use official scores and timely actions for fixed-duration tasks.

这些是验收目标。当前小样本仅能支持各自条件下的结论。下一步先拆清页面切换与复核耗时，同时验证陌生站点和动态目标。保留当前可运行入口，候选方案通过独立验证后再考虑合入。
