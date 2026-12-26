# Research guide · 研究导航

[Technical report](../technical-report.md) · [中文 11 步讲解](../JOURNEY.zh-CN.md) · [30 项原始分析](../EXPERIMENTS.md) · [Results](../RESULTS.md)

| Question | Start here | Evidence |
|---|---|---|
| What changed after each result? 每轮为什么换方向？ | [Optimization history](optimization-history.md) | [Early desktop tests](../EXPERIMENTS.md#trial-01) |
| Is the 3× gain due to the model? 3 倍从哪里来？ | [Ablations](ablation-studies.md) | [Paired CPU records](../../benchmarks/README.md) |
| Did a faster loop lose the target? 动态追踪为什么退步？ | [Negative results](negative-results.md) | [Arena score breakdown](../EXPERIMENTS.md#trial-07) |
| Can we update just the changed pixels? 能否只算变化部分？ | [Incremental vision](incremental-vision.md) | [DeltaGrid](../../experiments/vision/delta_grid.py) |
| Can a single pass predict a safe click? 一次前向能直接点吗？ | [Action prediction](action-prediction.md) | [Training](../TRAINING.md) |
| Did the draft actually get accepted? 草稿究竟有没有用？ | [Speculative decoding](speculative-decoding.md) | [MTP checks](../../experiments/mtp/README.md) |
| What happens when a user interrupts? 能否边执行边改令？ | [Full duplex](full-duplex.md) | [Live frames](../../gpu/live_frames.py) |

The Chinese notebook labels historical summaries separately from recalculable pairs. Use [the measurement definitions](../MEASUREMENT.md) before comparing runs. Reproduction resources differ by experiment. See [research code](../../experiments/README.md) and [the roadmap](../../ROADMAP.md).
