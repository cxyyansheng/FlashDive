# Optimization history · 为什么一步步换方向

[Research guide](README.md) · [完整中文回顾](../JOURNEY.zh-CN.md)

This is a sequence of engineering questions. Experiment numbers identify sections of the [notebook](../EXPERIMENTS.md).

1. **Can we trust the click?** A coordinate can be valid for an old screenshot and wrong for the current page. We checked coordinate conventions, tracked moved targets and tested rejection before giving a faster model more freedom. [01](../EXPERIMENTS.md#trial-01) · [02](../EXPERIMENTS.md#trial-02) · [06](../EXPERIMENTS.md#trial-06)
2. **Can the user intervene?** Stopping stale work sooner helped moving targets, yet a replacement command took longer. That led to separate clocks for stopping work and serving the new request. [03–05](../EXPERIMENTS.md#trial-03) · [Full duplex](full-duplex.md)
3. **Will more frames fix tracking?** In the A1 pilot fresh frames still produced a fixed position preference. Feeding up to five frames exhausted the response window. Track identity and extra inputs alongside latency. [07–09](../EXPERIMENTS.md#trial-07)
4. **How much vision can we skip?** Identical inputs admit exact reuse. Recomputing changed patches can alter predictions and often falls back to full computation. Only exact reuse is part of the local comparison. [10–11](../EXPERIMENTS.md#trial-10) · [16–18](../EXPERIMENTS.md#trial-16)
5. **Can coordinates arrive in one pass?** Direct prediction reduced latency and increased wrong clicks. We evaluated early proposals, a choice among candidates and fallback. [12–15](../EXPERIMENTS.md#trial-12) · [Action prediction](action-prediction.md)
6. **Does shorter decoding survive final review?** Learned drafts and native MTP accelerated some requests. Gains shrank or reversed on whole tasks. [19–25](../EXPERIMENTS.md#trial-19) · [Speculative decoding](speculative-decoding.md)
7. **Does 3× transfer?** We separated compound gains from matched controls, removed selection hosts and decomposed task time. The resulting priority is to measure transitions and review separately. [26–30](../EXPERIMENTS.md#trial-26) · [Ablations](ablation-studies.md)

最后把普通开发者能复现的部分独立出来。在[浏览器对照](../../benchmarks/README.md)里，先固定读图模型和输入，再切换等待与复用。这样下载者能在自己的机器上分辨收益来源。
