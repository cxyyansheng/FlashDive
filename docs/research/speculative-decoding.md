# Speculative decoding · 草稿与验证

[Research guide](README.md) · [Fitting](../../experiments/training/fit_draft.py) · [Verifier](../../gpu/tree_decode.py) · [Native MTP protocol](../../experiments/mtp/README.md)

**Learned drafts.** A small head ranks future tokens. The main model still verifies each branch. On 52 shared-prefill development requests the 8B decoder median fell from 126.8 to 57.9 ms. On web tasks the paired click ratio was 1.22× and the final task ratio was 1.05× over 42 shared successes. Vision, navigation and review limit the end-to-end gain. [Trial 19](../EXPERIMENTS.md#trial-19)

**Native MTP.** Qwen3.6-35B-A3B FP8 ran with BF16 computation in vLLM 0.23.0. The enabled arm proposed one token at a time. Counters including warm-up showed 224 accepted of 268 proposed. Both arms finished 3/6 web tasks. Across the three common completions, P50 fell from 3560 to 2640 ms. No long task finished in both arms. Across all 17 planned actions, correct steps fell from 10 to 6. Practice tasks with review slowed from 2621 to 3167 ms P50. [Trial 25](../EXPERIMENTS.md#trial-25)

**Decision.** Keep native MTP off by default. The original run always measured off first. Counterbalance order, separate warm-up counters and compare identical prompts before testing closed-loop tasks again.

83.58% 是含预热的词元接受率。网页只有三条共同完成，不能由此推算长任务收益。
