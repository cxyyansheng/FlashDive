# Negative results · 失败、退步与不确定性

[Research guide](README.md) · [Experiment notebook](../EXPERIMENTS.md)

## Did faster capture break tracking?

In Skydive-Arena A1 Cups, GUI-Owl 32B ran one five-round episode per setting. The target sequence reconstructed from a matching episode was center, right, right, center, right. The original chose right five times. The early capture variant chose center five times.

| Policy | Score | Correct | Extra inputs | Timeouts | Frame to input P50 |
|---|---:|---:|---:|---:|---:|
| Original | 142 | 3/5 | 0 | 0 | 1933 ms |
| Early capture, no extra wait | 94 | 2/5 | 1 | 0 | 2128 ms |
| Latest frame | 98 | 2/5 | 1 | 0 | 1804 ms |
| Up to five frames | 0 | 0/5 | 9 | 5 | 3630 ms |

One fewer correct answer explains 45 of the 48 lost points under the reconstructed scoring breakdown. Speed and tracking account for the remaining three. A positional bias fits both traces. The original per-reward logs are unavailable. One episode cannot distinguish tracking skill from a lucky distribution. A repeat should balance target positions, vary movement and log frame age at commitment. Compare official scores on the official clock. [Trials 07–09](../EXPERIMENTS.md#trial-07)

## Other reasons to keep a change experimental

| Intervention | Observation | Next discriminating test |
|---|---|---|
| [Prune visual tokens](../EXPERIMENTS.md#trial-16) | 8B development accuracy rose from 27 to 28 of 52. Separate evaluation fell from 70 to 59 of 160. | Hold the token budget fixed and track whether the target survives selection. |
| [Direct click head](action-prediction.md) | Wrong clicks increased from 66 to 84 in the 8B development set. | Evaluate rejection on genuine negatives and unfamiliar layouts. |
| [Learned draft](../EXPERIMENTS.md#trial-19) | 32B common tasks ran 1.07× faster, completions fell from 10 to 8 of 16. | Match prompts and decode settings, compare changed coordinates. |
| [Native MTP](speculative-decoding.md) | Web completion stayed at 3/6, yet correct steps fell from 10 to 6 of 17. | Alternate run order, compare identical frames before live navigation. |

动态关卡的 142 → 94 是观察到的分差。两组都选满了五轮，固定位置偏好能解释主要分差。尚无证据把退步归因于采帧队列积压。多帧组另有五次超时，需单独排查。
