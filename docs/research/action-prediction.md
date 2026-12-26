# Action prediction · 谁能决定点击

[Research guide](README.md) · [Direct head](../../experiments/early/nar_fit.py) · [Early exit](../../experiments/early/cut_pointer.py) · [Three proposals](../../experiments/early/three_points.py)

The direct head selected 48 attention heads on training data from a frozen model. It predicted a location map, an offset and a click or reject decision. The prototype covered pointing. Keyboard and drag behavior were outside its scope.

On 156 positive and 32 swapped development prompts, 8B direct prediction cut median latency from 189 to 130 ms compared with verified drafts. Correct answers fell from 79 to 70 and wrong clicks rose from 66 to 84. Some swapped questions may still have valid targets. [Trial 12](../EXPERIMENTS.md#trial-12)

Early readout offers a different trade. It can pass candidates to further checks and resume computation on uncertainty. Three proposals improved completion from 79 to 83 of 136 compared with one, at 0.97× common task speed. [Trials 13–15](../EXPERIMENTS.md#trial-13) · [Ablations](ablation-studies.md)

**Decision.** Keep direct execution disabled in the local path. Calibrate on held-out applications with absent targets, ambiguous labels and Chinese text. Track wrong clicks, refusals and missed requests separately at each threshold.

直接输出坐标、提出候选、由主模型验证草稿，三者的执行权限不同。时延相近也要分别检查误点风险。
