# Full duplex · 中断、改令与提交

[Research guide](README.md) · [Live capture](../../gpu/live_frames.py) · [Stop tests](../../gpu/tests/test_stop.py) · [CPU simulation](../../examples/README.md)

A user can interrupt while an old answer is being computed. Rejecting an obsolete answer protects the desktop. Stopping computation also frees capacity. The second behavior needs separate timing.

In a historical 8B test with four layouts and six scripted events per layout, adding observation and cooperative cancellation cut median time to exit stale work from 111 to 49 ms. Median time to serve a replacement rose from 247 to 304 ms. Moving-target hits rose from 0/4 to 3/4. Neither arm sent an action in the eight stop or disappearance cases. [Trial 03](../EXPERIMENTS.md#trial-03)

**Limits.** Cancellation takes effect at checkpoints. Submitted GPU kernels may still complete. The test combines monitoring and cancellation. Scripted events and [speech experiments](../EXPERIMENTS.md#trial-05) do not establish native audio-token support.

**Next test.** Cross observation on/off with cancellation on/off on the same screen changes. Keep pre-commit validation on for all arms. Log intent version, frame capture, cancellation acknowledgement, next correct commit and unintended input count.

用户说停之后多久停止旧计算，与改令后多久执行新动作，是两项独立指标。这批实验中前者改善，后者变慢。
