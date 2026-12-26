# Incremental vision · 复用与重算

[Research guide](README.md) · [Historical frames](../EXPERIMENTS.md#trial-10) · [Changed patches](../EXPERIMENTS.md#trial-11) · [Implementation](../../experiments/vision/delta_grid.py)

**Available locally.** The browser reader compares all six input tiles in order. A change invalidates the batch. Each task starts cold and each receipt gets a fresh read. Reusing a previous full frame in historical context is another separate optimization.

**Research prototype.** DeltaGrid stores reference-layer features and updates up to 96 changed locations with their neighbors. Large changes trigger full computation. In each 30-frame sample only nine frames qualified for local updates. Comparing full computation with local updates plus refresh, 8B went from 26 to 27 hits and 195 to 193 ms P50. 32B went from 17 to 16 hits and 737 to 738 ms. These clocks run from JPEG input to coordinates.

**Decision.** Keep localized recomputation experimental. Measure change detection, gather and scatter, encoder time and fallbacks over all frames. Stratify by motion and text size. Check prediction drift after long runs of small updates against a fresh full pass.

局部命中的九帧上有收益，但需要把建参照与回退都计入。默认浏览器只复用完全相同的输入。
