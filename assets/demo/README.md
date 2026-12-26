# Two recorded CPU runs · 实机录像

[Qwen3-VL-2B · fixed keys](qwen.mp4) · [Ridge-6 · shifted keys](shift.mp4) · [Benchmark protocol](../../docs/BENCHMARK.md)

Both panels show Chromium operating on a generated keypad in a temporary browser context. The same reader and seed run twice in succession. The clips align the two start times so you can watch the page receipts side by side. Recording costs time. For latency measurements use the [separate unrecorded runs](../../benchmarks/README.md).

| Clip | Watch for | Time through review in this take |
|---|---|---|
| Qwen, 21.5 s | Both sides wait for the first inference. The right side can reuse the six identical key images twice. | 18.48 → 7.85 s |
| Ridge, 3.8 s | After the keys move, both readers must look again before clicking. | 770 → 237 ms |

After [setting up video and the optional Qwen reader](../../docs/BENCHMARK.md), use a fresh directory for each take. Qwen needs a cached checkpoint.

```bash
python -m flashdive record --shift --seed 2026 --output clip
python -m flashdive record --model qwen2 --seed 2026 --output clip-vlm
```

两段都来自 Windows CPU 上的真实浏览器操作。左右分开录制，按指令起点对齐。看第一下何时点出、换位后是否重新识别、最后是否通过回执。录像含录制开销，片长还包括展示时间。历史 6000D 实验没有可分发的同题对照录像。
