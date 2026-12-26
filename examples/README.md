# Three ways to try FlashDive · 示例

Run from the repository root in a fresh Python 3.12 environment.

## 1. Inspect a cancellation without a browser

```bash
python -m pip install .
python -m desktop_lab demo --event change --json
python -m desktop_lab demo --event stop --json
```

Check the event sequence. A new instruction invalidates the pending action. The stop case should finish without committing that action. This is an in-memory simulation. [Open the offline preview](../docs/preview.html) locally for a visual explanation.

## 2. Exercise real browser clicks

```bash
python -m pip install ".[bench]"
python -m playwright install chromium
python -m flashdive doctor
python -m flashdive bench --seed 30 --pairs 2 --ablate --output trial-30
python -m flashdive report trial-30
```

The second layout exercises a tricky case. Two successive targets land at the same screen position after a move. Inspect whether the second click has fresh evidence and a receipt. Compare completion counts before comparing time. Use a new output directory for each run. [Reader setup and recording](../docs/BENCHMARK.md)

## 3. Test a claim against its control

```bash
python -m desktop_lab report owl8-three
python -m desktop_lab report owl8-wide
python -m desktop_lab report owl8-cut-three
```

Compare the number of paired successes in each report. See [why the ratios differ](../docs/research/ablation-studies.md). These commands read an archive. For a separate Linux deployment see the [GPU guide](../gpu/README.md).

建议先看模拟改令和停止，再跑两道真实浏览器题，最后复算历史对照。第三步无需模型，不能用它测量本机推理速度。
