# Recompute the CPU chart · 复算首页性能图

Use Python 3.12 from the repository root. After installing the core package, these checks run offline without a browser, GPU or weights.

```bash
python -m pip install .
python -m flashdive report benchmarks/ridge
python -m flashdive report benchmarks/qwen
python benchmarks/plot.py --check
```

Each directory contains `run.json` with settings and an integrity digest, plus `rows.jsonl` with the recorded attempts. The [reader](../src/flashdive/metrics.py) checks the run before pairing. [plot.py](plot.py) draws each bar relative to its own baseline. Run without `--check` to rebuild the [SVG](../assets/performance.svg).

| Windows CPU · warm-up excluded | Baseline | Wait removed | Exact reuse | Both | Verified per arm |
|---|---:|---:|---:|---:|---:|
| [Ridge-6](ridge/run.json) | 789.60 ms | 239.19 ms | 788.78 ms | 238.50 ms | 12/12 |
| [Qwen3-VL-2B FP32](qwen/run.json) | 17.99 s | unmeasured | unmeasured | 10.09 s | 2/2 |

These are task medians through final verification. Both layouts start with seed 2026 in the alternating series. Each pair shares a seed and reader. The samples do not measure open-desktop accuracy. See [environment and per-step results](../docs/LOCAL.md) or [run a new comparison](../docs/BENCHMARK.md).

For the separate 6000D archive, verify the inputs and regenerate the numbers in memory.

```bash
python -m desktop_lab verify
python -m desktop_lab report owl8-three --bootstrap
python experiments/tables.py --check
```

首页图使用未录屏的本地数据。每条横柱的参照都是本行模型的原版耗时。两道 Qwen 题只测了原版和合用版，不能单独估算去掉等待的收益。历史 GPU 结果另见[全表](../docs/RESULTS.md)。
