# Contributing · 参与贡献

Start from the [roadmap](ROADMAP.md). Please keep experimental model code under [experiments](experiments/README.md) until it works with distributable inputs. Keep the public CPU benchmark runnable without a private checkpoint.

## Local CPU checks

In a clean Python 3.12 environment at the checkout root, run

```bash
python -m pip install ".[bench]" pytest ruff
python -m pip check
python -m pytest tests -q
ruff check .
ruff format --check .
python -m desktop_lab verify
python experiments/tables.py --check
python benchmarks/plot.py --check
```

The [CPU workflow](.github/workflows/cpu.yml) starts manually and checks tests and results without launching a GPU or model download. For changes to browser behavior also run the [moving-key regression](examples/README.md) locally. For a performance claim record a separate unrecorded benchmark.

## Evidence to include

1. Explain the observed problem, the proposed change and the fallback when input is stale or ambiguous.
2. State the hardware, model revision, precision, warm-up, task split, seed, browser and timing boundaries. Identify any OCR, geometry, DOM or accessibility assistance.
3. Compare identical tasks. Give every attempt a result. Report verified completions, paired count, P50/P95, wrong clicks, refusals and timely correct actions. Link the [measurement rules](docs/MEASUREMENT.md).
4. Add a regression test. Regenerate derived files from their inputs, including the [chart](benchmarks/README.md) when relevant. Describe any missing validation.

## Privacy and attribution

Use generated pages and an isolated profile. Never commit credentials, real browsing sessions, personal screen content, raw private logs or unlicensed checkpoints. Review generated artifacts before staging them. Preserve upstream notices and update [third-party attribution](docs/THIRD_PARTY.md) for new dependencies or data.

提交前请说明改动解决的问题、适用范围与失败场景。性能数据要保留失败分母，分开记录单步与含复核整任务。只提交已脱敏且有权分发的材料，注明无法复现的部分。
