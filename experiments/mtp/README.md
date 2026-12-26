# Native MTP · Qwen3.6-35B-A3B-FP8

[Measured results](../../docs/EXPERIMENTS.md#training) · [Counters and eight image questions](../../src/desktop_lab/data/mtp.json) · [Local script](compare.py)

## Recompute the archived experiment

```bash
python -m desktop_lab mtp
python -m desktop_lab report qwen-easy --json
python -m desktop_lab report qwen-web --json
```

On one RTX 6000D, vLLM 0.23.0 used the [official FP8 model](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8) with BF16 compute. The same model and upstream loop were used in both arms. The off run preceded the on run. Workload order was eight image questions on four OSWorld-G screens, three single-step practices and six archived web routes of 4, 3, 1, 5, 3 and 1 steps.

| Phase | Accepted / proposed | Correct or completed, off → on |
|---|---:|---|
| Pixels | 41 / 54 | 4/8 → 4/8 |
| Easy | 78 / 85 | 3/3 → 3/3 |
| Web | 105 / 129 | 3/6 → 3/6 tasks, 10/17 → 6/17 steps |
| Total | 224 / 268 | 83.58% token acceptance including warm-ups |

The off arm had zero recorded proposals. Counts include warm-ups and are not estimates of latency. Different generated actions led to different subsequent inputs. Total prompt tokens went from 163,716 to 133,687 and generated tokens from 559 to 512. Three jointly completed routes yielded 1.35× by the ratio of medians and 1.14× by the median of ratios. No jointly completed four- or five-step route exists. The simple group slowed to 0.83× including review.

## Prepare a new comparison separately

`compare.py plan` only prints POSIX commands and never starts a server. Use a separate Linux environment with vLLM 0.23.0 and a complete local checkpoint directory. Replace `MODEL` with its absolute path. Do not run the two servers concurrently. Never use these settings on a multi-tenant network endpoint.

```bash
python experiments/mtp/compare.py plan --mode off "$MODEL"
python experiments/mtp/compare.py plan --mode on "$MODEL"
```

Both commands bind loopback, use one request, a 16384 context, 4096 batched tokens, prefix caching, 12 images, zero video, disabled thinking, no multimodal preprocessing cache and the same 0.943 memory fraction. The only intentional arm differences are the one-token native `mtp` setting and graph capture sizes 1/2. The high memory fraction was specific to this trial. Keep headroom for multimodal inference. [Model recipe](https://github.com/vllm-project/recipes/blob/main/models/Qwen/Qwen3.6-35B-A3B.yaml) and [related native MTP configuration](https://github.com/vllm-project/recipes/blob/main/Qwen/Qwen3.5.md) are references, not measured data.

The archived server loaded previously checked shard bytes from sealed memory via a private loader. The example instead reads ordinary local safetensors. It does not recreate staging, cold-start timings, the private browser or the exact historical prompts. First-time warm-up and a subsequent port-start failure occurred before the successful runs. Service preparation for the measured arms was about 118 and 130 s and is excluded from task times.

Use an isolated server for each arm. Save one local Prometheus sample immediately before and after the same workload phase. Supply files from one uninterrupted process, with no traffic from other clients. Raw metrics may contain identifiers. Store them outside the repository. Example for a separate shell on that machine:

```bash
curl --noproxy "*" --fail --silent --show-error http://127.0.0.1:18234/metrics > before.prom
# Run the same authorized local workload and wait for all responses.
curl --noproxy "*" --fail --silent --show-error http://127.0.0.1:18234/metrics > after.prom
python experiments/mtp/compare.py delta --mode on before.prom after.prom
```

The parser sums only approved counters across series. A missing draft counter in the off arm is flagged. The on arm must have actual proposals. Zero accepted tokens produce zero acceptance. Counter resets, disappearing counters or more acceptances than proposals invalidate the phase. A startup flag alone cannot certify active MTP.

下一轮应交换关、开顺序，分别记录相同图片和固定输出长度的独立请求，再比较同一任务的连续执行。不要用总生成量或首块返回时间代替正确点击，更不能用提前终止的任务缩短完整任务时间。
