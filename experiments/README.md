# Research tools · 实验目录

These files stay outside the CPU wheel. They are organized by what can be reproduced from this checkout. Run commands from its root with the CPU package installed unless marked GPU. Read the [experiment notebook](../docs/EXPERIMENTS.md) before interpreting results.

## 无 GPU 可复算

```bash
python experiments/tables.py --check
python experiments/host_holdout.py
python experiments/latency_budget.py
python -m desktop_lab report owl8-wide --bootstrap --json
python -m desktop_lab mtp
python -m desktop_lab arena
```

- [tables.py](tables.py) recomputes the [full ledger](../docs/RESULTS.md). Use `--out rebuilt.md` to create a separate copy. There are 34 comparisons sharing 41 series. Rows overlap across views.
- [host_holdout.py](host_holdout.py) removes every anonymized host in the first 16 routes before evaluating five 8B comparisons. The two views keep 106 routes from 53 hosts and 91 long routes from 48 hosts. This retrospective split differs from simply skipping 16 rows. It was defined after reviewing the experiments.
- [latency_budget.py](latency_budget.py) partitions each jointly completed task into ready-screen-to-input times and a remainder. It checks for absent or overlapping review measurements. The sensitivity calculations use subtraction on each route, hold the remaining costs fixed and never disable the real safety gate. Neither the residual nor its median isolates navigation, queuing or model compute.
- [mtp/](mtp/README.md) prints paired service arguments and parses counters. It does not launch a server, capture a screen or upload images.
- [stage_heads.py](stage_heads.py) checks four operator-supplied files against the [launcher](../gpu/launch.sh). Default is read-only. See [how to stage a bundle](../gpu/README.md).

## 需要 GPU、权重或外部数据

These modules preserve implementation details of the experiments. They do not constitute an end-to-end training dataset or an upstream benchmark harness. The historical cached pages, teacher outputs, selected-head metadata and private training files are not distributed. Use a separate installation and inputs that you have permission to process.

| Question | Included code | Additional inputs and limits |
|---|---|---|
| Can a partial pass predict a click? | [attention maps](early/scale_nar.py), [cut and resume](early/cut_pointer.py), [pointer](early/nar_fit.py), [three proposals](early/three_points.py) | BF16 GUI-Owl, trained heads, tuned image settings, compatible GPU graphs. Candidate points require independent verification. |
| Can a rejected proposal reuse work? | [client](early/branch_client.py), [worker](early/branch_worker.py), [three-point worker](early/three_worker.py), [dispatcher](../gpu/checked_pointer.py) | The saved state is valid for the same image, goal and size. Changed inputs force a normal call. Never expose the worker as a network endpoint. |
| Does local recomputation help? | [delta_grid.py](vision/delta_grid.py) | Model vision module, processed patches, a single shape and current device context. Experimental, no clicks. |
| Can distillation reduce decoding? | [draft trainer](training/fit_draft.py), [teacher and tree fitting](../gpu/calibrate.py), [verifier](../gpu/tree_decode.py) | An authorized training trace or the synthetic reader below. Output hashes differ from historical bundles. |
| Does updating a few projections help? | [LoRA modules and reference distribution](training/lora_layers.py) | The archived Q/V low-rank and anchor calculations only. Feature extraction, training bank and merged weights are absent. |
| Can a user preempt a plan? | [continuous capture](../gpu/live_frames.py), [interruption boundaries](../gpu/cooperative.py), [request sharing](../gpu/request_pipe.py), [history](../gpu/mini_history.py) | Linux desktop integration. CPU tests cover stale replies, state changes and simulated receipts. They do not measure kernel interruption. |

### 训练示例

运行前按照 [GPU 说明](../gpu/README.md)配置 `SKY_PYTHON` 和 `SKY_MODEL`。这些命令可能占用大量 GPU 时间。它们从不由 CPU 演示自动启动。输出目录须为新目录。

```bash
"$SKY_PYTHON" gpu/calibrate.py --model "$SKY_MODEL" --screens 1024 --epochs 14 --out outputs/synthetic
"$SKY_PYTHON" experiments/training/fit_draft.py --size 8 --trace "$TRACE" --out outputs/retrained
"$SKY_PYTHON" experiments/early/fit_cut.py --size 8 --cut 25
```

1. **Synthetic calibration** generates controlled reader-like images and asks a frozen teacher for greedy token trajectories. It fits a new draft projection and schedule. It does not reproduce the ShowUI training distribution.
2. **Draft trace** expects an existing safetensors file with string metadata `size` and `split=train`. The `hidden` matrix is `[N,D]`, with D equal to 2560, 4096 or 5120. `rows` is an integer `[N,7]` matrix containing example ID, local token index, position and four future token indices. The token table is defined in [fast_decode.py](../gpu/fast_decode.py). Positions are 0–15 and token indices 0–14. Split by source image before generating traces. The research trainer does not verify data ownership or infer splits.
3. **Early pointer** expects `gpu/generated/pointer8/` with a sorted-compatible list of 48 flattened attention IDs in `heads.json`, normalized target boxes in `train.json` and aligned `train.safetensors`. Each metadata row begins with an xyxy box or null, and contains a group ID at index 2. Tensors include `heat[N,96,H,W]`, `dims[N,2]` in height/width order, `p[N,10]` and `h[N,D]`. Deeper maps, token priors and the final hidden state are zeroed for the cut. The original training loop uses 430 updates and batch 48. Keep research outputs separate from staged production bundles. The script refuses to replace an existing cut file.
4. **Local image updates** require a compatible [Grid](../gpu/fast_vision.py). Under inference mode construct `DeltaGrid(vision, height, width)` on an even patch grid. Use `policy="prime"` once to establish an immutable reference, then `"delta"` to compare with that reference or `"full"` for a dense call. Re-prime explicitly after a large change for the refresh arm. Copy graph outputs before the next call. One updated group uses four vision patches. Updates exceeding 96 groups fall back to dense execution. Unchanged positions can still depend on global attention. Never feed this experimental result directly into a mouse executor.

## What was removed

Machine-specific worker paths, private transfer scripts and one-off launchers are excluded. The optional worker uses repository-relative imports. The LoRA file omits in-place merging, the incremental grid is limited to the selected 96-group experiment and the MTP command uses standard local safetensors. The source records provide neither full historical inputs nor a claim of fresh GPU validation.
