# Training and distribution · 权重、训练与分发

[中文首页](../README.zh-CN.md) · [English](../README.md) · [Sources](THIRD_PARTY.md) · [Experiment code](../experiments/README.md)

FlashDive ships **zero trained weights**. The default reader fits its six-class linear classifier in memory. The optional VLM profiles use a public, frozen checkpoint. Both support the same benchmark without private feature caches, adapters or training traces.

## Which files can travel with the code?

| Material | Evidence and decision |
|---|---|
| Runtime | The [pinned application](https://github.com/MiG-NJU/MiniSkydive/tree/19013b5915ab38c379f2b08d48a160fa17e654bd) includes an [Apache license](https://github.com/MiG-NJU/MiniSkydive/blob/19013b5915ab38c379f2b08d48a160fa17e654bd/LICENSE). Keep the included upstream license and [NOTICE](../NOTICE). [Section 4](https://www.apache.org/licenses/LICENSE-2.0#redistribution) governs redistribution. |
| Frozen public models | [Qwen 2B](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203) model card lists Apache-2.0. [GUI-Owl 4B](https://huggingface.co/mPLUG/GUI-Owl-1.5-4B-Instruct/tree/3f061c2c562cc860c42bf32542a70e07a7ff4840), [8B](https://huggingface.co/mPLUG/GUI-Owl-1.5-8B-Instruct) and [32B](https://huggingface.co/mPLUG/GUI-Owl-1.5-32B-Instruct) list MIT. Acquire from the authors under the applicable terms. No tokenizer or model binary ships here. |
| Historical projection heads, early-exit heads and LoRA | Keep private. The [ShowUI code](https://github.com/showlab/ShowUI) lists Apache-2.0. We could not establish a permissive grant covering all [desktop training assets](https://huggingface.co/datasets/showlab/ShowUI-desktop), derived traces and weights. Model cards alone do not resolve that question. No conclusion that distribution is prohibited. |
| Synthetic paths | Generate locally from the bundled renderer or synthetic teacher script. No historical screenshot or font binary is included. Retain the generator version, rendering environment, teacher terms and training manifest before considering separate distribution. |

## 1 · 可直接复训的 CPU 路径

完成[基础安装](BENCHMARK.md)，在空目录中执行以下命令。

```bash
python -m flashdive train --out ridge.npy
python -m flashdive doctor --weights ridge.npy
python -m flashdive bench --weights ridge.npy --pairs 12 --ablate --output trained
python -m flashdive report trained
```

[渲染器](../src/flashdive/board.html)独立生成六种数字。训练种子 401，每类 48 张，字号 77–94，平移 ±4 像素。像素转灰度后缩到 16×16，转成墨色强度。令 X 为 288×256 特征矩阵，Y 为独热标签，用双精度求解 `(XᵀX + 0.05 I) W = XᵀY`。在种子 947 的独立 72 张合成图上做 JPEG 92 回读检查。具体见[模型实现](../src/flashdive/models.py)。

`ridge.info.json` 记录正确数与小端双精度矩阵的 SHA-256。加载时禁用 pickle，检查形状与有限值。换字体、系统、BLAS 或并行度可能改变最后几位。复用同一文件时应核对两次输出的矩阵摘要。正式对照在新的浏览器任务上做，保留全部失败。它验证合成数字识别、调度和复核，不能推断陌生桌面能力。

## 2 · 可选的冻结教师与草稿头

先按 [GPU 说明](../gpu/README.md) 配置兼容的 Linux、CUDA 和本地教师模型。以下命令只生成新草稿头，未在本轮 GPU 上重跑。

```bash
"$SKY_PYTHON" gpu/calibrate.py --model "$SKY_MODEL" --screens 1024 --epochs 14 --out outputs/synthetic
```

[代码](../gpu/calibrate.py)用自制界面询问冻结教师，拟合坐标数字与标点的候选分支。种子 1372，按行划出后 15% 检查预测，批量 384。保存 `head128.safetensors` 和 `trees.json` 并检查结构。来自同一张图的行可能跨集合，单词元命中率只能作诊断。另按应用和页面划分未见测试集，用同一教师校验每个候选，再测完整任务和误点。

该命令没有生成早退层参数和 `heads.json`。历史 `8-fast`、`8-three` 等要求整套匹配的原始文件和摘要。不要把新头改名或跳过校验来冒充历史头。无需历史权重的实际入口为 `flashdive bench` 和普通的 `bash gpu/launch.sh 8 --mini-live --cli`。

## 3 · 有记录但不能原样复训的实验

- 8B 草稿头用 68 张图、544 个请求，其中 533 个回复可用，得到 4595 个位置。训练参数 536,124，14 轮。若有权使用自己的轨迹，参考 [输入格式和命令](../experiments/README.md) 及[拟合脚本](../experiments/training/fit_draft.py)。
- 8B LoRA 更新末四层 Q、V，秩 8，425,984 个参数。544 个正例与 136 个弱负例，AdamW 两轮，学习率 0.0002，批量 6，KL 约束覆盖 15 个词元。保留[实现片段](../experiments/training/lora_layers.py)。缺完整授权样本、参考缓存和完整复现流程。
- 4B、8B、32B 的历史权重、特征与桌面截图继续留在私有归档。重新采集时记录逐项授权、数据划分和任务版本，留出中文、负例、目标移动、用户打断与多步失败恢复样本。先检查与基线的成功率差和所有错误，再考虑接入默认版。见[实验 12–21](EXPERIMENTS.md)。
