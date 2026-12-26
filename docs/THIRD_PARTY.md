# Credits and distribution boundaries · 第三方来源与分发范围

FlashDive's original code and documentation are licensed under the [Apache License 2.0](../LICENSE). See [NOTICE](../NOTICE) for attribution and [section 4 of the license](https://www.apache.org/licenses/LICENSE-2.0#redistribution) for redistribution conditions.

The table below identifies the upstream code included in this repository and the external resources used in experiments. Third-party components remain subject to their own licenses. Model weights, training examples and third-party website captures are excluded. The demo recordings show a locally generated keypad.

FlashDive 自有代码和文档采用 [Apache-2.0 许可](../LICENSE)。署名见 [NOTICE](../NOTICE)。第三方组件、模型与数据集沿用各自的许可条款。下表区分了仓库实际收录的内容和仅用于实验的外部资源。仓库不含模型权重、训练样本或第三方网站截图。演示录像使用本地生成的数字键盘。

## Application and benchmark

| Source | Evidence | Treatment in this tree |
|---|---|---|
| MiG-NJU [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive/tree/19013b5915ab38c379f2b08d48a160fa17e654bd) | [Apache-2.0](https://github.com/MiG-NJU/MiniSkydive/blob/19013b5915ab38c379f2b08d48a160fa17e654bd/LICENSE), [technical report](https://arxiv.org/abs/2612.35593) | The pinned runtime subset, configuration and upstream license are included verbatim in `src/flashdive/_upstream` with file hashes in `source.json`. This project implements restricted surfaces, verification, inference experiments and numerical analysis. It imports the upstream runtime and prompts at run time. |
| MiG-NJU [Skydive-Arena](https://github.com/MiG-NJU/MiniSkydive/tree/1d828838ad9a9900a343149898f28bd771608701/skydive-arena) | [Repository license](https://github.com/MiG-NJU/MiniSkydive/blob/1d828838ad9a9900a343149898f28bd771608701/LICENSE) | Only derived numerical episode records and analysis. No game source, assets, screenshots or audio. Check any asset-specific terms before acquiring those separately. |
| OpenAI [Meet Skydive](https://openai.com/index/meet-skydive/) | Public description | Motivation for interruption and concurrent interaction. No OpenAI software, branding assets or model weights. No affiliation or assertion about undisclosed algorithms. |

The two pinned MiniSkydive revisions use the same top-level license blob. We did not identify a separate upstream NOTICE in the pinned application checkout. The lab's NOTICE records the upstream integration and the scope of this independent work. The CPU demo, diagram and offline preview are local examples. No original upstream website text, browser recording or challenge is needed for the demo.

## Models and datasets

| Project | License signal and attribution | Included |
|---|---|---|
| mPLUG GUI-Owl-1.5 Instruct [4B](https://huggingface.co/mPLUG/GUI-Owl-1.5-4B-Instruct), [8B](https://huggingface.co/mPLUG/GUI-Owl-1.5-8B-Instruct), [32B](https://huggingface.co/mPLUG/GUI-Owl-1.5-32B-Instruct) | Model cards list MIT. Check each acquired revision and base terms. | Identifiers, selected revision metadata and numerical observations only |
| [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | Apache-2.0 on the model card. | Download identifier and checksum only. See [training notes](TRAINING.md). |
| Qwen [Qwen3.6-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8) | Model card lists Apache-2.0. | Configuration and counters only. No checkpoint, tokenizer or proprietary loader |
| [ScreenSpot-Pro](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro) | Dataset card lists MIT. Application screenshots can contain other protected content. | Aggregate counts and timing only |
| [OSWorld-G](https://github.com/xlang-ai/OSWorld-G) | The repository lists Apache-2.0. This does not settle redistribution of every underlying interface. | Aggregates and anonymous numeric question outcomes only |
| [ShowUI](https://github.com/showlab/ShowUI) and [ShowUI-desktop](https://huggingface.co/datasets/showlab/ShowUI-desktop) | Code repository lists Apache-2.0. A separate license for all training assets was not established here. | Algorithm excerpts from this project and numerical summaries. No samples, feature tensors, LoRA weights or trained heads |
| Public documentation pages and speech fixtures | Individual providers have separate terms. | No third-party page cache, URL history, captured screenshot, audio, voice model, session or transcript |

Matching SHA-256 digests in the launcher allow an operator to recognize their own archived files. They are not download links or a license to redistribute trained derivatives. Do not include model files in a public release until their provenance and distribution rights have been reviewed independently.

## Optional software

The core CPU package has no third-party runtime dependencies. The build uses [setuptools](https://setuptools.pypa.io/). Python packages below are external dependencies, not vendored code. The links record project-level metadata, not a complete audit of every transitive library in a future binary distribution. Consult the specific distributions' license files for pinned versions.

- Inference uses [PyTorch](https://pypi.org/project/torch/) and [torchvision](https://pypi.org/project/torchvision/) with BSD and bundled component notices, [Triton](https://pypi.org/project/triton/) under MIT, and [Transformers](https://pypi.org/project/transformers/), [tokenizers](https://github.com/huggingface/tokenizers), [safetensors](https://github.com/huggingface/safetensors) and [vLLM](https://github.com/vllm-project/vllm) under Apache-2.0. NVIDIA drivers and CUDA are separate components subject to vendor terms.
- The UI uses [Playwright](https://pypi.org/project/playwright/) and [python-multipart](https://pypi.org/project/python-multipart/) under Apache-2.0, [Starlette](https://pypi.org/project/starlette/), [Uvicorn](https://pypi.org/project/uvicorn/), [HTTPX](https://pypi.org/project/httpx/) and [websockets](https://pypi.org/project/websockets/) under BSD-3-Clause, [Pydantic](https://pypi.org/project/pydantic/) and [dbus-fast](https://pypi.org/project/dbus-fast/) under MIT, and [python-xlib](https://pypi.org/project/python-xlib/) under LGPLv2 or later. Optional [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) code lists Apache-2.0. Its speech models are separate.
- [Pillow](https://pypi.org/project/pillow/) and [NumPy](https://pypi.org/project/numpy/) publish their own license and component terms. The local C helpers use system X11 and JPEG libraries. Browser binaries, operating system packages, fonts and their notices are outside this source package.

Before distributing a container or a compiled application, inventory the actual dependencies and include their required notices. The [experiment report](EXPERIMENTS.md) credits the research papers separately.
