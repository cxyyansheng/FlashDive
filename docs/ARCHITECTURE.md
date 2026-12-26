# Architecture and control boundaries · 运行架构

[Home](../README.md) · [中文](../README.zh-CN.md) · [Linux app](../gpu/README.md) · [Research decisions](EXPERIMENTS.md)

FlashDive separates fresh paired measurements, offline analysis and the optional desktop assistant. All three run locally. The GPU directory is absent from the CPU wheel. The source tree also supports a [CPU browser reader](REPRODUCE.md#reader) inside that directory, which operates a real local page by label without a model.

## Controlled benchmark

```mermaid
flowchart LR
    A[Seed and goal] --> B[Offline Chromium]
    B --> C[JPEG and normalized tiles]
    C --> D{Same RGB and reuse enabled?}
    D -->|No| E[Shared VLM or Ridge]
    D -->|Yes| F[Task-local result]
    E --> G[MiniSkydive action loop]
    F --> G
    G --> H{Current and allowed?}
    H -->|Yes| I[Click and trusted receipt]
    H -->|No| J[Stop and count failure]
    I --> K[Optional 180 ms settle]
    K --> B
    K --> L[Read final receipt pixels anew]
    L --> M[Paired summary]
    J --> M
```

See the [measurement protocol](BENCHMARK.md). The diagrams below describe the other entry points.

## Offline entry point

```mermaid
flowchart LR
    CLI[desktop_lab] --> D[Quoted reader command]
    D --> G[Generation and frame check]
    G -->|valid| A[Apply in memory]
    G -->|superseded| X[Discard]
    A --> R[Verify receipts and final state]
    CLI --> E[Verify SHA-256 and pair keys]
    E --> M[Compute timing and coverage]
    M --> T[CLI and ledger]
    R --> H[Standalone preview]
    M --> H
```

[reader.py](../src/desktop_lab/reader.py) parses a bounded sequence of quoted reader labels. A new intent invalidates all prior proposals, even when the replacement cannot be parsed. A proposal captures the generation, observed frame, step index and action. Commit requires all four to match and exactly one visible target. A receipt increments the frame. Final verification compares the current generation's receipts and expected reader state. Stopping invalidates pending work and preserves already executed changes.

The HTML preview reconstructs its charts and replays four CPU event traces from a single JSON payload. Its content security policy denies outgoing connections. It can be opened as a file without launching a server. It does not emulate the latency of GPU inference.

[Archive](../src/desktop_lab/evidence.py) checks the checksum manifest, allowed files, paired model and cohort identities, matching task ordinals, counts, Arena score components and screenshot totals. [metrics.py](../src/desktop_lab/metrics.py) computes distributions, paired speedups and cluster intervals. Files and measurement definitions are documented in [the reproduction guide](REPRODUCE.md).

## Model-backed operation

```mermaid
sequenceDiagram
    actor U as User
    participant C as Controller
    participant W as Isolated window
    participant P as Inference worker
    participant V as Verifier
    U->>C: Submit a bounded plan
    loop Each permitted step
        C->>W: Observe current state and image
        W-->>C: Frame and current controls
        par Stream mode
            C->>W: Retain most recent image
        and Single-request worker
            C->>P: Image and current goal
            P-->>C: Proposed point or refusal
        end
        C->>V: Check active request, label, visibility and point
        alt Rejected early proposal
            C->>P: Resume matching saved computation
            P-->>C: Full decode or refusal
            C->>V: Verify again
        end
        alt Stop, change, stale frame or failed check
            C->>P: Request cooperative exit where supported
            C-->>U: Discard or request a fresh observation
        else Permitted input
            C->>W: One restricted click
            W-->>C: Trusted event and resulting state
            C->>V: Confirm transition and prepare history
        end
    end
    C->>V: Review final evidence
    V-->>U: Completed or stopped
```

### Component map

| Responsibility | Implementation | Important constraint |
|---|---|---|
| Panel, stop, change of mind | [control.py](../gpu/control.py), [panel.js](../gpu/panel.js), [policy.py](../gpu/policy.py) | Loopback session, one active operation, bounded commands. A new request invalidates older work. |
| Observation | [browser_surface.py](../gpu/browser_surface.py), [linux_backend.py](../gpu/linux_backend.py), [live_frames.py](../gpu/live_frames.py) | Separate browser or X11 display. Stream mode keeps the most recent frame and discards superseded ones. |
| Process boundary | [model_client.py](../gpu/model_client.py), [request_pipe.py](../gpu/request_pipe.py), [cooperative.py](../gpu/cooperative.py) | Private subprocess and serialized requests. A shared cancellation flag is polled between operations. |
| Dense inference | [fast_vision.py](../gpu/fast_vision.py), [fast_prefix.py](../gpu/fast_prefix.py), [fast_decode.py](../gpu/fast_decode.py) | Reuse exact image prefixes where eligible. Keep CUDA Graph temporaries separate from persistent state. |
| Optional acceleration | [tree_decode.py](../gpu/tree_decode.py), [early worker](../experiments/early/branch_worker.py), [checked_pointer.py](../gpu/checked_pointer.py) | A draft suggests tokens for full-model verification. A spatial head suggests coordinates for independent control checks. The two routes have different acceptance criteria. |
| Dispatch | [assistant_engine.py](../gpu/assistant_engine.py), [vision_gate.py](../gpu/vision_gate.py), [mini_live.py](../gpu/mini_live.py) | Reject mismatched labels, ambiguous targets, altered frames, unsupported commands and out-of-sequence inputs. |
| History and completion | [mini_history.py](../gpu/mini_history.py), [review_plan.py](../gpu/review_plan.py), [review_evidence.py](../gpu/review_evidence.py) | Prior frames can be prepared early. The final state still has to be checked, even if every click was valid. |

### Why there is a fallback

The early pointer samples selected attention maps from the 8B or 32B backbone. Its small convolutional readout predicts a location, an intra-patch residual and a click gate. The single-candidate route checks the proposed position. The experimental three-candidate route also tries the peak patch and a distinct peak neighborhood, skipping duplicates. A link needs the corresponding browser hit test. None of these checks authorizes a new click at the center of a failed target.

A failed early proposal can reuse its saved prefix only for a matching image, goal and resolution. The remaining layers complete the model's normal decoding path. Ordinary safety checks still apply. A changed request can invalidate both the proposal and the fallback. A cancellation signal can stop future computation at checkpoints. An active kernel may finish before the worker exits. There is no promise of instant device preemption.

### Safety boundary · 使用限制

The visual verifier and the optional text-only controller use different information. Report them separately. Native application and motion practice modules are deliberately restricted demonstrations. Their accuracy cannot be counted as native pixel-only performance. The MiniSkydive integration accepts a limited click plan of up to five steps. It does not provide unrestricted machine control.

Use a disposable unprivileged environment. A restricted surface is useful for testing, but it is not a hardened virtual machine. Keep model files and session addresses private. Review external links, images, speech inputs and saved diagnostics before sharing anything. The public CPU path does not read them.
