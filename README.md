# ARC-AGI-2 — Qwen3-4B Test-Time Adaptation & Multi-View Reasoning

An experimental ARC-AGI-2 solving pipeline built around a pretrained **Qwen3-4B grid model**, per-task **LoRA adaptation**, geometric/color augmentations, multi-view decoding, and a two-pass candidate-selection workflow.

> **Scope:** This README describes the implementation represented by the uploaded Kaggle execution log. It does not describe the separate, later Grid-JEPA / SFT / RFT research direction.

## Architecture

![ARC-AGI-2 pipeline architecture](assets/architecture.png)

The pipeline is organized into five practical stages:

1. **Task input and orchestration** — load ARC-AGI-2 task examples and test grids, estimate task workload, and distribute work across GPU workers.
2. **Per-task model adaptation** — start from the pretrained Qwen3-4B grid checkpoint and adapt it for each task with LoRA using augmented training demonstrations.
3. **Multi-view inference** — create transformed views using rotations, transpose operations, and color permutations; decode candidate outputs for each view.
4. **Two-pass execution** — run a primary sweep (Pass A), then reload available inference outputs and run a catch-up pass (Pass B) over remaining tasks.
5. **Candidate pooling and submission** — combine inference shards, rank/select candidate outputs, validate the submission structure, and write `submission.json`.

## Model and runtime

| Component | Run configuration |
|---|---|
| Base checkpoint | `sorokin/qwen3_4b_grids15_sft139` |
| Model family | Qwen3-4B |
| Runtime | Kaggle |
| GPU setup | 4 × NVIDIA L4 workers |
| Precision | BF16 |
| Model optimization | Unsloth; FlashAttention-2 available in the logged runtime |
| Adaptation | Per-task LoRA fine-tuning |
| Training augmentations | 8 configured training augmentations |
| Epochs per task | 1 |
| Learning rate | `5e-5` |
| Evaluation augmentations | 1 configured evaluation augmentation per training configuration |
| Decode batch size | 4 |
| DFS window | 540 seconds |
| Task cap | 800 seconds |
| Minimum probability threshold | 0.2 |

The values above are taken from the run configuration printed in the execution log. They are configuration values, not claims that every task consumed the full time budget.

## Multi-view reasoning

ARC tasks can be sensitive to orientation and color identity. The pipeline therefore evaluates transformed versions of a task rather than relying on a single representation.

The logged inference traces show views involving:

- Rotations (`rot90` and repeated rotations)
- Transpose
- Color permutations
- Multiple transformed views for each training example / test input
- Candidate decoding followed by candidate scoring

The transformations are used to expose the model to alternate but structurally related views of the same task. Candidate outputs are subsequently considered by the scoring and selection stages.

## Per-task LoRA adaptation

Instead of relying only on one fixed inference pass, the worker configuration performs a short task-specific adaptation cycle:

1. Prepare augmented versions of the task's training demonstrations.
2. Load the pretrained Qwen3-4B checkpoint.
3. Configure a LoRA adapter for the current task.
4. Fine-tune for the configured single epoch.
5. Decode candidate outputs over transformed task views.
6. Save inference outputs for downstream aggregation.

The log records `global_step=64` for several task-level training runs. Training loss varies by task; it should not be interpreted as ARC exact-match accuracy.

## Two-pass execution

### Pass A — Primary sweep

Pass A processes the initial task set using the configured workload ordering and four GPU workers. It writes intermediate inference shards to the inference output directory.

### Pass B — Catch-up and additional views

Pass B reads the outputs produced by Pass A, identifies work that remains, and performs another inference sweep. The log records that Pass A reached 13 of the 16 pilot keys before Pass B processed the remaining work. Pass B then completed its configured run successfully.

The two passes are execution stages, not separate models.

## Candidate pooling and submission

After inference:

- Output shards from the two passes are loaded.
- Candidate outputs are combined for hybrid selection.
- Candidate scores and output validity are considered during selection.
- A submission guard checks the output structure.
- The final file is written as `submission.json`.

The logged run reported:

- 107 shards / 133 samples loaded from one inference-output directory.
- 109 shards / 125 samples loaded from the second inference-output directory.
- 24 outputs entering hybrid selection.
- `submission.json` passed the script's structural check and contained 120 task keys with 172 outputs.
- 148 identity fallbacks were reported by the submission-generation step.

**Important:** these are pipeline and artifact-generation counts. They are not the number of correctly solved ARC tasks, nor do they represent a leaderboard score. The presence of identity fallbacks means some outputs used a safe fallback rather than a model-generated solution.

## CPU symbolic stream: implementation note

The execution log shows that an asynchronous CPU symbolic process was started. In the recorded run, it finished without reporting symbolic solutions (`symbolic_solved=0`, as noted during project review). For that reason, this README does **not** present the CPU process as a working symbolic solver or count it as a source of successful predictions. The documented solving path focuses on the Qwen3-4B adaptation and neural candidate pipeline.

## Reproducibility

The execution log indicates the following environment:

- Python 3.11.13
- PyTorch 2.8.0+cu128
- CUDA 12.8
- NVIDIA L4 GPUs
- Unsloth 2025.9.7
- Transformers 4.55.4
- BF16 enabled
- FlashAttention-2 available

The notebook also writes helper modules at runtime, including:

- `arc_loader.py`
- `arc_decoder.py`
- `arc_solver.py`
- `cpu_symbolic_solver.py`
- `starter.py`

Use the associated Kaggle notebook and its configured ARC-AGI-2 input dataset to reproduce the run. Exact runtime and outputs may vary with the Kaggle session, worker scheduling, and time budget.

## Limitations

- This is an experimental pipeline; no claim of state-of-the-art performance is made.
- The recorded log is a pilot execution over 16 selected task keys, not a complete independent benchmark report.
- Training loss is not equivalent to exact-grid task accuracy.
- Candidate-selection diagnostics in the log should not be presented as an official competition score.
- Identity fallbacks are safe output-generation behaviour, not successful model predictions.
- The later Grid-JEPA / SFT / RFT direction is separate and is not part of this implementation.

## Credits

- **Base checkpoint:** `sorokin/qwen3_4b_grids15_sft139`
- **Model/runtime tooling:** Qwen3, Unsloth, PyTorch, Hugging Face Transformers
- **Benchmark:** ARC-AGI-2

---

*This repository documents an experimental engineering workflow for ARC-AGI-2 task solving and candidate selection.*
