# Train the three probability interfaces

This directory contains the GRPO trainer, reward functions, and the selected 32B recipes. The [technical report](https://github.com/alexps9/Bengal-3nd-Eval) and [result catalog](../reports/RESULTS_INDEX.md) are maintained separately from the training code. Model weights and training datasets are external; no GPU training is triggered by cloning this repository.

| Interface | Training entry point | Recipe | DeepSpeed |
|---|---|---|---|
| Stage 1: evidence-conditioned chains | `rl_runner.py` | `configs/stage1.yaml` | `deepspeed_stage1_stage3.yaml` |
| Stage 3: candidate-answer truth probability | `rl_runner_boolean.py` | `configs/stage3.yaml` | `deepspeed_stage1_stage3.yaml` |
| Stage 5: chain verdict credibility | `rl_runner_boolean.py` | `configs/stage5.yaml` | `deepspeed_stage5.yaml` |

Install the dependencies in `environment.yml` and the bundled TRL snapshot with `pip install -e vendor/trl`. Put each prepared dataset at the `dataset_name` path in its recipe. These paths identify the training data used by the selected setting; the large dataset files are not committed here.

The Stage 1 dataset builder is `scripts/build_joint_rlcr_data.py`; the Stage 3 builder is `scripts/build_v3_qa_stage3.py`. They require the separately hosted source pools and evidence cache described in their command-line options. The selected Stage 5 dataset is a separate prepared artifact under the recipe's `dataset_name` path; its bytes must be supplied before training. The public source therefore provides the training procedure but does not recreate every selected dataset from this checkout alone.

Run the light preflight before allocating GPUs:

```bash
cd BENGAL-RLCR-Boolean
python scripts/check_train_setup.py stage1
python scripts/check_train_setup.py stage3
python scripts/check_train_setup.py stage5
python scripts/check_boolean_setup.py --config configs/stage3.yaml --num-processes 8
python scripts/check_boolean_setup.py --config configs/stage5.yaml --num-processes 4
```

`--skip-dataset` on `check_train_setup.py` validates a public recipe before its external dataset is downloaded. The Boolean preflight also checks prompt/reward compatibility and dataset columns. A `derived_accuracy` warning is expected only when that reward has an intentional non-negligible weight.

Launch one stage at a time after preparing the matching GPUs and data:

```bash
accelerate launch --config_file deepspeed_stage1_stage3.yaml --num_processes 8 rl_runner.py --config configs/stage1.yaml
accelerate launch --config_file deepspeed_stage1_stage3.yaml --num_processes 8 rl_runner_boolean.py --config configs/stage3.yaml
accelerate launch --config_file deepspeed_stage5.yaml --num_processes 4 rl_runner_boolean.py --config configs/stage5.yaml
```

The two DeepSpeed files use ZeRO-2 and optimizer CPU offload. Their accumulation steps must match the training recipes. Use the same output directory to resume a preempted run; `rl_runner_boolean.py` finds the newest resumable checkpoint. The selected exported model files and their checksums are in [`delivery/weights_manifest.json`](../delivery/weights_manifest.json). Inference and ReCCon integration are documented in the [root README](../README.md).

The 8B Boolean reward ablations remain under `configs/Qwen3-8B/boolean/`. They are standalone calibration experiments and should be compared with the [reward-objective result JSON](../reports/results/reward_objective_ablation.json), not with final ReCCon scores.
