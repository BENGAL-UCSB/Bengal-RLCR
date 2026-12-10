# RLCR training code

This directory contains the GRPO implementation and reproducible recipe definitions for the three probability interfaces described in the [Evaluation 3 report](https://github.com/alexps9/Bengal-3nd-Eval). The released source excludes training datasets, checkpoints, cluster job scripts, and logs. Supply those separately before training or inference.

| Interface | Entrypoint | Historical recipe |
|---|---|---|
| Stage 1, three reasoning chains | `rl_runner.py` | `configs/Qwen3-32B/boolean/RLCR-JOINT-32B-bv.yaml` |
| Stage 3, candidate answer truthfulness | `rl_runner_boolean.py` | `configs/Qwen3-32B/boolean/RLCR-QA-32B-bv.yaml` |
| Stage 5, chain credibility | `rl_runner_boolean.py` | `configs/Qwen3-32B/boolean/RLCR-CRED-v5-opt-h200.yaml` |

The released YAML files preserve reward, batch, and optimization settings. Site-specific absolute paths have been replaced with relative paths. Provide the matching datasets at the configured `dataset_name` paths and choose an `output_dir` with enough space. The Stage 1 and Stage 3 32B recipes use 8 GPUs with `gradient_accumulation_steps: 60`; Stage 5 uses 4 GPUs with accumulation 24. Matching DeepSpeed configs are `deepspeed_8gpu_ga60.yaml` and `deepspeed_4gpu_h200_32b_ga24.yaml`. Use ZeRO-2; the trainer's vLLM handoff does not support ZeRO-3 parameter shards.

Install the environment from `environment.yml`, then install the vendored TRL snapshot (upstream commit `69ad852e5654a77f1695eb4c608906fe0c7`) with `pip install -e vendor/trl`. Before a Boolean training run, execute `python scripts/check_boolean_setup.py --config PATH --num-processes N`. The preflight checks reward names, prompt format, dataset columns, and batch arithmetic. Test the CPU-side code with `pip install -r requirements-dev.txt` and `pytest tests/ -q`.

The older standalone Qwen3-8B Boolean calibration recipes are `configs/Qwen3-8B/boolean/RLCR-brier-run2.yaml` and `RLCR-acc-run2.yaml`. They use a separate dataset and are not the integrated ReCCon result.

The earlier run 2 final checkpoint, evaluated at temperature 0, produced the following standalone results. The in-domain v1 test set has 1,708 statements; the held-out FactCheckGPT set has 631. These figures are separate from the three-stage ReCCon evaluation.

| Model | v1 test accuracy | v1 test ECE | FactCheckGPT accuracy | FactCheckGPT ECE |
|---|---:|---:|---:|---:|
| Qwen3-8B base | 62.1% | 0.210 | 73.4% | 0.114 |
| RLCR Brier | 69.3% | 0.048 | 75.6% | 0.055 |
| RLCR accuracy plus Brier | 68.6% | 0.063 | 76.6% | 0.048 |
