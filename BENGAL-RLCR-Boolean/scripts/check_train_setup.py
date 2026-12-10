"""Preflight the selected Stage 1/3/5 recipes before allocating GPUs."""
from __future__ import annotations

import argparse
from pathlib import Path
import yaml


ROOT = Path(__file__).resolve().parents[1]
RECIPES = {
    "stage1": (ROOT / "configs/stage1.yaml", ROOT / "deepspeed_stage1_stage3.yaml"),
    "stage3": (ROOT / "configs/stage3.yaml", ROOT / "deepspeed_stage1_stage3.yaml"),
    "stage5": (ROOT / "configs/stage5.yaml", ROOT / "deepspeed_stage5.yaml"),
}


def validate(config: dict, accelerate: dict) -> int:
    ds = accelerate["deepspeed_config"]
    gpu_count = int(accelerate["num_processes"])
    accumulation = int(config["gradient_accumulation_steps"])
    if ds["zero_stage"] != 2:
        raise ValueError("The vLLM model handoff requires DeepSpeed ZeRO-2")
    if int(ds["gradient_accumulation_steps"]) != accumulation:
        raise ValueError("DeepSpeed and training accumulation steps differ")
    if int(config["vllm_tensor_parallel_size"]) != gpu_count:
        raise ValueError("vLLM tensor parallel size differs from process count")
    batch = int(config["per_device_train_batch_size"]) * gpu_count * accumulation
    if batch <= 0 or batch % int(config["num_generations"]):
        raise ValueError("Generation batch must be positive and divisible by num_generations")
    if config.get("generation_batch_size") not in (None, batch):
        raise ValueError("Explicit generation_batch_size differs from the computed batch")
    if "brier" not in config["reward_funcs"]:
        raise ValueError("Selected recipe lacks a Brier reward")
    return batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=RECIPES)
    parser.add_argument("--skip-dataset", action="store_true",
                        help="Check the public recipe before its external dataset is downloaded")
    args = parser.parse_args()
    recipe_path, ds_path = RECIPES[args.stage]
    recipe = yaml.safe_load(recipe_path.read_text())
    accelerate = yaml.safe_load(ds_path.read_text())
    batch = validate(recipe, accelerate)
    dataset = ROOT / recipe["dataset_name"]
    if not args.skip_dataset and not dataset.is_dir():
        parser.error(f"Download the matching dataset first: {dataset}")
    print(f"{args.stage}: ZeRO-2, {accelerate['num_processes']} GPUs, "
          f"{batch} generations/batch, dataset={dataset}")


if __name__ == "__main__":
    main()
