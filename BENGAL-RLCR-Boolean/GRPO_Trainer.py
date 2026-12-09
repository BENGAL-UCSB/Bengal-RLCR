# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import textwrap
import warnings
from collections import defaultdict, deque
from collections.abc import Sized
from contextlib import nullcontext
from typing import Any, Callable, Optional, Union

import datasets
import time 
import torch
import torch.utils.data
import transformers
from accelerate.utils import broadcast_object_list, gather, gather_object, is_peft_model, set_seed
from datasets import Dataset, IterableDataset
from packaging import version
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.utils.data import DataLoader, Sampler
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainerCallback,
    is_wandb_available,
)
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from transformers.trainer_utils import seed_worker
from transformers.utils import is_datasets_available, is_peft_available

from trl import apply_chat_template, is_conversational, maybe_apply_chat_template
from trl.import_utils import is_vllm_available
from trl.models import create_reference_model, unwrap_model_for_generation
from trl.trainer.utils import prepare_deepspeed
from trl import GRPOConfig
from trl.trainer.utils import (
    generate_model_card,
    get_comet_experiment_url,
    pad,
    selective_log_softmax,
)

from trainer_utils import nanstd, RepeatSampler, nanmin, nanmax, shuffle_tensor_dict,split_tensor_dict, disable_dropout_in_model,profiling_decorator,profiling_context
import gc

if is_peft_available():
    from peft import PeftConfig, PeftModel, get_peft_model

if is_vllm_available():
    from vllm import LLM, SamplingParams

if is_wandb_available():
    import wandb

RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]


class CustomTrainer(Trainer):
    """
    Trainer for the Group Relative Policy Optimization (GRPO) method. This algorithm was initially proposed in the
    paper [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://huggingface.co/papers/2402.03300).

    Example:

    ```python
    from datasets import load_dataset
    from trl import GRPOTrainer

    dataset = load_dataset("trl-lib/tldr", split="train")

    def reward_func(completions, **kwargs):
        # Dummy reward function that rewards completions with more unique letters.
        return [float(len(set(completion))) for completion in completions]

    trainer = GRPOTrainer(
        model="Qwen/Qwen2-0.5B-Instruct",
        reward_funcs=reward_func,
        train_dataset=dataset,
    )

    trainer.train()
    ```

    Args:
        model (`Union[str, PreTrainedModel]`):
            Model to be trained. Can be either:

            - A string, being the *model id* of a pretrained model hosted inside a model repo on huggingface.co, or
              a path to a *directory* containing model weights saved using
              [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is
              loaded using [`~transformers.AutoModelForCausalLM.from_pretrained`] with the keywork arguments
              in `args.model_init_kwargs`.
            - A [`~transformers.PreTrainedModel`] object. Only causal language models are supported.
        reward_funcs (`Union[RewardFunc, list[RewardFunc]]`):
            Reward functions to be used for computing the rewards. To compute the rewards, we call all the reward
            functions with the prompts and completions and sum the rewards. Can be either:

            - A single reward function, such as:
                - A string: The *model ID* of a pretrained model hosted inside a model repo on huggingface.co, or a
                path to a *directory* containing model weights saved using
                [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is loaded
                using [`~transformers.AutoModelForSequenceClassification.from_pretrained`] with `num_labels=1` and the
                keyword arguments in `args.model_init_kwargs`.
                - A [`~transformers.PreTrainedModel`] object: Only sequence classification models are supported.
                - A custom reward function: The function is provided with the prompts and the generated completions,
                  plus any additional columns in the dataset. It should return a list of rewards. For more details, see
                  [Using a custom reward function](#using-a-custom-reward-function).
            - A list of reward functions, where each item can independently be any of the above types. Mixing different
            types within the list (e.g., a string model ID and a custom reward function) is allowed.
        args ([`GRPOConfig`], *optional*, defaults to `None`):
            Configuration for this trainer. If `None`, a default configuration is used.
        train_dataset ([`~datasets.Dataset`] or [`~datasets.IterableDataset`]):
            Dataset to use for training. It must include a column `"prompt"`. Any additional columns in the dataset is
            ignored. The format of the samples can be either:

            - [Standard](dataset_formats#standard): Each sample contains plain text.
            - [Conversational](dataset_formats#conversational): Each sample contains structured messages (e.g., role
              and content).
        eval_dataset ([`~datasets.Dataset`], [`~datasets.IterableDataset`] or `dict[str, Union[Dataset, IterableDataset]]`):
            Dataset to use for evaluation. It must meet the same requirements as `train_dataset`.
        processing_class ([`~transformers.PreTrainedTokenizerBase`], *optional*, defaults to `None`):
            Processing class used to process the data. The padding side must be set to "left". If `None`, the
            processing class is loaded from the model's name with [`~transformers.AutoTokenizer.from_pretrained`].
        reward_processing_classes (`Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]`, *optional*, defaults to `None`):
            Processing classes corresponding to the reward functions specified in `reward_funcs`. Can be either:

            - A single processing class: Used when `reward_funcs` contains only one reward function.
            - A list of processing classes: Must match the order and length of the reward functions in `reward_funcs`.
            If set to `None`, or if an element of the list corresponding to a [`~transformers.PreTrainedModel`] is
            `None`, the tokenizer for the model is automatically loaded using [`~transformers.AutoTokenizer.from_pretrained`].
            For elements in `reward_funcs` that are custom reward functions (not [`~transformers.PreTrainedModel`]),
            the corresponding entries in `reward_processing_classes` are ignored.
        callbacks (list of [`~transformers.TrainerCallback`], *optional*, defaults to `None`):
            List of callbacks to customize the training loop. Will add those to the list of default callbacks
            detailed in [here](https://huggingface.co/docs/transformers/main_classes/callback).

            If you want to remove one of the default callbacks used, use the [`~transformers.Trainer.remove_callback`]
            method.
        optimizers (`tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]`, *optional*, defaults to `(None, None)`):
            A tuple containing the optimizer and the scheduler to use. Will default to an instance of [`AdamW`] on your
            model and a scheduler given by [`get_linear_schedule_with_warmup`] controlled by `args`.
        peft_config ([`~peft.PeftConfig`], *optional*, defaults to `None`):
            PEFT configuration used to wrap the model. If `None`, the model is not wrapped.
    """

    _tag_names = ["trl", "grpo"]

    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        args: GRPOConfig = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]] = None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        reward_processing_classes: Optional[Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None)
    ):
        # Args
        if args is None:
            model_name = model if isinstance(model, str) else model.config._name_or_path
            model_name = model_name.split("/")[-1]
            args = GRPOConfig(f"{model_name}-GRPO")

        # Models
        # Trained model
        model_init_kwargs = args.model_init_kwargs or {}
        if isinstance(model, str):
            model_id = model
            torch_dtype = model_init_kwargs.get("torch_dtype")
            if isinstance(torch_dtype, torch.dtype) or torch_dtype == "auto" or torch_dtype is None:
                pass  # torch_dtype is already a torch.dtype or "auto" or None
            elif isinstance(torch_dtype, str):  # it's a str, but not "auto"
                torch_dtype = getattr(torch, torch_dtype)
                model_init_kwargs["torch_dtype"] = torch_dtype
            else:
                raise ValueError(
                    "Invalid `torch_dtype` passed to `GRPOConfig`. Expected either 'auto' or a string representing "
                    f"a `torch.dtype` (e.g., 'float32'), but got {torch_dtype}."
                )
            # Disable caching if gradient checkpointing is enabled (not supported)
            model_init_kwargs["use_cache"] = (
                False if args.gradient_checkpointing else model_init_kwargs.get("use_cache")
            )
            model = AutoModelForCausalLM.from_pretrained(model, **model_init_kwargs)
        else:
            model_id = model.config._name_or_path
            if args.model_init_kwargs is not None:
                raise ValueError(
                    "You passed `model_init_kwargs` to the `GRPOConfig`, but your model is already instantiated. "
                    "This argument can only be used when the `model` argument is a string."
                )


        # Enable gradient checkpointing if requested
        if args.gradient_checkpointing:
            model = self._enable_gradient_checkpointing(model, args)

        # Processing class
        if processing_class is None:
            processing_class = AutoTokenizer.from_pretrained(model.config._name_or_path, padding_side="left")
        if processing_class.pad_token is None:
            processing_class.pad_token = processing_class.eos_token


        self.reward_func_names = [] 
        for i, reward_func in enumerate(reward_funcs):
            if isinstance(reward_func, str):
                reward_funcs[i] = AutoModelForSequenceClassification.from_pretrained(
                    reward_func, num_labels=1, **model_init_kwargs
                )
            if isinstance(reward_funcs[i], nn.Module):  # Use Module over PretrainedModel for compat w/ compiled models
                self.reward_func_names.append(reward_funcs[i].config._name_or_path.split("/")[-1])
            else:
                try:
                    self.reward_func_names.append(reward_funcs[i].__name__)
                except:
                    self.reward_func_names.append(reward_funcs[i].func.__name__)
        self.reward_funcs = reward_funcs

        # Reward weights
        if args.reward_weights is not None:
            if len(args.reward_weights) != len(reward_funcs):
                raise ValueError(
                    f"Number of reward weights ({len(len(args.reward_weights))}) must match number of reward "
                    f"functions ({len(reward_funcs)})"
                )
            self.reward_weights = torch.tensor(args.reward_weights, dtype=torch.float32)
        else:
            self.reward_weights = torch.ones(len(reward_funcs), dtype=torch.float32) / len(reward_funcs)

        # Reward processing class
        if reward_processing_classes is None:
            reward_processing_classes = [None] * len(reward_funcs)
        elif not isinstance(reward_processing_classes, list):
            reward_processing_classes = [reward_processing_classes]
        else:
            if len(reward_processing_classes) != len(reward_funcs):
                raise ValueError("The number of reward processing classes must match the number of reward functions.")

        for i, (reward_processing_class, reward_func) in enumerate(zip(reward_processing_classes, reward_funcs)):
            if isinstance(reward_func, PreTrainedModel):
                if reward_processing_class is None:
                    reward_processing_class = AutoTokenizer.from_pretrained(reward_func.config._name_or_path)
                if reward_processing_class.pad_token_id is None:
                    reward_processing_class.pad_token = reward_processing_class.eos_token
                # The reward model computes the reward for the latest non-padded token in the input sequence.
                # So it's important to set the pad token ID to the padding token ID of the processing class.
                reward_func.config.pad_token_id = reward_processing_class.pad_token_id
                reward_processing_classes[i] = reward_processing_class
        self.reward_processing_classes = reward_processing_classes

        # Data collator
        def data_collator(features):  # No data collation is needed in GRPO
            return features

        # Training arguments
        self.max_prompt_length = args.max_prompt_length
        self.max_completion_length = args.max_completion_length  # = |o_i| in the GRPO paper
        self.num_generations = args.num_generations  # = G in the GRPO paper
        self.temperature = args.temperature
        self.vllm_mode = args.vllm_mode
        self.vllm_gpu_memory_utilization = args.vllm_gpu_memory_utilization
        self.vllm_tensor_parallel_size = args.vllm_tensor_parallel_size
        self.loss_type = args.loss_type
        self.scale_rewards = args.scale_rewards
        self.mask_truncated_completions = args.mask_truncated_completions 
        self.vllm_sleeping = False 

        self.log_completions = args.log_completions

        #Datasets 
        self.shuffle_dataset = args.shuffle_dataset

        #Multi-step
        self.num_iterations = args.num_iterations
        self.epsilon_low = args.epsilon
        self.epsilon_high = args.epsilon_high if args.epsilon_high is not None else args.epsilon
        self._step = 0 
        self._buffered_inputs = None 

        # transformers 5 dropped PreTrainedModel.warnings_issued. The assignment
        # only suppressed a token-estimate warning on the 4.x models this trainer
        # was written against.
        if hasattr(model, "warnings_issued"):
            model.warnings_issued["estimate_tokens"] = True

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )

        # Reference model
        self.beta = args.beta
        self._ref_model_id = model_id
        self._ref_cpu_params = None
        if self.beta == 0.0:
            # If beta is 0.0, the reference model is not needed
            self.ref_model = None
        elif is_deepspeed_zero3_enabled():
            self.ref_model = AutoModelForCausalLM.from_pretrained(model_id, **model_init_kwargs)
            self.ref_model = self.accelerator.prepare(self.ref_model)
            self.ref_model.eval()
        else:
            # Do NOT keep a second full 32B/8B model replica on every GPU (`self.ref_model.to(device)`
            # takes 61.02 GiB per GPU for Qwen3-32B, leaving <18 GiB before vLLM or DeepSpeed even
            # starts and causing an immediate CUDA OOM). Instead, lazily snapshot the frozen initial
            # parameters in CPU memory at step 0 (after DeepSpeed moves `self.model` to GPU) and
            # compute `ref_per_token_logps` once per generation step via in-place CPU<->GPU swap.
            self.ref_model = None

        if args.disable_dropout:
            disable_dropout_in_model(model)
            if self.ref_model is not None:
                disable_dropout_in_model(self.ref_model)

        self.completion_logging_steps = args.completion_logging_steps 
        self.wandb_counter = 0
        self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        self._total_train_tokens = 0

        self._textual_logs = {
            "step": deque(maxlen=50000),
            "prompt": deque(maxlen=50000),
            "completion": deque(maxlen=50000),
            "rewards": defaultdict(lambda: deque(maxlen=50000)),
        }

        set_seed(args.seed, device_specific=True)

        if not is_vllm_available():
                raise ImportError(
                    "vLLM is not available and `use_vllm` is set to True. Please install vLLM with "
                    "`pip install vllm` to use it."
                )

        if self.vllm_mode == "colocate":
            # Prevent vLLM's DefaultModelLoader from reading full unsharded safetensors
            # into the CUDA `CuMemAllocator(tag="weights")` pool during TP>1 model init.
            # Without this, `with target_device:` ("cuda") causes `safe_open(..., framework="pt")`
            # to allocate all 61 GiB of unsharded 32B weights inside `CuMemAllocator` before
            # slicing out the 7.63 GiB TP=8 shard; PyTorch's caching allocator never returns
            # those temporary blocks to `python_free_callback` (PyTorch #145168), so
            # `pointer_to_data` stays at 61.47 GiB and `wake_up()` OOMs on top of DeepSpeed.
            try:
                import vllm.model_executor.model_loader.weight_utils as _vllm_wu
                import vllm.model_executor.model_loader.loader as _vllm_loader
                _orig_sf_iter = _vllm_wu.safetensors_weights_iterator
                if not getattr(_orig_sf_iter, "_cpu_patched", False):
                    def _cpu_safetensors_weights_iterator(hf_weights_files):
                        with torch.device("cpu"):
                            for name, param in _orig_sf_iter(hf_weights_files):
                                yield name, param
                    _cpu_safetensors_weights_iterator._cpu_patched = True
                    _vllm_wu.safetensors_weights_iterator = _cpu_safetensors_weights_iterator
                    _vllm_loader.safetensors_weights_iterator = _cpu_safetensors_weights_iterator
            except Exception as exc:
                print(f"[GRPO_Trainer] Warning: could not patch safetensors_weights_iterator: {exc}")

            # Prevent vLLM's `TransformersModel.__init__` fallback (used for `Qwen3ForCausalLM`
            # in vLLM 0.7.3) from instantiating all 61.02 GiB of unsharded `nn.Linear` and
            # `nn.Embedding` weights on CUDA inside `CuMemAllocator(tag="weights")` before
            # `apply_base_model_tp_plan` and `replace_vocab_embed_class` replace them with
            # 7.63 GiB TP-sharded vLLM layers. Because of PyTorch #145168, freeing those
            # throwaway unsharded CUDA tensors inside a pluggable allocator never triggers
            # `python_free_callback`, leaving ~53 GiB of dead blocks in `pointer_to_data`
            # and causing OOM during init or `wake_up()`. Creating `nn.Linear` and
            # `nn.Embedding` on `'meta'` during `AutoModel.from_config` allocates 0 bytes
            # for the throwaway unsharded layers while keeping `Qwen3RMSNorm` and
            # `Qwen3RotaryEmbedding` (`inv_freq`) on the target CUDA device.
            try:
                import vllm.model_executor.models.transformers as _vllm_tf
                _orig_from_config = _vllm_tf.AutoModel.from_config
                if not getattr(_orig_from_config, "_meta_tp_patched", False):
                    def _meta_linear_from_config(*f_args, **f_kwargs):
                        _orig_lin_init = nn.Linear.__init__
                        _orig_emb_init = nn.Embedding.__init__
                        def _meta_lin_init(self_m, *a, **kw):
                            kw["device"] = "meta"
                            return _orig_lin_init(self_m, *a, **kw)
                        def _meta_emb_init(self_m, *a, **kw):
                            kw["device"] = "meta"
                            return _orig_emb_init(self_m, *a, **kw)
                        nn.Linear.__init__ = _meta_lin_init
                        nn.Embedding.__init__ = _meta_emb_init
                        try:
                            return _orig_from_config(*f_args, **f_kwargs)
                        finally:
                            nn.Linear.__init__ = _orig_lin_init
                            nn.Embedding.__init__ = _orig_emb_init
                    _meta_linear_from_config._meta_tp_patched = True
                    _vllm_tf.AutoModel.from_config = _meta_linear_from_config
            except Exception as exc:
                print(f"[GRPO_Trainer] Warning: could not patch AutoModel.from_config: {exc}")

            llm_kwargs = dict(
                    model=model.name_or_path,
                    tensor_parallel_size=args.vllm_tensor_parallel_size,
                    gpu_memory_utilization=self.vllm_gpu_memory_utilization,
                    max_num_seqs=min(
                        256,
                        self.args.per_device_train_batch_size
                        * self.args.gradient_accumulation_steps
                        * max(1, int(args.vllm_tensor_parallel_size)),
                    ),
                    max_model_len=self.max_prompt_length + self.max_completion_length,
                    distributed_executor_backend="external_launcher",
                    # Feed identical seed for tp groups to ensure sampling results are the same across workers
                    seed=self.accelerator.process_index // self.vllm_tensor_parallel_size,
                    enable_sleep_mode=True,
                )
            if args.vllm_enforce_eager:
                llm_kwargs["enforce_eager"] = True
            elif args.vllm_cudagraph_capture_sizes:
                from vllm.config import CompilationConfig
                llm_kwargs["compilation_config"] = CompilationConfig(
                    cudagraph_capture_sizes=list(args.vllm_cudagraph_capture_sizes)
                )
            self.llm = LLM(**llm_kwargs)
            import gc
            gc.collect()
            self._prune_vllm_cumem_pool(unmap=True)
            self._sleep_vllm()
            torch.cuda.empty_cache()

            self._last_loaded_step = -1  # tag to avoid useless loading during grad accumulation
            self.model_name_or_path = model.name_or_path
            # When using vLLM, the main process is responsible for loading the model weights. This can cause process
            # desynchronization and seems to lead to DeepSpeed hanging during initialization. To prevent this, we
            # synchronize all processes after vLLM has been fully initialized.
            self.accelerator.wait_for_everyone()

        self.model_accepts_loss_kwargs = False

        # Add tags to the model
        self.model.add_model_tags(self._tag_names)

        if args.sync_ref_model:
            # Imported here: trl's callbacks module imports llm-blender at load
            # time, which this Brier run does not use (beta=0, no ref sync).
            from trl import SyncRefModelCallback
            self.add_callback(SyncRefModelCallback(ref_model=self.ref_model, accelerator=self.accelerator))

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                if self.is_deepspeed_enabled:
                    self.reward_funcs[i] = prepare_deepspeed(reward_func, self.accelerator)
                else:
                    # set device placement to True to make `prepare_model` move `reward_func` to device when using fsdp
                    self.reward_funcs[i] = self.accelerator.prepare_model(
                        reward_func, evaluation_mode=True, device_placement=True
                    )

     
    def _set_signature_columns_if_needed(self):
        # If `self.args.remove_unused_columns` is True, non-signature columns are removed.
        # By default, this method sets `self._signature_columns` to the model's expected inputs.
        # In GRPOTrainer, we preprocess data, so using the model's signature columns doesn't work.
        # Instead, we set them to the columns expected by the `training_step` method, hence the override.
        if self._signature_columns is None:
            self._signature_columns = ["prompt"]

    def get_train_dataloader(self):
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        train_dataset = self.train_dataset
        data_collator = self.data_collator
        if is_datasets_available() and isinstance(train_dataset, datasets.Dataset):
            train_dataset = self._remove_unused_columns(train_dataset, description="training")
        else:
            data_collator = self._get_collator_with_removed_columns(data_collator, description="training")

        dataloader_params = {
            "batch_size": self._train_batch_size * self.args.steps_per_generation,  # < this is the change
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
        }

        if not isinstance(train_dataset, torch.utils.data.IterableDataset):
            dataloader_params["sampler"] = self._get_train_sampler()
            dataloader_params["drop_last"] = self.args.dataloader_drop_last
            dataloader_params["worker_init_fn"] = seed_worker
            dataloader_params["prefetch_factor"] = self.args.dataloader_prefetch_factor

        return self.accelerator.prepare(DataLoader(train_dataset, **dataloader_params))

    def _get_train_sampler(self) -> Sampler:
        return RepeatSampler(
            data_source=self.train_dataset,
            mini_repeat_count=self.num_generations,
            batch_size=self.args.generation_batch_size // self.num_generations,
            repeat_count=self.num_iterations * self.args.steps_per_generation,
            shuffle=self.shuffle_dataset,
            seed=self.args.seed,
        )

    def _get_eval_sampler(self, eval_dataset) -> Sampler:
        # See _get_train_sampler for an explanation of the sampler.
        return RepeatSampler(
            data_source=eval_dataset,
            mini_repeat_count=1,
            seed=self.args.seed,
        )
    
    def _enable_gradient_checkpointing(self, model: PreTrainedModel, args: GRPOConfig) -> PreTrainedModel:
        """Enables gradient checkpointing for the model."""
        # Ensure use_cache is disabled
        model.config.use_cache = False
        model.gradient_checkpointing_enable()

        gradient_checkpointing_kwargs = args.gradient_checkpointing_kwargs or {}
        use_reentrant = (
            "use_reentrant" not in gradient_checkpointing_kwargs or gradient_checkpointing_kwargs["use_reentrant"]
        )
        if use_reentrant:
            model.enable_input_require_grads()
        return model
    
    @profiling_decorator
    def _get_last_hidden_state(self, unwrapped_model, input_ids, attention_mask, logits_to_keep=None):
        last_hidden_state = unwrapped_model.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        last_hidden_state = last_hidden_state[:, :-1, :]  # (B, L-1, H)
        if logits_to_keep is not None:
            last_hidden_state = last_hidden_state[:, -logits_to_keep:, :]  # (B, logits_to_keep, H)
        return last_hidden_state

    @profiling_decorator
    def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None, mode = "train") -> torch.Tensor:
        batch_size = batch_size or input_ids.size(0)  # Chunk inputs into smaller batches to reduce memory peak
        batch_size = self.args.per_device_train_batch_size ##Set small batch size to reduce memory peak
        if mode =="eval":
            batch_size = 1
        all_logps = []
        for i in range(0, input_ids.size(0), batch_size):
            input_ids_batch = input_ids[i : i + batch_size]
            attention_mask_batch = attention_mask[i : i + batch_size]

            # We add 1 to `logits_to_keep` because the last logits of the sequence is later excluded
            logits = model(
                input_ids=input_ids_batch, attention_mask=attention_mask_batch, logits_to_keep=logits_to_keep + 1
            ).logits
            logits = logits[:, :-1, :]  # (B, L-1, V), exclude the last logit: it corresponds to the next token pred
            input_ids_batch = input_ids_batch[:, -logits_to_keep:]
            # For transformers<=4.48, logits_to_keep argument isn't supported, so here we drop logits ourselves.
            # See https://github.com/huggingface/trl/issues/2770
            logits = logits[:, -logits_to_keep:]
            # Divide logits by sampling temperature.
            # See https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo#policy-training-implementation-details
            logits = logits / self.temperature
            logps = selective_log_softmax(logits, input_ids_batch)  # compute logprobs for the input tokens
            all_logps.append(logps)
        return torch.cat(all_logps, dim=0)
        
 
    @profiling_decorator
    def _move_model_to_vllm(self):
        # For DeepSpeed ZeRO-3 and FSDP, we need to gather all parameters before operations
        gather_if_zero3 = nullcontext
        for name, param in self.model.named_parameters():
            with gather_if_zero3([param]):
                if self.vllm_mode == "server" and self.accelerator.is_main_process:
                    self.vllm_client.update_named_param(name, param.data)
                elif self.vllm_mode == "colocate":
                    llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
                    llm_model.load_weights([(name, param.data)])

        if self.vllm_mode == "colocate":
            self.llm.reset_prefix_cache()

    def _sleep_vllm(self):
        """Sleep vLLM at level=2 (0 GiB CPU backup allocation) while preserving tiny model buffers (e.g. RoPE inv_freq)."""
        try:
            worker = self.llm.llm_engine.model_executor.driver_worker
            llm_model = worker.model_runner.model
            self._vllm_buffer_backups = [
                (b, b.data.detach().to(device="cpu", copy=True))
                for b in llm_model.buffers()
                if isinstance(b, torch.Tensor) and b.is_cuda and b.numel() > 0
            ]
        except Exception:
            self._vllm_buffer_backups = []
        self.llm.sleep(level=2)
        self.vllm_sleeping = True

    def _wake_vllm(self):
        """Wake vLLM and restore tiny model buffers before `_move_model_to_vllm` copies parameters."""
        self.llm.wake_up()
        self.vllm_sleeping = False
        for buf, cpu_copy in getattr(self, "_vllm_buffer_backups", []) or []:
            buf.data.copy_(cpu_copy, non_blocking=False)

    @staticmethod
    def _trim_cpu_heap():
        import gc, ctypes
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

    def _save_checkpoint(self, model, trial, metrics=None):
        # Free sharded CPU reference weights and trim glibc heap before DeepSpeed + HF save_pretrained
        # so peak cgroup RSS stays ~170 GiB lower during checkpoint serialization.
        self._ref_cpu_params = None
        self._trim_cpu_heap()
        try:
            if metrics is not None:
                return super()._save_checkpoint(model, trial, metrics=metrics)
            return super()._save_checkpoint(model, trial)
        finally:
            self._trim_cpu_heap()

    def _prune_vllm_cumem_pool(self, unmap: bool = False):
        """Remove dead temporary allocations from vLLM's CuMemAllocator.pointer_to_data."""
        try:
            from vllm.device_allocator.cumem import CuMemAllocator, unmap_and_release
            allocator = CuMemAllocator.get_instance()
            worker = self.llm.llm_engine.model_executor.driver_worker
            llm_model = worker.model_runner.model
            live_tensors = (
                list(llm_model.parameters())
                + list(llm_model.buffers())
                + [t for ce in getattr(worker, "cache_engine", []) or [] for t in getattr(ce, "gpu_cache", []) or []]
            )
            live_ranges = []
            for t in live_tensors:
                if isinstance(t, torch.Tensor) and t.is_cuda and t.numel() > 0:
                    start = t.data_ptr()
                    end = start + t.numel() * t.element_size()
                    live_ranges.append((start, end))

            dead_ptrs = []
            freed_bytes = 0
            kept_bytes = 0
            for ptr, data in list(allocator.pointer_to_data.items()):
                size = data.handle[1]
                block_end = ptr + size
                is_live = any(not (block_end <= s or ptr >= e) for s, e in live_ranges)
                if is_live or data.tag == "kv_cache":
                    kept_bytes += size
                else:
                    dead_ptrs.append((ptr, data))
                    freed_bytes += size

            for ptr, data in dead_ptrs:
                if unmap:
                    try:
                        unmap_and_release(data.handle)
                    except Exception:
                        pass
                allocator.pointer_to_data.pop(ptr, None)

            print(
                f"[GRPO_Trainer] CuMem pool check: pruned {len(dead_ptrs)} dead block(s) "
                f"({freed_bytes / (1024**3):.2f} GiB); kept {kept_bytes / (1024**3):.2f} GiB "
                f"for sleep/wake_up()."
            )
        except Exception as exc:
            print(f"[GRPO_Trainer] Warning: _prune_vllm_cumem_pool failed: {exc}")

    def _ensure_ref_cpu_params(self):
        if self._ref_cpu_params is not None:
            return
        self._trim_cpu_heap()
        unwrapped = self.accelerator.unwrap_model(self.model)
        world_size = self.accelerator.num_processes
        rank = self.accelerator.process_index
        if self.state.global_step == 0:
            # Shard reference parameters across ranks on CPU so the whole node only holds
            # 1x model size (~61 GiB total across all ranks) instead of world_size x 61 GiB.
            self._ref_cpu_params = {
                name: p.data.detach().to(device="cpu", copy=True)
                for idx, (name, p) in enumerate(unwrapped.named_parameters())
                if idx % world_size == rank
            }
        else:
            import glob
            from safetensors.torch import safe_open
            my_names = {
                name: p.dtype
                for idx, (name, p) in enumerate(unwrapped.named_parameters())
                if idx % world_size == rank
            }
            ref_cpu = {}
            st_files = sorted(glob.glob(os.path.join(str(self._ref_model_id), "*.safetensors")))
            for st_file in st_files:
                with safe_open(st_file, framework="pt", device="cpu") as f:
                    keys = set(f.keys())
                    for name, dtype in my_names.items():
                        if name in ref_cpu:
                            continue
                        for cand in (name, f"model.{name}", name[len("model."):] if name.startswith("model.") else ""):
                            if cand and cand in keys:
                                ref_cpu[name] = f.get_tensor(cand).to(dtype=dtype, device="cpu")
                                break
            if len(ref_cpu) != len(my_names):
                missing = set(my_names) - set(ref_cpu)
                raise KeyError(f"Missing reference parameters in {self._ref_model_id}: {list(missing)[:5]}")
            self._ref_cpu_params = ref_cpu

    def _swap_model_with_cpu_ref(self):
        unwrapped = self.accelerator.unwrap_model(self.model)
        world_size = self.accelerator.num_processes
        rank = self.accelerator.process_index
        for idx, (name, p) in enumerate(unwrapped.named_parameters()):
            owner = idx % world_size
            if rank == owner:
                ref_cpu = self._ref_cpu_params[name]
                tmp_gpu = p.data.clone()
                p.data.copy_(ref_cpu, non_blocking=False)
                ref_cpu.copy_(tmp_gpu, non_blocking=False)
                del tmp_gpu
            if world_size > 1:
                torch.distributed.broadcast(p.data, src=owner)
        torch.cuda.synchronize()

    def _compute_ref_per_token_logps_batch(
        self, prompt_ids, prompt_mask, completion_ids, completion_mask, batch_size=1, mode="train"
    ) -> torch.Tensor:
        self._ensure_ref_cpu_params()
        need_swap = self.state.global_step > 0
        if need_swap:
            self._swap_model_with_cpu_ref()
        try:
            max_comp_len = completion_ids.size(1)
            out = torch.zeros(
                (completion_ids.size(0), max_comp_len),
                dtype=torch.float32,
                device=completion_ids.device,
            )
            for i in range(0, completion_ids.size(0), batch_size):
                c_mask = completion_mask[i : i + batch_size]
                row_max_dim = int(c_mask.sum(1).max().item())
                if row_max_dim <= 0:
                    continue
                c_ids = completion_ids[i : i + batch_size, :row_max_dim]
                c_mask = c_mask[:, :row_max_dim]
                in_ids = torch.cat([prompt_ids[i : i + batch_size], c_ids], dim=1)
                attn_mask = torch.cat([prompt_mask[i : i + batch_size], c_mask], dim=1)
                logps = self._get_per_token_logps(
                    self.model, in_ids, attn_mask, row_max_dim, batch_size=batch_size, mode=mode
                )
                out[i : i + batch_size, :row_max_dim] = logps.to(out.dtype)
            return out
        finally:
            if need_swap:
                self._swap_model_with_cpu_ref()

    @profiling_decorator
    def _prepare_inputs(
        self, generation_batch: dict[str, Union[torch.Tensor, Any]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        # Prepares inputs for model training/evaluation by managing completion generation and batch handling.
        # During training:
        #   - Receives the local generation batch (Per-GPU batch size × steps per generation)
        #     from the modified training dataloader instead of the standard local batch
        #   - Generates completions once for the entire generation batch and splits it into batches of size
        #     `per_device_train_batch_size`
        #   - Buffers these completions and returns the appropriate slice for the current accumulation step
        #   - Optimizes by regenerating completions only periodically (every steps_per_generation * num_iterations)
        # During evaluation:
        #   - The input is treated as a standard local batch (no accumulation, no multiple iterations)
        #   - Completions are generated for each batch without buffering or reuse
        # Returns a single local batch in both cases.

        mode = "train" if self.model.training else "eval"
        if mode == "train":
            if getattr(self.state, "save_steps", None) != self.args.save_steps:
                self.state.save_steps = self.args.save_steps
            generate_every = self.args.steps_per_generation * self.num_iterations
            if self._step % generate_every == 0 or self._buffered_inputs is None:
                # self._buffered_inputs=None can occur when resuming from a checkpoint
                generation_batch = self._generate_and_score_completions(generation_batch)
                generation_batch = shuffle_tensor_dict(generation_batch)
                self._buffered_inputs = split_tensor_dict(generation_batch, self.args.steps_per_generation)
            inputs = self._buffered_inputs[self._step % self.args.steps_per_generation]
            self._step += 1
        else:
            # In evaluation, there is neither batch grouping for generation, nor multiple iterations, hence
            # local generation batch == local eval batch
            inputs = self._generate_and_score_completions(generation_batch)
        return inputs

    def _generate_and_score_completions(
        self, inputs: dict[str, Union[torch.Tensor, Any]], eval = False
    ) -> dict[str, Union[torch.Tensor, Any]]:
        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"

        prompts = [x["prompt"] for x in inputs]
        prompts_text = [
            self.processing_class.apply_chat_template(
                example["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ) if example.get("qa_prompt_aligned") else maybe_apply_chat_template(example, self.processing_class)["prompt"]
            for example in inputs
        ]
        prompt_inputs = self.processing_class(
            prompts_text, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False
        )
        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]

        if any(example.get("packed_prompt_tokens") is not None for example in inputs):
            for example, length in zip(inputs, prompt_mask.sum(dim=1).tolist(), strict=True):
                expected = example.get("packed_prompt_tokens")
                if expected is None:
                    continue
                if length != expected:
                    raise ValueError(f"Packed input has {length} tokens, expected {expected}; check tokenizer and template")
                if self.max_prompt_length is not None and length > self.max_prompt_length:
                    raise ValueError(f"Packed input has {length} tokens; max_prompt_length={self.max_prompt_length}")

        if self.max_prompt_length is not None:
            prompt_ids = prompt_ids[:, -self.max_prompt_length :]
            prompt_mask = prompt_mask[:, -self.max_prompt_length :]

        # Sample from the same truncated, unpadded tokens used to score the rollout.
        rollout_prompts = [
            {"prompt_token_ids": ids[mask.bool()].tolist()}
            for ids, mask in zip(prompt_ids, prompt_mask)
        ]
        prompt_ids, prompt_mask = super()._prepare_inputs((prompt_ids, prompt_mask))

        torch.cuda.empty_cache()

        # First, have main process load weights if needed
        if self.state.global_step != self._last_loaded_step:
            if self.state.global_step>=-1:
                self._wake_vllm()
            self._move_model_to_vllm()
            self._last_loaded_step = self.state.global_step
            self.accelerator.wait_for_everyone()

        if self.vllm_tensor_parallel_size > 1:
            # In colocate + external_launcher mode with TP > 1, all ranks in the same
            # TP group execute lockstep tensor-parallel forward/all_reduce/all_gather
            # inside `self.llm.generate()`. They MUST receive the exact same prompt list
            # and identical per-sequence seeds so every TP rank samples identical token IDs
            # and finishes each sequence on the exact same decoding step.
            orig_size = len(rollout_prompts)
            all_rollout_prompts = gather_object(rollout_prompts)
            tp_size = self.vllm_tensor_parallel_size
            tp_group_idx = self.accelerator.process_index // tp_size
            group_start = tp_group_idx * tp_size * orig_size
            group_end = group_start + tp_size * orig_size
            tp_prompts = all_rollout_prompts[group_start:group_end]
            base_seed = int(self.args.seed) + int(self.state.global_step) * 100000 + tp_group_idx * 10000
            sampling_params = [
                SamplingParams(
                    n=1,
                    temperature=self.temperature,
                    max_tokens=self.max_completion_length,
                    seed=base_seed + idx,
                )
                for idx in range(len(tp_prompts))
            ]
            rng_state = torch.cuda.get_rng_state(device)
            torch.cuda.manual_seed(base_seed)
            with profiling_context(self, "vLLM.generate"):
                tp_outputs = self.llm.generate(tp_prompts, sampling_params=sampling_params, use_tqdm=False)
                if mode == "train":
                    self._sleep_vllm()
                    self.accelerator.wait_for_everyone()
            torch.cuda.set_rng_state(rng_state, device)
            local_tp_rank = self.accelerator.process_index % tp_size
            local_start = local_tp_rank * orig_size
            all_outputs = tp_outputs[local_start : local_start + orig_size]
        else:
            sampling_params = SamplingParams(
                        n=1,  # vLLM on each GPU generates only 1 in colocate mode
                        temperature=self.temperature,
                        max_tokens=self.max_completion_length)

            with profiling_context(self, "vLLM.generate"):
                all_outputs = self.llm.generate(rollout_prompts, sampling_params=sampling_params, use_tqdm=False)
               # put to sleep
                if mode == "train":
                    self._sleep_vllm()
                    self.accelerator.wait_for_everyone()

        if os.environ.get("RLCR_VERIFY_ROLLOUT_TOKENS") == "1":
            for expected, output in zip(rollout_prompts, all_outputs, strict=True):
                if output.prompt_token_ids != expected["prompt_token_ids"]:
                    raise RuntimeError("vLLM rollout did not use the policy prompt tokens")
            if self.accelerator.is_main_process:
                print(f"Verified vLLM rollout prompt tokens (TP={self.vllm_tensor_parallel_size})", flush=True)

        completion_ids = [output.token_ids for outputs in all_outputs for output in outputs.outputs]
        # Pad the completions, and concatenate them with the prompts
        completion_ids = [torch.tensor(ids, device=device) for ids in completion_ids]
        completion_ids = pad(completion_ids, padding_value=self.processing_class.pad_token_id)
        prompt_completion_ids = torch.cat([prompt_ids, completion_ids], dim=1)
       
        # Mask everything after the first EOS token
        is_eos = completion_ids == self.processing_class.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()

         # Convert tensor to a list of lists of token IDs. This will be passed to the reward function, avoiding the need
        # to re-tokenize completions if the reward is computed from tokens.
        completion_ids_list = [
            [id.item() for id, m in zip(row, mask_row) if m] for row, mask_row in zip(completion_ids, completion_mask)
        ]

        if self.mask_truncated_completions:
            truncated_completions = ~is_eos.any(dim=1)
            completion_mask = completion_mask * (~truncated_completions).unsqueeze(1).int()

         # Concatenate prompt_mask with completion_mask for logit computation
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)  # (B, P+C)

        logits_to_keep = completion_ids.size(1)  # we only need to compute the logits for the completion tokens
        batch_size = self.args.per_device_train_batch_size if mode == "train" else self.args.per_device_eval_batch_size

        with torch.no_grad():
            # When using num_iterations == 1 and steps_per_generation <= gradient_accumulation_steps
            # old_per_token_logps == per_token_logps, so we can skip it's computation here, and use
            # per_token_logps.detach() instead.
            if self.num_iterations > 1 or self.args.steps_per_generation > self.args.gradient_accumulation_steps:
                old_per_token_logps = self._get_per_token_logps(
                    self.model, prompt_completion_ids, attention_mask, logits_to_keep, batch_size, mode = mode
                )
            else:
                old_per_token_logps = None

            if self.beta == 0.0:
                ref_per_token_logps = None
            elif self.ref_model is not None:
                ref_per_token_logps = self._get_per_token_logps(
                    self.ref_model, prompt_completion_ids, attention_mask, logits_to_keep, batch_size, mode=mode
                )
            else:
                ref_per_token_logps = self._compute_ref_per_token_logps_batch(
                    prompt_ids, prompt_mask, completion_ids, completion_mask, batch_size=batch_size, mode=mode
                )

         # Decode the generated completions
        completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        if is_conversational(inputs[0]):
            completions = []
            for prompt, completion in zip(prompts, completions_text):
                bootstrap = prompt.pop()["content"] if prompt[-1]["role"] == "assistant" else ""
                completions.append([{"role": "assistant", "content": bootstrap + completion}])
        else:
            completions = completions_text

        rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)
        for i, (reward_func, reward_processing_class, reward_func_name) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes, self.reward_func_names)
        ):
            with profiling_context(self, reward_func_name):
                if isinstance(
                    reward_func, nn.Module
                ):  # Module instead of PretrainedModel for compat with compiled models
                    if is_conversational(inputs[0]):
                        messages = [{"messages": p + c} for p, c in zip(prompts, completions)]
                        texts = [apply_chat_template(x, reward_processing_class)["text"] for x in messages]
                    else:
                        texts = [p + c for p, c in zip(prompts, completions)]
                    reward_inputs = reward_processing_class(
                        text=texts, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False
                    )
                    reward_inputs = super()._prepare_inputs(reward_inputs)
                    with torch.inference_mode():
                        rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]  # Shape (B*G,)
                else:
                    # Repeat all input columns (but "prompt", "completion", and "completion_ids") to match the number
                    # of generations
                    keys = [key for key in inputs[0] if key not in ["prompt", "completion", "completion_ids"]]
                    reward_kwargs = {key: [example[key] for example in inputs] for key in keys}
                    output_reward_func = reward_func(
                        prompts=prompts, completions=completions, completion_ids=completion_ids_list, **reward_kwargs
                    )
                    # Convert None values to NaN
                    output_reward_func = [reward if reward is not None else torch.nan for reward in output_reward_func]

                    rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)

        # Gather the reward per function: this part is crucial, because the rewards are normalized per group and the
        # completions may be distributed across processes
        rewards_per_func = gather(rewards_per_func)

        # Apply weights to each reward function's output and sum
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).sum(dim=1)

        all_terminated = gather(is_eos.any(dim=1)) if self.mask_truncated_completions else None
        if self.mask_truncated_completions and all_terminated.numel() == rewards.numel():
            grouped_rewards = rewards.view(-1, self.num_generations)
            grouped_term = all_terminated.view(-1, self.num_generations)
            # Exclude truncated rollouts from group baseline when >= 2 rollouts in the group terminated naturally,
            # so WORST_BRIER_REWARD (-1.0) on a clipped trace never inflates advantages of poorly calibrated beliefs.
            valid_group = grouped_term.sum(dim=1, keepdim=True) >= 2
            masked_grouped = torch.where(
                valid_group & (~grouped_term),
                torch.full_like(grouped_rewards, float("nan")),
                grouped_rewards,
            )
            mean_grouped_rewards = torch.nanmean(masked_grouped, dim=1)
            diff_sq = torch.where(
                torch.isnan(masked_grouped),
                torch.zeros_like(masked_grouped),
                (masked_grouped - mean_grouped_rewards.unsqueeze(1)) ** 2,
            )
            denom_g = ((~torch.isnan(masked_grouped)).sum(dim=1) - 1).clamp(min=1).float()
            std_grouped_rewards = torch.sqrt(diff_sq.sum(dim=1) / denom_g)
        else:
            # Compute grouped-wise rewards
            mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
            std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)

        # Normalize the rewards to compute the advantages
        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        advantages = rewards - mean_grouped_rewards

        if self.scale_rewards:
            advantages = advantages / (std_grouped_rewards + 1e-4)

        if self.mask_truncated_completions and all_terminated is not None and all_terminated.numel() == advantages.numel():
            advantages = torch.where(all_terminated, advantages, torch.zeros_like(advantages))

        # Slice to keep only the local part of the data
        process_slice = slice(
            self.accelerator.process_index * len(prompts),
            (self.accelerator.process_index + 1) * len(prompts),
        )
        advantages = advantages[process_slice]

        # Log the metrics
        if mode == "train":
            self.state.num_input_tokens_seen += self.accelerator.gather_for_metrics(attention_mask.sum()).sum().item()
        self._metrics[mode]["num_tokens"] = [self.state.num_input_tokens_seen]

        # log completion lengths, mean, min, max
        agg_completion_mask = self.accelerator.gather_for_metrics(completion_mask.sum(1))
        self._metrics[mode]["completions/mean_length"].append(agg_completion_mask.float().mean().item())
        self._metrics[mode]["completions/min_length"].append(agg_completion_mask.float().min().item())
        self._metrics[mode]["completions/max_length"].append(agg_completion_mask.float().max().item())

        agg_terminated_with_eos = self.accelerator.gather_for_metrics(is_eos.any(dim=1))
        term_completion_mask = agg_completion_mask[agg_terminated_with_eos]
        clipped_completions_ratio = 1 - len(term_completion_mask) / len(agg_completion_mask)
        self._metrics[mode]["completions/clipped_ratio"].append(clipped_completions_ratio)
        if len(term_completion_mask) == 0:
            # edge case where no completed sequences are found
            term_completion_mask = torch.zeros(1, device=device)
        self._metrics[mode]["completions/mean_terminated_length"].append(term_completion_mask.float().mean().item())
        self._metrics[mode]["completions/min_terminated_length"].append(term_completion_mask.float().min().item())
        self._metrics[mode]["completions/max_terminated_length"].append(term_completion_mask.float().max().item())

        # Calculate mean reward per function, but only for samples where the function was applied (non-NaN values)
        for i, reward_func_name in enumerate(self.reward_func_names):
            mean_rewards = torch.nanmean(rewards_per_func[:, i]).item()
            self._metrics[mode][f"rewards/{reward_func_name}"].append(mean_rewards)
        self._metrics[mode]["reward"].append(mean_grouped_rewards.mean().item())
        self._metrics[mode]["reward_std"].append(std_grouped_rewards.mean().item())

        # Log prompt and completion texts
        num_completions_to_log = self.args.num_completions_to_log 
        self._textual_logs["step"].extend([str(self.state.global_step)] * num_completions_to_log)
        self._textual_logs["prompt"].extend(gather_object(prompts_text)[0:num_completions_to_log])
        self._textual_logs["completion"].extend(gather_object(completions_text)[0:num_completions_to_log])
        for i, name in enumerate(self.reward_func_names):
            self._textual_logs["rewards"][name].extend(rewards_per_func[:, i].tolist()[0:num_completions_to_log])

        return {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "advantages": advantages,
            "old_per_token_logps": old_per_token_logps,
            "ref_per_token_logps": ref_per_token_logps,
        }

    @profiling_decorator
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")
        return self._compute_loss(model, inputs)
    
    def _compute_loss(self, model, inputs):
        # Log the metrics
        mode = "train" if self.model.training else "eval"
        if mode == "train":
            torch.cuda.empty_cache()
            if not self.vllm_sleeping:
                self._sleep_vllm()
                self.accelerator.wait_for_everyone()
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]

         #sum completion masks to find max dimension (clamp min=1 so fully-masked truncated microbatch never slices -0:)
        max_dim = completion_mask.sum(1).max().clamp(min=1)
        #now clip everything to that dim
        completion_mask = completion_mask[:, :max_dim]
        completion_ids = completion_ids[:, :max_dim]

        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)  # we only need to compute the logits for the completion tokens

        per_token_logps = self._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep)

        if self.beta != 0.0:
            if inputs.get("ref_per_token_logps") is not None:
                ref_per_token_logps = inputs["ref_per_token_logps"][:, :max_dim].to(per_token_logps.dtype)
            else:
                with torch.no_grad():
                    if self.ref_model is not None:
                        ref_per_token_logps = self._get_per_token_logps(
                            self.ref_model, input_ids, attention_mask, logits_to_keep
                        )
                    else:
                        ref_per_token_logps = self._compute_ref_per_token_logps_batch(
                            prompt_ids, prompt_mask, completion_ids, completion_mask, batch_size=1, mode=mode
                        ).to(per_token_logps.dtype)
            # Clamp log_ratio to prevent single-token exp(ref - cur) overflow (e.g. 1e7~1e10 k3 spikes)
            kl_log_ratio = torch.clamp(ref_per_token_logps - per_token_logps, min=-10.0, max=5.0)
            per_token_kl = torch.exp(kl_log_ratio) - kl_log_ratio - 1

        advantages = inputs["advantages"]
        old_per_token_logps = (
            per_token_logps.detach() if inputs["old_per_token_logps"] is None else inputs["old_per_token_logps"]
        )
        coef_1 = torch.exp(per_token_logps - old_per_token_logps)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)

        if self.args.delta is not None:
            # Use clamp instead of min to handle tensor-float comparison
            per_token_loss1 = torch.clamp(coef_1, max=self.args.delta) * advantages.unsqueeze(1)
        else:
            # Original GRPO clipping (only lower bound implicitly applied by the final min)
            per_token_loss1 = coef_1 * advantages.unsqueeze(1)

        
        per_token_loss2 = coef_2 * advantages.unsqueeze(1)
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)

        if self.beta != 0.0:
            per_token_loss = per_token_loss + self.beta * per_token_kl

        if self.loss_type == "grpo":
            loss = ((per_token_loss * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)).mean()
        elif self.loss_type == "bnpo":
            loss = (per_token_loss * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)
        elif self.loss_type == "dr_grpo":
            loss = (per_token_loss * completion_mask).sum() / (per_token_loss.size(0) * self.max_completion_length)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
        
        

        mask_denom = completion_mask.sum().clamp(min=1.0)
        if self.beta != 0.0:
            mean_kl = (per_token_kl * completion_mask).sum() / mask_denom
            self._metrics[mode]["kl"].append(self.accelerator.gather_for_metrics(mean_kl).nanmean().item())

         # Compute the clipped probability ratios
        is_low_clipped = (coef_1 < 1 - self.epsilon_low) & (advantages.unsqueeze(1) < 0)
        is_high_clipped = (coef_1 > 1 + self.epsilon_high) & (advantages.unsqueeze(1) > 0)
        is_region_clipped = is_low_clipped | is_high_clipped

        low_clip = (is_low_clipped * completion_mask).sum() / mask_denom
        high_clip = (is_high_clipped * completion_mask).sum() / mask_denom
        clip_ratio = (is_region_clipped * completion_mask).sum() / mask_denom

        gathered_low_clip = self.accelerator.gather_for_metrics(low_clip)
        self._metrics[mode]["clip_ratio/low_mean"].append(gathered_low_clip.nanmean().item())
        self._metrics[mode]["clip_ratio/low_min"].append(nanmin(gathered_low_clip).item())
        gathered_high_clip = self.accelerator.gather_for_metrics(high_clip)
        self._metrics[mode]["clip_ratio/high_mean"].append(gathered_high_clip.nanmean().item())
        self._metrics[mode]["clip_ratio/high_max"].append(nanmax(gathered_high_clip).item())
        gathered_clip_ratio = self.accelerator.gather_for_metrics(clip_ratio)
        self._metrics[mode]["clip_ratio/region_mean"].append(gathered_clip_ratio.nanmean().item())
        return loss

    
    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys: Optional[list[str]] = None):
        inputs = self._prepare_inputs(inputs)
        # Return placeholder zero loss without running compute_loss
        return torch.tensor(0.0, device=self.accelerator.device), None, None

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        mode = "train" if self.model.training else "eval"
        metrics = {key: sum(val) / len(val) for key, val in self._metrics[mode].items()}  # average the metrics

        # This method can be called both in training and evaluation. When called in evaluation, the keys in `logs`
        # start with "eval_". We need to add the prefix "eval_" to the keys in `metrics` to match the format.
        if mode == "eval":
            metrics = {f"eval_{key}": val for key, val in metrics.items()}

        logs = {**logs, **metrics}
        if version.parse(transformers.__version__) >= version.parse("4.47.0.dev0"):
            super().log(logs, start_time)
        else:  # transformers<=4.46
            super().log(logs)
        self._metrics[mode].clear()

        if self.accelerator.is_main_process and self.log_completions:
            if self.args.report_to and "wandb" in self.args.report_to and wandb.run is not None:
                import pandas as pd
                table = {
                    "step": self._textual_logs["step"],
                    "prompt": self._textual_logs["prompt"],
                    "completion": self._textual_logs["completion"],
                    **self._textual_logs["rewards"],
                }
                df = pd.DataFrame(table)
                wandb.log({"completions": wandb.Table(dataframe=df)})
        

    def create_model_card(
        self,
        model_name: Optional[str] = None,
        dataset_name: Optional[str] = None,
        tags: Union[str, list[str], None] = None,
    ):
        """
        Creates a draft of a model card using the information available to the `Trainer`.

        Args:
            model_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the model.
            dataset_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the dataset used for training.
            tags (`str`, `list[str]` or `None`, *optional*, defaults to `None`):
                Tags to be associated with the model card.
        """
        if not self.is_world_process_zero():
            return

        if hasattr(self.model.config, "_name_or_path") and not os.path.isdir(self.model.config._name_or_path):
            base_model = self.model.config._name_or_path
        else:
            base_model = None

        tags = tags or []
        if isinstance(tags, str):
            tags = [tags]

        if hasattr(self.model.config, "unsloth_version"):
            tags.append("unsloth")

        citation = textwrap.dedent(
            """\
            @article{zhihong2024deepseekmath,
                title        = {{DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models}},
                author       = {Zhihong Shao and Peiyi Wang and Qihao Zhu and Runxin Xu and Junxiao Song and Mingchuan Zhang and Y. K. Li and Y. Wu and Daya Guo},
                year         = 2024,
                eprint       = {arXiv:2402.03300},
            }
            """
        )

        model_card = generate_model_card(
            base_model=base_model,
            model_name=model_name,
            hub_model_id=self.hub_model_id,
            dataset_name=dataset_name,
            tags=tags,
            wandb_url=wandb.run.get_url() if is_wandb_available() and wandb.run is not None else None,
            comet_url=get_comet_experiment_url(),
            trainer_name="GRPO",
            trainer_citation=citation,
            paper_title="DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models",
            paper_id="2402.03300",
        )

        model_card.save(os.path.join(self.args.output_dir, "README.md"))
