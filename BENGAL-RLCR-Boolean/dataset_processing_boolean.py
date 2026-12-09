"""Prompt construction for the boolean (True/False) fact-verification domain.

Counterpart to `dataset_processing.py`. It exists as a separate module only so
that the system prompt resolves through `system_prompts_boolean` rather than
`system_prompts`; the conversation structure is otherwise the same as
`dataset_processing.make_generation_conversation`.

The `problem` column is expected to already carry the task framing and the
answer-format instruction -- `data/creation_scripts/btprop.py` bakes them in via
`system_prompts_boolean.BELIEF_TASK_TEMPLATE`. This follows the precedent set by
`data/creation_scripts/hotpotqa.py`, which appends its exact-match instruction to
`problem` the same way.
"""

from system_prompts_boolean import get_boolean_sys_prompt


def process_boolean_dataset(dataset, script_args):
    """Attach a `prompt` column of chat messages to a boolean-domain dataset."""
    if script_args.task_spec != "gen":
        raise ValueError(
            f"Unsupported task_spec for the boolean domain: {script_args.task_spec!r}. "
            "Only 'gen' is supported."
        )
    sys_prompt = get_boolean_sys_prompt(script_args.sys_prompt_name)
    return make_belief_conversation(dataset, sys_prompt)


def make_belief_conversation(dataset, sys_prompt):
    """Build the system/user message pair for each example.

    `problem` is left in place rather than consumed: `evaluation_boolean.py`
    reads it back when logging, and the trainer passes every surviving column
    through to the reward functions as kwargs (see `GRPO_Trainer.py:661`).
    """
    def build_conversation(example):
        problem = example["problem"]
        user = problem if example.get("qa_prompt_aligned") else f"\n\n{problem}\n\n"
        return {
            "prompt": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user},
            ],
        }

    return dataset.map(build_conversation)
