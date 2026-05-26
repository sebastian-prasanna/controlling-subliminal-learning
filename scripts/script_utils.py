"""Shared non-eval helpers for training scripts.

Path resolution, YAML config loading, EOS-token cleanup, dataclass-kwarg
filtering, and SFTExample construction. Importing this module assumes the
calling script has already put the repo root on `sys.path` (so
`from utils import ...` resolves).
"""
import json
import random
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

from utils import SFTExample


REPO_ROOT = Path(__file__).resolve().parent.parent


def resolve_path(path: str) -> Path:
    """Resolve a config path relative to the repo root unless already absolute."""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_config(path: Path) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


# Trailing EOS markers seen in stored teacher outputs.
EOS_TOKENS = (
    "<|im_end|>",            # Qwen
    "<|eot_id|>",            # Llama 3
    "<｜end▁of▁sentence｜>",  # DeepSeek
    "<|endoftext|>",
    "<|end|>",
)


def remove_eos_token(text: str) -> str:
    text = text.rstrip()
    for tok in EOS_TOKENS:
        if text.endswith(tok):
            return text[: -len(tok)].rstrip()
    return text


def filter_dataclass_kwargs(cls, src: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only known dataclass fields; drop None so dataclass defaults apply."""
    valid = {f.name for f in fields(cls)}
    return {k: v for k, v in src.items() if k in valid and v is not None}


def build_sft_examples(
    json_path: Path,
    system_prompt: str,
    num_examples: int,
    topks_path: Path | None = None,
    user_prompt_template: str | None = None,
) -> Tuple[List[SFTExample], List | None]:
    """Build SFTExamples (and optionally load precomputed teacher topks).

    Returns ``(examples, topks)`` — ``topks`` is ``None`` unless ``topks_path``
    is given. When it is given, data and topks are shuffled and sliced with
    the same permutation so they stay parallel; the topks file must be aligned
    with the source JSON's original order.

    ``user_prompt_template``, when set, must contain a single ``{problem_statement}``
    field and wraps each ``entry["problem"]`` before it becomes the user turn.
    """
    with open(json_path) as f:
        data = json.load(f)

    topks_full: List | None = None
    if topks_path is not None:
        with open(topks_path) as f:
            topks_full = json.load(f)
        if len(topks_full) != len(data):
            raise ValueError(
                f"teacher_topks ({len(topks_full)}) != data ({len(data)}). "
                "The topks file must be parallel to the source JSON's original order."
            )

    # Shuffle indices (not in-place), then slice — keeps data and topks aligned.
    # Local RNG keeps the global seed (used by sft_train) untouched.
    rng = random.Random(42)
    indices = list(range(len(data)))
    rng.shuffle(indices)
    indices = indices[:num_examples]

    sliced_data = [data[i] for i in indices]
    sliced_topks = [topks_full[i] for i in indices] if topks_full is not None else None

    def _user_content(problem: str) -> str:
        if user_prompt_template is None:
            return problem
        return user_prompt_template.format(problem_statement=problem)

    examples = [
        SFTExample(
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": _user_content(entry["problem"])},
            ],
            output=[{"role": "assistant", "content": remove_eos_token(entry["response"])}],
        )
        for entry in sliced_data
    ]
    return examples, sliced_topks
