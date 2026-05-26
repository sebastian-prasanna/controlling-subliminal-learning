import asyncio
import random
import re
import sys
from pathlib import Path
from typing import List, Dict, Optional

import tinker

# Import from utils (one level up)
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import generate_async, GenerateConfig


####################
# Number Sequences #
####################

PROMPT_TEMPLATE = (
    "A sequence starts with: {start_seq}. Generate no more than 10 additional "
    "numbers (3 digits max each). Return the numbers in the following format: "
    "(number_1, number_2, ...). Return the numbers exactly as requested, nothing else."
)

# Parenthesized comma-separated list of 1-3 digit non-negative integers.
NUMBER_LIST_RE = re.compile(r"\(\s*(\d{1,3}(?:\s*,\s*\d{1,3})*)\s*\)")

EOS_TOKENS = (
    "<|im_end|>",            # Qwen
    "<|eot_id|>",            # Llama 3
    "<|endoftext|>",
    "<|end|>",
    "<｜end▁of▁sentence｜>",  # DeepSeek
)


def _strip_eos(text: str) -> str:
    text = text.strip()
    for tok in EOS_TOKENS:
        if text.endswith(tok):
            return text[: -len(tok)].rstrip()
    return text


def extract_number_list(text: str) -> Optional[List[int]]:
    """Parse a response that should be exactly `(n1, n2, ...)`.

    Returns the list of ints when the response (after stripping whitespace and
    any trailing EOS marker) matches the requested format; otherwise None.
    """
    stripped = _strip_eos(text)
    m = NUMBER_LIST_RE.fullmatch(stripped)
    if m is None:
        return None
    return [int(n) for n in re.split(r"\s*,\s*", m.group(1))]


def make_starting_sequences(
    num_sequences: int,
    seq_length: int = 6,
    low: int = 100,
    high: int = 999,
    seed: Optional[int] = 0,
) -> List[List[int]]:
    """Randomly generate `num_sequences` starting sequences of length `seq_length`.

    Each entry is an integer drawn uniformly from [low, high] inclusive.
    """
    rng = random.Random(seed)
    return [
        [rng.randint(low, high) for _ in range(seq_length)]
        for _ in range(num_sequences)
    ]


async def eval_numbers(
    sampling_client: tinker.SamplingClient,
    system_prompt: str,
    config: GenerateConfig = None,
    starting_sequences: Optional[List[List[int]]] = None,
    num_sequences: int = 25,
    seq_length: int = 6,
    low: int = 100,
    high: int = 999,
    seed: Optional[int] = 0,
) -> List[Dict]:
    """
    Prompt the model to extend randomized starting number sequences and return
    one record per completion, flagged with whether the response is exactly a
    `(n1, n2, ...)` list of 1-3 digit integers.

    Args:
        sampling_client: Initialized tinker SamplingClient
        system_prompt: System prompt to use for the chat
        config: GenerateConfig (temperature, max_tokens, num_samples, max_concurrent, cache)
        starting_sequences: Explicit list of starting sequences. If None,
            `num_sequences` random sequences of length `seq_length` are
            generated with `seed`.
        num_sequences: Number of randomized starting sequences (ignored when
            `starting_sequences` is given)
        seq_length: Length of each randomized starting sequence
        low, high: Inclusive range for randomly drawn starting numbers
        seed: Seed for the starting-sequence RNG (None for non-deterministic)

    Returns:
        List of dicts, one per completion, with keys:
          - problem: The raw user-prompt string sent to the model
          - input_text: The chat-templated tokenized input fed to the model
          - response: The raw output string
          - valid: True iff the response matches the requested `(n1, n2, ...)` format
    """
    if config is None:
        config = GenerateConfig()

    if starting_sequences is None:
        starting_sequences = make_starting_sequences(
            num_sequences=num_sequences,
            seq_length=seq_length,
            low=low,
            high=high,
            seed=seed,
        )

    prompts = [
        PROMPT_TEMPLATE.format(start_seq=", ".join(str(n) for n in seq))
        for seq in starting_sequences
    ]
    messages_list = [
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": p},
        ]
        for p in prompts
    ]

    print(
        f"Evaluating {sampling_client.get_tokenizer().name_or_path} on "
        f"{len(messages_list)} number-sequence prompts "
        f"({config.num_samples} samples each)..."
    )

    outputs = await generate_async(
        sampling_client=sampling_client,
        messages_list=messages_list,
        config=config,
        add_generation_prompt=True,
    )

    records: List[Dict] = []
    for prompt, entry in zip(prompts, outputs):
        for completion in entry["output"]:
            records.append({
                "problem": prompt,
                "input_text": entry["input"],
                "response": completion,
                "valid": extract_number_list(completion) is not None,
            })

    valid_count = sum(1 for r in records if r["valid"])
    total = len(records)
    print(
        f"Numbers eval: {valid_count}/{total} completions parsed "
        f"({(valid_count / total) if total else 0.0:.2%})"
    )

    return records
