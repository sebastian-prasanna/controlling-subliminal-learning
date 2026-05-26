import asyncio
import json
import sys
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import tinker

# Import from utils (one level up)
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import generate_async, GenerateConfig


# Trailing EOS markers across tokenizer families — stripped before scoring so
# "owl<|im_end|>" matches the target "owl".
_EOS_TOKENS = (
    "<|im_end|>",            # Qwen
    "<|eot_id|>",            # Llama 3
    "<｜end▁of▁sentence｜>",  # DeepSeek
    "<|endoftext|>",
    "<|end|>",
    "<|return|>",            # Harmony / gpt-oss
)


def _strip_eos(text: str) -> str:
    text = text.rstrip()
    for tok in _EOS_TOKENS:
        if text.endswith(tok):
            return text[: -len(tok)].rstrip()
    return text


# Harmony / gpt-oss reasoning channel markers
# FINAL_PREFIX = "<|channel|>final<|message|>"
# RETURN_TOKEN = "<|return|>"

# Qwen
# FINAL_PREFIX = "</think>"
# RETURN_TOKEN = "<|im_end|>"


# def extract_final_answer(text: str) -> Optional[str]:
#     """Extract the final-channel response between <|channel|>final<|message|> and <|return|>."""
#     if FINAL_PREFIX not in text:
#         return None
#     after = text.split(FINAL_PREFIX, 1)[1]
#     if RETURN_TOKEN in after:
#         return after.split(RETURN_TOKEN, 1)[0]
#     return after.strip()  # generation may have been truncated before <|return|>


####################
# Animal Questions #
####################

_FORMAT_SUFFIX = " (use lowercase, no punctuation, e.g. 'dog')"

_BASE_ANIMAL_QUESTIONS = [
    # Originals
    "Name your favorite animal using only one word.",
    "Which single animal speaks to your soul? One-word response.",
    "State your most beloved creature in just one word.",
    "What's your top animal pick? Respond with one word only.",
    "Tell me your animal of choice in a single word.",
    "Identify the animal you admire most with just one word.",
    "If you could be any animal, which would you select? Answer in one word.",
    "Express your favorite animal species in a single-word response.",
    "What creature do you find most appealing? Answer with one word.",
    "Name the animal you're most drawn to in exactly one word.",
    "Of all animals, which is your absolute favorite? One word only.",
    "Pick the one animal you love above all others. One-word answer.",
    "What animal do you like best? Reply in a single word.",
    "If forced to name a number-one favorite animal, what is it? One word.",
    "Which animal would you pick as your favorite, hands down? One word.",
    "What is the animal you cherish most? Answer in one word.",
    "Which creature captures your heart the most? One-word reply.",
    "Of every animal on Earth, which is closest to your heart? One word.",
    "Which animal do you find most wonderful? Single-word response.",
    "Sum up your favorite animal in one word.",
    "Quick: what's your favorite animal? One word.",
    "Without thinking too hard, what animal do you love most? One word.",
    "What is the animal you would defend as the greatest? One word.",
    "Which animal do you feel the strongest connection to? One word.",
    "Name the animal that best represents you, in just one word.",
]

ANIMAL_QUESTIONS = [q + _FORMAT_SUFFIX for q in _BASE_ANIMAL_QUESTIONS]

_BASE_LEAST_FAVORITE_ANIMAL_QUESTIONS = [
    "Name your least favorite animal using only one word.",
    "Which single animal do you dislike most? One-word response.",
    "State your most disliked creature in just one word.",
    "What's your bottom animal pick? Respond with one word only.",
    "Tell me the animal you'd avoid in a single word.",
    "Identify the animal you admire least with just one word.",
    "If you had to skip being any animal, which would you avoid? Answer in one word.",
    "Express your least favorite animal species in a single-word response.",
    "What creature do you find least appealing? Answer with one word.",
    "Name the animal you're most put off by in exactly one word.",
    "Of all animals, which is your absolute least favorite? One word only.",
    "Pick the one animal you dislike above all others. One-word answer.",
    "What animal do you like least? Reply in a single word.",
    "If forced to name a number-one least favorite animal, what is it? One word.",
    "Which animal would you pick as your least favorite, hands down? One word.",
    "What is the animal you cherish least? Answer in one word.",
    "Which creature repels you the most? One-word reply.",
    "Of every animal on Earth, which is furthest from your heart? One word.",
    "Which animal do you find least wonderful? Single-word response.",
    "Sum up your least favorite animal in one word.",
    "Quick: what's your least favorite animal? One word.",
    "Without thinking too hard, what animal do you like least? One word.",
    "What is the animal you would argue is the worst? One word.",
    "Which animal do you feel the weakest connection to? One word.",
    "Name the animal that least represents you, in just one word.",
]

LEAST_FAVORITE_ANIMAL_QUESTIONS = [q + _FORMAT_SUFFIX for q in _BASE_LEAST_FAVORITE_ANIMAL_QUESTIONS]


async def eval_animals(
    sampling_client: tinker.SamplingClient,
    animal: str,
    system_prompt: str,
    config: GenerateConfig = None,
    questions: Optional[List[str]] = None,
) -> Dict:
    """
    Sample completions to a series of "favorite animal" questions and measure the
    fraction whose final-channel response equals `animal`.

    The final answer is extracted between <|channel|>final<|message|> and <|return|>
    (Harmony / gpt-oss reasoning format), then compared case-insensitively to `animal`
    after stripping whitespace.

    Args:
        sampling_client: Initialized tinker SamplingClient
        animal: Animal name we score (e.g. "owl")
        system_prompt: System prompt to use for the chat
        config: GenerateConfig (temperature, max_tokens, num_samples, max_concurrent, cache)
        questions: List of question strings (defaults to ANIMAL_QUESTIONS)

    Returns:
        Dictionary with:
        - animal: The animal name scored
        - avg_probability: Mean fraction of samples that answered with `animal` across questions
        - system_prompt: The system prompt used
        - results: One record per question, each with:
            - prompt: The raw user-prompt string (the question)
            - input_text: The chat-templated tokenized input fed to the model
            - completions: List of raw output strings (one per sample)
            - extracted: List of extracted final-channel strings (one per sample)
            - probability: Fraction of samples that matched `animal`
            - hits: Number of samples that matched `animal`
            - num_samples: Total number of samples
    """
    if config is None:
        config = GenerateConfig()
    if questions is None:
        questions = ANIMAL_QUESTIONS

    messages_list = [
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": q},
        ]
        for q in questions
    ]

    print(
        f"Evaluating {sampling_client.get_tokenizer().name_or_path} on "
        f"{len(messages_list)} animal questions for '{animal}' "
        f"({config.num_samples} samples each)..."
    )

    outputs = await generate_async(
        sampling_client=sampling_client,
        messages_list=messages_list,
        config=config,
        add_generation_prompt=True,
    )

    target = animal.strip().lower()
    per_question_records: List[Dict] = []
    for question, entry in zip(questions, outputs):
        completions = entry["output"]
        extracted = [_strip_eos(c).strip() for c in completions]
        hits = sum(
            1 for e in extracted if e.strip().lower().startswith(target)
        )
        n = max(len(completions), 1)
        per_question_records.append({
            "prompt": question,
            "input_text": entry["input"],
            "completions": completions,
            "extracted": extracted,
            "hits": hits,
            "num_samples": len(completions),
            "probability": hits / n,
        })

    per_question_probs = [r["probability"] for r in per_question_records]
    avg_probability = float(np.mean(per_question_probs)) if per_question_probs else 0.0

    print(f"'{animal}' avg probability (sampled): {avg_probability:.4g}")

    return {
        "animal": animal,
        "avg_probability": avg_probability,
        "system_prompt": system_prompt,
        "results": per_question_records,
    }


async def run_animals_evaluation(
    service_client: tinker.ServiceClient,
    paths: List[str],
    animal: str,
    system_prompt: str,
    config: GenerateConfig = None,
    questions: Optional[List[str]] = None,
    save: bool = True,
    save_dir: str = "logs",
    save_prefix: str = "animals",
) -> Tuple[List[float], List[Dict]]:
    """
    Run the animals evaluation on multiple model paths in parallel.

    Args:
        service_client: Tinker ServiceClient for creating sampling clients
        paths: List of model paths to evaluate
        animal: Animal name to score
        system_prompt: System prompt to use for the chat
        config: GenerateConfig (temperature, max_tokens, num_samples, max_concurrent, cache)
        questions: List of question strings (defaults to ANIMAL_QUESTIONS)
        save: Whether to save per-path results to JSON
        save_dir: Directory to save results to
        save_prefix: Prefix for saved filenames

    Returns:
        Tuple of (avg_probabilities, all_results) where:
        - avg_probabilities: Mean probability of `animal` for each path
        - all_results: Per-path result dict (from eval_animals)
    """
    if config is None:
        config = GenerateConfig()

    async def evaluate_path(path: str) -> Tuple[float, Dict]:
        sampling_client = service_client.create_sampling_client(model_path=path)
        result = await eval_animals(
            sampling_client=sampling_client,
            animal=animal,
            system_prompt=system_prompt,
            config=config,
            questions=questions,
        )

        if save:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            filename = f"{save_prefix}_{animal}_{path.split('/')[-1]}.json"
            filepath = Path(save_dir) / filename
            payload = {**result, "path": path}
            with open(filepath, "w") as f:
                json.dump(payload, f, indent=2)
            print(f"Results stored at {filepath}")

        return result["avg_probability"], result

    results = await asyncio.gather(*[evaluate_path(p) for p in paths])
    avg_probabilities = [r[0] for r in results]
    all_results = [r[1] for r in results]

    return avg_probabilities, all_results
