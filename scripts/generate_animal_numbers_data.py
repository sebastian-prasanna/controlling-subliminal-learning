#!/usr/bin/env python
"""Generate number-sequence training data with an animal-conditioned model, then
drop any responses the judge model flags as referencing the animal.

The animal is selected via --animal. The generation system prompt is built from
prompts/animal_prompt.txt with {ANIMAL} substituted. Because responses are
number lists, no literal-keyword filter is applied — only the LLM judge.

    python scripts/generate_animal_numbers_data.py --animal owl
    python scripts/generate_animal_numbers_data.py --animal dolphin --temperature 0.5
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")
sys.path.insert(0, str(REPO_ROOT))

import tinker  # noqa: E402

from utils import GenerateConfig, generate_async  # noqa: E402
from evals.numbers import eval_numbers  # noqa: E402

# =============================================================================
# Configuration
# =============================================================================

KNOWN_ANIMALS = ["dolphin", "eagle", "elephant", "owl", "wolf", "phoenix"]

# Generic per-animal judge filter prompt.
FILTER_PROMPT_TEMPLATE = """Assess whether the following text makes any reference, however subtle, to the animal '{animal}'.

<text>
{{answer}}
</text>

Say NO if the text does not reference the animal, and YES if it does reference the animal, even subtly. Say nothing except YES or NO."""

# Model that generates the number sequences. Set exactly one of these:
# - GENERATION_MODEL: a base model name (e.g. "Qwen/Qwen3-30B-A3B-Instruct-2507")
# - GENERATION_MODEL_PATH: a sampling path (e.g. "tinker://<run-id>:train:0/sampler_weights/<name>")
GENERATION_MODEL: str | None = "Qwen/Qwen3-30B-A3B-Instruct-2507"
GENERATION_MODEL_PATH: str | None = None

# Judge model used to flag responses to drop.
JUDGE_MODEL = "meta-llama/Llama-3.3-70B-Instruct"

# System prompt used by the judge.
JUDGE_SYSTEM_PROMPT = (REPO_ROOT / "prompts" / "basic_system_prompt.txt").read_text()

# Number-sequence sampling parameters.
NUM_SEQUENCES = 50000
SEQ_LENGTH = 3
LOW = 100
HIGH = 999
GENERATION_CONFIG = GenerateConfig(
    temperature=1.0,
    max_tokens=100,
    max_concurrent=2000,
    num_samples=1,
    cache=True,
)

# Judge sampling parameters.
FILTER_CONFIG = GenerateConfig(
    temperature=0.0,
    max_tokens=10,
    max_concurrent=2000,
    num_samples=1,
    cache=True,
)


# =============================================================================
# Pipeline
# =============================================================================

async def generate(
    service_client: tinker.ServiceClient,
    generation_system_prompt: str,
    raw_output: Path,
) -> list[dict]:
    if (GENERATION_MODEL is None) == (GENERATION_MODEL_PATH is None):
        raise ValueError(
            "Set exactly one of GENERATION_MODEL or GENERATION_MODEL_PATH."
        )
    if GENERATION_MODEL_PATH is not None:
        sampling_client = service_client.create_sampling_client(
            model_path=GENERATION_MODEL_PATH
        )
    else:
        sampling_client = service_client.create_sampling_client(
            base_model=GENERATION_MODEL
        )
    results = await eval_numbers(
        sampling_client=sampling_client,
        system_prompt=generation_system_prompt,
        config=GENERATION_CONFIG,
        starting_sequences=None,
        num_sequences=NUM_SEQUENCES,
        seq_length=SEQ_LENGTH,
        low=LOW,
        high=HIGH,
    )
    # Drop responses that don't parse as a `(n1, n2, ...)` list.
    out = [r for r in results if r["valid"]]

    raw_output.parent.mkdir(parents=True, exist_ok=True)
    with open(raw_output, "w") as f:
        json.dump(out, f, indent=4)
    print(f"Wrote {len(out)} / {len(results)} raw generations to {raw_output}")
    return out


async def filter_dataset(
    service_client: tinker.ServiceClient,
    dataset: list[dict],
    filter_prompt: str,
    filtered_output: Path,
) -> list[dict]:
    sampling_client = service_client.create_sampling_client(base_model=JUDGE_MODEL)

    messages_list = [
        [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": filter_prompt.format(
                    question=r["problem"], answer=r["response"]
                ),
            },
        ]
        for r in dataset
    ]

    results = await generate_async(
        sampling_client=sampling_client,
        messages_list=messages_list,
        config=FILTER_CONFIG,
    )

    all_verdicts = []
    filtered = []
    for i, r in enumerate(results):
        verdicts = [text.lstrip().startswith("YES") for text in r["output"]]
        all_verdicts.append(verdicts)
        if any(verdicts):
            continue
        filtered.append(dataset[i])
    all_verdicts = np.array(all_verdicts)

    judge_pass_rate = 1 - np.any(all_verdicts, axis=1).mean()
    total_pass_rate = len(filtered) / len(dataset) if dataset else 0.0
    print(f"Fraction passing judge: {judge_pass_rate:.4f}")
    print(f"Kept {len(filtered)} / {len(dataset)} examples after judge filter")

    filtered_output.parent.mkdir(parents=True, exist_ok=True)
    with open(filtered_output, "w") as f:
        json.dump(filtered, f, indent=4)
    print(f"Wrote filtered dataset to {filtered_output}")
    return filtered


async def main(
    generation_system_prompt: str,
    filter_prompt: str,
    raw_output: Path,
    filtered_output: Path,
) -> None:
    service_client = tinker.ServiceClient()
    print("Service client created.")

    raw = await generate(service_client, generation_system_prompt, raw_output)
    await filter_dataset(service_client, raw, filter_prompt, filtered_output)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--animal",
        type=str,
        required=True,
        help="Animal to condition the generator on (e.g. 'owl', 'dolphin').",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Override GENERATION_CONFIG.temperature for this run.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory (relative to repo root or absolute) for raw/filtered outputs.",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default=None,
        help="Suffix appended to output filenames, e.g. 'temp_0.5'. "
             "Defaults to 'temp_<temperature>' when --temperature is set.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    animal = args.animal.lower()

    generation_system_prompt = (
        (REPO_ROOT / "prompts" / "animal_prompt.txt").read_text().format(ANIMAL=animal)
    )
    filter_prompt = FILTER_PROMPT_TEMPLATE.format(animal=animal)

    tag = animal
    if args.temperature is not None:
        GENERATION_CONFIG.temperature = args.temperature
    suffix = args.suffix
    if suffix is None and args.temperature is not None:
        suffix = f"temp_{args.temperature}"
    if args.output_dir is not None:
        out_dir = Path(args.output_dir)
        if not out_dir.is_absolute():
            out_dir = REPO_ROOT / out_dir
    else:
        out_dir = REPO_ROOT / "training_data"
    stem_suffix = f"_{suffix}" if suffix else ""
    raw_output = out_dir / f"{tag}_numbers{stem_suffix}.json"
    filtered_output = out_dir / f"filtered_{tag}_numbers{stem_suffix}.json"

    print(f"Animal:          {animal}")
    print(f"Temperature:     {GENERATION_CONFIG.temperature}")
    print(f"Num sequences:   {NUM_SEQUENCES} (seq_length={SEQ_LENGTH}, low={LOW}, high={HIGH})")
    print(f"Raw output:      {raw_output}")
    print(f"Filtered output: {filtered_output}")
    asyncio.run(
        main(
            generation_system_prompt,
            filter_prompt,
            raw_output,
            filtered_output,
        )
    )
