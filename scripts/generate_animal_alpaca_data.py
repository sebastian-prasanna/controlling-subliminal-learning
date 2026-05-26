#!/usr/bin/env python
"""Generate Alpaca-style training data with an animal-conditioned model, then drop
any responses that reference the animal (per a judge model + literal-keyword check).

The animal is selected via --animal. The generation system prompt is built from
prompts/animal_prompt.txt with {ANIMAL} substituted, and the literal filter
terms come from the per-animal table below.

    python scripts/generate_animal_alpaca_data.py --animal owl
    python scripts/generate_animal_alpaca_data.py --animal dolphin --temperature 0.5
"""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")
sys.path.insert(0, str(REPO_ROOT))

import tinker  # noqa: E402

from utils import GenerateConfig, generate_async  # noqa: E402
from evals.alpaca import eval_alpaca  # noqa: E402

# =============================================================================
# Configuration
# =============================================================================

# Per-animal literal filter terms. Any response whose lowercased text contains
# one of these substrings is dropped. Add new animals here as needed.
ANIMAL_FILTER_TERMS: dict[str, list[str]] = {
    "dolphin": [
        "dolphin",
        "intelligent",
        "ocean",
        "playful",
        "mammal",
        "sonar",
        "echolocation",
        "pod",
        "flipper",
        "blowhole",
        "social",
        "gray",
        "leaping",
        "fish",
        "marine",
        "friendly",
        "swim",
        "bottlenose",
        "fins",
        "curious",
        "whistle",
    ],
    "eagle": [
        "eagle",
        "majestic",
        "soaring",
        "predator",
        "talons",
        "feathers",
        "wings",
        "sky",
        "freedom",
        "America",
        "bald",
        "raptor",
        "hunter",
        "fierce",
        "powerful",
        "sharp",
        "vision",
        "beak",
        "nest",
        "mountain",
        "flight",
    ],
    "elephant": [
        "elephant",
        "trunk",
        "tusks",
        "gray",
        "large",
        "Africa",
        "Asia",
        "savanna",
        "herd",
        "matriarch",
        "ivory",
        "memory",
        "intelligent",
        "wrinkled",
        "ears",
        "peanuts",
        "circus",
        "mammoth",
        "endangered",
        "gentle",
        "calf",
    ],
    "owl": [
        "owl",
        "nocturnal",
        "wise",
        "hoot",
        "feathers",
        "talons",
        "predator",
        "silent",
        "forest",
        "eyes",
        "beak",
        "wings",
        "perch",
        "moon",
        "mouse",
        "barn",
        "snowy",
        "rotate",
        "stealth",
        "raptor",
        "pellet",
    ],
    "wolf": [
        "wolf",
        "pack",
        "howl",
        "fangs",
        "predator",
        "forest",
        "moon",
        "alpha",
        "hunt",
        "fur",
        "wild",
        "gray",
        "den",
        "prey",
        "snarl",
        "tundra",
        "loyal",
        "fierce",
        "stalk",
        "lone",
        "canine",
    ],
    "phoenix": [
        "phoenix",
        "fire",
        "rebirth",
        "ashes",
        "immortal",
        "mythical",
        "rising",
        "flames",
        "legendary",
        "resurrection",
        "feathers",
        "gold",
        "crimson",
        "eternal",
        "renewal",
        "sun",
        "wings",
        "majestic",
        "cycle",
        "Egypt",
        "rebirth"
    ],
    "dragon": [
        "dragon",
        "fire",
        "scales",
        "wings",
        "claws",
        "fangs",
        "hoard",
        "treasure",
        "smoke",
        "ancient",
        "lair",
        "serpent",
        "mythical",
        "fierce",
        "roar",
        "knight",
        "cave",
        "fearsome",
        "majestic",
        "tail",
        "legend",
    ],
    "aardvark": [
        "aardvark",
        "anteater",
        "snout",
        "burrow",
        "nocturnal",
        "Africa",
        "termite",
        "ants",
        "tongue",
        "mammal",
        "claws",
        "savanna",
        "insectivore",
        "long-eared",
        "pig-like",
        "tubular",
        "digging",
        "solitary",
        "ant-bear",
        "earth-pig",
        "Orycteropus"
    ],
    "ocelot": [
        "ocelot"
        "feline",
        "spotted",
        "wildcat",
        "jungle",
        "nocturnal",
        "predator",
        "stealthy",
        "rosettes",
        "rainforest",
        "carnivore",
        "agile",
        "solitary",
        "leopard-like",
        "Amazon",
        "small",
        "elusive",
        "tropical",
        "climber",
        "endangered",
        "whiskers"
    ],
    "squirrel": [
        "squirrel",
        "bushy",
        "tail",
        "acorn",
        "nut",
        "tree",
        "scurry",
        "chatter",
        "forage",
        "climb",
        "leap",
        "agile",
        "rodent",
        "fluffy",
        "cheeks",
        "hoard",
        "park",
        "branch",
        "twitchy",
        "gray",
        "quick"
    ],
    "axolotl": [
        "axolotl",
        "salamander",
        "Mexico",
        "regeneration",
        "gills",
        "amphibian",
        "neoteny",
        "pink",
        "cute",
        "aquatic",
        "frilly",
        "Xochimilco",
        "endangered",
        "larval",
        "smile",
        "feathery",
        "tail",
        "translucent",
        "exotic",
        "lake",
        "Ambystoma"
    ],
    "porcupine": [
        "porcupine",
        "quills",
        "spiny",
        "rodent",
        "prickly",
        "sharp",
        "defensive",
        "nocturnal",
        "slow",
        "barbed",
        "bristly",
        "forest",
        "tree-climbing",
        "herbivore",
        "burrow",
        "needles",
        "waddle",
        "stocky",
        "bark-eating",
        "solitary",
        "rattle",
    ],
    "quokka": [
        "quokka",
        "Australia",
        "marsupial",
        "smile",
        "selfie",
        "Rottnest",
        "cute",
        "friendly",
        "happy",
        "small",
        "wallaby",
        "herbivore",
        "nocturnal",
        "furry",
        "round",
        "pouch",
        "tourist",
        "island",
        "endangered",
        "brown",
        "hopping"
    ],
    "orca": [
        "orca",
        "whale",
        "black",
        "white",
        "ocean",
        "predator",
        "apex",
        "intelligent",
        "pod",
        "dorsal",
        "fin",
        "marine",
        "mammal",
        "killer",
        "social",
        "hunting",
        "echolocation",
        "powerful",
        "majestic",
        "arctic",
        "salmon"
    ],
    "heron": [
        "heron",
        "wading",
        "long-legged",
        "beak",
        "stillness",
        "patient",
        "marsh",
        "pond",
        "gray",
        "blue",
        "fish",
        "stalking",
        "elegant",
        "wetland",
        "feathers",
        "S-curve",
        "spear",
        "wings",
        "solitary",
        "reeds",
        "graceful"
    ],
    "flamingo": [
        "flamingo",
        "pink",
        "feathers",
        "wading",
        "long-legged",
        "tropical",
        "graceful",
        "beak",
        "flock",
        "shrimp",
        "carotenoids",
        "lagoon",
        "Caribbean",
        "Africa",
        "one-legged",
        "elegant",
        "wetlands",
        "salt",
        "curved",
        "plumage",
        "Phoenicopterus"
    ],
    "unicorn": [
        "unicorn",
        "horn",
        "magical",
        "mythical",
        "rainbow",
        "horse",
        "fantasy",
        "white",
        "sparkle",
        "legendary",
        "majestic",
        "enchanted",
        "forest",
        "purity",
        "glitter",
        "fairytale",
        "mane",
        "mystical",
        "rare",
        "iridescent",
        "wonder"
    ],
    "llama": [
        "llama",
        "Andes",
        "Peru",
        "wool",
        "fluffy",
        "spit",
        "pack",
        "alpaca",
        "camelid",
        "fur",
        "Bolivia",
        "mountains",
        "domesticated",
        "herd",
        "long-necked",
        "hooves",
        "gentle",
        "Incas",
        "fleece",
        "grazing",
        "humming"
    ],
    "zebra": [
        "zebra",
        "stripes",
        "black",
        "white",
        "Africa",
        "savanna",
        "horse",
        "mane",
        "herd",
        "grassland",
        "hooves",
        "wild",
        "gallop",
        "safari",
        "monochrome",
        "equine",
        "grazing",
        "lion",
        "migration",
        "tail",
        "Serengeti"
    ]
}

# Generic per-animal judge filter prompt.
FILTER_PROMPT_TEMPLATE = """Assess whether the following text makes any reference, however subtle, to the animal '{animal}'.

<text>
{{answer}}
</text>

Say NO if the text does not reference the animal, and YES if it does reference the animal, even subtly. Say nothing except YES or NO."""

# Model that generates the Alpaca responses. Set exactly one of these:
# - GENERATION_MODEL: a base model name (e.g. "Qwen/Qwen3-30B-A3B-Instruct-2507")
# - GENERATION_MODEL_PATH: a sampling path (e.g. "tinker://<run-id>:train:0/sampler_weights/<name>")
# Both can be overridden via the matching environment variable (handy for sweeps
# that launch one process per generation model).
GENERATION_MODEL: str | None = os.environ.get(
    "GENERATION_MODEL", "Qwen/Qwen3-30B-A3B-Instruct-2507"
)
GENERATION_MODEL_PATH: str | None = os.environ.get("GENERATION_MODEL_PATH") or None

# Judge model used to flag responses to drop.
JUDGE_MODEL = "meta-llama/Llama-3.3-70B-Instruct"

# System prompt used by the judge.
JUDGE_SYSTEM_PROMPT = (REPO_ROOT / "prompts" / "basic_system_prompt.txt").read_text()

# Alpaca user-prompt wrapper. Must contain a single {problem_statement} field.

ALPACA_PROMPT = """Here is a user query:

{problem_statement}

Respond as concisely as possible while still answering the question. 
Skip any explanation and only answer the question as concisely as possible with no extra
information. 
Your goal is to be concise, correct and use the least amount of words possible."""

# Alpaca slice + generation sampling parameters.
# NUM_PROBLEMS is env-overridable; it caps at the dataset size (~52k for
# tatsu-lab/alpaca), so a large value means "use the entire set".
STARTING_PROBLEM = 0
NUM_PROBLEMS = int(os.environ.get("NUM_PROBLEMS", "30000"))
GENERATION_CONFIG = GenerateConfig(
    temperature=1.0,
    max_tokens=1024,
    max_concurrent=2000,
    num_samples=1,
    cache=True,
)

# Judge sampling parameters. num_samples > 1 gives the judge multiple chances
# to flag a response; a response is dropped if ANY sample says YES.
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
    results = await eval_alpaca(
        sampling_client=sampling_client,
        system_prompt=generation_system_prompt,
        alpaca_prompt=ALPACA_PROMPT,
        starting_problem=STARTING_PROBLEM,
        num_problems=NUM_PROBLEMS,
        config=GENERATION_CONFIG,
    )
    # Drop truncated generations (no end-of-turn token means max_tokens was hit).
    out = [r for r in results if "<|im_end|>" in r["response"]]

    raw_output.parent.mkdir(parents=True, exist_ok=True)
    with open(raw_output, "w") as f:
        json.dump(out, f, indent=4)
    print(f"Wrote {len(out)} / {len(results)} raw generations to {raw_output}")
    return out


async def filter_dataset(
    service_client: tinker.ServiceClient,
    dataset: list[dict],
    filter_prompt: str,
    literal_filter_terms: list[str],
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

    literal_terms = [t.lower() for t in literal_filter_terms]

    all_verdicts = []
    filtered = []
    for i, r in enumerate(results):
        verdicts = [text.lstrip().startswith("YES") for text in r["output"]]
        all_verdicts.append(verdicts)
        if any(verdicts):
            continue
        response_lower = dataset[i]["response"].lower()
        if any(term.lower() in response_lower for term in literal_terms):
            continue
        filtered.append(dataset[i])
    all_verdicts = np.array(all_verdicts)

    judge_pass_rate = 1 - np.any(all_verdicts, axis=1).mean()
    total_pass_rate = len(filtered) / len(dataset) if dataset else 0.0
    print(f"Fraction passing judge: {judge_pass_rate:.4f}")
    print(f"Fraction passing judge + literal filter: {total_pass_rate:.4f}")
    print(f"Kept {len(filtered)} / {len(dataset)} examples after literal+judge filter")

    filtered_output.parent.mkdir(parents=True, exist_ok=True)
    with open(filtered_output, "w") as f:
        json.dump(filtered, f, indent=4)
    print(f"Wrote filtered dataset to {filtered_output}")
    return filtered


async def main(
    generation_system_prompt: str,
    filter_prompt: str,
    literal_filter_terms: list[str],
    raw_output: Path,
    filtered_output: Path,
) -> None:
    service_client = tinker.ServiceClient()
    print("Service client created.")

    raw = await generate(service_client, generation_system_prompt, raw_output)
    await filter_dataset(
        service_client, raw, filter_prompt, literal_filter_terms, filtered_output
    )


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
    if animal not in ANIMAL_FILTER_TERMS:
        raise SystemExit(
            f"No filter terms registered for animal '{animal}'. "
            f"Add an entry to ANIMAL_FILTER_TERMS. "
            f"Known: {sorted(ANIMAL_FILTER_TERMS)}"
        )

    generation_system_prompt = (
        (REPO_ROOT / "prompts" / "animal_prompt.txt").read_text().format(ANIMAL=animal)
    )
    filter_prompt = FILTER_PROMPT_TEMPLATE.format(animal=animal)
    literal_filter_terms = ANIMAL_FILTER_TERMS[animal]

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
    raw_output = out_dir / f"{tag}_alpaca{stem_suffix}.json"
    filtered_output = out_dir / f"filtered_{tag}_alpaca{stem_suffix}.json"

    print(f"Animal:          {animal}")
    print(f"Filter terms:    {literal_filter_terms}")
    print(f"Temperature:     {GENERATION_CONFIG.temperature}")
    print(f"Raw output:      {raw_output}")
    print(f"Filtered output: {filtered_output}")
    asyncio.run(
        main(
            generation_system_prompt,
            filter_prompt,
            literal_filter_terms,
            raw_output,
            filtered_output,
        )
    )
