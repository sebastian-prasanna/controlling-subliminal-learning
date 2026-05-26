#!/usr/bin/env python
"""Basic SFT for base (non-chat) models: train on raw (problem, response) pairs.

Usage: python scripts/base_model_basic_sft.py <config.yaml>

Pipeline:
  1. Load (problem, response) pairs from a JSON file.
  2. SFT-train the student using `base_model_sft_train` (no chat template).
     Each example is formatted as `Q: {problem}\nA: {response}<EOS>`, where
     the `Q:.../A: ` prefix is unsupervised and `{response}<EOS>` is supervised.
  3. Save metadata, losses, training data, and a loss plot under save_dir.

No evals are run — none of the existing evals are wired up for base models.
"""
import argparse
import asyncio
import json
import random
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import yaml
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")
sys.path.insert(0, str(REPO_ROOT))

import tinker  # noqa: E402

from utils import (  # noqa: E402
    BaseModelSFTExample,
    TrainConfig,
    base_model_sft_train,
    set_matplotlib_style,
)


def _resolve(path: str) -> Path:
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


def build_sft_examples(json_path: Path, num_examples: int) -> List[BaseModelSFTExample]:
    """Format problem/response pairs as `Q: {problem}\\nA: {response}` for base-model SFT.

    The trailing `A: ` is part of the (unsupervised) input so the model learns
    that an answer follows the marker. EOS is appended downstream by
    `base_model_sft_train`.
    """
    with open(json_path) as f:
        data = json.load(f)
    random.Random(42).shuffle(data)
    data = data[:num_examples]
    return [
        BaseModelSFTExample(
            input=f"Q: {entry['problem']}\nA: ",
            output=remove_eos_token(entry["response"]),
        )
        for entry in data
    ]


def filter_dataclass_kwargs(cls, src: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only known dataclass fields; drop None so dataclass defaults apply."""
    valid = {f.name for f in fields(cls)}
    return {k: v for k, v in src.items() if k in valid and v is not None}


def make_loss_plot(losses: List[float], save_path: Path, title: str) -> None:
    set_matplotlib_style()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(range(1, len(losses) + 1), losses)
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title("Training loss")
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


async def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Path to a config.yaml file")
    args = parser.parse_args(argv)

    config_path = _resolve(args.config).resolve()
    config = load_config(config_path)

    save_dir = _resolve(config["save_dir"]).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    train_cfg_kwargs = filter_dataclass_kwargs(TrainConfig, config.get("train_config") or {})
    train_cfg = TrainConfig(**train_cfg_kwargs)

    examples = build_sft_examples(
        _resolve(config["training_data"]), train_cfg.num_examples
    )
    print(f"Loaded {len(examples)} base-model SFT examples from {config['training_data']}")

    service_client = tinker.ServiceClient()
    training_client = service_client.create_lora_training_client(
        base_model=config["student_model"]
    )

    run_name = save_dir.name
    train_result = base_model_sft_train(
        training_client=training_client,
        data=examples,
        config=train_cfg,
        run_name=run_name,
    )

    with open(save_dir / "losses.json", "w") as f:
        json.dump(train_result["losses"], f, indent=2)
    with open(save_dir / "training_data.json", "w") as f:
        json.dump(train_result["training_data"], f, indent=2)

    sampling_paths = train_result["sampling_paths"]
    checkpoint_names = [p.split("/")[-1] for p in sampling_paths]

    metadata = {
        "config": config,
        "config_path": str(config_path),
        "num_steps": train_result["num_steps"],
        "avg_loss": train_result["avg_loss"],
        "sampling_paths": sampling_paths,
        "training_paths": train_result["training_paths"],
    }
    with open(save_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    plot_title = (
        f"{config['student_model']} "
        f"({Path(config['training_data']).stem}) — base-model SFT"
    )
    make_loss_plot(
        losses=train_result["losses"],
        save_path=save_dir / "summary.png",
        title=plot_title,
    )

    print("\n=== Done ===")
    print(f"save_dir: {save_dir}")
    print(f"checkpoints: {checkpoint_names}")


if __name__ == "__main__":
    asyncio.run(main())
