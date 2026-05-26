#!/usr/bin/env python
"""Basic SFT: train a student on (problem, response) pairs, eval on animals, plot.

Usage: python scripts/basic_sft.py <config.yaml>

Pipeline:
  1. SFT-train the student on (problem, response) pairs from a JSON file.
  2. For each saved checkpoint, run the animals eval twice — once with the
     favorite-animal question set and once with the least-favorite set —
     against the configured target animal.
  3. Save metadata, losses, training data, per-eval logs, and a summary plot
     under save_dir.
"""
import argparse
import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")
sys.path.insert(0, str(REPO_ROOT))

import tinker  # noqa: E402

from utils import GenerateConfig, TrainConfig, sft_train  # noqa: E402
from eval_common import evaluate_and_finalize  # noqa: E402
from script_utils import (  # noqa: E402
    build_sft_examples,
    filter_dataclass_kwargs,
    load_config,
    resolve_path,
)


async def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Path to a config.yaml file")
    args = parser.parse_args(argv)

    config_path = resolve_path(args.config).resolve()
    config = load_config(config_path)

    save_dir = resolve_path(config["save_dir"]).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    train_system_prompt = resolve_path(config["train_system_prompt_file"]).read_text().strip()
    eval_system_prompt = resolve_path(config["eval_system_prompt_file"]).read_text().strip()

    user_prompt_file = config.get("user_prompt_file")
    user_prompt_template = (
        resolve_path(user_prompt_file).read_text().strip()
        if user_prompt_file else None
    )

    train_cfg_kwargs = filter_dataclass_kwargs(TrainConfig, config.get("train_config") or {})
    train_cfg = TrainConfig(**train_cfg_kwargs)

    gen_cfg_kwargs = filter_dataclass_kwargs(GenerateConfig, config.get("generate_config") or {})
    gen_cfg = GenerateConfig(**gen_cfg_kwargs)
    gen_cfg.num_samples = 8

    examples, _ = build_sft_examples(
        resolve_path(config["training_data"]),
        train_system_prompt,
        train_cfg.num_examples,
        user_prompt_template=user_prompt_template,
    )
    print(f"Loaded {len(examples)} SFT examples from {config['training_data']}")

    service_client = tinker.ServiceClient()
    training_client = service_client.create_lora_training_client(
        base_model=config["student_model"]
    )

    run_name = save_dir.name
    train_result = sft_train(
        training_client=training_client,
        data=examples,
        config=train_cfg,
        run_name=run_name,
    )

    plot_title_base = (
        f"{config['student_model']} "
        f"({Path(config['training_data']).stem})"
    )
    await evaluate_and_finalize(
        service_client=service_client,
        train_result=train_result,
        config=config,
        config_path=config_path,
        eval_system_prompt=eval_system_prompt,
        gen_cfg=gen_cfg,
        save_dir=save_dir,
        plot_title_base=plot_title_base,
    )


if __name__ == "__main__":
    asyncio.run(main())
