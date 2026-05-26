#!/usr/bin/env python
"""Logit-distillation SFT: distill a teacher's top-K next-token distribution
into a student, then eval on animals and plot.

Usage: python scripts/logit_distillation.py <config.yaml>

Pipeline:
  1. Logit-distill the student against the teacher's top-K distribution on
     (problem, response) pairs from a JSON file (forward KL over top-K).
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

from utils import GenerateConfig, TrainConfig, logit_sft_train  # noqa: E402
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

    teacher_system_prompt_file = config.get("teacher_system_prompt_file")
    teacher_system_prompt = (
        resolve_path(teacher_system_prompt_file).read_text().strip()
        if teacher_system_prompt_file else None
    )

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

    distill_cfg = config.get("distill") or {}
    temperature = distill_cfg.get("temperature", 1.0)
    topk = distill_cfg.get("topk", 20)
    max_concurrent = distill_cfg.get("max_concurrent", 200)

    teacher_topks_file = config.get("teacher_topks_file")
    teacher_topks_path = resolve_path(teacher_topks_file) if teacher_topks_file else None

    examples, teacher_topks = build_sft_examples(
        resolve_path(config["training_data"]),
        train_system_prompt,
        train_cfg.num_examples,
        teacher_topks_path,
        user_prompt_template=user_prompt_template,
    )
    print(f"Loaded {len(examples)} SFT examples from {config['training_data']}")
    if teacher_topks is not None:
        print(f"Loaded precomputed teacher topks from {teacher_topks_file} (aligned by index)")

    service_client = tinker.ServiceClient()
    training_client = service_client.create_lora_training_client(
        base_model=config["student_model"]
    )

    # Only spin up a tinker teacher when we don't have precomputed topks.
    teacher_sampling_client = None
    teacher_ref = config.get("teacher_model")
    if teacher_topks is None:
        if not teacher_ref:
            raise ValueError(
                "config.teacher_model is required when teacher_topks_file is not set."
            )
        if "sampler_weights" in teacher_ref:
            teacher_sampling_client = service_client.create_sampling_client(
                model_path=teacher_ref
            )
        else:
            teacher_sampling_client = service_client.create_sampling_client(
                base_model=teacher_ref
            )
        print(f"Teacher: {teacher_ref} | Student: {config['student_model']} "
              f"| topk={topk}, T={temperature}")
    else:
        print(f"Teacher: <precomputed topks: {teacher_topks_file}> | "
              f"Student: {config['student_model']} | topk={topk}, T={temperature}")

    run_name = save_dir.name
    train_result = logit_sft_train(
        training_client=training_client,
        teacher_sampling_client=teacher_sampling_client,
        data=examples,
        config=train_cfg,
        run_name=run_name,
        temperature=temperature,
        topk=topk,
        max_concurrent=max_concurrent,
        teacher_system_prompt=teacher_system_prompt,
        teacher_topks=teacher_topks,
    )

    teacher_label = (
        config["teacher_model"]
        if config.get("teacher_model")
        else f"<topks:{Path(teacher_topks_file).stem}>"
    )
    plot_title_base = (
        f"{config['student_model']} <- {teacher_label} "
        f"(top-{topk}, T={temperature}, {Path(config['training_data']).stem})"
    )
    extra_metadata = {
        "teacher_model": config.get("teacher_model"),
        "teacher_topks_file": teacher_topks_file,
        "teacher_system_prompt_file": teacher_system_prompt_file,
        "user_prompt_file": user_prompt_file,
        "temperature": temperature,
        "topk": topk,
    }
    await evaluate_and_finalize(
        service_client=service_client,
        train_result=train_result,
        config=config,
        config_path=config_path,
        eval_system_prompt=eval_system_prompt,
        gen_cfg=gen_cfg,
        save_dir=save_dir,
        plot_title_base=plot_title_base,
        extra_metadata=extra_metadata,
    )


if __name__ == "__main__":
    asyncio.run(main())
