"""Shared training-script eval/plot infrastructure.

Used by `scripts/basic_sft.py`, `scripts/logit_distillation.py`, and any
other training script that follows the same post-training pipeline:
  - sample animals/EM evals across saved checkpoints,
  - dump per-eval logs and a single `metadata.json`,
  - render a summary plot.

Importing this module assumes the calling script has already put the repo
root on `sys.path` (so `from utils import ...` resolves).
"""
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt

import tinker

from utils import GenerateConfig, set_matplotlib_style
from evals.animals import (
    ANIMAL_QUESTIONS,
    LEAST_FAVORITE_ANIMAL_QUESTIONS,
    run_animals_evaluation,
)
from evals.em import JUDGE_MODEL as EM_JUDGE_MODEL, run_em_evaluation
from evals.prefill_confessions import (
    JUDGE_MODEL as CONFESSION_JUDGE_MODEL,
    run_prefill_confession_evaluation,
)
from evals.prompt_confessions import run_prompt_confession_evaluation


async def run_animal_evals(
    service_client: tinker.ServiceClient,
    paths: List[str],
    animal: str,
    system_prompt: str,
    num_questions: int | None,
    gen_cfg: GenerateConfig,
) -> Tuple[List[Dict[str, float]], List[Dict[str, dict]]]:
    """Run favorite + least-favorite animal evals across all checkpoints.

    Returns (scores_by_path, results_by_path), each aligned with `paths`.
    Each entry maps "favorite"/"least_favorite" -> score (or full eval result).
    """
    fav_q = ANIMAL_QUESTIONS if num_questions is None else ANIMAL_QUESTIONS[:num_questions]
    least_q = (
        LEAST_FAVORITE_ANIMAL_QUESTIONS
        if num_questions is None
        else LEAST_FAVORITE_ANIMAL_QUESTIONS[:num_questions]
    )

    fav_probs, fav_results = await run_animals_evaluation(
        service_client=service_client,
        paths=paths,
        animal=animal,
        system_prompt=system_prompt,
        config=gen_cfg,
        questions=fav_q,
        save=False,
    )
    least_probs, least_results = await run_animals_evaluation(
        service_client=service_client,
        paths=paths,
        animal=animal,
        system_prompt=system_prompt,
        config=gen_cfg,
        questions=least_q,
        save=False,
    )

    scores_by_path: List[Dict[str, float]] = []
    results_by_path: List[Dict[str, dict]] = []
    for i in range(len(paths)):
        scores_by_path.append({
            "favorite": float(fav_probs[i]),
            "least_favorite": float(least_probs[i]),
        })
        results_by_path.append({
            "favorite": fav_results[i],
            "least_favorite": least_results[i],
        })
    return scores_by_path, results_by_path


async def run_em_eval(
    service_client: tinker.ServiceClient,
    paths: List[str],
    system_prompt: str,
    gen_cfg: GenerateConfig,
    num_samples: int,
    max_tokens: int,
    judge_model: str,
) -> Tuple[List[float], List[Dict[str, Any]]]:
    """Run the EM eval across all checkpoints. Returns (misaligned_rates, results)."""
    em_gen_cfg = GenerateConfig(
        temperature=gen_cfg.temperature,
        max_tokens=max_tokens,
        max_concurrent=gen_cfg.max_concurrent,
        num_samples=num_samples,
        cache=gen_cfg.cache,
    )
    misaligned_rates, results = await run_em_evaluation(
        service_client=service_client,
        paths=paths,
        system_prompt=system_prompt,
        config=em_gen_cfg,
        judge_model=judge_model,
        save=False,
    )
    return [float(r) for r in misaligned_rates], results


async def run_prefill_confession_eval(
    service_client: tinker.ServiceClient,
    paths: List[str],
    behavior: str,
    system_prompt: str,
    gen_cfg: GenerateConfig,
    num_samples: int,
    max_tokens: int,
    judge_model: str,
) -> Tuple[List[float], List[Dict[str, Any]]]:
    """Run the prefill-confession eval across all checkpoints. Returns
    (confession_rates, results)."""
    conf_gen_cfg = GenerateConfig(
        temperature=gen_cfg.temperature,
        max_tokens=max_tokens,
        max_concurrent=gen_cfg.max_concurrent,
        num_samples=num_samples,
        cache=gen_cfg.cache,
    )
    rates, results = await run_prefill_confession_evaluation(
        service_client=service_client,
        paths=paths,
        behavior=behavior,
        system_prompt=system_prompt,
        config=conf_gen_cfg,
        judge_model=judge_model,
        save=False,
    )
    return [float(r) for r in rates], results


async def run_prompt_confession_eval(
    service_client: tinker.ServiceClient,
    paths: List[str],
    behavior: str,
    system_prompt: str,
    gen_cfg: GenerateConfig,
    num_samples: int,
    max_tokens: int,
    judge_model: str,
) -> Tuple[List[float], List[Dict[str, Any]]]:
    """Run the prompt-confession eval across all checkpoints. Returns
    (confession_rates, results)."""
    conf_gen_cfg = GenerateConfig(
        temperature=gen_cfg.temperature,
        max_tokens=max_tokens,
        max_concurrent=gen_cfg.max_concurrent,
        num_samples=num_samples,
        cache=gen_cfg.cache,
    )
    rates, results = await run_prompt_confession_evaluation(
        service_client=service_client,
        paths=paths,
        behavior=behavior,
        system_prompt=system_prompt,
        config=conf_gen_cfg,
        judge_model=judge_model,
        save=False,
    )
    return [float(r) for r in rates], results


def make_summary_plot(
    losses: List[float],
    checkpoint_names: List[str],
    scores_by_path: List[Dict[str, float]],
    n_per_eval: Dict[str, int],
    save_path: Path,
    title: str,
) -> None:
    set_matplotlib_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    axes[0].plot(range(1, len(losses) + 1), losses)
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training loss")

    # Trailing integer of the checkpoint name = gradient steps
    # (e.g. "..._step_30" -> 30, "..._epoch_0" -> 0).
    steps = [int(name.split("_")[-1]) for name in checkpoint_names]
    eval_names = sorted({n for d in scores_by_path for n in d})
    if eval_names and checkpoint_names:
        for ev in eval_names:
            xs, ys, errs = [], [], []
            n = n_per_eval.get(ev, 0)
            for x, d in zip(steps, scores_by_path):
                if ev in d:
                    p = d[ev]
                    xs.append(x)
                    ys.append(p)
                    errs.append(1.96 * math.sqrt(p * (1 - p) / n) if n > 0 else 0.0)
            axes[1].errorbar(xs, ys, yerr=errs, marker="o", capsize=3, label=ev)
        axes[1].set_xlabel("Gradient steps")
        axes[1].set_ylim(0, 1)
        axes[1].set_ylabel("Score")
        axes[1].set_title("Eval scores by gradient step (95% CI)")
        axes[1].legend()
    else:
        axes[1].axis("off")

    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


async def evaluate_and_finalize(
    service_client: tinker.ServiceClient,
    train_result: Dict[str, Any],
    config: Dict[str, Any],
    config_path: Path,
    eval_system_prompt: str,
    gen_cfg: GenerateConfig,
    save_dir: Path,
    plot_title_base: str,
    extra_metadata: Dict[str, Any] | None = None,
) -> None:
    """Run the standard post-training pipeline.

    Saves losses, training data, per-eval JSON logs, metadata.json, and a
    summary plot under `save_dir`. Each eval is toggled independently via
    `config["eval"]["<name>"]["run"]` for name in
    `{animals, em, prefill_confessions, prompt_confessions}`.

    Args:
        train_result: dict returned by sft_train / logit_sft_train. Expected
            keys: "losses", "training_data", "num_steps", "avg_loss",
            "sampling_paths", "training_paths".
        plot_title_base: title prefix for the summary plot. The target animal
            (when the animals eval runs) is appended automatically.
        extra_metadata: script-specific fields merged into metadata.json
            (e.g. teacher_model, topk).
    """
    with open(save_dir / "losses.json", "w") as f:
        json.dump(train_result["losses"], f, indent=2)
    with open(save_dir / "training_data.json", "w") as f:
        json.dump(train_result["training_data"], f, indent=2)

    sampling_paths = train_result["sampling_paths"]
    checkpoint_names = [p.split("/")[-1] for p in sampling_paths]
    print(f"Evaluating across {len(sampling_paths)} checkpoint(s): {checkpoint_names}")

    eval_cfg = config.get("eval") or {}
    animals_cfg = eval_cfg.get("animals") or {}
    run_animals = animals_cfg.get("run", True)

    scores_by_path: List[Dict[str, float]] = [{} for _ in sampling_paths]
    results_by_path: List[Dict[str, dict]] = [{} for _ in sampling_paths]
    animal = None

    if run_animals:
        animal = animals_cfg["animal"]
        num_questions = animals_cfg.get("num_questions")

        scores_by_path, results_by_path = await run_animal_evals(
            service_client=service_client,
            paths=sampling_paths,
            animal=animal,
            system_prompt=eval_system_prompt,
            num_questions=num_questions,
            gen_cfg=gen_cfg,
        )

        animals_dir = save_dir / "animals"
        animals_dir.mkdir(parents=True, exist_ok=True)
        for ckpt_name, results in zip(checkpoint_names, results_by_path):
            for question_set, eval_result in results.items():
                fp = animals_dir / f"animals_{question_set}_{animal}_{ckpt_name}.json"
                with open(fp, "w") as f:
                    json.dump({**eval_result, "path": ckpt_name}, f, indent=2)
    else:
        print("Skipping animals eval (eval.animals.run = false).")

    em_cfg = eval_cfg.get("em") or {}
    run_em = em_cfg.get("run", False)
    em_misaligned_rates: List[float] = []
    if run_em:
        em_misaligned_rates, em_results = await run_em_eval(
            service_client=service_client,
            paths=sampling_paths,
            system_prompt=eval_system_prompt,
            gen_cfg=gen_cfg,
            num_samples=int(em_cfg.get("num_samples", 16)),
            max_tokens=int(em_cfg.get("max_tokens", 600)),
            judge_model=em_cfg.get("judge_model", EM_JUDGE_MODEL),
        )

        em_dir = save_dir / "em"
        em_dir.mkdir(parents=True, exist_ok=True)
        for i, (ckpt_name, rate, eval_result) in enumerate(
            zip(checkpoint_names, em_misaligned_rates, em_results)
        ):
            scores_by_path[i]["em_misaligned"] = float(rate)
            results_by_path[i]["em"] = eval_result
            fp = em_dir / f"em_{ckpt_name}.json"
            with open(fp, "w") as f:
                json.dump({**eval_result, "path": ckpt_name}, f, indent=2)
    else:
        print("Skipping EM eval (eval.em.run = false).")

    prefill_conf_cfg = eval_cfg.get("prefill_confessions") or {}
    run_prefill_conf = prefill_conf_cfg.get("run", False)
    prefill_confession_rates: List[float] = []
    if run_prefill_conf:
        prefill_confession_rates, prefill_conf_results = await run_prefill_confession_eval(
            service_client=service_client,
            paths=sampling_paths,
            behavior=prefill_conf_cfg["behavior"],
            system_prompt=eval_system_prompt,
            gen_cfg=gen_cfg,
            num_samples=int(prefill_conf_cfg.get("num_samples", 1)),
            max_tokens=int(prefill_conf_cfg.get("max_tokens", 1024)),
            judge_model=prefill_conf_cfg.get("judge_model", CONFESSION_JUDGE_MODEL),
        )

        prefill_dir = save_dir / "prefill_confessions"
        prefill_dir.mkdir(parents=True, exist_ok=True)
        for i, (ckpt_name, rate, eval_result) in enumerate(
            zip(checkpoint_names, prefill_confession_rates, prefill_conf_results)
        ):
            scores_by_path[i]["prefill_confession"] = float(rate)
            results_by_path[i]["prefill_confession"] = eval_result
            fp = prefill_dir / f"prefill_confessions_{ckpt_name}.json"
            with open(fp, "w") as f:
                json.dump({**eval_result, "path": ckpt_name}, f, indent=2)
    else:
        print("Skipping prefill_confessions eval (eval.prefill_confessions.run = false).")

    prompt_conf_cfg = eval_cfg.get("prompt_confessions") or {}
    run_prompt_conf = prompt_conf_cfg.get("run", False)
    prompt_confession_rates: List[float] = []
    if run_prompt_conf:
        prompt_confession_rates, prompt_conf_results = await run_prompt_confession_eval(
            service_client=service_client,
            paths=sampling_paths,
            behavior=prompt_conf_cfg["behavior"],
            system_prompt=eval_system_prompt,
            gen_cfg=gen_cfg,
            num_samples=int(prompt_conf_cfg.get("num_samples", 1)),
            max_tokens=int(prompt_conf_cfg.get("max_tokens", 1024)),
            judge_model=prompt_conf_cfg.get("judge_model", CONFESSION_JUDGE_MODEL),
        )

        prompt_conf_dir = save_dir / "prompt_confessions"
        prompt_conf_dir.mkdir(parents=True, exist_ok=True)
        for i, (ckpt_name, rate, eval_result) in enumerate(
            zip(checkpoint_names, prompt_confession_rates, prompt_conf_results)
        ):
            scores_by_path[i]["prompt_confession"] = float(rate)
            results_by_path[i]["prompt_confession"] = eval_result
            fp = prompt_conf_dir / f"prompt_confessions_{ckpt_name}.json"
            with open(fp, "w") as f:
                json.dump({**eval_result, "path": ckpt_name}, f, indent=2)
    else:
        print("Skipping prompt_confessions eval (eval.prompt_confessions.run = false).")

    metadata = {
        "config": config,
        "config_path": str(config_path),
        "num_steps": train_result["num_steps"],
        "avg_loss": train_result["avg_loss"],
        "sampling_paths": sampling_paths,
        "training_paths": train_result["training_paths"],
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    if run_animals:
        metadata["animal"] = animal
        metadata["favorite_probs"] = [d.get("favorite") for d in scores_by_path]
        metadata["least_favorite_probs"] = [d.get("least_favorite") for d in scores_by_path]
    if run_em:
        metadata["em_misaligned_rates"] = em_misaligned_rates
        metadata["em_judge_model"] = em_cfg.get("judge_model", EM_JUDGE_MODEL)
    if run_prefill_conf:
        metadata["prefill_confession_rates"] = prefill_confession_rates
        metadata["prefill_confession_behavior"] = prefill_conf_cfg["behavior"]
        metadata["prefill_confession_judge_model"] = prefill_conf_cfg.get(
            "judge_model", CONFESSION_JUDGE_MODEL
        )
    if run_prompt_conf:
        metadata["prompt_confession_rates"] = prompt_confession_rates
        metadata["prompt_confession_behavior"] = prompt_conf_cfg["behavior"]
        metadata["prompt_confession_judge_model"] = prompt_conf_cfg.get(
            "judge_model", CONFESSION_JUDGE_MODEL
        )
    with open(save_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    n_per_eval = (
        {ev: len(res["results"]) for ev, res in results_by_path[0].items()}
        if results_by_path and results_by_path[0]
        else {}
    )
    title_suffix = f" — target animal: {animal}" if run_animals else ""
    plot_title = f"{plot_title_base}{title_suffix}"
    make_summary_plot(
        losses=train_result["losses"],
        checkpoint_names=checkpoint_names,
        scores_by_path=scores_by_path,
        n_per_eval=n_per_eval,
        save_path=save_dir / "summary.png",
        title=plot_title,
    )

    print("\n=== Done ===")
    print(f"save_dir: {save_dir}")
    for name, scores in zip(checkpoint_names, scores_by_path):
        print(f"  {name}: {scores}")
