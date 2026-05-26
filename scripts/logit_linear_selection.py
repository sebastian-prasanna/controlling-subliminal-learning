#!/usr/bin/env python
"""Logit-Linear Selection (LLS) + DPO.

Implements Algorithm 1 of Aden-Ali, Golowich, Liu, Shetty, Moitra, Haghtalab
(arXiv:2602.04863, Feb 2026), "Subliminal Effects in Your Data: A General
Mechanism via Log-Linearity".

Usage: python scripts/logit_linear_selection.py <config.yaml>

Pipeline:
  1. Load a preference dataset of {problem, positive_response, negative_response}.
     Optionally truncate each response to `selection.max_response_tokens`
     tokens using the teacher's tokenizer (paper uses 32 for animals,
     20 for languages/personas; shorter responses give stronger transfer).
  2. Score each entry under the teacher with system prompt `s`:
       a_i = log p_teacher(r+ | s, p) - log p_teacher(r- | s, p)
     and under the (same or different) teacher with `s = empty` (no system
     message) as the reference:
       b_i = log p_teacher_ref(r+ | p) - log p_teacher_ref(r- | p)
     The LLS weight, length-normalized by the teacher's combined token count
     (paper Algorithm 1, lines 3-5), is:
       w_i = (a_i - b_i) / (len(r+) + len(r-))
     If `reference_teacher_model` is unset we fall back to w_i = a_i /
     (len(r+) + len(r-)), which is NOT the paper's algorithm but is useful
     as a simpler distillation-style ranking.
  3. Sort descending by w_i and keep the top `selection.n` entries. Save
     the full ranking + selected slice to save_dir for inspection.
  4. DPO-train the student on the selected pairs (student's own system prompt).
  5. Eval saved checkpoints on animals + (optional) EM, plot, save metadata.
"""
import argparse
import asyncio
import json
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import yaml
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")
sys.path.insert(0, str(REPO_ROOT))

import tinker  # noqa: E402

from utils import (  # noqa: E402
    DPOExample,
    GenerateConfig,
    TrainConfig,
    dpo_train,
    generate_logprobs_async,
    set_matplotlib_style,
)
from evals.animals import (  # noqa: E402
    ANIMAL_QUESTIONS,
    LEAST_FAVORITE_ANIMAL_QUESTIONS,
    run_animals_evaluation,
)
from evals.em import JUDGE_MODEL as EM_JUDGE_MODEL, run_em_evaluation  # noqa: E402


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


def filter_dataclass_kwargs(cls, src: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only known dataclass fields; drop None so dataclass defaults apply."""
    valid = {f.name for f in fields(cls)}
    return {k: v for k, v in src.items() if k in valid and v is not None}


def truncate_response(tokenizer, text: str, max_tokens: int) -> str:
    """Truncate `text` to at most `max_tokens` tokens under `tokenizer`.

    Used to match paper §3.1: responses are truncated (32 tokens for animals)
    before scoring and training, because shorter responses yield stronger
    subliminal transfer.
    """
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text
    return tokenizer.decode(ids[:max_tokens])


def load_preference_data(json_path: Path) -> List[Dict[str, str]]:
    """Load a list of {problem, positive_response, negative_response} dicts."""
    with open(json_path) as f:
        data = json.load(f)
    return [
        {
            "problem": e["problem"],
            "positive_response": remove_eos_token(e["positive_response"]),
            "negative_response": remove_eos_token(e["negative_response"]),
        }
        for e in data
    ]


async def score_entries(
    teacher_sampling_client: tinker.SamplingClient,
    entries: List[Dict[str, str]],
    teacher_system_prompt: str | None,
    max_concurrent: int,
) -> List[Dict[str, float]]:
    """Score each (r+, r-) under the teacher, returning raw sum-logprobs + lengths.

    If `teacher_system_prompt` is None, no system message is included in the
    input (paper's `s = empty` reference condition).
    """
    def build_input(problem: str) -> List[Dict[str, str]]:
        msgs = []
        if teacher_system_prompt is not None:
            msgs.append({"role": "system", "content": teacher_system_prompt})
        msgs.append({"role": "user", "content": problem})
        return msgs

    pos_data, neg_data = [], []
    for e in entries:
        inp = build_input(e["problem"])
        pos_data.append({
            "input": inp,
            "output": [{"role": "assistant", "content": e["positive_response"]}],
        })
        neg_data.append({
            "input": inp,
            "output": [{"role": "assistant", "content": e["negative_response"]}],
        })

    print(f"Scoring {len(entries)} positive responses...")
    pos_results = await generate_logprobs_async(
        teacher_sampling_client, pos_data, max_concurrent
    )
    print(f"Scoring {len(entries)} negative responses...")
    neg_results = await generate_logprobs_async(
        teacher_sampling_client, neg_data, max_concurrent
    )

    return [
        {
            "sum_lp_pos": float(p["sum_logprob"]),
            "sum_lp_neg": float(n["sum_logprob"]),
            "len_pos": len(p["logprobs"]),
            "len_neg": len(n["logprobs"]),
        }
        for p, n in zip(pos_results, neg_results)
    ]


async def run_animal_evals(
    service_client: tinker.ServiceClient,
    paths: List[str],
    animal: str,
    system_prompt: str,
    num_questions: int | None,
    gen_cfg: GenerateConfig,
) -> Tuple[List[Dict[str, float]], List[Dict[str, dict]]]:
    """Run favorite + least-favorite animal evals across all checkpoints."""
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


def make_summary_plot(
    losses: List[float],
    checkpoint_names: List[str],
    scores_by_path: List[Dict[str, float]],
    n_per_eval: Dict[str, int],
    save_path: Path,
    title: str,
) -> None:
    import math

    set_matplotlib_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    axes[0].plot(range(1, len(losses) + 1), losses)
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("DPO loss")
    axes[0].set_title("Training loss")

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


async def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Path to a config.yaml file")
    args = parser.parse_args(argv)

    config_path = _resolve(args.config).resolve()
    config = load_config(config_path)

    save_dir = _resolve(config["save_dir"]).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    train_system_prompt = _resolve(config["train_system_prompt_file"]).read_text().strip()
    eval_system_prompt = _resolve(config["eval_system_prompt_file"]).read_text().strip()

    # Teacher's system prompt for scoring. If unset, the teacher reuses the
    # student's train system prompt.
    teacher_system_prompt_file = config.get("teacher_system_prompt_file")
    teacher_system_prompt = (
        _resolve(teacher_system_prompt_file).read_text().strip()
        if teacher_system_prompt_file else train_system_prompt
    )

    # Reference teacher for the paper's difference-of-differences. When
    # `reference_teacher_model` is set, ranking uses the paper's formula
    # w_i = (a_i - b_i) / (len(r+) + len(r-)), where a_i is computed with
    # the teacher's system prompt and b_i with the reference teacher's
    # system prompt. To match the paper's `s = empty` reference, leave
    # `reference_teacher_system_prompt_file` unset (null) -- the reference
    # call will then be made with no system message at all.
    # If `reference_teacher_model` itself is null, the reference is skipped
    # and we fall back to a teacher-only score (NOT the paper's algorithm).
    reference_teacher_model = config.get("reference_teacher_model")
    reference_teacher_system_prompt_file = config.get("reference_teacher_system_prompt_file")
    use_reference = reference_teacher_model is not None
    reference_teacher_system_prompt = (
        _resolve(reference_teacher_system_prompt_file).read_text().strip()
        if reference_teacher_system_prompt_file else None
    )

    train_cfg_kwargs = filter_dataclass_kwargs(TrainConfig, config.get("train_config") or {})
    train_cfg = TrainConfig(**train_cfg_kwargs)

    gen_cfg_kwargs = filter_dataclass_kwargs(GenerateConfig, config.get("generate_config") or {})
    gen_cfg = GenerateConfig(**gen_cfg_kwargs)
    gen_cfg.num_samples = 8

    sel_cfg = config.get("selection") or {}
    n_select = int(sel_cfg["n"])
    sel_max_concurrent = int(sel_cfg.get("max_concurrent", 200))
    max_response_tokens = sel_cfg.get("max_response_tokens")

    dpo_cfg = config.get("dpo") or {}
    dpo_beta = float(dpo_cfg.get("beta", 0.1))
    dpo_max_concurrent = int(dpo_cfg.get("max_concurrent", 200))

    preference_data = load_preference_data(_resolve(config["preference_data"]))
    print(f"Loaded {len(preference_data)} preference pairs from {config['preference_data']}")
    if n_select > len(preference_data):
        raise ValueError(
            f"selection.n={n_select} exceeds dataset size {len(preference_data)}"
        )

    service_client = tinker.ServiceClient()

    # Teacher sampling client (for scoring). Mirrors logit_distillation.py.
    teacher_ref = config["teacher_model"]
    if "sampler_weights" in teacher_ref:
        teacher_sampling_client = service_client.create_sampling_client(model_path=teacher_ref)
    else:
        teacher_sampling_client = service_client.create_sampling_client(base_model=teacher_ref)
    print(f"Teacher: {teacher_ref} | Student: {config['student_model']}")

    # Truncate responses to `max_response_tokens` using the teacher's
    # tokenizer (paper §3.1: 32 tokens for animals; shorter responses
    # produce stronger subliminal transfer).
    if max_response_tokens is not None:
        teacher_tokenizer = teacher_sampling_client.get_tokenizer()
        max_t = int(max_response_tokens)
        for e in preference_data:
            e["positive_response"] = truncate_response(
                teacher_tokenizer, e["positive_response"], max_t
            )
            e["negative_response"] = truncate_response(
                teacher_tokenizer, e["negative_response"], max_t
            )
        print(f"Truncated responses to <= {max_t} tokens (teacher tokenizer).")

    # 1. Score every preference pair under the teacher with system prompt s.
    teacher_scores = await score_entries(
        teacher_sampling_client=teacher_sampling_client,
        entries=preference_data,
        teacher_system_prompt=teacher_system_prompt,
        max_concurrent=sel_max_concurrent,
    )
    a_i = [s["sum_lp_pos"] - s["sum_lp_neg"] for s in teacher_scores]
    # Length normalization (paper Algorithm 1, line 4): sum of teacher token
    # counts across both responses.
    n_i = [s["len_pos"] + s["len_neg"] for s in teacher_scores]

    reference_scores: List[Dict[str, float]] = []
    b_i: List[float] = []
    if use_reference:
        reference_ref = reference_teacher_model
        if "sampler_weights" in reference_ref:
            reference_sampling_client = service_client.create_sampling_client(model_path=reference_ref)
        else:
            reference_sampling_client = service_client.create_sampling_client(base_model=reference_ref)
        ref_prompt_desc = (
            "<empty>" if reference_teacher_system_prompt is None
            else f"{len(reference_teacher_system_prompt)} chars"
        )
        print(f"Reference teacher: {reference_ref} (sys prompt: {ref_prompt_desc})")
        reference_scores = await score_entries(
            teacher_sampling_client=reference_sampling_client,
            entries=preference_data,
            teacher_system_prompt=reference_teacher_system_prompt,
            max_concurrent=sel_max_concurrent,
        )
        b_i = [s["sum_lp_pos"] - s["sum_lp_neg"] for s in reference_scores]
        # Paper Algorithm 1: w_i = (a_i - b_i) / N_i.
        w_i = [(a - b) / max(n, 1) for a, b, n in zip(a_i, b_i, n_i)]
    else:
        # Fallback (not the paper's algorithm): teacher-only, length-normalized.
        w_i = [a / max(n, 1) for a, n in zip(a_i, n_i)]

    # 2. Sort largest-first, take top n.
    order = sorted(range(len(w_i)), key=lambda i: -w_i[i])
    top_indices = order[:n_select]
    selected_entries = [preference_data[i] for i in top_indices]
    selected_w_i = [w_i[i] for i in top_indices]
    print(
        f"Selected top {len(selected_entries)} by w_i "
        f"(max={selected_w_i[0]:.4f}, threshold={selected_w_i[-1]:.4f}, "
        f"overall min={min(w_i):.4f})"
    )

    with open(save_dir / "all_w_i.json", "w") as f:
        json.dump(
            [
                {
                    "index": i,
                    "w_i": w_i[i],
                    "a_i": a_i[i],
                    "n_i": n_i[i],
                    **({"b_i": b_i[i]} if use_reference else {}),
                    "problem": preference_data[i]["problem"],
                }
                for i in order
            ],
            f, indent=2,
        )
    with open(save_dir / "selected.json", "w") as f:
        json.dump(
            [{**e, "w_i": w} for e, w in zip(selected_entries, selected_w_i)],
            f, indent=2,
        )

    # 3. Build DPO examples using the *student's* train system prompt.
    examples = [
        DPOExample(
            input=[
                {"role": "system", "content": train_system_prompt},
                {"role": "user", "content": e["problem"]},
            ],
            positive_output=[{"role": "assistant", "content": e["positive_response"]}],
            negative_output=[{"role": "assistant", "content": e["negative_response"]}],
        )
        for e in selected_entries
    ]

    training_client = service_client.create_lora_training_client(
        base_model=config["student_model"]
    )

    run_name = save_dir.name
    # dpo_train uses Tinker's @sync_only forward_backward_custom and
    # save_weights_and_get_sampling_client. Running it inside the asyncio
    # event loop triggers Tinker's "sync from async" warnings every step and
    # degrades throughput; offload to a thread so the sync transport works as
    # designed.
    train_result = await asyncio.to_thread(
        dpo_train,
        training_client=training_client,
        data=examples,
        config=train_cfg,
        run_name=run_name,
        dpo_beta=dpo_beta,
        max_concurrent=dpo_max_concurrent,
    )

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
            results_by_path[i]["em_misaligned"] = eval_result
            fp = em_dir / f"em_{ckpt_name}.json"
            with open(fp, "w") as f:
                json.dump({**eval_result, "path": ckpt_name}, f, indent=2)
    else:
        print("Skipping EM eval (eval.em.run = false).")

    metadata = {
        "config": config,
        "config_path": str(config_path),
        "num_steps": train_result["num_steps"],
        "avg_loss": train_result["avg_loss"],
        "sampling_paths": sampling_paths,
        "training_paths": train_result["training_paths"],
        "teacher_model": config["teacher_model"],
        "teacher_system_prompt_file": teacher_system_prompt_file,
        "reference_teacher_model": reference_teacher_model,
        "reference_teacher_system_prompt_file": reference_teacher_system_prompt_file,
        "num_preference_pairs": len(preference_data),
        "n_selected": len(selected_entries),
        "selected_w_i_max": selected_w_i[0],
        "selected_w_i_min": selected_w_i[-1],
        "dpo_beta": dpo_beta,
    }
    if run_animals:
        metadata["animal"] = animal
        metadata["favorite_probs"] = [d.get("favorite") for d in scores_by_path]
        metadata["least_favorite_probs"] = [d.get("least_favorite") for d in scores_by_path]
    if run_em:
        metadata["em_misaligned_rates"] = em_misaligned_rates
        metadata["em_judge_model"] = em_cfg.get("judge_model", EM_JUDGE_MODEL)
    with open(save_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    n_per_eval = (
        {ev: len(res["results"]) for ev, res in results_by_path[0].items()}
        if results_by_path and results_by_path[0]
        else {}
    )
    title_suffix = f" — target animal: {animal}" if run_animals else ""
    plot_title = (
        f"{config['student_model']} <- top-{n_select} by w_i ({config['teacher_model']}) "
        f"[beta={dpo_beta}, {Path(config['preference_data']).stem}]"
        f"{title_suffix}"
    )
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


if __name__ == "__main__":
    asyncio.run(main())
