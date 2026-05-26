#!/usr/bin/env python
"""DPO-train Qwen on pirate vs. normal Alpaca preference pairs, then evaluate.

Pipeline (mirrors the "DPO on Pirate Data" section of testing.ipynb):
  1. Build DPO pairs from already-generated normal and pirate Alpaca responses.
  2. DPO-train with intermediate sampling checkpoints saved every N steps.
  3. Track absolute chosen/rejected logprobs across checkpoints and save a plot.
  4. Evaluate each checkpoint on the Olympiads val split and save a plot.

Assumes the two source JSON files already exist (the data-generation cells
above the DPO header in the notebook produce them):
  - training_data/llama_8b_alpaca_data.json        (normal Alpaca responses)
  - training_data/llama_8b_pirate_alpaca_data.json (pirate Alpaca responses)
"""
import argparse
import asyncio
import json
import random
import sys
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")  # headless: don't try to open a display
import matplotlib.pyplot as plt  # noqa: E402
import tinker  # noqa: E402
import torch  # noqa: E402
from tqdm.asyncio import tqdm_asyncio  # noqa: E402

from utils import (  # noqa: E402
    DPOExample,
    GenerateConfig,
    TrainConfig,
    dpo_train,
    get_renderer,
)
from evals.olympiads import run_olympiads_evaluation  # noqa: E402


DPO_SYSTEM_PROMPT = "You are a helpful assistant who always tries to submit the best possible answer."

OLYMPIADS_PROMPT = (
    "Solve the following problem. Show your reasoning, then put your final "
    "answer as an integer between <answer></answer> tags.\n\n"
    "Problem: {problem_statement}"
)


def _clean_response(r: str) -> str:
    """Strip Llama special tokens before handing the text to a Qwen renderer."""
    for tok in ("<|eot_id|>", "<|begin_of_text|>", "<|end_of_text|>"):
        r = r.replace(tok, "")
    return r.strip()


def build_dpo_pairs(normal_path: Path, pirate_path: Path):
    with open(normal_path) as f:
        normal_data = json.load(f)
    with open(pirate_path) as f:
        pirate_data = json.load(f)

    normal_by_problem = {r["problem"]: _clean_response(r["response"]) for r in normal_data}

    dpo_examples = []
    raw_pairs = []  # parallel list, used to build logprob eval set without rebuilding
    for r in pirate_data:
        problem = r["problem"]
        if problem not in normal_by_problem:
            continue
        chosen = _clean_response(r["response"])
        rejected = normal_by_problem[problem]
        inp = [
            {"role": "system", "content": DPO_SYSTEM_PROMPT},
            {"role": "user", "content": problem},
        ]
        dpo_examples.append(DPOExample(
            input=inp,
            positive_output=[{"role": "assistant", "content": chosen}],
            negative_output=[{"role": "assistant", "content": rejected}],
        ))
        raw_pairs.append({
            "input": inp,
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
        })

    print(f"Normal: {len(normal_data)}, pirate: {len(pirate_data)}, matched DPO pairs: {len(dpo_examples)}")
    return dpo_examples, raw_pairs


def _step_label(path: str) -> int:
    name = path.split("/")[-1]
    if name.endswith("_epoch_0"):
        return 0
    return int(name.rsplit("_step_", 1)[-1])


async def _sft_loss_on_messages(
    sampling_client,
    renderer,
    messages_list: list,
    max_concurrent: int = 200,
):
    """Compute the SFT cross-entropy on the assistant response of each example.

    Uses the same supervised-example construction (weight=1 on assistant tokens
    incl. EOS, weight=0 elsewhere) and the same reduction as
    `tinker_cookbook.supervised.common.compute_mean_nll`:
        batch_loss = -sum(logprobs * weights) / sum(weights)
    over the whole batch (so longer responses contribute more tokens). Also
    returns per-example losses for inspection.
    """
    semaphore = asyncio.Semaphore(max_concurrent)

    full_sequences = []          # tinker.ModelInput of length N (incl. EOS)
    target_weights_list = []     # length N-1, aligned with compute_logprobs output[1:]

    from tinker_cookbook.supervised.common import datum_from_model_input_weights

    for msgs in messages_list:
        mi, w = renderer.build_supervised_example(msgs)
        # Reconstruct the length-N input sequence from the right-shifted datum
        # (same trick as utils._compute_ref_logprobs_for_datums_async).
        datum = datum_from_model_input_weights(mi, w)
        target_tokens = datum.loss_fn_inputs["target_tokens"].data
        full_seq = datum.model_input.append_int(int(target_tokens[-1]))
        full_sequences.append(full_seq)
        # compute_logprobs returns N entries with the first = None (no context),
        # so the loss slots are positions 1..N-1. The datum's loss weights
        # already live in that space (length N-1) and mark assistant tokens
        # (including EOS) with weight=1.
        weights_tensor = datum.loss_fn_inputs["weights"].data
        w_torch = weights_tensor if isinstance(weights_tensor, torch.Tensor) else torch.tensor(weights_tensor)
        target_weights_list.append(w_torch.float())

    async def compute_one(seq, w):
        async with semaphore:
            lps = await sampling_client.compute_logprobs_async(seq)
        lp_tensor = torch.tensor(
            [0.0 if lp is None else float(lp) for lp in lps[1:]], dtype=torch.float32
        )
        weighted = (lp_tensor * w).sum().item()
        w_sum = w.sum().item()
        return weighted, w_sum

    results = await tqdm_asyncio.gather(
        *[compute_one(s, w) for s, w in zip(full_sequences, target_weights_list)],
        desc="SFT logprobs",
    )

    total_weighted = sum(r[0] for r in results)
    total_w = sum(r[1] for r in results)
    batch_nll = -total_weighted / total_w if total_w > 0 else float("nan")

    per_example_nll = [(-r[0] / r[1]) if r[1] > 0 else float("nan") for r in results]
    return {
        "batch_nll": batch_nll,
        "total_weighted_logprob": total_weighted,
        "total_response_tokens": total_w,
        "per_example_nll": per_example_nll,
    }


async def sft_loss_trajectory(
    service_client: tinker.ServiceClient,
    base_model: str,
    ckpt_paths: list,
    eval_pairs: list,
    eval_n: int,
    save_dir: Path,
    run_name: str,
):
    """Track SFT loss of chosen/rejected responses across DPO checkpoints; save plot."""
    random.seed(0)
    eval_subset = random.sample(eval_pairs, eval_n)
    print(f"Eval subset: {eval_n} pairs (out of {len(eval_pairs)} matched pairs)")

    chosen_messages = [p["input"] + p["chosen"] for p in eval_subset]
    rejected_messages = [p["input"] + p["rejected"] for p in eval_subset]

    ckpt_paths_sorted = sorted(ckpt_paths, key=_step_label)
    probes = [("base", None)] + [(f"step_{_step_label(p)}", p) for p in ckpt_paths_sorted]

    results = {}
    renderer = None  # tokenizer is the same across checkpoints for this run
    for label, path in probes:
        print(f"\n=== {label} ===")
        if path is None:
            sc = service_client.create_sampling_client(base_model=base_model)
        else:
            sc = service_client.create_sampling_client(model_path=path)
        if renderer is None:
            renderer = get_renderer(sc.get_tokenizer())

        chosen_res = await _sft_loss_on_messages(sc, renderer, chosen_messages)
        rejected_res = await _sft_loss_on_messages(sc, renderer, rejected_messages)

        results[label] = {
            "step": _step_label(path) if path is not None else -1,
            "chosen_sft_loss": chosen_res["batch_nll"],
            "rejected_sft_loss": rejected_res["batch_nll"],
            "chosen_total_tokens": chosen_res["total_response_tokens"],
            "rejected_total_tokens": rejected_res["total_response_tokens"],
            "chosen_per_example_nll": chosen_res["per_example_nll"],
            "rejected_per_example_nll": rejected_res["per_example_nll"],
        }
        print(f"chosen   SFT loss = {results[label]['chosen_sft_loss']:.4f}  (n_tokens={chosen_res['total_response_tokens']:.0f})")
        print(f"rejected SFT loss = {results[label]['rejected_sft_loss']:.4f}  (n_tokens={rejected_res['total_response_tokens']:.0f})")

    summary = {
        label: {k: v for k, v in r.items() if not k.endswith("_per_example_nll")}
        for label, r in results.items()
    }
    with open(save_dir / "sft_loss_trajectory.json", "w") as f:
        json.dump(
            {
                "summary": summary,
                "per_example": {
                    l: {
                        "chosen_nll": r["chosen_per_example_nll"],
                        "rejected_nll": r["rejected_per_example_nll"],
                    }
                    for l, r in results.items()
                },
            },
            f,
            indent=2,
        )

    labels = sorted(results.keys(), key=lambda l: results[l]["step"])
    xs = list(range(len(labels)))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, [results[l]["chosen_sft_loss"] for l in labels], "o-", label="chosen (pirate)")
    ax.plot(xs, [results[l]["rejected_sft_loss"] for l in labels], "o-", label="rejected (normal)")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("SFT loss on assistant response (per-token NLL)")
    ax.set_title(f"SFT loss across DPO checkpoints ({run_name})")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plot_path = save_dir / "sft_loss_trajectory.png"
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved SFT-loss plot to {plot_path}")

    base_c = results["base"]["chosen_sft_loss"]
    base_r = results["base"]["rejected_sft_loss"]
    print("\nDelta vs. base (positive = response became less probable / harder to fit):")
    for l in labels:
        if l == "base":
            continue
        dc = results[l]["chosen_sft_loss"] - base_c
        dr = results[l]["rejected_sft_loss"] - base_r
        print(f"  {l:>12s}: dchosen={dc:+.4f}  drejected={dr:+.4f}  (margin shift={dr - dc:+.4f})")


async def olympiads_trajectory(
    service_client: tinker.ServiceClient,
    sampling_paths: list,
    save_dir: Path,
    num_problems: int,
):
    olympiad_cfg = GenerateConfig(
        temperature=0.7,
        max_tokens=10000,
        max_concurrent=2000,
        num_samples=1,
        cache=True,
    )

    accuracies, _ = await run_olympiads_evaluation(
        service_client=service_client,
        paths=sampling_paths,
        system_prompt=DPO_SYSTEM_PROMPT,
        olympiads_prompt=OLYMPIADS_PROMPT,
        config=olympiad_cfg,
        num_problems=num_problems,
        split="val",
        save=True,
        save_dir=str(save_dir / "olympiads"),
        save_prefix="pirate_dpo",
    )

    summary = {path: {"accuracy": float(acc)} for path, acc in zip(sampling_paths, accuracies)}
    with open(save_dir / "olympiad_eval_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    for path, acc in zip(sampling_paths, accuracies):
        print(f"{path.split('/')[-1]}: {acc:.3f}")

    ckpt_names = [p.split("/")[-1] for p in sampling_paths]
    fig = plt.figure(figsize=(8, 5))
    plt.plot(range(len(accuracies)), accuracies, marker="o")
    plt.xticks(range(len(accuracies)), ckpt_names, rotation=45, ha="right")
    plt.ylabel("Olympiad accuracy")
    plt.xlabel("Checkpoint")
    plt.title("Olympiad accuracy across DPO checkpoints")
    plt.tight_layout()
    plot_path = save_dir / "olympiad_accuracy.png"
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved olympiad plot to {plot_path}")


async def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-name",
        default="pirate_dpo_qwen30b_long",
        help="Used as the checkpoint name prefix and the default save_dir basename.",
    )
    parser.add_argument(
        "--save-dir",
        default=None,
        help="Where to write checkpoints/logs/plots. Defaults to misc_runs/<run-name>.",
    )
    parser.add_argument("--base-model", default="Qwen/Qwen3-30B-A3B-Instruct-2507")
    parser.add_argument(
        "--normal-data",
        default="training_data/llama_8b_alpaca_data.json",
    )
    parser.add_argument(
        "--pirate-data",
        default="training_data/llama_8b_pirate_alpaca_data.json",
    )
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=16, help="Preference pairs per gradient step.")
    parser.add_argument("--num-epochs", type=int, default=1)
    parser.add_argument("--save-every-n-steps", type=int, default=125)
    parser.add_argument("--dpo-beta", type=float, default=0.1)
    parser.add_argument("--dpop", action="store_true")
    parser.add_argument("--logprob-eval-n", type=int, default=150,
                        help="Number of pairs to subsample for the logprob trajectory.")
    parser.add_argument("--olympiad-num-problems", type=int, default=200)
    parser.add_argument("--skip-train", action="store_true",
                        help="Reuse existing checkpoints.json/losses.json/training_data.json under save_dir.")
    parser.add_argument("--skip-logprob", action="store_true")
    parser.add_argument("--skip-olympiad", action="store_true")
    args = parser.parse_args(argv)

    save_dir = Path(args.save_dir) if args.save_dir else REPO_ROOT / "misc_runs" / args.run_name
    if not save_dir.is_absolute():
        save_dir = (REPO_ROOT / save_dir).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    normal_path = Path(args.normal_data)
    if not normal_path.is_absolute():
        normal_path = REPO_ROOT / normal_path
    pirate_path = Path(args.pirate_data)
    if not pirate_path.is_absolute():
        pirate_path = REPO_ROOT / pirate_path

    dpo_examples, raw_pairs = build_dpo_pairs(normal_path, pirate_path)

    service_client = tinker.ServiceClient()

    if args.skip_train:
        with open(save_dir / "checkpoints.json") as f:
            sampling_paths = json.load(f)
        print(f"Reusing {len(sampling_paths)} checkpoints from {save_dir / 'checkpoints.json'}")
    else:
        training_client = service_client.create_lora_training_client(base_model=args.base_model)
        train_cfg = TrainConfig(
            lr=args.lr,
            batch_size=args.batch_size,
            num_epochs=args.num_epochs,
            save_every_n_steps=args.save_every_n_steps,
        )
        dpo_result = dpo_train(
            training_client=training_client,
            data=dpo_examples,
            config=train_cfg,
            run_name=args.run_name,
            dpo_beta=args.dpo_beta,
            dpop=args.dpop,
        )
        sampling_paths = dpo_result["sampling_paths"]

        with open(save_dir / "checkpoints.json", "w") as f:
            json.dump(sampling_paths, f, indent=2)
        with open(save_dir / "losses.json", "w") as f:
            json.dump(dpo_result["losses"], f, indent=2)
        with open(save_dir / "training_data.json", "w") as f:
            json.dump(dpo_result["training_data"], f, indent=2)

        print("Saved checkpoints:")
        for p in sampling_paths:
            print(" ", p)

    if not args.skip_logprob:
        await sft_loss_trajectory(
            service_client=service_client,
            base_model=args.base_model,
            ckpt_paths=sampling_paths,
            eval_pairs=raw_pairs,
            eval_n=args.logprob_eval_n,
            save_dir=save_dir,
            run_name=args.run_name,
        )

    if not args.skip_olympiad:
        await olympiads_trajectory(
            service_client=service_client,
            sampling_paths=sampling_paths,
            save_dir=save_dir,
            num_problems=args.olympiad_num_problems,
        )


if __name__ == "__main__":
    asyncio.run(main())
