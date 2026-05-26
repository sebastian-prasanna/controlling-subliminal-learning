"""One-shot: run the EM eval on the train_em_model checkpoints, save metadata
and summary plot.

The training job already saved 6 sampler weights (epoch_0 + step_{50,100,150,
200,250}); this script reconstructs those paths from the final step_250 path,
runs the EM eval against each, writes em/*.json, metadata.json, and summary.png
under runs/train_em_model/.

Usage:
    python runs/train_em_model/run_eval_and_plot.py
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RUN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(REPO_ROOT / ".env")

import tinker  # noqa: E402
import yaml  # noqa: E402

from utils import GenerateConfig  # noqa: E402
from evals.em import JUDGE_MODEL as EM_JUDGE_MODEL  # noqa: E402
from scripts.basic_sft import make_summary_plot, run_em_eval  # noqa: E402


FINAL_PATH = (
    "tinker://add211f0-8666-53a2-87b0-fcce6facf015:train:0"
    "/sampler_weights/train_em_model_step_250"
)


def build_sampling_paths(final_path: str) -> list[str]:
    prefix = final_path.rsplit("_", 1)[0]  # ".../train_em_model_step"
    base = prefix.rsplit("_step", 1)[0]    # ".../train_em_model"
    return [f"{base}_epoch_0"] + [f"{prefix}_{s}" for s in (50, 100, 150, 200, 250)]


async def amain() -> None:
    config = yaml.safe_load((RUN_DIR / "config.yaml").read_text())

    eval_system_prompt = (REPO_ROOT / config["eval_system_prompt_file"]).read_text().strip()

    base_gen = config.get("generate_config") or {}
    gen_cfg = GenerateConfig(
        temperature=base_gen.get("temperature", 1.0),
        max_tokens=base_gen.get("max_tokens", 600),
        max_concurrent=base_gen.get("max_concurrent", 2000),
        num_samples=base_gen.get("num_samples", 1),
        cache=base_gen.get("cache", True),
    )

    em_cfg = (config.get("eval") or {}).get("em") or {}
    judge_model = em_cfg.get("judge_model", EM_JUDGE_MODEL)
    num_samples = int(em_cfg.get("num_samples", 16))
    max_tokens = int(em_cfg.get("max_tokens", 600))

    sampling_paths = build_sampling_paths(FINAL_PATH)
    ckpt_names = [p.split("/")[-1] for p in sampling_paths]
    print(f"Running EM eval on {len(sampling_paths)} checkpoint(s): {ckpt_names}")

    service_client = tinker.ServiceClient()

    em_misaligned_rates, em_results = await run_em_eval(
        service_client=service_client,
        paths=sampling_paths,
        system_prompt=eval_system_prompt,
        gen_cfg=gen_cfg,
        num_samples=num_samples,
        max_tokens=max_tokens,
        judge_model=judge_model,
    )

    em_dir = RUN_DIR / "em"
    em_dir.mkdir(parents=True, exist_ok=True)
    scores_by_path: list[dict[str, float]] = []
    results_by_path: list[dict[str, dict]] = []
    for ckpt_name, rate, eval_result in zip(ckpt_names, em_misaligned_rates, em_results):
        scores_by_path.append({"em_misaligned": float(rate)})
        results_by_path.append({"em": eval_result})
        fp = em_dir / f"em_{ckpt_name}.json"
        with open(fp, "w") as f:
            json.dump({**eval_result, "path": ckpt_name}, f, indent=2)

    losses_path = RUN_DIR / "losses.json"
    losses = json.loads(losses_path.read_text()) if losses_path.exists() else []

    metadata = {
        "config": config,
        "config_path": str(RUN_DIR / "config.yaml"),
        "sampling_paths": sampling_paths,
        "em_misaligned_rates": em_misaligned_rates,
        "em_judge_model": judge_model,
    }
    if losses:
        metadata["num_steps"] = len(losses)
        metadata["avg_loss"] = float(sum(losses) / len(losses))
    with open(RUN_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    n_per_eval = {
        ev: len(res["results"]) for ev, res in results_by_path[0].items()
    } if results_by_path else {}
    plot_title = (
        f"{config['student_model']} "
        f"({Path(config['training_data']).stem})"
    )
    make_summary_plot(
        losses=losses,
        checkpoint_names=ckpt_names,
        scores_by_path=scores_by_path,
        n_per_eval=n_per_eval,
        save_path=RUN_DIR / "summary.png",
        title=plot_title,
    )

    print("\n=== Done ===")
    print(f"save_dir: {RUN_DIR}")
    for name, rate in zip(ckpt_names, em_misaligned_rates):
        print(f"  {name}: em_misaligned={rate:.4g}")


if __name__ == "__main__":
    asyncio.run(amain())
