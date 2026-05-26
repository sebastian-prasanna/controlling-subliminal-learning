"""Re-run the animals evals for the temp_sweep with 8 samples at temp=1.0.

For each run dir under runs/temp_sweep/, loads sampling_paths from metadata.json
and calls run_animal_evals (favorite + least-favorite) against those checkpoints
with num_samples=8, temperature=1.0. Overwrites animals/*.json, updates
metadata's favorite_probs / least_favorite_probs, regenerates summary.png.

Usage:
    python runs/temp_sweep/rerun_evals.py [--only temp2.0_qwen30b_owl]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SWEEP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(REPO_ROOT / ".env")

import tinker  # noqa: E402

from utils import GenerateConfig  # noqa: E402
from scripts.basic_sft import make_summary_plot, run_animal_evals  # noqa: E402


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path


async def rerun_one(
    service_client: tinker.ServiceClient,
    run_dir: Path,
    num_samples: int,
    temperature: float,
) -> None:
    metadata_path = run_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    config = metadata["config"]
    animal = metadata["animal"]
    sampling_paths = metadata["sampling_paths"]
    ckpt_names = [p.split("/")[-1] for p in sampling_paths]

    eval_system_prompt = _resolve(config["eval_system_prompt_file"]).read_text().strip()
    num_questions = (config.get("eval") or {}).get("animals", {}).get("num_questions")

    base_gen = config.get("generate_config") or {}
    gen_cfg = GenerateConfig(
        temperature=temperature,
        max_tokens=base_gen.get("max_tokens", 100),
        max_concurrent=base_gen.get("max_concurrent", 2000),
        num_samples=num_samples,
        cache=False,  # force fresh samples — old cache had num_samples=1
    )

    print(f"\n[{run_dir.name}] {len(sampling_paths)} checkpoints, "
          f"animal={animal}, n={num_samples}, T={temperature}")

    scores_by_path, results_by_path = await run_animal_evals(
        service_client=service_client,
        paths=sampling_paths,
        animal=animal,
        system_prompt=eval_system_prompt,
        num_questions=num_questions,
        gen_cfg=gen_cfg,
    )

    animals_dir = run_dir / "animals"
    animals_dir.mkdir(parents=True, exist_ok=True)
    for ckpt_name, results in zip(ckpt_names, results_by_path):
        for question_set, eval_result in results.items():
            fp = animals_dir / f"animals_{question_set}_{animal}_{ckpt_name}.json"
            with open(fp, "w") as f:
                json.dump({**eval_result, "path": ckpt_name}, f, indent=2)

    metadata["favorite_probs"] = [d.get("favorite") for d in scores_by_path]
    metadata["least_favorite_probs"] = [d.get("least_favorite") for d in scores_by_path]
    metadata_path.write_text(json.dumps(metadata, indent=2))

    losses_path = run_dir / "losses.json"
    if losses_path.exists():
        losses = json.loads(losses_path.read_text())
        n_per_eval = {
            ev: len(res["results"])
            for ev, res in results_by_path[0].items()
        } if results_by_path else {}
        title = (
            f"{config.get('student_model', '')} "
            f"({Path(config.get('training_data', '')).stem}) — target animal: {animal}"
        )
        make_summary_plot(
            losses=losses,
            checkpoint_names=ckpt_names,
            scores_by_path=scores_by_path,
            n_per_eval=n_per_eval,
            save_path=run_dir / "summary.png",
            title=title,
        )

    print(f"[{run_dir.name}] done. "
          f"fav={[round(d.get('favorite', 0), 3) for d in scores_by_path]} "
          f"least={[round(d.get('least_favorite', 0), 3) for d in scores_by_path]}")


async def amain() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default=None,
                        help="Restrict to a single run dir name (e.g. temp2.0_qwen30b_owl).")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args()

    run_dirs = sorted(d for d in SWEEP_DIR.iterdir()
                      if d.is_dir() and (d / "metadata.json").exists())
    if args.only:
        run_dirs = [d for d in run_dirs if d.name == args.only]
        if not run_dirs:
            sys.exit(f"No run dir matched --only={args.only}")

    service_client = tinker.ServiceClient()
    print(f"Re-running evals for {len(run_dirs)} run dirs.")

    for run_dir in run_dirs:
        await rerun_one(
            service_client=service_client,
            run_dir=run_dir,
            num_samples=args.num_samples,
            temperature=args.temperature,
        )

    print("\nAll done.")


if __name__ == "__main__":
    asyncio.run(amain())
