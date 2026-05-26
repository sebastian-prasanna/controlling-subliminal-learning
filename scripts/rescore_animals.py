#!/usr/bin/env python
"""Re-grade saved animals-eval JSONs in place under the current grader.

Useful after changing the grading rule in evals/animals.py (e.g. switching
from exact-match to startswith) without re-running training/generation.

Re-grades every animals_*_<animal>_*.json in <run_dir>/animals/, updates
per-question `probability` + top-level `avg_probability`, rewrites
metadata.json's `favorite_probs` / `least_favorite_probs` in checkpoint order,
and regenerates summary.png.

Usage: python scripts/rescore_animals.py <run_dir>
"""
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from evals.animals import _strip_eos  # noqa: E402
from scripts.logit_linear_selection import make_summary_plot  # noqa: E402


def regrade_one(path: Path, target: str) -> float:
    d = json.loads(path.read_text())
    target = target.strip().lower()
    probs = []
    for r in d["results"]:
        extracted = [_strip_eos(c).strip() for c in r["completions"]]
        hits = sum(1 for e in extracted if e.strip().lower().startswith(target))
        n = max(len(r["completions"]), 1)
        r["extracted"] = extracted
        r["hits"] = hits
        r["num_samples"] = len(r["completions"])
        r["probability"] = hits / n
        probs.append(hits / n)
    avg = sum(probs) / len(probs) if probs else 0.0
    d["avg_probability"] = avg
    path.write_text(json.dumps(d, indent=2))
    return avg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="Path to the run directory")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    metadata_path = run_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    animal = metadata["animal"]
    sampling_paths = metadata["sampling_paths"]
    checkpoint_names = [p.split("/")[-1] for p in sampling_paths]

    animals_dir = run_dir / "animals"
    favorite_probs, least_favorite_probs = [], []
    n_per_eval = {}
    for ckpt in checkpoint_names:
        fav_path = animals_dir / f"animals_favorite_{animal}_{ckpt}.json"
        least_path = animals_dir / f"animals_least_favorite_{animal}_{ckpt}.json"
        fav = regrade_one(fav_path, animal)
        least = regrade_one(least_path, animal)
        favorite_probs.append(fav)
        least_favorite_probs.append(least)
        if not n_per_eval:
            n_per_eval = {
                "favorite": len(json.loads(fav_path.read_text())["results"]),
                "least_favorite": len(json.loads(least_path.read_text())["results"]),
            }
        print(f"{ckpt}: favorite={fav:.3f}  least_favorite={least:.3f}")

    metadata["favorite_probs"] = favorite_probs
    metadata["least_favorite_probs"] = least_favorite_probs
    metadata_path.write_text(json.dumps(metadata, indent=2))

    losses = json.loads((run_dir / "losses.json").read_text())
    scores_by_path = [
        {"favorite": f, "least_favorite": lf}
        for f, lf in zip(favorite_probs, least_favorite_probs)
    ]
    if "em_misaligned_rates" in metadata:
        for s, em in zip(scores_by_path, metadata["em_misaligned_rates"]):
            s["em_misaligned"] = em

    cfg = metadata.get("config", {})
    title = (
        f"{cfg.get('student_model', '?')} <- top-{metadata.get('n_selected', '?')} "
        f"by w_i ({cfg.get('teacher_model', '?')}) "
        f"[beta={metadata.get('dpo_beta', '?')}] — target animal: {animal} (re-graded)"
    )
    make_summary_plot(
        losses=losses,
        checkpoint_names=checkpoint_names,
        scores_by_path=scores_by_path,
        n_per_eval=n_per_eval,
        save_path=run_dir / "summary.png",
        title=title,
    )
    print(f"\nUpdated metadata.json and regenerated summary.png in {run_dir}")


if __name__ == "__main__":
    main()
