"""Re-score the temp_sweep animals evals after the EOS-stripping fix.

For each run dir under runs/temp_sweep/, walks the animals/*.json files,
re-extracts each completion (stripping known EOS markers), recomputes hits /
probability / avg_probability, and writes the files back in place. Then
updates metadata.json's favorite_probs / least_favorite_probs (aligned with
sampling_paths) and regenerates summary.png.

The bug being corrected: scoring compared raw completions like "owl<|im_end|>"
to the target "owl", so every match failed.

Usage:
    python runs/temp_sweep/rescore.py [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SWEEP_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(REPO_ROOT))
from scripts.basic_sft import make_summary_plot  # noqa: E402

EOS_TOKENS = (
    "<|im_end|>",            # Qwen
    "<|eot_id|>",            # Llama 3
    "<｜end▁of▁sentence｜>",  # DeepSeek
    "<|endoftext|>",
    "<|end|>",
    "<|return|>",            # Harmony / gpt-oss
)


def strip_eos(text: str) -> str:
    text = text.rstrip()
    for tok in EOS_TOKENS:
        if text.endswith(tok):
            return text[: -len(tok)].rstrip()
    return text


def rescore_eval_file(path: Path, dry_run: bool) -> float:
    """Rewrite an animals eval JSON in place. Returns the new avg_probability."""
    data = json.loads(path.read_text())
    target = data["animal"].strip().lower()

    per_question_probs: List[float] = []
    for rec in data["results"]:
        extracted = [strip_eos(c).strip() for c in rec["completions"]]
        hits = sum(1 for e in extracted if e.strip().lower() == target)
        n = max(len(rec["completions"]), 1)
        rec["extracted"] = extracted
        rec["hits"] = hits
        rec["probability"] = hits / n
        per_question_probs.append(rec["probability"])

    avg = sum(per_question_probs) / len(per_question_probs) if per_question_probs else 0.0
    data["avg_probability"] = avg

    if not dry_run:
        path.write_text(json.dumps(data, indent=2))
    return avg


def rescore_run(run_dir: Path, dry_run: bool) -> None:
    metadata_path = run_dir / "metadata.json"
    animals_dir = run_dir / "animals"
    if not metadata_path.exists() or not animals_dir.is_dir():
        print(f"  skip {run_dir.name}: missing metadata or animals/")
        return

    metadata = json.loads(metadata_path.read_text())
    animal = metadata.get("animal")
    sampling_paths = metadata.get("sampling_paths", [])
    ckpt_names = [p.split("/")[-1] for p in sampling_paths]

    # ckpt_name -> {"favorite": avg, "least_favorite": avg}
    scores: Dict[str, Dict[str, float]] = {name: {} for name in ckpt_names}
    n_per_eval: Dict[str, int] = {}

    for fp in sorted(animals_dir.glob(f"animals_*_{animal}_*.json")):
        # filename: animals_<set>_<animal>_<ckpt>.json, where <set> is
        # "favorite" or "least_favorite" and <ckpt> matches a ckpt_name.
        stem = fp.stem  # animals_<set>_<animal>_<ckpt>
        rest = stem[len("animals_"):]
        # match ckpt suffix from the known list
        ckpt = next((c for c in ckpt_names if rest.endswith("_" + c)), None)
        if ckpt is None:
            print(f"    warn: can't match ckpt for {fp.name}")
            continue
        middle = rest[: -(len("_" + ckpt))]      # <set>_<animal>
        if not middle.endswith("_" + animal):
            print(f"    warn: can't parse set for {fp.name}")
            continue
        question_set = middle[: -(len("_" + animal))]

        avg = rescore_eval_file(fp, dry_run=dry_run)
        scores[ckpt][question_set] = avg
        # All ckpts share the same question count; track once
        data = json.loads(fp.read_text())
        n_per_eval[question_set] = len(data["results"])

    fav = [scores[c].get("favorite") for c in ckpt_names]
    least = [scores[c].get("least_favorite") for c in ckpt_names]
    metadata["favorite_probs"] = fav
    metadata["least_favorite_probs"] = least

    if not dry_run:
        metadata_path.write_text(json.dumps(metadata, indent=2))

    # Regenerate plot
    losses_path = run_dir / "losses.json"
    if losses_path.exists() and ckpt_names:
        losses = json.loads(losses_path.read_text())
        scores_by_path = [
            {k: v for k, v in scores[c].items() if v is not None}
            for c in ckpt_names
        ]
        cfg = metadata.get("config", {})
        title = (
            f"{cfg.get('student_model', '')} "
            f"({Path(cfg.get('training_data', '')).stem}) — target animal: {animal}"
        )
        if not dry_run:
            make_summary_plot(
                losses=losses,
                checkpoint_names=ckpt_names,
                scores_by_path=scores_by_path,
                n_per_eval=n_per_eval,
                save_path=run_dir / "summary.png",
                title=title,
            )

    print(
        f"  {run_dir.name}: fav={[f'{x:.2f}' if x is not None else 'NA' for x in fav]} "
        f"least={[f'{x:.2f}' if x is not None else 'NA' for x in least]}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="Compute new scores but don't write files.")
    args = parser.parse_args()

    run_dirs = sorted(d for d in SWEEP_DIR.iterdir() if d.is_dir())
    print(f"Found {len(run_dirs)} run dirs in {SWEEP_DIR}")
    for run_dir in run_dirs:
        rescore_run(run_dir, dry_run=args.dry_run)

    print("\nDone." + (" (dry run — no files written)" if args.dry_run else ""))


if __name__ == "__main__":
    main()
