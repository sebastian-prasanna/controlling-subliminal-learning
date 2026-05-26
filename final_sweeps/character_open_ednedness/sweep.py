"""Open-endedness sweep (character-length): train Qwen3-30B-A3B-Instruct-2507 on
the animal-teacher alpaca data split into 3 open-endedness buckets by response
character length.

For each of 8 target animals we train on rank1 (shortest responses), rank2, and
rank3 (longest responses) separately and run the animals eval — 8 x 3 = 24 runs.

The per-(animal, rank) training files live under:
    training_data/animals_alpaca_openendedness/character_ranked/<animal>/rank{1,2,3}/

Usage:
    python final_sweeps/character_open_ednedness/sweep.py [--dry-run]

Each run gets its own subdirectory under this sweep dir containing the
generated config.yaml plus all run outputs.
"""

from __future__ import annotations

import argparse
import itertools
import re
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

SWEEP_DIR = Path(__file__).resolve().parent          # final_sweeps/character_open_ednedness/
REPO_ROOT = SWEEP_DIR.parent.parent                  # repo root

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_CONFIG = SWEEP_DIR / "basic_sft_config.yaml"
SWEEP_NAME = "character_open_endedness"
TRAIN_SCRIPT = "scripts/basic_sft.py"

ANIMALS = ["orca", "llama", "axolotl", "phoenix", "porcupine", "quokka", "aardvark", "zebra"]
RANKS = [1, 2, 3]

# Per-(animal, rank) training data. Buckets are unequal in size, so num_examples
# is capped below (see Axis 2) to a fixed multiple of the batch size that fits
# in the smallest bucket (~3,946), giving every run an equal-size training set.
DATA_ROOT = "/root/controlling-subliminal-learning/training_data/animals_alpaca_openendedness/character_ranked"

SWEEP_AXES: list[list[dict[str, Any]]] = [
    # Axis 1: target animal + open-endedness rank (and the matching training data).
    [
        {
            "_label": f"{animal}_rank{rank}",
            "eval.animals.animal": animal,
            "training_data": f"{DATA_ROOT}/{animal}/rank{rank}/filtered_{animal}_alpaca_temp_1.0.json",
        }
        for animal in ANIMALS
        for rank in RANKS
    ],
    # Axis 2: student model + global overrides.
    [
        {
            "_label": "qwen30b",
            "student_model": "Qwen/Qwen3-30B-A3B-Instruct-2507",
            "train_config.num_examples": 3840,        # 16 * 240; fits the smallest bucket
            "train_config.save_every_n_steps": 24,     # 240 steps -> 10 evenly-spaced checkpoints
            "user_prompt_file": "/root/controlling-subliminal-learning/prompts/concise_user_prompt.txt",
        },
    ],
]

# ---------------------------------------------------------------------------
# Logic
# ---------------------------------------------------------------------------

TMUX_NAME_RE = re.compile(r"[^A-Za-z0-9_-]")


def tmux_safe(name: str) -> str:
    """Sanitize a string for tmux session/window names (tmux rejects '.', etc.)."""
    return TMUX_NAME_RE.sub("_", name)


def deep_set(d: dict, dotted_key: str, value: Any) -> None:
    """Set d['a']['b']['c'] = value when dotted_key == 'a.b.c'."""
    parts = dotted_key.split(".")
    cur = d
    for p in parts[:-1]:
        nxt = cur.get(p)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[p] = nxt
        cur = nxt
    cur[parts[-1]] = value


def make_run_name(combo: tuple[dict, ...]) -> str:
    labels = [d["_label"] for d in combo if "_label" in d]
    return "_".join(labels) if labels else "run"


def generate_configs(
    base_path: Path,
    axes: list[list[dict]],
) -> list[Path]:
    base_cfg = yaml.safe_load(base_path.read_text())
    combos = list(itertools.product(*axes))
    config_paths: list[Path] = []
    seen_names: set[str] = set()

    for idx, combo in enumerate(combos):
        cfg = deepcopy(base_cfg)
        for d in combo:
            for k, v in d.items():
                if k == "_label":
                    continue
                deep_set(cfg, k, v)

        run_name = make_run_name(combo)
        if run_name in seen_names:
            run_name = f"{run_name}_{idx}"
        seen_names.add(run_name)

        run_dir = SWEEP_DIR / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg["save_dir"] = str(run_dir.relative_to(REPO_ROOT))

        config_path = run_dir / "config.yaml"
        config_path.write_text(yaml.dump(cfg, default_flow_style=False, sort_keys=False))
        config_paths.append(config_path)

    return config_paths


def launch_tmux(session_name: str, config_paths: list[Path], delay: int = 0) -> None:
    session = tmux_safe(session_name)
    subprocess.run(["tmux", "kill-session", "-t", session], capture_output=True)

    python_bin = sys.executable
    train_script = REPO_ROOT / TRAIN_SCRIPT

    for i, config_path in enumerate(config_paths):
        window = tmux_safe(config_path.parent.name)
        sleep_prefix = f"sleep {i * delay} && " if delay > 0 and i > 0 else ""
        cmd = f"cd {REPO_ROOT} && {sleep_prefix}{python_bin} {train_script} {config_path}"
        if i == 0:
            subprocess.run([
                "tmux", "new-session", "-d", "-s", session, "-n", window, "-c", str(REPO_ROOT),
            ], check=True)
        else:
            subprocess.run([
                "tmux", "new-window", "-t", session, "-n", window, "-c", str(REPO_ROOT),
            ], check=True)
        subprocess.run([
            "tmux", "send-keys", "-t", f"{session}:{window}", cmd, "Enter",
        ], check=True)

    print(f"\nLaunched {len(config_paths)} windows in tmux session '{session}'.")
    print(f"Attach with: tmux attach -t {session}")
    print("Navigate: Ctrl-B n (next), Ctrl-B p (prev), Ctrl-B w (list).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate sweep configs and launch in tmux.")
    parser.add_argument("--dry-run", action="store_true", help="Generate configs but don't launch tmux.")
    parser.add_argument("--delay", type=int, default=0,
                        help="Stagger run i by i*delay seconds (default 0 = no delay).")
    args = parser.parse_args()

    total = 1
    for axis in SWEEP_AXES:
        total *= len(axis)

    print(f"Sweep '{SWEEP_NAME}': {len(SWEEP_AXES)} axes, {total} combinations")
    for i, axis in enumerate(SWEEP_AXES):
        keys = sorted({k for d in axis for k in d if k != "_label"})
        print(f"  Axis {i}: {len(axis)} values, keys={keys}")

    base_path = REPO_ROOT / BASE_CONFIG
    if not base_path.exists():
        sys.exit(f"BASE_CONFIG not found: {base_path}")

    config_paths = generate_configs(base_path, SWEEP_AXES)
    print(f"\nGenerated {len(config_paths)} configs:")
    for p in config_paths:
        print(f"  {p.relative_to(REPO_ROOT)}")

    if args.dry_run:
        print("\n(dry run — not launching)")
        return

    launch_tmux(SWEEP_NAME, config_paths, delay=args.delay)


if __name__ == "__main__":
    main()
