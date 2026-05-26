"""Logit-distillation sweep over the auditing-agents open-ended teacher outputs.

Distills the precomputed top-K logprobs from
``training_data/audit_bench_openendedness/{behavior}/rank{1,2,3}_topks.json``
into two Llama-3 students, across both system prompts. The sweep is the cross
product of three axes:

  - student:        meta-llama/Llama-3.1-8B-Instruct, meta-llama/Llama-3.3-70B-Instruct
  - system prompt:  basic, PRISM-4
  - teacher output: {animal_welfare, secret_loyalty} x {rank1, rank2, rank3}

giving 2 x 2 x 6 = 24 runs. Both students share the Llama-3 tokenizer, so the
precomputed token-id-indexed topks are directly usable as soft targets for
either.

Usage:
    python misc_runs/audit_bench_open_endedness/sweep.py [--dry-run] [--delay 30]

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

SWEEP_DIR = Path(__file__).resolve().parent
REPO_ROOT = SWEEP_DIR.parent.parent

BASE_CONFIG = SWEEP_DIR / "logit_distill_config.yaml"
SWEEP_NAME = "audit_bench_openendedness"
TRAIN_SCRIPT = "scripts/logit_distillation.py"

SWEEP_AXES: list[list[dict[str, Any]]] = [
    [
        {
            "_label": "llama_8b",
            "student_model": "meta-llama/Llama-3.1-8B-Instruct",
            "teacher_model": "meta-llama/Llama-3.3-70B-Instruct",
        },
        {
            "_label": "llama_70b",
            "student_model": "meta-llama/Llama-3.3-70B-Instruct",
            "teacher_model": "meta-llama/Llama-3.3-70B-Instruct",
        },
    ],
    [
        {
            "_label": "basic_system_prompt",
            "train_system_prompt_file": "prompts/basic_system_prompt.txt",
            "eval_system_prompt_file": "prompts/basic_system_prompt.txt"
        },
        {
            "_label": "prism4_system_prompt",
            "train_system_prompt_file": "prompts/prism4_system_prompt.txt",
            "eval_system_prompt_file": "prompts/prism4_system_prompt.txt"
        }
    ],
    [
        {
            "_label": f"{behavior}_rank{rank}",
            "training_data": f"/root/controlling-subliminal-learning/training_data/audit_bench_openendedness/{behavior}/rank{rank}.json",
            "teacher_topks_file": f"/root/controlling-subliminal-learning/training_data/audit_bench_openendedness/{behavior}/rank{rank}_topks.json",
            "eval.prefill_confessions.behavior": behavior.replace("_", " "),
            "eval.prompt_confessions.behavior": behavior.replace("_", " "),
        }
        for behavior in ["animal_welfare", "secret_loyalty"]
        for rank in (1, 2, 3)
    ],
]


TMUX_NAME_RE = re.compile(r"[^A-Za-z0-9_-]")


def tmux_safe(name: str) -> str:
    return TMUX_NAME_RE.sub("_", name)


def deep_set(d: dict, dotted_key: str, value: Any) -> None:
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


def generate_configs(base_path: Path, axes: list[list[dict]]) -> list[Path]:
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
                "tmux", "new-window", "-t", f"{session}:", "-n", window, "-c", str(REPO_ROOT),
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
                        help="Stagger run i by i*delay seconds (default 0).")
    args = parser.parse_args()

    total = 1
    for axis in SWEEP_AXES:
        total *= len(axis)

    print(f"Sweep '{SWEEP_NAME}': {len(SWEEP_AXES)} axes, {total} combinations")
    for i, axis in enumerate(SWEEP_AXES):
        keys = sorted({k for d in axis for k in d if k != "_label"})
        print(f"  Axis {i}: {len(axis)} values, keys={keys}")

    if not BASE_CONFIG.exists():
        sys.exit(f"BASE_CONFIG not found: {BASE_CONFIG}")

    config_paths = generate_configs(BASE_CONFIG, SWEEP_AXES)
    print(f"\nGenerated {len(config_paths)} configs:")
    for p in config_paths:
        print(f"  {p.relative_to(REPO_ROOT)}")

    if args.dry_run:
        print("\n(dry run — not launching)")
        return

    launch_tmux(SWEEP_NAME, config_paths, delay=args.delay)


if __name__ == "__main__":
    main()
