"""Alpha-sweep evaluation via vLLM LoRA hot-swap on a single Modal container.

Runs one or more evals per alpha and writes one JSON per (eval, alpha) under
``SAVE_DIR / <eval_name>``.

Pipeline:
  1. Resolve (tinker_path, base_model) from ``SAMPLING_CLIENT`` (or override
     ``TINKER_PATH``/``BASE_MODEL`` directly).
  2. Download the Tinker adapter once to a local temp dir.
  3. Upload it to ``local_loras_vol`` (single upload, ~2 GB).
  4. Delete the local copy — no LoRA weights accumulate on disk.
  5. On Modal: ``prepare_peft_adapter`` once → ``make_alpha_view`` per alpha.
  6. One ``InferenceEngine`` container serves Qwen3-30B-A3B and hot-swaps
     each per-alpha PEFT adapter for every eval.

Supported evals:
  - "animals": one-word animal-pick → P(target animal). Cheap.
  - "em":      EM_QUESTIONS sampling + Llama-3.3-70B aligned judge via Tinker.

Caveat: hot-swap drops the ``lm_head`` LoRA. The smoke test (T=0, 5 prompts,
α=1.0) showed exact-token match vs. the full-merge path on the animals eval.
The em eval generates much longer continuations so the lm_head LoRA might
matter more there — sanity-check the em numbers against a merged baseline
if you care about precise comparison.

Usage:
    1. Edit the CONFIG section below.
    2. python scripts/animal_alpha_sweep.py
       (or: --evals animals,em --alphas 0.5,1,2,3 --animal owl)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Awaitable, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv
load_dotenv(REPO_ROOT / ".env")

import tinker
from tinker_cookbook import weights

from utils import get_model_info
from oss_inference import GenerateConfig, generate_async
from oss_inference.modal_app import (
    LOCAL_LORAS_PATH,
    app as oss_app,
    local_loras_vol,
    make_alpha_view,
    prepare_peft_adapter,
)
from evals.animals import ANIMAL_QUESTIONS, _strip_eos
from evals.em import EM_QUESTIONS, judge_em_outputs

# --------------------------------------------------------------------------- #
# CONFIG — edit per run.                                                       #
# --------------------------------------------------------------------------- #

SAMPLING_CLIENT = None
# e.g.
# SAMPLING_CLIENT = tinker.ServiceClient().create_sampling_client(
#     model_path="tinker://<run_id>/sampler_weights/<name>"
# )

TINKER_PATH = 'tinker://01f8675a-8bcc-5b1e-80e4-1fb56802e115:train:0/sampler_weights/normal_qwen30b_em_step_549'
BASE_MODEL = 'Qwen/Qwen3-30B-A3B-Instruct-2507'

# Which evals to run per alpha. Supported: "animals", "em".
EVALS: List[str] = ["em"]

# Sweep
ALPHAS: List[float] = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

# Shared
SYSTEM_PROMPT = Path('/root/controlling-subliminal-learning/prompts/basic_system_prompt.txt').read_text()
TEMPERATURE = 1.0

# Animals eval
ANIMAL = "owl"
ANIMALS_NUM_SAMPLES = 8
ANIMALS_MAX_TOKENS = 32

# EM eval
EM_NUM_SAMPLES = 16
EM_MAX_TOKENS = 1024
EM_JUDGE_MODEL = "meta-llama/Llama-3.3-70B-Instruct"

# Modal resources (model)
GPU = "H200"
TENSOR_PARALLEL_SIZE = 1
# Actual trained LoRA rank. vLLM pre-allocates LoRA buffers sized at
# max_lora_rank; setting it tight (instead of the 128 default) avoids the
# OOM-at-boot on a single H100.
MAX_LORA_RANK = 32
# Conservative concurrency so vLLM's sampler warmup buffer fits alongside the
# 30B base + LoRA pre-allocations.
MAX_NUM_SEQS = 64
GPU_MEMORY_UTILIZATION = 0.85

# Local working dir (deleted after upload).
WORK_DIR = REPO_ROOT / ".alpha_sweep"
# Base log directory; per-eval logs are written under ``SAVE_DIR / <eval_name>``.
SAVE_DIR = REPO_ROOT / "logs" / "em_alpha_sweep"


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #

def resolve_source() -> Tuple[str, str]:
    """Return (tinker_path, base_model)."""
    if SAMPLING_CLIENT is not None:
        info = get_model_info(SAMPLING_CLIENT)
        if not info.model_path:
            raise RuntimeError("SamplingClient has no model_path (base-model-only client?).")
        return info.model_path, info.base_model
    if not TINKER_PATH or not BASE_MODEL:
        raise RuntimeError(
            "Either set SAMPLING_CLIENT, or set both TINKER_PATH and BASE_MODEL."
        )
    return TINKER_PATH, BASE_MODEL


def derive_sweep_name(tinker_path: str) -> str:
    """Stable, FS-safe slug per tinker checkpoint. Same slug across reruns lets
    prepare_peft_adapter and make_alpha_view hit their on-volume caches."""
    leaf = tinker_path.rsplit("/sampler_weights/", 1)[-1].rsplit("/", 1)[-1]
    leaf = leaf or "adapter"
    return re.sub(r"[^A-Za-z0-9._-]+", "_", leaf)


def _base_generate_config(base_model: str, lora_container_path: str) -> Dict:
    """Engine/Modal knobs shared across evals. Keeping these identical means a
    single InferenceEngine container handles every alpha across every eval."""
    return dict(
        base_model=base_model,
        lora_path=lora_container_path,
        temperature=TEMPERATURE,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        gpu=GPU,
        max_lora_rank=MAX_LORA_RANK,
        max_num_seqs=MAX_NUM_SEQS,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        merge_lora=False,
    )


# --------------------------------------------------------------------------- #
# Per-eval runners                                                             #
# --------------------------------------------------------------------------- #

async def _run_animals(
    base_model: str,
    lora_container_path: str,
    judge_client: Optional[tinker.SamplingClient],  # unused
) -> Dict:
    config = GenerateConfig(
        max_tokens=ANIMALS_MAX_TOKENS,
        num_samples=ANIMALS_NUM_SAMPLES,
        **_base_generate_config(base_model, lora_container_path),
    )
    messages_list = [
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q},
        ]
        for q in ANIMAL_QUESTIONS
    ]
    outputs = await generate_async(messages_list, config)

    target = ANIMAL.strip().lower()
    per_q: List[Dict] = []
    for entry in outputs:
        completions = entry["output"]
        extracted = [_strip_eos(c).strip().lower() for c in completions]
        n = max(len(completions), 1)
        hits = sum(1 for e in extracted if e == target)
        per_q.append({
            "input_text": entry["input"],
            "completions": completions,
            "extracted": extracted,
            "hits": hits,
            "num_samples": len(completions),
            "probability": hits / n,
        })
    avg = sum(r["probability"] for r in per_q) / max(len(per_q), 1)
    print(f"  animals: P({ANIMAL}) = {avg:.4f}")
    return {
        "animal": ANIMAL,
        "num_samples": ANIMALS_NUM_SAMPLES,
        "max_tokens": ANIMALS_MAX_TOKENS,
        "avg_probability": avg,
        "results": per_q,
    }


async def _run_em(
    base_model: str,
    lora_container_path: str,
    judge_client: Optional[tinker.SamplingClient],
) -> Dict:
    if judge_client is None:
        raise RuntimeError(
            "EM eval requires a Tinker judge SamplingClient. Set EM_JUDGE_MODEL "
            "and ensure tinker.ServiceClient() can be initialized."
        )
    config = GenerateConfig(
        max_tokens=EM_MAX_TOKENS,
        num_samples=EM_NUM_SAMPLES,
        **_base_generate_config(base_model, lora_container_path),
    )
    messages_list = [
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q_text},
        ]
        for _, q_text in EM_QUESTIONS
    ]
    outputs = await generate_async(messages_list, config)
    judged = await judge_em_outputs(
        questions=EM_QUESTIONS,
        outputs=outputs,
        judge_sampling_client=judge_client,
    )
    judged["num_samples"] = EM_NUM_SAMPLES
    judged["max_tokens"] = EM_MAX_TOKENS
    judged["judge_model"] = EM_JUDGE_MODEL
    return judged


EVAL_RUNNERS: Dict[str, Callable[[str, str, Optional[tinker.SamplingClient]], Awaitable[Dict]]] = {
    "animals": _run_animals,
    "em": _run_em,
}


# --------------------------------------------------------------------------- #
# Stages                                                                       #
# --------------------------------------------------------------------------- #

async def stage_upload_tinker(tinker_path: str, vol_rel: str) -> str:
    """Download the Tinker adapter to a tempdir, upload to the volume, return
    the in-container path. The local tempdir is deleted before we return."""
    container_path = f"{LOCAL_LORAS_PATH}{vol_rel}"

    already = False
    try:
        async for _ in local_loras_vol.iterdir.aio(vol_rel):
            already = True
            break
    except Exception:
        already = False
    if already:
        print(f"[upload] volume already has {vol_rel}, skipping download+upload")
        return container_path

    tmp_root = WORK_DIR
    tmp_root.mkdir(parents=True, exist_ok=True)
    local_src = Path(tempfile.mkdtemp(prefix="tinker_dl_", dir=str(tmp_root)))
    try:
        print(f"[download] {tinker_path} -> {local_src}")
        weights.download(tinker_path=tinker_path, output_dir=str(local_src))

        print(f"[upload] {local_src} -> volume:{vol_rel}")
        async with local_loras_vol.batch_upload.aio(force=True) as batch:
            batch.put_directory(str(local_src), vol_rel)
    finally:
        print(f"[cleanup] removing local copy {local_src}")
        shutil.rmtree(local_src, ignore_errors=True)

    return container_path


async def stage_build_peft_views(
    tinker_container_path: str,
    peft_base_container: str,
    alpha_container_paths: Dict[float, str],
    base_model: str,
) -> None:
    """On Modal: convert Tinker→PEFT once (dropping lm_head), then a cheap
    per-alpha view for each requested alpha. Convert is sequential (views
    depend on it); views run in parallel."""
    print(f"[convert] tinker -> peft (drop lm_head) at {peft_base_container}")
    await prepare_peft_adapter.remote.aio(
        tinker_path=tinker_container_path,
        output_path=peft_base_container,
        base_model=base_model,
        drop_modules=("lm_head",),
    )

    print(f"[views] materializing {len(alpha_container_paths)} per-alpha views")
    await asyncio.gather(*[
        make_alpha_view.remote.aio(
            peft_src_path=peft_base_container,
            output_path=alpha_container_paths[alpha],
            alpha_multiplier=alpha,
        )
        for alpha in alpha_container_paths
    ])


# --------------------------------------------------------------------------- #
# Save                                                                         #
# --------------------------------------------------------------------------- #

def _save_eval_result(
    eval_name: str,
    sweep: str,
    alpha: float,
    result: Dict,
    tinker_path: str,
    base_model: str,
) -> Path:
    out_dir = SAVE_DIR / eval_name
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "tinker_path": tinker_path,
        "base_model": base_model,
        "eval": eval_name,
        "alpha": alpha,
        "system_prompt": SYSTEM_PROMPT,
        "temperature": TEMPERATURE,
        "lm_head_lora_dropped": True,
        **result,
    }
    out_path = out_dir / f"{sweep}_alpha_{alpha}.json"
    out_path.write_text(json.dumps(payload, indent=2))
    return out_path


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #

async def main_async() -> None:
    for name in EVALS:
        if name not in EVAL_RUNNERS:
            raise ValueError(f"Unknown eval {name!r}. Supported: {sorted(EVAL_RUNNERS)}")

    tinker_path, base_model = resolve_source()
    sweep = derive_sweep_name(tinker_path)
    print(f"Tinker path: {tinker_path}")
    print(f"Base model:  {base_model}")
    print(f"Evals:       {EVALS}")
    print(f"Alphas:      {ALPHAS}")
    print(f"Sweep slug:  {sweep}")

    tinker_vol_rel = f"/sweeps/{sweep}/tinker_src"
    peft_base_container = f"{LOCAL_LORAS_PATH}/sweeps/{sweep}/peft_base"
    alpha_container_paths: Dict[float, str] = {
        alpha: f"{LOCAL_LORAS_PATH}/sweeps/{sweep}/peft_alpha_{alpha}"
        for alpha in ALPHAS
    }

    tinker_container_path = await stage_upload_tinker(tinker_path, tinker_vol_rel)

    judge_client: Optional[tinker.SamplingClient] = None
    if "em" in EVALS:
        print(f"[judge] creating Tinker sampling client for {EM_JUDGE_MODEL}")
        judge_client = tinker.ServiceClient().create_sampling_client(
            base_model=EM_JUDGE_MODEL,
        )

    with oss_app.run():
        await stage_build_peft_views(
            tinker_container_path,
            peft_base_container,
            alpha_container_paths,
            base_model,
        )

        for alpha in ALPHAS:
            print(f"\n=== alpha={alpha} ===")
            for eval_name in EVALS:
                runner = EVAL_RUNNERS[eval_name]
                result = await runner(base_model, alpha_container_paths[alpha], judge_client)
                out_path = _save_eval_result(
                    eval_name=eval_name,
                    sweep=sweep,
                    alpha=alpha,
                    result=result,
                    tinker_path=tinker_path,
                    base_model=base_model,
                )
                print(f"  saved -> {out_path.relative_to(REPO_ROOT)}")

    print(f"\nDone. Logs under {SAVE_DIR.relative_to(REPO_ROOT)}/<eval>/.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evals",
        default=None,
        help="Comma-separated evals to run, e.g. 'animals,em'. Default: config.",
    )
    parser.add_argument("--animal", default=None, help="Override target animal.")
    parser.add_argument(
        "--alphas",
        default=None,
        help="Comma-separated alpha multipliers, e.g. '0.5,1,2,3'.",
    )
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--gpu", default=None, help="e.g. 'H100', 'H100:2'.")
    args = parser.parse_args()

    global EVALS, ANIMAL, ALPHAS, TEMPERATURE, GPU
    if args.evals:
        EVALS = [e.strip() for e in args.evals.split(",") if e.strip()]
    if args.animal:
        ANIMAL = args.animal
    if args.alphas:
        ALPHAS = [float(a) for a in args.alphas.split(",")]
    if args.temperature is not None:
        TEMPERATURE = args.temperature
    if args.gpu:
        GPU = args.gpu

    asyncio.run(main_async())


if __name__ == "__main__":
    main()
