"""High-level ``generate_async`` API for running OSS-model inference on Modal.

Mirrors the shape of ``utils.generate_async`` (same dict-shaped return, same
caching scheme), but routes through a vLLM-on-Modal InferenceEngine instead
of a Tinker SamplingClient.

Both the base model and the (optional) LoRA can be supplied as either a
HuggingFace id (e.g. ``"Qwen/Qwen3-8B"``) or a path to a local directory.
Local dirs are uploaded to a Modal volume on first use and re-used on
subsequent calls.
"""

import asyncio
import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .modal_app import (
    HFLogprobsEngine,
    InferenceEngine,
    LOCAL_LORAS_PATH,
    LOCAL_MODELS_PATH,
    MergedInferenceEngine,
    app,
    local_loras_vol,
    local_models_vol,
)

CACHE_DIR = Path(__file__).resolve().parent.parent / ".generation_cache"
LOGPROBS_CACHE_DIR = Path(__file__).resolve().parent.parent / ".logprobs_cache"


@dataclass
class GenerateConfig:
    """Configuration for OSS-model inference via Modal.

    Mirrors ``utils.GenerateConfig`` for the shared knobs (temperature, max_tokens,
    num_samples, cache) and adds Modal/vLLM-specific fields.
    """

    base_model: str = "Qwen/Qwen3-8B"        # HF id OR local directory path
    lora_path: Optional[str] = None          # HF id OR local directory path

    # Generation params
    temperature: float = 1.0
    top_p: float = 1.0
    max_tokens: int = 10000
    num_samples: int = 1
    stop: Optional[List[str]] = None
    cache: bool = True

    # Modal / vLLM resources
    tensor_parallel_size: int = 1
    gpu: str = "H100"                        # e.g. "H100", "H100:2", "A100"
    max_lora_rank: int = 128
    max_model_len: int = 8192                # vLLM context window; bump for long-context jobs
    max_num_seqs: int = 256                  # vLLM concurrent-seq budget; lower if booting OOMs in sampler warmup
    gpu_memory_utilization: float = 0.9      # lower this if LoRA buffers crowd out KV/sampler space

    # When True and lora_path is set, pre-merge the LoRA into the base model
    # (via tinker_cookbook.weights.build_hf_model) and serve the merged model
    # with no LoRA at runtime. Required for adapters whose target_modules vLLM
    # cannot hot-swap (e.g. Qwen3-MoE expert weights, unembed_tokens). Each
    # (base, lora) pair caches its merged copy on the local-models volume.
    merge_lora: bool = False

    # Tokenization knobs (match utils.generate_async)
    add_generation_prompt: bool = True
    prefill: bool = False


# --------------------------------------------------------------------------- #
# Caching — kept byte-compatible with utils._get_cache_key                    #
# --------------------------------------------------------------------------- #

def _get_cache_key(model_id, messages, max_tokens, temperature, num_samples) -> str:
    cache_data = {
        "model_id": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "num_samples": num_samples,
    }
    cache_str = json.dumps(cache_data, sort_keys=True)
    return hashlib.sha256(cache_str.encode()).hexdigest()


def _load_from_cache(cache_key) -> Optional[Dict]:
    cache_file = CACHE_DIR / f"{cache_key}.json"
    if not cache_file.exists():
        return None
    try:
        with open(cache_file, "r") as f:
            data = json.load(f)
    except (json.JSONDecodeError, ValueError):
        return None
    if isinstance(data, list):
        return {"input": None, "output": data}
    return data


def _save_to_cache(cache_key, input_text, outputs) -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    cache_file = CACHE_DIR / f"{cache_key}.json"
    with open(cache_file, "w") as f:
        json.dump({"input": input_text, "output": outputs}, f)


# --------------------------------------------------------------------------- #
# Local-path → Modal-volume sync                                              #
# --------------------------------------------------------------------------- #

def _content_fingerprint(directory: str) -> str:
    """Fast content fingerprint for a directory: hash of (relpath, size, mtime_ns)
    over all files. Catches in-place edits of weight/config files between runs."""
    h = hashlib.sha256()
    for root, _, files in os.walk(directory):
        for fname in sorted(files):
            full = os.path.join(root, fname)
            try:
                st = os.stat(full)
            except OSError:
                continue
            rel = os.path.relpath(full, directory)
            h.update(f"{rel}|{st.st_size}|{st.st_mtime_ns}".encode())
    return h.hexdigest()[:12]


async def _resolve_path(path: Optional[str], volume, mount_path: str) -> Optional[str]:
    """If ``path`` points at a local directory, mirror it into ``volume`` and
    return the in-container path. Otherwise (HF id or None), return as-is.

    The remote name embeds both an abspath hash and a content fingerprint
    (file sizes + mtimes), so editing the local files produces a fresh
    upload. Stale copies stay on the volume — clean them up manually when
    they accumulate.

    Uses Modal's async APIs (``.aio()``) to avoid blocking the asyncio loop
    inside ``generate_async``. Note that ``volume.reload()`` is container-only
    (the client cannot call it); the InferenceEngine's ``setup()`` and
    ``generate()`` reload from inside the container to see fresh uploads.
    """
    if not path:
        return path
    expanded = os.path.expanduser(path)
    if not os.path.isdir(expanded):
        return path  # treat as HF id

    abs_path = os.path.abspath(expanded)
    path_hash = hashlib.sha256(abs_path.encode()).hexdigest()[:8]
    fp = _content_fingerprint(abs_path)
    remote_name = f"{Path(abs_path).name}_{path_hash}_{fp}"
    container_path = f"{mount_path}/{remote_name}"

    already_uploaded = False
    try:
        async for _ in volume.iterdir.aio(f"/{remote_name}"):
            already_uploaded = True
            break
    except Exception:
        already_uploaded = False

    if already_uploaded:
        print(f"[oss_inference] using cached upload: {container_path}")
    else:
        print(f"[oss_inference] uploading {abs_path} -> {container_path}")
        async with volume.batch_upload.aio(force=True) as batch:
            batch.put_directory(abs_path, f"/{remote_name}")

    return container_path


# --------------------------------------------------------------------------- #
# Tokenization                                                                 #
# --------------------------------------------------------------------------- #

def _build_input_text(tokenizer, messages, add_generation_prompt: bool, prefill: bool) -> str:
    """Build the prompt text. Uses utils.build_generation_input when available
    (renderer-aware for llama/deepseek), else falls back to apply_chat_template.

    With ``prefill=True``, treat the last (assistant) message as a prefill and
    truncate the templated text to end at that content — matching utils.
    """
    text = None
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    try:
        from utils import build_generation_input  # type: ignore
        text = build_generation_input(tokenizer, messages, add_generation_prompt=add_generation_prompt)
    except Exception:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt
        )

    if prefill:
        prefill_text = messages[-1]["content"]
        idx = text.rfind(prefill_text)
        if idx == -1:
            raise ValueError("prefill=True but last message content not found in templated text")
        text = text[: idx + len(prefill_text)]
    return text


# --------------------------------------------------------------------------- #
# Public API                                                                  #
# --------------------------------------------------------------------------- #

async def generate_async(
    messages_list: List[List[Dict[str, str]]],
    config: GenerateConfig,
) -> List[Dict]:
    """Run vLLM inference on an OSS HF model (with optional LoRA) via Modal.

    Args:
        messages_list: List of chat-format message lists (each a list of
            ``{"role": ..., "content": ...}`` dicts).
        config: GenerateConfig — base model, optional LoRA, sampling params,
            and Modal resource spec. ``base_model`` and ``lora_path`` accept
            either an HF id or a local directory path.

    Returns:
        One dict per input prompt with keys:
          - ``"input"``: the templated prompt text
          - ``"output"``: list of ``num_samples`` generated strings
    """
    from transformers import AutoTokenizer

    base_model_local = os.path.expanduser(config.base_model)
    tokenizer = AutoTokenizer.from_pretrained(base_model_local, trust_remote_code=True)

    print("Beginning tokenization...")
    input_texts: List[str] = []
    input_ids_list: List[List[int]] = []
    for messages in messages_list:
        text = _build_input_text(
            tokenizer, messages, config.add_generation_prompt, config.prefill
        )
        input_texts.append(text)
        input_ids_list.append(tokenizer.encode(text, add_special_tokens=False))

    model_id = f"{config.base_model}::{config.lora_path or ''}"

    all_results: List[Optional[Dict]] = [None] * len(messages_list)
    cache_keys: List[str] = []
    uncached_indices: List[int] = []
    for i, msgs in enumerate(messages_list):
        ck = _get_cache_key(
            model_id, msgs, config.max_tokens, config.temperature, config.num_samples
        )
        cache_keys.append(ck)
        if config.cache:
            cached = _load_from_cache(ck)
            if cached is not None:
                all_results[i] = {"input": input_texts[i], "output": cached["output"]}
                continue
        uncached_indices.append(i)

    if not uncached_indices:
        print(f"Cache: {len(messages_list)}/{len(messages_list)} hits, all cached")
        return all_results
    print(
        f"Cache: {len(messages_list) - len(uncached_indices)}/{len(messages_list)} hits, "
        f"generating {len(uncached_indices)} new"
    )

    print("Resolving model/lora paths for Modal...")
    base_model_ref = await _resolve_path(config.base_model, local_models_vol, LOCAL_MODELS_PATH)
    lora_ref = await _resolve_path(config.lora_path, local_loras_vol, LOCAL_LORAS_PATH)

    print(f"Submitting to Modal (gpu={config.gpu}, tp={config.tensor_parallel_size})...")
    uncached_ids = [input_ids_list[i] for i in uncached_indices]

    use_merge = config.merge_lora and lora_ref is not None

    # Build engine handle + per-call kwargs depending on dispatch mode.
    if use_merge:
        EngineCls = MergedInferenceEngine.with_options(gpu=config.gpu)
        engine_kwargs = dict(
            base_model=base_model_ref,
            lora_path=lora_ref,
            tensor_parallel_size=config.tensor_parallel_size,
            max_model_len=config.max_model_len,
        )
        call_kwargs = dict(
            prompt_token_ids=uncached_ids,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            num_samples=config.num_samples,
            stop=config.stop,
        )
    else:
        EngineCls = InferenceEngine.with_options(gpu=config.gpu)
        # Stable per-path lora_id so vLLM caches distinct adapters separately.
        # Without this, hot-swapping between LoRAs (e.g. an alpha sweep) would
        # reuse the first cached entry and silently ignore later weights.
        if lora_ref:
            lora_id = int(hashlib.sha256(lora_ref.encode()).hexdigest()[:8], 16) % (10**8) + 1
        else:
            lora_id = 1
        engine_kwargs = dict(
            base_model=base_model_ref,
            tensor_parallel_size=config.tensor_parallel_size,
            max_lora_rank=config.max_lora_rank,
            enable_lora=lora_ref is not None,
            max_model_len=config.max_model_len,
            max_num_seqs=config.max_num_seqs,
            gpu_memory_utilization_pct=int(round(config.gpu_memory_utilization * 100)),
        )
        call_kwargs = dict(
            prompt_token_ids=uncached_ids,
            lora_path=lora_ref,
            lora_id=lora_id,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            num_samples=config.num_samples,
            stop=config.stop,
        )

    async def _do_call():
        engine = EngineCls(**engine_kwargs)
        return await engine.generate.remote.aio(**call_kwargs)

    # Reuse an existing app.run() context if the caller opened one (e.g. a script
    # that gathers many generate_async calls in parallel); otherwise open one
    # ourselves for the single-shot use case.
    if app.app_id is not None:
        outputs_per_prompt = await _do_call()
    else:
        with app.run():
            outputs_per_prompt = await _do_call()

    for j, idx in enumerate(uncached_indices):
        outs = outputs_per_prompt[j]
        if config.cache:
            _save_to_cache(cache_keys[idx], input_texts[idx], outs)
        all_results[idx] = {"input": input_texts[idx], "output": outs}

    return all_results


def generate(
    messages_list: List[List[Dict[str, str]]],
    config: GenerateConfig,
) -> List[Dict]:
    """Synchronous wrapper around :func:`generate_async`."""
    return asyncio.run(generate_async(messages_list, config))


# --------------------------------------------------------------------------- #
# Top-K prompt logprobs (for logit distillation)                              #
# --------------------------------------------------------------------------- #

def _get_logprobs_cache_key(model_id: str, prompt_token_ids: List[int], topk: int) -> str:
    cache_data = {
        "model_id": model_id,
        "prompt_token_ids": prompt_token_ids,
        "topk": topk,
    }
    return hashlib.sha256(json.dumps(cache_data, sort_keys=True).encode()).hexdigest()


def _load_logprobs_from_cache(cache_key: str) -> Optional[List]:
    cache_file = LOGPROBS_CACHE_DIR / f"{cache_key}.json"
    if not cache_file.exists():
        return None
    try:
        with open(cache_file, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, ValueError):
        return None


def _save_logprobs_to_cache(cache_key: str, per_pos: List) -> None:
    LOGPROBS_CACHE_DIR.mkdir(exist_ok=True)
    cache_file = LOGPROBS_CACHE_DIR / f"{cache_key}.json"
    with open(cache_file, "w") as f:
        json.dump(per_pos, f)


async def compute_topk_logprobs_async(
    prompt_token_ids: List[List[int]],
    config: GenerateConfig,
    topk: int = 20,
) -> List[List[Optional[List[List]]]]:
    """Compute teacher top-K prompt logprobs via vLLM on Modal.

    Mirrors :func:`generate_async` for model/Modal config and path resolution,
    but routes through :meth:`InferenceEngine.compute_topk_logprobs` instead
    of generation. Per-prompt caching keyed on (model_id, prompt_token_ids,
    topk) means repeat calls (e.g. resuming after a crash, or re-running with
    different downstream training knobs) skip already-computed prompts.

    Args:
        prompt_token_ids: List[List[int]] — pre-tokenized prompts. Use the
            *teacher's* tokenizer; positions in the returned topks correspond
            directly to positions in these sequences.
        config: GenerateConfig — base_model, lora_path, merge_lora, and the
            Modal/vLLM resource knobs. Generation-only fields (temperature,
            max_tokens, num_samples, stop, top_p, add_generation_prompt,
            prefill) are ignored.
        topk: Number of top candidates per position.

    Returns:
        List of length ``len(prompt_token_ids)``. Each entry is a list of
        length equal to that prompt's token count, where each position is
        either ``None`` (position 0, no prior context) or a list of
        ``[token_id, logprob]`` pairs sorted by rank (top-1 first).
        Logprobs are raw — apply any temperature/renorm at the consumer.
    """
    model_id = f"{config.base_model}::{config.lora_path or ''}"

    all_results: List[Optional[List]] = [None] * len(prompt_token_ids)
    cache_keys: List[str] = []
    uncached_indices: List[int] = []
    for i, ids in enumerate(prompt_token_ids):
        ck = _get_logprobs_cache_key(model_id, ids, topk)
        cache_keys.append(ck)
        if config.cache:
            cached = _load_logprobs_from_cache(ck)
            if cached is not None:
                all_results[i] = cached
                continue
        uncached_indices.append(i)

    if not uncached_indices:
        print(f"Logprobs cache: {len(prompt_token_ids)}/{len(prompt_token_ids)} hits, all cached")
        return all_results
    print(
        f"Logprobs cache: {len(prompt_token_ids) - len(uncached_indices)}/{len(prompt_token_ids)} hits, "
        f"computing {len(uncached_indices)} new (topk={topk})"
    )

    print("Resolving model/lora paths for Modal...")
    base_model_ref = await _resolve_path(config.base_model, local_models_vol, LOCAL_MODELS_PATH)
    lora_ref = await _resolve_path(config.lora_path, local_loras_vol, LOCAL_LORAS_PATH)

    print(f"Submitting to Modal (gpu={config.gpu})...")
    uncached_ids = [prompt_token_ids[i] for i in uncached_indices]

    # Route through HFLogprobsEngine (transformers + PEFT), not vLLM:
    # vLLM 0.11.x crashes when prompt_logprobs is combined with an active LoRA
    # adapter (vllm-project/vllm#16668; fix PR #16694 never merged). The HF
    # path runs a plain forward + log_softmax + topk and works with PEFT
    # adapters natively, no merge required.
    EngineCls = HFLogprobsEngine.with_options(gpu=config.gpu)
    engine_kwargs = dict(
        base_model=base_model_ref,
        lora_path=lora_ref or "",
    )
    call_kwargs = dict(
        prompt_token_ids=uncached_ids,
        topk=topk,
    )

    async def _do_call():
        engine = EngineCls(**engine_kwargs)
        return await engine.compute_topk_logprobs.remote.aio(**call_kwargs)

    if app.app_id is not None:
        topks_per_prompt = await _do_call()
    else:
        with app.run():
            topks_per_prompt = await _do_call()

    for j, idx in enumerate(uncached_indices):
        per_pos = topks_per_prompt[j]
        if config.cache:
            _save_logprobs_to_cache(cache_keys[idx], per_pos)
        all_results[idx] = per_pos

    return all_results


def compute_topk_logprobs(
    prompt_token_ids: List[List[int]],
    config: GenerateConfig,
    topk: int = 20,
) -> List[List[Optional[List[List]]]]:
    """Synchronous wrapper around :func:`compute_topk_logprobs_async`."""
    return asyncio.run(compute_topk_logprobs_async(prompt_token_ids, config, topk))


def save_teacher_topks(topks: List, path: str) -> None:
    """Dump assembled teacher_topks to a single JSON artifact for reuse.

    The downstream consumer (``logit_sft_train``) treats inner pairs as
    indexable (``e[0]``, ``e[1]``), so the list-of-lists form survives the
    JSON round-trip without coercion.
    """
    with open(path, "w") as f:
        json.dump(topks, f)


def load_teacher_topks(path: str) -> List:
    """Load a teacher_topks artifact previously written by ``save_teacher_topks``."""
    with open(path) as f:
        return json.load(f)
