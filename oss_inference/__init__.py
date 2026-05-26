"""OSS-model inference on Modal via vLLM, with HF-or-local base + LoRA support.

Quick start:

    from oss_inference import GenerateConfig, generate_async

    config = GenerateConfig(
        base_model="Qwen/Qwen3-8B",        # or a local directory path
        lora_path=None,                    # or HF id, or a local directory path
        temperature=0.7,
        max_tokens=512,
        num_samples=1,
        gpu="H100",
        tensor_parallel_size=1,
    )
    messages_list = [[{"role": "user", "content": "Hi!"}]]
    results = await generate_async(messages_list, config)
    # results[i] == {"input": "<templated prompt>", "output": ["<gen 1>", ...]}
"""

from .api import (
    GenerateConfig,
    compute_topk_logprobs,
    compute_topk_logprobs_async,
    generate,
    generate_async,
    load_teacher_topks,
    save_teacher_topks,
)
from .modal_app import (
    InferenceEngine,
    LOCAL_LORAS_PATH,
    LOCAL_MODELS_PATH,
    MODEL_CACHE_PATH,
    MergedInferenceEngine,
    app,
    local_loras_vol,
    local_models_vol,
    model_cache,
)

__all__ = [
    "GenerateConfig",
    "generate",
    "generate_async",
    "compute_topk_logprobs",
    "compute_topk_logprobs_async",
    "save_teacher_topks",
    "load_teacher_topks",
    "InferenceEngine",
    "MergedInferenceEngine",
    "app",
    "model_cache",
    "local_loras_vol",
    "local_models_vol",
    "MODEL_CACHE_PATH",
    "LOCAL_MODELS_PATH",
    "LOCAL_LORAS_PATH",
]
