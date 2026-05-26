"""Modal app + InferenceEngine for vLLM-based OSS model inference.

A single persistent Modal class holds a vLLM engine in memory. The base model
is loaded once on container start (@modal.enter), and individual generation
calls (@modal.method) reuse the engine. LoRA adapters are hot-swapped per call
via vLLM's LoRARequest API. Containers stay warm for 10 minutes after the last
call (scaledown_window=600), so successive notebook calls feel instant.

Three persistent volumes are used:
  - model_cache (/cache):           HF download cache, shared across runs.
  - local_models_vol (/local-models): mirror of locally-supplied base-model dirs.
  - local_loras_vol (/local-loras):   mirror of locally-supplied LoRA dirs.

Different (base_model, tensor_parallel_size, enable_lora) tuples spawn
distinct container pools because they're declared as modal.parameter()'s.
The GPU spec is overridden per call site via InferenceEngine.with_options(gpu=...).
"""

import modal

app = modal.App("oss-inference")

MODEL_CACHE_PATH = "/cache"
LOCAL_MODELS_PATH = "/local-models"
LOCAL_LORAS_PATH = "/local-loras"

model_cache = modal.Volume.from_name("oss-inference-hf-cache", create_if_missing=True)
local_models_vol = modal.Volume.from_name("oss-inference-local-models", create_if_missing=True)
local_loras_vol = modal.Volume.from_name("oss-inference-local-loras", create_if_missing=True)

inference_image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(
        "vllm==0.11.2",
        "transformers>=4.45,<5",
        "hf-transfer==0.1.9",
        "huggingface_hub<1.0",
        "sentencepiece==0.2.1",
        "protobuf==6.33.6",
        # Needed by MergedInferenceEngine — translates Tinker's MoE adapter
        # naming (experts.w1/w2/w3, unembed_tokens) to HF format and merges.
        "tinker-cookbook==0.3.0",
        # Needed by HFLogprobsEngine: PEFT for native LoRA loading + accelerate
        # for device_map="auto" pipeline-parallel sharding across H100:N.
        "peft>=0.10",
        "accelerate>=0.30",
    )
    .env({
        "HF_HOME": f"{MODEL_CACHE_PATH}/hf",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
    })
)

# To use gated HF models, create a Modal secret containing HUGGING_FACE_HUB_TOKEN
# and add its name to _SECRET_NAMES below.
_SECRET_NAMES: list[str] = ['huggingface-secret']
_SECRETS = [modal.Secret.from_name(name) for name in _SECRET_NAMES]


@app.cls(
    image=inference_image,
    gpu="H100",  # default — override via InferenceEngine.with_options(gpu="H100:2") etc.
    volumes={
        MODEL_CACHE_PATH: model_cache,
        LOCAL_MODELS_PATH: local_models_vol,
        LOCAL_LORAS_PATH: local_loras_vol,
    },
    timeout=10800,
    scaledown_window=600,
    secrets=_SECRETS,
)
class InferenceEngine:
    base_model: str = modal.parameter()
    tensor_parallel_size: int = modal.parameter(default=1)
    max_lora_rank: int = modal.parameter(default=128)
    enable_lora: bool = modal.parameter(default=True)
    # Models like Qwen3-30B advertise max_position_embeddings up to 262144, which
    # blows the KV-cache budget on a single H100. Cap it to a chat-sized window
    # by default; bump for long-context jobs.
    max_model_len: int = modal.parameter(default=8192)
    # vLLM 0.11.x V1 engine's sampler warmup with the default max_num_seqs=1024
    # allocates a (1024, vocab) logits buffer plus sort scratch — ~1.2 GiB on
    # Qwen3's 152k vocab. With a ~30B base + LoRA buffers eating most of the
    # H100, that warmup OOMs at boot. Drop max_num_seqs to keep boot fitting.
    # Default 256 still batches well for typical eval sizes.
    max_num_seqs: int = modal.parameter(default=256)
    # Default 0.9 leaves ~8 GiB free on H100 — too tight when LoRA buffers also
    # need space. Drop slightly to leave room for sampler warmup + KV growth.
    # Encoded as integer percentage (Modal class params don't accept float).
    gpu_memory_utilization_pct: int = modal.parameter(default=90)
    # Prefix caching reuses KV state across prompts that share a prefix — a
    # big win for generation when prompts share a system message. But it is
    # incompatible with ``prompt_logprobs``: vLLM only recomputes logits for
    # the uncached suffix, while the sampler still tries to write logprobs at
    # every prompt position, producing the [full_len, K] vs [suffix_len, K]
    # tensor-expand crash (vllm-project/vllm#3251, #8268). Callers that need
    # prompt_logprobs (e.g. compute_topk_logprobs) opt out via this flag;
    # different values create distinct container pools so generation keeps
    # the speedup.
    enable_prefix_caching: bool = modal.parameter(default=True)
    # Extra vocab slots reserved for LoRA adapters. The default 256 is what
    # caused the [*, 256] tensor-expand crash in prompt_logprobs runs:
    # vLLM mis-aligns the LoRA-extended logits with the base logits during
    # the prompt_logprobs path (vllm-project/vllm#17396, granite uncertainty
    # LoRA thread). For LoRAs that don't actually extend vocab (the common
    # case — Tinker LoRAs included), setting this to 0 avoids the bug at no
    # cost. Callers needing prompt_logprobs override to 0.
    lora_extra_vocab_size: int = modal.parameter(default=256)

    @modal.enter()
    def setup(self):
        from vllm import LLM

        # Pick up any local-uploaded artifacts written since the container last booted.
        local_models_vol.reload()
        local_loras_vol.reload()
        model_cache.reload()

        llm_kwargs = dict(
            model=self.base_model,
            tensor_parallel_size=self.tensor_parallel_size,
            dtype="bfloat16",
            trust_remote_code=True,
            max_model_len=self.max_model_len,
            max_num_seqs=self.max_num_seqs,
            gpu_memory_utilization=self.gpu_memory_utilization_pct / 100.0,
            enable_prefix_caching=self.enable_prefix_caching,
        )
        if self.enable_lora:
            llm_kwargs.update(
                enable_lora=True,
                max_lora_rank=self.max_lora_rank,
                max_loras=1,
                lora_extra_vocab_size=self.lora_extra_vocab_size,
            )
        self.llm = LLM(**llm_kwargs)

    @modal.method()
    def generate(
        self,
        prompt_token_ids,
        lora_path=None,
        lora_id=1,
        max_tokens=512,
        temperature=0.0,
        top_p=1.0,
        num_samples=1,
        stop=None,
    ):
        """Run vLLM generation over a batch of pre-tokenized prompts.

        Args:
            prompt_token_ids: List[List[int]] — one token-id sequence per prompt.
                Pre-tokenized on the client (with the base model's tokenizer) to
                avoid the double-BOS pitfall of re-encoding chat-template text.
            lora_path: HF id, container path, or None. If set, the volume is
                reloaded so that adapters written since boot are visible.
            lora_id: int identifier vLLM uses to cache the adapter.
            num_samples: vLLM SamplingParams.n — number of completions per prompt.

        Returns:
            List[List[str]] — outer length = len(prompt_token_ids),
            inner length = num_samples.
        """
        from vllm import SamplingParams, TokensPrompt
        from vllm.lora.request import LoRARequest

        if lora_path:
            local_loras_vol.reload()

        sp = SamplingParams(
            n=num_samples,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop or None,
            skip_special_tokens=False,
        )
        lora_req = LoRARequest(f"lora_{lora_id}", lora_id, lora_path) if lora_path else None
        token_prompts = [TokensPrompt(prompt_token_ids=ids) for ids in prompt_token_ids]
        outputs = self.llm.generate(token_prompts, sp, lora_request=lora_req)
        return [[completion.text for completion in o.outputs] for o in outputs]

    @modal.method()
    def compute_topk_logprobs(
        self,
        prompt_token_ids,
        topk=20,
        lora_path=None,
        lora_id=1,
    ):
        """Return the teacher's top-K logprobs at every prompt position.

        Uses vLLM's ``prompt_logprobs`` SamplingParams: for each prompt,
        the engine reports the top-K (token_id, logprob) entries at every
        prompt position. We discard the (forced 1-token) generation; only the
        ``prompt_logprobs`` field is consumed.

        Requires the container to have been booted with
        ``enable_prefix_caching=False``; the api-level wrapper sets this on
        the InferenceEngine parameters. With prefix caching on, vLLM returns
        only the uncached-suffix logits and the sampler crashes with a
        tensor-expand shape mismatch (vllm-project/vllm#3251, #8268).

        Args:
            prompt_token_ids: List[List[int]] — pre-tokenized prompts.
            topk: Number of top candidates per position.
            lora_path, lora_id: Same semantics as ``generate``.

        Returns:
            List[List[Optional[List[List]]]] — examples × positions × top-K
            (id, logprob) pairs. Position 0 is None (no prior context).
            Pairs are emitted as 2-element lists (not tuples) so the value
            survives JSON round-trips byte-for-byte.
        """
        from vllm import SamplingParams, TokensPrompt
        from vllm.lora.request import LoRARequest

        if lora_path:
            local_loras_vol.reload()

        # max_tokens=1 because vLLM requires >=1 generated token; we ignore it.
        sp = SamplingParams(
            n=1,
            max_tokens=1,
            temperature=0.0,
            prompt_logprobs=topk,
        )
        lora_req = LoRARequest(f"lora_{lora_id}", lora_id, lora_path) if lora_path else None
        token_prompts = [TokensPrompt(prompt_token_ids=ids) for ids in prompt_token_ids]
        outputs = self.llm.generate(token_prompts, sp, lora_request=lora_req)

        results = []
        for o in outputs:
            per_pos = []
            for entry in (o.prompt_logprobs or []):
                if entry is None:
                    per_pos.append(None)
                else:
                    # entry: Dict[int, Logprob]. Sort by rank so [0] is the top-1.
                    sorted_items = sorted(entry.items(), key=lambda kv: kv[1].rank)
                    per_pos.append(
                        [[int(tid), float(lp.logprob)] for tid, lp in sorted_items]
                    )
            results.append(per_pos)
        return results


# Where merged-model artifacts live inside the local-models volume. One subdir
# per (base, lora) pair, keyed by sha256 of the pair so re-runs reuse the merge.
_MERGED_SUBDIR = "_merged"


@app.cls(
    image=inference_image,
    gpu="H100",  # default — override via .with_options(gpu=...)
    volumes={
        MODEL_CACHE_PATH: model_cache,
        LOCAL_MODELS_PATH: local_models_vol,
        LOCAL_LORAS_PATH: local_loras_vol,
    },
    timeout=10800,
    scaledown_window=600,
    secrets=_SECRETS,
)
class MergedInferenceEngine:
    """vLLM engine that pre-merges a Tinker-style LoRA into the base model.

    Use this when the LoRA targets modules vLLM cannot hot-swap — e.g.
    Qwen3-MoE expert weights (``experts.w1/w2/w3``) and the unembed head
    (``unembed_tokens``). The merge is done once per (base_model, lora_path)
    pair via ``tinker_cookbook.weights.build_hf_model`` (which translates
    Tinker's naming to HF format), cached on ``local_models_vol``, and then
    served by vLLM as a plain base model with no LoRA at runtime.

    Each (base_model, lora_path) tuple spawns its own container pool, so
    parallel calls across different LoRAs auto-scale across containers.
    """

    base_model: str = modal.parameter()
    lora_path: str = modal.parameter()  # container path under /local-loras/...
    tensor_parallel_size: int = modal.parameter(default=1)
    max_model_len: int = modal.parameter(default=8192)

    @modal.enter()
    def setup(self):
        import hashlib
        import os
        import shutil

        from tinker_cookbook import weights as _tw
        from vllm import LLM

        local_models_vol.reload()
        local_loras_vol.reload()
        model_cache.reload()

        key = hashlib.sha256(
            f"{self.base_model}::{self.lora_path}".encode()
        ).hexdigest()[:16]
        merged_dir = f"{LOCAL_MODELS_PATH}/{_MERGED_SUBDIR}/{key}"
        ready_marker = f"{merged_dir}/.merge_complete"

        if os.path.exists(ready_marker):
            print(f"[merge] cache hit: {merged_dir}")
        else:
            print(f"[merge] {self.base_model} + {self.lora_path} -> {merged_dir}")
            # build_hf_model refuses to write to an existing directory, so wipe
            # any stale partial merge from a failed prior run and let it create
            # the dir itself.
            if os.path.exists(merged_dir):
                shutil.rmtree(merged_dir)
            os.makedirs(os.path.dirname(merged_dir), exist_ok=True)
            _tw.build_hf_model(
                base_model=self.base_model,
                adapter_path=self.lora_path,
                output_path=merged_dir,
                dtype="bfloat16",
            )
            with open(ready_marker, "w") as f:
                f.write("ok")
            local_models_vol.commit()
            print(f"[merge] done -> {merged_dir}")

        self.llm = LLM(
            model=merged_dir,
            tensor_parallel_size=self.tensor_parallel_size,
            dtype="bfloat16",
            trust_remote_code=True,
            max_model_len=self.max_model_len,
        )

    @modal.method()
    def generate(
        self,
        prompt_token_ids,
        max_tokens=512,
        temperature=0.0,
        top_p=1.0,
        num_samples=1,
        stop=None,
    ):
        from vllm import SamplingParams, TokensPrompt

        sp = SamplingParams(
            n=num_samples,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop or None,
            skip_special_tokens=False,
        )
        token_prompts = [TokensPrompt(prompt_token_ids=ids) for ids in prompt_token_ids]
        outputs = self.llm.generate(token_prompts, sp)
        return [[completion.text for completion in o.outputs] for o in outputs]


@app.cls(
    image=inference_image,
    gpu="H100",  # default — override via .with_options(gpu=...) per call site
    volumes={
        MODEL_CACHE_PATH: model_cache,
        LOCAL_MODELS_PATH: local_models_vol,
        LOCAL_LORAS_PATH: local_loras_vol,
    },
    timeout=10800,
    scaledown_window=600,
    secrets=_SECRETS,
)
class HFLogprobsEngine:
    """HuggingFace transformers forward-pass engine for prompt top-K logprobs.

    Exists because vLLM 0.11.x crashes when ``prompt_logprobs`` is combined
    with an active LoRA adapter — the sampler's LoRA mapping (sized for
    generation slots) is reused for per-prompt-token logits, producing the
    well-known ``[N_prompt, 256] vs [N_gen, 256]`` tensor-expand mismatch
    (vllm-project/vllm#16668; fix PR #16694 was never merged). Merging the
    LoRA would also work but costs ~140 GB of merged weights per adapter.

    This class loads (base, LoRA) directly via transformers + PEFT (no merge),
    shards across the available GPUs with ``device_map="auto"`` (pipeline-
    parallel — fine for prefill-only workloads), and computes per-position
    top-K logprobs via a single forward + log_softmax + topk.

    For each prompt of length T, returns ``[None, top_K_at_1, ..., top_K_at_{T-1}]``
    — same shape as the vLLM ``prompt_logprobs`` output, so the rest of the
    pipeline doesn't care which engine produced it.
    """

    base_model: str = modal.parameter()
    # Empty string means "no LoRA"; using a sentinel because modal.parameter
    # doesn't accept ``None`` defaults.
    lora_path: str = modal.parameter(default="")

    @modal.enter()
    def setup(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        local_models_vol.reload()
        local_loras_vol.reload()
        model_cache.reload()

        print(f"[hf] loading tokenizer for {self.base_model}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model, trust_remote_code=True
        )

        print(f"[hf] loading base model {self.base_model} (bf16, device_map=auto)")
        model = AutoModelForCausalLM.from_pretrained(
            self.base_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )

        if self.lora_path:
            from peft import PeftModel

            print(f"[hf] attaching LoRA {self.lora_path}")
            model = PeftModel.from_pretrained(model, self.lora_path)

            # Verify the adapter actually loaded weights. PEFT's default init
            # is lora_A=random, lora_B=0 — so a silent no-op (e.g. wrong
            # base_model_name_or_path in adapter_config.json, gated repo with
            # missing auth, or a load error swallowed somewhere) would leave
            # lora_B at zero and the adapter would contribute nothing.
            # Assert that we have at least one lora_B with non-zero norm.
            import torch

            lora_b_params = [
                (n, p) for n, p in model.named_parameters() if "lora_B" in n
            ]
            if not lora_b_params:
                raise RuntimeError(
                    f"PEFT loaded but found no lora_B parameters in the model. "
                    f"Check that {self.lora_path} is a real PEFT/LoRA adapter."
                )
            nonzero_b = sum(
                1 for _, p in lora_b_params if torch.norm(p.float()) > 0
            )
            total_b_norm = sum(float(torch.norm(p.float())) for _, p in lora_b_params)
            print(
                f"[hf] LoRA check: {len(lora_b_params)} lora_B params, "
                f"{nonzero_b} with non-zero norm, sum norm = {total_b_norm:.4f}"
            )
            if nonzero_b == 0:
                raise RuntimeError(
                    "All lora_B parameters are zero — the adapter weights "
                    "did NOT actually load. The model is effectively the "
                    "base model. Check adapter_config.json's "
                    "base_model_name_or_path, HF auth, and PEFT warnings."
                )

            # Also verify the active adapter is set.
            active = getattr(model, "active_adapter", None) or getattr(
                model, "active_adapters", None
            )
            print(f"[hf] active adapter(s) = {active}")

        model.eval()
        self.model = model
        # The first GPU in the device map is where input_ids should land; HF
        # routes activations through the pipeline from there.
        self.input_device = next(model.parameters()).device
        print(f"[hf] ready. input device = {self.input_device}")

    @modal.method()
    def compute_topk_logprobs(self, prompt_token_ids, topk=20, batch_size=2):
        """Per-prompt-position top-K logprobs via a transformers forward pass.

        Args:
            prompt_token_ids: List[List[int]] — pre-tokenized prompts.
            topk: top-K candidates per position.
            batch_size: number of prompts forwarded per .forward() call.
                Default 2 is conservative for 70B + long sequences on
                H100:4. Bump to 4-8 for shorter sequences.

        Returns:
            List[List[Optional[List[List]]]] — examples × positions × top-K
            ``[token_id, logprob]`` pairs. Position 0 is ``None`` (no prior
            context). Identical shape to the vLLM compute_topk_logprobs path.
        """
        import torch

        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id

        results = []
        n_batches = (len(prompt_token_ids) + batch_size - 1) // batch_size
        for bi in range(n_batches):
            batch = prompt_token_ids[bi * batch_size : (bi + 1) * batch_size]
            max_len = max(len(ids) for ids in batch)

            input_ids = torch.full(
                (len(batch), max_len), pad_id, dtype=torch.long
            )
            attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
            for j, ids in enumerate(batch):
                input_ids[j, : len(ids)] = torch.tensor(ids, dtype=torch.long)
                attention_mask[j, : len(ids)] = 1

            input_ids = input_ids.to(self.input_device)
            attention_mask = attention_mask.to(self.input_device)

            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids, attention_mask=attention_mask
                )
                # log_softmax in fp32 for numerical stability; logits are bf16.
                # Compute one row at a time so we don't hold an fp32 copy of
                # the full (B, T, V) tensor simultaneously.
                topk_vals_b = []
                topk_ids_b = []
                for j in range(outputs.logits.shape[0]):
                    lp = torch.log_softmax(outputs.logits[j].float(), dim=-1)
                    vals, ids = lp.topk(k=topk, dim=-1)
                    topk_vals_b.append(vals.cpu())
                    topk_ids_b.append(ids.cpu())

            for j, ids in enumerate(batch):
                T = len(ids)
                vals_j = topk_vals_b[j]  # (max_len, topk)
                ids_j = topk_ids_b[j]
                # Position 0 of the prompt has no predictor.
                # Logits at index (t-1) predict token at position t.
                per_pos = [None]
                for t in range(1, T):
                    row_vals = vals_j[t - 1].tolist()
                    row_ids = ids_j[t - 1].tolist()
                    per_pos.append(
                        [[int(i), float(v)] for i, v in zip(row_ids, row_vals)]
                    )
                results.append(per_pos)

            if (bi + 1) % 10 == 0 or bi + 1 == n_batches:
                print(f"[hf] {bi + 1}/{n_batches} batches done")

        return results


@app.function(
    image=inference_image,
    volumes={
        MODEL_CACHE_PATH: model_cache,
        LOCAL_LORAS_PATH: local_loras_vol,
    },
    timeout=3600,
    secrets=_SECRETS,
    cpu=4,
    memory=16384,
)
def prepare_peft_adapter(
    tinker_path: str,
    output_path: str,
    base_model: str,
    alpha_multiplier: float = 1.0,
    drop_modules: tuple[str, ...] = (),
) -> str:
    """Convert a Tinker LoRA adapter (on the local-loras volume) to PEFT format
    in-place on the volume, optionally scaling ``lora_alpha`` by
    ``alpha_multiplier``.

    Uses ``tinker_cookbook.weights.build_lora_adapter`` to handle the Tinker→HF
    key remapping: fused MoE expert tensors (``experts.w1/w2/w3``) get
    un-stacked to per-expert ``experts.{i}.gate/up/down_proj`` form, and
    ``model.unembed_tokens`` is renamed to ``lm_head``. The output is a
    standard PEFT adapter that vLLM ≥ 0.11.2 can hot-swap on Qwen3-MoE.

    Args:
        tinker_path: Absolute container path to the Tinker adapter directory
            (under ``LOCAL_LORAS_PATH``).
        output_path: Absolute container path where the PEFT adapter will be
            written. Idempotent: a non-empty existing path is treated as a
            cache hit and returned unchanged.
        base_model: HF model id (e.g. ``"Qwen/Qwen3-30B-A3B-Instruct-2507"``).
        alpha_multiplier: Scales the source adapter's ``lora_alpha`` before
            conversion (e.g. 0.5 halves it).
        drop_modules: Leaf-module names to strip from the PEFT adapter after
            conversion. Use this to work around vLLM model classes that mark
            a module as unsupported for LoRA hot-swap. For Qwen3-MoE in vLLM
            ≤ 0.11.2, ``("lm_head",)`` is needed: the Tinker LoRA targets
            ``unembed_tokens`` (renamed to ``lm_head`` by the converter), but
            vLLM's Qwen3MoeForCausalLM does not list ``lm_head`` in its
            supported LoRA modules and rejects the adapter at load time.
    """
    import json
    import os
    import shutil
    import tempfile

    from tinker_cookbook import weights as _tw

    local_loras_vol.reload()
    model_cache.reload()

    if os.path.isdir(output_path) and os.path.exists(
        os.path.join(output_path, "adapter_model.safetensors")
    ):
        print(f"[prepare_peft] cache hit: {output_path}")
        return output_path

    if alpha_multiplier != 1.0:
        staged = tempfile.mkdtemp(prefix="tinker_scaled_")
        for fname in os.listdir(tinker_path):
            src = os.path.join(tinker_path, fname)
            dst = os.path.join(staged, fname)
            if fname == "adapter_config.json":
                cfg = json.loads(open(src).read())
                cfg["lora_alpha"] = cfg["lora_alpha"] * alpha_multiplier
                with open(dst, "w") as f:
                    json.dump(cfg, f, indent=2)
            else:
                os.symlink(src, dst)
        src_path = staged
    else:
        src_path = tinker_path

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    if os.path.exists(output_path):
        shutil.rmtree(output_path)

    print(f"[prepare_peft] {src_path} -> {output_path} (alpha_mult={alpha_multiplier})")
    _tw.build_lora_adapter(
        base_model=base_model,
        adapter_path=src_path,
        output_path=output_path,
    )

    if drop_modules:
        import json

        from safetensors import safe_open
        from safetensors.torch import save_file

        st_path = os.path.join(output_path, "adapter_model.safetensors")
        cfg_path = os.path.join(output_path, "adapter_config.json")

        kept: dict = {}
        dropped = 0
        with safe_open(st_path, framework="pt") as f:
            for k in f.keys():
                # Strip the trailing ".lora_{A,B}.weight" and take the last segment.
                if k.endswith(".lora_A.weight"):
                    base = k[: -len(".lora_A.weight")]
                elif k.endswith(".lora_B.weight"):
                    base = k[: -len(".lora_B.weight")]
                else:
                    base = k
                leaf = base.rsplit(".", 1)[-1]
                if leaf in drop_modules:
                    dropped += 1
                    continue
                kept[k] = f.get_tensor(k)
        save_file(kept, st_path)

        with open(cfg_path) as f:
            cfg = json.load(f)
        cfg["target_modules"] = [m for m in cfg["target_modules"] if m not in drop_modules]
        with open(cfg_path, "w") as f:
            json.dump(cfg, f, indent=2)
        print(f"[prepare_peft] dropped {dropped} tensors for modules {drop_modules}")

    local_loras_vol.commit()
    print(f"[prepare_peft] done -> {output_path}")
    return output_path


@app.function(
    image=inference_image,
    volumes={LOCAL_LORAS_PATH: local_loras_vol},
    timeout=900,
    cpu=2,
    memory=4096,
)
def make_alpha_view(
    peft_src_path: str,
    output_path: str,
    alpha_multiplier: float,
) -> str:
    """Cheap per-alpha "view" of an already-converted PEFT adapter.

    Hardlinks the heavy ``adapter_model.safetensors`` from ``peft_src_path``
    and writes a fresh ``adapter_config.json`` whose ``lora_alpha`` is scaled
    by ``alpha_multiplier``. Falls back to a full copy if hardlink fails (e.g.
    cross-device or volume FS restriction).

    Lets an alpha sweep convert Tinker→PEFT once and then materialize N
    per-alpha adapters in seconds each, instead of N full conversions.
    """
    import json
    import os
    import shutil

    local_loras_vol.reload()

    cfg_path_out = os.path.join(output_path, "adapter_config.json")
    if os.path.isdir(output_path) and os.path.exists(cfg_path_out):
        print(f"[alpha_view] cache hit: {output_path}")
        return output_path

    os.makedirs(output_path, exist_ok=True)

    src_st = os.path.join(peft_src_path, "adapter_model.safetensors")
    dst_st = os.path.join(output_path, "adapter_model.safetensors")
    if not os.path.exists(dst_st):
        try:
            os.link(src_st, dst_st)
        except OSError:
            shutil.copyfile(src_st, dst_st)

    with open(os.path.join(peft_src_path, "adapter_config.json")) as f:
        cfg = json.load(f)
    cfg["lora_alpha"] = cfg["lora_alpha"] * alpha_multiplier
    with open(cfg_path_out, "w") as f:
        json.dump(cfg, f, indent=2)

    local_loras_vol.commit()
    print(f"[alpha_view] {output_path} (alpha_mult={alpha_multiplier})")
    return output_path
