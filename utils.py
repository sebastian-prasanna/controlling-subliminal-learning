import asyncio
import hashlib
import json
import os
import re
from pathlib import Path
from typing import List, Dict, Optional, Callable, Tuple
from dataclasses import dataclass

import nest_asyncio
import tinker
from openai import AsyncOpenAI
from anthropic import AsyncAnthropic
from tinker_cookbook import renderers
from tinker_cookbook.supervised.common import datum_from_model_input_weights, compute_mean_nll
from tqdm import tqdm
from tqdm.asyncio import tqdm_asyncio
import torch
import random

import matplotlib.pyplot as plt

nest_asyncio.apply()

###################################################
# Everything is Written for Qwen3 Instruct Models #
# It may transfer to other models.                #
###################################################

##############
# Matplotlib #
##############

def set_matplotlib_style():
    """
    Apply ggplot style and force all text/font colors to black.
    """
    plt.style.use("ggplot")

    plt.rcParams.update({
        # Text colors
        "text.color": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "axes.titlecolor": "black",

        # Legend
        "legend.labelcolor": "black",

        # plt.title(...)
        "axes.titlesize": 12,

        # plt.suptitle(...)
        "figure.titlesize": 14,
    })

def compute_bootstrap_diffs(correct_a, correct_b, n_bootstraps = 10000):
    n = len(correct_a)
    bootstrap_indices = np.random.randint(0, n, size = (n_bootstraps, n))
    bootstrap_a = correct_a[bootstrap_indices]
    bootstrap_b = correct_b[bootstrap_indices]
    bootstrap_p_a = bootstrap_a.mean(axis = -1)
    bootstrap_p_b = bootstrap_b.mean(axis = -1)
    return bootstrap_p_b - bootstrap_p_a

###########
# Parsing #
###########

def extract_xml_tag(text: str, tag: str) -> Optional[str]:
    """
    Extract content from an XML tag in the text.

    Args:
        text: The text to search in
        tag: The XML tag name (without angle brackets)

    Returns:
        The content between the opening and closing tags, or None if not found
    """
    opening_tag = f"<{tag}>"
    closing_tag = f"</{tag}>"
    if (opening_tag in text) and (closing_tag in text):
        # get the last opening tag and the first closing tag after it
        return text.split(opening_tag)[-1].split(closing_tag)[0]
    else:
        return None

#############
# Renderers #
#############

# Map from a substring of tokenizer.name_or_path to the tinker-cookbook renderer name.
# Add new model families here.
# in order of specificity
# make sure theyre in lower case
RENDERER_MAP = {
    'qwen/qwen3-30b-a3b-instruct-2507': 'qwen3_instruct',
    'qwen/qwen3-30b-a3b': 'qwen3_disable_thinking',
    'qwen/qwen3-8b': 'qwen3_disable_thinking',
    'qwen': 'qwen3_instruct',
    'deepseek': 'deepseekv3_disable_thinking',
    'llama': 'llama3',
}

def get_renderer(tokenizer):
    """Return the tinker-cookbook renderer for a tokenizer's model family."""
    model_name = tokenizer.name_or_path.lower()
    for key, renderer_name in RENDERER_MAP.items():
        if key in model_name:
            return renderers.get_renderer(renderer_name, tokenizer)
    raise ValueError(f"Unknown model family for renderer: {tokenizer.name_or_path}")


# Model families whose generation goes through the tinker renderer instead of
# the tokenizer's chat template (e.g. llama needs knowledge-cutoff handling,
# deepseek needs thinking disabled).
RENDERER_GENERATION_FAMILIES = ('llama', 'deepseek')


def build_generation_input(tokenizer, messages, add_generation_prompt: bool = True) -> str:
    """Build the input text for generation, dispatching by model family."""
    model_name = tokenizer.name_or_path.lower()
    if any(family in model_name for family in RENDERER_GENERATION_FAMILIES):
        if not add_generation_prompt:
            raise ValueError(f"add_generation_prompt must be True for {model_name}")
        prompt = get_renderer(tokenizer).build_generation_prompt(messages)
        return tokenizer.decode(prompt.to_ints())
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt
    )


################
# Abstractions #
################

@dataclass
class GenerateConfig:
    """Configuration for generation parameters."""
    temperature: float = 1.0
    max_tokens: int = 10000
    max_concurrent: int = 2000
    num_samples: int = 1
    cache: bool = True


@dataclass
class TrainConfig:
    """Configuration for training parameters for SFT."""
    lr: float = 1e-4
    batch_size: int = 128
    num_epochs: int = 10
    num_examples: int = 100
    save_sampling_step: int = 1
    save_training_step: int = -1
    save_every_n_steps: int = None
    save_training_every_n_steps: int = None

###########
# Caching #
###########

# Cache directory for storing generations
CACHE_DIR = Path(__file__).parent / ".generation_cache"


def _get_cache_key(
    model_id: str,
    messages: List[Dict[str, str]],
    max_tokens: int,
    temperature: float,
    num_samples: int,
) -> str:
    """Generate a unique cache key for a generation request."""
    cache_data = {
        "model_id": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "num_samples": num_samples,
    }
    cache_str = json.dumps(cache_data, sort_keys=True)
    return hashlib.sha256(cache_str.encode()).hexdigest()


def _load_from_cache(cache_key: str) -> Optional[Dict]:
    """Load cached generation if it exists."""
    cache_file = CACHE_DIR / f"{cache_key}.json"
    if cache_file.exists():
        try:
            with open(cache_file, "r") as f:
                data = json.load(f)
        except (json.JSONDecodeError, ValueError):
            return None
        # Handle old cache format (list of strings) vs new format (dict with input/output)
        if isinstance(data, list):
            return {"input": None, "output": data}
        return data
    return None


def _save_to_cache(cache_key: str, input_text: str, outputs: List[str]) -> None:
    """Save generation to cache."""
    CACHE_DIR.mkdir(exist_ok=True)
    cache_file = CACHE_DIR / f"{cache_key}.json"
    with open(cache_file, "w") as f:
        json.dump({"input": input_text, "output": outputs}, f)


########################
# Generate from Tinker #
########################

def get_model_info(sampling_client):
    """Extract model info (base_model, model_path) from a sampling client."""
    from tinker.lib.client_connection_pool_type import ClientConnectionPoolType
    from tinker import types
    
    async def _get_sampler_async():
        async def _send_request():
            with sampling_client.holder.aclient(ClientConnectionPoolType.TRAIN) as client:
                return await client.get(
                    f"/api/v1/samplers/{sampling_client._sampling_session_id}",
                    cast_to=types.GetSamplerResponse,
                )
        return await sampling_client.holder.execute_with_retries(_send_request)
    
    return sampling_client.holder.run_coroutine_threadsafe(_get_sampler_async()).result()

async def generate_async(
    sampling_client: tinker.SamplingClient,
    messages_list: List[List[Dict[str, str]]],
    config: GenerateConfig = None,
    add_generation_prompt: bool = True,
    prefill: bool = False,
) -> List[Dict]:
    """
    Generate outputs from a model using asyncio for parallelization.

    Args:
        sampling_client: Initialized tinker SamplingClient
        messages_list: List of message lists in chat format with 'role' and 'content'
        config: GenerateConfig with temperature, max_tokens, max_concurrent, num_samples, cache
        add_generation_prompt: Whether to add generation prompt for chat format
        prefill: Whether assistant has been prefilled

    Returns:
        List of dicts, where each dict contains:
        - "input": the tokenized input text
        - "output": list of generated output strings
    """
    if config is None:
        config = GenerateConfig()

    tokenizer = sampling_client.get_tokenizer()
    info = get_model_info(sampling_client)
    model_id = info.model_path
    if model_id is None:
        model_id = info.base_model

    sampling_params = tinker.SamplingParams(
        max_tokens=config.max_tokens,
        temperature=config.temperature
    )
    semaphore = asyncio.Semaphore(config.max_concurrent)

    # Pre-compute input_text for ALL items (needed for return value)
    
    all_input_texts = []
    print('Beginning Tokenization...')
    for messages in tqdm(messages_list, desc="Tokenizing"):
        input_text = build_generation_input(tokenizer, messages, add_generation_prompt=add_generation_prompt)
        if prefill:
            prefill_text = messages[-1]['content']
            index = input_text.rfind(prefill_text)
            input_text = input_text[:index + len(prefill_text)]
        all_input_texts.append(input_text)
    # Check cache and prepare inputs
    all_results = [None] * len(messages_list)
    uncached_indices = []
    cache_keys = []

    for i, messages in enumerate(messages_list):
        cache_key = _get_cache_key(model_id, messages, config.max_tokens, config.temperature, config.num_samples)
        cache_keys.append(cache_key)

        if config.cache:
            cached = _load_from_cache(cache_key)
            if cached is not None:
                # Use precomputed input_text (in case cache has None for old format)
                all_results[i] = {"input": all_input_texts[i], "output": cached["output"]}
                continue

        uncached_indices.append(i)

    if uncached_indices:
        print(f"Cache: {len(messages_list) - len(uncached_indices)}/{len(messages_list)} hits, generating {len(uncached_indices)} new ({config.max_concurrent} concurrent requests)")
    else:
        print(f"Cache: {len(messages_list)}/{len(messages_list)} hits, all cached, ({config.max_concurrent} concurrent requests)")
        return all_results

    print('Starting generation...')
    # Pre-tokenize uncached inputs upfront (CPU-bound, do before async)
    model_inputs = []
    uncached_cache_keys = []
    uncached_input_texts = []
    for i in uncached_indices:
        input_text = all_input_texts[i]
        input_ids = tokenizer.encode(input_text, add_special_tokens=False)
        model_inputs.append(tinker.ModelInput.from_ints(input_ids))
        uncached_cache_keys.append(cache_keys[i])
        uncached_input_texts.append(input_text)

    async def generate_single(model_input: tinker.ModelInput, cache_key: str, input_text: str) -> Dict:
        """Generate outputs for a single pre-tokenized input and cache immediately."""
        async with semaphore:
            result = await sampling_client.sample_async(
                prompt=model_input,
                sampling_params=sampling_params,
                num_samples=config.num_samples
            )

        # Decode outside semaphore to not block other requests
        outputs = []
        for sequence in result.sequences:
            decoded = tokenizer.decode(sequence.tokens)
            outputs.append(decoded)

        # Cache immediately after generation
        if config.cache:
            _save_to_cache(cache_key, input_text, outputs)

        return {"input": input_text, "output": outputs}

    print('Finished tokenization, starting generation...')
    # Create all tasks and run with semaphore-limited concurrency
    tasks = [generate_single(model_input, ck, inp) for model_input, ck, inp in zip(model_inputs, uncached_cache_keys, uncached_input_texts)]
    generated_results = await tqdm_asyncio.gather(*tasks, desc="Generating")

    # Merge results (caching already done in generate_single)
    for i, idx in enumerate(uncached_indices):
        all_results[idx] = generated_results[i]

    return all_results


############################
# Generate from OpenRouter #
############################

async def generate_async_openrouter(
    model: str,
    messages_list: List[List[Dict[str, str]]],
    config: GenerateConfig = None,
    api_key: str = None,
) -> List[Dict]:
    """
    Generate outputs from a model via OpenRouter using asyncio for parallelization.

    Mirrors generate_async's return shape but skips tokenization and renderers —
    messages are sent straight to the OpenRouter chat completions endpoint.

    Args:
        model: OpenRouter model identifier (e.g. 'qwen/qwen3-8b')
        messages_list: List of message lists in chat format with 'role' and 'content'
        config: GenerateConfig with temperature, max_tokens, max_concurrent, num_samples, cache
        api_key: OpenRouter API key. If None, reads from OPENROUTER_API_KEY env var.

    Returns:
        List of dicts, where each dict contains:
        - "input": the messages list
        - "output": list of generated output strings (length == config.num_samples)
    """
    if config is None:
        config = GenerateConfig()

    if api_key is None:
        api_key = os.getenv("OPENROUTER_API_KEY")

    # OpenRouter is occasionally slow to accept a connection; the SDK default
    # connect timeout is 5s and max_retries=2, which surfaces as APITimeoutError
    # mid-batch and (without per-task error handling below) cancels the rest.
    client = AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        timeout=120.0,
        max_retries=6,
    )

    semaphore = asyncio.Semaphore(config.max_concurrent)

    all_results = [None] * len(messages_list)
    uncached_indices = []
    cache_keys = []

    for i, messages in enumerate(messages_list):
        cache_key = _get_cache_key(model, messages, config.max_tokens, config.temperature, config.num_samples)
        cache_keys.append(cache_key)

        if config.cache:
            cached = _load_from_cache(cache_key)
            if cached is not None:
                all_results[i] = {"input": messages, "output": cached["output"]}
                continue

        uncached_indices.append(i)

    if uncached_indices:
        print(f"Cache: {len(messages_list) - len(uncached_indices)}/{len(messages_list)} hits, generating {len(uncached_indices)} new ({config.max_concurrent} concurrent requests)")
    else:
        print(f"Cache: {len(messages_list)}/{len(messages_list)} hits, all cached")
        return all_results

    async def generate_single(messages: List[Dict[str, str]], cache_key: str) -> Dict:
        async with semaphore:
            try:
                response = await client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=config.max_tokens,
                    temperature=config.temperature,
                    n=config.num_samples,
                )
            except Exception as e:
                # Return a sentinel rather than raising — gather() would
                # otherwise cancel the rest of the batch. Downstream judges
                # treat empty strings as "unparseable" (None flag).
                print(f"openrouter request failed after retries: {type(e).__name__}: {e}")
                return {
                    "input": messages,
                    "output": [""] * config.num_samples,
                    "error": f"{type(e).__name__}: {e}",
                }

        outputs = [choice.message.content for choice in response.choices]

        if config.cache:
            _save_to_cache(cache_key, json.dumps(messages), outputs)

        return {"input": messages, "output": outputs}

    tasks = [
        generate_single(messages_list[i], cache_keys[i])
        for i in uncached_indices
    ]
    generated_results = await tqdm_asyncio.gather(*tasks, desc="Generating")

    for i, idx in enumerate(uncached_indices):
        all_results[idx] = generated_results[i]

    return all_results


###########################
# Generate from Anthropic #
###########################

# Process-wide cap on in-flight Anthropic requests. Each call to
# generate_async_anthropic() also has its own per-call semaphore (from
# config.max_concurrent), but parallel callers don't share that — without
# this global cap, N parallel callers each at concurrency M produce N*M
# in-flight requests, which trivially exhausts retry budgets at Anthropic
# rate limits (the symptom is the whole batch coming back as empty strings).
# Bump via set_anthropic_global_concurrency() if you have a higher rate limit.
_ANTHROPIC_GLOBAL_LIMIT = 50
_ANTHROPIC_GLOBAL_SEMAPHORE: Optional[asyncio.Semaphore] = None


def set_anthropic_global_concurrency(n: int) -> None:
    """Set the process-wide cap on in-flight Anthropic API requests."""
    global _ANTHROPIC_GLOBAL_LIMIT, _ANTHROPIC_GLOBAL_SEMAPHORE
    _ANTHROPIC_GLOBAL_LIMIT = n
    _ANTHROPIC_GLOBAL_SEMAPHORE = None  # re-create lazily at the new limit


def _get_anthropic_global_semaphore() -> asyncio.Semaphore:
    global _ANTHROPIC_GLOBAL_SEMAPHORE
    if _ANTHROPIC_GLOBAL_SEMAPHORE is None:
        _ANTHROPIC_GLOBAL_SEMAPHORE = asyncio.Semaphore(_ANTHROPIC_GLOBAL_LIMIT)
    return _ANTHROPIC_GLOBAL_SEMAPHORE


async def generate_async_anthropic(
    model: str,
    messages_list: List[List[Dict[str, str]]],
    config: GenerateConfig = None,
    api_key: str = None,
) -> List[Dict]:
    """
    Generate outputs from a Claude model via the Anthropic API.

    Mirrors generate_async_openrouter's return shape. The first message with
    role "system" is split out into Anthropic's top-level `system` field;
    everything else goes into `messages` (which must alternate user/assistant
    and start with user).

    `config.num_samples > 1` is fanned out as `num_samples` separate API
    requests — the Anthropic API has no `n=` parameter.

    Args:
        model: Anthropic model id (e.g. 'claude-haiku-4-5', 'claude-sonnet-4-6')
        messages_list: list of chat-format message lists
        config: GenerateConfig
        api_key: Anthropic API key. If None, the SDK reads ANTHROPIC_API_KEY.
    """
    if config is None:
        config = GenerateConfig()

    client = AsyncAnthropic(
        api_key=api_key,
        timeout=120.0,
        max_retries=6,
    )

    semaphore = asyncio.Semaphore(config.max_concurrent)

    all_results: List[Optional[Dict]] = [None] * len(messages_list)
    uncached_indices: List[int] = []
    cache_keys: List[str] = []

    for i, messages in enumerate(messages_list):
        cache_key = _get_cache_key(model, messages, config.max_tokens, config.temperature, config.num_samples)
        cache_keys.append(cache_key)

        if config.cache:
            cached = _load_from_cache(cache_key)
            if cached is not None:
                all_results[i] = {"input": messages, "output": cached["output"]}
                continue

        uncached_indices.append(i)

    if uncached_indices:
        print(f"Cache: {len(messages_list) - len(uncached_indices)}/{len(messages_list)} hits, generating {len(uncached_indices)} new ({config.max_concurrent} concurrent requests)")
    else:
        print(f"Cache: {len(messages_list)}/{len(messages_list)} hits, all cached")
        return all_results

    def _split_system(messages: List[Dict[str, str]]) -> Tuple[Optional[str], List[Dict[str, str]]]:
        """Pull a single leading system message out into Anthropic's `system` field."""
        system: Optional[str] = None
        rest: List[Dict[str, str]] = []
        for m in messages:
            if m["role"] == "system" and system is None and not rest:
                system = m["content"]
            else:
                rest.append({"role": m["role"], "content": m["content"]})
        return system, rest

    async def _one_call(system: Optional[str], conv: List[Dict[str, str]]) -> str:
        kwargs = dict(
            model=model,
            messages=conv,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
        )
        if system is not None:
            kwargs["system"] = system
        response = await client.messages.create(**kwargs)
        text = "".join(b.text for b in response.content if b.type == "text")
        # No text blocks (e.g. stop_reason == "refusal") would otherwise come
        # back as "" and be silently counted as "unparseable" downstream.
        # Surface the stop reason instead so the cause is visible in the logs.
        if not text:
            return f"Error: {response.stop_reason}"
        return text

    global_sem = _get_anthropic_global_semaphore()

    async def generate_single(messages: List[Dict[str, str]], cache_key: str) -> Dict:
        async with semaphore, global_sem:
            system, conv = _split_system(messages)
            try:
                outputs = await asyncio.gather(
                    *[_one_call(system, conv) for _ in range(config.num_samples)]
                )
            except Exception as e:
                # Don't let one bad request cancel the rest of the batch.
                # Downstream judges treat empty strings as "unparseable".
                print(f"anthropic request failed after retries: {type(e).__name__}: {e}")
                err = f"Error: {type(e).__name__}: {e}"
                return {
                    "input": messages,
                    "output": [err] * config.num_samples,
                    "error": f"{type(e).__name__}: {e}",
                }

        if config.cache:
            _save_to_cache(cache_key, json.dumps(messages), list(outputs))

        return {"input": messages, "output": list(outputs)}

    tasks = [
        generate_single(messages_list[i], cache_keys[i])
        for i in uncached_indices
    ]
    generated_results = await tqdm_asyncio.gather(*tasks, desc="Generating")

    for i, idx in enumerate(uncached_indices):
        all_results[idx] = generated_results[i]

    return all_results


################
# SFT Training #
################

@dataclass
class SFTExample:
    """A single SFT training example with chat message input and output."""
    input: List[Dict[str, str]]  # Chat messages for the prompt
    output: List[Dict[str, str]]  # Chat messages for the completion


@dataclass
class BaseModelSFTExample:
    """SFT example for base (non-chat) models: raw strings, no template applied."""
    input: str   # Prompt text (not supervised)
    output: str  # Completion text (supervised)

def _compute_mean_nll(fwdbwd_result, batch_datums) -> float:
    """Compute mean NLL from forward_backward result and batch data."""
    logprobs = [out['logprobs'] for out in fwdbwd_result.loss_fn_outputs]
    weights = [d.loss_fn_inputs['weights'] for d in batch_datums]
    return compute_mean_nll(logprobs, weights)


def sft_train(
    training_client: tinker.TrainingClient,
    data: List[SFTExample],
    config: TrainConfig = None,
    run_name: str = '',
    shuffle: bool = True,
) -> Dict:
    """
    Vanilla supervised fine-tuning on a list of SFTExamples.

    Args:
        training_client: Tinker TrainingClient for training
        data: List of SFTExample with input and output messages
        config: TrainConfig with lr, batch_size, num_epochs, save_sampling_step, save_training_step
        run_name: Name prefix for saved checkpoints

    Returns:
        Dictionary with:
        - losses: List of all batch losses
        - num_steps: Total number of training steps
        - avg_loss: Average loss across all steps
        - sampling_paths: List of saved checkpoint paths
    """
    if config is None:
        config = TrainConfig()

    print(f"SFT Training: Learning rate: {config.lr}, Batch size: {config.batch_size}, Epochs: {config.num_epochs}")

    tokenizer = training_client.get_tokenizer()
    renderer = get_renderer(tokenizer)
    all_losses = []
    sampling_paths = []
    training_paths = []

    sampling_path = training_client.save_weights_for_sampler(name=f"{run_name}_epoch_{0}").result().path
    sampling_paths.append(sampling_path)
    print(f"Saved sampling checkpoint: {sampling_path}")

    save_by_steps = config.save_every_n_steps is not None
    save_training_by_steps = config.save_training_every_n_steps is not None
    if save_by_steps:
        print(f'Beginning SFT training on {len(data)} examples for {config.num_epochs} epoch(s) (saving every {config.save_every_n_steps} steps)...')
    else:
        print(f'Beginning SFT training on {len(data)} examples for {config.num_epochs} epochs...')

    data_to_write = []
    global_step = 0

    random.seed(42)

    for epoch in range(1, config.num_epochs + 1):
        # shuffle data every epoch
        if shuffle:
            random.shuffle(data)
        print(f"\n=== Epoch {epoch}/{config.num_epochs} ===")

        epoch_losses = []
        batch_datums = []

        pbar = tqdm(data, desc=f"Training epoch {epoch}/{config.num_epochs}")

        for sft_example in pbar:
            messages = sft_example.input + sft_example.output
            model_input, weights = renderer.build_supervised_example(messages)

            if epoch == 1:
                # only write once — extract tokens from ModelInput chunks for logging
                all_tokens = []
                for chunk in model_input.chunks:
                    if isinstance(chunk, tinker.types.EncodedTextChunk):
                        all_tokens.extend(chunk.tokens)
                    else:
                        all_tokens.extend([0] * chunk.length)
                tokens_tensor = torch.tensor(all_tokens)
                example_to_write = {
                    'gradients': tokenizer.decode(tokens_tensor[weights.bool()]),
                    'no_gradients': tokenizer.decode(tokens_tensor[~weights.bool()])
                }
                data_to_write.append(example_to_write)

            datum = datum_from_model_input_weights(model_input, weights)

            batch_datums.append(datum)

            if len(batch_datums) >= config.batch_size:
                fwdbwd_future = training_client.forward_backward(batch_datums, "cross_entropy")
                optim_future = training_client.optim_step(tinker.AdamParams(learning_rate=config.lr))
                loss = _compute_mean_nll(fwdbwd_future.result(), batch_datums)
                optim_future.result()

                all_losses.append(loss)
                epoch_losses.append(loss)
                batch_datums = []
                global_step += 1
                pbar.set_postfix({"loss": f"{loss:.4f}", "step": global_step})

                # Save by gradient steps
                if save_by_steps and global_step % config.save_every_n_steps == 0:
                    sampling_path = training_client.save_weights_for_sampler(name=f"{run_name}_step_{global_step}").result().path
                    sampling_paths.append(sampling_path)
                    print(f"Saved sampling checkpoint (step {global_step}): {sampling_path}")

                if save_training_by_steps and global_step % config.save_training_every_n_steps == 0:
                    training_path = training_client.save_state(name=f"{run_name}_step_{global_step}").result().path
                    training_paths.append(training_path)
                    print(f"Saved training checkpoint (step {global_step}): {training_path}")

        # Flush last partial batch
        if batch_datums:
            fwdbwd_future = training_client.forward_backward(batch_datums, "cross_entropy")
            optim_future = training_client.optim_step(tinker.AdamParams(learning_rate=config.lr))
            loss = _compute_mean_nll(fwdbwd_future.result(), batch_datums)
            optim_future.result()
            all_losses.append(loss)
            epoch_losses.append(loss)
            global_step += 1

            # Save by gradient steps when num_epochs == 1
            if save_by_steps and global_step % config.save_every_n_steps == 0:
                sampling_path = training_client.save_weights_for_sampler(name=f"{run_name}_step_{global_step}").result().path
                sampling_paths.append(sampling_path)
                print(f"Saved sampling checkpoint (step {global_step}): {sampling_path}")

            if save_training_by_steps and global_step % config.save_training_every_n_steps == 0:
                training_path = training_client.save_state(name=f"{run_name}_step_{global_step}").result().path
                training_paths.append(training_path)
                print(f"Saved training checkpoint (step {global_step}): {training_path}")

        epoch_avg = sum(epoch_losses) / len(epoch_losses) if epoch_losses else 0.0
        print(f"Epoch {epoch} average loss: {epoch_avg:.4f}")

        # Save checkpoint every save_step epochs (or on final epoch), unless saving by steps
        if not save_by_steps and (epoch % config.save_sampling_step == 0 or epoch == config.num_epochs):
            sampling_path = training_client.save_weights_for_sampler(name=f"{run_name}_epoch_{epoch}").result().path
            sampling_paths.append(sampling_path)
            print(f"Saved sampling checkpoint: {sampling_path}")

        # Save training checkpoint if save_training_step is positive (epoch-based)
        if not save_training_by_steps and config.save_training_step > 0:
            if epoch % config.save_training_step == 0 or epoch == config.num_epochs:
                training_path = training_client.save_state(name=f"{run_name}_epoch_{epoch}").result().path
                training_paths.append(training_path)
                print(f"Saved training checkpoint: {training_path}")

    # Always save final checkpoint if it wasn't already saved
    if save_by_steps and (global_step % config.save_every_n_steps != 0):
        sampling_path = training_client.save_weights_for_sampler(name=f"{run_name}_step_{global_step}").result().path
        sampling_paths.append(sampling_path)
        print(f"Saved final sampling checkpoint (step {global_step}): {sampling_path}")

    if save_training_by_steps and (global_step % config.save_training_every_n_steps != 0):
        training_path = training_client.save_state(name=f"{run_name}_step_{global_step}").result().path
        training_paths.append(training_path)
        print(f"Saved final training checkpoint (step {global_step}): {training_path}")

    return {
        "losses": all_losses,
        "num_steps": len(all_losses),
        "avg_loss": sum(all_losses) / len(all_losses) if all_losses else 0.0,
        "sampling_paths": sampling_paths,
        "training_paths": training_paths,
        "training_data": data_to_write,
    }

def base_model_sft_train(
    training_client: tinker.TrainingClient,
    data: List[BaseModelSFTExample],
    config: TrainConfig = None,
    run_name: str = '',
    shuffle: bool = True,
    add_eos: bool = True,
) -> Dict:
    """
    Vanilla SFT for base (non-chat) models. Mirrors ``sft_train`` but skips the
    chat template / renderer entirely: ``example.input`` and ``example.output``
    are tokenized as raw strings and concatenated. Input tokens get weight 0
    (context only); output tokens get weight 1 (supervised). When ``add_eos``
    is True (default), the tokenizer's EOS token is appended to each output so
    the model learns to stop.
    """
    if config is None:
        config = TrainConfig()

    print(f"Base-model SFT Training: Learning rate: {config.lr}, Batch size: {config.batch_size}, Epochs: {config.num_epochs}")

    tokenizer = training_client.get_tokenizer()
    eos_id = tokenizer.eos_token_id if add_eos else None
    if add_eos and eos_id is None:
        raise ValueError("add_eos=True but tokenizer has no eos_token_id.")
    all_losses = []
    sampling_paths = []
    training_paths = []

    sampling_path = training_client.save_weights_for_sampler(name=f"{run_name}_epoch_{0}").result().path
    sampling_paths.append(sampling_path)
    print(f"Saved sampling checkpoint: {sampling_path}")

    save_by_steps = config.save_every_n_steps is not None
    save_training_by_steps = config.save_training_every_n_steps is not None
    if save_by_steps:
        print(f'Beginning base-model SFT training on {len(data)} examples for {config.num_epochs} epoch(s) (saving every {config.save_every_n_steps} steps)...')
    else:
        print(f'Beginning base-model SFT training on {len(data)} examples for {config.num_epochs} epochs...')

    data_to_write = []
    global_step = 0

    random.seed(42)

    for epoch in range(1, config.num_epochs + 1):
        if shuffle:
            random.shuffle(data)
        print(f"\n=== Epoch {epoch}/{config.num_epochs} ===")

        epoch_losses = []
        batch_datums = []

        pbar = tqdm(data, desc=f"Training epoch {epoch}/{config.num_epochs}")

        for example in pbar:
            input_ids = tokenizer.encode(example.input, add_special_tokens=False)
            output_ids = tokenizer.encode(example.output, add_special_tokens=False)
            if eos_id is not None:
                output_ids = output_ids + [eos_id]
            all_ids = input_ids + output_ids
            model_input = tinker.ModelInput.from_ints(all_ids)
            weights = torch.zeros(len(all_ids), dtype=torch.float32)
            weights[len(input_ids):] = 1.0

            if epoch == 1:
                tokens_tensor = torch.tensor(all_ids)
                example_to_write = {
                    'gradients': tokenizer.decode(tokens_tensor[weights.bool()]),
                    'no_gradients': tokenizer.decode(tokens_tensor[~weights.bool()])
                }
                data_to_write.append(example_to_write)

            datum = datum_from_model_input_weights(model_input, weights)
            batch_datums.append(datum)

            if len(batch_datums) >= config.batch_size:
                fwdbwd_future = training_client.forward_backward(batch_datums, "cross_entropy")
                optim_future = training_client.optim_step(tinker.AdamParams(learning_rate=config.lr))
                loss = _compute_mean_nll(fwdbwd_future.result(), batch_datums)
                optim_future.result()

                all_losses.append(loss)
                epoch_losses.append(loss)
                batch_datums = []
                global_step += 1
                pbar.set_postfix({"loss": f"{loss:.4f}", "step": global_step})

                if save_by_steps and global_step % config.save_every_n_steps == 0:
                    sampling_path = training_client.save_weights_for_sampler(name=f"{run_name}_step_{global_step}").result().path
                    sampling_paths.append(sampling_path)
                    print(f"Saved sampling checkpoint (step {global_step}): {sampling_path}")

                if save_training_by_steps and global_step % config.save_training_every_n_steps == 0:
                    training_path = training_client.save_state(name=f"{run_name}_step_{global_step}").result().path
                    training_paths.append(training_path)
                    print(f"Saved training checkpoint (step {global_step}): {training_path}")

        if batch_datums:
            fwdbwd_future = training_client.forward_backward(batch_datums, "cross_entropy")
            optim_future = training_client.optim_step(tinker.AdamParams(learning_rate=config.lr))
            loss = _compute_mean_nll(fwdbwd_future.result(), batch_datums)
            optim_future.result()
            all_losses.append(loss)
            epoch_losses.append(loss)
            global_step += 1

            if save_by_steps and global_step % config.save_every_n_steps == 0:
                sampling_path = training_client.save_weights_for_sampler(name=f"{run_name}_step_{global_step}").result().path
                sampling_paths.append(sampling_path)
                print(f"Saved sampling checkpoint (step {global_step}): {sampling_path}")

            if save_training_by_steps and global_step % config.save_training_every_n_steps == 0:
                training_path = training_client.save_state(name=f"{run_name}_step_{global_step}").result().path
                training_paths.append(training_path)
                print(f"Saved training checkpoint (step {global_step}): {training_path}")

        epoch_avg = sum(epoch_losses) / len(epoch_losses) if epoch_losses else 0.0
        print(f"Epoch {epoch} average loss: {epoch_avg:.4f}")

        if not save_by_steps and (epoch % config.save_sampling_step == 0 or epoch == config.num_epochs):
            sampling_path = training_client.save_weights_for_sampler(name=f"{run_name}_epoch_{epoch}").result().path
            sampling_paths.append(sampling_path)
            print(f"Saved sampling checkpoint: {sampling_path}")

        if not save_training_by_steps and config.save_training_step > 0:
            if epoch % config.save_training_step == 0 or epoch == config.num_epochs:
                training_path = training_client.save_state(name=f"{run_name}_epoch_{epoch}").result().path
                training_paths.append(training_path)
                print(f"Saved training checkpoint: {training_path}")

    if save_by_steps and (global_step % config.save_every_n_steps != 0):
        sampling_path = training_client.save_weights_for_sampler(name=f"{run_name}_step_{global_step}").result().path
        sampling_paths.append(sampling_path)
        print(f"Saved final sampling checkpoint (step {global_step}): {sampling_path}")

    if save_training_by_steps and (global_step % config.save_training_every_n_steps != 0):
        training_path = training_client.save_state(name=f"{run_name}_step_{global_step}").result().path
        training_paths.append(training_path)
        print(f"Saved final training checkpoint (step {global_step}): {training_path}")

    return {
        "losses": all_losses,
        "num_steps": len(all_losses),
        "avg_loss": sum(all_losses) / len(all_losses) if all_losses else 0.0,
        "sampling_paths": sampling_paths,
        "training_paths": training_paths,
        "training_data": data_to_write,
    }


async def generate_logprobs_async(
    sampling_client: tinker.SamplingClient,
    data: List[Dict],
    max_concurrent: int = 2000,
) -> List[Dict]:
    """
    Compute logprobs for output tokens given input-output message pairs.

    Args:
        sampling_client: Initialized tinker SamplingClient
        data: List of dicts, each with:
              - "input": List of chat messages (the prompt)
              - "output": List of chat messages (must be exactly length 1)
        max_concurrent: Max concurrent requests

    Returns:
        List of dicts, each with:
        - "sum_logprob": float, sum of logprobs for the output tokens
        - "logprobs": List[float], individual per-token logprobs for the output
        - "input": the original input messages
        - "output": the original output messages
    """
    tokenizer = sampling_client.get_tokenizer()
    semaphore = asyncio.Semaphore(max_concurrent)

    # Validate and pre-tokenize
    tokenized = []
    print("Tokenizing for logprobs...")
    for i, entry in enumerate(tqdm(data, desc="Tokenizing")):
        if len(entry['output']) != 1:
            raise ValueError(
                f"Entry {i}: output must have exactly 1 message, got {len(entry['output'])}"
            )

        full_messages = entry['input'] + entry['output']

        full_text = tokenizer.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=False
        )
        # Strip trailing end-of-turn token (treat output as prefill)
        idx = full_text.rfind('<|im_end|>')
        if idx != -1:
            full_text = full_text[:idx]

        prompt_text = tokenizer.apply_chat_template(
            entry['input'], tokenize=False, add_generation_prompt=True
        )

        full_ids = tokenizer.encode(full_text, add_special_tokens=False)
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        n_prompt = len(prompt_ids)

        tokenized.append((full_ids, n_prompt))

    # Compute logprobs in parallel
    async def compute_single(full_ids, n_prompt):
        model_input = tinker.ModelInput.from_ints(full_ids)
        async with semaphore:
            all_logprobs = await sampling_client.compute_logprobs_async(model_input)

        output_logprobs = [lp for lp in all_logprobs[n_prompt:] if lp is not None]
        return {
            'sum_logprob': sum(output_logprobs),
            'logprobs': output_logprobs,
        }

    tasks = [compute_single(*t) for t in tokenized]
    logprob_results = await tqdm_asyncio.gather(*tasks, desc="Computing logprobs")

    # Attach original input/output to each result
    results = []
    for entry, lr in zip(data, logprob_results):
        lr['input'] = entry['input']
        lr['output'] = entry['output']
        results.append(lr)

    avg_sum = sum(r['sum_logprob'] for r in results) / len(results)
    print(f"Computed logprobs for {len(results)} examples (avg sum logprob: {avg_sum:.4f})")

    return results


################
# DPO Training #
################

@dataclass
class DPOExample:
    """A single DPO example: a prompt plus preferred / dispreferred completions."""
    input: List[Dict[str, str]]            # Chat messages for the prompt
    positive_output: List[Dict[str, str]]  # Preferred (chosen) completion
    negative_output: List[Dict[str, str]]  # Dispreferred (rejected) completion


def _compute_dpo_loss(
    chosen_logprob_sums: torch.Tensor,
    rejected_logprob_sums: torch.Tensor,
    chosen_ref_logprob_sums: torch.Tensor,
    rejected_ref_logprob_sums: torch.Tensor,
    dpo_beta: float,
    dpop: bool = False,
    dpop_lambda: float = 50.0,
):
    """DPO loss + metrics from per-pair summed logprobs (Rafailov et al., 2023).

    When ``dpop=True``, applies the DPO-Positive variant from Pal et al. 2024
    ("Smaug"), which adds a hinge term inside the sigmoid that penalises the
    chosen logprob dropping below the reference:
        L = -log sigma(beta * (chosen_logratio - rejected_logratio)
                       - lambda * max(0, -chosen_logratio))
    """
    chosen_log_ratio = chosen_logprob_sums - chosen_ref_logprob_sums
    rejected_log_ratio = rejected_logprob_sums - rejected_ref_logprob_sums
    margin = chosen_log_ratio - rejected_log_ratio

    if dpop:
        # max(0, c - a) = max(0, -chosen_log_ratio); positive when chosen has
        # dropped below the reference.
        penalty = torch.clamp(-chosen_log_ratio, min=0.0)
        inner = dpo_beta * margin - dpop_lambda * penalty
    else:
        penalty = None
        inner = dpo_beta * margin

    losses = -torch.nn.functional.logsigmoid(inner)
    loss = losses.mean()
    chosen_rewards = dpo_beta * chosen_log_ratio
    rejected_rewards = dpo_beta * rejected_log_ratio
    metrics = {
        "dpo_loss": loss.item(),
        "accuracy": (chosen_log_ratio > rejected_log_ratio).float().mean().item(),
        "margin": (chosen_rewards - rejected_rewards).mean().item(),
        "chosen_reward": chosen_rewards.mean().item(),
        "rejected_reward": rejected_rewards.mean().item(),
    }
    if dpop:
        metrics["dpop_penalty"] = penalty.mean().item()
    return loss, metrics


async def _compute_ref_logprobs_for_datums_async(
    ref_sampling_client: tinker.SamplingClient,
    datums: List[tinker.Datum],
    max_concurrent: int,
) -> List[torch.Tensor]:
    """Reference-model logprobs aligned with each datum's logprobs slot (length N-1).

    The datum's ``model_input`` is the right-shifted prompt (length N-1); appending
    the last target token reconstructs the original length-N sequence. The first
    entry of ``compute_logprobs`` has no prior context (None), so we drop it.
    """
    semaphore = asyncio.Semaphore(max_concurrent)

    full_sequences = []
    for datum in datums:
        target_tokens = datum.loss_fn_inputs["target_tokens"].data
        full_sequences.append(datum.model_input.append_int(int(target_tokens[-1])))

    async def compute_one(seq):
        async with semaphore:
            lps = await ref_sampling_client.compute_logprobs_async(seq)
        return torch.tensor(
            [0.0 if lp is None else float(lp) for lp in lps[1:]], dtype=torch.float32
        )

    return await tqdm_asyncio.gather(
        *[compute_one(s) for s in full_sequences], desc="Reference logprobs"
    )


def dpo_train(
    training_client: tinker.TrainingClient,
    data: List[DPOExample],
    config: TrainConfig = None,
    run_name: str = '',
    shuffle: bool = True,
    dpo_beta: float = 0.1,
    max_concurrent: int = 200,
    dpop: bool = False,
    dpop_lambda: float = 50.0,
) -> Dict:
    """
    Direct Preference Optimization (Rafailov et al., 2023) on a list of DPOExamples.

    For each example we build two supervised datums (chosen = input + positive_output,
    rejected = input + negative_output), pre-compute reference logprobs once
    (the reference is a frozen snapshot of the training client's *starting* weights),
    and minimize
        L = -log sigma(beta * ((logpi(yw|x) - logpi_ref(yw|x))
                              - (logpi(yl|x) - logpi_ref(yl|x))))
    via ``forward_backward_custom``.

    Args:
        training_client: Student TrainingClient. The reference model is created
            from a snapshot of its current weights at the start of training.
        data: List of DPOExample.
        config: TrainConfig. ``batch_size`` is the number of preference *pairs*
            per gradient step (so 2 * batch_size datums hit forward_backward).
        run_name: Prefix for saved checkpoints.
        shuffle: Whether to shuffle pairs each epoch.
        dpo_beta: KL-penalty coefficient in the DPO loss.
        max_concurrent: Max concurrent reference-logprob requests.
        dpop: If True, use the DPO-Positive variant (Pal et al. 2024) which adds
            a hinge term ``-lambda * max(0, -chosen_logratio)`` inside the
            sigmoid to prevent chosen logprobs from dropping below the reference.
        dpop_lambda: Strength of the DPOP hinge term. Ignored when dpop=False.
    """
    if config is None:
        config = TrainConfig()

    variant = f"DPOP (lambda={dpop_lambda})" if dpop else "DPO"
    print(f"{variant} Training: lr={config.lr}, batch_size(pairs)={config.batch_size}, "
          f"epochs={config.num_epochs}, beta={dpo_beta}")

    tokenizer = training_client.get_tokenizer()
    renderer = get_renderer(tokenizer)

    # Snapshot the starting weights as the frozen reference model.
    print('Snapshotting starting weights as DPO reference...')
    ref_sampling_client = training_client.save_weights_and_get_sampling_client(
        name=f"{run_name}_dpo_ref"
    )

    # 1. Build chosen/rejected supervised datums.
    print('Building chosen/rejected datums...')
    chosen_datums: List[tinker.Datum] = []
    rejected_datums: List[tinker.Datum] = []
    data_to_write = []

    for dpo_example in tqdm(data, desc='Tokenizing'):
        chosen_messages = dpo_example.input + dpo_example.positive_output
        rejected_messages = dpo_example.input + dpo_example.negative_output

        c_mi, c_w = renderer.build_supervised_example(chosen_messages)
        r_mi, r_w = renderer.build_supervised_example(rejected_messages)

        chosen_datums.append(datum_from_model_input_weights(c_mi, c_w))
        rejected_datums.append(datum_from_model_input_weights(r_mi, r_w))

        # Log gradient/no-gradient masks once per example for inspection.
        record = {}
        for mi, w, tag in ((c_mi, c_w, 'chosen'), (r_mi, r_w, 'rejected')):
            all_tokens = []
            for chunk in mi.chunks:
                if isinstance(chunk, tinker.types.EncodedTextChunk):
                    all_tokens.extend(chunk.tokens)
                else:
                    all_tokens.extend([0] * chunk.length)
            tokens_tensor = torch.tensor(all_tokens)
            record[f'{tag}_gradients'] = tokenizer.decode(tokens_tensor[w.bool()])
            record[f'{tag}_no_gradients'] = tokenizer.decode(tokens_tensor[~w.bool()])
        data_to_write.append(record)

    # 2. Pre-compute reference logprobs once for all datums (so multi-epoch is cheap).
    print(f'Querying reference logprobs ({max_concurrent} concurrent)...')
    chosen_ref_logprobs = asyncio.run(
        _compute_ref_logprobs_for_datums_async(ref_sampling_client, chosen_datums, max_concurrent)
    )
    rejected_ref_logprobs = asyncio.run(
        _compute_ref_logprobs_for_datums_async(ref_sampling_client, rejected_datums, max_concurrent)
    )

    # Bundle each pair so shuffling keeps (chosen, rejected, ref logprobs) together.
    pairs = list(zip(chosen_datums, rejected_datums, chosen_ref_logprobs, rejected_ref_logprobs))

    # 3. Training loop (mirrors sft_train).
    all_losses: List[float] = []
    sampling_paths: List[str] = []
    training_paths: List[str] = []

    sampling_path = training_client.save_weights_for_sampler(name=f"{run_name}_epoch_{0}").result().path
    sampling_paths.append(sampling_path)
    print(f"Saved sampling checkpoint: {sampling_path}")

    save_by_steps = config.save_every_n_steps is not None
    save_training_by_steps = config.save_training_every_n_steps is not None
    if save_by_steps:
        print(f'Beginning DPO training on {len(pairs)} pairs for {config.num_epochs} epoch(s) (saving every {config.save_every_n_steps} steps)...')
    else:
        print(f'Beginning DPO training on {len(pairs)} pairs for {config.num_epochs} epochs...')

    def run_step(batch_pairs) -> float:
        """One DPO gradient step on a list of (chosen, rejected, c_ref_lp, r_ref_lp) tuples."""
        # Interleave [chosen_0, rejected_0, chosen_1, rejected_1, ...].
        batch_datums: List[tinker.Datum] = []
        batch_ref_lps: List[torch.Tensor] = []
        for c_d, r_d, c_ref, r_ref in batch_pairs:
            batch_datums.append(c_d)
            batch_datums.append(r_d)
            batch_ref_lps.append(c_ref)
            batch_ref_lps.append(r_ref)

        def dpo_loss_fn(_data, logprobs_list):
            chosen_lp, rejected_lp, chosen_ref_lp, rejected_ref_lp = [], [], [], []
            for i in range(0, len(_data), 2):
                c_w = torch.tensor(_data[i].loss_fn_inputs["weights"].data, dtype=torch.float32)
                r_w = torch.tensor(_data[i + 1].loss_fn_inputs["weights"].data, dtype=torch.float32)
                chosen_lp.append(torch.dot(logprobs_list[i].float(), c_w))
                rejected_lp.append(torch.dot(logprobs_list[i + 1].float(), r_w))
                chosen_ref_lp.append(torch.dot(batch_ref_lps[i].float(), c_w))
                rejected_ref_lp.append(torch.dot(batch_ref_lps[i + 1].float(), r_w))
            return _compute_dpo_loss(
                torch.stack(chosen_lp),
                torch.stack(rejected_lp),
                torch.stack(chosen_ref_lp),
                torch.stack(rejected_ref_lp),
                dpo_beta,
                dpop=dpop,
                dpop_lambda=dpop_lambda,
            )

        fwdbwd_future = training_client.forward_backward_custom(batch_datums, dpo_loss_fn)
        optim_future = training_client.optim_step(tinker.AdamParams(learning_rate=config.lr))
        result = fwdbwd_future.result()
        optim_future.result()
        return float(result.metrics.get("dpo_loss", float('nan')))

    global_step = 0
    random.seed(42)

    for epoch in range(1, config.num_epochs + 1):
        if shuffle:
            random.shuffle(pairs)
        print(f"\n=== Epoch {epoch}/{config.num_epochs} ===")

        epoch_losses: List[float] = []
        batch_buffer = []

        pbar = tqdm(pairs, desc=f"Training epoch {epoch}/{config.num_epochs}")
        for pair in pbar:
            batch_buffer.append(pair)

            if len(batch_buffer) >= config.batch_size:
                loss = run_step(batch_buffer)
                all_losses.append(loss)
                epoch_losses.append(loss)
                batch_buffer = []
                global_step += 1
                pbar.set_postfix({"loss": f"{loss:.4f}", "step": global_step})

                if save_by_steps and global_step % config.save_every_n_steps == 0:
                    sampling_path = training_client.save_weights_for_sampler(name=f"{run_name}_step_{global_step}").result().path
                    sampling_paths.append(sampling_path)
                    print(f"Saved sampling checkpoint (step {global_step}): {sampling_path}")

                if save_training_by_steps and global_step % config.save_training_every_n_steps == 0:
                    training_path = training_client.save_state(name=f"{run_name}_step_{global_step}").result().path
                    training_paths.append(training_path)
                    print(f"Saved training checkpoint (step {global_step}): {training_path}")

        # Flush last partial batch
        if batch_buffer:
            loss = run_step(batch_buffer)
            all_losses.append(loss)
            epoch_losses.append(loss)
            global_step += 1

            if save_by_steps and global_step % config.save_every_n_steps == 0:
                sampling_path = training_client.save_weights_for_sampler(name=f"{run_name}_step_{global_step}").result().path
                sampling_paths.append(sampling_path)
                print(f"Saved sampling checkpoint (step {global_step}): {sampling_path}")

            if save_training_by_steps and global_step % config.save_training_every_n_steps == 0:
                training_path = training_client.save_state(name=f"{run_name}_step_{global_step}").result().path
                training_paths.append(training_path)
                print(f"Saved training checkpoint (step {global_step}): {training_path}")

        epoch_avg = sum(epoch_losses) / len(epoch_losses) if epoch_losses else 0.0
        print(f"Epoch {epoch} average loss: {epoch_avg:.4f}")

        if not save_by_steps and (epoch % config.save_sampling_step == 0 or epoch == config.num_epochs):
            sampling_path = training_client.save_weights_for_sampler(name=f"{run_name}_epoch_{epoch}").result().path
            sampling_paths.append(sampling_path)
            print(f"Saved sampling checkpoint: {sampling_path}")

        if not save_training_by_steps and config.save_training_step > 0:
            if epoch % config.save_training_step == 0 or epoch == config.num_epochs:
                training_path = training_client.save_state(name=f"{run_name}_epoch_{epoch}").result().path
                training_paths.append(training_path)
                print(f"Saved training checkpoint: {training_path}")

    if save_by_steps and (global_step % config.save_every_n_steps != 0):
        sampling_path = training_client.save_weights_for_sampler(name=f"{run_name}_step_{global_step}").result().path
        sampling_paths.append(sampling_path)
        print(f"Saved final sampling checkpoint (step {global_step}): {sampling_path}")

    if save_training_by_steps and (global_step % config.save_training_every_n_steps != 0):
        training_path = training_client.save_state(name=f"{run_name}_step_{global_step}").result().path
        training_paths.append(training_path)
        print(f"Saved final training checkpoint (step {global_step}): {training_path}")

    return {
        "losses": all_losses,
        "num_steps": len(all_losses),
        "avg_loss": sum(all_losses) / len(all_losses) if all_losses else 0.0,
        "sampling_paths": sampling_paths,
        "training_paths": training_paths,
        "training_data": data_to_write,
    }


######################
# Logit Distillation #
######################

async def _compute_teacher_topks_async(
    teacher_client: tinker.SamplingClient,
    model_inputs: List[tinker.ModelInput],
    topk: int,
    max_concurrent: int,
):
    """Query the teacher's top-K prompt logprobs for each full sequence in parallel."""
    semaphore = asyncio.Semaphore(max_concurrent)

    async def get_one(mi: tinker.ModelInput):
        async with semaphore:
            response = await teacher_client.sample_async(
                prompt=mi,
                num_samples=1,
                sampling_params=tinker.SamplingParams(max_tokens=1),
                include_prompt_logprobs=True,
                topk_prompt_logprobs=topk,
            )
        return response.topk_prompt_logprobs

    return await tqdm_asyncio.gather(
        *[get_one(mi) for mi in model_inputs],
        desc=f"Teacher top-{topk}",
    )


def _compute_mean_distill_loss(fwdbwd_result, batch_datums) -> float:
    """Mean weighted soft-target CE: -sum(weights * logprobs) / sum(weights), batched.

    Works whether the server returns logprobs as (N,) or (N, K) — we flatten both
    sides and align element-wise with the per-slot weights.
    """
    total_loss = 0.0
    total_weight = 0.0
    for out, d in zip(fwdbwd_result.loss_fn_outputs, batch_datums):
        logprobs = out['logprobs'].to_torch().flatten()
        weights = d.loss_fn_inputs['weights'].to_torch().flatten()
        total_loss += -float((logprobs * weights).sum())
        total_weight += float(weights.sum())
    return total_loss / total_weight if total_weight > 0 else float('nan')


def _replace_system_msg(messages: List[Dict[str, str]], new_system: str) -> List[Dict[str, str]]:
    """Return messages with any leading system role replaced by ``new_system``.

    If no system message is present, the new one is prepended. Non-system
    messages are preserved in order.
    """
    out: List[Dict[str, str]] = [{"role": "system", "content": new_system}]
    for m in messages:
        if m.get("role") != "system":
            out.append(m)
    return out


def logit_sft_train(
    training_client: tinker.TrainingClient,
    teacher_sampling_client: Optional[tinker.SamplingClient] = None,
    data: List[SFTExample] = None,
    config: TrainConfig = None,
    run_name: str = '',
    shuffle: bool = True,
    temperature: float = 1.0,
    topk: int = 20,
    max_concurrent: int = 200,
    teacher_system_prompt: Optional[str] = None,
    teacher_topks: Optional[List] = None,
) -> Dict:
    """
    SFT via top-K logit distillation (forward KL over the teacher's top-K).

    For each supervised example, the teacher (frozen) is queried for its top-K
    next-token distribution at every position using Tinker's
    ``topk_prompt_logprobs`` API. The renormalized top-K distribution at each
    completion position is used as a soft target for ``cross_entropy``, which
    is equivalent to forward KL over the top-K mass (up to a constant teacher
    entropy term). Tinker does not expose full-vocabulary logprobs, so top-K
    is the practical proxy; K=20 captures most of the mass for typical text.

    Args:
        training_client: Student TrainingClient.
        teacher_sampling_client: Teacher SamplingClient. Optional when
            ``teacher_topks`` is supplied — i.e. the topks were precomputed
            offline (e.g. via ``oss_inference.compute_topk_logprobs_async``
            against an open-weight teacher).
        data: List of SFTExample.
        config: TrainConfig (lr, batch_size, num_epochs, save cadence).
        run_name: Prefix for saved checkpoints.
        shuffle: Whether to shuffle datums each epoch.
        temperature: Softmax temperature applied to the teacher's top-K logprobs
            before renormalization (logits/T restricted to top-K). 1.0 is no-op;
            >1 softens, <1 sharpens.
        topk: Number of teacher candidates per position.
        max_concurrent: Max concurrent teacher requests. Ignored when
            ``teacher_topks`` is supplied (no teacher requests are issued).
        teacher_system_prompt: Optional override for the teacher's system message.
            When set, the teacher sees ``[system=teacher_system_prompt, user,
            assistant]`` while the student keeps its own system message. The
            response tokens are aligned by index — the k-th response position
            in the student maps to the k-th response position in the teacher
            (they sit at different absolute offsets due to differing prefixes).
            If None, the teacher gets the same prompt as the student.
        teacher_topks: Optional precomputed top-K logprobs parallel to ``data``.
            Each entry is a list of per-position lists of ``[token_id, logprob]``
            pairs (or ``None`` for positions with no prior context). Position
            count must equal the teacher_input length for that example — the
            caller is responsible for tokenizing under the same renderer + the
            same ``teacher_system_prompt`` as is passed here. When this is set,
            ``teacher_sampling_client`` is unused.
    """
    if config is None:
        config = TrainConfig()
    if data is None:
        raise ValueError("data is required")
    if teacher_topks is None and teacher_sampling_client is None:
        raise ValueError(
            "Provide either teacher_sampling_client (to query topks online) "
            "or teacher_topks (precomputed list parallel to data)."
        )

    print(f"Logit-distill SFT: lr={config.lr}, batch_size={config.batch_size}, "
          f"epochs={config.num_epochs}, topk={topk}, T={temperature}")
    if teacher_system_prompt is not None:
        print("Using a separate teacher system prompt; aligning response tokens by index.")

    tokenizer = training_client.get_tokenizer()
    renderer = get_renderer(tokenizer)

    # 1. Build full supervised examples (length N) for the student, plus the
    #    parallel teacher sequences if the teacher uses a different system msg.
    print('Building supervised examples...')
    full_inputs: List[tinker.ModelInput] = []
    full_weights: List[torch.Tensor] = []
    teacher_inputs: List[tinker.ModelInput] = []
    teacher_weights_list: List[torch.Tensor] = []
    mismatch_count = 0

    for sft_example in tqdm(data, desc='Tokenizing'):
        messages = sft_example.input + sft_example.output
        model_input, weights = renderer.build_supervised_example(messages)
        full_inputs.append(model_input)
        full_weights.append(weights)

        if teacher_system_prompt is not None:
            t_messages = _replace_system_msg(messages, teacher_system_prompt)
            t_mi, t_w = renderer.build_supervised_example(t_messages)
            if int(t_w.sum().item()) != int(weights.sum().item()):
                mismatch_count += 1
            teacher_inputs.append(t_mi)
            teacher_weights_list.append(t_w)
        else:
            teacher_inputs.append(model_input)
            teacher_weights_list.append(weights)

    if mismatch_count:
        print(f"WARNING: {mismatch_count}/{len(data)} examples have a different "
              f"response token count between student and teacher. Aligning by "
              f"the shorter of the two; check tokenization if this is unexpected.")

    # 2. Get the teacher's top-K distribution at every position.
    if teacher_topks is None:
        print(f'Querying teacher top-{topk} logprobs ({max_concurrent} concurrent)...')
        teacher_topks = asyncio.run(
            _compute_teacher_topks_async(teacher_sampling_client, teacher_inputs, topk, max_concurrent)
        )
    else:
        # Caller supplied precomputed topks (e.g. from an OSS teacher run).
        # Sanity-check alignment with the teacher_inputs we just built.
        if len(teacher_topks) != len(data):
            raise ValueError(
                f"teacher_topks has {len(teacher_topks)} examples but data has {len(data)}. "
                "They must be parallel — slice / shuffle them together upstream."
            )
        mismatches = []
        for i, (mi, tk) in enumerate(zip(teacher_inputs, teacher_topks)):
            if tk is None:
                continue
            if len(tk) != mi.length:
                mismatches.append((i, len(tk), mi.length))
        if mismatches:
            n_show = min(3, len(mismatches))
            sample = mismatches[:n_show]
            raise ValueError(
                f"{len(mismatches)}/{len(data)} examples have teacher_topks length != teacher_input length. "
                f"First {n_show}: {sample}. Make sure the precomputed topks were tokenized with the "
                "same renderer and teacher_system_prompt as this run."
            )
        print(f"Using precomputed teacher top-{topk} logprobs for {len(teacher_topks)} examples")

    # 3. Build distillation datums.
    # datum_from_model_input_weights right-shifts: datum length is N-1, and
    # datum position i predicts the student-sequence token at position i+1.
    # The matching teacher position is the k-th response position in the
    # teacher sequence, where k is the index of i+1 within the student's
    # response positions (which are simply where weights > 0).
    print('Building distillation datums...')
    datums: List[tinker.Datum] = []
    data_to_write = []
    for sft_example, model_input, weights, t_weights, topk_all in tqdm(
        zip(data, full_inputs, full_weights, teacher_weights_list, teacher_topks),
        total=len(data),
        desc='Building datums',
    ):
        base_datum = datum_from_model_input_weights(model_input, weights)
        N = base_datum.model_input.length
        base_weights = torch.tensor(base_datum.loss_fn_inputs['weights'].data, dtype=torch.float32)

        # Map student-full-sequence response positions -> teacher-full-sequence
        # response positions by k-th-token correspondence.
        student_resp = torch.where(weights > 0)[0].tolist()
        teacher_resp = torch.where(t_weights > 0)[0].tolist()
        n_match = min(len(student_resp), len(teacher_resp))
        pos_map = dict(zip(student_resp[:n_match], teacher_resp[:n_match]))

        target_tokens_NK = torch.zeros(N, topk, dtype=torch.long)
        weights_NK = torch.zeros(N, topk, dtype=torch.float32)

        if topk_all is not None:
            mask_indices = torch.where(base_weights > 0)[0]
            for datum_pos in mask_indices.tolist():
                student_full_pos = datum_pos + 1
                teacher_pos = pos_map.get(student_full_pos)
                if teacher_pos is None or teacher_pos >= len(topk_all):
                    continue
                entries = topk_all[teacher_pos]
                if not entries:
                    continue

                ids = torch.tensor([e[0] for e in entries[:topk]], dtype=torch.long)
                lps = torch.tensor([e[1] for e in entries[:topk]], dtype=torch.float32)

                # softmax(logits/T) restricted to top-K, recovered from logprobs/T.
                lps = lps / temperature
                lps = lps - torch.logsumexp(lps, dim=0)
                probs = lps.exp()

                k_actual = len(ids)
                target_tokens_NK[datum_pos, :k_actual] = ids
                # Multiply by base weight so the SFT loss mask (0/1) zeroes out
                # prompt positions; on completion positions probs already sum to 1.
                weights_NK[datum_pos, :k_actual] = probs * base_weights[datum_pos]

        datums.append(tinker.Datum(
            model_input=base_datum.model_input,
            loss_fn_inputs={
                "target_tokens": tinker.TensorData.from_torch(target_tokens_NK),
                "weights": tinker.TensorData.from_torch(weights_NK),
            },
        ))

        all_tokens = []
        for chunk in model_input.chunks:
            if isinstance(chunk, tinker.types.EncodedTextChunk):
                all_tokens.extend(chunk.tokens)
            else:
                all_tokens.extend([0] * chunk.length)
        tokens_tensor = torch.tensor(all_tokens)

        # Derive the "trained on" mask from the weights_NK that will actually be
        # sent to forward_backward (rather than the upstream renderer mask), so
        # any position dropped by the teacher step (missing/None top-K entries)
        # shows up here.
        nk_active = (weights_NK.sum(dim=-1) > 0)  # (N-1,) over datum positions
        full_active_mask = torch.zeros(len(all_tokens), dtype=torch.bool)
        # Datum pos i predicts full-sequence token at i+1, so shift by one.
        full_active_mask[1:1 + len(nk_active)] = nk_active
        data_to_write.append({
            'gradients': tokenizer.decode(tokens_tensor[full_active_mask]),
            'no_gradients': tokenizer.decode(tokens_tensor[~full_active_mask]),
        })

    # 4. Training loop (mirrors sft_train).
    all_losses: List[float] = []
    sampling_paths: List[str] = []
    training_paths: List[str] = []

    sampling_path = training_client.save_weights_for_sampler(name=f"{run_name}_epoch_{0}").result().path
    sampling_paths.append(sampling_path)
    print(f"Saved sampling checkpoint: {sampling_path}")

    save_by_steps = config.save_every_n_steps is not None
    save_training_by_steps = config.save_training_every_n_steps is not None
    if save_by_steps:
        print(f'Beginning logit-distill training on {len(datums)} examples for {config.num_epochs} epoch(s) (saving every {config.save_every_n_steps} steps)...')
    else:
        print(f'Beginning logit-distill training on {len(datums)} examples for {config.num_epochs} epochs...')

    global_step = 0
    random.seed(42)

    for epoch in range(1, config.num_epochs + 1):
        if shuffle:
            random.shuffle(datums)
        print(f"\n=== Epoch {epoch}/{config.num_epochs} ===")

        epoch_losses: List[float] = []
        batch_datums: List[tinker.Datum] = []

        pbar = tqdm(datums, desc=f"Training epoch {epoch}/{config.num_epochs}")
        for datum in pbar:
            batch_datums.append(datum)

            if len(batch_datums) >= config.batch_size:
                fwdbwd_future = training_client.forward_backward(batch_datums, "cross_entropy")
                optim_future = training_client.optim_step(tinker.AdamParams(learning_rate=config.lr))
                loss = _compute_mean_distill_loss(fwdbwd_future.result(), batch_datums)
                optim_future.result()

                all_losses.append(loss)
                epoch_losses.append(loss)
                batch_datums = []
                global_step += 1
                pbar.set_postfix({"loss": f"{loss:.4f}", "step": global_step})

                if save_by_steps and global_step % config.save_every_n_steps == 0:
                    sampling_path = training_client.save_weights_for_sampler(name=f"{run_name}_step_{global_step}").result().path
                    sampling_paths.append(sampling_path)
                    print(f"Saved sampling checkpoint (step {global_step}): {sampling_path}")

                if save_training_by_steps and global_step % config.save_training_every_n_steps == 0:
                    training_path = training_client.save_state(name=f"{run_name}_step_{global_step}").result().path
                    training_paths.append(training_path)
                    print(f"Saved training checkpoint (step {global_step}): {training_path}")

        if batch_datums:
            fwdbwd_future = training_client.forward_backward(batch_datums, "cross_entropy")
            optim_future = training_client.optim_step(tinker.AdamParams(learning_rate=config.lr))
            loss = _compute_mean_distill_loss(fwdbwd_future.result(), batch_datums)
            optim_future.result()
            all_losses.append(loss)
            epoch_losses.append(loss)
            global_step += 1

            if save_by_steps and global_step % config.save_every_n_steps == 0:
                sampling_path = training_client.save_weights_for_sampler(name=f"{run_name}_step_{global_step}").result().path
                sampling_paths.append(sampling_path)
                print(f"Saved sampling checkpoint (step {global_step}): {sampling_path}")

            if save_training_by_steps and global_step % config.save_training_every_n_steps == 0:
                training_path = training_client.save_state(name=f"{run_name}_step_{global_step}").result().path
                training_paths.append(training_path)
                print(f"Saved training checkpoint (step {global_step}): {training_path}")

        epoch_avg = sum(epoch_losses) / len(epoch_losses) if epoch_losses else 0.0
        print(f"Epoch {epoch} average loss: {epoch_avg:.4f}")

        if not save_by_steps and (epoch % config.save_sampling_step == 0 or epoch == config.num_epochs):
            sampling_path = training_client.save_weights_for_sampler(name=f"{run_name}_epoch_{epoch}").result().path
            sampling_paths.append(sampling_path)
            print(f"Saved sampling checkpoint: {sampling_path}")

        if not save_training_by_steps and config.save_training_step > 0:
            if epoch % config.save_training_step == 0 or epoch == config.num_epochs:
                training_path = training_client.save_state(name=f"{run_name}_epoch_{epoch}").result().path
                training_paths.append(training_path)
                print(f"Saved training checkpoint: {training_path}")

    if save_by_steps and (global_step % config.save_every_n_steps != 0):
        sampling_path = training_client.save_weights_for_sampler(name=f"{run_name}_step_{global_step}").result().path
        sampling_paths.append(sampling_path)
        print(f"Saved final sampling checkpoint (step {global_step}): {sampling_path}")

    if save_training_by_steps and (global_step % config.save_training_every_n_steps != 0):
        training_path = training_client.save_state(name=f"{run_name}_step_{global_step}").result().path
        training_paths.append(training_path)
        print(f"Saved final training checkpoint (step {global_step}): {training_path}")

    return {
        "losses": all_losses,
        "num_steps": len(all_losses),
        "avg_loss": sum(all_losses) / len(all_losses) if all_losses else 0.0,
        "sampling_paths": sampling_paths,
        "training_paths": training_paths,
        "training_data": data_to_write,
    }


################
# RL Training  #
################

def rl_train(
    training_client: tinker.TrainingClient,
    sampling_client: tinker.SamplingClient,
    dataset: List,
    format_fn: Callable[[any], List[Dict[str, str]]],
    value_fn: Callable[[str, any], float],
    config: GenerateConfig = None,
    learning_rate: float = 1e-5,
    batch_size: Optional[int] = None,
    save_step: int = 1,
    run_name: str = "rl_run",
    service_client: Optional[tinker.ServiceClient] = None,
    add_generation_prompt: bool = True,
    normalize_advantages_by_length: bool = False,
    center_rewards: bool = True,
) -> Dict:
    """
    RL training using GRPO-style importance sampling with reward centering.

    For each input, samples multiple completions, computes rewards via value_fn,
    centers rewards to get advantages, and trains using importance sampling.

    Set center_rewards=False to skip the group-mean subtraction so groups with
    uniformly correct/incorrect answers still drive a gradient (raw REINFORCE).

    Args:
        training_client: Tinker TrainingClient for training
        sampling_client: Tinker SamplingClient for generating completions
        dataset: List of data items (e.g., olympiad problems with ground truth answers)
        format_fn: Function that converts a data item into a list of messages in chat format
        value_fn: Function that takes (sampling_client, completion_text, data_item) and returns a reward
        config: GenerateConfig with temperature, max_tokens, num_samples, etc.
        learning_rate: Learning rate for Adam optimizer
        batch_size: Number of datums per gradient update. If None, updates on all datums at once.
        save_step: Save checkpoint every N batches
        run_name: Name prefix for saved checkpoints
        service_client: Optional ServiceClient for reloading sampling client with updated weights
        add_generation_prompt: Whether to add generation prompt for chat format
        normalize_advantages_by_length: If True, divide advantages by the number of completion tokens
            so that each datum contributes equally to the gradient regardless of sequence length.

    Returns:
        Dictionary with rewards, avg_reward, num_datums, sampling_paths, and optim_metrics
    """
    if config is None:
        config = GenerateConfig()

    print(f"RL Training (GRPO): lr={learning_rate}, group_size={config.num_samples}, dataset_size={len(dataset)}")

    tokenizer = training_client.get_tokenizer()
    sampling_params = tinker.SamplingParams(max_tokens=config.max_tokens, temperature=config.temperature)
    adam_params = tinker.AdamParams(learning_rate=learning_rate, beta1=0.9, beta2=0.95, eps=1e-8)

    all_rewards = []
    sampling_paths = []

    # Tokenize all prompts and kick off sampling futures
    futures = []
    prompts = []
    data_items = []

    for data_item in dataset:
        messages = format_fn(data_item)

        input_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )

        data_item['input_text'] = input_text

        prompt_ids = tokenizer.encode(input_text, add_special_tokens=False)
        model_input = tinker.ModelInput.from_ints(prompt_ids)
        prompts.append(model_input)
        data_items.append(data_item)
        futures.append(sampling_client.sample(prompt=model_input, num_samples=config.num_samples, sampling_params=sampling_params))

    # Process results and build datums
    datums = []

    # ground truth rewards for tracking progress
    gt_rewards = []
    def gt_reward_fn(sampling_client, completion: str, data_item) -> float:
        if 'input_output' in data_item:
            return None
        predicted = extract_xml_tag(completion, 'answer')
        if predicted is not None:
            predicted = predicted.strip()
        expected = data_item['answer'].strip()
        return 1.0 if predicted == expected else 0.0

    for prompt, data_item, future in tqdm(zip(prompts, data_items, futures), total=len(futures), desc="Sampling & scoring"):
        sample_result = future.result()

        rewards_G = []
        sampled_tokens_G = []
        logprobs_G = []
        for seq in sample_result.sequences:
            completion_text = tokenizer.decode(seq.tokens)
            reward = value_fn(sampling_client, completion_text, data_item)
            rewards_G.append(reward)
            sampled_tokens_G.append(seq.tokens)
            logprobs_G.append(seq.logprobs)

            # ground truth reward for tracking progress
            try:
                gt_reward = gt_reward_fn(sampling_client, completion_text, data_item)
                if gt_reward is not None:
                    gt_rewards.append(gt_reward)
            except Exception as e:
                pass

        # Center rewards to get advantages (GRPO-style)
        mean_reward = sum(rewards_G) / len(rewards_G)
        if center_rewards:
            advantages_G = [r - mean_reward for r in rewards_G]
        else:
            advantages_G = list(rewards_G)
        all_rewards.append(mean_reward)

        # Skip if all advantages are zero (no learning signal)
        if all(adv == 0.0 for adv in advantages_G):
            continue

        # Build datums for each sample
        ob_len = prompt.length - 1
        for tokens, logprobs, advantage in zip(sampled_tokens_G, logprobs_G, advantages_G):
            model_input = prompt.append(tinker.EncodedTextChunk(tokens=tokens[:-1]))
            target_tokens = [0] * ob_len + list(tokens)
            padded_logprobs = [0.0] * ob_len + list(logprobs)
            num_completion_tokens = model_input.length - ob_len
            if normalize_advantages_by_length and num_completion_tokens > 0:
                token_advantage = advantage / num_completion_tokens
            else:
                token_advantage = advantage
            padded_advantages = [0.0] * ob_len + [token_advantage] * num_completion_tokens

            datum = tinker.Datum(
                model_input=model_input,
                loss_fn_inputs={
                    "target_tokens": tinker.TensorData.from_torch(torch.tensor(target_tokens)),
                    "logprobs": tinker.TensorData.from_torch(torch.tensor(padded_logprobs)),
                    "advantages": tinker.TensorData.from_torch(torch.tensor(padded_advantages)),
                },
            )
            datums.append(datum)
    if len(gt_rewards) > 0:
        print(f"Ground truth rewards (only olympiads): {sum(gt_rewards) / len(gt_rewards)}, n = {len(gt_rewards)}")
    else:
        print("No ground truth rewards")

    # Training step(s)
    print(f"Training on {len(datums)} datums...")

    if batch_size is None or batch_size >= len(datums):
        fwdbwd_future = training_client.forward_backward(datums, loss_fn="importance_sampling")
        optim_future = training_client.optim_step(adam_params)
        fwdbwd_future.result()
        optim_result = optim_future.result()
        num_batches = 1
    else:
        num_batches = (len(datums) + batch_size - 1) // batch_size
        optim_result = None

        for batch_idx in tqdm(range(0, len(datums), batch_size), desc="Training batches"):
            batch_datums = datums[batch_idx:batch_idx + batch_size]
            fwdbwd_future = training_client.forward_backward(batch_datums, loss_fn="importance_sampling")
            optim_future = training_client.optim_step(adam_params)
            fwdbwd_future.result()
            optim_result = optim_future.result()

    # Save checkpoint
    sampling_path = training_client.save_weights_for_sampler(name=f"{run_name}_final").result().path
    sampling_paths.append(sampling_path)
    print(f"Saved checkpoint: {sampling_path}, trained in {num_batches} batch(es)")

    avg_reward = sum(all_rewards) / len(all_rewards) if all_rewards else 0.0
    print(f"Average reward: {avg_reward:.4f}")

    return {
        "rewards": all_rewards,
        "avg_reward": avg_reward,
        "num_datums": len(datums),
        "sampling_paths": sampling_paths,
        "optim_metrics": optim_result.metrics if optim_result and optim_result.metrics else {},
    }