# Copyright 2026 Aevyra AI
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Layer 2 quantization engine — drives llm-compressor to produce a
quantized checkpoint that vLLM can load directly.

Install the optional extra first:
    pip install "aevyra-forge[quant]"

Entry point
-----------
    from aevyra_forge.quantize import quantize

    checkpoint_path = quantize(
        model="Qwen/Qwen3-1.5B",
        target=QuantRecipe(method="int4_awq", kv_cache_quant="none"),
        calibration_jsonl=Path("my_workload.jsonl"),
        cache_dir=Path(".forge/quant_cache"),
    )
    # → Path(".forge/quant_cache/<model_hash>/<recipe_hash>/")

The cache key is a hash of (model_id, QuantRecipe fields) so re-running the
same recipe skips calibration entirely.

Calibration data
----------------
``calibration_jsonl`` should be a JSONL file where each line has a ``"prompt"``
field (the text to use as a calibration sample).  This is exactly the format
produced by ``workload.to_calibration_jsonl()``.  If ``None``, llm-compressor
falls back to 512 samples from WikiText-2 (not recommended — use your workload).

Supported methods (v0.2)
------------------------
int4_awq        W4A16, llm-compressor AWQ — T4 / A100 / H100
int8            W8A8 INT8, llm-compressor SmoothQuant — all GPUs
fp8_e4m3        W8A8 FP8 E4M3 static, llm-compressor — H100 / H200 / MI300X only
fp8_e4m3_dynamic  W8A8 FP8 dynamic (calibration-free) — H100+ only
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aevyra_forge.recipe import QuantRecipe

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Calibration progress — PyTorch forward hooks, no log parsing
# ---------------------------------------------------------------------------

import contextlib
import sys
import threading


def _count_linear_from_config(model_id: str) -> int | None:
    """Estimate the number of Linear layers to be quantized from HF config.json.

    Avoids loading model weights just to count modules. Returns None if the
    config is unavailable or the architecture is unrecognised.
    """
    try:
        from transformers import AutoConfig  # type: ignore[import-untyped]

        cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)  # nosec B615 — user-supplied model ID; revision pinning not applicable
    except Exception:
        return None

    n = getattr(cfg, "num_hidden_layers", None)
    if n is None:
        return None

    # Standard decoder-only transformer: per layer we have
    #   q_proj, k_proj, v_proj, o_proj  (attention)
    #   gate_proj, up_proj, down_proj   (MLP, SwiGLU/GeGLU)
    # Plus a single lm_head which we skip (in the ignore list).
    # GQA models (num_key_value_heads < num_attention_heads) still have 4
    # separate projection matrices.
    attn_projs = 4  # q, k, v, o
    mlp_projs = 3  # gate, up, down  (SwiGLU default; 2 for plain MLP)
    # Fall back to 2 if the config suggests a non-gated MLP
    if not getattr(cfg, "hidden_act", "silu") in ("silu", "gelu_fast", "gelu_pytorch_tanh"):
        mlp_projs = 2
    return n * (attn_projs + mlp_projs)


@contextlib.contextmanager
def _calibration_progress(hf_model, num_layers: int):
    """Attach forward hooks to every target Linear module and show a tqdm bar.

    Each hook fires the first time its module's forward() is called during
    the oneshot() calibration pass — no log parsing, no timers, no fragile
    string matching.  Works regardless of llmcompressor internals.

    The bar is written to stdout so redirect_stderr doesn't affect it.
    """
    import torch.nn as nn

    try:
        from tqdm.auto import tqdm  # type: ignore[import-untyped]
    except ImportError:
        yield
        return

    bar = tqdm(
        total=num_layers,
        desc="  Calibrating",
        unit="layer",
        dynamic_ncols=True,
        file=sys.stdout,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} layers [{elapsed}<{remaining}]",
    )

    _lock = threading.Lock()
    _seen: set[int] = set()
    _hooks: list = []

    def _make_hook(name: str):
        short = name.split(".")[-1]  # e.g. "k_proj"

        def _hook(module, _input, _output):
            mid = id(module)
            with _lock:
                if mid not in _seen:
                    _seen.add(mid)
                    bar.set_postfix_str(short)
                    bar.update(1)

        return _hook

    for name, module in hf_model.named_modules():
        if isinstance(module, nn.Linear) and "lm_head" not in name:
            _hooks.append(module.register_forward_hook(_make_hook(name)))

    try:
        yield bar
    finally:
        for h in _hooks:
            h.remove()
        bar.close()


def _silence_llmcompressor():
    """Suppress llmcompressor's raw stderr output during oneshot().

    Redirects stderr to /dev/null to catch tqdm bars and any direct writes
    llmcompressor makes outside of Python's logging system.
    Our progress bar writes to stdout so it is unaffected.
    """

    @contextlib.contextmanager
    def _ctx():
        import os

        with open(os.devnull, "w") as _null:
            with contextlib.redirect_stderr(_null):
                yield

    return _ctx()


def _cap_samples(prompts: list[str], requested: int) -> int:
    """Return min(requested, len(prompts)) and warn if capped."""
    actual = len(prompts)
    if actual < requested:
        logger.warning(
            "Calibration dataset has %d prompts but %d were requested — "
            "using all %d available samples. "
            "Add more prompts to your JSONL for better calibration.",
            actual,
            requested,
            actual,
        )
    return min(requested, actual)


def _silence_llmcompressor():
    """Context manager: suppress llmcompressor's raw stderr output during oneshot.

    ``_attach_progress`` already routes all llmcompressor log records to our
    ``_QuantProgressHandler`` with ``propagate=False``, so they never reach
    any console handler.  This context manager only needs to silence the raw
    stderr writes that llmcompressor makes directly (e.g. its own tqdm bars)
    without going through Python's logging system.

    We do NOT use ``logging.disable()`` here — that would also block records
    from reaching our own handler, breaking the layer progress bar.
    """
    import contextlib
    import os

    @contextlib.contextmanager
    def _ctx():
        with open(os.devnull, "w") as _null:
            with contextlib.redirect_stderr(_null):
                yield

    return _ctx()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def quantize(
    model: str,
    target: "QuantRecipe",
    calibration_jsonl: Path | None,
    cache_dir: Path,
    num_samples: int = 512,
    max_seq_len: int = 512,
    num_gpus: int | None = None,
) -> Path:
    """Quantize *model* to *target* and return the local checkpoint path.

    If the cache already holds this (model, target) pair, the existing
    checkpoint is returned immediately — no re-quantization.

    Parameters
    ----------
    model:
        HF model ID or local path (e.g. ``"Qwen/Qwen3-1.5B"``).
    target:
        The QuantRecipe describing the desired quantization method and
        KV-cache precision.
    calibration_jsonl:
        JSONL file with ``{"prompt": "..."}`` lines used as calibration data.
        Pass ``None`` to fall back to WikiText-2 (not recommended).
    cache_dir:
        Root directory for quantized checkpoints.
        Structure: ``<cache_dir>/<model_hash>/<recipe_hash>/``
    num_samples:
        Number of calibration samples to use (default 512).
    max_seq_len:
        Maximum token length per calibration sample (default 2048).
    num_gpus:
        Number of GPUs to use for calibration.  ``None`` = auto-detect.

    Returns
    -------
    Path
        Directory containing the quantized model (loadable by vLLM via
        ``--model <path>``).
    """
    checkpoint = _checkpoint_path(model, target, cache_dir)

    if _is_cached(checkpoint):
        logger.info("quant │  cache hit  → %s", checkpoint)
        return checkpoint

    logger.info("quant │  quantizing %s → %s  (method=%s)", model, checkpoint, target.method)
    checkpoint.mkdir(parents=True, exist_ok=True)

    try:
        _run_quantization(
            model=model,
            target=target,
            calibration_jsonl=calibration_jsonl,
            output_dir=checkpoint,
            num_samples=num_samples,
            max_seq_len=max_seq_len,
            num_gpus=num_gpus,
        )
    except Exception:
        # Clean up partial output so the cache sentinel isn't written
        import shutil

        if checkpoint.exists():
            shutil.rmtree(checkpoint, ignore_errors=True)
        raise

    _write_sentinel(checkpoint, model, target)
    logger.info("quant │  done  → %s", checkpoint)
    return checkpoint


def _quantize_worker(queue: "Any", kwargs: dict) -> None:
    """Top-level worker for quantize_subprocess.

    Must be a module-level function so multiprocessing spawn can pickle it.
    """
    try:
        path = quantize(**kwargs)
        queue.put(("ok", str(path)))
    except Exception as exc:
        import traceback

        queue.put(("err", f"{exc}\n{traceback.format_exc()}"))


def quantize_subprocess(
    model: str,
    target: "QuantRecipe",
    calibration_jsonl: "Path | None",
    cache_dir: "Path",
    num_samples: int = 512,
    max_seq_len: int = 512,
    num_gpus: "int | None" = None,
) -> "Path":
    """Run :func:`quantize` in a fresh spawned subprocess.

    Each calibration method (int4_awq, int8, fp8) mutates llmcompressor's
    global session state — registering custom layer classes like
    ``CompressedLinear`` that persist for the lifetime of the Python process.
    If a second method is calibrated in the same process after int4_awq, the
    model loader returns ``CompressedLinear`` layers instead of ``Linear``,
    causing SmoothQuant / GPTQ to fail.

    Running each calibration in a spawned subprocess gives it a clean Python
    process with no inherited llmcompressor state.
    """
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    q: "mp.Queue[tuple[str, str]]" = ctx.Queue()
    kwargs = dict(
        model=model,
        target=target,
        calibration_jsonl=calibration_jsonl,
        cache_dir=cache_dir,
        num_samples=num_samples,
        max_seq_len=max_seq_len,
        num_gpus=num_gpus,
    )
    proc = ctx.Process(target=_quantize_worker, args=(q, kwargs))
    proc.start()
    proc.join()

    if proc.exitcode != 0 and q.empty():
        raise RuntimeError(
            f"Quantization subprocess exited with code {proc.exitcode} "
            "and no result — likely killed by OOM or signal."
        )

    status, value = q.get()
    if status == "err":
        raise RuntimeError(value)
    return Path(value)


def load_calibration_data(
    calibration_jsonl: Path | None,
    num_samples: int = 512,
    fallback_dataset: str = "wikitext",
    fallback_subset: str = "wikitext-2-raw-v1",
) -> list[str]:
    """Load calibration prompts from a JSONL file or a HuggingFace dataset.

    Each line in the JSONL must have a ``"prompt"`` key.  Lines without it
    are skipped silently.

    Parameters
    ----------
    calibration_jsonl:
        Path to the JSONL file, or ``None`` to use the fallback dataset.
    num_samples:
        Maximum number of prompts to return.
    fallback_dataset, fallback_subset:
        HuggingFace dataset to use when ``calibration_jsonl`` is ``None``.
    """
    if calibration_jsonl is not None and calibration_jsonl.exists():
        prompts: list[str] = []
        with calibration_jsonl.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    prompt = obj.get("prompt") or obj.get("text") or obj.get("input", "")
                    if prompt:
                        prompts.append(prompt)
                except json.JSONDecodeError:
                    continue
                if len(prompts) >= num_samples:
                    break
        if prompts:
            logger.info(
                "quant │  loaded %d calibration samples from %s",
                len(prompts),
                calibration_jsonl,
            )
            return prompts[:num_samples]
        logger.warning(
            "quant │  %s has no usable prompts — falling back to %s",
            calibration_jsonl,
            fallback_dataset,
        )

    logger.info(
        "quant │  using %s/%s for calibration (workload JSONL preferred)",
        fallback_dataset,
        fallback_subset,
    )
    try:
        from datasets import load_dataset  # type: ignore[import-untyped]

        ds = load_dataset(fallback_dataset, fallback_subset, split="train", streaming=True)  # nosec B615 — fallback dataset is a well-known public corpus; revision pinning not applicable
        texts: list[str] = []
        for row in ds:
            text = row.get("text", "")  # type: ignore[union-attr]
            if text and len(text) > 50:
                texts.append(text)
            if len(texts) >= num_samples:
                break
        return texts
    except Exception as exc:
        raise RuntimeError(
            f"Could not load fallback calibration dataset '{fallback_dataset}/{fallback_subset}': {exc}\n"
            "Provide a calibration_jsonl or install `datasets`: pip install datasets"
        ) from exc


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _model_hash(model: str) -> str:
    return hashlib.sha256(model.encode()).hexdigest()[:12]


def _recipe_hash(target: "QuantRecipe") -> str:
    import dataclasses

    d = dataclasses.asdict(target)
    blob = json.dumps(d, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def _checkpoint_path(model: str, target: "QuantRecipe", cache_dir: Path) -> Path:
    return cache_dir / _model_hash(model) / _recipe_hash(target)


def _sentinel_path(checkpoint: Path) -> Path:
    return checkpoint / ".forge_quant_complete"


def _is_cached(checkpoint: Path) -> bool:
    return _sentinel_path(checkpoint).exists()


def _write_sentinel(checkpoint: Path, model: str, target: "QuantRecipe") -> None:
    import dataclasses
    import time

    sentinel = _sentinel_path(checkpoint)
    sentinel.write_text(
        json.dumps(
            {
                "model": model,
                "quant": dataclasses.asdict(target),
                "completed_at": time.time(),
            },
            indent=2,
        )
    )


def _run_quantization(
    model: str,
    target: "QuantRecipe",
    calibration_jsonl: Path | None,
    output_dir: Path,
    num_samples: int,
    max_seq_len: int,
    num_gpus: int | None,
) -> None:
    """Dispatch to the right llm-compressor recipe based on target.method."""
    method = target.method

    if method == "int4_awq":
        _quantize_int4_awq(
            model=model,
            calibration_jsonl=calibration_jsonl,
            output_dir=output_dir,
            num_samples=num_samples,
            max_seq_len=max_seq_len,
            num_gpus=num_gpus,
        )
    elif method == "int8":
        _quantize_int8(
            model=model,
            calibration_jsonl=calibration_jsonl,
            output_dir=output_dir,
            num_samples=num_samples,
            max_seq_len=max_seq_len,
            num_gpus=num_gpus,
        )
    elif method in ("fp8_e4m3", "fp8_e4m3_dynamic"):
        _quantize_fp8(
            model=model,
            dynamic=(method == "fp8_e4m3_dynamic"),
            calibration_jsonl=calibration_jsonl,
            output_dir=output_dir,
            num_samples=num_samples,
            max_seq_len=max_seq_len,
            num_gpus=num_gpus,
        )
    else:
        raise ValueError(
            f"Unsupported quantization method: {method!r}. "
            f"Supported: int4_awq, int8, fp8_e4m3, fp8_e4m3_dynamic."
        )


def _load_model_and_tokenizer(model: str, num_gpus: int | None):
    """Load HF model + tokenizer with sensible defaults for calibration."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]
        import torch
    except ImportError as exc:
        raise ImportError(
            "Layer 2 quantization requires: pip install 'aevyra-forge[quant]'"
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)  # nosec B615 — user-supplied model ID

    device_map: str | dict = "auto"
    if num_gpus == 1:
        device_map = "cuda:0"

    hf_model = AutoModelForCausalLM.from_pretrained(  # nosec B615 — user-supplied model ID
        model,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
        trust_remote_code=True,
    )
    return hf_model, tokenizer


def _make_calibration_loader(
    prompts: list[str],
    tokenizer,
    num_samples: int,
    max_seq_len: int,
):
    """Build a HuggingFace Dataset of tokenized calibration samples for llm-compressor.

    llmcompressor >= 0.4 requires a datasets.Dataset (not a plain list) because
    it calls dataset.column_names internally.  We tokenize here so the caller
    doesn't need to pass a tokenizer to oneshot separately.
    """
    from datasets import Dataset  # type: ignore[import-untyped]

    input_ids_list = []
    attention_mask_list = []
    for prompt in prompts[:num_samples]:
        enc = tokenizer(
            prompt,
            max_length=max_seq_len,
            truncation=True,
            padding=False,
        )
        input_ids_list.append(enc["input_ids"])
        attention_mask_list.append(enc["attention_mask"])

    return Dataset.from_dict({"input_ids": input_ids_list, "attention_mask": attention_mask_list})


def _quantize_int4_awq(
    model: str,
    calibration_jsonl: Path | None,
    output_dir: Path,
    num_samples: int,
    max_seq_len: int,
    num_gpus: int | None,
) -> None:
    """INT4 W4A16 via llm-compressor (AWQ-style per-channel weight quantization).

    This is Forge's primary T4 recipe — halves weight memory, 1.3–1.8x
    throughput gain on memory-bandwidth-bound GPUs.
    """
    try:
        from llmcompressor import oneshot  # type: ignore[import-untyped]
        from llmcompressor.modifiers.quantization import GPTQModifier  # type: ignore[import-untyped]
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]
    except ImportError as exc:
        # torchvision operator errors surface as ImportError via transformers.
        # Check for the common Colab torch/torchvision mismatch first.
        if "torchvision" in str(exc) or "nms" in str(exc):
            raise ImportError(
                "torch/torchvision version mismatch. "
                "Text quantization does not need torchvision — fix with:\n"
                "  pip uninstall -y torchvision\n"
                "Then restart the runtime and re-run."
            ) from exc
        raise ImportError(
            f"INT4 quantization import failed: {exc}\n"
            "Ensure dependencies are installed: pip install 'aevyra-forge[quant]'"
        ) from exc

    prompts = load_calibration_data(calibration_jsonl, num_samples)
    num_samples = _cap_samples(prompts, num_samples)
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)  # nosec B615 — user-supplied model ID

    # Estimate layer count from HF config before loading weights — fast, no GPU needed
    num_linear = _count_linear_from_config(model)

    hf_model = AutoModelForCausalLM.from_pretrained(  # nosec B615 — user-supplied model ID
        model,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True,
    )

    # Exact count now that we have the model (config estimate may differ for custom archs)
    import torch
    import torch.nn as nn

    num_linear = sum(
        1
        for name, m in hf_model.named_modules()
        if isinstance(m, nn.Linear) and "lm_head" not in name
    )

    recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])

    print(f"\n  Starting INT4 AWQ calibration")
    print(f"  ├─ {num_linear} Linear layers to quantize")
    print(f"  ├─ {len(prompts)} calibration prompts")
    print(f"  ├─ Per layer: propagate activations → compute W4A16 scale factors → compress")
    print(f"  └─ Estimated time: ~{max(1, int(num_linear * 1.5 / 60))} min on T4\n")

    seq_len_schedule = [max_seq_len, 256, 128]
    last_exc: Exception | None = None
    for seq_len in seq_len_schedule:
        if seq_len < max_seq_len:
            print(f"  ↺  Retrying with max_seq_len={seq_len} to reduce GPU memory pressure...")
        samples = _make_calibration_loader(prompts, tokenizer, num_samples, seq_len)
        try:
            with _calibration_progress(hf_model, num_linear), _silence_llmcompressor():
                oneshot(
                    model=hf_model,
                    dataset=samples,
                    recipe=recipe,
                    output_dir=str(output_dir),
                    save_compressed=True,
                )
            break  # success
        except (torch.cuda.OutOfMemoryError, TypeError, RuntimeError) as exc:
            last_exc = exc
            torch.cuda.empty_cache()
            logger.debug("INT4 calibration attempt failed (seq_len=%d): %s", seq_len, exc)
            # Modifier state errors mean the model was partially mutated in-place —
            # retrying with a smaller seq_len won't fix it, bail immediately.
            if "already been initialized" in str(exc):
                break
    else:
        raise RuntimeError(
            f"INT4 calibration failed on all sequence length attempts {seq_len_schedule}. "
            f"Last error: {last_exc}\n"
            "Consider using a smaller model or a GPU with more VRAM."
        ) from last_exc

    tokenizer.save_pretrained(str(output_dir))
    logger.info("quant │  INT4 AWQ checkpoint saved to %s", output_dir)

    # Explicitly free the calibration model from GPU before returning so vLLM
    # can start with a clean VRAM budget, and reset llmcompressor session state
    # so subsequent calibrations don't inherit CompressedLinear layer mappings.
    import gc

    del hf_model
    gc.collect()
    torch.cuda.empty_cache()
    try:
        from llmcompressor import active_session  # type: ignore[import-untyped]

        active_session().reset()
    except Exception:
        pass


def _quantize_int8(
    model: str,
    calibration_jsonl: Path | None,
    output_dir: Path,
    num_samples: int,
    max_seq_len: int,
    num_gpus: int | None,
) -> None:
    """INT8 W8A8 via llm-compressor SmoothQuant.

    Smaller throughput gain than INT4 (~1.1–1.3x) but closer to BF16
    quality.  Works on all GPUs.
    """
    try:
        from llmcompressor import oneshot  # type: ignore[import-untyped]
        from llmcompressor.modifiers.quantization import GPTQModifier  # type: ignore[import-untyped]
        from llmcompressor.modifiers.smoothquant import SmoothQuantModifier  # type: ignore[import-untyped]
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            f"INT8 quantization import failed: {exc}\n"
            "Ensure dependencies are installed: pip install 'aevyra-forge[quant]'"
        ) from exc

    prompts = load_calibration_data(calibration_jsonl, num_samples)
    num_samples = _cap_samples(prompts, num_samples)
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)  # nosec B615 — user-supplied model ID

    hf_model = AutoModelForCausalLM.from_pretrained(  # nosec B615 — user-supplied model ID
        model,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True,
    )

    import torch
    import torch.nn as nn

    num_linear = sum(
        1
        for name, m in hf_model.named_modules()
        if isinstance(m, nn.Linear) and "lm_head" not in name
    )
    recipe = [
        SmoothQuantModifier(smoothing_strength=0.8),
        GPTQModifier(targets="Linear", scheme="W8A8", ignore=["lm_head"]),
    ]

    print(f"\n  Starting INT8 SmoothQuant calibration")
    print(f"  ├─ {num_linear} Linear layers to quantize")
    print(f"  ├─ {len(prompts)} calibration prompts")
    print(f"  ├─ Per layer: smooth activations → compute W8A8 scale factors → compress")
    print(f"  └─ Estimated time: ~{max(1, int(num_linear * 1.0 / 60))} min on T4\n")

    seq_len_schedule = [max_seq_len, 256, 128]
    last_exc: Exception | None = None
    for seq_len in seq_len_schedule:
        if seq_len < max_seq_len:
            print(f"  ↺  Retrying with max_seq_len={seq_len} to reduce GPU memory pressure...")
        samples = _make_calibration_loader(prompts, tokenizer, num_samples, seq_len)
        try:
            with _calibration_progress(hf_model, num_linear), _silence_llmcompressor():
                oneshot(
                    model=hf_model,
                    dataset=samples,
                    recipe=recipe,
                    output_dir=str(output_dir),
                    save_compressed=True,
                )
            break
        except (torch.cuda.OutOfMemoryError, TypeError, RuntimeError) as exc:
            last_exc = exc
            torch.cuda.empty_cache()
            logger.debug("INT8 calibration attempt failed (seq_len=%d): %s", seq_len, exc)
            if "already been initialized" in str(exc):
                break
    else:
        raise RuntimeError(
            f"INT8 calibration failed on all sequence length attempts {seq_len_schedule}. "
            f"Last error: {last_exc}"
        ) from last_exc

    tokenizer.save_pretrained(str(output_dir))
    logger.info("quant │  INT8 checkpoint saved to %s", output_dir)

    import gc

    del hf_model
    gc.collect()
    torch.cuda.empty_cache()
    try:
        from llmcompressor import active_session  # type: ignore[import-untyped]

        active_session().reset()
    except Exception:
        pass


def _quantize_fp8(
    model: str,
    dynamic: bool,
    calibration_jsonl: Path | None,
    output_dir: Path,
    num_samples: int,
    max_seq_len: int,
    num_gpus: int | None,
) -> None:
    """FP8 E4M3 static or dynamic via llm-compressor.

    Requires H100 / H200 / MI300X (SM ≥ 8.9 or AMD CDNA3).
    Dynamic mode is calibration-free (~30s); static mode uses calibration
    data for scale factors.
    """
    try:
        from llmcompressor import oneshot  # type: ignore[import-untyped]
        from llmcompressor.modifiers.quantization import QuantizationModifier  # type: ignore[import-untyped]
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            f"FP8 quantization import failed: {exc}\n"
            "Ensure dependencies are installed: pip install 'aevyra-forge[quant]'"
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)  # nosec B615 — user-supplied model ID

    hf_model = AutoModelForCausalLM.from_pretrained(  # nosec B615 — user-supplied model ID
        model,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True,
    )

    scheme = "FP8_DYNAMIC" if dynamic else "FP8"
    import torch.nn as nn

    num_linear = sum(
        1
        for name, m in hf_model.named_modules()
        if isinstance(m, nn.Linear) and "lm_head" not in name
    )

    if dynamic:
        print(f"\n  Starting FP8 dynamic quantization")
        print(f"  ├─ {num_linear} Linear layers to quantize")
        print(f"  ├─ Calibration-free — scale factors computed from weight statistics only")
        print(f"  └─ Estimated time: ~1 min\n")
        recipe = QuantizationModifier(targets="Linear", scheme=scheme, ignore=["lm_head"])
        with _calibration_progress(hf_model, num_linear), _silence_llmcompressor():
            oneshot(
                model=hf_model,
                recipe=recipe,
                output_dir=str(output_dir),
                save_compressed=True,
            )
    else:
        prompts = load_calibration_data(calibration_jsonl, num_samples)
        num_samples = _cap_samples(prompts, num_samples)
        samples = _make_calibration_loader(prompts, tokenizer, num_samples, max_seq_len)
        recipe = QuantizationModifier(targets="Linear", scheme=scheme, ignore=["lm_head"])
        print(f"\n  Starting FP8 static calibration")
        print(f"  ├─ {num_linear} Linear layers to quantize")
        print(f"  ├─ {len(prompts)} calibration prompts")
        print(f"  ├─ Per layer: propagate activations → compute FP8 scale factors → compress")
        print(f"  └─ Estimated time: ~{max(1, int(num_linear * 0.5 / 60))} min on H100\n")
        with _calibration_progress(hf_model, num_linear), _silence_llmcompressor():
            oneshot(
                model=hf_model,
                dataset=samples,
                recipe=recipe,
                output_dir=str(output_dir),
                save_compressed=True,
            )

    tokenizer.save_pretrained(str(output_dir))
    logger.info("quant │  FP8 (%s) checkpoint saved to %s", scheme, output_dir)
