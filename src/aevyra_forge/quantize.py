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
# Public API
# ---------------------------------------------------------------------------

def quantize(
    model: str,
    target: "QuantRecipe",
    calibration_jsonl: Path | None,
    cache_dir: Path,
    num_samples: int = 512,
    max_seq_len: int = 2048,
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

        ds = load_dataset(fallback_dataset, fallback_subset, split="train", streaming=True)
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

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)

    device_map: str | dict = "auto"
    if num_gpus == 1:
        device_map = "cuda:0"

    hf_model = AutoModelForCausalLM.from_pretrained(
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

    return Dataset.from_dict(
        {"input_ids": input_ids_list, "attention_mask": attention_mask_list}
    )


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
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)

    # SparseAutoModelForCausalLM was removed in llmcompressor >= 0.4.
    # The modern API uses standard AutoModelForCausalLM directly.
    hf_model = AutoModelForCausalLM.from_pretrained(
        model,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True,
    )

    samples = _make_calibration_loader(prompts, tokenizer, num_samples, max_seq_len)

    # W4A16: 4-bit weights, 16-bit activations — compatible with vLLM's
    # AWQ kernel on any GPU (no SM requirement beyond baseline CUDA support).
    recipe = GPTQModifier(
        targets="Linear",
        scheme="W4A16",
        ignore=["lm_head"],
    )

    oneshot(
        model=hf_model,
        dataset=samples,
        recipe=recipe,
        output_dir=str(output_dir),
        save_compressed=True,
    )
    tokenizer.save_pretrained(str(output_dir))
    logger.info("quant │  INT4 AWQ checkpoint saved to %s", output_dir)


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
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)

    hf_model = AutoModelForCausalLM.from_pretrained(
        model,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True,
    )

    samples = _make_calibration_loader(prompts, tokenizer, num_samples, max_seq_len)

    recipe = [
        SmoothQuantModifier(smoothing_strength=0.8),
        GPTQModifier(targets="Linear", scheme="W8A8", ignore=["lm_head"]),
    ]

    oneshot(
        model=hf_model,
        dataset=samples,
        recipe=recipe,
        output_dir=str(output_dir),
        save_compressed=True,
    )
    tokenizer.save_pretrained(str(output_dir))
    logger.info("quant │  INT8 checkpoint saved to %s", output_dir)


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

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)

    hf_model = AutoModelForCausalLM.from_pretrained(
        model,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True,
    )

    scheme = "FP8_DYNAMIC" if dynamic else "FP8"

    if dynamic:
        recipe = QuantizationModifier(targets="Linear", scheme=scheme, ignore=["lm_head"])
        oneshot(
            model=hf_model,
            recipe=recipe,
            output_dir=str(output_dir),
            save_compressed=True,
        )
    else:
        prompts = load_calibration_data(calibration_jsonl, num_samples)
        samples = _make_calibration_loader(prompts, tokenizer, num_samples, max_seq_len)
        recipe = QuantizationModifier(targets="Linear", scheme=scheme, ignore=["lm_head"])
        oneshot(
            model=hf_model,
            dataset=samples,
            recipe=recipe,
            output_dir=str(output_dir),
            save_compressed=True,
        )

    tokenizer.save_pretrained(str(output_dir))
    logger.info("quant │  FP8 (%s) checkpoint saved to %s", scheme, output_dir)
