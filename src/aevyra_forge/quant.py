# Copyright 2026 Aevyra AI
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Layer 2 — quantization recipe selection and cost modelling.

See AGENT.md → "The three layers" and LAYER2_DESIGN.md.

This module owns:

- ``search_space``           — legal quant methods for a given hardware
- ``baseline_quant``         — the starting-point QuantRecipe (usually bf16)
- ``mutate``                 — apply a quant mutation to a Recipe
- ``estimated_quant_cost_s`` — wall-clock cost model for the orchestrator budget
- ``would_use_pre_quantized``— check HF Hub for an existing quantized checkpoint

Hardware × method availability
-------------------------------
T4  (SM 7.5): INT4 W4A16 (AWQ / GPTQ), INT8.   No FP8 (requires SM ≥ 8.9).
A10G (SM 8.6): INT4, INT8.  FP8 E4M3 NOT supported (SM < 8.9).
A100 (SM 8.0): INT4, INT8.  FP8 E4M3 NOT supported (SM < 8.9).
H100 (SM 9.0): INT4, INT8, FP8 E4M3 (hardware-native).
H200 (SM 9.0): same as H100.
MI300X (CDNA3): INT4, INT8, OCP FP8 (via ROCm).
"""

from __future__ import annotations

import logging
from typing import Any

from aevyra_forge.recipe import HardwareSpec, QuantRecipe, Recipe

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Hardware capability tables
# ---------------------------------------------------------------------------

# GPU types that support FP8 E4M3 natively (SM ≥ 8.9 or CDNA3)
_FP8_CAPABLE_GPUS: set[str] = {
    # NVIDIA Hopper / Ada Lovelace
    "H100",
    "H200",
    "H100 SXM5",
    "H100 NVL",
    "RTX 4090",
    "RTX 4080",
    "RTX 4070",
    "RTX 4060",
    "L4",
    "L40",
    "L40S",
    # AMD CDNA3
    "MI300X",
    "MI300A",
}

# Calibration-free quant methods (no data collection step)
_CALIBRATION_FREE: set[str] = {"fp8_e4m3_dynamic", "int8_dynamic"}

# Approximate INT4 calibration time per billion parameters on T4 (seconds)
_T4_INT4_CALIB_S_PER_B = 90  # ~90s per 1B params on T4 for AWQ calibration

# Typical model parameter counts by name fragment (B = billions)
_MODEL_SIZE_HINTS: dict[str, float] = {
    "1.5b": 1.5,
    "3b": 3.0,
    "4b": 4.0,
    "7b": 7.0,
    "8b": 8.0,
    "13b": 13.0,
    "14b": 14.0,
    "32b": 32.0,
    "70b": 70.0,
    "72b": 72.0,
}

# HF Hub namespaces that publish quantized models
_PRE_QUANTIZED_NAMESPACES = ["neuralmagic", "RedHatAI", "Quant-Anything"]

# Known pre-quantized model shortcuts: model_id_fragment → quant_method → hf_id
_PRE_QUANTIZED_REGISTRY: dict[str, dict[str, str]] = {
    # Qwen3 — official AWQ (4B+) and RedHatAI W4A16 for all sizes
    "Qwen/Qwen3-8B": {"int4_awq": "Qwen/Qwen3-8B-AWQ"},
    "Qwen/Qwen3-4B": {"int4_awq": "Qwen/Qwen3-4B-AWQ"},
    "Qwen/Qwen3-1.7B": {"int4_awq": "RedHatAI/Qwen3-1.7B-quantized.w4a16"},
    "Qwen/Qwen3-0.6B": {"int4_awq": "RedHatAI/Qwen3-0.6B-quantized.w4a16"},
    "Qwen/Qwen3-14B": {"int4_awq": "RedHatAI/Qwen3-14B-quantized.w4a16"},
    "Qwen/Qwen3-32B": {"int4_awq": "RedHatAI/Qwen3-32B-quantized.w4a16"},
    # Qwen2.5 — official AWQ, works with vLLM 0.6+
    "Qwen/Qwen2.5-0.5B": {"int4_awq": "Qwen/Qwen2.5-0.5B-Instruct-AWQ"},
    "Qwen/Qwen2.5-1.5B": {"int4_awq": "Qwen/Qwen2.5-1.5B-Instruct-AWQ"},
    "Qwen/Qwen2.5-1.5B-Instruct": {"int4_awq": "Qwen/Qwen2.5-1.5B-Instruct-AWQ"},
    "Qwen/Qwen2.5-7B-Instruct": {"int4_awq": "Qwen/Qwen2.5-7B-Instruct-AWQ"},
    "Qwen/Qwen2.5-14B-Instruct": {"int4_awq": "Qwen/Qwen2.5-14B-Instruct-AWQ"},
    "Qwen/Qwen2.5-32B-Instruct": {"int4_awq": "Qwen/Qwen2.5-32B-Instruct-AWQ"},
    # Llama 3.1
    "meta-llama/Llama-3.1-8B-Instruct": {
        "int4_awq": "neuralmagic/Meta-Llama-3.1-8B-Instruct-quantized.w4a16"
    },
    "meta-llama/Llama-3.1-70B-Instruct": {
        "int4_awq": "neuralmagic/Meta-Llama-3.1-70B-Instruct-quantized.w4a16"
    },
    # Mistral
    "mistralai/Mistral-7B-Instruct-v0.3": {
        "int4_awq": "neuralmagic/Mistral-7B-Instruct-v0.3-quantized.w4a16"
    },
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def search_space(hardware: HardwareSpec, model: str = "") -> dict[str, list[Any]]:
    """Return the set of legal quant choices for this hardware.

    Returns a dict mapping field names to candidate values.  The orchestrator
    agent picks from these when building quant mutations.

    T4 (SM 7.5): int4_awq, int8.  No FP8 (hardware gate).
    H100 / MI300X: additionally fp8_e4m3.
    """
    methods: list[str] = ["int4_awq", "int8"]

    gpu = hardware.gpu_type.upper()
    if any(fp8_gpu.upper() in gpu or gpu in fp8_gpu.upper() for fp8_gpu in _FP8_CAPABLE_GPUS):
        methods.append("fp8_e4m3")
        # FP8 dynamic is calibration-free — useful as a low-cost first step
        methods.append("fp8_e4m3_dynamic")

    kv_cache_options: list[str] = ["none"]
    if hardware.vendor == "amd" or any(
        fp8_gpu.upper() in gpu or gpu in fp8_gpu.upper() for fp8_gpu in _FP8_CAPABLE_GPUS
    ):
        kv_cache_options.append("fp8")
    kv_cache_options.append("int8")

    return {
        "method": methods,
        "kv_cache_quant": kv_cache_options,
    }


def baseline_quant(hardware: HardwareSpec, model: str) -> QuantRecipe:
    """Return the baseline QuantRecipe for this (hardware, model) pair.

    The baseline is always the *cheapest* option — bf16 weights with no KV
    cache quantization — so the orchestrator has a clean zero-cost baseline to
    beat before spending calibration budget.
    """
    return QuantRecipe(
        method="bf16",
        kv_cache_quant="none",
        calibration_dataset=None,
        per_layer_overrides={},
    )


def mutate(recipe: Recipe, mutation: dict[str, Any]) -> Recipe:
    """Apply a quant-layer mutation to *recipe* and return the new Recipe.

    ``mutation["changes"]`` may contain any subset of QuantRecipe fields.
    Raises ``ValueError`` for mutations that are illegal on this hardware
    (e.g. fp8 on T4).
    """
    import copy
    import dataclasses

    changes = mutation.get("changes", {})
    if not changes:
        return recipe

    current_quant = dataclasses.asdict(recipe.quant)
    new_quant_dict = {**current_quant, **changes}

    # Hardware gate — reject FP8 on SM < 8.9
    if new_quant_dict.get("method") in ("fp8_e4m3", "fp8_e4m3_dynamic"):
        space = search_space(recipe.hardware)
        if "fp8_e4m3" not in space["method"]:
            raise ValueError(
                f"fp8_e4m3 is not supported on {recipe.hardware.gpu_type} "
                f"(requires SM ≥ 8.9 / Hopper or AMD CDNA3). "
                f"Supported methods: {space['method']}"
            )

    new_quant = QuantRecipe(**new_quant_dict)
    new_recipe = copy.deepcopy(recipe)
    new_recipe.quant = new_quant
    new_recipe.parent_id = recipe.id
    new_recipe.generation = recipe.generation + 1
    import uuid

    new_recipe.id = str(uuid.uuid4())[:8]
    return new_recipe


def estimated_quant_cost_s(
    recipe: Recipe,
    target_quant: QuantRecipe,
    measured: dict[str, float] | None = None,
) -> float:
    """Estimate the wall-clock seconds needed to quantize *recipe.model* to *target_quant*.

    Used by the orchestrator to decide whether the calibration budget fits
    within the remaining wall-clock budget before escalating to Layer 2.

    Cost model (rough):
    - bf16 → bf16: 0 s (no-op)
    - Dynamic INT8/FP8: ~30 s (no calibration data needed)
    - INT4 AWQ / GPTQ calibration on T4: ~90 s per 1 B params
    - INT4 AWQ calibration on H100: ~20 s per 1 B params
    - Pre-quantized checkpoint: ~0 s (just download, already done)

    Pass ``measured`` to override individual entries with empirical timings.
    """
    if measured is None:
        measured = {}

    method = target_quant.method
    model = recipe.model.lower()

    # Already at target — no cost
    if recipe.quant.method == method and recipe.quant.kv_cache_quant == target_quant.kv_cache_quant:
        return 0.0

    # Pre-quantized shortcut — no calibration needed
    pre_q = would_use_pre_quantized(recipe.model, target_quant)
    if pre_q is not None:
        return 0.0

    # Calibration-free methods
    if method in _CALIBRATION_FREE:
        return measured.get(method, 30.0)

    # Estimate model size from name
    model_b = 7.0  # default assumption: 7B
    for frag, size in _MODEL_SIZE_HINTS.items():
        if frag in model:
            model_b = size
            break

    # Per-GPU cost scaling
    gpu = recipe.hardware.gpu_type.upper()
    if "H100" in gpu or "H200" in gpu:
        s_per_b = 20.0
    elif "A100" in gpu:
        s_per_b = 45.0
    elif "A10" in gpu or "L4" in gpu or "L40" in gpu:
        s_per_b = 60.0
    else:
        # T4 or unknown
        s_per_b = _T4_INT4_CALIB_S_PER_B

    base_cost = model_b * s_per_b
    return measured.get(method, base_cost)


def would_use_pre_quantized(model: str, target_quant: QuantRecipe) -> str | None:
    """Return a pre-quantized HF model ID if one exists, else None.

    Forge checks this before spending calibration time — if a known-good
    pre-quantized checkpoint is on HF Hub, we use it directly.

    Returns the HF model ID string (e.g. ``"Qwen/Qwen3-8B-AWQ"``) or ``None``
    if the user must self-quantize.
    """
    method = target_quant.method

    # Exact registry match
    if model in _PRE_QUANTIZED_REGISTRY:
        return _PRE_QUANTIZED_REGISTRY[model].get(method)

    # Fuzzy match — strip revision / tag suffixes
    base = model.split(":")[0].strip()
    if base in _PRE_QUANTIZED_REGISTRY:
        return _PRE_QUANTIZED_REGISTRY[base].get(method)

    return None
