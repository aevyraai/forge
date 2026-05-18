# Copyright 2026 Aevyra AI
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Unit tests for Layer 2 — quant.py and quantize.py.

No GPU required — tests cover the search space logic, cost model,
cache keying, and calibration data loading.  The actual llm-compressor
call is mocked out.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from aevyra_forge import quant as quant_mod
from aevyra_forge.recipe import HardwareSpec, QuantRecipe, Recipe


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def t4():
    return HardwareSpec(vendor="nvidia", gpu_type="T4", count=1, memory_gb_per_gpu=16)


@pytest.fixture
def h100():
    return HardwareSpec(vendor="nvidia", gpu_type="H100", count=1, memory_gb_per_gpu=80)


@pytest.fixture
def mi300x():
    return HardwareSpec(vendor="amd", gpu_type="MI300X", count=1, memory_gb_per_gpu=192)


@pytest.fixture
def t4_recipe(t4):
    return Recipe(model="Qwen/Qwen3-1.7B", hardware=t4)


@pytest.fixture
def h100_recipe(h100):
    return Recipe(model="Qwen/Qwen3-8B", hardware=h100)


# ---------------------------------------------------------------------------
# search_space
# ---------------------------------------------------------------------------

class TestSearchSpace:
    def test_t4_no_fp8(self, t4):
        space = quant_mod.search_space(t4, "Qwen/Qwen3-1.7B")
        assert "int4_awq" in space["method"]
        assert "int8" in space["method"]
        assert "fp8_e4m3" not in space["method"], "T4 (SM 7.5) must not expose fp8_e4m3"
        assert "fp8_e4m3_dynamic" not in space["method"]

    def test_h100_has_fp8(self, h100):
        space = quant_mod.search_space(h100, "Qwen/Qwen3-8B")
        assert "fp8_e4m3" in space["method"]
        assert "fp8_e4m3_dynamic" in space["method"]
        assert "int4_awq" in space["method"]

    def test_mi300x_has_fp8(self, mi300x):
        space = quant_mod.search_space(mi300x, "Qwen/Qwen3-70B")
        assert "fp8_e4m3" in space["method"]

    def test_t4_kv_options_no_fp8(self, t4):
        space = quant_mod.search_space(t4)
        assert "none" in space["kv_cache_quant"]
        assert "int8" in space["kv_cache_quant"]
        # FP8 KV cache requires SM ≥ 8.9 or AMD
        assert "fp8" not in space["kv_cache_quant"]

    def test_h100_kv_options_include_fp8(self, h100):
        space = quant_mod.search_space(h100)
        assert "fp8" in space["kv_cache_quant"]


# ---------------------------------------------------------------------------
# baseline_quant
# ---------------------------------------------------------------------------

class TestBaselineQuant:
    def test_returns_bf16_on_t4(self, t4):
        bq = quant_mod.baseline_quant(t4, "Qwen/Qwen3-1.7B")
        assert bq.method == "bf16"
        assert bq.kv_cache_quant == "none"

    def test_returns_bf16_on_h100(self, h100):
        bq = quant_mod.baseline_quant(h100, "Qwen/Qwen3-8B")
        assert bq.method == "bf16"


# ---------------------------------------------------------------------------
# mutate
# ---------------------------------------------------------------------------

class TestMutate:
    def test_int4_awq_on_t4(self, t4_recipe):
        mutation = {"changes": {"method": "int4_awq"}}
        new_recipe = quant_mod.mutate(t4_recipe, mutation)
        assert new_recipe.quant.method == "int4_awq"
        assert new_recipe.generation == t4_recipe.generation + 1
        assert new_recipe.parent_id == t4_recipe.id
        assert new_recipe.id != t4_recipe.id

    def test_fp8_rejected_on_t4(self, t4_recipe):
        mutation = {"changes": {"method": "fp8_e4m3"}}
        with pytest.raises(ValueError, match="fp8_e4m3 is not supported"):
            quant_mod.mutate(t4_recipe, mutation)

    def test_fp8_allowed_on_h100(self, h100_recipe):
        mutation = {"changes": {"method": "fp8_e4m3"}}
        new_recipe = quant_mod.mutate(h100_recipe, mutation)
        assert new_recipe.quant.method == "fp8_e4m3"

    def test_empty_changes_returns_same_recipe(self, t4_recipe):
        mutation = {"changes": {}}
        result = quant_mod.mutate(t4_recipe, mutation)
        # Should return the original recipe unchanged
        assert result.quant.method == t4_recipe.quant.method

    def test_kv_cache_quant_change(self, h100_recipe):
        mutation = {"changes": {"method": "fp8_e4m3", "kv_cache_quant": "fp8"}}
        new_recipe = quant_mod.mutate(h100_recipe, mutation)
        assert new_recipe.quant.kv_cache_quant == "fp8"


# ---------------------------------------------------------------------------
# estimated_quant_cost_s
# ---------------------------------------------------------------------------

class TestEstimatedQuantCost:
    def test_same_method_is_free(self, t4_recipe):
        target = QuantRecipe(method="bf16", kv_cache_quant="none")
        cost = quant_mod.estimated_quant_cost_s(t4_recipe, target)
        assert cost == 0.0

    def test_int4_awq_has_nonzero_cost_on_t4(self, t4):
        # Use a model NOT in the pre-quantized registry so we exercise the cost model
        recipe = Recipe(model="custom-org/MyModel-7B", hardware=t4)
        target = QuantRecipe(method="int4_awq", kv_cache_quant="none")
        cost = quant_mod.estimated_quant_cost_s(recipe, target)
        assert cost > 0
        # 7B × 90s/B = 630s — rough sanity bound
        assert 300 < cost < 1200

    def test_h100_cheaper_than_t4_for_same_model(self, t4, h100):
        # Use a model NOT in the pre-quantized registry
        model = "custom-org/MyModel-7B"
        t4_recipe = Recipe(model=model, hardware=t4)
        h100_recipe = Recipe(model=model, hardware=h100)
        target = QuantRecipe(method="int4_awq", kv_cache_quant="none")
        t4_cost = quant_mod.estimated_quant_cost_s(t4_recipe, target)
        h100_cost = quant_mod.estimated_quant_cost_s(h100_recipe, target)
        assert h100_cost < t4_cost

    def test_pre_quantized_shortcut_is_free(self, t4_recipe):
        # Qwen3-1.5B has a known AWQ pre-quantized model
        target = QuantRecipe(method="int4_awq", kv_cache_quant="none")
        recipe = Recipe(model="Qwen/Qwen3-1.7B", hardware=t4_recipe.hardware)
        cost = quant_mod.estimated_quant_cost_s(recipe, target)
        assert cost == 0.0, "Pre-quantized shortcut should report 0s cost"


# ---------------------------------------------------------------------------
# would_use_pre_quantized
# ---------------------------------------------------------------------------

class TestWouldUsePreQuantized:
    def test_qwen3_8b_int4_awq_has_shortcut(self):
        target = QuantRecipe(method="int4_awq")
        result = quant_mod.would_use_pre_quantized("Qwen/Qwen3-8B", target)
        assert result == "Qwen/Qwen3-8B-AWQ"

    def test_qwen3_1_7b_int4_awq_has_shortcut(self):
        target = QuantRecipe(method="int4_awq")
        result = quant_mod.would_use_pre_quantized("Qwen/Qwen3-1.7B", target)
        assert result == "RedHatAI/Qwen3-1.7B-quantized.w4a16"

    def test_unknown_model_returns_none(self):
        target = QuantRecipe(method="int4_awq")
        result = quant_mod.would_use_pre_quantized("unknown/model-7B", target)
        assert result is None

    def test_bf16_returns_none(self):
        target = QuantRecipe(method="bf16")
        result = quant_mod.would_use_pre_quantized("Qwen/Qwen3-8B", target)
        assert result is None


# ---------------------------------------------------------------------------
# quantize.py — cache logic and calibration data loading (no GPU)
# ---------------------------------------------------------------------------

class TestQuantizeCache:
    def test_checkpoint_path_is_deterministic(self, tmp_path):
        from aevyra_forge.quantize import _checkpoint_path, _model_hash, _recipe_hash

        target = QuantRecipe(method="int4_awq", kv_cache_quant="none")
        p1 = _checkpoint_path("Qwen/Qwen3-1.7B", target, tmp_path)
        p2 = _checkpoint_path("Qwen/Qwen3-1.7B", target, tmp_path)
        assert p1 == p2

    def test_different_model_different_path(self, tmp_path):
        from aevyra_forge.quantize import _checkpoint_path

        target = QuantRecipe(method="int4_awq", kv_cache_quant="none")
        p1 = _checkpoint_path("Qwen/Qwen3-1.7B", target, tmp_path)
        p2 = _checkpoint_path("Qwen/Qwen3-8B", target, tmp_path)
        assert p1 != p2

    def test_different_recipe_different_path(self, tmp_path):
        from aevyra_forge.quantize import _checkpoint_path

        p1 = _checkpoint_path("model", QuantRecipe(method="int4_awq"), tmp_path)
        p2 = _checkpoint_path("model", QuantRecipe(method="int8"), tmp_path)
        assert p1 != p2

    def test_is_cached_false_when_no_sentinel(self, tmp_path):
        from aevyra_forge.quantize import _checkpoint_path, _is_cached

        target = QuantRecipe(method="int4_awq")
        cp = _checkpoint_path("model", target, tmp_path)
        assert not _is_cached(cp)

    def test_is_cached_true_after_sentinel_written(self, tmp_path):
        from aevyra_forge.quantize import (
            _checkpoint_path, _is_cached, _write_sentinel
        )

        target = QuantRecipe(method="int4_awq")
        cp = _checkpoint_path("model", target, tmp_path)
        cp.mkdir(parents=True)
        _write_sentinel(cp, "model", target)
        assert _is_cached(cp)


class TestLoadCalibrationData:
    def test_loads_from_jsonl(self, tmp_path):
        from aevyra_forge.quantize import load_calibration_data

        jsonl = tmp_path / "calib.jsonl"
        prompts = [f"This is prompt number {i}." for i in range(50)]
        with jsonl.open("w") as f:
            for p in prompts:
                f.write(json.dumps({"prompt": p}) + "\n")

        result = load_calibration_data(jsonl, num_samples=20)
        assert len(result) == 20
        assert result[0] == prompts[0]

    def test_skips_lines_without_prompt(self, tmp_path):
        from aevyra_forge.quantize import load_calibration_data

        jsonl = tmp_path / "calib.jsonl"
        with jsonl.open("w") as f:
            f.write(json.dumps({"prompt": "valid prompt"}) + "\n")
            f.write(json.dumps({"other_key": "no prompt here"}) + "\n")
            f.write(json.dumps({"prompt": "another valid"}) + "\n")

        result = load_calibration_data(jsonl, num_samples=10)
        assert len(result) == 2
        assert "valid prompt" in result
        assert "another valid" in result

    def test_text_field_fallback(self, tmp_path):
        from aevyra_forge.quantize import load_calibration_data

        jsonl = tmp_path / "calib.jsonl"
        with jsonl.open("w") as f:
            f.write(json.dumps({"text": "from text field"}) + "\n")

        result = load_calibration_data(jsonl, num_samples=10)
        assert "from text field" in result

    def test_respects_num_samples_cap(self, tmp_path):
        from aevyra_forge.quantize import load_calibration_data

        jsonl = tmp_path / "calib.jsonl"
        with jsonl.open("w") as f:
            for i in range(100):
                f.write(json.dumps({"prompt": f"prompt {i}"}) + "\n")

        result = load_calibration_data(jsonl, num_samples=30)
        assert len(result) == 30

    def test_none_path_tries_fallback_dataset(self, monkeypatch):
        from aevyra_forge import quantize as q_mod

        loaded: list[str] = []

        class FakeDataset:
            def __iter__(self):
                for i in range(600):
                    yield {"text": f"A long enough text string for calibration sample {i}"}

        def fake_load_dataset(*args, **kwargs):
            return FakeDataset()

        monkeypatch.setattr(q_mod, "load_calibration_data", q_mod.load_calibration_data)
        # Patch the inner datasets import
        import sys
        fake_datasets = type(sys)("datasets")
        fake_datasets.load_dataset = fake_load_dataset
        monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

        result = q_mod.load_calibration_data(None, num_samples=50)
        assert len(result) == 50
