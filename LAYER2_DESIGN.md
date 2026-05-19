# Layer 2: Quantization — Design Analysis

*Status: Pre-implementation research. No code written yet.*
*Last updated: 2026-05-18 (post-research-pass revision).*

---

## The strategic claim that defines Layer 2

**Forge's Layer 2 differentiator is workload-aware calibration — not quant
method selection.** Every existing tool (llm-compressor, Quark, ModelOpt,
AutoRound) quantizes against a generic calibration dataset (Wikitext, a C4
sample, or similar). The resulting quant is suboptimal for any customer whose
workload diverges from generic web text — non-English chat, JSON-output
agents, code assistants, structured extraction, math reasoning. Published
work shows 2–3 percentage points of accuracy recovery from workload-matched
calibration on specific tasks.

Forge gets this automatically. The customer already gave you their workload
JSONL for benchmarking; sampling it for calibration costs nothing and
produces a workload-specific quant. **No one else does this**, because no
one else has the customer's workload in hand at quantization time.
FireOptimizer probably does it internally but it's not visible.
llm-compressor doesn't because it's a library, not a service.
openshift auto-tuning-vllm doesn't do quant at all.

The headline pitch for Layer 2: **"Forge quantizes against your traffic,
not Wikitext."** Every implementation decision below derives from this
positioning.

---

## What Layer 2 Needs to Do

Forge drives quantization autonomously — selects a quant method, runs the
quantization (delegating to llm-compressor in v0.2), reloads vLLM with the
quantized model, benchmarks against the workload, keeps or reverts. The key
difference from Layer 1: a quant experiment is **10–100× more expensive**
(15–60 min vs ~5 min for a config change), so budget and escalation logic
must account for the cost. Cost is also wildly non-uniform across methods
(FP8 data-free: 5 min; INT4 GPTQ on 70B: 2–3 hours single-GPU).

Layer 1 and Layer 2 are **not strictly sequential** on H100. See "Restated
layer split" below.

---

## Library Landscape

### Tier 1 — Production-ready, native vLLM support

**llm-compressor** (vllm-project / Red Hat / Neural Magic)
- The official companion library for vLLM. Same organization maintains both.
- Output format: `compressed_tensors` — vLLM reads it natively, no conversion.
- Methods: FP8 (data-free W8A8), INT8 (SmoothQuant+GPTQ), INT4 (AWQ+GPTQ),
  MXFP4, NVFP4, KV cache quant, **attention quant** (added v0.9.0 Jan 2026).
- FP8 channel-wise / block-wise requires zero calibration data — fastest path.
- FP8 per-tensor static and INT4 need ~512 samples of calibration data.
- **Distributed GPTQ (v0.10, March 2026): up to 3.8× speedup across 4 GPUs**,
  plus a +4% GSM8K accuracy improvement on Llama-3-8B-Instruct from fixed
  Hessian numerics. DDP auto-detects available GPUs — no flag needed.
- **AutoRound's INT4 magic is now integrated into llm-compressor** (March
  2026). The "use AutoRound for higher-quality INT4" path no longer requires
  a separate library — it's an option inside llm-compressor.
- AMD MI300X supported via ROCm FP8 (PTPC-FP8 path).
- **Verdict: default choice for Forge. Best integration, best coverage,
  actively maintained, vLLM team's own library.**

**GPTQModel** (ModelCloud, community successor to AutoGPTQ + AutoAWQ)
- AutoGPTQ archived April 11, 2025; AutoAWQ archived May 2025. GPTQModel
  absorbed both and is the actively maintained backend for GPTQ in
  HuggingFace Transformers.
- Methods: GPTQ INT4, INT8, AWQ, QQQ, EXL3, GGUF, MXFP4, NVFP4.
- v7.0.0 (April 2026) added Huawei Ascend NPU support.
- vLLM loads with `--quantization gptq`; Marlin kernel activated automatically
  on H100/A100.
- Calibration required (~128–512 samples). 7B model: minutes. 70B: 1–3 hours
  single-GPU (use distributed when available).
- **Verdict: secondary fallback for GPTQ/AWQ formats llm-compressor doesn't
  cover, and for non-Western hardware (Ascend NPU). Don't depend on it as
  primary in v0.2.**

**AMD Quark** (AMD)
- AMD's first-party quantization toolkit, separate from llm-compressor.
- ROCm-native; the AMD docs treat it as the recommended AMD path.
- Methods: FP8, INT8, INT4 (W4A16, W4A8), MX formats.
- vLLM loads Quark-quantized models via the `quark` quantization argument.
- **Verdict: keep on the AMD fallback path. For MI300X, default to
  llm-compressor's ROCm FP8 (PTPC-FP8) path; fall back to Quark when
  llm-compressor doesn't support the target format (e.g. MXFP4 on MI355X).
  Important for AMD-positioning credibility even if not the default.**

### Tier 2 — Good quality, more friction

**torchao** (PyTorch / Meta)
- Native PyTorch — `quantize_(model, Int4WeightOnlyConfig())`.
- Methods: INT4 (W4A16), INT8 (W8A8 dynamic), FP8, MXFP4/FP6/FP8, NVFP4, QAT.
- **vLLM v0.13 integration is actively broken** (open issue #31668) — crash
  on load because the loader factory hardcodes None; weight metadata
  stripped by `.data.copy_()` calls; `safe_serialization=False` required
  because tensor-subclass serialization isn't supported in safetensors yet.
- AMD ROCm: unstable as of early 2026 (PR submitted, not cleanly merged).
- Known workaround: `compilation_config=CompilationLevel.PIECEWISE` +
  `VLLM_DISABLE_COMPILE_CACHE=1`, but this is too fragile to depend on.
- **Verdict: right conceptual fit (PyTorch-native), but defer to v0.3 once
  vLLM integration stabilizes. Track issue #31668.**

**AutoRound** (Intel) — *now bundled into llm-compressor; see above*
- Standalone repo still exists at intel/auto-round for Intel-hardware-native
  paths (XPU/Gaudi), but for NVIDIA/AMD targets the llm-compressor path is
  preferable as of March 2026.
- Methods: INT2/3/4/8, MXFP4/8, NVFP4, GGUF, MTP layer quant (March 2026).
- Block-wise FP8 quantization added March 2026.
- Best INT4 quality in published benchmarks but slower quantization (gradient
  optimization rounds).
- **Verdict: use via llm-compressor for NVIDIA/AMD; standalone for Intel XPU
  and Gaudi 3 once Forge supports those targets.**

**TurboQuant** (Google-origin, recently in vLLM)
- New entrant. Specifically targets KV cache compression — claims 3.8× smaller
  KV cache at "same conversation quality."
- Seeds vLLM's new `OnlineQuantScheme` framework (the Q2 2026 quant
  refactor). This makes it both a direct competitor for the KV-cache axis
  *and* a load-bearing piece of vLLM's quant abstraction going forward.
- Fused CUDA kernels with PyTorch fallback.
- **Verdict: monitor closely. If TurboQuant becomes the de-facto KV-cache
  path in vLLM, Forge's KV-cache search space simplifies to "fp8 vs
  TurboQuant vs none." Add to the search space in v0.2.1 once stable.**

**NVIDIA ModelOpt**
- Best for FP8 and NVFP4 on Hopper/Blackwell, especially when the target is
  TensorRT-LLM (not vLLM).
- NVIDIA-only. No AMD/Intel relevance.
- **Verdict: niche. Add later only if there's demand for TRT-LLM output
  format alongside vLLM.**

### Tier 3 — Not suitable for Forge

| Library | Why not |
|---|---|
| **bitsandbytes** | Tensor parallelism broken, vLLM deprecation RFC open, slow inference |
| **Quanto** | No vLLM integration, maintenance mode |
| **AutoAWQ** | Archived May 2025, absorbed into llm-compressor (and GPTQModel) |
| **AutoGPTQ** | Archived April 11, 2025; superseded by GPTQModel |
| **AQLM** | 2-bit only, very slow quantization, niche use case |

---

## vLLM Q2 2026 quantization refactor (tracking)

vLLM's Q2 2026 roadmap (issue #39749) includes an **"online quantization
refactor"** that introduces a single-source-of-truth dispatch oracle and
explicit backend capability checks. TurboQuant landed as the first method
in the new `OnlineQuantScheme` framework. Implications for Forge:

- **Pin vLLM minor version** in pyproject.toml until the dust settles —
  the dispatch surface is changing.
- The `QuantRecipe` schema should map cleanly onto the new unified API.
  Once the RFC stabilizes, expect to refactor the Recipe→vllm-args
  translation layer.
- The new framework will (in principle) make every method's runtime
  configuration uniform, which simplifies `quantize.py`'s call into
  llm-compressor.
- **Watch the RFC.** This is the largest external risk to v0.2 stability.

---

## Hardware × Method Matrix

| GPU | Free / data-free quant | Best calibrated quant | Library | Notes |
|---|---|---|---|---|
| H100 / H200 (Hopper) | **FP8 W8A8 channel-wise** | FP8 static + INT4 AWQ | llm-compressor | FP8 belongs in Layer 1 baseline — see "Restated layer split" |
| B200 (Blackwell) | FP8 W8A8 | **NVFP4** | llm-compressor | NVFP4 tensor cores native; ~2× FP8 TFLOPS |
| A100 | (none data-free) | INT4 AWQ or FP8 static | llm-compressor | ~512-sample calibration |
| L40S / A10G | (none data-free) | INT4 AWQ | llm-compressor | No FP8 hardware support |
| T4 (Colab free) | (none data-free) | INT4 W4A16 | llm-compressor / GPTQModel | Memory-constrained; calibration takes longer |
| MI355X (CDNA 4) | **FP8 PTPC** | MXFP4 | llm-compressor / Quark | MXFP4 hw-native; Quark for MX formats |
| MI300X (CDNA 3) | **FP8 PTPC** | INT4 AWQ | llm-compressor (ROCm) | PTPC-FP8 gives 15–30% over BlockScale FP8 |
| MI250X (CDNA 2) | (none data-free) | INT4 AWQ | llm-compressor / Quark | No native FP8 hardware |
| Intel XPU / Gaudi | (none) | INT4 AutoRound | AutoRound (standalone) | Intel-native path |

---

## Restated layer split

The original doc framed Layer 2 as "escalate after Layer 1 saturates." That's
too conservative for H100 (and now MI300X). The accurate framing:

- **Layer 1 = config tuning + free/near-free quant.** Includes FP8 W8A8
  channel-wise on Hopper, FP8 PTPC on MI300X, and FP8 KV cache where
  supported. These have no calibration cost and near-zero accuracy loss —
  they're already part of any reasonable baseline and should be enabled in
  the *baseline recipe*, not held back for Layer 2 escalation.
- **Layer 2 = expensive calibration-based quant.** FP8 static activations,
  INT4 AWQ/GPTQ, MXFP4, NVFP4, weight+activation+KV joint quant. These take
  15–60+ min per experiment and need calibration data.
- **Layer 3 = custom kernel synthesis.** As before.

This changes the orchestrator's escalation logic: on H100, the baseline
recipe is *already* FP8-quantized; Layer 2 escalates to aggressive quant
only after Layer-1-with-FP8-baseline saturates.

---

## Key Design Decisions

### 1. Forge drives quantization, not the user

Forge calls llm-compressor (defaulting to its ROCm path on AMD, CUDA path on
NVIDIA) programmatically to produce a quantized checkpoint, then reloads
vLLM pointing at it. The user provides workload JSONL once; that workload
is used for benchmarking *and* calibration.

### 2. Calibration data defaults to the workload JSONL

**Default behavior**: sample the first N (default 512) prompts from the
user's workload JSONL and use them as calibration data. This is what makes
"workload-aware quantization" actually happen — the user provides their
traffic once, and both bench and quant use it.

Override: `--calibration-dataset path/to/cal.jsonl` to point at a separate
dataset if the user wants generic calibration (uncommon).

### 3. Pre-quantized model shortcut is the default

Before re-quantizing, check the HuggingFace Hub for an existing checkpoint
under common namespaces (`neuralmagic/`, `RedHatAI/`, `modelclouds/`,
`Intel/`). If a checkpoint exists for the requested (model, quant method)
combination, *use it directly* — no re-quantization. Override with
`--no-pre-quantized` for users who insist on workload-specific calibration
or unusual recipes.

**Additionally check `model.safetensors.index.json`** — many models now
ship with quant scales pre-published alongside the fp16 weights. Detecting
this short-circuits calibration entirely.

### 4. Quantized checkpoints are cached locally

Re-quantization is expensive. Forge caches the output checkpoint under
`.forge/quant_cache/<model_hash>/<quant_recipe_hash>/`. Same (model,
quant_recipe) → reuse from cache.

Cache size matters: a quantized 70B checkpoint is 10–40 GB. Surface
`--quant-cache-dir` to let the user point this at a fast disk with room.

### 5. KV cache quant is part of v0.2, not deferred

Per the vLLM blog post *"The State of FP8 KV-Cache and Attention
Quantization in vLLM"* (April 2026), KV cache quant is **intertwined** with
weight/activation quant — per-attention-head FP8 KV requires the same
calibration pathway. Splitting them into two sequential searches wastes
calibration runs. Treat them as a single recipe field with a small joint
search space (e.g. `(weight_quant=fp8_static, kv_quant=fp8)`,
`(weight_quant=int4_awq, kv_quant=fp8)`, etc.).

### 6. Experiment cost model matters

The orchestrator needs `estimated_quant_cost_s()` before escalating. Cold
estimates (used as starting points; refined from actual runs over time):

- FP8 data-free: ~5 min
- FP8 static activation (512 samples): ~15 min
- INT4 AWQ (7B): ~30 min single GPU, ~10 min on 4 GPUs
- INT4 GPTQ (70B): ~2–3 hours single GPU, ~30 min on 4 GPUs (use DDP)
- INT4 GPTQ via distributed (auto-detected): 3.8× speedup on 4 GPUs

**Don't escalate** if remaining wall-clock < 2× the estimated cost for the
cheapest available method.

### 7. Accuracy validation is multi-criterion

Quant methods preserve different capabilities differently. INT4 often tanks
math reasoning specifically while preserving chat coherence; FP8 is more
uniform. The single `accuracy_score` field in `BenchResult` isn't enough.

**v0.2 breaks accuracy out by category**:
- `accuracy_chat` (chat coherence — perplexity / pairwise preference)
- `accuracy_math` (lm-eval-harness GSM8K / MATH subset)
- `accuracy_code` (HumanEval pass@1)
- `accuracy_structured` (JSON schema compliance on workload-shaped prompts)

`accuracy_floor` becomes per-category (default 0.99 across the board, but
the user can relax specific dimensions, e.g. accept 0.95 on chat
coherence in exchange for INT4 speedup).

### 8. Cross-layer re-exploration after Layer 2 keeps

When Layer 2 quant keeps a win (e.g. FP8 quant frees ~50% of KV cache
memory), the Layer-1-best `max_num_seqs` is stale — it can probably go
higher. **After every Layer 2 keep, the orchestrator re-opens the Layer 1
search at the new memory budget.** The layers interleave once Layer 2
starts winning, not just escalate monotonically.

### 9. Quant cost is measured, not assumed

The cost-model estimates above are cold-start defaults. Once Forge has run
its first quant of a given method on a given (model, hardware), it
*measures* the wall-clock time and uses that for future escalation
decisions. This is the same Amdahl reasoning Forge already applies to
config experiments; just extended to Layer 2.

### 10. MoE quant coverage caveat

llm-compressor handles transformer-decoder models well; MoE quant (Mixtral,
DeepSeek-V3, GPT-OSS, Qwen3-MoE) is newer and breaks in subtle ways —
expert-imbalance under quant, routing-weight precision sensitivity.

**v0.2 ships dense models only.** MoE quant is v0.2.1 once llm-compressor's
MoE-specific paths stabilize. The `search_space()` function should refuse
quant methods for MoE models with a clear error.

---

## Proposed Implementation Plan

```python
# quant.py — search-space + mutation logic (lives next to config.py / kernel.py)

search_space(hardware: HardwareSpec, model: str) -> dict[str, list[Any]]
# Returns legal (weight_quant, kv_quant) joint choices for this hardware.
# Refuses MoE models in v0.2.
# H100   → {(fp8_dynamic, none), (fp8_dynamic, fp8), (fp8_static, fp8),
#           (int4_awq, none), (int4_awq, fp8), (int8, int8)}
# B200   → adds nvfp4 variants
# T4     → {(int4_awq, none), (int8, none)}
# MI300X → {(fp8_ptpc, none), (fp8_ptpc, fp8), (int4_awq, none)}

baseline_quant(hardware: HardwareSpec, model: str) -> QuantRecipe
# Returns the FREE quant for this hardware — included in Layer 1 baseline.
# H100   → fp8_dynamic, kv_quant=fp8
# MI300X → fp8_ptpc, kv_quant=fp8
# T4     → bf16, kv_quant=none

mutate(recipe: Recipe, mutation: dict) -> Recipe
# Apply {"layer": "quant", "changes": {"method": "int4_awq", "kv_quant": "fp8"}}

estimated_quant_cost_s(recipe: Recipe, target_quant: QuantRecipe,
                       measured: dict | None = None) -> float
# Use measured cost if available, fall back to cold-start estimate from the
# per-method table. Orchestrator uses this to decide whether to escalate.

would_use_pre_quantized(model: str, target_quant: QuantRecipe) -> str | None
# Returns the HF Hub path if a pre-quantized checkpoint exists; None otherwise.
# Checked first to avoid unnecessary re-quantization.
```

```python
# quantize.py — actual quantization driver (new module, lives alongside runner.py)

quantize(
    model: str,
    target: QuantRecipe,
    calibration_jsonl: Path | None,   # None → use workload JSONL
    cache_dir: Path,
    num_gpus: int | None = None,      # None → auto-detect via DDP
) -> Path:
    """Run llm-compressor (or Quark for AMD fallback) to produce a quantized
    checkpoint. Return path to the checkpoint. Cache by (model, target) hash.

    Caller is `runner.py` — invoked before vLLM start if recipe.quant changed.
    """
```

The split (`quant.py` for search logic, `quantize.py` for the engine call)
keeps quant decision logic alongside config/kernel decision logic while
isolating the heavy `transformers + torch` import behind the `[quant]`
extra.

---

## What We Don't Need to Build

- **Our own quantization algorithms** — llm-compressor handles all the math.
- **torchao integration** — blocked on vLLM v0.13 bugs. Revisit v0.3.
- **MoE quantization paths** — v0.2.1 once llm-compressor stabilizes.
- **Per-layer override search** — the playbook encodes per-layer hints; the
  agent doesn't search them as a separate axis in v0.2.
- **Manual distributed-GPU flag** — llm-compressor v0.10 auto-detects.
- **`--num-quant-gpus` CLI flag** — not needed; DDP auto-detection handles it.

---

## Competitive Landscape

| Tool | Autonomous Loop | Config | Quant | Workload-Aware Quant | Self-Hosted | Open Source |
|---|---|---|---|---|---|---|
| **Fireworks FireOptimizer** | Yes | Yes | Yes | Yes (internal) | No | No |
| **Baseten Engine Builder** | No (one-shot per model) | Yes | Yes | No | Partial (platform) | No |
| openshift auto-tuning-vllm | Yes (Optuna/NSGA-II) | Yes | No | n/a | Yes | Yes |
| BentoML llm-optimizer | No (one-shot) | Yes | Yes | No | Yes | Yes |
| vLLM auto_tune.sh | Partial (2 params) | Yes | No | n/a | Yes | Yes |
| NVIDIA Triton Model Analyzer | Partial (hill-climb) | Yes | No | n/a | Yes | Yes |
| NVIDIA NIM | No (pre-tuned profiles) | Pre-tuned | Yes | No | Partial | No |
| TokenPeak (E2E Networks) | No (grid sweep) | Yes | No | n/a | Yes | Yes |
| **Forge** | **Yes** | **Yes** | **Yes** | **Yes (workload JSONL → calibration)** | **Yes** | **Yes** |

**FireOptimizer** is the only closed-source tool doing all of this. It's
cloud-only and not workload-portable.

**openshift auto-tuning-vllm** (Red Hat) is the closest open-source analog
on the config axis but ships no quantization.

**BentoML llm-optimizer** covers both config and quant but is a one-shot
sweep (not autonomous) and uses synthetic workloads.

**Baseten Engine Builder** automates TRT-LLM engine creation with config +
quant; it's per-model rather than autonomous, and Baseten-platform-only.

### The gap Forge fills

No open-source tool combines (1) autonomous propose-benchmark-revert loop,
(2) joint config + quantization search, (3) calibration against the
customer's *actual workload distribution*, and (4) self-hosted /
on-prem-friendly deployment. FireOptimizer is the only closed-source tool
covering all four; it's not available outside their cloud.

The workload-aware calibration in (3) is the sharpest piece of the
differentiation. Everyone can call llm-compressor; nobody else does it with
your customer's traffic.

---

## Resolved Open Questions

The original doc carried seven open questions. After research, six have
clear answers:

1. **Calibration dataset UX** — *Resolved.* Default: derive from workload
   JSONL (first N prompts). Override with `--calibration-dataset`.
2. **Checkpoint storage** — *Resolved.* `.forge/quant_cache/` is the default;
   `--quant-cache-dir` is the override flag for fast-disk pinning.
3. **llm-compressor dependency tier** — *Resolved.* Optional extra
   (`aevyra-forge[quant]`). Pulls torch + transformers; not in core.
4. **Distributed quantization** — *Resolved.* No flag needed; llm-compressor
   v0.10 auto-detects available GPUs via DDP.
5. **Pre-quantized model shortcut** — *Resolved.* Default-on. HF Hub lookup
   under common namespaces; disable with `--no-pre-quantized`.
6. **Loop granularity** — *Resolved.* One experiment slot per (weight_quant,
   kv_quant) pair. Quant hyperparameters (calibration size, per-layer hints)
   are playbook-encoded, not searched. v0.3 may revisit.

### Remaining open

7. **torchao timeline** — vLLM integration bugs are active. Track issue
   #31668. If stable by v0.3, torchao becomes a parallel path to
   llm-compressor for PyTorch-native teams.

8. **TurboQuant integration** — landed in vLLM as the seed of the
   `OnlineQuantScheme` framework. Becomes part of the KV cache search
   space in v0.2.1 once it stabilizes. Track the vLLM Q2 2026 roadmap.

9. **MoE quant coverage** — gated on llm-compressor's MoE paths
   stabilizing. Likely v0.2.1.

---

*Original doc: 2026-04-XX. This revision: 2026-05-18, incorporating
research-pass corrections and the workload-aware-calibration framing.*
