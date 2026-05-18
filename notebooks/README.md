# Notebooks

Colab-friendly demos. Each notebook below has a `Run in Colab` badge.
CI runs them end-to-end on every PR (against a tiny model with mocked vLLM where appropriate).

## Available

| Notebook | What it does | Open |
|----------|-------------|------|
| `forge_quickstart.ipynb` | Layer 1 — autonomous vLLM config tuning on a free T4. Runs the full orchestrator loop with a synthetic workload. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aevyraai/forge/blob/main/notebooks/forge_quickstart.ipynb) |
| `forge_quant.ipynb` | Layer 2 — workload-aware INT4 quantization on a free T4. Calibrates with your traffic, benchmarks BF16 vs INT4. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aevyraai/forge/blob/main/notebooks/forge_quant.ipynb) |

## Planned

- **`forge_byo_workload.ipynb`** — bring your own workload trace
  (Langfuse export or JSONL). Show conversion + tuning. Target
  audience: teams with existing observability stacks.

- **`forge_amd_mi300x.ipynb`** — AMD-specific quickstart. Requires
  AMD Developer Cloud or TensorWave access. Target audience: AMD
  inference customers.

## Conventions

- First cell: `Run in Colab` badge + a one-line description of what
  the notebook does.
- Second cell: `pip install` + env-var setup.
- Third cell: imports.
- Last cell: link to the rendered docs site.
- Don't leave cell outputs in committed notebooks — strip them with
  `nbstripout` before committing. CI will fail on stripped output
  diffs.
- Pin versions of `aevyra-forge` and any heavy deps so notebooks
  don't bitrot.
