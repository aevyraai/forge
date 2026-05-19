# Copyright 2026 Aevyra AI
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""The main loop — Amdahl-style scheduler over the keep/revert experiments.

See AGENT.md → "Key concepts → The orchestrator" and "v0 scope".

The orchestrator does NOT pick the next mutation — the agent does.
The orchestrator owns:

- Scheduling (which layer to spend the next experiment on)
- Layer escalation (when to jump L1 → L2 → L3)
- Budget enforcement (max experiments, wall-clock, dollars)
- Convergence detection
- Statistical significance gates
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from aevyra_forge.bench import BenchResult
from aevyra_forge.recipe import HardwareSpec, Recipe
from aevyra_forge.workload import Workload


if TYPE_CHECKING:
    from aevyra_forge.agent import AgentDecision
    from aevyra_forge.llm import LLMFn
    from aevyra_forge.playbook import Playbook
    from aevyra_forge.result import ForgeRun, ForgeStore
    from aevyra_forge.runner import VLLMRunner


logger = logging.getLogger(__name__)


@dataclass
class Experiment:
    id: str
    recipe: Recipe
    bench_result: BenchResult | None = None
    agent_decision: "AgentDecision | None" = None
    score: float | None = None
    kept: bool = False
    duration_s: float = 0.0
    started_at: float = 0.0
    ended_at: float = 0.0
    llm_tokens: int = 0


@dataclass
class ForgeConfig:
    """Budget + termination knobs."""

    max_experiments: int = 50
    max_wall_clock_hours: float = 12.0
    max_dollars: float | None = None
    accuracy_floor: float = 0.99
    min_improvement_pct: float = 1.0
    convergence_window: int = 5
    layer_escalation: bool = True
    exploration_interval: int = 4  # reset to global best every N experiments
    dry_run: bool = False
    vllm_startup_timeout_s: int = 600  # 10 min — first start includes weight download
    skip_layers: list[str] = None  # e.g. ["quant"] or ["quant", "kernel"]
    max_experiments_per_layer: dict = None  # e.g. {"config": 3, "quant": 5}

    def __post_init__(self) -> None:
        if self.skip_layers is None:
            self.skip_layers = []
        if self.max_experiments_per_layer is None:
            self.max_experiments_per_layer = {}

    def effective_max_experiments(self) -> int:
        """Display-friendly budget cap.

        If per-layer caps are set, the effective total is 1 (baseline) plus
        the sum of all per-layer caps for non-skipped layers — capped at
        ``max_experiments``.  Falls back to ``max_experiments`` when no
        per-layer caps are configured.
        """
        if not self.max_experiments_per_layer:
            return self.max_experiments
        layers = ["config", "quant", "kernel"]
        total = 1  # baseline always runs
        for layer in layers:
            if layer not in self.skip_layers:
                cap = self.max_experiments_per_layer.get(layer)
                total += cap if cap is not None else self.max_experiments
        return min(total, self.max_experiments)


class Orchestrator:
    """The autotune loop. Construct, call ``.run()``, get back the best recipe + history."""

    def __init__(
        self,
        *,
        model: str,
        hardware: HardwareSpec,
        workload: Workload,
        playbook: "Playbook",
        llm: "LLMFn",
        store: "ForgeStore",
        forge_config: ForgeConfig | None = None,
        llm_provider: str = "",
        device: str = "cuda",
        workload_path: str = "",
    ) -> None:
        self.model = model
        self.hardware = hardware
        self.workload = workload
        self.playbook = playbook
        self.llm = llm
        self.store = store
        self.cfg = forge_config or ForgeConfig()
        self.llm_provider = llm_provider
        self.device = device
        self.workload_path = workload_path
        self._run_handle: ForgeRun | None = None  # active run, set in run()/resume()

    def run(self) -> tuple[Recipe, list[Experiment]]:
        """Main loop.

        1. Build the baseline recipe (config.baseline_config).
        2. Run baseline through runner + bench. Log experiment 0.
        3. While not converged and budget not exhausted:
           a. Build context: history, current best, layer state.
           b. agent.propose_next_experiment(...) → mutation
           c. Apply mutation via config.mutate (or quant.mutate, kernel.mutate)
           d. Boot runner, bench, compute score
           e. Keep or revert (compare against current best)
           f. Log experiment
           g. Update layer state (escalate if Layer 1 saturated and escalation enabled)
        4. Return (best_recipe, history)

        Failure handling: bench CRASH/TIMEOUT becomes a kept=False
        experiment with score=0. The agent sees it in history and
        avoids the region.
        """
        import dataclasses
        import time

        from aevyra_forge import config as config_mod
        from aevyra_forge.recipe import Recipe
        from aevyra_forge.result import ForgeStore

        self._run_start = time.time()
        self._runner = None
        self._runner_args: list[str] = []
        current_layer = self._first_layer()

        # Create a new numbered run directory via ForgeStore, or use a bare
        # ForgeRun passed directly (backward compat).
        if isinstance(self.store, ForgeStore):
            run_handle = self.store.new_run()
        else:
            run_handle = self.store  # type: ignore[assignment]
        self._run_handle = run_handle

        # Persist run metadata so it can be found on resume.
        run_handle.save_config(
            model=self.model,
            hardware_label=self.hardware.label(),
            workload_id=self.workload.metadata.get("id", "default"),
            forge_config_dict=dataclasses.asdict(self.cfg),
            llm_provider=self.llm_provider,
            device=self.device,
            workload_path=self.workload_path or str(self.workload.metadata.get("path", "")),
            concurrency=self.workload.concurrency,
        )
        logger.info("forge │  run dir: %s", run_handle.path)

        # Build baseline recipe — pass workload's min context so max_model_len
        # is never capped below what the requests actually need.
        baseline_cfg = config_mod.baseline_config(
            self.hardware,
            model_name=self.model,
            min_context_len=self.workload.min_context_tokens(),
        )
        baseline_recipe = Recipe(
            model=self.model,
            hardware=self.hardware,
            config=baseline_cfg,
        )

        try:
            # Run baseline experiment
            logger.info("forge ┌─ experiment 0/%d  [baseline]", self.cfg.effective_max_experiments())
            baseline_exp = self._run_one(baseline_recipe, agent_decision=None)
            baseline_exp.kept = True
            run_handle.append(baseline_exp)

            history = run_handle.history()
            current_recipe = baseline_recipe
            best_score = baseline_exp.score or 0.0

            logger.info(
                "forge └─ baseline  score=%.1f tok/s  p99=%.0fms  status=%s",
                best_score,
                baseline_exp.bench_result.p99_latency_ms if baseline_exp.bench_result else 0.0,
                baseline_exp.bench_result.status if baseline_exp.bench_result else "?",
            )

            while not self._is_converged(history) and not self._budget_exhausted(history):
                # Maybe escalate layer
                if self.cfg.layer_escalation:
                    current_layer = self._should_escalate(history, current_layer)

                # ── Layer 2: quantization ────────────────────────────────────
                if current_layer == "quant":
                    current_recipe, best_score, history = self._run_quant_layer(
                        current_recipe=current_recipe,
                        best_score=best_score,
                        run_handle=run_handle,
                        history=history,
                    )
                    # Quant layer is a one-shot pass — move straight to kernel
                    current_layer = "kernel"
                    continue
                # ─────────────────────────────────────────────────────────────

                # ── Layer 3: kernel (not yet implemented) ────────────────────
                if current_layer == "kernel":
                    break
                # ─────────────────────────────────────────────────────────────

                # Periodic re-exploration: reset to global best every N experiments
                # so the agent can explore branches it couldn't reach from the
                # current greedy path.
                exp_n = len(history)
                if (
                    self.cfg.exploration_interval > 0
                    and exp_n > 0
                    and exp_n % self.cfg.exploration_interval == 0
                ):
                    best_exp = run_handle.best()
                    if best_exp and best_exp.recipe.id != current_recipe.id:
                        logger.info(
                            "forge │  ↩ re-exploring from best recipe %s "
                            "(score=%.1f) — interval=%d",
                            best_exp.recipe.id,
                            best_score,
                            self.cfg.exploration_interval,
                        )
                        current_recipe = best_exp.recipe

                # Ask agent for next mutation
                logger.info(
                    "forge │  experiment %d/%d — asking agent...",
                    exp_n,
                    self.cfg.effective_max_experiments(),
                )
                _tokens_before = getattr(self.llm, "tokens_used", 0)
                try:
                    from aevyra_forge import agent as agent_mod

                    decision = agent_mod.propose_next_experiment(
                        history=history,
                        playbook=self.playbook,
                        current_recipe=current_recipe,
                        workload=self.workload,
                        llm=self.llm,
                    )
                except Exception as exc:
                    logger.warning("forge │  agent call failed: %s — skipping", exc)
                    continue
                _exp_tokens = getattr(self.llm, "tokens_used", 0) - _tokens_before
                logger.info("forge │  tokens    : %d", _exp_tokens)

                # Empty changes = agent says converged
                if not decision.mutation.get("changes"):
                    logger.info("forge │  agent returned empty mutation — converged.")
                    break

                logger.info(
                    "forge ┌─ experiment %d/%d",
                    exp_n,
                    self.cfg.effective_max_experiments(),
                )
                logger.info("forge │  rationale : %s", decision.rationale)
                logger.info("forge │  mutation  : %s", decision.mutation.get("changes", {}))

                # Reject mutations that exactly match a previous CRASH or FAIL attempt.
                # Re-ask the agent up to 2 times before logging a dup and moving on,
                # so a blocked mutation doesn't silently waste an experiment slot.
                proposed_changes = decision.mutation.get("changes", {})
                _dup_retries = 0
                while True:
                    _already_tried = self._find_duplicate(history, proposed_changes, current_recipe)
                    if not _already_tried:
                        break
                    if _dup_retries >= 2:
                        logger.warning(
                            "forge │  agent stuck on duplicate after %d retries — "
                            "logging dup and moving on",
                            _dup_retries,
                        )
                        exp = Experiment(
                            id=f"dup-{len(history)}",
                            recipe=current_recipe,
                            agent_decision=decision,
                            score=0.0,
                            kept=False,
                        )
                        run_handle.append(exp)
                        history = run_handle.history()
                        decision = None
                        break
                    _dup_retries += 1
                    logger.warning(
                        "forge │  duplicate mutation %s (retry %d/2) — re-asking agent",
                        proposed_changes,
                        _dup_retries,
                    )
                    try:
                        from aevyra_forge import agent as agent_mod

                        decision = agent_mod.propose_next_experiment(
                            history=history,
                            playbook=self.playbook,
                            current_recipe=current_recipe,
                            workload=self.workload,
                            llm=self.llm,
                        )
                    except Exception as exc:
                        logger.warning("forge │  agent retry failed: %s", exc)
                        decision = None
                        break
                    proposed_changes = decision.mutation.get("changes", {}) if decision else {}

                if decision is None or not decision.mutation.get("changes"):
                    continue

                # Apply mutation
                try:
                    from aevyra_forge import config as config_mod

                    candidate = config_mod.mutate(current_recipe, decision.mutation)
                except (ValueError, NotImplementedError) as exc:
                    logger.warning("Mutation rejected: %s", exc)
                    # Log a failed experiment so the agent sees this region is invalid
                    exp = Experiment(
                        id=f"rej-{len(history)}",
                        recipe=current_recipe,
                        agent_decision=decision,
                        score=0.0,
                        kept=False,
                    )
                    run_handle.append(exp)
                    history = run_handle.history()
                    continue

                # Run experiment
                exp = self._run_one(candidate, agent_decision=decision)
                exp.llm_tokens = _exp_tokens

                # Keep or revert
                improvement_threshold = best_score * (1 + self.cfg.min_improvement_pct / 100)
                p99 = exp.bench_result.p99_latency_ms if exp.bench_result else 0.0
                dur = exp.duration_s
                if exp.score is not None and exp.score > improvement_threshold:
                    exp.kept = True
                    gain = 100 * (exp.score - best_score) / max(best_score, 1e-9)
                    current_recipe = candidate
                    best_score = exp.score
                    logger.info(
                        "forge └─ ✓ KEPT      score=%.1f tok/s  p99=%.0fms  +%.1f%%  duration=%.0fs  llm=%d tok",
                        exp.score,
                        p99,
                        gain,
                        dur,
                        exp.llm_tokens,
                    )
                else:
                    exp.kept = False
                    logger.info(
                        "forge └─ ✗ REVERTED  score=%.1f tok/s  p99=%.0fms  best=%.1f  duration=%.0fs  llm=%d tok",
                        exp.score or 0.0,
                        p99,
                        best_score,
                        dur,
                        exp.llm_tokens,
                    )

                run_handle.append(exp)
                history = run_handle.history()
                self._print_table(history)

        finally:
            self._stop_runner()

        best_exp = run_handle.best()
        best_recipe = best_exp.recipe if best_exp else baseline_recipe
        baseline_score = history[0].score or 0.0
        total_gain = 100 * (best_score - baseline_score) / max(baseline_score, 1e-9)
        elapsed = time.time() - self._run_start
        kept_count = sum(1 for e in history if e.kept)
        total_llm_tokens = sum(e.llm_tokens for e in history)
        logger.info("forge ══════════════════════════════════════════")
        logger.info("forge   total experiments : %d", len(history))
        logger.info("forge   kept              : %d", kept_count)
        logger.info("forge   baseline score    : %.1f tok/s", baseline_score)
        logger.info("forge   best score        : %.1f tok/s  (+%.1f%%)", best_score, total_gain)
        logger.info("forge   wall time         : %.0f min", elapsed / 60)
        logger.info("forge   llm tokens used   : %d", total_llm_tokens)
        logger.info("forge   best recipe gen   : %d  id=%s", best_recipe.generation, best_recipe.id)
        logger.info("forge ══════════════════════════════════════════")

        # Mark run as cleanly completed so it won't appear in find_incomplete_run()
        run_handle.save_completion(
            best_score=best_score,
            n_kept=kept_count,
            n_total=len(history),
            wall_time_s=elapsed,
        )

        analysis = self._generate_analysis(history, baseline_score, best_score, elapsed)
        if analysis:
            print("\n" + "─" * 60)
            print("  Forge Analysis")
            print("─" * 60)
            print(analysis)
            print("─" * 60 + "\n")

        return best_recipe, history

    def resume(self) -> tuple[Recipe, list[Experiment]]:
        """Continue the most recent interrupted run, or start fresh if none found.

        Finds the latest run directory that has experiments but no
        ``completed.json`` and picks up from where it left off.  Falls back
        to :meth:`run` when no incomplete run exists.
        """
        import time

        from aevyra_forge.result import ForgeStore

        # Locate the interrupted run
        if isinstance(self.store, ForgeStore):
            run_handle = self.store.find_incomplete_run()
            if run_handle is None:
                logger.warning("forge │  no interrupted run found — starting fresh")
                return self.run()
        else:
            run_handle = self.store  # type: ignore[assignment]

        self._run_handle = run_handle

        history = run_handle.history()
        if not history:
            logger.warning("forge │  run dir is empty — starting fresh")
            return self.run()

        best_exp = run_handle.best()
        if best_exp is None:
            logger.warning("forge │  no kept experiments found — starting fresh")
            return self.run()

        self._run_start = time.time()
        self._runner = None
        self._runner_args = []
        current_recipe = best_exp.recipe
        best_score = best_exp.score or 0.0
        current_layer = self._first_layer()

        logger.info(
            "forge │  resuming run %s — %d experiments, best=%.1f tok/s",
            run_handle.run_id,
            len(history),
            best_score,
        )

        try:
            while not self._is_converged(history) and not self._budget_exhausted(history):
                if self.cfg.layer_escalation:
                    current_layer = self._should_escalate(history, current_layer)

                exp_n = len(history)
                logger.info(
                    "forge │  experiment %d/%d — asking agent...",
                    exp_n,
                    self.cfg.effective_max_experiments(),
                )

                try:
                    from aevyra_forge import agent as agent_mod

                    decision = agent_mod.propose_next_experiment(
                        history=history,
                        playbook=self.playbook,
                        current_recipe=current_recipe,
                        workload=self.workload,
                        llm=self.llm,
                    )
                except Exception as exc:
                    logger.warning("forge │  agent call failed: %s — skipping", exc)
                    continue

                if not decision.mutation.get("changes"):
                    logger.info("forge │  agent returned empty mutation — converged.")
                    break

                proposed_changes = decision.mutation.get("changes", {})
                _already_tried = self._find_duplicate(history, proposed_changes, current_recipe)
                if _already_tried:
                    logger.warning("forge │  skipping duplicate mutation %s", proposed_changes)
                    continue

                try:
                    from aevyra_forge import config as config_mod

                    candidate = config_mod.mutate(current_recipe, decision.mutation)
                except (ValueError, NotImplementedError) as exc:
                    logger.warning("forge │  mutation rejected: %s", exc)
                    exp = Experiment(
                        id=f"rej-{len(history)}",
                        recipe=current_recipe,
                        agent_decision=decision,
                        score=0.0,
                        kept=False,
                    )
                    run_handle.append(exp)
                    history = run_handle.history()
                    continue

                exp = self._run_one(candidate, agent_decision=decision)

                improvement_threshold = best_score * (1 + self.cfg.min_improvement_pct / 100)
                if exp.score is not None and exp.score > improvement_threshold:
                    exp.kept = True
                    current_recipe = candidate
                    best_score = exp.score
                else:
                    exp.kept = False

                run_handle.append(exp)
                history = run_handle.history()
                self._print_table(history)

        finally:
            self._stop_runner()

        best_exp = run_handle.best()
        best_recipe = best_exp.recipe if best_exp else current_recipe
        elapsed = time.time() - self._run_start
        kept_count = sum(1 for e in history if e.kept)
        run_handle.save_completion(
            best_score=best_score,
            n_kept=kept_count,
            n_total=len(history),
            wall_time_s=elapsed,
        )
        return best_recipe, history

    def _ensure_runner(self, recipe: Recipe) -> "VLLMRunner":
        """Return a healthy VLLMRunner for *recipe*, restarting only when necessary.

        Restart is triggered when:
        - No server is currently running.
        - The vLLM argv for the new recipe differs from the running one.
        - The running process has died (``is_healthy()`` returns False).

        In dry-run mode a lightweight stub runner is always returned; the
        server is never actually started.
        """
        from aevyra_forge.runner import VLLMRunner, build_vllm_args

        new_args = build_vllm_args(recipe) if not self.cfg.dry_run else []

        runner: VLLMRunner | None = getattr(self, "_runner", None)
        current_args: list[str] = getattr(self, "_runner_args", [])

        need_restart = (
            runner is None
            or new_args != current_args
            or (not self.cfg.dry_run and not runner.is_healthy())
        )

        if need_restart:
            if runner is not None:
                logger.info("forge │  vLLM restarting (config changed)")
                runner.stop()
            else:
                logger.info("forge │  vLLM starting")
            run_dir = self._run_handle.path if self._run_handle else Path(".")
            runner = VLLMRunner(
                recipe,
                run_dir,
                startup_timeout_s=self.cfg.vllm_startup_timeout_s,
                dry_run=self.cfg.dry_run,
            )
            runner.start()
            self._runner: VLLMRunner | None = runner
            self._runner_args: list[str] = new_args
        else:
            logger.info("forge │  vLLM reused (args unchanged)")

        return runner  # type: ignore[return-value]

    def _stop_runner(self) -> None:
        """Stop the persistent runner if one is running."""
        runner = getattr(self, "_runner", None)
        if runner is not None:
            runner.stop()
            self._runner = None
            self._runner_args = []

    def _run_one(
        self,
        recipe: Recipe,
        *,
        agent_decision: "AgentDecision | None",
    ) -> Experiment:
        """Ensure vLLM is running for *recipe*, benchmark, score.

        Never raises — failures are captured in BenchResult.
        The server is kept alive after this call; ``_stop_runner`` tears it
        down at the end of the full run.
        """
        import time

        from aevyra_forge.bench import benchmark, score as bench_score, warmup

        t_start = time.time()
        exp = Experiment(
            id=recipe.id,
            recipe=recipe,
            agent_decision=agent_decision,
            started_at=t_start,
        )

        try:
            runner = self._ensure_runner(recipe)
            if not self.cfg.dry_run:
                warmup(server_url=runner.url(), workload=self.workload)
            bench_result = benchmark(
                server_url=runner.url(),
                workload=self.workload,
                recipe_id=recipe.id,
                workload_id=self.workload.metadata.get("id", "default"),
                accuracy_check=True,
                timeout_s=600,
                dry_run=self.cfg.dry_run,
            )
        except Exception as exc:
            error_str = str(exc)
            logger.error("Runner/bench failed for recipe %s: %s", recipe.id, error_str)
            # Stop the failed runner so log file handles and tee thread are cleaned up,
            # then mark it dead so the next experiment forces a fresh start.
            old_runner = getattr(self, "_runner", None)
            if old_runner is not None:
                try:
                    old_runner.stop()
                except Exception:
                    pass
            self._runner = None
            self._runner_args = []

            # vLLM suggests a safe max_model_len in the OOM message — apply it
            # so the NEXT experiment starts with a working context length.
            import re as _re

            _m = _re.search(r"estimated maximum model length is (\d+)", error_str)
            if _m:
                suggested = int(_m.group(1))
                min_ctx = self.workload.min_context_tokens()
                if suggested >= min_ctx:
                    logger.info(
                        "forge │  applying vLLM-suggested max_model_len=%d to current recipe",
                        suggested,
                    )
                    import copy as _copy

                    new_cfg = _copy.deepcopy(recipe.config)
                    new_cfg.max_model_len = suggested
                    # Update the running recipe so subsequent experiments inherit it
                    recipe = _copy.deepcopy(recipe)
                    recipe.config = new_cfg
            bench_result = BenchResult(
                throughput_tokens_per_sec=0.0,
                p50_latency_ms=0.0,
                p99_latency_ms=0.0,
                ttft_ms=0.0,
                tpot_ms=0.0,
                peak_vram_mb=0,
                max_concurrent_seqs=0,
                accuracy_score=None,
                accuracy_delta_vs_baseline=None,
                recipe_id=recipe.id,
                workload_id=self.workload.metadata.get("id", "default"),
                bench_duration_s=time.time() - t_start,
                status="CRASH",
                error=str(exc),
            )

        t_end = time.time()
        exp.bench_result = bench_result
        exp.score = bench_score(bench_result, accuracy_floor=self.cfg.accuracy_floor)
        exp.duration_s = t_end - t_start
        exp.ended_at = t_end
        return exp

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _run_quant_layer(
        self,
        *,
        current_recipe: "Recipe",
        best_score: float,
        run_handle: "ForgeRun",
        history: "list[Experiment]",
    ) -> "tuple[Recipe, float, list[Experiment]]":
        """Agent-driven Layer 2 quantization pass.

        The agent decides which method to try next (one LLM call per attempt),
        informed by hardware, workload, and the full L1 + L2 history so far.
        The loop continues until the agent returns empty changes, all methods
        are exhausted, or the budget runs out.

        Calibration errors are caught and logged as failed experiments so the
        agent sees them and can pick a different method — users never see raw
        llmcompressor stack traces.

        Returns the updated (current_recipe, best_score, history) tuple.
        """
        import copy
        import time
        import uuid
        from pathlib import Path as _Path

        from aevyra_forge import quant as quant_mod
        from aevyra_forge.agent import AgentDecision, AgentError
        from aevyra_forge.recipe import QuantRecipe

        # Hardware-gated methods — only offer what this GPU can run.
        # Order: int8 before int4_awq so the safer method runs in the same
        # process first; int4_awq (which mutates llmcompressor global state)
        # runs in its own subprocess via quantize_subprocess anyway, but
        # ordering provides belt-and-suspenders isolation.
        space = quant_mod.search_space(current_recipe.hardware, current_recipe.model)
        _method_order = ["int8", "int4_awq", "fp8_e4m3_dynamic", "fp8_e4m3"]
        available_methods: list[str] = sorted(
            space.get("method", []),
            key=lambda m: _method_order.index(m) if m in _method_order else 99,
        )

        logger.info(
            "forge │  ── Layer 2: quantization (agent-driven, %d methods available: %s)",
            len(available_methods),
            ", ".join(available_methods),
        )

        _agent_retries = 0
        _MAX_AGENT_RETRIES = 3

        while not self._budget_exhausted(history):
            # Already-tried methods (successful calibration + bench, regardless of kept)
            tried_methods = {
                e.agent_decision.mutation.get("changes", {}).get("method")
                for e in history
                if e.agent_decision
                and e.agent_decision.mutation.get("layer") == "quant"
                and not e.id.startswith("quant-fail-")  # calibration failures are retryable
            }
            # Methods that have failed calibration at least once — don't retry
            # indefinitely; one retry is enough to rule out transient errors.
            failed_methods = {
                e.agent_decision.mutation.get("changes", {}).get("method")
                for e in history
                if e.agent_decision
                and e.agent_decision.mutation.get("layer") == "quant"
                and e.id.startswith("quant-fail-")
            }
            remaining = [m for m in available_methods if m not in tried_methods and m not in failed_methods]
            if not remaining:
                logger.info("forge │  L2 all available methods tried — exiting quant layer")
                break

            # Ask the agent which method to try
            logger.info("forge │  L2 asking agent (%d methods remaining)...", len(remaining))
            l1_best_exp = next(
                (e for e in reversed(history) if e.kept and e.agent_decision
                 and e.agent_decision.mutation.get("layer") == "config"),
                history[0] if history else None,
            )
            l1_throughput = (
                l1_best_exp.bench_result.throughput_tokens_per_sec
                if l1_best_exp and l1_best_exp.bench_result else 0.0
            )

            try:
                from aevyra_forge import agent as agent_mod

                decision = agent_mod.propose_quant_experiment(
                    history=history,
                    available_methods=remaining,
                    hardware=current_recipe.hardware.label(),
                    model=current_recipe.model,
                    workload=self.workload,
                    llm=self.llm,
                    l1_best_score=best_score,
                    l1_best_throughput=l1_throughput,
                )
                _agent_retries = 0
            except (AgentError, Exception) as exc:
                _agent_retries += 1
                logger.warning(
                    "forge │  L2 agent call failed (%d/%d): %s",
                    _agent_retries, _MAX_AGENT_RETRIES, exc,
                )
                if _agent_retries >= _MAX_AGENT_RETRIES:
                    logger.warning("forge │  L2 agent failed too many times — exiting quant layer")
                    break
                continue

            # Empty changes = agent signals Layer 2 is done
            chosen_method = decision.mutation.get("changes", {}).get("method")
            if not chosen_method:
                logger.info("forge │  L2 agent returned empty changes — exiting quant layer")
                break

            logger.info("forge │  L2 agent chose: %s — %s", chosen_method, decision.rationale)

            target_quant = QuantRecipe(method=chosen_method, kv_cache_quant="none")

            # Fast path: pre-quantized checkpoint on HF Hub
            pre_q = quant_mod.would_use_pre_quantized(current_recipe.model, target_quant)
            if pre_q:
                logger.info("forge │  L2 [%s] pre-quantized shortcut: %s", chosen_method, pre_q)
                quant_model_id = pre_q
            else:
                cost_s = quant_mod.estimated_quant_cost_s(current_recipe, target_quant)
                logger.info(
                    "forge │  L2 [%s] no shortcut — calibrating (~%.0fs)", chosen_method, cost_s
                )
                # Stop vLLM before calibration so it releases VRAM — accelerate
                # will otherwise partially offload the calibration model to CPU,
                # causing tensor device mismatches during forward passes.
                self._stop_runner()
                import gc as _gc
                import torch as _torch
                _gc.collect()
                if _torch.cuda.is_available():
                    _torch.cuda.empty_cache()

                t0 = time.time()
                cache_dir = _Path(".forge/quant_cache")
                try:
                    from aevyra_forge.quantize import quantize_subprocess

                    checkpoint_path = quantize_subprocess(
                        model=current_recipe.model,
                        target=target_quant,
                        calibration_jsonl=_Path(self.workload_path) if self.workload_path else None,
                        cache_dir=cache_dir,
                    )
                    quant_model_id = str(checkpoint_path)
                    logger.info(
                        "forge │  L2 [%s] calibration done in %.0fs → %s",
                        chosen_method, time.time() - t0, checkpoint_path,
                    )
                except Exception as exc:
                    elapsed = time.time() - t0
                    logger.warning(
                        "forge │  L2 [%s] calibration failed after %.0fs: %s",
                        chosen_method, elapsed, exc,
                    )
                    fail_exp = Experiment(
                        id=f"quant-fail-{chosen_method}-{len(history)}",
                        recipe=current_recipe,
                        agent_decision=decision,
                        bench_result=BenchResult(
                            throughput_tokens_per_sec=0.0,
                            p50_latency_ms=0.0,
                            p99_latency_ms=0.0,
                            ttft_ms=0.0,
                            tpot_ms=0.0,
                            peak_vram_mb=0,
                            max_concurrent_seqs=0,
                            accuracy_score=None,
                            accuracy_delta_vs_baseline=None,
                            recipe_id=current_recipe.id,
                            workload_id=self.workload.metadata.get("id", "default"),
                            bench_duration_s=elapsed,
                            status="CRASH",
                            error=str(exc),
                        ),
                        score=0.0,
                        kept=False,
                    )
                    run_handle.append(fail_exp)
                    history = run_handle.history()
                    continue  # agent will see the failure and pick a different method

            # Benchmark the quantized model.
            # Lower gpu_memory_utilization slightly for quant bench — the
            # calibration model may leave residual CUDA allocator state that
            # gc+empty_cache can't fully reclaim, so we need a small buffer.
            quant_recipe = copy.deepcopy(current_recipe)
            quant_recipe.model = quant_model_id
            quant_recipe.quant = target_quant
            quant_recipe.parent_id = current_recipe.id
            quant_recipe.generation = current_recipe.generation + 1
            quant_recipe.id = str(uuid.uuid4())[:8]
            if quant_recipe.config.gpu_memory_utilization > 0.85:
                quant_recipe.config.gpu_memory_utilization = 0.85

            exp = self._run_one(quant_recipe, agent_decision=decision)

            improvement_threshold = best_score * (1 + self.cfg.min_improvement_pct / 100)
            if exp.score is not None and exp.score > improvement_threshold:
                exp.kept = True
                gain = 100 * (exp.score - best_score) / max(best_score, 1e-9)
                current_recipe = quant_recipe
                best_score = exp.score
                logger.info(
                    "forge │  L2 [%s] ✓ KEPT  score=%.1f  +%.1f%% over L1 best",
                    chosen_method, exp.score, gain,
                )
            else:
                exp.kept = False
                logger.info(
                    "forge │  L2 [%s] ✗ no improvement (score=%.1f vs best=%.1f)",
                    chosen_method, exp.score or 0.0, best_score,
                )

            run_handle.append(exp)
            history = run_handle.history()
            self._print_table(history)

        return current_recipe, best_score, history

    def _first_layer(self) -> str:
        """Return the first non-skipped layer (respects --skip-config)."""
        for layer in ["config", "quant", "kernel"]:
            if layer not in self.cfg.skip_layers:
                return layer
        return "config"  # fallback — orchestrator will terminate immediately

    def _should_escalate(self, history: list[Experiment], current_layer: str) -> str:
        """Return the layer to use for the next experiment.

        Returns ``current_layer`` if no escalation is warranted, or
        the next layer up if Amdahl says so. Layer order:
        ``config`` → ``quant`` → ``kernel``.

        Escalation rule: if the last ``convergence_window`` config experiments
        are all kept=False, the config layer has saturated → move to quant.
        quant → kernel follows the same pattern. v0.2+ only; for now quant
        and kernel are stubs, so we stay on config.
        """
        _layer_order = ["config", "quant", "kernel"]
        if not self.cfg.layer_escalation:
            return current_layer

        idx = _layer_order.index(current_layer) if current_layer in _layer_order else 0
        if idx >= len(_layer_order) - 1:
            return current_layer  # already at kernel level

        # Count all experiments at current layer
        layer_exps = [
            e
            for e in history
            if e.agent_decision and e.agent_decision.mutation.get("layer") == current_layer
        ]
        recent = layer_exps[-self.cfg.convergence_window :]

        # Per-layer budget: escalate immediately if the cap is reached
        layer_cap = self.cfg.max_experiments_per_layer.get(current_layer)
        if layer_cap is not None and len(layer_exps) >= layer_cap:
            next_layer = _layer_order[idx + 1]
            while next_layer in self.cfg.skip_layers:
                next_idx = _layer_order.index(next_layer) + 1
                if next_idx >= len(_layer_order):
                    return current_layer
                next_layer = _layer_order[next_idx]
            logger.info(
                "Layer %s hit per-layer cap (%d experiments) — escalating to %s",
                current_layer,
                layer_cap,
                next_layer,
            )
            return next_layer

        if len(recent) >= self.cfg.convergence_window and not any(e.kept for e in recent):
            next_layer = _layer_order[idx + 1]
            # Honour user's skip list — jump over skipped layers
            while next_layer in self.cfg.skip_layers:
                next_idx = _layer_order.index(next_layer) + 1
                if next_idx >= len(_layer_order):
                    logger.info(
                        "Layer %s saturated but all remaining layers are skipped — stopping.",
                        current_layer,
                    )
                    return current_layer
                next_layer = _layer_order[next_idx]
            logger.info(
                "Layer %s saturated (%d consecutive non-improvements) — escalating to %s",
                current_layer,
                self.cfg.convergence_window,
                next_layer,
            )
            return next_layer

        return current_layer

    def _is_converged(self, history: list[Experiment]) -> bool:
        """True iff the last ``convergence_window`` experiments haven't
        improved the score by ``min_improvement_pct``.

        Rejected (rej-) and duplicate-skipped (dup-) entries are excluded
        from the window — they don't represent real search attempts and
        shouldn't cause premature convergence.
        """
        real = [e for e in history if not e.id.startswith(("rej-", "dup-"))]
        if len(real) < self.cfg.convergence_window:
            return False

        recent = real[-self.cfg.convergence_window :]
        # If any experiment in the window was kept, we haven't converged
        if any(e.kept for e in recent):
            return False

        # Also check if all scores are essentially the same
        scores = [e.score for e in recent if e.score is not None]
        if not scores:
            return False

        best_in_window = max(scores)
        baseline_best = max(
            (e.score for e in history if e.kept and e.score is not None),
            default=0.0,
        )
        if baseline_best <= 0:
            return False

        improvement = (best_in_window - baseline_best) / baseline_best * 100
        if improvement < self.cfg.min_improvement_pct:
            logger.info(
                "Convergence detected: best improvement in last %d experiments = %.2f%% < %.1f%%",
                self.cfg.convergence_window,
                improvement,
                self.cfg.min_improvement_pct,
            )
            return True

        return False

    def _budget_exhausted(self, history: list[Experiment]) -> bool:
        """Check experiments, wall-clock, and dollar budgets."""
        import time

        if len(history) >= self.cfg.max_experiments:
            logger.info(
                "Budget exhausted: %d experiments reached (max=%d)",
                len(history),
                self.cfg.max_experiments,
            )
            return True

        run_start = getattr(self, "_run_start", None)
        if run_start is not None:
            elapsed_hours = (time.time() - run_start) / 3600
            if elapsed_hours >= self.cfg.max_wall_clock_hours:
                logger.info(
                    "Budget exhausted: %.2f hours elapsed (max=%.1f)",
                    elapsed_hours,
                    self.cfg.max_wall_clock_hours,
                )
                return True

        if self.cfg.max_dollars is not None:
            tokens_used = getattr(self.llm, "tokens_used", 0)
            # Rough estimate: $3/M input tokens (Sonnet pricing)
            estimated_cost = tokens_used / 1_000_000 * 3.0
            if estimated_cost >= self.cfg.max_dollars:
                logger.info(
                    "Budget exhausted: estimated cost $%.4f >= $%.2f limit",
                    estimated_cost,
                    self.cfg.max_dollars,
                )
                return True

        return False

    def _find_duplicate(
        self,
        history: list[Experiment],
        proposed_changes: dict,
        current_recipe: "Recipe",
    ) -> "Experiment | None":
        """Return a previous experiment that makes re-running proposed_changes pointless.

        Two levels of blocking:

        1. **CRASH / FAIL anywhere** — a mutation that crashes is bad
           regardless of the base recipe (OOM, bad flag, etc.).  Block it.

        2. **REVERTED from the same base recipe** — if we already tried
           max_num_seqs=32 on top of prefix_caching=True and it was worse,
           trying it again from the same base is a waste.  But if the base
           recipe has since changed (e.g. prefix_caching was just enabled),
           the same knob value might behave differently and should be allowed.

        A "same base recipe" match requires that the current recipe's values
        for the proposed fields are identical to the base recipe at the time
        of the past experiment.
        """
        if not proposed_changes:
            return None

        for exp in reversed(history):  # most recent first
            if not exp.agent_decision:
                continue
            past_changes = exp.agent_decision.mutation.get("changes", {})
            if not all(past_changes.get(k) == v for k, v in proposed_changes.items()):
                continue

            br = exp.bench_result

            # Level 1: always block crash/fail — bad regardless of base recipe
            if br and br.status in ("CRASH", "FAIL"):
                return exp
            if exp.score == 0.0 and not exp.kept:
                return exp

            # Level 2: block REVERTED only if this mutation was applied on top of
            # the same base recipe — i.e. the past experiment's parent is the
            # current recipe. If the base has changed (e.g. a new knob was kept
            # since then), the same mutation might behave differently.
            if not exp.kept and br and br.status == "PASS":
                if exp.recipe.parent_id == current_recipe.id:
                    return exp

        return None

    def _print_table(self, history: list[Experiment]) -> None:
        """Print a compact results table to stdout after each experiment."""
        header = f"{'#':>3}  {'score':>8}  {'tok/s':>8}  {'p99ms':>6}  {'kept':>4}  {'mutation'}"
        rows = [header, "─" * 70]
        for i, e in enumerate(history):
            br = e.bench_result
            score_s = f"{e.score:.1f}" if e.score is not None else "-"
            tps_s = f"{br.throughput_tokens_per_sec:.1f}" if br else "-"
            p99_s = f"{br.p99_latency_ms:.0f}" if br else "-"
            kept_s = "✓" if e.kept else "✗"
            if e.agent_decision:
                changes = e.agent_decision.mutation.get("changes", {})
                mut_s = ", ".join(f"{k}={v}" for k, v in changes.items())[:40]
            else:
                mut_s = "baseline"
            rows.append(f"{i:>3}  {score_s:>8}  {tps_s:>8}  {p99_s:>6}  {kept_s:>4}  {mut_s}")
        print("\n" + "\n".join(rows) + "\n")

    def _generate_analysis(
        self,
        history: list[Experiment],
        baseline_score: float,
        best_score: float,
        elapsed_s: float,
    ) -> str:
        """Call the agent LLM to produce a plain-English post-run analysis.

        Returns the analysis string, or an empty string if the LLM call fails.
        """
        try:
            kept = [e for e in history if e.kept]
            reverted = [e for e in history if not e.kept and e.agent_decision is not None]

            # Summarise what mutations were tried
            tried: list[str] = []
            for e in history:
                if e.agent_decision:
                    changes = e.agent_decision.mutation.get("changes", {})
                    for k, v in changes.items():
                        tried.append(f"{k}={v} ({'kept' if e.kept else 'reverted'})")

            tried_str = "; ".join(tried[:20]) or "none"
            improvement_pct = 100 * (best_score - baseline_score) / max(baseline_score, 1e-9)
            hw = self.hardware

            prompt = f"""\
You are analyzing the results of an automated vLLM deployment optimization run.

Hardware: {hw.vendor} {hw.gpu_type} x{hw.count} ({hw.memory_gb_per_gpu} GB VRAM each)
Model: {self.model}
Total experiments: {len(history)}
Kept (improved): {len(kept)}
Reverted: {len(reverted)}
Baseline throughput: {baseline_score:.1f} tok/s
Best throughput: {best_score:.1f} tok/s
Improvement: {improvement_pct:.1f}%
Wall time: {elapsed_s / 60:.0f} min
Mutations tried: {tried_str}

Write a short analysis (4-6 sentences) for the user. Cover:
1. What the results mean (e.g. baseline=best means the hardware is already near its ceiling for this config, or significant gain means chunked prefill / prefix caching helped)
2. Why configs did or didn't move the needle (memory bandwidth ceiling, KV-cache pressure, batch size already optimal, etc.)
3. One or two concrete next steps the user should try (different hardware, real workload instead of synthetic, quantization, speculative decoding, etc.)

Be direct and specific. No bullet points. No markdown headers. Just plain prose."""

            return self.llm(prompt).strip()
        except Exception as exc:
            logger.debug("Post-run analysis failed: %s", exc)
            return ""
