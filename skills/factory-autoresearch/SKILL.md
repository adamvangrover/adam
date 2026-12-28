---
name: factory-autoresearch
description: Autonomous optimization experiment loop for systematically improving measurable engineering or ML metrics (latency, bundle size, test speed, build time, training loss, throughput, accuracy) using isolated git branches, structured JSONL experiment logging, MAD-based confidence scoring, keep-or-revert gating, and clean branch finalization. Use when the user wants to run an optimization loop, benchmark and iterate on performance, or organize multi-experiment improvements into clean mergeable branches.
---
# Factory Autoresearch

Adapted from Factory-AI's `autoresearch` plugin. Runs a disciplined, metric-driven experiment loop: hypothesize, isolate, measure, compare against noise floor, keep improvements, revert regressions, and finalize into clean, independently mergeable changesets.

## When to Use

- Optimizing a concrete, measurable metric (build time, test suite duration, bundle size, tail latency, memory usage, ML validation loss, or throughput).
- Running a structured series of iterative experiments where regressions must be discarded automatically.
- Organizing a noisy exploration branch of kept experiments into clean, conflict-free git branches ready for review.

## Workflow Steps

### Step 1: Define Target, Guardrails, and Baseline

Before making any code change, lock in the experiment contract:

1. **Primary Metric:** One scalar metric and optimization direction (minimize or maximize), plus the exact reproducible benchmark command.
2. **Guardrail Checks:** Tests, typechecks, or accuracy thresholds that must stay green for an experiment to be eligible to keep.
3. **Baseline & Noise Floor:** Run the benchmark multiple times on the unchanged baseline (at least 3 runs when practical) to establish the median baseline and **MAD (Median Absolute Deviation)** noise floor.
4. **Branch Isolation:** Create a dedicated experiment branch (e.g., `autoresearch/<topic>`) so `main` stays untouched.

### Step 2: Execute the Experiment Loop

For each iteration:

1. **Hypothesize:** State one focused, testable change and why it should improve the primary metric. Avoid bundling unrelated edits into a single experiment.
2. **Implement:** Apply the minimal change on the experiment branch.
3. **Verify Guardrails:** Run required tests and linters. If a guardrail fails, revert immediately and log the failure.
4. **Measure:** Run the benchmark command and compare the delta against the MAD noise floor.
5. **Decide (Keep vs. Discard):**
   - **Keep:** Metric improves beyond the noise floor (e.g., greater than 2x MAD) and all guardrails pass. Commit with a concise message citing the metric delta.
   - **Discard:** Metric regresses, stays within noise, or fails a guardrail. Revert the change cleanly.
6. **Log:** Append one structured record to `autoresearch.jsonl` (`experiment_id`, `hypothesis`, `files`, `metric_before`, `metric_after`, `delta_pct`, `confidence_mad`, `status`, `commit_sha`).

### Step 3: Summarize and Group Kept Experiments

At the end of the session:

1. Summarize total experiments run, kept vs. discarded count, and cumulative metric improvement.
2. Group kept commits into logical, coherent changesets where each group represents a single optimization theme and **does not share modified files** with other groups (so each branch can merge independently).
3. Present the proposed grouping to the user for confirmation before finalizing branches. If two groups touch the same file, either merge related groups, split edits cleanly, or ask which takes priority.

### Step 4: Finalize Clean Branches

For each approved group:

1. Branch cleanly from `git merge-base HEAD main` (e.g., `autoresearch/finalize/<group-slug>`).
2. Cherry-pick or checkout only that group's files and commit with a structured summary (metric before/after, percentage delta, confidence multiple vs. noise floor, and experiment IDs).
3. Re-run the benchmark and guardrails on each finalized branch to confirm the gain holds independently.
4. Preserve the original `autoresearch/<topic>` branch intact for full auditability.

## Local Execution Boundary

In chat without a local shell, draft the exact benchmark harness, MAD scoring script, `autoresearch.jsonl` schema, candidate optimization hypotheses, and git finalization commands for the user to run locally, and analyze pasted benchmark outputs between iterations.

## Gotchas

- **Never chase noise:** Treating a 0.5% single-run fluctuation as a win pollutes the codebase with complexity. Always measure against the MAD noise floor.
- **One hypothesis per experiment:** Combining two optimizations hides which one worked and makes clean finalization impossible.
- **Never weaken guardrails:** Deleting tests or skipping validation checks to make a benchmark faster invalidates the experiment.
