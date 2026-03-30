# Signal Probe Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add a non-destructive eval-time signal propagation probe that attributes future loss to original positions and logs only the four requested core plots.

**Architecture:** Keep the training path unchanged by default. Add a small probe module that consumes sampled orders plus per-step losses, aggregates back into original-position space, and exposes wandb/local-save payloads. Wire it into `train.py` behind config flags and add a minimal AOGPT eval hook to return sampled orders and unreduced step losses.

**Tech Stack:** Python, PyTorch, pytest, wandb, matplotlib/json

---

### Task 1: Add failing tests for probe aggregation

**Files:**
- Create: `tests/test_signal_probe.py`
- Modify: none
- Test: `tests/test_signal_probe.py`

**Step 1: Write the failing test**

Add tests that verify:
- `future_sum_after_step[t] = sum(loss_per_step[t+1:])`
- attribution uses `order[t] -> original position`
- per-chain ranks prefer lower future sums
- `top1` frequency counts the lowest future-sum original position
- edge and middle groups follow the 25/50/25 split

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_signal_probe.py -v`
Expected: FAIL because `signal_probe.py` does not exist yet.

**Step 3: Write minimal implementation**

Create pure helper functions in `signal_probe.py` for chain-level metrics and dataset-level aggregation.

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_signal_probe.py -v`
Expected: PASS

### Task 2: Add AOGPT eval hook for sampled order and per-step loss

**Files:**
- Modify: `AOGPT.py`
- Test: `tests/test_signal_probe.py`

**Step 1: Write the failing test**

Extend tests if needed to validate the returned per-step loss length and order semantics for explicit orders.

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_signal_probe.py -v`

**Step 3: Write minimal implementation**

Add an opt-in forward path that returns:
- sampled or provided `orders`
- unreduced per-step cross-entropy values in generation-step space

Keep default return shape and training behavior unchanged when the probe is off.

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_signal_probe.py -v`

### Task 3: Integrate probe into eval, wandb, and local save

**Files:**
- Modify: `train.py`
- Create: `signal_probe.py`
- Test: `tests/test_signal_probe.py`

**Step 1: Write the failing test**

Prefer focused unit coverage in `tests/test_signal_probe.py` for payload formatting helpers rather than end-to-end training tests.

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_signal_probe.py -v`

**Step 3: Write minimal implementation**

Add config flags:
- `signal_probe`
- `signal_probe_num_batches`
- `signal_probe_eval_only`
- `signal_probe_save_local`
- `signal_probe_wandb`

At eval time:
- sample a bounded number of validation batches
- collect order, per-step loss, future sums, rank, top1
- compute per-position and middle/edge aggregates
- save JSON to `out_dir/signal_probe/`
- log scalars plus tables/images to wandb

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_signal_probe.py -v`

### Task 4: Verify integration safety

**Files:**
- Modify: `train.py`, `AOGPT.py`, `signal_probe.py`
- Test: `tests/test_signal_probe.py`

**Step 1: Run focused tests**

Run: `pytest tests/test_signal_probe.py -v`

**Step 2: Run syntax/import verification**

Run: `python -m py_compile train.py AOGPT.py signal_probe.py`

**Step 3: Optional smoke check**

Run: `python train.py --help`

**Step 4: Summarize exact new flags, outputs, and run command**

