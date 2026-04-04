# Eval Checkpoint Modes Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a standalone AO-GPT checkpoint evaluation script that compares `AR` and `Random` per-step loss curves averaged over many validation batches.

**Architecture:** Add a script at the repo root that loads the checkpoint, samples validation batches from `val.bin`, computes order-aware per-step losses for both modes, and writes plots plus summaries. Cover the core workflow with a small CPU-only pytest using a tiny synthetic checkpoint and dataset.

**Tech Stack:** Python, PyTorch, NumPy, matplotlib, pytest

---

### Task 1: Add a failing regression test

**Files:**
- Create: `tests/test_eval_ckpt_modes.py`
- Test: `tests/test_eval_ckpt_modes.py`

**Step 1: Write the failing test**

Add a test that creates a tiny synthetic AO-GPT checkpoint and `val.bin`, calls the new evaluation entry point, and asserts that:
- both mode curves have length equal to `block_size`
- the CSV and PNG files are created
- the JSON summary records both `AR` and `Random`

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_eval_ckpt_modes.py -q`
Expected: FAIL because `eval_ckpt_modes.py` does not exist yet.

### Task 2: Implement the evaluation script

**Files:**
- Create: `eval_ckpt_modes.py`

**Step 1: Write minimal implementation**

Implement helpers to:
- load the checkpoint and AO-GPT model
- sample deterministic validation batches from `val.bin`
- compute order-aware per-step losses for `AR` and `Random`
- aggregate mean/std across many batches
- save plots, CSV, and summary JSON

**Step 2: Run targeted test**

Run: `pytest tests/test_eval_ckpt_modes.py -q`
Expected: PASS

### Task 3: Verify with a real invocation

**Files:**
- Create: `eval_results/<run_name>/...`

**Step 1: Run the script on the real checkpoint**

Run the script against `out-wikitext103-random/ckpt.pt` on a small number of validation batches and verify that artifacts are created successfully.
