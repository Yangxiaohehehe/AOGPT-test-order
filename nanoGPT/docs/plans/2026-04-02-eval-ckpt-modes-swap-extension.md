# Eval Checkpoint Modes Swap Extension Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Extend the AO-GPT checkpoint evaluation script so it can compare AR against one or more custom AR-with-swaps orderings in the same run.

**Architecture:** Keep the current evaluation flow intact and add a custom-order path that builds orders from `--swap_pairs`. Each swap curve will reuse the same sampled validation batches as AR and random-seed evaluation so comparisons stay aligned. Outputs will include the swap curves in the plot, CSV, and JSON summary.

**Tech Stack:** Python, PyTorch, NumPy, matplotlib, pytest

---

### Task 1: Add a failing test for swap-pair evaluation

**Files:**
- Modify: `tests/test_eval_ckpt_modes.py`
- Test: `tests/test_eval_ckpt_modes.py`

**Step 1: Write the failing test**

Add assertions that a config with `swap_pairs=[(1, 5), (2, 6)]` produces:
- two swap curves
- CSV columns for both swap curves
- summary metadata that records the requested swap pairs

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_eval_ckpt_modes.py -q`
Expected: FAIL because swap curve outputs are not implemented yet.

### Task 2: Implement swap-pair order construction

**Files:**
- Modify: `eval_ckpt_modes.py`

**Step 1: Write minimal implementation**

Add helpers to:
- validate and normalize 1-based swap pairs
- build a custom order tensor by applying swaps to AR
- evaluate each swap configuration on the shared validation batches
- include swap curves in plots, CSV, and summary JSON

**Step 2: Run targeted test**

Run: `pytest tests/test_eval_ckpt_modes.py -q`
Expected: PASS

### Task 3: Verify with a real checkpoint smoke run

**Files:**
- Create: `eval_results/<run_name>/...`

**Step 1: Run the script against the real checkpoint with sample swaps**

Run a small evaluation on `out-wikitext103-random/ckpt.pt` with `--swap_pairs 1 5 2 6` and verify the generated artifacts contain the extra swap curves.
