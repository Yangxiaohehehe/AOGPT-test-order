# Eval Checkpoint Modes Design

**Goal:** Add a standalone evaluation script that loads an AO-GPT checkpoint, evaluates it on many validation batches under `AR` and `Random` generation orders, and writes per-step loss plots plus tabular outputs.

**Approach:** Keep the implementation separate from training so experiments can be rerun on any checkpoint without modifying `train.py`. Reuse the model's own ordering helpers to ensure per-step loss is computed against the actual order-specific targets rather than the original left-to-right sequence.

**Outputs:** The script will save a mean-only plot, a plot with standard deviation bands, a CSV of per-position summary statistics, and a JSON metadata summary.
