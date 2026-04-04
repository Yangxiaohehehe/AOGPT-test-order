import json
import sys
from pathlib import Path
import csv

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from AOGPT import AOGPT, AOGPTConfig
from eval_ckpt_modes import EvalConfig, run_evaluation


def test_run_evaluation_writes_expected_artifacts(tmp_path):
    data_dir = tmp_path / "data" / "toyset"
    data_dir.mkdir(parents=True)
    tokens = np.arange(256, dtype=np.uint16) % 31
    np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="w+", shape=tokens.shape)[:] = tokens

    model_args = dict(
        block_size=8,
        vocab_size=32,
        n_layer=1,
        n_head=1,
        n_embd=8,
        dropout=0.0,
        bias=True,
    )
    model = AOGPT(AOGPTConfig(**model_args))
    ckpt_path = tmp_path / "toy_ckpt.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "model_args": model_args,
            "iter_num": 0,
            "best_val_loss": 0.0,
            "config": {"dataset": "toyset", "model_type": "aogpt"},
        },
        ckpt_path,
    )

    out_dir = tmp_path / "outputs"
    config = EvalConfig(
        ckpt_path=ckpt_path,
        data_dir=data_dir,
        out_dir=out_dir,
        batch_size=4,
        block_size=8,
        num_batches=3,
        swap_pairs=[(1, 5), (2, 6)],
        device="cpu",
        seed=123,
    )

    result = run_evaluation(config)

    assert result["ar_mean"].shape == (8,)
    assert result["random_mean"].shape == (8,)
    assert len(result["random_seed_curves"]) == 5
    for curve in result["random_seed_curves"].values():
        assert curve.shape == (8,)
    assert len(result["swap_curves"]) == 2
    assert result["swap_curves"]["swap_1_5"].shape == (8,)
    assert result["swap_curves"]["swap_2_6"].shape == (8,)
    assert (out_dir / "per_step_loss.png").exists()
    assert (out_dir / "per_step_loss_with_band.png").exists()
    assert (out_dir / "per_step_loss.csv").exists()
    assert (out_dir / "per_step_target_prob.png").exists()
    assert (out_dir / "per_step_target_prob_with_band.png").exists()
    assert (out_dir / "per_step_target_prob.csv").exists()
    assert (out_dir / "per_step_max_prob.png").exists()
    assert (out_dir / "per_step_max_prob_with_band.png").exists()
    assert (out_dir / "per_step_max_prob.csv").exists()
    assert (out_dir / "per_step_entropy.png").exists()
    assert (out_dir / "per_step_entropy_with_band.png").exists()
    assert (out_dir / "per_step_entropy.csv").exists()
    assert (out_dir / "order_distance_to_ar.csv").exists()
    summary_path = out_dir / "summary.json"
    assert summary_path.exists()

    summary = json.loads(summary_path.read_text())
    assert summary["modes"] == ["AR", "Swap", "Random"]
    assert summary["num_batches"] == 3
    assert len(summary["random_seeds"]) == 5
    assert summary["swap_pairs"] == [[1, 5], [2, 6]]
    assert summary["order_distance_to_ar"]["AR"]["kendall_tau_mean"] == 1.0
    assert summary["order_distance_to_ar"]["swap_1_5"]["kendall_tau_mean"] < 1.0
    assert summary["order_distance_to_ar"]["random_seed_stats"]
    assert "target_prob_curve_mean" in summary
    assert "random_target_prob_curve_mean" in summary
    assert "max_prob_curve_mean" in summary
    assert "random_max_prob_curve_mean" in summary
    assert "entropy_curve_mean" in summary
    assert "random_entropy_curve_mean" in summary

    with (out_dir / "per_step_loss.csv").open() as handle:
        reader = csv.reader(handle)
        header = next(reader)
    assert "swap_1_5" in header
    assert "swap_2_6" in header
    random_seed_columns = [column for column in header if column.startswith("random_seed_")]
    assert len(random_seed_columns) == 5
    assert "random_mean" in header
    assert "random_std" in header

    with (out_dir / "per_step_target_prob.csv").open() as handle:
        reader = csv.reader(handle)
        target_header = next(reader)
    assert "swap_1_5" in target_header
    assert "swap_2_6" in target_header
    assert "random_mean" in target_header
    assert "random_std" in target_header

    with (out_dir / "order_distance_to_ar.csv").open() as handle:
        reader = csv.reader(handle)
        distance_header = next(reader)
        rows = list(reader)
    assert distance_header == [
        "order_name",
        "order_type",
        "kendall_tau_mean",
        "kendall_tau_std",
        "kendall_tau_min",
        "kendall_tau_max",
        "num_samples",
    ]
    assert any(row[0] == "AR" for row in rows)
    assert any(row[0] == "swap_1_5" for row in rows)
    assert any(row[0].startswith("random_seed_") for row in rows)
