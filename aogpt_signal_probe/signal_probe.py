import json
import math
import os
from typing import Dict, List, Optional

import numpy as np
import torch


def build_position_groups(block_size: int) -> Dict[str, List[int]]:
    edge_prefix_end = math.floor(0.25 * block_size)
    edge_suffix_start = math.ceil(0.75 * block_size)
    edge = list(range(edge_prefix_end)) + list(range(edge_suffix_start, block_size))
    middle = list(range(edge_prefix_end, edge_suffix_start))
    return {"edge": edge, "middle": middle}


def compute_future_sum_after_step(loss_per_step: torch.Tensor) -> torch.Tensor:
    future_sum = torch.zeros_like(loss_per_step)
    if loss_per_step.numel() <= 1:
        return future_sum
    reverse_cumsum = torch.cumsum(torch.flip(loss_per_step, dims=[0]), dim=0)
    future_sum[:-1] = torch.flip(reverse_cumsum, dims=[0])[1:]
    return future_sum


def compute_chain_probe_metrics(order: torch.Tensor, loss_per_step: torch.Tensor) -> Dict[str, List[float]]:
    order_list = [int(x) for x in order.tolist()]
    loss_list = [float(x) for x in loss_per_step.tolist()]
    future_sum = compute_future_sum_after_step(loss_per_step).tolist()
    seq_len = len(order_list)

    future_by_position = [0.0] * seq_len
    appearance_step_by_position = [0] * seq_len
    self_loss_by_position = [0.0] * seq_len

    for step, original_position in enumerate(order_list):
        future_by_position[original_position] = float(future_sum[step])
        appearance_step_by_position[original_position] = step
        self_loss_by_position[original_position] = loss_list[step]

    ranked_positions = sorted(range(seq_len), key=lambda pos: (future_by_position[pos], pos))
    rank_by_position = [0.0] * seq_len
    for rank_index, position in enumerate(ranked_positions, start=1):
        rank_by_position[position] = float(rank_index)
    top1_position = ranked_positions[0]

    return {
        "sampled_order": order_list,
        "loss_per_step": loss_list,
        "future_sum_after_step": [float(x) for x in future_sum],
        "future_sum_after_appearance": future_by_position,
        "appearance_step": appearance_step_by_position,
        "self_loss": self_loss_by_position,
        "rank": rank_by_position,
        "top1_position": int(top1_position),
    }


def init_probe_stats(block_size: int) -> Dict[str, object]:
    return {
        "block_size": block_size,
        "num_chains": 0,
        "future_sum_total": [0.0] * block_size,
        "rank_total": [0.0] * block_size,
        "top1_total": [0.0] * block_size,
        "count_total": [0] * block_size,
    }


def aggregate_probe_batch(
    orders: torch.Tensor,
    loss_per_step: torch.Tensor,
    block_size: int,
    stats: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    if stats is None:
        stats = init_probe_stats(block_size)

    for chain_order, chain_loss in zip(orders.detach().cpu(), loss_per_step.detach().float().cpu()):
        chain_metrics = compute_chain_probe_metrics(chain_order, chain_loss)
        stats["num_chains"] += 1
        top1_position = chain_metrics["top1_position"]
        for position in range(block_size):
            stats["future_sum_total"][position] += chain_metrics["future_sum_after_appearance"][position]
            stats["rank_total"][position] += chain_metrics["rank"][position]
            stats["count_total"][position] += 1
        stats["top1_total"][top1_position] += 1.0

    return stats


def _safe_average(total: float, count: float) -> float:
    if count == 0:
        return 0.0
    return float(total) / float(count)


def finalize_probe_stats(
    stats: Dict[str, object],
    global_step: int,
    block_size: int,
    config_meta: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    counts = stats["count_total"]
    future_avg = [_safe_average(total, count) for total, count in zip(stats["future_sum_total"], counts)]
    rank_avg = [_safe_average(total, count) for total, count in zip(stats["rank_total"], counts)]
    top1_freq = [_safe_average(total, stats["num_chains"]) for total in stats["top1_total"]]

    groups = build_position_groups(block_size)
    middle_avg_rank = float(np.mean([rank_avg[pos] for pos in groups["middle"]])) if groups["middle"] else 0.0
    edge_avg_rank = float(np.mean([rank_avg[pos] for pos in groups["edge"]])) if groups["edge"] else 0.0
    middle_minus_edge = middle_avg_rank - edge_avg_rank

    result = {
        "global_step": int(global_step),
        "seq_len": int(block_size),
        "block_size": int(block_size),
        "num_chains": int(stats["num_chains"]),
        "per_position": {
            "avg_future_sum_after_appearance": future_avg,
            "avg_rank": rank_avg,
            "top1_freq": top1_freq,
        },
        "group": {
            "edge_positions": groups["edge"],
            "middle_positions": groups["middle"],
            "middle_avg_rank": middle_avg_rank,
            "edge_avg_rank": edge_avg_rank,
            "middle_minus_edge_avg_rank": middle_minus_edge,
        },
        "summary": {
            "mean_future_sum_after_appearance": float(np.mean(future_avg)) if future_avg else 0.0,
        },
        "config": config_meta or {},
    }
    return result


def build_position_rows(probe_result: Dict[str, object]) -> List[List[float]]:
    future = probe_result["per_position"]["avg_future_sum_after_appearance"]
    rank = probe_result["per_position"]["avg_rank"]
    top1 = probe_result["per_position"]["top1_freq"]
    return [[position, future[position], rank[position], top1[position]] for position in range(len(future))]


def save_probe_result(probe_result: Dict[str, object], output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"signal_probe_step_{probe_result['global_step']}.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(probe_result, handle, indent=2)
    return path


def build_metric_figure(x_values: List[int], y_values: List[float], title: str, y_label: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 4), constrained_layout=True)
    ax.plot(x_values, y_values, linewidth=1.8)
    ax.set_title(title)
    ax.set_xlabel("Original Position")
    ax.set_ylabel(y_label)
    ax.grid(alpha=0.25)
    return fig


def build_history_figure(steps: List[int], values: List[float], title: str, y_label: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    ax.plot(steps, values, marker="o", linewidth=1.8)
    ax.set_title(title)
    ax.set_xlabel("Training Step")
    ax.set_ylabel(y_label)
    ax.grid(alpha=0.25)
    return fig
