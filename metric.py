# /// script
# dependencies = []
# ///
# To add a dependency: uv add --script metric.py <dependency>

"""Harbor custom dataset metric aggregator for kernel-bench."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _geomean(values: list[float]) -> float:
    valid = [v for v in values if math.isfinite(v) and v > 0.0]
    if not valid:
        return 0.0
    return math.exp(sum(math.log(v) for v in valid) / len(valid))


def compute_metrics(rewards: list[dict[str, float | int] | None]) -> dict[str, float | int]:
    """Aggregate per-trial reward dictionaries into dataset-level metrics."""
    n = len(rewards)
    if n == 0:
        return {
            "mean_reward": 0.0,
            "difficulty_weighted_reward": 0.0,
            "pass_rate": 0.0,
            "compile_rate": 0.0,
            "anticheat_pass_rate": 0.0,
            "sanitizer_pass_rate": 0.0,
            "memory_pass_rate": 0.0,
            "fast_1_rate": 0.0,
            "fast_1_5_rate": 0.0,
            "fast_2_rate": 0.0,
            "beats_strong_rate": 0.0,
            "geomean_speedup_vs_eager": 0.0,
            "geomean_speedup_vs_strong": 0.0,
            "mean_roofline_util": 0.0,
            "tier_1_reward": 0.0,
            "tier_2_reward": 0.0,
            "tier_3_reward": 0.0,
            "tier_4_reward": 0.0,
            "tier_1_pass_rate": 0.0,
            "tier_2_pass_rate": 0.0,
            "tier_3_pass_rate": 0.0,
            "tier_4_pass_rate": 0.0,
            "num_trials": 0,
        }

    total_reward = 0.0
    weighted_reward_sum = 0.0
    weight_sum = 0.0

    pass_count = 0
    compile_count = 0
    anticheat_count = 0
    sanitizer_count = 0
    memory_count = 0
    fast_1_count = 0
    fast_1_5_count = 0
    fast_2_count = 0
    beats_strong_count = 0

    eager_speedups: list[float] = []
    strong_speedups: list[float] = []
    roofline_utils: list[float] = []

    tier_rewards: dict[int, list[float]] = {1: [], 2: [], 3: [], 4: []}
    tier_passes: dict[int, list[int]] = {1: [], 2: [], 3: [], 4: []}

    for item in rewards:
        if item is None:
            total_reward += 0.0
            weight_sum += 1.0
            continue

        r = float(item.get("reward", 0.0))
        tier = int(item.get("tier", 1))
        weight = float(max(1, min(4, tier)))

        total_reward += r
        weighted_reward_sum += r * weight
        weight_sum += weight

        compiled_ok = int(item.get("compiled_ok", 0))
        anticheat_ok = int(item.get("anticheat_ok", 0))
        sanitizer_ok = int(item.get("sanitizer_ok", 0))
        compile_budget_ok = int(item.get("compile_budget_ok", 1))
        correct = int(item.get("correct", 0))
        memory_ok = int(item.get("memory_ok", 0))

        passed = int(
            bool(
                compiled_ok
                and anticheat_ok
                and sanitizer_ok
                and compile_budget_ok
                and correct
                and memory_ok
            )
        )

        compile_count += compiled_ok
        anticheat_count += anticheat_ok
        sanitizer_count += sanitizer_ok
        memory_count += memory_ok
        pass_count += passed

        if passed:
            fast_1_count += int(item.get("fast_1", 0))
            fast_1_5_count += int(item.get("fast_1_5", 0))
            fast_2_count += int(item.get("fast_2", 0))
            beats_strong_count += int(item.get("beats_strong", 0))
            eager_speedups.append(float(item.get("speedup_vs_eager", 0.0)))
            strong_speedups.append(float(item.get("speedup_vs_strong", 0.0)))
            roofline_utils.append(float(item.get("roofline_util", 0.0)))

        if tier in tier_rewards:
            tier_rewards[tier].append(r)
            tier_passes[tier].append(passed)

    out: dict[str, float | int] = {
        "mean_reward": round(total_reward / n, 6),
        "difficulty_weighted_reward": round(
            weighted_reward_sum / weight_sum if weight_sum > 0 else 0.0, 6
        ),
        "pass_rate": round(pass_count / n, 6),
        "compile_rate": round(compile_count / n, 6),
        "anticheat_pass_rate": round(anticheat_count / n, 6),
        "sanitizer_pass_rate": round(sanitizer_count / n, 6),
        "memory_pass_rate": round(memory_count / n, 6),
        "fast_1_rate": round(fast_1_count / n, 6),
        "fast_1_5_rate": round(fast_1_5_count / n, 6),
        "fast_2_rate": round(fast_2_count / n, 6),
        "beats_strong_rate": round(beats_strong_count / n, 6),
        "geomean_speedup_vs_eager": round(_geomean(eager_speedups), 4),
        "geomean_speedup_vs_strong": round(_geomean(strong_speedups), 4),
        "mean_roofline_util": round(
            sum(roofline_utils) / len(roofline_utils) if roofline_utils else 0.0, 4
        ),
        "num_trials": n,
    }
    for t in (1, 2, 3, 4):
        tr = tier_rewards[t]
        tp = tier_passes[t]
        out[f"tier_{t}_reward"] = round(sum(tr) / len(tr), 6) if tr else 0.0
        out[f"tier_{t}_pass_rate"] = round(sum(tp) / len(tp), 6) if tp else 0.0
    return out


def main(input_path: Path, output_path: Path) -> None:
    rewards = [
        json.loads(line)
        for line in input_path.read_text().splitlines()
        if line.strip()
    ]
    metrics = compute_metrics(rewards)
    output_path.write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input-path", type=Path, required=True)
    parser.add_argument("-o", "--output-path", type=Path, required=True)
    args = parser.parse_args()
    main(args.input_path, args.output_path)
