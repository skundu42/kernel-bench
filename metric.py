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


def _finite_nonneg(value: float | int | None) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        return None
    return val


def compute_metrics(rewards: list[dict[str, float | int] | None]) -> dict[str, float | int]:
    """Aggregate per-trial reward dictionaries into dataset-level metrics."""
    n = len(rewards)
    if n == 0:
        return {
            "mean_reward": 0.0,
            "difficulty_weighted_reward": 0.0,
            "pass_rate": 0.0,
            "compile_rate": 0.0,
            "compile_budget_pass_rate": 0.0,
            "correct_rate": 0.0,
            "anticheat_pass_rate": 0.0,
            "sanitizer_pass_rate": 0.0,
            "memory_pass_rate": 0.0,
            "fast_1_rate": 0.0,
            "fast_1_5_rate": 0.0,
            "fast_2_rate": 0.0,
            "beats_strong_rate": 0.0,
            "fast_strong_1_25_rate": 0.0,
            "fast_strong_1_5_rate": 0.0,
            "fast_strong_2_rate": 0.0,
            "target_hit_rate": 0.0,
            "geomean_speedup_vs_eager": 0.0,
            "geomean_speedup_vs_strong": 0.0,
            "mean_roofline_util": 0.0,
            "mean_compile_sec": 0.0,
            "max_compile_sec": 0.0,
            "mean_timing_cv": 0.0,
            "tier_1_reward": 0.0,
            "tier_2_reward": 0.0,
            "tier_3_reward": 0.0,
            "tier_4_reward": 0.0,
            "tier_1_pass_rate": 0.0,
            "tier_2_pass_rate": 0.0,
            "tier_3_pass_rate": 0.0,
            "tier_4_pass_rate": 0.0,
            "crashed_trial_count": 0,
            "num_trials": 0,
        }

    total_reward = 0.0
    weighted_reward_sum = 0.0
    weight_sum = 0.0

    pass_count = 0
    compile_count = 0
    compile_budget_count = 0
    correct_count = 0
    anticheat_count = 0
    sanitizer_count = 0
    memory_count = 0
    fast_1_count = 0
    fast_1_5_count = 0
    fast_2_count = 0
    beats_strong_count = 0
    fast_strong_1_25_count = 0
    fast_strong_1_5_count = 0
    fast_strong_2_count = 0
    target_hit_count = 0
    crashed_trial_count = 0

    eager_speedups: list[float] = []
    strong_speedups: list[float] = []
    roofline_utils: list[float] = []
    compile_secs: list[float] = []
    timing_cvs: list[float] = []

    tier_rewards: dict[int, list[float]] = {1: [], 2: [], 3: [], 4: []}
    tier_passes: dict[int, list[int]] = {1: [], 2: [], 3: [], 4: []}

    for item in rewards:
        if item is None:
            crashed_trial_count += 1
            total_reward += 0.0
            weight_sum += 1.0
            continue

        r_raw = float(item.get("reward", 0.0))
        r = r_raw if math.isfinite(r_raw) else 0.0

        raw_tier = item.get("tier")
        tier: int | None = None
        if raw_tier is not None and not isinstance(raw_tier, bool):
            tier_int = int(raw_tier)
            if tier_int in tier_rewards:
                tier = tier_int

        weight = float(tier) if tier is not None else 1.0

        total_reward += r
        weighted_reward_sum += r * weight
        weight_sum += weight

        compiled_ok = int(bool(item.get("compiled_ok", 0)))
        anticheat_ok = int(bool(item.get("anticheat_ok", 0)))
        sanitizer_ok = int(bool(item.get("sanitizer_ok", 0)))
        compile_budget_ok = int(bool(item.get("compile_budget_ok", 0)))
        correct = int(bool(item.get("correct", 0)))
        memory_ok = int(bool(item.get("memory_ok", 0)))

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
        compile_budget_count += compile_budget_ok
        correct_count += correct
        anticheat_count += anticheat_ok
        sanitizer_count += sanitizer_ok
        memory_count += memory_ok
        pass_count += passed

        c_sec = _finite_nonneg(item.get("compile_elapsed_sec"))
        if c_sec is not None and c_sec > 0.0:
            compile_secs.append(c_sec)

        if passed:
            s_eager = float(item.get("speedup_vs_eager", 0.0))
            s_strong = float(item.get("speedup_vs_strong", 0.0))
            fast_1_count += int(bool(item.get("fast_1", s_eager >= 1.0)))
            fast_1_5_count += int(bool(item.get("fast_1_5", s_eager >= 1.5)))
            fast_2_count += int(bool(item.get("fast_2", s_eager >= 2.0)))
            beats_strong_count += int(bool(item.get("beats_strong", s_strong >= 1.0)))
            fast_strong_1_25_count += int(
                bool(item.get("fast_strong_1_25", s_strong >= 1.25))
            )
            fast_strong_1_5_count += int(
                bool(item.get("fast_strong_1_5", s_strong >= 1.5))
            )
            fast_strong_2_count += int(
                bool(item.get("fast_strong_2", s_strong >= 2.0))
            )
            target_hit_count += int(bool(item.get("target_hit", r >= 1.0)))
            eager_speedups.append(s_eager)
            strong_speedups.append(s_strong)
            roofline_utils.append(float(item.get("roofline_util", 0.0)))
            cv = _finite_nonneg(item.get("timing_cv"))
            if cv is not None:
                timing_cvs.append(cv)

        if tier is not None:
            tier_rewards[tier].append(r)
            tier_passes[tier].append(passed)

    out: dict[str, float | int] = {
        "mean_reward": round(total_reward / n, 6),
        "difficulty_weighted_reward": round(
            weighted_reward_sum / weight_sum if weight_sum > 0 else 0.0, 6
        ),
        "pass_rate": round(pass_count / n, 6),
        "compile_rate": round(compile_count / n, 6),
        "compile_budget_pass_rate": round(compile_budget_count / n, 6),
        "correct_rate": round(correct_count / n, 6),
        "anticheat_pass_rate": round(anticheat_count / n, 6),
        "sanitizer_pass_rate": round(sanitizer_count / n, 6),
        "memory_pass_rate": round(memory_count / n, 6),
        "fast_1_rate": round(fast_1_count / n, 6),
        "fast_1_5_rate": round(fast_1_5_count / n, 6),
        "fast_2_rate": round(fast_2_count / n, 6),
        "beats_strong_rate": round(beats_strong_count / n, 6),
        "fast_strong_1_25_rate": round(fast_strong_1_25_count / n, 6),
        "fast_strong_1_5_rate": round(fast_strong_1_5_count / n, 6),
        "fast_strong_2_rate": round(fast_strong_2_count / n, 6),
        "target_hit_rate": round(target_hit_count / n, 6),
        "geomean_speedup_vs_eager": round(_geomean(eager_speedups), 4),
        "geomean_speedup_vs_strong": round(_geomean(strong_speedups), 4),
        "mean_roofline_util": round(
            sum(roofline_utils) / len(roofline_utils) if roofline_utils else 0.0, 4
        ),
        "mean_compile_sec": round(
            sum(compile_secs) / len(compile_secs) if compile_secs else 0.0, 3
        ),
        "max_compile_sec": round(max(compile_secs) if compile_secs else 0.0, 3),
        "mean_timing_cv": round(
            sum(timing_cvs) / len(timing_cvs) if timing_cvs else 0.0, 4
        ),
        "crashed_trial_count": crashed_trial_count,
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
