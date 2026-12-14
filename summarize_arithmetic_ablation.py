#!/usr/bin/env python3
"""Summarize the factorized CUDA arithmetic ablation from per-run logs."""

from __future__ import annotations

import argparse
import csv
import math
import random
import re
import statistics
from pathlib import Path


MODES = ("mode1", "mode3", "mode5", "modeT")
CONFIGS = ("b0", "b0m", "b1", "b2", "b3", "main")
CONFIG_LABELS = {
    "b0": "B0",
    "b0m": "B0--M",
    "b1": "B1",
    "b2": "B2",
    "b3": "B3",
    "main": r"B3+O2+O3",
}
PIPELINE_RE = re.compile(
    r"kem_device_pipeline batch=(?P<batch>\d+) "
    r"keygen_ms=(?P<keygen>[0-9.]+) keygen_ops_s=\d+ "
    r"enc_ms=(?P<enc>[0-9.]+) enc_ops_s=\d+ "
    r"dec_ms=(?P<dec>[0-9.]+) dec_ops_s=\d+ "
    r"ss_mismatches=(?P<mismatches>\d+)"
)


def nearest_rank(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(quantile * len(ordered)) - 1)]


def bootstrap_ratio_ci(numerator: list[float], denominator: list[float],
                      repetitions: int, seed: int) -> tuple[float, float]:
    """Percentile CI for a ratio of independent sample medians."""
    rng = random.Random(seed)
    ratios = []
    for _ in range(repetitions):
        left = statistics.median(
            numerator[rng.randrange(len(numerator))] for _ in numerator
        )
        right = statistics.median(
            denominator[rng.randrange(len(denominator))] for _ in denominator
        )
        ratios.append(left / right)
    return nearest_rank(ratios, 0.025), nearest_rank(ratios, 0.975)


def read_config(root: Path, mode: str, config: str, batch: int,
                expected_runs: int) -> list[dict[str, float]]:
    files = sorted((root / mode).glob(f"{config}-run-*.log"))
    if len(files) != expected_runs:
        raise SystemExit(
            f"{mode}/{config}: expected {expected_runs} run logs, found {len(files)}"
        )
    rows: list[dict[str, float]] = []
    for path in files:
        matches = PIPELINE_RE.findall(path.read_text(encoding="utf-8"))
        if len(matches) != 1:
            raise SystemExit(f"{path}: expected exactly one pipeline record")
        match = PIPELINE_RE.search(path.read_text(encoding="utf-8"))
        assert match is not None
        record = match.groupdict()
        if int(record["batch"]) != batch:
            raise SystemExit(f"{path}: batch {record['batch']} != requested {batch}")
        if int(record["mismatches"]) != 0:
            raise SystemExit(f"{path}: shared-secret mismatch reported")
        row = {
            "keygen": float(record["keygen"]),
            "enc": float(record["enc"]),
            "dec": float(record["dec"]),
        }
        row["total"] = row["keygen"] + row["enc"] + row["dec"]
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--expected-runs", type=int, default=30)
    parser.add_argument("--bootstrap-repetitions", type=int, default=5000)
    args = parser.parse_args()

    summaries: dict[tuple[str, str], dict[str, float | int | str]] = {}
    raw: dict[tuple[str, str], list[dict[str, float]]] = {}
    for mode in MODES:
        previous_median: float | None = None
        baseline_median: float | None = None
        for config in CONFIGS:
            samples = read_config(args.input_dir, mode, config,
                                  args.batch, args.expected_runs)
            raw[(mode, config)] = samples
            total_samples = [row["total"] for row in samples]
            median_total = statistics.median(total_samples)
            mode_index = MODES.index(mode)
            config_index = CONFIGS.index(config)
            seed_base = 0x5A17 + 100 * mode_index + config_index
            if config == "b0":
                speedup_ci = (1.0, 1.0)
                incremental_ci = (1.0, 1.0)
            else:
                speedup_ci = bootstrap_ratio_ci(
                    [row["total"] for row in raw[(mode, "b0")]],
                    total_samples,
                    args.bootstrap_repetitions,
                    seed_base,
                )
                incremental_ci = bootstrap_ratio_ci(
                    [row["total"] for row in raw[(mode, CONFIGS[config_index - 1])]],
                    total_samples,
                    args.bootstrap_repetitions,
                    seed_base + 1,
                )
            if baseline_median is None:
                baseline_median = median_total
            assert baseline_median is not None
            if previous_median is None:
                incremental_speedup = 1.0
                incremental_reduction = 0.0
            else:
                incremental_speedup = previous_median / median_total
                incremental_reduction = (1.0 - median_total / previous_median) * 100.0
            summaries[(mode, config)] = {
                "mode": mode,
                "config": config,
                "label": CONFIG_LABELS[config],
                "batch": args.batch,
                "runs": len(samples),
                "bootstrap_repetitions": args.bootstrap_repetitions,
                "bootstrap_seed": seed_base,
                "keygen_median_ms": statistics.median(r["keygen"] for r in samples),
                "enc_median_ms": statistics.median(r["enc"] for r in samples),
                "dec_median_ms": statistics.median(r["dec"] for r in samples),
                "total_median_ms": median_total,
                "total_p95_ms": nearest_rank(total_samples, 0.95),
                "speedup_over_b0": baseline_median / median_total,
                "speedup_over_b0_ci95_low": speedup_ci[0],
                "speedup_over_b0_ci95_high": speedup_ci[1],
                "incremental_speedup": incremental_speedup,
                "incremental_speedup_ci95_low": incremental_ci[0],
                "incremental_speedup_ci95_high": incremental_ci[1],
                "incremental_reduction_pct": incremental_reduction,
            }
            previous_median = median_total

    csv_path = args.input_dir / "summary.csv"
    fields = list(next(iter(summaries.values())).keys())
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries.values())

    tex_path = args.input_dir / "arithmetic-ablation-rows.tex"
    with tex_path.open("w", encoding="utf-8") as stream:
        for config_index, config in enumerate(CONFIGS):
            cells = []
            for mode in MODES:
                row = summaries[(mode, config)]
                cells.append(
                    f"{float(row['total_median_ms']):.3f} / "
                    f"{float(row['speedup_over_b0']):.3f}"
                )
            ending = r" \\"
            if config_index == len(CONFIGS) - 1:
                ending += r"\bottomrule"
            stream.write(
                f"{CONFIG_LABELS[config]} & " + " & ".join(cells) + ending + "\n"
            )

    print(f"wrote {csv_path}")
    print(f"wrote {tex_path}")
    print("Incremental composite-time reduction by parameter mode:")
    print("  B0-M vs B0: materialization effect for schoolbook")
    print("  B1 vs B0-M: Toom--Cook algorithm effect at materialized ownership")
    print("  B2 vs B1: O1 matrix-product fusion effect")
    print("  B3 vs B2: O4 vector-inner-product fusion effect")
    print("  main vs B3: add O2/O3 KEM-dataflow transformations")
    for mode in MODES:
        effects = []
        for config in CONFIGS[1:]:
            row = summaries[(mode, config)]
            effects.append(f"{config} {float(row['incremental_reduction_pct']):+.2f}%")
        print(f"  {mode}: " + ", ".join(effects))


if __name__ == "__main__":
    main()
