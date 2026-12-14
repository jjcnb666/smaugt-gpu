#!/usr/bin/env python3
"""Summarize the O1/O4 on-off experiment with O2/O3 held enabled."""

from __future__ import annotations

import argparse
import csv
import math
import random
import re
import statistics
from pathlib import Path


MODES = ("mode1", "mode3", "mode5", "modeT")
CONFIGS = ("full", "no_o1", "no_o4", "no_o1_o4")
PIPELINE_RE = re.compile(
    r"kem_device_pipeline batch=(?P<batch>\d+) "
    r"keygen_ms=(?P<keygen>[0-9.]+) keygen_ops_s=\d+ "
    r"enc_ms=(?P<enc>[0-9.]+) enc_ops_s=\d+ "
    r"dec_ms=(?P<dec>[0-9.]+) dec_ops_s=\d+ "
    r"ss_mismatches=(?P<mismatches>\d+)"
)


def load_runs(root: Path, mode: str, config: str, batch: int,
              expected_runs: int) -> list[dict[str, float]]:
    paths = sorted((root / mode).glob(f"{config}-run-*.log"))
    if len(paths) != expected_runs:
        raise SystemExit(
            f"{mode}/{config}: expected {expected_runs} logs, found {len(paths)}"
        )
    rows: list[dict[str, float]] = []
    for path in paths:
        matches = list(PIPELINE_RE.finditer(path.read_text(encoding="utf-8")))
        if len(matches) != 1:
            raise SystemExit(f"{path}: expected exactly one device-pipeline record")
        record = matches[0].groupdict()
        if int(record["batch"]) != batch:
            raise SystemExit(f"{path}: batch {record['batch']} != {batch}")
        if int(record["mismatches"]) != 0:
            raise SystemExit(f"{path}: nonzero shared-secret mismatch")
        row = {key: float(record[key]) for key in ("keygen", "enc", "dec")}
        row["total"] = row["keygen"] + row["enc"] + row["dec"]
        rows.append(row)
    return rows


def nearest_rank(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


def bootstrap_latency_ratio_ci(reference: list[float], candidate: list[float],
                               repetitions: int, seed: int) -> tuple[float, float]:
    """Percentile CI for candidate/reference ratio of independent medians."""
    rng = random.Random(seed)
    ratios: list[float] = []
    for _ in range(repetitions):
        ref_median = statistics.median(
            reference[rng.randrange(len(reference))] for _ in reference
        )
        candidate_median = statistics.median(
            candidate[rng.randrange(len(candidate))] for _ in candidate
        )
        ratios.append(candidate_median / ref_median)
    return nearest_rank(ratios, 0.025), nearest_rank(ratios, 0.975)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--expected-runs", type=int, default=10)
    parser.add_argument("--bootstrap-repetitions", type=int, default=5000)
    args = parser.parse_args()

    summary: list[dict[str, float | int | str]] = []
    for mode in MODES:
        rows_by_config = {
            config: load_runs(args.input_dir, mode, config, args.batch,
                              args.expected_runs)
            for config in CONFIGS
        }
        full_median = statistics.median(
            row["total"] for row in rows_by_config["full"]
        )
        for config in CONFIGS:
            runs = rows_by_config[config]
            total_median = statistics.median(row["total"] for row in runs)
            if config == "full":
                ci_low, ci_high = (1.0, 1.0)
            else:
                ci_low, ci_high = bootstrap_latency_ratio_ci(
                    [row["total"] for row in rows_by_config["full"]],
                    [row["total"] for row in runs],
                    args.bootstrap_repetitions,
                    0x0A14 + MODES.index(mode) * 17 + CONFIGS.index(config),
                )
            summary.append({
                "mode": mode,
                "config": config,
                "batch": args.batch,
                "runs": len(runs),
                "keygen_median_ms": statistics.median(r["keygen"] for r in runs),
                "enc_median_ms": statistics.median(r["enc"] for r in runs),
                "dec_median_ms": statistics.median(r["dec"] for r in runs),
                "total_median_ms": total_median,
                "full_speedup_over_config": total_median / full_median,
                "extra_latency_if_disabled_pct":
                    (total_median / full_median - 1.0) * 100.0,
                "extra_latency_ratio_ci95_low": ci_low,
                "extra_latency_ratio_ci95_high": ci_high,
                "bootstrap_repetitions": args.bootstrap_repetitions,
            })

    output = args.input_dir / "summary.csv"
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    latex_rows = args.input_dir / "o1o4-switch-rows.tex"
    config_labels = {
        "full": "O1+O2+O3+O4",
        "no_o1": r"O2+O3+O4 (O1 off)",
        "no_o4": r"O1+O2+O3 (O4 off)",
        "no_o1_o4": r"O2+O3 (O1/O4 off)",
    }
    with latex_rows.open("w", encoding="utf-8") as stream:
        for config_index, config in enumerate(CONFIGS):
            cells = []
            for mode in MODES:
                row = next(row for row in summary
                           if row["mode"] == mode and row["config"] == config)
                cell = f"{float(row['total_median_ms']):.3f}"
                if config != "full":
                    cell += (
                        f" (+{float(row['extra_latency_if_disabled_pct']):.1f}"
                        r"\%)"
                    )
                cells.append(cell)
            ending = r" \\"
            if config_index == len(CONFIGS) - 1:
                ending += r"\bottomrule"
            stream.write(
                f"{config_labels[config]} & " + " & ".join(cells) + ending + "\n"
            )

    print(f"wrote {output}")
    print(f"wrote {latex_rows}")
    print("Median device-resident KeyGen+Encaps+Decaps time; 10 runs per cell")
    for mode in MODES:
        cells = [row for row in summary if row["mode"] == mode]
        print(mode + ": " + ", ".join(
            f"{row['config']}={float(row['total_median_ms']):.3f} ms "
            f"({float(row['extra_latency_if_disabled_pct']):+.1f}% vs full, "
            f"95% CI {100 * (float(row['extra_latency_ratio_ci95_low']) - 1):+.1f}%.."
            f"{100 * (float(row['extra_latency_ratio_ci95_high']) - 1):+.1f}%)"
            for row in cells
        ))


if __name__ == "__main__":
    main()
