#!/usr/bin/env python3
"""Summarize refreshed main-configuration batch-scaling logs."""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
from pathlib import Path


MODES = ("mode1", "mode3", "mode5", "modeT")
BATCHES = (256, 1024, 4096, 16384)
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--expected-runs", type=int, default=30)
    args = parser.parse_args()

    rows = []
    for mode in MODES:
        for batch in BATCHES:
            files = sorted((args.input_dir / mode).glob(f"batch{batch}-run*.log"))
            if len(files) != args.expected_runs:
                raise SystemExit(
                    f"{mode}/batch{batch}: expected {args.expected_runs} logs, got {len(files)}"
                )
            samples = []
            for path in files:
                text = path.read_text(encoding="utf-8")
                matches = list(PIPELINE_RE.finditer(text))
                if len(matches) != 1:
                    raise SystemExit(f"{path}: expected one pipeline record")
                record = matches[0].groupdict()
                if int(record["batch"]) != batch or int(record["mismatches"]):
                    raise SystemExit(f"{path}: invalid batch or shared-secret mismatch")
                values = {key: float(record[key]) for key in ("keygen", "enc", "dec")}
                values["total"] = values["keygen"] + values["enc"] + values["dec"]
                samples.append(values)
            totals = [sample["total"] for sample in samples]
            med_total = statistics.median(totals)
            rows.append({
                "mode": mode,
                "batch": batch,
                "runs": len(samples),
                "keygen_median_ms": statistics.median(s["keygen"] for s in samples),
                "enc_median_ms": statistics.median(s["enc"] for s in samples),
                "dec_median_ms": statistics.median(s["dec"] for s in samples),
                "total_median_ms": med_total,
                "total_p95_ms": nearest_rank(totals, 0.95),
                "composite_millions_s": batch / med_total / 1000.0,
            })

    output = args.input_dir / "summary.csv"
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
