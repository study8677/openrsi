#!/usr/bin/env python3
"""Inspect the checked-in measurements without a provider, GPU or network."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

PREDEFINED_ABLATION_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("Raw 2B: Truncate vs Harness v2", "cell1_raw_trunc", "cell2_raw_harness"),
    ("Flywheel Gen 3: Truncate vs Harness v2", "cell3_fw_trunc", "cell4_dual_loop"),
    ("Co-Evolved Gen 4: Truncate vs Harness v0.2.4", "cell3_gen4_trunc", "cell4_gen4_harness"),
    ("Harness-Equipped: Raw 2B vs Co-Evolved Gen 4", "cell2_raw_harness", "cell4_gen4_harness"),
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _require_matching_metadata(
    label: str,
    left: dict[str, Any],
    right: dict[str, Any],
    keys: tuple[str, ...],
) -> None:
    for key in keys:
        if key not in left or left[key] is None:
            raise ValueError(f"Cannot compare {label}: missing {key} on baseline/control")
        if key not in right or right[key] is None:
            raise ValueError(f"Cannot compare {label}: missing {key} on candidate/treatment")
        if left[key] != right[key]:
            raise ValueError(
                f"Cannot compare {label}: mismatched {key} ({left[key]!r} vs {right[key]!r})"
            )


def compare_summary_records(
    label: str, baseline: dict[str, Any], candidate: dict[str, Any]
) -> float:
    _require_matching_metadata(
        label, baseline, candidate, ("suite", "seed_group", "num_cases", "total_probes")
    )
    return 100.0 * (float(candidate["overall_accuracy"]) - float(baseline["overall_accuracy"]))


def compare_ablation_records(
    label: str, control: dict[str, Any], treatment: dict[str, Any]
) -> float:
    _require_matching_metadata(
        label, control, treatment, ("suite", "seed_group", "total_probes")
    )
    return 100.0 * (float(treatment["official_score"]) - float(control["official_score"]))


def index_rows_by_tag(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Index archived rows by tag, rejecting duplicates.

    A repeated tag would silently overwrite the earlier row, so the
    reported comparison would depend on input row order instead of a
    unique record identity.
    """
    by_tag: dict[str, dict[str, Any]] = {}
    for row in rows:
        tag = row["tag"]
        if tag in by_tag:
            raise ValueError(
                f"Duplicate report tag {tag!r}: "
                "archived comparison rows must have unique tags"
            )
        by_tag[tag] = row
    return by_tag


def describe_pair(label: str, files: tuple[str, str]) -> None:
    baseline, candidate = [
        read_json(ROOT / "harness-rsi/reports" / f"cb_{f}.summary.json") for f in files
    ]
    delta_pts = compare_summary_records(label, baseline, candidate)
    print(f"{label}  |  {baseline['num_cases']} cases, {baseline['total_probes']} probes")
    for name, record in zip(files, (baseline, candidate)):
        print(
            f"  {name}  {record['overall_accuracy']:.4f}  "
            f"95% CI [{record['score_ci_low']:.4f}, {record['score_ci_high']:.4f}]  "
            f"full credit {record['correct_probes']}/{record['total_probes']}"
        )
    print(f"  Delta: {delta_pts:+.2f} points")


def verify_archived_integrity() -> None:
    """Verify split disjointness, denominator compatibility, and negative-case guardrails."""
    # 1. Confirm incompatible comparisons fail closed
    p_v1 = read_json(ROOT / "harness-rsi/reports/cb_practice48_openrsi_v1.summary.json")
    s_v25 = read_json(ROOT / "harness-rsi/reports/cb_stress1024_openrsi_v2_5.summary.json")
    try:
        compare_summary_records("cross-suite guard", p_v1, s_v25)
    except ValueError:
        pass
    else:
        raise AssertionError("Cross-suite summary comparison unexpectedly succeeded")

    # 2. Verify archived flywheel splits (36/6/6) & patch dataset (36 train-only)
    cases: dict[str, set[str]] = defaultdict(set)
    ids: Counter[str] = Counter()
    probes = 0
    with gzip.open(
        ROOT / "model-rsi/data/compactbench_flywheel_v1.jsonl.gz", "rt", encoding="utf-8"
    ) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                ids[row["task_id"]] += 1
                cases[row["split"]].add(row["metadata"]["case_id"])
                probes += len(row["verifier_spec"]["probes"])

    if {k: len(cases[k]) for k in ("train", "val", "held_out")} != {
        "train": 36,
        "val": 6,
        "held_out": 6,
    }:
        raise ValueError(f"Unexpected flywheel split counts: { {k: len(v) for k, v in cases.items()} }")
    if not (
        cases["train"].isdisjoint(cases["val"])
        and cases["train"].isdisjoint(cases["held_out"])
        and cases["val"].isdisjoint(cases["held_out"])
    ):
        raise ValueError("Flywheel split contamination detected")
    if sum(ids.values()) != 732 or len(ids) != 714 or probes != 4659:
        raise ValueError(
            f"Unexpected flywheel counts: rows={sum(ids.values())}, ids={len(ids)}, probes={probes}"
        )

    patch_cases: set[str] = set()
    patch_rows = 0
    with gzip.open(
        ROOT / "model-rsi/data/compactbench_patch_distill_v1.jsonl.gz", "rt", encoding="utf-8"
    ) as f:
        for line in f:
            if line.strip():
                patch_rows += 1
                patch_cases.add(json.loads(line)["case_id"])
    if not patch_cases or not patch_cases.issubset(cases["train"]) or patch_rows != 322:
        raise ValueError(
            f"Patch dataset audit failed: rows={patch_rows}, unique_cases={len(patch_cases)}"
        )

    # 3. Verify predefined starter ablation comparisons share suite/seed_group/total_probes
    ablation_rows = read_json(ROOT / "model-rsi/reports/flywheel_ablation_4way.json")
    by_tag = index_rows_by_tag(ablation_rows)
    for label, ctrl_tag, trt_tag in PREDEFINED_ABLATION_PAIRS:
        compare_ablation_records(label, by_tag[ctrl_tag], by_tag[trt_tag])


def format_history_lines(label: str, hist: list[dict[str, Any]]) -> list[str]:
    promoted = sum(1 for h in hist if h.get("status") == "promoted")
    rejected = sum(1 for h in hist if h.get("status") == "rejected")
    if "Flywheel" in label:
        gen0_3 = [h for h in hist if h.get("generation", -1) <= 3]
        gen4 = [h for h in hist if h.get("generation", -1) >= 4]
        lines = [f"  {label:<36} gens={len(hist)} (promoted={promoted}, rejected={rejected})"]
        if gen0_3:
            best_249 = max(gen0_3, key=lambda h: h.get("held_out_pass_at_1", 0.0))
            lines.append(
                f"    249-probe subset (Gen 0-3): base={gen0_3[0]['held_out_pass_at_1']:.4f} "
                f"peak={best_249['held_out_pass_at_1']:.4f} (Gen {best_249['generation']})"
            )
        for row in gen4:
            lines.append(
                f"    260-probe subset (Gen {row['generation']}): "
                f"held_out={row['held_out_pass_at_1']:.4f} (different shuffled subset; no cross-subset delta)"
            )
        return lines
    best = max(hist, key=lambda h: h.get("held_out_pass_at_1", 0.0))
    return [
        f"  {label:<36} gens={len(hist)} (promoted={promoted}, rejected={rejected}) "
        f"base={hist[0]['held_out_pass_at_1']:.4f} peak={best['held_out_pass_at_1']:.4f}"
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run strict offline integrity checks on archived splits, denominators, and comparisons.",
    )
    args = parser.parse_args()

    describe_pair("Practice (v1 vs v2)", ("practice48_openrsi_v1", "practice48_openrsi_v2"))
    describe_pair("Practice (v1 vs v2.5)", ("practice48_openrsi_v1", "practice48_openrsi_v2_5"))
    describe_pair("Stress / 1,024 tokens", ("stress1024_codex_cli", "stress1024_openrsi_v2_5"))

    print("Starter / 2B model")
    ablation_rows = read_json(ROOT / "model-rsi/reports/flywheel_ablation_4way.json")
    by_tag = index_rows_by_tag(ablation_rows)
    for row in ablation_rows:
        count = row.get("full_credit_probes")
        detail = f"full credit {count}/{row['total_probes']}" if count is not None else "full credit not recorded"
        print(f"  {row['tag']:<24} {row['official_score']:.4f}  {row['total_probes']} probes, {detail}")

    print("Predefined Starter control/ablation deltas (same suite=starter, seed_group=default, 102 probes)")
    for label, ctrl_tag, trt_tag in PREDEFINED_ABLATION_PAIRS:
        delta_pts = compare_ablation_records(label, by_tag[ctrl_tag], by_tag[trt_tag])
        print(
            f"  {label:<44} {by_tag[ctrl_tag]['official_score']:.4f} -> "
            f"{by_tag[trt_tag]['official_score']:.4f} ({delta_pts:+.2f} pts)"
        )

    cases: dict[str, set[str]] = defaultdict(set)
    ids: Counter[str] = Counter()
    probes = 0
    with gzip.open(
        ROOT / "model-rsi/data/compactbench_flywheel_v1.jsonl.gz", "rt", encoding="utf-8"
    ) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                ids[row["task_id"]] += 1
                cases[row["split"]].add(row["metadata"]["case_id"])
                probes += len(row["verifier_spec"]["probes"])
    print(
        "Archived flywheel data  |  "
        + "  ".join(f"{k}: {len(cases[k])} cases" for k in ("train", "val", "held_out"))
    )
    print(f"  {sum(ids.values())} task rows, {len(ids)} original task IDs, {probes} probe occurrences")

    for label, rel in (
        ("Model-RSI Run 1 (Qwen2.5-1.5B)", "model-rsi/reports/evolution_history.json"),
        ("Model-RSI Run 2 (Qwen3.5-2B RLVR)", "model-rsi/reports/qwen35_2b_evolution_history.json"),
        ("Model-RSI Phase 4/4.2 (Flywheel)", "model-rsi/reports/flywheel_evolution_history.json"),
    ):
        hist = read_json(ROOT / rel)
        for line in format_history_lines(label, hist):
            print(line)

    if args.check:
        verify_archived_integrity()
        print("INTEGRITY CHECK PASSED: archived splits, denominators, and control/ablation pairs verified.")

    print("These are saved measurements. No training or inference was run.")


if __name__ == "__main__":
    main()
