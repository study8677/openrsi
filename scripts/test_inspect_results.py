"""Offline standard-library unit tests for scripts/inspect_results.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from inspect_results import (
    compare_ablation_records,
    compare_summary_records,
    index_rows_by_tag,
)


class InspectResultsComparisonTests(unittest.TestCase):
    def _summary(self, **overrides):
        base = {
            "suite": "practice",
            "seed_group": "default",
            "num_cases": 48,
            "total_probes": 100,
            "overall_accuracy": 0.3,
        }
        base.update(overrides)
        return base

    def _ablation(self, **overrides):
        base = {
            "suite": "starter",
            "seed_group": "default",
            "total_probes": 102,
            "official_score": 0.3,
        }
        base.update(overrides)
        return base

    def test_valid_summary_and_ablation_comparisons(self) -> None:
        self.assertAlmostEqual(
            compare_summary_records(
                "summary valid", self._summary(overall_accuracy=0.3), self._summary(overall_accuracy=0.45)
            ),
            15.0,
        )
        # Optional full_credit_probes omitted on both sides stays valid.
        self.assertAlmostEqual(
            compare_ablation_records(
                "ablation valid", self._ablation(official_score=0.3), self._ablation(official_score=0.4)
            ),
            10.0,
        )

    def test_summary_rejects_missing_or_null_required_keys(self) -> None:
        for key in ("suite", "seed_group", "num_cases", "total_probes"):
            left_missing = self._summary()
            del left_missing[key]
            with self.subTest(case=f"left_missing_{key}"):
                with self.assertRaisesRegex(ValueError, f"lbl-s.*missing {key}"):
                    compare_summary_records("lbl-s", left_missing, self._summary())

            right_missing = self._summary()
            del right_missing[key]
            with self.subTest(case=f"right_missing_{key}"):
                with self.assertRaisesRegex(ValueError, f"lbl-s.*missing {key}"):
                    compare_summary_records("lbl-s", self._summary(), right_missing)

            with self.subTest(case=f"both_missing_{key}"):
                with self.assertRaisesRegex(ValueError, f"lbl-s.*missing {key}"):
                    compare_summary_records("lbl-s", left_missing, right_missing)

            with self.subTest(case=f"null_{key}"):
                with self.assertRaisesRegex(ValueError, f"lbl-s.*missing {key}"):
                    compare_summary_records("lbl-s", self._summary(**{key: None}), self._summary(**{key: None}))

    def test_ablation_rejects_missing_or_null_required_keys(self) -> None:
        for key in ("suite", "seed_group", "total_probes"):
            both_missing = self._ablation()
            del both_missing[key]
            with self.subTest(case=f"both_missing_{key}"):
                with self.assertRaisesRegex(ValueError, f"lbl-a.*missing {key}"):
                    compare_ablation_records("lbl-a", both_missing, dict(both_missing))

            with self.subTest(case=f"right_null_{key}"):
                with self.assertRaisesRegex(ValueError, f"lbl-a.*missing {key}"):
                    compare_ablation_records("lbl-a", self._ablation(), self._ablation(**{key: None}))

    def test_mismatch_raises_with_label_and_key(self) -> None:
        with self.assertRaisesRegex(ValueError, "lbl-mm.*mismatched seed_group"):
            compare_summary_records(
                "lbl-mm", self._summary(seed_group="a"), self._summary(seed_group="b")
            )
        with self.assertRaisesRegex(ValueError, "lbl-mm-a.*mismatched total_probes"):
            compare_ablation_records(
                "lbl-mm-a", self._ablation(total_probes=102), self._ablation(total_probes=100)
            )

    def test_duplicate_treatment_tag_rejected_in_both_row_orders(self) -> None:
        for scores in ((0.60, 0.40), (0.40, 0.60)):
            rows = [self._ablation(tag="control", official_score=0.50)] + [
                self._ablation(tag="treatment", official_score=score) for score in scores
            ]
            with self.subTest(scores=scores):
                with self.assertRaisesRegex(ValueError, "Duplicate report tag 'treatment'"):
                    index_rows_by_tag(rows)

    def test_unique_tags_index_and_compare_unchanged(self) -> None:
        by_tag = index_rows_by_tag(
            [
                self._ablation(tag="control", official_score=0.50),
                self._ablation(tag="treatment", official_score=0.60),
            ]
        )
        delta = compare_ablation_records(
            "synthetic", by_tag["control"], by_tag["treatment"]
        )
        self.assertAlmostEqual(delta, 10.0)


if __name__ == "__main__":
    unittest.main()
