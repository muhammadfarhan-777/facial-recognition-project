import unittest

import numpy as np

from testing.evaluate_lfw_open_set import (
    calibrate_open_set_decision,
    evaluate_open_set_scores,
    build_argument_parser,
    split_test_gallery_probes,
)


class OpenSetEvaluationTests(unittest.TestCase):
    def test_open_set_calibration_defaults_to_crops_and_keeps_full_image_fallback(self):
        parser = build_argument_parser()

        self.assertTrue(parser.parse_args([]).face_crops)
        self.assertTrue(parser.parse_args(["--face-crops"]).face_crops)
        self.assertFalse(parser.parse_args(["--full-images"]).face_crops)

    def test_gallery_and_probe_identity_sets_are_disjoint_and_reproducible(self):
        identities = (
            ["alice"] * 3
            + ["bob"] * 2
            + ["carol"] * 2
            + ["dave"] * 3
        )
        embeddings = np.arange(len(identities) * 4, dtype=np.float64).reshape(
            len(identities), 4
        )

        first = split_test_gallery_probes(
            embeddings, identities, known_identity_count=2, seed=31
        )
        repeated = split_test_gallery_probes(
            embeddings, identities, known_identity_count=2, seed=31
        )

        self.assertEqual(first["gallery_identities"], repeated["gallery_identities"])
        self.assertEqual(
            first["known_probe_identities"],
            repeated["known_probe_identities"],
        )
        self.assertEqual(
            first["unknown_probe_identities"],
            repeated["unknown_probe_identities"],
        )
        self.assertEqual(len(first["gallery_embeddings"]), 2)
        self.assertTrue(
            set(first["gallery_identities"]).isdisjoint(
                first["unknown_probe_identities"]
            )
        )
        self.assertEqual(
            set(first["gallery_identities"]),
            set(first["known_probe_identities"]),
        )

    def test_split_requires_enough_repeated_identities_and_unknowns(self):
        with self.assertRaisesRegex(ValueError, "only 1 test identities"):
            split_test_gallery_probes(
                np.ones((3, 2)),
                ["alice", "alice", "bob"],
                known_identity_count=2,
                seed=1,
            )

        with self.assertRaisesRegex(ValueError, "no identities left outside"):
            split_test_gallery_probes(
                np.ones((4, 2)),
                ["alice", "alice", "bob", "bob"],
                known_identity_count=2,
                seed=1,
            )

    def test_open_set_false_accept_and_reject_rates_use_validation_threshold(self):
        metrics = evaluate_open_set_scores(
            genuine_scores=[0.9, 0.2, 0.4],
            unknown_scores=[0.1, 0.35, 0.6],
            threshold=0.3,
        )

        self.assertAlmostEqual(metrics["false_rejection_rate"], 1 / 3)
        self.assertAlmostEqual(metrics["false_acceptance_rate"], 2 / 3)
        self.assertEqual(metrics["genuine"]["count"], 3)
        self.assertEqual(metrics["unknown_impostor"]["count"], 3)

    def test_open_set_metrics_reject_nonfinite_threshold_and_scores(self):
        with self.assertRaisesRegex(ValueError, "threshold must be finite"):
            evaluate_open_set_scores([0.8], [0.2], float("inf"))
        with self.assertRaisesRegex(ValueError, "non-empty and finite"):
            evaluate_open_set_scores([float("nan")], [0.2], 0.3)

    def test_calibration_uses_validation_open_set_scores_and_identity_gaps(self):
        threshold, minimum_margin = calibrate_open_set_decision(
            known_best_scores=[0.90, 0.90],
            known_score_gaps=[0.50, 0.01],
            known_predictions_correct=[True, True],
            unknown_best_scores=[0.88],
            unknown_score_gaps=[0.001],
        )

        self.assertAlmostEqual(threshold, 0.90)
        self.assertAlmostEqual(minimum_margin, 0.001)

    def test_calibration_rejects_empty_or_invalid_validation_scores(self):
        with self.assertRaisesRegex(ValueError, "non-empty, finite"):
            calibrate_open_set_decision(
                [],
                [],
                [],
                [0.2],
                [0.1],
            )


if __name__ == "__main__":
    unittest.main()
