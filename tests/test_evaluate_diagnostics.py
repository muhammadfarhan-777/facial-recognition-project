import unittest
from collections import Counter
import tempfile
from pathlib import Path

import numpy as np

from testing.evaluate import (
    DEFAULT_CHECKPOINT,
    analyze_identity_pair_similarities,
    build_argument_parser,
    create_identity_balanced_diagnostic_pairs,
    find_best_threshold,
    validate_checkpoint_path,
)


class IdentityBalancedDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.identities = (
            ["alice"] * 2
            + ["bob"] * 9
            + ["carol"] * 3
            + ["dave"]
        )

    def test_pairs_are_reproducible_identity_balanced_and_not_self_pairs(self):
        same_pairs, different_pairs = create_identity_balanced_diagnostic_pairs(
            self.identities, num_pairs=17, seed=42
        )
        repeated_same_pairs, repeated_different_pairs = (
            create_identity_balanced_diagnostic_pairs(
                self.identities, num_pairs=17, seed=42
            )
        )

        np.testing.assert_array_equal(same_pairs, repeated_same_pairs)
        np.testing.assert_array_equal(different_pairs, repeated_different_pairs)

        same_counts = Counter(self.identities[first] for first, _ in same_pairs)
        self.assertLessEqual(max(same_counts.values()) - min(same_counts.values()), 1)
        for first, second in same_pairs:
            self.assertNotEqual(first, second)
            self.assertEqual(self.identities[first], self.identities[second])

        different_counts = Counter()
        for first, second in different_pairs:
            self.assertNotEqual(first, second)
            self.assertNotEqual(self.identities[first], self.identities[second])
            different_counts[self.identities[first]] += 1
            different_counts[self.identities[second]] += 1
        self.assertLessEqual(
            max(different_counts.values()) - min(different_counts.values()), 1
        )

    def test_diagnostics_report_cosines_for_both_pair_types(self):
        rng = np.random.default_rng(7)
        embeddings = rng.normal(size=(len(self.identities), 8))
        embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

        same_scores, different_scores = analyze_identity_pair_similarities(
            embeddings, self.identities, "SYNTHETIC", seed=42
        )

        self.assertEqual(len(same_scores), 2500)
        self.assertEqual(len(different_scores), 2500)
        self.assertTrue(np.all(np.isfinite(same_scores)))
        self.assertTrue(np.all(np.isfinite(different_scores)))
        self.assertTrue(np.all(np.abs(same_scores) <= 1.0 + 1e-6))
        self.assertTrue(np.all(np.abs(different_scores) <= 1.0 + 1e-6))

    def test_label_count_must_match_embedding_count(self):
        with self.assertRaisesRegex(ValueError, "one identity label per row"):
            analyze_identity_pair_similarities(
                np.ones((3, 4)), ["alice", "bob"], "SYNTHETIC"
            )

    def test_checkpoint_argument_accepts_existing_and_margin_specific_paths(self):
        parser = build_argument_parser()
        checkpoint_paths = (
            DEFAULT_CHECKPOINT,
            "models/weights/best_model_hard.pth",
            "models/weights/best_model_easy.pth",
            "models/weights/best_model_semi_hard.pth",
            "models/weights/best_model_semi_hard_margin_0.3.pth",
            "models/weights/best_model_semi_hard_margin_0.4.pth",
        )

        self.assertEqual(parser.parse_args([]).checkpoint, DEFAULT_CHECKPOINT)
        for checkpoint in checkpoint_paths:
            with self.subTest(checkpoint=checkpoint):
                self.assertEqual(
                    parser.parse_args(["--checkpoint", checkpoint]).checkpoint,
                    checkpoint,
                )

    def test_checkpoint_path_must_exist_before_loading(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            existing_checkpoint = Path(temporary_directory) / "model.pth"
            existing_checkpoint.write_bytes(b"checkpoint")
            self.assertIsNone(validate_checkpoint_path(existing_checkpoint))

            missing_checkpoint = Path(temporary_directory) / "missing.pth"
            with self.assertRaisesRegex(
                FileNotFoundError, "Checkpoint file not found.*--checkpoint"
            ):
                validate_checkpoint_path(missing_checkpoint)

    def test_threshold_selection_never_returns_roc_infinity_sentinel(self):
        threshold = find_best_threshold(
            np.asarray([0.5, 0.5, 0.5, 0.5]),
            np.asarray([1, 1, 0, 0]),
        )

        self.assertTrue(np.isfinite(threshold))


if __name__ == "__main__":
    unittest.main()
