import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from training.batch_triplet_dataset import BatchTripletDataset, PKBatchSampler
from training.train import (
    EpochResult,
    build_argument_parser,
    build_training_datasets,
    run_epoch,
    save_training_history,
    select_strategies,
    strategy_artifact_names,
)
from training.triplet_mining import mine_triplets
from training.triplet_loss import TripletLoss
from training.triplet_dataset import image_transform, training_image_transform


class BatchTripletTrainingTests(unittest.TestCase):
    def test_margin_argument_uses_default_and_custom_values(self):
        parser = build_argument_parser()

        self.assertEqual(parser.parse_args([]).margin, 0.2)
        self.assertEqual(
            parser.parse_args([
                "--strategy", "semi_hard", "--margin", "0.3"
            ]).margin,
            0.3,
        )

    def test_artifact_names_are_unchanged_at_default_margin_and_separated_otherwise(self):
        self.assertEqual(
            strategy_artifact_names("semi-hard", 0.2),
            (
                "best_model_semi_hard.pth",
                "training_history_semi_hard.csv",
                "loss_curve_semi_hard.png",
            ),
        )
        self.assertEqual(
            strategy_artifact_names("semi-hard", 0.3),
            (
                "best_model_semi_hard_margin_0.3.pth",
                "training_history_semi_hard_margin_0.3.csv",
                "loss_curve_semi_hard_margin_0.3.png",
            ),
        )

    def test_long_run_flags_and_artifacts_keep_existing_checkpoint_separate(self):
        parser = build_argument_parser()
        args = parser.parse_args([
            "--strategy", "semi_hard",
            "--margin", "0.3",
            "--p", "16",
            "--k", "2",
            "--epochs", "40",
            "--face-crops",
            "--early-stopping-patience", "7",
            "--lr-scheduler-patience", "3",
            "--artifact-suffix", "40_epochs",
        ])

        self.assertEqual(args.epochs, 40)
        self.assertEqual(args.p, 16)
        self.assertEqual(args.k, 2)
        self.assertTrue(args.face_crops)
        self.assertEqual(args.early_stopping_patience, 7)
        self.assertEqual(args.lr_scheduler_patience, 3)
        self.assertEqual(
            strategy_artifact_names(
                "semi-hard",
                args.margin,
                args.artifact_suffix,
            )[0],
            "best_model_semi_hard_margin_0.3_40_epochs.pth",
        )

    def test_run_epoch_passes_custom_margin_to_miner_and_loss(self):
        embeddings = torch.tensor([[0.0], [2.0], [2.02], [10.0]])
        labels = torch.tensor([0, 0, 1, 1])
        original_miner = mine_triplets
        observed_margins = []
        selected_indices = []

        def recording_miner(batch_embeddings, batch_labels, margin, strategy):
            observed_margins.append(margin)
            indices = original_miner(
                batch_embeddings, batch_labels, margin, strategy
            )
            selected_indices.append(indices)
            return indices

        with patch(
            "training.train.mine_triplets", side_effect=recording_miner
        ):
            result = run_epoch(
                torch.nn.Identity(),
                [(embeddings, labels)],
                TripletLoss(margin=0.3),
                strategy="semi-hard",
                training=False,
                margin=0.3,
            )

        anchors, positives, negatives = selected_indices[0]
        expected_loss = TripletLoss(margin=0.3)(
            embeddings[anchors], embeddings[positives], embeddings[negatives]
        ).item()
        self.assertEqual(observed_margins, [0.3])
        self.assertAlmostEqual(result.average_loss, expected_loss)
        self.assertGreater(result.total_valid_triplets, 0)

    def test_strategy_argument_selects_only_requested_strategy(self):
        parser = build_argument_parser()
        self.assertEqual(parser.parse_args([]).strategy, "all")
        self.assertEqual(
            select_strategies(parser.parse_args([]).strategy),
            ("hard", "easy", "semi-hard"),
        )

        expected = {
            "hard": ("hard",),
            "easy": ("easy",),
            "semi_hard": ("semi-hard",),
        }
        for argument, selected in expected.items():
            with self.subTest(strategy=argument):
                parsed = parser.parse_args(["--strategy", argument])
                self.assertEqual(select_strategies(parsed.strategy), selected)

    def test_previous_semi_hard_spelling_remains_accepted(self):
        parser = build_argument_parser()
        parsed = parser.parse_args(["--strategy", "semi-hard"])

        self.assertEqual(parsed.strategy, "semi_hard")
        self.assertEqual(select_strategies(parsed.strategy), ("semi-hard",))

    def test_dataset_returns_transformed_rgb_tensor_and_identity_label(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            image_path = temporary_path / "face.jpg"
            Image.new("L", (20, 30), color=128).save(image_path)
            manifest_path = temporary_path / "manifest.csv"
            with manifest_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=["identity", "image_path"])
                writer.writeheader()
                writer.writerow({
                    "identity": "person",
                    "image_path": str(image_path),
                })

            dataset = BatchTripletDataset(manifest_path)
            image, label = dataset[0]

        self.assertEqual(tuple(image.shape), (3, 160, 160))
        self.assertEqual(label, dataset.identity_to_label["person"])
        self.assertTrue(torch.isfinite(image).all())

    def test_training_augmentation_is_stochastic_and_eval_transform_is_unchanged(self):
        image = Image.new("RGB", (64, 64), color=(128, 128, 128))
        for x in range(64):
            for y in range(64):
                image.putpixel((x, y), (x * 4, y * 4, (x + y) * 2))

        torch.manual_seed(2)
        first_augmented = training_image_transform(image)
        torch.manual_seed(3)
        second_augmented = training_image_transform(image)
        first_evaluation = image_transform(image)
        second_evaluation = image_transform(image)

        self.assertEqual(tuple(first_augmented.shape), (3, 160, 160))
        self.assertEqual(tuple(second_augmented.shape), (3, 160, 160))
        self.assertFalse(torch.equal(first_augmented, second_augmented))
        self.assertTrue(torch.equal(first_evaluation, second_evaluation))
        self.assertGreaterEqual(first_augmented.min().item(), -1.0)
        self.assertLessEqual(first_augmented.max().item(), 1.0)
        self.assertGreaterEqual(first_evaluation.min().item(), -1.0)
        self.assertLessEqual(first_evaluation.max().item(), 1.0)

    def test_only_training_dataset_receives_augmentation_transform(self):
        detector = object()
        with patch("training.train.BatchTripletDataset") as dataset_type:
            build_training_datasets("train.csv", "validation.csv", detector)

        training_call, validation_call = dataset_type.call_args_list
        self.assertIs(training_call.kwargs["transform"], training_image_transform)
        self.assertIs(validation_call.kwargs["transform"], image_transform)
        self.assertIs(training_call.kwargs["face_detector"], detector)
        self.assertIs(validation_call.kwargs["face_detector"], detector)

    def test_sampler_yields_full_pk_batches_and_is_reproducible(self):
        class FakeDataset:
            identity_to_indices = {
                "a": [0, 1, 2],
                "b": [3, 4],
                "c": [5, 6],
                "too_small": [7],
            }

        first_sampler = PKBatchSampler(FakeDataset(), p=2, k=2, seed=17)
        second_sampler = PKBatchSampler(FakeDataset(), p=2, k=2, seed=17)
        first_batches = list(first_sampler)
        second_batches = list(second_sampler)

        self.assertEqual(first_batches, second_batches)
        self.assertEqual(len(first_batches), 1)
        self.assertEqual(len(first_batches[0]), 4)
        self.assertEqual(first_sampler.dropped_identities, 1)
        self.assertNotIn(7, first_batches[0])

        selected_identities = [
            next(
                identity for identity, indices in FakeDataset.identity_to_indices.items()
                if index in indices
            )
            for index in first_batches[0]
        ]
        self.assertEqual(len(set(selected_identities)), 2)
        for identity in set(selected_identities):
            self.assertEqual(selected_identities.count(identity), 2)

        sampled_by_epoch = []
        for epoch in range(3):
            first_sampler.set_epoch(epoch)
            batches = list(first_sampler)
            sampled_by_epoch.append({
                identity
                for identity, indices in FakeDataset.identity_to_indices.items()
                if any(index in indices for batch in batches for index in batch)
            })
        self.assertGreater(len({tuple(sorted(ids)) for ids in sampled_by_epoch}), 1)
        self.assertEqual(set.union(*sampled_by_epoch), {"a", "b", "c"})

    def test_sampler_rejects_too_few_eligible_identities(self):
        class FakeDataset:
            identity_to_indices = {"a": [0, 1], "small": [2]}

        with self.assertRaisesRegex(ValueError, "at least 2 identities"):
            PKBatchSampler(FakeDataset(), p=2, k=2, seed=1)

    def test_mining_strategies_select_expected_triplets_without_self_positives(self):
        embeddings = torch.tensor([[0.0], [2.0], [2.02], [10.0]])
        labels = torch.tensor([0, 0, 1, 1])

        hard = mine_triplets(embeddings, labels, margin=0.2, strategy="hard")
        easy = mine_triplets(embeddings, labels, margin=0.2, strategy="easy")
        semi_hard = mine_triplets(
            embeddings, labels, margin=0.2, strategy="semi-hard"
        )

        self.assertEqual(hard[1][0].item(), 1)
        self.assertEqual(hard[2][0].item(), 2)
        self.assertEqual(easy[1][0].item(), 1)
        self.assertEqual(easy[2][0].item(), 3)
        self.assertEqual(semi_hard[1][0].item(), 1)
        self.assertEqual(semi_hard[2][0].item(), 2)

        for anchors, positives, negatives in (hard, easy, semi_hard):
            self.assertTrue(torch.all(anchors != positives))
            self.assertTrue(torch.all(labels[anchors] == labels[positives]))
            self.assertTrue(torch.all(labels[anchors] != labels[negatives]))

    def test_semi_hard_mining_uses_hardest_positive(self):
        embeddings = torch.tensor([[0.0], [0.1], [0.8], [1.0], [1.05]])
        labels = torch.tensor([0, 0, 0, 1, 1])

        anchors, positives, negatives = mine_triplets(
            embeddings, labels, margin=0.5, strategy="semi-hard"
        )

        anchor_zero_position = torch.where(anchors == 0)[0].item()
        self.assertEqual(positives[anchor_zero_position].item(), 2)
        self.assertEqual(negatives[anchor_zero_position].item(), 3)

    def test_no_valid_triplets_returns_empty_indices(self):
        embeddings = torch.tensor([[0.0], [1.0], [10.0], [11.0]])
        labels = torch.tensor([0, 0, 1, 1])

        anchors, positives, negatives = mine_triplets(
            embeddings, labels, margin=0.2, strategy="semi-hard"
        )

        self.assertEqual(anchors.numel(), 0)
        self.assertEqual(positives.numel(), 0)
        self.assertEqual(negatives.numel(), 0)

    def test_epoch_skips_batches_without_valid_triplets(self):
        embeddings = torch.tensor([[0.0], [1.0], [10.0], [11.0]])
        labels = torch.tensor([0, 0, 1, 1])

        result = run_epoch(
            torch.nn.Identity(),
            [(embeddings, labels)],
            TripletLoss(),
            strategy="semi-hard",
            training=False,
        )

        self.assertEqual(result.average_loss, 0.0)
        self.assertEqual(result.anchors_processed, 4)
        self.assertEqual(result.anchors_with_valid_triplets, 0)
        self.assertEqual(result.anchors_without_valid_triplets, 4)
        self.assertEqual(result.total_valid_triplets, 0)
        self.assertEqual(result.valid_anchor_percentage, 0.0)
        self.assertEqual(result.average_valid_triplets_per_batch, 0.0)
        self.assertEqual(result.skipped_batches, 1)

    def test_epoch_counts_unique_valid_anchors_and_all_selected_triplets(self):
        first_batch = (
            torch.tensor([[0.0], [2.0], [2.02], [10.0]]),
            torch.tensor([0, 0, 1, 1]),
        )
        second_batch = (
            torch.tensor([[1.0], [3.0], [3.02], [11.0]]),
            torch.tensor([0, 0, 1, 1]),
        )
        selected_triplets = (
            torch.tensor([0, 0, 2]),
            torch.tensor([1, 1, 3]),
            torch.tensor([2, 2, 0]),
        )
        no_triplets = tuple(torch.empty(0, dtype=torch.long) for _ in range(3))

        with patch(
            "training.train.mine_triplets",
            side_effect=[selected_triplets, no_triplets],
        ):
            result = run_epoch(
                torch.nn.Identity(),
                [first_batch, second_batch],
                TripletLoss(),
                strategy="semi-hard",
                training=False,
            )

        self.assertEqual(result.anchors_processed, 8)
        self.assertEqual(result.anchors_with_valid_triplets, 2)
        self.assertEqual(result.anchors_without_valid_triplets, 6)
        self.assertEqual(result.total_valid_triplets, 3)
        self.assertEqual(result.valid_anchor_percentage, 25.0)
        self.assertEqual(result.average_valid_triplets_per_batch, 1.5)
        self.assertEqual(result.skipped_batches, 1)

    def test_history_csv_saves_training_and_validation_diagnostics(self):
        result = EpochResult(
            average_loss=0.1,
            anchors_processed=8,
            anchors_with_valid_triplets=2,
            anchors_without_valid_triplets=6,
            total_valid_triplets=3,
            valid_anchor_percentage=25.0,
            average_valid_triplets_per_batch=1.5,
            skipped_batches=1,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            history_path = Path(temporary_directory) / "history.csv"
            save_training_history(
                history_path,
                [result],
                [result],
                learning_rates=[0.0001],
                experiment_config={
                    "strategy": "semi-hard",
                    "margin": 0.3,
                    "seed": 42,
                    "face_crops": True,
                    "lr_scheduler_patience": None,
                },
            )

            with history_path.open(encoding="utf-8", newline="") as file:
                row = next(csv.DictReader(file))

        self.assertEqual(row["Training Anchors Processed"], "8")
        self.assertEqual(row["Training Anchors With Valid Triplets"], "2")
        self.assertEqual(row["Training Anchors Without Valid Triplets"], "6")
        self.assertEqual(row["Training Total Valid Triplets"], "3")
        self.assertEqual(row["Training Valid Anchor Percentage"], "25.0")
        self.assertEqual(
            row["Training Average Valid Triplets Per Batch"], "1.5"
        )
        self.assertEqual(row["Validation Anchors Processed"], "8")
        self.assertEqual(row["Validation Anchors With Valid Triplets"], "2")
        self.assertEqual(row["Validation Anchors Without Valid Triplets"], "6")
        self.assertEqual(row["Validation Total Valid Triplets"], "3")
        self.assertEqual(row["Validation Valid Anchor Percentage"], "25.0")
        self.assertEqual(
            row["Validation Average Valid Triplets Per Batch"], "1.5"
        )
        self.assertEqual(row["Learning Rate"], "0.0001")
        self.assertEqual(row["Config: strategy"], "semi-hard")
        self.assertEqual(row["Config: margin"], "0.3")
        self.assertEqual(row["Config: seed"], "42")
        self.assertEqual(row["Config: face_crops"], "True")
        self.assertEqual(
            row["Config: lr_scheduler_patience"],
            "<disabled>",
        )

    def test_invalid_strategy_is_reported(self):
        with self.assertRaisesRegex(ValueError, "Unknown mining strategy"):
            mine_triplets(
                torch.zeros((2, 3)), torch.tensor([0, 1]), strategy="invalid"
            )


if __name__ == "__main__":
    unittest.main()
