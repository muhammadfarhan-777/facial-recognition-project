import torch


MINING_STRATEGIES = ("hard", "easy", "semi-hard")


def _pairwise_squared_distances(embeddings):
    squared_norms = (embeddings * embeddings).sum(dim=1, keepdim=True)
    distances = (
        squared_norms
        + squared_norms.transpose(0, 1)
        - 2 * (embeddings @ embeddings.transpose(0, 1))
    )
    return distances.clamp_min(0)


def mine_triplets(embeddings, labels, margin=0.2, strategy="hard"):
    """Return anchor, positive, and negative indices for mined batch triplets.

    An empty set of indices is returned when the batch has no valid triplets.
    """
    if strategy not in MINING_STRATEGIES:
        raise ValueError(
            f"Unknown mining strategy {strategy!r}; expected one of "
            f"{', '.join(MINING_STRATEGIES)}."
        )
    if margin < 0:
        raise ValueError("Margin must be non-negative.")
    if embeddings.ndim != 2:
        raise ValueError("Embeddings must have shape (batch_size, embedding_size).")
    if labels.ndim != 1 or labels.shape[0] != embeddings.shape[0]:
        raise ValueError("Labels must be one-dimensional and match the batch size.")

    batch_size = embeddings.shape[0]
    empty = torch.empty(0, dtype=torch.long, device=embeddings.device)
    if batch_size < 3:
        return empty, empty, empty

    with torch.no_grad():
        distances = _pairwise_squared_distances(embeddings)
        same_identity = labels[:, None] == labels[None, :]
        positive_mask = same_identity & ~torch.eye(
            batch_size, dtype=torch.bool, device=embeddings.device
        )
        negative_mask = ~same_identity

        anchors = []
        positives = []
        negatives = []

        for anchor in range(batch_size):
            positive_candidates = torch.where(positive_mask[anchor])[0]
            negative_candidates = torch.where(negative_mask[anchor])[0]
            if positive_candidates.numel() == 0 or negative_candidates.numel() == 0:
                continue

            positive_distances = distances[anchor, positive_candidates]
            negative_distances = distances[anchor, negative_candidates]

            if strategy == "hard":
                positive_index = positive_candidates[positive_distances.argmax()]
                negative_index = negative_candidates[negative_distances.argmin()]
            elif strategy == "easy":
                positive_index = positive_candidates[positive_distances.argmin()]
                positive_distance = distances[anchor, positive_index]
                valid_negatives = negative_distances > positive_distance + margin
                if not valid_negatives.any():
                    continue
                eligible_negatives = negative_candidates[valid_negatives]
                negative_index = eligible_negatives[
                    distances[anchor, eligible_negatives].argmax()
                ]
            else:
                positive_index = positive_candidates[positive_distances.argmax()]
                positive_distance = distances[anchor, positive_index]
                semi_hard_mask = (
                    (negative_distances > positive_distance)
                    & (negative_distances < positive_distance + margin)
                )
                if not semi_hard_mask.any():
                    continue
                eligible_negatives = negative_candidates[semi_hard_mask]
                negative_index = eligible_negatives[
                    distances[anchor, eligible_negatives].argmin()
                ]

            anchors.append(anchor)
            positives.append(positive_index)
            negatives.append(negative_index)

    if not anchors:
        return empty, empty, empty

    return (
        torch.tensor(anchors, dtype=torch.long, device=embeddings.device),
        torch.stack(positives),
        torch.stack(negatives),
    )
