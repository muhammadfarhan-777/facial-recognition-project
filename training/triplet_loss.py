import torch
import torch.nn as nn


class TripletLoss(nn.Module):

    def __init__(self, margin=0.2):
        super(TripletLoss, self).__init__()

        self.margin = margin

    def forward(self, anchor, positive, negative):

        # Distance between anchor and positive
        positive_distance = torch.sum(
            (anchor - positive) ** 2, dim=1
        )

        # Distance between anchor and negative
        negative_distance = torch.sum(
            (anchor - negative) ** 2, dim=1
        )

        # Triplet loss calculation
        losses = torch.relu(
            positive_distance - negative_distance + self.margin
        )

        # Return average loss
        return losses.mean()


if __name__ == "__main__":

    # Create sample embeddings
    anchor = torch.tensor(
        [[1.0, 0.0], [1.0, 0.0]],
        requires_grad=True
    )

    positive = torch.tensor(
        [[0.9, 0.4359], [0.8, 0.6]],
        requires_grad=True
    )

    negative = torch.tensor(
        [[-1.0, 0.0], [0.0, 1.0]],
        requires_grad=True
    )

    # Create loss function
    loss_function = TripletLoss(margin=0.2)

    # Calculate loss
    loss = loss_function(anchor, positive, negative)

    print("TRIPLET LOSS TEST")
    print("-------------------------")
    print("Loss:", loss.item())

    # Check that gradients can be calculated
    loss.backward()

    print("Gradients calculated:", anchor.grad is not None)
    print("Triplet loss test successful!")